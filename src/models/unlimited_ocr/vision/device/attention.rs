use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};
use crate::vulkan::VulkanError;

const HEAD_DIM: usize = 64;
const QUERY_TILE: usize = 16;
const MAX_QUERY_TILES: usize = 256;

pub(super) struct Attention {
    relative_bias: usize,
    online: usize,
}

impl Attention {
    pub(super) fn new(ops: &mut Qwen3Ops<'_>) -> Result<Self, VulkanError> {
        Ok(Self {
            relative_bias: ops.add_shader(include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/shaders/bin/usvg_vision_relative_bias.spv"
            )))?,
            online: ops.add_shader(include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/shaders/bin/usvg_vision_attention.spv"
            )))?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        qkv: ArenaRegion,
        output: ArenaRegion,
        bias_scratch: ArenaRegion,
        relative: Option<(ArenaRegion, ArenaRegion)>,
        batches: usize,
        tokens: usize,
        heads: usize,
        side: usize,
    ) -> Result<(), VulkanError> {
        if batches == 0
            || tokens == 0
            || heads == 0
            || (side != 0) != relative.is_some()
            || (side != 0 && side.checked_mul(side) != Some(tokens))
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid vision attention dimensions".to_string(),
            ));
        }

        let batch_heads = batches.checked_mul(heads).ok_or(VulkanError::OutOfMemory)?;
        let rows = tokens
            .checked_mul(batch_heads)
            .ok_or(VulkanError::OutOfMemory)?;
        let values = rows.checked_mul(HEAD_DIM).ok_or(VulkanError::OutOfMemory)?;
        let packed_values = values.checked_mul(3).ok_or(VulkanError::OutOfMemory)?;
        let qkv_word = ops.f32_word(qkv, packed_values, "vision QKV")?;
        let output_word = ops.f32_word(output, values, "vision attention output")?;
        let bias_word = if let Some((relative_h, relative_w)) = relative {
            let table_values = (2 * side - 1) * HEAD_DIM;
            let bias_values = rows.checked_mul(2 * side).ok_or(VulkanError::OutOfMemory)?;
            let h_word = ops.f32_word(relative_h, table_values, "vision relative height")?;
            let w_word = ops.f32_word(relative_w, table_values, "vision relative width")?;
            let bias_word = ops.f32_word(bias_scratch, bias_values, "vision relative bias")?;
            ops.record_custom(
                commands,
                self.relative_bias,
                None,
                &[
                    qkv_word,
                    h_word,
                    w_word,
                    bias_word,
                    side as u32,
                    heads as u32,
                ],
                [side.div_ceil(32) as u32, tokens as u32, batch_heads as u32],
            )?;
            bias_word
        } else {
            0
        };

        // Bound the amount of work per dispatch for a full SAM image.
        let tiles = tokens.div_ceil(QUERY_TILE);
        for start in (0..tiles).step_by(MAX_QUERY_TILES) {
            ops.record_custom(
                commands,
                self.online,
                None,
                &[
                    qkv_word,
                    output_word,
                    bias_word,
                    tokens as u32,
                    heads as u32,
                    side as u32,
                    (start * QUERY_TILE) as u32,
                ],
                [
                    (tiles - start).min(MAX_QUERY_TILES) as u32,
                    1,
                    batch_heads as u32,
                ],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::unlimited_ocr::vision::attention as cpu_attention;
    use crate::vulkan::VulkanContext;

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn packed_vision_attention_matches_cpu_with_partial_tiles() {
        let context = VulkanContext::new().unwrap();
        for (side, tokens) in [(6, 36), (0, 35)] {
            let (batches, heads) = (2, 2);
            let width = heads * HEAD_DIM;
            let output_values = batches * tokens * width;
            let relative_values = (2usize * side).saturating_sub(1) * HEAD_DIM;
            let mut end = 0;
            let mut region = |values| {
                let offset = end;
                end += values * 4;
                ArenaRegion {
                    offset,
                    size: end - offset,
                }
            };
            let qkv_region = region(3 * output_values);
            let output_region = region(output_values);
            let h_region = region(relative_values);
            let w_region = region(relative_values);
            let scratch = region(batches * tokens * heads * 2 * side);
            let mut ops = Qwen3Ops::new_with_size(&context, end, 1).unwrap();
            let attention = Attention::new(&mut ops).unwrap();
            let values = |count: usize, phase: f32| -> Vec<_> {
                (0..count).map(|i| (i as f32 * phase).sin() * 0.5).collect()
            };
            let qkv = values(3 * output_values, 0.19);
            let h = values(relative_values, 0.31);
            let w = values(relative_values, 0.47);
            ops.write_f32(qkv_region, &qkv).unwrap();
            let relative = (side != 0).then(|| {
                ops.write_f32(h_region, &h).unwrap();
                ops.write_f32(w_region, &w).unwrap();
                (h_region, w_region)
            });
            let commands = TokenCommands::begin(&context).unwrap();
            attention
                .record(
                    &ops,
                    &commands,
                    qkv_region,
                    output_region,
                    scratch,
                    relative,
                    batches,
                    tokens,
                    heads,
                    side,
                )
                .unwrap();
            commands.submit_and_wait().unwrap();
            let actual = ops.read_f32(output_region, output_values).unwrap();
            for (row_values, batch_out) in qkv
                .chunks_exact(tokens * 3 * width)
                .zip(actual.chunks_exact(tokens * width))
            {
                let expected = cpu_attention(
                    &crate::core::thread_pool::ComputePool::new(1),
                    row_values,
                    tokens,
                    heads,
                    relative.map(|_| (h.as_slice(), w.as_slice(), side)),
                );
                for (&gpu, cpu) in batch_out.iter().zip(expected) {
                    assert!((gpu - cpu).abs() < 2e-5, "side={side}: {gpu} != {cpu}");
                }
            }
        }
    }
}
