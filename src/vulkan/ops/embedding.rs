//! Packed embedding gather and per-position NeoX coefficients.

use super::{
    as_u32, product, row_dispatch, ArenaRegion, GpuWeightFormat, GpuWeightLayout, OperatorBindings,
    Qwen3Ops, TokenCommands, VulkanError, EMBEDDING_ROPE,
};

impl Qwen3Ops<'_> {
    /// The caller validates the token IDs. One token travels in the push
    /// constants. Multiple IDs must have been written to `ids` before recording.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_embedding_rope(
        &self,
        commands: &TokenCommands<'_>,
        embedding: OperatorBindings,
        ids: ArenaRegion,
        first_id: u32,
        hidden: ArenaRegion,
        rope: ArenaRegion,
        vocab: usize,
        width: usize,
        head_dim: usize,
        theta_step: f32,
        base: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let format = embedding.weight_format(1)?;
        let (elements, bytes, _) = format.layout();
        if embedding.weight_layout != GpuWeightLayout::Native
            || matches!(
                format,
                GpuWeightFormat::MlxAffine4 | GpuWeightFormat::MlxAffine8
            )
            || first_id as usize >= vocab
            || width == 0
            || !width.is_multiple_of(elements)
            || !head_dim.is_multiple_of(2)
            || !(2..=128).contains(&head_dim)
            || rows == 0
            || !theta_step.is_finite()
            || theta_step <= 0.0
            || base
                .checked_add(rows)
                .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid packed embedding or RoPE shape".into(),
            ));
        }
        let span = product("embedding bytes", &[width / elements, bytes, vocab])?;
        embedding.require(0, span, "embedding")?;
        as_u32(span, "embedding byte range")?;
        let mut push = [0u32; 26];
        push[0] = if rows == 1 {
            first_id
        } else {
            self.f32_word(ids, rows, "embedding IDs")?
        };
        push[1] = bytes as u32;
        push[2] = as_u32(width, "embedding width")?;
        push[3] = as_u32(width / elements, "embedding blocks")?;
        push[4] = self.f32_rows_word(hidden, rows, width, width, "embedding output")?;
        push[5] = as_u32(vocab, "embedding vocabulary")?;
        push[7] = self.f32_rows_word(rope, rows, head_dim, head_dim, "rotary coefficients")?;
        push[8] = head_dim as u32;
        push[16] = format.packed_tag();
        push[17] = elements as u32;
        push[18] = base as u32;
        push[19] = theta_step.to_bits();
        push[20] = u32::from(format == GpuWeightFormat::BF16);
        push[21] = rows as u32;
        let grid = row_dispatch(
            width.max(head_dim / 2).div_ceil(64),
            rows,
            &self.context.limits,
        )?;
        self.record_linear_dispatch(commands, EMBEDDING_ROPE, embedding, &push, grid);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::{nvfp4::Nvfp4, Kernel, QuantizedTensor};
    use crate::vulkan::dense::UploadedBuffers;
    use crate::vulkan::ops::{f32_region, fill_rope_neox, synthetic_weight};

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn packed_embedding_rope_matches_lookup_and_long_position_recurrence() {
        use crate::GGMLType;
        const WIDTH: usize = 512;
        const DIM: usize = 128;
        const VOCAB: usize = 8;
        let context = crate::vulkan::leaked_test_context();
        for dtype in [
            GGMLType::Q2K,
            GGMLType::Q3K,
            GGMLType::Q4_0,
            GGMLType::Q4_1,
            GGMLType::Q5_0,
            GGMLType::Q5_1,
            GGMLType::Q4K,
            GGMLType::Q5K,
            GGMLType::Q6K,
            GGMLType::Q8_0,
            GGMLType::IQ1_S,
            GGMLType::IQ1_M,
            GGMLType::IQ2_XXS,
            GGMLType::IQ2_XS,
            GGMLType::IQ2_S,
            GGMLType::IQ3_XXS,
            GGMLType::IQ3_S,
            GGMLType::IQ4_NL,
            GGMLType::IQ4_XS,
            GGMLType::Q1_0,
            GGMLType::NVFP4,
            GGMLType::F16,
            GGMLType::BF16,
            GGMLType::F32,
        ] {
            let format = GpuWeightFormat::from_ggml_type(dtype).unwrap();
            let storage = synthetic_weight(format, WIDTH, VOCAB);
            let mut buffers = UploadedBuffers::new(context);
            let buffer = buffers.upload(&storage).unwrap();
            let mut cursor = 0;
            let ids = f32_region(&mut cursor, 3).unwrap();
            let hidden = f32_region(&mut cursor, 3 * WIDTH).unwrap();
            let rope = f32_region(&mut cursor, 3 * DIM).unwrap();
            let mut ops = Qwen3Ops::new_with_size(context, cursor, 4).unwrap();
            let binding = ops.bind_weight_buffers(&[buffer], &[format]).unwrap();
            let weight: Box<dyn Kernel + '_> = match dtype {
                GGMLType::NVFP4 => Box::new(Nvfp4(&storage)),
                _ => QuantizedTensor::from_bytes(&storage, dtype, WIDTH, VOCAB).into_kernel(),
            };
            let freq = 1_000_000.0_f32;
            let step = freq.powf(-2.0 / DIM as f32);
            for (pos, tokens) in [(0, &[7u32, 1, 7][..]), (131071, &[3][..])] {
                if tokens.len() > 1 {
                    ops.write_f32(ids, bytemuck::cast_slice(tokens)).unwrap();
                }
                let commands = TokenCommands::begin(context).unwrap();
                ops.record_embedding_rope(
                    &commands,
                    binding,
                    ids,
                    tokens[0],
                    hidden,
                    rope,
                    VOCAB,
                    WIDTH,
                    DIM,
                    step,
                    pos,
                    tokens.len(),
                )
                .unwrap();
                commands.submit_and_wait().unwrap();
                let values = ops.read_f32(hidden, tokens.len() * WIDTH).unwrap().to_vec();
                let coefficients = ops.read_f32(rope, tokens.len() * DIM).unwrap();
                for (i, &token) in tokens.iter().enumerate() {
                    let mut expected = vec![0.0; WIDTH];
                    weight.embedding_lookup(token, WIDTH, &mut expected);
                    for (&a, b) in values[i * WIDTH..(i + 1) * WIDTH].iter().zip(expected) {
                        assert!(
                            (a - b).abs() <= 2e-5 * b.abs().max(1.0),
                            "{dtype:?}: {a} != {b}"
                        );
                    }
                    let mut expected = [0.0; DIM];
                    fill_rope_neox(&mut expected, pos + i, freq);
                    for (&a, b) in coefficients[i * DIM..(i + 1) * DIM].iter().zip(expected) {
                        assert!(
                            (a - b).abs() < 2e-6,
                            "{dtype:?} position {}: {a} != {b}",
                            pos + i
                        );
                    }
                }
            }
        }
    }
}
