use super::compute::{
    add_residual, executor, linear, patch_linear, project, projection, Attention, Norm,
};
use super::input::Grid;
use super::{trace, HIDDEN};
use crate::compute::ComputePolicy;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{load_float_values, AttentionSpec, Linear};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::{gelu_erf_inplace, gelu_inplace, vec_mad_f32};
use std::sync::Arc;

#[cfg(feature = "vulkan")]
mod device;

#[derive(Default)]
pub(super) struct DeviceCache {
    #[cfg(feature = "vulkan")]
    graph: Option<Box<device::Graph>>,
}

const WIDTH: usize = 1152;
const MLP: usize = 4304;
const HEADS: usize = 16;
const DIM: usize = WIDTH / HEADS;
const POSITION_SIDE: usize = 384 / 14;
const MERGED_WIDTH: usize = WIDTH * 4;
const VISION: &str = "visual.vision_model";

struct Block<'a> {
    norm1: Norm,
    norm2: Norm,
    qkv: [Linear<'a>; 3],
    out: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

pub(super) struct Vision<'a> {
    patch: Linear<'a>,
    positions: Vec<f32>,
    blocks: Vec<Block<'a>>,
    post_norm: Norm,
    projector_norm: Norm,
    projector_up: Linear<'a>,
    projector_down: Linear<'a>,
}

impl<'a> Vision<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(27);
        for layer in 0..27 {
            let name = format!("{VISION}.encoder.layers.{layer}");
            let bias = |suffix, n_in, n_out| {
                linear(source, &format!("{name}.{suffix}"), n_in, n_out, true)
            };
            let norm = |suffix| Norm::load(source, &format!("{name}.{suffix}"), WIDTH, 1e-6);
            blocks.push(Block {
                norm1: norm("layer_norm1")?,
                norm2: norm("layer_norm2")?,
                qkv: [
                    bias("self_attn.q_proj", WIDTH, WIDTH)?,
                    bias("self_attn.k_proj", WIDTH, WIDTH)?,
                    bias("self_attn.v_proj", WIDTH, WIDTH)?,
                ],
                out: bias("self_attn.out_proj", WIDTH, WIDTH)?,
                up: bias("mlp.fc1", WIDTH, MLP)?,
                down: bias("mlp.fc2", MLP, WIDTH)?,
            });
        }
        Ok(Self {
            patch: patch_linear(
                source,
                &format!("{VISION}.embeddings.patch_embedding"),
                WIDTH,
            )?,
            positions: load_float_values(
                source,
                &format!("{VISION}.embeddings.position_embedding.weight"),
                &[WIDTH as u64, (POSITION_SIDE * POSITION_SIDE) as u64],
            )?,
            blocks,
            post_norm: Norm::load(source, &format!("{VISION}.post_layernorm"), WIDTH, 1e-6)?,
            projector_norm: Norm::load(source, "mlp_AR.pre_norm", WIDTH, 1e-5)?,
            projector_up: linear(source, "mlp_AR.linear_1", MERGED_WIDTH, MERGED_WIDTH, true)?,
            projector_down: linear(source, "mlp_AR.linear_2", MERGED_WIDTH, HIDDEN, true)?,
        })
    }

    pub fn encode(
        &self,
        pool: &Arc<ComputePool>,
        attention_pool: &rayon::ThreadPool,
        policy: ComputePolicy,
        grid: Grid,
        patches: &[f32],
        device_cache: &mut DeviceCache,
    ) -> Result<Vec<f32>, String> {
        #[cfg(feature = "vulkan")]
        if let Some(context) = policy.context().map_err(|e| e.to_string())? {
            match device::encode(self, device_cache, context, policy, grid, patches) {
                Ok(output) => return Ok(output),
                Err(err) if policy == ComputePolicy::Auto => eprintln!(
                    "compute requested=Auto scope=paddleocr_vl.vision backend=Cpu reason={err}"
                ),
                Err(err) => return Err(format!("PaddleOCR-VL Vulkan vision: {err}")),
            }
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = device_cache;
            policy.check_build()?;
        }

        // Replay from the original patches. A partial device graph never hands
        // its intermediate state to the CPU or to the decoder.
        let output = self.encode_cpu(pool, attention_pool, grid, patches)?;
        policy.trace(
            "paddleocr_vl.vision",
            crate::compute::UsedBackend::Cpu,
            grid.patches(),
        );
        Ok(output)
    }

    #[cfg(feature = "vulkan")]
    pub(super) fn validate_device(
        &self,
        context: &'static crate::vulkan::VulkanContext,
    ) -> Result<(), crate::vulkan::VulkanError> {
        device::validate_device(self, context)
    }

    fn encode_cpu(
        &self,
        pool: &Arc<ComputePool>,
        attention_pool: &rayon::ThreadPool,
        grid: Grid,
        patches: &[f32],
    ) -> Result<Vec<f32>, String> {
        let policy = ComputePolicy::Cpu;
        let rows = grid.patches();
        let bindings = self.projections().collect::<Vec<_>>();
        let mut ctx = executor(&bindings, rows, pool, policy)?;
        let mut hidden = projection(&self.patch, &mut ctx, patches)?;
        trace("paddleocr_vl.patch_embed", None, &[rows, WIDTH], &hidden);
        add_positions(&mut hidden, &self.positions, grid);
        trace("paddleocr_vl.vision_embed", None, &[rows, WIDTH], &hidden);
        let rope = vision_rope(grid);
        let mut attention = Attention::new(policy, (rows * WIDTH, rows * WIDTH))?;
        let spec = AttentionSpec {
            query_tokens: rows,
            key_tokens: rows,
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: DIM,
            causal: false,
            scale: (DIM as f32).sqrt().recip(),
        };
        for (layer, block) in self.blocks.iter().enumerate() {
            let normalized = block.norm1.apply(&hidden, rows)?;
            let [mut q, mut k, v] = project(block.qkv.each_ref(), &mut ctx, &normalized)?;
            for ((q, k), (cos, sin)) in q
                .chunks_exact_mut(WIDTH)
                .zip(k.chunks_exact_mut(WIDTH))
                .zip(&rope)
            {
                rope_neox_apply_coefficients(q, DIM, cos, sin);
                rope_neox_apply_coefficients(k, DIM, cos, sin);
            }
            let mixed = attention.forward(attention_pool, &q, &k, &v, spec)?;
            let attn_output = projection(&block.out, &mut ctx, &mixed)?;
            add_residual(&mut hidden, &attn_output);
            let normalized = block.norm2.apply(&hidden, rows)?;
            let mut ff = projection(&block.up, &mut ctx, &normalized)?;
            gelu_inplace(&mut ff); // SigLIP uses the tanh approximation.
            let ff = projection(&block.down, &mut ctx, &ff)?;
            add_residual(&mut hidden, &ff);
            trace(
                "paddleocr_vl.vision_block",
                Some(layer),
                &[rows, WIDTH],
                &hidden,
            );
        }
        let hidden = self.post_norm.apply(&hidden, rows)?;
        trace("paddleocr_vl.vision_norm", None, &[rows, WIDTH], &hidden);
        let normalized = self.projector_norm.apply(&hidden, rows)?;
        let merged = merge_patches(&normalized, grid, WIDTH);
        let mut projected = projection(&self.projector_up, &mut ctx, &merged)?;
        gelu_erf_inplace(&mut projected); // The projector uses the erf form.
        let projected = projection(&self.projector_down, &mut ctx, &projected)?;
        trace(
            "paddleocr_vl.projector",
            None,
            &[grid.merged(), HIDDEN],
            &projected,
        );
        Ok(projected)
    }

    fn projections(&self) -> impl Iterator<Item = &Linear<'a>> {
        [&self.patch, &self.projector_up, &self.projector_down]
            .into_iter()
            .chain(self.blocks.iter().flat_map(|block| {
                [
                    &block.qkv[0],
                    &block.qkv[1],
                    &block.qkv[2],
                    &block.out,
                    &block.up,
                    &block.down,
                ]
            }))
    }
}

fn vision_rope(grid: Grid) -> Vec<([f32; DIM / 2], [f32; DIM / 2])> {
    let freqs: [f32; DIM / 4] =
        std::array::from_fn(|i| 10000.0_f32.powf(-((4 * i) as f32) / DIM as f32));
    (0..grid.patches())
        .map(|i| {
            let mut sin = [0.0; DIM / 2];
            let mut cos = [0.0; DIM / 2];
            for (axis, pos) in [i / grid.w, i % grid.w].into_iter().enumerate() {
                for (j, &freq) in freqs.iter().enumerate() {
                    let index = axis * freqs.len() + j;
                    (sin[index], cos[index]) = (pos as f32 * freq).sin_cos();
                }
            }
            (cos, sin)
        })
        .collect()
}

fn add_positions(target: &mut [f32], positions: &[f32], grid: Grid) {
    fn coordinates(i: usize, len: usize) -> (usize, usize, f32) {
        let source = (((i as f32 + 0.5) * (POSITION_SIDE as f32 / len as f32)) - 0.5).max(0.0);
        let lo = (source as usize).min(POSITION_SIDE - 1);
        (lo, (lo + 1).min(POSITION_SIDE - 1), source - lo as f32)
    }
    for (i, row) in target.chunks_exact_mut(WIDTH).enumerate() {
        let (y0, y1, wy) = coordinates(i / grid.w, grid.h);
        let (x0, x1, wx) = coordinates(i % grid.w, grid.w);
        for (y, wy) in [(y0, 1.0 - wy), (y1, wy)] {
            for (x, wx) in [(x0, 1.0 - wx), (x1, wx)] {
                let offset = (y * POSITION_SIDE + x) * WIDTH;
                vec_mad_f32(row, &positions[offset..offset + WIDTH], wx * wy);
            }
        }
    }
}

fn merge_patches(hidden: &[f32], grid: Grid, width: usize) -> Vec<f32> {
    let mut merged = Vec::with_capacity(hidden.len());
    for y in (0..grid.h).step_by(2) {
        for x in (0..grid.w).step_by(2) {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let start = ((y + dy) * grid.w + x + dx) * width;
                merged.extend_from_slice(&hidden[start..start + width]);
            }
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_groups_neighboring_patches_in_row_major_order() {
        assert_eq!(
            merge_patches(&[0., 1., 2., 3., 4., 5., 6., 7.], Grid { h: 2, w: 4 }, 1),
            [0., 1., 4., 5., 2., 3., 6., 7.]
        );
    }

    #[test]
    fn axial_rope_separates_height_and_width() {
        let tables = vision_rope(Grid { h: 2, w: 4 });
        let sin = &tables[4].1;
        assert!((sin[0] - 1.0_f32.sin()).abs() < 1e-7);
        assert!(sin[DIM / 4..].iter().all(|&x| x == 0.0));
    }
}
