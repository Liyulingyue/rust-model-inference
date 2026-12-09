//! FLUNG's device graph: arena layout and memory budget.
//!
//! The recording side of the graph lives here too: one denoise step is meant
//! to be recorded into a single command buffer so the 34 layers never leave
//! the device. This module owns the parts that can be checked without a
//! device — the region layout and the VRAM budget — because those are what
//! decides whether the graph fits on an 8 GB card at all.
//!
//! The op-by-op mapping is documented in
//! `docs/develop/FLUNG_GPU_GRAPH.md`.

use super::dense::UploadedBuffers;
use super::ops::{
    ArenaRegion, GpuMatmulMode, GpuWeightFormat, OperatorBindings, Qwen3Ops, TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

const ALIGNMENT: usize = 16;

/// The shape of one FLUNG block on the device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlungGraphConfig {
    pub(crate) d_model: usize,
    pub(crate) depth: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) mlp_hidden: usize,
    pub(crate) vocab: usize,
    /// Rows in one block: 128 for a full block, fewer for the tail.
    pub(crate) rows: usize,
    /// Cached tokens per layer: the prompt plus every committed block.
    pub(crate) context: usize,
    /// Keys the current block attends to: the cached prefix plus the block.
    pub(crate) sequence_length: usize,
}

impl FlungGraphConfig {
    pub(crate) fn validate(self) -> Result<(), String> {
        let widths = [
            self.d_model,
            self.depth,
            self.n_heads,
            self.head_dim,
            self.mlp_hidden,
            self.vocab,
            self.rows,
            self.context,
            self.sequence_length,
        ];
        if widths.iter().any(|width| *width == 0) {
            return Err("FLUNG graph dimensions must be nonzero".into());
        }
        if self.n_heads * self.head_dim != self.d_model {
            return Err(format!(
                "FLUNG graph heads {} x head_dim {} != d_model {}",
                self.n_heads, self.head_dim, self.d_model
            ));
        }
        if self.rows > self.context {
            return Err(format!(
                "FLUNG graph rows {} exceed the cache context {}",
                self.rows, self.context
            ));
        }
        if self.sequence_length < self.rows || self.sequence_length > self.context {
            return Err(format!(
                "FLUNG graph sequence length {} does not fit the context {}",
                self.sequence_length, self.context
            ));
        }
        Ok(())
    }

    /// The widest input any projection takes, in elements. The Q8 activation
    /// scratch has to cover it.
    fn max_projection_width(self) -> usize {
        (2 * self.d_model).max(self.mlp_hidden)
    }
}

/// Every region one denoise step needs.
#[derive(Clone, Copy)]
pub(crate) struct FlungArenaLayout {
    pub(crate) x: ArenaRegion,
    pub(crate) h: ArenaRegion,
    pub(crate) h1: ArenaRegion,
    pub(crate) h2: ArenaRegion,
    pub(crate) qkv: ArenaRegion,
    pub(crate) attn: ArenaRegion,
    pub(crate) proj: ArenaRegion,
    pub(crate) gate_up: ArenaRegion,
    pub(crate) gated: ArenaRegion,
    pub(crate) down: ArenaRegion,
    pub(crate) logits: ArenaRegion,
    pub(crate) scores: ArenaRegion,
    pub(crate) rope: ArenaRegion,
    pub(crate) cache_k: ArenaRegion,
    pub(crate) cache_v: ArenaRegion,
    pub(crate) q8: ArenaRegion,
    pub(crate) q8_scales: ArenaRegion,
    pub(crate) q4_1_sums: ArenaRegion,
    pub(crate) q8k: ArenaRegion,
    pub(crate) q8k_scales: ArenaRegion,
    pub(crate) bytes: usize,
}

/// The VRAM the graph needs on top of the weights that stay resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlungBudget {
    /// Arena bytes: activations, logits, the KV cache and the matmul scratch.
    pub(crate) arena_bytes: usize,
    /// The KV cache on its own, which is the part that grows with context.
    pub(crate) kv_bytes: usize,
}

struct LayoutBuilder {
    cursor: usize,
}

impl LayoutBuilder {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn region(&mut self, elements: usize) -> Result<ArenaRegion, String> {
        let size = elements
            .checked_mul(4)
            .ok_or("FLUNG graph region size overflow")?;
        let offset = self
            .cursor
            .checked_add(ALIGNMENT - 1)
            .ok_or("FLUNG graph arena overflow")?
            & !(ALIGNMENT - 1);
        self.cursor = offset
            .checked_add(size)
            .ok_or("FLUNG graph arena overflow")?;
        Ok(ArenaRegion { offset, size })
    }

    fn bytes(&self) -> usize {
        self.cursor
    }
}

/// BlockQ8K is one F32 scale plus 256 int8 codes and 16 int16 block sums.
const BLOCK_Q8K_BYTES: usize = 4 + 256 + 32;

/// Lay the graph's regions out in the order the step uses them.
pub(crate) fn plan(config: FlungGraphConfig) -> Result<(FlungArenaLayout, FlungBudget), String> {
    config.validate()?;
    let d = config.d_model;
    let rows = config.rows;
    let mut builder = LayoutBuilder::new();

    let x = builder.region(rows * d)?;
    let h = builder.region(rows * d)?;
    let h1 = builder.region(rows * d)?;
    let h2 = builder.region(rows * d)?;
    let qkv = builder.region(rows * 3 * d)?;
    let attn = builder.region(rows * d)?;
    let proj = builder.region(rows * d)?;
    let gate_up = builder.region(rows * 2 * config.mlp_hidden)?;
    let gated = builder.region(rows * config.mlp_hidden)?;
    let down = builder.region(rows * d)?;
    let logits = builder.region(rows * config.vocab)?;
    // One score row per query token: every head against every visible key.
    let scores = builder.region(rows * config.n_heads * config.sequence_length)?;
    // The (cos, sin) table the interleaved RoPE kernel reads.
    let rope = builder.region(config.context * config.head_dim)?;
    // The KV cache keeps every layer in one region, laid out as
    // [layer][context][d_model] so the cache write shader can address a
    // layer slot with its `layer` push constant.
    let cache_k = builder.region(config.depth * config.context * d)?;
    let cache_v = builder.region(config.depth * config.context * d)?;
    // Matmul scratch: the Q8 activation buffer, its scales, and the K-quant
    // variants the shared recorder still asks for.
    let width = config.max_projection_width();
    let q8 = builder.region(rows * width)?;
    let blocks = width.div_ceil(32);
    let q8_scales = builder.region(rows * blocks)?;
    let q4_1_sums = builder.region(rows * blocks)?;
    let k_blocks = width.div_ceil(256);
    let q8k = builder.region(rows * k_blocks * BLOCK_Q8K_BYTES / 4)?;
    // The Q8_K path keeps 16 F16 scales per 256-value block.
    let q8k_scales = builder.region(rows * k_blocks * 8)?;

    let bytes = builder.bytes();
    let kv_bytes = cache_k.size + cache_v.size;
    Ok((
        FlungArenaLayout {
            x,
            h,
            h1,
            h2,
            qkv,
            attn,
            proj,
            gate_up,
            gated,
            down,
            logits,
            scores,
            rope,
            cache_k,
            cache_v,
            q8,
            q8_scales,
            q4_1_sums,
            q8k,
            q8k_scales,
            bytes,
        },
        FlungBudget {
            arena_bytes: bytes,
            kv_bytes,
        },
    ))
}

/// What the whole graph costs in VRAM, and whether it fits.
///
/// `resident_bytes` is what the weights and the normalized embedding table
/// already hold on the device; the graph adds its arena on top of that.
pub(crate) fn fits(
    budget: FlungBudget,
    resident_bytes: usize,
    device_bytes: usize,
) -> Result<(), String> {
    let total = budget
        .arena_bytes
        .checked_add(resident_bytes)
        .ok_or("FLUNG graph budget overflow")?;
    if total > device_bytes {
        return Err(format!(
            "FLUNG device graph needs {total} bytes (arena {} + resident {resident_bytes}) \
             but the device has {device_bytes}",
            budget.arena_bytes
        ));
    }
    Ok(())
}

/// The projections one FLUNG layer needs, already resident on the device.
#[derive(Clone, Copy)]
pub(crate) struct FlungLayerBindings {
    pub(crate) qkv: OperatorBindings,
    pub(crate) proj: OperatorBindings,
    pub(crate) mlp_gate_up: OperatorBindings,
    pub(crate) mlp_down: OperatorBindings,
    /// The Q and K RMSNorm gammas, one buffer each.
    pub(crate) qk_norm: OperatorBindings,
}

/// The per-step vectors one FLUNG layer needs.
///
/// The modulation vectors are uploaded per step because they depend on the
/// noise level: `norm1`/`norm2` carry `(1 + scale)` and `shift`, and
/// `gate1`/`gate2` carry `gate - 1` so that the AdaLN modulation computes
/// `value * gate`.
#[derive(Clone, Copy)]
pub(crate) struct FlungStepBindings {
    pub(crate) norm1: OperatorBindings,
    pub(crate) norm2: OperatorBindings,
    pub(crate) gate1: OperatorBindings,
    pub(crate) gate2: OperatorBindings,
}

/// The FLUNG device graph: one arena, one command buffer per denoise step.
pub(crate) struct FlungDeviceGraph {
    ops: Qwen3Ops<'static>,
    buffers: UploadedBuffers,
    layout: FlungArenaLayout,
    config: FlungGraphConfig,
    layernorm_pipeline: usize,
}

impl FlungDeviceGraph {
    pub(crate) fn new(
        context: &'static VulkanContext,
        config: FlungGraphConfig,
    ) -> Result<Self, String> {
        let (layout, _budget) = plan(config)?;
        let mut ops = Qwen3Ops::new_device_local_with_size(context, layout.bytes, 512)
            .map_err(|error| error.to_string())?;
        // ArkTTS's shader is the fused LayerNorm with per-channel weight and
        // bias, which is exactly FLUNG's modulated LayerNorm once the caller
        // passes `w = 1 + scale` and `v = shift`.
        let layernorm_pipeline = ops
            .add_shader(include_bytes!("../../shaders/bin/arktts.spv"))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            ops,
            buffers: UploadedBuffers::new(context),
            layout,
            config,
            layernorm_pipeline,
        })
    }

    pub(crate) fn layout(&self) -> &FlungArenaLayout {
        &self.layout
    }

    pub(crate) fn config(&self) -> &FlungGraphConfig {
        &self.config
    }

    /// Upload a Q4_0 weight and bind it for the prepared-mode matmul.
    pub(crate) fn upload_q4_weight(
        &mut self,
        bytes: &[u8],
    ) -> Result<OperatorBindings, VulkanError> {
        let buffer = self.buffers.upload(bytes)?;
        self.ops.bind_weight_buffers_mode(
            &[buffer],
            &[GpuWeightFormat::Q4_0],
            GpuMatmulMode::Prepared,
        )
    }

    /// Upload the Q and K RMSNorm gammas of one layer.
    pub(crate) fn upload_qk_norm(
        &mut self,
        q_norm: &[f32],
        k_norm: &[f32],
    ) -> Result<OperatorBindings, VulkanError> {
        let q = self.buffers.upload_f32(q_norm)?;
        let k = self.buffers.upload_f32(k_norm)?;
        self.ops.bind_buffers(&[q, k])
    }

    /// Upload one per-step vector pair (scale, shift).
    pub(crate) fn upload_pair(
        &mut self,
        first: &[f32],
        second: &[f32],
    ) -> Result<OperatorBindings, VulkanError> {
        let a = self.buffers.upload_f32(first)?;
        let b = self.buffers.upload_f32(second)?;
        self.ops.bind_buffers(&[a, b])
    }

    pub(crate) fn upload_vector(
        &mut self,
        values: &[f32],
    ) -> Result<OperatorBindings, VulkanError> {
        let buffer = self.buffers.upload_f32(values)?;
        self.ops.bind_buffers(&[buffer])
    }

    /// Write the block's input into the arena. The residual stream starts as a
    /// copy of the input, so both regions get the same values.
    pub(crate) fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
        self.ops.write_f32(self.layout.x, values)?;
        self.ops.write_f32(self.layout.h, values)
    }

    pub(crate) fn read_output(&self, values: &mut [f32]) -> Result<(), VulkanError> {
        self.ops.read_f32_into(self.layout.h, values)
    }

    /// Record one layer into the caller's command buffer.
    ///
    /// The layer never leaves the device: the modulated LayerNorm, the four
    /// projections, the QK norm and RoPE, the cached attention and the MLP all
    /// read and write arena regions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_layer(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        past: usize,
        weights: &FlungLayerBindings,
        step: &FlungStepBindings,
    ) -> Result<(), VulkanError> {
        let d = self.config.d_model;
        let rows = self.config.rows;
        let hidden = self.config.mlp_hidden;
        // Modulated LayerNorm: x -> h1.
        self.record_layernorm(commands, step.norm1, self.layout.x, self.layout.h1, rows, d)?;
        // The fused QKV projection.
        self.record_matmul(
            commands,
            weights.qkv,
            self.layout.h1,
            self.layout.qkv,
            d,
            3 * d,
            rows,
        )?;
        // QK RMSNorm and the adjacent-pair RoPE, both inside the QKV row.
        self.ops.record_qk_norm_rope_interleaved_rows(
            commands,
            weights.qk_norm,
            self.layout.qkv,
            self.layout.qkv,
            self.config.n_heads,
            self.config.n_heads,
            self.config.head_dim,
            self.layout.rope,
            3 * d,
            3 * d,
            d,
            1e-6,
            true,
            true,
            rows,
        )?;
        // The K/V write and the attention over the whole cache.
        self.ops.record_diy_attention_full_layered(
            commands,
            self.layout.qkv,
            self.layout.cache_k,
            self.layout.cache_v,
            self.layout.q8,
            self.layout.scores,
            self.layout.attn,
            3 * d,
            self.config.n_heads,
            self.config.n_heads,
            self.config.head_dim,
            rows,
            layer,
            past,
            self.config.depth,
            self.config.context,
        )?;
        // The output projection and the gated residual.
        self.record_matmul(
            commands,
            weights.proj,
            self.layout.attn,
            self.layout.proj,
            d,
            d,
            rows,
        )?;
        self.ops
            .record_adaln_modulate_rows(commands, step.gate1, self.layout.proj, d, rows, d)?;
        self.ops
            .record_add_rows(commands, self.layout.h, self.layout.proj, d, rows)?;
        // The second modulated LayerNorm and the MLP.
        self.record_layernorm(commands, step.norm2, self.layout.h, self.layout.h2, rows, d)?;
        self.record_matmul(
            commands,
            weights.mlp_gate_up,
            self.layout.h2,
            self.layout.gate_up,
            d,
            2 * hidden,
            rows,
        )?;
        let gate = ArenaRegion {
            offset: self.layout.gate_up.offset,
            size: rows * hidden * 4,
        };
        let up = ArenaRegion {
            offset: self.layout.gate_up.offset + rows * hidden * 4,
            size: rows * hidden * 4,
        };
        self.ops.record_silu_mul_rows_into(
            commands,
            gate,
            up,
            self.layout.gated,
            hidden,
            rows,
            true,
        )?;
        self.record_matmul(
            commands,
            weights.mlp_down,
            self.layout.gated,
            self.layout.down,
            hidden,
            d,
            rows,
        )?;
        self.ops
            .record_adaln_modulate_rows(commands, step.gate2, self.layout.down, d, rows, d)?;
        self.ops
            .record_add_rows(commands, self.layout.h, self.layout.down, d, rows)?;
        Ok(())
    }

    fn record_layernorm(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        source: ArenaRegion,
        target: ArenaRegion,
        rows: usize,
        width: usize,
    ) -> Result<(), VulkanError> {
        // ArkTTS's LayerNorm op: source, target, row count and row width.
        let push = [
            7u32,
            (source.offset / 4) as u32,
            (target.offset / 4) as u32,
            0,
            rows as u32,
            width as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let max = 65535u32;
        let groups = (rows as u32).min(max);
        self.ops.record_custom(
            commands,
            self.layernorm_pipeline,
            Some(bindings),
            &push,
            [groups, (rows as u32).div_ceil(groups).max(1), 1],
        )
    }

    fn record_matmul(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        n_in: usize,
        n_out: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        // The Q4 kernels stage the activations in 32-row tiles.
        for start in (0..rows).step_by(32) {
            let count = (rows - start).min(32);
            let source = ArenaRegion {
                offset: input.offset + start * n_in * 4,
                size: count * n_in * 4,
            };
            let target = ArenaRegion {
                offset: output.offset + start * n_out * 4,
                size: count * n_out * 4,
            };
            self.ops.record_weight_matmul_rows(
                commands,
                bindings,
                source,
                self.layout.q8,
                self.layout.q8_scales,
                self.layout.q4_1_sums,
                self.layout.q8k,
                self.layout.q8k_scales,
                &[(target, n_out, n_out * 4)],
                n_in,
                count,
                n_in,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(rows: usize, context: usize) -> FlungGraphConfig {
        FlungGraphConfig {
            d_model: 3584,
            depth: 34,
            n_heads: 56,
            head_dim: 64,
            mlp_hidden: 9600,
            vocab: 151936,
            rows,
            context,
            sequence_length: context,
        }
    }

    #[test]
    fn every_region_is_aligned_and_inside_the_arena() {
        let (layout, budget) = plan(config(128, 141)).unwrap();
        let regions = [
            layout.x,
            layout.h,
            layout.h1,
            layout.h2,
            layout.qkv,
            layout.attn,
            layout.proj,
            layout.gate_up,
            layout.gated,
            layout.down,
            layout.logits,
            layout.scores,
            layout.rope,
            layout.cache_k,
            layout.cache_v,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_sums,
            layout.q8k,
            layout.q8k_scales,
        ];
        for region in regions {
            assert_eq!(region.offset % ALIGNMENT, 0, "offset {}", region.offset);
            assert!(
                region.offset + region.size <= budget.arena_bytes,
                "region {}..{} exceeds the arena",
                region.offset,
                region.offset + region.size
            );
        }
        assert_eq!(layout.bytes, budget.arena_bytes);
    }

    #[test]
    fn the_q4_graph_fits_an_eight_gib_card() {
        let (_, budget) = plan(config(128, 141)).unwrap();
        // Q4_0 weights (4.8 GB) plus the normalized embedding table (1.09 GB).
        let resident = 5_900_000_000usize;
        let device = 8_000_000_000usize;
        assert!(budget.arena_bytes < 400_000_000, "{}", budget.arena_bytes);
        fits(budget, resident, device).unwrap();
    }

    #[test]
    fn a_long_context_outgrows_the_card() {
        let (_, budget) = plan(config(128, 4096)).unwrap();
        assert!(budget.kv_bytes > 3_000_000_000, "{}", budget.kv_bytes);
        let resident = 5_900_000_000usize;
        let device = 8_000_000_000usize;
        let error = fits(budget, resident, device).unwrap_err();
        assert!(error.contains("FLUNG device graph needs"), "{error}");
    }

    #[test]
    fn a_block_that_does_not_fit_its_cache_is_rejected() {
        assert!(plan(config(64, 64)).is_ok());
        let bad = FlungGraphConfig {
            rows: 128,
            ..config(128, 64)
        };
        assert!(plan(bad).is_err());
    }
}
