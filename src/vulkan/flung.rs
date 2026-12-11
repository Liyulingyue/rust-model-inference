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
    ArenaRegion, GpuMatmulMode, GpuWeightFormat, GpuWeightLayout, OperatorBindings, Qwen3Ops,
    TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};

const ALIGNMENT: usize = 16;

/// The modulation vectors one layer needs per denoising step.
pub(crate) const MODULATION_VECTORS: usize = 6;

/// The slots of one layer's modulation block.
///
/// The order matches the modulation projection's output: the first norm's
/// shift and scale, the second norm's shift and scale, and the two residual
/// gates. The graph stores the weight of a norm as `1 + scale` and the gate
/// as `gate - 1`, because the shaders compute `value * (1 + scale)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModulationSlot {
    Norm1Weight,
    Norm1Shift,
    Norm2Weight,
    Norm2Shift,
    Gate1,
    Gate2,
}

impl ModulationSlot {
    fn index(self) -> usize {
        match self {
            ModulationSlot::Norm1Weight => 0,
            ModulationSlot::Norm1Shift => 1,
            ModulationSlot::Norm2Weight => 2,
            ModulationSlot::Norm2Shift => 3,
            ModulationSlot::Gate1 => 4,
            ModulationSlot::Gate2 => 5,
        }
    }
}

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
    pub(crate) gate: ArenaRegion,
    pub(crate) up: ArenaRegion,
    pub(crate) gated: ArenaRegion,
    pub(crate) down: ArenaRegion,
    pub(crate) logits: ArenaRegion,
    pub(crate) scores: ArenaRegion,
    pub(crate) rope: ArenaRegion,
    pub(crate) cache_k: ArenaRegion,
    pub(crate) cache_v: ArenaRegion,
    /// The per-layer delta copies the KV write shader writes alongside the
    /// cache. They are as large as the cache times the block length, so they
    /// need their own regions.
    pub(crate) delta_k: ArenaRegion,
    pub(crate) delta_v: ArenaRegion,
    /// The per-step modulation vectors of every layer.
    ///
    /// One layer needs six vectors of `d_model` values: the modulated
    /// LayerNorm weights and shifts of the two norms and the two residual
    /// gates. They change every denoising step, so they live in the arena and
    /// the host rewrites them in place; the descriptor sets that point at them
    /// are bound once.
    pub(crate) modulation: ArenaRegion,
    /// The normalised residual stream the output head reads.
    pub(crate) normed: ArenaRegion,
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
    // The SiLU-mul kernel reads the gate and the up projection from two
    // separate blocks, so the MLP weights are split in two and projected
    // into their own regions.
    let gate = builder.region(rows * config.mlp_hidden)?;
    let up = builder.region(rows * config.mlp_hidden)?;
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
    let delta_k = builder.region(config.depth * rows * d)?;
    let delta_v = builder.region(config.depth * rows * d)?;
    // Six vectors per layer: the two modulated LayerNorm weights and shifts
    // and the two residual gates.
    let modulation = builder.region(config.depth * MODULATION_VECTORS * d)?;
    // The normalised residual stream the output head reads.
    let normed = builder.region(rows * d)?;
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
            gate,
            up,
            gated,
            down,
            logits,
            scores,
            rope,
            cache_k,
            cache_v,
            delta_k,
            delta_v,
            modulation,
            normed,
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
    pub(crate) mlp_up: OperatorBindings,
    pub(crate) mlp_down: OperatorBindings,
    /// The Q and K RMSNorm gammas, one buffer each.
    pub(crate) qk_norm: OperatorBindings,
    /// Whether the projections were uploaded in the transposed float layout.
    /// Q4 weights are native; the F32 test weights are transposed.
    pub(crate) transposed: bool,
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

/// The weights one whole FLUNG block needs, already resident on the device.
pub(crate) struct FlungBlockWeights {
    /// One entry per layer.
    pub(crate) layers: Vec<FlungLayerBindings>,
    /// The output head, from the normalised residual stream to the vocabulary.
    pub(crate) head: OperatorBindings,
    /// Whether the head was uploaded in the transposed float layout.
    pub(crate) head_transposed: bool,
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

    /// The device this graph runs on.
    pub(crate) fn context(&self) -> &'static VulkanContext {
        self.ops.device()
    }

    /// The arena region that holds one layer's modulation vectors.
    pub(crate) fn modulation_region(&self, layer: usize, slot: ModulationSlot) -> ArenaRegion {
        let d = self.config.d_model;
        let index = layer * MODULATION_VECTORS + slot.index();
        ArenaRegion {
            offset: self.layout.modulation.offset + index * d * 4,
            size: d * 4,
        }
    }

    /// The whole modulation block of one layer, in slot order.
    ///
    /// The host writes the six vectors back to back, so one upload per layer
    /// replaces six.
    pub(crate) fn modulation_block(&self, layer: usize) -> ArenaRegion {
        let d = self.config.d_model;
        ArenaRegion {
            offset: self.layout.modulation.offset + layer * MODULATION_VECTORS * d * 4,
            size: MODULATION_VECTORS * d * 4,
        }
    }

    /// Bind one layer's modulation vectors.
    ///
    /// The bindings point at the arena, so they stay valid for the whole
    /// session: the host rewrites the vectors in place for every denoising
    /// step instead of allocating a new descriptor set per step.
    pub(crate) fn bind_step(&mut self, layer: usize) -> Result<FlungStepBindings, VulkanError> {
        let weight1 = self.modulation_region(layer, ModulationSlot::Norm1Weight);
        let shift1 = self.modulation_region(layer, ModulationSlot::Norm1Shift);
        let weight2 = self.modulation_region(layer, ModulationSlot::Norm2Weight);
        let shift2 = self.modulation_region(layer, ModulationSlot::Norm2Shift);
        let gate1 = self.modulation_region(layer, ModulationSlot::Gate1);
        let gate2 = self.modulation_region(layer, ModulationSlot::Gate2);
        Ok(FlungStepBindings {
            norm1: self.ops.bind_arena_regions(&[weight1, shift1])?,
            norm2: self.ops.bind_arena_regions(&[weight2, shift2])?,
            gate1: self.ops.bind_arena_regions(&[gate1])?,
            gate2: self.ops.bind_arena_regions(&[gate2])?,
        })
    }

    /// Write one layer's modulation vectors into the arena.
    ///
    /// `values` holds the six vectors in slot order: the two norm weights
    /// (`1 + scale`), the two norm shifts and the two residual gates
    /// (`gate - 1`).
    pub(crate) fn write_modulation(&self, layer: usize, values: &[f32]) -> Result<(), VulkanError> {
        let expected = MODULATION_VECTORS * self.config.d_model;
        if values.len() != expected {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG modulation block has {} values; expected {expected}",
                values.len()
            )));
        }
        self.ops.write_f32(self.modulation_block(layer), values)
    }

    /// Write every layer's modulation vectors in one upload.
    ///
    /// The blocks of the layers are neighbours in the arena, so the whole
    /// step's modulation is one copy instead of one per layer.
    pub(crate) fn write_modulation_step(&self, values: &[f32]) -> Result<(), VulkanError> {
        let expected = self.config.depth * MODULATION_VECTORS * self.config.d_model;
        if values.len() != expected {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG modulation step has {} values; expected {expected}",
                values.len()
            )));
        }
        self.ops.write_f32(self.layout.modulation, values)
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

    /// Upload the per-step modulated LayerNorm vectors.
    ///
    /// FLUNG modulates as `(1 + scale) * LayerNorm(x) + shift`, while the
    /// fused LayerNorm shader multiplies by its per-channel weight, so the
    /// weight that goes up is `1 + scale`.
    pub(crate) fn upload_modulated_norm(
        &mut self,
        scale: &[f32],
        shift: &[f32],
    ) -> Result<OperatorBindings, VulkanError> {
        let weight: Vec<f32> = scale.iter().map(|value| 1.0 + value).collect();
        let a = self.buffers.upload_f32(&weight)?;
        let b = self.buffers.upload_f32(shift)?;
        self.ops.bind_buffers(&[a, b])
    }

    /// Upload the per-step residual gate.
    ///
    /// The AdaLN modulation shader computes `value * (1 + scale)`, so the
    /// scale that goes up is `gate - 1` to land on `value * gate`.
    pub(crate) fn upload_gate(&mut self, gate: &[f32]) -> Result<OperatorBindings, VulkanError> {
        let scale: Vec<f32> = gate.iter().map(|value| value - 1.0).collect();
        let buffer = self.buffers.upload_f32(&scale)?;
        self.ops.bind_buffers(&[buffer])
    }

    /// The final LayerNorm has no modulation: its weight is one and its shift
    /// is zero.
    pub(crate) fn bind_head_norm(&mut self) -> Result<OperatorBindings, VulkanError> {
        let zeros = vec![0.0f32; self.config.d_model];
        self.upload_modulated_norm(&zeros, &zeros)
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

    /// Read any arena region, for the stage-by-stage oracle.
    pub(crate) fn read_region(
        &self,
        region: ArenaRegion,
        values: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.ops.read_f32_into(region, values)
    }

    /// Upload an F32 weight in the transposed layout the float kernel reads.
    pub(crate) fn upload_f32_weight(
        &mut self,
        values: &[f32],
        n_in: usize,
    ) -> Result<OperatorBindings, VulkanError> {
        let buffer = self.buffers.upload_f32_transposed(values, n_in)?;
        self.ops.bind_weight_buffers_mode_layout(
            &[buffer],
            &[GpuWeightFormat::F32],
            GpuMatmulMode::Prepared,
            GpuWeightLayout::Transposed,
        )
    }

    /// Fill the (cos, sin) table the interleaved RoPE kernel reads.
    pub(crate) fn write_rope(
        &self,
        positions: &[usize],
        head_dim: usize,
        theta: f64,
    ) -> Result<(), VulkanError> {
        let mut table = vec![0.0f32; positions.len() * head_dim];
        for (row, &position) in positions.iter().enumerate() {
            for lane in 0..head_dim / 2 {
                let angle = position as f64 * theta.powf(-2.0 * lane as f64 / head_dim as f64);
                table[row * head_dim + 2 * lane] = angle.cos() as f32;
                table[row * head_dim + 2 * lane + 1] = angle.sin() as f32;
            }
        }
        self.ops.write_f32(self.layout.rope, &table)
    }

    /// Record one layer into the caller's command buffer.
    ///
    /// The layer never leaves the device: the modulated LayerNorm, the four
    /// projections, the QK norm and RoPE, the cached attention and the MLP all
    /// read and write arena regions.
    ///
    /// `rows` is the number of rows the block really has; the arena is sized
    /// for a full block, so the tail of a short block is skipped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_layer(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        past: usize,
        rows: usize,
        weights: &FlungLayerBindings,
        step: &FlungStepBindings,
    ) -> Result<(), VulkanError> {
        let d = self.config.d_model;
        let hidden = self.config.mlp_hidden;
        self.record_norm1(commands, step, rows, d)?;
        self.record_qkv(commands, weights, rows, d)?;
        self.record_qk_norm_rope(commands, weights, rows, d)?;
        self.record_attention(commands, layer, past, rows, d)?;
        self.record_proj(commands, weights, rows, d)?;
        self.record_gate1(commands, step, rows, d)?;
        self.record_norm2(commands, step, rows, d)?;
        self.record_mlp(commands, weights, rows, d, hidden)?;
        self.record_gate2(commands, step, rows, d)?;
        Ok(())
    }

    /// The first modulated LayerNorm: the residual stream to the normed row.
    fn record_norm1(
        &self,
        commands: &TokenCommands<'_>,
        step: &FlungStepBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        // The modulated LayerNorm reads the residual stream, not the block's
        // input: every layer normalises what the layers before it left
        // behind.
        self.record_layernorm(commands, step.norm1, self.layout.h, self.layout.h1, rows, d)
    }

    /// The fused QKV projection.
    fn record_qkv(
        &self,
        commands: &TokenCommands<'_>,
        weights: &FlungLayerBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.record_matmul(
            commands,
            weights.qkv,
            self.layout.h1,
            self.layout.qkv,
            d,
            3 * d,
            rows,
            weights.transposed,
        )
    }

    /// The QK RMSNorm and the adjacent-pair RoPE, both inside the QKV row.
    fn record_qk_norm_rope(
        &self,
        commands: &TokenCommands<'_>,
        weights: &FlungLayerBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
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
        )
    }

    /// The K/V write and the attention over the whole cache.
    fn record_attention(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        past: usize,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.ops.record_diy_attention_full_layered(
            commands,
            self.layout.qkv,
            self.layout.cache_k,
            self.layout.cache_v,
            self.layout.delta_k,
            self.layout.delta_v,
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
        )
    }

    /// The output projection.
    fn record_proj(
        &self,
        commands: &TokenCommands<'_>,
        weights: &FlungLayerBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.record_matmul(
            commands,
            weights.proj,
            self.layout.attn,
            self.layout.proj,
            d,
            d,
            rows,
            weights.transposed,
        )
    }

    /// The first gated residual: the projection is scaled and added.
    fn record_gate1(
        &self,
        commands: &TokenCommands<'_>,
        step: &FlungStepBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.ops
            .record_adaln_modulate_rows(commands, step.gate1, self.layout.proj, d, rows, d)?;
        self.ops
            .record_add_rows(commands, self.layout.h, self.layout.proj, d, rows)
    }

    /// The second modulated LayerNorm.
    fn record_norm2(
        &self,
        commands: &TokenCommands<'_>,
        step: &FlungStepBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.record_layernorm(commands, step.norm2, self.layout.h, self.layout.h2, rows, d)
    }

    /// The MLP: the two projections, the gated product and the down projection.
    fn record_mlp(
        &self,
        commands: &TokenCommands<'_>,
        weights: &FlungLayerBindings,
        rows: usize,
        d: usize,
        hidden: usize,
    ) -> Result<(), VulkanError> {
        self.record_matmul(
            commands,
            weights.mlp_gate_up,
            self.layout.h2,
            self.layout.gate,
            d,
            hidden,
            rows,
            weights.transposed,
        )?;
        self.record_matmul(
            commands,
            weights.mlp_up,
            self.layout.h2,
            self.layout.up,
            d,
            hidden,
            rows,
            weights.transposed,
        )?;
        self.ops.record_silu_mul_rows_into(
            commands,
            self.layout.gate,
            self.layout.up,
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
            weights.transposed,
        )
    }

    /// The second gated residual.
    fn record_gate2(
        &self,
        commands: &TokenCommands<'_>,
        step: &FlungStepBindings,
        rows: usize,
        d: usize,
    ) -> Result<(), VulkanError> {
        self.ops
            .record_adaln_modulate_rows(commands, step.gate2, self.layout.down, d, rows, d)?;
        self.ops
            .record_add_rows(commands, self.layout.h, self.layout.down, d, rows)
    }

    /// Record a whole block into the caller's command buffer.
    ///
    /// The 34 layers, the final LayerNorm and the output head run back to
    /// back on the device: the residual stream, the QKV rows, the attention
    /// output and the logits never leave the arena, so one submit covers the
    /// whole denoising step.
    ///
    /// `past` is the number of tokens already in the KV cache. The block's own
    /// K/V are written at `past`, so a denoising block overwrites the slot its
    /// predecessor used and the clean block that follows overwrites it again.
    pub(crate) fn record_block(
        &self,
        commands: &TokenCommands<'_>,
        past: usize,
        rows: usize,
        weights: &FlungBlockWeights,
        steps: &[FlungStepBindings],
        head_norm: OperatorBindings,
        need_logits: bool,
    ) -> Result<(), VulkanError> {
        let d = self.config.d_model;
        if weights.layers.len() != self.config.depth {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG block has {} layers; expected {}",
                weights.layers.len(),
                self.config.depth
            )));
        }
        if steps.len() != self.config.depth {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG block has {} modulation steps; expected {}",
                steps.len(),
                self.config.depth
            )));
        }
        if rows == 0 || rows > self.config.rows {
            return Err(VulkanError::UnsupportedShape(format!(
                "FLUNG block has {rows} rows; the arena holds {}",
                self.config.rows
            )));
        }
        for (layer, (weights, step)) in weights.layers.iter().zip(steps).enumerate() {
            self.record_layer(commands, layer, past, rows, weights, step)?;
        }
        if !need_logits {
            return Ok(());
        }
        // The final LayerNorm has no modulation, so its weight is one and its
        // shift is zero.
        self.record_layernorm(
            commands,
            head_norm,
            self.layout.h,
            self.layout.normed,
            rows,
            d,
        )?;
        self.record_matmul(
            commands,
            weights.head,
            self.layout.normed,
            self.layout.logits,
            d,
            self.config.vocab,
            rows,
            weights.head_transposed,
        )?;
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
        // The shader reads the source at `a` and writes the target at `b`;
        // ArkTTS passes the target twice, so the third slot follows suit.
        let push = [
            7u32,
            (source.offset / 4) as u32,
            (target.offset / 4) as u32,
            (target.offset / 4) as u32,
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
        transposed: bool,
    ) -> Result<(), VulkanError> {
        if transposed {
            // The float kernel walks the weight row by row, so it takes a
            // tile of rows at a time.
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
                self.ops.record_transposed_float_matmul_rows(
                    commands,
                    bindings,
                    source,
                    &[(target, n_out, n_out * 4)],
                    n_in,
                    count,
                    n_in,
                )?;
            }
            return Ok(());
        }
        // The Q4 kernel tiles the tokens itself: 32 tokens per workgroup and
        // one dispatch per tile. Splitting the block here would turn one
        // dispatch into four small ones and leave the device underfilled.
        let source = ArenaRegion {
            offset: input.offset,
            size: rows * n_in * 4,
        };
        let target = ArenaRegion {
            offset: output.offset,
            size: rows * n_out * 4,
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
            rows,
            n_in,
        )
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

    /// The weights of one layer in the oracle fixture.
    struct LayerFixture {
        qkv: Vec<f32>,
        proj: Vec<f32>,
        mlp0: Vec<f32>,
        mlp1: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        norm1_scale: Vec<f32>,
        norm1_shift: Vec<f32>,
        norm2_scale: Vec<f32>,
        norm2_shift: Vec<f32>,
        gate1: Vec<f32>,
        gate2: Vec<f32>,
    }

    /// The six modulation vectors of one layer, in the graph's slot order.
    fn modulation_block(layer: &LayerFixture, d: usize) -> Vec<f32> {
        let mut block = vec![0.0f32; 6 * d];
        for index in 0..d {
            block[index] = 1.0 + layer.norm1_scale[index];
            block[d + index] = layer.norm1_shift[index];
            block[2 * d + index] = 1.0 + layer.norm2_scale[index];
            block[3 * d + index] = layer.norm2_shift[index];
            block[4 * d + index] = layer.gate1[index] - 1.0;
            block[5 * d + index] = layer.gate2[index] - 1.0;
        }
        block
    }

    /// The device block against the host reference.
    ///
    /// Two layers run back to back in one command buffer, so the residual
    /// stream of the second layer is what the first one left behind. The
    /// stages of the last layer match the host on the device: the modulated
    /// LayerNorm, the QKV projection, the QK RMSNorm with the adjacent-pair
    /// RoPE (the F16 staging of Q and K dominates its 4e-4) and the cached
    /// attention.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn a_block_matches_the_host_reference() {
        use crate::compute::ComputePolicy;
        use crate::ops::{f16_to_f32, f32_to_f16, rms_norm, silu_mul_approx_inplace};

        let context = ComputePolicy::Vulkan
            .context()
            .expect("Vulkan context")
            .expect("Vulkan device");
        // The tiled attention kernel is written for a 128-wide head, so the
        // fixture uses that width instead of a toy one.
        let config = FlungGraphConfig {
            d_model: 256,
            depth: 2,
            n_heads: 2,
            head_dim: 128,
            mlp_hidden: 512,
            vocab: 32,
            rows: 4,
            context: 8,
            sequence_length: 4,
        };
        let d = config.d_model;
        let heads = config.n_heads;
        let head_dim = config.head_dim;
        let hidden = config.mlp_hidden;
        let rows = config.rows;
        let theta = 10000.0f64;

        // Deterministic pseudo-random weights.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / 16_777_216.0) - 0.5
        };
        let mut layers = Vec::new();
        for _ in 0..config.depth {
            layers.push(LayerFixture {
                qkv: (0..3 * d * d).map(|_| next()).collect(),
                proj: (0..d * d).map(|_| next()).collect(),
                mlp0: (0..2 * hidden * d).map(|_| next()).collect(),
                mlp1: (0..d * hidden).map(|_| next()).collect(),
                q_norm: (0..head_dim).map(|_| next()).collect(),
                k_norm: (0..head_dim).map(|_| next()).collect(),
                norm1_scale: (0..d).map(|_| next()).collect(),
                norm1_shift: (0..d).map(|_| next()).collect(),
                norm2_scale: (0..d).map(|_| next()).collect(),
                norm2_shift: (0..d).map(|_| next()).collect(),
                gate1: (0..d).map(|_| next()).collect(),
                gate2: (0..d).map(|_| next()).collect(),
            });
        }
        let input: Vec<f32> = (0..rows * d).map(|_| next()).collect();
        let positions: Vec<usize> = (0..rows).collect();

        let mut graph = FlungDeviceGraph::new(context, config).expect("FLUNG device graph");
        let mut weights = Vec::new();
        let mut steps = Vec::new();
        for layer in &layers {
            weights.push(FlungLayerBindings {
                qkv: graph.upload_f32_weight(&layer.qkv, d).expect("qkv weight"),
                proj: graph
                    .upload_f32_weight(&layer.proj, d)
                    .expect("proj weight"),
                mlp_gate_up: graph
                    .upload_f32_weight(&layer.mlp0[..hidden * d], d)
                    .expect("mlp gate weight"),
                mlp_up: graph
                    .upload_f32_weight(&layer.mlp0[hidden * d..], d)
                    .expect("mlp up weight"),
                mlp_down: graph
                    .upload_f32_weight(&layer.mlp1, hidden)
                    .expect("mlp down weight"),
                qk_norm: graph
                    .upload_qk_norm(&layer.q_norm, &layer.k_norm)
                    .expect("qk norm"),
                transposed: true,
            });
            steps.push(graph.bind_step(weights.len() - 1).expect("bind step"));
        }
        for (index, layer) in layers.iter().enumerate() {
            graph
                .write_modulation(index, &modulation_block(layer, d))
                .expect("write modulation");
        }
        graph.write_input(&input).expect("write input");
        graph
            .write_rope(&positions, head_dim, theta)
            .expect("write rope");
        // The layers run one after the other, and every layer is checked
        // against the host before the next one starts: the first divergence
        // then names the layer and the stage.
        let mut host = input.clone();
        for (index, layer) in layers.iter().enumerate() {
            let commands = TokenCommands::begin(context).expect("command buffer");
            graph
                .record_layer(&commands, index, 0, rows, &weights[index], &steps[index])
                .expect("record layer");
            commands.submit_and_wait().expect("submit");
            let mut device = vec![0.0f32; rows * d];
            graph.read_output(&mut device).expect("read output");

            let (host_next, host_h1, host_qkv, host_q, host_k, host_attn) = host_layer(
                &config,
                &host,
                &layer.qkv,
                &layer.proj,
                &layer.mlp0,
                &layer.mlp1,
                &layer.q_norm,
                &layer.k_norm,
                &layer.norm1_scale,
                &layer.norm1_shift,
                &layer.norm2_scale,
                &layer.norm2_shift,
                &layer.gate1,
                &layer.gate2,
                &positions,
                theta,
            );
            // Stage-by-stage: the first divergence names the broken stage.
            let mut device_h1 = vec![0.0f32; rows * d];
            graph
                .read_region(graph.layout().h1, &mut device_h1)
                .expect("read h1");
            let h1_worst = device_h1
                .iter()
                .zip(&host_h1)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            let mut device_qkv = vec![0.0f32; rows * 3 * d];
            graph
                .read_region(graph.layout().qkv, &mut device_qkv)
                .expect("read qkv");
            // The device rotates Q and K in place, so only V is directly
            // comparable with the projection's own output.
            let mut value_worst = 0.0f32;
            for row in 0..rows {
                for column in 0..d {
                    value_worst = value_worst.max(
                        (device_qkv[row * 3 * d + 2 * d + column]
                            - host_qkv[row * 3 * d + 2 * d + column])
                            .abs(),
                    );
                }
            }
            // The Q and K halves carry the rope, so compare them with the
            // rotated reference instead.
            let mut qk_worst = 0.0f32;
            for row in 0..rows {
                for column in 0..d {
                    qk_worst = qk_worst
                        .max((device_qkv[row * 3 * d + column] - host_q[row * d + column]).abs())
                        .max(
                            (device_qkv[row * 3 * d + d + column] - host_k[row * d + column]).abs(),
                        );
                }
            }
            let mut device_attn = vec![0.0f32; rows * d];
            graph
                .read_region(graph.layout().attn, &mut device_attn)
                .expect("read attn");
            let attn_worst = device_attn
                .iter()
                .zip(&host_attn)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            let scale = host_next
                .iter()
                .fold(0.0f32, |peak, value| peak.max(value.abs()))
                .max(1.0);
            let worst = device
                .iter()
                .zip(&host_next)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, |worst, value| worst.max(value));
            // Every stage has to agree on its own, so a broken wiring is named
            // instead of showing up as one big difference at the end.
            let peak = |values: &[f32]| {
                values
                    .iter()
                    .fold(0.0f32, |peak, value| peak.max(value.abs()))
                    .max(1.0)
            };
            assert!(
                h1_worst <= 1e-3 * peak(&host_h1),
                "layer {index}: the modulated LayerNorm differs: {h1_worst}"
            );
            assert!(
                value_worst <= 1e-3 * peak(&host_qkv),
                "layer {index}: the QKV projection's value half differs: {value_worst}"
            );
            assert!(
                qk_worst <= 1e-2 * peak(&host_qkv),
                "layer {index}: the QK norm and rope differ: {qk_worst}"
            );
            assert!(
                attn_worst <= 1e-3 * peak(&host_attn),
                "layer {index}: the attention differs: {attn_worst}"
            );
            assert!(
                worst <= 2e-2 * scale,
                "layer {index}: the residual stream differs: {worst} (scale {scale})"
            );
            // The device path must not be a constant: a wrong wiring still
            // produces finite numbers.
            assert!(device.iter().all(|value| value.is_finite()));
            assert!(worst > 0.0, "the reference and the device agree exactly");
            host = host_next;
        }
    }

    /// Where a FLUNG denoising step's device time goes.
    ///
    /// The step is one command buffer with 34 layers in it, so the wall
    /// clock alone cannot say which operator is expensive. This records the
    /// operators one group at a time, repeats each group so the submit
    /// overhead is amortised, and prints the per-call cost and the share of
    /// the step.
    ///
    /// The groups are the ones `record_layer` records, so the numbers
    /// describe the real path rather than a separate model of it.
    ///
    /// Run it with:
    ///
    /// ```text
    /// cargo test --profile release-fast --features vulkan --lib \
    ///     vulkan::flung::tests::device_step_attribution -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn device_step_attribution() {
        use crate::compute::ComputePolicy;
        use crate::vulkan::ops::TokenCommands;

        let context = ComputePolicy::Vulkan
            .context()
            .expect("Vulkan context")
            .expect("Vulkan device");
        let rows = 128usize;
        // The prompt is 13 tokens, so the block attends to 13 + 128 keys.
        let past = 13usize;
        let config = FlungGraphConfig {
            rows,
            context: 256,
            sequence_length: 256,
            ..config(rows, 256)
        };
        let d = config.d_model;
        let hidden = config.mlp_hidden;
        let depth = config.depth;

        // A Q4_0 weight is 18 bytes per 32 values, so a row of `n_in` values
        // takes `n_in / 32 * 18` bytes. The values do not matter for the
        // timing, but the scales have to be a valid F16 so the kernel does
        // not produce NaNs and the driver does not take a slow path.
        let q4_weight = |n_in: usize, n_out: usize| -> Vec<u8> {
            let mut bytes = vec![0u8; n_out * (n_in / 32) * 18];
            for row in 0..n_out {
                for block in 0..(n_in / 32) {
                    let offset = (row * (n_in / 32) + block) * 18;
                    // A small positive F16 scale: 0x2400 is 0.0625.
                    bytes[offset] = 0x00;
                    bytes[offset + 1] = 0x24;
                    for value in bytes[offset + 2..offset + 18].iter_mut() {
                        *value = 0x21;
                    }
                }
            }
            bytes
        };

        let mut graph = FlungDeviceGraph::new(context, config).expect("FLUNG device graph");
        let mut layers = Vec::new();
        for _ in 0..depth {
            layers.push(FlungLayerBindings {
                qkv: graph
                    .upload_q4_weight(&q4_weight(d, 3 * d))
                    .expect("qkv weight"),
                proj: graph
                    .upload_q4_weight(&q4_weight(d, d))
                    .expect("proj weight"),
                mlp_gate_up: graph
                    .upload_q4_weight(&q4_weight(d, hidden))
                    .expect("mlp gate weight"),
                mlp_up: graph
                    .upload_q4_weight(&q4_weight(d, hidden))
                    .expect("mlp up weight"),
                mlp_down: graph
                    .upload_q4_weight(&q4_weight(hidden, d))
                    .expect("mlp down weight"),
                qk_norm: graph
                    .upload_qk_norm(
                        &vec![1.0f32; config.head_dim],
                        &vec![1.0f32; config.head_dim],
                    )
                    .expect("qk norm"),
                transposed: false,
            });
        }
        let steps: Vec<FlungStepBindings> = (0..depth)
            .map(|layer| graph.bind_step(layer).expect("bind step"))
            .collect();
        // The modulation vectors have to be in the arena before the LayerNorms
        // read them.
        for layer in 0..depth {
            let values = vec![1.0f32; MODULATION_VECTORS * d];
            graph
                .write_modulation(layer, &values)
                .expect("write modulation");
        }
        let positions: Vec<usize> = (0..rows).collect();
        graph
            .write_rope(&positions, config.head_dim, 10000.0)
            .expect("rope");
        graph.write_input(&vec![0.0f32; rows * d]).expect("input");

        // The output head is not part of a layer, so it is measured on its own.
        let head = graph
            .upload_q4_weight(&q4_weight(d, config.vocab))
            .expect("head weight");
        let head_norm = graph.bind_head_norm().expect("head norm");

        /// Time one operator group by repeating it in one command buffer.
        fn time_group(
            context: &'static VulkanContext,
            repeats: usize,
            record: impl Fn(&TokenCommands<'_>) -> Result<(), VulkanError>,
        ) -> f64 {
            // Warm the pipeline up so the first dispatch is not the slow one.
            for _ in 0..3 {
                let commands = TokenCommands::begin(context).expect("command buffer");
                record(&commands).expect("record");
                commands.submit_and_wait().expect("submit");
            }
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let commands = TokenCommands::begin(context).expect("command buffer");
                for _ in 0..repeats {
                    record(&commands).expect("record");
                }
                let started = std::time::Instant::now();
                commands.submit_and_wait().expect("submit");
                let elapsed = started.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
                best = best.min(elapsed);
            }
            best
        }

        const REPEATS: usize = 8;
        let layer = &layers[0];
        let step = &steps[0];
        let groups: Vec<(&str, usize, f64)> = vec![
            (
                "modulated LayerNorm",
                depth * 2,
                time_group(context, REPEATS, |commands| {
                    graph.record_norm1(commands, step, rows, d)
                }),
            ),
            (
                "QKV projection",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.record_qkv(commands, layer, rows, d)
                }),
            ),
            (
                "QK norm + rope",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.record_qk_norm_rope(commands, layer, rows, d)
                }),
            ),
            (
                "attention (write + scores + softmax + values)",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.record_attention(commands, 0, past, rows, d)
                }),
            ),
            (
                "output projection",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.record_proj(commands, layer, rows, d)
                }),
            ),
            (
                "gated residual (scale + add)",
                depth * 2,
                time_group(context, REPEATS, |commands| {
                    graph.record_gate1(commands, step, rows, d)
                }),
            ),
            (
                "MLP gate + up projections",
                depth * 2,
                time_group(context, REPEATS, |commands| {
                    graph.record_matmul(
                        commands,
                        layer.mlp_gate_up,
                        graph.layout().h2,
                        graph.layout().gate,
                        d,
                        hidden,
                        rows,
                        false,
                    )
                }),
            ),
            (
                "SwiGLU product",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.ops.record_silu_mul_rows_into(
                        commands,
                        graph.layout().gate,
                        graph.layout().up,
                        graph.layout().gated,
                        hidden,
                        rows,
                        true,
                    )
                }),
            ),
            (
                "MLP down projection",
                depth,
                time_group(context, REPEATS, |commands| {
                    graph.record_matmul(
                        commands,
                        layer.mlp_down,
                        graph.layout().gated,
                        graph.layout().down,
                        hidden,
                        d,
                        rows,
                        false,
                    )
                }),
            ),
            (
                "output head",
                1,
                time_group(context, 1, |commands| {
                    graph.record_matmul(
                        commands,
                        head,
                        graph.layout().normed,
                        graph.layout().logits,
                        d,
                        config.vocab,
                        rows,
                        false,
                    )
                }),
            ),
        ];

        // The whole block, recorded the way the sampler records it.
        let whole = time_group(context, 1, |commands| {
            graph.record_block(
                commands,
                past,
                rows,
                &FlungBlockWeights {
                    layers: layers.clone(),
                    head,
                    head_transposed: false,
                },
                &steps,
                head_norm,
                true,
            )
        });

        println!("\nFLUNG device step, {rows} rows, {depth} layers, past={past}");
        println!("op                                        per call   calls    total");
        let mut total = 0.0;
        for (name, calls, each) in &groups {
            let sum = each * *calls as f64;
            total += sum;
            println!("{name:38} {each:8.3} ms {calls:6} {sum:8.1} ms",);
        }
        println!(
            "{:<38} {:>8}        {:>6} {:8.1} ms",
            "measured groups", "", "", total
        );
        println!(
            "{:<38} {:>8}        {:>6} {:8.1} ms",
            "one whole block", "", "", whole
        );
        println!(
            "\nthe groups account for {:.1}% of the block",
            total / whole * 100.0
        );
    }

    /// How much the weight layout costs the tiled matmul.
    ///
    /// The tiled kernel gives every lane its own output row and walks that
    /// row's blocks, so a warp reads 64 sectors that are one row apart. The
    /// Q8_0 path has a transposed layout that turns the tile into one
    /// contiguous run, and the Q4_0 path has no such twin -- which is what
    /// this measures: the same shape, the same kernel family, the two
    /// layouts.
    ///
    /// The narrow output column is the control: its weight is a few megabytes,
    /// so it stays in the cache and the kernel is not waiting on memory. If
    /// the wide column is slower per multiply, the kernel is memory bound and
    /// the layout is the lever; if the two rates match, the kernel is limited
    /// by its arithmetic and the layout will not help.
    ///
    /// Run it with:
    ///
    /// ```text
    /// cargo test --profile release-fast --features vulkan --lib \
    ///     vulkan::flung::tests::device_matmul_layout -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn device_matmul_layout() {
        use crate::compute::ComputePolicy;
        use crate::vulkan::ops::{GpuMatmulMode, GpuWeightFormat, GpuWeightLayout, TokenCommands};

        let context = ComputePolicy::Vulkan
            .context()
            .expect("Vulkan context")
            .expect("Vulkan device");
        let rows = 128usize;
        let config = FlungGraphConfig {
            rows,
            context: 256,
            sequence_length: 256,
            ..config(rows, 256)
        };
        let mut graph = FlungDeviceGraph::new(context, config).expect("FLUNG device graph");

        /// Bind a weight in one of the layouts and time the matmul.
        let mut measure =
            |n_in: usize, n_out: usize, format: GpuWeightFormat, transposed: bool| -> f64 {
                // A Q8_0 weight is an f16 scale and 32 int8 values per block, a
                // Q4_0 weight an f16 scale and 32 four-bit values.
                let block_bytes = match format {
                    GpuWeightFormat::Q8_0 => 34usize,
                    _ => 18usize,
                };
                let bytes: Vec<u8> = (0..n_out * (n_in / 32) * block_bytes)
                    .map(|index| if index % block_bytes < 2 { 0x00 } else { 0x21 })
                    .collect();
                let bytes = if transposed {
                    crate::vulkan::q8_layout::transpose_q8_0_weight(&bytes, n_in, n_out)
                } else {
                    bytes
                };
                let bindings = graph
                    .ops
                    .bind_weight_buffers_mode_layout(
                        &[graph.buffers.upload(&bytes).expect("weight")],
                        &[format],
                        GpuMatmulMode::Prepared,
                        if transposed {
                            GpuWeightLayout::Transposed
                        } else {
                            GpuWeightLayout::Native
                        },
                    )
                    .expect("binding");
                let input = ArenaRegion {
                    offset: graph.layout.h1.offset,
                    size: rows * n_in * 4,
                };
                let output = ArenaRegion {
                    offset: graph.layout.qkv.offset,
                    size: rows * n_out * 4,
                };
                let record = |commands: &TokenCommands<'_>| {
                    graph.ops.record_weight_matmul_rows(
                        commands,
                        bindings,
                        input,
                        graph.layout.q8,
                        graph.layout.q8_scales,
                        graph.layout.q4_1_sums,
                        graph.layout.q8k,
                        graph.layout.q8k_scales,
                        &[(output, n_out, n_out * 4)],
                        n_in,
                        rows,
                        n_in,
                    )
                };
                for _ in 0..3 {
                    let commands = TokenCommands::begin(context).expect("command buffer");
                    record(&commands).expect("record");
                    commands.submit_and_wait().expect("submit");
                }
                let mut best = f64::INFINITY;
                for _ in 0..5 {
                    let commands = TokenCommands::begin(context).expect("command buffer");
                    for _ in 0..8 {
                        record(&commands).expect("record");
                    }
                    let started = std::time::Instant::now();
                    commands.submit_and_wait().expect("submit");
                    best = best.min(started.elapsed().as_secs_f64() * 1000.0 / 8.0);
                }
                best
            };

        println!(
            "
tiled matmul, {rows} rows"
        );
        println!(
            "format / layout          n_in    n_out     weight  workgroups  per call     GMAC/s"
        );
        let mut report = |label: &str, n_in: usize, n_out: usize, ms: f64| {
            let mac = 2.0 * rows as f64 * n_in as f64 * n_out as f64 / 1e9;
            let weight = n_in as f64 * n_out as f64 * 0.5625 / 1e6;
            // One workgroup per 64 output columns and 32-row token tile.
            let groups = n_out.div_ceil(64) * rows.div_ceil(32);
            println!(
                "{label:24} {n_in:6} {n_out:6} {weight:8.1} MB {groups:10} {ms:8.3} ms {:9.0}",
                mac / ms * 1000.0
            );
        };
        // The three Q4_0 rows separate the possible limits: the first is the
        // real shape, the second keeps the workgroups and shrinks the weight
        // until it fits in the cache, and the third keeps the weight small
        // but leaves the device half empty.
        report(
            "Q4_0 native (real)",
            3584,
            10752,
            measure(3584, 10752, GpuWeightFormat::Q4_0, false),
        );
        report(
            "Q4_0 native (cached)",
            512,
            10752,
            measure(512, 10752, GpuWeightFormat::Q4_0, false),
        );
        report(
            "Q4_0 native (underfilled)",
            3584,
            1024,
            measure(3584, 1024, GpuWeightFormat::Q4_0, false),
        );
        report(
            "Q8_0 native (real)",
            3584,
            10752,
            measure(3584, 10752, GpuWeightFormat::Q8_0, false),
        );
        report(
            "Q8_0 transposed (real)",
            3584,
            10752,
            measure(3584, 10752, GpuWeightFormat::Q8_0, true),
        );
    }

    /// The host reference for one FLUNG layer.
    ///
    /// It mirrors the official implementation: a modulated LayerNorm, the
    /// fused QKV projection, the QK RMSNorm with the adjacent-pair RoPE, the
    /// attention over the block, the gated residual and the SwiGLU MLP. The
    /// device rounds Q and K to F16 when it stages them, so the reference does
    /// the same.
    #[allow(clippy::too_many_arguments)]
    fn host_layer(
        config: &FlungGraphConfig,
        input: &[f32],
        qkv_w: &[f32],
        proj_w: &[f32],
        mlp0_w: &[f32],
        mlp1_w: &[f32],
        q_norm: &[f32],
        k_norm: &[f32],
        norm1_scale: &[f32],
        norm1_shift: &[f32],
        norm2_scale: &[f32],
        norm2_shift: &[f32],
        gate1: &[f32],
        gate2: &[f32],
        positions: &[usize],
        theta: f64,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use crate::ops::{f16_to_f32, f32_to_f16, rms_norm, silu_mul_approx_inplace};
        let d = config.d_model;
        let heads = config.n_heads;
        let head_dim = config.head_dim;
        let hidden = config.mlp_hidden;
        let rows = config.rows;

        let matmul = |input: &[f32], rows: usize, weight: &[f32], n_in: usize, n_out: usize| {
            let mut output = vec![0.0f32; rows * n_out];
            for row in 0..rows {
                for out in 0..n_out {
                    let mut sum = 0.0f32;
                    for index in 0..n_in {
                        sum += input[row * n_in + index] * weight[out * n_in + index];
                    }
                    output[row * n_out + out] = sum;
                }
            }
            output
        };
        let layernorm = |row: &[f32], scale: &[f32], shift: &[f32]| {
            let width = row.len();
            let mean = row.iter().sum::<f32>() / width as f32;
            let variance = row
                .iter()
                .map(|value| {
                    let centered = *value - mean;
                    centered * centered
                })
                .sum::<f32>()
                / width as f32;
            let norm = 1.0 / (variance + 1e-6).sqrt();
            // FLUNG modulates as `(1 + scale) * LayerNorm(x) + shift`.
            (0..width)
                .map(|index| (row[index] - mean) * norm * (1.0 + scale[index]) + shift[index])
                .collect::<Vec<f32>>()
        };

        // Modulated LayerNorm, then the fused QKV projection.
        let mut hidden_state = input.to_vec();
        let normalized: Vec<f32> = (0..rows)
            .flat_map(|row| {
                layernorm(
                    &hidden_state[row * d..(row + 1) * d],
                    norm1_scale,
                    norm1_shift,
                )
            })
            .collect();
        let qkv = matmul(&normalized, rows, qkv_w, d, 3 * d);

        // QK RMSNorm and the adjacent-pair RoPE.
        let mut queries = vec![0.0f32; rows * d];
        let mut keys = vec![0.0f32; rows * d];
        let mut values = vec![0.0f32; rows * d];
        let mut scratch = vec![0.0f32; head_dim];
        for row in 0..rows {
            for head in 0..heads {
                let base = row * d + head * head_dim;
                // The projection row is `Q | K | V`, so the Q and K spans
                // start at `row * 3 * d` and `row * 3 * d + d`.
                rms_norm(
                    &qkv[row * 3 * d + head * head_dim..row * 3 * d + head * head_dim + head_dim],
                    &q_norm,
                    &mut scratch,
                    1e-6,
                );
                queries[base..base + head_dim].copy_from_slice(&scratch);
                rms_norm(
                    &qkv[row * 3 * d + d + head * head_dim
                        ..row * 3 * d + d + head * head_dim + head_dim],
                    &k_norm,
                    &mut scratch,
                    1e-6,
                );
                keys[base..base + head_dim].copy_from_slice(&scratch);
            }
            for head in 0..heads {
                let base = row * d + head * head_dim;
                for lane in 0..head_dim / 2 {
                    let angle =
                        positions[row] as f64 * theta.powf(-2.0 * lane as f64 / head_dim as f64);
                    let (cosine, sine) = (angle.cos() as f32, angle.sin() as f32);
                    let first = base + 2 * lane;
                    let (a, b) = (queries[first], queries[first + 1]);
                    queries[first] = a * cosine - b * sine;
                    queries[first + 1] = a * sine + b * cosine;
                    let (a, b) = (keys[first], keys[first + 1]);
                    keys[first] = a * cosine - b * sine;
                    keys[first + 1] = a * sine + b * cosine;
                }
            }
            // The QKV row is `Q | K | V`, so V starts two widths into the
            // row, not one.
            values[row * d..(row + 1) * d]
                .copy_from_slice(&qkv[row * 3 * d + 2 * d..row * 3 * d + 3 * d]);
        }
        // The device stages Q and K through F16.
        for value in queries.iter_mut().chain(keys.iter_mut()) {
            *value = f16_to_f32(f32_to_f16(*value));
        }

        // Attention over the block.
        let mut attention = vec![0.0f32; rows * d];
        for row in 0..rows {
            for head in 0..heads {
                let base = row * d + head * head_dim;
                let mut scores = vec![0.0f32; rows];
                for key in 0..rows {
                    let key_base = key * d + head * head_dim;
                    let mut sum = 0.0f32;
                    for index in 0..head_dim {
                        sum += queries[base + index] * keys[key_base + index];
                    }
                    scores[key] = sum / (head_dim as f32).sqrt();
                }
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0f32;
                for score in scores.iter_mut() {
                    *score = (*score - maximum).exp();
                    total += *score;
                }
                for score in scores.iter_mut() {
                    *score /= total;
                }
                for key in 0..rows {
                    let key_base = key * d + head * head_dim;
                    for index in 0..head_dim {
                        attention[base + index] += scores[key] * values[key_base + index];
                    }
                }
            }
        }

        // The output projection and the gated residual.
        let projected = matmul(&attention, rows, proj_w, d, d);
        for row in 0..rows {
            for index in 0..d {
                hidden_state[row * d + index] += gate1[index] * projected[row * d + index];
            }
        }
        // The second modulated LayerNorm and the MLP.
        let normalized2: Vec<f32> = (0..rows)
            .flat_map(|row| {
                layernorm(
                    &hidden_state[row * d..(row + 1) * d],
                    norm2_scale,
                    norm2_shift,
                )
            })
            .collect();
        let gate_up = matmul(&normalized2, rows, mlp0_w, d, 2 * hidden);
        let mut gated = vec![0.0f32; rows * hidden];
        let mut gate_up = gate_up;
        for row in 0..rows {
            let (gate, up) = gate_up[row * 2 * hidden..(row + 1) * 2 * hidden].split_at_mut(hidden);
            silu_mul_approx_inplace(gate, up);
            gated[row * hidden..(row + 1) * hidden].copy_from_slice(up);
        }
        let down = matmul(&gated, rows, mlp1_w, hidden, d);
        for row in 0..rows {
            for index in 0..d {
                hidden_state[row * d + index] += gate2[index] * down[row * d + index];
            }
        }
        (hidden_state, normalized, qkv, queries, keys, attention)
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
            layout.gate,
            layout.up,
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
