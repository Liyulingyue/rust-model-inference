//! Dense command recording shared by model adapters. No step submits or reads back.
use super::file_weights::{FileWeights, WeightRange};
use super::ops::{
    fill_rope_coefficients, ArenaLayout, ArenaRegion, AttentionMode, ExpertSelection, ExternalKv,
    ExternalKvCache, GpuMatmulMode, GpuMatmulSpec, GpuPrecision, GpuWeightFormat, KvPlacement,
    OperatorBindings, Qwen3Ops, RopeLayout, TokenCommands,
};
use super::{GpuBuffer, VulkanContext, VulkanError};
use crate::compute::dense::{run_dense_layer, DenseMatrix, DenseNorm, DenseOp, DenseTensor};
use crate::compute::linear::LinearMode;
use crate::compute::state::TokenCommitState;
use crate::core::tensor::GGMLType;
use crate::ops::kernel::Weight;

#[derive(Clone, Copy)]
pub(crate) struct DenseShape {
    pub n_embd: usize,
    pub n_ff: usize,
    /// Logical layers: the layers that own a KV slot.
    ///
    /// For a loop architecture this is the physical layer count times the
    /// number of loops (Nanbeige: 22 physical weights, 44 logical layers).
    pub n_layer: usize,
    /// Physical weight sets. A loop architecture repeats the same weights
    /// over `n_layer / n_physical_layer` logical layers, so the weights are
    /// uploaded once and every logical layer reuses them.
    pub n_physical_layer: usize,
    /// The residual stream is RMS-normalised at the end of every loop but
    /// the last, between the loops.
    pub loop_final_norm: bool,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub eps: f32,
    pub has_qk_norm: bool,
    pub vocab: usize,
    pub freq_base: f32,
    pub rope_layout: RopeLayout,
    /// Qwen3-VL's M-RoPE section sizes. `Some` means the per-row rope table
    /// is built with the 4D axis rule instead of the plain NeoX one; the
    /// rotation itself stays split-half, so the shader mode is unchanged.
    pub rope_mrope_sections: Option<[i32; 4]>,
    /// How many DeepStack planes are injected at the end of the first
    /// layers. Zero for every architecture without DeepStack.
    pub n_deepstack_layers: usize,
    pub approximate_silu_multiline: bool,
    pub attention_mode: AttentionMode,
    pub compensated_rms_norm: bool,
    /// Whether the F32 KV attention sums in the CPU's order.
    ///
    /// The compensated sums are the more accurate ones, but the models that
    /// compare against the CPU need the CPU's order to agree with it bit
    /// for bit. False keeps the compensated sums.
    pub f32_kv_cpu_reductions: bool,
}

#[derive(Clone, Copy)]
struct Projection {
    bindings: OperatorBindings,
    transposed: bool,
}

/// One dispatch's worth of projections.
///
/// The projections of a group read one activation. The device kernels can
/// read several weight matrices in one dispatch when their formats agree --
/// the kernel has a slot per matrix -- so a group is split into parts: one
/// part per dispatch, and the projections of a part share a format.
#[derive(Clone, Copy)]
struct ProjectionPart {
    /// The weights: one buffer per projection of this part.
    projection: Projection,
    /// How many projections this part covers.
    count: usize,
}

/// The projections of one dense matmul group, split into the dispatches
/// that record them.
#[derive(Clone, Copy)]
struct ProjectionGroup {
    parts: [ProjectionPart; 3],
    len: usize,
}

impl ProjectionGroup {
    /// Every projection in one dispatch.
    fn grouped(projection: Projection, count: usize) -> Self {
        Self {
            parts: [ProjectionPart { projection, count }; 3],
            len: 1,
        }
    }

    /// One dispatch per projection.
    fn split(projections: &[Projection]) -> Self {
        let mut parts = [ProjectionPart {
            projection: projections[0],
            count: 1,
        }; 3];
        for (slot, &projection) in projections.iter().enumerate() {
            parts[slot] = ProjectionPart {
                projection,
                count: 1,
            };
        }
        Self {
            parts,
            len: projections.len(),
        }
    }

    /// Build the group from its parts, in projection order.
    fn from_parts(parts: Vec<ProjectionPart>) -> Self {
        let mut array = [parts[0]; 3];
        for (slot, part) in parts.iter().enumerate() {
            array[slot] = *part;
        }
        Self {
            parts: array,
            len: parts.len(),
        }
    }

    /// The parts, in projection order.
    fn parts(&self) -> &[ProjectionPart] {
        &self.parts[..self.len]
    }

    /// How many dispatches the group takes.
    fn len(&self) -> usize {
        self.len
    }
}

struct LayerBindings {
    attn_norm: OperatorBindings,
    qkv: ProjectionGroup,
    qk_norm: OperatorBindings,
    wo: ProjectionGroup,
    ffn_norm: OperatorBindings,
    gate_up: ProjectionGroup,
    down: ProjectionGroup,
}

/// Record one projection: one dispatch.
///
/// The vocabulary projection is recorded on its own rather than as a group,
/// so it keeps the two-word output shape.
fn record_weights(
    ops: &Qwen3Ops<'_>,
    layout: &ArenaLayout,
    commands: &TokenCommands<'_>,
    projection: Projection,
    input: ArenaRegion,
    outputs: &[(ArenaRegion, usize)],
    n_in: usize,
    rows: usize,
) -> Result<(), VulkanError> {
    let outputs: Vec<(ArenaRegion, usize, usize)> = outputs
        .iter()
        .map(|&(region, width)| {
            Ok((
                region,
                width,
                width.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
            ))
        })
        .collect::<Result<_, VulkanError>>()?;
    record_weight_part(
        ops, layout, commands, projection, input, &outputs, n_in, rows,
    )
}

/// Record one part: the projections it covers, in one dispatch.
///
/// The part quantizes the activation itself; the parts after it read the
/// bytes it wrote (see `record_projection_group`).
///
/// The transposed float path keeps its own layout, so it cannot share the
/// activation: it reads the input in the transposed arrangement, which the
/// quantization does not produce.
fn record_weight_part(
    ops: &Qwen3Ops<'_>,
    layout: &ArenaLayout,
    commands: &TokenCommands<'_>,
    projection: Projection,
    input: ArenaRegion,
    outputs: &[(ArenaRegion, usize, usize)],
    n_in: usize,
    rows: usize,
) -> Result<(), VulkanError> {
    if projection.transposed {
        return ops.record_transposed_float_matmul_rows(
            commands,
            projection.bindings,
            input,
            outputs,
            n_in,
            rows,
            n_in,
        );
    }
    ops.record_weight_matmul_rows(
        commands,
        projection.bindings,
        input,
        layout.q8,
        layout.q8_scales,
        layout.q4_1_input_sums,
        layout.q8k,
        layout.q8k_scales,
        outputs,
        n_in,
        rows,
        n_in,
    )
}

/// Whether a dense projection group shares one quantization.
///
/// **Off by default**: sharing removes 9% of the decode's dispatches, and the
/// end-to-end measurement says that is worth 0.6% -- inside the spread of two
/// runs (TODO-149 事实十六). The switch stays because it is how that
/// measurement is reproduced, and because a machine with a more expensive
/// per-dispatch cost would want it.
///
/// Read once: the hot path is a decode step.
fn dense_shared_quantize_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RMI_VULKAN_DENSE_SHARED_QUANTIZE")
            .ok()
            .map(|value| value != "0")
            .unwrap_or(false)
    })
}

/// Whether the projections of a group that share a weight format are read in
/// one dispatch.
///
/// The kernel has a slot per weight matrix, so the Q and K projections (both
/// Q4_K in a Q4_K_M model) can be read by one dispatch instead of two. The
/// point is not the dispatch count -- the decode's dispatches are cheap
/// (TODO-149 事实十六) -- but the **grid**: one dispatch covers more
/// workgroups, and a cold weight matrix is read faster the more of them
/// there are (37 GB/s at 64 workgroups, 128 GB/s at 512).
///
/// **On by default**: the end-to-end measurement says +3.7% (Q5_K_M) and
/// +3.9% (Q4_K_M) on the RTX 3060 Ti, with the output byte for byte the
/// same. The switch is how that measurement is reproduced, and how a device
/// that disagrees with it opts out.
///
/// Read once: the hot path is a decode step.
fn dense_group_projections_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RMI_VULKAN_DENSE_GROUP_PROJECTIONS")
            .ok()
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// The maximal runs of one weight format, in projection order.
///
/// A Q4_K_M model has Q and K in Q4_K and V in Q6_K, so its attention
/// projections fall into the runs [Q, K] and [V]: the first run is one
/// dispatch and the second another.
fn format_runs(matrices: &[DenseWeight<'_>]) -> Vec<Vec<usize>> {
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for (index, matrix) in matrices.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if matrices[run[0]].ggml_type == matrix.ggml_type => run.push(index),
            _ => runs.push(vec![index]),
        }
    }
    runs
}

/// Record a group of projections over one activation.
///
/// The group's parts are the dispatches it takes: one part per dispatch, and
/// the projections of a part share a weight format.
///
/// The parts read one activation, so the first part quantizes it and the
/// others read the bytes it wrote. That is one quantization instead of one
/// per part, and a quantization is a dispatch and a barrier.
///
/// The sharing is per format family: the K-quant family reads the Q8_K
/// activation and the block-Q8 family reads the Q8_0 one, and a group that
/// mixes the two cannot share.
fn record_projection_group(
    ops: &Qwen3Ops<'_>,
    layout: &ArenaLayout,
    commands: &TokenCommands<'_>,
    group: &ProjectionGroup,
    input: ArenaRegion,
    outputs: &[(ArenaRegion, usize)],
    n_in: usize,
    rows: usize,
) -> Result<(), VulkanError> {
    // Each part writes its own output regions; the regions are built here
    // and moved into the iterator, so nothing borrows a local that the call
    // outlives.
    let mut per_part: Vec<Vec<(ArenaRegion, usize, usize)>> = Vec::with_capacity(group.len);
    let mut index = 0;
    for part in group.parts() {
        let mut regions = Vec::with_capacity(part.count);
        for &(region, width) in &outputs[index..index + part.count] {
            regions.push((
                region,
                width,
                width.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
            ));
        }
        index += part.count;
        per_part.push(regions);
    }
    // One part needs no sharing: it quantizes the activation itself.
    //
    // The sharing is a measurement switch: `RMI_VULKAN_DENSE_SHARED_QUANTIZE=0`
    // keeps one quantization per part.
    if group.len() == 1 || !dense_shared_quantize_enabled() {
        for (part, regions) in group.parts().iter().zip(&per_part) {
            record_weight_part(
                ops,
                layout,
                commands,
                part.projection,
                input,
                regions.as_slice(),
                n_in,
                rows,
            )?;
        }
        return Ok(());
    }
    // A transposed member reads the input in the transposed arrangement,
    // which the quantization does not produce, so it cannot share.
    if group.parts().iter().any(|part| part.projection.transposed) {
        for (part, regions) in group.parts().iter().zip(&per_part) {
            record_weight_part(
                ops,
                layout,
                commands,
                part.projection,
                input,
                regions.as_slice(),
                n_in,
                rows,
            )?;
        }
        return Ok(());
    }
    let mut groups: Vec<(OperatorBindings, &[(ArenaRegion, usize, usize)])> = Vec::new();
    for (part, regions) in group.parts().iter().zip(&per_part) {
        groups.push((part.projection.bindings, regions.as_slice()));
    }
    ops.record_shared_input_projections(
        commands,
        input,
        layout.q8,
        layout.q8_scales,
        layout.q4_1_input_sums,
        layout.q8k,
        layout.q8k_scales,
        n_in,
        rows,
        groups,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_dense_layer(
    ops: &Qwen3Ops<'_>,
    commands: &TokenCommands<'_>,
    layout: &ArenaLayout,
    bindings: &LayerBindings,
    config: &DenseShape,
    layer_index: usize,
    capacity: usize,
    base_position: usize,
    rows: usize,
    deepstack_enabled: bool,
    online_f32_attention: bool,
    external_kv: Option<&ExternalKv>,
    external_cache: Option<&ExternalKvCache>,
) -> Result<(), VulkanError> {
    let q_count = config
        .n_head
        .checked_mul(config.n_embd_head_k)
        .ok_or(VulkanError::OutOfMemory)?;
    let kv_count = config
        .n_head_kv
        .checked_mul(config.n_embd_head_k)
        .ok_or(VulkanError::OutOfMemory)?;
    let attn_count = config
        .n_head
        .checked_mul(config.n_embd_head_v)
        .ok_or(VulkanError::OutOfMemory)?;
    let regions = [
        layout.x,
        layout.normed,
        layout.q,
        layout.k,
        layout.v,
        layout.attn,
        layout.projection,
        layout.gate,
        layout.up,
        layout.down,
    ];
    let widths = [
        config.n_embd,
        config.n_embd,
        q_count,
        kv_count,
        kv_count,
        attn_count,
        config.n_embd,
        config.n_ff,
        config.n_ff,
        config.n_embd,
    ];
    let region = |tensor: DenseTensor| regions[tensor as usize];
    let width = |tensor: DenseTensor| widths[tensor as usize];
    run_dense_layer(
        &mut |_: usize, op| -> Result<(), VulkanError> {
            match op {
                DenseOp::RmsNorm {
                    input,
                    weight,
                    output,
                } => {
                    let binding = match weight {
                        DenseNorm::Attn => bindings.attn_norm,
                        DenseNorm::Ffn => bindings.ffn_norm,
                    };
                    ops.record_rms_norm_rows(
                        commands,
                        binding,
                        region(input),
                        region(output),
                        width(input),
                        config.eps,
                        rows,
                        width(input),
                        width(output),
                    )?;
                }
                DenseOp::Linear { input, projections } => {
                    let mut outputs = [(layout.x, 0); 3];
                    for ((_, output), slot) in projections.iter().zip(&mut outputs) {
                        *slot = (region(*output), width(*output));
                    }
                    let outputs = &outputs[..projections.len()];
                    let group = match projections {
                        [(DenseMatrix::Q, _), (DenseMatrix::K, _), (DenseMatrix::V, _)] => {
                            &bindings.qkv
                        }
                        [(DenseMatrix::Gate, _), (DenseMatrix::Up, _)] => &bindings.gate_up,
                        [(DenseMatrix::AttnOut, _)] => &bindings.wo,
                        [(DenseMatrix::Down, _)] => &bindings.down,
                        _ => {
                            return Err(VulkanError::UnsupportedShape(
                                "unsupported dense projection group".into(),
                            ))
                        }
                    };
                    record_projection_group(
                        ops,
                        layout,
                        commands,
                        group,
                        region(input),
                        outputs,
                        width(input),
                        rows,
                    )?;
                }
                DenseOp::QkNormRope => {
                    ops.record_qk_norm_rope_layout_rows(
                        &commands,
                        bindings.qk_norm,
                        layout.q,
                        layout.k,
                        config.n_head,
                        config.n_head_kv,
                        config.n_embd_head_k,
                        layout.rope,
                        config.eps,
                        config.has_qk_norm,
                        config.has_qk_norm,
                        rows,
                        config.rope_layout,
                    )?;
                }
                DenseOp::AppendKv => {
                    if let Some(cache) = external_cache {
                        // The cache lives in the layer's own buffer, and the
                        // rows just written still go to the arena's delta:
                        // the host reads them back to keep its shadow cache
                        // in step with the device's.
                        return cache.record_append(
                            ops,
                            commands,
                            layer_index,
                            base_position,
                            rows,
                            layout.k,
                            layout.v,
                            layout.kv_delta_k,
                            layout.kv_delta_v,
                            kv_count,
                        );
                    }
                    if let Some(cache) = external_kv {
                        cache.record_append(
                            ops,
                            commands,
                            layer_index,
                            base_position,
                            rows,
                            layout.k,
                            layout.v,
                        )?;
                        commands.mark("decoder.kv_write");
                        return Ok(());
                    }
                    let write = match config.attention_mode {
                        AttentionMode::F32Kv => Qwen3Ops::record_kv_write_rows_f32,
                        AttentionMode::PreparedF16 | AttentionMode::OnlineF32 => {
                            Qwen3Ops::record_kv_write_rows
                        }
                    };
                    // The F16 KV path stores the cache packed two values per
                    // word, so the arena holds half as many bytes for it
                    // (COMPLETED_NOTES §3.27).  The values are the same ones the F32
                    // path would hold, rounded to F16 -- and the attention
                    // rounds its F32 reads to F16 as well, so the two paths
                    // compute the same numbers.
                    let kv_is_f16 = matches!(config.attention_mode, AttentionMode::PreparedF16);
                    write(
                        ops,
                        commands,
                        layout.k,
                        layout.v,
                        layout.kv_k,
                        layout.kv_v,
                        layout.kv_delta_k,
                        layout.kv_delta_v,
                        layer_index,
                        base_position,
                        config.n_layer,
                        capacity,
                        kv_count,
                        rows,
                        kv_count,
                        kv_is_f16,
                    )?;
                }
                DenseOp::Attention if online_f32_attention => {
                    let spec = crate::ops::nn::AttentionSpec {
                        query_tokens: rows,
                        key_tokens: base_position + rows,
                        query_heads: config.n_head,
                        key_value_heads: config.n_head_kv,
                        head_dim: config.n_embd_head_k,
                        causal: true,
                        scale: (config.n_embd_head_k as f32).sqrt().recip(),
                    };
                    if let Some(cache) = external_kv {
                        cache.record_attention(
                            ops,
                            commands,
                            layer_index,
                            layout.q,
                            layout.attn,
                            spec,
                        )?;
                        commands.mark("decoder.attention");
                        return Ok(());
                    }
                    // Each layer's cache is contiguous. The online kernel uses
                    // the tail of the visible prefix as the causal query range.
                    let offset = layer_index * capacity * kv_count * size_of::<f32>();
                    ops.record_online_attention(
                        commands,
                        layout.q,
                        layout.kv_k.shifted(offset),
                        layout.kv_v.shifted(offset),
                        layout.attn,
                        spec,
                        0,
                        0,
                        spec.query_heads * spec.head_dim,
                        false,
                        false,
                    )?;
                }
                DenseOp::Attention => {
                    if let Some(cache) = external_cache {
                        // The cache is in the layer's own buffer, so the
                        // scores, the softmax and the values read it from
                        // there. The reductions are the ones the arena path
                        // uses, so the two agree bit for bit.
                        return cache.record_attention(
                            ops,
                            commands,
                            layer_index,
                            layout.q,
                            layout.scores,
                            layout.attn,
                            base_position,
                            config.n_head,
                            config.n_head_kv,
                            config.n_embd_head_k,
                            rows,
                            config.attention_mode,
                        );
                    }
                    // The F16 KV path stores the cache packed two values per
                    // word, so the arena holds half as many bytes for it
                    // (COMPLETED_NOTES §3.27).
                    let kv_is_f16 = matches!(config.attention_mode, AttentionMode::PreparedF16);
                    ops.record_attention_rows(
                        &commands,
                        layout.q,
                        layout.kv_k,
                        layout.kv_v,
                        layout.scores,
                        layout.attn,
                        kv_is_f16,
                        layer_index,
                        config.n_layer,
                        base_position,
                        capacity,
                        config.n_head,
                        config.n_head_kv,
                        config.n_embd_head_k,
                        rows,
                        config.attention_mode,
                    )?;
                }
                DenseOp::Add { input, output } => {
                    ops.record_add_rows(
                        commands,
                        region(output),
                        region(input),
                        width(output),
                        rows,
                    )?;
                    // Qwen3-VL injects one DeepStack plane at the end of each
                    // of the first `n_deepstack_layers` layers, added into the
                    // residual stream after the FFN residual. The CPU path
                    // does the same in `prefill.rs::add_deepstack_embedding`.
                    //
                    // Only chunks that actually carry planes may add them: a
                    // decode step has no DeepStack input, and the arena
                    // still holds the previous chunk's planes. Adding those
                    // would corrupt the generated token's residual stream.
                    if input == DenseTensor::Down
                        && output == DenseTensor::X
                        && layer_index < config.n_deepstack_layers
                        && deepstack_enabled
                    {
                        // The arena holds the chunk's planes laid out
                        // `[layer][arena_row][n_embd]`, so a layer's plane
                        // starts one *arena* row block further on, not one
                        // chunk row block.
                        let arena_rows = layout.deepstack.size
                            / (config.n_deepstack_layers
                                * config.n_embd
                                * std::mem::size_of::<f32>());
                        let plane = layout.deepstack.shifted(
                            layer_index * arena_rows * config.n_embd * std::mem::size_of::<f32>(),
                        );
                        ops.record_add_rows(commands, region(output), plane, width(output), rows)?;
                    }
                }
                DenseOp::SiluMul { gate, up } => {
                    ops.record_silu_mul_rows_into(
                        commands,
                        region(gate),
                        region(up),
                        region(up),
                        width(gate),
                        rows,
                        rows == 1 || config.approximate_silu_multiline,
                    )?;
                }
                DenseOp::Moe { .. } => {
                    return Err(VulkanError::UnsupportedShape(
                        "dense Vulkan MoE is unsupported".into(),
                    ))
                }
            }
            commands.mark(match op {
                DenseOp::RmsNorm { .. } => "decoder.rms_norm",
                DenseOp::Linear { projections, .. } => match projections[0].0 {
                    DenseMatrix::Q => "decoder.qkv",
                    DenseMatrix::AttnOut => "decoder.attn_out",
                    DenseMatrix::Gate => "decoder.gate_up",
                    DenseMatrix::Down => "decoder.ffn_down",
                    _ => "decoder.linear",
                },
                DenseOp::QkNormRope => "decoder.qk_rope",
                DenseOp::AppendKv => "decoder.kv_write",
                DenseOp::Attention => "decoder.attention",
                DenseOp::Add { .. } => "decoder.residual",
                DenseOp::SiluMul { .. } => "decoder.silu",
                DenseOp::Moe { .. } => "decoder.moe",
            });
            Ok(())
        },
        layer_index,
        false,
    )
}

/// Per-row inputs the GPU needs beyond the cache slot.
///
/// The cache slot is always `base + row`, but Qwen3-VL's RoPE position is a
/// 4D M-RoPE position that is *not* the slot: every image token of one frame
/// shares the same T value while H and W advance, and the text tokens around
/// them carry their own convention. The caller forwards the very positions
/// the CPU path uses, so the two agree by construction.
#[derive(Clone, Copy, Default)]
pub(crate) struct ChunkExtras<'a> {
    /// One M-RoPE position per row. `None` means plain NeoX at
    /// `base + row`, which is what every non-multimodal model wants.
    pub positions: Option<&'a [[usize; 4]]>,
    /// The chunk's DeepStack planes, laid out `[layer][row][n_embd]`.
    pub deepstack: Option<&'a [f32]>,
}

#[derive(Clone, Copy)]
enum ChunkInput<'a> {
    Positions(ChunkExtras<'a>),
    Rotary(&'a [f32]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseOutput {
    None,
    Logits,
    Top1,
}

pub(crate) struct GpuChunkResult<'a> {
    pub(crate) logits: &'a [f32],
    pub(crate) top1: Option<u32>,
    pub(crate) k_delta: &'a [f32],
    pub(crate) v_delta: &'a [f32],
    pub(crate) submissions: usize,
}

pub(crate) struct UploadedBuffers {
    context: &'static VulkanContext,
    values: Vec<GpuBuffer>,
    mapped: Option<FileWeights>,
}

impl UploadedBuffers {
    pub(crate) fn new(context: &'static VulkanContext) -> Self {
        Self {
            context,
            values: Vec::new(),
            mapped: None,
        }
    }

    /// The device this session uploads to.
    pub(crate) fn context(&self) -> &'static VulkanContext {
        self.context
    }

    pub(crate) fn upload_or_import(
        &mut self,
        file: &FileWeights,
        data: &[u8],
    ) -> Result<WeightRange, VulkanError> {
        self.upload_or_import_reused(file, data, &mut None)
    }

    /// Bind a mapped file's pages when this session installed them, otherwise
    /// upload the bytes as before.
    pub(crate) fn upload_or_import_mapped(
        &mut self,
        data: &[u8],
    ) -> Result<WeightRange, VulkanError> {
        if let Some(range) = self.mapped.as_ref().and_then(|file| file.range(data)) {
            return Ok(range);
        }
        let buffer = self.upload(data)?;
        Ok((buffer, 0, buffer.size))
    }

    pub(crate) fn set_mapped(&mut self, mapped: FileWeights) {
        self.mapped = Some(mapped);
    }

    fn upload_or_import_reused(
        &mut self,
        file: &FileWeights,
        data: &[u8],
        replay: &mut Option<usize>,
    ) -> Result<super::file_weights::WeightRange, VulkanError> {
        if let Some(range) = file.range(data) {
            return Ok(range);
        }
        let buffer = self.upload_or_reuse(data, replay)?;
        Ok((buffer, 0, buffer.size))
    }

    pub(crate) fn upload(&mut self, bytes: &[u8]) -> Result<GpuBuffer, VulkanError> {
        let buffer = unsafe { self.context.upload_device_static(bytes)? };
        self.values.push(buffer);
        Ok(buffer)
    }

    /// Replay an identical immutable model's upload order when rebinding a new arena.
    fn upload_or_reuse(
        &mut self,
        bytes: &[u8],
        replay: &mut Option<usize>,
    ) -> Result<GpuBuffer, VulkanError> {
        let Some(index) = replay.as_mut() else {
            return self.upload(bytes);
        };
        let buffer = self.values.get(*index).copied().ok_or_else(|| {
            VulkanError::UnsupportedShape("missing resident weight during arena resize".into())
        })?;
        if buffer.size != VulkanContext::padded_size(bytes.len()) as u64 {
            return Err(VulkanError::UnsupportedShape(
                "resident weight size changed during arena resize".into(),
            ));
        }
        *index += 1;
        Ok(buffer)
    }

    /// An upload that is worth splitting over threads.
    pub(crate) fn upload_parallel(&mut self, bytes: &[u8]) -> Result<GpuBuffer, VulkanError> {
        let buffer = unsafe { self.context.upload_device_static_parallel(bytes)? };
        self.values.push(buffer);
        Ok(buffer)
    }

    pub(crate) fn upload_f32_transposed(
        &mut self,
        values: &[f32],
        n_in: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        let packed = transpose_f32_weights(values, n_in)?;
        // Immutable projections belong in VRAM on discrete GPUs.
        let buffer = unsafe {
            self.context
                .upload_device_static(bytemuck::cast_slice(&packed))?
        };
        self.values.push(buffer);
        Ok(buffer)
    }

    pub(crate) fn upload_f32(&mut self, values: &[f32]) -> Result<GpuBuffer, VulkanError> {
        self.upload(bytemuck::cast_slice(values))
    }

    /// Upload a device-local buffer whose contents are produced in place.
    ///
    /// The transposed Q8_0 layout is a permutation of the input, so it is
    /// written straight into the device buffer instead of being staged in
    /// a second host buffer and copied over.
    ///
    /// The buffer is **device-local**. A host-visible allocation is system
    /// memory on a discrete GPU, and the kernel would read the weight over
    /// PCIe -- which is slower than the layout saves: the transposed layout
    /// reads the weight at 420 GB/s from the device's own memory against
    /// 16 GB/s from the host's. On a device with unified memory the two
    /// are the same memory, so nothing changes there.
    pub(crate) fn upload_filled(
        &mut self,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        let buffer = unsafe { self.context.upload_device_static_filled(size, fill)? };
        self.values.push(buffer);
        Ok(buffer)
    }

    /// Upload a half-precision matrix in the transposed layout the device
    /// kernel reads.
    ///
    /// The reorder moves the two-byte values without decoding them, so no
    /// bit of the stored weight changes.
    pub(crate) fn upload_half_transposed(
        &mut self,
        bytes: &[u8],
        n_in: usize,
    ) -> Result<GpuBuffer, VulkanError> {
        let packed = transpose_half_bytes(bytes, n_in)?;
        let buffer = unsafe { self.context.upload_device_static(&packed)? };
        self.values.push(buffer);
        Ok(buffer)
    }

    fn upload_resident_transposed<const BYTES: usize>(
        &mut self,
        matrix: DenseWeight<'_>,
    ) -> Result<GpuBuffer, VulkanError> {
        // The weights were validated before allocation. Move whole storage
        // elements into the mapped upload buffer, including unaligned views.
        let buffer = unsafe {
            self.context
                .upload_device_static_filled(matrix.bytes.len(), |out| {
                    transpose_projection_bytes::<BYTES>(matrix, out);
                })?
        };
        self.values.push(buffer);
        Ok(buffer)
    }
}

/// A projection that consumes and produces F32 arena rows.
pub(crate) struct ResidentLinear {
    bindings: OperatorBindings,
    n_in: usize,
    n_out: usize,
    experts: usize,
    transposed: bool,
}

impl ResidentLinear {
    /// Check the same numerical mode and storage contract as upload, without
    /// allocating buffers or binding descriptors.
    pub(crate) fn validate(
        context: &VulkanContext,
        weight: &Weight<'_>,
        mode: LinearMode,
    ) -> Result<(), VulkanError> {
        let (_, matrix) = resident_weight(weight, mode)?;
        // Static uploads pad the buffer for shaders that read packed words.
        let padded = matrix
            .bytes
            .len()
            .checked_add(19)
            .ok_or(VulkanError::OutOfMemory)?
            & !3;
        if padded > context.max_storage_buffer_range() {
            return Err(VulkanError::UnsupportedShape(
                "resident projection exceeds max_storage_buffer_range".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn upload(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        weight: &Weight<'_>,
        mode: LinearMode,
    ) -> Result<Self, VulkanError> {
        Self::upload_linear(ops, buffers, weight, mode, false)
    }

    pub(crate) fn upload_tiled(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        weight: &Weight<'_>,
        mode: LinearMode,
    ) -> Result<Self, VulkanError> {
        Self::upload_linear(ops, buffers, weight, mode, true)
    }

    fn upload_linear(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        weight: &Weight<'_>,
        mode: LinearMode,
        tiled: bool,
    ) -> Result<Self, VulkanError> {
        let (spec, dense) = resident_weight(weight, mode)?;
        let transposed = tiled
            && dense.n_in.is_multiple_of(2)
            && spec.mode == GpuMatmulMode::Prepared
            && matches!(
                spec.format,
                GpuWeightFormat::F32 | GpuWeightFormat::BF16 | GpuWeightFormat::F16
            );
        // Fill the mapped destination in cache-sized tiles. The validated
        // matrix already owns the exact storage bytes, including F32 bits.
        let buffer = match (transposed, spec.format) {
            (true, GpuWeightFormat::F32) => buffers.upload_resident_transposed::<4>(dense)?,
            (true, _) => buffers.upload_resident_transposed::<2>(dense)?,
            (false, _) => buffers.upload(dense.bytes)?,
        };
        Ok(Self {
            bindings: ops.bind_weight_buffers_mode(&[buffer], &[spec.format], spec.mode)?,
            n_in: dense.n_in,
            n_out: dense.n_out,
            experts: 0,
            transposed,
        })
    }

    pub(crate) fn upload_experts(
        ops: &mut Qwen3Ops<'static>,
        buffers: &mut UploadedBuffers,
        linears: &[(&Weight<'_>, LinearMode)],
    ) -> Result<Self, VulkanError> {
        let (first_weight, first_mode) = linears
            .first()
            .ok_or_else(|| VulkanError::UnsupportedShape("empty expert weight bank".into()))?;
        let (spec, first) = resident_weight(first_weight, *first_mode)?;
        let weights = linears
            .iter()
            .map(|(weight, mode)| {
                let (candidate, weight) = resident_weight(weight, *mode)?;
                if candidate != spec || weight.n_in != first.n_in || weight.n_out != first.n_out {
                    return Err(VulkanError::UnsupportedShape(
                        "expert matrices differ in weight format or shape".into(),
                    ));
                }
                Ok(weight.bytes)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let size = first
            .bytes
            .len()
            .checked_mul(weights.len())
            .ok_or(VulkanError::OutOfMemory)?;
        let buffer = unsafe {
            buffers
                .context
                .upload_device_static_filled(size, |target| {
                    for (dst, src) in target.chunks_exact_mut(first.bytes.len()).zip(weights) {
                        dst.copy_from_slice(src);
                    }
                })?
        };
        buffers.values.push(buffer);
        Ok(Self {
            bindings: ops.bind_weight_buffers_mode(&[buffer], &[spec.format], spec.mode)?,
            n_in: first.n_in,
            n_out: first.n_out,
            experts: linears.len(),
            transposed: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        input: ArenaRegion,
        input_stride: usize,
        output: ArenaRegion,
        output_stride: usize,
        rows: usize,
        selection: Option<ExpertSelection>,
    ) -> Result<(), VulkanError> {
        if selection.map_or(0, |s| s.count) != self.experts {
            return Err(VulkanError::UnsupportedShape(
                "expert selection does not match weight bank".into(),
            ));
        }
        let stride_bytes = output_stride
            .checked_mul(4)
            .ok_or(VulkanError::OutOfMemory)?;
        let outputs = [(output, self.n_out, stride_bytes)];
        if self.transposed {
            return ops.record_transposed_float_matmul_rows(
                commands,
                self.bindings,
                input,
                &outputs,
                self.n_in,
                rows,
                input_stride,
            );
        }
        // Native floating point and weight-only packed kernels both consume F32.
        let unused = ArenaRegion { offset: 0, size: 0 };
        ops.record_selected_weight_matmul_rows(
            commands,
            self.bindings,
            input,
            unused,
            unused,
            unused,
            unused,
            unused,
            &outputs,
            self.n_in,
            rows,
            input_stride,
            selection,
        )
    }
}

fn resident_weight<'m>(
    weight: &'m Weight<'_>,
    mode: LinearMode,
) -> Result<(GpuMatmulSpec, DenseWeight<'m>), VulkanError> {
    let spec = match mode {
        LinearMode::Prepared => GpuMatmulSpec::prepared(weight)?,
        LinearMode::WeightOnly => {
            GpuWeightFormat::from_ggml_type(weight.ggml_type)?.with_mode(GpuMatmulMode::WeightOnly)
        }
        _ => {
            return Err(VulkanError::UnsupportedShape(
                "unsupported resident projection mode".into(),
            ))
        }
    };
    if !matches!(
        (spec.format, spec.mode),
        (
            GpuWeightFormat::F32 | GpuWeightFormat::F16 | GpuWeightFormat::BF16,
            _
        ) | (_, GpuMatmulMode::WeightOnly)
    ) {
        return Err(VulkanError::UnsupportedShape(
            "resident projection requires F32 activations".into(),
        ));
    }
    spec.validate()?;
    let weight = DenseWeight {
        bytes: weight.kernel.weight_bytes().ok_or_else(|| {
            VulkanError::UnsupportedShape("missing resident projection weights".into())
        })?,
        ggml_type: weight.ggml_type,
        n_in: weight.n_in,
        n_out: weight.n_out,
    };
    if spec.mode == GpuMatmulMode::WeightOnly {
        // The packed decoder reads F32 activations. In F16 storage mode it
        // need not implement the prepared F16 dot's architecture-specific tail.
        weight.validate_storage(weight.n_in, weight.n_out)?;
    } else {
        weight.validate(weight.n_in, weight.n_out)?;
    }
    Ok((spec, weight))
}

#[test]
fn resident_weight_only_f16_accepts_a_partial_input_tile() {
    use crate::ops::kernel::QuantizedTensor;

    // PaddleOCR-VL's 3 × 14 × 14 patch projection keeps its input in F32.
    let width = 588;
    let bytes = vec![0u8; width * 2];
    let weight =
        Weight::from_quantized(QuantizedTensor::from_bytes(&bytes, GGMLType::F16, width, 1));
    let (spec, _) = resident_weight(&weight, LinearMode::WeightOnly).unwrap();
    assert_eq!(spec.mode, GpuMatmulMode::WeightOnly);
}

#[cfg(test)]
#[test]
#[ignore = "requires a Vulkan device"]
fn resident_expert_matmul_keeps_each_rows_selection_and_f32_input() {
    use crate::compute::linear::LinearBinding;
    use crate::ops::kernel::QuantizedTensor;

    let context = crate::ops::shared_vulkan_context().unwrap();
    let (n_in, n_out, rows) = (32, 3, 5);
    let mut offset = 0;
    let mut alloc = |count| {
        let region = ArenaRegion {
            offset,
            size: count * 4,
        };
        offset = region.end();
        region
    };
    let inputs = alloc(n_in * rows);
    let ids = alloc(rows);
    let outputs = alloc(n_out * 2 * rows);
    let selected = [0, 1, 0, 0, 1];
    let source = Qwen3Ops::new_with_size(context, inputs.size, 1).unwrap();

    for kind in [GGMLType::BF16, GGMLType::F16, GGMLType::Q8_0] {
        let value = if kind == GGMLType::F16 { 0.125 } else { 0.1001 };
        source.write_f32(inputs, &vec![value; n_in * rows]).unwrap();
        let matrices = [1, 2].map(|factor| {
            let mut bytes = Vec::new();
            for column in 1..=n_out {
                let value = (factor * column) as f32;
                match kind {
                    GGMLType::Q8_0 => {
                        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
                        bytes.extend(std::iter::repeat_n(value as u8, n_in));
                    }
                    _ => {
                        let bits = if kind == GGMLType::BF16 {
                            half::bf16::from_f32(value).to_bits()
                        } else {
                            half::f16::from_f32(value).to_bits()
                        };
                        for _ in 0..n_in {
                            bytes.extend_from_slice(&bits.to_le_bytes());
                        }
                    }
                }
            }
            bytes
        });
        let weights = matrices.each_ref().map(|bytes| {
            let tensor = QuantizedTensor::from_bytes(bytes, kind, n_in, n_out);
            Weight::from_quantized(tensor)
        });
        let linears = weights
            .each_ref()
            .map(|weight| (weight, LinearBinding::weight_only(weight).mode));
        let mut ops = Qwen3Ops::new_with_size(context, offset, 2).unwrap();
        let mut buffers = UploadedBuffers::new(context);
        let weights = ResidentLinear::upload_experts(&mut ops, &mut buffers, &linears[..]).unwrap();
        ops.write_f32(ids, &selected.map(f32::from_bits)).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        ops.record_copy_from(&commands, &source, inputs, inputs)
            .unwrap();
        assert!(ops
            .record_copy_from(&commands, &ops, inputs, inputs)
            .is_err());
        weights
            .record(
                &ops,
                &commands,
                inputs,
                n_in,
                outputs,
                n_out * 2,
                rows,
                Some(ExpertSelection {
                    ids,
                    count: 2,
                    used: 1,
                    slot: 0,
                }),
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        let actual = ops.read_f32(outputs, n_out * 2 * rows).unwrap();
        for (row, expert) in actual.chunks_exact(n_out * 2).zip(selected) {
            for (column, &output) in row[..n_out].iter().enumerate() {
                let expected = value * n_in as f32 * (expert + 1) as f32 * (column + 1) as f32;
                assert!(
                    (output - expected).abs() < 2e-5,
                    "{kind:?}: {output} vs {expected}"
                );
            }
            assert_eq!(row[n_out..], [0.0; 3]);
        }
    }
}

/// Reorder a half-precision matrix from `[n_out, n_in]` to `[n_in, n_out]`.
///
/// The values are moved as raw bytes: a half-precision weight keeps every
/// bit of the stored number.
fn transpose_half_bytes(bytes: &[u8], n_in: usize) -> Result<Vec<u8>, VulkanError> {
    if n_in == 0 || bytes.is_empty() || bytes.len() % (2 * n_in) != 0 {
        return Err(VulkanError::UnsupportedShape(
            "invalid half-precision matrix shape".into(),
        ));
    }
    let n_out = bytes.len() / (2 * n_in);
    let mut packed = vec![0u8; bytes.len()];
    use rayon::prelude::*;
    packed
        .par_chunks_mut(2 * n_out)
        .enumerate()
        .for_each(|(k, destination)| {
            for r in 0..n_out {
                let source = (r * n_in + k) * 2;
                let target = r * 2;
                destination[target..target + 2].copy_from_slice(&bytes[source..source + 2]);
            }
        });
    Ok(packed)
}

// Reorder storage only: preserve every F32 bit, including signed zero.
fn transpose_f32_weights(values: &[f32], n_in: usize) -> Result<Vec<f32>, VulkanError> {
    if n_in == 0 || values.is_empty() || values.len() % n_in != 0 {
        return Err(VulkanError::UnsupportedShape(
            "invalid F32 matrix shape".into(),
        ));
    }
    let n_out = values.len() / n_in;
    let mut packed = vec![0.0; values.len()];
    use rayon::prelude::*;
    let tile = n_in.min(32);
    packed
        .par_chunks_mut(tile * n_out)
        .enumerate()
        .for_each(|(block, destination)| {
            for r0 in (0..n_out).step_by(128) {
                for k in 0..destination.len() / n_out {
                    for r in r0..(r0 + 128).min(n_out) {
                        destination[k * n_out + r] = values[r * n_in + block * tile + k];
                    }
                }
            }
        });
    Ok(packed)
}

fn transpose_projection_bytes<const BYTES: usize>(matrix: DenseWeight<'_>, out: &mut [u8]) {
    use rayon::prelude::*;
    let input_tile = 32.min(matrix.n_in);
    let out_stride = matrix.n_out * BYTES;
    let in_stride = matrix.n_in * BYTES;
    out.par_chunks_mut(input_tile * out_stride)
        .enumerate()
        .for_each(|(block, destination)| {
            for r0 in (0..matrix.n_out).step_by(64) {
                let end = (r0 + 64).min(matrix.n_out);
                for (k, dst) in destination.chunks_exact_mut(out_stride).enumerate() {
                    let column = (block * input_tile + k) * BYTES;
                    for r in r0..end {
                        let src = r * in_stride + column;
                        let offset = r * BYTES;
                        dst[offset..offset + BYTES]
                            .copy_from_slice(&matrix.bytes[src..src + BYTES]);
                    }
                }
            }
        });
}

#[cfg(test)]
mod transpose_tests {
    use super::{
        transpose_f32_weights, transpose_half_bytes, transpose_projection_bytes, DenseWeight,
        GGMLType,
    };

    /// The resident upload replaced the staged uploads for the vision paths
    /// of PaddleOCR-VL and Unlimited-OCR. Both must produce the same bytes,
    /// or those callers would silently read a different weight layout.
    #[test]
    fn the_resident_upload_matches_the_staged_uploads_byte_for_byte() {
        const N_IN: usize = 66;
        const N_OUT: usize = 67;
        let bytes: Vec<_> = (0..N_IN * N_OUT * 4)
            .map(|i| (i.wrapping_mul(16777619) >> 6) as u8)
            .collect();
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        let staged_f32 = transpose_f32_weights(&values, N_IN).expect("valid F32 matrix");
        let mut resident_f32 = vec![0u8; N_IN * N_OUT * 4];
        transpose_projection_bytes::<4>(
            DenseWeight {
                bytes: &bytes,
                ggml_type: GGMLType::F32,
                n_in: N_IN,
                n_out: N_OUT,
            },
            &mut resident_f32,
        );
        assert_eq!(
            resident_f32,
            bytemuck::cast_slice::<f32, u8>(&staged_f32).to_vec()
        );

        let half_bytes: Vec<_> = bytes
            .chunks_exact(2)
            .flat_map(|chunk| [chunk[0], chunk[1]])
            .take(N_IN * N_OUT * 2)
            .collect();
        let staged_half = transpose_half_bytes(&half_bytes, N_IN).expect("valid half matrix");
        let mut resident_half = vec![0u8; N_IN * N_OUT * 2];
        transpose_projection_bytes::<2>(
            DenseWeight {
                bytes: &half_bytes,
                ggml_type: GGMLType::BF16,
                n_in: N_IN,
                n_out: N_OUT,
            },
            &mut resident_half,
        );
        assert_eq!(resident_half, staged_half);
    }

    #[test]
    fn resident_packing_preserves_unaligned_weight_bytes() {
        const N_IN: usize = 66;
        const N_OUT: usize = 67;
        fn check<const BYTES: usize>(ggml_type: GGMLType) {
            let bytes: Vec<_> = (0..=N_IN * N_OUT * BYTES)
                .map(|i| (i.wrapping_mul(16777619) >> 6) as u8)
                .collect();
            let matrix = DenseWeight {
                bytes: &bytes[1..],
                ggml_type,
                n_in: N_IN,
                n_out: N_OUT,
            };
            let mut out = vec![0; matrix.bytes.len()];
            transpose_projection_bytes::<BYTES>(matrix, &mut out);
            for (r, src) in matrix.bytes.chunks_exact(N_IN * BYTES).enumerate() {
                for (k, value) in src.chunks_exact(BYTES).enumerate() {
                    let offset = (k * N_OUT + r) * BYTES;
                    assert_eq!(&out[offset..offset + BYTES], value);
                }
            }
        }
        check::<2>(GGMLType::BF16);
        check::<4>(GGMLType::F32);
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn ordered_bf16_vector_handles_partial_columns_and_multiple_input_panels() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        for (n_in, n_out) in [(64, 18), (2048, 32), (6144, 34)] {
            let weights: Vec<u16> = (0..n_in * n_out)
                .map(|i| crate::ops::f32_to_bf16((i as f32 * 0.17).cos() * 0.25))
                .collect();
            let values: Vec<_> = (0..n_in).map(|i| (i as f32 * 0.37).sin()).collect();
            let mut buffers = UploadedBuffers::new(context);
            let buffer = buffers
                .upload_resident_transposed::<2>(DenseWeight {
                    bytes: bytemuck::cast_slice(&weights),
                    ggml_type: GGMLType::BF16,
                    n_in,
                    n_out,
                })
                .unwrap();
            let input = ArenaRegion {
                offset: 0,
                size: n_in * 4,
            };
            let output = ArenaRegion {
                offset: input.end(),
                size: (n_out + 2) * 4,
            };
            let mut ops = Qwen3Ops::new_device_local_with_size(context, output.end(), 2).unwrap();
            ops.enable_ordered_bf16_vector();
            let binding = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::BF16])
                .unwrap();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(output, &vec![123.0; n_out + 2]).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_transposed_float_matmul_rows(
                &commands,
                binding,
                input,
                &[(output, n_out, output.size)],
                n_in,
                1,
                n_in,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            let mut actual = vec![0.; n_out + 2];
            ops.read_f32_into(output, &mut actual).unwrap();
            assert_eq!(&actual[n_out..], &[123., 123.]);
            for (row, got) in weights.chunks_exact(n_in).zip(actual) {
                let expected: f64 = row
                    .iter()
                    .zip(&values)
                    .map(|(&w, &x)| f64::from(crate::ops::bf16_to_f32(w)) * f64::from(x))
                    .sum();
                assert!(
                    (f64::from(got) - expected).abs() < 5e-5 * (1. + expected.abs()),
                    "got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn f32_transposed_recording_preserves_strides_and_partial_tiles() {
        use super::*;
        let context = crate::vulkan::leaked_test_context();
        let (n_in, n_out) = (130, 65);
        let weights: Vec<_> = (0..n_in * n_out).map(|i| (i as f32 * 0.17).cos()).collect();
        let mut buffers = UploadedBuffers::new(context);
        let buffer = buffers.upload_f32_transposed(&weights, n_in).unwrap();
        for rows in [1, 5, 19, 32, 33] {
            let input_stride = n_in + 3;
            let output_stride = n_out + 7;
            let input = ArenaRegion {
                offset: 0,
                size: rows * input_stride * 4,
            };
            let output = ArenaRegion {
                offset: input.size,
                size: rows * output_stride * 4,
            };
            let mut ops =
                Qwen3Ops::new_device_local_with_size(context, input.size + output.size, 2).unwrap();
            let binding = ops
                .bind_weight_buffers(&[buffer], &[GpuWeightFormat::F32])
                .unwrap();
            let values: Vec<_> = (0..rows * input_stride)
                .map(|i| (i as f32 * 0.37).sin())
                .collect();
            ops.write_f32(input, &values).unwrap();
            ops.write_f32(output, &vec![123456.0; rows * output_stride])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_transposed_float_matmul_rows(
                &commands,
                binding,
                input,
                &[(output, n_out, output_stride * 4)],
                n_in,
                rows,
                input_stride,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            let mut actual = vec![0.0; rows * output_stride];
            ops.read_f32_into(output, &mut actual).unwrap();
            for row in 0..rows {
                for col in 0..n_out {
                    let expected: f64 = (0..n_in)
                        .map(|k| {
                            f64::from(weights[col * n_in + k])
                                * f64::from(values[row * input_stride + k])
                        })
                        .sum();
                    let got = f64::from(actual[row * output_stride + col]);
                    assert!(
                        (got - expected).abs() <= 3e-5 + 5e-5 * expected.abs(),
                        "row={row} col={col} got={got} expected={expected}"
                    );
                }
                assert!(
                    actual[row * output_stride + n_out..(row + 1) * output_stride]
                        .iter()
                        .all(|&v| v == 123456.0)
                );
            }
        }
    }

    #[test]
    fn f32_packing_preserves_bits_and_partial_tiles() {
        let (n_in, n_out) = (130, 65);
        let values: Vec<_> = (0..n_in * n_out)
            .map(|i| f32::from_bits((i as u32).wrapping_mul(2654435761)))
            .collect();
        let packed = transpose_f32_weights(&values, n_in).unwrap();
        for r in 0..n_out {
            for k in 0..n_in {
                assert_eq!(
                    packed[k * n_out + r].to_bits(),
                    values[r * n_in + k].to_bits()
                );
            }
        }
        assert!(transpose_f32_weights(&values, 0).is_err());
        assert!(transpose_f32_weights(&values, 129).is_err());
        assert!(transpose_f32_weights(&[], n_in).is_err());
    }
}

impl Drop for UploadedBuffers {
    fn drop(&mut self) {
        let _ = unsafe { self.context.destroy_completed_buffers(&self.values) };
    }
}

#[derive(Clone, Copy)]
struct Top1 {
    pipeline: usize,
    word: ArenaRegion,
    push: [u32; 3],
}

pub(crate) struct DenseVulkanSession {
    context: &'static VulkanContext,
    ops: Qwen3Ops<'static>,
    external_kv: Option<ExternalKv>,
    external_cache: Option<ExternalKvCache>,
    _buffers: UploadedBuffers,
    _mapped: Option<FileWeights>,
    layers: Vec<LayerBindings>,
    output_norm: OperatorBindings,
    output: Projection,
    layout: ArenaLayout,
    config: DenseShape,
    capacity: usize,
    max_rows: usize,
    layers_per_submission: usize,
    f32_resident: bool,
    top1: Option<Top1>,
    #[cfg(test)]
    pub(crate) fail_after_row: Option<usize>,
    commit_state: TokenCommitState,
    rope: Vec<f32>,
    logits: Vec<f32>,
    k_delta: Vec<f32>,
    v_delta: Vec<f32>,
}

impl DenseVulkanSession {
    pub(crate) fn new(
        config: DenseShape,
        weights: &DenseWeights<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
    ) -> Result<Self, VulkanError> {
        Self::new_with_precision(
            config,
            weights,
            capacity,
            max_rows,
            context,
            GpuPrecision::Fast,
            None,
        )
    }

    /// Build a session whose reduction kernels run in the given tier.
    ///
    /// The tier is chosen by the model (see [`GpuPrecision`]) and resolved
    /// against the device before the session is built, so nothing here
    /// measures or benchmarks anything.
    pub(crate) fn new_with_precision(
        config: DenseShape,
        weights: &DenseWeights<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
        precision: GpuPrecision,
        mapped: Option<FileWeights>,
    ) -> Result<Self, VulkanError> {
        Self::build(
            config, weights, capacity, max_rows, context, precision, false, false, mapped, None,
        )
    }

    /// A decoder with caller-supplied rotary coefficients and F32 activations
    /// and KV. The caller can rebuild its CPU state if a device command fails.
    pub(crate) fn new_f32_resident(
        config: DenseShape,
        weights: &DenseWeights<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
        compact_top1: bool,
    ) -> Result<Self, VulkanError> {
        Self::validate_f32_resident(&config, weights, context)?;
        Self::build(
            config,
            weights,
            capacity,
            max_rows,
            context,
            GpuPrecision::Fast,
            true,
            compact_top1,
            None,
            None,
        )
    }

    pub(crate) fn validate_f32_resident(
        config: &DenseShape,
        weights: &DenseWeights<'_>,
        context: &VulkanContext,
    ) -> Result<(), VulkanError> {
        if !matches!(config.attention_mode, AttentionMode::F32Kv) {
            return Err(VulkanError::UnsupportedShape(
                "resident decoder requires F32 KV".into(),
            ));
        }
        super::ops::require_online_attention(context)?;
        weights.validate(config, true)?;
        let range = context.limits.max_storage_buffer_range as usize;
        if weights
            .projections()
            .any(|weight| weight.bytes.len().saturating_add(16) > range)
        {
            return Err(VulkanError::UnsupportedShape(
                "dense projection exceeds max_storage_buffer_range".into(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        config: DenseShape,
        weights: &DenseWeights<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
        precision: GpuPrecision,
        f32_resident: bool,
        compact_top1: bool,
        mapped: Option<FileWeights>,
        reused_buffers: Option<UploadedBuffers>,
    ) -> Result<Self, VulkanError> {
        if !f32_resident {
            weights.validate(&config, false)?;
        }
        if !f32_resident && !context.supports_shader_float16() {
            return Err(VulkanError::UnsupportedShape(
                "dense Vulkan requires shaderFloat16".into(),
            ));
        }
        let kv_is_f16 = matches!(config.attention_mode, AttentionMode::PreparedF16);
        let build_layout = |placement| {
            ArenaLayout::build_rows_with_attention(
                config.n_embd,
                config.n_ff,
                config.n_head,
                config.n_head_kv,
                config.n_embd_head_k,
                config.vocab,
                config.n_layer,
                capacity,
                max_rows,
                config.n_deepstack_layers,
                f32_resident,
                placement,
                kv_is_f16,
            )
        };
        let mut layout = build_layout(KvPlacement::Arena)?;
        let extra_bytes = if compact_top1 { size_of::<f32>() } else { 0 };
        let over_limit =
            layout.total_size().saturating_add(extra_bytes) > context.max_storage_buffer_range();
        let external = f32_resident && over_limit;
        // The KV cache grows with the capacity, so a long context does not fit
        // in the arena: the cache moves out of it, one buffer per layer, and
        // each of those stays below the cap (COMPLETED_NOTES §3.27).
        //
        // The external cache is only taken when the arena does not fit, which
        // no test can arrange on a real device, so the gate asks for it. The
        // resident decoder has its own external KV and keeps its own rule.
        let forced = !f32_resident && std::env::var("RMI_VULKAN_FORCE_EXTERNAL_KV").is_ok();
        let placement = if !over_limit && !forced {
            KvPlacement::Arena
        } else if f32_resident {
            KvPlacement::External { keep_delta: false }
        } else if kv_is_f16 {
            // The decoder's two-pass attention reads the cache from per-layer
            // buffers, so the F16 cache moves out. The F32 KV mode has its
            // own kernels and stays in the arena.
            KvPlacement::External { keep_delta: true }
        } else {
            KvPlacement::Arena
        };
        if external {
            if config.n_embd_head_k > 128 {
                return Err(VulkanError::UnsupportedShape(
                    "external F32 KV attention requires head_dim <= 128".into(),
                ));
            }
        }
        let external_cache_planned =
            matches!(placement, KvPlacement::External { keep_delta: true });
        if placement != KvPlacement::Arena {
            layout = build_layout(placement)?;
        }
        let descriptor_capacity = config
            .n_physical_layer
            .checked_mul(if f32_resident {
                10 + usize::from(external)
            } else {
                9 + usize::from(external_cache_planned)
            })
            .and_then(|count| count.checked_add(3))
            .ok_or(VulkanError::OutOfMemory)?;
        let top1_word = if compact_top1 {
            // The shader encodes token IDs as f32. IDs and the exclusive
            // vocabulary bound must be exactly representable.
            if config.vocab > 1 << 24 {
                return Err(VulkanError::UnsupportedShape(
                    "dense Vulkan vocabulary is too large for compact top-1".into(),
                ));
            }
            Some(ArenaRegion {
                offset: layout.total_size(),
                size: size_of::<f32>(),
            })
        } else {
            None
        };
        let mut ops = if f32_resident {
            let staging_size = layout
                .x
                .size
                .checked_add(layout.rope.size)
                .ok_or(VulkanError::OutOfMemory)?
                .max(layout.logits.size);
            let arena_size = layout
                .total_size()
                .checked_add(top1_word.map_or(0, |region| region.size))
                .ok_or(VulkanError::OutOfMemory)?;
            Qwen3Ops::new_resident(context, arena_size, descriptor_capacity, staging_size)?
        } else {
            Qwen3Ops::new_with_precision(context, layout, descriptor_capacity, precision)?
        };
        // The dense projections' single-row K-quant matmuls reach the pairs
        // kernel where the device's measured table says it wins; an
        // unmeasured device keeps the shared rule. This is the dense flag,
        // not the routed one: a dense session has no pair table.
        ops.enable_dense_paired_k_quants();
        if mapped.is_some() {
            ops.enable_paired_k_quants();
            for format in [GGMLType::Q4K, GGMLType::Q8_0] {
                if weights.projections().any(|w| w.ggml_type == format) {
                    ops.enable_short_projection(GpuWeightFormat::from_ggml_type(format)?);
                }
            }
        }
        if config.compensated_rms_norm {
            ops.enable_compensated_rms_norm()?;
        }
        if config.f32_kv_cpu_reductions {
            ops.enable_f32_kv_cpu_reductions();
        }

        let top1 = if let Some(word) = top1_word {
            Some(Top1 {
                pipeline: ops.add_shader(include_bytes!("../../shaders/bin/usvg_argmax.spv"))?,
                word,
                push: [
                    ops.f32_word(layout.logits, config.vocab, "top-1 logits")?,
                    config.vocab as u32,
                    ops.f32_word(word, 1, "top-1 token")?,
                ],
            })
        } else {
            None
        };
        let kv_count = config
            .n_head_kv
            .checked_mul(config.n_embd_head_k)
            .ok_or(VulkanError::OutOfMemory)?;
        let external_kv = external
            .then(|| ExternalKv::new(&mut ops, config.n_layer, capacity, kv_count))
            .transpose()?;
        if f32_resident && reused_buffers.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "F32 resident arena resizing is unsupported".into(),
            ));
        }
        let mut replay = reused_buffers.as_ref().map(|_| 0usize);
        let mut buffers = reused_buffers.unwrap_or_else(|| UploadedBuffers::new(context));
        let external_cache = external_cache_planned
            .then(|| ExternalKvCache::new(&mut ops, config.n_layer, capacity, kv_count, kv_is_f16))
            .transpose()?;
        let mut layers = Vec::with_capacity(config.n_layer);
        let mut packed_projections = false;
        let mut upload = |ops: &mut Qwen3Ops<'_>,
                          buffers: &mut UploadedBuffers,
                          replay: &mut Option<usize>,
                          matrices: &[DenseWeight<'_>]| {
            let kind = matrices[0].ggml_type;
            let packed = kind.type_traits().0 > 1;
            packed_projections |= packed;
            let format = GpuWeightFormat::from_ggml_type(kind)?;
            let mode = if ((weights.weight_only_projections || f32_resident) && packed)
                || (f32_resident && kind == GGMLType::F16)
            {
                GpuMatmulMode::WeightOnly
            } else {
                GpuMatmulMode::Prepared
            };
            let transposed = f32_resident
                && matrices[0].n_in.is_multiple_of(2)
                && matches!(kind, GGMLType::BF16 | GGMLType::F32);
            let formats = &[format; 3][..matrices.len()];
            let bindings = if let Some(file) = &mapped {
                let ranges = matrices
                    .iter()
                    .map(|m| buffers.upload_or_import_reused(file, m.bytes, replay))
                    .collect::<Result<Vec<_>, _>>()?;
                ops.bind_weight_ranges_mode(&ranges, formats, mode)?
            } else {
                let buffers = matrices
                    .iter()
                    .map(|matrix| match (transposed, kind) {
                        (true, GGMLType::F32) => buffers.upload_resident_transposed::<4>(*matrix),
                        (true, _) => buffers.upload_resident_transposed::<2>(*matrix),
                        (false, _) => buffers.upload_or_reuse(matrix.bytes, replay),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ops.bind_weight_buffers_mode(&buffers, formats, mode)?
            };
            Ok::<_, VulkanError>(Projection {
                bindings,
                transposed,
            })
        };

        for (layer_index, layer) in weights.layers.iter().enumerate() {
            let attn_norm_buffer =
                buffers.upload_or_reuse(bytemuck::cast_slice(layer.attn_norm), &mut replay)?;
            let attn_norm = ops.bind_buffers(&[attn_norm_buffer])?;

            let qkv_weights = [layer.wq, layer.wk, layer.wv];
            let qkv = if qkv_weights
                .iter()
                .all(|weight| weight.ggml_type == layer.wq.ggml_type)
            {
                ProjectionGroup::grouped(
                    upload(&mut ops, &mut buffers, &mut replay, &qkv_weights)?,
                    qkv_weights.len(),
                )
            } else if dense_group_projections_enabled() {
                // The projections that share a weight format are read by one
                // dispatch: the kernel has a slot per matrix, and a bigger
                // grid reads a cold matrix faster.
                let mut parts = Vec::new();
                for run in format_runs(&qkv_weights) {
                    let matrices: Vec<DenseWeight<'_>> =
                        run.iter().map(|&index| qkv_weights[index]).collect();
                    parts.push(ProjectionPart {
                        projection: upload(&mut ops, &mut buffers, &mut replay, &matrices)?,
                        count: run.len(),
                    });
                }
                ProjectionGroup::from_parts(parts)
            } else {
                ProjectionGroup::split(&[
                    upload(&mut ops, &mut buffers, &mut replay, &[layer.wq])?,
                    upload(&mut ops, &mut buffers, &mut replay, &[layer.wk])?,
                    upload(&mut ops, &mut buffers, &mut replay, &[layer.wv])?,
                ])
            };

            let qk_norm = match (layer.q_norm, layer.k_norm) {
                (Some(q_norm), Some(k_norm)) => {
                    let q_norm =
                        buffers.upload_or_reuse(bytemuck::cast_slice(q_norm), &mut replay)?;
                    let k_norm =
                        buffers.upload_or_reuse(bytemuck::cast_slice(k_norm), &mut replay)?;
                    ops.bind_buffers(&[q_norm, k_norm])?
                }
                (None, None) => ops.bind_buffers(&[])?,
                _ => {
                    return Err(VulkanError::UnsupportedShape(format!(
                        "layer {layer_index} has incomplete Q/K norm weights"
                    )))
                }
            };

            let wo = ProjectionGroup::grouped(
                upload(&mut ops, &mut buffers, &mut replay, &[layer.wo])?,
                1,
            );

            let ffn_norm_buffer =
                buffers.upload_or_reuse(bytemuck::cast_slice(layer.ffn_norm), &mut replay)?;
            let ffn_norm = ops.bind_buffers(&[ffn_norm_buffer])?;

            let gate_up = if layer.w_gate.ggml_type == layer.w_up.ggml_type {
                ProjectionGroup::grouped(
                    upload(
                        &mut ops,
                        &mut buffers,
                        &mut replay,
                        &[layer.w_gate, layer.w_up],
                    )?,
                    2,
                )
            } else {
                ProjectionGroup::split(&[
                    upload(&mut ops, &mut buffers, &mut replay, &[layer.w_gate])?,
                    upload(&mut ops, &mut buffers, &mut replay, &[layer.w_up])?,
                ])
            };

            let down = ProjectionGroup::grouped(
                upload(&mut ops, &mut buffers, &mut replay, &[layer.w_down])?,
                1,
            );
            layers.push(LayerBindings {
                attn_norm,
                qkv,
                qk_norm,
                wo,
                ffn_norm,
                gate_up,
                down,
            });
        }

        let output_norm_buffer =
            buffers.upload_or_reuse(bytemuck::cast_slice(weights.output_norm), &mut replay)?;
        let output_norm = ops.bind_buffers(&[output_norm_buffer])?;
        let output = upload(&mut ops, &mut buffers, &mut replay, &[weights.output])?;
        if replay.is_some_and(|index| index != buffers.values.len()) {
            return Err(VulkanError::UnsupportedShape(
                "resident weight count changed during arena resize".into(),
            ));
        }
        let delta_count = if f32_resident {
            0
        } else {
            config.n_layer * kv_count * max_rows // bounded by the arena layout
        };
        let vocab = config.vocab;
        let head_dim = config.n_embd_head_k;

        Ok(Self {
            context,
            ops,
            external_kv,
            external_cache,
            _buffers: buffers,
            _mapped: mapped,
            layers,
            output_norm,
            output,
            layout,
            config,
            capacity,
            max_rows,
            layers_per_submission: if f32_resident {
                context.dense_resident_batch_layers(packed_projections)
            } else if weights.weight_only_projections {
                8
            } else {
                usize::MAX
            },
            f32_resident,
            top1,
            #[cfg(test)]
            fail_after_row: None,
            commit_state: TokenCommitState::new(0, capacity),
            rope: vec![
                0.0;
                head_dim
                    .checked_mul(max_rows)
                    .ok_or(VulkanError::OutOfMemory)?
            ],
            logits: if compact_top1 {
                Vec::new()
            } else {
                vec![0.0; vocab]
            },
            k_delta: vec![0.0; delta_count],
            v_delta: vec![0.0; delta_count],
        })
    }

    /// The chunk size the session was built for.
    ///
    /// A caller that only wants to know whether its rows fit asks this
    /// first: building the weight list costs a tensor lookup per weight.
    pub(crate) fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub(crate) fn reserve_dense_rows(
        &mut self,
        weights: &DenseWeights<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if rows <= self.max_rows {
            return Ok(());
        }
        if self.f32_resident {
            return Err(VulkanError::UnsupportedShape(
                "resident decoder uses a fixed chunk size".into(),
            ));
        }
        // shortcut: growing beyond the initial chunk capacity reuploads weights;
        // retain uploads separately if resizing becomes frequent.
        let mut replacement = Self::new(self.config, weights, self.capacity, rows, self.context)?;
        // The cache is copied word for word, so it is the same copy whether
        // the cache holds F32 values or packed F16 ones: `count` is a number
        // of words here, and the replacement stores the same format.
        let count = self.layout.kv_k.size / 4;
        replacement.ops.write_f32(
            replacement.layout.kv_k,
            self.ops.read_f32(self.layout.kv_k, count)?,
        )?;
        replacement.ops.write_f32(
            replacement.layout.kv_v,
            self.ops.read_f32(self.layout.kv_v, count)?,
        )?;
        replacement.commit_state = self.commit_state;
        #[cfg(test)]
        {
            replacement.fail_after_row = self.fail_after_row;
        }
        *self = replacement;
        Ok(())
    }

    /// Replace the empty request arena while retaining its immutable weights.
    pub(crate) fn resize_empty(
        self,
        weights: &DenseWeights<'_>,
        capacity: usize,
        max_rows: usize,
        precision: GpuPrecision,
    ) -> Result<Self, VulkanError> {
        if self.f32_resident {
            return Err(VulkanError::UnsupportedShape(
                "F32 resident arena resizing is unsupported".into(),
            ));
        }
        Self::build(
            self.config,
            weights,
            capacity,
            max_rows,
            self.context,
            precision,
            false,
            false,
            self._mapped,
            Some(self._buffers),
        )
    }

    pub(crate) fn forward_token<'a>(
        &'a mut self,
        input: &[f32],
        position: usize,
    ) -> Result<GpuChunkResult<'a>, VulkanError> {
        self.forward_chunk(input, position, ChunkExtras::default(), 1, true)
    }

    pub(crate) fn forward_chunk<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        extras: ChunkExtras<'_>,
        rows: usize,
        project_logits: bool,
    ) -> Result<GpuChunkResult<'a>, VulkanError> {
        self.forward(
            input,
            base_position,
            ChunkInput::Positions(extras),
            rows,
            if project_logits {
                DenseOutput::Logits
            } else {
                DenseOutput::None
            },
        )
    }

    /// Run a chunk using the adapter's split-half coefficients, one row of
    /// cosines then sines per input token. The cache slot remains independent.
    pub(crate) fn forward_resident_chunk<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        coefficients: &[f32],
        rows: usize,
        output: DenseOutput,
    ) -> Result<GpuChunkResult<'a>, VulkanError> {
        self.forward(
            input,
            base_position,
            ChunkInput::Rotary(coefficients),
            rows,
            output,
        )
    }

    fn forward<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        chunk: ChunkInput<'_>,
        rows: usize,
        output: DenseOutput,
    ) -> Result<GpuChunkResult<'a>, VulkanError> {
        if self.f32_resident != matches!(chunk, ChunkInput::Rotary(_)) {
            return Err(VulkanError::UnsupportedShape(
                "mismatched dense rotary input mode".into(),
            ));
        }
        if let Err(error) = self.commit_state.begin(base_position, rows) {
            self.commit_state.abort();
            return Err(VulkanError::UnsupportedShape(error));
        }
        let (submissions, top1) =
            match self.forward_chunk_inner(input, base_position, chunk, rows, output) {
                Ok(result) => result,
                Err(error) => {
                    self.commit_state.abort();
                    return Err(error);
                }
            };
        let count = if self.f32_resident {
            0
        } else {
            self.config.n_layer * rows * self.config.n_head_kv * self.config.n_embd_head_k
        };
        Ok(GpuChunkResult {
            logits: if output == DenseOutput::Logits {
                &self.logits
            } else {
                &[]
            },
            top1,
            k_delta: &self.k_delta[..count],
            v_delta: &self.v_delta[..count],
            submissions,
        })
    }

    pub(crate) fn forward_hidden_token<'a>(
        &'a mut self,
        input: &[f32],
        position: usize,
    ) -> Result<&'a [f32], VulkanError> {
        self.forward_chunk(input, position, ChunkExtras::default(), 1, false)?;
        match self.ops.read_f32(self.layout.normed, self.config.n_embd) {
            Ok(hidden) => Ok(hidden),
            Err(error) => {
                self.commit_state.abort();
                Err(error)
            }
        }
    }

    /// Read back the last row's post-`output_norm` hidden state.
    ///
    /// `forward_chunk` records the output norm into `layout.normed` even
    /// when the LM head is skipped, so the hidden state is available after
    /// a `project_logits = false` chunk. The result is copied out of the
    /// arena mapping because the caller owns it beyond the next dispatch.
    pub(crate) fn read_hidden(&self) -> Result<Vec<f32>, VulkanError> {
        Ok(self
            .ops
            .read_f32(self.layout.normed, self.config.n_embd)?
            .to_vec())
    }

    /// Final residual stream of the most recent host-visible chunk. The
    /// output norm buffer holds only its last row, even for a batched prefill.
    pub(crate) fn residual_rows(&self, rows: usize) -> Result<&[f32], VulkanError> {
        if self.f32_resident || rows > self.max_rows {
            return Err(VulkanError::UnsupportedShape(
                "invalid dense residual read".into(),
            ));
        }
        self.ops.read_f32(self.layout.x, rows * self.config.n_embd)
    }

    fn record_weights(
        &self,
        commands: &TokenCommands<'_>,
        projection: Projection,
        input: ArenaRegion,
        outputs: &[(ArenaRegion, usize)],
        n_in: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        super::dense::record_weights(
            &self.ops,
            &self.layout,
            commands,
            projection,
            input,
            outputs,
            n_in,
            rows,
        )
    }

    fn forward_chunk_inner(
        &mut self,
        input: &[f32],
        base_position: usize,
        chunk: ChunkInput<'_>,
        rows: usize,
        output: DenseOutput,
    ) -> Result<(usize, Option<u32>), VulkanError> {
        let config = &self.config;
        let input_count = rows
            .checked_mul(config.n_embd)
            .ok_or(VulkanError::OutOfMemory)?;
        if input.len() != input_count
            || rows > self.max_rows
            || input.iter().any(|value| !value.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid dense chunk input={} rows={rows}/{}",
                input.len(),
                self.max_rows
            )));
        }
        let kv_count = config
            .n_head_kv
            .checked_mul(config.n_embd_head_k)
            .ok_or(VulkanError::OutOfMemory)?;
        if let ChunkInput::Rotary(coefficients) = chunk {
            if coefficients.len() != rows * config.n_embd_head_k
                || coefficients.iter().any(|value| !value.is_finite())
            {
                return Err(VulkanError::UnsupportedShape(
                    "invalid dense rotary coefficients".into(),
                ));
            }
        }
        let top1 = if output == DenseOutput::Top1 {
            Some(self.top1.ok_or_else(|| {
                VulkanError::UnsupportedShape("dense Vulkan compact top-1 is not enabled".into())
            })?)
        } else {
            None
        };
        // Acquire the shared submission guard before touching mapped arena bytes.
        let mut commands = TokenCommands::begin(self.context)?;
        let phase = if rows == 1 {
            "decoder.token"
        } else {
            "decoder.prefill"
        };
        commands.mark(phase);
        self.ops
            .record_host_write_f32(&commands, self.layout.x, 0, input)?;
        #[cfg(test)]
        let failure = match self.fail_after_row.take() {
            Some(row) if row < rows => Some(row),
            Some(row) => {
                self.fail_after_row = Some(row - rows);
                None
            }
            None => None,
        };
        #[cfg(test)]
        let rows = failure.map_or(rows, |row| row + 1);
        let extra = match chunk {
            ChunkInput::Rotary(coefficients) => {
                self.ops.record_host_write_f32(
                    &commands,
                    self.layout.rope,
                    self.layout.x.size,
                    &coefficients[..rows * config.n_embd_head_k],
                )?;
                ChunkExtras::default()
            }
            ChunkInput::Positions(extras) => {
                for row in 0..rows {
                    let slot = base_position + row;
                    let coefficients = &mut self.rope
                        [row * config.n_embd_head_k..(row + 1) * config.n_embd_head_k];
                    match (config.rope_mrope_sections, extras.positions) {
                        (Some(sections), Some(positions)) => {
                            // Qwen3-VL also rotates split-half pairs and supplies
                            // separate angle tables for each M-RoPE position.
                            let position =
                                positions.get(row).copied().unwrap_or([slot, slot, slot, 0]);
                            super::ops::fill_rope_mrope_interleaved(
                                coefficients,
                                position,
                                sections,
                                config.freq_base,
                                config.n_embd_head_k,
                            );
                        }
                        _ => fill_rope_coefficients(
                            coefficients,
                            slot,
                            config.freq_base,
                            config.rope_layout,
                        ),
                    }
                }
                self.ops
                    .write_f32(self.layout.rope, &self.rope[..rows * config.n_embd_head_k])?;
                extras
            }
        };
        // The DeepStack planes for this chunk, laid out `[layer][row][n_embd]`
        // so one layer's plane is the contiguous block the layer loop adds.
        if let Some(deepstack) = extra.deepstack {
            let layers = config.n_deepstack_layers;
            let expected = layers
                .checked_mul(rows)
                .and_then(|count| count.checked_mul(config.n_embd))
                .ok_or(VulkanError::OutOfMemory)?;
            if deepstack.len() != expected {
                return Err(VulkanError::UnsupportedShape(format!(
                    "deepstack chunk has {} values, expected {expected}",
                    deepstack.len()
                )));
            }
            // The arena holds the planes as `[layer][arena_row][n_embd]`, so
            // layer 1's plane starts one *arena* row block further on, not
            // one chunk row block. Writing the chunk contiguously would put
            // layer 1's rows where the arena still expects layer 0.
            let arena_rows =
                self.layout.deepstack.size / (layers * config.n_embd * std::mem::size_of::<f32>());
            for layer in 0..layers {
                let src =
                    &deepstack[layer * rows * config.n_embd..(layer + 1) * rows * config.n_embd];
                let dst = self
                    .layout
                    .deepstack
                    .shifted(layer * arena_rows * config.n_embd * std::mem::size_of::<f32>());
                self.ops.write_f32(dst, src)?;
            }
        }
        let mut submissions = 1;
        // The logical layer owns the KV slot; the physical layer owns the
        // weights. A loop architecture repeats the physical layers, so the
        // weights are read once per loop and every logical layer keeps its
        // own KV.
        for logical_layer in 0..config.n_layer {
            if logical_layer == 0 {
                commands.mark("decoder.input");
            }
            let bindings = &self.layers[logical_layer % config.n_physical_layer];
            record_dense_layer(
                &self.ops,
                &commands,
                &self.layout,
                bindings,
                config,
                logical_layer,
                self.capacity,
                base_position,
                rows,
                extra.deepstack.is_some(),
                self.f32_resident,
                self.external_kv.as_ref(),
                self.external_cache.as_ref(),
            )?;
            // The end of a loop but not the end of the model: the residual
            // stream is RMS-normalised before the next loop reads it.
            if config.loop_final_norm
                && (logical_layer + 1) % config.n_physical_layer == 0
                && logical_layer + 1 < config.n_layer
            {
                self.ops.record_rms_norm_rows(
                    &commands,
                    self.output_norm,
                    self.layout.x,
                    self.layout.x,
                    config.n_embd,
                    config.eps,
                    rows,
                    config.n_embd,
                    config.n_embd,
                )?;
                commands.mark("decoder.rms_norm");
            }
            #[cfg(test)]
            if let Some(row) = failure {
                commands.submit_and_wait()?;
                return Err(VulkanError::UnsupportedShape(format!(
                    "injected dense GPU failure after row {row}"
                )));
            }
            let completed_layers = logical_layer + 1;
            if completed_layers < config.n_layer
                && completed_layers.is_multiple_of(self.layers_per_submission)
            {
                if self.f32_resident {
                    commands.submit_and_reopen()?;
                } else {
                    commands.submit_and_wait()?;
                    commands = TokenCommands::begin(self.context)?;
                }
                commands.mark(phase);
                submissions += 1;
            }
        }
        if output != DenseOutput::None || !self.f32_resident {
            let last = self
                .layout
                .x
                .shifted((rows - 1) * config.n_embd * size_of::<f32>());
            self.ops.record_rms_norm(
                &commands,
                self.output_norm,
                last,
                self.layout.normed,
                config.n_embd,
                config.eps,
            )?;
            commands.mark("decoder.rms_norm");
        }
        if output != DenseOutput::None {
            if self.f32_resident {
                self.ops
                    .record_clear_logits(&commands, self.layout.logits)?;
            }
            if let Some(top1) = top1 {
                // Poison this word so a dropped reduction cannot return a
                // valid ID left behind by the previous token.
                self.ops.record_clear_logits(&commands, top1.word)?;
            }
            self.record_weights(
                &commands,
                self.output,
                self.layout.normed,
                &[(self.layout.logits, config.vocab)],
                config.n_embd,
                1,
            )?;
            commands.mark("decoder.lm_head");
        }
        let mut token = None;
        match output {
            DenseOutput::None => {
                // The host reads what this submission writes.
                commands.host_reads_arena();
                commands.submit_and_wait()?
            }
            DenseOutput::Logits => {
                if self.f32_resident {
                    self.logits.resize(config.vocab, 0.0);
                    self.ops
                        .submit_read_f32(commands, self.layout.logits, &mut self.logits)?;
                } else {
                    // The host reads what this submission writes.
                    commands.host_reads_arena();
                    commands.submit_and_wait()?;
                    self.logits
                        .copy_from_slice(self.ops.read_f32(self.layout.logits, config.vocab)?);
                }
            }
            DenseOutput::Top1 => {
                let top1 = top1.expect("compact top-1 was validated before recording");
                self.ops
                    .record_custom(&commands, top1.pipeline, None, &top1.push, [1, 1, 1])?;
                commands.mark("decoder.top1");
                let mut selected = [f32::NAN];
                self.ops
                    .submit_read_f32(commands, top1.word, &mut selected)?;
                let [id] = selected;
                if !(0.0..config.vocab as f32).contains(&id) || id.fract() != 0.0 {
                    return Err(VulkanError::UnsupportedShape(
                        "dense Vulkan chunk produced invalid top-1 output".into(),
                    ));
                }
                token = Some(id as u32);
            }
        }
        let invalid_kv = if !self.f32_resident {
            let delta_count = config.n_layer * rows * kv_count;
            // The F16 KV path packs the deltas two values per word, so they
            // come back as F16 and are widened here (COMPLETED_NOTES §3.27).
            if matches!(config.attention_mode, AttentionMode::PreparedF16) {
                self.k_delta[..delta_count]
                    .copy_from_slice(&self.ops.read_f16(self.layout.kv_delta_k, delta_count)?);
                self.v_delta[..delta_count]
                    .copy_from_slice(&self.ops.read_f16(self.layout.kv_delta_v, delta_count)?);
            } else {
                self.k_delta[..delta_count]
                    .copy_from_slice(self.ops.read_f32(self.layout.kv_delta_k, delta_count)?);
                self.v_delta[..delta_count]
                    .copy_from_slice(self.ops.read_f32(self.layout.kv_delta_v, delta_count)?);
            }
            self.k_delta[..delta_count]
                .iter()
                .chain(&self.v_delta[..delta_count])
                .any(|value| !value.is_finite())
        } else {
            false
        };
        if invalid_kv
            || (!self.f32_resident
                && (self
                    .ops
                    .read_f32(self.layout.x, input_count)?
                    .iter()
                    .any(|value| !value.is_finite())
                    || self
                        .ops
                        .read_f32(self.layout.normed, config.n_embd)?
                        .iter()
                        .any(|value| !value.is_finite())))
            || (output == DenseOutput::Logits && self.logits.iter().any(|value| !value.is_finite()))
        {
            return Err(VulkanError::UnsupportedShape(
                "dense Vulkan chunk produced non-finite output".into(),
            ));
        }
        Ok((submissions, token))
    }

    pub(crate) fn commit_token(&mut self) {
        self.commit_state.commit();
    }

    /// Rewind the committed length to `len`, so the next chunk continues from
    /// there.
    ///
    /// The device cache is written by position, so the rows past `len` keep
    /// their old values until the next chunk overwrites them. Nothing reads
    /// them in between: the attention of the next chunk only looks at the
    /// rows the chunk itself writes plus the ones before `len`.
    pub(crate) fn truncate(&mut self, len: usize) -> Result<(), VulkanError> {
        self.commit_state
            .truncate(len)
            .map_err(VulkanError::UnsupportedShape)
    }

    pub(crate) fn has_external_kv(&self) -> bool {
        self.external_kv.is_some()
    }

    pub(crate) fn abort_token(&mut self) {
        self.commit_state.abort();
    }

    pub(crate) fn reset(&mut self) {
        self.commit_state.reset();
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn weight_only_dense_batches_layer_submissions() {
    const WIDTH: usize = 32;
    let context = crate::vulkan::leaked_test_context();
    let shape = DenseShape {
        n_embd: WIDTH,
        n_ff: WIDTH,
        n_layer: 9,
        n_physical_layer: 9,
        loop_final_norm: false,
        n_head: 1,
        n_head_kv: 1,
        n_embd_head_k: WIDTH,
        n_embd_head_v: WIDTH,
        eps: 1e-6,
        has_qk_norm: false,
        vocab: 1,
        freq_base: 10_000.0,
        rope_layout: RopeLayout::Neox,
        rope_mrope_sections: None,
        n_deepstack_layers: 0,
        approximate_silu_multiline: true,
        attention_mode: super::ops::AttentionMode::PreparedF16,
        compensated_rms_norm: false,
        f32_kv_cpu_reductions: false,
    };
    let norm = [1.0; WIDTH];
    let values = [1.0_f32 / 64.0; WIDTH * WIDTH];
    let weight = DenseWeight {
        bytes: bytemuck::cast_slice(&values),
        ggml_type: GGMLType::F32,
        n_in: WIDTH,
        n_out: WIDTH,
    };
    let run = |weight_only_projections, submissions| {
        let weights = DenseWeights {
            layers: (0..shape.n_layer)
                .map(|_| DenseLayer {
                    attn_norm: &norm,
                    ffn_norm: &norm,
                    q_norm: None,
                    k_norm: None,
                    wq: weight,
                    wk: weight,
                    wv: weight,
                    wo: weight,
                    w_gate: weight,
                    w_up: weight,
                    w_down: weight,
                })
                .collect(),
            output_norm: &norm,
            output: DenseWeight {
                bytes: bytemuck::cast_slice(&values[..WIDTH]),
                n_out: 1,
                ..weight
            },
            weight_only_projections,
        };
        let mut session = DenseVulkanSession::new(shape, &weights, 4, 2, context).unwrap();
        [(0, 2), (2, 1)].map(|(position, rows)| {
            let before = context.submission_count();
            let result = session
                .forward_chunk(
                    &norm.repeat(rows),
                    position,
                    ChunkExtras::default(),
                    rows,
                    true,
                )
                .unwrap();
            assert_eq!(context.submission_count() - before, submissions);
            let last_layer = (shape.n_layer - 1) * rows * WIDTH;
            let values = [
                result.logits[0],
                result.k_delta[last_layer],
                result.v_delta[last_layer],
            ];
            session.commit_token();
            values
        })
    };
    let baseline = run(false, 1);
    for (expected, actual) in baseline
        .into_iter()
        .flatten()
        .zip(run(true, 2).into_iter().flatten())
    {
        assert!(expected.is_finite() && (expected - actual).abs() <= 1e-5);
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn resident_dense_mixed_groups_match_single_and_chunked_prefill() {
    const WIDTH: usize = 32;
    let context = crate::vulkan::leaked_test_context();
    let shape = DenseShape {
        n_embd: WIDTH,
        n_ff: WIDTH,
        n_layer: 18,
        n_physical_layer: 18,
        loop_final_norm: false,
        n_head: 1,
        n_head_kv: 1,
        n_embd_head_k: WIDTH,
        n_embd_head_v: WIDTH,
        eps: 1e-5,
        has_qk_norm: false,
        vocab: WIDTH,
        freq_base: 10_000.0,
        rope_layout: RopeLayout::Neox,
        rope_mrope_sections: None,
        n_deepstack_layers: 0,
        approximate_silu_multiline: true,
        attention_mode: AttentionMode::F32Kv,
        compensated_rms_norm: false,
        f32_kv_cpu_reductions: false,
    };
    let norm = [1.0; WIDTH];
    let values: [f32; WIDTH * WIDTH] =
        std::array::from_fn(|i| if i / WIDTH == i % WIDTH { 0.125 } else { 0.0 });
    let f16 = values.map(crate::ops::f32_to_f16);
    let bf16 = values.map(|value| (value.to_bits() >> 16) as u16);
    let mut q8 = [0; WIDTH * 34];
    for (row, bytes) in q8.chunks_exact_mut(34).enumerate() {
        bytes[..2].copy_from_slice(&crate::ops::f32_to_f16(0.125).to_le_bytes());
        bytes[2 + row] = 1;
    }
    let weight = |ggml_type, bytes| DenseWeight {
        bytes,
        ggml_type,
        n_in: WIDTH,
        n_out: WIDTH,
    };
    let f32 = weight(GGMLType::F32, bytemuck::cast_slice(&values));
    let weights = DenseWeights {
        layers: (0..shape.n_layer)
            .map(|_| DenseLayer {
                attn_norm: &norm,
                ffn_norm: &norm,
                q_norm: None,
                k_norm: None,
                wq: f32,
                wk: weight(GGMLType::BF16, bytemuck::cast_slice(&bf16)),
                wv: weight(GGMLType::F16, bytemuck::cast_slice(&f16)),
                wo: f32,
                w_gate: weight(GGMLType::Q8_0, &q8),
                w_up: f32,
                w_down: f32,
            })
            .collect(),
        output_norm: &norm,
        output: f32,
        weight_only_projections: true,
    };
    let mut session =
        DenseVulkanSession::new_f32_resident(shape, &weights, 8, 3, context, false).unwrap();
    assert_eq!(session.layout.scores.size, 0);
    let input: [f32; 3 * WIDTH] = std::array::from_fn(|i| (i % 13) as f32 * 0.05 - 0.3);
    let mut rope = [0.0; 3 * WIDTH];
    for (row, coefficients) in rope.chunks_exact_mut(WIDTH).enumerate() {
        fill_rope_coefficients(
            coefficients,
            row * 3 + 7,
            shape.freq_base,
            shape.rope_layout,
        );
    }
    let run = |session: &mut DenseVulkanSession, start: usize, end: usize, output| {
        let before = context.submission_count();
        let result = session
            .forward_resident_chunk(
                &input[start * WIDTH..end * WIDTH],
                start,
                &rope[start * WIDTH..end * WIDTH],
                end - start,
                output,
            )
            .unwrap();
        assert_eq!(result.submissions, 3);
        assert_eq!(context.submission_count() - before, 3);
        assert!(result.k_delta.is_empty() && result.v_delta.is_empty());
        let values = result.logits.to_vec();
        session.commit_token();
        values
    };
    let expected = run(&mut session, 0, 3, DenseOutput::Logits);
    session.reset();
    assert!(run(&mut session, 0, 2, DenseOutput::None).is_empty());
    let actual = run(&mut session, 2, 3, DenseOutput::Logits);
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!((actual - expected).abs() <= 5e-5, "{actual} vs {expected}");
    }
}

#[test]
#[ignore = "requires a Vulkan device"]
fn resident_dense_top1_reads_one_word_and_rejects_non_finite_logits() {
    const WIDTH: usize = 32;
    const VOCAB: usize = 133;
    let context = crate::vulkan::leaked_test_context();
    let shape = DenseShape {
        n_embd: WIDTH,
        n_ff: WIDTH,
        n_layer: 1,
        n_physical_layer: 1,
        loop_final_norm: false,
        n_head: 1,
        n_head_kv: 1,
        n_embd_head_k: WIDTH,
        n_embd_head_v: WIDTH,
        eps: 1e-5,
        has_qk_norm: false,
        vocab: VOCAB,
        freq_base: 10_000.0,
        rope_layout: RopeLayout::Neox,
        rope_mrope_sections: None,
        n_deepstack_layers: 0,
        approximate_silu_multiline: true,
        attention_mode: AttentionMode::F32Kv,
        compensated_rms_norm: false,
        f32_kv_cpu_reductions: false,
    };
    let norm = [1.0; WIDTH];
    let zero = [0.0f32; WIDTH * WIDTH];
    let layer_weight = DenseWeight {
        bytes: bytemuck::cast_slice(&zero),
        ggml_type: GGMLType::F32,
        n_in: WIDTH,
        n_out: WIDTH,
    };
    let mut head = [0.0f32; WIDTH * VOCAB];
    // The two winning indices span lanes and strides. Lane 0 holds the later ID.
    head[63 * WIDTH] = 2.0;
    head[128 * WIDTH] = 2.0;
    let mut identity_rope = [0.0; WIDTH];
    identity_rope[..WIDTH / 2].fill(1.0);
    let mut session_for = |non_finite| {
        head[132 * WIDTH] = non_finite;
        let weights = DenseWeights {
            layers: vec![DenseLayer {
                attn_norm: &norm,
                ffn_norm: &norm,
                q_norm: None,
                k_norm: None,
                wq: layer_weight,
                wk: layer_weight,
                wv: layer_weight,
                wo: layer_weight,
                w_gate: layer_weight,
                w_up: layer_weight,
                w_down: layer_weight,
            }],
            output_norm: &norm,
            output: DenseWeight {
                bytes: bytemuck::cast_slice(&head),
                n_out: VOCAB,
                ..layer_weight
            },
            weight_only_projections: true,
        };
        DenseVulkanSession::new_f32_resident(shape, &weights, 3, 1, context, true).unwrap()
    };
    let step = |session: &mut DenseVulkanSession, pos, output, bytes| {
        let before = context.compute_stats();
        let chunk = session.forward_resident_chunk(&norm, pos, &identity_rope, 1, output);
        let stats = context.compute_stats().since(before);
        assert_eq!(stats.host_read_bytes, bytes);
        assert_eq!(stats.submissions, 1);
        chunk.map(|chunk| (chunk.top1, chunk.logits.to_vec()))
    };

    let mut session = session_for(0.0);
    assert_eq!(
        step(&mut session, 0, DenseOutput::None, 0).unwrap(),
        (None, vec![])
    );
    session.commit_token();
    assert_eq!(
        step(&mut session, 1, DenseOutput::Top1, 4).unwrap(),
        (Some(63), vec![])
    );
    session.commit_token();
    let (top1, logits) = step(&mut session, 2, DenseOutput::Logits, (VOCAB * 4) as u64).unwrap();
    assert_eq!(top1, None);
    assert_eq!(logits.len(), VOCAB);
    assert_eq!(crate::ops::argmax_f32(&logits), 63);

    for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut session = session_for(non_finite);
        // An invalid head must be ignored by prefill chunks that only build KV.
        assert!(step(&mut session, 0, DenseOutput::None, 0).is_ok());
        session.commit_token();
        assert!(step(&mut session, 1, DenseOutput::Top1, 4).is_err());
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DenseWeight<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GGMLType,
    pub n_in: usize,
    pub n_out: usize,
}
impl DenseWeight<'_> {
    fn validate(&self, n_in: usize, n_out: usize) -> Result<(), VulkanError> {
        self.validate_storage(n_in, n_out)?;
        if self.ggml_type == GGMLType::F16
            && crate::ops::f16_uses_neon_accumulators(n_in)
            && !n_in.is_multiple_of(32)
        {
            return Err(VulkanError::UnsupportedShape(
                "dense weight shape or storage mismatch".into(),
            ));
        }
        Ok(())
    }

    fn validate_storage(&self, n_in: usize, n_out: usize) -> Result<(), VulkanError> {
        GpuWeightFormat::from_ggml_type(self.ggml_type)?;
        let (block, size) = self.ggml_type.type_traits();
        let length = n_in
            .checked_div(block)
            .and_then(|n| n.checked_mul(n_out))
            .and_then(|n| n.checked_mul(size));
        if self.n_in != n_in
            || self.n_out != n_out
            || n_in == 0
            || n_out == 0
            || !n_in.is_multiple_of(block)
            || length != Some(self.bytes.len())
        {
            return Err(VulkanError::UnsupportedShape(
                "dense weight shape or storage mismatch".into(),
            ));
        }
        Ok(())
    }
}

impl<'a> DenseWeight<'a> {
    pub(crate) fn from_linear(linear: &'a crate::ops::nn::Linear<'_>) -> Result<Self, VulkanError> {
        let weight = linear.binding().weight;
        if linear.bias().is_some() {
            return Err(VulkanError::UnsupportedShape(
                "dense projection has a bias".into(),
            ));
        }
        Ok(Self {
            bytes: weight.kernel.weight_bytes().ok_or_else(|| {
                VulkanError::UnsupportedShape("missing dense projection weights".into())
            })?,
            ggml_type: weight.ggml_type,
            n_in: weight.n_in,
            n_out: weight.n_out,
        })
    }
}
pub(crate) struct DenseLayer<'a> {
    pub attn_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub wq: DenseWeight<'a>,
    pub wk: DenseWeight<'a>,
    pub wv: DenseWeight<'a>,
    pub wo: DenseWeight<'a>,
    pub w_gate: DenseWeight<'a>,
    pub w_up: DenseWeight<'a>,
    pub w_down: DenseWeight<'a>,
}
pub(crate) struct DenseWeights<'a> {
    pub layers: Vec<DenseLayer<'a>>,
    pub output_norm: &'a [f32],
    pub output: DenseWeight<'a>,
    pub weight_only_projections: bool,
}
impl<'a> DenseWeights<'a> {
    pub(super) fn projections(&self) -> impl Iterator<Item = DenseWeight<'a>> + '_ {
        std::iter::once(self.output).chain(self.layers.iter().flat_map(|layer| {
            [
                layer.wq,
                layer.wk,
                layer.wv,
                layer.wo,
                layer.w_gate,
                layer.w_up,
                layer.w_down,
            ]
        }))
    }

    fn validate(&self, c: &DenseShape, f32_resident: bool) -> Result<(), VulkanError> {
        let invalid =
            || VulkanError::UnsupportedShape("invalid dense geometry or norm weights".into());
        if c.n_layer == 0
            || c.n_physical_layer == 0
            || self.layers.len() != c.n_physical_layer
            || c.n_layer % c.n_physical_layer != 0
            || c.n_head == 0
            || c.n_head_kv == 0
            || !c.n_head.is_multiple_of(c.n_head_kv)
            || c.n_embd_head_k == 0
            || c.n_embd_head_k != c.n_embd_head_v
            || !c.n_embd_head_k.is_multiple_of(2)
            || !c.eps.is_finite()
            || c.eps <= 0.0
            || !c.freq_base.is_finite()
            || c.freq_base <= 0.0
        {
            return Err(invalid());
        }
        let q = c.n_head.checked_mul(c.n_embd_head_k).ok_or_else(invalid)?;
        let kv = c
            .n_head_kv
            .checked_mul(c.n_embd_head_k)
            .ok_or_else(invalid)?;
        let norm = |w: &[f32], n| -> Result<(), VulkanError> {
            if w.len() != n || w.iter().any(|v| !v.is_finite()) {
                Err(invalid())
            } else {
                Ok(())
            }
        };
        norm(self.output_norm, c.n_embd)?;
        self.output.validate(c.n_embd, c.vocab)?;
        for l in &self.layers {
            norm(l.attn_norm, c.n_embd)?;
            norm(l.ffn_norm, c.n_embd)?;
            match (c.has_qk_norm, l.q_norm, l.k_norm) {
                (false, None, None) => (),
                (true, Some(q), Some(k)) => {
                    norm(q, c.n_embd_head_k)?;
                    norm(k, c.n_embd_head_k)?;
                }
                _ => return Err(invalid()),
            }
            for (w, ni, no) in [
                (&l.wq, c.n_embd, q),
                (&l.wk, c.n_embd, kv),
                (&l.wv, c.n_embd, kv),
                (&l.wo, q, c.n_embd),
                (&l.w_gate, c.n_embd, c.n_ff),
                (&l.w_up, c.n_embd, c.n_ff),
                (&l.w_down, c.n_ff, c.n_embd),
            ] {
                w.validate(ni, no)?;
            }
            if !f32_resident && l.w_gate.ggml_type != l.w_up.ggml_type {
                return Err(VulkanError::UnsupportedShape(
                    "heterogeneous gate/up formats".into(),
                ));
            }
        }
        Ok(())
    }
}
