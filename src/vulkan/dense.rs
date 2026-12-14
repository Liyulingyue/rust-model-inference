//! Dense command recording shared by model adapters. No step submits or reads back.
use super::ops::{
    fill_rope_coefficients, ArenaLayout, ArenaRegion, AttentionMode, ExpertSelection,
    GpuMatmulMode, GpuMatmulSpec, GpuPrecision, GpuWeightFormat, OperatorBindings, Qwen3Ops,
    RopeLayout, TokenCommands,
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
    pub n_layer: usize,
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
    /// Whether the F32 KV attention's value kernel sums in the CPU's order.
    ///
    /// The compensated sum is the more accurate one, but the models that
    /// compare against the CPU need the CPU's order to agree with it bit
    /// for bit. False keeps the compensated sum.
    pub f32_kv_cpu_value_reduction: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum QkvBindings {
    Grouped(OperatorBindings),
    Split([OperatorBindings; 3]),
}

#[derive(Clone, Copy)]
pub(crate) struct LayerBindings {
    pub(crate) attn_norm: OperatorBindings,
    pub(crate) qkv: QkvBindings,
    pub(crate) qk_norm: OperatorBindings,
    pub(crate) wo: OperatorBindings,
    pub(crate) ffn_norm: OperatorBindings,
    pub(crate) gate_up: OperatorBindings,
    pub(crate) down: OperatorBindings,
}

pub(crate) fn record_weights(
    ops: &Qwen3Ops<'_>,
    layout: &ArenaLayout,
    commands: &TokenCommands<'_>,
    bindings: OperatorBindings,
    input: ArenaRegion,
    outputs: &[(ArenaRegion, usize)],
    n_in: usize,
    rows: usize,
) -> Result<(), VulkanError> {
    let outputs: Vec<_> = outputs
        .iter()
        .map(|&(region, width)| {
            Ok((
                region,
                width,
                width.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
            ))
        })
        .collect::<Result<_, VulkanError>>()?;
    ops.record_weight_matmul_rows(
        commands,
        bindings,
        input,
        layout.q8,
        layout.q8_scales,
        layout.q4_1_input_sums,
        layout.q8k,
        layout.q8k_scales,
        &outputs,
        n_in,
        rows,
        n_in,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_dense_layer(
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
                    let binding = match projections {
                        [(DenseMatrix::Q, _), (DenseMatrix::K, _), (DenseMatrix::V, _)] => {
                            bindings.qkv
                        }
                        [(DenseMatrix::Gate, _), (DenseMatrix::Up, _)] => {
                            QkvBindings::Grouped(bindings.gate_up)
                        }
                        [(DenseMatrix::AttnOut, _)] => QkvBindings::Grouped(bindings.wo),
                        [(DenseMatrix::Down, _)] => QkvBindings::Grouped(bindings.down),
                        _ => {
                            return Err(VulkanError::UnsupportedShape(
                                "unsupported dense projection group".into(),
                            ))
                        }
                    };
                    match binding {
                        QkvBindings::Grouped(binding) => record_weights(
                            ops,
                            layout,
                            commands,
                            binding,
                            region(input),
                            outputs,
                            width(input),
                            rows,
                        )?,
                        QkvBindings::Split(split) => {
                            for (binding, output) in split.iter().zip(outputs) {
                                record_weights(
                                    ops,
                                    layout,
                                    commands,
                                    *binding,
                                    region(input),
                                    &[*output],
                                    width(input),
                                    rows,
                                )?;
                            }
                        }
                    }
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
                    let write = match config.attention_mode {
                        AttentionMode::F32Kv => Qwen3Ops::record_kv_write_rows_f32,
                        AttentionMode::PreparedF16 | AttentionMode::OnlineF32 => {
                            Qwen3Ops::record_kv_write_rows
                        }
                    };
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
                    )?;
                }
                DenseOp::Attention => {
                    ops.record_attention_rows(
                        &commands,
                        layout.q,
                        layout.kv_k,
                        layout.kv_v,
                        layout.scores,
                        layout.attn,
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

pub(crate) struct GpuChunkResult<'a> {
    pub(crate) logits: &'a [f32],
    pub(crate) k_delta: &'a [f32],
    pub(crate) v_delta: &'a [f32],
}

pub(crate) struct UploadedBuffers {
    context: &'static VulkanContext,
    values: Vec<GpuBuffer>,
}

impl UploadedBuffers {
    pub(crate) fn new(context: &'static VulkanContext) -> Self {
        Self {
            context,
            values: Vec::new(),
        }
    }

    /// The device this session uploads to.
    pub(crate) fn context(&self) -> &'static VulkanContext {
        self.context
    }

    pub(crate) fn upload(&mut self, bytes: &[u8]) -> Result<GpuBuffer, VulkanError> {
        let buffer = unsafe { self.context.upload_device_static(bytes)? };
        self.values.push(buffer);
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
    pub(crate) fn upload_filled(
        &mut self,
        size: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<GpuBuffer, VulkanError> {
        let buffer = unsafe { self.context.upload_static_filled(size, fill)? };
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
        let buffer = match (transposed, spec.format) {
            (true, GpuWeightFormat::F32) => {
                let values = weight.kernel.f32_slice().ok_or_else(|| {
                    VulkanError::UnsupportedShape("missing F32 projection weights".into())
                })?;
                buffers.upload_f32_transposed(values, dense.n_in)?
            }
            (true, _) => buffers.upload_half_transposed(dense.bytes, dense.n_in)?,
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
    weight.validate(weight.n_in, weight.n_out)?;
    Ok((spec, weight))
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

#[cfg(test)]
mod transpose_tests {
    use super::transpose_f32_weights;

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

pub(crate) struct DenseVulkanSession {
    context: &'static VulkanContext,
    ops: Qwen3Ops<'static>,
    _buffers: UploadedBuffers,
    layers: Vec<LayerBindings>,
    output_norm: OperatorBindings,
    output: OperatorBindings,
    layout: ArenaLayout,
    config: DenseShape,
    capacity: usize,
    max_rows: usize,
    weight_only_projections: bool,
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
    ) -> Result<Self, VulkanError> {
        weights.validate(&config)?;
        if !context.supports_shader_float16() {
            return Err(VulkanError::UnsupportedShape(
                "dense Vulkan requires shaderFloat16".into(),
            ));
        }
        let layout = ArenaLayout::build_rows(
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
        )?;
        let descriptor_capacity = config
            .n_layer
            .checked_mul(9)
            .and_then(|count| count.checked_add(3))
            .ok_or(VulkanError::OutOfMemory)?;
        let mut ops =
            Qwen3Ops::new_with_precision(context, layout, descriptor_capacity, precision)?;
        if config.compensated_rms_norm {
            ops.enable_compensated_rms_norm()?;
        }
        if config.f32_kv_cpu_value_reduction {
            ops.enable_f32_kv_cpu_value_reduction();
        }
        let mut buffers = UploadedBuffers::new(context);
        let mut layers = Vec::with_capacity(config.n_layer);
        let bind = |ops: &mut Qwen3Ops<'_>, buffers: &[GpuBuffer], kinds: &[GGMLType]| {
            let formats = kinds
                .iter()
                .copied()
                .map(GpuWeightFormat::from_ggml_type)
                .collect::<Result<Vec<_>, _>>()?;
            let mode = if weights.weight_only_projections && kinds[0].type_traits().0 > 1 {
                GpuMatmulMode::WeightOnly
            } else {
                GpuMatmulMode::Prepared
            };
            ops.bind_weight_buffers_mode(buffers, &formats, mode)
        };

        for (layer_index, layer) in weights.layers.iter().enumerate() {
            let attn_norm_buffer = buffers.upload_f32(&layer.attn_norm)?;
            let attn_norm = ops.bind_buffers(&[attn_norm_buffer])?;

            let qkv_buffers = [
                buffers.upload(layer.wq.bytes)?,
                buffers.upload(layer.wk.bytes)?,
                buffers.upload(layer.wv.bytes)?,
            ];
            let qkv_types = [layer.wq.ggml_type, layer.wk.ggml_type, layer.wv.ggml_type];
            let qkv = if qkv_types.iter().all(|kind| *kind == qkv_types[0]) {
                QkvBindings::Grouped(bind(&mut ops, &qkv_buffers, &qkv_types)?)
            } else {
                QkvBindings::Split([
                    bind(&mut ops, &qkv_buffers[0..1], &qkv_types[0..1])?,
                    bind(&mut ops, &qkv_buffers[1..2], &qkv_types[1..2])?,
                    bind(&mut ops, &qkv_buffers[2..3], &qkv_types[2..3])?,
                ])
            };

            let qk_norm = match (layer.q_norm, layer.k_norm) {
                (Some(q_norm), Some(k_norm)) => {
                    let q_norm = buffers.upload_f32(q_norm)?;
                    let k_norm = buffers.upload_f32(k_norm)?;
                    ops.bind_buffers(&[q_norm, k_norm])?
                }
                (None, None) => ops.bind_buffers(&[])?,
                _ => {
                    return Err(VulkanError::UnsupportedShape(format!(
                        "layer {layer_index} has incomplete Q/K norm weights"
                    )))
                }
            };

            let wo_buffer = buffers.upload(layer.wo.bytes)?;
            let wo = bind(&mut ops, &[wo_buffer], &[layer.wo.ggml_type])?;

            let ffn_norm_buffer = buffers.upload_f32(&layer.ffn_norm)?;
            let ffn_norm = ops.bind_buffers(&[ffn_norm_buffer])?;

            let gate_up_buffers = [
                buffers.upload(layer.w_gate.bytes)?,
                buffers.upload(layer.w_up.bytes)?,
            ];
            let gate_up = bind(
                &mut ops,
                &gate_up_buffers,
                &[layer.w_gate.ggml_type, layer.w_up.ggml_type],
            )?;

            let down_buffer = buffers.upload(layer.w_down.bytes)?;
            let down = bind(&mut ops, &[down_buffer], &[layer.w_down.ggml_type])?;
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

        let output_norm_buffer = buffers.upload_f32(weights.output_norm)?;
        let output_norm = ops.bind_buffers(&[output_norm_buffer])?;
        let output_buffer = buffers.upload(weights.output.bytes)?;
        let output = bind(&mut ops, &[output_buffer], &[weights.output.ggml_type])?;
        let kv_count = config
            .n_head_kv
            .checked_mul(config.n_embd_head_k)
            .ok_or(VulkanError::OutOfMemory)?;
        let delta_count = config
            .n_layer
            .checked_mul(kv_count)
            .and_then(|count| count.checked_mul(max_rows))
            .ok_or(VulkanError::OutOfMemory)?;
        let vocab = config.vocab;
        let head_dim = config.n_embd_head_k;

        Ok(Self {
            context,
            ops,
            _buffers: buffers,
            layers,
            output_norm,
            output,
            layout,
            config,
            capacity,
            max_rows,
            weight_only_projections: weights.weight_only_projections,
            #[cfg(test)]
            fail_after_row: None,
            commit_state: TokenCommitState::new(0, capacity),
            rope: vec![
                0.0;
                head_dim
                    .checked_mul(max_rows)
                    .ok_or(VulkanError::OutOfMemory)?
            ],
            logits: vec![0.0; vocab],
            k_delta: vec![0.0; delta_count],
            v_delta: vec![0.0; delta_count],
        })
    }

    pub(crate) fn reserve_dense_rows(
        &mut self,
        weights: &DenseWeights<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        if rows <= self.max_rows {
            return Ok(());
        }
        // shortcut: growing beyond the initial chunk capacity reuploads weights;
        // retain uploads separately if resizing becomes frequent.
        let mut replacement = Self::new(self.config, weights, self.capacity, rows, self.context)?;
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
        if let Err(error) = self.commit_state.begin(base_position, rows) {
            self.commit_state.abort();
            return Err(VulkanError::UnsupportedShape(error));
        }
        if let Err(error) =
            self.forward_chunk_inner(input, base_position, extras, rows, project_logits)
        {
            self.commit_state.abort();
            return Err(error);
        }
        let count = self.config.n_layer * rows * self.config.n_head_kv * self.config.n_embd_head_k;
        Ok(GpuChunkResult {
            logits: if project_logits { &self.logits } else { &[] },
            k_delta: &self.k_delta[..count],
            v_delta: &self.v_delta[..count],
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

    fn record_weights(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        outputs: &[(ArenaRegion, usize)],
        n_in: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        super::dense::record_weights(
            &self.ops,
            &self.layout,
            commands,
            bindings,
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
        extras: ChunkExtras<'_>,
        rows: usize,
        project_logits: bool,
    ) -> Result<(), VulkanError> {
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
        // Acquire the shared submission guard before touching mapped arena bytes.
        let mut commands = TokenCommands::begin(self.context)?;
        self.ops.write_f32(self.layout.x, input)?;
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
        for row in 0..rows {
            let slot = base_position + row;
            let coefficients =
                &mut self.rope[row * config.n_embd_head_k..(row + 1) * config.n_embd_head_k];
            match (config.rope_mrope_sections, extras.positions) {
                (Some(sections), Some(positions)) => {
                    // Qwen3-VL's M-RoPE: the rotation pairs are split-half, so
                    // the shader mode stays NeoX and only the angles differ.
                    let position = positions.get(row).copied().unwrap_or([slot, slot, slot, 0]);
                    super::ops::fill_rope_mrope_interleaved(
                        coefficients,
                        position,
                        sections,
                        config.freq_base,
                        config.n_embd_head_k,
                    );
                }
                _ => {
                    fill_rope_coefficients(coefficients, slot, config.freq_base, config.rope_layout)
                }
            }
        }
        self.ops
            .write_f32(self.layout.rope, &self.rope[..rows * config.n_embd_head_k])?;
        // The DeepStack planes for this chunk, laid out `[layer][row][n_embd]`
        // so one layer's plane is the contiguous block the layer loop adds.
        if let Some(deepstack) = extras.deepstack {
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
        for (layer_index, bindings) in self.layers.iter().enumerate() {
            record_dense_layer(
                &self.ops,
                &commands,
                &self.layout,
                bindings,
                config,
                layer_index,
                self.capacity,
                base_position,
                rows,
                extras.deepstack.is_some(),
            )?;
            #[cfg(test)]
            if let Some(row) = failure {
                commands.submit_and_wait()?;
                return Err(VulkanError::UnsupportedShape(format!(
                    "injected Qwen3 GPU failure after row {row}"
                )));
            }
            let completed_layers = layer_index + 1;
            // Bound the packed-weight workload in each queue submission.
            if self.weight_only_projections
                && completed_layers < self.layers.len()
                && completed_layers.is_multiple_of(8)
            {
                commands.submit_and_wait()?;
                commands = TokenCommands::begin(self.context)?;
            }
        }
        let last_offset = (rows - 1)
            .checked_mul(config.n_embd)
            .and_then(|count| count.checked_mul(4))
            .ok_or(VulkanError::OutOfMemory)?;
        let last = ArenaRegion {
            offset: self
                .layout
                .x
                .offset
                .checked_add(last_offset)
                .ok_or(VulkanError::OutOfMemory)?,
            size: self
                .layout
                .x
                .size
                .checked_sub(last_offset)
                .ok_or(VulkanError::OutOfMemory)?,
        };
        self.ops.record_rms_norm(
            &commands,
            self.output_norm,
            last,
            self.layout.normed,
            config.n_embd,
            config.eps,
        )?;
        if project_logits {
            self.record_weights(
                &commands,
                self.output,
                self.layout.normed,
                &[(self.layout.logits, config.vocab)],
                config.n_embd,
                1,
            )?;
        }
        commands.submit_and_wait()?;
        if project_logits {
            self.logits
                .copy_from_slice(self.ops.read_f32(self.layout.logits, config.vocab)?);
        }
        let delta_count = config
            .n_layer
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        self.k_delta[..delta_count]
            .copy_from_slice(self.ops.read_f32(self.layout.kv_delta_k, delta_count)?);
        self.v_delta[..delta_count]
            .copy_from_slice(self.ops.read_f32(self.layout.kv_delta_v, delta_count)?);
        if self.k_delta[..delta_count]
            .iter()
            .chain(&self.v_delta[..delta_count])
            .any(|value| !value.is_finite())
            || self
                .ops
                .read_f32(self.layout.x, input_count)?
                .iter()
                .any(|value| !value.is_finite())
            || self
                .ops
                .read_f32(self.layout.normed, config.n_embd)?
                .iter()
                .any(|value| !value.is_finite())
            || (project_logits && self.logits.iter().any(|value| !value.is_finite()))
        {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3 Vulkan chunk produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn commit_token(&mut self) {
        self.commit_state.commit();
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
        f32_kv_cpu_value_reduction: false,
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

#[derive(Clone, Copy)]
pub(crate) struct DenseWeight<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GGMLType,
    pub n_in: usize,
    pub n_out: usize,
}
impl DenseWeight<'_> {
    fn validate(&self, n_in: usize, n_out: usize) -> Result<(), VulkanError> {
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
            || (self.ggml_type == GGMLType::F16
                && crate::ops::f16_uses_neon_accumulators(n_in)
                && !n_in.is_multiple_of(32))
            || length != Some(self.bytes.len())
        {
            return Err(VulkanError::UnsupportedShape(
                "dense weight shape or storage mismatch".into(),
            ));
        }
        Ok(())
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
impl DenseWeights<'_> {
    fn validate(&self, c: &DenseShape) -> Result<(), VulkanError> {
        let invalid =
            || VulkanError::UnsupportedShape("invalid dense geometry or norm weights".into());
        if c.n_layer == 0
            || self.layers.len() != c.n_layer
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
            if l.w_gate.ggml_type != l.w_up.ggml_type {
                return Err(VulkanError::UnsupportedShape(
                    "heterogeneous gate/up formats".into(),
                ));
            }
        }
        Ok(())
    }
}
