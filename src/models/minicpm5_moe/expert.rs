//! Host-routed MiniCPM5 expert projections on Vulkan.
//!
//! Routing stays on the host, including the correction bias and expert-ID
//! tie-break. The device computes every selected expert in one command batch,
//! then the host reduces the rank-ordered outputs with the same arithmetic as
//! the CPU path.

use super::{
    config::Config,
    weights::{Ffn, Model},
};
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{
    f32_region, region, ArenaRegion, ExpertActivationLayout, ExpertSelection, GpuMatmulSpec,
    GpuWeightFormat, OperatorBindings, Qwen3Ops, TokenCommands,
};
use crate::vulkan::{GpuBuffer, VulkanContext, VulkanError};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum GateUp {
    Group(OperatorBindings),
    Separate(OperatorBindings, OperatorBindings),
}

#[derive(Clone, Copy)]
enum Activation {
    Q8K,
    Float,
    /// Formats with their own Q8_0/Q8_K activation contract. Each projection
    /// quantizes its own input; this keeps the shared selected-expert executor
    /// available for Q8_0 and the other block formats.
    PerProjection,
}

struct ExpertLayerBindings {
    gate_up: GateUp,
    down: OperatorBindings,
    activation: Activation,
    gate_all_slots: bool,
    up_all_slots: bool,
    down_all_slots: bool,
}

struct ExpertMatrix {
    buffer: GpuBuffer,
    spec: GpuMatmulSpec,
}

struct ExpertLayerWeights {
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
}

/// Immutable routed-expert storage shared by host sessions for this model.
pub(super) struct ExpertDeviceWeights {
    context: &'static VulkanContext,
    _buffers: UploadedBuffers,
    layers: Vec<Option<ExpertLayerWeights>>,
}

impl ExpertDeviceWeights {
    fn upload(model: &Model, context: &'static VulkanContext) -> Result<Self, VulkanError> {
        let mut buffers = UploadedBuffers::new(context);
        let mut layers = Vec::with_capacity(model.weights.layers.len());
        for layer in &model.weights.layers {
            let Some(experts) = (match &layer.ffn {
                Ffn::Moe(experts) => Some(experts),
                Ffn::Dense(_) => None,
            }) else {
                layers.push(None);
                continue;
            };
            if experts.routed.is_empty() {
                return Err(VulkanError::UnsupportedShape(
                    "MiniCPM5 MoE layer has no routed experts".into(),
                ));
            }
            let reference = &experts.routed[0];
            let [gate_bytes, up_bytes, down_bytes] = experts.routed_storage;
            let gate_spec = selected_spec(&reference.gate)?;
            let up_spec = selected_spec(&reference.up)?;
            let down_spec = selected_spec(&reference.down)?;
            layers.push(Some(ExpertLayerWeights {
                gate: ExpertMatrix {
                    buffer: buffers.upload_parallel(gate_bytes)?,
                    spec: gate_spec,
                },
                up: ExpertMatrix {
                    buffer: buffers.upload_parallel(up_bytes)?,
                    spec: up_spec,
                },
                down: ExpertMatrix {
                    buffer: buffers.upload_parallel(down_bytes)?,
                    spec: down_spec,
                },
            }));
        }
        Ok(Self {
            context,
            _buffers: buffers,
            layers,
        })
    }
}

fn selected_spec(weight: &crate::ops::kernel::Weight<'_>) -> Result<GpuMatmulSpec, VulkanError> {
    let spec = GpuMatmulSpec::prepared(weight)?;
    if !spec.format.supports_prepared_expert_selection() {
        return Err(VulkanError::UnsupportedShape(format!(
            "MiniCPM5 {:?} routed experts have no selected device projection",
            weight.ggml_type
        )));
    }
    Ok(spec)
}

fn expert_layer_descriptor_count(gate: GpuMatmulSpec, up: GpuMatmulSpec) -> usize {
    if gate == up {
        2
    } else {
        3
    }
}

fn validate_expert_layers(model: &Model) -> Result<usize, VulkanError> {
    let cfg = &model.config;
    let mut descriptor_capacity = 0usize;
    for (layer_index, layer) in model.weights.layers.iter().enumerate() {
        let Ffn::Moe(experts) = &layer.ffn else {
            continue;
        };
        let reference = experts.routed.first().ok_or_else(|| {
            VulkanError::UnsupportedShape(format!(
                "MiniCPM5 layer {layer_index} has no routed experts"
            ))
        })?;
        let expected = [
            selected_spec(&reference.gate)?,
            selected_spec(&reference.up)?,
            selected_spec(&reference.down)?,
        ];
        if reference.gate.n_in != cfg.hidden
            || reference.gate.n_out != cfg.expert_width
            || reference.up.n_in != cfg.hidden
            || reference.up.n_out != cfg.expert_width
            || reference.down.n_in != cfg.expert_width
            || reference.down.n_out != cfg.hidden
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "MiniCPM5 layer {layer_index} routed expert dimensions do not match the model config"
            )));
        }
        for expert in &experts.routed {
            let actual = [
                selected_spec(&expert.gate)?,
                selected_spec(&expert.up)?,
                selected_spec(&expert.down)?,
            ];
            if actual != expected
                || expert.gate.n_in != reference.gate.n_in
                || expert.gate.n_out != reference.gate.n_out
                || expert.up.n_in != reference.up.n_in
                || expert.up.n_out != reference.up.n_out
                || expert.down.n_in != reference.down.n_in
                || expert.down.n_out != reference.down.n_out
            {
                return Err(VulkanError::UnsupportedShape(format!(
                    "MiniCPM5 layer {layer_index} routed experts do not share one device layout"
                )));
            }
        }
        descriptor_capacity = descriptor_capacity
            .checked_add(expert_layer_descriptor_count(expected[0], expected[1]))
            .ok_or(VulkanError::OutOfMemory)?;
    }
    Ok(descriptor_capacity)
}

struct Layout {
    input: ArenaRegion,
    ids: ArenaRegion,
    gate: ArenaRegion,
    up: ArenaRegion,
    routed: ArenaRegion,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    size: usize,
}

impl Layout {
    fn new(cfg: &Config, rows: usize) -> Result<Self, VulkanError> {
        let h = cfg.hidden;
        let width = cfg.expert_width;
        let selected_rows = rows
            .checked_mul(cfg.selected)
            .ok_or(VulkanError::OutOfMemory)?;
        let hidden_elements = rows.checked_mul(h).ok_or(VulkanError::OutOfMemory)?;
        let expert_elements = selected_rows
            .checked_mul(width)
            .ok_or(VulkanError::OutOfMemory)?;
        let routed_elements = selected_rows
            .checked_mul(h)
            .ok_or(VulkanError::OutOfMemory)?;
        let q8_elements = hidden_elements.max(expert_elements);
        let scale_blocks = rows
            .checked_mul(h.div_ceil(32))
            .into_iter()
            .chain(
                selected_rows
                    .checked_mul(width.max(h).div_ceil(32))
                    .into_iter(),
            )
            .max()
            .ok_or(VulkanError::OutOfMemory)?;

        let mut cursor = 0;
        let input = f32_region(&mut cursor, hidden_elements)?;
        let ids = region(&mut cursor, selected_rows * size_of::<u32>())?;
        let gate = f32_region(&mut cursor, expert_elements)?;
        let up = f32_region(&mut cursor, expert_elements)?;
        let routed = f32_region(&mut cursor, routed_elements)?;
        let q8 = region(&mut cursor, q8_elements)?;
        let scales = f32_region(&mut cursor, scale_blocks)?;
        let sums = f32_region(&mut cursor, scale_blocks)?;
        Ok(Self {
            input,
            ids,
            gate,
            up,
            routed,
            q8,
            scales,
            sums,
            size: cursor,
        })
    }

    fn slot_column(&self, region: ArenaRegion, width: usize, slot: usize) -> ArenaRegion {
        region.shifted(slot * width * size_of::<f32>())
    }
}

pub(super) struct ExpertExecutor {
    ops: Qwen3Ops<'static>,
    _weights: Arc<ExpertDeviceWeights>,
    layout: Layout,
    layers: Vec<Option<ExpertLayerBindings>>,
    rows: usize,
    hidden: usize,
    width: usize,
    selected: usize,
}

impl ExpertExecutor {
    pub(super) fn new(
        model: &Model,
        context: &'static VulkanContext,
        rows: usize,
    ) -> Result<Self, VulkanError> {
        let cfg = &model.config;
        if rows == 0 || cfg.dense_layers == cfg.layers {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 expert executor requires routed experts and nonzero rows".into(),
            ));
        }
        let layout = Layout::new(cfg, rows)?;
        if layout.size > context.max_storage_buffer_range() {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 expert arena exceeds max_storage_buffer_range".into(),
            ));
        }
        let heap = context.device_heap_bytes();
        let live = context.compute_stats().live_allocation_bytes;
        if layout.size as u64 > available_device_bytes(heap, live) {
            return Err(VulkanError::UnsupportedShape(format!(
                "MiniCPM5 expert arena needs {} bytes, device budget is {} bytes",
                layout.size,
                available_device_bytes(heap, live)
            )));
        }
        let descriptor_capacity = validate_expert_layers(model)?
            .checked_add(4)
            .ok_or(VulkanError::OutOfMemory)?;

        let mut cached = model.expert_weights.lock().map_err(|_| {
            VulkanError::InitFailed("MiniCPM5 expert weight cache was poisoned".into())
        })?;
        let weights = match cached.as_ref() {
            Some(weights) if std::ptr::eq(weights.context, context) => Arc::clone(weights),
            Some(_) => {
                return Err(VulkanError::UnsupportedShape(
                    "MiniCPM5 routed experts are resident on a different device".into(),
                ))
            }
            None => {
                let required = expert_memory_required(cfg, rows, &model.weights.layers)?;
                if !expert_plan_fits(required, heap, live) {
                    return Err(VulkanError::UnsupportedShape(format!(
                        "MiniCPM5 routed experts need {required} bytes, device budget is {} bytes",
                        available_device_bytes(heap, live)
                    )));
                }
                Arc::new(ExpertDeviceWeights::upload(model, context)?)
            }
        };

        let mut ops =
            Qwen3Ops::new_device_local_with_size(context, layout.size, descriptor_capacity)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for (index, layer_weights) in weights.layers.iter().enumerate() {
            let Some(layer_weights) = layer_weights else {
                layers.push(None);
                continue;
            };
            let layer = &model.weights.layers[index];
            let Ffn::Moe(experts) = &layer.ffn else {
                layers.push(None);
                continue;
            };
            let activation = if uses_q8k_format(layer_weights.gate.spec.format)
                && uses_q8k_format(layer_weights.up.spec.format)
                && uses_q8k_format(layer_weights.down.spec.format)
            {
                Activation::Q8K
            } else if uses_float_format(layer_weights.gate.spec.format)
                && uses_float_format(layer_weights.up.spec.format)
                && uses_float_format(layer_weights.down.spec.format)
            {
                Activation::Float
            } else {
                Activation::PerProjection
            };
            let gate_up = if layer_weights.gate.spec == layer_weights.up.spec {
                GateUp::Group(ops.bind_weight_buffers_mode(
                    &[layer_weights.gate.buffer, layer_weights.up.buffer],
                    &[layer_weights.gate.spec.format; 2],
                    layer_weights.gate.spec.mode,
                )?)
            } else {
                GateUp::Separate(
                    ops.bind_weight_buffers_mode(
                        &[layer_weights.gate.buffer],
                        &[layer_weights.gate.spec.format],
                        layer_weights.gate.spec.mode,
                    )?,
                    ops.bind_weight_buffers_mode(
                        &[layer_weights.up.buffer],
                        &[layer_weights.up.spec.format],
                        layer_weights.up.spec.mode,
                    )?,
                )
            };
            let down = ops.bind_weight_buffers_mode(
                &[layer_weights.down.buffer],
                &[layer_weights.down.spec.format],
                layer_weights.down.spec.mode,
            )?;
            layers.push(Some(ExpertLayerBindings {
                gate_up,
                down,
                activation,
                gate_all_slots: supports_all_slots(layer_weights.gate.spec.format),
                up_all_slots: supports_all_slots(layer_weights.up.spec.format),
                down_all_slots: supports_all_slots(layer_weights.down.spec.format),
            }));
        }
        cached.get_or_insert_with(|| Arc::clone(&weights));
        Ok(Self {
            ops,
            _weights: weights,
            layout,
            layers,
            rows,
            hidden: cfg.hidden,
            width: cfg.expert_width,
            selected: cfg.selected,
        })
    }

    pub(super) fn forward(
        &mut self,
        layer: usize,
        input: &[f32],
        rows: usize,
        experts: usize,
        ids: &[usize],
    ) -> Result<Vec<f32>, VulkanError> {
        if rows == 0
            || rows > self.rows
            || input.len() != rows * self.hidden
            || ids.len() != rows * experts
        {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 expert input or routing shape mismatch".into(),
            ));
        }
        let layer_bindings = self
            .layers
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                VulkanError::UnsupportedShape(format!(
                    "MiniCPM5 layer {layer} has no routed expert bindings"
                ))
            })?;
        let activation = layer_bindings.activation;
        let mut compact_ids = vec![f32::NAN; rows * self.selected];
        for row in 0..rows {
            for slot in 0..self.selected {
                compact_ids[row * self.selected + slot] =
                    f32::from_bits(ids[row * experts + slot] as u32);
            }
        }
        self.ops.write_f32(self.layout.input, input)?;
        self.ops.write_f32(self.layout.ids, &compact_ids)?;

        let commands = TokenCommands::begin(self.ops.context())?;
        if matches!(activation, Activation::Q8K) {
            self.ops.record_quantize_q8_k_rows(
                &commands,
                self.layout.input,
                self.layout.q8,
                self.layout.scales,
                self.hidden,
                rows,
                self.hidden,
            )?;
        }
        let selection = ExpertSelection {
            ids: self.layout.ids,
            count: experts,
            used: self.selected,
            slot: 0,
        };
        match layer_bindings.gate_up {
            GateUp::Group(bindings)
                if gate_up_can_run_all_slots(
                    activation,
                    layer_bindings.gate_all_slots,
                    layer_bindings.up_all_slots,
                ) =>
            {
                self.record_gate_up_all_slots(&commands, bindings, rows, selection, activation)?;
            }
            GateUp::Group(bindings) => {
                for slot in 0..self.selected {
                    let slot_selection = ExpertSelection { slot, ..selection };
                    let gate = self.layout.slot_column(self.layout.gate, self.width, slot);
                    let up = self.layout.slot_column(self.layout.up, self.width, slot);
                    let stride = self.selected * self.width * size_of::<f32>();
                    let outputs = [(gate, self.width, stride), (up, self.width, stride)];
                    self.record_gate_up_group(
                        &commands,
                        bindings,
                        &outputs,
                        rows,
                        slot_selection,
                        activation,
                    )?;
                }
            }
            GateUp::Separate(gate_bindings, up_bindings) => {
                self.record_gate_up_separate(
                    &commands,
                    gate_bindings,
                    up_bindings,
                    rows,
                    selection,
                    activation,
                    layer_bindings.gate_all_slots,
                    layer_bindings.up_all_slots,
                )?;
            }
        }
        self.ops.record_silu_mul_rows(
            &commands,
            self.layout.gate,
            self.layout.up,
            self.width,
            rows * self.selected,
        )?;

        if matches!(activation, Activation::Q8K) && layer_bindings.down_all_slots {
            self.ops.record_quantize_q8_k_rows(
                &commands,
                self.layout.gate,
                self.layout.q8,
                self.layout.scales,
                self.width,
                rows * self.selected,
                self.width,
            )?;
            let outputs = [(
                self.layout.routed,
                self.hidden,
                self.selected * self.hidden * size_of::<f32>(),
            )];
            self.ops
                .record_selected_all_slots_prequantized_q8k_matmul_rows(
                    &commands,
                    layer_bindings.down,
                    self.layout.q8,
                    self.layout.scales,
                    &outputs,
                    self.width,
                    rows,
                    selection,
                    ExpertActivationLayout::PerSlot,
                )?;
        } else {
            let activation_stride = self.selected * self.width;
            let scale_columns = self.width / 256;
            let q8_slot_stride = rows * self.width * size_of::<f32>();
            let scale_slot_stride = rows * scale_columns * size_of::<f32>();
            let output_stride = self.selected * self.hidden * size_of::<f32>();
            for slot in 0..self.selected {
                let slot_selection = ExpertSelection { slot, ..selection };
                let input = match activation {
                    Activation::Q8K => self.layout.q8.shifted(slot * q8_slot_stride),
                    Activation::Float | Activation::PerProjection => {
                        self.layout.slot_column(self.layout.gate, self.width, slot)
                    }
                };
                let scales = match activation {
                    Activation::Q8K => self.layout.scales.shifted(slot * scale_slot_stride),
                    Activation::Float | Activation::PerProjection => self.layout.scales,
                };
                if matches!(activation, Activation::Q8K) {
                    let gate = self.layout.slot_column(self.layout.gate, self.width, slot);
                    self.ops.record_quantize_q8_k_rows(
                        &commands,
                        gate,
                        input,
                        scales,
                        self.width,
                        rows,
                        activation_stride,
                    )?;
                }
                let routed = self
                    .layout
                    .slot_column(self.layout.routed, self.hidden, slot);
                let outputs = [(routed, self.hidden, output_stride)];
                match activation {
                    Activation::Q8K => self.ops.record_selected_prequantized_q8k_matmul_rows(
                        &commands,
                        layer_bindings.down,
                        input,
                        scales,
                        &outputs,
                        self.width,
                        rows,
                        self.width,
                        slot_selection,
                    )?,
                    Activation::Float | Activation::PerProjection => {
                        self.ops.record_selected_weight_matmul_rows(
                            &commands,
                            layer_bindings.down,
                            input,
                            self.layout.q8,
                            self.layout.scales,
                            self.layout.sums,
                            self.layout.q8,
                            self.layout.scales,
                            &outputs,
                            self.width,
                            rows,
                            activation_stride,
                            Some(slot_selection),
                        )?
                    }
                }
            }
        }
        commands.submit_and_wait()?;
        let output = self
            .ops
            .read_f32(self.layout.routed, rows * self.selected * self.hidden)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed(
                "MiniCPM5 expert executor produced non-finite output".into(),
            ));
        }
        Ok(output.to_vec())
    }

    fn record_gate_up_group(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        outputs: &[(ArenaRegion, usize, usize); 2],
        rows: usize,
        selection: ExpertSelection,
        activation: Activation,
    ) -> Result<(), VulkanError> {
        match activation {
            Activation::Q8K => self.ops.record_selected_prequantized_q8k_matmul_rows(
                commands,
                bindings,
                self.layout.q8,
                self.layout.scales,
                outputs,
                self.hidden,
                rows,
                self.hidden,
                selection,
            ),
            Activation::Float | Activation::PerProjection => {
                self.ops.record_selected_weight_matmul_rows(
                    commands,
                    bindings,
                    self.layout.input,
                    self.layout.q8,
                    self.layout.scales,
                    self.layout.sums,
                    self.layout.q8,
                    self.layout.scales,
                    outputs,
                    self.hidden,
                    rows,
                    self.hidden,
                    Some(selection),
                )
            }
        }
    }

    fn record_gate_up_all_slots(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        rows: usize,
        selection: ExpertSelection,
        activation: Activation,
    ) -> Result<(), VulkanError> {
        if !matches!(activation, Activation::Q8K) {
            return Err(VulkanError::UnsupportedShape(
                "all-slots expert gate/up requires Q8_K activation".into(),
            ));
        }
        let stride = self.selected * self.width * size_of::<f32>();
        let outputs = [
            (self.layout.gate, self.width, stride),
            (self.layout.up, self.width, stride),
        ];
        self.ops
            .record_selected_all_slots_prequantized_q8k_matmul_rows(
                commands,
                bindings,
                self.layout.q8,
                self.layout.scales,
                &outputs,
                self.hidden,
                rows,
                selection,
                ExpertActivationLayout::Shared,
            )
    }

    fn record_gate_up_separate(
        &self,
        commands: &TokenCommands<'_>,
        gate: OperatorBindings,
        up: OperatorBindings,
        rows: usize,
        selection: ExpertSelection,
        activation: Activation,
        gate_all_slots: bool,
        up_all_slots: bool,
    ) -> Result<(), VulkanError> {
        let stride = self.selected * self.width * size_of::<f32>();
        if matches!(activation, Activation::Q8K) && gate_all_slots {
            self.ops
                .record_selected_all_slots_prequantized_q8k_matmul_rows(
                    commands,
                    gate,
                    self.layout.q8,
                    self.layout.scales,
                    &[(self.layout.gate, self.width, stride)],
                    self.hidden,
                    rows,
                    selection,
                    ExpertActivationLayout::Shared,
                )?;
        } else {
            for slot in 0..self.selected {
                let slot_selection = ExpertSelection { slot, ..selection };
                let output = self.layout.slot_column(self.layout.gate, self.width, slot);
                self.record_selected_projection(
                    commands,
                    gate,
                    self.layout.input,
                    output,
                    rows,
                    self.hidden,
                    self.selected * self.width * size_of::<f32>(),
                    slot_selection,
                    activation,
                )?;
            }
        }
        if matches!(activation, Activation::Q8K) && up_all_slots {
            self.ops
                .record_selected_all_slots_prequantized_q8k_matmul_rows(
                    commands,
                    up,
                    self.layout.q8,
                    self.layout.scales,
                    &[(self.layout.up, self.width, stride)],
                    self.hidden,
                    rows,
                    selection,
                    ExpertActivationLayout::Shared,
                )?;
        } else {
            for slot in 0..self.selected {
                let slot_selection = ExpertSelection { slot, ..selection };
                let output = self.layout.slot_column(self.layout.up, self.width, slot);
                self.record_selected_projection(
                    commands,
                    up,
                    self.layout.input,
                    output,
                    rows,
                    self.hidden,
                    self.selected * self.width * size_of::<f32>(),
                    slot_selection,
                    activation,
                )?;
            }
        }
        Ok(())
    }

    fn record_selected_projection(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        input_stride: usize,
        output_stride: usize,
        selection: ExpertSelection,
        activation: Activation,
    ) -> Result<(), VulkanError> {
        let outputs = [(output, self.width, output_stride)];
        match activation {
            Activation::Q8K => self.ops.record_selected_prequantized_q8k_matmul_rows(
                commands,
                bindings,
                self.layout.q8,
                self.layout.scales,
                &outputs,
                self.hidden,
                rows,
                input_stride,
                selection,
            ),
            Activation::Float | Activation::PerProjection => {
                self.ops.record_selected_weight_matmul_rows(
                    commands,
                    bindings,
                    input,
                    self.layout.q8,
                    self.layout.scales,
                    self.layout.sums,
                    self.layout.q8,
                    self.layout.scales,
                    &outputs,
                    self.hidden,
                    rows,
                    input_stride,
                    Some(selection),
                )
            }
        }
    }
}

fn available_device_bytes(heap: u64, live: u64) -> u64 {
    heap.saturating_sub(heap / 8).saturating_sub(live)
}

fn uses_q8k_format(format: GpuWeightFormat) -> bool {
    matches!(
        format,
        GpuWeightFormat::Q2_K
            | GpuWeightFormat::Q3_K
            | GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q5_K
            | GpuWeightFormat::Q6_K
            | GpuWeightFormat::IQ1_S
            | GpuWeightFormat::IQ1_M
            | GpuWeightFormat::IQ2_XXS
            | GpuWeightFormat::IQ2_XS
            | GpuWeightFormat::IQ2_S
            | GpuWeightFormat::IQ3_XXS
            | GpuWeightFormat::IQ3_S
            | GpuWeightFormat::IQ4_NL
            | GpuWeightFormat::IQ4_XS
    )
}

fn uses_float_format(format: GpuWeightFormat) -> bool {
    matches!(
        format,
        GpuWeightFormat::F32 | GpuWeightFormat::F16 | GpuWeightFormat::BF16
    )
}

fn supports_all_slots(format: GpuWeightFormat) -> bool {
    matches!(
        format,
        GpuWeightFormat::Q4_K | GpuWeightFormat::Q5_K | GpuWeightFormat::Q6_K
    )
}

fn gate_up_can_run_all_slots(
    activation: Activation,
    gate_all_slots: bool,
    up_all_slots: bool,
) -> bool {
    matches!(activation, Activation::Q8K) && gate_all_slots && up_all_slots
}

pub(super) fn expert_plan_fits(required: u64, heap: u64, live: u64) -> bool {
    required <= available_device_bytes(heap, live)
}

fn expert_memory_required(
    cfg: &Config,
    rows: usize,
    layers: &[super::weights::Layer<'_>],
) -> Result<u64, VulkanError> {
    let layout = Layout::new(cfg, rows)?;
    let mut bytes = layout.size as u64;
    for layer in layers {
        let Ffn::Moe(experts) = &layer.ffn else {
            continue;
        };
        for storage in experts.routed_storage {
            let padded = (storage.len() as u64)
                .checked_add(19)
                .ok_or(VulkanError::OutOfMemory)?
                & !3;
            bytes = bytes.checked_add(padded).ok_or(VulkanError::OutOfMemory)?;
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::{
        expert_layer_descriptor_count, expert_plan_fits, gate_up_can_run_all_slots, Activation,
    };
    use crate::vulkan::ops::{GpuMatmulSpec, GpuWeightFormat};

    #[test]
    fn reserves_one_eighth_of_the_device_heap() {
        assert!(expert_plan_fits(8, 10, 1));
        assert!(!expert_plan_fits(9, 10, 1));
    }

    #[test]
    fn mixed_activation_cannot_enter_the_shared_q8k_all_slot_path() {
        assert!(gate_up_can_run_all_slots(Activation::Q8K, true, true));
        assert!(!gate_up_can_run_all_slots(
            Activation::PerProjection,
            true,
            true
        ));
        assert!(!gate_up_can_run_all_slots(Activation::Float, true, true));
    }

    #[test]
    fn descriptor_capacity_counts_separate_gate_and_up_bindings() {
        let q4_k = GpuMatmulSpec::from(GpuWeightFormat::Q4_K);
        let q5_k = GpuMatmulSpec::from(GpuWeightFormat::Q5_K);
        assert_eq!(expert_layer_descriptor_count(q4_k, q4_k), 2);
        assert_eq!(expert_layer_descriptor_count(q4_k, q5_k), 3);
    }
}
