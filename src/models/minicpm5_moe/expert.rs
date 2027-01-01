//! Shared MiniCPM5 expert projections for host and device routing.
//!
//! Both routes consume compact, rank-ordered expert IDs. Their reducers read
//! [row, slot, hidden] in the same order.

use super::{
    config::Config,
    weights::{Ffn, Model},
};
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{
    f32_region, region, ArenaRegion, ExpertActivationLayout, ExpertQ8, ExpertSelection,
    GpuMatmulMode, GpuMatmulSpec, GpuWeightFormat, OperatorBindings, Qwen3Ops, TokenCommands,
};
use crate::vulkan::{GpuBuffer, VulkanContext, VulkanError};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Clone, Copy)]
pub(super) enum GateUp {
    Group(OperatorBindings),
    Separate(OperatorBindings, OperatorBindings),
}

#[derive(Clone, Copy)]
enum Activation {
    Q8K,
    BlockQ8,
    /// Float weights, mixed activation families and specialized input modes.
    PerProjection,
}

#[derive(Clone, Copy)]
pub(super) struct ExpertLayerBindings {
    gate_up: GateUp,
    down: OperatorBindings,
    activation: Activation,
    formats: [GpuWeightFormat; 3],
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
    warm: AtomicBool,
    context: &'static VulkanContext,
    _buffers: UploadedBuffers,
    layers: Vec<Option<ExpertLayerWeights>>,
}

impl ExpertDeviceWeights {
    fn upload(model: &Model, context: &'static VulkanContext) -> Result<Self, VulkanError> {
        let mut buffers = UploadedBuffers::new(context);
        let mut layers = Vec::with_capacity(model.weights.layers.len());
        for layer in &model.weights.layers {
            let Ffn::Moe(experts) = &layer.ffn else {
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
            warm: AtomicBool::new(false),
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

pub(super) struct Layout {
    pub(super) input: ArenaRegion,
    pub(super) ids: ArenaRegion,
    pub(super) gate: ArenaRegion,
    pub(super) up: ArenaRegion,
    pub(super) routed: ArenaRegion,
    pub(super) q8: ArenaRegion,
    pub(super) scales: ArenaRegion,
    pub(super) sums: ArenaRegion,
}

impl Layout {
    fn new(cfg: &Config, rows: usize) -> Result<(Self, usize), VulkanError> {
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
            .ok_or(VulkanError::OutOfMemory)?
            .max(
                selected_rows
                    .checked_mul(width.div_ceil(32))
                    .ok_or(VulkanError::OutOfMemory)?,
            );
        let mut cursor = 0;
        let input = f32_region(&mut cursor, hidden_elements)?;
        let ids = f32_region(&mut cursor, selected_rows)?;
        let gate = f32_region(&mut cursor, expert_elements)?;
        let up = f32_region(&mut cursor, expert_elements)?;
        let routed = f32_region(&mut cursor, routed_elements)?;
        let q8 = region(&mut cursor, q8_elements)?;
        let scales = f32_region(&mut cursor, scale_blocks)?;
        let sums = f32_region(&mut cursor, scale_blocks)?;
        Ok((
            Self {
                input,
                ids,
                gate,
                up,
                routed,
                q8,
                scales,
                sums,
            },
            cursor,
        ))
    }

    fn slot_column(&self, region: ArenaRegion, width: usize, slot: usize) -> ArenaRegion {
        region.shifted(slot * width * size_of::<f32>())
    }
}

pub(super) struct ExpertExecutor {
    ops: Qwen3Ops<'static>,
    weights: Arc<ExpertDeviceWeights>,
    layout: Layout,
    layers: Vec<Option<ExpertLayerBindings>>,
    compact_ids: Vec<f32>,
    rows: usize,
    hidden: usize,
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
        let (layout, arena_size) = Layout::new(cfg, rows)?;
        if arena_size > context.max_storage_buffer_range() {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 expert arena exceeds max_storage_buffer_range".into(),
            ));
        }
        let heap = context.device_heap_bytes();
        let live = context.compute_stats().live_allocation_bytes;
        if arena_size as u64 > available_device_bytes(heap, live) {
            return Err(VulkanError::UnsupportedShape(format!(
                "MiniCPM5 expert arena needs {} bytes, device budget is {} bytes",
                arena_size,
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
            Qwen3Ops::new_device_local_with_size(context, arena_size, descriptor_capacity)?;
        ops.enable_paired_k_quants();
        ops.enable_native_activations();
        let mut layers = Vec::with_capacity(cfg.layers);
        for layer_weights in &weights.layers {
            let Some(layer_weights) = layer_weights else {
                layers.push(None);
                continue;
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
            layers.push(Some(ExpertLayerBindings::new(
                gate_up,
                down,
                [
                    layer_weights.gate.spec,
                    layer_weights.up.spec,
                    layer_weights.down.spec,
                ],
            )));
        }
        cached.get_or_insert_with(|| Arc::clone(&weights));
        Ok(Self {
            ops,
            weights,
            layout,
            layers,
            rows,
            hidden: cfg.hidden,
            selected: cfg.selected,
            compact_ids: vec![0.0; rows * cfg.selected],
        })
    }

    pub(super) fn forward(
        &mut self,
        layer: usize,
        input: &[f32],
        rows: usize,
        cfg: &Config,
        ids: &[usize],
        output: &mut [f32],
    ) -> Result<(), VulkanError> {
        if rows == 0
            || rows > self.rows
            || input.len() != rows * self.hidden
            || ids.len() != rows * cfg.experts
            || output.len() != rows * self.selected * self.hidden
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
        let compact_ids = &mut self.compact_ids[..rows * self.selected];
        for row in 0..rows {
            for slot in 0..self.selected {
                compact_ids[row * self.selected + slot] =
                    f32::from_bits(ids[row * cfg.experts + slot] as u32);
            }
        }
        self.ops.write_f32(self.layout.input, input)?;
        self.ops.write_f32(self.layout.ids, compact_ids)?;

        let mut commands = TokenCommands::begin(self.ops.context())?;
        self.layout.record(
            &self.ops,
            &mut commands,
            layer_bindings,
            cfg,
            cfg.experts,
            rows,
            !self.weights.warm.load(Ordering::Relaxed),
        )?;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        if layer + 1 == self.layers.len() {
            self.weights.warm.store(true, Ordering::Relaxed);
        }
        self.ops.read_f32_into(self.layout.routed, output)?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed(
                "MiniCPM5 expert executor produced non-finite output".into(),
            ));
        }
        Ok(())
    }
}

impl Activation {
    fn for_specs(specs: [GpuMatmulSpec; 3]) -> Self {
        if specs
            .iter()
            .any(|spec| spec.mode != GpuMatmulMode::Prepared)
        {
            return Self::PerProjection;
        }
        if specs.iter().all(|s| s.format.uses_q8k_activation()) {
            Self::Q8K
        } else if specs.iter().all(|s| s.format.uses_block_q8_activation()) {
            Self::BlockQ8
        } else {
            Self::PerProjection
        }
    }
}

impl ExpertLayerBindings {
    pub(super) fn new(gate_up: GateUp, down: OperatorBindings, specs: [GpuMatmulSpec; 3]) -> Self {
        let formats = specs.map(|spec| spec.format);
        let activation = Activation::for_specs(specs);
        Self {
            gate_up,
            down,
            activation,
            formats,
        }
    }
}

impl Layout {
    pub(super) fn record(
        &self,
        ops: &Qwen3Ops<'_>,
        commands: &mut TokenCommands<'_>,
        layer_bindings: &ExpertLayerBindings,
        cfg: &Config,
        expert_slots: usize,
        rows: usize,
        split_cold_projections: bool,
    ) -> Result<(), VulkanError> {
        let activation = layer_bindings.activation;
        let scratch = match activation {
            Activation::Q8K | Activation::BlockQ8 => Some(ExpertQ8 {
                codes: self.q8,
                scales: self.scales,
                sums: matches!(activation, Activation::BlockQ8).then_some(self.sums),
            }),
            Activation::PerProjection => None,
        };
        if let Some(input) = scratch {
            ops.record_quantize_experts(commands, self.input, input, cfg.hidden, rows)?;
        }
        let selection = ExpertSelection {
            ids: self.ids,
            count: expert_slots,
            used: cfg.selected,
            slot: 0,
        };
        // K and IQ projections do not need Q8_0 block sums. Reuse that
        // scratch until all three projections finish.
        let pairs = if matches!(activation, Activation::Q8K) {
            ops.record_expert_pairs(commands, selection, rows, self.sums, layer_bindings.formats)?
        } else {
            None
        };
        let width = cfg.expert_width;
        let stride = cfg.selected * width * size_of::<f32>();
        let gate = (self.gate, width, stride);
        let up = (self.up, width, stride);
        let mut start = ops.recorded_dispatch_count();
        let mut project = |bindings, outputs: &mut [(ArenaRegion, usize, usize)]| {
            if let Some(input) = scratch {
                return ops.record_selected_all_slots_prequantized_matmul_rows(
                    commands,
                    bindings,
                    input,
                    outputs,
                    cfg.hidden,
                    rows,
                    selection,
                    ExpertActivationLayout::Shared,
                    pairs,
                );
            }
            for slot in 0..cfg.selected {
                flush_if_needed(ops, commands, &mut start)?;
                if slot != 0 {
                    for (region, _, _) in outputs.iter_mut() {
                        *region = region.shifted(width * size_of::<f32>());
                    }
                }
                let selection = ExpertSelection { slot, ..selection };
                ops.record_selected_weight_matmul_rows(
                    commands,
                    bindings,
                    self.input,
                    self.q8,
                    self.scales,
                    self.sums,
                    self.q8,
                    self.scales,
                    outputs,
                    cfg.hidden,
                    rows,
                    cfg.hidden,
                    Some(selection),
                )?;
            }
            Ok(())
        };
        match layer_bindings.gate_up {
            GateUp::Group(bindings) => project(bindings, &mut [gate, up])?,
            GateUp::Separate(g, u) => {
                project(g, &mut [gate])?;
                project(u, &mut [up])?;
            }
        }
        // Cold prefill can fault in every selected expert page. Give down a
        // separate fence on the first pass, then batch the warm projections.
        if split_cold_projections && scratch.is_some() {
            commands.submit_and_reopen()?;
        }
        ops.record_silu_mul_rows_into(
            commands,
            self.gate,
            self.up,
            self.gate,
            cfg.expert_width,
            rows * cfg.selected,
            false,
        )?;

        if let Some(input) = scratch {
            ops.record_quantize_experts(commands, self.gate, input, width, rows * cfg.selected)?;
            let outputs = [(
                self.routed,
                cfg.hidden,
                cfg.selected * cfg.hidden * size_of::<f32>(),
            )];
            ops.record_selected_all_slots_prequantized_matmul_rows(
                commands,
                layer_bindings.down,
                input,
                &outputs,
                cfg.expert_width,
                rows,
                selection,
                ExpertActivationLayout::PerSlot,
                pairs,
            )?;
        } else {
            let activation_stride = cfg.selected * cfg.expert_width;
            let output_stride = cfg.selected * cfg.hidden * size_of::<f32>();
            for slot in 0..cfg.selected {
                let slot_selection = ExpertSelection { slot, ..selection };
                flush_if_needed(ops, commands, &mut start)?;
                // Each dispatch consumes its quantized input before the next slot
                // writes this scratch space. The original F32 gate remains strided.
                let input = self.slot_column(self.gate, cfg.expert_width, slot);
                let routed = self.slot_column(self.routed, cfg.hidden, slot);
                let outputs = [(routed, cfg.hidden, output_stride)];
                ops.record_selected_weight_matmul_rows(
                    commands,
                    layer_bindings.down,
                    input,
                    self.q8,
                    self.scales,
                    self.sums,
                    self.q8,
                    self.scales,
                    &outputs,
                    width,
                    rows,
                    activation_stride,
                    Some(slot_selection),
                )?;
            }
        }
        Ok(())
    }
}

fn flush_if_needed(
    ops: &Qwen3Ops<'_>,
    commands: &mut TokenCommands<'_>,
    start: &mut usize,
) -> Result<(), VulkanError> {
    if ops.recorded_dispatch_count() - *start >= 16 {
        commands.submit_and_reopen()?;
        *start = ops.recorded_dispatch_count();
    }
    Ok(())
}

fn available_device_bytes(heap: u64, live: u64) -> u64 {
    heap.saturating_sub(heap / 8).saturating_sub(live)
}

pub(super) fn expert_plan_fits(required: u64, heap: u64, live: u64) -> bool {
    required <= available_device_bytes(heap, live)
}

fn expert_memory_required(
    cfg: &Config,
    rows: usize,
    layers: &[super::weights::Layer<'_>],
) -> Result<u64, VulkanError> {
    let (_, arena_size) = Layout::new(cfg, rows)?;
    let mut bytes = arena_size as u64;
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
    use super::{expert_layer_descriptor_count, expert_plan_fits};
    use crate::vulkan::ops::{GpuMatmulSpec, GpuWeightFormat};

    #[test]
    fn mixed_activation_cannot_enter_the_shared_q8k_all_slot_path() {
        use super::Activation;
        use GpuWeightFormat::*;
        assert!(matches!(
            Activation::for_specs([Q4_K, Q8_0, Q6_K].map(GpuMatmulSpec::from)),
            Activation::PerProjection
        ));
        assert!(matches!(
            Activation::for_specs([IQ2_XXS, Q5_K, Q6_K].map(GpuMatmulSpec::from)),
            Activation::Q8K
        ));
        let mut specs = [Q4_0, Q5_1, Q8_0].map(GpuMatmulSpec::from);
        assert!(matches!(Activation::for_specs(specs), Activation::BlockQ8));
        specs[0].mode = super::GpuMatmulMode::Q8KInput;
        assert!(matches!(
            Activation::for_specs(specs),
            Activation::PerProjection
        ));
    }

    #[test]
    fn reserves_one_eighth_of_the_device_heap() {
        assert!(expert_plan_fits(8, 10, 1));
        assert!(!expert_plan_fits(9, 10, 1));
    }

    #[test]
    fn descriptor_capacity_counts_separate_gate_and_up_bindings() {
        let q4_k = GpuMatmulSpec::from(GpuWeightFormat::Q4_K);
        let q5_k = GpuMatmulSpec::from(GpuWeightFormat::Q5_K);
        assert_eq!(expert_layer_descriptor_count(q4_k, q4_k), 2);
        assert_eq!(expert_layer_descriptor_count(q4_k, q5_k), 3);
    }
}
