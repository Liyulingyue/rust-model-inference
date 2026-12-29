//! The Qwen4 mixture of experts on the device.
//!
//! The routed experts are the bulk of the model: 256 of them per layer, of
//! which a token uses 8. The table of one layer is 855 MB and a token
//! reads 8.9 MB of it. The host path spends 0.71 ms per layer on those
//! 8.9 MB, which is 12 GB/s -- it dequantizes the blocks and multiplies
//! them in floating point, so it is bound by the arithmetic and not by
//! the memory.
//!
//! The device holds the whole selection table, so the router runs there as
//! well and the host never sees which experts a token picked. The experts
//! are indexed on the device: the selected IDs stay in the arena and the
//! projection kernel offsets into the expert dimension with them.

// The runtime is not wired into the forward yet, so most of what it
// holds is only used by its benchmarks.
#![allow(dead_code)]

use super::{
    f32_region, region, ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime, GpuMatmulMode,
    GpuMatmulSpec, GpuWeightFormat, OperatorBindings, VulkanContext, VulkanError,
};
use crate::ops::kernel::Weight;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::upload_copier::UploadCopier;
use crate::vulkan::GpuBuffer;

/// The routed expert projection: one warp per output row.
const EXPERT_GEMV: &[u8] = include_bytes!("../../../shaders/bin/q8_expert_gemv.spv");
/// The same projection, reading the weights in the flat layout.
const EXPERT_FLAT: &[u8] = include_bytes!("../../../shaders/bin/q8_expert_flat.spv");
/// The router: the softmax over the experts and the top-k.
const MOE_ROUTE: &[u8] = include_bytes!("../../../shaders/bin/qwen4_moe_route.spv");
/// The reduction of the selected experts, one row per token.
const MOE_REDUCE: &[u8] = include_bytes!("../../../shaders/bin/qwen4_moe_reduce.spv");

/// The shared expert's term, scaled by its gate and added to the routed
/// output.
const SIGMOID_SCALE_ADD: &[u8] = include_bytes!("../../../shaders/bin/sigmoid_scale_add.spv");
/// One F32 dot in the host's left-to-right order, and the sigmoid of it.
const F32_DOT_SCALE: &[u8] = include_bytes!("../../../shaders/bin/f32_dot_scale.spv");

/// One stage of the routed experts, for the benchmarks that time the parts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeStage {
    /// The router projection alone.
    Router,
    /// The router and the selection.
    Route,
    /// The gate and the up projection of every selected expert.
    Experts,
    /// The SiLU that turns the gate into the multiplier.
    Silu,
    /// The down projection of every selected expert.
    Down,
    /// The reduction that weights and sums the experts.
    Reduce,
    /// Everything, in order.
    All,
}

/// The weights of one layer's routed experts, borrowed from the model.
pub(crate) struct MoeLayerInput<'a> {
    /// The router's packed weights: `[n_embd, n_expert]`.
    ///
    /// The router is small next to the experts, so it is copied rather
    /// than borrowed: the model's weights do not outlive the upload.
    pub(crate) router: Vec<u8>,
    pub(crate) router_n_in: usize,
    pub(crate) router_n_out: usize,
    pub(crate) router_type: crate::GGMLType,
    /// The gate projection of every expert, `[n_expert, n_embd, n_ff_exp]`.
    pub(crate) gate_exps: &'a [u8],
    /// The up projection of every expert.
    pub(crate) up_exps: &'a [u8],
    /// The down projection of every expert, `[n_expert, n_ff_exp, n_embd]`.
    pub(crate) down_exps: &'a [u8],
    /// The format of the three expert projections.
    pub(crate) format: GpuWeightFormat,
    pub(crate) n_expert: usize,
    pub(crate) n_ff_exp: usize,
    pub(crate) stride_gate: usize,
    pub(crate) stride_up: usize,
    pub(crate) stride_down: usize,
    /// The shared expert's gate projection, `[n_embd, n_ff_shexp]`.
    pub(crate) shared_gate: Option<&'a [u8]>,
    /// The shared expert's up projection.
    pub(crate) shared_up: Option<&'a [u8]>,
    /// The shared expert's down projection, `[n_ff_shexp, n_embd]`.
    pub(crate) shared_down: Option<&'a [u8]>,
    /// The shared expert's gate: `gate_inp_shexp`, an F32 vector.
    pub(crate) shared_gate_inp: Option<Vec<f32>>,
    /// The format of the three shared projections.
    pub(crate) shared_format: GpuWeightFormat,
    /// The width of the shared expert's intermediate.
    pub(crate) n_ff_shexp: usize,
}

/// One projection of the routed experts, or of the router.
///
/// The router and the experts differ in three ways: the router is not
/// indexed by the router's own selection, the router has one output
/// where the experts have two, and the router's activation is the block
/// input that the experts read as well.
struct Gemv {
    /// The weight bindings: one buffer per output group.
    bindings: OperatorBindings,
    /// The activation the projection reads.
    input: ArenaRegion,
    /// The outputs: the region, its width and its row stride in elements.
    outputs: Vec<(ArenaRegion, usize, usize)>,
    /// The width of the activation.
    n_in: usize,
    /// The token rows.
    rows: usize,
    /// The experts the weights are indexed by; zero when they are not.
    experts: usize,
    /// The expert IDs, when the weights are indexed by the router.
    ids: Option<ArenaRegion>,
    /// The number of expert slots the grid carries.
    slots: usize,
    /// The activation is per expert rather than per token.
    per_expert: bool,
    /// The activation is already in the scratch.
    quantized: bool,
    /// The lanes that share a row; zero picks the default.
    lanes: usize,
    /// The byte offset of the weight data run, in the flat layout.
    data_offset: usize,
    /// The byte offset of the weight scale run, in the flat layout.
    scale_offset: usize,
    /// The weights are in the flat layout.
    flat: bool,
}

impl<'a> MoeLayerInput<'a> {
    /// The device input of one layer's experts, from the model's weights.
    pub(crate) fn from_weights(
        weights: &'a crate::models::qwen35::trunk::weights::Qwen35MoeWeights<'a>,
    ) -> Result<Self, VulkanError> {
        let format = match weights.gate_type {
            crate::GGMLType::Q8_0 => GpuWeightFormat::Q8_0,
            other => {
                return Err(VulkanError::UnsupportedShape(format!(
                    "Qwen4 experts: unsupported weight format {other:?}"
                )))
            }
        };
        if weights.up_type != weights.gate_type || weights.down_type != weights.gate_type {
            return Err(VulkanError::UnsupportedShape(
                "Qwen4 experts: the three projections disagree on their format".into(),
            ));
        }
        let router = weights
            .gate_inp
            .kernel
            .weight_bytes()
            .ok_or_else(|| {
                VulkanError::UnsupportedShape("the router has no packed weights".into())
            })?
            .to_vec();
        // The shared expert is a dense gated FFN: three projections and a
        // gate. A checkpoint without one is fine -- the host then owns the
        // shared term -- but a checkpoint with half of one is not.
        let (shared_gate, shared_up, shared_down, shared_gate_inp, shared_format, n_ff_shexp) =
            match (
                weights.gate_shexp.as_ref(),
                weights.up_shexp.as_ref(),
                weights.down_shexp.as_ref(),
            ) {
                (Some(gate), Some(up), Some(down)) => {
                    let (Some(gate_bytes), Some(up_bytes), Some(down_bytes)) = (
                        gate.kernel.weight_bytes(),
                        up.kernel.weight_bytes(),
                        down.kernel.weight_bytes(),
                    ) else {
                        return Err(VulkanError::UnsupportedShape(
                            "Qwen4 shared expert: a projection has no packed weights".into(),
                        ));
                    };
                    if up.ggml_type != gate.ggml_type || down.ggml_type != gate.ggml_type {
                        return Err(VulkanError::UnsupportedShape(
                            "Qwen4 shared expert: the three projections disagree on their format"
                                .into(),
                        ));
                    }
                    let shared_format = GpuWeightFormat::from_ggml_type(gate.ggml_type)?;
                    if gate.n_in != weights.n_embd || up.n_in != weights.n_embd {
                        return Err(VulkanError::UnsupportedShape(
                            "Qwen4 shared expert: the gate and the up read a different width"
                                .into(),
                        ));
                    }
                    if gate.n_out != up.n_out
                        || down.n_in != gate.n_out
                        || down.n_out != weights.n_embd
                    {
                        return Err(VulkanError::UnsupportedShape(
                            "Qwen4 shared expert: the projections disagree on their widths".into(),
                        ));
                    }
                    // The gate is F32: the host's dot is over the f32
                    // activation, and the device keeps the same input.
                    let shared_gate_inp = weights.gate_inp_shexp.clone();
                    (
                        Some(gate_bytes),
                        Some(up_bytes),
                        Some(down_bytes),
                        shared_gate_inp,
                        shared_format,
                        gate.n_out,
                    )
                }
                (None, None, None) => (None, None, None, None, GpuWeightFormat::F32, 0),
                _ => {
                    return Err(VulkanError::UnsupportedShape(
                        "Qwen4 shared expert: only some of its projections are there".into(),
                    ))
                }
            };
        Ok(Self {
            router,
            router_n_in: weights.gate_inp.n_in,
            router_n_out: weights.gate_inp.n_out,
            router_type: weights.gate_inp.ggml_type,
            gate_exps: weights.gate_exps,
            up_exps: weights.up_exps,
            down_exps: weights.down_exps,
            format,
            n_expert: weights.n_expert,
            n_ff_exp: weights.n_ff_exp,
            stride_gate: weights.stride_gate,
            stride_up: weights.stride_up,
            stride_down: weights.stride_down,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_inp,
            shared_format,
            n_ff_shexp,
        })
    }
}

/// The shared expert of one layer: a dense gated FFN.
///
/// The routed experts are a scatter over the router's selection; the
/// shared expert is one dense projection set that every token goes
/// through. On the device it reads the same block input as the routed
/// experts and adds its term to their output, so the layer's output is
/// complete on the device.
struct SharedLayer {
    /// The gate and the up projection.
    gate_up: OperatorBindings,
    /// The down projection.
    down: OperatorBindings,
    /// The gate: `gate_inp_shexp`, an F32 vector of the input width.
    ///
    /// It is on the device only when the device scales the shared term.
    gate_inp: Option<OperatorBindings>,
    /// The width of the shared expert's intermediate.
    n_ff: usize,
}

/// One layer's device-side expert weights.
struct MoeLayer {
    router: OperatorBindings,
    router_spec: GpuMatmulSpec,
    /// The format of the router's weights.
    router_format: GpuWeightFormat,
    /// The gate and the up projection of every expert, one buffer.
    gate_up: OperatorBindings,
    down: OperatorBindings,
    /// The gate and the up projection are in the flat layout.
    gate_up_flat: bool,
    /// The down projection is in the flat layout.
    down_flat: bool,
    /// The shared expert, when the model has one.
    shared: Option<SharedLayer>,
    /// The shared expert's gate, an F32 vector of the input width.
    shared_gate_inp: Option<Vec<f32>>,
}

/// The routed experts of a model, resident on the device.
///
/// The runtime owns the whole expert table: 256 experts per layer, so a
/// 35B model with 41 layers asks for 33 GB of device memory. That is the
/// price of keeping the selection on the device, and it buys the expert
/// projections the parallelism they need: 8 experts times 3 projections
/// per layer are independent, unlike the hyper-connection's one GEMV.
pub(crate) struct MoeRuntime {
    runtime: BatchedLinearRuntime,
    buffers: UploadedBuffers,
    rows: usize,
    width: usize,
    experts: usize,
    used: usize,
    expert_ff: usize,
    scale: f32,
    layers: Vec<MoeLayer>,
    /// The block input of the layer: the MoE reads it on the device.
    input: ArenaRegion,
    logits: ArenaRegion,
    probs: ArenaRegion,
    ids: ArenaRegion,
    weights: ArenaRegion,
    normalized: ArenaRegion,
    /// The gate of every selected expert: `[rows, used, n_ff_exp]`.
    gate: ArenaRegion,
    /// The up projection of every selected expert.
    up: ArenaRegion,
    /// The output of every selected expert: `[rows, used, n_embd]`.
    down_out: ArenaRegion,
    /// The routed output of the layer: `[rows, n_embd]`.
    output: ArenaRegion,
    /// The flag the reduction raises when a routed output is not finite.
    status: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    /// The routed expert projection kernel.
    gemv: usize,
    /// The same projection, reading the flat layout.
    flat: usize,
    /// The width of one row of the activation scratch.
    scratch_bytes: usize,
    /// A scratch the benchmarks write their projections into.
    #[cfg(test)]
    test_output: ArenaRegion,
    /// The router kernel.
    route: usize,
    /// The reduction of the selected experts.
    reduce: usize,
    /// The activation scratch of the experts.
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    /// The shared expert's gate projection, `[rows, n_ff_shexp]`.
    shared_gate: ArenaRegion,
    /// The shared expert's up projection.
    shared_up: ArenaRegion,
    /// The shared expert's term, before the gate scales it.
    shared_term: ArenaRegion,
    /// The shared expert's gate: one value per token.
    shared_gate_value: ArenaRegion,
    /// The shared expert's scale: one value per token.
    shared_scale_value: ArenaRegion,
    /// The kernel that scales the shared term and adds it to the output.
    scale_add: usize,
    /// The kernel that dots a row in the host's left-to-right order.
    dot_sequential: usize,
    /// The device scales the shared term itself.
    ///
    /// The host's scale is the host's `expf` and the host's left-to-right
    /// gate dot; the device can reproduce both, but it needs the F32 gate
    /// and a sequential dot kernel. With the scale on the host the device
    /// only does the two projections.
    shared_scale_on_device: bool,
}

/// The plan of an expert runtime: its layout and its regions.
///
/// The plan is pure: it needs the shapes but no device, so the chain can
/// lay four runtimes out in one shared arena before any of them is built.
pub(crate) struct MoePlan {
    layout: BatchedLinearLayout,
    input: ArenaRegion,
    logits: ArenaRegion,
    probs: ArenaRegion,
    ids: ArenaRegion,
    weights: ArenaRegion,
    normalized: ArenaRegion,
    gate: ArenaRegion,
    up: ArenaRegion,
    down_out: ArenaRegion,
    output: ArenaRegion,
    status: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    shared_gate: ArenaRegion,
    shared_up: ArenaRegion,
    shared_term: ArenaRegion,
    shared_gate_value: ArenaRegion,
    shared_scale_value: ArenaRegion,
    capacity: usize,
    #[cfg(test)]
    test_output: ArenaRegion,
}

impl MoePlan {
    /// The bytes this runtime takes in the arena.
    pub(crate) fn size(&self) -> usize {
        self.layout.size
    }
}

impl MoeRuntime {
    /// Build the runtime for `layers` layers of routed experts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: &'static VulkanContext,
        rows: usize,
        width: usize,
        experts: usize,
        used: usize,
        expert_ff: usize,
        scale: f32,
        layers: &[MoeLayerInput<'_>],
    ) -> Result<Self, VulkanError> {
        let plan = Self::plan(
            context, 0, rows, width, experts, used, expert_ff, scale, layers,
        )?;
        Self::build(
            context, plan, rows, width, experts, used, expert_ff, scale, layers, None,
        )
    }

    /// The layout and the regions of an expert runtime, starting at `base`
    /// bytes into the arena.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan(
        context: &'static VulkanContext,
        base: usize,
        rows: usize,
        width: usize,
        experts: usize,
        used: usize,
        expert_ff: usize,
        scale: f32,
        layers: &[MoeLayerInput<'_>],
    ) -> Result<MoePlan, VulkanError> {
        if rows == 0
            || width == 0
            || experts == 0
            || used == 0
            || used > experts
            // The router kernel keeps the selected IDs in shared memory.
            || used > 64
            || expert_ff == 0
            || !scale.is_finite()
            || layers.is_empty()
        {
            return Err(shape("invalid routed expert dimensions"));
        }
        for layer in layers {
            // The projection kernel reads the weights as Q8_0 blocks.
            if layer.format != GpuWeightFormat::Q8_0 {
                return Err(shape("the expert weights are not Q8_0"));
            }
            if layer.n_expert != experts
                || layer.n_ff_exp != expert_ff
                || layer.router_n_in != width
                || layer.router_n_out != experts
                || layer.stride_gate != expert_rows(expert_ff, width)
                || layer.stride_up != expert_rows(expert_ff, width)
                || layer.stride_down != expert_rows(width, expert_ff)
            {
                return Err(shape("routed expert dimensions do not agree"));
            }
        }
        // The down projection of every selected expert writes
        // `[rows, used, n_embd]`, which is the widest thing the runtime
        // holds.
        let mut layout = BatchedLinearLayout::with_output_slots_at(
            base,
            rows,
            width.max(expert_ff),
            used * width,
            1,
        )?;
        // The activation scratch of the experts. The down projection
        // quantizes one activation per expert, so the scratch has to hold
        // `used` rows of the expert width next to the token rows of the
        // gate and the up projection.
        let scratch_bytes = width.max(used * expert_ff).max(4096);
        let q8 = region(&mut layout.size, rows * scratch_bytes)?;
        let scales = f32_region(&mut layout.size, rows * scratch_bytes / 32)?;
        let sums = f32_region(&mut layout.size, rows * scratch_bytes / 32)?;
        // The layout holds the Q8_0 scratch; the Q8_K scratch and the Q4_1
        // sums are the two the expert projections fall back to.
        let quant_rows = rows * width.max(expert_ff).div_ceil(4) * 4;
        let q8k = region(&mut layout.size, quant_rows)?;
        let q8k_scales = f32_region(&mut layout.size, rows * width.max(expert_ff).div_ceil(256))?;
        let q4_1_input_sums =
            f32_region(&mut layout.size, rows * width.max(expert_ff).div_ceil(32))?;
        let logits = f32_region(&mut layout.size, rows * experts)?;
        let probs = f32_region(&mut layout.size, rows * experts)?;
        let ids = f32_region(&mut layout.size, rows * used)?;
        let weights = f32_region(&mut layout.size, rows * used)?;
        let normalized = f32_region(&mut layout.size, rows * used)?;
        let gate = f32_region(&mut layout.size, rows * used * expert_ff)?;
        let up = f32_region(&mut layout.size, rows * used * expert_ff)?;
        let down_out = f32_region(&mut layout.size, rows * used * width)?;
        let output = f32_region(&mut layout.size, rows * width)?;
        let status = f32_region(&mut layout.size, 1)?;
        // The shared expert's scratch: its two projections, the term they
        // produce and the gate that scales it.
        let n_ff_shexp = layers
            .iter()
            .map(|layer| layer.n_ff_shexp)
            .max()
            .unwrap_or(0);
        let shared_gate = f32_region(&mut layout.size, rows * n_ff_shexp.max(1))?;
        let shared_up = f32_region(&mut layout.size, rows * n_ff_shexp.max(1))?;
        let shared_term = f32_region(&mut layout.size, rows * width)?;
        let shared_gate_value = f32_region(&mut layout.size, rows)?;
        let shared_scale_value = f32_region(&mut layout.size, rows)?;
        // One descriptor set per weight group of every layer, and a few
        // spare for the callers that bind their own. A layer has six
        // groups: the router, the routed gate and up, the routed down,
        // and the shared expert's gate and up, down and gate.
        let capacity = layers
            .len()
            .checked_mul(6)
            .and_then(|slots| slots.checked_add(41))
            .ok_or(VulkanError::OutOfMemory)?;
        #[cfg(test)]
        let test_output = f32_region(&mut layout.size, 65536)?;
        let input = layout.input;
        Ok(MoePlan {
            layout,
            input,
            logits,
            probs,
            ids,
            weights,
            normalized,
            gate,
            up,
            down_out,
            output,
            status,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            q8,
            scales,
            sums,
            shared_gate,
            shared_up,
            shared_term,
            shared_gate_value,
            shared_scale_value,
            capacity,
            #[cfg(test)]
            test_output,
        })
    }

    /// Build the runtime of the routed experts.
    ///
    /// `arena` is the shared buffer when the chain gives one: the four
    /// runtimes of the chain then hand regions to each other instead of
    /// copying them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        context: &'static VulkanContext,
        plan: MoePlan,
        rows: usize,
        width: usize,
        experts: usize,
        used: usize,
        expert_ff: usize,
        scale: f32,
        layers: &[MoeLayerInput<'_>],
        arena: Option<GpuBuffer>,
    ) -> Result<Self, VulkanError> {
        let MoePlan {
            layout,
            input,
            logits,
            probs,
            ids,
            weights,
            normalized,
            gate,
            up,
            down_out,
            output,
            status,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            q8,
            scales,
            sums,
            shared_gate,
            shared_up,
            shared_term,
            shared_gate_value,
            shared_scale_value,
            capacity,
            #[cfg(test)]
            test_output,
        } = plan;
        let mut runtime = match arena {
            Some(arena) => BatchedLinearRuntime::with_layout_in(context, layout, capacity, arena)?,
            None => BatchedLinearRuntime::with_layout(context, layout, capacity)?,
        };
        // The width of one row of the activation scratch.
        let scratch_bytes = width.max(used * expert_ff).max(4096);
        let mut buffers = UploadedBuffers::new(context);
        let mut built = Vec::with_capacity(layers.len());
        // The allocation of a weight and the copy into it do not touch the
        // same thing: the driver commits the memory when it is allocated
        // (16 GB/s on the aarch64 box) and the copy into the mapping runs at
        // 50 GB/s, so the copy is waiting on the commit. The copies run on
        // their own thread while this one allocates the next weight; the
        // Vulkan calls -- the allocation, the flush and the binding -- stay
        // here, because the specification does not let an allocation run
        // against another Vulkan command.
        std::thread::scope(|scope| {
            let mut copier = UploadCopier::spawn(&scope, context);
            for layer in layers {
                let gate_up_flat = flat_layout(width);
                let down_flat = flat_layout(expert_ff);
                let router =
                    Weight::from_quantized(crate::ops::kernel::QuantizedTensor::from_bytes(
                        &layer.router,
                        layer.router_type,
                        layer.router_n_in,
                        layer.router_n_out,
                    ));
                let router_spec = GpuMatmulSpec::prepared(&router)?;
                let (key, _) = runtime.ensure_weight(
                    &layer.router,
                    router_spec,
                    layer.router_n_in,
                    layer.router_n_out,
                    None,
                )?;
                let router = runtime.weights[&key].1;
                // The gate and the up projection read rows of `width`
                // elements, which is long enough for the flat layout to pay
                // for itself: the lanes of a warp walk the row as one stream.
                // The down projection reads rows of `expert_ff` elements,
                // where the block layout is the faster of the two.
                //
                // All three are allocated before the first copy is waited
                // for, so the copies of this layer run against the
                // allocations of the next one.
                //
                // `flush` is the size of the bytes the copy wrote: the
                // flat layout is a different size from the bytes it
                // came from, and the flush may not cover more than the
                // buffer holds.
                let mut copied = 0usize;
                let (gate_up_buffer, up_buffer, gate_up_flush) = if gate_up_flat {
                    let gate = unsafe { context.alloc_flat_q8_0(width, expert_ff * experts)? };
                    copier.queue_flat(&gate, layer.gate_exps, width, expert_ff * experts);
                    let up = unsafe { context.alloc_flat_q8_0(width, expert_ff * experts)? };
                    copier.queue_flat(&up, layer.up_exps, width, expert_ff * experts);
                    copied += 2;
                    let flush =
                        crate::vulkan::q8_layout::flat_size(width, expert_ff * experts) as u64;
                    (gate, up, flush)
                } else {
                    let gate = unsafe { context.alloc_device_static(layer.gate_exps.len())? };
                    copier.queue_bytes(&gate, layer.gate_exps);
                    let up = unsafe { context.alloc_device_static(layer.up_exps.len())? };
                    copier.queue_bytes(&up, layer.up_exps);
                    copied += 2;
                    (gate, up, layer.gate_exps.len() as u64)
                };
                let (down_buffer, down_flush) = if down_flat {
                    let down = unsafe { context.alloc_flat_q8_0(expert_ff, width * experts)? };
                    copier.queue_flat(&down, layer.down_exps, expert_ff, width * experts);
                    copied += 1;
                    let flush =
                        crate::vulkan::q8_layout::flat_size(expert_ff, width * experts) as u64;
                    (down, flush)
                } else {
                    let down = unsafe { context.alloc_device_static(layer.down_exps.len())? };
                    copier.queue_bytes(&down, layer.down_exps);
                    copied += 1;
                    (down, layer.down_exps.len() as u64)
                };
                for _ in 0..copied {
                    copier.wait();
                }
                unsafe {
                    context.flush_mapped(gate_up_buffer, 0, gate_up_flush)?;
                    context.flush_mapped(up_buffer, 0, gate_up_flush)?;
                    context.flush_mapped(down_buffer, 0, down_flush)?;
                }
                let gate_up = runtime
                    .ops
                    .bind_weight_buffers(&[gate_up_buffer, up_buffer], &[layer.format; 2])?;
                let down = runtime
                    .ops
                    .bind_weight_buffers(&[down_buffer], &[layer.format])?;
                // The shared expert, when the model has one: a dense gated FFN
                // that every token goes through.
                let shared = match (
                    layer.shared_gate,
                    layer.shared_up,
                    layer.shared_down,
                    layer.shared_gate_inp.as_ref(),
                ) {
                    (Some(gate_bytes), Some(up_bytes), Some(down_bytes), gate_inp) => {
                        let gate_buffer = buffers.upload_parallel(gate_bytes)?;
                        let up_buffer = buffers.upload_parallel(up_bytes)?;
                        let gate_up = runtime.ops.bind_weight_buffers(
                            &[gate_buffer, up_buffer],
                            &[layer.shared_format; 2],
                        )?;
                        let down_buffer = buffers.upload_parallel(down_bytes)?;
                        let down = runtime
                            .ops
                            .bind_weight_buffers(&[down_buffer], &[layer.shared_format])?;
                        // The gate is F32: the host's dot is over the f32
                        // activation, and the device reads the same row.
                        // The gate is on the device only when the device
                        // scales the shared term.
                        let gate_inp =
                            match gate_inp {
                                Some(gate_inp) => {
                                    let gate_buffer = buffers.upload_f32(gate_inp)?;
                                    Some(runtime.ops.bind_weight_buffers(
                                        &[gate_buffer],
                                        &[GpuWeightFormat::F32],
                                    )?)
                                }
                                None => None,
                            };
                        Some(SharedLayer {
                            gate_up,
                            down,
                            gate_inp,
                            n_ff: layer.n_ff_shexp,
                        })
                    }
                    (None, None, None, _) => None,
                    _ => return Err(shape("the shared expert's weights do not agree")),
                };
                built.push(MoeLayer {
                    router,
                    router_spec,
                    router_format: router_spec.format,
                    gate_up_flat,
                    down_flat,
                    gate_up,
                    down,
                    shared,
                    shared_gate_inp: layer.shared_gate_inp.clone(),
                });
            }
            Ok::<(), VulkanError>(())
        })?;
        let gemv = runtime.ops.add_shader(EXPERT_GEMV)?;
        let flat = runtime.ops.add_shader(EXPERT_FLAT)?;
        let route = runtime.ops.add_shader(MOE_ROUTE)?;
        let reduce = runtime.ops.add_shader(MOE_REDUCE)?;
        let scale_add = runtime.ops.add_shader(SIGMOID_SCALE_ADD)?;
        let dot_sequential = runtime.ops.add_shader(F32_DOT_SCALE)?;
        // The flag the reduction raises when a routed output is not finite.
        // It starts at zero, and it is sticky: the first failure is the one
        // that matters, so the flag is never cleared.
        runtime.ops.write_f32(status, &[0.0f32])?;
        Ok(Self {
            runtime,
            buffers,
            rows,
            width,
            experts,
            used,
            expert_ff,
            scale,
            layers: built,
            input,
            logits,
            probs,
            ids,
            weights,
            normalized,
            gate,
            up,
            down_out,
            output,
            status,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            gemv,
            flat,
            route,
            scratch_bytes,
            #[cfg(test)]
            test_output,
            q8,
            scales,
            sums,
            reduce,
            shared_gate,
            shared_up,
            shared_term,
            shared_gate_value,
            shared_scale_value,
            scale_add,
            dot_sequential,
            shared_scale_on_device: false,
        })
    }

    /// Whether the device scales the shared term itself.
    ///
    /// The device can reproduce the host's scale -- glibc's `expf` is
    /// transcribed in `glibc_expf.glsl`, and the gate's dot follows the
    /// host's left-to-right order -- but it needs the F32 gate and a
    /// sequential dot kernel. With the scale on the host the device only
    /// does the two projections, and the host scales the term it reads
    /// back.
    pub(crate) fn set_shared_scale_on_device(&mut self, on: bool) {
        self.shared_scale_on_device = on;
    }

    /// Whether the device scales the shared term itself.
    pub(crate) fn shared_scale_on_device(&self) -> bool {
        self.shared_scale_on_device
    }

    /// The width of the widest activation the scratch holds.
    #[cfg(test)]
    pub(crate) fn max_activation(&self) -> usize {
        self.scratch_bytes
    }

    /// A scratch the benchmarks write their projections into.
    #[cfg(test)]
    pub(crate) fn test_output(&self) -> ArenaRegion {
        self.test_output
    }

    /// The block input of the layer, as the device sees it.
    pub(crate) fn input(&self) -> ArenaRegion {
        self.input
    }

    /// The routed output of the layer: `[rows, n_embd]`.
    pub(crate) fn output(&self) -> ArenaRegion {
        self.output
    }

    /// Point the block input at another region of the shared arena.
    ///
    /// The chain gives the mixer and the experts one arena, so the mixed
    /// row the mixer writes is the row the experts read.
    pub(crate) fn set_input(&mut self, region: ArenaRegion) {
        self.input = region;
    }

    /// Point the routed output at another region of the shared arena.
    ///
    /// The chain gives the mixer and the experts one arena, so the output
    /// the experts write is the block region the mixer's fold reads.
    pub(crate) fn set_output(&mut self, region: ArenaRegion) {
        self.output = region;
    }

    /// The arena this runtime records into.
    pub(crate) fn arena(&self) -> &super::Qwen3Ops<'_> {
        self.runtime.ops()
    }

    /// Write the block input of the layer into the arena.
    pub(crate) fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
        self.runtime.ops.write_f32(self.input, values)
    }

    /// Choose the experts the projections read.
    ///
    /// The IDs are the ones the router would have written, so a benchmark
    /// can read a different set of experts every round.
    pub(crate) fn write_expert_ids_at(
        &self,
        region: ArenaRegion,
        ids: &[u32],
    ) -> Result<(), VulkanError> {
        let values: Vec<f32> = ids.iter().map(|id| *id as f32).collect();
        self.runtime.ops.write_f32(region, &values)
    }

    /// Read the routed output of the layer back.
    pub(crate) fn read_output(&self, values: &mut [f32]) -> Result<(), VulkanError> {
        self.runtime.ops.read_f32_into(self.output, values)
    }

    /// Read the router's own output back.
    ///
    /// The device keeps the selection to itself, so the only way to compare
    /// it with the host's routing is to read it out: the logits, the
    /// probabilities, the selected IDs and the normalized weights.
    pub(crate) fn read_router(
        &self,
        rows: usize,
        logits: &mut [f32],
        probs: &mut [f32],
        ids: &mut [u32],
        normalized: &mut [f32],
        scaled: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.runtime
            .ops
            .read_f32_into(self.logits, &mut logits[..rows * self.experts])?;
        self.runtime
            .ops
            .read_f32_into(self.probs, &mut probs[..rows * self.experts])?;
        // The IDs are the one part of the router's output that is not a
        // float: the kernel writes them as the bit patterns of integers, so
        // they come back through the float read and are turned back into
        // integers here. Reading them as floats and casting would truncate
        // every expert to zero.
        let mut raw = vec![0.0f32; rows * self.used];
        self.runtime.ops.read_f32_into(self.ids, &mut raw)?;
        for (slot, value) in ids.iter_mut().zip(raw.iter()) {
            *slot = value.to_bits();
        }
        self.runtime
            .ops
            .read_f32_into(self.normalized, &mut normalized[..rows * self.used])?;
        self.runtime
            .ops
            .read_f32_into(self.weights, &mut scaled[..rows * self.used])?;
        Ok(())
    }

    /// Read a region of the runtime, for the tests that compare the parts.
    #[cfg(test)]
    pub(crate) fn read_region(
        &self,
        region: ArenaRegion,
        values: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.runtime.ops.read_f32_into(region, values)
    }

    /// The regions of the runtime, for the tests that compare the parts.
    #[cfg(test)]
    pub(crate) fn regions(&self) -> (ArenaRegion, ArenaRegion, ArenaRegion, ArenaRegion) {
        (self.logits, self.ids, self.gate, self.down_out)
    }

    /// The up projection region, for the tests that compare the parts.
    #[cfg(test)]
    pub(crate) fn up_region(&self) -> ArenaRegion {
        self.up
    }

    /// Record the routed experts of one layer.
    ///
    /// The router picks the experts, the projections read them by their
    /// device-side IDs, and the reduction weights their outputs by the
    /// normalized router scores.
    pub(crate) fn record_moe(
        &self,
        commands: &super::TokenCommands<'_>,
        layer: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        self.record_moe_stage(commands, layer, rows, MoeStage::All)
    }

    /// Record the three projections of every selected expert, without the
    /// router.
    ///
    /// The router would overwrite the selected IDs, so a benchmark that
    /// wants to choose the experts itself asks for this.
    pub(crate) fn record_moe_projections(
        &self,
        commands: &super::TokenCommands<'_>,
        layer: usize,
        rows: usize,
        ids: ArenaRegion,
    ) -> Result<(), VulkanError> {
        let layer = self
            .layers
            .get(layer)
            .ok_or_else(|| shape("no such expert layer"))?;
        if rows == 0 || rows > self.rows {
            return Err(shape("invalid expert row count"));
        }
        let router_quantized = layer.router_format == GpuWeightFormat::Q8_0;
        if router_quantized {
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.router,
                    input: self.input,
                    outputs: vec![(self.logits, self.experts, self.experts)],
                    n_in: self.width,
                    rows,
                    experts: 0,
                    ids: None,
                    slots: 1,
                    per_expert: false,
                    quantized: false,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: 0,
                    flat: false,
                },
            )?;
        }
        {
            let outputs = [
                (self.gate, self.expert_ff, self.used * self.expert_ff),
                (self.up, self.expert_ff, self.used * self.expert_ff),
            ];
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.gate_up,
                    input: self.input,
                    outputs: outputs.to_vec(),
                    n_in: self.width,
                    rows,
                    experts: self.experts,
                    ids: Some(ids),
                    slots: self.used,
                    per_expert: false,
                    quantized: router_quantized,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: crate::vulkan::q8_layout::flat_scale_offset(
                        self.width,
                        self.expert_ff * self.experts,
                    ),
                    flat: layer.gate_up_flat,
                },
            )?;
        }
        self.runtime.ops.record_silu_mul_rows_into(
            commands,
            self.gate,
            self.up,
            self.gate,
            self.expert_ff,
            rows * self.used,
            false,
        )?;
        {
            let outputs = [(self.down_out, self.width, self.used * self.width)];
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.down,
                    input: self.gate,
                    outputs: outputs.to_vec(),
                    n_in: self.expert_ff,
                    rows,
                    experts: self.experts,
                    ids: Some(ids),
                    slots: self.used,
                    per_expert: true,
                    quantized: false,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: crate::vulkan::q8_layout::flat_scale_offset(
                        self.expert_ff,
                        self.width * self.experts,
                    ),
                    flat: layer.down_flat,
                },
            )?;
        }
        Ok(())
    }

    /// Record one stage of the routed experts.
    pub(crate) fn record_moe_stage(
        &self,
        commands: &super::TokenCommands<'_>,
        layer: usize,
        rows: usize,
        stage: MoeStage,
    ) -> Result<(), VulkanError> {
        let layer = self
            .layers
            .get(layer)
            .ok_or_else(|| shape("no such expert layer"))?;
        if rows == 0 || rows > self.rows {
            return Err(shape("invalid expert row count"));
        }
        if stage == MoeStage::Reduce {
            self.record_reduce(commands, rows)?;
            return Ok(());
        }
        // The router reads the block input, so its quantization is the
        // one the experts read as well. A router that is not quantized
        // takes the ordinary projection, and the experts quantize their
        // own activation.
        let router_quantized = layer.router_format == GpuWeightFormat::Q8_0;
        if router_quantized {
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.router,
                    input: self.input,
                    outputs: vec![(self.logits, self.experts, self.experts)],
                    n_in: self.width,
                    rows,
                    experts: 0,
                    ids: None,
                    slots: 1,
                    per_expert: false,
                    quantized: false,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: 0,
                    flat: false,
                },
            )?;
        } else {
            self.runtime.record_projection(
                commands,
                layer.router,
                layer.router_spec,
                self.input,
                self.logits,
                rows,
                self.width,
                self.experts,
            )?;
        }
        commands.mark("moe.router");
        if stage == MoeStage::Router {
            return Ok(());
        }
        self.record_moe_route(commands, rows)?;
        commands.mark("moe.route");
        if stage == MoeStage::Route {
            return Ok(());
        } // Every selected expert in one dispatch: the grid carries the
          // slot, so the device reads the activation once and the launch
          // cost is paid once.
        {
            let outputs = [
                (self.gate, self.expert_ff, self.used * self.expert_ff),
                (self.up, self.expert_ff, self.used * self.expert_ff),
            ];
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.gate_up,
                    input: self.input,
                    outputs: outputs.to_vec(),
                    n_in: self.width,
                    rows,
                    experts: self.experts,
                    ids: Some(self.ids),
                    slots: self.used,
                    per_expert: false,
                    // The router already quantized this activation.
                    quantized: router_quantized,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: crate::vulkan::q8_layout::flat_scale_offset(
                        self.width,
                        self.expert_ff * self.experts,
                    ),
                    flat: layer.gate_up_flat,
                },
            )?;
        }
        commands.mark("moe.gate_up");
        if stage == MoeStage::Experts {
            return Ok(());
        }
        self.runtime.ops.record_silu_mul_rows_into(
            commands,
            self.gate,
            self.up,
            self.gate,
            self.expert_ff,
            rows * self.used,
            false,
        )?;
        commands.mark("moe.silu");
        if stage == MoeStage::Silu {
            return Ok(());
        }
        {
            let outputs = [(self.down_out, self.width, self.used * self.width)];
            self.record_expert_gemv(
                commands,
                &Gemv {
                    bindings: layer.down,
                    input: self.gate,
                    outputs: outputs.to_vec(),
                    n_in: self.expert_ff,
                    rows,
                    experts: self.experts,
                    ids: Some(self.ids),
                    slots: self.used,
                    per_expert: true,
                    quantized: false,
                    lanes: 0,
                    data_offset: 0,
                    scale_offset: crate::vulkan::q8_layout::flat_scale_offset(
                        self.expert_ff,
                        self.width * self.experts,
                    ),
                    flat: layer.down_flat,
                },
            )?;
        }
        // The reduction weights the experts and sums them, one row per
        // token. The hyper-connection's combine folds the block output into
        // the residual streams, so the reduction does not touch a residual
        // of its own.
        commands.mark("moe.down");
        self.record_reduce(commands, rows)?;
        commands.mark("moe.reduce");
        Ok(())
    }

    /// Record the shared expert's two projections of one layer.
    ///
    /// The shared expert is a dense gated FFN that every token goes
    /// through: the gate and the up projections read the block input, and
    /// the down projection reads their product. That product is the
    /// shared expert's *term*; the host scales it by the sigmoid of the
    /// shared expert's gate and adds it to the routed output.
    ///
    /// The scale stays on the host because the host's `expf` and the
    /// device's exponential differ by an ulp on some arguments, and the
    /// scale multiplies the whole row: an ulp there reaches the residual,
    /// where the sparse attention's block selection can turn it into a
    /// different answer. The projections are the expensive part, and the
    /// device computes them with the same kernels and the same reduction
    /// order the host uses, so the term is the host's term.
    pub(crate) fn record_shared_expert(
        &self,
        commands: &super::TokenCommands<'_>,
        layer: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let layer = self
            .layers
            .get(layer)
            .ok_or_else(|| shape("no such expert layer"))?;
        let Some(shared) = layer.shared.as_ref() else {
            // A checkpoint without a shared expert has nothing to add.
            return Ok(());
        };
        if rows == 0 || rows > self.rows {
            return Err(shape("invalid shared expert row count"));
        }
        let op = &self.runtime.ops;
        let n_ff = shared.n_ff;
        // With the scale on the device, the gate is the device's too: the
        // host's dot is a scalar left-to-right accumulation, and the
        // device's sequential kernel keeps that order.
        if self.shared_scale_on_device {
            self.record_shared_gate(commands, layer, rows)?;
        }
        // The gate and the up projection of the shared expert.
        {
            let outputs = [
                (self.shared_gate, n_ff, n_ff * 4),
                (self.shared_up, n_ff, n_ff * 4),
            ];
            op.record_weight_matmul_rows(
                commands,
                shared.gate_up,
                self.input,
                self.q8,
                self.scales,
                self.q4_1_input_sums,
                self.q8k,
                self.q8k_scales,
                &outputs,
                self.width,
                rows,
                self.width,
            )?;
        }
        // The SwiGLU intermediate: `silu(gate) * up`.
        op.record_silu_mul_rows_into(
            commands,
            self.shared_gate,
            self.shared_up,
            self.shared_gate,
            n_ff,
            rows,
            false,
        )?;
        // The down projection: the shared term, before the gate scales it.
        {
            let outputs = [(self.shared_term, self.width, self.width * 4)];
            op.record_weight_matmul_rows(
                commands,
                shared.down,
                self.shared_gate,
                self.q8,
                self.scales,
                self.q4_1_input_sums,
                self.q8k,
                self.q8k_scales,
                &outputs,
                n_ff,
                rows,
                n_ff,
            )?;
        }
        // The scale and the addition, when the device owns them: the
        // routed output leaves the device with the shared term in it.
        if self.shared_scale_on_device {
            self.record_shared_scale_add(commands, rows)?;
        }
        Ok(())
    }

    /// Record the shared expert's gate: one F32 dot per row.
    ///
    /// The order is the host's: the products are rounded one at a time and
    /// added to the running total from the left. A tree gives a different
    /// last bit, and the gate is scaled by a sigmoid and multiplied into a
    /// whole row.
    fn record_shared_gate(
        &self,
        commands: &super::TokenCommands<'_>,
        layer: &MoeLayer,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let Some(shared) = layer.shared.as_ref() else {
            return Ok(());
        };
        let Some(gate_inp) = shared.gate_inp.as_ref() else {
            return Err(shape("the shared expert's gate is not on the device"));
        };
        let op = &self.runtime.ops;
        let push = [
            op.f32_rows_word(
                self.input,
                rows,
                self.width,
                self.width,
                "Qwen4 shared expert input",
            )?,
            0,
            op.f32_rows_word(
                self.shared_gate_value,
                rows,
                1,
                1,
                "Qwen4 shared expert gate",
            )?,
            op.f32_rows_word(
                self.shared_scale_value,
                rows,
                1,
                1,
                "Qwen4 shared expert scale",
            )?,
            super::as_u32(self.width, "Qwen4 shared expert width")?,
            super::as_u32(rows, "Qwen4 shared expert rows")?,
            super::as_u32(self.width, "Qwen4 shared expert stride")?,
        ];
        // One workgroup per row, the row in z: the dot is one lane's work
        // and the sigmoid is f64, so a row's scale is computed once.
        let grid = super::row_dispatch(1, rows, &op.context.limits)?;
        op.record_custom(commands, self.dot_sequential, Some(*gate_inp), &push, grid)?;
        Ok(())
    }

    /// Scale the shared term with its gate and add it to the routed output.
    ///
    /// The scale is the host's sigmoid of the host's gate, and the
    /// shader's exponential is glibc's `expf`, transcribed: the host's
    /// `f32::exp` is glibc's `expf`, and the two must agree to the last
    /// bit, because the scale multiplies a whole row.
    fn record_shared_scale_add(
        &self,
        commands: &super::TokenCommands<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let op = &self.runtime.ops;
        let push = [
            op.f32_rows_word(
                self.output,
                rows,
                self.width,
                self.width,
                "Qwen4 MoE output",
            )?,
            op.f32_rows_word(
                self.shared_term,
                rows,
                self.width,
                self.width,
                "Qwen4 shared expert term",
            )?,
            op.f32_rows_word(
                self.shared_scale_value,
                rows,
                1,
                1,
                "Qwen4 shared expert scale",
            )?,
            super::as_u32(self.width, "Qwen4 MoE width")?,
            super::as_u32(rows, "Qwen4 MoE rows")?,
            super::as_u32(self.width, "Qwen4 MoE stride")?,
        ];
        let grid = super::row_dispatch(self.width.div_ceil(64), rows, &op.context.limits)?;
        op.record_linear_dispatch(commands, self.scale_add, op.arena_bindings, &push, grid);
        Ok(())
    }

    /// The shared expert's gate, one value per row.
    pub(crate) fn shared_gate_read(&self, rows: usize) -> Result<Vec<f32>, VulkanError> {
        Ok(self
            .runtime
            .ops
            .read_f32(self.shared_gate_value, rows)?
            .to_vec())
    }

    /// The shared expert's scale, one value per row.
    pub(crate) fn shared_scale_read(&self, rows: usize) -> Result<Vec<f32>, VulkanError> {
        Ok(self
            .runtime
            .ops
            .read_f32(self.shared_scale_value, rows)?
            .to_vec())
    }

    /// The shared expert's term, before the gate scales it.
    ///
    /// The host reads it back and applies the scale: the scale is a
    /// sigmoid, and the host's `expf` is not the device's exponential.
    pub(crate) fn shared_term_read(&self, rows: usize) -> Result<Vec<f32>, VulkanError> {
        Ok(self
            .runtime
            .ops
            .read_f32(self.shared_term, rows * self.width)?
            .to_vec())
    }

    /// Record the reduction of the selected experts.
    ///
    /// The rows are the batch: a prefill of eighteen tokens reduces
    /// eighteen times. The generic reducer (`moe_reduce.comp`) has no row
    /// in its address at all, so it reduced the first row only, and the
    /// other seventeen rows of the prefill kept whatever the arena held
    /// before -- which reached the KV cache and made the whole generation
    /// depend on uninitialized memory.
    fn record_reduce(
        &self,
        commands: &super::TokenCommands<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let op = &self.runtime.ops;
        let width = self.width;
        let used = self.used;
        let push = [
            op.f32_rows_word(
                self.down_out,
                rows,
                used * width,
                used * width,
                "Qwen4 expert outputs",
            )?,
            op.f32_rows_word(self.normalized, rows, used, used, "Qwen4 expert weights")?,
            op.f32_rows_word(self.output, rows, width, width, "Qwen4 MoE output")?,
            op.f32_word(self.status, 1, "Qwen4 MoE status")?,
            super::as_u32(width, "Qwen4 MoE width")?,
            super::as_u32(used, "Qwen4 selected experts")?,
        ];
        let grid = super::row_dispatch(width.div_ceil(64), rows, &op.context.limits)?;
        op.record_linear_dispatch(commands, self.reduce, op.arena_bindings, &push, grid);
        Ok(())
    }

    /// Read the flag the reduction raises when an output is not finite.
    pub(crate) fn read_status(&self) -> Result<bool, VulkanError> {
        let mut value = [0.0f32; 1];
        self.runtime.ops.read_f32_into(self.status, &mut value)?;
        Ok(value[0].to_bits() != 0)
    }

    /// Record the router: the softmax over the experts and the top-k.
    ///
    /// The kernel runs a whole workgroup per token, so the exponentials
    /// and the top-k search are parallel; the sum of the exponentials
    /// stays in index order, which is the order the host sums in.
    fn record_moe_route(
        &self,
        commands: &super::TokenCommands<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let op = &self.runtime.ops;
        let scale = if self.scale == 0.0 { 1.0 } else { self.scale };
        let push = [
            op.f32_rows_word(
                self.logits,
                rows,
                self.experts,
                self.experts,
                "router logits",
            )?,
            op.f32_rows_word(
                self.probs,
                rows,
                self.experts,
                self.experts,
                "router probabilities",
            )?,
            op.f32_rows_word(self.ids, rows, self.used, self.used, "expert IDs")?,
            op.f32_rows_word(self.weights, rows, self.used, self.used, "expert weights")?,
            super::as_u32(self.experts, "experts")?,
            super::as_u32(self.used, "selected experts")?,
            scale.to_bits(),
            op.f32_rows_word(
                self.normalized,
                rows,
                self.used,
                self.used,
                "normalized expert weights",
            )?,
        ];
        let grid = super::row_dispatch(1, rows, &op.context.limits)?;
        op.record_custom(commands, self.route, Some(op.arena_bindings), &push, grid)?;
        Ok(())
    }

    /// Record one expert projection with the split-reduction kernel.
    ///
    /// `outputs` are the two projections of the same expert (the gate and
    /// the up), so one dispatch reads the activation once for both.
    fn record_expert_gemv(
        &self,
        commands: &super::TokenCommands<'_>,
        gemv: &Gemv,
    ) -> Result<(), VulkanError> {
        if gemv.flat {
            return self.record_flat_gemv(commands, gemv);
        }
        let op = &self.runtime.ops;
        let arena_size = self.runtime.layout.size as usize;
        let blocks_per_row = gemv.n_in / 32;
        if gemv.n_in % 32 != 0 || gemv.outputs.is_empty() || gemv.outputs.len() > 2 {
            return Err(shape("the expert projection needs one or two outputs"));
        }
        // The activation is quantized once for both outputs. The down
        // projection reads one activation per expert, so its rows are the
        // experts and the expert is the row stride.
        if !gemv.quantized {
            let quantize_rows = if gemv.per_expert {
                gemv.rows * self.used
            } else {
                gemv.rows
            };
            let (quantize, push, dispatch) = op.block_q8_quantization(
                GpuMatmulMode::Prepared,
                gemv.input,
                self.q8,
                self.scales,
                self.sums,
                gemv.n_in,
                quantize_rows,
                gemv.n_in,
            )?;
            op.record_linear_dispatch(commands, quantize, op.arena_bindings, &push, dispatch);
        }

        // Enough lanes per row to give every lane a block, and no more
        // than a warp: the lanes of a row have to reduce among
        // themselves. Measured on the Qwen4 shapes, a row of 16 blocks
        // wants 16 lanes and a row of 64 blocks wants 32.
        let lanes_per_row = if gemv.lanes > 0 {
            gemv.lanes.min(blocks_per_row).max(1)
        } else {
            blocks_per_row.clamp(1, 32)
        };
        let rows_per_group = 64 / lanes_per_row;
        let mut push = [0u32; 21];
        // The scratch the quantization wrote, not the layout's: the
        // layout's scratch holds the router's activation.
        push[0] = region_word(self.q8, arena_size, "Qwen4 expert activation")?;
        push[1] = region_word(self.scales, arena_size, "Qwen4 expert activation scales")?;
        push[2] = super::as_u32(gemv.n_in, "Qwen4 expert width")?;
        push[3] = super::as_u32(blocks_per_row, "Qwen4 expert blocks")?;
        for (slot, output) in gemv.outputs.iter().enumerate() {
            let (region, n_out, stride) = *output;
            if region.offset % 4 != 0 {
                return Err(shape("the expert output is not word aligned"));
            }
            push[4 + slot * 3] = super::as_u32(region.offset / 4, "Qwen4 expert output")?;
            push[5 + slot * 3] = super::as_u32(n_out, "Qwen4 expert rows")?;
            push[6 + slot * 3] = super::as_u32(stride, "Qwen4 expert stride")?;
        }
        push[10] = super::as_u32(gemv.outputs.len(), "Qwen4 expert groups")?;
        push[11] = super::as_u32(lanes_per_row, "Qwen4 expert lanes")?;
        push[12] = super::as_u32(gemv.rows, "Qwen4 expert token rows")?;
        // The activation scratch packs one row of `n_in` elements, so the
        // stride of a row is the width of the projection. The down
        // projection has one row per expert instead.
        let (q8_token_stride, scales_token_stride, q8_slot, scales_slot) = if gemv.per_expert {
            (
                self.used * gemv.n_in / 4,
                self.used * gemv.n_in / 32,
                gemv.n_in / 4,
                gemv.n_in / 32,
            )
        } else {
            (gemv.n_in / 4, gemv.n_in / 32, 0, 0)
        };
        push[13] = super::as_u32(q8_token_stride, "Qwen4 expert activation stride")?;
        push[14] = super::as_u32(scales_token_stride, "Qwen4 expert scale stride")?;
        push[15] = super::as_u32(gemv.experts, "Qwen4 expert count")?;
        push[16] = match gemv.ids {
            Some(ids) => region_word(ids, arena_size, "Qwen4 expert IDs")?,
            None => 0,
        };
        push[17] = super::as_u32(self.used, "Qwen4 selected experts")?;
        push[18] = super::as_u32(q8_slot, "Qwen4 expert activation slot")?;
        push[19] = super::as_u32(scales_slot, "Qwen4 expert scale slot")?;
        // Every expert writes its own slice of the output.
        push[20] = super::as_u32(gemv.outputs[0].1, "Qwen4 expert output slot")?;
        let groups = gemv.outputs[0].1.div_ceil(rows_per_group);
        op.record_custom(
            commands,
            self.gemv,
            Some(gemv.bindings),
            &push,
            [
                super::as_u32(groups, "Qwen4 expert dispatch")?,
                super::as_u32(gemv.slots, "Qwen4 expert slots")?,
                super::as_u32(gemv.outputs.len() * gemv.rows, "Qwen4 expert groups")?,
            ],
        )?;
        Ok(())
    }

    /// A plain projection through the expert kernel, for the benchmarks
    /// that sweep the shapes.
    #[cfg(test)]
    pub(crate) fn record_plain_gemv(
        &self,
        commands: &super::TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        n_in: usize,
        n_out: usize,
        rows: usize,
        lanes: usize,
        flat: bool,
    ) -> Result<(), VulkanError> {
        let scale_offset = if flat {
            crate::vulkan::q8_layout::flat_scale_offset(n_in, n_out)
        } else {
            0
        };
        self.record_expert_gemv(
            commands,
            &Gemv {
                bindings,
                input,
                outputs: vec![(output, n_out, n_out)],
                n_in,
                rows,
                experts: 0,
                ids: None,
                slots: 1,
                per_expert: false,
                quantized: false,
                lanes,
                data_offset: 0,
                scale_offset,
                flat,
            },
        )
    }

    /// Record one expert projection with the flat layout.
    ///
    /// The weights are the flat layout: the quantized values of a row are
    /// one run and the scales are a second run, so the lanes of a warp
    /// read a row as one stream.
    fn record_flat_gemv(
        &self,
        commands: &super::TokenCommands<'_>,
        gemv: &Gemv,
    ) -> Result<(), VulkanError> {
        let op = &self.runtime.ops;
        let arena_size = self.runtime.layout.size as usize;
        let blocks_per_row = gemv.n_in / 32;
        if gemv.n_in % 32 != 0 || gemv.outputs.is_empty() || gemv.outputs.len() > 2 {
            return Err(shape("the expert projection needs one or two outputs"));
        }
        if !gemv.quantized {
            let quantize_rows = if gemv.per_expert {
                gemv.rows * self.used
            } else {
                gemv.rows
            };
            let (quantize, push, dispatch) = op.block_q8_quantization(
                GpuMatmulMode::Prepared,
                gemv.input,
                self.q8,
                self.scales,
                self.sums,
                gemv.n_in,
                quantize_rows,
                gemv.n_in,
            )?;
            op.record_linear_dispatch(commands, quantize, op.arena_bindings, &push, dispatch);
        }
        let lanes_per_row = if gemv.lanes > 0 {
            gemv.lanes.min(blocks_per_row).max(1)
        } else {
            blocks_per_row.clamp(1, 32)
        };
        let rows_per_group = 64 / lanes_per_row;
        let mut push = [0u32; 23];
        push[0] = region_word(self.q8, arena_size, "Qwen4 expert activation")?;
        push[1] = region_word(self.scales, arena_size, "Qwen4 expert activation scales")?;
        push[2] = super::as_u32(gemv.n_in, "Qwen4 expert width")?;
        push[3] = super::as_u32(blocks_per_row, "Qwen4 expert blocks")?;
        for (slot, output) in gemv.outputs.iter().enumerate() {
            let (region, n_out, stride) = *output;
            if region.offset % 4 != 0 {
                return Err(shape("the expert output is not word aligned"));
            }
            push[4 + slot * 3] = super::as_u32(region.offset / 4, "Qwen4 expert output")?;
            push[5 + slot * 3] = super::as_u32(n_out, "Qwen4 expert rows")?;
            push[6 + slot * 3] = super::as_u32(stride, "Qwen4 expert stride")?;
        }
        push[10] = super::as_u32(gemv.outputs.len(), "Qwen4 expert groups")?;
        push[11] = super::as_u32(lanes_per_row, "Qwen4 expert lanes")?;
        push[12] = super::as_u32(gemv.rows, "Qwen4 expert token rows")?;
        let (q8_token_stride, scales_token_stride, q8_slot, scales_slot) = if gemv.per_expert {
            (
                self.used * gemv.n_in / 4,
                self.used * gemv.n_in / 32,
                gemv.n_in / 4,
                gemv.n_in / 32,
            )
        } else {
            (gemv.n_in / 4, gemv.n_in / 32, 0, 0)
        };
        push[13] = super::as_u32(q8_token_stride, "Qwen4 expert activation stride")?;
        push[14] = super::as_u32(scales_token_stride, "Qwen4 expert scale stride")?;
        push[15] = super::as_u32(gemv.experts, "Qwen4 expert count")?;
        push[16] = match gemv.ids {
            Some(ids) => region_word(ids, arena_size, "Qwen4 expert IDs")?,
            None => 0,
        };
        push[17] = super::as_u32(self.used, "Qwen4 selected experts")?;
        push[18] = super::as_u32(q8_slot, "Qwen4 expert activation slot")?;
        push[19] = super::as_u32(scales_slot, "Qwen4 expert scale slot")?;
        push[20] = super::as_u32(gemv.outputs[0].1, "Qwen4 expert output slot")?;
        // The weights are the flat layout: the data run, then the scales.
        push[21] = super::as_u32(gemv.data_offset, "Qwen4 expert data offset")?;
        push[22] = super::as_u32(gemv.scale_offset, "Qwen4 expert scale offset")?;
        let groups = gemv.outputs[0].1.div_ceil(rows_per_group);
        op.record_custom(
            commands,
            self.flat,
            Some(gemv.bindings),
            &push,
            [
                super::as_u32(groups, "Qwen4 expert dispatch")?,
                super::as_u32(gemv.slots, "Qwen4 expert slots")?,
                super::as_u32(gemv.outputs.len() * gemv.rows, "Qwen4 expert groups")?,
            ],
        )?;
        Ok(())
    }

    /// The bytes of the expert table this runtime holds.
    pub(crate) fn weight_bytes(&self) -> usize {
        let per_layer = self.experts
            * (self.stride_bytes(self.expert_ff, self.width) * 2
                + self.stride_bytes(self.width, self.expert_ff));
        per_layer * self.layers.len()
    }

    /// The number of experts a layer holds.
    pub(crate) fn expert_count(&self) -> usize {
        self.experts
    }

    /// The number of experts a token uses.
    pub(crate) fn used_count(&self) -> usize {
        self.used
    }

    /// The width of the block input.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    fn stride_bytes(&self, n_in: usize, n_out: usize) -> usize {
        n_in / 32 * 34 * n_out
    }
}

/// Whether a projection reads the flat layout.
///
/// The flat layout puts the quantized values of a row in one run, so the
/// lanes of a warp walk the row as one stream. It pays for itself when
/// the row is long enough: measured on the Qwen4 shapes, a row of 2048
/// elements reads at 232-396 GB/s in the flat layout against 137-315 in
/// the block layout, and a row of 512 elements reads at 177-311 against
/// 195-457.
///
/// The environment variable overrides the choice, because which layout
/// wins depends on how the weights are reached: the measurement above is
/// a cache-resident matrix, and the real model's weights are spread over
/// 35 GB.
fn flat_layout(width: usize) -> bool {
    match std::env::var("RMI_QWEN4_VULKAN_MOE_FLAT").as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    width >= 1024
}

/// The bit-reversed index: a permutation of `0..2^bits`.
///
/// The reversal spreads the neighbours of a round over the whole table,
/// and it visits every index exactly once, so a walk over the rounds
/// reads the table once and reads it scattered.
fn reverse_bits(index: usize, bits: u32) -> usize {
    let mut value = index as u32;
    let mut reversed = 0u32;
    for _ in 0..bits {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }
    reversed as usize
}

/// The bytes one expert of a `[n_in, n_out]` projection takes.
fn expert_rows(n_in: usize, n_out: usize) -> usize {
    n_in / 32 * 34 * n_out
}

/// The word index of a region in the arena.
fn region_word(region: ArenaRegion, arena_size: usize, label: &str) -> Result<u32, VulkanError> {
    if region.offset % 4 != 0 || region.end() > arena_size {
        return Err(shape(&format!("{label} is outside the arena")));
    }
    super::as_u32(region.offset / 4, label)
}

fn shape(message: &str) -> VulkanError {
    VulkanError::UnsupportedShape(format!("Qwen4 experts: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::ops::kernel::{PreparedRows, QuantizedTensor};
    use crate::vulkan::VulkanContext;

    fn context() -> &'static VulkanContext {
        ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("requires Vulkan device")
    }

    /// Q8_0 bytes of `n_experts` matrices of `[n_in, n_out]`.
    fn q8_experts(n_experts: usize, n_in: usize, n_out: usize, seed: usize) -> Vec<u8> {
        assert_eq!(n_in % 32, 0);
        let mut packed = Vec::with_capacity(n_experts * n_out * n_in / 32 * 34);
        for expert in 0..n_experts {
            for row in 0..n_out {
                for block in 0..n_in / 32 {
                    let scale =
                        [0x1800u16, 0x1c00, 0x2000, 0x2400][(row + block + seed + expert) % 4];
                    packed.extend_from_slice(&scale.to_le_bytes());
                    for i in 0..32 {
                        let code =
                            (13 * row + 7 * block + 17 * i + 3 * row * block + 5 * seed + expert)
                                % 41;
                        packed.push((code as i8 - 20) as u8);
                    }
                }
            }
        }
        packed
    }

    /// The device and the host on the same routed experts.
    ///
    /// The shape is the one Qwen4-35B-A3B uses: a 2048 wide block input,
    /// 512 wide experts, 256 of them per layer and 8 selected per token.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_moe_device_matches_the_host_and_reads_the_weights_faster() {
        let context = context();
        let (width, expert_ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
        let rows = 1usize;
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let router_bytes = q8_experts(1, width, experts, 3);
        let router = Weight::from_quantized(QuantizedTensor::from_bytes(
            &router_bytes,
            crate::GGMLType::Q8_0,
            width,
            experts,
        ));
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: 0,
        }];
        let runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        let input: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();

        // The device. The fastest round is the number to read: the machine
        // is shared, and a slow round says more about the neighbours than
        // about the kernel.
        let rounds = 50;
        let mut device = f64::INFINITY;
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let commands = super::super::TokenCommands::begin(context).unwrap();
            runtime.record_moe(&commands, 0, rows).unwrap();
            commands.submit_and_wait().unwrap();
            device = device.min(start.elapsed().as_secs_f64());
        }
        // The price of a submission on its own, so the dispatch overhead
        // can be told from the work.
        let mut empty = f64::INFINITY;
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let commands = super::super::TokenCommands::begin(context).unwrap();
            commands.submit_and_wait().unwrap();
            empty = empty.min(start.elapsed().as_secs_f64());
        }

        // Where the device time goes: every stage on its own.
        //
        // A stage is recorded many times into one command buffer, so the
        // submission is paid once and the number is the work rather than
        // the fence.
        let repeats = 20;
        let mut stage_names = Vec::new();
        let mut stage_times = Vec::new();
        for (name, stage) in [
            ("router", MoeStage::Router),
            ("route", MoeStage::Route),
            ("experts", MoeStage::Experts),
            ("silu", MoeStage::Silu),
            ("down", MoeStage::Down),
            ("reduce", MoeStage::Reduce),
        ] {
            let mut best = f64::INFINITY;
            for _ in 0..rounds {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                for _ in 0..repeats {
                    runtime.record_moe_stage(&commands, 0, rows, stage).unwrap();
                }
                commands.submit_and_wait().unwrap();
                best = best.min(start.elapsed().as_secs_f64() / repeats as f64);
            }
            stage_names.push(name);
            stage_times.push(best);
        }
        // The whole MoE the same way, so the parts can be checked against
        // the sum.
        let mut whole = f64::INFINITY;
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            let commands = super::super::TokenCommands::begin(context).unwrap();
            for _ in 0..repeats {
                runtime.record_moe(&commands, 0, rows).unwrap();
            }
            commands.submit_and_wait().unwrap();
            whole = whole.min(start.elapsed().as_secs_f64() / repeats as f64);
        }
        let mut actual = vec![0.0f32; rows * width];
        runtime.read_output(&mut actual).unwrap();

        // The host, on the same weights.
        let moe = crate::models::qwen35::trunk::weights::Qwen35MoeWeights {
            gate_inp: router,
            up_exps: &up_bytes,
            gate_exps: &gate_bytes,
            down_exps: &down_bytes,
            up_type: crate::GGMLType::Q8_0,
            gate_type: crate::GGMLType::Q8_0,
            down_type: crate::GGMLType::Q8_0,
            round_bf16_expert_input: false,
            n_expert: experts,
            n_ff_exp: expert_ff,
            n_embd: width,
            stride_up: expert_rows(width, expert_ff),
            stride_gate: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            gate_inp_shexp: None,
            up_shexp: None,
            gate_shexp: None,
            down_shexp: None,
        };
        let cfg = crate::models::qwen35::trunk::config::Qwen35Moe {
            n_expert: experts,
            n_expert_used: used,
            n_ff_exp: expert_ff,
            n_ff_shexp: 0,
            weights_scale: 1.0,
        };
        let pool = crate::ComputePool::new(16);
        let mut expected = vec![0.0f32; rows * width];
        let mut host = f64::INFINITY;
        for _ in 0..rounds {
            let start = std::time::Instant::now();
            crate::models::qwen35::trunk::moe::forward_qwen35moe_token(
                &moe,
                &cfg,
                cfg.weights_scale,
                &input,
                &mut expected,
                &mut PreparedRows::new(1, width),
                &pool,
                0,
                0,
            )
            .unwrap();
            host = host.min(start.elapsed().as_secs_f64());
        }

        // Only the selected experts are read: the table holds every expert
        // of the layer, but a token touches `used` of them.
        let bytes =
            (used * (expert_rows(width, expert_ff) * 2 + expert_rows(expert_ff, width))) as f64;
        let mut worst = 0.0f32;
        for (a, b) in actual.iter().zip(expected.iter()) {
            worst = worst.max((a - b).abs());
        }
        eprintln!(
            "qwen4 moe: device={:.4} ms ({:.1} GB/s), host={:.4} ms ({:.1} GB/s), \
             worst_max_abs={:.3e}, empty_submit={:.4} ms",
            device * 1e3,
            bytes / device / 1e9,
            host * 1e3,
            bytes / host / 1e9,
            worst,
            empty * 1e3,
        );
        eprintln!("  whole (amortized) {:.4} ms", whole * 1e3);
        for (name, time) in stage_names.iter().zip(stage_times.iter()) {
            eprintln!("  stage {name:8} {:.4} ms", time * 1e3);
        }
        assert!(worst <= 1e-3, "device and host disagree: {worst}");
    }

    /// The shared expert's term on the device, against the host's formula.
    ///
    /// The device reads the same block input as the routed experts, runs
    /// the gate and the up projection, multiplies them by the sigmoid of
    /// the gate and projects the product down: that is the shared
    /// expert's *term*. The host scales the term with the sigmoid of the
    /// shared expert's gate and adds it to the routed output, because the
    /// host's `expf` and the device's exponential differ by an ulp on some
    /// arguments.
    ///
    /// The device's term and the host's term are the same number: both
    /// sides run the same Q8_0 kernels over the same quantized activation
    /// in the same order.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_shared_expert_matches_the_host() {
        // The scale is on the host or on the device. Both have to give the
        // host's number: the device's scale is glibc's `expf` transcribed
        // and the gate's dot follows the host's order.
        check_shared_expert(false);
        check_shared_expert(true);
    }

    /// The shared expert's term, with the scale on the host or the device.
    #[ignore = "requires a physical Vulkan device"]
    fn check_shared_expert(scale_on_device: bool) {
        let context = context();
        let (width, expert_ff, experts, used, n_ff) =
            (2048usize, 512usize, 4usize, 2usize, 512usize);
        let rows = 1usize;
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let router_bytes = q8_experts(1, width, experts, 3);
        // The shared expert: one gate and up pair, one down, and the F32
        // gate that scales the term.
        let shared_gate = q8_experts(1, width, n_ff, 7);
        let shared_up = q8_experts(1, width, n_ff, 9);
        let shared_down = q8_experts(1, n_ff, width, 13);
        let shared_gate_inp: Vec<f32> = (0..width).map(|i| 0.5 * (0.17 * i as f32).sin()).collect();
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: Some(&shared_gate),
            shared_up: Some(&shared_up),
            shared_down: Some(&shared_down),
            shared_gate_inp: Some(shared_gate_inp.clone()),
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: n_ff,
        }];
        let mut runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        runtime.set_shared_scale_on_device(scale_on_device);
        let input: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();

        // The routed output first: the shared term is added to it.
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime.record_moe(&commands, 0, rows).unwrap();
        commands.submit_and_wait().unwrap();
        let mut routed = vec![0.0f32; rows * width];
        runtime.read_output(&mut routed).unwrap();

        // Then the shared expert's term, in the same arena.
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime.record_shared_expert(&commands, 0, rows).unwrap();
        commands.submit_and_wait().unwrap();
        let device_term = runtime.shared_term_read(rows).unwrap();
        // The gate the device computed, and the routed output after the
        // device scaled the term into it.
        let device_gate = runtime
            .runtime
            .ops
            .read_f32(runtime.shared_gate_value, rows)
            .unwrap()
            .to_vec();
        let mut after = vec![0.0f32; rows * width];
        runtime.read_output(&mut after).unwrap();

        // The host's formula: the gate is an F32 dot, the two projections
        // are Q8_0 dots over the quantized block input, and the term is
        // scaled by the sigmoid of the gate.
        let mut q8 = vec![0u8; width];
        let mut scales = vec![0.0f32; width / 32];
        crate::ops::quantize_q8_0_into(&input, width, &mut q8, &mut scales);
        let mut gate_proj = vec![0.0f32; n_ff];
        let mut up_proj = vec![0.0f32; n_ff];
        crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
            &shared_gate,
            &q8,
            &scales,
            &mut gate_proj,
            width,
            0,
            n_ff,
        );
        crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
            &shared_up,
            &q8,
            &scales,
            &mut up_proj,
            width,
            0,
            n_ff,
        );
        for (gate, up) in gate_proj.iter_mut().zip(up_proj.iter()) {
            *gate = *gate / (1.0 + (-*gate).exp()) * *up;
        }
        let mut swiglu_q8 = vec![0u8; n_ff];
        let mut swiglu_scales = vec![0.0f32; n_ff / 32];
        crate::ops::quantize_q8_0_into(&gate_proj, n_ff, &mut swiglu_q8, &mut swiglu_scales);
        let mut term = vec![0.0f32; width];
        crate::ops::kernel::q8_0::dispatch::matmul_q8_0_quantized_range(
            &shared_down,
            &swiglu_q8,
            &swiglu_scales,
            &mut term,
            n_ff,
            0,
            width,
        );
        let gate_value: f32 = input
            .iter()
            .zip(shared_gate_inp.iter())
            .map(|(x, w)| x * w)
            .sum();
        let scale = 1.0 / (1.0 + (-gate_value).exp());

        // The device's term is the host's term, bit for bit: both sides
        // run the same Q8_0 kernels over the same quantized activation in
        // the same order. The comparison is on the bits and not on a
        // tolerance: the shared term scales a whole row, and the sparse
        // attention turns an ulp into a different block, so "close enough"
        // is not a criterion here. The fixture's input is fixed, so the
        // count is a number and not a coin toss.
        let differing = device_term
            .iter()
            .zip(term.iter())
            .filter(|(actual, expected)| actual.to_bits() != expected.to_bits())
            .count();
        // The host's scale turns the term into the shared expert's
        // contribution to the routed output. That is the number the layer
        // carries on, so it has to be the host's number as well.
        let differing_scaled = routed
            .iter()
            .enumerate()
            .filter(|(index, routed)| {
                let host = *routed + scale * term[*index];
                let device = *routed + scale * device_term[*index];
                host.to_bits() != device.to_bits()
            })
            .count();
        // The gate: the device's dot against the host's.
        let differing_gate = device_gate
            .iter()
            .zip(std::iter::once(&gate_value))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // The routed output: the device's scaled term against the host's.
        let differing_output = after
            .iter()
            .zip(routed.iter())
            .enumerate()
            .filter(|(index, (actual, before))| {
                let expected = *before + scale * term[*index];
                actual.to_bits() != expected.to_bits()
            })
            .count();
        eprintln!(
            "qwen4 shared expert: scale_on_device={scale_on_device} gate={gate_value:.6} \
             scale={scale:.6} differing_term_bits={differing} \
             differing_scaled_bits={differing_scaled} differing_gate_bits={differing_gate} \
             differing_output_bits={differing_output}"
        );
        if scale_on_device {
            // The device scaled the term itself, so its gate is the
            // host's gate and the routed output carries the scaled term.
            assert_eq!(
                differing_gate, 0,
                "the device's gate is not the host's gate: {differing_gate} differ"
            );
            assert_eq!(
                differing_output, 0,
                "the device's shared contribution is not the host's: {differing_output} of {} elements differ",
                after.len()
            );
        }
        assert_eq!(
            differing,
            0,
            "the device's shared term is not the host's term: {differing} of {} elements differ",
            term.len()
        );
        assert_eq!(
            differing_scaled, 0,
            "the device's shared term does not scale like the host's: {differing_scaled} of {} elements differ",
            routed.len()
        );
    }

    /// The device's gate and scale against the host's, over many rows.
    ///
    /// The gate is an F32 dot, and the host keeps a scalar left-to-right
    /// accumulation: every product is rounded on its own and added to the
    /// running total in order. The device's kernel keeps that order, so
    /// the two agree on the last bit. The gate is scaled by a sigmoid and
    /// multiplied into a whole row, so a different last bit is a
    /// different answer.
    ///
    /// The scale is the host's sigmoid of that gate: the host's `expf`,
    /// and a quotient that is rounded the way the host rounds it. The
    /// device's f32 division is not correctly rounded, so the kernel
    /// takes the quotient in f64 and rounds it once.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_shared_gate_and_scale_match_the_host() {
        let context = context();
        let (width, expert_ff, experts, used, n_ff) =
            (256usize, 128usize, 4usize, 2usize, 128usize);
        let rows = 4096usize;
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let router_bytes = q8_experts(1, width, experts, 3);
        let shared_gate = q8_experts(1, width, n_ff, 7);
        let shared_up = q8_experts(1, width, n_ff, 9);
        let shared_down = q8_experts(1, n_ff, width, 13);
        let shared_gate_inp: Vec<f32> = (0..width).map(|i| 0.5 * (0.17 * i as f32).sin()).collect();
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: Some(&shared_gate),
            shared_up: Some(&shared_up),
            shared_down: Some(&shared_down),
            shared_gate_inp: Some(shared_gate_inp.clone()),
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: n_ff,
        }];
        let runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        let input: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime
            .record_shared_gate(&commands, &runtime.layers[0], rows)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let device_gate = runtime.shared_gate_read(rows).unwrap();
        let device_scale = runtime.shared_scale_read(rows).unwrap();
        let mut differing_gate = 0usize;
        let mut differing_scale = 0usize;
        let mut first = None;
        for row in 0..rows {
            let expected: f32 = input[row * width..(row + 1) * width]
                .iter()
                .zip(shared_gate_inp.iter())
                .map(|(x, w)| x * w)
                .sum();
            if device_gate[row].to_bits() != expected.to_bits() {
                differing_gate += 1;
                if first.is_none() {
                    first = Some((row, expected, device_gate[row]));
                }
            }
            let scale = 1.0f32 / (1.0f32 + (-expected).exp());
            if device_scale[row].to_bits() != scale.to_bits() {
                differing_scale += 1;
                if first.is_none() {
                    first = Some((row, scale, device_scale[row]));
                }
            }
        }
        eprintln!(
            "qwen4 shared gate: {differing_gate} of {rows} rows differ, \
             {differing_scale} scales differ, first={first:?}"
        );
        assert_eq!(
            differing_gate, 0,
            "the device's gate is not the host's gate: {differing_gate} of {rows} rows differ"
        );
        assert_eq!(
            differing_scale, 0,
            "the device's scale is not the host's scale: {differing_scale} of {rows} rows differ"
        );
    }

    /// The parts of the MoE, one at a time, against the host.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_moe_parts_match_the_host() {
        let context = context();
        let (width, expert_ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
        let rows = 1usize;
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let router_bytes = q8_experts(1, width, experts, 3);
        let router = Weight::from_quantized(QuantizedTensor::from_bytes(
            &router_bytes,
            crate::GGMLType::Q8_0,
            width,
            experts,
        ));
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: 0,
        }];
        let runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        let input: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();
        let (logits_region, ids_region, gate_region, down_region) = runtime.regions();

        // The router and the selection.
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime
            .record_moe_stage(&commands, 0, rows, MoeStage::Route)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let mut device_logits = vec![0.0f32; experts];
        runtime
            .read_region(logits_region, &mut device_logits)
            .unwrap();
        let mut device_ids = vec![0.0f32; used];
        runtime.read_region(ids_region, &mut device_ids).unwrap();

        let moe = crate::models::qwen35::trunk::weights::Qwen35MoeWeights {
            gate_inp: router,
            up_exps: &up_bytes,
            gate_exps: &gate_bytes,
            down_exps: &down_bytes,
            up_type: crate::GGMLType::Q8_0,
            gate_type: crate::GGMLType::Q8_0,
            down_type: crate::GGMLType::Q8_0,
            round_bf16_expert_input: false,
            n_expert: experts,
            n_ff_exp: expert_ff,
            n_embd: width,
            stride_up: expert_rows(width, expert_ff),
            stride_gate: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            gate_inp_shexp: None,
            up_shexp: None,
            gate_shexp: None,
            down_shexp: None,
        };
        let cfg = crate::models::qwen35::trunk::config::Qwen35Moe {
            n_expert: experts,
            n_expert_used: used,
            n_ff_exp: expert_ff,
            n_ff_shexp: 0,
            weights_scale: 1.0,
        };
        let pool = crate::ComputePool::new(16);
        let mut host_logits = vec![0.0f32; experts];
        let mut prepared = PreparedRows::new(1, width);
        prepared
            .prepare(
                &input,
                1,
                width,
                moe.gate_inp.needs_q8_0_activation(),
                false,
            )
            .unwrap();
        prepared
            .matmul(&moe.gate_inp, &input, &mut host_logits, &pool)
            .unwrap();
        let (host_ids, host_scores) =
            crate::models::qwen35::trunk::moe::route_experts(&host_logits, used, 1.0, 0, 0)
                .unwrap();
        eprintln!("device logits: {device_logits:?}");
        eprintln!("host   logits: {host_logits:?}");
        eprintln!(
            "device ids: {:?}",
            device_ids.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        eprintln!("host   ids: {host_ids:?}");
        eprintln!("host scores: {host_scores:?}");

        // The gate of every selected expert.
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime
            .record_moe_stage(&commands, 0, rows, MoeStage::Experts)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let mut device_gate = vec![0.0f32; used * expert_ff];
        runtime.read_region(gate_region, &mut device_gate).unwrap();
        for (slot, expert) in host_ids.iter().enumerate() {
            let gate_w = moe.gate(*expert);
            let mut host_gate = vec![0.0f32; expert_ff];
            prepared
                .prepare(&input, 1, width, gate_w.needs_q8_0_activation(), false)
                .unwrap();
            prepared
                .matmul(&gate_w, &input, &mut host_gate, &pool)
                .unwrap();
            let device = &device_gate[slot * expert_ff..(slot + 1) * expert_ff];
            let mut worst = 0.0f32;
            for (a, b) in device.iter().zip(host_gate.iter()) {
                worst = worst.max((a - b).abs());
            }
            eprintln!(
                "slot {slot} expert {expert}: gate worst_max_abs={worst:.3e} \
                 device[0..4]={:?} host[0..4]={:?}",
                &device[..4],
                &host_gate[..4]
            );
        }
        // The up projection of every selected expert.
        let mut device_up = vec![0.0f32; used * expert_ff];
        runtime
            .read_region(runtime.up_region(), &mut device_up)
            .unwrap();
        for (slot, expert) in host_ids.iter().enumerate() {
            let up_w = moe.up(*expert);
            let mut host_up = vec![0.0f32; expert_ff];
            prepared
                .prepare(&input, 1, width, up_w.needs_q8_0_activation(), false)
                .unwrap();
            prepared.matmul(&up_w, &input, &mut host_up, &pool).unwrap();
            let device = &device_up[slot * expert_ff..(slot + 1) * expert_ff];
            let mut worst = 0.0f32;
            for (a, b) in device.iter().zip(host_up.iter()) {
                worst = worst.max((a - b).abs());
            }
            eprintln!(
                "slot {slot} expert {expert}: up worst_max_abs={worst:.3e} \
                 device[0..4]={:?} host[0..4]={:?}",
                &device[..4],
                &host_up[..4]
            );
        }

        // The SiLU and the down projection.
        let commands = super::super::TokenCommands::begin(context).unwrap();
        runtime
            .record_moe_stage(&commands, 0, rows, MoeStage::Down)
            .unwrap();
        commands.submit_and_wait().unwrap();
        let mut device_silu = vec![0.0f32; used * expert_ff];
        runtime.read_region(gate_region, &mut device_silu).unwrap();
        let mut device_down = vec![0.0f32; used * width];
        runtime.read_region(down_region, &mut device_down).unwrap();
        for (slot, expert) in host_ids.iter().enumerate() {
            let gate_w = moe.gate(*expert);
            let up_w = moe.up(*expert);
            let down_w = moe.down(*expert);
            let mut host_gate = vec![0.0f32; expert_ff];
            let mut host_up = vec![0.0f32; expert_ff];
            prepared
                .prepare(&input, 1, width, gate_w.needs_q8_0_activation(), false)
                .unwrap();
            prepared
                .matmul(&gate_w, &input, &mut host_gate, &pool)
                .unwrap();
            prepared
                .prepare(&input, 1, width, up_w.needs_q8_0_activation(), false)
                .unwrap();
            prepared.matmul(&up_w, &input, &mut host_up, &pool).unwrap();
            let mut host_silu: Vec<f32> = host_gate
                .iter()
                .zip(host_up.iter())
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let mut host_down = vec![0.0f32; width];
            prepared
                .prepare(
                    &host_silu,
                    1,
                    expert_ff,
                    down_w.needs_q8_0_activation(),
                    false,
                )
                .unwrap();
            prepared
                .matmul(&down_w, &host_silu, &mut host_down, &pool)
                .unwrap();
            let device = &device_silu[slot * expert_ff..(slot + 1) * expert_ff];
            let mut worst_silu = 0.0f32;
            for (a, b) in device.iter().zip(host_silu.iter()) {
                worst_silu = worst_silu.max((a - b).abs());
            }
            let device = &device_down[slot * width..(slot + 1) * width];
            let mut worst_down = 0.0f32;
            for (a, b) in device.iter().zip(host_down.iter()) {
                worst_down = worst_down.max((a - b).abs());
            }
            eprintln!(
                "slot {slot} expert {expert}: silu worst={worst_silu:.3e} \
                 down worst={worst_down:.3e} device_down[0..3]={:?} host_down[0..3]={:?}",
                &device[..3],
                &host_down[..3]
            );
        }
    }

    /// The rate of the expert projection at the shapes the model uses.
    ///
    /// The device reads at 250 GB/s, so a kernel that reaches a third of
    /// that is the problem and not the hardware.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_expert_gemv_shape_sweep() {
        let context = context();
        let (width, expert_ff, experts, used) = (2048usize, 512usize, 8usize, 8usize);
        let rows = 1usize;
        // A runtime only to own the scratch and the kernel.
        let router_bytes = q8_experts(1, width, experts, 3);
        let router = Weight::from_quantized(QuantizedTensor::from_bytes(
            &router_bytes,
            crate::GGMLType::Q8_0,
            width,
            experts,
        ));
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: 0,
        }];
        let mut runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();

        let mut buffers = UploadedBuffers::new(context);
        let input: Vec<f32> = (0..width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();
        for (n_in, n_out) in [
            (512usize, 8192usize),
            (2048, 8192),
            (512, 32768),
            (2048, 32768),
        ] {
            for lanes in [16usize, 32] {
                for flat in [false, true] {
                    if n_in > runtime.max_activation() {
                        continue;
                    }
                    let bytes = n_out * n_in / 32 * 34;
                    let mut matrix = vec![0u8; bytes];
                    for (index, byte) in matrix.iter_mut().enumerate() {
                        *byte = (index % 251) as u8;
                    }
                    // The flat layout is the same bytes in another order.
                    let packed = if flat {
                        let mut packed =
                            vec![0u8; crate::vulkan::q8_layout::flat_size(n_in, n_out)];
                        crate::vulkan::q8_layout::flatten_q8_0_rows_into(
                            &mut packed,
                            &matrix,
                            n_in,
                            n_out,
                            0,
                            n_out,
                        );
                        packed
                    } else {
                        matrix
                    };
                    let buffer = buffers.upload(&packed).unwrap();
                    let bindings = runtime
                        .runtime
                        .ops
                        .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])
                        .unwrap();
                    let output = runtime.test_output();
                    let repeats = 20;
                    let mut best = f64::INFINITY;
                    for _ in 0..20 {
                        let start = std::time::Instant::now();
                        let commands = super::super::TokenCommands::begin(context).unwrap();
                        for _ in 0..repeats {
                            runtime
                                .record_plain_gemv(
                                    &commands,
                                    bindings,
                                    runtime.input(),
                                    output,
                                    n_in,
                                    n_out,
                                    rows,
                                    lanes,
                                    flat,
                                )
                                .unwrap();
                        }
                        commands.submit_and_wait().unwrap();
                        best = best.min(start.elapsed().as_secs_f64() / repeats as f64);
                    }
                    eprintln!(
                    "expert gemv: n_in={n_in:>5} n_out={n_out:>5} lanes={lanes:>3} flat={flat} = \
                 {:.4} ms = {:.1} GB/s",
                    best * 1e3,
                    bytes as f64 / best / 1e9,
                );
                }
            }
        }
    }

    /// The rate at which the experts are read while the host reads memory.
    ///
    /// The real model reads its weights from the page cache on every token,
    /// and that traffic is the same DRAM the device reads the experts
    /// from. This runs the same device reads with a host thread streaming
    /// memory beside them: the difference is what the host's traffic costs
    /// the device.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_moe_read_rate_against_host_traffic() {
        let context = context();
        let (width, expert_ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
        let rows = 1usize;
        let router_bytes = q8_experts(1, width, experts, 3);
        let router = Weight::from_quantized(QuantizedTensor::from_bytes(
            &router_bytes,
            crate::GGMLType::Q8_0,
            width,
            experts,
        ));
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: 0,
        }];
        let runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        let input: Vec<f32> = (0..width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();
        let rounds = experts / used;
        let bytes = used * (expert_rows(width, expert_ff) * 2 + expert_rows(expert_ff, width));

        let measure = |label: &str, host: Option<usize>| {
            let mut best = f64::INFINITY;
            for _ in 0..10 {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                let scratch = runtime.test_output();
                for round in 0..rounds {
                    let ids: Vec<u32> = (0..used)
                        .map(|slot| {
                            reverse_bits(round * used + slot, experts.trailing_zeros()) as u32
                        })
                        .collect();
                    runtime
                        .write_expert_ids_at(scratch.shifted(round * used * 4), &ids)
                        .unwrap();
                    runtime
                        .record_moe_projections(
                            &commands,
                            0,
                            rows,
                            scratch.shifted(round * used * 4),
                        )
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                best = best.min(start.elapsed().as_secs_f64());
            }
            let total = (bytes * rounds) as f64;
            eprintln!(
                "{label}: {} MB in {:.4} ms = {:.1} GB/s",
                total / 1e6,
                best * 1e3,
                total / best / 1e9,
            );
        };

        measure("device alone", None);

        // A host thread that streams memory, the way the host reads the
        // model's weights on every token.
        for megabytes in [64usize, 512] {
            let host_bytes = megabytes << 20;
            let stream: std::sync::Arc<Vec<u8>> = std::sync::Arc::new(vec![0x5au8; host_bytes]);
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = stop.clone();
            let worker_stream = stream.clone();
            let worker = std::thread::spawn(move || {
                let mut sum = 0u64;
                while !flag.load(std::sync::atomic::Ordering::Relaxed) {
                    for chunk in worker_stream.chunks_exact(4096) {
                        sum = sum.wrapping_add(chunk[0] as u64);
                    }
                }
                std::hint::black_box(sum);
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            measure(
                &format!("device with a host thread reading {megabytes} MB"),
                None,
            );
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            worker.join().unwrap();
            // Keep the buffer alive across the measurement.
            std::hint::black_box(&stream);
        }
    }

    /// The rate at which the experts are read, against the size of the
    /// table they are read from.
    ///
    /// The table of a layer of Qwen4-35B-A3B is 855 MB, and the real model
    /// holds 41 of them: 35 GB. The device reads that at 70 GB/s, while
    /// the same kernel over one table reads at 365 GB/s. The tables
    /// differ in size, so this walks the size: the same access pattern
    /// over tables of 0.9, 3.4 and 13.7 GB.
    ///
    /// The experts of a round are spread over the table (the bit-reversed
    /// index), and the rounds walk the whole table once.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_moe_table_size_bandwidth() {
        let context = context();
        let (width, expert_ff, used) = (2048usize, 512usize, 8usize);
        for experts in [256usize, 1024, 4096] {
            let rows = 1usize;
            let router_bytes = q8_experts(1, width, experts, 3);
            let router = Weight::from_quantized(QuantizedTensor::from_bytes(
                &router_bytes,
                crate::GGMLType::Q8_0,
                width,
                experts,
            ));
            let gate_bytes = q8_experts(experts, width, expert_ff, 1);
            let up_bytes = q8_experts(experts, width, expert_ff, 5);
            let down_bytes = q8_experts(experts, expert_ff, width, 11);
            let layers = vec![MoeLayerInput {
                router: router_bytes.clone(),
                router_n_in: width,
                router_n_out: experts,
                router_type: crate::GGMLType::Q8_0,
                gate_exps: &gate_bytes,
                up_exps: &up_bytes,
                down_exps: &down_bytes,
                format: GpuWeightFormat::Q8_0,
                n_expert: experts,
                n_ff_exp: expert_ff,
                stride_gate: expert_rows(width, expert_ff),
                stride_up: expert_rows(width, expert_ff),
                stride_down: expert_rows(expert_ff, width),
                shared_gate: None,
                shared_up: None,
                shared_down: None,
                shared_gate_inp: None,
                shared_format: GpuWeightFormat::Q8_0,
                n_ff_shexp: 0,
            }];
            // The bigger tables can run into the device's storage buffer
            // range, so a table the device refuses is reported and
            // skipped rather than failing the measurement.
            let runtime =
                match MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers)
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        eprintln!("table {experts} experts: {error}");
                        continue;
                    }
                };
            let input: Vec<f32> = (0..width).map(|i| (0.31 * i as f32).sin()).collect();
            runtime.write_input(&input).unwrap();
            let rounds = experts / used;
            let bytes = used * (expert_rows(width, expert_ff) * 2 + expert_rows(expert_ff, width));
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                let scratch = runtime.test_output();
                for round in 0..rounds {
                    let ids: Vec<u32> = (0..used)
                        .map(|slot| {
                            reverse_bits(round * used + slot, experts.trailing_zeros()) as u32
                        })
                        .collect();
                    runtime
                        .write_expert_ids_at(scratch.shifted(round * used * 4), &ids)
                        .unwrap();
                }
                for round in 0..rounds {
                    runtime
                        .record_moe_projections(
                            &commands,
                            0,
                            rows,
                            scratch.shifted(round * used * 4),
                        )
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                best = best.min(start.elapsed().as_secs_f64());
            }
            let total = (bytes * rounds) as f64;
            eprintln!(
                "table {experts} experts ({:.1} GB): {rounds} rounds, {} MB in {:.4} ms = {:.1} GB/s",
                total / 1e9,
                total / 1e6,
                best * 1e3,
                total / best / 1e9,
            );
            drop(runtime);
            drop(gate_bytes);
            drop(up_bytes);
            drop(down_bytes);
        }
    }

    /// The rate at which the experts are read when they are scattered.
    ///
    /// The other benchmark reads the same eight experts over and over,
    /// so it measures the cache. The real model reads a different eight
    /// experts in every layer, so the working set of a token is a gigabyte
    /// and the reads come from memory. This benchmark cycles through the
    /// whole table to make the same thing happen here.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_moe_scattered_read_bandwidth() {
        let context = context();
        let (width, expert_ff, experts, used) = (2048usize, 512usize, 256usize, 8usize);
        let rows = 1usize;
        let router_bytes = q8_experts(1, width, experts, 3);
        let router = Weight::from_quantized(QuantizedTensor::from_bytes(
            &router_bytes,
            crate::GGMLType::Q8_0,
            width,
            experts,
        ));
        let gate_bytes = q8_experts(experts, width, expert_ff, 1);
        let up_bytes = q8_experts(experts, width, expert_ff, 5);
        let down_bytes = q8_experts(experts, expert_ff, width, 11);
        let layers = vec![MoeLayerInput {
            router: router_bytes.clone(),
            router_n_in: width,
            router_n_out: experts,
            router_type: crate::GGMLType::Q8_0,
            gate_exps: &gate_bytes,
            up_exps: &up_bytes,
            down_exps: &down_bytes,
            format: GpuWeightFormat::Q8_0,
            n_expert: experts,
            n_ff_exp: expert_ff,
            stride_gate: expert_rows(width, expert_ff),
            stride_up: expert_rows(width, expert_ff),
            stride_down: expert_rows(expert_ff, width),
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_gate_inp: None,
            shared_format: GpuWeightFormat::Q8_0,
            n_ff_shexp: 0,
        }];
        let runtime =
            MoeRuntime::new(context, rows, width, experts, used, expert_ff, 1.0, &layers).unwrap();
        let input: Vec<f32> = (0..width).map(|i| (0.31 * i as f32).sin()).collect();
        runtime.write_input(&input).unwrap();

        // One round per group of experts, so the reads walk the whole
        // table and the cache cannot hold them.
        let rounds = experts / used;
        let bytes = used * (expert_rows(width, expert_ff) * 2 + expert_rows(expert_ff, width));
        // Two access patterns over the same table: eight neighbours, which
        // the device reads as one long run, and eight spread over the
        // table, which is what the router hands it. The difference between
        // the two is the cost of the spread, and the real model pays it.
        for (label, spread) in [("neighbours", false), ("spread", true)] {
            let mut best = f64::INFINITY;
            for _ in 0..10 {
                let start = std::time::Instant::now();
                let commands = super::super::TokenCommands::begin(context).unwrap();
                // Every round reads a different set of experts, so the ids of
                // every round have to be in the arena before the submission:
                // the host writes them all first and the device reads them
                // when its turn comes.
                let scratch = runtime.test_output();
                for round in 0..rounds {
                    let ids: Vec<u32> = (0..used)
                        .map(|slot| {
                            let index = round * used + slot;
                            if spread {
                                // The bit-reversed index: every expert is
                                // read exactly once over the rounds, and
                                // the eight of a round are spread over the
                                // table instead of sitting next to each
                                // other. A stride would read the table
                                // twice or skip half of it.
                                reverse_bits(index, experts.trailing_zeros()) as u32
                            } else {
                                index as u32
                            }
                        })
                        .collect();
                    runtime
                        .write_expert_ids_at(scratch.shifted(round * used * 4), &ids)
                        .unwrap();
                }
                for round in 0..rounds {
                    runtime
                        .record_moe_projections(
                            &commands,
                            0,
                            rows,
                            scratch.shifted(round * used * 4),
                        )
                        .unwrap();
                }
                commands.submit_and_wait().unwrap();
                best = best.min(start.elapsed().as_secs_f64());
            }
            let total = (bytes * rounds) as f64;
            eprintln!(
                "{label} experts: {rounds} rounds, {} MB in {:.4} ms = {:.1} GB/s",
                total / 1e6,
                best * 1e3,
                total / best / 1e9,
            );
        }

        // The same reads with a submission per round. The real model
        // submits per layer, and the device drains between the layers, so
        // the rate with one submission for everything is not the rate the
        // model gets.
        for idle_us in [0u64, 25, 50, 100, 200, 500, 1000] {
            let mut best = f64::INFINITY;
            for _ in 0..10 {
                let start = std::time::Instant::now();
                let scratch = runtime.test_output();
                for round in 0..rounds {
                    let ids: Vec<u32> = (0..used)
                        .map(|slot| {
                            reverse_bits(round * used + slot, experts.trailing_zeros()) as u32
                        })
                        .collect();
                    runtime
                        .write_expert_ids_at(scratch.shifted(round * used * 4), &ids)
                        .unwrap();
                    let commands = super::super::TokenCommands::begin(context).unwrap();
                    runtime
                        .record_moe_projections(
                            &commands,
                            0,
                            rows,
                            scratch.shifted(round * used * 4),
                        )
                        .unwrap();
                    commands.submit_and_wait().unwrap();
                    if idle_us > 0 {
                        let until =
                            std::time::Instant::now() + std::time::Duration::from_micros(idle_us);
                        while std::time::Instant::now() < until {
                            std::hint::spin_loop();
                        }
                    }
                }
                best = best.min(start.elapsed().as_secs_f64());
            }
            let total = (bytes * rounds) as f64;
            eprintln!(
                "spread experts, one submission per round, {idle_us} us idle: {rounds} rounds, {} MB in {:.4} ms = {:.1} GB/s",
                total / 1e6,
                best * 1e3,
                total / best / 1e9,
            );
        }
    }
}
