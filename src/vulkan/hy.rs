//! Vulkan resident session for the `hy_v3` decoder (Hy-MT3-30B-A3B).
//!
//! `hy_v3` is a plain transformer: every one of the 48 layers is an
//! attention layer with Q/K RMSNorm + NeoX RoPE, and the FFN half is either
//! a dense SwiGLU (the leading layer of the 30B) or a mixture-of-experts
//! block. The MoE routing is the Nemotron-3 Nano one — a sigmoid router
//! with a selection bias that only takes part in the *ranking*, unbiased
//! probabilities as the weights, weight normalisation, a routing scale and
//! a shared expert that is added without a gate — so the device path
//! reuses `nemotron_moe_route`/`nemotron_moe_reduce` and the
//! selected-expert matmul kernels, exactly like `nemotron_h.rs`.
//!
//! All layers run on the device. The attention KV cache stays F32 in the
//! arena (`kv_write_f32` + the F32 score/softmax/value shaders, the same
//! chain the Nemotron-H 30B-A3B uses); the host keeps its own shadow cache
//! and receives the chunk's K/V through the delta regions, so a CPU retry
//! after a device failure sees a clean state.
//!
//! The experts of one MoE layer live in the arena as *one* buffer per
//! matrix: the kernel reads the expert the routing chose from the arena
//! and offsets the weight by one expert matrix. The Q4_K/Q6_K expert
//! kernels gained that addressing for this session.
//!
//! The embedding lookup, the final output norm and the vocabulary
//! projection deliberately stay on the CPU: `HySession::forward` does them
//! once per chunk either way, and keeping them host-side leaves the device
//! and CPU paths bit-comparable at the decoder boundary.

use crate::compute::state::TokenCommitState;
use crate::models::hy_simulmt::weights::{ExpertTensor, HyDecoder, HyFfn, HyLayer};
use crate::models::hy_simulmt::HyConfig;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{
    fill_rope_coefficients, row_dispatch, ArenaRegion, ExpertSelection, GpuMatmulSpec,
    GpuWeightFormat, GpuWeightLayout, OperatorBindings, Qwen3Ops, RopeLayout, TokenCommands,
};
use crate::vulkan::{GpuBuffer, VulkanContext, VulkanError};

/// Bindings for one attention half (Q/K/V/O projections plus the packed
/// Q/K norm weights).
#[derive(Clone, Copy)]
struct AttentionBindings {
    q: OperatorBindings,
    k: OperatorBindings,
    v: OperatorBindings,
    /// Q/K RMSNorm weights packed as `[q_norm, k_norm]`.
    qk_norm: OperatorBindings,
    output: OperatorBindings,
}

/// Bindings for one dense-SwiGLU FFN.
#[derive(Clone, Copy)]
struct DenseFfnBindings {
    gate: OperatorBindings,
    up: OperatorBindings,
    down: OperatorBindings,
}

/// Bindings for one mixture-of-experts FFN.
///
/// The routed experts of each matrix are bound as one whole 3-D tensor;
/// the kernel offsets the weight by the expert the routing chose, which
/// keeps the layer at one descriptor set per matrix instead of 128.
#[derive(Clone, Copy)]
struct MoeBindings {
    router: OperatorBindings,
    gate_exps: OperatorBindings,
    up_exps: OperatorBindings,
    down_exps: OperatorBindings,
    shexp_gate: OperatorBindings,
    shexp_up: OperatorBindings,
    shexp_down: OperatorBindings,
}

enum FfnBindings {
    Dense(DenseFfnBindings),
    Moe(MoeBindings),
}

struct HyLayerBindings {
    norm: OperatorBindings,
    ffn_norm: OperatorBindings,
    attention: AttentionBindings,
    ffn: FfnBindings,
}

/// The arena layout of one `hy_v3` resident session.
struct HyArenaLayout {
    x: ArenaRegion,
    normed: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    attn: ArenaRegion,
    projection: ArenaRegion,
    /// The dense-FFN gate/up activations, `rows * n_ff` floats (the dense
    /// FFN exists only on the leading layer; the region stays there).
    gate: ArenaRegion,
    up: ArenaRegion,
    down: ArenaRegion,
    rope: ArenaRegion,
    scores: ArenaRegion,
    q8: ArenaRegion,
    q8_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    kv_k: ArenaRegion,
    kv_v: ArenaRegion,
    kv_delta_k: ArenaRegion,
    kv_delta_v: ArenaRegion,
    router_logits: ArenaRegion,
    router_probs: ArenaRegion,
    /// The ranking scores, `probs + exp_probs_b.bias`, `rows * n_expert`
    /// floats.
    router_selection: ArenaRegion,
    expert_ids: ArenaRegion,
    expert_weights: ArenaRegion,
    /// The routed gate activations, `rows * n_expert_used * n_ff_exp`
    /// floats, laid out `[row][slot][n_ff_exp]`.
    expert_gate: ArenaRegion,
    /// The routed up activations, same layout as `expert_gate`.
    expert_up: ArenaRegion,
    /// The routed expert outputs, `rows * n_expert_used * n_embd` floats,
    /// laid out `[row][slot][n_embd]`.
    expert_down: ArenaRegion,
    shared_gate: ArenaRegion,
    shared_up: ArenaRegion,
    shared_down: ArenaRegion,
    /// The per-layer router selection bias, `exp_probs_b`: one region of
    /// `n_expert` floats per MoE layer, written once at build time.
    moe_bias: Vec<ArenaRegion>,
    total_size: usize,
}

fn product(label: &str, values: &[usize]) -> Result<usize, VulkanError> {
    values.iter().try_fold(1usize, |product, &value| {
        product.checked_mul(value).ok_or_else(|| {
            VulkanError::UnsupportedShape(format!("hy_v3 {label} size overflows usize"))
        })
    })
}

fn f32_region(cursor: &mut usize, elements: usize) -> Result<ArenaRegion, VulkanError> {
    let bytes = elements.checked_mul(4).ok_or(VulkanError::OutOfMemory)?;
    region(cursor, bytes)
}

fn region(cursor: &mut usize, size: usize) -> Result<ArenaRegion, VulkanError> {
    let offset = cursor
        .checked_add(15)
        .map(|value| value & !15)
        .ok_or(VulkanError::OutOfMemory)?;
    *cursor = offset.checked_add(size).ok_or(VulkanError::OutOfMemory)?;
    Ok(ArenaRegion { offset, size })
}

impl HyArenaLayout {
    fn new(config: &HyConfig, capacity: usize, rows: usize) -> Result<Self, VulkanError> {
        let n_embd = config.n_embd;
        let n_head = config.n_head;
        let n_head_kv = config.n_head_kv;
        let head_dim_k = config.n_embd_head_k;
        let head_dim_v = config.n_embd_head_v;
        let n_attn_q = n_head * head_dim_k;
        let n_attn_kv = n_head_kv * head_dim_k;
        // The device and the CPU shadow cache both lay K/V rows out at
        // the K width (`n_head_kv * n_embd_head_k`): the CPU decoder
        // allocates the whole cache with `n_embd_head_k`, so the value
        // stride matches even when `n_embd_head_v` differs.
        let n_ff = config.n_ff;
        let moe = &config.moe;
        if [
            n_embd,
            config.n_layer,
            n_head,
            n_head_kv,
            head_dim_k,
            head_dim_v,
            n_ff,
            moe.expert_count,
            moe.expert_used_count,
            moe.expert_ffn,
            moe.shared_expert_ffn,
            config.vocab,
            capacity,
            rows,
        ]
        .contains(&0)
            || !n_head.is_multiple_of(n_head_kv)
            || head_dim_k % 2 != 0
        {
            return Err(VulkanError::UnsupportedShape(
                "invalid hy_v3 Vulkan arena dimensions".into(),
            ));
        }
        // The quantised activation scratch has to hold the widest
        // quantised input of the model: the projections, the dense FFN,
        // the shared expert and the routed expert down projections.
        let quant_len = n_embd
            .max(n_ff)
            .max(n_attn_q)
            .max(n_attn_kv)
            .max(moe.expert_ffn)
            .max(moe.shared_expert_ffn);
        let kv_cache = product("KV cache", &[config.n_layer, capacity, n_attn_kv])?;
        let kv_delta = product("KV delta", &[config.n_layer, rows, n_attn_kv])?;
        let mut cursor = 0usize;
        let mut row_region =
            |width| f32_region(&mut cursor, product("row buffer", &[rows, width])?);
        let x = row_region(n_embd)?;
        let normed = row_region(n_embd)?;
        let q = row_region(n_attn_q)?;
        let k = row_region(n_attn_kv)?;
        let v = row_region(n_attn_kv)?;
        let attn = row_region(n_attn_q)?;
        let projection = row_region(n_embd)?;
        let gate = row_region(n_ff)?;
        let up = row_region(n_ff)?;
        let down = row_region(n_embd)?;
        let rope = row_region(head_dim_k)?;
        let router_logits = row_region(moe.expert_count)?;
        let router_probs = row_region(moe.expert_count)?;
        let router_selection = row_region(moe.expert_count)?;
        let expert_ids = row_region(moe.expert_used_count)?;
        let expert_weights = row_region(moe.expert_used_count)?;
        let expert_gate = row_region(product(
            "expert gate",
            &[moe.expert_used_count, moe.expert_ffn],
        )?)?;
        let expert_up = row_region(product(
            "expert up",
            &[moe.expert_used_count, moe.expert_ffn],
        )?)?;
        let expert_down = row_region(product("expert down", &[moe.expert_used_count, n_embd])?)?;
        let shared_gate = row_region(moe.shared_expert_ffn)?;
        let shared_up = row_region(moe.shared_expert_ffn)?;
        let shared_down = row_region(n_embd)?;
        let scores = f32_region(
            &mut cursor,
            product("attention scores", &[rows, n_head, capacity])?,
        )?;
        let quant_rows = product("quantised rows", &[rows, quant_len.div_ceil(4) * 4])?;
        let q8 = region(&mut cursor, quant_rows)?;
        let q8_scales = f32_region(
            &mut cursor,
            product("Q8 scales", &[rows, quant_len.div_ceil(32)])?,
        )?;
        let q4_1_input_sums = f32_region(
            &mut cursor,
            product("Q4 sums", &[rows, quant_len.div_ceil(32)])?,
        )?;
        let q8k = region(&mut cursor, quant_rows)?;
        let q8k_scales = f32_region(
            &mut cursor,
            product("Q8K scales", &[rows, quant_len.div_ceil(256)])?,
        )?;
        let kv_k = f32_region(&mut cursor, kv_cache)?;
        let kv_v = f32_region(&mut cursor, kv_cache)?;
        let kv_delta_k = f32_region(&mut cursor, kv_delta)?;
        let kv_delta_v = f32_region(&mut cursor, kv_delta)?;
        // The router selection bias is a per-layer constant, so it lives
        // in the arena and is written once at build time. One region per
        // layer keeps the slot mapping trivial; the dense layers' regions
        // just stay unused (a few KiB).
        let moe_bias = (0..config.n_layer)
            .map(|_| f32_region(&mut cursor, moe.expert_count))
            .collect::<Result<Vec<_>, VulkanError>>()?;
        Ok(Self {
            x,
            normed,
            q,
            k,
            v,
            attn,
            projection,
            gate,
            up,
            down,
            rope,
            scores,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            kv_k,
            kv_v,
            kv_delta_k,
            kv_delta_v,
            router_logits,
            router_probs,
            router_selection,
            expert_ids,
            expert_weights,
            expert_gate,
            expert_up,
            expert_down,
            shared_gate,
            shared_up,
            shared_down,
            moe_bias,
            total_size: cursor,
        })
    }
}

fn check_device_eligibility(shader_float16: bool) -> Result<(), String> {
    if !shader_float16 {
        return Err("device lacks shaderFloat16".into());
    }
    Ok(())
}

/// Whether a weight format has a device kernel that can read the expert
/// the routing chose.
///
/// **Narrower than the shared gate** in `record_selected_weight_matmul_rows`:
/// that one also accepts `F16 | BF16` and lets the weight-only mode bypass the
/// whitelist entirely, while this one stops at `F32`. The model-level gate is
/// deliberately the stricter of the two — an extra check is never a hole —
/// but the two are no longer the same list, so do not read this as a mirror.
fn check_expert_format(value: crate::core::tensor::GGMLType, label: &str) -> Result<(), String> {
    let format = GpuWeightFormat::from_ggml_type(value).map_err(|error| error.to_string())?;
    if !matches!(
        format,
        GpuWeightFormat::Q8_0
            | GpuWeightFormat::Q5_0
            | GpuWeightFormat::Q5_1
            | GpuWeightFormat::Q4_K
            | GpuWeightFormat::Q6_K
            | GpuWeightFormat::F32
    ) {
        return Err(format!("{label}: {value:?} has no device expert kernel"));
    }
    Ok(())
}

fn check_eligibility(config: &HyConfig, model: &HyDecoder) -> Result<(), String> {
    if model.layers.len() != config.n_layer {
        return Err("layer count mismatch".into());
    }
    for (layer_index, layer) in model.layers.iter().enumerate() {
        for weight in [&layer.q, &layer.k, &layer.v, &layer.out] {
            GpuWeightFormat::from_ggml_type(weight.ggml_type).map_err(|error| error.to_string())?;
        }
        if layer.q_norm.len() != config.n_embd_head_k
            || layer.k_norm.len() != config.n_embd_head_k
            || layer.attn_norm.len() != config.n_embd
            || layer.ffn_norm.len() != config.n_embd
        {
            return Err(format!(
                "layer {layer_index} norm width disagrees with config"
            ));
        }
        match &layer.ffn {
            HyFfn::Dense(expert) => {
                for (name, weight) in [
                    ("gate", &expert.gate),
                    ("up", &expert.up),
                    ("down", &expert.down),
                ] {
                    GpuWeightFormat::from_ggml_type(weight.ggml_type).map_err(|error| {
                        format!("layer {layer_index} dense FFN {name}: {error}")
                    })?;
                }
            }
            HyFfn::Moe(moe) => {
                check_expert_format(moe.gate_exps.ggml_type, "MoE expert gate")?;
                check_expert_format(moe.up_exps.ggml_type, "MoE expert up")?;
                check_expert_format(moe.down_exps.ggml_type, "MoE expert down")?;
                for (name, tensor) in [
                    ("gate", &moe.gate_exps),
                    ("up", &moe.up_exps),
                    ("down", &moe.down_exps),
                ] {
                    let (n_in, n_out) = match name {
                        "gate" | "up" => (config.n_embd, config.moe.expert_ffn),
                        _ => (config.moe.expert_ffn, config.n_embd),
                    };
                    let (block, size) = tensor.ggml_type.type_traits();
                    let expected = n_in
                        .checked_div(block)
                        .and_then(|n| n.checked_mul(n_out))
                        .and_then(|n| n.checked_mul(size))
                        .and_then(|n| n.checked_mul(config.moe.expert_count));
                    if expected != Some(tensor.bytes.len()) {
                        return Err(format!(
                            "layer {layer_index} MoE {name} tensor has {} bytes, expected {}",
                            tensor.bytes.len(),
                            expected.unwrap_or(0)
                        ));
                    }
                    if !n_in.is_multiple_of(block) {
                        return Err(format!(
                            "layer {layer_index} MoE {name} width {n_in} is not a multiple of \
                             the block size {block}"
                        ));
                    }
                }
                if moe.router.len() != config.moe.expert_count * config.n_embd
                    || moe.bias.len() != config.moe.expert_count
                {
                    return Err(format!(
                        "layer {layer_index} router/bias dimensions disagree"
                    ));
                }
                for (name, weight) in [
                    ("shared gate", &moe.shared.gate),
                    ("shared up", &moe.shared.up),
                    ("shared down", &moe.shared.down),
                ] {
                    GpuWeightFormat::from_ggml_type(weight.ggml_type)
                        .map_err(|error| format!("layer {layer_index} {name}: {error}"))?;
                }
            }
        }
    }
    Ok(())
}

fn upload_weight(
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
    label: &str,
) -> Result<(GpuBuffer, GpuMatmulSpec, GpuWeightLayout), VulkanError> {
    let format = GpuMatmulSpec::prepared(weight)?;
    let bytes = weight.kernel.weight_bytes().ok_or_else(|| {
        VulkanError::UnsupportedShape(format!(
            "{label} does not expose {:?} storage bytes",
            weight.ggml_type
        ))
    })?;
    let layout = format.format.device_layout(buffers.context());
    let buffer = if layout == GpuWeightLayout::Transposed {
        let (n_in, n_out) = (weight.n_in, weight.n_out);
        let size = crate::vulkan::q8_layout::transposed_size(n_in, n_out);
        buffers.upload_filled(size, |packed| {
            crate::vulkan::q8_layout::transpose_q8_0_weight_into(packed, bytes, n_in, n_out);
        })?
    } else {
        buffers.upload(bytes)?
    };
    Ok((buffer, format, layout))
}

fn bind_weight(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
    label: &str,
) -> Result<OperatorBindings, VulkanError> {
    let (buffer, format, layout) = upload_weight(buffers, weight, label)?;
    ops.bind_weight_buffers_mode_layout(
        std::slice::from_ref(&buffer),
        std::slice::from_ref(&format.format),
        format.mode,
        layout,
    )
}

/// Bind a whole 3-D expert tensor as a single buffer.
fn bind_expert_tensor(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    tensor: &ExpertTensor,
) -> Result<OperatorBindings, VulkanError> {
    let format = GpuWeightFormat::from_ggml_type(tensor.ggml_type)?;
    let buffer = buffers.upload(tensor.bytes)?;
    let size = u64::try_from(tensor.bytes.len()).map_err(|_| VulkanError::OutOfMemory)?;
    ops.bind_weight_ranges(&[(buffer, 0, size)], &[format])
}

/// The chunk result of one device pass: the last hidden row (the CPU path
/// returns the same from its chunk loop) plus the K/V delta the host
/// shadow cache still has to commit.
pub(crate) struct HyChunkResult<'a> {
    pub(crate) hidden: &'a [f32],
    pub(crate) k_delta: &'a [f32],
    pub(crate) v_delta: &'a [f32],
}

pub(crate) struct HyVulkanSession {
    context: &'static VulkanContext,
    ops: Qwen3Ops<'static>,
    _buffers: UploadedBuffers,
    layers: Vec<HyLayerBindings>,
    layout: HyArenaLayout,
    config: HyConfig,
    /// The number of MoE layers seen so far; layer `i`'s bias region is
    /// `moe_bias[moe_slot[i]]`, recorded at build time.
    moe_slots: Vec<Option<usize>>,
    pub(crate) capacity: usize,
    max_rows: usize,
    commit_state: TokenCommitState,
    rope: Vec<f32>,
    hidden: Vec<f32>,
    k_delta: Vec<f32>,
    v_delta: Vec<f32>,
}

impl HyVulkanSession {
    /// Build the session. `None` means the model is not device-eligible
    /// and the CPU path should run instead.
    pub(crate) fn try_new(
        model: &HyDecoder,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
    ) -> Result<Option<Self>, VulkanError> {
        let config = model.config.clone();
        if let Err(reason) = check_device_eligibility(context.supports_shader_float16())
            .and_then(|()| check_eligibility(&config, model))
        {
            eprintln!("[GPU] hy_v3 Vulkan unavailable: {reason}. Falling back to CPU.");
            return Ok(None);
        }
        // The routing shader accumulates the normalisation sum in f64.
        if !context.shader_float64 {
            eprintln!(
                "[GPU] hy_v3 Vulkan unavailable: device lacks shaderFloat64. Falling back to CPU."
            );
            return Ok(None);
        }
        let layout = HyArenaLayout::new(&config, capacity, max_rows)?;
        // One descriptor set per operator binding. The worst layer is a
        // MoE one and needs 14: norm, FFN norm, Q, K, V, QK norm, the
        // attention output, the router, the three routed-expert tensors
        // and the shared expert's three matrices. A dense FFN layer needs
        // 10, so the flat per-layer worst case sizes the pool with the
        // arena's own binding and a little headroom in the base.
        let descriptor_capacity = config
            .n_layer
            .checked_mul(14)
            .and_then(|count| count.checked_add(3))
            .ok_or(VulkanError::OutOfMemory)?;
        let mut ops =
            Qwen3Ops::new_device_local_with_size(context, layout.total_size, descriptor_capacity)?;
        let mut buffers = UploadedBuffers::new(context);
        let mut layers = Vec::with_capacity(config.n_layer);
        let mut moe_slots: Vec<Option<usize>> = vec![None; config.n_layer];
        let mut moe_slot = 0usize;
        for (layer_index, layer) in model.layers.iter().enumerate() {
            layers.push(Self::bind_layer(
                &mut ops,
                &mut buffers,
                layer,
                layer_index,
                &layout,
                &mut moe_slots,
                &mut moe_slot,
                &config,
            )?);
        }
        let head_dim = config.n_embd_head_k;
        let kv_count = config.n_head_kv * head_dim;
        let delta_count = config
            .n_layer
            .checked_mul(max_rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        let hidden_len = config.n_embd;
        let rope_len = head_dim
            .checked_mul(max_rows)
            .ok_or(VulkanError::OutOfMemory)?;
        Ok(Some(Self {
            context,
            ops,
            _buffers: buffers,
            layers,
            layout,
            config,
            moe_slots,
            capacity,
            max_rows,
            commit_state: TokenCommitState::new(0, capacity),
            rope: vec![0.0; rope_len],
            hidden: vec![0.0; hidden_len],
            k_delta: vec![0.0; delta_count],
            v_delta: vec![0.0; delta_count],
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_layer(
        ops: &mut Qwen3Ops<'_>,
        buffers: &mut UploadedBuffers,
        layer: &HyLayer,
        layer_index: usize,
        layout: &HyArenaLayout,
        moe_slots: &mut [Option<usize>],
        moe_slot: &mut usize,
        config: &HyConfig,
    ) -> Result<HyLayerBindings, VulkanError> {
        let norm_buffer = buffers.upload_f32(&layer.attn_norm)?;
        let norm = ops.bind_buffers(&[norm_buffer])?;
        let ffn_norm_buffer = buffers.upload_f32(&layer.ffn_norm)?;
        let ffn_norm = ops.bind_buffers(&[ffn_norm_buffer])?;
        // Q/K/V are separate single-weight matmuls: the three widths
        // differ (4096/512/512 on the 30B), so the split keeps every
        // output on the plain one-weight path.
        let q = bind_weight(ops, buffers, &layer.q, "hy_v3 Q")?;
        let k = bind_weight(ops, buffers, &layer.k, "hy_v3 K")?;
        let v = bind_weight(ops, buffers, &layer.v, "hy_v3 V")?;
        let q_norm_buffer = buffers.upload_f32(&layer.q_norm)?;
        let k_norm_buffer = buffers.upload_f32(&layer.k_norm)?;
        let qk_norm = ops.bind_buffers(&[q_norm_buffer, k_norm_buffer])?;
        let output = bind_weight(ops, buffers, &layer.out, "hy_v3 attention output")?;
        let ffn = match &layer.ffn {
            HyFfn::Dense(expert) => FfnBindings::Dense(DenseFfnBindings {
                gate: bind_weight(ops, buffers, &expert.gate, "hy_v3 dense gate")?,
                up: bind_weight(ops, buffers, &expert.up, "hy_v3 dense up")?,
                down: bind_weight(ops, buffers, &expert.down, "hy_v3 dense down")?,
            }),
            HyFfn::Moe(moe) => {
                // The router is a plain F32 matrix; the selection bias is
                // a per-layer constant written into the arena once.
                let router = Weight::from_quantized(QuantizedTensor::F32 {
                    data: moe.router.clone(),
                    n_in: config.n_embd,
                    n_out: config.moe.expert_count,
                });
                let router = bind_weight(ops, buffers, &router, "hy_v3 MoE router")?;
                let bias = layout.moe_bias.get(*moe_slot).copied().ok_or_else(|| {
                    VulkanError::UnsupportedShape("hy_v3 MoE layer without a bias region".into())
                })?;
                ops.write_f32(bias, &moe.bias)?;
                moe_slots[layer_index] = Some(*moe_slot);
                *moe_slot += 1;
                FfnBindings::Moe(MoeBindings {
                    router,
                    gate_exps: bind_expert_tensor(ops, buffers, &moe.gate_exps)?,
                    up_exps: bind_expert_tensor(ops, buffers, &moe.up_exps)?,
                    down_exps: bind_expert_tensor(ops, buffers, &moe.down_exps)?,
                    shexp_gate: bind_weight(
                        ops,
                        buffers,
                        &moe.shared.gate,
                        "hy_v3 shared expert gate",
                    )?,
                    shexp_up: bind_weight(ops, buffers, &moe.shared.up, "hy_v3 shared expert up")?,
                    shexp_down: bind_weight(
                        ops,
                        buffers,
                        &moe.shared.down,
                        "hy_v3 shared expert down",
                    )?,
                })
            }
        };
        Ok(HyLayerBindings {
            norm,
            ffn_norm,
            attention: AttentionBindings {
                q,
                k,
                v,
                qk_norm,
                output,
            },
            ffn,
        })
    }

    /// Run every layer over the given hidden-state rows and return the
    /// last row plus the K/V delta. The caller commits the sequence state
    /// (`commit_token`) after copying the delta into its shadow cache, or
    /// aborts (`abort_token`) to rewind.
    pub(crate) fn forward_chunk<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        rows: usize,
    ) -> Result<HyChunkResult<'a>, VulkanError> {
        if let Err(error) = self.commit_state.begin(base_position, rows) {
            self.commit_state.abort();
            return Err(VulkanError::UnsupportedShape(error));
        }
        if let Err(error) = self.forward_chunk_inner(input, base_position, rows) {
            self.commit_state.abort();
            return Err(error);
        }
        let kv_count = self.config.n_head_kv * self.config.n_embd_head_k;
        let count = self
            .config
            .n_layer
            .checked_mul(rows)
            .and_then(|count| count.checked_mul(kv_count))
            .ok_or(VulkanError::OutOfMemory)?;
        Ok(HyChunkResult {
            hidden: &self.hidden,
            k_delta: &self.k_delta[..count],
            v_delta: &self.v_delta[..count],
        })
    }

    fn forward_chunk_inner(
        &mut self,
        input: &[f32],
        base_position: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let input_count = rows
            .checked_mul(config.n_embd)
            .ok_or(VulkanError::OutOfMemory)?;
        if input.len() != input_count
            || rows == 0
            || rows > self.max_rows
            || input.iter().any(|value| !value.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid hy_v3 chunk input={} rows={rows}/{}",
                input.len(),
                self.max_rows
            )));
        }
        // Acquire the shared submission guard before touching mapped arena bytes.
        let mut commands = TokenCommands::begin(self.context)?;
        self.ops.write_f32(self.layout.x, input)?;
        for row in 0..rows {
            let slot = base_position + row;
            let coefficients =
                &mut self.rope[row * config.n_embd_head_k..(row + 1) * config.n_embd_head_k];
            fill_rope_coefficients(coefficients, slot, config.freq_base, RopeLayout::Neox);
        }
        self.ops
            .write_f32(self.layout.rope, &self.rope[..rows * config.n_embd_head_k])?;
        for (layer_index, bindings) in self.layers.iter().enumerate() {
            self.record_layer(&commands, bindings, layer_index, base_position, rows)?;
        }
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        // The last hidden row feeds the CPU-side output norm and
        // vocabulary projection.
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
        self.hidden
            .copy_from_slice(self.ops.read_f32(last, config.n_embd)?);
        let kv_count = config.n_head_kv * config.n_embd_head_k;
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
            .chain(self.hidden.iter())
            .any(|value| !value.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(
                "hy_v3 Vulkan chunk produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    fn record_layer(
        &self,
        commands: &TokenCommands<'_>,
        bindings: &HyLayerBindings,
        layer_index: usize,
        base_position: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let n_embd = config.n_embd;
        let n_attn_q = config.n_head * config.n_embd_head_k;
        let n_attn_kv = config.n_head_kv * config.n_embd_head_k;
        self.ops.record_rms_norm_rows(
            commands,
            bindings.norm,
            self.layout.x,
            self.layout.normed,
            n_embd,
            config.eps,
            rows,
            n_embd,
            n_embd,
        )?;
        // Q/K/V projections. The V matrix's output width is the K width on
        // this trunk (`attn_v` is loaded `[n_embd, n_head_kv *
        // n_embd_head_k]`, see `weights.rs`), so both KV rows share the
        // same stride.
        for (binding, region, n_out) in [
            (bindings.attention.q, self.layout.q, n_attn_q),
            (bindings.attention.k, self.layout.k, n_attn_kv),
            (bindings.attention.v, self.layout.v, n_attn_kv),
        ] {
            self.ops.record_weight_matmul_rows(
                commands,
                binding,
                self.layout.normed,
                self.layout.q8,
                self.layout.q8_scales,
                self.layout.q4_1_input_sums,
                self.layout.q8k,
                self.layout.q8k_scales,
                &[(region, n_out, n_out * 4)],
                n_embd,
                rows,
                n_embd,
            )?;
        }
        // Q/K RMSNorm + NeoX RoPE. `hy_v3` always ships both norm weights.
        self.ops.record_qk_norm_rope_rows(
            commands,
            bindings.attention.qk_norm,
            self.layout.q,
            self.layout.k,
            config.n_head,
            config.n_head_kv,
            config.n_embd_head_k,
            self.layout.rope,
            config.eps,
            true,
            true,
            rows,
        )?;
        // The KV cache keeps F32: the CPU path's default cache is F32, and
        // the shadow is fed through the delta either way.
        self.ops.record_kv_write_rows_f32(
            commands,
            self.layout.k,
            self.layout.v,
            self.layout.kv_k,
            self.layout.kv_v,
            self.layout.kv_delta_k,
            self.layout.kv_delta_v,
            layer_index,
            base_position,
            config.n_layer,
            self.capacity,
            n_attn_kv,
            rows,
            n_attn_kv,
            false,
        )?;
        self.ops.record_attention_scores_f32_rows(
            commands,
            self.layout.q,
            self.layout.kv_k,
            self.layout.scores,
            layer_index,
            config.n_layer,
            base_position,
            self.capacity,
            config.n_head,
            config.n_head_kv,
            config.n_embd_head_k,
            rows,
        )?;
        self.ops.record_softmax_f32_rows(
            commands,
            self.layout.scores,
            config.n_head,
            base_position,
            rows,
            false,
        )?;
        self.ops.record_attention_values_f32_kv_rows(
            commands,
            self.layout.scores,
            self.layout.kv_v,
            self.layout.attn,
            layer_index,
            config.n_layer,
            base_position,
            self.capacity,
            config.n_head,
            config.n_head_kv,
            config.n_embd_head_k,
            rows,
            false,
        )?;
        self.ops.record_weight_matmul_rows(
            commands,
            bindings.attention.output,
            self.layout.attn,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.projection, n_embd, n_embd * 4)],
            n_attn_q,
            rows,
            n_attn_q,
        )?;
        self.ops.record_add_rows(
            commands,
            self.layout.x,
            self.layout.projection,
            n_embd,
            rows,
        )?;
        // The FFN half.
        self.ops.record_rms_norm_rows(
            commands,
            bindings.ffn_norm,
            self.layout.x,
            self.layout.normed,
            n_embd,
            config.eps,
            rows,
            n_embd,
            n_embd,
        )?;
        match &bindings.ffn {
            FfnBindings::Dense(ffn) => self.record_dense_ffn(commands, ffn, rows)?,
            FfnBindings::Moe(moe) => self.record_moe(commands, moe, layer_index, rows)?,
        }
        Ok(())
    }

    fn record_dense_ffn(
        &self,
        commands: &TokenCommands<'_>,
        ffn: &DenseFfnBindings,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let n_embd = config.n_embd;
        let n_ff = config.n_ff;
        self.ops.record_weight_matmul_rows(
            commands,
            ffn.gate,
            self.layout.normed,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.gate, n_ff, n_ff * 4)],
            n_embd,
            rows,
            n_embd,
        )?;
        self.ops.record_weight_matmul_rows(
            commands,
            ffn.up,
            self.layout.normed,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.up, n_ff, n_ff * 4)],
            n_embd,
            rows,
            n_embd,
        )?;
        // The CPU path uses the approximate SiLU everywhere
        // (`silu_mul_approx_inplace`), so the device matches it.
        self.ops.record_silu_mul_rows_into(
            commands,
            self.layout.gate,
            self.layout.up,
            self.layout.up,
            n_ff,
            rows,
            true,
        )?;
        self.ops.record_weight_matmul_rows(
            commands,
            ffn.down,
            self.layout.up,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.down, n_embd, n_embd * 4)],
            n_ff,
            rows,
            n_ff,
        )?;
        self.ops
            .record_add_rows(commands, self.layout.x, self.layout.down, n_embd, rows)?;
        Ok(())
    }

    fn record_moe(
        &self,
        commands: &TokenCommands<'_>,
        moe: &MoeBindings,
        layer_index: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let moe_cfg = &config.moe;
        let n_embd = config.n_embd;
        let n_expert = moe_cfg.expert_count;
        let used = moe_cfg.expert_used_count;
        let n_ff_exp = moe_cfg.expert_ffn;
        let n_ff_shexp = moe_cfg.shared_expert_ffn;
        // The router: F32 `[n_embd, n_expert]`.
        self.ops.record_weight_matmul_rows(
            commands,
            moe.router,
            self.layout.normed,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.router_logits, n_expert, n_expert * 4)],
            n_embd,
            rows,
            n_embd,
        )?;
        // The routing, entirely on the device. The semantics are the
        // Nemotron-3 Nano ones: sigmoid probabilities, the bias only
        // ranks, the unbiased probability is the weight, normalised and
        // scaled.
        let slot = self.moe_slots[layer_index].ok_or_else(|| {
            VulkanError::UnsupportedShape("hy_v3 MoE layer has no arena slot".into())
        })?;
        self.ops.record_nemotron_moe_route(
            commands,
            self.layout.router_logits,
            self.layout.router_probs,
            self.layout.router_selection,
            self.layout.expert_ids,
            self.layout.expert_weights,
            self.layout.moe_bias[slot],
            n_expert,
            used,
            moe_cfg.scale,
            moe_cfg.normalize_weights,
            rows,
        )?;
        // The routed gate/up projections. One dispatch per slot, each
        // covering every row: the kernel reads the expert the routing
        // chose for that row and offsets the weight by one expert matrix.
        for expert_slot in 0..used {
            let gate_output = self.layout.expert_gate.shifted(expert_slot * n_ff_exp * 4);
            self.ops.record_selected_weight_matmul_rows(
                commands,
                moe.gate_exps,
                self.layout.normed,
                self.layout.q8,
                self.layout.q8_scales,
                self.layout.q4_1_input_sums,
                self.layout.q8k,
                self.layout.q8k_scales,
                &[(gate_output, n_ff_exp, used * n_ff_exp * 4)],
                n_embd,
                rows,
                n_embd,
                Some(ExpertSelection {
                    ids: self.layout.expert_ids,
                    count: n_expert,
                    used,
                    slot: expert_slot,
                }),
            )?;
            let up_output = self.layout.expert_up.shifted(expert_slot * n_ff_exp * 4);
            self.ops.record_selected_weight_matmul_rows(
                commands,
                moe.up_exps,
                self.layout.normed,
                self.layout.q8,
                self.layout.q8_scales,
                self.layout.q4_1_input_sums,
                self.layout.q8k,
                self.layout.q8k_scales,
                &[(up_output, n_ff_exp, used * n_ff_exp * 4)],
                n_embd,
                rows,
                n_embd,
                Some(ExpertSelection {
                    ids: self.layout.expert_ids,
                    count: n_expert,
                    used,
                    slot: expert_slot,
                }),
            )?;
        }
        // SiLU(gate) * up over the whole `[row][slot][n_ff_exp]` layout.
        self.ops.record_silu_mul_rows_into(
            commands,
            self.layout.expert_gate,
            self.layout.expert_up,
            self.layout.expert_up,
            used * n_ff_exp,
            rows,
            true,
        )?;
        // The routed down projections read the activations of their own
        // slot, so the input region starts at that slot's offset and the
        // row stride stays the width of a whole row.
        for expert_slot in 0..used {
            let input = self.layout.expert_up.shifted(expert_slot * n_ff_exp * 4);
            let output = self.layout.expert_down.shifted(expert_slot * n_embd * 4);
            self.ops.record_selected_weight_matmul_rows(
                commands,
                moe.down_exps,
                input,
                self.layout.q8,
                self.layout.q8_scales,
                self.layout.q4_1_input_sums,
                self.layout.q8k,
                self.layout.q8k_scales,
                &[(output, n_embd, used * n_embd * 4)],
                n_ff_exp,
                rows,
                used * n_ff_exp,
                Some(ExpertSelection {
                    ids: self.layout.expert_ids,
                    count: n_expert,
                    used,
                    slot: expert_slot,
                }),
            )?;
        }
        // The shared expert: an ordinary SwiGLU over the whole row, no
        // routing, no gate.
        self.ops.record_weight_matmul_rows(
            commands,
            moe.shexp_gate,
            self.layout.normed,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.shared_gate, n_ff_shexp, n_ff_shexp * 4)],
            n_embd,
            rows,
            n_embd,
        )?;
        self.ops.record_weight_matmul_rows(
            commands,
            moe.shexp_up,
            self.layout.normed,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.shared_up, n_ff_shexp, n_ff_shexp * 4)],
            n_embd,
            rows,
            n_embd,
        )?;
        self.ops.record_silu_mul_rows_into(
            commands,
            self.layout.shared_gate,
            self.layout.shared_up,
            self.layout.shared_up,
            n_ff_shexp,
            rows,
            true,
        )?;
        self.ops.record_weight_matmul_rows(
            commands,
            moe.shexp_down,
            self.layout.shared_up,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &[(self.layout.shared_down, n_embd, n_embd * 4)],
            n_ff_shexp,
            rows,
            n_ff_shexp,
        )?;
        // The reduction: the weighted sum of the routed experts plus the
        // shared expert, added to the residual.
        self.ops.record_nemotron_moe_reduce(
            commands,
            self.layout.x,
            self.layout.expert_down,
            self.layout.expert_weights,
            self.layout.shared_down,
            n_embd,
            used,
            rows,
            true,
        )
    }

    pub(crate) fn commit_token(&mut self) {
        self.commit_state.commit();
    }

    pub(crate) fn abort_token(&mut self) {
        self.commit_state.abort();
    }

    /// Rewind the session to an empty sequence. The arena's K/V bytes are
    /// deliberately *not* cleared: the attention only reads positions
    // `0..visible`, and every slot below the new length is overwritten
    /// before it can be read again — the same discipline the CPU cache
    // follows.
    pub(crate) fn reset(&mut self) {
        self.commit_state.reset();
    }
}
