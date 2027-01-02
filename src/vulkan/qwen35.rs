use super::ops::{
    require_qwen35_attention, required_activation_contracts, ArenaRegion, ExpertActivationLayout,
    ExpertQ8, ExpertSelection, GpuMatmulSpec, GpuWeightFormat, GpuWeightLayout, MhcRegions,
    MhcShape, OperatorBindings, Qwen3Ops, TokenCommands,
};
use super::qwen3::UploadedBuffers;
use super::{GpuBuffer, VulkanContext, VulkanError};
use crate::compute::state::TokenCommitState;
use crate::core::scratchpad::KvCache;
use crate::core::tensor::GGMLType;
use crate::models::qwen35::trunk::{
    config::Qwen35Moe,
    weights::{MtpWeights, Qwen35LayerWeights, Qwen35MoeWeights},
};
use crate::models::qwen35::{Qwen35Config, Qwen35Model};
use crate::ops::kernel::Weight;

mod moe;

#[derive(Debug, Clone)]
struct EligibilityFacts {
    architecture: String,
    weight_formats: Vec<GGMLType>,
    unrecorded_operations: Vec<&'static str>,
}

fn check_eligibility(facts: &EligibilityFacts) -> Result<(), String> {
    if !matches!(facts.architecture.as_str(), "qwen35" | "qwen35moe") {
        return Err(format!("unsupported architecture {}", facts.architecture));
    }
    if facts.weight_formats.is_empty() {
        return Err("unsupported Qwen3.5 Vulkan weight format: no weights".into());
    }
    for &format in &facts.weight_formats {
        if format.trellis_bits().is_some() {
            continue;
        }
        GpuWeightFormat::from_ggml_type(format).map_err(|error| error.to_string())?;
    }
    if let Some(operation) = facts.unrecorded_operations.first() {
        return Err(format!(
            "Qwen3.5 Vulkan operation {operation} has no recorder"
        ));
    }
    Ok(())
}

fn check_device_eligibility(shader_float16: bool) -> Result<(), String> {
    shader_float16
        .then_some(())
        .ok_or_else(|| "selected Vulkan device does not support shaderFloat16".into())
}

// Each recurrent state spans millions of floats. A non-short-circuit fold
// lets the compiler check several values per instruction.
fn all_finite(values: &[f32]) -> bool {
    values.iter().fold(true, |valid, v| valid & v.is_finite())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_shadow_state(
    kv_cache: &mut KvCache,
    conv_states: &mut [Vec<f32>],
    ssm_states: &mut [Vec<f32>],
    position: usize,
    capacity: usize,
    kv_stride: usize,
    k_delta: &[f32],
    v_delta: &[f32],
    conv_state: &[f32],
    ssm_state: &[f32],
) -> Result<(), String> {
    commit_shadow_state_chunk(
        kv_cache,
        conv_states,
        ssm_states,
        position,
        1,
        capacity,
        kv_stride,
        k_delta,
        v_delta,
        conv_state,
        ssm_state,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_shadow_state_chunk(
    kv_cache: &mut KvCache,
    conv_states: &mut [Vec<f32>],
    ssm_states: &mut [Vec<f32>],
    position: usize,
    rows: usize,
    capacity: usize,
    kv_stride: usize,
    k_delta: &[f32],
    v_delta: &[f32],
    conv_state: &[f32],
    ssm_state: &[f32],
) -> Result<(), String> {
    let layer_count = conv_states.len();
    if layer_count != ssm_states.len() {
        return Err("Qwen3.5 recurrent shadow layer counts differ".into());
    }
    let delta_len = layer_count
        .checked_mul(kv_stride)
        .and_then(|count| count.checked_mul(rows))
        .ok_or_else(|| "Qwen3.5 KV delta length overflow".to_string())?;
    if rows == 0
        || position.checked_add(rows).is_none_or(|end| end > capacity)
        || k_delta.len() != delta_len
        || v_delta.len() != delta_len
    {
        return Err(format!(
            "Invalid Qwen3.5 Vulkan KV delta: position={position}/{capacity} k={} v={} expected={delta_len}",
            k_delta.len(),
            v_delta.len()
        ));
    }
    let cache_len = layer_count
        .checked_mul(capacity)
        .and_then(|count| count.checked_mul(kv_stride))
        .ok_or_else(|| "Qwen3.5 KV cache length overflow".to_string())?;
    let sizes = match kv_cache {
        KvCache::F32(c) => (c.k.len(), c.v.len()),
        KvCache::F16(c) => (c.k.len(), c.v.len()),
    };
    if sizes != (cache_len, cache_len) {
        return Err("Invalid Qwen3.5 CPU shadow KV cache length".into());
    }

    let conv_len = conv_states.iter().try_fold(0usize, |count, state| {
        count
            .checked_add(state.len())
            .ok_or_else(|| "Qwen3.5 convolution shadow length overflow".to_string())
    })?;
    if conv_state.len() != conv_len {
        return Err(format!(
            "Invalid Qwen3.5 Vulkan convolution state: got {}, expected {conv_len}",
            conv_state.len()
        ));
    }
    let ssm_len = ssm_states.iter().try_fold(0usize, |count, state| {
        count
            .checked_add(state.len())
            .ok_or_else(|| "Qwen3.5 SSM shadow length overflow".to_string())
    })?;
    if ssm_state.len() != ssm_len {
        return Err(format!(
            "Invalid Qwen3.5 Vulkan SSM state: got {}, expected {ssm_len}",
            ssm_state.len()
        ));
    }

    if ![k_delta, v_delta, conv_state, ssm_state]
        .into_iter()
        .all(all_finite)
    {
        return Err("Qwen3.5 Vulkan chunk contains non-finite shadow state".into());
    }
    if matches!(kv_cache, KvCache::F16(_))
        && k_delta
            .iter()
            .chain(v_delta)
            .any(|&value| crate::ops::f32_to_f16(value) & 0x7c00 == 0x7c00)
    {
        return Err("Qwen3.5 Vulkan chunk exceeds F16 KV range".into());
    }
    for layer in 0..layer_count {
        let source = layer * rows * kv_stride;
        let target = (layer * capacity + position) * kv_stride;
        if let KvCache::F16(cache) = kv_cache {
            for row in 0..rows {
                for d in 0..kv_stride {
                    let i = row * kv_stride + d;
                    cache.k[target + i] = crate::ops::f32_to_f16(k_delta[source + i]);
                    cache.v[(layer * kv_stride + d) * capacity + position + row] =
                        crate::ops::f32_to_f16(v_delta[source + i]);
                }
            }
            continue;
        }
        let KvCache::F32(cache) = kv_cache else {
            unreachable!()
        };
        cache.k[target..target + rows * kv_stride]
            .copy_from_slice(&k_delta[source..source + rows * kv_stride]);
        for row in 0..rows {
            for dimension in 0..kv_stride {
                cache.v[(layer * kv_stride + dimension) * capacity + position + row] =
                    v_delta[source + row * kv_stride + dimension];
            }
        }
    }
    let mut offset = 0;
    for shadow in conv_states {
        let end = offset + shadow.len();
        shadow.copy_from_slice(&conv_state[offset..end]);
        offset = end;
    }
    offset = 0;
    for shadow in ssm_states {
        let end = offset + shadow.len();
        shadow.copy_from_slice(&ssm_state[offset..end]);
        offset = end;
    }
    Ok(())
}

/// Put the recurrent state the device reports into the host shadow.
///
/// The state is the one thing a rollback has to restore, and it does not
/// come with a KV delta: the keys of the committed rows are already in the
/// cache, because the verification wrote them and they do not depend on
/// the state the rollback puts back.
pub(crate) fn commit_shadow_recurrent_state(
    conv_states: &mut [Vec<f32>],
    ssm_states: &mut [Vec<f32>],
    conv_state: &[f32],
    ssm_state: &[f32],
) -> Result<(), String> {
    let conv_len = conv_states.iter().try_fold(0usize, |count, state| {
        count
            .checked_add(state.len())
            .ok_or_else(|| "Qwen3.5 convolution shadow length overflow".to_string())
    })?;
    if conv_state.len() != conv_len {
        return Err(format!(
            "Invalid Qwen3.5 Vulkan convolution state: got {}, expected {conv_len}",
            conv_state.len()
        ));
    }
    let ssm_len = ssm_states.iter().try_fold(0usize, |count, state| {
        count
            .checked_add(state.len())
            .ok_or_else(|| "Qwen3.5 SSM shadow length overflow".to_string())
    })?;
    if ssm_state.len() != ssm_len {
        return Err(format!(
            "Invalid Qwen3.5 Vulkan SSM state: got {}, expected {ssm_len}",
            ssm_state.len()
        ));
    }
    if !all_finite(conv_state) || !all_finite(ssm_state) {
        return Err("Qwen3.5 Vulkan replay produced a non-finite shadow state".into());
    }
    let mut offset = 0;
    for shadow in conv_states {
        let end = offset + shadow.len();
        shadow.copy_from_slice(&conv_state[offset..end]);
        offset = end;
    }
    offset = 0;
    for shadow in ssm_states {
        let end = offset + shadow.len();
        shadow.copy_from_slice(&ssm_state[offset..end]);
        offset = end;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Qwen35ArenaLayout {
    x: ArenaRegion,
    normed: ArenaRegion,
    raw_qkv: ArenaRegion,
    raw_k: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    z: ArenaRegion,
    beta: ArenaRegion,
    alpha: ArenaRegion,
    attn: ArenaRegion,
    projection: ArenaRegion,
    ffn_gate: ArenaRegion,
    ffn_up: ArenaRegion,
    down: ArenaRegion,
    router_logits: ArenaRegion,
    router_probs: ArenaRegion,
    expert_ids: ArenaRegion,
    expert_weights: ArenaRegion,
    expert_weights_norm: ArenaRegion,
    expert_gate: ArenaRegion,
    expert_up: ArenaRegion,
    expert_down: ArenaRegion,
    shared_gate: ArenaRegion,
    moe_scores: ArenaRegion,
    moe_status: ArenaRegion,
    logits: ArenaRegion,
    /// The logits of every row of a chunk, when the caller asked for them.
    ///
    /// A speculative verification needs the target's answer at each drafted
    /// position, so it needs one vocabulary projection per row. They are
    /// projected into this region in a single dispatch and read back
    /// together. Only a checkpoint with an MTP head gets the region.
    logits_rows: ArenaRegion,
    /// The projections of every recurrent layer, captured while a chunk
    /// runs.
    ///
    /// The recurrent state update consumes the layer's projections, so a
    /// rollback that has them can replay the state update alone: the short
    /// convolution and the SSM scan. The projections themselves read the
    /// layer's weights, which is the expensive half, so a rollback that
    /// recomputed them paid for the recurrent layers a second time.
    ///
    /// One slot per recurrent layer, in the order the layers run. The four
    /// regions are the four outputs of the projection: the raw query, key
    /// and value, the gate, and the two state coefficients.
    capture_qkv: ArenaRegion,
    capture_z: ArenaRegion,
    capture_beta: ArenaRegion,
    capture_alpha: ArenaRegion,
    /// The draft head's row buffers.
    ///
    /// The head is a dense block of its own with a KV cache of its own, and
    /// it runs a batch of rows at a time: the catch-up over a verification
    /// batch is one batch of rows, not one call per row.
    ///
    /// The two norms the head starts with write into the two halves of one
    /// buffer, so the projection sees them side by side the way the CPU
    /// trunk's concatenation does.
    mtp_embed_in: ArenaRegion,
    mtp_hidden_in: ArenaRegion,
    mtp_fused: ArenaRegion,
    mtp_proj: ArenaRegion,
    mtp_attn_input: ArenaRegion,
    mtp_ffn_input: ArenaRegion,
    mtp_ffn_gate: ArenaRegion,
    mtp_ffn_up: ArenaRegion,
    mtp_ffn_out: ArenaRegion,
    mtp_output: ArenaRegion,
    /// The head's own vocabulary projection, one row of logits.
    mtp_logits: ArenaRegion,
    rope: ArenaRegion,
    q8: ArenaRegion,
    q8_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    dense_layers: usize,
    half_kv: bool,
    kv_k: ArenaRegion,
    kv_v: ArenaRegion,
    kv_delta_k: ArenaRegion,
    kv_delta_v: ArenaRegion,
    conv_state: ArenaRegion,
    ssm_state: ArenaRegion,
    mhc_residual: ArenaRegion,
    mhc_normed: ArenaRegion,
    mhc_logits: ArenaRegion,
    mhc_post: ArenaRegion,
    mhc_mix: ArenaRegion,
    total_size: usize,
}

impl Qwen35ArenaLayout {
    #[cfg(test)]
    pub(crate) fn new(
        config: &Qwen35Config,
        capacity: usize,
    ) -> Result<Self, crate::vulkan::VulkanError> {
        Self::new_rows(config, capacity, 1)
    }

    fn new_rows(config: &Qwen35Config, capacity: usize, rows: usize) -> Result<Self, VulkanError> {
        Self::new_rows_with_streams(config, capacity, rows, 0, config.n_ff, 0, false)
    }

    fn new_rows_with_streams(
        config: &Qwen35Config,
        capacity: usize,
        rows: usize,
        streams: usize,
        head_ffn: usize,
        row_logits: usize,
        recurrent_capture: bool,
    ) -> Result<Self, VulkanError> {
        Self::layout_with_kv(
            config,
            capacity,
            rows,
            streams,
            head_ffn,
            row_logits,
            recurrent_capture,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layout_with_kv(
        config: &Qwen35Config,
        capacity: usize,
        rows: usize,
        streams: usize,
        head_ffn: usize,
        row_logits: usize,
        recurrent_capture: bool,
        half_kv: bool,
    ) -> Result<Self, VulkanError> {
        let layer_count = config.n_layer_impl();
        let head_dim = config.n_embd_head();
        // The recurrent layers are the ones whose state a rollback has to
        // put back, so they are the ones whose projections are captured.
        let recurrent_layers = config
            .is_recurrent
            .iter()
            .filter(|recurrent| **recurrent)
            .count();
        // The draft head has a KV cache of its own: it attends over the
        // committed and the drafted positions, not over the target's keys.
        let head_layers = usize::from(config.n_nextn > 0);
        let dense_layers = config.is_recurrent.len() - recurrent_layers;
        let value_heads = config.ssm_dt_rank;
        let ffn_width = config
            .moe
            .map_or(config.n_ff, |m| m.n_ff_exp.max(m.n_ff_shexp));
        let expert_slots = config
            .moe
            .map_or(1, |m| m.n_expert_used + usize::from(m.n_ff_shexp > 0));
        if [
            config.n_embd,
            ffn_width,
            config.n_head,
            config.n_head_kv,
            head_dim,
            config.vocab_size,
            layer_count,
            capacity,
            rows,
            config.rope_dimension_count,
            config.ssm_d_conv,
            config.ssm_d_state,
            config.ssm_n_group,
            value_heads,
            config.ssm_d_inner,
        ]
        .contains(&0)
            || config.n_head % config.n_head_kv != 0
            || config.ssm_d_inner % value_heads != 0
        {
            return Err(crate::vulkan::VulkanError::UnsupportedShape(
                "invalid Qwen3.5 Vulkan arena dimensions".into(),
            ));
        }

        let q_raw = qwen35_product("gated query", &[config.n_head, head_dim, 2])?;
        let dense_q = qwen35_product("dense query", &[config.n_head, head_dim])?;
        let dense_kv = qwen35_product("dense KV", &[config.n_head_kv, head_dim])?;
        let key_dim = config.key_dim();
        let value_dim = config.value_dim();
        let conv_dim = config.conv_dim();
        let head_v_dim = config.head_v_dim();
        let (experts, used, expert_ff) = config
            .moe
            .as_ref()
            .map(|m| (m.n_expert, m.n_expert_used, m.n_ff_exp))
            .unwrap_or((1, 1, 1));
        let quant_len = config
            .n_embd
            .max(ffn_width)
            .max(expert_ff)
            .max(dense_q)
            .max(value_dim)
            // The draft head's projection takes twice the model width -- the
            // normalized embedding and the normalized hidden state side by
            // side -- and its feed-forward has a width of its own.
            .max(if config.n_nextn > 0 {
                2 * config.n_embd
            } else {
                0
            })
            .max(head_ffn);
        let kv_cache = qwen35_product(
            "KV cache",
            &[dense_layers + head_layers, capacity, dense_kv],
        )?;
        let kv_delta = qwen35_product("KV delta", &[layer_count + head_layers, rows, dense_kv])?;
        let conv_state = qwen35_product(
            "convolution state",
            &[layer_count, config.ssm_d_conv, conv_dim],
        )?;
        let ssm_state = qwen35_product(
            "SSM state",
            &[layer_count, value_heads, head_v_dim, head_v_dim],
        )?;
        let mut cursor = 0usize;
        let mut row_region =
            |width| qwen35_f32_region(&mut cursor, qwen35_product("row buffer", &[rows, width])?);
        let x = row_region(config.n_embd)?;
        let normed = row_region(config.n_embd)?;
        let raw_qkv = row_region(q_raw.max(conv_dim))?;
        let raw_k = row_region(dense_kv)?;
        let q = row_region(dense_q.max(key_dim))?;
        let k = row_region(dense_kv.max(key_dim))?;
        let v = row_region(dense_kv.max(value_dim))?;
        let z = row_region(dense_q.max(value_dim))?;
        let beta = row_region(value_heads)?;
        let alpha = row_region(value_heads)?;
        let attn = row_region(dense_q.max(value_dim))?;
        let projection = row_region(config.n_embd)?;
        let router_logits = row_region(experts)?;
        let router_probs = row_region(experts)?;
        let expert_ids = row_region(used)?;
        let expert_weights = row_region(used)?;
        let expert_weights_norm = row_region(used)?;
        let expert_gate = row_region(qwen35_product("expert gate", &[used, expert_ff])?)?;
        let expert_up = row_region(qwen35_product("expert up", &[used, expert_ff])?)?;
        let expert_down = row_region(qwen35_product("expert down", &[used, config.n_embd])?)?;
        let shared_gate = row_region(1)?;
        let rope = row_region(config.rope_dimension_count)?;
        let moe_scores = row_region(expert_slots)?;
        let moe_status = qwen35_f32_region(&mut cursor, 1)?;
        let ffn_rows = rows.max(expert_slots);
        let ffn_gate = qwen35_f32_region(
            &mut cursor,
            qwen35_product("FFN slots", &[ffn_rows, ffn_width])?,
        )?;
        let ffn_up = qwen35_f32_region(
            &mut cursor,
            qwen35_product("FFN slots", &[ffn_rows, ffn_width])?,
        )?;
        let down = qwen35_f32_region(
            &mut cursor,
            qwen35_product("FFN outputs", &[ffn_rows, config.n_embd])?,
        )?;
        let logits = qwen35_f32_region(&mut cursor, config.vocab_size)?;
        // A speculative verification projects the whole batch at once: the
        // MTP head reads the target's answer at every drafted position, and
        // the DSpark sidecar's round does the same. A checkpoint without a
        // draft head can still run that verification -- the sidecar brings
        // its own draft -- so the caller says how many rows it may project.
        // A checkpoint with a draft head always projects its own rows.
        let row_logits = row_logits.max(if config.n_nextn > 0 { rows } else { 0 });
        let logits_rows = qwen35_f32_region(
            &mut cursor,
            qwen35_product("row logits", &[row_logits, config.vocab_size])?,
        )?;
        // The projections of every recurrent layer, captured while the chunk
        // runs. A rejected draft has to put the recurrent state back, and
        // the state update consumes the layer's projections: with them at
        // hand, the rollback replays the short convolution and the SSM scan
        // alone, without reading the layer's weights again. A checkpoint
        // with a draft head always needs them; one without needs them when
        // the caller says a rollback is coming.
        let capture_rows = if config.n_nextn > 0 || recurrent_capture {
            recurrent_layers
        } else {
            0
        };
        let capture_qkv = qwen35_f32_region(
            &mut cursor,
            qwen35_product("recurrent capture", &[capture_rows, rows, conv_dim])?,
        )?;
        let capture_z = qwen35_f32_region(
            &mut cursor,
            qwen35_product("recurrent capture", &[capture_rows, rows, value_dim])?,
        )?;
        let capture_beta = qwen35_f32_region(
            &mut cursor,
            qwen35_product("recurrent capture", &[capture_rows, rows, value_heads])?,
        )?;
        let capture_alpha = qwen35_f32_region(
            &mut cursor,
            qwen35_product("recurrent capture", &[capture_rows, rows, value_heads])?,
        )?;
        // The draft head's own row buffers. The head runs a batch of rows at
        // a time -- the catch-up over a verification batch is one batch --
        // so the buffers are sized for a whole batch. A checkpoint without a
        // draft head does not pay for them.
        //
        // The head's projection takes the normalized embedding and the
        // normalized hidden state side by side, and the device has no
        // concatenation: the two norms write into the two halves of one
        // buffer instead, which is the same layout the projection reads.
        let head_rows = if config.n_nextn > 0 { rows } else { 0 };
        let mut head_region = |width| {
            qwen35_f32_region(
                &mut cursor,
                qwen35_product("draft head row buffer", &[head_rows, width])?,
            )
        };
        let mtp_embed_in = head_region(config.n_embd)?;
        let mtp_hidden_in = head_region(config.n_embd)?;
        let mtp_fused = head_region(2 * config.n_embd)?;
        let mtp_proj = head_region(config.n_embd)?;
        let mtp_attn_input = head_region(config.n_embd)?;
        let mtp_ffn_input = head_region(config.n_embd)?;
        let mtp_ffn_gate = head_region(head_ffn)?;
        let mtp_ffn_up = head_region(head_ffn)?;
        let mtp_ffn_out = head_region(config.n_embd)?;
        let mtp_output = head_region(config.n_embd)?;
        // The head's own vocabulary projection: one row of logits.
        let mtp_logits = qwen35_f32_region(
            &mut cursor,
            if config.n_nextn > 0 {
                config.vocab_size
            } else {
                0
            },
        )?;
        let quant_row_count = qwen35_product("quantized row count", &[rows, expert_slots])?;
        let quant_rows = qwen35_product(
            "quantized rows",
            &[quant_row_count, quant_len.div_ceil(4) * 4],
        )?;
        let q8 = qwen35_region(&mut cursor, quant_rows)?;
        let q8_scales = qwen35_f32_region(
            &mut cursor,
            qwen35_product("Q8 scales", &[quant_row_count, quant_len.div_ceil(32)])?,
        )?;
        let q4_1_input_sums = qwen35_f32_region(
            &mut cursor,
            qwen35_product("Q4 sums", &[quant_row_count, quant_len.div_ceil(32)])?,
        )?;
        let q8k = qwen35_region(&mut cursor, quant_rows)?;
        let q8k_scales = qwen35_f32_region(
            &mut cursor,
            qwen35_product("Q8K scales", &[quant_row_count, quant_len.div_ceil(256)])?,
        )?;
        // Persistent K and V are packed pairs. Transaction deltas stay
        // expanded, rounded once by the same shader that writes the cache.
        if half_kv && !head_dim.is_multiple_of(2) {
            return Err(VulkanError::UnsupportedShape(
                "F16 KV requires an even head width".into(),
            ));
        }
        let kv_cache = if half_kv { kv_cache / 2 } else { kv_cache };
        let kv_k = qwen35_f32_region(&mut cursor, kv_cache)?;
        let kv_v = qwen35_f32_region(&mut cursor, kv_cache)?;
        let kv_delta_k = qwen35_f32_region(&mut cursor, kv_delta)?;
        let kv_delta_v = qwen35_f32_region(&mut cursor, kv_delta)?;
        let conv_state = qwen35_f32_region(&mut cursor, conv_state)?;
        let ssm_state = qwen35_f32_region(&mut cursor, ssm_state)?;
        let mhc_residual = qwen35_f32_region(
            &mut cursor,
            qwen35_product("mHC residual", &[rows, streams, config.n_embd])?,
        )?;
        let mhc_normed = qwen35_f32_region(
            &mut cursor,
            qwen35_product("mHC norm", &[rows, streams, config.n_embd])?,
        )?;
        let mhc_logits = qwen35_f32_region(
            &mut cursor,
            qwen35_product("mHC logits", &[rows, streams * (2 + streams)])?,
        )?;
        let mhc_post =
            qwen35_f32_region(&mut cursor, qwen35_product("mHC post", &[rows, streams])?)?;
        let mhc_mix = qwen35_f32_region(
            &mut cursor,
            qwen35_product("mHC mix", &[rows, streams, streams])?,
        )?;
        Ok(Self {
            x,
            normed,
            raw_qkv,
            raw_k,
            q,
            k,
            v,
            z,
            beta,
            alpha,
            attn,
            projection,
            ffn_gate,
            ffn_up,
            down,
            router_logits,
            router_probs,
            expert_ids,
            expert_weights,
            expert_weights_norm,
            expert_gate,
            expert_up,
            expert_down,
            shared_gate,
            moe_scores,
            moe_status,
            logits,
            logits_rows,
            capture_qkv,
            capture_z,
            capture_beta,
            capture_alpha,
            mtp_embed_in,
            mtp_hidden_in,
            mtp_fused,
            mtp_proj,
            mtp_attn_input,
            mtp_ffn_input,
            mtp_ffn_gate,
            mtp_ffn_up,
            mtp_ffn_out,
            mtp_output,
            mtp_logits,
            rope,
            q8,
            q8_scales,
            q4_1_input_sums,
            q8k,
            q8k_scales,
            dense_layers,
            half_kv,
            kv_k,
            kv_v,
            kv_delta_k,
            kv_delta_v,
            conv_state,
            ssm_state,
            mhc_residual,
            mhc_normed,
            mhc_logits,
            mhc_post,
            mhc_mix,
            total_size: cursor,
        })
    }

    fn total_size(self) -> usize {
        self.total_size
    }
}

fn qwen35_product(label: &str, values: &[usize]) -> Result<usize, crate::vulkan::VulkanError> {
    values.iter().try_fold(1usize, |product, &value| {
        product.checked_mul(value).ok_or_else(|| {
            crate::vulkan::VulkanError::UnsupportedShape(format!(
                "Qwen3.5 {label} size overflows usize"
            ))
        })
    })
}

fn qwen35_f32_region(
    cursor: &mut usize,
    elements: usize,
) -> Result<ArenaRegion, crate::vulkan::VulkanError> {
    let bytes = elements
        .checked_mul(4)
        .ok_or(crate::vulkan::VulkanError::OutOfMemory)?;
    qwen35_region(cursor, bytes)
}

fn qwen35_region(
    cursor: &mut usize,
    size: usize,
) -> Result<ArenaRegion, crate::vulkan::VulkanError> {
    let offset = cursor
        .checked_add(15)
        .map(|value| value & !15)
        .ok_or(crate::vulkan::VulkanError::OutOfMemory)?;
    *cursor = offset
        .checked_add(size)
        .ok_or(crate::vulkan::VulkanError::OutOfMemory)?;
    Ok(ArenaRegion { offset, size })
}

fn fill_mrope(
    coefficients: &mut [f32],
    positions: [usize; 4],
    sections: [i32; 4],
    freq_base: f32,
) -> Result<(), String> {
    fill_mrope_layout(coefficients, positions, sections, freq_base, false)
}

fn fill_mrope_layout(
    coefficients: &mut [f32],
    positions: [usize; 4],
    sections: [i32; 4],
    freq_base: f32,
    interleaved: bool,
) -> Result<(), String> {
    if coefficients.is_empty()
        || coefficients.len() % 2 != 0
        || sections.iter().any(|&section| section < 0)
    {
        return Err("Invalid Qwen3.5 mRoPE coefficients".into());
    }
    let half = coefficients.len() / 2;
    let section_count = sections.iter().try_fold(0usize, |sum, &section| {
        sum.checked_add(section as usize)
            .ok_or_else(|| "Qwen3.5 mRoPE section count overflow".to_string())
    })?;
    let boundaries = [
        sections[0] as usize,
        (sections[0] + sections[1]) as usize,
        (sections[0] + sections[1] + sections[2]) as usize,
    ];
    let theta_scale = freq_base.powf(-2.0 / coefficients.len() as f32);
    let mut theta = positions.map(|position| position as f32);
    for index in 0..half {
        let axis = if section_count == 0 {
            0
        } else {
            let sector = index % section_count;
            if interleaved {
                if sector % 3 == 1 && sector < 3 * sections[1] as usize {
                    1
                } else if sector % 3 == 2 && sector < 3 * sections[2] as usize {
                    2
                } else {
                    0
                }
            } else if sector < boundaries[0] {
                0
            } else if sector < boundaries[1] {
                1
            } else if sector < boundaries[2] {
                2
            } else {
                3
            }
        };
        let (cosine, sine) = crate::ops::rope_sin_cos(theta[axis]);
        coefficients[index] = cosine;
        coefficients[index + half] = sine;
        for value in &mut theta {
            *value *= theta_scale;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Projection {
    weights: OperatorBindings,
    input_map: Option<OperatorBindings>,
}

impl From<OperatorBindings> for Projection {
    fn from(weights: OperatorBindings) -> Self {
        Self {
            weights,
            input_map: None,
        }
    }
}

#[derive(Clone, Copy)]
enum WeightBindings<const N: usize> {
    Grouped(Projection),
    Split([Projection; N]),
}

#[derive(Clone, Copy)]
struct DenseBindings {
    qkv: WeightBindings<3>,
    prepare: OperatorBindings,
    output: Projection,
}

#[derive(Clone, Copy)]
struct RecurrentBindings {
    qkv_gate_beta: WeightBindings<3>,
    alpha: Projection,
    convolution: OperatorBindings,
    ssm: OperatorBindings,
    output: Projection,
}

/// Where a recurrent layer's projections land.
///
/// The projection has four outputs: the raw query, key and value, the gate,
/// and the two state coefficients. The forward writes them into the
/// capture, so a rollback can replay the state update from them.
#[derive(Clone, Copy)]
struct RecurrentProjection {
    qkv: ArenaRegion,
    z: ArenaRegion,
    beta: ArenaRegion,
    alpha: ArenaRegion,
}

/// The draft head's weights, as the device sees them.
///
/// The head is a dense block of its own with a KV cache of its own, and
/// its projection fuses the normalized embedding with the normalized hidden
/// state. The device has no concat, so the two norms write their results
/// into the two halves of one buffer and the projection reads that buffer.
#[derive(Clone, Copy)]
struct MtpBindings {
    /// `nextn.eh_proj`: the projection of the two normalized halves.
    eh_proj: Projection,
    /// The head block's own attention: the queries, the keys and the values,
    /// their norms, and the output projection.
    qkv: WeightBindings<3>,
    prepare: OperatorBindings,
    output: Projection,
    /// The head block's feed-forward.
    ffn_gate_up: WeightBindings<2>,
    ffn_down: Projection,
    /// The norms: the embedding, the hidden state, the attention input, the
    /// feed-forward input and the head's own.
    enorm: OperatorBindings,
    hnorm: OperatorBindings,
    attn_norm: OperatorBindings,
    attn_post_norm: OperatorBindings,
    head_norm: OperatorBindings,
    /// The head's own vocabulary projection. `None` means the main model's
    /// output weight is used, exactly as upstream does.
    head: Option<Projection>,
    /// The width of the head's feed-forward. A checkpoint may give the head
    /// a feed-forward of its own width.
    ffn_width: usize,
}

#[derive(Clone, Copy)]
enum AttentionBindings {
    Dense(DenseBindings),
    Recurrent(RecurrentBindings),
}

#[derive(Clone, Copy)]
struct SharedExpertBindings {
    gate: Projection,
    gate_up: WeightBindings<2>,
    down: Projection,
}

#[derive(Clone, Copy)]
struct MoeBindings {
    router: Projection,
    gate_up: OperatorBindings,
    down: OperatorBindings,
    gate_format: GpuWeightFormat,
    down_format: GpuWeightFormat,
    shared: Option<SharedExpertBindings>,
}

enum FfnBindings {
    Dense {
        gate_up: WeightBindings<2>,
        down: Projection,
    },
    Moe(MoeBindings),
    MoeHostRouted(moe::MoeBindings),
}

struct LayerBindings {
    attention_norm: OperatorBindings,
    attention: AttentionBindings,
    post_attention_norm: OperatorBindings,
    ffn: FfnBindings,
}

#[derive(Clone, Copy)]
struct MhcRouterBindings {
    projection: Projection,
    bias: OperatorBindings,
}

struct MhcBindings {
    start: usize,
    end: usize,
    shape: MhcShape,
    norm: OperatorBindings,
    routers: Vec<[MhcRouterBindings; 2]>,
    rope: Option<crate::models::sensenova_loop::rope::YarnRope>,
}

/// The draft head's output.
///
/// The head proposes a token and hands its own hidden state to the next
/// draft step, so both come back from one call.
pub(crate) struct Qwen35MtpHead {
    /// The logits of the row, when the caller asked for them.
    pub(crate) logits: Vec<f32>,
    /// The head's hidden state, after the head norm.
    pub(crate) hidden: Vec<f32>,
}

pub(crate) struct Qwen35GpuChunkResult<'a> {
    pub(crate) logits: &'a [f32],
    /// The normalized hidden state of every row of the chunk.
    pub(crate) normed: &'a [f32],
    /// The logits of every row, when the session was asked to collect them.
    pub(crate) logits_rows: &'a [f32],
    pub(crate) k_delta: &'a [f32],
    pub(crate) v_delta: &'a [f32],
    pub(crate) conv_state: &'a [f32],
    pub(crate) ssm_state: &'a [f32],
}

/// A loop the device runs by visits, with the host taking over at the top
/// of some of them.
///
/// The session has two ways of running a trunk whose config names more
/// logical visits than it has physical layers: SenseNova-Loop's stream
/// routing, which keeps everything on the device, and this one. The loop's
/// boundary work runs on the host -- the residual stream at the top of a
/// cut is handed to the caller's [`LoopBoundary`] and taken back -- so the
/// graph is submitted there and recording resumes after it.
pub(crate) struct HostCutLoop<'a> {
    /// The physical layer of every logical visit.
    pub(crate) plan: &'a [usize],
    /// The visits at whose top the host takes over.
    pub(crate) cuts: &'a [usize],
    /// The recurrent q/k norm adds the epsilon to the sum of squares (the
    /// upstream's formula) instead of flooring the norm with it.
    pub(crate) add_norm_epsilon: bool,
    /// The dense attention applies mRoPE with interleaved frequency halves
    /// (the upstream's HF layout) instead of concatenated ones.
    pub(crate) interleaved_mrope: bool,
}

/// The host side of a loop's boundary.
pub(crate) trait LoopBoundary {
    /// Replace the residual stream at the top of `visit`: `hidden` holds
    /// `rows` rows of `n_embd`, the output of the visits before the cut.
    fn boundary(
        &mut self,
        visit: usize,
        hidden: &mut [f32],
        rows: usize,
        positions: &[[usize; 4]],
    ) -> Result<(), String>;
}

pub(crate) struct Qwen35VulkanSession {
    context: &'static VulkanContext,
    ops: Qwen3Ops<'static>,
    _buffers: UploadedBuffers,
    layers: Vec<LayerBindings>,
    plan: Vec<usize>,
    /// The visits at whose top the host takes over; empty for a trunk
    /// that runs as one graph.
    host_cuts: Vec<usize>,
    /// The recurrent q/k norm's epsilon formula; see [`HostCutLoop`].
    add_norm_epsilon: bool,
    mhc: Option<MhcBindings>,
    interleaved_mrope: bool,
    /// The draft head's weights, when the checkpoint has a head.
    mtp: Option<MtpBindings>,
    output_norm: OperatorBindings,
    output: Option<Projection>,
    layout: Qwen35ArenaLayout,
    hadamard: Option<(usize, ArenaRegion)>,
    config: Qwen35Config,
    pub(crate) capacity: usize,
    max_rows: usize,
    #[cfg(test)]
    pub(crate) fail_after_row: Option<usize>,
    commit_state: TokenCommitState,
    rope: Vec<f32>,
    logits: Vec<f32>,
    /// Whether the next chunk normalizes and returns every row's hidden
    /// state. The MTP head needs a hidden state per position, both to chain
    /// its drafts and to fill its cache from a prompt.
    collect_normed: bool,
    /// Whether the next chunk projects every row's logits. A speculative
    /// verification reads the target's answer at each drafted position.
    collect_logits: bool,
    /// Whether the next chunk captures the recurrent layers' projections.
    /// A rollback replays the recurrent state from them.
    collect_capture: bool,
    /// The block counts whose residual stream the next chunk captures.
    ///
    /// A consumer that needs an intermediate representation -- P-JiT reads
    /// the raw block outputs of a text encoder -- cannot use the final
    /// hidden state the decoder hands back. The count is the number of
    /// blocks that ran: `8` is the residual stream after the eighth block.
    capture_after: Vec<usize>,
    /// The captured residual streams, one entry per capture point, in the
    /// order the capture points were given. A chunk appends its rows, so a
    /// prompt that runs in several chunks fills every entry.
    captured: Vec<Vec<f32>>,
    normed_rows: Vec<f32>,
    logits_rows: Vec<f32>,
    k_delta: Vec<f32>,
    v_delta: Vec<f32>,
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
    host_state: bool,
    long_submission: bool,
}

impl Qwen35VulkanSession {
    pub(crate) fn try_new(
        model: &Qwen35Model<'_>,
        capacity: usize,
        context: &'static VulkanContext,
    ) -> Result<Option<Self>, VulkanError> {
        Self::try_new_rows(model, capacity, 1, context)
    }

    pub(crate) fn try_new_rows(
        model: &Qwen35Model<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
    ) -> Result<Option<Self>, VulkanError> {
        Self::try_new_rows_with_routing(model, capacity, max_rows, context, None, 0, false)
    }

    /// Build a session, with what a speculative verification needs from it.
    ///
    /// The MTP head reads the target's answer at every drafted position, so
    /// a checkpoint with a draft head projects the whole batch at once. The
    /// DSpark sidecar's round needs the same rows, and a checkpoint without
    /// a draft head can run it too -- the sidecar brings its own draft.
    /// `row_logits` is that count; the buffer it asks for is the bigger of
    /// the count and the draft head's own.
    ///
    /// `recurrent_capture` asks for the recurrent layers' projections to be
    /// kept while the chunk runs. A rejected draft has to put the recurrent
    /// state back, and the rollback replays the state update from those
    /// projections instead of reading the layers' weights again.
    pub(crate) fn try_new_rows_with_routing(
        model: &Qwen35Model<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
        routing: Option<crate::models::sensenova_loop::StreamRouting<'_, '_>>,
        row_logits: usize,
        recurrent_capture: bool,
    ) -> Result<Option<Self>, VulkanError> {
        Self::try_new_with_kv(
            model,
            capacity,
            max_rows,
            context,
            routing,
            None,
            row_logits,
            recurrent_capture,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new_with_kv(
        model: &Qwen35Model<'_>,
        capacity: usize,
        max_rows: usize,
        context: &'static VulkanContext,
        routing: Option<crate::models::sensenova_loop::StreamRouting<'_, '_>>,
        host_loop: Option<HostCutLoop<'_>>,
        row_logits: usize,
        recurrent_capture: bool,
        half_kv: bool,
        features_only: bool,
    ) -> Result<Option<Self>, VulkanError> {
        if routing.is_some() && host_loop.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "a loop cannot route its streams and cut to the host at once".into(),
            ));
        }
        let plan = match (&routing, &host_loop) {
            (Some(routing), _) => routing.plan.to_vec(),
            (_, Some(host_loop)) => host_loop.plan.to_vec(),
            _ => (0..model.layers.len()).collect(),
        };
        if let Some(host_loop) = &host_loop {
            if host_loop.cuts.iter().any(|&visit| visit >= plan.len()) {
                return Err(VulkanError::UnsupportedShape(
                    "a host cut names a visit the loop does not have".into(),
                ));
            }
        }
        let host_cuts = host_loop
            .as_ref()
            .map_or_else(Vec::new, |l| l.cuts.to_vec());
        let (add_norm_epsilon, loop_interleaved_mrope) =
            host_loop.as_ref().map_or((false, false), |l| {
                (l.add_norm_epsilon, l.interleaved_mrope)
            });
        let physical_types =
            physical_layer_types(model, &plan).map_err(VulkanError::UnsupportedShape)?;
        if let Err(reason) = check_device_eligibility(context.supports_shader_float16()) {
            eprintln!("[GPU] Qwen3.5 Vulkan unavailable: {reason}. Falling back to CPU.");
            return Ok(None);
        }
        let facts = eligibility_facts_with_plan(model, &plan);
        if let Err(reason) = check_eligibility(&facts) {
            eprintln!("[GPU] Qwen3.5 Vulkan unavailable: {reason}. Falling back to CPU.");
            return Ok(None);
        }
        if let Err(reason) = validate_executor_shape(&model.config, capacity).and_then(|_| {
            require_qwen35_attention(context, capacity, model.config.n_embd_head())
                .map_err(|err| err.to_string())
        }) {
            eprintln!("[GPU] Qwen3.5 Vulkan unavailable: {reason}. Falling back to CPU.");
            return Ok(None);
        }
        // Loop uses the F32 hybrid attention shader, not the Qwen3 F16 attention chain.
        if routing.is_none() {
            context
                .validate_qwen3_core_contract()
                .map_err(VulkanError::UnsupportedShape)?;
        }
        let contracts = required_activation_contracts(&facts.weight_formats)
            .map_err(VulkanError::UnsupportedShape)?;
        if contracts.q8_0 {
            context
                .validate_q8_0_activation_contract()
                .map_err(VulkanError::UnsupportedShape)?;
        }
        if contracts.q8_k {
            context
                .validate_q8_k_activation_contract()
                .map_err(VulkanError::UnsupportedShape)?;
        }

        let config = model.config.clone();
        let layer_count = config.n_layer_impl();
        let streams = routing.as_ref().map_or(0, |r| r.settings.streams);
        // The draft head has a feed-forward of its own, and its width is the
        // head's own: a checkpoint may give it a different one.
        let head_ffn = model
            .mtp
            .as_ref()
            .and_then(|mtp| mtp.layer.ffn_gate.as_ref())
            .map_or(config.n_ff, |weight| weight.n_out);
        let row_logits = row_logits.max(if config.n_nextn > 0 { max_rows } else { 0 });
        let layout = Qwen35ArenaLayout::layout_with_kv(
            &config,
            capacity,
            max_rows,
            streams,
            head_ffn,
            row_logits,
            recurrent_capture,
            half_kv,
        )?;
        let descriptor_capacity = model.layers.iter().try_fold(3usize, |count, layer| {
            let experts = layer
                .moe
                .as_ref()
                .filter(|weights| device_moe_formats(weights).is_none())
                .map_or(0, |weights| weights.n_expert);
            experts
                .checked_mul(3)
                .and_then(|n| n.checked_add(18))
                .and_then(|n| count.checked_add(n))
                .ok_or(VulkanError::OutOfMemory)
        })?;
        let descriptor_capacity = descriptor_capacity
            .checked_add(
                model
                    .output_weight
                    .kernel
                    .trellis()
                    .map_or(0, |w| w.bands.len() - 1),
            )
            .ok_or(VulkanError::OutOfMemory)?;
        let descriptor_capacity = descriptor_capacity
            .checked_add(routing.as_ref().map_or(0, |r| 1 + r.routers.len() * 4))
            .ok_or(VulkanError::OutOfMemory)?;
        // The draft head needs a descriptor set per weight and per norm of
        // its own: its projection, its attention, its feed-forward, its five
        // norms and, when it has one, its vocabulary matrix.
        let descriptor_capacity = descriptor_capacity
            .checked_add(usize::from(model.mtp.is_some()) * 16)
            .ok_or(VulkanError::OutOfMemory)?;
        // Host routing reads between recordings; keep its arena mapped.
        let host_routed = model
            .layers
            .iter()
            .filter_map(|layer| layer.moe.as_ref())
            .any(|weights| device_moe_formats(weights).is_none());
        let folded = model.output_weight.kernel.hadamard_input_map().is_some();
        let mut arena_size = layout.total_size();
        let rotation = if folded {
            let width = config.n_embd.max(config.n_ff).max(config.ssm_d_inner).max(
                config
                    .n_head
                    .checked_mul(config.key_length)
                    .ok_or(VulkanError::OutOfMemory)?,
            );
            Some(qwen35_f32_region(
                &mut arena_size,
                qwen35_product("Hadamard rows", &[max_rows, width])?,
            )?)
        } else {
            None
        };
        let descriptor_capacity = if folded {
            descriptor_capacity
                .checked_add(8 * layer_count + 1)
                .ok_or(VulkanError::OutOfMemory)?
        } else {
            descriptor_capacity
        };
        let mut ops = if host_routed {
            Qwen3Ops::new_with_size(context, arena_size, descriptor_capacity)?
        } else {
            Qwen3Ops::new_device_local_with_size(context, arena_size, descriptor_capacity)?
        };
        ops.enable_tiled_q8_and_k(max_rows);
        // The dense projections reach the pairs kernel where the device's
        // measured table says it wins; the routed expert path reads its own
        // flag and is untouched.
        ops.enable_dense_paired_k_quants();
        if model.tiled_q8_prefill && contracts.q8_0 {
            ops.enable_apple_q8_prefill()?;
        }
        let hadamard = rotation
            .map(|region| {
                ops.add_shader(include_bytes!("../../shaders/bin/bonsai_hadamard.spv"))
                    .map(|pipeline| (pipeline, region))
            })
            .transpose()?;
        let mut buffers = UploadedBuffers::new(context);
        if context.is_apple_integrated() {
            let matrices = collect_file_weight_slices(model);
            let slices = matrices
                .iter()
                .map(|bytes| bytes.as_ref())
                .collect::<Vec<_>>();
            let mapped = super::file_weights::FileWeights::streaming(
                context,
                model.mapped_file.clone(),
                Some(&slices),
            )?;
            buffers.set_mapped(mapped);
        }
        let mut layers = Vec::with_capacity(model.layers.len());

        for (layer_index, layer) in model.layers.iter().enumerate() {
            let attention_norm_buffer = buffers.upload_f32(&layer.attn_norm)?;
            let attention_norm = ops.bind_buffers(&[attention_norm_buffer])?;

            let attention = if physical_types[layer_index] {
                let wqkv = required_weight(layer.wqkv.as_ref(), layer_index, "attn_qkv")?;
                let gate = required_weight(layer.wqkv_gate.as_ref(), layer_index, "attn_gate")?;
                let beta = required_weight(layer.ssm_beta.as_ref(), layer_index, "ssm_beta")?;
                let alpha = required_weight(layer.ssm_alpha.as_ref(), layer_index, "ssm_alpha")?;
                let output = required_weight(layer.ssm_out.as_ref(), layer_index, "ssm_out")?;
                let qkv_gate_beta = bind_weight_group(
                    &mut ops,
                    &mut buffers,
                    [
                        (wqkv, "Qwen3.5 recurrent QKV"),
                        (gate, "Qwen3.5 recurrent gate"),
                        (beta, "Qwen3.5 recurrent beta"),
                    ],
                )?;
                let alpha = bind_weight(&mut ops, &mut buffers, alpha, "Qwen3.5 recurrent alpha")?;
                let conv_weight = layer.ssm_conv1d.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} convolution weight"
                    ))
                })?;
                let conv_buffer = buffers.upload_f32(conv_weight)?;
                let convolution = ops.bind_buffers(&[conv_buffer])?;
                let dt = layer.ssm_dt.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} SSM dt bias"
                    ))
                })?;
                let a = layer.ssm_a.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} SSM A"
                    ))
                })?;
                let norm = layer.ssm_norm.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} SSM norm"
                    ))
                })?;
                let ssm_buffers = [
                    buffers.upload_f32(dt)?,
                    buffers.upload_f32(a)?,
                    buffers.upload_f32(norm)?,
                ];
                let ssm = ops.bind_buffers(&ssm_buffers)?;
                let output =
                    bind_weight(&mut ops, &mut buffers, output, "Qwen3.5 recurrent output")?;
                AttentionBindings::Recurrent(RecurrentBindings {
                    qkv_gate_beta,
                    alpha,
                    convolution,
                    ssm,
                    output,
                })
            } else {
                let wq = required_weight(layer.wq.as_ref(), layer_index, "attn_q")?;
                let wk = required_weight(layer.wk.as_ref(), layer_index, "attn_k")?;
                let wv = required_weight(layer.wv.as_ref(), layer_index, "attn_v")?;
                let wo = required_weight(layer.wo.as_ref(), layer_index, "attn_output")?;
                let qkv = bind_weight_group(
                    &mut ops,
                    &mut buffers,
                    [
                        (wq, "Qwen3.5 dense Q"),
                        (wk, "Qwen3.5 dense K"),
                        (wv, "Qwen3.5 dense V"),
                    ],
                )?;
                let q_norm = layer.attn_q_norm.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} Q norm"
                    ))
                })?;
                let k_norm = layer.attn_k_norm.as_ref().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "missing Qwen3.5 layer {layer_index} K norm"
                    ))
                })?;
                let prepare_buffers = [buffers.upload_f32(q_norm)?, buffers.upload_f32(k_norm)?];
                let prepare = ops.bind_buffers(&prepare_buffers)?;
                let output = bind_weight(&mut ops, &mut buffers, wo, "Qwen3.5 dense output")?;
                AttentionBindings::Dense(DenseBindings {
                    qkv,
                    prepare,
                    output,
                })
            };

            let post_norm_buffer = buffers.upload_f32(&layer.attn_post_norm)?;
            let post_attention_norm = ops.bind_buffers(&[post_norm_buffer])?;
            let ffn = if let Some(cfg) = &config.moe {
                let moe = layer
                    .moe
                    .as_ref()
                    .ok_or_else(|| VulkanError::UnsupportedShape("missing MoE weights".into()))?;
                validate_moe(moe, cfg, config.n_embd).map_err(VulkanError::UnsupportedShape)?;
                if let Some((gate_format, down_format)) = device_moe_formats(moe) {
                    let gate_up_ranges = [
                        buffers.upload_or_import_mapped(moe.gate_exps)?,
                        buffers.upload_or_import_mapped(moe.up_exps)?,
                    ];
                    let gate_up = ops.bind_weight_ranges(&gate_up_ranges, &[gate_format; 2])?;
                    let down_range = buffers.upload_or_import_mapped(moe.down_exps)?;
                    let down = ops.bind_weight_ranges(&[down_range], &[down_format])?;
                    let router = bind_weight(&mut ops, &mut buffers, &moe.gate_inp, "MoE router")?;
                    let shared = if cfg.n_ff_shexp > 0 {
                        let gate_weight =
                            Weight::from_quantized(crate::ops::kernel::QuantizedTensor::F32 {
                                data: moe.gate_inp_shexp.as_ref().unwrap().clone(),
                                n_in: config.n_embd,
                                n_out: 1,
                            });
                        Some(SharedExpertBindings {
                            gate: bind_weight(
                                &mut ops,
                                &mut buffers,
                                &gate_weight,
                                "shared expert gate",
                            )?,
                            gate_up: bind_weight_group(
                                &mut ops,
                                &mut buffers,
                                [
                                    (
                                        moe.gate_shexp.as_ref().unwrap(),
                                        "shared expert gate projection",
                                    ),
                                    (moe.up_shexp.as_ref().unwrap(), "shared expert up"),
                                ],
                            )?,
                            down: bind_weight(
                                &mut ops,
                                &mut buffers,
                                moe.down_shexp.as_ref().unwrap(),
                                "shared expert down",
                            )?,
                        })
                    } else {
                        None
                    };
                    FfnBindings::Moe(MoeBindings {
                        router,
                        gate_up,
                        down,
                        gate_format,
                        down_format,
                        shared,
                    })
                } else {
                    FfnBindings::MoeHostRouted(moe::MoeBindings::new(
                        &mut ops,
                        &mut buffers,
                        moe,
                        *cfg,
                    )?)
                }
            } else {
                FfnBindings::Dense {
                    gate_up: bind_weight_group(
                        &mut ops,
                        &mut buffers,
                        [
                            (
                                required_weight(layer.ffn_gate.as_ref(), layer_index, "FFN gate")?,
                                "Qwen3.5 FFN gate",
                            ),
                            (
                                required_weight(layer.ffn_up.as_ref(), layer_index, "FFN up")?,
                                "Qwen3.5 FFN up",
                            ),
                        ],
                    )?,
                    down: bind_weight(
                        &mut ops,
                        &mut buffers,
                        required_weight(layer.ffn_down.as_ref(), layer_index, "FFN down")?,
                        "Qwen3.5 FFN down",
                    )?,
                }
            };
            layers.push(LayerBindings {
                attention_norm,
                attention,
                post_attention_norm,
                ffn,
            });
        }

        let mhc = if let Some(routing) = routing {
            let m = routing.settings;
            if config.moe.is_some()
                || m.start >= m.end
                || m.end > model.layers.len()
                || routing.routers.len() != m.end - m.start
            {
                return Err(VulkanError::UnsupportedShape(
                    "invalid Loop stream routing layout".into(),
                ));
            }
            let norm_buffer = buffers.upload_f32(&vec![1.; config.n_embd * m.streams])?;
            let norm = ops.bind_buffers(&[norm_buffer])?;
            let mut routers = Vec::with_capacity(routing.routers.len());
            for pair in routing.routers {
                let mut bind_router = |r: &crate::models::sensenova_loop::Router<'_>| -> Result<MhcRouterBindings, VulkanError> {
                    let projection = bind_weight(&mut ops, &mut buffers, &r.weight, "Loop mHC router")?;
                    let bias_buffer = buffers.upload_f32(&r.bias)?;
                    Ok(MhcRouterBindings { projection, bias: ops.bind_buffers(&[bias_buffer])? })
                };
                routers.push([bind_router(&pair.0)?, bind_router(&pair.1)?]);
            }
            Some(MhcBindings {
                start: m.start,
                end: m.end,
                norm,
                routers,
                rope: routing.rope.cloned(),
                shape: MhcShape {
                    width: config.n_embd,
                    streams: m.streams,
                    iterations: m.iterations,
                    fixed_identity: m.fixed_identity,
                    pre_scale: m.pre_scale,
                },
            })
        } else {
            None
        };

        let output_norm_buffer = buffers.upload_f32(&model.output_norm)?;
        let output_norm = ops.bind_buffers(&[output_norm_buffer])?;
        let output = if features_only {
            None
        } else {
            Some(bind_weight(
                &mut ops,
                &mut buffers,
                &model.output_weight,
                "Qwen3.5 output",
            )?)
        };
        // The draft head, when the checkpoint has one. It is a dense block
        // of its own with a KV cache of its own. A head whose weights the
        // device cannot hold stays on the CPU: the target still runs here.
        let mtp = match model.mtp.as_ref() {
            Some(mtp) => match bind_mtp_weights(&mut ops, &mut buffers, mtp, &model.output_norm) {
                Ok(bindings) => Some(bindings),
                Err(error) => {
                    eprintln!(
                        "[GPU] Qwen3.5 Vulkan draft head unavailable: {error}. The head runs on the CPU."
                    );
                    None
                }
            },
            None => None,
        };
        let dense_kv = config
            .n_head_kv
            .checked_mul(config.n_embd_head())
            .ok_or(VulkanError::OutOfMemory)?;
        let delta_count = layer_count
            .checked_mul(dense_kv)
            .and_then(|count| count.checked_mul(max_rows))
            .ok_or(VulkanError::OutOfMemory)?;
        let conv_count = layer_count
            .checked_mul(config.ssm_d_conv)
            .and_then(|count| count.checked_mul(config.conv_dim()))
            .ok_or(VulkanError::OutOfMemory)?;
        let ssm_count = layer_count
            .checked_mul(config.ssm_dt_rank)
            .and_then(|count| count.checked_mul(config.head_v_dim()))
            .and_then(|count| count.checked_mul(config.head_v_dim()))
            .ok_or(VulkanError::OutOfMemory)?;
        let vocab = config.vocab_size;
        let rope_dim = config.rope_dimension_count;

        let normed_count = qwen35_product("normed rows", &[max_rows, config.n_embd])?;
        // The rows a speculative verification may project: the draft head's
        // own rows, or the count the caller asked for.
        let logits_rows_count = qwen35_product("row logits", &[row_logits, vocab])?;

        Ok(Some(Self {
            context,
            ops,
            _buffers: buffers,
            layers,
            plan,
            host_cuts,
            add_norm_epsilon,
            interleaved_mrope: model.interleaved_mrope || mhc.is_some() || loop_interleaved_mrope,
            mhc,
            mtp,
            output_norm,
            output,
            layout,
            hadamard,
            config,
            capacity,
            max_rows,
            #[cfg(test)]
            fail_after_row: None,
            commit_state: TokenCommitState::new(0, capacity),
            rope: vec![0.0; qwen35_product("mRoPE rows", &[rope_dim, max_rows])?],
            logits: vec![0.0; if features_only { 0 } else { vocab }],
            collect_normed: false,
            collect_logits: false,
            collect_capture: false,
            capture_after: Vec::new(),
            captured: Vec::new(),
            normed_rows: vec![0.0; normed_count],
            logits_rows: vec![0.0; logits_rows_count],
            k_delta: vec![0.0; delta_count],
            v_delta: vec![0.0; delta_count],
            conv_state: vec![0.0; conv_count],
            ssm_state: vec![0.0; ssm_count],
            host_state: true,
            long_submission: false,
        }))
    }

    pub(crate) fn forward_token<'a>(
        &'a mut self,
        input: &[f32],
        cache_position: usize,
        mrope_position: [usize; 4],
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        self.forward_chunk(input, cache_position, &[mrope_position], 1)
    }

    /// [`Self::forward_token`] through a loop's host cuts; `boundary` is
    /// the host side of every cut the session has.
    pub(crate) fn forward_token_with<'a>(
        &'a mut self,
        input: &[f32],
        cache_position: usize,
        mrope_position: [usize; 4],
        boundary: Option<&mut dyn LoopBoundary>,
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        self.forward_chunk_with(input, cache_position, &[mrope_position], 1, boundary)
    }

    pub(crate) fn forward_chunk<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        positions: &[[usize; 4]],
        rows: usize,
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        self.forward_prefill_chunk(input, base_position, positions, rows, false)
    }

    /// [`Self::forward_chunk`] through a loop's host cuts.
    pub(crate) fn forward_chunk_with<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        positions: &[[usize; 4]],
        rows: usize,
        boundary: Option<&mut dyn LoopBoundary>,
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        self.forward_prefill_chunk_with(input, base_position, positions, rows, false, boundary)
    }

    pub(crate) fn streaming_enabled(&self) -> bool {
        self.ops.streaming_enabled()
    }

    pub(crate) fn forward_prefill_chunk<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        positions: &[[usize; 4]],
        rows: usize,
        intermediate: bool,
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        self.forward_prefill_chunk_with(input, base_position, positions, rows, intermediate, None)
    }

    /// [`Self::forward_prefill_chunk`] through a loop's host cuts: the
    /// session hands the residual stream to `boundary` at the top of every
    /// cut it has. A session with cuts and no boundary refuses the chunk --
    /// running it would skip the boundary work and answer something else.
    pub(crate) fn forward_prefill_chunk_with<'a>(
        &'a mut self,
        input: &[f32],
        base_position: usize,
        positions: &[[usize; 4]],
        rows: usize,
        intermediate: bool,
        boundary: Option<&mut dyn LoopBoundary>,
    ) -> Result<Qwen35GpuChunkResult<'a>, VulkanError> {
        if !self.host_cuts.is_empty() && boundary.is_none() {
            return Err(VulkanError::UnsupportedShape(
                "the loop cuts to the host, but no boundary was given".into(),
            ));
        }
        // Intermediate streaming chunks must still return every KV and
        // recurrent delta for Auto recovery. Only the last row is sampled.
        let count = qwen35_product(
            "KV delta",
            &[
                self.config.n_layer_impl(),
                rows,
                self.config.n_head_kv,
                self.config.n_embd_head(),
            ],
        )?;
        if let Err(error) = self.commit_state.begin(base_position, rows) {
            self.commit_state.abort();
            return Err(VulkanError::UnsupportedShape(error));
        }
        if let Err(error) = self.forward_chunk_inner(
            input,
            base_position,
            positions,
            rows,
            false,
            intermediate,
            boundary,
        ) {
            self.commit_state.abort();
            return Err(error);
        }
        let (k_delta, v_delta, conv_state, ssm_state): (&[f32], &[f32], &[f32], &[f32]) =
            if self.host_state {
                (
                    &self.k_delta[..count],
                    &self.v_delta[..count],
                    &self.conv_state,
                    &self.ssm_state,
                )
            } else {
                (&[], &[], &[], &[])
            };
        Ok(Qwen35GpuChunkResult {
            logits: if intermediate { &[] } else { &self.logits },
            normed: if self.collect_normed || self.mhc.is_some() {
                &self.normed_rows[..rows * self.config.n_embd]
            } else {
                &[]
            },
            logits_rows: if self.collect_logits {
                &self.logits_rows[..rows * self.config.vocab_size]
            } else {
                &[]
            },
            k_delta,
            v_delta,
            conv_state,
            ssm_state,
        })
    }

    fn record_weights(
        &self,
        commands: &TokenCommands<'_>,
        bindings: Projection,
        input: ArenaRegion,
        outputs: &[(ArenaRegion, usize)],
        n_in: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let outputs = outputs
            .iter()
            .map(|&(region, width)| {
                Ok((
                    region,
                    width,
                    width.checked_mul(4).ok_or(VulkanError::OutOfMemory)?,
                ))
            })
            .collect::<Result<Vec<_>, VulkanError>>()?;
        let input = if let Some(map) = bindings.input_map {
            let (pipeline, target) = self
                .hadamard
                .ok_or_else(|| VulkanError::UnsupportedShape("missing Hadamard pipeline".into()))?;
            let count = qwen35_product("Hadamard input", &[rows, n_in])?;
            let push = [
                self.ops.f32_word(input, count, "Hadamard input")?,
                self.ops.f32_word(target, count, "Hadamard output")?,
                n_in as u32,
            ];
            self.ops.record_custom(
                commands,
                pipeline,
                Some(map),
                &push,
                [
                    (n_in / crate::models::qwen35::bonsai::BLOCK) as u32,
                    rows as u32,
                    1,
                ],
            )?;
            target
        } else {
            input
        };
        self.ops.record_weight_matmul_rows(
            commands,
            bindings.weights,
            input,
            self.layout.q8,
            self.layout.q8_scales,
            self.layout.q4_1_input_sums,
            self.layout.q8k,
            self.layout.q8k_scales,
            &outputs,
            n_in,
            rows,
            n_in,
        )
    }

    fn record_weight_group<const N: usize>(
        &self,
        commands: &TokenCommands<'_>,
        bindings: WeightBindings<N>,
        input: ArenaRegion,
        outputs: [(ArenaRegion, usize); N],
        n_in: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        match bindings {
            WeightBindings::Grouped(bindings) => {
                self.record_weights(commands, bindings, input, &outputs, n_in, rows)
            }
            WeightBindings::Split(bindings) => {
                for (bindings, output) in bindings.into_iter().zip(outputs) {
                    self.record_weights(commands, bindings, input, &[output], n_in, rows)?;
                }
                Ok(())
            }
        }
    }

    /// The recurrent layer's projection: the queries, the keys and the
    /// values, the gate, and the two state coefficients.
    ///
    /// These are the rows the recurrent state update consumes. They are the
    /// expensive half of the update -- they read the layer's weights -- so a
    /// rollback keeps them instead of computing them again.
    fn record_recurrent_projection(
        &self,
        commands: &TokenCommands<'_>,
        recurrent: &RecurrentBindings,
        input: ArenaRegion,
        rows: usize,
        out: RecurrentProjection,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let value_heads = config.ssm_dt_rank;
        self.record_weight_group(
            commands,
            recurrent.qkv_gate_beta,
            input,
            [
                (out.qkv, config.conv_dim()),
                (out.z, config.value_dim()),
                (out.beta, value_heads),
            ],
            config.n_embd,
            rows,
        )?;
        self.record_weights(
            commands,
            recurrent.alpha,
            input,
            &[(out.alpha, value_heads)],
            config.n_embd,
            rows,
        )
    }

    /// The recurrent layer's state update: the short convolution and the
    /// SSM scan.
    ///
    /// The layer's output is not part of it: the output projection and the
    /// feed-forward below the attention feed the *next* layer, and a
    /// rollback that only puts the state back does not need them. That is
    /// what lets the rollback replay the recurrent layers alone.
    ///
    /// `projection` is where the layer's projections are: the forward
    /// writes them into the capture, a rollback reads them back from it.
    fn record_recurrent_state_update(
        &self,
        commands: &TokenCommands<'_>,
        layer_index: usize,
        recurrent: &RecurrentBindings,
        projection: RecurrentProjection,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let conv_dim = config.conv_dim();
        let key_dim = config.key_dim();
        let value_dim = config.value_dim();
        let value_heads = config.ssm_dt_rank;
        let recurrent_head_dim = config.head_v_dim();
        let layer_count = config.n_layer_impl();
        self.ops.record_qwen35_recurrent_conv(
            commands,
            recurrent.convolution,
            projection.qkv,
            self.layout.q,
            self.layout.k,
            self.layout.v,
            self.layout.conv_state,
            layer_index,
            layer_count,
            conv_dim,
            key_dim,
            value_dim,
            config.ssm_d_conv,
            config.ssm_n_group,
            value_heads,
            recurrent_head_dim,
            config.norm_eps,
            rows,
            // Stream routing and the host-cut loops name the formula their
            // upstream uses; the plain trunk keeps the llama.cpp one.
            self.mhc.is_some() || self.add_norm_epsilon,
        )?;
        self.ops.record_qwen35_recurrent_ssm_layout(
            commands,
            recurrent.ssm,
            self.layout.q,
            self.layout.k,
            self.layout.v,
            projection.z,
            projection.beta,
            projection.alpha,
            self.layout.attn,
            self.layout.ssm_state,
            layer_index,
            layer_count,
            config.ssm_n_group,
            value_heads,
            recurrent_head_dim,
            config.norm_eps,
            rows,
            self.mhc.is_some(),
            // Qwen3.5's GDN gates its output with a silu. Qwen4's gates
            // it with a sigmoid, and Qwen4 does not come through here.
            false,
        )
    }

    /// The captured projections of one recurrent layer.
    ///
    /// The capture has one slot per recurrent layer, in the order the
    /// layers run, and each slot holds the layer's projections for every
    /// row of the chunk.
    fn capture_projection(&self, recurrent_index: usize) -> RecurrentProjection {
        let config = &self.config;
        RecurrentProjection {
            qkv: self.capture_block(self.layout.capture_qkv, recurrent_index, config.conv_dim()),
            z: self.capture_block(self.layout.capture_z, recurrent_index, config.value_dim()),
            beta: self.capture_block(
                self.layout.capture_beta,
                recurrent_index,
                config.ssm_dt_rank,
            ),
            alpha: self.capture_block(
                self.layout.capture_alpha,
                recurrent_index,
                config.ssm_dt_rank,
            ),
        }
    }

    /// One recurrent layer's slot in a capture region.
    fn capture_block(
        &self,
        region: ArenaRegion,
        recurrent_index: usize,
        width: usize,
    ) -> ArenaRegion {
        let rows = self.max_rows;
        let stride = rows * width * 4;
        ArenaRegion {
            offset: region.offset + recurrent_index * stride,
            size: stride,
        }
    }

    fn record_moe(
        &self,
        commands: &TokenCommands<'_>,
        bindings: MoeBindings,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let cfg = self.config.moe.as_ref().expect("validated MoE config");
        let l = self.layout;
        let width = self.config.n_embd;
        self.record_weights(
            commands,
            bindings.router,
            l.normed,
            &[(l.router_logits, cfg.n_expert)],
            width,
            rows,
        )?;
        self.ops.record_qwen35_moe_route(
            commands,
            l.router_logits,
            l.router_probs,
            l.expert_ids,
            l.expert_weights,
            l.expert_weights_norm,
            cfg.n_expert,
            cfg.n_expert_used,
            cfg.weights_scale,
            rows,
        )?;
        let prepared = |format: GpuWeightFormat| ExpertQ8 {
            codes: if format.uses_q8k_activation() {
                l.q8k
            } else {
                l.q8
            },
            scales: if format.uses_q8k_activation() {
                l.q8k_scales
            } else {
                l.q8_scales
            },
            sums: format
                .uses_block_q8_activation()
                .then_some(l.q4_1_input_sums),
        };
        let gate_all_slots = bindings.gate_format.uses_q8k_activation()
            || bindings.gate_format.uses_block_q8_activation();
        if gate_all_slots {
            let prepared = prepared(bindings.gate_format);
            self.ops
                .record_quantize_experts(commands, l.normed, prepared, width, rows)?;
            self.ops
                .record_selected_all_slots_prequantized_matmul_rows(
                    commands,
                    bindings.gate_up,
                    prepared,
                    &[
                        (
                            l.expert_gate,
                            cfg.n_ff_exp,
                            cfg.n_expert_used * cfg.n_ff_exp * 4,
                        ),
                        (
                            l.expert_up,
                            cfg.n_ff_exp,
                            cfg.n_expert_used * cfg.n_ff_exp * 4,
                        ),
                    ],
                    width,
                    rows,
                    ExpertSelection {
                        ids: l.expert_ids,
                        count: cfg.n_expert,
                        used: cfg.n_expert_used,
                        slot: 0,
                    },
                    ExpertActivationLayout::Shared,
                    None,
                )?;
        } else {
            for slot in 0..cfg.n_expert_used {
                let outputs = [
                    (
                        l.expert_gate.shifted(slot * cfg.n_ff_exp * 4),
                        cfg.n_ff_exp,
                        cfg.n_expert_used * cfg.n_ff_exp * 4,
                    ),
                    (
                        l.expert_up.shifted(slot * cfg.n_ff_exp * 4),
                        cfg.n_ff_exp,
                        cfg.n_expert_used * cfg.n_ff_exp * 4,
                    ),
                ];
                self.ops.record_selected_weight_matmul_rows(
                    commands,
                    bindings.gate_up,
                    l.normed,
                    l.q8,
                    l.q8_scales,
                    l.q4_1_input_sums,
                    l.q8k,
                    l.q8k_scales,
                    &outputs,
                    width,
                    rows,
                    width,
                    Some(ExpertSelection {
                        ids: l.expert_ids,
                        count: cfg.n_expert,
                        used: cfg.n_expert_used,
                        slot,
                    }),
                )?;
            }
        }
        self.ops.record_silu_mul_rows_into(
            commands,
            l.expert_gate,
            l.expert_up,
            l.expert_gate,
            cfg.n_ff_exp,
            rows * cfg.n_expert_used,
            false,
        )?;
        let down_all_slots = bindings.down_format.uses_q8k_activation()
            || bindings.down_format.uses_block_q8_activation();
        if down_all_slots {
            let prepared = prepared(bindings.down_format);
            self.ops.record_quantize_experts(
                commands,
                l.expert_gate,
                prepared,
                cfg.n_ff_exp,
                rows * cfg.n_expert_used,
            )?;
            self.ops
                .record_selected_all_slots_prequantized_matmul_rows(
                    commands,
                    bindings.down,
                    prepared,
                    &[(l.expert_down, width, cfg.n_expert_used * width * 4)],
                    cfg.n_ff_exp,
                    rows,
                    ExpertSelection {
                        ids: l.expert_ids,
                        count: cfg.n_expert,
                        used: cfg.n_expert_used,
                        slot: 0,
                    },
                    ExpertActivationLayout::PerSlot,
                    None,
                )?;
        } else {
            for slot in 0..cfg.n_expert_used {
                self.ops.record_selected_weight_matmul_rows(
                    commands,
                    bindings.down,
                    l.expert_gate.shifted(slot * cfg.n_ff_exp * 4),
                    l.q8,
                    l.q8_scales,
                    l.q4_1_input_sums,
                    l.q8k,
                    l.q8k_scales,
                    &[(
                        l.expert_down.shifted(slot * width * 4),
                        width,
                        cfg.n_expert_used * width * 4,
                    )],
                    cfg.n_ff_exp,
                    rows,
                    cfg.n_expert_used * cfg.n_ff_exp,
                    Some(ExpertSelection {
                        ids: l.expert_ids,
                        count: cfg.n_expert,
                        used: cfg.n_expert_used,
                        slot,
                    }),
                )?;
            }
        }
        if let Some(shared) = bindings.shared {
            self.record_weights(
                commands,
                shared.gate,
                l.normed,
                &[(l.shared_gate, 1)],
                width,
                rows,
            )?;
            self.record_weight_group(
                commands,
                shared.gate_up,
                l.normed,
                [(l.ffn_gate, cfg.n_ff_shexp), (l.ffn_up, cfg.n_ff_shexp)],
                width,
                rows,
            )?;
            self.ops.record_silu_mul_rows_into(
                commands,
                l.ffn_gate,
                l.ffn_up,
                l.ffn_gate,
                cfg.n_ff_shexp,
                rows,
                false,
            )?;
            self.record_weights(
                commands,
                shared.down,
                l.ffn_gate,
                &[(l.down, width)],
                cfg.n_ff_shexp,
                rows,
            )?;
        }
        self.ops.record_qwen35_moe_reduce(
            commands,
            l.x,
            l.expert_down,
            l.expert_weights,
            l.down,
            l.shared_gate,
            width,
            cfg.n_expert_used,
            rows,
            bindings.shared.is_some(),
        )
    }

    /// Submit the recorded dispatches before a trace reads the arena.
    ///
    /// On a device with its own memory the arena is copied into a staging
    /// buffer by the device and the read waits for that copy. On a device
    /// that shares the host memory the arena is mapped, and the host copy
    /// would read whatever the last submission left there -- the values of
    /// the previous visit, not the ones the recorded commands produce.
    #[cfg(feature = "parity-trace")]
    fn submit_before_trace(&self, commands: &mut TokenCommands<'_>) -> Result<(), VulkanError> {
        if self.ops.arena_needs_staging() {
            // The host reads what this submission writes.
            commands.host_reads_arena();
            commands.submit_and_reopen()?;
        }
        Ok(())
    }

    /// Read a region back and record it as a checkpoint.
    ///
    /// The read goes through the command buffer the caller is recording into:
    /// the submission lock is not reentrant, so a read that began a second
    /// command buffer would be a self-deadlock (it used to hang the process).
    #[cfg(feature = "parity-trace")]
    fn trace_region(
        &self,
        commands: &mut TokenCommands<'_>,
        name: &str,
        layer: Option<usize>,
        step: usize,
        region: ArenaRegion,
        count: usize,
        ids: bool,
    ) -> Result<(), VulkanError> {
        if crate::parity_trace::enabled(name) {
            let mut values = vec![0.0; count];
            self.submit_before_trace(commands)?;
            commands.read_f32_region(&self.ops, region, &mut values)?;
            if ids {
                for value in &mut values {
                    *value = value.to_bits() as f32;
                }
            }
            crate::parity_trace::checkpoint_at(name, layer, Some(step), &[count], &values)
                .map_err(|e| VulkanError::UnsupportedShape(e.to_string()))?;
        }
        Ok(())
    }

    #[cfg(feature = "parity-trace")]
    fn trace_rows(
        &self,
        commands: &mut TokenCommands<'_>,
        name: &str,
        layer: Option<usize>,
        region: ArenaRegion,
        rows: usize,
        width: usize,
    ) -> Result<(), VulkanError> {
        let mut values = vec![0.; rows * width];
        self.submit_before_trace(commands)?;
        commands.read_f32_region(&self.ops, region, &mut values)?;
        crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
            name,
            layer,
            &[rows, width],
            &values,
        ));
        Ok(())
    }

    fn mhc_regions(&self, branch: ArenaRegion) -> MhcRegions {
        MhcRegions {
            branch,
            residual: self.layout.mhc_residual,
            logits: self.layout.mhc_logits,
            post: self.layout.mhc_post,
            mix: self.layout.mhc_mix,
        }
    }

    fn record_mhc_route(
        &self,
        commands: &TokenCommands<'_>,
        mhc: &MhcBindings,
        router: MhcRouterBindings,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let width = mhc.shape.width * mhc.shape.streams;
        self.ops.record_rms_norm_rows(
            commands,
            mhc.norm,
            self.layout.mhc_residual,
            self.layout.mhc_normed,
            width,
            1e-6,
            rows,
            width,
            width,
        )?;
        let outputs = 2 * mhc.shape.streams
            + if mhc.shape.fixed_identity {
                0
            } else {
                mhc.shape.streams * mhc.shape.streams
            };
        self.record_weights(
            commands,
            router.projection,
            self.layout.mhc_normed,
            &[(self.layout.mhc_logits, outputs)],
            width,
            rows,
        )?;
        self.ops.record_mhc(
            commands,
            router.bias,
            1,
            self.mhc_regions(self.layout.x),
            mhc.shape,
            rows,
        )
    }

    /// The device KV cache has one slot per dense visit and a final slot for
    /// the draft head. Deltas keep their logical layer indices for the CPU shadow.
    fn record_gated_attention(
        &self,
        commands: &TokenCommands<'_>,
        prepare: OperatorBindings,
        cache_slot: usize,
        logical_layer: usize,
        position: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let c = &self.config;
        let dim = c.n_embd_head();
        let kv_row_bytes = qwen35_product("KV row bytes", &[c.n_head_kv, dim, 4])?;
        let cache_offset =
            qwen35_product("KV slot offset", &[cache_slot, self.capacity, kv_row_bytes])?;
        let delta_offset = qwen35_product("KV delta offset", &[logical_layer, rows, kv_row_bytes])?;
        let cache_offset = if self.layout.half_kv {
            cache_offset / 2
        } else {
            cache_offset
        };
        let k = self.layout.kv_k.shifted(cache_offset);
        let v = self.layout.kv_v.shifted(cache_offset);
        self.ops.record_qwen35_dense_prepare(
            commands,
            prepare,
            self.layout.raw_qkv,
            self.layout.raw_k,
            self.layout.v,
            self.layout.q,
            self.layout.z,
            k,
            v,
            self.layout.kv_delta_k.shifted(delta_offset),
            self.layout.kv_delta_v.shifted(delta_offset),
            self.layout.rope,
            0,
            1,
            position,
            self.capacity,
            c.n_head,
            c.n_head_kv,
            dim,
            c.rope_dimension_count,
            c.norm_eps,
            rows,
            self.layout.half_kv,
        )?;
        self.ops.record_qwen35_attention(
            commands,
            self.layout.q,
            self.layout.z,
            k,
            v,
            self.layout.attn,
            0,
            1,
            position,
            self.capacity,
            c.n_head,
            c.n_head_kv,
            dim,
            rows,
            self.layout.half_kv,
        )
    }

    pub(crate) fn enable_streaming(&mut self) -> Result<(), VulkanError> {
        self.ops.enable_stream_scan()
    }

    pub(crate) fn set_host_state(&mut self, enabled: bool) {
        self.host_state = enabled;
    }

    pub(crate) fn set_long_submission(&mut self, enabled: bool) {
        self.long_submission = enabled;
    }

    /// A stand-alone feature window has no continuation. Never publish its
    /// device state as a committed prefix, or copy unused shadows to the host.
    pub(crate) fn feature_window(
        &mut self,
        input: &[f32],
        positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, VulkanError> {
        let rows = positions.len();
        if self.output.is_some()
            || self.mhc.is_some()
            || !self.host_cuts.is_empty()
            || self.config.moe.is_some()
            || rows == 0
            || rows > self.capacity
            || rows > self.max_rows
        {
            return Err(VulkanError::UnsupportedShape(
                "expected one dense feature window".into(),
            ));
        }
        self.ops.enable_stream_scan()?;
        self.set_collect(true, false);
        self.forward_chunk_inner(input, 0, positions, rows, true, false, None)?;
        Ok(self.normed_rows[..input.len()].to_vec())
    }

    /// Hand the residual stream to the host at the top of `visit` and take
    /// it back: what has been recorded is submitted, so the device has run
    /// every visit before the cut; the boundary replaces the stream; the
    /// replacement is written up before a fresh command buffer continues.
    fn host_cut(
        &self,
        mut commands: TokenCommands<'static>,
        visit: usize,
        rows: usize,
        positions: &[[usize; 4]],
        boundary: &mut dyn LoopBoundary,
    ) -> Result<TokenCommands<'static>, VulkanError> {
        let width = self.config.n_embd;
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        let mut hidden = vec![0.0f32; rows * width];
        self.ops.read_f32_into(self.layout.x, &mut hidden)?;
        boundary
            .boundary(visit, &mut hidden, rows, positions)
            .map_err(VulkanError::UnsupportedShape)?;
        self.ops.write_f32(self.layout.x, &hidden)?;
        Ok(TokenCommands::begin(self.context)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_inner(
        &mut self,
        input: &[f32],
        cache_position: usize,
        positions: &[[usize; 4]],
        rows: usize,
        window: bool,
        intermediate: bool,
        mut boundary: Option<&mut dyn LoopBoundary>,
    ) -> Result<(), VulkanError> {
        let config = &self.config;
        let _numerics = crate::ops::ScalarDispatchScope::new(config.reference_arithmetic());
        let input_count = qwen35_product("input rows", &[rows, config.n_embd])?;
        if rows > self.max_rows
            || positions.len() != rows
            || input.len() != input_count
            || input.iter().any(|v| !v.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid Qwen3.5 token input={} position={cache_position}/{}",
                input.len(),
                self.capacity
            )));
        }
        let layer_count = config.n_layer_impl();
        let head_dim = config.n_embd_head();
        let dense_q = config
            .n_head
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let dense_raw_q = dense_q.checked_mul(2).ok_or(VulkanError::OutOfMemory)?;
        let dense_kv = config
            .n_head_kv
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let delta_bytes = qwen35_product("KV delta bytes", &[layer_count, rows, dense_kv, 4])?;
        let key_dim = config.key_dim();
        let value_dim = config.value_dim();
        let conv_dim = config.conv_dim();
        let value_heads = config.ssm_dt_rank;
        let recurrent_head_dim = config.head_v_dim();

        // Staged transfers take the submission guard themselves, before
        // recording, so they happen before this chunk's command buffer is
        // taken.
        self.ops.write_f32(self.layout.x, input)?;
        if !window {
            self.ops.zero_region(self.layout.moe_status)?;
            // Recurrent layers have no dense delta; active rows change its layer stride.
            for region in [self.layout.kv_delta_k, self.layout.kv_delta_v] {
                self.ops.zero_region(ArenaRegion {
                    offset: region.offset,
                    size: delta_bytes,
                })?;
            }
        }
        #[cfg(test)]
        let failure = match self.fail_after_row.take() {
            Some(row) if row < rows => Some(row),
            Some(row) => {
                self.fail_after_row = Some(row - rows);
                None
            }
            None => None,
        };
        for (row, &position) in positions.iter().enumerate() {
            if let Some(rope) = self.mhc.as_ref().and_then(|m| m.rope.as_ref()) {
                rope.fill_coefficients(
                    &mut self.rope[row * config.rope_dimension_count
                        ..(row + 1) * config.rope_dimension_count],
                    position,
                    config.rope_dimension_sections,
                );
                continue;
            }
            fill_mrope_layout(
                &mut self.rope
                    [row * config.rope_dimension_count..(row + 1) * config.rope_dimension_count],
                position,
                config.rope_dimension_sections,
                config.rope_freq_base,
                self.interleaved_mrope,
            )
            .map_err(VulkanError::UnsupportedShape)?;
        }
        self.ops.write_f32(
            self.layout.rope,
            &self.rope[..rows * config.rope_dimension_count],
        )?;
        #[cfg(feature = "parity-trace")]
        if self.mhc.is_some() {
            crate::parity_trace::report(crate::parity_trace::checkpoint_rows(
                "loop.embedding",
                None,
                &[rows, config.n_embd],
                input,
            ));
        }
        let mut commands = TokenCommands::begin(self.context)?;

        // Flush once a chunk reaches this many dispatches. Recording every layer
        // of a chunk into one command buffer and submitting it as a single unit
        // produces wrong logits on Meteor Lake: the LM head then reads a hidden
        // state that never reflects the recorded layers. Chunking keeps each
        // submission short enough for the drivers to honour every dispatch.
        // On Apple silicon an idle host wait between every two layers is
        // expensive. The opt-in streaming path and device-state sessions can
        // use the longer submission. Explicit intermediate captures still close it.
        // The devices whose driver honours a long buffer take the long
        // submission; the wait between two submissions drains the pipeline,
        // and a hybrid model records about twenty-two dispatches per layer.
        //
        // Measured 2027-01-02 on an NVIDIA shared-memory machine (aarch64,
        // integrated GPU): a
        // MiniCPM-o 5.5 decode token records 22 dispatches per layer, and the
        // 16-dispatch limit split every token into 41 submissions. With the
        // long limit the same run submits 159 times for 48 tokens, the
        // answers are bit for bit the same, and the decode goes from 9.5 to
        // 11.5 tokens per second.
        let dispatch_limit = if (self.ops.streaming_enabled() || self.long_submission)
            && (self.context.device_name().starts_with("Apple M")
                || self.context.device_name().starts_with("NVIDIA"))
        {
            512
        } else {
            16
        };
        let mut chunk_start = self.ops.recorded_dispatch_count();
        // The per-layer diagnostic reads the environment once, not once per
        // layer: an environment lookup per layer would cost the decode
        // path something for a diagnostic nobody asked for.
        let layer_trace = std::env::var_os("RMI_QWEN35_LAYER_TRACE").is_some();
        // The recurrent layers in the order they run: the capture has one
        // slot for each of them.
        let mut recurrent_index = 0usize;
        let mut dense_index = 0usize;
        for (layer_index, &physical) in self.plan.iter().enumerate() {
            let bindings = &self.layers[physical];
            let routed = self
                .mhc
                .as_ref()
                .filter(|m| (m.start..m.end).contains(&physical));
            if self.host_cuts.contains(&layer_index) {
                // Unreachable through `forward_prefill_chunk_with`, which
                // checks the boundary once for the whole chunk; the check
                // here keeps this function honest on its own.
                let cut_boundary = boundary.as_mut().ok_or_else(|| {
                    VulkanError::UnsupportedShape(format!(
                        "the loop cuts at visit {layer_index}, but no boundary was given"
                    ))
                })?;
                commands = self.host_cut(commands, layer_index, rows, positions, *cut_boundary)?;
                chunk_start = self.ops.recorded_dispatch_count();
            }
            if self.ops.recorded_dispatch_count() - chunk_start >= dispatch_limit {
                commands = commands.flush()?;
                chunk_start = self.ops.recorded_dispatch_count();
            }
            // Diagnostic: one submission per layer, so the wall-clock of each
            // layer shows up on its own. The layer split costs a fence wait,
            // so the numbers are an upper bound on the layer's device time.
            let layer_started = if layer_trace {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Some(m) = routed {
                if physical == m.start {
                    self.ops.record_mhc(
                        &commands,
                        m.norm,
                        0,
                        self.mhc_regions(self.layout.x),
                        m.shape,
                        rows,
                    )?;
                }
                self.record_mhc_route(&commands, m, m.routers[physical - m.start][0], rows)?;
            }
            self.ops.record_rms_norm_rows(
                &commands,
                bindings.attention_norm,
                self.layout.x,
                self.layout.normed,
                config.n_embd,
                config.norm_eps,
                rows,
                config.n_embd,
                config.n_embd,
            )?;
            match bindings.attention {
                AttentionBindings::Dense(dense) => {
                    self.record_weight_group(
                        &commands,
                        dense.qkv,
                        self.layout.normed,
                        [
                            (self.layout.raw_qkv, dense_raw_q),
                            (self.layout.raw_k, dense_kv),
                            (self.layout.v, dense_kv),
                        ],
                        config.n_embd,
                        rows,
                    )?;
                    self.record_gated_attention(
                        &commands,
                        dense.prepare,
                        dense_index,
                        layer_index,
                        cache_position,
                        rows,
                    )?;
                    dense_index += 1;
                    self.record_weights(
                        &commands,
                        dense.output,
                        self.layout.attn,
                        &[(self.layout.projection, config.n_embd)],
                        dense_q,
                        rows,
                    )?;
                }
                AttentionBindings::Recurrent(recurrent) => {
                    #[cfg(test)]
                    let scan_rows = failure.map_or(rows, |row| row + 1);
                    #[cfg(not(test))]
                    let scan_rows = rows;
                    // The projections go into the capture when the caller
                    // wants them: a rollback replays the state update from
                    // them instead of reading the layer's weights again.
                    let projection = if self.collect_capture {
                        let captured = self.capture_projection(recurrent_index);
                        recurrent_index += 1;
                        captured
                    } else {
                        RecurrentProjection {
                            qkv: self.layout.raw_qkv,
                            z: self.layout.z,
                            beta: self.layout.beta,
                            alpha: self.layout.alpha,
                        }
                    };
                    self.record_recurrent_projection(
                        &commands,
                        &recurrent,
                        self.layout.normed,
                        scan_rows,
                        projection,
                    )?;
                    self.record_recurrent_state_update(
                        &commands,
                        layer_index,
                        &recurrent,
                        projection,
                        scan_rows,
                    )?;
                    #[cfg(feature = "parity-trace")]
                    if self.mhc.is_none()
                        && rows == 1
                        && crate::models::qwen35::trunk::trace::token_major()
                    {
                        for (name, region, count) in [
                            ("q_conv_predelta", self.layout.q, key_dim),
                            ("k_conv_predelta", self.layout.k, key_dim),
                            ("final_output", self.layout.attn, value_dim),
                        ] {
                            self.trace_region(
                                &mut commands,
                                &format!("{name}-{layer_index}"),
                                Some(layer_index),
                                cache_position,
                                region,
                                count,
                                false,
                            )?;
                        }
                    }
                    #[cfg(test)]
                    if let Some(row) = failure {
                        commands.submit_and_wait()?;
                        return Err(VulkanError::UnsupportedShape(format!(
                            "injected Qwen3.5 GPU failure after recurrent row {row}"
                        )));
                    }
                    self.record_weights(
                        &commands,
                        recurrent.output,
                        self.layout.attn,
                        &[(self.layout.projection, config.n_embd)],
                        value_dim,
                        rows,
                    )?;
                }
            }
            if let Some(m) = routed {
                self.ops.record_mhc(
                    &commands,
                    m.norm,
                    2,
                    self.mhc_regions(self.layout.projection),
                    m.shape,
                    rows,
                )?;
                self.record_mhc_route(&commands, m, m.routers[physical - m.start][1], rows)?;
            } else {
                self.ops.record_add_rows(
                    &commands,
                    self.layout.x,
                    self.layout.projection,
                    config.n_embd,
                    rows,
                )?;
            }
            self.ops.record_rms_norm_rows(
                &commands,
                bindings.post_attention_norm,
                self.layout.x,
                self.layout.normed,
                config.n_embd,
                config.norm_eps,
                rows,
                config.n_embd,
                config.n_embd,
            )?;
            #[cfg(feature = "parity-trace")]
            if self.mhc.is_none() && rows == 1 && crate::models::qwen35::trunk::trace::token_major()
            {
                for (name, region) in [
                    ("attn_residual", self.layout.x),
                    ("attn_post_norm", self.layout.normed),
                ] {
                    self.trace_region(
                        &mut commands,
                        &format!("{name}-{layer_index}"),
                        Some(layer_index),
                        cache_position,
                        region,
                        config.n_embd,
                        false,
                    )?;
                }
            }
            match &bindings.ffn {
                FfnBindings::Moe(moe) => self.record_moe(&commands, *moe, rows)?,
                FfnBindings::MoeHostRouted(moe) => {
                    commands = moe.forward(self, commands, rows, layer_index, cache_position)?;
                    chunk_start = self.ops.recorded_dispatch_count();
                }
                FfnBindings::Dense { gate_up, down } => {
                    self.record_weight_group(
                        &commands,
                        *gate_up,
                        self.layout.normed,
                        [
                            (self.layout.ffn_gate, config.n_ff),
                            (self.layout.ffn_up, config.n_ff),
                        ],
                        config.n_embd,
                        rows,
                    )?;
                    self.ops.record_silu_mul_rows(
                        &commands,
                        self.layout.ffn_gate,
                        self.layout.ffn_up,
                        config.n_ff,
                        rows,
                    )?;
                    self.record_weights(
                        &commands,
                        *down,
                        self.layout.ffn_gate,
                        &[(self.layout.down, config.n_embd)],
                        config.n_ff,
                        rows,
                    )?;
                    if let Some(m) = routed {
                        self.ops.record_mhc(
                            &commands,
                            m.norm,
                            2,
                            self.mhc_regions(self.layout.down),
                            m.shape,
                            rows,
                        )?;
                    } else {
                        self.ops.record_add_rows(
                            &commands,
                            self.layout.x,
                            self.layout.down,
                            config.n_embd,
                            rows,
                        )?;
                    }
                }
            }
            if let Some(m) = routed {
                if physical + 1 == m.end {
                    self.ops.record_mhc(
                        &commands,
                        m.norm,
                        3,
                        self.mhc_regions(self.layout.x),
                        m.shape,
                        rows,
                    )?;
                }
            }
            // The layer is done: the residual stream in `layout.x` is the
            // input of the next one. A consumer that needs an intermediate
            // representation reads it here, before the next layer overwrites
            // it.
            if let Some(layer_started) = layer_started {
                commands = commands.flush()?;
                eprintln!(
                    "qwen35.layer layer={layer_index} physical={physical} dispatches={} arena_bytes={} elapsed_us={}",
                    self.ops.recorded_dispatch_count() - chunk_start,
                    self.ops.arena().size,
                    layer_started.elapsed().as_micros()
                );
            }
            if let Some(slot) = self.capture_slot(layer_index + 1) {
                // The readback needs the dispatches of this layer to be
                // done, so the chunk is submitted and a fresh command buffer
                // takes over.
                // The host reads what this submission writes.
                commands.host_reads_arena();
                commands.submit_and_wait()?;
                let mut values = vec![0.0f32; rows * config.n_embd];
                self.ops.read_f32_into(self.layout.x, &mut values)?;
                self.captured[slot].extend_from_slice(&values);
                commands = TokenCommands::begin(self.context)?;
                chunk_start = self.ops.recorded_dispatch_count();
            }
            #[cfg(feature = "parity-trace")]
            if self.mhc.is_some() {
                let name = format!("loop.visit.{layer_index}");
                if crate::parity_trace::enabled(&name) {
                    let (region, width) = routed
                        .filter(|m| physical + 1 != m.end)
                        .map_or((self.layout.x, config.n_embd), |m| {
                            (self.layout.mhc_residual, config.n_embd * m.shape.streams)
                        });
                    self.trace_rows(&mut commands, &name, None, region, rows, width)?;
                }
            }
            #[cfg(feature = "parity-trace")]
            if self.mhc.is_none() && crate::models::qwen35::trunk::trace::token_major() {
                if rows != 1 {
                    return Err(VulkanError::UnsupportedShape(
                        "Vulkan parity tracing requires single-token chunks".into(),
                    ));
                }
                let name = format!("l_out-{layer_index}");
                self.trace_region(
                    &mut commands,
                    &name,
                    Some(layer_index),
                    cache_position,
                    self.layout.x,
                    config.n_embd,
                    false,
                )?;
                if let (Some(moe), FfnBindings::Moe(_)) = (&config.moe, &bindings.ffn) {
                    for (name, region, count, ids) in [
                        (
                            "ffn_moe_logits",
                            self.layout.router_logits,
                            moe.n_expert,
                            false,
                        ),
                        (
                            "ffn_moe_probs",
                            self.layout.router_probs,
                            moe.n_expert,
                            false,
                        ),
                        (
                            "ffn_moe_topk",
                            self.layout.expert_ids,
                            moe.n_expert_used,
                            true,
                        ),
                        (
                            "ffn_moe_weights_norm",
                            self.layout.expert_weights_norm,
                            moe.n_expert_used,
                            false,
                        ),
                    ] {
                        self.trace_region(
                            &mut commands,
                            name,
                            Some(layer_index),
                            cache_position,
                            region,
                            count,
                            ids,
                        )?;
                    }
                }
                if crate::parity_trace::enabled(&name) {
                    self.trace_rows(
                        &mut commands,
                        &name,
                        Some(layer_index),
                        self.layout.x,
                        rows,
                        config.n_embd,
                    )?;
                }
            }
        }

        let last_offset = (rows - 1) * config.n_embd * 4;
        let last = ArenaRegion {
            offset: self.layout.x.offset + last_offset,
            size: self.layout.x.size - last_offset,
        };
        // The MTP head reads the target's hidden state at every row of the
        // chunk: a draft chains from the row before it, and a catch-up
        // refreshes the head's cache from every committed row. Normalize all
        // of them when the caller collects rows, and always hand the rows
        // back so the caller can keep a hidden state per row.
        let collect_logits = self.collect_logits;
        let normalize_rows = self.mhc.is_some() || self.collect_normed || collect_logits;
        if normalize_rows {
            self.ops.record_rms_norm_rows(
                &commands,
                self.output_norm,
                self.layout.x,
                self.layout.normed,
                config.n_embd,
                config.norm_eps,
                rows,
                config.n_embd,
                config.n_embd,
            )?;
        } else {
            self.ops.record_rms_norm(
                &commands,
                self.output_norm,
                last,
                self.layout.normed,
                config.n_embd,
                config.norm_eps,
            )?;
        }
        let last_normed = ArenaRegion {
            offset: self.layout.normed.offset + last_offset,
            size: self.layout.normed.size - last_offset,
        };
        // `record_rms_norm` writes the last row at the base of the buffer;
        // the multi-row form leaves it at its own offset.
        let head_input = if collect_logits {
            self.layout.normed
        } else if self.mhc.is_some() || self.collect_normed {
            last_normed
        } else {
            self.layout.normed
        };
        let projection_rows = if collect_logits { rows } else { 1 };
        // Submit the chunk and keep the guard: the trace reads below go
        // through this command buffer, and the submission lock is not
        // reentrant.
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_reopen()?;
        #[cfg(feature = "parity-trace")]
        self.trace_region(
            &mut commands,
            "result_norm",
            None,
            cache_position,
            // The single-row form leaves the row at the base of the buffer;
            // the multi-row form leaves it at its own offset.
            if normalize_rows {
                last_normed
            } else {
                self.layout.normed
            },
            config.n_embd,
            false,
        )?;
        #[cfg(feature = "parity-trace")]
        if self.mhc.is_some() && crate::parity_trace::enabled("loop.norm") {
            self.trace_rows(
                &mut commands,
                "loop.norm",
                None,
                self.layout.normed,
                rows,
                config.n_embd,
            )?;
        }
        if let Some(output) = self.output.filter(|_| !intermediate) {
            // One projection for the whole chunk, or one for its last row. The
            // vocabulary matrix is the same either way; the batched form reads
            // it once instead of once per row.
            let output_region = if collect_logits {
                self.layout.logits_rows
            } else {
                self.layout.logits
            };
            self.record_weights(
                &commands,
                output,
                head_input,
                &[(output_region, config.vocab_size)],
                config.n_embd,
                projection_rows,
            )?;
            // The host reads what this submission writes.
            commands.host_reads_arena();
            // The vocabulary projection is the biggest read of a token, and
            // the submission that carries it is the one the host waits for.
            // `RMI_QWEN35_VOCAB_PROFILE=1` says how long it took, so the
            // projection's share of a decode step can be read off rather
            // than inferred from the weight's size.
            let vocab_started = std::time::Instant::now();
            commands.submit_and_reopen()?;
            if std::env::var_os("RMI_QWEN35_VOCAB_PROFILE").is_some() {
                eprintln!(
                    "[qwen35-vocab] the vocabulary projection's submit took {:.3} ms ({} columns)",
                    vocab_started.elapsed().as_secs_f64() * 1e3,
                    config.vocab_size,
                );
            }

            #[cfg(feature = "parity-trace")]
            {
                let traced = if collect_logits {
                    ArenaRegion {
                        offset: self.layout.logits_rows.offset + (rows - 1) * config.vocab_size * 4,
                        size: config.vocab_size * 4,
                    }
                } else {
                    self.layout.logits
                };
                self.trace_region(
                    &mut commands,
                    "result_output",
                    None,
                    cache_position,
                    traced,
                    config.vocab_size,
                    false,
                )?;
            }
            if collect_logits {
                let logits_count = qwen35_product("row logits", &[rows, config.vocab_size])?;
                commands.read_f32_region(
                    &self.ops,
                    self.layout.logits_rows,
                    &mut self.logits_rows[..logits_count],
                )?;
                self.logits.copy_from_slice(
                    &self.logits_rows[(rows - 1) * config.vocab_size..logits_count],
                );
            } else {
                commands.read_f32_region(&self.ops, self.layout.logits, &mut self.logits)?;
            }
        }
        if normalize_rows {
            commands.read_f32_region(
                &self.ops,
                self.layout.normed,
                &mut self.normed_rows[..input_count],
            )?;
        }
        #[cfg(feature = "parity-trace")]
        if self.mhc.is_some() {
            crate::parity_trace::report(crate::parity_trace::checkpoint_row(
                rows - 1,
                "loop.logits",
                None,
                &[1, self.logits.len()],
                &self.logits,
            ));
        }
        if window {
            if !normalize_rows
                || self.normed_rows[..input_count]
                    .iter()
                    .any(|v| !v.is_finite())
            {
                return Err(VulkanError::UnsupportedShape(
                    "non-finite feature window".into(),
                ));
            }
            return Ok(());
        }
        let delta_count = qwen35_product("KV delta", &[layer_count, rows, dense_kv])?;
        if self.host_state {
            commands.read_f32_region(
                &self.ops,
                self.layout.kv_delta_k,
                &mut self.k_delta[..delta_count],
            )?;
            commands.read_f32_region(
                &self.ops,
                self.layout.kv_delta_v,
                &mut self.v_delta[..delta_count],
            )?;
            commands.read_f32_region(&self.ops, self.layout.conv_state, &mut self.conv_state)?;
            commands.read_f32_region(&self.ops, self.layout.ssm_state, &mut self.ssm_state)?;
        }
        let mut hidden = vec![0.0; input_count];
        commands.read_f32_region(&self.ops, self.layout.x, &mut hidden)?;
        let mut moe_status = [0.0];
        commands.read_f32_region(&self.ops, self.layout.moe_status, &mut moe_status)?;
        let state_finite = !self.host_state
            || [
                &self.k_delta[..delta_count],
                &self.v_delta[..delta_count],
                &self.conv_state,
                &self.ssm_state,
            ]
            .into_iter()
            .all(all_finite);
        if moe_status[0].to_bits() != 0
            || !self.logits.iter().all(|value| value.is_finite())
            || !state_finite
            || hidden.iter().any(|v| !v.is_finite())
            || (normalize_rows
                && self.normed_rows[..input_count]
                    .iter()
                    .any(|v| !v.is_finite()))
        {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 Vulkan chunk produced non-finite output".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn commit_token(&mut self) {
        self.commit_state.commit();
    }

    /// Whether the draft head runs on the device.
    ///
    /// A checkpoint whose head the device cannot hold keeps the head on the
    /// CPU, so the caller has to ask before it hands the head over.
    pub(crate) fn has_mtp_head(&self) -> bool {
        self.mtp.is_some()
    }

    /// Run the draft head on the device.
    ///
    /// `embeddings` holds one embedding per row and `hidden` the hidden state
    /// of the position *before* each row's token: the head pairs the token at
    /// a position with the state of the position before it, the way the CPU
    /// trunk's head does.
    ///
    /// The rows run as one batch: the catch-up over a verification batch is
    /// one call here, not one call per row.
    ///
    /// `want_output` says whether the rows are sampled. A row that only
    /// fills the head's cache is never sampled, so it stops after the
    /// attention: neither the feed-forward nor the vocabulary projection
    /// reaches the cache.
    pub(crate) fn mtp_head(
        &mut self,
        embeddings: &[f32],
        hidden: &[f32],
        base_position: usize,
        want_output: bool,
    ) -> Result<Qwen35MtpHead, VulkanError> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(VulkanError::UnsupportedShape(
                "this checkpoint has no MTP draft head".into(),
            ));
        };
        let config = &self.config;
        let n_embd = config.n_embd;
        if n_embd == 0 || embeddings.len() % n_embd != 0 || hidden.len() != embeddings.len() {
            return Err(VulkanError::UnsupportedShape(format!(
                "invalid Qwen3.5 MTP head input: {} embeddings, {} hidden values",
                embeddings.len(),
                hidden.len()
            )));
        }
        let rows = embeddings.len() / n_embd;
        if rows == 0 || rows > self.max_rows {
            return Err(VulkanError::UnsupportedShape(format!(
                "Qwen3.5 MTP head batch of {rows} rows does not fit the chunk size {}",
                self.max_rows
            )));
        }
        if want_output && rows != 1 {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 MTP head samples one row at a time".into(),
            ));
        }
        let head_dim = config.n_embd_head();
        let dense_q = config
            .n_head
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let dense_kv = config
            .n_head_kv
            .checked_mul(head_dim)
            .ok_or(VulkanError::OutOfMemory)?;
        let dense_raw_q = dense_q.checked_mul(2).ok_or(VulkanError::OutOfMemory)?;
        let rope_dim = config.rope_dimension_count;

        self.ops.write_f32(self.layout.mtp_embed_in, embeddings)?;
        self.ops.write_f32(self.layout.mtp_hidden_in, hidden)?;
        for (row, position) in (base_position..base_position + rows).enumerate() {
            fill_mrope_layout(
                &mut self.rope[row * rope_dim..(row + 1) * rope_dim],
                [position, position, position, 0],
                config.rope_dimension_sections,
                config.rope_freq_base,
                self.interleaved_mrope,
            )
            .map_err(VulkanError::UnsupportedShape)?;
        }
        self.ops
            .write_f32(self.layout.rope, &self.rope[..rows * rope_dim])?;

        let mut commands = TokenCommands::begin(self.context)?;

        // The two norms write into the two halves of one buffer, so the
        // projection sees the normalized embedding and the normalized hidden
        // state side by side -- the concatenation the CPU trunk builds.
        self.ops.record_rms_norm_rows(
            &commands,
            mtp.enorm,
            self.layout.mtp_embed_in,
            self.layout.mtp_fused,
            n_embd,
            config.norm_eps,
            rows,
            n_embd,
            2 * n_embd,
        )?;
        let hidden_half = ArenaRegion {
            offset: self.layout.mtp_fused.offset + n_embd * 4,
            size: self.layout.mtp_fused.size - n_embd * 4,
        };
        self.ops.record_rms_norm_rows(
            &commands,
            mtp.hnorm,
            self.layout.mtp_hidden_in,
            hidden_half,
            n_embd,
            config.norm_eps,
            rows,
            n_embd,
            2 * n_embd,
        )?;
        self.record_weights(
            &commands,
            mtp.eh_proj,
            self.layout.mtp_fused,
            &[(self.layout.mtp_proj, n_embd)],
            2 * n_embd,
            rows,
        )?;

        // The attention block: the head's own weights, the head's own cache.
        self.ops.record_rms_norm_rows(
            &commands,
            mtp.attn_norm,
            self.layout.mtp_proj,
            self.layout.mtp_attn_input,
            n_embd,
            config.norm_eps,
            rows,
            n_embd,
            n_embd,
        )?;
        self.record_weight_group(
            &commands,
            mtp.qkv,
            self.layout.mtp_attn_input,
            [
                (self.layout.raw_qkv, dense_raw_q),
                (self.layout.raw_k, dense_kv),
                (self.layout.v, dense_kv),
            ],
            n_embd,
            rows,
        )?;
        self.record_gated_attention(
            &commands,
            mtp.prepare,
            self.layout.dense_layers,
            config.n_layer_impl(),
            base_position,
            rows,
        )?;
        self.record_weights(
            &commands,
            mtp.output,
            self.layout.attn,
            &[(self.layout.projection, n_embd)],
            dense_q,
            rows,
        )?;
        self.ops.record_add_rows(
            &commands,
            self.layout.mtp_proj,
            self.layout.projection,
            n_embd,
            rows,
        )?;

        if want_output {
            // The feed-forward, then the head's own norm and its vocabulary
            // projection.
            self.ops.record_rms_norm_rows(
                &commands,
                mtp.attn_post_norm,
                self.layout.mtp_proj,
                self.layout.mtp_ffn_input,
                n_embd,
                config.norm_eps,
                rows,
                n_embd,
                n_embd,
            )?;
            self.record_weight_group(
                &commands,
                mtp.ffn_gate_up,
                self.layout.mtp_ffn_input,
                [
                    (self.layout.mtp_ffn_gate, mtp.ffn_width),
                    (self.layout.mtp_ffn_up, mtp.ffn_width),
                ],
                n_embd,
                rows,
            )?;
            self.ops.record_silu_mul_rows(
                &commands,
                self.layout.mtp_ffn_gate,
                self.layout.mtp_ffn_up,
                mtp.ffn_width,
                rows,
            )?;
            self.record_weights(
                &commands,
                mtp.ffn_down,
                self.layout.mtp_ffn_gate,
                &[(self.layout.mtp_ffn_out, n_embd)],
                mtp.ffn_width,
                rows,
            )?;
            self.ops.record_add_rows(
                &commands,
                self.layout.mtp_proj,
                self.layout.mtp_ffn_out,
                n_embd,
                rows,
            )?;
            self.ops.record_rms_norm_rows(
                &commands,
                mtp.head_norm,
                self.layout.mtp_proj,
                self.layout.mtp_output,
                n_embd,
                config.norm_eps,
                rows,
                n_embd,
                n_embd,
            )?;
            let head = mtp
                .head
                .or(self.output)
                .ok_or(VulkanError::UnsupportedShape(
                    "MTP requires a vocabulary projection".into(),
                ))?;
            self.record_weights(
                &commands,
                head,
                self.layout.mtp_output,
                &[(self.layout.mtp_logits, config.vocab_size)],
                n_embd,
                rows,
            )?;
        }
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;

        let mut head_hidden = vec![0.0; rows * n_embd];
        if want_output {
            self.ops
                .read_f32_into(self.layout.mtp_output, &mut head_hidden)?;
        }
        let mut logits = Vec::new();
        if want_output {
            logits = vec![0.0; config.vocab_size];
            self.ops
                .read_f32_into(self.layout.mtp_logits, &mut logits)?;
        }
        if head_hidden.iter().any(|value| !value.is_finite())
            || logits.iter().any(|value| !value.is_finite())
        {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 Vulkan MTP head produced non-finite output".into(),
            ));
        }
        Ok(Qwen35MtpHead {
            logits,
            hidden: head_hidden,
        })
    }

    /// Ask the next chunk to hand back per-row hidden states and logits.
    ///
    /// A speculative verification needs both; a prefill catch-up only needs
    /// the hidden states, and projecting a whole prompt batch would read the
    /// 1.3 GB vocabulary matrix for rows nobody looks at.
    pub(crate) fn set_collect(&mut self, normed: bool, logits: bool) {
        self.collect_normed = normed;
        self.collect_logits = logits;
    }

    /// Ask the next chunk to capture the recurrent layers' projections.
    ///
    /// The capture is what lets a rollback replay the recurrent state
    /// instead of the whole model.
    pub(crate) fn set_collect_capture(&mut self, capture: bool) {
        self.collect_capture = capture;
    }

    /// Ask the next chunks to capture the residual stream at the given
    /// block counts.
    ///
    /// The count is the number of blocks that ran, so `8` is the residual
    /// stream after the eighth block. The capture points keep the order
    /// they are given in: [`Self::take_captured`] hands the streams back
    /// in that order.
    ///
    /// A checkpoint whose residual stream lives in the MHC branch keeps it
    /// out of the shared buffer, so the capture is refused there.
    pub(crate) fn set_capture_after(&mut self, layers: &[usize]) -> Result<(), VulkanError> {
        if self.mhc.is_some() {
            return Err(VulkanError::UnsupportedShape(
                "the Qwen3.5 Vulkan session cannot capture the residual stream of an MHC model"
                    .into(),
            ));
        }
        let n_layer = self.config.n_layer_impl();
        for &layer in layers {
            if layer == 0 || layer > n_layer {
                return Err(VulkanError::UnsupportedShape(format!(
                    "the Qwen3.5 Vulkan capture point {layer} is outside the {n_layer} blocks"
                )));
            }
        }
        self.capture_after = layers.to_vec();
        self.captured = vec![Vec::new(); layers.len()];
        Ok(())
    }

    /// The capture slot of a block count, when that block is a capture point.
    fn capture_slot(&self, blocks: usize) -> Option<usize> {
        self.capture_after.iter().position(|&layer| layer == blocks)
    }

    /// Take the captured residual streams.
    ///
    /// Every capture point holds the rows of the chunks that ran, in the
    /// order the chunks ran.
    pub(crate) fn take_captured(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.captured)
    }

    /// Whether the session can capture the residual stream.
    ///
    /// A checkpoint whose residual stream lives in the MHC branch keeps it
    /// out of the shared buffer, so it cannot be captured.
    pub(crate) fn can_capture(&self) -> bool {
        self.mhc.is_none()
    }

    /// Put the recurrent state back to the one a saved copy holds.
    ///
    /// The shadow arrays the host keeps are the same layout the device uses
    /// (one flat run of layers), so the copy is a straight upload.
    pub(crate) fn restore_recurrent_state(
        &mut self,
        conv: &[f32],
        ssm: &[f32],
    ) -> Result<(), VulkanError> {
        if conv.len() != self.conv_state.len() || ssm.len() != self.ssm_state.len() {
            return Err(VulkanError::UnsupportedShape(format!(
                "Qwen3.5 Vulkan recurrent state restore needs {} + {} values, got {} + {}",
                self.conv_state.len(),
                self.ssm_state.len(),
                conv.len(),
                ssm.len()
            )));
        }
        self.ops.write_f32(self.layout.conv_state, conv)?;
        self.ops.write_f32(self.layout.ssm_state, ssm)
    }

    /// Move the committed length back after a rejected draft.
    ///
    /// The rejected rows stay in the device cache, but the next chunk starts
    /// at `position` and overwrites them before anything reads them.
    pub(crate) fn rewind(&mut self, position: usize) -> Result<(), VulkanError> {
        self.commit_state
            .truncate(position)
            .map_err(VulkanError::UnsupportedShape)
    }

    /// Put the recurrent state back where the committed rows leave it.
    ///
    /// The verification advanced the state over every drafted row, and the
    /// state cannot be truncated the way the KV cache can. So the round
    /// puts the saved copy back and replays the committed rows over the
    /// recurrent layers alone: the chunk captured each recurrent layer's
    /// projections, and the state update consumes nothing else.
    ///
    /// Replaying the state update instead of the projections is what makes
    /// the rollback cheap: the projections read the recurrent layers'
    /// weights, which is the expensive half of the update, and the layers
    /// the state belongs to read a fraction of the weights the model does.
    ///
    /// The caller has to restore the saved state first
    /// ([`Self::restore_recurrent_state`]) and rewind the committed length
    /// afterwards.
    pub(crate) fn replay_recurrent_rows<'a>(
        &'a mut self,
        keep: usize,
    ) -> Result<(&'a [f32], &'a [f32]), VulkanError> {
        if keep == 0 {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 Vulkan recurrent replay needs at least one row".into(),
            ));
        }
        if !self.collect_capture {
            return Err(VulkanError::UnsupportedShape(
                "Qwen3.5 Vulkan recurrent replay needs the captured layer projections".into(),
            ));
        }
        let mut commands = TokenCommands::begin(self.context)?;
        let mut recurrent_index = 0usize;
        for (layer_index, &physical) in self.plan.iter().enumerate() {
            let bindings = &self.layers[physical];
            let AttentionBindings::Recurrent(recurrent) = &bindings.attention else {
                continue;
            };
            // The captured projections of this layer, and only the rows the
            // round commits. The projections themselves are not replayed:
            // they are the ones that read the layer's weights.
            self.record_recurrent_state_update(
                &commands,
                layer_index,
                recurrent,
                self.capture_projection(recurrent_index),
                keep,
            )?;
            recurrent_index += 1;
        }
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        self.ops
            .read_f32_into(self.layout.conv_state, &mut self.conv_state)?;
        self.ops
            .read_f32_into(self.layout.ssm_state, &mut self.ssm_state)?;
        Ok((&self.conv_state, &self.ssm_state))
    }

    pub(crate) fn abort_token(&mut self) {
        self.commit_state.abort();
    }

    pub(crate) fn reset(&mut self) -> Result<(), VulkanError> {
        self.commit_state.reset();
        for region in [
            self.layout.kv_k,
            self.layout.kv_v,
            self.layout.kv_delta_k,
            self.layout.kv_delta_v,
            self.layout.conv_state,
            self.layout.ssm_state,
        ] {
            self.ops.zero_region(region)?;
        }
        Ok(())
    }
}

fn required_weight<'a>(
    weight: Option<&'a Weight<'a>>,
    layer: usize,
    name: &str,
) -> Result<&'a Weight<'a>, VulkanError> {
    weight.ok_or_else(|| {
        VulkanError::UnsupportedShape(format!("missing Qwen3.5 layer {layer} {name} weight"))
    })
}

fn upload_weight(
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
    label: &str,
) -> Result<(GpuBuffer, GpuMatmulSpec, GpuWeightLayout), VulkanError> {
    let format = GpuMatmulSpec::prepared(weight)?;
    let bytes = validated_weight_bytes(weight, label)?;
    // The layout is the shared, shape-based one: a projection with many
    // output rows reads its weight faster in the transposed layout, and the
    // transposed layout keeps the host's reduction order, so the result
    // does not move.
    //
    // The vocabulary projection is the one that matters: it is the biggest
    // read of a token (a third of Qwen3.5-0.8B's weights), and in the
    // native layout it falls off a cliff on a discrete GPU (16 GB/s
    // against the transposed layout's 420).
    let layout = crate::vulkan::ops::dense_projection_layout(
        buffers.context(),
        format.format,
        weight.n_in,
        weight.n_out,
    );
    let buffer = if layout == GpuWeightLayout::Transposed {
        let (n_in, n_out) = (weight.n_in, weight.n_out);
        let size = crate::vulkan::q8_layout::transposed_size(n_in, n_out);
        // The bytes are written straight into the device buffer, so the
        // host does not hold a second copy of the weight.
        buffers.upload_filled(size, |packed| {
            crate::vulkan::q8_layout::transpose_q8_0_weight_into(packed, &bytes, n_in, n_out);
        })?
    } else {
        buffers.upload(&bytes)?
    };
    Ok((buffer, format, layout))
}

fn validated_weight_bytes<'a>(
    weight: &'a Weight<'_>,
    label: &str,
) -> Result<std::borrow::Cow<'a, [u8]>, VulkanError> {
    let bytes = weight.kernel.device_weight_bytes().ok_or_else(|| {
        VulkanError::UnsupportedShape(format!(
            "{label} does not expose {:?} storage bytes",
            weight.ggml_type
        ))
    })?;
    let elements = weight
        .n_in
        .checked_mul(weight.n_out)
        .ok_or(VulkanError::OutOfMemory)?;
    let (block_elements, block_bytes) = weight.ggml_type.type_traits();
    let expected = elements
        .div_ceil(block_elements)
        .checked_mul(block_bytes)
        .ok_or(VulkanError::OutOfMemory)?;
    if bytes.len() != expected {
        return Err(VulkanError::UnsupportedShape(format!(
            "{label} has {} {:?} bytes, expected {expected}",
            bytes.len(),
            weight.ggml_type
        )));
    }
    Ok(bytes)
}

fn collect_file_weight_slices<'m>(model: &'m Qwen35Model<'_>) -> Vec<std::borrow::Cow<'m, [u8]>> {
    fn push_weight<'m>(out: &mut Vec<std::borrow::Cow<'m, [u8]>>, weight: &'m Weight<'_>) {
        if let Some(bytes) = weight.kernel.device_weight_bytes() {
            out.push(bytes);
        }
    }

    fn push_layer<'m>(
        out: &mut Vec<std::borrow::Cow<'m, [u8]>>,
        layer: &'m Qwen35LayerWeights<'_>,
    ) {
        for weight in [
            layer.wq.as_ref(),
            layer.wk.as_ref(),
            layer.wv.as_ref(),
            layer.wo.as_ref(),
            layer.wqkv.as_ref(),
            layer.wqkv_gate.as_ref(),
            layer.ssm_beta.as_ref(),
            layer.ssm_alpha.as_ref(),
            layer.ssm_out.as_ref(),
            layer.ffn_gate.as_ref(),
            layer.ffn_up.as_ref(),
            layer.ffn_down.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            push_weight(out, weight);
        }
        if let Some(moe) = &layer.moe {
            push_weight(out, &moe.gate_inp);
            out.extend([moe.up_exps, moe.gate_exps, moe.down_exps].map(std::borrow::Cow::Borrowed));
            for weight in [
                moe.up_shexp.as_ref(),
                moe.gate_shexp.as_ref(),
                moe.down_shexp.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                push_weight(out, weight);
            }
        }
    }

    let mut out = Vec::new();
    push_weight(&mut out, &model.tok_embd);
    push_weight(&mut out, &model.output_weight);
    if let Some(weight) = &model.cls_score {
        push_weight(&mut out, weight);
    }
    for layer in &model.layers {
        push_layer(&mut out, layer);
    }
    if let Some(mtp) = &model.mtp {
        push_layer(&mut out, &mtp.layer);
        push_weight(&mut out, &mtp.eh_proj);
        if let Some(weight) = &mtp.shared_head_head {
            push_weight(&mut out, weight);
        }
    }
    out
}

fn bind_projection(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weights: OperatorBindings,
    map: Option<&[i32]>,
) -> Result<Projection, VulkanError> {
    let input_map = if let Some(map) = map {
        Some(ops.bind_buffers(&[buffers.upload(bytemuck::cast_slice(map))?])?)
    } else {
        None
    };
    Ok(Projection { weights, input_map })
}

fn bind_weight(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
    label: &str,
) -> Result<Projection, VulkanError> {
    if let Some(trellis) = weight.kernel.trellis() {
        return Ok(Projection {
            weights: ops.bind_trellis(buffers, trellis)?,
            input_map: None,
        });
    }
    let format = GpuMatmulSpec::prepared(weight)?;
    let layout = crate::vulkan::ops::dense_projection_layout(
        buffers.context(),
        format.format,
        weight.n_in,
        weight.n_out,
    );
    if layout == GpuWeightLayout::Native {
        let bytes = validated_weight_bytes(weight, label)?;
        let range = buffers.upload_or_import_mapped(&bytes)?;
        let binding = ops.bind_weight_ranges_mode(&[range], &[format.format], format.mode)?;
        return bind_projection(ops, buffers, binding, weight.kernel.hadamard_input_map());
    }
    let (buffer, format, layout) = upload_weight(buffers, weight, label)?;
    let binding =
        ops.bind_weight_buffers_mode_layout(&[buffer], &[format.format], format.mode, layout)?;
    bind_projection(ops, buffers, binding, weight.kernel.hadamard_input_map())
}

fn bind_weight_group<const N: usize>(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weights: [(&Weight<'_>, &str); N],
) -> Result<WeightBindings<N>, VulkanError> {
    if !weights.iter().any(|(w, _)| w.kernel.trellis().is_some()) {
        let formats = weights
            .iter()
            .map(|(w, _)| GpuMatmulSpec::prepared(w))
            .collect::<Result<Vec<_>, _>>()?;
        let map = weights[0].0.kernel.hadamard_input_map();
        // The group shares one binding, so every weight in it has to be in
        // the same layout. The layout is the shared, shape-based one, so
        // the group takes it only when the weights agree on it.
        let layouts: Vec<_> = weights
            .iter()
            .zip(formats.iter())
            .map(|((w, _), spec)| {
                crate::vulkan::ops::dense_projection_layout(
                    buffers.context(),
                    spec.format,
                    w.n_in,
                    w.n_out,
                )
            })
            .collect();
        if formats.iter().all(|f| *f == formats[0])
            && weights
                .iter()
                .all(|(w, _)| w.kernel.hadamard_input_map() == map)
            && layouts.windows(2).all(|pair| pair[0] == pair[1])
        {
            let layout = layouts[0];
            let binding = if layout == GpuWeightLayout::Native {
                let ranges = weights
                    .into_iter()
                    .map(|(w, label)| {
                        let bytes = validated_weight_bytes(w, label)?;
                        buffers.upload_or_import_mapped(&bytes)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ops.bind_weight_ranges_mode(
                    &ranges,
                    &formats.iter().map(|spec| spec.format).collect::<Vec<_>>(),
                    formats[0].mode,
                )?
            } else {
                let gpu_buffers = weights
                    .into_iter()
                    .map(|(w, label)| {
                        let bytes = validated_weight_bytes(w, label)?;
                        let (n_in, n_out) = (w.n_in, w.n_out);
                        let size = crate::vulkan::q8_layout::transposed_size(n_in, n_out);
                        buffers.upload_filled(size, |packed| {
                            crate::vulkan::q8_layout::transpose_q8_0_weight_into(
                                packed, &bytes, n_in, n_out,
                            );
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ops.bind_weight_buffers_mode_layout(
                    &gpu_buffers,
                    &formats.iter().map(|spec| spec.format).collect::<Vec<_>>(),
                    formats[0].mode,
                    layout,
                )?
            };
            return bind_projection(ops, buffers, binding, map).map(WeightBindings::Grouped);
        }
    }
    let split = weights
        .into_iter()
        .map(|(w, label)| bind_weight(ops, buffers, w, label))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| VulkanError::OutOfMemory)?;
    Ok(WeightBindings::Split(split))
}

/// Upload the draft head's weights.
///
/// The head is a dense block of its own: it has an attention of its own, a
/// feed-forward of its own and norms of its own, and it attends over a KV
/// cache of its own. Its vocabulary projection is the main model's output
/// weight unless the checkpoint gives it one of its own, exactly as
/// upstream does.
fn bind_mtp_weights(
    ops: &mut Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    mtp: &MtpWeights<'_>,
    output_norm: &[f32],
) -> Result<MtpBindings, VulkanError> {
    let layer = &mtp.layer;
    let qkv = bind_weight_group(
        ops,
        buffers,
        [
            (mtp_weight(layer.wq.as_ref(), "query")?, "Qwen3.5 MTP query"),
            (mtp_weight(layer.wk.as_ref(), "key")?, "Qwen3.5 MTP key"),
            (mtp_weight(layer.wv.as_ref(), "value")?, "Qwen3.5 MTP value"),
        ],
    )?;
    let prepare_buffers = [
        buffers.upload_f32(mtp_norm(layer.attn_q_norm.as_ref(), "query norm")?)?,
        buffers.upload_f32(mtp_norm(layer.attn_k_norm.as_ref(), "key norm")?)?,
    ];
    let prepare = ops.bind_buffers(&prepare_buffers)?;
    let output = bind_weight(
        ops,
        buffers,
        mtp_weight(layer.wo.as_ref(), "attention output")?,
        "Qwen3.5 MTP attention output",
    )?;
    let ffn_gate_up = bind_weight_group(
        ops,
        buffers,
        [
            (
                mtp_weight(layer.ffn_gate.as_ref(), "FFN gate")?,
                "Qwen3.5 MTP FFN gate",
            ),
            (
                mtp_weight(layer.ffn_up.as_ref(), "FFN up")?,
                "Qwen3.5 MTP FFN up",
            ),
        ],
    )?;
    let ffn_down = bind_weight(
        ops,
        buffers,
        mtp_weight(layer.ffn_down.as_ref(), "FFN down")?,
        "Qwen3.5 MTP FFN down",
    )?;
    let eh_proj = bind_weight(ops, buffers, &mtp.eh_proj, "Qwen3.5 MTP projection")?;
    let enorm = ops.bind_buffers(&[buffers.upload_f32(&mtp.enorm)?])?;
    let hnorm = ops.bind_buffers(&[buffers.upload_f32(&mtp.hnorm)?])?;
    let attn_norm = ops.bind_buffers(&[buffers.upload_f32(&layer.attn_norm)?])?;
    let attn_post_norm = ops.bind_buffers(&[buffers.upload_f32(&layer.attn_post_norm)?])?;
    let head_norm = ops.bind_buffers(&[
        buffers.upload_f32(mtp.shared_head_norm.as_deref().unwrap_or(output_norm))?
    ])?;
    let head = match mtp.shared_head_head.as_ref() {
        Some(weight) => Some(bind_weight(ops, buffers, weight, "Qwen3.5 MTP vocabulary")?),
        None => None,
    };
    let ffn_width = mtp_weight(layer.ffn_gate.as_ref(), "FFN gate")?.n_out;
    Ok(MtpBindings {
        eh_proj,
        qkv,
        prepare,
        output,
        ffn_gate_up,
        ffn_down,
        enorm,
        hnorm,
        attn_norm,
        attn_post_norm,
        head_norm,
        head,
        ffn_width,
    })
}

fn mtp_weight<'a>(
    weight: Option<&'a Weight<'a>>,
    name: &str,
) -> Result<&'a Weight<'a>, VulkanError> {
    weight
        .ok_or_else(|| VulkanError::UnsupportedShape(format!("missing Qwen3.5 MTP {name} weight")))
}

fn mtp_norm<'a>(norm: Option<&'a Vec<f32>>, name: &str) -> Result<&'a [f32], VulkanError> {
    norm.map(Vec::as_slice)
        .ok_or_else(|| VulkanError::UnsupportedShape(format!("missing Qwen3.5 MTP {name} weight")))
}

fn device_moe_formats(moe: &Qwen35MoeWeights<'_>) -> Option<(GpuWeightFormat, GpuWeightFormat)> {
    if moe.gate_type != moe.up_type {
        return None;
    }
    let gate = GpuWeightFormat::from_ggml_type(moe.gate_type).ok()?;
    let down = GpuWeightFormat::from_ggml_type(moe.down_type).ok()?;
    if !gate.supports_prepared_expert_selection() || !down.supports_prepared_expert_selection() {
        return None;
    }
    if let (Some(gate), Some(up)) = (moe.gate_shexp.as_ref(), moe.up_shexp.as_ref()) {
        if gate.ggml_type != up.ggml_type {
            return None;
        }
    }
    Some((gate, down))
}

fn validate_moe(moe: &Qwen35MoeWeights<'_>, cfg: &Qwen35Moe, width: usize) -> Result<(), String> {
    if cfg.n_expert == 0
        || cfg.n_expert_used == 0
        || cfg.n_expert_used > cfg.n_expert
        || cfg.n_ff_exp == 0
        || !cfg.weights_scale.is_finite()
        || (moe.n_expert, moe.n_ff_exp, moe.n_embd) != (cfg.n_expert, cfg.n_ff_exp, width)
        || (moe.gate_inp.n_in, moe.gate_inp.n_out) != (width, cfg.n_expert)
    {
        return Err("invalid or unsupported MoE dimensions/format".into());
    }
    for (data, format, stride, n_in, n_out) in [
        (
            moe.gate_exps,
            moe.gate_type,
            moe.stride_gate,
            width,
            cfg.n_ff_exp,
        ),
        (moe.up_exps, moe.up_type, moe.stride_up, width, cfg.n_ff_exp),
        (
            moe.down_exps,
            moe.down_type,
            moe.stride_down,
            cfg.n_ff_exp,
            width,
        ),
    ] {
        GpuWeightFormat::from_ggml_type(format).map_err(|error| error.to_string())?;
        let (block, bytes) = format.type_traits();
        let expected = (n_in / block)
            .checked_mul(bytes)
            .and_then(|v| v.checked_mul(n_out));
        if n_in % block != 0
            || expected != Some(stride)
            || stride.checked_mul(cfg.n_expert) != Some(data.len())
        {
            return Err("invalid MoE expert payload/stride".into());
        }
    }
    if cfg.n_ff_shexp > 0 {
        if moe
            .gate_inp_shexp
            .as_ref()
            .is_none_or(|v| v.len() != width || v.iter().any(|x| !x.is_finite()))
        {
            return Err("missing or invalid shared expert gate".into());
        }
        for (weight, n_in, n_out) in [
            (moe.gate_shexp.as_ref(), width, cfg.n_ff_shexp),
            (moe.up_shexp.as_ref(), width, cfg.n_ff_shexp),
            (moe.down_shexp.as_ref(), cfg.n_ff_shexp, width),
        ] {
            if weight.is_none_or(|w| (w.n_in, w.n_out) != (n_in, n_out)) {
                return Err("missing or invalid shared expert projection".into());
            }
        }
    } else if moe.up_shexp.is_some() || moe.gate_shexp.is_some() || moe.down_shexp.is_some() {
        return Err("unexpected shared expert projections".into());
    }
    Ok(())
}

fn physical_layer_types(model: &Qwen35Model<'_>, plan: &[usize]) -> Result<Vec<bool>, String> {
    if plan.len() != model.config.n_layer_impl() || model.config.is_recurrent.len() != plan.len() {
        return Err("Loop visit count does not match cache layout".into());
    }
    let mut types = vec![None; model.layers.len()];
    for (&physical, &recurrent) in plan.iter().zip(&model.config.is_recurrent) {
        let ty = types
            .get_mut(physical)
            .ok_or("Loop physical layer index out of range")?;
        if ty.is_some_and(|previous| previous != recurrent) {
            return Err("Loop visits disagree on physical attention type".into());
        }
        *ty = Some(recurrent);
    }
    types
        .into_iter()
        .map(|ty| ty.ok_or_else(|| "Loop plan omits physical layer".into()))
        .collect()
}

#[cfg(test)]
fn eligibility_facts(model: &Qwen35Model<'_>) -> EligibilityFacts {
    eligibility_facts_with_plan(model, &(0..model.layers.len()).collect::<Vec<_>>())
}

fn eligibility_facts_with_plan(model: &Qwen35Model<'_>, plan: &[usize]) -> EligibilityFacts {
    let mut facts = EligibilityFacts {
        architecture: if model.config.moe.is_some() {
            "qwen35moe"
        } else {
            "qwen35"
        }
        .into(),
        weight_formats: vec![model.output_weight.ggml_type],
        unrecorded_operations: Vec::new(),
    };
    let physical_types = match physical_layer_types(model, plan) {
        Ok(types) => types,
        Err(_) => {
            facts.unrecorded_operations.push("layer_layout");
            return facts;
        }
    };
    for (layer_index, layer) in model.layers.iter().enumerate() {
        if let Some(cfg) = &model.config.moe {
            if let Some(moe) = &layer.moe {
                if validate_moe(moe, cfg, model.config.n_embd).is_err() {
                    facts.unrecorded_operations.push("moe_weights");
                }
                facts.weight_formats.extend([
                    moe.gate_type,
                    moe.up_type,
                    moe.down_type,
                    moe.gate_inp.ggml_type,
                ]);
                facts.weight_formats.extend(
                    [
                        moe.gate_shexp.as_ref(),
                        moe.up_shexp.as_ref(),
                        moe.down_shexp.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    .map(|w| w.ggml_type),
                );
            } else {
                facts.unrecorded_operations.push("moe_weights");
            }
        } else {
            let ffn_weights = [
                layer.ffn_gate.as_ref(),
                layer.ffn_up.as_ref(),
                layer.ffn_down.as_ref(),
            ];
            if ffn_weights.iter().any(|weight| weight.is_none()) || model.config.n_ff == 0 {
                facts.unrecorded_operations.push("dense_ffn");
            }
            facts.weight_formats.extend(
                ffn_weights
                    .into_iter()
                    .flatten()
                    .map(|weight| weight.ggml_type),
            );
        }
        if physical_types[layer_index] {
            let weights = [
                layer.wqkv.as_ref(),
                layer.wqkv_gate.as_ref(),
                layer.ssm_beta.as_ref(),
                layer.ssm_alpha.as_ref(),
                layer.ssm_out.as_ref(),
            ];
            if weights.iter().any(|weight| weight.is_none())
                || layer.ssm_conv1d.is_none()
                || layer.ssm_dt.is_none()
                || layer.ssm_a.is_none()
                || layer.ssm_norm.is_none()
            {
                facts.unrecorded_operations.push("recurrent_layer");
            } else {
                facts
                    .weight_formats
                    .extend(weights.into_iter().flatten().map(|weight| weight.ggml_type));
            }
        } else {
            let weights = [
                layer.wq.as_ref(),
                layer.wk.as_ref(),
                layer.wv.as_ref(),
                layer.wo.as_ref(),
            ];
            if weights.iter().any(|weight| weight.is_none())
                || layer.attn_q_norm.is_none()
                || layer.attn_k_norm.is_none()
            {
                facts.unrecorded_operations.push("dense_attention_layer");
            } else {
                facts
                    .weight_formats
                    .extend(weights.into_iter().flatten().map(|weight| weight.ggml_type));
            }
        }
    }
    facts
}

fn validate_executor_shape(config: &Qwen35Config, capacity: usize) -> Result<(), String> {
    let layer_count = config.n_layer_impl();
    let head_dim = config.n_embd_head();
    let recurrent_head_dim = config.head_v_dim();
    if capacity == 0 || capacity > config.n_ctx {
        return Err(format!(
            "session capacity {capacity} must be within 1..={}",
            config.n_ctx
        ));
    }
    if layer_count == 0
        || config.is_recurrent.len() != layer_count
        || config.n_head == 0
        || config.n_head_kv == 0
        || config.n_head % config.n_head_kv != 0
        || head_dim == 0
        || config.rope_dimension_count == 0
        || config.rope_dimension_count > head_dim
        || config.rope_dimension_count % 2 != 0
        || config.ssm_n_group == 0
        || config.ssm_dt_rank == 0
        || config.ssm_d_conv == 0
        || recurrent_head_dim == 0
        || recurrent_head_dim > 128
        || config.ssm_d_state != recurrent_head_dim
        || config.value_dim() != config.ssm_d_inner
    {
        return Err("unsupported Qwen3.5 Vulkan execution shape".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        check_device_eligibility, check_eligibility, commit_shadow_state, fill_mrope,
        qwen35_product, validated_weight_bytes, EligibilityFacts, Qwen35ArenaLayout,
    };
    use crate::core::scratchpad::KvCache;
    use crate::core::tensor::GGMLType;
    use crate::models::qwen35::Qwen35Config;
    use crate::ops::kernel::{QuantizedTensor, Weight};

    #[test]
    fn qwen35_product_rejects_size_overflow() {
        let error = qwen35_product("test", &[usize::MAX, 2]).unwrap_err();
        assert!(error.to_string().contains("size overflows usize"));
    }

    #[test]
    fn loop_physical_layer_types_validate_every_visit_and_physical_layer() {
        let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        model
            .layers
            .extend(crate::models::qwen35::trunk::tests::tiny_dense_session_model().layers);
        model.config.n_layer = 4;
        model.config.is_recurrent = vec![true, false, true, false];
        let plan = [1, 0, 1, 0];
        assert_eq!(
            super::physical_layer_types(&model, &plan).unwrap(),
            [false, true]
        );
        model.config.is_recurrent[2] = false;
        assert!(super::physical_layer_types(&model, &plan)
            .unwrap_err()
            .contains("disagree on physical attention type"));
        model.config.is_recurrent.fill(false);
        assert!(super::physical_layer_types(&model, &[0, 0, 0, 0])
            .unwrap_err()
            .contains("omits physical layer"));
        assert!(super::physical_layer_types(&model, &[0, 1, 2, 1])
            .unwrap_err()
            .contains("physical layer index out of range"));
        assert!(super::physical_layer_types(&model, &[0, 1, 0])
            .unwrap_err()
            .contains("visit count does not match cache layout"));
        model.config.is_recurrent.pop();
        assert!(super::physical_layer_types(&model, &plan)
            .unwrap_err()
            .contains("visit count does not match cache layout"));
    }

    #[test]
    fn half_shadow_checks_range_before_writing_any_row() {
        let mut cache = KvCache::new_f16(1, 3, 2);
        let mut conv = vec![vec![1.0]];
        let mut ssm = vec![vec![2.0]];
        assert!(super::commit_shadow_state_chunk(
            &mut cache,
            &mut conv,
            &mut ssm,
            1,
            2,
            3,
            2,
            &[4.; 4],
            &[1., 2., 3., 70000.],
            &[5.],
            &[6.],
        )
        .is_err());
        let KvCache::F16(half) = cache else {
            unreachable!()
        };
        assert_eq!(half.k, [0; 6]);
        assert_eq!(half.v, [0; 6]);
        assert_eq!(conv, [vec![1.]]);
        assert_eq!(ssm, [vec![2.]]);
    }

    #[test]
    fn commit_shadow_state_chunk_is_atomic_and_transposes_values() {
        let mut cache = KvCache::new_f32(2, 5, 2);
        let mut conv = vec![vec![1.0, 2.0]; 2];
        let mut ssm = vec![vec![3.0; 3]; 2];
        let keys = (10..22).map(|v| v as f32).collect::<Vec<_>>();
        let values = (30..42).map(|v| v as f32).collect::<Vec<_>>();
        for bad in 0..8 {
            let mut k = keys.clone();
            let mut v = values.clone();
            let mut c = vec![4.0; 4];
            let mut s = vec![5.0; 6];
            match bad {
                0 => {
                    k.pop();
                }
                1 => {
                    v.pop();
                }
                2 => {
                    c.pop();
                }
                3 => {
                    s.pop();
                }
                4 => k[2] = f32::NAN,
                5 => v[2] = f32::INFINITY,
                6 => c[2] = f32::NAN,
                _ => s[2] = f32::INFINITY,
            }
            assert!(super::commit_shadow_state_chunk(
                &mut cache, &mut conv, &mut ssm, 1, 3, 5, 2, &k, &v, &c, &s,
            )
            .is_err());
            let KvCache::F32(cache) = &cache else {
                unreachable!()
            };
            assert_eq!(cache.k, [0.0; 20]);
            assert_eq!(cache.v, [0.0; 20]);
            assert_eq!(conv, vec![vec![1.0, 2.0]; 2]);
            assert_eq!(ssm, vec![vec![3.0; 3]; 2]);
        }
        super::commit_shadow_state_chunk(
            &mut cache, &mut conv, &mut ssm, 1, 3, 5, 2, &keys, &values, &[4.0; 4], &[5.0; 6],
        )
        .unwrap();
        let KvCache::F32(cache) = cache else {
            unreachable!()
        };
        assert_eq!(
            cache.k,
            [
                0., 0., 10., 11., 12., 13., 14., 15., 0., 0., 0., 0., 16., 17., 18., 19., 20., 21.,
                0., 0.
            ]
        );
        assert_eq!(
            cache.v,
            [
                0., 30., 32., 34., 0., 0., 31., 33., 35., 0., 0., 36., 38., 40., 0., 0., 37., 39.,
                41., 0.
            ]
        );
        assert_eq!(conv, vec![vec![4.0; 2]; 2]);
        assert_eq!(ssm, vec![vec![5.0; 3]; 2]);
    }

    fn eligible_facts() -> EligibilityFacts {
        EligibilityFacts {
            architecture: "qwen35".into(),
            weight_formats: vec![GGMLType::BF16; 187],
            unrecorded_operations: Vec::new(),
        }
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU"]
    fn dense_rope_respects_reference_arithmetic() {
        let context = crate::vulkan::leaked_test_context();
        assert!(!context.is_software_icd());
        let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        model.layers[0].attn_q_norm = Some(vec![100_000_008.0, 1.0, 100_000_000.0, 1.0]);
        let gpu = super::Qwen35VulkanSession::try_new(&model, 1, context)
            .unwrap()
            .unwrap();
        let super::AttentionBindings::Dense(dense) = gpu.layers[0].attention else {
            panic!("dense fixture");
        };
        let l = gpu.layout;
        gpu.ops.write_f32(l.raw_qkv, &[1.0; 8]).unwrap();
        gpu.ops.write_f32(l.raw_k, &[1.0; 4]).unwrap();
        gpu.ops.write_f32(l.v, &[1.0; 4]).unwrap();
        let cosine = f32::from_bits(1.0f32.to_bits() - 1);
        gpu.ops.write_f32(l.rope, &[cosine, 1.0, 1.0, 0.0]).unwrap();
        for reference in [false, true] {
            let _scope = crate::ops::ScalarDispatchScope::new(reference);
            let commands = super::TokenCommands::begin(context).unwrap();
            gpu.ops
                .record_qwen35_dense_prepare(
                    &commands,
                    dense.prepare,
                    l.raw_qkv,
                    l.raw_k,
                    l.v,
                    l.q,
                    l.z,
                    l.kv_k,
                    l.kv_v,
                    l.kv_delta_k,
                    l.kv_delta_v,
                    l.rope,
                    0,
                    1,
                    0,
                    1,
                    1,
                    1,
                    4,
                    4,
                    0.0,
                    1,
                    false,
                )
                .unwrap();
            commands.submit_and_wait().unwrap();
            // Cancellation makes fused vs separately rounded rotation observable.
            let expected = if crate::ops::scalar_mode() {
                0.0
            } else {
                100_000_008.0f32.mul_add(cosine, -100_000_000.0)
            };
            let mut output = [0.0; 4];
            gpu.ops.read_f32_into(l.q, &mut output).unwrap();
            let actual = output[0];
            assert!(
                (actual - expected).abs() <= 1e-6,
                "reference={reference} actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    fn eligibility_rejects_missing_moe_weights() {
        let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        assert_eq!(check_eligibility(&super::eligibility_facts(&model)), Ok(()));
        model.config.moe = Some(crate::models::qwen35::trunk::config::Qwen35Moe {
            n_expert: 256,
            n_expert_used: 8,
            n_ff_exp: 512,
            n_ff_shexp: 512,
            weights_scale: 1.0,
            reference_arithmetic: true,
        });
        let layer = &mut model.layers[0];
        layer.ffn_gate = None;
        layer.ffn_up = None;
        layer.ffn_down = None;
        assert!(check_eligibility(&super::eligibility_facts(&model))
            .expect_err("MoE must not execute a graph that skips its experts")
            .contains("moe"));
    }

    fn tiny_moe_model() -> super::Qwen35Model<'static> {
        use crate::models::qwen35::trunk::{config::Qwen35Moe, weights::Qwen35MoeWeights};
        use crate::ops::kernel::QuantizedTensor;
        let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        let cfg = Qwen35Moe {
            n_expert: 4,
            n_expert_used: 2,
            n_ff_exp: 3,
            n_ff_shexp: 5,
            weights_scale: 1.25,
            reference_arithmetic: true,
        };
        let weight = |n_in, n_out, seed| {
            Weight::from_quantized(QuantizedTensor::F32 {
                data: (0..n_in * n_out)
                    .map(|i| ((i * 7 + seed) % 19) as f32 / 37.0 - 0.2)
                    .collect(),
                n_in,
                n_out,
            })
        };
        let bytes = |seed| -> &'static [u8] {
            Box::leak(
                (0..4 * 4 * 3)
                    .flat_map(|i| (((i * 7 + seed) % 23) as f32 / 31.0 - 0.3).to_le_bytes())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        };
        let layer = &mut model.layers[0];
        layer.ffn_gate = None;
        layer.ffn_up = None;
        layer.ffn_down = None;
        layer.moe = Some(Qwen35MoeWeights {
            gate_inp: weight(4, 4, 2),
            gate_exps: bytes(1),
            up_exps: bytes(5),
            down_exps: bytes(11),
            up_type: GGMLType::F32,
            gate_type: GGMLType::F32,
            down_type: GGMLType::F32,
            round_bf16_expert_input: false,
            n_expert: 4,
            n_ff_exp: 3,
            n_embd: 4,
            stride_gate: 48,
            stride_up: 48,
            stride_down: 48,
            gate_inp_shexp: Some(vec![0.3, -0.5, 0.7, -0.9]),
            gate_shexp: Some(weight(4, 5, 4)),
            up_shexp: Some(weight(4, 5, 8)),
            down_shexp: Some(weight(5, 4, 12)),
        });
        model.output_weight = weight(4, 8, 3);
        model.config.moe = Some(cfg);
        model.config.n_ff = 5;
        model
    }

    #[test]
    fn eligibility_accepts_complete_moe_and_rejects_partial_shared_expert() {
        let mut model = tiny_moe_model();
        assert_eq!(check_eligibility(&super::eligibility_facts(&model)), Ok(()));
        model.layers[0].moe.as_mut().unwrap().down_shexp = None;
        assert!(check_eligibility(&super::eligibility_facts(&model)).is_err());
    }

    #[test]
    fn device_moe_formats_accept_mixed_k_quant() {
        let mut model = tiny_moe_model();
        let weights = model.layers[0].moe.as_mut().unwrap();
        weights.gate_type = GGMLType::Q4K;
        weights.up_type = GGMLType::Q4K;
        weights.down_type = GGMLType::Q6K;
        assert_eq!(
            super::device_moe_formats(weights),
            Some((super::GpuWeightFormat::Q4_K, super::GpuWeightFormat::Q6_K))
        );
        weights.up_type = GGMLType::Q6K;
        assert!(super::device_moe_formats(weights).is_none());
    }

    #[test]
    fn eligibility_rejects_malformed_experts() {
        for invalid in 0..5 {
            let mut model = tiny_moe_model();
            let cfg = model.config.moe.as_mut().unwrap();
            let weights = model.layers[0].moe.as_mut().unwrap();
            match invalid {
                0 => cfg.n_expert_used = cfg.n_expert + 1,
                1 => weights.stride_gate -= 1,
                2 => weights.down_exps = &weights.down_exps[1..],
                3 => weights.gate_type = GGMLType::F16,
                _ => cfg.weights_scale = f32::INFINITY,
            }
            assert!(check_eligibility(&super::eligibility_facts(&model)).is_err());
        }
    }

    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn moe_router_wide_sum_runs_on_vulkan() {
        let context = crate::vulkan::leaked_test_context();
        assert!(!context.is_software_icd());
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tools/oracle/sage_a15/router_fixture.json"
        ))
        .unwrap();
        let values = |name: &str| {
            fixture[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| f32::from_bits(v.as_u64().unwrap() as u32))
                .collect::<Vec<_>>()
        };
        let logits = values("ffn_moe_logits");
        let region = |slot: usize| super::ArenaRegion {
            offset: slot * 1024,
            size: 1024,
        };
        let ops = super::Qwen3Ops::new_with_size(context, 5 * 1024, 1).unwrap();
        ops.write_f32(region(0), &logits).unwrap();
        for scale in [1.0, 0.0] {
            let commands = super::TokenCommands::begin(context).unwrap();
            ops.record_qwen35_moe_route(
                &commands,
                region(0),
                region(1),
                region(2),
                region(3),
                region(4),
                256,
                8,
                scale,
                1,
            )
            .unwrap();
            commands.submit_and_wait().unwrap();
            let expected_ids = values("ffn_moe_topk");
            let ids = ops.read_f32(region(2), 8).unwrap();
            assert_eq!(
                ids.iter().map(|v| v.to_bits() as f32).collect::<Vec<_>>(),
                expected_ids
            );
            for slot in [3, 4] {
                for (&actual, expected) in ops
                    .read_f32(region(slot), 8)
                    .unwrap()
                    .iter()
                    .zip(values("ffn_moe_weights_norm"))
                {
                    assert!(
                        (actual - expected).abs() <= 1e-9 + 1e-8 * expected.abs(),
                        "router weight {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn moe_routing_and_experts_run_on_vulkan() {
        let context = crate::vulkan::leaked_test_context();
        assert!(!context.is_software_icd());
        let model = tiny_moe_model();
        let gpu = super::Qwen35VulkanSession::try_new_rows(&model, 8, 3, context)
            .unwrap()
            .unwrap();
        let super::FfnBindings::Moe(bindings) = gpu.layers[0].ffn else {
            panic!("missing MoE recorder")
        };
        let input = [
            1.0, -2.0, 0.5, 3.0, -1.5, 0.2, 2.1, -0.7, 0.0, 0.0, 0.0, 0.0,
        ];
        gpu.ops.write_f32(gpu.layout.normed, &input).unwrap();
        let commands = super::TokenCommands::begin(context).unwrap();
        gpu.record_moe(&commands, bindings, 3).unwrap();
        commands.submit_and_wait().unwrap();
        let mut actual = vec![0.0; 12];
        gpu.ops.read_f32_into(gpu.layout.x, &mut actual).unwrap();
        let moe = model.layers[0].moe.as_ref().unwrap();
        let cfg = model.config.moe.as_ref().unwrap();
        for (row, input) in input.chunks_exact(4).enumerate() {
            let mut expected = [0.0; 4];
            {
                let _cpu = crate::compute::ComputePolicy::Cpu.cpu_scope();
                crate::models::qwen35::trunk::moe::forward_qwen35moe_token(
                    moe,
                    cfg,
                    cfg.weights_scale,
                    input,
                    &mut expected,
                    &mut crate::ops::kernel::PreparedRows::new(1, 5),
                    &crate::ComputePool::new(1),
                    0,
                    row,
                )
                .unwrap();
            }
            for (&a, b) in actual[row * 4..row * 4 + 4].iter().zip(expected) {
                assert!(
                    a.is_finite() && (a - b).abs() <= 1e-5 + b.abs() * 1e-4,
                    "row={row}: {a} != {b}"
                );
            }
        }
        let mut ids = [0.0; 6];
        gpu.ops
            .read_f32_into(gpu.layout.expert_ids, &mut ids)
            .unwrap();
        assert_eq!(
            ids[4].to_bits(),
            0,
            "router ties choose ascending expert IDs"
        );
        assert_eq!(ids[5].to_bits(), 1);
        // All-equal logits: normalized weights include the configured scaling.
        let mut weights = [0.0; 6];
        gpu.ops
            .read_f32_into(gpu.layout.expert_weights, &mut weights)
            .unwrap();
        assert!((weights[4] - 0.625).abs() < 1e-7);
        // Non-finite routers propagate failure without forming an invalid expert address.
        gpu.ops
            .write_f32(gpu.layout.router_logits, &[f32::NAN, 1.0, 2.0, 3.0])
            .unwrap();
        let commands = super::TokenCommands::begin(context).unwrap();
        gpu.ops
            .record_qwen35_moe_route(
                &commands,
                gpu.layout.router_logits,
                gpu.layout.router_probs,
                gpu.layout.expert_ids,
                gpu.layout.expert_weights,
                gpu.layout.expert_weights_norm,
                4,
                2,
                1.0,
                1,
            )
            .unwrap();
        commands.submit_and_wait().unwrap();
        gpu.ops
            .read_f32_into(gpu.layout.expert_weights, &mut weights[..2])
            .unwrap();
        assert!(weights[..2].iter().all(|v| v.is_nan()));
        println!("physical GPU MoE: 3 rows, tie ordering, scaled weights, routed/shared output, nonfinite router checked");
    }

    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn moe_full_session_prefill_and_decode_match_cpu() {
        let context = crate::vulkan::leaked_test_context();
        assert!(!context.is_software_icd());
        for mixed in [false, true] {
            let mut model = tiny_moe_model();
            if mixed {
                model.config.n_ff = 64;
                model.config.moe.as_mut().unwrap().n_ff_exp = 64;
                let weights = model.layers[0].moe.as_mut().unwrap();
                // Keep every expert offset aligned for Vulkan storage subranges.
                for data in [
                    &mut weights.gate_exps,
                    &mut weights.up_exps,
                    &mut weights.down_exps,
                ] {
                    *data = Box::leak(
                        data.iter()
                            .copied()
                            .cycle()
                            .take(4 * 4 * 64 * 4)
                            .collect::<Vec<_>>()
                            .into_boxed_slice(),
                    );
                }
                weights.n_ff_exp = 64;
                weights.stride_gate = 4 * 64 * 4;
                weights.stride_up = weights.stride_gate;
                weights.stride_down = weights.stride_gate;
                let gate = weights
                    .gate_exps
                    .chunks_exact(4)
                    .flat_map(|bytes| {
                        crate::ops::f32_to_f16(f32::from_le_bytes(bytes.try_into().unwrap()))
                            .to_le_bytes()
                    })
                    .collect::<Vec<_>>();
                weights.gate_exps = Box::leak(gate.into_boxed_slice());
                weights.gate_type = GGMLType::F16;
                weights.stride_gate /= 2;
            }
            let mut gpu = super::Qwen35VulkanSession::try_new_rows(&model, 8, 3, context)
                .unwrap()
                .unwrap();
            assert_eq!(
                matches!(gpu.layers[0].ffn, super::FfnBindings::MoeHostRouted(_)),
                mixed
            );
            let mut cpu = crate::models::qwen35::Qwen35Session::new_with_compute(
                &mut model,
                8,
                3,
                std::sync::Arc::new(crate::ComputePool::new(1)),
                crate::compute::ComputePolicy::Cpu,
            )
            .unwrap();
            let input = [
                1.0, -2.0, 0.5, 3.0, -1.5, 0.2, 2.1, -0.7, 0.8, -0.1, 0.9, 0.4,
            ];
            for (base, rows, data) in [
                (0, 3, &input[..]),
                (3, 1, &input[..4]),
                (4, 1, &input[4..8]),
            ] {
                let positions = (base..base + rows).map(|p| [p; 4]).collect::<Vec<_>>();
                let expected = cpu.step(data, rows, &positions).unwrap();
                let actual = gpu
                    .forward_chunk(data, base, &positions, rows)
                    .unwrap()
                    .logits
                    .to_vec();
                gpu.commit_token();
                for (&a, b) in actual.iter().zip(expected) {
                    assert!(
                        a.is_finite() && (a - b).abs() <= 1e-4 + b.abs() * 1e-4,
                        "mixed={mixed} position={base}: {a} != {b}"
                    );
                }
            }
            println!(
            "physical GPU MoE: mixed={mixed}, batched prefill + 2 decode steps match independent CPU session"
        );
        }
    }

    #[test]
    fn eligibility_rejects_incomplete_dense_ffn() {
        for missing in 0..3 {
            let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
            let layer = &mut model.layers[0];
            match missing {
                0 => layer.ffn_gate = None,
                1 => layer.ffn_up = None,
                _ => layer.ffn_down = None,
            }
            assert!(check_eligibility(&super::eligibility_facts(&model))
                .expect_err("a missing FFN projection must reject the whole graph")
                .contains("ffn"));
        }
    }

    #[test]
    fn qwen35_bf16_mixed_stack_is_eligible_only_when_every_operation_has_a_recorder() {
        assert_eq!(check_eligibility(&eligible_facts()), Ok(()));

        let mut facts = eligible_facts();
        facts.unrecorded_operations.push("ssm_state_update");
        assert!(check_eligibility(&facts)
            .expect_err("an unrecorded operation must reject the whole model")
            .contains("ssm_state_update"));
    }

    #[test]
    fn qwen35_weight_formats_are_vulkan_eligible() {
        for formats in [
            vec![GGMLType::Q8_0],
            vec![GGMLType::Q4_0, GGMLType::Q4_1, GGMLType::Q6K],
            vec![GGMLType::Q4K, GGMLType::Q6K],
            vec![GGMLType::Q5K],
            vec![GGMLType::Q8_0, GGMLType::Q5K, GGMLType::Q6K],
            vec![GGMLType::F32],
            vec![GGMLType::F16],
            vec![GGMLType::Q4_0, GGMLType::Q5K, GGMLType::F32],
        ] {
            let facts = EligibilityFacts {
                architecture: "qwen35".into(),
                weight_formats: formats,
                unrecorded_operations: Vec::new(),
            };
            assert_eq!(check_eligibility(&facts), Ok(()));
        }
    }

    #[test]
    fn qwen35_weights_expose_gpu_upload_bytes() {
        let q8 = [0u8; 34];
        let q4_0 = [0u8; 18];
        let q4_1 = [0u8; 20];
        let q4_k = [0u8; 144];
        let q5_k = [0u8; 176];
        let q6_k = [0u8; 210];
        let f32_values = [1.000_000_1f32, -2.5, 0.0, -0.0, 70_000.0, 1e-8];
        let weights = [
            Weight {
                kernel: Box::new(crate::ops::kernel::f32::F32Kernel::new(
                    f32_values.to_vec(),
                    0,
                    0,
                )),
                ggml_type: GGMLType::F32,
                n_in: 3,
                n_out: 2,
            },
            Weight::from_quantized(QuantizedTensor::Q8_0 {
                data: &q8,
                n_cols: 32,
                n_rows: 1,
            }),
            Weight::from_quantized(QuantizedTensor::Q4_0 {
                data: &q4_0,
                n_cols: 32,
                n_rows: 1,
            }),
            Weight::from_quantized(QuantizedTensor::Q4_1 {
                data: &q4_1,
                n_cols: 32,
                n_rows: 1,
            }),
            Weight::from_quantized(QuantizedTensor::Q4_K {
                data: &q4_k,
                n_cols: 256,
                n_rows: 1,
            }),
            Weight::from_quantized(QuantizedTensor::Q5_K {
                data: &q5_k,
                n_cols: 256,
                n_rows: 1,
            }),
            Weight::from_quantized(QuantizedTensor::Q6_K {
                data: &q6_k,
                n_cols: 256,
                n_rows: 1,
            }),
        ];

        for (weight, expected) in weights.iter().zip([
            &f32_values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()[..],
            &q8[..],
            &q4_0[..],
            &q4_1[..],
            &q4_k[..],
            &q5_k[..],
            &q6_k[..],
        ]) {
            assert_eq!(
                validated_weight_bytes(weight, "test weight").unwrap(),
                expected
            );
        }
    }

    #[test]
    fn qwen35_rejects_malformed_weight_storage() {
        let data = [0u8; 1];
        let weight = Weight::from_quantized(QuantizedTensor::Q8_0 {
            data: &data,
            n_cols: 32,
            n_rows: 1,
        });

        let error = validated_weight_bytes(&weight, "test weight")
            .expect_err("short Q8_0 storage must be rejected");
        assert!(format!("{error:?}").contains("expected 34"));

        let mut weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0; 5],
            n_in: 0,
            n_out: 0,
        });
        weight.n_in = 3;
        weight.n_out = 2;
        assert!(validated_weight_bytes(&weight, "short F32")
            .unwrap_err()
            .to_string()
            .contains("expected 24"));
    }

    fn check_gpu_weights(
        context: &'static super::VulkanContext,
        weights: &[(&Weight<'_>, &str)],
        input: &[f32],
    ) {
        assert!(!context.is_software_icd(), "requires a physical Vulkan GPU");
        let n_in = input.len();
        let max_rows = weights
            .iter()
            .map(|(weight, _)| weight.n_out)
            .max()
            .unwrap();
        let layout =
            crate::vulkan::ops::ArenaLayout::for_dims(n_in.max(max_rows), max_rows, 1, 1, 1)
                .unwrap();
        let mut buffers = super::UploadedBuffers::new(context);
        let mut ops = super::Qwen3Ops::new(context, layout, 2).unwrap();
        let uploaded: Vec<_> = weights
            .iter()
            .map(|(weight, label)| {
                assert!(matches!(weight.ggml_type, GGMLType::F32 | GGMLType::Q8_0));
                assert_eq!(weight.n_in, n_in);
                super::upload_weight(&mut buffers, weight, label).unwrap()
            })
            .collect();
        let gpu_buffers: Vec<_> = uploaded.iter().map(|(buffer, _, _)| *buffer).collect();
        let formats: Vec<_> = uploaded.iter().map(|(_, spec, _)| *spec).collect();
        let layouts: Vec<_> = uploaded.iter().map(|(_, _, layout)| *layout).collect();
        // The group shares one binding, so every weight in it has to be in
        // the same layout.
        assert!(
            layouts.windows(2).all(|pair| pair[0] == pair[1]),
            "the group's weights disagree on their layout"
        );
        let bindings = ops
            .bind_weight_buffers_mode_layout(
                &gpu_buffers,
                &formats.iter().map(|spec| spec.format).collect::<Vec<_>>(),
                formats[0].mode,
                layouts[0],
            )
            .unwrap();
        let outputs: Vec<_> = [layout.projection, layout.gate, layout.up]
            .into_iter()
            .zip(weights)
            .map(|(region, (weight, _))| (region, weight.n_out))
            .collect();
        ops.write_f32(layout.x, input).unwrap();
        let commands = super::TokenCommands::begin(context).unwrap();
        ops.record_weight_matvec_group(
            &commands,
            bindings,
            layout.x,
            layout.q8,
            layout.q8_scales,
            layout.q4_1_input_sums,
            layout.q8k,
            layout.q8k_scales,
            &outputs,
            n_in,
        )
        .unwrap();
        commands.submit_and_wait().unwrap();
        for ((weight, label), (region, rows)) in weights.iter().zip(outputs) {
            let expected = {
                let _cpu = crate::compute::ComputePolicy::Cpu.cpu_scope();
                weight.matmul(input)
            };
            // GPU/CPU reduction order can differ; use the vk_check numerical bound.
            let mut max_abs = 0.0f32;
            for (row, (&actual, expected)) in ops
                .read_f32(region, rows)
                .unwrap()
                .iter()
                .zip(expected)
                .enumerate()
            {
                let error = (actual - expected).abs();
                assert!(
                    actual.is_finite()
                        && expected.is_finite()
                        && error <= 1e-4 + 1e-4 * expected.abs(),
                    "{label} row {row}, n_in={n_in}: actual={actual}, expected={expected}, error={error}"
                );
                max_abs = max_abs.max(error);
            }
            println!(
                "{:?} {label}: {n_in} -> {rows}, group={}, max_abs={max_abs:.6e}, bounded CPU/GPU values",
                weight.ggml_type, weights.len()
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn f32_weights_run_on_vulkan() {
        let context = crate::vulkan::leaked_test_context();
        let mut cancellation = vec![0.0; 32 * 65];
        for row in cancellation.chunks_mut(32) {
            row[0] = 1e8;
            row[1] = 1.0;
            row[16] = -1e8;
        }
        let weight = Weight::from_quantized(crate::ops::kernel::QuantizedTensor::F32 {
            data: cancellation,
            n_in: 32,
            n_out: 65,
        });
        check_gpu_weights(context, &[(&weight, "SIMD cancellation")], &[1.0; 32]);
        if crate::ops::scalar_mode() {
            let weight = Weight::from_quantized(crate::ops::kernel::QuantizedTensor::F32 {
                data: vec![1e8, 1.0, -1e8],
                n_in: 3,
                n_out: 1,
            });
            check_gpu_weights(context, &[(&weight, "wide cancellation")], &[1.0; 3]);
        }
        for n_in in [3, 8, 16, 24, 5120, 17_409] {
            let mut input: Vec<f32> = (0..n_in)
                .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
                .collect();
            input[0] = 1.0;
            input[1] = 1.0 - f32::EPSILON;
            let weights = [48, 33, 65].map(|n_out| {
                let mut values: Vec<f32> = (0..n_in * n_out)
                    .map(|i| ((i * 31 + n_out * 17) % 257) as f32 / 63.0 - 2.0)
                    .collect();
                // Exercise cancellation alongside the wider reduction rows.
                values[..n_in].fill(0.0);
                values[0] = -1.0;
                values[1] = 1.0 + f32::EPSILON;
                Weight {
                    kernel: Box::new(crate::ops::kernel::f32::F32Kernel::new(values, 0, 0)),
                    ggml_type: GGMLType::F32,
                    n_in,
                    n_out,
                }
            });
            for count in 1..=3 {
                let labeled: Vec<_> = weights[..count]
                    .iter()
                    .zip(["alpha", "beta", "third"])
                    .collect();
                check_gpu_weights(context, &labeled, &input);
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device and RMI_QWEN35_MODEL"]
    fn qwen35_real_ssm_weights_run_on_vulkan() {
        let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
        let source =
            crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm)
                .unwrap();
        let config = Qwen35Config::from_source(source.as_ref()).unwrap();
        let context = crate::vulkan::leaked_test_context();
        let input: Vec<f32> = (0..config.n_embd)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let mut checked = 0;
        for layer in 0..config.n_layer_impl() {
            if !config.is_recurrent[layer] {
                continue;
            }
            let names = [
                format!("blk.{layer}.ssm_alpha.weight"),
                format!("blk.{layer}.ssm_beta.weight"),
            ];
            let weights = names.each_ref().map(|name| {
                crate::models::qwen35::trunk::weights::load_weight(source.as_ref(), name).unwrap()
            });
            check_gpu_weights(
                context,
                &[(&weights[0], &names[0]), (&weights[1], &names[1])],
                &input,
            );
            checked += 2;
        }
        assert!(checked > 0, "model must have recurrent SSM matrices");
        println!("verified {checked} real SSM matrices");
    }

    #[test]
    #[ignore = "requires a physical Vulkan GPU and RMI_QWEN35_MODEL"]
    fn qwen35_real_moe_weights_run_on_vulkan() {
        let context = crate::vulkan::leaked_test_context();
        assert!(!context.is_software_icd());
        let source = crate::open_model_source(
            std::path::Path::new(
                &std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL required"),
            ),
            crate::ComponentRole::Llm,
        )
        .unwrap();
        let model = super::Qwen35Model::from_source(source.as_ref()).unwrap();
        let gpu = super::Qwen35VulkanSession::try_new_rows(&model, 4, 1, context)
            .unwrap()
            .unwrap();
        let cfg = model.config.moe.as_ref().unwrap();
        let width = model.config.n_embd;
        let input = (0..width)
            .map(|i| ((i * 29 % 251) as f32 - 125.0) / 97.0)
            .collect::<Vec<_>>();
        let pool = crate::ComputePool::new(8);
        let mut prepared =
            crate::ops::kernel::PreparedRows::new(1, width.max(cfg.n_ff_exp).max(cfg.n_ff_shexp));
        let mut worst = 0.0f32;
        for (layer, bindings) in gpu.layers.iter().enumerate() {
            let super::FfnBindings::Moe(bindings) = bindings.ffn else {
                panic!("missing expert recorder")
            };
            gpu.ops.write_f32(gpu.layout.normed, &input).unwrap();
            gpu.ops.zero_region(gpu.layout.x).unwrap();
            let commands = super::TokenCommands::begin(context).unwrap();
            gpu.record_moe(&commands, bindings, 1).unwrap();
            commands.submit_and_wait().unwrap();
            let mut actual = vec![0.0; width];
            gpu.ops.read_f32_into(gpu.layout.x, &mut actual).unwrap();
            let mut expected = vec![0.0; width];
            let moe = model.layers[layer].moe.as_ref().unwrap();
            let _cpu = crate::compute::ComputePolicy::Cpu.cpu_scope();
            crate::models::qwen35::trunk::moe::forward_qwen35moe_token(
                moe,
                cfg,
                cfg.weights_scale,
                &input,
                &mut expected,
                &mut prepared,
                &pool,
                layer,
                0,
            )
            .unwrap();
            let mut probabilities = moe.gate_inp.matmul(&input);
            crate::ops::softmax_inplace(&mut probabilities);
            let mut ids = (0..cfg.n_expert).collect::<Vec<_>>();
            ids.sort_by(|&a, &b| {
                probabilities[b]
                    .total_cmp(&probabilities[a])
                    .then_with(|| a.cmp(&b))
            });
            let mut actual_ids = vec![0.0; cfg.n_expert_used];
            gpu.ops
                .read_f32_into(gpu.layout.expert_ids, &mut actual_ids)
                .unwrap();
            assert_eq!(
                actual_ids
                    .iter()
                    .map(|v| v.to_bits() as usize)
                    .collect::<Vec<_>>(),
                ids[..cfg.n_expert_used]
            );
            let mut max_abs = 0.0f32;
            for (&a, &b) in actual.iter().zip(&expected) {
                max_abs = max_abs.max((a - b).abs());
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 + b.abs() * 1e-4,
                    "layer {layer}: {a} != {b}"
                );
            }
            worst = worst.max(max_abs);
            println!("real MoE layer={layer}: exact selected IDs, bounded routed+shared output, max_abs={max_abs:.8e}");
        }
        println!(
            "verified {} real MoE blocks, worst max_abs={worst:.8e}",
            gpu.layers.len()
        );
    }

    #[test]
    fn qwen35_full_model_requires_shader_float16() {
        assert!(check_device_eligibility(false)
            .expect_err("full-model Qwen3.5 must stay on CPU without shaderFloat16")
            .contains("shaderFloat16"));
    }

    #[test]
    fn invalid_gpu_token_keeps_dense_kv_and_recurrent_shadow_unchanged() {
        let mut cache = KvCache::new_f32(1, 2, 2);
        let mut conv = vec![vec![1.0, 2.0]];
        let mut ssm = vec![vec![3.0, 4.0, 5.0]];

        let error = commit_shadow_state(
            &mut cache,
            &mut conv,
            &mut ssm,
            0,
            2,
            2,
            &[10.0, 11.0],
            &[12.0, 13.0],
            &[20.0, 21.0],
            &[30.0, 31.0],
        )
        .expect_err("short SSM state must abort the complete shadow commit");
        assert!(error.contains("SSM"));
        let KvCache::F32(cache) = cache else {
            unreachable!()
        };
        assert_eq!(cache.k, vec![0.0; 4]);
        assert_eq!(cache.v, vec![0.0; 4]);
        assert_eq!(conv, [vec![1.0, 2.0]]);
        assert_eq!(ssm, [vec![3.0, 4.0, 5.0]]);
    }

    #[test]
    fn complete_gpu_token_commits_dense_kv_and_recurrent_shadow_together() {
        let mut cache = KvCache::new_f32(1, 2, 2);
        let mut conv = vec![vec![1.0, 2.0]];
        let mut ssm = vec![vec![3.0, 4.0, 5.0]];

        commit_shadow_state(
            &mut cache,
            &mut conv,
            &mut ssm,
            1,
            2,
            2,
            &[10.0, 11.0],
            &[12.0, 13.0],
            &[20.0, 21.0],
            &[30.0, 31.0, 32.0],
        )
        .unwrap();

        let KvCache::F32(cache) = cache else {
            unreachable!()
        };
        assert_eq!(cache.k, [0.0, 0.0, 10.0, 11.0]);
        assert_eq!(cache.v, [0.0, 12.0, 0.0, 13.0]);
        assert_eq!(conv, [vec![20.0, 21.0]]);
        assert_eq!(ssm, [vec![30.0, 31.0, 32.0]]);
    }

    fn layout_config() -> Qwen35Config {
        Qwen35Config {
            n_embd: 8,
            n_layer: 3,
            n_nextn: 1,
            n_head: 2,
            n_head_kv: 1,
            n_ff: 12,
            n_ctx: 16,
            vocab_size: 32,
            rope_freq_base: 10_000.0,
            norm_eps: 1e-6,
            rope_dimension_count: 4,
            rope_dimension_sections: [1, 1, 0, 0],
            ssm_d_conv: 2,
            ssm_d_state: 4,
            ssm_n_group: 1,
            ssm_dt_rank: 2,
            ssm_d_inner: 8,
            full_attention_interval: 2,
            is_recurrent: vec![true, false],
            key_length: 4,
            value_length: 4,
            moe: None,
            qwen4: None,
            bidirectional: false,
        }
    }

    #[test]
    fn half_storage_only_packs_the_dense_cache() {
        let mut c = layout_config();
        c.n_nextn = 0;
        let layout =
            |half| Qwen35ArenaLayout::layout_with_kv(&c, 7, 2, 1, 0, 0, false, half).unwrap();
        let (a, b) = (layout(true), layout(false));
        assert_eq!(a.kv_k.size * 2, b.kv_k.size);
        assert_eq!(a.kv_v.size * 2, b.kv_v.size);
        assert_eq!(a.kv_delta_k.size, b.kv_delta_k.size);
        assert_eq!(a.kv_delta_v.size, b.kv_delta_v.size);
        assert_eq!(a.conv_state.size, b.conv_state.size);
        assert_eq!(a.ssm_state.size, b.ssm_state.size);
    }

    #[test]
    fn arena_layout_carries_complete_transaction_state() {
        let config = layout_config();
        let capacity = 7;
        let layout = Qwen35ArenaLayout::new(&config, capacity).unwrap();

        // One dense target visit plus the draft head. Deltas retain all
        // three logical positions expected by the host shadow.
        assert_eq!(layout.dense_layers, 1);
        assert_eq!(layout.kv_k.size, 2 * capacity * 4 * 4);
        assert_eq!(layout.kv_v.size, layout.kv_k.size);
        assert_eq!(layout.kv_delta_k.size, 3 * 4 * 4);
        assert_eq!(layout.conv_state.size, 2 * 2 * 16 * 4);
        assert_eq!(layout.ssm_state.size, 2 * 2 * 4 * 4 * 4);
        // The quantized activation buffer holds the widest row of the
        // model: the draft head's projection takes twice the model width.
        assert_eq!(layout.q8.size, 2 * config.n_embd);
        assert_eq!(layout.q8k.size, 2 * config.n_embd);
        // A checkpoint with a draft head projects a whole verification batch.
        assert_eq!(layout.logits.size, config.vocab_size * 4);
        assert_eq!(layout.logits_rows.size, config.vocab_size * 4);
        // The head's own row buffers: one row of the model width each, and
        // the projection's buffer is twice that wide.
        assert_eq!(layout.mtp_fused.size, 2 * config.n_embd * 4);
        assert_eq!(layout.mtp_proj.size, config.n_embd * 4);
        assert_eq!(layout.mtp_logits.size, config.vocab_size * 4);
        // The capture keeps the recurrent layers' projections: one slot per
        // recurrent layer, one row of each projection's width.
        let recurrent = config
            .is_recurrent
            .iter()
            .filter(|recurrent| **recurrent)
            .count();
        assert_eq!(layout.capture_qkv.size, recurrent * config.conv_dim() * 4);
        assert_eq!(layout.capture_z.size, recurrent * config.value_dim() * 4);
        assert_eq!(layout.capture_beta.size, recurrent * config.ssm_dt_rank * 4);
        assert_eq!(layout.capture_alpha.size, layout.capture_beta.size);
        assert!(layout.total_size() >= layout.ssm_state.end());

        let mut config = config;
        config.n_nextn = 0;
        let layout = Qwen35ArenaLayout::new_rows(&config, 7, 3).unwrap();
        assert_eq!(layout.logits_rows.size, 0, "no draft head, no row buffer");
        assert_eq!(layout.capture_qkv.size, 0, "no draft head, no capture");
        let mut config = config;
        config.n_nextn = 1;
        config.moe = Some(crate::models::qwen35::trunk::config::Qwen35Moe {
            n_expert: 32,
            n_expert_used: 8,
            n_ff_exp: 16,
            n_ff_shexp: 20,
            weights_scale: 1.0,
            reference_arithmetic: true,
        });
        for rows in [1, 3, 16] {
            let layout = Qwen35ArenaLayout::new_rows(&config, 16, rows).unwrap();
            assert_eq!(layout.router_logits.size, rows * 32 * 4);
            assert_eq!(layout.shared_gate.size, rows * 4);
            assert_eq!(layout.ffn_gate.size, rows.max(9) * 20 * 4);
            assert_eq!(layout.ffn_up.size, layout.ffn_gate.size);
            assert_eq!(layout.down.size, rows.max(9) * config.n_embd * 4);
            assert!(layout.ffn_gate.end() <= layout.ffn_up.offset);
            assert!(layout.ffn_up.end() <= layout.down.offset);
        }
    }

    #[test]
    fn arena_allocates_the_speculative_capture_on_demand() {
        // A target without a draft head still runs a speculative
        // verification when a sidecar brings the draft: the arena has to
        // hold the rows the verification projects, and the recurrent
        // layers' projections the rollback replays. Both are asked for per
        // session, so neither may be tied to the draft head.
        let mut config = layout_config();
        config.n_nextn = 0;
        let rows = 3;
        let plain = Qwen35ArenaLayout::new_rows(&config, 7, rows).unwrap();
        assert_eq!(plain.logits_rows.size, 0, "no draft head, no row buffer");
        assert_eq!(plain.capture_qkv.size, 0, "no draft head, no capture");

        let layout =
            Qwen35ArenaLayout::new_rows_with_streams(&config, 7, rows, 0, config.n_ff, 9, true)
                .unwrap();
        assert_eq!(layout.logits_rows.size, 9 * config.vocab_size * 4);
        let recurrent = config
            .is_recurrent
            .iter()
            .filter(|recurrent| **recurrent)
            .count();
        assert_eq!(
            layout.capture_qkv.size,
            recurrent * rows * config.conv_dim() * 4
        );
        assert_eq!(
            layout.capture_z.size,
            recurrent * rows * config.value_dim() * 4
        );
    }

    #[test]
    fn loop_stream_arena_keeps_routing_branch_and_visit_caches_disjoint() {
        let config = layout_config();
        for rows in [1, 3] {
            let ordinary = Qwen35ArenaLayout::new_rows(&config, 7, rows).unwrap();
            assert_eq!(ordinary.mhc_residual.size, 0);
            for streams in [2, 4] {
                let layout = Qwen35ArenaLayout::new_rows_with_streams(
                    &config,
                    7,
                    rows,
                    streams,
                    config.n_ff,
                    0,
                    false,
                )
                .unwrap();
                assert_eq!(layout.mhc_residual.size, rows * streams * config.n_embd * 4);
                assert_eq!(layout.mhc_normed.size, layout.mhc_residual.size);
                assert_eq!(layout.mhc_logits.size, rows * streams * (2 + streams) * 4);
                assert_eq!(layout.mhc_post.size, rows * streams * 4);
                assert_eq!(layout.mhc_mix.size, rows * streams * streams * 4);
                assert_eq!(layout.kv_k.size, ordinary.kv_k.size);
                assert_eq!(layout.kv_delta_k.size, ordinary.kv_delta_k.size);
                assert_eq!(layout.conv_state.size, ordinary.conv_state.size);
                assert_eq!(layout.ssm_state.size, ordinary.ssm_state.size);
                let regions = [
                    layout.x,
                    layout.normed,
                    layout.projection,
                    layout.down,
                    layout.kv_k,
                    layout.kv_v,
                    layout.kv_delta_k,
                    layout.kv_delta_v,
                    layout.conv_state,
                    layout.ssm_state,
                    layout.mhc_residual,
                    layout.mhc_normed,
                    layout.mhc_logits,
                    layout.mhc_post,
                    layout.mhc_mix,
                ];
                for (index, region) in regions.iter().enumerate() {
                    assert_eq!(region.offset % 16, 0);
                    assert!(region.size > 0 && region.end() <= layout.total_size());
                    for previous in &regions[..index] {
                        assert!(region.end() <= previous.offset || previous.end() <= region.offset);
                    }
                }
            }
        }
    }

    #[test]
    fn interleaved_mrope_coefficients_match_cpu_axes_for_unequal_positions() {
        for scalar in [false, true] {
            let _scope = crate::ops::ScalarDispatchScope::new(scalar);
            for dim in [16, 32, 64, 128] {
                for sections in [[2, 3, 1, 0], [16, 24, 24, 0]] {
                    for positions in [[0; 4], [7, 11, 13, 17], [211, 3, 997, 17]] {
                        let mut coefficients = vec![0.0; dim];
                        super::fill_mrope_layout(
                            &mut coefficients,
                            positions,
                            sections,
                            1_000_000.0,
                            true,
                        )
                        .unwrap();
                        let mut expected = vec![0.0; dim];
                        expected[..dim / 2].fill(1.0);
                        crate::ops::rope_mrope_interleaved(
                            &mut expected,
                            positions,
                            sections,
                            dim,
                            1_000_000.0,
                            dim,
                        );
                        assert_eq!(
                            coefficients.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "scalar={scalar} dim={dim} sections={sections:?} positions={positions:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mrope_coefficients_reproduce_the_cpu_transform() {
        let positions = [1, 2, 3, 4];
        let sections = [1, 1, 0, 0];
        let mut coefficients = [0.0f32; 4];
        fill_mrope(&mut coefficients, positions, sections, 10_000.0).unwrap();

        let mut expected = [1.0f32, 2.0, 3.0, 4.0];
        crate::ops::rope_mrope(&mut expected, positions, sections, 4, 10_000.0);
        let actual = [
            1.0f32.mul_add(coefficients[0], -(3.0 * coefficients[2])),
            2.0f32.mul_add(coefficients[1], -(4.0 * coefficients[3])),
            1.0f32.mul_add(coefficients[2], 3.0 * coefficients[0]),
            2.0f32.mul_add(coefficients[3], 4.0 * coefficients[1]),
        ];
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        for dim in [32, 64, 128] {
            for positions in [[0; 4], [3; 4], [7, 11, 13, 17]] {
                let mut coefficients = vec![0.0; dim];
                fill_mrope(&mut coefficients, positions, [16, 24, 24, 0], 1_000_000.0).unwrap();
                let mut expected = vec![0.0; dim];
                expected[..dim / 2].fill(1.0);
                crate::ops::rope_mrope(&mut expected, positions, [16, 24, 24, 0], dim, 1_000_000.0);
                assert_eq!(
                    coefficients.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        }
    }

    /// Time the recurrent SSM dispatch on its own.
    ///
    /// The chunk timing only says how long a whole prefill chunk took; the
    /// scan needs a number of its own, because a chunk is a mix of the
    /// recurrent layers, the dense layers and the projections.
    #[test]
    #[ignore = "requires a Vulkan device and RMI_QWEN35_MODEL"]
    fn qwen35_ssm_dispatch_timing() {
        let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
        let source =
            crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm)
                .unwrap();
        let model = super::Qwen35Model::from_source(source.as_ref()).unwrap();
        let context = crate::vulkan::leaked_test_context();
        let config = &model.config;
        let layer_index = config
            .is_recurrent
            .iter()
            .position(|is_recurrent| *is_recurrent)
            .expect("the model has recurrent layers");
        let value_heads = config.ssm_dt_rank;
        let key_heads = config.ssm_n_group;
        let head_dim = config.head_v_dim();
        let layer_count = config.n_layer_impl();
        println!(
            "model: layers={layer_count} recurrent={} value_heads={value_heads} key_heads={key_heads} \
             head_dim={head_dim}",
            config.is_recurrent.iter().filter(|r| **r).count()
        );
        for rows in [1usize, 8, 64] {
            let mut gpu = super::Qwen35VulkanSession::try_new_rows(&model, 256, rows, context)
                .unwrap()
                .unwrap();
            let super::AttentionBindings::Recurrent(recurrent) = &gpu.layers[layer_index].attention
            else {
                panic!("layer {layer_index} is not recurrent");
            };
            let fill = |count: usize, seed: f32| -> Vec<f32> {
                (0..count)
                    .map(|index| ((index as f32 * seed) % 1.0) - 0.5)
                    .collect()
            };
            gpu.ops
                .write_f32(gpu.layout.q, &fill(rows * key_heads * head_dim, 0.017))
                .unwrap();
            gpu.ops
                .write_f32(gpu.layout.k, &fill(rows * key_heads * head_dim, 0.031))
                .unwrap();
            gpu.ops
                .write_f32(gpu.layout.v, &fill(rows * value_heads * head_dim, 0.023))
                .unwrap();
            gpu.ops
                .write_f32(gpu.layout.z, &fill(rows * value_heads * head_dim, 0.041))
                .unwrap();
            gpu.ops
                .write_f32(gpu.layout.beta, &fill(rows * value_heads, 0.011))
                .unwrap();
            gpu.ops
                .write_f32(gpu.layout.alpha, &fill(rows * value_heads, 0.013))
                .unwrap();
            // One warm-up pass, then the timed ones.
            let mut elapsed = Vec::new();
            for _ in 0..3 {
                let commands = super::TokenCommands::begin(context).unwrap();
                gpu.ops
                    .record_qwen35_recurrent_ssm_layout(
                        &commands,
                        recurrent.ssm,
                        gpu.layout.q,
                        gpu.layout.k,
                        gpu.layout.v,
                        gpu.layout.z,
                        gpu.layout.beta,
                        gpu.layout.alpha,
                        gpu.layout.attn,
                        gpu.layout.ssm_state,
                        layer_index,
                        layer_count,
                        key_heads,
                        value_heads,
                        head_dim,
                        config.norm_eps,
                        rows,
                        gpu.mhc.is_some(),
                        false,
                    )
                    .unwrap();
                let start = std::time::Instant::now();
                commands.submit_and_wait().unwrap();
                elapsed.push(start.elapsed().as_secs_f64());
            }
            let best = elapsed.iter().copied().fold(f64::INFINITY, f64::min);
            println!(
                "ssm dispatch rows={rows}: best={best:.4}s all={elapsed:?} per_row={:.1}us",
                best / rows as f64 * 1e6
            );
        }
    }

    /// Time the parts of one layer.
    ///
    /// The chunk timing says a prefill chunk takes seconds; this says which
    /// dispatch inside a layer is responsible.
    #[test]
    #[ignore = "requires a Vulkan device and RMI_QWEN35_MODEL"]
    fn qwen35_layer_part_timing() {
        let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
        let source =
            crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm)
                .unwrap();
        let model = super::Qwen35Model::from_source(source.as_ref()).unwrap();
        let context = crate::vulkan::leaked_test_context();
        let config = &model.config;
        let rows = 64;
        let mut gpu = super::Qwen35VulkanSession::try_new_rows(&model, 256, rows, context)
            .unwrap()
            .unwrap();
        let recurrent_index = config
            .is_recurrent
            .iter()
            .position(|is_recurrent| *is_recurrent)
            .expect("the model has recurrent layers");
        let dense_index = config
            .is_recurrent
            .iter()
            .position(|is_recurrent| !*is_recurrent)
            .expect("the model has dense layers");
        let projection = super::RecurrentProjection {
            qkv: gpu.layout.raw_qkv,
            z: gpu.layout.z,
            beta: gpu.layout.beta,
            alpha: gpu.layout.alpha,
        };
        let dense_raw_q = config.n_head * config.n_embd_head();
        let dense_kv = config.n_head_kv * config.n_embd_head();
        // Time a dispatch: the recording is CPU-side, the wait is the GPU.
        let mut timed = |name: &str, record: &mut dyn FnMut(&super::TokenCommands<'_>)| {
            let mut record_time = 0.0;
            let mut gpu_time = 0.0;
            for _ in 0..3 {
                let commands = super::TokenCommands::begin(context).unwrap();
                let start = std::time::Instant::now();
                record(&commands);
                record_time += start.elapsed().as_secs_f64();
                let start = std::time::Instant::now();
                commands.submit_and_wait().unwrap();
                gpu_time += start.elapsed().as_secs_f64();
            }
            println!(
                "{name}: record={:.4}s gpu={:.4}s",
                record_time / 3.0,
                gpu_time / 3.0
            );
        };
        {
            let super::AttentionBindings::Recurrent(recurrent) =
                &gpu.layers[recurrent_index].attention
            else {
                panic!("layer {recurrent_index} is not recurrent");
            };
            let recurrent = *recurrent;
            timed("recurrent projection", &mut |commands| {
                gpu.record_recurrent_projection(
                    commands,
                    &recurrent,
                    gpu.layout.normed,
                    rows,
                    projection,
                )
                .unwrap();
            });
            timed("recurrent conv+ssm", &mut |commands| {
                gpu.record_recurrent_state_update(
                    commands,
                    recurrent_index,
                    &recurrent,
                    projection,
                    rows,
                )
                .unwrap();
            });
        }
        {
            let super::AttentionBindings::Dense(dense) = &gpu.layers[dense_index].attention else {
                panic!("layer {dense_index} is not dense");
            };
            let dense = *dense;
            timed("dense qkv", &mut |commands| {
                gpu.record_weight_group(
                    commands,
                    dense.qkv,
                    gpu.layout.normed,
                    [
                        (gpu.layout.raw_qkv, dense_raw_q),
                        (gpu.layout.raw_k, dense_kv),
                        (gpu.layout.v, dense_kv),
                    ],
                    config.n_embd,
                    rows,
                )
                .unwrap();
            });
            timed("dense attention", &mut |commands| {
                gpu.record_gated_attention(commands, dense.prepare, 0, dense_index, 0, rows)
                    .unwrap();
            });
            timed("dense output", &mut |commands| {
                gpu.record_weights(
                    commands,
                    dense.output,
                    gpu.layout.attn,
                    &[(gpu.layout.projection, config.n_embd)],
                    config.n_embd,
                    rows,
                )
                .unwrap();
            });
            let super::FfnBindings::Dense { gate_up, down } = &gpu.layers[dense_index].ffn else {
                panic!("layer {dense_index} is not dense");
            };
            let (gate_up, down) = (*gate_up, *down);
            timed("dense ffn gate+up", &mut |commands| {
                gpu.record_weight_group(
                    commands,
                    gate_up,
                    gpu.layout.normed,
                    [
                        (gpu.layout.ffn_gate, config.n_ff),
                        (gpu.layout.ffn_up, config.n_ff),
                    ],
                    config.n_embd,
                    rows,
                )
                .unwrap();
            });
            timed("dense ffn down", &mut |commands| {
                gpu.record_weights(
                    commands,
                    down,
                    gpu.layout.ffn_up,
                    &[(gpu.layout.down, config.n_embd)],
                    config.n_ff,
                    rows,
                )
                .unwrap();
            });
        }
    }
}
