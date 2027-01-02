//! `qwen35moe` routed + shared experts.
//!
//! Follows the oracle's `graph::build_layer_ffn`
//! (`src/models/qwen35moe.cpp`, pin `69f201a2`):
//!
//! ```text
//! moe_out   = build_moe_ffn(cur, gate_inp, up_exps, gate_exps, down_exps,
//!                          n_expert, n_expert_used, LLM_FFN_SILU, norm=true,
//!                          expert_weights_scale, SOFTMAX)
//! ffn_shexp = build_ffn(cur, up_shexp, gate_shexp, down_shexp,
//!                       LLM_FFN_SILU, LLM_FFN_PAR)      // already cur + shared
//! cur       = moe_out + ffn_shexp * sigmoid(gate_inp_shexp . cur)
//! ```
//!
//! `LLM_FFN_PAR` here is llama.cpp's *gate mode*, not a residual: it makes the
//! gate projection read the block input instead of the up-projection output,
//! so the shared expert is `down(silu(gate @ x) * (up @ x))` rather than a
//! textbook SwiGLU. `build_ffn` adds no residual of its own, which is why the
//! outer `moe_out + ...` is the only add in the graph.
//!
//! Routing is a softmax over all experts followed by top-k with the selected
//! weights re-normalised (`norm = true`) and scaled by `expert_weights_scale`.
//! Ties sort by ascending index, matching `ggml_argsort_top_k`, which does not
//! swap the top two on a tie.

use super::config::Qwen35Moe;
use super::scratch::Qwen35Scratchpad;
use super::trace;
use super::weights::Qwen35MoeWeights;
use crate::core::thread_pool::ComputePool;
use crate::ops::activation::silu_inplace;
use crate::ops::kernel::{
    matmul_prepared_jobs, PreparedMatmulJob, PreparedRows, QuantizedTensor, Weight,
};

/// Routed + shared expert output for one token, written into `out`.
///
/// `layer` and `step` key the `RMI_PARITY_TRACE` checkpoints. They are
/// positional: without them every record lands in the same append-mode files
/// and none can be attributed, which is how the earlier attempt at MoE parity
/// ended up unfalsifiable.
pub(crate) fn forward_qwen35moe_token(
    moe: &Qwen35MoeWeights<'_>,
    cfg: &Qwen35Moe,
    weights_scale: f32,
    input: &[f32],
    out: &mut [f32],
    prepared: &mut PreparedRows,
    pool: &ComputePool,
    layer: usize,
    step: usize,
) -> Result<(), String> {
    let n_embd = input.len();
    let mut logits = vec![0.0f32; moe.n_expert];
    let mut shared_gate = [0.0f32];
    prepared.prepare(
        input,
        1,
        n_embd,
        moe.gate_inp.needs_q8_0_activation(),
        moe.gate_inp.uses_q8_k(),
    )?;
    if let Some(gate) = &moe.gate_inp_shexp {
        let shared_gate_weight =
            crate::ops::kernel::Weight::from_quantized(crate::ops::kernel::QuantizedTensor::F32 {
                data: gate.clone(),
                n_in: n_embd,
                n_out: 1,
            });
        prepared.matmul_group(
            input,
            [
                (&moe.gate_inp, &mut logits[..]),
                (&shared_gate_weight, &mut shared_gate[..]),
            ],
            pool,
        )?;
    } else {
        prepared.matmul(&moe.gate_inp, input, &mut logits, pool)?;
    }
    let (chosen, scaled) = route_experts(&logits, cfg.n_expert_used, weights_scale, layer, step)?;

    // Rust-only, no oracle counterpart: the block input both expert paths read.
    // The compare script reports it as unjoinable rather than failing on it.
    trace::layer_1d("ffn_moe_input", layer, step, input);

    let mut routed = vec![0.0f32; n_embd];
    for (slot, &expert) in chosen.iter().enumerate() {
        let gate_w = moe.gate(expert);
        let up_w = moe.up(expert);
        let down_w = moe.down(expert);
        let mut gate = vec![0.0f32; moe.n_ff_exp];
        let mut up = vec![0.0f32; moe.n_ff_exp];
        prepared.prepare(
            input,
            1,
            n_embd,
            gate_w.needs_q8_0_activation() || up_w.needs_q8_0_activation(),
            gate_w.uses_q8_k() || up_w.uses_q8_k(),
        )?;
        prepared.matmul_group(
            input,
            [(&gate_w, &mut gate[..]), (&up_w, &mut up[..])],
            pool,
        )?;
        silu_inplace(&mut gate);
        for (g, u) in gate.iter_mut().zip(up) {
            *g *= u;
        }
        let mut down = vec![0.0f32; n_embd];
        prepared.prepare(
            &gate,
            1,
            moe.n_ff_exp,
            down_w.needs_q8_0_activation(),
            down_w.uses_q8_k(),
        )?;
        prepared.matmul(&down_w, &gate, &mut down, pool)?;
        let score = scaled[slot];
        for (o, v) in routed.iter_mut().zip(down) {
            *o += score * v;
        }
    }
    // `ffn_moe_out` is the routed term alone, before the shared expert is added.
    trace::layer_1d("ffn_moe_out", layer, step, &routed);

    // Shared expert. With LLM_FFN_PAR the gate projection reads `input`
    // directly, so this is `silu(gate @ input) * (up @ input)`.
    out.copy_from_slice(&routed);
    add_shared_expert(
        moe,
        cfg,
        input,
        out,
        prepared,
        pool,
        shared_gate[0],
        layer,
        step,
    )?;
    Ok(())
}

/// Routed + shared expert output for a CPU token batch.
///
/// The arithmetic is the same as [`forward_qwen35moe_token`]; the batching
/// only keeps each prepared activation and replaces the per-projection pool
/// dispatches with three dispatches per layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_qwen35moe_batch(
    moe: &Qwen35MoeWeights<'_>,
    cfg: &Qwen35Moe,
    weights_scale: f32,
    input: &[f32],
    n_tokens: usize,
    out: &mut [f32],
    prepared: &mut PreparedRows,
    scratch: &mut super::scratch::Qwen35MoeScratch,
    pool: &ComputePool,
    layer: usize,
    base_step: usize,
) -> Result<(), String> {
    let n_embd = moe.n_embd;
    let n_ff_exp = moe.n_ff_exp;
    let used = cfg.n_expert_used;
    if n_tokens == 0 || used == 0 || used > moe.n_expert {
        return Err("invalid qwen35moe batch dimensions".into());
    }
    let input_len = n_tokens
        .checked_mul(n_embd)
        .ok_or("qwen35moe batch input shape overflow")?;
    if input.len() != input_len || out.len() != input_len {
        return Err("qwen35moe batch input/output shape mismatch".into());
    }
    let assignments = n_tokens
        .checked_mul(used)
        .ok_or("qwen35moe batch assignment overflow")?;

    let gate_probe = moe.gate(0);
    let up_probe = moe.up(0);
    let down_probe = moe.down(0);
    let has_shared = moe.gate_shexp.is_some() && moe.up_shexp.is_some() && moe.down_shexp.is_some();
    let n_ff_shexp = cfg.n_ff_shexp;
    if has_shared
        && (n_ff_shexp == 0
            || moe
                .gate_shexp
                .as_ref()
                .is_some_and(|w| w.n_out != n_ff_shexp)
            || moe.up_shexp.as_ref().is_some_and(|w| w.n_out != n_ff_shexp)
            || moe
                .down_shexp
                .as_ref()
                .is_some_and(|w| w.n_in != n_ff_shexp || w.n_out != n_embd))
    {
        return Err("qwen35moe shared expert shape does not match the configuration".into());
    }

    let mut need_q8 = moe.gate_inp.needs_q8_0_activation()
        || gate_probe.needs_q8_0_activation()
        || up_probe.needs_q8_0_activation();
    let mut need_q8k = moe.gate_inp.uses_q8_k() || gate_probe.uses_q8_k() || up_probe.uses_q8_k();
    if has_shared {
        let gate = moe.gate_shexp.as_ref().unwrap();
        let up = moe.up_shexp.as_ref().unwrap();
        need_q8 |= gate.needs_q8_0_activation() || up.needs_q8_0_activation();
        need_q8k |= gate.uses_q8_k() || up.uses_q8_k();
    }
    prepared.prepare(input, n_tokens, n_embd, need_q8, need_q8k)?;

    scratch.router_logits.resize(n_tokens * moe.n_expert, 0.0);
    scratch.shared_router_gate.resize(n_tokens, 0.0);
    scratch.shared_router_gate.fill(0.0);
    let shared_router_weight = (has_shared && moe.gate_inp_shexp.is_some()).then(|| {
        Weight::from_quantized(QuantizedTensor::F32 {
            data: moe.gate_inp_shexp.as_ref().unwrap().clone(),
            n_in: n_embd,
            n_out: 1,
        })
    });
    {
        let super::scratch::Qwen35MoeScratch {
            router_logits,
            shared_router_gate,
            ..
        } = &mut *scratch;
        let mut jobs =
            Vec::with_capacity(n_tokens * (1 + usize::from(shared_router_weight.is_some())));
        let mut logits_chunks = router_logits.chunks_exact_mut(moe.n_expert);
        let mut gate_chunks = shared_router_gate.chunks_exact_mut(1);
        for token in 0..n_tokens {
            let logits = logits_chunks.next().unwrap();
            jobs.push(PreparedMatmulJob {
                weight: &moe.gate_inp,
                prepared: &*prepared,
                input,
                row: token,
                output: logits,
            });
            if let Some(weight) = shared_router_weight.as_ref() {
                jobs.push(PreparedMatmulJob {
                    weight,
                    prepared: &*prepared,
                    input,
                    row: token,
                    output: gate_chunks.next().unwrap(),
                });
            }
        }
        matmul_prepared_jobs(&mut jobs, pool)?;
    }

    scratch.chosen.clear();
    scratch.scores.clear();
    scratch.chosen.reserve(assignments);
    scratch.scores.reserve(assignments);
    for token in 0..n_tokens {
        let step = base_step + token;
        let (chosen, scaled) = route_experts(
            &scratch.router_logits[token * moe.n_expert..(token + 1) * moe.n_expert],
            used,
            weights_scale,
            layer,
            step,
        )?;
        scratch.chosen.extend_from_slice(&chosen);
        scratch.scores.extend_from_slice(&scaled);
        trace::layer_1d(
            "ffn_moe_input",
            layer,
            step,
            &input[token * n_embd..(token + 1) * n_embd],
        );
    }

    scratch.expert_gate.resize(assignments * n_ff_exp, 0.0);
    scratch.expert_up.resize(assignments * n_ff_exp, 0.0);
    scratch.expert_down.resize(assignments * n_embd, 0.0);
    if has_shared {
        scratch.shared_gate.resize(n_tokens * n_ff_shexp, 0.0);
        scratch.shared_up.resize(n_tokens * n_ff_shexp, 0.0);
        scratch.shared_down.resize(n_tokens * n_embd, 0.0);
    }

    let mut gate_weights = Vec::with_capacity(assignments);
    let mut up_weights = Vec::with_capacity(assignments);
    for &expert in &scratch.chosen {
        gate_weights.push(moe.gate(expert));
        up_weights.push(moe.up(expert));
    }
    {
        let super::scratch::Qwen35MoeScratch {
            chosen,
            expert_gate,
            expert_up,
            shared_gate,
            shared_up,
            ..
        } = &mut *scratch;
        let mut jobs = Vec::with_capacity(assignments * 2 + n_tokens * 2 * usize::from(has_shared));
        let mut gate_chunks = expert_gate.chunks_exact_mut(n_ff_exp);
        let mut up_chunks = expert_up.chunks_exact_mut(n_ff_exp);
        for (index, _expert) in chosen.iter().enumerate() {
            let token = index / used;
            jobs.push(PreparedMatmulJob {
                weight: &gate_weights[index],
                prepared: &*prepared,
                input,
                row: token,
                output: gate_chunks.next().unwrap(),
            });
            jobs.push(PreparedMatmulJob {
                weight: &up_weights[index],
                prepared: &*prepared,
                input,
                row: token,
                output: up_chunks.next().unwrap(),
            });
        }
        if has_shared {
            let gate_weight = moe.gate_shexp.as_ref().unwrap();
            let up_weight = moe.up_shexp.as_ref().unwrap();
            let mut shared_gate_chunks = shared_gate.chunks_exact_mut(n_ff_shexp);
            let mut shared_up_chunks = shared_up.chunks_exact_mut(n_ff_shexp);
            for token in 0..n_tokens {
                jobs.push(PreparedMatmulJob {
                    weight: gate_weight,
                    prepared: &*prepared,
                    input,
                    row: token,
                    output: shared_gate_chunks.next().unwrap(),
                });
                jobs.push(PreparedMatmulJob {
                    weight: up_weight,
                    prepared: &*prepared,
                    input,
                    row: token,
                    output: shared_up_chunks.next().unwrap(),
                });
            }
        }
        matmul_prepared_jobs(&mut jobs, pool)?;
    }

    for (gate, up) in scratch
        .expert_gate
        .chunks_exact_mut(n_ff_exp)
        .zip(scratch.expert_up.chunks_exact(n_ff_exp))
    {
        silu_inplace(gate);
        for (g, u) in gate.iter_mut().zip(up) {
            *g *= *u;
        }
    }
    if has_shared {
        for (gate, up) in scratch
            .shared_gate
            .chunks_exact_mut(n_ff_shexp)
            .zip(scratch.shared_up.chunks_exact(n_ff_shexp))
        {
            silu_inplace(gate);
            for (g, u) in gate.iter_mut().zip(up) {
                *g *= *u;
            }
        }
    }

    {
        let super::scratch::Qwen35MoeScratch {
            down_prepared,
            expert_gate,
            ..
        } = &mut *scratch;
        down_prepared.prepare(
            &expert_gate[..assignments * n_ff_exp],
            assignments,
            n_ff_exp,
            down_probe.needs_q8_0_activation(),
            down_probe.uses_q8_k(),
        )?;
    }
    if has_shared {
        let down_weight = moe.down_shexp.as_ref().unwrap();
        let super::scratch::Qwen35MoeScratch {
            shared_down_prepared,
            shared_gate,
            ..
        } = &mut *scratch;
        shared_down_prepared.prepare(
            &shared_gate[..n_tokens * n_ff_shexp],
            n_tokens,
            n_ff_shexp,
            down_weight.needs_q8_0_activation(),
            down_weight.uses_q8_k(),
        )?;
    }

    let mut down_weights = Vec::with_capacity(assignments);
    for &expert in &scratch.chosen {
        down_weights.push(moe.down(expert));
    }
    {
        let super::scratch::Qwen35MoeScratch {
            expert_gate,
            expert_down,
            shared_gate,
            shared_down,
            down_prepared,
            shared_down_prepared,
            ..
        } = &mut *scratch;
        let expert_input = &expert_gate[..assignments * n_ff_exp];
        let mut jobs = Vec::with_capacity(assignments + n_tokens * usize::from(has_shared));
        let mut down_chunks = expert_down.chunks_exact_mut(n_embd);
        for index in 0..assignments {
            jobs.push(PreparedMatmulJob {
                weight: &down_weights[index],
                prepared: &*down_prepared,
                input: expert_input,
                row: index,
                output: down_chunks.next().unwrap(),
            });
        }
        if has_shared {
            let down_weight = moe.down_shexp.as_ref().unwrap();
            let shared_input = &shared_gate[..n_tokens * n_ff_shexp];
            let mut shared_down_chunks = shared_down.chunks_exact_mut(n_embd);
            for token in 0..n_tokens {
                jobs.push(PreparedMatmulJob {
                    weight: down_weight,
                    prepared: &*shared_down_prepared,
                    input: shared_input,
                    row: token,
                    output: shared_down_chunks.next().unwrap(),
                });
            }
        }
        matmul_prepared_jobs(&mut jobs, pool)?;
    }

    for token in 0..n_tokens {
        let step = base_step + token;
        let out_row = &mut out[token * n_embd..(token + 1) * n_embd];
        out_row.fill(0.0);
        for slot in 0..used {
            let index = token * used + slot;
            let score = scratch.scores[index];
            let down = &scratch.expert_down[index * n_embd..(index + 1) * n_embd];
            for (o, v) in out_row.iter_mut().zip(down) {
                *o += score * v;
            }
        }
        trace::layer_1d("ffn_moe_out", layer, step, out_row);

        if has_shared {
            let shared = &scratch.shared_down[token * n_embd..(token + 1) * n_embd];
            trace::layer_1d("ffn_shexp", layer, step, shared);
            let gate = scratch.shared_router_gate[token];
            trace::layer_1d("shared_expert_gate", layer, step, &[gate]);
            let scale = 1.0 / (1.0 + (-gate).exp());
            trace::layer_1d("shared_expert_gate_sigmoid", layer, step, &[scale]);
            for (o, s) in out_row.iter_mut().zip(shared) {
                *o += scale * s;
            }
            if trace::trace_enabled("ffn_shexp_gated") {
                let gated: Vec<f32> = shared.iter().map(|s| scale * s).collect();
                trace::layer_1d("ffn_shexp_gated", layer, step, &gated);
            }
            trace::layer_1d("ffn_out", layer, step, out_row);
        } else {
            trace::layer_1d("ffn_shexp_gated", layer, step, &[]);
        }
    }
    Ok(())
}

/// The shared expert's gate: `gate_inp_shexp . input`.
///
/// The host path computes it next to the router logits, in one pass over
/// the prepared rows. The device path has the router on the device, so it
/// asks for the gate on its own. The weight is F32, so the dot is over the
/// f32 activation either way and the two agree.
pub(crate) fn shared_expert_gate(
    moe: &Qwen35MoeWeights<'_>,
    input: &[f32],
    prepared: &mut PreparedRows,
    pool: &ComputePool,
) -> Result<f32, String> {
    let Some(gate) = &moe.gate_inp_shexp else {
        return Ok(0.0);
    };
    let n_embd = input.len();
    // The gate weight is F32, so the activation stays f32: preparing the
    // rows for a quantized weight would only cost a quantization pass.
    prepared.prepare(input, 1, n_embd, false, false)?;
    let weight =
        crate::ops::kernel::Weight::from_quantized(crate::ops::kernel::QuantizedTensor::F32 {
            data: gate.clone(),
            n_in: n_embd,
            n_out: 1,
        });
    let mut value = [0.0f32; 1];
    prepared.matmul(&weight, input, &mut value, pool)?;
    Ok(value[0])
}

/// Add the device's shared expert term to the routed output.
///
/// The device computed the shared expert's two projections and their
/// product; this scales that term by the sigmoid of the gate and adds it
/// to the routed output.
///
/// The scale stays on the host because the host's `expf` and the
/// device's exponential differ by an ulp on some arguments, and the
/// scale multiplies the whole row: an ulp there reaches the residual,
/// where the sparse attention's block selection can turn it into a
/// different answer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_shared_expert_term(
    moe: &Qwen35MoeWeights<'_>,
    cfg: &Qwen35Moe,
    out: &mut [f32],
    term: &[f32],
    shared_gate: f32,
    layer: usize,
    step: usize,
) -> Result<(), String> {
    let _ = (moe, cfg);
    // `ffn_shexp` is the shared FFN *before* the gate multiplies it.
    trace::layer_1d("ffn_shexp", layer, step, term);
    trace::layer_1d("shared_expert_gate", layer, step, &[shared_gate]);
    let scale = 1.0 / (1.0 + (-shared_gate).exp());
    trace::layer_1d("shared_expert_gate_sigmoid", layer, step, &[scale]);
    let gated: Vec<f32> = term.iter().map(|s| scale * s).collect();
    trace::layer_1d("ffn_shexp_gated", layer, step, &gated);
    for (o, shared) in out.iter_mut().zip(term) {
        *o += scale * shared;
    }
    trace::layer_1d("ffn_out", layer, step, out);
    Ok(())
}

/// The shared expert, added to the routed output.
///
/// The gate and the up read the block input, the down reads their product,
/// and the shared gate scales the result. Both the host path and the device
/// path call this, so the shared term is the same number in both: a tower
/// whose shared expert is missing on one side only is not a rounding
/// difference but a different model.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_shared_expert(
    moe: &Qwen35MoeWeights<'_>,
    cfg: &Qwen35Moe,
    input: &[f32],
    out: &mut [f32],
    prepared: &mut PreparedRows,
    pool: &ComputePool,
    shared_gate: f32,
    layer: usize,
    step: usize,
) -> Result<(), String> {
    let n_embd = input.len();
    let (Some(up_shexp), Some(gate_shexp), Some(down_shexp)) = (
        moe.up_shexp.as_ref(),
        moe.gate_shexp.as_ref(),
        moe.down_shexp.as_ref(),
    ) else {
        // A tower with routed experts but no shared expert. `ffn_moe_out` is
        // already checkpointed above, so the routed path stays fully observable;
        // only the shexp checkpoints are unavailable, and saying so in the trace
        // beats letting them silently go missing.
        trace::layer_1d("ffn_shexp_gated", layer, step, &[]);
        return Ok(());
    };
    // The SwiGLU intermediate is `n_ff_shexp`, not the projection's output
    // width: `ffn_{up,gate}_shexp` are [n_embd, n_ff_shexp] and only
    // `ffn_down_shexp` is [n_ff_shexp, n_embd].
    let n_ff_shexp = cfg.n_ff_shexp;
    let mut shared_acc = vec![0.0f32; n_embd];
    let mut gate = vec![0.0f32; n_ff_shexp];
    let mut up = vec![0.0f32; n_ff_shexp];
    prepared.prepare(
        input,
        1,
        n_embd,
        gate_shexp.needs_q8_0_activation() || up_shexp.needs_q8_0_activation(),
        gate_shexp.uses_q8_k() || up_shexp.uses_q8_k(),
    )?;
    prepared.matmul_group(
        input,
        [(&gate_shexp, &mut gate[..]), (&up_shexp, &mut up[..])],
        pool,
    )?;
    silu_inplace(&mut gate);
    for (g, u) in gate.iter_mut().zip(up) {
        *g *= u;
    }
    prepared.prepare(
        &gate,
        1,
        n_ff_shexp,
        down_shexp.needs_q8_0_activation(),
        down_shexp.uses_q8_k(),
    )?;
    prepared.matmul(down_shexp, &gate, &mut shared_acc, pool)?;
    // `ffn_shexp` is the shared FFN *before* the gate multiplies it.
    trace::layer_1d("ffn_shexp", layer, step, &shared_acc);

    // The oracle's gate is `build_lora_mm(ffn_gate_inp_shexp, cur)` then a
    // sigmoid, emitted as two nodes. `sigmoid(x)` here is the algebraically
    // equal `1/(1+exp(-x))`; keep it as ggml writes it so the bits match.
    trace::layer_1d("shared_expert_gate", layer, step, &[shared_gate]);
    let scale = 1.0 / (1.0 + (-shared_gate).exp());
    trace::layer_1d("shared_expert_gate_sigmoid", layer, step, &[scale]);

    // cur = moe_out + ffn_shexp * sigmoid(gate_inp_shexp . cur).
    for (o, shared) in out.iter_mut().zip(&shared_acc) {
        *o += scale * shared;
    }
    // The oracle names the gated product `ffn_shexp_gated` and the final sum
    // `ffn_out`. This code used to dump the *pre*-gate accumulator under the
    // first name, which would have compared two different tensors.
    let gated: Vec<f32> = shared_acc.iter().map(|s| scale * s).collect();
    trace::layer_1d("ffn_shexp_gated", layer, step, &gated);
    trace::layer_1d("ffn_out", layer, step, out);
    Ok(())
}

/// Shared host routing for CPU and Vulkan expert projections.
pub(crate) fn route_experts(
    logits: &[f32],
    used: usize,
    weights_scale: f32,
    layer: usize,
    step: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    if logits.is_empty() || used == 0 || used > logits.len() || !weights_scale.is_finite() {
        return Err("invalid qwen35moe routing dimensions or scale".into());
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("qwen35moe router produced non-finite logits".into());
    }
    trace::layer_1d("ffn_moe_logits", layer, step, &logits);

    let mut probabilities = logits.to_vec();
    crate::ops::softmax_inplace(&mut probabilities);
    trace::layer_1d("ffn_moe_probs", layer, step, &probabilities);

    // Descending by probability, ties by ascending index: ggml_argsort_top_k
    // leaves equal keys in index order.
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        probabilities[b]
            .total_cmp(&probabilities[a])
            .then_with(|| a.cmp(&b))
    });
    order.truncate(used.min(logits.len()));
    let chosen = order;

    // The routing decision itself, as integers. This is the checkpoint that can
    // falsify a claim: "the same experts were selected" has to mean the same
    // ids in the same order, not merely a plausible-looking output.
    let chosen_ids: Vec<u32> = chosen.iter().map(|&i| i as u32).collect();
    trace::ids("ffn_moe_topk", layer, step, &chosen_ids);

    // The oracle's weight pipeline is four separate nodes and this code has to
    // reproduce each one, because `ffn_moe_weights_norm` is unscaled there:
    //   weights             = probs gathered at the chosen ids
    //   weights_sum         = row sum of those
    //   weights_sum_clamped = weights_sum clamped below at 2^-14
    //   weights_norm        = weights / weights_sum_clamped
    //   weights_scaled      = weights_norm * expert_weights_scale
    // Folding the scale into the divide, as this code used to, is algebraically
    // the same but not bit-identical: (s*p)/sum and (p/sum)*s differ in the
    // last bits, and that is exactly the magnitude that moves a router argmax.
    let gathered: Vec<f32> = chosen.iter().map(|&i| probabilities[i]).collect();
    trace::layer_1d("ffn_moe_weights", layer, step, &gathered);

    // ggml_sum_rows rounds its F64 accumulator to F32.
    let sum = gathered.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
    trace::layer_1d("ffn_moe_weights_sum", layer, step, &[sum]);

    // `ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY)` -- 2^-14. Not
    // cosmetic: without it a token whose chosen weights sum to ~0 divides by
    // ~0 and the routed output becomes non-finite.
    const SUM_FLOOR: f32 = 6.103515625e-5;
    let sum_clamped = sum.max(SUM_FLOOR);
    trace::layer_1d("ffn_moe_weights_sum_clamped", layer, step, &[sum_clamped]);

    let normed: Vec<f32> = gathered.iter().map(|w| w / sum_clamped).collect();
    trace::layer_1d("ffn_moe_weights_norm", layer, step, &normed);

    // ggml uses zero as the metadata sentinel for no additional scaling.
    let scale = if weights_scale == 0.0 {
        1.0
    } else {
        weights_scale
    };
    let scaled: Vec<f32> = normed.iter().map(|w| w * scale).collect();
    trace::layer_1d("ffn_moe_weights_scaled", layer, step, &scaled);

    Ok((chosen, scaled))
}

#[cfg(test)]
mod routing_tests {
    use super::route_experts;

    #[test]
    fn routing_preserves_tie_order_and_normalizes_selected_weights() {
        let (ids, weights) = route_experts(&[0.0, 1.0, 1.0, -2.0], 2, 1.5, 0, 0).unwrap();
        assert_eq!(ids, [1, 2]);
        assert_eq!(weights, [0.75, 0.75]);
        let (_, weights) = route_experts(&[0.0, 1.0, 1.0, -2.0], 2, 0.0, 0, 0).unwrap();
        assert_eq!(weights, [0.5, 0.5]);
        let (ids, weights) = route_experts(&[1000.0, 999.0, -1000.0], 2, 1.0, 0, 0).unwrap();
        assert_eq!(ids, [0, 1]);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for (values, used) in [
            (&[][..], 1),
            (&[f32::NAN][..], 1),
            (&[0.0][..], 0),
            (&[0.0][..], 2),
        ] {
            assert!(route_experts(values, used, 1.0, 0, 0).is_err());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::GGMLType;
    use crate::ops::kernel::{QuantizedTensor, Weight};

    #[test]
    fn routed_output_preserves_small_router_weights() {
        const WIDTH: usize = 8;
        // Pinned b96806d scalar softmax -> top-8 -> sum_rows -> div fixtures.
        // The two cases independently detect F32 selected sums and old softmax.
        for (numerators, selected, expected) in [
            (
                [
                    -5, 48, 98, -99, 3, -39, -71, 42, -46, -37, 34, -8, -86, -32, -84, -30,
                ],
                [2, 1, 7, 10, 4, 0, 11, 15],
                [
                    0.89154077,
                    0.04707655,
                    0.033076853,
                    0.020660954,
                    0.0033358126,
                    0.0020836643,
                    0.0017465759,
                    0.00047880583,
                ],
            ),
            (
                [
                    -55, -49, 88, 40, 14, -65, -80, -62, -21, -14, -4, -83, -85, 40, 40, 76,
                ],
                [2, 15, 3, 13, 14, 4, 10, 9],
                [
                    0.59113115,
                    0.29182532,
                    0.035110787,
                    0.035110787,
                    0.035110787,
                    0.0076072095,
                    0.002638664,
                    0.0014652677,
                ],
            ),
        ] {
            let logits = numerators.map(|x| x as f32 / 17.0);
            let mut router = vec![0.0; logits.len() * WIDTH];
            let mut up = vec![0.0f32; router.len()];
            let mut gate = up.clone();
            let mut down = up.clone();
            for (expert, logit) in logits.into_iter().enumerate() {
                router[expert * WIDTH] = logit;
                up[expert * WIDTH] = 1.0 / 64.0;
                gate[expert * WIDTH] = 64.0;
            }
            // Each selected expert writes its routing weight to a separate output.
            for (slot, expert) in selected.into_iter().enumerate() {
                down[expert * WIDTH + slot] = 1.0;
            }
            let bytes = |values: Vec<f32>| {
                values
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
            };
            let (up, gate, down) = (bytes(up), bytes(gate), bytes(down));
            let moe = Qwen35MoeWeights {
                gate_inp: Weight::from_quantized(QuantizedTensor::F32 {
                    data: router,
                    n_in: WIDTH,
                    n_out: logits.len(),
                }),
                up_exps: &up,
                gate_exps: &gate,
                down_exps: &down,
                up_type: GGMLType::F32,
                gate_type: GGMLType::F32,
                down_type: GGMLType::F32,
                round_bf16_expert_input: false,
                n_expert: logits.len(),
                n_ff_exp: 1,
                n_embd: WIDTH,
                stride_up: WIDTH * 4,
                stride_gate: WIDTH * 4,
                stride_down: WIDTH * 4,
                gate_inp_shexp: Some(vec![0.0; WIDTH]),
                up_shexp: None,
                gate_shexp: None,
                down_shexp: None,
            };
            let config = Qwen35Moe {
                n_expert: logits.len(),
                n_expert_used: WIDTH,
                n_ff_exp: 1,
                n_ff_shexp: 0,
                weights_scale: 1.0,
                reference_arithmetic: true,
            };
            let mut output = [0.0; WIDTH];
            forward_qwen35moe_token(
                &moe,
                &config,
                1.0,
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &mut output,
                &mut PreparedRows::new(1, WIDTH),
                &ComputePool::new(1),
                0,
                0,
            )
            .unwrap();
            for (actual, expected) in output.into_iter().zip(expected) {
                assert!((actual - expected).abs() <= 2e-8, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn cpu_batch_matches_the_token_loop() {
        const WIDTH: usize = 8;
        const FF: usize = 2;
        const EXPERTS: usize = 4;
        const USED: usize = 2;
        const TOKENS: usize = 3;

        let mut router = vec![0.0f32; EXPERTS * WIDTH];
        let mut up = vec![0.0f32; EXPERTS * FF * WIDTH];
        let mut gate = vec![0.0f32; EXPERTS * FF * WIDTH];
        let mut down = vec![0.0f32; EXPERTS * WIDTH * FF];
        for expert in 0..EXPERTS {
            router[expert * WIDTH] = expert as f32 * 0.25;
            for out in 0..FF {
                for input in 0..WIDTH {
                    let index = (expert * FF + out) * WIDTH + input;
                    up[index] = ((index * 7 + 3) % 11) as f32 * 0.03 - 0.1;
                    gate[index] = ((index * 5 + 1) % 13) as f32 * 0.02 - 0.08;
                }
            }
            for out in 0..WIDTH {
                for input in 0..FF {
                    let index = (expert * WIDTH + out) * FF + input;
                    down[index] = ((index * 3 + 2) % 9) as f32 * 0.04 - 0.12;
                }
            }
        }
        let bytes = |values: Vec<f32>| {
            values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let (up, gate, down) = (bytes(up), bytes(gate), bytes(down));
        let moe = Qwen35MoeWeights {
            gate_inp: Weight::from_quantized(QuantizedTensor::F32 {
                data: router,
                n_in: WIDTH,
                n_out: EXPERTS,
            }),
            up_exps: &up,
            gate_exps: &gate,
            down_exps: &down,
            up_type: GGMLType::F32,
            gate_type: GGMLType::F32,
            down_type: GGMLType::F32,
            round_bf16_expert_input: false,
            n_expert: EXPERTS,
            n_ff_exp: FF,
            n_embd: WIDTH,
            stride_up: FF * WIDTH * 4,
            stride_gate: FF * WIDTH * 4,
            stride_down: WIDTH * FF * 4,
            gate_inp_shexp: Some(vec![0.0; WIDTH]),
            up_shexp: None,
            gate_shexp: None,
            down_shexp: None,
        };
        let config = Qwen35Moe {
            n_expert: EXPERTS,
            n_expert_used: USED,
            n_ff_exp: FF,
            n_ff_shexp: 0,
            weights_scale: 1.0,
            reference_arithmetic: true,
        };
        let input: Vec<f32> = (0..TOKENS * WIDTH)
            .map(|index| (index as f32 * 0.17).sin())
            .collect();
        let pool = ComputePool::new(1);
        let mut expected = vec![0.0f32; input.len()];
        for token in 0..TOKENS {
            let offset = token * WIDTH;
            forward_qwen35moe_token(
                &moe,
                &config,
                1.0,
                &input[offset..offset + WIDTH],
                &mut expected[offset..offset + WIDTH],
                &mut PreparedRows::new(1, WIDTH),
                &pool,
                0,
                token,
            )
            .unwrap();
        }

        let mut actual = vec![0.0f32; input.len()];
        let mut prepared = PreparedRows::new(TOKENS, WIDTH);
        let mut scratch = super::super::scratch::Qwen35MoeScratch::new(&config, TOKENS);
        forward_qwen35moe_batch(
            &moe,
            &config,
            1.0,
            &input,
            TOKENS,
            &mut actual,
            &mut prepared,
            &mut scratch,
            &pool,
            0,
            0,
        )
        .unwrap();
        assert_eq!(actual, expected);
    }
}
