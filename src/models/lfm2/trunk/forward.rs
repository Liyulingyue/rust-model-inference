//! # LFM2 Inference Loop
//!
//! Text autoregressive inference for LFM2 hybrid (attention + shortconv)
//! models. The attention path mirrors qwen3 (Q/K norm → RoPE → standard
//! attention with KV cache). The recurrent path uses a per-layer
//! `shortconv_state` tensor of shape `[d_conv, n_embd]` and the operator
//!
//! ```text
//!   in_proj(x) -> (b, c, x_chunked)
//!   bx = b * x              // gating
//!   bx = concat(state, bx)  // prepend conv state
//!   state_new = bx[-d_conv..]
//!   y = c * conv1d(bx, kernel)
//!   out = out_proj(y) + x   // residual
//! ```
//!
//! For decode (one new token per step), `n_tokens == 1` and `bx` is the
//! single new element; the conv state shifts left and a new column is
//! appended. For prefill (n_tokens > 1) we process them all at once and
//! write the trailing `d_conv - 1` columns back to the state.
//!
//! ## Scratch buffer sizing invariant
//!
//! All three local `max_n_in` expressions in `forward_layer`,
//! `forward_attention_chunked`, and `forward_shortconv` **must** equal
//! `(n_embd * 3).max(n_embd_q).max(n_ff)` and stay synchronized with
//! `ExecutionScratchpad::new`. The `n_embd * 3` term covers the shortconv
//! `in_proj` output (the b∥c∥x concatenation); using only `n_ff` here is a
//! latent heap overflow when `n_embd * 3 > n_ff` (e.g. LFM2.5-230M where
//! `n_embd=1024, n_ff=2560, 3*n_embd=3072`). See `ExecutionScratchpad` for
//! the full table of consumers and widths.

use crate::core::scratchpad::{ExecutionScratchpad, KvCache, KvFormat};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::ops::{
    dot_f16_f32, dot_f32, embedding_lookup, quantize_q8_0_into, quantize_row_q8_k_into, rms_norm,
    rms_norm_inplace, rope_neox_inplace, sample_top_k, silu_mul_inplace, softmax_inplace,
    vec_add_into, vec_mad_f16_f32, vec_mul_inplace, vec_scale_f32,
};
use crate::prompt::{build_lfm2_chat_prompt_with_thinking, Lfm2Message};

use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::config::Lfm2Config;
use super::trace;
use super::weights::{get_f32_tensor, load_layers, weight_needs_q8k, Lfm2LayerWeights};

/// One item of the prefill stream: a text token or a precomputed embedding
/// row (image tokens from the vision encoder occupy positions directly).
#[derive(Debug, Clone)]
pub enum Lfm2StreamItem {
    Token(u32),
    Embedding(Vec<f32>),
}

pub fn run_inference(
    source: &dyn TensorSource,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    profile: bool,
    kv_format: KvFormat,
    max_context: usize,
    repetition_penalty: f32,
    thinking: bool,
    jinja: &crate::prompt::jinja::Options,
) -> Result<(), String> {
    run_inference_turns(
        source,
        &[Lfm2Message {
            role: "user",
            content: prompt,
        }],
        max_tokens,
        temperature,
        n_threads_arg,
        profile,
        kv_format,
        max_context,
        repetition_penalty,
        thinking,
        jinja,
    )
    .map(drop)
}

/// Multi-turn entry: renders the whole conversation (system / user /
/// assistant turns) through the same precedence as the one-shot path —
/// `--jinja` template first, hand-written builder as the fallback — and
/// returns the generated text so the interactive REPL can append it to its
/// history. One-shot callers use [`run_inference`], which drops the reply.
pub fn run_inference_turns(
    source: &dyn TensorSource,
    messages: &[Lfm2Message],
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    profile: bool,
    kv_format: KvFormat,
    max_context: usize,
    repetition_penalty: f32,
    thinking: bool,
    jinja: &crate::prompt::jinja::Options,
) -> Result<String, String> {
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
    // `--jinja` renders the model's own template. For LFM2.5 that is not
    // cosmetic: the hand-written builder omits `<|im_end|>` entirely, so the
    // two paths genuinely differ. See docs/usage/chat-template.md.
    let chat: Vec<crate::prompt::jinja::ChatMessage> = messages
        .iter()
        .map(|m| crate::prompt::jinja::ChatMessage::text(m.role, m.content))
        .collect();
    let input_tokens = match crate::prompt::jinja::conversation_tokens(
        &tokenizer,
        jinja,
        &|k| source.metadata(k).cloned(),
        &chat,
        true,
        Some(thinking),
    )? {
        Some(ids) => ids,
        None => build_lfm2_chat_prompt_with_thinking(&tokenizer, messages, thinking)?,
    };
    let stream: Vec<Lfm2StreamItem> = input_tokens
        .iter()
        .map(|&t| Lfm2StreamItem::Token(t))
        .collect();
    let generated = run_inference_stream(
        source,
        stream,
        max_tokens,
        temperature,
        n_threads_arg,
        profile,
        kv_format,
        max_context,
        repetition_penalty,
    )?;
    Ok(tokenizer.decode(&generated, false))
}

/// One sampling step of the lfm2 decode loop, on the logits of the last row.
///
/// The repetition penalty comes first -- it divides the logit of every token
/// that has already been generated -- and then the step either takes the
/// argmax (`temperature <= 0`) or draws from the temperature-scaled top-40
/// distribution with an RNG seeded from the token history.
///
/// The arithmetic is the one the decode loop has always used; this is a
/// move, not a change. It is a separate function so that the penalty and
/// the draw can be tested on fixed logits.
fn sample_lfm2_step(
    logits: &mut [f32],
    temperature: f32,
    repetition_penalty: f32,
    counts: &std::collections::HashMap<u32, u32>,
    rng: u64,
) -> u32 {
    crate::ops::sampling::apply_repetition_penalty(logits, counts, repetition_penalty);
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    for l in logits.iter_mut() {
        *l /= temperature;
    }
    let top = sample_top_k(logits, 40);
    let r = ((rng >> 33) as f32) / (1u32 << 31) as f32;
    let mut cum = 0.0f32;
    let mut chosen = top[0].0;
    for &(idx, prob) in &top {
        cum += prob;
        if cum >= r {
            chosen = idx;
            break;
        }
    }
    chosen as u32
}

/// Multimodal entry: `stream` mixes text tokens and image embedding rows
/// (from the vision projector). Prefill consumes the stream position by
/// position; decoding appends sampled tokens.
pub fn run_inference_stream(
    source: &dyn TensorSource,
    stream: Vec<Lfm2StreamItem>,
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    _profile: bool,
    kv_format: KvFormat,
    max_context: usize,
    repetition_penalty: f32,
) -> Result<Vec<u32>, String> {
    let t0 = Instant::now();
    let cfg = Lfm2Config::from_source(source)?;
    let n_embd = cfg.n_embd;
    let n_layer = cfg.n_layer;
    let n_head = cfg.n_head;
    let n_ff = cfg.n_ff;

    let arch = "lfm2";

    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;

    // Cap KV cache at the smaller of (model's claimed `context_length`,
    // the CLI-provided `--max-context`). The previous hard cap of 512
    // silently truncated the KV cache and caused out-of-bounds panics
    // on long generations. The CLI default (8K) and any user override
    // are applied here.
    let max_ctx = cfg.n_ctx.min(max_context);
    let eps = cfg.norm_eps;
    let freq_base = cfg.rope_freq_base;

    let output_norm = get_f32_tensor(source, "token_embd_norm.weight", n_embd);
    let embd_info = source
        .tensor_info("token_embd.weight")
        .expect("no token_embd.weight");
    crate::ops::embedding::expect_supported_embedding("token_embd.weight", embd_info.ggml_type);
    let embd_weight = source.tensor_slice("token_embd.weight").expect("no embd");
    let output_weight = source.tensor_slice("output.weight").unwrap_or(embd_weight);
    let embd_type = embd_info.ggml_type;
    let output_type = source
        .tensor_info("output.weight")
        .unwrap_or(embd_info)
        .ggml_type;

    let layers = load_layers(source, &cfg)?;

    let load_ms = t0.elapsed().as_millis();
    println!(
        "Model: {} | n_embd={} n_layer={} n_head={} n_ff={} d_conv={} | loaded in {}ms",
        arch, n_embd, n_layer, n_head, n_ff, cfg.d_conv, load_ms
    );

    let n_prompt = stream.len();

    // Determine max n_embd_q across attention layers for scratchpad sizing.
    let n_embd_q = n_head * cfg.n_embd_head_k;
    let n_embd_gqa = cfg
        .n_head_kv_per_layer
        .iter()
        .map(|&h| h * cfg.n_embd_head_k)
        .max()
        .unwrap_or(0)
        .max(n_embd_q);

    let vocab = tokenizer.vocab_size();
    let available_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_threads = if n_threads_arg > 0 {
        n_threads_arg
    } else {
        available_threads
    };

    let mut scratch = ExecutionScratchpad::new(
        n_embd, n_embd_q, n_embd_gqa, n_ff, vocab, n_threads, max_ctx,
    );
    let pool = Arc::new(ComputePool::new(n_threads));
    eprintln!("compute pool: {} threads", pool.n_threads());
    println!("Prompt: {} items", n_prompt);

    // Build the output weight once. The K-quant kernels (Q4_K/Q5_K/Q6_K)
    // expect a pre-quantized Q8_K activation passed via `forward_prepared`;
    // Q8_0 / F16 / BF16 / Q4_0 / Q4_1 ignore it.
    let output_pw = crate::ops::kernel::Weight::from_quantized(
        crate::ops::kernel::QuantizedTensor::from_bytes(output_weight, output_type, n_embd, vocab),
    );
    let output_needs_q8k = matches!(
        output_type,
        crate::core::tensor::GGMLType::Q4K
            | crate::core::tensor::GGMLType::Q5K
            | crate::core::tensor::GGMLType::Q6K
    );

    let mut shortconv_states: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
    // Accumulated b*x from prompt tokens (for batch-prefill simulation).
    // Each element is the b*x output for one token at one layer.
    // We keep the last d_conv tokens' b*x for the decode state.
    let mut accumulated_bx: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_layer);
    for (l, lw) in layers.iter().enumerate() {
        if lw.is_attn {
            shortconv_states.push(Vec::new());
            accumulated_bx.push(Vec::new());
        } else {
            // [d_conv, n_embd], padded in time dimension (row major: time is fast).
            // The llama.cpp convention is [n_embd, d_conv] (channels x time). We use
            // the same: state[l][c * d_conv + t].
            shortconv_states.push(vec![0.0f32; n_embd * cfg.d_conv]);
            accumulated_bx.push(Vec::new());
            let _ = l;
        }
    }

    // KV cache: only used by attention layers. To keep allocations simple,
    // we allocate a single cache keyed by layer; non-attention layers just
    // never touch their slot.
    let kv_cache = match kv_format {
        KvFormat::F16 => KvCache::new_f16(n_layer, max_ctx, n_embd_gqa),
        KvFormat::F32 => KvCache::new_f32(n_layer, max_ctx, n_embd_gqa),
    };

    let eos_id = tokenizer.eos_id();
    let mut generated_tokens: Vec<u32> = Vec::new();
    let mut all_tokens: Vec<u32> = Vec::new();
    // The repetition penalty counts the tokens generated so far (the prompt
    // is not counted -- the same convention as the other decoders in the
    // repository: `ops::sampling::apply_repetition_penalty`).
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for item in &stream {
        if let Lfm2StreamItem::Token(t) = item {
            all_tokens.push(*t);
        }
    }
    let mut decoder = tokenizer.streaming_decoder(false);

    let total_steps = n_prompt + max_tokens;
    let t_infer = Instant::now();
    let mut prefill_evals = 0usize;
    let mut prefill_time = Duration::ZERO;
    let mut decode_evals = 0usize;
    let mut decode_time = Duration::ZERO;

    print!("Output: ");
    io::stdout().flush().unwrap();

    for step in 0..total_steps {
        let eval_started = Instant::now();
        let token_id = if step < n_prompt {
            match &stream[step] {
                Lfm2StreamItem::Token(id) => *id,
                Lfm2StreamItem::Embedding(_) => 0, // embedding path below
            }
        } else {
            *generated_tokens.last().unwrap_or(&0)
        };
        let pos = step;

        match stream.get(step) {
            Some(Lfm2StreamItem::Embedding(row)) => {
                debug_assert_eq!(row.len(), n_embd);
                scratch.x.copy_from_slice(row);
            }
            _ => {
                embedding_lookup(embd_weight, token_id, n_embd, embd_type, &mut scratch.x);
            }
        }

        let is_prefill = step < n_prompt;
        for layer in 0..n_layer {
            let lw = &layers[layer];
            // During prefill, before processing token k, set state to the last
            // d_conv accumulated b*x values (with zero padding for early tokens).
            // This makes each prefill token's step-by-step computation match the
            // batched prefill semantics in llama.cpp (where the SSM conv kernel
            // spans d_conv-1 previous tokens' b*x with all-zero state).
            if !lw.is_attn && is_prefill {
                let d_conv = cfg.d_conv;
                let n_embd = cfg.n_embd;
                let state = &mut shortconv_states[layer];
                state.resize(d_conv * n_embd, 0.0);
                let hist = &accumulated_bx[layer];
                // hist contains the most recent min(step, d_conv) b*x values
                // from earlier tokens, with hist[0] = b*x_{max(0, step-d_conv)}.
                // state[k_p] = hist[k_p] (when available), else 0.
                // The conv window for token t is [bx_{t-d}, ..., bx_{t-1}, bx_t]
                // with zero left-padding for t < d (ggml_ssm_conv taps K[0] on
                // the oldest entry). hist holds the last <= d b*x values in
                // oldest-first order; right-align it so missing early entries
                // pad the FRONT of the window.
                for k_p in 0..d_conv {
                    let idx = k_p as isize - (d_conv - hist.len()) as isize;
                    if idx >= 0 {
                        let src = &hist[idx as usize];
                        for ci in 0..n_embd {
                            state[k_p * n_embd + ci] = src[ci];
                        }
                    }
                }
            }
            forward_layer(
                &pool,
                lw,
                layer,
                n_layer,
                &cfg,
                &mut scratch,
                &kv_cache,
                max_ctx,
                pos,
                eps,
                freq_base,
                &mut shortconv_states[layer],
                &mut accumulated_bx[layer],
                is_prefill,
            );
        }

        // Output norm + LM head.
        let x_ptr = scratch.x.as_mut_ptr();
        let normed_ptr = scratch.normed.as_mut_ptr();
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        let normed = unsafe { std::slice::from_raw_parts_mut(normed_ptr, n_embd) };
        rms_norm(x, &output_norm, normed, eps);

        let q8_buf = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.q8_buf.as_mut_ptr() as *mut u8,
                scratch.q8_buf.len(),
            )
        };
        let scale_buf =
            unsafe { std::slice::from_raw_parts_mut(scratch.scale_buf.as_mut_ptr(), n_embd / 32) };
        let q8k_buf = unsafe {
            std::slice::from_raw_parts_mut(scratch.q8k_buf.as_mut_ptr(), scratch.q8k_buf.len())
        };
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        let q8 = &q8_buf[..n_embd];
        let sc = &scale_buf[..n_embd / 32];
        // Only re-quantize to Q8_K when the LM-head kernel actually consumes it
        // (K-quant weights); Q8_0 / F16 / BF16 / Q4_0 / Q4_1 ignore the buffer.
        let q8k_slice: &[crate::ops::quant::BlockQ8K] = if output_needs_q8k {
            quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
            &q8k_buf[..n_embd / 256]
        } else {
            &[]
        };

        let logits_ptr = scratch.logits.as_mut_ptr();
        {
            let input = unsafe { std::slice::from_raw_parts(normed.as_ptr(), n_embd) };
            let q8 = unsafe { std::slice::from_raw_parts(q8.as_ptr(), n_embd) };
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr(), n_embd / 32) };
            let q8k = unsafe { std::slice::from_raw_parts(q8k_slice.as_ptr(), q8k_slice.len()) };
            let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
            let q8k_opt: Option<&[crate::ops::quant::BlockQ8K]> = if q8k_slice.is_empty() {
                None
            } else {
                Some(q8k)
            };
            output_pw.matmul_prepared(input, q8, sc, q8k_opt, logits, &pool);
        }

        let eval_elapsed = eval_started.elapsed();
        if step < n_prompt {
            prefill_evals += 1;
            prefill_time += eval_elapsed;
        } else {
            decode_evals += 1;
            decode_time += eval_elapsed;
        }

        if step < n_prompt - 1 {
            continue;
        }

        let logits = &mut scratch.logits;
        let mut rng = 0u64;
        for &t in &all_tokens {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(t as u64);
        }
        let chosen_id = sample_lfm2_step(logits, temperature, repetition_penalty, &counts, rng);
        if eos_id == Some(chosen_id) {
            break;
        }
        if generated_tokens.len() >= max_tokens {
            break;
        }

        generated_tokens.push(chosen_id);
        all_tokens.push(chosen_id);
        *counts.entry(chosen_id).or_insert(0) += 1;

        let text = decoder.push(chosen_id);
        print!("{}", text);
        io::stdout().flush().unwrap();
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        print!("{}", tail);
        io::stdout().flush().unwrap();
    }

    let infer_ms = t_infer.elapsed().as_millis();
    let tok_s = if infer_ms > 0 {
        generated_tokens.len() as f64 / infer_ms as f64 * 1000.0
    } else {
        0.0
    };
    let per_second = |count: usize, secs: Duration| -> f64 {
        let s = secs.as_secs_f64();
        if s > 0.0 {
            count as f64 / s
        } else {
            0.0
        }
    };
    eprintln!(
        "\nPrompt: {:.1} t/s | Generation: {:.1} t/s | end-to-end: {:.1} tok/s",
        per_second(prefill_evals, prefill_time),
        per_second(decode_evals, decode_time),
        tok_s
    );
    println!();
    println!(
        "[{} output tokens in {}ms]",
        generated_tokens.len(),
        infer_ms
    );
    // Record the token streams so this incremental path can be compared
    // against the re-prefill path (and against the oracle, which uses the same
    // record names). No-op unless the parity-trace feature is on. `all_tokens`
    // has grown past the prompt by now, so slice back to `n_prompt` to match
    // the oracle's prompt-only record.
    trace::tokens("prompt_ids", &all_tokens[..n_prompt]);
    trace::tokens("generated_ids", &generated_tokens);
    // The generated ids flow back to the caller so the interactive REPL can
    // append the assistant turn to its history; one-shot callers drop them.
    Ok(generated_tokens)
}

fn forward_layer(
    pool: &Arc<ComputePool>,
    lw: &Lfm2LayerWeights<'_>,
    layer: usize,
    n_layer: usize,
    cfg: &Lfm2Config,
    mut scratch: &mut ExecutionScratchpad,
    kv_cache: &KvCache,
    max_ctx: usize,
    pos: usize,
    eps: f32,
    freq_base: f32,
    shortconv_state: &mut Vec<f32>,
    accumulated_bx: &mut Vec<Vec<f32>>,
    is_prefill: bool,
) {
    let n_embd = cfg.n_embd;
    let n_embd_q = cfg.n_head * cfg.n_embd_head_k;

    let x_ptr = scratch.x.as_mut_ptr();
    let normed_ptr = scratch.normed.as_mut_ptr();
    let _q_ptr = scratch.q.as_mut_ptr();
    let _k_ptr = scratch.k_new.as_mut_ptr();
    let _v_ptr = scratch.v_new.as_mut_ptr();
    let _attn_out_ptr = scratch.attn_out.as_mut_ptr();
    let attn_proj_ptr = scratch.attn_proj.as_mut_ptr();
    let gate_buf_ptr = scratch.gate_buf.as_mut_ptr();
    let up_buf_ptr = scratch.up_buf.as_mut_ptr();
    let down_buf_ptr = scratch.down_buf.as_mut_ptr();
    let q8_buf_ptr = scratch.q8_buf.as_mut_ptr() as *mut u8;
    let scale_buf_ptr = scratch.scale_buf.as_mut_ptr();
    let q8k_buf_ptr = scratch.q8k_buf.as_mut_ptr();
    let max_n_in = (cfg.n_embd * 3).max(n_embd_q).max(cfg.n_ff);
    let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
    let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
    let q8k_buf = unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in / 256) };

    unsafe {
        // ---- Pre-attention / pre-conv norm ----
        let x = std::slice::from_raw_parts_mut(x_ptr, n_embd);
        let normed = std::slice::from_raw_parts_mut(normed_ptr, n_embd);
        rms_norm(x, &lw.attn_norm, normed, eps);
        trace::layer_1d("attn_norm", layer, pos, normed);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        // Skip Q8_K re-quant when no weight in this layer actually consumes
        // it (see Lfm2LayerWeights::needs_q8k). Cuts a 256-element scan per
        // layer when the model is uniformly Q8_0 (e.g. LFM2.5-VL-3B-Q8_0).
        if lw.needs_q8k() {
            quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
        }
    }

    let _q8 = &q8_buf[..n_embd];
    let _sc = &scale_buf[..n_embd / 32];
    let _q8k = &q8k_buf[..n_embd / 256];

    if lw.is_attn {
        forward_attention_chunked(
            &pool,
            lw,
            cfg,
            &mut scratch,
            &kv_cache,
            max_ctx,
            pos,
            pos + 1,
            1,
            freq_base,
            eps,
            layer,
            n_layer,
        );
        let attn_proj = unsafe { std::slice::from_raw_parts(attn_proj_ptr, n_embd) };
        trace::layer_1d("attn_proj", layer, pos, attn_proj);
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        vec_add_into(attn_proj, x);
        let x = unsafe { std::slice::from_raw_parts(x_ptr, n_embd) };
        trace::layer_1d("post_attn_residual", layer, pos, x);
    } else {
        let (cur, _bx) = forward_shortconv(
            &pool,
            lw,
            layer,
            cfg,
            &mut scratch,
            pos,
            shortconv_state,
            accumulated_bx,
            is_prefill,
        );
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        vec_add_into(&cur, x);
        let x = unsafe { std::slice::from_raw_parts(x_ptr, n_embd) };
        trace::layer_1d("post_attn_residual", layer, pos, x);
    };

    // ---- FFN (always present) ----
    unsafe {
        let x = std::slice::from_raw_parts_mut(x_ptr, n_embd);
        let normed = std::slice::from_raw_parts_mut(normed_ptr, n_embd);
        rms_norm(x, &lw.ffn_norm, normed, eps);
        trace::layer_1d("ffn_norm", layer, pos, normed);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        if lw.needs_q8k() {
            quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
        }
    }

    let q8 = &q8_buf[..n_embd];
    let sc = &scale_buf[..n_embd / 32];
    let q8k = &q8k_buf[..n_embd / 256];
    let n_ff = cfg.n_ff;

    // Finish gate/up projections before applying SiLU.
    {
        let input_ptr = normed_ptr;
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(input_ptr, n_embd) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_embd) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_embd / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_embd / 256) };
        let gate_buf = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr, n_ff) };
        let up_buf = unsafe { std::slice::from_raw_parts_mut(up_buf_ptr, n_ff) };
        lw.w_gate
            .matmul_prepared(input, q8, sc, Some(q8k), up_buf, pool);
        lw.w_up
            .matmul_prepared(input, q8, sc, Some(q8k), gate_buf, pool);
        // ggml names the *weight* projections, so `ffn_gate` is `w_gate`'s
        // output — which this function parks in `up_buf`, and vice versa.
        // `silu_mul_inplace(gate, up)` writes `up *= silu(gate)`, i.e. the
        // product lands in its *second* (mutable) argument, which is `gate_buf`
        // here.
        trace::layer_1d("ffn_gate", layer, pos, up_buf);
        trace::layer_1d("ffn_up", layer, pos, gate_buf);
        silu_mul_inplace(&up_buf[..n_ff], &mut gate_buf[..n_ff]);
        trace::layer_1d("ffn_swiglu", layer, pos, gate_buf);
    }

    let gate_buf = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr, n_ff) };
    quantize_q8_0_into(
        gate_buf,
        n_ff,
        &mut q8_buf[..n_ff],
        &mut scale_buf[..n_ff / 32],
    );
    if weight_needs_q8k(lw.w_down.ggml_type) {
        quantize_row_q8_k_into(gate_buf, &mut q8k_buf[..n_ff / 256]);
    }
    let q8 = &q8_buf[..n_ff];
    let sc = &scale_buf[..n_ff / 32];
    let q8k = &q8k_buf[..n_ff / 256];
    {
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(gate_buf_ptr, n_ff) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_ff) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_ff / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_ff / 256) };
        let down_buf = unsafe { std::slice::from_raw_parts_mut(down_buf_ptr, n_embd) };
        lw.w_down
            .matmul_prepared(input, q8, sc, Some(q8k), down_buf, pool);
    }

    let down_buf = unsafe { std::slice::from_raw_parts(down_buf_ptr, n_embd) };
    trace::layer_1d("ffn_down", layer, pos, down_buf);
    let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
    vec_add_into(down_buf, x);
    let x = unsafe { std::slice::from_raw_parts(x_ptr, n_embd) };
    trace::layer_1d("l_out", layer, pos, x);
}

/// Batched LFM2 attention sub-layer for `rows` consecutive tokens
/// starting at `base_position`. `n_cached_total` is the new seq_len
/// after the chunk has been written to the KV cache. For
/// `rows == 1` this collapses to the legacy per-query walk (no
/// extra allocation). For `rows > 1` the Q/K/V projections go
/// through a single [`PreparedRows::matmul_group`] dispatch so
/// the quantise + dispatch overhead is amortised across `rows`.
/// Shortconv layers stay per-row by construction.
#[allow(clippy::too_many_arguments)]
fn forward_attention_chunked(
    pool: &Arc<ComputePool>,
    lw: &Lfm2LayerWeights<'_>,
    cfg: &Lfm2Config,
    scratch: &mut ExecutionScratchpad,
    kv_cache: &KvCache,
    max_ctx: usize,
    base_position: usize,
    _n_cached_total: usize,
    rows: usize,
    freq_base: f32,
    eps: f32,
    layer: usize,
    n_layer: usize,
) {
    let n_embd = cfg.n_embd;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv_per_layer[layer];
    let n_embd_head_k = cfg.n_embd_head_k;
    let n_embd_head_v = cfg.n_embd_head_v;
    let n_embd_q = n_head * n_embd_head_k;
    let n_embd_gqa = n_head_kv * n_embd_head_v;
    let _group_size = n_head / n_head_kv;
    // When `rows == 1` `base_position == pos` so the legacy
    // per-token math falls out unchanged. When `rows > 1` we
    // exercise the `PreparedRows` batched matmul path.
    let pos = base_position;

    // `ExecutionScratchpad` is sized for per-row state. When
    // `rows > 1` we allocate row-major `[rows × n]` scratch here
    // so the batched Q/K/V / wo matmul can write into disjoint
    // rows. The free is amortised across `rows` so the per-token
    // cost is small.
    let use_batched = rows > 1;
    let _ = use_batched;

    let q_ptr = scratch.q.as_mut_ptr();
    let k_ptr = scratch.k_new.as_mut_ptr();
    let v_ptr = scratch.v_new.as_mut_ptr();
    let attn_out_ptr = scratch.attn_out.as_mut_ptr();
    let attn_proj_ptr = scratch.attn_proj.as_mut_ptr();
    let normed_ptr = scratch.normed.as_mut_ptr();
    let max_n_in = (cfg.n_embd * 3).max(n_embd_q).max(cfg.n_ff);
    let q8_buf_ptr = scratch.q8_buf.as_mut_ptr() as *mut u8;
    let scale_buf_ptr = scratch.scale_buf.as_mut_ptr();
    let q8k_buf_ptr = scratch.q8k_buf.as_mut_ptr();

    let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
    let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
    let q8k_buf = unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in / 256) };

    // QKV matmul.
    let q8 = &q8_buf[..n_embd];
    let sc = &scale_buf[..n_embd / 32];
    let q8k = &q8k_buf[..n_embd / 256];

    // Q8 matmul (Q/K/V) — parallel scalar path.
    {
        let input_ptr = normed_ptr;
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(input_ptr, n_embd) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_embd) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_embd / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_embd / 256) };
        let q = unsafe { std::slice::from_raw_parts_mut(q_ptr, n_embd_q) };
        let k_new = unsafe { std::slice::from_raw_parts_mut(k_ptr, n_embd_gqa) };
        let v_new = unsafe { std::slice::from_raw_parts_mut(v_ptr, n_embd_gqa) };
        lw.wq
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), q, pool);
        lw.wk
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), k_new, pool);
        lw.wv
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), v_new, pool);
        trace::layer_2d("q_proj", layer, pos, n_embd_head_k, n_head, q);
        trace::layer_2d("k_proj", layer, pos, n_embd_head_k, n_head_kv, k_new);
        trace::layer_2d("v_proj", layer, pos, n_embd_head_k, n_head_kv, v_new);
    }

    // Q/K norm + RoPE.
    unsafe {
        let q = std::slice::from_raw_parts_mut(q_ptr, n_embd_q);
        let k_new = std::slice::from_raw_parts_mut(k_ptr, n_embd_gqa);
        let qn = lw.q_norm.as_deref().unwrap();
        let kn = lw.k_norm.as_deref().unwrap();
        for h in 0..n_head {
            rms_norm_inplace(&mut q[h * n_embd_head_k..(h + 1) * n_embd_head_k], qn, eps);
        }
        for h in 0..n_head_kv {
            rms_norm_inplace(
                &mut k_new[h * n_embd_head_k..(h + 1) * n_embd_head_k],
                kn,
                eps,
            );
        }
        trace::layer_2d("q_norm", layer, pos, n_embd_head_k, n_head, q);
        trace::layer_2d("k_norm", layer, pos, n_embd_head_k, n_head_kv, k_new);
        for h in 0..n_head {
            rope_neox_inplace(
                &mut q[h * n_embd_head_k..(h + 1) * n_embd_head_k],
                pos,
                n_embd_head_k,
                freq_base,
            );
        }
        for h in 0..n_head_kv {
            rope_neox_inplace(
                &mut k_new[h * n_embd_head_k..(h + 1) * n_embd_head_k],
                pos,
                n_embd_head_k,
                freq_base,
            );
        }
        trace::layer_2d("q_rope", layer, pos, n_embd_head_k, n_head, q);
        trace::layer_2d("k_rope", layer, pos, n_embd_head_k, n_head_kv, k_new);
    }

    // KV cache write.
    let kb = layer * max_ctx * n_embd_gqa;
    let (k_cache_f16_ptr, v_cache_f16_ptr) = match kv_cache {
        KvCache::F16(c) => (c.k.as_ptr() as *mut u16, c.v.as_ptr() as *mut u16),
        _ => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let (k_cache_f32_ptr, v_cache_f32_ptr) = match kv_cache {
        KvCache::F32(c) => (c.k.as_ptr() as *mut f32, c.v.as_ptr() as *mut f32),
        _ => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    unsafe {
        let k_new = std::slice::from_raw_parts(k_ptr, n_embd_gqa);
        let v_new = std::slice::from_raw_parts(v_ptr, n_embd_gqa);
        let off = kb + pos * n_embd_gqa;
        if !k_cache_f16_ptr.is_null() {
            for i in 0..n_embd_gqa {
                *k_cache_f16_ptr.add(off + i) = crate::ops::f32_to_f16(k_new[i]);
                *v_cache_f16_ptr.add(off + i) = crate::ops::f32_to_f16(v_new[i]);
            }
        } else {
            let k_dst = std::slice::from_raw_parts_mut(k_cache_f32_ptr.add(off), n_embd_gqa);
            let v_dst = std::slice::from_raw_parts_mut(v_cache_f32_ptr.add(off), n_embd_gqa);
            k_dst.copy_from_slice(k_new);
            v_dst.copy_from_slice(v_new);
        }
    }

    // Attention compute (single-token decode path).
    let group_size = n_head / n_head_kv;
    let kq_scale = 1.0f32 / (n_embd_head_k as f32).sqrt();
    // Staging for the two `[n_head, n_cached]` trace records. Only allocated
    // when the checkpoint is actually wanted, and each head writes its own
    // row, so the parallel loop below stays race-free. The Vec is kept alive
    // here and shared with the closure as a raw pointer, matching how the rest
    // of this function hands scratch across the thread pool.
    let n_cached = pos + 1;
    let mut trace_stage =
        trace::trace_enabled("attn_scores").then(|| vec![0.0f32; n_head * n_cached]);
    let mut probs_stage =
        trace::trace_enabled("attn_probs").then(|| vec![0.0f32; n_head * n_cached]);
    let trace_stage_ptr = trace_stage
        .as_mut()
        .map(|buffer| buffer.as_mut_ptr())
        .unwrap_or(std::ptr::null_mut());
    let probs_stage_ptr = probs_stage
        .as_mut()
        .map(|buffer| buffer.as_mut_ptr())
        .unwrap_or(std::ptr::null_mut());

    match kv_cache {
        KvCache::F16(_) => {
            let k_cache = unsafe {
                std::slice::from_raw_parts(
                    k_cache_f16_ptr as *const u16,
                    n_layer * max_ctx * n_embd_gqa,
                )
            };
            let v_cache = unsafe {
                std::slice::from_raw_parts(
                    v_cache_f16_ptr as *const u16,
                    n_layer * max_ctx * n_embd_gqa,
                )
            };
            pool.compute({
                let q_ptr = q_ptr;
                let attn_out_ptr = attn_out_ptr;
                let kb_local = kb;
                move |ith, nth| {
                    let q = unsafe { std::slice::from_raw_parts(q_ptr, n_embd_q) };
                    let attn_out =
                        unsafe { std::slice::from_raw_parts_mut(attn_out_ptr, n_embd_q) };
                    let h_start = ith * n_head / nth;
                    let h_end = (ith + 1) * n_head / nth;
                    for h in h_start..h_end {
                        let kv_h = h / group_size;
                        let q_off = h * n_embd_head_k;
                        let out_base = h * n_embd_head_v;
                        let mut ms = 0.0f32;
                        let mut s_sum = 0.0f32;
                        for d in 0..n_embd_head_v {
                            attn_out[out_base + d] = 0.0;
                        }
                        for t in 0..pos + 1 {
                            let score = dot_f16_f32(
                                &q[q_off..q_off + n_embd_head_k],
                                &k_cache[kb_local + t * n_embd_gqa + kv_h * n_embd_head_v
                                    ..kb_local
                                        + t * n_embd_gqa
                                        + kv_h * n_embd_head_v
                                        + n_embd_head_k],
                                n_embd_head_k,
                            ) * kq_scale;
                            if score > ms {
                                let rescale = (ms - score).exp();
                                vec_scale_f32(
                                    &mut attn_out[out_base..out_base + n_embd_head_v],
                                    rescale,
                                );
                                s_sum *= rescale;
                                ms = score;
                            }
                            let vs = (score - ms).exp();
                            let v_base = kb_local + t * n_embd_gqa + kv_h * n_embd_head_v;
                            vec_mad_f16_f32(
                                &mut attn_out[out_base..out_base + n_embd_head_v],
                                &v_cache[v_base..v_base + n_embd_head_v],
                                vs,
                            );
                            s_sum += vs;
                        }
                        let inv_sum = 1.0 / s_sum;
                        vec_scale_f32(&mut attn_out[out_base..out_base + n_embd_head_v], inv_sum);
                    }
                }
            });
        }
        KvCache::F32(_) => {
            let k_cache = unsafe {
                std::slice::from_raw_parts(k_cache_f32_ptr, n_layer * max_ctx * n_embd_gqa)
            };
            let v_cache = unsafe {
                std::slice::from_raw_parts(v_cache_f32_ptr, n_layer * max_ctx * n_embd_gqa)
            };
            let n_padded = (n_cached + 255) / 256 * 256;
            let score_stride = scratch.score_stride;
            let scores_ptr = scratch.scores.as_mut_ptr();
            pool.compute({
                let q_ptr = q_ptr;
                let attn_out_ptr = attn_out_ptr;
                let kb_local = kb;
                move |ith, nth| {
                    let q = unsafe { std::slice::from_raw_parts(q_ptr, n_embd_q) };
                    let attn_out =
                        unsafe { std::slice::from_raw_parts_mut(attn_out_ptr, n_embd_q) };
                    let h_start = ith * n_head / nth;
                    let h_end = (ith + 1) * n_head / nth;
                    for h in h_start..h_end {
                        let kv_h = h / group_size;
                        let q_off = h * n_embd_head_k;
                        let out_base = h * n_embd_head_v;
                        let s_off = ith * score_stride;
                        let scores = unsafe {
                            std::slice::from_raw_parts_mut(scores_ptr.add(s_off), score_stride)
                        };
                        for t in 0..n_cached {
                            scores[t] = dot_f32(
                                &q[q_off..q_off + n_embd_head_k],
                                &k_cache[kb_local + t * n_embd_gqa + kv_h * n_embd_head_v
                                    ..kb_local
                                        + t * n_embd_gqa
                                        + kv_h * n_embd_head_v
                                        + n_embd_head_k],
                                n_embd_head_k,
                            ) * kq_scale;
                        }
                        for v in &mut scores[n_cached..n_padded] {
                            *v = f32::NEG_INFINITY;
                        }
                        // The oracle records one `[n_head, n_cached]` matrix, so
                        // each head copies into its own disjoint slice of the
                        // staging buffer. Emitting the per-head slice directly
                        // would declare `n_head * n_cached` values and hand over
                        // `n_cached`, which the trace refuses to write (it
                        // reports the mismatch and drops the record).
                        if !trace_stage_ptr.is_null() {
                            let row = h * n_cached;
                            unsafe {
                                std::slice::from_raw_parts_mut(trace_stage_ptr.add(row), n_cached)
                            }
                            .copy_from_slice(&scores[..n_cached]);
                        }
                        softmax_inplace(&mut scores[..n_padded]);
                        if !probs_stage_ptr.is_null() {
                            let row = h * n_cached;
                            unsafe {
                                std::slice::from_raw_parts_mut(probs_stage_ptr.add(row), n_cached)
                            }
                            .copy_from_slice(&scores[..n_cached]);
                        }
                        // `values` was hard-coded to `[0.0f32; 512]` historically,
                        // which silently truncated attention once the cache
                        // exceeded 512 tokens. Allocating based on `max_ctx`
                        // matches the score buffer and KV cache layout.
                        let mut values = vec![0.0f32; max_ctx];
                        for d in 0..n_embd_head_v {
                            for t in 0..n_cached {
                                values[t] =
                                    v_cache[kb_local + t * n_embd_gqa + kv_h * n_embd_head_v + d];
                            }
                            attn_out[out_base + d] =
                                dot_f32(&values[..n_padded], &scores[..n_padded], n_cached);
                        }
                    }
                }
            });
        }
    }

    // Output projection.
    let attn_out = unsafe { std::slice::from_raw_parts(attn_out_ptr, n_embd_q) };
    if let Some(stage) = trace_stage {
        trace::layer_2d("attn_scores", layer, pos, n_head, n_cached, &stage);
    }
    if let Some(stage) = probs_stage {
        trace::layer_2d("attn_probs", layer, pos, n_head, n_cached, &stage);
    }
    trace::layer_2d("attn_values", layer, pos, n_embd_head_v, n_head, attn_out);
    quantize_q8_0_into(
        attn_out,
        n_embd_q,
        &mut q8_buf[..n_embd_q],
        &mut scale_buf[..n_embd_q / 32],
    );
    let wo_needs_q8k = lw
        .wo
        .as_ref()
        .is_some_and(|w| weight_needs_q8k(w.ggml_type));
    if wo_needs_q8k {
        quantize_row_q8_k_into(attn_out, &mut q8k_buf[..n_embd_q / 256]);
    }
    let q8 = &q8_buf[..n_embd_q];
    let sc = &scale_buf[..n_embd_q / 32];
    let q8k = &q8k_buf[..n_embd_q / 256];

    // Q8 matmul (output projection) — parallel scalar path.
    {
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(attn_out_ptr, n_embd_q) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_embd_q) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_embd_q / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_embd_q / 256) };
        let attn_proj = unsafe { std::slice::from_raw_parts_mut(attn_proj_ptr, n_embd) };
        let q8k_opt: Option<&[crate::ops::quant::BlockQ8K]> =
            if wo_needs_q8k { Some(q8k) } else { None };
        lw.wo
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, q8k_opt, attn_proj, pool);
    }
}

fn forward_shortconv(
    pool: &Arc<ComputePool>,
    lw: &Lfm2LayerWeights<'_>,
    layer: usize,
    cfg: &Lfm2Config,
    scratch: &mut ExecutionScratchpad,
    pos: usize,
    state: &mut Vec<f32>,
    accumulated_bx: &mut Vec<Vec<f32>>,
    is_prefill: bool,
) -> (Vec<f32>, Vec<f32>) {
    let n_embd = cfg.n_embd;
    let d_conv = cfg.d_conv;
    let l_cache = cfg.l_cache;
    let n_embd_in = scratch.normed.len();
    debug_assert_eq!(n_embd_in, n_embd);

    let normed_ptr = scratch.normed.as_mut_ptr();
    let q8_buf_ptr = scratch.q8_buf.as_mut_ptr() as *mut u8;
    let scale_buf_ptr = scratch.scale_buf.as_mut_ptr();
    let q8k_buf_ptr = scratch.q8k_buf.as_mut_ptr();
    let gate_buf_ptr = scratch.gate_buf.as_mut_ptr();

    let max_n_in = (n_embd * 3).max(cfg.n_ff);
    let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
    let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
    let q8k_buf = unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in / 256) };

    let in_proj_needs_q8k = lw
        .shortconv_in
        .as_ref()
        .is_some_and(|w| weight_needs_q8k(w.ggml_type));
    unsafe {
        let normed = std::slice::from_raw_parts(normed_ptr, n_embd);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        if in_proj_needs_q8k {
            quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
        }
    }

    // Step 1: in_proj -> 3 chunks of size n_embd: b, c, x.
    let three_n = 3 * n_embd;
    let q8 = &q8_buf[..n_embd];
    let sc = &scale_buf[..n_embd / 32];
    let q8k = &q8k_buf[..n_embd / 256];

    // Q8 matmul (in_proj) — parallel scalar path.
    {
        let input_ptr = normed_ptr;
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(input_ptr, n_embd) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_embd) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_embd / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_embd / 256) };
        let bcx = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr, three_n) };
        let q8k_opt: Option<&[crate::ops::quant::BlockQ8K]> =
            if in_proj_needs_q8k { Some(q8k) } else { None };
        lw.shortconv_in
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, q8k_opt, bcx, pool);
        trace::layer_1d("conv_in_proj", layer, pos, bcx);
    }

    // Step 2: bx = b * x (per-channel); conv1d over (state || bx); multiply by c; out_proj.
    let bcx = unsafe { std::slice::from_raw_parts(gate_buf_ptr, three_n) };
    let b = &bcx[..n_embd];
    let c = &bcx[n_embd..2 * n_embd];
    let x = &bcx[2 * n_embd..3 * n_embd];

    // bx = b * x. SIMD: copy b → bx (memcpy), then bx *= x (vec_mul_inplace).
    let mut bx: Vec<f32> = b.to_vec();
    vec_mul_inplace(x, bx.as_mut_slice());

    // Accumulate b*x so the main loop can build the next token's state.
    // The main loop sets state = [b*x_{step-d_conv}, ..., b*x_{step-1}] before
    // calling forward_shortconv, matching llama.cpp's batched prefill semantics.
    if is_prefill {
        accumulated_bx.push(bx.clone());
        // Trim history to last d_conv entries so memory stays bounded.
        let keep = cfg.d_conv;
        if accumulated_bx.len() > keep {
            let drop_n = accumulated_bx.len() - keep;
            accumulated_bx.drain(0..drop_n);
        }
    }

    // bx_buf is the SSM conv input. For single-token decode (n_seq_tokens=1):
    // GGML shape [d_conv + n_seq_tokens, n_embd] = [3, 2048].
    // Memory layout: [c=0, t=0..2, c=1, t=0..2, ...] = bx_buf[c * l_buf + t].
    // Rows 0..d_conv-1 are OLD state, row d_conv is b*x (from in_proj).
    let l_buf = d_conv + 1; // 3 for d_conv=2
    let mut bx_buf: Vec<f32> = vec![0.0f32; n_embd * l_buf];
    if state.len() != d_conv * n_embd {
        state.resize(d_conv * n_embd, 0.0);
    }
    // state is stored row-major [s_0_c_0, s_0_c_1, ..., s_(d_conv-1)_c_(n_embd-1)].
    // Reorganize to GGML layout: bx_buf[c * l_buf + k] where k < d_conv is state time.
    // For d_conv=2 this is two row-per-channel copies; the outer-loop transpose is
    // preserved (the inner SIMD-friendly copy lives in copy_from_slice → memcpy).
    for k in 0..d_conv {
        let row = &state[k * n_embd..(k + 1) * n_embd];
        for c in 0..n_embd {
            bx_buf[c * l_buf + k] = row[c];
        }
    }

    // Row d_conv is b*x.
    for ci in 0..n_embd {
        bx_buf[ci * l_buf + d_conv] = bx[ci];
    }

    // Update state: sliding window — shift left one row, append b*x as the
    // newest entry (matches llama.cpp's new_conv = last d_conv columns of
    // (state ‖ bx)). During prefill, the post-state is reconstructed by the
    // caller from the accumulated b*x history.
    if !is_prefill {
        state.copy_within(n_embd..d_conv * n_embd, 0);
        state[(d_conv - 1) * n_embd..d_conv * n_embd].copy_from_slice(&bx);
    }

    // SSM conv: input bx_buf [l_buf, n_embd], kernel [l_cache, n_embd].
    // For single token: l_buf=3, l_cache=3, output has 1 position (3-3+1=1).
    let kernel = lw.shortconv_conv.as_ref().unwrap();
    debug_assert_eq!(kernel.len(), l_cache * n_embd);
    // GGML layout: kernel[k, c] at offset c * l_cache + k.
    // bx_buf[t, c] at offset c * l_buf + t.
    let mut conv_out: Vec<f32> = vec![0.0; n_embd];
    for c_idx in 0..n_embd {
        let k_off = c_idx * l_cache;
        let b_off = c_idx * l_buf;
        let mut acc = 0.0f32;
        for k in 0..l_cache {
            acc += bx_buf[b_off + k] * kernel[k_off + k];
        }
        conv_out[c_idx] = acc;
    }
    trace::layer_1d("conv_conv", layer, pos, &conv_out);

    // y = c * conv_out (per-channel gating, SIMD via vec_mul_inplace).
    vec_mul_inplace(c, conv_out.as_mut_slice());

    // out_proj: weight [n_embd, n_embd] @ conv_out [n_embd] = [n_embd]. Q8 scalar.
    quantize_q8_0_into(
        &conv_out,
        n_embd,
        &mut q8_buf[..n_embd],
        &mut scale_buf[..n_embd / 32],
    );
    let out_proj_needs_q8k = lw
        .shortconv_out
        .as_ref()
        .is_some_and(|w| weight_needs_q8k(w.ggml_type));
    if out_proj_needs_q8k {
        quantize_row_q8_k_into(&conv_out, &mut q8k_buf[..n_embd / 256]);
    }
    let q8 = &q8_buf[..n_embd];
    let sc = &scale_buf[..n_embd / 32];
    let q8k = &q8k_buf[..n_embd / 256];
    let mut out: Vec<f32> = vec![0.0; n_embd];
    {
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let input = &conv_out[..];
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_embd) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_embd / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_embd / 256) };
        let o = unsafe { std::slice::from_raw_parts_mut(out_ptr, n_embd) };
        let q8k_opt: Option<&[crate::ops::quant::BlockQ8K]> =
            if out_proj_needs_q8k { Some(q8k) } else { None };
        lw.shortconv_out
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, q8k_opt, o, pool);
    }
    trace::layer_1d("conv_out_proj", layer, pos, &out);

    (out, bx)
}

/// Single forward pass: prefill `prompt_tokens` and return the
/// final prefill-step logits. Used by
/// [`crate::models::lfm2::Lfm2Session::forward_logits_chunked`]
/// for the B = 1 fallback and by JEV / classification modes that
/// do not need autoregressive decoding. The `batch_size` argument
/// is accepted for trait compatibility but ignored at runtime — the
/// LFM2 prefill walks the per-token path today (the SSM shortconv
/// state has to step per-token by construction). Future work lifts
/// [`forward_layer`] into a true `rows > 1` batched path so the
/// attention sub-layers amortise across the chunk while the
/// shortconv sub-layers keep their sequential state update.
pub fn run_forward_logits_lfm2_with_batch(
    source: &dyn TensorSource,
    prompt_tokens: &[u32],
    n_threads_arg: usize,
    kv_format: KvFormat,
    max_context: usize,
    batch_size: usize,
) -> Result<(Vec<f32>, std::time::Duration), String> {
    let _ = batch_size;

    let _t0 = Instant::now();
    let cfg = Lfm2Config::from_source(source)?;
    let n_embd = cfg.n_embd;
    let n_layer = cfg.n_layer;
    let n_head = cfg.n_head;
    let n_ff = cfg.n_ff;
    let max_ctx = cfg.n_ctx.min(max_context);
    let eps = cfg.norm_eps;
    let freq_base = cfg.rope_freq_base;

    let output_norm = get_f32_tensor(source, "token_embd_norm.weight", n_embd);
    let embd_info = source
        .tensor_info("token_embd.weight")
        .expect("no token_embd.weight");
    crate::ops::embedding::expect_supported_embedding("token_embd.weight", embd_info.ggml_type);
    let embd_weight = source.tensor_slice("token_embd.weight").expect("no embd");
    let output_weight = source.tensor_slice("output.weight").unwrap_or(embd_weight);
    let embd_type = embd_info.ggml_type;
    let output_type = source
        .tensor_info("output.weight")
        .unwrap_or(embd_info)
        .ggml_type;
    let layers = load_layers(source, &cfg)?;
    let n_embd_q = n_head * cfg.n_embd_head_k;
    let n_embd_gqa = cfg
        .n_head_kv_per_layer
        .iter()
        .map(|&h| h * cfg.n_embd_head_k)
        .max()
        .unwrap_or(0)
        .max(n_embd_q);
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to load tokenizer: {error}"))?;
    let vocab = tokenizer.vocab_size();

    let available_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_threads = if n_threads_arg > 0 {
        n_threads_arg
    } else {
        available_threads
    };

    let mut scratch = ExecutionScratchpad::new(
        n_embd, n_embd_q, n_embd_gqa, n_ff, vocab, n_threads, max_ctx,
    );
    let pool = Arc::new(ComputePool::new(n_threads));
    eprintln!("compute pool: {} threads", pool.n_threads());

    let output_pw = crate::ops::kernel::Weight::from_quantized(
        crate::ops::kernel::QuantizedTensor::from_bytes(output_weight, output_type, n_embd, vocab),
    );
    let output_needs_q8k = matches!(
        output_type,
        crate::core::tensor::GGMLType::Q4K
            | crate::core::tensor::GGMLType::Q5K
            | crate::core::tensor::GGMLType::Q6K
    );

    let mut shortconv_states: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
    let mut accumulated_bx: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_layer);
    for (l, lw) in layers.iter().enumerate() {
        if lw.is_attn {
            shortconv_states.push(Vec::new());
            accumulated_bx.push(Vec::new());
        } else {
            shortconv_states.push(vec![0.0f32; n_embd * cfg.d_conv]);
            accumulated_bx.push(Vec::new());
            let _ = l;
        }
    }

    let kv_cache = match kv_format {
        KvFormat::F16 => KvCache::new_f16(n_layer, max_ctx, n_embd_gqa),
        KvFormat::F32 => KvCache::new_f32(n_layer, max_ctx, n_embd_gqa),
    };

    let mut prefill_time = Duration::ZERO;
    let n_prompt = prompt_tokens.len();

    // Chunked prefill dispatch — see `core::prefill` and
    // `docs/develop/PREFILL_ABSTRACTION.md`. The dispatch loop
    // matches the `ChunkedPrefill` trait default; the per-step
    // body is the legacy per-token forward. When `B = 1`
    // (default `DEFAULT_PREFILL_BATCH_SIZE = 64`, but LFM2 runs
    // at `B = 1` because the shortconv + SSM state has to
    // step one token at a time) `prefill_chunks` yields one
    // single-element chunk per iteration and the walk is
    // identical to the legacy loop. The next refactor adds
    // a real `Lfm2Session` + `ChunkedPrefill` impl so the
    // attention sub-layers can run a true `B > 1` batched
    // forward while SSM/MoE sub-layers keep their per-row
    // stateful semantics.
    let _prefill_chunks = crate::core::prefill::prefill_chunks(n_prompt, 1);
    for step in 0..n_prompt {
        let eval_started = Instant::now();
        let token_id = prompt_tokens[step];
        let pos = step;
        embedding_lookup(embd_weight, token_id, n_embd, embd_type, &mut scratch.x);

        let is_prefill = true;
        for layer in 0..n_layer {
            let lw = &layers[layer];
            if !lw.is_attn && is_prefill {
                let d_conv = cfg.d_conv;
                let n_embd = cfg.n_embd;
                let state = &mut shortconv_states[layer];
                state.resize(d_conv * n_embd, 0.0);
                let hist = &accumulated_bx[layer];
                for k_p in 0..d_conv {
                    let idx = k_p as isize - (d_conv - hist.len()) as isize;
                    if idx >= 0 {
                        let src = &hist[idx as usize];
                        for ci in 0..n_embd {
                            state[k_p * n_embd + ci] = src[ci];
                        }
                    }
                }
            }
            forward_layer(
                &pool,
                lw,
                layer,
                n_layer,
                &cfg,
                &mut scratch,
                &kv_cache,
                max_ctx,
                pos,
                eps,
                freq_base,
                &mut shortconv_states[layer],
                &mut accumulated_bx[layer],
                is_prefill,
            );
        }

        // Output norm + LM head.
        let x_ptr = scratch.x.as_mut_ptr();
        let normed_ptr = scratch.normed.as_mut_ptr();
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        let normed = unsafe { std::slice::from_raw_parts_mut(normed_ptr, n_embd) };
        rms_norm(x, &output_norm, normed, eps);
        trace::global("result_norm", pos, normed);

        let q8_buf = unsafe {
            std::slice::from_raw_parts_mut(
                scratch.q8_buf.as_mut_ptr() as *mut u8,
                scratch.q8_buf.len(),
            )
        };
        let scale_buf =
            unsafe { std::slice::from_raw_parts_mut(scratch.scale_buf.as_mut_ptr(), n_embd / 32) };
        let q8k_buf = unsafe {
            std::slice::from_raw_parts_mut(scratch.q8k_buf.as_mut_ptr(), scratch.q8k_buf.len())
        };
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        let q8 = &q8_buf[..n_embd];
        let sc = &scale_buf[..n_embd / 32];
        let q8k_slice: &[crate::ops::quant::BlockQ8K] = if output_needs_q8k {
            quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
            &q8k_buf[..n_embd / 256]
        } else {
            &[]
        };

        let logits_ptr = scratch.logits.as_mut_ptr();
        {
            let input = unsafe { std::slice::from_raw_parts(normed.as_ptr(), n_embd) };
            let q8 = unsafe { std::slice::from_raw_parts(q8.as_ptr(), n_embd) };
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr(), n_embd / 32) };
            let q8k = unsafe { std::slice::from_raw_parts(q8k_slice.as_ptr(), q8k_slice.len()) };
            let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
            let q8k_opt: Option<&[crate::ops::quant::BlockQ8K]> = if q8k_slice.is_empty() {
                None
            } else {
                Some(q8k)
            };
            output_pw.matmul_prepared(input, q8, sc, q8k_opt, logits, &pool);
        }
        {
            let logits = unsafe { std::slice::from_raw_parts(logits_ptr, vocab) };
            trace::global("result_output", pos, logits);
        }

        prefill_time += eval_started.elapsed();
    }

    let logits = scratch.logits.clone();
    eprintln!(
        "LFM2 forward_logits: {} prompt tokens in {:?} ({:.0} t/s)",
        n_prompt,
        prefill_time,
        if prefill_time.as_millis() > 0 {
            n_prompt as f64 / prefill_time.as_millis() as f64 * 1000.0
        } else {
            0.0
        },
    );
    Ok((logits, prefill_time))
}

#[cfg(test)]
mod sampling_tests {
    use super::sample_lfm2_step;

    /// The repetition penalty reaches the lfm2 decode loop: the token that
    /// was generated wins without the penalty and loses with it.
    ///
    /// The penalty counts the tokens generated so far -- the prompt is not
    /// counted, the same convention as the other decoders in the
    /// repository.
    #[test]
    fn the_repetition_penalty_moves_the_pick_on_fixed_logits() {
        let mut counts = std::collections::HashMap::new();
        counts.insert(1u32, 1u32);
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(sample_lfm2_step(&mut logits, 0.0, 1.0, &counts, 0), 1);
        // 1.0 / 4 = 0.25, so the runner-up (0.5) wins.
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(sample_lfm2_step(&mut logits, 0.0, 4.0, &counts, 0), 2);
    }

    /// The default penalty (1.0) leaves the pick alone.
    #[test]
    fn the_default_repetition_penalty_is_a_no_op() {
        let mut counts = std::collections::HashMap::new();
        counts.insert(1u32, 1u32);
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(sample_lfm2_step(&mut logits, 0.0, 1.0, &counts, 0), 1);
    }
}
