//! # LFM2-MoE Inference Loop
//!
//! Text autoregressive inference for LFM2-MoE hybrid (attention + shortconv)
//! models. The attention and shortconv paths mirror the `lfm2` trunk; the
//! FFN stage branches between dense SwiGLU (the leading
//! `n_layer_dense_lead` blocks) and the MoE router.
//!
//! The MoE path mirrors llama.cpp's `build_moe_ffn` with
//! `gating_op = sigmoid`, `norm_w = true`:
//!
//! ```text
//!   logits = router @ x                // F32 [n_expert]
//!   probs   = sigmoid(logits)          // unbiased, used for expert weights
//!   select  = probs + exp_probs_b      // bias only biases the top-k choice
//!   top-k   = top_k(select, n_expert_used)
//!   weights = probs[top-k] / clamp(sum(probs[top-k]), 6.1e-5, inf)
//!   y       = sum_e weights[e] * down_e(silu(gate_e @ x) * (up_e @ x))
//! ```
//!
//! ## Scratch buffer sizing invariant
//!
//! [`ExecutionScratchpad`] is shared between attention, FFN, and shortconv
//! paths; every consumer must agree on the maximum width it may write.
//! The widths that actually flow through the scratch are:
//!
//! | Buffer         | Largest writer (and the dimension it writes)
//! | -------------- | ----------------------------------------------
//! | `q8_buf`       | `n_embd * 3`       (quantize the shortconv in_proj output)
//! | `scale_buf`    | `n_ff`             (FFN Q8_0 scales, n_ff / 32 floats)
//! | `q8k_buf`      | `n_ff`             (FFN Q8_K blocks, n_ff / 256 blocks)
//! | `gate_buf`     | `max(n_ff, 3*n_embd)` (dense FFN gate, OR shortconv in_proj output (the b∥c∥x concat))
//! | `up_buf`       | `max(n_ff, 3*n_embd)` (dense FFN up   OR shortconv in_proj scratch)
//!
//! All three local `max_n_in` calculations in `forward_layer`,
//! `forward_attention`, and `forward_shortconv` MUST use the same expression
//! `(n_embd * 3).max(n_embd_q).max(n_ff)` for the Q8/scale/q8k slices; using
//! `n_ff` alone is a latent buffer overflow when `n_embd * 3 > n_ff`
//! (e.g. LFM2.5-230M where `n_embd=1024`, `n_ff=2560`, but `3*n_embd=3072`).
//! Keep `ExecutionScratchpad::new` and the three `max_n_in` sites in sync.
//! Symptoms of drift: silent corruption that only surfaces when an adjacent
//! heap allocation is freed (STATUS_HEAP_CORRUPTION / STATUS_ACCESS_VIOLATION).

use crate::core::scratchpad::{ExecutionScratchpad, KvCache, KvFormat};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::ops::{
    dot_f16_f32, dot_f32, embedding_lookup, quantize_q8_0_into, quantize_row_q8_k_into, rms_norm,
    rms_norm_inplace, rope_neox_inplace, sample_top_k, sigmoid_inplace, silu_mul_inplace,
    softmax_inplace, vec_add_into, vec_mad_f16_f32, vec_mad_f32, vec_mul_inplace, vec_scale_f32,
};
use crate::prompt::{build_lfm2_chat_prompt_with_thinking, Lfm2Message};

use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::config::Lfm2MoeConfig;
use super::trace;
use super::weights::{get_f32_tensor, load_layers, Lfm2MoeLayerWeights};

/// Run the LFM2-MoE prefill + autoregressive decode loop.
/// `batch_size` is accepted for chunked-prefill trait
/// compatibility but ignored at runtime today: the MoE router
/// hidden state and the SSM shortconv state both step one token
/// at a time, so the per-step body walks the prefill one row at
/// a time regardless of the requested chunk size. Future work
/// lifts the per-step body into a real `rows > 1` batched
/// forward and the flag becomes meaningful.
pub fn run_inference_with_batch(
    source: &dyn TensorSource,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    _profile: bool,
    kv_format: KvFormat,
    max_context: usize,
    repetition_penalty: f32,
    thinking: bool,
    jinja: &crate::prompt::jinja::Options,
    batch_size: usize,
) -> Result<(), String> {
    run_inference_with_batch_turns(
        source,
        &[Lfm2Message {
            role: "user",
            content: prompt,
        }],
        max_tokens,
        temperature,
        n_threads_arg,
        _profile,
        kv_format,
        max_context,
        repetition_penalty,
        thinking,
        jinja,
        batch_size,
    )
    .map(drop)
}

/// Multi-turn entry: renders the whole conversation through the same
/// precedence as the one-shot path and returns the generated text so the
/// interactive REPL can append it to its history. One-shot callers use
/// [`run_inference_with_batch`], which drops the reply.
#[allow(clippy::too_many_arguments)]
pub fn run_inference_with_batch_turns(
    source: &dyn TensorSource,
    messages: &[Lfm2Message],
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    _profile: bool,
    kv_format: KvFormat,
    max_context: usize,
    repetition_penalty: f32,
    thinking: bool,
    jinja: &crate::prompt::jinja::Options,
    batch_size: usize,
) -> Result<String, String> {
    let _ = batch_size;
    let t0 = Instant::now();
    let cfg = Lfm2MoeConfig::from_source(source)?;
    let n_embd = cfg.n_embd;
    let n_layer = cfg.n_layer;
    let n_head = cfg.n_head;
    let n_ff = cfg.n_ff;

    let arch = "lfm2moe";

    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;

    let max_ctx = max_context.min(cfg.n_ctx).max(1);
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
        "Model: {} | n_embd={} n_layer={} n_head={} n_ff={} n_expert={}x{} ff_exp={} dense_lead={} d_conv={} | loaded in {}ms",
        arch, n_embd, n_layer, n_head, n_ff, cfg.n_expert_used, cfg.n_expert,
        cfg.n_ff_exp, cfg.n_layer_dense_lead, cfg.d_conv, load_ms
    );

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
    eprintln!(
        "[RUST_TOKENS] n={} ids={:?}",
        input_tokens.len(),
        input_tokens
    );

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
    println!("Prompt: {} tokens", input_tokens.len());

    let mut shortconv_states: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
    // Accumulated b*x from prompt tokens (for batch-prefill simulation).
    // Each element is the b*x output for one token at one layer.
    // We keep the last d_conv tokens' b*x for the decode state.
    let mut accumulated_bx: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_layer);
    for lw in layers.iter() {
        if lw.is_attn {
            shortconv_states.push(Vec::new());
            accumulated_bx.push(Vec::new());
        } else {
            // [d_conv, n_embd], padded in time dimension (row major: time is fast).
            // The llama.cpp convention is [n_embd, d_conv] (channels x time). We use
            // the same: state[l][c * d_conv + t].
            shortconv_states.push(vec![0.0f32; n_embd * cfg.d_conv]);
            accumulated_bx.push(Vec::new());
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
    let mut lfm2moe_sampler = crate::ops::sampling::Lfm2MoeSampler::default();
    lfm2moe_sampler.prime(&input_tokens);
    let mut decoder = tokenizer.streaming_decoder(false);

    let total_steps = input_tokens.len() + max_tokens;
    let t_infer = Instant::now();
    let mut prefill_evals = 0usize;
    let mut prefill_time = Duration::ZERO;
    let mut decode_evals = 0usize;
    let mut decode_time = Duration::ZERO;

    print!("Output: ");
    io::stdout().flush().unwrap();

    // Chunked prefill dispatch — see `core::prefill` and
    // `docs/develop/PREFILL_ABSTRACTION.md`. Per-step body is
    // the legacy per-token forward; the outer loop is
    // marked so a future `Lfm2MoESession` + `ChunkedPrefill`
    // impl is a drop-in replacement.
    let _prefill_chunks = crate::core::prefill::prefill_chunks(input_tokens.len(), 1);
    let output_pw = crate::ops::kernel::Weight::from_quantized(
        crate::ops::kernel::QuantizedTensor::from_bytes(output_weight, output_type, n_embd, vocab),
    );

    for step in 0..total_steps {
        let eval_started = Instant::now();
        let token_id = if step < input_tokens.len() {
            input_tokens[step]
        } else {
            *generated_tokens.last().unwrap_or(&0)
        };
        let pos = step;

        embedding_lookup(embd_weight, token_id, n_embd, embd_type, &mut scratch.x);
        trace::global("embd", step, &scratch.x);

        let is_prefill = step < input_tokens.len();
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
                step,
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
        quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
        let q8 = &q8_buf[..n_embd];
        let sc = &scale_buf[..n_embd / 32];
        let q8k = &q8k_buf[..n_embd / 256];

        // Build the output weight lazily once.

        let logits_ptr = scratch.logits.as_mut_ptr();
        {
            let input = unsafe { std::slice::from_raw_parts(normed.as_ptr(), n_embd) };
            let q8 = unsafe { std::slice::from_raw_parts(q8.as_ptr(), n_embd) };
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr(), n_embd / 32) };
            let q8k = unsafe { std::slice::from_raw_parts(q8k.as_ptr(), n_embd / 256) };
            let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
            output_pw.matmul_prepared(input, q8, sc, Some(q8k), logits, &pool);
        }
        trace::global("result_norm", step, normed);
        trace::global("result_output", step, unsafe {
            std::slice::from_raw_parts(logits_ptr, vocab)
        });

        let eval_elapsed = eval_started.elapsed();
        if step < input_tokens.len() {
            prefill_evals += 1;
            prefill_time += eval_elapsed;
        } else {
            decode_evals += 1;
            decode_time += eval_elapsed;
        }

        if step < input_tokens.len() - 1 {
            continue;
        }

        let logits = &mut scratch.logits;
        // Parity debugging: dump top-10 logits per step when
        // RUST_LFM2MOE_DEBUG_LOGITS is set (mirrors the llama trunk).
        if std::env::var("RUST_LFM2MOE_DEBUG_LOGITS").is_ok() {
            let mut idxs: Vec<(usize, f32)> =
                logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
            idxs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let mut line = format!("RUST_LOGITS step={} top10:", step);
            for k in 0..10 {
                line.push_str(&format!(" {}:{:.5}", idxs[k].0, idxs[k].1));
            }
            line.push('\n');
            let _ = io::stderr().write_all(line.as_bytes());
            let _ = io::stderr().flush();
        }
        // Shared lfm2moe sampler (rep-penalty + greedy / top-40 draw with a
        // history-seeded RNG). The HTTP adapter uses the same type, so the
        // two front-ends emit identical token ids.
        let chosen_id = lfm2moe_sampler.sample(logits, temperature, repetition_penalty);
        // Shared stop rule. `im_end` is deliberately NOT a stop id for
        // lfm2moe: its chat template has no ChatML assistant turn, so the
        // model never emits <|im_end|>; treating it as a stop would truncate
        // answers at the first special token. (The llama trunk, whose template
        // does use ChatML, does treat it as a stop.)
        if crate::ops::generation_runtime::stop_after_sample(
            chosen_id,
            generated_tokens.len(),
            max_tokens,
            false,
            eos_id,
            None,
        ) != crate::ops::generation_runtime::StepAction::Continue
        {
            break;
        }

        generated_tokens.push(chosen_id);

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
    // The generated text flows back to the interactive REPL so it can
    // append the assistant turn to its history.
    Ok(tokenizer.decode(&generated_tokens, false))
}

/// Run the prefill loop against `prompt_tokens` and return the
/// final prefill-step logits alongside the elapsed wall-clock
/// duration. Used by
/// [`crate::models::lfm2moe::Lfm2MoeSession::forward_logits_chunked`]
/// so the [`crate::core::prefill::ChunkedPrefill`] trait has a
/// logits entry point. Mirrors the per-step body of
/// [`run_inference_with_batch`] minus the autoregressive sampling
/// loop. The `batch_size` argument is accepted for trait
/// compatibility but ignored at runtime — the LFM2-MoE prefill
/// walks the per-token path today (the MoE router hidden state
/// and the SSM shortconv state both step one token at a time).
pub fn run_forward_logits_lfm2moe_with_batch(
    source: &dyn TensorSource,
    prompt_tokens: &[u32],
    n_threads_arg: usize,
    kv_format: KvFormat,
    max_context: usize,
    batch_size: usize,
) -> Result<(Vec<f32>, Duration), String> {
    let _ = batch_size;

    let t0 = Instant::now();
    let cfg = Lfm2MoeConfig::from_source(source)?;
    let n_embd = cfg.n_embd;
    let n_layer = cfg.n_layer;
    let n_head = cfg.n_head;
    let n_ff = cfg.n_ff;
    let n_embd_q = n_head * cfg.n_embd_head_k;
    let n_embd_gqa = cfg
        .n_head_kv_per_layer
        .iter()
        .map(|&h| h * cfg.n_embd_head_k)
        .max()
        .unwrap_or(0)
        .max(n_embd_q);
    let eps = cfg.norm_eps;
    let freq_base = cfg.rope_freq_base;
    let max_ctx = max_context.min(cfg.n_ctx).max(1);

    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
    let vocab = tokenizer.vocab_size();

    let output_norm = get_f32_tensor(source, "token_embd_norm.weight", n_embd);
    let embd_info = source
        .tensor_info("token_embd.weight")
        .ok_or_else(|| "Missing token_embd.weight metadata".to_string())?;
    crate::ops::embedding::expect_supported_embedding("token_embd.weight", embd_info.ggml_type);
    let embd_weight = source
        .tensor_slice("token_embd.weight")
        .ok_or_else(|| "Missing token_embd.weight data".to_string())?;
    let output_weight = source.tensor_slice("output.weight").unwrap_or(embd_weight);
    let embd_type = embd_info.ggml_type;
    let output_type = source
        .tensor_info("output.weight")
        .unwrap_or(embd_info)
        .ggml_type;

    let layers = load_layers(source, &cfg)?;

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

    let mut shortconv_states: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
    let mut accumulated_bx: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_layer);
    for lw in layers.iter() {
        if lw.is_attn {
            shortconv_states.push(Vec::new());
            accumulated_bx.push(Vec::new());
        } else {
            shortconv_states.push(vec![0.0f32; n_embd * cfg.d_conv]);
            accumulated_bx.push(Vec::new());
        }
    }

    let kv_cache = match kv_format {
        KvFormat::F16 => KvCache::new_f16(n_layer, max_ctx, n_embd_gqa),
        KvFormat::F32 => KvCache::new_f32(n_layer, max_ctx, n_embd_gqa),
    };

    if prompt_tokens.is_empty() {
        return Ok((Vec::new(), t0.elapsed()));
    }

    // ---- Per-step prefill loop (mirrors `run_inference` lines 200..330) ----
    let output_pw = crate::ops::kernel::Weight::from_quantized(
        crate::ops::kernel::QuantizedTensor::from_bytes(output_weight, output_type, n_embd, vocab),
    );

    for step in 0..prompt_tokens.len() {
        let token_id = prompt_tokens[step];
        let pos = step;

        embedding_lookup(embd_weight, token_id, n_embd, embd_type, &mut scratch.x);
        trace::global("embd", step, &scratch.x);

        let is_prefill = true;
        for layer in 0..n_layer {
            let lw = &layers[layer];
            if !lw.is_attn && is_prefill {
                let d_conv = cfg.d_conv;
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
                step,
            );
        }

        // Output norm + LM head (mirrors `run_inference` lines 260..317).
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
        quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
        let q8 = &q8_buf[..n_embd];
        let sc = &scale_buf[..n_embd / 32];
        let q8k = &q8k_buf[..n_embd / 256];

        let logits_ptr = scratch.logits.as_mut_ptr();
        {
            let input = unsafe { std::slice::from_raw_parts(normed.as_ptr(), n_embd) };
            let q8 = unsafe { std::slice::from_raw_parts(q8.as_ptr(), n_embd) };
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr(), n_embd / 32) };
            let q8k = unsafe { std::slice::from_raw_parts(q8k.as_ptr(), n_embd / 256) };
            let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
            output_pw.matmul_prepared(input, q8, sc, Some(q8k), logits, &pool);
        }
        trace::global("result_norm", step, normed);
        trace::global("result_output", step, unsafe {
            std::slice::from_raw_parts(logits_ptr, vocab)
        });
    }

    let logits = scratch.logits.clone();
    Ok((logits, t0.elapsed()))
}

/// Parity debugging: append "[step=S il=L label] v ..." lines to
/// RUST_LFM2MOE_DEBUG_OUTFILE when the env var is set (mirrors the llama
/// trunk's RUST_LLAMA_DEBUG_OUTFILE). Values print with 6 decimals.
fn dbg_out(step: usize, il: usize, label: &str, buf: &[f32]) {
    static ON: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let path = ON
        .get_or_init(|| std::env::var("RUST_LFM2MOE_DEBUG_OUTFILE").ok())
        .as_ref();
    let Some(path) = path else { return };
    let mut line = format!("[step={step} il={il} {label}]");
    for v in buf {
        line.push_str(&format!(" {v:.6}"));
    }
    line.push('\n');
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        use std::io::Write;
        let _ = f.write_all(line.as_bytes());
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_layer(
    pool: &Arc<ComputePool>,
    lw: &Lfm2MoeLayerWeights<'_>,
    layer: usize,
    n_layer: usize,
    cfg: &Lfm2MoeConfig,
    mut scratch: &mut ExecutionScratchpad,
    kv_cache: &KvCache,
    max_ctx: usize,
    pos: usize,
    eps: f32,
    freq_base: f32,
    shortconv_state: &mut Vec<f32>,
    accumulated_bx: &mut Vec<Vec<f32>>,
    is_prefill: bool,
    step: usize,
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
    // Scratch Q8 / scale / q8k slice width — must equal the value used in
    // ExecutionScratchpad::new and in forward_attention/forward_shortconv.
    // See the module-level "Scratch buffer sizing invariant" table.
    let max_n_in = (cfg.n_embd * 3).max(n_embd_q).max(cfg.n_ff);
    let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
    let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
    let q8k_buf = unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in / 256) };

    unsafe {
        // ---- Pre-attention / pre-conv norm ----
        let x = std::slice::from_raw_parts_mut(x_ptr, n_embd);
        let normed = std::slice::from_raw_parts_mut(normed_ptr, n_embd);
        rms_norm(x, &lw.attn_norm, normed, eps);
        dbg_out(step, layer, "operator_norm", normed);
        trace::layer_1d("attn_norm", layer, step, normed);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
    }

    let _q8 = &q8_buf[..n_embd];
    let _sc = &scale_buf[..n_embd / 32];
    let _q8k = &q8k_buf[..n_embd / 256];

    if lw.is_attn {
        forward_attention(
            &pool,
            lw,
            cfg,
            &mut scratch,
            &kv_cache,
            max_ctx,
            pos,
            freq_base,
            eps,
            layer,
            n_layer,
            step,
        );
        let attn_proj = unsafe { std::slice::from_raw_parts(attn_proj_ptr, n_embd) };
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        vec_add_into(attn_proj, x);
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
            step,
        );
        let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
        vec_add_into(&cur, x);
    }

    trace::layer_1d("post_attn_residual", layer, step, unsafe {
        std::slice::from_raw_parts(x_ptr, n_embd)
    });

    // ---- FFN: dense (leading blocks) or MoE (remaining blocks) ----
    unsafe {
        let x = std::slice::from_raw_parts_mut(x_ptr, n_embd);
        let normed = std::slice::from_raw_parts_mut(normed_ptr, n_embd);
        rms_norm(x, &lw.ffn_norm, normed, eps);
        dbg_out(step, layer, "ffn_out", normed);
        trace::layer_1d("ffn_norm", layer, step, normed);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
    }

    let q8 = &q8_buf[..n_embd];
    let sc = &scale_buf[..n_embd / 32];
    let q8k = &q8k_buf[..n_embd / 256];
    let n_ff = cfg.n_ff;

    if lw.is_moe {
        forward_moe_ffn(
            pool,
            lw,
            cfg,
            normed_ptr,
            q8.as_ptr(),
            sc.as_ptr(),
            q8k.as_ptr(),
            x_ptr,
            gate_buf_ptr,
            up_buf_ptr,
            down_buf_ptr,
            q8_buf_ptr,
            scale_buf_ptr,
            q8k_buf_ptr,
            step,
            layer,
        );
        return;
    }

    // Finish gate/up projections before applying SiLU.
    let w_gate = lw.w_gate.as_ref().unwrap();
    let w_up = lw.w_up.as_ref().unwrap();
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
        w_gate.matmul_prepared(input, q8, sc, Some(q8k), up_buf, pool);
        w_up.matmul_prepared(input, q8, sc, Some(q8k), gate_buf, pool);
        // The trunk swaps the two slots (llm lfm2 convention): `up_buf` holds
        // `W_gate @ x` (llama.cpp's `ffn_gate`) and `gate_buf` holds
        // `W_up @ x` (llama.cpp's `ffn_up`).
        trace::layer_1d("ffn_gate", layer, step, &up_buf[..n_ff]);
        trace::layer_1d("ffn_up", layer, step, &gate_buf[..n_ff]);
        silu_mul_inplace(&up_buf[..n_ff], &mut gate_buf[..n_ff]);
    }

    let gate_buf = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr, n_ff) };
    dbg_out(step, layer, "ffn_h", gate_buf);
    dbg_out(step, layer, "ffn_up_raw", unsafe {
        std::slice::from_raw_parts(up_buf_ptr, n_ff)
    });
    trace::layer_1d("ffn_swiglu", layer, step, &gate_buf[..n_ff]);
    quantize_q8_0_into(
        gate_buf,
        n_ff,
        &mut q8_buf[..n_ff],
        &mut scale_buf[..n_ff / 32],
    );
    quantize_row_q8_k_into(gate_buf, &mut q8k_buf[..n_ff / 256]);
    let q8 = &q8_buf[..n_ff];
    let sc = &scale_buf[..n_ff / 32];
    let q8k = &q8k_buf[..n_ff / 256];
    let w_down = lw.w_down.as_ref().unwrap();
    {
        let q8_ptr = q8.as_ptr();
        let sc_ptr = sc.as_ptr();
        let q8k_ptr = q8k.as_ptr();

        let input = unsafe { std::slice::from_raw_parts(gate_buf_ptr, n_ff) };
        let q8 = unsafe { std::slice::from_raw_parts(q8_ptr, n_ff) };
        let sc = unsafe { std::slice::from_raw_parts(sc_ptr, n_ff / 32) };
        let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr, n_ff / 256) };
        let down_buf = unsafe { std::slice::from_raw_parts_mut(down_buf_ptr, n_embd) };
        w_down.matmul_prepared(input, q8, sc, Some(q8k), down_buf, pool);
    }

    let down_buf = unsafe { std::slice::from_raw_parts(down_buf_ptr, n_embd) };
    dbg_out(step, layer, "ffn_down_out", down_buf);
    trace::layer_1d("ffn_down", layer, step, down_buf);
    let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
    vec_add_into(down_buf, x);
    dbg_out(step, layer, "l_out", x);
    trace::layer_1d("l_out", layer, step, x);
}

/// MoE FFN: sigmoid-gated top-k expert routing with renormalized weights,
/// mirroring llama.cpp `build_moe_ffn(gating_op=sigmoid, norm_w=true)`.
///
/// The caller has already computed `normed = ffn_norm(x)` and quantized it
/// (`input_q8/sc/q8k`, sized `n_embd`) — the gate/up pass consumes those.
/// Expert gate/up outputs share the `gate_buf`/`up_buf` scratch in
/// `n_expert_used * n_ff_exp` slots. The scratch is sized
/// `max(n_ff, n_embd * 3)` (see module header), so we additionally rely on
/// `n_ff >= n_expert_used * n_ff_exp` being true for MoE layers — this is
/// an architectural invariant of LFM2-MoE, not something we enforce here.
/// If you change the model definition or scratch sizing, double-check both
/// the dense-FFN path AND the MoE experts still fit in `gate_buf`/`up_buf`.
/// After the gate/up pass, the same quantization buffers are reused (sized
/// `n_ff_exp`) for each expert's FFN hidden state feeding the down projection.
#[allow(clippy::too_many_arguments)]
fn forward_moe_ffn(
    pool: &Arc<ComputePool>,
    lw: &Lfm2MoeLayerWeights<'_>,
    cfg: &Lfm2MoeConfig,
    normed_ptr: *const f32,
    input_q8_ptr: *const u8,
    input_sc_ptr: *const f32,
    input_q8k_ptr: *const crate::ops::quant::BlockQ8K,
    x_ptr: *mut f32,
    gate_buf_ptr: *mut f32,
    up_buf_ptr: *mut f32,
    down_buf_ptr: *mut f32,
    quant_ptr: *mut u8,
    quant_sc_ptr: *mut f32,
    quant_q8k_ptr: *mut crate::ops::quant::BlockQ8K,
    step: usize,
    layer: usize,
) {
    let n_embd = cfg.n_embd;
    let n_expert = cfg.n_expert;
    let n_used = cfg.n_expert_used;
    let n_ff_exp = cfg.n_ff_exp;

    assert!(
        n_ff_exp % 256 == 0,
        "expert ff width must be a multiple of 256"
    );
    assert!(
        n_used * n_ff_exp <= cfg.n_ff,
        "expert scratch overflows n_ff"
    );

    let normed = unsafe { std::slice::from_raw_parts(normed_ptr, n_embd) };

    // ---- Router: F32 logits -> gating probs -> biased top-k ----
    // 128 sequential dot_f32 calls; parallelizing via pool.compute costs
    // more in dispatch overhead (~5-10µs) than the 17µs total work saved,
    // so keep sequential.
    let logits: Vec<f32> = (0..n_expert)
        .map(|e| dot_f32(&lw.router[e * n_embd..(e + 1) * n_embd], normed, n_embd))
        .collect();
    dbg_out(step, layer, "ffn_moe_logits", &logits);
    trace::layer_1d("ffn_moe_logits", layer, step, &logits);
    let probs: Vec<f32> = match cfg.expert_gating_func {
        // softmax over all expert logits
        1 => {
            let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps: Vec<f32> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for p in exps.iter_mut() {
                *p /= sum;
            }
            exps
        }
        // sigmoid (LFM2-8B-A1B ships expert_gating_func = 2)
        2 => {
            let mut probs = logits.to_vec();
            sigmoid_inplace(&mut probs);
            probs
        }
        other => panic!("unsupported expert_gating_func {other}"),
    };
    trace::layer_1d("ffn_moe_probs", layer, step, &probs);

    // Selection scores add the bias; the expert weights use the unbiased probs.
    let mut selection: Vec<(usize, f32)> = probs
        .iter()
        .zip(&lw.exp_probs_b)
        .enumerate()
        .map(|(e, (&p, &b))| (e, p + b))
        .collect();
    let biased: Vec<f32> = selection.iter().map(|&(_, score)| score).collect();
    trace::layer_1d("ffn_moe_probs_biased", layer, step, &biased);
    selection.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    selection.truncate(n_used);

    let mut weights: Vec<f32> = selection.iter().map(|&(e, _)| probs[e]).collect();
    trace::layer_1d("ffn_moe_weights", layer, step, &weights);
    // `ggml_sum_rows` reduces in `ggml_float` (f64), the clamp and the divide
    // are f32. An f32 accumulator drifts ~2 ULP and lands on the wrong side of
    // several expert weights, so the layer output diverges visibly.
    let w_sum: f64 = weights.iter().map(|w| f64::from(*w)).sum();
    // llama.cpp clamps the sum to the smallest positive F16 to avoid / 0.
    let w_sum = (w_sum as f32).max(6.103515625e-5);
    for w in weights.iter_mut() {
        *w /= w_sum;
    }
    dbg_out(step, layer, "ffn_moe_weights_norm", &weights);
    trace::layer_1d("ffn_moe_weights_norm", layer, step, &weights);

    // ---- Selected experts: gate/up for all experts in one parallel pass ----
    let selected: Vec<usize> = selection.iter().map(|&(e, _)| e).collect();
    let selected_ids: Vec<u32> = selected.iter().map(|&e| e as u32).collect();
    trace::ids("ffn_moe_topk", layer, step, &selected_ids);
    if std::env::var_os("RUST_LFM2MOE_DEBUG").is_some() {
        eprintln!(
            "[RUST_MOE_SEL] step={} il={} sel={:?} w={:?}",
            step, layer, selected, weights
        );
    }
    {
        let selected = selected.clone();

        for (k, &e) in selected.iter().enumerate() {
            let out_base = k * n_ff_exp;
            let input = unsafe { std::slice::from_raw_parts(normed_ptr, n_embd) };
            let input_q8 = unsafe { std::slice::from_raw_parts(input_q8_ptr, n_embd) };
            let input_sc = unsafe { std::slice::from_raw_parts(input_sc_ptr, n_embd / 32) };
            let input_q8k = unsafe { std::slice::from_raw_parts(input_q8k_ptr, n_embd / 256) };
            // w_gate writes to the up slot, w_up to the gate slot (the
            // lfm2 trunk convention): silu_mul then turns the gate slot
            // into h = silu(W_gate @ x) * (W_up @ x).
            let up = unsafe { std::slice::from_raw_parts_mut(up_buf_ptr.add(out_base), n_ff_exp) };
            let gate =
                unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr.add(out_base), n_ff_exp) };
            lw.experts_gate[e].matmul_prepared(
                input,
                input_q8,
                input_sc,
                Some(input_q8k),
                up,
                pool,
            );
            lw.experts_up[e].matmul_prepared(
                input,
                input_q8,
                input_sc,
                Some(input_q8k),
                gate,
                pool,
            );
        }
    }

    // Same slot swap as the dense path: `up_buf` = W_gate @ x (llama.cpp
    // `ffn_moe_gate`), `gate_buf` = W_up @ x (llama.cpp `ffn_moe_up`).
    trace::checkpoint(
        "ffn_moe_gate",
        Some(layer),
        step,
        &[n_ff_exp, n_used],
        unsafe { std::slice::from_raw_parts(up_buf_ptr, n_used * n_ff_exp) },
    );
    trace::checkpoint(
        "ffn_moe_up",
        Some(layer),
        step,
        &[n_ff_exp, n_used],
        unsafe { std::slice::from_raw_parts(gate_buf_ptr, n_used * n_ff_exp) },
    );

    // silu(gate) * up per expert slot.
    for (k, _) in selected.iter().enumerate() {
        let out_base = k * n_ff_exp;
        let up = unsafe { std::slice::from_raw_parts(up_buf_ptr.add(out_base), n_ff_exp) };
        let gate = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr.add(out_base), n_ff_exp) };
        silu_mul_inplace(up, gate);
    }
    trace::checkpoint(
        "ffn_moe_swiglu",
        Some(layer),
        step,
        &[n_ff_exp, n_used],
        unsafe { std::slice::from_raw_parts(gate_buf_ptr, n_used * n_ff_exp) },
    );

    // ---- Per-expert down projection, weighted-accumulate into x ----
    let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
    let moe_acc: Vec<f32> = vec![0.0; n_embd];
    let moe_acc_ptr = moe_acc.as_ptr() as *mut f32;
    let mut moe_dump: Vec<f32> = vec![0.0; n_embd];
    let mut first = true;
    let mut downs: Vec<f32> = trace::trace_enabled("ffn_moe_down")
        .then(|| vec![0.0f32; n_embd * n_used])
        .unwrap_or_default();
    for (k, &e) in selected.iter().enumerate() {
        let out_base = k * n_ff_exp;
        let h = unsafe { std::slice::from_raw_parts(gate_buf_ptr.add(out_base), n_ff_exp) };
        let h_q8 = unsafe { std::slice::from_raw_parts_mut(quant_ptr, n_ff_exp) };
        let h_sc = unsafe { std::slice::from_raw_parts_mut(quant_sc_ptr, n_ff_exp / 32) };
        let h_q8k = unsafe { std::slice::from_raw_parts_mut(quant_q8k_ptr, n_ff_exp / 256) };
        quantize_q8_0_into(h, n_ff_exp, h_q8, &mut h_sc[..n_ff_exp / 32]);
        quantize_row_q8_k_into(h, &mut h_q8k[..n_ff_exp / 256]);
        {
            let input = unsafe { std::slice::from_raw_parts(gate_buf_ptr.add(out_base), n_ff_exp) };
            let q8 = unsafe { std::slice::from_raw_parts(quant_ptr, n_ff_exp) };
            let sc = unsafe { std::slice::from_raw_parts(quant_sc_ptr, n_ff_exp / 32) };
            let q8k = unsafe { std::slice::from_raw_parts(quant_q8k_ptr, n_ff_exp / 256) };
            let down = unsafe { std::slice::from_raw_parts_mut(down_buf_ptr, n_embd) };
            lw.experts_down[e].matmul_prepared(input, q8, sc, Some(q8k), down, pool);
        }
        let down_buf = unsafe { std::slice::from_raw_parts(down_buf_ptr, n_embd) };
        if !downs.is_empty() {
            downs[k * n_embd..(k + 1) * n_embd].copy_from_slice(down_buf);
        }
        if first {
            moe_dump.copy_from_slice(down_buf);
            for v in moe_dump.iter_mut() {
                *v *= weights[k];
            }
            first = false;
        } else {
            vec_mad_f32(&mut moe_dump, down_buf, weights[k]);
        }
        let _ = moe_acc_ptr;
    }
    if !downs.is_empty() {
        trace::checkpoint("ffn_moe_down", Some(layer), step, &[n_embd, n_used], &downs);
        let mut weighted = vec![0.0f32; n_embd * n_used];
        for (k, &w) in weights.iter().enumerate() {
            for i in 0..n_embd {
                weighted[k * n_embd + i] = downs[k * n_embd + i] * w;
            }
        }
        trace::checkpoint(
            "ffn_moe_weighted",
            Some(layer),
            step,
            &[n_embd, n_used],
            &weighted,
        );
    }
    dbg_out(step, layer, "ffn_moe_out", &moe_dump);
    trace::layer_1d("ffn_moe_out", layer, step, &moe_dump);
    vec_add_into(&moe_dump, x);
    dbg_out(step, layer, "l_out", x);
    trace::layer_1d("l_out", layer, step, x);
}

#[allow(clippy::too_many_arguments)]
fn forward_attention(
    pool: &Arc<ComputePool>,
    lw: &Lfm2MoeLayerWeights<'_>,
    cfg: &Lfm2MoeConfig,
    scratch: &mut ExecutionScratchpad,
    kv_cache: &KvCache,
    max_ctx: usize,
    pos: usize,
    freq_base: f32,
    eps: f32,
    layer: usize,
    n_layer: usize,
    step: usize,
) {
    let n_embd = cfg.n_embd;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv_per_layer[layer];
    let n_embd_head_k = cfg.n_embd_head_k;
    let n_embd_head_v = cfg.n_embd_head_v;
    let n_embd_q = n_head * n_embd_head_k;
    let n_embd_gqa = n_head_kv * n_embd_head_v;

    let q_ptr = scratch.q.as_mut_ptr();
    let k_ptr = scratch.k_new.as_mut_ptr();
    let v_ptr = scratch.v_new.as_mut_ptr();
    let attn_out_ptr = scratch.attn_out.as_mut_ptr();
    let attn_proj_ptr = scratch.attn_proj.as_mut_ptr();
    let normed_ptr = scratch.normed.as_mut_ptr();
    // Keep in sync with forward_layer and forward_shortconv (see module header).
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
    }

    // Q/K norm + RoPE.
    unsafe {
        dbg_out(
            step,
            layer,
            "Qcur",
            std::slice::from_raw_parts(q_ptr, n_embd_q),
        );
        dbg_out(
            step,
            layer,
            "Kcur",
            std::slice::from_raw_parts(k_ptr, n_embd_gqa),
        );
        dbg_out(
            step,
            layer,
            "Vcur",
            std::slice::from_raw_parts(v_ptr, n_embd_gqa),
        );
        trace::layer_1d(
            "q_proj",
            layer,
            step,
            std::slice::from_raw_parts(q_ptr, n_embd_q),
        );
        trace::layer_1d(
            "k_proj",
            layer,
            step,
            std::slice::from_raw_parts(k_ptr, n_embd_gqa),
        );
        trace::layer_1d(
            "v_proj",
            layer,
            step,
            std::slice::from_raw_parts(v_ptr, n_embd_gqa),
        );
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
        trace::layer_1d("q_norm", layer, step, q);
        trace::layer_1d("k_norm", layer, step, k_new);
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
        trace::layer_1d("q_rope", layer, step, q);
        trace::layer_1d("k_rope", layer, step, k_new);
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
            let k_dst =
                std::slice::from_raw_parts_mut(k_cache_f16_ptr.add(off) as *mut u16, n_embd_gqa);
            let v_dst =
                std::slice::from_raw_parts_mut(v_cache_f16_ptr.add(off) as *mut u16, n_embd_gqa);
            crate::ops::f32_slice_to_f16(k_new, k_dst);
            crate::ops::f32_slice_to_f16(v_new, v_dst);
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
                        attn_out[out_base..out_base + n_embd_head_v].fill(0.0);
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
            let n_cached = pos + 1;
            let n_padded = (n_cached + 255) / 256 * 256;
            let score_stride = scratch.score_stride;
            let scores_ptr = scratch.scores.as_mut_ptr();
            let tracing = trace::trace_enabled("attn_scores");
            let mut trace_scores: Vec<f32> = if tracing {
                vec![0.0f32; n_head * n_cached]
            } else {
                Vec::new()
            };
            let mut trace_probs: Vec<f32> = if tracing {
                vec![0.0f32; n_head * n_cached]
            } else {
                Vec::new()
            };
            let trace_scores_ptr = trace_scores.as_mut_ptr();
            let trace_probs_ptr = trace_probs.as_mut_ptr();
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
                        if tracing {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    trace_scores_ptr.add(h * n_cached),
                                    n_cached,
                                )
                            };
                            dst.copy_from_slice(&scores[..n_cached]);
                        }
                        for v in &mut scores[n_cached..n_padded] {
                            *v = f32::NEG_INFINITY;
                        }
                        softmax_inplace(&mut scores[..n_padded]);
                        if tracing {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    trace_probs_ptr.add(h * n_cached),
                                    n_cached,
                                )
                            };
                            dst.copy_from_slice(&scores[..n_cached]);
                        }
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
            if tracing {
                trace::checkpoint(
                    "attn_scores",
                    Some(layer),
                    step,
                    &[n_head, n_cached],
                    &trace_scores,
                );
                trace::checkpoint(
                    "attn_probs",
                    Some(layer),
                    step,
                    &[n_head, n_cached],
                    &trace_probs,
                );
            }
        }
    }

    // Output projection.
    let attn_out = unsafe { std::slice::from_raw_parts(attn_out_ptr, n_embd_q) };
    dbg_out(step, layer, "attn_out", attn_out);
    trace::layer_1d("attn_values", layer, step, attn_out);
    quantize_q8_0_into(
        attn_out,
        n_embd_q,
        &mut q8_buf[..n_embd_q],
        &mut scale_buf[..n_embd_q / 32],
    );
    quantize_row_q8_k_into(attn_out, &mut q8k_buf[..n_embd_q / 256]);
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
        lw.wo
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), attn_proj, pool);
    }
    dbg_out(step, layer, "self_attn.out_proj", unsafe {
        std::slice::from_raw_parts(attn_proj_ptr, n_embd)
    });
    trace::layer_1d("attn_proj", layer, step, unsafe {
        std::slice::from_raw_parts(attn_proj_ptr, n_embd)
    });
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn forward_shortconv(
    pool: &Arc<ComputePool>,
    lw: &Lfm2MoeLayerWeights<'_>,
    layer_idx: usize,
    cfg: &Lfm2MoeConfig,
    scratch: &mut ExecutionScratchpad,
    pos: usize,
    state: &mut Vec<f32>,
    accumulated_bx: &mut Vec<Vec<f32>>,
    is_prefill: bool,
    step: usize,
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

    // Keep in sync with forward_layer and forward_attention (see module header).
    // Note: shortconv never touches the QKV/QK matmul path, so n_embd_q drops
    // out — only the FFN width (n_ff) and the in_proj output (3*n_embd) matter.
    let max_n_in = (n_embd * 3).max(cfg.n_ff);
    let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
    let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
    let q8k_buf = unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in / 256) };

    unsafe {
        let normed = std::slice::from_raw_parts(normed_ptr, n_embd);
        quantize_q8_0_into(
            normed,
            n_embd,
            &mut q8_buf[..n_embd],
            &mut scale_buf[..n_embd / 32],
        );
        quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
    }

    // Step 1: in_proj -> 3 chunks of size n_embd: b, c, x.
    // `three_n` is the OUTPUT dimension of `shortconv_in`, written into
    // gate_buf. ExecutionScratchpad sizes gate_buf as `max(n_ff, 3*n_embd)`,
    // so gate_buf.len() >= three_n is guaranteed when both forward_layer and
    // ExecutionScratchpad::new use the correct formula.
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
        lw.shortconv_in
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), bcx, pool);
    }

    // Step 2: bx = b * x (per-channel); conv1d over (state || bx); multiply by c; out_proj.
    let bcx = unsafe { std::slice::from_raw_parts(gate_buf_ptr, three_n) };
    dbg_out(step, layer_idx, "conv.in_proj", bcx);
    trace::layer_1d("conv_in_proj", layer_idx, step, bcx);
    let b = &bcx[..n_embd];
    let c = &bcx[n_embd..2 * n_embd];
    let x = &bcx[2 * n_embd..3 * n_embd];

    // bx = b * x. SIMD: copy b — bx (memcpy), then bx *= x (vec_mul_inplace).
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
    for k in 0..d_conv {
        let row = &state[k * n_embd..(k + 1) * n_embd];
        // Strided scatter: row[c] -> bx_buf[c * l_buf + k]. Same stride per
        // iteration (l_buf) so LLVM can keep things tight; prefill-only.
        for c in 0..n_embd {
            bx_buf[c * l_buf + k] = row[c];
        }
    }

    // Row d_conv is b*x (strided scatter; prefill-only).
    for ci in 0..n_embd {
        bx_buf[ci * l_buf + d_conv] = bx[ci];
    }

    // Update state: sliding window — shift left one row, append b*x as the
    // newest entry (matches llama.cpp's new_conv = last d_conv columns of
    // (state — bx)). During prefill, the post-state is reconstructed by the
    // caller from the accumulated b*x history.
    // Update state: sliding window — shift left one row, append b*x as the
    // newest entry (llama.cpp's new_conv = the last d_conv columns of
    // (state ‖ bx)). This runs on *every* step, prefill included: the caller
    // rebuilds the state from the accumulated b*x history before each prefill
    // token, so the prefill slides are overwritten anyway — but the *last*
    // prefill token has no successor to rebuild it, and the first decode step
    // reads the state directly. Skipping the slide there left the conv window
    // one token stale, which diverged from the oracle on the first decode.
    state.copy_within(n_embd..d_conv * n_embd, 0);
    state[(d_conv - 1) * n_embd..d_conv * n_embd].copy_from_slice(&bx);

    // SSM conv: input bx_buf [l_buf, n_embd], kernel [l_cache, n_embd].
    // For single token: l_buf=3, l_cache=3, output has 1 position (3-3+1=1).
    let kernel = lw.shortconv_conv.as_ref().unwrap();
    debug_assert_eq!(kernel.len(), l_cache * n_embd);
    // GGML layout: kernel[k, c] at offset c * l_cache + k.
    // bx_buf[t, c] at offset c * l_buf + t.
    let mut conv_out: Vec<f32> = vec![0.0; n_embd];
    // LFM2-8B-A1B ships with l_cache=3; unroll for 3 fma per channel so LLVM
    // keeps bx_buf values in registers. Branch on l_cache for safety.
    if l_cache == 3 {
        for c_idx in 0..n_embd {
            let k_off = c_idx * 3;
            let b_off = c_idx * l_buf;
            let a0 = bx_buf[b_off];
            let a1 = bx_buf[b_off + 1];
            let a2 = bx_buf[b_off + 2];
            let w0 = kernel[k_off];
            let w1 = kernel[k_off + 1];
            let w2 = kernel[k_off + 2];
            // Accumulate from 0.0, one product at a time, exactly like the
            // generic branch below and ggml's ssm conv. Folding the first
            // product into the initialiser — `a0*w0 + a1*w1 + a2*w2` — is
            // numerically the same except when every product is a signed
            // zero: this form yields -0.0 where the generic one yields +0.0,
            // because `0.0 + (-0.0) == +0.0`. It only bites on channels whose
            // `b*x` is exactly zero, which is why 8B-A1B-Q4_0 hit it (104 of
            // 2048 channels on layer 0) while 24B-A2B never did.
            let mut acc = 0.0f32;
            acc += a0 * w0;
            acc += a1 * w1;
            acc += a2 * w2;
            conv_out[c_idx] = acc;
        }
    } else {
        for c_idx in 0..n_embd {
            let k_off = c_idx * l_cache;
            let b_off = c_idx * l_buf;
            let mut acc = 0.0f32;
            for k in 0..l_cache {
                acc += bx_buf[b_off + k] * kernel[k_off + k];
            }
            conv_out[c_idx] = acc;
        }
    }

    dbg_out(step, layer_idx, "conv.conv", &conv_out);
    trace::layer_1d("conv_conv", layer_idx, step, &conv_out);
    // y = c * conv_out (per-channel gating, SIMD via vec_mul_inplace).
    vec_mul_inplace(c, conv_out.as_mut_slice());

    // out_proj: weight [n_embd, n_embd] @ conv_out [n_embd] = [n_embd]. Q8 scalar.
    quantize_q8_0_into(
        &conv_out,
        n_embd,
        &mut q8_buf[..n_embd],
        &mut scale_buf[..n_embd / 32],
    );
    quantize_row_q8_k_into(&conv_out, &mut q8k_buf[..n_embd / 256]);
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
        lw.shortconv_out
            .as_ref()
            .unwrap()
            .matmul_prepared(input, q8, sc, Some(q8k), o, pool);
    }

    dbg_out(step, layer_idx, "conv.out_proj", &out);
    trace::layer_1d("conv_out_proj", layer_idx, step, &out);
    let _ = pos;
    let _ = layer_idx;
    (out, bx)
}
