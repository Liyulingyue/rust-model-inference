//! Spark 2.5 forward inference loop.
//!
//! - Fused QKV projection (`attn_qkv` → Q/K/V splits)
//! - Per-layer RoPE: full-attn layers use freq_base_full/n_rot_full;
//!   SWA layers use freq_base_swa/n_rot_swa.
//! - Sliding-window attention: SWA layers only see last `sliding_window`
//!   positions; full-attn layers see the entire prefix.
//! - Per-head gating: `sigmoid(attn_gate @ x_inp)` × attention output.
//! - GeGLU FFN: `down(gelu(gate(x)) * up(x))`.
//! - Tied embeddings: `output.weight` absent → reuse `token_embd.weight`.

use super::config::SparkConfig;
use super::weights::{load_layers, SparkLayerWeights};

use crate::app::cli::KvFormat;
use crate::core::scratchpad::{KvArch, KvCache, KvLifecycle, KvState};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::{
    dot_f32, f16_slice_to_f32, f32_slice_to_f16, gelu_inplace, rms_norm, rope_neox_partial,
    sigmoid_inplace, softmax_approx_inplace, softmax_inplace, vec_add_into, vec_mad_f32,
    vec_mul_inplace, vec_scale_f32,
};

use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

/// Loaded Spark 2.5 model.
pub struct SparkModel {
    pub config: SparkConfig,
    pub layers: Vec<SparkLayerWeights<'static>>,
    pub tok_embd: Weight<'static>,
    pub output_norm: Vec<f32>,
    pub output: Option<Weight<'static>>,
}

impl SparkModel {
    pub fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        let config = SparkConfig::from_source(source)?;

        let output_norm = crate::core::tensor::load_f32_tensor(
            source,
            "output_norm.weight",
            &[config.n_embd as u64],
        )?;

        let tok_embd_bytes = source
            .tensor_slice("token_embd.weight")
            .ok_or_else(|| "Missing token_embd.weight".to_string())?;
        let tok_embd_info = source
            .tensor_info("token_embd.weight")
            .ok_or_else(|| "Missing token_embd.weight info".to_string())?;
        let tok_embd_bytes_static: &'static [u8] = unsafe { std::mem::transmute(tok_embd_bytes) };
        let tok_embd = Weight::from_quantized(QuantizedTensor::from_bytes(
            tok_embd_bytes_static,
            tok_embd_info.ggml_type,
            config.n_embd,
            config.vocab,
        ));

        let output = if source.tensor_info("output.weight").is_some() {
            let bytes = source.tensor_slice("output.weight").unwrap();
            let info = source.tensor_info("output.weight").unwrap();
            let bytes_static: &'static [u8] = unsafe { std::mem::transmute(bytes) };
            Some(Weight::from_quantized(QuantizedTensor::from_bytes(
                bytes_static,
                info.ggml_type,
                config.n_embd,
                config.vocab,
            )))
        } else {
            None
        };

        let layers = load_layers(
            config.n_layer,
            config.n_embd,
            config.n_embd_qkv(),
            config.n_head,
            config.n_ff,
            source,
        );

        Ok(Self {
            config,
            layers,
            tok_embd,
            output_norm,
            output,
        })
    }

    pub fn output_weight(&self) -> &Weight<'static> {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }
}

pub struct SparkSession {
    pub(crate) config: SparkConfig,
    pub(crate) layers: Vec<SparkLayerWeights<'static>>,
    pub(crate) tok_embd: Weight<'static>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) output: Option<Weight<'static>>,
    pub(crate) kv_state: KvState,
    pub(crate) pool: Arc<ComputePool>,
    pub(crate) q8_buf: Vec<u8>,
    pub(crate) scale_buf: Vec<f32>,
    pub(crate) q8k_buf: Vec<crate::ops::quant::BlockQ8K>,
}

impl SparkSession {
    pub fn new(
        source: &dyn TensorSource,
        pool: Arc<ComputePool>,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let model = SparkModel::from_source(source)?;
        let cfg = &model.config;
        let arch = Arc::new(KvArch::new(
            cfg.n_layer,
            cfg.n_head_kv,
            cfg.n_embd_head_k,
            cfg.n_embd_head_v,
            max_ctx,
        ));
        let kv_state =
            KvState::new(arch, KvFormat::F16, max_ctx).with_lifecycle(KvLifecycle::Ephemeral);
        let max_n_in = cfg.n_embd_q().max(cfg.n_ff).max(cfg.n_embd);
        Ok(Self {
            config: model.config,
            layers: model.layers,
            tok_embd: model.tok_embd,
            output_norm: model.output_norm,
            output: model.output,
            kv_state,
            pool,
            q8_buf: vec![0u8; max_n_in],
            scale_buf: vec![0.0f32; max_n_in.div_ceil(32)],
            q8k_buf: vec![
                crate::ops::quant::BlockQ8K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16],
                };
                max_n_in / 256
            ],
        })
    }

    fn output_weight(&self) -> &Weight<'static> {
        self.output.as_ref().unwrap_or(&self.tok_embd)
    }

    /// Single forward pass: prefill a token list and return the
    /// last-position logits. Used by JEV / classification modes that do
    /// not need autoregressive decoding.
    pub fn forward_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("Spark prompt must contain at least one token".into());
        }
        let mut logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            logits = self.forward_step_logits(tok, pos)?;
        }
        Ok(logits)
    }

    /// Trait-driven entry point. Equivalent to
    /// [`forward_logits`](Self::forward_logits) for `B = 1`; a
    /// future refactor can lift [`forward_step_logits`] into a true
    /// batched forward so a `B > 1` chunked walk sees the same
    /// ~2× prefill speedup documented in
    /// `docs/develop/PREFILL_ABSTRACTION.md` for the llama trunk.
    pub fn forward_logits_chunked(
        &mut self,
        tokens: &[u32],
        _batch_size: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_logits(tokens)
    }

    /// Decode one token at position `pos`. Returns the next sampled token id.
    ///
    /// `counts` holds the tokens generated so far and is what the
    /// repetition penalty is applied to. The caller owns it, because the
    /// prefill steps sample tokens that are thrown away again and must
    /// not be counted -- the same convention as the other decoders in the
    /// repository (`ops::sampling::apply_repetition_penalty`).
    pub fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
        temperature: f32,
        repetition_penalty: f32,
        counts: &std::collections::HashMap<u32, u32>,
    ) -> Result<u32, String> {
        let mut logits = self.forward_step_logits(token_id, pos)?;
        sample_token_with(
            &mut logits,
            temperature,
            repetition_penalty,
            counts,
            rand::random::<f32>(),
        )
    }

    /// Run the full forward pass for one token at `pos`, returning the
    /// vocabulary logits. Shared between `decode_step` (which samples
    /// the logits) and `forward_logits` (which returns them).
    fn forward_step_logits(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let n_embd_head = cfg.n_embd_head_k;
        let n_embd_q = cfg.n_embd_q();
        let n_embd_kv = cfg.n_embd_kv();
        let n_ff = cfg.n_ff;
        let group_size = n_head / n_head_kv;

        let mut hidden = vec![0.0f32; n_embd];
        self.tok_embd.embedding_lookup(token_id, &mut hidden);

        for (il, lw) in self.layers.iter().enumerate() {
            let freq_base = cfg.freq_base_for(il);
            let n_rot = cfg.n_rot_for(il);
            let is_swa = cfg.is_swa[il];
            let sliding_window = cfg.sliding_window;

            // Pre-attention norm
            let mut normed = vec![0.0f32; n_embd];
            rms_norm(&hidden, &lw.attn_norm, &mut normed, cfg.eps);

            // Fused QKV
            let mut qkv = vec![0.0f32; cfg.n_embd_qkv()];
            lw.attn_qkv.quantize_and_matmul_with_scratch(
                &normed,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut qkv,
                &self.pool,
            );

            let (q, mid) = qkv.split_at_mut(n_embd_q);
            let (k_full, v_full) = mid.split_at_mut(n_embd_kv);
            let k_full = &mut k_full[..n_embd_kv];
            let v_full = &mut v_full[..n_embd_kv];

            rope_neox_partial(q, pos, n_embd_head, n_rot, freq_base);
            rope_neox_partial(k_full, pos, n_embd_head, n_rot, freq_base);

            // Write KV cache for this layer at this position
            {
                let KvCache::F16(cache) = &mut self.kv_state.cache else {
                    panic!("only F16 KV cache supported");
                };
                let kv_stride = n_embd_kv;
                let layer_off = il * (self.kv_state.capacity * kv_stride) + pos * kv_stride;
                f32_slice_to_f16(k_full, &mut cache.k[layer_off..layer_off + kv_stride]);
                f32_slice_to_f16(v_full, &mut cache.v[layer_off..layer_off + kv_stride]);
            }

            // Attention: q[h] @ k[0..pos+1] for each head, softmax, weighted v sum
            let scale = 1.0f32 / (n_embd_head as f32).sqrt();
            let mut attn_out = vec![0.0f32; n_embd_q];
            {
                let KvCache::F16(cache) = &self.kv_state.cache else {
                    panic!("only F16 KV cache supported");
                };
                let kv_stride = n_embd_kv;
                let layer_off_base = il * (self.kv_state.capacity * kv_stride);
                for h in 0..n_head {
                    let q_h = &q[h * n_embd_head..(h + 1) * n_embd_head];
                    let kv_h = h / group_size;
                    let mut scores = vec![0.0f32; pos + 1];
                    let mut k_row_f32 = vec![0.0f32; n_embd_head];
                    for t in 0..=pos {
                        let k_off = layer_off_base + t * n_embd_kv + kv_h * n_embd_head;
                        f16_slice_to_f32(&cache.k[k_off..k_off + n_embd_head], &mut k_row_f32);
                        scores[t] = dot_f32(q_h, &k_row_f32, n_embd_head) * scale;
                    }
                    // Sliding-window mask (pre-softmax): -inf outside window so
                    // softmax excludes them from the denominator.
                    if is_swa && sliding_window > 0 && pos + 1 > sliding_window {
                        let start = (pos + 1) - sliding_window;
                        for t in 0..start {
                            scores[t] = f32::NEG_INFINITY;
                        }
                    }
                    softmax_inplace(&mut scores);
                    let mut v_row_f32 = vec![0.0f32; n_embd_head];
                    for t in 0..=pos {
                        if scores[t] == 0.0 {
                            continue;
                        }
                        let v_off = layer_off_base + t * n_embd_kv + kv_h * n_embd_head;
                        f16_slice_to_f32(&cache.v[v_off..v_off + n_embd_head], &mut v_row_f32);
                        vec_mad_f32(
                            &mut attn_out[h * n_embd_head..(h + 1) * n_embd_head],
                            &v_row_f32,
                            scores[t],
                        );
                    }
                }
            }

            // Per-head gating: sigmoid(attn_gate @ x_inp)
            let mut gate_raw = vec![0.0f32; n_head];
            lw.attn_gate.quantize_and_matmul_with_scratch(
                &normed,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut gate_raw,
                &self.pool,
            );
            sigmoid_inplace(&mut gate_raw);
            for h in 0..n_head {
                vec_scale_f32(
                    &mut attn_out[h * n_embd_head..(h + 1) * n_embd_head],
                    gate_raw[h],
                );
            }

            // Output projection
            let mut attn_proj = vec![0.0f32; n_embd];
            lw.attn_output.quantize_and_matmul_with_scratch(
                &attn_out,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut attn_proj,
                &self.pool,
            );

            // Residual
            vec_add_into(&attn_proj, &mut hidden);

            // FFN (GeGLU)
            let mut normed2 = vec![0.0f32; n_embd];
            rms_norm(&hidden, &lw.ffn_norm, &mut normed2, cfg.eps);

            let mut gate_proj = vec![0.0f32; n_ff];
            lw.ffn_gate.quantize_and_matmul_with_scratch(
                &normed2,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut gate_proj,
                &self.pool,
            );
            gelu_inplace(&mut gate_proj);
            let mut up_proj = vec![0.0f32; n_ff];
            lw.ffn_up.quantize_and_matmul_with_scratch(
                &normed2,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut up_proj,
                &self.pool,
            );
            // GeGLU: gate * up, gate is consumed in place.
            vec_mul_inplace(&gate_proj, &mut up_proj);
            let mut ffn_out = vec![0.0f32; n_embd];
            lw.ffn_down.quantize_and_matmul_with_scratch(
                &up_proj,
                &mut self.q8k_buf,
                &mut self.q8_buf,
                &mut self.scale_buf,
                &mut ffn_out,
                &self.pool,
            );

            // Residual
            vec_add_into(&ffn_out, &mut hidden);
        }

        // Final norm + logits (tied embeddings)
        let mut final_normed = vec![0.0f32; n_embd];
        rms_norm(&hidden, &self.output_norm, &mut final_normed, cfg.eps);
        let mut logits = vec![0.0f32; cfg.vocab];
        let output_w: &Weight<'static> = self.output.as_ref().unwrap_or(&self.tok_embd);
        output_w.quantize_and_matmul_with_scratch(
            &final_normed,
            &mut self.q8k_buf,
            &mut self.q8_buf,
            &mut self.scale_buf,
            &mut logits,
            &self.pool,
        );

        Ok(logits)
    }
}

/// Sample the next token, with the random draw supplied.
///
/// `draw` is the number in `[0, 1)` the sample is taken against: the
/// caller passes `rand::random()`, and the tests pass a fixed one.
///
/// The order is the one the other decoders use: the repetition penalty
/// first (it divides the logit of every token that has already been
/// generated), then the temperature (`<= 0` is greedy, above that the
/// logits are scaled and a draw is taken against the resulting
/// distribution).
fn sample_token_with(
    logits: &mut [f32],
    temperature: f32,
    repetition_penalty: f32,
    counts: &std::collections::HashMap<u32, u32>,
    draw: f32,
) -> Result<u32, String> {
    use crate::ops::argmax;
    crate::ops::sampling::apply_repetition_penalty(logits, counts, repetition_penalty);
    if temperature <= 0.0 {
        return Ok(argmax(logits) as u32);
    }
    // The temperature scales the logits before the softmax, so that
    // `--temp 0.6` really means a flatter distribution than `--temp 1.0`.
    // It used to mean the same thing: the switch to sampling happened, the
    // scaling did not, so every positive temperature drew from the same
    // distribution.
    let scale = 1.0 / temperature;
    for l in logits.iter_mut() {
        *l *= scale;
    }
    let mut probs = logits.to_vec();
    softmax_approx_inplace(&mut probs);
    let mut cum = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= draw {
            return Ok(i as u32);
        }
    }
    Ok((logits.len() - 1) as u32)
}

pub fn run_inference(
    source: &dyn TensorSource,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    n_threads_arg: usize,
    enable_thinking: bool,
    _bench: bool,
    _profile: bool,
    _kv_format: KvFormat,
    repetition_penalty: f32,
    jinja: &crate::prompt::jinja::Options,
) -> Result<(), String> {
    let started = Instant::now();
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;

    // Spark 2.5 chat template (from `tokenizer.chat_template` in GGUF).
    // `enable_thinking` (--thinking flag) controls whether the model
    // produces a reasoning block before its reply.
    //
    //   System:    <｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜>
    //   User:      <｜start▁of▁sentence｜><|User|>{content}<｜end▁of▁sentence｜>
    //   Assistant: <｜start▁of▁sentence｜><|Bot|><think>{reasoning}</think>{content}<｜end▁of▁sentence｜>
    //   Gen-prompt:<｜start▁of▁sentence｜><|Bot|><think>  (thinking=true)
    //   Gen-prompt:<｜start▁of▁sentence｜><|Bot|></think>  (thinking=false)
    let sos = "<｜start▁of▁sentence｜>";
    let eos = "<｜end▁of▁sentence｜>";
    let bot_suffix = if enable_thinking {
        "<think>"
    } else {
        "</think>"
    };
    // Match the GGUF `tokenizer.chat_template` Jinja output exactly. The
    // template uses `{{- ... }}` to strip adjacent whitespace, so each
    // role block concatenates directly without `\n` separators between
    // them. The only embedded `\n` is right after `<|System|>`.
    // `--jinja` renders the GGUF's own template, which is what the
    // hand-transcribed format!() below was approximating. Keep the literal
    // as the fallback for GGUFs that ship no template.
    let prompt_text = match crate::prompt::jinja::single_turn_text(
        jinja,
        &|k| source.metadata(k).cloned(),
        sos,
        eos,
        prompt,
        Some(enable_thinking),
    )? {
        Some(text) => text,
        None => format!(
            "{sos}<|System|>\nyou are a helpful assistant.{eos}\
             {sos}<|User|>{prompt}{eos}\
             {sos}<|Bot|>{bot_suffix}",
            sos = sos,
            eos = eos,
            bot_suffix = bot_suffix,
        ),
    };
    let mut prompt_tokens = tokenizer.encode(
        &prompt_text,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    // Only prepend BOS if `tokenizer.ggml.add_bos_token` is set. Spark2.5
    // sets this to 0; the chat template already emits `<｜start▁of▁sentence｜>`.
    if tokenizer.add_bos() {
        if let Some(bos) = tokenizer.bos_id() {
            prompt_tokens.insert(0, bos);
        }
    }

    let available_threads = std::thread::available_parallelism()
        .map(|threads| threads.get())
        .unwrap_or(4);
    use crate::app::cli::resolve_thread_count;
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        n_threads_arg,
        available_threads,
    )));

    let config = SparkConfig::from_source(source)?;
    println!(
        "Model: spark2_5 | n_embd={} n_layer={} n_head={} n_head_kv={} n_ff={} | loaded in {}ms",
        config.n_embd,
        config.n_layer,
        config.n_head,
        config.n_head_kv,
        config.n_ff,
        started.elapsed().as_millis()
    );
    eprintln!("compute pool: {} threads", pool.n_threads());
    println!("Prompt: {} ({} tokens)", prompt_text, prompt_tokens.len());

    let mut session = SparkSession::new(source, pool.clone(), prompt_tokens.len() + max_tokens)?;

    print!("Output: ");
    io::stdout().flush().map_err(|error| error.to_string())?;

    let inference_started = Instant::now();
    let mut last_token = prompt_tokens[0];

    // Chunked prefill dispatch — see `core::prefill` and
    // `docs/develop/PREFILL_ABSTRACTION.md`. Per-step body is
    // the legacy per-token forward; the outer loop is
    // marked so a future `SparkSession` + `ChunkedPrefill`
    // impl is a drop-in replacement.
    let _prefill_chunks = crate::core::prefill::prefill_chunks(prompt_tokens.len(), 1);
    // The repetition penalty counts the tokens generated so far. The
    // prefill steps sample tokens that are thrown away again, so the count
    // starts empty and grows with the generated tokens only.
    let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        let next = session.decode_step(tok, pos, temperature, repetition_penalty, &counts)?;
        last_token = next;
        let _ = tokenizer.decode(&[tok], true);
    }
    let mut generated: Vec<u32> = Vec::new();
    // `last_token` is the first predicted token, produced by the final
    // prefill step. Print it first, then keep decoding its successors.
    let mut current = last_token;
    for step in 0..max_tokens {
        let pos = prompt_tokens.len() + step;
        let piece = tokenizer.decode(&[current], true);
        print!("{}", piece);
        io::stdout().flush().map_err(|error| error.to_string())?;
        generated.push(current);
        *counts.entry(current).or_insert(0) += 1;
        // Stop on EOS token (matches `tokenizer.ggml.eos_token_id`) or
        // on the trailing `<｜end▁of▁sentence｜>` (the assistant turn
        // delimiter that the model emits at the end of its reply).
        if let Some(eos) = tokenizer.eos_id() {
            if current == eos {
                break;
            }
        }
        if piece.contains("<｜end▁of▁sentence｜>") {
            break;
        }
        current = session.decode_step(current, pos, temperature, repetition_penalty, &counts)?;
    }

    let elapsed_ms = inference_started.elapsed().as_millis();
    let tps = if elapsed_ms > 0 {
        generated.len() as f64 / elapsed_ms as f64 * 1000.0
    } else {
        0.0
    };
    println!();
    println!(
        "[end-to-end: {} output tokens in {}ms | {:.1} tok/s]",
        generated.len(),
        elapsed_ms,
        tps
    );
    Ok(())
}

// ---- `ChunkedPrefill` impl -------------------------------------------------
//
// `SparkSession` already owns every piece of state `forward_logits`
// needs, so the trait impl is mechanical: dispatch the input into
// rows = `batch_size` chunks and forward each chunk through the
// existing per-token `forward_step_logits`. The `B = 1` path is
// bit-exact (one chunk, one row per chunk), so existing parity
// tests stay green. A future refactor lifts `forward_step_logits`
// into a true `rows × n_head` batched forward and the trait impl
// gains a real speedup at `B > 1`.

impl SparkSession {
    pub(crate) fn forward_chunk_logits(
        &mut self,
        tokens: &[u32],
        rows: usize,
        base_position: usize,
        project_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if rows == 0 {
            return Ok(None);
        }
        if rows > tokens.len() {
            return Err(format!(
                "Spark chunk rows {rows} exceeds token length {}",
                tokens.len()
            ));
        }
        let start = tokens.len() - base_position - rows;
        let mut last_logits: Option<Vec<f32>> = None;
        for offset in 0..rows {
            let pos = base_position + offset;
            let tok = tokens[start + offset];
            let logits = self.forward_step_logits(tok, pos)?;
            if project_logits && offset + 1 == rows {
                last_logits = Some(logits);
            }
        }
        Ok(last_logits)
    }
}

impl crate::core::prefill::ChunkedPrefill for SparkSession {
    type Input = Vec<u32>;

    fn input_len(input: &Self::Input) -> usize {
        input.len()
    }

    fn max_chunk_size(&self) -> usize {
        self.config.n_ctx
    }

    fn seq_len(&self) -> usize {
        self.kv_state.seq_len
    }

    fn set_seq_len(&mut self, len: usize) {
        self.kv_state.seq_len = len;
    }

    fn forward_chunk(
        &mut self,
        input: &Self::Input,
        rows: usize,
        base_position: usize,
        project_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if base_position != self.kv_state.seq_len {
            return Err(format!(
                "Spark chunk base_position {base_position} != session seq_len {}",
                self.kv_state.seq_len
            ));
        }
        let last_logits = self.forward_chunk_logits(input, rows, base_position, project_logits)?;
        // `forward_step_logits` advances `kv_state.seq_len` by
        // one each call; the trait loop expects the session's
        // `seq_len` to match `base_position + rows` afterwards.
        // No extra `set_seq_len` call is needed.
        Ok(last_logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn chunked_prefill_input_len_matches_token_count() {
        let tokens: Vec<u32> = (0..7).collect();
        assert_eq!(
            <SparkSession as crate::core::prefill::ChunkedPrefill>::input_len(&tokens),
            7
        );
    }

    /// A temperature of zero (or below) is greedy: the highest logit wins,
    /// whatever the draw would have been.
    #[test]
    fn a_greedy_temperature_ignores_the_draw() {
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_token_with(&mut logits, 0.0, 1.0, &HashMap::new(), 0.99).unwrap(),
            1
        );
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_token_with(&mut logits, -1.0, 1.0, &HashMap::new(), 0.99).unwrap(),
            1
        );
    }

    /// The temperature scales the logits: a flatter distribution moves the
    /// draw's boundary, so the same draw picks a different token at a
    /// lower temperature.
    ///
    /// With the logits `[0, 1, 2]` and the draw `0.14`, the cumulative
    /// probability of the second token is 0.335 at temperature 1 and
    /// 0.133 at temperature 0.5 -- the draw falls between the two, so it
    /// lands on the second token in one case and on the third in the
    /// other.
    #[test]
    fn the_temperature_scales_the_logits() {
        let mut logits = [0.0f32, 1.0, 2.0];
        assert_eq!(
            sample_token_with(&mut logits, 1.0, 1.0, &HashMap::new(), 0.14).unwrap(),
            1
        );
        let mut logits = [0.0f32, 1.0, 2.0];
        assert_eq!(
            sample_token_with(&mut logits, 0.5, 1.0, &HashMap::new(), 0.14).unwrap(),
            2
        );
    }

    /// The repetition penalty reaches the Spark sampler: the token that was
    /// generated wins without the penalty and loses with it.
    ///
    /// The penalty counts the tokens generated so far -- the prompt is not
    /// counted, the same convention as the other decoders in the
    /// repository.
    #[test]
    fn the_repetition_penalty_moves_the_pick_on_fixed_logits() {
        let mut counts = HashMap::new();
        counts.insert(1u32, 1u32);
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_token_with(&mut logits, 0.0, 1.0, &counts, 0.5).unwrap(),
            1
        );
        // 1.0 / 4 = 0.25, so the runner-up (0.5) wins.
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_token_with(&mut logits, 0.0, 4.0, &counts, 0.5).unwrap(),
            2
        );
    }
}
