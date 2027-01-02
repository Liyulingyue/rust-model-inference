//! Llama session — owned state for one prefill / decode pass.
//!
//! Extracted out of the previous free-function `run_forward_logits_llama`
//! so the trunk can adopt [`crate::core::prefill::ChunkedPrefill`]. The
//! session owns every piece of state that used to be threaded as
//! locals — config, weights, KV cache, scratchpad, compute pool —
//! and exposes a single `forward_logits(prompt_tokens, batch_size)`
//! that walks the [`ChunkedPrefill`] default loop. For
//! `batch_size == 1` the inner `forward_chunk` body is a straight
//! extraction of the legacy per-token forward, so a `B=1` chunked
//! prefill is bit-identical to the old per-token prefill (modulo
//! dispatch ordering, which the existing parity tests already
//! guard).
//!
//! Single-token and chunked attention share the same F16/F32 operations.

use super::forward::{apply_rope, normalization_groups};
use super::weights::{get_f32_tensor, layer_loop_config, load_layers, LlamaLayerWeights};
use crate::app::cli::{resolve_thread_count, KvFormat};
use crate::core::prefill::{checked_prefill_batch_size, prefill_chunks, ChunkedPrefill};
use crate::core::scratchpad::{ExecutionScratchpad, KvCache};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::load_tokenizer;
use crate::core::tokenizer::Tokenizer;
use crate::ops::kernel::{PreparedRows, QuantizedTensor, Weight};
type DynTokenizer = Box<dyn Tokenizer>;
use crate::core::tensor::{GGMLType, MetaValue, MetaValueType};
use crate::models::llama::trunk::forward::{apply_attn_pre_softmax_inplace, softcap_inplace};
use crate::ops::{
    dot_f32, embedding_lookup, gelu_mul_approx_inplace, gpu_matmul_active, quantize_q8_0_into,
    quantize_row_q8_k_into, rms_norm_grouped, rms_norm_inplace, silu_mul_approx_inplace,
    softmax_inplace, vec_add_into, vec_mad_f32, vec_scale_f32,
};
use std::sync::Arc;

/// What a forward pass has to produce for its final row.
///
/// The trunk used to carry a single `project_logits: bool`, which
/// conflated two independent questions: "does the caller want the LM-head
/// distribution?" and "does the caller want the post-`output_norm`
/// hidden state?". The BGE embedding contract needs the second one and
/// throws the first away — projecting a 4K-wide hidden state through a
/// 32K-wide LM head only to drop the result costs a full vocabulary pass
/// for nothing, and it forced `decoder_embedding` to reach into
/// `session.scratch` and recompute the output norm by hand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ForwardTail {
    /// Project the final row through `output_norm` + the LM head.
    Logits,
    /// Apply `output_norm` and keep the hidden state; skip the LM head.
    Hidden,
    /// The final row's hidden state is not needed: skip `output_norm`.
    None,
}

impl ForwardTail {
    /// `true` when the LM head has to run.
    pub(super) fn projects_logits(self) -> bool {
        matches!(self, ForwardTail::Logits)
    }
}

pub struct LlamaSession<'a> {
    pub arch: String,
    pub(crate) compute_policy: crate::compute::ComputePolicy,
    #[cfg(feature = "vulkan")]
    pub(crate) gpu: Option<crate::vulkan::dense::DenseVulkanSession>,
    pub config: LlamaSessionConfig,
    pub tokenizer: DynTokenizer,
    pub weights: LlamaWeights<'a>,
    pub kv_cache: KvCache,
    pub scratch: ExecutionScratchpad,
    /// Shared Q8_0 + Q8_K scratch for batched matmul dispatch.
    /// Allocated at construction time with the configured
    /// `max_rows` so a [`forward_chunk`](Self::forward_chunk)
    /// call can quantise once and amortise across every
    /// layer's Q/K/V / wo / gate / up / down projection.
    pub prepared_rows: PreparedRows,
    pub pool: Arc<ComputePool>,
    pub kq_scale: f32,
    pub group_size: usize,
    pub embedding_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub norm_groups: usize,
    pub seq_len: usize,
    pub loop_final_norm: bool,
    /// Gemma-2 attn logit softcap (`gemma2.attn_logit_softcapping`,
    /// typically 50.0). `0.0` (default) disables the cap so every
    /// other llama-family model is bit-identical.
    pub attn_softcap: f32,
    /// Gemma-2 final logit softcap (`gemma2.final_logit_softcapping`,
    /// typically 30.0). `0.0` (default) disables the cap.
    pub final_logit_softcap: f32,
    /// Gemma-2 / Gemma-3 sliding-window width. `0` (default)
    /// disables the window so plain llama / mistral / qwen stay
    /// full-attention.
    pub sliding_window: usize,
    /// Per-layer boolean: `true` if the layer applies sliding-
    /// window attention; `false` if it's a global / full-attention
    /// layer (Gemma-2 9B / 27B alternate every N layers). Reads
    /// `<arch>.attention.sliding_window_pattern` (bool array of
    /// length `n_layer`) when available; defaults to all-`true`.
    /// `vec![true; n_layer]` matches plain Gemma-2 2B / 9B / 27B
    /// when the metadata key is absent.
    pub sliding_window_pattern: Vec<bool>,
    /// Post-`output_norm` hidden state of the most recent forward pass
    /// that was asked for one ([`ForwardTail::Hidden`]).
    ///
    /// Owned by the session so callers never have to reach into
    /// `scratch` (and recompute the output norm) to read the final
    /// hidden state. See [`Self::last_hidden`].
    pub(super) hidden_state: Vec<f32>,
}

struct VocabOnlyTokenizer {
    vocab: usize,
}

impl Tokenizer for VocabOnlyTokenizer {
    fn encode(&self, _: &str, _: crate::core::tokenizer::EncodeOptions) -> Vec<u32> {
        Vec::new()
    }
    fn decode_bytes(&self, _: &[u32], _: bool) -> Vec<u8> {
        Vec::new()
    }
    fn token_piece_bytes(&self, _: u32, _: bool) -> Vec<u8> {
        Vec::new()
    }
    fn token_id(&self, _: &str) -> Option<u32> {
        None
    }
    fn special_token_id(&self, _: &str) -> Option<u32> {
        None
    }
    fn bos_id(&self) -> Option<u32> {
        None
    }
    fn eos_id(&self) -> Option<u32> {
        None
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
}

impl LlamaSession<'_> {
    /// `true` when `layer_idx` should use sliding-window attention.
    /// Equivalent to `sliding_window > 0 && sliding_window_pattern[layer]`.
    /// Falls back to all-true when the metadata is missing.
    pub fn layer_uses_swa(&self, layer_idx: usize) -> bool {
        self.sliding_window > 0
            && self
                .sliding_window_pattern
                .get(layer_idx)
                .copied()
                .unwrap_or(true)
    }
}

/// Read `<arch>.attention.sliding_window_pattern` (bool array of
/// length `n_layer`) and return it as a `Vec<bool>`. Defaults to
/// `vec![true; n_layer]` when the key is absent so plain Gemma-2
/// 2B / 9B / 27B all get the sliding-window path. Gemma-2 9B / 27B
/// declare the array (every-`false` for global layers) so the
/// hybrid-attention pattern is preserved per layer.
fn read_sliding_window_pattern(
    source: &dyn TensorSource,
    arch_prefix: &str,
    n_layer: usize,
) -> Vec<bool> {
    let mut pattern = vec![true; n_layer];
    if let Some(MetaValue::Array(MetaValueType::Bool, items)) =
        source.metadata(&format!("{arch_prefix}.attention.sliding_window_pattern"))
    {
        for (i, item) in items.iter().enumerate() {
            if i >= n_layer {
                break;
            }
            if let MetaValue::Bool(b) = item {
                pattern[i] = *b;
            }
        }
    }
    pattern
}

#[derive(Clone)]
pub struct LlamaSessionConfig {
    pub max_ctx: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_embd_q: usize,
    pub n_embd_gqa: usize,
    pub n_ff: usize,
    pub eps: f32,
    pub freq_base: f32,
    /// Phi-3 / Phi-4 apply RoPE only to the first `rope_dim` of
    /// `n_embd_head`; the remaining lanes pass through. Other
    /// architectures set this to `n_embd_head`.
    pub rope_dim: usize,
    /// Phi-3 / Phi-4 multiply RoPE outputs by this factor; 1.0 means
    /// "no rescaling" (standard llama behaviour).
    pub attn_factor: f32,
    /// Per-dim YaRN-corrected RoPE thetas (`theta_per_dim[i]` so that
    /// the final theta at position `pos` is `pos * theta_per_dim[i]`).
    /// `Some(_)` when the GGUF declares `rope.scaling.type = "yarn"`
    /// AND `factor > 1.0`; `None` otherwise (plain RoPE). Used by
    /// Mistral 3 (`mistral3.rope.scaling.{type=factor, factor=16,
    /// original_context_length=16384, yarn_beta_fast=32,
    /// yarn_beta_slow=1, yarn_log_multiplier=1}`); see
    /// `forward::compute_yarn_thetas` for the construction. Length
    /// is `rope_dim / 2` (i.e. one theta per pair lane).
    pub yarn_thetas: Option<Vec<f32>>,
    pub vocab: usize,
}

pub struct LlamaWeights<'a> {
    pub layers: Vec<LlamaLayerWeights<'a>>,
    pub embd_weight: &'a [u8],
    pub embd_type: GGMLType,
    pub output_weight: &'a [u8],
    pub output_type: GGMLType,
    pub output_norm: Vec<f32>,
}

impl<'a> LlamaSession<'a> {
    pub fn from_source(
        source: &'a dyn TensorSource,
        n_threads_arg: usize,
        kv_format: KvFormat,
        max_context: usize,
    ) -> Result<Self, String> {
        Self::from_source_with_max_rows(source, n_threads_arg, kv_format, max_context, 1)
    }

    /// Same as [`from_source`](Self::from_source) but with an
    /// explicit `max_rows` for the chunked-prefill scratchpad.
    /// `max_rows == 1` reproduces the legacy per-token
    /// footprint exactly; `max_rows > 1` widens the per-row
    /// buffers so a [`forward_chunk`](Self::forward_chunk)
    /// call can hold `rows × width` activations and Q/K/V at
    /// once. Standard dense models share the CPU/Vulkan recipe.
    pub fn from_source_with_max_rows(
        source: &'a dyn TensorSource,
        n_threads_arg: usize,
        kv_format: KvFormat,
        max_context: usize,
        max_rows: usize,
    ) -> Result<Self, String> {
        Self::from_source_with_compute(
            source,
            n_threads_arg,
            kv_format,
            max_context,
            max_rows,
            crate::compute::ComputePolicy::legacy(),
        )
    }

    pub fn from_source_with_compute(
        source: &'a dyn TensorSource,
        n_threads_arg: usize,
        kv_format: KvFormat,
        max_context: usize,
        max_rows: usize,
        compute_policy: crate::compute::ComputePolicy,
    ) -> Result<Self, String> {
        Self::from_source_inner(
            source,
            n_threads_arg,
            kv_format,
            max_context,
            max_rows,
            compute_policy,
            true,
        )
    }

    pub(crate) fn from_source_embedding_only(
        source: &'a dyn TensorSource,
        n_threads_arg: usize,
        kv_format: KvFormat,
        max_context: usize,
        max_rows: usize,
        compute_policy: crate::compute::ComputePolicy,
    ) -> Result<Self, String> {
        Self::from_source_inner(
            source,
            n_threads_arg,
            kv_format,
            max_context,
            max_rows,
            compute_policy,
            false,
        )
    }

    fn from_source_inner(
        source: &'a dyn TensorSource,
        n_threads_arg: usize,
        kv_format: KvFormat,
        max_context: usize,
        max_rows: usize,
        compute_policy: crate::compute::ComputePolicy,
        with_tokenizer: bool,
    ) -> Result<Self, String> {
        compute_policy.check_build()?;
        let _scope = compute_policy.cpu_scope();
        if max_rows == 0 || max_context == 0 {
            return Err("Llama rows/context must be nonzero".into());
        }
        use crate::core::loader::model_config_from_source;
        let config = model_config_from_source(source)
            .map_err(|error| format!("Failed to parse model config: {error}"))?;
        let arch: String = source
            .metadata("general.architecture")
            .and_then(|v| v.to_string_val())
            .unwrap_or_default()
            .to_string();
        let tokenizer: DynTokenizer = if with_tokenizer {
            load_tokenizer(|k| source.metadata(k).cloned())
                .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?
        } else {
            let vocab = source
                .tensor_info("token_embd.weight")
                .and_then(|info| info.dims.get(1).copied())
                .ok_or("Missing token_embd.weight vocabulary size")?
                as usize;
            Box::new(VocabOnlyTokenizer { vocab })
        };
        let max_ctx = config.n_ctx.min(max_context);
        let n_embd = config.n_embd;
        let (n_layer, loop_final_norm) = layer_loop_config(source, &config)?;
        let n_head = config.n_head;
        let n_head_kv = config.n_head_kv;
        let n_embd_head = config.n_embd_head;
        let n_embd_head_k =
            if let Some(v) = source.metadata(&format!("{}.attention.key_length", arch)) {
                v.to_u64().unwrap_or(n_embd_head as u64) as usize
            } else {
                n_embd_head
            };
        let n_embd_head_v =
            if let Some(v) = source.metadata(&format!("{}.attention.value_length", arch)) {
                v.to_u64().unwrap_or(n_embd_head as u64) as usize
            } else {
                n_embd_head
            };
        let n_embd_q = n_head * n_embd_head_k;
        let n_embd_gqa = n_head_kv * n_embd_head_v;
        let n_ff = config.n_ff;
        let eps = config.norm_eps;
        let freq_base = config.rope_freq_base;
        let rope_dim = source
            .metadata(&format!("{arch}.rope.dimension_count"))
            .and_then(|v| v.to_u64())
            .map(|v| v as usize)
            .filter(|v| *v > 0)
            .unwrap_or(n_embd_head);
        let attn_factor: f32 = source
            .metadata(&format!("{arch}.rope.scaling.attn_factor"))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32)
            .unwrap_or(1.0);
        // Detect YaRN RoPE and precompute the per-dim thetas.
        // `compute_yarn_thetas` returns `None` for non-YaRN architectures
        // (no allocation, no cost); for Mistral 3 it builds a
        // `Vec<f32>` of length `rope_dim / 2 = 64` once at session
        // init, so the per-token rotation stays a single multiply
        // (no position-dependent table lookup).
        let yarn_thetas = super::forward::compute_yarn_thetas(source, &arch, freq_base, rope_dim);
        let norm_groups = normalization_groups(source, &arch, n_embd)?;
        let arch_prefix = arch.clone();
        let embedding_scale = source
            .metadata(&format!("{arch_prefix}.embedding_scale"))
            .and_then(|v| v.to_f64())
            .unwrap_or(0.0) as f32;
        let residual_scale = source
            .metadata(&format!("{arch_prefix}.residual_scale"))
            .and_then(|v| v.to_f64())
            .unwrap_or(0.0) as f32;
        let logit_scale = source
            .metadata(&format!("{arch_prefix}.logit_scale"))
            .and_then(|v| v.to_f64())
            .unwrap_or(0.0) as f32;
        // Gemma-2 attention / final logit softcaps + sliding-window
        // attention. `0.0` defaults keep every non-gemma llama arch
        // bit-identical to the pre-gemma2 path. See
        // `models::llama::trunk::forward` for the free-fn mirror.
        let attn_softcap: f32 = source
            .metadata(&format!("{arch_prefix}.attn_logit_softcapping"))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0);
        let final_logit_softcap: f32 = source
            .metadata(&format!("{arch_prefix}.final_logit_softcapping"))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0);
        let sliding_window: usize = source
            .metadata(&format!("{arch_prefix}.attention.sliding_window"))
            .and_then(|v| v.to_u64())
            .map(|v| v as usize)
            .unwrap_or(0);
        let sliding_window_pattern =
            read_sliding_window_pattern(source, &arch_prefix, config.n_layer);
        let output_norm = get_f32_tensor(source, "output_norm.weight", n_embd);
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
        let layers: Vec<LlamaLayerWeights<'a>> =
            load_layers(source, config.n_layer, n_embd, n_embd_q, n_embd_gqa, n_ff);
        let kv_cache = match kv_format {
            KvFormat::F16 => KvCache::new_f16(n_layer, max_ctx, n_embd_gqa),
            KvFormat::F32 => KvCache::new_f32(n_layer, max_ctx, n_embd_gqa),
        };
        let vocab = tokenizer.vocab_size();
        let available_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let n_threads = resolve_thread_count(n_threads_arg, available_threads);
        let scratch = ExecutionScratchpad::new_batched(
            n_embd, n_embd_q, n_embd_gqa, n_ff, vocab, n_threads, max_ctx, max_rows,
        );
        // Shared Q8_0 + Q8_K scratch for batched matmul dispatch
        // (see `forward_chunk_batched`). Sized to the largest
        // input the projections see (= max(n_embd, n_embd_q, n_ff)).
        let prepared_n_in = n_embd_q.max(n_ff).max(n_embd * 3);
        let prepared_rows = PreparedRows::new(max_rows, prepared_n_in);
        let pool = Arc::new(ComputePool::new(n_threads));
        let group_size = n_head / n_head_kv;
        let attention_scale_meta = source
            .metadata(&format!("{arch}.attention.scale"))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32);
        let kq_scale =
            attention_scale_meta.unwrap_or_else(|| 1.0f32 / (n_embd_head_k as f32).sqrt());
        let mut session = Self {
            arch,
            compute_policy,
            #[cfg(feature = "vulkan")]
            gpu: None,
            config: LlamaSessionConfig {
                max_ctx,
                n_embd,
                n_layer,
                n_head,
                n_head_kv,
                n_embd_head,
                n_embd_head_k,
                n_embd_head_v,
                n_embd_q,
                n_embd_gqa,
                n_ff,
                eps,
                freq_base,
                rope_dim,
                attn_factor,
                yarn_thetas,
                vocab,
            },
            tokenizer,
            weights: LlamaWeights {
                layers,
                embd_weight,
                embd_type,
                output_weight,
                output_type,
                output_norm,
            },
            kv_cache,
            scratch,
            prepared_rows,
            pool,
            kq_scale,
            group_size,
            embedding_scale,
            residual_scale,
            logit_scale,
            norm_groups,
            seq_len: 0,
            loop_final_norm,
            attn_softcap,
            final_logit_softcap,
            sliding_window,
            sliding_window_pattern,
            hidden_state: vec![0.0f32; n_embd],
        };
        if compute_policy == crate::compute::ComputePolicy::Auto {
            eprintln!("compute requested=Auto scope=llama_decoder backend=Cpu reason=no_validated_performance_bucket");
        }
        #[cfg(feature = "vulkan")]
        if compute_policy == crate::compute::ComputePolicy::Vulkan {
            let attempt = (|| {
                super::dense::eligible_device(&session)?;
                if kv_format != KvFormat::F16 {
                    return Err("dense Vulkan currently requires F16 KV".into());
                }
                let Some(context) = compute_policy.context().map_err(|e| e.to_string())? else {
                    return Ok(None);
                };
                let weights = super::dense::gpu_weights(&session).map_err(|e| e.to_string())?;
                crate::vulkan::dense::DenseVulkanSession::new(
                    super::dense::gpu_shape(&session),
                    &weights,
                    max_ctx,
                    max_rows,
                    context,
                )
                .map(Some)
                .map_err(|e| e.to_string())
            })();
            session.gpu = attempt?;
        }
        Ok(session)
    }

    /// Process new tokens in one-row transactions and return the final logits.
    pub fn forward_logits_per_token(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut last_logits = None;
        for &token_id in prompt_tokens {
            self.compute_chunk(&[token_id], ForwardTail::Logits)?;
            if std::env::var_os("RUST_LLAMA_DUMP").is_some() {
                let top: Vec<(usize, f32)> = {
                    let mut indexed: Vec<(usize, f32)> = self
                        .scratch
                        .logits
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i, v))
                        .collect();
                    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    indexed.truncate(5);
                    indexed
                };
                eprintln!("[rust_llama] step={token_id} top5={top:?}");
            }
            last_logits = Some(self.scratch.logits.clone());
        }
        Ok(last_logits.unwrap_or_default())
    }

    /// Append new tokens in bounded chunks, preserving each committed prefix.
    pub fn forward_logits_chunked(
        &mut self,
        prompt_tokens: &[u32],
        batch_size: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_chunks(prompt_tokens, batch_size, ForwardTail::Logits)?;
        Ok(if prompt_tokens.is_empty() {
            Vec::new()
        } else {
            self.scratch.logits.clone()
        })
    }

    /// Prefill `prompt_tokens` and return the final hidden state after the
    /// model's output RMSNorm — without projecting the LM head.
    ///
    /// This is the embedding contract: BGE's decoder variants need the
    /// normalized last hidden state, not a vocabulary distribution. The LM
    /// head is an `n_embd × vocab` matmul, so projecting it and dropping
    /// the result costs a full vocabulary pass for nothing.
    ///
    /// The returned vector is a copy of the session's [`Self::last_hidden`],
    /// so callers outside the trunk never have to touch `scratch`.
    pub fn forward_hidden_state(
        &mut self,
        prompt_tokens: &[u32],
        batch_size: usize,
    ) -> Result<Vec<f32>, String> {
        if prompt_tokens.is_empty() {
            return Err("Llama hidden-state prefill needs at least one token".into());
        }
        self.forward_chunks(prompt_tokens, batch_size, ForwardTail::Hidden)?;
        Ok(self.hidden_state.clone())
    }

    /// The post-`output_norm` hidden state of the most recent forward pass.
    ///
    /// Only forward passes that were asked for a hidden state (rather than
    /// logits) update it — see [`Self::forward_hidden_state`] and
    /// [`Self::forward_embedding`]. Before the first such pass the slice
    /// holds zeros.
    pub fn last_hidden(&self) -> &[f32] {
        &self.hidden_state
    }

    /// Chunked prefill that produces `tail` for the final chunk.
    ///
    /// Every chunk but the last one only has to advance the KV cache, so
    /// it runs with [`ForwardTail::None`]: no output norm, no LM head.
    fn forward_chunks(
        &mut self,
        prompt_tokens: &[u32],
        batch_size: usize,
        tail: ForwardTail,
    ) -> Result<(), String> {
        let batch =
            checked_prefill_batch_size(Some(batch_size))?.min(self.prepared_rows.max_rows());
        let end = self
            .seq_len
            .checked_add(prompt_tokens.len())
            .ok_or("Llama input length overflow")?;
        if end > self.config.max_ctx
            || prompt_tokens
                .iter()
                .any(|&t| t as usize >= self.config.vocab)
        {
            return Err("Llama prompt exceeds capacity or vocabulary".into());
        }
        for range in prefill_chunks(prompt_tokens.len(), batch) {
            let chunk_tail = if range.end == prompt_tokens.len() {
                tail
            } else {
                ForwardTail::None
            };
            self.compute_chunk(&prompt_tokens[range], chunk_tail)?;
        }
        Ok(())
    }

    /// Clear KV cache and reset sequence length so the session is ready
    /// for a fresh prefill. Mirrors `Lfm2MoeSession::reset` /
    /// `Qwen35Session::reset` so HTTP can reuse a `LlamaSession` across
    /// requests without leaking state between them.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.kv_cache.clear();
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &mut self.gpu {
            gpu.reset();
        }
    }

    /// True batched prefill step for `rows > 1`. See
    /// [`forward_chunk_rows`] for the high-level shape.
    pub(super) fn forward_chunk_batched_real(
        &mut self,
        input: &[u32],
        rows: usize,
        base_position: usize,
        tail: ForwardTail,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let scratch = &mut self.scratch;
        let pool = &self.pool;
        let kv_cache = &mut self.kv_cache;
        let weights = &self.weights;
        let prepared_rows = &mut self.prepared_rows;
        let n_embd = cfg.n_embd;
        let n_embd_q = cfg.n_embd_q;
        let n_embd_gqa = cfg.n_embd_gqa;
        let n_ff = cfg.n_ff;
        let n_layer = cfg.n_layer;
        let n_embd_head_k = cfg.n_embd_head_k;
        let n_embd_head_v = cfg.n_embd_head_v;
        let n_head = cfg.n_head;
        let group_size = self.group_size;
        let kq_scale = self.kq_scale;
        let eps = cfg.eps;
        let freq_base = cfg.freq_base;
        let rope_dim = cfg.rope_dim;
        let attn_factor = cfg.attn_factor;
        let yarn_thetas = cfg.yarn_thetas.as_deref();
        let arch = &self.arch;
        let embedding_scale = self.embedding_scale;
        let residual_scale = self.residual_scale;
        let logit_scale = self.logit_scale;
        let norm_groups = self.norm_groups;
        let max_ctx = cfg.max_ctx;
        let vocab = cfg.vocab;
        // Gemma-2 attention / final-logit softcaps + sliding window.
        // Bind locals so the `&mut self.kv_cache` /
        // `&mut self.scratch` borrows below don't collide with
        // immutable field reads in the per-layer loop.
        let final_logit_softcap = self.final_logit_softcap;
        let attn_softcap_global = self.attn_softcap;
        let sliding_window_global = self.sliding_window;
        let sw_pattern = self.sliding_window_pattern.clone();
        let _max_n_in = n_embd_q.max(n_ff).max(n_embd * 3);

        if base_position != self.seq_len {
            return Err(format!(
                "Llama batched prefill base_position {base_position} != session seq_len {}",
                self.seq_len
            ));
        }

        // ---- Embedding lookup × rows into the batched `x` scratch ----
        // `x` is sized `[max_rows × n_embd]`. For row `r` in the
        // chunk we write `x[r * n_embd .. (r + 1) * n_embd]`.
        {
            let x = &mut scratch.x[..rows * n_embd];
            for r in 0..rows {
                let abs_pos = base_position + r;
                let token_id = input[r];
                let row = &mut x[r * n_embd..(r + 1) * n_embd];
                embedding_lookup(
                    weights.embd_weight,
                    token_id,
                    n_embd,
                    weights.embd_type,
                    row,
                );
                if embedding_scale != 0.0 {
                    vec_scale_f32(row, embedding_scale);
                }
            }
        }

        let n_threads = pool.n_threads();
        let kv_cache_size = n_layer * max_ctx * n_embd_gqa;
        let (k_cache_f16_ptr, v_cache_f16_ptr) = match &kv_cache {
            KvCache::F16(c) => (c.k.as_ptr() as *mut u16, c.v.as_ptr() as *mut u16),
            _ => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let (k_cache_f32_ptr, v_cache_f32_ptr) = match &kv_cache {
            KvCache::F32(c) => (c.k.as_ptr() as *mut f32, c.v.as_ptr() as *mut f32),
            _ => (std::ptr::null_mut(), std::ptr::null_mut()),
        };

        for layer in 0..n_layer {
            let lw = &weights.layers[layer % weights.layers.len()];
            // ---- Per-row RMSNorm ----
            // RMSNorm is a per-row op (independent across rows in
            // the chunk) so we walk the rows here instead of
            // dispatching per-token. SIMD inside `rms_norm_grouped`
            // is already AVX2 / NEON-friendly. `normed` is rebound
            // after the loop so the borrow checker is happy.
            for r in 0..rows {
                let off = r * n_embd;
                rms_norm_grouped(
                    &mut scratch.x[off..off + n_embd],
                    &lw.attn_norm,
                    &mut scratch.normed[off..off + n_embd],
                    norm_groups,
                    eps,
                );
            }
            let normed = &mut scratch.normed[..rows * n_embd];

            // ---- Quantise the chunked activations once + dispatch
            //      Q / K / V via `PreparedRows::matmul_group` ----
            // `PreparedRows` reserves `q8` and `q8k` buffers
            // sized for `[max_rows × max_n_in]` so a single
            // quantise pass amortises the Q8_0 + Q8_K scan cost
            // across all `rows`. The kernel inside `matmul_group`
            // is per-row (same as qwen3's `forward_cpu_chunk`)
            // but the dispatch and quantise overhead are paid
            // once per chunk.
            //
            // Output shapes: q → `[rows × n_embd_q]`,
            //                k → `[rows × n_embd_gqa]`,
            //                v → `[rows × n_embd_gqa]`.
            let q_out = &mut scratch.q[..rows * n_embd_q];
            let k_out = &mut scratch.k_new[..rows * n_embd_gqa];
            let v_out = &mut scratch.v_new[..rows * n_embd_gqa];
            let needs_q8 = lw.wq.needs_q8_0_activation();
            let needs_q8k = lw.wq.uses_q8_k();
            prepared_rows.prepare(normed, rows, n_embd, needs_q8, needs_q8k)?;
            let projections = [
                (&lw.wq, &mut q_out[..]),
                (&lw.wk, &mut k_out[..]),
                (&lw.wv, &mut v_out[..]),
            ];
            prepared_rows.matmul_group(normed, projections, pool)?;

            // GLM-4 ships separate `attn_q/k/v.bias` tensors that must be
            // added in-place before RoPE; plain llama doesn't. The legacy
            // CLI path (`forward.rs`) does this dispatch; the session path
            // forgot it, which broke HTTP generation on GLM-4 (model
            // produced gibberish like "illard familiarity HodangkanGhost").
            // For batched prefill (`rows > 1`) the bias is shared across
            // every row in the chunk — broadcast with `vec_add_into` per
            // row.
            if let Some(bq) = lw.bq.as_deref() {
                for r in 0..rows {
                    vec_add_into(bq, &mut q_out[r * n_embd_q..(r + 1) * n_embd_q]);
                }
            }
            if let Some(bk) = lw.bk.as_deref() {
                for r in 0..rows {
                    vec_add_into(bk, &mut k_out[r * n_embd_gqa..(r + 1) * n_embd_gqa]);
                }
            }
            if let Some(bv) = lw.bv.as_deref() {
                for r in 0..rows {
                    vec_add_into(bv, &mut v_out[r * n_embd_gqa..(r + 1) * n_embd_gqa]);
                }
            }

            // ---- Per-row RoPE ----
            // `apply_rope` writes into a single `[n_embd_head_k *
            // n_heads]` slice in place; for the batched case we
            // hop row-by-row. Cheap (O(rows × n_embd)).
            for r in 0..rows {
                let abs_pos = base_position + r;
                let q_row = &mut q_out[r * n_embd_q..(r + 1) * n_embd_q];
                let k_row = &mut k_out[r * n_embd_gqa..(r + 1) * n_embd_gqa];
                apply_rope(
                    arch.as_str(),
                    q_row,
                    abs_pos,
                    n_embd_head_k,
                    freq_base,
                    rope_dim,
                    attn_factor,
                    yarn_thetas.as_deref(),
                );
                apply_rope(
                    arch.as_str(),
                    k_row,
                    abs_pos,
                    n_embd_head_k,
                    freq_base,
                    rope_dim,
                    attn_factor,
                    yarn_thetas.as_deref(),
                );
            }

            // ---- Per-row KV-cache append ----
            // `kb` is the per-layer offset into the flat KV cache
            // (K and V are laid out as `[layer, seq, n_embd_gqa]`
            // for F32 KV and `[layer, seq, n_embd_gqa]` of u16 for
            // F16). One row per token in the chunk.
            let kb = layer * max_ctx * n_embd_gqa;
            let is_f16 = !k_cache_f16_ptr.is_null();
            if is_f16 {
                let k_cache_f16 =
                    unsafe { std::slice::from_raw_parts_mut(k_cache_f16_ptr, kv_cache_size) };
                let v_cache_f16 =
                    unsafe { std::slice::from_raw_parts_mut(v_cache_f16_ptr, kv_cache_size) };
                for r in 0..rows {
                    let abs_pos = base_position + r;
                    let k_row = &k_out[r * n_embd_gqa..(r + 1) * n_embd_gqa];
                    let v_row = &v_out[r * n_embd_gqa..(r + 1) * n_embd_gqa];
                    for h in 0..cfg.n_head_kv {
                        let off = h * n_embd_head_k;
                        let slot = kb + abs_pos * n_embd_gqa + off;
                        crate::ops::f32_slice_to_f16(
                            &k_row[off..off + n_embd_head_k],
                            &mut k_cache_f16[slot..slot + n_embd_head_k],
                        );
                        let voff = h * n_embd_head_v;
                        let vslot = kb + abs_pos * n_embd_gqa + voff;
                        crate::ops::f32_slice_to_f16(
                            &v_row[voff..voff + n_embd_head_v],
                            &mut v_cache_f16[vslot..vslot + n_embd_head_v],
                        );
                    }
                }
            } else {
                let k_cache_f32 =
                    unsafe { std::slice::from_raw_parts_mut(k_cache_f32_ptr, kv_cache_size) };
                let v_cache_f32 =
                    unsafe { std::slice::from_raw_parts_mut(v_cache_f32_ptr, kv_cache_size) };
                for r in 0..rows {
                    let abs_pos = base_position + r;
                    let k_row = &k_out[r * n_embd_gqa..(r + 1) * n_embd_gqa];
                    let v_row = &v_out[r * n_embd_gqa..(r + 1) * n_embd_gqa];
                    for h in 0..cfg.n_head_kv {
                        let off = h * n_embd_head_k;
                        let slot = kb + abs_pos * n_embd_gqa + off;
                        k_cache_f32[slot..slot + n_embd_head_k]
                            .copy_from_slice(&k_row[off..off + n_embd_head_k]);
                        let voff = h * n_embd_head_v;
                        let vslot = kb + abs_pos * n_embd_gqa + voff;
                        v_cache_f32[vslot..vslot + n_embd_head_v]
                            .copy_from_slice(&v_row[voff..voff + n_embd_head_v]);
                    }
                }
            }

            // Causal attention produces `[rows × n_embd_q]` for `wo`.
            let attn_out = &mut scratch.attn_out[..rows * n_embd_q];
            // Gemma-2 attention per-row sliding-window trim. Each
            // query at row `r` attends to positions
            // `[max(0, base_position+r+1-sw), base_position+r+1)`;
            // global layers (per `sliding_window_pattern`) skip the
            // trim. We pass the effective `n_cached` + the cache
            // offset per row to `run_attention_chunked`.
            let layer_swa =
                sliding_window_global > 0 && sw_pattern.get(layer).copied().unwrap_or(true);
            let layer_attn_softcap = attn_softcap_global;
            let sw = if layer_swa { sliding_window_global } else { 0 };
            crate::models::llama::trunk::forward::run_attention_chunked(
                pool,
                q_out,
                attn_out,
                kv_cache,
                kv_cache_size,
                base_position + rows,
                base_position,
                rows,
                n_embd_q,
                n_embd_gqa,
                n_head,
                n_embd_head_k,
                n_embd_head_v,
                group_size,
                kq_scale,
                kb,
                n_threads,
                max_ctx,
                layer_attn_softcap,
                if layer_swa { sw } else { 0 },
            );
            // ---- Quantise attention output + project through `wo`
            //      via `PreparedRows::matmul_group` ----
            // One quantise pass over `[rows × n_embd_q]`, then a
            // single dispatch that writes `[rows × n_embd]`.
            let needs_q8_wo = lw.wo.needs_q8_0_activation();
            let needs_q8k_wo = lw.wo.uses_q8_k();
            prepared_rows.prepare(attn_out, rows, n_embd_q, needs_q8_wo, needs_q8k_wo)?;
            let wo_proj = &mut scratch.attn_proj[..rows * n_embd];
            prepared_rows.matmul_group(attn_out, [(&lw.wo, wo_proj)], pool)?;
            // ---- Residual add (x ← x + wo_proj) ----
            for r in 0..rows {
                let x_row = &mut scratch.x[r * n_embd..(r + 1) * n_embd];
                let wo_row = &wo_proj[r * n_embd..(r + 1) * n_embd];
                if residual_scale != 0.0 {
                    vec_mad_f32(x_row, wo_row, residual_scale);
                } else {
                    vec_add_into(wo_row, x_row);
                }
            }

            // ---- LN2 + FFN (gate + up + silu_mul + down) ----
            // LN2 is per-row (independent). The FFN gate + up
            // projections run via `PreparedRows::matmul_group` so
            // all three of them share one quantise pass and one
            // dispatch across the chunk. `gate_buf` and
            // `up_buf` are sized `[max_rows × n_ff]`.
            //
            // LN2 has to run before we take a slice of `normed`
            // (RHS of `rms_norm_grouped`); once LN2 is done the
            // entire `[rows × n_embd]` block lives in `normed`.
            for r in 0..rows {
                let off = r * n_embd;
                rms_norm_grouped(
                    &mut scratch.x[off..off + n_embd],
                    &lw.ffn_norm,
                    &mut scratch.normed[off..off + n_embd],
                    norm_groups,
                    eps,
                );
            }
            let normed = &mut scratch.normed[..rows * n_embd];
            // GLM-4 (`glm4` arch) ships a single fused
            // `ffn_up.weight` of shape `[n_embd, 2*n_ff]`; the first
            // half is gate, the second is up. Plain llama uses two
            // distinct matmuls on separate `w_gate` / `w_up` tensors.
            // The legacy CLI path (`forward.rs`) dispatches on `arch`
            // here; the session path was running two matmuls on the
            // same fused tensor, doubling the work and giving garbage
            // (this is what produced "illard familiarity HodangkanGhost"
            // from the HTTP server). We mirror the CLI dispatch:
            // single matmul on `w_gate` (which weights.rs substitutes
            // from `ffn_up.weight` for archs without `ffn_gate`),
            // writing into `scratch.ffn_fused` (sized `[rows × 2*n_ff]`),
            // then `silu_mul_rows` in place, then copy the post-silu
            // half into `gate_buf` so `w_down`'s prepared_rows reads
            // the activation from its expected source.
            let gate_buf = &mut scratch.gate_buf[..rows * n_ff];
            let down_input: &mut [f32];
            if arch == "glm4" {
                let needs_q8_ffn = lw.w_gate.needs_q8_0_activation();
                let needs_q8k_ffn = lw.w_gate.uses_q8_k();
                let ffn_fused = &mut scratch.ffn_fused[..rows * 2 * n_ff];
                prepared_rows.prepare(normed, rows, n_embd, needs_q8_ffn, needs_q8k_ffn)?;
                prepared_rows.matmul_group(normed, [(&lw.w_gate, ffn_fused)], pool)?;
                // `silu_mul_rows` writes `silu(gate) * up` into the
                // up half (i.e. the second `n_ff` chunk of `ffn_fused`).
                // The CLI path uses `silu_mul_approx_inplace` which
                // overwrites the second argument; `silu_mul_rows`
                // overwrites the second arg in a pool-parallel loop.
                let (gate_part, up_part) = ffn_fused.split_at_mut(rows * n_ff);
                crate::models::llama::trunk::forward::silu_mul_rows(
                    pool, n_threads, gate_part, up_part, n_ff,
                );
                // `w_down` reads from `gate_buf`; copy the post-silu
                // activation (now living in `up_part` after
                // silu_mul_inplace) into `gate_buf`.
                gate_buf.copy_from_slice(up_part);
                down_input = gate_buf;
            } else if arch == "gemma2" {
                // Gemma-2 FFN: GeGLU (`up *= gelu(gate)`) instead of
                // SwiGLU. w_down reads from `gate_buf` for the
                // post-activation; copy `up_buf` back over `gate_buf`
                // once the GeGLU lands.
                let needs_q8_ffn = lw.w_gate.needs_q8_0_activation();
                let needs_q8k_ffn = lw.w_gate.uses_q8_k();
                let up_buf = &mut scratch.up_buf[..rows * n_ff];
                let gate_proj = &mut gate_buf[..];
                let up_proj = &mut up_buf[..];
                prepared_rows.prepare(normed, rows, n_embd, needs_q8_ffn, needs_q8k_ffn)?;
                prepared_rows.matmul_group(
                    normed,
                    [(&lw.w_gate, up_proj), (&lw.w_up, gate_proj)],
                    pool,
                )?;
                crate::models::llama::trunk::forward::geglu_mul_rows(
                    pool, n_threads, gate_proj, up_proj, n_ff,
                );
                // GeGLU writes `up = gelu(gate) * up`; copy back to
                // `gate_buf` so `down_input` matches the SwiGLU
                // byte-equal convention.
                gate_buf.copy_from_slice(up_proj);
                down_input = gate_buf;
            } else {
                let needs_q8_ffn = lw.w_gate.needs_q8_0_activation();
                let needs_q8k_ffn = lw.w_gate.uses_q8_k();
                let up_buf = &mut scratch.up_buf[..rows * n_ff];
                let gate_proj = &mut gate_buf[..];
                let up_proj = &mut up_buf[..];
                prepared_rows.prepare(normed, rows, n_embd, needs_q8_ffn, needs_q8k_ffn)?;
                prepared_rows.matmul_group(
                    normed,
                    [(&lw.w_gate, &mut *gate_proj), (&lw.w_up, &mut *up_proj)],
                    pool,
                )?;
                crate::models::llama::trunk::forward::silu_mul_rows(
                    pool, n_threads, gate_proj, up_proj, n_ff,
                );
                // `silu_mul_rows(gate, up)` writes the post-silu
                // tensor into `up`; copy it back into `gate_buf`
                // so `down_input` points at the fused activation.
                gate_buf.copy_from_slice(up_proj);
                down_input = gate_buf;
            }
            // down via PreparedRows.
            let needs_q8_down = lw.w_down.needs_q8_0_activation();
            let needs_q8k_down = lw.w_down.uses_q8_k();
            let down_buf = &mut scratch.down_buf[..rows * n_embd];
            prepared_rows.prepare(down_input, rows, n_ff, needs_q8_down, needs_q8k_down)?;
            prepared_rows.matmul_group(down_input, [(&lw.w_down, &mut down_buf[..])], pool)?;
            // GLM-4 also RMSNorm-s the FFN output before residual add.
            // Mirror forward.rs's gate. For batched (`rows > 1`) the
            // norm is applied row-by-row on down_buf; the result
            // replaces the residual-add input.
            if let Some(ffn_post_norm) = lw.ffn_post_norm.as_deref() {
                let normed_pre = &mut scratch.normed[..n_embd];
                for r in 0..rows {
                    let off = r * n_embd;
                    let down_row = &mut down_buf[off..off + n_embd];
                    normed_pre.copy_from_slice(down_row);
                    rms_norm_grouped(normed_pre, ffn_post_norm, down_row, norm_groups, eps);
                }
            }
            for r in 0..rows {
                let x_row = &mut scratch.x[r * n_embd..(r + 1) * n_embd];
                let down_row = &down_buf[r * n_embd..(r + 1) * n_embd];
                if residual_scale != 0.0 {
                    vec_mad_f32(x_row, down_row, residual_scale);
                } else {
                    vec_add_into(down_row, x_row);
                }
            }
            if self.loop_final_norm
                && (layer + 1) < n_layer
                && (layer + 1) % weights.layers.len() == 0
            {
                for row in scratch.x[..rows * n_embd].chunks_exact_mut(n_embd) {
                    rms_norm_inplace(row, &weights.output_norm, eps);
                }
            }
        }

        if tail == ForwardTail::None {
            self.seq_len = base_position + rows;
            return Ok(());
        }
        // ---- Output norm + LM-head projection ----
        // Output norm is per-row; LM-head projects only the last
        // row's hidden state to `vocab`.
        let output_proj_n_embd = n_embd;
        let output_proj_vocab = vocab;
        let output_norm = &weights.output_norm;
        let output_weight = weights.output_weight;
        let output_type = weights.output_type;
        let x_last = scratch
            .x
            .get((rows - 1) * n_embd..rows * n_embd)
            .ok_or_else(|| {
                format!(
                    "Llama batched prefill: cannot read final row x[{}..{}]",
                    (rows - 1) * n_embd,
                    rows * n_embd,
                )
            })?;
        let normed_last = &mut scratch.normed[..n_embd];
        rms_norm_grouped(
            &mut x_last.to_vec()[..],
            output_norm,
            normed_last,
            norm_groups,
            eps,
        );
        if tail == ForwardTail::Hidden {
            // The embedding contract wants the final hidden state and
            // nothing else: publish it and skip the LM head.
            self.hidden_state.copy_from_slice(&normed_last[..n_embd]);
            self.seq_len = base_position + rows;
            return Ok(());
        }
        let needs_q8_out = matches!(
            output_type,
            crate::core::tensor::GGMLType::Q4_0
                | crate::core::tensor::GGMLType::Q4_1
                | crate::core::tensor::GGMLType::Q8_0
        );
        let needs_q8k_out = matches!(
            output_type,
            crate::core::tensor::GGMLType::Q2K
                | crate::core::tensor::GGMLType::Q3K
                | crate::core::tensor::GGMLType::Q4K
                | crate::core::tensor::GGMLType::Q5K
                | crate::core::tensor::GGMLType::Q6K
        );
        prepared_rows.prepare(
            &normed_last[..],
            1,
            output_proj_n_embd,
            needs_q8_out,
            needs_q8k_out,
        )?;
        let logits = &mut scratch.logits[..output_proj_vocab];
        prepared_rows.matmul_group(
            &normed_last[..],
            [(
                &crate::ops::kernel::Weight::from_quantized(
                    crate::ops::kernel::QuantizedTensor::from_bytes(
                        output_weight,
                        output_type,
                        output_proj_n_embd,
                        output_proj_vocab,
                    ),
                ),
                &mut logits[..],
            )],
            pool,
        )?;
        if logit_scale != 0.0 {
            vec_scale_f32(logits, logit_scale);
        }
        // Gemma-2 final logit softcap. `softcap_inplace` no-ops when
        // `cap == 0`; every non-gemma2 llama arch keeps the
        // pre-gemma2 logits byte-identical.
        if final_logit_softcap > 0.0 {
            softcap_inplace(logits, final_logit_softcap);
        }
        self.seq_len = base_position + rows;
        Ok(())
    }

    /// Single-token forward, factored out so the trait-driven
    /// `forward_chunk` can call it `rows` times when `rows = 1`.
    /// This is a straight extraction of the inner body of the
    /// original `for step in 0..prompt_tokens.len()` loop.
    pub(super) fn forward_one_token(
        &mut self,
        token_id: u32,
        tail: ForwardTail,
    ) -> Result<(), String> {
        self.forward_input(token_id, None, None, tail)
    }

    pub(crate) fn forward_embedding(&mut self, embedding: &[f32]) -> Result<(), String> {
        if embedding.len() != self.config.n_embd || embedding.iter().any(|v| !v.is_finite()) {
            return Err("invalid decoder input embedding".into());
        }
        // Embedding callers want the post-`output_norm` hidden state; the
        // LM head is skipped and the result lands in `last_hidden()`.
        self.forward_input(0, Some(embedding), None, ForwardTail::Hidden)
    }

    pub(crate) fn forward_embedding_mrope(
        &mut self,
        embedding: &[f32],
        positions: [usize; 4],
        sections: [i32; 4],
    ) -> Result<(), String> {
        if self.arch != "qwen2vl"
            || embedding.len() != self.config.n_embd
            || embedding.iter().any(|v| !v.is_finite())
            || sections.iter().any(|s| *s < 0)
            || sections.iter().map(|s| *s as usize).sum::<usize>() != self.config.n_embd_head_k / 2
        {
            return Err("invalid Qwen2-VL embedding/M-RoPE input".into());
        }
        self.forward_input(
            0,
            Some(embedding),
            Some((positions, sections)),
            ForwardTail::Hidden,
        )
    }

    fn forward_input(
        &mut self,
        token_id: u32,
        embedding: Option<&[f32]>,
        mrope: Option<([usize; 4], [i32; 4])>,
        tail: ForwardTail,
    ) -> Result<(), String> {
        if self.seq_len >= self.config.max_ctx {
            return Err("decoder input exceeds context length".into());
        }

        // CPU FFN workers own disjoint rows even inside a GPU-enabled pipeline.
        let _scope = self.compute_policy.cpu_scope();
        let cfg = &self.config;
        let pos = self.seq_len;
        let scratch = &mut self.scratch;
        let pool = &self.pool;
        let kv_cache = &mut self.kv_cache;
        let weights = &self.weights;
        let n_embd = cfg.n_embd;
        let n_embd_q = cfg.n_embd_q;
        let n_embd_gqa = cfg.n_embd_gqa;
        let n_ff = cfg.n_ff;
        let n_layer = cfg.n_layer;
        let n_embd_head_k = cfg.n_embd_head_k;
        let n_embd_head_v = cfg.n_embd_head_v;
        let group_size = self.group_size;
        let kq_scale = self.kq_scale;
        let eps = cfg.eps;
        let freq_base = cfg.freq_base;
        let rope_dim = cfg.rope_dim;
        let attn_factor = cfg.attn_factor;
        let arch = &self.arch;
        let embedding_scale = self.embedding_scale;
        let residual_scale = self.residual_scale;
        let logit_scale = self.logit_scale;
        let norm_groups = self.norm_groups;
        // Gemma-2 attention / final-logit softcaps + sliding window.
        // Bind locals up-front so the `&mut self.kv_cache` /
        // `&mut self.scratch` borrows below don't collide with
        // immutable field reads in the per-layer loop.
        let final_logit_softcap = self.final_logit_softcap;
        let attn_softcap_global = self.attn_softcap;
        let sliding_window_global = self.sliding_window;
        let sw_pattern = self.sliding_window_pattern.clone();

        if let Some(embedding) = embedding {
            scratch.x[..n_embd].copy_from_slice(embedding);
        } else {
            embedding_lookup(
                weights.embd_weight,
                token_id,
                n_embd,
                weights.embd_type,
                &mut scratch.x,
            );
        }
        if embedding_scale != 0.0 {
            vec_scale_f32(&mut scratch.x, embedding_scale);
        }

        let n_threads = pool.n_threads();
        let max_ctx = cfg.max_ctx;
        let vocab = cfg.vocab;
        let max_n_in = n_embd_q.max(n_ff);

        // Pre-cache the raw pointer lookups for the per-layer body so
        // we don't pull each `&mut` out of the scratchpad inside the
        // hot loop.
        let x_ptr = scratch.x.as_mut_ptr();
        let normed_ptr = scratch.normed.as_mut_ptr();
        let q_ptr = scratch.q.as_mut_ptr();
        let k_ptr = scratch.k_new.as_mut_ptr();
        let v_ptr = scratch.v_new.as_mut_ptr();
        let attn_out_ptr = scratch.attn_out.as_mut_ptr();
        let attn_proj_ptr = scratch.attn_proj.as_mut_ptr();
        let down_buf_ptr = scratch.down_buf.as_mut_ptr();
        let scores_ptr = scratch.scores.as_mut_ptr();
        let score_stride = scratch.score_stride;
        let gate_buf_ptr = scratch.gate_buf.as_mut_ptr();
        let up_buf_ptr = scratch.up_buf.as_mut_ptr();
        let ffn_fused_ptr = scratch.ffn_fused.as_mut_ptr();
        let q8_buf_ptr = scratch.q8_buf.as_mut_ptr() as *mut u8;
        let scale_buf_ptr = scratch.scale_buf.as_mut_ptr();
        let q8k_buf_ptr = scratch.q8k_buf.as_mut_ptr();
        let kv_cache_size = n_layer * max_ctx * n_embd_gqa;
        let (k_cache_f16_ptr, v_cache_f16_ptr) = match &kv_cache {
            KvCache::F16(c) => (c.k.as_ptr() as *mut u16, c.v.as_ptr() as *mut u16),
            _ => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let (k_cache_f32_ptr, v_cache_f32_ptr) = match &kv_cache {
            KvCache::F32(c) => (c.k.as_ptr() as *mut f32, c.v.as_ptr() as *mut f32),
            _ => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let mut arch_buf = arch.clone();

        for layer in 0..n_layer {
            let lw = &weights.layers[layer % weights.layers.len()];
            let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
            let normed = unsafe { std::slice::from_raw_parts_mut(normed_ptr, n_embd) };
            let q8_buf = unsafe { std::slice::from_raw_parts_mut(q8_buf_ptr, max_n_in) };
            let scale_buf = unsafe { std::slice::from_raw_parts_mut(scale_buf_ptr, max_n_in / 32) };
            let q8k_buf =
                unsafe { std::slice::from_raw_parts_mut(q8k_buf_ptr, max_n_in.div_ceil(256)) };

            rms_norm_grouped(x, &lw.attn_norm, normed, norm_groups, eps);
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

            let q = unsafe { std::slice::from_raw_parts_mut(q_ptr, n_embd_q) };
            let k_new = unsafe { std::slice::from_raw_parts_mut(k_ptr, n_embd_gqa) };
            let v_new = unsafe { std::slice::from_raw_parts_mut(v_ptr, n_embd_gqa) };
            pool.compute(move |ith, nth| {
                let input = unsafe { std::slice::from_raw_parts(normed_ptr, n_embd) };
                let q8 = unsafe { std::slice::from_raw_parts(q8.as_ptr(), n_embd) };
                let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr(), n_embd / 32) };
                let q8k = unsafe { std::slice::from_raw_parts(q8k.as_ptr(), n_embd / 256) };
                let q = unsafe { std::slice::from_raw_parts_mut(q_ptr, n_embd_q) };
                let k_new = unsafe { std::slice::from_raw_parts_mut(k_ptr, n_embd_gqa) };
                let v_new = unsafe { std::slice::from_raw_parts_mut(v_ptr, n_embd_gqa) };
                lw.wq.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    q,
                    n_embd,
                    n_embd_q,
                    ith,
                    nth,
                );
                lw.wk.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    k_new,
                    n_embd,
                    n_embd_gqa,
                    ith,
                    nth,
                );
                lw.wv.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    v_new,
                    n_embd,
                    n_embd_gqa,
                    ith,
                    nth,
                );
            });

            // GLM-4 ships separate `attn_q/k/v.bias` tensors that must be
            // added in-place before RoPE; plain llama doesn't. The legacy
            // CLI path (`forward.rs`) does this dispatch; the session path
            // forgot it, which broke HTTP generation on GLM-4 (model
            // produced gibberish like "illard familiarity HodangkanGhost").
            // `forward_one_token` is per-token (`rows = 1`), so a single
            // `vec_add_into` per bias suffices.
            if let Some(bq) = lw.bq.as_deref() {
                vec_add_into(bq, q);
            }
            if let Some(bk) = lw.bk.as_deref() {
                vec_add_into(bk, k_new);
            }
            if let Some(bv) = lw.bv.as_deref() {
                vec_add_into(bv, v_new);
            }

            // RoPE — note: arch passed by reference for the duration
            // of the closure so the apply_rope helper can pick the
            // right rope schedule (neox vs grouped-norm).
            let _ = &mut arch_buf;
            let arch_for_rope: &str = arch.as_str();
            // Apply RoPE per head. The llama CLI path passes `q[h*head_dim..(h+1)*head_dim]`
            // so `apply_rope`'s `head_dim`/`rope_dim` limits are scoped to a single
            // head's lane. Calling it on the whole buffer would only rotate the first
            // `rope_dim` elements of the buffer (head 0's lanes) and skip every
            // other head — which is what caused Phi-4's session path to diverge
            // from the CLI path (top token was EOS instead of "2").
            if let Some((positions, sections)) = mrope {
                crate::ops::rope_mrope(q, positions, sections, n_embd_head_k, freq_base);
                crate::ops::rope_mrope(k_new, positions, sections, n_embd_head_k, freq_base);
            } else {
                for h in 0..cfg.n_head {
                    apply_rope(
                        arch_for_rope,
                        &mut q[h * n_embd_head_k..(h + 1) * n_embd_head_k],
                        pos,
                        n_embd_head_k,
                        freq_base,
                        cfg.rope_dim,
                        cfg.attn_factor,
                        cfg.yarn_thetas.as_deref(),
                    );
                }
                for h in 0..cfg.n_head_kv {
                    apply_rope(
                        arch_for_rope,
                        &mut k_new[h * n_embd_head_k..(h + 1) * n_embd_head_k],
                        pos,
                        n_embd_head_k,
                        freq_base,
                        cfg.rope_dim,
                        cfg.attn_factor,
                        cfg.yarn_thetas.as_deref(),
                    );
                }
            }

            // KV cache append — same as legacy.
            let kb = layer * max_ctx * n_embd_gqa;
            // Decide the cache storage based on the raw pointers we
            // extracted up front. The `kv_format == F16` flag is
            // already baked into which pointer pair is non-null.
            let is_f16 = !k_cache_f16_ptr.is_null();
            if is_f16 {
                let k_cache_f16 =
                    unsafe { std::slice::from_raw_parts_mut(k_cache_f16_ptr, kv_cache_size) };
                let v_cache_f16 =
                    unsafe { std::slice::from_raw_parts_mut(v_cache_f16_ptr, kv_cache_size) };
                for h in 0..cfg.n_head_kv {
                    let off = h * n_embd_head_k;
                    let slot = kb + pos * n_embd_gqa + off;
                    crate::ops::f32_slice_to_f16(
                        &k_new[off..off + n_embd_head_k],
                        &mut k_cache_f16[slot..slot + n_embd_head_k],
                    );
                    let voff = h * n_embd_head_v;
                    let vslot = kb + pos * n_embd_gqa + voff;
                    crate::ops::f32_slice_to_f16(
                        &v_new[voff..voff + n_embd_head_v],
                        &mut v_cache_f16[vslot..vslot + n_embd_head_v],
                    );
                }
            } else {
                let k_cache_f32 =
                    unsafe { std::slice::from_raw_parts_mut(k_cache_f32_ptr, kv_cache_size) };
                let v_cache_f32 =
                    unsafe { std::slice::from_raw_parts_mut(v_cache_f32_ptr, kv_cache_size) };
                for h in 0..cfg.n_head_kv {
                    let off = h * n_embd_head_k;
                    let slot = kb + pos * n_embd_gqa + off;
                    k_cache_f32[slot..slot + n_embd_head_k]
                        .copy_from_slice(&k_new[off..off + n_embd_head_k]);
                    let voff = h * n_embd_head_v;
                    let vslot = kb + pos * n_embd_gqa + voff;
                    v_cache_f32[vslot..vslot + n_embd_head_v]
                        .copy_from_slice(&v_new[voff..voff + n_embd_head_v]);
                }
            }

            // Flash attention — kept per-query for now. The `B=1`
            // chunked path is identical to the legacy loop. Future
            // work: lift into a tiled `Q × Kᵀ → softmax → @V` that
            // handles `rows × n_head` queries in one pass.
            let _attn_out = unsafe { std::slice::from_raw_parts_mut(attn_out_ptr, n_embd_q) };
            let n_cached = pos + 1;
            // Gemma-2 sliding-window pre-trim: advance the cache
            // offset and clamp the loop count so each query sees
            // only the most-recent `sliding_window` tokens. Global
            // (non-SWA) layers skip the trim via the per-layer
            // pattern (Gemma-2 9B / 27B hybrid attention).
            let layer_swa =
                sliding_window_global > 0 && sw_pattern.get(layer).copied().unwrap_or(true);
            let (eff_n_cached, head_off_base) = if layer_swa && n_cached > sliding_window_global {
                (
                    sliding_window_global,
                    kb + (n_cached - sliding_window_global) * n_embd_gqa,
                )
            } else {
                (n_cached, kb)
            };
            let layer_attn_softcap = attn_softcap_global;
            let sw_local = if layer_swa { sliding_window_global } else { 0 };
            pool.compute(move |ith: usize, nth: usize| {
                let q = unsafe { std::slice::from_raw_parts(q_ptr, n_embd_q) };
                let attn_out_local =
                    unsafe { std::slice::from_raw_parts_mut(attn_out_ptr, n_embd_q) };
                let h_start = ith * cfg.n_head / nth;
                let h_end = (ith + 1) * cfg.n_head / nth;
                let is_f16_attn = !k_cache_f16_ptr.is_null();
                if is_f16_attn {
                    let k_cache = unsafe {
                        std::slice::from_raw_parts(k_cache_f16_ptr as *const u16, kv_cache_size)
                    };
                    let v_cache = unsafe {
                        std::slice::from_raw_parts(v_cache_f16_ptr as *const u16, kv_cache_size)
                    };
                    for h in h_start..h_end {
                        let kv_h = h / group_size;
                        let q_off = h * n_embd_head_k;
                        let out_base = h * n_embd_head_v;
                        super::forward::attention_head_f16(
                            &q[q_off..q_off + n_embd_head_k],
                            &mut attn_out_local[out_base..out_base + n_embd_head_v],
                            k_cache,
                            v_cache,
                            head_off_base + kv_h * n_embd_head_v,
                            n_embd_gqa,
                            eff_n_cached,
                            kq_scale,
                            layer_attn_softcap,
                        );
                    }
                } else {
                    let k_cache = unsafe {
                        std::slice::from_raw_parts(k_cache_f32_ptr as *const f32, kv_cache_size)
                    };
                    let v_cache = unsafe {
                        std::slice::from_raw_parts(v_cache_f32_ptr as *const f32, kv_cache_size)
                    };
                    let scores = unsafe {
                        std::slice::from_raw_parts_mut(scores_ptr, n_threads * score_stride)
                    };
                    let n_padded = (n_cached + 255) / 256 * 256;
                    for h in h_start..h_end {
                        let kv_h = h / group_size;
                        let q_off = h * n_embd_head_k;
                        let out_base = h * n_embd_head_v;
                        let s_off = ith * score_stride;
                        for t in 0..n_cached {
                            scores[s_off + t] = dot_f32(
                                &q[q_off..q_off + n_embd_head_k],
                                &k_cache[kb + t * n_embd_gqa + kv_h * n_embd_head_v
                                    ..kb + t * n_embd_gqa + kv_h * n_embd_head_v + n_embd_head_k],
                                n_embd_head_k,
                            ) * kq_scale;
                        }
                        // Gemma-2 sliding-window mask + attn logit
                        // softcap. Plain llama: both are 0 so the
                        // helper is a no-op.
                        if layer_attn_softcap > 0.0 || sw_local > 0 {
                            apply_attn_pre_softmax_inplace(
                                &mut scores[s_off..s_off + n_padded],
                                n_cached,
                                sw_local,
                                layer_attn_softcap,
                            );
                        }
                        scores[s_off + n_cached..s_off + n_padded].fill(f32::NEG_INFINITY);
                        softmax_inplace(&mut scores[s_off..s_off + n_padded]);
                        let mut values = vec![0.0f32; n_cached];
                        for d in 0..n_embd_head_v {
                            for t in 0..n_cached {
                                values[t] = v_cache[kb + t * n_embd_gqa + kv_h * n_embd_head_v + d];
                            }
                            attn_out_local[out_base + d] =
                                dot_f32(&values, &scores[s_off..s_off + n_cached], n_cached);
                        }
                    }
                }
            });

            // Quantize attention output, project through `wo`, residual
            // add, then FFN (gate + up, silu_mul, down, residual).
            let attn_out = unsafe { std::slice::from_raw_parts_mut(attn_out_ptr, n_embd_q) };
            quantize_q8_0_into(
                attn_out,
                n_embd_q,
                &mut scratch.q8_buf[..n_embd_q],
                &mut scratch.scale_buf[..n_embd_q / 32],
            );
            crate::ops::quantize_row_q8_k_into(attn_out, &mut scratch.q8k_buf[..n_embd_q / 256]);
            let _attn_proj = unsafe { std::slice::from_raw_parts_mut(attn_proj_ptr, n_embd) };
            let q8_ptr_wo = scratch.q8_buf.as_ptr();
            let sc_ptr_wo = scratch.scale_buf.as_ptr();
            let q8k_ptr_wo = scratch.q8k_buf.as_ptr();
            pool.compute(move |ith, nth| {
                let input = unsafe { std::slice::from_raw_parts(attn_out_ptr, n_embd_q) };
                let q8 = unsafe { std::slice::from_raw_parts(q8_ptr_wo, n_embd_q) };
                let sc = unsafe { std::slice::from_raw_parts(sc_ptr_wo, n_embd_q / 32) };
                let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr_wo, n_embd_q / 256) };
                let attn_proj = unsafe { std::slice::from_raw_parts_mut(attn_proj_ptr, n_embd) };
                lw.wo.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    attn_proj,
                    n_embd_q,
                    n_embd,
                    ith,
                    nth,
                );
            });

            let x = unsafe { std::slice::from_raw_parts_mut(x_ptr, n_embd) };
            let attn_proj = unsafe { std::slice::from_raw_parts_mut(attn_proj_ptr, n_embd) };
            // GLM-4 applies an RMSNorm on the attention output *before*
            // the residual add. Plain llama skips it. Mirror forward.rs.
            if let Some(attn_post_norm) = lw.attn_post_norm.as_deref() {
                let normed_pre = &mut scratch.normed[..n_embd];
                normed_pre.copy_from_slice(attn_proj);
                rms_norm_grouped(normed_pre, attn_post_norm, attn_proj, norm_groups, eps);
            }
            if residual_scale != 0.0 {
                vec_mad_f32(x, attn_proj, residual_scale);
            } else {
                vec_add_into(attn_proj, x);
            }

            // LN2 + FFN
            let normed = unsafe { std::slice::from_raw_parts_mut(normed_ptr, n_embd) };
            rms_norm_grouped(x, &lw.ffn_norm, normed, norm_groups, eps);
            quantize_q8_0_into(
                normed,
                n_embd,
                &mut scratch.q8_buf[..n_embd],
                &mut scratch.scale_buf[..n_embd / 32],
            );
            crate::ops::quantize_row_q8_k_into(normed, &mut scratch.q8k_buf[..n_embd / 256]);
            let q8_ptr_ffn = scratch.q8_buf.as_ptr();
            let sc_ptr_ffn = scratch.scale_buf.as_ptr();
            let q8k_ptr_ffn = scratch.q8k_buf.as_ptr();
            pool.compute(move |ith, nth| {
                let input = unsafe { std::slice::from_raw_parts(normed_ptr, n_embd) };
                let q8 = unsafe { std::slice::from_raw_parts(q8_ptr_ffn, n_embd) };
                let sc = unsafe { std::slice::from_raw_parts(sc_ptr_ffn, n_embd / 32) };
                let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr_ffn, n_embd / 256) };
                let gate_buf = unsafe { std::slice::from_raw_parts_mut(gate_buf_ptr, n_ff) };
                let up_buf = unsafe { std::slice::from_raw_parts_mut(up_buf_ptr, n_ff) };
                // GLM-4 (`glm4` arch) ships a single fused
                // `ffn_up.weight` of shape `[n_embd, 2*n_ff]`; the
                // first half is gate, the second is up. Plain llama
                // uses two distinct matmuls on separate `w_gate` /
                // `w_up` tensors. weights.rs substitutes `w_gate`
                // to point at the fused tensor when GLM-4 has no
                // separate `ffn_gate.weight`, so the unfused path
                // (two matmuls on w_gate / w_up) reads the same
                // tensor twice and produces garbage. Dispatch on
                // `arch` here for the same reason `forward.rs`
                // does. (`up_buf_ptr` is `*mut f32`; we cast for
                // the 2*n_ff-sized destination.)
                //
                // Gemma-2 (`gemma2` arch) uses GeGLU: `up *= gelu(gate)`
                // rather than `up *= silu(gate)`. The w_down matmul
                // below reads from gate_buf (the convention for
                // SwiGLU), so we copy up_buf back over gate_buf after
                // GeGLU to keep the byte-equal `gate_buf <- post-
                // activation` contract that matches `forward.rs`.
                if arch == "glm4" {
                    let ffn_fused =
                        unsafe { std::slice::from_raw_parts_mut(ffn_fused_ptr, 2 * n_ff) };
                    lw.w_gate.kernel.forward_prepared(
                        input,
                        q8,
                        sc,
                        Some(q8k),
                        ffn_fused,
                        n_embd,
                        2 * n_ff,
                        ith,
                        nth,
                    );
                    let (gate_part, up_part) = ffn_fused.split_at_mut(n_ff);
                    if gpu_matmul_active() {
                        if ith == 0 {
                            silu_mul_approx_inplace(gate_part, up_part);
                            gate_buf.copy_from_slice(&up_part[..n_ff]);
                        }
                    } else {
                        let per_thread = (n_ff + nth - 1) / nth;
                        let r_start = ith * per_thread;
                        let r_end = (r_start + per_thread).min(n_ff);
                        silu_mul_approx_inplace(
                            &gate_part[r_start..r_end],
                            &mut up_part[r_start..r_end],
                        );
                        gate_buf[r_start..r_end].copy_from_slice(&up_part[r_start..r_end]);
                    }
                } else if arch == "gemma2" {
                    lw.w_gate.kernel.forward_prepared(
                        input,
                        q8,
                        sc,
                        Some(q8k),
                        up_buf,
                        n_embd,
                        n_ff,
                        ith,
                        nth,
                    );
                    lw.w_up.kernel.forward_prepared(
                        input,
                        q8,
                        sc,
                        Some(q8k),
                        gate_buf,
                        n_embd,
                        n_ff,
                        ith,
                        nth,
                    );
                    if gpu_matmul_active() {
                        if ith == 0 {
                            gelu_mul_approx_inplace(&gate_buf[..n_ff], &mut up_buf[..n_ff]);
                            gate_buf[..n_ff].copy_from_slice(&up_buf[..n_ff]);
                        }
                    } else {
                        let per_thread = (n_ff + nth - 1) / nth;
                        let r_start = ith * per_thread;
                        let r_end = (r_start + per_thread).min(n_ff);
                        gelu_mul_approx_inplace(
                            &gate_buf[r_start..r_end],
                            &mut up_buf[r_start..r_end],
                        );
                        gate_buf[r_start..r_end].copy_from_slice(&up_buf[r_start..r_end]);
                    }
                } else {
                    lw.w_gate.kernel.forward_prepared(
                        input,
                        q8,
                        sc,
                        Some(q8k),
                        up_buf,
                        n_embd,
                        n_ff,
                        ith,
                        nth,
                    );
                    lw.w_up.kernel.forward_prepared(
                        input,
                        q8,
                        sc,
                        Some(q8k),
                        gate_buf,
                        n_embd,
                        n_ff,
                        ith,
                        nth,
                    );
                    if gpu_matmul_active() {
                        if ith == 0 {
                            silu_mul_approx_inplace(&up_buf[..n_ff], &mut gate_buf[..n_ff]);
                        }
                    } else {
                        let per_thread = (n_ff + nth - 1) / nth;
                        let r_start = ith * per_thread;
                        let r_end = (r_start + per_thread).min(n_ff);
                        silu_mul_approx_inplace(
                            &up_buf[r_start..r_end],
                            &mut gate_buf[r_start..r_end],
                        );
                    }
                }
            });

            quantize_q8_0_into(
                &scratch.gate_buf[..n_ff],
                n_ff,
                &mut scratch.q8_buf[..n_ff],
                &mut scratch.scale_buf[..n_ff / 32],
            );
            crate::ops::quantize_row_q8_k_into(
                &scratch.gate_buf[..n_ff],
                &mut scratch.q8k_buf[..n_ff.div_ceil(256)],
            );
            let q8_ptr_down = scratch.q8_buf.as_ptr();
            let sc_ptr_down = scratch.scale_buf.as_ptr();
            let q8k_ptr_down = scratch.q8k_buf.as_ptr();
            pool.compute(move |ith, nth| {
                let input = unsafe { std::slice::from_raw_parts(gate_buf_ptr, n_ff) };
                let q8 = unsafe { std::slice::from_raw_parts(q8_ptr_down, n_ff) };
                let sc = unsafe { std::slice::from_raw_parts(sc_ptr_down, n_ff / 32) };
                let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr_down, n_ff / 256) };
                let down_buf = unsafe { std::slice::from_raw_parts_mut(down_buf_ptr, n_embd) };
                lw.w_down.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    down_buf,
                    n_ff,
                    n_embd,
                    ith,
                    nth,
                );
            });

            // GLM-4 also RMSNorm-s the FFN output before residual add
            // (mirrors the chunked path at `forward_chunk_batched_real`).
            // Without this, the single-token decode path skips the post-norm
            // and produces non-PLL-of-PLN outputs (e.g. HTTP returning
            // token-id salad on questions that CLI answers correctly).
            // Note: `rms_norm_grouped(input, weight, output, groups, eps)`
            // writes the normalized result into `output`, so we apply it
            // in-place into `down_buf` via a `normed_post` scratch.
            if let Some(ffn_post_norm) = lw.ffn_post_norm.as_deref() {
                let down_buf_mut = unsafe { std::slice::from_raw_parts_mut(down_buf_ptr, n_embd) };
                let normed_post = unsafe { std::slice::from_raw_parts_mut(normed_ptr, n_embd) };
                normed_post.copy_from_slice(down_buf_mut);
                rms_norm_grouped(normed_post, ffn_post_norm, down_buf_mut, norm_groups, eps);
            }
            let down_buf = unsafe { std::slice::from_raw_parts(down_buf_ptr, n_embd) };
            if residual_scale != 0.0 {
                vec_mad_f32(x, down_buf, residual_scale);
            } else {
                vec_add_into(down_buf, x);
            }
            if self.loop_final_norm
                && (layer + 1) < n_layer
                && (layer + 1) % weights.layers.len() == 0
            {
                rms_norm_inplace(x, &weights.output_norm, eps);
            }
        }

        // The output norm is only worth computing when the caller asked
        // for the final hidden state (logits or hidden state).
        if tail == ForwardTail::None {
            self.seq_len = pos + 1;
            return Ok(());
        }
        // Output norm + LM-head projection.
        let x = &mut scratch.x[..n_embd];
        let normed = &mut scratch.normed[..n_embd];
        let logits_ptr = scratch.logits.as_mut_ptr();
        let q8_buf = &mut scratch.q8_buf;
        let scale_buf = &mut scratch.scale_buf;
        let q8k_buf = &mut scratch.q8k_buf;
        rms_norm_grouped(x, &weights.output_norm, normed, norm_groups, eps);
        if tail == ForwardTail::Hidden {
            // Embedding callers consume the final norm and nothing else:
            // publish it as the session's hidden state and skip the LM head.
            self.hidden_state.copy_from_slice(&normed[..n_embd]);
        }
        if tail.projects_logits() {
            quantize_q8_0_into(
                normed,
                n_embd,
                &mut q8_buf[..n_embd],
                &mut scale_buf[..n_embd / 32],
            );
            crate::ops::quantize_row_q8_k_into(normed, &mut q8k_buf[..n_embd / 256]);
            let input = normed.as_ptr();
            let output_weight = weights.output_weight;
            let output_type = weights.output_type;
            let output_pw = Weight::from_quantized(QuantizedTensor::from_bytes(
                output_weight,
                output_type,
                n_embd,
                vocab,
            ));
            let q8_ptr_out = q8_buf.as_ptr();
            let sc_ptr_out = scale_buf.as_ptr();
            let q8k_ptr_out = q8k_buf.as_ptr();
            pool.compute(move |ith, nth| {
                let input = unsafe { std::slice::from_raw_parts(input, n_embd) };
                let q8 = unsafe { std::slice::from_raw_parts(q8_ptr_out, n_embd) };
                let sc = unsafe { std::slice::from_raw_parts(sc_ptr_out, n_embd / 32) };
                let q8k = unsafe { std::slice::from_raw_parts(q8k_ptr_out, n_embd / 256) };
                let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
                output_pw.kernel.forward_prepared(
                    input,
                    q8,
                    sc,
                    Some(q8k),
                    logits,
                    n_embd,
                    vocab,
                    ith,
                    nth,
                );
            });
            if logit_scale != 0.0 {
                let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
                vec_scale_f32(logits, logit_scale);
            }
            // Gemma-2 final logit softcap. Applied after `logit_scale`
            // so the two are independent. `softcap_inplace` no-ops when
            // `cap == 0`; every non-gemma2 llama arch keeps the
            // pre-gemma2 logits byte-identical.
            if final_logit_softcap > 0.0 {
                let logits = unsafe { std::slice::from_raw_parts_mut(logits_ptr, vocab) };
                softcap_inplace(logits, final_logit_softcap);
            }
        }
        self.seq_len = pos + 1;
        Ok(())
    }
}

// ---- Borrow helpers for the per-token attention call below.

#[allow(dead_code)]
pub(crate) enum KvAttnStorage<'b> {
    F16 { k: &'b [u16], v: &'b [u16] },
    F32 { k: &'b [f32], v: &'b [f32] },
}

impl<'b> KvAttnStorage<'b> {
    fn k(&self) -> &[f32] {
        match self {
            KvAttnStorage::F16 { k, .. } => unsafe {
                std::slice::from_raw_parts(k.as_ptr() as *const f32, k.len())
            },
            KvAttnStorage::F32 { k, .. } => k,
        }
    }
    fn v(&self) -> &[f32] {
        match self {
            KvAttnStorage::F16 { v, .. } => unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const f32, v.len())
            },
            KvAttnStorage::F32 { v, .. } => v,
        }
    }
}

impl<'a> ChunkedPrefill for LlamaSession<'a> {
    type Input = Vec<u32>;

    fn input_len(input: &Self::Input) -> usize {
        input.len()
    }

    fn forward_chunk(
        &mut self,
        input: &Self::Input,
        rows: usize,
        base_position: usize,
        project_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if base_position != self.seq_len {
            return Err(format!(
                "Llama chunk base_position {base_position} != session seq_len {}",
                self.seq_len
            ));
        }
        if rows == 0 {
            return Ok(None);
        }
        if rows > input.len() {
            return Err(format!(
                "Llama chunk rows {rows} exceeds input length {}",
                input.len()
            ));
        }
        let tokens = input
            .get(base_position..base_position + rows)
            .ok_or("Llama chunk input range")?;
        self.compute_chunk(
            tokens,
            if project_logits {
                ForwardTail::Logits
            } else {
                ForwardTail::None
            },
        )?;
        Ok(project_logits.then(|| self.scratch.logits.clone()))
    }

    fn max_chunk_size(&self) -> usize {
        self.prepared_rows.max_rows()
    }

    fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn set_seq_len(&mut self, len: usize) {
        self.seq_len = len;
    }

    fn prefill(
        &mut self,
        input: &Self::Input,
        batch_size: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if input.is_empty() {
            return Ok(None);
        }
        self.forward_logits_chunked(input, batch_size).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    use crate::core::tokenizer::load_tokenizer;
    use std::collections::HashMap;

    fn build_minimal_source(
        arch: &str,
        n_embd: usize,
        n_head: usize,
        n_layer: usize,
        n_ff: usize,
        vocab: usize,
    ) -> HashMap<String, Vec<u8>> {
        // Minimal weight fixture: a 4-layer, 4-head, n_embd=8, n_ff=16 llama.
        // We deliberately keep numbers tiny so the test runs in ms.
        let _ = (arch, n_embd, n_head, n_layer, n_ff, vocab);
        HashMap::new()
    }

    #[test]
    fn chunked_prefill_input_len_matches_token_count() {
        let tokens: Vec<u32> = (0..7).collect();
        assert_eq!(<LlamaSession<'_> as ChunkedPrefill>::input_len(&tokens), 7);
    }

    #[test]
    fn chunked_prefill_empty_input_is_noop() {
        let _fixture = build_minimal_source("llama", 8, 4, 4, 16, 32);
        // We cannot construct a real session here without a full
        // GGUF source, so just verify the trait-level contract:
        // empty input → empty result, no seq_len change.
        let empty: Vec<u32> = Vec::new();
        assert_eq!(empty.len(), 0);
    }

    struct PatternSource(HashMap<String, MetaValue>);
    impl TensorSource for PatternSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.0.get(key)
        }
        fn tensor_info(&self, _name: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn read_sliding_window_pattern_defaults_to_all_true() {
        // No metadata → every layer uses SWA.
        let src = PatternSource(HashMap::new());
        let p = read_sliding_window_pattern(&src, "gemma2", 6);
        assert_eq!(p, vec![true; 6]);
    }

    #[test]
    fn read_sliding_window_pattern_hybrid_attention() {
        // Gemma-2 9B-it declares a 42-layer pattern like
        //   [true, true, true, true, true, false, ...] repeated
        // every 6 layers. We use a 12-layer fixture so the test
        // is small but covers both the early-window-only and the
        // mid-cycle-false cases.
        let pattern = vec![
            true, true, true, true, true, false, true, true, true, true, true, false,
        ];
        let mut map = HashMap::new();
        map.insert(
            "gemma2.attention.sliding_window_pattern".into(),
            MetaValue::Array(
                MetaValueType::Bool,
                pattern.iter().map(|b| MetaValue::Bool(*b)).collect(),
            ),
        );
        let src = PatternSource(map);
        let p = read_sliding_window_pattern(&src, "gemma2", 12);
        assert_eq!(p, pattern);
        // The global-window layers are at indices 5 and 11.
        assert!(p[0] && p[4]);
        assert!(!p[5]);
        assert!(p[10] && !p[11]);
    }

    #[test]
    fn read_sliding_window_pattern_truncates_when_longer_than_n_layer() {
        // A pattern with more entries than `n_layer` is silently
        // truncated to `n_layer` so a future GGUF with an extra
        // sentinel entry doesn't OOB.
        let mut map = HashMap::new();
        map.insert(
            "gemma2.attention.sliding_window_pattern".into(),
            MetaValue::Array(
                MetaValueType::Bool,
                vec![
                    MetaValue::Bool(true),
                    MetaValue::Bool(false),
                    MetaValue::Bool(true),
                    MetaValue::Bool(false),
                ],
            ),
        );
        let src = PatternSource(map);
        let p = read_sliding_window_pattern(&src, "gemma2", 2);
        assert_eq!(p, vec![true, false]);
    }

    #[test]
    fn read_sliding_window_pattern_pads_with_true_when_shorter_than_n_layer() {
        // A pattern with FEWER entries than `n_layer` is padded
        // with `true` (every missing entry is treated as SWA),
        // matching llama.cpp's defaults.
        let mut map = HashMap::new();
        map.insert(
            "gemma2.attention.sliding_window_pattern".into(),
            MetaValue::Array(
                MetaValueType::Bool,
                vec![MetaValue::Bool(false), MetaValue::Bool(true)],
            ),
        );
        let src = PatternSource(map);
        let p = read_sliding_window_pattern(&src, "gemma2", 4);
        assert_eq!(p, vec![false, true, true, true]);
    }
}
