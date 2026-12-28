//! Text forward path for EmbeddingGemma-2.
//!
//! Bidirectional gemma4-text encoder with:
//! - 24 layers, hidden 512, FFN 2048, 4 Q heads + per-layer KV heads
//! - per-layer head_dim ∈ {256 (sliding), 512 (full)}
//! - per-layer rope.theta ∈ {10K (sliding), 1M (full)}
//! - 5-norm sandwich: input_layernorm / post_attention_layernorm /
//!   pre_feedforward_layernorm / post_feedforward_layernorm / ple_post_norm
//! - per-layer 1-value residual scaling (`layer_scalar`)
//! - per-layer-input PLE block: per_layer_input_gate → rmsnorm → per_layer_projection
//!   → post_per_layer_input_norm
//! - shared per_layer_model_projection over the full vocab (12288-dim)
//! - embedding_projection (`text_embproj.weight`): 512 → 768, mean pool → output
//!
//! Implementation note: first-pass version dequantizes Q8_0 → F32 once per
//! weight and uses dot_f32. Single-threaded. Optimize in a follow-up.

use crate::core::tensor::{GGMLType, MetaValue, MetaValueType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use std::sync::Arc;

pub const EMBEDDING_DIM: usize = 768;
pub const EPS: f32 = 1e-6;
pub const SLIDING_WINDOW: usize = 512;

/// Full-attention layer indices (every 6th, matching the E2B/E4B
/// `sliding_window_pattern` convention).
pub const FULL_ATTENTION_LAYERS: &[usize] = &[5, 11, 17, 23];

/// Which GGUF contract a text GGUF speaks.
///
/// Google's EmbeddingGemma-2 ships as a single `gemma4-embedding` GGUF whose
/// metadata keys and tensor names are produced by
/// `tools/converter/embeddinggemma2/convert_embeddinggemma2.py` (BF16 weights,
/// custom `gemma4-embedding.*` / `text_embproj.weight` / `blk.*.ple_*` names).
/// WorldSeek-Embedding-Mini reuses the same text backbone but ships as the
/// llama.cpp-native `gemma-embedding2` GGUF contract: `gemma-embedding2.*`
/// metadata with `attention.key_length` / `key_length_swa` and quantized
/// (Q3_K/Q4_K) tensors named `output.weight` / `blk.*.inp_gate.weight` /
/// `blk.*.layer_output_scale.weight` and friends. The forward math is
/// identical; only parsing and tensor naming differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextGgufFlavor {
    /// Google single-GGUF `gemma4-embedding` contract (BF16, custom names).
    Google,
    /// llama.cpp `gemma-embedding2` contract (quantized, llama.cpp names).
    LlamaCpp,
}

impl TextGgufFlavor {
    /// The EmbeddingGemma-2 GGUF flavor for a `general.architecture` value.
    ///
    /// This is the single arch -> flavor mapping; callers that only need to
    /// know whether a model is in the family use `from_arch_name(arch).is_some()`.
    pub fn from_arch_name(arch: &str) -> Option<Self> {
        match arch {
            "gemma4-embedding" => Some(TextGgufFlavor::Google),
            "gemma-embedding2" => Some(TextGgufFlavor::LlamaCpp),
            _ => None,
        }
    }

    fn from_arch(arch: Option<&str>) -> Self {
        arch.and_then(TextGgufFlavor::from_arch_name)
            .unwrap_or(TextGgufFlavor::Google)
    }

    fn prefix(self) -> &'static str {
        match self {
            TextGgufFlavor::Google => "gemma4-embedding.",
            TextGgufFlavor::LlamaCpp => "gemma-embedding2.",
        }
    }

    /// The text-embedding projection tensor: `text_embproj.weight` in the
    /// Google contract, `output.weight` in the llama.cpp one.
    fn text_embproj_name(self) -> &'static str {
        match self {
            TextGgufFlavor::Google => "text_embproj.weight",
            TextGgufFlavor::LlamaCpp => "output.weight",
        }
    }

    /// The per-layer 1-value scalar tensor. The single-GGUF converter stores
    /// it as a bare 2/4-byte patch (`blk.{i}.layer_scalar`), llama.cpp stores
    /// a real F32 weight (`blk.{i}.layer_output_scale.weight`).
    fn layer_scalar_name(self, layer: usize) -> String {
        match self {
            TextGgufFlavor::Google => format!("blk.{layer}.layer_scalar"),
            TextGgufFlavor::LlamaCpp => format!("blk.{layer}.layer_output_scale.weight"),
        }
    }

    fn layer_weight(self, layer: usize, local: &str, llm_local: &str) -> String {
        match self {
            TextGgufFlavor::Google => format!("blk.{layer}.{local}"),
            TextGgufFlavor::LlamaCpp => format!("blk.{layer}.{llm_local}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbeddingGemmaTextConfig {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub head_dims: Vec<usize>,
    pub kv_heads: Vec<usize>,
    pub rope_freq_base_sliding: f32,
    pub rope_freq_base_full: f32,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub per_layer_width: usize,
    pub n_ctx: usize,
    /// The per-layer attention sliding window (512 for the Google contract,
    /// read from metadata for the llama.cpp one).
    pub sliding_window: usize,
    /// Output embedding width: 768 for both contracts, but read from
    /// `embedding_length_out` in the llama.cpp one.
    pub embedding_dim: usize,
    pub flavor: TextGgufFlavor,
}

impl EmbeddingGemmaTextConfig {
    pub fn head_dim(&self, layer: usize) -> usize {
        self.head_dims[layer]
    }
    pub fn kv_heads(&self, layer: usize) -> usize {
        self.kv_heads[layer]
    }
    pub fn is_full_attention(&self, layer: usize) -> bool {
        FULL_ATTENTION_LAYERS.contains(&layer)
    }
    pub fn rope_freq_base(&self, layer: usize) -> f32 {
        if self.is_full_attention(layer) {
            self.rope_freq_base_full
        } else {
            self.rope_freq_base_sliding
        }
    }
    pub fn sliding_window(&self) -> usize {
        self.sliding_window
    }
    pub fn from_metadata<S: TensorSource + ?Sized>(source: &S) -> Result<Self, String> {
        let get = |key: &str| -> Result<usize, String> {
            source
                .metadata(key)
                .and_then(|v| v.to_u64())
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("Missing metadata: {key}"))
        };
        let flavor =
            TextGgufFlavor::from_arch(source.metadata("general.architecture").and_then(|value| {
                match value {
                    MetaValue::String(s) => Some(s.as_str()),
                    _ => None,
                }
            }));
        let prefix = flavor.prefix();
        let get_prefixed = |key: &str| get(&format!("{prefix}{key}"));
        let n_embd = get_prefixed("embedding_length")?;
        let n_layer = get_prefixed("block_count")?;
        let n_head = get_prefixed("attention.head_count")?;
        let n_ff = get_prefixed("feed_forward_length")?;
        let n_ctx = get_prefixed("context_length")?;
        let rope_freq_base_full = source
            .metadata(&format!(
                "{prefix}rope.{}",
                if flavor == TextGgufFlavor::Google {
                    "freq_base_full"
                } else {
                    "freq_base"
                }
            ))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32)
            .unwrap_or(1_000_000.0);
        let rope_freq_base_sliding = source
            .metadata(&format!(
                "{prefix}rope.{}",
                if flavor == TextGgufFlavor::Google {
                    "freq_base_sliding"
                } else {
                    "freq_base_swa"
                }
            ))
            .and_then(|v| v.to_f64())
            .map(|v| v as f32)
            .unwrap_or(10_000.0);

        // Parse the parallel-arrays for per-layer head_dim and kv_heads.
        let parse_int_array = |key: &str| -> Result<Vec<usize>, String> {
            let arr = source
                .metadata(key)
                .and_then(|v| v.to_arr())
                .ok_or_else(|| format!("Missing metadata: {key}"))?;
            Ok(arr
                .iter()
                .filter_map(|v| match v {
                    MetaValue::String(s) => s.parse().ok(),
                    MetaValue::Uint32(n) => Some(*n as usize),
                    MetaValue::Uint64(n) => Some(*n as usize),
                    MetaValue::Int32(n) => usize::try_from(*n).ok(),
                    MetaValue::Int64(n) => usize::try_from(*n).ok(),
                    MetaValue::Uint16(n) => Some(*n as usize),
                    MetaValue::Int16(n) => usize::try_from(*n).ok(),
                    MetaValue::Uint8(n) => Some(*n as usize),
                    MetaValue::Int8(n) => usize::try_from(*n).ok(),
                    _ => None,
                })
                .collect())
        };
        let head_dims = match flavor {
            TextGgufFlavor::Google => {
                parse_int_array("gemma4-embedding.attention.head_dim_per_layer")?
            }
            TextGgufFlavor::LlamaCpp => {
                // llama.cpp stores the per-layer head dimension as two
                // scalars plus the sliding/non-sliding pattern:
                // `key_length` (full-attention layers) and `key_length_swa`
                // (sliding layers), with `sliding_window_pattern` telling
                // which layers are full.
                let key_length = get_prefixed("attention.key_length")?;
                let key_length_swa = get_prefixed("attention.key_length_swa")?;
                let pattern = match source
                    .metadata(&format!("{prefix}attention.sliding_window_pattern"))
                {
                    Some(MetaValue::Array(MetaValueType::Bool, values)) => values,
                    Some(other) => {
                        return Err(format!(
                            "Invalid metadata {prefix}attention.sliding_window_pattern: expected Bool array, got {other:?}"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Missing metadata: {prefix}attention.sliding_window_pattern"
                        ));
                    }
                };
                if pattern.len() != n_layer {
                    return Err(format!(
                        "sliding_window_pattern length {} != block_count {n_layer}",
                        pattern.len()
                    ));
                }
                pattern
                    .iter()
                    .map(|v| {
                        let MetaValue::Bool(sliding) = v else {
                            return Err(format!(
                                "Invalid {prefix}attention.sliding_window_pattern element {v:?}"
                            ));
                        };
                        Ok(if *sliding { key_length_swa } else { key_length })
                    })
                    .collect::<Result<Vec<_>, String>>()?
            }
        };
        let kv_heads = match flavor {
            TextGgufFlavor::Google => {
                parse_int_array("gemma4-embedding.attention.head_count_kv_per_layer")?
            }
            TextGgufFlavor::LlamaCpp => {
                parse_int_array(&format!("{prefix}attention.head_count_kv"))?
            }
        };
        if head_dims.len() != n_layer {
            return Err(format!(
                "head_dim_per_layer length {} != block_count {n_layer}",
                head_dims.len()
            ));
        }
        if kv_heads.len() != n_layer {
            return Err(format!(
                "head_count_kv_per_layer length {} != block_count {n_layer}",
                kv_heads.len()
            ));
        }
        let per_layer_all: usize = source
            .tensor_info("per_layer_model_proj.weight")
            .map(|info| {
                let d0: u64 = info.dims[0];
                d0 as usize
            })
            .ok_or("Missing tensor: per_layer_model_proj.weight")?;
        let n_vocab = match flavor {
            TextGgufFlavor::Google => get_prefixed("vocab_size")?,
            TextGgufFlavor::LlamaCpp => source
                .tensor_info("token_embd.weight")
                .map(|info| info.dims.get(1).copied().unwrap_or(0) as usize)
                .ok_or("Missing tensor: token_embd.weight")?,
        };
        let sliding_window = match flavor {
            TextGgufFlavor::Google => SLIDING_WINDOW,
            TextGgufFlavor::LlamaCpp => get_prefixed("attention.sliding_window")?,
        };
        let embedding_dim = match flavor {
            TextGgufFlavor::Google => EMBEDDING_DIM,
            TextGgufFlavor::LlamaCpp => get_prefixed("embedding_length_out")?,
        };
        Ok(Self {
            n_embd,
            n_layer,
            n_head,
            head_dims,
            kv_heads,
            rope_freq_base_full,
            rope_freq_base_sliding,
            n_ff,
            n_vocab,
            per_layer_width: per_layer_all,
            n_ctx,
            sliding_window,
            embedding_dim,
            flavor,
        })
    }
}

/// The token embedding table, kept as read-only bytes when quantized and as a
/// decoded F32 buffer for the legacy BF16 single-GGUF contract.
enum TokenTable<'a> {
    Plain(Vec<f32>),
    Quantized(Weight<'a>),
}

impl TokenTable<'_> {
    fn row(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        match self {
            TokenTable::Plain(values) => {
                let start = token_id as usize * n_embd;
                out.copy_from_slice(&values[start..start + n_embd]);
            }
            TokenTable::Quantized(weight) => {
                weight.kernel.embedding_lookup(token_id, n_embd, out);
            }
        }
    }
}

fn decode_f32(data: &[u8], expected: usize) -> Result<Vec<f32>, String> {
    let n = data.len() / 4;
    if expected.checked_mul(4) != Some(data.len()) {
        return Err(format!(
            "F32 payload length {} != {expected} * 4",
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u32::from_le_bytes([
            data[i * 4],
            data[i * 4 + 1],
            data[i * 4 + 2],
            data[i * 4 + 3],
        ]);
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

fn dequant_to_f32(
    raw: &[u8],
    qtype: GGMLType,
    n_in: usize,
    n_out: usize,
) -> Result<Vec<f32>, String> {
    // GGUF reverses dimension labels, but preserves PyTorch [out, in] bytes.
    let n = n_in
        .checked_mul(n_out)
        .ok_or("Linear dimensions overflow")?;
    match qtype {
        GGMLType::F32 => decode_f32(raw, n),
        GGMLType::BF16 => {
            if n.checked_mul(2) != Some(raw.len()) {
                return Err(format!("BF16 payload length {} != {n} * 2", raw.len()));
            }
            let mut out = Vec::with_capacity(n);
            for idx in 0..n {
                let bits = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
                out.push(f32::from_bits((bits as u32) << 16));
            }
            Ok(out)
        }
        GGMLType::Q8_0 => {
            // Q8_0 blocks of 32 elements, 34 bytes each: [f16 scale, 32 x int8].
            // GGUF storage for Linear weights: shape label is [n_in, n_out] but bytes
            // are arranged in PyTorch [n_out, n_in] row-major (each "row" has n_in
            // values). This matches GGML's q8_0 row-stride convention used by ggml_mul_mat.
            let block_bytes = 34;
            if n_in % 32 != 0 {
                return Err(format!("Q8_0 dequant: n_in={n_in} not multiple of 32"));
            }
            let blocks_per_gguf_row = n_in / 32;
            let n_blocks = n_out * blocks_per_gguf_row;
            if raw.len() != n_blocks * block_bytes {
                return Err(format!(
                    "Q8_0 dequant: payload {} != n_out({n_out}) * blocks_per_gguf_row({blocks_per_gguf_row}) * 34",
                    raw.len()
                ));
            }
            // Decode GGUF rows into PyTorch [n_out, n_in] layout.
            let mut pt = vec![0.0f32; n_out * n_in];
            for o in 0..n_out {
                let row_base = o * blocks_per_gguf_row * block_bytes;
                for b in 0..blocks_per_gguf_row {
                    let blk = &raw[row_base + b * block_bytes..row_base + (b + 1) * block_bytes];
                    let scale_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let scale = half::f16::from_bits(scale_bits).to_f32();
                    for j in 0..32 {
                        let raw_byte = blk[2 + j];
                        let signed = raw_byte as i8 as f32;
                        pt[o * n_in + b * 32 + j] = scale * signed;
                    }
                }
            }
            Ok(pt)
        }
        other => Err(format!("dequant_to_f32: unsupported qtype {other:?}")),
    }
}

/// One linear projection over the borrowed GGUF bytes.
///
/// The GGUF dtype is kept and the bytes are borrowed, so there is no F32 copy
/// of the weight and the device can take the matmul when the shape suits it.
struct Linear<'a> {
    weight: Weight<'a>,
}

impl Linear<'_> {
    /// A single row. The device's per-submission fence costs more than one
    /// row of arithmetic, so this stays on the shared kernel.
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.weight.n_in, "Linear::forward input shape");
        debug_assert_eq!(
            output.len(),
            self.weight.n_out,
            "Linear::forward output shape"
        );
        self.weight
            .kernel
            .forward_batched(input, output, self.weight.n_in, self.weight.n_out);
    }

    /// A whole token batch: the device first, then the shared kernel with the
    /// rows partitioned over the pool.
    fn forward_rows(&self, pool: &ComputePool, input: &[f32], output: &mut [f32], rows: usize) {
        debug_assert_eq!(input.len(), rows * self.weight.n_in);
        debug_assert_eq!(output.len(), rows * self.weight.n_out);
        // The device takes the batch when the shape pays for it. The gate
        // inside `try_vulkan_rows` refuses the shapes whose output is too
        // small to cover the dispatch (`rows * n_out` under the shared
        // threshold), and it refuses everything under the CPU policy. So the
        // shape decides, and the policy only says whether the device is
        // allowed at all -- a tower that waits for the policy to name the
        // device never takes it under `--compute auto`.
        // The GPU K-quant shaders read a whole weight row per token, which
        // loses to the CPU NEON kernels once the batch is large (see the
        // vision tower's `forward_rows`). Keep big quantized batches on the
        // host; small ones still take the device when the policy allows it.
        #[cfg(feature = "vulkan")]
        let quantized_large_batch = rows >= 64
            && !matches!(
                self.weight.ggml_type,
                crate::core::tensor::GGMLType::F32
                    | crate::core::tensor::GGMLType::F16
                    | crate::core::tensor::GGMLType::BF16
            );
        #[cfg(feature = "vulkan")]
        if !quantized_large_batch && self.weight.try_vulkan_rows(input, output, rows, Some(pool)) {
            return;
        }
        // The batched device path above either took the whole batch or
        // declined it. The per-row CPU kernels hand quantized work to the
        // device one token at a time, which costs far more than the batch
        // they declined, so the fallback stays on the CPU.
        #[cfg(feature = "vulkan")]
        let _cpu_scope = crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope();
        let n_in = self.weight.n_in;
        let n_out = self.weight.n_out;
        let input_ptr = input.as_ptr();
        let output_ptr = output.as_mut_ptr();
        pool.compute(move |ith, nth| {
            let (start, end) = crate::ops::kernel::f32::scalar::row_range(rows, ith, nth);
            if start >= end {
                return;
            }
            // SAFETY: the caller checked the lengths; each worker owns a
            // disjoint row range and the kernel writes only its own rows.
            unsafe {
                let input_slice =
                    std::slice::from_raw_parts(input_ptr.add(start * n_in), (end - start) * n_in);
                let output_slice = std::slice::from_raw_parts_mut(
                    output_ptr.add(start * n_out),
                    (end - start) * n_out,
                );
                self.weight
                    .kernel
                    .forward_batched(input_slice, output_slice, n_in, n_out);
            }
        });
    }
}

/// The device-side attention: an arena with the q/k/v and the output.
///
/// The text tower attends in both directions, and the sliding layers only
/// see the keys within `sliding_window` tokens of the query. That is the
/// token-distance band the device kernel applies -- the block-diagonal
/// patch-grid mask the vision tower uses is the wrong shape here, because a
/// token distance is not a patch grid.
#[cfg(feature = "vulkan")]
struct DeviceAttention {
    runtime: crate::vulkan::ops::AttentionRuntime,
    rows: usize,
}

#[cfg(feature = "vulkan")]
impl DeviceAttention {
    fn new(config: &EmbeddingGemmaTextConfig, rows: usize) -> Option<Self> {
        let context = crate::ops::get_vulkan_context()?;
        // The widest layer sets the arena: the largest head dimension, and
        // the largest number of key value heads.
        let head_dim = config.head_dims.iter().copied().max()?;
        let kv_heads = config.kv_heads.iter().copied().max()?;
        let q_capacity = rows.checked_mul(config.n_head.checked_mul(head_dim)?)?;
        let kv_capacity = rows.checked_mul(kv_heads.checked_mul(head_dim)?)?;
        let runtime =
            crate::vulkan::ops::AttentionRuntime::new(context, (q_capacity, kv_capacity)).ok()?;
        Some(Self { runtime, rows })
    }
}

fn linear_from_gguf<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Linear<'a>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [n_in as u64, n_out as u64] {
        return Err(format!(
            "{name}: shape {:?} != [{n_in}, {n_out}]",
            info.dims
        ));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    let expected = usize::try_from(info.checked_nbytes().unwrap_or(u64::MAX))
        .map_err(|_| format!("Invalid tensor byte size: {name}"))?;
    if bytes.len() != expected {
        return Err(format!("Invalid tensor data length for {name}"));
    }
    Ok(Linear {
        weight: Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            n_in,
            n_out,
        )),
    })
}

struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    layer_scalar: f32,
    ple_input_gate: Linear<'a>,
    ple_projection: Linear<'a>,
    ple_post_norm: Vec<f32>,
    attn_q: Linear<'a>,
    attn_k: Linear<'a>,
    attn_v: Linear<'a>,
    attn_output: Linear<'a>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    ffn_gate: Linear<'a>,
    ffn_up: Linear<'a>,
    ffn_down: Linear<'a>,
}

pub struct EmbeddingGemmaTextModel<'a> {
    pub config: EmbeddingGemmaTextConfig,
    pub(super) pool: Arc<ComputePool>,
    pub(super) token_embd: TokenTable<'a>,
    pub(super) text_embproj: Linear<'a>,
    pub(super) per_layer_model_proj: Linear<'a>,
    pub(super) per_layer_proj_norm: Vec<f32>,
    pub(super) output_norm: Vec<f32>,
    pub(super) layers: Vec<LayerWeights<'a>>,
    /// The device attention, built on first use. `None` until then and after
    /// any failure, in which case the layer falls back to the CPU.
    #[cfg(feature = "vulkan")]
    device: std::cell::RefCell<Option<DeviceAttention>>,
}

impl<'a> EmbeddingGemmaTextModel<'a> {
    pub fn from_source(source: &'a dyn TensorSource, n_threads: usize) -> Result<Self, String> {
        let pool = Arc::new(ComputePool::new(n_threads.max(1)));
        let config = EmbeddingGemmaTextConfig::from_metadata(source)?;

        let get_f32 = |name: &str, expected: usize| -> Result<Vec<f32>, String> {
            let raw = source
                .tensor_slice(name)
                .ok_or_else(|| format!("Missing tensor: {name}"))?;
            decode_f32(raw, expected)
        };

        let token_info = source
            .tensor_info("token_embd.weight")
            .ok_or("Missing tensor: token_embd.weight")?;
        let token_raw = source
            .tensor_slice("token_embd.weight")
            .ok_or("Missing tensor: token_embd.weight")?;
        if token_info.dims.len() != 2
            || token_info.dims[0] as usize != config.n_embd
            || token_info.dims[1] as usize != config.n_vocab
        {
            return Err(format!(
                "token_embd.weight dims {:?} != [{}, {}]",
                token_info.dims, config.n_embd, config.n_vocab
            ));
        }
        let token_embd = match config.flavor {
            // The single-GGUF converter keeps the table as raw BF16 bytes in
            // the PyTorch flat layout [n_vocab, n_embd] (vocab-major); decode
            // them into the lookup vec (no transpose needed).
            TextGgufFlavor::Google => {
                if token_info.ggml_type != GGMLType::BF16 {
                    return Err(format!(
                        "token_embd expected BF16, got {:?}",
                        token_info.ggml_type
                    ));
                }
                let n = config.n_vocab * config.n_embd;
                if token_raw.len() != n * 2 {
                    return Err(format!(
                        "token_embd raw len {} != n * 2 = {}",
                        token_raw.len(),
                        n * 2
                    ));
                }
                let mut values = vec![0.0f32; n];
                for k in 0..n {
                    let bits = u16::from_le_bytes([token_raw[k * 2], token_raw[k * 2 + 1]]);
                    values[k] = f32::from_bits((bits as u32) << 16);
                }
                TokenTable::Plain(values)
            }
            // The llama.cpp GGUF stores a quantized table (Q3_K here); keep
            // the bytes borrowed and let the kernel decode the requested row.
            TextGgufFlavor::LlamaCpp => {
                TokenTable::Quantized(Weight::from_quantized(QuantizedTensor::from_bytes(
                    token_raw,
                    token_info.ggml_type,
                    config.n_embd,
                    config.n_vocab,
                )))
            }
        };

        // text_embproj: HF nn.Linear(hidden_size, embedding_dim).weight has shape
        // [embedding_dim, hidden_size]. GGUF tensor dims are
        // [hidden_size, embedding_dim] (reversed) but the raw bytes follow
        // PyTorch [out, in] = [embedding_dim, hidden_size] row-major order
        // (verified). Our Linear::forward expects matrix `[n_out, n_in]`
        // row-major, so we pass through the dequantized flat buffer directly
        // with (n_in=hidden_size, n_out=embedding_dim).
        let text_embproj_name = config.flavor.text_embproj_name();
        let te_info = source
            .tensor_info(text_embproj_name)
            .ok_or_else(|| format!("Missing tensor: {text_embproj_name}"))?;
        if te_info.dims.len() != 2
            || te_info.dims[0] as usize != config.n_embd
            || te_info.dims[1] as usize != config.embedding_dim
        {
            return Err(format!(
                "text_embproj.weight dims {:?} != [{}, {}]",
                te_info.dims, config.n_embd, config.embedding_dim
            ));
        }
        let text_embproj = linear_from_gguf(
            source,
            text_embproj_name,
            config.n_embd,
            config.embedding_dim,
        )?;

        // per_layer_model_proj: GGUF stores [per_layer_w, n_embd]; we want
        // [n_embd, per_layer_w] for matvec.
        let ple_info = source
            .tensor_info("per_layer_model_proj.weight")
            .ok_or("Missing tensor: per_layer_model_proj.weight")?;
        if ple_info.dims.len() < 2 || ple_info.dims[0] as usize != config.n_embd {
            return Err(format!(
                "per_layer_model_proj.weight first dim {} != n_embd {}",
                ple_info.dims.first().copied().unwrap_or(0),
                config.n_embd
            ));
        }
        // GGUF shape: [n_embd, per_layer_width * n_layer].
        let ple_n_out = config.per_layer_width * config.n_layer;
        let per_layer_model_proj = linear_from_gguf(
            source,
            "per_layer_model_proj.weight",
            config.n_embd,
            config.per_layer_width * config.n_layer,
        )?;
        let per_layer_proj_norm = get_f32("per_layer_proj_norm.weight", config.per_layer_width)?;
        let output_norm = get_f32("output_norm.weight", config.n_embd)?;

        let mut layers = Vec::with_capacity(config.n_layer);
        for i in 0..config.n_layer {
            let head_dim = config.head_dim(i);
            let kv_heads = config.kv_heads(i);
            let flavor = config.flavor;

            let attn_norm = get_f32(&format!("blk.{i}.attn_norm.weight"), config.n_embd)?;
            let post_attention_norm = get_f32(
                &flavor.layer_weight(
                    i,
                    "post_attention_norm.weight",
                    "post_attention_norm.weight",
                ),
                config.n_embd,
            )?;
            let pre_ffn_norm = get_f32(
                &flavor.layer_weight(i, "pre_ffn_norm.weight", "ffn_norm.weight"),
                config.n_embd,
            )?;
            let post_ffn_norm = get_f32(
                &flavor.layer_weight(i, "post_ffn_norm.weight", "post_ffw_norm.weight"),
                config.n_embd,
            )?;

            let layer_scalar_name = flavor.layer_scalar_name(i);
            let ls_raw = source
                .tensor_slice(&layer_scalar_name)
                .ok_or_else(|| format!("Missing tensor: {layer_scalar_name}"))?;
            let layer_scalar = if ls_raw.len() == 4 {
                decode_f32(ls_raw, 1)?[0]
            } else if ls_raw.len() == 2 {
                let bits = u16::from_le_bytes([ls_raw[0], ls_raw[1]]);
                f32::from_bits((bits as u32) << 16)
            } else {
                return Err(format!(
                    "{layer_scalar_name} payload {} bytes (expected 2 BF16 or 4 F32)",
                    ls_raw.len()
                ));
            };

            // ple_input_gate: per-layer, [n_embd, n_embd] → input gate.
            let ple_input_gate = linear_from_gguf(
                source,
                &flavor.layer_weight(i, "ple_input_gate.weight", "inp_gate.weight"),
                config.n_embd,
                config.n_embd,
            )?;
            // ple_projection: per-layer, [n_embd, n_embd] → final projection.
            let ple_projection = linear_from_gguf(
                source,
                &flavor.layer_weight(i, "ple_projection.weight", "proj.weight"),
                config.n_embd,
                config.n_embd,
            )?;
            // ple_post_norm: per-layer, [n_embd] (norm on the per-layer-input-gate output).
            let ple_post_norm = get_f32(
                &flavor.layer_weight(i, "ple_post_norm.weight", "post_norm.weight"),
                config.n_embd,
            )?;

            let attn_q = linear_from_gguf(
                source,
                &format!("blk.{i}.attn_q.weight"),
                config.n_embd,
                config.n_head * head_dim,
            )?;
            let attn_k = linear_from_gguf(
                source,
                &format!("blk.{i}.attn_k.weight"),
                config.n_embd,
                kv_heads * head_dim,
            )?;
            let attn_v = linear_from_gguf(
                source,
                &format!("blk.{i}.attn_v.weight"),
                config.n_embd,
                kv_heads * head_dim,
            )?;
            let attn_output = linear_from_gguf(
                source,
                &format!("blk.{i}.attn_output.weight"),
                config.n_head * head_dim,
                config.n_embd,
            )?;
            let attn_q_norm = get_f32(&format!("blk.{i}.attn_q_norm.weight"), head_dim)?;
            let attn_k_norm = get_f32(&format!("blk.{i}.attn_k_norm.weight"), head_dim)?;

            let ffn_gate = linear_from_gguf(
                source,
                &format!("blk.{i}.ffn_gate.weight"),
                config.n_embd,
                config.n_ff,
            )?;
            let ffn_up = linear_from_gguf(
                source,
                &format!("blk.{i}.ffn_up.weight"),
                config.n_embd,
                config.n_ff,
            )?;
            let ffn_down = linear_from_gguf(
                source,
                &format!("blk.{i}.ffn_down.weight"),
                config.n_ff,
                config.n_embd,
            )?;

            layers.push(LayerWeights {
                attn_norm,
                post_attention_norm,
                pre_ffn_norm,
                post_ffn_norm,
                layer_scalar,
                ple_input_gate,
                ple_projection,
                ple_post_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        Ok(Self {
            config,
            pool,
            token_embd,
            text_embproj,
            per_layer_model_proj,
            per_layer_proj_norm,
            output_norm,
            layers,
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
        })
    }

    /// Forward a sequence of token IDs, return the mean-pooled
    /// 768-dim embedding. Bidirectional: no causal mask.
    pub fn forward(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_inputs(token_ids, None)
    }

    /// Replace media placeholders with the tower's projected soft tokens,
    /// then return the same 768-dim mean-pooled embedding as text input.
    pub fn forward_with_soft_tokens(
        &self,
        token_ids: &[u32],
        media_token_id: u32,
        soft_tokens: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.forward_inputs(token_ids, Some((media_token_id, soft_tokens)))
    }

    fn forward_inputs(
        &self,
        token_ids: &[u32],
        media: Option<(u32, &[f32])>,
    ) -> Result<Vec<f32>, String> {
        if token_ids.is_empty() {
            return Err("empty input".to_string());
        }
        let n_tokens = token_ids.len();
        let cfg = &self.config;
        if n_tokens > cfg.n_ctx {
            return Err(format!(
                "input length {n_tokens} exceeds context {n_ctx}",
                n_ctx = cfg.n_ctx
            ));
        }
        let n_embd = cfg.n_embd;
        let per_layer_w = cfg.per_layer_width;
        if let Some((id, values)) = media {
            let slots = token_ids.iter().filter(|&&token| token == id).count();
            if slots == 0 || slots.checked_mul(n_embd) != Some(values.len()) {
                return Err(
                    "media soft tokens do not match placeholder count and hidden width".into(),
                );
            }
        }

        // Step 1: token lookup → scaled by sqrt(n_embd) (per references/llama.cpp/src/models/gemma4.cpp:165).
        let scale = (n_embd as f32).sqrt();
        let mut x = vec![0.0f32; n_tokens * n_embd];
        let mut media_offset = 0;
        let mut token_row = vec![0.0f32; n_embd];
        for (i, &tid) in token_ids.iter().enumerate() {
            if let Some((id, values)) = media {
                if tid == id {
                    x[i * n_embd..(i + 1) * n_embd]
                        .copy_from_slice(&values[media_offset..media_offset + n_embd]);
                    media_offset += n_embd;
                    continue;
                }
            }
            if (tid as usize) >= cfg.n_vocab {
                return Err(format!("token id {tid} out of range"));
            }
            self.token_embd.row(tid, n_embd, &mut token_row);
            for j in 0..n_embd {
                x[i * n_embd + j] = token_row[j] * scale;
            }
        }

        // Step 2: precompute per_layer_input[t, il, :] = rms_norm(per_layer_model_proj @ x[t] / sqrt(n_embd)).
        // The 1/sqrt(n_embd) scale is required by EmbeddingGemma2TextPLE.forward (see HF
        // `per_layer_model_projection_scale = config.hidden_size ** -0.5`).
        let n_layer = cfg.n_layer;
        let per_layer_proj_scale = 1.0f32 / (n_embd as f32).sqrt();
        let mut per_layer_input = vec![0.0f32; n_tokens * n_layer * per_layer_w];
        let mut proj = vec![0.0f32; n_tokens * n_layer * per_layer_w];
        self.per_layer_model_proj
            .forward_rows(&self.pool, &x, &mut proj, n_tokens);
        for t in 0..n_tokens {
            for il in 0..n_layer {
                let base = t * n_layer * per_layer_w + il * per_layer_w;
                let slot = &mut proj[base..base + per_layer_w];
                for v in slot.iter_mut() {
                    *v *= per_layer_proj_scale;
                }
                crate::ops::norm::rms_norm_inplace(slot, &self.per_layer_proj_norm, EPS);
                per_layer_input[base..base + per_layer_w].copy_from_slice(slot);
            }
        }

        // Step 3: 24 bidirectional layers.
        for il in 0..cfg.n_layer {
            self.forward_layer(il, &mut x, &per_layer_input)?;
        }

        // Step 4: final RMSNorm + text_embproj + mean pool.
        let mut x_normed = x.clone();
        for t in 0..n_tokens {
            crate::ops::norm::rms_norm_inplace(
                &mut x_normed[t * n_embd..(t + 1) * n_embd],
                &self.output_norm,
                EPS,
            );
        }

        let embedding_dim = cfg.embedding_dim;
        let mut pooled = vec![0.0f32; embedding_dim];
        let mut proj = vec![0.0f32; n_tokens * embedding_dim];
        self.text_embproj
            .forward_rows(&self.pool, &x_normed, &mut proj, n_tokens);
        for t in 0..n_tokens {
            for j in 0..embedding_dim {
                pooled[j] += proj[t * embedding_dim + j];
            }
        }
        let inv_n = 1.0 / n_tokens as f32;
        for j in 0..embedding_dim {
            pooled[j] *= inv_n;
        }
        Ok(pooled)
    }

    /// Run the layer's attention on the device. `false` means the caller
    /// should use the CPU path.
    ///
    /// The tower's attention is bidirectional: a query sees the keys on both
    /// sides of it. The sliding layers restrict that to the keys within
    /// `sliding_window` tokens, which is the token-distance band the device
    /// kernel applies.
    ///
    /// The scale is 1.0, the unit scale Gemma4 uses (per
    /// llama.cpp/src/models/gemma4.cpp): the head dimension is already
    /// normalized by the trained projections.
    #[cfg(feature = "vulkan")]
    fn device_attention(
        &self,
        layer: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rows: usize,
        attn_out: &mut [f32],
    ) -> bool {
        let cfg = &self.config;
        let spec = crate::ops::nn::AttentionSpec {
            query_tokens: rows,
            key_tokens: rows,
            query_heads: cfg.n_head,
            key_value_heads: cfg.kv_heads(layer),
            head_dim: cfg.head_dim(layer),
            causal: false,
            scale: 1.0,
        };
        // The device's per-dispatch cost has to be worth the attention. The
        // rule is the shared one: the automatic policy judges by size (the
        // query tensor has to be big enough to pay for the submission, so a
        // short prompt stays on the CPU), and the strict policy has no
        // threshold -- `--compute vulkan` puts everything that is wired on
        // the device.
        let query_elements = spec.query_tokens * spec.query_heads * spec.head_dim;
        if !crate::compute::ComputePolicy::legacy().shape_pays_for_dispatch(query_elements) {
            return false;
        }
        // The full attention layers have no window, so they take the whole
        // sequence.
        let band = if cfg.is_full_attention(layer) {
            0
        } else {
            u32::try_from(cfg.sliding_window()).unwrap_or(u32::MAX)
        };
        let mut cell = self.device.borrow_mut();
        if cell.as_ref().is_none_or(|device| device.rows != rows) {
            *cell = DeviceAttention::new(cfg, rows);
        }
        match cell.as_mut() {
            Some(device) => {
                let result = device
                    .runtime
                    .forward_banded(q, k, v, attn_out, spec, band)
                    .is_ok();
                if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
                    eprintln!(
                        "compute scope=attention backend={} rows={rows} band={band}",
                        if result { "Vulkan" } else { "Cpu" }
                    );
                }
                result
            }
            None => false,
        }
    }

    fn forward_layer(
        &self,
        il: usize,
        x: &mut [f32],
        per_layer_input: &[f32],
    ) -> Result<(), String> {
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_tokens = x.len() / n_embd;
        let layer = &self.layers[il];
        let head_dim = cfg.head_dim(il);
        let n_head = cfg.n_head;
        let n_kv = cfg.kv_heads(il);
        let full_attn = cfg.is_full_attention(il);
        let sliding_window = cfg.sliding_window();
        let n_ff = cfg.n_ff;

        // Step a: normed = rms_norm(attn_norm, x) per token.
        let mut normed = x.to_vec();
        for t in 0..n_tokens {
            crate::ops::norm::rms_norm_inplace(
                &mut normed[t * n_embd..(t + 1) * n_embd],
                &layer.attn_norm,
                EPS,
            );
        }
        // Step c: Q/K/V projections on `normed`.
        let q_len = n_tokens * n_head * head_dim;
        let kv_len = n_tokens * n_kv * head_dim;
        let mut q = vec![0.0f32; q_len];
        let mut k = vec![0.0f32; kv_len];
        let mut v = vec![0.0f32; kv_len];
        layer
            .attn_q
            .forward_rows(&self.pool, &normed, &mut q, n_tokens);
        layer
            .attn_k
            .forward_rows(&self.pool, &normed, &mut k, n_tokens);
        layer
            .attn_v
            .forward_rows(&self.pool, &normed, &mut v, n_tokens);

        // Step d: per-head Q/K RMSNorm + RoPE.
        // Apply RMSNorm over head_dim for each head (before RoPE).
        let rope_freq = cfg.rope_freq_base(il);
        let mut cos_table = vec![0.0f32; n_tokens * head_dim / 2];
        let mut sin_table = vec![0.0f32; n_tokens * head_dim / 2];
        // Build the sin/cos table: for each position, compute half
        // dimension's worth of (cos, sin) pairs.
        for t in 0..n_tokens {
            for j in 0..head_dim / 2 {
                let freq = 1.0 / rope_freq.powf(2.0 * j as f32 / head_dim as f32);
                let angle = t as f32 * freq;
                cos_table[t * head_dim / 2 + j] = angle.cos();
                sin_table[t * head_dim / 2 + j] = angle.sin();
            }
        }
        // Apply RMSNorm + RoPE.
        for t in 0..n_tokens {
            for h in 0..n_head {
                let off = t * n_head * head_dim + h * head_dim;
                crate::ops::norm::rms_norm_inplace(
                    &mut q[off..off + head_dim],
                    &layer.attn_q_norm,
                    EPS,
                );
                apply_rope_neox(
                    &mut q[off..off + head_dim],
                    head_dim,
                    &cos_table[t * head_dim / 2..(t + 1) * head_dim / 2],
                    &sin_table[t * head_dim / 2..(t + 1) * head_dim / 2],
                );
            }
            for h in 0..n_kv {
                let off = t * n_kv * head_dim + h * head_dim;
                // Reference (gemma4.cpp:251): K uses attn_k_norm, V uses rms_unit (no weight).
                crate::ops::norm::rms_norm_inplace(
                    &mut k[off..off + head_dim],
                    &layer.attn_k_norm,
                    EPS,
                );
                crate::ops::norm::rms_unit_inplace(&mut v[off..off + head_dim], EPS);
                apply_rope_neox(
                    &mut k[off..off + head_dim],
                    head_dim,
                    &cos_table[t * head_dim / 2..(t + 1) * head_dim / 2],
                    &sin_table[t * head_dim / 2..(t + 1) * head_dim / 2],
                );
            }
        }

        // Step e: bidirectional attention with the layer's sliding window.
        let attn_dim = n_head * head_dim;
        let mut attn_out = vec![0.0f32; n_tokens * attn_dim];
        let gqa_ratio = n_head / n_kv;
        // Gemma4 uses scaling=1.0 (no pre-attn scaling, per llama.cpp/src/models/gemma4.cpp).
        let scale = 1.0f32;
        // The device kernel takes the same mask as the CPU path below: the
        // sliding layers see the keys within `sliding_window` tokens of the
        // query, on both sides.
        #[cfg(feature = "vulkan")]
        let device_used = self.device_attention(il, &q, &k, &v, n_tokens, &mut attn_out);
        #[cfg(not(feature = "vulkan"))]
        let device_used = false;
        // The query rows go to the pool: every (token, head) pair writes its
        // own slice of `attn_out`, so the workers never overlap. One scores
        // row per worker holds only the in-window keys -- `softmax_inplace`
        // sums in f64, so the -inf entries a full-length row would carry
        // contribute exact zeros and cannot move the result, and the
        // out-of-window V terms contribute exact zeros as well. The window
        // keeps the sliding layers at O(n * window) instead of O(n^2).
        let window = if full_attn {
            n_tokens
        } else {
            n_tokens.min(sliding_window.saturating_mul(2).saturating_add(1))
        };
        if !device_used {
            let mut scores_rows = vec![0.0f32; window * self.pool.n_threads()];
            let q_ptr = q.as_ptr();
            let k_ptr = k.as_ptr();
            let v_ptr = v.as_ptr();
            let out_ptr = attn_out.as_mut_ptr();
            let scores_ptr = scores_rows.as_mut_ptr();
            self.pool.compute(move |ith, nth| {
                let (i_start, i_end) =
                    crate::ops::kernel::f32::scalar::row_range(n_tokens, ith, nth);
                // SAFETY: the pool runs one dispatch at a time and every worker
                // owns the row at its own index.
                let scores =
                    unsafe { std::slice::from_raw_parts_mut(scores_ptr.add(ith * window), window) };
                let mut out_vec = vec![0.0f32; head_dim];
                for i in i_start..i_end {
                    for h in 0..n_head {
                        let kv_h = h / gqa_ratio;
                        let q_off = i * n_head * head_dim + h * head_dim;
                        // SAFETY: q holds n_tokens * n_head * head_dim elements.
                        let q_vec =
                            unsafe { std::slice::from_raw_parts(q_ptr.add(q_off), head_dim) };
                        // The in-window key range; the boundary is inclusive, so
                        // the distance `sliding_window` still contributes.
                        let (j_start, j_end) = if full_attn {
                            (0, n_tokens)
                        } else {
                            (
                                i.saturating_sub(sliding_window),
                                i.saturating_add(sliding_window)
                                    .saturating_add(1)
                                    .min(n_tokens),
                            )
                        };
                        for (slot, j) in (j_start..j_end).enumerate() {
                            let k_off = j * n_kv * head_dim + kv_h * head_dim;
                            // SAFETY: k holds n_tokens * n_kv * head_dim elements.
                            let k_vec =
                                unsafe { std::slice::from_raw_parts(k_ptr.add(k_off), head_dim) };
                            scores[slot] = crate::ops::dot_f32(q_vec, k_vec, head_dim) * scale;
                        }
                        // Softmax in fp32 (HF upcasts for stability).
                        let n_window = j_end - j_start;
                        crate::ops::softmax::softmax_inplace(&mut scores[..n_window]);
                        // Weighted V sum over the same window, through the
                        // shared SIMD reduction.
                        // SAFETY: v holds n_tokens * n_kv * head_dim elements.
                        let v_all = unsafe {
                            std::slice::from_raw_parts(v_ptr, n_tokens * n_kv * head_dim)
                        };
                        crate::ops::attention_value_reduce(
                            v_all,
                            &scores[..n_window],
                            &mut out_vec,
                            j_start * n_kv * head_dim,
                            n_kv * head_dim,
                            kv_h * head_dim,
                            n_window,
                            head_dim,
                        );
                        let dst_off = i * attn_dim + h * head_dim;
                        // SAFETY: every (token, head) owns this slice.
                        unsafe { std::slice::from_raw_parts_mut(out_ptr.add(dst_off), head_dim) }
                            .copy_from_slice(&out_vec);
                    }
                }
            });
        }

        // Step f: output projection.
        let mut proj_out = vec![0.0f32; n_tokens * n_embd];
        layer
            .attn_output
            .forward_rows(&self.pool, &attn_out, &mut proj_out, n_tokens);

        // Step g: post_attention_norm + residual.
        let mut post_attn_pre = vec![0.0f32; n_tokens * n_embd];
        for t in 0..n_tokens {
            let mut tmp = proj_out[t * n_embd..(t + 1) * n_embd].to_vec();
            crate::ops::norm::rms_norm_inplace(&mut tmp, &layer.post_attention_norm, EPS);
            post_attn_pre[t * n_embd..(t + 1) * n_embd].copy_from_slice(&tmp);
            for j in 0..n_embd {
                x[t * n_embd + j] += tmp[j];
            }
        }

        // Step h: pre_ffn_norm (per token).
        let mut ff_x = x.to_vec();
        for t in 0..n_tokens {
            crate::ops::norm::rms_norm_inplace(
                &mut ff_x[t * n_embd..(t + 1) * n_embd],
                &layer.pre_ffn_norm,
                EPS,
            );
        }

        // Step i: GeGLU FFN (per llama.cpp gemma4.cpp line 357: LLM_FFN_GELU, LLM_FFN_PAR).
        // gelu(gate) * up, then ffn_down.
        let mut ffn_out = vec![0.0f32; n_tokens * n_embd];
        let mut gate = vec![0.0f32; n_tokens * n_ff];
        let mut up = vec![0.0f32; n_tokens * n_ff];
        layer
            .ffn_gate
            .forward_rows(&self.pool, &ff_x, &mut gate, n_tokens);
        layer
            .ffn_up
            .forward_rows(&self.pool, &ff_x, &mut up, n_tokens);
        for j in 0..gate.len() {
            gate[j] = crate::ops::activation::gelu(gate[j]) * up[j];
        }
        layer
            .ffn_down
            .forward_rows(&self.pool, &gate, &mut ffn_out, n_tokens);

        // Step j: post_ffn_norm + residual.
        for t in 0..n_tokens {
            let mut tmp = ffn_out[t * n_embd..(t + 1) * n_embd].to_vec();
            crate::ops::norm::rms_norm_inplace(&mut tmp, &layer.post_ffn_norm, EPS);
            for j in 0..n_embd {
                x[t * n_embd + j] += tmp[j];
            }
        }

        // Step k: PLE block (per references/llama.cpp/src/models/gemma4.cpp:367-385).
        //   pe_in = x
        //   cur = per_layer_inp_gate @ x  -> gelu -> * per_layer_input[il] -> per_layer_proj -> rms_norm(per_layer_post_norm)
        //   x = pe_in + cur
        let per_layer_w = cfg.per_layer_width;
        let n_layer = cfg.n_layer;
        let pe_in_buf = x.to_vec();
        let mut gate = vec![0.0f32; n_tokens * per_layer_w];
        layer
            .ple_input_gate
            .forward_rows(&self.pool, &pe_in_buf, &mut gate, n_tokens);
        let mut ple_gated = vec![0.0f32; n_tokens * per_layer_w];
        for t in 0..n_tokens {
            let slice_off = t * n_layer * per_layer_w + il * per_layer_w;
            for j in 0..per_layer_w {
                let gv = crate::ops::activation::gelu(gate[t * per_layer_w + j]);
                ple_gated[t * per_layer_w + j] = per_layer_input[slice_off + j] * gv;
            }
        }
        let mut ple_all = vec![0.0f32; n_tokens * n_embd];
        layer
            .ple_projection
            .forward_rows(&self.pool, &ple_gated, &mut ple_all, n_tokens);
        for t in 0..n_tokens {
            let mut tmp = ple_all[t * n_embd..(t + 1) * n_embd].to_vec();
            crate::ops::norm::rms_norm_inplace(&mut tmp, &layer.ple_post_norm, EPS);
            for j in 0..n_embd {
                x[t * n_embd + j] = pe_in_buf[t * n_embd + j] + tmp[j];
            }
        }

        // Step l: layer_scalar applied to full layer output.
        for v in x.iter_mut() {
            *v *= layer.layer_scalar;
        }
        Ok(())
    }
}

/// Apply NeoX-style RoPE in-place using a precomputed cos/sin table.
/// `x` has shape `[head_dim]` for a single head (per-token per-head).
fn apply_rope_neox(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    // NeoX: pair (x[2i], x[2i+1]) with (cos[i], sin[i]).
    // For position p, theta_i = p^(i/p), new x = [x*cos - x_rotated*sin, ...].
    // We split x into two halves: x_first (x[0..half]), x_second (x[half..head_dim]).
    for i in 0..half {
        let x_first = x[i];
        let x_second = x[i + half];
        let c = cos[i];
        let s = sin[i];
        x[i] = x_first * c - x_second * s;
        x[i + half] = x_second * c + x_first * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2x2 F32 projection; the bytes stay owned by the caller.
    fn f32_linear(bytes: &[u8]) -> Linear<'_> {
        Linear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(bytes, GGMLType::F32, 2, 2)),
        }
    }

    /// Four F32 weights as bytes; the bytes stay owned by the caller.
    fn f32_bytes(rows: [f32; 4]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for value in rows {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// A one-layer tower whose weights borrow the caller's bytes.
    fn synthetic_model<'a>(
        zero_bytes: &'a [u8],
        identity_bytes: &'a [u8],
        pool: Arc<ComputePool>,
    ) -> EmbeddingGemmaTextModel<'a> {
        let zero = || f32_linear(zero_bytes);
        let identity = || f32_linear(identity_bytes);
        EmbeddingGemmaTextModel {
            config: EmbeddingGemmaTextConfig {
                n_embd: 2,
                n_layer: 1,
                n_head: 1,
                head_dims: vec![2],
                kv_heads: vec![1],
                rope_freq_base_sliding: 10000.0,
                rope_freq_base_full: 1000000.0,
                n_ff: 2,
                n_vocab: 1,
                per_layer_width: 2,
                n_ctx: 1024,
                sliding_window: SLIDING_WINDOW,
                embedding_dim: EMBEDDING_DIM,
                flavor: TextGgufFlavor::Google,
            },
            pool,
            token_embd: TokenTable::Plain(vec![]),
            text_embproj: zero(),
            per_layer_model_proj: zero(),
            per_layer_proj_norm: vec![1.0; 2],
            output_norm: vec![1.0; 2],
            layers: vec![LayerWeights {
                attn_norm: vec![1.0; 2],
                post_attention_norm: vec![1.0; 2],
                pre_ffn_norm: vec![1.0; 2],
                post_ffn_norm: vec![1.0; 2],
                layer_scalar: 1.0,
                ple_input_gate: zero(),
                ple_projection: zero(),
                ple_post_norm: vec![1.0; 2],
                attn_q: zero(),
                attn_k: zero(),
                attn_v: identity(),
                attn_output: identity(),
                attn_q_norm: vec![1.0; 2],
                attn_k_norm: vec![1.0; 2],
                ffn_gate: zero(),
                ffn_up: zero(),
                ffn_down: zero(),
            }],
            #[cfg(feature = "vulkan")]
            device: std::cell::RefCell::new(None),
        }
    }

    /// 514 tokens, past the 512-wide window, so the boundary is exercised.
    const WINDOW_PROBE_TOKENS: usize = 514;

    fn window_probe_input() -> Vec<f32> {
        let mut hidden = vec![0.0f32; WINDOW_PROBE_TOKENS * 2];
        for token in 0..WINDOW_PROBE_TOKENS {
            hidden[token * 2] = (token as f32) * 0.01;
            hidden[token * 2 + 1] = 1.0 - (token as f32) * 0.002;
        }
        hidden
    }

    #[test]
    fn sliding_attention_keeps_inclusive_boundary_and_masks_distant_token() {
        // The tower's projections are [n_out, n_in] rows of F32 weights, and
        // the weights borrow their bytes, so the bytes outlive the model.
        let zero_bytes = f32_bytes([0.0; 4]);
        let identity_bytes = f32_bytes([1.0, 0.0, 0.0, 1.0]);
        let model = synthetic_model(&zero_bytes, &identity_bytes, Arc::new(ComputePool::new(8)));
        // Uniform QK scores make a distant nonzero value directly observable.
        let mut hidden = [1.0, 0.0].repeat(WINDOW_PROBE_TOKENS);
        hidden[1026..].copy_from_slice(&[0.0, 1.0]);
        model
            .forward_layer(0, &mut hidden, &vec![0.0; WINDOW_PROBE_TOKENS * 2])
            .unwrap();
        assert_eq!(hidden[1], 0.0, "position 0 must exclude position 513");
        assert!(
            hidden[3] > 0.0,
            "position 1 must include position 513 at distance 512"
        );
    }

    #[test]
    fn attention_is_bit_identical_across_pool_widths() {
        // The query rows go to the pool, so the same forward must produce the
        // same bits at any pool width: every (token, head) pair is computed
        // by one worker, and the window keeps the reduction order.
        let zero_bytes = f32_bytes([0.0; 4]);
        let identity_bytes = f32_bytes([1.0, 0.0, 0.0, 1.0]);
        let mut reference: Option<Vec<u32>> = None;
        for threads in [1usize, 2, 8] {
            let mut model = synthetic_model(
                &zero_bytes,
                &identity_bytes,
                Arc::new(ComputePool::new(threads)),
            );
            // Q and K become the identity, so the scores depend on the hidden
            // state instead of being uniform.
            model.layers[0].attn_q = f32_linear(&identity_bytes);
            model.layers[0].attn_k = f32_linear(&identity_bytes);
            let mut hidden = window_probe_input();
            model
                .forward_layer(0, &mut hidden, &vec![0.0; WINDOW_PROBE_TOKENS * 2])
                .unwrap();
            let bits: Vec<u32> = hidden.iter().map(|value| value.to_bits()).collect();
            match &reference {
                None => {
                    assert!(
                        bits.iter().any(|value| *value != 0),
                        "the probe must not be all zeros"
                    );
                    reference = Some(bits);
                }
                Some(expected) => assert_eq!(
                    &bits, expected,
                    "pool width {threads} changed the attention bits"
                ),
            }
        }
    }

    #[test]
    fn float_weights_preserve_row_order_and_bits() {
        let bits: [u32; 6] = [
            0x80000000, 0x7fc12345, 1, 0x3f800000, 0xbf800000, 0x7f800000,
        ];
        let raw: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let decoded = dequant_to_f32(&raw, GGMLType::F32, 2, 3).unwrap();
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bits
        );

        let bits: [u16; 6] = [0x8000, 0x7fc1, 1, 0x3f80, 0xbf80, 0x7f80];
        let raw: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let decoded = dequant_to_f32(&raw, GGMLType::BF16, 2, 3).unwrap();
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bits.map(|v| (v as u32) << 16)
        );
    }

    #[test]
    fn float_weights_reject_incomplete_and_trailing_payloads() {
        for (qtype, bytes) in [(GGMLType::F32, 24), (GGMLType::BF16, 12)] {
            for len in [bytes - 1, bytes + 1] {
                assert!(dequant_to_f32(&vec![0; len], qtype, 2, 3).is_err());
            }
        }
    }

    #[test]
    fn q8_weights_decode_fp16_scale_and_separate_rows() {
        let mut raw = Vec::new();
        for scale in [0.5, 2.0] {
            raw.extend(half::f16::from_f32(scale).to_bits().to_le_bytes());
            raw.extend((-16i8..16).map(|v| v as u8));
        }
        let values = dequant_to_f32(&raw, GGMLType::Q8_0, 32, 2).unwrap();
        let expected: Vec<_> = [0.5f32, 2.0]
            .into_iter()
            .flat_map(|scale| (-16..16).map(move |v| (v as f32 * scale).to_bits()))
            .collect();
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
        );
    }
}
