//! GGUF → shared hybrid trunk weight loading.
//!
//! `Qwen35Model::from_source` accepts Qwen3.5 only. `Edge0Model` loads the
//! same attention/SSM trunk and keeps its MoE weights in `models::edge0`.
//! The shared loader reads a GGUF `TensorSource` and builds
//! `Qwen35LayerWeights` rows, one per layer. Recurrent (Mamba) layers only
//! fill the SSM field group; dense (attention) layers only fill the
//! attention field group — see `config.is_recurrent`.
//!
//! `load_weight` and `load_weight_f32` are the per-tensor helpers used
//! by `from_source`. They are `pub(crate)` because they are only useful
//! inside this module's loading path.

use super::config::Qwen35Config;
use super::qwen4_qsa::QsaWeights;
use crate::core::tensor::{GGMLType, MetaValue, TensorSource};
use crate::models::edge0::weights::load_affine;
use crate::ops::kernel::{QuantizedTensor, Weight};
#[cfg(feature = "vulkan")]
use crate::vulkan::qwen35::Qwen35VulkanSession;

// =============================================================================
// Model + Layer-weight structs
// =============================================================================

/// All weights for a single Qwen3.5 layer.
///
/// The `Option` fields distinguish dense-attention layers (which fill
/// `wq`/`wk`/`wv`/`wo`/`attn_q_norm`/`attn_k_norm`) from recurrent (Mamba
/// SSM) layers (which fill `wqkv`/`wqkv_gate`/`ssm_*`). `config.is_recurrent`
/// selects which group is active.
pub struct Qwen35LayerWeights<'a> {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    /// Qwen4 hyper-connection / PLE / merged-projection weights. `None` on
    /// Qwen3.5 and Edge0 layers, where the plain norms above carry the graph.
    pub qwen4: Option<Qwen4LayerWeights<'a>>,
    pub wq: Option<Weight<'a>>,
    pub wk: Option<Weight<'a>>,
    pub wv: Option<Weight<'a>>,
    pub wo: Option<Weight<'a>>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub wqkv: Option<Weight<'a>>,
    pub wqkv_gate: Option<Weight<'a>>,
    pub ssm_conv1d: Option<Vec<f32>>,
    pub ssm_dt: Option<Vec<f32>>,
    pub ssm_a: Option<Vec<f32>>,
    pub ssm_beta: Option<Weight<'a>>,
    pub ssm_alpha: Option<Weight<'a>>,
    pub ssm_norm: Option<Vec<f32>>,
    pub ssm_out: Option<Weight<'a>>,
    /// Dense SwiGLU FFN. Absent on MoE-only towers (`qwen35moe`), where every
    /// layer routes through experts instead and the weights are unused.
    pub ffn_gate: Option<Weight<'a>>,
    pub ffn_up: Option<Weight<'a>>,
    pub ffn_down: Option<Weight<'a>>,
    pub moe: Option<Qwen35MoeWeights<'a>>,
}

/// The MTP (multi-token prediction) head of a Qwen3.5 checkpoint.
///
/// The block sits right after the main stack (`blk.{n_layer_impl}`) and is a
/// full-attention decoder block plus the `nextn` tensors that turn it into a
/// draft head: it takes the main model's last hidden state and the embedding
/// of the next token, and predicts the token after that.
///
/// llama.cpp builds the same graph (`src/models/qwen35.cpp::graph_mtp`):
///
/// ```text
/// concat(RMSNorm(embed(next_token), nextn.enorm), RMSNorm(h_last, nextn.hnorm))
///     -> nextn.eh_proj -> one attention block -> shared_head(shared_head_norm(.))
/// ```
///
/// `nextn.embed_tokens`, `nextn.shared_head_head` and `nextn.shared_head_norm`
/// are optional upstream: without them the main model's embedding, output
/// weight and output norm are used instead.
pub struct MtpWeights<'a> {
    /// The block's own attention and FFN weights: a dense Qwen3.5 layer.
    pub layer: Qwen35LayerWeights<'a>,
    /// `[n_embd, 2 * n_embd]`: fuses the normalized embedding and the
    /// normalized hidden state.
    pub eh_proj: Weight<'a>,
    /// `[n_embd]`: normalizes the token embedding.
    pub enorm: Vec<f32>,
    /// `[n_embd]`: normalizes the hidden state.
    pub hnorm: Vec<f32>,
    /// `[n_embd, n_vocab]`: the draft head. `None` means the main model's
    /// output weight is used.
    pub shared_head_head: Option<Weight<'a>>,
    /// `[n_embd]`: the draft head's norm. `None` means the main model's
    /// output norm is used.
    pub shared_head_norm: Option<Vec<f32>>,
}

/// Load the MTP head, if the checkpoint has one.
///
/// The head is identified the way upstream's
/// `common_speculative_types_from_gguf` identifies it: the block after the
/// main stack carries `nextn.eh_proj`.
pub(crate) fn load_mtp_weights<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    block: usize,
) -> Result<Option<MtpWeights<'a>>, String> {
    let prefix = format!("blk.{block}.nextn.");
    if source
        .tensor_info(&format!("{prefix}eh_proj.weight"))
        .is_none()
    {
        return Ok(None);
    }
    let need = |name: &str| -> Result<Weight<'a>, String> {
        load_weight(source, name).ok_or_else(|| format!("Missing {name}"))
    };
    let need_f32 = |name: &str| -> Result<Vec<f32>, String> {
        load_weight_f32(source, name).ok_or_else(|| format!("Missing {name}"))
    };
    let layer = Qwen35LayerWeights {
        attn_norm: need_f32(&format!("blk.{block}.attn_norm.weight"))?,
        attn_post_norm: need_f32(&format!("blk.{block}.post_attention_norm.weight"))?,
        qwen4: None,
        wq: Some(need(&format!("blk.{block}.attn_q.weight"))?),
        wk: Some(need(&format!("blk.{block}.attn_k.weight"))?),
        wv: Some(need(&format!("blk.{block}.attn_v.weight"))?),
        wo: Some(need(&format!("blk.{block}.attn_output.weight"))?),
        attn_q_norm: Some(need_f32(&format!("blk.{block}.attn_q_norm.weight"))?),
        attn_k_norm: Some(need_f32(&format!("blk.{block}.attn_k_norm.weight"))?),
        wqkv: None,
        wqkv_gate: None,
        ssm_conv1d: None,
        ssm_dt: None,
        ssm_a: None,
        ssm_beta: None,
        ssm_alpha: None,
        ssm_norm: None,
        ssm_out: None,
        ffn_gate: Some(need(&format!("blk.{block}.ffn_gate.weight"))?),
        ffn_up: Some(need(&format!("blk.{block}.ffn_up.weight"))?),
        ffn_down: Some(need(&format!("blk.{block}.ffn_down.weight"))?),
        moe: None,
    };
    let eh_proj = need(&format!("{prefix}eh_proj.weight"))?;
    // The projection consumes the embedding and the hidden state side by
    // side, so its input is twice the model width.
    if eh_proj.n_in != 2 * layer.wq.as_ref().unwrap().n_in {
        return Err(format!(
            "{prefix}eh_proj.weight: expected an input of {} columns, got {}",
            2 * layer.wq.as_ref().unwrap().n_in,
            eh_proj.n_in
        ));
    }
    Ok(Some(MtpWeights {
        layer,
        eh_proj,
        enorm: need_f32(&format!("{prefix}enorm.weight"))?,
        hnorm: need_f32(&format!("{prefix}hnorm.weight"))?,
        shared_head_head: load_weight(source, &format!("{prefix}shared_head_head.weight")),
        shared_head_norm: load_weight_f32(source, &format!("{prefix}shared_head_norm.weight")),
    }))
}

/// Qwen4's appended attention/MoE block and its separate draft-head mixer.
pub(crate) struct Qwen4MtpWeights<'a> {
    pub(crate) layer: Qwen35LayerWeights<'a>,
    pub(crate) eh_proj: Weight<'a>,
    pub(crate) enorm: Vec<f32>,
    /// Stream-major `[n_embd, hc]` gamma, flattened.
    pub(crate) hnorm: Vec<f32>,
    pub(crate) hc_head_norm: Vec<f32>,
    pub(crate) hc_head_down: Weight<'a>,
    pub(crate) hc_head_up: Weight<'a>,
}

/// Qwen4 hyper-connection / PLE / merged-projection tensors for one layer.
///
/// The hyper-connection mixer replaces both layer norms: it owns a grouped
/// RMS gamma per stream plus a low-rank mix and a per-stream injection. The
/// linear-attention layers additionally merge the qkv+gate and beta+alpha
/// projections, and the single PLE layer owns the n-gram hash projection.
pub struct Qwen4LayerWeights<'a> {
    /// `[hc * n_embd]`, laid out stream-major.
    pub hc_attn_norm: Vec<f32>,
    /// `[hc * n_embd, hc_low_rank]` — first half of the merged
    /// `hc_attn_down_inject` tensor.
    pub hc_attn_down: Weight<'a>,
    /// `[hc * n_embd, hc]` — second half of the same tensor.
    pub hc_attn_inject: Weight<'a>,
    /// `[hc_low_rank, hc * n_embd]`.
    pub hc_attn_up: Weight<'a>,
    pub hc_ffn_norm: Vec<f32>,
    pub hc_ffn_down: Weight<'a>,
    pub hc_ffn_inject: Weight<'a>,
    pub hc_ffn_up: Weight<'a>,
    pub ple_key: Option<Weight<'a>>,
    pub ple_value: Option<Weight<'a>>,
    pub ple_norm_key: Option<Vec<f32>>,
    pub ple_norm_query: Option<Vec<f32>>,
    pub ple_norm_conv: Option<Vec<f32>>,
    /// `[ple_conv_kernel, hc * n_embd]` depthwise conv weights.
    pub ple_conv1d: Option<Vec<f32>>,
    /// Sparse-attention indexer weights for compressed dense layers.
    pub(crate) qsa: Option<QsaWeights<'a>>,
}

/// Global Qwen4 tensors outside the per-layer blocks.
pub struct Qwen4TrunkWeights<'a> {
    /// Final hyper-connection mixer, acting as the output norm.
    pub hc_head_norm: Vec<f32>,
    pub hc_head_down: Weight<'a>,
    pub hc_head_up: Weight<'a>,
    /// `[ple_row_dim, ple_rows]` n-gram hash table, gathered per token.
    pub per_layer_tok_embd: Option<Weight<'a>>,
    /// FP8 checkpoints keep a per-tensor scale on the hash table.
    pub per_layer_tok_embd_scale: Option<f32>,
}

/// MoE weights for `qwen35moe`.
///
/// Experts are kept as one borrowed slice per projection rather than 3 *
/// `n_expert` eager `Weight`s: a 40-layer 256-expert model would otherwise build
/// 30 720 kernels up front for a path that only ever touches `n_expert_used`
/// of them per token. Each expert's matrix is a contiguous block inside the 3-D
/// GGUF tensor, so an expert is a sub-slice at a fixed stride.
pub struct Qwen35MoeWeights<'a> {
    /// Router: `[n_expert, n_embd]` (ggml dims `[n_embd, n_expert]`).
    pub gate_inp: Weight<'a>,
    pub up_exps: &'a [u8],
    pub gate_exps: &'a [u8],
    pub down_exps: &'a [u8],
    pub up_type: GGMLType,
    pub gate_type: GGMLType,
    pub down_type: GGMLType,
    /// Qwen4 routes BF16 matrices through the same input precision as
    /// standalone BF16 projections; the dot still uses native SIMD.
    pub(crate) round_bf16_expert_input: bool,
    pub n_expert: usize,
    pub n_ff_exp: usize,
    pub n_embd: usize,
    /// Bytes per expert for each projection.
    pub stride_up: usize,
    pub stride_gate: usize,
    pub stride_down: usize,
    /// Shared expert; `None` when the checkpoint has none.
    pub gate_inp_shexp: Option<Vec<f32>>,
    pub up_shexp: Option<Weight<'a>>,
    pub gate_shexp: Option<Weight<'a>>,
    pub down_shexp: Option<Weight<'a>>,
}

impl<'a> Qwen35MoeWeights<'a> {
    /// `[n_ff_exp, n_embd]` for expert `e`, matching ggml's
    /// `ffn_up_exps` (`[n_embd, n_ff_exp, n_expert]`).
    pub fn up(&self, e: usize) -> Weight<'a> {
        self.view(
            self.up_exps,
            self.up_type,
            self.stride_up,
            e,
            self.n_embd,
            self.n_ff_exp,
        )
    }

    pub fn gate(&self, e: usize) -> Weight<'a> {
        self.view(
            self.gate_exps,
            self.gate_type,
            self.stride_gate,
            e,
            self.n_embd,
            self.n_ff_exp,
        )
    }

    /// `[n_embd, n_ff_exp]` for expert `e`, matching ggml's
    /// `ffn_down_exps` (`[n_ff_exp, n_embd, n_expert]`).
    pub fn down(&self, e: usize) -> Weight<'a> {
        self.view(
            self.down_exps,
            self.down_type,
            self.stride_down,
            e,
            self.n_ff_exp,
            self.n_embd,
        )
    }

    fn view(
        &self,
        data: &'a [u8],
        ggml_type: GGMLType,
        stride: usize,
        e: usize,
        n_in: usize,
        n_out: usize,
    ) -> Weight<'a> {
        let start = e * stride;
        let slice = data.get(start..start + stride).unwrap_or(&data[..0]);
        let mut weight =
            Weight::from_quantized(QuantizedTensor::from_bytes(slice, ggml_type, n_in, n_out));
        if self.round_bf16_expert_input && ggml_type == GGMLType::BF16 {
            // The BF16 storage and activation contract are separate. ggml
            // narrows both MUL_MAT and MUL_MAT_ID activations at this boundary.
            weight.kernel = Box::new(crate::ops::kernel::bf16::BF16Kernel::with_rounded_input(
                slice,
            ));
        }
        weight
    }
}

/// Shared Qwen3.5/Edge0 attention and SSM weights + parsed config.
///
/// Qwen3.5 exposes this as `Qwen35Model`; Edge0 composes it with MoE weights.
pub struct HybridTrunk<'a> {
    pub config: Qwen35Config,
    /// Interleave the temporal and spatial RoPE frequency pairs for image tokens.
    pub interleaved_mrope: bool,
    pub tok_embd: Weight<'a>,
    pub output_norm: Vec<f32>,
    pub output_weight: Weight<'a>,
    pub layers: Vec<Qwen35LayerWeights<'a>>,
    /// The MTP (multi-token prediction) head, when the checkpoint carries
    /// one: the block after the main stack with the `nextn` tensors that
    /// turn it into a draft head. `None` for a checkpoint without it.
    pub mtp: Option<MtpWeights<'a>>,
    /// Qwen4-only global tensors (final hyper-connection mixer and PLE table).
    pub qwen4: Option<Qwen4TrunkWeights<'a>>,
    /// Qwen4's optional appended draft block, not part of the main stack.
    pub(crate) qwen4_mtp: Option<Qwen4MtpWeights<'a>>,
    /// Optional classification head (cross-encoder / NLI), loaded when the
    /// GGUF carries `cls.output.weight` (and optionally `cls.output.bias`).
    /// The shape is `[n_embd, num_labels]` so the same `Weight` matmul used
    /// by `qwen3::trunk::weights::score_logits` works here; the bias, when
    /// present, is a separate `Vec<f32>` of length `num_labels`.
    pub cls_score: Option<Weight<'a>>,
    pub cls_score_bias: Vec<f32>,
    #[cfg(feature = "vulkan")]
    pub(crate) tiled_q8_prefill: bool,
    /// Lazily-initialized Vulkan session. Built on the first decode token
    /// after `--gpu` enables the global Vulkan context. `None` means CPU
    /// fallback (no eligible GPU or Vulkan init failed).
    #[cfg(feature = "vulkan")]
    pub(crate) gpu: Option<Qwen35VulkanSession>,
    /// The source mapping, kept for Vulkan's read-only file-page imports.
    #[cfg(feature = "vulkan")]
    pub(crate) mapped_file: Option<std::sync::Arc<memmap2::Mmap>>,
}

/// Qwen3.5 uses the shared hybrid trunk without architecture-specific weights.
pub type Qwen35Model<'a> = HybridTrunk<'a>;

// Convenience alias so that `impl Qwen35Model { fn from_source(...) }` in
// `weights.rs` and `impl Qwen35Model { fn forward(...) }` in `forward.rs`
// can refer to a common TensorSource without redundant imports.
pub(crate) type Source<'a> = &'a dyn TensorSource;

/// The formats a qwen35 matrix tensor ships in.
const MATRIX_FORMATS: &[GGMLType] = &[
    GGMLType::F32,
    GGMLType::F16,
    GGMLType::BF16,
    GGMLType::Q8_0,
    GGMLType::Q4_0,
    GGMLType::Q4_1,
    GGMLType::Q4K,
    GGMLType::Q5K,
    GGMLType::Q6K,
    // Unsloth dynamic quants mix these into the same file; the kernels exist
    // in ops::kernel and the Qwen3.5 loader already accepts the K-quants.
    GGMLType::Q2K,
    GGMLType::Q3K,
    GGMLType::IQ4_NL,
    GGMLType::IQ4_XS,
];

/// Load a quantized weight (F32/F16/Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K) into a
/// `Weight` borrowing the GGUF bytes. Returns `None` if the tensor is
/// missing or the dtype is not supported (with a stderr warning).
pub(crate) fn load_weight<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    name: &str,
) -> Option<Weight<'a>> {
    let ti = source.tensor_info(name)?;
    let data = source.tensor_slice(name)?;

    if ti.ggml_type == GGMLType::I32 {
        // The affine tensors are not matrices: they carry their own layout.
        return match load_affine(source, name, None) {
            Ok(weight) => Some(weight),
            Err(error) => {
                eprintln!("WARNING: {error}");
                None
            }
        };
    }

    // The matrix shape comes from the tensor: the first dimension is the
    // row length, and the number of rows is the product of the rest.
    let (&n_in, rows) = ti.dims.split_first()?;
    let n_in = usize::try_from(n_in).ok()?;
    let n_out = rows
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))?;

    match crate::core::tensor::load_weight_any(source, name, n_in, n_out, Some(MATRIX_FORMATS)) {
        Ok(mut weight) => {
            if ti.ggml_type == GGMLType::BF16 {
                // The qwen35 family follows llama.cpp's BF16 activation and
                // accumulation contract, which the default kernel is not.
                weight.kernel =
                    Box::new(crate::ops::kernel::bf16::BF16Kernel::with_bf16_input(data));
            }
            Some(weight)
        }
        Err(error) => {
            eprintln!("WARNING: {error}");
            None
        }
    }
}

/// Load an F32-or-F16 norm/bias tensor into an owned `Vec<f32>`. Used for
/// non-matmul tensors (norms, biases, conv1d, dt.bias, A-log).
/// Load a contiguous row range of a matrix tensor as its own `Weight`.
///
/// The converter writes merged projections (`attn_qkv_gate`,
/// `ssm_beta_alpha`) as one matrix so the reference performs one matmul;
/// the Rust forward needs the two halves separately, so this slices whole
/// quantized rows out of the mmap-backed payload.
fn load_split_weight<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    name: &str,
    row_offset: usize,
    rows: usize,
) -> Option<Weight<'a>> {
    let ti = source.tensor_info(name)?;
    let data = source.tensor_slice(name)?;
    if !QuantizedTensor::supports(ti.ggml_type) || ti.checked_nbytes() != Some(data.len() as u64) {
        return None;
    }
    let n_in = *ti.dims.first()? as usize;
    let total_rows = ti.dims[1..].iter().product::<u64>() as usize;
    if row_offset.checked_add(rows)? > total_rows {
        eprintln!("WARNING: {name}: row range {row_offset}..+{rows} exceeds {total_rows}");
        return None;
    }
    let row_bytes = ti.ggml_type.nbytes(n_in);
    let start = row_offset.checked_mul(row_bytes)?;
    let end = start.checked_add(rows.checked_mul(row_bytes)?)?;
    let slice = data.get(start..end)?;
    Some(Weight::from_quantized(QuantizedTensor::from_bytes(
        slice,
        ti.ggml_type,
        n_in,
        rows,
    )))
}

/// Bind one Qwen4 layer's hyper-connection / PLE / merged-projection tensors.
fn load_qwen4_layer<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    layer: usize,
    config: &Qwen35Config,
    params: &super::config::Qwen4Params,
    is_recr: bool,
) -> Result<Qwen4LayerWeights<'a>, String> {
    let need_w = |name: &str| -> Result<Weight<'a>, String> {
        load_weight(source, name).ok_or_else(|| format!("Missing or unsupported {name}"))
    };
    let need_f32 = |name: &str| -> Result<Vec<f32>, String> {
        load_weight_f32(source, name).ok_or_else(|| format!("Missing {name}"))
    };
    let prefix = format!("blk.{layer}");
    let hc_dim = params.hc * config.n_embd;
    let is_mtp = layer == config.n_layer_impl();
    if is_mtp {
        let merged_rows = params
            .hc_low_rank
            .checked_add(params.hc)
            .ok_or("Qwen4 MTP merged mixer width overflow")?;
        for kind in ["attn", "ffn"] {
            crate::core::tensor::require_tensor_meta(
                source,
                &format!("{prefix}.hc_{kind}_down_inject.weight"),
                &[hc_dim as u64, merged_rows as u64],
                MATRIX_FORMATS,
            )?;
        }
    }
    let hc_norm = |kind: &str| {
        let name = format!("{prefix}.hc_{kind}_norm.weight");
        if is_mtp {
            load_qwen4_mtp_norm(
                source,
                &name,
                &[config.n_embd as u64, params.hc as u64],
                Some(hc_dim),
            )
        } else {
            need_f32(&name)
        }
    };
    let hc_up = |kind: &str| {
        let name = format!("{prefix}.hc_{kind}_up.weight");
        if is_mtp {
            load_qwen4_mtp_matrix(source, &name, params.hc_low_rank, hc_dim)
        } else {
            need_w(&name)
        }
    };

    let hc_attn_norm = hc_norm("attn")?;
    let hc_attn_down = load_split_weight(
        source,
        &format!("{prefix}.hc_attn_down_inject.weight"),
        0,
        params.hc_low_rank,
    )
    .ok_or_else(|| format!("Missing {prefix}.hc_attn_down_inject.weight"))?;
    let hc_attn_inject = load_split_weight(
        source,
        &format!("{prefix}.hc_attn_down_inject.weight"),
        params.hc_low_rank,
        params.hc,
    )
    .ok_or_else(|| format!("Missing {prefix}.hc_attn_down_inject.weight"))?;
    let hc_attn_up = hc_up("attn")?;
    let hc_ffn_norm = hc_norm("ffn")?;
    let hc_ffn_down = load_split_weight(
        source,
        &format!("{prefix}.hc_ffn_down_inject.weight"),
        0,
        params.hc_low_rank,
    )
    .ok_or_else(|| format!("Missing {prefix}.hc_ffn_down_inject.weight"))?;
    let hc_ffn_inject = load_split_weight(
        source,
        &format!("{prefix}.hc_ffn_down_inject.weight"),
        params.hc_low_rank,
        params.hc,
    )
    .ok_or_else(|| format!("Missing {prefix}.hc_ffn_down_inject.weight"))?;
    let hc_ffn_up = hc_up("ffn")?;

    for (name, weight, n_in, n_out) in [
        (
            format!("{prefix}.hc_attn_down_inject.weight"),
            &hc_attn_down,
            hc_dim,
            params.hc_low_rank,
        ),
        (
            format!("{prefix}.hc_attn_inject"),
            &hc_attn_inject,
            hc_dim,
            params.hc,
        ),
        (
            format!("{prefix}.hc_attn_up.weight"),
            &hc_attn_up,
            params.hc_low_rank,
            hc_dim,
        ),
        (
            format!("{prefix}.hc_ffn_down_inject.weight"),
            &hc_ffn_down,
            hc_dim,
            params.hc_low_rank,
        ),
        (
            format!("{prefix}.hc_ffn_inject"),
            &hc_ffn_inject,
            hc_dim,
            params.hc,
        ),
        (
            format!("{prefix}.hc_ffn_up.weight"),
            &hc_ffn_up,
            params.hc_low_rank,
            hc_dim,
        ),
    ] {
        if weight.n_in != n_in || weight.n_out != n_out {
            return Err(format!(
                "{name}: got [{}, {}], expected [{n_in}, {n_out}]",
                weight.n_in, weight.n_out
            ));
        }
    }
    if hc_attn_norm.len() != hc_dim || hc_ffn_norm.len() != hc_dim {
        return Err(format!(
            "{prefix} hyper-connection norm width: attn={} ffn={}, expected {hc_dim}",
            hc_attn_norm.len(),
            hc_ffn_norm.len()
        ));
    }

    let is_ple = !is_mtp && params.ple_layer == Some(layer);
    let (ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d) = if is_ple {
        let key = need_w(&format!("{prefix}.ple_key.weight"))?;
        let value = need_w(&format!("{prefix}.ple_value.weight"))?;
        if key.n_in != params.ple_total_width() || key.n_out != hc_dim {
            return Err(format!(
                "{prefix}.ple_key.weight: got [{}, {}], expected [{}, {hc_dim}]",
                key.n_in,
                key.n_out,
                params.ple_total_width()
            ));
        }
        if value.n_in != params.ple_total_width() || value.n_out != config.n_embd {
            return Err(format!(
                "{prefix}.ple_value.weight: got [{}, {}], expected [{}, {}]",
                value.n_in,
                value.n_out,
                params.ple_total_width(),
                config.n_embd
            ));
        }
        let norm_key = need_f32(&format!("{prefix}.ple_norm_key.weight"))?;
        let norm_query = need_f32(&format!("{prefix}.ple_norm_query.weight"))?;
        let norm_conv = need_f32(&format!("{prefix}.ple_norm_conv.weight"))?;
        if norm_key.len() != hc_dim || norm_query.len() != hc_dim || norm_conv.len() != hc_dim {
            return Err(format!(
                "{prefix} PLE norm width mismatch, expected {hc_dim}"
            ));
        }
        let conv = need_f32(&format!("{prefix}.ple_conv1d.weight"))?;
        if conv.len() != params.ple_conv_kernel * hc_dim {
            return Err(format!(
                "{prefix}.ple_conv1d.weight: {} values, expected {}",
                conv.len(),
                params.ple_conv_kernel * hc_dim
            ));
        }
        (
            Some(key),
            Some(value),
            Some(norm_key),
            Some(norm_query),
            Some(norm_conv),
            Some(conv),
        )
    } else {
        (None, None, None, None, None, None)
    };

    Ok(Qwen4LayerWeights {
        hc_attn_norm,
        hc_attn_down,
        hc_attn_inject,
        hc_attn_up,
        hc_ffn_norm,
        hc_ffn_down,
        hc_ffn_inject,
        hc_ffn_up,
        ple_key,
        ple_value,
        ple_norm_key,
        ple_norm_query,
        ple_norm_conv,
        ple_conv1d,
        qsa: if !is_recr && params.compress_ratios[layer] > 0 {
            Some(QsaWeights::load(source, layer, config, params)?)
        } else {
            None
        },
    })
}

fn load_qwen4_mtp_matrix<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Weight<'a>, String> {
    crate::core::tensor::require_tensor_meta(
        source,
        name,
        &[n_in as u64, n_out as u64],
        MATRIX_FORMATS,
    )?;
    load_weight(source, name).ok_or_else(|| format!("Invalid tensor data: {name}"))
}

fn load_qwen4_mtp_norm<S: TensorSource + ?Sized>(
    source: &S,
    name: &str,
    dims: &[u64],
    flat_len: Option<usize>,
) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != dims && !flat_len.is_some_and(|len| info.dims == [len as u64]) {
        return Err(format!(
            "Invalid tensor {name}: shape {:?}; expected {dims:?}",
            info.dims
        ));
    }
    let values = crate::core::tensor::optional_f32_values(source, name)?
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("Invalid tensor {name}: non-finite norm weights"));
    }
    Ok(values)
}

fn load_qwen4_mtp<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    config: &Qwen35Config,
    params: &super::config::Qwen4Params,
    load_layer: impl FnOnce(usize) -> Result<Qwen35LayerWeights<'a>, String>,
) -> Result<Option<Qwen4MtpWeights<'a>>, String> {
    // TensorSource exposes point lookups only. Probe all known nextn and
    // block weights, not just eh_proj: a partial export must not look stripped.
    const BLOCK_TENSORS: &[&str] = &[
        "nextn.eh_proj.weight",
        "nextn.enorm.weight",
        "nextn.hnorm.weight",
        "nextn.hc_head_norm.weight",
        "nextn.hc_head_down.weight",
        "nextn.hc_head_up.weight",
        "hc_attn_norm.weight",
        "hc_attn_down_inject.weight",
        "hc_attn_up.weight",
        "hc_attn_down.weight",
        "hc_attn_inject.weight",
        "hc_ffn_norm.weight",
        "hc_ffn_down_inject.weight",
        "hc_ffn_up.weight",
        "hc_ffn_down.weight",
        "hc_ffn_inject.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_qkv.weight",
        "indexer.q_proj.weight",
        "indexer.k_proj.weight",
        "indexer.q_norm.weight",
        "indexer.k_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_gate_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_inp_shexp.weight",
        "ffn_gate_inp_shexp",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ];
    let block = config.n_layer_impl();
    if !(block..config.n_layer).any(|i| {
        BLOCK_TENSORS
            .iter()
            .any(|suffix| source.tensor_info(&format!("blk.{i}.{suffix}")).is_some())
    }) {
        return Ok(None);
    }
    if config.n_nextn != 1 {
        return Err(format!(
            "Qwen4 MTP requires one appended block, got {}",
            config.n_nextn
        ));
    }

    let hc_dim = params
        .hc
        .checked_mul(config.n_embd)
        .ok_or("Qwen4 MTP HC width overflow")?;
    let eh_dim = config
        .n_embd
        .checked_mul(2)
        .ok_or("Qwen4 MTP projection width overflow")?;
    let ratio = params
        .compress_ratios
        .get(block)
        .copied()
        .ok_or_else(|| format!("Missing Qwen4 MTP compress ratio at block {block}"))?;
    if ratio > 0
        && (config.rope_dimension_count > params.indexer_head_dim
            || config.rope_dimension_count % 2 != 0)
    {
        return Err(format!(
            "blk.{block}: Qwen4 MTP QSA RoPE width {} must be even and at most indexer.key_length={}",
            config.rope_dimension_count, params.indexer_head_dim
        ));
    }

    let prefix = format!("blk.{block}.nextn");
    let matrix = |name, n_in, n_out| {
        load_qwen4_mtp_matrix(source, &format!("{prefix}.{name}.weight"), n_in, n_out)
    };
    let norm = |name, dims: &[u64], flat_len| {
        load_qwen4_mtp_norm(source, &format!("{prefix}.{name}.weight"), dims, flat_len)
    };
    let hc_dims = [config.n_embd as u64, params.hc as u64];
    Ok(Some(Qwen4MtpWeights {
        eh_proj: matrix("eh_proj", eh_dim, config.n_embd)?,
        enorm: norm("enorm", &[config.n_embd as u64], None)?,
        hnorm: norm("hnorm", &hc_dims, Some(hc_dim))?,
        hc_head_norm: norm("hc_head_norm", &hc_dims, Some(hc_dim))?,
        hc_head_down: matrix("hc_head_down", hc_dim, params.hc_low_rank)?,
        hc_head_up: matrix("hc_head_up", params.hc_low_rank, hc_dim)?,
        layer: load_layer(block).map_err(|e| format!("Qwen4 MTP block {block}: {e}"))?,
    }))
}

/// Bind one layer's MoE tensors.
///
/// Each projection is a 3-D GGUF tensor with the expert axis last, so expert
/// `e` is a contiguous block at `e * bytes_per_expert`.
fn load_moe_weights<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    layer: usize,
    moe: super::config::Qwen35Moe,
    n_embd_cfg: usize,
    round_bf16_expert_input: bool,
) -> Result<Qwen35MoeWeights<'a>, String> {
    let need = |name: &str| -> Result<&'a [u8], String> {
        source
            .tensor_slice(name)
            .ok_or_else(|| format!("Missing {name}"))
    };
    let info = |name: &str| -> Result<&'a crate::core::tensor::TensorInfo, String> {
        source
            .tensor_info(name)
            .ok_or_else(|| format!("Missing {name}"))
    };

    let up_name = format!("blk.{layer}.ffn_up_exps.weight");
    let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let down_name = format!("blk.{layer}.ffn_down_exps.weight");

    let up_info = info(&up_name)?;
    if up_info.dims.len() != 3 {
        return Err(format!(
            "{up_name}: expected [n_embd, n_ff_exp, n_expert], got {:?}",
            up_info.dims
        ));
    }
    let n_embd = up_info.dims[0] as usize;
    let n_ff_exp = up_info.dims[1] as usize;
    let n_expert = up_info.dims[2] as usize;
    if n_embd != n_embd_cfg || n_ff_exp != moe.n_ff_exp || n_expert != moe.n_expert {
        return Err(format!(
            "{up_name}: got [{n_embd}, {n_ff_exp}, {n_expert}], config says \
             [{n_embd_cfg}, {}, {}]",
            moe.n_ff_exp, moe.n_expert
        ));
    }
    // ggml stores the expert axis last and contiguous, so a 3-D tensor is
    // `n_expert` back-to-back copies of one expert's matrix.
    let gate_info = info(&gate_name)?;
    let down_info = info(&down_name)?;
    for (name, tensor, dims) in [
        (
            &up_name,
            up_info,
            [n_embd as u64, n_ff_exp as u64, n_expert as u64],
        ),
        (
            &gate_name,
            gate_info,
            [n_embd as u64, n_ff_exp as u64, n_expert as u64],
        ),
        (
            &down_name,
            down_info,
            [n_ff_exp as u64, n_embd as u64, n_expert as u64],
        ),
    ] {
        if !QuantizedTensor::supports(tensor.ggml_type) {
            return Err(format!(
                "{name}: unsupported expert format {:?}",
                tensor.ggml_type
            ));
        }
        if tensor.dims != dims || tensor.checked_nbytes() != Some(need(name)?.len() as u64) {
            return Err(format!(
                "{name}: invalid expert shape or payload; expected {dims:?}"
            ));
        }
    }
    let stride_up = up_info.ggml_type.nbytes(n_embd * n_ff_exp);
    let stride_gate = gate_info.ggml_type.nbytes(n_embd * n_ff_exp);
    let stride_down = down_info.ggml_type.nbytes(n_ff_exp * n_embd);

    let gate_inp = load_weight(source, &format!("blk.{layer}.ffn_gate_inp.weight"))
        .ok_or_else(|| format!("Missing blk.{layer}.ffn_gate_inp.weight"))?;
    if gate_inp.n_in != n_embd || gate_inp.n_out != n_expert {
        return Err(format!(
            "blk.{layer}.ffn_gate_inp.weight: got [{}, {}], expected [{n_embd}, {n_expert}]",
            gate_inp.n_in, gate_inp.n_out
        ));
    }

    let has_shexp = moe.n_ff_shexp > 0;
    let shared_weight = |suffix: &str,
                         n_in: usize,
                         n_out: usize|
     -> Result<Option<Weight<'a>>, String> {
        if !has_shexp {
            return Ok(None);
        }
        let name = format!("blk.{layer}.ffn_{suffix}_shexp.weight");
        let tensor = info(&name)?;
        if tensor.dims != [n_in as u64, n_out as u64]
            || tensor.checked_nbytes() != Some(need(&name)?.len() as u64)
        {
            return Err(format!("Invalid shared expert tensor {name}: expected [{n_in}, {n_out}] with complete payload"));
        }
        load_weight(source, &name)
            .map(Some)
            .ok_or_else(|| format!("Unsupported shared expert tensor: {name}"))
    };
    let gate_inp_shexp = if has_shexp {
        let name = [
            format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            format!("blk.{layer}.ffn_gate_inp_shexp"),
        ]
        .into_iter()
        .find(|name| source.tensor_info(name).is_some())
        .ok_or_else(|| format!("Missing blk.{layer}.ffn_gate_inp_shexp.weight"))?;
        let tensor = info(&name)?;
        if tensor.dims != [n_embd as u64] && tensor.dims != [n_embd as u64, 1] {
            return Err(format!(
                "Invalid shared expert gate {name}: shape {:?}",
                tensor.dims
            ));
        }
        crate::core::tensor::load_f32_tensor(source, &name, &tensor.dims)?
    } else {
        Vec::new()
    };

    Ok(Qwen35MoeWeights {
        gate_inp,
        up_exps: need(&up_name)?,
        gate_exps: need(&gate_name)?,
        down_exps: need(&down_name)?,
        up_type: up_info.ggml_type,
        gate_type: gate_info.ggml_type,
        down_type: down_info.ggml_type,
        round_bf16_expert_input,
        n_expert,
        n_ff_exp,
        n_embd,
        stride_up,
        stride_gate,
        stride_down,
        gate_inp_shexp: has_shexp.then_some(gate_inp_shexp),
        up_shexp: shared_weight("up", n_embd, moe.n_ff_shexp)?,
        gate_shexp: shared_weight("gate", n_embd, moe.n_ff_shexp)?,
        down_shexp: shared_weight("down", moe.n_ff_shexp, n_embd)?,
    })
}

/// Load a norm or bias tensor into owned F32 values, using the format the
/// tensor declares.
///
/// The formats are the ones a norm or a bias can ship in. A tensor whose
/// payload does not match its declared format is reported rather than
/// padded with zeros: a short vector is a broken file, and the padding used
/// to hide it.
pub(crate) fn load_weight_f32<S: TensorSource + ?Sized>(
    source: &S,
    name: &str,
) -> Option<Vec<f32>> {
    match crate::core::tensor::optional_f32_values(source, name) {
        Ok(values) => values,
        Err(error) => {
            eprintln!("WARNING: {error}");
            None
        }
    }
}

impl<'a> HybridTrunk<'a> {
    pub fn from_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        let arch = source
            .metadata("general.architecture")
            .and_then(|value| value.to_string_val());
        match arch {
            Some("edge0") => {
                return Err("Edge0 architecture requires Edge0Model::from_source".into())
            }
            Some("qwen4exp") => {
                return Err("Qwen4 architecture requires Qwen4Model::from_qwen4_source".into())
            }
            _ => (),
        }
        // qwen35moe shares every attention and SSM tensor with qwen35; only the
        // FFN differs, and the shared trunk carries the experts.
        let config = Qwen35Config::from_source(source)?;
        Self::load_trunk(source, config, false)
    }

    pub(crate) fn load_trunk(
        source: &'a dyn TensorSource,
        config: Qwen35Config,
        edge0: bool,
    ) -> Result<Self, String> {
        Self::load_trunk_with(source, config, edge0, |source, name| {
            load_weight(source, name)
        })
    }

    pub(crate) fn load_trunk_with(
        source: &'a dyn TensorSource,
        config: Qwen35Config,
        edge0: bool,
        load_weight: impl Fn(&'a dyn TensorSource, &str) -> Option<Weight<'a>>,
    ) -> Result<Self, String> {
        let has_trellis = source.metadata("trellis.version").is_some();
        let coded = |name: &str| has_trellis && crate::ops::kernel::trellis::is_coded(source, name);
        let expanded = crate::models::edge0::weights::is_expanded(source);
        let mut folded = crate::models::qwen35::bonsai::load(source, &config)?;
        let mut matrix = |name: &str| folded.remove(name).or_else(|| load_weight(source, name));
        let tok_embd = if coded("token_embd.weight") {
            crate::ops::kernel::trellis::load_weight(
                source,
                "token_embd.weight",
                config.n_embd,
                config.vocab_size,
            )?
        } else {
            let token_info = source
                .tensor_info("token_embd.weight")
                .ok_or("Missing token_embd.weight")?;
            let actual = token_info
                .dims
                .iter()
                .map(|value| *value as usize)
                .collect::<Vec<_>>();
            // The lossless export stores packed 4-bit codes, so the embedding is
            // one eighth as wide; the expanded modes store whole values instead.
            let expected = vec![
                if edge0 && !expanded {
                    config.n_embd / 8
                } else {
                    config.n_embd
                },
                config.vocab_size,
            ];
            if actual != expected {
                return Err(format!(
                    "token_embd.weight shape mismatch: expected {expected:?}, got {actual:?}, dtype={:?}",
                    token_info.ggml_type
                ));
            }
            matrix("token_embd.weight").ok_or_else(|| {
                format!(
                    "Unsupported token_embd.weight dtype: {:?}",
                    token_info.ggml_type
                )
            })?
        };

        let is_qwen4 = config.qwen4.is_some();
        let output_norm = if is_qwen4 {
            // Qwen4 has no output norm: the final hyper-connection mixer is it.
            Vec::new()
        } else {
            load_weight_f32(source, "output_norm.weight").ok_or("Missing output_norm.weight")?
        };

        let output_name = if source.tensor_info("output.weight").is_some() || coded("output.weight")
        {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_weight = if coded(output_name) {
            crate::ops::kernel::trellis::load_weight(
                source,
                output_name,
                config.n_embd,
                config.vocab_size,
            )?
        } else {
            matrix(output_name).ok_or("Missing output weight")?
        };
        if is_qwen4
            && ((tok_embd.n_in, tok_embd.n_out) != (config.n_embd, config.vocab_size)
                || (output_weight.n_in, output_weight.n_out) != (config.n_embd, config.vocab_size))
        {
            return Err("Qwen4 embedding or output shape mismatch".into());
        }
        if edge0
            && !expanded
            && (
                tok_embd.n_in,
                tok_embd.n_out,
                output_weight.n_in,
                output_weight.n_out,
            ) != (
                config.n_embd,
                config.vocab_size,
                config.n_embd,
                config.vocab_size,
            )
        {
            return Err("Edge0 embedding or output shape mismatch".into());
        }
        // Every mode, packed or expanded, must present the same logical matrix,
        // so the expanded path checks the widths the kernel will actually use.
        if edge0
            && expanded
            && (
                tok_embd.n_in,
                tok_embd.n_out,
                output_weight.n_in,
                output_weight.n_out,
            ) != (
                config.n_embd,
                config.vocab_size,
                config.n_embd,
                config.vocab_size,
            )
        {
            return Err("Edge0 expanded embedding or output shape mismatch".into());
        }

        let n_layers_impl = config.n_layer_impl();
        let mut load_layer = |i: usize, is_recr: bool| -> Result<Qwen35LayerWeights<'a>, String> {
            let is_qwen4_mtp = is_qwen4 && i == n_layers_impl;
            // Qwen4 replaces both layer norms with hyper-connection mixers.
            let (attn_norm, attn_post_norm) = if is_qwen4 {
                (Vec::new(), Vec::new())
            } else {
                (
                    load_weight_f32(source, &format!("blk.{}.attn_norm.weight", i))
                        .ok_or_else(|| format!("Missing blk.{}.attn_norm.weight", i))?,
                    load_weight_f32(source, &format!("blk.{}.post_attention_norm.weight", i))
                        .ok_or_else(|| format!("Missing blk.{}.post_attention_norm.weight", i))?,
                )
            };
            let mut projection = |suffix: &str, n_in: usize, n_out: usize| {
                let name = format!("blk.{i}.{suffix}.weight");
                if is_qwen4_mtp {
                    load_qwen4_mtp_matrix(source, &name, n_in, n_out).map(Some)
                } else if coded(&name) {
                    crate::ops::kernel::trellis::load_weight(source, &name, n_in, n_out).map(Some)
                } else {
                    Ok(matrix(&name))
                }
            };
            let hidden = config.n_embd;
            let q_width = config.n_head * config.n_embd_head();
            let attention_norm = |suffix: &str| {
                let name = format!("blk.{i}.attn_{suffix}_norm.weight");
                if is_qwen4_mtp {
                    load_qwen4_mtp_norm(source, &name, &[config.n_embd_head() as u64], None)
                        .map(Some)
                } else {
                    Ok(load_weight_f32(source, &name))
                }
            };
            let (wq, wk, wv, wo, attn_q_norm, attn_k_norm) = if !is_recr {
                (
                    projection("attn_q", hidden, 2 * q_width)?,
                    projection("attn_k", hidden, config.n_embd_gqa())?,
                    projection("attn_v", hidden, config.n_head_kv * config.value_length)?,
                    projection("attn_output", config.n_head * config.value_length, hidden)?,
                    attention_norm("q")?,
                    attention_norm("k")?,
                )
            } else {
                (None, None, None, None, None, None)
            };

            let (
                wqkv,
                wqkv_gate,
                ssm_conv1d,
                ssm_dt,
                ssm_a,
                ssm_beta,
                ssm_alpha,
                ssm_norm,
                ssm_out,
            ) = if is_recr {
                let (wqkv, wqkv_gate) = if is_qwen4 {
                    let name = format!("blk.{i}.attn_qkv_gate.weight");
                    let total = config.conv_dim() + config.value_dim();
                    let info = source
                        .tensor_info(&name)
                        .ok_or_else(|| format!("Missing {name}"))?;
                    if info.dims.first().copied() != Some(hidden as u64)
                        || info.dims.get(1).copied() != Some(total as u64)
                    {
                        return Err(format!(
                            "{name}: expected [{hidden}, {total}], got {:?}",
                            info.dims
                        ));
                    }
                    (
                        Some(
                            load_split_weight(source, &name, 0, config.conv_dim())
                                .ok_or_else(|| format!("Missing {name}"))?,
                        ),
                        Some(
                            load_split_weight(source, &name, config.conv_dim(), config.value_dim())
                                .ok_or_else(|| format!("Missing {name}"))?,
                        ),
                    )
                } else {
                    (
                        projection("attn_qkv", hidden, config.conv_dim())?,
                        projection("attn_gate", hidden, config.value_dim())?,
                    )
                };
                let (ssm_beta, ssm_alpha) = if is_qwen4 {
                    let name = format!("blk.{i}.ssm_beta_alpha.weight");
                    let n = config.ssm_dt_rank;
                    (
                        Some(
                            load_split_weight(source, &name, 0, n)
                                .ok_or_else(|| format!("Missing {name}"))?,
                        ),
                        Some(
                            load_split_weight(source, &name, n, n)
                                .ok_or_else(|| format!("Missing {name}"))?,
                        ),
                    )
                } else {
                    (
                        projection("ssm_beta", hidden, config.ssm_dt_rank)?,
                        projection("ssm_alpha", hidden, config.ssm_dt_rank)?,
                    )
                };
                (
                    wqkv,
                    wqkv_gate,
                    load_weight_f32(source, &format!("blk.{}.ssm_conv1d.weight", i)),
                    load_weight_f32(source, &format!("blk.{}.ssm_dt.bias", i)),
                    load_weight_f32(source, &format!("blk.{}.ssm_a", i)),
                    ssm_beta,
                    ssm_alpha,
                    load_weight_f32(source, &format!("blk.{}.ssm_norm.weight", i)),
                    projection("ssm_out", config.value_dim(), hidden)?,
                )
            } else {
                (None, None, None, None, None, None, None, None, None)
            };
            let mut ssm_a = ssm_a;
            if edge0 {
                if let Some(values) = &mut ssm_a {
                    for value in values {
                        *value = -value.exp();
                    }
                }
            }

            let moe = match config.moe {
                None => None,
                Some(moe) => Some(load_moe_weights(source, i, moe, config.n_embd, is_qwen4)?),
            };
            let mut dense =
                |suffix: &str, n_in: usize, n_out: usize| -> Result<Option<Weight<'a>>, String> {
                    if config.moe.is_some() {
                        // qwen35moe carries no dense FFN; the per-expert tensors
                        // stand in for it. Absent rather than mis-bound, so the
                        // dispatch cannot silently run a dense block on a MoE model.
                        return Ok(None);
                    }
                    projection(suffix, n_in, n_out)?
                        .map(Some)
                        .ok_or_else(|| format!("Missing blk.{i}.{suffix}.weight"))
                };
            let ffn_gate = dense("ffn_gate", hidden, config.n_ff)?;
            let ffn_up = dense("ffn_up", hidden, config.n_ff)?;
            let ffn_down = dense("ffn_down", config.n_ff, hidden)?;
            let qwen4 = match config.qwen4.as_ref() {
                Some(params) => Some(load_qwen4_layer(source, i, &config, params, is_recr)?),
                None => None,
            };
            Ok(Qwen35LayerWeights {
                attn_norm,
                attn_post_norm,
                qwen4,
                wq,
                wk,
                wv,
                wo,
                attn_q_norm,
                attn_k_norm,
                wqkv,
                wqkv_gate,
                ssm_conv1d,
                ssm_dt,
                ssm_a,
                ssm_beta,
                ssm_alpha,
                ssm_norm,
                ssm_out,
                ffn_gate,
                ffn_up,
                ffn_down,
                moe,
            })
        };
        let mut layers = Vec::with_capacity(n_layers_impl);
        for i in 0..n_layers_impl {
            layers.push(load_layer(i, config.is_recurrent[i])?);
        }

        let qwen4_mtp = match config.qwen4.as_ref() {
            Some(params) => load_qwen4_mtp(source, &config, params, |block| {
                // The recurrent mask only covers the trunk. The nextn block
                // is full-attention regardless of the trunk's layer pattern.
                load_layer(block, false)
            })?,
            None => None,
        };

        // The Qwen3.5 head is only wired for a dense FFN.
        let mtp = if !is_qwen4 && config.n_nextn > 0 && config.moe.is_none() {
            load_mtp_weights(source, n_layers_impl)?
        } else {
            None
        };

        let qwen4 = match config.qwen4.as_ref() {
            None => None,
            Some(params) => {
                let hc_dim = params.hc * config.n_embd;
                let hc_head_norm = load_weight_f32(source, "output_hc_norm.weight")
                    .ok_or("Missing output_hc_norm.weight")?;
                if hc_head_norm.len() != hc_dim {
                    return Err(format!(
                        "output_hc_norm.weight: {} values, expected {hc_dim}",
                        hc_head_norm.len()
                    ));
                }
                let hc_head_down = load_weight(source, "output_hc_down.weight")
                    .ok_or("Missing output_hc_down.weight")?;
                let hc_head_up = load_weight(source, "output_hc_up.weight")
                    .ok_or("Missing output_hc_up.weight")?;
                if hc_head_down.n_in != hc_dim || hc_head_down.n_out != params.hc_low_rank {
                    return Err(format!(
                        "output_hc_down.weight: got [{}, {}], expected [{hc_dim}, {}]",
                        hc_head_down.n_in, hc_head_down.n_out, params.hc_low_rank
                    ));
                }
                if hc_head_up.n_in != params.hc_low_rank || hc_head_up.n_out != hc_dim {
                    return Err(format!(
                        "output_hc_up.weight: got [{}, {}], expected [{}, {hc_dim}]",
                        hc_head_up.n_in, hc_head_up.n_out, params.hc_low_rank
                    ));
                }
                let per_layer_tok_embd = load_weight(source, "per_layer_token_embd.weight");
                if params.ple_layer.is_some() && per_layer_tok_embd.is_none() {
                    return Err("Missing per_layer_token_embd.weight for the PLE layer".into());
                }
                if let Some(table) = &per_layer_tok_embd {
                    if table.n_in != params.ple_row_dim {
                        return Err(format!(
                            "per_layer_token_embd.weight: row width {}, expected {}",
                            table.n_in, params.ple_row_dim
                        ));
                    }
                    let required_rows = params
                        .ple_head_offsets
                        .iter()
                        .zip(&params.ple_head_vocab_sizes)
                        .map(|(&offset, &size)| offset as u64 + size as u64)
                        .max()
                        .unwrap_or(0);
                    if (table.n_out as u64) < required_rows {
                        return Err(format!(
                            "per_layer_token_embd.weight: {} rows, PLE heads need {required_rows}",
                            table.n_out
                        ));
                    }
                }
                let per_layer_tok_embd_scale =
                    load_weight_f32(source, "per_layer_token_embd.scale")
                        .and_then(|values| values.first().copied());
                Some(Qwen4TrunkWeights {
                    hc_head_norm,
                    hc_head_down,
                    hc_head_up,
                    per_layer_tok_embd,
                    per_layer_tok_embd_scale,
                })
            }
        };

        Ok(Self {
            // Qwen4 and NariQ v1 use interleaved sections in the reference.
            interleaved_mrope: config.qwen4.is_some()
                || matches!(
                    source.metadata("trellis.version"),
                    Some(MetaValue::Uint32(1))
                ),
            config,
            tok_embd,
            output_norm,
            output_weight,
            layers,
            mtp,
            qwen4,
            qwen4_mtp,
            cls_score: load_weight(source, "cls.output.weight"),
            cls_score_bias: load_weight_f32(source, "cls.output.bias").unwrap_or_default(),
            #[cfg(feature = "vulkan")]
            tiled_q8_prefill: crate::models::hybrid::capabilities(source).tiled_q8_prefill,
            #[cfg(feature = "vulkan")]
            gpu: None,
            #[cfg(feature = "vulkan")]
            mapped_file: source.mapped_file(),
        })
    }

    pub fn embed_tokens(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        if let Some(&token_id) = token_ids
            .iter()
            .find(|&&token_id| token_id as usize >= self.tok_embd.n_out)
        {
            return Err(format!(
                "Qwen3.5 token id {token_id} out of range (vocab={})",
                self.tok_embd.n_out
            ));
        }
        let len = token_ids
            .len()
            .checked_mul(self.config.n_embd)
            .ok_or("Qwen3.5 token embedding length overflow")?;
        let mut embeddings = vec![0.0; len];
        for (row, &token_id) in embeddings
            .chunks_exact_mut(self.config.n_embd)
            .zip(token_ids)
        {
            self.tok_embd.embedding_lookup(token_id, row);
        }
        Ok(embeddings)
    }

    /// True when the GGUF carried a `cls.output.weight` head. Mirrors
    /// `Qwen3Model::is_rerank` so callers (server / rerank CLI) can probe
    /// the model the same way for both backbones.
    pub fn is_classifier(&self) -> bool {
        self.cls_score.is_some()
    }

    /// Project `last_hidden` (length `n_embd`) through the classification
    /// head, returning one logit per class plus the optional bias. Returns
    /// an error if the head wasn't loaded.
    ///
    /// Same contract as `Qwen3Model::score_logits` but with a `cls_score_bias`
    /// added on top of the matmul output. The HF `score.weight` is stored
    /// as `[num_labels, n_embd]` in safetensors; the converter transposes
    /// it to `[n_embd, num_labels]` for the llama.cpp rerank-packer layout,
    /// and we add a zero bias when the HF head had no bias (`openjev` does
    /// not have one; `jina-bert-v2` does).
    pub fn score_logits(&self, last_hidden: &[f32]) -> Result<Vec<f32>, String> {
        let weight = self
            .cls_score
            .as_ref()
            .ok_or_else(|| "Qwen3.5 model has no cls.output.weight head".to_string())?;
        if last_hidden.len() != self.config.n_embd {
            return Err(format!(
                "score_logits: hidden size {} does not match n_embd {}",
                last_hidden.len(),
                self.config.n_embd
            ));
        }
        let n_in = self.config.n_embd;
        let n_cls = weight.n_out;
        let mut out = vec![0.0f32; n_cls];
        weight
            .kernel
            .forward_prepared(last_hidden, &[], &[], None, &mut out, n_in, n_cls, 0, 1);
        if !self.cls_score_bias.is_empty() {
            if self.cls_score_bias.len() != n_cls {
                return Err(format!(
                    "cls.output.bias length {} does not match num_labels {}",
                    self.cls_score_bias.len(),
                    n_cls
                ));
            }
            for (slot, bias) in out.iter_mut().zip(self.cls_score_bias.iter()) {
                *slot += *bias;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod moe_tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo};
    use std::collections::HashMap;

    struct Source(HashMap<String, (TensorInfo, Vec<u8>)>);
    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.0.get(name).map(|v| &v.0)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.0.get(name).map(|v| v.1.as_slice())
        }
    }

    fn source() -> (Source, super::super::config::Qwen35Moe) {
        let mut tensors = HashMap::new();
        for (name, dims, ggml_type) in [
            ("ffn_up_exps.weight", vec![512, 256, 2], GGMLType::Q4K),
            ("ffn_gate_exps.weight", vec![512, 256, 2], GGMLType::Q5K),
            ("ffn_down_exps.weight", vec![256, 512, 2], GGMLType::Q6K),
            ("ffn_gate_inp.weight", vec![512, 2], GGMLType::F32),
        ] {
            let name = format!("blk.0.{name}");
            let bytes = vec![0; ggml_type.nbytes(dims.iter().product::<u64>() as usize)];
            tensors.insert(
                name.clone(),
                (
                    TensorInfo {
                        name,
                        dims,
                        ggml_type,
                        offset: 0,
                    },
                    bytes,
                ),
            );
        }
        (
            Source(tensors),
            super::super::config::Qwen35Moe {
                n_expert: 2,
                n_expert_used: 1,
                n_ff_exp: 256,
                n_ff_shexp: 0,
                weights_scale: 1.0,
                reference_arithmetic: true,
            },
        )
    }

    fn qwen4_mtp_source() -> (Source, Qwen35Config) {
        use super::super::config::{Qwen35Moe, Qwen4Params};
        let config = Qwen35Config {
            n_embd: 4,
            n_layer: 2,
            n_nextn: 1,
            n_head: 2,
            n_head_kv: 1,
            n_ff: 3,
            n_ctx: 8,
            vocab_size: 8,
            rope_freq_base: 10000.0,
            norm_eps: 1e-6,
            rope_dimension_count: 2,
            rope_dimension_sections: [1, 0, 0, 0],
            ssm_d_conv: 2,
            ssm_d_state: 2,
            ssm_n_group: 1,
            ssm_dt_rank: 1,
            ssm_d_inner: 2,
            full_attention_interval: 1,
            is_recurrent: vec![false],
            key_length: 2,
            value_length: 2,
            bidirectional: false,
            moe: Some(Qwen35Moe {
                n_expert: 2,
                n_expert_used: 1,
                n_ff_exp: 3,
                n_ff_shexp: 3,
                weights_scale: 1.0,
                reference_arithmetic: true,
            }),
            qwen4: Some(Qwen4Params {
                hc: 2,
                hc_low_rank: 1,
                indexer_n_head: 1,
                indexer_head_dim: 2,
                indexer_top_k: 4,
                compress_ratios: vec![2, 2],
                ple_layer: None,
                ple_ngram_size: 0,
                ple_heads_per_ngram: 0,
                ple_conv_kernel: 0,
                ple_eos_token_id: 0,
                ple_image_token_id: 0,
                ple_layer_multipliers: Vec::new(),
                ple_head_offsets: Vec::new(),
                ple_head_vocab_sizes: Vec::new(),
                ple_row_dim: 0,
            }),
        };
        let mut source = Source(HashMap::new());
        let mut add = |name: String, dims: &[u64], value: f32| {
            source.0.insert(
                name.clone(),
                (
                    TensorInfo {
                        name,
                        dims: dims.to_vec(),
                        ggml_type: GGMLType::F32,
                        offset: 0,
                    },
                    value
                        .to_le_bytes()
                        .repeat(dims.iter().product::<u64>() as usize),
                ),
            );
        };
        for (name, dims) in [
            ("token_embd.weight", &[4, 8][..]),
            ("output_hc_norm.weight", &[8]),
            ("output_hc_down.weight", &[8, 1]),
            ("output_hc_up.weight", &[1, 8]),
            ("blk.1.nextn.eh_proj.weight", &[8, 4]),
            ("blk.1.nextn.enorm.weight", &[4]),
            ("blk.1.nextn.hnorm.weight", &[4, 2]),
            ("blk.1.nextn.hc_head_norm.weight", &[8]),
            ("blk.1.nextn.hc_head_down.weight", &[8, 1]),
            ("blk.1.nextn.hc_head_up.weight", &[1, 8]),
        ] {
            add(
                name.into(),
                dims,
                if name.starts_with("blk.1.") { 2.0 } else { 1.0 },
            );
        }
        for i in 0..2 {
            for (suffix, dims) in [
                ("hc_attn_norm.weight", &[8][..]),
                ("hc_attn_down_inject.weight", &[8, 3]),
                ("hc_attn_up.weight", &[1, 8]),
                ("hc_ffn_norm.weight", &[8]),
                ("hc_ffn_down_inject.weight", &[8, 3]),
                ("hc_ffn_up.weight", &[1, 8]),
                ("attn_q.weight", &[4, 8]),
                ("attn_k.weight", &[4, 2]),
                ("attn_v.weight", &[4, 2]),
                ("attn_output.weight", &[4, 4]),
                ("attn_q_norm.weight", &[2]),
                ("attn_k_norm.weight", &[2]),
                ("indexer.q_proj.weight", &[4, 2]),
                ("indexer.k_proj.weight", &[4, 2]),
                ("indexer.q_norm.weight", &[2]),
                ("indexer.k_norm.weight", &[2]),
                ("ffn_gate_inp.weight", &[4, 2]),
                ("ffn_gate_exps.weight", &[4, 3, 2]),
                ("ffn_up_exps.weight", &[4, 3, 2]),
                ("ffn_down_exps.weight", &[3, 4, 2]),
                ("ffn_gate_inp_shexp.weight", &[4]),
                ("ffn_gate_shexp.weight", &[4, 3]),
                ("ffn_up_shexp.weight", &[4, 3]),
                ("ffn_down_shexp.weight", &[3, 4]),
            ] {
                add(format!("blk.{i}.{suffix}"), dims, (i + 1) as f32);
            }
        }
        (source, config)
    }

    #[test]
    fn qwen4_mtp_loads_separate_dense_qsa_moe_block() {
        let (source, config) = qwen4_mtp_source();
        let model = HybridTrunk::load_trunk(&source, config, false).unwrap();
        let mtp = model.qwen4_mtp.as_ref().unwrap();
        assert_eq!(model.layers.len(), 1);
        assert!(model.mtp.is_none());
        assert_eq!(mtp.hnorm, [2.0; 8]);
        assert_eq!(mtp.hc_head_norm, [2.0; 8]);
        assert_eq!(model.qwen4.as_ref().unwrap().hc_head_norm, [1.0; 8]);
        assert!(mtp.layer.wq.is_some() && mtp.layer.ssm_out.is_none());
        let hc = mtp.layer.qwen4.as_ref().unwrap();
        assert_eq!(hc.hc_attn_norm, [2.0; 8]);
        assert!(hc.qsa.is_some() && hc.ple_key.is_none());
        assert!(mtp.layer.ffn_gate.is_none());
        let moe = mtp.layer.moe.as_ref().unwrap();
        assert_eq!(moe.n_expert, 2);
        assert_eq!(moe.gate_inp_shexp.as_deref(), Some([2.0; 4].as_slice()));
    }

    #[test]
    fn qwen4_mtp_distinguishes_stripped_and_partial_heads() {
        let (mut source, mut config) = qwen4_mtp_source();
        // Even a lone non-nextn tensor in the appended block means a partial head.
        source
            .0
            .retain(|name, _| !name.starts_with("blk.1.") || name == "blk.1.ffn_gate_inp.weight");
        let err = HybridTrunk::load_trunk(&source, config.clone(), false)
            .err()
            .unwrap();
        assert!(err.contains("blk.1.nextn.eh_proj.weight"), "{err}");
        source.0.remove("blk.1.ffn_gate_inp.weight");
        let model = HybridTrunk::load_trunk(&source, config.clone(), false).unwrap();
        assert!(model.qwen4_mtp.is_none());
        config.n_nextn = 0;
        config.n_layer = 1;
        let model = HybridTrunk::load_trunk(&source, config, false).unwrap();
        assert!(model.qwen4_mtp.is_none());
    }

    #[test]
    fn qwen4_mtp_rejects_bad_head_shape_or_missing_block_tensor() {
        let (mut source, config) = qwen4_mtp_source();
        let name = "blk.1.nextn.hnorm.weight";
        source.0.get_mut(name).unwrap().0.dims = vec![2, 4];
        let err = HybridTrunk::load_trunk(&source, config.clone(), false)
            .err()
            .unwrap();
        assert!(err.contains(name), "{err}");
        source.0.get_mut(name).unwrap().0.dims = vec![4, 2];
        source.0.remove("blk.1.indexer.k_proj.weight");
        let err = HybridTrunk::load_trunk(&source, config, false)
            .err()
            .unwrap();
        assert!(err.contains("blk.1.indexer.k_proj.weight"), "{err}");
    }

    #[test]
    fn qwen4_bf16_expert_views_round_inputs_without_changing_other_models() {
        let (mut source, config) = source();
        for name in [
            "ffn_up_exps.weight",
            "ffn_gate_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let (info, bytes) = source.0.get_mut(&format!("blk.0.{name}")).unwrap();
            info.ggml_type = GGMLType::BF16;
            *bytes = [0x80, 0x3f].repeat(info.dims.iter().product::<u64>() as usize);
        }
        let qwen4 = load_moe_weights(&source, 0, config, 512, true).unwrap();
        let other = load_moe_weights(&source, 0, config, 512, false).unwrap();
        let x = 1.003;
        for (a, b) in [
            (qwen4.up(1), other.up(1)),
            (qwen4.gate(1), other.gate(1)),
            (qwen4.down(1), other.down(1)),
        ] {
            assert_eq!(a.ggml_type, GGMLType::BF16);
            assert!(a.kernel.rounds_bf16_input());
            assert!(!b.kernel.rounds_bf16_input());
            let input = vec![x; a.n_in];
            let q4 = a.matmul(&input);
            let legacy = b.matmul(&input);
            assert!((q4[0] - a.n_in as f32).abs() < 1e-4);
            assert!((legacy[0] - b.n_in as f32 * x).abs() < 1e-3);
        }
    }

    #[test]
    fn qwen35moe_preserves_each_expert_projection_type() {
        let (source, config) = source();
        let weights = load_moe_weights(&source, 0, config, 512, false).unwrap();
        for expert in 0..2 {
            assert_eq!(weights.up(expert).ggml_type, GGMLType::Q4K);
            assert_eq!(weights.gate(expert).ggml_type, GGMLType::Q5K);
            assert_eq!(weights.down(expert).ggml_type, GGMLType::Q6K);
        }
    }

    #[test]
    fn qwen35moe_rejects_invalid_expert_shapes_and_payloads() {
        for name in [
            "ffn_up_exps.weight",
            "ffn_gate_exps.weight",
            "ffn_down_exps.weight",
        ] {
            for bad_shape in [true, false] {
                let (mut source, config) = source();
                let tensor = source.0.get_mut(&format!("blk.0.{name}")).unwrap();
                if bad_shape {
                    tensor.0.dims[2] = 1;
                } else {
                    tensor.1.pop();
                }
                assert!(
                    load_moe_weights(&source, 0, config, 512, false).is_err(),
                    "{name}, bad_shape={bad_shape}"
                );
            }
        }
    }
}
