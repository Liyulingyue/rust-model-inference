//! Qwen4 tensor binding for the shared hybrid trunk and the appended draft head.

use super::config::Qwen4Params;
use super::qsa::QsaWeights;
use crate::core::tensor::TensorSource;
use crate::models::hybrid::trunk::config::Qwen35Config;
use crate::models::hybrid::trunk::weights::{
    load_weight, load_weight_f32, Qwen35LayerWeights, MATRIX_FORMATS,
};
use crate::ops::kernel::{QuantizedTensor, Weight};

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

pub(crate) fn validate_embedding_output_shapes(
    config: &Qwen35Config,
    tok_embd: &Weight<'_>,
    output_weight: &Weight<'_>,
) -> Result<(), String> {
    if (tok_embd.n_in, tok_embd.n_out) != (config.n_embd, config.vocab_size)
        || (output_weight.n_in, output_weight.n_out) != (config.n_embd, config.vocab_size)
    {
        return Err("Qwen4 embedding or output shape mismatch".into());
    }
    Ok(())
}

/// Bind the final mixer and optional PLE table with the trunk's matrix loader.
pub(crate) fn load_trunk<'a>(
    source: &'a dyn TensorSource,
    config: &Qwen35Config,
    params: &Qwen4Params,
    load_weight: &impl Fn(&'a dyn TensorSource, &str) -> Option<Weight<'a>>,
) -> Result<Qwen4TrunkWeights<'a>, String> {
    let hc_dim = params.hc * config.n_embd;
    let hc_head_norm =
        load_weight_f32(source, "output_hc_norm.weight").ok_or("Missing output_hc_norm.weight")?;
    if hc_head_norm.len() != hc_dim {
        return Err(format!(
            "output_hc_norm.weight: {} values, expected {hc_dim}",
            hc_head_norm.len()
        ));
    }
    let hc_head_down =
        load_weight(source, "output_hc_down.weight").ok_or("Missing output_hc_down.weight")?;
    let hc_head_up =
        load_weight(source, "output_hc_up.weight").ok_or("Missing output_hc_up.weight")?;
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
    let per_layer_tok_embd_scale = load_weight_f32(source, "per_layer_token_embd.scale")
        .and_then(|values| values.first().copied());
    Ok(Qwen4TrunkWeights {
        hc_head_norm,
        hc_head_down,
        hc_head_up,
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
    })
}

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

/// Split Qwen4's merged recurrent QKV and gate projection.
pub(crate) fn load_qkv_gate<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    i: usize,
    config: &Qwen35Config,
) -> Result<(Weight<'a>, Weight<'a>), String> {
    let hidden = config.n_embd;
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
    Ok((
        load_split_weight(source, &name, 0, config.conv_dim())
            .ok_or_else(|| format!("Missing {name}"))?,
        load_split_weight(source, &name, config.conv_dim(), config.value_dim())
            .ok_or_else(|| format!("Missing {name}"))?,
    ))
}

/// Split Qwen4's merged recurrent beta and alpha projection.
pub(crate) fn load_ssm_beta_alpha<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    i: usize,
    config: &Qwen35Config,
) -> Result<(Weight<'a>, Weight<'a>), String> {
    let name = format!("blk.{i}.ssm_beta_alpha.weight");
    let n = config.ssm_dt_rank;
    Ok((
        load_split_weight(source, &name, 0, n).ok_or_else(|| format!("Missing {name}"))?,
        load_split_weight(source, &name, n, n).ok_or_else(|| format!("Missing {name}"))?,
    ))
}

/// Bind one Qwen4 layer's hyper-connection / PLE / merged-projection tensors.
pub(crate) fn load_layer<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    layer: usize,
    config: &Qwen35Config,
    params: &Qwen4Params,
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
            load_mtp_norm(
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
            load_mtp_matrix(source, &name, params.hc_low_rank, hc_dim)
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

pub(crate) fn load_mtp_matrix<'a, S: TensorSource + ?Sized>(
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

pub(crate) fn load_mtp_norm<S: TensorSource + ?Sized>(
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

pub(crate) fn load_mtp<'a, S: TensorSource + ?Sized>(
    source: &'a S,
    config: &Qwen35Config,
    params: &Qwen4Params,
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
        load_mtp_matrix(source, &format!("{prefix}.{name}.weight"), n_in, n_out)
    };
    let norm = |name, dims: &[u64], flat_len| {
        load_mtp_norm(source, &format!("{prefix}.{name}.weight"), dims, flat_len)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{GGMLType, TensorInfo};
    use crate::models::hybrid::trunk::config::Qwen35Moe;
    use crate::models::hybrid::trunk::weights::{
        load_moe_weights,
        moe_tests::{source, Source},
        HybridTrunk,
    };
    use std::collections::HashMap;

    fn qwen4_mtp_source() -> (Source, Qwen35Config) {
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
            moe: Some(Qwen35Moe {
                n_expert: 2,
                n_expert_used: 1,
                n_ff_exp: 3,
                n_ff_shexp: 3,
                weights_scale: 1.0,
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
}
