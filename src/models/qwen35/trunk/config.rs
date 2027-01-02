//! Qwen35Config — hyperparameters for the Qwen3.5 hybrid LLM trunk.

use crate::core::tensor::{MetaValue, TensorSource};

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub n_embd: usize,
    pub n_layer: usize,
    /// MTP (nextn) predict layers appended beyond the main stack — excluded
    /// from standard inference (llama.cpp: n_layer_all - n_layer_nextn).
    pub n_nextn: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_ctx: usize,
    pub vocab_size: usize,
    pub rope_freq_base: f32,
    pub norm_eps: f32,
    pub rope_dimension_count: usize,
    pub rope_dimension_sections: [i32; 4],
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_inner: usize,
    pub full_attention_interval: usize,
    pub is_recurrent: Vec<bool>,
    pub key_length: usize,
    pub value_length: usize,
    /// Whether the tower's attention is **not** causal.
    ///
    /// Every language model in the repository is causal, so this is false
    /// everywhere by default. The diffusion transformer's main tower is not:
    /// the upstream builds it with `is_causal = not bidirectional`, and the
    /// tower it drives is a bidirectional audio stack whose attention sees
    /// the whole window.
    ///
    /// The flag belongs to the *tower*, not to the package: the same package
    /// holds the causal language model and the bidirectional main tower, so
    /// the flag cannot come from the package's metadata.
    pub bidirectional: bool,
    /// MoE block, present only for `qwen35moe`.
    ///
    /// MiniCPM-V 4.7 35B-A3B pairs 256 routed experts (top-8, softmax gating,
    /// selected weights re-normalised) with a **shared** expert whose output is
    /// sigmoid-gated. See `docs/develop/QWEN35MOE.md`.
    pub moe: Option<Qwen35Moe>,
    /// Qwen4 extensions layered on the shared hybrid trunk: hyper-connections,
    /// QSA indexer and PLE n-gram embeddings. `None` for Qwen3.5 / Edge0.
    pub qwen4: Option<Qwen4Params>,
}

/// Qwen4-only architecture parameters (llama.cpp arch `qwen4exp`).
///
/// Qwen4 keeps the Qwen3.5 gated-delta-net trunk and MoE FFN, but replaces
/// every layer norm with hyper-connections, adds a QSA sparse-attention
/// indexer on the full-attention layers, and injects PLE n-gram embeddings
/// on one linear-attention layer.
#[derive(Debug, Clone)]
pub struct Qwen4Params {
    /// `{prefix}.hyper_connection.count` — number of residual streams.
    pub hc: usize,
    /// `{prefix}.hyper_connection.low_rank` — bottleneck width of the mix.
    pub hc_low_rank: usize,
    /// `{prefix}.attention.indexer.head_count`.
    pub indexer_n_head: usize,
    /// `{prefix}.attention.indexer.key_length`.
    pub indexer_head_dim: usize,
    /// `{prefix}.attention.indexer.top_k` — token budget of the QSA selection.
    pub indexer_top_k: usize,
    /// `{prefix}.attention.compress_ratios` — per layer; 0 marks a linear layer.
    pub compress_ratios: Vec<u32>,
    /// `{prefix}.ple.layers` — one 0-based linear-attention layer, if present.
    pub ple_layer: Option<usize>,
    /// `{prefix}.ple.ngram_size`.
    pub ple_ngram_size: usize,
    /// `{prefix}.ple.heads_per_ngram`.
    pub ple_heads_per_ngram: usize,
    /// `{prefix}.ple.conv_kernel`.
    pub ple_conv_kernel: usize,
    /// `{prefix}.ple.eos_token_id` — resets the n-gram window.
    pub ple_eos_token_id: u32,
    /// `{prefix}.ple.image_token_id` — stands in for embedding-only rows.
    pub ple_image_token_id: u32,
    /// `{prefix}.ple.layer_multipliers` — int64 hash multipliers.
    pub ple_layer_multipliers: Vec<u64>,
    /// `{prefix}.ple.head_offsets` — first row of each hash head.
    pub ple_head_offsets: Vec<u32>,
    /// `{prefix}.ple.head_vocab_sizes` — rows per hash head.
    pub ple_head_vocab_sizes: Vec<u32>,
    /// `{prefix}.embedding_length_per_layer_input` — one PLE row width.
    pub ple_row_dim: usize,
}

impl Qwen4Params {
    pub fn n_ple_heads(&self) -> usize {
        (self.ple_ngram_size.saturating_sub(1)) * self.ple_heads_per_ngram
    }

    pub fn ple_total_width(&self) -> usize {
        self.n_ple_heads() * self.ple_row_dim
    }

    pub fn ple_media_token(&self) -> u32 {
        if self.ple_image_token_id != 0 {
            self.ple_image_token_id
        } else {
            self.ple_eos_token_id
        }
    }

    fn from_source<S: TensorSource + ?Sized>(
        source: &S,
        prefix: &str,
        n_layers: usize,
    ) -> Result<Self, String> {
        let get = |key: &str| -> Option<&MetaValue> { source.metadata(&format!("{prefix}.{key}")) };
        let get_u64 = |key: &str| -> Result<u64, String> {
            get(key)
                .and_then(MetaValue::to_u64)
                .ok_or_else(|| format!("Missing or invalid {prefix}.{key}"))
        };
        let get_arr = |key: &str| -> Result<Vec<MetaValue>, String> {
            match get(key) {
                Some(MetaValue::Array(_, values)) => Ok(values.clone()),
                _ => Err(format!("Missing or invalid {prefix}.{key}")),
            }
        };
        let arr_u32 = |key: &str| -> Result<Vec<u32>, String> {
            get_arr(key)?
                .iter()
                .map(|value| {
                    value
                        .to_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| format!("{prefix}.{key} contains an out-of-range value"))
                })
                .collect()
        };
        let arr_u64 = |key: &str| -> Result<Vec<u64>, String> {
            get_arr(key)?
                .iter()
                .map(|value| {
                    value
                        .to_u64()
                        .ok_or_else(|| format!("{prefix}.{key} contains a non-integer value"))
                })
                .collect()
        };

        let hc = usize::try_from(get_u64("hyper_connection.count")?)
            .map_err(|_| "qwen4exp.hyper_connection.count does not fit usize")?;
        let hc_low_rank = usize::try_from(get_u64("hyper_connection.low_rank")?)
            .map_err(|_| "qwen4exp.hyper_connection.low_rank does not fit usize")?;
        if hc <= 1 || hc_low_rank == 0 {
            return Err(format!(
                "Invalid qwen4exp hyper-connection shape: count={hc}, low_rank={hc_low_rank}"
            ));
        }
        let indexer_n_head = usize::try_from(get_u64("attention.indexer.head_count")?)
            .map_err(|_| "qwen4exp.attention.indexer.head_count does not fit usize")?;
        let indexer_head_dim = usize::try_from(get_u64("attention.indexer.key_length")?)
            .map_err(|_| "qwen4exp.attention.indexer.key_length does not fit usize")?;
        let indexer_top_k = usize::try_from(get_u64("attention.indexer.top_k")?)
            .map_err(|_| "qwen4exp.attention.indexer.top_k does not fit usize")?;
        if indexer_n_head == 0 || indexer_head_dim == 0 || indexer_top_k == 0 {
            return Err("Invalid qwen4exp QSA indexer shape: zero head/key/top_k".into());
        }
        let compress_ratios = match get("attention.compress_ratios") {
            None => vec![0; n_layers],
            Some(MetaValue::Uint32(ratio)) => vec![*ratio; n_layers],
            Some(MetaValue::Array(..)) => arr_u32("attention.compress_ratios")?,
            _ => return Err("Invalid qwen4exp attention.compress_ratios".into()),
        };
        if compress_ratios.len() != n_layers {
            return Err(format!(
                "qwen4exp attention.compress_ratios needs {n_layers} entries"
            ));
        }
        if let Some(&ratio) = compress_ratios.iter().find(|&&ratio| ratio != 0) {
            if ratio < 2
                || indexer_top_k % ratio as usize != 0
                || compress_ratios.iter().any(|&r| r != 0 && r != ratio)
            {
                return Err(
                    "qwen4exp QSA layers must share a compress ratio >1 dividing indexer.top_k"
                        .into(),
                );
            }
        }

        let ple_layers = match get("ple.layers") {
            Some(MetaValue::Array(_, values)) => values
                .iter()
                .map(|value| value.to_u64().map(|v| v as usize))
                .collect::<Option<Vec<_>>>()
                .ok_or("Invalid qwen4exp.ple.layers entry")?,
            _ => Vec::new(),
        };
        let ple_layer = match ple_layers.as_slice() {
            [] => None,
            [layer] => Some(*layer),
            _ => {
                return Err(format!(
                    "qwen4exp.ple.layers lists {} layers; only one PLE layer is supported",
                    ple_layers.len()
                ))
            }
        };
        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_row_dim,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if ple_layer.is_some() {
            let ngram_size = usize::try_from(get_u64("ple.ngram_size")?)
                .map_err(|_| "qwen4exp.ple.ngram_size does not fit usize")?;
            let heads_per_ngram = usize::try_from(get_u64("ple.heads_per_ngram")?)
                .map_err(|_| "qwen4exp.ple.heads_per_ngram does not fit usize")?;
            let conv_kernel = usize::try_from(get_u64("ple.conv_kernel")?)
                .map_err(|_| "qwen4exp.ple.conv_kernel does not fit usize")?;
            let eos = u32::try_from(get_u64("ple.eos_token_id")?)
                .map_err(|_| "qwen4exp.ple.eos_token_id does not fit u32")?;
            let image = if get("ple.image_token_id").is_some() {
                u32::try_from(get_u64("ple.image_token_id")?)
                    .map_err(|_| "qwen4exp.ple.image_token_id does not fit u32")?
            } else {
                0
            };
            let row_dim = usize::try_from(get_u64("embedding_length_per_layer_input")?)
                .map_err(|_| "qwen4exp.embedding_length_per_layer_input does not fit usize")?;
            if !(2..=8).contains(&ngram_size)
                || heads_per_ngram == 0
                || conv_kernel == 0
                || row_dim == 0
            {
                return Err(format!(
                    "Invalid qwen4exp PLE shape: ngram={ngram_size}, heads={heads_per_ngram}, conv={conv_kernel}, row={row_dim}"
                ));
            }
            let multipliers = arr_u64("ple.layer_multipliers")?;
            let offsets = arr_u32("ple.head_offsets")?;
            let vocab = arr_u32("ple.head_vocab_sizes")?;
            let n_heads = (ngram_size - 1)
                .checked_mul(heads_per_ngram)
                .filter(|&heads| heads <= 64)
                .ok_or("qwen4exp PLE head count exceeds 64")?;
            if multipliers.len() != ngram_size {
                return Err(format!(
                    "qwen4exp.ple.layer_multipliers has {} entries, need {ngram_size}",
                    multipliers.len()
                ));
            }
            if offsets.len() != n_heads || vocab.len() != n_heads {
                return Err(format!(
                    "qwen4exp PLE head tables have {}/{} entries, need {n_heads}",
                    offsets.len(),
                    vocab.len()
                ));
            }
            if offsets.iter().zip(&vocab).any(|(&offset, &size)| {
                size == 0 || u64::from(offset) + u64::from(size) > i32::MAX as u64
            }) {
                return Err("qwen4exp PLE head ranges must be nonempty and fit i32".into());
            }
            (
                ngram_size,
                heads_per_ngram,
                conv_kernel,
                eos,
                image,
                row_dim,
                multipliers,
                offsets,
                vocab,
            )
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            hc,
            hc_low_rank,
            indexer_n_head,
            indexer_head_dim,
            indexer_top_k,
            compress_ratios,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            ple_row_dim,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen35Moe {
    /// `{prefix}.expert_count`.
    pub n_expert: usize,
    /// `{prefix}.expert_used_count`.
    pub n_expert_used: usize,
    /// `{prefix}.expert_feed_forward_length`.
    pub n_ff_exp: usize,
    /// `{prefix}.expert_shared_feed_forward_length`, falling back to `n_ff`
    /// when absent or zero, as in llama.cpp's qwen35moe tensor loader.
    pub n_ff_shexp: usize,
    /// `{prefix}.expert_weights_scale` — llama.cpp applies it to the routed
    /// expert weights; defaults to 1.0.
    pub weights_scale: f32,
    /// Keep the scalar reference arithmetic for this MoE graph.
    ///
    /// The Sage A15 qwen35moe contract defaults to reference arithmetic for
    /// bit-exact parity. Models whose numerical contract allows the native
    /// SIMD/Vulkan arithmetic clear this explicitly.
    pub reference_arithmetic: bool,
}

impl Qwen35Config {
    pub(crate) fn reference_arithmetic(&self) -> bool {
        static REFERENCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.moe
            .as_ref()
            .is_some_and(|moe| moe.reference_arithmetic)
            && *REFERENCE.get_or_init(|| std::env::var("RMI_QWEN35_MOE_SIMD").as_deref() != Ok("1"))
    }

    /// Opt this model into the repository's native SIMD/Vulkan arithmetic.
    pub fn use_native_moe_arithmetic(&mut self) {
        if let Some(moe) = self.moe.as_mut() {
            moe.reference_arithmetic = false;
        }
    }

    /// Maximum sequence length from the model's context metadata.
    pub fn context_limit(&self) -> usize {
        self.n_ctx
    }

    /// Layers actually executed by the trunk: the main stack without the
    /// appended MTP (nextn) predict blocks.
    pub fn n_layer_impl(&self) -> usize {
        self.n_layer - self.n_nextn
    }
}

fn unsigned_u64(value: &MetaValue) -> Option<u64> {
    match value {
        MetaValue::Uint8(value) => Some(*value as u64),
        MetaValue::Uint16(value) => Some(*value as u64),
        MetaValue::Uint32(value) => Some(*value as u64),
        MetaValue::Uint64(value) => Some(*value),
        _ => None,
    }
}

fn full_attention_interval(value: Option<&MetaValue>) -> Result<Option<u64>, String> {
    value
        .map(|value| {
            unsigned_u64(value).ok_or_else(|| {
                "Invalid qwen35.full_attention_interval: expected unsigned integer".into()
            })
        })
        .transpose()
}

fn recurrent_layer_mask(
    n_layer: usize,
    n_nextn: usize,
    recurrent_layers: Option<&MetaValue>,
    full_attention_interval: Option<u64>,
) -> Result<Vec<bool>, String> {
    if let Some(value) = recurrent_layers {
        let MetaValue::Array(_, values) = value else {
            return Err("Invalid qwen35.attention.recurrent_layers: expected array".into());
        };
        if values.len() != n_layer {
            return Err(format!(
                "Invalid qwen35.attention.recurrent_layers length: expected {n_layer}, got {}",
                values.len()
            ));
        }
        return values
            .iter()
            .enumerate()
            .map(|(index, value)| match value {
                MetaValue::Bool(value) => Ok(*value),
                value => match unsigned_u64(value) {
                    Some(0) => Ok(false),
                    Some(1) => Ok(true),
                    _ => Err(format!(
                        "Invalid recurrent selector at layer {index}; expected 0, 1, or bool"
                    )),
                },
            })
            .collect();
    }

    let interval = full_attention_interval.unwrap_or(4);
    if interval == 0 {
        return Err("qwen35.full_attention_interval must be greater than zero".into());
    }
    // MTP (nextn) blocks are dense attention-only and never recurrent.
    let n_layer_impl = n_layer.saturating_sub(n_nextn);
    Ok((0..n_layer)
        .map(|layer| layer < n_layer_impl && ((layer as u64 + 1) % interval) != 0)
        .collect())
}

impl Qwen35Config {
    /// Build a `Qwen35Config` from a GGUF tensor source.
    pub fn from_source<S: TensorSource + ?Sized>(source: &S) -> Result<Self, String> {
        let arch = source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val);
        match arch {
            Some(prefix @ ("qwen35" | "qwen35moe" | "qwen4exp")) => {
                Self::from_source_for_arch(source, prefix)
            }
            _ => Err(format!(
                "Qwen35Config requires general.architecture=qwen35, qwen35moe or qwen4exp, got {arch:?}"
            )),
        }
    }

    pub(crate) fn from_source_for_arch<S: TensorSource + ?Sized>(
        source: &S,
        prefix: &str,
    ) -> Result<Self, String> {
        let base = crate::core::loader::model_config_from_source(source)?;

        let get_u32 = |key: &str| -> Result<u32, String> {
            source
                .metadata(&format!("{prefix}.{key}"))
                .and_then(|v| v.to_u64())
                .map(|v| v as u32)
                .ok_or_else(|| format!("Missing {prefix} metadata: {key}"))
        };

        let key_length = source
            .metadata(&format!("{prefix}.attention.key_length"))
            .and_then(|v| v.to_u64())
            .unwrap_or(base.n_embd_head as u64) as usize;
        let value_length = source
            .metadata(&format!("{prefix}.attention.value_length"))
            .and_then(|v| v.to_u64())
            .unwrap_or(base.n_embd_head as u64) as usize;

        let rope_dimension_count = source
            .metadata(&format!("{prefix}.rope.dimension_count"))
            .and_then(|v| v.to_u64())
            .unwrap_or(64) as usize;

        let rope_dimension_sections =
            match source.metadata(&format!("{prefix}.rope.dimension_sections")) {
                Some(MetaValue::Array(_, vals)) => {
                    let s: Vec<i32> = vals
                        .iter()
                        .filter_map(|v| v.to_u64().map(|x| x as i32))
                        .collect();
                    [
                        s.first().copied().unwrap_or(16),
                        s.get(1).copied().unwrap_or(16),
                        s.get(2).copied().unwrap_or(16),
                        s.get(3).copied().unwrap_or(16),
                    ]
                }
                _ => {
                    let sec = rope_dimension_count as i32 / 4;
                    [sec, sec, sec, sec]
                }
            };

        let ssm_d_conv = get_u32("ssm.conv_kernel")? as usize;
        let ssm_d_state = get_u32("ssm.state_size")? as usize;
        let ssm_n_group = get_u32("ssm.group_count")? as usize;
        let ssm_dt_rank = get_u32("ssm.time_step_rank")? as usize;
        let ssm_d_inner = get_u32("ssm.inner_size")? as usize;
        let full_attention_interval_raw =
            full_attention_interval(source.metadata(&format!("{prefix}.full_attention_interval")))?;
        let n_nextn = source
            .metadata(&format!("{prefix}.nextn_predict_layers"))
            .and_then(unsigned_u64)
            .unwrap_or(0) as usize;
        let n_layer_impl = base
            .n_layer
            .checked_sub(n_nextn)
            .filter(|&layers| layers > 0)
            .ok_or_else(|| {
                format!(
                    "Invalid qwen35 nextn layer split: blocks={}, nextn={n_nextn}",
                    base.n_layer
                )
            })?;
        if key_length == 0 || value_length == 0 || key_length != value_length {
            return Err(format!(
                "Invalid qwen35 attention head lengths: key_length={key_length}, value_length={value_length}"
            ));
        }
        if ssm_d_conv == 0
            || ssm_d_state == 0
            || ssm_n_group == 0
            || ssm_dt_rank == 0
            || ssm_d_inner == 0
            || ssm_d_inner % ssm_dt_rank != 0
            || ssm_dt_rank % ssm_n_group != 0
        {
            return Err(format!(
                "Invalid qwen35 SSM inner/rank dimensions: conv={ssm_d_conv}, state={ssm_d_state}, groups={ssm_n_group}, inner_size={ssm_d_inner}, time_step_rank={ssm_dt_rank}"
            ));
        }
        let mut is_recurrent = recurrent_layer_mask(
            base.n_layer,
            n_nextn,
            source.metadata(&format!("{prefix}.attention.recurrent_layers")),
            full_attention_interval_raw,
        )?;
        if prefix == "qwen4exp" && (n_nextn > 1 || is_recurrent[n_layer_impl..].contains(&true)) {
            return Err("Qwen4 supports at most one non-recurrent MTP block".into());
        }
        is_recurrent.truncate(n_layer_impl);
        let full_attention_interval = usize::try_from(full_attention_interval_raw.unwrap_or(4))
            .map_err(|_| "qwen35.full_attention_interval does not fit usize")?;

        // Only `qwen35moe` carries the expert keys; a dense qwen35 has none, and
        // inferring MoE from the presence of `ffn_gate_inp` alone would let a
        // truncated or mislabelled GGUF half-load.
        let moe = match source
            .metadata(&format!("{prefix}.expert_count"))
            .and_then(|v| v.to_u64())
        {
            None => None,
            Some(n_expert) => {
                let n_expert = n_expert as usize;
                let n_expert_used = source
                    .metadata(&format!("{prefix}.expert_used_count"))
                    .and_then(|v| v.to_u64())
                    .unwrap_or(0) as usize;
                if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                    return Err(format!(
                        "Invalid {prefix} expert counts: total={n_expert}, used={n_expert_used}"
                    ));
                }
                let n_ff_exp = get_u32("expert_feed_forward_length")? as usize;
                let n_ff_shexp = source
                    .metadata(&format!("{prefix}.expert_shared_feed_forward_length"))
                    .and_then(|v| v.to_u64())
                    .filter(|&width| width > 0)
                    .unwrap_or(base.n_ff as u64) as usize;
                let weights_scale = source
                    .metadata(&format!("{prefix}.expert_weights_scale"))
                    .and_then(|v| v.to_f64())
                    .unwrap_or(1.0) as f32;
                Some(Qwen35Moe {
                    n_expert,
                    n_expert_used,
                    n_ff_exp,
                    n_ff_shexp,
                    weights_scale,
                    reference_arithmetic: true,
                })
            }
        };

        let qwen4 = if prefix == "qwen4exp" {
            let params = Qwen4Params::from_source(source, prefix, base.n_layer)?;
            let has_qsa = is_recurrent
                .iter()
                .zip(&params.compress_ratios)
                .any(|(&recurrent, &ratio)| !recurrent && ratio > 0)
                || (n_nextn != 0 && params.compress_ratios[n_layer_impl] > 0);
            if has_qsa
                && (rope_dimension_count > params.indexer_head_dim || rope_dimension_count % 2 != 0)
            {
                return Err(format!(
                    "Invalid qwen4exp QSA indexer RoPE dimensions: dimension_count={rope_dimension_count} must be even and at most indexer.key_length={}",
                    params.indexer_head_dim
                ));
            }
            if let Some(layer) = params.ple_layer {
                if is_recurrent.get(layer) != Some(&true) {
                    return Err(format!(
                        "qwen4exp PLE layer {layer} must be a recurrent trunk layer"
                    ));
                }
            }
            Some(params)
        } else {
            None
        };

        Ok(Self {
            n_embd: base.n_embd,
            n_layer: base.n_layer,
            n_nextn,
            n_head: base.n_head,
            n_head_kv: base.n_head_kv,
            n_ff: base.n_ff,
            n_ctx: base.n_ctx,
            vocab_size: base.vocab_size,
            rope_freq_base: base.rope_freq_base,
            norm_eps: base.norm_eps,
            rope_dimension_count,
            rope_dimension_sections,
            ssm_d_conv,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            full_attention_interval,
            is_recurrent,
            key_length,
            value_length,
            bidirectional: false,
            moe,
            qwen4,
        })
    }

    pub fn n_embd_head(&self) -> usize {
        self.key_length
    }

    pub fn n_embd_gqa(&self) -> usize {
        self.n_head_kv * self.n_embd_head()
    }

    pub fn key_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_n_group
    }

    pub fn value_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_dt_rank
    }

    pub fn conv_dim(&self) -> usize {
        self.key_dim() * 2 + self.value_dim()
    }

    pub fn head_v_dim(&self) -> usize {
        self.ssm_d_inner / self.ssm_dt_rank
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValueType, TensorInfo};
    use std::collections::HashMap;

    #[derive(Default)]
    struct ConfigSource {
        metadata: HashMap<String, MetaValue>,
    }

    impl TensorSource for ConfigSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, _name: &str) -> Option<&TensorInfo> {
            None
        }

        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    fn qwen38_config_source() -> ConfigSource {
        use MetaValue::{Array, Float32, String as Text, Uint32};

        ConfigSource {
            metadata: HashMap::from([
                ("general.architecture".into(), Text("qwen35".into())),
                ("qwen35.embedding_length".into(), Uint32(5120)),
                ("qwen35.block_count".into(), Uint32(65)),
                ("qwen35.attention.head_count".into(), Uint32(24)),
                ("qwen35.attention.head_count_kv".into(), Uint32(4)),
                ("qwen35.attention.key_length".into(), Uint32(256)),
                ("qwen35.attention.value_length".into(), Uint32(256)),
                ("qwen35.feed_forward_length".into(), Uint32(17408)),
                ("qwen35.context_length".into(), Uint32(262144)),
                ("qwen35.vocab_size".into(), Uint32(248320)),
                ("qwen35.rope.freq_base".into(), Float32(10_000_000.0)),
                (
                    "qwen35.attention.layer_norm_rms_epsilon".into(),
                    Float32(1e-6),
                ),
                ("qwen35.rope.dimension_count".into(), Uint32(64)),
                (
                    "qwen35.rope.dimension_sections".into(),
                    Array(
                        MetaValueType::Uint32,
                        vec![Uint32(11), Uint32(11), Uint32(10), Uint32(0)],
                    ),
                ),
                ("qwen35.ssm.conv_kernel".into(), Uint32(4)),
                ("qwen35.ssm.state_size".into(), Uint32(128)),
                ("qwen35.ssm.group_count".into(), Uint32(16)),
                ("qwen35.ssm.time_step_rank".into(), Uint32(48)),
                ("qwen35.ssm.inner_size".into(), Uint32(6144)),
                ("qwen35.full_attention_interval".into(), Uint32(4)),
                ("qwen35.nextn_predict_layers".into(), Uint32(1)),
            ]),
        }
    }

    #[test]
    fn qwen35_recurrent_layers_metadata_is_authoritative() {
        let values = MetaValue::Array(
            MetaValueType::Uint32,
            [1, 0, 1, 0].into_iter().map(MetaValue::Uint32).collect(),
        );
        assert_eq!(
            recurrent_layer_mask(4, 0, Some(&values), Some(3)).unwrap(),
            vec![true, false, true, false],
        );
    }

    #[test]
    fn qwen35_recurrent_layers_reject_malformed_arrays() {
        let wrong_length = MetaValue::Array(MetaValueType::Uint32, vec![MetaValue::Uint32(1)]);
        assert!(recurrent_layer_mask(2, 0, Some(&wrong_length), Some(4)).is_err());

        let invalid_selector = MetaValue::Array(
            MetaValueType::Uint32,
            vec![MetaValue::Uint32(1), MetaValue::Uint32(2)],
        );
        assert!(recurrent_layer_mask(2, 0, Some(&invalid_selector), Some(4)).is_err());
    }

    #[test]
    fn qwen35_recurrent_layers_reject_float_selectors() {
        let float_selector = MetaValue::Array(
            MetaValueType::Float32,
            vec![MetaValue::Float32(0.5), MetaValue::Uint32(1)],
        );
        assert!(recurrent_layer_mask(2, 0, Some(&float_selector), Some(4)).is_err());
    }

    #[test]
    fn qwen35_rejects_float_interval_with_recurrent_layers() {
        let recurrent_layers = MetaValue::Array(
            MetaValueType::Uint32,
            vec![MetaValue::Uint32(1), MetaValue::Uint32(0)],
        );
        let float_interval = MetaValue::Float32(4.0);
        assert!(full_attention_interval(Some(&float_interval))
            .and_then(|interval| recurrent_layer_mask(2, 0, Some(&recurrent_layers), interval))
            .is_err());
    }

    #[test]
    fn qwen35_zero_interval_is_an_error_not_a_panic() {
        assert!(recurrent_layer_mask(4, 0, None, Some(0)).is_err());
    }

    #[test]
    fn qwen35_interval_fallback_matches_llama() {
        assert_eq!(
            recurrent_layer_mask(8, 0, None, Some(4)).unwrap(),
            vec![true, true, true, false, true, true, true, false],
        );
    }

    #[test]
    fn qwen35moe_missing_shared_width_uses_ffn_width() {
        let mut source = qwen38_config_source();
        source.metadata = source
            .metadata
            .into_iter()
            .map(|(key, value)| (key.replace("qwen35.", "qwen35moe."), value))
            .collect();
        source.metadata.insert(
            "general.architecture".into(),
            MetaValue::String("qwen35moe".into()),
        );
        source.metadata.remove("qwen35moe.feed_forward_length");
        for (key, value) in [
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
        ] {
            source
                .metadata
                .insert(format!("qwen35moe.{key}"), MetaValue::Uint32(value));
        }
        let config = Qwen35Config::from_source_for_arch(&source, "qwen35moe").unwrap();
        assert_eq!(config.n_ff, 512);
        assert_eq!(config.moe.unwrap().n_ff_shexp, 512);
    }

    fn qwen4_config_source() -> ConfigSource {
        use MetaValue::{Array, Uint32};
        use MetaValueType::{Int32, Uint64};

        let mut source = qwen38_config_source();
        source.metadata = source
            .metadata
            .into_iter()
            .map(|(key, value)| (key.replace("qwen35.", "qwen4exp."), value))
            .collect();
        source.metadata.insert(
            "general.architecture".into(),
            MetaValue::String("qwen4exp".into()),
        );
        for (key, value) in [
            ("embedding_length", 2048),
            ("block_count", 5),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("nextn_predict_layers", 1),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248044),
            ("ple.image_token_id", 248056),
            ("embedding_length_per_layer_input", 128),
        ] {
            source
                .metadata
                .insert(format!("qwen4exp.{key}"), Uint32(value));
        }
        source.metadata.remove("qwen4exp.feed_forward_length");
        source.metadata.insert(
            "qwen4exp.attention.compress_ratios".into(),
            Array(
                Int32,
                vec![
                    MetaValue::Int32(0),
                    MetaValue::Int32(0),
                    MetaValue::Int32(0),
                    MetaValue::Int32(4),
                    MetaValue::Int32(4),
                ],
            ),
        );
        source.metadata.insert(
            "qwen4exp.ple.layers".into(),
            Array(Int32, vec![MetaValue::Int32(1)]),
        );
        source.metadata.insert(
            "qwen4exp.ple.layer_multipliers".into(),
            Array(
                Uint64,
                vec![
                    MetaValue::Uint64(23703573157769),
                    MetaValue::Uint64(20109073645365),
                    MetaValue::Uint64(8052911324071),
                ],
            ),
        );
        source.metadata.insert(
            "qwen4exp.ple.head_offsets".into(),
            Array(
                Uint64,
                (0..16).map(|i| MetaValue::Uint64(i * 10_000_019)).collect(),
            ),
        );
        source.metadata.insert(
            "qwen4exp.ple.head_vocab_sizes".into(),
            Array(
                Uint64,
                (0..16).map(|_| MetaValue::Uint64(10_000_019)).collect(),
            ),
        );
        source
    }

    #[test]
    fn qwen4exp_config_reads_hyper_connections_qsa_and_ple() {
        let config = Qwen35Config::from_source(&qwen4_config_source()).unwrap();
        let qwen4 = config.qwen4.as_ref().expect("qwen4 params");
        assert_eq!((qwen4.hc, qwen4.hc_low_rank), (4, 256));
        assert_eq!(
            (
                qwen4.indexer_n_head,
                qwen4.indexer_head_dim,
                qwen4.indexer_top_k
            ),
            (4, 128, 2048)
        );
        assert_eq!(qwen4.ple_layer, Some(1));
        assert_eq!(qwen4.n_ple_heads(), 16);
        assert_eq!(qwen4.ple_total_width(), 2048);
        assert_eq!(qwen4.ple_layer_multipliers.len(), 3);
        assert_eq!(qwen4.ple_head_offsets.len(), 16);
        // 5 blocks, one MTP: four trunk layers.
        assert_eq!((config.n_layer, config.n_layer_impl()), (5, 4));
        assert_eq!(config.rope_dimension_count, 64);
        assert_eq!(config.context_limit(), 262_144);
    }

    #[test]
    fn qwen4exp_config_rejects_invalid_indexer_rope_dimensions() {
        for dimensions in [63, 130] {
            let mut source = qwen4_config_source();
            source.metadata.insert(
                "qwen4exp.rope.dimension_count".into(),
                MetaValue::Uint32(dimensions),
            );
            let error = Qwen35Config::from_source(&source).unwrap_err();
            assert!(error.contains("QSA indexer RoPE"), "{error}");
        }
    }

    #[test]
    fn qwen4exp_config_rejects_multiple_ple_layers() {
        let mut source = qwen4_config_source();
        source.metadata.insert(
            "qwen4exp.ple.layers".into(),
            MetaValue::Array(
                MetaValueType::Int32,
                vec![MetaValue::Int32(1), MetaValue::Int32(2)],
            ),
        );
        let error = Qwen35Config::from_source(&source).unwrap_err();
        assert!(error.contains("only one PLE layer"), "{error}");
    }

    #[test]
    fn qwen4exp_config_rejects_empty_ple_head_ranges() {
        let mut source = qwen4_config_source();
        source.metadata.insert(
            "qwen4exp.ple.head_vocab_sizes".into(),
            MetaValue::Array(MetaValueType::Uint64, vec![MetaValue::Uint64(0); 16]),
        );
        let error = Qwen35Config::from_source(&source).unwrap_err();
        assert!(error.contains("head ranges"), "{error}");
    }

    #[test]
    fn qwen4exp_config_rejects_invalid_compress_ratio() {
        let mut source = qwen4_config_source();
        source.metadata.insert(
            "qwen4exp.attention.compress_ratios".into(),
            MetaValue::Uint32(3),
        );
        let error = Qwen35Config::from_source(&source).unwrap_err();
        assert!(error.contains("dividing indexer.top_k"), "{error}");
    }

    #[test]
    fn qwen4exp_config_rejects_zero_hyper_connection_count() {
        let mut source = qwen4_config_source();
        source.metadata.insert(
            "qwen4exp.hyper_connection.count".into(),
            MetaValue::Uint32(1),
        );
        let error = Qwen35Config::from_source(&source).unwrap_err();
        assert!(error.contains("hyper-connection"), "{error}");
    }

    #[test]
    fn qwen35_config_accepts_qwen38_dimensions() {
        let config = Qwen35Config::from_source(&qwen38_config_source()).unwrap();

        assert_eq!(
            (config.n_layer, config.n_layer_impl(), config.n_nextn),
            (65, 64, 1)
        );
        assert_eq!((config.n_embd_head(), config.n_embd_gqa()), (256, 1024));
        assert_eq!((config.key_dim(), config.value_dim()), (2048, 6144));
        assert_eq!((config.conv_dim(), config.head_v_dim()), (10240, 128));
        assert_eq!(config.is_recurrent.len(), 64);
        assert_eq!(
            config
                .is_recurrent
                .iter()
                .filter(|&&recurrent| !recurrent)
                .count(),
            16
        );
        assert_eq!(config.rope_dimension_sections, [11, 11, 10, 0]);
    }

    fn sage_config_source() -> ConfigSource {
        let mut source = qwen38_config_source();
        source.metadata = source
            .metadata
            .into_iter()
            .map(|(key, value)| (key.replace("qwen35.", "qwen35moe."), value))
            .collect();
        source.metadata.insert(
            "general.architecture".into(),
            MetaValue::String("qwen35moe".into()),
        );
        for (key, value) in [
            ("embedding_length", 2048),
            ("block_count", 41),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
        ] {
            source
                .metadata
                .insert(format!("qwen35moe.{key}"), MetaValue::Uint32(value));
        }
        source.metadata.remove("qwen35moe.feed_forward_length");
        source
    }

    #[test]
    fn sage_moe_config_excludes_the_mtp_block() {
        let config = Qwen35Config::from_source(&sage_config_source()).unwrap();
        assert_eq!(
            (config.n_layer, config.n_layer_impl(), config.n_nextn),
            (41, 40, 1)
        );
        assert_eq!((config.n_embd, config.vocab_size), (2048, 248320));
        assert_eq!((config.n_embd_head(), config.n_embd_gqa()), (256, 512));
        assert_eq!((config.key_dim(), config.value_dim()), (2048, 4096));
        assert_eq!(config.is_recurrent.len(), 40);
        for (layer, &recurrent) in config.is_recurrent.iter().enumerate() {
            assert_eq!(recurrent, (layer + 1) % 4 != 0);
        }
        let moe = config.moe.unwrap();
        assert_eq!((moe.n_expert, moe.n_expert_used), (256, 8));
        assert_eq!((moe.n_ff_exp, moe.n_ff_shexp), (512, 512));
    }

    #[test]
    fn moe_simd_opt_in_preserves_reference_default_and_scalar_override() {
        const CHILD: &str = "RMI_QWEN35_NUMERICS_TEST_CHILD";
        if let Ok(expected) = std::env::var(CHILD) {
            let config = Qwen35Config::from_source(&sage_config_source()).unwrap();
            let _scope = crate::ops::ScalarDispatchScope::new(config.reference_arithmetic());
            assert_eq!(crate::ops::scalar_mode(), expected == "reference");
            return;
        }
        for (simd, scalar, expected) in [
            (None, false, "reference"),
            (Some("0"), false, "reference"),
            (Some("1"), false, "simd"),
            (Some("1"), true, "reference"),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args([
                "--exact",
                "models::qwen35::trunk::config::tests::moe_simd_opt_in_preserves_reference_default_and_scalar_override",
                "--nocapture",
            ]);
            child
                .env(CHILD, expected)
                .env_remove("RMI_SCALAR")
                .env_remove("RMI_QWEN35_MOE_SIMD");
            if let Some(value) = simd {
                child.env("RMI_QWEN35_MOE_SIMD", value);
            }
            if scalar {
                child.env("RMI_SCALAR", "1");
            }
            let output = child.output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
        let dense = Qwen35Config::from_source(&qwen38_config_source()).unwrap();
        assert!(!dense.reference_arithmetic());
    }

    #[test]
    fn native_moe_opt_in_clears_only_the_explicit_reference_flag() {
        let mut config = Qwen35Config::from_source(&sage_config_source()).unwrap();
        assert!(config.moe.as_ref().unwrap().reference_arithmetic);
        config.use_native_moe_arithmetic();
        assert!(!config.moe.as_ref().unwrap().reference_arithmetic);

        let mut dense = Qwen35Config::from_source(&qwen38_config_source()).unwrap();
        dense.use_native_moe_arithmetic();
        assert!(dense.moe.is_none());
    }

    #[test]
    fn sage_moe_config_rejects_invalid_experts_and_mtp_split() {
        for (key, value) in [("expert_used_count", 257), ("nextn_predict_layers", 41)] {
            let mut source = sage_config_source();
            source
                .metadata
                .insert(format!("qwen35moe.{key}"), MetaValue::Uint32(value));
            assert!(Qwen35Config::from_source(&source).is_err(), "{key}");
        }
    }

    #[test]
    fn qwen35_config_rejects_invalid_tensor_dimensions() {
        // key_length = 0 is caught by the shared loader (src/core/loader.rs)
        // before the qwen35 head-length pair check runs, so it reports the
        // single dimension it rejected rather than the pair message.
        for (key, value, expected) in [
            ("qwen35.attention.key_length", 0, "attention.key_length"),
            ("qwen35.attention.value_length", 0, "head lengths"),
            ("qwen35.attention.value_length", 128, "head lengths"),
            ("qwen35.ssm.time_step_rank", 0, "inner/rank"),
            ("qwen35.ssm.inner_size", 6145, "inner/rank"),
            ("qwen35.nextn_predict_layers", 65, "nextn layer split"),
        ] {
            let mut source = qwen38_config_source();
            source.metadata.insert(key.into(), MetaValue::Uint32(value));
            let error = Qwen35Config::from_source(&source).unwrap_err();
            assert!(error.contains(expected), "unexpected error: {error}");
        }
    }

    #[test]
    #[ignore = "requires RMI_QWEN35_MODEL"]
    fn qwen35_config_uses_real_layer_selection_metadata() {
        let path = std::env::var("RMI_QWEN35_MODEL").unwrap();
        let source =
            crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm)
                .unwrap();
        let config = Qwen35Config::from_source(source.as_ref()).unwrap();
        let expected = recurrent_layer_mask(
            config.n_layer,
            config.n_nextn,
            source.metadata("qwen35.attention.recurrent_layers"),
            full_attention_interval(source.metadata("qwen35.full_attention_interval")).unwrap(),
        )
        .unwrap();
        assert_eq!(config.is_recurrent, expected[..config.n_layer_impl()]);
    }
}
