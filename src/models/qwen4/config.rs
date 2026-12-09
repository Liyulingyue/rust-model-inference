//! Qwen4-specific hyperparameters and metadata validation.

use crate::core::tensor::{MetaValue, TensorSource};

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

    pub(crate) fn validate_mtp_layers(mtp_layers: &[bool]) -> Result<(), String> {
        if mtp_layers.len() > 1 || mtp_layers.contains(&true) {
            return Err("Qwen4 supports at most one non-recurrent MTP block".into());
        }
        Ok(())
    }

    pub(crate) fn from_source<S: TensorSource + ?Sized>(
        source: &S,
        n_layers: usize,
        n_nextn: usize,
        is_recurrent: &[bool],
        rope_dimension_count: usize,
    ) -> Result<Self, String> {
        let prefix = "qwen4exp";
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

        let params = Self {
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
        };

        let has_qsa = is_recurrent
            .iter()
            .zip(&params.compress_ratios)
            .any(|(&recurrent, &ratio)| !recurrent && ratio > 0)
            || (n_nextn != 0 && params.compress_ratios[is_recurrent.len()] > 0);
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
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use crate::core::tensor::{MetaValue, MetaValueType};
    use crate::models::qwen35::trunk::config::tests::{qwen38_config_source, ConfigSource};
    use crate::models::qwen35::trunk::config::Qwen35Config;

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
}
