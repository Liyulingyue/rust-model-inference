//! Qwen35Config — hyperparameters for the Qwen3.5 hybrid LLM trunk.

use crate::core::tensor::{MetaValue, TensorSource};

pub use crate::models::qwen4::config::Qwen4Params;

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
}

impl Qwen35Config {
    pub(crate) fn reference_arithmetic(&self) -> bool {
        static REFERENCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.moe.is_some()
            && *REFERENCE.get_or_init(|| std::env::var("RMI_QWEN35_MOE_SIMD").as_deref() != Ok("1"))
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
        if prefix == "qwen4exp" {
            Qwen4Params::validate_mtp_layers(&is_recurrent[n_layer_impl..])?;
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
                })
            }
        };

        let qwen4 = if prefix == "qwen4exp" {
            Some(Qwen4Params::from_source(
                source,
                base.n_layer,
                n_nextn,
                &is_recurrent,
                rope_dimension_count,
            )?)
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
pub(in crate::models) mod tests {
    use super::*;
    use crate::core::tensor::{MetaValueType, TensorInfo};
    use std::collections::HashMap;

    #[derive(Default)]
    pub(in crate::models) struct ConfigSource {
        pub(in crate::models) metadata: HashMap<String, MetaValue>,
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

    pub(in crate::models) fn qwen38_config_source() -> ConfigSource {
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
