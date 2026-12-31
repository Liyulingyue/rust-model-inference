//! Qwen3Config — hyperparameters extracted from GGUF metadata.

use super::util::optional_usize;
use crate::core::loader::{
    check_qwen3_allowed_dimensions, model_config_from_source, qwen3_arch_knobs,
};
use crate::core::tensor::{MetaValue, TensorSource};

/// The Qwen3-VL inference switches, resolved once when the model loads.
///
/// These three keys are GGUF metadata, and they reach four different places:
/// the weight-only projection path, the session's device dispatch, the
/// Vulkan dense-shape setup, and the Sophon Talker's own source wrapper.
/// Reading them where they are used means each site re-implements the same
/// question -- *what counts as "on"?* -- and the answers drift.
///
/// The rule is: **only the boolean `true` enables a switch.** The string
/// `"1"`, the number `1`, and a missing key all mean "off". It lives here
/// so that the rule has one home.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen3VlSwitches {
    /// `qwen3vl.weight_only_projections`: run the projections through the
    /// weight-only path (see `Weight::uses_q8_k`).
    pub weight_only_projections: bool,
    /// `qwen3vl.vulkan_f32_kv`: keep the KV cache in F32 on the device.
    /// A plain Qwen3 source does not carry it: the F32 KV path is the
    /// decoder's own contract, not a per-model exception.
    pub vulkan_f32_kv: bool,
    /// `qwen3vl.compensated_rms_norm`: use the compensated RMS norm.
    pub compensated_rms_norm: bool,
}

impl Qwen3VlSwitches {
    /// Read the three switches from a model's metadata.
    pub fn from_source(source: &dyn TensorSource) -> Self {
        Self {
            weight_only_projections: enabled(source, "qwen3vl.weight_only_projections"),
            vulkan_f32_kv: enabled(source, "qwen3vl.vulkan_f32_kv"),
            compensated_rms_norm: enabled(source, "qwen3vl.compensated_rms_norm"),
        }
    }
}

/// Whether a switch key carries the boolean `true`.
///
/// Anything else -- a different type, a different value, a missing key --
/// means "off". The callers used to spell this out one by one.
fn enabled(source: &dyn TensorSource, key: &str) -> bool {
    matches!(source.metadata(key), Some(MetaValue::Bool(true)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen3Rope {
    Neox,
    Mrope { sections: [i32; 4] },
    Interleaved { sections: [i32; 4], n_dims: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    pub architecture: String,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd_head_k: usize,
    pub n_embd_head_v: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub n_ctx: usize,
    pub eps: f32,
    pub freq_base: f32,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub n_deepstack_layers: usize,
    pub moe: Option<crate::core::loader::Qwen3MoeConfig>,
    pub rope: Qwen3Rope,
}

impl Qwen3Config {
    pub(crate) fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        let config = model_config_from_source(source)?;
        let knobs = qwen3_arch_knobs(source)?;

        let n_embd_head_k =
            optional_usize(source, &format!("{}.attention.key_length", knobs.arch))?
                .unwrap_or(config.n_embd_head);
        let n_embd_head_v =
            optional_usize(source, &format!("{}.attention.value_length", knobs.arch))?
                .unwrap_or(config.n_embd_head);
        if n_embd_head_k == 0 || n_embd_head_v == 0 {
            return Err(format!(
                "Invalid {} attention head lengths: key={n_embd_head_k}, value={n_embd_head_v}",
                knobs.arch
            ));
        }

        if let Some(allowed) = knobs.allowed_dimensions {
            check_qwen3_allowed_dimensions(allowed, &config, n_embd_head_k, n_embd_head_v)?;
        }

        let rope = match knobs.rope_sections {
            Some(sections) if knobs.arch == "qwen2vl" => Qwen3Rope::Mrope { sections },
            Some(sections) => Qwen3Rope::Interleaved {
                sections,
                n_dims: n_embd_head_k,
            },
            None => Qwen3Rope::Neox,
        };
        let n_deepstack_layers =
            optional_usize(source, &format!("{}.n_deepstack_layers", knobs.arch))?.unwrap_or(0);
        if knobs.arch == "mage_vl"
            && (config.vocab_size != 151936
                || n_deepstack_layers != 0
                || source
                    .metadata("mage_vl.source_revision")
                    .and_then(|v| v.to_string_val())
                    != Some(crate::models::mage_vl::REVISION))
        {
            return Err("invalid released Mage-VL-Cowork text contract".into());
        }

        Ok(Self {
            architecture: knobs.arch,
            n_embd: config.n_embd,
            n_layer: config.n_layer,
            n_head: config.n_head,
            n_head_kv: config.n_head_kv,
            n_embd_head_k,
            n_embd_head_v,
            n_ff: config.n_ff,
            vocab: config.vocab_size,
            n_ctx: config.n_ctx,
            eps: config.norm_eps,
            freq_base: config.rope_freq_base,
            has_qk_norm: knobs.has_qk_norm,
            has_qkv_bias: knobs.has_qkv_bias,
            n_deepstack_layers,
            moe: knobs.moe,
            rope,
        })
    }
}
