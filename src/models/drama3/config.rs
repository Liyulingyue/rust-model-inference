//! Fish Omni v1. Shapes come from the two independent configs, not from
//! Qwen defaults (notably the tower uses interleaved RoPE and QK norm).
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

#[derive(Deserialize)]
pub(super) struct Config {
    pub text_config: Text,
    pub audio_decoder_config: Audio,
    pub semantic_start_token_id: usize,
    pub semantic_end_token_id: usize,
    pub eos_token_id: usize,
    #[serde(skip)]
    pub fp8: bool,
}

#[derive(Deserialize)]
pub(super) struct Text {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layer_types: Vec<String>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f32,
    pub rope_parameters: Rope,
    pub max_position_embeddings: usize,
}
fn yes() -> bool {
    true
}

#[derive(Deserialize)]
pub(super) struct Rope {
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
}
#[derive(Deserialize)]
pub(super) struct Audio {
    pub dim: usize,
    pub intermediate_size: usize,
    pub n_head: usize,
    pub n_local_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub rope_base: f32,
    pub rotary_percent: f32,
    pub shared_enrichment_layers: usize,
}

pub fn is_model(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .is_some_and(|v| v["model_type"] == "fish_omni")
}

impl Config {
    pub(super) fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse(
            serde_json::from_slice(&bytes).map_err(|e| format!("Drama 3 config.json: {e}"))?,
        )
    }
    pub(super) fn parse(v: Value) -> Result<Self, String> {
        let t = &v["text_config"];
        let a = &v["audio_decoder_config"];
        let q = &v["quantization_config"];
        macro_rules! require {
            ($cond:expr, $key:expr) => {
                if !($cond) {
                    return Err(format!("Drama 3 invalid or unsupported {}", $key));
                }
            };
        }
        require!(
            v["model_type"] == "fish_omni"
                && v["architectures"] == serde_json::json!(["FishOmniModel"])
                && v["fish_schema_version"] == 1,
            "architecture / fish_schema_version"
        );
        require!(
            v["audio_encoder_config"].is_null()
                && v["speech_template_version"] == "reference-bracket-v1",
            "audio_encoder_config / speech_template_version"
        );
        require!(
            q.is_null()
                || (q["quant_method"] == "bsgemm-moe"
                    && q["weight_block_size"] == serde_json::json!([128, 128])
                    && q["activation_scheme"] == "dynamic"),
            "quantization_config (expected bsgemm-moe 128x128)"
        );
        require!(
            matches!(
                t["model_type"].as_str(),
                Some("fish_omni_text" | "qwen3_5_moe_text")
            ) && t["rope_parameters"]["rope_type"] == "default"
                && t["hidden_act"] == "silu",
            "text_config model / rope / activation"
        );
        for (key, expected) in [
            ("rotary_interleaved", false),
            ("use_qk_norm", true),
            ("attn_output_gate", true),
            ("layernorm_zero_centered_gamma", true),
            ("shared_expert_gate", true),
            ("tie_word_embeddings", false),
            ("attention_bias", false),
        ] {
            require!(t[key] == expected, format!("text_config.{key}"));
        }
        require!(
            a["model_type"] == "fish_qwen3_audio_decoder"
                && a["decoder_type"] == "codebook_mtp_shared"
                && a["mtp_spec"]["attention_variant"] == "full_attention"
                && a["dropout"] == 0.0,
            "audio_decoder_config decoder_type / attention_variant"
        );
        for (key, expected) in [
            ("rotary_interleaved", true),
            ("attention_output_gate", true),
            ("layernorm_zero_centered_gamma", true),
            ("use_moe", false),
            ("mtp_use_swa", false),
            ("attention_qkv_bias", false),
            ("attention_o_bias", false),
        ] {
            require!(a[key] == expected, format!("audio_decoder_config.{key}"));
        }
        require!(
            a["num_codebooks"] == 10
                && a["vocab_size"] == 4096
                && a["vq_feature_placement"] == "backbone_partial"
                && a["vq_backbone_codebooks"] == 1,
            "DAC codebooks or backbone placement"
        );
        require!(
            a["n_layer"] == a["shared_enrichment_layers"] && a["text_dim"] == a["dim"],
            "shared_enrichment_layers / text_dim"
        );
        let fp8 = !q.is_null();
        let mut c: Self =
            serde_json::from_value(v.clone()).map_err(|e| format!("Drama 3 config.json: {e}"))?;
        c.fp8 = fp8;
        let x = &c.text_config;
        let y = &c.audio_decoder_config;
        require!(
            (1..=128).contains(&x.num_hidden_layers)
                && x.layer_types.len() == x.num_hidden_layers
                && x.layer_types.iter().all(|k| matches!(k.as_str(), "linear_attention" | "full_attention"))
                && t["mlp_layer_types"].as_array().is_some_and(|l|
                    l.len() == x.num_hidden_layers && l.iter().all(|s| s == "moe")),
            "layer_types / mlp_layer_types"
        );
        require!(
            x.hidden_size == y.dim && (1..=16).contains(&y.shared_enrichment_layers),
            "hidden_size / tower dim"
        );
        require!(
            x.vocab_size <= 1_000_000
                && c.semantic_end_token_id < x.vocab_size
                && c.semantic_start_token_id.checked_add(4095) == Some(c.semantic_end_token_id)
                && c.eos_token_id < x.vocab_size
                && !(c.semantic_start_token_id..=c.semantic_end_token_id).contains(&c.eos_token_id)
                && t["eos_token_id"] == c.eos_token_id,
            "semantic band / eos_token_id"
        );
        require!(
            x.max_position_embeddings > 0
                && [
                    x.hidden_size,
                    x.moe_intermediate_size,
                    x.shared_expert_intermediate_size,
                    y.intermediate_size
                ]
                .iter()
                .all(|d| (1..=65536).contains(d)),
            "hidden dimensions / context"
        );
        require!(
            (1..=1024).contains(&x.num_experts)
                && (1..=x.num_experts).contains(&x.num_experts_per_tok)
                && (!fp8 || (x.hidden_size % 128 == 0 && x.moe_intermediate_size % 128 == 0)),
            "expert geometry / block alignment"
        );
        require!(
            (1..=256).contains(&x.linear_num_value_heads)
                && x.linear_num_key_heads > 0
                && x.linear_num_value_heads % x.linear_num_key_heads == 0
                && (1..=1024).contains(&x.linear_key_head_dim)
                && (1..=1024).contains(&x.linear_value_head_dim)
                && (1..=128).contains(&x.linear_conv_kernel_dim),
            "linear_attention geometry"
        );
        // Bound the combined recurrent allocation, even if each individual
        // dimension looks valid. The published checkpoint uses 63.75 MiB.
        let n_linear = x
            .layer_types
            .iter()
            .filter(|s| s.as_str() == "linear_attention")
            .count();
        let v = x.linear_num_value_heads * x.linear_value_head_dim;
        let channels = 2 * x.linear_num_key_heads * x.linear_key_head_dim + v;
        let states = n_linear * (v * x.linear_key_head_dim + channels * x.linear_conv_kernel_dim);
        require!(
            states <= (256 * 1024 * 1024) / std::mem::size_of::<f32>(),
            "GDN state size"
        );
        for (heads, kv, dim, factor, base, eps) in [
            (
                x.num_attention_heads,
                x.num_key_value_heads,
                x.head_dim,
                x.rope_parameters.partial_rotary_factor,
                x.rope_parameters.rope_theta,
                x.rms_norm_eps,
            ),
            (
                y.n_head,
                y.n_local_heads,
                y.head_dim,
                y.rotary_percent,
                y.rope_base,
                y.norm_eps,
            ),
        ] {
            let width = (dim as f32 * factor) as usize;
            require!(
                (1..=256).contains(&heads)
                    && kv > 0
                    && heads % kv == 0
                    && (1..=1024).contains(&dim)
                    && width > 0
                    && width <= dim
                    && width % 2 == 0
                    && base.is_finite()
                    && base > 0.
                    && eps.is_finite()
                    && eps > 0.,
                "GQA / rotary geometry / norm epsilon"
            );
        }
        Ok(c)
    }
}
