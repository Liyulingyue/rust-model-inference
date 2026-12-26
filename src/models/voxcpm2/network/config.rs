use serde::Deserialize;
use std::fmt::Display;

#[derive(Debug, Deserialize)]
pub(super) struct Config {
    architecture: String,
    lm_config: LmConfig,
    encoder_config: LocalConfig,
    dit_config: DitConfig,
    residual_lm_num_layers: usize,
    residual_lm_no_rope: bool,
    scalar_quantization_latent_dim: usize,
    scalar_quantization_scale: u32,
    max_length: usize,
    patch_size: usize,
    feat_dim: usize,
}

#[derive(Debug, Deserialize)]
struct LmConfig {
    hidden_size: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    kv_channels: usize,
    rope_scaling: RopeScaling,
    vocab_size: usize,
    use_mup: bool,
    #[serde(default)]
    no_rope: bool,
    bos_token_id: u32,
    eos_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct RopeScaling {
    #[serde(rename = "type")]
    kind: String,
    short_factor: Vec<f32>,
    long_factor: Vec<f32>,
    original_max_position_embeddings: usize,
}

#[derive(Debug, Deserialize)]
struct LocalConfig {
    hidden_dim: usize,
    ffn_dim: usize,
    num_heads: usize,
    num_layers: usize,
    kv_channels: usize,
}

impl LocalConfig {
    fn validate(&self, field: &str) -> Result<(), String> {
        for (name, actual, expected) in [
            ("hidden_dim", self.hidden_dim, 1024),
            ("ffn_dim", self.ffn_dim, 4096),
            ("num_heads", self.num_heads, 16),
            ("num_layers", self.num_layers, 12),
            ("kv_channels", self.kv_channels, 128),
        ] {
            expect_value(&format!("{field}.{name}"), actual, expected)?;
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct DitConfig {
    #[serde(flatten)]
    stack: LocalConfig,
    #[serde(default)]
    dit_mean_mode: bool,
    cfm_config: CfmConfig,
}

#[derive(Debug, Deserialize)]
struct CfmConfig {
    solver: String,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct StackShape {
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub epsilon: f32,
}

impl StackShape {
    pub(super) fn q_width(self) -> usize {
        self.heads * self.head_dim
    }

    pub(super) fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
}

impl Config {
    pub(super) fn parse(json: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(json)
            .map_err(|error| format!("Invalid voxcpm2.config.json: {error}"))?;
        let lm = &config.lm_config;
        expect_value("architecture", config.architecture.as_str(), "voxcpm2")?;
        expect_value("lm_config.hidden_size", lm.hidden_size, 2048)?;
        expect_value("lm_config.intermediate_size", lm.intermediate_size, 6144)?;
        expect_value("lm_config.num_attention_heads", lm.num_attention_heads, 16)?;
        expect_value("lm_config.num_key_value_heads", lm.num_key_value_heads, 2)?;
        expect_value("lm_config.kv_channels", lm.kv_channels, 128)?;
        expect_value("lm_config.num_hidden_layers", lm.num_hidden_layers, 28)?;
        expect_value("lm_config.vocab_size", lm.vocab_size, 73448)?;
        expect_value("lm_config.bos_token_id", lm.bos_token_id, 1)?;
        expect_value("lm_config.eos_token_id", lm.eos_token_id, 2)?;
        expect_value("lm_config.use_mup", lm.use_mup, false)?;
        expect_value("lm_config.no_rope", lm.no_rope, false)?;
        expect_value("lm_config.rope_theta", lm.rope_theta, 10000.0)?;
        expect_value("lm_config.rms_norm_eps", lm.rms_norm_eps, 1.0e-5)?;
        expect_value(
            "lm_config.max_position_embeddings",
            lm.max_position_embeddings,
            32768,
        )?;
        expect_value("residual_lm_num_layers", config.residual_lm_num_layers, 8)?;
        expect_value("residual_lm_no_rope", config.residual_lm_no_rope, true)?;
        expect_value(
            "scalar_quantization_latent_dim",
            config.scalar_quantization_latent_dim,
            512,
        )?;
        expect_value(
            "scalar_quantization_scale",
            config.scalar_quantization_scale,
            9,
        )?;
        expect_value("patch_size", config.patch_size, 4)?;
        expect_value("feat_dim", config.feat_dim, 64)?;
        expect_value("max_length", config.max_length, 8192)?;
        config.encoder_config.validate("encoder_config")?;
        config.dit_config.stack.validate("dit_config")?;
        expect_value(
            "dit_config.dit_mean_mode",
            config.dit_config.dit_mean_mode,
            false,
        )?;
        expect_value(
            "dit_config.cfm_config.solver",
            config.dit_config.cfm_config.solver.as_str(),
            "euler",
        )?;

        let rope = &lm.rope_scaling;
        expect_value(
            "lm_config.rope_scaling.type",
            rope.kind.as_str(),
            "longrope",
        )?;
        expect_value(
            "lm_config.rope_scaling.original_max_position_embeddings",
            rope.original_max_position_embeddings,
            32768,
        )?;
        for (name, factors) in [
            ("short_factor", &rope.short_factor),
            ("long_factor", &rope.long_factor),
        ] {
            let field = format!("lm_config.rope_scaling.{name}");
            expect_value(&format!("{field}.len"), factors.len(), lm.kv_channels / 2)?;
            for (index, &factor) in factors.iter().enumerate() {
                if !factor.is_finite() || factor <= 0.0 || !factor.recip().is_finite() {
                    return Err(format!("VoxCPM2 {field}[{index}] must be positive with a finite reciprocal, got {factor}"));
                }
            }
        }
        Ok(config)
    }

    pub(super) fn base(&self) -> StackShape {
        let lm = &self.lm_config;
        StackShape {
            width: lm.hidden_size,
            ffn: lm.intermediate_size,
            heads: lm.num_attention_heads,
            kv_heads: lm.num_key_value_heads,
            head_dim: lm.kv_channels,
            layers: lm.num_hidden_layers,
            epsilon: lm.rms_norm_eps,
        }
    }

    pub(super) fn residual(&self) -> StackShape {
        StackShape {
            layers: self.residual_lm_num_layers,
            ..self.base()
        }
    }

    fn local(&self, local: &LocalConfig) -> StackShape {
        StackShape {
            width: local.hidden_dim,
            ffn: local.ffn_dim,
            heads: local.num_heads,
            head_dim: local.kv_channels,
            layers: local.num_layers,
            ..self.base()
        }
    }

    pub(super) fn encoder(&self) -> StackShape {
        self.local(&self.encoder_config)
    }

    pub(super) fn dit(&self) -> StackShape {
        self.local(&self.dit_config.stack)
    }

    pub(super) fn context_len(&self) -> usize {
        self.max_length
    }

    pub(super) fn vocab_size(&self) -> usize {
        self.lm_config.vocab_size
    }

    pub(super) fn feat_dim(&self) -> usize {
        self.feat_dim
    }

    pub(super) fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub(super) fn fsq_dim(&self) -> usize {
        self.scalar_quantization_latent_dim
    }

    pub(super) fn fsq_scale(&self) -> f32 {
        self.scalar_quantization_scale as f32
    }

    pub(super) fn rope(&self) -> super::Rope {
        let lm = &self.lm_config;
        let scale = &lm.rope_scaling;
        // The reference initializes the LongRoPE table for 32768 positions,
        // which equals the original context. Thus it picks the short factors
        // and the magnitude multiplier is one. We only need the used prefix.
        super::Rope::build(
            self.context_len().max(2 * self.patch_size + 3),
            lm.kv_channels,
            lm.rope_theta,
            &scale.short_factor,
            1.0,
        )
    }
}

fn expect_value<T: PartialEq + Display>(field: &str, actual: T, expected: T) -> Result<(), String> {
    if actual != expected {
        return Err(format!("VoxCPM2 {field} must be {expected}, got {actual}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn valid_config() -> Value {
        let local = json!({"hidden_dim": 1024, "ffn_dim": 4096, "num_heads": 16, "num_layers": 12, "kv_channels": 128});
        let mut dit = local.clone();
        dit["dit_mean_mode"] = json!(false);
        dit["cfm_config"] = json!({"solver": "euler"});
        json!({
            "architecture": "voxcpm2",
            "lm_config": {
                "hidden_size": 2048, "intermediate_size": 6144,
                "num_attention_heads": 16, "num_key_value_heads": 2, "kv_channels": 128,
                "num_hidden_layers": 28, "vocab_size": 73448, "bos_token_id": 1, "eos_token_id": 2,
                "use_mup": false, "no_rope": false, "rope_theta": 10000.0,
                "rms_norm_eps": 1.0e-5, "max_position_embeddings": 32768,
                "rope_scaling": {
                    "type": "longrope", "original_max_position_embeddings": 32768,
                    "short_factor": vec![1.0; 64], "long_factor": vec![2.0; 64],
                },
            },
            "encoder_config": local, "dit_config": dit,
            "residual_lm_num_layers": 8, "residual_lm_no_rope": true,
            "scalar_quantization_latent_dim": 512, "scalar_quantization_scale": 9,
            "max_length": 8192, "patch_size": 4, "feat_dim": 64,
        })
    }

    #[test]
    fn parse_released_stack_geometry_without_weights() {
        let parsed = Config::parse(&valid_config().to_string()).unwrap();
        assert_eq!(parsed.context_len(), 8192);
        assert_eq!(parsed.residual().layers, 8);
        for shape in [
            parsed.base(),
            parsed.residual(),
            parsed.encoder(),
            parsed.dit(),
        ] {
            assert_eq!(shape.q_width(), 2048);
            assert_eq!(shape.kv_width(), 256);
        }
    }

    #[test]
    fn parser_reports_each_invalid_field() {
        let valid = valid_config();
        let check = |field: &str, value: Value| {
            let mut bad = valid.clone();
            *bad.pointer_mut(&format!("/{}", field.replace('.', "/")))
                .unwrap() = value;
            let error = Config::parse(&bad.to_string()).unwrap_err();
            assert!(
                error.contains(&format!("VoxCPM2 {field}")),
                "{field}: {error}"
            );
            assert!(
                error.contains("must be") && error.contains("got"),
                "{error}"
            );
        };
        for field in [
            "lm_config.hidden_size",
            "lm_config.intermediate_size",
            "lm_config.num_attention_heads",
            "lm_config.num_key_value_heads",
            "lm_config.kv_channels",
            "lm_config.num_hidden_layers",
            "lm_config.vocab_size",
            "lm_config.bos_token_id",
            "lm_config.eos_token_id",
            "lm_config.rope_theta",
            "lm_config.rms_norm_eps",
            "lm_config.max_position_embeddings",
            "lm_config.rope_scaling.original_max_position_embeddings",
            "residual_lm_num_layers",
            "scalar_quantization_latent_dim",
            "scalar_quantization_scale",
            "patch_size",
            "feat_dim",
            "max_length",
        ] {
            check(field, json!(0));
        }
        for prefix in ["encoder_config", "dit_config"] {
            for field in [
                "hidden_dim",
                "ffn_dim",
                "num_heads",
                "num_layers",
                "kv_channels",
            ] {
                check(&format!("{prefix}.{field}"), json!(0));
            }
        }
        for field in [
            "lm_config.use_mup",
            "lm_config.no_rope",
            "dit_config.dit_mean_mode",
        ] {
            check(field, json!(true));
        }
        check("residual_lm_no_rope", json!(false));
        for field in [
            "architecture",
            "lm_config.rope_scaling.type",
            "dit_config.cfm_config.solver",
        ] {
            check(field, json!("other"));
        }
    }

    #[test]
    fn parser_reports_longrope_factor_lengths_and_indices() {
        for (name, value) in [("short_factor", 0.0), ("long_factor", 1.0e-45)] {
            let mut bad = valid_config();
            let factors = &mut bad["lm_config"]["rope_scaling"][name];
            factors.as_array_mut().unwrap().pop();
            let error = Config::parse(&bad.to_string()).unwrap_err();
            assert!(error.contains(&format!(
                "lm_config.rope_scaling.{name}.len must be 64, got 63"
            )));
            let factors = &mut bad["lm_config"]["rope_scaling"][name];
            factors.as_array_mut().unwrap().push(json!(1.0));
            factors[5] = json!(value);
            let error = Config::parse(&bad.to_string()).unwrap_err();
            assert!(error.contains(&format!("lm_config.rope_scaling.{name}[5]")));
        }
    }
}
