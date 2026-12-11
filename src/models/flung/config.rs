//! FLUNG-8B configuration.
//!
//! The released checkpoint is a single `config.json` + `model.safetensors`
//! pair. This adapter deliberately validates the contract it implements
//! (embedding representation, adaLN SwiGLU blocks, flow-map decode) instead
//! of silently accepting variants the Rust path has not been written for.

use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const BLOCK_SIZE: usize = 128;
pub const MAX_CONTEXT: usize = 16384;
pub const END_OF_TURN_ID: u32 = 151645;
pub const T_MIN: f32 = 0.01;
pub const EPS_MIN: f32 = 0.001;
pub const SDE_GAMMA: f32 = 5.0;

#[derive(Clone, Debug, Deserialize)]
pub struct GenerationDefaults {
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_stable_stop")]
    pub stable_stop: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    #[serde(default = "default_seed")]
    pub seed: Option<i64>,
}

fn default_steps() -> usize {
    64
}
fn default_stable_stop() -> usize {
    4
}
fn default_temperature() -> f32 {
    0.3
}
fn default_top_p() -> f32 {
    0.9
}
fn default_max_new_tokens() -> usize {
    2048
}
fn default_seed() -> Option<i64> {
    Some(1973)
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            steps: default_steps(),
            stable_stop: default_stable_stop(),
            temperature: default_temperature(),
            top_p: default_top_p(),
            max_new_tokens: default_max_new_tokens(),
            seed: default_seed(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct FlungConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub d_model: usize,
    pub depth: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
    pub embed_rep_dim: usize,
    pub embed_scale: f32,
    pub time_embed_dim: usize,
    pub rope_theta: f64,
    pub mlp_ratio: f64,
    pub swiglu_mult: f64,
    pub mlp_type: String,
    pub rep_mode: String,
    pub input_norm: String,
    pub self_conditioning: bool,
    pub flow_map: bool,
    pub linear_bias: bool,
    pub zero_init_head: bool,
    #[serde(default)]
    pub generation_defaults: GenerationDefaults,
    #[serde(default)]
    pub sampler_fixed: Option<serde_json::Value>,
}

impl FlungConfig {
    pub fn load(directory: &Path) -> Result<Self, String> {
        let path = directory.join("config.json");
        let bytes =
            std::fs::read(&path).map_err(|error| format!("Read {}: {error}", path.display()))?;
        let config: Self = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Parse {}: {error}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    /// Load the config embedded in a FLUNG GGUF.
    pub fn from_source(source: &dyn crate::core::tensor::TensorSource) -> Result<Self, String> {
        let raw = source
            .metadata("flung.config.json")
            .and_then(crate::core::tensor::MetaValue::to_string_val)
            .ok_or("FLUNG GGUF is missing the flung.config.json metadata")?;
        let config: Self = serde_json::from_str(raw)
            .map_err(|error| format!("Parse embedded FLUNG config: {error}"))?;
        config.validate()?;
        Ok(config)
    }

    pub fn matches_source(source: &dyn crate::core::tensor::TensorSource) -> bool {
        source
            .metadata("general.architecture")
            .and_then(crate::core::tensor::MetaValue::to_string_val)
            == Some("flung")
            && source.metadata("flung.config.json").is_some()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_type != "flung" || !self.architectures.iter().any(|name| name == "FlungModel")
        {
            return Err(format!(
                "FLUNG config must declare model_type=flung and FlungModel, got {:?} {:?}",
                self.model_type, self.architectures
            ));
        }
        if self.d_model == 0
            || self.depth == 0
            || self.n_heads == 0
            || self.vocab_size == 0
            || self.time_embed_dim == 0
        {
            return Err("FLUNG config has a zero dimension".into());
        }
        if self.d_model % self.n_heads != 0 || (self.d_model / self.n_heads) % 2 != 0 {
            return Err(format!(
                "d_model={} must divide n_heads={} with an even head_dim",
                self.d_model, self.n_heads
            ));
        }
        if self.rep_mode != "embedding" {
            return Err(format!(
                "FLUNG adapter implements rep_mode=embedding, got {:?}",
                self.rep_mode
            ));
        }
        if self.input_norm != "none" {
            return Err(format!(
                "FLUNG adapter implements input_norm=none, got {:?}",
                self.input_norm
            ));
        }
        if !self.self_conditioning {
            return Err("FLUNG adapter requires self_conditioning=true".into());
        }
        if !self.flow_map {
            return Err("FLUNG adapter requires flow_map=true".into());
        }
        if self.mlp_type != "swiglu" {
            return Err(format!(
                "FLUNG adapter implements mlp_type=swiglu, got {:?}",
                self.mlp_type
            ));
        }
        if self.embed_rep_dim != self.d_model {
            return Err(format!(
                "FLUNG adapter requires embed_rep_dim == d_model, got {} vs {}",
                self.embed_rep_dim, self.d_model
            ));
        }
        if !self.embed_scale.is_finite() || self.embed_scale <= 0.0 {
            return Err("embed_scale must be positive and finite".into());
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err("rope_theta must be positive and finite".into());
        }
        if !self.swiglu_mult.is_finite() || self.swiglu_mult <= 0.0 {
            return Err("swiglu_mult must be positive and finite".into());
        }
        self.generation_defaults.validate()?;
        if let Some(fixed) = &self.sampler_fixed {
            validate_sampler_fixed(fixed)?;
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn mlp_hidden(&self) -> usize {
        let hidden = (self.swiglu_mult * self.d_model as f64).floor() as usize;
        ((hidden + 63) / 64) * 64
    }
}

impl GenerationDefaults {
    pub fn validate(&self) -> Result<(), String> {
        if self.steps < 2 {
            return Err("FLUNG steps must be at least 2 (SDE backtrack)".into());
        }
        if self.stable_stop > self.steps {
            return Err(format!(
                "FLUNG stable_stop={} exceeds steps={}",
                self.stable_stop, self.steps
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err("FLUNG temperature must be positive and finite".into());
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("FLUNG top_p must be in (0, 1]".into());
        }
        if self.max_new_tokens == 0 {
            return Err("FLUNG max_new_tokens must be positive".into());
        }
        Ok(())
    }
}

fn validate_sampler_fixed(value: &serde_json::Value) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or("config.sampler_fixed must be an object")?;
    let expect = |key: &str, expected: &str| -> Result<(), String> {
        let actual = object
            .get(key)
            .ok_or_else(|| format!("config.sampler_fixed.{key} is missing"))?;
        if actual.to_string() != expected {
            return Err(format!(
                "config.sampler_fixed.{key}={actual} differs from the implemented {expected}"
            ));
        }
        Ok(())
    };
    expect("block_size", "128")?;
    expect("t_min", "0.01")?;
    expect("eps_min", "0.001")?;
    expect("sde_gamma", "5.0")?;
    expect("noise", "\"fresh\"")?;
    expect("time_grid", "\"linear\"")?;
    expect("flow_residual_scale", "1.0")?;
    expect("self_cond_guidance", "1.0")?;
    expect("eos_token_id", "151643")?;
    expect("pad_token_id", "151643")?;
    Ok(())
}

/// Cheap directory probe used before the generic GGUF loader sees `--model`.
pub fn matches_source(source: &dyn crate::core::tensor::TensorSource) -> bool {
    FlungConfig::matches_source(source)
}

pub fn matches_dir(directory: &Path) -> bool {
    if !directory.is_dir() || !directory.join("config.json").is_file() {
        return false;
    }
    let Ok(bytes) = std::fs::read(directory.join("config.json")) else {
        return false;
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return false;
    };
    let is_flung = value.get("model_type").and_then(|v| v.as_str()) == Some("flung")
        || value
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arch| arch.iter().any(|name| name.as_str() == Some("FlungModel")));
    is_flung
        && (directory.join("model.safetensors").is_file()
            || directory.join("model.safetensors.index.json").is_file())
}

pub fn safetensor_files(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let single = directory.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index_path = directory.join("model.safetensors.index.json");
    let bytes = std::fs::read(&index_path)
        .map_err(|error| format!("Read {}: {error}", index_path.display()))?;
    let index: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Parse {}: {error}", index_path.display()))?;
    let weight_map = index
        .get("weight_map")
        .and_then(|value| value.as_object())
        .ok_or_else(|| format!("{} has no weight_map", index_path.display()))?;
    let mut names: Vec<String> = weight_map
        .values()
        .filter_map(|value| value.as_str().map(str::to_owned))
        .collect();
    names.sort();
    names.dedup();
    if names.is_empty() {
        return Err(format!("{} has an empty weight_map", index_path.display()));
    }
    names
        .into_iter()
        .map(|name| {
            let path = directory.join(&name);
            if !path.is_file() {
                return Err(format!("Missing safetensors shard {}", path.display()));
            }
            Ok(path)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["FlungModel"],
            "model_type": "flung",
            "d_model": 8,
            "depth": 1,
            "n_heads": 2,
            "vocab_size": 16,
            "embed_rep_dim": 8,
            "embed_scale": 1.2,
            "time_embed_dim": 4,
            "rope_theta": 10000.0,
            "mlp_ratio": 4.0,
            "swiglu_mult": 2.6666666666666665,
            "mlp_type": "swiglu",
            "rep_mode": "embedding",
            "input_norm": "none",
            "self_conditioning": true,
            "flow_map": true,
            "linear_bias": false,
            "zero_init_head": true,
            "generation_defaults": {"steps": 2, "stable_stop": 0, "max_new_tokens": 8},
            "sampler_fixed": {
                "block_size": 128, "t_min": 0.01, "eps_min": 0.001, "sde_gamma": 5.0,
                "noise": "fresh", "time_grid": "linear", "flow_residual_scale": 1.0,
                "self_cond_guidance": 1.0, "eos_token_id": 151643, "pad_token_id": 151643
            }
        })
    }

    #[test]
    fn accepts_the_released_contract() {
        let config: FlungConfig = serde_json::from_value(minimal()).unwrap();
        config.validate().unwrap();
        assert_eq!(config.mlp_hidden(), 64);
        assert_eq!(config.head_dim(), 4);
    }

    #[test]
    fn rejects_a_changed_sampler() {
        let mut value = minimal();
        value["sampler_fixed"]["sde_gamma"] = serde_json::json!(4.0);
        let config: FlungConfig = serde_json::from_value(value).unwrap();
        let error = config.validate().unwrap_err();
        assert!(error.contains("sde_gamma"), "{error}");
    }

    #[test]
    fn rejects_non_swiglu_mlp() {
        let mut value = minimal();
        value["mlp_type"] = serde_json::json!("gelu");
        let config: FlungConfig = serde_json::from_value(value).unwrap();
        assert!(config.validate().unwrap_err().contains("swiglu"));
    }
}
