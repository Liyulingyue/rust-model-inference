//! Standalone d3.1-nano decision checkpoint.
//!
//! The model shares the Qwen3.5 prefix-bidirectional D3 graph and
//! `d3-code-readout-v1` protocol with `d3_turbo`, but has an explicit 2B
//! contract without the optional spatial/System One extensions.
use crate::compute::ComputePolicy;
use crate::models::d3_turbo::{self, Profile};
use serde_json::Value;
use std::path::Path;

pub const ARCH: &str = "d3_nano";
pub const MODEL_NAME: &str = "vllm-sr/d3.1-nano";

fn read_json(path: &Path) -> Option<Value> {
    std::fs::read(path)
        .ok()
        .and_then(|data| serde_json::from_slice(&data).ok())
}

pub(crate) fn is_candidate(path: &Path) -> bool {
    if !path.is_dir() || path.join("vela3_config.json").is_file() {
        return false;
    }
    if read_json(&path.join("MODEL_MANIFEST.json")).is_some_and(|manifest| {
        manifest["model_name"] == "d3.1-nano" || manifest["repo_id"] == MODEL_NAME
    }) {
        return true;
    }
    let Some(decision) = read_json(&path.join("decision_config.json")) else {
        return false;
    };
    if decision["format_id"] != "d3-code-readout-v1" {
        return false;
    }
    decision["base_model"] == "Qwen/Qwen3.5-2B"
        || read_json(&path.join("config.json")).is_some_and(|config| {
            config["text_config"]["hidden_size"].as_u64() == Some(2048)
                && config["text_config"]["num_hidden_layers"].as_u64() == Some(24)
        })
}

pub(crate) fn contract_matches(path: &Path) -> bool {
    if !path.is_dir() || path.join("vela3_config.json").is_file() {
        return false;
    }
    let Some(decision) = read_json(&path.join("decision_config.json")) else {
        return false;
    };
    if decision["format_id"] != "d3-code-readout-v1"
        || decision["attention_mode"] != "prefix_bidir"
        || !decision["systemone"].is_null()
        || decision["base_model"] != "Qwen/Qwen3.5-2B"
    {
        return false;
    }
    let Some(config) = read_json(&path.join("config.json")) else {
        return false;
    };
    if config["model_type"] != "qwen3_5"
        || config["text_config"]["hidden_size"].as_u64() != Some(2048)
        || config["text_config"]["num_hidden_layers"].as_u64() != Some(24)
    {
        return false;
    }
    true
}

pub fn matches_model(path: &Path) -> bool {
    contract_matches(path)
}

pub(crate) fn validate_manifest(path: &Path) -> Result<(), String> {
    let manifest_path = path.join("MODEL_MANIFEST.json");
    if !manifest_path.is_file() {
        return Ok(());
    }
    let data = std::fs::read(&manifest_path)
        .map_err(|error| format!("d3.1-nano MODEL_MANIFEST.json: {error}"))?;
    let manifest: Value = serde_json::from_slice(&data)
        .map_err(|error| format!("d3.1-nano MODEL_MANIFEST.json: {error}"))?;
    if manifest["model_name"] != "d3.1-nano" || manifest["repo_id"] != "vllm-sr/d3.1-nano" {
        return Err(
            "d3.1-nano requires MODEL_MANIFEST.json with model_name=d3.1-nano and repo_id=vllm-sr/d3.1-nano"
                .into(),
        );
    }
    Ok(())
}

pub fn validate_request(request: &Value) -> Result<(), String> {
    d3_turbo::validate_request(request)
}

pub struct Engine {
    inner: d3_turbo::Engine,
}

impl Engine {
    pub fn load(
        path: &Path,
        threads: usize,
        compute: ComputePolicy,
        max_context: usize,
    ) -> Result<Self, String> {
        validate_manifest(path)?;
        Ok(Self {
            inner: d3_turbo::Engine::load_profile(
                path,
                threads,
                compute,
                max_context,
                Profile::Nano,
            )?,
        })
    }

    pub fn decide(&self, request: &Value) -> Result<Value, String> {
        self.inner.decide(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model_dir(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("d3-nano-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "qwen3_5",
                "text_config": {"hidden_size": 2048, "num_hidden_layers": 24}
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            root.join("decision_config.json"),
            serde_json::to_vec(&json!({
                "format_id": "d3-code-readout-v1",
                "attention_mode": "prefix_bidir",
                "base_model": "Qwen/Qwen3.5-2B",
                "systemone": null
            }))
            .unwrap(),
        )
        .unwrap();
        root
    }

    #[test]
    fn explicit_contract_separates_d3_1_nano_from_its_neighbours() {
        let root = model_dir("matches");
        assert!(matches_model(&root));

        std::fs::write(
            root.join("MODEL_MANIFEST.json"),
            br#"{"model_name":"d3.1-nano","repo_id":"vllm-sr/d3.1-nano"}"#,
        )
        .unwrap();
        assert!(matches_model(&root));
        assert!(validate_manifest(&root).is_ok());

        let mut decision: Value =
            serde_json::from_slice(&std::fs::read(root.join("decision_config.json")).unwrap())
                .unwrap();
        decision["attention_mode"] = json!("noncausal_full_attention");
        std::fs::write(
            root.join("decision_config.json"),
            serde_json::to_vec(&decision).unwrap(),
        )
        .unwrap();
        assert!(!matches_model(&root));

        decision["attention_mode"] = json!("prefix_bidir");
        decision["systemone"] = json!({"question_types": ["box"]});
        std::fs::write(
            root.join("decision_config.json"),
            serde_json::to_vec(&decision).unwrap(),
        )
        .unwrap();
        assert!(!matches_model(&root));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn conflicting_manifest_is_an_explicit_error_not_turbo_fallback() {
        let root = model_dir("conflict");
        std::fs::write(
            root.join("MODEL_MANIFEST.json"),
            br#"{"schema":"informational"}"#,
        )
        .unwrap();
        assert!(contract_matches(&root));
        assert!(matches_model(&root));
        assert!(!d3_turbo::matches_model(&root));
        let error = validate_manifest(&root).unwrap_err();
        assert!(error.contains("MODEL_MANIFEST.json"), "{error}");
        let error = Engine::load(&root, 1, ComputePolicy::Cpu, 8192)
            .err()
            .unwrap();
        assert!(error.contains("MODEL_MANIFEST.json"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn damaged_nano_contract_is_never_turbo_fallback() {
        for (name, decision_change, config_change) in [
            ("systemone", true, false),
            ("base-model", true, false),
            ("hidden-size", false, true),
            ("layers", false, true),
        ] {
            let root = model_dir(name);
            if decision_change {
                let mut decision: Value = serde_json::from_slice(
                    &std::fs::read(root.join("decision_config.json")).unwrap(),
                )
                .unwrap();
                match name {
                    "systemone" => decision["systemone"] = json!({"question_types": ["box"]}),
                    "base-model" => decision["base_model"] = json!("custom/model"),
                    _ => unreachable!(),
                }
                std::fs::write(
                    root.join("decision_config.json"),
                    serde_json::to_vec(&decision).unwrap(),
                )
                .unwrap();
            }
            if config_change {
                let mut config: Value =
                    serde_json::from_slice(&std::fs::read(root.join("config.json")).unwrap())
                        .unwrap();
                match name {
                    "hidden-size" => config["text_config"]["hidden_size"] = json!(1024),
                    "layers" => config["text_config"]["num_hidden_layers"] = json!(23),
                    _ => unreachable!(),
                }
                std::fs::write(
                    root.join("config.json"),
                    serde_json::to_vec(&config).unwrap(),
                )
                .unwrap();
            }
            assert!(!contract_matches(&root), "{name}");
            assert!(is_candidate(&root), "{name}");
            assert!(!d3_turbo::matches_model(&root), "{name}");
            let error = Engine::load(&root, 1, ComputePolicy::Cpu, 8192)
                .err()
                .unwrap();
            assert!(error.contains("d3_nano"), "{name}: {error}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn plain_qwen_3_5_2b_directory_is_not_a_d3_decision_model() {
        let root = model_dir("plain-2b");
        std::fs::remove_file(root.join("decision_config.json")).unwrap();
        assert!(!is_candidate(&root));
        assert!(!matches_model(&root));
        assert!(!d3_turbo::matches_model(&root));
        std::fs::remove_dir_all(root).unwrap();
    }
}
