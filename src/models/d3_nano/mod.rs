//! Standalone d3.1-nano decision checkpoint.
//!
//! The model shares the Qwen3.5 prefix-bidirectional D3 graph and
//! `d3-code-readout-v1` protocol with `d3_turbo`, but has an explicit 2B
//! contract without the optional spatial/System One extensions.
use crate::compute::ComputePolicy;
use crate::models::d3_turbo::{self, Profile};
use serde_json::Value;
use std::path::Path;

pub const ARCH: &str = crate::models::d3_family::NANO_ARCH;
pub const MODEL_NAME: &str = crate::models::d3_family::NANO_MODEL_NAME;

/// The contract check lives with the turbo one, so that the two stay mutually
/// exclusive in one place instead of each one excluding the other.
pub(crate) fn contract_matches(path: &Path) -> bool {
    crate::models::d3_family::is_nano_contract(path)
}

pub fn matches_model(path: &Path) -> bool {
    contract_matches(path)
}

pub(crate) fn validate_manifest(path: &Path) -> Result<(), String> {
    // A converted GGUF carries its own identity -- the loader checks
    // `general.architecture=d3_nano` before it gets here -- and it has no
    // manifest to check. The manifest is the *directory's* credential, so
    // the requirement is a directory one.
    if !path.is_dir() {
        return Ok(());
    }
    let manifest_path = path.join("MODEL_MANIFEST.json");
    if !manifest_path.is_file() {
        // The manifest is what names the checkpoint, and the directory
        // contract below is only a shape check: a directory that happens to
        // carry a 2B Qwen3.5 config is not a d3.1-nano unless it says so.
        return Err(
            "d3.1-nano requires MODEL_MANIFEST.json with model_name=d3.1-nano and repo_id=vllm-sr/d3.1-nano"
                .into(),
        );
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
    fn a_missing_manifest_is_an_explicit_error() {
        let root = model_dir("no-manifest");
        assert!(matches_model(&root));
        let error = validate_manifest(&root).unwrap_err();
        assert!(error.contains("MODEL_MANIFEST.json"), "{error}");
        let error = Engine::load(&root, 1, ComputePolicy::Cpu, 8192)
            .err()
            .unwrap();
        assert!(error.contains("MODEL_MANIFEST.json"), "{error}");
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
}
