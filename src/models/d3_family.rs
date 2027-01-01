//! The contract checks shared by the two D3 decision models.
//!
//! `d3-turbo` and `d3.1-nano` run the same graph and speak the same
//! `d3-code-readout-v1` protocol, but they are different checkpoints: the nano
//! one is a 2B Qwen3.5 without the System One block, and the turbo one is the
//! 27B with it.
//!
//! The turbo contract is the loose one -- any directory that speaks
//! `d3-code-readout-v1` -- so the nano one has to be taken out of it
//! explicitly. That exclusion lives here rather than in either model, so the
//! two stay mutually exclusive without the older model having to know about
//! the newer one, and so the exclusion is one decision instead of two.

use serde_json::Value;
use std::path::Path;

pub(crate) const TURBO_ARCH: &str = "d3_turbo";
pub(crate) const NANO_ARCH: &str = "d3_nano";
pub(crate) const TURBO_MODEL_NAME: &str = "vllm-sr/d3-turbo";
pub(crate) const NANO_MODEL_NAME: &str = "vllm-sr/d3.1-nano";

/// The format both models speak.
pub(crate) const FORMAT_ID: &str = "d3-code-readout-v1";

fn read_json(path: &Path) -> Option<Value> {
    std::fs::read(path)
        .ok()
        .and_then(|data| serde_json::from_slice(&data).ok())
}

/// The d3.1-nano contract: the 2B Qwen3.5, prefix-bidirectional, with no
/// System One block.
///
/// The dimensions are part of the contract rather than a hint: the turbo
/// model is a different size, so the two cannot both match one directory.
pub(crate) fn is_nano_contract(path: &Path) -> bool {
    if !path.is_dir() || path.join("vela3_config.json").is_file() {
        return false;
    }
    let Some(decision) = read_json(&path.join("decision_config.json")) else {
        return false;
    };
    if decision["format_id"] != FORMAT_ID
        || decision["attention_mode"] != "prefix_bidir"
        || !decision["systemone"].is_null()
        || decision["base_model"] != "Qwen/Qwen3.5-2B"
    {
        return false;
    }
    let Some(config) = read_json(&path.join("config.json")) else {
        return false;
    };
    config["model_type"] == "qwen3_5"
        && config["text_config"]["hidden_size"].as_u64() == Some(2048)
        && config["text_config"]["num_hidden_layers"].as_u64() == Some(24)
}

/// The d3-turbo contract: speaks `d3-code-readout-v1` and is not the nano
/// checkpoint.
pub(crate) fn is_turbo_contract(path: &Path) -> bool {
    path.is_dir()
        && !path.join("vela3_config.json").is_file()
        && !is_nano_contract(path)
        && read_json(&path.join("decision_config.json"))
            .is_some_and(|config| config["format_id"] == FORMAT_ID)
}
