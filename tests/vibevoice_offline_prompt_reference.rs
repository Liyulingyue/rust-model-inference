//! VibeVoice ASR offline (non-streaming) prompt parity test.
//!
//! The offline checkpoint replaces a run of `<|box_start|>` placeholders in a
//! chat-template prompt with the projected audio features. This checks the
//! token ids around that run against the upstream tokenizer
//! (tools/oracle/vibevoice/vibevoice_offline_prompt_oracle.py).
//!
//! Skips when the oracle dump or the GGUF is absent, so CI without the
//! checkpoint stays green.

use std::path::PathBuf;
use std::sync::Arc;

use rust_model_inference::core::tokenizer::BPETokenizer;
use rust_model_inference::format::ggufrs::{open_model_source, ComponentRole};
use rust_model_inference::models::vibevoice_asr::generate::build_offline_prompt;

fn oracle_path() -> PathBuf {
    std::env::var_os("VIBEVOICE_OFFLINE_PROMPT_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/vv-oracle/offline_prompt.json"))
}

fn model_path() -> PathBuf {
    std::env::var_os("VIBEVOICE_ASR_LLM")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf")
        })
}

#[test]
fn offline_prompt_matches_the_upstream_tokenizer() {
    let oracle = oracle_path();
    if !oracle.is_file() {
        eprintln!("skipping: oracle dump not found at {}", oracle.display());
        return;
    }
    let model = model_path();
    if !model.is_file() {
        eprintln!("skipping: GGUF not found at {}", model.display());
        return;
    }
    let payload: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&oracle).expect("read oracle dump"))
            .expect("parse oracle dump");
    let duration = payload["duration"].as_f64().expect("duration");
    let context_info = payload["context_info"].as_str();

    let source: Arc<dyn rust_model_inference::core::tensor::TensorSource> =
        Arc::from(open_model_source(&model, ComponentRole::Llm).expect("open the VibeVoice LLM"));
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
        .expect("tokenizer from the GGUF metadata");

    let (prefix, suffix) =
        build_offline_prompt(&tokenizer, duration, context_info).expect("build the prompt");

    let expected_prefix: Vec<u32> =
        serde_json::from_value(payload["prefix"].clone()).expect("prefix ids");
    let expected_suffix: Vec<u32> =
        serde_json::from_value(payload["suffix"].clone()).expect("suffix ids");

    assert_eq!(
        prefix, expected_prefix,
        "offline prompt prefix differs from the upstream tokenizer"
    );
    assert_eq!(
        suffix, expected_suffix,
        "offline prompt suffix differs from the upstream tokenizer"
    );
    eprintln!(
        "offline prompt matches: prefix {} ids, suffix {} ids",
        prefix.len(),
        suffix.len()
    );
}
