//! Real-weight alignment for Kreflux-Reward-9B.
//!
//! Enable with:
//!   RMI_KREFLUX_REWARD_GGUF=/path/to/Kreflux-Reward-9B-BF16.gguf
//!   RMI_KREFLUX_REWARD_ORACLE=/path/to/oracle.json
//!
//! The oracle is produced by `tools/oracle/kreflux_reward/oracle.py` with
//! torch 2.10.0 / transformers 5.3.0 from the original BF16 safetensors.

use std::path::PathBuf;
use std::sync::Arc;

use rust_model_inference::compute::ComputePolicy;
use rust_model_inference::core::scratchpad::KvFormat;
use rust_model_inference::core::thread_pool::ComputePool;
use rust_model_inference::models::qwen35::trunk::run_classify_qwen35_with_batch;
use rust_model_inference::models::qwen35::Qwen35RewardModel;
use rust_model_inference::{GGUFLoader, TensorSource};
use serde_json::Value;

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn compute_policy() -> ComputePolicy {
    match std::env::var("RMI_KREFLUX_REWARD_COMPUTE").as_deref() {
        Ok("cpu") | Err(_) => ComputePolicy::Cpu,
        Ok("auto") => ComputePolicy::Auto,
        Ok("vulkan") => ComputePolicy::Vulkan,
        Ok(other) => panic!("unsupported RMI_KREFLUX_REWARD_COMPUTE={other:?}"),
    }
}

#[test]
fn tokenizer_and_scores_match_transformers_oracle() {
    let Some(gguf_path) = env_path("RMI_KREFLUX_REWARD_GGUF") else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_GGUF to enable real-weight alignment");
        return;
    };
    let Some(oracle_path) = env_path("RMI_KREFLUX_REWARD_ORACLE") else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_ORACLE to enable real-weight alignment");
        return;
    };
    let _compute_scope = compute_policy().configure_cli().unwrap();
    let oracle: Value =
        serde_json::from_slice(&std::fs::read(&oracle_path).expect("read oracle")).unwrap();
    let cases = oracle["cases"].as_array().expect("oracle cases");
    let source: Arc<dyn TensorSource> = Arc::new(GGUFLoader::from_file(gguf_path).unwrap());
    let pool = Arc::new(ComputePool::new(4));
    let mut model = Qwen35RewardModel::from_source(source.as_ref(), pool, 64).unwrap();
    let quant = std::env::var("RMI_KREFLUX_REWARD_QUANT").unwrap_or_else(|_| "bf16".into());
    let (max_abs_limit, relative_l2_limit, cosine_min) = match quant.as_str() {
        "bf16" | "f16" | "f32" => (0.25f32, 0.05f32, 0.998f32),
        "q8_0" => (1.0, 0.25, 0.95),
        "q6_k" => (0.75, 0.15, 0.98),
        "q5_k" => (1.5, 0.30, 0.92),
        "q4_k" => (4.0, 0.50, 0.85),
        other => panic!("unsupported RMI_KREFLUX_REWARD_QUANT={other:?}"),
    };

    let mut expected_scores = Vec::with_capacity(cases.len());
    let mut actual_scores = Vec::with_capacity(cases.len());
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let prompt = case["prompt"].as_str().unwrap();
        let response = case["response"].as_str().unwrap();
        let expected_ids: Vec<u32> = case["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as u32)
            .collect();
        let expected_rendered = case["rendered"].as_str().unwrap();
        let actual_rendered = model.render_prompt(prompt, response).unwrap();
        assert_eq!(
            actual_rendered, expected_rendered,
            "{id}: rendered chat text diverged"
        );
        let actual_ids = model.tokenize_prompt(prompt, response).unwrap();
        assert_eq!(actual_ids, expected_ids, "{id}: token IDs diverged");
        let expected = case["score"].as_f64().unwrap() as f32;
        let actual = model.score_response(prompt, response, None).unwrap();
        eprintln!("{id}: rust={actual:+.9} oracle={expected:+.9}");
        expected_scores.push(expected);
        actual_scores.push(actual);
    }

    let max_abs = actual_scores
        .iter()
        .zip(&expected_scores)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0f32, f32::max);
    let squared_error: f32 = actual_scores
        .iter()
        .zip(&expected_scores)
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum();
    let rmse = (squared_error / actual_scores.len() as f32).sqrt();
    let expected_norm = expected_scores
        .iter()
        .map(|score| score * score)
        .sum::<f32>()
        .sqrt();
    let relative_l2 = squared_error.sqrt() / expected_norm.max(1e-30);
    let dot: f32 = actual_scores
        .iter()
        .zip(&expected_scores)
        .map(|(actual, expected)| actual * expected)
        .sum();
    let actual_norm = actual_scores
        .iter()
        .map(|score| score * score)
        .sum::<f32>()
        .sqrt();
    let cosine = dot / (actual_norm * expected_norm).max(1e-30);
    eprintln!(
        "oracle metrics: max_abs={max_abs:.6} rmse={rmse:.6} relative_l2={relative_l2:.6} cosine={cosine:.8}"
    );
    assert!(
        max_abs <= max_abs_limit,
        "max_abs {max_abs} > {max_abs_limit}"
    );
    assert!(
        relative_l2 <= relative_l2_limit,
        "relative_l2 {relative_l2} > {relative_l2_limit}"
    );
    assert!(cosine >= cosine_min, "cosine {cosine} < {cosine_min}");

    let score = |id: &str| {
        let index = cases
            .iter()
            .position(|case| case["id"].as_str() == Some(id))
            .unwrap();
        actual_scores[index]
    };
    assert!(
        score("python-sort") > score("python-sort-wrong"),
        "correct Python answer must outrank the in-place sort"
    );
    assert!(
        score("capital-fact") > score("capital-wrong"),
        "correct capital answer must outrank the wrong city"
    );

    for prompt in [
        cases[0]["prompt"].as_str().unwrap(),
        cases[2]["prompt"].as_str().unwrap(),
    ] {
        let indices: Vec<usize> = cases
            .iter()
            .enumerate()
            .filter(|(_, case)| case["prompt"].as_str() == Some(prompt))
            .map(|(index, _)| index)
            .collect();
        let responses: Vec<String> = indices
            .iter()
            .map(|&index| cases[index]["response"].as_str().unwrap().to_string())
            .collect();
        let batched = model.score_responses(prompt, &responses, None).unwrap();
        assert_eq!(batched.len(), indices.len());
        for (batch_index, case_index) in indices.into_iter().enumerate() {
            let difference = (batched[batch_index] - actual_scores[case_index]).abs();
            assert!(
                difference <= 1e-4,
                "session reset changed response {case_index}: batched={} individual={} diff={difference}",
                batched[batch_index],
                actual_scores[case_index]
            );
        }
    }
}

#[test]
fn shared_qwen35_classifier_wrapper_matches_reward_path() {
    if std::env::var_os("RMI_KREFLUX_REWARD_SHARED_CLASSIFIER").is_none() {
        eprintln!(
            "skipping: set RMI_KREFLUX_REWARD_SHARED_CLASSIFIER=1 to exercise the shared classifier wrapper"
        );
        return;
    }
    let Some(gguf_path) = env_path("RMI_KREFLUX_REWARD_GGUF") else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_GGUF to enable the shared classifier check");
        return;
    };
    let Some(oracle_path) = env_path("RMI_KREFLUX_REWARD_ORACLE") else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_ORACLE to enable the shared classifier check");
        return;
    };
    let oracle: Value =
        serde_json::from_slice(&std::fs::read(&oracle_path).expect("read oracle")).unwrap();
    let case = &oracle["cases"][0];
    let prompt = case["prompt"].as_str().unwrap();
    let response = case["response"].as_str().unwrap();
    let token_ids: Vec<u32> = case["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u32)
        .collect();

    let source: Arc<dyn TensorSource> = Arc::new(GGUFLoader::from_file(gguf_path).unwrap());
    let pool = Arc::new(ComputePool::new(4));
    let mut reward = Qwen35RewardModel::from_source(source.as_ref(), pool, 64).unwrap();
    let reward_score = reward.score_response(prompt, response, None).unwrap();
    let (shared_logits, _) =
        run_classify_qwen35_with_batch(source.as_ref(), &token_ids, 4, KvFormat::F32, 4096, 64)
            .unwrap();
    assert_eq!(shared_logits.len(), 1);
    let difference = (shared_logits[0] - reward_score).abs();
    eprintln!(
        "shared classifier={:+.9} reward={reward_score:+.9} diff={difference:.6}",
        shared_logits[0]
    );
    assert!(
        difference <= 1e-4,
        "shared classifier diverged from reward path: shared={} reward={} diff={difference}",
        shared_logits[0],
        reward_score
    );
}
