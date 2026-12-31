//! Wan's UMT5-XXL prompt encoder. Padding enters the DiT as zero embeddings.
use super::{dit::project, trace};
use crate::compute::{linear::LinearExecutor, ComputePolicy, UsedBackend};
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::models::diffusion::{
    dreamx::text::{TextBlock, TextDimensions},
    fastframes_l::clean_wan_prompt,
};
use crate::ops::nn::{load_float_values, rms_norm_rows, Linear};
use std::sync::Arc;
use tokenizers::{Tokenizer, TruncationParams};

const WIDTH: usize = 4096;
const CONTEXT: usize = 512;
const VOCAB: usize = 256384;
const LAYERS: usize = 24;

pub(super) fn tokenizer(json: &str) -> Result<Tokenizer, String> {
    let mut tokenizer = Tokenizer::from_bytes(json).map_err(|error| error.to_string())?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: CONTEXT,
            ..Default::default()
        }))
        .map_err(|error| error.to_string())?;
    if tokenizer.get_vocab_size(true) != 256300 {
        return Err("Wan umT5 tokenizer vocabulary mismatch".into());
    }
    Ok(tokenizer)
}

fn tokens(tokenizer: &Tokenizer, prompt: &str) -> Result<Vec<u32>, String> {
    let encoded = tokenizer
        .encode(clean_wan_prompt(prompt), true)
        .map_err(|e| e.to_string())?;
    let ids = encoded.get_ids();
    if ids.last() != Some(&1) || ids.len() > CONTEXT || ids.iter().any(|&id| id as usize >= VOCAB) {
        return Err("invalid Wan umT5 token IDs".into());
    }
    Ok(ids.to_vec())
}

pub(super) fn encode(
    source: &dyn TensorSource,
    tokenizer: &Tokenizer,
    prompts: [&str; 2],
    policy: ComputePolicy,
    pool: &Arc<ComputePool>,
) -> Result<[Vec<f32>; 2], String> {
    let embedding = Linear::from_source(source, "text.token_embedding.weight", None, WIDTH, VOCAB)?;
    let mut hidden = [Vec::new(), Vec::new()];
    for ((hidden, prompt), branch) in hidden.iter_mut().zip(prompts).zip(["positive", "negative"]) {
        let ids = tokens(tokenizer, prompt)?;
        #[cfg(feature = "parity-trace")]
        {
            let name = format!("wan21.token_ids.{branch}");
            if crate::parity_trace::enabled(&name) {
                crate::parity_trace::token_ids(&name, &ids).map_err(|e| e.to_string())?;
            }
        }
        let _ = branch;
        hidden.resize(ids.len() * WIDTH, 0.0);
        for (id, row) in ids.into_iter().zip(hidden.chunks_exact_mut(WIDTH)) {
            embedding.embedding_lookup(id, row)?;
        }
    }
    drop(embedding);
    policy.trace(
        "wan_text_relative_bias_attention",
        UsedBackend::Cpu,
        hidden.iter().map(|h| h.len() / WIDTH).sum(),
    );
    // A block-local executor bounds GPU residency and CPU temporary storage.
    // Both prompts share the executor and the same mapped block weights.
    let rows = hidden
        .iter()
        .map(|row| row.len() / WIDTH)
        .max()
        .unwrap()
        .min(128);
    for layer in 0..LAYERS {
        let block = TextBlock::load(source, "text", layer, TextDimensions::RELEASED)?;
        let mut executor = LinearExecutor::new(
            policy,
            block
                .projections()
                .into_iter()
                .map(Linear::weight_only_binding)
                .collect(),
            rows,
            Arc::clone(pool),
        )
        .map_err(|error| error.to_string())?;
        for hidden in &mut hidden {
            let tokens = hidden.len() / WIDTH;
            block.forward_with(
                hidden,
                tokens,
                TextDimensions::RELEASED,
                |linear, values| {
                    let mut output = [Vec::new()];
                    project(&mut executor, [linear], values, &mut output)?;
                    // The vector is moved out, not cloned: the projection
                    // filled it and nobody else looks at it.
                    let [output] = output;
                    Ok(output)
                },
            )?;
        }
    }
    let norm = load_float_values(source, "text.norm.weight", &[WIDTH as u64])?;
    for (hidden, branch) in hidden.iter_mut().zip(["positive", "negative"]) {
        *hidden = rms_norm_rows(hidden, hidden.len() / WIDTH, &norm, 1e-6)?;
        hidden.resize(CONTEXT * WIDTH, 0.0);
        trace(&format!("text.{branch}"), &[CONTEXT, WIDTH], hidden)?;
    }
    Ok(hidden)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "set WAN21_TOKENIZER to the pinned official tokenizer.json"]
    fn pinned_umt5_ids_match_official_special_tokens_unicode_and_truncation() {
        #[derive(serde::Deserialize)]
        struct Case {
            prompt: String,
            ids: Vec<u32>,
        }
        let json = std::fs::read_to_string(std::env::var("WAN21_TOKENIZER").unwrap()).unwrap();
        let tokenizer = tokenizer(&json).unwrap();
        let cases: Vec<Case> = serde_json::from_str(include_str!("fixtures/tokens.json")).unwrap();
        for case in cases {
            assert_eq!(
                tokens(&tokenizer, &case.prompt).unwrap(),
                case.ids,
                "{:?}",
                case.prompt
            );
        }
        let mut expected = vec![289; 511];
        expected.push(1);
        assert_eq!(
            tokens(&tokenizer, &format!("{}never seen", "a ".repeat(800))).unwrap(),
            expected
        );
    }
}
