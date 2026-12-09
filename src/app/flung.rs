//! CLI entry for the FLUNG-8B flow language model.
//!
//! The model can be read either from the official safetensors directory
//! (`config.json`, `model.safetensors`, `tokenizer.json`) or from a FLUNG
//! GGUF that embeds the config and tokenizer. `main` dispatches here before
//! the generic GGUF loader when [`crate::models::flung::matches_dir`] or
//! [`crate::models::flung::matches_source`] recognizes the input.

use crate::app::CliOptions;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::format::safetensors::SafetensorSource;
use crate::models::flung::{
    safetensor_files, FlungConfig, FlungModel, SamplingOptions, END_OF_TURN_ID,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

const USER_PREFIX: &str = "<|im_start|>user\n";
const USER_END: &str = "<|im_end|>\n<|im_start|>assistant\n";

pub fn run_cli(options: &CliOptions, threads: usize) -> Result<(), String> {
    validate_options(options)?;
    let _scope = options.compute_policy().configure_cli()?;
    let config = FlungConfig::load(&options.model)?;
    let files = safetensor_files(&options.model)?;
    let source = SafetensorSource::open(&files)?;
    let tokenizer_path = options.model.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|error| format!("Load {}: {error}", tokenizer_path.display()))?;
    run_with_source(options, threads, &source, config, tokenizer, "safetensors")
}

/// Run a FLUNG GGUF that `main` has already opened.
pub fn run_cli_source(
    options: &CliOptions,
    threads: usize,
    source: Box<dyn TensorSource>,
) -> Result<(), String> {
    validate_options(options)?;
    let _scope = options.compute_policy().configure_cli()?;
    let config = FlungConfig::from_source(source.as_ref())?;
    let tokenizer = tokenizer_from_source(source.as_ref())?;
    run_with_source(options, threads, source.as_ref(), config, tokenizer, "GGUF")
}

fn validate_options(options: &CliOptions) -> Result<(), String> {
    if options.mmproj.is_some()
        || options.audio_mmproj.is_some()
        || options.image.is_some()
        || options.audio.is_some()
        || options.vae.is_some()
        || options.text_encoder.is_some()
    {
        return Err("FLUNG-8B is text-only and does not take media or projector components".into());
    }
    if options.jev || options.rerank || options.embedding {
        return Err("FLUNG-8B does not implement JEV, rerank or embedding modes".into());
    }
    if let Some(flag) = &options.invalid_budget_flag {
        return Err(format!("{flag} requires a positive integer value"));
    }
    let prompt = options
        .prompt
        .as_deref()
        .ok_or("FLUNG-8B requires --prompt")?;
    if prompt.is_empty() {
        return Err("FLUNG-8B --prompt must not be empty".into());
    }
    Ok(())
}

pub(crate) fn tokenizer_from_source(source: &dyn TensorSource) -> Result<Tokenizer, String> {
    let raw = source
        .metadata("flung.tokenizer.json")
        .and_then(crate::core::tensor::MetaValue::to_string_val)
        .ok_or("FLUNG GGUF is missing the embedded tokenizer.json")?;
    let tokenizer = Tokenizer::from_bytes(raw.as_bytes())
        .map_err(|error| format!("Load embedded FLUNG tokenizer: {error}"))?;
    if tokenizer.token_to_id("<|im_end|>") != Some(END_OF_TURN_ID) {
        return Err(format!(
            "FLUNG tokenizer does not map <|im_end|> to {END_OF_TURN_ID}"
        ));
    }
    Ok(tokenizer)
}

pub(crate) fn load_config_and_tokenizer(
    source: &dyn TensorSource,
    model_path: &std::path::Path,
) -> Result<(FlungConfig, Tokenizer), String> {
    if source.metadata("flung.config.json").is_some() {
        return Ok((
            FlungConfig::from_source(source)?,
            tokenizer_from_source(source)?,
        ));
    }
    let config = FlungConfig::load(model_path)?;
    let path = model_path.join("tokenizer.json");
    let tokenizer =
        Tokenizer::from_file(&path).map_err(|error| format!("Load {}: {error}", path.display()))?;
    Ok((config, tokenizer))
}

fn run_with_source(
    options: &CliOptions,
    threads: usize,
    source: &dyn TensorSource,
    config: FlungConfig,
    tokenizer: Tokenizer,
    source_kind: &str,
) -> Result<(), String> {
    if tokenizer.token_to_id("<|im_end|>") != Some(END_OF_TURN_ID) {
        return Err(format!(
            "FLUNG tokenizer does not map <|im_end|> to {END_OF_TURN_ID}"
        ));
    }
    let defaults = config.generation_defaults.clone();
    let prompt = options
        .prompt
        .as_deref()
        .ok_or("FLUNG-8B requires --prompt")?;
    let pool = Arc::new(ComputePool::new(threads.max(1)));
    let model = FlungModel::load(source, config, pool, options.compute_policy())?;

    let rendered = format!("{USER_PREFIX}{prompt}{USER_END}");
    let encoding = tokenizer
        .encode(rendered.as_str(), false)
        .map_err(|error| format!("Tokenize FLUNG prompt: {error}"))?;
    let prompt_ids = encoding.get_ids().to_vec();
    if prompt_ids.is_empty() {
        return Err("FLUNG prompt tokenized to an empty sequence".into());
    }

    let steps = options.steps.unwrap_or(defaults.steps);
    if steps < 2 {
        return Err("FLUNG needs --steps >= 2".into());
    }
    let stable_stop = options
        .stable_stop
        .unwrap_or(defaults.stable_stop)
        .min(steps);
    if stable_stop != options.stable_stop.unwrap_or(defaults.stable_stop) {
        eprintln!(
            "[flung] stable_stop clamped from {} to steps={steps}",
            options.stable_stop.unwrap_or(defaults.stable_stop)
        );
    }
    let sampling = SamplingOptions {
        steps,
        stable_stop,
        temperature: options.temperature.unwrap_or(defaults.temperature),
        top_p: options.top_p.unwrap_or(defaults.top_p),
        max_new_tokens: options.max_tokens.unwrap_or(defaults.max_new_tokens),
        seed: options.seed.or(defaults.seed),
    };
    sampling.validate()?;
    eprintln!(
        "[flung] source={source_kind} prompt_tokens={} steps={} stable_stop={} max_new_tokens={} threads={}",
        prompt_ids.len(),
        sampling.steps,
        sampling.stable_stop,
        sampling.max_new_tokens,
        threads
    );
    let started = Instant::now();
    let result = model.generate(&prompt_ids, sampling)?;
    let text = tokenizer
        .decode(&result.reply_ids, true)
        .map_err(|error| format!("Decode FLUNG reply: {error}"))?;
    println!("{}", text.trim());
    let preview: Vec<u32> = result.reply_ids.iter().copied().take(32).collect();
    eprintln!(
        "[flung] reply_tokens={} reply_ids={preview:?}{} blocks={} forwards={} seed={} elapsed={:.2}s",
        result.reply_ids.len(),
        if result.reply_ids.len() > preview.len() {
            " ..."
        } else {
            ""
        },
        result.blocks,
        result.forwards,
        result.seed,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_the_qwen3_assistant_prompt() {
        let rendered = format!("{USER_PREFIX}hello{USER_END}");
        assert_eq!(
            rendered,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
