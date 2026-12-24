//! CLI entry for Cohere Transcribe 2.

use crate::app::cli::CliOptions;
use crate::app::open_or_exit;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::format::ggufrs::ComponentRole;
use crate::models::cohere_asr_v2::{Model, TranscribeOptions};
use crate::ops::audio::frontend::decode_pcm16_wav;
use std::sync::Arc;
use std::time::Instant;

pub(crate) fn validate_cli_flags(options: &CliOptions) -> Result<(), String> {
    let unsupported = if options.out.is_some() {
        Some("--out (the transcript is written to stdout)")
    } else if options.output.is_some() {
        Some("--output")
    } else if options.vad.is_some() || options.vad_maxseg != 0 {
        Some("--vad/--vad-maxseg")
    } else if options.chunk_seconds.is_some() {
        Some("--chunk")
    } else if options.kv_format_explicit {
        Some("--kv-cache")
    } else if options.max_context.is_some() {
        Some("--max-context")
    } else if options.prefill_batch_size.is_some() {
        Some("--prefill-batch-size")
    } else if options.seed.is_some() {
        Some("--seed (greedy decoding)")
    } else if options.top_k.is_some() || options.top_p.is_some() {
        Some("--top-k/--top-p")
    } else if options.repetition_penalty.is_some() {
        Some("--repetition-penalty")
    } else if options.thinking.unwrap_or(false) {
        Some("--thinking")
    } else if options.jinja
        || options.chat_template.is_some()
        || options.chat_template_file.is_some()
    {
        Some("--jinja/--chat-template")
    } else {
        None
    };
    if let Some(flag) = unsupported {
        return Err(format!("Cohere Transcribe 2 does not support {flag}"));
    }
    Ok(())
}

pub(super) fn run_cohere_asr_cli(options: &CliOptions) -> Result<(), String> {
    validate_cli_flags(options)?;
    if options.mmproj.is_some() {
        return Err(
            "Cohere Transcribe 2 carries its audio frontend and encoder in --model; omit --mmproj"
                .into(),
        );
    }
    if options
        .prompt
        .as_deref()
        .is_some_and(|prompt| !prompt.trim().is_empty())
    {
        return Err(
            "Cohere Transcribe 2 does not accept --prompt; use --language and --transcript-mode"
                .into(),
        );
    }
    if options
        .temperature
        .is_some_and(|temperature| temperature != 0.0)
    {
        return Err("Cohere Transcribe 2 requires greedy decoding; --temp must be 0".into());
    }
    let request_options = TranscribeOptions {
        language: options.language.clone(),
        transcript_mode: options
            .transcript_mode
            .clone()
            .unwrap_or_else(|| "verbatim".into()),
        max_tokens: options.max_tokens,
        timestamps: options.srt,
    };
    crate::models::cohere_asr_v2::validate_transcribe_options(&request_options)?;
    let path = options
        .audio
        .as_ref()
        .ok_or("Cohere Transcribe 2 requires --audio")?;
    let wav = std::fs::read(path)
        .map_err(|error| format!("Failed to read {}: {error}", path.display()))?;
    let samples =
        decode_pcm16_wav(&wav).map_err(|error| format!("Cohere ASR v2 WAV: {error:?}"))?;
    let compute = options
        .compute_policy()
        .resolve_for_one_shot(crate::models::cohere_asr_v2::ARCH);
    let _scope = compute.enter_legacy_scope();
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let pool = Arc::new(ComputePool::new(crate::app::resolve_thread_count(
        options.threads,
        available,
    )));
    let started = Instant::now();
    let model = Model::from_source(source, pool, compute)?;
    let loaded = started.elapsed();
    let result = model.transcribe(&samples, &request_options)?;
    let total = started.elapsed();
    eprintln!(
        "Cohere ASR v2 {compute:?}: {} chunk(s), {} prompt tokens, {} output tokens, load={:.3}s, transcribe={:.3}s",
        result.chunks.len(),
        result.chunks.len() * result.prompt_ids.len(),
        result.token_ids.len(),
        loaded.as_secs_f64(),
        (total - loaded).as_secs_f64(),
    );
    if options.srt {
        if let Some(error) = &result.alignment_error {
            eprintln!("Cohere ASR v2 word timestamps: {error}");
        }
        for (index, word) in result.words.iter().enumerate() {
            println!("{}", srt_entry(index + 1, word));
        }
    } else {
        println!("{}", result.text);
    }
    Ok(())
}

/// One SRT entry of a word, with its times in milliseconds.
fn srt_entry(index: usize, word: &crate::models::cohere_asr_v2::WordTiming) -> String {
    fn timestamp(milliseconds: i64) -> String {
        let seconds = milliseconds / 1000;
        format!(
            "{:02}:{:02}:{:02},{:03}",
            seconds / 3600,
            (seconds % 3600) / 60,
            seconds % 60,
            milliseconds % 1000
        )
    }
    let start = (word.start * 1000.0).round() as i64;
    let end = (word.end * 1000.0).round() as i64;
    format!(
        "{index}\n{} --> {}\n{}\n",
        timestamp(start),
        timestamp(end),
        word.text
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_output_and_sampling_flags_before_loading() {
        let mut options = CliOptions::default();
        options.srt = true;
        assert!(validate_cli_flags(&options).is_ok());
        options.srt = false;
        options.out = Some("transcript.txt".into());
        assert!(validate_cli_flags(&options).unwrap_err().contains("--out"));
        options.out = None;
        options.kv_format_explicit = true;
        assert!(validate_cli_flags(&options)
            .unwrap_err()
            .contains("--kv-cache"));
        options.kv_format_explicit = false;
        assert!(validate_cli_flags(&options).is_ok());
    }
}
