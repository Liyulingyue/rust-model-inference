//! The dots.scribe-mini CLI: speaker-attributed transcription.

use std::sync::Arc;
use std::time::Instant;

use crate::app::cli::resolve_thread_count;
use crate::app::open_or_exit;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::format::ggufrs::ComponentRole;
use crate::models::dots_scribe::runtime::{ScribeOptions, ScribeRuntime};
use crate::models::qwen3::Qwen3Model;

/// Is this GGUF a dots.scribe-mini checkpoint?
///
/// The marker is the converter's own metadata key: the 0.6B member of the
/// family shares the `qwen3vl` architecture and the `qwen3a` projector, so
/// the shapes alone cannot tell the two apart.
pub fn is_dots_scribe(source: &dyn TensorSource) -> bool {
    source
        .metadata("dots_scribe.protocol")
        .and_then(|value| value.to_string_val())
        .is_some_and(|value| value == "tm2s")
}

pub fn run_dots_scribe_cli(
    options: &crate::app::cli::CliOptions,
    prefill_batch_size: usize,
) -> Result<(), String> {
    let started = Instant::now();
    let llm_source: Arc<dyn TensorSource> =
        Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        llm_source.metadata(key).cloned()
    })?);
    let available = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        options.threads,
        available,
    )));
    let decoder = Arc::new(Qwen3Model::from_source(llm_source, tokenizer, pool)?);
    let audio_source: Arc<dyn TensorSource> = match options.mmproj.as_deref() {
        Some(path) => Arc::from(open_or_exit(path, ComponentRole::Mmproj)),
        None => crate::models::qwen3::asr::model::open_bundled_audio_source(&options.model)?
            .ok_or("dots.scribe needs --mmproj (the audio tower's GGUF)")?,
    };
    let runtime = ScribeRuntime::new(decoder, audio_source, prefill_batch_size)?;
    let audio = options
        .audio
        .as_ref()
        .ok_or("dots.scribe requires --audio")?;
    let wav = std::fs::read(audio)
        .map_err(|error| format!("Failed to read {}: {error}", audio.display()))?;
    let transcript = runtime.transcribe_wav(
        &wav,
        &ScribeOptions {
            max_new_tokens: options
                .max_tokens
                .unwrap_or(crate::models::dots_scribe::runtime::DEFAULT_MAX_NEW_TOKENS),
            text_guard: !options.no_text_guard,
            json_grammar: !options.no_json_grammar,
        },
    )?;
    eprintln!(
        "dots.scribe: {} segments, {} speakers, strict_json={} in {:.3}s",
        transcript.segments.len(),
        transcript.speaker_count,
        transcript.strict_json_ok,
        started.elapsed().as_secs_f64(),
    );
    println!("{}", transcript.to_json());
    Ok(())
}
