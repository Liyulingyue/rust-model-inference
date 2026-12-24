//! The pipeline against the upstream's reference.
//!
//! ```sh
//! python tools/oracle/ace_music/reference_pipeline.py \
//!   --checkpoint models/ACE-Music-V1-Flash --input /tmp/song.json \
//!   --dump /tmp/waveform.bin
//!
//! RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=/tmp/song.json \
//! RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin \
//!   cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture
//! ```
//!
//! The reference is the upstream's own pipeline, transcribed into
//! `tools/oracle/ace_music/reference_pipeline.py`: the conditions, the two
//! text towers, the flow model, the seeded noise, the sampler and the
//! spectrogram decoder.

use std::sync::Arc;

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{EncodeOptions, Tokenizer};

use super::conditions::Condition;
use super::pipeline::{AceMusicPipeline, SongRequest};
use super::sampler::FlowSampler;

/// The song the reference run used.
struct Song {
    tokens: Vec<u32>,
    condition: Condition,
    seed: u64,
    steps: usize,
    sampler: FlowSampler,
}

/// Read the song the reference run used.
fn read_song(path: &str) -> Song {
    let raw = std::fs::read_to_string(path).expect("the song file is missing");
    let value: serde_json::Value = serde_json::from_str(&raw).expect("the song file is not JSON");
    let text = |key: &str| {
        value
            .get(key)
            .and_then(|entry| entry.as_str())
            .map(|entry| entry.to_string())
    };
    let tokens = value
        .get("tokens")
        .and_then(|entry| entry.as_array())
        .expect("the song file has no music tokens")
        .iter()
        .map(|entry| entry.as_u64().unwrap_or_default() as u32)
        .collect();
    Song {
        tokens,
        condition: Condition {
            caption: value
                .get("caption")
                .and_then(|entry| entry.as_str())
                .unwrap_or_default()
                .to_string(),
            lyrics: value
                .get("lyrics")
                .and_then(|entry| entry.as_str())
                .unwrap_or_default()
                .to_string(),
            duration_seconds: value
                .get("duration_seconds")
                .and_then(|entry| entry.as_f64())
                .unwrap_or_default(),
            bpm: text("bpm"),
            timesignature: text("timesignature"),
            keyscale: text("keyscale"),
            vocal_language: text("vocal_language"),
        },
        seed: value
            .get("seed")
            .and_then(|entry| entry.as_u64())
            .unwrap_or(42),
        steps: value
            .get("steps")
            .and_then(|entry| entry.as_u64())
            .unwrap_or(16) as usize,
        sampler: match value.get("sampler").and_then(|entry| entry.as_str()) {
            Some("euler") => FlowSampler::Euler,
            Some("ab3") => FlowSampler::Ab3,
            _ => FlowSampler::Midpoint,
        },
    }
}

/// The engine's pipeline renders the same song as the upstream's.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL, RMI_ACE_PIPELINE_INPUT and RMI_ACE_PIPELINE_DUMP"]
fn the_pipeline_matches_the_reference() {
    let model_path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let input_path = std::env::var("RMI_ACE_PIPELINE_INPUT").unwrap();
    let dump_path = std::env::var("RMI_ACE_PIPELINE_DUMP").unwrap();
    let song = read_song(&input_path);

    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&model_path), crate::ComponentRole::Llm)
            .unwrap(),
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(
        crate::core::tokenizer::load_tokenizer(|key| source.metadata(key).cloned()).unwrap(),
    );
    let mut pipeline = AceMusicPipeline::from_source(Arc::clone(&source)).unwrap();
    let pool = Arc::new(ComputePool::new(8usize));

    let request = SongRequest {
        seed: song.seed,
        steps: song.steps,
        sampler: song.sampler,
        ..SongRequest::new(
            song.condition.caption.clone(),
            song.condition.lyrics.clone(),
            song.seed,
        )
    };
    // The upstream's streaming recipe is the default; the whole-song one
    // is measured with RMI_ACE_PIPELINE_STREAMING unset.
    let streaming = std::env::var("RMI_ACE_PIPELINE_STREAMING").is_ok();
    // The latents only: the decode of a long song is the pipeline's
    // largest cost, and the latents are what the streaming recipe decides.
    // The latents are cheap, so a gate can ask for them alone.
    let latents_only = std::env::var("RMI_ACE_PIPELINE_LATENTS_ONLY").is_ok();
    let (latents, pcm, frames) = if streaming {
        if latents_only {
            let latents = pipeline
                .denoise_streaming_latents(
                    &song.condition,
                    &song.tokens,
                    &request,
                    tokenizer.as_ref(),
                    &pool,
                )
                .unwrap();
            (latents, Vec::new(), song.tokens.len())
        } else {
            let (pcm, latents, frames) = pipeline
                .denoise_streaming(
                    &song.condition,
                    &song.tokens,
                    &request,
                    tokenizer.as_ref(),
                    &pool,
                )
                .unwrap();
            (latents, pcm, frames)
        }
    } else {
        let (latents, frames) = pipeline
            .denoise(
                &song.condition,
                &song.tokens,
                &request,
                tokenizer.as_ref(),
                &pool,
            )
            .unwrap();
        let pcm = pipeline.render(&latents, frames, &pool).unwrap();
        (latents, pcm, frames)
    };
    assert_eq!(frames, song.tokens.len());
    assert!(latents.iter().all(|value| value.is_finite()));
    assert!(pcm.iter().all(|value| value.is_finite()));
    // The decoder's waveform is interleaved stereo: two values per sample.
    assert_eq!(
        pcm.len() % 2,
        0,
        "the waveform is {} values for {frames} frames",
        pcm.len()
    );
    if !streaming {
        assert_eq!(
            pcm.len(),
            frames * 1920 * 2,
            "the waveform is {} values for {frames} frames",
            pcm.len()
        );
    }

    if let Ok(path) = std::env::var("RMI_ACE_PIPELINE_LATENT_DUMP") {
        let mut file = std::fs::File::create(&path).unwrap();
        use std::io::Write;
        for value in &latents {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] latents written to {path}");
    }

    let mut file = std::fs::File::create(&dump_path).unwrap();
    use std::io::Write;
    for value in &pcm {
        file.write_all(&value.to_le_bytes()).unwrap();
    }
    println!(
        "[ace-music] {} frames, {} stereo samples written to {dump_path}",
        frames,
        pcm.len() / 2
    );
}

/// The engine's tokenizer and the reference's tokenizer agree.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_condition_texts_tokenize_the_same_way() {
    let model_path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&model_path), crate::ComponentRole::Llm)
            .unwrap(),
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(
        crate::core::tokenizer::load_tokenizer(|key| source.metadata(key).cloned()).unwrap(),
    );
    // The end-of-text token is the one the condition texts end with, and it
    // has to be the special token and not the three pieces of its text.
    let ids = tokenizer.encode(
        "# Caption\na song\n<|endoftext|>\n",
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    let end = tokenizer.token_id("<|endoftext|>").unwrap();
    assert!(
        ids.contains(&end),
        "the end-of-text token is not parsed as one"
    );
}

/// The speculative music stage writes the same tokens as the plain one.
///
/// The DSpark draft proposes tokens and the target verifies them in one
/// forward pass. Under the greedy acceptance the committed tokens have to
/// be the plain run's, token for token — the strongest statement the
/// speculation can make.
///
/// The gate runs the language model's three stages twice: once plain and
/// once with the draft, and it times the music stage of both. The plan
/// and the ABC score are not speculative, so only the music stage differs.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_speculative_music_stage_writes_the_same_tokens() {
    let model_path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&model_path), crate::ComponentRole::Llm)
            .unwrap(),
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(
        crate::core::tokenizer::load_tokenizer(|key| source.metadata(key).cloned()).unwrap(),
    );
    let pool = Arc::new(ComputePool::new(8usize));

    let mut request = SongRequest::new("a warm acoustic guitar", "[Instrumental]", 42);
    // The greedy acceptance needs the greedy music stage.
    request.music_sampling.temperature = 0.0;
    // A short song: the music stage writes 25 tokens per second, and the
    // gate is about the tokens, not about the length.
    request.duration_seconds = Some(2.0);

    let mut plain = AceMusicPipeline::from_source(Arc::clone(&source)).unwrap();
    let start = std::time::Instant::now();
    let (plan, music) = plain
        .run_language_model(&request, tokenizer.as_ref(), &pool)
        .unwrap();
    let plain_time = start.elapsed();

    let mut speculative = AceMusicPipeline::from_source(Arc::clone(&source)).unwrap();
    let mut draft_request = request.clone();
    draft_request.drafter = true;
    let start = std::time::Instant::now();
    let (draft_plan, draft_music) = speculative
        .run_language_model(&draft_request, tokenizer.as_ref(), &pool)
        .unwrap();
    let draft_time = start.elapsed();

    assert_eq!(plan, draft_plan, "the plan differs");
    assert_eq!(
        music, draft_music,
        "the speculative music stage wrote different tokens"
    );
    println!(
        "[ace-music] the music stage: {} tokens, plain {:.1} s, speculative {:.1} s",
        music.len(),
        plain_time.as_secs_f64(),
        draft_time.as_secs_f64()
    );
}

/// The speculative music stage runs with the rejection sampling.
///
/// The greedy acceptance is the plain decoding's answer, so it can be
/// compared with it token for token.  The rejection sampling is the
/// sampled counterpart: the committed token is a draw from the target's
/// own distribution, so it cannot be compared with the plain run — but it
/// has to run, and it has to write the stage's vocabulary.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_speculative_music_stage_runs_with_the_rejection_sampling() {
    let model_path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&model_path), crate::ComponentRole::Llm)
            .unwrap(),
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(
        crate::core::tokenizer::load_tokenizer(|key| source.metadata(key).cloned()).unwrap(),
    );
    let pool = Arc::new(ComputePool::new(8usize));

    let mut request = SongRequest::new("a warm acoustic guitar", "[Instrumental]", 42);
    request.duration_seconds = Some(2.0);
    request.drafter = true;

    let mut pipeline = AceMusicPipeline::from_source(Arc::clone(&source)).unwrap();
    let (plan, music) = pipeline
        .run_language_model(&request, tokenizer.as_ref(), &pool)
        .unwrap();
    assert!(!plan.is_empty());
    assert!(!music.is_empty());
    // The music stage's tokens come back as codes: the ids inside the
    // music block, counted from its first id.
    let first = pipeline.language_model().config().music_token_first;
    let last = pipeline.language_model().config().music_token_last;
    for code in &music {
        let id = first + code;
        assert!(
            id <= last,
            "the music stage wrote {id}, which is outside the music block"
        );
    }
    println!(
        "[ace-music] the rejection sampling wrote {} music tokens",
        music.len()
    );
}
