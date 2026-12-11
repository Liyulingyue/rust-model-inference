//! VibeVoice ASR model assembly and the streaming transcription loop.
//!
//! Protocol (mirrors `VibeVoiceASRForConditionalGeneration.streaming_generate`
//! with `encode_mode="split_then_encode"`): the system prompt is prefilled
//! once; every audio window of `chunk + lookahead` latent frames is encoded
//! independently (last window zero-padded), projected as
//! `acoustic_connector(noisy_acoustic) + semantic_connector(semantic)`, fed to
//! the decoder as `[speech_start, features…, speech_end]`, and greedily
//! decoded until `<|text_chunk_end|>` (or EOS), after which the chunk-end
//! token is appended to the cache and the next window begins.

use std::sync::Arc;

use rand::{Rng, SeedableRng};

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::vibevoice_asr::config::VibeVoiceAsrConfig;
use crate::models::vibevoice_asr::encoder::{SpeechConnector, TokenizerEncoder};
use crate::models::vibevoice_asr::llm::{AsrInputRow, AsrLlmSession, VibeVoiceAsrLlm};

pub const DEFAULT_MAX_NEW_TOKENS_PER_CHUNK: usize = 256;
/// The official offline checkpoint's generation cap (`max_new_tokens` in the
/// upstream `demo/vibevoice_asr_inference_from_file.py`).
pub const DEFAULT_MAX_NEW_TOKENS_OFFLINE: usize = 512;

/// The upstream `AudioNormalizer` target level (-25 dBFS) and its epsilon.
const NORMALIZE_TARGET_DB_FS: f64 = -25.0;
const NORMALIZE_EPS: f64 = 1e-6;

/// The offline (non-streaming) checkpoint's system prompt, verbatim from the
/// upstream `VibeVoiceASRProcessor.SYSTEM_PROMPT`.
const OFFLINE_SYSTEM_PROMPT: &str =
    "You are a helpful assistant that transcribes audio input into text output in JSON format.";

/// The keys the offline checkpoint is asked to fill in, in the upstream order.
const OFFLINE_KEYS: [&str; 4] = ["Start time", "End time", "Speaker ID", "Content"];

#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Greedy decode cap per chunk (official demo default: 256).
    pub max_new_tokens_per_chunk: usize,
    /// Optional hotwords line appended to the prompt.
    pub context_info: Option<String>,
    /// Feed acoustic means without the gaussian latent noise (deterministic).
    pub deterministic_latents: bool,
    /// Seed for the latent-noise RNG (None = entropy).
    pub seed: Option<u64>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens_per_chunk: DEFAULT_MAX_NEW_TOKENS_PER_CHUNK,
            context_info: None,
            deterministic_latents: false,
            seed: None,
        }
    }
}

pub struct VibeVoiceAsrModel {
    pub config: VibeVoiceAsrConfig,
    pub llm: VibeVoiceAsrLlm,
    pub tokenizer: Arc<BPETokenizer>,
    acoustic_encoder: TokenizerEncoder,
    semantic_encoder: TokenizerEncoder,
    acoustic_connector: SpeechConnector,
    semantic_connector: SpeechConnector,
}

impl VibeVoiceAsrModel {
    pub fn from_sources(
        llm_source: Arc<dyn TensorSource>,
        mmproj_source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
        tokenizer: Arc<BPETokenizer>,
    ) -> Result<Self, String> {
        let config = VibeVoiceAsrConfig::from_source(mmproj_source.as_ref())?;
        let llm = VibeVoiceAsrLlm::from_source(llm_source, Arc::clone(&pool))?;
        if llm.config.n_embd != config.llm_hidden_size {
            return Err(format!(
                "mmproj llm_hidden_size {} does not match LLM embedding width {}",
                config.llm_hidden_size, llm.config.n_embd
            ));
        }
        let acoustic_encoder =
            TokenizerEncoder::from_source(mmproj_source.as_ref(), "acoustic", &config)?;
        let semantic_encoder =
            TokenizerEncoder::from_source(mmproj_source.as_ref(), "semantic", &config)?;
        let acoustic_connector = SpeechConnector::from_source(
            mmproj_source.as_ref(),
            "acoustic",
            config.acoustic_vae_dim,
            config.llm_hidden_size,
            config.connector_eps,
        )?;
        let semantic_connector = SpeechConnector::from_source(
            mmproj_source.as_ref(),
            "semantic",
            config.semantic_vae_dim,
            config.llm_hidden_size,
            config.connector_eps,
        )?;
        Ok(Self {
            config,
            llm,
            tokenizer,
            acoustic_encoder,
            semantic_encoder,
            acoustic_connector,
            semantic_connector,
        })
    }

    /// Encode one audio window into token-major LLM feature rows
    /// ([frames][hidden]). `frame_noise` is the per-window gaussian scale
    /// sample; pass `None` for the deterministic mean path.
    fn encode_window<R: Rng + ?Sized>(
        &self,
        audio: &[f32],
        frame_noise: Option<f32>,
        rng: &mut R,
    ) -> Result<Vec<f32>, String> {
        let acoustic_mean = self.acoustic_encoder.forward(audio)?;
        let frames = acoustic_mean.len() / self.config.acoustic_vae_dim;
        if frames == 0 {
            return Err("audio window encoded to zero latent frames".into());
        }
        let acoustic_latents: Vec<f32> = match frame_noise {
            None => acoustic_mean,
            Some(noise_scale) => acoustic_mean
                .iter()
                .map(|&mean| mean + noise_scale * standard_normal(rng))
                .collect(),
        };
        let semantic_mean = self.semantic_encoder.forward(audio)?;

        let mut connector_scratch = Vec::new();
        let mut acoustic_rows = Vec::new();
        self.acoustic_connector.forward(
            &acoustic_latents,
            frames,
            &mut connector_scratch,
            &mut acoustic_rows,
        )?;
        let mut semantic_rows = Vec::new();
        self.semantic_connector.forward(
            &semantic_mean,
            frames,
            &mut connector_scratch,
            &mut semantic_rows,
        )?;
        let combined: Vec<f32> = acoustic_rows
            .iter()
            .zip(semantic_rows.iter())
            .map(|(a, s)| a + s)
            .collect();
        Ok(combined)
    }
}

/// Standard-normal sample via Box–Muller (the latent noise is statistical
/// augmentation, not a security primitive; only its distribution matters).
fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1: f64 = f64::from(rng.gen::<f32>()).max(1e-9);
    let u2: f32 = rng.gen();
    let magnitude = (-2.0 * u1.ln()).sqrt();
    let angle = std::f64::consts::TAU * f64::from(u2);
    (magnitude * angle.sin()) as f32
}

/// One gaussian sample of the acoustic latent noise, as the official
/// `LatentDistribution.sample("gaussian")` draws it: a single scalar for the
/// whole batch, scaled by `fix_std / 0.8`.
fn latent_noise_scale<R: Rng + ?Sized>(scale: f32, rng: &mut R) -> f32 {
    standard_normal(rng) * scale
}

fn resolve_special_token(tokenizer: &BPETokenizer, literal: &str) -> Result<u32, String> {
    tokenizer
        .token_id(literal)
        .ok_or_else(|| format!("tokenizer is missing required token {literal}"))
}

fn build_prompt_text(context_info: Option<&str>) -> String {
    let keys = "speaker, content";
    match context_info
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(info) => format!(
            "You are a helpful assistant that transcribes audio input into text output. \
Please transcribe the following audios streamingly with these keys: {keys} \
and extra info: {info}\n"
        ),
        None => format!(
            "You are a helpful assistant that transcribes audio input into text output. \
Please transcribe the following audios streamingly with these keys: {keys}\n"
        ),
    }
}

/// Resample `samples` to the tokenizer sample rate when needed.
fn resample_to_model_rate(samples: &[f32], input_rate: usize, target_rate: usize) -> Vec<f32> {
    if input_rate == target_rate || samples.is_empty() {
        return samples.to_vec();
    }
    crate::models::dots::speaker::Resampler::new(input_rate as u32, target_rate as u32)
        .resample(samples)
}

pub(crate) fn validate_audio_samples(samples: &[f32]) -> Result<(), String> {
    if samples.is_empty() {
        return Err("audio contains no samples".into());
    }
    if samples.iter().any(|value| !value.is_finite()) {
        return Err("audio contains non-finite samples".into());
    }
    Ok(())
}

/// The upstream `AudioNormalizer`: scale the audio to -25 dBFS, then pull it
/// back below full scale.
///
/// The upstream `VibeVoiceASRProcessor` normalizes the whole utterance
/// before encoding it, and only when the checkpoint asks for it. The
/// streaming checkpoints publish `normalize_audio: false`; the offline one
/// ships no `preprocessor_config.json`, so the processor's default of `true`
/// applies. Mirroring it here keeps our features numerically identical to
/// the official ones.
///
/// The formulas come from
/// `vibevoice/processor/audio_utils.py::AudioNormalizer`:
/// `scalar = 10^(target_dB_FS/20) / (rms + eps)` and, when the peak exceeds
/// full scale, a second division by `peak + eps`.
fn normalize_audio_level(samples: &mut [f32], target_db_fs: f64, eps: f64) {
    if samples.is_empty() {
        return;
    }
    let sum_squares: f64 = samples
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum();
    let rms = (sum_squares / samples.len() as f64).sqrt();
    let scalar = 10f64.powf(target_db_fs / 20.0) / (rms + eps);
    for value in samples.iter_mut() {
        *value = (f64::from(*value) * scalar) as f32;
    }
    let peak = samples
        .iter()
        .fold(0.0f64, |peak, value| peak.max(f64::from(value.abs())));
    if peak > 1.0 {
        let scale = 1.0 / (peak + eps);
        for value in samples.iter_mut() {
            *value = (f64::from(*value) * scale) as f32;
        }
    }
}

/// Normalize the audio when the checkpoint asks for it, and dump the result
/// when `VIBEVOICE_ASR_DUMP_NORMALIZED` names a file.
///
/// The dump is what the parity test compares against the upstream
/// processor's own normalization.
fn normalize_audio_if_requested(config: &VibeVoiceAsrConfig, samples: &mut [f32]) {
    if !config.normalize_audio {
        return;
    }
    normalize_audio_level(samples, NORMALIZE_TARGET_DB_FS, NORMALIZE_EPS);
    if let Some(path) = std::env::var_os("VIBEVOICE_ASR_DUMP_NORMALIZED") {
        let bytes: Vec<u8> = samples
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        if let Err(error) = std::fs::write(path, bytes) {
            eprintln!("[debug] failed to dump the normalized audio: {error}");
        }
    }
}

fn streaming_windows(
    total_samples: usize,
    chunk_samples: usize,
    window_samples: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if total_samples == 0 || chunk_samples == 0 || window_samples < chunk_samples {
        return Err("invalid VibeVoice streaming window dimensions".into());
    }
    let count = total_samples.div_ceil(chunk_samples);
    let mut windows = Vec::new();
    windows
        .try_reserve_exact(count)
        .map_err(|_| "failed to allocate VibeVoice streaming windows".to_string())?;
    for index in 0..count {
        let start = index
            .checked_mul(chunk_samples)
            .ok_or_else(|| "VibeVoice streaming window offset overflow".to_string())?;
        let end = start.saturating_add(window_samples).min(total_samples);
        windows.push((start, end));
    }
    Ok(windows)
}

fn required_session_capacity(
    prompt_tokens: usize,
    windows: usize,
    audio_rows: usize,
    max_new_tokens_per_chunk: usize,
) -> Result<usize, String> {
    let per_window = audio_rows
        .checked_add(max_new_tokens_per_chunk)
        .and_then(|rows| rows.checked_add(3))
        .ok_or_else(|| "VibeVoice ASR session capacity overflow".to_string())?;
    windows
        .checked_mul(per_window)
        .and_then(|rows| prompt_tokens.checked_add(rows))
        .ok_or_else(|| "VibeVoice ASR session capacity overflow".to_string())
}

/// Streaming transcription over 24 kHz mono samples.
///
/// `on_chunk` fires as `(chunk_index, total_chunks, chunk_text)` as soon as a
/// chunk's text is decoded, mirroring the official streaming demo.
pub fn transcribe_streaming(
    model: &VibeVoiceAsrModel,
    samples: &[f32],
    input_sample_rate: usize,
    options: &TranscribeOptions,
    mut on_chunk: impl FnMut(usize, usize, &str),
) -> Result<String, String> {
    let config = &model.config;
    if options.max_new_tokens_per_chunk == 0 {
        return Err("max_new_tokens_per_chunk must be greater than zero".into());
    }
    if input_sample_rate == 0 {
        return Err("input_sample_rate must be greater than zero".into());
    }
    let mut samples = resample_to_model_rate(samples, input_sample_rate, config.sample_rate);
    validate_audio_samples(&samples)?;
    // The upstream processor normalizes the whole utterance before it is
    // chunked, so the level is a property of the utterance and not of the
    // window.
    normalize_audio_if_requested(config, &mut samples);

    let speech_start = resolve_special_token(&model.tokenizer, "<|object_ref_start|>")?;
    let speech_end = resolve_special_token(&model.tokenizer, "<|object_ref_end|>")?;
    let text_chunk_end = resolve_special_token(&model.tokenizer, "<|text_chunk_end|>")?;
    let eos = model
        .tokenizer
        .eos_id()
        .ok_or("tokenizer metadata is missing eos_token_id")?;

    let encode_options = EncodeOptions {
        add_special: false,
        parse_special: true,
    };
    let prompt_ids = model.tokenizer.encode(
        &build_prompt_text(options.context_info.as_deref()),
        encode_options,
    );
    if prompt_ids.is_empty() {
        return Err("prompt tokenized to zero tokens".into());
    }

    let chunk_samples = config.chunk_samples();
    let window_samples = config.window_samples();
    let windows = streaming_windows(samples.len(), chunk_samples, window_samples)?;
    let audio_rows = config.latent_frames(window_samples);
    let session_capacity = required_session_capacity(
        prompt_ids.len(),
        windows.len(),
        audio_rows,
        options.max_new_tokens_per_chunk,
    )?;
    if session_capacity > model.llm.config.n_ctx {
        return Err(format!(
            "VibeVoice ASR requires {session_capacity} context rows, model limit is {}",
            model.llm.config.n_ctx
        ));
    }
    if std::env::var_os("VIBEVOICE_ASR_DEBUG").is_some() {
        eprintln!("[debug] prompt ids: {prompt_ids:?}");
    }
    let mut session = AsrLlmSession::new(&model.llm, session_capacity)?;
    for &token in &prompt_ids {
        session.forward_step(AsrInputRow::Token(token))?;
    }
    session.debug_summary("after prompt prefill");
    if std::env::var_os("VIBEVOICE_ASR_DEBUG").is_some() {
        let logits = session.logits()?;
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
        let top: Vec<String> = order
            .iter()
            .take(5)
            .map(|&i| format!("{}:{:.3}", i, logits[i]))
            .collect();
        eprintln!("[debug] prefill logits top={top:?}");
    }

    let mut rng = match options.seed {
        Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
        None => rand::rngs::StdRng::from_entropy(),
    };
    let noise_scale = if options.deterministic_latents || config.acoustic_std_dist_type == "none" {
        None
    } else {
        Some(config.acoustic_fix_std / 0.8)
    };

    let total_windows = windows.len();
    let mut transcript = String::new();
    for (window_index, (text_start, audio_end)) in windows.into_iter().enumerate() {
        let mut window = samples[text_start..audio_end].to_vec();
        if window.len() < window_samples {
            // the official path zero-pads the final window to full length
            window.resize(window_samples, 0.0);
        }

        let frame_noise = noise_scale.map(|scale| latent_noise_scale(scale, &mut rng));
        let features = model.encode_window(&window, frame_noise, &mut rng)?;
        let frames = features.len() / config.llm_hidden_size;
        if frames != audio_rows || features.len() != frames * config.llm_hidden_size {
            return Err(format!(
                "VibeVoice encoder produced {frames} rows; expected {audio_rows}"
            ));
        }

        session.forward_step(AsrInputRow::Token(speech_start))?;
        for row in features.chunks_exact(config.llm_hidden_size) {
            session.forward_step(AsrInputRow::Embedding(row))?;
        }
        session.forward_step(AsrInputRow::Token(speech_end))?;

        let mut chunk_tokens: Vec<u32> = Vec::new();
        for _ in 0..options.max_new_tokens_per_chunk {
            let next = session.sample_argmax()?;
            if next == text_chunk_end || next == eos {
                break;
            }
            chunk_tokens.push(next);
            session.forward_step(AsrInputRow::Token(next))?;
        }
        // the official loop always feeds the chunk-end embedding afterwards
        session.forward_step(AsrInputRow::Token(text_chunk_end))?;

        let chunk_text = model.tokenizer.decode(&chunk_tokens, false);
        on_chunk(window_index, total_windows, &chunk_text);
        transcript.push_str(&chunk_text);
    }
    Ok(transcript)
}

// --------------------------------------------------------------------------- //
// offline (non-streaming) checkpoint
// --------------------------------------------------------------------------- //

/// The offline checkpoint's prompt, split around the audio placeholder run.
///
/// The upstream `VibeVoiceASRProcessor` renders a chat template with the
/// system prompt, then a user turn whose content is
/// `<|object_ref_start|>` + one `<|box_start|>` per latent frame +
/// `<|object_ref_end|>` + the duration line. The placeholder run is replaced
/// by the projected audio features, so the token ids around it are fixed and
/// only their count depends on the audio.
pub fn build_offline_prompt(
    tokenizer: &BPETokenizer,
    duration_seconds: f64,
    context_info: Option<&str>,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let options = EncodeOptions {
        add_special: false,
        parse_special: true,
    };
    let prefix = format!(
        "<|im_start|>system\n{OFFLINE_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|object_ref_start|>"
    );
    let keys = OFFLINE_KEYS.join(", ");
    let suffix = match context_info
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(info) => format!(
            "<|object_ref_end|>\nThis is a {duration_seconds:.2} seconds audio, with extra info: \
             {info}\n\nPlease transcribe it with these keys: {keys}<|im_end|>\n"
        ),
        None => format!(
            "<|object_ref_end|>\nThis is a {duration_seconds:.2} seconds audio, please transcribe \
             it with these keys: {keys}<|im_end|>\n"
        ),
    };
    Ok((
        tokenizer.encode(&prefix, options),
        tokenizer.encode(&suffix, options),
    ))
}

/// Transcribe a whole utterance in one pass (the offline checkpoint).
///
/// The audio is encoded once, the projected features replace the
/// `<|box_start|>` placeholder run in the prompt, and the decoder runs greedy
/// until EOS. This mirrors the upstream `VibeVoiceASRForConditionalGeneration`
/// `generate()` path, not the streaming one.
pub fn transcribe_offline(
    model: &VibeVoiceAsrModel,
    samples: &[f32],
    input_sample_rate: usize,
    options: &TranscribeOptions,
) -> Result<String, String> {
    let config = &model.config;
    if options.max_new_tokens_per_chunk == 0 {
        return Err("max_new_tokens_per_chunk must be greater than zero".into());
    }
    if input_sample_rate == 0 {
        return Err("input_sample_rate must be greater than zero".into());
    }
    let mut samples = resample_to_model_rate(samples, input_sample_rate, config.sample_rate);
    validate_audio_samples(&samples)?;
    // The upstream processor normalizes the whole utterance before it is
    // encoded.
    normalize_audio_if_requested(config, &mut samples);

    let eos = model
        .tokenizer
        .eos_id()
        .ok_or("tokenizer metadata is missing eos_token_id")?;

    let frames = config.latent_frames_ceil(samples.len());
    if frames == 0 {
        return Err("audio encoded to zero latent frames".into());
    }

    let mut rng = match options.seed {
        Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
        None => rand::rngs::StdRng::from_entropy(),
    };
    let noise_scale = if options.deterministic_latents || config.acoustic_std_dist_type == "none" {
        None
    } else {
        Some(config.acoustic_fix_std / 0.8)
    };
    // The offline path encodes the whole utterance as one batch, so the
    // gaussian latent noise is a single scalar for the whole audio.
    let frame_noise = noise_scale.map(|scale| latent_noise_scale(scale, &mut rng));
    let features = model.encode_window(&samples, frame_noise, &mut rng)?;
    if features.len() != frames * config.llm_hidden_size {
        let produced = features.len() / config.llm_hidden_size;
        return Err(format!(
            "VibeVoice encoder produced {produced} rows; expected {frames}"
        ));
    }

    let duration_seconds = samples.len() as f64 / config.sample_rate as f64;
    let (prefix_ids, suffix_ids) = build_offline_prompt(
        &model.tokenizer,
        duration_seconds,
        options.context_info.as_deref(),
    )?;

    let capacity = prefix_ids
        .len()
        .checked_add(frames)
        .and_then(|rows| rows.checked_add(suffix_ids.len()))
        .and_then(|rows| rows.checked_add(options.max_new_tokens_per_chunk))
        .and_then(|rows| rows.checked_add(1))
        .ok_or("VibeVoice ASR session capacity overflow")?;
    if capacity > model.llm.config.n_ctx {
        return Err(format!(
            "VibeVoice ASR requires {capacity} context rows, model limit is {}",
            model.llm.config.n_ctx
        ));
    }

    let mut session = AsrLlmSession::new(&model.llm, capacity)?;
    for &token in &prefix_ids {
        session.forward_step(AsrInputRow::Token(token))?;
    }
    for row in features.chunks_exact(config.llm_hidden_size) {
        session.forward_step(AsrInputRow::Embedding(row))?;
    }
    for &token in &suffix_ids {
        session.forward_step(AsrInputRow::Token(token))?;
    }

    let mut tokens: Vec<u32> = Vec::new();
    for _ in 0..options.max_new_tokens_per_chunk {
        let next = session.sample_argmax()?;
        if next == eos {
            break;
        }
        tokens.push(next);
        session.forward_step(AsrInputRow::Token(next))?;
    }
    Ok(model.tokenizer.decode(&tokens, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_windows_keep_lookahead_and_partial_tail() {
        assert_eq!(
            streaming_windows(140_801, 70_400, 83_200).unwrap(),
            vec![(0, 83_200), (70_400, 140_801), (140_800, 140_801)]
        );
        assert_eq!(
            streaming_windows(83_200, 70_400, 83_200).unwrap(),
            vec![(0, 83_200), (70_400, 83_200)]
        );
        assert!(streaming_windows(0, 70_400, 83_200).is_err());
    }

    #[test]
    fn required_capacity_is_checked_and_includes_chunk_end() {
        assert_eq!(required_session_capacity(10, 2, 26, 4).unwrap(), 76);
        assert!(required_session_capacity(usize::MAX, 1, 26, 4).is_err());
        assert!(required_session_capacity(10, usize::MAX, 26, 4).is_err());
    }

    #[test]
    fn audio_validation_rejects_any_non_finite_value() {
        assert!(validate_audio_samples(&[]).is_err());
        assert!(validate_audio_samples(&[0.0, f32::NAN]).is_err());
        assert!(validate_audio_samples(&[0.0, f32::INFINITY]).is_err());
        assert!(validate_audio_samples(&[0.0, -0.5, 1.0]).is_ok());
    }

    /// The upstream `AudioNormalizer` scales the audio to -25 dBFS. The
    /// reference values come from the numpy transcription of
    /// `vibevoice/processor/audio_utils.py::AudioNormalizer`.
    #[test]
    fn level_normalization_matches_the_upstream_formula() {
        // a 1 s 440 Hz tone at amplitude 0.1: rms = 0.1 / sqrt(2)
        let samples: Vec<f32> = (0..24_000)
            .map(|index| {
                let t = index as f64 / 24_000.0;
                (0.1 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32
            })
            .collect();
        let mut normalized = samples.clone();
        normalize_audio_level(&mut normalized, NORMALIZE_TARGET_DB_FS, NORMALIZE_EPS);

        let rms = (samples
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        let scalar = 10f64.powf(NORMALIZE_TARGET_DB_FS / 20.0) / (rms + NORMALIZE_EPS);
        let expected_rms = rms * scalar;
        let got_rms = (normalized
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / normalized.len() as f64)
            .sqrt();
        // -25 dBFS is 0.05623 in amplitude terms
        assert!(
            (got_rms - expected_rms).abs() < 1e-6,
            "rms {got_rms} != {expected_rms}"
        );
        assert!((got_rms - 0.05623413).abs() < 1e-6, "rms {got_rms}");
    }

    /// A loud signal is pulled back below full scale, like the upstream
    /// `avoid_clipping` step.
    #[test]
    fn level_normalization_avoids_clipping() {
        let mut samples = vec![0.9f32; 100];
        samples[0] = 1.0;
        normalize_audio_level(&mut samples, NORMALIZE_TARGET_DB_FS, NORMALIZE_EPS);
        let peak = samples.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        assert!(peak <= 1.0, "peak {peak} exceeds full scale");
    }

    /// Normalizing is level-invariant: the same waveform at a different gain
    /// lands on the same normalized samples.
    #[test]
    fn level_normalization_is_gain_invariant() {
        let base: Vec<f32> = (0..1000).map(|index| (index as f32 * 0.01).sin()).collect();
        let mut quiet = base.clone();
        let mut loud = base.clone();
        for value in quiet.iter_mut() {
            *value *= 0.25;
        }
        for value in loud.iter_mut() {
            *value *= 4.0;
        }
        normalize_audio_level(&mut quiet, NORMALIZE_TARGET_DB_FS, NORMALIZE_EPS);
        normalize_audio_level(&mut loud, NORMALIZE_TARGET_DB_FS, NORMALIZE_EPS);
        for (index, (left, right)) in quiet.iter().zip(&loud).enumerate() {
            assert!(
                (left - right).abs() < 1e-6,
                "sample {index}: {left} != {right}"
            );
        }
    }
}
