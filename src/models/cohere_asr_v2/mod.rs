//! Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0`).
//!
//! The checkpoint is a FastConformer encoder and an encoder-decoder
//! Transformer decoder. This module owns the model-specific contract:
//! GGUF metadata validation, the six-token decoder prompt, the official
//! energy-based chunker, greedy decoding and chunk-text joining. The
//! tensor math lives in [`encoder`], [`decoder`], [`mel`] and [`linear`].
//!
//! The GGUF records which release it was converted from as
//! `cohere_asr_v2.profile` (`2.0` or `2.0-nano`), and the shapes are
//! validated against that profile: the full release has a 48-layer
//! 1280-wide encoder and an 8-layer decoder, the nano release a 24-layer
//! 768-wide encoder and a 4-layer decoder.
//!
//! The word timestamp heads are loaded when the checkpoint declares them:
//! `cohere_asr_v2.timestamp_heads = "word_ctc_boundary"` keeps the CTC head
//! and the word boundary head in the GGUF, and the word times are computed
//! on request (`--srt`, `response_format=verbose_json`). A GGUF without
//! that key is rejected, so a checkpoint with a different timestamp layout
//! cannot be mistaken for this transcription path.

mod alignment;
mod decoder;
mod encoder;
mod linear;
mod mel;

use crate::compute::ComputePolicy;
use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::audio::frontend::decode_pcm16_wav;
pub use alignment::WordTiming;
use alignment::{AlignmentConfig, AlignmentHeads};
use std::sync::Arc;

pub const ARCH: &str = "cohere_asr_v2";

const ENCODER_HEADS: usize = 8;
const ENCODER_CONV_KERNEL: usize = 9;
const RMS_NORM_EPS: f32 = 2.4414062e-10;
const ROPE_THETA: f32 = 10_000.0;
const FF_RESIDUAL_SCALE: f32 = 0.5;
const SUBSAMPLING_CHANNELS: usize = 256;

const DECODER_D_MODEL: usize = 1024;
const DECODER_HEADS: usize = 8;
const DECODER_KV_HEADS: usize = 4;
const DECODER_HEAD_DIM: usize = 128;
const DECODER_FFN: usize = 3072;
const DECODER_MAX_CTX: usize = 4096;
const VOCAB_SIZE: usize = 16384;
const MAX_GENERATION_LENGTH: usize = 512;
const PROMPT_TOKENS: usize = 6;

const SAMPLE_RATE: usize = 16_000;
const N_MELS: usize = 128;
const N_FFT: usize = 512;
const HOP_LENGTH: usize = 160;
const WIN_LENGTH: usize = 400;
const PREEMPHASIS: f32 = 0.97;
const DITHER: f32 = 1e-5;
const MAX_AUDIO_CLIP_S: f64 = 35.0;
const OVERLAP_CHUNK_S: f64 = 5.0;
const MIN_ENERGY_WINDOW_SAMPLES: usize = 1600;

const DECODER_START_TOKEN_ID: u32 = 13_764;
const START_OF_CONTEXT_TOKEN_ID: u32 = 7;
const START_OF_TRANSCRIPT_TOKEN_ID: u32 = 4;
const PNC_TOKEN_ID: u32 = 5;
const EOS_TOKEN_ID: u32 = 3;
const UNKLANG_TOKEN_ID: u32 = 21;
const VERBATIM_TOKEN_ID: u32 = 221;
const CLEAN_TOKEN_ID: u32 = 222;

const LANGUAGES: &[(&str, u32)] = &[
    ("ar", 28),
    ("de", 76),
    ("el", 77),
    ("en", 62),
    ("es", 169),
    ("fr", 69),
    ("it", 97),
    ("ja", 98),
    ("ko", 110),
    ("nl", 60),
    ("pl", 148),
    ("pt", 149),
    ("vi", 194),
    ("zh", 50),
];

#[derive(Debug, Clone)]
pub(crate) struct EncoderConfig {
    pub(crate) n_layers: usize,
    pub(crate) d_model: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) ff_residual_scale: f32,
}

/// The released Cohere Transcribe 2 checkpoints. The GGUF records the
/// profile as `cohere_asr_v2.profile`; it pins the shapes that differ
/// between the full release and the nano one, everything else is shared.
#[derive(Debug, Clone, Copy)]
struct Profile {
    id: &'static str,
    encoder_d_model: usize,
    encoder_layers: usize,
    encoder_ffn: usize,
    decoder_layers: usize,
    decoder_encoder_hidden_size: usize,
    word_boundary_layer: usize,
}

const PROFILES: &[Profile] = &[
    Profile {
        id: "2.0",
        encoder_d_model: 1280,
        encoder_layers: 48,
        encoder_ffn: 3840,
        decoder_layers: 8,
        decoder_encoder_hidden_size: 1280,
        word_boundary_layer: 24,
    },
    Profile {
        id: "2.0-nano",
        encoder_d_model: 768,
        encoder_layers: 24,
        encoder_ffn: 2304,
        decoder_layers: 4,
        decoder_encoder_hidden_size: 768,
        word_boundary_layer: 18,
    },
];

#[derive(Debug, Clone)]
pub(crate) struct DecoderConfig {
    pub(crate) n_layers: usize,
    pub(crate) d_model: usize,
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) max_ctx: usize,
    pub(crate) vocab_size: usize,
    pub(crate) encoder_hidden_size: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) rope_theta: f32,
    pub(crate) max_length: usize,
    pub(crate) eos_token_id: u32,
}

#[derive(Debug, Clone)]
struct AudioConfig {
    sample_rate: usize,
    max_clip_s: f64,
    overlap_chunk_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub transcript_mode: String,
    pub max_tokens: Option<usize>,
    /// Also compute the word times. They cost a second pass over the
    /// encoder's states, so they are opt-in.
    pub timestamps: bool,
}

#[derive(Debug, Clone)]
pub struct ChunkTranscription {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub start_sample: usize,
    pub end_sample: usize,
    pub mel_frames: usize,
    pub encoder_frames: usize,
}

#[derive(Debug, Clone)]
pub struct Transcription {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_ids: Vec<u32>,
    pub chunks: Vec<ChunkTranscription>,
    /// The word times, when they were asked for.
    pub words: Vec<WordTiming>,
    /// Why the word times are partial, if they are.
    pub alignment_error: Option<String>,
}

/// Validate request options before entering the model. Both entries call
/// this so an unsupported language or transcript mode is a request error
/// rather than a runtime failure.
pub fn validate_transcribe_options(options: &TranscribeOptions) -> Result<(), String> {
    if options.max_tokens == Some(0) {
        return Err("Cohere ASR v2 --max-tokens must be greater than zero".into());
    }
    let budget = MAX_GENERATION_LENGTH - PROMPT_TOKENS;
    if options.max_tokens.is_some_and(|value| value > budget) {
        return Err(format!(
            "Cohere ASR v2 --max-tokens must be at most {budget}"
        ));
    }
    normalize_language(options.language.as_deref())?;
    normalize_mode(&options.transcript_mode)?;
    Ok(())
}

pub struct Model {
    decoder_config: DecoderConfig,
    audio: AudioConfig,
    tokenizer: tokenizers::Tokenizer,
    /// The vocabulary of the word timestamp head.
    alignment_tokenizer: tokenizers::Tokenizer,
    alignment: AlignmentHeads,
    mel: mel::MelFrontend,
    encoder: encoder::Encoder,
    decoder: decoder::Decoder,
    /// Keeps the GGUF mapping alive for the `'static` weight views. Dropped
    /// last so the encoder and decoder never outlive their tensor storage.
    _source: Arc<dyn TensorSource>,
}

pub fn is_cohere_asr_v2(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some(ARCH)
}

fn meta_string(source: &dyn TensorSource, key: &str) -> Result<String, String> {
    source
        .metadata(key)
        .and_then(MetaValue::to_string_val)
        .map(str::to_string)
        .ok_or_else(|| format!("missing or invalid Cohere ASR v2 metadata: {key}"))
}

fn meta_usize(source: &dyn TensorSource, key: &str) -> Result<usize, String> {
    source
        .metadata(key)
        .and_then(MetaValue::to_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("missing or invalid Cohere ASR v2 metadata: {key}"))
}

fn meta_f64(source: &dyn TensorSource, key: &str) -> Result<f64, String> {
    source
        .metadata(key)
        .and_then(MetaValue::to_f64)
        .ok_or_else(|| format!("missing or invalid Cohere ASR v2 metadata: {key}"))
}

fn meta_bool(source: &dyn TensorSource, key: &str) -> Result<bool, String> {
    match source.metadata(key) {
        Some(MetaValue::Bool(value)) => Ok(*value),
        _ => Err(format!(
            "missing or invalid Cohere ASR v2 metadata: {key}; expected bool"
        )),
    }
}

fn meta_string_array(source: &dyn TensorSource, key: &str) -> Result<Vec<String>, String> {
    let Some(MetaValue::Array(_, values)) = source.metadata(key) else {
        return Err(format!(
            "missing or invalid Cohere ASR v2 metadata: {key}; expected string array"
        ));
    };
    values
        .iter()
        .map(|value| {
            value
                .to_string_val()
                .map(str::to_string)
                .ok_or_else(|| format!("invalid Cohere ASR v2 metadata element: {key}"))
        })
        .collect()
}

fn meta_usize_array(source: &dyn TensorSource, key: &str) -> Result<Vec<usize>, String> {
    let Some(MetaValue::Array(_, values)) = source.metadata(key) else {
        return Err(format!(
            "missing or invalid Cohere ASR v2 metadata: {key}; expected an integer array"
        ));
    };
    values
        .iter()
        .map(|value| {
            value
                .to_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| format!("invalid Cohere ASR v2 metadata element: {key}"))
        })
        .collect()
}

fn expect_usize(source: &dyn TensorSource, key: &str, expected: usize) -> Result<usize, String> {
    let value = meta_usize(source, key)?;
    if value != expected {
        return Err(format!(
            "unsupported Cohere ASR v2 {key}: {value}; expected {expected}"
        ));
    }
    Ok(value)
}

fn expect_f64(source: &dyn TensorSource, key: &str, expected: f64) -> Result<f64, String> {
    let value = meta_f64(source, key)?;
    // The converter writes Python floats as Float64 while the runtime
    // constants are widened Float32 values. Compare the Float32 bit patterns
    // so a tiny-but-meaningful constant such as the RMS epsilon cannot be
    // silently rewritten to zero.
    if (value as f32).to_bits() != (expected as f32).to_bits() {
        return Err(format!(
            "unsupported Cohere ASR v2 {key}: {value}; expected {expected}"
        ));
    }
    Ok(value)
}

fn read_profile(source: &dyn TensorSource) -> Result<Profile, String> {
    let id = meta_string(source, "cohere_asr_v2.profile")?;
    PROFILES
        .iter()
        .copied()
        .find(|profile| profile.id == id)
        .ok_or_else(|| format!("unsupported Cohere ASR v2 profile: {id}"))
}

fn read_contract(
    source: &dyn TensorSource,
) -> Result<(EncoderConfig, DecoderConfig, AudioConfig), String> {
    if !is_cohere_asr_v2(source) {
        return Err(format!(
            "expected GGUF architecture {ARCH:?}, got {:?}",
            source
                .metadata("general.architecture")
                .and_then(MetaValue::to_string_val)
                .unwrap_or("<missing>")
        ));
    }
    let profile = read_profile(source)?;
    let enc = EncoderConfig {
        n_layers: expect_usize(
            source,
            "cohere_asr_v2.encoder.n_layers",
            profile.encoder_layers,
        )?,
        d_model: expect_usize(
            source,
            "cohere_asr_v2.encoder.d_model",
            profile.encoder_d_model,
        )?,
        n_heads: expect_usize(source, "cohere_asr_v2.encoder.n_heads", ENCODER_HEADS)?,
        head_dim: expect_usize(
            source,
            "cohere_asr_v2.encoder.head_dim",
            profile.encoder_d_model / ENCODER_HEADS,
        )?,
        ffn_dim: expect_usize(source, "cohere_asr_v2.encoder.ffn_dim", profile.encoder_ffn)?,
        conv_kernel: expect_usize(
            source,
            "cohere_asr_v2.encoder.conv_kernel",
            ENCODER_CONV_KERNEL,
        )?,
        rms_norm_eps: expect_f64(
            source,
            "cohere_asr_v2.encoder.rms_norm_eps",
            f64::from(RMS_NORM_EPS),
        )? as f32,
        rope_theta: expect_f64(
            source,
            "cohere_asr_v2.encoder.rope_theta",
            f64::from(ROPE_THETA),
        )? as f32,
        ff_residual_scale: expect_f64(
            source,
            "cohere_asr_v2.encoder.ff_residual_scale",
            f64::from(FF_RESIDUAL_SCALE),
        )? as f32,
    };
    if !meta_bool(source, "cohere_asr_v2.encoder.qk_norm")? {
        return Err("Cohere ASR v2 requires encoder QK normalization".into());
    }
    expect_usize(source, "cohere_asr_v2.encoder.subsampling_factor", 8)?;
    expect_usize(
        source,
        "cohere_asr_v2.encoder.subsampling_channels",
        SUBSAMPLING_CHANNELS,
    )?;
    let dec = DecoderConfig {
        n_layers: expect_usize(
            source,
            "cohere_asr_v2.decoder.n_layers",
            profile.decoder_layers,
        )?,
        d_model: expect_usize(source, "cohere_asr_v2.decoder.d_model", DECODER_D_MODEL)?,
        n_heads: expect_usize(source, "cohere_asr_v2.decoder.n_heads", DECODER_HEADS)?,
        n_kv_heads: expect_usize(source, "cohere_asr_v2.decoder.n_kv_heads", DECODER_KV_HEADS)?,
        head_dim: expect_usize(source, "cohere_asr_v2.decoder.head_dim", DECODER_HEAD_DIM)?,
        ffn_dim: expect_usize(source, "cohere_asr_v2.decoder.ffn_dim", DECODER_FFN)?,
        max_ctx: expect_usize(source, "cohere_asr_v2.decoder.max_ctx", DECODER_MAX_CTX)?,
        vocab_size: expect_usize(source, "cohere_asr_v2.vocab_size", VOCAB_SIZE)?,
        encoder_hidden_size: expect_usize(
            source,
            "cohere_asr_v2.decoder.encoder_hidden_size",
            profile.decoder_encoder_hidden_size,
        )?,
        rms_norm_eps: expect_f64(
            source,
            "cohere_asr_v2.decoder.rms_norm_eps",
            f64::from(RMS_NORM_EPS),
        )? as f32,
        rope_theta: expect_f64(
            source,
            "cohere_asr_v2.decoder.rope_theta",
            f64::from(ROPE_THETA),
        )? as f32,
        max_length: expect_usize(
            source,
            "cohere_asr_v2.decoder.max_length",
            MAX_GENERATION_LENGTH,
        )?,
        eos_token_id: u32::try_from(expect_usize(
            source,
            "cohere_asr_v2.decoder.eos_token_id",
            EOS_TOKEN_ID as usize,
        )?)
        .map_err(|_| "Cohere ASR v2 EOS token overflow".to_string())?,
    };
    expect_usize(
        source,
        "cohere_asr_v2.decoder.start_token_id",
        DECODER_START_TOKEN_ID as usize,
    )?;
    expect_f64(source, "cohere_asr_v2.residual_stream_scale", 64.0)?;
    if meta_string(source, "cohere_asr_v2.timestamp_heads")? != "word_ctc_boundary" {
        return Err("unsupported Cohere ASR v2 timestamp-head layout".into());
    }
    let audio = AudioConfig {
        sample_rate: expect_usize(source, "cohere_asr_v2.audio.sample_rate", SAMPLE_RATE)?,
        max_clip_s: expect_f64(source, "cohere_asr_v2.audio.max_clip_s", MAX_AUDIO_CLIP_S)?,
        overlap_chunk_s: expect_f64(
            source,
            "cohere_asr_v2.audio.overlap_chunk_s",
            OVERLAP_CHUNK_S,
        )?,
    };
    expect_usize(source, "cohere_asr_v2.audio.n_mels", N_MELS)?;
    expect_usize(source, "cohere_asr_v2.audio.n_fft", N_FFT)?;
    expect_usize(source, "cohere_asr_v2.audio.hop_length", HOP_LENGTH)?;
    expect_usize(source, "cohere_asr_v2.audio.win_length", WIN_LENGTH)?;
    expect_f64(
        source,
        "cohere_asr_v2.audio.preemphasis",
        f64::from(PREEMPHASIS),
    )?;
    expect_f64(source, "cohere_asr_v2.audio.dither", f64::from(DITHER))?;
    if enc.d_model != enc.n_heads * enc.head_dim
        || dec.d_model != dec.n_heads * dec.head_dim
        || !dec.n_heads.is_multiple_of(dec.n_kv_heads)
    {
        return Err("inconsistent Cohere ASR v2 head dimensions".into());
    }
    let languages = meta_string_array(source, "cohere_asr_v2.supported_languages")?;
    let expected_languages: Vec<&str> = LANGUAGES.iter().map(|(language, _)| *language).collect();
    if languages != expected_languages {
        return Err("unsupported Cohere ASR v2 language list".into());
    }
    let modes = meta_string_array(source, "cohere_asr_v2.transcript_modes")?;
    if modes != ["verbatim", "clean"] {
        return Err("unsupported Cohere ASR v2 transcript-mode list".into());
    }
    if meta_string(source, "cohere_asr_v2.auto_language_token")? != "<|unklang|>" {
        return Err("unsupported Cohere ASR v2 automatic-language token".into());
    }
    let template = meta_string_array(source, "cohere_asr_v2.prompt_template")?;
    if template
        != [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|{transcript_mode}|>",
            "<|{language}|>",
        ]
    {
        return Err("unsupported Cohere ASR v2 prompt template".into());
    }
    Ok((enc, dec, audio))
}

/// The contract of the two alignment heads of the checkpoint.
fn read_alignment_config(
    source: &dyn TensorSource,
    profile: &Profile,
) -> Result<AlignmentConfig, String> {
    Ok(AlignmentConfig {
        word_timestamp_layer: expect_usize(
            source,
            "cohere_asr_v2.alignment.word_timestamp_layer",
            8,
        )?,
        word_boundary_layer: expect_usize(
            source,
            "cohere_asr_v2.alignment.word_boundary_layer",
            profile.word_boundary_layer,
        )?,
        vocab_size: expect_usize(source, "cohere_asr_v2.alignment.vocab_size", 14965)?,
        hidden_size: expect_usize(source, "cohere_asr_v2.alignment.hidden_size", 256)?,
        kernel_size: expect_usize(source, "cohere_asr_v2.alignment.kernel_size", 5)?,
        dilations: meta_usize_array(source, "cohere_asr_v2.alignment.dilations")?,
        blank_id: u32::try_from(expect_usize(
            source,
            "cohere_asr_v2.alignment.blank_id",
            14964,
        )?)
        .map_err(|_| "Cohere ASR v2 alignment blank token overflow".to_string())?,
        boundary_window_frames: expect_usize(
            source,
            "cohere_asr_v2.alignment.boundary_window_frames",
            48,
        )?,
        boundary_penalty: expect_f64(source, "cohere_asr_v2.alignment.boundary_penalty", 0.05)?,
        boundary_min_duration_frames: expect_usize(
            source,
            "cohere_asr_v2.alignment.boundary_min_duration_frames",
            6,
        )?,
        subsampling_factor: 8,
    })
}

/// The vocabulary of the word timestamp head, the alignment tokenizer.
///
/// It is a separate BPE over the folded words of a transcript, with the
/// word-start marker as its blank.
fn load_alignment_tokenizer(source: &dyn TensorSource) -> Result<tokenizers::Tokenizer, String> {
    let json = meta_string(source, "tokenizer.huggingface.alignment_json")?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .map_err(|error| format!("invalid Cohere ASR v2 alignment tokenizer: {error}"))?;
    if tokenizer.token_to_id("\u{2581}").is_none() {
        return Err("Cohere ASR v2 alignment tokenizer has no word-start token".into());
    }
    Ok(tokenizer)
}

fn load_tokenizer(source: &dyn TensorSource) -> Result<tokenizers::Tokenizer, String> {
    if source
        .metadata("tokenizer.ggml.model")
        .and_then(MetaValue::to_string_val)
        != Some("huggingface")
    {
        return Err("Cohere ASR v2 requires the embedded Hugging Face tokenizer".into());
    }
    let json = source
        .metadata("tokenizer.huggingface.json")
        .and_then(MetaValue::to_string_val)
        .ok_or("missing embedded Cohere ASR v2 tokenizer.json")?;
    let parsed: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| format!("invalid Cohere ASR v2 tokenizer.json: {error}"))?;
    if parsed
        .pointer("/model/type")
        .and_then(serde_json::Value::as_str)
        != Some("BPE")
        || parsed
            .pointer("/model/byte_fallback")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        || !parsed
            .get("pre_tokenizer")
            .is_some_and(serde_json::Value::is_null)
    {
        return Err("unsupported Cohere ASR v2 tokenizer layout".into());
    }
    let decoders = parsed
        .pointer("/decoder/decoders")
        .and_then(serde_json::Value::as_array);
    let decoder_types: Vec<&str> = decoders
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.get("type").and_then(serde_json::Value::as_str))
                .collect()
        })
        .unwrap_or_default();
    if parsed
        .pointer("/decoder/type")
        .and_then(serde_json::Value::as_str)
        != Some("Sequence")
        || decoder_types != ["Replace", "ByteFallback", "Fuse", "Strip"]
    {
        return Err("unsupported Cohere ASR v2 tokenizer decoder chain".into());
    }
    let decoders = decoders.expect("decoder chain was checked above");
    let replace = &decoders[0];
    if replace
        .pointer("/pattern/String")
        .and_then(serde_json::Value::as_str)
        != Some("▁")
        || replace.get("content").and_then(serde_json::Value::as_str) != Some(" ")
    {
        return Err("unsupported Cohere ASR v2 tokenizer Replace decoder".into());
    }
    let strip = &decoders[3];
    if strip.get("content").and_then(serde_json::Value::as_str) != Some(" ")
        || strip.get("start").and_then(serde_json::Value::as_u64) != Some(1)
        || strip.get("stop").and_then(serde_json::Value::as_u64) != Some(0)
    {
        return Err("unsupported Cohere ASR v2 tokenizer Strip decoder".into());
    }
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.as_bytes())
        .map_err(|error| format!("invalid Cohere ASR v2 tokenizer.json: {error}"))?;
    if tokenizer.get_vocab_size(true) != VOCAB_SIZE {
        return Err(format!(
            "Cohere ASR v2 tokenizer has {} tokens; expected {VOCAB_SIZE}",
            tokenizer.get_vocab_size(true)
        ));
    }
    for (token, expected) in [
        ("<|endoftext|>", EOS_TOKEN_ID),
        ("<|startoftranscript|>", START_OF_TRANSCRIPT_TOKEN_ID),
        ("<|pnc|>", PNC_TOKEN_ID),
        ("<|startofcontext|>", START_OF_CONTEXT_TOKEN_ID),
        ("▁", DECODER_START_TOKEN_ID),
        ("<|verbatim|>", VERBATIM_TOKEN_ID),
        ("<|clean|>", CLEAN_TOKEN_ID),
        ("<|unklang|>", UNKLANG_TOKEN_ID),
    ] {
        if tokenizer.token_to_id(token) != Some(expected) {
            return Err(format!(
                "Cohere ASR v2 tokenizer token {token:?} is not id {expected}"
            ));
        }
    }
    for &(language, expected) in LANGUAGES {
        let token = format!("<|{language}|>");
        if tokenizer.token_to_id(&token) != Some(expected) {
            return Err(format!(
                "Cohere ASR v2 tokenizer token {token:?} is not id {expected}"
            ));
        }
    }
    Ok(tokenizer)
}

impl Model {
    pub fn from_source(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        policy.check_build()?;
        // The model has no complete device path: the shared linear
        // projections are the only device-capable part, so the rest stays
        // on the host. `--compute vulkan` still asks for a real device and
        // gets the projections offloaded, like the other partial
        // architectures.
        policy.validate_text_arch(ARCH)?;
        let (encoder_config, decoder_config, audio) = read_contract(source.as_ref())?;
        let profile = read_profile(source.as_ref())?;
        let tokenizer = load_tokenizer(source.as_ref())?;
        let alignment_tokenizer = load_alignment_tokenizer(source.as_ref())?;
        let alignment_config = read_alignment_config(source.as_ref(), &profile)?;
        let alignment = AlignmentHeads::load(
            source.as_ref(),
            alignment_config,
            encoder_config.d_model,
            policy,
            Arc::clone(&pool),
        )?;
        let mel = mel::MelFrontend::load(source.as_ref())?;
        let encoder =
            encoder::Encoder::load(source.as_ref(), &encoder_config, policy, Arc::clone(&pool))?;
        let decoder =
            decoder::Decoder::load(source.as_ref(), &decoder_config, policy, Arc::clone(&pool))?;
        Ok(Self {
            decoder_config,
            audio,
            tokenizer,
            alignment_tokenizer,
            alignment,
            mel,
            encoder,
            decoder,
            _source: source,
        })
    }

    pub fn transcribe_wav(
        &self,
        wav: &[u8],
        options: &TranscribeOptions,
    ) -> Result<Transcription, String> {
        let samples =
            decode_pcm16_wav(wav).map_err(|error| format!("Cohere ASR v2 WAV: {error:?}"))?;
        self.transcribe(&samples, options)
    }

    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
    ) -> Result<Transcription, String> {
        if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
            return Err("Cohere ASR v2 audio must be non-empty and finite".into());
        }
        validate_transcribe_options(options)?;
        let language = normalize_language(options.language.as_deref())?;
        let mode = normalize_mode(&options.transcript_mode)?;
        let prompt_ids = self.prompt_ids(language, mode);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::token_ids("prompt", &prompt_ids));
        let budget = self
            .decoder_config
            .max_length
            .saturating_sub(prompt_ids.len());
        let max_new = match options.max_tokens {
            Some(requested) if requested > budget => {
                return Err(format!(
                    "Cohere ASR v2 max_tokens {requested} exceeds the {budget}-token generation budget"
                ));
            }
            Some(requested) => requested,
            None => budget,
        };
        if max_new == 0 {
            return Err("Cohere ASR v2 prompt leaves no room for generated tokens".into());
        }

        let ranges = split_audio_chunks(
            samples,
            self.audio.sample_rate,
            self.audio.max_clip_s,
            self.audio.overlap_chunk_s,
        );
        let mut chunks = Vec::with_capacity(ranges.len());
        let mut token_ids = Vec::new();
        let mut words: Vec<WordTiming> = Vec::new();
        let mut alignment_error: Option<String> = None;
        let capture_layers = if options.timestamps {
            let config = self.alignment.config();
            let mut layers = vec![config.word_timestamp_layer, config.word_boundary_layer];
            layers.sort_unstable();
            layers
        } else {
            Vec::new()
        };
        for (start_sample, end_sample) in ranges {
            let (features, mel_frames) = self.mel.log_mel(&samples[start_sample..end_sample])?;
            let (encoded, encoder_frames, captures) =
                self.encoder
                    .forward_captured(&features, mel_frames, &capture_layers)?;
            let mut session = self.decoder.session(&encoded, encoder_frames)?;
            let generated = greedy_decode(
                &mut session,
                &prompt_ids,
                self.decoder_config.eos_token_id,
                max_new,
            )?;
            let text = decode_tokens(&self.tokenizer, &generated)?;
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::token_ids("ids", &generated));
            token_ids.extend_from_slice(&generated);
            if options.timestamps {
                let chunk_words = self.align_chunk(
                    &text,
                    language,
                    &captures,
                    &features,
                    mel_frames,
                    encoder_frames,
                );
                let offset = start_sample as f32 / self.audio.sample_rate as f32;
                for mut word in chunk_words.words {
                    word.start += offset;
                    word.end += offset;
                    words.push(word);
                }
                if chunk_words.error.is_some() && alignment_error.is_none() {
                    alignment_error = chunk_words.error;
                }
            }
            chunks.push(ChunkTranscription {
                text,
                token_ids: generated,
                start_sample,
                end_sample,
                mel_frames,
                encoder_frames,
            });
        }
        let text = join_chunk_texts(&chunks, language);
        Ok(Transcription {
            text,
            token_ids,
            prompt_ids,
            chunks,
            words,
            alignment_error,
        })
    }

    /// The word times of one chunk's transcript.
    fn align_chunk(
        &self,
        text: &str,
        language: Option<&str>,
        captures: &[(usize, Vec<f32>)],
        features: &[f32],
        mel_frames: usize,
        encoder_frames: usize,
    ) -> alignment::Alignment {
        let config = self.alignment.config();
        let timestamp_states = captures
            .iter()
            .find(|(layer, _)| *layer == config.word_timestamp_layer)
            .map(|(_, states)| states.as_slice())
            .unwrap_or(&[]);
        let boundary_states = captures
            .iter()
            .find(|(layer, _)| *layer == config.word_boundary_layer)
            .map(|(_, states)| states.as_slice())
            .unwrap_or(&[]);
        if timestamp_states.is_empty() || boundary_states.is_empty() {
            return alignment::Alignment {
                error: Some("the encoder states of the alignment heads are missing".into()),
                ..alignment::Alignment::default()
            };
        }
        let ctc_logits = match self
            .alignment
            .word_timestamp_logits(timestamp_states, encoder_frames)
        {
            Ok(logits) => logits,
            Err(error) => {
                return alignment::Alignment {
                    error: Some(error),
                    ..alignment::Alignment::default()
                }
            }
        };
        let boundary_logits = match self.alignment.word_boundary_logits(
            boundary_states,
            encoder_frames,
            features,
            mel_frames,
        ) {
            Ok(logits) => logits,
            Err(error) => {
                return alignment::Alignment {
                    error: Some(error),
                    ..alignment::Alignment::default()
                }
            }
        };
        alignment::align_words(
            config,
            text,
            language,
            &alignment::Tokenizers {
                transcript: &self.tokenizer,
                alignment: &self.alignment_tokenizer,
            },
            &alignment::HeadLogits {
                ctc: &ctc_logits,
                ctc_frames: encoder_frames,
                boundary: Some(&boundary_logits),
                mel_frames,
            },
        )
    }

    fn prompt_ids(&self, language: Option<&str>, mode: &str) -> Vec<u32> {
        let language_id = language
            .and_then(|language| {
                LANGUAGES
                    .iter()
                    .find_map(|(code, id)| (*code == language).then_some(*id))
            })
            .unwrap_or(UNKLANG_TOKEN_ID);
        let mode_id = match mode {
            "clean" => CLEAN_TOKEN_ID,
            _ => VERBATIM_TOKEN_ID,
        };
        vec![
            DECODER_START_TOKEN_ID,
            START_OF_CONTEXT_TOKEN_ID,
            START_OF_TRANSCRIPT_TOKEN_ID,
            PNC_TOKEN_ID,
            mode_id,
            language_id,
        ]
    }

    pub fn max_generation_length(&self) -> usize {
        self.decoder_config.max_length
    }

    pub fn sample_rate(&self) -> usize {
        self.audio.sample_rate
    }
}

fn normalize_language(language: Option<&str>) -> Result<Option<&str>, String> {
    let Some(language) = language.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let language = language.to_ascii_lowercase();
    if language == "auto" {
        return Ok(None);
    }
    LANGUAGES
        .iter()
        .find_map(|(code, _)| (*code == language).then_some(*code))
        .map(Some)
        .ok_or_else(|| {
            format!(
                "unsupported Cohere ASR v2 language {language:?}; expected auto or one of {}",
                LANGUAGES
                    .iter()
                    .map(|(code, _)| *code)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

fn normalize_mode(mode: &str) -> Result<&str, String> {
    match mode.trim() {
        "" | "verbatim" => Ok("verbatim"),
        "clean" => Ok("clean"),
        other => Err(format!(
            "unsupported Cohere ASR v2 transcript mode {other:?}; expected verbatim or clean"
        )),
    }
}

fn greedy_decode(
    session: &mut decoder::DecoderSession<'_>,
    prompt: &[u32],
    eos: u32,
    max_new: usize,
) -> Result<Vec<u32>, String> {
    greedy_from_logits(|ids| session.step(ids), prompt, eos, max_new)
}

fn greedy_from_logits(
    mut step: impl FnMut(&[u32]) -> Result<Vec<f32>, String>,
    prompt: &[u32],
    eos: u32,
    max_new: usize,
) -> Result<Vec<u32>, String> {
    let mut logits = step(prompt)?;
    let mut generated = Vec::with_capacity(max_new);
    while generated.len() < max_new {
        let token = argmax(&logits)?;
        if token == eos {
            break;
        }
        generated.push(token);
        if generated.len() == max_new {
            break;
        }
        logits = step(&[token])?;
    }
    Ok(generated)
}

fn argmax(values: &[f32]) -> Result<u32, String> {
    if values.is_empty() {
        return Err("Cohere ASR v2 output head returned no logits".into());
    }
    let mut best = f32::NEG_INFINITY;
    let mut index = 0usize;
    for (candidate, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err("Cohere ASR v2 output head returned non-finite logits".into());
        }
        if value > best {
            best = value;
            index = candidate;
        }
    }
    u32::try_from(index).map_err(|_| "Cohere ASR v2 logits index overflow".into())
}

fn decode_tokens(tokenizer: &tokenizers::Tokenizer, ids: &[u32]) -> Result<String, String> {
    tokenizer
        .decode(ids, true)
        .map(|text| text.trim().to_string())
        .map_err(|error| format!("Cohere ASR v2 tokenizer decode failed: {error}"))
}

fn join_chunk_texts(chunks: &[ChunkTranscription], language: Option<&str>) -> String {
    let texts: Vec<&str> = chunks
        .iter()
        .map(|chunk| chunk.text.as_str())
        .filter(|text| !text.trim().is_empty())
        .collect();
    if texts.is_empty() {
        return String::new();
    }
    let spaced = texts.join(" ");
    let unspaced = texts.concat();
    match language {
        Some("zh" | "ja") => unspaced,
        None if is_chinese_or_japanese_script(&unspaced) => unspaced,
        _ => spaced,
    }
}

fn is_chinese_or_japanese_char(value: char) -> bool {
    let code = value as u32;
    matches!(
        code,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
            | 0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0xFF66..=0xFF9F
    )
}

fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for value in text.chars().filter(|value| value.is_alphabetic()) {
        letters += 1;
        cjk += usize::from(is_chinese_or_japanese_char(value));
    }
    2 * cjk > letters
}

fn split_audio_chunks(
    samples: &[f32],
    sample_rate: usize,
    max_clip_s: f64,
    overlap_chunk_s: f64,
) -> Vec<(usize, usize)> {
    let total_samples = samples.len();
    if total_samples == 0 {
        return Vec::new();
    }
    let fast_path_threshold_s = (max_clip_s - overlap_chunk_s).max(0.0);
    if total_samples as f64 / sample_rate as f64 <= fast_path_threshold_s {
        return vec![(0, total_samples)];
    }
    let chunk_size = ((max_clip_s * sample_rate as f64).round() as usize).max(1);
    let boundary_context_size = ((overlap_chunk_s * sample_rate as f64).round() as usize).max(1);
    if total_samples <= chunk_size {
        return vec![(0, total_samples)];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < total_samples {
        if start + chunk_size >= total_samples {
            chunks.push((start, total_samples));
            break;
        }
        let search_start = start + chunk_size - boundary_context_size;
        let search_end = start + chunk_size;
        let split =
            find_split_point_energy(samples, search_start, search_end, MIN_ENERGY_WINDOW_SAMPLES);
        let split = split.max(start + 1).min(total_samples);
        chunks.push((start, split));
        start = split;
    }
    chunks
}

fn find_split_point_energy(
    samples: &[f32],
    start: usize,
    end: usize,
    window_samples: usize,
) -> usize {
    let length = end.saturating_sub(start);
    if length <= window_samples {
        return (start + end) / 2;
    }
    let upper = length - window_samples;
    let mut quietest = start;
    let mut minimum = f64::INFINITY;
    let mut offset = 0usize;
    // Matches the upstream `range(0, upper, window_samples)` loop, which
    // intentionally stops before `upper` (the final window is not visited).
    while offset < upper {
        let sample_start = start + offset;
        let sample_end = sample_start + window_samples;
        let mut sum = 0.0f64;
        for &sample in &samples[sample_start..sample_end] {
            sum += f64::from(sample) * f64::from(sample);
        }
        let energy = (sum / window_samples as f64).sqrt();
        if energy < minimum {
            minimum = energy;
            quietest = sample_start;
        }
        offset += window_samples;
    }
    quietest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, MetaValueType};

    fn chunk_text(text: &str) -> ChunkTranscription {
        ChunkTranscription {
            text: text.to_string(),
            token_ids: Vec::new(),
            start_sample: 0,
            end_sample: 0,
            mel_frames: 0,
            encoder_frames: 0,
        }
    }

    /// A GGUF source that only carries metadata, for the contract checks.
    struct MetaSource {
        values: std::collections::HashMap<String, MetaValue>,
    }

    impl MetaSource {
        fn new(profile: &Profile) -> Self {
            let mut values = std::collections::HashMap::new();
            let mut put = |key: &str, value: MetaValue| {
                values.insert(key.to_string(), value);
            };
            put("general.architecture", MetaValue::String(ARCH.to_string()));
            put(
                "cohere_asr_v2.profile",
                MetaValue::String(profile.id.to_string()),
            );
            put(
                "cohere_asr_v2.encoder.n_layers",
                MetaValue::Uint64(profile.encoder_layers as u64),
            );
            put(
                "cohere_asr_v2.encoder.d_model",
                MetaValue::Uint64(profile.encoder_d_model as u64),
            );
            put(
                "cohere_asr_v2.encoder.n_heads",
                MetaValue::Uint64(ENCODER_HEADS as u64),
            );
            put(
                "cohere_asr_v2.encoder.head_dim",
                MetaValue::Uint64((profile.encoder_d_model / ENCODER_HEADS) as u64),
            );
            put(
                "cohere_asr_v2.encoder.ffn_dim",
                MetaValue::Uint64(profile.encoder_ffn as u64),
            );
            put(
                "cohere_asr_v2.encoder.conv_kernel",
                MetaValue::Uint64(ENCODER_CONV_KERNEL as u64),
            );
            put(
                "cohere_asr_v2.encoder.rms_norm_eps",
                MetaValue::Float64(f64::from(RMS_NORM_EPS)),
            );
            put(
                "cohere_asr_v2.encoder.rope_theta",
                MetaValue::Float64(f64::from(ROPE_THETA)),
            );
            put(
                "cohere_asr_v2.encoder.ff_residual_scale",
                MetaValue::Float64(f64::from(FF_RESIDUAL_SCALE)),
            );
            put("cohere_asr_v2.encoder.qk_norm", MetaValue::Bool(true));
            put(
                "cohere_asr_v2.encoder.subsampling_factor",
                MetaValue::Uint64(8),
            );
            put(
                "cohere_asr_v2.encoder.subsampling_channels",
                MetaValue::Uint64(SUBSAMPLING_CHANNELS as u64),
            );
            put(
                "cohere_asr_v2.decoder.n_layers",
                MetaValue::Uint64(profile.decoder_layers as u64),
            );
            put(
                "cohere_asr_v2.decoder.d_model",
                MetaValue::Uint64(DECODER_D_MODEL as u64),
            );
            put(
                "cohere_asr_v2.decoder.n_heads",
                MetaValue::Uint64(DECODER_HEADS as u64),
            );
            put(
                "cohere_asr_v2.decoder.n_kv_heads",
                MetaValue::Uint64(DECODER_KV_HEADS as u64),
            );
            put(
                "cohere_asr_v2.decoder.head_dim",
                MetaValue::Uint64(DECODER_HEAD_DIM as u64),
            );
            put(
                "cohere_asr_v2.decoder.ffn_dim",
                MetaValue::Uint64(DECODER_FFN as u64),
            );
            put(
                "cohere_asr_v2.decoder.max_ctx",
                MetaValue::Uint64(DECODER_MAX_CTX as u64),
            );
            put(
                "cohere_asr_v2.vocab_size",
                MetaValue::Uint64(VOCAB_SIZE as u64),
            );
            put(
                "cohere_asr_v2.decoder.encoder_hidden_size",
                MetaValue::Uint64(profile.decoder_encoder_hidden_size as u64),
            );
            put(
                "cohere_asr_v2.decoder.rms_norm_eps",
                MetaValue::Float64(f64::from(RMS_NORM_EPS)),
            );
            put(
                "cohere_asr_v2.decoder.rope_theta",
                MetaValue::Float64(f64::from(ROPE_THETA)),
            );
            put(
                "cohere_asr_v2.decoder.max_length",
                MetaValue::Uint64(MAX_GENERATION_LENGTH as u64),
            );
            put(
                "cohere_asr_v2.decoder.eos_token_id",
                MetaValue::Uint64(EOS_TOKEN_ID as u64),
            );
            put(
                "cohere_asr_v2.decoder.start_token_id",
                MetaValue::Uint64(DECODER_START_TOKEN_ID as u64),
            );
            put(
                "cohere_asr_v2.residual_stream_scale",
                MetaValue::Float64(64.0),
            );
            put(
                "cohere_asr_v2.timestamp_heads",
                MetaValue::String("word_ctc_boundary".to_string()),
            );
            put(
                "cohere_asr_v2.alignment.word_timestamp_layer",
                MetaValue::Uint64(8),
            );
            put(
                "cohere_asr_v2.alignment.word_boundary_layer",
                MetaValue::Uint64(profile.word_boundary_layer as u64),
            );
            put(
                "cohere_asr_v2.alignment.vocab_size",
                MetaValue::Uint64(14965),
            );
            put(
                "cohere_asr_v2.alignment.hidden_size",
                MetaValue::Uint64(256),
            );
            put("cohere_asr_v2.alignment.kernel_size", MetaValue::Uint64(5));
            put(
                "cohere_asr_v2.alignment.dilations",
                MetaValue::Array(
                    MetaValueType::Uint64,
                    [1u64, 2, 4, 8]
                        .iter()
                        .map(|value| MetaValue::Uint64(*value))
                        .collect(),
                ),
            );
            put("cohere_asr_v2.alignment.blank_id", MetaValue::Uint64(14964));
            put(
                "cohere_asr_v2.alignment.boundary_window_frames",
                MetaValue::Uint64(48),
            );
            put(
                "cohere_asr_v2.alignment.boundary_penalty",
                MetaValue::Float64(0.05),
            );
            put(
                "cohere_asr_v2.alignment.boundary_min_duration_frames",
                MetaValue::Uint64(6),
            );
            put(
                "tokenizer.huggingface.alignment_json",
                MetaValue::String("{}".to_string()),
            );
            put(
                "cohere_asr_v2.audio.sample_rate",
                MetaValue::Uint64(SAMPLE_RATE as u64),
            );
            put(
                "cohere_asr_v2.audio.max_clip_s",
                MetaValue::Float64(MAX_AUDIO_CLIP_S),
            );
            put(
                "cohere_asr_v2.audio.overlap_chunk_s",
                MetaValue::Float64(OVERLAP_CHUNK_S),
            );
            put(
                "cohere_asr_v2.audio.n_mels",
                MetaValue::Uint64(N_MELS as u64),
            );
            put("cohere_asr_v2.audio.n_fft", MetaValue::Uint64(N_FFT as u64));
            put(
                "cohere_asr_v2.audio.hop_length",
                MetaValue::Uint64(HOP_LENGTH as u64),
            );
            put(
                "cohere_asr_v2.audio.win_length",
                MetaValue::Uint64(WIN_LENGTH as u64),
            );
            put(
                "cohere_asr_v2.audio.preemphasis",
                MetaValue::Float64(f64::from(PREEMPHASIS)),
            );
            put(
                "cohere_asr_v2.audio.dither",
                MetaValue::Float64(f64::from(DITHER)),
            );
            put(
                "cohere_asr_v2.supported_languages",
                MetaValue::Array(
                    MetaValueType::String,
                    LANGUAGES
                        .iter()
                        .map(|(language, _)| MetaValue::String((*language).to_string()))
                        .collect(),
                ),
            );
            put(
                "cohere_asr_v2.transcript_modes",
                MetaValue::Array(
                    MetaValueType::String,
                    ["verbatim", "clean"]
                        .iter()
                        .map(|mode| MetaValue::String((*mode).to_string()))
                        .collect(),
                ),
            );
            put(
                "cohere_asr_v2.auto_language_token",
                MetaValue::String("<|unklang|>".to_string()),
            );
            put(
                "cohere_asr_v2.prompt_template",
                MetaValue::Array(
                    MetaValueType::String,
                    [
                        "▁",
                        "<|startofcontext|>",
                        "<|startoftranscript|>",
                        "<|pnc|>",
                        "<|{transcript_mode}|>",
                        "<|{language}|>",
                    ]
                    .iter()
                    .map(|part| MetaValue::String((*part).to_string()))
                    .collect(),
                ),
            );
            Self { values }
        }
    }

    impl TensorSource for MetaSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.values.get(key)
        }
        fn tensor_info(&self, _name: &str) -> Option<&crate::core::tensor::TensorInfo> {
            None
        }
        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    #[test]
    fn contract_follows_the_released_profile() {
        for profile in PROFILES {
            let source = MetaSource::new(profile);
            let (enc, dec, _audio) = read_contract(&source).unwrap();
            assert_eq!(enc.n_layers, profile.encoder_layers);
            assert_eq!(enc.d_model, profile.encoder_d_model);
            assert_eq!(enc.ffn_dim, profile.encoder_ffn);
            assert_eq!(enc.n_heads * enc.head_dim, enc.d_model);
            assert_eq!(dec.n_layers, profile.decoder_layers);
            assert_eq!(dec.encoder_hidden_size, profile.decoder_encoder_hidden_size);
        }
    }

    #[test]
    fn contract_rejects_a_profile_that_does_not_match_the_shapes() {
        let full = PROFILES[0];
        let source = MetaSource::new(&full);
        // The nano shapes under the full profile are refused.
        let mut nano = MetaSource::new(&PROFILES[1]);
        nano.values.insert(
            "cohere_asr_v2.encoder.d_model".to_string(),
            MetaValue::Uint64(full.encoder_d_model as u64),
        );
        assert!(read_contract(&source).is_ok());
        assert!(read_contract(&nano).is_err());
        // An unknown profile is refused before the shapes are read.
        let mut unknown = MetaSource::new(&full);
        unknown.values.insert(
            "cohere_asr_v2.profile".to_string(),
            MetaValue::String("2.0-tiny".to_string()),
        );
        let error = read_contract(&unknown).unwrap_err();
        assert!(error.contains("profile"), "{error}");
    }

    #[test]
    fn prompt_ids_match_the_released_contract() {
        let prompt = |language, mode| {
            vec![
                DECODER_START_TOKEN_ID,
                START_OF_CONTEXT_TOKEN_ID,
                START_OF_TRANSCRIPT_TOKEN_ID,
                PNC_TOKEN_ID,
                mode,
                language,
            ]
        };
        assert_eq!(prompt(62, VERBATIM_TOKEN_ID), [13_764, 7, 4, 5, 221, 62]);
        assert_eq!(prompt(50, CLEAN_TOKEN_ID), [13_764, 7, 4, 5, 222, 50]);
        assert_eq!(
            prompt(UNKLANG_TOKEN_ID, VERBATIM_TOKEN_ID),
            [13_764, 7, 4, 5, 221, 21]
        );
    }

    #[test]
    fn language_and_mode_normalization_is_strict() {
        assert_eq!(normalize_language(None).unwrap(), None);
        assert_eq!(normalize_language(Some("AUTO")).unwrap(), None);
        assert_eq!(normalize_language(Some(" EN ")).unwrap(), Some("en"));
        assert!(normalize_language(Some("yue")).is_err());
        assert_eq!(normalize_mode("").unwrap(), "verbatim");
        assert_eq!(normalize_mode("clean").unwrap(), "clean");
        assert!(normalize_mode("verbatim!").is_err());
        assert!(validate_transcribe_options(&TranscribeOptions {
            transcript_mode: "verbatim".into(),
            max_tokens: Some(0),
            ..TranscribeOptions::default()
        })
        .is_err());
        assert!(validate_transcribe_options(&TranscribeOptions {
            transcript_mode: "verbatim".into(),
            max_tokens: Some(507),
            ..TranscribeOptions::default()
        })
        .is_err());
    }

    #[test]
    fn chunk_join_uses_no_space_for_chinese_japanese_and_auto_cjk() {
        let chunks = [chunk_text("你好"), chunk_text("世界")];
        assert_eq!(join_chunk_texts(&chunks, Some("zh")), "你好世界");
        assert_eq!(join_chunk_texts(&chunks, None), "你好世界");
        let chunks = [chunk_text("hello"), chunk_text("world")];
        assert_eq!(join_chunk_texts(&chunks, Some("en")), "hello world");
        assert_eq!(join_chunk_texts(&chunks, None), "hello world");
    }

    #[test]
    fn chunking_uses_the_thirty_second_fast_path_and_quiet_window() {
        let samples = vec![0.25f32; 40 * 16_000];
        assert_eq!(
            split_audio_chunks(&samples[..30 * 16_000], 16_000, 35.0, 5.0),
            [(0, 480_000)]
        );
        assert_eq!(
            split_audio_chunks(&samples[..30 * 16_000 + 1], 16_000, 35.0, 5.0),
            [(0, 480_001)]
        );
        assert_eq!(
            split_audio_chunks(&samples[..35 * 16_000], 16_000, 35.0, 5.0),
            [(0, 560_000)]
        );
        let chunks = split_audio_chunks(&samples, 16_000, 35.0, 5.0);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, 0);
        assert!(chunks[0].1 >= 35 * 16_000 - 5 * 16_000);
        assert!(chunks[0].1 <= 35 * 16_000);
        assert_eq!(chunks[1], (chunks[0].1, 40 * 16_000));
    }

    #[test]
    fn decode_and_argmax_break_ties_to_the_first_id() {
        let tokenizer = tokenizers::Tokenizer::from_bytes(
            br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1},"unk_token":"a"}}"#,
        )
        .unwrap();
        assert_eq!(decode_tokens(&tokenizer, &[0]).unwrap(), "a");
        assert_eq!(argmax(&[1.0, 1.0, 0.5]).unwrap(), 0);
        assert_eq!(argmax(&[0.0, 2.0, 1.0]).unwrap(), 1);
        assert!(argmax(&[0.0, f32::NAN, 1.0]).is_err());
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn greedy_decode_stops_on_eos_and_at_max_tokens() {
        let mut calls = 0usize;
        let mut eos_logits = |_ids: &[u32]| {
            calls += 1;
            let mut logits = vec![0.0f32; 8];
            logits[if calls == 1 { 1 } else { 3 }] = 1.0;
            Ok(logits)
        };
        assert_eq!(
            greedy_from_logits(&mut eos_logits, &[9], 3, 8).unwrap(),
            [1]
        );
        assert_eq!(calls, 2);

        let mut flat_logits = |_ids: &[u32]| Ok(vec![0.0f32; 8]);
        assert_eq!(
            greedy_from_logits(&mut flat_logits, &[9], 3, 2).unwrap(),
            [0, 0]
        );
    }

    #[test]
    fn chunker_matches_the_upstream_energy_window_range() {
        let samples = vec![1.0f32; 5 * 16_000];
        let mut samples = samples;
        samples[5 * 16_000 - 3200..5 * 16_000 - 1600].fill(0.0);
        assert_eq!(
            find_split_point_energy(&samples, 0, 5 * 16_000, 1600),
            76_800
        );
        samples[5 * 16_000 - 1600..].fill(0.0);
        assert_eq!(
            find_split_point_energy(&samples, 0, 5 * 16_000, 1600),
            76_800
        );
    }

    #[test]
    #[ignore = "set COHERE_ASR_V2_GGUF and COHERE_ASR_V2_WAV to run the released checkpoint"]
    fn real_gguf_transcript_matches_the_reference() {
        let (Ok(gguf), Ok(wav_path)) = (
            std::env::var("COHERE_ASR_V2_GGUF"),
            std::env::var("COHERE_ASR_V2_WAV"),
        ) else {
            return;
        };
        let source: Arc<dyn TensorSource> = Arc::from(
            crate::format::ggufrs::open_model_source(
                std::path::Path::new(&gguf),
                crate::format::ggufrs::ComponentRole::Llm,
            )
            .unwrap(),
        );
        let model =
            Model::from_source(source, Arc::new(ComputePool::new(4)), ComputePolicy::Cpu).unwrap();
        let wav = std::fs::read(wav_path).unwrap();
        let result = model
            .transcribe_wav(
                &wav,
                &TranscribeOptions {
                    language: Some("en".into()),
                    transcript_mode: "verbatim".into(),
                    max_tokens: Some(64),
                    timestamps: false,
                },
            )
            .unwrap();
        assert_eq!(result.prompt_ids, [13_764, 7, 4, 5, 221, 62]);
        assert_eq!(
            result.token_ids,
            [
                10994, 3924, 8538, 527, 693, 2799, 6626, 775, 936, 2386, 1690, 548, 10343, 1982,
                13888, 556, 4952, 1104, 574, 527, 736, 13822, 13793, 1915, 2137, 2714, 1792, 829,
                1227, 546, 11055, 929, 13769, 10523, 13785,
            ]
        );
        assert_eq!(
            result.text,
            "Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult pornography."
        );
    }
}
