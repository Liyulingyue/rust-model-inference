//! Fun-ASR-Nano: SenseVoice SAN-M encoder + Qwen3 LLM for speech recognition.
//!
//! Pipeline: WAV (16 kHz mono) → kaldi 80-mel fbank + LFR(7/6) →
//! SAN-M encoder (50+20 layers) → adaptor (512→1024) →
//! low-frame-rate truncation → [prefix tokens | audio embeds | suffix tokens]
//! → Qwen3 LLM → transcription.
//!
//! Reference: FunASR llama.cpp runtime (runtime-llamacpp-v0.2.6).

mod bundled;
pub mod config;
pub mod encoder;
pub mod fbank;
pub mod model;
pub mod paraformer;
pub mod sensevoice;
pub mod vad;

pub use bundled::{bundled_sources, is_bundled_funasr, BUNDLED_ARCH};
pub use config::FunAsrConfig;
pub use encoder::FunAsrEncoder;
pub use model::{format_srt_entry, is_funasr_encoder, linear_resample, transcribe_segment};
pub use vad::{is_fsmn_vad, FsmnVad, VadSegment};

/// GGUF architecture string for the Fun-ASR-Nano encoder.
pub const ENCODER_ARCH: &str = "funasr-sensevoice-encoder";
