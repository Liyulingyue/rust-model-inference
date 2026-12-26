//! `dots.scribe-mini`: speaker-attributed transcription.
//!
//! `dots-studio/dots.scribe-mini` is a `Qwen/Qwen3-ASR-1.7B` fine-tune for
//! multi-speaker transcription: the answer is a JSON object with a
//! `speaker_count` and a list of segments, each with a speaker label, a
//! start and an end time, and the text.
//!
//! It shares the Qwen3-ASR machinery with the 0.6B member of the family
//! (`crate::models::qwen3::asr`): the same audio tower, the same text
//! trunk.  What is its own is the **protocol**:
//!
//! * the prompts (`prompt`), the upstream's Chinese ones, byte for byte;
//! * the **TM2S** time markers -- the plain text of every even second,
//!   interleaved with the audio slots (`prompt::audio_span`);
//! * the answer's schema and its repair rules (`schema`).
//!
//! The upstream also constrains the *decoding*.  Its anti-repetition
//! guard is ported (`guard`, on by default); its XGrammar JSON schema has
//! no counterpart in the engine.  See `docs/develop/DOTS_SCRIBE.md` for
//! what that costs and `docs/develop/TODO.md` for the entry that tracks
//! it.

pub(crate) mod guard;
pub mod prompt;
pub mod runtime;
pub mod schema;

#[cfg(test)]
mod tests;
