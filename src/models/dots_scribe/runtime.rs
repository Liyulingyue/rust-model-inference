//! The dots.scribe-mini runtime: the prompt protocol, the audio, the answer.
//!
//! The route is the shared Qwen3-ASR one -- the same audio tower, the same
//! text trunk -- with the dots.scribe protocol on top: the TM2S time
//! markers inside the audio span, the Chinese prompts, and a JSON answer
//! instead of a plain transcript.

use std::sync::Arc;

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::qwen3::asr::mel_encoder::Qwen3AudioModel;
use crate::models::qwen3::{Qwen3GenerateOptions, Qwen3Generation, Qwen3Input, Qwen3Model};
use crate::ops::audio::frontend::{decode_pcm16_wav, log_mel_windows};
use crate::ops::audio::transformer::checked_product;

use super::grammar::JsonGrammar;
use super::guard::{GuardTokens, TextGuard};
use super::prompt;
use super::schema::{self, ScribeTranscript};

/// The upstream's stop tokens (`dots.scribe.mini.STOP_IDS`).
const STOP_IDS: [u32; 2] = [151643, 151645];

/// The upstream's default output budget.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 22_000;

/// The options for one transcription.
#[derive(Debug, Clone)]
pub struct ScribeOptions {
    pub max_new_tokens: usize,
    /// Whether the upstream's anti-repetition guard (`guard::TextGuard`)
    /// runs over the greedy decode.  On by default, as in the upstream.
    pub text_guard: bool,
    /// Whether the answer is held to the upstream's JSON grammar
    /// (`grammar::JsonGrammar`).  On by default, as in the upstream.
    pub json_grammar: bool,
}

impl Default for ScribeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            text_guard: true,
            json_grammar: true,
        }
    }
}

/// The dots.scribe-mini runtime.
pub struct ScribeRuntime {
    decoder: Arc<Qwen3Model>,
    audio: Qwen3AudioModel,
    prefill_batch_size: usize,
}

impl ScribeRuntime {
    pub fn new(
        decoder: Arc<Qwen3Model>,
        audio_source: Arc<dyn TensorSource>,
        prefill_batch_size: usize,
    ) -> Result<Self, String> {
        let audio = Qwen3AudioModel::from_source(audio_source, decoder.pool())
            .map_err(|error| format!("dots.scribe audio tower: {error}"))?;
        #[cfg(feature = "vulkan")]
        audio.enable_device();
        if audio.config().projection != decoder.config().n_embd {
            return Err(format!(
                "dots.scribe audio projection width {} does not match the decoder's {}",
                audio.config().projection,
                decoder.config().n_embd
            ));
        }
        Ok(Self {
            decoder,
            audio,
            prefill_batch_size,
        })
    }

    /// Transcribe one recording.
    pub fn transcribe_wav(
        &self,
        wav: &[u8],
        options: &ScribeOptions,
    ) -> Result<ScribeTranscript, String> {
        if options.max_new_tokens == 0 {
            return Err("dots.scribe needs a positive token budget".to_string());
        }
        let samples =
            decode_pcm16_wav(wav).map_err(|error| format!("dots.scribe WAV: {error:?}"))?;
        let windows =
            log_mel_windows(&samples).map_err(|error| format!("dots.scribe mel: {error:?}"))?;
        let frames = windows.iter().try_fold(0usize, |total, window| {
            total
                .checked_add(window.valid_frames)
                .ok_or_else(|| "dots.scribe frame count overflow".to_string())
        })?;
        let audio = self
            .audio
            .encode(&windows)
            .map_err(|error| format!("dots.scribe audio encode: {error}"))?;

        let (span, slots) = prompt::audio_span(frames)?;
        // The engine's tower keeps every post-convolution position of every
        // chunk, including the ones the upstream masks away: the upstream
        // counts the *valid* positions of the last chunk only
        // (`_post_cnn_length`), and its TM2S layout is defined on that
        // count.  The positions the upstream keeps are the engine's first
        // ones -- same padded input, same convolution -- so the surplus is
        // dropped at the end.
        if slots > audio.tokens {
            return Err(format!(
                "dots.scribe audio slot mismatch: the span holds {slots} slots, the tower produced {}",
                audio.tokens
            ));
        }
        let audio = audio.truncated(slots)?;
        let prompt_text = prompt::chat_prompt(&span);
        let token_ids = self.decoder.tokenizer().encode(
            &prompt_text,
            EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        if let Some(path) = std::env::var_os("RMI_DOTS_SCRIBE_AUDIO_DUMP") {
            let mut bytes = Vec::with_capacity(audio.values.len() * 4);
            for value in &audio.values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(path, bytes)
                .map_err(|error| format!("dots.scribe audio dump: {error}"))?;
        }
        if let Some(path) = std::env::var_os("RMI_DOTS_SCRIBE_PROMPT_DUMP") {
            let mut bytes = Vec::with_capacity(token_ids.len() * 4);
            for token in &token_ids {
                bytes.extend_from_slice(&token.to_le_bytes());
            }
            std::fs::write(path, bytes)
                .map_err(|error| format!("dots.scribe prompt dump: {error}"))?;
        }
        let (positions, pad_rows) = self.build_positions(&token_ids, slots)?;
        let embeddings = self.replace_audio_embeddings(&token_ids, &pad_rows, &audio)?;
        let prompt_tokens = token_ids.len();
        let required = prompt_tokens
            .checked_add(options.max_new_tokens)
            .ok_or_else(|| "dots.scribe context length overflow".to_string())?;
        if required > self.decoder.config().n_ctx {
            return Err(format!(
                "dots.scribe needs {required} tokens; the decoder's context is {}",
                self.decoder.config().n_ctx
            ));
        }

        let input = Qwen3Input {
            token_ids: &token_ids,
            positions: &positions,
            embeddings: Some(&embeddings),
            deepstack_embeddings: None,
        };
        let generate = Qwen3GenerateOptions {
            max_new_tokens: options.max_new_tokens,
            temperature: 0.0,
            prefill_batch_size: self.prefill_batch_size,
        };
        let generation = if options.text_guard || options.json_grammar {
            self.generate_constrained(input, generate, required, options)?
        } else {
            self.decoder
                .generate_asr(input, generate, 1.0)
                .map_err(|error| explain_decode_error(&error, required))?
        };

        let text = truncate_at_stop(
            self.decoder.tokenizer(),
            &generation.token_ids,
            &generation.text,
        );
        Ok(schema::parse(&text))
    }

    /// The greedy decode under the upstream's two decoding constraints, in
    /// the upstream's order: the anti-repetition guard adjusts the logits
    /// (`guard`), then the JSON grammar hides the tokens that would take
    /// the answer out of its schema (`grammar`).  Either can be off.
    ///
    /// `RMI_DOTS_SCRIBE_GUARD_LOG` and `RMI_DOTS_SCRIBE_GRAMMAR_LOG` name
    /// files that receive one line per firing: the guard's penalty, and
    /// the token the grammar took away from the greedy pick.
    fn generate_constrained(
        &self,
        input: Qwen3Input<'_>,
        options: Qwen3GenerateOptions,
        required: usize,
        settings: &ScribeOptions,
    ) -> Result<Qwen3Generation, String> {
        let tokenizer = self.decoder.tokenizer();
        let mut guard = match settings.text_guard {
            true => Some(TextGuard::new(GuardTokens::from_tokenizer(tokenizer)?)),
            false => None,
        };
        let mut grammar = settings
            .json_grammar
            .then(|| JsonGrammar::new(tokenizer, STOP_IDS));
        let guard_log = std::env::var_os("RMI_DOTS_SCRIBE_GUARD_LOG");
        let grammar_log = std::env::var_os("RMI_DOTS_SCRIBE_GRAMMAR_LOG");
        let mut guard_lines = Vec::new();
        let mut grammar_lines = Vec::new();
        let generation = self
            .decoder
            .generate_asr_with_processor(input, options, 1.0, &mut |logits, generated| {
                if let Some(guard) = guard.as_mut() {
                    let without = greedy_pick(logits);
                    let penalties =
                        guard.apply(logits, generated, &|token| tokenizer.decode(&[token], true));
                    if guard_log.is_some() {
                        let with = greedy_pick(logits);
                        for (token, penalty) in &penalties {
                            let piece = tokenizer.decode(&[*token], false);
                            guard_lines.push(format!(
                                "{}\t{}\t{}\t{token}\t{penalty}\t{piece}\n",
                                generated.len(),
                                without.map_or_else(|| "-".to_string(), |token| token.to_string()),
                                with.map_or_else(|| "-".to_string(), |token| token.to_string()),
                            ));
                        }
                    }
                }
                if let Some(grammar) = grammar.as_mut() {
                    if let Some(&token) = generated.last() {
                        grammar.advance(token);
                    }
                    let moved = grammar.apply(logits);
                    if let (true, Some((blocked, chosen))) = (grammar_log.is_some(), moved) {
                        grammar_lines.push(format!(
                            "{}\t{blocked}\t{chosen}\t{}\t{}\n",
                            generated.len(),
                            tokenizer.decode(&[blocked], false),
                            tokenizer.decode(&[chosen], false),
                        ));
                    }
                }
            })
            .map_err(|error| explain_decode_error(&error, required))?;
        if let Some(path) = guard_log {
            std::fs::write(&path, guard_lines.concat())
                .map_err(|error| format!("dots.scribe guard log: {error}"))?;
        }
        if let Some(path) = grammar_log {
            std::fs::write(&path, grammar_lines.concat())
                .map_err(|error| format!("dots.scribe grammar log: {error}"))?;
        }
        Ok(generation)
    }

    /// The prompt's positions, and the rows the audio embeddings go into.
    ///
    /// The audio slots sit between the TM2S markers, so they are not
    /// contiguous: the markers are ordinary text tokens and keep the text
    /// positions, the slots keep the audio ones.
    fn build_positions(
        &self,
        token_ids: &[u32],
        slots: usize,
    ) -> Result<(Vec<[usize; 4]>, Vec<usize>), String> {
        let audio_pad = self
            .decoder
            .tokenizer()
            .special_token_id("audio_pad")
            .ok_or_else(|| "the tokenizer is missing the audio_pad token".to_string())?;
        let mut positions = Vec::with_capacity(token_ids.len());
        let mut pad_rows = Vec::with_capacity(slots);
        for (index, &token) in token_ids.iter().enumerate() {
            if token == audio_pad {
                pad_rows.push(index);
                positions.push([index; 4]);
            } else {
                positions.push([index, index, index, 0]);
            }
        }
        if pad_rows.len() != slots {
            return Err(format!(
                "dots.scribe prompt holds {} audio slots, expected {slots}",
                pad_rows.len()
            ));
        }
        Ok((positions, pad_rows))
    }

    /// Put the audio tower's rows into the prompt's audio slots.
    fn replace_audio_embeddings(
        &self,
        token_ids: &[u32],
        pad_rows: &[usize],
        audio: &crate::models::qwen3::asr::mel_encoder::AudioEmbeddings,
    ) -> Result<Vec<f32>, String> {
        let dim = self.decoder.config().n_embd;
        let expected = checked_product("dots.scribe audio values", audio.tokens, dim)?;
        if audio.dim != dim
            || audio.values.len() != expected
            || audio.values.iter().any(|value| !value.is_finite())
        {
            return Err("dots.scribe audio embeddings are invalid".to_string());
        }
        let mut embeddings = self
            .decoder
            .embed_tokens(token_ids)
            .map_err(|error| format!("dots.scribe embeddings: {error}"))?;
        for (audio_row, &prompt_row) in pad_rows.iter().enumerate() {
            let source_start = checked_product("dots.scribe audio offset", audio_row, dim)?;
            let source_end = source_start + dim;
            let destination_start = checked_product("dots.scribe prompt offset", prompt_row, dim)?;
            let destination_end = destination_start + dim;
            let source = audio
                .values
                .get(source_start..source_end)
                .ok_or_else(|| "dots.scribe audio range".to_string())?;
            let destination = embeddings
                .get_mut(destination_start..destination_end)
                .ok_or_else(|| "dots.scribe prompt range".to_string())?;
            destination.copy_from_slice(source);
        }
        Ok(embeddings)
    }
}

/// The token the greedy pick takes from these logits -- the sampler's own
/// argmax, so the guard log's two columns are the picks the decode loop
/// would have made with and without the guard.
fn greedy_pick(logits: &[f32]) -> Option<u32> {
    (!logits.is_empty()).then(|| crate::ops::sampling::argmax(logits) as u32)
}

/// Cut the answer at the upstream's second stop token.
///
/// The engine stops at the tokenizer's end-of-turn token; the upstream also
/// stops at `<|endoftext|>`, so an answer that carries that token is cut
/// here instead.
fn truncate_at_stop(tokenizer: &BPETokenizer, token_ids: &[u32], text: &str) -> String {
    let Some(position) = token_ids.iter().position(|&token| token == STOP_IDS[0]) else {
        return text.to_string();
    };
    let kept = tokenizer.decode(&token_ids[..position], false);
    if kept.trim().is_empty() {
        return text.to_string();
    }
    kept
}

/// The decode error, with the knob that moves it when the device is what
/// refused.
///
/// The device's decoder keeps what it can in one arena, and the arena grows
/// with the *capacity* -- the prompt plus the output budget.  The F16 KV
/// cache now lives outside that arena (one buffer per layer, COMPLETED_NOTES
/// §3.27), so
/// what is left in it grows with the capacity is the attention's scores;
/// the F32 KV cache is still in the arena.  Either way a long budget can
/// outgrow the card's `maxStorageBufferRange`, and the shared layer then
/// says so in terms of bytes.  The one number that actually moves the
/// failure is the token count, so the route says which one it is.
pub(crate) fn explain_decode_error(error: &str, required: usize) -> String {
    if error.contains("max_storage_buffer_range") {
        format!(
            "dots.scribe decode: {error} -- the device's Vulkan arena must hold room for \
             {required} tokens (the prompt plus the output budget); \
             lower the output budget (--max-tokens)"
        )
    } else {
        format!("dots.scribe decode: {error}")
    }
}
