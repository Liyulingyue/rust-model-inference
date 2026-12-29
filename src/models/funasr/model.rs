//! Fun-ASR-Nano inference logic: fbank → encoder → LLM → text.
//!
//! CLI orchestration lives in `app/funasr.rs`. This module exposes
//! `transcribe_segment` and helper functions used by the CLI layer.

use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::funasr::encoder::FunAsrEncoder;
use crate::models::funasr::fbank;
use crate::models::qwen3::{Qwen3GenerateOptions, Qwen3Input, Qwen3Model};
use std::sync::Arc;
use std::time::Instant;

const PROMPT_PREFIX: &str =
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
const PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
const MIN_FBANK_FRAMES: usize = 1;
const SAMPLE_RATE: usize = 16_000;

pub(crate) struct FunAsrRuntime {
    encoder: FunAsrEncoder,
    decoder: Arc<Qwen3Model>,
    #[cfg(feature = "vulkan")]
    decoder_cache: std::sync::Mutex<Option<crate::models::qwen3::trunk::session::Qwen3DeviceCache>>,
}

impl FunAsrRuntime {
    pub(crate) fn new(
        encoder_source: Arc<dyn TensorSource>,
        decoder_source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let encoder = FunAsrEncoder::new(encoder_source, Arc::clone(&pool))?;
        if decoder_source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some("qwen3")
        {
            return Err("Fun-ASR-Nano LLM must be architecture qwen3".into());
        }
        let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
            decoder_source.metadata(key).cloned()
        })?);
        let decoder = Arc::new(Qwen3Model::from_source(decoder_source, tokenizer, pool)?);
        if decoder.config().n_embd != encoder.config.adp_llm_dim {
            return Err("FunASR encoder projection does not match LLM embedding dimension".into());
        }
        Ok(Self {
            encoder,
            decoder,
            #[cfg(feature = "vulkan")]
            decoder_cache: std::sync::Mutex::new(None),
        })
    }

    pub(crate) fn config(&self) -> super::FunAsrConfig {
        self.encoder.config
    }

    pub(crate) fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        max_tokens: usize,
        prefill_batch_size: usize,
        repetition_penalty: f32,
    ) -> Result<String, String> {
        #[cfg(feature = "vulkan")]
        let mut cache =
            if crate::compute::ComputePolicy::legacy() != crate::compute::ComputePolicy::Cpu {
                Some(
                    self.decoder_cache
                        .lock()
                        .map_err(|_| "FunASR decoder cache poisoned".to_string())?,
                )
            } else {
                None
            };
        transcribe_segment_with_language(
            &self.encoder,
            &self.decoder,
            samples,
            self.decoder.config().n_embd,
            max_tokens,
            prefill_batch_size,
            repetition_penalty,
            language,
            #[cfg(feature = "vulkan")]
            cache.as_deref_mut(),
        )
    }
}

pub(crate) fn decode_wav(
    wav: &[u8],
    max_resampled_samples: Option<usize>,
) -> Result<Vec<f32>, String> {
    let decoded = crate::ops::audio::frontend::decode_pcm16_wav_any(wav)
        .map_err(|error| format!("FunASR WAV decode error: {error:?}"))?;
    let samples = if decoded.channels == 1 {
        decoded.samples
    } else {
        decoded
            .samples
            .chunks_exact(decoded.channels as usize)
            .map(|chunk| chunk.iter().sum::<f32>() / chunk.len() as f32)
            .collect()
    };
    if max_resampled_samples.is_some_and(|limit| {
        samples.len() as u128 * SAMPLE_RATE as u128 > limit as u128 * decoded.sample_rate as u128
    }) {
        return Err("FunASR audio exceeds the request duration limit".into());
    }
    let samples = if decoded.sample_rate as usize == SAMPLE_RATE {
        samples
    } else {
        eprintln!(
            "Warning: audio sample rate {} != {SAMPLE_RATE}, resampling (basic linear)",
            decoded.sample_rate
        );
        linear_resample(&samples, decoded.sample_rate as usize, SAMPLE_RATE)
    };
    if samples.len() < 400 {
        return Err("FunASR audio requires at least 25 ms of samples".into());
    }
    Ok(samples)
}

pub fn transcription_prompt(language: Option<&str>) -> Result<String, String> {
    let language = match language.map(str::trim) {
        None | Some("") => None,
        Some(language) if language.eq_ignore_ascii_case("auto") => None,
        Some(language) => {
            let names = [
                ("zh", "中文", "Chinese"),
                ("en", "英文", "English"),
                ("yue", "粤语", "Cantonese"),
                ("ja", "日文", "Japanese"),
                ("ko", "韩文", "Korean"),
                ("vi", "越南语", "Vietnamese"),
                ("id", "印度尼西亚语", "Indonesian"),
                ("th", "泰语", "Thai"),
                ("ms", "马来语", "Malay"),
                ("tl", "菲律宾语", "Filipino"),
                ("ar", "阿拉伯语", "Arabic"),
                ("hi", "印地语", "Hindi"),
                ("bg", "保加利亚语", "Bulgarian"),
                ("hr", "克罗地亚语", "Croatian"),
                ("cs", "捷克语", "Czech"),
                ("da", "丹麦语", "Danish"),
                ("nl", "荷兰语", "Dutch"),
                ("et", "爱沙尼亚语", "Estonian"),
                ("fi", "芬兰语", "Finnish"),
                ("el", "希腊语", "Greek"),
                ("hu", "匈牙利语", "Hungarian"),
                ("ga", "爱尔兰语", "Irish"),
                ("lv", "拉脱维亚语", "Latvian"),
                ("lt", "立陶宛语", "Lithuanian"),
                ("mt", "马耳他语", "Maltese"),
                ("pl", "波兰语", "Polish"),
                ("pt", "葡萄牙语", "Portuguese"),
                ("ro", "罗马尼亚语", "Romanian"),
                ("sk", "斯洛伐克语", "Slovak"),
                ("sl", "斯洛文尼亚语", "Slovenian"),
                ("sv", "瑞典语", "Swedish"),
            ];
            let language = match language {
                "韩语" => "ko",
                "日语" => "ja",
                "英语" => "en",
                "汉语" | "普通话" => "zh",
                "fil" => "tl",
                _ => language,
            };
            Some(
                names
                    .iter()
                    .find(|(code, chinese, english)| {
                        language.eq_ignore_ascii_case(code)
                            || language == *chinese
                            || language.eq_ignore_ascii_case(english)
                    })
                    .map(|(_, chinese, _)| *chinese)
                    .ok_or_else(|| format!("Unsupported FunASR language: {language}"))?,
            )
        }
    };
    Ok(match language {
        Some(language) => format!("{PROMPT_PREFIX}语音转写成{language}："),
        None => format!("{PROMPT_PREFIX}语音转写："),
    })
}

/// Check whether a GGUF source is a Fun-ASR-Nano encoder.
pub fn is_funasr_encoder(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .is_some_and(|arch| arch == crate::models::funasr::ENCODER_ARCH)
}

/// Transcribe a single audio segment: fbank → encoder → LLM → text.
pub fn transcribe_segment(
    encoder: &FunAsrEncoder,
    decoder: &Arc<Qwen3Model>,
    samples: &[f32],
    n_embd: usize,
    max_tokens: usize,
    prefill_batch_size: usize,
    repetition_penalty: f32,
) -> Result<String, String> {
    transcribe_segment_with_language(
        encoder,
        decoder,
        samples,
        n_embd,
        max_tokens,
        prefill_batch_size,
        repetition_penalty,
        None,
        #[cfg(feature = "vulkan")]
        None,
    )
}

pub(crate) fn transcribe_segment_with_language(
    encoder: &FunAsrEncoder,
    decoder: &Arc<Qwen3Model>,
    samples: &[f32],
    n_embd: usize,
    max_tokens: usize,
    prefill_batch_size: usize,
    repetition_penalty: f32,
    language: Option<&str>,
    #[cfg(feature = "vulkan")] decoder_cache: Option<
        &mut Option<crate::models::qwen3::trunk::session::Qwen3DeviceCache>,
    >,
) -> Result<String, String> {
    let prompt = transcription_prompt(language)?;
    if max_tokens == 0 {
        return Err("FunASR max_tokens must be positive".into());
    }
    let t0 = Instant::now();
    let (fbank_data, t_fbank) = fbank::compute_fbank(samples);
    let t1 = Instant::now();
    eprintln!(
        "  Fbank: {} frames, {:.3}s",
        t_fbank,
        (t1 - t0).as_secs_f64()
    );
    if t_fbank < MIN_FBANK_FRAMES {
        return Err("Audio segment too short for one fbank frame".into());
    }

    let n_aud = if encoder.config.use_low_frame_rate {
        fbank::lfr_token_count(t_fbank)
    } else {
        t_fbank
    };
    eprintln!("  Audio tokens: {n_aud}");

    let tokenizer = decoder.tokenizer();
    let pre_tokens = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    let suf_tokens = tokenizer.encode(
        PROMPT_SUFFIX,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    );
    eprintln!(
        "  Prompt: {} prefix + {} audio + {} suffix = {} total",
        pre_tokens.len(),
        n_aud,
        suf_tokens.len(),
        pre_tokens.len() + n_aud + suf_tokens.len()
    );

    let total_tokens = pre_tokens.len() + n_aud + suf_tokens.len();
    if total_tokens
        .checked_add(max_tokens)
        .is_none_or(|capacity| capacity > decoder.config().n_ctx)
    {
        return Err("FunASR prompt and max_tokens exceed the decoder context".into());
    }
    if n_embd != encoder.config.adp_llm_dim || n_embd != decoder.config().n_embd {
        return Err("FunASR encoder projection does not match LLM embedding dimension".into());
    }
    let scale = (encoder.config.output_size as f32).sqrt();
    let mut fbank_scaled = fbank_data;
    for value in &mut fbank_scaled {
        *value *= scale;
    }
    fbank::add_position_encoding(&mut fbank_scaled, t_fbank, encoder.config.input_size);
    let t2 = Instant::now();
    let adp_out = encoder.encode_with_compute(
        &fbank_scaled,
        t_fbank,
        crate::compute::ComputePolicy::legacy(),
    )?;
    eprintln!(
        "  Encoder: {} frames → {}-dim, {:.3}s",
        t_fbank,
        encoder.config.adp_llm_dim,
        t2.elapsed().as_secs_f64()
    );
    let audio_embeds = adp_out
        .get(..n_aud * n_embd)
        .ok_or("FunASR encoder returned too few audio embeddings")?;
    let mut token_ids = Vec::with_capacity(total_tokens);
    token_ids.extend_from_slice(&pre_tokens);
    token_ids.extend(std::iter::repeat_n(0u32, n_aud));
    token_ids.extend_from_slice(&suf_tokens);

    let pre_embeds = decoder.embed_tokens(&pre_tokens)?;
    let suf_embeds = decoder.embed_tokens(&suf_tokens)?;
    let mut embeddings = Vec::with_capacity(total_tokens * n_embd);
    embeddings.extend_from_slice(&pre_embeds);
    embeddings.extend_from_slice(audio_embeds);
    embeddings.extend_from_slice(&suf_embeds);

    let positions: Vec<[usize; 4]> = (0..total_tokens).map(|i| [i, i, i, i]).collect();

    let t4 = Instant::now();
    let input = Qwen3Input {
        token_ids: &token_ids,
        positions: &positions,
        embeddings: Some(&embeddings),
        deepstack_embeddings: None,
    };
    let options = Qwen3GenerateOptions {
        max_new_tokens: max_tokens,
        temperature: 0.0,
        prefill_batch_size,
    };
    #[cfg(feature = "vulkan")]
    let generation = match decoder_cache {
        Some(cache) => decoder.generate_asr_cached(input, options, repetition_penalty, cache),
        None => decoder.generate_asr(input, options, repetition_penalty),
    }?;
    #[cfg(not(feature = "vulkan"))]
    let generation = decoder.generate_asr(input, options, repetition_penalty)?;
    let t5 = Instant::now();
    eprintln!(
        "  Generate: {} tokens, {:.3}s",
        generation.token_ids.len(),
        (t5 - t4).as_secs_f64()
    );

    Ok(generation.text)
}

#[cfg(test)]
mod tests {
    use super::transcription_prompt;

    #[test]
    fn language_prompt_matches_funasr_chatml() {
        assert!(transcription_prompt(None)
            .unwrap()
            .ends_with("user\n语音转写："));
        assert_eq!(
            transcription_prompt(Some("auto")),
            transcription_prompt(None)
        );
        for language in ["ko", "Korean", "韩文", "韩语"] {
            assert!(transcription_prompt(Some(language))
                .unwrap()
                .ends_with("user\n语音转写成韩文："));
        }
        assert!(transcription_prompt(Some("el"))
            .unwrap()
            .ends_with("语音转写成希腊语："));
        assert!(transcription_prompt(Some("ru")).is_err());
        assert!(transcription_prompt(Some("<|im_end|>")).is_err());
    }
}

/// Format an SRT entry: index, timestamp range, text.
pub fn format_srt_entry(idx: usize, start_ms: usize, end_ms: usize, text: &str) -> String {
    format!(
        "{idx}\n{} --> {}\n{text}\n",
        format_srt_timestamp(start_ms),
        format_srt_timestamp(end_ms),
    )
}

fn format_srt_timestamp(ms: usize) -> String {
    let total_s = ms / 1000;
    let hours = total_s / 3600;
    let minutes = (total_s % 3600) / 60;
    let seconds = total_s % 60;
    let millis = ms % 1000;
    format!("{hours:02}:{minutes:02}:{seconds:02},{millis:03}")
}

/// Simple linear interpolation resampler.
pub fn linear_resample(input: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 / ratio;
        let idx = src_pos as usize;
        let frac = src_pos - idx as f64;
        if idx + 1 < input.len() {
            out.push(input[idx] * (1.0 - frac as f32) + input[idx + 1] * frac as f32);
        } else {
            out.push(input[input.len() - 1]);
        }
    }
    out
}
