use crate::core::prefill::checked_prefill_batch_size;
use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::format::ggufrs::{ComponentRole, GgufrsFile};
use crate::models::qwen3::asr::mel_encoder::{
    validate_qwen3a_source, AudioEmbeddings, Qwen3AudioModel,
};
use crate::models::qwen3::{Qwen3GenerateOptions, Qwen3Input, Qwen3Model};
use crate::ops::audio::frontend::{
    decode_pcm16_wav, log_mel_windows, log_mel_windows_trimmed, AsrAudioError,
};
use crate::prompt::{append_qwen_assistant_prefix, append_qwen_message_tokens};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

const LANGUAGES: &[(&str, &str)] = &[
    ("Chinese", "zh"),
    ("English", "en"),
    ("Cantonese", "yue"),
    ("Arabic", "ar"),
    ("German", "de"),
    ("French", "fr"),
    ("Spanish", "es"),
    ("Portuguese", "pt"),
    ("Indonesian", "id"),
    ("Italian", "it"),
    ("Korean", "ko"),
    ("Russian", "ru"),
    ("Thai", "th"),
    ("Vietnamese", "vi"),
    ("Japanese", "ja"),
    ("Turkish", "tr"),
    ("Hindi", "hi"),
    ("Malay", "ms"),
    ("Dutch", "nl"),
    ("Swedish", "sv"),
    ("Danish", "da"),
    ("Finnish", "fi"),
    ("Polish", "pl"),
    ("Czech", "cs"),
    ("Filipino", "fil"),
    ("Persian", "fa"),
    ("Greek", "el"),
    ("Romanian", "ro"),
    ("Hungarian", "hu"),
    ("Macedonian", "mk"),
];

const DETECTED_ONLY_LANGUAGES: &[&str] = &[
    "Anhui",
    "Dongbei",
    "Fujian",
    "Gansu",
    "Guizhou",
    "Hebei",
    "Henan",
    "Hubei",
    "Hunan",
    "Jiangxi",
    "Ningxia",
    "Shandong",
    "Shaanxi",
    "Shanxi",
    "Sichuan",
    "Tianjin",
    "Yunnan",
    "Zhejiang",
    "Cantonese (Hong Kong accent)",
    "Cantonese (Guangdong accent)",
    "Wu language",
    "Minnan language",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrErrorKind {
    UnsupportedAudio,
    Unprocessable,
    Internal,
}

#[derive(Debug)]
pub struct AsrError {
    pub kind: AsrErrorKind,
    pub message: String,
}

impl std::fmt::Display for AsrError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for AsrError {}

#[derive(Debug, Clone)]
pub struct TranscriptionOptions {
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub max_new_tokens: usize,
}

impl Default for TranscriptionOptions {
    fn default() -> Self {
        Self {
            language: None,
            prompt: None,
            max_new_tokens: 256,
        }
    }
}

pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub audio_tokens: usize,
}

pub struct AsrRuntime {
    decoder: Arc<Qwen3Model>,
    audio: Qwen3AudioModel,
    protocol: AsrProtocol,
    prefill_batch_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsrProtocol {
    /// Qwen3-ASR 0.6B: `language X<asr_text>` assistant prefill.
    Qwen3Asr,
    /// Search-ASR / Qwen3-Omni: ChatML audio turn plus a natural-language
    /// instruction; the assistant output is plain text (possibly after a
    /// thinking block).
    Qwen3Omni,
}

impl AsrProtocol {
    /// The mel front end this protocol's upstream uses.
    ///
    /// The two protocols feed **different** feature extractors, so the front
    /// end is part of the protocol, not a detail of the runtime:
    ///
    /// * `Qwen3Asr` uses the upstream's `Qwen3ASRFeatureExtractor`: the
    ///   waveform is padded to thirty seconds and the STFT runs over that,
    ///   so the frames near the end see **silence** and the frame count is
    ///   `ceil(n / hop)`.  That is `compute_log_mel_asr`, and it is
    ///   bit-identical to the upstream extractor (QWEN3_ASR.md §4.7).
    /// * `Qwen3Omni` uses the Transformers `WhisperFeatureExtractor`: the
    ///   **last** STFT frame is dropped and the floor is `1e-10`.  That is
    ///   `compute_log_mel_trimmed`.
    ///
    /// Sharing one front end between them changes the numbers of whichever
    /// model does not own it: the two differ in the last mel frame
    /// (measured 3.7e-1 to 1.4 in the normalized scale) and, for the audio
    /// lengths whose sample count is not a multiple of the hop, in the
    /// **number of audio tokens** -- which changes the prompt length.
    fn mel_windows(
        &self,
        samples: &[f32],
    ) -> Result<Vec<crate::ops::audio::frontend::MelWindow>, AsrAudioError> {
        match self {
            Self::Qwen3Asr => log_mel_windows(samples),
            Self::Qwen3Omni => log_mel_windows_trimmed(samples),
        }
    }
}

impl AsrProtocol {
    fn detect(decoder: &Qwen3Model, audio_source: &dyn TensorSource) -> Result<Self, AsrError> {
        match decoder.config().architecture.as_str() {
            "qwen3vl" | "qwen3" => Ok(Self::Qwen3Asr),
            "qwen3vlmoe" => {
                if decoder.config().n_deepstack_layers != 0 {
                    return Err(internal(format!(
                        "Search-ASR requires qwen3vlmoe with n_deepstack_layers=0, got {}",
                        decoder.config().n_deepstack_layers
                    )));
                }
                match audio_source.metadata("clip.has_vision_encoder") {
                    None | Some(MetaValue::Bool(false)) => {}
                    Some(MetaValue::Bool(true)) => {
                        return Err(internal(
                            "Search-ASR requires an audio-only qwen3a mmproj; \
                             a full Qwen3-Omni vision mmproj is not supported by the ASR entry",
                        ));
                    }
                    Some(_) => {
                        return Err(internal("Invalid clip.has_vision_encoder: expected bool"));
                    }
                }
                Ok(Self::Qwen3Omni)
            }
            arch => Err(internal(format!(
                "ASR does not support decoder architecture {arch:?}; \
                 expected qwen3vl, qwen3, or qwen3vlmoe"
            ))),
        }
    }
}

pub fn open_bundled_audio_source(
    model_path: &Path,
) -> Result<Option<Arc<dyn TensorSource>>, String> {
    let mut file = File::open(model_path)
        .map_err(|error| format!("Failed to open {}: {error}", model_path.display()))?;
    let mut magic = [0; 8];
    file.read_exact(&mut magic)
        .map_err(|error| format!("Failed to read {} magic: {error}", model_path.display()))?;
    if &magic != b"GGUFRS\0\0" {
        return Ok(None);
    }

    let package = GgufrsFile::open(model_path).map_err(|error| error.to_string())?;
    if package.component_id(ComponentRole::Mmproj).is_none() {
        return Ok(None);
    }
    let source = package
        .load_component(ComponentRole::Mmproj)
        .map_err(|error| error.to_string())?;
    match source.metadata("clip.has_audio_encoder") {
        None | Some(MetaValue::Bool(false)) => return Ok(None),
        Some(MetaValue::Bool(true)) => {}
        Some(_) => return Err("Invalid clip.has_audio_encoder: expected bool".into()),
    }
    match source.metadata("clip.audio.projector_type") {
        Some(MetaValue::String(value)) if value == "qwen3a" => {}
        _ => return Err("Invalid clip.audio.projector_type: expected qwen3a".into()),
    }
    validate_qwen3a_source(&source)?;
    Ok(Some(Arc::new(source)))
}

impl AsrRuntime {
    pub fn new(
        decoder: Arc<Qwen3Model>,
        audio_source: Arc<dyn TensorSource>,
        prefill_batch_size: usize,
    ) -> Result<Self, AsrError> {
        let prefill_batch_size =
            checked_prefill_batch_size(Some(prefill_batch_size)).map_err(internal)?;
        let protocol = AsrProtocol::detect(decoder.as_ref(), audio_source.as_ref())?;
        let audio = Qwen3AudioModel::from_source(audio_source, decoder.pool()).map_err(internal)?;
        #[cfg(feature = "vulkan")]
        audio.enable_device();
        if audio.config().projection != decoder.config().n_embd {
            return Err(internal(format!(
                "Audio projection width {} does not match decoder embedding width {}",
                audio.config().projection,
                decoder.config().n_embd
            )));
        }
        Ok(Self {
            decoder,
            audio,
            protocol,
            prefill_batch_size,
        })
    }

    pub fn transcribe_wav(
        &self,
        wav: &[u8],
        options: &TranscriptionOptions,
    ) -> Result<Transcription, AsrError> {
        let forced_language = normalize_language(options.language.as_deref())?;
        if options.max_new_tokens == 0 {
            return Err(unprocessable("max_new_tokens must be greater than zero"));
        }
        if options
            .prompt
            .as_deref()
            .is_some_and(|prompt| self.decoder.tokenizer().contains_special_literal(prompt))
        {
            return Err(unprocessable("Prompt contains a tokenizer control literal"));
        }

        let t0 = std::time::Instant::now();
        let samples = decode_pcm16_wav(wav).map_err(map_audio_error)?;
        let t1 = std::time::Instant::now();
        let windows = self
            .protocol
            .mel_windows(&samples)
            .map_err(map_audio_error)?;
        let t2 = std::time::Instant::now();
        eprintln!(
            "    [asr-timing] audio: {} mel windows for {} samples",
            windows.len(),
            samples.len(),
        );
        let audio = self.audio.encode(&windows).map_err(internal)?;
        let t3 = std::time::Instant::now();
        let prompt = match self.protocol {
            AsrProtocol::Qwen3Asr => build_asr_prompt(
                self.decoder.tokenizer(),
                self.decoder.config().n_ctx,
                audio.tokens,
                options.prompt.as_deref(),
                forced_language,
            )?,
            AsrProtocol::Qwen3Omni => build_omni_asr_prompt(
                self.decoder.tokenizer(),
                self.decoder.config().n_ctx,
                audio.tokens,
                options.prompt.as_deref(),
                forced_language,
            )?,
        };
        validate_generation_context(
            prompt.token_ids.len(),
            options.max_new_tokens,
            self.decoder.config().n_ctx,
        )?;
        let embeddings = replace_audio_embeddings(&self.decoder, &prompt, &audio)?;
        let t4 = std::time::Instant::now();
        let generation = self
            .decoder
            .generate_asr(
                Qwen3Input {
                    token_ids: &prompt.token_ids,
                    positions: &prompt.positions,
                    embeddings: Some(&embeddings),
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: options.max_new_tokens,
                    temperature: 0.0,
                    prefill_batch_size: self.prefill_batch_size,
                },
                1.0,
            )
            .map_err(internal)?;
        let t5 = std::time::Instant::now();
        let (text, language) = match self.protocol {
            AsrProtocol::Qwen3Asr => parse_model_output(&generation.text, forced_language)?,
            AsrProtocol::Qwen3Omni => parse_omni_model_output(&generation.text, forced_language)?,
        };
        eprintln!(
            "    [asr-timing] decode_wav={:.3}s mel={:.3}s audio_encode={:.3}s prompt+embed={:.3}s llm_generate={:.3}s (prefill+decode)",
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            (t3 - t2).as_secs_f64(),
            (t4 - t3).as_secs_f64(),
            (t5 - t4).as_secs_f64(),
        );
        Ok(Transcription {
            text,
            language,
            token_ids: generation.token_ids,
            prompt_tokens: generation.prompt_tokens,
            audio_tokens: audio.tokens,
        })
    }
}

fn validate_generation_context(
    prompt_tokens: usize,
    max_new_tokens: usize,
    decoder_context: usize,
) -> Result<(), AsrError> {
    let required = prompt_tokens
        .checked_add(max_new_tokens)
        .ok_or_else(|| unprocessable("ASR context length overflow"))?;
    if required > decoder_context {
        return Err(unprocessable(format!(
            "ASR requires {required} tokens; decoder context is {decoder_context}"
        )));
    }
    Ok(())
}

pub fn normalize_language(value: Option<&str>) -> Result<Option<&'static str>, AsrError> {
    let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    LANGUAGES
        .iter()
        .find(|(name, code)| value.eq_ignore_ascii_case(name) || value.eq_ignore_ascii_case(code))
        .map(|(name, _)| Some(*name))
        .ok_or_else(|| unprocessable(format!("Unsupported ASR language: {value}")))
}

struct AsrPrompt {
    token_ids: Vec<u32>,
    positions: Vec<[usize; 4]>,
}

fn build_asr_prompt(
    tokenizer: &BPETokenizer,
    decoder_context: usize,
    audio_tokens: usize,
    system_prompt: Option<&str>,
    forced_language: Option<&'static str>,
) -> Result<AsrPrompt, AsrError> {
    if audio_tokens >= decoder_context {
        return Err(unprocessable(format!(
            "Audio token count {audio_tokens} must be below decoder context {decoder_context}"
        )));
    }
    let system_prompt = system_prompt.unwrap_or_default();
    if tokenizer.contains_special_literal(system_prompt) {
        return Err(unprocessable(
            "System prompt contains a tokenizer control literal",
        ));
    }

    let pad_len = "<|audio_pad|>"
        .len()
        .checked_mul(audio_tokens)
        .ok_or_else(|| unprocessable("Audio placeholder length overflow"))?;
    let audio_pads = "<|audio_pad|>".repeat(audio_tokens);
    if audio_pads.len() != pad_len {
        return Err(unprocessable("Audio placeholder length mismatch"));
    }
    let assistant_prefill = forced_language
        .map(|name| format!("language {name}<asr_text>"))
        .unwrap_or_default();
    let fixed_len = "<|im_start|>system\n<|im_end|>\n\n<|im_start|>user\n<|audio_start|><|audio_end|><|im_end|>\n<|im_start|>assistant\n".len();
    fixed_len
        .checked_add(system_prompt.len())
        .and_then(|len| len.checked_add(audio_pads.len()))
        .and_then(|len| len.checked_add(assistant_prefill.len()))
        .ok_or_else(|| unprocessable("ASR prompt length overflow"))?;
    let system_text = format!("<|im_start|>system\n{system_prompt}<|im_end|>\n");
    let user_text = format!(
        "\n<|im_start|>user\n<|audio_start|>{}<|audio_end|><|im_end|>\n\
         <|im_start|>assistant\n{}",
        audio_pads, assistant_prefill,
    );

    let semantic = |name| {
        tokenizer
            .special_token_id(name)
            .ok_or_else(|| internal(format!("Tokenizer is missing required {name} token")))
    };
    let im_start = semantic("im_start")?;
    let im_end = semantic("im_end")?;
    let audio_start = semantic("audio_start")?;
    let audio_pad = semantic("audio_pad")?;
    let audio_end = semantic("audio_end")?;
    let asr_text = semantic("asr_text")?;
    let encode_options = EncodeOptions {
        add_special: false,
        parse_special: true,
    };
    let mut token_ids = tokenizer.encode(&system_text, encode_options);
    token_ids.extend(tokenizer.encode(&user_text, encode_options));
    let count = |token| {
        token_ids
            .iter()
            .filter(|&&candidate| candidate == token)
            .count()
    };
    let start = token_ids.iter().position(|&token| token == audio_start);
    let end = token_ids.iter().position(|&token| token == audio_end);
    if count(im_start) != 3
        || count(im_end) != 2
        || count(audio_start) != 1
        || count(audio_end) != 1
        || count(audio_pad) != audio_tokens
        || count(asr_text) != usize::from(forced_language.is_some())
        || !matches!((start, end), (Some(start), Some(end)) if start < end
            && token_ids[start + 1..end].iter().all(|&token| token == audio_pad)
            && end - start - 1 == audio_tokens)
    {
        return Err(internal("Tokenizer violated the ASR prompt protocol"));
    }
    if token_ids.is_empty() || token_ids.len() > decoder_context {
        return Err(unprocessable("ASR prompt exceeds decoder context"));
    }
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(token_ids.len())
        .map_err(|_| unprocessable("ASR position allocation failed"))?;
    positions.extend((0..token_ids.len()).map(|index| {
        if matches!((start, end), (Some(start), Some(end)) if start < index && index < end) {
            [index; 4]
        } else {
            [index, index, index, 0]
        }
    }));
    Ok(AsrPrompt {
        token_ids,
        positions,
    })
}

fn build_omni_asr_prompt(
    tokenizer: &BPETokenizer,
    decoder_context: usize,
    audio_tokens: usize,
    instruction: Option<&str>,
    forced_language: Option<&'static str>,
) -> Result<AsrPrompt, AsrError> {
    if audio_tokens == 0 || audio_tokens >= decoder_context {
        return Err(unprocessable(format!(
            "Audio token count {audio_tokens} must be in 1..{decoder_context}"
        )));
    }
    let instruction = instruction
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_omni_instruction(forced_language));
    if tokenizer.contains_special_literal(&instruction) {
        return Err(unprocessable(
            "Instruction contains a tokenizer control literal",
        ));
    }

    let semantic = |name| {
        tokenizer
            .special_token_id(name)
            .ok_or_else(|| internal(format!("Tokenizer is missing required {name} token")))
    };
    let im_start = semantic("im_start")?;
    let im_end = semantic("im_end")?;
    let audio_start = semantic("audio_start")?;
    let audio_pad = semantic("audio_pad")?;
    let audio_end = semantic("audio_end")?;

    let mut content = Vec::new();
    content
        .try_reserve_exact(audio_tokens.saturating_add(2))
        .map_err(|_| unprocessable("Audio placeholder allocation failed"))?;
    content.push(audio_start);
    content.extend(std::iter::repeat_n(audio_pad, audio_tokens));
    content.push(audio_end);
    content.extend(tokenizer.encode(
        &instruction,
        EncodeOptions {
            add_special: false,
            parse_special: false,
        },
    ));

    let mut token_ids = Vec::new();
    append_qwen_message_tokens(&mut token_ids, tokenizer, "user", &content).map_err(internal)?;
    append_qwen_assistant_prefix(&mut token_ids, tokenizer, true).map_err(internal)?;
    let count = |token| {
        token_ids
            .iter()
            .filter(|&&candidate| candidate == token)
            .count()
    };
    let start = token_ids.iter().position(|&token| token == audio_start);
    let end = token_ids.iter().position(|&token| token == audio_end);
    if count(im_start) != 2
        || count(im_end) != 1
        || count(audio_start) != 1
        || count(audio_end) != 1
        || count(audio_pad) != audio_tokens
        || !matches!((start, end), (Some(start), Some(end)) if start < end
            && token_ids[start + 1..end].iter().all(|&token| token == audio_pad)
            && end - start - 1 == audio_tokens)
    {
        return Err(internal(
            "Tokenizer violated the Search-ASR prompt protocol",
        ));
    }
    if token_ids.len() > decoder_context {
        return Err(unprocessable("Search-ASR prompt exceeds decoder context"));
    }
    let positions = (0..token_ids.len())
        .map(|index| [index, index, index, 0])
        .collect();
    Ok(AsrPrompt {
        token_ids,
        positions,
    })
}

fn default_omni_instruction(forced_language: Option<&'static str>) -> String {
    match forced_language {
        Some("Chinese") => "请将这段中文语音转换为纯文本。".to_string(),
        Some(language) => format!("Transcribe the {language} audio into text."),
        None => "Transcribe the audio into text.".to_string(),
    }
}

fn replace_audio_embeddings(
    decoder: &Qwen3Model,
    prompt: &AsrPrompt,
    audio: &AudioEmbeddings,
) -> Result<Vec<f32>, AsrError> {
    let dim = decoder.config().n_embd;
    let expected_audio_values = audio
        .tokens
        .checked_mul(audio.dim)
        .ok_or_else(|| internal("Audio embedding shape overflow"))?;
    if audio.dim != dim
        || audio.values.len() != expected_audio_values
        || audio.values.iter().any(|value| !value.is_finite())
        || prompt.positions.len() != prompt.token_ids.len()
    {
        return Err(internal("Invalid audio embedding protocol"));
    }
    let mut embeddings = decoder.embed_tokens(&prompt.token_ids).map_err(internal)?;
    let audio_pad = decoder
        .tokenizer()
        .special_token_id("audio_pad")
        .ok_or_else(|| internal("Tokenizer is missing required audio_pad token"))?;
    let pad_rows: Vec<usize> = prompt
        .token_ids
        .iter()
        .enumerate()
        .filter_map(|(index, &token)| (token == audio_pad).then_some(index))
        .collect();
    if pad_rows.len() != audio.tokens {
        return Err(internal(format!(
            "Audio pad count {} does not match audio token count {}",
            pad_rows.len(),
            audio.tokens
        )));
    }
    for (audio_row, prompt_row) in pad_rows.into_iter().enumerate() {
        let source_start = audio_row
            .checked_mul(dim)
            .ok_or_else(|| internal("Audio embedding offset overflow"))?;
        let source_end = source_start
            .checked_add(dim)
            .ok_or_else(|| internal("Audio embedding range overflow"))?;
        let destination_start = prompt_row
            .checked_mul(dim)
            .ok_or_else(|| internal("Decoder embedding offset overflow"))?;
        let destination_end = destination_start
            .checked_add(dim)
            .ok_or_else(|| internal("Decoder embedding range overflow"))?;
        let source = audio
            .values
            .get(source_start..source_end)
            .ok_or_else(|| internal("Invalid audio embedding range"))?;
        let destination = embeddings
            .get_mut(destination_start..destination_end)
            .ok_or_else(|| internal("Invalid decoder embedding range"))?;
        destination.copy_from_slice(source);
    }
    Ok(embeddings)
}

fn parse_model_output(
    output: &str,
    forced_language: Option<&'static str>,
) -> Result<(String, Option<String>), AsrError> {
    let output = trim_framing(output);
    if let Some(language) = forced_language {
        return Ok((output.to_string(), Some(language.to_string())));
    }
    let protocol = output
        .strip_prefix("language ")
        .ok_or_else(|| internal("ASR output is missing the language prefix"))?;
    let (language, transcript) = protocol
        .split_once("<asr_text>")
        .ok_or_else(|| internal("ASR output is missing the transcript marker"))?;
    let language = language.trim();
    let transcript = trim_framing(transcript).to_string();
    if language == "None" {
        if transcript.is_empty() {
            return Ok((transcript, None));
        }
        return Err(internal(
            "ASR returned language None with a nonempty transcript",
        ));
    }
    if !LANGUAGES.iter().any(|(name, _)| *name == language)
        && !DETECTED_ONLY_LANGUAGES.contains(&language)
    {
        return Err(internal(format!(
            "ASR returned unknown language: {language}"
        )));
    }
    Ok((transcript, Some(language.to_string())))
}

fn parse_omni_model_output(
    output: &str,
    forced_language: Option<&'static str>,
) -> Result<(String, Option<String>), AsrError> {
    let mut output = trim_framing(output);
    if let Some(rest) = output.strip_prefix("<think>") {
        let end = rest
            .find("</think>")
            .ok_or_else(|| internal("ASR output has an unterminated thinking block"))?;
        output = trim_framing(&rest[end + "</think>".len()..]);
    }
    if output.contains("<think>") || output.contains("</think>") {
        return Err(internal(
            "ASR output contains an unexpected thinking marker",
        ));
    }
    if [
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ]
    .iter()
    .any(|marker| output.contains(marker))
    {
        return Err(internal(
            "Search-ASR requested a web-search tool call; the search tool loop is not implemented",
        ));
    }
    let text = output.trim().to_string();
    Ok((text, forced_language.map(str::to_string)))
}

fn trim_framing(mut output: &str) -> &str {
    output = output.trim();
    loop {
        let trimmed = ["<|im_end|>", "<|endoftext|>"]
            .into_iter()
            .find_map(|marker| output.strip_suffix(marker));
        let Some(trimmed) = trimmed else {
            return output;
        };
        output = trimmed.trim_end();
    }
}

fn map_audio_error(error: AsrAudioError) -> AsrError {
    match error {
        AsrAudioError::Unsupported(message) => AsrError {
            kind: AsrErrorKind::UnsupportedAudio,
            message,
        },
        AsrAudioError::Invalid(message) => AsrError {
            kind: AsrErrorKind::Unprocessable,
            message,
        },
    }
}

fn unprocessable(message: impl Into<String>) -> AsrError {
    AsrError {
        kind: AsrErrorKind::Unprocessable,
        message: message.into(),
    }
}

fn internal(message: impl Into<String>) -> AsrError {
    AsrError {
        kind: AsrErrorKind::Internal,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MetaValue, MetaValueType};
    use std::collections::HashMap;

    fn omni_tokenizer() -> BPETokenizer {
        let plain = [
            "u", "s", "e", "r", "Ċ", "a", "i", "t", "n", "T", "c", "b", "Ġ", "h", "E", "g", "l",
            "o", "d", "x", ".",
        ];
        let special = [
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_pad|>",
            "<|audio_end|>",
            "<think>",
            "</think>",
        ];
        let mut tokens: Vec<String> = plain.iter().map(|token| (*token).to_string()).collect();
        let mut types = vec![1u32; plain.len()];
        tokens.extend(special.iter().map(|token| (*token).to_string()));
        types.extend([3, 3, 3, 3, 3, 4, 4]);
        let metadata: HashMap<String, MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetaValue::Array(
                    MetaValueType::String,
                    tokens.into_iter().map(MetaValue::String).collect(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::Array(
                    MetaValueType::Uint32,
                    types.into_iter().map(MetaValue::Uint32).collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".into(),
                MetaValue::Array(MetaValueType::String, vec![]),
            ),
        ]);
        BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned()).unwrap()
    }

    #[test]
    fn omni_default_instruction_uses_the_official_prompts() {
        assert_eq!(
            default_omni_instruction(Some("Chinese")),
            "请将这段中文语音转换为纯文本。"
        );
        assert_eq!(
            default_omni_instruction(Some("English")),
            "Transcribe the English audio into text."
        );
        assert_eq!(
            default_omni_instruction(None),
            "Transcribe the audio into text."
        );
    }

    /// Each protocol owns its mel front end, and the two are **not** the
    /// same numbers.
    ///
    /// The Qwen3-ASR extractor pads the tail with silence and counts
    /// `ceil(n / hop)` frames; the Whisper extractor the Omni family uses
    /// reflects the tail and drops the last frame.  Sharing one of them
    /// changes the other model's numbers -- and, for the audio lengths whose
    /// sample count is not a multiple of the hop, the **number of audio
    /// tokens**, which changes the prompt length (QWEN3_ASR.md §4.7 records
    /// why the last frame reaches every row).
    ///
    /// The first two assertions are the regression guard: the Qwen3-ASR
    /// protocol must produce **byte-identical** mel windows to the ones
    /// `main` produced, because that is the front end `main` validated
    /// against the upstream (`compute_log_mel_asr`, bit-identical to the
    /// upstream feature extractor, QWEN3_ASR.md §4.7).
    #[test]
    fn each_protocol_uses_its_own_mel_front_end() {
        // A length whose sample count is not a multiple of the hop: the two
        // front ends disagree on the frame count there.
        let samples: Vec<f32> = (0..16500).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();

        let asr = AsrProtocol::Qwen3Asr
            .mel_windows(&samples)
            .expect("the Qwen3-ASR front end");
        let omni = AsrProtocol::Qwen3Omni
            .mel_windows(&samples)
            .expect("the Qwen3-Omni front end");

        // The Qwen3-ASR protocol keeps `main`'s front end, bit for bit.
        let upstream = log_mel_windows(&samples).expect("the upstream ASR front end");
        assert_eq!(asr.len(), upstream.len());
        for (actual, expected) in asr.iter().zip(upstream.iter()) {
            assert_eq!(actual.frames, expected.frames);
            assert_eq!(actual.valid_frames, expected.valid_frames);
            assert_eq!(actual.values, expected.values);
        }

        // The Omni protocol keeps the trimmed one.
        let trimmed = log_mel_windows_trimmed(&samples).expect("the trimmed front end");
        assert_eq!(omni.len(), trimmed.len());
        for (actual, expected) in omni.iter().zip(trimmed.iter()) {
            assert_eq!(actual.frames, expected.frames);
            assert_eq!(actual.valid_frames, expected.valid_frames);
            assert_eq!(actual.values, expected.values);
        }

        // And the two are genuinely different: the frame counts differ for
        // a length whose sample count is not a multiple of the hop
        // (`ceil(n / hop)` against `n / hop + 1` minus the dropped frame).
        let asr_valid: usize = asr.iter().map(|window| window.valid_frames).sum();
        let omni_valid: usize = omni.iter().map(|window| window.valid_frames).sum();
        assert_ne!(
            asr_valid, omni_valid,
            "the two front ends must not agree on the frame count"
        );

        // And the values differ: the last mel frame is where the two
        // padding rules part ways.
        let last = |windows: &[crate::ops::audio::frontend::MelWindow]| {
            let window = windows.last().expect("a mel window");
            let frame = window.valid_frames - 1;
            (0..crate::ops::audio::frontend::MEL_BINS)
                .map(|mel| window.values[mel * window.frames + frame])
                .fold(f32::NEG_INFINITY, f32::max)
        };
        assert_ne!(
            last(&asr),
            last(&omni),
            "the two front ends must not agree on the last mel frame"
        );
    }

    #[test]
    fn omni_prompt_has_one_user_turn_and_exact_audio_placeholders() {
        let tokenizer = omni_tokenizer();
        let prompt = build_omni_asr_prompt(
            &tokenizer,
            128,
            4,
            Some("Transcribe the English audio into text."),
            Some("English"),
        )
        .unwrap();
        let im_start = tokenizer.special_token_id("im_start").unwrap();
        let im_end = tokenizer.special_token_id("im_end").unwrap();
        let audio_start = tokenizer.special_token_id("audio_start").unwrap();
        let audio_pad = tokenizer.special_token_id("audio_pad").unwrap();
        let audio_end = tokenizer.special_token_id("audio_end").unwrap();
        assert_eq!(
            prompt
                .token_ids
                .iter()
                .filter(|&&token| token == im_start)
                .count(),
            2
        );
        assert_eq!(
            prompt
                .token_ids
                .iter()
                .filter(|&&token| token == im_end)
                .count(),
            1
        );
        assert_eq!(
            prompt
                .token_ids
                .iter()
                .filter(|&&token| token == audio_pad)
                .count(),
            4
        );
        assert_eq!(
            prompt
                .token_ids
                .iter()
                .filter(|&&token| token == audio_start)
                .count(),
            1
        );
        assert_eq!(
            prompt
                .token_ids
                .iter()
                .filter(|&&token| token == audio_end)
                .count(),
            1
        );
        let rendered = tokenizer.decode(&prompt.token_ids, true);
        assert!(
            rendered.starts_with("<|im_start|>user\n<|audio_start|><|audio_pad|>"),
            "{rendered}"
        );
        assert!(
            rendered.ends_with("<|im_end|>\n<|im_start|>assistant\n"),
            "{rendered}"
        );
        assert!(!rendered.contains("<|im_start|>system"), "{rendered}");
        assert!(!rendered.contains("<think>"), "{rendered}");
        assert_eq!(
            prompt.positions,
            (0..prompt.token_ids.len())
                .map(|index| [index, index, index, 0])
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn omni_prompt_rejects_special_literals_and_empty_audio() {
        let tokenizer = omni_tokenizer();
        assert!(build_omni_asr_prompt(&tokenizer, 128, 0, None, None).is_err());
        assert!(build_omni_asr_prompt(&tokenizer, 128, 2, Some("<|im_end|>"), None).is_err());
    }

    #[test]
    fn omni_parser_strips_thinking_and_rejects_tool_markers() {
        assert_eq!(
            parse_omni_model_output("<think>plan</think>\n\nhello<|im_end|>", Some("English"))
                .unwrap(),
            ("hello".into(), Some("English".into()))
        );
        assert_eq!(
            parse_omni_model_output("plain transcript", None).unwrap(),
            ("plain transcript".into(), None)
        );
        let error = parse_omni_model_output("<think>unterminated", None).unwrap_err();
        assert!(error.message.contains("unterminated"), "{error}");
        let error =
            parse_omni_model_output("<think>a</think>hello<think>b</think>", None).unwrap_err();
        assert!(error.message.contains("thinking marker"), "{error}");
        let error = parse_omni_model_output("<tool_call>{\"name\":\"search\"}</tool_call>", None)
            .unwrap_err();
        assert!(error.message.contains("search tool loop"), "{error}");
    }
}
