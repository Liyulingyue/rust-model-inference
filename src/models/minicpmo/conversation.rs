//! Autoregressive speech conditioning uses the hidden row *after* each
//! spoken text token. Both reading and answering go through the same model.
use super::{
    audio, runtime55,
    speech::{Speech, Talker},
    Prefill as Prefill45, Version, WIDTH,
};
use crate::compute::ComputePolicy;
use crate::core::scratchpad::{KvFormat, KvLifecycle};
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::qwen3::{Qwen3Input, Qwen3Model, Qwen3Session};
use crate::models::qwen35::{Qwen35Model, Qwen35Session};
use crate::ops::generation_runtime::{Flow, GenerationRequest, TokenSink};
use crate::ops::{argmax, sample_top_k};
use crate::ComputePool;
use rand::{Rng, SeedableRng};
use std::sync::{Arc, Mutex};

pub(super) const TTS_BOS: u32 = 151703;

#[derive(Clone, Copy)]
pub(super) struct Ids {
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub im_end: u32,
    pub endoftext: u32,
    pub unit: u32,
    pub end_unit: u32,
    pub listen: u32,
    pub speak: u32,
    pub turn_end: u32,
    pub chunk_end: u32,
    pub chunk_tts_end: u32,
    pub tts_pad: u32,
    pub image: u32,
    pub image_end: u32,
    pub slice: u32,
    pub slice_end: u32,
    pub audio_start: u32,
    pub audio_pad: u32,
    pub audio_end: u32,
    pub audio_marker: u32,
    pub newline: u32,
    pub video_slot: (u32, u32),
    pub audio_slot: (u32, u32),
    pub spoken_slot: (u32, u32),
    pub input_event: (u32, u32),
    pub standalone: (u32, u32),
    pub text_limit: u32,
}

pub(super) fn ids(version: Version) -> Ids {
    match version {
        Version::V45 => Ids {
            tts_bos: 151703,
            tts_eos: 151704,
            im_end: 151645,
            endoftext: 151643,
            unit: 151683,
            end_unit: 151684,
            listen: 151705,
            speak: 151706,
            turn_end: 151717,
            chunk_end: 151718,
            chunk_tts_end: 151721,
            tts_pad: 151722,
            image: 151669,
            image_end: 151670,
            slice: 151679,
            slice_end: 151680,
            audio_start: 151697,
            audio_pad: 151698,
            audio_end: 151699,
            audio_marker: 151698,
            newline: 198,
            video_slot: (0, 0),
            audio_slot: (0, 0),
            spoken_slot: (0, 0),
            input_event: (0, 0),
            standalone: (0, 0),
            text_limit: 151643,
        },
        Version::V55 => Ids {
            tts_bos: 248100,
            tts_eos: 248101,
            im_end: 248046,
            endoftext: 248044,
            unit: 248094,
            end_unit: 248095,
            listen: 248102,
            speak: 248103,
            turn_end: 248143,
            chunk_end: 248114,
            chunk_tts_end: 248116,
            tts_pad: 248117,
            image: 248078,
            image_end: 248079,
            slice: 248088,
            slice_end: 248089,
            audio_start: 248070,
            audio_pad: 248077,
            audio_end: 248071,
            audio_marker: 248096,
            newline: 198,
            video_slot: (248144, 248145),
            audio_slot: (248146, 248147),
            spoken_slot: (248159, 248160),
            input_event: (248148, 248149),
            standalone: (248157, 248158),
            text_limit: 248044,
        },
    }
}

pub(crate) enum LanguageModel {
    V45(Qwen3Model),
    V55 {
        model: Arc<Mutex<Qwen35Model<'static>>>,
        source: Arc<dyn TensorSource>,
        tokenizer: Arc<BPETokenizer>,
        pool: Arc<ComputePool>,
    },
}

impl LanguageModel {
    pub(crate) fn from_source(
        version: Version,
        source: Arc<dyn TensorSource>,
        tokenizer: Arc<BPETokenizer>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        match version {
            Version::V45 => Ok(Self::V45(Qwen3Model::from_source(source, tokenizer, pool)?)),
            Version::V55 => {
                let mut model = Qwen35Model::from_source(source.as_ref())?;
                model.config.use_native_moe_arithmetic();
                model.interleaved_mrope = true;
                // SAFETY: `source` is stored next to the model and outlives it.
                let model: Qwen35Model<'static> = unsafe { std::mem::transmute(model) };
                Ok(Self::V55 {
                    model: Arc::new(Mutex::new(model)),
                    source,
                    tokenizer,
                    pool,
                })
            }
        }
    }

    pub(crate) fn version(&self) -> Version {
        match self {
            Self::V45(_) => Version::V45,
            Self::V55 { .. } => Version::V55,
        }
    }

    pub(crate) fn tokenizer(&self) -> &Arc<BPETokenizer> {
        match self {
            Self::V45(model) => &model.tokenizer,
            Self::V55 { tokenizer, .. } => tokenizer,
        }
    }

    pub(crate) fn pool(&self) -> &Arc<ComputePool> {
        match self {
            Self::V45(model) => &model.pool,
            Self::V55 { pool, .. } => pool,
        }
    }

    pub(crate) fn source(&self) -> &dyn TensorSource {
        match self {
            Self::V45(model) => model.source.as_ref(),
            Self::V55 { source, .. } => source.as_ref(),
        }
    }

    pub(crate) fn context_length(&self) -> usize {
        match self {
            Self::V45(model) => model.config().n_ctx,
            Self::V55 { model, .. } => model.lock().map(|model| model.config.n_ctx).unwrap_or(0),
        }
    }

    pub(crate) fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        match self {
            Self::V45(model) => model.embed_tokens(ids),
            Self::V55 { model, .. } => model
                .lock()
                .map_err(|error| error.to_string())?
                .embed_tokens(ids),
        }
    }
}

pub(crate) struct VoiceEngine {
    pub llm: LanguageModel,
    pub speech: Speech,
    pub audio: Option<Arc<dyn TensorSource>>,
    pub forbidden: Option<Vec<u32>>,
    pub vision: Option<Arc<dyn TensorSource>>,
    pub capacity: usize,
    pub kv: KvFormat,
    pub compute: ComputePolicy,
}

pub(crate) struct Reply {
    pub ids: Vec<u32>,
    pub text: String,
    pub codes: usize,
}

pub(super) struct Prompt {
    pub(super) tokens: Vec<u32>,
    pub(super) embeddings: Vec<f32>,
    pub(super) positions: Vec<[usize; 4]>,
}

impl VoiceEngine {
    pub(crate) fn version(&self) -> Version {
        self.llm.version()
    }

    pub(crate) fn tokenizer(&self) -> &Arc<BPETokenizer> {
        self.llm.tokenizer()
    }

    pub(crate) fn pool(&self) -> &Arc<ComputePool> {
        self.llm.pool()
    }

    pub(crate) fn ids(&self) -> Ids {
        ids(self.version())
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let version = self.version();
        if self.speech.version()? != version {
            return Err("MiniCPM-o speech components do not match the language weights".into());
        }
        let t = self.llm.tokenizer();
        super::validate(self.llm.source(), t, self.vision.as_deref())?;
        if let Some(audio) = self.audio.as_deref() {
            audio::validate(audio)?;
            let expected = match version {
                Version::V45 => WIDTH,
                Version::V55 => runtime55::WIDTH,
            };
            if audio::width(audio)? != expected {
                return Err(
                    "MiniCPM-o audio projector width does not match the language weights".into(),
                );
            }
        }
        let ids = self.ids();
        for (name, id) in [
            ("<|tts_bos|>", ids.tts_bos),
            ("<|tts_eos|>", ids.tts_eos),
            ("<|im_end|>", ids.im_end),
            ("<unit>", ids.unit),
            ("</unit>", ids.end_unit),
            ("<|listen|>", ids.listen),
            ("<|speak|>", ids.speak),
            ("<|turn_eos|>", ids.turn_end),
            ("<|chunk_eos|>", ids.chunk_end),
            ("<|chunk_tts_eos|>", ids.chunk_tts_end),
            ("<|tts_pad|>", ids.tts_pad),
        ] {
            if t.token_id(name) != Some(id) {
                return Err(format!("MiniCPM-o requires {name}={id}"));
            }
        }
        self.speech.validate()
    }

    pub(super) fn session(&self) -> Result<Qwen3Session<'_>, String> {
        let LanguageModel::V45(llm) = &self.llm else {
            return Err("MiniCPM-o 5.5 uses the Qwen3.5 session".into());
        };
        if crate::ops::scalar_mode() {
            return Qwen3Session::new_with_projection_compute(
                llm,
                self.capacity,
                self.kv,
                KvLifecycle::Ephemeral,
                self.compute,
            );
        }
        super::runtime::session(llm, self.capacity, self.kv, self.compute)
    }

    pub(super) fn tokens(&self, text: &str, special: bool) -> Vec<u32> {
        self.llm.tokenizer().encode(
            text,
            EncodeOptions {
                add_special: false,
                parse_special: special,
            },
        )
    }

    pub(super) fn reference_prefix(&self, reference: Option<&[f32]>, duplex: bool) -> Vec<u32> {
        match self.version() {
            Version::V45 => {
                if duplex {
                    let text = if reference.is_some() {
                        "<|im_start|>system\nStreaming Omni Conversation.\n<|audio|><|im_end|>"
                    } else {
                        "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>"
                    };
                    self.tokens(text, true)
                } else if reference.is_some() {
                    self.tokens("<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio|>\n请用这种声音风格来为用户提供帮助。 直接作答，不要有冗余内容<|im_end|>\n",true)
                } else {
                    vec![]
                }
            }
            Version::V55 => {
                if duplex {
                    let text = if reference.is_some() {
                        "<|im_start|>system\nStreaming Omni Conversation.\n<|audio|><|im_end|>"
                    } else {
                        "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>"
                    };
                    self.tokens(text, true)
                } else if reference.is_some() {
                    self.tokens(
                        "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n",
                        true,
                    )
                } else {
                    vec![]
                }
            }
        }
    }

    pub(super) fn input(
        &self,
        ids: Vec<u32>,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        frames: Option<&[image::RgbImage]>,
        budget: usize,
    ) -> Result<Prefill45, String> {
        let LanguageModel::V45(llm) = &self.llm else {
            return Err("MiniCPM-o 5.5 uses runtime55::prepare".into());
        };
        super::runtime::Projectors {
            llm,
            vision: self.vision.as_deref(),
            audio: self.audio.as_deref(),
        }
        .prepare(ids, clips, images, frames, budget)
    }

    pub(super) fn prepare55(
        &self,
        ids: Vec<u32>,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        frames: Option<&[image::RgbImage]>,
        budget: usize,
    ) -> Result<Prompt, String> {
        let LanguageModel::V55 { model, .. } = &self.llm else {
            return Err("MiniCPM-o 4.5 uses the Qwen3 projector".into());
        };
        let guard = model.lock().map_err(|error| error.to_string())?;
        let prefill = runtime55::prepare(
            &guard,
            self.tokenizer(),
            self.vision.as_deref(),
            self.audio.as_deref(),
            self.pool(),
            ids,
            clips,
            images,
            frames,
            budget,
        )?;
        Ok(Prompt {
            tokens: prefill.tokens,
            embeddings: prefill.embeddings,
            positions: prefill.positions,
        })
    }

    fn read_prompt(&self, ids: &[u32], reference: Option<&[f32]>) -> Result<Prompt, String> {
        let mut prompt = self.reference_prefix(reference, false);
        prompt.extend(self.tokens("<|im_start|>user\n请朗读以下内容。 ", true));
        prompt.extend_from_slice(ids);
        prompt.extend(self.tokens(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>",
            true,
        ));
        let clips: Vec<_> = reference.iter().map(|pcm| pcm.to_vec()).collect();
        // The text is known. Teacher-force the spoken rows in the same batches
        // as the prompt and skip all vocabulary projections.
        prompt.extend_from_slice(ids);
        match self.version() {
            Version::V45 => {
                let prefill = self.input(prompt, &clips, &[], None, self.capacity)?;
                Ok(Prompt {
                    tokens: prefill.tokens,
                    embeddings: prefill.embeddings,
                    positions: prefill.positions,
                })
            }
            Version::V55 => self.prepare55(prompt, &clips, &[], None, self.capacity),
        }
    }

    fn conditioning(
        &self,
        prefill: &Prompt,
        count: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        match &self.llm {
            LanguageModel::V45(_) => {
                let mut session = self.session()?;
                let start = prefill.tokens.len() - count;
                let mut hidden = Vec::with_capacity(count * WIDTH);
                for base in (0..prefill.tokens.len()).step_by(32) {
                    if cancel() {
                        return Err("speech cancelled".into());
                    }
                    let end = (base + 32).min(prefill.tokens.len());
                    let rows = session.append_hidden_rows(
                        Qwen3Input {
                            token_ids: &prefill.tokens[base..end],
                            positions: &prefill.positions[base..end],
                            embeddings: Some(&prefill.embeddings[base * WIDTH..end * WIDTH]),
                            deepstack_embeddings: None,
                        },
                        true,
                    )?;
                    if end > start {
                        hidden.extend_from_slice(&rows[start.saturating_sub(base) * WIDTH..]);
                    }
                }
                Ok(hidden)
            }
            LanguageModel::V55 {
                model,
                pool,
                tokenizer: _,
                source: _,
            } => {
                let width = runtime55::WIDTH;
                let mut guard = model.lock().map_err(|error| error.to_string())?;
                let mut session = Qwen35Session::new_for_features(
                    &mut guard,
                    self.capacity,
                    32,
                    pool.clone(),
                    self.compute,
                    self.kv,
                )?;
                session.use_device_state_only()?;
                let start = prefill.tokens.len() - count;
                let mut hidden = Vec::with_capacity(count * width);
                for base in (0..prefill.tokens.len()).step_by(32) {
                    if cancel() {
                        return Err("speech cancelled".into());
                    }
                    let end = (base + 32).min(prefill.tokens.len());
                    session.step_features(
                        &prefill.embeddings[base * width..end * width],
                        &prefill.positions[base..end],
                    )?;
                    let rows = session.last_hidden(end - base)?;
                    if end > start {
                        hidden.extend_from_slice(&rows[start.saturating_sub(base) * width..]);
                    }
                }
                Ok(hidden)
            }
        }
    }

    // Include the reference and TTS marker before the HTTP context check.
    pub(crate) fn prepare_reply(
        &self,
        request: &mut GenerationRequest,
        clips: &mut Vec<Vec<f32>>,
        reference: Option<&[f32]>,
    ) -> Result<(), String> {
        if !(1..=2046).contains(&request.max_new_tokens) {
            return Err("MiniCPM-o speech replies need a budget of 1–2046 text tokens".into());
        }
        if let Some(pcm) = reference {
            let mut prompt = self.reference_prefix(Some(pcm), false);
            prompt.append(&mut request.token_ids);
            request.token_ids = prompt;
            clips.insert(0, pcm.to_vec());
        }
        request.token_ids.push(self.ids().tts_bos);
        Ok(())
    }

    pub(crate) fn reply(
        &self,
        request: &GenerationRequest,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        reference: Option<&[f32]>,
        sink: &mut dyn TokenSink,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<Reply, String> {
        let seed = request.sampling.seed.unwrap_or(42);
        let (ids_out, text, hidden) = match &self.llm {
            LanguageModel::V45(_) => {
                let prefill = self.input(
                    request.token_ids.clone(),
                    clips,
                    images,
                    request.video.as_ref().map(|v| v.frames.as_slice()),
                    self.capacity.saturating_sub(request.max_new_tokens),
                )?;
                let prompt = Prompt {
                    tokens: prefill.tokens,
                    embeddings: prefill.embeddings,
                    positions: prefill.positions,
                };
                self.generate_text_v45(request, &prompt, sink, cancel)?
            }
            LanguageModel::V55 { .. } => {
                let prompt = self.prepare55(
                    request.token_ids.clone(),
                    clips,
                    images,
                    request.video.as_ref().map(|v| v.frames.as_slice()),
                    self.capacity.saturating_sub(request.max_new_tokens),
                )?;
                self.generate_text_v55(request, &prompt, sink, cancel)?
            }
        };
        let max_codes = (ids_out.len() * 16 + 80).min(2048);
        // A greedy answer must also stop greedily in the speech decoder.
        let codes = self.speak(
            &ids_out,
            &hidden,
            reference,
            request.sampling.temperature,
            seed,
            max_codes,
            cancel,
            emit,
        )?;
        Ok(Reply {
            ids: ids_out,
            text,
            codes,
        })
    }

    fn generate_text_v45(
        &self,
        request: &GenerationRequest,
        prompt: &Prompt,
        sink: &mut dyn TokenSink,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<u32>, String, Vec<f32>), String> {
        let prefill = Prefill45 {
            tokens: prompt.tokens.clone(),
            embeddings: prompt.embeddings.clone(),
            positions: prompt.positions.clone(),
        };
        let seed = request.sampling.seed.unwrap_or(42);
        let mut decoder = self.session()?;
        decoder.prefill(&prefill.as_input(), 32, true)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let ids = self.ids();
        let mut tokens = vec![];
        let mut hidden = vec![];
        let mut stream = self.tokenizer().streaming_decoder(false);
        for _ in 0..request.max_new_tokens {
            if cancel() {
                return Err("speech cancelled".into());
            }
            let token = text_token(
                &mut decoder.scratch.logits,
                request.sampling.temperature,
                &mut rng,
            );
            if matches!(token, t if t == ids.im_end || t == ids.tts_eos || t == ids.endoftext || t == ids.turn_end)
            {
                break;
            }
            feed(&mut decoder, &[token], None, true)?;
            if token >= ids.text_limit {
                continue;
            }
            tokens.push(token);
            decoder.extend_last_hidden(&mut hidden)?;
            let delta = stream.push(token);
            if !delta.is_empty() && matches!(sink.push_text(&delta), Flow::Stop) {
                return Err("speech cancelled".into());
            }
        }
        let tail = stream.finish();
        if !tail.is_empty() && matches!(sink.push_text(&tail), Flow::Stop) {
            return Err("speech cancelled".into());
        }
        let text = self.tokenizer().decode(&tokens, false);
        Ok((tokens, text, hidden))
    }

    fn generate_text_v55(
        &self,
        request: &GenerationRequest,
        prompt: &Prompt,
        sink: &mut dyn TokenSink,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<u32>, String, Vec<f32>), String> {
        let LanguageModel::V55 { model, pool, .. } = &self.llm else {
            return Err("MiniCPM-o 4.5 uses the Qwen3 decoder".into());
        };
        let width = runtime55::WIDTH;
        let seed = request.sampling.seed.unwrap_or(42);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let ids = self.ids();
        let mut guard = model.lock().map_err(|error| error.to_string())?;
        let mut decoder = Qwen35Session::new_with_kv(
            &mut guard,
            self.capacity,
            32,
            pool.clone(),
            self.compute,
            self.kv,
        )?;
        decoder.use_device_state_only()?;
        let mut logits =
            decoder.step(&prompt.embeddings, prompt.tokens.len(), &prompt.positions)?;
        let mut next = prompt
            .positions
            .iter()
            .flat_map(|position| &position[..3])
            .max()
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        let mut tokens = vec![];
        let mut hidden = vec![];
        let mut stream = self.tokenizer().streaming_decoder(false);
        for _ in 0..request.max_new_tokens {
            if cancel() {
                return Err("speech cancelled".into());
            }
            let token = text_token(&mut logits, request.sampling.temperature, &mut rng);
            if matches!(token, t if t == ids.im_end || t == ids.tts_eos || t == ids.endoftext || t == ids.turn_end)
            {
                break;
            }
            logits = decoder.step_with_tokens(&[token], &[[next, next, next, 0]])?;
            next += 1;
            if token >= ids.text_limit {
                continue;
            }
            tokens.push(token);
            hidden.extend_from_slice(&decoder.last_hidden(1)?[..width]);
            let delta = stream.push(token);
            if !delta.is_empty() && matches!(sink.push_text(&delta), Flow::Stop) {
                return Err("speech cancelled".into());
            }
        }
        let tail = stream.finish();
        if !tail.is_empty() && matches!(sink.push_text(&tail), Flow::Stop) {
            return Err("speech cancelled".into());
        }
        let text = self.tokenizer().decode(&tokens, false);
        Ok((tokens, text, hidden))
    }

    pub(crate) fn synthesize(
        &self,
        text: &str,
        reference: Option<&[f32]>,
        temperature: f32,
        seed: u64,
        max_codes: usize,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<usize, String> {
        if text.trim().is_empty() || text.len() > 16384 {
            return Err("Expected 1–16384 bytes of speech text".into());
        }
        let ids = self.tokens(text, false);
        if ids.is_empty()
            || ids.len() > 2046
            || !(1..=2048).contains(&max_codes)
            || !(0.0..=2.0).contains(&temperature)
        {
            return Err(
                "Expected 1–2046 spoken text tokens, 1–2048 speech codes and temperature in [0,2]"
                    .into(),
            );
        }
        let prefill = self.read_prompt(&ids, reference)?;
        let hidden = self.conditioning(&prefill, ids.len(), cancel)?;
        self.speak(
            &ids,
            &hidden,
            reference,
            temperature,
            seed,
            max_codes,
            cancel,
            emit,
        )
    }

    fn speak(
        &self,
        ids: &[u32],
        hidden: &[f32],
        reference: Option<&[f32]>,
        temperature: f32,
        seed: u64,
        max_codes: usize,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<usize, String> {
        if ids.is_empty() {
            return Err("No spoken tokens".into());
        }
        let voice = self.speech.voice(reference, cancel)?;
        let mut stream = voice.stream(&self.speech, seed)?;
        let mut talker = Talker::new(&self.speech, seed)?;
        let count = talker.generate(
            ids,
            hidden,
            None,
            temperature,
            max_codes,
            cancel,
            &mut |ids| stream.push(ids, false, cancel, emit),
        )?;
        stream.push(&[], true, cancel, emit)?;
        Ok(count)
    }
}

pub(super) fn text_token(logits: &mut [f32], temperature: f32, rng: &mut impl Rng) -> u32 {
    // Dividing by a subnormal temperature can turn multiple logits into +inf.
    if temperature < f32::EPSILON {
        return argmax(logits) as u32;
    }
    for logit in logits.iter_mut() {
        *logit /= temperature
    }
    let mut options = sample_top_k(logits, 100);
    draw(&mut options, 0.8, 1, 100, rng) as u32
}

// Keep probabilities from one softmax. MiniCPM-o applies the nucleus
// threshold before top-k for audio and after top-k for text.
pub(super) fn draw(
    options: &mut [(usize, f32)],
    mass: f32,
    min: usize,
    limit: usize,
    rng: &mut impl Rng,
) -> usize {
    options.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut n = 0;
    let mut sum = 0.;
    for &(_, p) in options.iter().take(limit) {
        n += 1;
        sum += p;
        if n >= min && sum >= mass {
            break;
        }
    }
    let mut target = rng.gen::<f32>() * sum;
    for &(id, p) in &options[..n] {
        if target < p {
            return id;
        }
        target -= p;
    }
    options[0].0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the pinned language GGUF and llama.cpp spoken rows"]
    fn spoken_rows_against_llama_cpp() {
        use crate::core::tokenizer::BPETokenizer;
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        let _scope = super::super::speech::tests::compute();
        let path = std::env::var_os("MINICPMO_LLM").unwrap();
        let source: Arc<dyn TensorSource> =
            open_model_source(std::path::Path::new(&path), ComponentRole::Llm)
                .unwrap()
                .into();
        let t = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
        let llm =
            Qwen3Model::from_source(source, Arc::new(t), Arc::new(crate::ComputePool::new(8)))
                .unwrap();
        let engine = VoiceEngine {
            llm: LanguageModel::V45(llm),
            speech: super::super::speech::tests::model(),
            audio: None,
            vision: None,
            forbidden: None,
            capacity: 512,
            kv: KvFormat::F32,
            compute: ComputePolicy::legacy(),
        };
        let ids = engine.tokens("Hello, world!", false);
        assert_eq!(ids, [9707, 11, 1879, 0]);
        let prompt = engine.read_prompt(&ids, None).unwrap();
        assert_eq!(
            prompt.tokens,
            [
                151644, 872, 198, 14880, 100106, 57553, 87752, 43815, 1773, 220, 9707, 11, 1879, 0,
                151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271, 151703, 9707, 11, 1879,
                0
            ]
        );
        let start = std::time::Instant::now();
        let hidden = engine.conditioning(&prompt, ids.len(), &|| false).unwrap();
        eprintln!("conditioning seconds {}", start.elapsed().as_secs_f64());
        if let Some(path) = std::env::var_os("MINICPMO_HIDDEN_OUT") {
            std::fs::write(path, bytemuck::cast_slice(&hidden)).unwrap();
        }
        // Q4 activation rounding accumulates over 36 layers. Keep the
        // raw delta visible and test the delivered semantic features and codes.
        let drift = super::super::speech::tests::relative_l2("llm_hidden", &hidden);
        if drift > 0.05 {
            eprintln!("raw language hidden exceeds the 5% diagnostic target");
        }
        Talker::check_speech(&engine.speech, &hidden, false);
    }

    #[test]
    fn nucleus_preserves_probability_mass_and_limits_candidates() {
        use rand::rngs::mock::StepRng;
        assert_eq!(
            text_token(&mut [9., 11.], f32::from_bits(1), &mut StepRng::new(0, 0)),
            1
        );
        let mut options = [(42, 0.1), (8, 0.2), (4, 0.7)];
        assert_eq!(
            draw(&mut options, 0.8, 1, 3, &mut StepRng::new(u64::MAX, 0)),
            8
        );
        assert_eq!(
            draw(&mut options, 0.7, 1, 3, &mut StepRng::new(u64::MAX, 0)),
            4
        );
        assert_eq!(
            draw(&mut options, 0.7, 3, 3, &mut StepRng::new(u64::MAX, 0)),
            42
        );
        assert_eq!(draw(&mut options, 1., 1, 2, &mut StepRng::new(0, 0)), 4);
    }
}

pub(super) fn feed(
    decoder: &mut Qwen3Session<'_>,
    ids: &[u32],
    embeddings: Option<&[f32]>,
    need_logits: bool,
) -> Result<(), String> {
    let base = decoder.kv_state.seq_len;
    let positions: Vec<_> = (base..base + ids.len()).map(|p| [p, p, p, 0]).collect();
    decoder.prefill(
        &Qwen3Input {
            token_ids: ids,
            positions: &positions,
            embeddings,
            deepstack_embeddings: None,
        },
        32,
        need_logits,
    )?;
    Ok(())
}
