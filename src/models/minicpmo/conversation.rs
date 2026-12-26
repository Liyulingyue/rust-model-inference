//! Autoregressive speech conditioning uses the hidden row *after* each
//! spoken text token. Both reading and answering go through the same model.
use super::{
    audio,
    speech::{Speech, Talker},
    video, Prefill, WIDTH,
};
use crate::compute::ComputePolicy;
use crate::core::scratchpad::{KvFormat, KvLifecycle};
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::EncodeOptions;
use crate::models::qwen3::{qwen_text_positions, Qwen3Input, Qwen3Model, Qwen3Session};
use crate::ops::generation_runtime::{Flow, GenerationRequest, TokenSink};
use crate::ops::{argmax, sample_top_k};
use rand::{Rng, SeedableRng};
use std::sync::Arc;

pub(super) const TTS_BOS: u32 = 151703;
const TTS_EOS: u32 = 151704;
const IM_END: u32 = 151645;
pub(crate) struct VoiceEngine {
    pub llm: Qwen3Model,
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

impl VoiceEngine {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let t = &self.llm.tokenizer;
        super::validate(self.llm.source.as_ref(), t, self.vision.as_deref())?;
        if let Some(audio) = self.audio.as_deref() {
            audio::validate(audio)?
        }
        for (name, id) in [
            ("<|tts_bos|>", TTS_BOS),
            ("<|tts_eos|>", TTS_EOS),
            ("<|im_end|>", IM_END),
            ("<unit>", 151683),
            ("</unit>", 151684),
            ("<|listen|>", 151705),
            ("<|speak|>", 151706),
            ("<|turn_eos|>", 151717),
            ("<|chunk_eos|>", 151718),
            ("<|chunk_tts_eos|>", 151721),
            ("<|tts_pad|>", 151722),
        ] {
            if t.token_id(name) != Some(id) {
                return Err(format!("MiniCPM-o requires {name}={id}"));
            }
        }
        self.speech.validate()
    }

    pub(super) fn session(&self) -> Result<Qwen3Session<'_>, String> {
        // Resident Vulkan returns logits only. The projection path also
        // retains the normalized hidden state required by the speech head.
        Qwen3Session::new_with_projection_compute(
            &self.llm,
            self.capacity,
            self.kv,
            KvLifecycle::Ephemeral,
            self.compute,
        )
    }

    pub(super) fn tokens(&self, text: &str, special: bool) -> Vec<u32> {
        self.llm.tokenizer.encode(
            text,
            EncodeOptions {
                add_special: false,
                parse_special: special,
            },
        )
    }

    pub(super) fn reference_prefix(&self, reference: Option<&[f32]>, duplex: bool) -> Vec<u32> {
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

    pub(super) fn input(
        &self,
        mut ids: Vec<u32>,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        frames: Option<&[image::RgbImage]>,
        budget: usize,
    ) -> Result<Prefill, String> {
        if !clips.is_empty() {
            ids = audio::expand(&ids, clips, budget)?;
        }
        if ids.len() > budget {
            return Err("MiniCPM-o speech prompt exceeds context budget".into());
        }
        let vision = || {
            self.vision
                .as_deref()
                .ok_or("Missing MiniCPM-o vision projector")
        };
        let mut prefill = if let Some(frames) = frames {
            video::check_budget(frames.len(), ids.len(), budget)?;
            video::prepare(
                &self.llm,
                &self.llm.tokenizer,
                vision()?,
                &ids,
                frames,
                &self.llm.pool,
            )?
        } else if !images.is_empty() {
            super::prepare(
                &self.llm,
                &self.llm.tokenizer,
                vision()?,
                &ids,
                images,
                &self.llm.pool,
                budget,
            )?
        } else {
            super::verify_images(&ids, 0)?;
            Prefill {
                positions: qwen_text_positions(ids.len()),
                embeddings: self.llm.embed_tokens(&ids)?,
                tokens: ids,
            }
        };
        if !clips.is_empty() {
            prefill.inject_audio(
                self.audio
                    .as_deref()
                    .ok_or("MiniCPM-o voice prompts require --audio-mmproj")?,
                &self.llm.pool,
                clips,
            )?;
        }
        Ok(prefill)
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

    fn read_prompt(&self, ids: &[u32], reference: Option<&[f32]>) -> Result<Prefill, String> {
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
        self.input(prompt, &clips, &[], None, self.capacity)
    }

    fn conditioning(
        &self,
        prefill: &Prefill,
        count: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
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
        request.token_ids.push(TTS_BOS);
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
        let prefill = self.input(
            request.token_ids.clone(),
            clips,
            images,
            request.video.as_ref().map(|v| v.frames.as_slice()),
            self.capacity.saturating_sub(request.max_new_tokens),
        )?;
        let seed = request.sampling.seed.unwrap_or(42);
        let mut decoder = self.session()?;
        decoder.prefill(&prefill.as_input(), 32, true)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut ids = vec![];
        let mut hidden = vec![];
        let mut stream = self.llm.tokenizer.streaming_decoder(false);
        for _ in 0..request.max_new_tokens {
            if cancel() {
                return Err("speech cancelled".into());
            }
            let token = text_token(
                &mut decoder.scratch.logits,
                request.sampling.temperature,
                &mut rng,
            );
            if matches!(token, IM_END | TTS_EOS | 151643 | 151717) {
                break;
            }
            feed(&mut decoder, &[token], None, true)?;
            if token >= 151643 {
                continue;
            }
            ids.push(token);
            hidden.extend_from_slice(&decoder.scratch.normed);
            let delta = stream.push(token);
            if !delta.is_empty() && matches!(sink.push_text(&delta), Flow::Stop) {
                return Err("speech cancelled".into());
            }
        }
        let tail = stream.finish();
        if !tail.is_empty() && matches!(sink.push_text(&tail), Flow::Stop) {
            return Err("speech cancelled".into());
        }
        drop(decoder);
        let text = self.llm.tokenizer.decode(&ids, false);
        let max_codes = (ids.len() * 16 + 80).min(2048);
        // A greedy answer must also stop greedily in the speech decoder.
        let codes = self.speak(
            &ids,
            &hidden,
            reference,
            request.sampling.temperature,
            seed,
            max_codes,
            cancel,
            emit,
        )?;
        Ok(Reply { ids, text, codes })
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
        let mut stream = voice.stream(&self.speech, seed);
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
            llm,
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
