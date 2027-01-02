//! Audio conversation entry points share the model's prepared-input and decoder path.

use super::media::video::Profile;
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::BPETokenizer;
use crate::ops::generation_runtime::{GenerationRequest, StdoutSink};
use std::sync::Arc;

use crate::ops::generation_runtime::VideoInput;

#[derive(Clone, Copy)]
pub(crate) struct Media<'a> {
    pub audio: &'a [Vec<f32>],
    pub images: &'a [Vec<u8>],
    pub video: Option<&'a Arc<VideoInput>>,
}

impl Media<'_> {
    fn request(self, ids: Vec<u32>, max_tokens: usize) -> GenerationRequest {
        let mut request = GenerationRequest::new(ids, max_tokens);
        request.images = self.images.to_vec();
        request.video = self.video.cloned();
        request
    }
}

pub(crate) fn user_prompt(
    profile: Profile,
    prompt: &str,
    audios: usize,
    images: usize,
    video: Option<&VideoInput>,
) -> Result<String, String> {
    if profile == Profile::MiniCpmO {
        return crate::models::minicpmo::user_prompt(prompt, audios, images, video.is_some());
    }
    if profile == Profile::EdgeInstant {
        return crate::models::edgeinstant::user_prompt(prompt, audios, images, video);
    }
    if profile == Profile::WallBrain {
        if audios != 0 {
            return Err("this model does not accept audio".into());
        }
        return crate::models::wall_brain::user_prompt(prompt, images, video);
    }
    let user = crate::models::sophon_realtime::audio::prompt_text(prompt, audios);
    if let Some(video) = video {
        return crate::models::sophon_realtime::video::prompt_text(&user, images, video);
    }
    if user.contains("<|video_pad|>") {
        return Err("video placeholder requires an attached video".into());
    }
    Ok(user)
}

fn media_prompt(
    profile: Profile,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    system: &str,
    payload: &str,
) -> Result<Vec<u32>, String> {
    if profile == Profile::MuseGlimmer {
        let adapter = crate::models::template_text::for_arch(crate::models::muse_glimmer::ARCH)
            .filter(|m| m.supports_media())
            .ok_or("Muse Glimmer media adapter is not registered")?;
        if !media.audio.is_empty() {
            return Err("Muse Glimmer does not accept audio input".into());
        }
        let mut ids = adapter.render_single(
            tokenizer,
            template,
            Some(system),
            payload,
            media.images.len(),
            media.video.is_some(),
            Some(false),
        )?;
        adapter.candidate_prefix(tokenizer, &mut ids)?;
        return Ok(ids);
    }
    crate::prompt::jinja::render_text_conversation(
        tokenizer,
        template,
        Some(system),
        &user_prompt(
            profile,
            payload,
            media.audio.len(),
            media.images.len(),
            media.video.map(Arc::as_ref),
        )?,
        Some(false),
    )
}

fn score_prompt(
    profile: Profile,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    question: &super::jev::single::PreparedQuestion,
) -> Result<Vec<u32>, String> {
    media_prompt(
        profile,
        tokenizer,
        template,
        media,
        super::jev::jev_system_prompt(question.mode),
        &super::jev::jev_payload_json(context, question)?,
    )
}

fn grouped_prompt(
    profile: Profile,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    question: &super::jev::types::PreparedGroupedQuestion,
) -> Result<Vec<u32>, String> {
    media_prompt(
        profile,
        tokenizer,
        template,
        media,
        super::jev::build_grouped_system(),
        &super::jev::build_grouped_payload(context, question)?,
    )
}

fn validate_media_request(
    runtime: &dyn crate::ops::generation_runtime::TextRuntime,
    ids: Vec<u32>,
    media: Media<'_>,
) -> Result<(), String> {
    if !media.audio.is_empty() {
        runtime.validate_audio_request(&media.request(ids, 1), media.audio)
    } else if media.video.is_some() {
        runtime.validate_video_request(&media.request(ids, 1))
    } else {
        runtime.validate_request(&ids, media.images, 1)
    }
}

struct MediaScorer<'a> {
    profile: Profile,
    runtime: &'a mut dyn crate::ops::generation_runtime::TextRuntime,
    tokenizer: &'a BPETokenizer,
    template: &'a crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'a>,
}

impl MediaScorer<'_> {
    fn forward_logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, std::time::Duration), String> {
        let start = std::time::Instant::now();
        let request = self.media.request(ids, 1);
        let logits = if self.media.audio.is_empty() {
            self.runtime.logits(&request)?
        } else {
            self.runtime
                .audio_request_logits(&request, self.media.audio)?
        };
        if logits.len() < self.tokenizer.vocab_size() || logits.iter().any(|v| !v.is_finite()) {
            return Err("candidate scorer returned invalid vocabulary logits".into());
        }
        Ok((logits, start.elapsed()))
    }
}

impl super::jev::single::JevScorer for MediaScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "media"
    }
    fn tokenizer(&self) -> &BPETokenizer {
        self.tokenizer
    }
    fn build_prompt(
        &mut self,
        context: &str,
        q: &super::jev::single::PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        let ids = score_prompt(
            self.profile,
            self.tokenizer,
            self.template,
            self.media,
            context,
            q,
        )?;
        validate_media_request(self.runtime, ids.clone(), self.media)?;
        Ok((super::jev::single::jev_labels(q), ids))
    }
    fn forward_logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, std::time::Duration), String> {
        self.forward_logits(ids)
    }
}

impl super::jev::grouped::JevGroupedScorer for MediaScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "media"
    }
    fn tokenizer(&self) -> &BPETokenizer {
        self.tokenizer
    }
    fn build_grouped_prompt(
        &self,
        context: &str,
        q: &super::jev::types::PreparedGroupedQuestion,
    ) -> Result<(Vec<Vec<char>>, Vec<u32>), String> {
        let ids = grouped_prompt(
            self.profile,
            self.tokenizer,
            self.template,
            self.media,
            context,
            q,
        )?;
        validate_media_request(self.runtime, ids.clone(), self.media)?;
        Ok((super::jev::grouped::allocate_group_labels(q), ids))
    }
    fn forward_logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, std::time::Duration), String> {
        self.forward_logits(ids)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_score(
    profile: Profile,
    runtime: &dyn crate::ops::generation_runtime::TextRuntime,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    questions: &[super::jev::JevQuestionInput],
    positive: Option<&str>,
) -> Result<(), String> {
    super::jev::single::verify_label_tokens_single(tokenizer)?;
    for question in super::jev::prepare_jev_questions(questions, positive)? {
        let ids = score_prompt(profile, tokenizer, template, media, context, &question)?;
        validate_media_request(runtime, ids, media)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score(
    profile: Profile,
    runtime: &mut dyn crate::ops::generation_runtime::TextRuntime,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    questions: &[super::jev::JevQuestionInput],
    positive: Option<&str>,
) -> Result<Vec<super::jev::JevResult>, String> {
    super::jev::single::verify_label_tokens_single(tokenizer)?;
    let prepared = super::jev::prepare_jev_questions(questions, positive)?;
    super::jev::single::run_jev_decision_core(
        context,
        &prepared,
        true,
        &mut MediaScorer {
            profile,
            runtime,
            tokenizer,
            template,
            media,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_grouped_score(
    profile: Profile,
    runtime: &dyn crate::ops::generation_runtime::TextRuntime,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    questions: &[super::jev::JevGroupedQuestionInput],
    mode: super::jev::JevMode,
) -> Result<(), String> {
    super::jev::single::verify_label_tokens_single(tokenizer)?;
    for question in super::jev::prepare_jev_grouped_questions(questions, mode)? {
        let ids = grouped_prompt(profile, tokenizer, template, media, context, &question)?;
        validate_media_request(runtime, ids, media)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_grouped(
    profile: Profile,
    source: Arc<dyn TensorSource>,
    runtime: &mut dyn crate::ops::generation_runtime::TextRuntime,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::JinjaChatTemplate,
    media: Media<'_>,
    context: &str,
    questions: &[super::jev::JevGroupedQuestionInput],
    mode: super::jev::JevMode,
) -> Result<Vec<super::jev::types::JevGroupedResult>, String> {
    super::jev::single::verify_label_tokens_single(tokenizer)?;
    let prepared = super::jev::prepare_jev_grouped_questions(questions, mode)?;
    super::jev::grouped::run_jev_grouped_core(
        source,
        context,
        &prepared,
        true,
        &mut MediaScorer {
            profile,
            runtime,
            tokenizer,
            template,
            media,
        },
    )
}

pub(crate) fn request(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    template: &crate::prompt::jinja::Options,
    prompt: &str,
    thinking: Option<bool>,
    max_tokens: usize,
    temperature: f32,
) -> Result<GenerationRequest, String> {
    if max_tokens == 0 || !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err("max_tokens must be positive and temperature must be finite in [0,2]".into());
    }
    let ids = crate::prompt::jinja::single_turn_tokens(
        tokenizer,
        template,
        &|key| source.metadata(key).cloned(),
        prompt,
        thinking,
    )?
    .ok_or("media conversation requires a chat template")?;
    let mut request = GenerationRequest::new(ids, max_tokens);
    request.sampling.temperature = temperature;
    Ok(request)
}

pub(crate) fn open_voice(
    opts: super::text::RuntimeOptions,
    path: &std::path::Path,
) -> Result<crate::models::edgeinstant::Voice, String> {
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    let weights = open_model_source(path, ComponentRole::Llm).map_err(|e| e.to_string())?;
    crate::models::edgeinstant::Voice::new(opts, weights.into())
}

fn cli_thinking(arch: &str, options: &super::CliOptions) -> Option<bool> {
    if arch == "qwen35" {
        // The checkpoint's template distinguishes an omitted flag from --no-thinking.
        return options.thinking;
    }
    Some(
        (options.video.is_some() || arch == crate::models::edgeinstant::ARCH)
            && options.thinking.unwrap_or(false),
    )
}

pub fn run_cli(
    source: Arc<dyn TensorSource>,
    options: &super::CliOptions,
    threads: usize,
) -> Result<(), String> {
    let arch = super::arch_of(source.as_ref());
    let profile = Profile::for_model(source.as_ref(), &arch);
    let audio = options
        .audio
        .as_deref()
        .map(super::media::decode_audio)
        .transpose()?;
    let video = options
        .video
        .as_deref()
        .map(|path| super::media::video::decode(path, profile))
        .transpose()?
        .map(Arc::new);
    let images = options
        .previous_images
        .iter()
        .filter(|_| crate::models::wall_brain::is_model(source.as_ref()))
        .chain(options.image.iter())
        .map(|path| std::fs::read(path).map_err(|e| format!("image: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let open_mmproj = |component: &std::path::Path| {
        crate::format::ggufrs::open_model_source(
            component,
            crate::format::ggufrs::ComponentRole::Mmproj,
        )
        .map(Arc::from)
        .map_err(|e| e.to_string())
    };
    let mmproj = options.mmproj.as_deref().map(open_mmproj).transpose()?;
    let audio_mmproj = options
        .audio_mmproj
        .as_deref()
        .map(open_mmproj)
        .transpose()?;
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })?);
    let pool = Arc::new(crate::core::thread_pool::ComputePool::new(threads));
    let runtime_options =
        super::text::RuntimeOptions::from_model(source.clone(), pool, tokenizer.clone())
            .with_compute(options.compute_policy())
            .with_threads(threads)
            .with_kv_format(options.kv_format)
            .with_prefill_batch_size(options.effective_prefill_batch_size()?)
            .with_max_context(options.effective_max_context())
            .with_mmproj(mmproj)
            .with_audio_mmproj(audio_mmproj);
    let omni = if crate::models::minicpmo::matches(source.as_ref()) && options.tts_model.is_some() {
        Some(super::minicpmo::load(runtime_options.clone(), options)?)
    } else {
        None
    };
    if options.duplex {
        if let Some(engine) = omni {
            return super::duplex::minicpmo::stdio(engine, options);
        }
        let path = options
            .edgeinstant_voice
            .as_deref()
            .ok_or("--duplex requires --edgeinstant-voice")?;
        let voice = open_voice(runtime_options, path)?;
        return super::duplex::stdio(Arc::new(voice));
    }
    let template = crate::prompt::jinja::Options {
        jinja: true,
        file: options.chat_template_file.clone(),
    };
    let (max_tokens, temperature) = super::resolve_cli_generation_options(options);
    // Plain readings use literal text and their own MiniCPM-o conditioning template.
    let build_request = || -> Result<GenerationRequest, String> {
        let prompt = user_prompt(
            profile,
            options.prompt.as_deref().unwrap_or_default(),
            usize::from(audio.is_some()),
            images.len(),
            video.as_deref(),
        )?;
        let mut request = request(
            source.as_ref(),
            &tokenizer,
            &template,
            &prompt,
            cli_thinking(&arch, options),
            max_tokens,
            temperature,
        )?;
        request.sampling.repetition_penalty = options.effective_repetition_penalty();
        if arch == crate::models::edgeinstant::ARCH {
            if prompt.is_empty() && !options.jev {
                return Err("EdgeInstant requires a prompt or media".into());
            }
            super::text::apply_ranked_sampling(
                &mut request,
                options,
                crate::models::edgeinstant::RANKED_SAMPLING,
                &arch,
            )?;
        }
        request.images = images;
        request.video = video;
        Ok(request)
    };
    if let Some(engine) = omni {
        let _scope = engine.compute.enter_legacy_scope();
        let out = options
            .out
            .as_deref()
            .ok_or("MiniCPM-o speech requires --out <wav>")?;
        let reference = super::minicpmo::read_reference(options)?;
        let seed = super::minicpmo::seed(options)?;
        let mut samples = Vec::new();
        let mut emit = |chunk: &[f32]| {
            samples.extend_from_slice(chunk);
            Ok(())
        };
        if options.tts {
            let limit = options.max_tokens.unwrap_or(2048);
            let count = engine.synthesize(
                options.prompt.as_deref().unwrap_or_default(),
                reference.as_deref(),
                options.temperature.unwrap_or(0.8),
                seed,
                limit,
                &|| false,
                &mut emit,
            )?;
            if count == limit {
                eprintln!("MiniCPM-o reached the speech code limit ({limit}). The recording may be truncated.")
            }
        } else {
            let mut request = build_request()?;
            request.sampling.seed = Some(seed);
            let images = request
                .images
                .iter()
                .map(|b| super::media::decode_image_bytes(b))
                .collect::<Result<Vec<_>, _>>()?;
            let mut clips = audio.into_iter().collect();
            engine.prepare_reply(&mut request, &mut clips, reference.as_deref())?;
            engine.reply(
                &request,
                &clips,
                &images,
                reference.as_deref(),
                &mut StdoutSink,
                &|| false,
                &mut emit,
            )?;
            println!();
        }
        if samples.is_empty() {
            return Err("MiniCPM-o generated no speech".into());
        }
        let wav = crate::format::wav::encode_wav_pcm16_channels(&samples, 24000, 1)?;
        return super::write_output_atomically(out, &wav, false);
    }
    let request = build_request()?;
    let mut speech = if let Some(path) = options.tts_model.as_deref() {
        super::tts::validate_tag_speech_options(options)?;
        let codec = options
            .tts_mmproj
            .as_deref()
            .ok_or("--tts-model requires --tts-mmproj")?;
        let open = |path, role| {
            crate::format::ggufrs::open_model_source(path, role)
                .map(Arc::from)
                .map_err(|e| e.to_string())
        };
        Some(crate::models::sophon_realtime::speech::SpeechEngine::new(
            open(path, crate::format::ggufrs::ComponentRole::Llm)?,
            open(codec, crate::format::ggufrs::ComponentRole::Mmproj)?,
            threads,
            options.compute_policy(),
        )?)
    } else {
        None
    };
    if speech.is_some() && options.out.is_none() {
        return Err("--tts-model requires --out <wav>".into());
    }
    if let Some(path) = options.edgeinstant_voice.as_deref() {
        let voice = open_voice(runtime_options, path)?;
        let mut samples = Vec::new();
        let mut emit = |pcm: &[f32], _: usize| {
            samples.extend_from_slice(pcm);
            true
        };
        if options.tts {
            voice.synthesize(
                options.prompt.as_deref().unwrap_or_default(),
                request.sampling.seed.unwrap_or_else(rand::random),
                temperature == 0.,
                &mut emit,
            )?;
        } else {
            let audio = audio.as_ref().map(std::slice::from_ref).unwrap_or(&[]);
            voice.reply(&request, audio, &mut StdoutSink, &mut emit)?;
            println!();
        }
        if samples.is_empty() {
            return Err("EdgeInstant produced no speech".into());
        }
        let wav = crate::format::wav::encode_wav_pcm16_channels(
            &samples,
            crate::models::edgeinstant::SAMPLE_RATE,
            1,
        )?;
        return super::write_output_atomically(
            options.out.as_deref().ok_or("Missing --out")?,
            &wav,
            false,
        );
    }
    let mut runtime =
        super::text::build_text_runtime(&super::arch_of(source.as_ref()), runtime_options)?;
    if options.jev {
        let template = template
            .resolve(&|key| source.metadata(key).cloned())?
            .ok_or("JEV requires a chat template")?;
        let media = Media {
            audio: audio.as_ref().map(std::slice::from_ref).unwrap_or(&[]),
            images: &request.images,
            video: request.video.as_ref(),
        };
        match super::jev::build_jev_inputs(options)?.ok_or("missing JEV inputs")? {
            super::jev::JevInputs::Single {
                context,
                questions,
                positive,
            } => {
                let results = score(
                    profile,
                    runtime.as_mut(),
                    &tokenizer,
                    &template,
                    media,
                    &context,
                    &questions,
                    positive.as_deref(),
                )?;
                for result in results {
                    if options.jev_output_json {
                        println!(
                            "{}",
                            serde_json::to_string(&result).map_err(|e| e.to_string())?
                        );
                    } else {
                        println!(
                            "{}: {} (confidence {:.6})",
                            result.question,
                            result.choice_label.as_deref().unwrap_or("?"),
                            result.confidence
                        );
                    }
                }
            }
            super::jev::JevInputs::Grouped {
                context,
                questions,
                mode,
            } => {
                let results = score_grouped(
                    profile,
                    source.clone(),
                    runtime.as_mut(),
                    &tokenizer,
                    &template,
                    media,
                    &context,
                    &questions,
                    mode,
                )?;
                for result in results {
                    if options.jev_output_json {
                        println!(
                            "{}",
                            serde_json::to_string(&result).map_err(|e| e.to_string())?
                        );
                    } else {
                        super::jev::grouped::print_grouped_result_text(&result);
                    }
                }
            }
        }
        return Ok(());
    }
    let generated = if let Some(audio) = audio {
        runtime.generate_audio(&request, &[audio], &mut StdoutSink)?
    } else {
        runtime.generate(&request, &mut StdoutSink)?
    };
    println!();
    if let Some(engine) = &mut speech {
        let result = engine.synthesize(
            &crate::models::sophon_realtime::speech::SpeechRequest {
                text: &generated.text,
                voice: options.voice.as_deref().unwrap_or("brand_zh"),
                max_tokens: max_tokens.saturating_mul(4).clamp(128, 1250),
                temperature,
                seed: options.seed.unwrap_or(0) as u64,
                stream: false,
            },
            |_| true,
        )?;
        let wav = crate::format::wav::encode_wav_pcm16_channels(&result.waveform, 24_000, 1)?;
        super::write_output_atomically(options.out.as_deref().unwrap(), &wav, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::generation_runtime::{GeneratedText, TextRuntime, TokenSink};

    #[test]
    fn wall_brain_preserves_the_templates_default_thinking_mode() {
        for thinking in [None, Some(false), Some(true)] {
            let options = crate::app::CliOptions {
                thinking,
                ..Default::default()
            };
            assert_eq!(cli_thinking("qwen35", &options), thinking);
            assert_eq!(
                cli_thinking(crate::models::edgeinstant::ARCH, &options),
                Some(thinking.unwrap_or(false))
            );
        }
    }

    #[test]
    fn grouped_audio_scoring_preserves_media_and_normalizes_each_group() {
        struct Source;
        impl TensorSource for Source {
            fn metadata(&self, _: &str) -> Option<&crate::MetaValue> {
                None
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }
        struct Audio<'a>(&'a BPETokenizer);
        impl TextRuntime for Audio<'_> {
            fn arch(&self) -> &str {
                "audio-test"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<GeneratedText, String> {
                unreachable!()
            }
            fn validate_audio_request(
                &self,
                request: &GenerationRequest,
                audio: &[Vec<f32>],
            ) -> Result<(), String> {
                assert_eq!(request.max_new_tokens, 1);
                assert_eq!(request.images, [vec![1, 2, 3]]);
                assert_eq!(audio, [vec![0.25, -0.25]]);
                let prompt = String::from_utf8(
                    request
                        .token_ids
                        .iter()
                        .flat_map(|&id| self.0.token_piece_bytes(id, true))
                        .collect(),
                )
                .unwrap();
                assert!(prompt.starts_with("PINNED|For each group, select the best option."));
                assert!(prompt.contains("<|audio|>\n{\"context\": \"ctx\""));
                Ok(())
            }
            fn audio_request_logits(
                &mut self,
                request: &GenerationRequest,
                audio: &[Vec<f32>],
            ) -> Result<Vec<f32>, String> {
                assert_eq!(request.images, [vec![1, 2, 3]]);
                assert_eq!(audio, [vec![0.25, -0.25]]);
                let mut logits = vec![0.0; self.0.vocab_size()];
                for (label, value) in [("A", 1.0), ("B", 2.0), ("C", 3.0), ("D", 1.0)] {
                    logits[self.0.token_id(label).unwrap() as usize] = value;
                }
                Ok(logits)
            }
        }
        let tokenizer = BPETokenizer::from_qwen3_embedded_merges().unwrap();
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            "PINNED|{{ messages[0].content }}|{{ messages[1].content }}",
            "grouped-audio-test",
        )
        .unwrap();
        let questions = [super::super::jev::JevGroupedQuestionInput {
            text: "q".into(),
            groups: vec![
                super::super::jev::JevGroupInput {
                    label: "first".into(),
                    options: vec!["no".into(), "yes".into()],
                },
                super::super::jev::JevGroupInput {
                    label: "second".into(),
                    options: vec!["chosen".into(), "other".into()],
                },
            ],
        }];
        let result = score_grouped(
            Profile::Sophon,
            Arc::new(Source),
            &mut Audio(&tokenizer),
            &tokenizer,
            &template,
            Media {
                audio: &[vec![0.25, -0.25]],
                images: &[vec![1, 2, 3]],
                video: None,
            },
            "ctx",
            &questions,
            super::super::jev::JevMode::MultiSelect,
        )
        .unwrap();
        assert_eq!(result[0].groups[0].choice_label, "B");
        assert_eq!(result[0].groups[1].choice_label, "C");
        assert!((result[0].groups[0].probabilities[1] - 0.7310586).abs() < 1e-6);
        assert!((result[0].groups[1].probabilities[0] - 0.8807971).abs() < 1e-6);
    }

    #[test]
    fn audio_scoring_preserves_payload_and_scores_candidate_logits() {
        struct Mock<'a>(&'a BPETokenizer, bool);
        impl TextRuntime for Mock<'_> {
            fn arch(&self) -> &str {
                "audio-mock"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<GeneratedText, String> {
                panic!("scoring must use logits")
            }
            fn validate_audio_request(
                &self,
                request: &GenerationRequest,
                audio: &[Vec<f32>],
            ) -> Result<(), String> {
                assert_eq!(request.max_new_tokens, 1);
                assert_eq!(audio.len(), 1);
                let bytes: Vec<u8> = request
                    .token_ids
                    .iter()
                    .flat_map(|&id| self.0.token_piece_bytes(id, true))
                    .collect();
                let text = String::from_utf8(bytes).unwrap();
                assert!(
                    text.contains("<|audio|>\n{\"context\": \"a\\\"b\""),
                    "{text}"
                );
                Ok(())
            }
            fn audio_logits(&mut self, _: &[u32], _: &[Vec<f32>]) -> Result<Vec<f32>, String> {
                let mut logits = vec![0.0; self.0.vocab_size()];
                logits[self.0.token_id("A").unwrap() as usize] = 1.0;
                logits[self.0.token_id("B").unwrap() as usize] =
                    if self.1 { f32::NAN } else { 2.0 };
                Ok(logits)
            }
            fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
                assert_eq!(request.images, vec![vec![1, 2, 3]]);
                let bytes: Vec<u8> = request
                    .token_ids
                    .iter()
                    .flat_map(|&id| self.0.token_piece_bytes(id, true))
                    .collect();
                let text = String::from_utf8(bytes).unwrap();
                assert!(!text.contains("<|audio|>"));
                assert!(text.contains("{\"context\": \"a\\\"b\""));
                self.audio_logits(&request.token_ids, &[])
            }
        }
        let tokenizer = BPETokenizer::from_qwen3_embedded_merges().unwrap();
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            "{{ messages[0].content }}\n{{ messages[1].content }}",
            "test",
        )
        .unwrap();
        let questions = [super::super::jev::JevQuestionInput {
            text: "q".into(),
            options: vec!["one".into(), "two".into()],
        }];
        let result = score(
            Profile::Sophon,
            &mut Mock(&tokenizer, false),
            &tokenizer,
            &template,
            Media {
                audio: &[vec![0.0]],
                images: &[],
                video: None,
            },
            "a\"b",
            &questions,
            None,
        )
        .unwrap();
        assert_eq!(result[0].choice_label.as_deref(), Some("B"));
        assert!((result[0].probabilities[1] - 0.7310586).abs() < 1e-6);
        let image_result = score(
            Profile::Sophon,
            &mut Mock(&tokenizer, false),
            &tokenizer,
            &template,
            Media {
                audio: &[],
                images: &[vec![1, 2, 3]],
                video: None,
            },
            "a\"b",
            &questions,
            None,
        )
        .unwrap();
        assert_eq!(image_result[0].probabilities, result[0].probabilities);
        assert!(score(
            Profile::Sophon,
            &mut Mock(&tokenizer, true),
            &tokenizer,
            &template,
            Media {
                audio: &[vec![0.0]],
                images: &[],
                video: None
            },
            "a\"b",
            &questions,
            None
        )
        .unwrap_err()
        .contains("invalid vocabulary logits"));
    }
}
