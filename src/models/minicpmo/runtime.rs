//! Language sessions and multimodal input shared by chat, scoring and speech.
use super::{audio, video, Prefill};
use crate::app::text::RuntimeOptions;
use crate::compute::ComputePolicy;
use crate::core::scratchpad::{KvFormat, KvLifecycle};
use crate::core::tensor::TensorSource;
use crate::models::qwen3::{qwen_text_positions, Qwen3Input, Qwen3Model, Qwen3Session};
use crate::ops::generation_runtime::{GeneratedText, GenerationRequest, TextRuntime, TokenSink};
use std::sync::Arc;

pub(super) fn session(
    model: &Qwen3Model,
    capacity: usize,
    kv: KvFormat,
    compute: ComputePolicy,
) -> Result<Qwen3Session<'_>, String> {
    Qwen3Session::new_with_plan(
        model,
        capacity,
        kv,
        KvLifecycle::Ephemeral,
        compute,
        #[cfg(feature = "vulkan")]
        crate::models::qwen3::trunk::session::DevicePlan::Streaming,
    )
}

pub(super) struct Projectors<'a> {
    pub(super) llm: &'a Qwen3Model,
    pub(super) vision: Option<&'a dyn TensorSource>,
    pub(super) audio: Option<&'a dyn TensorSource>,
}

impl Projectors<'_> {
    pub(super) fn prepare(
        &self,
        mut ids: Vec<u32>,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        frames: Option<&[image::RgbImage]>,
        budget: usize,
    ) -> Result<Prefill, String> {
        if frames.is_some() && !images.is_empty() {
            return Err("MiniCPM-o requires either frames or still images".into());
        }
        if !clips.is_empty() {
            ids = audio::expand(&ids, clips, budget)?;
        }
        if ids.len() > budget {
            return Err("MiniCPM-o prompt exceeds context budget".into());
        }
        let vision = || self.vision.ok_or("Missing MiniCPM-o vision projector");
        let mut prefill = if let Some(frames) = frames {
            video::check_budget(frames.len(), ids.len(), budget)?;
            video::prepare(
                self.llm,
                &self.llm.tokenizer,
                vision()?,
                &ids,
                frames,
                &self.llm.pool,
            )?
        } else if !images.is_empty() {
            super::prepare(
                self.llm,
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
                    .ok_or("MiniCPM-o audio prompts require --audio-mmproj")?,
                &self.llm.pool,
                clips,
            )?;
        }
        Ok(prefill)
    }
}

pub(crate) fn capabilities(
    vision: Option<&dyn TensorSource>,
    audio: Option<&dyn TensorSource>,
) -> Result<Option<crate::models::sophon_realtime::MediaCapabilities>, String> {
    use crate::models::sophon_realtime::MediaCapabilities;
    if let Some(source) = audio {
        audio::validate(source)?;
    }
    Ok(
        (vision.is_some() || audio.is_some()).then_some(MediaCapabilities {
            audio: audio.is_some(),
            video: vision.is_some(),
        }),
    )
}

#[derive(Clone)]
pub(crate) struct Runtime {
    model: Arc<Qwen3Model>,
    options: RuntimeOptions,
}

impl Runtime {
    pub(crate) fn new(options: RuntimeOptions) -> Result<Self, String> {
        let source = options.source.as_ref();
        super::validate(source, &options.tokenizer, options.mmproj.as_deref())?;
        let decoder = super::text_decoder_tokenizer(source, &options.tokenizer)?;
        let model = Qwen3Model::from_source(
            options.source.clone(),
            Arc::new(decoder),
            options.pool.clone(),
        )?;
        let runtime = Self {
            model: Arc::new(model),
            options,
        };
        if runtime.options.compute == ComputePolicy::Vulkan {
            runtime.session()?;
        }
        Ok(runtime)
    }

    fn session(&self) -> Result<Qwen3Session<'_>, String> {
        session(
            &self.model,
            self.context_length(),
            self.options.kv_format,
            self.options.compute,
        )
    }

    fn images(&self, images: &[Vec<u8>]) -> Result<Vec<image::DynamicImage>, String> {
        if !images.is_empty() && self.options.mmproj.is_none() {
            return Err("MiniCPM-o images require --mmproj".into());
        }
        images
            .iter()
            .map(|bytes| crate::app::media::decode_image_bytes(bytes))
            .collect()
    }

    fn with_input<T>(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        run: impl FnOnce(Qwen3Input<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let _scope = self.options.compute.enter_legacy_scope();
        if audio.is_empty() && request.images.is_empty() && request.video.is_none() {
            self.validate_request(&request.token_ids, &[], request.max_new_tokens)?;
            return run(Qwen3Input {
                token_ids: &request.token_ids,
                positions: &qwen_text_positions(request.token_ids.len()),
                embeddings: None,
                deepstack_embeddings: None,
            });
        }
        let input = Projectors {
            llm: &self.model,
            vision: self.options.mmproj.as_deref(),
            audio: self.options.audio_mmproj.as_deref(),
        }
        .prepare(
            request.token_ids.clone(),
            audio,
            &self.images(&request.images)?,
            request.video.as_ref().map(|video| video.frames.as_slice()),
            self.context_length().saturating_sub(request.max_new_tokens),
        )?;
        run(input.as_input())
    }

    fn check_video(&self, request: &GenerationRequest, prompt_len: usize) -> Result<(), String> {
        if self.options.mmproj.is_none() {
            return Err("video input requires --mmproj with the vision component".into());
        }
        if !request.images.is_empty() {
            return Err("MiniCPM-o requires either frames or still images".into());
        }
        let video = request.video.as_ref().ok_or("missing video input")?;
        video::check_budget(
            video.frames.len(),
            prompt_len,
            self.context_length().saturating_sub(request.max_new_tokens),
        )
    }
}

impl TextRuntime for Runtime {
    fn arch(&self) -> &str {
        "qwen3"
    }

    fn context_length(&self) -> usize {
        self.options.capacity_for(self.model.config().n_ctx)
    }

    fn validate_request(&self, ids: &[u32], images: &[Vec<u8>], max: usize) -> Result<(), String> {
        self.preflight_prompt(ids, images, max).map(|_| ())
    }

    fn preflight_prompt(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max: usize,
    ) -> Result<Option<usize>, String> {
        if images.is_empty() {
            super::verify_images(ids, 0)?;
            if ids.len().saturating_add(max) > self.context_length() {
                return Err("MiniCPM-o prompt plus output budget exceeds context".into());
            }
            return Ok(None);
        }
        super::prompt_length(
            &self.options.tokenizer,
            ids,
            &self.images(images)?,
            self.context_length().saturating_sub(max),
        )
        .map(Some)
    }

    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        self.check_video(request, request.token_ids.len())
    }

    fn validate_audio_capability(&self) -> Result<(), String> {
        audio::validate(
            self.options
                .audio_mmproj
                .as_deref()
                .ok_or("MiniCPM-o requires --audio-mmproj")?,
        )
    }

    fn fork_audio_scorer(&self) -> Option<Box<dyn TextRuntime>> {
        self.options.audio_mmproj.as_ref()?;
        Some(Box::new(self.clone()))
    }

    fn validate_audio_request(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<(), String> {
        self.validate_audio_capability()?;
        let ids = audio::expand(
            &request.token_ids,
            audio,
            self.context_length().saturating_sub(request.max_new_tokens),
        )?;
        if request.video.is_some() {
            return self.check_video(request, ids.len());
        }
        self.validate_request(&ids, &request.images, request.max_new_tokens)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.generate_audio(request, &[], sink)
    }

    fn generate_audio(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.with_input(request, audio, |input| {
            self.session()?
                .generate_request(input, request, self.options.prefill_batch_size, sink)
        })
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        self.audio_request_logits(request, &[])
    }

    fn audio_logits(&mut self, ids: &[u32], audio: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        self.audio_request_logits(&GenerationRequest::new(ids.to_vec(), 1), audio)
    }

    fn audio_request_logits(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        self.with_input(request, audio, |input| {
            self.session()?
                .forward_logits(input, self.options.prefill_batch_size)
                .map(|(logits, _)| logits)
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn image_logits(
    source: Arc<dyn TensorSource>,
    vision: &dyn TensorSource,
    image: image::DynamicImage,
    prompt: &str,
    system: Option<&str>,
    threads: usize,
    batch: usize,
    max_context: usize,
) -> Result<(Vec<f32>, std::time::Duration), String> {
    let tokenizer = Arc::new(crate::BPETokenizer::from_gguf_metadata(|k| {
        source.metadata(k).cloned()
    })?);
    super::validate(source.as_ref(), &tokenizer, Some(vision))?;
    let template = crate::prompt::jinja::template_from_source(&|k| source.metadata(k).cloned())
        .ok_or("missing MiniCPM-o template")??;
    let ids = super::prompt::single_turn(&tokenizer, &template, system, prompt, None)?;
    let model = Qwen3Model::from_source(
        source,
        tokenizer,
        Arc::new(crate::ComputePool::new(threads)),
    )?;
    let prepared = Projectors {
        llm: &model,
        vision: Some(vision),
        audio: None,
    }
    .prepare(
        ids,
        &[],
        &[image],
        None,
        max_context.min(model.config().n_ctx),
    )?;
    let mut decoder = session(
        &model,
        prepared.tokens.len(),
        KvFormat::F32,
        ComputePolicy::legacy(),
    )?;
    decoder.forward_logits(prepared.as_input(), batch)
}
