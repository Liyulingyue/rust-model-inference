use super::vision::{self, Vision};
use super::{
    trunk::{Model, Session},
    ARCH,
};
use crate::app::text::RuntimeOptions;
use crate::core::prefill::checked_prefill_batch_size;
use crate::core::tensor::MetaValue;
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, TextRuntime, TokenSink,
    VideoInput,
};
use crate::ops::sampling::{apply_repetition_penalty, greedy_checked, sample_llama_cpp};
use rand::{rngs::StdRng, RngCore, SeedableRng};
use std::{collections::HashMap, io::Cursor, ops::Range, sync::Arc};

pub(super) struct Runtime {
    model: Model<'static>,
    vision: Option<Vision<'static>>,
    markers: Markers,
    options: RuntimeOptions,
    context: usize,
    top_k: usize,
    top_p: f64,
    eos: u32,
    eot: u32,
}

impl Runtime {
    pub(super) fn new(mut options: RuntimeOptions) -> Result<Self, String> {
        checked_prefill_batch_size(Some(options.prefill_batch_size))?;
        if options.audio_mmproj.is_some() {
            return Err("Muse Glimmer does not accept an audio projector".into());
        }
        if options.mtp_draft > 0 || options.dspark_model.is_some() || options.ngram_draft > 0 {
            return Err("Muse Glimmer speculators are unsupported".into());
        }
        let eos = options
            .tokenizer
            .eos_id()
            .ok_or("Muse Glimmer requires an EOS token")?;
        let eot = options
            .source
            .metadata("tokenizer.ggml.eot_token_id")
            .and_then(MetaValue::to_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| options.tokenizer.token_str(n) == "<|eot|>")
            .ok_or("Muse Glimmer requires tokenizer.ggml.eot_token_id for <|eot|>")?;
        let model = Model::load(options.source.as_ref(), options.tokenizer.vocab_size())?;
        if options.max_context == 0 {
            return Err("Muse Glimmer requires a positive context limit".into());
        }
        let context = model.cfg.context.min(options.max_context);
        let markers = Markers::load(&options.tokenizer)?;
        let vision = options
            .mmproj
            .as_deref()
            .map(|source| Vision::load(source, model.cfg.hidden))
            .transpose()?;
        let threads = crate::app::cli::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism().map_or(1, usize::from),
        );
        // SAFETY: options retains both immutable tensor sources and drops after their weights.
        let model: Model<'static> = unsafe { std::mem::transmute(model) };
        let vision: Option<Vision<'static>> = unsafe { std::mem::transmute(vision) };
        if threads != options.pool.n_threads() {
            options.pool = Arc::new(crate::core::thread_pool::ComputePool::new(threads));
        }
        if options.compute == crate::compute::ComputePolicy::Vulkan {
            let exec = model.executor(options.compute, options.pool.clone(), 1)?;
            if !exec.uses_vulkan() {
                return Err("Muse Glimmer Vulkan projections need a usable device".into());
            }
            if let Some(vision) = &vision {
                vision.executor(options.compute, options.pool.clone())?;
            }
        }
        let (top_k, top_p) = crate::models::llama::trunk::sample_defaults(options.source.as_ref());
        options.prefill_batch_size = options.prefill_batch_size.min(context);
        Ok(Self {
            model,
            vision,
            markers,
            options,
            context,
            top_k,
            top_p: f64::from(top_p),
            eos,
            eot,
        })
    }

    fn session(&self, capacity: usize, rows: usize) -> Result<Session<'_, 'static>, String> {
        Session::new(
            &self.model,
            self.options.compute,
            self.options.kv_format,
            self.options.pool.clone(),
            self.options.prefill_batch_size.min(rows),
            capacity,
        )
    }
}

impl TextRuntime for Runtime {
    fn arch(&self) -> &str {
        ARCH
    }

    fn context_length(&self) -> usize {
        self.context
    }

    fn ranked_sampling(&self) -> RankedSampling {
        RankedSampling {
            top_k: Some(self.top_k),
            top_p: Some(self.top_p),
            seed: true,
        }
    }

    fn validate_request(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        self.plan(ids, images, None, max_new_tokens).map(|_| ())
    }

    fn preflight_prompt(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<Option<usize>, String> {
        self.plan(ids, images, None, max_new_tokens)
            .map(|plan| Some(plan.ids.len()))
    }

    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        self.plan(
            &request.token_ids,
            &request.images,
            request.video.as_deref(),
            request.max_new_tokens,
        )
        .map(|_| ())
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        let plan = self.plan(
            &request.token_ids,
            &request.images,
            request.video.as_deref(),
            0,
        )?;
        let patches = self.encode(&plan, request)?;
        trace_ids("muse-glimmer.prompt_ids", &plan.ids);
        self.session(plan.ids.len(), plan.ids.len())?
            .forward(&plan.ids, &patches)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let plan = self.plan(
            &request.token_ids,
            &request.images,
            request.video.as_deref(),
            request.max_new_tokens,
        )?;
        let sampling = &request.sampling;
        let top_p = sampling.top_p.unwrap_or(self.top_p);
        if !(top_p > 0.0 && top_p <= 1.0)
            || !sampling.temperature.is_finite()
            || sampling.temperature < 0.0
            || !sampling.repetition_penalty.is_finite()
            || sampling.repetition_penalty <= 0.0
        {
            return Err("Invalid Muse Glimmer sampling parameters".into());
        }
        let mut generated = GeneratedText {
            text: String::new(),
            token_ids: Vec::new(),
            finish: Finish::Limit,
        };
        if request.max_new_tokens == 0 {
            return Ok(generated);
        }
        let patches = self.encode(&plan, request)?;
        let mut session = self.session(plan.ids.len() + request.max_new_tokens, plan.ids.len())?;
        let mut stream = self.options.tokenizer.streaming_decoder(true);
        let mut rng = StdRng::seed_from_u64(sampling.seed.unwrap_or_else(rand::random));
        let mut counts = HashMap::new();
        trace_ids("muse-glimmer.prompt_ids", &plan.ids);
        let mut logits = session.forward(&plan.ids, &patches)?;
        for step in 0..request.max_new_tokens {
            apply_repetition_penalty(&mut logits, &counts, sampling.repetition_penalty);
            let best = greedy_checked(&logits)?;
            let id = if sampling.temperature == 0.0 {
                best
            } else {
                sample_llama_cpp(
                    &mut logits,
                    sampling.top_k,
                    top_p as f32,
                    sampling.temperature,
                    rng.next_u64(),
                ) as u32
            };
            trace_ids("muse-glimmer.generated_id", &[id]);
            if id == self.eos || id == self.eot {
                generated.finish = Finish::Eos;
                break;
            }
            generated.token_ids.push(id);
            *counts.entry(id).or_insert(0) += 1;
            let chunk = stream.push(id);
            generated.text.push_str(&chunk);
            if !chunk.is_empty() && sink.push_text(&chunk) == Flow::Stop {
                generated.finish = Finish::Cancelled;
                return Ok(generated);
            }
            if step + 1 < request.max_new_tokens {
                logits = session.forward(&[id], &[])?;
            }
        }
        let tail = stream.finish();
        generated.text.push_str(&tail);
        if !tail.is_empty() && sink.push_text(&tail) == Flow::Stop {
            generated.finish = Finish::Cancelled;
        }
        Ok(generated)
    }
}

fn trace_ids(name: &str, values: &[u32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::token_ids(name, values));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, values);
}

struct Markers {
    patch: u32,
    video: u32,
    image_start: u32,
    image_end: u32,
    video_start: u32,
    video_end: u32,
    separator: u32,
}

impl Markers {
    fn load(tokenizer: &crate::core::tokenizer::BPETokenizer) -> Result<Self, String> {
        let id = |token| {
            tokenizer
                .token_id(token)
                .ok_or_else(|| format!("Muse Glimmer tokenizer is missing {token}"))
        };
        Ok(Self {
            patch: id("<|patch|>")?,
            video: id("<|video|>")?,
            image_start: id("<|image_start|>")?,
            image_end: id("<|image_end|>")?,
            video_start: id("<|vid_start|>")?,
            video_end: id("<|vid_end|>")?,
            separator: id("<|vid_frame_separator|>")?,
        })
    }
}

enum Attachment {
    Image(usize),
    Pair(usize),
}

struct Plan {
    ids: Vec<u32>,
    media: Vec<(Range<usize>, Attachment)>,
}

impl Runtime {
    fn plan(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        video: Option<&VideoInput>,
        max_new: usize,
    ) -> Result<Plan, String> {
        let Markers {
            patch,
            video: video_marker,
            image_start,
            image_end,
            video_start,
            video_end,
            separator,
        } = self.markers;
        if ids.is_empty()
            || ids
                .iter()
                .any(|&id| id as usize >= self.options.tokenizer.vocab_size())
        {
            return Err("Muse Glimmer requires nonempty prompt IDs within its vocabulary".into());
        }
        check_budget(ids.len(), max_new, self.context)?;
        let image_count = ids.iter().filter(|&&id| id == patch).count();
        let video_count = ids.iter().filter(|&&id| id == video_marker).count();
        if image_count != images.len() || video_count != usize::from(video.is_some()) {
            return Err(
                "Muse Glimmer prompt placeholders must match attached images and video".into(),
            );
        }
        if (image_count > 0 || video_count > 0) && self.vision.is_none() {
            return Err("Muse Glimmer image or video input requires --mmproj".into());
        }
        let mut plan = Plan {
            ids: Vec::with_capacity(ids.len()),
            media: Vec::new(),
        };
        let append = |plan: &mut Plan, count, attachment| -> Result<(), String> {
            let start = plan.ids.len();
            let end = start
                .checked_add(count)
                .ok_or("Muse Glimmer media token count overflow")?;
            check_budget(end, max_new, self.context)?;
            plan.ids.resize(end, patch);
            plan.media.push((start..end, attachment));
            Ok(())
        };
        let mut image_index = 0;
        for &id in ids {
            if id == patch {
                let (w, h) = image_reader(&images[image_index])?
                    .into_dimensions()
                    .map_err(|e| format!("Invalid Muse Glimmer image: {e}"))?;
                plan.ids.push(image_start);
                append(
                    &mut plan,
                    vision::output_rows(w, h, false)?,
                    Attachment::Image(image_index),
                )?;
                plan.ids.push(image_end);
                image_index += 1;
            } else if id == video_marker {
                let video = video.ok_or("Missing attached video")?;
                let groups = video.frames.len().div_ceil(2);
                if groups == 0
                    || video.timestamps.len() != groups
                    || video.timestamps.iter().any(|t| !t.is_finite() || *t < 0.0)
                {
                    return Err(
                        "Muse Glimmer requires one timestamp per pair of video frames".into(),
                    );
                }
                plan.ids.push(video_start);
                for (index, frames) in video.frames.chunks(2).enumerate() {
                    if index > 0 {
                        plan.ids.push(separator);
                    }
                    plan.ids.extend(self.options.tokenizer.encode(
                        &format!("Time: {:.1}s", video.timestamps[index]),
                        crate::core::tokenizer::EncodeOptions {
                            add_special: false,
                            parse_special: false,
                        },
                    ));
                    let (w, h) = frames[0].dimensions();
                    if frames.iter().any(|frame| frame.dimensions() != (w, h)) {
                        return Err("Muse Glimmer video frame pair has different dimensions".into());
                    }
                    append(
                        &mut plan,
                        vision::output_rows(w, h, true)?,
                        Attachment::Pair(index),
                    )?;
                }
                plan.ids.push(video_end);
            } else {
                plan.ids.push(id);
            }
        }
        check_budget(plan.ids.len(), max_new, self.context)?;
        Ok(plan)
    }

    fn encode(
        &self,
        plan: &Plan,
        request: &GenerationRequest,
    ) -> Result<Vec<(Range<usize>, Vec<f32>)>, String> {
        let Some(vision) = self.vision.as_ref().filter(|_| !plan.media.is_empty()) else {
            return Ok(Vec::new());
        };
        let mut exec = vision.executor(self.options.compute, self.options.pool.clone())?;
        plan.media
            .iter()
            .map(|(span, item)| {
                let values = match *item {
                    Attachment::Image(index) => {
                        let mut reader = image_reader(&request.images[index])?;
                        let mut limits = image::Limits::default();
                        limits.max_image_width = Some(16_384);
                        limits.max_image_height = Some(16_384);
                        limits.max_alloc = Some(256 * 1024 * 1024);
                        reader.limits(limits);
                        let image = reader
                            .decode()
                            .map_err(|e| format!("Invalid Muse Glimmer image: {e}"))?
                            .into_rgb8();
                        vision.encode(&mut exec, &image, None)?
                    }
                    Attachment::Pair(index) => {
                        let video = request.video.as_ref().ok_or("Missing attached video")?;
                        let first = &video.frames[index * 2];
                        vision.encode(
                            &mut exec,
                            first,
                            Some(video.frames.get(index * 2 + 1).unwrap_or(first)),
                        )?
                    }
                };
                if values.len() != span.len().saturating_mul(self.model.cfg.hidden) {
                    return Err(
                        "Muse Glimmer projector produced an invalid number of embeddings".into(),
                    );
                }
                Ok((span.clone(), values))
            })
            .collect()
    }
}

fn check_budget(ids: usize, max_new: usize, context: usize) -> Result<(), String> {
    if ids.checked_add(max_new).is_none_or(|n| n > context) {
        return Err(format!("Muse Glimmer prompt ({ids} tokens) plus {max_new} new tokens exceeds the {context}-token context"));
    }
    Ok(())
}

fn image_reader(bytes: &[u8]) -> Result<image::ImageReader<Cursor<&[u8]>>, String> {
    image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("Invalid Muse Glimmer image: {e}"))
}
