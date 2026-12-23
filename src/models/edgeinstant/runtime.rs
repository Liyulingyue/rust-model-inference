use super::{media, validate_projector, ARCH};
use crate::app::text::RuntimeOptions;
use crate::models::{
    hybrid::HybridTextModel,
    qwen35::trunk::session::resident::{DecoderCache, Output},
};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, TextRuntime, TokenSink,
};
use crate::ops::sampling::{apply_repetition_penalty, sample_llama_cpp};
use rand::{RngCore, SeedableRng};

type SpeechSink<'a> = dyn FnMut(&[f32], usize) -> Result<bool, String> + 'a;

pub(crate) struct Runtime(RuntimeOptions, DecoderCache);

pub(super) fn cache_capacity(opts: &RuntimeOptions, required: usize) -> usize {
    if opts.compute == crate::compute::ComputePolicy::Cpu || required > 2048 {
        return required;
    }
    required
        .max(256)
        .next_power_of_two()
        .min(opts.max_context)
        .max(required)
}

impl Runtime {
    pub(crate) fn new(opts: RuntimeOptions) -> Result<Self, String> {
        if opts.mtp_draft != 0
            || opts.dspark_model.is_some()
            || opts.ngram_draft != 0
            || opts.audio_mmproj.is_some()
        {
            return Err(
                "EdgeInstant uses --mmproj and does not support speculative decoding or --audio-mmproj".into(),
            );
        }
        if opts.tokenizer.vocab_size() != 248320 || opts.tokenizer.eos_id() != Some(248046) {
            return Err("Invalid EdgeInstant tokenizer size or EOS".into());
        }
        for (name, id) in [
            ("im_start", 248045),
            ("im_end", 248046),
            ("vision_start", 248053),
            ("vision_end", 248054),
            ("image_pad", 248056),
            ("video_pad", 248057),
            ("audio_start", 248070),
            ("audio_end", 248071),
            ("audio_pad", 248076),
        ] {
            if opts.tokenizer.token_id(&format!("<|{name}|>")) != Some(id) {
                return Err(format!("Invalid EdgeInstant token {name}"));
            }
        }
        if let Some(m) = &opts.mmproj {
            validate_projector(m.as_ref())?;
        }
        HybridTextModel::from_source(opts.source.as_ref())?;
        opts.compute.check_build()?;
        #[cfg(feature = "vulkan")]
        if opts.compute == crate::compute::ComputePolicy::Vulkan {
            opts.compute.context().map_err(|e| e.to_string())?;
        }
        Ok(Self(opts, DecoderCache::default()))
    }

    fn plan(&self, r: &GenerationRequest, audio: &[Vec<f32>]) -> Result<media::Plan, String> {
        media::Plan::new(&self.0, r, audio)
    }

    pub(super) fn run(
        &self,
        r: &GenerationRequest,
        audio: &[Vec<f32>],
        mut sink: Option<&mut dyn TokenSink>,
        voice: Option<&super::Voice>,
        mut speech: Option<&mut SpeechSink<'_>>,
    ) -> Result<(Vec<f32>, GeneratedText), String> {
        #[cfg(feature = "parity-trace")]
        let _trace = super::outer_trace_scope();
        let plan = self.plan(r, audio)?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::token_ids(
            "edgeinstant.input",
            &plan.ids,
        ));
        let opts = &self.0;
        let mut model = HybridTextModel::from_source(opts.source.as_ref())?;
        let mut embeddings = model.trunk().embed_tokens(&plan.ids)?;
        plan.inject(opts, audio, &mut embeddings, voice)?;
        let cache = voice.map_or(&self.1, |voice| &voice.thinker);
        let mut session = cache.lease(
            &mut model,
            &opts.source,
            cache_capacity(opts, plan.ids.len() + r.max_new_tokens),
            opts.prefill_batch_size,
            opts.pool.clone(),
            opts.compute,
            opts.kv_format,
            Output::Logits,
        )?;
        if speech.is_some() {
            session.enable_streaming()?;
        }
        let mut logits = session.step(&embeddings, plan.ids.len(), &plan.positions)?;
        let mut result = GeneratedText {
            text: String::new(),
            token_ids: Vec::new(),
            finish: Finish::Limit,
        };
        let Some(sink) = sink.as_mut() else {
            if !logits.iter().all(|v| v.is_finite()) {
                return Err("Non-finite Thinker logits".into());
            }
            return Ok((logits, result));
        };
        if speech.is_some() {
            session.enable_hidden_rows(&[16])?;
        }
        let mut decoder = opts.tokenizer.streaming_decoder(false);
        let mut counts = std::collections::HashMap::new();
        let s = &r.sampling;
        let top_p = s.top_p.or(super::RANKED_SAMPLING.top_p).unwrap_or(1.0) as f32;
        let mut rng = rand::rngs::StdRng::seed_from_u64(s.seed.unwrap_or_else(rand::random));
        for step in 0..r.max_new_tokens {
            if logits.iter().any(|x| !x.is_finite()) {
                return Err("Non-finite Thinker logits".into());
            }
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                "edgeinstant.logits",
                None,
                Some(step),
                &[logits.len()],
                &logits,
            ));
            apply_repetition_penalty(&mut logits, &counts, s.repetition_penalty);
            let id =
                sample_llama_cpp(&mut logits, s.top_k, top_p, s.temperature, rng.next_u64()) as u32;
            if Some(id) == opts.tokenizer.eos_id() {
                result.finish = Finish::Eos;
                break;
            }
            *counts.entry(id).or_default() += 1;
            result.token_ids.push(id);
            let chunk = decoder.push(id);
            result.text.push_str(&chunk);
            if !chunk.is_empty() && sink.push_text(&chunk) == Flow::Stop {
                result.finish = Finish::Cancelled;
                break;
            }
            if speech.is_some() || step + 1 < r.max_new_tokens {
                let p = plan.next + step;
                logits = session.step_with_tokens(&[id], &[[p, p, p, 0]])?;
                if let Some(emit) = speech.as_mut() {
                    if !emit(&super::voice::feature(&session, id)?, result.text.len())? {
                        result.finish = Finish::Cancelled;
                        break;
                    }
                }
            }
        }
        if result.finish != Finish::Cancelled {
            let tail = decoder.finish();
            result.text.push_str(&tail);
            if !tail.is_empty() && sink.push_text(&tail) == Flow::Stop {
                result.finish = Finish::Cancelled;
            }
        }
        Ok((logits, result))
    }
}

impl TextRuntime for Runtime {
    fn ranked_sampling(&self) -> RankedSampling {
        super::RANKED_SAMPLING
    }

    fn arch(&self) -> &str {
        ARCH
    }
    fn context_length(&self) -> usize {
        self.0.max_context.min(262144)
    }
    fn validate_request(&self, ids: &[u32], images: &[Vec<u8>], max: usize) -> Result<(), String> {
        self.preflight_prompt(ids, images, max).map(drop)
    }
    fn preflight_prompt(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max: usize,
    ) -> Result<Option<usize>, String> {
        let mut req = GenerationRequest::new(ids.to_vec(), max);
        req.images = images.to_vec();
        self.plan(&req, &[]).map(|plan| Some(plan.ids.len()))
    }
    fn validate_video_request(&self, r: &GenerationRequest) -> Result<(), String> {
        self.plan(r, &[]).map(drop)
    }
    fn validate_audio_capability(&self) -> Result<(), String> {
        self.0
            .mmproj
            .as_ref()
            .map(|_| ())
            .ok_or_else(|| "audio requires --mmproj".into())
    }
    fn validate_audio_request(&self, r: &GenerationRequest, a: &[Vec<f32>]) -> Result<(), String> {
        self.plan(r, a).map(drop)
    }
    fn generate(
        &mut self,
        r: &GenerationRequest,
        s: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.generate_audio(r, &[], s)
    }
    fn generate_audio(
        &mut self,
        r: &GenerationRequest,
        a: &[Vec<f32>],
        s: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        Ok(self.run(r, a, Some(s), None, None)?.1)
    }
    fn logits(&mut self, r: &GenerationRequest) -> Result<Vec<f32>, String> {
        self.audio_request_logits(r, &[])
    }
    fn audio_request_logits(
        &mut self,
        r: &GenerationRequest,
        a: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        Ok(self.run(r, a, None, None, None)?.0)
    }
}
