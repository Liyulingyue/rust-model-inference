use super::{
    session::{Prediction, Session},
    tool_xml::OutputDecoder,
    weights::Model,
    ARCH,
};
use crate::app::text::RuntimeOptions;
use crate::compute::ComputePolicy;
use crate::core::prefill::checked_prefill_batch_size;
use crate::core::scratchpad::KvFormat;
use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::ops::generation_runtime::{
    stop_after_sample, Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, StepAction,
    TextRuntime, TokenSink,
};
use crate::ops::sampling::{apply_repetition_penalty, greedy_checked};
use crate::prompt::jinja::JinjaChatTemplate;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) fn load_template(
    source: &dyn TensorSource,
    template_override: Option<(&str, &str)>,
) -> Result<JinjaChatTemplate, String> {
    if let Some((template, origin)) = template_override {
        return JinjaChatTemplate::compile_huggingface(template, origin);
    }
    let template = source
        .metadata("tokenizer.chat_template")
        .and_then(MetaValue::to_string_val)
        .ok_or("MiniCPM5 requires a GGUF chat template or --chat-template-file")?;
    JinjaChatTemplate::compile_huggingface(template, "MiniCPM5 GGUF tokenizer.chat_template")
}

pub(crate) struct MiniCpm5Runtime {
    model: Model,
    tokenizer: Arc<BPETokenizer>,
    pool: Arc<ComputePool>,
    kv_format: KvFormat,
    policy: ComputePolicy,
    context: usize,
    batch: usize,
    default_top_p: f32,
}

impl MiniCpm5Runtime {
    pub(crate) fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        if options.mmproj.is_some() || options.audio_mmproj.is_some() {
            return Err("MiniCPM5 is text-only and does not support projector components".into());
        }
        if options.mtp_draft > 0 || options.dspark_model.is_some() || options.ngram_draft > 0 {
            return Err("MiniCPM5 does not support speculative decoding in this runtime".into());
        }
        if options.max_context == 0 {
            return Err("MiniCPM5 requires a nonzero context limit".into());
        }
        if options.tokenizer.eos_id().is_none()
            || options.tokenizer.token_id("<|im_end|>").is_none()
        {
            return Err("MiniCPM5 requires EOS and <|im_end|> in its GGUF tokenizer".into());
        }
        let batch = checked_prefill_batch_size(Some(options.prefill_batch_size))?;
        // Keep the original f32 threshold for the model's default sampler.
        let default_top_p = options
            .source
            .metadata("general.sampling.top_p")
            .and_then(MetaValue::to_f64)
            .filter(|&p| p > 0.0 && p <= 1.0)
            .unwrap_or(0.95) as f32;
        let model = Model::load(options.source, options.tokenizer.vocab_size())?;
        let context = model.config.context.min(options.max_context);
        // A shared pool built from --threads 0 is serial. Resolve MiniCPM5's
        // automatic thread count here and reuse a suitably sized pool.
        let threads = crate::app::cli::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism().map_or(1, usize::from),
        );
        let pool = if options.pool.n_threads() == threads {
            options.pool
        } else {
            Arc::new(ComputePool::new(threads))
        };
        if options.compute == ComputePolicy::Vulkan {
            // Check eligibility at startup, without uploading the weights.
            Session::check_vulkan(&model, pool.clone())?;
        }
        Ok(Self {
            model,
            tokenizer: options.tokenizer,
            pool,
            kv_format: options.kv_format,
            policy: options.compute,
            context,
            batch,
            default_top_p,
        })
    }

    fn session(&self, capacity: usize, prompt_len: usize) -> Result<Session<'_>, String> {
        Session::new(
            &self.model,
            self.pool.clone(),
            self.policy,
            self.kv_format,
            capacity,
            self.batch.min(prompt_len),
        )
    }
}

impl TextRuntime for MiniCpm5Runtime {
    fn arch(&self) -> &str {
        ARCH
    }

    fn context_length(&self) -> usize {
        self.context
    }

    fn ranked_sampling(&self) -> RankedSampling {
        RankedSampling {
            top_k: Some(0),
            top_p: Some(f64::from(self.default_top_p)),
            seed: true,
        }
    }

    fn validate_request(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        if !images.is_empty() {
            return Err("MiniCPM5 does not support image input".into());
        }
        if ids.is_empty()
            || ids
                .iter()
                .any(|&id| id as usize >= self.tokenizer.vocab_size())
        {
            return Err("MiniCPM5 requires nonempty prompt IDs within its vocabulary".into());
        }
        if ids
            .len()
            .checked_add(max_new_tokens)
            .is_none_or(|n| n > self.context)
        {
            return Err(format!("MiniCPM5 prompt ({} tokens) plus {max_new_tokens} new tokens exceeds the {}-token context", ids.len(), self.context));
        }
        Ok(())
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        self.validate_request(&request.token_ids, &request.images, 0)?;
        if request.video.is_some() {
            return Err("MiniCPM5 does not support video input".into());
        }
        trace_ids("minicpm5_moe.prompt_ids", &request.token_ids);
        self.session(request.token_ids.len(), request.token_ids.len())?
            .prefill(&request.token_ids)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        if request.video.is_some() {
            return Err("MiniCPM5 does not support video input".into());
        }
        let sampling = &request.sampling;
        if !sampling.temperature.is_finite()
            || sampling.temperature < 0.0
            || !sampling.repetition_penalty.is_finite()
            || sampling.repetition_penalty <= 0.0
        {
            return Err("invalid MiniCPM5 sampling parameters".into());
        }
        let top_p = match sampling.top_p {
            Some(p) if p > 0.0 && p <= 1.0 => p,
            Some(_) => return Err("top_p must be a finite number in (0, 1]".into()),
            None => f64::from(self.default_top_p),
        };
        let mut generated = GeneratedText {
            text: String::new(),
            token_ids: Vec::new(),
            finish: Finish::Limit,
        };
        if request.max_new_tokens == 0 {
            return Ok(generated);
        }
        let mut session = self.session(
            request.token_ids.len() + request.max_new_tokens,
            request.token_ids.len(),
        )?;
        trace_ids("minicpm5_moe.prompt_ids", &request.token_ids);
        let eos_id = self.tokenizer.eos_id();
        let im_end = self.tokenizer.token_id("<|im_end|>");
        let mut stream = OutputDecoder::new(&self.tokenizer);
        let mut counts = HashMap::new();
        let mut rng = StdRng::seed_from_u64(sampling.seed.unwrap_or_else(rand::random));
        for step in 0..request.max_new_tokens {
            let tokens = if step == 0 {
                &request.token_ids[..]
            } else {
                &generated.token_ids[step - 1..]
            };
            let draw = rng.gen();
            #[cfg(feature = "vulkan")]
            let device_sample = {
                use crate::vulkan::ops::{DeviceSampling, RepetitionUpdate};
                let repetition = if sampling.repetition_penalty == 1.0 {
                    RepetitionUpdate::Disabled
                } else if step == 0 {
                    RepetitionUpdate::Initialize
                } else {
                    let id = tokens[0];
                    RepetitionUpdate::Token {
                        id,
                        factor: sampling.repetition_penalty.powi(counts[&id] as i32),
                    }
                };
                DeviceSampling {
                    temperature: sampling.temperature,
                    top_k: sampling.top_k,
                    top_p,
                    draw,
                    repetition,
                }
            };
            let prediction = session.predict(
                tokens,
                #[cfg(feature = "vulkan")]
                Some(device_sample),
            )?;
            let id = match prediction {
                #[cfg(feature = "vulkan")]
                Prediction::Token(id) => id,
                Prediction::Logits(mut logits) => {
                    apply_repetition_penalty(&mut logits, &counts, sampling.repetition_penalty);
                    sample(&logits, sampling.temperature, sampling.top_k, top_p, draw)?
                }
            };
            trace_ids("minicpm5_moe.generated_id", &[id]);
            if stop_after_sample(id, step, request.max_new_tokens, false, eos_id, im_end)
                == StepAction::StopEos
            {
                generated.finish = Finish::Eos;
                break;
            }
            *counts.entry(id).or_insert(0) += 1;
            generated.token_ids.push(id);
            let chunk = stream.push(id);
            if !chunk.is_empty() {
                generated.text.push_str(&chunk);
                if sink.push_text(&chunk) == Flow::Stop {
                    generated.finish = Finish::Cancelled;
                    break;
                }
            }
        }
        if generated.finish != Finish::Cancelled {
            let tail = stream.finish();
            if !tail.is_empty() {
                generated.text.push_str(&tail);
                if sink.push_text(&tail) == Flow::Stop {
                    generated.finish = Finish::Cancelled;
                }
            }
        }
        Ok(generated)
    }
}

pub(super) fn sample(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f64,
    draw: f64,
) -> Result<u32, String> {
    let best = greedy_checked(logits)?;
    if temperature == 0.0 || top_k == 1 {
        return Ok(best);
    }
    let peak = f64::from(logits[best as usize]);
    let mut candidates: Vec<_> = logits.iter().copied().enumerate().collect();
    let truncate = top_k > 0 && top_k < logits.len();
    if top_p < 1.0 || truncate {
        candidates.sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
        if truncate {
            candidates.truncate(top_k);
        }
    }
    if top_p < 1.0 {
        let mass = |logit: f32| (f64::from(logit) - peak).exp();
        let total = if truncate {
            candidates
                .iter()
                .map(|&(_, value)| mass(value))
                .sum::<f64>()
        } else {
            logits.iter().copied().map(mass).sum::<f64>()
        };
        let target = top_p * total;
        let mut cumulative = 0.0;
        if let Some(last) = candidates.iter().position(|&(_, logit)| {
            cumulative += mass(logit);
            cumulative >= target
        }) {
            candidates.truncate(last + 1);
        }
    }
    // Apply temperature to the retained logits. Shifting first keeps the
    // exponent bounded even for a very small positive temperature.
    let weights: Vec<_> = candidates
        .iter()
        .map(|&(_, logit)| ((f64::from(logit) - peak) / f64::from(temperature)).exp())
        .collect();
    let mut target = draw * weights.iter().sum::<f64>();
    for (&(id, _), weight) in candidates.iter().zip(weights) {
        if target < weight {
            return Ok(id as u32);
        }
        target -= weight;
    }
    Ok(best)
}

fn trace_ids(name: &str, values: &[u32]) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::report(crate::parity_trace::token_ids(name, values));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, values);
}

#[cfg(all(test, target_endian = "little"))]
mod tests {
    use super::super::tests::runtime_options;
    use super::*;
    use crate::ops::generation_runtime::CollectSink;

    #[test]
    fn runtime_resolves_zero_threads_and_reuses_an_explicit_pool() {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let options = runtime_options(0, None);
        assert_eq!(options.pool.n_threads(), 1);
        let runtime = MiniCpm5Runtime::new(options).unwrap();
        assert_eq!(
            runtime.pool.n_threads(),
            crate::app::resolve_thread_count(0, available)
        );
        drop(runtime);

        let explicit = crate::app::cli::DEFAULT_THREAD_CAP + 1;
        let options = runtime_options(explicit, None);
        let pool = options.pool.clone();
        let runtime = MiniCpm5Runtime::new(options).unwrap();
        assert!(Arc::ptr_eq(&runtime.pool, &pool));
        assert_eq!(runtime.pool.n_threads(), explicit);
    }

    #[test]
    fn runtime_uses_explicit_nucleus_or_gguf_default_and_preserves_greedy_tokens() {
        let options = runtime_options(1, Some(0.25));
        let mut runtime = MiniCpm5Runtime::new(options).unwrap();
        assert_eq!(
            runtime.ranked_sampling(),
            RankedSampling {
                top_k: Some(0),
                top_p: Some(0.25),
                seed: true,
            }
        );
        let mut request = GenerationRequest::new(vec![0], 1);
        let seed = (0..1000)
            .find(|&seed| (0.7..0.75).contains(&StdRng::seed_from_u64(seed).gen::<f64>()))
            .unwrap();
        request.sampling.seed = Some(seed);
        // The generic request defaults to top_k=1. Exercise both that
        // greedy contract and the unrestricted CLI/HTTP default below.
        assert_eq!(
            runtime
                .generate(&request, &mut CollectSink::default())
                .unwrap()
                .token_ids,
            [0]
        );
        request.sampling.top_k = 0;
        let mut run = |temperature, top_p| {
            request.sampling.temperature = temperature;
            request.sampling.top_p = top_p;
            runtime.generate(&request, &mut CollectSink::default())
        };

        for (top_p, token) in [(None, 2), (Some(0.01), 0), (Some(1.0), 8)] {
            assert_eq!(run(1.0, top_p).unwrap().token_ids, [token]);
            assert_eq!(run(0.0, top_p).unwrap().token_ids, [0]);
        }
        for invalid in [0.0, -0.1, 1.01, f64::INFINITY, f64::NAN] {
            assert!(run(1.0, Some(invalid)).unwrap_err().starts_with("top_p"));
        }

        for metadata in [None, Some(-0.1)] {
            let options = runtime_options(1, metadata);
            let mut runtime = MiniCpm5Runtime::new(options).unwrap();
            assert_eq!(runtime.ranked_sampling().top_p, Some(f64::from(0.95_f32)));
            request.sampling.top_p = None;
            assert_eq!(
                runtime
                    .generate(&request, &mut CollectSink::default())
                    .unwrap()
                    .token_ids,
                [8]
            );
        }
    }
}
