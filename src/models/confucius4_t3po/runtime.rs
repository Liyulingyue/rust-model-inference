use super::{validate_source, ARCH, STOP, VOCAB};
use crate::app::text::RuntimeOptions;
use crate::core::prefill::checked_prefill_batch_size;
use crate::models::qwen3::{Qwen3Input, Qwen3Model, Qwen3Session};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, SamplingParams, TextRuntime,
    TokenSink,
};
use crate::ops::sampling::{apply_repetition_penalty, greedy_checked};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;
use yoke::{Yoke, Yokeable};

#[derive(Yokeable)]
struct Decoder<'a>(Qwen3Session<'a>);

pub(super) struct Runtime {
    decoder: Yoke<Decoder<'static>, Box<Qwen3Model>>,
    prompt: Vec<u32>,
    batch: usize,
}

fn use_blockwise_k(model: &Qwen3Model) -> bool {
    use crate::core::tensor::GGMLType::{Q4K, Q5K, Q6K};
    #[cfg(target_arch = "aarch64")]
    let supported = crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let supported = false;
    supported
        && model
            .layers()
            .first()
            .is_some_and(|l| matches!(l.wq.ggml_type, Q4K | Q5K | Q6K))
}

impl Runtime {
    pub(super) fn new(options: RuntimeOptions) -> Result<Self, String> {
        if options.mmproj.is_some() || options.audio_mmproj.is_some() {
            return Err("Confucius4-T3PO only supports text".into());
        }
        validate_source(options.source.as_ref())?;
        let tok = &options.tokenizer;
        if tok.add_bos()
            || tok.eos_id() != Some(STOP[1])
            || tok.token_id("<|endoftext|>") != Some(STOP[0])
            || tok.token_id("<|im_start|>") != Some(151644)
            || tok.token_id("<|im_end|>") != Some(STOP[1])
        {
            return Err("invalid Confucius4-T3PO ChatML controls".into());
        }
        let batch = checked_prefill_batch_size(Some(options.prefill_batch_size))?;
        let threads = crate::app::cli::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism().map_or(1, usize::from),
        );
        let pool = if options.pool.n_threads() == threads {
            options.pool
        } else {
            std::sync::Arc::new(crate::core::thread_pool::ComputePool::new(threads))
        };
        let model = Qwen3Model::from_source(options.source, options.tokenizer, pool)?;
        let capacity = options.max_context.min(model.config().n_ctx);
        // The resident Qwen3 graph lacks QKV biases. Offload the seven projections
        // and keep bias, NeoX rotation, attention, KV and LM head on the host.
        let decoder = Yoke::try_attach_to_cart(Box::new(model), |model| {
            let mut session = Qwen3Session::new_with_projection_options(
                model,
                capacity,
                options.kv_format,
                crate::KvLifecycle::Ephemeral,
                options.compute,
                batch,
                true,
            )?;
            // Small reduction differences can change the next Q8_K scale and
            // compound through all 48 layers. Only opt in on supported ARM hosts.
            if use_blockwise_k(model) {
                session.enable_blockwise_k();
            }
            Ok::<_, String>(Decoder(session))
        })?;
        Ok(Self {
            decoder,
            prompt: Vec::new(),
            batch,
        })
    }

    fn forward(&mut self, base: usize, ids: Vec<u32>) -> Result<Vec<f32>, String> {
        let batch = self.batch;
        self.decoder
            .with_mut_return(move |decoder| {
                let positions: Vec<_> = (base..base + ids.len()).map(|p| [p, p, p, 0]).collect();
                let input = Qwen3Input {
                    token_ids: &ids,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: None,
                };
                decoder
                    .0
                    .forward_logits(input, batch)
                    .map(|(logits, _)| logits)
            })
            .inspect_err(|_| {
                self.prompt.clear();
                self.decoder.with_mut(|d| d.0.reset_kv());
            })
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        // A WAIT and its forced flush have the same prompt. Sampling modified a
        // copy, so the original logits can be reused without a second forward.
        let session = &self.decoder.get().0;
        if self.prompt == ids && session.kv_state().seq_len == ids.len() {
            return Ok(session.last_logits().to_vec());
        }
        // A new chunk can change a BPE merge at the old boundary.
        let common = self
            .prompt
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);
        self.prompt.truncate(common);
        self.decoder
            .with_mut_return(move |d| d.0.truncate_kv(common))?;
        let logits = self.forward(common, ids[common..].to_vec())?;
        self.prompt.extend_from_slice(&ids[common..]);
        Ok(logits)
    }
}

pub(super) fn adjust(
    logits: &mut [f32],
    settings: &SamplingParams,
    seen: &HashMap<u32, u32>,
    step: usize,
) -> Result<(), String> {
    for &(token, bias) in &settings.logit_bias {
        let value = logits
            .get_mut(token as usize)
            .ok_or("logit_bias token out of range")?;
        *value += bias;
    }
    apply_repetition_penalty(logits, seen, settings.repetition_penalty);
    if step < settings.min_tokens {
        for id in STOP {
            logits[id as usize] = f32::MIN;
        }
    }
    Ok(())
}

// Transformers retains ties at the top-k boundary. Truncate the nucleus and
// draw from the same distribution, without applying softmax a second time.
pub(super) fn sample(logits: &[f32], settings: &SamplingParams, draw: f64) -> Result<u32, String> {
    let best = greedy_checked(logits)?;
    if settings.temperature == 0.0 {
        return Ok(best);
    }
    let mut ids: Vec<_> = (0..logits.len()).collect();
    let descending = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
    if (1..ids.len()).contains(&settings.top_k) {
        let cutoff = logits[*ids.select_nth_unstable_by(settings.top_k - 1, descending).1];
        ids.retain(|&i| logits[i] >= cutoff);
    }
    ids.sort_unstable_by(descending);
    let mut mass = 0.0;
    let max = f64::from(logits[best as usize]);
    let cdf: Vec<_> = ids
        .iter()
        .map(|&i| {
            mass += ((f64::from(logits[i]) - max) / f64::from(settings.temperature)).exp();
            mass
        })
        .collect();
    let threshold = settings.top_p.unwrap_or(0.8) * mass;
    let last = cdf.partition_point(|&p| p < threshold);
    let target = draw * cdf[last];
    Ok(ids[cdf[..last].partition_point(|&p| p <= target)] as u32)
}

impl TextRuntime for Runtime {
    fn arch(&self) -> &str {
        ARCH
    }
    fn context_length(&self) -> usize {
        self.decoder.get().0.capacity
    }
    fn ranked_sampling(&self) -> RankedSampling {
        RankedSampling {
            top_k: Some(20),
            top_p: Some(0.8),
            seed: true,
        }
    }
    fn validate_request(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        limit: usize,
    ) -> Result<(), String> {
        if !images.is_empty() || ids.is_empty() || ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err(
                "Confucius4-T3PO requires a nonempty text prompt within its vocabulary".into(),
            );
        }
        if ids.len().saturating_add(limit) > self.context_length() {
            return Err(format!(
                "prompt and output budget exceed the {} token context",
                self.context_length()
            ));
        }
        Ok(())
    }
    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        if request.video.is_some() {
            return Err("Confucius4-T3PO only supports text".into());
        }
        self.prefill(&request.token_ids)
    }
    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let settings = &request.sampling;
        if request.max_new_tokens == 0
            || settings.min_tokens > request.max_new_tokens
            || !settings.repetition_penalty.is_finite()
            || settings.repetition_penalty <= 0.0
            || !settings.temperature.is_finite()
            || settings.temperature < 0.0
            || settings
                .logit_bias
                .iter()
                .any(|&(id, bias)| id as usize >= VOCAB || !bias.is_finite())
            || settings.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0))
        {
            return Err("invalid token budget or sampling settings".into());
        }
        let mut logits = self.logits(request)?;
        let mut rng = settings
            .seed
            .map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);
        let mut seen: HashMap<_, _> = request.token_ids.iter().map(|&id| (id, 1)).collect();
        let tokenizer = self.decoder.backing_cart().tokenizer.clone();
        let mut decoder = tokenizer.streaming_decoder(false);
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        for step in 0..request.max_new_tokens {
            adjust(&mut logits, settings, &seen, step)?;
            let id = sample(&logits, settings, rng.gen())?;
            if STOP.contains(&id) {
                finish = Finish::Eos;
                break;
            }
            // Transformers penalizes each distinct prompt/generated ID once.
            seen.insert(id, 1);
            token_ids.push(id);
            let piece = decoder.push(id);
            if !piece.is_empty() {
                text.push_str(&piece);
                if sink.push_text(&piece) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            if step + 1 < request.max_new_tokens {
                logits = self.forward(request.token_ids.len() + step, vec![id])?;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() && finish != Finish::Cancelled {
            text.push_str(&tail);
            if sink.push_text(&tail) == Flow::Stop {
                finish = Finish::Cancelled;
            }
        }
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }
}
