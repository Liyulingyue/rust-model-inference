use super::{trace, EOS, HIDDEN, VOCAB};
use crate::compute::linear::LinearExecutor;
use crate::compute::ComputePolicy;
use crate::models::unlimited_ocr::decoder::{
    routed_mlp, Mlp, NUM_EXPERTS_PER_TOK, N_ROUTED_EXPERTS,
};
use crate::models::unlimited_ocr::{linear, vector};
use crate::ops::nn::{attention_on_cpu, rms_norm_rows, AttentionSpec, Linear};
use crate::{ops, ComputePool, TensorSource};
use std::sync::Arc;

#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
pub(super) use device::DeviceDecoder;

const HEAD_DIM: usize = 128;
const HEADS: usize = HIDDEN / HEAD_DIM;
const EPS: f32 = 1e-6;
const ROPE_BASE: f32 = 10_000.0;
const EXPERTS: usize = N_ROUTED_EXPERTS;
const DENSE_WIDTH: usize = 6848;
const EXPERT_WIDTH: usize = 896;
const SHARED_WIDTH: usize = 1792;

struct Layer<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    ff: FeedForward<'a>,
}

enum FeedForward<'a> {
    Dense(Mlp<'a>),
    Routed {
        gate: Linear<'a>,
        experts: Vec<Mlp<'a>>,
        shared: Mlp<'a>,
    },
}

#[derive(Default)]
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(super) struct Decoder<'a> {
    pub embedding: Linear<'a>,
    layers: Vec<Layer<'a>>,
    norm: Vec<f32>,
    head: Linear<'a>,
}

impl<'a> Decoder<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mlp = |name: &str, width| {
            Mlp::load(source, name, HIDDEN, width).and_then(Mlp::with_weight_only)
        };
        let mut layers = Vec::with_capacity(12);
        for index in 0..12 {
            let p = format!("model.layers.{index}");
            let a = format!("{p}.self_attn");
            let m = format!("{p}.mlp");
            let projection = |name| {
                linear(source, &format!("{a}.{name}"), HIDDEN, HIDDEN, false)
                    .and_then(Linear::with_weight_only)
            };
            let ff = if index == 0 {
                FeedForward::Dense(mlp(&m, DENSE_WIDTH)?)
            } else {
                FeedForward::Routed {
                    gate: linear(source, &format!("{m}.gate"), HIDDEN, EXPERTS, false)?
                        .with_weight_only()?,
                    experts: (0..EXPERTS)
                        .map(|i| mlp(&format!("{m}.experts.{i}"), EXPERT_WIDTH))
                        .collect::<Result<_, _>>()?,
                    shared: mlp(&format!("{m}.shared_experts"), SHARED_WIDTH)?,
                }
            };
            layers.push(Layer {
                q: projection("q_proj")?,
                k: projection("k_proj")?,
                v: projection("v_proj")?,
                o: projection("o_proj")?,
                input_norm: vector(source, &format!("{p}.input_layernorm.weight"), HIDDEN)?,
                post_norm: vector(
                    source,
                    &format!("{p}.post_attention_layernorm.weight"),
                    HIDDEN,
                )?,
                ff,
            });
        }
        Ok(Self {
            embedding: linear(source, "model.embed_tokens", HIDDEN, VOCAB, false)?,
            layers,
            norm: vector(source, "model.norm.weight", HIDDEN)?,
            head: linear(source, "lm_head", HIDDEN, VOCAB, false)?.with_weight_only()?,
        })
    }

    pub fn executor<'s>(
        &'s self,
        policy: ComputePolicy,
        rows: usize,
        pool: Arc<ComputePool>,
    ) -> Result<LinearExecutor<'s, 'a>, String> {
        let bindings = self
            .layers
            .iter()
            .flat_map(|layer| [&layer.q, &layer.k, &layer.v, &layer.o])
            .map(Linear::binding)
            .collect();
        LinearExecutor::new(policy, bindings, rows, pool).map_err(|e| e.to_string())
    }

    pub fn generate(
        &self,
        pool: &ComputePool,
        executor: &mut LinearExecutor<'_, 'a>,
        hidden: Vec<f32>,
        max_tokens: usize,
    ) -> Result<Vec<u32>, String> {
        let mut cache: Vec<_> = self.layers.iter().map(|_| Cache::default()).collect();
        let mut logits = self.forward(pool, executor, &mut cache, hidden)?;
        let mut output = Vec::new();
        for step in 0..max_tokens {
            let id = ops::argmax_f32(&logits) as u32;
            if id == EOS {
                break;
            }
            output.push(id);
            if step + 1 < max_tokens {
                let mut embedding = vec![0.0; HIDDEN];
                self.embedding.embedding_lookup(id, &mut embedding)?;
                logits = self.forward(pool, executor, &mut cache, embedding)?;
            }
        }
        Ok(output)
    }

    fn forward(
        &self,
        pool: &ComputePool,
        executor: &mut LinearExecutor<'_, 'a>,
        caches: &mut [Cache],
        mut hidden: Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        let rows = hidden.len() / HIDDEN;
        for (index, (layer, cache)) in self.layers.iter().zip(caches).enumerate() {
            let input = rms_norm_rows(&hidden, rows, &layer.input_norm, EPS)?;
            let [mut q, mut k, v] =
                Linear::forward_group([&layer.q, &layer.k, &layer.v], executor, &input, rows)?;
            let position = cache.keys.len() / HIDDEN;
            for (row, (q, k)) in q
                .chunks_exact_mut(HIDDEN)
                .zip(k.chunks_exact_mut(HIDDEN))
                .enumerate()
            {
                ops::rope_neox_inplace(q, position + row, HEAD_DIM, ROPE_BASE);
                ops::rope_neox_inplace(k, position + row, HEAD_DIM, ROPE_BASE);
            }
            cache.keys.extend(k);
            cache.values.extend(v);
            let attend = attention_on_cpu(
                &q,
                &cache.keys,
                &cache.values,
                AttentionSpec {
                    query_tokens: rows,
                    key_tokens: position + rows,
                    query_heads: HEADS,
                    key_value_heads: HEADS,
                    head_dim: HEAD_DIM,
                    causal: true,
                    scale: (HEAD_DIM as f32).sqrt().recip(),
                },
            )?;
            let [attend] = Linear::forward_group([&layer.o], executor, &attend, rows)?;
            ops::vec_add_into(&attend, &mut hidden);

            let input = rms_norm_rows(&hidden, rows, &layer.post_norm, EPS)?;
            let ff = {
                let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
                match &layer.ff {
                    FeedForward::Dense(mlp) => mlp.forward(pool, &input)?,
                    FeedForward::Routed {
                        gate,
                        experts,
                        shared,
                    } => {
                        let scores = gate.forward(pool, &input, rows)?;
                        trace(
                            "usvg.router",
                            Some(index),
                            &[EXPERTS],
                            &scores[(rows - 1) * EXPERTS..],
                        );
                        routed_mlp(pool, &input, &scores, experts, shared, NUM_EXPERTS_PER_TOK)?
                    }
                }
            };
            ops::vec_add_into(&ff, &mut hidden);
            trace(
                "usvg.decoder_layer",
                Some(index),
                &[HIDDEN],
                &hidden[(rows - 1) * HIDDEN..],
            );
        }

        let normalized = rms_norm_rows(&hidden[(rows - 1) * HIDDEN..], 1, &self.norm, EPS)?;
        let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
        let logits = self.head.forward(pool, &normalized, 1)?;
        if logits.iter().any(|value| !value.is_finite()) {
            return Err("Non-finite Unlimited-SVG logits".into());
        }
        trace("usvg.logits", None, &[VOCAB], &logits);
        Ok(logits)
    }
}
