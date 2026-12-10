use super::compute::{add_residual, executor, linear, project, projection, vector, Attention};
use super::{trace, HIDDEN};
use crate::compute::{linear::LinearExecutor, ComputePolicy};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{rms_norm_rows, AttentionSpec, Linear};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::silu_mul_inplace;
use std::sync::Arc;

pub(super) const VOCAB: usize = 103424;
const WIDTH: usize = HIDDEN;
const DIM: usize = 128;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const Q_WIDTH: usize = HEADS * DIM;
const KV_WIDTH: usize = KV_HEADS * DIM;
const MLP: usize = 3072;
const LAYERS: usize = 18;
const EPS: f32 = 1e-5;

struct Layer<'a> {
    attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    qkv: [Linear<'a>; 3],
    out: Linear<'a>,
    gate_up: [Linear<'a>; 2],
    down: Linear<'a>,
}

pub(super) struct Decoder<'a> {
    embedding: Linear<'a>,
    layers: Vec<Layer<'a>>,
    final_norm: Vec<f32>,
    head: Linear<'a>,
}

impl<'a> Decoder<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            let name = format!("model.layers.{index}");
            let weight = |suffix, n_in, n_out| {
                linear(source, &format!("{name}.{suffix}"), n_in, n_out, false)
            };
            layers.push(Layer {
                attention_norm: vector(source, &format!("{name}.input_layernorm.weight"), WIDTH)?,
                ffn_norm: vector(
                    source,
                    &format!("{name}.post_attention_layernorm.weight"),
                    WIDTH,
                )?,
                qkv: [
                    weight("self_attn.q_proj", WIDTH, Q_WIDTH)?,
                    weight("self_attn.k_proj", WIDTH, KV_WIDTH)?,
                    weight("self_attn.v_proj", WIDTH, KV_WIDTH)?,
                ],
                out: weight("self_attn.o_proj", Q_WIDTH, WIDTH)?,
                gate_up: [
                    weight("mlp.gate_proj", WIDTH, MLP)?,
                    weight("mlp.up_proj", WIDTH, MLP)?,
                ],
                down: weight("mlp.down_proj", MLP, WIDTH)?,
            });
        }
        Ok(Self {
            embedding: linear(source, "model.embed_tokens", WIDTH, VOCAB, false)?,
            layers,
            final_norm: vector(source, "model.norm.weight", WIDTH)?,
            head: linear(source, "lm_head", WIDTH, VOCAB, false)?,
        })
    }

    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let mut hidden = vec![0.0; ids.len() * WIDTH];
        for (row, &id) in hidden.chunks_exact_mut(WIDTH).zip(ids) {
            self.embedding.embedding_lookup(id, row)?;
        }
        Ok(hidden)
    }

    pub fn session<'m>(
        &'m self,
        pool: &Arc<ComputePool>,
        attention_pool: &'m rayon::ThreadPool,
        policy: ComputePolicy,
        prefill: usize,
        total: usize,
    ) -> Result<Session<'m, 'a>, String> {
        let mut bindings = Vec::with_capacity(LAYERS * 7);
        for layer in &self.layers {
            bindings.extend([
                &layer.qkv[0],
                &layer.qkv[1],
                &layer.qkv[2],
                &layer.out,
                &layer.gate_up[0],
                &layer.gate_up[1],
                &layer.down,
            ]);
        }
        Ok(Session {
            model: self,
            attention_pool,
            ctx: executor(&bindings, prefill, pool, policy)?,
            // The vocabulary projection runs only on the final row. Keep its
            // device arena separate so prefill does not size it for 128 rows.
            head: executor(&[&self.head], 1, pool, policy)?,
            attention: Attention::new(policy, (prefill * Q_WIDTH, total * KV_WIDTH))?,
            cache: std::array::from_fn(|_| Cache::default()),
            freqs: std::array::from_fn(|i| 500000.0_f32.powf(-((2 * i) as f32) / DIM as f32)),
        })
    }
}

#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub(super) struct Session<'m, 'w> {
    model: &'m Decoder<'w>,
    attention_pool: &'m rayon::ThreadPool,
    ctx: LinearExecutor<'m, 'w>,
    head: LinearExecutor<'m, 'w>,
    attention: Attention,
    cache: [Cache; LAYERS],
    freqs: [f32; DIM / 2],
}

impl Session<'_, '_> {
    pub fn step(&mut self, id: u32, position: usize) -> Result<Vec<f32>, String> {
        self.forward(self.model.embed(&[id])?, &[[position; 3]])
    }

    pub fn forward(
        &mut self,
        mut hidden: Vec<f32>,
        positions: &[[usize; 3]],
    ) -> Result<Vec<f32>, String> {
        let rows = positions.len();
        let rope: Vec<_> = positions
            .iter()
            .map(|pos| text_rope(*pos, &self.freqs))
            .collect();
        for (index, (layer, cache)) in self.model.layers.iter().zip(&mut self.cache).enumerate() {
            let input = rms_norm_rows(&hidden, rows, &layer.attention_norm, EPS)?;
            let [mut q, mut k, v] = project(layer.qkv.each_ref(), &mut self.ctx, &input)?;
            for ((q, k), (cos, sin)) in q
                .chunks_exact_mut(Q_WIDTH)
                .zip(k.chunks_exact_mut(KV_WIDTH))
                .zip(&rope)
            {
                rope_neox_apply_coefficients(q, DIM, cos, sin);
                rope_neox_apply_coefficients(k, DIM, cos, sin);
            }
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let spec = AttentionSpec {
                query_tokens: rows,
                key_tokens: cache.k.len() / KV_WIDTH,
                query_heads: HEADS,
                key_value_heads: KV_HEADS,
                head_dim: DIM,
                causal: true,
                scale: (DIM as f32).sqrt().recip(),
            };
            let mixed =
                self.attention
                    .forward(self.attention_pool, &q, &cache.k, &cache.v, spec)?;
            let output = projection(&layer.out, &mut self.ctx, &mixed)?;
            add_residual(&mut hidden, &output);
            let input = rms_norm_rows(&hidden, rows, &layer.ffn_norm, EPS)?;
            let [gate, mut up] = project(layer.gate_up.each_ref(), &mut self.ctx, &input)?;
            silu_mul_inplace(&gate, &mut up);
            let output = projection(&layer.down, &mut self.ctx, &up)?;
            add_residual(&mut hidden, &output);
            trace(
                "paddleocr_vl.decoder_layer",
                Some(index),
                &[rows, WIDTH],
                &hidden,
            );
        }
        let last = rms_norm_rows(
            &hidden[(rows - 1) * WIDTH..],
            1,
            &self.model.final_norm,
            EPS,
        )?;
        let logits = projection(&self.model.head, &mut self.head, &last)?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite PaddleOCR-VL logits".into());
        }
        trace("paddleocr_vl.logits", None, &[VOCAB], &logits);
        Ok(logits)
    }
}

fn text_rope(pos: [usize; 3], freqs: &[f32; DIM / 2]) -> ([f32; DIM / 2], [f32; DIM / 2]) {
    let mut sin = [0.0; DIM / 2];
    let mut cos = [0.0; DIM / 2];
    // Contiguous [16, 24, 24] across each half of the non-interleaved head.
    for (i, &freq) in freqs.iter().enumerate() {
        let axis = if i < 16 {
            0
        } else if i < 40 {
            1
        } else {
            2
        };
        (sin[i], cos[i]) = (pos[axis] as f32 * freq).sin_cos();
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_rope_sections_are_contiguous() {
        let (_, sin) = text_rope([0, 1, 2], &[1.0; DIM / 2]);
        assert_eq!(sin[..16], [0.0; 16]);
        assert!(sin[16..40].iter().all(|x| (x - 1.0_f32.sin()).abs() < 1e-7));
        assert!(sin[40..].iter().all(|x| (x - 2.0_f32.sin()).abs() < 1e-7));
    }
}
