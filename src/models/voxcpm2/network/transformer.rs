use super::config::StackShape;
use super::{linear, load_values, Executor};
#[cfg(feature = "vulkan")]
pub(super) mod device;
use crate::core::tensor::TensorSource;
use crate::ops::nn::{attention_on_cpu, AttentionSpec, Linear};
use crate::ops::rope::neox::rope_neox_inplace_scalar;
use crate::ops::{silu_mul_inplace, vec_add_into};

pub(super) struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub(super) fn build(
        capacity: usize,
        head_dim: usize,
        theta: f32,
        factors: &[f32],
        magnitude: f32,
    ) -> Self {
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(capacity * half);
        let mut sin = Vec::with_capacity(capacity * half);
        let frequencies: Vec<_> = factors
            .iter()
            .enumerate()
            .map(|(pair, factor)| {
                let inv_freq = theta.powf((pair * 2) as f32 / head_dim as f32).recip();
                (inv_freq, factor.recip())
            })
            .collect();
        for position in 0..capacity {
            for &(inv_freq, divisor) in &frequencies {
                let angle = (position as f32 * divisor) * inv_freq;
                let (s, c) = super::sin_cos(angle);
                cos.push(c * magnitude);
                sin.push(s * magnitude);
            }
        }
        Self { cos, sin }
    }

    pub(super) fn apply(&self, x: &mut [f32], width: usize, head_dim: usize, offset: usize) {
        let half = head_dim / 2;
        for (token, x) in x.chunks_exact_mut(width).enumerate() {
            let start = (offset + token) * half;
            // Upstream multiplies both halves before adding. The fused
            // rotation rounds differently near the FSQ decision boundaries.
            rope_neox_inplace_scalar(
                x,
                width / head_dim,
                head_dim,
                &self.cos[start..start + half],
                &self.sin[start..start + half],
            );
        }
    }
}

struct Block<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AttentionMode {
    Causal,
    Bidirectional,
}

pub(super) struct Stack<'a> {
    attention: AttentionMode,
    shape: StackShape,
    blocks: Vec<Block<'a>>,
    norm: Vec<f32>,
}

impl<'a> Stack<'a> {
    pub(super) fn load(
        source: &'a dyn TensorSource,
        name: &str,
        shape: StackShape,
        attention: AttentionMode,
    ) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(shape.layers);
        for i in 0..shape.layers {
            let prefix = format!("{name}.layers.{i}");
            let attn = |key: &str, input, output| {
                linear(
                    source,
                    &format!("{prefix}.self_attn.{key}_proj"),
                    input,
                    output,
                    false,
                )
            };
            let mlp = |key: &str, input, output| {
                linear(
                    source,
                    &format!("{prefix}.mlp.{key}_proj"),
                    input,
                    output,
                    false,
                )
            };
            let dims = &[shape.width as u64];
            blocks.push(Block {
                q: attn("q", shape.width, shape.q_width())?,
                k: attn("k", shape.width, shape.kv_width())?,
                v: attn("v", shape.width, shape.kv_width())?,
                o: attn("o", shape.q_width(), shape.width)?,
                gate: mlp("gate", shape.width, shape.ffn)?,
                up: mlp("up", shape.width, shape.ffn)?,
                down: mlp("down", shape.ffn, shape.width)?,
                attn_norm: load_values(source, &format!("{prefix}.input_layernorm.weight"), dims)?,
                ffn_norm: load_values(
                    source,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                    dims,
                )?,
            });
        }
        let norm = load_values(
            source,
            &format!("{name}.norm.weight"),
            &[shape.width as u64],
        )?;
        Ok(Self {
            attention,
            shape,
            blocks,
            norm,
        })
    }

    pub(super) fn linears<'s>(&'s self, linears: &mut Vec<&'s Linear<'a>>) {
        for block in &self.blocks {
            linears.extend([
                &block.q,
                &block.k,
                &block.v,
                &block.o,
                &block.gate,
                &block.up,
                &block.down,
            ]);
        }
    }

    pub(super) fn cache(&self) -> Vec<Kv> {
        (0..self.blocks.len()).map(|_| Kv::default()).collect()
    }

    /// Each local-encoder/DiT batch element attends only to its own rows.
    /// Causal stacks keep one request's append-only, token-major F32 KV.
    pub(super) fn forward(
        &self,
        exec: &mut Executor<'_, 'a>,
        mut hidden: Vec<f32>,
        tokens: usize,
        batch: usize,
        rope: Option<&Rope>,
        mut cache: Option<&mut [Kv]>,
    ) -> Result<Vec<f32>, String> {
        let causal = self.attention == AttentionMode::Causal;
        if causal != cache.is_some()
            || causal && batch != 1
            || cache
                .as_ref()
                .is_some_and(|kv| kv.len() != self.blocks.len())
        {
            return Err("VoxCPM2 attention mode, batch and KV cache do not agree".into());
        }
        let exec = match exec {
            Executor::Linear(exec) => exec,
            #[cfg(feature = "vulkan")]
            Executor::Resident(run) => {
                return run.forward(self, hidden, tokens, batch, rope, causal)
            }
        };
        let rows = tokens * batch;
        let shape = self.shape;
        let q_width = shape.q_width();
        let kv_width = shape.kv_width();
        let offset = cache
            .as_ref()
            .map_or(0, |cache| cache[0].k.len() / kv_width);
        for (index, block) in self.blocks.iter().enumerate() {
            let norm = rms_norm_rows(&hidden, rows, &block.attn_norm, shape.epsilon)?;
            let [mut q, mut k, v] =
                Linear::forward_group([&block.q, &block.k, &block.v], exec, &norm, rows)?;
            if let Some(rope) = rope {
                for q in q.chunks_exact_mut(tokens * q_width) {
                    rope.apply(q, q_width, shape.head_dim, offset);
                }
                for k in k.chunks_exact_mut(tokens * kv_width) {
                    rope.apply(k, kv_width, shape.head_dim, offset);
                }
            }
            let spec = AttentionSpec {
                query_tokens: tokens,
                key_tokens: offset + tokens,
                query_heads: shape.heads,
                key_value_heads: shape.kv_heads,
                head_dim: shape.head_dim,
                causal,
                scale: (shape.head_dim as f32).sqrt().recip(),
            };
            let attn = if let Some(cache) = cache.as_mut() {
                let kv = &mut cache[index];
                kv.k.extend_from_slice(&k);
                kv.v.extend_from_slice(&v);
                attention_on_cpu(&q, &kv.k, &kv.v, spec)?
            } else if batch == 1 {
                attention_on_cpu(&q, &k, &v, spec)?
            } else {
                let mut attn = Vec::with_capacity(rows * q_width);
                for b in 0..batch {
                    let q_range = b * tokens * q_width..(b + 1) * tokens * q_width;
                    let kv_range = b * tokens * kv_width..(b + 1) * tokens * kv_width;
                    attn.extend(attention_on_cpu(
                        &q[q_range],
                        &k[kv_range.clone()],
                        &v[kv_range],
                        spec,
                    )?);
                }
                attn
            };
            let [out] = Linear::forward_group([&block.o], exec, &attn, rows)?;
            vec_add_into(&out, &mut hidden);

            let norm = rms_norm_rows(&hidden, rows, &block.ffn_norm, shape.epsilon)?;
            let [gate, mut up] =
                Linear::forward_group([&block.gate, &block.up], exec, &norm, rows)?;
            silu_mul_inplace(&gate, &mut up);
            let [out] = Linear::forward_group([&block.down], exec, &up, rows)?;
            vec_add_into(&out, &mut hidden);
        }
        rms_norm_rows(&hidden, rows, &self.norm, shape.epsilon)
    }
}

// MiniCPM computes the mean of squared F32 values before rsqrt.
// Reuse the Torch reduction already used by the Dots speech stacks.
fn rms_norm_rows(
    input: &[f32],
    rows: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, String> {
    if input.len() != rows * weight.len() {
        return Err("Invalid VoxCPM2 RMSNorm shape".into());
    }
    let mut out = vec![0.; input.len()];
    for (src, dst) in input
        .chunks_exact(weight.len())
        .zip(out.chunks_exact_mut(weight.len()))
    {
        crate::models::dots::patch_encoder::torch_rms_norm_with_eps(src, weight, dst, epsilon);
    }
    Ok(out)
}
