//! Decoder primitives shared by the two speech transformers and the waveform decoder.
use crate::core::{
    tensor::{load_f32_tensor, GGMLType, TensorSource},
    thread_pool::ComputePool,
};
use crate::ops::{
    dot_f32,
    nn::{layer_norm_rows, rms_norm_rows, Linear},
    rms_norm_inplace, silu_mul_inplace, softmax_inplace, vec_add_into,
};
use std::collections::VecDeque;

pub(super) type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy)]
pub(super) struct Net<'a> {
    pub s: &'a dyn TensorSource,
    pub pool: &'a ComputePool,
    #[cfg(feature = "vulkan")]
    pub device: Option<&'a std::cell::RefCell<super::device::Graph>>,
}

impl Net<'_> {
    pub fn vec(&self, key: &str, width: usize) -> Result<Vec<f32>> {
        load_f32_tensor(self.s, key, &[width as u64])
    }
    pub fn row(&self, key: &str, index: usize, rows: usize, width: usize) -> Result<Vec<f32>> {
        super::tensor(self.s, key, &[width as u64, rows as u64], &[GGMLType::F32])?;
        if index >= rows {
            return Err(format!("Invalid {key} index {index}"));
        }
        let start = 4 * index * width;
        let bytes = self
            .s
            .tensor_slice(key)
            .and_then(|v| v.get(start..start + 4 * width))
            .ok_or_else(|| format!("Missing {key} row"))?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }
    pub fn linear(
        &self,
        key: &str,
        x: &[f32],
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Vec<f32>> {
        self.named(
            &format!("{key}.weight"),
            bias.then(|| format!("{key}.bias")).as_deref(),
            x,
            input,
            output,
        )
    }
    pub fn named(
        &self,
        key: &str,
        bias: Option<&str>,
        x: &[f32],
        input: usize,
        output: usize,
    ) -> Result<Vec<f32>> {
        if x.is_empty() || !x.len().is_multiple_of(input) {
            return Err(format!("Invalid {key} input"));
        }
        #[cfg(feature = "vulkan")]
        if let Some(g) = self.device {
            return g
                .borrow_mut()
                .projection(self.s, key, bias, x, input, output);
        }
        Linear::from_source(self.s, key, bias, input, output)?.forward_relaxed(
            self.pool,
            x,
            x.len() / input,
        )
    }
    pub fn norm(&self, key: &str, x: &[f32], width: usize, eps: f32) -> Result<Vec<f32>> {
        let w = self.vec(&format!("{key}.weight"), width)?;
        let b = self.vec(&format!("{key}.bias"), width)?;
        layer_norm_rows(x, x.len() / width, Some(&w), Some(&b), eps)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Stack {
    Talker,
    Residual,
    Codec,
}

#[derive(Default)]
struct Attention {
    // Each row holds all KV heads of one frame. The codec evicts old frames.
    keys: VecDeque<Vec<f32>>,
    values: VecDeque<Vec<f32>>,
}

impl Attention {
    fn step(&mut self, q: &[f32], k: Vec<f32>, v: Vec<f32>, dim: usize, window: usize) -> Vec<f32> {
        let group = q.len() / k.len();
        if self.keys.len() == window {
            self.keys.pop_front();
            self.values.pop_front();
        }
        self.keys.push_back(k);
        self.values.push_back(v);
        let mut result = vec![0.; q.len()];
        let mut scores = vec![0.; self.keys.len()];
        let scale = 1. / (dim as f32).sqrt();
        for (h, query) in q.chunks_exact(dim).enumerate() {
            let base = h / group * dim;
            for (score, key) in scores.iter_mut().zip(&self.keys) {
                *score = dot_f32(query, &key[base..base + dim], dim) * scale;
            }
            softmax_inplace(&mut scores);
            let output = &mut result[h * dim..(h + 1) * dim];
            for (&weight, values) in scores.iter().zip(&self.values) {
                for (dest, &val) in output.iter_mut().zip(&values[base..base + dim]) {
                    *dest += weight * val;
                }
            }
        }
        result
    }
}

impl Stack {
    pub fn layers(self) -> usize {
        match self {
            Self::Talker => 12,
            Self::Residual => 2,
            Self::Codec => 8,
        }
    }

    pub fn shape(self) -> (&'static str, usize, usize, usize, f32, usize) {
        match self {
            Stack::Talker => ("talker.backbone", 1024, 128, 3072, 1e-6, 1600),
            Stack::Residual => (
                "talker.residual_predictor.backbone",
                1024,
                128,
                1664,
                1e-6,
                8,
            ),
            Stack::Codec => ("codec.pre_transformer", 512, 64, 1024, 1e-5, 72),
        }
    }
}

/// Projections of the same final normalized row, in sampling order.
pub(super) type Head = (String, usize, bool);

pub(super) struct Decoder {
    stack: Stack,
    cache: Vec<Attention>,
    position: usize,
}

impl Decoder {
    pub fn new(stack: Stack) -> Self {
        let layers = stack.layers();
        Self {
            stack,
            cache: (0..layers).map(|_| Attention::default()).collect(),
            position: 0,
        }
    }

    /// Return the final normalized row followed by the requested logits.
    pub fn forward(&mut self, net: Net<'_>, mut x: Vec<f32>, heads: &[Head]) -> Result<Vec<f32>> {
        let (root, width, dim, hidden, eps, window) = self.stack.shape();
        let codec = self.stack == Stack::Codec;
        let rows = x.len() / width;
        if rows == 0 || x.len() != width * rows || (!codec && self.position + rows > window) {
            return Err("Invalid speech decoder length".into());
        }
        let freq = if codec {
            (0..dim / 2)
                .map(|i| 10000f32.powf(-((2 * i) as f32) / dim as f32))
                .collect()
        } else {
            net.vec(&format!("{root}.rotary_emb.inv_freq"), dim / 2)?
        };
        let phases: Vec<_> = (self.position..self.position + rows)
            .map(|p| {
                freq.iter()
                    .map(|f| (p as f32 * f).sin_cos())
                    .collect::<Vec<_>>()
            })
            .collect();
        #[cfg(feature = "vulkan")]
        if let Some(g) = net.device {
            let out =
                g.borrow_mut()
                    .decoder(net.s, self.stack, self.position, &x, &phases, heads)?;
            self.position += rows;
            return Ok(out);
        }
        for (i, cache) in self.cache.iter_mut().enumerate() {
            let layer = format!("{root}.layers.{i}");
            let norm = |key: &str, x: &[f32]| {
                rms_norm_rows(
                    x,
                    rows,
                    &net.vec(&format!("{layer}.{key}.weight"), width)?,
                    eps,
                )
            };
            let add = |key: &str, mut delta: Vec<f32>, x: &mut [f32]| -> Result<()> {
                if codec {
                    let gain = net.vec(&format!("{layer}.{key}_layer_scale.scale"), width)?;
                    for (dst, m) in delta.iter_mut().zip(gain.iter().cycle()) {
                        *dst *= m;
                    }
                }
                vec_add_into(&delta, x);
                Ok(())
            };
            let a = norm("input_layernorm", &x)?;
            let qdim = 16 * dim;
            let kvdim = 1024;
            let proj = |key: &str, out: usize| {
                net.linear(
                    &format!("{layer}.self_attn.{key}_proj"),
                    &a,
                    width,
                    out,
                    false,
                )
            };
            let mut q = proj("q", qdim)?;
            let mut k = proj("k", kvdim)?;
            let v = proj("v", kvdim)?;
            for (key, data, stride) in [("q", &mut q, qdim), ("k", &mut k, kvdim)] {
                let w = if codec {
                    None
                } else {
                    Some(net.vec(&format!("{layer}.self_attn.{key}_norm.weight"), dim)?)
                };
                for (step, phase) in data.chunks_exact_mut(stride).zip(&phases) {
                    for head in step.chunks_exact_mut(dim) {
                        if let Some(w) = &w {
                            rms_norm_inplace(head, w, eps);
                        }
                        let (a, b) = head.split_at_mut(dim / 2);
                        for ((x, y), &(s, c)) in a.iter_mut().zip(b).zip(phase) {
                            (*x, *y) = (*x * c - *y * s, *x * s + *y * c);
                        }
                    }
                }
            }
            let mut attention = Vec::with_capacity(rows * qdim);
            for row in 0..rows {
                let r = row * kvdim..(row + 1) * kvdim;
                attention.extend(cache.step(
                    &q[row * qdim..(row + 1) * qdim],
                    k[r.clone()].to_vec(),
                    v[r].to_vec(),
                    dim,
                    window,
                ));
            }
            let o = net.linear(
                &format!("{layer}.self_attn.o_proj"),
                &attention,
                qdim,
                width,
                false,
            )?;
            add("self_attn", o, &mut x)?;
            let h = norm("post_attention_layernorm", &x)?;
            let gate = net.linear(&format!("{layer}.mlp.gate_proj"), &h, width, hidden, false)?;
            let mut up = net.linear(&format!("{layer}.mlp.up_proj"), &h, width, hidden, false)?;
            silu_mul_inplace(&gate, &mut up);
            let down = net.linear(&format!("{layer}.mlp.down_proj"), &up, hidden, width, false)?;
            add("mlp", down, &mut x)?;
        }
        self.position += rows;
        let mut result = rms_norm_rows(
            &x[x.len() - width..],
            1,
            &net.vec(&format!("{root}.norm.weight"), width)?,
            eps,
        )?;
        for (name, n, bias) in heads {
            let logits = net.linear(name, &result[..width], width, *n, *bias)?;
            result.extend(logits);
        }
        Ok(result)
    }
}
