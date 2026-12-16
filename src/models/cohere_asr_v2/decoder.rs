//! Cohere Transcribe 2 decoder: causal GQA self-attention, cross-attention
//! over the bridged encoder output, SwiGLU FFN and a tied output head.

use super::linear::{LinearSet, LinearSpec, OutputHead};
use super::DecoderConfig;
use crate::compute::ComputePolicy;
use crate::core::tensor::{load_f32_tensor, optional_f32_values, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::activation::silu_inplace;
use crate::ops::dot::dot_f32;
use crate::ops::norm::{rms_norm, rms_norm_inplace};
use crate::ops::rope::neox::rope_neox_inplace;
use crate::ops::softmax::softmax_inplace;
use std::sync::Arc;

const MAX_ROWS: usize = 64;

struct DecoderLayer {
    attn_norm: Vec<f32>,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    cross_norm: Vec<f32>,
    cross_q: usize,
    cross_k: usize,
    cross_v: usize,
    cross_o: usize,
    cross_q_norm: Vec<f32>,
    cross_k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
}

struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

struct CrossCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub(crate) struct Decoder {
    config: DecoderConfig,
    layers: Vec<DecoderLayer>,
    final_norm: Vec<f32>,
    embedding: Vec<f32>,
    linear: LinearSet,
    bridge: usize,
    output: OutputHead,
}

pub(crate) struct DecoderSession<'a> {
    decoder: &'a Decoder,
    cross: Vec<CrossCache>,
    cache: Vec<LayerCache>,
    pos: usize,
    encoder_frames: usize,
}

fn push(specs: &mut Vec<LinearSpec>, spec: LinearSpec) -> usize {
    let index = specs.len();
    specs.push(spec);
    index
}

fn vector(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    load_f32_tensor(source, name, &[len as u64])
}

impl Decoder {
    pub(crate) fn load(
        source: &dyn TensorSource,
        config: &DecoderConfig,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let d = config.d_model;
        let kv = config.n_kv_heads * config.head_dim;
        let ffn = config.ffn_dim;
        let embedding = optional_f32_values(source, "dec.emb.weight")?
            .ok_or("Missing tensor: dec.emb.weight")?;
        if embedding.len() != config.vocab_size * d {
            return Err(format!(
                "dec.emb.weight holds {} values; expected {}",
                embedding.len(),
                config.vocab_size * d
            ));
        }
        let mut specs = Vec::new();
        let bridge = push(
            &mut specs,
            LinearSpec::new("enc.bridge.weight", config.encoder_hidden_size, d),
        );
        let mut layers = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let src = format!("dec.blk.{layer}");
            layers.push(DecoderLayer {
                attn_norm: vector(source, &format!("{src}.attn_norm.weight"), d)?,
                q: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn_q.weight"), d, d),
                ),
                k: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn_k.weight"), d, kv),
                ),
                v: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn_v.weight"), d, kv),
                ),
                o: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn_o.weight"), d, d),
                ),
                q_norm: vector(
                    source,
                    &format!("{src}.attn_q_norm.weight"),
                    config.head_dim,
                )?,
                k_norm: vector(
                    source,
                    &format!("{src}.attn_k_norm.weight"),
                    config.head_dim,
                )?,
                cross_norm: vector(source, &format!("{src}.cross_norm.weight"), d)?,
                cross_q: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.cross_q.weight"), d, d),
                ),
                cross_k: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.cross_k.weight"), d, d),
                ),
                cross_v: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.cross_v.weight"), d, d),
                ),
                cross_o: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.cross_o.weight"), d, d),
                ),
                cross_q_norm: vector(
                    source,
                    &format!("{src}.cross_q_norm.weight"),
                    config.head_dim,
                )?,
                cross_k_norm: vector(
                    source,
                    &format!("{src}.cross_k_norm.weight"),
                    config.head_dim,
                )?,
                ffn_norm: vector(source, &format!("{src}.ffn_norm.weight"), d)?,
                ffn_gate: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.ffn_gate.weight"), d, ffn),
                ),
                ffn_up: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.ffn_up.weight"), d, ffn),
                ),
                ffn_down: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.ffn_down.weight"), ffn, d),
                ),
            });
        }
        let final_norm = vector(source, "dec.out_norm.weight", d)?;
        let linear = LinearSet::load(source, &specs, policy, Arc::clone(&pool), MAX_ROWS)?;
        let output = OutputHead::load(
            source,
            &LinearSpec::new("dec.emb.weight", d, config.vocab_size),
            policy,
            pool,
        )?;
        Ok(Self {
            config: config.clone(),
            layers,
            final_norm,
            embedding,
            linear,
            bridge,
            output,
        })
    }

    pub(crate) fn session<'a>(
        &'a self,
        encoder: &[f32],
        encoder_frames: usize,
    ) -> Result<DecoderSession<'a>, String> {
        let d = self.config.d_model;
        if encoder.len() != encoder_frames * self.config.encoder_hidden_size {
            return Err("Cohere ASR v2 encoder output is not row-aligned".into());
        }
        let bridged = self.linear.run(self.bridge, encoder, encoder_frames)?;
        let mut cross = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut k = self.linear.run(layer.cross_k, &bridged, encoder_frames)?;
            let v = self.linear.run(layer.cross_v, &bridged, encoder_frames)?;
            for row in 0..encoder_frames {
                for head in 0..self.config.n_heads {
                    let start = row * d + head * self.config.head_dim;
                    rms_norm_inplace(
                        &mut k[start..start + self.config.head_dim],
                        &layer.cross_k_norm,
                        self.config.rms_norm_eps,
                    );
                }
            }
            cross.push(CrossCache { k, v });
        }
        Ok(DecoderSession {
            decoder: self,
            cross,
            cache: self
                .layers
                .iter()
                .map(|_| LayerCache {
                    k: Vec::new(),
                    v: Vec::new(),
                })
                .collect(),
            pos: 0,
            encoder_frames,
        })
    }
}

impl DecoderSession<'_> {
    /// Run `ids` and return the logits of the last row.
    pub(crate) fn step(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        if ids.is_empty() {
            return Err("Cohere ASR v2 decoder step needs at least one token".into());
        }
        let decoder = self.decoder;
        let d = decoder.config.d_model;
        let hd = decoder.config.head_dim;
        let heads = decoder.config.n_heads;
        let kv_heads = decoder.config.n_kv_heads;
        let kv_width = kv_heads * hd;
        let eps = decoder.config.rms_norm_eps;
        let rows = ids.len();
        if self.pos + rows > decoder.config.max_ctx {
            return Err("Cohere ASR v2 decoder context is exhausted".into());
        }

        let mut x = vec![0.0f32; rows * d];
        for (row, &id) in ids.iter().enumerate() {
            if id as usize >= decoder.config.vocab_size {
                return Err(format!("Cohere ASR v2 token id {id} is out of range"));
            }
            let start = id as usize * d;
            x[row * d..(row + 1) * d].copy_from_slice(&decoder.embedding[start..start + d]);
        }

        let mut normed = vec![0.0f32; rows * d];
        let mut scratch_scores = vec![0.0f32; self.pos + rows];
        for (layer_index, layer) in decoder.layers.iter().enumerate() {
            for row in 0..rows {
                rms_norm(
                    &x[row * d..(row + 1) * d],
                    &layer.attn_norm,
                    &mut normed[row * d..(row + 1) * d],
                    eps,
                );
            }
            let mut q = decoder.linear.run(layer.q, &normed, rows)?;
            let mut k = decoder.linear.run(layer.k, &normed, rows)?;
            let v = decoder.linear.run(layer.v, &normed, rows)?;
            for row in 0..rows {
                for head in 0..heads {
                    let start = row * d + head * hd;
                    rms_norm_inplace(&mut q[start..start + hd], &layer.q_norm, eps);
                }
                for head in 0..kv_heads {
                    let start = row * kv_width + head * hd;
                    rms_norm_inplace(&mut k[start..start + hd], &layer.k_norm, eps);
                }
                let position = self.pos + row;
                for head in 0..heads {
                    let start = row * d + head * hd;
                    rope_neox_inplace(
                        &mut q[start..start + hd],
                        position,
                        hd,
                        decoder.config.rope_theta,
                    );
                }
                for head in 0..kv_heads {
                    let start = row * kv_width + head * hd;
                    rope_neox_inplace(
                        &mut k[start..start + hd],
                        position,
                        hd,
                        decoder.config.rope_theta,
                    );
                }
            }

            let cache = &mut self.cache[layer_index];
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            let group = heads / kv_heads;
            let mut attention = vec![0.0f32; rows * d];
            for row in 0..rows {
                let visible = self.pos + row + 1;
                let scores = &mut scratch_scores[..visible];
                for head in 0..heads {
                    let kv_head = head / group;
                    let q_row = &q[row * d + head * hd..row * d + (head + 1) * hd];
                    for (key_row, score) in scores.iter_mut().enumerate() {
                        let start = key_row * kv_width + kv_head * hd;
                        *score =
                            dot_f32(q_row, &cache.k[start..start + hd], hd) / (hd as f32).sqrt();
                    }
                    softmax_inplace(scores);
                    let out = &mut attention[row * d + head * hd..row * d + (head + 1) * hd];
                    for (key_row, &probability) in scores.iter().enumerate() {
                        let start = key_row * kv_width + kv_head * hd;
                        let value = &cache.v[start..start + hd];
                        for (out, &value) in out.iter_mut().zip(value) {
                            *out = value.mul_add(probability, *out);
                        }
                    }
                }
            }
            let projected = decoder.linear.run(layer.o, &attention, rows)?;
            for (value, projected) in x.iter_mut().zip(&projected) {
                *value += projected;
            }

            for row in 0..rows {
                rms_norm(
                    &x[row * d..(row + 1) * d],
                    &layer.cross_norm,
                    &mut normed[row * d..(row + 1) * d],
                    eps,
                );
            }
            let mut q = decoder.linear.run(layer.cross_q, &normed, rows)?;
            for row in 0..rows {
                for head in 0..heads {
                    let start = row * d + head * hd;
                    rms_norm_inplace(&mut q[start..start + hd], &layer.cross_q_norm, eps);
                }
            }
            let cross = &self.cross[layer_index];
            let mut attention = vec![0.0f32; rows * d];
            let mut scores = vec![0.0f32; self.encoder_frames];
            for row in 0..rows {
                for head in 0..heads {
                    let q_row = &q[row * d + head * hd..row * d + (head + 1) * hd];
                    for (key_row, score) in scores.iter_mut().enumerate() {
                        let start = key_row * d + head * hd;
                        *score =
                            dot_f32(q_row, &cross.k[start..start + hd], hd) / (hd as f32).sqrt();
                    }
                    softmax_inplace(&mut scores);
                    let out = &mut attention[row * d + head * hd..row * d + (head + 1) * hd];
                    for (key_row, &probability) in scores.iter().enumerate() {
                        let start = key_row * d + head * hd;
                        let value = &cross.v[start..start + hd];
                        for (out, &value) in out.iter_mut().zip(value) {
                            *out = value.mul_add(probability, *out);
                        }
                    }
                }
            }
            let projected = decoder.linear.run(layer.cross_o, &attention, rows)?;
            for (value, projected) in x.iter_mut().zip(&projected) {
                *value += projected;
            }

            for row in 0..rows {
                rms_norm(
                    &x[row * d..(row + 1) * d],
                    &layer.ffn_norm,
                    &mut normed[row * d..(row + 1) * d],
                    eps,
                );
            }
            let mut gate = decoder.linear.run(layer.ffn_gate, &normed, rows)?;
            let up = decoder.linear.run(layer.ffn_up, &normed, rows)?;
            silu_inplace(&mut gate);
            for (gate, up) in gate.iter_mut().zip(&up) {
                *gate *= *up;
            }
            let down = decoder.linear.run(layer.ffn_down, &gate, rows)?;
            for (value, down) in x.iter_mut().zip(&down) {
                *value += down;
            }
        }
        self.pos += rows;

        let mut last = vec![0.0f32; d];
        rms_norm(
            &x[(rows - 1) * d..rows * d],
            &decoder.final_norm,
            &mut last,
            eps,
        );
        let logits = decoder.output.run(&last)?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint_at(
            "logits",
            None,
            Some(self.pos - rows),
            &[decoder.config.vocab_size],
            &logits,
        ));
        Ok(logits)
    }
}
