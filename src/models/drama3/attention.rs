use super::{Config, Weights};
use crate::ops;

// Both full attention stacks store gamma as a residual around one.
pub(super) fn norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let gamma: Vec<_> = weight.iter().map(|w| w + 1.).collect();
    let mut out = vec![0.; x.len()];
    ops::rms_norm(x, &gamma, &mut out, eps);
    out
}

#[derive(Default)]
pub(super) struct Attention {
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn rotate(head: &mut [f32], width: usize, pos: usize, base: f32, interleaved: bool) {
    for i in 0..width / 2 {
        let (a, b) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + width / 2)
        };
        let angle = pos as f32 * base.powf(-((2 * i) as f32) / width as f32);
        let (s, c) = angle.sin_cos();
        (head[a], head[b]) = (head[a] * c - head[b] * s, head[b] * c + head[a] * s);
    }
}

impl Attention {
    pub(super) fn step(
        &mut self,
        w: &Weights,
        p: &str,
        x: &[f32],
        pos: usize,
        c: &Config,
        tower: bool,
    ) -> Vec<f32> {
        let (heads, kv, d, eps, theta, frac) = if tower {
            let a = &c.audio_decoder_config;
            (
                a.n_head,
                a.n_local_heads,
                a.head_dim,
                a.norm_eps,
                a.rope_base,
                a.rotary_percent,
            )
        } else {
            let t = &c.text_config;
            (
                t.num_attention_heads,
                t.num_key_value_heads,
                t.head_dim,
                t.rms_norm_eps,
                t.rope_parameters.rope_theta,
                t.rope_parameters.partial_rotary_factor,
            )
        };
        let qdim = heads * d;
        let stride = kv * d;
        let proj = |key: &str| w.linear(&format!("{p}.{key}.weight"), x);
        let (mut q, mut gate, mut k, v) = if tower {
            // Tower exports [all Q | all gates | all K | all V].
            let mut q = proj("wqkv");
            let v = q.split_off(2 * qdim + stride);
            let k = q.split_off(2 * qdim);
            let g = q.split_off(qdim);
            (q, g, k, v)
        } else {
            // Text groups each head's Q with its own gate.
            let mut q = Vec::with_capacity(qdim);
            let mut g = Vec::with_capacity(qdim);
            for pair in proj("q_proj").chunks_exact(2 * d) {
                q.extend_from_slice(&pair[..d]);
                g.extend_from_slice(&pair[d..]);
            }
            (q, g, proj("k_proj"), proj("v_proj"))
        };
        // Training uses q/k normalization even when the tower exporter
        // serializes the default attention_qk_norm=false.
        for (name, values) in [("q_norm", &mut q), ("k_norm", &mut k)] {
            let mut gamma = w.vector(&format!("{p}.{name}.weight"));
            for g in &mut gamma {
                *g += 1.;
            }
            for head in values.chunks_exact_mut(d) {
                ops::rms_norm_inplace(head, &gamma, eps);
                rotate(head, (d as f32 * frac) as usize, pos, theta, tower);
            }
        }
        debug_assert_eq!(self.keys.len(), pos * stride);
        self.keys.extend(k);
        self.values.extend(v);
        let mut scores = vec![0.; pos + 1];
        let scale = 1. / (d as f32).sqrt();
        for (h, head) in q.chunks_exact_mut(d).enumerate() {
            let off = h / (heads / kv) * d;
            for (s, key) in scores.iter_mut().zip(self.keys.chunks_exact(stride)) {
                *s = ops::dot_f32(head, &key[off..off + d], d) * scale;
            }
            ops::softmax_inplace(&mut scores);
            ops::attention_value_reduce(&self.values, &scores, head, 0, stride, off, pos + 1, d);
        }
        ops::sigmoid_inplace(&mut gate);
        for (y, g) in q.iter_mut().zip(gate) {
            *y *= g;
        }
        let out = if tower { "wo" } else { "o_proj" };
        w.linear(&format!("{p}.{out}.weight"), &q)
    }
}

#[test]
fn distinct_partial_rope_layouts() {
    let mut q = [1., 0., 0., 0., 5., 6.];
    let mut k = q;
    rotate(&mut q, 4, 1, 10000., false);
    rotate(&mut k, 4, 1, 10000., true);
    assert_eq!(q, [1f32.cos(), 0., 1f32.sin(), 0., 5., 6.]);
    assert_eq!(k, [1f32.cos(), 1f32.sin(), 0., 0., 5., 6.]);
}
