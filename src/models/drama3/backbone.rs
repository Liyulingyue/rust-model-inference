//! FishOmni text backbone. Each synthesis owns its convolution, recurrent and KV state.

use super::{norm, Attention, Config, Weights};
use crate::ops;

pub(super) struct Backbone {
    layers: Vec<Mixer>,
}

enum Mixer {
    Full(Attention),
    Linear(DeltaNet),
}

impl Backbone {
    pub(super) fn new(c: &Config) -> Self {
        let layers = c
            .text_config
            .layer_types
            .iter()
            .map(|kind| {
                if kind == "full_attention" {
                    Mixer::Full(Attention::default())
                } else {
                    // The config validator has already rejected unknown layer types.
                    Mixer::Linear(DeltaNet::new(c))
                }
            })
            .collect();
        Self { layers }
    }

    pub(super) fn forward(
        &mut self,
        w: &Weights,
        c: &Config,
        mut x: Vec<f32>,
        pos: usize,
    ) -> Vec<f32> {
        self.forward_many(w, c, std::slice::from_mut(&mut x), pos);
        x
    }

    /// Visit all consecutive prompt positions while each layer is resident.
    /// The single-token decode above uses the same causal state transitions.
    pub(super) fn forward_many(
        &mut self,
        w: &Weights,
        c: &Config,
        rows: &mut [Vec<f32>],
        start: usize,
    ) {
        self.run_layers(w, c, rows, start, |_, _, _, _| {});
        let eps = c.text_config.rms_norm_eps;
        let weight = w.vector("model.language_model.norm.weight");
        for x in rows {
            *x = norm(x, &weight, eps);
        }
    }

    pub(super) fn run_layers(
        &mut self,
        w: &Weights,
        c: &Config,
        rows: &mut [Vec<f32>],
        start: usize,
        mut observe: impl FnMut(usize, usize, &[f32], &[(usize, f32)]),
    ) {
        let eps = c.text_config.rms_norm_eps;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let prefix = format!("model.language_model.layers.{i}");
            let input = w.vector(&format!("{prefix}.input_layernorm.weight"));
            let post = w.vector(&format!("{prefix}.post_attention_layernorm.weight"));
            let mlp = format!("{prefix}.mlp");
            for (offset, x) in rows.iter_mut().enumerate() {
                let hidden = norm(x, &input, eps);
                let mixed = match layer {
                    Mixer::Full(cache) => cache.step(
                        w,
                        &format!("{prefix}.self_attn"),
                        &hidden,
                        start + offset,
                        c,
                        false,
                    ),
                    Mixer::Linear(cache) => {
                        cache.step(w, &format!("{prefix}.linear_attn"), &hidden, c)
                    }
                };
                ops::vec_mad_f32(x, &mixed, 1.);
                let hidden = norm(x, &post, eps);
                let (update, route) = moe(w, c, &mlp, &hidden);
                ops::vec_mad_f32(x, &update, 1.);
                observe(i, start + offset, x, &route);
            }
        }
    }
}

struct DeltaNet {
    history: Vec<f32>, // [channel, kernel], oldest sample first
    state: Vec<f32>,   // [value head, value dim, key dim], transposed for SSM matvec
}

impl DeltaNet {
    fn new(c: &Config) -> Self {
        let t = &c.text_config;
        let value = t.linear_num_value_heads * t.linear_value_head_dim;
        let channels = 2 * t.linear_num_key_heads * t.linear_key_head_dim + value;
        Self {
            history: vec![0.; channels * t.linear_conv_kernel_dim],
            state: vec![0.; value * t.linear_key_head_dim],
        }
    }

    fn step(&mut self, w: &Weights, p: &str, x: &[f32], c: &Config) -> Vec<f32> {
        let t = &c.text_config;
        let dk = t.linear_key_head_dim;
        let dv = t.linear_value_head_dim;
        let keys = t.linear_num_key_heads * dk;
        let groups = t.linear_num_value_heads / t.linear_num_key_heads;
        let mut qkv = w.linear(&format!("{p}.in_proj_qkv.weight"), x);
        convolve(
            &mut self.history,
            &w.vector(&format!("{p}.conv1d.weight")),
            &mut qkv,
        );
        let (query, rest) = qkv.split_at_mut(keys);
        let (key, value) = rest.split_at_mut(keys);
        normalize_qk(query, key, dk);

        let z = w.linear(&format!("{p}.in_proj_z.weight"), x);
        let mut beta = w.linear(&format!("{p}.in_proj_b.weight"), x);
        ops::sigmoid_inplace(&mut beta);
        let a = w.linear(&format!("{p}.in_proj_a.weight"), x);
        let log_rate = w.vector(&format!("{p}.A_log"));
        let bias = w.vector(&format!("{p}.dt_bias"));
        let gain = w.vector(&format!("{p}.norm.weight"));
        let mut core = vec![0.; value.len()];
        for (h, out) in core.chunks_exact_mut(dv).enumerate() {
            // Native checkpoint order repeats consecutive Q/K heads.
            let k = (h / groups) * dk;
            let dt = a[h] + bias[h];
            let softplus = if dt > 20. { dt } else { dt.exp().ln_1p() };
            let decay = (-log_rate[h].exp() * softplus).exp();
            delta_step(
                &mut self.state[h * dv * dk..][..dv * dk],
                &query[k..k + dk],
                &key[k..k + dk],
                &value[h * dv..][..dv],
                decay,
                beta[h],
                out,
            );
            // Only GDN output uses ordinary gamma, not zero-centered gamma.
            ops::rms_norm_inplace(out, &gain, t.rms_norm_eps);
        }
        ops::silu_mul_inplace(&z, &mut core);
        w.linear(&format!("{p}.out_proj.weight"), &core)
    }
}

fn convolve(history: &mut [f32], kernel: &[f32], mixed: &mut [f32]) {
    let width = kernel.len() / mixed.len();
    for ((state, taps), sample) in history
        .chunks_exact_mut(width)
        .zip(kernel.chunks_exact(width))
        .zip(mixed.iter_mut())
    {
        state.copy_within(1.., 0);
        state[width - 1] = *sample;
        *sample = ops::dot_f32(state, taps, width);
    }
    ops::silu_inplace(mixed);
}

fn normalize_qk(query: &mut [f32], key: &mut [f32], dk: usize) {
    let scale = (dk as f32).sqrt().recip();
    for (q, k) in query.chunks_exact_mut(dk).zip(key.chunks_exact_mut(dk)) {
        // FishOmni's epsilon goes inside the square root, independent of RMS epsilon.
        let q_norm = (ops::dot_f32(q, q, dk) + 1e-6).sqrt().recip();
        let k_norm = (ops::dot_f32(k, k, dk) + 1e-6).sqrt().recip();
        ops::vec_scale_f32(q, q_norm * scale);
        ops::vec_scale_f32(k, k_norm);
    }
}

fn delta_step(
    state: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let dk = key.len();
    let dv = value.len();
    ops::ssm_state_decay(state, decay);
    ops::ssm_matvec(state, key, dk, dv, out);
    for (remembered, v) in out.iter_mut().zip(value) {
        *remembered = (v - *remembered) * beta;
    }
    if dk == dv {
        ops::ssm_outer_product_update(state, key, out, dk);
    } else {
        for (row, delta) in state.chunks_exact_mut(dk).zip(out.iter()) {
            ops::vec_mad_f32(row, key, *delta);
        }
    }
    ops::ssm_matvec(state, query, dk, dv, out);
}

fn route(mut logits: Vec<f32>, k: usize, renormalize: bool) -> Vec<(usize, f32)> {
    ops::softmax_inplace(&mut logits);
    let mut routes: Vec<_> = logits.into_iter().enumerate().collect();
    routes.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
    routes.truncate(k);
    if renormalize {
        let sum = routes.iter().map(|r| r.1).sum::<f32>();
        for (_, probability) in &mut routes {
            *probability /= sum;
        }
    }
    routes
}

fn expert(w: &Weights, p: &str, x: &[f32]) -> Vec<f32> {
    let gate = w.linear(&format!("{p}.gate_proj.weight"), x);
    let mut up = w.linear(&format!("{p}.up_proj.weight"), x);
    ops::silu_mul_inplace(&gate, &mut up);
    w.linear(&format!("{p}.down_proj.weight"), &up)
}

fn moe(w: &Weights, c: &Config, p: &str, x: &[f32]) -> (Vec<f32>, Vec<(usize, f32)>) {
    let t = &c.text_config;
    let logits = w.linear(&format!("{p}.gate.weight"), x);
    let routes = route(logits, t.num_experts_per_tok, t.norm_topk_prob);
    let mut out = vec![0.; x.len()];
    for &(index, probability) in &routes {
        let routed = expert(w, &format!("{p}.experts.{index}"), x);
        ops::vec_mad_f32(&mut out, &routed, probability);
    }
    let mut gate = w.linear(&format!("{p}.shared_expert_gate.weight"), x);
    ops::sigmoid_inplace(&mut gate);
    let shared = expert(w, &format!("{p}.shared_expert"), x);
    ops::vec_mad_f32(&mut out, &shared, gate[0]);
    (out, routes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 2e-6, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn causal_convolution_caches_raw_projections_per_channel() {
        let mut history = [0.; 6];
        let kernel = [1., -2., 3., 0.5, 0., 1.];
        for (mut input, filtered) in [
            ([1., 2.], [3., 2.]),
            ([3., 4.], [7., 4.]),
            ([5., 6.], [10., 7.]),
            ([7., 8.], [14., 10.]),
        ] {
            convolve(&mut history, &kernel, &mut input);
            close(&input, &filtered.map(ops::silu));
        }
        assert_eq!(history, [3., 5., 7., 4., 6., 8.]);
    }

    #[test]
    fn query_scaling_uses_l2_with_additive_epsilon() {
        let mut query = [0.001, 0., 0., 0.];
        let mut key = query;
        normalize_qk(&mut query, &mut key, 4);
        close(&key, &[std::f32::consts::FRAC_1_SQRT_2, 0., 0., 0.]);
        close(&query, &[std::f32::consts::FRAC_1_SQRT_2 / 2., 0., 0., 0.]);
    }

    #[test]
    fn delta_decays_then_reads_then_updates_before_output() {
        let mut state = [0.; 4];
        let mut out = [0.; 2];
        delta_step(
            &mut state,
            &[1., 0.],
            &[1., 0.],
            &[2., -4.],
            1.,
            0.5,
            &mut out,
        );
        assert_eq!(out, [1., -2.]);
        delta_step(
            &mut state,
            &[1., -1.],
            &[1., 1.],
            &[2., 3.],
            0.5,
            0.5,
            &mut out,
        );
        assert_eq!(state, [1.25, 0.75, 1., 2.]);
        assert_eq!(out, [0.5, -1.]);
    }

    #[test]
    fn delta_rectangular_state_tracks_each_value_channel() {
        let mut state = [0.; 6];
        let mut out = [0.; 3];
        delta_step(
            &mut state,
            &[0., 1.],
            &[1., -1.],
            &[1., 2., 3.],
            1.,
            1.,
            &mut out,
        );
        assert_eq!(state, [1., -1., 2., -2., 3., -3.]);
        assert_eq!(out, [-1., -2., -3.]);
    }

    #[test]
    fn moe_routes_descending_and_renormalizes_only_when_requested() {
        let logits = vec![0., 2f32.ln(), 0., 4f32.ln()];
        for (renorm, denominator) in [(true, 6.), (false, 8.)] {
            let routes = route(logits.clone(), 2, renorm);
            assert_eq!(routes.iter().map(|r| r.0).collect::<Vec<_>>(), [3, 1]);
            close(
                &[routes[0].1, routes[1].1],
                &[4. / denominator, 2. / denominator],
            );
        }
        assert_eq!(route(vec![0.; 3], 2, true), [(0, 0.5), (1, 0.5)]);
    }
}
