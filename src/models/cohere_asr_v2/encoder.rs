//! Cohere Transcribe 2 FastConformer encoder.

use super::linear::{LinearSet, LinearSpec};
use super::EncoderConfig;
use crate::compute::ComputePolicy;
use crate::core::tensor::{load_f32_tensor, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::activation::silu_inplace;
use crate::ops::dot::dot_f32;
use crate::ops::norm::rms_norm;
use crate::ops::rope::neox::rope_neox_inplace;
use crate::ops::softmax::softmax_inplace;
use std::sync::Arc;

/// Rows per device batch.
///
/// The encoder runs one batch per projection, so a small budget splits the
/// frame axis into several device dispatches. 256 covers a long utterance
/// in one batch.
const MAX_ROWS: usize = 256;

struct Conv2d {
    weight: Vec<f32>,
    bias: Vec<f32>,
    channels_in: usize,
    channels_out: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
}

impl Conv2d {
    fn load(
        source: &dyn TensorSource,
        prefix: &str,
        channels_in: usize,
        channels_out: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Self, String> {
        let per_group = channels_in / groups;
        let dims = [
            kernel as u64,
            kernel as u64,
            per_group as u64,
            channels_out as u64,
        ];
        let weight = load_f32_tensor(source, &format!("{prefix}.weight"), &dims)?;
        let bias = load_f32_tensor(source, &format!("{prefix}.bias"), &[channels_out as u64])?;
        Ok(Self {
            weight,
            bias,
            channels_in,
            channels_out,
            kernel,
            stride,
            groups,
        })
    }

    fn forward(&self, input: &[f32], t_in: usize, f_in: usize) -> (Vec<f32>, usize, usize) {
        let pad = self.kernel / 2;
        let t_out = (t_in + 2 * pad - self.kernel) / self.stride + 1;
        let f_out = (f_in + 2 * pad - self.kernel) / self.stride + 1;
        let mut output = vec![0.0f32; t_out * f_out * self.channels_out];
        let per_group = self.channels_in / self.groups;
        let out_per_group = self.channels_out / self.groups;
        for out_t in 0..t_out {
            for out_f in 0..f_out {
                for oc in 0..self.channels_out {
                    let group = oc / out_per_group;
                    let mut sum = self.bias[oc];
                    for ic_local in 0..per_group {
                        let ic = group * per_group + ic_local;
                        for ky in 0..self.kernel {
                            let in_t =
                                out_t as isize * self.stride as isize + ky as isize - pad as isize;
                            if in_t < 0 || in_t >= t_in as isize {
                                continue;
                            }
                            for kx in 0..self.kernel {
                                let in_f = out_f as isize * self.stride as isize + kx as isize
                                    - pad as isize;
                                if in_f < 0 || in_f >= f_in as isize {
                                    continue;
                                }
                                // GGUF reverses the shape but keeps PyTorch's
                                // raw row-major `[out, in, kH, kW]` order.
                                let index = (((oc * per_group + ic_local) * self.kernel + ky)
                                    * self.kernel)
                                    + kx;
                                let value = input[((in_t as usize * f_in) + in_f as usize)
                                    * self.channels_in
                                    + ic];
                                sum = self.weight[index].mul_add(value, sum);
                            }
                        }
                    }
                    output[((out_t * f_out) + out_f) * self.channels_out + oc] = sum;
                }
            }
        }
        (output, t_out, f_out)
    }
}

struct Subsampling {
    conv0: Conv2d,
    conv2: Conv2d,
    conv3: usize,
    conv3_bias: Vec<f32>,
    conv5: Conv2d,
    conv6: usize,
    conv6_bias: Vec<f32>,
    out: usize,
    out_bias: Vec<f32>,
}

struct EncoderLayer {
    ff1_norm: Vec<f32>,
    ff1_gate: usize,
    ff1_gate_bias: Vec<f32>,
    ff1_up: usize,
    ff1_up_bias: Vec<f32>,
    ff1_down: usize,
    ff1_down_bias: Vec<f32>,
    attn_norm: Vec<f32>,
    q: usize,
    k: usize,
    v: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: usize,
    out_bias: Vec<f32>,
    conv_norm: Vec<f32>,
    pw1: usize,
    pw1_bias: Vec<f32>,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    bn_weight: Vec<f32>,
    bn_bias: Vec<f32>,
    bn_mean: Vec<f32>,
    bn_var: Vec<f32>,
    pw2: usize,
    pw2_bias: Vec<f32>,
    ff2_norm: Vec<f32>,
    ff2_gate: usize,
    ff2_gate_bias: Vec<f32>,
    ff2_up: usize,
    ff2_up_bias: Vec<f32>,
    ff2_down: usize,
    ff2_down_bias: Vec<f32>,
}

/// The states of the encoder blocks the alignment heads read.
pub(crate) type CapturedStates = Vec<(usize, Vec<f32>)>;

pub(crate) struct Encoder {
    config: EncoderConfig,
    subsampling: Subsampling,
    layers: Vec<EncoderLayer>,
    final_norm: Vec<f32>,
    linear: LinearSet,
}

fn push(specs: &mut Vec<LinearSpec>, spec: LinearSpec) -> usize {
    let index = specs.len();
    specs.push(spec);
    index
}

fn vector(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    load_f32_tensor(source, name, &[len as u64])
}

fn add_row_bias(values: &mut [f32], width: usize, bias: &[f32]) {
    debug_assert_eq!(width, bias.len());
    for row in values.chunks_exact_mut(width) {
        for (value, bias) in row.iter_mut().zip(bias) {
            *value += bias;
        }
    }
}

impl Encoder {
    pub(crate) fn load(
        source: &dyn TensorSource,
        config: &EncoderConfig,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let d = config.d_model;
        let ffn = config.ffn_dim;
        let mut specs = Vec::new();
        let subsampling = Subsampling {
            conv0: Conv2d::load(source, "enc.pre.conv.0", 1, 256, 3, 2, 1)?,
            conv2: Conv2d::load(source, "enc.pre.conv.2", 256, 256, 3, 2, 256)?,
            conv3: push(
                &mut specs,
                LinearSpec::pointwise_4d("enc.pre.conv.3.weight", 256, 256),
            ),
            conv3_bias: vector(source, "enc.pre.conv.3.bias", 256)?,
            conv5: Conv2d::load(source, "enc.pre.conv.5", 256, 256, 3, 2, 256)?,
            conv6: push(
                &mut specs,
                LinearSpec::pointwise_4d("enc.pre.conv.6.weight", 256, 256),
            ),
            conv6_bias: vector(source, "enc.pre.conv.6.bias", 256)?,
            out: push(&mut specs, LinearSpec::new("enc.pre.out.weight", 4096, d)),
            out_bias: vector(source, "enc.pre.out.bias", d)?,
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let src = format!("enc.blk.{layer}");
            let ff1 = format!("{src}.ff1");
            let ff2 = format!("{src}.ff2");
            layers.push(EncoderLayer {
                ff1_norm: vector(source, &format!("{ff1}.norm.weight"), d)?,
                ff1_gate: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.gate.weight"), d, ffn),
                ),
                ff1_gate_bias: vector(source, &format!("{ff1}.gate.bias"), ffn)?,
                ff1_up: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.up.weight"), d, ffn),
                ),
                ff1_up_bias: vector(source, &format!("{ff1}.up.bias"), ffn)?,
                ff1_down: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.down.weight"), ffn, d),
                ),
                ff1_down_bias: vector(source, &format!("{ff1}.down.bias"), d)?,
                attn_norm: vector(source, &format!("{src}.attn.norm.weight"), d)?,
                q: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.q.weight"), d, d),
                ),
                k: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.k.weight"), d, d),
                ),
                v: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.v.weight"), d, d),
                ),
                q_norm: vector(
                    source,
                    &format!("{src}.attn.q_norm.weight"),
                    config.head_dim,
                )?,
                k_norm: vector(
                    source,
                    &format!("{src}.attn.k_norm.weight"),
                    config.head_dim,
                )?,
                out: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.out.weight"), d, d),
                ),
                out_bias: vector(source, &format!("{src}.attn.out.bias"), d)?,
                conv_norm: vector(source, &format!("{src}.conv.norm.weight"), d)?,
                pw1: push(
                    &mut specs,
                    LinearSpec::pointwise(format!("{src}.conv.pw1.weight"), d, 2 * d),
                ),
                pw1_bias: vector(source, &format!("{src}.conv.pw1.bias"), 2 * d)?,
                dw_weight: load_f32_tensor(
                    source,
                    &format!("{src}.conv.dw.weight"),
                    &[config.conv_kernel as u64, 1, d as u64],
                )?,
                dw_bias: vector(source, &format!("{src}.conv.dw.bias"), d)?,
                bn_weight: vector(source, &format!("{src}.conv.bn.weight"), d)?,
                bn_bias: vector(source, &format!("{src}.conv.bn.bias"), d)?,
                bn_mean: vector(source, &format!("{src}.conv.bn.mean"), d)?,
                bn_var: vector(source, &format!("{src}.conv.bn.var"), d)?,
                pw2: push(
                    &mut specs,
                    LinearSpec::pointwise(format!("{src}.conv.pw2.weight"), d, d),
                ),
                pw2_bias: vector(source, &format!("{src}.conv.pw2.bias"), d)?,
                ff2_norm: vector(source, &format!("{ff2}.norm.weight"), d)?,
                ff2_gate: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.gate.weight"), d, ffn),
                ),
                ff2_gate_bias: vector(source, &format!("{ff2}.gate.bias"), ffn)?,
                ff2_up: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.up.weight"), d, ffn),
                ),
                ff2_up_bias: vector(source, &format!("{ff2}.up.bias"), ffn)?,
                ff2_down: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.down.weight"), ffn, d),
                ),
                ff2_down_bias: vector(source, &format!("{ff2}.down.bias"), d)?,
            });
        }
        let final_norm = vector(source, "enc.out_norm.weight", d)?;
        let linear = LinearSet::load(source, &specs, policy, pool, MAX_ROWS)?;
        Ok(Self {
            config: config.clone(),
            subsampling,
            layers,
            final_norm,
            linear,
        })
    }

    /// The encoder's forward pass, keeping the states of the given layers.
    ///
    /// The alignment heads read the states of two blocks before the
    /// encoder's final norm, so the captures are the states as the layer
    /// leaves them.
    pub(crate) fn forward_captured(
        &self,
        features: &[f32],
        frames: usize,
        capture_layers: &[usize],
    ) -> Result<(Vec<f32>, usize, CapturedStates), String> {
        let d = self.config.d_model;
        let (mut x, t, f) = self.subsampling.conv0.forward(features, frames, 128);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv0",
            None,
            &[t, f, 256],
            &x,
        ));
        let (x2, t2, f2) = self.subsampling.conv2.forward(&x, t, f);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv2",
            None,
            &[t2, f2, 256],
            &x2,
        ));
        let rows = t2 * f2;
        let mut x = self.linear.run(self.subsampling.conv3, &x2, rows)?;
        add_row_bias(&mut x, 256, &self.subsampling.conv3_bias);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv3",
            None,
            &[rows, 256],
            &x,
        ));
        let (x5, t5, f5) = self.subsampling.conv5.forward(&x, t2, f2);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv5",
            None,
            &[t5, f5, 256],
            &x5,
        ));
        let rows = t5 * f5;
        let mut x = self.linear.run(self.subsampling.conv6, &x5, rows)?;
        add_row_bias(&mut x, 256, &self.subsampling.conv6_bias);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv6",
            None,
            &[rows, 256],
            &x,
        ));
        if f5 != 16 || t5 == 0 {
            return Err(format!(
                "Cohere ASR v2 subsampling produced an unexpected {t5}x{f5} map"
            ));
        }
        // The checkpoint flattens the 8x subsampled map as [time, channel,
        // frequency] (torch's `transpose(1, 2).reshape(T, C * F)`), while the
        // convolution kernels above keep [time, frequency, channel].
        let channels = 256;
        let mut flattened = vec![0.0f32; t5 * channels * f5];
        for time in 0..t5 {
            for channel in 0..channels {
                for frequency in 0..f5 {
                    flattened[(time * channels + channel) * f5 + frequency] =
                        x[(time * f5 + frequency) * channels + channel];
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.flat",
            None,
            &[t5, channels * f5],
            &flattened,
        ));
        let mut x = self.linear.run(self.subsampling.out, &flattened, t5)?;
        for row in 0..t5 {
            for (value, bias) in x[row * d..(row + 1) * d]
                .iter_mut()
                .zip(&self.subsampling.out_bias)
            {
                *value += bias;
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint("pre", None, &[t5, d], &x));
        let mut captured: CapturedStates = Vec::new();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            self.forward_layer(layer, &mut x, t5)?;
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                &format!("blk_{layer_index}"),
                Some(layer_index),
                &[t5, d],
                &x,
            ));
            if capture_layers.contains(&layer_index) {
                captured.push((layer_index, x.clone()));
            }
        }
        let mut normed = vec![0.0f32; t5 * d];
        for row in 0..t5 {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &self.final_norm,
                &mut normed[row * d..(row + 1) * d],
                self.config.rms_norm_eps,
            );
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "enc",
            None,
            &[t5, d],
            &normed,
        ));
        Ok((normed, t5, captured))
    }

    fn forward_layer(&self, layer: &EncoderLayer, x: &mut [f32], t: usize) -> Result<(), String> {
        let d = self.config.d_model;
        let hd = self.config.head_dim;
        let heads = self.config.n_heads;
        let eps = self.config.rms_norm_eps;

        let mut normed = vec![0.0f32; t * d];
        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.ff1_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut gate = vec![0.0f32; t * self.config.ffn_dim];
        let mut up = vec![0.0f32; t * self.config.ffn_dim];
        self.linear.run_group(
            [layer.ff1_gate, layer.ff1_up],
            &normed,
            t,
            [&mut gate, &mut up],
        )?;
        for row in 0..t {
            for i in 0..self.config.ffn_dim {
                gate[row * self.config.ffn_dim + i] += layer.ff1_gate_bias[i];
                up[row * self.config.ffn_dim + i] += layer.ff1_up_bias[i];
            }
        }
        silu_inplace(&mut gate);
        for (gate, up) in gate.iter_mut().zip(&up) {
            *gate *= *up;
        }
        let down = self.linear.run(layer.ff1_down, &gate, t)?;
        for row in 0..t {
            for i in 0..d {
                let value = down[row * d + i] + layer.ff1_down_bias[i];
                x[row * d + i] += self.config.ff_residual_scale * value;
            }
        }

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.attn_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut q = vec![0.0f32; t * d];
        let mut k = vec![0.0f32; t * d];
        let mut v = vec![0.0f32; t * d];
        self.linear.run_group(
            [layer.q, layer.k, layer.v],
            &normed,
            t,
            [&mut q, &mut k, &mut v],
        )?;
        for row in 0..t {
            for head in 0..heads {
                let start = row * d + head * hd;
                crate::ops::norm::rms_norm_inplace(&mut q[start..start + hd], &layer.q_norm, eps);
                crate::ops::norm::rms_norm_inplace(&mut k[start..start + hd], &layer.k_norm, eps);
            }
        }
        // RoPE is per head; running it once per row over the whole row would
        // rotate across head boundaries, so it is applied head by head.
        for row in 0..t {
            for head in 0..heads {
                let start = row * d + head * hd;
                let head_q = &mut q[start..start + hd];
                rope_neox_inplace(head_q, row, hd, self.config.rope_theta);
                let head_k = &mut k[start..start + hd];
                rope_neox_inplace(head_k, row, hd, self.config.rope_theta);
            }
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0.0f32; t * d];
        let mut scores = vec![0.0f32; t];
        for head in 0..heads {
            for row in 0..t {
                let q_row = &q[row * d + head * hd..row * d + (head + 1) * hd];
                for (key_row, score) in scores.iter_mut().enumerate() {
                    let k_row = &k[key_row * d + head * hd..key_row * d + (head + 1) * hd];
                    *score = dot_f32(q_row, k_row, hd) * scale;
                }
                softmax_inplace(&mut scores);
                let out = &mut attn[row * d + head * hd..row * d + (head + 1) * hd];
                for (key_row, &probability) in scores.iter().enumerate() {
                    let v_row = &v[key_row * d + head * hd..key_row * d + (head + 1) * hd];
                    for (out, &value) in out.iter_mut().zip(v_row) {
                        *out = value.mul_add(probability, *out);
                    }
                }
            }
        }
        let projected = self.linear.run(layer.out, &attn, t)?;
        for row in 0..t {
            for i in 0..d {
                x[row * d + i] += projected[row * d + i] + layer.out_bias[i];
            }
        }

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.conv_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut pw1 = self.linear.run(layer.pw1, &normed, t)?;
        for row in 0..t {
            for i in 0..2 * d {
                pw1[row * 2 * d + i] += layer.pw1_bias[i];
            }
            for i in 0..d {
                let gate = 1.0 / (1.0 + (-pw1[row * 2 * d + i + d]).exp());
                pw1[row * d + i] = pw1[row * 2 * d + i] * gate;
            }
        }
        let mut conv = vec![0.0f32; t * d];
        let kernel = self.config.conv_kernel;
        let pad = kernel / 2;
        for row in 0..t {
            for channel in 0..d {
                let mut sum = layer.dw_bias[channel];
                for k in 0..kernel {
                    let source = row as isize + k as isize - pad as isize;
                    if source < 0 || source >= t as isize {
                        continue;
                    }
                    let value = pw1[source as usize * d + channel];
                    // GGUF reverses `[channels, 1, kernel]` to
                    // `[kernel, 1, channels]` but keeps PyTorch's raw order.
                    sum = layer.dw_weight[channel * kernel + k].mul_add(value, sum);
                }
                let mean = layer.bn_mean[channel];
                let variance = layer.bn_var[channel] + 1e-5;
                let normalized = (sum - mean) / variance.sqrt() * layer.bn_weight[channel]
                    + layer.bn_bias[channel];
                conv[row * d + channel] = normalized;
            }
        }
        silu_inplace(&mut conv);
        let projected = self.linear.run(layer.pw2, &conv, t)?;
        for row in 0..t {
            for i in 0..d {
                x[row * d + i] += projected[row * d + i] + layer.pw2_bias[i];
            }
        }

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.ff2_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut gate = vec![0.0f32; t * self.config.ffn_dim];
        let mut up = vec![0.0f32; t * self.config.ffn_dim];
        self.linear.run_group(
            [layer.ff2_gate, layer.ff2_up],
            &normed,
            t,
            [&mut gate, &mut up],
        )?;
        for row in 0..t {
            for i in 0..self.config.ffn_dim {
                gate[row * self.config.ffn_dim + i] += layer.ff2_gate_bias[i];
                up[row * self.config.ffn_dim + i] += layer.ff2_up_bias[i];
            }
        }
        silu_inplace(&mut gate);
        for (gate, up) in gate.iter_mut().zip(&up) {
            *gate *= *up;
        }
        let down = self.linear.run(layer.ff2_down, &gate, t)?;
        for row in 0..t {
            for i in 0..d {
                x[row * d + i] +=
                    self.config.ff_residual_scale * (down[row * d + i] + layer.ff2_down_bias[i]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::add_row_bias;

    #[test]
    fn subsampling_pointwise_bias_applies_to_every_row() {
        let mut values = vec![0.0f32; 3 * 2];
        add_row_bias(&mut values, 2, &[1.0, -2.0]);
        assert_eq!(values, [1.0, -2.0, 1.0, -2.0, 1.0, -2.0]);
    }
}
