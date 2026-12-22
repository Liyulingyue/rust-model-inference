//! Parameter layout shared by the official `model.safetensors` checkpoint and
//! the ONNX v2 `enroll` + `chunk` graphs.
//!
//! ONNX F16/QInt8 initializers are converted to F32 at load; all precisions
//! share the same Rust kernels. Tensor names and group packing follow
//! `export_onnx.py` @ arbazsiddiqui/voxlock ece71a25.

use super::signal::{
    batched_linear_frames, channel_layer_norm, cross_fuse_attention, linear_frames, linear_rows,
    sigmoid,
};
use super::{tensor_f32, FEATURE_DIM, HEADS, HEAD_DIM, HIDDEN, LAYERS, NBAND};
use crate::core::tensor::TensorSource;
use crate::ops::dot_f32;
use rayon::prelude::*;

const N_HIDDEN: usize = 4 * HIDDEN;

#[derive(Clone, Debug)]
pub(super) struct Linear {
    pub(super) w: Vec<f32>,
    pub(super) b: Option<Vec<f32>>,
}

/// ONNX LSTM weight layout: gates are `[i, o, f, g]` per direction, `W`
/// `(directions, 4H, input)`, `R` `(directions, 4H, H)`, `B` `(directions, 2, 4H)`.
#[derive(Clone, Debug)]
pub(super) struct Lstm {
    pub(super) w: Vec<f32>,
    pub(super) r: Vec<f32>,
    pub(super) b: Vec<f32>,
    pub(super) directions: usize,
}

impl Lstm {
    pub(super) fn from_onnx(w: Vec<f32>, r: Vec<f32>, b: Vec<f32>, directions: usize) -> Self {
        Self {
            w,
            r,
            b,
            directions,
        }
    }

    /// Convert PyTorch's `[i, f, g, o]` packed weights into ONNX `[i, o, f, g]`.
    pub(super) fn from_torch_packed(packed: &[f32], input: usize) -> Self {
        let wi_end = N_HIDDEN * input;
        let wh_end = wi_end + N_HIDDEN * HIDDEN;
        let bi_end = wh_end + N_HIDDEN;
        let mapping = [0usize, 2, 3, 1];
        let (w_ih_p, w_hh_p, b_ih_p, b_hh_p) = (
            &packed[..wi_end],
            &packed[wi_end..wh_end],
            &packed[wh_end..bi_end],
            &packed[bi_end..],
        );
        let mut w = vec![0.0; wi_end];
        let mut r = vec![0.0; w_hh_p.len()];
        let mut b = vec![0.0; 2 * N_HIDDEN];
        for gate in 0..4 {
            let src = gate * HIDDEN;
            let dst = mapping[gate] * HIDDEN;
            w[dst * input..(dst + HIDDEN) * input]
                .copy_from_slice(&w_ih_p[src * input..(src + HIDDEN) * input]);
            r[dst * HIDDEN..(dst + HIDDEN) * HIDDEN]
                .copy_from_slice(&w_hh_p[src * HIDDEN..(src + HIDDEN) * HIDDEN]);
            b[dst..dst + HIDDEN].copy_from_slice(&b_ih_p[src..src + HIDDEN]);
            b[N_HIDDEN + dst..N_HIDDEN + dst + HIDDEN].copy_from_slice(&b_hh_p[src..src + HIDDEN]);
        }
        Self::from_onnx(w, r, b, 1)
    }

    pub(super) fn from_torch_bidirectional_packed(fwd: &[f32], rev: &[f32], input: usize) -> Self {
        let len = N_HIDDEN * (input + HIDDEN + 2);
        let mut fwd = Self::from_torch_packed(&fwd[..len], input);
        let rev = Self::from_torch_packed(&rev[..len], input);
        fwd.w.extend_from_slice(&rev.w);
        fwd.r.extend_from_slice(&rev.r);
        fwd.b.extend_from_slice(&rev.b);
        fwd.directions = 2;
        fwd
    }

    /// Run `steps` time steps of `(steps, input)` -> `(steps, directions * HIDDEN)`.
    /// `h` and `c` are `(directions * HIDDEN,)` and updated in place.
    pub(super) fn run(
        &self,
        x: &[f32],
        h: &mut [f32],
        c: &mut [f32],
        input: usize,
        steps: usize,
    ) -> Vec<f32> {
        let mut y = vec![0.0; steps * self.directions * HIDDEN];
        for dir in 0..self.directions {
            let w_dir = &self.w[dir * N_HIDDEN * input..(dir + 1) * N_HIDDEN * input];
            let r_dir = &self.r[dir * N_HIDDEN * HIDDEN..(dir + 1) * N_HIDDEN * HIDDEN];
            let b_dir = &self.b[dir * 2 * N_HIDDEN..(dir + 1) * 2 * N_HIDDEN];
            let mut gates = [0.0; 4 * HIDDEN];
            for t in 0..steps {
                let time = if dir == 0 { t } else { steps - 1 - t };
                let xrow = &x[time * input..(time + 1) * input];
                for gate in 0..4 {
                    let off = gate * HIDDEN;
                    for u in 0..HIDDEN {
                        let wi = &w_dir[(off + u) * input..(off + u + 1) * input];
                        let wh = &r_dir[(off + u) * HIDDEN..(off + u + 1) * HIDDEN];
                        gates[gate * HIDDEN + u] = dot_f32(xrow, wi, input)
                            + dot_f32(&h[dir * HIDDEN..(dir + 1) * HIDDEN], wh, HIDDEN)
                            + b_dir[off + u]
                            + b_dir[N_HIDDEN + off + u];
                    }
                }
                for u in 0..HIDDEN {
                    let i = sigmoid(gates[u]);
                    let o = sigmoid(gates[HIDDEN + u]);
                    let f = sigmoid(gates[2 * HIDDEN + u]);
                    let g = gates[3 * HIDDEN + u].tanh();
                    let cu = dir * HIDDEN + u;
                    c[cu] = f * c[cu] + i * g;
                    h[cu] = o * c[cu].tanh();
                    y[time * self.directions * HIDDEN + cu] = h[cu];
                }
            }
        }
        y
    }
}

#[derive(Clone, Debug)]
pub(super) struct Block {
    pub(super) band_norm: (Vec<f32>, Vec<f32>),
    pub(super) band_lstm: Lstm,
    pub(super) band_proj: Linear,
    pub(super) band_comm_norm: (Vec<f32>, Vec<f32>),
    pub(super) band_comm_lstm: Lstm,
    pub(super) band_comm_proj: Linear,
}

#[derive(Clone, Debug)]
pub(super) struct Conv1d {
    pub(super) w: Vec<f32>,
    pub(super) b: Vec<f32>,
    pub(super) dilation: usize,
    pub(super) pad: usize,
}

impl Conv1d {
    /// `x` is `(input, time)`, returns `(output, time)`; `w` is PyTorch
    /// `(output, input/groups, kernel)`.
    fn apply(
        &self,
        x: &[f32],
        time: usize,
        out: usize,
        input: usize,
        kernel: usize,
        groups: usize,
    ) -> Vec<f32> {
        let per_group_in = input / groups;
        let per_group_out = out / groups;
        let mut y = vec![0.0; out * time];
        y.par_chunks_mut(time).enumerate().for_each(|(o, out_row)| {
            let group = o / per_group_out;
            for t in 0..time {
                let mut sum = self.b[o];
                for k in 0..kernel {
                    let pos = t as isize + (k * self.dilation) as isize - self.pad as isize;
                    if pos >= 0 && (pos as usize) < time {
                        let row = &self.w
                            [(o * kernel + k) * per_group_in..(o * kernel + k + 1) * per_group_in];
                        let base = group * per_group_in;
                        for c in 0..per_group_in {
                            sum += x[(base + c) * time + pos as usize] * row[c];
                        }
                    }
                }
                out_row[t] = sum;
            }
        });
        y
    }
}

#[derive(Clone, Debug)]
pub(super) struct SpkLayer {
    pub(super) conv0: Conv1d,
    pub(super) bn0: [Vec<f32>; 4],
    pub(super) se1: Vec<f32>,
    pub(super) se1_b: Vec<f32>,
    pub(super) se2: Vec<f32>,
    pub(super) se2_b: Vec<f32>,
    pub(super) convs: [Conv1d; 7],
    pub(super) bns: [[Vec<f32>; 4]; 7],
    pub(super) conv2: Conv1d,
    pub(super) bn2: [Vec<f32>; 4],
}

#[derive(Clone, Debug)]
pub struct Weights {
    pub(super) wq: Linear,
    pub(super) wo: Linear,
    /// One entry per equal-width band group: `(gamma, beta, weight, bias, channels)`.
    pub(super) in_norm: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
    pub(super) blocks: Vec<Block>,
    pub(super) mk_norm: (Vec<f32>, Vec<f32>),
    pub(super) mk_1: Linear,
    pub(super) mk_3: Linear,
    /// One entry per equal-width band group, width `(count * 4 * bw, 512)`.
    pub(super) mk_5: Vec<Linear>,
    pub(super) spk_conv: Conv1d,
    pub(super) spk_layer1_bn: [Vec<f32>; 4],
    pub(super) spk_layers: Vec<SpkLayer>,
    /// `(32, 512, 128)` matching ONNX `onnx::MatMul_578`.
    pub(super) lw: Vec<f32>,
    /// `(32, 128)` matching ONNX `lb`.
    pub(super) lb: Vec<f32>,
    /// `(128, 256)` matching ONNX `onnx::MatMul_579`.
    pub(super) wkv: Vec<f32>,
    pub(super) bkv: Vec<f32>,
}

fn fused_bn(
    weight: &[f32],
    bias: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let scale: Vec<f32> = weight
        .iter()
        .zip(var)
        .map(|(&w, &v)| w / (v + eps).sqrt())
        .collect();
    let offset: Vec<f32> = bias
        .iter()
        .zip(&scale)
        .zip(mean)
        .map(|((&b, &s), &m)| b - s * m)
        .collect();
    (scale, offset)
}

/// ECAPA speaker encoder applies `Conv -> ReLU -> BatchNorm`.
fn apply_relu_bn(x: &mut [f32], channels: usize, time: usize, bn: &[Vec<f32>; 4]) {
    let (scale, offset) = fused_bn(&bn[0], &bn[1], &bn[2], &bn[3], 1e-5);
    for o in 0..channels {
        for t in 0..time {
            let idx = o * time + t;
            x[idx] = x[idx].max(0.0) * scale[o] + offset[o];
        }
    }
}

fn transpose2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

/// PyTorch `(out, in/groups, kernel)` -> Rust `(out, kernel, in/groups)`.
fn transpose3d(x: &[f32], out: usize, kernel: usize) -> Vec<f32> {
    assert_eq!(x.len() % (out * kernel), 0);
    let per_in = x.len() / (out * kernel);
    let mut y = vec![0.0; out * kernel * per_in];
    for o in 0..out {
        for k in 0..kernel {
            for c in 0..per_in {
                y[(o * kernel + k) * per_in + c] = x[(o * per_in + c) * kernel + k];
            }
        }
    }
    y
}

fn matmul2d(a: &[f32], rows: usize, inner: usize, b: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut sum = 0.0;
            for k in 0..inner {
                sum += a[r * inner + k] * b[k * cols + c];
            }
            out[r * cols + c] = sum;
        }
    }
    out
}

impl Weights {
    pub(super) fn from_safetensors(source: &dyn TensorSource) -> Result<Self, String> {
        let p = "spk_ft.context.encoder.spk_model";
        let st = |name: &str, shape: &[usize]| tensor_f32(source, name, shape);
        let groups = super::signal::band_groups();
        let in_norm = groups
            .iter()
            .map(|&(first, count, bw, _)| {
                let channels = count * 3 * bw;
                let mut g = Vec::new();
                let mut b = Vec::new();
                let mut w = Vec::new();
                let mut c = Vec::new();
                for band in first..first + count {
                    g.extend(st(
                        &format!("sep_model.subband_norm.BN.{band}.0.weight"),
                        &[3 * bw],
                    )?);
                    b.extend(st(
                        &format!("sep_model.subband_norm.BN.{band}.0.bias"),
                        &[3 * bw],
                    )?);
                    w.extend(st(
                        &format!("sep_model.subband_norm.BN.{band}.1.weight"),
                        &[FEATURE_DIM, 3 * bw, 1],
                    )?);
                    c.extend(st(
                        &format!("sep_model.subband_norm.BN.{band}.1.bias"),
                        &[FEATURE_DIM],
                    )?);
                }
                Ok((g, b, w, c, channels))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mk = "sep_model.band_masker.mask";
        let mut mk_norm_w = Vec::new();
        let mut mk_norm_b = Vec::new();
        for band in 0..NBAND {
            mk_norm_w.extend(st(&format!("{mk}.{band}.0.weight"), &[FEATURE_DIM])?);
            mk_norm_b.extend(st(&format!("{mk}.{band}.0.bias"), &[FEATURE_DIM])?);
        }
        let mk_norm = (mk_norm_w, mk_norm_b);
        let mut mk_w1 = Vec::new();
        let mut mk_c1 = Vec::new();
        let mut mk_w3 = Vec::new();
        let mut mk_c3 = Vec::new();
        for band in 0..NBAND {
            mk_w1.extend(st(
                &format!("{mk}.{band}.1.weight"),
                &[512, FEATURE_DIM, 1],
            )?);
            mk_c1.extend(st(&format!("{mk}.{band}.1.bias"), &[512])?);
            mk_w3.extend(st(&format!("{mk}.{band}.3.weight"), &[512, 512, 1])?);
            mk_c3.extend(st(&format!("{mk}.{band}.3.bias"), &[512])?);
        }
        let mk_5 = groups
            .iter()
            .map(|&(first, count, bw, _)| {
                let mut w = Vec::new();
                let mut b = Vec::new();
                for band in first..first + count {
                    w.extend(st(&format!("{mk}.{band}.5.weight"), &[4 * bw, 512, 1])?);
                    b.extend(st(&format!("{mk}.{band}.5.bias"), &[4 * bw])?);
                }
                Ok(Linear { w, b: Some(b) })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut blocks = Vec::new();
        for layer in 0..LAYERS {
            let root = format!("sep_model.separator.separation.{layer}");
            let br = format!("{root}.band_rnn.rnn");
            let bc = format!("{root}.band_comm.rnn");
            let mut band_raw = Vec::new();
            for name in ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"] {
                let shape = if name.starts_with("weight_ih") {
                    vec![N_HIDDEN, FEATURE_DIM]
                } else if name.starts_with("weight_hh") {
                    vec![N_HIDDEN, HIDDEN]
                } else {
                    vec![N_HIDDEN]
                };
                band_raw.extend(st(&format!("{br}.{name}"), &shape)?);
            }
            let mut comm_fwd = Vec::new();
            let mut comm_rev = Vec::new();
            for (target, suffix) in [(&mut comm_fwd, ""), (&mut comm_rev, "_reverse")] {
                for name in ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"] {
                    let shape = if name.starts_with("weight_ih") {
                        vec![N_HIDDEN, FEATURE_DIM]
                    } else if name.starts_with("weight_hh") {
                        vec![N_HIDDEN, HIDDEN]
                    } else {
                        vec![N_HIDDEN]
                    };
                    target.extend(st(&format!("{bc}.{name}{suffix}"), &shape)?);
                }
            }
            blocks.push(Block {
                band_norm: (
                    st(&format!("{root}.band_rnn.norm.weight"), &[FEATURE_DIM])?,
                    st(&format!("{root}.band_rnn.norm.bias"), &[FEATURE_DIM])?,
                ),
                band_lstm: Lstm::from_torch_packed(&band_raw, FEATURE_DIM),
                band_proj: Linear {
                    w: st(
                        &format!("{root}.band_rnn.proj.weight"),
                        &[FEATURE_DIM, HIDDEN],
                    )?,
                    b: Some(st(&format!("{root}.band_rnn.proj.bias"), &[FEATURE_DIM])?),
                },
                band_comm_norm: (
                    st(&format!("{root}.band_comm.norm.weight"), &[FEATURE_DIM])?,
                    st(&format!("{root}.band_comm.norm.bias"), &[FEATURE_DIM])?,
                ),
                band_comm_lstm: Lstm::from_torch_bidirectional_packed(
                    &comm_fwd,
                    &comm_rev,
                    FEATURE_DIM,
                ),
                band_comm_proj: Linear {
                    w: st(
                        &format!("{root}.band_comm.proj.weight"),
                        &[FEATURE_DIM, 2 * HIDDEN],
                    )?,
                    b: Some(st(&format!("{root}.band_comm.proj.bias"), &[FEATURE_DIM])?),
                },
            });
        }
        let d = HEADS * HEAD_DIM;
        let mha = "spk_ft.context.attenFuse.multihead_attn";
        let in_proj_w = st(&format!("{mha}.in_proj_weight"), &[3 * d, d])?;
        let in_proj_b = st(&format!("{mha}.in_proj_bias"), &[3 * d])?;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let wq_w: Vec<f32> = in_proj_w[..d * d].iter().map(|&v| v * scale).collect();
        let wq_b: Vec<f32> = in_proj_b[..d].iter().map(|&v| v * scale).collect();
        let fc_w = st("spk_ft.context.fusionLayer.fc.linear.weight", &[d, d])?;
        let fc_b = st("spk_ft.context.fusionLayer.fc.linear.bias", &[d])?;
        let out_w = st(&format!("{mha}.out_proj.weight"), &[d, d])?;
        let out_b = st(&format!("{mha}.out_proj.bias"), &[d])?;
        let wo_w = matmul2d(&fc_w, d, d, &out_w, d);
        let wo_b: Vec<f32> = fc_b
            .iter()
            .enumerate()
            .map(|(row, &bias)| {
                let mut sum = bias;
                for k in 0..d {
                    sum += fc_w[row * d + k] * out_b[k];
                }
                sum
            })
            .collect();
        let mut lw = Vec::new();
        let mut lb = Vec::new();
        for band in 0..NBAND {
            lw.extend(st(
                &format!("spk_ft.context.attenFuse.Linear.{band}.weight"),
                &[d, 512],
            )?);
            lb.extend(st(
                &format!("spk_ft.context.attenFuse.Linear.{band}.bias"),
                &[d],
            )?);
        }
        let spk_conv = Conv1d {
            w: transpose3d(
                &st(&format!("{p}.layer1.conv.weight"), &[512, 80, 5])?,
                512,
                5,
            ),
            b: st(&format!("{p}.layer1.conv.bias"), &[512])?,
            dilation: 1,
            pad: 2,
        };
        let spk_layer1_bn = [
            st(&format!("{p}.layer1.bn.weight"), &[512])?,
            st(&format!("{p}.layer1.bn.bias"), &[512])?,
            st(&format!("{p}.layer1.bn.running_mean"), &[512])?,
            st(&format!("{p}.layer1.bn.running_var"), &[512])?,
        ];
        let mut spk_layers = Vec::new();
        for (layer, dilation) in [(2, 2usize), (3, 3), (4, 4)] {
            let root = format!("{p}.layer{layer}.se_res2block");
            let mut convs = Vec::new();
            let mut bns = Vec::new();
            for j in 0..7 {
                convs.push(Conv1d {
                    w: transpose3d(
                        &st(&format!("{root}.1.convs.{j}.weight"), &[64, 64, 3])?,
                        64,
                        3,
                    ),
                    b: st(&format!("{root}.1.convs.{j}.bias"), &[64])?,
                    dilation,
                    pad: dilation,
                });
                let mut bn = Vec::new();
                for name in ["weight", "bias", "running_mean", "running_var"] {
                    bn.extend(st(&format!("{root}.1.bns.{j}.{name}"), &[64])?);
                }
                bns.push([
                    bn[0..64].to_vec(),
                    bn[64..128].to_vec(),
                    bn[128..192].to_vec(),
                    bn[192..256].to_vec(),
                ]);
            }
            let mut bn0 = Vec::new();
            for name in ["weight", "bias", "running_mean", "running_var"] {
                bn0.extend(st(&format!("{root}.0.bn.{name}"), &[512])?);
            }
            let mut bn2 = Vec::new();
            for name in ["weight", "bias", "running_mean", "running_var"] {
                bn2.extend(st(&format!("{root}.2.bn.{name}"), &[512])?);
            }
            spk_layers.push(SpkLayer {
                conv0: Conv1d {
                    w: st(&format!("{root}.0.conv.weight"), &[512, 512, 1])?,
                    b: st(&format!("{root}.0.conv.bias"), &[512])?,
                    dilation: 1,
                    pad: 0,
                },
                bn0: [
                    bn0[0..512].to_vec(),
                    bn0[512..1024].to_vec(),
                    bn0[1024..1536].to_vec(),
                    bn0[1536..2048].to_vec(),
                ],
                se1: st(&format!("{root}.3.linear1.weight"), &[128, 512])?,
                se1_b: st(&format!("{root}.3.linear1.bias"), &[128])?,
                se2: st(&format!("{root}.3.linear2.weight"), &[512, 128])?,
                se2_b: st(&format!("{root}.3.linear2.bias"), &[512])?,
                convs: convs.try_into().unwrap(),
                bns: bns.try_into().unwrap(),
                conv2: Conv1d {
                    w: st(&format!("{root}.2.conv.weight"), &[512, 512, 1])?,
                    b: st(&format!("{root}.2.conv.bias"), &[512])?,
                    dilation: 1,
                    pad: 0,
                },
                bn2: [
                    bn2[0..512].to_vec(),
                    bn2[512..1024].to_vec(),
                    bn2[1024..1536].to_vec(),
                    bn2[1536..2048].to_vec(),
                ],
            });
        }
        Ok(Self {
            wq: Linear {
                w: wq_w,
                b: Some(wq_b),
            },
            wo: Linear {
                w: wo_w,
                b: Some(wo_b),
            },
            in_norm,
            blocks,
            mk_norm,
            mk_1: Linear {
                w: mk_w1,
                b: Some(mk_c1),
            },
            mk_3: Linear {
                w: mk_w3,
                b: Some(mk_c3),
            },
            mk_5,
            spk_conv,
            spk_layer1_bn,
            spk_layers,
            lw,
            lb,
            wkv: in_proj_w[d * d..].to_vec(),
            bkv: in_proj_b[d..].to_vec(),
        })
    }

    /// ECAPA `_get_frame_level_feat` up to layer 4 (no ASTP / speaker head).
    /// `fbank` is `(frames, 80)`; returns `(frames, 512)` flattened as `(512, frames)`.
    pub(super) fn speaker_frame_level(
        &self,
        fbank: &[f32],
        frames: usize,
    ) -> Result<Vec<f32>, String> {
        if fbank.len() != frames * 80 {
            return Err("VoxLock unexpected fbank shape".into());
        }
        let mut x = self.speaker_layer1(fbank, frames);
        for layer in &self.spk_layers {
            x = layer.resblock(&x, frames);
        }
        Ok(transpose2d(&x, 512, frames))
    }

    fn speaker_layer1(&self, fbank: &[f32], frames: usize) -> Vec<f32> {
        let x = transpose2d(fbank, frames, 80);
        let mut x = self.spk_conv.apply(&x, frames, 512, 80, 5, 1);
        apply_relu_bn(&mut x, 512, frames, &self.spk_layer1_bn);
        x
    }

    pub(super) fn enroll_kv(&self, e: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let fc = super::CONTEXT_FRAMES;
        let d = HEADS * HEAD_DIM;
        let mut k = vec![0.0; NBAND * HEADS * HEAD_DIM * fc];
        let mut v = vec![0.0; NBAND * HEADS * fc * HEAD_DIM];
        k.par_chunks_mut(HEADS * HEAD_DIM * fc)
            .zip(v.par_chunks_mut(HEADS * fc * HEAD_DIM))
            .enumerate()
            .for_each(|(band, (k_band, v_band))| {
                let proj = linear_rows(
                    e,
                    fc,
                    512,
                    d,
                    &self.lw[band * d * 512..(band + 1) * d * 512],
                    Some(&self.lb[band * d..(band + 1) * d]),
                );
                let kv = linear_rows(&proj, fc, d, 2 * d, &self.wkv, Some(&self.bkv));
                for h in 0..HEADS {
                    for c in 0..HEAD_DIM {
                        for frame in 0..fc {
                            k_band[(h * HEAD_DIM + c) * fc + frame] =
                                kv[frame * 2 * d + h * HEAD_DIM + c];
                            v_band[(h * fc + frame) * HEAD_DIM + c] =
                                kv[frame * 2 * d + d + h * HEAD_DIM + c];
                        }
                    }
                }
            });
        (k, v)
    }

    pub(super) fn band_input(
        &self,
        group: usize,
        sub: &[f32],
        feat: &mut [f32],
        band_offset: usize,
        frames: usize,
    ) {
        let (g, b, w, c, _) = &self.in_norm[group];
        let count = c.len() / FEATURE_DIM;
        let channels = g.len() / count;
        let out = &mut feat[band_offset * frames..(band_offset + count * FEATURE_DIM) * frames];
        out.par_chunks_mut(FEATURE_DIM * frames)
            .enumerate()
            .for_each(|(band, feat_band)| {
                let x_start = band * channels * frames;
                let mut x = sub[x_start..x_start + channels * frames].to_vec();
                let g_off = band * channels;
                channel_layer_norm(
                    &mut x,
                    channels,
                    frames,
                    &g[g_off..g_off + channels],
                    &b[g_off..g_off + channels],
                    1e-5,
                );
                let mut x_time_major = vec![0.0; frames * channels];
                for t in 0..frames {
                    for c in 0..channels {
                        x_time_major[t * channels + c] = x[c * frames + t];
                    }
                }
                let w_off = band * FEATURE_DIM * channels;
                let c_off = band * FEATURE_DIM;
                let y = linear_frames(
                    &x_time_major,
                    channels,
                    FEATURE_DIM,
                    frames,
                    &w[w_off..w_off + FEATURE_DIM * channels],
                    Some(&c[c_off..c_off + FEATURE_DIM]),
                );
                for t in 0..frames {
                    for o in 0..FEATURE_DIM {
                        feat_band[o * frames + t] = y[o * frames + t];
                    }
                }
            });
    }

    pub(super) fn cross_fuse(&self, feat: &mut [f32], k: &[f32], v: &[f32], frames: usize) {
        let att = cross_fuse_attention(
            feat,
            &self.wq.w,
            self.wq.b.as_deref().unwrap(),
            k,
            v,
            frames,
        );
        let wo_b = self.wo.b.as_deref().unwrap();
        feat.par_chunks_mut(FEATURE_DIM * frames)
            .enumerate()
            .for_each(|(b, feat_b)| {
                for o in 0..FEATURE_DIM {
                    let row = &self.wo.w[o * FEATURE_DIM..(o + 1) * FEATURE_DIM];
                    for t in 0..frames {
                        let mut sum = wo_b[o];
                        for c in 0..FEATURE_DIM {
                            sum += row[c] * att[(b * frames + t) * FEATURE_DIM + c];
                        }
                        feat_b[o * frames + t] *= sum;
                    }
                }
            });
    }

    pub(super) fn separator(&self, feat: &mut [f32], state: &mut super::LstmState, frames: usize) {
        let mut x = feat.to_vec();
        for (layer, block) in self.blocks.iter().enumerate() {
            let mut band = vec![0.0; NBAND * FEATURE_DIM * frames];
            let layer_base = layer * NBAND * HIDDEN;
            let h_layer = &mut state.h[layer_base..layer_base + NBAND * HIDDEN];
            let c_layer = &mut state.c[layer_base..layer_base + NBAND * HIDDEN];
            band.par_chunks_mut(FEATURE_DIM * frames)
                .zip(x.par_chunks(FEATURE_DIM * frames))
                .zip(
                    h_layer
                        .par_chunks_mut(HIDDEN)
                        .zip(c_layer.par_chunks_mut(HIDDEN)),
                )
                .for_each(|((band_band, original), (h, c))| {
                    let mut normed = original.to_vec();
                    channel_layer_norm(
                        &mut normed,
                        FEATURE_DIM,
                        frames,
                        &block.band_norm.0,
                        &block.band_norm.1,
                        1e-5,
                    );
                    let mut transposed = vec![0.0; frames * FEATURE_DIM];
                    for t in 0..frames {
                        for c in 0..FEATURE_DIM {
                            transposed[t * FEATURE_DIM + c] = normed[c * frames + t];
                        }
                    }
                    let output = block.band_lstm.run(&transposed, h, c, FEATURE_DIM, frames);
                    let projected = linear_frames(
                        &output,
                        HIDDEN,
                        FEATURE_DIM,
                        frames,
                        &block.band_proj.w,
                        block.band_proj.b.as_deref(),
                    );
                    for t in 0..frames {
                        for c in 0..FEATURE_DIM {
                            band_band[c * frames + t] =
                                original[c * frames + t] + projected[c * frames + t];
                        }
                    }
                });
            for t in 0..frames {
                let mut comm_in = vec![0.0; NBAND * FEATURE_DIM];
                for b in 0..NBAND {
                    for c in 0..FEATURE_DIM {
                        comm_in[b * FEATURE_DIM + c] = band[(b * FEATURE_DIM + c) * frames + t];
                    }
                }
                let mean = comm_in.iter().sum::<f32>() / comm_in.len() as f32;
                let var = comm_in.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
                    / comm_in.len() as f32;
                let inv = (var + 1e-5).sqrt().recip();
                for b in 0..NBAND {
                    for c in 0..FEATURE_DIM {
                        let idx = b * FEATURE_DIM + c;
                        comm_in[idx] = (comm_in[idx] - mean) * inv * block.band_comm_norm.0[c]
                            + block.band_comm_norm.1[c];
                    }
                }
                let mut comm_h = vec![0.0; 2 * HIDDEN];
                let mut comm_c = vec![0.0; 2 * HIDDEN];
                let comm_out = block.band_comm_lstm.run(
                    &comm_in,
                    &mut comm_h,
                    &mut comm_c,
                    FEATURE_DIM,
                    NBAND,
                );
                let proj = linear_rows(
                    &comm_out,
                    NBAND,
                    2 * HIDDEN,
                    FEATURE_DIM,
                    &block.band_comm_proj.w,
                    block.band_comm_proj.b.as_deref(),
                );
                for b in 0..NBAND {
                    for c in 0..FEATURE_DIM {
                        let idx = (b * FEATURE_DIM + c) * frames + t;
                        x[idx] = band[idx] + proj[b * FEATURE_DIM + c];
                    }
                }
            }
        }
        feat.copy_from_slice(&x);
    }

    pub(super) fn band_masker(
        &self,
        feat: &[f32],
        re: &[f32],
        im: &[f32],
        frames: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut y = vec![0.0; NBAND * FEATURE_DIM * frames];
        y.par_chunks_mut(FEATURE_DIM * frames)
            .enumerate()
            .for_each(|(b, y_band)| {
                let off = b * FEATURE_DIM * frames;
                y_band.copy_from_slice(&feat[off..off + FEATURE_DIM * frames]);
                let norm_off = b * FEATURE_DIM;
                channel_layer_norm(
                    y_band,
                    FEATURE_DIM,
                    frames,
                    &self.mk_norm.0[norm_off..norm_off + FEATURE_DIM],
                    &self.mk_norm.1[norm_off..norm_off + FEATURE_DIM],
                    1e-5,
                );
            });
        let mut y1 = batched_linear_frames(
            &y,
            NBAND,
            FEATURE_DIM,
            512,
            frames,
            &self.mk_1.w,
            self.mk_1.b.as_deref(),
        );
        for v in y1.iter_mut() {
            *v = v.tanh();
        }
        let mut y3 = batched_linear_frames(
            &y1,
            NBAND,
            512,
            512,
            frames,
            &self.mk_3.w,
            self.mk_3.b.as_deref(),
        );
        for v in y3.iter_mut() {
            *v = v.tanh();
        }
        let mut er = vec![0.0; super::N_FREQ * frames];
        let mut ei = vec![0.0; super::N_FREQ * frames];
        let groups = super::signal::band_groups();
        for (group, &(first, count, bw, bin_offset)) in groups.iter().enumerate() {
            let o = batched_linear_frames(
                &y3[first * 512 * frames..(first + count) * 512 * frames],
                count,
                512,
                4 * bw,
                frames,
                &self.mk_5[group].w,
                self.mk_5[group].b.as_deref(),
            );
            for g in 0..count {
                let offset = bin_offset + g * bw;
                for t in 0..frames {
                    for i in 0..bw {
                        let base = g * 4 * bw;
                        let mr = o[(base + i) * frames + t]
                            * sigmoid(o[(base + 2 * bw + i) * frames + t]);
                        let mi = o[(base + bw + i) * frames + t]
                            * sigmoid(o[(base + 3 * bw + i) * frames + t]);
                        let bin = offset + i;
                        let sr = re[bin * frames + t];
                        let si = im[bin * frames + t];
                        er[bin * frames + t] = sr * mr - si * mi;
                        ei[bin * frames + t] = sr * mi + si * mr;
                    }
                }
            }
        }
        (er, ei)
    }
}

impl SpkLayer {
    fn resblock(&self, x: &[f32], time: usize) -> Vec<f32> {
        let mut y = self.conv0.apply(x, time, 512, 512, 1, 1);
        apply_relu_bn(&mut y, 512, time, &self.bn0);

        let mut chunks: Vec<Vec<f32>> = (0..8)
            .map(|group| {
                let mut chunk = vec![0.0; 64 * time];
                let start = group * 64 * time;
                chunk.copy_from_slice(&y[start..start + 64 * time]);
                chunk
            })
            .collect();
        let mut h = chunks[0].clone();
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(8);
        for j in 0..7 {
            let mut z = self.convs[j].apply(&h, time, 64, 64, 3, 1);
            apply_relu_bn(&mut z, 64, time, &self.bns[j]);
            if j < 6 {
                for c in 0..64 {
                    for t in 0..time {
                        h[c * time + t] = z[c * time + t] + chunks[j + 1][c * time + t];
                    }
                }
            }
            parts.push(z);
        }
        parts.push(chunks.pop().unwrap());
        let mut merged = vec![0.0; 512 * time];
        for (group, part) in parts.iter().enumerate() {
            merged[group * 64 * time..(group + 1) * 64 * time].copy_from_slice(part);
        }

        let mut y2 = self.conv2.apply(&merged, time, 512, 512, 1, 1);
        apply_relu_bn(&mut y2, 512, time, &self.bn2);

        let mut se_in = vec![0.0; 512];
        for o in 0..512 {
            se_in[o] = (0..time).map(|t| y2[o * time + t]).sum::<f32>() / time as f32;
        }
        let h1 = linear_rows(&se_in, 1, 512, 128, &self.se1, Some(&self.se1_b))
            .into_iter()
            .map(|v| v.max(0.0))
            .collect::<Vec<_>>();
        let gate = linear_rows(&h1, 1, 128, 512, &self.se2, Some(&self.se2_b));
        for o in 0..512 {
            let factor = sigmoid(gate[o]);
            for t in 0..time {
                let idx = o * time + t;
                y2[idx] = y2[idx] * factor + x[idx];
            }
        }
        y2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_lstm_gates_are_reordered_to_onnx() {
        let input = 1;
        let mut packed = vec![0.0; N_HIDDEN * input + N_HIDDEN * HIDDEN + 2 * N_HIDDEN];
        for gate in 0..4 {
            for unit in 0..HIDDEN {
                packed[gate * HIDDEN + unit] = (gate + 1) as f32;
            }
        }
        let lstm = Lstm::from_torch_packed(&packed, input);
        assert_eq!(lstm.w[0], 1.0);
        assert_eq!(lstm.w[HIDDEN], 4.0);
        assert_eq!(lstm.w[2 * HIDDEN], 2.0);
        assert_eq!(lstm.w[3 * HIDDEN], 3.0);
    }
}
