//! Parameter layout shared by the official `model.safetensors` checkpoint and
//! the ONNX v2 `enroll` + `chunk` graphs.
//!
//! ONNX F16/QInt8 initializers are converted to F32 at load; all precisions
//! share the same Rust kernels. Tensor names and group packing follow
//! `export_onnx.py` @ arbazsiddiqui/voxlock ece71a25.

use super::signal::{
    channel_layer_norm, cross_fuse_attention, linear_frames_t, linear_rows, linear_rows_t_seq,
    matmul_nt_cols, matmul_nt_into, matmul_nt_into_seq_scratch, matmul_nt_packed_rows_seq,
    pack_col_panels, sigmoid,
};
#[cfg(target_arch = "aarch64")]
use super::signal::{
    matmul_nt_packed_padded_into_seq, matmul_nt_packed_rows_into, transpose_rows_4x4,
};
use super::{tensor_f32, FEATURE_DIM, HEADS, HEAD_DIM, HIDDEN, LAYERS, NBAND};
use crate::core::tensor::TensorSource;
#[cfg(test)]
use crate::ops::dot_f32;
use rayon::prelude::*;

const N_HIDDEN: usize = 4 * HIDDEN;

fn apply_band_masks(masks: &[f32], re: &[f32], im: &[f32], frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mut er = vec![0.0; super::N_FREQ * frames];
    let mut ei = vec![0.0; super::N_FREQ * frames];
    for &(_first, count, bw, bin_offset) in &super::signal::band_groups() {
        let group_offset = 4 * bin_offset * frames;
        for group in 0..count {
            let band_offset = group_offset + group * frames * 4 * bw;
            let bin_base = bin_offset + group * bw;
            for frame in 0..frames {
                let base = band_offset + frame * 4 * bw;
                for bin_in_band in 0..bw {
                    let mr =
                        masks[base + bin_in_band] * sigmoid(masks[base + 2 * bw + bin_in_band]);
                    let mi = masks[base + bw + bin_in_band]
                        * sigmoid(masks[base + 3 * bw + bin_in_band]);
                    let bin = bin_base + bin_in_band;
                    let sr = re[bin * frames + frame];
                    let si = im[bin * frames + frame];
                    er[bin * frames + frame] = sr * mr - si * mi;
                    ei[bin * frames + frame] = sr * mi + si * mr;
                }
            }
        }
    }
    (er, ei)
}

#[derive(Clone, Debug)]
pub(super) struct Linear {
    pub(super) w: Vec<f32>,
    /// Same matrix as [`Self::w`], transposed to `(input, output)` for the
    /// tiled CPU GEMM.  Stacked projections keep the leading band axis.
    pub(super) wt: Vec<f32>,
    pub(super) wt_packed: Vec<f32>,
    pub(super) b: Option<Vec<f32>>,
}

impl Linear {
    pub(super) fn single(w: Vec<f32>, b: Option<Vec<f32>>, input: usize, output: usize) -> Self {
        let wt = transpose2d(&w, output, input);
        let wt_packed = super::signal::pack_col_panels(&wt, input, output);
        Self {
            w,
            wt,
            wt_packed,
            b,
        }
    }

    pub(super) fn batched(
        w: Vec<f32>,
        b: Option<Vec<f32>>,
        bands: usize,
        input: usize,
        output: usize,
    ) -> Self {
        let mut wt = Vec::with_capacity(w.len());
        for band in 0..bands {
            let start = band * output * input;
            wt.extend(transpose2d(
                &w[start..start + output * input],
                output,
                input,
            ));
        }
        let mut wt_packed = Vec::with_capacity(wt.len());
        for band in 0..bands {
            let start = band * input * output;
            wt_packed.extend(super::signal::pack_col_panels(
                &wt[start..start + input * output],
                input,
                output,
            ));
        }
        Self {
            w,
            wt,
            wt_packed,
            b,
        }
    }
}

/// ONNX LSTM weight layout: gates are `[i, o, f, g]` per direction, `W`
/// `(directions, 4H, input)`, `R` `(directions, 4H, H)`, `B` `(directions, 2, 4H)`.
#[derive(Clone, Debug)]
pub(super) struct Lstm {
    pub(super) w: Vec<f32>,
    pub(super) r: Vec<f32>,
    pub(super) wt: Vec<f32>,
    pub(super) rt: Vec<f32>,
    pub(super) wt_packed: Vec<f32>,
    pub(super) rt_packed: Vec<f32>,
    pub(super) b: Vec<f32>,
    pub(super) directions: usize,
}

#[derive(Default)]
pub(super) struct LstmScratch {
    xw: Vec<f32>,
    y: Vec<f32>,
}

impl Lstm {
    pub(super) fn from_onnx(w: Vec<f32>, r: Vec<f32>, b: Vec<f32>, directions: usize) -> Self {
        let input = if directions == 0 {
            0
        } else {
            w.len() / (directions * N_HIDDEN)
        };
        let mut wt = Vec::with_capacity(w.len());
        let mut rt = Vec::with_capacity(r.len());
        for dir in 0..directions {
            let w_start = dir * N_HIDDEN * input;
            let r_start = dir * N_HIDDEN * HIDDEN;
            wt.extend(transpose2d(
                &w[w_start..w_start + N_HIDDEN * input],
                N_HIDDEN,
                input,
            ));
            rt.extend(transpose2d(
                &r[r_start..r_start + N_HIDDEN * HIDDEN],
                N_HIDDEN,
                HIDDEN,
            ));
        }
        let mut wt_packed = Vec::with_capacity(wt.len());
        let mut rt_packed = Vec::with_capacity(rt.len());
        for dir in 0..directions {
            wt_packed.extend(pack_col_panels(
                &wt[dir * input * N_HIDDEN..(dir + 1) * input * N_HIDDEN],
                input,
                N_HIDDEN,
            ));
            rt_packed.extend(pack_col_panels(
                &rt[dir * HIDDEN * N_HIDDEN..(dir + 1) * HIDDEN * N_HIDDEN],
                HIDDEN,
                N_HIDDEN,
            ));
        }
        Self {
            w,
            r,
            wt,
            rt,
            wt_packed,
            rt_packed,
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
        let fwd = Self::from_torch_packed(&fwd[..len], input);
        let rev = Self::from_torch_packed(&rev[..len], input);
        let mut w = fwd.w;
        w.extend_from_slice(&rev.w);
        let mut r = fwd.r;
        r.extend_from_slice(&rev.r);
        let mut b = fwd.b;
        b.extend_from_slice(&rev.b);
        Self::from_onnx(w, r, b, 2)
    }

    /// Run `steps` time steps of `(steps, input)` -> `(steps, directions * HIDDEN)`.
    /// `h` and `c` are `(directions * HIDDEN,)` and updated in place.
    #[cfg(test)]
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

    /// Run a batch of independent sequences in parallel through the same
    /// weights.
    ///
    /// `x` is `(batch, steps, input)`, `h`/`c` are
    /// `(batch, directions * HIDDEN)`, and the result is
    /// `(batch, steps, directions * HIDDEN)`.  The input projection is one
    /// GEMM for every token; each recurrent step reuses the same transposed
    /// `R` matrix across all sequences in a single GEMM instead of issuing one
    /// dot product per sequence and output unit.
    #[cfg(test)]
    pub(super) fn run_batched(
        &self,
        x: &[f32],
        h: &mut [f32],
        c: &mut [f32],
        batch: usize,
        steps: usize,
        input: usize,
    ) -> Vec<f32> {
        let mut scratch = LstmScratch::default();
        self.run_batched_into(x, h, c, batch, steps, input, &mut scratch)
            .to_vec()
    }

    pub(super) fn run_batched_into<'a>(
        &self,
        x: &[f32],
        h: &mut [f32],
        c: &mut [f32],
        batch: usize,
        steps: usize,
        input: usize,
        scratch: &'a mut LstmScratch,
    ) -> &'a [f32] {
        let output_width = self.directions * HIDDEN;
        let tokens = batch * steps;
        let xw_len = tokens * N_HIDDEN;
        if scratch.xw.len() < xw_len {
            scratch.xw.resize(xw_len, 0.0);
        }
        let y_len = tokens * output_width;
        if scratch.y.len() < y_len {
            scratch.y.resize(y_len, 0.0);
        }
        #[cfg(target_arch = "aarch64")]
        let packed = crate::ops::has_neon();
        for dir in 0..self.directions {
            let wt = &self.wt[dir * input * N_HIDDEN..(dir + 1) * input * N_HIDDEN];
            #[cfg(target_arch = "aarch64")]
            if packed {
                matmul_nt_packed_rows_into(
                    x,
                    tokens,
                    input,
                    &self.wt_packed[dir * input * N_HIDDEN..(dir + 1) * input * N_HIDDEN],
                    N_HIDDEN,
                    &mut scratch.xw[..xw_len],
                );
            } else {
                matmul_nt_into(x, tokens, input, wt, N_HIDDEN, &mut scratch.xw[..xw_len]);
            }
            #[cfg(not(target_arch = "aarch64"))]
            matmul_nt_into(x, tokens, input, wt, N_HIDDEN, &mut scratch.xw[..xw_len]);
            let xw = &scratch.xw[..xw_len];
            let y = &mut scratch.y[..y_len];
            let rt = &self.rt[dir * HIDDEN * N_HIDDEN..(dir + 1) * HIDDEN * N_HIDDEN];
            let rt_packed = &self.rt_packed[dir * HIDDEN * N_HIDDEN..(dir + 1) * HIDDEN * N_HIDDEN];
            let b_dir = &self.b[dir * 2 * N_HIDDEN..(dir + 1) * 2 * N_HIDDEN];
            let bias: Vec<f32> = (0..N_HIDDEN)
                .map(|u| b_dir[u] + b_dir[N_HIDDEN + u])
                .collect();
            let dir_offset = dir * HIDDEN;
            let threads = rayon::current_num_threads().max(1);
            if batch >= threads * 4 {
                let workers = threads.min(batch.div_ceil(8).max(1));
                let batch_chunk = batch.div_ceil(workers);
                h.par_chunks_mut(batch_chunk * output_width)
                    .zip(c.par_chunks_mut(batch_chunk * output_width))
                    .zip(y.par_chunks_mut(batch_chunk * steps * output_width))
                    .zip(xw.par_chunks(batch_chunk * steps * N_HIDDEN))
                    .for_each(|(((h_chunk, c_chunk), y_chunk), xw_chunk)| {
                        let rows = h_chunk.len() / output_width;
                        let mut h_in = Vec::new();
                        let mut hr = Vec::new();
                        let mut transpose = Vec::new();
                        for step in 0..steps {
                            let time = if dir == 0 { step } else { steps - 1 - step };
                            recurrent_rows_into(
                                h_chunk,
                                rows,
                                output_width,
                                dir_offset,
                                rt,
                                rt_packed,
                                &mut h_in,
                                &mut hr,
                                &mut transpose,
                            );
                            for row in 0..rows {
                                let xw_offset = (row * steps + time) * N_HIDDEN;
                                let h_offset = row * output_width + dir_offset;
                                let y_offset = (row * steps + time) * output_width + dir_offset;
                                lstm_update_row(
                                    &xw_chunk[xw_offset..xw_offset + N_HIDDEN],
                                    &hr[row * N_HIDDEN..(row + 1) * N_HIDDEN],
                                    &bias,
                                    &mut h_chunk[h_offset..h_offset + HIDDEN],
                                    &mut c_chunk[h_offset..h_offset + HIDDEN],
                                    &mut y_chunk[y_offset..y_offset + HIDDEN],
                                );
                            }
                        }
                    });
            } else {
                let mut h_in = vec![0.0; batch * HIDDEN];
                let mut hr = vec![0.0; N_HIDDEN * batch];
                let mut hr_row = vec![0.0; N_HIDDEN];
                for step in 0..steps {
                    let time = if dir == 0 { step } else { steps - 1 - step };
                    for b in 0..batch {
                        let offset = b * output_width + dir_offset;
                        h_in[b * HIDDEN..(b + 1) * HIDDEN]
                            .copy_from_slice(&h[offset..offset + HIDDEN]);
                    }
                    matmul_nt_cols(&h_in, batch, HIDDEN, rt, N_HIDDEN, 0, N_HIDDEN, &mut hr);
                    for b in 0..batch {
                        for o in 0..N_HIDDEN {
                            hr_row[o] = hr[o * batch + b];
                        }
                        let xw_offset = (b * steps + time) * N_HIDDEN;
                        let state_offset = b * output_width + dir_offset;
                        let y_offset = (b * steps + time) * output_width + dir_offset;
                        lstm_update_row(
                            &xw[xw_offset..xw_offset + N_HIDDEN],
                            &hr_row,
                            &bias,
                            &mut h[state_offset..state_offset + HIDDEN],
                            &mut c[state_offset..state_offset + HIDDEN],
                            &mut y[y_offset..y_offset + HIDDEN],
                        );
                    }
                }
            }
        }
        &scratch.y[..y_len]
    }
}

#[allow(clippy::too_many_arguments)]
fn recurrent_rows_into(
    h: &[f32],
    rows: usize,
    output_width: usize,
    dir_offset: usize,
    rt: &[f32],
    rt_packed: &[f32],
    h_in: &mut Vec<f32>,
    hr: &mut Vec<f32>,
    transpose: &mut Vec<f32>,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            let rows_pad = (rows + 3) & !3;
            hr.resize(rows_pad * N_HIDDEN, 0.0);
            let row_tile = if rows >= 128 { 72 } else { rows_pad };
            for start in (0..rows).step_by(row_tile) {
                let tile_rows = (rows - start).min(row_tile);
                let tile_pad = (tile_rows + 3) & !3;
                transpose.resize(HIDDEN * tile_pad, 0.0);
                // SAFETY: `transpose` holds `HIDDEN * tile_pad` elements and
                // the source tile lies within `h`.
                unsafe {
                    transpose_rows_4x4(
                        h.as_ptr().add(start * output_width + dir_offset),
                        output_width,
                        transpose.as_mut_ptr(),
                        tile_pad,
                        tile_rows,
                        HIDDEN,
                    );
                }
                for unit in 0..HIDDEN {
                    transpose[unit * tile_pad + tile_rows..(unit + 1) * tile_pad].fill(0.0);
                }
                let destination = start * N_HIDDEN;
                matmul_nt_packed_padded_into_seq(
                    transpose,
                    tile_pad,
                    HIDDEN,
                    rt_packed,
                    N_HIDDEN,
                    &mut hr[destination..destination + tile_pad * N_HIDDEN],
                );
            }
            return;
        }
    }
    let _ = rt_packed;
    h_in.resize(rows * HIDDEN, 0.0);
    for row in 0..rows {
        let state = row * output_width + dir_offset;
        h_in[row * HIDDEN..(row + 1) * HIDDEN].copy_from_slice(&h[state..state + HIDDEN]);
    }
    hr.resize(rows * N_HIDDEN, 0.0);
    matmul_nt_into_seq_scratch(h_in, rows, HIDDEN, rt, N_HIDDEN, hr, transpose);
}

fn lstm_update_row(
    xw: &[f32],
    hr: &[f32],
    bias: &[f32],
    h: &mut [f32],
    c: &mut [f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            // SAFETY: the slices are the exact gate/state widths and NEON is
            // available on this host.
            unsafe { lstm_update_row_neon(xw, hr, bias, h, c, out) };
            return;
        }
    }
    for u in 0..HIDDEN {
        let i = sigmoid(xw[u] + hr[u] + bias[u]);
        let o = sigmoid(xw[HIDDEN + u] + hr[HIDDEN + u] + bias[HIDDEN + u]);
        let f = sigmoid(xw[2 * HIDDEN + u] + hr[2 * HIDDEN + u] + bias[2 * HIDDEN + u]);
        let g = (xw[3 * HIDDEN + u] + hr[3 * HIDDEN + u] + bias[3 * HIDDEN + u]).tanh();
        let cu = f * c[u] + i * g;
        c[u] = cu;
        let hu = o * cu.tanh();
        h[u] = hu;
        out[u] = hu;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn lstm_update_row_neon(
    xw: &[f32],
    hr: &[f32],
    bias: &[f32],
    h: &mut [f32],
    c: &mut [f32],
    out: &mut [f32],
) {
    use super::signal::{sigmoid_neon_clamped, tanh_approx_neon_clamped};
    use std::arch::aarch64::*;

    let mut u = 0usize;
    while u + 4 <= HIDDEN {
        let load_gate = |offset: usize| {
            vaddq_f32(
                vaddq_f32(
                    vld1q_f32(xw.as_ptr().add(offset + u)),
                    vld1q_f32(hr.as_ptr().add(offset + u)),
                ),
                vld1q_f32(bias.as_ptr().add(offset + u)),
            )
        };
        let i_gate = load_gate(0);
        let o_gate = load_gate(HIDDEN);
        let f_gate = load_gate(2 * HIDDEN);
        let g_gate = load_gate(3 * HIDDEN);
        let i = sigmoid_neon_clamped(i_gate);
        let o = sigmoid_neon_clamped(o_gate);
        let f = sigmoid_neon_clamped(f_gate);
        let g = tanh_approx_neon_clamped(g_gate);
        let previous_c = vld1q_f32(c.as_ptr().add(u));
        let current_c = vfmaq_f32(vmulq_f32(f, previous_c), i, g);
        vst1q_f32(c.as_mut_ptr().add(u), current_c);
        let current_h = vmulq_f32(o, tanh_approx_neon_clamped(current_c));
        vst1q_f32(h.as_mut_ptr().add(u), current_h);
        vst1q_f32(out.as_mut_ptr().add(u), current_h);
        u += 4;
    }
    while u < HIDDEN {
        let i = sigmoid(xw[u] + hr[u] + bias[u]);
        let o = sigmoid(xw[HIDDEN + u] + hr[HIDDEN + u] + bias[HIDDEN + u]);
        let f = sigmoid(xw[2 * HIDDEN + u] + hr[2 * HIDDEN + u] + bias[2 * HIDDEN + u]);
        let g = (xw[3 * HIDDEN + u] + hr[3 * HIDDEN + u] + bias[3 * HIDDEN + u]).tanh();
        let cu = f * c[u] + i * g;
        c[u] = cu;
        let hu = o * cu.tanh();
        h[u] = hu;
        out[u] = hu;
        u += 1;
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
    pub(super) wt: Vec<f32>,
    pub(super) b: Vec<f32>,
    pub(super) dilation: usize,
    pub(super) pad: usize,
}

impl Conv1d {
    pub(super) fn new(
        w: Vec<f32>,
        b: Vec<f32>,
        dilation: usize,
        pad: usize,
        out: usize,
        kernel: usize,
    ) -> Self {
        let wt = if kernel == 1 {
            let input = w.len() / out;
            transpose2d(&w, out, input)
        } else {
            Vec::new()
        };
        Self {
            w,
            wt,
            b,
            dilation,
            pad,
        }
    }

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
        if kernel == 1 && groups == 1 && self.dilation == 1 && self.pad == 0 && !self.wt.is_empty()
        {
            let mut time_major = vec![0.0; time * input];
            for t in 0..time {
                for c in 0..input {
                    time_major[t * input + c] = x[c * time + t];
                }
            }
            let mut projected = vec![0.0; time * out];
            super::signal::matmul_nt_into(&time_major, time, input, &self.wt, out, &mut projected);
            let mut y = vec![0.0; out * time];
            for t in 0..time {
                for o in 0..out {
                    y[o * time + t] = projected[t * out + o] + self.b[o];
                }
            }
            return y;
        }
        let per_group_in = input / groups;
        let per_group_out = out / groups;
        let mut y = vec![0.0; out * time];
        y.par_chunks_mut(time).enumerate().for_each(|(o, out_row)| {
            let group = o / per_group_out;
            out_row.fill(self.b[o]);
            let base = group * per_group_in;
            for k in 0..kernel {
                let shift = (k * self.dilation) as isize - self.pad as isize;
                let start = if shift < 0 { (-shift) as usize } else { 0 };
                let end = if shift > 0 {
                    time.saturating_sub(shift as usize)
                } else {
                    time
                };
                if start >= end {
                    continue;
                }
                let source_start = (start as isize + shift) as usize;
                let source_end = source_start + (end - start);
                let row =
                    &self.w[(o * kernel + k) * per_group_in..(o * kernel + k + 1) * per_group_in];
                for c in 0..per_group_in {
                    let weight = row[c];
                    let source =
                        &x[(base + c) * time + source_start..(base + c) * time + source_end];
                    for (destination, &value) in out_row[start..end].iter_mut().zip(source) {
                        *destination += weight * value;
                    }
                }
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
    /// One entry per equal-width band group:
    /// `(gamma, beta, weight, transposed_weight, bias, channels)`.
    pub(super) in_norm: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize)>,
    pub(super) blocks: Vec<Block>,
    pub(super) mk_norm: (Vec<f32>, Vec<f32>),
    pub(super) mk_1: Linear,
    pub(super) mk_3: Linear,
    /// One entry per equal-width band group, width `(count * 4 * bw, 512)`.
    pub(super) mk_5: Vec<Linear>,
    pub(super) spk_conv: Conv1d,
    pub(super) spk_layer1_bn: [Vec<f32>; 4],
    pub(super) spk_layers: Vec<SpkLayer>,
    /// `(32, 512, 128)` transposed to `(32, 512, 128)` per band for the CPU
    /// GEMM; each band is `(input=512, output=128)`.
    pub(super) lw_t: Vec<f32>,
    /// `(32, 128)` matching ONNX `lb`.
    pub(super) lb: Vec<f32>,
    /// `(128, 256)` in `(input=128, output=256)` layout for the CPU GEMM.
    pub(super) wkv_t: Vec<f32>,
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
                let per_band = 3 * bw;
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
                let mut wt = Vec::with_capacity(w.len());
                for band in 0..count {
                    let start = band * FEATURE_DIM * per_band;
                    wt.extend(transpose2d(
                        &w[start..start + FEATURE_DIM * per_band],
                        FEATURE_DIM,
                        per_band,
                    ));
                }
                Ok((g, b, w, wt, c, channels))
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
                Ok(Linear::batched(w, Some(b), count, 512, 4 * bw))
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
                band_proj: Linear::single(
                    st(
                        &format!("{root}.band_rnn.proj.weight"),
                        &[FEATURE_DIM, HIDDEN],
                    )?,
                    Some(st(&format!("{root}.band_rnn.proj.bias"), &[FEATURE_DIM])?),
                    HIDDEN,
                    FEATURE_DIM,
                ),
                band_comm_norm: (
                    st(&format!("{root}.band_comm.norm.weight"), &[FEATURE_DIM])?,
                    st(&format!("{root}.band_comm.norm.bias"), &[FEATURE_DIM])?,
                ),
                band_comm_lstm: Lstm::from_torch_bidirectional_packed(
                    &comm_fwd,
                    &comm_rev,
                    FEATURE_DIM,
                ),
                band_comm_proj: Linear::single(
                    st(
                        &format!("{root}.band_comm.proj.weight"),
                        &[FEATURE_DIM, 2 * HIDDEN],
                    )?,
                    Some(st(&format!("{root}.band_comm.proj.bias"), &[FEATURE_DIM])?),
                    2 * HIDDEN,
                    FEATURE_DIM,
                ),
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
        let lw_t: Vec<f32> = (0..NBAND)
            .flat_map(|band| {
                let start = band * d * 512;
                transpose2d(&lw[start..start + d * 512], d, 512)
            })
            .collect();
        let spk_conv = Conv1d::new(
            transpose3d(
                &st(&format!("{p}.layer1.conv.weight"), &[512, 80, 5])?,
                512,
                5,
            ),
            st(&format!("{p}.layer1.conv.bias"), &[512])?,
            1,
            2,
            512,
            5,
        );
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
                convs.push(Conv1d::new(
                    transpose3d(
                        &st(&format!("{root}.1.convs.{j}.weight"), &[64, 64, 3])?,
                        64,
                        3,
                    ),
                    st(&format!("{root}.1.convs.{j}.bias"), &[64])?,
                    dilation,
                    dilation,
                    64,
                    3,
                ));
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
                conv0: Conv1d::new(
                    st(&format!("{root}.0.conv.weight"), &[512, 512, 1])?,
                    st(&format!("{root}.0.conv.bias"), &[512])?,
                    1,
                    0,
                    512,
                    1,
                ),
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
                conv2: Conv1d::new(
                    st(&format!("{root}.2.conv.weight"), &[512, 512, 1])?,
                    st(&format!("{root}.2.conv.bias"), &[512])?,
                    1,
                    0,
                    512,
                    1,
                ),
                bn2: [
                    bn2[0..512].to_vec(),
                    bn2[512..1024].to_vec(),
                    bn2[1024..1536].to_vec(),
                    bn2[1536..2048].to_vec(),
                ],
            });
        }
        Ok(Self {
            wq: Linear::single(wq_w, Some(wq_b), d, d),
            wo: Linear::single(wo_w, Some(wo_b), d, d),
            in_norm,
            blocks,
            mk_norm,
            mk_1: Linear::batched(mk_w1, Some(mk_c1), NBAND, FEATURE_DIM, 512),
            mk_3: Linear::batched(mk_w3, Some(mk_c3), NBAND, 512, 512),
            mk_5,
            spk_conv,
            spk_layer1_bn,
            spk_layers,
            lw_t,
            lb,
            wkv_t: transpose2d(&in_proj_w[d * d..], 2 * d, d),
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
                let proj = linear_rows_t_seq(
                    e,
                    fc,
                    512,
                    d,
                    &self.lw_t[band * 512 * d..(band + 1) * 512 * d],
                    Some(&self.lb[band * d..(band + 1) * d]),
                );
                let kv = linear_rows_t_seq(&proj, fc, d, 2 * d, &self.wkv_t, Some(&self.bkv));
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
        let (g, b, _w, wt, c, _) = &self.in_norm[group];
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
                let c_off = band * FEATURE_DIM;
                let y = linear_frames_t(
                    &x_time_major,
                    channels,
                    FEATURE_DIM,
                    frames,
                    &wt[band * channels * FEATURE_DIM..(band + 1) * channels * FEATURE_DIM],
                    Some(&c[c_off..c_off + FEATURE_DIM]),
                );
                feat_band.copy_from_slice(&y);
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
            .for_each_init(Vec::new, |projected, (b, feat_b)| {
                let att_b = &att[b * frames * FEATURE_DIM..(b + 1) * frames * FEATURE_DIM];
                projected.resize(frames * FEATURE_DIM, 0.0);
                matmul_nt_packed_rows_seq(
                    att_b,
                    frames,
                    FEATURE_DIM,
                    &self.wo.wt,
                    &self.wo.wt_packed,
                    FEATURE_DIM,
                    projected,
                );
                for row in projected.chunks_exact_mut(FEATURE_DIM) {
                    for (value, &bias) in row.iter_mut().zip(wo_b) {
                        *value += bias;
                    }
                }
                for o in 0..FEATURE_DIM {
                    for t in 0..frames {
                        feat_b[o * frames + t] *= projected[t * FEATURE_DIM + o];
                    }
                }
            });
    }

    pub(super) fn separator(
        &self,
        feat: &mut [f32],
        state: &mut super::LstmState,
        frames: usize,
        gpu: Option<&std::sync::Mutex<super::GpuRuntime>>,
    ) -> Result<Option<Vec<f32>>, String> {
        if let Some(runtime) = gpu {
            let runtime = runtime
                .lock()
                .map_err(|_| "VoxLock GPU runtime lock poisoned".to_string())?;
            return runtime.separator(feat, state, frames).map(Some);
        }
        let mut x = feat.to_vec();
        let band_width = FEATURE_DIM * frames;
        let total = NBAND * band_width;
        let mut normed = vec![0.0; total];
        let mut band_x = vec![0.0; total];
        let mut band = vec![0.0; total];
        let mut comm_x = vec![0.0; total];
        let mut comm_h = vec![0.0; frames * 2 * HIDDEN];
        let mut comm_c = vec![0.0; frames * 2 * HIDDEN];
        let mut lstm_scratch = LstmScratch::default();
        for (layer, block) in self.blocks.iter().enumerate() {
            let layer_base = layer * NBAND * HIDDEN;
            let h_layer = &mut state.h[layer_base..layer_base + NBAND * HIDDEN];
            let c_layer = &mut state.c[layer_base..layer_base + NBAND * HIDDEN];
            normed
                .par_chunks_mut(band_width)
                .zip(x.par_chunks(band_width))
                .for_each(|(dst, src)| {
                    dst.copy_from_slice(src);
                    channel_layer_norm(
                        dst,
                        FEATURE_DIM,
                        frames,
                        &block.band_norm.0,
                        &block.band_norm.1,
                        1e-5,
                    );
                });
            band_x
                .par_chunks_mut(frames * FEATURE_DIM)
                .zip(normed.par_chunks(band_width))
                .for_each(|(dst, src)| {
                    for t in 0..frames {
                        for c in 0..FEATURE_DIM {
                            dst[t * FEATURE_DIM + c] = src[c * frames + t];
                        }
                    }
                });
            let band_out = block.band_lstm.run_batched_into(
                &band_x,
                h_layer,
                c_layer,
                NBAND,
                frames,
                FEATURE_DIM,
                &mut lstm_scratch,
            );
            super::signal::batched_linear_frames_t_packed_add(
                band_out,
                NBAND,
                HIDDEN,
                FEATURE_DIM,
                frames,
                &block.band_proj.wt,
                &block.band_proj.wt_packed,
                block.band_proj.b.as_deref(),
                false,
                &x,
                &mut band,
            );

            let comm_stride = NBAND * FEATURE_DIM;
            const COMM_TILE: usize = 16;
            comm_x
                .par_chunks_mut(COMM_TILE * comm_stride)
                .enumerate()
                .for_each(|(tile, dst_tile)| {
                    let t0 = tile * COMM_TILE;
                    let len = dst_tile.len() / comm_stride;
                    let mut sums = [0.0f32; COMM_TILE];
                    for b in 0..NBAND {
                        for c in 0..FEATURE_DIM {
                            let start = (b * FEATURE_DIM + c) * frames + t0;
                            let row = &band[start..start + len];
                            for i in 0..len {
                                let value = row[i];
                                dst_tile[i * comm_stride + b * FEATURE_DIM + c] = value;
                                sums[i] += value;
                            }
                        }
                    }
                    for (frame, frame_row) in dst_tile.chunks_exact_mut(comm_stride).enumerate() {
                        let mean = sums[frame] / comm_stride as f32;
                        let mut variance = 0.0f32;
                        for value in frame_row.iter() {
                            let difference = *value - mean;
                            variance += difference * difference;
                        }
                        let inverse = (variance / comm_stride as f32 + 1e-5).sqrt().recip();
                        for b in 0..NBAND {
                            for c in 0..FEATURE_DIM {
                                let index = b * FEATURE_DIM + c;
                                frame_row[index] =
                                    (frame_row[index] - mean) * inverse * block.band_comm_norm.0[c]
                                        + block.band_comm_norm.1[c];
                            }
                        }
                    }
                });
            comm_h.fill(0.0);
            comm_c.fill(0.0);
            let comm_out = block.band_comm_lstm.run_batched_into(
                &comm_x,
                &mut comm_h,
                &mut comm_c,
                frames,
                NBAND,
                FEATURE_DIM,
                &mut lstm_scratch,
            );
            super::signal::batched_linear_frames_t_packed_add(
                comm_out,
                NBAND,
                2 * HIDDEN,
                FEATURE_DIM,
                frames,
                &block.band_comm_proj.wt,
                &block.band_comm_proj.wt_packed,
                block.band_comm_proj.b.as_deref(),
                true,
                &band,
                &mut x,
            );
        }
        feat.copy_from_slice(&x);
        Ok(None)
    }

    pub(super) fn band_masker(
        &self,
        feat: &[f32],
        re: &[f32],
        im: &[f32],
        frames: usize,
        gpu_masks: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if let Some(masks) = gpu_masks {
            return Ok(apply_band_masks(masks, re, im, frames));
        }
        let groups = super::signal::band_groups();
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
        let y1 = super::signal::batched_linear_frames_t_packed(
            &y,
            NBAND,
            FEATURE_DIM,
            512,
            frames,
            &self.mk_1.wt,
            &self.mk_1.wt_packed,
            self.mk_1.b.as_deref(),
            true,
        );
        let y3 = super::signal::batched_linear_frames_t_packed(
            &y1,
            NBAND,
            512,
            512,
            frames,
            &self.mk_3.wt,
            &self.mk_3.wt_packed,
            self.mk_3.b.as_deref(),
            true,
        );
        let mut er = vec![0.0; super::N_FREQ * frames];
        let mut ei = vec![0.0; super::N_FREQ * frames];
        for (group, &(first, count, bw, bin_offset)) in groups.iter().enumerate() {
            let input = &y3[first * 512 * frames..(first + count) * 512 * frames];
            let o = super::signal::batched_linear_frames_t_packed(
                input,
                count,
                512,
                4 * bw,
                frames,
                &self.mk_5[group].wt,
                &self.mk_5[group].wt_packed,
                self.mk_5[group].b.as_deref(),
                false,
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
        Ok((er, ei))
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
    fn conv1d_fast_path_matches_reference() {
        let input = 13;
        let output = 17;
        let time = 5;
        let weight: Vec<f32> = (0..output * input)
            .map(|index| ((index * 7 % 19) as f32 - 9.0) * 0.01)
            .collect();
        let bias: Vec<f32> = (0..output)
            .map(|index| ((index * 3 % 11) as f32 - 5.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..input * time)
            .map(|index| ((index * 11 % 23) as f32 - 11.0) * 0.03)
            .collect();
        let conv = Conv1d::new(weight.clone(), bias.clone(), 1, 0, output, 1);
        let actual = conv.apply(&x, time, output, input, 1, 1);
        let mut expected = vec![0.0; output * time];
        for o in 0..output {
            for t in 0..time {
                let mut value = bias[o];
                for c in 0..input {
                    value += weight[o * input + c] * x[c * time + t];
                }
                expected[o * time + t] = value;
            }
        }
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }

    fn separator_reference(
        weights: &Weights,
        feat: &[f32],
        state: &mut super::super::LstmState,
        frames: usize,
    ) -> Vec<f32> {
        let mut x = feat.to_vec();
        for (layer, block) in weights.blocks.iter().enumerate() {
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
                        for channel in 0..FEATURE_DIM {
                            transposed[t * FEATURE_DIM + channel] = normed[channel * frames + t];
                        }
                    }
                    let output = block.band_lstm.run(&transposed, h, c, FEATURE_DIM, frames);
                    let projected = super::super::signal::linear_frames(
                        &output,
                        HIDDEN,
                        FEATURE_DIM,
                        frames,
                        &block.band_proj.w,
                        block.band_proj.b.as_deref(),
                    );
                    for t in 0..frames {
                        for channel in 0..FEATURE_DIM {
                            band_band[channel * frames + t] =
                                original[channel * frames + t] + projected[channel * frames + t];
                        }
                    }
                });
            for t in 0..frames {
                let mut comm_in = vec![0.0; NBAND * FEATURE_DIM];
                for b in 0..NBAND {
                    for channel in 0..FEATURE_DIM {
                        comm_in[b * FEATURE_DIM + channel] =
                            band[(b * FEATURE_DIM + channel) * frames + t];
                    }
                }
                let mean = comm_in.iter().sum::<f32>() / comm_in.len() as f32;
                let var = comm_in.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
                    / comm_in.len() as f32;
                let inv = (var + 1e-5).sqrt().recip();
                for b in 0..NBAND {
                    for channel in 0..FEATURE_DIM {
                        let idx = b * FEATURE_DIM + channel;
                        comm_in[idx] =
                            (comm_in[idx] - mean) * inv * block.band_comm_norm.0[channel]
                                + block.band_comm_norm.1[channel];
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
                let projected = linear_rows(
                    &comm_out,
                    NBAND,
                    2 * HIDDEN,
                    FEATURE_DIM,
                    &block.band_comm_proj.w,
                    block.band_comm_proj.b.as_deref(),
                );
                for b in 0..NBAND {
                    for channel in 0..FEATURE_DIM {
                        let idx = (b * FEATURE_DIM + channel) * frames + t;
                        x[idx] = band[idx] + projected[b * FEATURE_DIM + channel];
                    }
                }
            }
        }
        x
    }

    fn masker_reference(
        weights: &Weights,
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
                    &weights.mk_norm.0[norm_off..norm_off + FEATURE_DIM],
                    &weights.mk_norm.1[norm_off..norm_off + FEATURE_DIM],
                    1e-5,
                );
            });
        let mut y1 = super::super::signal::batched_linear_frames(
            &y,
            NBAND,
            FEATURE_DIM,
            512,
            frames,
            &weights.mk_1.w,
            weights.mk_1.b.as_deref(),
        );
        for value in &mut y1 {
            *value = value.tanh();
        }
        let mut y3 = super::super::signal::batched_linear_frames(
            &y1,
            NBAND,
            512,
            512,
            frames,
            &weights.mk_3.w,
            weights.mk_3.b.as_deref(),
        );
        for value in &mut y3 {
            *value = value.tanh();
        }
        let mut er = vec![0.0; super::super::N_FREQ * frames];
        let mut ei = vec![0.0; super::super::N_FREQ * frames];
        for (group, &(first, count, bw, bin_offset)) in
            super::super::signal::band_groups().iter().enumerate()
        {
            let output = super::super::signal::batched_linear_frames(
                &y3[first * 512 * frames..(first + count) * 512 * frames],
                count,
                512,
                4 * bw,
                frames,
                &weights.mk_5[group].w,
                weights.mk_5[group].b.as_deref(),
            );
            for g in 0..count {
                let offset = bin_offset + g * bw;
                for t in 0..frames {
                    for i in 0..bw {
                        let base = g * 4 * bw;
                        let mr = output[(base + i) * frames + t]
                            * sigmoid(output[(base + 2 * bw + i) * frames + t]);
                        let mi = output[(base + bw + i) * frames + t]
                            * sigmoid(output[(base + 3 * bw + i) * frames + t]);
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

    fn cross_fuse_attention_reference(
        feat: &[f32],
        wq: &[f32],
        bq: &[f32],
        k: &[f32],
        v: &[f32],
        frames: usize,
    ) -> Vec<f32> {
        let d = HEADS * HEAD_DIM;
        let fe = super::super::CONTEXT_FRAMES;
        let mut out = vec![0.0; NBAND * frames * d];
        out.par_chunks_mut(frames * d)
            .enumerate()
            .for_each(|(b, band_out)| {
                let feat_b = &feat[b * d * frames..(b + 1) * d * frames];
                let mut q = vec![0.0; d];
                let mut scores = vec![0.0; fe];
                for t in 0..frames {
                    for o in 0..d {
                        let row = &wq[o * d..(o + 1) * d];
                        let mut sum = bq[o];
                        for c in 0..d {
                            sum += row[c] * feat_b[c * frames + t];
                        }
                        q[o] = sum;
                    }
                    for h in 0..HEADS {
                        for e in 0..fe {
                            let koff = ((b * HEADS + h) * HEAD_DIM) * fe + e;
                            let mut score = 0.0;
                            for c in 0..HEAD_DIM {
                                score += q[h * HEAD_DIM + c] * k[koff + c * fe];
                            }
                            scores[e] = score;
                        }
                        super::super::signal::softmax(&mut scores);
                        for c in 0..HEAD_DIM {
                            let base = ((b * HEADS + h) * fe) * HEAD_DIM + c;
                            let mut value = 0.0;
                            for e in 0..fe {
                                value += scores[e] * v[base + e * HEAD_DIM];
                            }
                            band_out[t * d + h * HEAD_DIM + c] = value;
                        }
                    }
                }
            });
        out
    }

    fn enroll_kv_reference(weights: &Weights, e: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let fc = super::super::CONTEXT_FRAMES;
        let d = HEADS * HEAD_DIM;
        let mut k = vec![0.0; NBAND * d * fc];
        let mut v = vec![0.0; NBAND * d * fc];
        let wkv = transpose2d(&weights.wkv_t, d, 2 * d);
        for band in 0..NBAND {
            let lw = transpose2d(&weights.lw_t[band * 512 * d..(band + 1) * 512 * d], 512, d);
            let projected = linear_rows(
                e,
                fc,
                512,
                d,
                &lw,
                Some(&weights.lb[band * d..(band + 1) * d]),
            );
            let kv = linear_rows(&projected, fc, d, 2 * d, &wkv, Some(&weights.bkv));
            for h in 0..HEADS {
                for c in 0..HEAD_DIM {
                    for frame in 0..fc {
                        k[((band * HEADS + h) * HEAD_DIM + c) * fc + frame] =
                            kv[frame * 2 * d + h * HEAD_DIM + c];
                        v[((band * HEADS + h) * fc + frame) * HEAD_DIM + c] =
                            kv[frame * 2 * d + d + h * HEAD_DIM + c];
                    }
                }
            }
        }
        (k, v)
    }

    #[test]
    #[ignore]
    fn optimized_band_input_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        let frames = 5;
        for (group, &(first, count, bw, _)) in
            super::super::signal::band_groups().iter().enumerate()
        {
            let channels = 3 * bw;
            let sub: Vec<f32> = (0..count * channels * frames)
                .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.01)
                .collect();
            let mut actual = vec![0.0; NBAND * FEATURE_DIM * frames];
            model
                .weights
                .band_input(group, &sub, &mut actual, first * FEATURE_DIM, frames);

            let (gamma, beta, weight, _, bias, _) = &model.weights.in_norm[group];
            let mut expected = vec![0.0; NBAND * FEATURE_DIM * frames];
            for band in 0..count {
                let mut normalized =
                    sub[band * channels * frames..(band + 1) * channels * frames].to_vec();
                let gamma_offset = band * channels;
                channel_layer_norm(
                    &mut normalized,
                    channels,
                    frames,
                    &gamma[gamma_offset..gamma_offset + channels],
                    &beta[gamma_offset..gamma_offset + channels],
                    1e-5,
                );
                let mut time_major = vec![0.0; frames * channels];
                for t in 0..frames {
                    for channel in 0..channels {
                        time_major[t * channels + channel] = normalized[channel * frames + t];
                    }
                }
                let weight_offset = band * FEATURE_DIM * channels;
                let bias_offset = band * FEATURE_DIM;
                let projected = super::super::signal::linear_frames(
                    &time_major,
                    channels,
                    FEATURE_DIM,
                    frames,
                    &weight[weight_offset..weight_offset + FEATURE_DIM * channels],
                    Some(&bias[bias_offset..bias_offset + FEATURE_DIM]),
                );
                let output_offset = (first + band) * FEATURE_DIM * frames;
                expected[output_offset..output_offset + FEATURE_DIM * frames]
                    .copy_from_slice(&projected);
            }
            let max_abs = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-4, "group={group} band input max_abs={max_abs}");
        }
    }

    #[test]
    #[ignore]
    fn optimized_enroll_kv_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        let fc = super::super::CONTEXT_FRAMES;
        let e: Vec<f32> = (0..fc * 512)
            .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let expected = enroll_kv_reference(&model.weights, &e);
        let actual = model.weights.enroll_kv(&e);
        for (name, actual, expected) in [
            ("key", &actual.0, &expected.0),
            ("value", &actual.1, &expected.1),
        ] {
            let max_abs = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-4, "{name} enrollment max_abs={max_abs}");
        }
    }

    #[test]
    #[ignore]
    fn optimized_cross_fuse_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        let frames = 5;
        let d = HEADS * HEAD_DIM;
        let fe = super::super::CONTEXT_FRAMES;
        let mut feat: Vec<f32> = (0..NBAND * d * frames)
            .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let k: Vec<f32> = (0..NBAND * d * fe)
            .map(|index| ((index * 17 % 61) as f32 - 30.0) * 0.01)
            .collect();
        let v: Vec<f32> = (0..NBAND * d * fe)
            .map(|index| ((index * 13 % 59) as f32 - 29.0) * 0.01)
            .collect();
        let att = cross_fuse_attention_reference(
            &feat,
            &model.weights.wq.w,
            model.weights.wq.b.as_deref().unwrap(),
            &k,
            &v,
            frames,
        );
        let wo_b = model.weights.wo.b.as_deref().unwrap();
        let mut expected = feat.clone();
        expected
            .par_chunks_mut(d * frames)
            .enumerate()
            .for_each(|(b, feat_b)| {
                let att_b = &att[b * frames * d..(b + 1) * frames * d];
                let projected = linear_rows(att_b, frames, d, d, &model.weights.wo.w, Some(wo_b));
                for o in 0..d {
                    for t in 0..frames {
                        feat_b[o * frames + t] *= projected[t * d + o];
                    }
                }
            });
        model.weights.cross_fuse(&mut feat, &k, &v, frames);
        let max_abs = feat
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 1e-4, "cross fuse max_abs={max_abs}");
    }

    #[test]
    #[ignore]
    fn optimized_masker_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        let frames = 5;
        let feat: Vec<f32> = (0..NBAND * FEATURE_DIM * frames)
            .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let re: Vec<f32> = (0..super::super::N_FREQ * frames)
            .map(|index| ((index * 17 % 61) as f32 - 30.0) * 0.01)
            .collect();
        let im: Vec<f32> = (0..super::super::N_FREQ * frames)
            .map(|index| ((index * 13 % 59) as f32 - 29.0) * 0.01)
            .collect();
        let expected = masker_reference(&model.weights, &feat, &re, &im, frames);
        let actual = model
            .weights
            .band_masker(&feat, &re, &im, frames, None)
            .unwrap();
        for (name, actual, expected) in [
            ("real", &actual.0, &expected.0),
            ("imag", &actual.1, &expected.1),
        ] {
            let max_abs = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-4, "{name} masker max_abs={max_abs}");
        }
    }

    #[test]
    #[ignore]
    fn optimized_separator_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        let frames = 113;
        let mut feat: Vec<f32> = (0..NBAND * FEATURE_DIM * frames)
            .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.001)
            .collect();
        let mut state = super::super::LstmState {
            h: vec![0.0; LAYERS * NBAND * HIDDEN],
            c: vec![0.0; LAYERS * NBAND * HIDDEN],
        };
        let mut reference_state = super::super::LstmState {
            h: vec![0.0; LAYERS * NBAND * HIDDEN],
            c: vec![0.0; LAYERS * NBAND * HIDDEN],
        };
        let expected = separator_reference(&model.weights, &feat, &mut reference_state, frames);
        model
            .weights
            .separator(&mut feat, &mut state, frames, None)
            .unwrap();
        let max_abs = feat
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 2e-4, "separator max_abs={max_abs}");
    }

    #[test]
    #[ignore]
    fn real_weight_batched_lstm_matches_reference() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = super::super::load(&path, crate::compute::ComputePolicy::Cpu).unwrap();
        for (name, lstm, batch) in [
            ("band", &model.weights.blocks[0].band_lstm, 32),
            ("comm", &model.weights.blocks[0].band_comm_lstm, 32),
        ] {
            let steps = 3;
            let input = FEATURE_DIM;
            let width = lstm.directions * HIDDEN;
            let x: Vec<f32> = (0..batch * steps * input)
                .map(|index| ((index * 13 % 29) as f32 - 14.0) * 0.01)
                .collect();
            let mut expected = vec![0.0; batch * steps * width];
            for b in 0..batch {
                let mut h = vec![0.0; width];
                let mut c = vec![0.0; width];
                let y = lstm.run(
                    &x[b * steps * input..(b + 1) * steps * input],
                    &mut h,
                    &mut c,
                    input,
                    steps,
                );
                expected[b * steps * width..(b + 1) * steps * width].copy_from_slice(&y);
            }
            let mut h = vec![0.0; batch * width];
            let mut c = vec![0.0; batch * width];
            let actual = lstm.run_batched(&x, &mut h, &mut c, batch, steps, input);
            let max_abs = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-4, "{name} LSTM max_abs={max_abs}");
        }
    }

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

    #[test]
    fn batched_lstm_matches_sequential_run() {
        let directions = 2;
        let input = FEATURE_DIM;
        let batch = 3;
        let steps = 2;
        let w: Vec<f32> = (0..directions * N_HIDDEN * input)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.002)
            .collect();
        let r: Vec<f32> = (0..directions * N_HIDDEN * HIDDEN)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.001)
            .collect();
        let b: Vec<f32> = (0..directions * 2 * N_HIDDEN)
            .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.01)
            .collect();
        let lstm = Lstm::from_onnx(w, r, b, directions);
        let x: Vec<f32> = (0..batch * steps * input)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
            .collect();

        let mut expected = vec![0.0; batch * steps * directions * HIDDEN];
        for batch_index in 0..batch {
            let mut h = vec![0.0; directions * HIDDEN];
            let mut c = vec![0.0; directions * HIDDEN];
            let y = lstm.run(
                &x[batch_index * steps * input..(batch_index + 1) * steps * input],
                &mut h,
                &mut c,
                input,
                steps,
            );
            expected[batch_index * steps * directions * HIDDEN
                ..(batch_index + 1) * steps * directions * HIDDEN]
                .copy_from_slice(&y);
        }

        let mut h = vec![0.0; batch * directions * HIDDEN];
        let mut c = vec![0.0; batch * directions * HIDDEN];
        let actual = lstm.run_batched(&x, &mut h, &mut c, batch, steps, input);
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn batched_lstm_matches_sequential_run_at_column_major_batch() {
        let directions = 2;
        let input = 7;
        let batch = 8;
        let steps = 5;
        let w: Vec<f32> = (0..directions * N_HIDDEN * input)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.002)
            .collect();
        let r: Vec<f32> = (0..directions * N_HIDDEN * HIDDEN)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.001)
            .collect();
        let b: Vec<f32> = (0..directions * 2 * N_HIDDEN)
            .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.01)
            .collect();
        let lstm = Lstm::from_onnx(w, r, b, directions);
        let x: Vec<f32> = (0..batch * steps * input)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
            .collect();
        let mut expected = vec![0.0; batch * steps * directions * HIDDEN];
        for batch_index in 0..batch {
            let mut h = vec![0.0; directions * HIDDEN];
            let mut c = vec![0.0; directions * HIDDEN];
            let y = lstm.run(
                &x[batch_index * steps * input..(batch_index + 1) * steps * input],
                &mut h,
                &mut c,
                input,
                steps,
            );
            expected[batch_index * steps * directions * HIDDEN
                ..(batch_index + 1) * steps * directions * HIDDEN]
                .copy_from_slice(&y);
        }
        let mut h = vec![0.0; batch * directions * HIDDEN];
        let mut c = vec![0.0; batch * directions * HIDDEN];
        let actual = lstm.run_batched(&x, &mut h, &mut c, batch, steps, input);
        for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() < 1e-5, "index {index}: {a} != {b}");
        }
    }

    #[test]
    fn band_parallel_lstm_matches_sequential_run() {
        let input = FEATURE_DIM;
        let batch = NBAND;
        let steps = 32;
        let w: Vec<f32> = (0..N_HIDDEN * input)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.002)
            .collect();
        let r: Vec<f32> = (0..N_HIDDEN * HIDDEN)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.001)
            .collect();
        let b: Vec<f32> = (0..2 * N_HIDDEN)
            .map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.01)
            .collect();
        let lstm = Lstm::from_onnx(w, r, b, 1);
        let x: Vec<f32> = (0..batch * steps * input)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.01)
            .collect();

        let mut expected = vec![0.0; batch * steps * HIDDEN];
        for batch_index in 0..batch {
            let mut h = vec![0.0; HIDDEN];
            let mut c = vec![0.0; HIDDEN];
            let y = lstm.run(
                &x[batch_index * steps * input..(batch_index + 1) * steps * input],
                &mut h,
                &mut c,
                input,
                steps,
            );
            expected[batch_index * steps * HIDDEN..(batch_index + 1) * steps * HIDDEN]
                .copy_from_slice(&y);
        }

        let mut h = vec![0.0; batch * HIDDEN];
        let mut c = vec![0.0; batch * HIDDEN];
        let actual = lstm.run_batched(&x, &mut h, &mut c, batch, steps, input);
        for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() < 1e-5, "index {index}: {a} != {b}");
        }
    }
}
