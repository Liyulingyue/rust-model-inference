//! Signal front-end and shared math for VoxLock, matching `export_onnx.py`.
//!
//! Layout convention throughout: `(..., channel, frame)` with the frame axis
//! last, matching ONNX `(B, C, K)` tensors. Every matrix product uses
//! `crate::ops::dot_f32`.

use super::{CONTEXT_FRAMES, HEADS, HEAD_DIM, NBAND, N_FFT, N_FREQ};
use crate::ops::dot_f32;
use rayon::prelude::*;

pub(super) static MEL: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    include_bytes!("mel.f32")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
});

fn periodic_hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = (2.0 * std::f64::consts::PI * i as f64 / n as f64) as f32;
            0.5 - 0.5 * angle.cos()
        })
        .collect()
}

pub(super) static HANN: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| periodic_hann(N_FFT));
pub(super) static WIN2: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| HANN.iter().map(|v| v * v).collect());
pub(super) static FBANK_CR: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    let win = hamming(400);
    dft_basis(400, N_FFT, &win).0
});
pub(super) static FBANK_CI: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    let win = hamming(400);
    dft_basis(400, N_FFT, &win).1
});
pub(super) static FRAME_ISTFT_BR: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| istft_basis(false));
pub(super) static FRAME_ISTFT_BI: std::sync::LazyLock<Vec<f32>> =
    std::sync::LazyLock::new(|| istft_basis(true));

pub(super) fn validate_frontend(
    stft_w: &[f32],
    fbank_mel: &[f32],
    tolerance: f32,
) -> Result<(), String> {
    if stft_w.len() != 2 * N_FREQ * N_FFT {
        return Err("VoxLock ONNX stft.w has an unexpected shape".into());
    }
    if fbank_mel.len() != N_FREQ * 80 || MEL.len() != fbank_mel.len() {
        return Err("VoxLock ONNX fbank.mel has an unexpected shape".into());
    }
    let mut max_stft = 0.0f32;
    for bin in 0..N_FREQ {
        for i in 0..N_FFT {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
            let cos = angle.cos() * HANN[i];
            let sin = -angle.sin() * HANN[i];
            max_stft = max_stft.max((stft_w[bin * N_FFT + i] - cos).abs());
            max_stft = max_stft.max((stft_w[(N_FREQ + bin) * N_FFT + i] - sin).abs());
        }
    }
    let max_mel = fbank_mel
        .iter()
        .zip(MEL.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_stft > tolerance || max_mel > tolerance {
        return Err(format!(
            "VoxLock ONNX frontend constants differ: stft={max_stft:.6}, mel={max_mel:.6}, tolerance={tolerance:.6}"
        ));
    }
    Ok(())
}

fn hamming(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64) as f32;
            0.54 - 0.46 * angle.cos()
        })
        .collect()
}

/// `(NF, n_in)` row-major DFT basis with the analysis window applied.
fn dft_basis(n_in: usize, n_fft: usize, window: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0; N_FREQ * n_in];
    let mut sin = vec![0.0; N_FREQ * n_in];
    for bin in 0..N_FREQ {
        for i in 0..n_in {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / n_fft as f64) as f32;
            cos[bin * n_in + i] = angle.cos() * window[i];
            sin[bin * n_in + i] = -angle.sin() * window[i];
        }
    }
    (cos, sin)
}

fn istft_basis(imag: bool) -> Vec<f32> {
    let mut basis = vec![0.0; N_FREQ * N_FFT];
    for bin in 0..N_FREQ {
        let scale = if bin == 0 || bin == N_FREQ - 1 {
            1.0
        } else {
            2.0
        } / N_FFT as f32;
        for i in 0..N_FFT {
            let angle = (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
            let value = if imag {
                -angle.sin() * scale * HANN[i]
            } else {
                angle.cos() * scale * HANN[i]
            };
            basis[bin * N_FFT + i] = if imag && (bin == 0 || bin == N_FREQ - 1) {
                0.0
            } else {
                value
            };
        }
    }
    basis
}

pub(super) fn band_widths() -> [usize; NBAND] {
    let mut widths = [0usize; NBAND];
    for item in widths.iter_mut().take(15) {
        *item = 3;
    }
    for item in widths.iter_mut().skip(15).take(10) {
        *item = 6;
    }
    for item in widths.iter_mut().skip(25).take(5) {
        *item = 16;
    }
    widths[30] = 64;
    widths[31] = N_FREQ - widths.iter().sum::<usize>();
    widths
}

/// Equal-width runs of `band_widths()`: `(first_band, count, width, first_bin)`.
pub(super) fn band_groups() -> [(usize, usize, usize, usize); 5] {
    let widths = band_widths();
    let mut groups = [(0usize, 0usize, 0usize, 0usize); 5];
    let mut index = 0;
    let mut bin = 0;
    for group in &mut groups {
        let first = index;
        while index < NBAND && widths[index] == widths[first] {
            index += 1;
        }
        *group = (first, index - first, widths[first], bin);
        bin += (index - first) * widths[first];
    }
    groups
}

pub(super) fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples.len() + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(samples[i]);
    }
    out.extend_from_slice(samples);
    for i in (samples.len() - pad - 1..samples.len() - 1).rev() {
        out.push(samples[i]);
    }
    out
}

/// `ConvSTFT` from `export_onnx.py`: periodic Hann, `(NF, N_FFT)` cosine and
/// minus-sine DFT basis, no centre padding; returns `(NF, frames)`.
pub(super) fn stft(samples: &[f32], hop: usize, window: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let frames = (samples.len() - N_FFT) / hop + 1;
    let mut re = vec![0.0; N_FREQ * frames];
    let mut im = vec![0.0; N_FREQ * frames];
    re.par_chunks_mut(frames)
        .zip(im.par_chunks_mut(frames))
        .enumerate()
        .for_each(|(bin, (re_bin, im_bin))| {
            let mut cos = vec![0.0; N_FFT];
            let mut sin = vec![0.0; N_FFT];
            for i in 0..N_FFT {
                let angle =
                    (2.0 * std::f64::consts::PI * bin as f64 * i as f64 / N_FFT as f64) as f32;
                cos[i] = angle.cos() * window[i];
                sin[i] = -angle.sin() * window[i];
            }
            for t in 0..frames {
                let offset = t * hop;
                re_bin[t] = dot_f32(&samples[offset..offset + N_FFT], &cos, N_FFT);
                im_bin[t] = dot_f32(&samples[offset..offset + N_FFT], &sin, N_FFT);
            }
        });
    (re, im)
}

pub(super) fn frame_istft(
    er: &[f32],
    ei: &[f32],
    br: &[f32],
    bi: &[f32],
    frames: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; frames * N_FFT];
    out.par_chunks_mut(N_FFT)
        .enumerate()
        .for_each(|(t, frame_out)| {
            for i in 0..N_FFT {
                let mut value = 0.0;
                for bin in 0..N_FREQ {
                    value += er[bin * frames + t] * br[bin * N_FFT + i]
                        + ei[bin * frames + t] * bi[bin * N_FFT + i];
                }
                frame_out[i] = value;
            }
        });
    out
}

/// Kaldi 25/10 ms Hamming fbank (x32768, mean-subtracted, 0.97 pre-emphasis,
/// log mel, per-utterance CMN) matching `KaldiFbank` in `export_onnx.py`.
pub(super) fn kaldi_fbank(samples: &[f32]) -> Result<(Vec<f32>, usize), String> {
    let frames = (samples.len() - 400) / 160 + 1;
    let cr = &FBANK_CR;
    let ci = &FBANK_CI;
    let mut power = vec![0.0; frames * N_FREQ];
    let mut frame = [0.0; 400];
    let mut mel_frame = [0.0f32; 80];
    let mut out = vec![0.0; frames * 80];
    for t in 0..frames {
        let start = t * 160;
        let mut mean = 0.0;
        for i in 0..400 {
            frame[i] = samples[start + i] * 32768.0;
            mean += frame[i];
        }
        mean /= 400.0;
        let mut prev = frame[0] - mean;
        for i in 0..400 {
            let value = (frame[i] - mean) - 0.97 * prev;
            prev = frame[i] - mean;
            frame[i] = value;
        }
        for bin in 0..N_FREQ {
            let mut re = 0.0;
            let mut im = 0.0;
            let row = bin * 400;
            for i in 0..400 {
                re += frame[i] * cr[row + i];
                im += frame[i] * ci[row + i];
            }
            power[t * N_FREQ + bin] = re * re + im * im;
        }
        for mel in 0..80 {
            let mut sum = 0.0;
            for bin in 0..N_FREQ {
                sum += power[t * N_FREQ + bin] * MEL[bin * 80 + mel];
            }
            mel_frame[mel] = sum.max(f32::EPSILON).ln();
        }
        out[t * 80..(t + 1) * 80].copy_from_slice(&mel_frame);
    }
    let mut mean = [0.0f32; 80];
    for t in 0..frames {
        for mel in 0..80 {
            mean[mel] += out[t * 80 + mel];
        }
    }
    for value in &mut mean {
        *value /= frames as f32;
    }
    for t in 0..frames {
        for mel in 0..80 {
            out[t * 80 + mel] -= mean[mel];
        }
    }
    Ok((out, frames))
}

/// TFMap.compute with the enrollment spectrum normalized once per call.
/// `mag` is `(NF, K)`, `enroll_n` is `(NF, Fe)`; result is `(NF, K)`.
pub(super) fn tfmap(mag: &[f32], enroll_n: &[f32], frames: usize) -> Vec<f32> {
    let fe = enroll_n.len() / N_FREQ;
    let mut mix_norm = vec![0.0; frames * N_FREQ];
    for t in 0..frames {
        let norm = (0..N_FREQ)
            .map(|bin| {
                let v = mag[bin * frames + t];
                v * v
            })
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        for bin in 0..N_FREQ {
            mix_norm[t * N_FREQ + bin] = mag[bin * frames + t] / norm;
        }
    }
    let mut att = vec![0.0; frames * fe];
    for t in 0..frames {
        for e in 0..fe {
            let mut score = 0.0;
            for bin in 0..N_FREQ {
                score += mix_norm[t * N_FREQ + bin] * enroll_n[bin * fe + e];
            }
            att[t * fe + e] = score;
        }
        softmax(&mut att[t * fe..(t + 1) * fe]);
    }
    let mut tf = vec![0.0; N_FREQ * frames];
    for bin in 0..N_FREQ {
        for t in 0..frames {
            let mut sum = 0.0;
            for e in 0..fe {
                sum += att[t * fe + e] * enroll_n[bin * fe + e];
            }
            tf[bin * frames + t] = sum;
        }
    }
    for t in 0..frames {
        let norm = (0..N_FREQ)
            .map(|bin| tf[bin * frames + t].powi(2))
            .sum::<f32>()
            .sqrt()
            .max(1e-12);
        for bin in 0..N_FREQ {
            tf[bin * frames + t] /= norm;
        }
    }
    let mut out = vec![0.0; N_FREQ * frames];
    for t in 0..frames {
        let scale: f32 = (0..N_FREQ)
            .map(|bin| mag[bin * frames + t] * tf[bin * frames + t])
            .sum();
        for bin in 0..N_FREQ {
            out[bin * frames + t] = scale * tf[bin * frames + t];
        }
    }
    out
}

pub(super) fn softmax(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// LayerNormalization over the channel axis of `(channels, frames)`.
pub(super) fn channel_layer_norm(
    x: &mut [f32],
    channels: usize,
    frames: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
) {
    for t in 0..frames {
        let mut mean = 0.0;
        for c in 0..channels {
            mean += x[c * frames + t];
        }
        mean /= channels as f32;
        let mut var = 0.0;
        for c in 0..channels {
            let diff = x[c * frames + t] - mean;
            var += diff * diff;
        }
        var /= channels as f32;
        let inv = (var + eps).sqrt().recip();
        for c in 0..channels {
            let idx = c * frames + t;
            x[idx] = (x[idx] - mean) * inv * gamma[c] + beta[c];
        }
    }
}

/// `(input, frames) @ (output, input)^T + bias` -> `(output, frames)`.
pub(super) fn linear_frames(
    x: &[f32],
    input: usize,
    output: usize,
    frames: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; output * frames];
    for o in 0..output {
        let row = &weight[o * input..(o + 1) * input];
        let bias_value = bias.map_or(0.0, |v| v[o]);
        for t in 0..frames {
            let xrow = &x[t * input..(t + 1) * input];
            y[o * frames + t] = dot_f32(xrow, row, input) + bias_value;
        }
    }
    y
}

/// `(bands, input, frames) @ (bands, output, input)^T + bias` -> `(bands, output, frames)`.
pub(super) fn batched_linear_frames(
    x: &[f32],
    bands: usize,
    input: usize,
    output: usize,
    frames: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; bands * output * frames];
    y.par_chunks_mut(output * frames)
        .enumerate()
        .for_each(|(b, y_band)| {
            let xb = &x[b * input * frames..(b + 1) * input * frames];
            let wb = &weight[b * output * input..(b + 1) * output * input];
            let bb = bias.map(|v| &v[b * output..(b + 1) * output]);
            let mut xb_time_major = vec![0.0; frames * input];
            for t in 0..frames {
                for c in 0..input {
                    xb_time_major[t * input + c] = xb[c * frames + t];
                }
            }
            let out = linear_frames(&xb_time_major, input, output, frames, wb, bb);
            y_band.copy_from_slice(&out);
        });
    y
}

/// `(frames, input) @ (output, input)^T + bias` -> `(frames, output)`.
pub(super) fn linear_rows(
    x: &[f32],
    frames: usize,
    input: usize,
    output: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0; frames * output];
    let mut col = vec![0.0; frames];
    for o in 0..output {
        let row = &weight[o * input..(o + 1) * input];
        for c in 0..input {
            let w = row[c];
            for t in 0..frames {
                col[t] += w * x[t * input + c];
            }
        }
        let bias_value = bias.map_or(0.0, |v| v[o]);
        for t in 0..frames {
            y[t * output + o] = col[t] + bias_value;
        }
        col.fill(0.0);
    }
    y
}

/// Apply `(bands, heads, dh, context) @ (bands, heads, dh, frames)` attention
/// with precomputed `(k, v)` and query from `feat` `(bands, d, frames)`,
/// returning `(bands, frames, d)`.
pub(super) fn cross_fuse_attention(
    feat: &[f32],
    wq: &[f32],
    bq: &[f32],
    k: &[f32],
    v: &[f32],
    frames: usize,
) -> Vec<f32> {
    let d = HEADS * HEAD_DIM;
    let fe = CONTEXT_FRAMES;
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
                    softmax(&mut scores);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_layer_norm_uses_channel_major_layout() {
        let mut x = vec![1.0, 3.0, 3.0, 1.0];
        channel_layer_norm(&mut x, 2, 2, &[1.0, 1.0], &[0.0, 0.0], 0.0);
        let expected = [-1.0, 1.0, 1.0, -1.0];
        for (actual, expected) in x.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{x:?}");
        }
    }

    #[test]
    fn reflect_pad_matches_torch() {
        assert_eq!(
            reflect_pad(&[0., 1., 2., 3., 4.], 2),
            vec![2., 1., 0., 1., 2., 3., 4., 3., 2.]
        );
    }

    #[test]
    fn batched_linear_preserves_channel_major_layout() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let weight = vec![1.0, 0.0, 0.0, 1.0];
        let y = batched_linear_frames(&x, 1, 2, 2, 3, &weight, None);
        assert_eq!(y, x);
    }
}
