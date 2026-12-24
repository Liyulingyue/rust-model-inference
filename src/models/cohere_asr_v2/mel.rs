//! Cohere Transcribe 2 log-mel front end.
//!
//! This is the checkpoint's own feature contract, not the shared 400-point
//! front end: 512-point STFT with a stored 400-sample window, 128 stored mel
//! filters, pre-emphasis 0.97 and per-feature normalization over the valid
//! `samples / 160` frames. The filterbank and window come from the GGUF, so
//! the runtime never recomputes them.
//!
//! The official feature extractor adds deterministic Gaussian dither seeded
//! by the chunk length. Torch's generator is not reproduced bit-for-bit here:
//! the noise is a different realization of the same distribution, which moves
//! the word boundaries by up to one frame (the per-feature normalization
//! amplifies it in the quiet mel bins) and changes a few transcripts. The
//! dither is on by default because the released transcripts were generated
//! with it; `RMI_COHERE_ASR_DITHER=0` turns it off.

use crate::core::tensor::load_f32_tensor;
use crate::core::tensor::TensorSource;
use crate::ops::audio::frontend::RealFft;

pub(crate) const N_FFT: usize = 512;
pub(crate) const HOP: usize = 160;
pub(crate) const WIN: usize = 400;
pub(crate) const N_MELS: usize = 128;
const LOG_GUARD: f32 = 5.960_464_5e-8; // 2^-24

pub(crate) struct MelFrontend {
    window: Vec<f32>,
    filterbank: Vec<f32>,
    preemphasis: f32,
    dither: f32,
}

impl MelFrontend {
    pub(crate) fn load(source: &dyn TensorSource) -> Result<Self, String> {
        // GGUF reverses the source `[1, 128, 257]` shape to `[257, 128, 1]`
        // but keeps the raw PyTorch order, so mel bins are the outer
        // dimension and frequency bins are contiguous.
        let filterbank = load_f32_tensor(source, "fe.mel_fb", &[257, N_MELS as u64, 1])?;
        let window = load_f32_tensor(source, "fe.window", &[WIN as u64])?;
        let preemphasis = 0.97f32;
        let dither = std::env::var("RMI_COHERE_ASR_DITHER")
            .ok()
            .and_then(|value| value.parse::<f32>().ok())
            .unwrap_or(1e-5);
        Ok(Self {
            window,
            filterbank,
            preemphasis,
            dither,
        })
    }

    /// Returns time-major features (`frames * 128`) and the frame count.
    pub(crate) fn log_mel(&self, samples: &[f32]) -> Result<(Vec<f32>, usize), String> {
        if samples.len() < HOP {
            return Err("Cohere ASR v2 audio is shorter than one 10 ms frame".into());
        }
        let frames = samples.len() / HOP;
        if frames < 2 {
            return Err("Cohere ASR v2 audio needs at least two feature frames".into());
        }

        let mut emphasized = Vec::with_capacity(samples.len());
        if self.dither > 0.0 {
            emphasized.extend_from_slice(samples);
            add_dither(&mut emphasized, self.dither, samples.len() as u64);
        } else {
            emphasized.extend_from_slice(samples);
        }
        // The first sample is unchanged by pre-emphasis; walking backwards
        // keeps the source sample original for every step.
        for index in (1..emphasized.len()).rev() {
            emphasized[index] -= self.preemphasis * emphasized[index - 1];
        }

        let mut padded_window = vec![0.0f32; N_FFT];
        let left = (N_FFT - WIN) / 2;
        padded_window[left..left + WIN].copy_from_slice(&self.window);

        let mut fft =
            RealFft::new(N_FFT).map_err(|error| format!("Cohere ASR v2 FFT: {error:?}"))?;
        let mut frame = vec![0.0f32; N_FFT];
        let mut power = vec![0.0f32; N_FFT / 2 + 1];
        let mut features = vec![0.0f32; frames * N_MELS];
        let center = N_FFT / 2;

        for frame_index in 0..frames {
            let start = frame_index * HOP;
            for (offset, value) in frame.iter_mut().enumerate() {
                let source = start as isize + offset as isize - center as isize;
                *value = if source >= 0 && (source as usize) < emphasized.len() {
                    emphasized[source as usize] * padded_window[offset]
                } else {
                    0.0
                };
            }
            fft.power(&frame, &mut power);
            for mel in 0..N_MELS {
                let mut sum = 0.0f32;
                for (frequency, &value) in power.iter().enumerate() {
                    let filter = self.filterbank[mel * (N_FFT / 2 + 1) + frequency];
                    sum = filter.mul_add(value, sum);
                }
                features[frame_index * N_MELS + mel] = (sum + LOG_GUARD).ln();
            }
        }

        // Per-mel normalization over the valid frames, variance with the
        // (frames - 1) denominator as in the official feature extractor.
        let denominator = (frames - 1) as f32;
        for mel in 0..N_MELS {
            let mut mean = 0.0f64;
            for frame_index in 0..frames {
                mean += f64::from(features[frame_index * N_MELS + mel]);
            }
            mean /= frames as f64;
            let mut variance = 0.0f64;
            for frame_index in 0..frames {
                let centered = f64::from(features[frame_index * N_MELS + mel]) - mean;
                variance += centered * centered;
            }
            let std = (variance / f64::from(denominator)).sqrt() as f32;
            let scale = 1.0 / (std + 1e-5);
            for frame_index in 0..frames {
                let value = &mut features[frame_index * N_MELS + mel];
                *value = (*value - mean as f32) * scale;
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "mel",
            None,
            &[frames, N_MELS],
            &features,
        ));
        Ok((features, frames))
    }
}

/// Deterministic unit-variance Gaussian noise.
///
/// The official extractor uses `torch.randn` seeded by the valid sample
/// count. Torch's generator is not reproduced bit-for-bit here, so the noise
/// is a different realization of the same distribution.
fn add_dither(samples: &mut [f32], amplitude: f32, seed: u64) {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut index = 0;
    while index < samples.len() {
        let u1 = next().max(1e-12);
        let u2 = next();
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        samples[index] += amplitude * (radius * angle.cos()) as f32;
        index += 1;
        if index < samples.len() {
            samples[index] += amplitude * (radius * angle.sin()) as f32;
            index += 1;
        }
    }
}
