//! Whisper audio encoder with chunked attention and the LLM input projector.
use super::{vision::Encoder, WIDTH};
use crate::core::tensor::TensorSource;
use crate::ops::audio::frontend::{periodic_hann_window, reflect_pad, RealFft, FFT_SIZE, HOP};
use crate::ops::nn::{attention_on_cpu, load_float_values, AttentionSpec};
use crate::ops::{dot_f32, gelu_erf_inplace, vec_add_into, vec_scaled_add_inplace};
use crate::ComputePool;
use std::sync::Arc;

const DIM: usize = 1024;
const MELS: usize = 80;
const BINS: usize = FFT_SIZE / 2 + 1;
const STEP: usize = 5;
const CHUNK: usize = 50;

pub fn validate(s: &dyn TensorSource) -> Result<(), String> {
    for (key, val) in [
        ("encoder_layers", 24),
        ("d_model", 1024),
        ("audio_pool_step", 5),
        ("n_mel", 80),
        ("n_fft", 201),
        ("encoder_attention_heads", 16),
    ] {
        if s.metadata(key).and_then(|m| m.to_u64()) != Some(val) {
            return Err(format!("MiniCPM-o audio requires {key}={val}"));
        }
    }
    if s.metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        != Some("whisper")
        || !s
            .tensor_info("audio_projector.linear2.weight")
            .is_some_and(|i| i.dims == [4096, 4096])
    {
        return Err("MiniCPM-o requires the Whisper audio projector".into());
    }
    Ok(())
}

fn frames(samples: usize) -> Result<usize, String> {
    if !(1600..=480000).contains(&samples) {
        return Err("MiniCPM-o accepts 0.1 to 30 seconds of 16 kHz audio per clip".into());
    }
    Ok(samples.div_ceil(HOP))
}

pub fn expand(prompt: &[u32], clips: &[Vec<f32>], budget: usize) -> Result<Vec<u32>, String> {
    if clips.is_empty() || prompt.iter().filter(|&&id| id == 151698).count() != clips.len() {
        return Err("MiniCPM-o requires one <|audio|> per clip".into());
    }
    let mut ids = Vec::new();
    let mut iter = clips.iter();
    for &id in prompt {
        if id == 151698 {
            let clip = iter.next().ok_or("Missing audio attachment")?;
            let rows = frames(clip.len())?.div_ceil(2) / STEP;
            ids.push(151697);
            ids.extend(std::iter::repeat_n(151698, rows));
            ids.push(151699);
        } else {
            ids.push(id)
        }
        if ids.len() > budget {
            return Err("MiniCPM-o audio exceeds the context budget".into());
        }
    }
    Ok(ids)
}

fn log_mel(source: &dyn TensorSource, samples: &[f32]) -> Result<Vec<f32>, String> {
    let n = frames(samples.len())?;
    let filters = source
        .metadata("filters")
        .and_then(|v| v.to_arr())
        .filter(|a| a.len() == MELS * BINS)
        .ok_or("expected 80x201 mel filters")?
        .iter()
        .map(|v| {
            v.to_f64()
                .map(|f| f as f32)
                .filter(|x| x.is_finite())
                .ok_or("invalid mel coefficient")
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The official feature extractor pads to 30 s before STFT and trims after it.
    let mut wave = samples.to_vec();
    wave.resize(480000, 0.);
    let padded = reflect_pad(&wave).map_err(|e| format!("{e:?}"))?;
    let hann = periodic_hann_window();
    let mut fft = RealFft::new(FFT_SIZE).map_err(|e| format!("{e:?}"))?;
    let mut power = [0.; BINS];
    let mut row = [0.; FFT_SIZE];
    let mut mel = Vec::with_capacity(n * MELS);
    for i in 0..n {
        for j in 0..FFT_SIZE {
            row[j] = padded[i * HOP + j] * hann[j];
        }
        fft.power(&row, &mut power);
        for filter in filters.chunks_exact(BINS) {
            mel.push(dot_f32(&power, filter, BINS).max(1e-10).log10())
        }
    }
    let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.;
    for value in &mut mel {
        *value = ((*value).max(floor) + 4.) / 4.;
    }
    Ok(mel)
}

impl Encoder<'_> {
    fn convolution(
        &self,
        name: &str,
        input: &[f32],
        width: usize,
        stride: usize,
    ) -> Result<Vec<f32>, String> {
        let rows = input.len() / width;
        let mut windows = vec![0.; rows.div_ceil(stride) * width * 3];
        for (i, window) in windows.chunks_exact_mut(width * 3).enumerate() {
            for (c, kernel) in window.chunks_exact_mut(3).enumerate() {
                for (tap, sample) in kernel.iter_mut().enumerate() {
                    let t = i * stride + tap;
                    if t > 0 && t <= rows {
                        *sample = input[(t - 1) * width + c];
                    }
                }
            }
        }
        let name_weight = format!("{name}.weight");
        let dims = [3, width as u64, DIM as u64];
        let info = self
            .source
            .tensor_info(&name_weight)
            .ok_or("missing audio convolution")?;
        let data = self
            .source
            .tensor_slice(&name_weight)
            .ok_or("missing audio convolution data")?;
        if info.dims != dims
            || info.ggml_type != crate::core::tensor::GGMLType::F16
            || info.checked_nbytes() != Some(data.len() as u64)
        {
            return Err(format!("Invalid convolution: {name}"));
        }
        let weight = crate::ops::kernel::Weight::from_quantized(
            crate::ops::kernel::QuantizedTensor::from_bytes(data, info.ggml_type, 3 * width, DIM),
        );
        let bias = load_float_values(self.source, &format!("{name}.bias"), &[1, DIM as u64])?;
        let linear = crate::ops::nn::Linear::from_weight(weight, Some(bias))?;
        let mut out = self.forward(&linear, &windows)?;
        gelu_erf_inplace(&mut out);
        Ok(out)
    }

    fn block(&self, index: usize, x: &mut [f32]) -> Result<(), String> {
        let prefix = format!("encoder.blocks.{index}");
        let n = x.len() / DIM;
        let a = self.norm(&format!("{prefix}.attn_ln"), x, DIM, 1e-5)?;
        let proj = |name: &str, input, bias| {
            self.project(&format!("{prefix}.attn.{name}"), input, DIM, DIM, bias)
        };
        let q = proj("query", &a, true)?;
        let k = proj("key", &a, false)?;
        let v = proj("value", &a, true)?;
        let mut mixed = Vec::with_capacity(x.len());
        // Each query sees the current second and all earlier chunks.
        for (i, chunk) in q.chunks(CHUNK * DIM).enumerate() {
            let end = ((i + 1) * CHUNK).min(n);
            mixed.extend(attention_on_cpu(
                chunk,
                &k[..end * DIM],
                &v[..end * DIM],
                AttentionSpec {
                    query_tokens: chunk.len() / DIM,
                    key_tokens: end,
                    query_heads: 16,
                    key_value_heads: 16,
                    head_dim: 64,
                    scale: 0.125,
                    causal: false,
                },
            )?);
        }
        vec_add_into(&proj("out", &mixed, true)?, x);
        let b = self.norm(&format!("{prefix}.mlp_ln"), x, DIM, 1e-5)?;
        let mut ff = self.project(&format!("{prefix}.mlp.0"), &b, DIM, 4096, true)?;
        gelu_erf_inplace(&mut ff);
        vec_add_into(
            &self.project(&format!("{prefix}.mlp.2"), &ff, 4096, DIM, true)?,
            x,
        );
        Ok(())
    }
}

pub(super) fn encode(
    source: &dyn TensorSource,
    pool: &Arc<ComputePool>,
    samples: &[f32],
) -> Result<Vec<f32>, String> {
    let enc = Encoder { source, pool };
    let first = enc.convolution("encoder.conv1", &log_mel(source, samples)?, MELS, 1)?;
    let mut x = enc.convolution("encoder.conv2", &first, DIM, 2)?;
    let positions = load_float_values(source, "encoder.positional_embedding", &[1024, 1500])?;
    vec_add_into(&positions[..x.len()], &mut x);
    for layer in 0..24 {
        enc.block(layer, &mut x)?
    }
    let hidden = enc.norm("encoder.ln_post", &x, DIM, 1e-5)?;
    let mut ff = enc.project("audio_projector.linear1", &hidden, DIM, WIDTH, true)?;
    for v in &mut ff {
        *v = v.max(0.);
    }
    let projected = enc.project("audio_projector.linear2", &ff, WIDTH, WIDTH, true)?;
    let mut out = vec![0.; projected.len() / (WIDTH * STEP) * WIDTH];
    for (row, group) in out
        .chunks_exact_mut(WIDTH)
        .zip(projected.chunks_exact(WIDTH * STEP))
    {
        for value in group.chunks_exact(WIDTH) {
            vec_scaled_add_inplace(0.2, value, row);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipped_inputs_fail_before_looking_up_weights() {
        assert!(frames(0).is_err());
        assert_eq!(frames(480000).unwrap(), 3000);
        assert!(frames(480001).is_err());
        assert!(expand(&[151698, 151698], &[vec![0.; 16000]], 128).is_err());
    }
    #[test]
    fn audio_slots_follow_strided_conv_and_pooling() {
        let ids = expand(&[5, 151698, 6], &[vec![0.; 16000]], 14).unwrap();
        assert_eq!(&ids[..2], &[5, 151697]);
        assert_eq!(&ids[2..12], &[151698; 10]);
        assert_eq!(&ids[12..], &[151699, 6]);
        assert!(expand(&[151698], &[vec![0.; 16000]], 11).is_err());
        assert!(expand(&[], &[vec![0.; 16000]], 12).is_err());
    }
}
