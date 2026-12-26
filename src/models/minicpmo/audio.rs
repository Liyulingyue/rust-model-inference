//! Whisper audio encoder with chunked attention and the LLM input projector.
use super::{vision::Encoder, WIDTH};
use crate::core::tensor::TensorSource;
use crate::ops::audio::frontend::{periodic_hann_window, reflect_pad, RealFft, FFT_SIZE, HOP};
use crate::ops::nn::load_float_values;
use crate::ops::{dot_f32, gelu_erf_inplace, vec_add_into, vec_scaled_add_inplace};
use crate::ComputePool;
use std::sync::Arc;

#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
pub(super) use device::s3;

pub(super) const S3_DIM: usize = 1280;
pub(super) const S3_BINS: usize = 128;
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
    let filters = whisper_filters(source)?;
    // The official feature extractor pads to 30 s before STFT and trims after it.
    let mut wave = samples.to_vec();
    wave.resize(480000, 0.);
    whisper_features(&wave, &filters, n)
}

fn whisper_filters(source: &dyn TensorSource) -> Result<Vec<f32>, String> {
    source
        .metadata("filters")
        .and_then(|v| v.to_arr())
        .filter(|a| a.len() == MELS * BINS)
        .ok_or("expected 80x201 mel filters")?
        .iter()
        .map(|v| {
            v.to_f64()
                .map(|f| f as f32)
                .filter(|x| x.is_finite())
                .ok_or_else(|| "invalid mel coefficient".to_owned())
        })
        .collect()
}

pub(super) fn whisper_features(
    wave: &[f32],
    filters: &[f32],
    n: usize,
) -> Result<Vec<f32>, String> {
    mel_rows(wave, filters, n, true)
}

fn mel_rows(wave: &[f32], filters: &[f32], n: usize, dynamic: bool) -> Result<Vec<f32>, String> {
    let padded = reflect_pad(wave).map_err(|e| format!("{e:?}"))?;
    let hann = periodic_hann_window();
    let mut fft = RealFft::new(FFT_SIZE).map_err(|e| format!("{e:?}"))?;
    let mut power = [0.; BINS];
    let mut row = [0.; FFT_SIZE];
    let mut mel = Vec::with_capacity(n * (filters.len() / BINS));
    for i in 0..n {
        for j in 0..FFT_SIZE {
            row[j] = padded[i * HOP + j] * hann[j];
        }
        fft.power(&row, &mut power);
        for filter in filters.chunks_exact(BINS) {
            mel.push(dot_f32(&power, filter, BINS).max(1e-10).log10())
        }
    }
    let floor = if dynamic {
        mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.
    } else {
        -10.
    };
    for value in &mut mel {
        *value = ((*value).max(floor) + 4.) / 4.;
    }
    Ok(mel)
}

impl Encoder<'_> {
    pub(super) fn convolution(
        &self,
        name: &str,
        input: &[f32],
        width: usize,
        stride: usize,
        out: usize,
        ty: crate::core::tensor::GGMLType,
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
        let dims = [3, width as u64, out as u64];
        let info = self
            .source
            .tensor_info(&name_weight)
            .ok_or("missing audio convolution")?;
        let data = self
            .source
            .tensor_slice(&name_weight)
            .ok_or("missing audio convolution data")?;
        if info.dims != dims
            || info.ggml_type != ty
            || info.checked_nbytes() != Some(data.len() as u64)
        {
            return Err(format!("Invalid convolution: {name}"));
        }
        let weight = crate::ops::kernel::Weight::from_quantized(
            crate::ops::kernel::QuantizedTensor::from_bytes(data, info.ggml_type, 3 * width, out),
        );
        let key = format!("{name}.bias");
        let bias = self
            .source
            .tensor_info(&key)
            .ok_or("missing audio convolution bias")?;
        if bias.dims != [out as u64] && bias.dims != [1, out as u64] {
            return Err(format!("Invalid convolution bias: {key}"));
        }
        let bias = load_float_values(self.source, &key, &bias.dims)?;
        let linear = crate::ops::nn::Linear::from_weight(weight, Some(bias))?;
        let mut out = self.forward(&linear, &windows)?;
        gelu_erf_inplace(&mut out);
        Ok(out)
    }

    fn block(&self, index: usize, x: &mut [f32], cache: &mut AudioKv) -> Result<(), String> {
        let prefix = format!("encoder.blocks.{index}");
        let n = x.len() / DIM;
        let a = self.norm(&format!("{prefix}.attn_ln"), x, DIM, 1e-5)?;
        let proj = |name: &str, input, bias| {
            self.project(&format!("{prefix}.attn.{name}"), input, DIM, DIM, bias)
        };
        let q = proj("query", &a, true)?;
        let past = cache.keys.len() / DIM;
        cache.keys.extend(proj("key", &a, false)?);
        cache.values.extend(proj("value", &a, true)?);
        let mut mixed = Vec::with_capacity(x.len());
        // Each query sees the current second and all earlier chunks.
        for (i, chunk) in q.chunks(CHUNK * DIM).enumerate() {
            let end = past + ((i + 1) * CHUNK).min(n);
            mixed.extend(super::vision::attend(
                self.pool,
                chunk,
                &cache.keys[..end * DIM],
                &cache.values[..end * DIM],
                DIM,
                16,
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
    let mel = log_mel(source, samples)?;
    #[cfg(feature = "vulkan")]
    if let Some(rows) = super::device::tower(|ctx| device::Whisper::clip(ctx, source, &mel))? {
        return Ok(rows);
    }
    let enc = Encoder { source, pool };
    let first = enc.convolution(
        "encoder.conv1",
        &mel,
        MELS,
        1,
        DIM,
        crate::core::tensor::GGMLType::F16,
    )?;
    let mut x = enc.convolution(
        "encoder.conv2",
        &first,
        DIM,
        2,
        DIM,
        crate::core::tensor::GGMLType::F16,
    )?;
    let positions = load_float_values(source, "encoder.positional_embedding", &[1024, 1500])?;
    vec_add_into(&positions[..x.len()], &mut x);
    for layer in 0..24 {
        enc.block(layer, &mut x, &mut AudioKv::default())?
    }
    project(&enc, &x)
}

fn project(enc: &Encoder<'_>, x: &[f32]) -> Result<Vec<f32>, String> {
    let hidden = enc.norm("encoder.ln_post", x, DIM, 1e-5)?;
    let mut ff = enc.project("audio_projector.linear1", &hidden, DIM, WIDTH, true)?;
    for v in &mut ff {
        *v = v.max(0.);
    }
    let projected = enc.project("audio_projector.linear2", &ff, WIDTH, WIDTH, true)?;
    Ok(pool_rows(&projected))
}

fn pool_rows(projected: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; projected.len() / (WIDTH * STEP) * WIDTH];
    for (row, group) in out
        .chunks_exact_mut(WIDTH)
        .zip(projected.chunks_exact(WIDTH * STEP))
    {
        for value in group.chunks_exact(WIDTH) {
            vec_scaled_add_inplace(0.2, value, row);
        }
    }
    out
}

#[derive(Default)]
struct AudioKv {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// 1 s microphone units. The first 1035 ms are left padded and aligned
/// to a 10 ms hop. The remaining 5 ms are carried into the next unit.
#[derive(Default)]
pub(super) struct AudioStream {
    wave: Vec<f32>,
    carry: Vec<f32>,
    layers: [AudioKv; 24],
    #[cfg(feature = "vulkan")]
    device: Option<device::Whisper>,
}

impl AudioStream {
    pub(super) fn append(
        &mut self,
        source: &dyn TensorSource,
        pool: &Arc<ComputePool>,
        pcm: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        if pcm.len() != 16_000 || pcm.iter().any(|x| !x.is_finite() || x.abs() > 1.) {
            return Err("MiniCPM-o duplex requires one second of mono audio at 16 kHz".into());
        }
        let first = self.wave.is_empty();
        if first {
            self.wave.resize(560, 0.)
        }
        self.wave.append(&mut self.carry);
        self.wave.extend_from_slice(&pcm[..15920]);
        self.carry.extend_from_slice(&pcm[15920..]);
        if self.wave.len() >= 480000 {
            self.wave.drain(..160000);
        }
        let n = self.wave.len() / HOP;
        let features = mel_rows(
            &self.wave,
            &whisper_filters(source)?,
            n,
            self.wave.len() >= 80000,
        )?;
        let mel = &features[(n - if first { 103 } else { 105 }) * MELS..(n - 1) * MELS];
        let mut past = self.layers[0].keys.len() / DIM;
        if past + (mel.len() / MELS).div_ceil(2) >= 1500 {
            self.layers = Default::default();
            past = 0;
        }
        #[cfg(feature = "vulkan")]
        {
            use crate::compute::ComputePolicy;
            let policy = ComputePolicy::legacy();
            if policy == ComputePolicy::Cpu {
                self.device = None;
            } else if first {
                if let Some(context) = policy.context().map_err(|e| e.to_string())? {
                    match device::Whisper::new(context, source) {
                        Ok(gpu) => self.device = Some(gpu),
                        Err(err) => eprintln!("[GPU] MiniCPM-o uses per-projection audio: {err}"),
                    }
                }
            }
            if let Some(gpu) = &self.device {
                match gpu.forward(mel, past, Some(&mut self.layers), cancel) {
                    Ok(rows) => return Ok(rows),
                    Err(e) if policy == ComputePolicy::Auto && !cancel() => {
                        self.device = None;
                        eprintln!("[GPU] MiniCPM-o microphone retrying with host KV: {e}");
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let enc = Encoder { source, pool };
        let y = enc.convolution(
            "encoder.conv1",
            mel,
            MELS,
            1,
            DIM,
            crate::core::tensor::GGMLType::F16,
        )?;
        let conv = enc.convolution(
            "encoder.conv2",
            &y,
            DIM,
            2,
            DIM,
            crate::core::tensor::GGMLType::F16,
        )?;
        let mut x = conv[usize::from(!first) * DIM..conv.len() - DIM].to_vec();
        let pos = load_float_values(source, "encoder.positional_embedding", &[1024, 1500])?;
        vec_add_into(&pos[past * DIM..(past + CHUNK) * DIM], &mut x);
        for (i, cache) in self.layers.iter_mut().enumerate() {
            if cancel() {
                return Err("audio streaming cancelled".into());
            }
            enc.block(i, &mut x, cache)?;
        }
        project(&enc, &x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires audio weights and streaming reference units"]
    fn streaming_whisper_oracle() {
        let _scope = super::super::speech::tests::compute();
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        let source = open_model_source(
            std::path::Path::new(&std::env::var_os("MINICPMO_AUDIO").unwrap()),
            ComponentRole::Mmproj,
        )
        .unwrap();
        let wave = std::fs::read(std::env::var_os("MINICPMO_WAV").unwrap()).unwrap();
        let pcm = crate::ops::audio::frontend::decode_pcm16_wav(&wave).unwrap();
        let mut state = AudioStream::default();
        let pool = Arc::new(ComputePool::new(8));
        let mut out = vec![];
        let bytes = std::fs::metadata(std::env::var_os("MINICPMO_STREAM_F32").unwrap())
            .unwrap()
            .len() as usize;
        let units = bytes / (10 * WIDTH * 4);
        assert!((1..=pcm.len() / 16000).contains(&units));
        for unit in pcm.chunks_exact(16000).take(units) {
            out.extend(
                state
                    .append(source.as_ref(), &pool, unit, &|| false)
                    .unwrap(),
            );
        }
        assert_eq!(out.len(), units * 10 * WIDTH);
        super::super::tests::compare(&out, "MINICPMO_STREAM_F32", 0.05);
    }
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
