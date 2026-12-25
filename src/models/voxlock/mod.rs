//! VoxLock: causal BSRNN + ECAPA-context target-speaker voice isolation.
//!
//! Supports the published `model.safetensors` F32 checkpoint and the official
//! ONNX v2 enroll/chunk pairs (fp32, fp16 weights, int8 LSTM, int8 LSTM+MatMul).
//! The signal path follows `export_onnx.py` + `voxlock/core.py` from
//! arbazsiddiqui/voxlock @ ece71a25: 16 kHz mono, 512-point periodic Hann STFT
//! at hop 128, reflect padding 256, 32 equal-width groups of 128-dim features,
//! 6 BSRNN repeats with causal band LSTMs and bidirectional band-comm LSTMs,
//! plus TFMap and cross-attention conditioning on a 3 s voice sample.

mod onnx;
mod safetensors;
mod signal;
pub mod weights;

#[cfg(feature = "vulkan")]
mod gpu;
#[cfg(feature = "vulkan")]
pub(super) use gpu::GpuRuntime;
#[cfg(not(feature = "vulkan"))]
pub(super) struct GpuRuntime;

#[cfg(not(feature = "vulkan"))]
impl GpuRuntime {
    pub(super) fn separator(
        &self,
        _feat: &mut [f32],
        _state: &mut LstmState,
        _frames: usize,
    ) -> Result<Vec<f32>, String> {
        Err("VoxLock GPU path requires a build with --features vulkan".into())
    }

    pub(super) fn cross_fuse(
        &self,
        _feat: &mut [f32],
        _k: &[f32],
        _v: &[f32],
        _frames: usize,
    ) -> Result<(), String> {
        Err("VoxLock GPU path requires a build with --features vulkan".into())
    }
}

use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::format::safetensors::SafetensorSource;
use crate::models::EnhanceError;
use std::path::Path;
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 512;
pub const HOP: usize = 128;
pub const PAD: usize = 256;
pub const N_FREQ: usize = N_FFT / 2 + 1;
pub const FEATURE_DIM: usize = 128;
pub const NBAND: usize = 32;
pub const LAYERS: usize = 6;
pub const HIDDEN: usize = 256;
pub const HEADS: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const CONTEXT_FRAMES: usize = 298;
pub(super) const MASKER_TILE: usize = 1200;
pub const GAIN: f32 = -0.5;
const SAMPLE_LEN: usize = 3 * SAMPLE_RATE as usize;

/// Longest input accepted by the whole-call API, in seconds.
///
/// The CPU path runs slower than real time, so an unbounded upload can hold the
/// server's single enhancement slot for hours. The streaming API has no limit.
pub const MAX_INPUT_SECONDS: usize = 600;

pub(crate) use weights::Weights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Safetensors,
    OnnxF32,
    OnnxF16,
    OnnxInt8,
    OnnxInt8Full,
}

impl Precision {
    pub fn label(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors-f32",
            Self::OnnxF32 => "onnx-fp32",
            Self::OnnxF16 => "onnx-fp16",
            Self::OnnxInt8 => "onnx-int8",
            Self::OnnxInt8Full => "onnx-int8-full",
        }
    }
}

pub struct Model {
    weights: Arc<Weights>,
    precision: Precision,
    gpu: Option<Arc<std::sync::Mutex<GpuRuntime>>>,
    voice_cache: Arc<std::sync::Mutex<Option<VoiceCache>>>,
}

struct VoiceCache {
    sample: Vec<f32>,
    enroll_n: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn is_voxlock_safetensors(source: &dyn TensorSource) -> bool {
    source
        .tensor_info("sep_model.band_masker.mask.0.0.weight")
        .is_some()
        && source
            .tensor_info("spk_ft.context.encoder.spk_model.conv.weight")
            .is_some()
}

pub fn matches_source(source: &dyn TensorSource) -> bool {
    is_voxlock_safetensors(source)
}

pub fn matches_model(path: &Path) -> bool {
    if onnx::is_voxlock_onnx(path) {
        return true;
    }
    if path.is_dir() {
        let st = path.join("model.safetensors");
        if st.is_file() {
            return SafetensorSource::open(&[&st])
                .map(|source| is_voxlock_safetensors(&source))
                .unwrap_or(false);
        }
        return onnx::is_voxlock_onnx(&path.join("onnx/v2"));
    }
    path.extension().and_then(|v| v.to_str()) == Some("safetensors")
        && SafetensorSource::open(&[path])
            .map(|source| is_voxlock_safetensors(&source))
            .unwrap_or(false)
}

/// Load either the official safetensors checkpoint or an ONNX v2 precision pair.
pub fn load(path: &Path, compute: ComputePolicy) -> Result<Model, String> {
    if onnx::is_voxlock_onnx(path) {
        let (weights, precision) = onnx::load(path)?;
        return finish(weights, precision, compute);
    }
    if path.is_dir() {
        let st = path.join("model.safetensors");
        if st.is_file() {
            return load_safetensors(&st, compute);
        }
        let nested = path.join("onnx/v2");
        if onnx::is_voxlock_onnx(&nested) {
            let (weights, precision) = onnx::load(&nested)?;
            return finish(weights, precision, compute);
        }
        return Err(format!(
            "VoxLock directory {} has neither ONNX enroll/chunk pair nor model.safetensors",
            path.display()
        ));
    }
    if path.extension().and_then(|v| v.to_str()) == Some("safetensors") {
        return load_safetensors(path, compute);
    }
    Err("VoxLock expects model.safetensors or an ONNX v2 directory".into())
}

fn finish(weights: Weights, precision: Precision, compute: ComputePolicy) -> Result<Model, String> {
    #[cfg(feature = "vulkan")]
    let gpu = {
        let mut gpu = None;
        if compute != ComputePolicy::Cpu {
            match gpu::GpuRuntime::new(&weights) {
                Ok(runtime) => gpu = Some(Arc::new(std::sync::Mutex::new(runtime))),
                Err(error) if compute == ComputePolicy::Vulkan => {
                    return Err(format!("VoxLock Vulkan runtime: {error}"));
                }
                Err(error) => eprintln!(
                    "compute requested=Auto backend=Cpu reason=voxlock_gpu_init_failed: {error}"
                ),
            }
        }
        gpu
    };
    #[cfg(not(feature = "vulkan"))]
    let gpu: Option<Arc<std::sync::Mutex<GpuRuntime>>> = None;
    #[cfg(not(feature = "vulkan"))]
    if compute == ComputePolicy::Vulkan {
        return Err("VoxLock requires a build with --features vulkan".into());
    }
    let backend = if gpu.is_some() {
        UsedBackend::Vulkan
    } else {
        UsedBackend::Cpu
    };
    compute.trace("voxlock", backend, 0);
    Ok(Model {
        weights: Arc::new(weights),
        precision,
        gpu,
        voice_cache: Arc::new(std::sync::Mutex::new(None)),
    })
}

fn load_safetensors(path: &Path, compute: ComputePolicy) -> Result<Model, String> {
    let source = SafetensorSource::open(&[path])?;
    if !is_voxlock_safetensors(&source) {
        return Err("safetensors checkpoint is not VoxLock".into());
    }
    let weights = safetensors::load(&source)?;
    finish(weights, Precision::Safetensors, compute)
}

impl Model {
    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn isolate(&self, mix: &[f32], sample: &[f32]) -> Result<Vec<f32>, String> {
        self.isolate_inner(mix, sample)
            .map_err(|error| error.message().to_string())
    }

    fn isolate_inner(&self, mix: &[f32], sample: &[f32]) -> Result<Vec<f32>, EnhanceError> {
        ensure_finite(mix).map_err(EnhanceError::Input)?;
        ensure_finite(sample).map_err(EnhanceError::Input)?;
        if sample.len() < SAMPLE_LEN {
            return Err(EnhanceError::Input(format!(
                "VoxLock voice sample must be at least {SAMPLE_LEN} samples (3 s), got {}",
                sample.len()
            )));
        }
        if mix.is_empty() {
            return Ok(Vec::new());
        }
        check_input_length(mix)?;
        let (enroll_n, k, v) = self.enroll(sample).map_err(EnhanceError::Internal)?;
        if mix.len() > PAD && mix.len() % HOP == 0 {
            let frames = 1 + mix.len() / HOP;
            if frames <= MASKER_TILE {
                let mut padded = Vec::with_capacity(mix.len() + 2 * PAD);
                for index in (1..=PAD).rev() {
                    padded.push(mix[index]);
                }
                padded.extend_from_slice(mix);
                for index in (mix.len() - PAD - 1..mix.len() - 1).rev() {
                    padded.push(mix[index]);
                }
                let mut state = LstmState::new();
                let frames_out = self
                    .chunk_model(&padded, &enroll_n, &k, &v, &mut state)
                    .map_err(EnhanceError::Internal)?;
                let done = frames * HOP;
                let mut ola = vec![0.0; N_FFT + done];
                let mut env = vec![0.0; N_FFT + done];
                for frame in 0..frames {
                    let start = frame * HOP;
                    for index in 0..N_FFT {
                        ola[start + index] += frames_out[frame * N_FFT + index];
                        env[start + index] += signal::WIN2[index];
                    }
                }
                let mut out = vec![0.0; mix.len()];
                for (index, value) in out.iter_mut().enumerate() {
                    let energy = env[PAD + index];
                    *value = ola[PAD + index] / if energy > 1e-11 { energy } else { 1.0 } * GAIN;
                }
                return Ok(out);
            }
        }
        let mut stream = Stream {
            model_ref: Model {
                weights: self.weights.clone(),
                precision: self.precision,
                gpu: self.gpu.clone(),
                voice_cache: self.voice_cache.clone(),
            },
            voice: (enroll_n, k, v),
            state: LstmState::new(),
            head: Vec::new(),
            buf: None,
            buf_pos: 0,
            ola: vec![0.0; N_FFT],
            env: vec![0.0; N_FFT],
            dropped: 0,
            n_in: 0,
            n_out: 0,
        };
        let mut out = stream
            .push(mix, MASKER_TILE)
            .map_err(EnhanceError::Internal)?;
        out.extend(stream.flush().map_err(EnhanceError::Internal)?);
        out.truncate(mix.len());
        Ok(out)
    }

    /// Isolate the target speaker in a 16 kHz mono PCM16 WAV.
    ///
    /// Problems with the request are reported as [`EnhanceError::Input`] and
    /// model or runtime failures as [`EnhanceError::Internal`], so the HTTP
    /// layer can answer `400` and `500` respectively.
    pub fn isolate_wav(
        &self,
        bytes: &[u8],
        sample: Option<&[f32]>,
    ) -> Result<Vec<u8>, EnhanceError> {
        let decoded = crate::ops::audio::frontend::decode_pcm16_wav_any(bytes)
            .map_err(|e| EnhanceError::Input(format!("VoxLock WAV: {e:?}")))?;
        if decoded.sample_rate != SAMPLE_RATE || decoded.channels != 1 {
            return Err(EnhanceError::Input(
                "VoxLock requires a 16 kHz mono PCM16 WAV".into(),
            ));
        }
        let voice = match sample {
            Some(value) => {
                validate_sample(value).map_err(EnhanceError::Input)?;
                value.to_vec()
            }
            None => {
                let value = loud_sample(&decoded.samples, 15.0);
                if value.len() < SAMPLE_LEN {
                    return Ok(bytes.to_vec());
                }
                value
            }
        };
        let isolated = self.isolate_inner(&decoded.samples, &voice)?;
        crate::format::wav::encode_wav_pcm16_channels(&isolated, SAMPLE_RATE, 1)
            .map_err(EnhanceError::Internal)
    }

    /// Enroll tower: normalized sample magnitude spectrum + per-band attention K/V.
    pub(super) fn enroll(&self, sample: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        validate_sample(sample)?;
        let sample = fit_sample(sample);
        if let Ok(cache) = self.voice_cache.lock() {
            if let Some(cached) = cache.as_ref() {
                if cached.sample == sample {
                    return Ok((cached.enroll_n.clone(), cached.k.clone(), cached.v.clone()));
                }
            }
        }
        let padded = signal::reflect_pad(&sample, PAD);
        let (re, im) = signal::stft(&padded, HOP, &signal::HANN);
        let frames = padded.len() / HOP - (N_FFT / HOP) + 1;
        let mut mag = vec![0.0; N_FREQ * frames];
        for index in 0..mag.len() {
            mag[index] = (re[index] * re[index] + im[index] * im[index]).sqrt();
        }
        let mut enroll_n = vec![0.0; mag.len()];
        for frame in 0..frames {
            let norm = (0..N_FREQ)
                .map(|bin| {
                    let v = mag[bin * frames + frame];
                    v * v
                })
                .sum::<f32>()
                .sqrt()
                .max(1e-12);
            for bin in 0..N_FREQ {
                enroll_n[bin * frames + frame] = mag[bin * frames + frame] / norm;
            }
        }
        let (fbank, fbank_frames) = signal::kaldi_fbank(&sample)?;
        let emb = self.weights.speaker_frame_level(&fbank, fbank_frames)?;
        let (k, v) = self.weights.enroll_kv(&emb);
        if let Ok(mut cache) = self.voice_cache.lock() {
            *cache = Some(VoiceCache {
                sample,
                enroll_n: enroll_n.clone(),
                k: k.clone(),
                v: v.clone(),
            });
        }
        Ok((enroll_n, k, v))
    }

    fn chunk_model(
        &self,
        wav: &[f32],
        enroll_n: &[f32],
        k: &[f32],
        v: &[f32],
        state: &mut LstmState,
    ) -> Result<Vec<f32>, String> {
        let frames = wav
            .len()
            .checked_sub(N_FFT)
            .ok_or("VoxLock chunk too short")?
            / HOP
            + 1;
        if frames == 0 || wav.len() != (frames - 1) * HOP + N_FFT {
            return Err("VoxLock chunk length mismatch".into());
        }
        let (re, im) = signal::stft(wav, HOP, &signal::HANN);
        let mut mag = vec![0.0; N_FREQ * frames];
        for index in 0..mag.len() {
            mag[index] = (re[index] * re[index] + im[index] * im[index]).sqrt();
        }
        let tfmap = signal::tfmap(&mag, enroll_n, frames);
        let mut feat = vec![0.0; NBAND * FEATURE_DIM * frames];
        let groups = signal::band_groups();
        for (group, &(first, count, bw, bin_offset)) in groups.iter().enumerate() {
            let mut sub = vec![0.0; count * 3 * bw * frames];
            for group in 0..count {
                let offset = bin_offset + group * bw;
                for frame in 0..frames {
                    for i in 0..bw {
                        let bin = offset + i;
                        let base = group * 3 * bw;
                        sub[(base + i) * frames + frame] = re[bin * frames + frame];
                        sub[(base + bw + i) * frames + frame] = im[bin * frames + frame];
                        sub[(base + 2 * bw + i) * frames + frame] = tfmap[bin * frames + frame];
                    }
                }
            }
            self.weights
                .band_input(group, &sub, &mut feat, first * FEATURE_DIM, frames);
        }
        if let Some(gpu) = &self.gpu {
            let runtime = gpu
                .lock()
                .map_err(|_| "VoxLock GPU runtime lock poisoned".to_string())?;
            runtime.cross_fuse(&mut feat, k, v, frames)?;
        } else {
            self.weights.cross_fuse(&mut feat, k, v, frames);
        }
        let gpu_masks = self
            .weights
            .separator(&mut feat, state, frames, self.gpu.as_deref())?;
        let er_ei = self
            .weights
            .band_masker(&feat, &re, &im, frames, gpu_masks.as_deref())?;
        let out = signal::frame_istft(
            &er_ei.0,
            &er_ei.1,
            &signal::FRAME_ISTFT_BR,
            &signal::FRAME_ISTFT_BI,
            frames,
        );
        Ok(out)
    }
}

/// Streaming isolation state; `push` takes arbitrary 16 kHz chunks and returns
/// audio ready 24 ms behind the input, `flush` returns the trailing samples.
pub struct Stream {
    model_ref: Model,
    voice: (Vec<f32>, Vec<f32>, Vec<f32>),
    state: LstmState,
    head: Vec<f32>,
    buf: Option<Vec<f32>>,
    buf_pos: usize,
    ola: Vec<f32>,
    env: Vec<f32>,
    dropped: usize,
    n_in: usize,
    n_out: usize,
}

pub(super) struct LstmState {
    pub(super) h: Vec<f32>,
    pub(super) c: Vec<f32>,
}

impl LstmState {
    fn new() -> Self {
        let size = LAYERS * NBAND * HIDDEN;
        Self {
            h: vec![0.0; size],
            c: vec![0.0; size],
        }
    }
}

impl Stream {
    pub fn new(model: &Model, sample: &[f32]) -> Result<Self, String> {
        let (enroll_n, k, v) = model.enroll(sample)?;
        Ok(Self {
            model_ref: Model {
                weights: model.weights.clone(),
                precision: model.precision,
                gpu: model.gpu.clone(),
                voice_cache: model.voice_cache.clone(),
            },
            voice: (enroll_n, k, v),
            state: LstmState::new(),
            head: Vec::new(),
            buf: None,
            buf_pos: 0,
            ola: vec![0.0; N_FFT],
            env: vec![0.0; N_FFT],
            dropped: 0,
            n_in: 0,
            n_out: 0,
        })
    }

    fn start_segment(&mut self) {
        self.head.clear();
        self.buf = None;
        self.buf_pos = 0;
        self.ola.clear();
        self.ola.resize(N_FFT, 0.0);
        self.env.clear();
        self.env.resize(N_FFT, 0.0);
        self.dropped = 0;
        self.n_in = 0;
        self.n_out = 0;
    }

    pub fn push(&mut self, chunk: &[f32], frames_per_run: usize) -> Result<Vec<f32>, String> {
        ensure_finite(chunk)?;
        let frames_per_run = frames_per_run.max(1);
        self.n_in += chunk.len();
        if self.buf.is_none() {
            self.head.extend_from_slice(chunk);
            if self.head.len() <= PAD {
                return Ok(Vec::new());
            }
            let mut buf = Vec::with_capacity(self.head.len() + PAD);
            for i in (1..=PAD).rev() {
                buf.push(self.head[i]);
            }
            buf.extend_from_slice(&self.head);
            self.buf = Some(buf);
            self.buf_pos = 0;
            self.dropped = PAD;
        } else if let Some(buf) = self.buf.as_mut() {
            buf.extend_from_slice(chunk);
        }
        let y = self.run(frames_per_run)?;
        self.n_out += y.len();
        Ok(y)
    }

    fn run(&mut self, frames_per_run: usize) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        while self
            .buf
            .as_ref()
            .is_some_and(|buf| buf.len().saturating_sub(self.buf_pos) >= N_FFT)
        {
            let buf = self.buf.as_mut().unwrap();
            let available = 1 + (buf.len() - self.buf_pos - N_FFT) / HOP;
            let frames = frames_per_run.min(available).min(MASKER_TILE);
            let len = (frames - 1) * HOP + N_FFT;
            let seg: Vec<f32> = buf[self.buf_pos..self.buf_pos + len].to_vec();
            let fr = self.model_ref.chunk_model(
                &seg,
                &self.voice.0,
                &self.voice.1,
                &self.voice.2,
                &mut self.state,
            )?;
            let done = frames * HOP;
            self.ola.resize(self.ola.len() + done, 0.0);
            self.env.resize(self.env.len() + done, 0.0);
            for frame in 0..frames {
                let start = frame * HOP;
                for i in 0..N_FFT {
                    self.ola[start + i] += fr[frame * N_FFT + i];
                    self.env[start + i] += signal::WIN2[i];
                }
            }
            let mut y = vec![0.0; done];
            for i in 0..done {
                let e = self.env[i];
                y[i] = self.ola[i] / if e > 1e-11 { e } else { 1.0 } * GAIN;
            }
            self.ola.drain(..done);
            self.env.drain(..done);
            self.buf_pos += done;
            let cut = self.dropped.min(y.len());
            self.dropped -= cut;
            out.extend_from_slice(&y[cut..]);
        }
        if self.buf_pos > 0 {
            self.buf.as_mut().unwrap().drain(..self.buf_pos);
            self.buf_pos = 0;
        }
        Ok(out)
    }

    pub fn flush(&mut self) -> Result<Vec<f32>, String> {
        let Some(mut buf) = self.buf.take() else {
            self.start_segment();
            return Ok(Vec::new());
        };
        let tail_len = PAD + 1;
        let tail: Vec<f32> = buf[buf.len() - tail_len..buf.len() - 1]
            .iter()
            .rev()
            .copied()
            .collect();
        buf.extend_from_slice(&tail);
        let frames = 1 + (buf.len() - N_FFT) / HOP;
        let need = (frames - 1) * HOP + N_FFT;
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        self.buf = Some(buf);
        let mut y = self.run(100)?;
        for i in 0..self.ola.len() {
            let e = self.env[i];
            y.push(self.ola[i] / if e > 1e-11 { e } else { 1.0 } * GAIN);
        }
        self.ola.clear();
        self.ola.resize(N_FFT, 0.0);
        self.env.clear();
        self.env.resize(N_FFT, 0.0);
        let keep = self.n_in.saturating_sub(self.n_out);
        y.truncate(keep);
        self.start_segment();
        Ok(y)
    }
}

/// The benchmarked voice sample: the loudest `sec` seconds in the first `within` seconds.
pub fn loud_sample(mix: &[f32], within: f32) -> Vec<f32> {
    let seg_len = ((within * SAMPLE_RATE as f32) as usize).min(mix.len());
    let seg = &mix[..seg_len];
    let win = 160;
    let blocks = seg.len() / win;
    let width = SAMPLE_LEN / win;
    if blocks <= width {
        return seg.to_vec();
    }
    let energy: Vec<f32> = seg[..blocks * win]
        .chunks_exact(win)
        .map(|frame| frame.iter().map(|v| v * v).sum::<f32>() / win as f32)
        .collect();
    let mut window_sum: f64 = energy[..width].iter().map(|&v| f64::from(v)).sum();
    let mut best = window_sum;
    let mut best_start = 0;
    for start in 1..=blocks - width {
        window_sum += f64::from(energy[start + width - 1]) - f64::from(energy[start - 1]);
        if window_sum > best {
            best = window_sum;
            best_start = start;
        }
    }
    let start = best_start * win;
    seg[start..(start + SAMPLE_LEN).min(seg.len())].to_vec()
}

fn fit_sample(sample: &[f32]) -> Vec<f32> {
    if sample.len() == SAMPLE_LEN {
        return sample.to_vec();
    }
    loud_sample(sample, 30.0)[..SAMPLE_LEN].to_vec()
}

/// Reject input the whole-call API cannot process in a bounded time.
fn check_input_length(mix: &[f32]) -> Result<(), EnhanceError> {
    if mix.len() > SAMPLE_RATE as usize * MAX_INPUT_SECONDS {
        return Err(EnhanceError::Input(format!(
            "VoxLock input must be at most {MAX_INPUT_SECONDS} s, got {:.1} s",
            mix.len() as f64 / SAMPLE_RATE as f64
        )));
    }
    Ok(())
}

fn ensure_finite(samples: &[f32]) -> Result<(), String> {
    if samples.iter().any(|v| !v.is_finite()) {
        Err("VoxLock expects finite PCM samples".into())
    } else {
        Ok(())
    }
}

fn validate_sample(sample: &[f32]) -> Result<(), String> {
    if sample.len() < SAMPLE_LEN {
        return Err(format!(
            "VoxLock voice sample must be at least {SAMPLE_LEN} samples (3 s), got {}",
            sample.len()
        ));
    }
    ensure_finite(sample)
}

pub(super) fn tensor_f32(
    source: &dyn TensorSource,
    name: &str,
    expected: &[usize],
) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("VoxLock missing tensor {name}"))?;
    let dims: Vec<u64> = expected.iter().rev().map(|&v| v as u64).collect();
    if info.ggml_type != GGMLType::F32 || info.dims != dims {
        return Err(format!(
            "VoxLock invalid tensor {name}: expected F32 {expected:?}, got {:?} {:?}",
            info.ggml_type, info.dims
        ));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("VoxLock missing data {name}"))?;
    if bytes.len() != expected.iter().product::<usize>() * 4 {
        return Err(format!("VoxLock invalid storage {name}"));
    }
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("VoxLock non-finite tensor {name}"));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_npy_f32(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..6], b"\x93NUMPY");
        let header = u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize;
        bytes[10 + header..]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    }

    #[test]
    #[ignore]
    fn enrollment_matches_saved_oracle() {
        let sample = read_npy_f32("/tmp/voxlock_fixture_enroll3.npy");
        let expected_n = read_npy_f32("/tmp/vx_oracle_fixture_n.npy");
        let expected_k = read_npy_f32("/tmp/vx_oracle_fixture_k.npy");
        let expected_v = read_npy_f32("/tmp/vx_oracle_fixture_v.npy");
        let model = load(
            Path::new("/tmp/vx_fp32"),
            crate::compute::ComputePolicy::Cpu,
        )
        .unwrap();
        let (n, k, v) = model.enroll(&sample).unwrap();
        for (name, actual, expected) in [
            ("normalized", &n, &expected_n),
            ("key", &k, &expected_k),
            ("value", &v, &expected_v),
        ] {
            let max_abs = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 1e-4, "{name} max_abs={max_abs}");
        }
    }

    #[test]
    #[ignore]
    fn chunk_frames_match_saved_oracle() {
        let padded = read_npy_f32("/tmp/vx_chunk_oracle_wav.npy");
        let enroll_n = read_npy_f32("/tmp/vx_oracle_fixture_n.npy");
        let k = read_npy_f32("/tmp/vx_oracle_fixture_k.npy");
        let v = read_npy_f32("/tmp/vx_oracle_fixture_v.npy");
        let expected = read_npy_f32("/tmp/vx_chunk_oracle_frames.npy");
        let model = load(
            Path::new("/tmp/vx_fp32"),
            crate::compute::ComputePolicy::Cpu,
        )
        .unwrap();
        let mut state = LstmState::new();
        let actual = model
            .chunk_model(&padded, &enroll_n, &k, &v, &mut state)
            .unwrap();
        let max_abs = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 5e-4, "chunk frames max_abs={max_abs}");
    }

    #[test]
    fn whole_call_rejects_input_longer_than_the_limit() {
        let limit = vec![0.0f32; SAMPLE_RATE as usize * MAX_INPUT_SECONDS];
        assert!(check_input_length(&limit).is_ok());
        let over = vec![0.0f32; SAMPLE_RATE as usize * (MAX_INPUT_SECONDS + 1)];
        let error = check_input_length(&over).unwrap_err();
        assert!(matches!(error, EnhanceError::Input(_)));
        assert!(
            error.message().contains("at most 600 s"),
            "{}",
            error.message()
        );
    }

    #[test]
    fn sample_contract_rejects_short_and_non_finite_input() {
        assert!(ensure_finite(&[0.0, f32::NAN]).is_err());
        assert!(ensure_finite(&[0.0, 1.0]).is_ok());
        assert!(validate_sample(&[0.0; SAMPLE_LEN - 1]).is_err());
        assert!(validate_sample(&[0.0; SAMPLE_LEN]).is_ok());
    }

    #[test]
    fn loud_sample_keeps_the_earliest_tied_window() {
        let tone: Vec<f32> = (0..SAMPLE_LEN).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut mix = tone.clone();
        mix.extend_from_slice(&tone);
        let selected = loud_sample(&mix, 15.0);
        assert_eq!(selected, tone);
    }

    #[test]
    #[ignore]
    fn streaming_chunks_match_whole_call() {
        let path = std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into());
        if !path.exists() {
            return;
        }
        let model = load(&path, ComputePolicy::Cpu).unwrap();
        let sample: Vec<f32> = (0..SAMPLE_LEN)
            .map(|i| (i as f32 * 0.013).sin() * 0.2)
            .collect();
        let mix: Vec<f32> = (0..SAMPLE_LEN)
            .map(|i| (i as f32 * 0.021).sin() * 0.15 + (i as f32 * 0.031).cos() * 0.1)
            .collect();
        let whole = model.isolate(&mix, &sample).unwrap();
        let mut stream = Stream::new(&model, &sample).unwrap();
        let mut chunked = Vec::new();
        for chunk in mix.chunks(777) {
            chunked.extend(stream.push(chunk, 17).unwrap());
        }
        chunked.extend(stream.flush().unwrap());
        chunked.truncate(mix.len());
        let max_abs = whole
            .iter()
            .zip(&chunked)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs < 1e-6, "streaming max_abs={max_abs}");
    }
}
