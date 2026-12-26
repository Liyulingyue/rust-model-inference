//! MiniCPM-o's semantic projector, TTS Llama and Step-Audio token-to-wave decoder.
use super::vision::Encoder;
use crate::core::tensor::{GGMLType, TensorSource};
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{load_float_values, Linear};
use crate::ComputePool;
use std::sync::Arc;

mod flow;
mod reference;
mod talker;
mod vocoder;
pub(crate) use reference::validate_pcm as validate_reference;
pub use talker::Talker;

pub const SAMPLE_RATE: usize = 24000;
pub const CHUNK: usize = 25;
pub const LOOKAHEAD: usize = 3;
const MEL: usize = 80;
const STEPS: usize = 5;
const HISTORY: usize = 100;
type Source = Arc<dyn TensorSource>;
type Result<T> = std::result::Result<T, String>;

pub struct Speech {
    pub tts: Source,
    pub encoder: Source,
    pub extra: Source,
    pub flow: Source,
    pub hift: Source,
    pub prompt: Source,
    pub reference: Option<Source>,
    pub pool: Arc<ComputePool>,
}

fn check_arch(s: &dyn TensorSource, arch: &str) -> Result<()> {
    if s.metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        != Some(arch)
    {
        return Err(format!("MiniCPM-o speech requires {arch} weights"));
    }
    Ok(())
}

fn check_shape(s: &dyn TensorSource, name: &str, shape: &[u64], ty: GGMLType) -> Result<()> {
    let info = s
        .tensor_info(name)
        .ok_or_else(|| format!("Missing MiniCPM-o tensor {name}"))?;
    if info.dims != shape
        || info.ggml_type != ty
        || info.checked_nbytes() != s.tensor_slice(name).map(|bytes| bytes.len() as u64)
    {
        return Err(format!(
            "Invalid MiniCPM-o speech tensor {name}, expected {shape:?} {ty:?}"
        ));
    }
    Ok(())
}

impl Speech {
    pub fn validate(&self) -> Result<()> {
        talker::validate(self)?;
        for (model, arch, name, dims) in [
            (
                &self.encoder,
                "upsample_encoder_v2",
                "up_layer.conv.weight",
                &[5, 512, 512][..],
            ),
            (
                &self.extra,
                "flow_extra",
                "input_embedding.weight",
                &[512, 6561],
            ),
            (
                &self.flow,
                "flow_matching",
                "estimator.in_proj.weight",
                &[320, 512],
            ),
            (&self.hift, "hifigan2", "conv_pre.weight", &[7, 80, 512]),
        ] {
            check_arch(model.as_ref(), arch)?;
            check_shape(model.as_ref(), name, dims, GGMLType::F32)?;
        }
        flow::check_prompt(self.prompt.as_ref())?;
        if let Some(frontend) = &self.reference {
            reference::validate(frontend.as_ref())?;
        }
        Ok(())
    }

    fn net<'a>(&'a self, source: &'a Source) -> Encoder<'a> {
        Encoder {
            source: source.as_ref(),
            pool: &self.pool,
        }
    }

    /// A template is shared across turns. KV updates always belong to one utterance.
    pub fn voice(&self, reference: Option<&[f32]>, cancel: &dyn Fn() -> bool) -> Result<Voice> {
        let cache = match reference {
            Some(pcm) => self.clone_prompt(pcm, cancel)?,
            None => flow::Cache::from_source(self.prompt.as_ref())?,
        };
        Ok(Voice(cache))
    }
}

#[derive(Clone)]
pub struct Voice(flow::Cache);

impl Voice {
    pub fn stream<'a>(self, model: &'a Speech, seed: u64) -> Stream<'a> {
        Stream {
            model,
            cache: self.0,
            pending: Vec::new(),
            noise: Noise::new(seed).normal((HISTORY + 2 * (CHUNK + LOOKAHEAD)) * MEL),
            vocoder: vocoder::Vocoder::new(seed),
            finished: false,
        }
    }
}

pub struct Stream<'a> {
    model: &'a Speech,
    cache: flow::Cache,
    pending: Vec<u32>,
    noise: Vec<f32>,
    vocoder: vocoder::Vocoder,
    finished: bool,
}

impl Stream<'_> {
    pub fn push(
        &mut self,
        codes: &[u32],
        last: bool,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        self.decode(codes, last, false, cancel, emit)
    }
    pub(super) fn decode(
        &mut self,
        codes: &[u32],
        last: bool,
        force_flush: bool,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        if self.finished || codes.iter().any(|&x| x >= 6561) {
            return Err("Invalid speech codes or already finished stream".into());
        }
        self.pending.extend_from_slice(codes);
        while self.pending.len()
            >= if force_flush {
                5 + LOOKAHEAD
            } else {
                CHUNK + LOOKAHEAD
            }
            || (last && !self.pending.is_empty())
        {
            check_cancel(cancel)?;
            let count = self.pending.len().min(CHUNK + LOOKAHEAD);
            let end = last && count < CHUNK + LOOKAHEAD && !(force_flush && count >= 5 + LOOKAHEAD);
            let mel = self.model.flow_chunk(
                &mut self.cache,
                &self.pending[..count],
                end,
                None,
                &self.noise,
                cancel,
            )?;
            self.pending
                .drain(..if end { count } else { count - LOOKAHEAD });
            self.vocoder.push(self.model, &mel, end, cancel, emit)?;
        }
        if last && !self.vocoder.finished {
            self.vocoder.push(self.model, &[], true, cancel, emit)?;
        }
        self.finished = last;
        Ok(())
    }
}

fn check_cancel(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err("speech cancelled".into())
    } else {
        Ok(())
    }
}

struct Noise(rand::rngs::StdRng);

impl Noise {
    fn new(seed: u64) -> Self {
        use rand::SeedableRng;
        Self(rand::rngs::StdRng::seed_from_u64(seed))
    }
    fn normal(&mut self, len: usize) -> Vec<f32> {
        use rand::Rng;
        let mut samples = Vec::with_capacity(len);
        while samples.len() < len {
            let r = (-2. * (1. - self.0.gen::<f32>()).ln()).sqrt();
            let (sin, cos) = (std::f32::consts::TAU * self.0.gen::<f32>()).sin_cos();
            samples.extend([r * cos, r * sin]);
        }
        samples.truncate(len);
        samples
    }
}

impl Encoder<'_> {
    fn linear(&self, name: &str, x: &[f32], input: usize, output: usize) -> Result<Vec<f32>> {
        self.project(name, x, input, output, true)
    }

    fn param(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>> {
        load_float_values(self.source, name, shape)
    }

    // Time-major im2col for the F32 conformer and DiT. Windows include any cached rows.
    fn conv(
        &self,
        name: &str,
        batches: &[&[f32]],
        width: usize,
        out: usize,
        kernel: usize,
    ) -> Result<Vec<f32>> {
        let rows = (batches[0].len() / width)
            .checked_sub(kernel - 1)
            .filter(|&n| n != 0)
            .ok_or("Insufficient speech convolution input")?;
        let key = format!("{name}.weight");
        check_shape(
            self.source,
            &key,
            &[kernel as u64, width as u64, out as u64],
            GGMLType::F32,
        )?;
        let bytes = self
            .source
            .tensor_slice(&key)
            .ok_or("Missing convolution tensor")?;
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            GGMLType::F32,
            width * kernel,
            out,
        ));
        let linear = Linear::from_weight(
            weight,
            Some(self.param(&format!("{name}.bias"), &[out as u64])?),
        )?;
        let len = rows * width * kernel;
        let mut columns = vec![0.; batches.len() * len];
        for (x, batch) in batches.iter().zip(columns.chunks_exact_mut(len)) {
            for (t, row) in batch.chunks_exact_mut(width * kernel).enumerate() {
                for (i, taps) in row.chunks_exact_mut(kernel).enumerate() {
                    for (k, a) in taps.iter_mut().enumerate() {
                        *a = x[(t + k) * width + i];
                    }
                }
            }
        }
        self.forward(&linear, &columns)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    use std::path::PathBuf;

    pub(in crate::models::minicpmo) fn compute() -> crate::compute::LegacyComputeScope {
        use crate::compute::ComputePolicy;
        match std::env::var("MINICPMO_COMPUTE").as_deref() {
            Err(_) | Ok("cpu") => ComputePolicy::Cpu,
            Ok("auto") => ComputePolicy::Auto,
            Ok("vulkan") => ComputePolicy::Vulkan,
            Ok(x) => panic!("Invalid MINICPMO_COMPUTE={x}"),
        }
        .configure_cli()
        .unwrap()
    }

    pub(in crate::models::minicpmo) fn model() -> Speech {
        let path = PathBuf::from(std::env::var_os("MINICPMO_SPEECH").unwrap());
        let open = |name: &str| {
            open_model_source(&path.join(name), ComponentRole::Mmproj)
                .unwrap()
                .into()
        };
        let reference = std::env::var("MINICPMO_REFERENCE")
            .unwrap_or_else(|_| "token2wav-gguf/reference.gguf".into());
        let model = Speech {
            tts: open("tts/MiniCPM-o-4_5-tts-F16.gguf"),
            encoder: open("token2wav-gguf/encoder.gguf"),
            extra: open("token2wav-gguf/flow_extra.gguf"),
            flow: open("token2wav-gguf/flow_matching.gguf"),
            hift: open("token2wav-gguf/hifigan2.gguf"),
            prompt: open("token2wav-gguf/prompt_cache.gguf"),
            reference: path.join(&reference).exists().then(|| open(&reference)),
            pool: Arc::new(ComputePool::new(8)),
        };
        model.validate().unwrap();
        model
    }
    pub(super) fn fixture(name: &str) -> Vec<f32> {
        let dir = PathBuf::from(std::env::var_os("MINICPMO_FIXTURES").unwrap());
        std::fs::read(dir.join(format!("{name}.f32")))
            .unwrap()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect()
    }
    pub(in crate::models::minicpmo) fn relative_l2(name: &str, actual: &[f32]) -> f64 {
        let target = fixture(name);
        assert_eq!(actual.len(), target.len());
        let diff: f64 = actual
            .iter()
            .zip(&target)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum();
        let norm: f64 = target.iter().map(|&v| f64::from(v).powi(2)).sum();
        let error = (diff / norm).sqrt();
        assert!(error.is_finite(), "{name}: non-finite relative L2");
        eprintln!("{name} relative L2={error}");
        error
    }

    pub(super) fn compare(name: &str, actual: &[f32], limit: f64) {
        let error = relative_l2(name, actual);
        assert!(error <= limit, "{name}: {error} > {limit}");
    }
}
