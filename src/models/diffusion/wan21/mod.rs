//! Wan2.1-T2V-1.3B, with full-clip DiT denoising and causal VAE decoding.
mod dit;
mod sampler;
mod text;
mod vae;
mod weights;

use super::video_generation::{Solver, Video, MAX_PROMPT_BYTES};
use crate::compute::ComputePolicy;
use crate::core::{rng::TorchMt19937, tensor::TensorSource, thread_pool::ComputePool};
use std::sync::Arc;

const NEGATIVE_PROMPT: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

#[derive(Clone, Debug)]
pub struct Options {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
    pub seed: u64,
    pub steps: usize,
    pub guidance: f32,
    pub shift: f64,
    pub solver: Solver,
    pub negative_prompt: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 832,
            height: 480,
            frames: 81,
            fps: 16,
            seed: 0,
            steps: 50,
            guidance: 5.0,
            shift: 5.0,
            solver: Solver::UniPc,
            negative_prompt: None,
        }
    }
}

impl Options {
    pub fn validate(&self) -> Result<(), String> {
        let aligned = |n: usize| (16..=832).contains(&n) && n.is_multiple_of(16);
        if !aligned(self.width) || !aligned(self.height) || self.width * self.height > 832 * 480 {
            return Err(
                "Wan dimensions must be multiples of 16 up to 832 per axis and 399360 pixels total"
                    .into(),
            );
        }
        if !(1..=81).contains(&self.frames) || !(self.frames - 1).is_multiple_of(4) {
            return Err("Wan requires 4n+1 video frames in 1..=81".into());
        }
        if !(1..=60).contains(&self.fps) || !(1..=100).contains(&self.steps) {
            return Err("Wan requires 1..=60 fps and 1..=100 steps".into());
        }
        if !self.guidance.is_finite() || self.guidance < 0.0 {
            return Err("Wan guidance must be finite and nonnegative".into());
        }
        if !self.shift.is_finite() || !(0.01..=100.0).contains(&self.shift) {
            return Err("Wan flow shift must be in 0.01..=100".into());
        }
        if self
            .negative_prompt
            .as_ref()
            .is_some_and(|s| s.len() > MAX_PROMPT_BYTES)
        {
            return Err("negative prompt exceeds 64 KiB".into());
        }
        Ok(())
    }

    fn shape(&self) -> [usize; 4] {
        [
            16,
            1 + (self.frames - 1) / 4,
            self.height / 8,
            self.width / 8,
        ]
    }

    pub(super) fn noise_count(&self) -> usize {
        self.shape().iter().product()
    }
}

pub fn matches_model(source: &dyn TensorSource) -> bool {
    weights::metadata(source, "general.architecture") == Some(weights::ARCH)
}

pub struct Engine {
    source: Arc<dyn TensorSource>,
    pool: Arc<ComputePool>,
    tokenizer: tokenizers::Tokenizer,
    decoder: vae::Decoder,
}

impl Engine {
    pub fn load(source: Arc<dyn TensorSource>, threads: usize) -> Result<Self, String> {
        if threads == 0 {
            return Err("Wan requires a positive thread count".into());
        }
        let tokenizer = text::tokenizer(weights::validate(source.as_ref())?)?;
        let decoder = vae::Decoder::load(source.as_ref())?;
        Ok(Self {
            source,
            pool: Arc::new(ComputePool::new(threads)),
            tokenizer,
            decoder,
        })
    }

    pub fn generate(
        &self,
        prompt: &str,
        options: &Options,
        policy: ComputePolicy,
        noise: Option<&[f32]>,
    ) -> Result<Video, String> {
        options.validate()?;
        if prompt.trim().is_empty() || prompt.len() > MAX_PROMPT_BYTES {
            return Err("prompt must contain 1..=65536 bytes".into());
        }
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Wan Vulkan is incompatible with RMI_SCALAR".into());
        }
        let policy = if crate::ops::scalar_mode() {
            ComputePolicy::Cpu
        } else {
            policy
        };
        let _scope = policy.enter_legacy_scope();
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            policy.context().map_err(|e| e.to_string())?;
        }
        let shape = options.shape();
        let count = options.noise_count();
        let mut latent = match noise {
            Some(values) if values.len() == count && values.iter().all(|v| v.is_finite()) => {
                values.to_vec()
            }
            Some(_) => {
                return Err(format!(
                    "Wan shared noise must contain {count} finite F32 values"
                ))
            }
            None => {
                let mut values = vec![0.0; count];
                TorchMt19937::new(options.seed).fill_normal_torch_cpu(&mut values);
                values
            }
        };
        let negative = options
            .negative_prompt
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(NEGATIVE_PROMPT);
        let [positive, negative] = text::encode(
            self.source.as_ref(),
            &self.tokenizer,
            [prompt, negative],
            policy,
            &self.pool,
        )?;
        let mut sampler = sampler::Sampler::new(options.solver, options.steps, options.shift)?;
        let timesteps = sampler.timesteps().to_vec();
        trace_timesteps(&timesteps)?;
        trace("sigmas", &[sampler.sigmas().len()], sampler.sigmas())?;
        trace("noise", &shape, &latent)?;
        {
            let dit = dit::Dit::load(self.source.as_ref())?;
            let mut run = dit.prepare(shape, [&positive, &negative], policy, &self.pool)?;
            for (step, timestep) in timesteps.into_iter().enumerate() {
                let flow = run.predict(&latent, step, timestep, options.guidance)?;
                dit::step_time::dump(step);
                trace(&format!("flow.{step}"), &shape, &flow)?;
                latent = sampler.step(&flow, timestep, &latent)?;
                trace(&format!("latent.{step}"), &shape, &latent)?;
            }
        }
        // The VAE uses the ordinary shared convolution dispatch. Strict mode
        // already requires real device execution for DiT and text projections.
        let decode_started = std::time::Instant::now();
        let decoded = self.decoder.decode(&latent, shape, &self.pool)?;
        if std::env::var_os("RMI_WAN_STEP_TIME").is_some() {
            dit::profile_dump();
            #[cfg(feature = "vulkan")]
            crate::vulkan::ops::dump_linear_profile();
            crate::compute::profile::dump();
            eprintln!(
                "[HOST-PROFILE] modulated={:.2}s rms_norm={:.2}s rope={:.2}s gated_add={:.2}s layer_norm={:.2}s",
                dit::PROF_MOD.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
                dit::PROF_NORM.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
                dit::PROF_ROPE.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
                dit::PROF_GATE.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
                dit::PROF_LN.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9,
            );
            eprintln!(
                "[WAN-STEP-TIME] vae_decode={:.2}s",
                decode_started.elapsed().as_secs_f64()
            );
        }
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan && crate::vulkan::gpu_broken() {
            return Err("Wan Vulkan device failed during video decoding".into());
        }
        let pixels = options.width * options.height * options.frames;
        if decoded.len() != pixels * 3 || decoded.iter().any(|v| !v.is_finite()) {
            return Err("Wan decoder returned invalid RGB values".into());
        }
        trace(
            "decoded",
            &[3, options.frames, options.height, options.width],
            &decoded,
        )?;
        let mut rgb = Vec::with_capacity(decoded.len());
        let (red, other) = decoded.split_at(pixels);
        let (green, blue) = other.split_at(pixels);
        for ((&r, &g), &b) in red.iter().zip(green).zip(blue) {
            rgb.extend([r, g, b].map(|v| ((v + 1.0) * 127.5) as u8));
        }
        Ok(Video {
            rgb,
            width: options.width,
            height: options.height,
            frames: options.frames,
            fps: options.fps,
        })
    }
}

fn trace(_name: &str, _shape: &[usize], _values: &[f32]) -> Result<(), String> {
    #[cfg(feature = "parity-trace")]
    {
        let name = format!("wan21.{_name}");
        if crate::parity_trace::enabled(&name) {
            crate::parity_trace::checkpoint(&name, None, _shape, _values)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn trace_timesteps(_timesteps: &[u32]) -> Result<(), String> {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled("wan21.timesteps") {
        let values = _timesteps.iter().map(|&t| t as usize).collect::<Vec<_>>();
        crate::parity_trace::usize_values("wan21.timesteps", &[values.len()], &values)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_supports_both_orientations_and_exact_vae_frame_count() {
        let mut options = Options {
            width: 480,
            height: 832,
            ..Options::default()
        };
        options.validate().unwrap();
        assert_eq!(options.shape(), [16, 21, 104, 60]);
        options.frames = 2;
        assert!(options.validate().is_err());
        options.frames = 5;
        assert_eq!(options.shape()[1], 2);
        options.width = usize::MAX;
        assert!(options.validate().is_err());
    }
}
