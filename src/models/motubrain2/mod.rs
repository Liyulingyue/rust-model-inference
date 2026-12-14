//! Motubrain2.0-Base world/action transformer and Euler sampler.

mod camera;
mod config;
mod dit;
mod execution;
mod geometry;
mod observation;
mod request;
mod robot;
mod text;
mod video;
mod weights;

use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::format::safetensors::SafetensorSource;
use config::{Config, Sampling};
use dit::Dit;
use execution::Execution;
use observation::ObservationStack;
use request::Example;
use std::{fmt, path::Path, sync::Arc};
use weights::{Storage, Weights};

pub use request::{Prediction, Request};
pub use text::TextEncoder;

pub const ARCH: &str = "motubrain2";

pub fn matches_source(source: &dyn TensorSource) -> bool {
    string(source, "general.architecture") == Some(ARCH)
}

pub fn matches_directory(path: &Path) -> bool {
    path.is_dir()
        && read_metadata(path, "config.json")
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .is_some_and(|cfg| {
                ["video_dim", "action_dim", "video_rope", "bridge_start"]
                    .iter()
                    .all(|key| cfg.get(key).is_some())
            })
}

fn read_metadata(path: &Path, name: impl AsRef<Path>) -> Result<String, String> {
    use std::io::Read;
    const LIMIT: usize = 128 * 1024;
    let path = path.join(name);
    let mut raw = String::new();
    std::fs::File::open(&path)
        .and_then(|file| file.take(LIMIT as u64 + 1).read_to_string(&mut raw))
        .map_err(|e| format!("Read Motubrain {}: {e}", path.display()))?;
    if raw.len() > LIMIT {
        return Err(format!(
            "Motubrain {} exceeds {LIMIT} bytes",
            path.display()
        ));
    }
    Ok(raw)
}

fn string<'a>(source: &'a dyn TensorSource, key: &str) -> Option<&'a str> {
    match source.metadata(key) {
        Some(MetaValue::String(value)) => Some(value),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum Precision {
    F32,
    Bf16,
}

impl Precision {
    fn value(self, value: f32) -> f32 {
        match self {
            Self::F32 => value,
            Self::Bf16 => crate::ops::bf16_to_f32(crate::ops::f32_to_bf16(value)),
        }
    }

    fn round(self, values: &mut [f32]) {
        if matches!(self, Self::Bf16) {
            crate::ops::bf16_round_inplace(values);
        }
    }
}

pub struct Engine {
    // The arena may retain immutable weight descriptors between compatible
    // requests. It is dropped before the backing model and never shared
    // between models, even when they have identical tensor shapes.
    #[cfg(feature = "vulkan")]
    device: std::sync::Mutex<Option<dit::device::Workspace>>,
    config: Config,
    sampling: Sampling,
    precision: Precision,
    weights: yoke::Yoke<Weights<'static>, Box<dyn TensorSource>>,
    pool: Arc<ComputePool>,
    attention_pool: rayon::ThreadPool,
    observation: Option<ObservationStack>,
}

impl Engine {
    pub fn open(path: &Path, threads: usize) -> Result<Self, String> {
        if path.is_dir() {
            let config = Config::parse(&read_metadata(path, "config.json")?)?;
            let sampling = Sampling::parse(&read_metadata(path, "sampling.json")?)?;
            let source = SafetensorSource::open(&[path.join("model.safetensors")])?;
            let expected = config.tensor_count();
            if source.len() != expected {
                return Err(format!(
                    "Motubrain requires {expected} tensors, got {}",
                    source.len()
                ));
            }
            return Self::load(Box::new(source), config, sampling, Storage::Bf16, threads);
        }
        let source = open_model_source(path, ComponentRole::Llm)
            .map_err(|e| format!("Open Motubrain model (Base directory or GGUF): {e}"))?;
        Self::from_gguf(source, threads)
    }

    pub fn from_gguf(source: Box<dyn TensorSource>, threads: usize) -> Result<Self, String> {
        if !matches_source(source.as_ref()) {
            return Err(
                "World-action prediction requires a Motubrain Base directory or motubrain2 GGUF"
                    .into(),
            );
        }
        let config = Config::parse(
            string(source.as_ref(), "motubrain2.config").ok_or("Missing motubrain2.config")?,
        )?;
        let sampling = Sampling::parse(
            string(source.as_ref(), "motubrain2.sampling").ok_or("Missing motubrain2.sampling")?,
        )?;
        let storage = match source.metadata("general.file_type") {
            Some(MetaValue::Uint32(value)) => Storage::from_file_type(*value),
            _ => None,
        }
        .ok_or("Unsupported or missing Motubrain general.file_type")?;
        Self::load(source, config, sampling, storage, threads)
    }

    fn load(
        source: Box<dyn TensorSource>,
        config: Config,
        sampling: Sampling,
        storage: Storage,
        threads: usize,
    ) -> Result<Self, String> {
        let weights =
            yoke::Yoke::try_attach_to_cart(source, |src| Weights::load(src, &config, storage))?;
        let threads = threads.clamp(1, 256);
        let attention_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("Motubrain CPU attention pool: {e}"))?;
        Ok(Self {
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(None),
            config,
            sampling,
            precision: if matches!(storage, Storage::Bf16) {
                Precision::Bf16
            } else {
                Precision::F32
            },
            weights,
            pool: Arc::new(ComputePool::new(threads)),
            attention_pool,
            observation: None,
        })
    }

    pub fn validate_compute(policy: ComputePolicy) -> Result<(), String> {
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Motubrain strict Vulkan requires RMI_SCALAR to be off".into());
        }
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            let context = policy
                .context()
                .map_err(|e| e.to_string())?
                .ok_or("Vulkan context unavailable")?;
            crate::vulkan::ops::require_online_attention(context)
                .map_err(|e| format!("Motubrain Vulkan attention: {e}"))?;
        }
        Ok(())
    }

    pub fn validate_backend(&self, policy: ComputePolicy) -> Result<(), String> {
        Self::validate_compute(policy)?;
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            let context = policy
                .context()
                .map_err(|e| e.to_string())?
                .ok_or("Vulkan context unavailable")?;
            let required = self.weights.get().largest_projection_bytes;
            let available = context.max_storage_buffer_range();
            if required > available {
                return Err(format!(
                    "Motubrain Vulkan needs a {required}-byte projection buffer, but {} supports {available} bytes (maxStorageBufferRange)",
                    context.device_name(),
                ));
            }
            if self.config.head_width() > 1024 {
                return Err("Motubrain Vulkan attention supports head widths up to 1024".into());
            }
        }
        Ok(())
    }

    pub fn validate_observation_compute(policy: ComputePolicy) -> Result<(), String> {
        if policy == ComputePolicy::Vulkan {
            return Err("Native world-action observation requires --compute cpu or auto: the Wan2.2 VAE uses CPU operators".into());
        }
        Ok(())
    }

    pub fn with_observation_components(
        mut self,
        manifest: Option<&Path>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if let Some(path) = manifest {
            Self::validate_observation_compute(policy)?;
            self.observation = Some(ObservationStack::open(
                path,
                &self.config,
                &self.sampling,
                self.pool.clone(),
                policy,
            )?);
        }
        Ok(self)
    }

    pub fn predict(
        &self,
        request: Request,
        policy: ComputePolicy,
    ) -> Result<Prediction, PredictError> {
        let (example, controls) = request.split().map_err(PredictError::Input)?;
        let prepare = |encoded: request::Encoded, controls| {
            encoded
                .prepare(&self.config, &self.sampling, controls)
                .map_err(PredictError::Input)
        };
        match example {
            Example::Encoded(encoded) => self.sample(prepare(encoded, controls)?, policy),
            Example::Observed(observation) => {
                let stack = self.observation.as_ref().ok_or_else(|| {
                    PredictError::Input(
                        "Native observation requires local --world-action-components at startup"
                            .into(),
                    )
                })?;
                stack.check_policy(policy)?;
                // Validate before moving the controls into the sampler input.
                let (encoded, metadata) =
                    stack.encode(observation, &self.config, &self.sampling, &controls)?;
                let mut prediction = self.sample(prepare(encoded, controls)?, policy)?;
                prediction.decoded = Some(stack.decode(&prediction, metadata)?);
                Ok(prediction)
            }
        }
    }

    fn sample(
        &self,
        input: request::Input,
        policy: ComputePolicy,
    ) -> Result<Prediction, PredictError> {
        self.validate_backend(policy)
            .map_err(PredictError::Execution)?;
        let cfg = &self.config;
        let text_rows = if input.null_text {
            cfg.null_text_length
        } else {
            input.text.len() / cfg.text_dim
        };
        let query_rows = input.observed.len() + text_rows;
        let key_rows = query_rows
            + input.action_valid.len() / cfg.action_dim
            + input
                .features
                .first()
                .map_or(0, |f| f.len() / cfg.feature_dim);
        let dit = Dit::new(cfg, self.precision, &input);
        let uniform = self.sampling.video_shift == 1.0 && self.sampling.action_shift == 1.0;
        let vg = Grid::new(input.steps, self.sampling.video_shift, uniform);
        let ag = Grid::new(input.steps, self.sampling.action_shift, uniform);
        #[cfg(feature = "vulkan")]
        if !crate::ops::scalar_mode() && policy != ComputePolicy::Cpu {
            if let Some(context) = policy
                .context()
                .map_err(|e| PredictError::Execution(e.to_string()))?
            {
                let mut slot = self.device.lock().map_err(|_| {
                    PredictError::Execution("Motubrain device workspace mutex poisoned".into())
                })?;
                if slot
                    .as_ref()
                    .is_some_and(|ws| !ws.matches(cfg, &input, text_rows))
                {
                    *slot = None;
                }
                if slot.is_none() {
                    match dit::device::Workspace::new(
                        context,
                        &dit,
                        self.weights.get(),
                        &input,
                        text_rows,
                    ) {
                        Ok(ws) => *slot = ws,
                        Err(e)
                            if policy == ComputePolicy::Auto
                                || matches!(e, crate::vulkan::VulkanError::OutOfMemory) =>
                        {
                            log::info!("Motubrain using tiled executor: {e}");
                        }
                        Err(e) => {
                            return Err(PredictError::Execution(format!(
                                "Motubrain Vulkan graph: {e}"
                            )))
                        }
                    }
                }
                if let Some(ws) = slot.as_mut() {
                    let result = ws
                        .sample(&dit, self.weights.get(), &self.pool, &input, [&vg, &ag])
                        .map_err(|e| {
                            PredictError::Execution(format!("Motubrain Vulkan graph: {e}"))
                        });
                    match result {
                        Ok(prediction) => {
                            let (linears, attention) = ws.counts();
                            Self::trace_backend(policy, query_rows, linears, attention);
                            return Ok(prediction);
                        }
                        Err(e) => {
                            // A failed stage can have incomplete bindings and
                            // partially written activations. Restart from noise.
                            *slot = None;
                            if policy == ComputePolicy::Vulkan {
                                return Err(e);
                            }
                            log::info!("Motubrain retrying with tiled executor: {e}");
                        }
                    }
                }
            }
        }
        let mut ex = Execution::new(
            policy,
            self.pool.clone(),
            &self.attention_pool,
            cfg.width,
            query_rows,
            key_rows,
        )?;
        #[cfg(feature = "vulkan")]
        if matches!(self.precision, Precision::Bf16) && cfg.head_width() <= 128 {
            ex.enable_sequential_online_sum()?;
        }
        let prediction = self.euler(&input, &vg, &ag, uniform, |step, video, action| {
            dit.forward(
                &mut ex,
                self.weights.get(),
                &input,
                video,
                action,
                [vg.levels[step], ag.levels[step]],
            )
        })?;
        Self::trace_backend(policy, query_rows, ex.device_linears, ex.device_attention);
        Ok(prediction)
    }

    fn trace_backend(policy: ComputePolicy, query_rows: usize, linears: usize, attention: usize) {
        policy.trace(
            "motubrain2.sample",
            if linears + attention != 0 {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            query_rows,
        );
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "motubrain2 device_linears={} device_attention={}",
                linears, attention
            );
        }
    }

    fn euler(
        &self,
        input: &request::Input,
        vg: &Grid,
        ag: &Grid,
        uniform: bool,
        mut forward: impl FnMut(usize, &[f32], &[f32]) -> Result<[Vec<f32>; 2], String>,
    ) -> Result<Prediction, PredictError> {
        let cfg = &self.config;
        let [mut video, mut action] = initial_state(input, cfg.video_dim);
        for step in 0..input.steps {
            let [dv, da] = forward(step, &video, &action).map_err(PredictError::Execution)?;
            for (state, velocity, grid) in [(&mut video, dv, vg), (&mut action, da, ag)] {
                if uniform {
                    for (cell, v) in state.iter_mut().zip(velocity) {
                        *cell -= v / input.steps as f32;
                    }
                } else {
                    for (cell, v) in state.iter_mut().zip(velocity) {
                        *cell += v * grid.deltas[step];
                    }
                }
            }
            constrain(input, cfg.video_dim, &mut video, &mut action);
            check_state(cfg, step, &video, &action).map_err(PredictError::Execution)?;
        }
        Ok(prediction(cfg, &video, &action))
    }
}

fn initial_state(input: &request::Input, video_dim: usize) -> [Vec<f32>; 2] {
    let mut video = input.video_noise.clone();
    let mut action = input.action_noise.clone();
    constrain(input, video_dim, &mut video, &mut action);
    [video, action]
}

fn check_state(cfg: &Config, step: usize, video: &[f32], action: &[f32]) -> Result<(), String> {
    if video.iter().chain(action).any(|x| !x.is_finite()) {
        return Err(format!(
            "Motubrain returned non-finite values at step {}",
            step + 1
        ));
    }
    trace("motubrain2.sample.video", None, cfg.video_dim, video);
    trace("motubrain2.sample.action", None, cfg.action_dim, action);
    Ok(())
}

fn prediction(cfg: &Config, video: &[f32], action: &[f32]) -> Prediction {
    Prediction {
        decoded: None,
        video: video
            .chunks_exact(cfg.video_dim)
            .map(<[f32]>::to_vec)
            .collect(),
        action: action
            .chunks_exact(cfg.action_dim)
            .map(<[f32]>::to_vec)
            .collect(),
    }
}

#[derive(Debug)]
pub enum PredictError {
    Input(String),
    Execution(String),
}

impl fmt::Display for PredictError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(message) | Self::Execution(message) => formatter.write_str(message),
        }
    }
}

struct Grid {
    levels: Vec<f32>,
    deltas: Vec<f32>,
}

impl Grid {
    fn new(steps: usize, shift: f64, uniform: bool) -> Self {
        let levels: Vec<_> = (0..=steps)
            .map(|i| {
                let ratio = 1.0 - i as f64 / steps as f64;
                if uniform {
                    return ratio as f32;
                }
                // The release shifts an F32 grid, stores the levels in BF16, and
                // uses BF16-rounded intervals before updating the F32 state.
                let base = f64::from(ratio as f32);
                Precision::Bf16.value((shift * base / (1.0 + (shift - 1.0) * base)) as f32)
            })
            .collect();
        let deltas = if uniform {
            Vec::new()
        } else {
            levels
                .windows(2)
                .map(|p| Precision::Bf16.value(p[1] - p[0]))
                .collect()
        };
        Self { levels, deltas }
    }
}

fn constrain(input: &request::Input, video_dim: usize, video: &mut [f32], action: &mut [f32]) {
    for ((target, source), &observed) in video
        .chunks_exact_mut(video_dim)
        .zip(input.video.chunks_exact(video_dim))
        .zip(&input.observed)
    {
        if observed {
            target.copy_from_slice(source);
        }
    }
    for (value, &active) in action.iter_mut().zip(&input.action_valid) {
        if !active {
            *value = 0.0;
        }
    }
}

fn trace(name: &str, layer: Option<usize>, width: usize, values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    if !values.is_empty() {
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            name,
            layer,
            &[values.len() / width, width],
            values,
        ));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, width, values);
}
