//! Ming-Image Design single-frame text-to-image and reference editing.

mod buckets;
mod dit;
mod source;
#[cfg(test)]
mod tests;
mod text;
mod vae;
mod vision;

use crate::compute::ComputePolicy;
use crate::core::rng::TorchMt19937;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::common::require_finite;
use crate::ops::bf16_round_inplace;
use image::{imageops::FilterType, DynamicImage, RgbaImage};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

use source::Sources;
pub use source::{is_arch, is_checkpoint_directory};

const LATENT_CHANNELS: usize = 16;
const VAE_SCALE: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 2048,
            height: 2048,
            steps: 12,
            cfg: 1.0,
            seed: 42,
        }
    }
}

impl Options {
    pub fn validate_sampling(&self) -> Result<(), String> {
        if !(1..=1000).contains(&self.steps) {
            return Err("Ming Image needs 1..=1000 sampling steps".into());
        }
        if !self.cfg.is_finite() || self.cfg < 0.0 {
            return Err("Ming Image CFG must be finite and nonnegative".into());
        }
        Ok(())
    }

    pub fn validate_generation(&self) -> Result<(), String> {
        self.generation_shape().map(|_| ())
    }

    pub fn with_resolution(mut self, resolution: usize) -> Result<Self, String> {
        if resolution == 0 {
            return Err("Ming Image resolution must be positive".into());
        }
        self.width = resolution;
        self.height = resolution;
        Ok(self)
    }

    pub fn validate_edit(&self, width: u32, height: u32) -> Result<(), String> {
        self.edit_shape(width, height).map(|_| ())
    }

    pub(crate) fn noise_len(&self, reference: Option<&DynamicImage>) -> Result<usize, String> {
        Ok(self.render_shape(reference)?.noise_len())
    }

    fn render_shape(&self, reference: Option<&DynamicImage>) -> Result<RenderShape, String> {
        match reference {
            Some(image) => self.edit_shape(image.width(), image.height()),
            None => self.generation_shape(),
        }
    }

    fn edit_shape(&self, width: u32, height: u32) -> Result<RenderShape, String> {
        self.validate_sampling()?;
        if width == 0 || height == 0 {
            return Err("Ming Image reference dimensions must be positive".into());
        }
        let shape = edit_shape(width as usize, height as usize);
        if shape.output.iter().any(|&side| side > 4096) {
            return Err(
                "Ming Image edit reference aspect must fit within 4096 output pixels per side"
                    .into(),
            );
        }
        Ok(shape)
    }

    fn generation_shape(&self) -> Result<RenderShape, String> {
        self.validate_sampling()?;
        let (width, height) = (self.width, self.height);
        if !(1..=4096).contains(&width)
            || !(1..=4096).contains(&height)
            || width > 4 * height
            || height > 4 * width
        {
            return Err(
                "Ming Image output sides must be within 1..=4096 and ratio within 1:4..=4:1".into(),
            );
        }
        let resolution = square_bucket(((width * height) as f64).sqrt().round_ties_even() as usize);
        let requested = bucket(
            512,
            (512.0 * width as f64 / height as f64) as usize,
            resolution,
        );
        Ok(RenderShape {
            internal: bucket(requested[0], requested[1], resolution),
            output: [height, width],
        })
    }
}

pub fn validate_prompt(prompt: &str) -> Result<(), String> {
    if prompt.trim().is_empty() || prompt.len() > 32768 {
        return Err("Ming Image prompt must contain 1..=32768 bytes".into());
    }
    Ok(())
}

#[derive(Debug)]
pub enum GenerateError {
    InvalidInput(String),
    Inference(String),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::Inference(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for GenerateError {}

impl From<String> for GenerateError {
    fn from(message: String) -> Self {
        Self::Inference(message)
    }
}

#[derive(Debug, Clone, Copy)]
struct RenderShape {
    internal: [usize; 2],
    output: [usize; 2],
}

impl RenderShape {
    fn latent_shape(&self) -> [usize; 2] {
        self.internal.map(|side| side / VAE_SCALE)
    }

    fn noise_len(&self) -> usize {
        let [height, width] = self.latent_shape();
        LATENT_CHANNELS * height * width
    }
}

fn square_bucket(side: usize) -> usize {
    if side <= 1536 {
        1024
    } else {
        2048
    }
}

fn bucket(height: usize, width: usize, resolution: usize) -> [usize; 2] {
    let options = if resolution == 1024 {
        buckets::SIDE_1024
    } else {
        buckets::SIDE_2048
    };
    let ratio = height as f64 / width as f64;
    options
        .iter()
        .min_by(|a, b| (a.0 - ratio).abs().total_cmp(&(b.0 - ratio).abs()))
        .unwrap()
        .1
}

fn edit_shape(width: usize, height: usize) -> RenderShape {
    let internal = bucket(height, width, 1024);
    let [h, w] = internal;
    let output = if h as u64 * width as u64 > w as u64 * height as u64 {
        [h, (width as u64 * h as u64 / height as u64) as usize]
    } else {
        [(height as u64 * w as u64 / width as u64) as usize, w]
    };
    RenderShape { internal, output }
}

// Ming's diffusion/pipeline.py sets scheduler.sigma_min to zero before
// retrieve_timesteps. Diffusers 0.36.0 then builds the grid from one to zero,
// applies the checkpoint's shift of six and appends the terminal zero.
// The original FrozenDict attribute keeps dynamic shifting disabled.
fn sigmas(steps: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(steps + 1);
    for index in 0..steps {
        let sigma = 1.0 - index as f64 / (steps - 1).max(1) as f64;
        values.push((6.0 * sigma / (1.0 + 5.0 * sigma)) as f32);
    }
    values.push(0.0);
    values
}

pub struct Pipeline {
    models: yoke::Yoke<Models<'static>, Box<Sources>>,
    tokenizer: Tokenizer,
    pool: Arc<ComputePool>,
}

#[derive(yoke::Yokeable)]
struct Models<'a> {
    text: text::TextConditioner<'a>,
    dit: dit::Dit<'a>,
    vae: vae::Vae<'a>,
    vision: vision::Vision<'a>,
}

#[derive(Clone)]
struct Condition {
    connector: Vec<f32>,
    direct: Vec<f32>,
}

impl Pipeline {
    pub fn open(path: &Path, threads: usize) -> Result<Self, String> {
        Self::open_with_source(path, None, threads)
    }

    pub(crate) fn open_with_source(
        path: &Path,
        source: Option<Box<dyn TensorSource>>,
        threads: usize,
    ) -> Result<Self, String> {
        let (sources, tokenizer) = Sources::open(path, source)?;
        // The bindings borrow the mapped weights and the one-time BF16 copies.
        let models = yoke::Yoke::try_attach_to_cart(Box::new(sources), |sources| {
            Ok::<_, String>(Models {
                text: text::TextConditioner::load(
                    &sources.mllm,
                    &sources.connector,
                    &sources.mlp,
                    &tokenizer,
                )?,
                dit: dit::Dit::load(&sources.transformer)?,
                vae: vae::Vae::load(&sources.vae)?,
                vision: vision::Vision::load(&sources.mllm)?,
            })
        })?;
        Ok(Self {
            models,
            tokenizer,
            pool: Arc::new(ComputePool::new(threads.max(1))),
        })
    }

    pub fn generate(
        &self,
        prompt: &str,
        options: Options,
        reference: Option<&DynamicImage>,
        noise: Option<&[f32]>,
        policy: ComputePolicy,
    ) -> Result<RgbaImage, GenerateError> {
        validate_prompt(prompt).map_err(GenerateError::InvalidInput)?;
        let geometry = options
            .render_shape(reference)
            .map_err(GenerateError::InvalidInput)?;
        let reference = reference
            .map(|image| vision::ReferenceResize::new(image).map(|resize| (image, resize)))
            .transpose()
            .map_err(GenerateError::InvalidInput)?;
        let tokens = text::PromptTokens::new(
            &self.tokenizer,
            prompt,
            reference.map(|(_, resize)| resize.grid()),
        )?;
        policy.check_build()?;
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            policy.context().map_err(|e| e.to_string())?;
        }
        let [height, width] = geometry.internal;
        let latent_shape = geometry.latent_shape();
        let [lh, lw] = latent_shape;

        let mut latent = vec![0.0; geometry.noise_len()];
        if let Some(noise) = noise {
            if noise.len() != latent.len() {
                return Err(GenerateError::InvalidInput(format!(
                    "Ming Image noise requires {} F32 values",
                    latent.len()
                )));
            }
            require_finite(noise, "Ming Image initial noise")
                .map_err(GenerateError::InvalidInput)?;
            latent.copy_from_slice(noise);
        } else {
            TorchMt19937::new(options.seed).fill_normal_torch_cpu(&mut latent);
        }
        let schedule = sigmas(options.steps);
        trace("sigmas", &schedule, &[schedule.len()])?;
        trace("initial_noise", &latent, &[LATENT_CHANNELS, lh, lw])?;
        let models = self.models.get();

        let start = std::time::Instant::now();
        let (condition, ref_latent) = {
            let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
            let vision = reference
                .map(|(image, resize)| models.vision.encode(&self.pool, image, resize))
                .transpose()?;
            let condition = models.text.encode(&self.pool, &tokens, vision.as_deref())?;
            let ref_latent = reference
                .map(|(image, _)| {
                    let input = resize_reference(image, geometry.internal);
                    trace("reference_pixels", &input, &[4, height, width])?;
                    models.vae.encode(&self.pool, &input, geometry.internal)
                })
                .transpose()?;
            (condition, ref_latent)
        };
        eprintln!(
            "Ming Image conditioning took {:.3}s",
            start.elapsed().as_secs_f64()
        );
        let zero = (options.cfg > 1.0).then(|| Condition {
            connector: vec![0.0; condition.connector.len()],
            direct: vec![0.0; condition.direct.len()],
        });
        for (index, pair) in schedule.windows(2).enumerate() {
            let start = std::time::Instant::now();
            let timestep = 1000.0 * (1.0 - pair[0]);
            let velocity = models.dit.predict(
                &self.pool,
                policy,
                &latent,
                ref_latent.as_deref(),
                latent_shape,
                &condition,
                timestep,
            )?;
            let negative = zero
                .as_ref()
                .map(|empty| {
                    models.dit.predict(
                        &self.pool,
                        policy,
                        &latent,
                        ref_latent.as_deref(),
                        latent_shape,
                        empty,
                        timestep,
                    )
                })
                .transpose()?;
            for (i, (value, velocity)) in latent.iter_mut().zip(velocity).enumerate() {
                let velocity = negative
                    .as_ref()
                    .map_or(velocity, |neg| velocity + options.cfg * (velocity - neg[i]));
                *value -= (pair[1] - pair[0]) * velocity;
            }
            require_finite(&latent, "Ming Image denoised latent")?;
            trace(
                &format!("latent_{index}"),
                &latent,
                &[LATENT_CHANNELS, lh, lw],
            )?;
            eprintln!(
                "Ming Image step {}/{} took {:.3}s",
                index + 1,
                options.steps,
                start.elapsed().as_secs_f64()
            );
        }
        let start = std::time::Instant::now();
        let _scope = policy.enter_legacy_scope();
        let decoded = models.vae.decode(&self.pool, &latent, latent_shape)?;
        let image = rgba(&decoded, geometry.internal)?;
        eprintln!(
            "Ming Image RGBA decode took {:.3}s",
            start.elapsed().as_secs_f64()
        );
        Ok(resize_rgba(image, geometry.output, FilterType::Lanczos3))
    }
}

fn resize_rgba(mut image: RgbaImage, [height, width]: [usize; 2], filter: FilterType) -> RgbaImage {
    let (width, height) = (width as u32, height as u32);
    if image.dimensions() == (width, height) {
        return image;
    }
    // Pillow resamples RGBA in premultiplied form so hidden RGB cannot bleed into edges.
    for pixel in image.pixels_mut() {
        let alpha = u16::from(pixel[3]);
        for channel in &mut pixel.0[..3] {
            *channel = ((u16::from(*channel) * alpha + 127) / 255) as u8;
        }
    }
    let mut resized = image::imageops::resize(&image, width, height, filter);
    for pixel in resized.pixels_mut() {
        let alpha = u16::from(pixel[3]);
        if alpha != 0 {
            for channel in &mut pixel.0[..3] {
                *channel = ((u16::from(*channel) * 255) / alpha).min(255) as u8;
            }
        }
    }
    resized
}

fn resize_reference(image: &DynamicImage, [height, width]: [usize; 2]) -> Vec<f32> {
    let resized = resize_rgba(image.to_rgba8(), [height, width], FilterType::Triangle);
    let mut planar = Vec::with_capacity(height * width * 4);
    for channel in 0..4 {
        planar.extend(
            resized
                .pixels()
                .map(|pixel| (f32::from(pixel[channel]) / 255.0 - 0.5) * 2.0),
        );
    }
    // The official BF16 entry point casts normalized reference pixels before VAE encoding.
    bf16_round_inplace(&mut planar);
    planar
}

fn rgba(values: &[f32], [height, width]: [usize; 2]) -> Result<RgbaImage, String> {
    let pixels = height * width;
    if values.len() != 4 * pixels {
        return Err("Invalid Ming Image VAE output dimensions".into());
    }
    require_finite(values, "Ming Image VAE decoded image")?;
    let mut bytes = Vec::with_capacity(values.len());
    for pixel in 0..pixels {
        for channel in 0..4 {
            let value = (values[channel * pixels + pixel] * 0.5 + 0.5).clamp(0.0, 1.0);
            bytes.push((value * 255.0).round_ties_even() as u8);
        }
    }
    RgbaImage::from_raw(width as u32, height as u32, bytes)
        .ok_or("Invalid Ming Image RGBA buffer".into())
}

pub(super) fn trace(name: &str, data: &[f32], shape: &[usize]) -> Result<(), String> {
    trace_values(name, data, shape, "f32", f32::to_le_bytes)
}

pub(super) fn trace_enabled() -> bool {
    cfg!(feature = "parity-trace") && std::env::var_os("RMI_MING_TRACE_DIR").is_some()
}

pub(super) fn trace_u32(name: &str, data: &[u32], shape: &[usize]) -> Result<(), String> {
    trace_values(name, data, shape, "u32", u32::to_le_bytes)
}

fn trace_values<T: Copy>(
    name: &str,
    data: &[T],
    shape: &[usize],
    extension: &str,
    to_bytes: fn(T) -> [u8; 4],
) -> Result<(), String> {
    #[cfg(feature = "parity-trace")]
    if let Some(dir) = std::env::var_os("RMI_MING_TRACE_DIR") {
        use std::io::{BufWriter, Write};
        let path = Path::new(&dir);
        std::fs::create_dir_all(path).map_err(|e| e.to_string())?;
        let write_data = || -> std::io::Result<()> {
            let file = std::fs::File::create(path.join(format!("{name}.{extension}")))?;
            let mut out = BufWriter::new(file);
            for &value in data {
                out.write_all(&to_bytes(value))?;
            }
            out.flush()
        };
        write_data().map_err(|e| format!("Write Ming Image trace {name}: {e}"))?;
        let dims = shape.iter().map(usize::to_string).collect::<Vec<_>>();
        std::fs::write(path.join(format!("{name}.shape")), dims.join(" ") + "\n")
            .map_err(|e| e.to_string())?;
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, data, shape, extension, to_bytes);
    Ok(())
}
