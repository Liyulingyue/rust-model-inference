//! End-to-end Vidu-S3-VTuber streaming avatar generation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use image::RgbImage;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::compute::ComputePolicy;
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::dreamx::lightvae::SCHEME3_DIMS;
use crate::models::diffusion::dreamx::video_vae::{
    StreamingLightVaeDecoder, VideoLatent, Wan22Vae,
};
use crate::models::motubrain2::TextEncoder;

use super::audio::FixedAudioEmbedding;
use super::media::{reference_dimensions, resize_bicubic, FPS};
use super::model::{
    DitRequest, ReferenceLatent, ViduDitModel, BODY_FRAMES, SINK_CHUNKS, VIDEO_CHANNELS,
};
use super::source::{open_lightvae_source, open_vae_source, QuantizedSafetensors};

pub const MAX_CHUNKS: usize = 20;
pub const MAX_PROMPT_BYTES: usize = 64 * 1024;
pub const MAX_REFERENCES: usize = 3;
const SIGMAS: [f32; 4] = [1.0, 0.953125, 0.75, 0.0];
const STEPS: [usize; 3] = [3, 2, 1];

#[derive(Debug)]
pub struct Request {
    pub prompt: String,
    pub first_frame: RgbImage,
    pub context_video: Vec<RgbImage>,
    pub references: Vec<RgbImage>,
    pub width: usize,
    pub height: usize,
    pub duration_seconds: f32,
    pub seed: u64,
    pub noise: Option<Vec<f32>>,
}

pub struct OutputInfo {
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub frames: usize,
}

pub struct ViduS3Pipeline {
    dit: ViduDitModel,
    text: TextEncoder,
    vae: Wan22Vae,
    light_vae: Mutex<StreamingLightVaeDecoder>,
    audio: FixedAudioEmbedding,
    prompt_cache: Mutex<HashMap<String, Arc<Vec<f32>>>>,
}

impl ViduS3Pipeline {
    pub fn load(
        model_dir: &Path,
        tokenizer_dir: Option<&Path>,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        policy.check_build()?;
        if !super::matches_directory(model_dir) {
            return Err(format!(
                "Vidu-S3 model directory {} must contain dit_int8.json with ViduS3AvatarDiTPruned",
                model_dir.display()
            ));
        }
        if policy == ComputePolicy::Vulkan {
            return Err(
                "Vidu-S3 currently supports --compute cpu and --compute auto; strict Vulkan is unavailable"
                    .into(),
            );
        }
        let tokenizer_dir = tokenizer_dir
            .map(Path::to_path_buf)
            .or_else(|| default_tokenizer_dir(model_dir))
            .ok_or_else(|| {
                "Vidu-S3 needs the google/t5gemma-9b-9b-prefixlm-it tokenizer directory; pass --components <dir>"
                    .to_string()
            })?;
        let config = tokenizer_dir.join("config.json");
        let tokenizer = tokenizer_dir.join("tokenizer.json");
        for path in [&config, &tokenizer] {
            if !path.is_file() {
                return Err(format!(
                    "Missing Vidu-S3 tokenizer file: {}",
                    path.display()
                ));
            }
        }
        let text_source = QuantizedSafetensors::open(&model_dir.join("text_encoder.safetensors"))?;
        let text = TextEncoder::from_source(
            Box::new(text_source),
            &config,
            &tokenizer,
            pool.clone(),
            policy,
            Some(256),
        )?;
        let dit_source = QuantizedSafetensors::open(&model_dir.join("dit_int8.safetensors"))?;
        let dit = ViduDitModel::load(Box::new(dit_source), policy, pool.clone())?;
        let vae_source: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(open_vae_source(&model_dir.join("vae.safetensors"))?);
        let vae = Wan22Vae::load(vae_source, pool.clone())?;
        let light_source: Arc<dyn crate::core::tensor::TensorSource> = Arc::new(
            open_lightvae_source(&model_dir.join("lightvae_decoder.safetensors"))?,
        );
        let light_vae = StreamingLightVaeDecoder::load(light_source, pool, SCHEME3_DIMS)?;
        let audio = FixedAudioEmbedding::load(&model_dir.join("audio_embedding.safetensors"))?;
        audio.validate()?;
        Ok(Self {
            dit,
            text,
            vae,
            light_vae: Mutex::new(light_vae),
            audio,
            prompt_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn generate(
        &self,
        request: &Request,
        mut emit: impl FnMut(&[RgbImage]) -> Result<(), String>,
    ) -> Result<OutputInfo, String> {
        validate_request(request)?;
        let chunks = (request.duration_seconds * 2.0).round() as usize;
        let width = request.width;
        let height = request.height;
        let caption = self.caption(&request.prompt)?;
        let references = self.encode_references(request, width, height)?;
        let head_frame = resize_bicubic(&request.first_frame, width as u32, height as u32)?;
        let head_latent = self
            .vae
            .encode_frames_diffusers(std::slice::from_ref(&head_frame))?;
        let noise = request
            .noise
            .clone()
            .unwrap_or_else(|| generated_noise(chunks, height, width, request.seed));
        let mut history = Vec::new();
        self.dit.forward(
            &mut history,
            &DitRequest {
                video: head_latent.as_slice(),
                caption: &caption,
                audio: self.audio.chunk(0),
                references: &references,
                context: None,
                frames: 1,
                height: height / 16,
                width: width / 16,
                step: 0,
                write: true,
            },
        )?;
        let mut light = self
            .light_vae
            .lock()
            .map_err(|_| "Vidu LightVAE lock poisoned".to_string())?;
        light.reset();
        let mut frames = 0usize;
        let mut last_frame = Some(head_frame);
        for chunk_id in 1..=chunks {
            let latent_height = height / 16;
            let latent_width = width / 16;
            let context = if request.context_video.is_empty() {
                None
            } else {
                Some(self.encode_context_chunk(
                    last_frame.as_ref().expect("head frame is always present"),
                    &request.context_video,
                    chunk_id,
                    width,
                    height,
                )?)
            };
            let mut video =
                noise_chunk_to_video(&noise, chunk_id - 1, latent_height, latent_width)?;
            let clean_sink = chunk_id < SINK_CHUNKS;
            for progress in 0..3 {
                let write = progress == 2 && !clean_sink;
                let velocity = self.dit.forward(
                    &mut history,
                    &DitRequest {
                        video: &video,
                        caption: &caption,
                        audio: self.audio.chunk(chunk_id),
                        references: &references,
                        context: context.as_deref(),
                        frames: BODY_FRAMES,
                        height: latent_height,
                        width: latent_width,
                        step: STEPS[progress],
                        write,
                    },
                )?;
                let coefficient = SIGMAS[progress + 1] - SIGMAS[progress];
                for (value, velocity) in video.iter_mut().zip(&velocity) {
                    *value += velocity * coefficient;
                }
            }
            if clean_sink {
                self.dit.forward(
                    &mut history,
                    &DitRequest {
                        video: &video,
                        caption: &caption,
                        audio: self.audio.chunk(chunk_id),
                        references: &references,
                        context: context.as_deref(),
                        frames: BODY_FRAMES,
                        height: latent_height,
                        width: latent_width,
                        step: 0,
                        write: true,
                    },
                )?;
            }
            if chunk_id == 1 {
                let first = light.decode_chunk(&head_latent)?;
                emit(&first)?;
                frames += first.len();
            }
            let body = VideoLatent::new(
                video,
                [VIDEO_CHANNELS, BODY_FRAMES, latent_height, latent_width],
            )?;
            let decoded = light.decode_chunk(&body)?;
            if let Some(frame) = decoded.last() {
                last_frame = Some(frame.clone());
            }
            emit(&decoded)?;
            frames += decoded.len();
        }
        Ok(OutputInfo {
            width,
            height,
            fps: FPS,
            frames,
        })
    }

    fn caption(&self, prompt: &str) -> Result<Arc<Vec<f32>>, String> {
        let mut cache = self
            .prompt_cache
            .lock()
            .map_err(|_| "Vidu prompt cache lock poisoned".to_string())?;
        if let Some(caption) = cache.get(prompt) {
            return Ok(caption.clone());
        }
        let (_, rows) = self.text.encode(prompt)?;
        let mut caption = Vec::with_capacity(rows.len() * rows[0].len());
        for row in rows {
            caption.extend_from_slice(&row);
        }
        if caption.is_empty() {
            return Err("Vidu prompt produced no caption tokens".into());
        }
        let caption = Arc::new(caption);
        if cache.len() >= 8 {
            cache.clear();
        }
        cache.insert(prompt.to_owned(), caption.clone());
        Ok(caption)
    }

    fn encode_references(
        &self,
        request: &Request,
        width: usize,
        height: usize,
    ) -> Result<Vec<ReferenceLatent>, String> {
        let mut latents = Vec::with_capacity(request.references.len());
        for image in &request.references {
            let (reference_width, reference_height) =
                reference_dimensions(image.width(), image.height(), width as u32, height as u32)?;
            let resized = resize_bicubic(image, reference_width, reference_height)?;
            let latent = self.vae.encode_frames_diffusers(&[resized])?;
            let [_, _, latent_height, latent_width] = latent.shape();
            latents.push(ReferenceLatent {
                values: latent.into_values(),
                height: latent_height,
                width: latent_width,
            });
        }
        Ok(latents)
    }

    fn encode_context_chunk(
        &self,
        anchor: &RgbImage,
        context_video: &[RgbImage],
        chunk_id: usize,
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, String> {
        let count = BODY_FRAMES * 4;
        let start = (chunk_id - 1) * count;
        let mut frames = Vec::with_capacity(count + 1);
        frames.push(resize_bicubic(anchor, width as u32, height as u32)?);
        for offset in 0..count {
            frames.push(
                context_video
                    .get(start + offset)
                    .map(|frame| resize_bicubic(frame, width as u32, height as u32))
                    .transpose()?
                    .unwrap_or_else(|| RgbImage::new(width as u32, height as u32)),
            );
        }
        let latent = self.vae.encode_frames_diffusers(&frames)?;
        slice_latent(&latent, 1, BODY_FRAMES)
    }
}

pub fn default_tokenizer_dir(model_dir: &Path) -> Option<PathBuf> {
    let mut candidates = vec![model_dir.to_path_buf(), model_dir.join("tokenizer")];
    if let Some(parent) = model_dir.parent() {
        candidates.push(parent.join("t5gemma-9b-9b-prefixlm-it"));
        candidates.push(parent.join("google--t5gemma-9b-9b-prefixlm-it"));
    }
    candidates
        .into_iter()
        .find(|path| path.join("config.json").is_file() && path.join("tokenizer.json").is_file())
}

fn validate_request(request: &Request) -> Result<(), String> {
    if request.width == 0
        || request.height == 0
        || !request.width.is_multiple_of(16)
        || !request.height.is_multiple_of(16)
        || request.width > 2048
        || request.height > 2048
    {
        return Err("Vidu width and height must be multiples of 16 between 16 and 2048".into());
    }
    validate_prompt(&request.prompt)?;
    if request.references.len() > MAX_REFERENCES {
        return Err("Vidu supports at most three reference images".into());
    }
    if !request.duration_seconds.is_finite()
        || request.duration_seconds < 0.5
        || request.duration_seconds > (MAX_CHUNKS as f32) * 0.5
        || ((request.duration_seconds * 2.0) - (request.duration_seconds * 2.0).round()).abs()
            > 1e-5
    {
        return Err(format!(
            "Vidu duration must be a 0.5s step between 0.5 and {} seconds",
            (MAX_CHUNKS as f32) * 0.5
        ));
    }
    if request.first_frame.width() == 0 || request.first_frame.height() == 0 {
        return Err("Vidu first frame is empty".into());
    }
    if request.context_video.iter().any(|frame| {
        frame.width() != request.context_video[0].width()
            || frame.height() != request.context_video[0].height()
    }) {
        return Err("Vidu context video frames must share dimensions".into());
    }
    if let Some(noise) = &request.noise {
        let chunks = (request.duration_seconds * 2.0).round() as usize;
        let expected = chunks
            .checked_mul(BODY_FRAMES)
            .and_then(|value| value.checked_mul(request.height / 16))
            .and_then(|value| value.checked_mul(request.width / 16))
            .and_then(|value| value.checked_mul(VIDEO_CHANNELS))
            .ok_or("Vidu noise size overflow")?;
        if noise.len() != expected || noise.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "Vidu noise must contain {expected} finite f32 values in [chunk, frame, y, x, channel] order"
            ));
        }
    }
    Ok(())
}

pub fn validate_prompt(prompt: &str) -> Result<(), String> {
    if prompt.trim().is_empty() {
        return Err("Vidu prompt must not be empty".into());
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err("Vidu prompt exceeds 64 KiB".into());
    }
    Ok(())
}

fn generated_noise(chunks: usize, height: usize, width: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut output = Vec::with_capacity(chunks * BODY_FRAMES * height * width * VIDEO_CHANNELS);
    while output.len() < chunks * BODY_FRAMES * height * width * VIDEO_CHANNELS {
        let first = rng.gen::<f64>().max(f64::MIN_POSITIVE);
        let second = rng.gen::<f64>();
        let radius = (-2.0 * first.ln()).sqrt();
        let angle = std::f64::consts::TAU * second;
        output.push((radius * angle.cos()) as f32);
        output.push((radius * angle.sin()) as f32);
    }
    output
}

fn noise_chunk_to_video(
    noise: &[f32],
    chunk: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let plane = height * width;
    let chunk_stride = BODY_FRAMES * plane * VIDEO_CHANNELS;
    let start = chunk
        .checked_mul(chunk_stride)
        .ok_or("Vidu noise chunk overflow")?;
    let chunk_values = noise
        .get(start..start + chunk_stride)
        .ok_or("Vidu noise does not cover every body chunk")?;
    let mut output = vec![0.0f32; VIDEO_CHANNELS * BODY_FRAMES * plane];
    for frame in 0..BODY_FRAMES {
        for pixel in 0..plane {
            let source = (frame * plane + pixel) * VIDEO_CHANNELS;
            for channel in 0..VIDEO_CHANNELS {
                output[(channel * BODY_FRAMES + frame) * plane + pixel] =
                    chunk_values[source + channel];
            }
        }
    }
    Ok(output)
}

fn slice_latent(latent: &VideoLatent, start: usize, frames: usize) -> Result<Vec<f32>, String> {
    let [channels, depth, height, width] = latent.shape();
    if channels != VIDEO_CHANNELS || start + frames > depth {
        return Err("Vidu context latent slice is out of range".into());
    }
    let plane = height * width;
    let source = latent.as_slice();
    let mut output = vec![0.0f32; channels * frames * plane];
    for channel in 0..channels {
        let source_start = (channel * depth + start) * plane;
        let target_start = channel * frames * plane;
        output[target_start..target_start + frames * plane]
            .copy_from_slice(&source[source_start..source_start + frames * plane]);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn noise_file_order_becomes_channel_major_video() {
        let height = 1;
        let width = 2;
        let mut noise = vec![0.0f32; BODY_FRAMES * height * width * VIDEO_CHANNELS];
        for (index, value) in noise.iter_mut().enumerate() {
            *value = index as f32;
        }
        let video = noise_chunk_to_video(&noise, 0, height, width).unwrap();
        assert_eq!(video[0], 0.0);
        assert_eq!(video[1], 48.0);
        assert_eq!(video[BODY_FRAMES * width], 1.0);
    }

    #[test]
    fn validates_duration_and_reference_limits() {
        let request = Request {
            prompt: "hello".into(),
            first_frame: RgbImage::from_pixel(16, 16, Rgb([0, 0, 0])),
            context_video: Vec::new(),
            references: Vec::new(),
            width: 16,
            height: 16,
            duration_seconds: 0.75,
            seed: 0,
            noise: None,
        };
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn validates_prompt_before_loading_or_generating() {
        assert!(validate_prompt("hello").is_ok());
        assert!(validate_prompt(" \n\t ").is_err());
        assert!(validate_prompt(&"x".repeat(MAX_PROMPT_BYTES + 1)).is_err());
    }

    #[test]
    #[ignore = "requires RMI_VIDU_MODEL_DIR and the LightVAE checkpoint"]
    fn real_weight_streaming_lightvae_writes_trace() {
        let directory = std::env::var_os("RMI_VIDU_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set RMI_VIDU_MODEL_DIR");
        let output_path = std::env::var_os("RMI_VIDU_LIGHTVAE_OUT")
            .map(PathBuf::from)
            .expect("set RMI_VIDU_LIGHTVAE_OUT");
        let source: Arc<dyn crate::core::tensor::TensorSource> = Arc::new(
            open_lightvae_source(&directory.join("lightvae_decoder.safetensors")).unwrap(),
        );
        let mut decoder =
            StreamingLightVaeDecoder::load(source, Arc::new(ComputePool::new(8)), SCHEME3_DIMS)
                .unwrap();
        let fixed = |depth: usize| {
            let values = (0..48 * depth * 2 * 2)
                .map(|index| ((index * 19 % 101) as f32 - 50.0) / 50.0)
                .collect();
            VideoLatent::new(values, [48, depth, 2, 2]).unwrap()
        };
        let mut output = Vec::new();
        for frame in decoder
            .decode_chunk(&fixed(1))
            .unwrap()
            .into_iter()
            .chain(decoder.decode_chunk(&fixed(3)).unwrap())
        {
            output.extend_from_slice(frame.as_raw());
        }
        std::fs::write(output_path, output).unwrap();
    }

    #[test]
    #[ignore = "requires RMI_VIDU_MODEL_DIR and the Wan2.2 VAE checkpoint"]
    fn real_weight_vae_encoder_writes_trace() {
        let directory = std::env::var_os("RMI_VIDU_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set RMI_VIDU_MODEL_DIR");
        let output_path = std::env::var_os("RMI_VIDU_VAE_OUT")
            .map(PathBuf::from)
            .expect("set RMI_VIDU_VAE_OUT");
        let source: Arc<dyn crate::core::tensor::TensorSource> =
            Arc::new(open_vae_source(&directory.join("vae.safetensors")).unwrap());
        let vae = Wan22Vae::load(source, Arc::new(ComputePool::new(8))).unwrap();
        let frames = (0..13)
            .map(|frame| {
                RgbImage::from_fn(16, 16, |x, y| {
                    Rgb([
                        ((x * 13 + y * 7 + frame * 11) % 256) as u8,
                        ((x * 5 + y * 17 + frame * 3) % 256) as u8,
                        ((x * 23 + y * 2 + frame * 19) % 256) as u8,
                    ])
                })
            })
            .collect::<Vec<_>>();
        let latent = vae.encode_frames_diffusers(&frames).unwrap();
        let mut output = Vec::with_capacity(latent.as_slice().len() * 4);
        for value in latent.as_slice() {
            output.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(output_path, output).unwrap();
    }
}
