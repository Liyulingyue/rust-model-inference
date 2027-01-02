//! CLI orchestration for Vidu-S3-VTuber.

use std::path::Path;
use std::sync::Arc;

use image::RgbImage;

use crate::app::CliOptions;
use crate::compute::ComputePolicy;
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::vidu_s3::media::{
    decode_image, decode_video, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES,
};
use crate::models::diffusion::vidu_s3::pipeline::{MAX_CHUNKS, MAX_REFERENCES};
use crate::models::diffusion::vidu_s3::{validate_prompt, Request, ViduS3Pipeline};

pub const FPS: usize = 24;
pub const DEFAULT_DURATION: f32 = 1.0;
pub const DEFAULT_SEED: u64 = 42;

#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub duration: f32,
    pub seed: u64,
}

pub fn validate_options(options: &CliOptions, server: bool) -> Result<Defaults, String> {
    options.validate_compute_flags()?;
    if options.compute_policy() == ComputePolicy::Vulkan {
        return Err(
            "Vidu-S3 currently supports --compute cpu and --compute auto; strict Vulkan is unavailable"
                .into(),
        );
    }
    for flag in &options.supplied_flags {
        let supported = matches!(
            flag.as_str(),
            "--model"
                | "--components"
                | "--width"
                | "--height"
                | "--duration"
                | "--seed"
                | "--threads"
                | "--compute"
                | "--gpu"
        ) || (!server
            && matches!(
                flag.as_str(),
                "--image"
                    | "--video"
                    | "--prompt"
                    | "--out"
                    | "--noise"
                    | "--reference"
                    | "--overwrite"
            ))
            || (server && flag == "--serve");
        if !supported {
            return Err(format!("Vidu-S3 does not support {flag}"));
        }
    }
    if server
        && (options.image.is_some()
            || options.video.is_some()
            || options.prompt.is_some()
            || options.out.is_some()
            || options.noise.is_some()
            || !options.references.is_empty()
            || options.overwrite)
    {
        return Err(
            "HTTP Vidu-S3 requests supply image, video, prompt, references and noise per request; those flags are CLI-only"
                .into(),
        );
    }
    if !server {
        if let Some(prompt) = options.prompt.as_deref() {
            validate_prompt(prompt)?;
        }
        if options.references.len() > MAX_REFERENCES {
            return Err("Vidu supports at most three reference images".into());
        }
    }
    if let (Some(width), Some(height)) = (options.width, options.height) {
        validate_dimensions(width, height)?;
    } else if let Some(width) = options.width {
        if width == 0 || !width.is_multiple_of(16) || width > 2048 {
            return Err("Vidu --width must be a multiple of 16 between 16 and 2048".into());
        }
    } else if let Some(height) = options.height {
        if height == 0 || !height.is_multiple_of(16) || height > 2048 {
            return Err("Vidu --height must be a multiple of 16 between 16 and 2048".into());
        }
    }
    let duration = options.duration_seconds.unwrap_or(DEFAULT_DURATION);
    validate_duration(duration)?;
    let seed = options.seed.unwrap_or(DEFAULT_SEED as i64);
    let seed = u64::try_from(seed).map_err(|_| "Vidu --seed must be non-negative")?;
    Ok(Defaults {
        width: options.width,
        height: options.height,
        duration,
        seed,
    })
}

pub fn validate_dimensions(width: usize, height: usize) -> Result<(), String> {
    if width == 0
        || height == 0
        || !width.is_multiple_of(16)
        || !height.is_multiple_of(16)
        || width > 2048
        || height > 2048
    {
        return Err("Vidu width and height must be multiples of 16 between 16 and 2048".into());
    }
    Ok(())
}

pub fn validate_duration(duration: f32) -> Result<usize, String> {
    if !duration.is_finite()
        || duration < 0.5
        || duration > (MAX_CHUNKS as f32) * 0.5
        || ((duration * 2.0) - (duration * 2.0).round()).abs() > 1e-5
    {
        return Err(format!(
            "Vidu duration must be a 0.5s step between 0.5 and {} seconds",
            (MAX_CHUNKS as f32) * 0.5
        ));
    }
    Ok((duration * 2.0).round() as usize)
}

pub fn run_cli(options: &CliOptions, threads: usize) -> Result<(), String> {
    let defaults = validate_options(options, false)?;
    let image_path = options
        .image
        .as_deref()
        .ok_or("Vidu-S3 requires --image first_frame")?;
    let prompt = options
        .prompt
        .as_deref()
        .filter(|prompt| !prompt.trim().is_empty())
        .ok_or("Vidu-S3 requires --prompt")?;
    validate_prompt(prompt)?;
    let out = options
        .out
        .as_deref()
        .ok_or("Vidu-S3 requires --out video.mp4")?;
    if out.extension().and_then(|value| value.to_str()) != Some("mp4") {
        return Err("Vidu --out must end in .mp4".into());
    }
    if !options.overwrite && out.exists() {
        return Err(format!("output already exists: {}", out.display()));
    }
    let first_frame = load_image(image_path)?;
    let width = defaults.width.unwrap_or(first_frame.width() as usize);
    let height = defaults.height.unwrap_or(first_frame.height() as usize);
    validate_dimensions(width, height)?;
    let chunks = validate_duration(defaults.duration)?;
    let context_video = match options.video.as_deref() {
        Some(path) => normalize_context_video(load_video(path, chunks * 3 * 4 + 1)?, chunks),
        None => Vec::new(),
    };
    let references = options
        .references
        .iter()
        .map(|path| load_image(path))
        .collect::<Result<Vec<_>, _>>()?;
    let noise = options
        .noise
        .as_deref()
        .map(|path| load_noise(path, chunks, height / 16, width / 16))
        .transpose()?;
    crate::models::diffusion::dreamx::media::require_ffmpeg()?;
    let policy = options.compute_policy();
    let _scope = policy.configure_cli()?;
    let pool = Arc::new(ComputePool::new(threads));
    let pipeline =
        ViduS3Pipeline::load(&options.model, options.components.as_deref(), policy, pool)?;
    let request = Request {
        prompt: prompt.to_owned(),
        first_frame,
        context_video,
        references,
        width,
        height,
        duration_seconds: defaults.duration,
        seed: defaults.seed,
        noise,
    };
    let mut info = None;
    super::video_generation::write_frames(out, options.overwrite, width, height, FPS, |writer| {
        let result = pipeline.generate(&request, |frames| {
            for frame in frames {
                writer.write_frame(frame)?;
            }
            Ok(())
        })?;
        info = Some(result);
        Ok(())
    })?;
    let info = info.ok_or("Vidu-S3 produced no video metadata")?;
    println!(
        "{}",
        serde_json::json!({
            "path": out,
            "width": info.width,
            "height": info.height,
            "frames": info.frames,
            "fps": info.fps,
        })
    );
    Ok(())
}

pub fn load_image(path: &Path) -> Result<RgbImage, String> {
    let bytes = read_limited(path, MAX_IMAGE_BYTES, "image")?;
    decode_image(&bytes)
}

pub fn load_video(path: &Path, max_frames: usize) -> Result<Vec<RgbImage>, String> {
    let bytes = read_limited(path, MAX_VIDEO_BYTES, "context video")?;
    decode_video(&bytes, max_frames)
}

pub fn normalize_context_video(mut frames: Vec<RgbImage>, chunks: usize) -> Vec<RgbImage> {
    let needed = chunks * 12;
    if frames.len() > needed {
        frames.remove(0);
    }
    frames.truncate(needed);
    frames
}

pub fn load_noise(
    path: &Path,
    chunks: usize,
    latent_height: usize,
    latent_width: usize,
) -> Result<Vec<f32>, String> {
    let expected = chunks
        .checked_mul(3)
        .and_then(|value| value.checked_mul(latent_height))
        .and_then(|value| value.checked_mul(latent_width))
        .and_then(|value| value.checked_mul(48))
        .ok_or("Vidu noise size overflow")?;
    let bytes = read_limited(
        path,
        expected.checked_mul(4).ok_or("Vidu noise size overflow")?,
        "noise",
    )?;
    if bytes.len() != expected * 4 {
        return Err(format!(
            "Vidu noise must contain exactly {} bytes",
            expected * 4
        ));
    }
    let values = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    if values.iter().any(|value| !value.is_finite()) {
        return Err("Vidu noise contains NaN or infinity".into());
    }
    Ok(values)
}

pub fn load_pipeline(options: &CliOptions, threads: usize) -> Result<ViduS3Pipeline, String> {
    let policy = options.compute_policy();
    let pool = Arc::new(ComputePool::new(threads));
    ViduS3Pipeline::load(&options.model, options.components.as_deref(), policy, pool)
}

fn read_limited(path: &Path, limit: usize, what: &str) -> Result<Vec<u8>, String> {
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("Read Vidu {what} {}: {error}", path.display()))?;
    if metadata.len() > limit as u64 {
        return Err(format!(
            "Vidu {what} {} exceeds {} bytes",
            path.display(),
            limit
        ));
    }
    std::fs::read(path).map_err(|error| format!("Read Vidu {what} {}: {error}", path.display()))
}
