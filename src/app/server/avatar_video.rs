//! HTTP transport for avatar video generation.

use std::sync::Arc;

use axum::{
    extract::State,
    http::{header, StatusCode},
    Json,
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::RgbImage;
use serde::Deserialize;

use crate::app::vidu_s3::{
    normalize_context_video, validate_dimensions, validate_duration, Defaults, FPS,
};
use crate::app::CliOptions;
use crate::models::diffusion::vidu_s3::media::{
    decode_image, decode_video, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES,
};
use crate::models::diffusion::vidu_s3::pipeline::MAX_REFERENCES;
use crate::models::diffusion::vidu_s3::{validate_prompt, Request, ViduS3Pipeline};

use super::video_generation::error;
use super::{compute_task, AppState, Backend};

pub(super) const MAX_JSON_BYTES: usize = 192 * 1024 * 1024;

pub(super) struct AvatarVideoBackend {
    pub(super) pipeline: Arc<ViduS3Pipeline>,
    pub(super) defaults: Defaults,
}

pub(super) fn build(cli: &CliOptions, threads: usize) -> Result<AvatarVideoBackend, String> {
    let defaults = crate::app::vidu_s3::validate_options(cli, true)?;
    crate::models::diffusion::dreamx::media::require_ffmpeg()?;
    Ok(AvatarVideoBackend {
        pipeline: Arc::new(crate::app::vidu_s3::load_pipeline(cli, threads)?),
        defaults,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ApiRequest {
    prompt: String,
    image: String,
    #[serde(default)]
    video: Option<String>,
    #[serde(default)]
    references: Vec<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    width: Option<usize>,
    #[serde(default)]
    height: Option<usize>,
    #[serde(default)]
    duration: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    noise: Option<String>,
}

type ApiError = (StatusCode, Json<serde_json::Value>);

pub(super) async fn generate(
    State(state): State<AppState>,
    Json(request): Json<ApiRequest>,
) -> Result<([(header::HeaderName, &'static str); 2], Vec<u8>), ApiError> {
    let Backend::Vidu(backend) = state.model.as_ref() else {
        return Err(error(StatusCode::NOT_FOUND, "Vidu-S3 unavailable"));
    };
    if request
        .model
        .as_deref()
        .is_some_and(|model| model != state.model_name)
    {
        return Err(error(StatusCode::BAD_REQUEST, "Unknown model"));
    }
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "Video generation is busy"))?;
    let defaults = backend.defaults;
    let policy = state.compute;
    let prepared = compute_task(policy, move || {
        prepare(request, defaults).map(|request| (request, permit))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    let (request, permit) = prepared;
    let model = state.model.clone();
    let bytes = compute_task(policy, move || {
        let _permit = permit;
        let Backend::Vidu(backend) = model.as_ref() else {
            unreachable!()
        };
        encode(&backend.pipeline, &request)
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok((
        [
            (header::CONTENT_TYPE, "video/mp4"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        bytes,
    ))
}

fn prepare(request: ApiRequest, defaults: Defaults) -> Result<Request, String> {
    validate_prompt(&request.prompt)?;
    if request.references.len() > MAX_REFERENCES {
        return Err("Vidu supports at most three reference images".into());
    }
    let first_frame = inline_image(&request.image)?;
    let width = request
        .width
        .or(defaults.width)
        .unwrap_or(first_frame.width() as usize);
    let height = request
        .height
        .or(defaults.height)
        .unwrap_or(first_frame.height() as usize);
    validate_dimensions(width, height)?;
    let duration = request.duration.unwrap_or(defaults.duration);
    let chunks = validate_duration(duration)?;
    let context_video = request
        .video
        .as_deref()
        .map(|value| {
            inline_video(value, chunks * 12 + 1)
                .map(|frames| normalize_context_video(frames, chunks))
        })
        .transpose()?
        .unwrap_or_default();
    let references = request
        .references
        .iter()
        .map(|value| inline_image(value))
        .collect::<Result<Vec<_>, _>>()?;
    let noise = request
        .noise
        .as_deref()
        .map(|value| inline_noise(value, chunks, height / 16, width / 16))
        .transpose()?;
    Ok(Request {
        prompt: request.prompt,
        first_frame,
        context_video,
        references,
        width,
        height,
        duration_seconds: duration,
        seed: request.seed.unwrap_or(defaults.seed),
        noise,
    })
}

fn encode(pipeline: &ViduS3Pipeline, request: &Request) -> Result<Vec<u8>, String> {
    let directory = crate::app::video_generation::private_directory(&std::env::temp_dir())?;
    let path = directory.0.join("video.mp4");
    let mut info = None;
    crate::app::video_generation::write_frames(
        &path,
        false,
        request.width,
        request.height,
        FPS,
        |writer| {
            let result = pipeline.generate(request, |frames| {
                for frame in frames {
                    writer.write_frame(frame)?;
                }
                Ok(())
            })?;
            info = Some(result);
            Ok(())
        },
    )?;
    let _ = info.ok_or("Vidu-S3 produced no output metadata")?;
    let metadata = std::fs::metadata(&path).map_err(|error| error.to_string())?;
    if metadata.len() > 512 * 1024 * 1024 {
        return Err("Vidu encoded video exceeds 512 MiB".into());
    }
    std::fs::read(&path).map_err(|error| error.to_string())
}

fn inline_image(value: &str) -> Result<RgbImage, String> {
    let bytes = decode_data_url(value, "data:image/", MAX_IMAGE_BYTES)?;
    decode_image(&bytes)
}

fn inline_video(value: &str, max_frames: usize) -> Result<Vec<RgbImage>, String> {
    let bytes = decode_data_url(value, "data:video/", MAX_VIDEO_BYTES)?;
    decode_video(&bytes, max_frames)
}

fn inline_noise(
    value: &str,
    chunks: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let expected = chunks
        .checked_mul(3)
        .and_then(|value| value.checked_mul(height))
        .and_then(|value| value.checked_mul(width))
        .and_then(|value| value.checked_mul(48))
        .ok_or("Vidu noise size overflow")?;
    let limit = expected.checked_mul(4).ok_or("Vidu noise size overflow")?;
    let (header, encoded) = value
        .split_once(',')
        .ok_or("Expected an inline noise data URL")?;
    if !header.ends_with(";base64")
        || !(header.starts_with("data:application/octet-stream")
            || header.starts_with("data:application/f32"))
    {
        return Err(
            "Vidu noise must be a base64 application/octet-stream or application/f32 data URL"
                .into(),
        );
    }
    if encoded.len() > limit.div_ceil(3) * 4 {
        return Err(format!("Vidu noise must contain exactly {limit} bytes"));
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "Invalid base64 Vidu noise")?;
    if bytes.len() != limit {
        return Err(format!("Vidu noise must contain exactly {limit} bytes"));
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

fn decode_data_url(value: &str, prefix: &str, limit: usize) -> Result<Vec<u8>, String> {
    let (header, encoded) = value
        .split_once(',')
        .ok_or("Expected an inline base64 data URL")?;
    if !header.starts_with(prefix) || !header.ends_with(";base64") {
        return Err(format!("Expected a base64 {prefix}... data URL"));
    }
    if encoded.len() > limit.div_ceil(3) * 4 {
        return Err(format!("Inline Vidu media exceeds {limit} bytes"));
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "Invalid base64 Vidu media")?;
    if bytes.is_empty() || bytes.len() > limit {
        return Err(format!("Inline Vidu media must be 1..={limit} bytes"));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::vidu_s3::{DEFAULT_DURATION, DEFAULT_SEED};

    #[test]
    fn defaults_are_used_when_request_omits_them() {
        let defaults = Defaults {
            width: Some(16),
            height: Some(16),
            duration: DEFAULT_DURATION,
            seed: DEFAULT_SEED,
        };
        assert_eq!(defaults.seed, 42);
    }

    #[test]
    fn rejects_non_data_urls() {
        assert!(inline_image("not-an-image").is_err());
        assert!(inline_noise("abc", 1, 1, 1).is_err());
    }

    #[test]
    fn validates_prompt_and_reference_count_before_decoding() {
        let defaults = Defaults {
            width: Some(16),
            height: Some(16),
            duration: DEFAULT_DURATION,
            seed: DEFAULT_SEED,
        };
        let request = ApiRequest {
            prompt: " \n ".into(),
            image: "not-an-image".into(),
            video: None,
            references: Vec::new(),
            model: None,
            width: None,
            height: None,
            duration: None,
            seed: None,
            noise: None,
        };
        assert!(prepare(request, defaults).unwrap_err().contains("prompt"));

        let request = ApiRequest {
            prompt: "hello".into(),
            image: "not-an-image".into(),
            video: None,
            references: vec!["x".into(); MAX_REFERENCES + 1],
            model: None,
            width: None,
            height: None,
            duration: None,
            seed: None,
            noise: None,
        };
        assert!(prepare(request, defaults)
            .unwrap_err()
            .contains("three reference"));
    }
}
