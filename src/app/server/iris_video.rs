//! Iris video generation transport.
use crate::app::iris_video::{encode_iris, iris_image, load_iris, IrisInput};
use crate::models::diffusion::abot_world_iris;
use axum::response::{sse::Event, IntoResponse, Response, Sse};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::ImageEncoder;
use std::convert::Infallible;
use tokio_stream::wrappers::ReceiverStream;

use super::video_generation::error;
use super::{compute_task, AppState, Backend};
use crate::{app::CliOptions, core::tensor::TensorSource};
use axum::{
    extract::State,
    http::{header, StatusCode},
    Json,
};
use std::sync::Arc;

pub(super) struct IrisBackend(abot_world_iris::Engine);

pub(super) fn build_iris(
    cli: &CliOptions,
    source: Arc<dyn TensorSource>,
) -> Result<IrisBackend, String> {
    crate::app::iris_video::validate_iris_flags(cli, true)?;
    crate::models::diffusion::dreamx::media::require_ffmpeg()?;
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = crate::app::resolve_thread_count(cli.threads, available);
    Ok(IrisBackend(load_iris(cli, source, threads)?))
}

fn inline_image(value: &str) -> Result<image::RgbImage, String> {
    let (kind, encoded) = value
        .split_once(',')
        .ok_or("Expected an inline image data URL")?;
    if !matches!(
        kind,
        "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
    ) {
        return Err("Expected an inline PNG, JPEG or WebP data URL".into());
    }
    if encoded.len() > (8usize * 1024 * 1024).div_ceil(3) * 4 {
        return Err("Iris image exceeds 8 MiB".into());
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "Invalid base64 image")?;
    iris_image(&bytes)
}

pub(super) async fn generate_iris(
    State(state): State<AppState>,
    Json(request): Json<IrisInput>,
) -> Result<Response, ApiError> {
    if !matches!(state.model.as_ref(), Backend::Iris(_)) {
        return Err(error(
            StatusCode::NOT_FOUND,
            "Iris video generation unavailable",
        ));
    }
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
    let stream = request.stream;
    let policy = state.compute;
    let (input, permit) = compute_task(policy, move || {
        request.prepare(inline_image).map(|input| (input, permit))
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(|e| error(StatusCode::BAD_REQUEST, e))?;
    let model = state.model.clone();
    if stream {
        let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(2);
        compute_task(policy, move || {
            let _permit = permit;
            let Backend::Iris(backend) = model.as_ref() else {
                unreachable!()
            };
            let mut index = 0;
            let result = backend.0.generate(input.request(None), policy, |frame| {
                if sender.is_closed() {
                    return Err("Video stream closed".into());
                }
                let mut png = Vec::new();
                image::codecs::png::PngEncoder::new(&mut png)
                    .write_image(
                        frame.as_raw(),
                        frame.width(),
                        frame.height(),
                        image::ExtendedColorType::Rgb8,
                    )
                    .map_err(|e| e.to_string())?;
                let data = serde_json::json!({"index": index, "png": STANDARD.encode(png)});
                sender
                    .blocking_send(Ok(Event::default().event("frame").data(data.to_string())))
                    .map_err(|_| "Video stream closed")?;
                index += 1;
                Ok(())
            });
            let event = match result {
                Ok(()) => Event::default().event("done").data(
                    serde_json::json!({"frames": index, "fps": input.options.fps}).to_string(),
                ),
                Err(_) if sender.is_closed() => return,
                Err(e) => {
                    log::warn!("Iris video stream: {e}");
                    Event::default()
                        .event("error")
                        .data("Video generation failed")
                }
            };
            let _ = sender.blocking_send(Ok(event));
        });
        return Ok(Sse::new(ReceiverStream::new(receiver))
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response());
    }
    let bytes = compute_task(policy, move || {
        let _permit = permit;
        let Backend::Iris(backend) = model.as_ref() else {
            unreachable!()
        };
        encode_iris(&backend.0, &input, policy)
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
    )
        .into_response())
}

type ApiError = (StatusCode, Json<serde_json::Value>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_accepts_only_inline_media_and_rejects_unknown_fields() {
        assert!(inline_image("/etc/passwd").is_err());
        assert!(inline_image("https://example.com/image.png").is_err());
        assert!(inline_image("data:image/png;base64,broken").is_err());
        assert!(serde_json::from_str::<IrisInput>(
            r#"{"prompt":"scene","first_frame":"img","step":1}"#
        )
        .is_err());
        let input = serde_json::from_str::<IrisInput>(
            r#"{"prompt":"scene","first_frame":"img","references":{"floor":"image"}}"#,
        )
        .unwrap();
        assert!(input.prepare(|_| Ok(image::RgbImage::new(32, 32))).is_err());
    }
}
