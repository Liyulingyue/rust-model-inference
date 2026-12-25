//! Prompt-free image super-resolution exposed only on the image-upscale backend.
use super::api::CancellationGuard;
use super::{compute_task, encoding::decode_data_url, AppState, Backend};
use crate::app::image_upscale::decode_http;
use crate::models::diffusion::kandinsky_imagesr::Options;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use image::ImageEncoder;
use serde::Deserialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    image: String,
    #[serde(default)]
    options: Options,
}

pub(super) async fn upscale(
    State(state): State<AppState>,
    body: Result<Json<Request>, JsonRejection>,
) -> Result<Response, (StatusCode, String)> {
    let Json(req) = body.map_err(|e| (e.status(), e.body_text()))?;
    let bad_request = |e| (StatusCode::BAD_REQUEST, e);
    let internal = |e| (StatusCode::INTERNAL_SERVER_ERROR, e);
    req.options.validate().map_err(bad_request)?;
    let Backend::ImageUpscale(model) = state.model.as_ref() else {
        return Err((
            StatusCode::NOT_FOUND,
            "Image super-resolution backend required".into(),
        ));
    };
    let model = model.clone();
    let permit = state.generation_slot.try_acquire_owned().map_err(|_| {
        (
            StatusCode::TOO_MANY_REQUESTS,
            "Image super-resolution is busy".into(),
        )
    })?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancellation_guard = CancellationGuard::new(cancelled.clone());
    let worker_cancelled = cancelled.clone();
    let png = compute_task(state.compute, move || {
        let _permit = permit;
        let payload = decode_data_url(&req.image).map_err(bad_request)?;
        let image = decode_http(&payload.bytes, req.options).map_err(bad_request)?;
        let rgb = model
            .upscale_with_cancel(&image, req.options, &|| {
                worker_cancelled.load(Ordering::Relaxed)
            })
            .map_err(internal)?;
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                &rgb.bytes,
                rgb.width,
                rgb.height,
                image::ColorType::Rgb8.into(),
            )
            .map_err(|e| internal(e.to_string()))?;
        Ok(png)
    })
    .await
    .map_err(|e| internal(e.to_string()))??;
    cancellation_guard.disarm();
    Ok(([(header::CONTENT_TYPE, "image/png")], png).into_response())
}
