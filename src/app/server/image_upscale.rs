//! Prompt-free image super-resolution exposed only on the image-upscale backend.
use super::{compute_task, encoding::decode_data_url, AppState, Backend};
use crate::app::image_upscale::decode;
use crate::models::diffusion::kandinsky_imagesr::{Options, OutputLimits};
use axum::{
    extract::{rejection::JsonRejection, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use image::ImageEncoder;
use serde::Deserialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// How long one render may take before the request gives up.
///
/// A render is minutes to hours of work (the validation record has a 314×226
/// image at 403 s), so the endpoint has to say when it stops waiting. The
/// render itself cannot be killed -- it runs on a blocking thread -- so the
/// timeout asks it to stop: the cancel flag is checked between the tiles.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

/// The timeout the deployment wants, if it wants another one.
fn request_timeout() -> Duration {
    std::env::var("RMI_UPSCALE_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.parse().ok())
        .map(Duration::from_secs)
        .unwrap_or(REQUEST_TIMEOUT)
}

/// Sets the cancel flag when the handler goes away.
///
/// The handler returns when the render is done, and it is **dropped** when the
/// client goes away: either way the flag is set, so a render that is still
/// running stops at its next tile boundary and gives the generation slot
/// back instead of holding it for hours.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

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
    let cancel = Arc::new(AtomicBool::new(false));
    // The flag is set when this handler is dropped, which covers both the
    // request finishing and the client going away.
    let _cancel_on_drop = CancelOnDrop(cancel.clone());
    let flag = cancel.clone();
    let task = compute_task(state.compute, move || {
        let _permit = permit;
        let payload = decode_data_url(&req.image).map_err(bad_request)?;
        let image = decode(&payload.bytes, req.options, OutputLimits::HTTP).map_err(bad_request)?;
        let rgb = model
            .upscale(&image, req.options, OutputLimits::HTTP, &|| {
                flag.load(Ordering::Relaxed)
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
    });
    let png = match tokio::time::timeout(request_timeout(), task).await {
        Ok(result) => result.map_err(|e| internal(e.to_string()))??,
        Err(_elapsed) => {
            // The render stops at its next tile boundary; the generation slot
            // comes back when it does.
            return Err((
                StatusCode::GATEWAY_TIMEOUT,
                format!(
                    "Image super-resolution exceeded the {} s request timeout",
                    request_timeout().as_secs()
                ),
            ));
        }
    };
    Ok(([(header::CONTENT_TYPE, "image/png")], png).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A handler that goes away has to tell the render to stop: the render
    /// runs on a blocking thread and cannot be killed, so the flag is the
    /// only way out.
    #[test]
    fn dropping_the_handler_cancels_the_render() {
        let flag = Arc::new(AtomicBool::new(false));
        {
            let _guard = CancelOnDrop(flag.clone());
            assert!(!flag.load(Ordering::Relaxed));
        }
        assert!(flag.load(Ordering::Relaxed));
    }

    /// The endpoint's timeout is a deployment's choice, but it always has
    /// to be a timeout.
    #[test]
    fn the_request_timeout_is_bounded() {
        assert!(request_timeout() > Duration::ZERO);
        assert!(request_timeout() <= Duration::from_secs(24 * 3600));
    }
}
