//! HTTP transport for world/action prediction.

use super::{compute_task, AppState, Backend};
use crate::models::motubrain2::{PredictError, Request};
use axum::{
    extract::{rejection::JsonRejection, FromRequest, Request as HttpRequest, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use std::time::Duration;

type ApiError = (StatusCode, Json<serde_json::Value>);
const BODY_TIMEOUT: Duration = Duration::from_secs(120);

pub(super) async fn predict(
    State(state): State<AppState>,
    request: HttpRequest,
) -> Result<Response, ApiError> {
    if !matches!(state.model.as_ref(), Backend::WorldAction(_)) {
        return Err(error(
            StatusCode::NOT_FOUND,
            "World-action prediction is unavailable",
        ));
    }
    // Acquire the slot before buffering the encoded features and keep it for
    // the worker's lifetime, including after client cancellation.
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            error(
                StatusCode::TOO_MANY_REQUESTS,
                "World-action prediction is busy",
            )
        })?;
    let Json(request) =
        tokio::time::timeout(BODY_TIMEOUT, Json::<Request>::from_request(request, &state))
            .await
            .map_err(|_| {
                error(
                    StatusCode::REQUEST_TIMEOUT,
                    "World-action request body timed out",
                )
            })?
            .map_err(|rejection| {
                let status = rejection_status(&rejection);
                error(status, &rejection.body_text())
            })?;
    let model = state.model;
    let policy = state.compute;
    compute_task(policy, move || {
        let _permit = permit;
        let Backend::WorldAction(engine) = model.as_ref() else {
            unreachable!("world-action backend checked before admission");
        };
        engine
            .predict(request, policy)
            .map(|result| Json(result).into_response())
            .map_err(|e| match e {
                PredictError::Input(message) => error(StatusCode::BAD_REQUEST, &message),
                PredictError::Execution(message) => {
                    log::warn!("World-action prediction: {message}");
                    error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "World-action inference failed",
                    )
                }
            })
    })
    .await
    .map_err(|e| {
        log::error!("World-action worker: {e}");
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "World-action worker failed",
        )
    })?
}

fn error(status: StatusCode, message: &str) -> ApiError {
    (status, Json(serde_json::json!({"error": message})))
}

/// The status a rejected request body maps to.
///
/// A body that does not match the request schema is a bad request. The
/// transport failures keep their own status: an unsupported content type
/// is 415 and an oversized body is 413.
fn rejection_status(rejection: &JsonRejection) -> StatusCode {
    if matches!(rejection, JsonRejection::JsonDataError(_)) {
        StatusCode::BAD_REQUEST
    } else {
        rejection.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::FromRequest;

    async fn rejection(body: &'static str, content_type: Option<&'static str>) -> JsonRejection {
        let mut request = axum::http::Request::builder()
            .method("POST")
            .body(axum::body::Body::from(body))
            .unwrap();
        if let Some(content_type) = content_type {
            request.headers_mut().insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static(content_type),
            );
        }
        Json::<Request>::from_request(request, &())
            .await
            .err()
            .expect("the body must be rejected")
    }

    #[tokio::test]
    async fn world_action_body_failures_keep_their_own_status() {
        // A missing content type is 415 and a broken body is 400.
        let missing = rejection("{}", None).await;
        assert_eq!(missing.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let broken = rejection("{", Some("application/json")).await;
        assert_eq!(broken.status(), StatusCode::BAD_REQUEST);
        // A body that does not match the schema is a bad request too.
        let schema = rejection("{\"unexpected\":1}", Some("application/json")).await;
        assert_eq!(rejection_status(&schema), StatusCode::BAD_REQUEST);
    }
}
