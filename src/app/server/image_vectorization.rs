//! Raster-to-SVG HTTP transport.
use super::{compute_task, AppState, Backend};
use crate::models::unlimited_svg;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    image_base64: String,
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct Output {
    svg: String,
}

pub(super) async fn generate(
    State(state): State<AppState>,
    body: Result<Json<Request>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(e) => return error(e.status(), e.body_text()),
    };
    let Backend::UnlimitedSvg(model) = state.model.as_ref() else {
        return error(
            StatusCode::BAD_REQUEST,
            "Image vectorization backend required".into(),
        );
    };
    let limit = match model.token_budget(request.max_tokens) {
        Ok(limit) => limit,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Another generation is running".into(),
            )
        }
    };
    let model = model.clone();
    match compute_task(state.compute, move || {
        let _permit = permit;
        let bytes = STANDARD.decode(&request.image_base64).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                format!("Invalid image_base64: {e}"),
            )
        })?;
        let pixels =
            unlimited_svg::prepare_image(&bytes).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let text = model
            .generate(&pixels, limit)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
        let svg =
            unlimited_svg::extract_svg(&text).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
        Ok::<_, (StatusCode, String)>(Output { svg: svg.into() })
    })
    .await
    {
        Ok(Ok(output)) => Json(output).into_response(),
        Ok(Err((status, message))) => error(status, message),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn error(status: StatusCode, message: String) -> Response {
    (status, Json(serde_json::json!({"error": message}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_raster_payloads_and_rejects_unsupported_request_fields() {
        let request: Request =
            serde_json::from_str(r#"{"image_base64":"YQ==","max_tokens":16}"#).unwrap();
        assert_eq!(STANDARD.decode(request.image_base64).unwrap(), b"a");
        assert_eq!(request.max_tokens, Some(16));
        for body in [
            r#"{"image":"file.png"}"#,
            r#"{"image_base64":"YQ==","stream":true}"#,
        ] {
            assert!(serde_json::from_str::<Request>(body).is_err());
        }
    }
}
