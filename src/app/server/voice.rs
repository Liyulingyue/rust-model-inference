//! Native EdgeInstant speech output and duplex voice transport.
use super::{speech_output::pcm16_bytes, AppState, Backend};
use crate::models::edgeinstant::{Voice, SAMPLE_RATE};
use axum::{
    body::Body,
    extract::{ws::WebSocketUpgrade, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    input: String,
    model: Option<String>,
    voice: Option<String>,
    response_format: Option<String>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    seed: Option<u64>,
}
fn error(status: StatusCode, msg: impl ToString) -> Response {
    (status, Json(json!({"error":msg.to_string()}))).into_response()
}
fn acquire(state: &AppState) -> Result<(Arc<Voice>, OwnedSemaphorePermit), StatusCode> {
    let Backend::Text(text) = state.model.as_ref() else {
        return Err(StatusCode::NOT_FOUND);
    };
    let voice = text.edge_voice.clone().ok_or(StatusCode::NOT_FOUND)?;
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    Ok((voice, permit))
}

pub(super) async fn speech(State(state): State<AppState>, Json(req): Json<Request>) -> Response {
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or(if req.stream { "pcm" } else { "wav" });
    if !matches!(fmt, "wav" | "pcm")
        || req.stream && fmt != "pcm"
        || req.voice.as_deref().is_some_and(|x| x != "default")
        || req.model.as_ref().is_some_and(|x| x.trim().is_empty())
        || !matches!(req.temperature, None | Some(0.0 | 0.9))
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Expected default voice, temperature 0 or 0.9, wav or pcm (streaming requires pcm)",
        );
    }
    let pcm = fmt == "pcm";
    let (voice, permit) = match acquire(&state) {
        Ok(v) => v,
        Err(status) => return error(status, "Voice unavailable or busy"),
    };
    let (tx, mut rx) = mpsc::channel::<Result<Vec<u8>, String>>(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut samples = Vec::new();
        let mut emit = |block: &[f32], _: usize| {
            if req.stream {
                tx.blocking_send(pcm16_bytes(block)).is_ok()
            } else {
                samples.extend_from_slice(block);
                !tx.is_closed()
            }
        };
        match voice.synthesize(
            &req.input,
            req.seed.unwrap_or(42),
            req.temperature == Some(0.),
            &mut emit,
        ) {
            Err(e) => {
                let _ = tx.blocking_send(Err(e));
            }
            Ok(()) if !req.stream => {
                let data = if pcm {
                    pcm16_bytes(&samples)
                } else {
                    crate::format::wav::encode_wav_pcm16_channels(&samples, SAMPLE_RATE, 1)
                };
                let _ = tx.blocking_send(data);
            }
            _ => {}
        }
    });
    let first = match rx.recv().await {
        Some(Ok(data)) => data,
        Some(Err(e)) => return error(StatusCode::BAD_REQUEST, e),
        None => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Speech worker produced no output",
            )
        }
    };
    let body = if req.stream {
        let frames = ReceiverStream::new(rx).map(|x| x.map_err(std::io::Error::other));
        Body::from_stream(tokio_stream::once(Ok(first)).chain(frames))
    } else {
        Body::from(first)
    };
    (
        [(
            header::CONTENT_TYPE,
            if pcm { "audio/pcm" } else { "audio/wav" },
        )],
        body,
    )
        .into_response()
}

pub(super) async fn realtime(State(state): State<AppState>, ws: WebSocketUpgrade) -> Response {
    let (voice, permit) = match acquire(&state) {
        Ok(v) => v,
        Err(status) => return error(status, "Voice unavailable or busy"),
    };
    ws.max_message_size(64 * 1024)
        .max_frame_size(64 * 1024)
        .on_upgrade(move |ws| crate::app::duplex::run(ws, voice, permit))
}
