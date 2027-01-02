//! Native EdgeInstant speech output and duplex voice transport.
use super::{speech_output::pcm16_bytes, AppState};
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
    let voice = state
        .model
        .edge_voice()
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)?;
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

    let (tx, rx) = mpsc::channel(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        render(&tx, req.stream, pcm, SAMPLE_RATE, |emit| {
            voice.synthesize(
                &req.input,
                req.seed.unwrap_or(42),
                req.temperature == Some(0.),
                &mut |block, _| emit(block),
            )
        });
    });
    response(rx, req.stream, pcm).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MiniCpmORequest {
    input: String,
    model: Option<String>,
    voice: Option<String>,
    response_format: Option<String>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    seed: Option<u64>,
    reference_audio: Option<String>,
    max_tokens: Option<usize>,
}

pub(super) async fn minicpmo_speech(
    State(state): State<AppState>,
    Json(req): Json<MiniCpmORequest>,
) -> Response {
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or(if req.stream { "pcm" } else { "wav" });
    if !matches!(fmt, "wav" | "pcm")
        || req.stream && fmt != "pcm"
        || req.voice.as_deref().is_some_and(|x| x != "default")
        || req.model.as_ref().is_some_and(|x| x.trim().is_empty())
        || req.temperature.is_some_and(|t| !(0.0..=2.).contains(&t))
        || req.max_tokens.is_some_and(|n| !(1..=2048).contains(&n))
        || req.input.trim().is_empty()
    {
        return error(StatusCode::BAD_REQUEST,
          "Expected non-empty input, default voice, temperature 0–2, max_tokens 1–2048 and wav or pcm (streaming requires pcm)");
    }
    let Some(voice) = state.model.omni_voice().cloned() else {
        return error(StatusCode::NOT_FOUND, "Voice unavailable");
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Voice busy");
    };
    let pcm = fmt == "pcm";
    let (tx, rx) = mpsc::channel(8);
    super::compute_task(state.compute, move || {
        let _permit = permit;
        render(
            &tx,
            req.stream,
            pcm,
            crate::models::minicpmo::speech::SAMPLE_RATE as u32,
            |emit| {
                let reference =
                    super::audio_chat::reference(req.reference_audio.as_deref(), &voice)?;
                voice
                    .synthesize(
                        &req.input,
                        reference.as_deref(),
                        req.temperature.unwrap_or(0.8),
                        req.seed.unwrap_or(42),
                        req.max_tokens.unwrap_or(2048),
                        &|| tx.is_closed(),
                        &mut |block| {
                            if emit(block) {
                                Ok(())
                            } else {
                                Err("speech cancelled".into())
                            }
                        },
                    )
                    .map(|_| ())
            },
        );
    });
    response(rx, req.stream, pcm).await
}

fn render(
    tx: &mpsc::Sender<Result<Vec<u8>, String>>,
    stream: bool,
    pcm: bool,
    rate: u32,
    generate: impl FnOnce(&mut dyn FnMut(&[f32]) -> bool) -> Result<(), String>,
) {
    let mut samples = Vec::new();
    let result = generate(&mut |block| {
        if stream {
            tx.blocking_send(pcm16_bytes(block)).is_ok()
        } else {
            samples.extend_from_slice(block);
            !tx.is_closed()
        }
    });
    let data = match result {
        Err(e) => Err(e),
        Ok(()) if stream => return,
        Ok(()) if pcm => pcm16_bytes(&samples),
        Ok(()) => crate::format::wav::encode_wav_pcm16_channels(&samples, rate, 1),
    };
    let _ = tx.blocking_send(data);
}

async fn response(
    mut rx: mpsc::Receiver<Result<Vec<u8>, String>>,
    stream: bool,
    pcm: bool,
) -> Response {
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
    let body = if stream {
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

pub(super) async fn minicpmo_realtime(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> Response {
    let Some(voice) = state.model.omni_voice().cloned() else {
        return error(StatusCode::NOT_FOUND, "Voice unavailable");
    };
    if voice.version() == crate::models::minicpmo::Version::V45 && voice.forbidden.is_none() {
        return error(
            StatusCode::BAD_REQUEST,
            "Duplex requires the original tokenizer_config.json in --tts-mmproj",
        );
    }
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Voice busy");
    };
    ws.max_message_size(crate::app::minicpmo::VOICE_MESSAGE_LIMIT)
        .max_frame_size(crate::app::minicpmo::VOICE_MESSAGE_LIMIT)
        .on_upgrade(move |ws| crate::app::duplex::minicpmo::run(ws, voice, permit))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn voice_requests_keep_their_own_fields_even_for_null() {
        for field in ["reference_audio", "max_tokens"] {
            let request = json!({"input":"hello", (field):null});
            assert!(serde_json::from_value::<Request>(request.clone()).is_err());
            assert!(serde_json::from_value::<MiniCpmORequest>(request).is_ok());
        }
    }
}
