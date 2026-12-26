//! Native speech output and duplex voice transport.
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
    reference_audio: Option<String>,
    max_tokens: Option<usize>,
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
    let omni = state.model.omni_voice().cloned();
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or(if req.stream { "pcm" } else { "wav" });
    if !matches!(fmt, "wav" | "pcm")
        || req.stream && fmt != "pcm"
        || req.voice.as_deref().is_some_and(|x| x != "default")
        || req.model.as_ref().is_some_and(|x| x.trim().is_empty())
        || omni.is_none()
            && (!matches!(req.temperature, None | Some(0.0 | 0.9))
                || req.reference_audio.is_some()
                || req.max_tokens.is_some())
        || req.temperature.is_some_and(|t| !(0.0..=2.).contains(&t))
        || req.max_tokens.is_some_and(|n| !(1..=2048).contains(&n))
        || req.input.trim().is_empty()
    {
        return error(
            StatusCode::BAD_REQUEST,
            if omni.is_some() {
                "Expected non-empty input, default voice, temperature 0–2, max_tokens 1–2048 and wav or pcm (streaming requires pcm)"
            } else {
                "Expected default voice, temperature 0 or 0.9, wav or pcm (streaming requires pcm)"
            },
        );
    }
    let sample_rate = if omni.is_some() {
        crate::models::minicpmo::speech::SAMPLE_RATE as u32
    } else {
        SAMPLE_RATE
    };
    let pcm = fmt == "pcm";
    let edge = state.model.edge_voice().cloned();
    if edge.is_none() && omni.is_none() {
        return error(StatusCode::NOT_FOUND, "Voice unavailable");
    }
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Voice busy");
    };
    let (tx, mut rx) = mpsc::channel::<Result<Vec<u8>, String>>(8);
    super::compute_task(state.compute, move || {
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
        let seed = req.seed.unwrap_or(42);
        let result = if let Some(voice) = omni {
            super::audio_chat::reference(req.reference_audio.as_deref(), &voice).and_then(|pcm| {
                voice
                    .synthesize(
                        &req.input,
                        pcm.as_deref(),
                        req.temperature.unwrap_or(0.8),
                        seed,
                        req.max_tokens.unwrap_or(2048),
                        &|| tx.is_closed(),
                        &mut |block| {
                            if emit(block, 0) {
                                Ok(())
                            } else {
                                Err("speech cancelled".into())
                            }
                        },
                    )
                    .map(|_| ())
            })
        } else if let Some(voice) = edge {
            voice.synthesize(&req.input, seed, req.temperature == Some(0.), &mut emit)
        } else {
            Err("Missing voice model".into())
        };
        match result {
            Err(e) => {
                let _ = tx.blocking_send(Err(e));
            }
            Ok(()) if !req.stream => {
                let data = if pcm {
                    pcm16_bytes(&samples)
                } else {
                    crate::format::wav::encode_wav_pcm16_channels(&samples, sample_rate, 1)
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
    if let Some(voice) = state.model.omni_voice().cloned() {
        if voice.forbidden.is_none() {
            return error(
                StatusCode::BAD_REQUEST,
                "Duplex requires the original tokenizer_config.json in --tts-mmproj",
            );
        }
        let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
            return error(StatusCode::TOO_MANY_REQUESTS, "Voice busy");
        };
        return ws
            .max_message_size(crate::app::minicpmo::VOICE_MESSAGE_LIMIT)
            .max_frame_size(crate::app::minicpmo::VOICE_MESSAGE_LIMIT)
            .on_upgrade(move |ws| crate::app::duplex::minicpmo::run(ws, voice, permit));
    }
    let (voice, permit) = match acquire(&state) {
        Ok(v) => v,
        Err(status) => return error(status, "Voice unavailable or busy"),
    };
    ws.max_message_size(64 * 1024)
        .max_frame_size(64 * 1024)
        .on_upgrade(move |ws| crate::app::duplex::run(ws, voice, permit))
}
