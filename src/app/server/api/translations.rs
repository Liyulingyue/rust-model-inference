//! Incremental translation. Each call carries its own pending source and history.
use super::{
    error, AppState, Event, IntoResponse, Json, JsonRejection, KeepAlive, Protocol, Response, Sse,
    State,
};
use crate::models::translation::{Session, TranslationError, MAX_TOKENS};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    direction: String,
    latency_mode: Option<String>,
    #[serde(default)]
    chunks: Vec<String>,
    #[serde(default)]
    pending: String,
    #[serde(default)]
    pending_breaks: Vec<usize>,
    #[serde(default)]
    history: Vec<(String, String)>,
    max_tokens: Option<usize>,
    flush: Option<bool>,
    #[serde(default)]
    stream: bool,
}

pub(super) async fn translate(
    State(state): State<AppState>,
    body: Result<Json<Request>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(v) => v,
        Err(e) => {
            let status = match e.status().as_u16() {
                422 => 400,
                status => status,
            };
            return error(Protocol::Chat, status, e.body_text());
        }
    };
    let limit = req.max_tokens.unwrap_or(MAX_TOKENS);
    let flush = req.flush.unwrap_or(true);
    if req.chunks.len() > 64 || (req.chunks.is_empty() && (!flush || req.pending.is_empty())) {
        return error(
            Protocol::Chat,
            400,
            "provide 1-64 chunks or flush pending text",
        );
    }
    if limit == 0 || limit >= super::context_length(&state) {
        return error(
            Protocol::Chat,
            400,
            "max_tokens must be positive and below the context length",
        );
    }
    let session = match Session::new(
        &req.direction,
        req.latency_mode.as_deref().unwrap_or("native"),
    ) {
        Ok(session) => session,
        Err(e) => return error(Protocol::Chat, 400, e),
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(Protocol::Chat, 429, "Another generation is running");
    };
    // At most one event per chunk and flush. A slow reader must not hold the decoder lock.
    let capacity = req.chunks.len() + usize::from(flush);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, axum::Error>>(capacity);
    let stream = req.stream;
    let final_tx = tx.clone();
    let run = move || -> Result<Value, TranslationError> {
        let _permit = permit;
        let mut session = session.with_state(req.history, &req.pending, &req.pending_breaks)?;
        let text = state
            .model
            .text_backend()
            .ok_or_else(|| TranslationError::Inference("missing text backend".into()))?;
        let template = text
            .compiled_chat_template
            .as_ref()
            .as_ref()
            .ok_or_else(|| TranslationError::Inference("missing chat template".into()))?;
        let mut runtime = text
            .runtime
            .as_ref()
            .ok_or_else(|| TranslationError::Inference("missing text runtime".into()))?
            .lock()
            .map_err(|e| TranslationError::Inference(e.to_string()))?;
        let mut events = vec![];
        for input in req
            .chunks
            .iter()
            .map(|s| Some(s.as_str()))
            .chain(flush.then_some(None))
        {
            if tx.is_closed() {
                break;
            }
            let Some(event) =
                session.translate(input, runtime.as_mut(), &text.tokenizer, template, limit)?
            else {
                continue;
            };
            if stream {
                if tx
                    .blocking_send(Ok(Event::default().data(json!(event).to_string())))
                    .is_err()
                {
                    break;
                }
            } else {
                events.push(event);
            }
        }
        let mut result = json!({"pending":session.pending(),"history":session.history});
        if !session.pending_breaks.is_empty() {
            result["pending_breaks"] = json!(session.pending_breaks);
        }
        if stream {
            result["type"] = json!("done");
        } else {
            result["events"] = json!(events);
        }
        Ok(result)
    };
    let task = super::super::compute_task(state.compute, run);
    if stream {
        tokio::spawn(async move {
            let data = match task.await {
                Ok(Ok(data)) => data,
                Ok(Err(e)) => json!({"type":"error","message":String::from(e)}),
                Err(e) => json!({"type":"error","message":e.to_string()}),
            };
            let _ = final_tx
                .send(Ok(Event::default().data(data.to_string())))
                .await;
        });
        return Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    match task.await {
        Ok(Ok(data)) => Json(data).into_response(),
        Ok(Err(TranslationError::Input(e))) => error(Protocol::Chat, 400, e),
        Ok(Err(TranslationError::Inference(e))) => error(Protocol::Chat, 500, e),
        Err(e) => error(Protocol::Chat, 500, e.to_string()),
    }
}
