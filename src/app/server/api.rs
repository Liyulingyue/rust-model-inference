#[cfg(test)]
pub(super) mod fixtures;
pub mod image_input;
mod ocr;
pub mod protocol;
mod stop;
#[cfg(test)]
#[path = "api/template_text_tests.rs"]
mod template_text_tests;
mod think;
pub mod tools;
mod translations;
mod video_input;

use protocol::{Message, Request, SamplingSupport};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub(super) struct CancellationGuard {
    flag: Arc<AtomicBool>,
    armed: bool,
}
impl CancellationGuard {
    pub(super) fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}
impl Drop for CancellationGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Relaxed);
        }
    }
}

struct StoredResponse {
    id: String,
    model: String,
    value: Value,
    messages: Vec<Message>,
    expires: Instant,
    bytes: usize,
}

pub struct ResponsesStore {
    records: VecDeque<StoredResponse>,
    bytes: usize,
    max_records: usize,
    max_bytes: usize,
    ttl: Duration,
}
impl Default for ResponsesStore {
    fn default() -> Self {
        Self::new(128, 64 * 1024 * 1024, Duration::from_secs(1800))
    }
}
impl ResponsesStore {
    fn new(max_records: usize, max_bytes: usize, ttl: Duration) -> Self {
        Self {
            records: VecDeque::new(),
            bytes: 0,
            max_records,
            max_bytes,
            ttl,
        }
    }
    fn prune(&mut self) {
        let now = Instant::now();
        self.records.retain(|record| record.expires > now);
        self.bytes = self.records.iter().map(|record| record.bytes).sum();
    }

    fn insert(
        &mut self,
        id: String,
        model: String,
        value: Value,
        messages: Vec<Message>,
    ) -> Result<(), String> {
        let bytes = serde_json::to_vec(&messages)
            .map_err(|e| e.to_string())?
            .len()
            + value.to_string().len();
        if bytes > self.max_bytes || self.max_records == 0 {
            return Err("Response exceeds storage budget".into());
        }
        self.prune();
        self.remove(&id);
        while self.records.len() >= self.max_records || self.bytes + bytes > self.max_bytes {
            if let Some(old) = self.records.pop_front() {
                self.bytes -= old.bytes;
            }
        }
        self.records.push_back(StoredResponse {
            id,
            model,
            value,
            messages,
            expires: Instant::now() + self.ttl,
            bytes,
        });
        self.bytes += bytes;
        Ok(())
    }

    fn get(&mut self, id: &str) -> Option<(String, Value, Vec<Message>)> {
        self.prune();
        // ponytail: linear lookup over at most 128 records; use a map if this cap grows.
        self.records
            .iter()
            .find(|record| record.id == id)
            .map(|record| {
                (
                    record.model.clone(),
                    record.value.clone(),
                    record.messages.clone(),
                )
            })
    }

    fn remove(&mut self, id: &str) -> bool {
        self.prune();
        if let Some(index) = self.records.iter().position(|record| record.id == id) {
            if let Some(old) = self.records.remove(index) {
                self.bytes -= old.bytes;
            }
            true
        } else {
            false
        }
    }
}

use super::{AppState, Backend, TextBackend};
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::ops::generation_runtime::{
    Flow, GenerationRequest, RankedSampling, SamplingParams, TokenSink,
};
use axum::{
    extract::{rejection::JsonRejection, Path, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use protocol::{Delta, Encoder, Finish, Generation, Protocol, Usage, WireEvent};
use std::collections::{HashMap, HashSet};

/// The byte ceiling for a request body.
///
/// This is a **memory guard**, not a policy limit. The policy limit is the
/// model's context, and the server already checks that in tokens ("Prompt (N
/// tokens) plus output budget (M) exceeds model context (C)" -> 400). A
/// fixed constant would silently become a second policy limit -- a model
/// with a 1M-token context would answer 413 for a prompt its own context
/// check accepts -- so the guard scales with the context instead.
///
/// The floor covers the media payloads that ride in the same JSON body: an
/// image-bearing request carries base64, which inflates the payload by ~33%,
/// so a 4 MB limit rejected a ~3 MB PNG with 413 before the handler ever saw
/// it. The per-token allowance is generous enough for UTF-8 text plus JSON
/// escaping (a 4-byte character escapes to ~12 bytes, and a token is at
/// least one character).
pub(crate) fn body_limit_bytes(context_length: usize) -> usize {
    const MEDIA_FLOOR: usize = 32 * 1024 * 1024;
    const BYTES_PER_TOKEN: usize = 64;
    MEDIA_FLOOR.saturating_add(context_length.saturating_mul(BYTES_PER_TOKEN))
}

/// The body ceiling for a backend with no text context to scale by.
///
/// The media floor, unchanged from the fixed constant it replaces.
pub(crate) const NO_TEXT_CONTEXT: usize = 0;

/// The loaded model's context length, for the body ceiling.
fn context_length(state: &AppState) -> usize {
    state
        .model
        .text_backend()
        .map(|text| text.context_length)
        .unwrap_or(0)
}

pub fn routes(context_length: usize) -> Router<AppState> {
    text_routes()
        .merge(jev_routes())
        .route("/v1/jev/image", post(jev_image_score))
        .route("/v1/jev/image_grouped", post(jev_image_grouped))
        .layer(axum::extract::DefaultBodyLimit::max(body_limit_bytes(
            context_length,
        )))
}

/// Mount JEV handlers and media routes according to the loaded text capability.
pub(super) fn text_backend_routes(text: &TextBackend) -> Router<AppState> {
    if crate::app::text::is_template_text_arch(&text.arch) {
        let mut router = text_routes()
            .route("/v1/jev/score", post(template_jev_score))
            .route("/v1/jev/grouped", post(template_jev_grouped));
        if crate::models::translation::supports(&text.arch) {
            router = router.route("/v1/translations", post(translations::translate));
        }
        if text.media.is_some() && crate::models::template_text::supports_media(&text.arch) {
            router = router
                .route("/v1/jev/image", post(jev_image_score))
                .route("/v1/jev/image_grouped", post(jev_image_grouped));
        }
        router
            // This is a **memory guard**, not a policy limit. The policy limit is
            // the model's context, and the server already checks that in tokens
            // ("Prompt (N tokens) plus output budget (M) exceeds model context
            // (C)" -> 400). A 1M-token prompt is ~3-5 MB of UTF-8, so Axum's 2 MiB
            // default would reject a legal prompt before the handler ever saw
            // it, and the caller would get a generic 413 instead of the model's
            // own 400. The ceiling is derived from the context length so that it
            // cannot become a policy limit of its own.
            .layer(axum::extract::DefaultBodyLimit::max(body_limit_bytes(
                text.context_length,
            )))
    } else {
        routes(text.context_length)
    }
}

fn text_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(responses))
        .route(
            "/v1/responses/{id}",
            get(get_response).delete(delete_response),
        )
}

/// Mount for text runtimes with a validated audio projector.
pub(super) fn audio_routes(context_length: usize) -> Router<AppState> {
    Router::new()
        .route("/v1/audio/chat", post(super::audio_chat::handle))
        .route("/v1/jev/audio", post(super::audio_chat::jev))
        .route(
            "/v1/jev/audio_grouped",
            post(super::audio_chat::jev_grouped),
        )
        .layer(axum::extract::DefaultBodyLimit::max(body_limit_bytes(
            context_length,
        )))
}

pub(super) fn video_routes(context_length: usize) -> Router<AppState> {
    Router::new()
        .route("/v1/video/chat", post(super::audio_chat::handle))
        .route("/v1/jev/video", post(super::audio_chat::jev))
        .route(
            "/v1/jev/video_grouped",
            post(super::audio_chat::jev_grouped),
        )
        .layer(axum::extract::DefaultBodyLimit::max(body_limit_bytes(
            context_length,
        )))
}

pub(super) fn jev_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/jev/score", post(jev_score))
        .route("/v1/jev/grouped", post(jev_grouped))
}

async fn chat(State(state): State<AppState>, body: Result<Json<Value>, JsonRejection>) -> Response {
    handle(state, Protocol::Chat, body).await
}
async fn messages(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    handle(state, Protocol::Anthropic, body).await
}
async fn responses(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    handle(state, Protocol::Responses, body).await
}

fn error(protocol: Protocol, status: u16, message: impl AsRef<str>) -> Response {
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Json(protocol.error(status, message.as_ref())),
    )
        .into_response()
}

fn check_history(messages: &[Message]) -> Result<(), String> {
    let mut pending = HashMap::new();
    let mut ids = HashSet::new();
    for message in messages {
        if message.role == "tool" {
            let id = message
                .call_id
                .as_deref()
                .ok_or("Tool result is missing its call ID")?;
            if pending.remove(id).is_none() {
                return Err(format!(
                    "Tool result references unknown or already answered call {id:?}"
                ));
            }
        } else if !message.calls.is_empty() {
            if message.role != "assistant" {
                return Err("Only assistant messages may contain tool calls".into());
            }
            for call in &message.calls {
                if !ids.insert(call.id.clone()) {
                    return Err(format!("Duplicate tool call ID {:?}", call.id));
                }
                pending.insert(call.id.as_str(), call.name.as_str());
            }
        } else if !pending.is_empty() {
            return Err(
                "Return all pending tool results before continuing the conversation".into(),
            );
        }
    }
    if !pending.is_empty() {
        return Err("Return all pending tool results before generating another response".into());
    }
    Ok(())
}

fn order_tool_results(messages: &mut Vec<Message>) {
    let original = std::mem::take(messages);
    let mut ordered = Vec::with_capacity(original.len());
    let mut i = 0;
    while i < original.len() {
        let message = original[i].clone();
        let ids = message
            .calls
            .iter()
            .map(|call| call.id.clone())
            .collect::<Vec<_>>();
        ordered.push(message);
        i += 1;
        if ids.is_empty() {
            continue;
        }
        let mut results = HashMap::new();
        while i < original.len() && original[i].role == "tool" {
            if let Some(id) = &original[i].call_id {
                results.insert(id.clone(), original[i].clone());
            }
            i += 1;
        }
        for id in ids {
            if let Some(result) = results.remove(&id) {
                ordered.push(result);
            }
        }
    }
    *messages = ordered;
}

fn resolve(
    state: &AppState,
    protocol: Protocol,
    request: &mut Request,
) -> Result<(), (u16, String)> {
    if let Some(model) = &request.model {
        if model != &state.model_name {
            return Err((
                404,
                format!(
                    "Model {model:?} is not loaded; available model is {:?}",
                    state.model_name
                ),
            ));
        }
    }
    if matches!(protocol, Protocol::Responses) {
        if let Some(id) = &request.previous_response_id {
            let (model, _, mut history) = state
                .responses
                .lock()
                .map_err(|e| (500, e.to_string()))?
                .get(id)
                .ok_or_else(|| {
                    (
                        404,
                        format!("Response {id:?} was not stored, expired, or was evicted"),
                    )
                })?;
            if model != state.model_name {
                return Err((400, "Previous response belongs to another model".into()));
            }
            history.append(&mut request.messages);
            request.messages = history;
        }
    }
    check_history(&request.messages).map_err(|e| (400, e))?;
    order_tool_results(&mut request.messages);
    Ok(())
}

/// Placeholder IDs for generation, attached images, and the expanded input count.
struct PromptResult {
    input_tokens: usize,
    ids: Vec<u32>,
    images: Vec<Vec<u8>>,
    video: Option<Arc<crate::ops::generation_runtime::VideoInput>>,
}

fn parse_request(
    state: &AppState,
    protocol: Protocol,
    body: &Value,
    generates: bool,
) -> Result<Request, String> {
    let text = state.model.text_backend();
    let text_only = text.is_some_and(|text| {
        crate::app::text::is_template_text_arch(&text.arch)
            && !crate::models::template_text::supports_media(&text.arch)
    });
    // The runtime decides which per-request sampling overrides reach the
    // sampler, and the CLI derives the same decision from the same answer.
    let capability = text
        .filter(|_| generates)
        .map_or(RankedSampling::NONE, |text| text.ranked_sampling);
    let sampling = sampling_support(capability);
    let mut request = protocol.parse_for_backend(body, text_only, sampling)?;
    request.top_k = request.top_k.or(capability.top_k);
    if let Some(text) = text.filter(|t| generates && crate::models::translation::supports(&t.arch))
    {
        request.controls =
            protocol::DecodeControls::parse(body, request.max_tokens, text.tokenizer.vocab_size())?;
        request
            .controls
            .repetition_penalty
            .get_or_insert(crate::models::translation::PENALTY);
        if body.get("temperature").is_none_or(Value::is_null) {
            request.temperature = crate::models::translation::TEMPERATURE;
        }
    } else if body.get("logit_bias").is_some_and(|v| !v.is_null()) {
        log::debug!("logit_bias is unsupported by the local text server; field ignored");
    }
    if matches!(state.model.as_ref(), Backend::UnlimitedOcr(_)) {
        ocr::options(body, &mut request)?;
    }
    Ok(request)
}

/// The server's tier for a runtime's sampling capability.
///
/// `Ranked` needs all three knobs, because that is the tier that accepts all
/// three. A runtime that honors fewer gets the tier that matches what it
/// does honor, and the knobs it does not honor are dropped with a warning
/// (`validate_options`) rather than silently.
fn sampling_support(capability: RankedSampling) -> SamplingSupport {
    match (capability.top_k, capability.top_p, capability.seed) {
        (Some(_), Some(_), true) => SamplingSupport::Ranked,
        (_, Some(_), _) => SamplingSupport::Nucleus,
        _ => SamplingSupport::Temperature,
    }
}

async fn prompt(
    state: &AppState,
    request: &Request,
    video_url: Option<String>,
) -> Result<PromptResult, (u16, String)> {
    if let Backend::UnlimitedOcr(native) = state.model.as_ref() {
        return ocr::prepare(&native.model, request).map_err(|e| (400, e));
    }
    let Some(text) = state.model.text_backend() else {
        return Err((400, "Server is not running a text model".into()));
    };
    if text.runtime.is_none() {
        return Err((
            501,
            format!(
                "Architecture {:?} is not supported by the server text endpoints",
                text.arch
            ),
        ));
    }
    let tokenizer = text.tokenizer.clone();
    let arch = text.arch.clone();
    let context = text.context_length;
    let has_vision = text.mmproj_path.is_some();
    let source = text.source.clone();
    // `spawn_blocking` requires `'static`, so move the Arc rather than
    // borrowing through `state`.
    let chat_template = text.chat_template.clone();
    // Resolved at load time; passing this avoids recompiling the template on
    // every request.
    let compiled_chat_template = text.compiled_chat_template.clone();
    let model = state.model.clone();
    let request = request.clone();
    super::compute_task(state.compute, move || {
        let mut messages = request.messages.clone();
        if let Some(instructions) = &request.instructions {
            messages.insert(
                0,
                Message {
                    role: "system".into(),
                    text: instructions.clone(),
                    calls: vec![],
                    call_id: None,
                    images: vec![],
                },
            );
        }
        let video = if let Some(url) = video_url {
            if !has_vision {
                return Err((400, "Wall-Brain video requires --mmproj".into()));
            }
            if messages.iter().any(|m| !m.images.is_empty()) {
                return Err((400, "use separate requests for images and video".into()));
            }
            let video = video_input::decode(&url).map_err(|e| (400, e))?;
            let user = messages
                .last_mut()
                .ok_or((400, "missing user turn".to_string()))?;
            user.text = crate::models::wall_brain::user_prompt(&user.text, 0, Some(&video))
                .map_err(|e| (400, e))?;
            Some(Arc::new(video))
        } else {
            None
        };
        let (ids, images) = tools::build_prompt(
            &*source,
            &tokenizer,
            &arch,
            &messages,
            &request.tools,
            &request.choice,
            request.enable_thinking,
            &chat_template,
            compiled_chat_template.as_ref().as_ref(),
        )
        .map_err(|e| (400, e))?;
        let mut input_tokens = ids.len();
        if let Some(video) = video.as_deref() {
            input_tokens = crate::models::wall_brain::Plan::new(&ids, &images, Some(video))
                .map_err(|e| (400, e))?
                .ids
                .len();
        }
        if arch == "mage_vl" {
            if images.is_empty() {
                if ids.contains(&crate::models::mage_vl::IMAGE) {
                    return Err((
                        400,
                        "Mage-VL image placeholders require attached images".into(),
                    ));
                }
            } else {
                if !has_vision {
                    return Err((400, "Mage-VL image input requires --mmproj".into()));
                }
                let decoded = images
                    .iter()
                    .map(|b| crate::app::media::decode_image_bytes(b))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| (400, e))?;
                input_tokens = crate::models::mage_vl::check_image_budget(
                    &ids,
                    &decoded,
                    context.saturating_sub(request.max_tokens),
                )
                .map_err(|e| (400, e))?;
            }
        }
        if input_tokens
            .checked_add(request.max_tokens)
            .is_none_or(|total| total > context)
        {
            return Err((
                400,
                format!(
                    "Prompt ({} tokens) plus output budget ({}) exceeds model context ({context})",
                    input_tokens, request.max_tokens
                ),
            ));
        }
        if let Some(runtime) = model.text_backend().and_then(|text| text.runtime.as_ref()) {
            let runtime = runtime.lock().map_err(|error| (500, error.to_string()))?;
            runtime
                .validate_temperature(request.temperature)
                .map_err(|error| (400, error))?;
            if video.is_none() {
                input_tokens = runtime
                    .preflight_prompt(&ids, &images, request.max_tokens)
                    .map_err(|error| (400, error))?
                    .unwrap_or(input_tokens);
            }
        }
        Ok(PromptResult {
            ids,
            images,
            video,
            input_tokens,
        })
    })
    .await
    .map_err(|e| (500, format!("Prompt worker failed: {e}")))?
}

fn apply_response_request(value: &mut Value, request: &Request, state: &AppState) {
    value["max_output_tokens"] = Value::from(request.max_tokens);
    value["temperature"] = Value::from(request.temperature);
    if let Some(top_p) = request.top_p.or_else(|| {
        state
            .model
            .text_backend()
            .and_then(|text| text.ranked_sampling.top_p)
    }) {
        value["top_p"] = Value::from(top_p);
    }
    if let Some(top_k) = request.top_k {
        value["top_k"] = Value::from(top_k);
    }
    value["store"] = Value::Bool(request.store);
    value["previous_response_id"] =
        serde_json::to_value(&request.previous_response_id).unwrap_or(Value::Null);
    value["instructions"] = serde_json::to_value(&request.instructions).unwrap_or(Value::Null);
    value["tools"]=Value::Array(request.tools.iter().map(|tool|serde_json::json!({"type":"function","name":tool.name,"description":tool.description,"parameters":tool.parameters,"strict":false})).collect());
    value["tool_choice"] = match &request.choice {
        protocol::ToolChoice::Auto => Value::from("auto"),
        protocol::ToolChoice::None => Value::from("none"),
        protocol::ToolChoice::Required => Value::from("required"),
        protocol::ToolChoice::Named(name) => serde_json::json!({"type":"function","name":name}),
    };
}
fn patch_response_events(events: &mut [WireEvent], request: &Request, state: &AppState) {
    for wire in events {
        let Ok(mut value) = serde_json::from_str::<Value>(&wire.data) else {
            continue;
        };
        let Some(response) = value.get_mut("response") else {
            continue;
        };
        apply_response_request(response, request, state);
        wire.data = value.to_string();
    }
}

fn store_response(
    state: &AppState,
    id: &str,
    request: &Request,
    mut value: Value,
) -> Result<Value, String> {
    apply_response_request(&mut value, request, state);
    if request.store {
        let mut history = request.messages.clone();
        // Wire items can interleave text and calls; one generated response is one assistant turn.
        let mut assistant = Message {
            role: "assistant".into(),
            text: String::new(),
            calls: vec![],
            call_id: None,
            images: vec![],
        };
        if let Some(output) = value["output"].as_array() {
            for item in output {
                match item["type"].as_str() {
                    Some("message") => assistant.text.push_str(
                        &item["content"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter(|part| part["type"] == "output_text")
                            .filter_map(|part| part["text"].as_str())
                            .collect::<String>(),
                    ),
                    Some("function_call") => {
                        if let (Some(call_id), Some(name), Some(arguments)) = (
                            item["call_id"].as_str(),
                            item["name"].as_str(),
                            item["arguments"].as_str(),
                        ) {
                            assistant.calls.push(protocol::ToolCall {
                                id: call_id.into(),
                                name: name.into(),
                                arguments: serde_json::from_str(arguments)
                                    .map_err(|e| e.to_string())?,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        if !assistant.text.is_empty() || !assistant.calls.is_empty() {
            history.push(assistant);
        }
        state.responses.lock().map_err(|e| e.to_string())?.insert(
            id.into(),
            state.model_name.clone(),
            value.clone(),
            history,
        )?;
    }
    Ok(value)
}
fn make_response(
    state: &AppState,
    protocol: Protocol,
    id: &str,
    request: &Request,
    generation: &Generation,
) -> Result<Value, String> {
    let value = protocol.response(id, &state.model_name, generation);
    if matches!(protocol, Protocol::Responses) {
        store_response(state, id, request, value)
    } else {
        Ok(value)
    }
}

fn send(
    tx: &tokio::sync::mpsc::Sender<Result<Event, axum::Error>>,
    events: Vec<WireEvent>,
) -> bool {
    events.into_iter().all(|wire| {
        let mut event = Event::default().data(wire.data);
        if let Some(name) = wire.event {
            event = event.event(name);
        }
        tx.blocking_send(Ok(event)).is_ok()
    })
}

async fn handle(
    state: AppState,
    protocol: Protocol,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(mut body) = match body {
        Ok(body) => body,
        Err(rejection) => {
            return error(protocol, rejection.status().as_u16(), rejection.body_text())
        }
    };
    let video_url = if matches!(protocol, Protocol::Chat)
        && state
            .model
            .text_backend()
            .is_some_and(|t| crate::models::wall_brain::is_model(t.source.as_ref()))
    {
        match video_input::take_url(&mut body) {
            Ok(url) => url,
            Err(e) => return error(protocol, 400, e),
        }
    } else {
        None
    };
    let mut request = match parse_request(&state, protocol, &body, true) {
        Ok(r) => r,
        Err(e) => return error(protocol, 400, e),
    };
    if let Err((status, message)) = resolve(&state, protocol, &mut request) {
        return error(protocol, status, message);
    }
    // One active generation protects shared GPU/model state and bounds server memory.
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                protocol,
                429,
                "Another generation is running; retry after it completes",
            )
        }
    };
    let prepared = match prompt(&state, &request, video_url).await {
        Ok(prompt) => prompt,
        Err((status, e)) => return error(protocol, status, e),
    };
    let prefix = match protocol {
        Protocol::Chat => "chatcmpl-",
        Protocol::Anthropic => "msg_",
        Protocol::Responses => "resp_",
    };
    let id = format!("{prefix}{:016x}", rand::random::<u64>());
    if request.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, axum::Error>>(32);
        super::compute_task(state.compute, move || {
            let _permit = permit;
            let mut encoder = Encoder::new(protocol, id.clone(), state.model_name.clone());
            let mut start = encoder.start(prepared.input_tokens);
            if matches!(protocol, Protocol::Responses) {
                patch_response_events(&mut start, &request, &state);
            }
            if !send(&tx, start) {
                return;
            }
            let result = generate(
                &state,
                &request,
                &prepared,
                |delta| send(&tx, encoder.delta(&delta)),
                || tx.is_closed(),
            );
            match result {
                Ok(generation) => {
                    let mut events = encoder.finish(&generation, request.include_usage);
                    let persisted = if matches!(protocol, Protocol::Responses) {
                        events
                            .last()
                            .and_then(|last| serde_json::from_str::<Value>(&last.data).ok())
                            .and_then(|event| event.get("response").cloned())
                            .ok_or_else(|| {
                                "Responses stream has no final response object".to_string()
                            })
                            .and_then(|value| store_response(&state, &id, &request, value))
                    } else {
                        Ok(Value::Null)
                    };
                    match persisted {
                        Ok(value) => {
                            if matches!(protocol, Protocol::Responses) {
                                if let Some(last) = events.last_mut() {
                                    if let Ok(mut event) = serde_json::from_str::<Value>(&last.data)
                                    {
                                        event["response"] = value;
                                        last.data = event.to_string();
                                    }
                                }
                            }
                            send(&tx, events);
                        }
                        Err(e) => {
                            send(&tx, encoder.failure(&e));
                        }
                    }
                }
                Err(e) => {
                    if !tx.is_closed() {
                        send(&tx, encoder.failure(&e));
                    }
                }
            }
        });
        return Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancellation_guard = CancellationGuard::new(cancelled.clone());
    let result = super::compute_task(state.compute, move || {
        let _permit = permit;
        let generation = generate(
            &state,
            &request,
            &prepared,
            |_| true,
            || cancelled.load(Ordering::Relaxed),
        )?;
        make_response(&state, protocol, &id, &request, &generation)
    })
    .await;
    cancellation_guard.disarm();
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) => error(protocol, 500, e),
        Err(e) => error(protocol, 500, format!("Generation worker failed: {e}")),
    }
}

async fn count_tokens(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(mut body) = match body {
        Ok(b) => b,
        Err(e) => return error(Protocol::Anthropic, e.status().as_u16(), e.body_text()),
    };
    if !body.is_object() {
        return error(Protocol::Anthropic, 400, "Expected a JSON object");
    }
    // Count-token requests do not have generation options.
    body["max_tokens"] = Value::from(1);
    let mut request = match parse_request(&state, Protocol::Anthropic, &body, false) {
        Ok(r) => r,
        Err(e) => return error(Protocol::Anthropic, 400, e),
    };
    if let Err((status, e)) = resolve(&state, Protocol::Anthropic, &mut request) {
        return error(Protocol::Anthropic, status, e);
    }
    match prompt(&state, &request, None).await {
        Ok(prompt) => Json(serde_json::json!({"input_tokens":prompt.input_tokens})).into_response(),
        Err((status, e)) => error(Protocol::Anthropic, status, e),
    }
}

async fn get_response(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.responses.lock() {
        Ok(mut store) => match store.get(&id) {
            Some((_, value, _)) => Json(value).into_response(),
            None => error(
                Protocol::Responses,
                404,
                "Response was not stored, expired, or was evicted",
            ),
        },
        Err(e) => error(Protocol::Responses, 500, e.to_string()),
    }
}
async fn delete_response(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.responses.lock() {
        Ok(mut store) => {
            if store.remove(&id) {
                Json(serde_json::json!({"id":id,"object":"response.deleted","deleted":true}))
                    .into_response()
            } else {
                error(
                    Protocol::Responses,
                    404,
                    "Response was not stored, expired, or was evicted",
                )
            }
        }
        Err(e) => error(Protocol::Responses, 500, e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    state: &AppState,
    request: &Request,
    prompt: &PromptResult,
    mut emit: impl FnMut(Delta) -> bool,
    cancelled: impl Fn() -> bool,
) -> Result<Generation, String> {
    let (arch, handle) = match state.model.as_ref() {
        Backend::UnlimitedOcr(native) => (
            crate::models::unlimited_ocr::MODEL_TYPE,
            Some(&native.runtime),
        ),
        backend => {
            let text = backend
                .text_backend()
                .ok_or("Server is not running a text model")?;
            (text.arch.as_str(), text.runtime.as_ref())
        }
    };
    if cancelled() {
        return Err("Client disconnected".into());
    }
    let mut parser = tools::OutputParser::new(arch, &request.tools, &request.choice);
    let mut stop = stop::StopFilter::new(request.stop.clone());
    // Strip a leading reasoning block first: a stop sequence inside the block
    // must not cut generation short, and the parser should never see it.
    // A template can open the reasoning block in the prompt itself.
    let started_thinking = state.model.text_backend().is_some_and(|text| {
        crate::models::template_text::prompt_starts_thinking(
            &text.arch,
            text.source.as_ref(),
            &text.tokenizer,
            &prompt.ids,
        )
    });
    let mut think = think::ThinkFilter::new().with_answer_prefix(parser.answer_prefix());
    if started_thinking {
        think.push("<think>");
    }
    let mut callback_error = None;
    let mut stopped = false;
    // The runtime reports a tool call either inside the text (the Qwen and
    // Aion markers) or as its own event (Inkling 2's own markers).
    enum Chunk<'a> {
        Text(&'a str),
        ToolCall(&'a str, &'a serde_json::Value),
    }
    let mut on_chunk = |chunk: Chunk<'_>| -> bool {
        if stopped || cancelled() {
            stopped = true;
            return false;
        }
        let deltas = match chunk {
            Chunk::Text(chunk) => {
                let text = if arch == crate::models::unlimited_ocr::MODEL_TYPE {
                    chunk.to_owned()
                } else {
                    think.push(chunk)
                };
                let output = stop.push(&text);
                parser.push(&output)
            }
            Chunk::ToolCall(name, arguments) => parser.push_tool_call(name, arguments),
        };
        match deltas {
            Ok(deltas) => {
                for delta in deltas {
                    if !emit(delta) {
                        callback_error = Some("Client disconnected".into());
                        stopped = true;
                        return false;
                    }
                }
            }
            Err(e) => {
                callback_error = Some(e);
                stopped = true;
                return false;
            }
        }
        stopped = stop.hit.is_some();
        !stopped
    };
    let Some(handle) = handle else {
        return Err(format!("Architecture {:?} is unsupported", arch));
    };
    let mut runtime = handle.lock().map_err(|e| e.to_string())?;
    // Bridge the runtime's `TokenSink` to the existing `on_chunk` closure so
    // the StopFilter / tool-call parser plumbing above is untouched.
    struct SinkBridge<'a> {
        on_chunk: &'a mut dyn FnMut(Chunk<'_>) -> bool,
    }
    impl TokenSink for SinkBridge<'_> {
        fn push_text(&mut self, chunk: &str) -> Flow {
            if (self.on_chunk)(Chunk::Text(chunk)) {
                Flow::Continue
            } else {
                Flow::Stop
            }
        }
        fn push_tool_call(&mut self, name: &str, arguments: &serde_json::Value) -> Flow {
            if (self.on_chunk)(Chunk::ToolCall(name, arguments)) {
                Flow::Continue
            } else {
                Flow::Stop
            }
        }
    }
    let mut sink = SinkBridge {
        on_chunk: &mut on_chunk,
    };
    let generation_request = GenerationRequest {
        token_ids: prompt.ids.clone(),
        max_new_tokens: request.max_tokens,
        sampling: SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request
                .top_k
                .or(runtime.ranked_sampling().top_k)
                .unwrap_or_else(|| SamplingParams::default().top_k),
            repetition_penalty: request.controls.repetition_penalty.unwrap_or(1.0),
            min_tokens: request.controls.min_tokens.unwrap_or_default(),
            logit_bias: request
                .controls
                .logit_bias
                .iter()
                .flatten()
                .map(|(&id, &bias)| (id, bias))
                .collect(),
            seed: request.seed,
        },
        images: prompt.images.clone(),
        video: prompt.video.clone(),
    };
    let generation = runtime.generate(&generation_request, &mut sink)?;
    let completion_tokens = generation.token_ids.len();
    if let Some(error) = callback_error {
        return Err(error);
    }
    if cancelled() {
        return Err("Client disconnected".into());
    }
    // A reasoning block that never closed is not an answer, but dropping it
    // silently leaves the client with an empty completion. Keep it and hand
    // it over as the visible text when the model produced no answer at all;
    // `finish_reason: length` already tells the client that the turn was
    // cut short.
    let (tail, reasoning) = think.finish_with_reasoning();
    for delta in parser.push(&stop.push(&tail))? {
        if !emit(delta) {
            return Err("Client disconnected".into());
        }
    }
    for delta in parser.push(&stop.finish())? {
        if !emit(delta) {
            return Err("Client disconnected".into());
        }
    }
    for delta in parser.finish()? {
        if !emit(delta) {
            return Err("Client disconnected".into());
        }
    }
    let text: String = parser.text().into();
    let text = match (&text, &reasoning) {
        (text, Some(reasoning)) if text.is_empty() => {
            // Streaming clients get the same text as the non-streaming ones.
            emit(Delta::Text(reasoning.clone()));
            reasoning.clone()
        }
        (text, _) => text.clone(),
    };
    let finish = if let Some(sequence) = stop.hit {
        Finish::Sequence(sequence)
    } else if completion_tokens >= request.max_tokens {
        Finish::Limit
    } else if !parser.calls().is_empty() {
        Finish::Tools
    } else {
        Finish::Stop
    };
    Ok(Generation {
        text,
        calls: parser.calls().to_vec(),
        usage: Usage {
            input: prompt.input_tokens,
            output: completion_tokens,
        },
        finish,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The tier comes from the runtime's capability, so the HTTP server and
    /// the CLI derive the same decision from the same answer.
    #[test]
    fn sampling_support_follows_the_runtime_capability() {
        assert_eq!(
            sampling_support(RankedSampling {
                top_k: Some(0),
                top_p: Some(0.25),
                seed: true,
            }),
            SamplingSupport::Ranked
        );
        assert_eq!(
            sampling_support(RankedSampling {
                top_k: None,
                top_p: Some(0.25),
                seed: false,
            }),
            SamplingSupport::Nucleus
        );
        assert_eq!(
            sampling_support(RankedSampling::NONE),
            SamplingSupport::Temperature
        );
    }

    /// The body ceiling is a memory guard that scales with the context, not a
    /// second policy limit: a model with a larger context must be able to
    /// receive a prompt its own token check accepts.
    #[test]
    fn body_limit_scales_with_the_context_and_keeps_the_media_floor() {
        const MEDIA_FLOOR: usize = 32 * 1024 * 1024;
        // The floor holds for every context, including "no text context".
        assert_eq!(body_limit_bytes(0), MEDIA_FLOOR);
        assert_eq!(body_limit_bytes(1), MEDIA_FLOOR + 64);
        // A bigger context gets a bigger ceiling.
        let small = body_limit_bytes(32 * 1024);
        let large = body_limit_bytes(1024 * 1024);
        assert!(large > small);
        assert_eq!(large, MEDIA_FLOOR + 1024 * 1024 * 64);
        // A context that would overflow a byte count saturates instead of
        // wrapping.
        assert_eq!(body_limit_bytes(usize::MAX), usize::MAX);
    }

    fn message() -> Message {
        Message {
            role: "user".into(),
            text: "hello".into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        }
    }
    #[test]
    fn response_history_survives_lookup_and_eviction() {
        let mut store = ResponsesStore::new(1, 4096, Duration::from_secs(30));
        store
            .insert(
                "r1".into(),
                "local".into(),
                json!({"id":"r1"}),
                vec![message()],
            )
            .unwrap();
        let (model, value, messages) = store.get("r1").unwrap();
        assert_eq!(model, "local");
        assert_eq!(value["id"], "r1");
        assert_eq!(messages[0].text, "hello");
        store
            .insert(
                "r2".into(),
                "local".into(),
                json!({"id":"r2"}),
                vec![message()],
            )
            .unwrap();
        assert!(store.get("r1").is_none());
        assert!(store.remove("r2"));
        assert!(!store.remove("r2"));
        assert_eq!(store.bytes, 0);
    }
    #[test]
    fn tool_results_are_ordered_by_their_calls() {
        let calls = Message {
            role: "assistant".into(),
            text: String::new(),
            calls: vec![
                protocol::ToolCall {
                    id: "a".into(),
                    name: "f".into(),
                    arguments: serde_json::json!({"city":"北京"}),
                },
                protocol::ToolCall {
                    id: "b".into(),
                    name: "f".into(),
                    arguments: serde_json::json!({"city":"上海"}),
                },
            ],
            call_id: None,
            images: vec![],
        };
        let result = |id: &str, text: &str| Message {
            role: "tool".into(),
            text: text.into(),
            calls: vec![],
            call_id: Some(id.into()),
            images: vec![],
        };
        let mut messages = vec![
            message(),
            calls,
            result("b", "上海结果"),
            result("a", "北京结果"),
        ];
        order_tool_results(&mut messages);
        assert_eq!(messages[2].call_id.as_deref(), Some("a"));
        assert_eq!(messages[3].call_id.as_deref(), Some("b"));
    }
    #[test]
    fn responses_parallel_items_correlate_with_results() {
        let call = |id: &str| Message {
            role: "assistant".into(),
            text: String::new(),
            calls: vec![protocol::ToolCall {
                id: id.into(),
                name: "f".into(),
                arguments: serde_json::json!({}),
            }],
            call_id: None,
            images: vec![],
        };
        let result = |id: &str| Message {
            role: "tool".into(),
            text: "ok".into(),
            calls: vec![],
            call_id: Some(id.into()),
            images: vec![],
        };
        assert!(
            check_history(&[message(), call("a"), call("b"), result("a"), result("b")]).is_ok()
        );
        assert!(check_history(&[message(), call("a"), result("other")]).is_err());
        assert!(check_history(&[message(), call("a"), result("a"), result("a")]).is_err());
    }
    #[test]
    fn expired_and_oversize_responses_are_not_retained() {
        let mut store = ResponsesStore::new(2, 4096, Duration::ZERO);
        store
            .insert("r1".into(), "local".into(), json!({}), vec![message()])
            .unwrap();
        assert!(store.get("r1").is_none());
        assert_eq!(store.bytes, 0);
        let mut store = ResponsesStore::new(2, 8, Duration::from_secs(30));
        assert!(store
            .insert("r1".into(), "local".into(), json!({}), vec![message()])
            .is_err());
    }
}

#[cfg(test)]
mod http_tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
    };

    /// Minimal stub `TensorSource` for tests that never exercise tensor
    /// loading (the `Fallback` text backend answers with an error before
    /// touching the source). Returns `None` for everything.
    struct UnimplementedSource;
    impl super::super::TensorSource for UnimplementedSource {
        fn metadata(&self, _key: &str) -> Option<&crate::core::tensor::MetaValue> {
            None
        }
        fn tensor_info(&self, _name: &str) -> Option<&crate::core::tensor::TensorInfo> {
            None
        }
        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }
    #[test]
    fn jev_context_errors_are_client_errors_but_model_faults_remain_server_errors() {
        assert_eq!(
            jev_scoring_error("Session capacity 23 exceeds model context 2".into()).status(),
            StatusCode::BAD_REQUEST,
        );
        assert_eq!(
            jev_scoring_error("Failed to load model tensor".into()).status(),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    #[test]
    fn ranked_request_uses_the_runtime_top_k_default() {
        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        for default in [0, 19] {
            let mut state = state();
            let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
                unreachable!();
            };
            text.ranked_sampling = RankedSampling {
                top_k: Some(default),
                top_p: Some(1.0),
                seed: true,
            };
            let request = parse_request(&state, Protocol::Chat, &body, true).unwrap();
            assert_eq!(request.top_k, Some(default));
            let mut response = json!({});
            apply_response_request(&mut response, &request, &state);
            assert_eq!(response["top_k"], json!(default));

            let mut explicit = body.clone();
            explicit["top_k"] = json!(7);
            explicit["top_p"] = json!(0.75);
            explicit["seed"] = json!(42);
            let request = parse_request(&state, Protocol::Chat, &explicit, true).unwrap();
            assert_eq!(request.top_k, Some(7));
            assert_eq!(request.top_p, Some(0.75));
            assert_eq!(request.seed, Some(42));
        }
        let request = parse_request(&state(), Protocol::Chat, &body, true).unwrap();
        assert_eq!(request.top_k, None);
    }

    pub(super) fn state() -> AppState {
        AppState {
            compute: crate::compute::ComputePolicy::Cpu,
            model: std::sync::Arc::new(super::super::Backend::Text(super::super::TextBackend {
                arch: "unimplemented".into(),
                pool: std::sync::Arc::new(super::super::ComputePool::new(1)),
                tokenizer: std::sync::Arc::new(
                    super::super::BPETokenizer::from_qwen3_embedded_merges().unwrap(),
                ),
                chat_template: std::sync::Arc::new(crate::prompt::jinja::Options::default()),
                compiled_chat_template: std::sync::Arc::new(None),
                prefill_batch_size: 1,
                context_length: 1024,
                source: std::sync::Arc::new(UnimplementedSource),
                model_path: None,
                mmproj: None,
                mmproj_path: None,
                runtime: None,
                ranked_sampling: RankedSampling::NONE,
                media: None,
            })),
            model_name: "local".into(),
            responses: std::sync::Arc::new(std::sync::Mutex::new(ResponsesStore::default())),
            generation_slot: std::sync::Arc::new(tokio::sync::Semaphore::new(1)),
        }
    }
    #[test]
    fn response_request_metadata_is_reflected() {
        let request = Request {
            model: Some("local".into()),
            messages: vec![Message {
                role: "user".into(),
                text: "x".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            }],
            tools: vec![protocol::Tool {
                name: "f".into(),
                description: Some("d".into()),
                parameters: serde_json::json!({"type":"object"}),
            }],
            choice: protocol::ToolChoice::Named("f".into()),
            max_tokens: 77,
            temperature: 0.25,
            top_p: None,
            top_k: None,
            seed: None,
            controls: Default::default(),
            stream: false,
            include_usage: false,
            stop: vec![],
            store: false,
            previous_response_id: Some("prev".into()),
            instructions: Some("system".into()),
            enable_thinking: None,
        };
        let mut value = serde_json::json!({"object":"response"});
        apply_response_request(&mut value, &request, &state());
        assert_eq!(value["max_output_tokens"], 77);
        assert_eq!(value["temperature"], 0.25);
        assert_eq!(value["tools"][0]["name"], "f");
        assert_eq!(value["tool_choice"]["name"], "f");
        assert_eq!(value["previous_response_id"], "prev");
        assert_eq!(value["instructions"], "system");
        assert_eq!(value["store"], false);
    }
    #[test]
    fn response_store_preserves_streamed_output_order() {
        let state = state();
        let request = Request {
            model: None,
            messages: vec![Message {
                role: "user".into(),
                text: "x".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            }],
            tools: vec![],
            choice: protocol::ToolChoice::None,
            max_tokens: 1,
            temperature: 0.0,
            top_p: None,
            top_k: None,
            seed: None,
            controls: Default::default(),
            stream: true,
            include_usage: false,
            stop: vec![],
            store: true,
            previous_response_id: None,
            instructions: None,
            enable_thinking: None,
        };
        let value = serde_json::json!({"id":"resp_order","object":"response","output":[{"type":"function_call","call_id":"c","name":"f","arguments":"{}"},{"type":"message","content":[]}]});
        let stored = store_response(&state, "resp_order", &request, value).unwrap();
        assert_eq!(stored["output"][0]["type"], "function_call");
        let (_, retrieved, messages) = state.responses.lock().unwrap().get("resp_order").unwrap();
        assert_eq!(retrieved["output"][0]["type"], "function_call");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].calls[0].id, "c");
    }
    #[test]
    fn dropping_cancellation_guard_sets_flag() {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let _guard = CancellationGuard::new(flag.clone());
        }
        assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
    }

    fn grouped_sophon_state(capacity: usize, fail: bool) -> AppState {
        struct Source {
            component: crate::MetaValue,
            arch: crate::MetaValue,
        }
        impl crate::core::tensor::TensorSource for Source {
            fn metadata(&self, key: &str) -> Option<&crate::MetaValue> {
                match key {
                    "sophon_realtime.component" => Some(&self.component),
                    "general.architecture" => Some(&self.arch),
                    _ => None,
                }
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }
        struct Runtime {
            tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
            capacity: usize,
            fail: bool,
        }
        impl crate::ops::generation_runtime::TextRuntime for Runtime {
            fn arch(&self) -> &str {
                "qwen3vl"
            }
            fn context_length(&self) -> usize {
                self.capacity
            }
            fn validate_audio_capability(&self) -> Result<(), String> {
                Ok(())
            }
            fn validate_audio_request(
                &self,
                request: &GenerationRequest,
                audio: &[Vec<f32>],
            ) -> Result<(), String> {
                assert_eq!(audio, [vec![0.0; 160]]);
                self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)
            }
            fn audio_logits(
                &mut self,
                ids: &[u32],
                audio: &[Vec<f32>],
            ) -> Result<Vec<f32>, String> {
                assert_eq!(audio, [vec![0.0; 160]]);
                self.logits(&GenerationRequest::new(ids.to_vec(), 1))
            }
            fn validate_request(
                &self,
                ids: &[u32],
                _: &[Vec<u8>],
                output: usize,
            ) -> Result<(), String> {
                if ids.len() + output > self.capacity {
                    Err("grouped prompt exceeds configured context".into())
                } else {
                    Ok(())
                }
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                panic!("grouped JEV must score logits")
            }
            fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
                if self.fail {
                    return Err("grouped device execution failed".into());
                }
                let prompt = String::from_utf8(
                    request
                        .token_ids
                        .iter()
                        .flat_map(|&id| self.tokenizer.token_piece_bytes(id, true))
                        .collect(),
                )
                .unwrap();
                assert!(
                    prompt.starts_with("PINNED|For each group, select the best option."),
                    "{prompt}"
                );
                assert!(prompt.contains("\"context\": \"ctx\""), "{prompt}");
                assert!(request.images.is_empty() || request.images == [vec![1, 2, 3]]);
                let mut logits = vec![0.0; self.tokenizer.vocab_size()];
                for (label, value) in [("A", 1.0), ("B", 2.0), ("C", 1.0), ("D", 3.0)] {
                    logits[self.tokenizer.token_id(label).unwrap() as usize] = value;
                }
                Ok(logits)
            }
        }
        let mut state = state();
        let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
            unreachable!()
        };
        text.source = Arc::new(Source {
            component: crate::MetaValue::String("thinker".into()),
            arch: crate::MetaValue::String("qwen3vl".into()),
        });
        text.media = Some(crate::models::sophon_realtime::MediaCapabilities {
            audio: true,
            video: true,
        });
        text.compiled_chat_template = Arc::new(Some(
            crate::prompt::jinja::JinjaChatTemplate::compile(
                "PINNED|{{ messages[0].content }}|{{ messages[1].content }}",
                "grouped-test",
            )
            .unwrap(),
        ));
        text.context_length = capacity;
        text.runtime = Some(std::sync::Mutex::new(Box::new(Runtime {
            tokenizer: text.tokenizer.clone(),
            capacity,
            fail,
        })));
        state
    }

    fn grouped_sophon_body(image: bool) -> Value {
        let mut body = json!({"context":"ctx", "mode":"block_choice", "questions":[{"text":"q", "groups":[{"label":"first", "options":["no","yes"]},{"label":"second","options":["other","chosen"]}]}]});
        if image {
            body["image_url"] = json!("data:image/png;base64,AQID");
        }
        body
    }

    async fn post_grouped_audio(state: AppState, body: Value) -> Response {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let context_length = context_length(&state);
            axum::serve(
                listener,
                routes(context_length)
                    .merge(audio_routes(context_length))
                    .with_state(state),
            )
            .await
            .unwrap();
        });
        let response = reqwest::Client::new()
            .post(format!("http://{address}/v1/jev/audio_grouped"))
            .header("content-type", "application/json")
            .body(body.to_string())
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .unwrap();
        let status = response.status();
        let bytes = response.bytes().await.unwrap();
        server.abort();
        Response::builder()
            .status(status)
            .body(axum::body::Body::from(bytes))
            .unwrap()
    }

    #[tokio::test]
    async fn grouped_audio_jev_scores_each_group_and_maps_errors() {
        use base64::Engine as _;
        let wav = crate::format::wav::encode_wav_pcm16_channels(&[0.0; 160], 16_000, 1).unwrap();
        for mode in ["multi_select", "block_choice"] {
            for (capacity, fail, expected) in [
                (1024, false, StatusCode::OK),
                (8, false, StatusCode::BAD_REQUEST),
                (1024, true, StatusCode::INTERNAL_SERVER_ERROR),
            ] {
                let state = grouped_sophon_state(capacity, fail);
                let slot = state.generation_slot.clone();
                let mut body = grouped_sophon_body(false);
                body["mode"] = json!(mode);
                body["audio"] = json!(base64::engine::general_purpose::STANDARD.encode(&wav));
                let response = post_grouped_audio(state, body).await;
                assert_eq!(response.status(), expected);
                assert_eq!(slot.available_permits(), 1);
                if expected == StatusCode::OK {
                    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                        .await
                        .unwrap();
                    let value: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(value["mode"], mode);
                    assert_eq!(value["context"], "ctx");
                    let groups = value["results"][0]["groups"].as_array().unwrap();
                    assert_eq!(groups.len(), 2);
                    for (group, choice, probability) in
                        [(&groups[0], "B", 0.7310586), (&groups[1], "D", 0.8807971)]
                    {
                        assert_eq!(group["choice"], choice);
                        assert!(
                            (group["probabilities"][choice].as_f64().unwrap() - probability).abs()
                                < 1e-6
                        );
                        let sum: f64 = group["probabilities"]
                            .as_object()
                            .unwrap()
                            .values()
                            .map(|p| p.as_f64().unwrap())
                            .sum();
                        assert!((sum - 1.0).abs() < 1e-6);
                    }
                }
            }
        }
        for (key, value) in [
            ("mode", json!("single")),
            ("audio", json!("https://example.com/audio.wav")),
            ("audio", json!("YQ==")),
            ("questions", json!([])),
            (
                "questions",
                json!([{"text":"q","groups":[{"label":"score","options":["bad:NaN","good:1"]}]}]),
            ),
        ] {
            let mut body = grouped_sophon_body(false);
            body["audio"] = json!(base64::engine::general_purpose::STANDARD.encode(&wav));
            body[key] = value;
            let response = post_grouped_audio(grouped_sophon_state(1024, false), body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn sophon_grouped_routes_use_resident_runtime_and_validate_context() {
        for image in [false, true] {
            for (capacity, fail, expected) in [
                (1024, false, StatusCode::OK),
                (8, false, StatusCode::BAD_REQUEST),
                (1024, true, StatusCode::INTERNAL_SERVER_ERROR),
            ] {
                let state = grouped_sophon_state(capacity, fail);
                let body = grouped_sophon_body(image);
                let response = if image {
                    jev_image_grouped(
                        State(state),
                        Ok(Json(serde_json::from_value(body).unwrap())),
                    )
                    .await
                } else {
                    jev_grouped(
                        State(state),
                        Ok(Json(serde_json::from_value(body).unwrap())),
                    )
                    .await
                };
                assert_eq!(
                    response.status(),
                    expected,
                    "image={image}, capacity={capacity}, fail={fail}"
                );
                if expected == StatusCode::OK {
                    let value: Value = serde_json::from_slice(
                        &axum::body::to_bytes(response.into_body(), usize::MAX)
                            .await
                            .unwrap(),
                    )
                    .unwrap();
                    let groups = &value["results"][0]["groups"];
                    assert_eq!(groups[0]["choice"], "B");
                    assert_eq!(groups[1]["choice"], "D");
                    assert!(
                        (groups[0]["probabilities"]["B"].as_f64().unwrap() - 0.7310586).abs()
                            < 1e-6
                    );
                    assert!(
                        (groups[1]["probabilities"]["D"].as_f64().unwrap() - 0.8807971).abs()
                            < 1e-6
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn sophon_grouped_routes_reject_busy_generation_slot() {
        for image in [false, true] {
            let state = grouped_sophon_state(1024, false);
            let _permit = state.generation_slot.clone().try_acquire_owned().unwrap();
            let body = grouped_sophon_body(image);
            let response = if image {
                jev_image_grouped(
                    State(state),
                    Ok(Json(serde_json::from_value(body).unwrap())),
                )
                .await
            } else {
                jev_grouped(
                    State(state),
                    Ok(Json(serde_json::from_value(body).unwrap())),
                )
                .await
            };
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "image={image}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn audio_chat_batch_disconnect_releases_generation_slot() {
        struct Runtime(Arc<tokio::sync::Notify>);
        impl crate::ops::generation_runtime::TextRuntime for Runtime {
            fn arch(&self) -> &str {
                "audio-test"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn validate_audio_capability(&self) -> Result<(), String> {
                Ok(())
            }
            fn validate_audio_request(
                &self,
                _: &GenerationRequest,
                _: &[Vec<f32>],
            ) -> Result<(), String> {
                Ok(())
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                unreachable!()
            }
            fn generate_audio(
                &mut self,
                _: &GenerationRequest,
                _: &[Vec<f32>],
                sink: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                self.0.notify_one();
                for _ in 0..200 {
                    if sink.push_text("chunk") == Flow::Stop {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(crate::ops::generation_runtime::GeneratedText {
                    text: "reply".into(),
                    token_ids: vec![],
                    finish: crate::ops::generation_runtime::Finish::Cancelled,
                })
            }
        }
        use base64::Engine as _;
        let started = Arc::new(tokio::sync::Notify::new());
        let mut state = state();
        let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
            unreachable!()
        };
        let path =
            std::env::temp_dir().join(format!("rmi-audio-cancel-{}.jinja", rand::random::<u64>()));
        std::fs::write(&path, "{{ messages[0].content }}").unwrap();
        text.chat_template = Arc::new(crate::prompt::jinja::Options {
            jinja: true,
            file: Some(path.clone()),
        });
        text.runtime = Some(std::sync::Mutex::new(Box::new(Runtime(started.clone()))));
        let wav = crate::format::wav::encode_wav_pcm16_channels(&[0.0; 160], 16_000, 1).unwrap();
        let request = serde_json::from_value(
            json!({"audio":base64::engine::general_purpose::STANDARD.encode(wav),"max_tokens":4}),
        )
        .unwrap();
        let slot = state.generation_slot.clone();
        let task = tokio::spawn(super::super::audio_chat::handle(
            State(state),
            Ok(Json(request)),
        ));
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        task.abort();
        let _ = task.await;
        let released = tokio::time::timeout(Duration::from_millis(400), slot.acquire_owned()).await;
        std::fs::remove_file(path).unwrap();
        assert!(
            released.is_ok(),
            "batch disconnect left generation occupied"
        );
    }
    #[tokio::test]
    async fn jev_on_a_non_text_backend_is_a_client_error() {
        let mut state = state();
        state.model = std::sync::Arc::new(super::super::Backend::Embedding(
            super::super::EmbeddingBackend {
                source: std::sync::Arc::new(UnimplementedSource),
                mmproj_path: None,
                n_threads: 1,
            },
        ));
        let body: JevScoreRequest = serde_json::from_value(json!({
            "context": "x",
            "questions": [{"text": "q", "options": ["a", "b"]}]
        }))
        .unwrap();
        let response = jev_score(State(state.clone()), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: JevImageScoreRequest = serde_json::from_value(json!({
            "context": "x",
            "image_url": "data:image/png;base64,iVBORw0KGgo=",
            "questions": [{"text": "q", "options": ["a", "b"]}]
        }))
        .unwrap();
        let response = jev_image_score(State(state), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn edgeinstant_jev_uses_its_resident_media_runtime() {
        use crate::ops::generation_runtime::{GeneratedText, TextRuntime};

        struct Source(crate::MetaValue);
        impl crate::core::tensor::TensorSource for Source {
            fn metadata(&self, key: &str) -> Option<&crate::MetaValue> {
                (key == "tokenizer.chat_template").then_some(&self.0)
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }
        struct Runtime {
            tokenizer: Arc<BPETokenizer>,
            has_projector: bool,
        }
        impl TextRuntime for Runtime {
            fn arch(&self) -> &str {
                crate::models::edgeinstant::ARCH
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn validate_request(
                &self,
                _: &[u32],
                images: &[Vec<u8>],
                _: usize,
            ) -> Result<(), String> {
                if !images.is_empty() && !self.has_projector {
                    return Err("EdgeInstant media requires --mmproj".into());
                }
                Ok(())
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<GeneratedText, String> {
                panic!("JEV must use the candidate logits");
            }
            fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
                let prompt = String::from_utf8(
                    request
                        .token_ids
                        .iter()
                        .flat_map(|&id| self.tokenizer.token_piece_bytes(id, true))
                        .collect(),
                )
                .unwrap();
                assert_eq!(prompt.contains("<|image_pad|>"), !request.images.is_empty());
                assert!(
                    request.images.is_empty()
                        || self.has_projector && request.images == [vec![1, 2, 3]]
                );
                let mut logits = vec![0.0; self.tokenizer.vocab_size()];
                logits[self.tokenizer.token_id("B").unwrap() as usize] = 2.0;
                Ok(logits)
            }
        }

        for has_projector in [true, false] {
            let mut state = state();
            let Backend::Text(mut text) = Arc::try_unwrap(state.model).ok().unwrap() else {
                unreachable!();
            };
            let template = "{{ messages[0].content }}|{{ messages[1].content }}";
            text.source = Arc::new(Source(crate::MetaValue::String(template.into())));
            text.arch = crate::models::edgeinstant::ARCH.into();
            text.chat_template = Arc::new(crate::prompt::jinja::Options {
                jinja: true,
                file: None,
            });
            text.compiled_chat_template = Arc::new(Some(
                crate::prompt::jinja::JinjaChatTemplate::compile(template, "edgeinstant-jev-test")
                    .unwrap(),
            ));
            text.media =
                has_projector.then_some(crate::models::sophon_realtime::MediaCapabilities {
                    audio: true,
                    video: true,
                });
            text.runtime = Some(std::sync::Mutex::new(Box::new(Runtime {
                tokenizer: text.tokenizer.clone(),
                has_projector,
            })));
            state.model = Arc::new(Backend::EdgeInstant(super::super::EdgeInstantBackend {
                text,
                voice: None,
            }));

            let single = json!({
                "context": "ctx", "questions": [{"text": "q", "options": ["no", "yes"]}]
            });
            let grouped = json!({
                "context": "ctx", "mode": "block_choice", "questions": [
                    {"text": "q", "groups": [{"label": "first", "options": ["no", "yes"]}]}
                ]
            });
            let text_single = jev_score(
                State(state.clone()),
                Ok(Json(serde_json::from_value(single.clone()).unwrap())),
            )
            .await;
            let text_grouped = jev_grouped(
                State(state.clone()),
                Ok(Json(serde_json::from_value(grouped.clone()).unwrap())),
            )
            .await;

            let mut image_single = single;
            image_single["image_url"] = json!("data:image/png;base64,AQID");
            let mut image_grouped = grouped;
            image_grouped["image_url"] = json!("data:image/png;base64,AQID");
            let image_single = jev_image_score(
                State(state.clone()),
                Ok(Json(serde_json::from_value(image_single).unwrap())),
            )
            .await;
            let image_grouped = jev_image_grouped(
                State(state),
                Ok(Json(serde_json::from_value(image_grouped).unwrap())),
            )
            .await;

            for (response, path, needs_projector) in [
                (text_single, "/results/0/choice", false),
                (text_grouped, "/results/0/groups/0/choice", false),
                (image_single, "/results/0/choice", true),
                (image_grouped, "/results/0/groups/0/choice", true),
            ] {
                let status = response.status();
                let result: Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                        .unwrap();
                if needs_projector && !has_projector {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert!(result.to_string().contains("--mmproj"), "{result}");
                } else {
                    assert_eq!(status, StatusCode::OK);
                    assert_eq!(result.pointer(path), Some(&json!("B")), "{result}");
                }
            }
        }
    }

    #[tokio::test]
    async fn audio_jev_distinguishes_input_errors_from_inference_failures() {
        struct AudioFailure(bool);
        impl crate::ops::generation_runtime::TextRuntime for AudioFailure {
            fn arch(&self) -> &str {
                "audio-test"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn validate_audio_capability(&self) -> Result<(), String> {
                Ok(())
            }
            fn validate_audio_request(
                &self,
                _: &GenerationRequest,
                _: &[Vec<f32>],
            ) -> Result<(), String> {
                if self.0 {
                    Err("audio input exceeds context".into())
                } else {
                    Ok(())
                }
            }
            fn validate_request(&self, _: &[u32], _: &[Vec<u8>], _: usize) -> Result<(), String> {
                if self.0 {
                    Err("media input exceeds context".into())
                } else {
                    Ok(())
                }
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                panic!("JEV must score logits")
            }
            fn audio_logits(&mut self, _: &[u32], _: &[Vec<f32>]) -> Result<Vec<f32>, String> {
                Err("device execution failed".into())
            }
            fn logits(&mut self, _: &GenerationRequest) -> Result<Vec<f32>, String> {
                Err("device execution failed".into())
            }
        }
        use base64::Engine as _;
        let path = std::env::temp_dir().join(format!(
            "rmi-audio-jev-{}-{}.jinja",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(
            &path,
            "{{ messages[0].content }}\n{{ messages[1].content }}",
        )
        .unwrap();
        let wav = crate::format::wav::encode_wav_pcm16_channels(&[0.0; 160], 16_000, 1).unwrap();
        for (invalid, expected) in [
            (true, StatusCode::BAD_REQUEST),
            (false, StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let mut state = state();
            let Backend::Text(text) = std::sync::Arc::get_mut(&mut state.model).unwrap() else {
                unreachable!()
            };
            text.chat_template = std::sync::Arc::new(crate::prompt::jinja::Options {
                jinja: true,
                file: Some(path.clone()),
            });
            text.runtime = Some(std::sync::Mutex::new(Box::new(AudioFailure(invalid))));
            let questions = [crate::app::jev::JevQuestionInput {
                text: "q".into(),
                options: vec!["one".into(), "two".into()],
            }];
            for images in [vec![], vec![vec![1, 2, 3]]] {
                assert_eq!(
                    super::super::audio_chat::score_media(
                        state.model.as_ref(),
                        crate::app::audio_chat::Media {
                            audio: &[],
                            images: &images,
                            video: None
                        },
                        "",
                        &questions,
                        None
                    )
                    .unwrap_err()
                    .0,
                    expected
                );
            }
            let body = serde_json::from_value(json!({"audio":base64::engine::general_purpose::STANDARD.encode(&wav),"questions":[{"text":"q","options":["one","two"]}]})).unwrap();
            let response = super::super::audio_chat::jev(State(state), Ok(Json(body))).await;
            assert_eq!(response.status(), expected);
        }
        std::fs::remove_file(path).unwrap();
    }
    #[tokio::test]
    async fn audio_routes_are_mounted_only_for_the_audio_backend() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let state = state();
            let context_length = context_length(&state);
            axum::serve(listener, routes(context_length).with_state(state))
                .await
                .unwrap();
        });
        let client = reqwest::Client::new();
        for path in ["/v1/audio/chat", "/v1/jev/audio", "/v1/jev/audio_grouped"] {
            let response = client
                .post(format!("http://{address}{path}"))
                .header("content-type", "application/json")
                .body("{}")
                .timeout(Duration::from_secs(5))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
        }
        server.abort();
    }

    #[tokio::test]
    async fn audio_capability_is_checked_before_audio_is_decoded() {
        struct NoAudio;
        impl crate::ops::generation_runtime::TextRuntime for NoAudio {
            fn arch(&self) -> &str {
                "text"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn validate_audio_capability(&self) -> Result<(), String> {
                Err("audio model is not loaded".into())
            }
            fn generate(
                &mut self,
                _: &crate::ops::generation_runtime::GenerationRequest,
                _: &mut dyn crate::ops::generation_runtime::TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                panic!("audio capability must be rejected before decoding")
            }
        }
        let mut state = state();
        let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
            unreachable!()
        };
        text.runtime = Some(std::sync::Mutex::new(Box::new(NoAudio)));
        let path = std::env::temp_dir().join(format!(
            "rmi-audio-capability-{}-{}.jinja",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, "{{ messages[0].content }}").unwrap();
        text.chat_template = Arc::new(crate::prompt::jinja::Options {
            jinja: true,
            file: Some(path.clone()),
        });
        let body: super::super::audio_chat::JevRequest = serde_json::from_value(json!({
            "audio": "not-base64",
            "questions": [{"text": "q", "options": ["a", "b"]}]
        }))
        .unwrap();
        let response = super::super::audio_chat::jev(State(state.clone()), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["error"], "audio model is not loaded");

        let body: super::super::audio_chat::Request = serde_json::from_value(json!({
            "audio": "not-base64",
            "prompt": "x"
        }))
        .unwrap();
        let response = super::super::audio_chat::handle(State(state), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["error"], "audio model is not loaded");
        std::fs::remove_file(path).unwrap();
    }

    #[tokio::test]
    async fn audio_jev_question_budget_is_checked_before_audio_is_decoded() {
        let questions = vec![json!({"text": "q", "options": ["a", "b"]}); 65];
        let body: super::super::audio_chat::JevRequest = serde_json::from_value(json!({
            "audio": "not-base64",
            "questions": questions
        }))
        .unwrap();
        let response = super::super::audio_chat::jev(State(state()), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["error"], "questions must contain at most 64 items");

        let questions = vec![
            json!({
                "text": "q",
                "groups": [{"label": "group", "options": ["a", "b"]}]
            });
            65
        ];
        let body: super::super::audio_chat::GroupedJevRequest = serde_json::from_value(json!({
            "audio": "not-base64",
            "mode": "multi_select",
            "questions": questions
        }))
        .unwrap();
        let response = super::super::audio_chat::jev_grouped(State(state()), Ok(Json(body))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["error"], "questions must contain at most 64 items");
    }

    #[tokio::test]
    async fn count_tokens_reports_expanded_image_prompt_without_generation() {
        struct ImageCount;
        impl crate::ops::generation_runtime::TextRuntime for ImageCount {
            fn arch(&self) -> &str {
                "qwen3vl"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn preflight_prompt(
                &self,
                ids: &[u32],
                images: &[Vec<u8>],
                _: usize,
            ) -> Result<Option<usize>, String> {
                assert!(ids.len() < 82);
                assert_eq!(images.len(), 1);
                Ok(Some(82))
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                panic!("count_tokens must not run generation")
            }
        }
        let mut state = state();
        let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
            unreachable!()
        };
        text.arch = "qwen3vl".into();
        text.runtime = Some(std::sync::Mutex::new(Box::new(ImageCount)));
        let response = count_tokens(State(state), Ok(Json(json!({
            "model": "local",
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": fixtures::synthetic_png_b64()
                }},
                {"type": "text", "text": "describe"}
            ]}]
        })))).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["input_tokens"], 82);
    }

    #[tokio::test]
    async fn image_preflight_errors_are_400_before_streaming_or_generation() {
        struct RejectImage;
        impl crate::ops::generation_runtime::TextRuntime for RejectImage {
            fn arch(&self) -> &str {
                "sensenova_loop"
            }
            fn context_length(&self) -> usize {
                1024
            }
            fn validate_request(
                &self,
                _: &[u32],
                images: &[Vec<u8>],
                _: usize,
            ) -> Result<(), String> {
                assert_eq!(images.len(), 1);
                Err("expanded image exceeds context".into())
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                panic!("invalid input must be rejected before generation")
            }
        }
        for stream in [false, true] {
            let mut state = state();
            let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
                unreachable!()
            };
            text.arch = "sensenova_loop".into();
            text.runtime = Some(std::sync::Mutex::new(Box::new(RejectImage)));
            let response = handle(
                state,
                Protocol::Chat,
                Ok(Json(json!({
                    "model": "local",
                    "max_tokens": 1,
                    "stream": stream,
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": format!(
                            "data:image/png;base64,{}", fixtures::synthetic_png_b64()
                        )}}
                    ]}]
                }))),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(response.headers()["content-type"], "application/json");
            let value: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                    .unwrap();
            assert_eq!(value["error"]["message"], "expanded image exceeds context");
        }
    }

    #[tokio::test]
    async fn invalid_json_and_missing_model_have_protocol_error_bodies() {
        let req = axum::http::Request::builder()
            .header("content-type", "application/json")
            .body(Body::from("{"))
            .unwrap();
        let body = Json::<Value>::from_request(req, &()).await;
        let response = handle(state(), Protocol::Anthropic, body).await;
        assert_eq!(response.status(), 400);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(value["type"], "error");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        let response = handle(
            state(),
            Protocol::Chat,
            Ok(Json(
                serde_json::json!({"model":"missing","messages":[{"role":"user","content":"Hi"}]}),
            )),
        )
        .await;
        assert_eq!(response.status(), 404);
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing"));
    }
}

// ============================================================================
// JEV scoring endpoints
//
// `/v1/jev/score` and `/v1/jev/grouped` expose the CLI `--jev` mode as
// HTTP. The server already has a text-backend `Qwen3` model loaded;
// these handlers call the existing `run_jev_decision_data` /
// `run_jev_grouped_decision_data` (which internally rebuild a fresh
// `Qwen3Session` per question for ephemeral KV cache) on the same
// `TensorSource`.
//
// Two key differences from the chat completions path:
//   - Single forward pass per question, then argmax over label tokens
//     (A/B/C/...) — not autoregressive generation. This gives a true
//     decision score rather than a "max_tokens=1 hack".
//   - Same `TensorSource` shared with the chat path; weight memory is
//     not duplicated.
//
// Single-mode request (text scoring / multi-choice / binary / score):
//
//   POST /v1/jev/score
//   {
//     "context": "The quick brown fox jumps over the lazy dog.",
//     "questions": [
//       {"text": "Is this text well-written?", "options": ["yes", "no"]},
//       {"text": "Which sentence is this?",
//        "options": ["London", "Paris", "Berlin"]}
//     ],
//     "positive": "yes"     // optional, for binary mode
//   }
//
// Grouped (multi-select / block-choice):
//
//   POST /v1/jev/grouped
//   {
//     "context": "An apple on a wooden table.",
//     "questions": [
//       {"text": "Which way should the camera move?",
//        "groups": [
//          {"label": "left",   "options": ["yes", "no"]},
//          {"label": "right",  "options": ["yes", "no"]},
//          {"label": "up",     "options": ["yes", "no"]},
//          {"label": "down",   "options": ["yes", "no"]}
//        ]}
//     ],
//     "mode": "multi_select"   // or "block_choice"
//   }

#[derive(serde::Deserialize)]
struct JevOptionInput {
    text: String,
    options: Vec<String>,
    /// GLiNER2 only. Marks the head multi-label, so the probabilities are
    /// independent sigmoids and every label at or above `cls_threshold`
    /// counts. Ignored by the token-logit scorers.
    #[serde(default)]
    multi_label: bool,
    /// GLiNER2 only. Selection cutoff for a multi-label head.
    #[serde(default)]
    cls_threshold: Option<f64>,
    /// GLiNER2 only. Appended to the head name as the `[P]` prompt, so a
    /// question over a passage can be phrased.
    #[serde(default)]
    prompt: Option<String>,
    /// GLiNER2 only. One description per option, in the same order; the
    /// description becomes part of the encoded prompt.
    #[serde(default)]
    descriptions: Option<Vec<String>>,
}

#[derive(serde::Deserialize)]
struct JevGroupInputHttp {
    label: String,
    options: Vec<String>,
}

#[derive(serde::Deserialize)]
struct JevGroupedOptionInput {
    text: String,
    groups: Vec<JevGroupInputHttp>,
}

#[derive(serde::Deserialize)]
pub struct JevScoreRequest {
    #[serde(default)]
    context: String,
    questions: Vec<JevOptionInput>,
    #[serde(default)]
    positive: Option<String>,
}

#[derive(serde::Deserialize)]
struct JevGroupedRequest {
    #[serde(default)]
    context: String,
    questions: Vec<JevGroupedOptionInput>,
    /// `"multi_select"` or `"block_choice"`. Maps to `JevMode`.
    #[serde(default = "default_grouped_mode")]
    mode: String,
}

fn default_grouped_mode() -> String {
    "multi_select".to_string()
}

/// `POST /v1/jev/boundary` — GLiNER2.5 BoundaryExtractor span extraction and
/// classification over a caller-supplied schema.
///
/// The request carries a raw `schema` object rather than a JEV label set,
/// because the boundary head's contract is the reference's schema shape:
/// `{"entities": ["person", ...], "entity_descriptions": {...},
/// "classifications": [{"task": ..., "labels": [...], ...}]}`. Field order
/// fixes the query order, so it is preserved exactly as sent. Going through
/// `JevScoreRequest` and flattening it into a label set would lose the
/// descriptions and the group structure, so this is a separate request type.
// `pub(super)` rather than `pub`: `AppState` is private to `server`, and a
// wider handler re-exports that private type in its signature (lint
// `private_interfaces`). `pub(super)` is exactly `AppState`'s own visibility,
// and `mod.rs` is the only caller.
pub(super) async fn jev_boundary(
    State(state): State<AppState>,
    body: Result<Json<BoundaryRequest>, JsonRejection>,
) -> Response {
    let _compute_scope = state.compute.enter_legacy_scope();
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let boundary = match state.model.as_ref() {
        Backend::Gliner2Boundary(boundary) => boundary,
        // The router only mounts this on the boundary backend, so reaching here
        // means the dispatch table and the handler disagree.
        _ => {
            return jev_error(
                StatusCode::NOT_FOUND,
                "this server is not a GLiNER2 boundary model".to_string(),
            )
        }
    };
    let (tasks, kinds) = match crate::app::parse_boundary_schema(&req.schema) {
        Ok(parsed) => parsed,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };
    if req.context.trim().is_empty() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            "context must contain some text".to_string(),
        );
    }
    let model = match crate::models::gliner_boundary::BoundaryModel::from_source(
        boundary.source.as_ref(),
    ) {
        Ok(model) => model,
        Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    // The long-document path returns the reference's *merged, formatted* payload,
    // which is a different shape from the single-pass response below: no per-span
    // logit, no query-head diagnostics, no separate relation array. So the two
    // paths cannot share a response body, and the caller opts in by sending
    // `chunk_size`.
    if let Some(chunk_size) = req.chunk_size {
        let long = crate::app::LongDocumentOptions {
            chunk_size,
            chunk_overlap: req.chunk_overlap.unwrap_or(64),
            include_confidence: req.include_confidence.unwrap_or(true),
            include_spans: req.include_spans.unwrap_or(true),
            overlap_policy: None,
        };
        let overlap_policy = match crate::models::gliner_boundary::boundary_overlap_policy(&model) {
            Ok(policy) => policy.as_str().to_string(),
            Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        return match crate::app::extract_long_document(
            &model,
            &req.context,
            &tasks,
            &kinds,
            boundary.n_threads,
            req.threshold,
            crate::app::BoundarySchemaOptions {
                record_metadata: req.schema.get("record_metadata"),
                field_metadata: req.schema.get("field_metadata"),
                entity_metadata: req.schema.get("entity_metadata"),
                relation_metadata: req.schema.get("relation_metadata"),
                schema: Some(&req.schema),
            },
            long,
        ) {
            Ok(merged) => Json(json!({
                "mode": "boundary_long_document",
                "context": req.context,
                "overlap_policy": overlap_policy,
                "chunk_size": long.chunk_size,
                "chunk_overlap": long.chunk_overlap,
                "result": merged,
            }))
            .into_response(),
            Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }

    let result = match crate::app::run_gliner2_boundary_extract(
        &model,
        &req.context,
        &tasks,
        &kinds,
        boundary.n_threads,
        req.threshold,
        // A `json_structures` group only becomes a record when the schema
        // annotates it with a `mode`; otherwise it takes the legacy structure
        // path, which reports one instance per group.
        crate::app::BoundarySchemaOptions {
            record_metadata: req.schema.get("record_metadata"),
            field_metadata: req.schema.get("field_metadata"),
            // Per-label and per-relation-type overrides. `entity_metadata` is
            // keyed by label while `field_metadata` is keyed
            // `<group>.<field>`, matching the reference's two lookups.
            entity_metadata: req.schema.get("entity_metadata"),
            relation_metadata: req.schema.get("relation_metadata"),
            schema: Some(&req.schema),
        },
    ) {
        Ok(result) => result,
        Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    // The head-level diagnostics (abstention margin, predicted count) ride along
    // because a caller whose spans all vanish needs to tell "the model said no"
    // apart from "the threshold was too high", and the threshold is a
    // per-request knob here.
    let overlap_policy = match crate::models::gliner_boundary::boundary_overlap_policy(&model) {
        Ok(policy) => policy.as_str().to_string(),
        Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    // `QueryHeads` keeps the two scalar heads as parallel per-query vectors, so
    // they are zipped by index rather than iterated as records.
    let heads: Vec<serde_json::Value> = (0..result.query_names.len())
        .map(|index| {
            json!({
                "field": result.query_names[index],
                "null_logit": result.query_heads.null_logits.get(index),
                "count_log_rate": result.query_heads.count_log_rates.get(index),
            })
        })
        .collect();
    let relations: Vec<serde_json::Value> = result
        .relations
        .iter()
        .map(|relation| {
            json!({
                "relation": relation.relation_type,
                "score": relation.score,
                "head": relation.head_text,
                "head_start": relation.head_start,
                "head_end": relation.head_end,
                "tail": relation.tail_text,
                "tail_start": relation.tail_start,
                "tail_end": relation.tail_end,
            })
        })
        .collect();
    let classifications: Vec<serde_json::Value> = result
        .classifications
        .iter()
        .map(|group| {
            json!({
                "task": group.task,
                "activation": group.activation,
                "labels": group.labels,
                "probabilities": group.probabilities,
                "logits": group.logits,
                "selected": group.selected,
                "choice_label": group.choice_label,
            })
        })
        .collect();
    let records: Vec<serde_json::Value> = result
        .records
        .iter()
        .map(|record| {
            json!({
                "task": record.task,
                "mode": record.mode,
                "score": record.score,
                "anchor_span": record.anchor_span.map(|(start, end)| json!([start, end])),
                "fields": record
                    .fields
                    .iter()
                    .map(|(query_id, spans)| {
                        (
                            query_id.to_string(),
                            json!(spans
                                .iter()
                                .map(|(start, end)| json!({
                                    "start": start,
                                    "end": end,
                                    "text": result.words[*start..*end].join(" "),
                                }))
                                .collect::<Vec<_>>()),
                        )
                    })
                    .collect::<serde_json::Map<String, serde_json::Value>>(),
            })
        })
        .collect();
    let spans: Vec<serde_json::Value> = result
        .spans
        .iter()
        .map(|span| {
            json!({
                "field": span.field,
                "score": span.score,
                "start": span.start,
                "end": span.end,
                "text": span.text,
                "logit": span.logit,
            })
        })
        .collect();
    Json(json!({
        "mode": "boundary",
        "context": req.context,
        "overlap_policy": overlap_policy,
        "spans": spans,
        "relations": relations,
        "records": records,
        "classifications": classifications,
        "query_heads": heads,
    }))
    .into_response()
}

/// Body for `POST /v1/jev/boundary`.
#[derive(Debug, serde::Deserialize)]
pub(super) struct BoundaryRequest {
    /// The text to extract from. The reference's inference collator appends a
    /// sentence-final `.` when the text lacks one, and this path does the same
    /// inside `extract`.
    pub context: String,
    /// The extraction schema, in the reference's own shape. See the handler doc.
    pub schema: serde_json::Value,
    /// Span score threshold. Defaults to the checkpoint's `pair_threshold`.
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Word window size for the long-document path. Omit to extract the context
    /// in one pass; set it to scan the document in overlapping windows and merge,
    /// as `extract_long` does.
    ///
    /// Off by default rather than defaulting to the reference's 384 because this
    /// endpoint's existing contract is a single-pass extraction with per-span
    /// diagnostics; a silent switch to chunked scanning would change the response
    /// shape for every current caller.
    #[serde(default)]
    pub chunk_size: Option<usize>,
    /// Words each window shares with the next. Must be smaller than
    /// `chunk_size`.
    #[serde(default)]
    pub chunk_overlap: Option<usize>,
    /// Keep `confidence` in the merged payload. Defaults to true on the long
    /// path, matching `strip_span_metadata`'s callers there.
    #[serde(default)]
    pub include_confidence: Option<bool>,
    /// Keep `start`/`end` in the merged payload. Defaults to true on the long
    /// path.
    #[serde(default)]
    pub include_spans: Option<bool>,
}

pub async fn jev_score(
    State(state): State<AppState>,
    body: Result<Json<JevScoreRequest>, JsonRejection>,
) -> Response {
    let req = match read_jev_request(body, |req| &req.questions) {
        Ok(req) => req,
        Err(response) => return response,
    };
    if let Backend::Gliner2(gliner2) = state.model.as_ref() {
        let _compute_scope = state.compute.enter_legacy_scope();
        // The label set is caller-supplied, exactly like the other JEV modes,
        // so the request shape does not change.  Each question is one task:
        // the question text is the head name, the options are its labels.
        let tasks: Vec<crate::app::LabelSet> = req
            .questions
            .iter()
            .map(|q| crate::app::LabelSet {
                name: q.text.clone(),
                labels: q.options.clone(),
                descriptions: q.descriptions.clone(),
                multi_label: q.multi_label,
                cls_threshold: q.cls_threshold,
                prompt: q.prompt.clone(),
            })
            .collect();
        let schema = match crate::app::schema_from_label_sets(&tasks) {
            Ok(schema) => schema,
            Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
        };
        let tasks = match crate::app::parse_schema(&schema) {
            Ok(tasks) => tasks,
            Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
        };
        let model = match crate::models::gliner::GlinerModel::from_source_with_tokenizer(
            gliner2.source.as_ref(),
            gliner2.tokenizer.clone(),
        ) {
            Ok(model) => model,
            Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        let results = match crate::app::run_gliner2_scoring(
            &model,
            &tasks,
            &req.context,
            gliner2.n_threads,
        ) {
            Ok(r) => r,
            Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        return Json(json!({
            "mode": "single",
            "context": req.context,
            "results": results,
        }))
        .into_response();
    }

    let source = match text_source(&state) {
        Ok(s) => s,
        // A JEV request against a server that is not running a text model
        // is a client error, not a fault.
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };

    let questions = score_inputs(req.questions);
    let positive = req.positive.as_deref();

    if state.model.uses_media_jev_runtime() {
        if let Err(e) = crate::app::jev::prepare_jev_questions(&questions, positive) {
            return jev_error(StatusCode::BAD_REQUEST, e);
        }
        let permit = match state.generation_slot.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(e) => return jev_error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
        };
        let model = Arc::clone(&state.model);
        let context = req.context.clone();
        let positive = req.positive.clone();
        let result = super::compute_task(state.compute, move || {
            let _permit = permit;
            super::audio_chat::score_media(
                model.as_ref(),
                crate::app::audio_chat::Media {
                    audio: &[],
                    images: &[],
                    video: None,
                },
                &context,
                &questions,
                positive.as_deref(),
            )
        })
        .await;
        return match result {
            Ok(Ok(results)) => {
                Json(json!({"mode":"single","context":req.context,"results":results}))
                    .into_response()
            }
            Ok(Err((status, e))) => jev_error(status, e),
            Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }

    let _compute_scope = state.compute.enter_legacy_scope();
    let threads = jev_threads(&state);
    let prefill_batch_size = jev_prefill_batch_size(&state);

    // A CLM backend scores by cosine instead of by label logit.  The
    // heads come from startup (--clm-head), so the request shape is
    // unchanged and a caller cannot tell the two apart.
    if let Backend::Clm(clm) = state.model.as_ref() {
        let results = match crate::app::run_clm_scoring(
            clm.model.as_ref(),
            &clm.tokenizer,
            &clm.heads,
            &req.context,
            &questions,
        ) {
            Ok(r) => r,
            Err(e) => return jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        return Json(json!({
            "mode": "single",
            "context": req.context,
            "results": results,
        }))
        .into_response();
    }

    let (jinja, max_context) = jev_prompt_options(&state);
    let results = match crate::app::run_jev_decision_data(
        source,
        &req.context,
        &questions,
        positive,
        threads,
        prefill_batch_size,
        jinja,
        max_context,
    ) {
        Ok(r) => r,
        Err(e) => return jev_scoring_error(e),
    };

    Json(json!({
        "mode": "single",
        "context": req.context,
        "results": results,
    }))
    .into_response()
}

async fn jev_grouped(
    State(state): State<AppState>,
    body: Result<Json<JevGroupedRequest>, JsonRejection>,
) -> Response {
    let req = match read_jev_request(body, |req| &req.questions) {
        Ok(req) => req,
        Err(response) => return response,
    };
    let mode = match grouped_mode(&req.mode) {
        Ok(mode) => mode,
        Err(response) => return response,
    };
    let source = match text_source(&state) {
        Ok(s) => s,
        // A JEV request against a server that is not running a text model
        // is a client error, not a fault.
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };

    let questions = grouped_inputs(req.questions);
    if state.model.uses_media_jev_runtime() {
        return runtime_grouped_jev(state, req.context, questions, mode, None, None).await;
    }

    let _compute_scope = state.compute.enter_legacy_scope();
    let threads = jev_threads(&state);
    let prefill_batch_size = jev_prefill_batch_size(&state);

    let (jinja, max_context) = jev_prompt_options(&state);
    let results = match crate::app::run_jev_grouped_decision_data(
        source,
        &req.context,
        &questions,
        mode,
        threads,
        prefill_batch_size,
        jinja,
        max_context,
    ) {
        Ok(r) => r,
        Err(e) => return jev_scoring_error(e),
    };

    Json(json!({
        "mode": match mode {
            crate::app::JevMode::MultiSelect => "multi_select",
            crate::app::JevMode::BlockChoice => "block_choice",
            _ => "unknown",
        },
        "context": req.context,
        "results": results,
    }))
    .into_response()
}

fn read_jev_request<T, Q>(
    body: Result<Json<T>, JsonRejection>,
    questions: impl FnOnce(&T) -> &[Q],
) -> Result<T, Response> {
    let Json(request) =
        body.map_err(|e| jev_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))?;
    if questions(&request).is_empty() {
        return Err(jev_error(
            StatusCode::BAD_REQUEST,
            "questions must contain at least one item".into(),
        ));
    }
    Ok(request)
}

fn grouped_mode(mode: &str) -> Result<crate::app::JevMode, Response> {
    match mode {
        "multi_select" => Ok(crate::app::JevMode::MultiSelect),
        "block_choice" => Ok(crate::app::JevMode::BlockChoice),
        other => Err(jev_error(
            StatusCode::BAD_REQUEST,
            format!("mode must be 'multi_select' or 'block_choice', got {other:?}"),
        )),
    }
}

fn score_inputs(questions: Vec<JevOptionInput>) -> Vec<crate::app::JevQuestionInput> {
    questions
        .into_iter()
        .map(|q| crate::app::JevQuestionInput {
            text: q.text,
            options: q.options,
        })
        .collect()
}

async fn template_jev_score(
    State(state): State<AppState>,
    body: Result<Json<JevScoreRequest>, JsonRejection>,
) -> Response {
    let req = match read_jev_request(body, |req| &req.questions) {
        Ok(req) => req,
        Err(response) => return response,
    };
    let questions = score_inputs(req.questions);
    let prepared = match crate::app::prepare_jev_questions(&questions, req.positive.as_deref()) {
        Ok(questions) => questions,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };
    run_text_jev(state, move |_, scorer| {
        let results = scorer.score(&req.context, &prepared, true)?;
        Ok(json!({"mode":"single", "context":req.context, "results":results}))
    })
    .await
}

async fn template_jev_grouped(
    State(state): State<AppState>,
    body: Result<Json<JevGroupedRequest>, JsonRejection>,
) -> Response {
    let req = match read_jev_request(body, |req| &req.questions) {
        Ok(req) => req,
        Err(response) => return response,
    };
    let mode = match grouped_mode(&req.mode) {
        Ok(mode) => mode,
        Err(response) => return response,
    };
    let prepared =
        match crate::app::prepare_jev_grouped_questions(&grouped_inputs(req.questions), mode) {
            Ok(questions) => questions,
            Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
        };
    run_text_jev(state, move |text, scorer| {
        let results = scorer.score_grouped(text.source.clone(), &req.context, &prepared, true)?;
        Ok(json!({"mode":req.mode, "context":req.context, "results":results}))
    })
    .await
}

async fn run_text_jev(
    state: AppState,
    score: impl FnOnce(&TextBackend, &mut crate::app::jev::TemplateScorer<'_>) -> Result<Value, String>
        + Send
        + 'static,
) -> Response {
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return jev_error(
                StatusCode::TOO_MANY_REQUESTS,
                "Another generation is running; retry after it completes".into(),
            )
        }
    };
    let result = super::compute_task(state.compute, move || {
        let _permit = permit;
        let text = state
            .model
            .text_backend()
            .ok_or("JEV requires a text backend")?;
        let template = text
            .compiled_chat_template
            .as_ref()
            .as_ref()
            .ok_or("JEV requires a compiled chat template")?;
        let mut runtime = text
            .runtime
            .as_ref()
            .ok_or("JEV requires a text runtime")?
            .lock()
            .map_err(|e| e.to_string())?;
        let mut scorer =
            crate::app::jev::TemplateScorer::new(runtime.as_mut(), &text.tokenizer, template)?;
        score(text, &mut scorer)
    })
    .await;
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) => jev_scoring_error(e),
        Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn grouped_inputs(
    questions: Vec<JevGroupedOptionInput>,
) -> Vec<crate::app::JevGroupedQuestionInput> {
    questions
        .into_iter()
        .map(|q| crate::app::JevGroupedQuestionInput {
            text: q.text,
            groups: q
                .groups
                .into_iter()
                .map(|g| crate::app::JevGroupInput {
                    label: g.label,
                    options: g.options,
                })
                .collect(),
        })
        .collect()
}

async fn runtime_grouped_jev(
    state: AppState,
    context: String,
    questions: Vec<crate::app::JevGroupedQuestionInput>,
    mode: crate::app::JevMode,
    image: Option<String>,
    temperature: Option<f32>,
) -> Response {
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(e) => return jev_error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
    };
    let result = super::compute_task(state.compute, move || {
        let _permit = permit;
        crate::app::prepare_jev_grouped_questions(&questions, mode)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let images = if let Some(image) = image {
            let path = decode_image_to_tempfile(&image).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            let bytes = std::fs::read(&path).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
            let _ = std::fs::remove_file(path);
            vec![bytes?]
        } else { vec![] };
        let results = super::audio_chat::score_grouped_media(state.model.as_ref(),
            crate::app::audio_chat::Media { audio: &[], images: &images, video: None },
            &context, &questions, mode)?;
        let mut value = json!({"mode":if mode == crate::app::JevMode::MultiSelect {"multi_select"} else {"block_choice"},"context":context,"results":results});
        if let Some(temperature) = temperature { value["temperature"] = json!(temperature); }
        Ok::<_, (StatusCode, String)>(value)
    }).await;
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err((status, e))) => jev_error(status, e),
        Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn text_source(state: &AppState) -> Result<Arc<dyn crate::core::tensor::TensorSource>, String> {
    if let Some(text) = state.model.text_backend() {
        return Ok(Arc::clone(&text.source));
    }
    match state.model.as_ref() {
        // CLM owns an encoder too; it just scores differently.
        Backend::Clm(clm) => Ok(Arc::clone(&clm.source)),
        other => Err(format!(
            "/v1/jev/* requires a text backend (got {})",
            backend_label(other)
        )),
    }
}

fn backend_label(b: &Backend) -> &'static str {
    b.label()
}

fn jev_prompt_options(state: &AppState) -> (crate::prompt::jinja::Options, usize) {
    match state.model.text_backend() {
        Some(text) => (text.chat_template.as_ref().clone(), text.context_length),
        None => (crate::prompt::jinja::Options::default(), usize::MAX),
    }
}

fn jev_threads(state: &AppState) -> usize {
    if let Some(text) = state.model.text_backend() {
        return text.pool.n_threads();
    }
    match state.model.as_ref() {
        Backend::Clm(clm) => clm.model.pool().n_threads(),
        Backend::Gliner2(gliner2) => gliner2.n_threads,
        _ => 1,
    }
}

fn jev_prefill_batch_size(state: &AppState) -> usize {
    if let Some(text) = state.model.text_backend() {
        return text.prefill_batch_size;
    }
    match state.model.as_ref() {
        Backend::Clm(clm) => clm.prefill_batch_size,
        _ => 64,
    }
}

fn jev_scoring_error(message: String) -> Response {
    let status = if message.contains("exceeds model context") {
        StatusCode::BAD_REQUEST
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    jev_error(status, message)
}

fn jev_error(status: StatusCode, message: String) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": "invalid_request_error"}})),
    )
        .into_response()
}

// ============================================================================
// Multimodal JEV endpoints (`/v1/jev/image`, `/v1/jev/image_grouped`)
//
// Both modes read final-position logits from the shared multimodal forward.
// Single mode normalizes over A..Z candidates; grouped mode normalizes each
// group independently after one forward per question, sharing CLI payloads.
//
// Both endpoints require `--mmproj` at server startup; without it
// they return 400 with a clear error message.

#[derive(serde::Deserialize)]
struct JevImageScoreRequest {
    /// Either `context` (string) or `image_url` (data URL or http URL).
    /// If absent, defaults to the same `context` field as text JEV.
    #[serde(default)]
    context: String,
    /// `data:image/png;base64,...` or `https://...`. Decoded and
    /// written to a temp file under the OS temp dir.
    image_url: String,
    questions: Vec<JevOptionInput>,
    #[serde(default)]
    positive: Option<String>,
    /// Default 0.7. Recorded for response metadata; multimodal JEV
    /// uses argmax over label logits so the value does not affect
    /// scoring itself.
    #[serde(default = "default_multimodal_temperature")]
    temperature: f32,
}

async fn jev_image_score(
    State(state): State<AppState>,
    body: Result<Json<JevImageScoreRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    if req.image_url.is_empty() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            "image_url is required for /v1/jev/image".to_string(),
        );
    }
    if req.questions.is_empty() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            "questions must contain at least one item".to_string(),
        );
    }

    // The image modes need the text backend's tokenizer. Asking a server
    // that runs something else is a client error, not a fault, so say so
    // before the image is decoded.
    if text_tokenizer(&state).is_none() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            format!(
                "/v1/jev/image requires a text backend (got {})",
                backend_label(state.model.as_ref())
            ),
        );
    }
    if state.model.uses_media_jev_runtime() {
        let permit = match state.generation_slot.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(e) => return jev_error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
        };
        let context = req.context.clone();
        let result = super::compute_task(state.compute, move || {
            let _permit = permit;
            let questions = req
                .questions
                .into_iter()
                .map(|q| crate::app::jev::JevQuestionInput {
                    text: q.text,
                    options: q.options,
                })
                .collect::<Vec<_>>();
            crate::app::jev::prepare_jev_questions(&questions, req.positive.as_deref())
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            let path = decode_image_to_tempfile(&req.image_url)
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            let bytes = std::fs::read(&path)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
            let _ = std::fs::remove_file(path);
            super::audio_chat::score_media(
                state.model.as_ref(),
                crate::app::audio_chat::Media {
                    audio: &[],
                    images: &[bytes?],
                    video: None,
                },
                &req.context,
                &questions,
                req.positive.as_deref(),
            )
        })
        .await;
        return match result {
            Ok(Ok(results)) => {
                Json(json!({"mode":"single", "context":context, "results":results})).into_response()
            }
            Ok(Err((status, e))) => jev_error(status, e),
            Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }
    let image_path = match decode_image_to_tempfile(&req.image_url) {
        Ok(p) => p,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };
    let result = run_image_jev_blocking(
        state,
        image_path.clone(),
        req.context.clone(),
        req.questions,
        req.positive,
        req.temperature,
    )
    .await;
    // Best-effort cleanup of the temp file; if `run_image_jev_blocking`
    // returned early via an error path the file is still dropped on
    // process exit because we used `NamedTempFile`-equivalent paths.
    let _ = std::fs::remove_file(&image_path);

    match result {
        Ok(results) => Json(json!({
            "mode": "single",
            "context": req.context,
            "results": results,
        }))
        .into_response(),
        Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(serde::Deserialize)]
struct JevImageGroupedRequest {
    #[serde(default)]
    context: String,
    image_url: String,
    questions: Vec<JevGroupedOptionInput>,
    /// `"multi_select"` or `"block_choice"`. Maps to `JevMode`.
    #[serde(default = "default_grouped_mode")]
    mode: String,
    /// Default 0.7. Recorded for response metadata; multimodal JEV
    /// uses argmax over label logits so the value does not affect
    /// scoring itself.
    #[serde(default = "default_multimodal_temperature")]
    temperature: f32,
}

fn default_multimodal_temperature() -> f32 {
    0.7
}

async fn jev_image_grouped(
    State(state): State<AppState>,
    body: Result<Json<JevImageGroupedRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    if req.image_url.is_empty() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            "image_url is required for /v1/jev/image_grouped".to_string(),
        );
    }
    if req.questions.is_empty() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            "questions must contain at least one item".to_string(),
        );
    }
    match req.mode.as_str() {
        "multi_select" | "block_choice" => {}
        other => {
            return jev_error(
                StatusCode::BAD_REQUEST,
                format!("mode must be 'multi_select' or 'block_choice', got {other:?}"),
            );
        }
    }

    // The image modes need the text backend's tokenizer. Asking a server
    // that runs something else is a client error, not a fault, so say so
    // before the image is decoded.
    if text_tokenizer(&state).is_none() {
        return jev_error(
            StatusCode::BAD_REQUEST,
            format!(
                "/v1/jev/image requires a text backend (got {})",
                backend_label(state.model.as_ref())
            ),
        );
    }
    if state.model.uses_media_jev_runtime() {
        let mode = if req.mode == "multi_select" {
            crate::app::JevMode::MultiSelect
        } else {
            crate::app::JevMode::BlockChoice
        };
        return runtime_grouped_jev(
            state,
            req.context,
            grouped_inputs(req.questions),
            mode,
            Some(req.image_url),
            Some(req.temperature),
        )
        .await;
    }
    let image_path = match decode_image_to_tempfile(&req.image_url) {
        Ok(p) => p,
        Err(e) => return jev_error(StatusCode::BAD_REQUEST, e),
    };

    let grouped_result = run_image_grouped_jev_blocking(
        state,
        image_path.clone(),
        req.context.clone(),
        req.questions,
        req.mode.clone(),
        req.temperature,
    )
    .await;
    let _ = std::fs::remove_file(&image_path);

    match grouped_result {
        Ok(payload) => Json(json!({
            "context": req.context,
            "results": payload.get("results").cloned().unwrap_or(json!([])),
            "mode": payload.get("mode").and_then(|v| v.as_str()).unwrap_or("multi_select"),
            "temperature": payload.get("temperature").cloned().unwrap_or(json!(0.7)),
        }))
        .into_response(),
        Err(e) => jev_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Per-question image JEV: build a multimodal chat prompt whose
/// response is constrained to A..Z letter labels, run multimodal
/// logits-only forward, and apply softmax + argmax over the
/// per-label token logits. Mirrors the text-only `JEVResult` shape
/// so the response can be consumed uniformly. Temperature is
/// accepted in the request body but does not affect argmax-based
/// scoring; it is recorded for the response metadata only.
async fn run_image_jev_blocking(
    state: AppState,
    image_path: std::path::PathBuf,
    context: String,
    questions: Vec<JevOptionInput>,
    positive: Option<String>,
    temperature: f32,
) -> Result<Vec<serde_json::Value>, String> {
    let tokenizer = text_tokenizer(&state).ok_or_else(|| {
        "/v1/jev/image requires a text backend with a loaded tokenizer".to_string()
    })?;
    let mut results = Vec::with_capacity(questions.len());
    for q in questions {
        let n_options = q.options.len();
        if !(2..=26).contains(&n_options) {
            return Err(format!(
                "Question {:?} has {} options; multimodal JEV supports 2..=26 (A..Z)",
                q.text, n_options
            ));
        }
        let labels: Vec<char> = (b'A'..=(b'A' + n_options as u8 - 1))
            .map(|b| b as char)
            .collect();
        // Reuse the CLI scorer's preparation verbatim: same mode
        // selection, same system wording and, critically, the same payload
        // bytes. `serde_json::json!` orders `candidates` alphabetically while
        // `jev_payload_json` keeps insertion order, and that difference alone
        // shifts the token ids enough to move the label logits.
        let prepared = crate::app::prepare_jev_questions(
            &[crate::app::JevQuestionInput {
                text: q.text.clone(),
                options: q.options.clone(),
            }],
            positive.as_deref(),
        )?
        .into_iter()
        .next()
        .ok_or("multimodal JEV produced no prepared question")?;
        let system_prompt = crate::app::jev_system_prompt(prepared.mode);
        // The user turn holds only the scored payload; `system_prompt` is
        // forwarded separately so the multimodal helper renders it as its own
        // system turn. Folding the two into one string here would put the
        // instructions in the user turn, which is what this endpoint used to do
        // and which scored worse than the CLI.
        let user_payload = crate::app::jev_payload_json(&context, &prepared)?;
        let logits = run_multimodal_text_only(
            state.clone(),
            image_path.clone(),
            user_payload,
            system_prompt.to_string(),
        )
        .await?;
        let label_token_ids: Vec<u32> = labels
            .iter()
            .map(|l| {
                let s = l.to_string();
                tokenizer
                    .encode(
                        &s,
                        crate::core::tokenizer::EncodeOptions {
                            add_special: false,
                            parse_special: false,
                        },
                    )
                    .into_iter()
                    .next()
                    .unwrap_or(0)
            })
            .collect();
        let label_logits: Vec<f32> = label_token_ids
            .iter()
            .map(|&id| {
                logits
                    .get(id as usize)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY)
            })
            .collect();
        let probs = softmax(&label_logits);
        let chosen_idx = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let chosen = labels[chosen_idx];
        let confidence = probs[chosen_idx];
        let entropy = -probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| p * p.ln())
            .sum::<f32>();
        let second_best = probs
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != chosen_idx)
            .map(|(_, &p)| p)
            .fold(f32::NEG_INFINITY, f32::max);
        let margin = confidence - second_best;

        let probs_map: serde_json::Map<String, serde_json::Value> = labels
            .iter()
            .zip(probs.iter())
            .map(|(l, p)| (l.to_string(), serde_json::json!(p)))
            .collect();
        let mut obj = serde_json::json!({
            "mode": if prepared.mode == crate::app::JevMode::Binary {
                "binary"
            } else {
                "choice"
            },
            "question": q.text,
            "labels": labels.iter().map(|l| l.to_string()).collect::<Vec<_>>(),
            "descriptions": q.options,
            "probabilities": probs_map,
            "choice": chosen.to_string(),
            "chosen_index": chosen_idx,
            "confidence": confidence,
            "entropy": entropy,
            "margin": margin,
            "temperature": temperature,
            "method": "multimodal_logits_argmax",
        });
        if prepared.mode == crate::app::JevMode::Binary {
            let pos_ch = positive
                .as_deref()
                .unwrap()
                .chars()
                .next()
                .unwrap_or('A')
                .to_ascii_uppercase();
            let pos_idx = labels.iter().position(|l| *l == pos_ch).unwrap_or(0);
            obj.as_object_mut().unwrap().insert(
                "positive".to_string(),
                serde_json::Value::String(pos_ch.to_string()),
            );
            obj.as_object_mut()
                .unwrap()
                .insert("probability".to_string(), serde_json::json!(probs[pos_idx]));
        }
        results.push(obj);
    }
    Ok(results)
}

/// Logits-only multimodal grouped JEV: build a prompt listing every
/// group's options (labels are continuous A..Z across groups, like
/// the CLI's text JEV grouped path), run multimodal forward once,
/// and apply per-group softmax over the label token logits.
async fn run_image_grouped_jev_blocking(
    state: AppState,
    image_path: std::path::PathBuf,
    context: String,
    grouped_questions: Vec<JevGroupedOptionInput>,
    mode: String,
    temperature: f32,
) -> Result<serde_json::Value, String> {
    let tokenizer = text_tokenizer(&state).ok_or_else(|| {
        "/v1/jev/image_grouped requires a text backend with a loaded tokenizer".to_string()
    })?;
    let mode_label = match mode.as_str() {
        "multi_select" => "multi_select",
        "block_choice" => "block_choice",
        other => {
            return Err(format!(
                "mode must be 'multi_select' or 'block_choice', got {other:?}"
            ));
        }
    };
    let mut results = Vec::with_capacity(grouped_questions.len());
    for q in grouped_questions {
        if q.groups.is_empty() {
            return Err(format!(
                "Question {:?} has no groups; provide at least one group",
                q.text
            ));
        }
        let mut total_options = 0usize;
        let mut next_label: u8 = b'A';
        let mut all_group_labels: Vec<Vec<char>> = Vec::with_capacity(q.groups.len());
        for g in q.groups.iter() {
            if g.options.len() < 2 {
                return Err(format!("Group {:?} needs at least 2 options", g.label));
            }
            total_options += g.options.len();
            if total_options > 26 {
                return Err(format!(
                    "Question {:?} exceeds 26 total options (current: {})",
                    q.text, total_options
                ));
            }
            // Labels are continuous A..Z across groups (matching the
            // CLI's text JEV grouped path). The model sees a prompt
            // listing all groups and emits one label per group in
            // sequence, so the logits at the LAST position encode
            // per-group preferences via the shared label-token
            // vocabulary. Per-group softmax normalises independently.
            let n = g.options.len() as u8;
            let group_letters: Vec<char> =
                (next_label..(next_label + n)).map(|b| b as char).collect();
            next_label += n;
            all_group_labels.push(group_letters);
        }
        // Reuse the CLI grouped scorer's preparation and payload builder so
        // both paths emit identical bytes; `serde_json::json!` here ordered the
        // candidates alphabetically, which shifted the token ids versus the CLI.
        let prepared = crate::app::prepare_jev_grouped_questions(
            &[crate::app::JevGroupedQuestionInput {
                text: q.text.clone(),
                groups: q
                    .groups
                    .iter()
                    .map(|g| crate::app::JevGroupInput {
                        label: g.label.clone(),
                        options: g.options.clone(),
                    })
                    .collect(),
            }],
            match mode_label {
                "multi_select" => crate::app::JevMode::MultiSelect,
                _ => crate::app::JevMode::BlockChoice,
            },
        )?
        .into_iter()
        .next()
        .ok_or("multimodal grouped JEV produced no prepared question")?;
        let system_prompt = crate::app::build_grouped_system().to_string();
        let user_payload = crate::app::build_grouped_payload(&context, &prepared)?;
        let logits = run_multimodal_text_only(
            state.clone(),
            image_path.clone(),
            user_payload,
            system_prompt,
        )
        .await?;
        let mut group_results = Vec::with_capacity(q.groups.len());
        for (gi, group) in q.groups.iter().enumerate() {
            let labels = &all_group_labels[gi];
            let label_token_ids: Vec<u32> = labels
                .iter()
                .map(|l| {
                    let s = l.to_string();
                    tokenizer
                        .encode(
                            &s,
                            crate::core::tokenizer::EncodeOptions {
                                add_special: false,
                                parse_special: false,
                            },
                        )
                        .into_iter()
                        .next()
                        .unwrap_or(0)
                })
                .collect();
            let group_logits: Vec<f32> = label_token_ids
                .iter()
                .map(|&id| {
                    logits
                        .get(id as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY)
                })
                .collect();
            let probs = softmax(&group_logits);
            let chosen_idx = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
            let chosen = labels[chosen_idx];
            let confidence = probs[chosen_idx];
            let entropy = -probs
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|&p| p * p.ln())
                .sum::<f32>();
            let second_best = probs
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != chosen_idx)
                .map(|(_, &p)| p)
                .fold(f32::NEG_INFINITY, f32::max);
            let margin = confidence - second_best;
            let probs_map: serde_json::Map<String, serde_json::Value> = labels
                .iter()
                .zip(probs.iter())
                .map(|(l, p)| (l.to_string(), serde_json::json!(p)))
                .collect();
            let mut result = serde_json::json!({
                "label": group.label,
                "options": group.options,
                "labels": labels.iter().map(|l| l.to_string()).collect::<Vec<_>>(),
                "choice": chosen.to_string(),
                "probabilities": probs_map,
                "confidence": confidence,
                "entropy": entropy,
                "margin": margin,
            });
            if let Some(score) = crate::app::jev::grouped::grouped_expected_score(
                &probs,
                &prepared.groups[gi].values,
            ) {
                result["score"] = serde_json::json!(score);
            }
            group_results.push(result);
        }
        results.push(serde_json::json!({
            "text": q.text,
            "groups": group_results,
        }));
    }
    Ok(serde_json::json!({
        "mode": mode_label,
        "results": results,
        "temperature": temperature,
    }))
}

/// Borrow the tokenizer out of the text backend's inner model so we
/// can encode "A"/"B"/... label strings into token ids for JEV
/// argmax scoring.
fn text_tokenizer(state: &AppState) -> Option<Arc<BPETokenizer>> {
    if let Some(text) = state.model.text_backend() {
        Some(Arc::clone(&text.tokenizer))
    } else {
        None
    }
}

/// Numerically-stable softmax for a slice of logits.
fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum == 0.0 || !sum.is_finite() {
        // Fall back to uniform.
        return vec![1.0 / logits.len() as f32; logits.len()];
    }
    exps.iter().map(|&e| e / sum).collect()
}

/// Spawn a blocking task that runs multimodal generation and returns
/// the generated text. The underlying `run_qwen3_family_multimodal`
/// is sync (FFI-style); we offload it to the blocking pool so the
/// async runtime can keep serving other requests.
async fn run_multimodal_text_only(
    state: AppState,
    image_path: std::path::PathBuf,
    prompt: String,
    // Rendered into the chat template's own system turn. Passing it
    // separately keeps the JEV instructions out of the user content, matching
    // the CLI scorer; folding it into `prompt` puts it in the user turn instead.
    system_prompt: String,
) -> Result<Vec<f32>, String> {
    if state
        .model
        .text_backend()
        .is_some_and(TextBackend::has_media_capabilities)
    {
        let model = Arc::clone(&state.model);
        return super::compute_task(state.compute, move || {
            let text = model.text_backend().ok_or("server has no text backend")?;
            let template = text
                .chat_template
                .resolve(&|key| text.source.metadata(key).cloned())?
                .ok_or("image scoring requires a chat template")?;
            let ids = crate::prompt::jinja::render_text_conversation(
                &*text.tokenizer,
                &template,
                Some(&system_prompt),
                &prompt,
                Some(false),
            )?;
            let mut request = GenerationRequest::new(ids, 1);
            request
                .images
                .push(std::fs::read(image_path).map_err(|e| e.to_string())?);
            text.runtime
                .as_ref()
                .ok_or("server has no text runtime")?
                .lock()
                .map_err(|e| e.to_string())?
                .logits(&request)
        })
        .await
        .map_err(|e| e.to_string())?;
    }
    // Multimodal logits-only forward — dispatch by arch.
    let text = state.model.text_backend().ok_or_else(|| {
        format!(
            "/v1/jev/image requires a text backend (got {})",
            backend_label(state.model.as_ref())
        )
    })?;
    let arch = text.arch.clone();
    let source = Arc::clone(&text.source);
    let mmproj_path = text.mmproj_path.clone().ok_or_else(|| {
        "/v1/jev/image requires the server to be started with --mmproj".to_string()
    })?;
    let max_context = state_for_max_ctx(&state)?;
    let threads = jev_threads(&state);
    let prefill_batch_size = jev_prefill_batch_size(&state);
    let chat_template = Arc::clone(
        &state
            .model
            .text_backend()
            .ok_or("image JEV requires a text backend")?
            .compiled_chat_template,
    );

    super::compute_task(state.compute, move || match arch.as_str() {
        // Same arch set the CLI `--jev --image` gate accepts; see
        // `crate::app::jev::single::image_supported_arch`.
        "qwen3" | "qwen3vl" | "qwen3vlmoe" | "mage_vl" => {
            crate::app::run_qwen3_family_multimodal_logits(
                source.as_ref(),
                source.clone(),
                mmproj_path.as_path(),
                Some(image_path.as_path()),
                None,
                None,
                &prompt,
                threads,
                prefill_batch_size,
                Some(system_prompt.as_str()),
                max_context,
            )
        }
        // `qwen35moe` (MiniCPM-V 4.7 35B-A3B) uses the same `minicpmv4_7`
        // projector and the same `run_qwen35_family_multimodal_logits` helper as
        // `qwen35`; only the arch string differs.
        "qwen35" | "qwen35moe" | "qwen4exp" | "sensenova_loop" => {
            crate::app::run_qwen35_family_multimodal_logits(
                source.as_ref(),
                mmproj_path.as_path(),
                Some(image_path.as_path()),
                None,
                None,
                &prompt,
                threads,
                prefill_batch_size,
                max_context,
                Some(system_prompt.as_str()),
                chat_template.as_ref().as_ref(),
            )
        }
        other => Err(format!(
            "/v1/jev/image only supports qwen3/qwen3vl/qwen3vlmoe/qwen35/qwen35moe \
             multimodal, got {other:?}"
        )),
    })
    .await
    .map_err(|e| format!("multimodal join failed: {e}"))?
    .map(|(logits, _dur)| logits)
}

fn state_for_max_ctx(state: &AppState) -> Result<usize, String> {
    if let Some(text) = state.model.text_backend() {
        Ok(text.context_length)
    } else {
        Err("max-context unavailable for non-text backend".to_string())
    }
}

/// Decode an `image_url` (data URL or http URL) into a temp file on
/// disk. We need a real file path because the multimodal CLI helper
/// accepts `&Path` for the image. Returns the path; the caller is
/// responsible for cleanup (typically `std::fs::remove_file`).
fn decode_image_to_tempfile(image_url: &str) -> Result<std::path::PathBuf, String> {
    use std::io::Write;
    let bytes = match super::encoding::decode_data_url(image_url) {
        Ok(decoded) => decoded.bytes,
        // Keep this endpoint's own wording for a non-base64 input: the value
        // is an `image_url`, and the hint names the field.
        Err(error) => {
            if image_url.starts_with("http://") || image_url.starts_with("https://") {
                return Err(
                    "http(s) image URLs are not supported; send base64 (data:image/png;base64,...)"
                        .into(),
                );
            }
            return Err(format!("image_url must be a base64 data URL: {error}"));
        }
    };

    let suffix = detect_image_suffix(&bytes);
    let tmp = std::env::temp_dir().join(format!(
        "jev_image_{}.{suffix}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let mut f = std::fs::File::create(&tmp).map_err(|e| format!("create tmp file: {e}"))?;
    f.write_all(&bytes)
        .map_err(|e| format!("write tmp file: {e}"))?;
    drop(f);
    Ok(tmp)
}

fn detect_image_suffix(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        "png"
    } else if bytes.len() >= 3 && &bytes[..3] == b"\xff\xd8\xff" {
        "jpg"
    } else if bytes.len() >= 4 && &bytes[..4] == b"GIF8" {
        "gif"
    } else {
        "bin"
    }
}
