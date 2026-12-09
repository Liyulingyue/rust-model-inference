//! HTTP backend for FLUNG-8B.
//!
//! FLUNG commits whole 128-token blocks, so the OpenAI chat route is
//! non-streaming: a request returns the committed reply, and `stream=true`
//! is rejected rather than pretending to stream sub-block tokens.

use super::{AppState, Backend, CliOptions};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::format::ggufrs::ComponentRole;
use crate::format::safetensors::SafetensorSource;
use crate::models::flung::{FlungModel, GenerationDefaults, SamplingOptions};
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Open a FLUNG directory or GGUF, or return `None` when the input belongs to
/// another backend. The server probes this before the generic text loader.
pub(super) fn open_source(options: &CliOptions) -> Result<Option<Box<dyn TensorSource>>, String> {
    if options.model.is_dir() {
        if !crate::models::flung::matches_dir(&options.model) {
            return Ok(None);
        }
        let files = crate::models::flung::safetensor_files(&options.model)?;
        let source = SafetensorSource::open(&files)?;
        return Ok(Some(Box::new(source) as Box<dyn TensorSource>));
    }
    let source = match crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
    {
        Ok(source) => source,
        Err(_) => return Ok(None),
    };
    if crate::models::flung::matches_source(source.as_ref()) {
        Ok(Some(source))
    } else {
        Ok(None)
    }
}

pub(super) struct FlungBackend {
    pub(super) model: &'static FlungModel<'static>,
    pub(super) tokenizer: Arc<tokenizers::Tokenizer>,
    pub(super) defaults: GenerationDefaults,
}

pub(super) fn build(
    options: &CliOptions,
    source: Box<dyn TensorSource>,
) -> Result<FlungBackend, String> {
    let (config, tokenizer) =
        crate::app::flung::load_config_and_tokenizer(source.as_ref(), &options.model)?;
    let defaults = config.generation_defaults.clone();
    let policy = options.compute_policy();
    let available = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let threads = crate::app::resolve_thread_count(options.threads, available);
    let pool = Arc::new(ComputePool::new(threads));
    let source: &'static dyn TensorSource = Box::leak(source);
    let model = FlungModel::load(source, config, pool, policy)?;
    let model: &'static FlungModel<'static> = Box::leak(Box::new(model));
    Ok(FlungBackend {
        model,
        tokenizer: Arc::new(tokenizer),
        defaults,
    })
}

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    stream: Option<bool>,
    /// FLUNG-specific denoising steps per block.
    #[serde(default)]
    steps: Option<usize>,
    /// FLUNG-specific stable-stop window; clamped to `steps`.
    #[serde(default)]
    stable_stop: Option<usize>,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Value,
}

fn content_text(value: &Value) -> Result<String, String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_string());
    }
    let Some(parts) = value.as_array() else {
        return Err("message content must be a string or an array of text parts".into());
    };
    let mut text = String::new();
    for part in parts {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(value) = part.get("text").and_then(Value::as_str) else {
                    return Err("text content part is missing its text".into());
                };
                text.push_str(value);
            }
            Some("image_url") | Some("input_image") => {
                return Err("FLUNG-8B is text-only; image parts are not supported".into());
            }
            Some(other) => return Err(format!("unsupported content part type {other:?}")),
            None => return Err("content part is missing its type".into()),
        }
    }
    Ok(text)
}

fn render(messages: &[ChatMessage]) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    if messages.last().map(|message| message.role.as_str()) != Some("user") {
        return Err("the last message must come from the user".into());
    }
    let mut rendered = String::new();
    for message in messages {
        if !matches!(message.role.as_str(), "system" | "user" | "assistant") {
            return Err(format!("unsupported message role {:?}", message.role));
        }
        let text = content_text(&message.content)?;
        rendered.push_str("<|im_start|>");
        rendered.push_str(&message.role);
        rendered.push('\n');
        rendered.push_str(&text);
        rendered.push_str("<|im_end|>\n");
    }
    rendered.push_str("<|im_start|>assistant\n");
    Ok(rendered.replace("<think>\n\n</think>\n\n", ""))
}

fn error(status: StatusCode, message: impl AsRef<str>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.as_ref(),
                "type": "invalid_request_error"
            }
        })),
    )
        .into_response()
}

pub(super) async fn chat(
    State(state): State<AppState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Json(value) = match body {
        Ok(body) => body,
        Err(rejection) => return error(StatusCode::BAD_REQUEST, rejection.body_text()),
    };
    let request: ChatRequest = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(rejection) => return error(StatusCode::BAD_REQUEST, rejection.to_string()),
    };
    if request.stream.unwrap_or(false) {
        return error(
            StatusCode::BAD_REQUEST,
            "FLUNG-8B commits 128-token blocks and does not support stream=true",
        );
    }
    let Backend::Flung(backend) = state.model.as_ref() else {
        return error(StatusCode::BAD_REQUEST, "server is not running FLUNG-8B");
    };
    let rendered = match render(&request.messages) {
        Ok(rendered) => rendered,
        Err(error) => return self::error(StatusCode::BAD_REQUEST, error),
    };
    let encoding = match backend.tokenizer.encode(rendered.as_str(), false) {
        Ok(encoding) => encoding,
        Err(error) => {
            return self::error(
                StatusCode::BAD_REQUEST,
                format!("Tokenize FLUNG prompt: {error}"),
            )
        }
    };
    let prompt_ids = encoding.get_ids().to_vec();
    if prompt_ids.is_empty() {
        return self::error(StatusCode::BAD_REQUEST, "prompt tokenized to nothing");
    }
    let prompt_len = prompt_ids.len();
    let defaults = backend.defaults.clone();
    let steps = request.steps.unwrap_or(defaults.steps);
    if steps < 2 {
        return self::error(StatusCode::BAD_REQUEST, "steps must be at least 2");
    }
    let stable_stop = request
        .stable_stop
        .unwrap_or(defaults.stable_stop)
        .min(steps);
    let sampling = SamplingOptions {
        steps,
        stable_stop,
        temperature: request.temperature.unwrap_or(defaults.temperature),
        top_p: request.top_p.unwrap_or(defaults.top_p),
        max_new_tokens: request
            .max_tokens
            .or(request.max_completion_tokens)
            .unwrap_or(defaults.max_new_tokens),
        seed: request.seed.or(defaults.seed),
    };
    if let Err(error) = sampling.validate() {
        return self::error(StatusCode::BAD_REQUEST, error);
    }
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "another FLUNG generation is already running",
            )
        }
    };
    let backend_arc = state.model.clone();
    let model_name = state.model_name.clone();
    let task = super::compute_task(state.compute, move || {
        let _permit = permit;
        let Backend::Flung(backend) = backend_arc.as_ref() else {
            return Err("server is not running FLUNG-8B".to_string());
        };
        let result = backend.model.generate(&prompt_ids, sampling)?;
        let text = backend
            .tokenizer
            .decode(&result.reply_ids, true)
            .map_err(|error| format!("Decode FLUNG reply: {error}"))?;
        Ok((text, result, prompt_len))
    });
    let (text, result, prompt_len) = match task.await {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => return self::error(StatusCode::BAD_REQUEST, error),
        Err(error) => {
            return self::error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("FLUNG generation task failed: {error}"),
            )
        }
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let finish_reason = if result.ended_with_eos {
        "stop"
    } else {
        "length"
    };
    let response = json!({
        "id": format!("chatcmpl-flung-{}", created),
        "object": "chat.completion",
        "created": created,
        "model": request.model.unwrap_or(model_name),
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": text.trim()
            },
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": result.reply_ids.len(),
            "total_tokens": prompt_len + result.reply_ids.len()
        }
    });
    Json(response).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_the_official_qwen3_chat_prompt() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: Value::String("be brief".into()),
            },
            ChatMessage {
                role: "user".into(),
                content: Value::String("Hello!".into()),
            },
        ];
        assert_eq!(
            render(&messages).unwrap(),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn accepts_text_content_parts_and_rejects_images() {
        let text = serde_json::json!([
            {"type": "text", "text": "hello "},
            {"type": "text", "text": "world"}
        ]);
        assert_eq!(content_text(&text).unwrap(), "hello world");
        let image = serde_json::json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        assert!(content_text(&image).unwrap_err().contains("text-only"));
    }

    #[test]
    fn rejects_a_non_user_last_message() {
        let messages = vec![ChatMessage {
            role: "assistant".into(),
            content: Value::String("hi".into()),
        }];
        assert!(render(&messages).unwrap_err().contains("last message"));
    }
}
