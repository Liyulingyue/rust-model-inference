//! HTTP element recognition and single-pass label scoring for an optional image.

use super::{compute_task, encoding::decode_data_url, AppState, Backend};
use crate::app::element_recognition::ScorePlan;
use crate::app::JevQuestionInput;
use crate::models::paddleocr_vl::{self, Error, Task, DEFAULT_MAX_TOKENS};
use crate::ops::generation_runtime::{CollectSink, Finish, Flow, GeneratedText, TokenSink};
use axum::extract::{rejection::JsonRejection, DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{sse::Event, IntoResponse, Response, Sse};
use axum::routing::post;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/ocr/elements", post(recognize))
        .route("/v1/jev/score", post(score_text))
        .route("/v1/jev/image", post(score_image))
        .layer(DefaultBodyLimit::max(24 * 1024 * 1024))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecognitionRequest {
    image: String,
    task: Option<Task>,
    prompt: Option<String>,
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
}

fn error(status: StatusCode, message: impl ToString) -> Response {
    (status, Json(json!({"error": message.to_string()}))).into_response()
}

fn inference_error(err: Error) -> Response {
    let status = match err {
        Error::Invalid(_) => StatusCode::BAD_REQUEST,
        Error::Inference(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error(status, err)
}

fn body_error(rejection: JsonRejection) -> Response {
    let status = if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
        StatusCode::PAYLOAD_TOO_LARGE
    } else {
        StatusCode::BAD_REQUEST
    };
    error(status, rejection.body_text())
}

fn decode(encoded: &str) -> Result<image::RgbImage, String> {
    paddleocr_vl::decode_image(&decode_data_url(encoded)?.bytes)
}

fn result(output: GeneratedText) -> Value {
    let finish = match output.finish {
        Finish::Eos | Finish::Sequence => "stop",
        Finish::Limit => "length",
        Finish::Cancelled => "cancelled",
    };
    json!({"text": output.text, "token_ids": output.token_ids, "finish_reason": finish})
}

type Sender = mpsc::Sender<Result<Event, Infallible>>;

fn send(sender: &Sender, event: &str, value: Value) -> bool {
    sender
        .blocking_send(Ok(Event::default().event(event).data(value.to_string())))
        .is_ok()
}

struct StreamSink<'a>(&'a Sender);
impl TokenSink for StreamSink<'_> {
    fn push_text(&mut self, chunk: &str) -> Flow {
        if send(self.0, "delta", json!({"text": chunk})) {
            Flow::Continue
        } else {
            Flow::Stop
        }
    }
}

async fn recognize(
    State(state): State<AppState>,
    body: Result<Json<RecognitionRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(err) => return body_error(err),
    };
    let Backend::PaddleOcrVl(model) = state.model.as_ref() else {
        return error(StatusCode::NOT_FOUND, "element recognition is unavailable");
    };
    if request.task.is_some() && request.prompt.is_some() {
        return error(StatusCode::BAD_REQUEST, "send either task or prompt");
    }
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "recognizer is busy");
    };
    let model = model.clone();
    let stream = request.stream;
    let prepared = compute_task(state.compute, move || {
        let image = decode(&request.image).map_err(Error::Invalid)?;
        let task = request.task.unwrap_or_default();
        let instruction = request.prompt.as_deref().unwrap_or(task.prompt());
        let input = model.prepare_recognition(
            &image,
            instruction,
            request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        )?;
        Ok((permit, model, input))
    })
    .await;
    let (permit, model, input) = match prepared {
        Ok(Ok(args)) => args,
        Ok(Err(err)) => return inference_error(err),
        Err(err) => return error(StatusCode::INTERNAL_SERVER_ERROR, err),
    };
    if stream {
        let (tx, rx) = mpsc::channel(16);
        let errors = tx.clone();
        let worker = compute_task(state.compute, move || {
            let _permit = permit;
            if tx.is_closed() {
                return;
            }
            match model.generate(input, &mut StreamSink(&tx)) {
                Ok(output) => {
                    send(&tx, "done", result(output));
                }
                Err(err) => {
                    send(&tx, "error", json!({"error": err.to_string()}));
                }
            }
        });
        tokio::spawn(async move {
            if let Err(err) = worker.await {
                let event = Event::default()
                    .event("error")
                    .data(json!({"error": err.to_string()}).to_string());
                let _ = errors.send(Ok(event)).await;
            }
        });
        Sse::new(ReceiverStream::new(rx)).into_response()
    } else {
        match compute_task(state.compute, move || {
            let _permit = permit;
            model.generate(input, &mut CollectSink::default())
        })
        .await
        {
            Ok(Ok(output)) => Json(result(output)).into_response(),
            Ok(Err(err)) => inference_error(err),
            Err(err) => error(StatusCode::INTERNAL_SERVER_ERROR, err),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScoreRequest {
    #[serde(default)]
    context: String,
    questions: Vec<JevQuestionInput>,
    positive: Option<String>,
    image_url: Option<String>,
}

async fn score_text(
    State(state): State<AppState>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Response {
    score(state, body, false).await
}

async fn score_image(
    State(state): State<AppState>,
    body: Result<Json<ScoreRequest>, JsonRejection>,
) -> Response {
    score(state, body, true).await
}

async fn score(
    state: AppState,
    body: Result<Json<ScoreRequest>, JsonRejection>,
    image: bool,
) -> Response {
    let Json(request) = match body {
        Ok(body) => body,
        Err(err) => return body_error(err),
    };
    let Backend::PaddleOcrVl(model) = state.model.as_ref() else {
        return error(StatusCode::NOT_FOUND, "label scoring is unavailable");
    };
    if image != request.image_url.is_some() {
        return error(
            StatusCode::BAD_REQUEST,
            if image {
                "image_url is required"
            } else {
                "send image_url to /v1/jev/image"
            },
        );
    }
    let plan = match ScorePlan::new(&request.questions, request.positive.as_deref()) {
        Ok(plan) => plan,
        Err(err) => return error(StatusCode::BAD_REQUEST, err),
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "recognizer is busy");
    };
    let model = model.clone();
    match compute_task(state.compute, move || {
        let _permit = permit;
        let image = request
            .image_url
            .as_deref()
            .map(decode)
            .transpose()
            .map_err(Error::Invalid)?;
        let results = plan.run(&model, image.as_ref(), &request.context)?;
        Ok(json!({"mode": "single", "context": request.context, "results": results}))
    })
    .await
    {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(err)) => inference_error(err),
        Err(err) => error(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}
