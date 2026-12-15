//! Speech synthesis for self-contained models.
use super::{compute_task, AppState, Backend, ErrorResponse};
use crate::models::voxcpm2;
use axum::{
    extract::{rejection::JsonRejection, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use base64::Engine as _;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

/// The PiVo backend: the model plus the CLI defaults the HTTP requests
/// inherit.
pub(super) struct PivoBackend {
    pub(super) model: Arc<crate::models::pivo::Model>,
    pub(super) defaults: crate::models::pivo::SpeechRequest,
}

pub(super) struct UnderdogWoofBackend {
    pub(super) model: Arc<crate::models::underdog_woof::Model>,
    pub(super) defaults: crate::models::underdog_woof::SpeechRequest,
}

pub(super) struct VoxCpm2Backend {
    model: Arc<voxcpm2::Model>,
    defaults: voxcpm2::Sampling,
}

pub(super) fn build_voxcpm2(
    options: &crate::app::CliOptions,
    source: Arc<dyn crate::core::tensor::TensorSource>,
) -> Result<VoxCpm2Backend, String> {
    let defaults = crate::app::tts::validate_voxcpm2_options(options)?;
    options.report_tts_device_path(voxcpm2::ARCHITECTURE);
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let model = voxcpm2::Model::load(
        source,
        crate::app::resolve_thread_count(options.threads, available),
        options.compute_policy(),
    )?;
    Ok(VoxCpm2Backend {
        model: Arc::new(model),
        defaults,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    speed: Option<f32>,
    response_format: Option<String>,
    overrides: Option<HashMap<String, Vec<String>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct UnderdogWoofRequest {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    seed: Option<u32>,
    temperature: Option<f32>,
    normalize: Option<bool>,
    response_format: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct VoxCpm2Request {
    model: Option<String>,
    input: String,
    instruction: Option<String>,
    reference_audio_base64: Option<String>,
    prompt_audio_base64: Option<String>,
    prompt_text: Option<String>,
    seed: Option<u32>,
    steps: Option<usize>,
    max_tokens: Option<usize>,
    cfg_scale: Option<f32>,
    response_format: Option<String>,
    #[serde(default)]
    stream: bool,
}

impl VoxCpm2Request {
    fn is_pcm(&self) -> Result<bool, String> {
        match (self.response_format.as_deref(), self.stream) {
            (Some("pcm"), _) | (None, true) => Ok(true),
            (Some("wav") | None, false) => Ok(false),
            (_, true) => Err("Streaming VoxCPM2 requires response_format=pcm".into()),
            _ => Err("response_format must be wav or pcm".into()),
        }
    }

    fn into_request(self, defaults: voxcpm2::Sampling) -> Result<voxcpm2::SpeechRequest, String> {
        let sampling = voxcpm2::Sampling {
            steps: self.steps.unwrap_or(defaults.steps),
            max_patches: self.max_tokens.unwrap_or(defaults.max_patches),
            cfg: self.cfg_scale.unwrap_or(defaults.cfg),
            seed: self.seed.or(defaults.seed),
        };
        sampling.validate()?;
        if self.prompt_audio_base64.is_some() != self.prompt_text.is_some() {
            return Err("prompt_audio_base64 and prompt_text must be supplied together".into());
        }
        let audio = |value: Option<String>| -> Result<Vec<f32>, String> {
            let Some(text) = value else {
                return Ok(Vec::new());
            };
            if text.len() > 4 * voxcpm2::MAX_WAV_BYTES.div_ceil(3) {
                return Err("VoxCPM2 base64 WAV exceeds the byte limit".into());
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(text)
                .map_err(|e| format!("Invalid VoxCPM2 base64 WAV: {e}"))?;
            voxcpm2::audio_from_wav(&bytes)
        };
        Ok(voxcpm2::SpeechRequest {
            text: self.input,
            instruction: self.instruction,
            reference: audio(self.reference_audio_base64)?,
            continuation: audio(self.prompt_audio_base64)?,
            transcript: self.prompt_text,
            sampling,
        })
    }
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: message.into(),
        }),
    )
        .into_response()
}

pub(super) async fn synthesize(
    State(state): State<AppState>,
    Json(req): Json<Request>,
) -> Response {
    let Backend::Pivo(backend) = state.model.as_ref() else {
        return error(
            StatusCode::BAD_REQUEST,
            "Server is not running a self-contained TTS model",
        );
    };
    let model = backend.model.clone();
    let request = crate::models::pivo::SpeechRequest {
        input: req.input,
        voice: req.voice.unwrap_or_else(|| backend.defaults.voice.clone()),
        speed: req.speed.unwrap_or(backend.defaults.speed),
        overrides: req
            .overrides
            .unwrap_or_else(|| backend.defaults.overrides.clone()),
    };
    synthesize_response(
        state,
        req.model,
        req.response_format,
        crate::models::pivo::SAMPLE_RATE,
        move || {
            model.synthesize(&request).map_err(|e| {
                let status = match e {
                    crate::models::pivo::SynthesisError::InvalidInput(_) => StatusCode::BAD_REQUEST,
                    crate::models::pivo::SynthesisError::Numerical(_) => {
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                };
                (status, e.to_string())
            })
        },
    )
    .await
}

pub(super) async fn synthesize_underdog_woof(
    State(state): State<AppState>,
    Json(req): Json<UnderdogWoofRequest>,
) -> Response {
    let Backend::UnderdogWoof(backend) = state.model.as_ref() else {
        return error(
            StatusCode::BAD_REQUEST,
            "Server is not running an Underdog Woof TTS model",
        );
    };
    let model = backend.model.clone();
    let request = crate::models::underdog_woof::SpeechRequest {
        input: req.input,
        voice: req.voice.unwrap_or_else(|| backend.defaults.voice.clone()),
        seed: req.seed.unwrap_or(backend.defaults.seed),
        temperature: req.temperature.unwrap_or(backend.defaults.temperature),
        normalize: req.normalize.unwrap_or(backend.defaults.normalize),
    };
    synthesize_response(
        state,
        req.model,
        req.response_format,
        crate::models::underdog_woof::SAMPLE_RATE,
        move || {
            model.synthesize(&request).map_err(|e| {
                let status = match e {
                    crate::models::underdog_woof::SynthesisError::InvalidInput(_) => {
                        StatusCode::BAD_REQUEST
                    }
                    crate::models::underdog_woof::SynthesisError::Numerical(_) => {
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                };
                (status, e.to_string())
            })
        },
    )
    .await
}

pub(super) async fn synthesize_voxcpm2(
    State(state): State<AppState>,
    body: Result<Json<VoxCpm2Request>, JsonRejection>,
) -> Response {
    let Backend::VoxCpm2(backend) = state.model.as_ref() else {
        return error(StatusCode::BAD_REQUEST, "Server is not running VoxCPM2");
    };
    let request = match body {
        Ok(Json(value)) => value,
        Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return error(StatusCode::PAYLOAD_TOO_LARGE, e.body_text());
        }
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if request
        .model
        .as_ref()
        .is_some_and(|m| m != &state.model_name)
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Requested speech model does not match the loaded model",
        );
    }
    let pcm = match request.is_pcm() {
        Ok(value) => value,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Speech model is busy");
    };
    let streaming = request.stream;
    let model = Arc::clone(&backend.model);
    let defaults = backend.defaults;
    let (prepared, permit) = match compute_task(state.compute, move || {
        let prepared = request
            .into_request(defaults)
            .and_then(|r| model.prepare(r));
        (prepared, permit)
    })
    .await
    {
        Ok((Ok(request), permit)) => (request, permit),
        Ok((Err(e), _)) => return error(StatusCode::BAD_REQUEST, e),
        Err(e) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Speech worker failed: {e}"),
            )
        }
    };

    let model = Arc::clone(&backend.model);
    let headers = [
        (
            header::CONTENT_TYPE.as_str(),
            if pcm { "audio/pcm" } else { "audio/wav" },
        ),
        ("x-audio-sample-rate", "48000"),
        ("x-audio-channels", "1"),
    ];
    if streaming {
        use axum::{
            body::{Body, Bytes},
            Error,
        };
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Error>>(2);
        let worker_tx = tx.clone();
        let worker = compute_task(state.compute, move || {
            let _permit = permit;
            let mut encoding_error = None;
            let result = model.stream(
                &prepared,
                || worker_tx.is_closed(),
                |samples| match speech_bytes(samples, true) {
                    Ok(bytes) => worker_tx.blocking_send(Ok(bytes.into())).is_ok(),
                    Err(e) => {
                        encoding_error = Some(e);
                        false
                    }
                },
            );
            if let Some(error) = encoding_error {
                return Err(error);
            }
            result.map(|_| ())
        });
        tokio::spawn(async move {
            let failure = match worker.await {
                Ok(Ok(())) => return,
                Ok(Err(error)) => error,
                Err(error) => error.to_string(),
            };
            log::warn!("VoxCPM2 stream failed: {failure}");
            let _ = tx
                .send(Err(Error::new(std::io::Error::other(failure))))
                .await;
        });
        return (
            headers,
            Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx)),
        )
            .into_response();
    }

    use std::sync::atomic::{AtomicBool, Ordering};
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut guard = super::api::CancellationGuard::new(Arc::clone(&cancelled));
    let result = compute_task(state.compute, move || {
        let _permit = permit;
        let (samples, _) = model.synthesize(&prepared, || cancelled.load(Ordering::Relaxed))?;
        speech_bytes(&samples, pcm)
    })
    .await;
    guard.disarm();
    match result {
        Ok(Ok(bytes)) => (headers, bytes).into_response(),
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Speech worker failed: {e}"),
        ),
    }
}

fn speech_bytes(samples: &[f32], pcm: bool) -> Result<Vec<u8>, String> {
    let mut bytes =
        crate::format::wav::encode_wav_pcm16_channels(samples, voxcpm2::SAMPLE_RATE, 1)?;
    if pcm {
        bytes.drain(..44);
    }
    Ok(bytes)
}

async fn synthesize_response<F>(
    state: AppState,
    requested_model: Option<String>,
    response_format: Option<String>,
    sample_rate: u32,
    synthesize: F,
) -> Response
where
    F: FnOnce() -> Result<Vec<f32>, (StatusCode, String)> + Send + 'static,
{
    if requested_model
        .as_deref()
        .is_some_and(|m| m != state.model_name)
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Requested speech model does not match the loaded model",
        );
    }
    let format = response_format.as_deref().unwrap_or("wav");
    if !matches!(format, "wav" | "pcm") {
        return error(
            StatusCode::BAD_REQUEST,
            "response_format must be wav or pcm",
        );
    }
    let pcm = format == "pcm";
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Speech model is busy");
    };
    match compute_task(state.compute, move || {
        let _permit = permit;
        let samples = synthesize()?;
        crate::format::wav::encode_wav_pcm16_channels(&samples, sample_rate, 1)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
    })
    .await
    {
        Ok(Ok(wav)) => {
            let content_type = if pcm { "audio/pcm" } else { "audio/wav" };
            let body = if pcm { wav[44..].to_vec() } else { wav };
            (StatusCode::OK, [(header::CONTENT_TYPE, content_type)], body).into_response()
        }
        Ok(Err((status, e))) => error(status, e),
        Err(e) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Speech worker failed: {e}"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woof_http_request_accepts_native_controls_and_rejects_unrelated_fields() {
        let request: UnderdogWoofRequest = serde_json::from_value(serde_json::json!({
            "input": "Hi.", "voice": "mira", "seed": 42, "temperature": 0.25,
            "normalize": false, "model": "woof-f32", "response_format": "pcm"
        }))
        .unwrap();
        assert_eq!(request.seed, Some(42));
        assert_eq!(request.temperature, Some(0.25));
        assert_eq!(request.normalize, Some(false));
        for field in ["speed", "overrides", "reference_audio", "stream", "top_p"] {
            let mut value = serde_json::json!({"input": "Hi."});
            value[field] = serde_json::Value::Null;
            assert!(
                serde_json::from_value::<UnderdogWoofRequest>(value).is_err(),
                "{field}"
            );
        }
        for seed in [-1_i64, 4294967296] {
            assert!(
                serde_json::from_value::<UnderdogWoofRequest>(serde_json::json!({
                    "input": "Hi.", "seed": seed
                }))
                .is_err()
            );
        }
        assert!(serde_json::from_value::<Request>(serde_json::json!({
            "input": "Hi.", "seed": 42
        }))
        .is_err());
    }
}
