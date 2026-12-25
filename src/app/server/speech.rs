//! Speech synthesis for self-contained models.
use super::{compute_task, AppState, Backend, ErrorResponse};
use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

/// The PiVo backend: the model plus the CLI defaults the HTTP requests
/// inherit.
pub(super) struct PivoBackend {
    pub(super) model: Arc<crate::models::pivo::Model>,
    pub(super) defaults: crate::models::pivo::SpeechRequest,
}

pub(super) struct Drama3Backend {
    pub(super) model: Arc<crate::models::drama3::Model>,
    pub(super) defaults: crate::models::drama3::Options,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Drama3Request {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    reference_text: Option<String>,
    #[serde(alias = "max_frames")]
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
    response_format: Option<String>,
}

impl Drama3Request {
    fn options(
        &self,
        defaults: &crate::models::drama3::Options,
    ) -> Result<crate::models::drama3::Options, String> {
        use crate::models::drama3;
        drama3::validate_text(&self.input)?;
        if self.voice.is_some() != self.reference_text.is_some() {
            return Err("Drama 3 requires both voice and reference_text for a reference".into());
        }
        if let Some(text) = &self.reference_text {
            drama3::validate_text(text)?;
        }
        let options = drama3::Options {
            max_frames: self.max_tokens.unwrap_or(defaults.max_frames),
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            seed: self.seed.unwrap_or(defaults.seed),
        };
        options.validate()?;
        Ok(options)
    }
}

pub(super) struct UnderdogWoofBackend {
    pub(super) model: Arc<crate::models::underdog_woof::Model>,
    pub(super) defaults: crate::models::underdog_woof::SpeechRequest,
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

fn decode_drama3_voice(voice: &str) -> Result<Vec<f32>, String> {
    use base64::Engine as _;
    // References must be supplied in the request. Never fetch a URL or
    // interpret the client's voice as a file on the server.
    let data = voice
        .strip_prefix("data:audio/wav;base64,")
        .ok_or("Drama 3 voice must be a data:audio/wav;base64,... URL")?;
    if data.len() > crate::app::tts::DRAMA3_REFERENCE_BYTES.div_ceil(3) * 4 {
        return Err("Drama 3 reference WAV must be at most 16 MiB".into());
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|e| format!("invalid reference WAV base64: {e}"))?;
    crate::app::tts::drama3_reference(&bytes)
}

pub(super) async fn synthesize_drama3(
    State(state): State<AppState>,
    request: Result<Json<Drama3Request>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match request {
        Ok(req) => req,
        Err(e) if e.status() == StatusCode::UNPROCESSABLE_ENTITY => {
            return error(StatusCode::BAD_REQUEST, e.body_text());
        }
        Err(e) => return e.into_response(),
    };
    let Backend::Drama3(backend) = state.model.as_ref() else {
        return error(StatusCode::BAD_REQUEST, "Server is not running Drama 3");
    };
    let options = match req.options(&backend.defaults) {
        Ok(options) => options,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let model = backend.model.clone();
    synthesize_response(
        state,
        req.model,
        req.response_format,
        crate::models::drama3::SAMPLE_RATE,
        move || {
            // Decode and resample only after the shared generation slot is held.
            match req.voice.as_deref().zip(req.reference_text.as_deref()) {
                Some((voice, text)) => {
                    let samples =
                        decode_drama3_voice(voice).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                    model
                        .validate_prompt(&req.input, Some((text, samples.len())))
                        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                    model.synthesize_with_reference(&req.input, &options, text, &samples)
                }
                None => {
                    model
                        .validate_prompt(&req.input, None)
                        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                    model.synthesize(&req.input, &options)
                }
            }
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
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
    fn drama3_http_checks_the_input_and_preserves_server_defaults() {
        let defaults = crate::models::drama3::Options {
            seed: 23,
            top_k: 5,
            ..Default::default()
        };
        let request: Drama3Request = serde_json::from_value(serde_json::json!({
            "input":"Hi.", "temperature":0.0,"top_p":0.8,"max_tokens":2,"response_format":"pcm"
        }))
        .unwrap();
        let sampling = request.options(&defaults).unwrap();
        assert_eq!(
            (sampling.max_frames, sampling.temperature, sampling.top_p),
            (2, 0.0, 0.8)
        );
        assert_eq!((sampling.top_k, sampling.seed), (5, 23));
        for value in [
            serde_json::json!({"input":" "}),
            serde_json::json!({"input":"Hi.","max_frames":0}),
            serde_json::json!({"input":"Hi.","top_p":1.1}),
            serde_json::json!({"input":"Hi.","seed":-1}),
            serde_json::json!({"input":"Hi.","voice":"ignored"}),
            serde_json::json!({"input":"Hi.","stream":true}),
        ] {
            if let Ok(request) = serde_json::from_value::<Drama3Request>(value.clone()) {
                assert!(request.options(&defaults).is_err(), "{value}");
            }
        }
    }

    #[test]
    fn drama3_reference_accepts_inline_pcm16_and_never_reads_server_paths() {
        use base64::Engine as _;
        let bytes =
            crate::format::wav::encode_wav_pcm16_channels(&[0.25, 0.0, -0.25, 0.0], 44_100, 2)
                .unwrap();
        let voice = format!(
            "data:audio/wav;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        );
        let mut request: Drama3Request = serde_json::from_value(serde_json::json!({
            "input":"Hi.", "voice":voice, "reference_text":"Test."
        }))
        .unwrap();
        let defaults = crate::models::drama3::Options::default();
        request.options(&defaults).unwrap();
        assert_eq!(
            decode_drama3_voice(&voice).unwrap(),
            [8191.0 / 65536.0, -8191.0 / 65536.0]
        );
        request.voice = None;
        assert!(request.options(&defaults).is_err());
        for invalid in [
            "file:///tmp/voice.wav",
            "https://example.com/voice.wav",
            "data:audio/wav;base64,!",
            "data:audio/wav;base64,AA==",
        ] {
            assert!(decode_drama3_voice(invalid).is_err());
        }
    }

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
