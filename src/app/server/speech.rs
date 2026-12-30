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

pub(super) struct VoxCpm2Backend {
    model: Arc<voxcpm2::Model>,
    defaults: voxcpm2::Sampling,
    /// The style instruction the server was started with. A request that
    /// carries its own instruction replaces it.
    instruction: Option<String>,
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
        instruction: options.instruction.clone(),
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
        let pcm = match self.response_format.as_deref() {
            Some("pcm") => true,
            Some("wav") => false,
            None => self.stream,
            Some(_) => return Err("response_format must be wav or pcm".into()),
        };
        if self.stream && !pcm {
            return Err("Streaming VoxCPM2 requires response_format=pcm".into());
        }
        Ok(pcm)
    }

    fn into_request(
        self,
        defaults: voxcpm2::Sampling,
        instruction: Option<String>,
    ) -> Result<voxcpm2::SpeechRequest, String> {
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
            // A request's own instruction replaces the server's default.
            instruction: self.instruction.or(instruction),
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
    let streaming = request.stream;
    let model = Arc::clone(&backend.model);
    let defaults = backend.defaults;
    let instruction = backend.instruction.clone();
    // Conditioning decode and tokenization only read model metadata. Reserve
    // the generation slot after the request is validated.
    let prepared = match tokio::task::spawn_blocking(move || {
        request
            .into_request(defaults, instruction)
            .and_then(|r| model.prepare(r))
    })
    .await
    {
        Ok(Ok(request)) => request,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, e),
        Err(e) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Speech preparation worker failed: {e}"),
            )
        }
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "Speech model is busy");
    };

    let model = Arc::clone(&backend.model);
    if streaming {
        use axum::{body::Bytes, Error};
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
        return start_pcm_stream(rx).await;
    }

    use std::sync::atomic::{AtomicBool, Ordering};
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut guard = super::api::CancellationGuard::new(Arc::clone(&cancelled));
    let result = compute_task(state.compute, move || {
        let _permit = permit;
        let (samples, stats) = model.synthesize(&prepared, || cancelled.load(Ordering::Relaxed))?;
        Ok::<_, String>((speech_bytes(&samples, pcm)?, stats.seed))
    })
    .await;
    guard.disarm();
    match result {
        Ok(Ok((bytes, seed))) => {
            let mut response = (voxcpm2_headers(pcm), bytes).into_response();
            response.headers_mut().insert("x-audio-seed", seed.into());
            response
        }
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Speech worker failed: {e}"),
        ),
    }
}

fn voxcpm2_headers(pcm: bool) -> [(&'static str, &'static str); 3] {
    [
        ("content-type", if pcm { "audio/pcm" } else { "audio/wav" }),
        ("x-audio-sample-rate", "48000"),
        ("x-audio-channels", "1"),
    ]
}

async fn start_pcm_stream(
    mut rx: tokio::sync::mpsc::Receiver<Result<axum::body::Bytes, axum::Error>>,
) -> Response {
    use tokio_stream::{wrappers::ReceiverStream, StreamExt};

    // Keep the status mutable until prefill and the first decode succeed.
    // Dropping this future also closes the worker's cancellation channel.
    let first = match rx.recv().await {
        Some(Ok(chunk)) => chunk,
        Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        None => return error(StatusCode::INTERNAL_SERVER_ERROR, "No speech generated"),
    };
    let chunks = tokio_stream::once(Ok(first)).chain(ReceiverStream::new(rx));
    (voxcpm2_headers(true), axum::body::Body::from_stream(chunks)).into_response()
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

    #[tokio::test]
    async fn voxcpm2_stream_reports_initial_failure_and_closes_on_disconnect() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        tx.send(Err(axum::Error::new(std::io::Error::other("prefill"))))
            .await
            .unwrap();
        assert_eq!(
            start_pcm_stream(rx).await.status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert!(tx.is_closed());

        let (tx, rx) = tokio::sync::mpsc::channel(1);
        tx.send(Ok(vec![1, 2].into())).await.unwrap();
        let response = start_pcm_stream(rx).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!tx.is_closed());
        drop(response);
        assert!(tx.is_closed());
    }

    #[test]
    fn voxcpm2_request_uses_the_server_instruction_and_lets_a_request_replace_it() {
        let parse = |value| serde_json::from_value::<VoxCpm2Request>(value).unwrap();
        let defaults = voxcpm2::Sampling::default();
        let request = parse(serde_json::json!({"input":"你好"}));
        let speech = request.into_request(defaults, Some("轻声".into())).unwrap();
        assert_eq!(speech.instruction.as_deref(), Some("轻声"));
        let request = parse(serde_json::json!({"input":"你好", "instruction":"轻快"}));
        let speech = request.into_request(defaults, Some("轻声".into())).unwrap();
        assert_eq!(speech.instruction.as_deref(), Some("轻快"));
        let request = parse(serde_json::json!({"input":"你好"}));
        let speech = request.into_request(defaults, None).unwrap();
        assert_eq!(speech.instruction, None);
    }

    #[test]
    fn voxcpm2_request_applies_overrides_and_requires_pcm_streams() {
        let parse = |value| serde_json::from_value::<VoxCpm2Request>(value).unwrap();
        let defaults = voxcpm2::Sampling {
            seed: Some(17),
            steps: 5,
            ..Default::default()
        };
        let request = parse(serde_json::json!({
            "input":"你好", "stream":true, "steps":7, "max_tokens":9, "cfg_scale":1.25,
        }));
        assert!(request.is_pcm().unwrap());
        let speech = request.into_request(defaults, None).unwrap();
        assert_eq!(speech.sampling.seed, Some(17));
        assert_eq!(speech.sampling.steps, 7);
        assert_eq!(speech.sampling.cfg, 1.25);
        assert_eq!(speech.sampling.max_patches, 9);
        let request = parse(serde_json::json!({"input":"Hi", "seed":0}));
        assert!(!request.is_pcm().unwrap());
        let speech = request.into_request(defaults, None).unwrap();
        assert_eq!(speech.sampling.seed, Some(0));
        assert_eq!(speech.sampling.steps, 5);
        for (format, expected) in [
            ("mp3", "response_format must be wav or pcm"),
            ("wav", "Streaming VoxCPM2 requires response_format=pcm"),
        ] {
            let request = parse(serde_json::json!({
                "input": "Hi", "stream": true, "response_format": format,
            }));
            assert_eq!(request.is_pcm().unwrap_err(), expected);
        }
        for bad in [
            serde_json::json!({"input":"Hi", "prompt_text":"unpaired"}),
            serde_json::json!({"input":"Hi", "reference_audio_base64":"not wav"}),
            serde_json::json!({"input":"Hi", "cfg_scale":0.0}),
        ] {
            assert!(parse(bad).into_request(defaults, None).is_err());
        }
        assert!(serde_json::from_value::<VoxCpm2Request>(serde_json::json!({
            "input":"Hi", "temperature":0.5
        }))
        .is_err());
    }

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
