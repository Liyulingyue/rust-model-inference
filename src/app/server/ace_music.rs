//! The ACE-Music song route over HTTP.
//!
//! `POST /v1/audio/song` renders a song: the caption and the lyric go in,
//! the waveform comes out.  The request is the upstream's own vocabulary --
//! the caption, the lyric, the length and the plan's fields -- and the
//! response is a WAV at 48 kHz.
//!
//! The language model's own text route stays where it was: the model's
//! chat completions are the planning pass, and they are unchanged.

use super::{compute_task, AppState, Backend, ErrorResponse};
use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use std::sync::{Arc, Mutex};

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::Tokenizer;
use crate::models::ace_music::pipeline::{AceMusicPipeline, SongRequest};
use crate::models::ace_music::sampler::FlowSampler;

/// The ACE-Music backend: the language model's text route and the pipeline.
pub(super) struct AceMusicBackend {
    /// The language model's own route: the planning pass.
    pub(super) text: super::TextBackend,
    /// The pipeline: the language model, the diffusion transformer and the
    /// spectrogram decoder.
    pub(super) pipeline: Mutex<AceMusicPipeline<'static>>,
    /// The tokenizer the towers and the language model read with.
    pub(super) tokenizer: Arc<dyn Tokenizer>,
    /// The pool the pipeline's kernels share.
    pub(super) pool: Arc<ComputePool>,
    /// The package the pipeline borrows its weights from.
    pub(super) source: Arc<dyn TensorSource>,
    /// The defaults a request inherits.
    pub(super) defaults: Defaults,
}

impl AceMusicBackend {
    /// The language model's own route.
    pub(super) fn text(&self) -> &super::TextBackend {
        &self.text
    }
}

/// What a request inherits when it does not say.
#[derive(Debug, Clone)]
pub(super) struct Defaults {
    pub(super) seed: u64,
    pub(super) steps: usize,
    pub(super) sampler: FlowSampler,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    /// The song's description.
    pub(super) caption: String,
    /// The song's words.  An empty lyric is an instrumental.
    #[serde(default)]
    pub(super) lyrics: String,
    /// The song's length in seconds.
    #[serde(default)]
    pub(super) duration_seconds: Option<f64>,
    /// The tempo.
    #[serde(default)]
    pub(super) bpm: Option<String>,
    /// The key and the mode.
    #[serde(default)]
    pub(super) keyscale: Option<String>,
    /// The time signature.
    #[serde(default)]
    pub(super) timesignature: Option<String>,
    /// The vocal language, a code such as `en`.
    #[serde(default)]
    pub(super) language: Option<String>,
    /// The seed of the flow's noise.
    #[serde(default)]
    pub(super) seed: Option<u64>,
    /// The number of the flow sampler's forward passes.
    #[serde(default)]
    pub(super) steps: Option<usize>,
    /// The flow sampler: `euler`, `ab3` or `midpoint`.
    #[serde(default)]
    pub(super) sampler: Option<String>,
    /// Whether the song is rendered window by window.  The default is the
    /// upstream's streaming recipe.
    #[serde(default)]
    pub(super) streaming: Option<bool>,
    /// Whether the music stage is decoded with the DSpark draft.  The
    /// default is off: on the CPU the speculation is slower than the
    /// plain decoding.
    #[serde(default)]
    pub(super) drafter: Option<bool>,
    /// `wav` (the default) or `pcm`.
    #[serde(default)]
    pub(super) response_format: Option<String>,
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

/// `POST /v1/audio/song`: render a song.
pub(super) async fn render(State(state): State<AppState>, Json(req): Json<Request>) -> Response {
    // The task owns the backend, so the model handle is cloned into it.
    let model = Arc::clone(&state.model);
    let Backend::AceMusic(backend) = model.as_ref() else {
        return error(
            StatusCode::BAD_REQUEST,
            "Server is not running an ACE-Music model",
        );
    };
    let format = req.response_format.as_deref().unwrap_or("wav");
    if !matches!(format, "wav" | "pcm") {
        return error(
            StatusCode::BAD_REQUEST,
            "response_format must be wav or pcm",
        );
    }
    let sampler = match req.sampler.as_deref() {
        None | Some("midpoint") => FlowSampler::Midpoint,
        Some("euler") => FlowSampler::Euler,
        Some("ab3") => FlowSampler::Ab3,
        Some(other) => {
            return error(
                StatusCode::BAD_REQUEST,
                format!("sampler must be one of euler, ab3 or midpoint, got {other:?}"),
            )
        }
    };
    let request = SongRequest {
        duration_seconds: req.duration_seconds,
        bpm: req.bpm.clone(),
        keyscale: req.keyscale.clone(),
        timesignature: req.timesignature.clone(),
        language: req.language.clone(),
        seed: req.seed.unwrap_or(backend.defaults.seed),
        steps: req.steps.unwrap_or(backend.defaults.steps),
        sampler,
        streaming: req.streaming.unwrap_or(true),
        drafter: req.drafter.unwrap_or(false),
        ..SongRequest::new(
            req.caption.clone(),
            req.lyrics.clone(),
            req.seed.unwrap_or(backend.defaults.seed),
        )
    };
    let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "The song model is busy");
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&backend.tokenizer);
    let pool = Arc::clone(&backend.pool);
    let pcm_format = format == "pcm";
    let compute = state.compute;
    let result = compute_task(compute, move || {
        let _permit = permit;
        let Backend::AceMusic(backend) = model.as_ref() else {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "The song model is gone".to_string(),
            ));
        };
        let mut pipeline = backend.pipeline.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "The song pipeline is poisoned".to_string(),
            )
        })?;
        let song = pipeline
            .run(&request, tokenizer.as_ref(), &pool)
            .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error))?;
        Ok((song.pcm, song.sample_rate))
    })
    .await;
    let result: Result<Result<(Vec<f32>, usize), (StatusCode, String)>, tokio::task::JoinError> =
        result;

    match result {
        Ok(Ok((pcm, sample_rate))) => {
            let wav = crate::format::wav::encode_wav_pcm16_channels(&pcm, sample_rate as u32, 2)
                .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()));
            match wav {
                Ok(wav) => {
                    let content_type = if pcm_format { "audio/pcm" } else { "audio/wav" };
                    let body = if pcm_format { wav[44..].to_vec() } else { wav };
                    (StatusCode::OK, [(header::CONTENT_TYPE, content_type)], body).into_response()
                }
                Err((status, message)) => error(status, message),
            }
        }
        Ok(Err((status, message))) => error(status, message),
        Err(failure) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("The song worker failed: {failure}"),
        ),
    }
}
