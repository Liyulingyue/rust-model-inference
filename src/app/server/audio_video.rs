//! Non-streaming joint video/audio generation.
use super::{compute_task, video_generation::error, AppState, Backend};
use crate::{
    app::{
        audio_video::{self, Request},
        video_generation::{private_directory, read_mp4},
        CliOptions,
    },
    core::tensor::TensorSource,
    models::diffusion::{
        dreamx::media::require_ffmpeg,
        minimax_h3::{Engine, Options},
    },
};
use axum::{
    extract::State,
    http::{header, StatusCode},
    Json,
};
use std::sync::Arc;

pub(super) struct AudioVideoBackend {
    engine: Engine,
    defaults: Options,
}

pub(super) fn build(
    cli: &CliOptions,
    source: Arc<dyn TensorSource>,
) -> Result<AudioVideoBackend, String> {
    let defaults = audio_video::defaults(cli, true)?;
    require_ffmpeg()?;
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = crate::app::resolve_thread_count(cli.threads, available);
    Ok(AudioVideoBackend {
        engine: Engine::load(source, threads)?,
        defaults,
    })
}

pub(super) async fn generate(
    State(state): State<AppState>,
    Json(request): Json<Request>,
) -> Result<([(header::HeaderName, &'static str); 2], Vec<u8>), (StatusCode, Json<serde_json::Value>)>
{
    let bad = |message: String| error(StatusCode::BAD_REQUEST, message);
    let internal = |message: String| error(StatusCode::INTERNAL_SERVER_ERROR, message);
    let Backend::AudioVideo(backend) = state.model.as_ref() else {
        return Err(error(StatusCode::NOT_FOUND, "Video generation unavailable"));
    };
    if request
        .model
        .as_deref()
        .is_some_and(|m| m != state.model_name)
    {
        return Err(bad("Unknown model".into()));
    }
    let options = request
        .validate(&backend.defaults, backend.engine.variant(), true)
        .map_err(bad)?;
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "Video generation is busy"))?;
    let policy = state.compute;
    let bytes = compute_task(policy, move || {
        let _permit = permit;
        let Backend::AudioVideo(backend) = state.model.as_ref() else {
            unreachable!()
        };
        let (prompt, refs) = request.decode(&options).map_err(bad)?;
        options
            .validate_input(backend.engine.variant(), &prompt, &refs)
            .map_err(bad)?;
        let output = backend
            .engine
            .generate(&prompt, refs, &options, policy)
            .map_err(internal)?;
        let dir = private_directory(&std::env::temp_dir()).map_err(internal)?;
        let path = dir.0.join("generation.mp4");
        audio_video::write(&output, &path, false).map_err(internal)?;
        read_mp4(&path).map_err(internal)
    })
    .await
    .map_err(|e| internal(e.to_string()))??;
    Ok((
        [
            (header::CONTENT_TYPE, "video/mp4"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        bytes,
    ))
}
