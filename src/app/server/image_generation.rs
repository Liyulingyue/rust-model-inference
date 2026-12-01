//! Image-generation HTTP transport. Model computation stays in models/diffusion.
use super::{compute_task, AppState, Backend};
use crate::{
    app::{
        diffusion::{encode_image_png, ming_image_options, pjit_options},
        CliOptions,
    },
    core::tensor::TensorSource,
    format::ggufrs::{open_model_source, ComponentRole},
    models::diffusion::{
        ming_image::{GenerateError, Options as MingOptions, Pipeline as MingPipeline},
        pjit::{PjitOptions, PjitPipeline},
    },
};
use axum::{extract::State, http::StatusCode, Json};
use base64::Engine;
use serde::Deserialize;
use std::sync::Arc;

pub(super) struct PjitBackend {
    pipeline: PjitPipeline,
    defaults: PjitOptions,
}
pub(super) fn build(
    options: &CliOptions,
    source: Arc<dyn TensorSource>,
) -> Result<PjitBackend, String> {
    let defaults = server_defaults(options)?;
    let text = options
        .text_encoder
        .as_deref()
        .ok_or("P-JiT requires --text-encoder")?;
    let text = Arc::from(open_model_source(text, ComponentRole::Llm).map_err(|e| e.to_string())?);
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = crate::app::resolve_thread_count(options.threads, available);
    Ok(PjitBackend {
        pipeline: PjitPipeline::load(source, text, threads)?,
        defaults,
    })
}
fn server_defaults(options: &CliOptions) -> Result<PjitOptions, String> {
    let defaults = pjit_options(options)?;
    if options.noise.is_some()
        || options.out.is_some()
        || options.prompt.is_some()
        || options.overwrite
    {
        return Err("HTTP image generation does not accept --prompt, --noise, --out or --overwrite; supply prompts per request".into());
    }
    Ok(defaults)
}
pub(super) struct MingBackend {
    pipeline: MingPipeline,
    defaults: MingOptions,
}

pub(super) fn build_ming(options: &CliOptions) -> Result<MingBackend, String> {
    let defaults = ming_image_options(options, true)?;
    let threads = crate::app::resolve_thread_count(
        options.threads,
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
    );
    Ok(MingBackend {
        pipeline: MingPipeline::open(&options.model, threads)?,
        defaults,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) prompt: String,
    pub(super) model: Option<String>,
    pub(super) size: Option<String>,
    pub(super) n: Option<usize>,
    pub(super) response_format: Option<String>,
    pub(super) width: Option<usize>,
    pub(super) height: Option<usize>,
    pub(super) steps: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) guidance: Option<f32>,
    pub(super) negative_prompt: Option<String>,
}
type ApiError = (StatusCode, Json<serde_json::Value>);
fn error(status: StatusCode, message: impl ToString) -> ApiError {
    (
        status,
        Json(serde_json::json!({"error":{"message":message.to_string()}})),
    )
}
impl Request {
    /// The square resolution the request asks for, if any.
    ///
    /// The diffusion models generate square images, so a request naming two
    /// different sides is a bad request rather than something to round.
    pub(super) fn resolution(&self) -> Result<Option<usize>, String> {
        let (width, height) = match (&self.size, self.width, self.height) {
            (Some(size), None, None) => {
                let (width, height) = size.split_once('x').ok_or("size must be WIDTHxHEIGHT")?;
                (
                    width.parse().map_err(|_| "invalid width")?,
                    height.parse().map_err(|_| "invalid height")?,
                )
            }
            (None, Some(width), Some(height)) => (width, height),
            (None, Some(width), None) => (width, width),
            (None, None, Some(height)) => (height, height),
            (Some(_), _, _) => return Err("size conflicts with width/height".into()),
            (None, None, None) => return Ok(None),
        };
        if width != height {
            return Err("this model generates square images; width and height must match".into());
        }
        if width == 0 {
            return Err("resolution must be positive".into());
        }
        Ok(Some(width))
    }

    /// The prompt, if it is one the models can encode.
    ///
    /// Checked before the generation slot is taken, so an empty prompt
    /// fails fast instead of queueing behind a running generation.
    pub(super) fn prompt_text(&self) -> Result<&str, String> {
        if self.prompt.trim().is_empty() || self.prompt.len() > 32768 {
            return Err("prompt must contain 1..=32768 bytes".into());
        }
        Ok(&self.prompt)
    }

    /// The shared request shape every image-generation backend accepts.
    ///
    /// One image per request, returned as base64: the route has a single
    /// PNG to give back.
    pub(super) fn single_image(&self) -> Result<(), String> {
        if self.n.is_some_and(|n| n != 1)
            || self
                .response_format
                .as_deref()
                .is_some_and(|f| f != "b64_json")
        {
            return Err("image generation supports n=1 and response_format=b64_json".into());
        }
        Ok(())
    }

    fn options(&self, defaults: &PjitOptions) -> Result<PjitOptions, String> {
        self.prompt_text()?;
        self.single_image()?;
        let mut options = defaults.clone();
        if let Some(size) = &self.size {
            if self.width.is_some() || self.height.is_some() {
                return Err("size conflicts with width/height".into());
            }
            let (w, h) = size.split_once('x').ok_or("size must be WIDTHxHEIGHT")?;
            options.width = w.parse().map_err(|_| "invalid width")?;
            options.height = h.parse().map_err(|_| "invalid height")?;
        }
        if let Some(v) = self.width {
            options.width = v
        }
        if let Some(v) = self.height {
            options.height = v
        }
        if let Some(v) = self.steps {
            options.steps = v
        }
        if let Some(v) = self.seed {
            options.seed = v
        }
        if let Some(v) = self.guidance {
            options.guidance = v
        }
        if let Some(v) = &self.negative_prompt {
            options.negative_prompt = v.clone()
        }
        if options.negative_prompt.len() > 32768 {
            return Err("negative_prompt exceeds 32768 bytes".into());
        }
        options.validate()?;
        Ok(options)
    }
    fn ming_options(&self, defaults: MingOptions, edit: bool) -> Result<MingOptions, String> {
        self.single_image()?;
        self.prompt_text()?;
        if self.negative_prompt.is_some() {
            return Err(
                "Ming Image CFG uses zero conditioning and does not accept negative_prompt".into(),
            );
        }
        let mut options = defaults;
        if edit && (self.size.is_some() || self.width.is_some() || self.height.is_some()) {
            return Err("Ming Image edit size is derived from the reference image".into());
        }
        match (&self.size, self.width, self.height) {
            (None, None, None) => {}
            (Some(size), None, None) => {
                let (width, height) = size.split_once('x').ok_or("size must be WIDTHxHEIGHT")?;
                options.width = width.parse().map_err(|_| "invalid width")?;
                options.height = height.parse().map_err(|_| "invalid height")?;
            }
            (None, Some(width), Some(height)) => {
                options.width = width;
                options.height = height;
            }
            _ => return Err("Supply width and height together, or use size".into()),
        }
        options.steps = self.steps.unwrap_or(defaults.steps);
        options.seed = self.seed.unwrap_or(defaults.seed);
        options.cfg = self.guidance.unwrap_or(defaults.cfg);
        options.validate_generation()?;
        Ok(options)
    }
}
/// What the request resolved to, per backend.
enum Plan {
    Pjit(PjitOptions),
    MingImage(MingOptions, Option<String>),
    Diffusion(super::diffusion::DiffusionPlan),
}

pub(super) async fn generate(
    State(state): State<AppState>,
    Json(request): Json<Request>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model(&state, &request)?;
    // Resolve the request before taking the slot, so a bad request never
    // queues behind a running generation.
    let plan = match state.model.as_ref() {
        Backend::Pjit(backend) => Plan::Pjit(
            request
                .options(&backend.defaults)
                .map_err(|e| error(StatusCode::BAD_REQUEST, e))?,
        ),
        Backend::MingImage(backend) => Plan::MingImage(
            request
                .ming_options(backend.defaults, false)
                .map_err(bad_request)?,
            None,
        ),
        Backend::Diffusion(backend) => Plan::Diffusion(
            backend
                .plan(&request)
                .map_err(|e| error(StatusCode::BAD_REQUEST, e))?,
        ),
        _ => return Err(error(StatusCode::NOT_FOUND, "Image generation unavailable")),
    };
    run(state, plan, request.prompt).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EditRequest {
    image: String,
    prompt: String,
    model: Option<String>,
    steps: Option<usize>,
    seed: Option<u64>,
    guidance: Option<f32>,
    n: Option<usize>,
    response_format: Option<String>,
}

pub(super) async fn edit(
    State(state): State<AppState>,
    Json(edit): Json<EditRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Backend::MingImage(backend) = state.model.as_ref() else {
        return Err(error(StatusCode::NOT_FOUND, "Image editing unavailable"));
    };
    let request = Request {
        prompt: edit.prompt,
        model: edit.model,
        steps: edit.steps,
        seed: edit.seed,
        guidance: edit.guidance,
        n: edit.n,
        response_format: edit.response_format,
        size: None,
        width: None,
        height: None,
        negative_prompt: None,
    };
    validate_model(&state, &request)?;
    let options = request
        .ming_options(backend.defaults, true)
        .map_err(bad_request)?;
    run(
        state,
        Plan::MingImage(options, Some(edit.image)),
        request.prompt,
    )
    .await
}

fn decode_edit(source: &str) -> Result<image::DynamicImage, String> {
    // The edit endpoint accepts image bytes and never interprets request content as a disk path.
    let encoded = if source.starts_with("data:") {
        source
            .split_once(";base64,")
            .ok_or("expected a base64 image data URI")?
            .1
    } else {
        source
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| "expected a base64 reference image")?;
    const MAX_DIMENSION: u32 = 4096;
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    let mut reader = reader;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(u64::from(MAX_DIMENSION).pow(2) * 8);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|e| format!("Invalid reference image: {e}"))
}

fn validate_model(state: &AppState, request: &Request) -> Result<(), ApiError> {
    if request
        .model
        .as_deref()
        .is_some_and(|m| m != state.model_name)
    {
        return Err(bad_request("Unknown model"));
    }
    request.prompt_text().map_err(bad_request)?;
    Ok(())
}

fn internal_error(message: impl ToString) -> ApiError {
    error(StatusCode::INTERNAL_SERVER_ERROR, message)
}

fn bad_request(message: impl ToString) -> ApiError {
    error(StatusCode::BAD_REQUEST, message)
}

async fn run(
    state: AppState,
    plan: Plan,
    prompt: String,
) -> Result<Json<serde_json::Value>, ApiError> {
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "Image generation is busy"))?;
    let model = state.model.clone();
    let policy = state.compute;
    let data = compute_task(policy, move || {
        let _permit = permit;
        let rgb = match (model.as_ref(), plan) {
            (Backend::Pjit(backend), Plan::Pjit(options)) => backend
                .pipeline
                .generate(&prompt, &options, None)
                .map_err(internal_error)?,
            (Backend::Diffusion(backend), Plan::Diffusion(plan)) => {
                backend.generate(&plan, &prompt).map_err(internal_error)?
            }
            (Backend::MingImage(backend), Plan::MingImage(options, reference)) => {
                let reference = reference
                    .as_deref()
                    .map(str::trim)
                    .map(decode_edit)
                    .transpose()
                    .map_err(bad_request)?;
                let rgba = backend
                    .pipeline
                    .generate(&prompt, options, reference.as_ref(), None, policy)
                    .map_err(|error| match error {
                        GenerateError::InvalidInput(message) => bad_request(message),
                        GenerateError::Inference(message) => internal_error(message),
                    })?;
                let png = encode_image_png(
                    rgba.as_raw(),
                    rgba.width(),
                    rgba.height(),
                    image::ColorType::Rgba8,
                )
                .map_err(internal_error)?;
                return Ok(base64::engine::general_purpose::STANDARD.encode(png));
            }
            _ => unreachable!(),
        };
        let png = encode_image_png(&rgb.bytes, rgb.width, rgb.height, image::ColorType::Rgb8)
            .map_err(internal_error)?;
        Ok(base64::engine::general_purpose::STANDARD.encode(png))
    })
    .await
    .map_err(internal_error)??;
    Ok(Json(
        serde_json::json!({"created":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs(),"data":[{"b64_json":data}]}),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ming_accepts_rectangles_and_rejects_unsupported_overrides() {
        let request = |json| serde_json::from_str::<Request>(json).unwrap();
        let defaults = MingOptions::default();
        let wide = request(r#"{"prompt":"test","size":"1280x720","guidance":1.5}"#);
        let options = wide.ming_options(defaults, false).unwrap();
        assert_eq!(
            (options.width, options.height, options.cfg),
            (1280, 720, 1.5)
        );
        assert!(wide.ming_options(defaults, true).is_err());
        let negative = request(r#"{"prompt":"test","negative_prompt":""}"#);
        assert!(negative.ming_options(defaults, false).is_err());
    }

    #[test]
    fn edit_decodes_rgba_data_and_rejects_paths() {
        let png = encode_image_png(&[1, 2, 3, 4], 1, 1, image::ColorType::Rgba8).unwrap();
        let source = "data:image/png;base64,".to_owned()
            + &base64::engine::general_purpose::STANDARD.encode(png);
        assert_eq!(
            decode_edit(&source).unwrap().to_rgba8().as_raw(),
            &[1, 2, 3, 4]
        );
        assert!(decode_edit("file:///tmp/reference.png").is_err());
    }

    #[test]
    fn rejects_cli_only_server_options_before_loading() {
        for extra in [
            vec!["--noise", "noise.f32"],
            vec!["--out", "output.png"],
            vec!["--prompt", "cat"],
            vec!["--overwrite"],
        ] {
            let args: Vec<_> = [vec!["server", "--model", "pjit.gguf"], extra]
                .concat()
                .into_iter()
                .map(String::from)
                .collect();
            let options = crate::app::parse_cli_options(&args).unwrap();
            assert!(server_defaults(&options)
                .unwrap_err()
                .contains("HTTP image generation"));
        }
        let args = ["server", "--model", "pjit.gguf"].map(String::from);
        assert!(server_defaults(&crate::app::parse_cli_options(&args).unwrap()).is_ok());
    }
    #[test]
    fn rejects_invalid_image_requests_before_loading() {
        let request: Request =
            serde_json::from_value(serde_json::json!({"prompt":"fox","size":"33x35","steps":2}))
                .unwrap();
        let options = request.options(&PjitOptions::default()).unwrap();
        assert_eq!((options.width, options.height), (33, 35));
        for fields in [
            serde_json::json!({"prompt":" "}),
            serde_json::json!({"prompt":"x","n":2}),
            serde_json::json!({"prompt":"x","size":"99999x1"}),
            serde_json::json!({"prompt":"x","size":"32x32","width":32}),
        ] {
            let request: Request = serde_json::from_value(fields).unwrap();
            assert!(request.options(&PjitOptions::default()).is_err());
        }
        assert!(serde_json::from_value::<Request>(
            serde_json::json!({"prompt":"x","unexpected":true})
        )
        .is_err());
    }
}
