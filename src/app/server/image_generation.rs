//! Image-generation HTTP transport. Model computation stays in models/diffusion.
use super::{
    compute_task,
    encoding::{base64_decode, decode_data_url},
    AppState, Backend,
};
use crate::{
    app::{
        diffusion::{decode_f32_bytes, pjit_options},
        CliOptions,
    },
    core::tensor::TensorSource,
    format::ggufrs::{open_model_source, ComponentRole},
    models::{
        diffusion::{
            ming_image::{GenerateError, Options as MingOptions, Pipeline as MingPipeline},
            pjit::{PjitOptions, PjitPipeline},
        },
        tessera,
    },
};
use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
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

pub(super) fn build_ming(
    options: &CliOptions,
    source: Option<Box<dyn TensorSource>>,
    defaults: MingOptions,
) -> Result<MingBackend, String> {
    let threads = crate::app::resolve_thread_count(
        options.threads,
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
    );
    Ok(MingBackend {
        pipeline: MingPipeline::open_with_source(&options.model, source, threads)?,
        defaults,
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompts {
    One(String),
    Many(Vec<String>),
}
impl Prompts {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::One(s) => std::slice::from_ref(s),
            Self::Many(v) => v,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    prompt: Prompts,
    stream: Option<bool>,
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
    pub(super) temperature: Option<f32>,
    pub(super) pixel_options: Option<tessera::PixelOptions>,
    noise: Option<String>,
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

    /// Validate one prompt before taking the generation slot.
    pub(super) fn validate_single_prompt(&self) -> Result<(), String> {
        if self.pixel_options.is_some() || self.temperature.is_some() {
            return Err("unsupported pixel sampling options for this model".into());
        }
        if self.stream.is_some() {
            return Err("this image model does not support stream".into());
        }
        let Prompts::One(prompt) = &self.prompt else {
            return Err("this image model requires a single prompt".into());
        };
        if prompt.trim().is_empty() || prompt.len() > 32768 {
            return Err("prompt must contain 1..=32768 bytes".into());
        }
        Ok(())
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

    pub(super) fn validate_pixel_inputs(&self) -> Result<(), String> {
        if self
            .response_format
            .as_deref()
            .is_some_and(|f| f != "b64_json")
        {
            return Err("Tessera supports response_format=b64_json".into());
        }
        let prompts = self.prompt.as_slice();
        tessera::validate_batch_size(prompts.len().saturating_mul(self.n.unwrap_or(1)))?;
        for prompt in prompts {
            tessera::validate_prompt(prompt)?;
        }
        Ok(())
    }

    fn options(&self, defaults: &PjitOptions) -> Result<PjitOptions, String> {
        self.validate_single_prompt()?;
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
        self.validate_single_prompt()?;
        self.single_image()?;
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
    MingImage {
        options: MingOptions,
        reference: Option<image::DynamicImage>,
        noise: Option<Vec<f32>>,
    },
    Diffusion(super::diffusion::DiffusionPlan),
}

pub(super) async fn generate(
    State(state): State<AppState>,
    request: Result<Json<Request>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(mut request) = request.map_err(json_error)?;
    validate_model(&state, request.model.as_deref())?;
    if request.noise.is_some() && !matches!(state.model.as_ref(), Backend::MingImage(_)) {
        return Err(bad_request("noise is only supported by Ming Image"));
    }
    // Resolve the request before taking the slot, so a bad request never
    // queues behind a running generation.
    let plan = match state.model.as_ref() {
        Backend::Pjit(backend) => {
            Plan::Pjit(request.options(&backend.defaults).map_err(bad_request)?)
        }
        Backend::MingImage(backend) => {
            let options = request
                .ming_options(backend.defaults, false)
                .map_err(bad_request)?;
            let noise = if let Some(encoded) = request.noise.take() {
                let expected = options.noise_len(None).map_err(bad_request)?;
                Some(
                    tokio::task::spawn_blocking(move || decode_noise(&encoded, expected))
                        .await
                        .map_err(internal_error)?
                        .map_err(bad_request)?,
                )
            } else {
                None
            };
            Plan::MingImage {
                options,
                reference: None,
                noise,
            }
        }
        Backend::Diffusion(backend) => {
            Plan::Diffusion(backend.plan(&request).map_err(bad_request)?)
        }
        _ => return Err(error(StatusCode::NOT_FOUND, "Image generation unavailable")),
    };
    run(state, plan, request).await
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
    noise: Option<String>,
}

pub(super) async fn edit(
    State(state): State<AppState>,
    edit: Result<Json<EditRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(edit) = edit.map_err(json_error)?;
    let Backend::MingImage(backend) = state.model.as_ref() else {
        return Err(error(StatusCode::NOT_FOUND, "Image editing unavailable"));
    };
    let request = Request {
        prompt: Prompts::One(edit.prompt),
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
        stream: None,
        temperature: None,
        pixel_options: None,
        noise: None,
    };
    validate_model(&state, request.model.as_deref())?;
    let options = request
        .ming_options(backend.defaults, true)
        .map_err(bad_request)?;
    let (reference, noise) = tokio::task::spawn_blocking(move || {
        let reference = decode_edit(edit.image.trim())?;
        let expected = options.noise_len(Some(&reference))?;
        let noise = edit
            .noise
            .as_deref()
            .map(|encoded| decode_noise(encoded, expected))
            .transpose()?;
        Ok::<_, String>((reference, noise))
    })
    .await
    .map_err(internal_error)?
    .map_err(bad_request)?;
    let plan = Plan::MingImage {
        options,
        reference: Some(reference),
        noise,
    };
    run(state, plan, request).await
}

fn decode_edit(source: &str) -> Result<image::DynamicImage, String> {
    let bytes = decode_data_url(source)?.bytes;
    let format = image::guess_format(&bytes)
        .ok()
        .filter(|format| matches!(format, image::ImageFormat::Png | image::ImageFormat::Jpeg))
        .ok_or("Ming Image reference must be PNG or JPEG")?;
    const MAX_DIMENSION: u32 = 4096;
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(u64::from(MAX_DIMENSION).pow(2) * 8);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|e| format!("Invalid reference image: {e}"))
}

fn decode_noise(encoded: &str, expected: usize) -> Result<Vec<f32>, String> {
    let bytes = base64_decode(encoded)?;
    if bytes.len() != expected * size_of::<f32>() {
        return Err(format!("Ming Image noise requires {expected} F32 values"));
    }
    decode_f32_bytes(&bytes, "Ming Image noise")
}

fn validate_model(state: &AppState, model: Option<&str>) -> Result<(), ApiError> {
    if model.is_some_and(|name| name != state.model_name) {
        return Err(bad_request("Unknown model"));
    }
    Ok(())
}

fn internal_error(message: impl ToString) -> ApiError {
    error(StatusCode::INTERNAL_SERVER_ERROR, message)
}

fn bad_request(message: impl ToString) -> ApiError {
    error(StatusCode::BAD_REQUEST, message)
}

fn json_error(rejection: JsonRejection) -> ApiError {
    let status = if matches!(rejection, JsonRejection::JsonDataError(_)) {
        StatusCode::BAD_REQUEST
    } else {
        rejection.status()
    };
    error(status, rejection.body_text())
}

async fn run(state: AppState, plan: Plan, request: Request) -> Result<Response, ApiError> {
    let stream = request.stream.unwrap_or(false);
    let permit = state
        .generation_slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "Image generation is busy"))?;
    let model = state.model.clone();
    let policy = state.compute;
    let generate = move |preview: Option<&mut tessera::Preview<'_>>| {
        let _permit = permit;
        let prompts: Vec<_> = request
            .prompt
            .as_slice()
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.as_str(), request.n.unwrap_or(1)))
            .collect();
        let images = match (model.as_ref(), &plan) {
            (Backend::Pjit(backend), Plan::Pjit(options)) => {
                vec![crate::app::diffusion::into_rgb_image(
                    backend
                        .pipeline
                        .generate(prompts[0], options, None)
                        .map_err(internal_error)?,
                )
                .map_err(internal_error)?]
            }
            (Backend::Diffusion(backend), Plan::Diffusion(plan)) => backend
                .generate(plan, &prompts, preview)
                .map_err(internal_error)?,
            (
                Backend::MingImage(backend),
                Plan::MingImage {
                    options,
                    reference,
                    noise,
                },
            ) => {
                let rgba = backend
                    .pipeline
                    .generate(
                        prompts[0],
                        *options,
                        reference.as_ref(),
                        noise.as_deref(),
                        policy,
                    )
                    .map_err(|error| match error {
                        GenerateError::InvalidInput(message) => bad_request(message),
                        GenerateError::Inference(message) => internal_error(message),
                    })?;
                vec![image::DynamicImage::ImageRgba8(rgba)]
            }
            _ => unreachable!(),
        };
        let data = images
            .into_iter()
            .map(|image| encode_png(&image).map(|png| serde_json::json!({"b64_json": png})))
            .collect::<Result<Vec<_>, String>>()
            .map_err(internal_error)?;
        Ok::<_, ApiError>(
            serde_json::json!({"created":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs(),"data":data}),
        )
    };
    if stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, std::convert::Infallible>>(2);
        let previews = tx.clone();
        let job = compute_task(policy, move || {
            generate(Some(&mut |step, index, image| {
                let payload = serde_json::json!({"step":step.index, "total_steps":step.total, "index":index,
                    "phase":if step.polish {"polish"} else {"decode"}, "b64_json":encode_png(&image.into())?});
                previews
                    .blocking_send(Ok(Event::default()
                        .event("image.preview")
                        .data(payload.to_string())))
                    .map_err(|_| "client disconnected".to_owned())
            }))
        });
        tokio::spawn(async move {
            let (event, payload) = match job.await.map_err(internal_error).and_then(|result| result)
            {
                Ok(data) => ("image.completed", data),
                Err((_, Json(payload))) => ("error", payload),
            };
            let _ = tx
                .send(Ok(Event::default().event(event).data(payload.to_string())))
                .await;
        });
        return Ok(Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response());
    }
    let data = compute_task(policy, move || generate(None))
        .await
        .map_err(internal_error)??;
    Ok(Json(data).into_response())
}

fn encode_png(image: &image::DynamicImage) -> Result<String, String> {
    Ok(base64::engine::general_purpose::STANDARD
        .encode(crate::app::diffusion::encode_image_png(image)?))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::diffusion::ming_image_options;

    #[tokio::test]
    async fn unknown_image_request_fields_are_bad_requests() {
        use axum::extract::FromRequest;

        let request = |body: &'static str| {
            axum::http::Request::post("/")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body))
                .unwrap()
        };
        let generation =
            Json::<Request>::from_request(request(r#"{"prompt":"test","unexpected":true}"#), &())
                .await;
        let edit = Json::<EditRequest>::from_request(
            request(r#"{"prompt":"test","image":"!","unexpected":true}"#),
            &(),
        )
        .await;
        assert_eq!(
            json_error(generation.err().unwrap()).0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(json_error(edit.err().unwrap()).0, StatusCode::BAD_REQUEST);
    }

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
        for json in [
            r#"{"prompt":"test","negative_prompt":""}"#,
            r#"{"prompt":"test","temperature":1}"#,
            r#"{"prompt":"test","stream":true}"#,
            r#"{"prompt":["test","other"]}"#,
        ] {
            assert!(
                request(json).ming_options(defaults, false).is_err(),
                "{json}"
            );
        }
        let pixel = request(r#"{"prompt":["test","other"],"stream":true}"#);
        assert!(pixel.validate_pixel_inputs().is_ok());
    }

    #[test]
    fn edit_decodes_rgba_data_and_rejects_paths() {
        let image = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([1, 2, 3, 4]),
        ));
        let png = encode_png(&image).unwrap();
        assert!(png.ends_with('='));
        let strip = png.trim_end_matches('=');
        let source = format!("data:image/png;base64,{}\r\n{}", &strip[..76], &strip[76..]);
        assert_eq!(
            decode_edit(&source).unwrap().into_rgba8(),
            image.clone().into_rgba8()
        );
        let mut jpeg = std::io::Cursor::new(Vec::new());
        image
            .to_rgb8()
            .write_to(&mut jpeg, image::ImageFormat::Jpeg)
            .unwrap();
        let jpeg = base64::engine::general_purpose::STANDARD.encode(jpeg.into_inner());
        let decoded = decode_edit(&jpeg).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (1, 1));
        assert!(decode_edit("file:///tmp/reference.png").is_err());
    }

    #[test]
    fn edit_rejects_other_image_formats() {
        for format in [
            image::ImageFormat::Gif,
            image::ImageFormat::Bmp,
            image::ImageFormat::Tiff,
        ] {
            let mut bytes = std::io::Cursor::new(Vec::new());
            image::RgbImage::new(1, 1)
                .write_to(&mut bytes, format)
                .unwrap();
            let encoded = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
            assert!(
                decode_edit(&encoded).unwrap_err().contains("PNG or JPEG"),
                "{format:?}"
            );
        }
    }

    #[test]
    fn ming_cli_and_http_use_exact_sizes_with_separate_defaults() {
        let args = ["rmi", "--model", "ming.gguf"].map(String::from);
        let defaults = crate::app::parse_cli_options(&args).unwrap();
        let cli = ming_image_options(&defaults, false).unwrap();
        let http = ming_image_options(&defaults, true).unwrap();
        assert_eq!((cli.width, cli.height), (2048, 2048));
        let args = ["rmi", "--model", "ming.gguf", "--resolution", "1280"].map(String::from);
        let override_options = crate::app::parse_cli_options(&args).unwrap();
        for server in [false, true] {
            let options = ming_image_options(&override_options, server).unwrap();
            assert_eq!((options.width, options.height), (1280, 1280));
        }
        assert_eq!((http.width, http.height), (1024, 1024));
        let request: Request =
            serde_json::from_str(r#"{"prompt":"test","size":"1280x1280"}"#).unwrap();
        let options = request.ming_options(http, false).unwrap();
        assert_eq!((options.width, options.height), (1280, 1280));
    }

    #[test]
    fn ming_noise_requires_whole_finite_f32_values() {
        let encode =
            |value: f32| base64::engine::general_purpose::STANDARD.encode(value.to_le_bytes());
        assert_eq!(decode_noise(&encode(-1.25), 1).unwrap(), [-1.25]);
        assert!(decode_noise(&encode(1.0), 2)
            .unwrap_err()
            .contains("2 F32 values"));
        assert!(decode_noise("AA", 1).is_err());
        assert!(decode_noise("noise.f32", 1).is_err());
        for value in [f32::NAN, f32::INFINITY] {
            assert!(decode_noise(&encode(value), 1)
                .unwrap_err()
                .contains("NaN or infinity"));
        }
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
