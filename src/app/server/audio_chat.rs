use super::{AppState, Backend};
use crate::app::audio_chat::Media;
use crate::app::media::video::Profile;
use crate::models::template_text::{self, PlainTextSink};
use crate::ops::generation_runtime::{CollectSink, Flow, GenerationRequest, TokenSink, VideoInput};
use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

pub(super) struct AudioChatBackend {
    pub(super) text: super::TextBackend,
    pub(super) speech: super::speech_output::SpeechBackend,
    pub(super) realtime: Option<super::realtime::RealtimeBackend>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    audio: Option<String>,
    video: Option<String>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default = "default_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    stream: bool,
    enable_thinking: Option<bool>,
    #[serde(default)]
    output_audio: bool,
    reference_audio: Option<String>,
    seed: Option<u64>,
}

fn default_tokens() -> usize {
    128
}

impl Request {
    fn validate(&self, spoken_replies: bool) -> Result<(), String> {
        if self.max_tokens == 0
            || !self.temperature.is_finite()
            || !(0.0..=2.0).contains(&self.temperature)
        {
            return Err(
                "max_tokens must be positive and temperature must be finite in [0,2]".into(),
            );
        }
        if spoken_replies
            && self.output_audio
            && (!self.prompt.trim().is_empty() || !self.images.is_empty())
        {
            return Ok(());
        }
        validate_attachments(self.audio.as_deref(), self.video.as_deref())
    }
}

fn error(status: StatusCode, message: impl ToString) -> Response {
    (status, Json(json!({"error": message.to_string()}))).into_response()
}

fn wav_payload(pcm: &[f32]) -> Result<Value, String> {
    let wav = crate::format::wav::encode_wav_pcm16_channels(pcm, 24_000, 1)?;
    Ok(
        json!({"data":base64::engine::general_purpose::STANDARD.encode(wav),"format":"wav","sample_rate":24000,"channels":1}),
    )
}

fn audio_event(pcm: &[f32]) -> Result<Event, String> {
    let bytes = super::speech_output::pcm16_bytes(pcm)?;
    Ok(Event::default().event("audio").data(
        json!({
            "audio":base64::engine::general_purpose::STANDARD.encode(bytes),
            "format":"pcm16","sample_rate":24000,"channels":1,
        })
        .to_string(),
    ))
}

fn generate(
    model: &Backend,
    request: &GenerationRequest,
    audio: &[Vec<f32>],
    sink: &mut dyn TokenSink,
    output_audio: bool,
    reference: Option<&[f32]>,
    stream: Option<&tokio::sync::mpsc::Sender<Result<Event, axum::Error>>>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Value, String> {
    if cancelled() {
        return Err("audio conversation cancelled".into());
    }
    struct CancellableSink<'a> {
        sink: &'a mut dyn TokenSink,
        cancelled: &'a dyn Fn() -> bool,
    }
    impl TokenSink for CancellableSink<'_> {
        fn push_text(&mut self, text: &str) -> Flow {
            if (self.cancelled)() {
                Flow::Stop
            } else {
                self.sink.push_text(text)
            }
        }
    }
    if output_audio {
        if let Some(voice) = model.omni_voice() {
            let images = request
                .images
                .iter()
                .map(|b| crate::app::media::decode_image_bytes(b))
                .collect::<Result<Vec<_>, _>>()?;
            let mut count = 0;
            let mut pcm = vec![];
            let reply = voice.reply(
                request,
                audio,
                &images,
                reference,
                sink,
                cancelled,
                &mut |chunk| {
                    count += chunk.len();
                    if let Some(tx) = stream {
                        tx.blocking_send(Ok(audio_event(chunk)?))
                            .map_err(|_| "speech cancelled")?;
                    } else {
                        pcm.extend_from_slice(chunk)
                    }
                    Ok(())
                },
            )?;
            let mut response = json!({"text":reply.text,"token_ids":reply.ids,"samples":count,"speech_tokens":reply.codes});
            if stream.is_none() {
                response["audio"] = wav_payload(&pcm)?
            }
            return Ok(response);
        }
        if let Some(voice) = model.edge_voice().map(Arc::as_ref) {
            let mut chunks = Vec::new();
            let mut count = 0;
            let mut sink = CancellableSink { sink, cancelled };
            let mut error = None;
            let result = voice.reply(request, audio, &mut sink, &mut |pcm, _| {
                if cancelled() {
                    return false;
                }
                count += pcm.len();
                if let Some(tx) = stream {
                    match audio_event(pcm) {
                        Ok(event) => tx.blocking_send(Ok(event)).is_ok(),
                        Err(e) => {
                            error = Some(e);
                            false
                        }
                    }
                } else {
                    chunks.extend_from_slice(pcm);
                    true
                }
            })?;
            if let Some(e) = error {
                return Err(e);
            }
            if cancelled() {
                return Err("audio conversation cancelled".into());
            }
            let mut response = json!({"text":result.text,"token_ids":result.token_ids,"samples":count,"speech_frames":count/1920});
            if stream.is_none() {
                response["audio"] = wav_payload(&chunks)?;
            }
            return Ok(response);
        }
    }
    let runtime = model
        .text_backend()
        .and_then(|text| text.runtime.as_ref())
        .ok_or("server has no audio conversation runtime")?;
    let result = {
        let mut runtime = runtime.lock().map_err(|e| e.to_string())?;
        let mut sink = CancellableSink { sink, cancelled };
        if !audio.is_empty() {
            runtime.generate_audio(request, audio, &mut sink)?
        } else if let Some(parser) =
            template_text::for_arch(runtime.arch()).and_then(|m| m.plain_text_parser())
        {
            let mut parsed = PlainTextSink::new(parser, &mut sink);
            let mut result = runtime.generate(request, &mut parsed)?;
            result.text = parsed.finish()?;
            result
        } else {
            runtime.generate(request, &mut sink)?
        }
    };
    if cancelled() {
        return Err("audio conversation cancelled".into());
    }
    let mut response = json!({"text": result.text, "token_ids": result.token_ids});
    if output_audio {
        let Backend::AudioChat(backend) = model else {
            return Err("audio output requires --tts-model and --tts-mmproj".into());
        };
        let mut encoding_error = None;
        let output = backend.speech.synthesize(
            &result.text,
            stream.is_some(),
            |chunk| {
                let Some(tx) = stream else {
                    return true;
                };
                match audio_event(chunk) {
                    Ok(event) => tx.blocking_send(Ok(event)).is_ok(),
                    Err(e) => {
                        encoding_error = Some(e);
                        false
                    }
                }
            },
            cancelled,
        )?;
        if let Some(error) = encoding_error {
            return Err(error);
        }
        response["speech_tokens"] = json!(output.speech_tokens.len());
        response["samples"] = json!(output.waveform.len());
        if stream.is_none() {
            response["audio"] = wav_payload(&output.waveform)?;
        }
    }
    Ok(response)
}

struct StreamSink(tokio::sync::mpsc::Sender<Result<Event, axum::Error>>);
impl TokenSink for StreamSink {
    fn push_text(&mut self, text: &str) -> Flow {
        if self
            .0
            .blocking_send(Ok(Event::default()
                .event("delta")
                .data(json!({"text": text}).to_string())))
            .is_ok()
        {
            Flow::Continue
        } else {
            Flow::Stop
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct JevRequest {
    audio: Option<String>,
    video: Option<String>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    context: String,
    questions: Vec<JevQuestion>,
    #[serde(default)]
    positive: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JevQuestion {
    text: String,
    options: Vec<String>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum GroupedMode {
    #[default]
    MultiSelect,
    BlockChoice,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GroupedJevRequest {
    audio: Option<String>,
    video: Option<String>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    context: String,
    questions: Vec<crate::app::jev::JevGroupedQuestionInput>,
    #[serde(default)]
    mode: GroupedMode,
}

const MAX_AUDIO_JEV_QUESTIONS: usize = 64;

fn validate_audio_capability(model: &Backend) -> Result<(), String> {
    let text = model.text_backend().ok_or("server has no text runtime")?;
    text.runtime
        .as_ref()
        .ok_or("server has no text runtime")?
        .lock()
        .map_err(|e| e.to_string())?
        .validate_audio_capability()
}

fn validate_attachments(audio: Option<&str>, video: Option<&str>) -> Result<(), String> {
    if audio.is_none() && video.is_none() {
        return Err("provide audio or video".into());
    }
    Ok(())
}

fn upload_bytes(encoded: &str, kind: &str) -> Result<Vec<u8>, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| format!("{kind} must be raw base64 encoded {kind}: {e}"))?;
    if bytes.is_empty() {
        return Err(format!("{kind} must be nonempty"));
    }
    Ok(bytes)
}

pub(super) fn reference(
    encoded: Option<&str>,
    voice: &crate::models::minicpmo::conversation::VoiceEngine,
) -> Result<Option<Vec<f32>>, String> {
    let Some(data) = encoded else { return Ok(None) };
    if voice.audio.is_none() || voice.speech.reference.is_none() {
        return Err(
            "Voice cloning requires --audio-mmproj and token2wav-gguf/reference.gguf".into(),
        );
    }
    crate::app::minicpmo::reference_base64(data).map(Some)
}

fn decode_audio(
    audio: Option<&str>,
    model: &Backend,
    max_samples: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let Some(audio) = audio else {
        return Ok(Vec::new());
    };
    validate_audio_capability(model)?;
    let bytes = upload_bytes(audio, "audio")?;
    Ok(vec![crate::app::media::decode_audio_bytes_bounded(
        &bytes,
        max_samples.min(16_000 * 600),
    )?])
}

fn decode_video(
    video: Option<&str>,
    text: &super::TextBackend,
) -> Result<Option<Arc<VideoInput>>, String> {
    let Some(video) = video else {
        return Ok(None);
    };
    if !text.supports_video() {
        return Err("video input requires --mmproj with the vision component".into());
    }
    let bytes = upload_bytes(video, "video")?;
    crate::app::media::video::decode_upload(
        &bytes,
        Profile::for_model(text.source.as_ref(), &text.arch),
    )
    .map(Arc::new)
    .map(Some)
}

fn decode_images(images: &[String]) -> Result<Vec<Vec<u8>>, String> {
    images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(image)
                .map_err(|e| format!("image {index} must be raw base64 encoded image data: {e}"))?;
            image::guess_format(&bytes)
                .map_err(|_| format!("image {index} has an unsupported format"))?;
            Ok(bytes)
        })
        .collect()
}

pub(super) fn score_media(
    model: &Backend,
    media: Media<'_>,
    context: &str,
    questions: &[crate::app::jev::JevQuestionInput],
    positive: Option<&str>,
) -> Result<Vec<crate::app::jev::JevResult>, (StatusCode, String)> {
    let invalid = |e: String| (StatusCode::BAD_REQUEST, e);
    let internal = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);
    let text = model
        .text_backend()
        .ok_or_else(|| internal("server has no text runtime".into()))?;
    let resolved;
    let template = if crate::models::template_text::supports_media(&text.arch) {
        text.compiled_chat_template.as_ref().as_ref()
    } else {
        resolved = text
            .chat_template
            .resolve(&|key| text.source.metadata(key).cloned())
            .map_err(internal)?;
        resolved.as_ref()
    }
    .ok_or_else(|| internal("candidate scoring requires a chat template".into()))?;
    let mut runtime = text
        .runtime
        .as_ref()
        .ok_or_else(|| internal("server has no text runtime".into()))?
        .lock()
        .map_err(|e| internal(e.to_string()))?;
    crate::app::audio_chat::validate_score(
        Profile::for_model(text.source.as_ref(), &text.arch),
        runtime.as_ref(),
        &text.tokenizer,
        template,
        media,
        context,
        questions,
        positive,
    )
    .map_err(invalid)?;
    crate::app::audio_chat::score(
        Profile::for_model(text.source.as_ref(), &text.arch),
        runtime.as_mut(),
        &text.tokenizer,
        template,
        media,
        context,
        questions,
        positive,
    )
    .map_err(internal)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_grouped_media(
    model: &Backend,
    media: Media<'_>,
    context: &str,
    questions: &[crate::app::jev::JevGroupedQuestionInput],
    mode: crate::app::jev::JevMode,
) -> Result<Vec<crate::app::jev::types::JevGroupedResult>, (StatusCode, String)> {
    let invalid = |e: String| (StatusCode::BAD_REQUEST, e);
    let internal = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);
    let text = model
        .text_backend()
        .ok_or_else(|| internal("server has no text runtime".into()))?;
    let template = text
        .compiled_chat_template
        .as_ref()
        .as_ref()
        .ok_or_else(|| internal("candidate scoring requires a chat template".into()))?;
    let mut runtime = text
        .runtime
        .as_ref()
        .ok_or_else(|| internal("server has no text runtime".into()))?
        .lock()
        .map_err(|e| internal(e.to_string()))?;
    crate::app::audio_chat::validate_grouped_score(
        Profile::for_model(text.source.as_ref(), &text.arch),
        runtime.as_ref(),
        &text.tokenizer,
        template,
        media,
        context,
        questions,
        mode,
    )
    .map_err(invalid)?;
    crate::app::audio_chat::score_grouped(
        Profile::for_model(text.source.as_ref(), &text.arch),
        text.source.clone(),
        runtime.as_mut(),
        &text.tokenizer,
        template,
        media,
        context,
        questions,
        mode,
    )
    .map_err(internal)
}

pub(super) async fn jev(
    State(state): State<AppState>,
    body: Result<Json<JevRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(e) => return error(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let result = super::compute_task(state.compute, move || -> Result<_, (StatusCode, String)> {
        fn invalid(message: impl ToString) -> (StatusCode, String) {
            (StatusCode::BAD_REQUEST, message.to_string())
        }
        let _permit = permit;
        if request.questions.len() > MAX_AUDIO_JEV_QUESTIONS {
            return Err(invalid(format!(
                "questions must contain at most {MAX_AUDIO_JEV_QUESTIONS} items"
            )));
        }
        let text = state
            .model
            .text_backend()
            .ok_or_else(|| invalid("server has no text runtime"))?;
        validate_attachments(request.audio.as_deref(), request.video.as_deref())
            .map_err(invalid)?;
        let questions = request
            .questions
            .into_iter()
            .map(|q| crate::app::jev::JevQuestionInput {
                text: q.text,
                options: q.options,
            })
            .collect::<Vec<_>>();
        crate::app::jev::prepare_jev_questions(&questions, request.positive.as_deref())
            .map_err(invalid)?;
        let audio = decode_audio(
            request.audio.as_deref(),
            state.model.as_ref(),
            text.context_length.saturating_mul(2560),
        )
        .map_err(invalid)?;
        let images = decode_images(&request.images).map_err(invalid)?;
        let video = decode_video(request.video.as_deref(), text).map_err(invalid)?;
        let results = score_media(
            state.model.as_ref(),
            Media {
                audio: &audio,
                images: &images,
                video: video.as_ref(),
            },
            &request.context,
            &questions,
            request.positive.as_deref(),
        )?;
        Ok(json!({"mode":"single","context":request.context,"results":results}))
    })
    .await;
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err((status, e))) => error(status, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

pub(super) async fn jev_grouped(
    State(state): State<AppState>,
    body: Result<Json<GroupedJevRequest>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(request)) => request,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(e) => return error(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let result = super::compute_task(state.compute, move || -> Result<_, (StatusCode, String)> {
        let _permit = permit;
        let invalid = |e| (StatusCode::BAD_REQUEST, e);
        let (mode, name) = match request.mode {
            GroupedMode::MultiSelect => (crate::app::JevMode::MultiSelect, "multi_select"),
            GroupedMode::BlockChoice => (crate::app::JevMode::BlockChoice, "block_choice"),
        };
        if request.questions.len() > MAX_AUDIO_JEV_QUESTIONS {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("questions must contain at most {MAX_AUDIO_JEV_QUESTIONS} items"),
            ));
        }
        let text = state
            .model
            .text_backend()
            .ok_or_else(|| invalid("server has no text runtime".into()))?;
        validate_attachments(request.audio.as_deref(), request.video.as_deref())
            .map_err(invalid)?;
        crate::app::jev::prepare_jev_grouped_questions(&request.questions, mode)
            .map_err(invalid)?;
        let audio = decode_audio(
            request.audio.as_deref(),
            state.model.as_ref(),
            text.context_length.saturating_mul(2560),
        )
        .map_err(invalid)?;
        let images = decode_images(&request.images).map_err(invalid)?;
        let video = decode_video(request.video.as_deref(), text).map_err(invalid)?;
        let results = score_grouped_media(
            state.model.as_ref(),
            Media {
                audio: &audio,
                images: &images,
                video: video.as_ref(),
            },
            &request.context,
            &request.questions,
            mode,
        )?;
        Ok(json!({"mode":name,"context":request.context,"results":results}))
    })
    .await;
    match result {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err((status, e))) => error(status, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// The error text for an audio output request the loaded backend cannot serve.
///
/// The Sophon path and every other text backend keep the wording they had
/// before EdgeInstant: the clients that match on that string keep working.
/// Only the EdgeInstant backend, which serves its own voice, gets its own
/// line.
fn audio_output_requires_message(is_edge_instant: bool) -> &'static str {
    if is_edge_instant {
        "audio output requires --edgeinstant-voice for EdgeInstant"
    } else {
        "audio output requires --tts-model and --tts-mmproj"
    }
}

pub(super) async fn handle(
    State(state): State<AppState>,
    body: Result<Json<Request>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(value)) => value,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let stream = request.stream;
    let output_audio = request.output_audio;
    let omni = state.model.omni_voice().cloned();
    if let Err(e) = request.validate(omni.is_some()) {
        return error(StatusCode::BAD_REQUEST, e);
    }
    if (request.reference_audio.is_some() || request.seed.is_some())
        && (!output_audio || omni.is_none())
    {
        return error(
            StatusCode::BAD_REQUEST,
            "reference_audio and seed require MiniCPM-o output_audio",
        );
    }
    if output_audio
        && omni.is_none()
        && !matches!(state.model.as_ref(), Backend::AudioChat(_))
        && state.model.edge_voice().is_none()
    {
        return error(
            StatusCode::BAD_REQUEST,
            audio_output_requires_message(matches!(state.model.as_ref(), Backend::EdgeInstant(_))),
        );
    }
    let permit = match state.generation_slot.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(e) => return error(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let model = Arc::clone(&state.model);
    let prepared = super::compute_task(state.compute, move || -> Result<_, String> {
        let text = model
            .text_backend()
            .ok_or("server is not running a text model")?;
        let runtime = text.runtime.as_ref().ok_or("server has no text runtime")?;
        let media_adapter = template_text::for_arch(&text.arch).filter(|m| m.supports_media());
        if request.enable_thinking.is_some() && media_adapter.is_none() {
            return Err(format!(
                "Architecture {} does not accept enable_thinking on this route",
                text.arch
            ));
        }
        let images = decode_images(&request.images)?;
        let video = decode_video(request.video.as_deref(), text)?;
        let profile = Profile::for_model(text.source.as_ref(), &text.arch);
        let mut generation = if let Some(adapter) = media_adapter {
            if request.audio.is_some() {
                return Err(format!(
                    "Architecture {} does not accept audio input",
                    text.arch
                ));
            }
            let template = text
                .compiled_chat_template
                .as_ref()
                .as_ref()
                .ok_or("media conversation requires a chat template")?;
            let ids = adapter.render_single(
                &text.tokenizer,
                template,
                None,
                &request.prompt,
                images.len(),
                video.is_some(),
                request.enable_thinking,
            )?;
            let mut generation = GenerationRequest::new(ids, request.max_tokens);
            generation.sampling.temperature = request.temperature;
            generation
        } else {
            let prompt = crate::app::audio_chat::user_prompt(
                profile,
                &request.prompt,
                usize::from(request.audio.is_some()),
                images.len(),
                video.as_deref(),
            )?;
            crate::app::audio_chat::request(
                text.source.as_ref(),
                &text.tokenizer,
                &text.chat_template,
                &prompt,
                Some(false),
                request.max_tokens,
                request.temperature,
            )?
        };
        if let Some(top_k) = text.ranked_sampling.top_k {
            generation.sampling.top_k = top_k;
        }
        generation.images = images;
        generation.video = video;
        generation.sampling.seed = request.seed;
        let mut audio = if request.audio.is_none() {
            Vec::new()
        } else {
            let prompt_len = if let Some(video) = generation
                .video
                .as_deref()
                .filter(|_| profile == Profile::Sophon)
            {
                crate::models::sophon_realtime::video::expand_ids(
                    &text.tokenizer,
                    &generation.token_ids,
                    video,
                )?
                .len()
            } else {
                generation.token_ids.len()
            };
            let available = text
                .context_length
                .checked_sub(prompt_len.saturating_sub(1))
                .and_then(|n| n.checked_sub(request.max_tokens))
                .filter(|&n| n > 0)
                .ok_or("audio prompt plus output budget exceeds context")?;
            // Each 2560 waveform samples consumes at least one audio token.
            let max_samples = available
                .checked_mul(2560)
                .ok_or("audio sample budget overflow")?
                .min(16_000 * 600);
            decode_audio(request.audio.as_deref(), model.as_ref(), max_samples)?
        };
        let reference = if let Some(voice) = omni.filter(|_| output_audio) {
            let pcm = reference(request.reference_audio.as_deref(), &voice)?;
            voice.prepare_reply(&mut generation, &mut audio, pcm.as_deref())?;
            pcm
        } else {
            None
        };
        let runtime = runtime.lock().map_err(|e| e.to_string())?;
        if !audio.is_empty() {
            runtime.validate_audio_request(&generation, &audio)?;
        } else if generation.video.is_some() {
            runtime.validate_video_generation(&generation)?;
        } else {
            runtime.validate_request(
                &generation.token_ids,
                &generation.images,
                request.max_tokens,
            )?;
        }
        Ok((generation, audio, reference, permit))
    })
    .await;
    let (request, audio, reference, permit) = match prepared {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, e),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    if !stream {
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut cancellation_guard = super::api::CancellationGuard::new(cancelled.clone());
        let result = super::compute_task(state.compute, move || {
            let _permit = permit;
            generate(
                state.model.as_ref(),
                &request,
                &audio,
                &mut CollectSink::default(),
                output_audio,
                reference.as_deref(),
                None,
                &|| cancelled.load(Ordering::Relaxed),
            )
        })
        .await;
        cancellation_guard.disarm();
        return match result {
            Ok(Ok(value)) => Json(value).into_response(),
            Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    tokio::spawn(async move {
        let result_tx = tx.clone();
        let result = super::compute_task(state.compute, move || {
            let _permit = permit;
            generate(
                state.model.as_ref(),
                &request,
                &audio,
                &mut StreamSink(tx.clone()),
                output_audio,
                reference.as_deref(),
                Some(&tx),
                &|| tx.is_closed(),
            )
        })
        .await;
        let (event, value) = match result {
            Ok(Ok(value)) => ("done", value),
            Ok(Err(e)) => ("error", json!({"error": e})),
            Err(e) => ("error", json!({"error": e.to_string()})),
        };
        let _ = result_tx
            .send(Ok(Event::default().event(event).data(value.to_string())))
            .await;
    });
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_audio_output_error_keeps_the_sophon_wording_for_the_other_backends() {
        assert_eq!(
            audio_output_requires_message(false),
            "audio output requires --tts-model and --tts-mmproj"
        );
        assert_eq!(
            audio_output_requires_message(true),
            "audio output requires --edgeinstant-voice for EdgeInstant"
        );
    }

    #[test]
    fn video_and_audio_share_the_same_request() {
        let request = serde_json::from_value::<Request>(json!({
            "audio": "YQ==",
            "video": "Yg==",
        }));
        assert!(
            request.is_ok(),
            "audio chat should accept a video attachment"
        );
    }

    #[test]
    fn mixed_media_deserializes_and_decodes_image_uploads() {
        let png = super::super::api::fixtures::synthetic_png();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&png);
        let request: Request = serde_json::from_value(json!({
            "audio": "YQ==",
            "images": [encoded],
        }))
        .unwrap();
        assert_eq!(decode_images(&request.images).unwrap(), [png]);
        assert!(decode_images(&["a.png".into()]).is_err());
        assert!(decode_images(&["YWJj".into()]).is_err());
    }

    #[test]
    fn only_a_spoken_reply_can_use_a_standalone_prompt() {
        let mut req: Request =
            serde_json::from_value(json!({"prompt":"Hello","output_audio":true})).unwrap();
        assert!(req.validate(true).is_ok());
        assert!(req.validate(false).is_err());
        req.output_audio = false;
        assert!(req.validate(true).is_err());
        req.output_audio = true;
        req.prompt.clear();
        assert!(req.validate(true).is_err());
        req.images.push("a".into());
        assert!(req.validate(true).is_ok());
    }

    #[test]
    fn validates_budget_and_rejects_file_or_url_inputs() {
        for value in [
            json!({}),
            json!({"audio":"YQ==", "max_tokens":0}),
            json!({"audio":"YQ==", "temperature":3}),
        ] {
            assert!(serde_json::from_value::<Request>(value)
                .unwrap()
                .validate(false)
                .is_err());
        }
        for invalid in ["", "file:///tmp/a.wav", "https://example.com/a.wav"] {
            assert!(upload_bytes(invalid, "audio").is_err());
            assert!(upload_bytes(invalid, "video").is_err());
        }
        assert_eq!(upload_bytes("YQ==", "audio").unwrap(), b"a");
        assert!(
            serde_json::from_value::<Request>(json!({"audio":"YQ==", "file":"/tmp/a.wav"}))
                .is_err()
        );
    }
}
