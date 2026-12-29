use super::{audio_chat::AudioChatBackend, AppState, Backend};
use crate::models::sophon_realtime::duplex::{
    score_turn, HistoryTurn, Language, StreamingVad, TurnAudio, TurnProbabilities, TurnPrompt,
    VadConfig, INPUT_RATE, MAX_TURN_SAMPLES,
};
use crate::models::sophon_realtime::SileroVadModel;
use crate::ops::generation_runtime::{Flow, TextRuntime, TokenSink};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    io::Cursor,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc as prefix_channel, Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, Mutex, OwnedSemaphorePermit};

mod transport;
pub(super) use transport::handle;

const OUTPUT_RATE: usize = 24_000;
const BACKCHANNEL_WINDOW: Duration = Duration::from_secs(4);
const BACKCHANNEL_FALLBACK_GRACE: Duration = Duration::from_secs(2);
const MERGE_WINDOW: Duration = Duration::from_secs(2);

pub(super) struct RealtimeBackend {
    vad: Arc<SileroVadModel>,
    sessions: Arc<transport::Sessions>,
    scorer: Arc<Mutex<Box<dyn TextRuntime>>>,
}

impl RealtimeBackend {
    pub(super) fn load(path: &Path, text: &super::TextBackend) -> Result<Self, String> {
        if text.compiled_chat_template.as_ref().is_none() {
            return Err("--realtime-vad requires --jinja and a compatible chat template".into());
        }
        let scorer = {
            let runtime = text
                .runtime
                .as_ref()
                .ok_or("realtime requires a Thinker runtime")?
                .lock()
                .map_err(|error| error.to_string())?;
            runtime.validate_audio_capability()?;
            runtime
                .fork_audio_scorer()
                .ok_or("realtime requires independent Thinker audio scoring state")?
        };
        let source = crate::GGUFLoader::from_file(path).map_err(|error| error.to_string())?;
        let vad = Arc::new(SileroVadModel::from_source(&source)?);
        Ok(Self {
            vad,
            sessions: Arc::new(transport::Sessions::new()),
            scorer: Arc::new(Mutex::new(scorer)),
        })
    }
}

#[derive(Clone, Copy, Default)]
enum Pcm {
    #[default]
    S16,
    F32,
}

impl Pcm {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "pcm16" | "pcm_s16le" | "s16le" => Ok(Self::S16),
            "pcm_f32le" => Ok(Self::F32),
            _ => Err("realtime input requires pcm16 or pcm_f32le".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::S16 => "pcm16",
            Self::F32 => "pcm_f32le",
        }
    }

    fn decode(self, audio: &str) -> Result<Vec<f32>, String> {
        let bytes = STANDARD
            .decode(audio)
            .map_err(|_| "input audio must be base64 PCM")?;
        let width = match self {
            Self::S16 => 2,
            Self::F32 => 4,
        };
        if bytes.is_empty() || bytes.len() % width != 0 || bytes.len() > INPUT_RATE * width {
            return Err("append requires 1..=16000 complete mono PCM samples".into());
        }
        let samples: Vec<_> = bytes
            .chunks_exact(width)
            .map(|sample| match self {
                Self::S16 => f32::from(i16::from_le_bytes(sample.try_into().unwrap())) / 32768.0,
                Self::F32 => f32::from_le_bytes(sample.try_into().unwrap()),
            })
            .collect();
        if samples.iter().any(|sample| !(-1.0..=1.0).contains(sample)) {
            return Err("input PCM samples must be finite and in [-1,1]".into());
        }
        Ok(samples)
    }
}

#[derive(Clone)]
struct Settings {
    language: Language,
    instructions: Option<String>,
    voice: Option<String>,
    input: Pcm,
    max_tokens: usize,
    temperature: f32,
    vad: Option<VadConfig>,
    auto_response: bool,
    interrupt_on_speech: bool,
    commit_on_done: bool,
    fallback_ms: usize,
    backchannel_window: Duration,
    merge_window: Duration,
    speculative_pause_ms: usize,
    speculative_min_speech_ms: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            language: Language::Chinese,
            instructions: None,
            voice: None,
            input: Pcm::S16,
            max_tokens: 120,
            temperature: 0.0,
            vad: Some(VadConfig::default()),
            auto_response: true,
            interrupt_on_speech: true,
            commit_on_done: true,
            fallback_ms: 2000,
            backchannel_window: env_duration("SOPHON_BC_WINDOW", BACKCHANNEL_WINDOW),
            merge_window: env_duration("SOPHON_MERGE_WINDOW", MERGE_WINDOW),
            speculative_pause_ms: env_millis("SOPHON_SPEC_AT", 50),
            speculative_min_speech_ms: env_millis("SOPHON_SPEC_MIN_SPEECH", 300),
        }
    }
}

fn env_duration(name: &str, default: Duration) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .unwrap_or(default)
}

fn env_millis(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite())
        .map_or(default, |seconds| (seconds * 1000.0).ceil() as usize)
}

#[derive(Deserialize)]
struct ServerVad {
    #[serde(rename = "type")]
    kind: String,
    threshold: Option<f32>,
    prefix_padding_ms: Option<usize>,
    silence_duration_ms: Option<usize>,
    create_response: Option<bool>,
    interrupt_response: Option<bool>,
}

#[derive(Default, Deserialize)]
struct ExtraSettings {
    language: Option<String>,
    turn_fallback_s: Option<f32>,
    auto_response: Option<bool>,
}

#[derive(Deserialize)]
struct SettingsUpdate {
    model: Option<String>,
    instructions: Option<String>,
    voice: Option<String>,
    input_audio_format: Option<String>,
    output_audio_format: Option<String>,
    #[serde(alias = "max_tokens")]
    max_output_tokens: Option<Value>,
    temperature: Option<f32>,
    #[serde(alias = "modalities")]
    output_modalities: Option<Vec<String>>,
    overlap_policy: Option<String>,
    playback_commit_policy: Option<String>,
    extra_body: Option<ExtraSettings>,
}

impl Settings {
    fn update(&mut self, value: &Value, model: &str) -> Result<(), String> {
        let update: SettingsUpdate = serde_json::from_value(value.clone())
            .map_err(|error| format!("invalid session options: {error}"))?;
        if update.model.is_some_and(|requested| requested != model) {
            return Err("unknown realtime model".into());
        }
        if let Some(instructions) = update.instructions {
            if instructions.len() > 16_384 {
                return Err("instructions exceed 16384 bytes".into());
            }
            self.instructions = Some(instructions);
        }
        if let Some(voice) = update.voice {
            self.voice = Some(voice);
        }
        if let Some(format) = update.input_audio_format {
            self.input = Pcm::parse(&format)?;
        }
        if update
            .output_audio_format
            .as_deref()
            .is_some_and(|format| format != "pcm16")
        {
            return Err("realtime output requires 24 kHz pcm16".into());
        }
        if let Some(input) = value.pointer("/audio/input/format") {
            if input.get("type").and_then(Value::as_str) != Some("audio/pcm")
                || input.get("rate").and_then(Value::as_u64) != Some(INPUT_RATE as u64)
            {
                return Err("realtime input requires 16 kHz audio/pcm".into());
            }
            self.input = Pcm::S16;
        }
        if let Some(output) = value.pointer("/audio/output/format") {
            if output.get("type").and_then(Value::as_str) != Some("audio/pcm")
                || output.get("rate").and_then(Value::as_u64) != Some(OUTPUT_RATE as u64)
            {
                return Err("realtime output requires 24 kHz audio/pcm".into());
            }
        }
        if update.output_modalities.is_some_and(|values| {
            !values.iter().any(|mode| mode == "audio")
                || values.iter().any(|mode| mode != "audio" && mode != "text")
        }) {
            return Err("Sophon realtime requires audio output".into());
        }
        if let Some(tokens) = update.max_output_tokens {
            self.max_tokens = tokens
                .as_u64()
                .filter(|tokens| (1..=120).contains(tokens))
                .map(|tokens| tokens as usize)
                .or_else(|| (tokens.as_str() == Some("inf")).then_some(120))
                .ok_or("max_output_tokens must be 1..=120 or \"inf\"")?;
        }
        if let Some(temperature) = update.temperature {
            if !(0.0..=2.0).contains(&temperature) {
                return Err("temperature must be finite and in [0,2]".into());
            }
            self.temperature = temperature;
        }
        if let Some(config) = value
            .pointer("/audio/input/turn_detection")
            .or_else(|| value.get("turn_detection"))
        {
            self.vad = if config.is_null() {
                None
            } else {
                let update: ServerVad = serde_json::from_value(config.clone())
                    .map_err(|error| format!("invalid turn_detection: {error}"))?;
                let mut config = VadConfig::default();
                config.threshold = update.threshold.unwrap_or(config.threshold);
                config.prefix_padding_ms =
                    update.prefix_padding_ms.unwrap_or(config.prefix_padding_ms);
                config.silence_duration_ms = update
                    .silence_duration_ms
                    .unwrap_or(config.silence_duration_ms);
                if update.kind != "server_vad"
                    || !(0.0..=1.0).contains(&config.threshold)
                    || config.prefix_padding_ms > 2000
                    || config.silence_duration_ms > 5000
                {
                    return Err("invalid server_vad threshold or timing".into());
                }
                self.auto_response = update.create_response.unwrap_or(self.auto_response);
                self.interrupt_on_speech = update
                    .interrupt_response
                    .unwrap_or(self.interrupt_on_speech);
                Some(config)
            };
        }
        if let Some(policy) = update.overlap_policy.as_deref() {
            self.interrupt_on_speech = match policy {
                "barge_in_on_speech" => true,
                "listen_only" => false,
                _ => return Err("overlap_policy must be barge_in_on_speech or listen_only".into()),
            };
        }
        if let Some(policy) = update.playback_commit_policy.as_deref() {
            self.commit_on_done = match policy {
                "commit_all_on_done" => true,
                "ack_only" => false,
                _ => return Err("invalid playback_commit_policy".into()),
            };
        }
        if let Some(extra) = update.extra_body {
            if let Some(language) = extra.language.as_deref() {
                self.language = match language.split(|c| c == '-' || c == '_').next() {
                    Some("zh") => Language::Chinese,
                    Some("en") => Language::English,
                    _ => return Err("Sophon realtime language must be zh or en".into()),
                };
            }
            if let Some(seconds) = extra.turn_fallback_s {
                if !(0.2..=10.0).contains(&seconds) {
                    return Err("turn_fallback_s must be in [0.2,10]".into());
                }
                self.fallback_ms = (seconds * 1000.0).round() as usize;
            }
            self.auto_response = extra.auto_response.unwrap_or(self.auto_response);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum ClientEvent {
    #[serde(rename = "session.update")]
    Configure { session: Value },
    #[serde(rename = "session.heartbeat")]
    Heartbeat,
    #[serde(rename = "session.event_ack")]
    EventAck { server_event_seq: Option<u64> },
    #[serde(rename = "session.close", alias = "close_session", alias = "close")]
    Close,
    #[serde(rename = "input_audio_buffer.append")]
    Append {
        #[serde(default)]
        audio: String,
        #[serde(alias = "input_audio_format")]
        format: Option<String>,
        sample_rate_hz: Option<usize>,
        #[serde(default)]
        video_frames: Vec<String>,
    },
    #[serde(rename = "input_audio_buffer.commit", alias = "input.commit")]
    Commit {
        response_create: Option<bool>,
        is_speech: Option<bool>,
    },
    #[serde(rename = "input_audio_buffer.clear")]
    ClearInput,
    #[serde(rename = "input.cancel")]
    CancelInput,
    #[serde(rename = "response.create")]
    CreateResponse,
    #[serde(rename = "response.cancel")]
    Cancel { response_id: Option<String> },
    #[serde(rename = "barge_in")]
    BargeIn,
    #[serde(rename = "turn.signal")]
    TurnSignal { event: String },
    #[serde(rename = "output_audio_buffer.clear")]
    ClearOutput,
    #[serde(rename = "playback.ack", alias = "audio.playback_ack")]
    PlaybackAck {
        response_id: Option<String>,
        item_id: Option<String>,
        played_ms: usize,
        committed_ms: Option<usize>,
        #[serde(default)]
        truncate: bool,
    },
    #[serde(rename = "conversation.item.truncate")]
    Truncate {
        item_id: String,
        content_index: usize,
        audio_end_ms: usize,
    },
}

fn camera_frame(encoded: &str) -> Result<Vec<u8>, String> {
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| "invalid camera image base64")?;
    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("read camera image: {e}"))?;
    if !matches!(
        reader.format(),
        Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)
    ) {
        return Err("camera frame must be PNG or JPEG".into());
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(64 << 20);
    reader.limits(limits);
    let image = reader
        .decode()
        .map_err(|e| format!("decode camera image: {e}"))?;
    let mut output = Cursor::new(Vec::new());
    image
        .thumbnail(448, 448)
        .write_to(&mut output, image::ImageFormat::Png)
        .map_err(|e| format!("resize camera image: {e}"))?;
    Ok(output.into_inner())
}

#[derive(Default)]
struct Playback {
    language: Language,
    text: String,
    transcript: String,
    audio: Vec<f32>,
    first_send: Option<Instant>,
    sent: usize,
    played: Option<usize>,
    acknowledged: Option<usize>,
    committed: usize,
    cutoff: Option<usize>,
    commit_on_done: bool,
    interrupted: bool,
    done: bool,
    synthesis_complete: bool,
}

impl Playback {
    fn is_playing(&self) -> bool {
        !self.audio.is_empty() && !self.interrupted && self.played_now() < self.sent
    }

    fn ledger(&self) -> Value {
        json!({
            "generated_ms": self.sent / 24,
            "sent_ms": self.sent / 24,
            "played_ms": self.played.unwrap_or(0) / 24,
            "committed_ms": self.committed / 24,
        })
    }

    fn truncate(&mut self, samples: usize) {
        self.cutoff = Some(samples);
        self.committed = self.committed.min(samples);
        self.audio.truncate(samples);
    }

    fn acknowledge(
        &mut self,
        played: usize,
        committed: usize,
        truncate: bool,
    ) -> Result<(), String> {
        if committed > played
            || played > self.cutoff.unwrap_or(self.sent)
            || self
                .played
                .is_some_and(|current| played < current && !truncate)
        {
            return Err("playback acknowledgement is outside the sent audio timeline".into());
        }
        self.played = Some(played);
        let committed = if truncate {
            committed
        } else {
            self.acknowledged.unwrap_or(0).max(committed)
        };
        self.acknowledged = Some(committed);
        if truncate || self.interrupted || !self.commit_on_done || !self.done {
            self.committed = committed;
        }
        if truncate {
            self.truncate(played);
        }
        Ok(())
    }

    fn interrupt(&mut self) {
        let heard = self.acknowledged.unwrap_or_else(|| {
            if self.commit_on_done {
                self.played_now()
            } else {
                0
            }
        });
        self.committed = heard.min(self.cutoff.unwrap_or(self.sent));
        self.interrupted = true;
    }

    fn heard_text(&self) -> String {
        if self.sent == 0 || self.committed == 0 {
            return String::new();
        }
        let characters = self.text.chars().count();
        let count = if self.synthesis_complete {
            characters * self.committed / self.sent
        } else {
            // shortcut: estimate from speaking rate until the Talker provides audio/text alignment.
            let per_second = match self.language {
                Language::Chinese => 6,
                Language::English => 12,
            };
            characters.min(self.committed * per_second / OUTPUT_RATE)
        };
        let mut text: String = self.text.chars().take(count).collect();
        if text.ends_with(|c: char| c.is_ascii_alphanumeric())
            && self.text[text.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
        {
            text.truncate(text.rfind(' ').map_or(0, |boundary| boundary + 1));
        }
        text
    }

    fn played_now(&self) -> usize {
        self.played
            .unwrap_or_else(|| {
                self.first_send.map_or(0, |start| {
                    let time = start.elapsed().saturating_sub(Duration::from_millis(250));
                    (time.as_secs_f64() * OUTPUT_RATE as f64) as usize
                })
            })
            .min(self.sent)
    }
}

struct Turn {
    number: u64,
    audio: Option<Arc<Vec<f32>>>,
    image: Option<Arc<Vec<u8>>>,
    playback: Option<Playback>,
    continuation: Option<Continuation>,
}

#[derive(Clone)]
struct Continuation {
    from: u64,
    prefix: String,
}

impl Turn {
    fn awaiting_reply(&self) -> bool {
        self.audio.is_some() && self.playback.is_none()
    }

    fn heard_text(&self) -> String {
        let mut text = self
            .continuation
            .as_ref()
            .map(|continuation| continuation.prefix.clone())
            .unwrap_or_default();
        if let Some(playback) = &self.playback {
            text.push_str(&playback.heard_text());
        }
        text
    }

    fn continuation(&self) -> Option<Continuation> {
        let prefix = self.heard_text();
        let heard_audio = self
            .playback
            .as_ref()
            .is_some_and(|playback| playback.committed > 0);
        (heard_audio || !prefix.trim().is_empty()).then_some(Continuation {
            from: self.number,
            prefix,
        })
    }

    fn model_history(&self) -> Option<HistoryTurn> {
        let user = self.audio.clone()?;
        let assistant_audio = if self.continuation.is_none() {
            self.playback.as_ref().and_then(|playback| {
                let heard = playback.audio.get(..playback.committed)?;
                (heard.len() > OUTPUT_RATE / 10).then(|| resample_history(heard))
            })
        } else {
            None
        };
        Some(HistoryTurn {
            user,
            assistant_audio,
            spoken: self.heard_text(),
        })
    }
}

struct InferenceJob {
    number: u64,
    cancelled: Arc<AtomicBool>,
}

impl Drop for InferenceJob {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

struct Draft {
    job: InferenceJob,
    revision: u64,
    image: Option<Arc<Vec<u8>>>,
    updates: Vec<ReplyUpdate>,
}

impl Draft {
    fn hold(&mut self, update: ReplyUpdate) {
        if matches!(update, ReplyUpdate::Done(Err(_))) {
            self.updates.clear();
        } else if matches!(update, ReplyUpdate::Text(_))
            && matches!(self.updates.last(), Some(ReplyUpdate::Text(_)))
        {
            self.updates.pop();
        }
        self.updates.push(update);
    }

    fn usable(&self) -> bool {
        !matches!(self.updates.last(), Some(ReplyUpdate::Done(Err(_))))
    }
}

struct Session {
    id: String,
    settings: Settings,
    vad: StreamingVad,
    audio: TurnAudio,
    manual: Vec<f32>,
    camera: Option<(Arc<Vec<u8>>, Instant)>,
    samples: usize,
    epoch: u64,
    turn: u64,
    history: VecDeque<Turn>,
    queued: Option<u64>,
    reply: Option<InferenceJob>,
    draft: Option<Draft>,
    check: Option<InferenceJob>,
    interrupted: Option<(u64, Instant)>,
    automatic_reply: Option<(u64, Instant)>,
}

impl Session {
    fn new(vad: Arc<SileroVadModel>) -> Self {
        Self {
            id: format!("duplex-{:032x}", rand::random::<u128>()),
            settings: Settings::default(),
            vad: StreamingVad::new(vad.new_session()),
            audio: TurnAudio::default(),
            manual: Vec::new(),
            camera: None,
            samples: 0,
            epoch: 0,
            turn: 0,
            history: VecDeque::new(),
            queued: None,
            reply: None,
            draft: None,
            check: None,
            interrupted: None,
            automatic_reply: None,
        }
    }

    fn user_id(&self, turn: u64) -> String {
        format!("item_{}_user_{turn}", self.id)
    }

    fn response_id(&self, turn: u64) -> String {
        format!("resp_{}_{turn}", self.id)
    }

    fn assistant_id(&self, turn: u64) -> String {
        format!("item_{}", self.response_id(turn))
    }

    fn describe(&self, state: &AppState) -> Value {
        json!({
            "object": "realtime.session", "type": "realtime", "id": self.id,
            "model": state.model_name, "state": "open", "epoch": self.epoch, "turn_id": self.turn,
            "active_response_id": self.reply.as_ref()
                .filter(|job| !job.cancelled.load(Ordering::Relaxed))
                .map(|job| self.response_id(job.number)),
            "modalities": ["audio", "text"], "input_audio_format": self.settings.input.name(),
            "voice": self.settings.voice.as_deref().or_else(|| match state.model.as_ref() {
                Backend::AudioChat(backend) => Some(backend.speech.default_voice()),
                _ => None,
            }),
            "output_audio_format": "pcm16", "temperature": self.settings.temperature,
            "extra_body": {"language":self.settings.language.name()},
            "max_output_tokens": self.settings.max_tokens, "input_audio_sample_rate_hz": INPUT_RATE,
            "overlap_policy": if self.settings.interrupt_on_speech { "barge_in_on_speech" } else { "listen_only" },
            "capabilities": {
                "implementation_level": "model_native_duplex",
                "supports_barge_in": true, "supports_input_append": true,
                "supports_independent_io_streams": true, "supports_audio_truncate": true,
                "supports_model_native_turn_policy": true, "supports_session_resume": true,
                "supports_session_lease": true,
                "supports_image_input": supports_camera(state),
                "chunk_period_ms": 100,
            },
        })
    }

    fn handle(&mut self, event: ClientEvent, state: &AppState) -> Result<Vec<Value>, String> {
        let mut events = Vec::new();
        match event {
            ClientEvent::Configure { session } => {
                let mut updated = self.settings.clone();
                updated.update(&session, &state.model_name)?;
                if updated.voice.as_ref().is_some_and(|voice| {
                    !matches!(state.model.as_ref(), Backend::AudioChat(backend) if backend.speech.supports_voice(voice))
                }) {
                    return Err("unknown packaged Sophon voice".into());
                }
                if updated.vad.is_some() != self.settings.vad.is_some() {
                    if !self.audio.utterance.is_empty() || !self.manual.is_empty() {
                        return Err(
                            "commit or clear the input before changing turn_detection".into()
                        );
                    }
                    self.clear_input();
                }
                if self.check.take().is_some() {
                    self.audio.invalidate_check();
                }
                self.discard_draft();
                self.settings = updated;
                events.push(json!({"type":"session.updated","session":self.describe(state)}));
            }
            ClientEvent::Heartbeat => events.push(json!({"type":"session.heartbeat_ack"})),
            ClientEvent::Close => {
                events.push(json!({"type":"session.closed","reason":"client_close"}))
            }
            ClientEvent::EventAck { .. } => {}
            ClientEvent::Append {
                audio,
                format,
                sample_rate_hz,
                video_frames,
            } => {
                if sample_rate_hz.is_some_and(|rate| rate != INPUT_RATE) {
                    return Err("realtime input requires 16 kHz audio".into());
                }
                // The released Sophon adapter consumes one frame per append.
                let frame = if let Some(frame) = video_frames.iter().find(|frame| !frame.is_empty())
                {
                    if !supports_camera(state) {
                        return Err("camera input requires the vision projector".into());
                    }
                    Some(camera_frame(frame)?)
                } else {
                    None
                };
                let format = format
                    .as_deref()
                    .map(Pcm::parse)
                    .transpose()?
                    .unwrap_or(self.settings.input);
                let samples = if audio.is_empty() && frame.is_some() {
                    Vec::new()
                } else {
                    format.decode(&audio)?
                };
                if let Some(config) = self.settings.vad {
                    let speech_started = self.audio.append(&samples)?;
                    self.discard_stale_draft();
                    if self
                        .check
                        .as_ref()
                        .is_some_and(|job| !self.audio.check_is_current(job.number))
                    {
                        self.check.take();
                    }
                    let vad = self.vad.append(&samples, config)?;
                    let item = self.user_id(self.turn + 1);
                    if let Some(ms) = vad.start_ms {
                        events.push(json!({"type":"input_audio_buffer.speech_started","audio_start_ms":ms,"item_id":item}));
                        let overlap_index = events.len();
                        if self.settings.interrupt_on_speech
                            && self.interrupt("barge_in", &mut events)
                        {
                            events.insert(overlap_index, json!({"type":"overlap.decision","policy":"barge_in_on_speech","action":"barge_in","reason":"server_vad_utterance_active"}));
                        }
                    }
                    if let Some(ms) = vad.end_ms {
                        events.push(json!({"type":"input_audio_buffer.speech_stopped","audio_end_ms":ms,"item_id":item}));
                    }
                    if speech_started && self.settings.interrupt_on_speech {
                        self.merge_premature_reply(&mut events);
                    }
                } else {
                    if self.manual.len() + samples.len() > MAX_TURN_SAMPLES {
                        return Err("input audio exceeds the 60-second turn limit".into());
                    }
                    self.manual.extend_from_slice(&samples);
                }
                self.samples += samples.len();
                if let Some(frame) = frame {
                    self.discard_draft();
                    self.camera = Some((Arc::new(frame), Instant::now()));
                }
            }
            ClientEvent::Commit {
                response_create,
                is_speech,
            } => {
                if is_speech == Some(false) {
                    self.clear_input();
                    events.push(
                        json!({"type":"response.listen","metadata":{"reason":"client_silence"}}),
                    );
                } else {
                    self.commit(response_create.unwrap_or(true), None, &mut events)?;
                }
            }
            ClientEvent::CancelInput | ClientEvent::ClearInput => {
                if matches!(event, ClientEvent::CancelInput) {
                    self.epoch += 1;
                }
                self.clear_input();
                events.push(json!({"type":"input_audio_buffer.cleared"}));
            }
            ClientEvent::CreateResponse => {
                let turn = self
                    .history
                    .back()
                    .filter(|turn| turn.awaiting_reply())
                    .ok_or("response.create requires committed input without a reply")?;
                self.queued = Some(turn.number);
            }
            ClientEvent::Cancel { response_id } => {
                let running = self
                    .reply
                    .as_ref()
                    .filter(|job| !job.cancelled.load(Ordering::Relaxed));
                if !running.is_some_and(|job| {
                    response_id
                        .as_ref()
                        .is_none_or(|id| *id == self.response_id(job.number))
                }) {
                    return Err("response.cancel does not refer to the active response".into());
                }
                self.interrupt("client_cancelled", &mut events);
            }
            ClientEvent::BargeIn => {
                self.interrupt("barge_in", &mut events);
            }
            ClientEvent::TurnSignal { event } => {
                if event != "barge_in" {
                    return Err("turn.signal requires event=barge_in".into());
                }
                self.interrupt("barge_in", &mut events);
            }
            ClientEvent::ClearOutput => {
                if !self.interrupt("output_audio_buffer_cleared", &mut events) {
                    self.epoch += 1;
                }
                events.push(json!({"type":"output_audio_buffer.cleared"}));
            }
            ClientEvent::PlaybackAck {
                response_id,
                item_id,
                played_ms,
                committed_ms,
                truncate,
            } => {
                let number = self.playback_number(response_id.as_deref(), item_id.as_deref())?;
                let playback = self.playback_mut(number).ok_or("unknown playback item")?;
                let played = played_ms
                    .checked_mul(24)
                    .ok_or("playback timestamp overflow")?;
                let committed = committed_ms
                    .unwrap_or(played_ms)
                    .checked_mul(24)
                    .ok_or("playback timestamp overflow")?;
                let previous_commit = playback.committed;
                playback.acknowledge(played, committed, truncate)?;
                let history_changed = previous_commit != playback.committed;
                let ledger = playback.ledger();
                if truncate || history_changed {
                    self.discard_draft();
                }
                if truncate && self.is_active(number) {
                    self.interrupt("audio_truncated", &mut events);
                }
                events.push(json!({"type":"playback.acknowledged","event":{
                    "response_id":self.response_id(number),"item_id":self.assistant_id(number),
                    "played_ms":played_ms, "committed_ms":ledger["committed_ms"],"truncate":truncate,"playback":ledger
                }}));
            }
            ClientEvent::Truncate {
                item_id,
                content_index,
                audio_end_ms,
            } => {
                let number = self.playback_number(None, Some(&item_id))?;
                let samples = audio_end_ms
                    .checked_mul(24)
                    .ok_or("playback timestamp overflow")?;
                let playback = self.playback_mut(number).ok_or("unknown playback item")?;
                if content_index != 0 || samples > playback.cutoff.unwrap_or(playback.sent) {
                    return Err("invalid assistant audio truncation range".into());
                }
                playback.played = Some(samples);
                playback.acknowledged = Some(samples);
                playback.committed = samples;
                playback.truncate(samples);
                self.discard_draft();
                if self.is_active(number) {
                    self.interrupt("audio_truncated", &mut events);
                }
                events.push(
                    json!({"type":"conversation.item.truncated","item_id":item_id,
                    "content_index":content_index,"audio_end_ms":audio_end_ms}),
                );
            }
        }
        Ok(events)
    }

    fn clear_input(&mut self) {
        self.check.take();
        self.discard_draft();
        self.audio.clear();
        self.manual.clear();
        self.interrupted = None;
        self.vad.reset(self.samples / 16);
    }

    fn recent_camera(&self) -> Option<Arc<Vec<u8>>> {
        self.camera
            .as_ref()
            .filter(|(_, time)| time.elapsed() < Duration::from_secs(3))
            .map(|(frame, _)| frame.clone())
    }

    fn commit(
        &mut self,
        create: bool,
        resume: Option<u64>,
        events: &mut Vec<Value>,
    ) -> Result<(), String> {
        if self.queued.is_some() || self.history.back().is_some_and(Turn::awaiting_reply) {
            return Err("a committed turn is waiting for its response".into());
        }
        if self.settings.vad.is_some() && self.audio.utterance.is_empty() {
            return Err("commit requires buffered speech".into());
        }
        let continuation = resume
            .map(|number| {
                let turn = self
                    .history
                    .back()
                    .filter(|turn| turn.number == number)
                    .ok_or("the interrupted turn is no longer current")?;
                let continuation = turn
                    .continuation()
                    .ok_or("the interrupted response has no acknowledged playback")?;
                Ok::<_, String>((turn.audio.clone(), continuation))
            })
            .transpose()?;
        let audio = if self.settings.vad.is_some() {
            self.audio.take()
        } else {
            std::mem::take(&mut self.manual)
        };
        if audio.is_empty() {
            return Err("commit requires buffered speech".into());
        }
        self.check.take();
        self.discard_draft();
        self.interrupted = None;
        self.automatic_reply = None;
        if let Some(ms) = self.vad.finish(self.samples / 16) {
            events.push(
                json!({"type":"input_audio_buffer.speech_stopped","audio_end_ms":ms,
                "item_id":self.user_id(self.turn + 1)}),
            );
        }
        let previous = self.history.back().map(|turn| {
            if turn.playback.is_some() {
                self.assistant_id(turn.number)
            } else {
                self.user_id(turn.number)
            }
        });
        self.turn += 1;
        let item_id = self.user_id(self.turn);
        let item = json!({"id":item_id,"object":"realtime.item","type":"message","role":"user",
            "status":"completed","content":[{"type":"input_audio"}]});
        events.push(
            json!({"type":"conversation.item.added","item":item,"previous_item_id":previous}),
        );
        events.push(
            json!({"type":"conversation.item.created","item":item,"previous_item_id":previous}),
        );
        events.push(json!({"type":"input_audio_buffer.committed","item_id":item_id,
            "previous_item_id":previous,"event":{"type":"input.committed","turn_id":self.turn,"epoch":self.epoch}}));
        let (audio, continuation, image) =
            if let Some((previous_audio, continuation)) = continuation {
                // Keep the old playback item addressable after moving its logical turn forward.
                if let Some(previous) = self.history.back_mut() {
                    previous.audio = None;
                }
                // The current buffer already carries the previous audio after a merge.
                (
                    previous_audio.unwrap_or_else(|| Arc::new(audio)),
                    Some(continuation),
                    None,
                )
            } else {
                (Arc::new(audio), None, self.recent_camera())
            };
        self.history.push_back(Turn {
            number: self.turn,
            audio: Some(audio),
            image,
            playback: None,
            continuation,
        });
        while self.history.len() > 16
            || self
                .history
                .iter()
                .filter(|turn| turn.audio.is_some())
                .count()
                > 8
            || (self.history.len() > 1
                && self
                    .history
                    .iter()
                    .filter_map(|turn| turn.audio.as_ref())
                    .map(|audio| audio.len())
                    .sum::<usize>()
                    > INPUT_RATE * 120)
        {
            self.history.pop_front();
        }
        self.queued = create.then_some(self.turn);
        Ok(())
    }

    fn merge_premature_reply(&mut self, events: &mut Vec<Value>) {
        let Some((number, _)) = self
            .automatic_reply
            .take()
            .filter(|(_, at)| at.elapsed() < self.settings.merge_window)
        else {
            return;
        };
        let Some(turn) = self.history.back_mut().filter(|turn| turn.number == number) else {
            return;
        };
        let Some(previous) = turn.audio.as_deref() else {
            return;
        };
        if !self.audio.prepend(previous) {
            return;
        }
        // Remove the premature turn from model history while keeping its playback item.
        turn.audio = None;
        if self.queued == Some(number) {
            self.queued = None;
        } else {
            let playing = turn.playback.as_ref().is_some_and(Playback::is_playing);
            if playing || self.is_active(number) {
                self.interrupt("barge_in", events);
            }
        }
    }

    fn resume_backchannel(
        &mut self,
        score: TurnProbabilities,
        checked_at: Instant,
        window: Duration,
        events: &mut Vec<Value>,
    ) -> bool {
        if let Some((number, at)) = self.interrupted {
            if checked_at
                .checked_duration_since(at)
                .is_some_and(|age| age < window)
                && self.audio.is_backchannel(score)
                && self.commit(true, Some(number), events).is_ok()
            {
                log::debug!(
                    "Sophon realtime backchannel: finished={}, backchannel={}",
                    score.finished,
                    score.backchannel
                );
                return true;
            }
        }
        false
    }

    fn playback_number(&self, response: Option<&str>, item: Option<&str>) -> Result<u64, String> {
        if response.is_none() && item.is_none() {
            return Err("provide response_id or item_id".into());
        }
        self.history
            .iter()
            .find(|turn| {
                turn.playback.is_some()
                    && response.is_none_or(|id| id == self.response_id(turn.number))
                    && item.is_none_or(|id| id == self.assistant_id(turn.number))
            })
            .map(|turn| turn.number)
            .ok_or_else(|| "unknown playback item".into())
    }

    fn playback_mut(&mut self, number: u64) -> Option<&mut Playback> {
        self.history
            .iter_mut()
            .find(|turn| turn.number == number)?
            .playback
            .as_mut()
    }

    fn is_active(&self, number: u64) -> bool {
        self.reply
            .as_ref()
            .is_some_and(|job| job.number == number && !job.cancelled.load(Ordering::Relaxed))
    }

    fn interrupt(&mut self, reason: &str, events: &mut Vec<Value>) -> bool {
        let active = self
            .reply
            .as_ref()
            .filter(|job| !job.cancelled.load(Ordering::Relaxed))
            .map(|job| {
                job.cancelled.store(true, Ordering::Relaxed);
                job.number
            });
        let number = active.or_else(|| {
            self.history
                .iter()
                .rev()
                .find(|turn| turn.playback.as_ref().is_some_and(Playback::is_playing))
                .map(|turn| turn.number)
        });
        let Some(number) = number else { return false };
        self.interrupted = self.playback_mut(number).and_then(|playback| {
            playback.interrupt();
            (reason == "barge_in" && playback.sent > 0).then(|| (number, Instant::now()))
        });
        self.epoch += 1;
        if reason != "output_audio_buffer_cleared" {
            events.push(json!({"type":"output_audio_buffer.cleared",
                "response_id":self.response_id(number),"item_id":self.assistant_id(number)}));
        }
        if active.is_some() {
            self.finish(number, "cancelled", Some(reason), events);
        }
        true
    }

    fn finish(&mut self, number: u64, status: &str, reason: Option<&str>, events: &mut Vec<Value>) {
        let Some(playback) = self.playback_mut(number) else {
            return;
        };
        if playback.done {
            return;
        }
        playback.done = true;
        if status == "completed" && playback.commit_on_done && playback.cutoff.is_none() {
            playback.committed = playback.sent;
        }
        let text = if status == "completed" {
            playback.text.clone()
        } else {
            playback.heard_text()
        };
        let response = self.response_id(number);
        let item = self.assistant_id(number);
        events.push(
            json!({"type":"response.output_audio.done","item_id":item,"response_id":response,
            "output_index":0,"content_index":0}),
        );
        events.push(json!({"type":"response.output_audio_transcript.done","item_id":item,"response_id":response,
            "output_index":0,"content_index":0,"transcript":text}));
        events.push(
            json!({"type":"response.content_part.done","item_id":item,"response_id":response,
            "output_index":0,"content_index":0,"part":{"type":"output_audio","transcript":text}}),
        );
        events.push(
            json!({"type":"response.output_item.done","response_id":response,"output_index":0,
            "item":{"id":item,"type":"message","role":"assistant","status":status,
                "content":[{"type":"output_audio","transcript":text}]}}),
        );
        events.push(json!({"type":"response.done","response_id":response,
            "response":{"id":response,"object":"realtime.response","status": status,
            "status_details":reason.map(|reason|json!({"type":status,"reason":reason}))}}));
        events.push(json!({"type":"rate_limits.updated","rate_limits":[]}));
    }
}

enum Update {
    Check {
        revision: u64,
        threshold: f32,
        checked_at: Instant,
        result: Result<TurnProbabilities, String>,
    },
    Reply {
        job: Arc<AtomicBool>,
        output: ReplyUpdate,
    },
}

enum ReplyUpdate {
    Text(String),
    Audio(Vec<f32>),
    Done(Result<(String, bool), String>),
}

struct ReplyInput {
    number: u64,
    audio: Arc<Vec<f32>>,
    image: Option<Arc<Vec<u8>>>,
    continuation: Option<Continuation>,
}

impl Session {
    fn speculative_revision(&self) -> Option<u64> {
        self.audio.speculative_revision(
            self.settings.speculative_pause_ms,
            self.settings.speculative_min_speech_ms,
        )
    }

    fn discard_draft(&mut self) {
        if let Some(draft) = self.draft.take() {
            log::debug!(
                "Sophon realtime draft discarded: session={} revision={}",
                self.id,
                draft.revision
            );
        }
    }

    fn discard_stale_draft(&mut self) {
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| Some(draft.revision) != self.speculative_revision())
        {
            self.discard_draft();
        }
    }

    fn commit_automatic(&mut self, events: &mut Vec<Value>) -> Result<(), String> {
        self.discard_stale_draft();
        let draft = self.draft.take();
        let result = self.commit(true, None, events);
        self.draft = draft;
        result?;
        // The camera frame may expire while the speculative reply is running.
        let committed_image = self
            .history
            .back()
            .and_then(|turn| turn.image.as_ref())
            .map(Arc::as_ptr);
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| draft.image.as_ref().map(Arc::as_ptr) != committed_image)
        {
            self.discard_draft();
        }
        self.automatic_reply = Some((self.turn, Instant::now()));
        Ok(())
    }

    fn start_draft(&mut self, state: &AppState, sender: &mpsc::Sender<Update>) {
        if self.draft.is_some() {
            return;
        }
        let Some(revision) = self.speculative_revision() else {
            return;
        };
        let Ok(permit) = state.generation_slot.clone().try_acquire_owned() else {
            return;
        };
        let input = ReplyInput {
            number: self.turn + 1,
            audio: Arc::new(self.audio.utterance.clone()),
            image: self.recent_camera(),
            continuation: None,
        };
        log::debug!(
            "Sophon realtime draft scheduled: session={} revision={revision}",
            self.id
        );
        self.draft = Some(Draft {
            image: input.image.clone(),
            job: self.spawn_reply(state, sender, input, Some(permit)),
            revision,
            updates: Vec::new(),
        });
    }

    fn drive(&mut self, state: &AppState, sender: &mpsc::Sender<Update>, events: &mut Vec<Value>) {
        if self
            .reply
            .as_ref()
            .is_some_and(|job| !job.cancelled.load(Ordering::Relaxed))
        {
            return;
        }
        // The turn scorer has its own runtime and can run during reply cleanup.
        let reply_idle = self.reply.is_none();
        if reply_idle
            && self.queued.is_none()
            && self.settings.vad.is_some()
            && self.settings.auto_response
            && self.audio.fallback(self.settings.fallback_ms)
        {
            let window = self
                .settings
                .backchannel_window
                .saturating_add(BACKCHANNEL_FALLBACK_GRACE);
            let awaiting_score = self.interrupted.is_some_and(|(_, at)| {
                self.audio
                    .waiting_for_backchannel_score(at.elapsed() < window)
            });
            if !awaiting_score
                && !self.resume_backchannel(
                    self.audio.fallback_score(),
                    Instant::now(),
                    window,
                    events,
                )
            {
                let _ = self.commit_automatic(events);
            }
        }
        if let Some(number) = self.queued {
            if reply_idle {
                self.queued = None;
                self.start_reply(number, state, sender, events);
            }
        } else if self.settings.vad.is_some() && self.settings.auto_response {
            if reply_idle {
                self.start_draft(state, sender);
            }
            if let Some((revision, threshold)) = self.audio.next_check() {
                let cancelled = Arc::new(AtomicBool::new(false));
                let checked_at = Instant::now();
                self.check = Some(InferenceJob {
                    number: revision,
                    cancelled: cancelled.clone(),
                });
                let state = state.clone();
                let sender = sender.clone();
                let language = self.settings.language;
                let session_id = self.id.clone();
                let said = self
                    .history
                    .back()
                    .map(Turn::heard_text)
                    .unwrap_or_default();
                let audio = self.audio.utterance.clone();
                tokio::spawn(async move {
                    let result =
                        check_turn(&state, cancelled, language, said, audio, session_id).await;
                    let _ = sender
                        .send(Update::Check {
                            revision,
                            threshold,
                            checked_at,
                            result,
                        })
                        .await;
                });
            }
        }
    }

    fn start_reply(
        &mut self,
        number: u64,
        state: &AppState,
        sender: &mpsc::Sender<Update>,
        events: &mut Vec<Value>,
    ) {
        let Some(turn) = self.history.back_mut().filter(|turn| turn.number == number) else {
            return;
        };
        let Some(audio) = turn.audio.clone() else {
            return;
        };
        let continuation = turn.continuation.clone();
        let continued_from = continuation.as_ref().map(|part| part.from);
        turn.playback = Some(Playback {
            language: self.settings.language,
            commit_on_done: self.settings.commit_on_done,
            ..Playback::default()
        });
        let image = turn.image.take();
        let input = ReplyInput {
            number,
            audio,
            image,
            continuation,
        };
        let (job, held) = match self.draft.take() {
            Some(draft) if draft.job.number == number && draft.usable() => {
                let buffered_pcm = draft
                    .updates
                    .iter()
                    .filter(|out| matches!(out, ReplyUpdate::Audio(_)))
                    .count();
                log::debug!(
                    "Sophon realtime draft released: session={} revision={} buffered_pcm={buffered_pcm}",
                    self.id,
                    draft.revision
                );
                (draft.job, draft.updates)
            }
            _ => (self.spawn_reply(state, sender, input, None), Vec::new()),
        };
        self.reply = Some(job);
        let response_id = self.response_id(number);
        let item_id = self.assistant_id(number);
        let mut response = json!({"id":response_id,"object":"realtime.response","status":"in_progress","output":[]});
        if let Some(from) = continued_from {
            response["metadata"] = json!({
                "reason":"backchannel",
                "continued_response_id":self.response_id(from),
            });
        }
        events
            .push(json!({"type":"response.created","response_id":response_id,"response":response}));
        events.push(json!({"type":"response.output_item.added","response_id":response_id,"output_index":0,
            "item":{"id":item_id,"type":"message","role":"assistant","status":"in_progress","content":[]}}));
        events.push(
            json!({"type":"response.content_part.added","response_id":response_id,
            "item_id":item_id,"output_index":0,"content_index":0,"part":{"type":"output_audio"}}),
        );
        for output in held {
            self.apply_reply_update(number, output, events);
        }
    }

    fn spawn_reply(
        &self,
        state: &AppState,
        sender: &mpsc::Sender<Update>,
        input: ReplyInput,
        permit: Option<OwnedSemaphorePermit>,
    ) -> InferenceJob {
        let ReplyInput {
            number,
            audio,
            image,
            continuation,
        } = input;
        let state = state.clone();
        let sender = sender.clone();
        let settings = self.settings.clone();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker = cancelled.clone();
        let session_id = self.id.clone();
        let history: Vec<_> = self
            .history
            .iter()
            .take_while(|turn| turn.number != number)
            .filter_map(Turn::model_history)
            .collect();
        tokio::spawn(async move {
            let updates = sender.clone();
            let job = worker.clone();
            let speculative = permit.is_some();
            let result = inference(&state, worker.clone(), permit, move |backend| {
                if speculative {
                    log::debug!("Sophon realtime draft inference started: session={session_id}");
                }
                let prompt = TurnPrompt {
                    history: &history,
                    audio: audio.as_ref(),
                    image: image.as_deref().map(Vec::as_slice),
                    instructions: settings.instructions.as_deref(),
                    language: settings.language,
                    max_tokens: settings.max_tokens,
                    assistant_prefix: continuation.as_ref().map(|part| part.prefix.as_str()),
                };
                let result = synthesize_reply(backend, &settings, prompt, &updates, &job);
                if speculative {
                    let cancelled = job.load(Ordering::Relaxed);
                    log::debug!(
                        "Sophon realtime draft inference finished: session={session_id} cancelled={cancelled}"
                    );
                }
                result
            })
            .await;
            let _ = sender
                .send(Update::Reply {
                    job: worker,
                    output: ReplyUpdate::Done(result),
                })
                .await;
        });
        InferenceJob { number, cancelled }
    }

    fn update(&mut self, update: Update) -> Vec<Value> {
        let mut events = Vec::new();
        match update {
            Update::Check {
                revision,
                threshold,
                checked_at,
                result,
            } => {
                if !self
                    .check
                    .as_ref()
                    .is_some_and(|job| job.number == revision)
                {
                    return events;
                }
                self.check.take();
                if self.audio.complete_check(revision)
                    && self.settings.vad.is_some()
                    && self.settings.auto_response
                {
                    match result {
                        Ok(score) => {
                            self.audio.record_score(score);
                            let window = self.settings.backchannel_window;
                            if self.resume_backchannel(score, checked_at, window, &mut events) {
                                return events;
                            }
                            if score.finished >= threshold {
                                let _ = self.commit_automatic(&mut events);
                            } else {
                                events.push(json!({"type":"response.listen","metadata":{
                                    "finished_probability":score.finished,"backchannel_probability":score.backchannel,
                                    "threshold":threshold,"reason":"turn_check"
                                }}));
                            }
                        }
                        Err(error) => {
                            log::warn!("Sophon realtime turn check failed: {error}");
                            events.push(json!({"type":"response.listen","metadata":{"reason":"turn_check_failed"}}));
                        }
                    }
                }
            }
            Update::Reply { job, output } => {
                // A dropped draft can still have pending updates for the same turn.
                if let Some(active) = self
                    .reply
                    .as_ref()
                    .filter(|active| Arc::ptr_eq(&job, &active.cancelled))
                {
                    self.apply_reply_update(active.number, output, &mut events);
                } else if let Some(draft) = self
                    .draft
                    .as_mut()
                    .filter(|draft| Arc::ptr_eq(&job, &draft.job.cancelled))
                {
                    if matches!(output, ReplyUpdate::Audio(_))
                        && !draft
                            .updates
                            .iter()
                            .any(|part| matches!(part, ReplyUpdate::Audio(_)))
                    {
                        log::debug!(
                            "Sophon realtime draft PCM ready: session={} revision={}",
                            self.id,
                            draft.revision
                        );
                    }
                    draft.hold(output);
                }
            }
        }
        events
    }

    fn apply_reply_update(&mut self, turn: u64, output: ReplyUpdate, events: &mut Vec<Value>) {
        match output {
            ReplyUpdate::Text(text) => {
                if let Some(playback) = self.playback_mut(turn).filter(|p| !p.done) {
                    playback.text = text;
                }
            }
            ReplyUpdate::Audio(samples) => {
                let response_id = self.response_id(turn);
                let item_id = self.assistant_id(turn);
                if let Some(playback) = self.playback_mut(turn).filter(|p| !p.done) {
                    let pcm = match super::speech_output::pcm16_bytes(&samples) {
                        Ok(pcm) => pcm,
                        Err(error) => {
                            self.finish(turn, "failed", Some(&error), events);
                            return;
                        }
                    };
                    if playback.first_send.is_none() {
                        playback.first_send = Some(Instant::now());
                        events.push(json!({"type":"response.speak","response_id":response_id,"item_id":item_id}));
                    }
                    playback.sent += samples.len();
                    playback.audio.extend_from_slice(&samples);
                    events.push(json!({"type":"response.output_audio.delta","response_id":response_id,
                        "item_id":item_id,"output_index":0,"content_index":0,
                        "delta":STANDARD.encode(pcm),"format":"pcm16","sample_rate_hz":OUTPUT_RATE,"channels":1,
                        "metadata":{"model_speak":true,"audio_duration_ms":samples.len()/24,
                            "playback":playback.ledger()}}));
                    Self::transcript_delta(playback, response_id, item_id, events);
                }
            }
            ReplyUpdate::Done(result) => {
                if self.reply.as_ref().is_some_and(|job| job.number == turn) {
                    self.reply.take();
                    let response_id = self.response_id(turn);
                    let item_id = self.assistant_id(turn);
                    if let Some(playback) = self.playback_mut(turn).filter(|p| !p.done) {
                        match result {
                            Ok((text, synthesis_complete)) => {
                                playback.text = text;
                                playback.synthesis_complete = synthesis_complete;
                                Self::transcript_delta(playback, response_id, item_id, events);
                                self.finish(turn, "completed", None, events);
                            }
                            Err(error) => self.finish(turn, "failed", Some(&error), events),
                        }
                    }
                }
            }
        }
    }

    fn transcript_delta(
        playback: &mut Playback,
        response_id: String,
        item_id: String,
        events: &mut Vec<Value>,
    ) {
        if let Some(delta) = playback
            .text
            .strip_prefix(&playback.transcript)
            .filter(|delta| !delta.is_empty())
        {
            events.push(
                json!({"type":"response.output_audio_transcript.delta","response_id":response_id,
                "item_id":item_id,"output_index":0,"content_index":0,"delta":delta}),
            );
            playback.transcript.clone_from(&playback.text);
        }
    }
}

async fn inference<T: Send + 'static>(
    state: &AppState,
    cancelled: Arc<AtomicBool>,
    permit: Option<OwnedSemaphorePermit>,
    work: impl FnOnce(&AudioChatBackend) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let permit = match permit {
        Some(permit) => permit,
        None => state
            .generation_slot
            .clone()
            .acquire_owned()
            .await
            .map_err(|error| error.to_string())?,
    };
    let model = state.model.clone();
    super::compute_task(state.compute, move || {
        let _permit = permit;
        if cancelled.load(Ordering::Relaxed) {
            return Err("realtime inference cancelled".into());
        }
        let Backend::AudioChat(backend) = model.as_ref() else {
            return Err("missing realtime backend".into());
        };
        work(backend)
    })
    .await
    .map_err(|error| error.to_string())?
}

async fn check_turn(
    state: &AppState,
    cancelled: Arc<AtomicBool>,
    language: Language,
    said: String,
    audio: Vec<f32>,
    session_id: String,
) -> Result<TurnProbabilities, String> {
    let Backend::AudioChat(backend) = state.model.as_ref() else {
        return Err("missing realtime backend".into());
    };
    let realtime = backend
        .realtime
        .as_ref()
        .ok_or("missing realtime turn scorer")?;
    let template = backend.text.compiled_chat_template.clone();
    let tokenizer = backend.text.tokenizer.clone();
    let mut runtime = realtime.scorer.clone().lock_owned().await;
    super::compute_task(state.compute, move || {
        if cancelled.load(Ordering::Relaxed) {
            return Err("realtime turn check cancelled".into());
        }
        let template = template
            .as_ref()
            .as_ref()
            .ok_or("Sophon realtime needs a chat template")?;
        log::debug!("Sophon realtime turn score started: session={session_id}");
        let result = score_turn(
            runtime.as_mut(),
            tokenizer.as_ref(),
            template,
            language,
            &said,
            &audio,
        );
        log::debug!("Sophon realtime turn score finished: session={session_id}");
        result
    })
    .await
    .map_err(|error| error.to_string())?
}

struct ThinkerSink<'a> {
    job: &'a Arc<AtomicBool>,
    text: String,
    prefixes: prefix_channel::SyncSender<(String, bool)>,
    sender: &'a mpsc::Sender<Update>,
    cancelled: &'a dyn Fn() -> bool,
}

impl TokenSink for ThinkerSink<'_> {
    fn push_text(&mut self, piece: &str) -> Flow {
        if (self.cancelled)() {
            return Flow::Stop;
        }
        self.text.push_str(piece);
        let _ = self.prefixes.try_send((self.text.clone(), false));
        let text = crate::models::sophon_realtime::speech::display_text(&self.text, false);
        let _ = self.sender.try_send(Update::Reply {
            job: self.job.clone(),
            output: ReplyUpdate::Text(text),
        });
        Flow::Continue
    }
}

fn synthesize_reply(
    backend: &AudioChatBackend,
    settings: &Settings,
    prompt: TurnPrompt<'_>,
    sender: &mpsc::Sender<Update>,
    job: &Arc<AtomicBool>,
) -> Result<(String, bool), String> {
    let text = &backend.text;
    let template = text
        .compiled_chat_template
        .as_ref()
        .as_ref()
        .ok_or("Sophon realtime needs a chat template")?;
    let mut runtime = text
        .runtime
        .as_ref()
        .ok_or("missing audio runtime")?
        .lock()
        .map_err(|error| error.to_string())?;
    let (mut request, audio) =
        prompt.prepare(runtime.as_ref(), text.tokenizer.as_ref(), template)?;
    request.sampling.temperature = settings.temperature;
    let cancelled = || job.load(Ordering::Relaxed) || sender.is_closed();
    std::thread::scope(|scope| -> Result<(String, bool), String> {
        let (prefixes, receiver) = prefix_channel::sync_channel(16);
        let speech = &backend.speech;
        let voice = settings.voice.as_deref().unwrap_or(speech.default_voice());
        let talker = scope.spawn(move || {
            speech.synthesize_incremental(
                voice,
                |wait| {
                    if wait {
                        loop {
                            if cancelled() {
                                return Ok(None);
                            }
                            match receiver.recv_timeout(Duration::from_millis(100)) {
                                Ok(update) => return Ok(Some(update)),
                                Err(prefix_channel::RecvTimeoutError::Timeout) => {}
                                Err(prefix_channel::RecvTimeoutError::Disconnected) => {
                                    return Ok(None)
                                }
                            }
                        }
                    }
                    Ok(receiver.try_iter().last())
                },
                |samples| {
                    !cancelled()
                        && sender
                            .blocking_send(Update::Reply {
                                job: job.clone(),
                                output: ReplyUpdate::Audio(samples.to_vec()),
                            })
                            .is_ok()
                },
                &cancelled,
            )
        });
        let mut sink = ThinkerSink {
            job,
            text: String::new(),
            prefixes,
            sender,
            cancelled: &cancelled,
        };
        let result = runtime.generate_audio(&request, &audio, &mut sink);
        drop(runtime);
        if let Ok(result) = &result {
            let _ = sink.prefixes.send((result.text.clone(), true));
        }
        drop(sink);
        let audio = talker.join().map_err(|_| "Sophon Talker worker panicked")?;
        let result = result?;
        let audio = audio?;
        Ok((
            crate::models::sophon_realtime::speech::display_text(&result.text, true),
            audio.terminated,
        ))
    })
}

fn resample_history(audio: &[f32]) -> Vec<f32> {
    let frames = (audio.len() * INPUT_RATE + OUTPUT_RATE / 2) / OUTPUT_RATE;
    (0..frames)
        .map(|frame| {
            let position = frame as f64 * (audio.len() - 1) as f64 / (frames - 1) as f64;
            let start = position as usize;
            let end = (start + 1).min(audio.len() - 1);
            (f64::from(audio[start])
                + (position - start as f64) * f64::from(audio[end] - audio[start]))
                as f32
        })
        .collect()
}

fn supports_camera(state: &AppState) -> bool {
    state
        .model
        .text_backend()
        .and_then(|text| text.media)
        .is_some_and(|media| media.video)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_with_vision() -> AppState {
        use crate::core::tensor::{MetaValue, MetaValueType, TensorInfo, TensorSource};
        use std::collections::HashMap;

        struct VisionMetadata(HashMap<&'static str, MetaValue>);

        impl TensorSource for VisionMetadata {
            fn metadata(&self, key: &str) -> Option<&MetaValue> {
                self.0.get(key)
            }
            fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }

        let source = Arc::new(VisionMetadata(HashMap::from([
            ("general.architecture", MetaValue::String("clip".into())),
            (
                "sophon_realtime.component",
                MetaValue::String("vision".into()),
            ),
            (
                "sophon_realtime.source_revision",
                MetaValue::String(crate::models::sophon_realtime::SOURCE_REVISION.into()),
            ),
            (
                "clip.projector_type",
                MetaValue::String("qwen3vl_merger".into()),
            ),
            ("clip.vision.embedding_length", MetaValue::Uint32(1152)),
            ("clip.vision.feed_forward_length", MetaValue::Uint32(4304)),
            ("clip.vision.block_count", MetaValue::Uint32(27)),
            ("clip.vision.attention.head_count", MetaValue::Uint32(16)),
            ("clip.vision.patch_size", MetaValue::Uint32(16)),
            ("clip.vision.spatial_merge_size", MetaValue::Uint32(2)),
            ("clip.vision.projection_dim", MetaValue::Uint32(5120)),
            (
                "clip.vision.is_deepstack_layers",
                MetaValue::Array(
                    MetaValueType::Bool,
                    (0..27)
                        .map(|layer| MetaValue::Bool([8, 16, 24].contains(&layer)))
                        .collect(),
                ),
            ),
        ])));
        AppState {
            compute: crate::compute::ComputePolicy::Cpu,
            model: Arc::new(Backend::Text(super::super::TextBackend {
                arch: "sophon_realtime".into(),
                pool: Arc::new(super::super::ComputePool::new(1)),
                tokenizer: Arc::new(
                    super::super::BPETokenizer::from_qwen3_embedded_merges().unwrap(),
                ),
                chat_template: Arc::default(),
                compiled_chat_template: Arc::default(),
                prefill_batch_size: 1,
                context_length: 256,
                runtime: None,
                ranked_sampling: crate::ops::generation_runtime::RankedSampling::NONE,
                media: Some(crate::models::sophon_realtime::MediaCapabilities {
                    audio: false,
                    video: true,
                }),
                source: source.clone(),
                model_path: None,
                mmproj: Some(source),
                mmproj_path: None,
            })),
            model_name: "test-thinker".into(),
            responses: Arc::default(),
            generation_slot: Arc::new(tokio::sync::Semaphore::new(1)),
        }
    }

    #[test]
    fn committed_turn_uses_first_nonempty_frame_from_append() {
        let state = state_with_vision();
        assert!(supports_camera(&state));
        let png = |color| {
            let mut bytes = Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 2, image::Rgb(color)))
                .write_to(&mut bytes, image::ImageFormat::Png)
                .unwrap();
            STANDARD.encode(bytes.into_inner())
        };
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.vad = None;
        let append = serde_json::from_value(json!({
            "type": "input_audio_buffer.append",
            "audio": STANDARD.encode([0_u8; 640]),
            "video_frames": ["", png([255, 0, 0]), png([0, 0, 255])],
        }))
        .unwrap();
        session.handle(append, &state).unwrap();
        session.commit(false, None, &mut Vec::new()).unwrap();
        let frame = session.history.back().unwrap().image.as_ref().unwrap();
        let frame = image::load_from_memory(frame).unwrap().to_rgb8();
        assert_eq!(frame.get_pixel(0, 0).0, [255, 0, 0]);
    }

    fn resumed_speech() -> ClientEvent {
        ClientEvent::Append {
            audio: STANDARD.encode(8192_i16.to_le_bytes().repeat(3_200)),
            format: None,
            sample_rate_hz: Some(INPUT_RATE),
            video_frames: Vec::new(),
        }
    }

    #[test]
    fn premature_reply_queued_audio_reaches_one_turn() {
        let state = state_with_vision();
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.merge_window = MERGE_WINDOW;
        session.audio.append(&[0.125; 3_200]).unwrap();
        session.commit_automatic(&mut Vec::new()).unwrap();
        assert_eq!(session.queued, Some(1));

        session.handle(resumed_speech(), &state).unwrap();
        assert_eq!(session.queued, None);
        assert!(session
            .history
            .iter()
            .all(|turn| turn.model_history().is_none()));
        assert!(session.handle(ClientEvent::CreateResponse, &state).is_err());
        session.commit(false, None, &mut Vec::new()).unwrap();
        let merged = session.history.back().unwrap().audio.as_ref().unwrap();
        assert_eq!(merged.len(), 6_400);
        assert_eq!(merged[..3_200], [0.125; 3_200]);
        assert_eq!(merged[3_200..], [0.25; 3_200]);
    }

    #[test]
    fn premature_reply_keeps_audible_prefix_for_backchannel() {
        let state = state_with_vision();
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.merge_window = MERGE_WINDOW;
        session.audio.append(&[0.125; 3_200]).unwrap();
        session.commit_automatic(&mut Vec::new()).unwrap();
        let number = session.queued.take().unwrap();
        let worker = Arc::new(AtomicBool::new(false));
        session.reply = Some(InferenceJob {
            number,
            cancelled: worker.clone(),
        });
        let mut playback = Playback {
            text: "甲乙".into(),
            audio: vec![0.125; OUTPUT_RATE],
            sent: OUTPUT_RATE,
            first_send: Some(Instant::now()),
            ..Playback::default()
        };
        playback
            .acknowledge(OUTPUT_RATE, OUTPUT_RATE, false)
            .unwrap();
        session.history.back_mut().unwrap().playback = Some(playback);

        let events = session.handle(resumed_speech(), &state).unwrap();
        assert!(worker.load(Ordering::Relaxed));
        assert_eq!(
            events
                .iter()
                .find(|event| event["type"] == "response.done")
                .unwrap()["response"]["status"],
            "cancelled",
        );
        assert!(session
            .update(Update::Reply {
                job: worker,
                output: ReplyUpdate::Audio(vec![0.125; 2_880]),
            })
            .is_empty());
        assert!(session.history.back().unwrap().model_history().is_none());
        assert_eq!(
            session
                .playback_number(None, Some(&session.assistant_id(number)))
                .unwrap(),
            number,
        );

        assert!(session.resume_backchannel(
            TurnProbabilities {
                finished: 0.2,
                backchannel: 0.8
            },
            Instant::now(),
            BACKCHANNEL_WINDOW,
            &mut Vec::new(),
        ));
        let resumed = session.history.back().unwrap();
        assert_eq!(resumed.continuation.as_ref().unwrap().prefix, "甲乙");
        let merged = resumed.audio.as_ref().unwrap();
        assert_eq!(merged.len(), 6_400);
        assert_eq!(merged[..3_200], [0.125; 3_200]);
        assert_eq!(merged[3_200..], [0.25; 3_200]);
    }

    #[test]
    fn resumed_speech_leaves_ineligible_turns_separate() {
        let state = state_with_vision();
        for case in ["manual", "disabled", "expired", "listen_only", "over_limit"] {
            let mut session = Session::new(SileroVadModel::for_session_test());
            session.settings.merge_window = MERGE_WINDOW;
            session.settings.interrupt_on_speech = case != "listen_only";
            let previous_samples = if case == "over_limit" {
                MAX_TURN_SAMPLES
            } else {
                3_200
            };
            session
                .audio
                .append(&vec![0.125; previous_samples])
                .unwrap();
            if case == "manual" {
                session.commit(true, None, &mut Vec::new()).unwrap();
            } else {
                session.commit_automatic(&mut Vec::new()).unwrap();
            }
            match case {
                "disabled" => session.settings.merge_window = Duration::ZERO,
                "expired" => session.automatic_reply = Some((1, Instant::now() - MERGE_WINDOW)),
                _ => {}
            }

            session.handle(resumed_speech(), &state).unwrap();
            assert_eq!(session.queued, Some(1), "{case}");
            assert_eq!(session.audio.utterance, [0.25; 3_200], "{case}");
            let previous = session.history.back().unwrap().audio.as_ref().unwrap();
            assert_eq!(previous.len(), previous_samples, "{case}");
        }
    }

    fn session_with_speculative_audio() -> Session {
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.speculative_pause_ms = 50;
        session.settings.speculative_min_speech_ms = 300;
        session.audio.append(&[0.1; 5_120]).unwrap();
        session.audio.append(&[0.0; 3_200]).unwrap();
        session
    }

    fn session_with_draft() -> (Session, Arc<AtomicBool>) {
        let mut session = session_with_speculative_audio();
        let worker = Arc::new(AtomicBool::new(false));
        session.draft = Some(Draft {
            job: InferenceJob {
                number: 1,
                cancelled: worker.clone(),
            },
            revision: session.speculative_revision().unwrap(),
            image: None,
            updates: Vec::new(),
        });
        (session, worker)
    }

    #[tokio::test]
    async fn automatic_commit_checks_the_draft_camera_snapshot() {
        let (sender, _updates) = mpsc::channel(1);
        for expired in [true, false] {
            let state = state_with_vision();
            let mut session = session_with_speculative_audio();
            session.camera = Some((Arc::new(vec![1]), Instant::now()));
            session.start_draft(&state, &sender);
            let worker = session.draft.as_ref().unwrap().job.cancelled.clone();
            if expired {
                session.camera.as_mut().unwrap().1 = Instant::now() - Duration::from_secs(4);
            }

            session.commit_automatic(&mut Vec::new()).unwrap();
            assert_eq!(session.queued, Some(1));
            assert_eq!(session.history.back().unwrap().image.is_none(), expired);
            assert_eq!(session.draft.is_none(), expired);
            assert_eq!(worker.load(Ordering::Relaxed), expired);
        }
    }

    #[test]
    fn resumed_speech_discards_private_output_and_late_updates() {
        let (mut session, worker) = session_with_draft();
        let output = || Update::Reply {
            job: worker.clone(),
            output: ReplyUpdate::Audio(vec![0.1; 2_880]),
        };
        assert!(session.update(output()).is_empty());
        assert!(session.history.is_empty());
        assert!(session.reply.is_none());
        assert_eq!(session.draft.as_ref().unwrap().updates.len(), 1);

        session.audio.append(&[0.1; 320]).unwrap();
        session.discard_stale_draft();
        assert!(worker.load(Ordering::Relaxed));
        assert!(session.draft.is_none());
        assert!(session.update(output()).is_empty());
    }

    #[test]
    fn accepted_turn_keeps_the_speculative_worker_and_its_audio() {
        let (mut session, worker) = session_with_draft();
        assert!(session
            .update(Update::Reply {
                job: worker.clone(),
                output: ReplyUpdate::Audio(vec![0.1; 2_880]),
            })
            .is_empty());
        let (revision, threshold) = session.audio.next_check().unwrap();
        session.check = Some(InferenceJob {
            number: revision,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        let events = session.update(Update::Check {
            revision,
            threshold,
            checked_at: Instant::now(),
            result: Ok(TurnProbabilities {
                finished: 1.0,
                backchannel: 0.0,
            }),
        });
        assert_eq!(
            events.last().unwrap()["type"],
            "input_audio_buffer.committed"
        );
        assert_eq!(session.queued, Some(1));
        assert!(!worker.load(Ordering::Relaxed));
        let draft = session.draft.as_ref().unwrap();
        assert!(Arc::ptr_eq(&worker, &draft.job.cancelled));
        assert!(
            matches!(&draft.updates[..], [ReplyUpdate::Audio(samples)] if samples.len() == 2_880)
        );
    }

    #[test]
    fn pcm_ingress_rejects_incomplete_and_nonfinite_samples() {
        let pcm = STANDARD.encode([0, 128, 0, 0]);
        assert_eq!(Pcm::S16.decode(&pcm).unwrap(), [-1.0, 0.0]);
        assert!(Pcm::S16.decode(&STANDARD.encode([1])).is_err());
        assert!(Pcm::F32
            .decode(&STANDARD.encode(f32::NAN.to_le_bytes()))
            .is_err());
    }

    #[test]
    fn playback_history_keeps_only_the_heard_unicode_prefix() {
        let mut playback = Playback {
            text: "你好，欢迎。".into(),
            audio: vec![0.1; 48_000],
            sent: 48_000,
            committed: 48_000,
            synthesis_complete: true,
            ..Playback::default()
        };
        playback.truncate(24_000);
        assert_eq!(playback.heard_text(), "你好，");
        assert_eq!(playback.audio.len(), 24_000);
        assert_eq!(playback.ledger()["sent_ms"], 2000);
        assert_eq!(playback.ledger()["committed_ms"], 1000);
    }

    #[test]
    fn interrupted_stream_cannot_count_unspoken_captions_as_played() {
        let playback = Playback {
            text: "早晨锻炼有助于唤醒身体、提升新陈代谢".into(),
            sent: 2_880,
            ..Playback::default()
        };
        let mut turn = Turn {
            number: 1,
            audio: Some(Arc::new(vec![0.25; 3_200])),
            image: None,
            playback: Some(playback),
            continuation: None,
        };
        assert!(turn.continuation().is_none());
        turn.playback
            .as_mut()
            .unwrap()
            .acknowledge(2_880, 2_880, false)
            .unwrap();
        assert!(turn.continuation().unwrap().prefix.is_empty());
        let playback = turn.playback.as_mut().unwrap();
        assert!(playback.heard_text().is_empty());
        playback.sent = 19_200;
        playback.acknowledge(19_200, 19_200, false).unwrap();
        playback.interrupt();
        assert_eq!(playback.heard_text(), "早晨锻炼");
    }

    #[test]
    fn interrupted_ack_only_keeps_the_confirmed_prefix_and_allows_a_late_ack() {
        let mut playback = Playback {
            audio: vec![0.1; 48_000],
            sent: 48_000,
            ..Playback::default()
        };
        playback.acknowledge(24_000, 2400, false).unwrap();
        playback.interrupt();
        assert_eq!(playback.committed, 2400);
        assert_eq!(playback.audio.len(), 48_000);
        playback.acknowledge(27_600, 27_600, true).unwrap();
        assert_eq!(playback.committed, 27_600);
        assert_eq!(playback.audio.len(), 27_600);
        assert!(playback.acknowledge(30_000, 30_000, false).is_err());
    }

    #[test]
    fn backchannel_continues_the_heard_prefix_and_preserves_the_playback_item() {
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.backchannel_window = BACKCHANNEL_WINDOW;
        let original = Arc::new(vec![0.25; 3_200]);
        let mut playback = Playback {
            text: "甲乙丙丁戊己庚辛".into(),
            audio: vec![0.25; 48_000],
            sent: 48_000,
            done: true,
            synthesis_complete: true,
            ..Playback::default()
        };
        playback.acknowledge(12_000, 12_000, false).unwrap();
        session.turn = 1;
        session.history.push_back(Turn {
            number: 1,
            audio: Some(original.clone()),
            image: None,
            playback: Some(playback),
            continuation: None,
        });
        assert!(session.interrupt("barge_in", &mut Vec::new()));
        session
            .playback_mut(1)
            .unwrap()
            .acknowledge(24_000, 24_000, false)
            .unwrap();
        session.audio.append(&[0.1; 3_200]).unwrap();
        session.audio.append(&[0.0; 3_840]).unwrap();
        let score = TurnProbabilities {
            finished: 0.2,
            backchannel: 0.8,
        };
        session.interrupted = Some((1, Instant::now() - Duration::from_secs(5)));
        assert!(!session.resume_backchannel(
            score,
            Instant::now(),
            BACKCHANNEL_WINDOW,
            &mut Vec::new(),
        ));
        assert_eq!(session.turn, 1);
        let (revision, threshold) = session.audio.next_check().unwrap();
        let checked_at = Instant::now() - Duration::from_secs(4);
        session.interrupted = Some((1, checked_at - Duration::from_millis(300)));
        session.check = Some(InferenceJob {
            number: revision,
            cancelled: Arc::new(AtomicBool::new(false)),
        });
        let events = session.update(Update::Check {
            revision,
            threshold,
            checked_at,
            result: Ok(score),
        });
        assert_eq!(
            events.last().unwrap()["type"],
            "input_audio_buffer.committed"
        );
        assert_eq!(events.last().unwrap()["item_id"], session.user_id(2));
        assert_eq!(session.queued, Some(2));
        assert!(session.audio.utterance.is_empty());
        assert!(session.history[0].model_history().is_none());
        assert_eq!(
            session
                .playback_number(None, Some(&session.assistant_id(1)))
                .unwrap(),
            1
        );
        let resumed = &session.history[1];
        let continuation = resumed.continuation.as_ref().unwrap();
        assert_eq!(continuation.from, 1);
        assert_eq!(continuation.prefix, "甲乙丙丁");
        let context = resumed.model_history().unwrap();
        assert!(Arc::ptr_eq(&context.user, &original));
        assert_eq!(context.spoken, "甲乙丙丁");
        assert!(context.assistant_audio.is_none());
    }

    #[tokio::test]
    async fn backchannel_is_scored_while_the_cancelled_reply_drains() {
        let state = state_with_vision();
        let (sender, _receiver) = mpsc::channel(8);
        let mut session = Session::new(SileroVadModel::for_session_test());
        session.settings.backchannel_window = BACKCHANNEL_WINDOW;
        session.settings.speculative_pause_ms = 50;
        session.settings.speculative_min_speech_ms = 120;
        let mut events = Vec::new();
        session.audio.append(&[0.25; 3_200]).unwrap();
        session.commit(true, None, &mut events).unwrap();
        let number = session.queued.take().unwrap();
        let worker = Arc::new(AtomicBool::new(false));
        session.reply = Some(InferenceJob {
            number,
            cancelled: worker.clone(),
        });
        let mut playback = Playback {
            text: "甲乙".into(),
            audio: vec![0.25; OUTPUT_RATE],
            sent: OUTPUT_RATE,
            ..Playback::default()
        };
        playback
            .acknowledge(OUTPUT_RATE, OUTPUT_RATE, false)
            .unwrap();
        session.history.back_mut().unwrap().playback = Some(playback);

        session.audio.append(&[0.1; 3_200]).unwrap();
        session.audio.append(&[0.0; 3_840]).unwrap();
        session.drive(&state, &sender, &mut events);
        assert!(session.check.is_none());

        assert!(session.interrupt("barge_in", &mut events));
        let checked_at = Instant::now();
        session.drive(&state, &sender, &mut events);
        assert!(session.draft.is_none());
        let revision = session
            .check
            .as_ref()
            .expect("backchannel score scheduled")
            .number;
        let committed = session.update(Update::Check {
            revision,
            threshold: 0.95,
            checked_at,
            result: Ok(TurnProbabilities {
                finished: 0.2,
                backchannel: 0.8,
            }),
        });
        assert_eq!(
            committed.last().unwrap()["type"],
            "input_audio_buffer.committed"
        );
        assert_eq!(
            session
                .history
                .back()
                .unwrap()
                .continuation
                .as_ref()
                .unwrap()
                .prefix,
            "甲乙"
        );

        session.drive(&state, &sender, &mut events);
        assert_eq!(session.queued, Some(2));
        assert!(Arc::ptr_eq(
            &session.reply.as_ref().unwrap().cancelled,
            &worker
        ));
        assert!(session.check.is_none() && session.draft.is_none());
        assert!(session
            .update(Update::Reply {
                job: worker,
                output: ReplyUpdate::Done(Err("cancelled".into())),
            })
            .is_empty());
        assert!(session.reply.is_none());
        assert_eq!(session.queued, Some(2));
        let mut next = Vec::new();
        session.drive(&state, &sender, &mut next);
        assert_eq!(session.reply.as_ref().unwrap().number, 2);
        assert_eq!(
            next[0]["response"]["metadata"]["continued_response_id"],
            session.response_id(number)
        );
    }
}
