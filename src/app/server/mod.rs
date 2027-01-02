mod ace_music;
pub mod api;
mod audio;
mod audio_chat;
mod audio_speech;
mod audio_video;
mod auk;
mod decision;
mod diffusion;
mod element_recognition;
mod encoding;
mod flung;
mod forecast;
mod geometry;
mod image_generation;
mod image_upscale;
mod image_vectorization;
mod iris_video;
mod page_ocr;
mod prediction;
mod realtime;
mod rerank;
mod speech;
mod speech_output;
mod video_generation;
mod voice;
mod world_action;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::{
    extract::{DefaultBodyLimit, Multipart, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;

use crate::app::cli::{
    normalize_tts_language, parse_cli_options, resolve_thread_count, validate_cli_options,
    CliOptions, KvFormat,
};
use crate::app::{compute_embedding, open_or_exit};
use crate::core::tensor::{MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::format::ggufrs::ComponentRole;
use crate::format::wav::encode_wav_pcm16_channels;
use crate::models::audio8::streaming as audio8_streaming;
use crate::models::diffusion::ming_image;
use crate::models::embeddinggemma2::{self, TextGgufFlavor};
use crate::models::qwen3::asr::model::{
    open_bundled_audio_source, AsrRuntime, TranscriptionOptions,
};
use crate::models::qwen3::tts::codec::{Code2WavDecoder, CodePredictor, WAVEFORM_SAMPLE_RATE};
use crate::models::qwen3::tts::speaker::{reference_wav_to_mel, Qwen3TtsSpeakerEncoder};
use crate::models::qwen3::tts::{predictor_top_k, Qwen3TtsTalker, TtsPrompt, TtsSession};
use crate::models::qwen3::Qwen3Model;
use crate::models::sophon_realtime::MediaCapabilities;

const USAGE: &str = "Usage: rust-model-server --model <path.gguf-or-ggufrs> [--mmproj ...] [--audio ...] [--image ...] [--tts] [--enhance (RE-USE or VoxLock safetensors/ONNX; POST /v1/audio/enhancements)] [--embedding] [--host 0.0.0.0] [--port 8080] [--threads 4] [--compute cpu|auto|vulkan (default cpu); --gpu aliases auto] [--kv-cache f16|f32] [--prefill-batch-size N (default 64)] [--allow-remote-images] [--vae ... --text-encoder ... selects the AuK audio backend: /v1/audio/speech and /v1/audio/generations] [Ming Image Design checkpoint directory or GGUF serves /v1/images/generations and /v1/images/edits] [--model <dit.gguf> --text-encoder <text.gguf> --vae <vae.gguf> selects the image-generation backend (P-JiT, Z-Image, ERNIE-Image): POST /v1/images/generations] [--components <models root> with --model <Idol directory> selects the image-to-3D backend: POST /v1/3d/generations with {\"image\":\"object.png\",\"options\":{...}} returns a binary Gaussian PLY and an x-camera header]\nEdgeIn-Omni-2B: --mmproj <projector> --edgeinstant-voice <voice.gguf> enables /v1/audio/speech and /v1/realtime.\nSophon live voice uses --realtime-vad <silero.gguf> with --audio-mmproj <audio-projector.gguf>, --tts-model and --tts-mmproj.\nTHX-02: --model <thx02.gguf> [--decision-thinker thinker.gguf] [--max-context N] selects /v1/decide, /v1/decide/batch and applicable /v1/jev/* routes; generation options are unsupported\nFLUNG-8B: --model <safetensors-directory|flung.gguf> serves non-streaming POST /v1/chat/completions; --compute cpu|auto|vulkan applies to linear projections (attention stays on CPU); a Q4_0 GGUF on a Vulkan device also uses the persistent device graph (all 34 layers in one command buffer)\nACE-Music-V1-Flash: --model <ace.gguf> serves POST /v1/chat/completions (the planning pass) and POST /v1/audio/song (the whole pipeline: {\"caption\",\"lyrics\",\"duration_seconds\",\"seed\",\"steps\",\"sampler\"}); the decoder's convolutions run in the plane-wise form, so a song renders in seconds on the CPU\nMotubrain2.0-Base: --model <Motubrain Base directory|motubrain2.gguf> [--world-action-components components.json] selects POST /v1/world/actions; generation options are unsupported";

// =============================================================================
// Backend types
// =============================================================================

#[derive(Clone)]
struct AppState {
    compute: crate::compute::ComputePolicy,
    model: Arc<Backend>,
    model_name: String,
    responses: Arc<Mutex<api::ResponsesStore>>,
    generation_slot: Arc<tokio::sync::Semaphore>,
}

fn compute_task<T: Send + 'static>(
    policy: crate::compute::ComputePolicy,
    work: impl FnOnce() -> T + Send + 'static,
) -> tokio::task::JoinHandle<T> {
    tokio::task::spawn_blocking(move || {
        let _scope = policy.enter_legacy_scope();
        work()
    })
}

fn hy_transcription_task<T: Send + 'static>(
    policy: crate::compute::ComputePolicy,
    slot: Arc<tokio::sync::Semaphore>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<tokio::task::JoinHandle<T>, tokio::sync::TryAcquireError> {
    let permit = slot.try_acquire_owned()?;
    Ok(compute_task(policy, move || {
        // Request cancellation must not release a still-running translation's slot.
        let _permit = permit;
        work()
    }))
}

enum Backend {
    Text(TextBackend),
    EdgeInstant(EdgeInstantBackend),
    MiniCpmO(MiniCpmOBackend),
    Pjit(image_generation::PjitBackend),
    ImageUpscale(Arc<crate::models::diffusion::kandinsky_imagesr::Model>),
    MingImage(image_generation::MingBackend),
    Video(video_generation::VideoBackend),
    AudioVideo(audio_video::AudioVideoBackend),
    Iris(iris_video::IrisBackend),
    /// The text-to-image diffusion models: Z-Image, ERNIE-Image and Tessera. They
    /// share the image-generation route with P-JiT and differ only in the
    /// pipeline behind it.
    Diffusion(diffusion::DiffusionBackend),
    /// A WeVisOne text model: a Qwen3-VL release with a coordinate
    /// vocabulary and a separate pixel decoder. It serves the ordinary
    /// text routes and adds the image prediction route.
    WeVisOne(WeVisOneBackend),
    UnlimitedOcr(UnlimitedOcrBackend),
    PaddleOcrVl(Arc<crate::models::paddleocr_vl::Model>),
    UnlimitedSvg(Arc<crate::models::unlimited_svg::Model>),
    Idol(IdolBackend),
    Embedding(EmbeddingBackend),
    EmbeddingGemma(EmbeddingGemmaBackend),
    Asr(AsrBackend),
    FunAsr(FunAsrBackend),
    /// The dots.scribe-mini checkpoints: a `qwen3vl` decoder plus a `clip`
    /// mmproj, with the TM2S protocol on top.  The answer is a JSON
    /// object, not a plain transcript.
    DotsScribe(DotsScribeBackend),
    HySimulMt(HySimulMtBackend),
    Audio8(Audio8Backend),
    /// The VibeVoice ASR checkpoints: a `qwen2` decoder with a `clip` mmproj
    /// carrying the `vibevoice_asr` projector. The streaming checkpoint
    /// transcribes chunk by chunk and the offline one in a single pass; the
    /// mmproj metadata says which.
    VibeVoice(VibeVoiceBackend),
    CohereAsr(CohereAsrBackend),
    AudioEnhancement(Arc<crate::models::audio_enhancement::Model>),
    Tts(TtsBackend),
    TagSpeech(speech_output::SpeechBackend),
    AudioChat(audio_chat::AudioChatBackend),
    /// FLUNG-8B: a semi-autoregressive flow LM with a block sampler.
    Flung(flung::FlungBackend),
    ArkTts(audio_speech::Backend),
    /// The PiVo-1.4M speech synthesis model: a single GGUF holding the
    /// text frontend, the acoustic decoder and the bundled vocoder.
    Pivo(speech::PivoBackend),
    UnderdogWoof(speech::UnderdogWoofBackend),
    Drama3(speech::Drama3Backend),
    VoxCpm2(speech::VoxCpm2Backend),
    /// The AuK flow-matching audio DiT: a DiT GGUF, a BigVGANFlow VAE GGUF
    /// and an optional Qwen2.5-Omni text encoder. It serves the audio
    /// speech routes.
    Auk(auk::AukBackend),
    Rerank(RerankBackend),
    Clm(ClmBackend),
    Gliner2(Gliner2Backend),
    Gliner2Boundary(Gliner2BoundaryBackend),
    Timestral(TimestralBackend),
    /// OCRia-nano-1: a page-image OCR pipeline in one GGUF (line detector,
    /// script router, four CTC recognizers). Serves `/v1/ocr`.
    Ocria(Arc<crate::models::ocria::Model>),
    Decision(crate::models::decision::Engine),
    /// ACE-Music-V1-Flash: the language model's text route and the song
    /// route, which is the whole pipeline -- the plan, the music tokens, the
    /// diffusion transformer and the spectrogram decoder.
    AceMusic(ace_music::AceMusicBackend),
    /// Motubrain2.0-Base: the world/action transformer. It answers the
    /// world-action route and nothing else.
    WorldAction(crate::models::motubrain2::Engine),
}

impl Backend {
    /// The short name of this backend, used in the server's mode label and
    /// in the error messages that name the loaded model.
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Text(_)
            | Self::MiniCpmO(_)
            | Self::EdgeInstant(_)
            | Self::WeVisOne(_)
            | Self::AudioChat(_) => "text",
            Self::AceMusic(_) => "ace_music",
            Self::Flung(_) => "flung",
            Self::UnlimitedOcr(_) => "unlimited-ocr",
            Self::PaddleOcrVl(_) => "paddleocr_vl",
            Self::UnlimitedSvg(_) => "unlimited-svg",
            Self::Embedding(_) | Self::EmbeddingGemma(_) => "embedding",
            Self::Asr(_) => "asr",
            Self::FunAsr(_) => "funasr",
            Self::DotsScribe(_) => "dots-scribe",
            Self::HySimulMt(_) => "hy-simulmt",
            Self::Audio8(_) => "audio8",
            Self::VibeVoice(_) => "vibevoice",
            Self::CohereAsr(_) => "cohere-asr-v2",
            Self::AudioEnhancement(_) => "audio-enhancement",
            Self::Tts(_)
            | Self::TagSpeech(_)
            | Self::Pivo(_)
            | Self::UnderdogWoof(_)
            | Self::Drama3(_)
            | Self::VoxCpm2(_) => "tts",
            Self::ArkTts(_) => "arktts",
            Self::Auk(_) => "auk",
            Self::Pjit(_) => "pjit",
            Self::ImageUpscale(_) => "image-upscale",
            Self::MingImage(_) => "ming-image",
            Self::Video(_) | Self::Iris(_) | Self::AudioVideo(_) => "video-generation",
            Self::Diffusion(backend) => backend.label(),
            Self::Rerank(_) => "rerank",
            Self::Clm(_) => "clm",
            Self::Gliner2(_) => "gliner2",
            Self::Gliner2Boundary(_) => "gliner2-boundary",
            Self::Timestral(_) => "timestral",
            Self::Ocria(_) => "ocria",
            Self::Idol(_) => "idol",
            Self::Decision(_) => "decision",
            Self::WorldAction(_) => "world-action",
        }
    }

    /// The generic text payload, for the routes every text-capable
    /// backend serves (chat, completions, responses, JEV).
    fn text_backend(&self) -> Option<&TextBackend> {
        match self {
            Backend::Text(text) => Some(text),
            Backend::EdgeInstant(backend) => Some(&backend.text),
            Backend::MiniCpmO(backend) => Some(&backend.text),
            Backend::WeVisOne(wevisone) => Some(&wevisone.text),
            Backend::AudioChat(backend) => Some(&backend.text),
            Backend::AceMusic(backend) => Some(&backend.text),
            _ => None,
        }
    }

    /// EdgeInstant scores through its resident runtime even when it is
    /// started without a projector. Other media runtimes use the same scorer
    /// after startup has validated their components.
    fn uses_media_jev_runtime(&self) -> bool {
        matches!(self, Self::EdgeInstant(_))
            || self
                .text_backend()
                .is_some_and(TextBackend::has_media_capabilities)
    }

    fn omni_voice(&self) -> Option<&Arc<crate::models::minicpmo::conversation::VoiceEngine>> {
        match self {
            Self::MiniCpmO(backend) => Some(&backend.voice),
            _ => None,
        }
    }

    fn edge_voice(&self) -> Option<&Arc<crate::models::edgeinstant::Voice>> {
        match self {
            Backend::EdgeInstant(backend) => backend.voice.as_ref(),
            _ => None,
        }
    }
}

/// Text and audiovisual inference, with optional native speech output.
struct EdgeInstantBackend {
    text: TextBackend,
    voice: Option<Arc<crate::models::edgeinstant::Voice>>,
}

struct MiniCpmOBackend {
    text: TextBackend,
    voice: Arc<crate::models::minicpmo::conversation::VoiceEngine>,
}

/// WeVisOne backend: the generic text backend plus the components the
/// image prediction route needs.
struct WeVisOneBackend {
    /// Chat, completions and JEV use the generic text backend.
    text: TextBackend,
    /// The pixel decoder behind `--wevisone-decoder`, for alpha masks.
    decoder: Option<Arc<dyn TensorSource>>,
    /// Generation options for the prediction route.
    options: crate::models::wevisone_vl::PredictionOptions,
}

struct IdolBackend {
    model: Arc<crate::models::idol::Model>,
}

struct UnlimitedOcrBackend {
    model: Arc<crate::models::unlimited_ocr::Model>,
    runtime: crate::ops::TextRuntimeHandle,
}

/// Timestral backend: the 209M time-series forecaster in one GGUF, named
/// by `--model`.
///
/// The model borrows the mapped file, and the device arena it keeps is
/// worth holding on to: rebuilding it per request would re-upload every
/// weight to the GPU. So the source and the model are both leaked once
/// and stay resident, the way the rerank and CLM backends do.
struct TimestralBackend {
    model: Arc<&'static crate::models::timestral::TimestralModel<'static>>,
}

/// GLiNER2.5-Decide backend: a DeBERTa-v3 encoder with the classifier head in
/// the same GGUF, named by `--model` plus `--gliner2-decide`.  It scores a
/// caller-supplied label set, so it exposes the JEV score route and nothing
/// else.  The tokenizer is built once here; the model itself is
/// zero-copy views over the mapping and is cheap to rebuild per request.
struct Gliner2Backend {
    source: Box<dyn TensorSource>,
    tokenizer: crate::models::gliner::ModelTokenizer,
    n_threads: usize,
}

/// GLiNER2.5 BoundaryExtractor backend: the multi-task head (document pool,
/// pair scorer, classifier, abstention) in one DeBERTa-v3 GGUF, named by
/// `--model` plus `--gliner2-boundary`.
///
/// The mapping is owned here and the model is rebuilt per request from a
/// borrow of it, the same way the Decide backend does: `BoundaryModel` is
/// zero-copy views over the mapping plus a settings parse, so there is nothing
/// to cache, and no `'static` leak is needed.
struct Gliner2BoundaryBackend {
    source: Box<dyn TensorSource>,
    n_threads: usize,
}

/// CLM backend: a Qwen3 encoder plus the projection-head GGUF named by
/// `--clm-head`.  Scores candidates by cosine in projection space, so it
/// exposes the JEV score route and nothing else.
struct ClmBackend {
    /// Kept so the JEV plumbing can hand out an `Arc<dyn TensorSource>`
    /// the same way it does for `TextBackend`.
    source: Arc<dyn TensorSource>,
    /// Leaked for the same reason as `RerankBackend::model`:
    /// `Qwen3Session` wants a `&'static` model.
    model: Arc<&'static Qwen3Model>,
    /// Owned, no borrow: the loader copies the weights out.
    heads: crate::models::clm::ClmHeads,
    tokenizer: Arc<BPETokenizer>,
    prefill_batch_size: usize,
    context_length: usize,
}

/// Cross-encoder runtimes served by `/v1/rerank`.
///
/// Qwen3 uses a causal prefill plus a 2-class head (softmax yes/no), Jina
/// uses a bidirectional CLS projection, and Kreflux-Reward-9B uses the
/// Qwen3.5 trunk plus its single raw scalar reward head. Each runtime owns
/// the state it needs; the handler only supplies query/documents and sorts
/// the returned scores.
enum RerankRuntime {
    Qwen3 {
        /// Leaked to `'static` so per-request sessions borrow without
        /// re-loading the 28-layer trunk.
        model: Arc<&'static Qwen3Model>,
        tokenizer: Arc<BPETokenizer>,
    },
    Qwen35Reward(Qwen35RewardRuntime),
    JinaBertV2 {
        source: Arc<dyn TensorSource>,
        _tokenizer: Arc<BPETokenizer>,
    },
}

struct Qwen35RewardRuntime {
    source: &'static Arc<dyn TensorSource>,
    pool: Arc<ComputePool>,
    session: Mutex<crate::models::qwen35::reward::Qwen35RewardSession>,
}

struct RerankBackend {
    runtime: RerankRuntime,
    prefill_batch_size: usize,
    context_length: usize,
}

unsafe impl Send for Backend {}
unsafe impl Sync for Backend {}

struct TextBackend {
    arch: String,
    pool: Arc<ComputePool>,
    tokenizer: Arc<BPETokenizer>,
    /// `--jinja` / `--chat-template-file` for chat and template-aware JEV scorers.
    /// `Options` is `Send + Sync` (bool + PathBuf), so it can live here.
    chat_template: std::sync::Arc<crate::prompt::jinja::Options>,
    /// Chat template compiled once at load time. Dory chat always loads one,
    /// while its JEV scorers only use Jinja when requested explicitly.
    compiled_chat_template: std::sync::Arc<Option<crate::prompt::jinja::JinjaChatTemplate>>,
    prefill_batch_size: usize,
    context_length: usize,
    /// Per-arch generation adapter. `None` = arch has no adapter yet; those
    /// models still load but `/v1/chat/completions` answers 501.
    runtime: Option<crate::ops::TextRuntimeHandle>,
    /// Immutable sampling capability read at startup without locking the runtime per request.
    ///
    /// The runtime is the only authority on which per-request sampling
    /// overrides reach the sampler, so the HTTP server and the CLI derive
    /// the same decision from this one value.
    ranked_sampling: crate::ops::generation_runtime::RankedSampling,
    /// Input capabilities validated with the model's projectors at startup.
    media: Option<MediaCapabilities>,
    /// `TensorSource` for the loaded LLM. Used by the JEV scoring
    /// endpoints (`/v1/jev/score`, `/v1/jev/grouped`) so they can
    /// run the existing CLI JEV pipeline without re-loading the model
    /// from disk. The pool and tokenizer above are still derived from
    /// this source at startup; this is a duplicate handle, not a
    /// second copy of the model tensors.
    pub(crate) source: Arc<dyn TensorSource>,
    /// On-disk path of the LLM GGUF (kept for the multimodal path
    /// which takes `&Path` for the model).
    pub(crate) model_path: Option<std::path::PathBuf>,
    /// Optional multimodal vision encoder (CLIP / Qwen2.5-Omni /
    /// etc.). Required for `/v1/jev/image` / `/v1/jev/image_grouped`.
    pub(crate) mmproj: Option<Arc<dyn TensorSource>>,
    /// On-disk path of the mmproj blob (kept alongside the in-memory
    /// source because the existing multimodal CLI helper expects
    /// `&Path` for both the model and the vision encoder).
    pub(crate) mmproj_path: Option<std::path::PathBuf>,
}

impl TextBackend {
    /// Whether startup validated this model's media capabilities.
    fn has_media_capabilities(&self) -> bool {
        self.media.is_some()
    }

    fn supports_video(&self) -> bool {
        self.media.is_some_and(|media| media.video)
            || (self.mmproj.is_some()
                && crate::models::hybrid::capabilities(self.source.as_ref())
                    .video
                    .is_some())
    }
}

unsafe impl Send for TextBackend {}
unsafe impl Sync for TextBackend {}

struct EmbeddingBackend {
    source: Arc<dyn TensorSource>,
    mmproj_path: Option<PathBuf>,
    /// The thread count the embedding models run with. The server resolves
    /// `--threads` once at startup and hands it to every request: a model
    /// that clamps the count it is given (`ComputePool::new(n.max(1))`) would
    /// otherwise run single-threaded on a `0`.
    n_threads: usize,
}

/// EmbeddingGemma-2 keeps a tokenizer and, for the llama.cpp split flavor, a
/// separate mmproj. Both are immutable after startup and are expensive enough
/// that rebuilding them per request showed up directly in short-request
/// latency, so this capability owns a dedicated backend instead of growing
/// the generic embedding struct with model-specific fields.
struct EmbeddingGemmaBackend {
    source: Arc<dyn TensorSource>,
    n_threads: usize,
    mmproj_source: Option<Arc<dyn TensorSource>>,
    tokenizer: Arc<BPETokenizer>,
    flavor: TextGgufFlavor,
}

struct AsrBackend {
    runtime: Arc<AsrRuntime>,
}

struct FunAsrBackend {
    runtime: Arc<crate::models::funasr::model::FunAsrRuntime>,
    language: Option<String>,
    max_tokens: usize,
    prefill_batch_size: usize,
    repetition_penalty: f32,
}

/// The dots.scribe-mini backend: the speaker-attributed transcription
/// runtime, plus the options the requests use.
struct DotsScribeBackend {
    runtime: Arc<crate::models::dots_scribe::runtime::ScribeRuntime>,
    max_new_tokens: usize,
    text_guard: bool,
    json_grammar: bool,
}

/// The VibeVoice ASR backend: a `qwen2` decoder plus a `clip` mmproj that
/// carries the `vibevoice_asr` projector. The model is kept resident and the
/// requests borrow it, so the weights are uploaded once.
struct VibeVoiceBackend {
    model: Arc<crate::models::vibevoice_asr::generate::VibeVoiceAsrModel>,
    options: crate::models::vibevoice_asr::generate::TranscribeOptions,
    /// The streaming checkpoint transcribes chunk by chunk; the offline one
    /// makes a single pass over the utterance. The mmproj metadata says
    /// which, so the backend does not have to be told.
    streaming: bool,
}

struct HySimulMtBackend {
    runtime: Arc<crate::models::hy_simulmt::HySimulMt>,
    language: String,
    prompt: Option<String>,
    max_tokens: usize,
    max_context: usize,
    prefill_batch_size: usize,
    kv_format: KvFormat,
}

/// Audio8 ASR backend: a single-model Voxtral-Realtime GGUF that bundles the
/// audio tower and Qwen2 text decoder. Same wiring as `RerankBackend` —
/// encoder/decoder are leaked to `'static` so per-request
/// `StreamingTranscriber`s can borrow from them for the server lifetime.
struct Audio8Backend {
    encoder: Arc<&'static crate::models::audio8::Audio8Encoder>,
    decoder: Arc<&'static crate::models::audio8::text::Audio8TextDecoder>,
    tokenizer: Arc<BPETokenizer>,
    specials: crate::models::audio8::streaming::SpecialTokens,
    language: &'static str,
    max_tokens: usize,
    /// The tower and the decoder share one compute pool, and
    /// `ComputePool::compute` publishes its closure through shared atomics,
    /// so two concurrent transcriptions would overwrite each other's work.
    /// The lock serializes them, which is what lets the pool have more than
    /// one thread.
    compute_lock: Arc<std::sync::Mutex<()>>,
}

/// Cohere Transcribe 2: a self-contained FastConformer encoder and
/// encoder-decoder Transformer. The model owns its tokenizer and audio
/// front end, so the backend only carries request defaults and the compute
/// lock that serializes access to the shared compute pool.
struct CohereAsrBackend {
    model: Arc<crate::models::cohere_asr_v2::Model>,
    language: Option<String>,
    transcript_mode: String,
    max_tokens: Option<usize>,
    compute_lock: Arc<std::sync::Mutex<()>>,
}

struct TtsBackend {
    talker: Arc<Qwen3TtsTalker>,
    mmproj: Arc<dyn TensorSource>,
    language: &'static str,
    temperature: f32,
    max_tokens: usize,
}

// =============================================================================
// HTTP request/response shapes (subset of OpenAI)
// =============================================================================

#[derive(Serialize)]
struct ModelsResponse {
    object: String,
    data: Vec<ModelInfo>,
}

#[derive(Serialize)]
struct ModelInfo {
    id: String,
    object: String,
    created: u64,
    owned_by: String,
}

#[derive(Deserialize)]
struct EmbeddingRequest {
    #[serde(default)]
    model: Option<String>,
    /// Text inputs for the text-only embedding path. Optional when
    /// `audio`/`image`/`video` is present (multimodal path).
    /// Also accepts the OpenAI content-list form the llama.cpp server uses
    /// (`[{"content": [{"type": "image_url", ...}, {"type": "text", ...}]}]`):
    /// each object produces one embedding and its media blocks are folded
    /// into the same `image`/`audio`/`video` fields used below.
    #[serde(default)]
    input: Option<serde_json::Value>,
    #[serde(default)]
    encoding_format: Option<String>,
    /// Optional base64-encoded audio bytes for multimodal embedding
    /// (jina-v5-omni / qwen3-omni with audio mmproj). When present,
    /// the server routes through `run_omni_embedding` instead of the
    /// text-only path. The byte payload may be raw audio (decoded by
    /// `ffmpeg` via the same WAV/MP3/FLAC/OGG/M4A/OPUS path as the
    /// CLI `--audio` flag).
    #[serde(default)]
    audio: Option<String>,
    /// Same as `Optional base64-encoded image for multimodal
    /// embedding. Accepts raw image bytes (jpg/png/webp/...).
    #[serde(default)]
    image: Option<String>,
    /// Optional base64-encoded video bytes. Decoded by ffprobe/ffmpeg.
    #[serde(default)]
    video: Option<String>,
    /// Optional prompt string used as the LLM-side system turn for
    /// multimodal embedding (e.g. "Query: ..." vs "Respond this
    /// document ..."). Defaults to "" when omitted.
    #[serde(default)]
    prompt: Option<String>,
}

/// One normalized `/v1/embeddings` input once the top-level `image`/`audio`/
/// `video` fields and the OpenAI content-list form are folded together.
#[derive(Debug)]
enum EmbeddingItem {
    Text(String),
    Media {
        prompt: String,
        /// Media bytes as base64; decoded by the compute worker. Kept as
        /// the payload string (with any `data:<mime>;base64,` prefix
        /// stripped) so every source shape shares one decode path.
        image: Option<String>,
        audio: Option<String>,
        video: Option<String>,
    },
}

/// The base64 payload of a `data:<mime>;base64,<payload>` URL (or a bare
/// base64 blob) as a string, matching what `/v1/embeddings` already decodes.
fn data_url_base64(source: &str) -> Result<String, String> {
    let source = source.trim();
    if source.starts_with("http://") || source.starts_with("https://") {
        return Err(
            "remote URLs are not supported; send a base64 data URL (data:<mime>;base64,...)".into(),
        );
    }
    if let Some(rest) = source.strip_prefix("data:") {
        let (header, body) = rest
            .split_once(',')
            .ok_or("malformed data URL: missing comma")?;
        if !header.contains(";base64") {
            return Err("only base64 data URLs are supported (data:<mime>;base64,<data>)".into());
        }
        Ok(body.to_string())
    } else {
        Ok(source.to_string())
    }
}

/// Parse one OpenAI content-list object (`{"content": ...}`) into an
/// [`EmbeddingItem`]. A `content` string is text; an array is scanned for
/// `text`, `image_url`, `video_url` and `input_audio` blocks. Media-bearing
/// items become a single-media [`EmbeddingItem::Media`].
fn content_list_item(item: &serde_json::Value) -> Result<EmbeddingItem, String> {
    let object = match item {
        serde_json::Value::String(text) => {
            return Ok(EmbeddingItem::Text(text.clone()));
        }
        value => value.as_object().ok_or_else(|| {
            "embedding input must be a string or an object with a content field".to_string()
        })?,
    };
    let content = object
        .get("content")
        .ok_or_else(|| "embedding input object requires a content field".to_string())?;
    let mut prompt = String::new();
    let mut image = None;
    let mut audio = None;
    let mut video = None;
    match content {
        serde_json::Value::String(text) => prompt.push_str(text),
        serde_json::Value::Array(blocks) => {
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .ok_or("content block requires a type")?;
                match kind {
                    "text" => {
                        if let Some(text) = block.get("text").and_then(serde_json::Value::as_str) {
                            prompt.push_str(text);
                        }
                    }
                    "image_url" => {
                        let url = block
                            .get("image_url")
                            .and_then(|v| v.get("url").or(Some(v)))
                            .and_then(serde_json::Value::as_str)
                            .ok_or("image_url block requires a string url")?;
                        image = Some(data_url_base64(url)?);
                    }
                    "video_url" => {
                        let url = block
                            .get("video_url")
                            .and_then(|v| v.get("url").or(Some(v)))
                            .and_then(serde_json::Value::as_str)
                            .ok_or("video_url block requires a string url")?;
                        video = Some(data_url_base64(url)?);
                    }
                    "input_audio" => {
                        let data = block
                            .get("input_audio")
                            .and_then(|v| v.get("data"))
                            .and_then(serde_json::Value::as_str)
                            .ok_or("input_audio block requires base64 data")?;
                        audio = Some(data.to_string());
                    }
                    other => {
                        return Err(format!(
                            "unsupported content block type {other:?}; only text, image_url, \
                             video_url and input_audio are supported"
                        ));
                    }
                }
            }
        }
        _ => return Err("content must be a string or an array of content blocks".into()),
    }
    if image.is_some() || audio.is_some() || video.is_some() {
        Ok(EmbeddingItem::Media {
            prompt,
            image,
            audio,
            video,
        })
    } else {
        Ok(EmbeddingItem::Text(prompt))
    }
}

/// Normalize a `/v1/embeddings` request into one [`EmbeddingItem`] per
/// returned vector. The top-level `image`/`audio`/`video` fields win over
/// `input`; otherwise `input` may be a string, an array of strings, or an
/// array of OpenAI content-list objects.
fn parse_embedding_items(req: &EmbeddingRequest) -> Result<Vec<EmbeddingItem>, String> {
    if req.audio.is_some() || req.image.is_some() || req.video.is_some() {
        return Ok(vec![EmbeddingItem::Media {
            prompt: req.prompt.clone().unwrap_or_default(),
            image: req.image.clone(),
            audio: req.audio.clone(),
            video: req.video.clone(),
        }]);
    }
    let Some(input) = &req.input else {
        return Err("embedding input is required when audio/image/video are not set".into());
    };
    match input {
        serde_json::Value::String(text) => Ok(vec![EmbeddingItem::Text(text.clone())]),
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                return Ok(vec![]);
            }
            items.iter().map(content_list_item).collect()
        }
        _ => Err("embedding input must be string or array of strings or content list".into()),
    }
}

#[derive(Serialize)]
struct EmbeddingResponse {
    object: String,
    data: Vec<EmbeddingObject>,
    model: String,
    usage: EmbeddingUsage,
}

#[derive(Serialize)]
struct EmbeddingObject {
    object: String,
    embedding: Vec<f32>,
    index: usize,
}

#[derive(Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Deserialize)]
struct TranscriptionRequest {
    #[serde(default)]
    model: Option<String>,
    /// Base64-encoded WAV bytes (for the JSON endpoint).
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    language: Option<String>,
    /// Cohere Transcribe 2 only: `verbatim` (default) or `clean`.
    #[serde(default)]
    transcript_mode: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    /// Cap on newly generated tokens for Cohere Transcribe 2 and FunASR.
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct TranscriptionResponse {
    text: String,
}

/// The response of a transcription with the word times.
#[derive(Serialize)]
struct VerboseTranscriptionResponse {
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<TranscriptionWord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    alignment_error: Option<String>,
}

#[derive(Serialize)]
struct TranscriptionWord {
    word: String,
    start: f32,
    end: f32,
}

#[derive(Deserialize)]
struct SpeechRequest {
    model: String,
    input: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

// =============================================================================
// Helpers
// =============================================================================

// =============================================================================
// Routes
// =============================================================================

async fn health() -> &'static str {
    "ok"
}

async fn list_models(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: state.model_name.clone(),
            object: "model".to_string(),
            created: 0,
            owned_by: "local".to_string(),
        }],
    })
}

async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> impl IntoResponse {
    let (source, mmproj_path, n_threads, gemma_flavor, gemma_tokenizer, gemma_mmproj) =
        match state.model.as_ref() {
            Backend::Embedding(backend) => (
                backend.source.clone(),
                backend.mmproj_path.clone(),
                backend.n_threads,
                None,
                None,
                None,
            ),
            Backend::EmbeddingGemma(backend) => (
                backend.source.clone(),
                None,
                backend.n_threads,
                Some(backend.flavor),
                Some(backend.tokenizer.clone()),
                backend.mmproj_source.clone(),
            ),
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: "Server is not running an embedding model".into(),
                    }),
                )
                    .into_response();
            }
        };
    let items = match parse_embedding_items(&req) {
        Ok(value) => value,
        Err(error) => {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    };
    let bge_visual = gemma_flavor.is_none() && crate::models::bge_vl::is_visual(source.as_ref());
    let mut has_media = false;
    for item in &items {
        let EmbeddingItem::Media {
            image,
            audio,
            video,
            ..
        } = item
        else {
            continue;
        };
        has_media = true;
        if let Some(flavor) = gemma_flavor {
            if let Err(error) = embeddinggemma2::validate_media_kinds(
                flavor,
                image.is_some(),
                audio.is_some(),
                video.is_some(),
            ) {
                return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
            }
            continue;
        }
        if bge_visual && (audio.is_some() || video.is_some()) {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "BGE visual embedding accepts an image".into(),
                }),
            )
                .into_response();
        }
        let media_count = usize::from(audio.is_some())
            + usize::from(image.is_some())
            + usize::from(video.is_some());
        if media_count != 1 {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "Exactly one of audio/image/video may be set per request".into(),
                }),
            )
                .into_response();
        }
    }
    let missing_mmproj = match gemma_flavor {
        Some(TextGgufFlavor::Google) => false,
        Some(TextGgufFlavor::LlamaCpp) => gemma_mmproj.is_none(),
        None => !bge_visual && mmproj_path.is_none(),
    };
    if has_media && missing_mmproj {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Multimodal embedding requires --mmproj on server startup".into(),
            }),
        )
            .into_response();
    }
    let result = match compute_task(state.compute, move || {
        let mut data = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let embedding = match item {
                EmbeddingItem::Text(prompt) => match gemma_tokenizer.as_deref() {
                    Some(tokenizer) => {
                        crate::models::embeddinggemma2::compute_embedding_with_tokenizer(
                            source.as_ref(),
                            prompt,
                            n_threads,
                            tokenizer,
                        )?
                    }
                    None => compute_embedding(source.as_ref(), prompt, n_threads)?,
                },
                EmbeddingItem::Media {
                    prompt,
                    image,
                    audio,
                    video,
                } => {
                    let media_b64 =
                        audio.as_ref().or(image.as_ref()).or(video.as_ref()).ok_or(
                            "multimodal embedding requires an image, audio or video input",
                        )?;
                    let ext = if audio.is_some() {
                        "wav"
                    } else if image.is_some() {
                        "jpg"
                    } else {
                        "mp4"
                    };
                    let temp_path = std::env::temp_dir().join(format!(
                        "rmi-media-{}-{}.{}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos())
                            .unwrap_or(0),
                        index,
                        ext
                    ));
                    let bytes = base64::engine::general_purpose::STANDARD
                        .decode(media_b64.trim())
                        .map_err(|error| format!("Invalid base64 media payload: {error}"))?;
                    std::fs::write(&temp_path, &bytes)
                        .map_err(|error| format!("Failed to write media temp file: {error}"))?;
                    let result = (|| -> Result<Vec<f32>, String> {
                        let image_path = image.as_ref().map(|_| temp_path.as_path());
                        let video_path = video.as_ref().map(|_| temp_path.as_path());
                        let audio_path = audio.as_ref().map(|_| temp_path.as_path());
                        match gemma_flavor {
                            Some(TextGgufFlavor::Google) => {
                                let tokenizer = gemma_tokenizer
                                    .as_deref()
                                    .ok_or("EmbeddingGemma tokenizer was not initialized")?;
                                embeddinggemma2::compute_media_embedding_with_tokenizer(
                                    source.clone(),
                                    image_path,
                                    audio_path,
                                    prompt,
                                    n_threads,
                                    tokenizer,
                                )
                            }
                            Some(TextGgufFlavor::LlamaCpp) => {
                                let tokenizer = gemma_tokenizer
                                    .as_deref()
                                    .ok_or("EmbeddingGemma tokenizer was not initialized")?;
                                let mmproj = gemma_mmproj
                                    .clone()
                                    .ok_or("Multimodal embedding requires --mmproj")?;
                                embeddinggemma2::compute_media_embedding_mmproj_with_tokenizer(
                                    source.clone(),
                                    mmproj,
                                    image_path,
                                    prompt,
                                    n_threads,
                                    tokenizer,
                                )
                            }
                            None if bge_visual => crate::models::bge_vl::compute_embedding(
                                source.as_ref(),
                                prompt,
                                image_path,
                                0,
                            ),
                            None => crate::app::run_omni_embedding(
                                source.as_ref(),
                                mmproj_path
                                    .as_deref()
                                    .ok_or("Multimodal embedding requires --mmproj")?,
                                image_path,
                                video_path,
                                audio_path,
                                prompt,
                                0,
                            ),
                        }
                    })();
                    let _ = std::fs::remove_file(&temp_path);
                    result?
                }
            };
            data.push(EmbeddingObject {
                object: "embedding".to_string(),
                embedding,
                index,
            });
        }
        Ok::<_, String>(data)
    })
    .await
    {
        Ok(Ok(data)) => data,
        Ok(Err(error)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse { error }),
            )
                .into_response();
        }
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("embedding worker failed: {error}"),
                }),
            )
                .into_response();
        }
    };
    let total_tokens: usize = result.len();
    let response = EmbeddingResponse {
        object: "list".to_string(),
        data: result,
        model: state.model_name.clone(),
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    };
    (StatusCode::OK, Json(response)).into_response()
}

async fn transcriptions(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> impl IntoResponse {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut language: Option<String> = None;
    let mut transcript_mode: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut response_format: Option<String> = None;
    let mut temperature: Option<f32> = None;
    let mut max_tokens: Option<usize> = None;
    loop {
        let field = match multipart.next_field().await {
            Ok(Some(value)) => value,
            Ok(None) => break,
            Err(error) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: format!("multipart error: {error}"),
                    }),
                )
                    .into_response();
            }
        };
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => match field.bytes().await {
                Ok(bytes) => file_bytes = Some(bytes.to_vec()),
                Err(error) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("failed to read upload: {error}"),
                        }),
                    )
                        .into_response();
                }
            },
            "language" => match field.text().await {
                Ok(text) => language = Some(text),
                Err(error) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("multipart error: {error}"),
                        }),
                    )
                        .into_response();
                }
            },
            "transcript_mode" => match field.text().await {
                Ok(text) => transcript_mode = Some(text),
                Err(error) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("multipart error: {error}"),
                        }),
                    )
                        .into_response();
                }
            },
            "prompt" => match field.text().await {
                Ok(text) => prompt = Some(text),
                Err(error) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("multipart error: {error}"),
                        }),
                    )
                        .into_response();
                }
            },
            "response_format" | "temperature"
                if matches!(
                    state.model.as_ref(),
                    Backend::HySimulMt(_) | Backend::CohereAsr(_) | Backend::FunAsr(_)
                ) =>
            {
                let text = match field.text().await {
                    Ok(text) => text,
                    Err(error) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(ErrorResponse {
                                error: format!("multipart error: {error}"),
                            }),
                        )
                            .into_response();
                    }
                };
                if name == "response_format" {
                    response_format = Some(text);
                } else {
                    match text.parse() {
                        Ok(value) => temperature = Some(value),
                        Err(_) => {
                            return (
                                StatusCode::BAD_REQUEST,
                                Json(ErrorResponse {
                                    error: "temperature must be a number".into(),
                                }),
                            )
                                .into_response();
                        }
                    }
                }
            }
            "max_tokens" => match field.text().await.ok().and_then(|text| text.parse().ok()) {
                Some(value) => max_tokens = Some(value),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: "max_tokens must be a positive integer".into(),
                        }),
                    )
                        .into_response();
                }
            },
            _ => {
                let _ = field.bytes().await;
            }
        }
    }
    let wav = match file_bytes {
        Some(bytes) => bytes,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "missing 'file' field".into(),
                }),
            )
                .into_response();
        }
    };
    if matches!(state.model.as_ref(), Backend::HySimulMt(_)) {
        if let Err(error) = hy_transcription_options(response_format.as_deref(), temperature) {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if matches!(state.model.as_ref(), Backend::CohereAsr(_)) {
        if let Err(error) =
            cohere_transcription_options(response_format.as_deref(), temperature, prompt.as_deref())
        {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if matches!(state.model.as_ref(), Backend::FunAsr(_)) {
        if let Err(error) = funasr_transcription_options(
            response_format.as_deref(),
            temperature,
            prompt.as_deref(),
            language.as_deref(),
            max_tokens,
        ) {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if transcript_mode.is_some() && !matches!(state.model.as_ref(), Backend::CohereAsr(_)) {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "transcript_mode is only supported by Cohere Transcribe 2".into(),
            }),
        )
            .into_response();
    }
    if max_tokens.is_some()
        && !matches!(
            state.model.as_ref(),
            Backend::CohereAsr(_) | Backend::FunAsr(_)
        )
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "max_tokens is only supported by Cohere Transcribe 2 and FunASR".into(),
            }),
        )
            .into_response();
    }
    do_transcribe(
        &state,
        wav,
        language,
        prompt,
        transcript_mode,
        max_tokens,
        response_format,
    )
    .await
}

async fn transcriptions_json(
    State(state): State<AppState>,
    Json(req): Json<TranscriptionRequest>,
) -> impl IntoResponse {
    let input = match req.input.as_deref() {
        Some(value) => value,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: "JSON transcription requires 'input' (base64 WAV)".into(),
                }),
            )
                .into_response();
        }
    };
    let wav = match base64::engine::general_purpose::STANDARD.decode(input.trim()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: format!("base64 decode failed: {error}"),
                }),
            )
                .into_response();
        }
    };
    if matches!(state.model.as_ref(), Backend::HySimulMt(_)) {
        if let Err(error) =
            hy_transcription_options(req.response_format.as_deref(), req.temperature)
        {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if matches!(state.model.as_ref(), Backend::CohereAsr(_)) {
        if let Err(error) = cohere_transcription_options(
            req.response_format.as_deref(),
            req.temperature,
            req.prompt.as_deref(),
        ) {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if matches!(state.model.as_ref(), Backend::FunAsr(_)) {
        if let Err(error) = funasr_transcription_options(
            req.response_format.as_deref(),
            req.temperature,
            req.prompt.as_deref(),
            req.language.as_deref(),
            req.max_tokens,
        ) {
            return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
        }
    }
    if req.transcript_mode.is_some() && !matches!(state.model.as_ref(), Backend::CohereAsr(_)) {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "transcript_mode is only supported by Cohere Transcribe 2".into(),
            }),
        )
            .into_response();
    }
    if req.max_tokens.is_some()
        && !matches!(
            state.model.as_ref(),
            Backend::CohereAsr(_) | Backend::FunAsr(_)
        )
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "max_tokens is only supported by Cohere Transcribe 2 and FunASR".into(),
            }),
        )
            .into_response();
    }
    do_transcribe(
        &state,
        wav,
        req.language,
        req.prompt,
        req.transcript_mode,
        req.max_tokens,
        req.response_format,
    )
    .await
}

fn hy_transcription_options(
    response_format: Option<&str>,
    temperature: Option<f32>,
) -> Result<(), String> {
    if response_format.is_some_and(|format| format != "json") {
        return Err("Hy-SimulMT supports response_format=json only".into());
    }
    if temperature.is_some_and(|value| value != 0.0) {
        return Err("Hy-SimulMT requires greedy decoding (temperature 0)".into());
    }
    Ok(())
}

fn funasr_transcription_options(
    response_format: Option<&str>,
    temperature: Option<f32>,
    prompt: Option<&str>,
    language: Option<&str>,
    max_tokens: Option<usize>,
) -> Result<(), String> {
    if response_format.is_some_and(|format| format != "json") {
        return Err("FunASR supports response_format=json only".into());
    }
    if temperature.is_some_and(|value| value != 0.0) {
        return Err("FunASR requires greedy decoding (temperature 0)".into());
    }
    if prompt.is_some_and(|value| !value.trim().is_empty()) {
        return Err("FunASR supports language hints via language, not prompt".into());
    }
    if max_tokens.is_some_and(|value| value == 0 || value > 40960) {
        return Err("FunASR max_tokens must be within 1..=40960".into());
    }
    crate::models::funasr::model::transcription_prompt(language)?;
    Ok(())
}

fn cohere_transcription_options(
    response_format: Option<&str>,
    temperature: Option<f32>,
    prompt: Option<&str>,
) -> Result<(), String> {
    if response_format.is_some_and(|format| format != "json" && format != "verbose_json") {
        return Err(
            "Cohere Transcribe 2 supports response_format=json or verbose_json only".into(),
        );
    }
    if temperature.is_some_and(|value| value != 0.0) {
        return Err("Cohere Transcribe 2 requires greedy decoding (temperature 0)".into());
    }
    if prompt.is_some_and(|value| !value.trim().is_empty()) {
        return Err(
            "Cohere Transcribe 2 does not accept a prompt; use language and transcript_mode".into(),
        );
    }
    Ok(())
}

/// Shared transcription worker: branches on backend type so a single
/// call site covers Qwen3-VL ASR, Voxtral Realtime, and Hy-SimulMT.
async fn do_transcribe(
    state: &AppState,
    wav: Vec<u8>,
    language: Option<String>,
    prompt: Option<String>,
    transcript_mode: Option<String>,
    max_tokens: Option<usize>,
    response_format: Option<String>,
) -> axum::response::Response {
    match state.model.as_ref() {
        Backend::FunAsr(backend) => {
            let runtime = Arc::clone(&backend.runtime);
            let language = language.or_else(|| backend.language.clone());
            let max_tokens = max_tokens.unwrap_or(backend.max_tokens);
            let batch = backend.prefill_batch_size;
            let penalty = backend.repetition_penalty;
            let result = match hy_transcription_task(
                state.compute,
                state.generation_slot.clone(),
                move || {
                    let samples =
                        crate::models::funasr::model::decode_wav(&wav, Some(30 * 16_000))?;
                    runtime.transcribe(&samples, language.as_deref(), max_tokens, batch, penalty)
                },
            ) {
                Ok(task) => task.await,
                Err(_) => {
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(ErrorResponse {
                            error: "FunASR is processing another audio request".into(),
                        }),
                    )
                        .into_response()
                }
            };
            match result {
                Ok(Ok(text)) => {
                    (StatusCode::OK, Json(TranscriptionResponse { text })).into_response()
                }
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("FunASR worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::Asr(backend) => {
            let options = asr_transcription_options(language.clone(), prompt.clone());
            let runtime = backend.runtime.clone();
            let wav = wav;
            let result = compute_task(state.compute, move || {
                runtime.transcribe_wav(&wav, &options)
            })
            .await;
            match result {
                Ok(Ok(value)) => (
                    StatusCode::OK,
                    Json(TranscriptionResponse { text: value.text }),
                )
                    .into_response(),
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse {
                        error: error.to_string(),
                    }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("asr worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::DotsScribe(backend) => {
            let runtime = backend.runtime.clone();
            let options = crate::models::dots_scribe::runtime::ScribeOptions {
                max_new_tokens: backend.max_new_tokens,
                text_guard: backend.text_guard,
                json_grammar: backend.json_grammar,
            };
            let wav = wav;
            let result = compute_task(state.compute, move || {
                runtime.transcribe_wav(&wav, &options)
            })
            .await;
            match result {
                Ok(Ok(value)) => (
                    StatusCode::OK,
                    Json(TranscriptionResponse {
                        text: value.to_json(),
                    }),
                )
                    .into_response(),
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("dots.scribe worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::HySimulMt(backend) => {
            let runtime = backend.runtime.clone();
            let language = language.unwrap_or_else(|| backend.language.clone());
            let prompt = prompt.or_else(|| backend.prompt.clone());
            let max_tokens = backend.max_tokens;
            let max_context = backend.max_context;
            let batch = backend.prefill_batch_size;
            let kv_format = backend.kv_format;
            let result = match hy_transcription_task(
                state.compute,
                state.generation_slot.clone(),
                move || {
                    let samples = crate::ops::audio::frontend::decode_pcm16_wav(&wav)
                        .map_err(|error| format!("Hy-SimulMT WAV: {error:?}"))?;
                    runtime.translate(
                        &samples,
                        &language,
                        prompt.as_deref(),
                        max_tokens,
                        max_context,
                        batch,
                        kv_format,
                    )
                },
            ) {
                Ok(task) => task.await,
                Err(_) => {
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(ErrorResponse {
                            error: "Hy-SimulMT is processing another audio request".into(),
                        }),
                    )
                        .into_response();
                }
            };
            match result {
                Ok(Ok(value)) => (
                    StatusCode::OK,
                    Json(TranscriptionResponse { text: value.text }),
                )
                    .into_response(),
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Hy-SimulMT worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::Audio8(backend) => {
            let encoder = backend.encoder.clone();
            let decoder = backend.decoder.clone();
            let specials = backend.specials.clone();
            let tokenizer = backend.tokenizer.clone();
            let compute_lock = backend.compute_lock.clone();
            let max_tokens = backend.max_tokens;
            let default_language = backend.language.to_string();
            let language = language.unwrap_or(default_language);
            let result = compute_task(state.compute, move || {
                let _guard = compute_lock
                    .lock()
                    .map_err(|_| "Audio8 compute lock poisoned".to_string())?;
                let samples = audio8_streaming::decode_samples(&wav)?;
                let stream = audio8_streaming::Schedule::new().padded_stream(&samples);
                let language_token = specials.language(&language)?;
                let mut transcriber = audio8_streaming::StreamingTranscriber::new(
                    &*encoder,
                    &*decoder,
                    stream,
                    specials,
                    language_token,
                    max_tokens,
                )?;
                while transcriber.next_chunk()?.is_some() {}
                let visible = transcriber.finish();
                Ok::<_, String>(tokenizer.decode(&visible, false))
            })
            .await;
            match result {
                Ok(Ok(text)) => {
                    (StatusCode::OK, Json(TranscriptionResponse { text })).into_response()
                }
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("audio8 worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::CohereAsr(backend) => {
            if prompt.is_some_and(|value| !value.trim().is_empty()) {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error:
                            "Cohere Transcribe 2 does not accept a prompt; use language and transcript_mode"
                                .into(),
                    }),
                )
                    .into_response();
            }
            let model = Arc::clone(&backend.model);
            let verbose = response_format.as_deref() == Some("verbose_json");
            let options = crate::models::cohere_asr_v2::TranscribeOptions {
                language: language.or_else(|| backend.language.clone()),
                transcript_mode: transcript_mode.unwrap_or_else(|| backend.transcript_mode.clone()),
                max_tokens: max_tokens.or(backend.max_tokens),
                timestamps: verbose,
            };
            if let Err(error) = crate::models::cohere_asr_v2::validate_transcribe_options(&options)
            {
                return (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })).into_response();
            }
            let compute_lock = Arc::clone(&backend.compute_lock);
            let result = compute_task(state.compute, move || {
                let _guard = compute_lock
                    .lock()
                    .map_err(|_| "Cohere Transcribe 2 compute lock poisoned".to_string())?;
                let samples = crate::ops::audio::frontend::decode_pcm16_wav(&wav)
                    .map_err(|error| format!("Cohere Transcribe 2 WAV: {error:?}"))?;
                model.transcribe(&samples, &options)
            })
            .await;
            match result {
                Ok(Ok(value)) => {
                    let words = verbose.then(|| {
                        value
                            .words
                            .iter()
                            .map(|word| TranscriptionWord {
                                word: word.text.clone(),
                                start: word.start,
                                end: word.end,
                            })
                            .collect()
                    });
                    (
                        StatusCode::OK,
                        Json(VerboseTranscriptionResponse {
                            text: value.text,
                            words,
                            alignment_error: value.alignment_error,
                        }),
                    )
                        .into_response()
                }
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("cohere asr worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        Backend::VibeVoice(backend) => {
            let model = backend.model.clone();
            let mut transcribe_options = backend.options.clone();
            // The request's `prompt` is the hotwords line, the same field the
            // CLI's `--prompt` fills.
            if let Some(prompt) = prompt.filter(|value| !value.trim().is_empty()) {
                transcribe_options.context_info = Some(prompt);
            }
            let streaming = backend.streaming;
            let result = compute_task(state.compute, move || {
                let decoded = crate::ops::audio::frontend::decode_pcm16_wav_any(&wav)
                    .map_err(|error| format!("VibeVoice WAV: {error:?}"))?;
                let mono: Vec<f32> = if decoded.channels == 1 {
                    decoded.samples
                } else {
                    decoded
                        .samples
                        .chunks_exact(decoded.channels as usize)
                        .map(|frame| {
                            frame.iter().map(|&sample| f64::from(sample)).sum::<f64>()
                                / frame.len() as f64
                        })
                        .map(|value| value as f32)
                        .collect()
                };
                if streaming {
                    crate::models::vibevoice_asr::generate::transcribe_streaming(
                        &model,
                        &mono,
                        decoded.sample_rate as usize,
                        &transcribe_options,
                        |_, _, _| {},
                    )
                } else {
                    crate::models::vibevoice_asr::generate::transcribe_offline(
                        &model,
                        &mono,
                        decoded.sample_rate as usize,
                        &transcribe_options,
                    )
                }
            })
            .await;
            match result {
                Ok(Ok(text)) => {
                    (StatusCode::OK, Json(TranscriptionResponse { text })).into_response()
                }
                Ok(Err(error)) => (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(ErrorResponse { error }),
                )
                    .into_response(),
                Err(error) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("vibevoice worker failed: {error}"),
                    }),
                )
                    .into_response(),
            }
        }
        _ => (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Server is not running an ASR model".into(),
            }),
        )
            .into_response(),
    }
}

fn asr_transcription_options(
    language: Option<String>,
    prompt: Option<String>,
) -> TranscriptionOptions {
    TranscriptionOptions {
        language,
        prompt,
        max_new_tokens: 256,
    }
}

async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> impl IntoResponse {
    let Backend::Tts(backend) = state.model.as_ref() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Server is not running a TTS model".into(),
            }),
        )
            .into_response();
    };
    let ref_wav_bytes: Option<Vec<u8>> = match req.voice.as_deref() {
        None | Some("") => None,
        Some(voice) => {
            if let Some(path) = voice.strip_prefix("file://") {
                match std::fs::read(path) {
                    Ok(bytes) => Some(bytes),
                    Err(error) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(ErrorResponse {
                                error: format!("failed to read reference voice: {error}"),
                            }),
                        )
                            .into_response();
                    }
                }
            } else if voice.starts_with("data:") {
                match encoding::decode_data_url(voice) {
                    Ok(decoded) => Some(decoded.bytes),
                    Err(error) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(ErrorResponse {
                                error: format!("voice base64 decode failed: {error}"),
                            }),
                        )
                            .into_response();
                    }
                }
            } else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: "voice must be file://path or data:audio/wav;base64,...".into(),
                    }),
                )
                    .into_response();
            }
        }
    };
    let talker = backend.talker.clone();
    let mmproj = backend.mmproj.clone();
    let language = backend.language;
    let temperature = backend.temperature;
    let max_tokens = backend.max_tokens;
    let input = req.input.clone();
    let wav_bytes = match compute_task(state.compute, move || -> Result<Vec<u8>, String> {
        let speaker = if let Some(wav) = ref_wav_bytes.as_deref() {
            let mel = reference_wav_to_mel(wav)?;
            Some(Qwen3TtsSpeakerEncoder::from_source(mmproj.as_ref())?.encode(&mel)?)
        } else {
            None
        };
        let prompt = talker.prepare_prompt(&input, language, speaker.as_deref())?;
        let predictor = CodePredictor::from_source(mmproj.as_ref())?;
        let decoder = Code2WavDecoder::from_source(mmproj.as_ref(), talker.pool())?;
        let frames = synthesize_tts_frames(&talker, &predictor, &prompt, max_tokens, temperature)?;
        let waveform = decoder.decode(&frames)?;
        encode_wav_pcm16_channels(&waveform, WAVEFORM_SAMPLE_RATE, 1)
    })
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(ErrorResponse { error }),
            )
                .into_response();
        }
        Err(error) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("tts worker failed: {error}"),
                }),
            )
                .into_response();
        }
    };
    let content_type = match req.response_format.as_deref() {
        Some("pcm") => "audio/pcm",
        _ => "audio/wav",
    };
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, content_type)],
        wav_bytes,
    )
        .into_response()
}

fn synthesize_tts_frames(
    talker: &Qwen3TtsTalker,
    predictor: &CodePredictor,
    prompt: &TtsPrompt,
    max_frames: usize,
    temperature: f32,
) -> Result<Vec<[u32; 16]>, String> {
    let mut session = TtsSession::new(talker)?;
    session.prefill_prompt(prompt)?;
    let mut frames = Vec::with_capacity(max_frames);
    let mut rng = rand::thread_rng();
    let mut next_semantic = session.sample_semantic(temperature, &mut rng)?;
    for frame_index in 0..max_frames {
        let Some(semantic) = next_semantic else {
            break;
        };
        let hidden = session.hidden_state().to_vec();
        let (frame, mut feedback) =
            predictor.predict_frame(&hidden, semantic, predictor_top_k(temperature), &mut rng)?;
        let overlay = &prompt.overlay[frame_index.min(prompt.overlay.len() - 1)];
        if feedback.len() != overlay.len() {
            return Err(format!(
                "TTS feedback length {} != overlay length {}",
                feedback.len(),
                overlay.len()
            ));
        }
        for (value, text) in feedback.iter_mut().zip(overlay) {
            *value += *text;
        }
        let position = prompt
            .positions
            .len()
            .checked_add(frame_index)
            .ok_or_else(|| "TTS frame position overflow".to_string())?;
        session.forward_step_with_embedding(&feedback, [position; 4])?;
        next_semantic = session.sample_semantic(temperature, &mut rng)?;
        frames.push(frame);
    }
    Ok(frames)
}

// =============================================================================
// Text generation
// =============================================================================

// =============================================================================
// Backend construction
// =============================================================================

/// The MiniMax-H3 backend, built in its own frame.
///
/// `build_backend` materializes a whole `Backend` per branch, and the enum
/// is 34 KB. The frame it gets in a debug build is already at the limit a
/// test thread has, so the H3 branch builds its payload in a helper
/// instead of adding a slot to the caller's frame.
fn build_audio_video_backend(
    options: &CliOptions,
    source: Box<dyn TensorSource>,
) -> Result<Arc<Backend>, String> {
    Ok(Arc::new(Backend::AudioVideo(audio_video::build(
        options,
        Arc::from(source),
    )?)))
}

fn build_backend(
    options: &CliOptions,
    auk_source: Option<Arc<dyn TensorSource>>,
) -> Result<Arc<Backend>, String> {
    if options.model.is_dir() && crate::models::drama3::is_model(&options.model) {
        let defaults = crate::app::tts::drama3_options(options)?;
        let model = Arc::new(crate::models::drama3::Model::load_with_compute(
            &options.model,
            options.compute_policy(),
        )?);
        return Ok(Arc::new(Backend::Drama3(speech::Drama3Backend {
            model,
            defaults,
        })));
    }
    if options.image_upscale {
        return Ok(Arc::new(Backend::ImageUpscale(Arc::new(
            crate::app::image_upscale::load(options)?,
        ))));
    }
    if crate::models::unlimited_svg::matches_model(&options.model) {
        crate::app::image_vectorization::validate_options(options)?;
        return Ok(Arc::new(Backend::UnlimitedSvg(Arc::new(
            crate::app::image_vectorization::load(options)?,
        ))));
    }
    if crate::app::geometry::selected(options) {
        return Ok(Arc::new(Backend::Idol(IdolBackend {
            model: Arc::new(crate::app::geometry::load(options)?),
        })));
    }
    if options.enhance {
        return Ok(Arc::new(Backend::AudioEnhancement(Arc::new(
            crate::models::audio_enhancement::Model::load(
                &options.model,
                options.compute_policy(),
            )?,
        ))));
    }
    options.validate_compute_mode()?;
    options.compute_policy().check_build()?;
    if options.transcript_mode.is_some() && options.audio.is_none() {
        return Err("--transcript-mode requires --audio".into());
    }
    if options.transcript_mode.is_some() && !is_cohere_asr_v2_gguf(&options.model) {
        return Err("--transcript-mode is only supported by Cohere Transcribe 2".into());
    }
    let _scope = options.compute_policy().enter_legacy_scope();
    if let Some(source) = flung::open_source(options)? {
        return Ok(Arc::new(Backend::Flung(flung::build(options, source)?)));
    }
    if crate::models::decision::is_model_directory(&options.model) {
        return Ok(Arc::new(Backend::Decision(
            crate::app::decision::from_path(
                options,
                resolve_thread_count(
                    options.threads,
                    std::thread::available_parallelism()
                        .map(usize::from)
                        .unwrap_or(1),
                ),
            )?,
        )));
    }
    if let Ok(source) = crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
    {
        if crate::models::funasr::is_bundled_funasr(source.as_ref()) {
            return Ok(Arc::new(Backend::FunAsr(build_funasr(
                options,
                Arc::from(source),
            )?)));
        }
        if crate::models::diffusion::abot_world_iris::matches_model(source.as_ref()) {
            return Ok(Arc::new(Backend::Iris(iris_video::build_iris(
                options,
                Arc::from(source),
            )?)));
        }
        if crate::models::diffusion::minimax_h3::matches_model(source.as_ref()) {
            return build_audio_video_backend(options, source);
        }
    }
    let decision_source =
        crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
            .ok()
            .filter(|source| {
                crate::models::decision::is_arch(&crate::app::arch_of(source.as_ref()))
            });
    let image_source = crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
        .ok()
        .filter(|s| crate::app::arch_of(s.as_ref()) == "pjit");
    if let Some(source) = image_source {
        return Ok(Arc::new(Backend::Pjit(image_generation::build(
            options,
            Arc::from(source),
        )?)));
    }
    let diffusion_source =
        crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
            .ok()
            .and_then(|source| {
                diffusion::DiffusionKind::detect(source.as_ref()).map(|kind| (source, kind))
            });
    if let Some((source, kind)) = diffusion_source {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let threads = resolve_thread_count(options.threads, available);
        // The pipeline is loaded under the policy it will run with, so a
        // model pinned to the CPU is not loaded for the device either.
        let policy = diffusion::policy_for(kind, source.as_ref(), options.compute_policy());
        let _scope = policy.enter_legacy_scope();
        return Ok(Arc::new(Backend::Diffusion(
            diffusion::DiffusionBackend::build(options, kind, Arc::from(source), threads)?,
        )));
    }
    if let Some(source) = decision_source {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let engine = crate::app::decision::from_source(
            options,
            Arc::from(source),
            resolve_thread_count(options.threads, available),
        )?;
        return Ok(Arc::new(Backend::Decision(engine)));
    }
    if options.decision_thinker.is_some() {
        return Err("--decision-thinker requires a THX-02 decision model".into());
    }
    if crate::models::ocria::matches_model(&options.model) {
        let available = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let source = crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
            .map_err(|error| error.to_string())?;
        let mut model = crate::models::ocria::Model::from_source(
            source.as_ref(),
            options.compute_policy(),
            resolve_thread_count(options.threads, available),
            None,
        )?;
        if let Some(path) = options.ocr_layout.as_ref() {
            let layout = crate::format::ggufrs::open_model_source(path, ComponentRole::Llm)
                .map_err(|error| error.to_string())?;
            model = model.with_layout(layout.as_ref())?;
        }
        return Ok(Arc::new(Backend::Ocria(Arc::new(model))));
    }
    if crate::models::unlimited_ocr::matches_model(&options.model) {
        crate::models::unlimited_ocr::validate_options(options)?;
        let model = Arc::new(crate::models::unlimited_ocr::Model::load(
            &options.model,
            options.threads,
            options.effective_max_context(),
        )?);
        let runtime = Mutex::new(
            Box::new(model.clone()) as Box<dyn crate::ops::generation_runtime::TextRuntime>
        );
        return Ok(Arc::new(Backend::UnlimitedOcr(UnlimitedOcrBackend {
            model,
            runtime,
        })));
    }
    if options.tts {
        let source: Arc<dyn TensorSource> = Arc::from(
            crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
                .map_err(|e| e.to_string())?,
        );
        if source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            .is_some_and(crate::models::sophon_realtime::speech::is_talker_arch)
        {
            return Ok(Arc::new(Backend::TagSpeech(speech_output::build(
                options, source,
            )?)));
        }
        if crate::app::tts::is_underdog_woof_model(&options.model) {
            let defaults = crate::app::tts::underdog_woof_request(options)?;
            let source =
                crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
                    .map_err(|error| error.to_string())?;
            let available = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1);
            let model = Arc::new(crate::models::underdog_woof::Model::from_source(
                Arc::from(source),
                resolve_thread_count(options.threads, available),
                options.compute_policy(),
            )?);
            return Ok(Arc::new(Backend::UnderdogWoof(
                speech::UnderdogWoofBackend { model, defaults },
            )));
        }
        if crate::models::pivo::matches_model(&options.model) {
            let defaults = crate::app::tts::pivo_request(options)?;
            let source =
                crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
                    .map_err(|e| e.to_string())?;
            let model = Arc::new(crate::models::pivo::Model::from_source(
                source.as_ref(),
                options.compute_policy(),
            )?);
            if let Some(notice) = crate::app::tts::pivo_format_notice(model.format) {
                eprintln!("{notice}");
            }
            return Ok(Arc::new(Backend::Pivo(speech::PivoBackend {
                model,
                defaults,
            })));
        }
        if source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            == Some("arktts")
        {
            return Ok(Arc::new(Backend::ArkTts(audio_speech::Backend::load(
                options, source,
            )?)));
        }
        if options.voice.is_some() || options.speed.is_some() || options.pronunciations.is_some() {
            return Err("--voice/--speed/--pronunciations require a PiVo TTS model".into());
        }
        return Ok(Arc::new(Backend::Tts(build_tts(options)?)));
    }
    // AuK is a flow-matching audio DiT with its own VAE GGUF; the probe in
    // `run_server` already opened and identified the model.
    if let Some(source) = auk_source {
        return Ok(Arc::new(Backend::Auk(auk::build_auk(options, source)?)));
    }
    let audio_chat = options.audio.is_some()
        && crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm)
            .ok()
            .is_some_and(|source| {
                crate::models::sophon_realtime::matches_thinker_arch(source.as_ref())
            });
    if options.audio.is_some() && !audio_chat {
        if is_cohere_asr_v2_gguf(&options.model) {
            return Ok(Arc::new(Backend::CohereAsr(build_cohere_asr(options)?)));
        }
        if is_dots_scribe_gguf(&options.model) {
            return Ok(Arc::new(Backend::DotsScribe(build_dots_scribe(options)?)));
        }
        if is_hy_simulmt_gguf(&options.model) {
            return Ok(Arc::new(Backend::HySimulMt(build_hy_simulmt(options)?)));
        }
        // Bundled audio models are selected by their explicit architecture.
        if is_audio8_gguf(&options.model) {
            return Ok(Arc::new(Backend::Audio8(build_audio8(options)?)));
        }
        // The VibeVoice frontend is a `clip` mmproj with its own projector
        // type, so the mmproj is what identifies it.
        if options
            .mmproj
            .as_deref()
            .filter(|path| !path.as_os_str().is_empty())
            .is_some_and(is_vibevoice_mmproj)
        {
            return Ok(Arc::new(Backend::VibeVoice(build_vibevoice(options)?)));
        }
        return Ok(Arc::new(Backend::Asr(build_asr(options)?)));
    }
    if options.embedding {
        if is_qwen35_reward_gguf(&options.model) {
            return Err(
                "Kreflux-Reward-9B is a scalar reward model; --embedding is unsupported".into(),
            );
        }
        let source = open_or_exit(&options.model, ComponentRole::Llm);
        let arch = source
            .metadata("general.architecture")
            .and_then(crate::MetaValue::to_string_val);
        if arch == Some("qwen4exp") {
            return Err("Qwen4 does not support --embedding".into());
        }
        let n_threads = crate::app::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(4),
        );
        if let Some(flavor) = arch.as_deref().and_then(TextGgufFlavor::from_arch_name) {
            let tokenizer = Arc::new(
                BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
                    .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?,
            );
            let mmproj_source: Option<Arc<dyn TensorSource>> = if flavor == TextGgufFlavor::LlamaCpp
            {
                match &options.mmproj {
                    Some(path) => {
                        let mmproj =
                            crate::format::ggufrs::open_model_source(path, ComponentRole::Mmproj)
                                .map_err(|error| format!("Failed to load mmproj: {error}"))?;
                        embeddinggemma2::validate_clip_mmproj(mmproj.as_ref())
                            .map_err(|error| format!("Failed to load mmproj: {error}"))?;
                        Some(Arc::from(mmproj))
                    }
                    None => None,
                }
            } else {
                None
            };
            return Ok(Arc::new(Backend::EmbeddingGemma(EmbeddingGemmaBackend {
                source: Arc::from(source),
                n_threads,
                mmproj_source,
                tokenizer,
                flavor,
            })));
        }
        return Ok(Arc::new(Backend::Embedding(EmbeddingBackend {
            source: Arc::from(source),
            mmproj_path: options.mmproj.clone(),
            n_threads,
        })));
    }
    // Cross-encoder rerank detection: a GGUF that carries
    // `pooling_type = 4` and a `cls.output.weight` is a Qwen3-style
    // rerank model; a `jina-bert-v2` arch with `cls.weight` + `cls.bias`
    // is the jina-bert-v2-style rerank model. Both are detected by
    // metadata peek BEFORE the full Text build (which would load
    // unrelated multimodal state).
    //
    // Decision/forecast architectures select their own task pipelines; rerank
    // needs this probe because it shares an architecture with text generation.
    // See docs/develop/SERVER_BACKEND_SELECTION.md.
    if is_rerank_gguf(&options.model)
        || is_qwen35_reward_gguf(&options.model)
        || is_jina_rerank_gguf(&options.model)
    {
        // The probe outranks the flag-driven backends below, so a caller
        // who explicitly selected one of them would have it silently
        // dropped (their flag ignored, the rerank backend served).
        // Error out instead: the model file and the flag disagree, and
        // neither resolution is obviously what the caller wanted.
        if let Some(error) = rerank_probe_flag_conflict(options) {
            return Err(error);
        }
        return Ok(Arc::new(Backend::Rerank(build_rerank(options)?)));
    }
    // CLM is opted into rather than detected: the encoder is an ordinary
    // Qwen3 GGUF, and it is `--clm-head` saying "score with these heads"
    // that makes it a CLM backend.
    if is_timestral_gguf(&options.model) {
        return Ok(Arc::new(Backend::Timestral(build_timestral(options)?)));
    }
    if options.clm_head.is_some() {
        return Ok(Arc::new(Backend::Clm(build_clm(options)?)));
    }
    if options.gliner2_decide {
        return Ok(Arc::new(Backend::Gliner2(build_gliner2(options)?)));
    }
    if options.gliner2_boundary {
        return Ok(Arc::new(Backend::Gliner2Boundary(build_gliner2_boundary(
            options,
        )?)));
    }
    let batch = options.effective_prefill_batch_size()?;
    let source = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let backend = build_text_from_source(options, source, batch)?;
    let Backend::Text(text) = backend else {
        return Ok(Arc::new(backend));
    };
    // The ACE-Music package serves two routes: the language model's own
    // text route (the planning pass) and the song route, which is the whole
    // pipeline -- the plan, the music tokens, the diffusion transformer and
    // the spectrogram decoder.
    if text.arch == crate::models::ace_music::ARCH {
        let source = Arc::clone(&text.source);
        let pool = Arc::clone(&text.pool);
        let backend_source = Arc::clone(&source);
        let tokenizer: Arc<dyn crate::core::tokenizer::Tokenizer> =
            Arc::from(crate::core::tokenizer::load_tokenizer(|key| {
                source.metadata(key).cloned()
            })?);
        let pipeline = crate::models::ace_music::pipeline::AceMusicPipeline::from_source(source)?;
        return Ok(Arc::new(Backend::AceMusic(ace_music::AceMusicBackend {
            text,
            pipeline: std::sync::Mutex::new(pipeline),
            tokenizer,
            pool,
            source: backend_source,
            defaults: ace_music::Defaults {
                seed: 42,
                steps: 16,
                sampler: crate::models::ace_music::sampler::FlowSampler::Midpoint,
            },
        })));
    }
    Ok(Arc::new(Backend::Text(text)))
}

/// Whether the server must serve the world-action route for this model.
///
/// The Base directory carries the release configuration and the GGUF carries
/// the architecture name, so both identify the model without loading the
/// weights. A text model therefore never reaches the world-action backend.
fn is_world_action_model(options: &CliOptions, arch: Option<&str>) -> bool {
    crate::models::motubrain2::matches_directory(&options.model)
        || arch == Some(crate::models::motubrain2::ARCH)
}

/// Builds the Motubrain2.0-Base engine for the world-action route.
///
/// The engine keeps its weights resident, so the file is opened once at
/// startup, the same way the CLI opens it. The native observation stack is
/// optional and is loaded from the component manifest the operator passed
/// at startup; it runs on the CPU, so strict Vulkan refuses it before the
/// weights are read.
fn build_world_action(options: &CliOptions) -> Result<crate::models::motubrain2::Engine, String> {
    let policy = options.compute_policy();
    crate::models::motubrain2::Engine::validate_compute(policy)?;
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = resolve_thread_count(options.threads, available);
    let engine = crate::models::motubrain2::Engine::open(&options.model, threads)?;
    // The device limits are checked against the loaded weights, so the
    // server refuses a model it could not serve instead of failing the
    // first request.
    engine.validate_backend(policy)?;
    engine.with_observation_components(options.world_action_components.as_deref(), policy)
}

/// Returns `true` if the GGUF at `path` looks like a Qwen3 rerank
/// model: `general.architecture = "qwen3"` AND
/// `<arch>.pooling_type = 4` AND a `cls.output.weight` tensor is
/// present. Done as a quick metadata probe without holding the file
/// open.
/// When the rerank metadata probe fires, the caller may still have
/// explicitly selected a different backend with a flag. The probe
/// outranks those backends in `build_backend`, so honoring it would
/// silently drop the flag. Returns the error message to surface
/// instead, or `None` when the flags are compatible with rerank.
///
/// Pure function of `CliOptions` so the dispatch table can be unit
/// tested without a GGUF on disk. See
/// `docs/develop/SERVER_BACKEND_SELECTION.md`.
fn rerank_probe_flag_conflict(options: &CliOptions) -> Option<String> {
    let model = options.model.display();
    let reranker =
        format!("{model} looks like a rerank/reward model (classifier head in the GGUF)");
    if let Some(head) = &options.clm_head {
        return Some(format!(
            "--clm-head selects the CLM backend, but {reranker}; the probe wins and {} \
             would be dropped. Pass a plain Qwen3 encoder as --model instead",
            head.display()
        ));
    }
    if options.gliner2_decide {
        return Some(format!(
            "--gliner2-decide selects the GLiNER2 backend, but {reranker}; the probe wins \
             and the flag would be dropped. GLiNER2 needs a DeBERTa GGUF as --model"
        ));
    }
    if options.gliner2_boundary {
        return Some(format!(
            "--gliner2-boundary selects the GLiNER2 boundary backend, but {reranker}; the \
             probe wins and the flag would be dropped. It needs a boundary-variant \
             DeBERTa GGUF as --model"
        ));
    }
    if let Some(mmproj) = &options.mmproj {
        return Some(format!(
            "--mmproj selects multimodal chat, but {reranker}; the probe wins and {} would \
             be dropped. Pass a chat-capable Qwen3 GGUF as --model instead",
            mmproj.display()
        ));
    }
    None
}

fn is_rerank_gguf(path: &std::path::Path) -> bool {
    use crate::MetaValue;
    let loader = match crate::GGUFLoader::from_file(path) {
        Ok(l) => l,
        Err(_) => return false,
    };
    let arch = loader
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    if arch != "qwen3" {
        return false;
    }
    let pooling = loader
        .metadata("qwen3.pooling_type")
        .and_then(MetaValue::to_u64)
        .unwrap_or(0);
    if pooling != 4 {
        return false;
    }
    loader.tensor_info("cls.output.weight").is_some()
}

/// Kreflux-Reward-9B: Qwen3.5 text trunk plus the explicit scalar-reward
/// markers written by `tools/converter/kreflux_reward`. The marker keeps
/// 3-class Qwen3.5 NLI checkpoints from being routed through this path.
fn is_qwen35_reward_gguf(path: &std::path::Path) -> bool {
    use crate::MetaValue;
    let Ok(loader) = crate::GGUFLoader::from_file(path) else {
        return false;
    };
    let arch = loader
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    let task = loader
        .metadata("qwen35.classifier.task")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    let prompt_format = loader
        .metadata("qwen35.classifier.prompt_format")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    arch == "qwen35"
        && task == "scalar_reward"
        && prompt_format == "kreflux_reward_v1"
        && loader.tensor_info("cls.output.weight").is_some()
}

/// Returns `true` when the GGUF at `path` looks like a jina-bert-v2
/// reranker: `arch = jina-bert-v2` AND the `cls.weight` + `cls.bias`
/// classification tensors are present. Parallel probe to
/// [`is_rerank_gguf`] — used by the same dispatcher to choose the Jina
/// runtime over the Qwen3 runtime.
fn is_jina_rerank_gguf(path: &std::path::Path) -> bool {
    use crate::MetaValue;
    let Ok(loader) = crate::GGUFLoader::from_file(path) else {
        return false;
    };
    let arch = loader
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    if arch != "jina-bert-v2" {
        return false;
    }
    loader.tensor_info("cls.weight").is_some() && loader.tensor_info("cls.bias").is_some()
}

/// Returns `true` when the GGUF at `name` is an `audio8_asr_infinite`
/// model (Voxtral Realtime bundled with its Qwen2 text decoder). The
/// probe fires only inside the `options.audio.is_some()` branch, so it
/// cannot collide with chat / rerank / GLiNER2 dispatches.
fn is_audio8_gguf(path: &std::path::Path) -> bool {
    use crate::MetaValue;
    let Ok(loader) = crate::GGUFLoader::from_file(path) else {
        return false;
    };
    loader
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .is_some_and(|arch| arch == "audio8_asr_infinite")
}

/// Returns `true` when the GGUF at `name` is a Cohere Transcribe 2
/// checkpoint. The probe is also used before the `--audio` branch to
/// reject `--transcript-mode` on other architectures.
/// True when the file holds a dots.scribe-mini checkpoint.
///
/// The 0.6B member of the family shares the `qwen3vl` architecture and the
/// `qwen3a` projector, so the shapes alone cannot tell the two apart: the
/// converter's own `dots_scribe.protocol` marker decides.
fn is_dots_scribe_gguf(path: &std::path::Path) -> bool {
    crate::format::ggufrs::open_model_source(path, ComponentRole::Llm)
        .ok()
        .is_some_and(|source| crate::app::asr::dots_scribe::is_dots_scribe(source.as_ref()))
}

fn build_dots_scribe(options: &CliOptions) -> Result<DotsScribeBackend, String> {
    use crate::models::dots_scribe::runtime::{ScribeOptions, ScribeRuntime};
    let prefill_batch_size = options.effective_prefill_batch_size()?;
    let llm_source: Arc<dyn TensorSource> =
        Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|k| {
        llm_source.metadata(k).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(options.threads));
    let decoder = Arc::new(Qwen3Model::from_source(
        llm_source.clone(),
        tokenizer,
        pool,
    )?);
    if decoder.config().architecture != "qwen3vl" {
        return Err("--audio requires a qwen3vl decoder".into());
    }
    let audio_source = match options.mmproj.as_deref() {
        Some(path) => Arc::from(open_or_exit(path, ComponentRole::Mmproj)),
        None => {
            open_bundled_audio_source(&options.model)?.ok_or("raw GGUF ASR requires --mmproj")?
        }
    };
    let runtime = ScribeRuntime::new(decoder, audio_source, prefill_batch_size)?;
    Ok(DotsScribeBackend {
        runtime: Arc::new(runtime),
        max_new_tokens: options
            .max_tokens
            .unwrap_or(crate::models::dots_scribe::runtime::DEFAULT_MAX_NEW_TOKENS),
        text_guard: !options.no_text_guard,
        json_grammar: !options.no_json_grammar,
    })
}

fn is_cohere_asr_v2_gguf(path: &std::path::Path) -> bool {
    crate::format::ggufrs::open_model_source(path, ComponentRole::Llm)
        .ok()
        .is_some_and(|source| crate::models::cohere_asr_v2::is_cohere_asr_v2(source.as_ref()))
}

/// True when the file holds a Timestral checkpoint.
fn is_timestral_gguf(path: &std::path::Path) -> bool {
    use crate::MetaValue;
    let loader = match crate::GGUFLoader::from_file(path) {
        Ok(l) => l,
        Err(_) => return false,
    };
    loader
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .map(|arch| arch == "timestral")
        .unwrap_or(false)
}

/// Build the forecaster and keep it resident.
///
/// The model borrows the mapped weights, so the source is leaked to get a
/// `'static` borrow. The same leak holds the model, which keeps the
/// device arena alive instead of re-uploading the weights per request.
fn build_timestral(options: &CliOptions) -> Result<TimestralBackend, String> {
    use crate::models::timestral::TimestralModel;
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let source: &'static Arc<dyn TensorSource> = Box::leak(Box::new(source));
    let model: TimestralModel<'static> =
        TimestralModel::from_source_with_compute(source.as_ref(), options.compute_policy())?;
    // The device path refuses the formats it has no kernel for. A server
    // that would fail every request is worse than one that refuses to
    // start, so the check happens here.
    #[cfg(feature = "vulkan")]
    if options.compute_policy() == crate::compute::ComputePolicy::Vulkan {
        let refused: Vec<String> = model
            .matrix_types()
            .iter()
            .filter(|format| !crate::vulkan::timestral::gpu_supports(**format))
            .map(|format| format!("{format:?}"))
            .collect();
        if !refused.is_empty() {
            return Err(format!(
                "the Timestral device path has no kernel for {refused:?}; \
                 use --compute cpu or --compute auto"
            ));
        }
    }
    let model: &'static TimestralModel<'static> = Box::leak(Box::new(model));
    Ok(TimestralBackend {
        model: Arc::new(model),
    })
}

fn build_rerank(options: &CliOptions) -> Result<RerankBackend, String> {
    if is_qwen35_reward_gguf(&options.model) {
        if options.thinking == Some(true) {
            return Err(
                "Kreflux-Reward-9B fixes enable_thinking=false and cannot run with --thinking"
                    .into(),
            );
        }
        if options.kv_format_explicit && options.kv_format != KvFormat::F32 {
            return Err("Kreflux-Reward-9B currently requires --kv-cache f32".into());
        }
        let prefill_batch_size = options.effective_prefill_batch_size()?;
        let source: Arc<dyn TensorSource> =
            Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
        let source: &'static Arc<dyn TensorSource> = Box::leak(Box::new(source));
        let pool = Arc::new(ComputePool::new(options.threads));
        let model = crate::models::qwen35::Qwen35RewardModel::from_source(
            source.as_ref(),
            Arc::clone(&pool),
            prefill_batch_size,
        )?;
        let context_length = model.context_length();
        let resident_capacity =
            context_length.min(crate::models::qwen35::reward::DEFAULT_MAX_TOKENS);
        let session = Box::new(model).into_static_session(resident_capacity)?;
        return Ok(RerankBackend {
            runtime: RerankRuntime::Qwen35Reward(Qwen35RewardRuntime {
                source,
                pool,
                session: Mutex::new(session),
            }),
            prefill_batch_size,
            context_length,
        });
    }
    if is_jina_rerank_gguf(&options.model) {
        // jina-bert-v2 cross-encoder reranker. No qwen3 trunk: the forward
        // loop lives in `bert_family::compute_rerank_score`, which takes
        // `&dyn TensorSource` directly and builds tokens internally. Keep the
        // tokenizer validation at startup for the existing backend contract.
        let source: Arc<dyn TensorSource> =
            Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
        let tokenizer = Arc::new(
            BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
                .map_err(|e| format!("init tokenizer: {e}"))?,
        );
        let context_length: usize = source
            .metadata("jina-bert-v2.context_length")
            .and_then(MetaValue::to_u64)
            .map(|v| v as usize)
            .unwrap_or(8192);
        return Ok(RerankBackend {
            runtime: RerankRuntime::JinaBertV2 {
                source,
                _tokenizer: tokenizer,
            },
            prefill_batch_size: 0,
            context_length,
        });
    }

    // Qwen3-style rerank (pooling_type=4 + cls.output.weight).
    let prefill_batch_size = options.effective_prefill_batch_size()?;
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|k| {
        source.metadata(k).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(options.threads));
    let model = Qwen3Model::from_source(source, tokenizer.clone(), pool)?;
    if !model.is_rerank() {
        return Err(format!(
            "GGUF looks like qwen3 with pooling_type=4 but has no cls.output.weight — not a rerank model"
        ));
    }
    let context_length = model.config().n_ctx;
    // Pin the model in a `Box::leak` so the `&'static` lifetime bound
    // on `Qwen3Session` is satisfied for the server lifetime.
    let model: &'static Qwen3Model = Box::leak(Box::new(model));
    Ok(RerankBackend {
        runtime: RerankRuntime::Qwen3 {
            model: Arc::new(model),
            tokenizer,
        },
        prefill_batch_size,
        context_length,
    })
}

fn build_clm(options: &CliOptions) -> Result<ClmBackend, String> {
    let prefill_batch_size = options.effective_prefill_batch_size()?;
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(
        BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
            .map_err(|e| format!("init tokenizer: {e}"))?,
    );
    let pool = Arc::new(ComputePool::new(options.threads));
    let model = Qwen3Model::from_source(Arc::clone(&source), Arc::clone(&tokenizer), pool)
        .map_err(|e| format!("load encoder: {e}"))?;
    let arch = model.config().architecture.clone();
    if arch != "qwen3" {
        return Err(format!(
            "CLM needs a qwen3 encoder, got {arch:?} (the heads were trained on Qwen3-8B)"
        ));
    }
    // TODO(clm): the heads are encoder-locked, so a quantised base encoder
    // shifts every score -- functionally fine, but not comparable to the
    // paper's numbers.  Warn here instead of refusing, since a low-memory
    // setup may legitimately want a Q4_K_M encoder.
    let context_length = model.config().n_ctx;

    let head_path = options.clm_head.clone().ok_or("--clm-head is required")?;
    let head_source: Box<dyn TensorSource> = open_or_exit(&head_path, ComponentRole::Llm);
    let heads = crate::models::clm::ClmHeads::from_source(head_source.as_ref())
        .map_err(|e| format!("load CLM heads from {}: {e}", head_path.display()))?;
    if model.config().n_embd != heads.encoder_dim() {
        return Err(format!(
            "encoder hidden size {} does not match the CLM heads (expected {})",
            model.config().n_embd,
            heads.encoder_dim()
        ));
    }

    let model: &'static Qwen3Model = Box::leak(Box::new(model));
    Ok(ClmBackend {
        source,
        model: Arc::new(model),
        heads,
        tokenizer,
        prefill_batch_size,
        context_length,
    })
}

fn build_gliner2(options: &CliOptions) -> Result<Gliner2Backend, String> {
    let (source, tokenizer) = crate::app::load_gliner2_source(&options.model)?;
    // Validate the whole contract once at startup rather than per request.
    crate::models::gliner::GlinerModel::from_source_with_tokenizer(
        source.as_ref(),
        tokenizer.clone(),
    )
    .map_err(|e| format!("load GLiNER2 model from {}: {e}", options.model.display()))?;
    Ok(Gliner2Backend {
        source,
        tokenizer,
        n_threads: crate::app::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(4),
        ),
    })
}

fn build_gliner2_boundary(options: &CliOptions) -> Result<Gliner2BoundaryBackend, String> {
    let source: Box<dyn TensorSource> = crate::format::ggufrs::open_model_source(
        &options.model,
        crate::format::ggufrs::ComponentRole::Llm,
    )
    .map_err(|error| {
        format!(
            "open GLiNER2 boundary model ({}): {error}",
            options.model.display()
        )
    })?;
    if !crate::models::gliner_boundary::is_boundary_gguf(source.as_ref()) {
        return Err(format!(
            "{} is not a gliner2 boundary variant (gliner2.variant = \"boundary\"); \
             --gliner2-decide is the classification variant",
            options.model.display()
        ));
    }
    // Validate the whole contract once at startup rather than per request, the
    // same way `build_gliner2` does.
    crate::models::gliner_boundary::BoundaryModel::from_source(source.as_ref()).map_err(
        |error| {
            format!(
                "load GLiNER2 boundary model from {}: {error}",
                options.model.display()
            )
        },
    )?;
    Ok(Gliner2BoundaryBackend {
        source,
        n_threads: crate::app::resolve_thread_count(
            options.threads,
            std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(4),
        ),
    })
}

fn build_text_from_source(
    options: &CliOptions,
    raw_source: Arc<dyn TensorSource>,
    prefill_batch_size: usize,
) -> Result<Backend, String> {
    let raw_source = crate::models::sophon_realtime::decoder_source(raw_source)?;
    let model_path: std::path::PathBuf = options.model.clone();
    // Snapshot the few metadata fields we need before moving `raw_source`
    // into the (optional) Phi3Source wrapper. Reading them through `&raw_source`
    // creates borrows that would otherwise block the move.
    let arch = crate::app::text::text_arch(raw_source.as_ref()).to_owned();
    if arch == "qwen4exp" && options.kv_format_explicit && options.kv_format != KvFormat::F32 {
        return Err("Qwen4 supports only --kv-cache f32".into());
    }
    if crate::models::arktts::is_arktts_arch(&arch) {
        return Err(
            "Audio8 TTS requires --tts with its paired --mmproj; text generation and JEV are unsupported".into(),
        );
    }
    let phi3_dims = if arch == "phi3" {
        Some((
            raw_source
                .metadata("phi3.embedding_length")
                .and_then(|v| v.to_u64())
                .ok_or_else(|| "missing phi3.embedding_length".to_string())? as usize,
            raw_source
                .metadata("phi3.attention.head_count")
                .and_then(|v| v.to_u64())
                .ok_or_else(|| "missing phi3.attention.head_count".to_string())?
                as usize,
            raw_source
                .metadata("phi3.attention.head_count_kv")
                .and_then(|v| v.to_u64())
                .ok_or_else(|| "missing phi3.attention.head_count_kv".to_string())?
                as usize,
            raw_source
                .metadata("phi3.feed_forward_length")
                .and_then(|v| v.to_u64())
                .ok_or_else(|| "missing phi3.feed_forward_length".to_string())?
                as usize,
        ))
    } else {
        None
    };
    crate::app::reject_incomplete_z_image_architecture(&arch)?;
    // Phi-3 / Phi-4 ships fused `attn_qkv` and `ffn_up` tensors; the llama
    // trunk reads them as separate `attn_q/k/v` and `ffn_gate/up`. Wrap
    // the source here once so the runtime AND every JEV endpoint
    // (`/v1/jev/score`, `/v1/jev/grouped`) see the per-projection views —
    // mirrors what the CLI does in `app::text::generation`. The wrap must
    // happen BEFORE building the tokenizer, since `BPETokenizer::from_gguf_metadata`
    // captures `&source` for the lifetime of the tokenizer.
    let source: Arc<dyn TensorSource> = if let Some((n_embd, n_head, n_head_kv, n_ff)) = phi3_dims {
        let head_dim = n_embd / n_head;
        let n_embd_q = head_dim * n_head;
        let n_embd_gqa = head_dim * n_head_kv;
        Arc::new(crate::models::phi3::Phi3Source::new(
            raw_source, n_embd_q, n_embd_gqa, n_ff,
        ))
    } else {
        raw_source
    };
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|k| {
        source.metadata(k).cloned()
    })?);
    let template_text = crate::app::text::is_template_text_arch(&arch);
    let pool = Arc::new(ComputePool::new(options.threads));
    // Optional CLIP / Omni vision encoder. Only loaded when the user
    // passed `--mmproj`; the multimodal JEV endpoints
    // (`/v1/jev/image`, `/v1/jev/image_grouped`) refuse to operate
    // without it. Held as `Option<Arc<dyn TensorSource>>` rather than
    // a typed `VisionEncoder` because the encoder shape differs across
    // qwen3vl-merge / Qwen2.5-Omni / gemma4 and the multimodal
    // dispatch in `app::text::multimodal` already does the
    // arch-specific opening for us.
    // Load the vision projector before the runtime options so image input can
    // be wired in (the same handle the multimodal JEV endpoints use).
    let mmp: Option<Arc<dyn TensorSource>> = options
        .mmproj
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty())
        .map(|path| Arc::from(open_or_exit(path, ComponentRole::Mmproj)));
    let mmproj = mmp.clone();
    let unimerge = crate::models::unimerge::is_model(source.as_ref());
    if unimerge {
        crate::models::unimerge::validate_options(options, source.as_ref())?;
    }
    if let Some(projector) = mmproj.as_deref() {
        // A CPU runtime construction error can otherwise become a 501 fallback.
        crate::models::unimerge::validate_components(source.as_ref(), projector)?;
    }
    let audio_mmproj = options
        .audio_mmproj
        .as_deref()
        .map(|path| Arc::from(open_or_exit(path, ComponentRole::Mmproj)));
    let wall_brain = crate::models::wall_brain::is_model(source.as_ref());
    let media = if wall_brain {
        if options.tts_model.is_some() || options.tts_mmproj.is_some() || audio_mmproj.is_some() {
            return Err("Wall-Brain does not support speech components".into());
        }
        Some(MediaCapabilities {
            audio: false,
            video: mmproj.is_some(),
        })
    } else if arch == crate::models::edgeinstant::ARCH {
        if options.tts_model.is_some() || options.tts_mmproj.is_some() {
            return Err("EdgeInstant uses --edgeinstant-voice for speech output".into());
        }
        Some(MediaCapabilities {
            audio: mmproj.is_some(),
            video: mmproj.is_some(),
        })
    } else if crate::models::template_text::supports_media(&arch) && mmproj.is_some() {
        Some(MediaCapabilities {
            audio: false,
            video: true,
        })
    } else {
        crate::app::text::runtime::media_capabilities_for(
            source.as_ref(),
            mmproj.as_deref(),
            audio_mmproj.as_deref(),
        )?
    };
    let minicpmo = crate::models::minicpmo::matches(source.as_ref());
    if minicpmo {
        crate::models::minicpmo::validate(source.as_ref(), &tokenizer, mmproj.as_deref())?;
    } else {
        options.validate_postprocessor()?;
    }
    if arch == "mage_vl" {
        if let Some(vision) = &mmp {
            crate::models::mage_vl::validate_components(source.as_ref(), vision.as_ref())?;
        }
    }
    // The DFlash / DSpark sidecar is an LLM-role GGUF: open it once so the
    // runtime can borrow it per request. A file that is not a DSpark draft
    // (or a target without the shared embedding table) fails the runtime
    // constructor — and therefore this startup — instead of the first
    // request.
    let dspark_path = options
        .dspark_model
        .as_deref()
        .filter(|path| !path.is_empty());
    if dspark_path.is_some() {
        crate::app::text::runtime::validate_dspark_arch(&arch)?;
    }
    let dspark: Option<Arc<dyn TensorSource>> = dspark_path
        .map(|path| Arc::from(open_or_exit(std::path::Path::new(path), ComponentRole::Llm)));
    // One dispatch point for every arch (CLI/HTTP unification,
    // docs/develop/TEXT_RUNTIME_UNIFICATION.md). Returns `None` for archs
    // without an adapter — those models load but answer 501 at request time.
    // Canonical constructor + explicit overrides. Defaults (batch 64, KV F16,
    // context 8K) come from `RuntimeOptions::defaults`, which a unit test pins
    // to the CLI's own resolution — so this line cannot drift again.
    let runtime_options = crate::app::text::RuntimeOptions::from_model(
        source.clone(),
        pool.clone(),
        tokenizer.clone(),
    )
    .with_compute(options.compute_policy())
    .with_kv_format(options.kv_format)
    .with_threads(options.threads)
    .with_max_context(options.effective_max_context())
    .with_prefill_batch_size(prefill_batch_size)
    .with_mtp_draft(options.effective_mtp_draft())
    .with_dspark_model(dspark)
    .with_ngram_draft(options.effective_ngram_draft())
    .with_ngram_lookup(options.effective_ngram_lookup())
    .with_mmproj(mmp)
    .with_audio_mmproj(audio_mmproj);
    let omni_voice = if minicpmo && options.tts_model.is_some() {
        Some(crate::app::minicpmo::load(
            runtime_options.clone(),
            options,
        )?)
    } else {
        None
    };
    let edge_voice = options
        .edgeinstant_voice
        .as_deref()
        .map(|path| {
            if arch != crate::models::edgeinstant::ARCH || runtime_options.mmproj.is_none() {
                return Err("EdgeInstant voice server requires its Thinker and --mmproj".into());
            }
            crate::app::audio_chat::open_voice(runtime_options.clone(), path).map(Arc::new)
        })
        .transpose()?;
    // A requested draft that the runtime cannot build is a startup error.
    let ngram_requested = options.effective_ngram_draft() > 0;
    let runtime =
        crate::app::text::runtime::build_text_runtime_with_media(&arch, runtime_options, media);
    let (runtime, context_length, ranked_sampling) = match runtime {
        Ok(runtime) => {
            let context = runtime.context_length();
            let ranked_sampling = runtime.ranked_sampling();
            (
                Some(std::sync::Mutex::new(runtime)),
                context,
                ranked_sampling,
            )
        }
        Err(error)
            if options.compute_policy() == crate::compute::ComputePolicy::Vulkan
                || unimerge
                || template_text
                || wall_brain
                || matches!(
                    arch.as_str(),
                    crate::models::edgeinstant::ARCH
                        | crate::models::sensenova_loop::ARCH
                        | crate::models::ace_music::ARCH
                        | "aion_instruct"
                        | "qwen4exp"
                )
                || crate::models::inkling2::is_arch(&arch)
                || dspark_path.is_some()
                || ngram_requested
                || options.audio_mmproj.is_some() =>
        {
            return Err(error)
        }
        Err(error) => {
            log::info!("text runtime unavailable: {error}");
            (
                None,
                0,
                crate::ops::generation_runtime::RankedSampling::NONE,
            )
        }
    };
    // Resolve chat from the same options passed to the JEV scorers. Apply
    // Dory's implicit template only to chat, preserving JEV's scoring prefix.
    //
    // Resolving here is why a broken `--chat-template-file` fails startup
    // instead of every request. Architectures that require the model's
    // template also report missing or invalid metadata here.
    // `hy_v3` (Hy-MT3-30B-A3B) always renders its own template: the GGUF ships
    // an 11 KB one whose first token is `<｜hy_begin▁of▁sentence｜>`, and the
    // hand-written Hy-MT renderer emits a control token at position 0 with no
    // BOS, which puts the model out of distribution (both llama.cpp and this
    // repository degenerate there — see `tools/oracle/hy_mt3/validation.md`).
    // `mage_vl` is here for the same reason: no hand-written renderer matches.
    let chat_template = std::sync::Arc::new(crate::prompt::jinja::Options {
        jinja: options.jinja
            || media.is_some()
            || unimerge
            || template_text
            || minicpmo
            || matches!(arch.as_str(), "mage_vl" | "aion_instruct" | "hy_v3")
            || crate::models::inkling2::is_arch(&arch),
        file: options.chat_template_file.clone(),
    });
    let compiled_chat_template = std::sync::Arc::new(if arch == "aion_instruct" {
        Some(crate::models::aion::prompt::load_template(
            source.as_ref(),
            &chat_template,
        )?)
    } else if arch == "dory" {
        Some(crate::models::dory::prompt::load_template(
            source.as_ref(),
            &chat_template,
        )?)
    } else if crate::models::inkling2::is_arch(&arch) {
        Some(crate::models::inkling2::runtime::load_template(
            source.as_ref(),
            &chat_template,
        )?)
    } else {
        crate::app::text::runtime::resolve_text_template(&arch, source.as_ref(), &chat_template)?
    });
    let wevisone_options = if crate::models::qwen3::is_wevisone(source.as_ref()) {
        Some(crate::models::wevisone_vl::PredictionOptions::from_cli(
            options,
        )?)
    } else {
        None
    };
    let wevisone_decoder: Option<Arc<dyn TensorSource>> = options
        .wevisone_decoder
        .as_ref()
        .map(|path| {
            crate::format::ggufrs::open_model_source(path, ComponentRole::Llm).map(Arc::from)
        })
        .transpose()
        .map_err(|e| e.to_string())?;
    if let Some(decoder) = &wevisone_decoder {
        crate::models::wevisone_vl::validate_components(
            source.as_ref(),
            mmproj
                .as_ref()
                .ok_or("--wevisone-decoder requires --mmproj")?
                .as_ref(),
            Some(decoder.as_ref()),
        )?;
        crate::models::wevisone_vl::Decoder::new(decoder.as_ref(), &pool)?;
    }
    let text = TextBackend {
        arch: arch.to_string(),
        pool,
        tokenizer,
        chat_template,
        compiled_chat_template,
        prefill_batch_size,
        context_length,
        runtime,
        ranked_sampling,
        media,
        source,
        model_path: Some(model_path),
        mmproj,
        mmproj_path: options.mmproj.clone().filter(|p| !p.as_os_str().is_empty()),
    };
    if let Some(voice) = omni_voice {
        return Ok(Backend::MiniCpmO(MiniCpmOBackend { text, voice }));
    }
    if options.tts_model.is_some() {
        if text.media.is_none() {
            return Err(
                "--tts-model requires a Sophon realtime thinker model with --tts-mmproj".into(),
            );
        }
        return Ok(Backend::AudioChat(audio_chat::AudioChatBackend {
            realtime: options
                .realtime_vad
                .as_deref()
                .map(|path| realtime::RealtimeBackend::load(path, &text))
                .transpose()?,
            text,
            speech: speech_output::build_postprocessor(options)?,
        }));
    }
    Ok(if let Some(options) = wevisone_options {
        Backend::WeVisOne(WeVisOneBackend {
            text,
            decoder: wevisone_decoder,
            options,
        })
    } else if text.arch == crate::models::edgeinstant::ARCH {
        Backend::EdgeInstant(EdgeInstantBackend {
            text,
            voice: edge_voice,
        })
    } else {
        Backend::Text(text)
    })
}

fn build_asr(options: &CliOptions) -> Result<AsrBackend, String> {
    let prefill_batch_size = options.effective_prefill_batch_size()?;
    let llm_source: Arc<dyn TensorSource> =
        Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let arch = llm_source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        .unwrap_or_default();
    if !matches!(arch, "qwen3vl" | "qwen3vlmoe") {
        return Err("--audio requires a qwen3vl or qwen3vlmoe decoder".into());
    }
    let audio_source = match options.mmproj.as_deref() {
        Some(path) => Arc::from(open_or_exit(path, ComponentRole::Mmproj)),
        None => {
            open_bundled_audio_source(&options.model)?.ok_or("raw GGUF ASR requires --mmproj")?
        }
    };
    if arch == "qwen3vlmoe"
        && matches!(
            audio_source.metadata("clip.has_vision_encoder"),
            Some(MetaValue::Bool(true))
        )
    {
        return Err(
            "--audio selects the ASR backend; a full Qwen3-Omni vision mmproj is not \
             supported here. Serve an audio-only Search-ASR mmproj, or use the CLI multimodal \
             path for full Qwen3-Omni."
                .into(),
        );
    }
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|k| {
        llm_source.metadata(k).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(options.threads));
    let decoder = Arc::new(Qwen3Model::from_source(llm_source, tokenizer, pool)?);
    let runtime = AsrRuntime::new(decoder, audio_source, prefill_batch_size)
        .map_err(|error| error.to_string())?;
    Ok(AsrBackend {
        runtime: Arc::new(runtime),
    })
}

fn build_funasr(
    options: &CliOptions,
    source: Arc<dyn TensorSource>,
) -> Result<FunAsrBackend, String> {
    if options.mmproj.is_some() {
        return Err("Bundled FunASR contains its encoder; omit --mmproj".into());
    }
    if options.vad.is_some() || options.chunk_seconds.is_some() || options.srt {
        return Err(
            "FunASR HTTP accepts a single audio segment; omit --vad, --chunk and --srt".into(),
        );
    }
    funasr_transcription_options(
        None,
        options.temperature,
        options.prompt.as_deref(),
        options.language.as_deref(),
        options.max_tokens,
    )?;
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        options.threads,
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
    )));
    let (encoder, decoder) = crate::models::funasr::bundled_sources(source)?;
    let runtime = crate::models::funasr::model::FunAsrRuntime::new(encoder, decoder, pool)?;
    Ok(FunAsrBackend {
        runtime: Arc::new(runtime),
        language: options.language.clone(),
        max_tokens: options.max_tokens.unwrap_or(512),
        prefill_batch_size: options.effective_prefill_batch_size()?,
        repetition_penalty: options.effective_repetition_penalty(),
    })
}

fn is_hy_simulmt_gguf(path: &std::path::Path) -> bool {
    // `hy_v3` is shared by Hy-SimulMT (audio, bundles the `hyv3_speech` tower)
    // and Hy-MT3-30B-A3B (text only). Selecting the audio backend on the bare
    // architecture string would route a text checkpoint into a path that then
    // fails on the missing tower — or, with a tower present, would ignore the
    // audio it was trained on. The projector type is the discriminator.
    crate::format::ggufrs::open_model_source(path, ComponentRole::Llm)
        .ok()
        .is_some_and(|source| {
            source
                .metadata("general.architecture")
                .and_then(MetaValue::to_string_val)
                == Some("hy_v3")
                && crate::models::hy_simulmt::has_speech_tower(source.as_ref())
        })
}

fn build_hy_simulmt(options: &CliOptions) -> Result<HySimulMtBackend, String> {
    if options.mmproj.is_some() {
        return Err("Hy-SimulMT GGUF already contains the audio encoder; omit --mmproj".into());
    }
    if options.temperature.is_some_and(|value| value != 0.0) {
        return Err("Hy-SimulMT requires greedy decoding (--temp 0)".into());
    }
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let n_threads = crate::app::resolve_thread_count(options.threads, available);
    let pool = Arc::new(ComputePool::new(n_threads));
    let runtime = crate::models::hy_simulmt::HySimulMt::from_source_with_compute(
        source.clone(),
        pool,
        options.compute_policy(),
    )?;
    Ok(HySimulMtBackend {
        runtime: Arc::new(runtime),
        language: options.language.clone().unwrap_or_else(|| "zh".into()),
        prompt: options.prompt.clone(),
        max_tokens: options.max_tokens.unwrap_or(512),
        max_context: options.effective_max_context(),
        prefill_batch_size: options.effective_prefill_batch_size()?,
        kv_format: options.kv_format,
    })
}

fn build_audio8(options: &CliOptions) -> Result<Audio8Backend, String> {
    if options.mmproj.is_some() {
        return Err("Audio8 carries its audio tower in --model; omit --mmproj".into());
    }
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    // The pool can have more than one thread because the transcriptions take
    // `compute_lock`, which serializes them: `ComputePool::compute` publishes
    // its closure through shared atomics, so two concurrent requests would
    // otherwise overwrite each other's work.
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        options.threads,
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1),
    )));
    let encoder =
        crate::models::audio8::Audio8Encoder::from_source(Arc::clone(&source), Arc::clone(&pool))?;
    let decoder_source = Arc::clone(&source);
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })?);
    let decoder =
        crate::models::audio8::text::Audio8TextDecoder::from_source(decoder_source, pool)?;
    // Validate the whole contract once at startup rather than per request.
    let specials = audio8_streaming::SpecialTokens::lookup(&tokenizer)?;
    let language = options.language.as_deref().unwrap_or("zh");
    if !matches!(language, "zh" | "en") {
        return Err("Audio8 --language must be zh or en".into());
    }
    let language: &'static str = if language == "en" { "en" } else { "zh" };
    let max_tokens = options.max_tokens.unwrap_or(512);
    // Pin the encoder and decoder in `Box::leak` so per-request
    // `StreamingTranscriber`s can hold a borrow for the server lifetime.
    let encoder: &'static crate::models::audio8::Audio8Encoder = Box::leak(Box::new(encoder));
    let decoder: &'static crate::models::audio8::text::Audio8TextDecoder =
        Box::leak(Box::new(decoder));
    Ok(Audio8Backend {
        encoder: Arc::new(encoder),
        decoder: Arc::new(decoder),
        tokenizer,
        specials,
        language,
        max_tokens,
        compute_lock: Arc::new(std::sync::Mutex::new(())),
    })
}

fn build_cohere_asr(options: &CliOptions) -> Result<CohereAsrBackend, String> {
    crate::app::asr::cohere_asr_v2::validate_cli_flags(options)?;
    if options.mmproj.is_some() {
        return Err(
            "Cohere Transcribe 2 carries its audio frontend and encoder in --model; omit --mmproj"
                .into(),
        );
    }
    if options
        .prompt
        .as_deref()
        .is_some_and(|prompt| !prompt.trim().is_empty())
    {
        return Err(
            "Cohere Transcribe 2 does not accept --prompt; use --language and --transcript-mode"
                .into(),
        );
    }
    if options
        .temperature
        .is_some_and(|temperature| temperature != 0.0)
    {
        return Err("Cohere Transcribe 2 requires greedy decoding; --temp must be 0".into());
    }
    let transcript_mode = options
        .transcript_mode
        .clone()
        .unwrap_or_else(|| "verbatim".into());
    let request_options = crate::models::cohere_asr_v2::TranscribeOptions {
        language: options.language.clone(),
        transcript_mode: transcript_mode.clone(),
        max_tokens: options.max_tokens,
        timestamps: false,
    };
    crate::models::cohere_asr_v2::validate_transcribe_options(&request_options)?;
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        options.threads,
        available,
    )));
    let policy = options.compute_policy();
    let _scope = policy.enter_legacy_scope();
    let model = crate::models::cohere_asr_v2::Model::from_source(source, pool, policy)?;
    Ok(CohereAsrBackend {
        model: Arc::new(model),
        language: request_options.language,
        transcript_mode,
        max_tokens: request_options.max_tokens,
        compute_lock: Arc::new(std::sync::Mutex::new(())),
    })
}

fn is_vibevoice_mmproj(path: &std::path::Path) -> bool {
    let Ok(source) = crate::format::ggufrs::open_model_source(path, ComponentRole::Mmproj) else {
        return false;
    };
    crate::models::vibevoice_asr::is_vibevoice_asr_mmproj(source.as_ref())
}

/// Build the VibeVoice ASR backend and keep it resident.
///
/// The weights are uploaded once and the requests borrow the model, so the
/// backend holds it behind an `Arc`.
fn build_vibevoice(options: &CliOptions) -> Result<VibeVoiceBackend, String> {
    let mmproj_path = options
        .mmproj
        .as_deref()
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or("VibeVoice ASR requires --mmproj".to_string())?;
    let llm_source: Arc<dyn TensorSource> =
        Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        llm_source.metadata(key).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(resolve_thread_count(
        options.threads,
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1),
    )));
    let mmproj_source: Arc<dyn TensorSource> =
        Arc::from(open_or_exit(mmproj_path, ComponentRole::Mmproj));
    let model = crate::models::vibevoice_asr::generate::VibeVoiceAsrModel::from_sources(
        llm_source,
        mmproj_source,
        pool,
        tokenizer,
    )?;
    let streaming = model.config.is_streaming();
    // The two checkpoints get different decode caps: the streaming one
    // decodes a chunk at a time and the offline one the whole utterance.
    let default_max_tokens = if streaming {
        crate::models::vibevoice_asr::generate::DEFAULT_MAX_NEW_TOKENS_PER_CHUNK
    } else {
        crate::models::vibevoice_asr::generate::DEFAULT_MAX_NEW_TOKENS_OFFLINE
    };
    let transcribe_options = crate::models::vibevoice_asr::generate::TranscribeOptions {
        max_new_tokens_per_chunk: options.max_tokens.unwrap_or(default_max_tokens),
        context_info: options.prompt.clone(),
        deterministic_latents: std::env::var_os("VIBEVOICE_ASR_DETERMINISTIC").is_some(),
        seed: options.seed.map(|seed| u64::try_from(seed).unwrap_or(0)),
    };
    Ok(VibeVoiceBackend {
        model: Arc::new(model),
        options: transcribe_options,
        streaming,
    })
}

fn build_tts(options: &CliOptions) -> Result<TtsBackend, String> {
    let source: Arc<dyn TensorSource> = Arc::from(open_or_exit(&options.model, ComponentRole::Llm));
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|k| {
        source.metadata(k).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(options.threads));
    let talker = Arc::new(Qwen3TtsTalker::from_source(source, tokenizer, pool)?);
    let mmproj_path = options
        .mmproj
        .as_deref()
        .ok_or_else(|| "--tts requires --mmproj".to_string())?;
    let mmproj: Arc<dyn TensorSource> = Arc::from(open_or_exit(mmproj_path, ComponentRole::Mmproj));
    let language = normalize_tts_language(options.language.as_deref())?;
    Ok(TtsBackend {
        talker,
        mmproj,
        language,
        temperature: options.temperature.unwrap_or(0.6),
        max_tokens: options.max_tokens.unwrap_or(128),
    })
}

// =============================================================================
// main
// =============================================================================

fn configure_gpu(options: &CliOptions) -> Result<crate::compute::LegacyComputeScope, String> {
    options.validate_compute_mode()?;
    options.compute_policy().configure_cli()
}

fn reject_unsupported_server_modes(options: &CliOptions) -> Result<(), String> {
    if options.preview_dir.is_some() {
        return Err("HTTP previews are returned with stream=true".into());
    }
    if options.decision_request.is_some() {
        return Err("--decision-request is a CLI input; server decisions use /v1/decide".into());
    }
    if options.system_one_request.is_some() || options.adapter.is_some() {
        return Err("--system-one-request is not supported by rust-model-server".into());
    }
    if options.yue2 {
        return Err("--yue2 is not supported by rust-model-server".into());
    }
    if options.dreamx {
        return Err("--dreamx is not supported by rust-model-server".into());
    }
    if options.planner.is_some() || options.perception.is_some() {
        return Err("Qwen-Drive heads are not supported by rust-model-server".into());
    }
    Ok(())
}

pub fn run_server() {
    let _ = env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info,rust_model_inference=info"),
    )
    .try_init();
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        println!("{USAGE}");
        println!("Fish Audio Drama 3: --tts --model <drama-3 directory> [--compute cpu|auto|vulkan] (device path covers DAC) serves POST /v1/audio/speech on 127.0.0.1 by default. See tools/oracle/drama3/README.md.");
        println!("Text-to-video GGUFs (including Wan2.1 T2V) serve POST /v1/videos/generations and return video/mp4. See docs/usage/wan21.md.");
        println!("\nImage super-resolution: --image-upscale --model <ImageSR directory|GGUF> [--vae <VAE directory>] serves POST /v1/images/upscale with an inline base64 image");
        println!(
            "PaddleOCR-VL exposes POST /v1/ocr/elements with image, task and optional stream."
        );
        println!("Unlimited-SVG exposes POST /v1/images/vectorizations with image_base64 and optional max_tokens.");
        println!("MiniMax-H3 serves POST /v1/videos/generations with a prompt and optional inline base64 references. Returns MP4 with stereo audio.");
        println!("VoxCPM2: --model VoxCPM2-BF16.gguf --tts [--steps N] [--cfg-scale F] [--max-tokens N] [--seed U32] [--instruction STYLE] serves POST /v1/audio/speech with input, optional reference_audio_base64 and paired prompt_audio_base64/prompt_text, WAV or streaming PCM at 48 kHz");
        println!("Cohere Transcribe 2: --model <cohere-transcribe-2.0-bf16.gguf|cohere-transcribe-2.0-nano-bf16.gguf> --audio <speech.wav> [--language auto|ar|de|el|en|es|fr|it|ja|ko|nl|pl|pt|vi|zh] [--transcript-mode verbatim|clean] serves POST /v1/audio/transcriptions and /v1/audio/transcriptions_json");
        return;
    }

    // Pre-parse --host/--port (server-only) before passing the rest to the
    // shared CLI parser so the rest of the surface stays in lockstep with
    // the main `rust-model-inference` binary.
    let mut host = None;
    let mut port: u16 = 8080;
    // Off by default: fetching remote URLs from an inference server is an SSRF
    // surface (internal-network probing, request amplification). When enabled,
    // the download still obeys size / timeout / redirect caps and refuses
    // private addresses.
    let mut allow_remote_images = false;
    let mut cli_args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        let arg = raw_args[i].clone();
        match arg.as_str() {
            "--allow-remote-images" => {
                allow_remote_images = true;
                i += 1;
                continue;
            }
            "--host" => {
                if i + 1 < raw_args.len() {
                    host = Some(raw_args[i + 1].clone());
                    i += 2;
                    continue;
                }
            }
            "--port" => {
                if i + 1 < raw_args.len() {
                    port = raw_args[i + 1].parse().unwrap_or(8080);
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        cli_args.push(arg);
        i += 1;
    }

    let mut options = match parse_cli_options(&cli_args) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(2);
        }
    };
    // The standalone server binary enters here without a literal --serve flag.
    options.serve = true;
    if options.translate.is_some() {
        eprintln!("Use POST /v1/translations to select a direction in server mode");
        std::process::exit(2);
    }
    if let Err(error) = reject_unsupported_server_modes(&options) {
        eprintln!("{error}");
        std::process::exit(2);
    }
    let drama3 = options.model.is_dir() && crate::models::drama3::is_model(&options.model);
    // Keep Drama 3 local by default. Providing hosted speech generation
    // to third parties is separately licensed by Fish Audio.
    let host = host.unwrap_or_else(|| if drama3 { "127.0.0.1" } else { "0.0.0.0" }.to_owned());
    let ming_directory =
        !drama3 && !options.image_upscale && ming_image::is_checkpoint_directory(&options.model);
    let source = if drama3 || ming_directory {
        None
    } else {
        crate::format::ggufrs::open_model_source(&options.model, ComponentRole::Llm).ok()
    };
    if source
        .as_deref()
        .is_some_and(crate::models::funasr::is_bundled_funasr)
        && options.audio.is_none()
    {
        options.audio = Some(std::path::PathBuf::from("http"));
    }
    let video_invocation = source
        .as_deref()
        .and_then(crate::models::diffusion::video_generation::Kind::detect);
    if video_invocation.is_none()
        && (options.video_solver.is_some() || options.video_shift.is_some())
    {
        eprintln!("--video-solver and --video-shift require a supported text-to-video model");
        std::process::exit(2);
    }
    let element_invocation = crate::models::paddleocr_vl::matches_directory(&options.model)
        || source
            .as_deref()
            .is_some_and(crate::models::paddleocr_vl::matches_source);
    let voxcpm2 = source
        .as_deref()
        .is_some_and(crate::models::voxcpm2::matches_source);
    // Keep the source for architecture-specific flag validation even when
    // --image-upscale was supplied for a text, speech or element-recognition model.
    let source = source.filter(|source| {
        element_invocation
            || voxcpm2
            || !options.image_upscale
            || crate::app::text::is_template_text_arch(crate::app::text::text_arch(source.as_ref()))
    });
    // `--tts` validation requires non-empty `--prompt` and `--out`, but the
    // server receives both over HTTP. Inject placeholders so validation
    // passes; the real values come from `/v1/audio/speech` requests.
    if options.tts && !drama3 && !element_invocation && !voxcpm2 {
        if options.prompt.as_deref().is_none_or(str::is_empty) {
            options.prompt = Some("placeholder".to_string());
        }
        if options.out.is_none() {
            options.out = Some(std::path::PathBuf::from("placeholder.wav"));
        }
        if options.max_tokens.is_none()
            && !crate::models::pivo::matches_model(&options.model)
            && !crate::app::tts::is_underdog_woof_model(&options.model)
        {
            options.max_tokens = Some(128);
        }
    }
    let image_arch = source
        .as_deref()
        .map(|s| crate::app::text::text_arch(s).to_owned());
    if options.edgeinstant_voice.is_some()
        && image_arch.as_deref() != Some(crate::models::edgeinstant::ARCH)
    {
        eprintln!("--edgeinstant-voice requires an EdgeInstant Thinker");
        std::process::exit(2);
    }
    let template_text = image_arch
        .as_deref()
        .is_some_and(crate::app::text::is_template_text_arch);
    // Motubrain2.0-Base answers the world-action route only, so it is
    // detected before the text backends claim the model.
    let motubrain2_invocation = is_world_action_model(&options, image_arch.as_deref());
    if let Some(arch) = image_arch.as_deref().filter(|_| template_text) {
        if allow_remote_images && !crate::models::template_text::supports_media(arch) {
            eprintln!("Architecture {arch} does not support --allow-remote-images");
            std::process::exit(2);
        }
        if let Err(error) = crate::app::text::validate_template_text_options(arch, &options) {
            eprintln!("{error}");
            std::process::exit(2);
        }
    }
    // Apply the parsed flag before any request can be decoded.
    api::image_input::set_allow_remote(allow_remote_images);
    let iris_invocation = source
        .as_deref()
        .is_some_and(crate::models::diffusion::abot_world_iris::matches_model);
    let joint_video_invocation = source
        .as_deref()
        .is_some_and(crate::models::diffusion::minimax_h3::matches_model);
    let diffusion_kind = source.as_deref().and_then(diffusion::DiffusionKind::detect);
    let ming_invocation = ming_directory || source.as_deref().is_some_and(ming_image::is_arch);
    // AuK requires a separate VAE GGUF and its options skip the image validators.
    let auk_invocation = options.vae.is_some() && source.as_deref().is_some_and(auk::matches_auk);
    let ming_defaults = if ming_invocation {
        Some(
            crate::app::diffusion::ming_image_options(&options, true).unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(2);
            }),
        )
    } else {
        let validation = if let Some(kind) = video_invocation {
            crate::app::video_generation::options(kind, &options, true).map(|_| ())
        } else if element_invocation {
            crate::app::element_recognition::validate_options(&options)
        } else if voxcpm2 {
            crate::app::tts::validate_voxcpm2_options(&options).map(|_| ())
        } else if iris_invocation {
            crate::app::iris_video::validate_iris_flags(&options, true)
        } else if joint_video_invocation {
            crate::app::audio_video::defaults(&options, true).map(|_| ())
        } else if image_arch.as_deref() == Some("pjit") {
            crate::app::diffusion::pjit_options(&options).map(|_| ())
        } else if let Some(kind) = diffusion_kind {
            diffusion::validate_server_options(kind, &options)
        } else if auk_invocation {
            auk::validate_server_options(&options)
        } else if motubrain2_invocation {
            // The world-action flags are the model's own surface, so they are
            // checked here instead of by the generic text validators.
            crate::app::world_action::validate_flags(&options, true).map(|_| ())
        } else {
            validate_cli_options(&options)
        };
        if let Err(error) = validation {
            eprintln!("{error}");
            std::process::exit(2);
        }
        None
    };
    if !options.tts
        && options.audio.is_none()
        && !options.embedding
        && options.model.as_os_str().is_empty()
    {
        eprintln!("{USAGE}");
        std::process::exit(1);
    }

    if drama3 {
        options.report_tts_device_path("drama3");
        eprintln!(
            "Drama 3: requested={:?} scope=backbone+mtp backend=Cpu",
            options.compute_policy()
        );
    }
    // Element recognition owns its compute policy and pools.
    let _compute_scope = (!element_invocation).then(|| {
        let scope = configure_gpu(&options).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(2);
        });
        let available = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1);
        crate::app::cli::init_rayon_global_pool(crate::app::resolve_thread_count(
            options.threads,
            available,
        ));
        scope
    });
    let backend = if motubrain2_invocation {
        build_world_action(&options).map(|engine| Arc::new(Backend::WorldAction(engine)))
    } else if element_invocation {
        crate::app::element_recognition::load(&options, source)
            .map(|model| Arc::new(Backend::PaddleOcrVl(Arc::new(model))))
    } else if voxcpm2 {
        let source = source.expect("VoxCPM2 source was just checked");
        speech::build_voxcpm2(&options, Arc::from(source))
            .map(|backend| Arc::new(Backend::VoxCpm2(backend)))
    } else if let Some(kind) = video_invocation {
        video_generation::build(
            kind,
            &options,
            Arc::from(source.expect("text-to-video model was just detected")),
        )
        .map(|backend| Arc::new(Backend::Video(backend)))
    } else if let Some(defaults) = ming_defaults {
        image_generation::build_ming(&options, source, defaults)
            .map(|model| Arc::new(Backend::MingImage(model)))
    } else if template_text {
        let source = Arc::from(source.expect("text source was just checked"));
        options
            .effective_prefill_batch_size()
            .and_then(|batch| build_text_from_source(&options, source, batch).map(Arc::new))
    } else {
        let auk_source = source.filter(|_| auk_invocation).map(Arc::from);
        build_backend(&options, auk_source)
    };
    let backend = match backend {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Failed to build model backend: {error}");
            std::process::exit(1);
        }
    };
    if options.realtime_vad.is_some() && !matches!(backend.as_ref(), Backend::AudioChat(_)) {
        eprintln!(
            "--realtime-vad requires a Sophon Thinker with audio input and Tag speech output"
        );
        std::process::exit(2);
    }
    let model_name = if matches!(
        backend.as_ref(),
        Backend::MingImage(_) | Backend::PaddleOcrVl(_) | Backend::Drama3(_)
    ) && options.model.is_dir()
    {
        options.model.file_name()
    } else {
        options.model.file_stem()
    }
    .unwrap_or_default()
    .to_string_lossy()
    .into_owned();

    let mode_label = backend.label();
    eprintln!(
        "Model '{}' loaded (mode={}, host={}, port={})",
        model_name, mode_label, host, port
    );

    // The backend may narrow the requested policy: a K-quant ERNIE DiT is
    // slower on the device than on the CPU, so it runs on the CPU the same
    // way the CLI runs it.
    let requested = options.compute_policy();
    let compute = match backend.as_ref() {
        Backend::Diffusion(backend) => backend.compute_policy(requested),
        _ => requested,
    };
    if compute != requested {
        eprintln!("compute scope=ernie_image backend=Cpu reason=kquant_weights_slower_on_device");
    }
    let state = AppState {
        compute,
        model: backend,
        model_name,
        responses: Arc::new(Mutex::new(api::ResponsesStore::default())),
        generation_slot: Arc::new(tokio::sync::Semaphore::new(1)),
    };

    let mut router = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models));
    router = match state.model.as_ref() {
        Backend::Text(text) => router.merge(api::text_backend_routes(text)),
        Backend::MiniCpmO(backend) => {
            let text = &backend.text;
            let mut router = router.merge(api::text_backend_routes(text)).route(
                "/v1/audio/speech",
                post(voice::minicpmo_speech).layer(axum::extract::DefaultBodyLimit::max(
                    crate::app::minicpmo::VOICE_MESSAGE_LIMIT,
                )),
            );
            if backend.voice.audio.is_some() {
                router = router
                    .route("/v1/realtime", get(voice::minicpmo_realtime))
                    .route("/v1/duplex", get(voice::minicpmo_realtime));
            }
            if !text.media.is_some_and(|m| m.audio) {
                // A spoken answer can start from text or an image without an audio tower.
                router = router.route(
                    "/v1/audio/chat",
                    post(audio_chat::handle).layer(axum::extract::DefaultBodyLimit::max(
                        api::body_limit_bytes(text.context_length),
                    )),
                );
            }
            router
        }
        Backend::EdgeInstant(backend) => {
            let router = router.merge(api::text_backend_routes(&backend.text));
            if backend.voice.is_some() {
                router
                    .route("/v1/audio/speech", post(voice::speech))
                    .route("/v1/realtime", get(voice::realtime))
            } else {
                router
            }
        }
        Backend::AceMusic(backend) => router
            .merge(api::text_backend_routes(backend.text()))
            .route("/v1/audio/song", post(ace_music::render)),
        Backend::Flung(_) => router.merge(flung::routes()),
        Backend::Video(_) => router.route(
            "/v1/videos/generations",
            post(video_generation::generate)
                .layer(DefaultBodyLimit::max(video_generation::MAX_JSON_BYTES)),
        ),
        Backend::AudioVideo(_) => router.route(
            "/v1/videos/generations",
            post(audio_video::generate)
                .layer(DefaultBodyLimit::max(crate::app::audio_video::MAX_JSON)),
        ),
        Backend::Iris(_) => router.route(
            "/v1/videos/generations",
            post(iris_video::generate_iris).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
        ),
        Backend::MingImage(_) => router
            .route(
                // A base64 latent at the 2048-level bucket can exceed 5 MiB.
                "/v1/images/generations",
                post(image_generation::generate).layer(DefaultBodyLimit::max(8 * 1024 * 1024)),
            )
            .route(
                "/v1/images/edits",
                post(image_generation::edit).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
            ),
        Backend::Pjit(_) | Backend::Diffusion(_) => {
            router.route("/v1/images/generations", post(image_generation::generate))
        }
        Backend::ImageUpscale(_) => router.route(
            "/v1/images/upscale",
            post(image_upscale::upscale).layer(DefaultBodyLimit::max(
                crate::app::image_upscale::IMAGE_BYTES * 4 / 3 + 4096,
            )),
        ),
        Backend::AudioChat(backend) => {
            let router = router
                .merge(api::routes(api::NO_TEXT_CONTEXT))
                .route("/v1/audio/speech", post(speech_output::handle));
            if backend.realtime.is_some() {
                router
                    .route("/v1/realtime", get(realtime::handle))
                    .route("/v1/duplex", get(realtime::handle))
            } else {
                router
            }
        }
        Backend::WeVisOne(_) => router.merge(api::routes(api::NO_TEXT_CONTEXT)).route(
            "/v1/prediction",
            post(prediction::prediction).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
        ),
        Backend::UnlimitedOcr(_) => router.merge(api::routes(api::NO_TEXT_CONTEXT)),
        Backend::PaddleOcrVl(_) => router.merge(element_recognition::routes()),
        Backend::UnlimitedSvg(_) => router.route(
            "/v1/images/vectorizations",
            post(image_vectorization::generate).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
        ),
        Backend::Embedding(_) | Backend::EmbeddingGemma(_) => router.route(
            "/v1/embeddings",
            post(embeddings).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        ),
        Backend::Asr(_)
        | Backend::FunAsr(_)
        | Backend::Audio8(_)
        | Backend::CohereAsr(_)
        | Backend::DotsScribe(_)
        | Backend::HySimulMt(_)
        | Backend::VibeVoice(_) => router
            .route(
                "/v1/audio/transcriptions",
                post(transcriptions).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
            )
            .route(
                "/v1/audio/transcriptions_json",
                post(transcriptions_json).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
            ),
        Backend::Tts(_) => router.route("/v1/audio/speech", post(speech)),
        Backend::TagSpeech(_) => router.route("/v1/audio/speech", post(speech_output::handle)),
        Backend::ArkTts(_) => router.route(
            "/v1/audio/speech",
            post(audio_speech::speech).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
        ),
        Backend::AudioEnhancement(_) => router.route(
            "/v1/audio/enhancements",
            post(audio::enhance).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        ),
        Backend::Pivo(_) => router.route("/v1/audio/speech", post(speech::synthesize)),
        Backend::Drama3(_) => router.route(
            "/v1/audio/speech",
            // 16 MiB of base64-encoded PCM16 WAV plus the textual request.
            post(speech::synthesize_drama3).layer(DefaultBodyLimit::max(24 * 1024 * 1024)),
        ),
        Backend::UnderdogWoof(_) => {
            router.route("/v1/audio/speech", post(speech::synthesize_underdog_woof))
        }
        Backend::VoxCpm2(_) => router.route(
            "/v1/audio/speech",
            post(speech::synthesize_voxcpm2).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        ),
        Backend::Auk(_) => router
            .route("/v1/audio/speech", post(auk::speech))
            .route("/v1/audio/generations", post(auk::generations)),
        Backend::Rerank(_) => router.route("/v1/rerank", post(rerank::rerank)),
        // CLM scores by cosine, so only the single-question route applies.
        // Grouped does a per-group softmax that has no cosine analogue,
        // and the image routes need a vision encoder the heads never saw.
        // GLiNER2 and CLM both score a caller-supplied label set on one
        // encoder pass, so the single-question route covers them; grouped mode
        // (per-group softmax) and the image routes do not apply.
        Backend::Clm(_) | Backend::Gliner2(_) => {
            router.route("/v1/jev/score", post(api::jev_score))
        }
        // The boundary variant returns spans and classification groups, which
        // `JevResult` cannot hold, so it gets its own request/response shape
        // rather than being bent into the JEV one. Deliberately *not* aliased
        // onto `/v1/jev/score`: a JEV-shaped body there would fail on a missing
        // `schema` field, which reads as a malformed request rather than as
        // "this server does not do that".
        Backend::Gliner2Boundary(_) => router.route("/v1/jev/boundary", post(api::jev_boundary)),
        Backend::Timestral(_) => router.route("/v1/forecast", post(forecast::forecast)),
        Backend::Ocria(_) => router.route(
            page_ocr::ROUTE,
            post(page_ocr::ocr).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        ),
        Backend::Idol(_) => router.route(
            "/v1/3d/generations",
            post(geometry::generate).layer(DefaultBodyLimit::max(16 * 1024 * 1024)),
        ),
        Backend::Decision(_) => router.merge(decision::routes()),
        // The world-action request carries the encoded latent, the text
        // features and the action mask, so it uses the same 384 MiB limit as
        // the CLI request file.
        Backend::WorldAction(_) => router.route(
            "/v1/world/actions",
            post(world_action::predict).layer(DefaultBodyLimit::max(
                crate::app::world_action::MAX_REQUEST_BYTES,
            )),
        ),
    };
    if let Some(text) = state.model.text_backend() {
        if text.media.is_some_and(|media| media.audio) {
            router = router.merge(api::audio_routes(text.context_length));
        }
        if text.supports_video() {
            router = router.merge(api::video_routes(text.context_length));
        }
    }
    if matches!(
        state.model.as_ref(),
        Backend::Text(_)
            | Backend::MiniCpmO(_)
            | Backend::EdgeInstant(_)
            | Backend::WeVisOne(_)
            | Backend::AudioChat(_)
            | Backend::Clm(_)
            | Backend::Gliner2(_)
    ) {
        options.report_jev_device_path(state.model.text_backend().map(|text| text.arch.as_str()));
    }
    let app = router.layer(CorsLayer::permissive()).with_state(state);

    let addr = format!("{}:{}", host, port);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = runtime.block_on(async {
        tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|error| {
                eprintln!("Failed to bind {addr}: {error}");
                std::process::exit(1);
            })
    });
    eprintln!("Server listening on http://{}", addr);
    runtime.block_on(async {
        axum::serve(listener, app).await.unwrap();
    });
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::{configure_gpu, CliOptions};

    #[test]
    fn compute_request_scope_reaches_blocking_workers() {
        use crate::compute::ComputePolicy;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            super::compute_task(ComputePolicy::Cpu, || {
                assert_eq!(ComputePolicy::legacy(), ComputePolicy::Cpu);
                let pool = crate::ComputePool::new(2);
                pool.compute(|_, _| assert!(crate::core::thread_pool::gpu_matmul_disabled()));
            })
            .await
            .unwrap();
            super::compute_task(ComputePolicy::Vulkan, || {
                assert_eq!(ComputePolicy::legacy(), ComputePolicy::Vulkan);
                assert!(!crate::core::thread_pool::gpu_matmul_disabled());
            })
            .await
            .unwrap();
        });
    }

    #[test]
    fn gpu_flag_reaches_shared_switch() {
        let options = CliOptions {
            gpu: true,
            ..CliOptions::default()
        };

        let _scope = configure_gpu(&options).unwrap();

        assert!(crate::ops::float::gpu_requested());
    }

    /// The VibeVoice frontend is identified by the mmproj's projector type,
    /// not by the LLM's architecture: the LLM is a plain `qwen2` decoder, and
    /// the server has to tell a VibeVoice mmproj from a Qwen3-VL one.
    #[test]
    fn the_vibevoice_frontend_is_identified_by_its_projector() {
        use crate::core::tensor::{TensorInfo, TensorSource};
        use crate::MetaValue;
        use std::collections::HashMap;

        struct Source {
            metadata: HashMap<String, MetaValue>,
        }

        impl TensorSource for Source {
            fn metadata(&self, key: &str) -> Option<&MetaValue> {
                self.metadata.get(key)
            }
            fn tensor_info(&self, _name: &str) -> Option<&TensorInfo> {
                None
            }
            fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
                None
            }
        }

        fn source_with(projector: &str) -> Source {
            Source {
                metadata: HashMap::from([
                    (
                        "general.architecture".into(),
                        MetaValue::String("clip".into()),
                    ),
                    ("clip.has_vision_encoder".into(), MetaValue::Bool(false)),
                    ("clip.has_audio_encoder".into(), MetaValue::Bool(true)),
                    ("clip.has_gen_audio_encoder".into(), MetaValue::Bool(false)),
                    (
                        "clip.audio.projector_type".into(),
                        MetaValue::String(projector.into()),
                    ),
                ]),
            }
        }

        assert!(crate::models::vibevoice_asr::is_vibevoice_asr_mmproj(
            &source_with("vibevoice_asr")
        ));
        // Another audio projector in the same `clip` container is not ours.
        assert!(!crate::models::vibevoice_asr::is_vibevoice_asr_mmproj(
            &source_with("qwen2vl")
        ));
    }
}

#[cfg(test)]
mod server_mode_tests {
    use super::{reject_unsupported_server_modes, rerank_probe_flag_conflict, CliOptions};
    use std::path::PathBuf;

    fn options_with(model: &str) -> CliOptions {
        CliOptions {
            model: PathBuf::from(model),
            ..CliOptions::default()
        }
    }

    #[test]
    fn drama3_directory_routes_to_the_same_loader_and_checks_flags_before_loading() {
        use crate::app::cli::{parse_cli_options, validate_cli_options};
        let path = std::env::temp_dir().join(format!(
            "drama3-entry-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("config.json"), r#"{"model_type":"fish_omni"}"#).unwrap();
        let options = |flags: &[&str]| {
            let mut args = vec!["rmi", "--model", path.to_str().unwrap()];
            args.extend_from_slice(flags);
            parse_cli_options(&args.into_iter().map(str::to_owned).collect::<Vec<_>>())
        };
        let output = path.join("speech.wav");
        let cli = options(&[
            "--tts",
            "--prompt",
            "你好。",
            "--out",
            output.to_str().unwrap(),
            "--max-tokens",
            "2",
            "--temp",
            "0",
            "--top-k",
            "1",
            "--top-p",
            "0.7",
            "--seed",
            "12",
            "--compute",
            "auto",
            "--threads",
            "1",
        ])
        .unwrap();
        validate_cli_options(&cli).unwrap();
        let sampling = crate::app::tts::drama3_options(&cli).unwrap();
        assert_eq!(
            (sampling.max_frames, sampling.temperature, sampling.seed),
            (2, 0.0, 12)
        );
        assert_eq!((sampling.top_k, sampling.top_p, cli.threads), (1, 0.7, 1));
        let mut paired = cli;
        paired.ref_audio = Some(path.join("ref.wav"));
        assert!(validate_cli_options(&paired).is_err());
        paired.ref_text = Some("<|im_end|>".into());
        assert!(validate_cli_options(&paired).is_err());
        paired.ref_text = Some("Test.".into());
        validate_cli_options(&paired).unwrap();
        let wav =
            crate::format::wav::encode_wav_pcm16_channels(&[0.25, 0.0, -0.25, 0.0], 44_100, 2)
                .unwrap();
        std::fs::write(path.join("ref.wav"), wav).unwrap();
        let server = options(&["--tts", "--serve"]).unwrap();
        validate_cli_options(&server).unwrap();
        let expected = crate::models::drama3::Model::load(&path).err().unwrap();
        assert_eq!(crate::app::run_tts_cli(&paired).unwrap_err(), expected);
        std::fs::remove_file(path.join("ref.wav")).unwrap();
        assert_eq!(super::build_backend(&server, None).err().unwrap(), expected);
        assert!(validate_cli_options(&options(&["--serve"]).unwrap()).is_err());
        assert!(validate_cli_options(&options(&["--tts"]).unwrap()).is_err());
        let strict = options(&["--tts", "--serve", "--compute", "vulkan"]).unwrap();
        assert_eq!(
            validate_cli_options(&strict).is_ok(),
            cfg!(feature = "vulkan")
        );
        for extra in [
            vec!["--jev"],
            vec!["--audio", "a.wav"],
            vec!["--mmproj", "codec.gguf"],
            vec!["--ref-audio", "ref.wav"],
            vec!["--ref-audio", "ref.wav", "--ref-text", "Hello."],
            vec!["--max-tokens", "bad"],
            vec!["--temp", "bad"],
            vec!["--seed", "-1"],
            vec!["--threads", "bad"],
            vec!["--kv-cache", "f16"],
            vec!["--out", "unused.wav"],
        ] {
            let mut flags = vec!["--tts", "--serve"];
            flags.extend_from_slice(&extra);
            let parsed = options(&flags).unwrap_or_else(|error| panic!("{flags:?}: {error}"));
            assert!(validate_cli_options(&parsed).is_err(), "{flags:?}");
        }
        std::fs::remove_file(path.join("config.json")).unwrap();
        std::fs::remove_dir(path).unwrap();
    }

    #[test]
    fn woof_backend_selects_its_contract_before_projector_tts() {
        let fixture = crate::app::tts::tests::WoofMetadataFixture::new();
        let options = CliOptions {
            model: fixture.0.clone(),
            tts: true,
            serve: true,
            prompt: Some("placeholder".into()),
            voice: Some("juno".into()),
            ..Default::default()
        };
        let Err(error) = super::build_backend(&options, None) else {
            panic!("metadata-only Woof fixture should fail the model contract");
        };
        assert!(error.contains("underdog_woof.config"), "{error}");
    }

    #[tokio::test]
    async fn hy_translation_slot_outlives_a_cancelled_request_until_worker_finishes() {
        use crate::compute::ComputePolicy;
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::sync::{oneshot, Semaphore, TryAcquireError};

        let slot = Arc::new(Semaphore::new(1));
        let (started, ready) = oneshot::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let request_slot = slot.clone();
        let request = tokio::spawn(async move {
            super::hy_transcription_task(ComputePolicy::Cpu, request_slot, move || {
                let _ = started.send(());
                let _ = blocked.recv();
            })
            .unwrap()
            .await
            .unwrap();
        });
        tokio::time::timeout(Duration::from_secs(5), ready)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            super::hy_transcription_task(ComputePolicy::Cpu, slot.clone(), || ()),
            Err(TryAcquireError::NoPermits)
        ));
        request.abort();
        assert!(request.await.unwrap_err().is_cancelled());
        assert!(matches!(
            super::hy_transcription_task(ComputePolicy::Cpu, slot.clone(), || ()),
            Err(TryAcquireError::NoPermits)
        ));

        release.send(()).unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(5), slot.clone().acquire_owned())
            .await
            .unwrap()
            .unwrap();
        drop(permit);
        let next = super::hy_transcription_task(ComputePolicy::Cpu, slot, || 42).unwrap();
        assert_eq!(next.await.unwrap(), 42);
    }

    #[test]
    fn funasr_transcription_rejects_unavailable_request_options() {
        let validate = super::funasr_transcription_options;
        assert!(validate(Some("json"), Some(0.0), None, Some("ko"), Some(128)).is_ok());
        assert!(validate(None, None, None, Some("auto"), None).is_ok());
        assert!(validate(Some("verbose_json"), None, None, None, None).is_err());
        assert!(validate(None, Some(0.5), None, None, None).is_err());
        assert!(validate(None, None, Some("hotwords"), None, None).is_err());
        assert!(validate(None, None, None, Some("ru"), None).is_err());
        assert!(validate(None, None, None, None, Some(0)).is_err());
    }

    #[test]
    fn hy_transcription_rejects_formats_and_non_greedy_options_it_cannot_honor() {
        assert!(super::hy_transcription_options(None, None).is_ok());
        assert!(super::hy_transcription_options(Some("json"), Some(0.0)).is_ok());
        for format in ["text", "srt", "vtt", "verbose_json", ""] {
            assert!(super::hy_transcription_options(Some(format), None).is_err());
        }
        for temperature in [0.5, f32::NAN, f32::INFINITY] {
            assert!(super::hy_transcription_options(None, Some(temperature)).is_err());
        }
    }

    #[test]
    fn asr_transcription_options_preserve_language_and_prompt() {
        let options = super::asr_transcription_options(
            Some("English".into()),
            Some("hotword context".into()),
        );
        assert_eq!(options.language.as_deref(), Some("English"));
        assert_eq!(options.prompt.as_deref(), Some("hotword context"));
        assert_eq!(options.max_new_tokens, 256);
    }

    fn metadata_gguf(name: &str, strings: &[(&str, &str)], bools: &[(&str, bool)]) -> PathBuf {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(((strings.len() + bools.len()) as u64).to_le_bytes());
        for (key, value) in strings {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.bytes());
            bytes.extend(8u32.to_le_bytes()); // GGUF_TYPE_STRING
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.bytes());
        }
        for (key, value) in bools {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.bytes());
            bytes.extend(7u32.to_le_bytes()); // GGUF_TYPE_BOOL
            bytes.push(u8::from(*value));
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        let path = std::env::temp_dir().join(format!(
            "rmi-meta-server-{name}-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn server_asr_rejects_full_omni_vision_mmproj_before_loading_decoder() {
        let model = metadata_gguf(
            "qwen3vlmoe-model",
            &[("general.architecture", "qwen3vlmoe")],
            &[],
        );
        let mmproj = metadata_gguf(
            "qwen3vlmoe-mmproj",
            &[
                ("general.architecture", "clip"),
                ("clip.audio.projector_type", "qwen3a"),
            ],
            &[
                ("clip.has_audio_encoder", true),
                ("clip.has_vision_encoder", true),
            ],
        );
        let options = CliOptions {
            model: model.clone(),
            audio: Some("unused.wav".into()),
            mmproj: Some(mmproj.clone()),
            ..CliOptions::default()
        };
        let error = super::build_asr(&options)
            .err()
            .expect("full Omni vision mmproj must be rejected");
        std::fs::remove_file(model).unwrap();
        std::fs::remove_file(mmproj).unwrap();
        assert!(error.contains("full Qwen3-Omni vision mmproj"), "{error}");
    }

    #[test]
    fn cohere_transcription_rejects_formats_prompts_and_non_greedy_options() {
        assert!(super::cohere_transcription_options(None, None, None).is_ok());
        assert!(super::cohere_transcription_options(Some("json"), Some(0.0), Some("")).is_ok());
        assert!(super::cohere_transcription_options(Some("verbose_json"), None, None).is_ok());
        for format in ["text", "srt", "vtt", ""] {
            assert!(super::cohere_transcription_options(Some(format), None, None).is_err());
        }
        for temperature in [0.5, f32::NAN, f32::INFINITY] {
            assert!(super::cohere_transcription_options(None, Some(temperature), None).is_err());
        }
        assert!(super::cohere_transcription_options(None, None, Some("a prompt")).is_err());
        assert!(super::cohere_transcription_options(None, None, Some(" ")).is_ok());
    }

    /// Minimal `hy_v3` GGUF. `speech` adds the `clip.projector_type` key that
    /// marks a checkpoint as the bundled Hy-SimulMT audio model; without it the
    /// file is a text-only Hy-MT3 checkpoint and must not reach the audio
    /// backend.
    fn hy_arch_gguf(name: &str, speech: bool) -> PathBuf {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(if speech { 2u64 } else { 1u64 }.to_le_bytes());
        let mut string_kv = |bytes: &mut Vec<u8>, key: &str, value: &str| {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.bytes());
            bytes.extend(8u32.to_le_bytes()); // GGUF_TYPE_STRING
            bytes.extend((value.len() as u64).to_le_bytes());
            bytes.extend(value.bytes());
        };
        string_kv(&mut bytes, "general.architecture", "hy_v3");
        if speech {
            string_kv(&mut bytes, "clip.projector_type", "hyv3_speech");
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        let path =
            std::env::temp_dir().join(format!("rmi-hy-server-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn hy_audio_auto_selects_the_bundled_backend_before_qwen_asr() {
        let path = hy_arch_gguf("auto", true);
        let options = CliOptions {
            model: path.clone(),
            audio: Some("unused.wav".into()),
            mmproj: Some("external.gguf".into()),
            compute: Some(crate::compute::ComputePolicy::Auto),
            ..CliOptions::default()
        };
        let result = super::build_backend(&options, None);
        std::fs::remove_file(path).unwrap();
        let error = result
            .err()
            .expect("a bundled model must reject an external audio tower");
        assert!(error.contains("Hy-SimulMT"), "wrong backend: {error}");
        assert!(error.contains("omit --mmproj"), "{error}");
    }

    /// A text-only `hy_v3` checkpoint (Hy-MT3-30B-A3B) must not be mistaken for
    /// the bundled Hy-SimulMT audio model: same `general.architecture`, no
    /// `hyv3_speech` tower. `--audio` on such a file has to reach the text
    /// backend's own error, not the audio path.
    #[test]
    fn hy_text_only_gguf_is_not_routed_to_the_audio_backend() {
        let text_only = hy_arch_gguf("text-only", false);
        let speech = hy_arch_gguf("speech", true);
        assert!(!super::is_hy_simulmt_gguf(&text_only));
        assert!(super::is_hy_simulmt_gguf(&speech));
        std::fs::remove_file(text_only).unwrap();
        std::fs::remove_file(speech).unwrap();
    }

    #[test]
    fn hy_audio_rejects_full_device_vulkan_before_loading() {
        let path = hy_arch_gguf("vulkan", true);
        let options = CliOptions {
            audio: Some("unused.wav".into()),
            compute: Some(crate::compute::ComputePolicy::Vulkan),
            ..options_with(path.to_str().unwrap())
        };
        let result = super::build_backend(&options, None);
        std::fs::remove_file(path).unwrap();
        let error = result.err().expect("unsupported compute mode");
        let expected = if cfg!(feature = "vulkan") {
            "Hy-SimulMT audio path has no Vulkan kernels"
        } else {
            "--features vulkan"
        };
        assert!(error.contains(expected), "{error}");
    }

    #[test]
    fn dreamx_is_rejected_before_backend_construction() {
        let options = CliOptions {
            dreamx: true,
            ..CliOptions::default()
        };

        assert!(reject_unsupported_server_modes(&options)
            .unwrap_err()
            .contains("--dreamx"));
    }

    #[test]
    fn rerank_probe_conflict_is_silent_for_plain_rerank_invocation() {
        // The documented happy path: no other backend flag, so the probe
        // owns the dispatch and nothing is dropped.
        assert!(rerank_probe_flag_conflict(&options_with("Qwen3-Reranker.gguf")).is_none());
    }

    #[test]
    fn rerank_probe_conflict_rejects_clm_head() {
        let options = CliOptions {
            clm_head: Some(PathBuf::from("heads.gguf")),
            ..options_with("Qwen3-Reranker.gguf")
        };
        let error = rerank_probe_flag_conflict(&options).expect("expected conflict");
        assert!(error.contains("--clm-head"), "{error}");
        assert!(error.contains("heads.gguf"), "{error}");
        assert!(error.contains("Qwen3-Reranker.gguf"), "{error}");
    }

    #[test]
    fn rerank_probe_conflict_rejects_gliner2_decide() {
        let options = CliOptions {
            gliner2_decide: true,
            ..options_with("Qwen3-Reranker.gguf")
        };
        let error = rerank_probe_flag_conflict(&options).expect("expected conflict");
        assert!(error.contains("--gliner2-decide"), "{error}");
        assert!(error.contains("DeBERTa"), "{error}");
    }

    #[test]
    fn rerank_probe_conflict_rejects_mmproj() {
        let options = CliOptions {
            mmproj: Some(PathBuf::from("vision.gguf")),
            ..options_with("Qwen3-Reranker.gguf")
        };
        let error = rerank_probe_flag_conflict(&options).expect("expected conflict");
        assert!(error.contains("--mmproj"), "{error}");
        assert!(error.contains("vision.gguf"), "{error}");
    }

    #[test]
    fn rerank_probe_conflict_reports_first_conflicting_flag_only() {
        // clm_head is checked first; a caller who set both should still
        // get one actionable message rather than a concatenated wall.
        let options = CliOptions {
            clm_head: Some(PathBuf::from("heads.gguf")),
            gliner2_decide: true,
            ..options_with("Qwen3-Reranker.gguf")
        };
        let error = rerank_probe_flag_conflict(&options).expect("expected conflict");
        assert!(error.contains("--clm-head"), "{error}");
        assert!(!error.contains("--gliner2-decide"), "{error}");
    }

    #[test]
    fn world_action_models_are_selected_by_the_release_layout_or_the_arch() {
        // The GGUF names the world-action architecture.
        let options = CliOptions {
            model: PathBuf::from("motubrain2.gguf"),
            ..Default::default()
        };
        assert!(super::is_world_action_model(&options, Some("motubrain2")));
        assert!(!super::is_world_action_model(&options, Some("qwen3")));
        assert!(!super::is_world_action_model(&options, None));
        // The Base directory is recognized by its release configuration.
        let directory =
            std::env::temp_dir().join(format!("rmi-motubrain2-selection-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("config.json"),
            r#"{"video_dim":1,"action_dim":1,"video_rope":1,"bridge_start":1}"#,
        )
        .unwrap();
        let options = CliOptions {
            model: directory.clone(),
            ..Default::default()
        };
        assert!(super::is_world_action_model(&options, None));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn world_action_server_refuses_the_cli_request_file() {
        // The HTTP route takes the request in the body, so the CLI input
        // file is refused instead of being ignored.
        let options = CliOptions {
            model: PathBuf::from("motubrain2.gguf"),
            world_action_request: Some(PathBuf::from("request.json")),
            serve: true,
            ..Default::default()
        };
        let error = crate::app::world_action::validate_flags(&options, true)
            .expect_err("the CLI request file must be refused");
        assert!(error.contains("POST /v1/world/actions"), "{error}");
        // A text-only flag is not part of the world-action surface.
        let options = CliOptions {
            model: PathBuf::from("motubrain2.gguf"),
            supplied_flags: vec!["--max-tokens".into()],
            serve: true,
            ..Default::default()
        };
        let error = crate::app::world_action::validate_flags(&options, true)
            .expect_err("the text flag must be refused");
        assert!(error.contains("--max-tokens"), "{error}");
    }

    #[test]
    fn world_action_backend_reports_a_missing_model() {
        let options = CliOptions {
            model: PathBuf::from("/nonexistent/motubrain2.gguf"),
            ..Default::default()
        };
        let Err(error) = super::build_world_action(&options) else {
            panic!("a missing model must not build a world-action backend");
        };
        assert!(error.contains("Motubrain"), "{error}");
    }
}

#[cfg(test)]
mod embedding_request_tests {
    use super::{data_url_base64, parse_embedding_items, EmbeddingItem};

    fn request(input: Option<serde_json::Value>) -> super::EmbeddingRequest {
        super::EmbeddingRequest {
            model: None,
            input,
            encoding_format: None,
            audio: None,
            image: None,
            video: None,
            prompt: None,
        }
    }

    #[test]
    fn content_list_text_and_image_blocks_become_items() {
        let items = parse_embedding_items(&request(Some(serde_json::json!([
            "plain text item",
            {
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                    {"type": "text", "text": "cat"}
                ]
            }
        ]))))
        .unwrap();
        assert_eq!(items.len(), 2);
        match (&items[0], &items[1]) {
            (EmbeddingItem::Text(text), EmbeddingItem::Media { prompt, image, .. }) => {
                assert_eq!(text, "plain text item");
                assert_eq!(prompt, "cat");
                assert_eq!(image.as_deref(), Some("aGVsbG8="));
            }
            other => panic!("unexpected items: {other:?}"),
        }
    }

    #[test]
    fn content_list_audio_and_video_blocks_are_folded() {
        let items = parse_embedding_items(&request(Some(serde_json::json!([
            {
                "content": [
                    {"type": "input_audio", "input_audio": {"data": "c2FtcGxl"}},
                    {"type": "text", "text": "caption"}
                ]
            },
            {
                "content": [
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,dmlkZW8="}}
                ]
            }
        ]))))
        .unwrap();
        assert_eq!(items.len(), 2);
        match (&items[0], &items[1]) {
            (EmbeddingItem::Media { prompt, audio, .. }, EmbeddingItem::Media { video, .. }) => {
                assert_eq!(prompt, "caption");
                assert_eq!(audio.as_deref(), Some("c2FtcGxl"));
                assert_eq!(video.as_deref(), Some("dmlkZW8="));
            }
            other => panic!("unexpected items: {other:?}"),
        }
    }

    #[test]
    fn content_list_rejects_non_media_blocks() {
        let error = parse_embedding_items(&request(Some(serde_json::json!([
            {"content": [{"type": "audio_url", "audio_url": {"url": "x"}}]}
        ]))))
        .unwrap_err();
        assert!(error.contains("unsupported content block type"), "{error}");
    }

    #[test]
    fn data_url_base64_accepts_the_two_source_shapes() {
        assert_eq!(
            data_url_base64("data:image/png;base64,aGVsbG8=").unwrap(),
            "aGVsbG8="
        );
        assert_eq!(data_url_base64("c2FtcGxl").unwrap(), "c2FtcGxl");
        assert!(data_url_base64("https://example.com/a.png").is_err());
        assert!(data_url_base64("data:image/png,abc").is_err());
    }

    #[test]
    fn top_level_media_fields_win_over_input() {
        let mut reference = request(Some(serde_json::json!(["ignored text"])));
        reference.image = Some("dG9wLWxldmVs".to_string());
        let items = parse_embedding_items(&reference).unwrap();
        assert_eq!(items.len(), 1);
        match &items[0] {
            EmbeddingItem::Media { image, .. } => {
                assert_eq!(image.as_deref(), Some("dG9wLWxldmVs"));
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }
}
