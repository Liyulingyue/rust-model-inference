//! Generation runtime types shared by the CLI and the HTTP server.
//!
//! Phase 2-3 of the CLI/HTTP unification
//! (see `docs/develop/TEXT_RUNTIME_UNIFICATION.md`). The per-arch adapters
//! in `app::text::runtime` implement [`TextRuntime`]; the server holds
//! `Box<dyn TextRuntime>` and streams through a [`TokenSink`].
//!
//! Lives under `ops` (not `core`) because it is transport-agnostic glue
//! between model code and I/O, and `ops::*` is already re-exported at the
//! crate root for the server's convenience.

/// What a generation call needs.
#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub token_ids: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    /// Decoded image bytes (PNG/JPEG/...) attached to the prompt turn. Empty
    /// for text-only. Adapters that have no vision path must ignore them, and
    /// the caller should reject earlier when the arch cannot take images.
    pub images: Vec<Vec<u8>>,
    pub video: Option<std::sync::Arc<VideoInput>>,
}

/// Sampled RGB frames and the timestamp of each temporal patch.
#[derive(Debug)]
pub struct VideoInput {
    pub(crate) frames: Vec<image::RgbImage>,
    pub(crate) timestamps: Vec<f64>,
}

impl GenerationRequest {
    pub fn new(token_ids: Vec<u32>, max_new_tokens: usize) -> Self {
        Self {
            token_ids,
            max_new_tokens,
            sampling: SamplingParams::default(),
            images: Vec::new(),
            video: None,
        }
    }
}

/// Which per-request sampling overrides a runtime honors.
///
/// The runtime is the only authority. The HTTP server derives its
/// accept-or-drop decision from it and the CLI derives the same decision
/// from it, so the two entry points cannot disagree about the same knob.
/// A runtime that ignores an override says so here, instead of leaving the
/// caller to infer it from a missing default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankedSampling {
    /// A per-request `top_k` reaches the sampler; this is the runtime's own
    /// default. `Some(0)` selects the complete distribution.
    pub top_k: Option<usize>,
    /// A per-request `top_p` reaches the sampler; this is the model's own
    /// default threshold.
    pub top_p: Option<f64>,
    /// A per-request `seed` reaches the sampler.
    pub seed: bool,
}

impl RankedSampling {
    /// Nothing is honored: the runtime's own defaults apply.
    pub const NONE: Self = Self {
        top_k: None,
        top_p: None,
        seed: false,
    };
}

/// Sampling inputs for the selected runtime.
#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    /// The nucleus threshold, or `None` for the runtime's own default.
    ///
    /// `None` means **the runtime's own default applies**, in every entry
    /// point: the CLI leaves it alone, and the HTTP server fills in the
    /// model's default when it echoes the request. A runtime without a
    /// nucleus default does no nucleus filtering at all -- the same thing
    /// the old `1.0` default meant -- and `Some(1.0)` asks for the same
    /// thing explicitly, so the two spellings agree.
    ///
    /// It never means "use the caller's default" or "pick one at random":
    /// a runtime that ignores a per-request override says so through
    /// [`TextRuntime::ranked_sampling`], and the HTTP API *drops* a
    /// `top_p` it does not take -- a runtime that does not take one
    /// answers `SamplingSupport::Temperature`. That is the API saying
    /// which knobs it takes, not the sampling contract drifting.
    pub top_p: Option<f64>,
    pub repetition_penalty: f32,
    /// Number of initial positions at which stop tokens must be masked.
    pub min_tokens: usize,
    /// Per-token additive logit offsets, before the repetition penalty.
    pub logit_bias: Vec<(u32, f32)>,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 1,
            top_p: None,
            repetition_penalty: 1.0,
            min_tokens: 0,
            logit_bias: Vec::new(),
            seed: None,
        }
    }
}

/// Result of a generation.
#[derive(Clone, Debug)]
pub struct GeneratedText {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub finish: Finish,
}

/// Why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// `max_new_tokens` reached.
    Limit,
    /// The runtime hit the model's eos / `im_end` id.
    Eos,
    /// A stop sequence matched.
    Sequence,
    /// The sink returned [`Flow::Stop`] (client disconnected / cancelled).
    Cancelled,
}

/// Continue-or-stop answer from a [`TokenSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

/// Receives decoded text as it is produced. Streaming callers (HTTP SSE)
/// write each chunk; batch callers (CLI) accumulate and print.
pub trait TokenSink {
    fn push_text(&mut self, chunk: &str) -> Flow;

    /// A model asked for a tool call.
    ///
    /// Architectures whose chat template spells tool calls out with their own
    /// markers (Inkling 2's `<|content_invoke_tool_json|>`) report the call
    /// here instead of as text, so the transport can turn it into the
    /// protocol's `tool_calls` events. Sinks that cannot act on a tool call
    /// ignore it.
    fn push_tool_call(&mut self, _name: &str, _arguments: &serde_json::Value) -> Flow {
        Flow::Continue
    }
}

/// Shared "should generation stop after this token?" rule.
///
/// Extracted from the llama trunk so the CLI and every adapter agree on the
/// eos / `im_end` / `max_new_tokens` / `bench` semantics instead of each
/// re-deriving them (they used to differ: the old server loops checked
/// `im_end` everywhere but `bench` nowhere).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepAction {
    /// Keep generating.
    Continue,
    /// eos or `im_end` was sampled.
    StopEos,
    /// `max_new_tokens` reached.
    StopLimit,
}

pub fn stop_after_sample(
    chosen: u32,
    generated: usize,
    max_new_tokens: usize,
    bench: bool,
    eos_id: Option<u32>,
    im_end_id: Option<u32>,
) -> StepAction {
    if !bench && (Some(chosen) == eos_id || Some(chosen) == im_end_id) {
        return StepAction::StopEos;
    }
    // Pre-push semantics: the pending token still counts toward the budget,
    // so stop only once `generated` already reached it. (The old llama loop
    // checked `generated_tokens.len() >= max_tokens` before pushing.)
    if generated >= max_new_tokens {
        return StepAction::StopLimit;
    }
    StepAction::Continue
}

/// Per-arch generation adapter. The server builds one at startup and calls
/// `generate` per request; the CLI keeps its arch `run_inference` functions.
pub trait TextRuntime: Send {
    /// Architecture string, matching the GGUF `general.architecture`.
    fn arch(&self) -> &str;
    /// Maximum context (prompt + generated) the runtime's KV cache holds.
    /// Used by the server to reject requests that would overflow.
    fn context_length(&self) -> usize;
    /// Which per-request sampling overrides this runtime honors.
    ///
    /// One answer for both entry points. The HTTP server derives its
    /// accept-or-drop decision from it, and the CLI derives the same
    /// decision from it, so the two cannot disagree about the same knob.
    ///
    /// The model's own defaults travel with their capabilities. Supporting
    /// a per-request `top_k` or `top_p` includes the respective default.
    /// This is the **only** source of a model-specific default: the HTTP
    /// side reads it to decide whether the API takes a `top_p` at all, and
    /// the sampler reads it when a request does not carry one. A runtime
    /// that read the GGUF metadata on the side instead would change the
    /// HTTP default sampling without the request changing, and the two
    /// entry points would answer differently.
    fn ranked_sampling(&self) -> RankedSampling {
        RankedSampling::NONE
    }
    /// Check request sampling options before starting a streaming response.
    fn validate_temperature(&self, _temperature: f32) -> Result<(), String> {
        Ok(())
    }
    /// Reject invalid input before an HTTP response starts streaming. This
    /// must not run model inference; adapters may account for media expansion.
    fn validate_request(
        &self,
        _token_ids: &[u32],
        _images: &[Vec<u8>],
        _max_new_tokens: usize,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Validate before generation and return the expanded prompt length when
    /// the adapter can determine it without inference.
    fn preflight_prompt(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<Option<usize>, String> {
        self.validate_request(token_ids, images, max_new_tokens)?;
        Ok(None)
    }
    fn validate_video_request(&self, _request: &GenerationRequest) -> Result<(), String> {
        Err("this text runtime does not support video input".into())
    }
    /// Check decoder restrictions before streaming. Scoring only needs video prefill.
    fn validate_video_generation(&self, request: &GenerationRequest) -> Result<(), String> {
        self.validate_video_request(request)
    }
    /// Generate from `request.token_ids`, streaming decoded chunks to `sink`.
    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String>;

    /// Reject audio requests before the entry point decodes an upload. This
    /// checks the runtime/component contract only; it must not run inference.
    fn validate_audio_capability(&self) -> Result<(), String> {
        Err("this text runtime does not support audio input".into())
    }

    /// Independent audio scoring state over the same model weights.
    fn fork_audio_scorer(&self) -> Option<Box<dyn TextRuntime>> {
        None
    }

    /// Audio is mono 16kHz F32 PCM, in prompt-placeholder order.
    fn validate_audio_request(
        &self,
        _request: &GenerationRequest,
        _audio: &[Vec<f32>],
    ) -> Result<(), String> {
        Err("this text runtime does not support audio input".into())
    }

    fn generate_audio(
        &mut self,
        _request: &GenerationRequest,
        _audio: &[Vec<f32>],
        _sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        Err("this text runtime does not support audio input".into())
    }

    /// Last-position logits for audio-conditioned candidate scoring.
    fn audio_logits(&mut self, _ids: &[u32], _audio: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        Err("this text runtime does not support audio scoring".into())
    }

    fn audio_request_logits(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        if !request.images.is_empty() {
            return Err("this text runtime does not support scoring audio with images".into());
        }
        self.audio_logits(&request.token_ids, audio)
    }

    /// Last-position logits using the same text/image preparation as generation.
    fn logits(&mut self, _request: &GenerationRequest) -> Result<Vec<f32>, String> {
        Err("this text runtime does not support candidate scoring".into())
    }
}

/// Shared handle type for the server: a `Mutex` around the per-arch adapter.
/// The server serializes on it (`generation_slot` already does too), and the
/// mutex is what lets [`Qwen35TextRuntime`] hand out `&mut model` per request.
pub type TextRuntimeHandle = std::sync::Mutex<Box<dyn TextRuntime>>;

/// Collects all chunks into one string. Used by tests and by the HTTP
/// non-streaming path.
#[derive(Default)]
pub struct CollectSink {
    pub text: String,
}

impl TokenSink for CollectSink {
    fn push_text(&mut self, chunk: &str) -> Flow {
        self.text.push_str(chunk);
        Flow::Continue
    }
}

/// Writes every chunk to stdout, flushing after each — the CLI's terminal
/// behaviour, factored out so adapters can reuse it.
pub struct StdoutSink;

impl TokenSink for StdoutSink {
    fn push_text(&mut self, chunk: &str) -> Flow {
        use std::io::Write;
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let _ = out.write_all(chunk.as_bytes());
        let _ = out.flush();
        Flow::Continue
    }

    /// The CLI has no tool-calling entry, but the model's request must not
    /// disappear: print it so the operator can see what it wanted.
    fn push_tool_call(&mut self, name: &str, arguments: &serde_json::Value) -> Flow {
        use std::io::Write;
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let _ = writeln!(out, "[tool call] {name} {arguments}");
        let _ = out.flush();
        Flow::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sampling capability must have **one** answer per runtime.
    ///
    /// TODO-140 recorded the danger: a second trait method for the top_k
    /// default would merge **without a text conflict** and would split the
    /// answer again — the HTTP tier comes from one and the value from the
    /// other, so the two would disagree with no compile error and no
    /// failing test. `RankedSampling` carries both questions ("does this
    /// runtime honor a per-request top_k" and "what is its own default"),
    /// so the trait must not grow a second member for it.
    ///
    /// The check is on the **source**: a method that does not exist cannot
    /// be called, so the only way to catch the regression is to look at
    /// what the trait declares.
    #[test]
    fn the_sampling_capability_has_one_answer() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ops/generation_runtime.rs");
        let source = std::fs::read_to_string(&path).expect("the trait's own file");
        let start = source
            .find("pub trait TextRuntime")
            .expect("the trait is in this file");
        let block = &source[start..];
        let end = block.find("\n}").expect("the trait ends");
        let block = &block[..end];
        for line in block.lines() {
            let line = line.trim();
            // A member that answers a sampling question on its own. The
            // capability method is the one exception, and it carries no
            // "top_k" in its name.
            if line.starts_with("fn ") && line.contains("top_k") {
                panic!("the trait must not expose a second top_k member: {line}");
            }
        }
        // The same split in another file would be the same two answers.
        // The needle is built at run time so this test does not match
        // itself.
        let forbidden = ["default", "top", "k"].join("_");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut hits = Vec::new();
        for file in rust_files(&root) {
            let relative = file.strip_prefix(&root).unwrap().to_string_lossy();
            if relative == "ops/generation_runtime.rs" {
                continue;
            }
            let code = std::fs::read_to_string(&file)
                .unwrap()
                .lines()
                // A comment does not declare anything.
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            let count = code.matches(&forbidden).count();
            if count > 0 {
                hits.push((relative.to_string(), count));
            }
        }
        assert!(
            hits.is_empty(),
            "a second source of the top_k default appeared: {hits:?}"
        );
    }

    /// Every Rust file under `dir`.
    fn rust_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).expect("the source tree is next to the test") {
            let path = entry.unwrap().path();
            if path.is_dir() {
                out.extend(rust_files(&path));
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                out.push(path);
            }
        }
        out.sort();
        out
    }

    #[test]
    fn collect_sink_accumulates() {
        let mut sink = CollectSink::default();
        assert_eq!(sink.push_text("a"), Flow::Continue);
        assert_eq!(sink.push_text("b"), Flow::Continue);
        assert_eq!(sink.text, "ab");
    }

    #[test]
    fn sampling_defaults_pin_server_conventions() {
        // The server's HTTP default temperature (protocol.rs) and the
        // no-op repetition penalty used by the llama family.
        let params = SamplingParams::default();
        assert!((params.temperature - 0.6).abs() < f32::EPSILON);
        assert_eq!(params.top_k, 1);
        assert_eq!(params.top_p, None);
        assert!((params.repetition_penalty - 1.0).abs() < f32::EPSILON);
        assert!(params.seed.is_none());
    }

    #[test]
    fn generation_request_new_defaults_sampling() {
        let request = GenerationRequest::new(vec![1, 2, 3], 16);
        assert_eq!(request.token_ids, vec![1, 2, 3]);
        assert_eq!(request.max_new_tokens, 16);
        assert!((request.sampling.temperature - 0.6).abs() < f32::EPSILON);
    }

    #[test]
    fn text_only_adapters_refuse_audio_by_default() {
        struct TextOnly;
        impl TextRuntime for TextOnly {
            fn arch(&self) -> &str {
                "text-only-test"
            }
            fn context_length(&self) -> usize {
                16
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<GeneratedText, String> {
                unreachable!("audio must not call the ordinary text path")
            }
        }
        let mut runtime = TextOnly;
        let request = GenerationRequest::new(vec![1], 1);
        assert!(runtime
            .validate_audio_request(&request, &[vec![0.0; 16]])
            .is_err());
        assert!(runtime
            .generate_audio(&request, &[vec![0.0; 16]], &mut CollectSink::default())
            .is_err());
    }

    #[test]
    fn temperature_sampler_greedy_matches_argmax() {
        let logits = [0.1f32, 5.0, 0.2, -1.0];
        assert_eq!(
            crate::ops::sampling::sample_greedy_or_temperature(&logits, 0.0).unwrap(),
            1
        );
    }

    #[test]
    fn stop_after_sample_honours_eos_and_limit() {
        // eos stops, even at generated == max - 1.
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(7, 3, 4, false, Some(7), None),
            StepAction::StopEos
        );
        // im_end stops too (qwen chat template uses it instead of eos).
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(9, 0, 100, false, None, Some(9)),
            StepAction::StopEos
        );
        // ordinary token keeps going below the limit.
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(1, 2, 10, false, Some(7), None),
            StepAction::Continue
        );
        // Pre-push semantics: `generated == max` means the budget is spent and
        // the pending token is not emitted; one below means it still is.
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(1, 10, 10, false, Some(7), None),
            StepAction::StopLimit
        );
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(1, 9, 10, false, Some(7), None),
            StepAction::Continue
        );
        // bench disables the eos stop so throughput runs are not cut short.
        assert_eq!(
            crate::ops::generation_runtime::stop_after_sample(7, 0, 10, true, Some(7), None),
            StepAction::Continue
        );
    }

    #[test]
    fn llama_sampler_is_reproducible_for_the_same_history() {
        let mut a = crate::ops::sampling::LlamaSampler::new(40, 0.95);
        let mut b = crate::ops::sampling::LlamaSampler::new(40, 0.95);
        let logits: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25).collect();
        for _ in 0..4 {
            let mut la = logits.clone();
            let mut lb = logits.clone();
            assert_eq!(
                a.sample(&mut la, 0.7, 1.0),
                b.sample(&mut lb, 0.7, 1.0),
                "same history must sample the same token"
            );
        }
    }

    #[test]
    fn llama_sampler_greedy_matches_argmax() {
        let mut sampler = crate::ops::sampling::LlamaSampler::new(40, 0.95);
        let mut logits = vec![0.1f32, 9.0, 0.2];
        assert_eq!(sampler.sample(&mut logits, 0.0, 1.0), 1);
    }

    #[test]
    fn temperature_sampler_single_candidate_is_deterministic() {
        // With one candidate every temperature returns it.
        assert_eq!(
            crate::ops::sampling::sample_greedy_or_temperature(&[3.0], 0.7).unwrap(),
            0
        );
    }
}
