//! Per-arch text-generation adapters.
//!
//! Phase 3 of the CLI/HTTP unification
//! (see `docs/develop/TEXT_RUNTIME_UNIFICATION.md`). Each adapter wraps one
//! architecture family behind the shared [`TextRuntime`] shape:
//!
//! * [`LlamaTextRuntime`] — llama / nanbeige / exaone / k2-horizon / granite /
//!   MiniCPM5-1B, driving `LlamaSession::forward_logits_per_token`.
//! * [`Qwen3TextRuntime`] — qwen3 / qwen3vl text-only, driving the existing
//!   `generate_streaming_until` (already sink-shaped).
//! * [`HybridTextRuntime`] — qwen35 / edge0, with explicit model dispatch.
//! * [`Lfm2MoeTextRuntime`] — lfm2moe, driving `forward_token`.
//!
//! The HTTP layer calls [`build_text_runtime`] once at startup and then only
//! talks to `Box<dyn TextRuntime>`; no per-arch match remains in the server.
//!
//! CLI behavior is unchanged — the CLI still calls the arch `run_inference`
//! functions. These adapters are what replaces the server's four hand-written
//! decode loops.
use crate::app::cli::KvFormat;
use crate::core::tensor::TensorSource;
use crate::models::hybrid::HybridTextModel;
use crate::models::llama::trunk::{build_prompt_tokens, LlamaSession};
use crate::models::qwen35::trunk::session::resident;
use crate::models::sophon_realtime::MediaCapabilities;
use crate::ops::generation_runtime::StepAction;
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, TextRuntime, TokenSink,
};
use crate::ops::sampling::sample_greedy_or_temperature;
use crate::ops::sampling::{Lfm2MoeSampler, LlamaSampler};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// Runtime-level defaults, kept in ONE place.
///
/// Every value here must stay in lockstep with the CLI's own resolution
/// (`app::cli::validate::resolve_cli_generation_options`,
/// `CliOptions::effective_prefill_batch_size` / `effective_max_context`);
/// `runtime_options_match_cli_defaults` in the test module fails if they
/// drift. Adapters must never re-derive these.
pub mod defaults {
    use crate::app::cli::KvFormat;

    /// Same as `core::prefill::DEFAULT_PREFILL_BATCH_SIZE` (64).
    pub const PREFILL_BATCH_SIZE: usize = 64;
    /// Same as `CliOptions::DEFAULT_MAX_CONTEXT` (8192).
    pub const MAX_CONTEXT: usize = 8192;
    /// Same as `CliOptions::default()` — F32. Previously frozen at F16 to
    /// preserve legacy HTTP numerics, but the CLI/HTTP sentinel proved that
    /// choice was itself the divergence: the CLI runs F32 by default, so HTTP
    /// answered differently for the same prompt. Matching the CLI default is
    /// the whole point of these constants.
    pub const KV_FORMAT: KvFormat = KvFormat::F32;
    /// 0 means "let the pool decide", matching `resolve_thread_count(0, _)`.
    pub const THREADS: usize = 0;
}

/// Upper bound on vision placeholder tokens per request.
///
/// A 2400x2400 photo expands to ~4096 vision tokens, and at that size the
/// prefill dominates (on a small model it effectively stalls) the request.
/// 2048 keeps normal images (the docs' apple.png is 117) working while making
/// the failure explicit instead of a multi-minute hang.
const MAX_VISION_TOKENS: usize = 2048;
type Qwen3Prefill = (
    Vec<u32>,
    Option<Vec<f32>>,
    Option<Vec<f32>>,
    Vec<[usize; 4]>,
);

/// What a caller needs to construct a runtime.
///
/// Build it with [`RuntimeOptions::from_model`] and override only what the
/// caller actually wants to change; the remaining fields carry the defaults
/// above, so the server, tests, and any future front-end cannot disagree.
#[derive(Clone)]
pub struct RuntimeOptions {
    pub compute: crate::compute::ComputePolicy,
    pub threads: usize,
    pub kv_format: KvFormat,
    pub max_context: usize,
    pub prefill_batch_size: usize,
    /// Reuse the server's already-loaded source handle (the same GGUF mmap).
    pub source: Arc<dyn TensorSource>,
    /// The compute pool the server built for this model.
    pub pool: Arc<crate::core::thread_pool::ComputePool>,
    /// The tokenizer the server built for this model.
    pub tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    /// Optional multimodal projector (the server's `--mmproj`). Required for
    /// image input; without it an image-bearing request fails with a clear
    /// error instead of silently dropping the images.
    pub mmproj: Option<Arc<dyn TensorSource>>,
    pub audio_mmproj: Option<Arc<dyn TensorSource>>,
    /// How many tokens the MTP draft head may propose per speculative
    /// decoding round. Zero keeps the one-token-at-a-time decode.
    pub mtp_draft: usize,
    /// Optional DFlash / DSpark sidecar GGUF (the CLI's `--dspark-model`):
    /// a draft model that proposes blocks of tokens the target verifies in
    /// a single forward pass. Only the `qwen35` trunk target is supported,
    /// and only greedy, text-only requests take the speculative path.
    pub dspark_model: Option<Arc<dyn TensorSource>>,
    /// The n-gram self-speculative draft (llama.cpp's `ngram-simple`): the
    /// committed token history proposes drafts and the target verifies
    /// them. `ngram_draft` is the per-round draft length (`size_m`) and
    /// `ngram_lookup` the lookup n-gram size (`size_n`, upstream default
    /// 12); a zero draft length keeps the plain decode. No second model is
    /// involved.
    pub ngram_draft: usize,
    /// The lookup n-gram size for [`Self::ngram_draft`].
    pub ngram_lookup: usize,
}

impl RuntimeOptions {
    /// Canonical constructor: every field starts at `defaults::*`.
    pub fn from_model(
        source: Arc<dyn TensorSource>,
        pool: Arc<crate::core::thread_pool::ComputePool>,
        tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    ) -> Self {
        Self {
            compute: crate::compute::ComputePolicy::Cpu,
            threads: defaults::THREADS,
            kv_format: defaults::KV_FORMAT,
            max_context: defaults::MAX_CONTEXT,
            prefill_batch_size: defaults::PREFILL_BATCH_SIZE,
            source,
            pool,
            tokenizer,
            mmproj: None,
            audio_mmproj: None,
            mtp_draft: 0,
            dspark_model: None,
            ngram_draft: 0,
            ngram_lookup: crate::core::ngram::NGRAM_SIMPLE_SIZE_N,
        }
    }

    /// Turn the decode into a speculative one with the MTP draft head.
    pub fn with_mtp_draft(mut self, n_drafts: usize) -> Self {
        self.mtp_draft = n_drafts;
        self
    }

    /// Turn the decode into a speculative one driven by a DFlash / DSpark
    /// sidecar. The sidecar takes over drafting from the MTP head when both
    /// are set (the CLI's rule).
    pub fn with_dspark_model(mut self, sidecar: Option<Arc<dyn TensorSource>>) -> Self {
        self.dspark_model = sidecar;
        self
    }

    /// Turn the decode into a speculative one driven by the committed
    /// token history (llama.cpp's `ngram-simple`).
    pub fn with_ngram_draft(mut self, n_drafts: usize) -> Self {
        self.ngram_draft = n_drafts;
        self
    }

    /// Set the lookup n-gram size for [`Self::with_ngram_draft`] (upstream's
    /// `size_n`, default 12).
    pub fn with_ngram_lookup(mut self, size_n: usize) -> Self {
        self.ngram_lookup = size_n;
        self
    }

    pub fn with_compute(mut self, policy: crate::compute::ComputePolicy) -> Self {
        self.compute = policy;
        self
    }

    pub fn with_mmproj(mut self, mmproj: Option<Arc<dyn TensorSource>>) -> Self {
        self.mmproj = mmproj;
        self
    }

    pub fn with_audio_mmproj(mut self, audio: Option<Arc<dyn TensorSource>>) -> Self {
        self.audio_mmproj = audio;
        self
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    pub fn with_max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    pub fn with_kv_format(mut self, kv_format: KvFormat) -> Self {
        self.kv_format = kv_format;
        self
    }

    pub fn with_prefill_batch_size(mut self, prefill_batch_size: usize) -> Self {
        self.prefill_batch_size = prefill_batch_size;
        self
    }

    /// Session capacity for a model whose GGUF declares `model_n_ctx`.
    ///
    /// `min(model_n_ctx, max_context).max(1)` — the CLI's rule. Adapters must
    /// use this instead of sizing to `prompt + max_new_tokens`: capacity lays
    /// out the KV cache and the chunked-prefill grouping, and a different
    /// value changes the numerics (the qwen3 `Hi!` vs `Hello!` split).
    pub fn capacity_for(&self, model_n_ctx: usize) -> usize {
        model_n_ctx.min(self.max_context).max(1)
    }

    fn media_capabilities(&self) -> Result<Option<MediaCapabilities>, String> {
        media_capabilities_for(
            self.source.as_ref(),
            self.mmproj.as_deref(),
            self.audio_mmproj.as_deref(),
        )
    }
}

pub(crate) fn media_capabilities_for(
    source: &dyn TensorSource,
    vision: Option<&dyn TensorSource>,
    audio: Option<&dyn TensorSource>,
) -> Result<Option<MediaCapabilities>, String> {
    if !crate::models::minicpmo::matches(source) {
        return MediaCapabilities::load(source, vision, audio);
    }
    if let Some(s) = audio {
        crate::models::minicpmo::audio::validate(s)?;
    }
    Ok(
        (vision.is_some() || audio.is_some()).then_some(MediaCapabilities {
            audio: audio.is_some(),
            video: vision.is_some(),
        }),
    )
}

/// Whether a Vulkan request may carry images for `arch`.
///
/// The gate is capability, not device path: an arch whose text runtime has no
/// vision branch would silently answer a text-only prompt, so it is rejected.
/// An arch with a vision path keeps its vision tower on the CPU and lets the
/// device run what it can, so images are allowed there on every policy.
///
/// This is deliberately not tied to `has_complete_device_path`: the resident
/// decoder's numerics already differ from the CPU for quantized weights (the
/// device Q8_0 kernels are not bit-identical), and that drift is accepted for
/// text on those archs, so rejecting images would protect against nothing the
/// text path does not already do.
fn vulkan_allows_images(arch: &str) -> bool {
    crate::compute::ComputePolicy::supports_vision(arch)
}

/// The targets that supply the layer captures the DSpark verification needs.
///
/// The dense Qwen3.5 trunk captures the input hidden state of its layers,
/// and the Inkling 2 loop captures the input hidden state of its visits
/// (the loop's own cache slots) plus the model's final output.
pub fn validate_dspark_arch(arch: &str) -> Result<(), String> {
    if arch == "qwen35" || crate::models::inkling2::is_arch(arch) {
        return Ok(());
    }
    Err(format!(
        "--dspark-model needs the qwen35 trunk or the inkling2 loop target; architecture \
         {arch} has no DSpark verify path"
    ))
}

/// The architectures that use the plain-text Jinja transport and the shared
/// runtime-backed JEV scorer.
pub fn is_template_text_arch(arch: &str) -> bool {
    crate::models::template_text::for_arch(arch).is_some()
}

pub(crate) fn resolve_text_template(
    arch: &str,
    source: &dyn TensorSource,
    options: &crate::prompt::jinja::Options,
) -> Result<Option<crate::prompt::jinja::JinjaChatTemplate>, String> {
    if let Some(model) = crate::models::template_text::for_arch(arch) {
        let template_override = options
            .file
            .as_deref()
            .map(|path| {
                let origin = path.display().to_string();
                std::fs::read_to_string(path)
                    .map(|template| (template, origin.clone()))
                    .map_err(|error| format!("cannot read chat template {origin}: {error}"))
            })
            .transpose()?;
        return model
            .load_template(
                source,
                template_override
                    .as_ref()
                    .map(|(template, origin)| (template.as_str(), origin.as_str())),
            )
            .map(Some);
    }
    options.resolve(&|key| source.metadata(key).cloned())
}

/// Build the per-arch runtime. Returns `None` for archs this pass does not
/// cover (the server keeps its `Fallback` 501 for those).
pub fn build_text_runtime(
    arch: &str,
    options: RuntimeOptions,
) -> Result<Box<dyn TextRuntime>, String> {
    let media = options.media_capabilities()?;
    build_text_runtime_with_media(arch, options, media)
}

pub(crate) fn build_text_runtime_with_media(
    arch: &str,
    options: RuntimeOptions,
    media: Option<MediaCapabilities>,
) -> Result<Box<dyn TextRuntime>, String> {
    let policy = options.compute;
    policy.check_build()?;
    policy.validate_text_arch(arch)?;
    if arch == "qwen4exp"
        && options.mtp_draft > 0
        && policy == crate::compute::ComputePolicy::Vulkan
    {
        return Err(
            "Qwen4 --mtp-draft requires --compute cpu or auto; strict Vulkan is unsupported".into(),
        );
    }
    if policy == crate::compute::ComputePolicy::Vulkan
        && options.mmproj.is_some()
        && !crate::models::minicpmo::matches(options.source.as_ref())
        && !vulkan_allows_images(arch)
    {
        return Err(format!(
            "{arch} has no vision path; --mmproj/--image are not supported"
        ));
    }
    if options.dspark_model.is_some() {
        // The device forward captures the per-layer inputs the draft's
        // encoder needs, so the sidecar's round runs on the device too.
        validate_dspark_arch(arch)?;
    }
    if options.ngram_draft > 0 {
        // Same single-dispatch-point rule as the DSpark sidecar: the
        // verify/rollback machinery lives in the qwen35 trunk session, so
        // an arch without it must fail here instead of silently dropping
        // the flag.
        if arch != "qwen35" {
            return Err(format!(
                "--ngram-draft needs the qwen35 trunk target; architecture {arch} has no \
                 speculative verify path"
            ));
        }
        // The n-gram rounds run the same CPU verify/rollback machinery as
        // the DSpark path; the device wiring is untested for them.
        if policy == crate::compute::ComputePolicy::Vulkan {
            return Err(
                "--ngram-draft needs the CPU target path: the Vulkan verify/rollback \
                 wiring is not exercised for n-gram rounds"
                    .into(),
            );
        }
        // One draft axis at a time: the MTP head and the DSpark sidecar
        // both take over drafting, so combining them with the n-gram
        // lookup would leave one flag silently dead.
        if options.mtp_draft > 0 || options.dspark_model.is_some() {
            return Err(
                "--ngram-draft cannot be combined with --mtp-draft or --dspark-model".into(),
            );
        }
        // llama.cpp's ngram-simple never drafts below the lookup size
        // (`copy_max < size_n` is a no-draft), so a shorter budget would
        // be a flag that can never fire.
        if options.ngram_draft < options.ngram_lookup {
            return Err(format!(
                "--ngram-draft {} is below the lookup size {}: ngram-simple drafts \
                 nothing when the draft length is under the lookup size",
                options.ngram_draft, options.ngram_lookup
            ));
        }
    }
    let _scope = policy.enter_legacy_scope();
    let inner: Box<dyn TextRuntime> = if crate::app::text::uses_llama_trunk(arch) {
        Box::new(LlamaTextRuntime::new(options)?)
    } else if matches!(
        arch,
        "qwen3" | "qwen3moe" | "minimind2moe" | "qwen3vl" | "qwen2vl" | "qwen3vlmoe" | "mage_vl"
    ) {
        // qwen3moe shares the Qwen3 model + session + Qwen3Input surface with
        // qwen3, minus the vision path. qwen2vl / qwen3vlmoe add their own
        // projector family, which the image path handles.
        Box::new(Qwen3TextRuntime::new_with_media(options, media)?)
    } else if matches!(
        arch,
        "qwen35" | "qwen35moe" | "qwen4exp" | "edge0" | "sensenova_loop" | "ace_music"
    ) {
        Box::new(HybridTextRuntime::new(options)?)
    } else if arch == crate::models::edgeinstant::ARCH {
        Box::new(crate::models::edgeinstant::Runtime::new(options)?)
    } else if arch == "lfm2moe" {
        Box::new(Lfm2MoeTextRuntime::new(options)?)
    } else if arch == "aion_instruct" {
        Box::new(crate::models::aion::runtime::AionTextRuntime::new(options)?)
    } else if let Some(model) = crate::models::template_text::for_arch(arch) {
        model.build_runtime(options)?
    } else if crate::models::inkling2::is_arch(arch) {
        Box::new(crate::models::inkling2::runtime::InklingTextRuntime::new(
            options,
        )?)
    } else if arch == "lfm3" {
        Box::new(crate::models::lfm3::runtime::Lfm3TextRuntime::new(options)?)
    } else if arch == "falcon-h1" {
        Box::new(crate::models::falcon_h1::runtime::FalconH1TextRuntime::new(
            options,
        )?)
    } else if arch == "mellum" {
        Box::new(crate::models::mellum::trunk::runtime::MellumTextRuntime::new(options)?)
    } else if arch == "spark2_5" {
        Box::new(crate::models::spark::trunk::runtime::SparkTextRuntime::new(
            options,
        )?)
    } else if arch == "dory" {
        Box::new(crate::models::dory::DoryTextRuntime::new(options)?)
    } else if matches!(arch, "nemotron_h" | "nemotron_h_moe") {
        // The 4B and the 30B-A3B share the trunk, the tokenizer and the
        // forward; only the layer mix differs.
        Box::new(crate::models::nemotron_h::trunk::NemotronTextRuntime::new(
            options,
        )?)
    } else if arch == "hy_v3" {
        // Hy-MT3-30B-A3B. The audio product on the same arch (Hy-SimulMT) is
        // gated inside the adapter: it needs `--audio` and never reaches the
        // text runtime.
        Box::new(crate::models::hy_simulmt::HyV3TextRuntime::new(options)?)
    } else {
        return Err(format!("No TextRuntime adapter for architecture {arch}"));
    };
    Ok(Box::new(ComputeTextRuntime { inner, policy }))
}

struct ComputeTextRuntime {
    inner: Box<dyn TextRuntime>,
    policy: crate::compute::ComputePolicy,
}
impl TextRuntime for ComputeTextRuntime {
    fn arch(&self) -> &str {
        self.inner.arch()
    }
    fn context_length(&self) -> usize {
        self.inner.context_length()
    }
    fn ranked_sampling(&self) -> RankedSampling {
        self.inner.ranked_sampling()
    }
    fn validate_temperature(&self, temperature: f32) -> Result<(), String> {
        self.inner.validate_temperature(temperature)
    }
    fn fork_audio_scorer(&self) -> Option<Box<dyn TextRuntime>> {
        Some(Box::new(Self {
            inner: self.inner.fork_audio_scorer()?,
            policy: self.policy,
        }))
    }
    fn validate_request(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        self.preflight_prompt(token_ids, images, max_new_tokens)?;
        Ok(())
    }
    fn preflight_prompt(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<Option<usize>, String> {
        if self.policy == crate::compute::ComputePolicy::Vulkan
            && !images.is_empty()
            && !vulkan_allows_images(self.inner.arch())
        {
            return Err(format!(
                "{} has no vision path; --mmproj/--image are not supported",
                self.inner.arch()
            ));
        }
        self.inner
            .preflight_prompt(token_ids, images, max_new_tokens)
    }
    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        self.inner.validate_video_request(request)
    }
    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        if self.policy == crate::compute::ComputePolicy::Vulkan
            && !request.images.is_empty()
            && !vulkan_allows_images(self.inner.arch())
        {
            return Err(format!(
                "{} has no vision path; --mmproj/--image are not supported",
                self.inner.arch()
            ));
        }
        let _scope = self.policy.enter_legacy_scope();
        self.inner.generate(request, sink)
    }

    fn validate_audio_capability(&self) -> Result<(), String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.validate_audio_capability()
    }

    fn validate_audio_request(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<(), String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.validate_audio_request(request, audio)
    }

    fn generate_audio(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.generate_audio(request, audio, sink)
    }

    fn audio_logits(&mut self, ids: &[u32], audio: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.audio_logits(ids, audio)
    }

    fn audio_request_logits(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.audio_request_logits(request, audio)
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        let _scope = self.policy.enter_legacy_scope();
        self.inner.logits(request)
    }
}

/// Read `general.architecture` as an owned string, defaulting to empty.
fn arch_of(source: &Arc<dyn TensorSource>) -> String {
    source
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|value| value.to_string())
        .unwrap_or_default()
}

fn audio_fingerprint(audio: &[Vec<f32>]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    audio.len().hash(&mut hasher);
    for samples in audio {
        samples.len().hash(&mut hasher);
        for value in samples {
            value.to_bits().hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Shared decode helpers used by the adapters below.
///
/// Samples `logits` with the server's single-token sampler and returns the
/// id, or `None` when the eos / `im_end` stop ids are hit.
///
/// `counts` holds the tokens generated so far; the repetition penalty
/// divides the logit of every one of them before the draw -- the same
/// convention as the CLI (`ops::sampling::apply_repetition_penalty`), and the
/// prompt is not counted.
fn sample_step(
    logits: &mut [f32],
    temperature: f32,
    repetition_penalty: f32,
    counts: &std::collections::HashMap<u32, u32>,
    eos_id: Option<u32>,
    im_end_id: Option<u32>,
) -> Result<Option<u32>, String> {
    if repetition_penalty != 1.0 && !counts.is_empty() {
        crate::ops::sampling::apply_repetition_penalty(logits, counts, repetition_penalty);
    }
    let id = sample_greedy_or_temperature(logits, temperature)?;
    if Some(id) == eos_id || Some(id) == im_end_id {
        return Ok(None);
    }
    Ok(Some(id))
}

// ---------------------------------------------------------------------------
// llama family
// ---------------------------------------------------------------------------

pub struct LlamaTextRuntime {
    session: Mutex<LlamaSession<'static>>,
    _source: Arc<dyn TensorSource>,
    tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    arch: String,
    /// Same sampler the CLI llama trunk uses (rep-penalty + llama.cpp chain +
    /// history-seeded RNG), so the two front-ends agree token for token.
    sampler: LlamaSampler,
}

impl LlamaTextRuntime {
    pub fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        options
            .compute
            .validate_text_arch(&arch_of(&options.source))?;
        let _scope = options.compute.enter_legacy_scope();
        let source = options.source.clone();
        // Use batched prefill (`max_rows = prefill_batch_size`) when the
        // caller opts in (>= 2). Phi-4's per-head RoPE bug was fixed by
        // iterating `apply_rope` over each head's `head_dim`-sized slice,
        // so the session path now matches the CLI path; `max_rows == 1`
        // stays as a safe fallback when the operator keeps the legacy
        // single-row scratchpad.
        let prefill_rows = options.prefill_batch_size.max(1);
        let session = LlamaSession::from_source_with_compute(
            source.as_ref(),
            options.threads,
            options.kv_format,
            options.max_context,
            prefill_rows,
            options.compute,
        )?;
        // SAFETY: `source` is held by the runtime for its whole lifetime, so
        // borrowing session data from it for `'static` stays valid.
        let session: LlamaSession<'static> = unsafe { std::mem::transmute(session) };
        // top_k / top_p from GGUF metadata, matching
        // `llama::trunk::sample_defaults`.
        let (top_k, top_p) = crate::models::llama::trunk::sample_defaults(source.as_ref());
        Ok(Self {
            session: Mutex::new(session),
            _source: source,
            tokenizer: options.tokenizer,
            arch: arch_of(&options.source),
            sampler: LlamaSampler::new(top_k, top_p),
        })
    }
}

impl TextRuntime for LlamaTextRuntime {
    fn arch(&self) -> &str {
        &self.arch
    }

    fn context_length(&self) -> usize {
        self.session
            .lock()
            .map(|session| session.config.max_ctx)
            .unwrap_or(0)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let mut session = self.session.lock().map_err(|e| e.to_string())?;
        session.reset();
        let eos_id = self.tokenizer.eos_id();
        let im_end_id = self.tokenizer.special_token_id("im_end");
        let mut decoder = self.tokenizer.streaming_decoder(false);
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        // Prefill (the ids are the prompt the caller tokenized via
        // `build_prompt_tokens`), then one token at a time. The sampler and
        // the stop rule are the CLI's, so the same prompt produces the same
        // tokens from both front-ends.
        // Seed the sampler's history RNG with the prompt so temperature
        // sampling matches the CLI byte for byte.
        self.sampler.prime(&request.token_ids);
        let mut logits = session.forward_logits_per_token(&request.token_ids)?;
        for _ in 0..request.max_new_tokens {
            let mut logits_owned = logits;
            let id = self
                .sampler
                .sample(&mut logits_owned, request.sampling.temperature, 1.0);
            logits = logits_owned;
            match crate::ops::generation_runtime::stop_after_sample(
                id,
                token_ids.len(),
                request.max_new_tokens,
                false,
                eos_id,
                im_end_id,
            ) {
                StepAction::StopEos => {
                    finish = Finish::Eos;
                    break;
                }
                StepAction::StopLimit => {
                    finish = Finish::Limit;
                    break;
                }
                StepAction::Continue => {}
            }
            token_ids.push(id);
            let chunk = decoder.push(id);
            if !chunk.is_empty() {
                text.push_str(&chunk);
                if sink.push_text(&chunk) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            logits = session.forward_logits_per_token(&[id])?;
        }
        let tail = decoder.finish();
        if !tail.is_empty() && finish != Finish::Cancelled {
            text.push_str(&tail);
            let _ = sink.push_text(&tail);
        }
        // A reasoning opener that never closed cannot be stripped after the
        // fact (the sink already streamed it), so this only matters for
        // callers that read `GeneratedText::text`.
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }
}

// ---------------------------------------------------------------------------
// qwen3 / qwen3vl (text-only)
// ---------------------------------------------------------------------------

pub struct Qwen3TextRuntime {
    model: Arc<crate::models::qwen3::Qwen3Model>,
    tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    pool: Arc<crate::core::thread_pool::ComputePool>,
    /// Vision projector for image input (`--mmproj`); None means text-only.
    mmproj: Option<Arc<dyn TensorSource>>,
    threads: usize,
    /// Held so capacity / batch come from the one place that owns them.
    options: RuntimeOptions,
    arch: String,
    media: Option<MediaCapabilities>,
    minicpmo: bool,
    audio_cache: Option<(
        u64,
        Vec<crate::models::sophon_realtime::audio::AudioEmbeddings>,
    )>,
}

impl Qwen3TextRuntime {
    pub fn new(options: RuntimeOptions) -> Result<Self, String> {
        let media = options.media_capabilities()?;
        Self::new_with_media(options, media)
    }

    fn new_with_media(
        options: RuntimeOptions,
        media: Option<MediaCapabilities>,
    ) -> Result<Self, String> {
        options.compute.check_build()?;
        options
            .compute
            .validate_text_arch(&arch_of(&options.source))?;
        let _scope = options.compute.enter_legacy_scope();
        let arch = arch_of(&options.source);
        let minicpmo = crate::models::minicpmo::matches(options.source.as_ref());
        if minicpmo
            || options
                .mmproj
                .as_ref()
                .is_some_and(|v| crate::models::minicpmo::is_projector(v.as_ref()))
        {
            crate::models::minicpmo::validate(
                options.source.as_ref(),
                &options.tokenizer,
                options.mmproj.as_deref(),
            )?;
        }
        if arch == "mage_vl" {
            if let Some(vision) = &options.mmproj {
                crate::models::mage_vl::validate_components(
                    options.source.as_ref(),
                    vision.as_ref(),
                )?;
            }
        }
        let decoder_tokenizer = if minicpmo {
            Arc::new(crate::models::minicpmo::text_decoder_tokenizer(
                options.source.as_ref(),
                &options.tokenizer,
            )?)
        } else {
            options.tokenizer.clone()
        };
        let model = crate::models::qwen3::Qwen3Model::from_source(
            options.source.clone(),
            decoder_tokenizer,
            options.pool.clone(),
        )?;
        if options.compute == crate::compute::ComputePolicy::Vulkan {
            crate::models::qwen3::Qwen3Session::new_with_compute(
                &model,
                options.capacity_for(model.config().n_ctx),
                options.kv_format,
                crate::KvLifecycle::Ephemeral,
                options.compute,
            )?;
        }
        Ok(Self {
            model: Arc::new(model),
            tokenizer: options.tokenizer.clone(),
            pool: options.pool.clone(),
            mmproj: options.mmproj.clone(),
            threads: options.threads,
            options,
            arch,
            media,
            minicpmo,
            audio_cache: None,
        })
    }
}

impl TextRuntime for Qwen3TextRuntime {
    fn arch(&self) -> &str {
        &self.arch
    }

    fn fork_audio_scorer(&self) -> Option<Box<dyn TextRuntime>> {
        self.media?;
        Some(Box::new(Self {
            model: self.model.clone(),
            tokenizer: self.tokenizer.clone(),
            pool: self.pool.clone(),
            mmproj: self.mmproj.clone(),
            threads: self.threads,
            options: self.options.clone(),
            arch: self.arch.clone(),
            media: self.media,
            minicpmo: self.minicpmo,
            audio_cache: None,
        }))
    }

    fn context_length(&self) -> usize {
        if self.arch == "mage_vl" || self.media.is_some() || self.minicpmo {
            self.options.capacity_for(self.model.config().n_ctx)
        } else {
            self.model.config().n_ctx
        }
    }

    fn validate_request(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        self.preflight_prompt(token_ids, images, max_new_tokens)?;
        Ok(())
    }

    fn preflight_prompt(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<Option<usize>, String> {
        if self.minicpmo {
            if images.is_empty() {
                crate::models::minicpmo::verify_images(token_ids, 0)?;
                return Ok(None);
            }
            if self.mmproj.is_none() {
                return Err("MiniCPM-o images require --mmproj".into());
            }
            let decoded = images
                .iter()
                .map(|b| crate::app::media::decode_image_bytes(b))
                .collect::<Result<Vec<_>, _>>()?;
            return crate::models::minicpmo::prompt_length(
                &self.tokenizer,
                token_ids,
                &decoded,
                self.context_length().saturating_sub(max_new_tokens),
            )
            .map(Some);
        }
        let Some(media) = self.media else {
            return Ok(None);
        };
        let mut prompt_len = token_ids.len();
        if !images.is_empty() {
            let source = self.mmproj.as_ref().filter(|_| media.video).ok_or(
                "image input requires a vision projector; start the server with --mmproj <path>",
            )?;
            let config = crate::models::qwen3::vision::clip_config::ClipVisionConfig::from_source(
                source.as_ref(),
            )?;
            let mut rows = 0usize;
            for bytes in images {
                let image = crate::app::media::decode_image_bytes(bytes)?;
                let grid = crate::models::qwen3::vision::qwen_smart_resize(
                    image.width() as usize,
                    image.height() as usize,
                    &config,
                )?;
                rows = rows
                    .checked_add(grid.token_count())
                    .ok_or("vision token count overflow")?;
            }
            if rows > MAX_VISION_TOKENS {
                return Err(format!("image(s) expand to {rows} vision tokens, over the {MAX_VISION_TOKENS} token budget; downscale the image before sending"));
            }
            let placeholders = self
                .tokenizer
                .special_token_id("image_pad")
                .map_or(0, |pad| token_ids.iter().filter(|&&id| id == pad).count());
            prompt_len = if placeholders == 0 {
                images
                    .len()
                    .checked_mul(2)
                    .and_then(|markers| prompt_len.checked_add(markers))
                    .and_then(|len| len.checked_add(rows))
            } else {
                if placeholders != images.len() {
                    return Err("Image placeholder count does not match attached images".into());
                }
                (prompt_len - placeholders).checked_add(rows)
            }
            .ok_or("context length overflow")?;
        }
        let capacity = prompt_len
            .checked_add(max_new_tokens)
            .ok_or("context length overflow")?;
        if capacity > self.context_length() {
            return Err(format!(
                "request needs {capacity} tokens, exceeds context limit {}",
                self.context_length()
            ));
        }
        Ok(Some(prompt_len))
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.options.compute.enter_legacy_scope();
        if request.video.is_some() {
            if self.minicpmo {
                let input = self.minicpmo_media(request, &[])?;
                return self.generate_input(request, sink, input.as_input());
            }
            let (ids, embeddings, deepstack, positions) =
                self.prepare_video_prefill(request, &[])?;
            return self.generate_input(
                request,
                sink,
                crate::models::qwen3::Qwen3Input {
                    token_ids: &ids,
                    positions: &positions,
                    embeddings: embeddings.as_deref(),
                    deepstack_embeddings: deepstack.as_deref(),
                },
            );
        }
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        if self.options.compute == crate::compute::ComputePolicy::Vulkan
            && !request.images.is_empty()
            && !vulkan_allows_images(&self.arch)
            && !self.minicpmo
        {
            return Err(format!(
                "{} has no vision path; --mmproj/--image are not supported",
                self.arch
            ));
        }
        let capacity = self.options.capacity_for(self.model.config().n_ctx);
        // Image path for qwen3vl: encode through the Qwen3-VL projector, splice
        // the placeholder run into the user turn, then inject the projected
        // embeddings AND the per-layer deepstack features. Mirrors
        // `app::text::multimodal::run_qwen3_family_multimodal`.
        let (token_ids, embeddings, deepstack, positions) = if request.images.is_empty() {
            if self.arch == "mage_vl" && request.token_ids.contains(&crate::models::mage_vl::IMAGE)
            {
                return Err("Mage-VL image placeholders require attached images".into());
            }
            let positions: Vec<_> = (0..request.token_ids.len()).map(|i| [i, i, i, 0]).collect();
            (request.token_ids.clone(), None, None, positions)
        } else {
            if self.arch == "mage_vl" {
                let vision = self
                    .mmproj
                    .as_ref()
                    .ok_or("Mage-VL image input requires --mmproj")?;
                let images = request
                    .images
                    .iter()
                    .map(|b| crate::app::media::decode_image_bytes(b))
                    .collect::<Result<Vec<_>, _>>()?;
                let prepared = crate::models::mage_vl::prepare(
                    &self.model,
                    vision.as_ref(),
                    &request.token_ids,
                    &images,
                    &self.pool,
                    capacity
                        .checked_sub(request.max_new_tokens)
                        .ok_or("Mage-VL output budget exceeds --max-context")?,
                )?;
                if prepared.tokens.len() > capacity {
                    return Err("Mage-VL image prompt exceeds --max-context".into());
                }
                (
                    prepared.tokens,
                    Some(prepared.embeddings),
                    None,
                    prepared.positions,
                )
            } else {
                self.prepare_qwen3vl_image_prefill(&request.token_ids, &request.images)?
            }
        };
        self.generate_input(
            request,
            sink,
            crate::models::qwen3::Qwen3Input {
                token_ids: &token_ids,
                positions: &positions,
                embeddings: embeddings.as_deref(),
                deepstack_embeddings: deepstack.as_deref(),
            },
        )
    }

    fn validate_audio_capability(&self) -> Result<(), String> {
        if self.minicpmo {
            return self
                .options
                .audio_mmproj
                .as_deref()
                .ok_or("MiniCPM-o requires --audio-mmproj".to_string())
                .and_then(crate::models::minicpmo::audio::validate);
        }
        self.audio_decoder().map(|_| ())
    }

    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        self.validate_video_context(request, &request.token_ids)
    }

    fn validate_audio_request(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<(), String> {
        if self.minicpmo {
            self.validate_audio_capability()?;
            let ids = crate::models::minicpmo::audio::expand(
                &request.token_ids,
                audio,
                self.context_length().saturating_sub(request.max_new_tokens),
            )?;
            if request.video.is_some() {
                return self.validate_video_context(request, &ids);
            }
            return self.validate_request(&ids, &request.images, request.max_new_tokens);
        }
        let ids =
            self.audio_decoder()?
                .validate(&request.token_ids, audio, request.max_new_tokens)?;
        if request.video.is_some() {
            self.validate_video_context(request, &ids)
        } else {
            self.validate_request(&ids, &request.images, request.max_new_tokens)
        }
    }

    fn generate_audio(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.options.compute.enter_legacy_scope();
        if self.minicpmo {
            let input = self.minicpmo_media(request, audio)?;
            return self.generate_input(request, sink, input.as_input());
        }
        let (ids, embeddings, deepstack, positions) = if request.video.is_some() {
            self.prepare_video_prefill(request, audio)?
        } else if request.images.is_empty() {
            let input =
                self.audio_decoder()?
                    .prepare(&request.token_ids, audio, request.max_new_tokens)?;
            (
                input.token_ids,
                Some(input.embeddings),
                None,
                input.positions,
            )
        } else {
            self.prepare_audio_image_prefill(request, audio)?
        };
        self.generate_input(
            request,
            sink,
            crate::models::qwen3::Qwen3Input {
                token_ids: &ids,
                positions: &positions,
                embeddings: embeddings.as_deref(),
                deepstack_embeddings: deepstack.as_deref(),
            },
        )
    }

    fn audio_logits(&mut self, ids: &[u32], audio: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let _scope = self.options.compute.enter_legacy_scope();
        if self.minicpmo {
            let request = GenerationRequest::new(ids.to_vec(), 1);
            return self.prefill_logits(self.minicpmo_media(&request, audio)?.as_input());
        }
        let fingerprint = audio_fingerprint(audio);
        let cached = match self.audio_cache.take() {
            Some((hash, encoded)) if hash == fingerprint => Some(encoded),
            _ => None,
        };
        let mut cache_entry = None;
        let result = {
            let decoder = self.audio_decoder()?;
            let encoded = match cached {
                Some(encoded) => encoded,
                None => decoder.encode_audio(audio)?,
            };
            let result = decoder.logits_encoded(
                ids,
                &encoded,
                self.options.kv_format,
                self.options.prefill_batch_size,
                self.options.compute,
            );
            if result.is_ok() {
                cache_entry = Some(encoded);
            }
            result
        };
        if let Some(encoded) = cache_entry {
            self.audio_cache = Some((fingerprint, encoded));
        }
        result
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        let _scope = self.options.compute.enter_legacy_scope();
        self.validate_request(&request.token_ids, &request.images, 1)?;
        if self.minicpmo && request.video.is_some() {
            return self.prefill_logits(self.minicpmo_media(request, &[])?.as_input());
        }
        let (ids, embeddings, deepstack, positions) = if request.video.is_some() {
            self.prepare_video_prefill(request, &[])?
        } else if request.images.is_empty() {
            (
                request.token_ids.clone(),
                None,
                None,
                crate::models::qwen3::trunk::qwen_text_positions(request.token_ids.len()),
            )
        } else {
            self.prepare_qwen3vl_image_prefill(&request.token_ids, &request.images)?
        };
        self.prefill_logits(crate::models::qwen3::Qwen3Input {
            token_ids: &ids,
            positions: &positions,
            embeddings: embeddings.as_deref(),
            deepstack_embeddings: deepstack.as_deref(),
        })
    }

    fn audio_request_logits(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        if request.images.is_empty() && request.video.is_none() {
            return self.audio_logits(&request.token_ids, audio);
        }
        let _scope = self.options.compute.enter_legacy_scope();
        if self.minicpmo {
            return self.prefill_logits(self.minicpmo_media(request, audio)?.as_input());
        }
        let (ids, embeddings, deepstack, positions) = if request.video.is_some() {
            self.prepare_video_prefill(request, audio)?
        } else {
            self.prepare_audio_image_prefill(request, audio)?
        };
        self.prefill_logits(crate::models::qwen3::Qwen3Input {
            token_ids: &ids,
            positions: &positions,
            embeddings: embeddings.as_deref(),
            deepstack_embeddings: deepstack.as_deref(),
        })
    }
}

impl Qwen3TextRuntime {
    fn validate_video_context(
        &self,
        request: &GenerationRequest,
        ids: &[u32],
    ) -> Result<(), String> {
        use crate::models::sophon_realtime;
        let media = self
            .media
            .ok_or("this text runtime does not support video input")?;
        if !media.video {
            return Err("video input requires --mmproj with the vision component".into());
        }
        let video = request.video.as_deref().ok_or("missing video input")?;
        if self.minicpmo {
            if !request.images.is_empty() {
                return Err("MiniCPM-o accepts video or still images in one request".into());
            }
            return crate::models::minicpmo::video::check_budget(
                video.frames.len(),
                ids.len(),
                self.context_length().saturating_sub(request.max_new_tokens),
            );
        }
        let ids = sophon_realtime::video::expand_ids(&self.tokenizer, ids, video)?;
        self.validate_request(&ids, &request.images, request.max_new_tokens)
    }

    fn prepare_video_prefill(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Qwen3Prefill, String> {
        use crate::models::sophon_realtime;
        let decoder = (!audio.is_empty())
            .then(|| self.audio_decoder())
            .transpose()?;
        let expanded = decoder
            .as_ref()
            .map(|decoder| decoder.validate(&request.token_ids, audio, request.max_new_tokens))
            .transpose()?;
        let ids = expanded.as_deref().unwrap_or(&request.token_ids);
        self.validate_video_context(request, ids)?;
        let images = request
            .images
            .iter()
            .map(|bytes| crate::app::media::decode_image_bytes(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let source = self.mmproj.as_deref().ok_or("missing video projector")?;
        let video = request.video.as_deref().ok_or("missing video input")?;
        let mut input = sophon_realtime::video::prepare(
            &self.model,
            source,
            self.pool.clone(),
            ids,
            &images,
            video,
        )?;
        if let Some(decoder) = decoder {
            let audio = decoder.encode_audio(audio)?;
            sophon_realtime::audio::inject_audio_rows(
                &self.model,
                &input.ids,
                &audio,
                &mut input.embeddings,
            )?;
        }
        Ok((
            input.ids,
            Some(input.embeddings),
            Some(input.deepstack),
            input.positions,
        ))
    }

    fn prefill_logits(
        &self,
        input: crate::models::qwen3::Qwen3Input<'_>,
    ) -> Result<Vec<f32>, String> {
        let mut session = crate::models::qwen3::Qwen3Session::new_with_compute(
            &self.model,
            self.options.capacity_for(self.model.config().n_ctx),
            self.options.kv_format,
            crate::KvLifecycle::Ephemeral,
            self.options.compute,
        )?;
        session
            .forward_logits(input, self.options.prefill_batch_size)
            .map(|(logits, _)| logits)
    }

    fn prepare_audio_image_prefill(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Qwen3Prefill, String> {
        let decoder = self.audio_decoder()?;
        let ids = decoder.validate(&request.token_ids, audio, request.max_new_tokens)?;
        self.validate_request(&ids, &request.images, request.max_new_tokens)?;
        let (ids, mut embeddings, deepstack, positions) =
            self.prepare_qwen3vl_image_prefill(&ids, &request.images)?;
        let encoded = decoder.encode_audio(audio)?;
        crate::models::sophon_realtime::audio::inject_audio_rows(
            &self.model,
            &ids,
            &encoded,
            embeddings
                .as_deref_mut()
                .ok_or("missing vision embeddings")?,
        )?;
        Ok((ids, embeddings, deepstack, positions))
    }

    fn minicpmo_media(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<crate::models::minicpmo::Prefill, String> {
        let budget = self.context_length().saturating_sub(request.max_new_tokens);
        let ids = if audio.is_empty() {
            request.token_ids.clone()
        } else {
            self.validate_audio_capability()?;
            crate::models::minicpmo::audio::expand(&request.token_ids, audio, budget)?
        };
        let mut prepared = if let Some(video) = &request.video {
            self.validate_video_context(request, &ids)?;
            crate::models::minicpmo::video::prepare(
                &self.model,
                &self.tokenizer,
                self.mmproj
                    .as_deref()
                    .ok_or("Missing MiniCPM-o vision projector")?,
                &ids,
                &video.frames,
                &self.pool,
            )?
        } else if request.images.is_empty() {
            crate::models::minicpmo::Prefill {
                embeddings: self.model.embed_tokens(&ids)?,
                positions: crate::models::qwen3::qwen_text_positions(ids.len()),
                tokens: ids,
            }
        } else {
            let images = request
                .images
                .iter()
                .map(|b| crate::app::media::decode_image_bytes(b))
                .collect::<Result<Vec<_>, _>>()?;
            crate::models::minicpmo::prepare(
                &self.model,
                &self.tokenizer,
                self.mmproj
                    .as_deref()
                    .ok_or("MiniCPM-o images require --mmproj")?,
                &ids,
                &images,
                &self.pool,
                budget,
            )?
        };
        if !audio.is_empty() {
            prepared.inject_audio(
                self.options
                    .audio_mmproj
                    .as_deref()
                    .ok_or("Missing MiniCPM-o audio projector")?,
                &self.pool,
                audio,
            )?;
        }
        Ok(prepared)
    }
    fn audio_decoder(
        &self,
    ) -> Result<crate::models::sophon_realtime::audio::AudioDecoder<'_>, String> {
        crate::models::sophon_realtime::audio::AudioDecoder::new(
            self.options.source.as_ref(),
            &self.model,
            self.options
                .audio_mmproj
                .as_deref()
                .or(self.mmproj.as_deref()),
            self.options.capacity_for(self.model.config().n_ctx),
            self.options.compute,
        )
    }

    fn generate_input(
        &self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
        input: crate::models::qwen3::Qwen3Input<'_>,
    ) -> Result<GeneratedText, String> {
        let capacity = self.options.capacity_for(self.model.config().n_ctx);
        let mut session = crate::models::qwen3::Qwen3Session::new_with_compute(
            &self.model,
            capacity,
            self.options.kv_format,
            crate::KvLifecycle::Ephemeral,
            self.options.compute,
        )?;
        let options_qwen3 = crate::models::qwen3::Qwen3GenerateOptions {
            max_new_tokens: request.max_new_tokens,
            temperature: request.sampling.temperature,
            prefill_batch_size: self.options.prefill_batch_size,
        };
        let mut text = String::new();
        let mut finish = Finish::Limit;
        // `generate_streaming_until` already owns the decode loop + sampler;
        // we only translate its boolean callback into `TokenSink`.
        let sink = &mut *sink;
        let generation = session.generate_streaming_until(
            input,
            options_qwen3,
            request.sampling.repetition_penalty,
            |chunk: &str| {
                if chunk.is_empty() {
                    return true;
                }
                text.push_str(chunk);
                sink.push_text(chunk) == Flow::Continue
            },
        )?;
        // The closure cannot report `Cancelled` back, so infer it from the
        // shortfall: fewer ids than requested plus a stopped sink implies a
        // client-side stop. `Eos` vs `Limit` is not distinguishable here and
        // stays `Limit` (the wire encoder only maps `Stop`/`Length` anyway).
        if generation.token_ids.len() < request.max_new_tokens {
            finish = Finish::Eos;
        }
        Ok(GeneratedText {
            text,
            token_ids: generation.token_ids.clone(),
            finish,
        })
    }
}

impl Qwen3TextRuntime {
    /// Encode images for the Qwen3-VL projector and prepare the prefill.
    ///
    /// Returns `(token_ids, embeddings, deepstack, positions)`. The placeholder
    /// run goes inside the user turn (right after `user\n`, before the text) —
    /// the position the CLI's multimodal path uses. Getting it wrong returns
    /// 200 but blinds the model, so the insert point is computed, not guessed.
    fn prepare_qwen3vl_image_prefill(
        &self,
        prompt_ids: &[u32],
        images: &[Vec<u8>],
    ) -> Result<Qwen3Prefill, String> {
        let mmproj = self.mmproj.as_ref().ok_or_else(|| {
            "image input requires a vision projector; start the server with --mmproj <path>"
                .to_string()
        })?;
        if self.minicpmo {
            let images = images
                .iter()
                .map(|b| crate::app::media::decode_image_bytes(b))
                .collect::<Result<Vec<_>, _>>()?;
            let prepared = crate::models::minicpmo::prepare(
                &self.model,
                &self.tokenizer,
                mmproj.as_ref(),
                prompt_ids,
                &images,
                &self.pool,
                self.options.capacity_for(self.model.config().n_ctx),
            )?;
            return Ok((
                prepared.tokens,
                Some(prepared.embeddings),
                None,
                prepared.positions,
            ));
        }
        let vision_start = self
            .tokenizer
            .special_token_id("vision_start")
            .ok_or("Required token missing: <|vision_start|>")?;
        let image_pad = self
            .tokenizer
            .special_token_id("image_pad")
            .ok_or("Required token missing: <|image_pad|>")?;
        let vision_end = self
            .tokenizer
            .special_token_id("vision_end")
            .ok_or("Required token missing: <|vision_end|>")?;
        let im_start = self
            .tokenizer
            .special_token_id("im_start")
            .ok_or("Required token missing: ")?;

        let n_embd = self.model.config().n_embd;
        // Projector family decides the encoder AND whether a system turn is
        // required. Qwen3-VL (merger) has per-layer deepstack; Qwen2.5-Omni
        // (qwen2vl) uses the qwen35-style projector and needs the virtual-human
        // system prompt.
        let qwen3vl_family = matches!(self.arch(), "qwen3vl" | "qwen3vlmoe");
        let mut media = Vec::new();
        let mut deepstack_layers: Vec<Vec<f32>> = Vec::new();
        let mut grid_shapes: Vec<(usize, usize)> = Vec::new();
        let mut rows_total = 0usize;
        for bytes in images {
            let image = crate::app::media::decode_image_bytes(bytes)?;
            let (encoded_media, encoded_deepstack, encoded_grids) = if qwen3vl_family {
                let encoded = crate::app::text::vision::encode_qwen3vl_image_dynamic(
                    mmproj.as_ref(),
                    &image,
                    self.threads,
                )?;
                (encoded.media, encoded.deepstack_layers, encoded.grid_shapes)
            } else {
                // Qwen2.5-Omni projector: same encoder type as qwen35, no
                // deepstack. One grid shape per image.
                let (grid, embedding) = crate::app::text::vision::encode_qwen35_image_dynamic(
                    mmproj.as_ref(),
                    &image,
                    self.threads,
                )?;
                (embedding, Vec::new(), vec![(grid.grid_h, grid.grid_w)])
            };
            let rows = if n_embd == 0 {
                0
            } else {
                encoded_media.len() / n_embd
            };
            if rows * n_embd != encoded_media.len() {
                return Err("Vision projector width does not match model width".into());
            }
            rows_total += rows;
            media.extend_from_slice(&encoded_media);
            for (layer, output) in encoded_deepstack.into_iter().enumerate() {
                if deepstack_layers.len() <= layer {
                    deepstack_layers.resize_with(layer + 1, Vec::new);
                }
                deepstack_layers[layer].extend_from_slice(&output);
            }
            grid_shapes.extend(encoded_grids);
        }
        if rows_total == 0 {
            return Err("Vision encoder produced zero image tokens".into());
        }

        // Qwen2.5-Omni requires the modality-aware system turn before the user
        // turn (the CLI injects it for the same family); without it the
        // assistant role drifts. Skip when one is already present.
        let mut base_ids: Vec<u32> = Vec::new();
        if !qwen3vl_family
            && !prompt_ids
                .iter()
                .any(|&id| Some(id) == self.tokenizer.special_token_id("system"))
        {
            let system = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.";
            let system_tokens = self.tokenizer.encode(
                system,
                crate::core::tokenizer::EncodeOptions {
                    add_special: false,
                    parse_special: false,
                },
            );
            crate::prompt::append_qwen_message_tokens(
                &mut base_ids,
                &self.tokenizer,
                "system",
                &system_tokens,
            )?;
        }
        base_ids.extend_from_slice(prompt_ids);
        let prompt_ids = &base_ids[..];

        let separate_images = self.media.is_some();
        let token_ids = if separate_images && prompt_ids.contains(&image_pad) {
            let counts: Vec<_> = grid_shapes.iter().map(|(h, w)| h * w).collect();
            crate::prompt::jinja::expand_vision_placeholders(prompt_ids, image_pad, &counts)?
        } else {
            // With ChatML, insert the vision span inside the last user turn.
            let mut user_prefix = vec![im_start];
            user_prefix.extend(self.tokenizer.encode("user\n", Default::default()));
            let insert_at = prompt_ids
                .windows(user_prefix.len())
                .rposition(|window| window == user_prefix)
                .map(|start| start + user_prefix.len())
                .ok_or("Image prompt requires a user turn")?;
            let mut ids = Vec::with_capacity(prompt_ids.len() + rows_total + 2);
            ids.extend_from_slice(&prompt_ids[..insert_at]);
            if separate_images {
                for (h, w) in &grid_shapes {
                    ids.push(vision_start);
                    ids.extend(std::iter::repeat_n(image_pad, h * w));
                    ids.push(vision_end);
                }
            } else {
                ids.push(vision_start);
                ids.extend(std::iter::repeat_n(image_pad, rows_total));
                ids.push(vision_end);
            }
            ids.extend_from_slice(&prompt_ids[insert_at..]);
            ids
        };

        // Embedding lookup + media injection + media positions, in that order.
        let mut embeddings = self.model.embed_tokens(&token_ids)?;
        let deepstack = crate::app::text::vision::inject_qwen_media_embeddings(
            &token_ids,
            image_pad,
            &mut embeddings,
            &media,
            &deepstack_layers.concat(),
            n_embd,
        )?;
        let positions = crate::app::text::vision::build_qwen3_media_positions(
            &token_ids,
            image_pad,
            &grid_shapes,
        )?;
        Ok((
            token_ids,
            Some(embeddings),
            (!deepstack.is_empty()).then_some(deepstack),
            positions,
        ))
    }
}

// ---------------------------------------------------------------------------
// qwen35 / edge0
// ---------------------------------------------------------------------------

pub struct HybridTextRuntime {
    compute: crate::compute::ComputePolicy,
    resident: Option<(Box<resident::DecoderCache>, KvFormat)>,
    // A fresh session borrows the selected model mutably per request.
    model: Mutex<HybridTextModel<'static>>,
    _source: Arc<dyn TensorSource>,
    tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    pool: Arc<crate::core::thread_pool::ComputePool>,
    prefill_batch_size: usize,
    /// Vision projector for image input (`--mmproj`); None means text-only.
    mmproj: Option<Arc<dyn TensorSource>>,
    threads: usize,
    arch: String,
    max_context: usize,
    /// Tokens the MTP draft head may propose per round; zero disables it.
    mtp_draft: usize,
    /// DFlash / DSpark sidecar source (`--dspark-model`); `None` keeps the
    /// plain / MTP decode.
    dspark: Option<Arc<dyn TensorSource>>,
    /// The n-gram per-round draft length (`--ngram-draft`); `0` keeps the
    /// other decodes.
    ngram_draft: usize,
    /// The lookup n-gram size for the n-gram draft (`--ngram-lookup`).
    ngram_lookup: usize,
}

impl HybridTextRuntime {
    pub fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        options
            .compute
            .validate_text_arch(&arch_of(&options.source))?;
        let _scope = options.compute.enter_legacy_scope();
        let source = options.source.clone();
        let arch = arch_of(&source);
        if arch == crate::models::sensenova_loop::ARCH {
            if let Some(mmproj) = &options.mmproj {
                crate::models::sensenova_loop::validate_components(
                    source.as_ref(),
                    mmproj.as_ref(),
                )?;
            }
        }
        // Validate the DSpark sidecar at construction: a file that is not a
        // DFlash/DSpark GGUF, or a target without the shared embedding
        // table, fails here (the server's startup) instead of the first
        // request. The per-request generation re-loads these weight structs
        // — a `DflashSession` is one conversation's draft state (scratch +
        // Markov chain), and the loads are zero-copy borrows over the mmaps.
        if let Some(sidecar) = &options.dspark_model {
            crate::models::dflash::trunk::weights::load_weights(sidecar.as_ref())?;
            crate::models::dflash::trunk::weights::load_weight(
                source.as_ref(),
                "token_embd.weight",
            )
            .ok_or("the target model has no token_embd.weight for the DSpark sidecar")?;
        }
        let resident = if crate::models::wall_brain::is_model(source.as_ref()) {
            if options.mtp_draft != 0 || options.ngram_draft != 0 || options.dspark_model.is_some()
            {
                return Err("Wall-Brain does not include a speculative decoder".into());
            }
            crate::models::wall_brain::validate_components(
                source.as_ref(),
                &options.tokenizer,
                options.mmproj.as_deref(),
            )?;
            Some((Box::<resident::DecoderCache>::default(), options.kv_format))
        } else {
            None
        };
        let mut model = crate::models::hybrid::HybridTextModel::from_source(source.as_ref())?;
        // The ACE-Music package's loop starts from a per-position table whose
        // size is the cache's capacity.
        model.set_capacity(options.capacity_for(model.trunk().config.n_ctx));
        if arch == "qwen4exp" && options.mtp_draft > 0 && !model.trunk().has_mtp_head() {
            return Err("--mtp-draft needs a checkpoint with an MTP draft head".into());
        }
        if options.compute == crate::compute::ComputePolicy::Vulkan {
            let capacity = options.capacity_for(model.trunk().config.n_ctx);
            if let Some((cache, kv)) = &resident {
                // A larger probe would be evicted before the first request. Long requests
                // still get their full capacity in lease_decoder.
                cache.lease(
                    &mut model,
                    &source,
                    capacity.min(resident::MAX_IDLE_CAPACITY),
                    options.prefill_batch_size,
                    options.pool.clone(),
                    options.compute,
                    *kv,
                    resident::Output::Logits,
                )?;
            } else {
                crate::models::qwen35::trunk::HybridSession::new_with_compute(
                    &mut model,
                    capacity,
                    options.prefill_batch_size,
                    options.pool.clone(),
                    options.compute,
                )?;
            }
        }
        // SAFETY: source outlives the runtime (see LlamaTextRuntime::new).
        let model: HybridTextModel<'static> = unsafe { std::mem::transmute(model) };
        Ok(Self {
            compute: options.compute,
            resident,
            model: Mutex::new(model),
            _source: source,
            tokenizer: options.tokenizer,
            pool: options.pool,
            prefill_batch_size: options.prefill_batch_size,
            mmproj: options.mmproj.clone(),
            threads: options.threads,
            arch,
            max_context: options.max_context,
            mtp_draft: options.mtp_draft,
            dspark: options.dspark_model,
            ngram_draft: options.ngram_draft,
            ngram_lookup: options.ngram_lookup,
        })
    }

    fn is_wall_brain(&self) -> bool {
        crate::models::wall_brain::is_model(self._source.as_ref())
    }

    #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
    fn trace_submissions(&self) {
        let name = "wall_brain.vulkan.submissions";
        if crate::parity_trace::enabled(name) && self.is_wall_brain() {
            let submits = self
                .compute
                .context()
                .ok()
                .flatten()
                .map_or(0, |ctx| ctx.submission_count());
            crate::parity_trace::report(crate::parity_trace::usize_values(
                name,
                &[1],
                &[submits as usize],
            ));
        }
    }

    fn lease_decoder<'a>(
        &'a self,
        model: &'a mut HybridTextModel<'static>,
        required: usize,
    ) -> Result<resident::Lease<'a, 'static, HybridTextModel<'static>>, String> {
        let (cache, kv) = self.resident.as_ref().ok_or("expected a plain decoder")?;
        // Keep one device allocation across short chats and JEV, without reusing their prefixes.
        let capacity = if self.compute == crate::compute::ComputePolicy::Cpu {
            required
        } else {
            required.max(self.max_context.min(resident::MAX_IDLE_CAPACITY))
        };
        cache.lease(
            model,
            &self._source,
            capacity,
            self.prefill_batch_size,
            self.pool.clone(),
            self.compute,
            *kv,
            resident::Output::Logits,
        )
    }

    fn media_plan(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        video: Option<&crate::ops::generation_runtime::VideoInput>,
        max_tokens: usize,
    ) -> Result<crate::models::wall_brain::Plan, String> {
        if (!images.is_empty() || video.is_some()) && self.mmproj.is_none() {
            return Err("Wall-Brain media requires --mmproj".into());
        }
        let plan = crate::models::wall_brain::Plan::new(ids, images, video)?;
        let capacity = plan
            .ids
            .len()
            .checked_add(max_tokens)
            .ok_or("context length overflow")?;
        if capacity > self.context_length() {
            return Err(format!(
                "request needs {capacity} tokens, exceeds context limit {}",
                self.context_length()
            ));
        }
        Ok(plan)
    }

    fn prepare_prefill(
        &self,
        request: &GenerationRequest,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>, Vec<[usize; 4]>), String> {
        if self.is_wall_brain() {
            let video = request.video.as_deref();
            let plan = self.media_plan(
                &request.token_ids,
                &request.images,
                video,
                request.max_new_tokens,
            )?;
            if !request.images.is_empty() || video.is_some() {
                let projector = self.mmproj.as_deref().ok_or("missing --mmproj")?;
                let projected = plan.encode(projector, &request.images, video, &self.pool)?;
                let model = self.model.lock().map_err(|e| e.to_string())?;
                return plan.prefill(model.trunk(), &projected);
            }
        } else {
            self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        }
        if request.images.is_empty() {
            Ok((
                request.token_ids.clone(),
                None,
                crate::models::qwen35::build_qwen35_positions(&request.token_ids, None, &[])?.0,
            ))
        } else {
            self.prepare_image_prefill(&request.token_ids, &request.images)
        }
    }
}

impl TextRuntime for HybridTextRuntime {
    fn arch(&self) -> &str {
        &self.arch
    }

    fn context_length(&self) -> usize {
        self.model
            .lock()
            .map(|model| model.trunk().config.context_limit())
            .unwrap_or(0)
            .min(self.max_context)
    }

    fn validate_temperature(&self, temperature: f32) -> Result<(), String> {
        if self.arch == "qwen4exp" && self.mtp_draft > 0 && temperature != 0.0 {
            return Err("--mtp-draft needs greedy decoding (temperature 0)".into());
        }
        Ok(())
    }

    fn preflight_prompt(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max_tokens: usize,
    ) -> Result<Option<usize>, String> {
        if self.is_wall_brain() {
            let tokens = self.media_plan(ids, images, None, max_tokens)?.ids.len();
            // A valid header can hide a truncated image. Reject it before starting SSE.
            for bytes in images {
                crate::app::media::decode_image_bytes(bytes)?;
            }
            return Ok(Some(tokens));
        }
        self.validate_request(ids, images, max_tokens)?;
        Ok(None)
    }

    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        if !self.is_wall_brain() {
            return Err("this text runtime does not support video input".into());
        }
        let video = request.video.as_deref().ok_or("missing video input")?;
        self.media_plan(
            &request.token_ids,
            &request.images,
            Some(video),
            request.max_new_tokens,
        )?;
        Ok(())
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        if !self.is_wall_brain() {
            return Err("this text runtime does not support candidate scoring".into());
        }
        #[cfg(feature = "parity-trace")]
        let _trace = crate::models::wall_brain::outer_trace_scope();
        let _scope = self.compute.enter_legacy_scope();
        #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
        self.trace_submissions();
        let (ids, embeddings, positions) = self.prepare_prefill(request)?;
        #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
        self.trace_submissions();
        let mut model = self.model.lock().map_err(|e| e.to_string())?;
        let mut session = self.lease_decoder(&mut model, ids.len())?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::usize_values(
            "wall_brain.prefill_limit",
            &[1],
            &[session.capture_batch_size()],
        ));
        let logits = match embeddings {
            Some(rows) => session.step(&rows, ids.len(), &positions),
            None => session.step_with_tokens(&ids, &positions),
        }?;
        #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
        self.trace_submissions();
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("wall_brain.jev.logits") {
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "wall_brain.jev.logits",
                None,
                &[logits.len()],
                &logits,
            ));
        }
        Ok(logits)
    }

    fn validate_request(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        if self.is_wall_brain() {
            return self
                .media_plan(token_ids, images, None, max_new_tokens)
                .map(|_| ());
        }
        let mut prompt_len = token_ids.len();
        if !images.is_empty() {
            if self.arch == "qwen4exp" && self.mtp_draft > 0 {
                return Err("--mtp-draft needs a text-only prompt".into());
            }
            if self.compute == crate::compute::ComputePolicy::Vulkan
                && !vulkan_allows_images(&self.arch)
            {
                return Err(format!(
                    "{} has no vision path; --mmproj/--image are not supported",
                    self.arch
                ));
            }
            if self.arch == "edge0" {
                return Err("Edge0-35B preview contains no vision weights; text input only".into());
            }
            if self.arch == crate::models::sensenova_loop::ARCH && images.len() != 1 {
                return Err(
                    "SenseNova Loop currently supports exactly one image per request".into(),
                );
            }
            let mmproj = self.mmproj.as_ref().ok_or(
                "image input requires a vision projector; start the server with --mmproj <path>",
            )?;
            let config = crate::models::qwen35::vision::clip_config::ClipVisionConfig::from_source(
                mmproj.as_ref(),
            )?;
            let mut vision_tokens = 0usize;
            for bytes in images {
                let image = crate::app::media::decode_image_bytes(bytes)?;
                let grid = crate::models::qwen35::vision::qwen_smart_resize(
                    image.width() as usize,
                    image.height() as usize,
                    &config,
                )?;
                vision_tokens = vision_tokens
                    .checked_add(grid.token_count())
                    .ok_or("vision token count overflow")?;
            }
            if vision_tokens > MAX_VISION_TOKENS {
                return Err(format!(
                    "image(s) expand to {vision_tokens} vision tokens, over the {MAX_VISION_TOKENS} \
                     token budget; downscale the image before sending"
                ));
            }
            let placeholders = self
                .tokenizer
                .special_token_id("image_pad")
                .map_or(0, |marker| {
                    token_ids.iter().filter(|&&id| id == marker).count()
                });
            // Templates already include the marker and vision delimiters.
            prompt_len = if placeholders > 0 {
                if placeholders != images.len() {
                    return Err("Image placeholder count does not match attached images".into());
                }
                prompt_len
                    .checked_sub(placeholders)
                    .and_then(|length| length.checked_add(vision_tokens))
            } else {
                prompt_len
                    .checked_add(vision_tokens)
                    .and_then(|length| length.checked_add(2))
            }
            .ok_or("context length overflow")?;
        }
        let capacity = prompt_len
            .checked_add(max_new_tokens)
            .ok_or("context length overflow")?;
        if capacity > self.context_length() {
            return Err(format!(
                "request needs {capacity} tokens, exceeds context limit {}",
                self.context_length()
            ));
        }
        Ok(())
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.compute.enter_legacy_scope();
        #[cfg(feature = "parity-trace")]
        let _trace = self
            .is_wall_brain()
            .then(crate::models::wall_brain::outer_trace_scope);
        // A Qwen4 request must not silently fall back to plain decoding when
        // the server was started with --mtp-draft.
        self.validate_temperature(request.sampling.temperature)?;
        if self.arch == "qwen4exp" && self.mtp_draft > 0 && request.video.is_some() {
            return Err("--mtp-draft needs a text-only prompt".into());
        }
        // Prepare embeddings before locking the model for the session.
        #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
        self.trace_submissions();
        let (prefill_ids, prefill_embeddings, prefill_positions) = self.prepare_prefill(request)?;
        #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
        self.trace_submissions();
        #[cfg(feature = "parity-trace")]
        if self.is_wall_brain() {
            use crate::parity_trace::{report, token_ids, usize_values};
            report(token_ids("wall_brain.prompt_ids", &prefill_ids));
            report(usize_values(
                "wall_brain.mrope_positions",
                &[prefill_positions.len(), 4],
                prefill_positions.as_flattened(),
            ));
        }
        // The DSpark sidecar takes over drafting when one is attached: the
        // per-round budget is the MTP count when both flags are set (the
        // CLI's rule) and otherwise the DSpark block size default of 8,
        // clamped by the sidecar's trained block size at draft time.
        let dspark_drafts = if self.dspark.is_some() {
            if self.mtp_draft > 0 {
                self.mtp_draft
            } else {
                8
            }
        } else {
            0
        };
        if dspark_drafts > 0 {
            // The CLI's guards, as request-time errors: the sidecar embeds
            // the prompt tokens itself through the target's embedding
            // table, so an image prompt (whose rows are projected vision
            // embeddings) cannot use it, and a sampled token would need a
            // rejection scheme the sidecar path does not implement.
            if !request.images.is_empty() {
                return Err(
                    "--dspark-model needs a text-only prompt: the vision path expands the \
                     prompt into projected embedding rows"
                        .into(),
                );
            }
            if request.sampling.temperature > 0.0 {
                return Err("--dspark-model needs greedy decoding (temperature 0)".into());
            }
        }
        if self.ngram_draft > 0 {
            // Same request-time guards as the DSpark path: the lookup works
            // on token ids (an image prompt's rows are projected vision
            // embeddings), and the verification is batched greedy.
            if !request.images.is_empty() {
                return Err(
                    "--ngram-draft needs a text-only prompt: the vision path expands the \
                     prompt into projected embedding rows"
                        .into(),
                );
            }
            if request.sampling.temperature > 0.0 {
                return Err("--ngram-draft needs greedy decoding (temperature 0)".into());
            }
        }
        // The speculative paths decode inside the session, which has no
        // repetition penalty of its own, so a penalty asked for here would
        // be dropped without a word. Say so instead of ignoring it -- the
        // same rule as the CLI.
        if request.sampling.repetition_penalty != 1.0
            && (self.mtp_draft > 0 || dspark_drafts > 0 || self.ngram_draft > 0)
        {
            return Err(
                "--repetition-penalty is not supported with speculative decoding \
                 (--mtp-draft / --dspark-model / --ngram-draft)"
                    .into(),
            );
        }
        // The speculative path writes the KV of the drafted tokens before it
        // knows whether the target accepts them, so the cache needs room for
        // one round of drafts on top of the committed tokens.
        let mtp_overhead = if self.mtp_draft > 0 || dspark_drafts > 0 || self.ngram_draft > 0 {
            self.mtp_draft.max(dspark_drafts).max(self.ngram_draft) + 1
        } else {
            0
        };
        let capacity = prefill_ids
            .len()
            .checked_add(request.max_new_tokens)
            .and_then(|length| length.checked_add(mtp_overhead))
            .ok_or("context length overflow")?;
        if capacity > self.context_length() {
            return Err(format!(
                "request needs {capacity} tokens, exceeds context limit {}",
                self.context_length()
            ));
        }
        let mut next_text_position = prefill_positions
            .iter()
            .flat_map(|p| &p[..3])
            .max()
            .copied()
            .and_then(|p| p.checked_add(1))
            .ok_or("invalid prefill positions")?;
        let mut model = self.model.lock().map_err(|e| e.to_string())?;
        let ple_media = model.trunk().config.qwen4.as_ref().and_then(|q4| {
            self.tokenizer
                .special_token_id("image_pad")
                .map(|marker| (marker, q4.ple_media_token()))
        });
        // A speculative verification projects the logits of every row of its
        // batch, so the device arena has to hold them. The DSpark sidecar's
        // round needs that even when the checkpoint has no draft head.
        // The same round may reject a draft, and the rollback replays the
        // recurrent state from the layers' projections, so the arena has to
        // hold those as well.
        let (mut lease, mut plain);
        let session = if self.resident.is_some() {
            lease = self.lease_decoder(&mut model, capacity)?;
            &mut *lease
        } else {
            plain = crate::models::qwen35::trunk::HybridSession::new_with_compute_and_row_logits(
                &mut *model,
                capacity,
                self.prefill_batch_size,
                self.pool.clone(),
                self.compute,
                mtp_overhead,
                dspark_drafts > 0 || self.mtp_draft > 0,
            )?;
            &mut plain
        };
        #[cfg(feature = "parity-trace")]
        if self.is_wall_brain() {
            crate::parity_trace::report(crate::parity_trace::usize_values(
                "wall_brain.prefill_limit",
                &[1],
                &[session.capture_batch_size()],
            ));
        }
        let eos_id = self.tokenizer.eos_id();
        let im_end_id = self.tokenizer.special_token_id("im_end");
        let mut decoder = self.tokenizer.streaming_decoder(false);
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        // The repetition penalty counts the tokens generated so far; the
        // prompt is not counted (the same convention as the CLI).
        let mut penalty_counts: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        // The speculative paths below commit several tokens per round, so
        // the one-token-at-a-time loop runs zero times when one is on.
        let mtp_enabled = self.mtp_draft > 0
            && dspark_drafts == 0
            && self.ngram_draft == 0
            && request.sampling.temperature <= 0.0
            && request.images.is_empty()
            && prefill_embeddings.is_none();
        let plain_steps = if mtp_enabled || dspark_drafts > 0 || self.ngram_draft > 0 {
            0
        } else {
            request.max_new_tokens
        };
        for step in 0..plain_steps {
            let pos = next_text_position;
            if step > 0 {
                next_text_position += 1;
            }
            let decode_positions = [[pos, pos, pos, 0]];
            let mut logits = if step == 0 {
                match &prefill_embeddings {
                    Some(embeddings) => {
                        if let Some((marker, media_token)) = ple_media {
                            let ids: Vec<_> = prefill_ids
                                .iter()
                                .map(|&id| if id == marker { media_token } else { id })
                                .collect();
                            session.set_forward_tokens(&ids);
                        }
                        session.step(embeddings, prefill_ids.len(), &prefill_positions)?
                    }
                    None => session.step_with_tokens(&prefill_ids, &prefill_positions)?,
                }
            } else {
                session.step_with_tokens(&token_ids[token_ids.len() - 1..], &decode_positions)?
            };
            #[cfg(all(feature = "parity-trace", feature = "vulkan"))]
            self.trace_submissions();
            #[cfg(feature = "parity-trace")]
            if crate::parity_trace::enabled("wall_brain.logits") && self.is_wall_brain() {
                crate::parity_trace::report(crate::parity_trace::checkpoint_at(
                    "wall_brain.logits",
                    None,
                    Some(step),
                    &[logits.len()],
                    &logits,
                ));
            }
            let Some(id) = sample_step(
                &mut logits,
                request.sampling.temperature,
                request.sampling.repetition_penalty,
                &penalty_counts,
                eos_id,
                im_end_id,
            )?
            else {
                finish = Finish::Eos;
                break;
            };
            token_ids.push(id);
            if request.sampling.repetition_penalty != 1.0 {
                *penalty_counts.entry(id).or_insert(0) += 1;
            }
            let chunk = decoder.push(id);
            if !chunk.is_empty() {
                text.push_str(&chunk);
                if sink.push_text(&chunk) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
        }
        if mtp_enabled {
            // The speculative path: the MTP draft head proposes tokens and
            // the target checks them in one forward pass. Greedy only: a
            // sampled token would need the rejection scheme.
            let ids: Vec<u32> = prefill_ids
                .iter()
                .map(|id| u32::try_from(*id).map_err(|_| "invalid negative token id".to_string()))
                .collect::<Result<Vec<u32>, String>>()?;
            let generation = session.mtp_generate(
                &ids,
                &prefill_positions,
                request.max_new_tokens,
                self.mtp_draft,
            )?;
            log::info!(
                "MTP speculative decode: {} rounds, {}/{} drafts accepted",
                generation.rounds,
                generation.accepted,
                generation.drafted
            );
            for id in generation.tokens {
                if eos_id == Some(id) || im_end_id == Some(id) {
                    finish = Finish::Eos;
                    break;
                }
                token_ids.push(id);
                let chunk = decoder.push(id);
                if !chunk.is_empty() {
                    text.push_str(&chunk);
                    if sink.push_text(&chunk) == Flow::Stop {
                        finish = Finish::Cancelled;
                        break;
                    }
                }
            }
        }
        if dspark_drafts > 0 {
            // The DSpark speculative path: the sidecar proposes a block of
            // tokens in one pass and the target checks them in a single
            // forward. The sidecar shares the target's embedding table
            // (llama.cpp's `ctx_other`); its session is rebuilt per request
            // because a `DflashSession` is one conversation's draft state
            // and the weight structs are zero-copy borrows over the two
            // mmaps the runtime already holds.
            let ids: Vec<u32> = prefill_ids
                .iter()
                .map(|id| u32::try_from(*id).map_err(|_| "invalid negative token id".to_string()))
                .collect::<Result<Vec<u32>, String>>()?;
            let sidecar = self
                .dspark
                .as_ref()
                .expect("dspark_drafts > 0 implies a sidecar");
            let dflash_weights =
                crate::models::dflash::trunk::weights::load_weights(sidecar.as_ref())?;
            let token_embd = crate::models::dflash::trunk::weights::load_weight(
                self._source.as_ref(),
                "token_embd.weight",
            )
            .ok_or("the target model has no token_embd.weight for the DSpark sidecar")?;
            let mut dflash = crate::models::dflash::DflashSession::new(
                dflash_weights,
                token_embd,
                None,
                self.pool.n_threads(),
                capacity,
                self.prefill_batch_size.max(dspark_drafts + 1),
            );
            let generation = session.dspark_generate(
                &mut dflash,
                &ids,
                &prefill_positions,
                request.max_new_tokens,
                dspark_drafts,
            )?;
            log::info!(
                "[dspark] {} rounds, {}/{} drafts accepted ({:.1}%)",
                generation.rounds,
                generation.accepted,
                generation.drafted,
                100.0 * generation.accepted as f64 / generation.drafted.max(1) as f64
            );
            for id in generation.tokens {
                if eos_id == Some(id) || im_end_id == Some(id) {
                    finish = Finish::Eos;
                    break;
                }
                token_ids.push(id);
                let chunk = decoder.push(id);
                if !chunk.is_empty() {
                    text.push_str(&chunk);
                    if sink.push_text(&chunk) == Flow::Stop {
                        finish = Finish::Cancelled;
                        break;
                    }
                }
            }
        }
        if self.ngram_draft > 0 {
            // The n-gram speculative path: the committed token history
            // proposes drafts (llama.cpp's `ngram-simple`) and the target
            // verifies them in one forward per round. A round with no
            // lookup match degenerates into the plain one-token step, so
            // the output is always the greedy output.
            let ids: Vec<u32> = prefill_ids
                .iter()
                .map(|id| u32::try_from(*id).map_err(|_| "invalid negative token id".to_string()))
                .collect::<Result<Vec<u32>, String>>()?;
            let config = crate::core::ngram::NgramSimpleConfig {
                size_n: self.ngram_lookup,
                size_m: self.ngram_draft,
            };
            let generation = session.ngram_generate(
                &ids,
                &prefill_positions,
                request.max_new_tokens,
                &config,
            )?;
            log::info!(
                "[ngram] {} rounds, {}/{} drafts accepted ({:.1}%)",
                generation.rounds,
                generation.accepted,
                generation.drafted,
                100.0 * generation.accepted as f64 / generation.drafted.max(1) as f64
            );
            for id in generation.tokens {
                if eos_id == Some(id) || im_end_id == Some(id) {
                    finish = Finish::Eos;
                    break;
                }
                token_ids.push(id);
                let chunk = decoder.push(id);
                if !chunk.is_empty() {
                    text.push_str(&chunk);
                    if sink.push_text(&chunk) == Flow::Stop {
                        finish = Finish::Cancelled;
                        break;
                    }
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        if self.is_wall_brain() {
            crate::parity_trace::report(crate::parity_trace::token_ids(
                "wall_brain.greedy_token_ids",
                &token_ids,
            ));
        }
        let tail = decoder.finish();
        if !tail.is_empty() && finish != Finish::Cancelled {
            text.push_str(&tail);
            let _ = sink.push_text(&tail);
        }
        // A reasoning opener that never closed cannot be stripped after the
        // fact (the sink already streamed it), so this only matters for
        // callers that read `GeneratedText::text`.
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }
}

// ---------------------------------------------------------------------------
// lfm2moe
// ---------------------------------------------------------------------------

pub struct Lfm2MoeTextRuntime {
    compute: crate::compute::ComputePolicy,
    session: Mutex<crate::models::lfm2moe::Lfm2MoeSession<'static>>,
    _source: Arc<dyn TensorSource>,
    tokenizer: Arc<crate::core::tokenizer::BPETokenizer>,
    arch: String,
    /// Same sampler the CLI lfm2moe trunk uses, so both front-ends agree.
    sampler: Lfm2MoeSampler,
}

impl Lfm2MoeTextRuntime {
    pub fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        options
            .compute
            .validate_text_arch(&arch_of(&options.source))?;
        let _scope = options.compute.enter_legacy_scope();
        let source = options.source.clone();
        let session = crate::models::lfm2moe::Lfm2MoeSession::from_source(
            source.as_ref(),
            options.threads,
            // Honor the caller's KV format, like every other adapter. Hard-
            // coding F16 here diverged from the CLI (which defaults to F32)
            // and the CLI/HTTP sentinel caught the resulting logit drift.
            options.kv_format,
            options.max_context,
        )?;
        // SAFETY: source outlives the runtime (see LlamaTextRuntime::new).
        let session: crate::models::lfm2moe::Lfm2MoeSession<'static> =
            unsafe { std::mem::transmute(session) };
        Ok(Self {
            compute: options.compute,
            session: Mutex::new(session),
            _source: source,
            tokenizer: options.tokenizer,
            arch: "lfm2moe".to_string(),
            sampler: Lfm2MoeSampler::default(),
        })
    }
}

impl TextRuntime for Lfm2MoeTextRuntime {
    fn arch(&self) -> &str {
        &self.arch
    }

    fn context_length(&self) -> usize {
        self.session
            .lock()
            .map(|session| session.config.n_ctx)
            .unwrap_or(0)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.compute.enter_legacy_scope();
        if self.compute == crate::compute::ComputePolicy::Vulkan && !request.images.is_empty() {
            return Err(format!(
                "{} has no vision path; --mmproj/--image are not supported",
                self.arch
            ));
        }
        let mut session = self.session.lock().map_err(|e| e.to_string())?;
        session.reset();
        let eos_id = self.tokenizer.eos_id();
        // `im_end` is intentionally not a stop id here: lfm2moe's template has
        // no ChatML assistant turn, so the model never emits it and treating
        // it as a stop would truncate answers. Matches the CLI trunk.
        let mut decoder = self.tokenizer.streaming_decoder(false);
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        // Prefill token by token (the session has no batched prefill entry).
        // `prompt_len` tells the session which steps are prefill, matching the
        // CLI's fused loop; without it decode steps take the prefill branch.
        session.prompt_len = request.token_ids.len();
        let mut logits = Vec::new();
        for &token_id in &request.token_ids {
            logits = session.forward_token(token_id)?;
        }
        self.sampler.prime(&request.token_ids);
        for _ in 0..request.max_new_tokens {
            let mut logits_owned = logits;
            let id = self.sampler.sample(
                &mut logits_owned,
                request.sampling.temperature,
                request.sampling.repetition_penalty,
            );
            logits = logits_owned;
            match crate::ops::generation_runtime::stop_after_sample(
                id,
                token_ids.len(),
                request.max_new_tokens,
                false,
                eos_id,
                None,
            ) {
                StepAction::StopEos => {
                    finish = Finish::Eos;
                    break;
                }
                StepAction::StopLimit => {
                    finish = Finish::Limit;
                    break;
                }
                StepAction::Continue => {}
            }
            token_ids.push(id);
            let chunk = decoder.push(id);
            if !chunk.is_empty() {
                text.push_str(&chunk);
                if sink.push_text(&chunk) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            logits = session.forward_token(id)?;
        }
        let tail = decoder.finish();
        if !tail.is_empty() && finish != Finish::Cancelled {
            text.push_str(&tail);
            let _ = sink.push_text(&tail);
        }
        // A reasoning opener that never closed cannot be stripped after the
        // fact (the sink already streamed it), so this only matters for
        // callers that read `GeneratedText::text`.
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }
}

/// The llama-family prompt builder, re-exported so the server's
/// `tools::build_prompt` does not need to reach into the model tree.
pub fn llama_prompt_tokens(
    source: &dyn TensorSource,
    prompt: &str,
    thinking: bool,
) -> Result<Vec<u32>, String> {
    build_prompt_tokens(source, prompt, thinking)
}
#[cfg(test)]
mod tests {
    use super::defaults;
    use super::RuntimeOptions;
    use crate::app::cli::{validate_cli_options, CliOptions};
    use std::sync::Arc;

    fn cli_defaults() -> CliOptions {
        // `--model x` is the minimum the validator needs to reach the
        // generation-option resolution.
        CliOptions {
            model: std::path::PathBuf::from("x.gguf").into(),
            ..CliOptions::default()
        }
    }

    #[test]
    fn audio_fingerprint_reuses_equal_audio_and_separates_changes() {
        let audio = vec![vec![0.0f32; 8], vec![1.0, -1.0, 0.5]];
        assert_eq!(
            super::audio_fingerprint(&audio),
            super::audio_fingerprint(&audio.clone())
        );
        let mut changed = audio.clone();
        changed[1][1] = -2.0;
        assert_ne!(
            super::audio_fingerprint(&audio),
            super::audio_fingerprint(&changed)
        );
        assert_ne!(
            super::audio_fingerprint(&audio),
            super::audio_fingerprint(&[vec![0.0f32; 8]])
        );
    }

    /// The whole point of `RuntimeOptions::defaults`: they must equal what the
    /// CLI resolves for the same (absent) flags. If the CLI changes a default,
    /// this test fails and forces both to move together.
    #[test]
    fn compute_runtime_scope_restores_on_error_and_rejects_images() {
        use super::*;
        use crate::compute::ComputePolicy;
        struct Probe(&'static str, ComputePolicy);
        impl TextRuntime for Probe {
            fn arch(&self) -> &str {
                self.0
            }
            fn context_length(&self) -> usize {
                4
            }
            fn ranked_sampling(&self) -> RankedSampling {
                RankedSampling {
                    top_k: Some(0),
                    top_p: Some(1.0),
                    seed: true,
                }
            }
            fn validate_request(&self, _: &[u32], _: &[Vec<u8>], _: usize) -> Result<(), String> {
                Err("probe validation error".into())
            }
            fn validate_temperature(&self, temperature: f32) -> Result<(), String> {
                assert_eq!(temperature, 0.25);
                Err("probe temperature error".into())
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn TokenSink,
            ) -> Result<GeneratedText, String> {
                assert_eq!(ComputePolicy::legacy(), self.1);
                Err("probe error".into())
            }
        }
        let _outer = ComputePolicy::Auto.enter_legacy_scope();
        let mut runtime = ComputeTextRuntime {
            inner: Box::new(Probe("qwen3", ComputePolicy::Cpu)),
            policy: ComputePolicy::Cpu,
        };
        assert_eq!(runtime.ranked_sampling(), runtime.inner.ranked_sampling());
        assert_eq!(runtime.ranked_sampling().top_k, Some(0));
        assert_eq!(
            runtime.validate_temperature(0.25).unwrap_err(),
            "probe temperature error"
        );
        let mut request = GenerationRequest::new(vec![1], 1);
        let mut sink = crate::ops::generation_runtime::CollectSink::default();
        assert_eq!(
            runtime
                .validate_request(&request.token_ids, &request.images, request.max_new_tokens)
                .unwrap_err(),
            "probe validation error"
        );
        assert_eq!(
            runtime.generate(&request, &mut sink).unwrap_err(),
            "probe error"
        );
        assert_eq!(ComputePolicy::legacy(), ComputePolicy::Auto);
        runtime.policy = ComputePolicy::Vulkan;
        request.images.push(vec![1]);
        // qwen3 has a vision path, so images reach the inner runtime instead
        // of being rejected.
        runtime.inner = Box::new(Probe("qwen3", ComputePolicy::Vulkan));
        assert_eq!(
            runtime.generate(&request, &mut sink).unwrap_err(),
            "probe error"
        );
        runtime.inner = Box::new(Probe("mage_vl", ComputePolicy::Vulkan));
        assert_eq!(
            runtime
                .validate_request(&request.token_ids, &request.images, 1)
                .unwrap_err(),
            "probe validation error"
        );
        assert_eq!(
            runtime.generate(&request, &mut sink).unwrap_err(),
            "probe error"
        );
        assert_eq!(ComputePolicy::legacy(), ComputePolicy::Auto);
        assert_eq!(ComputePolicy::legacy(), ComputePolicy::Auto);
        // The gate is capability, not device path: an arch with a vision path
        // takes images on every policy, and one without it is rejected with a
        // message that says so.
        for arch in [
            "qwen3vl",
            "qwen3vlmoe",
            "qwen2vl",
            "qwen35",
            "edge0",
            "sensenova_loop",
        ] {
            runtime.inner = Box::new(Probe(arch, ComputePolicy::Vulkan));
            assert_eq!(
                runtime
                    .validate_request(&request.token_ids, &request.images, 1)
                    .unwrap_err(),
                "probe validation error",
                "{arch}"
            );
            assert_eq!(
                runtime.generate(&request, &mut sink).unwrap_err(),
                "probe error",
                "{arch}"
            );
        }
        for arch in ["llama", "gemma4", "unknown"] {
            runtime.inner = Box::new(Probe(arch, ComputePolicy::Vulkan));
            let error = runtime
                .generate(&request, &mut sink)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("no vision path") && error.contains(arch),
                "{arch}: {error}"
            );
        }
        assert_eq!(ComputePolicy::legacy(), ComputePolicy::Auto);
    }

    #[test]
    fn runtime_options_match_cli_defaults() {
        let options = cli_defaults();
        validate_cli_options(&options).expect("minimal CliOptions must validate");
        assert_eq!(
            defaults::PREFILL_BATCH_SIZE,
            options.effective_prefill_batch_size().unwrap(),
            "prefill batch size drifted from the CLI"
        );
        assert_eq!(
            defaults::MAX_CONTEXT,
            options.effective_max_context(),
            "max context drifted from the CLI"
        );
        assert_eq!(
            defaults::PREFILL_BATCH_SIZE,
            crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE,
            "prefill default must mirror core::prefill"
        );
    }

    /// A `--dspark-model` sidecar attached to an arch whose forward does not
    /// capture the per-layer hidden states the draft encodes must fail the
    /// single dispatch point — the flag may never be silently dropped by an
    /// entry that does not implement the verify path.
    #[test]
    fn dspark_sidecar_is_rejected_outside_the_qwen35_trunk() {
        use super::*;
        for arch in ["llama", "qwen3", "qwen35moe", "edge0", "sensenova_loop"] {
            let options = RuntimeOptions::from_model(
                Arc::new(StubSource),
                Arc::new(crate::core::thread_pool::ComputePool::new(1)),
                Arc::new(stub_tokenizer()),
            )
            .with_dspark_model(Some(Arc::new(StubSource)));
            let error = match build_text_runtime(arch, options) {
                Err(error) => error,
                Ok(_) => panic!("the dspark gate must fire before any model loading ({arch})"),
            };
            assert!(
                error.contains("--dspark-model") && error.contains(arch),
                "arch {arch}: {error}"
            );
        }
    }

    /// The Inkling 2 loop captures the taps the DSpark draft encodes (the
    /// tapped visits' input hidden states and the model's final output),
    /// so the sidecar is accepted there.
    #[test]
    fn dspark_sidecar_is_accepted_for_the_inkling2_loop() {
        assert!(super::validate_dspark_arch("inkling2_loop").is_ok());
        assert!(super::validate_dspark_arch("inkling2").is_ok());
    }

    /// Same entry-coverage rule for the n-gram draft: the flag may never be
    /// silently dropped by an arch without the verify path, and it is one
    /// draft axis at a time.
    #[test]
    fn ngram_draft_is_rejected_outside_the_qwen35_trunk() {
        use super::*;
        for arch in ["llama", "qwen3", "qwen35moe", "edge0", "sensenova_loop"] {
            let options = RuntimeOptions::from_model(
                Arc::new(StubSource),
                Arc::new(crate::core::thread_pool::ComputePool::new(1)),
                Arc::new(stub_tokenizer()),
            )
            .with_ngram_draft(16);
            let error = match build_text_runtime(arch, options) {
                Err(error) => error,
                Ok(_) => panic!("the ngram gate must fire before any model loading ({arch})"),
            };
            assert!(
                error.contains("--ngram-draft") && error.contains(arch),
                "arch {arch}: {error}"
            );
        }
    }

    /// The n-gram draft refuses the combinations that would leave a flag
    /// silently dead: stacked with the other draft axes, or a budget below
    /// the lookup size (llama.cpp's ngram-simple never drafts there).
    #[test]
    fn ngram_draft_rejects_stacked_axes_and_sub_lookup_budgets() {
        use super::*;
        let base = || {
            RuntimeOptions::from_model(
                Arc::new(StubSource),
                Arc::new(crate::core::thread_pool::ComputePool::new(1)),
                Arc::new(stub_tokenizer()),
            )
        };
        let stacked_with_mtp = base().with_ngram_draft(16).with_mtp_draft(4);
        let error = match build_text_runtime("qwen35", stacked_with_mtp) {
            Err(error) => error,
            Ok(_) => panic!("the ngram/mtp combination must be rejected"),
        };
        assert!(
            error.contains("--ngram-draft") && error.contains("--mtp-draft"),
            "{error}"
        );
        let stacked_with_dspark = base()
            .with_ngram_draft(16)
            .with_dspark_model(Some(Arc::new(StubSource)));
        let error = match build_text_runtime("qwen35", stacked_with_dspark) {
            Err(error) => error,
            Ok(_) => panic!("the ngram/dspark combination must be rejected"),
        };
        assert!(
            error.contains("--ngram-draft") && error.contains("--dspark-model"),
            "{error}"
        );
        let sub_lookup = base().with_ngram_draft(8);
        let error = match build_text_runtime("qwen35", sub_lookup) {
            Err(error) => error,
            Ok(_) => panic!("a budget below the lookup size must be rejected"),
        };
        assert!(
            error.contains("--ngram-draft") && error.contains("lookup"),
            "{error}"
        );
    }

    fn tiny_hybrid_runtime(arch: &str, max_context: usize) -> super::HybridTextRuntime {
        use super::*;
        let mut model = crate::models::qwen35::trunk::tests::tiny_dense_session_model();
        model.config.n_ctx = 64;
        HybridTextRuntime {
            compute: crate::compute::ComputePolicy::Cpu,
            resident: None,
            model: Mutex::new(crate::models::hybrid::HybridTextModel::Qwen35(model)),
            _source: Arc::new(StubSource),
            tokenizer: Arc::new(stub_tokenizer()),
            pool: Arc::new(crate::core::thread_pool::ComputePool::new(1)),
            prefill_batch_size: 1,
            mmproj: None,
            threads: 1,
            arch: arch.into(),
            max_context,
            mtp_draft: 0,
            dspark: None,
            ngram_draft: 0,
            ngram_lookup: crate::core::ngram::NGRAM_SIMPLE_SIZE_N,
        }
    }

    fn tiny_wall_brain_runtime() -> super::HybridTextRuntime {
        use super::*;
        use crate::core::tensor::MetaValue;
        use crate::models::qwen3::trunk::tests::MapTensorSource;
        let mut runtime = tiny_hybrid_runtime("qwen35", 8);
        runtime._source = Arc::new(MapTensorSource {
            metadata: [
                (
                    "general.architecture".into(),
                    MetaValue::String("qwen35".into()),
                ),
                (
                    "wall_brain.source_revision".into(),
                    MetaValue::String("test".into()),
                ),
            ]
            .into(),
            ..Default::default()
        });
        runtime.resident = Some((Box::default(), KvFormat::F32));
        runtime
    }

    #[test]
    fn wall_brain_scoring_starts_with_fresh_state_after_a_different_prompt() {
        use super::*;
        let mut runtime = tiny_wall_brain_runtime();
        let a = GenerationRequest::new(vec![0, 1, 0], 1);
        let b = GenerationRequest::new(vec![7, 7], 1);
        let first = runtime.logits(&a).unwrap();
        let second = runtime.logits(&b).unwrap();
        let again = runtime.logits(&a).unwrap();
        assert!(first.iter().zip(&second).any(|(a, b)| (a - b).abs() > 1e-5));
        assert_eq!(first.len(), again.len());
        assert!(first.iter().zip(again).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn wall_brain_preflight_requires_matching_media_and_context() {
        use super::*;
        let mut runtime = tiny_wall_brain_runtime();
        assert_eq!(runtime.preflight_prompt(&[1, 2], &[], 6).unwrap(), Some(2));
        assert!(runtime
            .preflight_prompt(&[1, 2], &[], 7)
            .unwrap_err()
            .contains("context"));
        assert!(runtime.preflight_prompt(&[248056], &[], 2).is_err());
        assert!(runtime.preflight_prompt(&[248057], &[], 2).is_err());
        assert!(runtime
            .preflight_prompt(&[248056], &[vec![1]], 2)
            .unwrap_err()
            .contains("--mmproj"));

        runtime.mmproj = Some(Arc::new(StubSource));
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(64, 64)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let mut bytes = png.into_inner();
        assert_eq!(
            runtime
                .preflight_prompt(&[248056], std::slice::from_ref(&bytes), 2)
                .unwrap(),
            Some(4)
        );
        bytes.truncate(48);
        assert!(runtime.preflight_prompt(&[248056], &[bytes], 2).is_err());
    }

    #[test]
    fn cli_request_checks_the_loaded_runtime_before_generation() {
        use crate::app::text::cli_generation_request;
        let runtime = tiny_hybrid_runtime("qwen35", 64);
        let mut cli = CliOptions {
            temperature: Some(0.75),
            repetition_penalty: Some(1.2),
            max_tokens: Some(7),
            ..cli_defaults()
        };
        let request = cli_generation_request(vec![1], &cli, &runtime).unwrap();
        assert_eq!(request.max_new_tokens, 7);
        assert_eq!(request.sampling.temperature, 0.75);
        assert_eq!(request.sampling.repetition_penalty, 1.2);
        assert_eq!(request.sampling.seed, None);
        cli.seed = Some(0);
        assert_eq!(
            cli_generation_request(vec![1], &cli, &runtime).unwrap_err(),
            "--seed is not supported by qwen35"
        );
    }

    #[test]
    fn sophon_preflight_counts_image_tokens_before_inference() {
        use super::*;
        use crate::core::tensor::{MetaValue, MetaValueType};
        struct Source(std::collections::HashMap<String, MetaValue>);
        impl TensorSource for Source {
            fn metadata(&self, key: &str) -> Option<&MetaValue> {
                self.0.get(key)
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                panic!("preflight must not run inference")
            }
        }
        let tokenizer = Arc::new(stub_tokenizer());
        let pool = Arc::new(crate::core::thread_pool::ComputePool::new(1));
        let source = Arc::new(Source(
            [(
                "sophon_realtime.component".into(),
                MetaValue::String("thinker".into()),
            )]
            .into(),
        ));
        let options = RuntimeOptions::from_model(source, pool.clone(), tokenizer.clone())
            .with_max_context(64);
        let mut runtime = Qwen3TextRuntime {
            model: Arc::new(crate::models::qwen3::trunk::tests::test_model(
                tokenizer.clone(),
                128,
                32,
            )),
            tokenizer,
            pool,
            mmproj: None,
            threads: 1,
            options,
            arch: "qwen3vl".into(),
            minicpmo: false,
            media: Some(MediaCapabilities {
                audio: false,
                video: false,
            }),
            audio_cache: None,
        };
        assert_eq!(runtime.context_length(), 64);
        assert!(runtime
            .validate_request(&[0; 63], &[], 2)
            .unwrap_err()
            .contains("exceeds context limit 64"));
        assert!(runtime
            .validate_request(&[0], &[], usize::MAX)
            .unwrap_err()
            .contains("overflow"));
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(256, 256)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let images = vec![png.into_inner()];
        assert!(runtime
            .validate_request(&[0; 14], &images, 2)
            .unwrap_err()
            .contains("requires a vision projector"));
        let mut metadata: std::collections::HashMap<String, MetaValue> = [
            ("general.architecture", "clip"),
            ("sophon_realtime.component", "vision"),
            (
                "sophon_realtime.source_revision",
                crate::models::sophon_realtime::SOURCE_REVISION,
            ),
            ("clip.projector_type", "qwen3vl_merger"),
        ]
        .into_iter()
        .map(|(key, value)| (key.into(), MetaValue::String(value.into())))
        .collect();
        metadata.extend(
            [
                ("image_size", 256),
                ("patch_size", 16),
                ("spatial_merge_size", 2),
                ("embedding_length", 1152),
                ("feed_forward_length", 4304),
                ("block_count", 27),
                ("attention.head_count", 16),
                ("projection_dim", 5120),
            ]
            .into_iter()
            .map(|(key, value)| (format!("clip.vision.{key}"), MetaValue::Uint32(value))),
        );
        metadata.insert(
            "clip.vision.attention.layer_norm_epsilon".into(),
            MetaValue::Float32(1e-6),
        );
        metadata.insert(
            "clip.vision.is_deepstack_layers".into(),
            MetaValue::Array(
                MetaValueType::Bool,
                (0..27)
                    .map(|i| MetaValue::Bool([8, 16, 24].contains(&i)))
                    .collect(),
            ),
        );
        runtime.mmproj = Some(Arc::new(Source(metadata)));
        runtime.media = MediaCapabilities::load(
            runtime.options.source.as_ref(),
            runtime.mmproj.as_deref(),
            None,
        )
        .unwrap();
        assert_eq!(
            runtime.validate_request(&[0; 14], &images, 2).unwrap_err(),
            "request needs 82 tokens, exceeds context limit 64"
        );
        let marker = runtime.tokenizer.special_token_id("image_pad").unwrap();
        assert_eq!(
            runtime.preflight_prompt(&[marker], &images, 0).unwrap(),
            Some(64)
        );
        assert_eq!(
            runtime.preflight_prompt(&[], &images, 0).unwrap_err(),
            "request needs 66 tokens, exceeds context limit 64"
        );
        assert!(runtime
            .validate_request(&[marker, marker], &images, 0)
            .unwrap_err()
            .contains("placeholder count"));
        let mut request = GenerationRequest::new(vec![0; 14], 2);
        request.images = images;
        assert!(runtime
            .logits(&request)
            .unwrap_err()
            .contains("exceeds context limit 64"));
        assert!(runtime
            .generate(
                &request,
                &mut crate::ops::generation_runtime::CollectSink::default()
            )
            .unwrap_err()
            .contains("exceeds context limit 64"));
    }

    #[test]
    fn qwen4_mtp_rejects_media_and_sampling_before_inference() {
        use super::*;
        let mut runtime = tiny_hybrid_runtime("qwen4exp", 64);
        runtime.mtp_draft = 2;
        let mut request = GenerationRequest::new(vec![0], 1);
        let mut sink = crate::ops::generation_runtime::CollectSink::default();
        assert!(runtime
            .generate(&request, &mut sink)
            .unwrap_err()
            .contains("temperature 0"));
        assert!(runtime
            .validate_request(&request.token_ids, &[Vec::new()], 1)
            .unwrap_err()
            .contains("text-only prompt"));
        request.sampling.temperature = 0.0;
        request.video = Some(Arc::new(crate::ops::generation_runtime::VideoInput {
            frames: Vec::new(),
            timestamps: Vec::new(),
        }));
        assert!(runtime
            .generate(&request, &mut sink)
            .unwrap_err()
            .contains("text-only prompt"));
    }

    #[test]
    fn hybrid_runtime_enforces_configured_context_before_session_allocation() {
        use super::*;
        let mut runtime = tiny_hybrid_runtime("qwen35", 3);
        assert_eq!(runtime.context_length(), 3);
        let request = GenerationRequest::new(vec![0, 1], 2);
        let mut sink = crate::ops::generation_runtime::CollectSink::default();
        assert!(runtime
            .generate(&request, &mut sink)
            .unwrap_err()
            .contains("exceeds context limit 3"));
    }

    /// The repetition penalty reaches the hybrid sampler: the token that was
    /// generated wins without the penalty and loses with it.
    ///
    /// The penalty counts the tokens generated so far -- the prompt is not
    /// counted, the same convention as the CLI.
    #[test]
    fn the_repetition_penalty_moves_the_pick_on_fixed_logits() {
        use super::*;
        let mut counts = std::collections::HashMap::new();
        counts.insert(1u32, 1u32);
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_step(&mut logits, 0.0, 1.0, &counts, None, None).unwrap(),
            Some(1)
        );
        // 1.0 / 4 = 0.25, so the runner-up (0.5) wins.
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_step(&mut logits, 0.0, 4.0, &counts, None, None).unwrap(),
            Some(2)
        );
    }

    /// The default penalty (1.0) leaves the pick alone.
    #[test]
    fn the_default_repetition_penalty_is_a_no_op() {
        use super::*;
        let mut counts = std::collections::HashMap::new();
        counts.insert(1u32, 3u32);
        let mut logits = [0.25f32, 1.0, 0.5];
        assert_eq!(
            sample_step(&mut logits, 0.0, 1.0, &counts, None, None).unwrap(),
            Some(1)
        );
    }

    /// The speculative paths decode inside the session, which has no
    /// repetition penalty of its own, so a penalty asked for there must be
    /// rejected instead of being dropped silently.
    #[test]
    fn a_repetition_penalty_is_rejected_on_the_speculative_paths() {
        use super::*;
        let mut runtime = tiny_hybrid_runtime("qwen35", 64);
        runtime.mtp_draft = 2;
        let mut request = GenerationRequest::new(vec![0, 1], 2);
        request.sampling.repetition_penalty = 2.0;
        let mut sink = crate::ops::generation_runtime::CollectSink::default();
        assert_eq!(
            runtime.generate(&request, &mut sink).unwrap_err(),
            "--repetition-penalty is not supported with speculative decoding \
             (--mtp-draft / --dspark-model / --ngram-draft)"
        );
    }

    #[test]
    fn hybrid_image_preflight_checks_expanded_context_without_vision_inference() {
        use super::*;
        use crate::core::tensor::MetaValue;
        struct Projector(std::collections::HashMap<String, MetaValue>);
        impl TensorSource for Projector {
            fn metadata(&self, key: &str) -> Option<&MetaValue> {
                self.0.get(key)
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                panic!("preflight must not load vision tensors")
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                panic!("preflight must not load vision tensors")
            }
        }
        let mut runtime = tiny_hybrid_runtime("sensenova_loop", 64);
        let mut request = GenerationRequest::new(vec![0; 14], 2);
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(256, 256)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        request.images.push(bytes.into_inner());
        assert!(runtime
            .validate_request(&request.token_ids, &request.images, request.max_new_tokens)
            .unwrap_err()
            .contains("requires a vision projector"));
        runtime.mmproj = Some(Arc::new(Projector(
            [
                ("clip.vision.projection_dim", 4),
                ("clip.vision.image_size", 256),
                ("clip.vision.patch_size", 16),
                ("clip.vision.embedding_length", 4),
                ("clip.vision.feed_forward_length", 8),
                ("clip.vision.block_count", 1),
                ("clip.vision.attention.head_count", 1),
            ]
            .into_iter()
            .map(|(key, value)| (key.into(), MetaValue::Uint32(value)))
            .chain([(
                "clip.vision.attention.layer_norm_epsilon".into(),
                MetaValue::Float32(1e-6),
            )])
            .collect(),
        )));
        let mut sink = crate::ops::generation_runtime::CollectSink::default();
        assert_eq!(
            runtime
                .validate_request(&request.token_ids, &request.images, request.max_new_tokens)
                .unwrap_err(),
            "request needs 82 tokens, exceeds context limit 64"
        );
        assert_eq!(
            runtime.generate(&request, &mut sink).unwrap_err(),
            "request needs 82 tokens, exceeds context limit 64"
        );
        let marker = runtime.tokenizer.special_token_id("image_pad").unwrap();
        runtime
            .validate_request(&[marker], &request.images, 0)
            .unwrap();
        assert!(runtime
            .validate_request(&[marker, marker], &request.images, 0)
            .unwrap_err()
            .contains("placeholder count"));
        request.images.push(request.images[0].clone());
        assert!(runtime
            .validate_request(&request.token_ids, &request.images, request.max_new_tokens)
            .unwrap_err()
            .contains("exactly one image"));
        let mut small = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(32, 32)
            .write_to(&mut small, image::ImageFormat::Png)
            .unwrap();
        request.images = vec![small.into_inner()];
        runtime
            .validate_request(&request.token_ids, &request.images, request.max_new_tokens)
            .unwrap();
    }

    /// `capacity_for` is the single capacity rule adapters must use.
    #[test]
    fn capacity_for_is_the_cli_rule() {
        let source: Arc<dyn crate::core::tensor::TensorSource> = Arc::new(StubSource);
        let pool = Arc::new(crate::core::thread_pool::ComputePool::new(1));
        let tokenizer = Arc::new(stub_tokenizer());
        let options = RuntimeOptions::from_model(source, pool, tokenizer);

        // Default max_context (8192) caps models with a bigger n_ctx …
        assert_eq!(options.capacity_for(1_000_000), defaults::MAX_CONTEXT);
        // … and a smaller n_ctx wins when the model is smaller.
        assert_eq!(options.capacity_for(512), 512);
        // Never zero, even for absurd metadata.
        assert_eq!(options.capacity_for(0), 1);

        // An override must take effect (server passes --max-context through).
        let capped = RuntimeOptions::from_model(
            Arc::new(StubSource),
            Arc::new(crate::core::thread_pool::ComputePool::new(1)),
            Arc::new(stub_tokenizer()),
        )
        .with_max_context(256);
        assert_eq!(capped.capacity_for(4096), 256);
        assert_eq!(capped.capacity_for(128), 128);
    }

    /// Every field starts at `defaults::*` — a caller that constructs via
    /// `from_model` and changes nothing must get the documented behaviour.
    #[test]
    fn from_model_fills_every_default() {
        let options = RuntimeOptions::from_model(
            Arc::new(StubSource),
            Arc::new(crate::core::thread_pool::ComputePool::new(1)),
            Arc::new(stub_tokenizer()),
        );
        assert_eq!(options.threads, defaults::THREADS);
        assert_eq!(options.max_context, defaults::MAX_CONTEXT);
        assert_eq!(options.prefill_batch_size, defaults::PREFILL_BATCH_SIZE);
        // F32, matching `CliOptions::default()` so HTTP and CLI agree.
        assert!(matches!(options.kv_format, crate::app::cli::KvFormat::F32));
        // The default must equal the CLI's own resolution, not merely the
        // module constant — otherwise the two front-ends drift again.
        let cli = crate::app::cli::CliOptions::default();
        assert_eq!(options.kv_format, cli.kv_format);
        assert_eq!(options.max_context, cli.effective_max_context());
        assert_eq!(
            options.prefill_batch_size,
            cli.effective_prefill_batch_size().unwrap()
        );
    }

    struct StubSource;
    impl crate::core::tensor::TensorSource for StubSource {
        fn metadata(&self, _key: &str) -> Option<&crate::core::tensor::MetaValue> {
            None
        }
        fn tensor_info(&self, _name: &str) -> Option<&crate::core::tensor::TensorInfo> {
            None
        }
        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }

    fn stub_tokenizer() -> crate::core::tokenizer::BPETokenizer {
        use crate::core::tokenizer::BPETokenizer;
        use std::collections::HashMap;
        let metadata: HashMap<String, crate::core::tensor::MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                crate::core::tensor::MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".to_string(),
                crate::core::tensor::MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                crate::core::tensor::MetaValue::Array(
                    crate::core::tensor::MetaValueType::String,
                    ["u", "s", "e", "r", "\u{010a}", "H", "i", "<|image_pad|>"]
                        .map(|v| crate::core::tensor::MetaValue::String(v.into()))
                        .to_vec(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".to_string(),
                crate::core::tensor::MetaValue::Array(
                    crate::core::tensor::MetaValueType::Uint32,
                    [1u32, 1, 1, 1, 1, 1, 1, 3]
                        .map(crate::core::tensor::MetaValue::Uint32)
                        .to_vec(),
                ),
            ),
            (
                "tokenizer.ggml.merges".to_string(),
                crate::core::tensor::MetaValue::Array(
                    crate::core::tensor::MetaValueType::String,
                    vec![],
                ),
            ),
        ]);
        BPETokenizer::from_gguf_metadata(|k| metadata.get(k).cloned()).unwrap()
    }
}

impl HybridTextRuntime {
    /// Encode the request's images and expand the prompt for vision prefill.
    ///
    /// Returns `(ids, embeddings, positions)`: `ids` is the prompt with
    /// `[vision_start][image_pad x n_vis][vision_end]` spliced in at the start
    /// of the last user turn (before the assistant prefix), `embeddings` is the
    /// full prompt embedding row with the vision projections written over the
    /// placeholders, and `positions` is the m-rope position list for the
    /// expanded ids.
    ///
    /// Mirrors the CLI's qwen3.5 multimodal path (`app/text/multimodal.rs`),
    /// including where the placeholder run goes and the
    /// `inject_vision_embeddings` call.
    fn prepare_image_prefill(
        &self,
        prompt_ids: &[u32],
        images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, Option<Vec<f32>>, Vec<[usize; 4]>), String> {
        let _cpu = (self.arch == crate::models::sensenova_loop::ARCH)
            .then(|| crate::compute::ComputePolicy::Cpu.enter_legacy_scope());
        // The caller must NOT hold the model lock: we take it here for the
        // embedding injection and the mutex is not reentrant.
        let mmproj = self.mmproj.as_ref().ok_or_else(|| {
            "image input requires a vision projector; start the server with --mmproj <path>"
                .to_string()
        })?;
        let n_embd = self
            .model
            .lock()
            .map(|model| model.trunk().config.n_embd)
            .unwrap_or(0);
        if n_embd == 0 {
            return Err("Qwen3.5 config has n_embd = 0".into());
        }
        let image_pad = self
            .tokenizer
            .special_token_id("image_pad")
            .ok_or("Required token missing: <|image_pad|>")?;
        let vision_start = self
            .tokenizer
            .special_token_id("vision_start")
            .ok_or("Required token missing: <|vision_start|>")?;
        let vision_end = self
            .tokenizer
            .special_token_id("vision_end")
            .ok_or("Required token missing: <|vision_end|>")?;
        let im_start = self
            .tokenizer
            .special_token_id("im_start")
            .ok_or("Required token missing: <|im_start|>")?;

        // 1. Encode every image, collecting grids and projected embeddings.
        let mut grids = Vec::with_capacity(images.len());
        let mut projected: Vec<f32> = Vec::new();
        let mut n_vis_total = 0usize;
        // The projector family picks the encoder, not the tower: the RADIO
        // projector (ZDTaichu5.0-9B) drives a qwen35 tower with its own
        // encoder and a fixed input size.
        let family = crate::app::media::validate_mmproj_capabilities(
            "qwen35",
            mmproj.as_ref(),
            crate::app::media::MediaKind::Image,
        )?;
        for bytes in images {
            let image = crate::app::media::decode_image_bytes(bytes)?;
            let (grid, embedding) = if family == crate::app::media::ProjectorFamily::NemotronV2Vl {
                crate::app::text::vision::encode_nemotron_v2_vl_image(
                    mmproj.as_ref(),
                    &image,
                    self.threads,
                )?
            } else {
                crate::app::text::vision::encode_qwen35_image_dynamic(
                    mmproj.as_ref(),
                    &image,
                    self.threads,
                )?
            };
            n_vis_total += grid.token_count();
            grids.push(grid);
            projected.extend_from_slice(&embedding);
        }
        if n_vis_total == 0 {
            return Err("Vision encoder produced zero image tokens".into());
        }
        if n_vis_total > MAX_VISION_TOKENS {
            return Err(format!(
                "image(s) expand to {n_vis_total} vision tokens, over the {MAX_VISION_TOKENS} \
                 token budget; downscale the image before sending"
            ));
        }

        let ids = if prompt_ids.contains(&image_pad) {
            let counts: Vec<_> = grids.iter().map(|grid| grid.token_count()).collect();
            crate::prompt::jinja::expand_vision_placeholders(prompt_ids, image_pad, &counts)?
        } else {
            // 2. Splice the placeholder run into the user turn, right after the
            //    `user\n` role tokens and BEFORE the user's text — exactly where
            //    the CLI's multimodal path puts them
            //    (`append_qwen_message_tokens(..., "user", [vision][pad…][vision][text])`).
            //    Getting this position wrong silently blinds the model: it answered
            //    "black" for a solid-blue image when the run sat outside the turn.
            //    `tools.rs` builds the turn as `` `user\n` <text> ``,
            //    so the insert point is (first ``) + 1 + len(encode("user\n")).
            let mut user_prefix = vec![im_start];
            user_prefix.extend(self.tokenizer.encode(
                "user\n",
                crate::core::tokenizer::EncodeOptions {
                    add_special: false,
                    parse_special: false,
                },
            ));
            let insert_at = prompt_ids
                .windows(user_prefix.len())
                .rposition(|window| window == user_prefix)
                .map(|start| start + user_prefix.len())
                .ok_or("Image prompt requires a user turn")?;
            let mut ids = Vec::with_capacity(prompt_ids.len() + n_vis_total + 2);
            ids.extend_from_slice(&prompt_ids[..insert_at]);
            ids.push(vision_start);
            ids.extend(std::iter::repeat(image_pad).take(n_vis_total));
            ids.push(vision_end);
            ids.extend_from_slice(&prompt_ids[insert_at..]);
            ids
        };

        // 3. m-rope positions over the expanded ids.
        let (positions, _next) =
            crate::models::qwen35::build_qwen35_positions(&ids, Some(image_pad), &grids)?;

        // 4. Inject the vision projections over the placeholders.
        let prompt_i32: Vec<i32> = ids
            .iter()
            .copied()
            .map(|id| i32::try_from(id).map_err(|_| format!("Token ID {id} exceeds i32")))
            .collect::<Result<_, _>>()?;
        let model = self.model.lock().map_err(|e| e.to_string())?;
        let embeddings = crate::app::text::vision::inject_vision_embeddings(
            model.trunk(),
            &prompt_i32,
            Some(i32::try_from(image_pad).map_err(|_| "image_pad exceeds i32")?),
            &projected,
            n_vis_total,
            n_embd,
        )?;
        drop(model);
        Ok((ids, Some(embeddings), positions))
    }
}
