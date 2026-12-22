//! JEV single-mode scorer for qwen3.

use super::super::types::JevResult;
use super::build_jev_prompt;
use super::jev_labels;
use super::jev_payload_json;
use super::jev_system_prompt;
use super::run_jev_decision_core;
use super::verify_label_tokens_single;
use super::JevScorer;
use super::PreparedQuestion;
use crate::app::cli::{resolve_thread_count, KvFormat};
use crate::core::scratchpad::KvState;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_jev_decision_qwen3(
    source: Arc<dyn TensorSource>,
    context: &str,
    per_question: &[PreparedQuestion],
    n_threads_arg: usize,
    prefill_batch_size: usize,
    output_json: bool,
    mmproj_path: Option<&Path>,
    image_path: Option<&Path>,
    jinja: crate::prompt::jinja::Options,
    max_context: usize,
) -> Result<Vec<JevResult>, String> {
    let available_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_threads = resolve_thread_count(n_threads_arg, available_threads);
    // Image questions go through the shared multimodal logits helper rather than
    // `Qwen3JevScorer`: it owns the two projector families (qwen3vl merger and
    // Qwen2.5-Omni) plus their deepstack wiring, and is the same code the
    // `/v1/jev/image` HTTP endpoint exercises.
    if image_path.is_some() {
        let mmproj_path = mmproj_path.ok_or("--jev --image requires --mmproj")?;
        return run_jev_decision_qwen3_visual(
            source,
            context,
            per_question,
            n_threads,
            prefill_batch_size,
            output_json,
            mmproj_path,
            image_path.expect("image_path is Some"),
            max_context,
        );
    }
    let mut scorer = Qwen3JevScorer::new(
        source.clone(),
        n_threads,
        prefill_batch_size,
        &jinja,
        max_context,
    )?;
    if !output_json {
        eprintln!("compute pool: {} threads", scorer.pool().n_threads());
    }
    run_jev_decision_core(context, per_question, output_json, &mut scorer)
}

/// Score each JEV question from one multimodal forward pass.
#[allow(clippy::too_many_arguments)]
fn run_jev_decision_qwen3_visual(
    source: Arc<dyn TensorSource>,
    context: &str,
    per_question: &[PreparedQuestion],
    n_threads: usize,
    prefill_batch_size: usize,
    output_json: bool,
    mmproj_path: &Path,
    image_path: &Path,
    max_context: usize,
) -> Result<Vec<JevResult>, String> {
    use super::run_jev_decision_core;
    use super::JevScorer;

    // `compute_jev_result` encodes the A/B/C label chars through this
    // tokenizer to find their logits, so the visual scorer needs one even
    // though it never tokenizes the prompt itself. The labels live in the
    // text GGUF, which is the same source the multimodal helper loads.
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
    verify_label_tokens_single(&tokenizer)?;
    let mut scorer = Qwen3VisualJevScorer {
        tokenizer,
        source,
        pending: None,
        mmproj_path: mmproj_path.to_path_buf(),
        image_path: image_path.to_path_buf(),
        max_context,
        n_threads,
        prefill_batch_size,
    };
    if !output_json {
        eprintln!("compute pool: {} threads (Qwen3 visual)", n_threads);
    }
    run_jev_decision_core(context, per_question, output_json, &mut scorer)
}

/// JEV scorer backed by the shared qwen3 multimodal logits helper, so the two
/// projector families and their deepstack wiring stay in one place.
struct Qwen3VisualJevScorer {
    /// Only used to encode the candidate label chars for logit lookup.
    tokenizer: BPETokenizer,
    /// Rendered `(system, payload)` for the question being scored. `build_prompt`
    /// fills it and `forward_logits` consumes it; `run_jev_decision_core` calls
    /// the two back to back, so a single slot is enough.
    pending: Option<(String, String)>,
    mmproj_path: PathBuf,
    image_path: PathBuf,
    max_context: usize,
    source: Arc<dyn TensorSource>,
    n_threads: usize,
    prefill_batch_size: usize,
}

impl JevScorer for Qwen3VisualJevScorer {
    fn scorer_label(&self) -> &'static str {
        "Qwen3"
    }

    fn build_prompt(
        &mut self,
        context: &str,
        q: &PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        let labels = jev_labels(q);
        let system = jev_system_prompt(q.mode);
        let payload = jev_payload_json(context, q)?;
        self.pending = Some((system.to_string(), payload));
        // The token ids are rebuilt by the multimodal helper, which owns the
        // qwen3vl chat template, so nothing needs to be returned here.
        Ok((labels, Vec::new()))
    }

    fn forward_logits(
        &mut self,
        _token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        let (system, payload) = self
            .pending
            .take()
            .ok_or("visual JEV forward without a rendered prompt")?;
        crate::app::run_qwen3_family_multimodal_logits(
            self.source.as_ref(),
            self.source.clone(),
            &self.mmproj_path,
            Some(&self.image_path),
            None,
            None,
            &payload,
            self.n_threads,
            self.prefill_batch_size,
            Some(&system),
            self.max_context,
        )
    }

    fn tokenizer(&self) -> &BPETokenizer {
        &self.tokenizer
    }
}

/// Qwen3 JEV scorer — owns the `Qwen3Model` (which embeds the
/// tokenizer + compute pool) and forwards its passes through [`PassForwards`].
pub(crate) struct Qwen3JevScorer {
    pub(crate) model: crate::models::qwen3::Qwen3Model,
    pub(crate) prefill_batch_size: usize,
    max_context: usize,
    /// `--jinja` template, resolved once in `new()`.
    pub(crate) jinja: Option<crate::prompt::jinja::JinjaChatTemplate>,
    forwards: PassForwards,
}

/// Forwards JEV passes over a Qwen3 trunk. Every pass builds a fresh
/// `Qwen3Session`, but a pass whose prompt starts with tokens the previous
/// pass already forwarded continues from that pass's KV instead of prefilling
/// them again. Questions over one context, and the groups of one long
/// candidate set, all start that way.
pub(crate) struct PassForwards {
    /// Whether a pass may continue from the previous pass's KV.
    shared_kv: bool,
    /// The previous pass's prompt and the KV its forward left, when the
    /// forward succeeded.
    previous: Option<PreviousPrompt>,
    /// Whether the caller was told why passes are not continuing from each
    /// other.
    noted_unshared: bool,
}

/// The prompt of one JEV pass and the KV a forward of it left.
struct PreviousPrompt {
    tokens: Vec<u32>,
    kv: KvState,
}

impl PassForwards {
    pub(crate) fn new() -> Self {
        Self {
            shared_kv: shared_kv_enabled(),
            previous: None,
            noted_unshared: false,
        }
    }

    /// Forwards `token_ids` over `model` and returns the logits of its last
    /// row. `whole_capacity` says how much KV a forward of a prompt of that
    /// many tokens needs when it starts from an empty cache.
    pub(crate) fn forward_logits(
        &mut self,
        model: &crate::models::qwen3::Qwen3Model,
        token_ids: Vec<u32>,
        batch_size: usize,
        whole_capacity: impl FnOnce(usize) -> usize,
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        let previous = if self.shared_kv {
            self.previous.take()
        } else {
            None
        };
        // Only whole chunks are continued. A chunk that starts where the
        // chunks of a whole-prompt forward start holds the same rows, so the
        // forward is the same computation, not merely an equal one.
        let chunk = batch_size.max(1);
        let shared = previous.as_ref().map_or(0, |previous| {
            shared_prefix(&previous.tokens, &token_ids) / chunk * chunk
        });
        // Size the KV cache to the longest prompt so far, not to the model's
        // whole context. `new_with_compute` preallocates
        // `n_layer * capacity * kv_stride` bytes up front, so a model
        // advertising a 262144-token context asked for a 15 GB
        // allocation to score one short prompt and the HTTP server died
        // with "memory allocation of 15032385536 bytes failed".
        let kept = previous.as_ref().map_or(0, |previous| previous.kv.capacity);
        let capacity = kept.max(whole_capacity(token_ids.len()));
        let mut session = crate::models::qwen3::Qwen3Session::new_with_kv_state(
            model,
            capacity,
            KvFormat::F16,
            crate::core::scratchpad::KvLifecycle::Ephemeral,
        )?;
        let shared = match &previous {
            Some(previous) if shared > 0 => match session.restore_kv_prefix(&previous.kv, shared) {
                Ok(()) => shared,
                Err(error) => {
                    // A resident device session keeps its own token count and
                    // cannot roll back: this pass forwards its whole prompt.
                    if !self.noted_unshared {
                        self.noted_unshared = true;
                        eprintln!("[JEV] scoring every pass from an empty cache: {error}");
                    }
                    0
                }
            },
            _ => 0,
        };
        let positions =
            crate::models::qwen3::qwen_text_positions(token_ids.len())[shared..].to_vec();
        let input = crate::models::qwen3::Qwen3Input {
            token_ids: &token_ids[shared..],
            positions: &positions,
            embeddings: None,
            deepstack_embeddings: None,
        };
        let result = session
            .forward_logits(input, batch_size)
            .map_err(|e| format!("Qwen3 forward_logits failed: {e}"));
        // A failed forward leaves rows in the cache that no prompt holds.
        if result.is_ok() && self.shared_kv {
            self.previous = Some(PreviousPrompt {
                tokens: token_ids,
                kv: session.kv_state,
            });
        }
        result
    }
}

/// Whether a pass may continue from the KV of the previous one.
/// `RMI_JEV_SHARED_KV=0` scores every pass from an empty cache instead.
fn shared_kv_enabled() -> bool {
    std::env::var("RMI_JEV_SHARED_KV").as_deref() != Ok("0")
}

/// The rows of `next` that a forward of `previous` already computed: the
/// tokens the two prompts share at their start, less the last row, whose
/// logits the pass has to produce.
fn shared_prefix(previous: &[u32], next: &[u32]) -> usize {
    previous
        .iter()
        .zip(next)
        .take_while(|(previous, next)| previous == next)
        .count()
        .min(next.len().saturating_sub(1))
}

impl Qwen3JevScorer {
    pub(crate) fn new(
        source: Arc<dyn TensorSource>,
        n_threads: usize,
        prefill_batch_size: usize,
        jinja: &crate::prompt::jinja::Options,
        max_context: usize,
    ) -> Result<Self, String> {
        let mut jinja = jinja.clone();
        jinja.jinja |= crate::models::qwen3::is_wevisone(source.as_ref());
        jinja.jinja |= crate::app::arch_of(source.as_ref()) == "mage_vl";
        let jinja = jinja.resolve(&|k| source.metadata(k).cloned())?;
        let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
            .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
        verify_label_tokens_single(&tokenizer)?;
        let pool = Arc::new(ComputePool::new(n_threads));
        let model = crate::models::qwen3::Qwen3Model::from_source(
            source.clone(),
            Arc::new(tokenizer),
            pool,
        )?;
        Ok(Self {
            model,
            prefill_batch_size,
            max_context,
            jinja,
            forwards: PassForwards::new(),
        })
    }

    pub(crate) fn pool(&self) -> Arc<ComputePool> {
        self.model.pool()
    }
}

impl JevScorer for Qwen3JevScorer {
    fn scorer_label(&self) -> &'static str {
        "Qwen3"
    }

    fn build_prompt(
        &mut self,
        context: &str,
        q: &PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        let labels = jev_labels(q);
        let (token_ids, _payload) = build_jev_prompt(
            self.model.tokenizer(),
            context,
            q,
            false,
            self.jinja.as_ref(),
        )?;
        Ok((labels, token_ids))
    }

    fn forward_logits(
        &mut self,
        token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        crate::models::qwen3::trunk::util::checked_session_capacity(
            token_ids.len(),
            0,
            self.max_context.min(self.model.config().n_ctx),
        )?;
        self.forwards
            .forward_logits(&self.model, token_ids, self.prefill_batch_size, |len| len)
    }

    fn tokenizer(&self) -> &BPETokenizer {
        self.model.tokenizer()
    }
}

#[cfg(test)]
mod tests {
    use super::shared_prefix;

    #[test]
    fn shared_prefix_stops_where_the_prompts_differ() {
        let first: Vec<u32> = (0..70).collect();
        let mut second = first[..40].to_vec();
        second.extend(100..155);
        assert_eq!(shared_prefix(&first, &second), 40);
        assert_eq!(shared_prefix(&second, &first), 40);
    }

    #[test]
    fn shared_prefix_leaves_the_last_row_to_the_pass() {
        let prompt: Vec<u32> = (0..70).collect();
        // A prompt that ends inside the previous one still needs its own last
        // row: a cache holds keys and values, not logits.
        assert_eq!(shared_prefix(&prompt, &prompt[..40]), 39);
        assert_eq!(shared_prefix(&prompt, &prompt), 69);
        assert_eq!(shared_prefix(&prompt, &[]), 0);
    }
}
