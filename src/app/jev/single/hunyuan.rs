//! JEV single-mode scorer for hunyuan.

use super::super::types::JevResult;
use super::jev_labels;
use super::jev_payload_json;
use super::jev_system_prompt;
use super::qwen3::PassForwards;
use super::run_jev_decision_core;
use super::verify_label_tokens_single;
use super::JevScorer;
use super::PreparedQuestion;
use crate::app::cli::resolve_thread_count;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::prompt::{build_hunyuan_chat_prompt, HunyuanMessage};
use std::sync::Arc;

pub(crate) fn run_jev_decision_hunyuan(
    source: Arc<dyn TensorSource>,
    context: &str,
    per_question: &[PreparedQuestion],
    n_threads_arg: usize,
    prefill_batch_size: usize,
    output_json: bool,
    jinja: crate::prompt::jinja::Options,
) -> Result<Vec<JevResult>, String> {
    let available_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_threads = resolve_thread_count(n_threads_arg, available_threads);
    let (model, jinja) = hunyuan_model(source.clone(), n_threads, &jinja)?;
    let mut scorer = HunyuanJevScorer::new(&model, jinja, prefill_batch_size);
    if !output_json {
        eprintln!("compute pool: {} threads (Hunyuan)", n_threads);
    }
    run_jev_decision_core(context, per_question, output_json, &mut scorer)
}

/// Hunyuan JEV scorer — wraps a `Qwen3Model` (Hunyuan reuses
/// Qwen3's trunk under the hood). The chat template is
/// `build_hunyuan_chat_prompt`; the passes go through [`PassForwards`], so
/// each one continues from the KV of the pass before it when their prompts
/// share leading chunks.
pub(crate) struct HunyuanJevScorer<'model> {
    /// `--jinja` template, resolved once in [`hunyuan_model`] where the
    /// source is available; `build_prompt` then renders per question.
    pub(crate) jinja: Option<crate::prompt::jinja::JinjaChatTemplate>,
    pub(crate) model: &'model crate::models::qwen3::Qwen3Model,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_batch_size: usize,
    forwards: PassForwards<'model>,
}

/// The model the Hunyuan scorer forwards over, and the chat template its
/// prompts are rendered with.
///
/// The scorer borrows the model, because the passes share one session and
/// the session borrows the model in turn.
pub(crate) fn hunyuan_model(
    source: Arc<dyn TensorSource>,
    n_threads: usize,
    jinja: &crate::prompt::jinja::Options,
) -> Result<
    (
        crate::models::qwen3::Qwen3Model,
        Option<crate::prompt::jinja::JinjaChatTemplate>,
    ),
    String,
> {
    let jinja = jinja.resolve(&|k| source.metadata(k).cloned())?;
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
    verify_label_tokens_single(&tokenizer)?;
    let pool = Arc::new(ComputePool::new(n_threads));
    let model =
        crate::models::qwen3::Qwen3Model::from_source(source.clone(), Arc::new(tokenizer), pool)?;
    Ok((model, jinja))
}

impl<'model> HunyuanJevScorer<'model> {
    pub(crate) fn new(
        model: &'model crate::models::qwen3::Qwen3Model,
        jinja: Option<crate::prompt::jinja::JinjaChatTemplate>,
        prefill_batch_size: usize,
    ) -> Self {
        let max_ctx = model.config().n_ctx;
        Self {
            jinja,
            model,
            max_ctx,
            prefill_batch_size,
            forwards: PassForwards::new(),
        }
    }
}

impl JevScorer for HunyuanJevScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "Hunyuan"
    }

    fn build_prompt(
        &mut self,
        context: &str,
        q: &PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        let labels = jev_labels(q);
        let system = jev_system_prompt(q.mode);
        let payload = jev_payload_json(context, q)?;
        // `--jinja` renders the model's own template. JEV opens the assistant
        // turn so the next token is the decision being scored, i.e.
        // `add_generation_prompt = true`, the same value generation uses.
        // `thinking` off so the scored position does not move into a
        // reasoning block.
        if let Some(template) = self.jinja.as_ref() {
            let ids = crate::prompt::jinja::render_text_conversation(
                self.model.tokenizer(),
                template,
                Some(system),
                &payload,
                Some(false),
            )?;
            return Ok((labels, ids));
        }
        let token_ids = build_hunyuan_chat_prompt(
            self.model.tokenizer(),
            &[
                HunyuanMessage {
                    role: "system",
                    content: system,
                },
                HunyuanMessage {
                    role: "user",
                    content: &payload,
                },
            ],
            true,
        )?;
        Ok((labels, token_ids))
    }

    fn forward_logits(
        &mut self,
        token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        let max_ctx = self.max_ctx;
        self.forwards
            .forward_logits(&self.model, token_ids, self.prefill_batch_size, |len| {
                max_ctx.min(len + 1)
            })
    }

    fn tokenizer(&self) -> &BPETokenizer {
        self.model.tokenizer()
    }
}
