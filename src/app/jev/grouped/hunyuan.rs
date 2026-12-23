//! JEV grouped-mode scorer for hunyuan.

use super::super::single::JevScorer;
use super::super::types::{JevGroupedResult, PreparedGroupedQuestion};
use super::{
    allocate_group_labels, build_grouped_payload, build_grouped_system, grouped_prompt_via_jinja,
    run_jev_grouped_core, JevGroupedScorer,
};
use crate::app::cli::resolve_thread_count;
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::BPETokenizer;
use crate::prompt::{build_hunyuan_chat_prompt, HunyuanMessage};
use std::sync::Arc;

pub(crate) fn run_jev_grouped_hunyuan(
    source: Arc<dyn TensorSource>,
    context: &str,
    per_question: &[PreparedGroupedQuestion],
    n_threads_arg: usize,
    prefill_batch_size: usize,
    output_json: bool,
    jinja: crate::prompt::jinja::Options,
) -> Result<Vec<JevGroupedResult>, String> {
    let available_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let n_threads = resolve_thread_count(n_threads_arg, available_threads);
    let (model, jinja) =
        super::super::single::hunyuan::hunyuan_model(source.clone(), n_threads, &jinja)?;
    let mut scorer = HunyuanJevGroupedScorer::new(&model, jinja, prefill_batch_size);
    if !output_json {
        eprintln!("compute pool: {} threads (Hunyuan)", n_threads);
    }
    run_jev_grouped_core(source, context, per_question, output_json, &mut scorer)
}

/// Hunyuan JEV grouped scorer — wraps [`hunyuan::HunyuanJevScorer`] (uses
/// Qwen3Model under the hood + Session API).
struct HunyuanJevGroupedScorer<'model> {
    inner: super::super::single::hunyuan::HunyuanJevScorer<'model>,
}

impl<'model> HunyuanJevGroupedScorer<'model> {
    fn new(
        model: &'model crate::models::qwen3::Qwen3Model,
        jinja: Option<crate::prompt::jinja::JinjaChatTemplate>,
        prefill_batch_size: usize,
    ) -> Self {
        Self {
            inner: super::super::single::hunyuan::HunyuanJevScorer::new(
                model,
                jinja,
                prefill_batch_size,
            ),
        }
    }
}

impl JevGroupedScorer for HunyuanJevGroupedScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "Hunyuan"
    }

    fn build_grouped_prompt(
        &self,
        context: &str,
        q: &PreparedGroupedQuestion,
    ) -> Result<(Vec<Vec<char>>, Vec<u32>), String> {
        let group_labels = allocate_group_labels(q);
        let system = build_grouped_system();
        let payload = build_grouped_payload(context, q)?;
        // `--jinja`: this grouped scorer builds its prompt with its own
        // builder instead of the shared arch helper, so the template has to be
        // honoured here too or the flag is silently ignored for Hunyuan.
        if let Some(ids) = grouped_prompt_via_jinja(
            self.inner.model.tokenizer(),
            system,
            &payload,
            self.inner.jinja.as_ref(),
        )? {
            return Ok((group_labels, ids));
        }
        let token_ids = build_hunyuan_chat_prompt(
            self.inner.model.tokenizer(),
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
        Ok((group_labels, token_ids))
    }

    fn forward_logits(
        &mut self,
        token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        // super::super::single::hunyuan::HunyuanJevScorer::forward_logits runs the session for us.
        self.inner
            .forward_logits(token_ids)
            .map_err(|e| format!("Hunyuan grouped forward_logits failed: {e}"))
    }

    fn tokenizer(&self) -> &BPETokenizer {
        self.inner.tokenizer()
    }
}
