//! Text-only JEV over a runtime and its compiled chat template.

use super::grouped::{
    allocate_group_labels, build_grouped_payload, build_grouped_system, run_jev_grouped_core,
    JevGroupedScorer,
};
use super::single::{
    jev_labels, jev_payload_json, jev_system_prompt, run_jev_decision_core,
    verify_label_tokens_single, JevScorer, PreparedQuestion,
};
use super::types::{JevGroupedResult, JevResult, PreparedGroupedQuestion};
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::BPETokenizer;
use crate::ops::generation_runtime::{GenerationRequest, TextRuntime};
use crate::prompt::jinja::{render_text_conversation, JinjaChatTemplate};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct TemplateScorer<'a> {
    runtime: &'a mut dyn TextRuntime,
    tokenizer: &'a BPETokenizer,
    template: &'a JinjaChatTemplate,
}

impl<'a> TemplateScorer<'a> {
    pub(crate) fn new(
        runtime: &'a mut dyn TextRuntime,
        tokenizer: &'a BPETokenizer,
        template: &'a JinjaChatTemplate,
    ) -> Result<Self, String> {
        verify_label_tokens_single(tokenizer)?;
        Ok(Self {
            runtime,
            tokenizer,
            template,
        })
    }

    pub(crate) fn score(
        &mut self,
        context: &str,
        questions: &[PreparedQuestion],
        output_json: bool,
    ) -> Result<Vec<JevResult>, String> {
        run_jev_decision_core(context, questions, output_json, self)
    }

    pub(crate) fn score_grouped(
        &mut self,
        source: Arc<dyn TensorSource>,
        context: &str,
        questions: &[PreparedGroupedQuestion],
        output_json: bool,
    ) -> Result<Vec<JevGroupedResult>, String> {
        run_jev_grouped_core(source, context, questions, output_json, self)
    }

    fn render(&self, system: &str, user: &str) -> Result<Vec<u32>, String> {
        let ids = if let Some(adapter) = crate::models::template_text::for_arch(self.runtime.arch())
            .filter(|m| m.supports_media())
        {
            let mut ids = adapter.render_single(
                self.tokenizer,
                self.template,
                Some(system),
                user,
                0,
                false,
                Some(false),
            )?;
            adapter.candidate_prefix(self.tokenizer, &mut ids)?;
            ids
        } else {
            render_text_conversation(
                self.tokenizer,
                self.template,
                Some(system),
                user,
                Some(false),
            )?
        };
        let context = self.runtime.context_length();
        if ids.len() > context {
            return Err(format!(
                "JEV prompt ({} tokens) exceeds model context ({context})",
                ids.len()
            ));
        }
        Ok(ids)
    }

    fn logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, Duration), String> {
        let started = Instant::now();
        let logits = self.runtime.logits(&GenerationRequest::new(ids, 0))?;
        if logits.len() < self.tokenizer.vocab_size() || logits.iter().any(|v| !v.is_finite()) {
            return Err("candidate scorer returned invalid vocabulary logits".into());
        }
        Ok((logits, started.elapsed()))
    }
}

impl JevScorer for TemplateScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "text runtime"
    }

    fn build_prompt(
        &mut self,
        context: &str,
        question: &PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String> {
        Ok((
            jev_labels(question),
            self.render(
                jev_system_prompt(question.mode),
                &jev_payload_json(context, question)?,
            )?,
        ))
    }

    fn forward_logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, Duration), String> {
        self.logits(ids)
    }

    fn tokenizer(&self) -> &BPETokenizer {
        self.tokenizer
    }
}

impl JevGroupedScorer for TemplateScorer<'_> {
    fn scorer_label(&self) -> &'static str {
        "text runtime"
    }

    fn build_grouped_prompt(
        &self,
        context: &str,
        question: &PreparedGroupedQuestion,
    ) -> Result<(Vec<Vec<char>>, Vec<u32>), String> {
        Ok((
            allocate_group_labels(question),
            self.render(
                build_grouped_system(),
                &build_grouped_payload(context, question)?,
            )?,
        ))
    }

    fn forward_logits(&mut self, ids: Vec<u32>) -> Result<(Vec<f32>, Duration), String> {
        self.logits(ids)
    }

    fn tokenizer(&self) -> &BPETokenizer {
        self.tokenizer
    }
}
