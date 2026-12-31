//! Registration for text-only models using their Jinja template and runtime-backed JEV.

use crate::app::text::RuntimeOptions;
use crate::core::{tensor::TensorSource, tokenizer::BPETokenizer};
use crate::ops::generation_runtime::TextRuntime;
use crate::prompt::{
    jinja::JinjaChatTemplate,
    tool::{Tool, ToolCall, ToolChoice},
};
use serde_json::Value;
use std::collections::HashMap;

/// A task-specific checkpoint can share a GGUF architecture with unrelated towers.
pub fn text_arch(source: &dyn TensorSource) -> &str {
    if super::confucius4_t3po::matches_source(source) {
        return super::confucius4_t3po::ARCH;
    }
    source
        .metadata("general.architecture")
        .and_then(crate::MetaValue::to_string_val)
        .unwrap_or_default()
}

pub(crate) fn for_arch(arch: &str) -> Option<&'static dyn TemplateText> {
    MODELS
        .iter()
        .find_map(|&(name, model)| (arch == name).then_some(model))
}

/// Hybrid checkpoints may share an architecture but use different thinking defaults.
pub(crate) fn prompt_starts_thinking(
    arch: &str,
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    ids: &[u32],
) -> bool {
    if let Some(model) = for_arch(arch) {
        return model.prompt_starts_thinking(tokenizer, ids);
    }
    super::hybrid::capabilities(source)
        .prompt_starts_thinking
        .is_some_and(|detect| detect(tokenizer, ids))
}

const MODELS: &[(&str, &dyn TemplateText)] = &[
    (
        super::confucius4_t3po::ARCH,
        &super::confucius4_t3po::Template,
    ),
    (
        super::minicpm5_moe::ARCH,
        &super::minicpm5_moe::TEMPLATE_TEXT,
    ),
];

pub(crate) struct TextTurn<'a> {
    pub(crate) role: &'a str,
    pub(crate) text: &'a str,
    pub(crate) calls: &'a [ToolCall],
    pub(crate) call_id: Option<&'a str>,
}

pub(crate) trait TemplateText: Sync {
    fn load_template(
        &self,
        source: &dyn TensorSource,
        template_override: Option<(&str, &str)>,
    ) -> Result<JinjaChatTemplate, String>;

    fn build_runtime(&self, options: RuntimeOptions) -> Result<Box<dyn TextRuntime>, String>;

    fn render_prompt(
        &self,
        tokenizer: &BPETokenizer,
        template: &JinjaChatTemplate,
        messages: &[TextTurn<'_>],
        tools: &[Tool],
        choice: &ToolChoice,
        thinking: Option<bool>,
    ) -> Result<Vec<u32>, String>;

    fn prompt_starts_thinking(&self, tokenizer: &BPETokenizer, prompt_ids: &[u32]) -> bool;

    fn tool_parser(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
    ) -> Result<Box<dyn ToolOutputParser>, String>;
}

pub(crate) enum ToolOutput {
    Text(String),
    Call { name: String, arguments: Value },
}

/// Converts chunks of decoded model output to text and complete calls.
pub(crate) trait ToolOutputParser: Send + Sync {
    fn answer_prefix(&self) -> Option<&'static str>;

    fn push(
        &mut self,
        text: &str,
        tools: &HashMap<String, Value>,
        tools_enabled: bool,
    ) -> Result<Vec<ToolOutput>, String>;

    fn finish(&mut self) -> Result<String, String>;
}
