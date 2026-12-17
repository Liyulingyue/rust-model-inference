//! MiniCPM5-15B-A2.5B text decoder.

mod config;
#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
pub(super) mod expert;
mod runtime;
mod session;
mod tool_xml;
mod weights;

pub(crate) const ARCH: &str = "minicpm5_moe";

use super::template_text::{TemplateText, TextTurn, ToolOutputParser};
use crate::app::text::RuntimeOptions;
use crate::core::{tensor::TensorSource, tokenizer::BPETokenizer};
use crate::ops::generation_runtime::TextRuntime;
use crate::prompt::{
    jinja::JinjaChatTemplate,
    tool::{Tool, ToolChoice},
};

pub(super) struct MiniCpm5Template;
pub(super) static TEMPLATE_TEXT: MiniCpm5Template = MiniCpm5Template;

impl TemplateText for MiniCpm5Template {
    fn supports_ranked_sampling(&self) -> bool {
        true
    }

    fn load_template(
        &self,
        source: &dyn TensorSource,
        template_override: Option<(&str, &str)>,
    ) -> Result<JinjaChatTemplate, String> {
        runtime::load_template(source, template_override)
    }

    fn build_runtime(&self, options: RuntimeOptions) -> Result<Box<dyn TextRuntime>, String> {
        Ok(Box::new(runtime::MiniCpm5Runtime::new(options)?))
    }

    fn render_prompt(
        &self,
        tokenizer: &BPETokenizer,
        template: &JinjaChatTemplate,
        messages: &[TextTurn<'_>],
        tools: &[Tool],
        choice: &ToolChoice,
        thinking: Option<bool>,
    ) -> Result<Vec<u32>, String> {
        // Keep direct-answer mode the default on CLI and HTTP.
        tool_xml::render_prompt(
            tokenizer,
            template,
            messages,
            tools,
            choice,
            thinking.unwrap_or(false),
        )
    }

    fn prompt_starts_thinking(&self, tokenizer: &BPETokenizer, prompt_ids: &[u32]) -> bool {
        // A custom template may omit the opener even when thinking is requested.
        tokenizer
            .decode(&prompt_ids[prompt_ids.len().saturating_sub(8)..], true)
            .trim_end()
            .ends_with("<think>")
    }

    fn tool_parser(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
    ) -> Result<Box<dyn ToolOutputParser>, String> {
        Ok(Box::new(tool_xml::Parser::new(tools, choice)?))
    }
}

#[cfg(test)]
mod tests;
