//! Registration for models using their Jinja template and runtime-backed JEV.

use crate::app::text::RuntimeOptions;
use crate::core::{tensor::TensorSource, tokenizer::BPETokenizer};
use crate::ops::generation_runtime::{Flow, TextRuntime, TokenSink};
use crate::prompt::{
    jinja::{build_user_content, JinjaChatTemplate, MediaPart},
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

const MODELS: &[(&str, &dyn TemplateText)] = &[
    (
        super::confucius4_t3po::ARCH,
        &super::confucius4_t3po::Template,
    ),
    (
        super::minicpm5_moe::ARCH,
        &super::minicpm5_moe::TEMPLATE_TEXT,
    ),
    (super::muse_glimmer::ARCH, &super::muse_glimmer::ADAPTER),
];

pub(crate) fn supports_media(arch: &str) -> bool {
    for_arch(arch).is_some_and(TemplateText::supports_media)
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

pub(crate) struct TextTurn<'a> {
    pub(crate) role: &'a str,
    pub(crate) text: &'a str,
    pub(crate) content: Option<Value>,
    pub(crate) calls: &'a [ToolCall],
    pub(crate) call_id: Option<&'a str>,
}

pub(crate) trait TemplateText: Sync {
    fn supports_media(&self) -> bool {
        false
    }

    fn plain_text_parser(&self) -> Option<Box<dyn ToolOutputParser>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn render_single(
        &self,
        tokenizer: &BPETokenizer,
        template: &JinjaChatTemplate,
        system: Option<&str>,
        text: &str,
        image_count: usize,
        video: bool,
        thinking: Option<bool>,
    ) -> Result<Vec<u32>, String> {
        let mut media = vec![MediaPart::image(1); image_count];
        if video {
            media.push(MediaPart::new("video", 1));
        }
        let mut turns = Vec::new();
        if let Some(system) = system {
            turns.push(TextTurn {
                role: "system",
                text: system,
                content: None,
                calls: &[],
                call_id: None,
            });
        }
        turns.push(TextTurn {
            role: "user",
            text,
            content: Some(build_user_content(&media, text)),
            calls: &[],
            call_id: None,
        });
        self.render_prompt(
            tokenizer,
            template,
            &turns,
            &[],
            &ToolChoice::None,
            thinking,
        )
    }

    fn candidate_prefix(
        &self,
        _tokenizer: &BPETokenizer,
        _ids: &mut Vec<u32>,
    ) -> Result<(), String> {
        Ok(())
    }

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

/// A text-only endpoint uses the chat parser to strip protocol framing.
pub(crate) struct PlainTextSink<'a> {
    parser: Box<dyn ToolOutputParser>,
    inner: &'a mut dyn TokenSink,
    text: String,
    error: Option<String>,
}

impl<'a> PlainTextSink<'a> {
    pub(crate) fn new(parser: Box<dyn ToolOutputParser>, inner: &'a mut dyn TokenSink) -> Self {
        Self {
            parser,
            inner,
            text: String::new(),
            error: None,
        }
    }

    pub(crate) fn finish(mut self) -> Result<String, String> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let tail = self.parser.finish()?;
        if !tail.is_empty() {
            self.text.push_str(&tail);
            self.inner.push_text(&tail);
        }
        Ok(self.text)
    }
}

impl TokenSink for PlainTextSink<'_> {
    fn push_text(&mut self, chunk: &str) -> Flow {
        match self.parser.push(chunk, &HashMap::new(), false) {
            Ok(items) => {
                for item in items {
                    if let ToolOutput::Text(text) = item {
                        self.text.push_str(&text);
                        if self.inner.push_text(&text) == Flow::Stop {
                            return Flow::Stop;
                        }
                    }
                }
                Flow::Continue
            }
            Err(error) => {
                self.error = Some(error);
                Flow::Stop
            }
        }
    }
}
