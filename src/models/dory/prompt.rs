//! Dory chat uses the checkpoint's system turn, history and thinking policy.
//! JEV has its own scoring prefix and does not use the chat default.

use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::prompt::jinja::{self, ChatMessage, JinjaChatTemplate, Options};
use crate::prompt::legacy;

pub(crate) fn load_template(
    source: &dyn TensorSource,
    options: &Options,
) -> Result<JinjaChatTemplate, String> {
    if let Some(path) = options.file.as_deref() {
        return jinja::template_from_file(path);
    }
    jinja::template_from_source(&|key| source.metadata(key).cloned())
        .ok_or("Dory chat requires GGUF tokenizer.chat_template or --chat-template-file")?
}

pub(crate) fn chat_tokens(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    messages: &[ChatMessage],
    thinking: Option<bool>,
    options: &Options,
    cached: Option<&JinjaChatTemplate>,
) -> Result<Vec<u32>, String> {
    let owned;
    let template = match cached {
        Some(template) => template,
        None => {
            owned = load_template(source, options)?;
            &owned
        }
    };
    let ids = jinja::render_tokens(tokenizer, template, messages, true, thinking)?;
    if ids.is_empty() {
        return Err("Dory chat template produced no tokens".into());
    }
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled("prompt_ids") {
        crate::parity_trace::report(crate::parity_trace::token_ids("prompt_ids", &ids));
    }
    Ok(ids)
}

/// Build the CLI prompt. Explicit built-in presets and raw input remain
/// available when the caller hasn't requested a Jinja override.
pub fn single_turn_tokens(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    prompt: &str,
    preset: Option<&str>,
    thinking: Option<bool>,
    options: &Options,
) -> Result<Vec<u32>, String> {
    if let Some(name) = preset.filter(|_| !options.enabled()) {
        let formatted = match name.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "base" => Some(prompt.to_owned()),
            name => legacy::parse_preset(name).map(|template| template.render(prompt)),
        };
        if let Some(text) = formatted {
            return Ok(tokenizer.encode(
                &text,
                EncodeOptions {
                    add_special: true,
                    parse_special: true,
                },
            ));
        }
    }
    chat_tokens(
        source,
        tokenizer,
        &[ChatMessage::text("user", prompt)],
        thinking,
        options,
        None,
    )
}
