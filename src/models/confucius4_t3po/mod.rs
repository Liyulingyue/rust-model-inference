//! Confucius4-T3PO uses Qwen2.5 weights and an interleaved translation history.
mod runtime;
#[cfg(test)]
mod tests;
pub(crate) mod translation;

use super::template_text::{TemplateText, TextTurn, ToolOutput, ToolOutputParser};
use crate::app::text::RuntimeOptions;
use crate::core::tensor::{require_tensor_type, GGMLType, GGMLType::*, MetaValue, TensorSource};
use crate::core::tokenizer::BPETokenizer;
use crate::ops::generation_runtime::TextRuntime;
use crate::prompt::jinja::{render_tokens, ChatMessage, JinjaChatTemplate};
use crate::prompt::tool::{Tool, ToolChoice};

pub const ARCH: &str = "confucius4_t3po";
const VOCAB: usize = 152064;
const STOP: [u32; 2] = [151643, 151645];

pub(super) fn matches_source(source: &dyn TensorSource) -> bool {
    let text = |key| source.metadata(key).and_then(MetaValue::to_string_val);
    text("general.architecture") == Some("qwen2")
        && matches!(
            text("general.name"),
            Some("Confucius4-SimulTrans" | "Confucius4-T3PO")
        )
}

fn validate_source(source: &dyn TensorSource) -> Result<(), String> {
    if !matches_source(source) {
        return Err("expected Confucius4-T3PO Qwen2 weights".into());
    }
    // Validate the released metadata before the shared decoder applies family defaults.
    for (key, expected) in [
        ("qwen2.block_count", 48),
        ("qwen2.embedding_length", 5120),
        ("qwen2.feed_forward_length", 13824),
        ("qwen2.attention.head_count", 40),
        ("qwen2.attention.head_count_kv", 8),
        ("qwen2.context_length", 32768),
        ("tokenizer.ggml.eos_token_id", STOP[1]),
        ("tokenizer.ggml.padding_token_id", STOP[0]),
    ] {
        if !matches!(source.metadata(key), Some(MetaValue::Uint32(n)) if *n == expected) {
            return Err(format!("invalid or missing Confucius4-T3PO {key}"));
        }
    }
    if !matches!(
        source.metadata("qwen2.rope.freq_base"),
        Some(MetaValue::Float32(1_000_000.0))
    ) || !matches!(
        source.metadata("qwen2.attention.layer_norm_rms_epsilon"),
        Some(MetaValue::Float32(1e-6))
    ) || source
        .metadata("qwen2.attention.layer_norm_epsilon")
        .is_some()
        || source
            .metadata("qwen2.rope.scaling.type")
            .is_some_and(|v| v.to_string_val() != Some("none"))
        || source
            .metadata("qwen2.rope.scaling.factor")
            .is_some_and(|v| v.to_f64() != Some(1.0))
        || source.metadata("qwen3vl.weight_only_projections").is_some()
        || source.tensor_info("cls.output.weight").is_some()
    {
        return Err("invalid Confucius4-T3PO decoder, RMS norm or RoPE".into());
    }
    for (key, expected) in [
        ("qwen2.vocab_size", VOCAB as u32),
        ("qwen2.attention.key_length", 128),
        ("qwen2.attention.value_length", 128),
        ("qwen2.rope.dimension_count", 128),
        ("qwen2.n_deepstack_layers", 0),
        ("qwen2.attention.sliding_window", 0),
    ] {
        if source
            .metadata(key)
            .is_some_and(|v| !matches!(v, MetaValue::Uint32(n) if *n == expected))
        {
            return Err(format!("invalid Confucius4-T3PO {key}"));
        }
    }
    if source
        .metadata("tokenizer.ggml.model")
        .and_then(MetaValue::to_string_val)
        != Some("gpt2")
        || source
            .metadata("tokenizer.ggml.pre")
            .and_then(MetaValue::to_string_val)
            != Some("qwen2")
        || !matches!(
            source.metadata("tokenizer.ggml.add_bos_token"),
            Some(MetaValue::Bool(false))
        )
        || source
            .metadata("tokenizer.ggml.add_eos_token")
            .is_some_and(|v| !matches!(v, MetaValue::Bool(false)))
        || source
            .metadata("tokenizer.ggml.tokens")
            .and_then(MetaValue::to_arr)
            .map(Vec::len)
            != Some(VOCAB)
        || !source
            .metadata("tokenizer.ggml.token_type")
            .and_then(MetaValue::to_arr)
            .is_some_and(|types| {
                types.len() == VOCAB
                    && types[151643..=151645]
                        .iter()
                        .all(|t| matches!(t, MetaValue::Int32(3) | MetaValue::Uint32(3)))
            })
        || source
            .metadata("tokenizer.ggml.merges")
            .and_then(MetaValue::to_arr)
            .map(|a| a.len())
            != Some(151387)
    {
        return Err("Confucius4-T3PO requires the Qwen2 BPE tokenizer".into());
    }
    validate_weights(source)
}

const MATRICES: &[GGMLType] = &[
    F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2K, Q3K, Q4K, Q5K, Q6K, Q1_0, IQ1_S, IQ1_M,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS,
];

// The shared decoder accepts tied heads and optional biases. Here all 579 tensors are required.
fn validate_weights(source: &dyn TensorSource) -> Result<(), String> {
    for i in 0..48 {
        for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            if source.tensor_info(&format!("blk.{i}.{name}")).is_some() {
                return Err(format!("unexpected QK norm blk.{i}.{name}"));
            }
        }
        for (suffix, dims) in [
            ("attn_q.bias", &[5120][..]),
            ("attn_k.bias", &[1024]),
            ("attn_v.bias", &[1024]),
            ("attn_norm.weight", &[5120]),
            ("ffn_norm.weight", &[5120]),
            ("attn_q.weight", &[5120, 5120]),
            ("attn_k.weight", &[5120, 1024]),
            ("attn_v.weight", &[5120, 1024]),
            ("attn_output.weight", &[5120, 5120]),
            ("ffn_gate.weight", &[5120, 13824]),
            ("ffn_up.weight", &[5120, 13824]),
            ("ffn_down.weight", &[13824, 5120]),
        ] {
            let types = if dims.len() == 1 {
                &[F32][..]
            } else {
                MATRICES
            };
            require_tensor_type(source, &format!("blk.{i}.{suffix}"), dims, types)?;
        }
    }
    for name in ["token_embd.weight", "output.weight"] {
        require_tensor_type(source, name, &[5120, VOCAB as u64], MATRICES)?;
    }
    require_tensor_type(source, "output_norm.weight", &[5120], &[F32])?;
    Ok(())
}

pub(super) struct Template;

impl TemplateText for Template {
    fn load_template(
        &self,
        source: &dyn TensorSource,
        custom: Option<(&str, &str)>,
    ) -> Result<JinjaChatTemplate, String> {
        if let Some((template, origin)) = custom {
            return JinjaChatTemplate::compile_huggingface(template, origin);
        }
        let template = source
            .metadata("tokenizer.chat_template")
            .and_then(MetaValue::to_string_val)
            .filter(|s| !s.is_empty())
            .ok_or("Confucius4-T3PO requires tokenizer.chat_template")?;
        JinjaChatTemplate::compile_huggingface(template, "Confucius4-T3PO tokenizer.chat_template")
    }

    fn build_runtime(&self, options: RuntimeOptions) -> Result<Box<dyn TextRuntime>, String> {
        Ok(Box::new(runtime::Runtime::new(options)?))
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
        self.tool_parser(tools, choice)?;
        let mut turns = Vec::with_capacity(messages.len());
        for message in messages {
            let role =
                match message.role {
                    "system" | "developer" if turns.is_empty() => "system",
                    "assistant" | "user" => message.role,
                    _ => return Err(
                        "Confucius4-T3PO accepts an initial system message and user/assistant text"
                            .into(),
                    ),
                };
            if message.call_id.is_some() || !message.calls.is_empty() || thinking == Some(true) {
                return Err("Confucius4-T3PO has no tool calls or thinking mode".into());
            }
            turns.push(ChatMessage::text(role, message.text));
        }
        render_tokens(tokenizer, template, &turns, true, None)
    }

    fn prompt_starts_thinking(&self, _: &BPETokenizer, _: &[u32]) -> bool {
        false
    }

    fn tool_parser(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
    ) -> Result<Box<dyn ToolOutputParser>, String> {
        if !tools.is_empty() || !matches!(choice, ToolChoice::Auto | ToolChoice::None) {
            return Err("Confucius4-T3PO does not support tools".into());
        }
        Ok(Box::new(Template))
    }
}

impl ToolOutputParser for Template {
    fn answer_prefix(&self) -> Option<&'static str> {
        None
    }
    fn push(
        &mut self,
        text: &str,
        _: &std::collections::HashMap<String, serde_json::Value>,
        _: bool,
    ) -> Result<Vec<ToolOutput>, String> {
        Ok(vec![ToolOutput::Text(text.to_owned())])
    }
    fn finish(&mut self) -> Result<String, String> {
        Ok(String::new())
    }
}
