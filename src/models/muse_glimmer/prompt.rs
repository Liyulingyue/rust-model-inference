use super::{runtime::Runtime, ARCH};
use crate::app::text::RuntimeOptions;
use crate::core::{
    tensor::{MetaValue, TensorSource},
    tokenizer::BPETokenizer,
};
use crate::models::template_text::{TemplateText, TextTurn, ToolOutput, ToolOutputParser};
use crate::ops::generation_runtime::TextRuntime;
use crate::prompt::{
    jinja::{encode_rendered_tokens, JinjaChatTemplate},
    tool::{validate_tools, Tool, ToolChoice},
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const HEADER: &str = "<|start|>assistant";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|eom|>";
const TOOL_OPEN: &str = "<atem:function_calls>";
const TOOL_END: &str = "</atem:function_calls>";

pub(crate) struct MuseAdapter;
pub(crate) static ADAPTER: MuseAdapter = MuseAdapter;

impl TemplateText for MuseAdapter {
    fn supports_media(&self) -> bool {
        true
    }

    fn plain_text_parser(&self) -> Option<Box<dyn ToolOutputParser>> {
        Some(Box::new(Parser {
            channel: Channel::Header,
            pending: String::new(),
        }))
    }

    fn candidate_prefix(&self, tokenizer: &BPETokenizer, ids: &mut Vec<u32>) -> Result<(), String> {
        let end = ids.len().saturating_sub(8);
        let suffix = tokenizer.decode(&ids[end..], true);
        if suffix.ends_with(" to=user<|message|>") {
            return Ok(());
        }
        if !suffix.ends_with(HEADER) {
            return Err("Muse Glimmer JEV template must open the assistant answer".into());
        }
        // The answer prefix ends before the first candidate letter in the vocabulary.
        ids.extend(tokenizer.encode(
            " to=user<|message|>",
            crate::core::tokenizer::EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        ));
        Ok(())
    }

    fn load_template(
        &self,
        source: &dyn TensorSource,
        override_: Option<(&str, &str)>,
    ) -> Result<JinjaChatTemplate, String> {
        let (template, origin) = match override_ {
            Some(pair) => pair,
            None => (
                source
                    .metadata("tokenizer.chat_template")
                    .and_then(MetaValue::to_string_val)
                    .ok_or(
                        "Muse Glimmer requires tokenizer.chat_template or --chat-template-file",
                    )?,
                ARCH,
            ),
        };
        JinjaChatTemplate::compile_huggingface(template, origin)
    }

    fn build_runtime(&self, options: RuntimeOptions) -> Result<Box<dyn TextRuntime>, String> {
        Ok(Box::new(Runtime::new(options)?))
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
        validate_tools(tools, choice, valid_name)?;
        let mut messages: Vec<_> = messages
            .iter()
            .map(|turn| {
                let calls: Vec<_> = turn
                    .calls
                    .iter()
                    .map(|call| {
                        json!({
                            "id": call.id,
                            "type": "function",
                            "function": { "name": call.name, "arguments": call.arguments },
                        })
                    })
                    .collect();
                json!({
                    "role": turn.role,
                    "content": turn.content.clone().unwrap_or_else(|| json!(turn.text)),
                    "tool_calls": calls, "tool_call_id": turn.call_id
                })
            })
            .collect();
        if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) {
            const INSTRUCTION: &str = "You must call one of the provided tools.";
            if let Some(system) = messages.first_mut().filter(|m| m["role"] == "system") {
                let content = system["content"].as_str().unwrap_or_default();
                system["content"] = json!(format!("{content}\n\n{INSTRUCTION}"));
            } else {
                messages.insert(0, json!({"role": "system", "content": INSTRUCTION}));
            }
        }
        let tools: Vec<_> = tools.iter().filter(|tool| match choice {
            ToolChoice::None => false,
            ToolChoice::Named(name) => tool.name == *name,
            _ => true,
        }).map(|tool| json!({"type": "function", "function": {
            "name": tool.name, "description": tool.description.as_deref().unwrap_or_default(),
            "parameters": tool.parameters
        }})).collect();
        let mut context =
            json!({"messages": messages, "tools": tools, "add_generation_prompt": true});
        if let Some(thinking) = thinking {
            context["reasoning_effort"] = json!(if thinking { "xhigh" } else { "low" });
        }
        let rendered = template.render_context(&context)?;
        Ok(encode_rendered_tokens(tokenizer, &rendered))
    }

    fn prompt_starts_thinking(&self, _tokenizer: &BPETokenizer, _prompt: &[u32]) -> bool {
        false
    }

    fn tool_parser(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
    ) -> Result<Box<dyn ToolOutputParser>, String> {
        validate_tools(tools, choice, valid_name)?;
        Ok(Box::new(Parser {
            channel: Channel::Header,
            pending: String::new(),
        }))
    }
}

fn valid_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(format!("Invalid Muse tool name: {name:?}"));
    }
    Ok(())
}

#[derive(Debug)]
enum Channel {
    Header,
    Text,
    Reasoning,
    Tool(String),
    Boundary,
}

struct Parser {
    channel: Channel,
    pending: String,
}

impl ToolOutputParser for Parser {
    fn answer_prefix(&self) -> Option<&'static str> {
        None
    }

    fn push(
        &mut self,
        text: &str,
        tools: &HashMap<String, Value>,
        tools_enabled: bool,
    ) -> Result<Vec<ToolOutput>, String> {
        self.pending.push_str(text);
        let mut out = Vec::new();
        loop {
            match &self.channel {
                Channel::Header => {
                    if self.pending.starts_with(HEADER) {
                        self.pending.drain(..HEADER.len());
                    }
                    if [HEADER, " to=", MESSAGE]
                        .iter()
                        .any(|prefix| prefix.starts_with(&self.pending))
                    {
                        break;
                    }
                    if self.pending.starts_with(" to=") || self.pending.starts_with(MESSAGE) {
                        let Some(i) = self.pending.find(MESSAGE) else {
                            break;
                        };
                        self.channel = match self.pending[..i].strip_prefix(" to=").unwrap_or("") {
                            "self" => Channel::Reasoning,
                            "" | "user" | "commentary" => Channel::Text,
                            name if tools_enabled && tools.contains_key(name) => {
                                Channel::Tool(name.into())
                            }
                            name => return Err(format!("Unsupported Muse recipient {name:?}")),
                        };
                        self.pending.drain(..i + MESSAGE.len());
                    } else {
                        self.channel = Channel::Text;
                    }
                }
                Channel::Tool(name) => {
                    let Some(end) = self.pending.find(TOOL_END) else {
                        break;
                    };
                    let arguments = parse_atem(&self.pending[..end], name, &tools[name])?;
                    out.push(ToolOutput::Call {
                        name: name.clone(),
                        arguments,
                    });
                    self.pending.drain(..end + TOOL_END.len());
                    self.channel = Channel::Reasoning; // Consume the whitespace before the message terminator.
                }
                Channel::Text | Channel::Reasoning => {
                    let boundary = self.pending.find(END);
                    let len = boundary.unwrap_or_else(|| {
                        self.pending.len()
                            - (1..END.len())
                                .rev()
                                .find(|&n| self.pending.ends_with(&END[..n]))
                                .unwrap_or(0)
                    });
                    if matches!(self.channel, Channel::Text) && len > 0 {
                        out.push(ToolOutput::Text(self.pending[..len].into()));
                    }
                    self.pending.drain(..len);
                    if boundary.is_none() {
                        break;
                    }
                    self.pending.drain(..END.len());
                    self.channel = Channel::Boundary;
                }
                Channel::Boundary => {
                    if self.pending.is_empty() {
                        break;
                    }
                    self.channel = Channel::Header;
                }
            }
        }
        Ok(out)
    }

    fn finish(&mut self) -> Result<String, String> {
        match &self.channel {
            Channel::Boundary | Channel::Reasoning => Ok(String::new()),
            Channel::Text if self.pending.is_empty() => Ok(String::new()),
            Channel::Text => Err("truncated Muse Glimmer message delimiter".into()),
            Channel::Header => Err("truncated Muse Glimmer message header".into()),
            Channel::Tool(_) => Err("truncated Muse Glimmer tool call".into()),
        }
    }
}

fn parse_atem(body: &str, name: &str, schema: &Value) -> Result<Value, String> {
    let body = body
        .trim()
        .strip_prefix(TOOL_OPEN)
        .ok_or("Missing ATEM tool block")?;
    let invoke = format!("<atem:invoke name=\"{name}\">");
    let mut body = body
        .trim()
        .strip_prefix(&invoke)
        .and_then(|s| s.trim().strip_suffix("</atem:invoke>"))
        .ok_or("ATEM invoke does not match its recipient")?
        .trim();
    let mut args = Map::new();
    while !body.is_empty() {
        let (key, tail) = body
            .strip_prefix("<atem:parameter name=\"")
            .and_then(|s| s.split_once("\">"))
            .ok_or("Invalid ATEM parameter tag")?;
        valid_name(key)?;
        let (value, next) = tail
            .split_once("</atem:parameter>")
            .ok_or("Unclosed ATEM parameter")?;
        let property = &schema["properties"][key];
        let value = if property["type"] == "string"
            || property["type"]
                .as_array()
                .is_some_and(|types| types.iter().any(|t| t == "string"))
        {
            Value::String(value.to_owned())
        } else {
            if property["type"].is_null() {
                serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_owned()))
            } else {
                serde_json::from_str(value)
                    .map_err(|_| format!("Invalid JSON in ATEM parameter {key:?}"))?
            }
        };
        if args.insert(key.to_owned(), value).is_some() {
            return Err(format!("Duplicate ATEM parameter {key:?}"));
        }
        body = next.trim();
    }
    Ok(Value::Object(args))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_channels_do_not_emit_reasoning_or_tool_markup() {
        let schema =
            json!({"properties": {"city": {"type": "string"}, "count": {"type": "integer"}}});
        let tools = HashMap::from([("weather".into(), schema)]);
        let mut parser = Parser {
            channel: Channel::Header,
            pending: String::new(),
        };
        let raw = concat!(
            " to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>",
            "Checking. <|eom|><|start|>assistant to=weather<|message|><atem:function_calls>",
            "<atem:invoke name=\"weather\"><atem:parameter name=\"city\">null</atem:parameter>",
            "<atem:parameter name=\"count\">2</atem:parameter></atem:invoke></atem:function_calls>"
        );
        let out: Vec<_> = raw
            .chars()
            .flat_map(|c| parser.push(&c.to_string(), &tools, true).unwrap())
            .collect();
        let mut text = String::new();
        let mut calls = Vec::new();
        for value in out {
            match value {
                ToolOutput::Text(chunk) => text.push_str(&chunk),
                ToolOutput::Call { name, arguments } => calls.push((name, arguments)),
            }
        }
        assert_eq!(text, "Checking. ");
        assert_eq!(
            calls,
            [("weather".to_string(), json!({"city": "null", "count": 2}))]
        );
    }

    #[test]
    fn finish_rejects_truncated_protocol_states() {
        let parser = || Parser {
            channel: Channel::Header,
            pending: String::new(),
        };

        let mut header = parser();
        assert!(header.finish().is_err());
        header.push(" to=user", &HashMap::new(), false).unwrap();
        assert!(header.finish().is_err());

        let mut tool = parser();
        let tools = HashMap::from([(
            "weather".into(),
            json!({"properties": {"city": {"type": "string"}}}),
        )]);
        tool.push(" to=weather<|message|><atem:function_calls>", &tools, true)
            .unwrap();
        assert!(tool.finish().is_err());

        let mut delimiter = parser();
        delimiter
            .push(" to=user<|message|>answer<|eo", &HashMap::new(), false)
            .unwrap();
        assert!(delimiter.finish().is_err());

        let mut next_header = parser();
        next_header
            .push(
                " to=user<|message|>answer<|eom|><|start|>",
                &HashMap::new(),
                false,
            )
            .unwrap();
        assert!(next_header.finish().is_err());
    }

    #[test]
    fn finish_accepts_completed_messages_and_truncated_reasoning() {
        let mut complete = Parser {
            channel: Channel::Header,
            pending: String::new(),
        };
        complete
            .push(" to=user<|message|>answer<|eom|>", &HashMap::new(), false)
            .unwrap();
        assert_eq!(complete.finish().unwrap(), "");

        let mut reasoning = Parser {
            channel: Channel::Header,
            pending: String::new(),
        };
        reasoning
            .push(" to=self<|message|>unfinished", &HashMap::new(), false)
            .unwrap();
        assert_eq!(reasoning.finish().unwrap(), "");
    }
}
