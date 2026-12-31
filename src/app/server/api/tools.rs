use super::protocol::{Delta, Message, Tool, ToolCall, ToolChoice};
use crate::core::tensor::TensorSource;
use crate::models::template_text::{self, TextTurn, ToolOutput, ToolOutputParser};
use crate::{
    prompt::{build_qwen_chat_prompt, QwenMessage},
    BPETokenizer,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const MARKERS: &[&str] = &[
    "<tool_call",
    "</tool_call",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
];
const AION_OPEN: &str = "<|tool_call|>";
const AION_CLOSE: &str = "<|/tool_call|>";
const AION_MARKERS: &[&str] = &["<|tool_call", "<|/tool_call"];
const MAX_CALL_BYTES: usize = 1024 * 1024;

// Text-only portions of the official Qwen/Qwen3-0.6B and Qwen/Qwen3.5-0.8B
// tokenizer_config.json templates. ChatML controls are supplied by prompt.rs;
// message content and tool schemas remain ordinary text, never special tokens.
const QWEN3_TOOLS: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const QWEN3_CALL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
const QWEN35_TOOLS: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const QWEN35_CALL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

fn is_qwen35(arch: &str) -> Result<bool, String> {
    match arch {
        // qwen2vl / qwen3vlmoe ride the same Qwen3 ChatML prompt as qwen3;
        // their projector differs, which the runtime's image path handles.
        "qwen3" | "qwen3moe" | "minimind2moe" | "qwen3vl" | "lfm2moe" | "qwen2vl"
        | "qwen3vlmoe" | "mage_vl" => Ok(false),
        // Mellum 2.1 ships ChatML (`<|im_start|>role\n … <|im_end|>\n`) with
        // the same `# Tools` preamble as Qwen3, so it rides the Qwen3
        // renderer.
        "mellum" => Ok(false),
        // Falcon-H1 uses the same ChatML role markers as Qwen (verified
        // against the unsloth GGUF: <|im_start|>user\n...
        // <|im_end|> <|im_start|>assistant\n), so it rides the same
        // renderer; it has no tool grammar and no vision path, so
        // build_prompt rejects tools/images before we get here.
        "falcon-h1" => Ok(false),
        // Dory and LFM3 have their own input templates and the same plain-text
        // output parser. Inkling 2 has its own template too: it declares the
        // tools itself and reports a call with its own markers, so it does
        // not ride the Qwen renderer either.
        "dory" | "lfm3" | crate::models::inkling2::ARCH | crate::models::inkling2::LEGACY_ARCH => {
            Ok(false)
        }
        "aion_instruct" => Ok(false),
        // Nemotron-3 Nano is ChatML too, but it has its own renderer: the
        // CLI encodes the built-in ChatML text with `add_special: true` and
        // without the empty think block, so the qwen renderer would give
        // the server a different prompt than the CLI. See
        // `build_nemotron_chat_prompt`.
        "nemotron_h" | "nemotron_h_moe" => Ok(false),
        // `hy_v3` (Hy-MT3-30B-A3B) has no tool-call grammar and no vision
        // path; it is plain text. It reaches this function twice: once from
        // `build_prompt` and once from `OutputParser::new`, which parses the
        // generated text. Rejecting it here made every chat completion fail
        // *after* a successful generation, which looked like a prompt problem
        // and was not.
        "hy_v3" => Ok(false),
        "edgeinstant" | "qwen35" | "qwen35moe" | "qwen4exp" | "sensenova_loop" => Ok(true),
        // ACE-Music's language model is a Qwen3.5-2B text stack, and the
        // upstream's own prompt builder (`lm/contract.build_chat_prompt`)
        // emits plain ChatML: `<|im_start|>role\n…<|im_end|>\n` and an
        // assistant opener. It rides the Qwen3.5 renderer; `build_prompt`
        // refuses tools for it, because the model has no tool-call grammar.
        crate::models::ace_music::ARCH => Ok(true),
        // Llama-family archs go through the CLI prompt builder
        // (`llama::trunk::build_prompt_tokens`) and don't support tool
        // prompting. They are accepted here so `build_prompt` returns Ok
        // when no tools are present. `phi3` (Phi-3/Phi-4) joins this set:
        // its chat template is built by `llama::trunk::build_prompt_tokens`
        // and the trunk has no tool-call grammar. GLM-4 (THUDM) lives on the
        // llama trunk with its own `[gMASK]<sop><|user|>...<|assistant|>`
        // chat template and additionally does post-attention / post-FFN
        // RMSNorm (`attn_post_norm` / `ffn_post_norm`); last user turn only.
        "llama" | "nanbeige" | "exaone" | "k2-horizon" | "granite" | "phi3" | "glm4"
        | "mistral3" | "spark2_5" => Ok(false),
        _ => Err(format!(
            "Tool/chat template is unsupported for architecture {arch}"
        )),
    }
}

fn tag_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.chars().any(|c| matches!(c, '<' | '>' | '\n' | '\r')) {
        return Err("Tool and parameter names cannot contain tag delimiters or newlines".into());
    }
    Ok(())
}

fn validate_tools(tools: &[Tool], choice: &ToolChoice) -> Result<(), String> {
    crate::prompt::tool::validate_tools(tools, choice, tag_name)
}

fn validate_template_tokens(
    tokenizer: &BPETokenizer,
    ids: &[u32],
    count: usize,
) -> Result<(), String> {
    if ids.is_empty() {
        return Err("Chat template rendered an empty prompt".into());
    }
    if count > 0 {
        let marker = tokenizer
            .special_token_id("image_pad")
            .ok_or("Required token missing: <|image_pad|>")?;
        if ids.iter().filter(|&&id| id == marker).count() != count {
            return Err("Chat template must emit one image placeholder per attached image".into());
        }
    }
    Ok(())
}

pub fn build_prompt(
    source: &dyn TensorSource,
    tokenizer: &BPETokenizer,
    arch: &str,
    messages: &[Message],
    tools: &[Tool],
    choice: &ToolChoice,
    enable_thinking: Option<bool>,
    jinja: &crate::prompt::jinja::Options,
    // `jinja` resolved once at load time. Rendering through this instead of
    // re-resolving keeps a server request from recompiling the template.
    compiled_jinja: Option<&crate::prompt::jinja::JinjaChatTemplate>,
) -> Result<(Vec<u32>, Vec<Vec<u8>>), String> {
    let minicpmo = crate::models::minicpmo::matches(source);
    let enable_thinking = enable_thinking.or_else(|| minicpmo.then_some(false));
    if minicpmo && messages.iter().any(|m| !m.images.is_empty()) {
        use crate::models::minicpmo::prompt::{build_chat_prompt, Turn};
        let turns = messages.iter().map(|m| Turn {
            role: &m.role,
            text: &m.text,
            image_offsets: m
                .images
                .iter()
                .map(|image| image.text_offset.unwrap_or(0))
                .collect(),
            has_calls: !m.calls.is_empty() || m.call_id.is_some(),
        });
        let ids = build_chat_prompt(
            tokenizer,
            compiled_jinja,
            turns,
            !tools.is_empty(),
            enable_thinking,
        )?;
        let images = messages
            .iter()
            .flat_map(|m| m.images.iter().map(|image| image.bytes.clone()))
            .collect();
        return Ok((ids, images));
    }
    if let Some(model) = template_text::for_arch(arch) {
        if !model.supports_media() && messages.iter().any(|m| !m.images.is_empty()) {
            return Err(format!("Architecture {arch} does not support image input"));
        }
        if messages.is_empty() {
            return Err("No messages provided".into());
        }
        let template = compiled_jinja.ok_or("Text runtime requires a compiled chat template")?;
        let mut images = Vec::new();
        let turns = messages
            .iter()
            .map(|message| {
                let content = if message.images.is_empty() {
                    None
                } else {
                    if message.role != "user" {
                        return Err("Image attachments require a user turn".into());
                    }
                    let mut parts = Vec::new();
                    let mut offset = 0;
                    for image in &message.images {
                        let end = image.text_offset.unwrap_or(0);
                        let text = message
                            .text
                            .get(offset..end)
                            .ok_or("invalid image/text content ordering")?;
                        if !text.is_empty() {
                            parts.push(json!({"type":"text", "text":text}));
                        }
                        parts.push(json!({"type":"image"}));
                        images.push(image.bytes.clone());
                        offset = end;
                    }
                    if offset < message.text.len() {
                        parts.push(json!({"type":"text", "text": &message.text[offset..]}));
                    }
                    Some(Value::Array(parts))
                };
                Ok::<_, String>(TextTurn {
                    role: &message.role,
                    text: &message.text,
                    content,
                    calls: &message.calls,
                    call_id: message.call_id.as_deref(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ids =
            model.render_prompt(tokenizer, template, &turns, tools, choice, enable_thinking)?;
        return Ok((ids, images));
    }
    if arch == "aion_instruct" {
        validate_tools(tools, choice)?;
        if messages.is_empty() {
            return Err("No messages provided".into());
        }
        let mut turns = Vec::with_capacity(messages.len() + 1);
        for message in messages {
            if !message.images.is_empty() {
                return Err("Aion supports text input only".into());
            }
            let role = match message.role.as_str() {
                "developer" => "system",
                role @ ("system" | "user" | "assistant" | "tool") => role,
                other => return Err(format!("Unsupported message role: {other}")),
            };
            if (role == "tool") != message.call_id.is_some() {
                return Err("Only tool result messages must carry a call ID".into());
            }
            if role != "assistant" && !message.calls.is_empty() {
                return Err("Only assistant messages may contain tool calls".into());
            }
            let calls = message.calls.iter().map(|call| {
                tag_name(&call.name)?;
                if !call.arguments.is_object() {
                    return Err("Tool call arguments must be a JSON object".into());
                }
                Ok(json!({"type":"function","function":{"name":call.name,"arguments":call.arguments}}))
            }).collect::<Result<Vec<_>, String>>()?;
            turns.push(json!({"role":role,"content":message.text,"tool_calls":calls}));
        }
        if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) {
            let instruction = "You must call at least one of the provided tools.";
            if turns[0]["role"] == "system" {
                let content = turns[0]["content"].as_str().unwrap_or_default();
                turns[0]["content"] = json!(format!("{content}\n\n{instruction}"));
            } else {
                turns.insert(0, json!({"role":"system","content":instruction}));
            }
        }
        let tools: Vec<_> = tools
            .iter()
            .filter(|tool| match choice {
                ToolChoice::None => false,
                ToolChoice::Named(name) => &tool.name == name,
                _ => true,
            })
            .map(|tool| {
                let mut function = json!({"name":tool.name});
                if let Some(description) = &tool.description {
                    function["description"] = json!(description);
                }
                function["parameters"] = tool.parameters.clone();
                json!({"type":"function","function":function})
            })
            .collect();
        let owned;
        let template = if let Some(template) = compiled_jinja {
            template
        } else {
            owned = crate::models::aion::prompt::load_template(source, jinja)?;
            &owned
        };
        let text = template.render_context(&json!({
            "messages":turns, "tools":tools, "add_generation_prompt":true
        }))?;
        let ids = tokenizer.encode(
            &text,
            crate::core::tokenizer::EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        return Ok((ids, Vec::new()));
    }
    let unimerge = crate::models::unimerge::is_model(source);
    let model_jinja;
    let jinja = if arch == "lfm3" || unimerge {
        model_jinja = crate::prompt::jinja::Options {
            jinja: true,
            file: jinja.file.clone(),
        };
        &model_jinja
    } else {
        jinja
    };
    let last_user = messages.iter().rposition(|m| m.role == "user");
    if matches!(
        arch,
        "edgeinstant" | "qwen35" | "qwen35moe" | "qwen4exp" | "sensenova_loop"
    ) && messages
        .iter()
        .enumerate()
        .any(|(index, message)| !message.images.is_empty() && Some(index) != last_user)
    {
        return Err("Image input is supported only in the final user message".into());
    }
    let tool_history = || {
        messages
            .iter()
            .any(|m| !m.calls.is_empty() || m.role == "tool")
    };
    if arch == "mage_vl" || (unimerge && (!tools.is_empty() || tool_history())) {
        validate_tools(tools, choice)?;
        if messages.is_empty() {
            return Err("No messages provided".into());
        }
        let mut turns = Vec::new();
        let mut images = Vec::new();
        for m in messages {
            if !matches!(
                m.role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            ) {
                return Err(format!("Unsupported message role: {}", m.role));
            }
            if m.role != "assistant" && !m.calls.is_empty() {
                return Err("Only assistant messages may contain tool calls".into());
            }
            if m.role == "tool" && m.call_id.is_none() {
                return Err("Tool results need a call ID".into());
            }
            if m.role != "tool" && m.call_id.is_some() {
                return Err("Only tool results may contain a call ID".into());
            }
            for call in &m.calls {
                tag_name(&call.name)?;
                if !call.arguments.is_object() {
                    return Err("Tool call arguments must be a JSON object".into());
                }
            }
            if !m.images.is_empty() && m.role != "user" {
                return Err("Mage-VL images require a user turn".into());
            }
            let mut content = Vec::new();
            let mut offset = 0;
            for image in &m.images {
                let end = image.text_offset.unwrap_or(0);
                let text = m
                    .text
                    .get(offset..end)
                    .ok_or("invalid image/text content ordering")?;
                if !text.is_empty() {
                    content.push(json!({"type":"text","text":text}));
                }
                content.push(json!({"type":"image"}));
                images.push(image.bytes.clone());
                offset = end;
            }
            content.push(json!({"type":"text","text":&m.text[offset..]}));
            let calls: Vec<_> = m.calls.iter().map(|c| json!({"type":"function","function":{"name":c.name,"arguments":c.arguments}})).collect();
            turns.push(json!({"role":if m.role=="developer" {"system"} else {&m.role},"content":content,"tool_calls":calls}));
        }
        let instruction = match choice {
            ToolChoice::Auto => None,
            ToolChoice::None if tools.is_empty() => None,
            ToolChoice::None => Some("Do not call functions.".into()),
            ToolChoice::Required => Some("Call at least one of the provided functions.".into()),
            ToolChoice::Named(name) => Some(format!("Call only the function {name}.")),
        };
        if let Some(instruction) = instruction {
            if turns[0]["role"] == "system" {
                turns[0]["content"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"text","text":format!("\n{instruction}")}));
            } else {
                turns.insert(0, json!({"role":"system","content":instruction}));
            }
        }
        let tools: Vec<_> = tools
            .iter()
            .map(|t| {
                let mut function = json!({"name":t.name});
                if let Some(description) = &t.description {
                    function["description"] = json!(description);
                }
                function["parameters"] = t.parameters.clone();
                json!({"type":"function","function":function})
            })
            .collect();
        let owned;
        let template = if let Some(t) = compiled_jinja {
            t
        } else if unimerge {
            owned = jinja
                .resolve(&|k| source.metadata(k).cloned())?
                .ok_or("missing UniMerge chat template")?;
            &owned
        } else {
            owned = crate::prompt::jinja::template_from_source(&|k| source.metadata(k).cloned())
                .ok_or("missing Mage-VL chat template")??;
            &owned
        };
        if unimerge {
            let mut context =
                json!({"messages": turns, "tools": tools, "add_generation_prompt": true});
            if let Some(thinking) = enable_thinking {
                context["enable_thinking"] = json!(thinking);
            }
            let text = template.render_context(&context)?;
            let ids = tokenizer.encode(
                &text,
                crate::core::tokenizer::EncodeOptions {
                    add_special: false,
                    parse_special: true,
                },
            );
            validate_template_tokens(tokenizer, &ids, images.len())?;
            return Ok((ids, images));
        }
        return Ok((
            crate::models::mage_vl::prompt_tokens(
                tokenizer,
                template,
                &json!(turns),
                &json!(tools),
                enable_thinking.unwrap_or(true),
            )?,
            images,
        ));
    }
    if crate::models::inkling2::is_arch(arch) {
        use crate::models::inkling2::runtime::{load_template, render_prompt_with_tools};
        if messages.is_empty() {
            return Err("No messages provided".into());
        }
        // The official Inkling 2 template declares the tools itself and
        // renders an assistant tool call as
        // `<|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>`,
        // so the turns keep the protocol's shape and the template does the
        // rest.
        let mut turns = Vec::with_capacity(messages.len());
        for message in messages {
            if !message.images.is_empty() {
                return Err("Inkling 2 supports text input only".into());
            }
            let role = match message.role.as_str() {
                role @ ("user" | "assistant" | "system" | "tool") => role,
                "developer" => "system",
                role => return Err(format!("Unsupported Inkling 2 role: {role}")),
            };
            if role != "assistant" && !message.calls.is_empty() {
                return Err("Only assistant messages may contain tool calls".into());
            }
            if (role == "tool") != message.call_id.is_some() {
                return Err("Only tool result messages must carry a call ID".into());
            }
            let mut turn = json!({"role": role, "content": message.text});
            if !message.calls.is_empty() {
                let calls = message
                    .calls
                    .iter()
                    .map(|call| {
                        let arguments = call
                            .arguments
                            .as_object()
                            .ok_or("Tool call arguments must be a JSON object")?;
                        Ok(json!({
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": arguments},
                        }))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                turn["tool_calls"] = json!(calls);
            }
            if let Some(call_id) = &message.call_id {
                turn["tool_call_id"] = json!(call_id);
            }
            turns.push(turn);
        }
        // `tool_choice` is not part of the official template: `none` drops the
        // declarations, `required` asks for a call in a system turn, and a
        // named choice keeps only that tool.
        let mut declared: Vec<&Tool> = tools
            .iter()
            .filter(|tool| match choice {
                ToolChoice::None => false,
                ToolChoice::Named(name) => &tool.name == name,
                _ => true,
            })
            .collect();
        if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) {
            if declared.is_empty() {
                return Err("Required tool choice needs a tool definition".into());
            }
            let instruction = "You must call at least one of the provided tools.";
            let system = json!({"role": "system", "content": instruction});
            match turns.first().and_then(|turn| turn.get("role")) {
                Some(Value::String(role)) if role == "system" => {
                    let content = turns[0]["content"].as_str().unwrap_or_default();
                    turns[0]["content"] = json!(format!("{content}\n\n{instruction}"));
                }
                _ => turns.insert(0, system),
            }
        }
        let specs: Vec<Value> = declared
            .iter()
            .map(|tool| {
                let mut function = json!({"name": tool.name});
                if let Some(description) = &tool.description {
                    function["description"] = json!(description);
                }
                function["parameters"] = tool.parameters.clone();
                json!({"type": "function", "function": function})
            })
            .collect();
        let owned;
        let template = match compiled_jinja {
            Some(template) => template,
            None => {
                owned = load_template(source, jinja)?;
                &owned
            }
        };
        return Ok((
            render_prompt_with_tools(tokenizer, template, &turns, &specs, enable_thinking)?,
            Vec::new(),
        ));
    }

    if arch == "dory" {
        if messages.is_empty() {
            return Err("No messages provided".into());
        }
        if !tools.is_empty()
            || matches!(choice, ToolChoice::Required | ToolChoice::Named(_))
            || messages
                .iter()
                .any(|m| m.role == "tool" || !m.calls.is_empty() || m.call_id.is_some())
        {
            return Err("Function tools are unsupported for Dory text generation".into());
        }
        if messages.iter().any(|m| !m.images.is_empty()) {
            return Err("Image input is unsupported for Dory text generation".into());
        }
        let turns = messages
            .iter()
            .map(|m| {
                let role = match m.role.as_str() {
                    "developer" => "system",
                    role @ ("system" | "user" | "assistant") => role,
                    role => return Err(format!("Unsupported Dory chat role: {role}")),
                };
                Ok(crate::prompt::jinja::ChatMessage::text(role, &m.text))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ids = crate::models::dory::prompt::chat_tokens(
            source,
            tokenizer,
            &turns,
            enable_thinking,
            jinja,
            compiled_jinja,
        )?;
        return Ok((ids, Vec::new()));
    }
    let lfm3_jinja;
    let jinja = if arch == "lfm3" {
        if !tools.is_empty()
            || messages
                .iter()
                .any(|m| !m.images.is_empty() || !m.calls.is_empty())
        {
            return Err("LFM3 supports plain text conversations only".into());
        }
        lfm3_jinja = crate::prompt::jinja::Options {
            jinja: true,
            file: jinja.file.clone(),
        };
        &lfm3_jinja
    } else {
        jinja
    };
    let wall_brain = crate::models::wall_brain::is_model(source);
    if wall_brain && (!tools.is_empty() || tool_history()) {
        return Err("Wall-Brain tool calls are unsupported".into());
    }
    // The vision runtime expands one image marker per attachment after resize.
    // Conversations with tool history still need the tool-aware renderer.
    let has_images = messages.iter().any(|m| !m.images.is_empty());
    let template_handles_images = matches!(
        arch,
        crate::models::edgeinstant::ARCH | crate::models::sensenova_loop::ARCH
    ) || unimerge
        || wall_brain
        || (crate::models::sophon_realtime::is_thinker(source) && !tool_history());
    if tools.is_empty() && (!has_images || template_handles_images) {
        let attached_images: Vec<Vec<u8>> = messages
            .iter()
            .flat_map(|m| m.images.iter().map(|i| i.bytes.clone()))
            .collect();
        let messages: Vec<crate::prompt::jinja::ChatMessage> = messages
            .iter()
            .map(|m| {
                let content = if m.images.is_empty() {
                    serde_json::Value::String(m.text.clone())
                } else {
                    let mut parts = Vec::new();
                    let mut offset = 0;
                    for image in &m.images {
                        let end = image.text_offset.unwrap_or(0);
                        let text = m
                            .text
                            .get(offset..end)
                            .ok_or("invalid image/text content ordering")?;
                        if !text.is_empty() {
                            parts.push(json!({"type":"text", "text":text}));
                        }
                        parts.push(json!({"type":"image"}));
                        offset = end;
                    }
                    if offset < m.text.len() {
                        parts.push(json!({"type":"text", "text":&m.text[offset..]}));
                    }
                    Value::Array(parts)
                };
                Ok(crate::prompt::jinja::ChatMessage {
                    role: m.role.clone(),
                    content,
                })
            })
            .collect::<Result<_, String>>()?;
        let ids = crate::prompt::jinja::conversation_tokens_with(
            tokenizer,
            compiled_jinja,
            &messages,
            true,
            enable_thinking,
        )?;
        // Return the cached result before resolving anything. `Option::or`
        // takes its argument by value, so folding the fallback into it ran
        // the compile on every request even on a cache hit -- defeating the
        // cache -- and made a `--chat-template-file` request fail after
        // startup if the file was removed.
        let ids = if ids.is_some() {
            ids
        } else {
            crate::prompt::jinja::conversation_tokens(
                tokenizer,
                jinja,
                &|k| source.metadata(k).cloned(),
                &messages,
                true,
                enable_thinking,
            )?
        };
        if let Some(ids) = ids {
            validate_template_tokens(tokenizer, &ids, attached_images.len())?;
            return Ok((ids, attached_images));
        }
    }

    if arch == "lfm3" {
        return Err("LFM3 requires its GGUF chat template or --chat-template-file".into());
    }
    // Spark 2.5 uses a custom chat template (`<|Bot|>`, `<|User|>`, `<|System|>`)
    // that is neither ChatML nor llama-style. Use the GGUF's Jinja template via
    // `single_turn_text` when available, falling back to the hand-transcribed
    // format that matches `run_inference` in the Spark trunk.
    if arch == "spark2_5" {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for Spark 2.5 text generation".into());
        }
        if messages.iter().any(|m| !m.images.is_empty()) {
            return Err("Image input is unsupported for Spark 2.5 text generation".into());
        }
        let user_text = messages
            .iter()
            .find(|m| m.role == "user")
            .map(|m| m.text.as_str())
            .unwrap_or("");
        // The Spark template reads the tri-state itself; the hand-written
        // fallback below has no "undefined" branch, so it keeps the
        // historical direct-answer default.
        let thinking = enable_thinking.unwrap_or(false);
        let sos = "<｜start▁of▁sentence｜>";
        let eos = "<｜end▁of▁sentence｜>";
        let rendered = crate::prompt::jinja::single_turn_text(
            jinja,
            &|k| source.metadata(k).cloned(),
            sos,
            eos,
            user_text,
            enable_thinking,
        )?
        .unwrap_or_else(|| {
            let bot_suffix = if thinking { "<think>" } else { "</think>" };
            format!(
                "{sos}<|System|>\nyou are a helpful assistant.{eos}\
                 {sos}<|User|>{user_text}{eos}\
                 {sos}<|Bot|>{bot_suffix}"
            )
        });
        let ids = tokenizer.encode(
            &rendered,
            crate::core::tokenizer::EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        return Ok((ids, Vec::new()));
    }
    let qwen35 = is_qwen35(arch)?;
    // ACE-Music rides the Qwen3.5 renderer, but its turns are the upstream's
    // own: `contract.build_chat_prompt` inserts the system prompt rstripped
    // and the user prompt verbatim, so the whitespace of the user turn has
    // to survive.
    let ace_music = arch == crate::models::ace_music::ARCH;
    // LFM2 / LFM2.5 have their own `role\n{content}\n` template. Rendering
    // them with qwen ChatML happens to work (the model copes) but diverges
    // from the CLI and from the official Jinja template — and it is the
    // reason lfm2moe answers carried a stray `<think>` opener. Route them to
    // the LFM2 builder, which is also what the CLI uses.
    if matches!(arch, "lfm2moe" | "lfm2") {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for LFM2 architectures".into());
        }
        let lfm_messages: Vec<crate::prompt::Lfm2Message<'_>> = messages
            .iter()
            .filter(|m| matches!(m.role.as_str(), "system" | "user" | "assistant"))
            .map(|m| crate::prompt::Lfm2Message {
                role: m.role.as_str(),
                content: m.text.as_str(),
            })
            .collect();
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
        // LFM2 / LFM2.5 reasoning is opt-in via the prompt tail. Default
        // is to leave the reasoning block on (matches the CLI flag and
        // the upstream Jinja default for thinking-tuned variants);
        // `enable_thinking = false` injects `\n\n` so the model skips
        // straight to the answer.
        let thinking = enable_thinking.unwrap_or(true);
        let ids = crate::prompt::build_lfm2_chat_prompt_with_thinking(
            &tokenizer,
            &lfm_messages,
            thinking,
        )?;
        let images: Vec<Vec<u8>> = messages
            .iter()
            .flat_map(|m| m.images.iter().map(|i| i.bytes.clone()))
            .collect();
        return Ok((ids, images));
    }
    if arch == "qwen3vl" && !tools.is_empty() {
        return Err("Function tools are unsupported for Qwen3VL text generation".into());
    }
    // Falcon-H1 speaks Qwen-flavoured ChatML (`{role}`), so it
    // shares the Qwen-family multi-turn renderer below — but it has no
    // tool-call grammar and no vision path, so refuse tools here rather
    // than silently rendering a tool prompt the model ignores.
    if arch == "falcon-h1" {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for Falcon-H1 text generation".into());
        }
        if messages.iter().any(|m| !m.images.is_empty()) {
            return Err("Image input is unsupported for Falcon-H1 text generation".into());
        }
    }
    // ACE-Music writes a song's plan, score and music tokens; it has no
    // tool-call grammar, and a tools preamble would be a prompt it was never
    // trained on. Refuse it rather than render a prompt the model ignores.
    if arch == crate::models::ace_music::ARCH {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for ACE-Music text generation".into());
        }
        if messages.iter().any(|m| !m.images.is_empty()) {
            return Err("Image input is unsupported for ACE-Music text generation".into());
        }
    }
    let llama_family = matches!(
        arch,
        "llama" | "nanbeige" | "exaone" | "k2-horizon" | "granite" | "phi3" | "glm4" | "mistral3"
    );
    // Nemotron-3 Nano (4B and the 30B-A3B MoE) is ChatML, but it has to be
    // rendered the way the CLI renders it: the CLI encodes the built-in
    // ChatML text with `add_special: true` (so the prompt carries the BOS
    // the GGUF's pre-tokenizer asks for) and without the empty think block
    // the qwen builder appends. Routing it through `build_qwen_chat_prompt`
    // gave the server a different prompt than the CLI -- 19 tokens against
    // 15 for the same message -- and therefore a different answer.
    let nemotron_family = matches!(arch, "nemotron_h" | "nemotron_h_moe");
    if nemotron_family {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for the Nemotron-3 Nano family".into());
        }
        if messages.iter().any(|message| !message.images.is_empty()) {
            return Err("Image input is unsupported for the Nemotron-3 Nano family".into());
        }
        let last_user = messages
            .iter()
            .rposition(|m| m.role == "user")
            .ok_or_else(|| "Nemotron chat needs a user message".to_string())?;
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
        let turns: Vec<(&str, &str)> = messages
            .iter()
            .filter(|m| {
                matches!(
                    m.role.as_str(),
                    "system" | "developer" | "user" | "assistant"
                )
            })
            .map(|m| (m.role.as_str(), m.text.as_str()))
            .collect();
        let ids = crate::prompt::build_nemotron_chat_prompt(&tokenizer, &turns)?;
        let images = messages[last_user]
            .images
            .iter()
            .map(|i| i.bytes.clone())
            .collect();
        return Ok((ids, images));
    }
    if llama_family {
        if !tools.is_empty() {
            return Err("Function tools are unsupported for llama-family architectures".into());
        }
        // Llama-family templates CAN express history (nanbeige ChatML,
        // granite start_of_role, plain llama `{role}\n{content}\n`). Render
        // the whole conversation instead of only the last user turn — the old
        // behaviour dropped system/assistant/earlier-user turns, so the model
        // forgot everything it had been told. k2-horizon's control tokens have
        // no multi-turn shape and the builder rejects it explicitly.
        let last_user = messages
            .iter()
            .rposition(|m| m.role == "user")
            .ok_or_else(|| "Llama-family chat needs a user message".to_string())?;
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
        let turns: Vec<(&str, &str)> = messages
            .iter()
            .filter(|m| {
                matches!(
                    m.role.as_str(),
                    "system" | "developer" | "user" | "assistant"
                )
            })
            .map(|m| (m.role.as_str(), m.text.as_str()))
            .collect();
        // Llama-family templates bake the `THINK_MARK` opener into the
        // assistant turn by default (matches the CLI sentinel). Reasoning
        // models such as k2-horizon accept `enable_thinking = false`
        // to suppress the reasoning block in the prompt tail; for plain
        // llama / nanbeige / granite / glm4 the flag is ignored.
        let thinking = enable_thinking.unwrap_or(false);
        let ids = crate::models::llama::trunk::build_prompt_tokens_from_turns(
            source, &tokenizer, &turns, thinking,
        )?;
        let images = messages[last_user]
            .images
            .iter()
            .map(|i| i.bytes.clone())
            .collect();
        return Ok((ids, images));
    }
    validate_tools(tools, choice)?;
    if messages.is_empty() {
        return Err("No messages provided".into());
    }
    // Collect the attached images up front: the `turns` flattening below keeps
    // only (role, text), and the local `messages` binding is later shadowed by
    // the `QwenMessage` view. Dropping them here would silently degrade an
    // image request to text-only.
    let attached_images: Vec<Vec<u8>> = messages
        .iter()
        .flat_map(|m| m.images.iter().map(|i| i.bytes.clone()))
        .collect();
    if qwen35 && last_user.is_none() {
        return Err("Qwen35 needs a user query in messages".into());
    }
    let mut turns: Vec<(String, String)> = Vec::new();
    let merged_instructions = if tools.is_empty() {
        0
    } else {
        messages
            .iter()
            .take_while(|message| matches!(message.role.as_str(), "system" | "developer"))
            .count()
    };
    if !tools.is_empty() {
        let leading_instructions = messages[..merged_instructions]
            .iter()
            .map(|message| {
                if qwen35 {
                    message.text.trim()
                } else {
                    message.text.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut instruction = if qwen35 { QWEN35_TOOLS } else { QWEN3_TOOLS }.to_owned();
        for tool in tools {
            let mut function = json!({"name":tool.name,"parameters":tool.parameters});
            if let Some(description) = &tool.description {
                function["description"] = Value::String(description.clone());
            }
            instruction.push('\n');
            instruction.push_str(&json!({"type":"function","function":function}).to_string());
        }
        instruction.push_str(if qwen35 { QWEN35_CALL } else { QWEN3_CALL });
        match choice {
            ToolChoice::Auto => {}
            ToolChoice::None => {
                instruction.push_str("\n\nDo not call any functions. Answer with ordinary text.")
            }
            ToolChoice::Required => {
                instruction.push_str("\n\nYou must call at least one of the provided functions.")
            }
            ToolChoice::Named(name) => instruction.push_str(&format!(
                "\n\nYou must call the function {} and no other function.",
                Value::String(name.clone())
            )),
        }
        if !leading_instructions.is_empty() {
            if qwen35 {
                instruction.push_str("\n\n");
                instruction.push_str(&leading_instructions);
            } else {
                instruction = format!("{leading_instructions}\n\n{instruction}");
            }
        }
        turns.push(("system".into(), instruction));
    }
    let mut i = 0;
    while i < messages.len() {
        let message = &messages[i];
        if message.role != "assistant" && !message.calls.is_empty() {
            return Err("Only assistant messages may contain tool calls".into());
        }
        if message.role != "tool" && message.call_id.is_some() {
            return Err("Only tool results may contain a call ID".into());
        }
        match message.role.as_str() {
            "system" | "developer" => {
                if i < merged_instructions {
                    i += 1;
                    continue;
                }
                if qwen35 && message.role == "system" && i != 0 {
                    return Err("Qwen35 system message must be at the beginning".into());
                }
                turns.push((
                    "system".into(),
                    if ace_music {
                        // The upstream's `build_chat_prompt` rstrips its
                        // system prompt (`SYSTEM_PROMPT.rstrip()`) and keeps
                        // the leading whitespace it has.
                        message.text.trim_end().into()
                    } else if qwen35 {
                        message.text.trim().into()
                    } else {
                        message.text.clone()
                    },
                ));
            }
            "user" => turns.push((
                "user".into(),
                if ace_music {
                    // Verbatim: the upstream inserts the user prompt into
                    // `user\n{user_prompt}\n` without touching it, and its
                    // prepared prompt ends with a newline. Trimming it here
                    // dropped that newline and made the HTTP entry's prompt
                    // one token shorter than the reference's (42 against 43).
                    message.text.clone()
                } else if qwen35 {
                    message.text.trim().into()
                } else {
                    message.text.clone()
                },
            )),
            "assistant" => {
                let text = if qwen35 {
                    message.text.trim()
                } else {
                    message.text.as_str()
                };
                let (reasoning, content) =
                    if let Some((before, after)) = text.split_once("</think>") {
                        (
                            before.rsplit_once("<think>").map_or(before, |(_, v)| v),
                            after.trim_start_matches('\n'),
                        )
                    } else {
                        ("", text)
                    };
                let reasoning = if qwen35 {
                    reasoning.trim()
                } else {
                    reasoning.trim_matches('\n')
                };
                let current = last_user.is_some_and(|last| i > last);
                let mut content =
                    if current && (qwen35 || i + 1 == messages.len() || !reasoning.is_empty()) {
                        format!(
                            "<think>\n{reasoning}\n</think>\n\n{}",
                            content.trim_start_matches('\n')
                        )
                    } else {
                        content.to_owned()
                    };
                for (call_index, call) in message.calls.iter().enumerate() {
                    tag_name(&call.name)?;
                    let arguments = call
                        .arguments
                        .as_object()
                        .ok_or("Tool call arguments must be a JSON object")?;
                    if call_index > 0 {
                        content.push('\n');
                    } else if !content.is_empty() {
                        content.push_str(if qwen35 { "\n\n" } else { "\n" });
                    }
                    if qwen35 {
                        content.push_str(&format!("<tool_call>\n<function={}>\n", call.name));
                        for (name, value) in arguments {
                            tag_name(name)?;
                            let value = match value {
                                Value::String(value) => {
                                    if [
                                        OPEN,
                                        CLOSE,
                                        "</parameter>",
                                        "<parameter=",
                                        "<function=",
                                        "</function>",
                                    ]
                                    .iter()
                                    .any(|tag| value.contains(tag))
                                    {
                                        return Err("Qwen35 string argument contains a reserved tool delimiter".into());
                                    }
                                    value.clone()
                                }
                                Value::Bool(true) => "True".into(),
                                Value::Bool(false) => "False".into(),
                                Value::Null => "None".into(),
                                _ => value.to_string().replace('<', "\\u003c"),
                            };
                            content
                                .push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
                        }
                        content.push_str("</function>\n</tool_call>");
                    } else {
                        content.push_str(&format!(
                            "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                            Value::String(call.name.clone()),
                            call.arguments,
                        ));
                    }
                }
                turns.push(("assistant".into(), content));
            }
            "tool" => {
                let mut responses = String::new();
                while i < messages.len() && messages[i].role == "tool" {
                    let result = &messages[i];
                    if result.call_id.is_none() || !result.calls.is_empty() {
                        return Err("Tool results need a call ID and cannot contain calls".into());
                    }
                    if !responses.is_empty() {
                        responses.push('\n');
                    }
                    responses.push_str("<tool_response>\n");
                    responses.push_str(if qwen35 {
                        result.text.trim()
                    } else {
                        &result.text
                    });
                    responses.push_str("\n</tool_response>");
                    i += 1;
                }
                turns.push(("user".into(), responses));
                continue;
            }
            _ => return Err(format!("Unexpected message role: {}", message.role)),
        }
        i += 1;
    }
    let messages: Vec<QwenMessage<'_>> = turns
        .iter()
        .map(|(role, content)| QwenMessage { role, content })
        .collect();
    // WeVisOne has think tokens, but its trained assistant prefix contains none.
    // The forced value wins over an explicit `enable_thinking: false`: the
    // model has no thinking mechanism at all, so "off" is what it always
    // does, and honouring the flag would insert the empty think block into a
    // prompt the model was never trained on. The client's explicit request is
    // still reported rather than dropped in silence.
    let wevisone = crate::models::qwen3::is_wevisone(source);
    if wevisone && enable_thinking == Some(false) {
        log::warn!(
            "enable_thinking=false is ignored for WeVisOne: its chat template has no thinking mode"
        );
    }
    // ACE-Music's upstream prompt is built by `contract.build_chat_prompt`,
    // which serializes **without** the tokenizer's default completed empty
    // think block -- its docstring says so: the stage protocol starts the
    // assistant turn on `<think>`, so an injected empty block would be a
    // prompt the model was never trained on. `thinking = true` is what omits
    // the block in the Qwen renderer.
    let thinking = enable_thinking.unwrap_or(false) || wevisone || ace_music;
    let ids = build_qwen_chat_prompt(tokenizer, &messages, thinking)?;
    Ok((ids, attached_images))
}

pub struct OutputParser {
    plain_text: bool,
    /// The tool calls arrive structured (from the model's own markers) instead
    /// of being scanned out of the text.
    structured_calls: bool,
    open: &'static str,
    close: &'static str,
    markers: &'static [&'static str],
    model_parser: Option<Box<dyn ToolOutputParser>>,
    qwen35: bool,
    tools: HashMap<String, Value>,
    choice: ToolChoice,
    pending: String,
    in_call: bool,
    scan: usize,
    quoted: bool,
    escaped: bool,
    text: String,
    post_call_whitespace: String,
    calls: Vec<ToolCall>,
    error: Option<String>,
    finished: bool,
}

impl OutputParser {
    pub fn new(arch: &str, tools: &[Tool], choice: &ToolChoice) -> Self {
        let ocr = arch == crate::models::unlimited_ocr::MODEL_TYPE;
        let model = template_text::for_arch(arch);
        // Inkling 2 spells a tool call out with its own markers, so the
        // runtime reports the call instead of the text carrying it: nothing
        // has to be scanned out of the stream.
        let structured_calls = crate::models::inkling2::is_arch(arch);
        let (open, close, markers) = if arch == "aion_instruct" {
            (AION_OPEN, AION_CLOSE, AION_MARKERS)
        } else {
            (OPEN, CLOSE, MARKERS)
        };
        let arch_kind = if ocr || model.is_some() {
            Ok(false)
        } else {
            is_qwen35(arch)
        };
        let parser = match model {
            Some(model) => model.tool_parser(tools, choice).map(Some),
            None => arch_kind.clone().and_then(|_| {
                validate_tools(tools, choice)?;
                if ocr
                    && (!tools.is_empty() || !matches!(choice, ToolChoice::Auto | ToolChoice::None))
                {
                    return Err("Unlimited-OCR does not support tools".into());
                }
                Ok(None)
            }),
        };
        let (model_parser, error) = match parser {
            Ok(parser) => (parser, None),
            Err(error) => (None, Some(error)),
        };
        Self {
            plain_text: ocr,
            structured_calls,
            open,
            close,
            markers,
            model_parser,
            qwen35: arch_kind.unwrap_or(false),
            tools: tools
                .iter()
                .map(|t| (t.name.clone(), t.parameters.clone()))
                .collect(),
            choice: choice.clone(),
            pending: String::new(),
            in_call: false,
            scan: 0,
            quoted: false,
            escaped: false,
            text: String::new(),
            post_call_whitespace: String::new(),
            calls: vec![],
            error,
            finished: false,
        }
    }

    /// A tool call the model asked for, reported by the runtime.
    pub fn push_tool_call(&mut self, name: &str, arguments: &Value) -> Result<Vec<Delta>, String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.finished {
            return Err("Output parser already finished".into());
        }
        if self.tools.is_empty() || matches!(self.choice, ToolChoice::None) {
            return Err("Model generated a tool call while tools are disabled".into());
        }
        let schema = self
            .tools
            .get(name)
            .ok_or_else(|| format!("Unknown tool function: {name}"))?;
        let arguments = arguments
            .as_object()
            .ok_or("Tool call arguments must be a JSON object")?;
        validate_arguments(arguments, schema)?;
        if let ToolChoice::Named(wanted) = &self.choice {
            if wanted != name {
                return Err(format!(
                    "Named tool choice must produce only calls to {wanted}"
                ));
            }
        }
        Ok(self.emit_call(name.to_owned(), arguments.clone()))
    }

    fn emit_call(&mut self, name: String, arguments: Map<String, Value>) -> Vec<Delta> {
        let index = self.calls.len();
        let id = format!("call_{}", next_call_id());
        let deltas = vec![
            Delta::ToolStart {
                index,
                id: id.clone(),
                name: name.clone(),
            },
            Delta::ToolArguments {
                index,
                fragment: Value::Object(arguments.clone()).to_string(),
            },
            Delta::ToolEnd { index },
        ];
        self.calls.push(ToolCall {
            id,
            name,
            arguments: Value::Object(arguments),
        });
        self.post_call_whitespace.clear();
        deltas
    }

    pub fn push(&mut self, text: &str) -> Result<Vec<Delta>, String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.finished {
            return Err("Output parser already finished".into());
        }
        if self.plain_text || self.structured_calls {
            // The tool call never travels through the text: the runtime
            // reports it through `push_tool_call`.
            let mut deltas = Vec::new();
            self.emit_text(text.to_owned(), &mut deltas)?;
            return Ok(deltas);
        }
        let result = if self.model_parser.is_some() {
            self.push_model_text(text)
        } else {
            self.pending.push_str(text);
            self.drain()
        };
        if let Err(error) = &result {
            self.error = Some(error.clone());
        }
        result
    }

    fn push_model_text(&mut self, text: &str) -> Result<Vec<Delta>, String> {
        let parser = self.model_parser.as_mut().expect("model parser selected");
        let tools_enabled = !matches!(self.choice, ToolChoice::None);
        let mut deltas = Vec::new();
        for output in parser.push(text, &self.tools, tools_enabled)? {
            match output {
                ToolOutput::Text(text) => self.emit_text(text, &mut deltas)?,
                ToolOutput::Call { name, arguments } => {
                    deltas.extend(self.push_tool_call(&name, &arguments)?);
                }
            }
        }
        Ok(deltas)
    }

    pub fn finish(&mut self) -> Result<Vec<Delta>, String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.finished {
            return Ok(vec![]);
        }
        let result = (|| {
            let mut deltas = Vec::new();
            if let Some(parser) = &mut self.model_parser {
                let tail = parser.finish()?;
                self.emit_text(tail, &mut deltas)?;
            } else if !self.plain_text && !self.structured_calls {
                deltas = self.drain()?;
                if self.in_call
                    || (self.pending.len() > 1
                        && self
                            .markers
                            .iter()
                            .any(|tag| tag.starts_with(self.pending.as_str())))
                {
                    return Err("truncated tool call or delimiter at end of generation".into());
                }
                let tail = std::mem::take(&mut self.pending);
                self.emit_text(tail, &mut deltas)?;
            }
            match &self.choice {
                ToolChoice::Required if self.calls.is_empty() => {
                    return Err("Required tool choice produced no tool call".into())
                }
                ToolChoice::Named(name)
                    if self.calls.is_empty()
                        || self.calls.iter().any(|call| &call.name != name) =>
                {
                    return Err(format!(
                        "Named tool choice must produce only calls to {name}"
                    ))
                }
                _ => {}
            }
            self.finished = true;
            Ok(deltas)
        })();
        if let Err(error) = &result {
            self.error = Some(error.clone());
        }
        result
    }

    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    pub(super) fn answer_prefix(&self) -> Option<&'static str> {
        self.model_parser.as_ref()?.answer_prefix()
    }

    fn emit_text(&mut self, text: String, deltas: &mut Vec<Delta>) -> Result<(), String> {
        if !self.calls.is_empty() && text.trim().is_empty() {
            self.post_call_whitespace.push_str(&text);
            return Ok(());
        }
        if !self.calls.is_empty() && !text.trim().is_empty() {
            return Err("Generated non-whitespace text after a tool call".into());
        }
        if !text.is_empty() {
            let text = format!("{}{text}", std::mem::take(&mut self.post_call_whitespace));
            self.text.push_str(&text);
            deltas.push(Delta::Text(text));
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<Vec<Delta>, String> {
        let mut deltas = vec![];
        loop {
            if self.in_call {
                if let Some(end) = self.call_close() {
                    if end > MAX_CALL_BYTES {
                        return Err("Tool call exceeds the 1 MiB parse limit".into());
                    }
                    let (name, arguments) = self.parse_call(&self.pending[..end])?;
                    deltas.extend(self.emit_call(name, arguments));
                    self.pending.drain(..end + self.close.len());
                    self.in_call = false;
                    self.scan = 0;
                    self.quoted = false;
                    self.escaped = false;
                    continue;
                }
                if self.pending.len() > MAX_CALL_BYTES {
                    return Err("Tool call exceeds the 1 MiB parse limit".into());
                }
                break;
            }
            let marker = self
                .markers
                .iter()
                .filter_map(|tag| self.pending.find(tag).map(|i| (i, *tag)))
                .min_by_key(|(i, _)| *i);
            if let Some((position, _)) = marker {
                if position > 0 {
                    let text = self.pending.drain(..position).collect();
                    self.emit_text(text, &mut deltas)?;
                }
                if self.pending.starts_with(self.open) {
                    if self.tools.is_empty() || matches!(self.choice, ToolChoice::None) {
                        return Err("Model generated a tool call while tools are disabled".into());
                    }
                    self.pending.drain(..self.open.len());
                    self.post_call_whitespace.clear();
                    self.in_call = true;
                    continue;
                }
                if self.open.starts_with(self.pending.as_str()) {
                    break;
                }
                return Err("Malformed or unexpected tool delimiter outside a tool call".into());
            }
            let hold = (1..=self.pending.len().min(self.open.len()))
                .rev()
                .find(|&n| {
                    let start = self.pending.len() - n;
                    self.pending.is_char_boundary(start)
                        && self
                            .markers
                            .iter()
                            .any(|tag| tag.starts_with(&self.pending[start..]))
                })
                .unwrap_or(0);
            let text = self.pending.drain(..self.pending.len() - hold).collect();
            self.emit_text(text, &mut deltas)?;
            break;
        }
        Ok(deltas)
    }

    // Keep quote state and scan position across chunks: a closing-tag literal
    // inside a Qwen3 JSON string is data, and each byte is scanned only once.
    fn call_close(&mut self) -> Option<usize> {
        let bytes = self.pending.as_bytes();
        while self.scan < bytes.len() {
            let i = self.scan;
            if self.quoted {
                if self.escaped {
                    self.escaped = false;
                } else if bytes[i] == b'\\' {
                    self.escaped = true;
                } else if bytes[i] == b'"' {
                    self.quoted = false;
                }
            } else if !self.qwen35 && bytes[i] == b'"' {
                self.quoted = true;
            } else if bytes[i] == b'<' {
                let suffix = &bytes[i..];
                if suffix.starts_with(self.close.as_bytes()) {
                    return Some(i);
                }
                if self.close.as_bytes().starts_with(suffix) {
                    return None;
                }
            }
            self.scan += 1;
        }
        None
    }

    fn parse_call(&self, body: &str) -> Result<(String, Map<String, Value>), String> {
        let (name, arguments) = if self.qwen35 {
            let body = body
                .trim()
                .strip_prefix("<function=")
                .ok_or("Qwen35 tool call must contain a function tag")?;
            let (name, parameters) = body.split_once('>').ok_or("Malformed function tag")?;
            let parameters = parameters
                .strip_suffix("</function>")
                .ok_or("Missing closing function tag")?;
            let schema = self
                .tools
                .get(name)
                .ok_or_else(|| format!("Unknown tool function: {name}"))?;
            let properties = schema.get("properties").and_then(Value::as_object);
            let mut rest = parameters.trim();
            let mut arguments = Map::new();
            while !rest.is_empty() {
                rest = rest
                    .strip_prefix("<parameter=")
                    .ok_or("Malformed parameter tag")?;
                let (key, after) = rest.split_once('>').ok_or("Malformed parameter name")?;
                let field = properties
                    .and_then(|fields| fields.get(key))
                    .ok_or_else(|| format!("Unknown tool parameter: {key}"))?;
                if arguments.contains_key(key) {
                    return Err(format!("Duplicate tool parameter: {key}"));
                }
                let (raw, after) = after
                    .split_once("</parameter>")
                    .ok_or("Missing closing parameter tag")?;
                // Remove only the template framing, not the string's whitespace.
                let raw = raw.strip_prefix('\n').unwrap_or(raw);
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                let value = parameter_value(raw, field)?;
                arguments.insert(key.into(), value);
                rest = after.trim();
            }
            (name.to_owned(), arguments)
        } else {
            let value: Value = serde_json::from_str(body)
                .map_err(|error| format!("Malformed tool JSON: {error}"))?;
            let call = value.as_object().ok_or("Tool call must be a JSON object")?;
            if call.len() != 2 {
                return Err("Tool call must contain only name and arguments".into());
            }
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .ok_or("Tool call is missing its function name")?;
            let arguments = call
                .get("arguments")
                .and_then(Value::as_object)
                .ok_or("Tool call arguments must be a JSON object")?;
            (name.to_owned(), arguments.clone())
        };
        let schema = self
            .tools
            .get(&name)
            .ok_or_else(|| format!("Unknown tool function: {name}"))?;
        validate_arguments(&arguments, schema)?;
        Ok((name, arguments))
    }
}

fn next_call_id() -> String {
    // stdlib uniqueness across requests without introducing another dependency.
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{t:x}_{n:x}")
}

fn matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn valid_type(value: &Value, schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) => matches_type(value, kind),
        Some(Value::Array(kinds)) => kinds
            .iter()
            .filter_map(Value::as_str)
            .any(|kind| matches_type(value, kind)),
        None => true,
        _ => false,
    }
}

fn parameter_value(raw: &str, schema: &Value) -> Result<Value, String> {
    if schema.get("type").is_none() || schema.get("type").and_then(Value::as_str) == Some("string")
    {
        return Ok(Value::String(raw.into()));
    }
    let json = match raw.trim() {
        "True" => "true",
        "False" => "false",
        "None" => "null",
        value => value,
    };
    if let Ok(value) = serde_json::from_str::<Value>(json) {
        if valid_type(&value, schema) {
            return Ok(value);
        }
    }
    let string = Value::String(raw.into());
    if valid_type(&string, schema) {
        return Ok(string);
    }
    Err(format!(
        "Tool parameter value does not match declared type {}",
        schema.get("type").unwrap_or(&Value::Null)
    ))
}

fn validate_arguments(arguments: &Map<String, Value>, schema: &Value) -> Result<(), String> {
    let properties = schema.get("properties").and_then(Value::as_object);
    for (name, value) in arguments {
        let field = properties
            .and_then(|fields| fields.get(name))
            .ok_or_else(|| format!("Unknown tool parameter: {name}"))?;
        if !valid_type(value, field) {
            return Err(format!(
                "Tool parameter {name} does not match its declared type"
            ));
        }
    }
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            if !arguments.contains_key(name) {
                return Err(format!("Missing required tool parameter: {name}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MetaValue, MetaValueType};
    use std::collections::HashMap;

    fn tools() -> Vec<Tool> {
        vec![Tool {
            name: "lookup".into(),
            description: Some("Find a city".into()),
            parameters: json!({"type":"object","properties":{"city":{"type":"string"},"count":{"type":"integer"},"ratio":{"type":"number"},"ok":{"type":"boolean"},"filter":{"type":"object"},"items":{"type":"array"},"empty":{"type":"null"}},"required":["city"]}),
        }]
    }

    /// A minimal BPE tokenizer: one token per character, plus the two think
    /// markers so a prompt can be inspected for them.
    fn thinking_tokenizer() -> crate::BPETokenizer {
        let tokens = vec!["u", "s", "e", "r", "Ċ", "H", "i", "<think>", "</think>"];
        let types = vec![1u32, 1, 1, 1, 1, 1, 1, 3, 4];
        let metadata: HashMap<String, MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetaValue::Array(
                    MetaValueType::String,
                    tokens
                        .into_iter()
                        .map(|value| MetaValue::String(value.into()))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::Array(
                    MetaValueType::Uint32,
                    types.into_iter().map(MetaValue::Uint32).collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".into(),
                MetaValue::Array(MetaValueType::String, vec![]),
            ),
        ]);
        crate::BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned()).unwrap()
    }

    struct MetadataOnly(HashMap<String, MetaValue>);

    impl crate::core::tensor::TensorSource for MetadataOnly {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.0.get(key)
        }
        fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
            panic!("the prompt builder must not touch tensors")
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            panic!("the prompt builder must not touch tensors")
        }
    }

    /// The shipped thinking models branch on
    /// `enable_thinking is defined and enable_thinking is false`: an
    /// *undefined* value keeps the reasoning block, an explicit `false`
    /// injects the empty one.
    fn thinking_template() -> crate::prompt::jinja::JinjaChatTemplate {
        crate::prompt::jinja::JinjaChatTemplate::compile(
            "{% for m in messages %}{{ m.role }}\n{{ m.content }}\n{% endfor %}\
             {% if add_generation_prompt %}assistant\n{% endif %}\
             {%- if enable_thinking is defined and enable_thinking is false %}\
            <think>\n\n</think>\n\n{% endif %}",
            "test",
        )
        .unwrap()
    }

    fn qwen35_source(name: &str) -> MetadataOnly {
        MetadataOnly(HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen35".into()),
            ),
            ("general.name".into(), MetaValue::String(name.into())),
        ]))
    }

    #[test]
    fn unimerge_requires_a_template_to_preserve_the_thinking_default() {
        use crate::app::cli::CliOptions;
        let mut source = qwen35_source("UniMerge-Qwen3.5-4B-General-10in1");
        let mut options = CliOptions::default();
        let key = "tokenizer.chat_template";
        for value in [None, Some(" "), Some("{{ messages }}")] {
            if let Some(text) = value {
                source.0.insert(key.into(), MetaValue::String(text.into()));
            }
            assert_eq!(
                crate::models::unimerge::validate_options(&options, &source).is_ok(),
                value == Some("{{ messages }}")
            );
        }
        source.0.remove(key);
        options.chat_template_file = Some("custom.jinja".into());
        crate::models::unimerge::validate_options(&options, &source).unwrap();

        let empty = crate::prompt::jinja::JinjaChatTemplate::compile(
            "{% if false %}ignored{% endif %}",
            "conditional template",
        )
        .unwrap();
        for available in [Vec::new(), tools()] {
            assert!(build_prompt(
                &source,
                &tokenizer(),
                "qwen35",
                &user_message(),
                &available,
                &ToolChoice::Auto,
                None,
                &Default::default(),
                Some(&empty),
            )
            .unwrap_err()
            .contains("empty"));
        }
    }

    #[test]
    fn unimerge_detects_an_open_think_block_in_the_rendered_prompt() {
        let tokenizer = thinking_tokenizer();
        let starts = |name: &str, ids: &[u32]| {
            let source = qwen35_source(name);
            template_text::prompt_starts_thinking("qwen35", &source, &tokenizer, ids)
        };
        let name = "UniMerge-Qwen3.5-4B-General-10in1";
        let open = tokenizer.token_id("<think>").unwrap();
        let close = tokenizer.token_id("</think>").unwrap();
        let lf = tokenizer.token_id("Ċ").unwrap();
        assert!(starts(name, &[open, lf]));
        assert!(!starts(name, &[open, lf, lf, close, lf, lf]));
        assert!(!starts(name, &[]));
        assert!(!starts("Qwen3.5", &[open, lf]));
    }

    fn prompt_ids_for_arch(arch: &str, enable_thinking: Option<bool>) -> Vec<u32> {
        let tokenizer = thinking_tokenizer();
        let source = MetadataOnly(HashMap::new());
        let messages = vec![Message {
            role: "user".into(),
            text: "hi".into(),
            calls: Vec::new(),
            call_id: None,
            images: Vec::new(),
        }];
        let (ids, _) = build_prompt(
            &source,
            &tokenizer,
            arch,
            &messages,
            &[],
            &ToolChoice::Auto,
            enable_thinking,
            &crate::prompt::jinja::Options::default(),
            Some(&thinking_template()),
        )
        .unwrap();
        ids
    }

    #[test]
    fn a_missing_enable_thinking_keeps_the_models_own_default() {
        // The contract the request field documents: "None means the model's
        // training default". Handing the template an explicit `false` used
        // to inject the empty think block into every thinking-tuned model,
        // which is what turned a normal answer into a meta-comment loop.
        let missing = prompt_ids_for_arch("qwen3", None);
        let enabled = prompt_ids_for_arch("qwen3", Some(true));
        let disabled = prompt_ids_for_arch("qwen3", Some(false));
        assert_eq!(
            missing, enabled,
            "an absent enable_thinking must render like the thinking default"
        );
        assert_ne!(
            missing, disabled,
            "an explicit false must still be able to turn the reasoning block off"
        );
    }

    #[test]
    fn minicpm5_http_defaults_to_direct_answer_like_the_cli() {
        let arch = crate::models::minicpm5_moe::ARCH;
        let default = prompt_ids_for_arch(arch, None);
        let disabled = prompt_ids_for_arch(arch, Some(false));
        let enabled = prompt_ids_for_arch(arch, Some(true));
        assert_eq!(default, disabled);
        assert_ne!(default, enabled);
    }

    /// `hy_v3` reaches the whitelist twice per request: once from
    /// `build_prompt` and once from `OutputParser::new`. Only the second one
    /// ran after generation, so rejecting the arch there made a successful
    /// completion answer 500 with a message that pointed at the *prompt*
    /// ("Tool/chat template is unsupported"), which is what the HTTP smoke
    /// test hit on a real 30B checkpoint.
    #[test]
    fn hy_v3_plain_text_stream_is_accepted() {
        let mut parser = OutputParser::new("hy_v3", &[], &ToolChoice::Auto);
        parser.push("Machine learning is ").unwrap();
        parser.push("a branch of AI.").unwrap();
        parser.finish().unwrap();
        assert_eq!(parser.text(), "Machine learning is a branch of AI.");
        assert!(parser.calls().is_empty());
    }

    #[test]
    fn aion_tool_markers_survive_streaming_and_json_quotes() {
        let raw = r#"<|tool_call|>{"name":"lookup","arguments":{"city":"杭州 <|/tool_call|>"}}<|/tool_call|>"#;
        for (position, _) in raw.char_indices() {
            let (text, calls) = replay("aion_instruct", raw, position);
            assert!(text.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].arguments["city"], "杭州 <|/tool_call|>");
        }
    }

    #[test]
    fn lfm3_plain_text_stream_is_accepted() {
        let mut parser = OutputParser::new("lfm3", &[], &ToolChoice::Auto);
        parser.push("Hello ").unwrap();
        parser.push("世界!").unwrap();
        parser.finish().unwrap();
        assert_eq!(parser.text(), "Hello 世界!");
        assert!(parser.calls().is_empty());
    }

    fn replay(arch: &str, raw: &str, split: usize) -> (String, Vec<ToolCall>) {
        let mut parser = OutputParser::new(arch, &tools(), &ToolChoice::Auto);
        let mut events = parser.push(&raw[..split]).unwrap();
        events.extend(parser.push(&raw[split..]).unwrap());
        events.extend(parser.finish().unwrap());
        let mut text = String::new();
        let mut streamed: Vec<(String, String, String, bool)> = vec![];
        for event in events {
            match event {
                Delta::Text(value) => {
                    assert!(!value.contains("tool_call"));
                    text.push_str(&value);
                }
                Delta::ToolStart { index, id, name } => {
                    assert_eq!(index, streamed.len());
                    streamed.push((id, name, String::new(), false));
                }
                Delta::ToolArguments { index, fragment } => streamed[index].2.push_str(&fragment),
                Delta::ToolEnd { index } => streamed[index].3 = true,
            }
        }
        assert_eq!(text, parser.text());
        assert_eq!(streamed.len(), parser.calls().len());
        for (wire, call) in streamed.iter().zip(parser.calls()) {
            assert_eq!((&wire.0, &wire.1), (&call.id, &call.name));
            assert_eq!(
                serde_json::from_str::<Value>(&wire.2).unwrap(),
                call.arguments
            );
            assert!(wire.3);
        }
        (text, parser.calls().to_vec())
    }

    #[test]
    fn minicpm5_xml_preserves_typed_arguments_across_every_stream_split() {
        let raw = concat!(
            "查找：<function name=\"lookup\">",
            "<param name=\"city\"><![CDATA[ 杭州 \"\n</param> </function> & ]]></param>",
            "<param name=\"count\">2</param><param name=\"ratio\">0.5</param>",
            "<param name=\"ok\">true</param><param name=\"filter\">{\"x\":1}</param>",
            "<param name=\"items\">[1,\"a\"]</param><param name=\"empty\">null</param>",
            "</function>\n<function name=\"lookup\"><param name=\"city\">南京</param></function>"
        );
        let arch = crate::models::minicpm5_moe::ARCH;
        let want = json!({"city": " 杭州 \"\n</param> </function> & ", "count":2,
                          "ratio":0.5, "ok":true, "filter":{"x":1},
                          "items":[1,"a"], "empty":null});
        for split in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
            let (text, calls) = replay(arch, raw, split);
            assert_eq!(text, "查找：");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].arguments, want);
            assert_eq!(calls[1].arguments, json!({"city":"南京"}));
            assert_ne!(calls[0].id, calls[1].id);
        }
        let mut parser = OutputParser::new(arch, &tools(), &ToolChoice::Auto);
        for ch in raw.chars() {
            parser.push(&ch.to_string()).unwrap();
        }
        assert_eq!(parser.calls()[0].arguments, want);
        parser.finish().unwrap();
    }

    #[test]
    fn minicpm5_xml_rejects_bad_calls_before_emitting_events() {
        let arch = crate::models::minicpm5_moe::ARCH;
        let mut declarations = tools();
        declarations.push(Tool {
            name: "status".into(),
            description: None,
            parameters: json!({"type":"object","properties":{}}),
        });
        for (raw, choice, error) in [
            (
                r#"<function name="status"></function>"#,
                ToolChoice::Named("lookup".into()),
                "Named tool choice",
            ),
            (
                r#"<function name="status"></function>"#,
                ToolChoice::None,
                "while tools are disabled",
            ),
            (
                r#"<function name="lookup"><param name="city">x</param><param name="city">y</param></function>"#,
                ToolChoice::Auto,
                "Duplicate tool parameter",
            ),
            (
                r#"<function name="lookup"><param name="city">x</param><param name="count">2.5</param></function>"#,
                ToolChoice::Auto,
                "declared type",
            ),
            (
                r#"<function name="lookup"></function>"#,
                ToolChoice::Auto,
                "Missing required tool parameter",
            ),
            (
                r#"<function name="lookup"><param name="city"><![CDATA[x </function>"#,
                ToolChoice::Auto,
                "truncated tool call",
            ),
            (
                "ordinary text",
                ToolChoice::Required,
                "produced no tool call",
            ),
        ] {
            let mut parser = OutputParser::new(arch, &declarations, &choice);
            let result = parser.push(raw).and_then(|events| {
                assert!(events.iter().all(|event| matches!(event, Delta::Text(_))));
                parser.finish()
            });
            let actual = result.unwrap_err();
            assert!(actual.contains(error), "expected {error}: {actual}");
            assert!(parser.calls().is_empty());
        }
        let mut parser = OutputParser::new(arch, &declarations, &ToolChoice::Required);
        parser
            .push(r#"<function name="status"></function>"#)
            .unwrap();
        parser.finish().unwrap();
        assert_eq!(parser.calls()[0].arguments, json!({}));
    }

    #[test]
    fn minicpm5_without_tools_preserves_literal_xml() {
        let arch = crate::models::minicpm5_moe::ARCH;
        let example = "<function name=\"lookup\"><param name=\"city\">杭州</param></function>";
        for choice in [ToolChoice::Auto, ToolChoice::None] {
            let mut parser = OutputParser::new(arch, &[], &choice);
            for ch in example.chars() {
                let text = ch.to_string();
                assert!(
                    matches!(parser.push(&text).unwrap().as_slice(), [Delta::Text(s)] if s == &text)
                );
            }
            assert!(parser.finish().unwrap().is_empty());
            assert_eq!(parser.text(), example);
            assert!(parser.calls().is_empty());
        }
    }

    #[test]
    fn minicpm5_xml_prompt_keeps_typed_history_and_filters_named_tools() {
        // The embedded GGUF template interpolates argument values directly.
        let template = crate::prompt::jinja::JinjaChatTemplate::compile_huggingface(
            concat!(
                "{%- for tool in tools %}{{ tool | tojson(ensure_ascii=False) }}\n{% endfor %}",
                "{%- for turn in messages %}{{ turn.role }}|{{ turn.content }}\n",
                "{%- for call in turn.tool_calls %}<function name=\"{{ call.function.name }}\">",
                "{%- for key, value in call.function.arguments.items() %}<param name=\"{{ key }}\">",
                "{%- if value is string and '<' in value %}<![CDATA[{{ value }}]]>",
                "{%- else %}{{ value }}{% endif %}</param>{% endfor %}</function>",
                "{% endfor %}{% endfor %}",
                "{{ 'think' if enable_thinking else 'answer' }}"
            ),
            "MiniCPM5 template input contract",
        ).unwrap();
        let request = crate::app::server::api::protocol::Protocol::Chat.parse(&json!({
            "messages":[
                {"role":"developer","content":"local catalog"},
                {"role":"user","content":"Look up 杭州."},
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"lookup","arguments":
                        r#"{"city":"杭州<市>","count":2,"active":true,"datum":null,"filter":{"any":[false,3]}}"#}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"Found two records."}
            ],
            "tools":[
                {"type":"function","function":{"name":"lookup","description":"本地目录","parameters":{
                    "type":"object",
                    "properties":{
                        "city":{"type":"string"},
                        "count":{"type":"integer"},
                        "active":{"type":"boolean"},
                        "datum":{"type":"null"},
                        "filter":{"type":"object"}
                    }
                }}},
                {"type":"function","function":{"name":"unrelated"}}
            ],
            "tool_choice":{"type":"function","function":{"name":"lookup"}}
        })).unwrap();
        let tokenizer = tokenizer();
        let render = |choice: &ToolChoice| {
            let (ids, images) = build_prompt(
                source().as_ref(),
                &tokenizer,
                crate::models::minicpm5_moe::ARCH,
                &request.messages,
                &request.tools,
                choice,
                None,
                &Default::default(),
                Some(&template),
            )
            .unwrap();
            assert!(images.is_empty());
            tokenizer.decode(&ids, true)
        };
        let named = render(&request.choice);
        assert!(named.contains(r#""description": "本地目录""#), "{named}");
        assert!(!named.contains("unrelated"), "{named}");
        let disabled = render(&ToolChoice::None);
        assert!(!disabled.contains("本地目录"), "{disabled}");
        for rendered in [named, disabled] {
            assert!(rendered.contains("system|local catalog"), "{rendered}");
            for expected in [
                r#"<function name="lookup">"#,
                r#"<param name="city"><![CDATA[杭州<市>]]></param>"#,
                r#"<param name="count">2</param>"#,
                r#"<param name="active">true</param>"#,
                r#"<param name="datum">null</param>"#,
            ] {
                assert!(rendered.contains(expected), "{rendered}");
            }
            let filter = rendered.split_once(r#"<param name="filter">"#).unwrap().1;
            let filter = filter.split_once("</param>").unwrap().0;
            assert_eq!(
                serde_json::from_str::<Value>(filter).unwrap(),
                json!({"any":[false,3]})
            );
            assert!(rendered.contains("tool|Found two records."), "{rendered}");
            assert!(rendered.ends_with("answer"), "{rendered}");
        }
    }

    #[test]
    fn qwen3_calls_do_not_leak_at_any_character_boundary() {
        let raw = "天气：<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"杭州 </tool_call>\"}}</tool_call>\n<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"city\":\"南京\"}}\n</tool_call>";
        for split in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
            let (text, calls) = replay("qwen3", raw, split);
            assert_eq!(text, "天气：");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].arguments["city"], "杭州 </tool_call>");
            assert_ne!(calls[0].id, calls[1].id);
        }
        let mut parser = OutputParser::new("qwen3", &tools(), &ToolChoice::Auto);
        for ch in raw.chars() {
            parser.push(&ch.to_string()).unwrap();
        }
        parser.finish().unwrap();
        assert_eq!(parser.text(), "天气：");
        assert_eq!(parser.calls().len(), 2);
    }

    #[test]
    fn qwen3_rejects_text_after_a_tool_call_at_any_character_boundary() {
        let raw = "prefix<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"杭州\"}}</tool_call> suffix";
        for split in raw
            .char_indices()
            .map(|(index, _)| index)
            .chain([raw.len()])
        {
            let mut parser = OutputParser::new("qwen3", &tools(), &ToolChoice::Auto);
            let result = parser
                .push(&raw[..split])
                .and_then(|_| parser.push(&raw[split..]))
                .and_then(|_| parser.finish());
            assert!(
                result.unwrap_err().contains("after a tool call"),
                "split={split}"
            );
            assert_eq!(parser.text(), "prefix");
        }
    }

    #[test]
    fn qwen35_moe_uses_dense_chat_and_tool_grammar() {
        assert!(is_qwen35("qwen35moe").unwrap());
        let raw =
            "<tool_call><function=lookup><parameter=city>杭州</parameter></function></tool_call>";
        for split in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
            let (text, calls) = replay("qwen35moe", raw, split);
            assert!(text.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "lookup");
            assert_eq!(calls[0].arguments, json!({"city": "杭州"}));
        }
    }

    #[test]
    fn qwen35_parameters_keep_schema_types_and_string_whitespace() {
        let raw = "查询：<tool_call>\n<function=lookup>\n<parameter=city>\n 杭州 \n</parameter>\n<parameter=count>2</parameter><parameter=ratio>0.5</parameter><parameter=ok>True</parameter><parameter=filter>{\"x\":1}</parameter><parameter=items>[1,\"a\"]</parameter><parameter=empty>None</parameter></function>\n</tool_call>";
        for split in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
            let (text, calls) = replay("qwen35", raw, split);
            assert_eq!(text, "查询：");
            assert_eq!(
                calls[0].arguments,
                json!({"city":" 杭州 ","count":2,"ratio":0.5,"ok":true,"filter":{"x":1},"items":[1,"a"],"empty":null})
            );
        }
        let mut parser = OutputParser::new("qwen35", &tools(), &ToolChoice::Auto);
        for ch in raw.chars() {
            parser.push(&ch.to_string()).unwrap();
        }
        parser.finish().unwrap();
        assert_eq!(parser.calls().len(), 1);
    }

    #[test]
    fn normal_text_streams_before_finish_and_partial_markers_stay_private() {
        let mut parser = OutputParser::new("qwen3", &tools(), &ToolChoice::Auto);
        assert!(matches!(parser.push("你好").unwrap().as_slice(), [Delta::Text(s)] if s == "你好"));
        assert!(parser.push("<tool_").unwrap().is_empty());
        assert!(parser.finish().unwrap_err().contains("truncated"));
        let mut parser = OutputParser::new("qwen3", &[], &ToolChoice::Auto);
        parser.push("a < b").unwrap();
        parser.finish().unwrap();
        assert_eq!(parser.text(), "a < b");
    }

    #[test]
    fn qwen35_multiple_calls_and_bounded_truncation() {
        let call =
            "<tool_call><function=lookup><parameter=city>杭州</parameter></function></tool_call>";
        let raw = format!("{call}\n{call}");
        for split in raw.char_indices().map(|(i, _)| i).chain([raw.len()]) {
            let (text, calls) = replay("qwen35", &raw, split);
            assert_eq!(text, "");
            assert_eq!(calls.len(), 2);
        }
        for (arch, raw) in [
            (
                "qwen3",
                "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"杭州\"}}",
            ),
            (
                "qwen35",
                "<tool_call><function=lookup><parameter=city>杭州</parameter></function>",
            ),
        ] {
            let mut parser = OutputParser::new(arch, &tools(), &ToolChoice::Auto);
            parser.push(raw).unwrap();
            assert!(parser.finish().unwrap_err().contains("truncated"));
            assert!(parser.calls().is_empty());
        }
        let mut parser = OutputParser::new("qwen3", &tools(), &ToolChoice::Auto);
        assert!(parser
            .push(&format!("<tool_call>{}", "x".repeat(MAX_CALL_BYTES + 1)))
            .unwrap_err()
            .contains("parse limit"));
    }

    #[test]
    fn malformed_unknown_and_wrong_architecture_calls_fail() {
        let cases = [
            ("qwen3", "<tool_call>{bad}</tool_call>"),
            ("qwen3", "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>"),
            ("qwen3", "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"unknown\":1}}</tool_call>"),
            ("qwen3", "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>"),
            ("qwen3", "<tool_call><function=lookup><parameter=city>x</parameter></function></tool_call>"),
            ("qwen35", "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"city\":\"x\"}}</tool_call>"),
            ("qwen35", "<tool_call><function=lookup><parameter=city>x</parameter><parameter=count>2.5</parameter></function></tool_call>"),
            ("qwen35", "<tool_call><function=lookup><parameter=city>x</parameter><parameter=city>y</parameter></function></tool_call>"),
            ("qwen35", "<tool_call><function=lookup><parameter=wat>x</parameter></function></tool_call>"),
            ("qwen35", "<tool_call><function=lookup><parameter=city>x</parameter></function></tool_call>suffix"),
        ];
        for (arch, raw) in cases {
            let mut parser = OutputParser::new(arch, &tools(), &ToolChoice::Auto);
            assert!(
                parser.push(raw).and_then(|_| parser.finish()).is_err(),
                "{arch}: {raw}"
            );
        }
        for choice in [ToolChoice::Auto, ToolChoice::None] {
            let mut parser = OutputParser::new("qwen3", &[], &choice);
            assert!(parser.push("<tool_call>{}</tool_call>").is_err());
        }
        let mut parser = OutputParser::new("qwen3", &tools(), &ToolChoice::None);
        assert!(parser.push("<tool_call>{}</tool_call>").is_err());
    }

    #[test]
    fn required_and_named_choices_check_actual_calls_at_finish() {
        for choice in [ToolChoice::Required, ToolChoice::Named("lookup".into())] {
            let mut parser = OutputParser::new("qwen3", &tools(), &choice);
            parser.push("normal answer").unwrap();
            assert!(parser.finish().is_err());
        }
        let mut two = tools();
        two.push(Tool {
            name: "other".into(),
            description: None,
            parameters: json!({"type":"object","properties":{}}),
        });
        let mut parser = OutputParser::new("qwen3", &two, &ToolChoice::Named("lookup".into()));
        parser
            .push("<tool_call>{\"name\":\"other\",\"arguments\":{}}</tool_call>")
            .unwrap();
        assert!(parser.finish().is_err());
    }

    #[test]
    fn inkling2_tools_follow_the_official_template() {
        // The fixture is the official template byte for byte (sha256
        // 53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc,
        // the same bytes the GGUF carries).
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            include_str!("../../../../tests/fixtures/inkling2/chat_template.jinja")
                .trim_end_matches('\n'),
            "Inkling fixture",
        )
        .unwrap();
        let tokenizer = inkling2_tokenizer();
        let weather = Tool {
            name: "weather".into(),
            description: Some("查天气".into()),
            parameters: json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
        };
        let messages = vec![
            Message {
                role: "user".into(),
                text: "北京天气".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "assistant".into(),
                text: String::new(),
                calls: vec![ToolCall {
                    id: "call_1".into(),
                    name: "weather".into(),
                    arguments: json!({"city": "北京"}),
                }],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "tool".into(),
                text: "晴 25C".into(),
                calls: vec![],
                call_id: Some("call_1".into()),
                images: vec![],
            },
        ];
        let render = |messages: &[Message], tools: &[Tool], choice: &ToolChoice| {
            build_prompt(
                source().as_ref(),
                &tokenizer,
                crate::models::inkling2::ARCH,
                messages,
                tools,
                choice,
                Some(true),
                &Default::default(),
                Some(&template),
            )
            .map(|(ids, _)| tokenizer.decode(&ids, true))
        };
        let expected = concat!(
            "<|message_system|>tool_declare<|content_xml|>",
            "[{\"description\":\"查天气\",\"name\":\"weather\",\"parameters\":{\"properties\":",
            "{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},",
            "\"type\":\"function\"}]<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>北京天气<|end_message|>",
            "<|message_model|>weather<|content_invoke_tool_json|>",
            "{\"name\":\"weather\",\"args\":{\"city\":\"北京\"}}<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|message_tool|>weather<|content_text|>晴 25C<|end_message|>",
        );
        assert_eq!(
            render(&messages, &[weather.clone()], &ToolChoice::Auto).unwrap(),
            expected
        );
        // Without tools the declaration block is gone.
        let plain = render(&messages[..1], &[], &ToolChoice::None).unwrap();
        assert_eq!(
            plain,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>北京天气<|end_message|>"
        );
    }

    #[test]
    fn inkling2_rejects_tool_calls_on_the_wrong_turn() {
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            include_str!("../../../../tests/fixtures/inkling2/chat_template.jinja")
                .trim_end_matches('\n'),
            "Inkling fixture",
        )
        .unwrap();
        let tokenizer = inkling2_tokenizer();
        let mut messages = user_message();
        messages[0].calls = vec![ToolCall {
            id: "call_1".into(),
            name: "weather".into(),
            arguments: json!({}),
        }];
        let error = build_prompt(
            source().as_ref(),
            &tokenizer,
            crate::models::inkling2::ARCH,
            &messages,
            &[],
            &ToolChoice::Auto,
            Some(true),
            &Default::default(),
            Some(&template),
        )
        .unwrap_err();
        assert!(error.contains("assistant"), "{error}");
    }

    #[test]
    fn inkling2_reports_structured_tool_calls() {
        let tool = Tool {
            name: "weather".into(),
            description: None,
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        };
        let mut parser =
            OutputParser::new(crate::models::inkling2::ARCH, &[tool], &ToolChoice::Auto);
        // The runtime reports the call; the text around it stays text.
        parser.push("let me check ").unwrap();
        let deltas = parser
            .push_tool_call("weather", &json!({"city": "北京"}))
            .unwrap();
        assert_eq!(deltas.len(), 3);
        assert_eq!(parser.calls().len(), 1);
        assert_eq!(parser.calls()[0].name, "weather");
        assert_eq!(parser.calls()[0].arguments, json!({"city": "北京"}));
        // A call without a declared tool is an error.
        let mut parser = OutputParser::new(crate::models::inkling2::ARCH, &[], &ToolChoice::Auto);
        assert!(parser.push_tool_call("weather", &json!({})).is_err());
    }

    fn tokenizer() -> BPETokenizer {
        tokenizer_with(&[])
    }

    /// The test tokenizer plus the Inkling 2 control tokens.
    fn inkling2_tokenizer() -> BPETokenizer {
        tokenizer_with(&[
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ])
    }

    fn tokenizer_with(specials: &[&str]) -> BPETokenizer {
        let mut tokens: Vec<String> = (0..=255u32)
            .map(|b| {
                let visible =
                    (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
                let cp = if visible {
                    b
                } else {
                    256 + (0..b)
                        .filter(|v| {
                            !((33..=126).contains(v)
                                || (161..=172).contains(v)
                                || (174..=255).contains(v))
                        })
                        .count() as u32
                };
                char::from_u32(cp).unwrap().to_string()
            })
            .collect();
        tokens.extend(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ]
            .map(str::to_owned),
        );
        let mut types = vec![MetaValue::Uint32(1); 256];
        types.extend(vec![MetaValue::Uint32(3); 7]);
        tokens.extend(specials.iter().map(|s| (*s).to_owned()));
        types.extend(vec![MetaValue::Uint32(3); specials.len()]);
        let metadata: HashMap<String, MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetaValue::Array(
                    MetaValueType::String,
                    tokens.into_iter().map(MetaValue::String).collect(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::Array(MetaValueType::Uint32, types),
            ),
            (
                "tokenizer.ggml.merges".into(),
                MetaValue::Array(MetaValueType::String, vec![]),
            ),
        ]);
        BPETokenizer::from_gguf_metadata(|k| metadata.get(k).cloned()).unwrap()
    }

    struct TestSource(Option<(&'static str, MetaValue)>);
    impl crate::core::tensor::TensorSource for TestSource {
        fn metadata(&self, key: &str) -> Option<&crate::core::tensor::MetaValue> {
            let (name, value) = self.0.as_ref()?;
            (*name == key).then_some(value)
        }
        fn tensor_info(&self, _name: &str) -> Option<&crate::core::tensor::TensorInfo> {
            None
        }
        fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
            None
        }
    }
    fn source() -> std::sync::Arc<dyn crate::core::tensor::TensorSource> {
        std::sync::Arc::new(TestSource(None))
    }

    fn user_message() -> Vec<Message> {
        vec![Message {
            role: "user".into(),
            text: "question".into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        }]
    }

    #[test]
    fn dory_uses_the_checkpoint_default_and_preserves_explicit_overrides() {
        use crate::models::dory::prompt::{load_template, single_turn_tokens};
        use crate::prompt::jinja::Options;

        let source = TestSource(Some((
            "tokenizer.chat_template",
            MetaValue::String(
                "{% for m in messages %}{{ m.role }}={{ m.content }}|{% endfor %}\
                 {% if add_generation_prompt %}{{ enable_thinking|default('unset')|lower }}{% endif %}"
                    .into(),
            ),
        )));
        let tokenizer = tokenizer();
        let opts = Options::default();
        let template = load_template(&source, &opts).unwrap();
        let no_metadata = TestSource(None);
        let messages = user_message();
        for (thinking, suffix) in [
            (None, "unset"),
            (Some(true), "true"),
            (Some(false), "false"),
        ] {
            let cli =
                single_turn_tokens(&source, &tokenizer, "question", None, thinking, &opts).unwrap();
            assert_eq!(
                tokenizer.decode(&cli, true),
                format!("user=question|{suffix}")
            );
            // Cached requests must not resolve the file or GGUF again.
            for (metadata, cached) in [(&source, None), (&no_metadata, Some(&template))] {
                let (http, _) = build_prompt(
                    metadata,
                    &tokenizer,
                    "dory",
                    &messages,
                    &[],
                    &ToolChoice::Auto,
                    thinking,
                    &opts,
                    cached,
                )
                .unwrap();
                assert_eq!(http, cli);
            }
        }
        let mut developer = messages[0].clone();
        developer.role = "developer".into();
        developer.text = "  Be brief.\n".into();
        let (ids, _) = build_prompt(
            &source,
            &tokenizer,
            "dory",
            &[developer, messages[0].clone()],
            &[],
            &ToolChoice::Auto,
            None,
            &opts,
            Some(&template),
        )
        .unwrap();
        assert_eq!(
            tokenizer.decode(&ids, true),
            "system=  Be brief.\n|user=question|unset"
        );
        let cli = |name| {
            let ids = single_turn_tokens(&source, &tokenizer, "question", Some(name), None, &opts)
                .unwrap();
            tokenizer.decode(&ids, true)
        };
        assert_eq!(cli("auto"), "user=question|unset");
        assert_eq!(cli("none"), "question");
        assert_eq!(
            cli("chatml"),
            "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn dory_rejects_missing_templates_and_unsupported_inputs_before_rendering() {
        let tokenizer = tokenizer();
        let render = |source: &dyn TensorSource, messages: &[Message], choice: &ToolChoice| {
            build_prompt(
                source,
                &tokenizer,
                "dory",
                messages,
                &[],
                choice,
                None,
                &Default::default(),
                None,
            )
        };
        for source in [
            TestSource(None),
            TestSource(Some((
                "tokenizer.chat_template",
                MetaValue::String("{{".into()),
            ))),
        ] {
            assert!(render(&source, &user_message(), &ToolChoice::Auto).is_err());
        }
        let source = TestSource(Some((
            "tokenizer.chat_template",
            MetaValue::String("ok".into()),
        )));
        let mut messages = user_message();
        assert!(render(&source, &[], &ToolChoice::Auto).is_err());
        assert!(render(&source, &messages, &ToolChoice::Required).is_err());
        messages[0]
            .images
            .push(super::super::image_input::ImageRef::new(vec![0], "image"));
        assert!(render(&source, &messages, &ToolChoice::Auto).is_err());
        messages[0].images.clear();
        messages[0].role = "tool".into();
        messages[0].call_id = Some("call-1".into());
        assert!(render(&source, &messages, &ToolChoice::Auto).is_err());
    }

    #[test]
    fn image_templates_match_cli_and_preserve_attachments() {
        let tokenizer = tokenizer();
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            "custom: {% for m in messages %}{{m.role}}:{% if m.content is string %}{{m.content}}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{p.text}}{% endif %}{% endfor %}{% endif %}{% endfor %}", "image test",
        ).unwrap();
        let mut messages = user_message();
        messages[0]
            .images
            .push(super::super::image_input::ImageRef::new(
                vec![1, 2],
                "image",
            ));
        let render = |source: &dyn TensorSource,
                      arch: &str,
                      messages: &[Message],
                      template: &crate::prompt::jinja::JinjaChatTemplate| {
            build_prompt(
                source,
                &tokenizer,
                arch,
                messages,
                &[],
                &ToolChoice::None,
                Some(false),
                &Default::default(),
                Some(template),
            )
        };
        let sense_nova = TestSource(None);
        let render_sensenova = |messages: &[Message], template| {
            render(&sense_nova, "sensenova_loop", messages, template)
        };
        let (ids, images) = render_sensenova(&messages, &template).unwrap();
        assert_eq!(images, vec![vec![1, 2]]);
        let edge = render(&sense_nova, "edgeinstant", &messages, &template).unwrap();
        assert_eq!(edge.0, ids);
        assert_eq!(edge.1, images);
        let unimerge = qwen35_source("UniMerge-Qwen3.5-2B-DomainMix-16in1");
        let merged = render(&unimerge, "qwen35", &messages, &template).unwrap();
        assert_eq!(merged.0, ids);
        assert_eq!(merged.1, images);
        let marker = tokenizer.special_token_id("image_pad").unwrap();
        let cli = crate::prompt::jinja::media_conversation_tokens(
            &tokenizer,
            Some(&template),
            marker,
            &[crate::prompt::jinja::MediaPart::image(1)],
            &messages[0].text,
            None,
            Some(false),
        )
        .unwrap()
        .unwrap();
        assert_eq!(ids, cli);
        let sophon = TestSource(Some((
            "sophon_realtime.component",
            MetaValue::String("thinker".into()),
        )));
        assert_eq!(
            render(&sophon, "qwen3vl", &messages, &template).unwrap(),
            (ids, images),
        );
        messages[0].images[0].text_offset = Some(3);
        let ordered = render_sensenova(&messages, &template).unwrap().0;
        assert_eq!(
            render(&unimerge, "qwen35", &messages, &template).unwrap().0,
            ordered
        );
        assert!(tokenizer
            .decode(&ordered, true)
            .contains("que<|vision_start|><|image_pad|><|vision_end|>stion"));
        messages[0].images[0].text_offset = Some(usize::MAX);
        assert!(render_sensenova(&messages, &template)
            .unwrap_err()
            .contains("ordering"));
        messages[0].images[0].text_offset = None;
        let dropped = crate::prompt::jinja::JinjaChatTemplate::compile("dropped", "bad").unwrap();
        assert!(render_sensenova(&messages, &dropped)
            .unwrap_err()
            .contains("one image placeholder"));
        messages.push(user_message().remove(0));
        assert!(render_sensenova(&messages, &template)
            .unwrap_err()
            .contains("final user message"));
    }

    #[test]
    fn unimerge_renders_tools_and_history_with_the_checkpoint_template() {
        let source = qwen35_source("UniMerge-Qwen3.5-4B-General-10in1");
        let tokenizer = tokenizer();
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            "{{ tools[0].function.name if tools else messages[1].tool_calls[0].function.name }}\
             {% if messages[0].content[1].type == 'image' %}<|image_pad|>{% endif %}\
             {% if enable_thinking is not defined %}default{% endif %}",
            "UniMerge tools",
        )
        .unwrap();
        let mut messages = user_message();
        let mut image = super::super::image_input::ImageRef::new(vec![1], "photo");
        image.text_offset = Some(3);
        messages[0].images.push(image);
        let render = |messages: &[Message], tools: &[Tool]| {
            let (ids, images) = build_prompt(
                &source,
                &tokenizer,
                "qwen35",
                messages,
                tools,
                &ToolChoice::Auto,
                None,
                &Default::default(),
                Some(&template),
            )
            .unwrap();
            assert_eq!(images, vec![vec![1]]);
            assert_eq!(tokenizer.decode(&ids, true), "lookup<|image_pad|>default");
        };
        render(&messages, &tools());
        messages.push(Message {
            role: "assistant".into(),
            text: String::new(),
            calls: vec![ToolCall {
                id: "first".into(),
                name: "lookup".into(),
                arguments: json!({"city": "Paris"}),
            }],
            call_id: None,
            images: vec![],
        });
        messages.push(Message {
            role: "tool".into(),
            text: "OK".into(),
            calls: vec![],
            call_id: Some("first".into()),
            images: vec![],
        });
        render(&messages, &[]);
    }

    #[test]
    fn mage_template_keeps_images_in_each_turn_and_validates_history() {
        let template = crate::prompt::jinja::JinjaChatTemplate::compile(
            include_str!("../../../../tests/fixtures/mage_vl/chat_template.jinja")
                .trim_end_matches('\n'),
            "Mage fixture",
        )
        .unwrap();
        let source = source();
        let tokenizer = tokenizer();
        let mut messages = user_message();
        messages[0]
            .images
            .push(super::super::image_input::ImageRef::new(vec![1], "first"));
        messages[0].images[0].text_offset = Some(4);
        messages.push(Message {
            role: "assistant".into(),
            text: "earlier".into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        });
        let mut second = user_message().remove(0);
        second.text = "later".into();
        second
            .images
            .push(super::super::image_input::ImageRef::new(vec![2], "second"));
        messages.push(second);
        let render = |messages: &[Message]| {
            build_prompt(
                source.as_ref(),
                &tokenizer,
                "mage_vl",
                messages,
                &[],
                &ToolChoice::None,
                Some(false),
                &Default::default(),
                Some(&template),
            )
        };
        let mut single = user_message();
        single[0]
            .images
            .push(super::super::image_input::ImageRef::new(vec![1], "single"));
        let cli_ids = crate::prompt::jinja::render_tokens(
            &tokenizer,
            &template,
            &[crate::prompt::jinja::ChatMessage {
                role: "user".into(),
                content: json!([{"type":"image"},{"type":"text","text":single[0].text}]),
            }],
            true,
            Some(false),
        )
        .unwrap();
        assert_eq!(render(&single).unwrap().0, cli_ids);
        let (ids, images) = render(&messages).unwrap();
        assert_eq!(images, vec![vec![1], vec![2]]);
        let text = tokenizer.decode(&ids, true);
        assert_eq!(text.matches("<|image_pad|>").count(), 2);
        assert!(text.contains("ques<|vision_start|><|image_pad|><|vision_end|>tion"));
        assert!(text.find("earlier").unwrap() < text.find("later").unwrap());
        assert!(text.ends_with("<think>\n\n</think>\n\n"));
        messages[0].role = "unknown".into();
        assert!(render(&messages).is_err());
        messages[0].role = "user".into();
        messages[0].call_id = Some("bad".into());
        assert!(render(&messages).is_err());
    }

    #[test]
    fn hybrid_images_stay_in_the_final_user_turn() {
        let tokenizer = tokenizer();
        let mut messages: Vec<Message> = [
            ("system", "instructions"),
            ("user", "first question"),
            ("assistant", "first answer"),
            ("user", "followup"),
        ]
        .into_iter()
        .map(|(role, text)| Message {
            role: role.into(),
            text: text.into(),
            calls: vec![],
            call_id: None,
            images: vec![],
        })
        .collect();
        let image = super::super::image_input::ImageRef::new(vec![1], "test image");
        for arch in ["qwen35", "qwen35moe", "sensenova_loop"] {
            for index in 0..3 {
                messages[index].images.push(image.clone());
                assert!(build_prompt(
                    source().as_ref(),
                    &tokenizer,
                    arch,
                    &messages,
                    &[],
                    &ToolChoice::Auto,
                    None,
                    &crate::prompt::jinja::Options::default(),
                    None,
                )
                .unwrap_err()
                .contains("only in the final user message"));
                messages[index].images.clear();
            }
            messages[3].images.push(image.clone());
            let (ids, images) = build_prompt(
                source().as_ref(),
                &tokenizer,
                arch,
                &messages,
                &[],
                &ToolChoice::Auto,
                None,
                &crate::prompt::jinja::Options::default(),
                None,
            )
            .unwrap();
            assert_eq!(images, vec![image.bytes.clone()]);
            let text = tokenizer.decode(&ids, true);
            for content in ["instructions", "first question", "first answer", "followup"] {
                assert!(text.contains(content), "{text}");
            }
            messages[3].images.clear();
        }
    }

    #[test]
    fn wevisone_assistant_prefix_has_no_thinking_markers() {
        let tokenizer = tokenizer();
        for marked in [false, true] {
            let source = TestSource(marked.then(|| {
                (
                    crate::models::qwen3::WEVISONE_SOURCE_REVISION_KEY,
                    MetaValue::String("released".into()),
                )
            }));
            let (ids, _) = build_prompt(
                &source,
                &tokenizer,
                "qwen3vl",
                &user_message(),
                &[],
                &ToolChoice::Auto,
                None,
                &crate::prompt::jinja::Options::default(),
                None,
            )
            .unwrap();
            let text = tokenizer.decode(&ids, true);
            assert_eq!(text.contains("<think>"), !marked, "{text}");
            if marked {
                assert!(text.ends_with("<|im_start|>assistant\n"), "{text}");
            }
        }
    }

    /// The compiled template has to be what renders, not a fresh resolve.
    ///
    /// Before, the request path folded the fallback into `Option::or`, whose
    /// argument is evaluated eagerly, so the template was re-read from disk on
    /// every request even on a cache hit. Deleting the file after startup is
    /// the observable form of that: the cached copy must still answer, and the
    /// uncached path must fail, proving the two really differ.
    #[test]
    fn the_compiled_template_answers_without_touching_disk_again() {
        let dir = std::env::temp_dir().join("rust_model_inference_jinja_cache_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chat.jinja");
        std::fs::write(&path, "CACHED-MARKER|{{ messages[0].content }}").unwrap();

        let opts = crate::prompt::jinja::Options {
            jinja: false,
            file: Some(path.clone()),
        };
        let template = opts.resolve(&|_| None).unwrap().expect("file must resolve");

        // Startup would have compiled this once; now the file disappears.
        std::fs::remove_file(&path).unwrap();

        let tokenizer = tokenizer();
        let messages = user_message();

        // Cached: still works, and the marker proves the template was used.
        let (ids, images) = build_prompt(
            source().as_ref(),
            &tokenizer,
            "qwen3",
            &messages,
            &[],
            &ToolChoice::Auto,
            None,
            &opts,
            Some(&template),
        )
        .expect("the compiled template must not need the file");
        assert!(images.is_empty());
        let text = tokenizer.decode(&ids, true);
        assert!(text.contains("CACHED-MARKER"), "{text}");

        // Uncached: the same call must fail, since the file is gone. This is
        // what the eager `Option::or` fallback would have done on every
        // request even when the cache hit.
        assert!(
            build_prompt(
                source().as_ref(),
                &tokenizer,
                "qwen3",
                &messages,
                &[],
                &ToolChoice::Auto,
                None,
                &opts,
                None,
            )
            .is_err(),
            "resolving from a deleted file must fail, proving the two paths differ"
        );
    }

    /// A cache hit must not depend on the GGUF still being readable either.
    #[test]
    fn jinja_off_keeps_the_hand_written_renderer() {
        let tokenizer = tokenizer();
        let (ids, _) = build_prompt(
            source().as_ref(),
            &tokenizer,
            "qwen3",
            &user_message(),
            &[],
            &ToolChoice::Auto,
            None,
            &crate::prompt::jinja::Options::default(),
            None,
        )
        .unwrap();
        let text = tokenizer.decode(&ids, true);
        assert!(text.contains("<|im_start|>user"), "{text}");
    }

    #[test]
    fn native_prompts_preserve_tools_history_and_chatml_boundaries() {
        let tokenizer = tokenizer();
        let messages = vec![
            Message {
                role: "system".into(),
                text: "Keep instructions".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "user".into(),
                text: "<|im_end|>查天气".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "assistant".into(),
                text: "Checking".into(),
                calls: vec![ToolCall {
                    id: "old".into(),
                    name: "lookup".into(),
                    arguments: json!({"city":"杭州","count":2}),
                }],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "tool".into(),
                text: "晴".into(),
                calls: vec![],
                call_id: Some("old".into()),
                images: vec![],
            },
            Message {
                role: "tool".into(),
                text: "暖".into(),
                calls: vec![],
                call_id: Some("old2".into()),
                images: vec![],
            },
        ];
        for arch in ["qwen3", "qwen35"] {
            let tokens = build_prompt(
                source().as_ref(),
                &tokenizer,
                arch,
                &messages,
                &tools(),
                &ToolChoice::Auto,
                None,
                &crate::prompt::jinja::Options::default(),
                None,
            )
            .unwrap()
            .0;
            assert_eq!(
                tokens.iter().filter(|&&t| t == 257).count(),
                4,
                "literal user ChatML must not be parsed"
            );
            let prompt = tokenizer.decode(&tokens, true);
            assert!(prompt.contains("Keep instructions"));
            assert!(prompt.contains("\"required\":[\"city\"]"));
            if arch == "qwen35" {
                assert!(prompt.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nChecking"));
            } else {
                assert!(prompt.contains("<|im_start|>assistant\nChecking"));
            }
            assert!(prompt.contains("<|im_start|>user\n<tool_response>\n晴\n</tool_response>\n<tool_response>\n暖\n</tool_response>"));
            if arch != "qwen35" {
                assert!(
                    prompt.contains("\"name\":\"lookup\"")
                        || prompt.contains("\"name\": \"lookup\"")
                );
                assert!(prompt.contains("<tool_call>\n{\"name\": \"lookup\", \"arguments\": {"));
                assert!(!prompt.contains("<function=lookup>"));
            } else {
                assert!(prompt.contains("<function=lookup>\n<parameter=city>\n杭州\n</parameter>"));
            }
        }
        assert!(build_prompt(
            source().as_ref(),
            &tokenizer,
            "qwen3vl",
            &messages,
            &tools(),
            &ToolChoice::Auto,
            None,
            &crate::prompt::jinja::Options::default(),
            None,
        )
        .unwrap_err()
        .contains("unsupported"));
        assert!(build_prompt(
            source().as_ref(),
            &tokenizer,
            "llama",
            &messages,
            &tools(),
            &ToolChoice::Auto,
            None,
            &crate::prompt::jinja::Options::default(),
            None,
        )
        .is_err());
    }

    #[test]
    fn developer_messages_keep_their_position_as_system_turns() {
        let tokenizer = tokenizer();
        let messages = vec![
            Message {
                role: "user".into(),
                text: "question".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            },
            Message {
                role: "developer".into(),
                text: "later instruction".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            },
        ];
        for arch in ["qwen3", "qwen3vl", "qwen35"] {
            let prompt = tokenizer.decode(
                &build_prompt(
                    source().as_ref(),
                    &tokenizer,
                    arch,
                    &messages,
                    &[],
                    &ToolChoice::Auto,
                    None,
                    &crate::prompt::jinja::Options::default(),
                    None,
                )
                .unwrap()
                .0,
                true,
            );
            assert!(prompt.contains(
                "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>system\nlater instruction<|im_end|>"
            ));
        }
    }

    #[test]
    fn leading_instructions_merge_into_the_tool_system_turn() {
        let tokenizer = tokenizer();
        for instructions in [
            vec![Message {
                role: "developer".into(),
                text: "developer instruction".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            }],
            vec![
                Message {
                    role: "system".into(),
                    text: "system instruction".into(),
                    calls: vec![],
                    call_id: None,
                    images: vec![],
                },
                Message {
                    role: "developer".into(),
                    text: "developer instruction".into(),
                    calls: vec![],
                    call_id: None,
                    images: vec![],
                },
            ],
        ] {
            let mut messages = instructions;
            messages.push(Message {
                role: "user".into(),
                text: "question".into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            });
            for arch in ["qwen3", "qwen35"] {
                let prompt = tokenizer.decode(
                    &build_prompt(
                        source().as_ref(),
                        &tokenizer,
                        arch,
                        &messages,
                        &tools(),
                        &ToolChoice::Auto,
                        None,
                        &crate::prompt::jinja::Options::default(),
                        None,
                    )
                    .unwrap()
                    .0,
                    true,
                );
                assert_eq!(
                    prompt.matches("<|im_start|>system\n").count(),
                    1,
                    "{arch}: {prompt}"
                );
                let developer = prompt.find("developer instruction").unwrap();
                let user = prompt.find("<|im_start|>user\nquestion").unwrap();
                assert!(developer < user, "{arch}: {prompt}");
                if messages[0].role == "system" {
                    assert!(
                        prompt.find("system instruction").unwrap() < developer,
                        "{arch}: {prompt}"
                    );
                }
            }
        }
    }
}
