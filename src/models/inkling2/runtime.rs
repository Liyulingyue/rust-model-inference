use super::{device::OutputProjection, forward::Session, tool_calls, tool_calls::Scanner, Model};
use crate::app::text::runtime::RuntimeOptions;
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, TextRuntime, TokenSink,
};
use crate::ops::sampling::Lfm2MoeSampler;
use crate::prompt::jinja::{ChatMessage, JinjaChatTemplate, Options};
use serde_json::{json, Value};

pub(crate) fn load_template(
    source: &dyn TensorSource,
    options: &Options,
) -> Result<JinjaChatTemplate, String> {
    Options {
        jinja: true,
        file: options.file.clone(),
    }
    .resolve(&|key| source.metadata(key).cloned())?
    .ok_or_else(|| "Inkling 2 requires a chat template".into())
}

/// 渲染对话：没有工具、没有工具调用历史时用这个入口。
pub(crate) fn render_prompt(
    tokenizer: &BPETokenizer,
    template: &JinjaChatTemplate,
    messages: &[ChatMessage],
    enable_thinking: Option<bool>,
) -> Result<Vec<u32>, String> {
    let turns: Vec<Value> = messages
        .iter()
        .map(|message| json!({"role": message.role, "content": message.content}))
        .collect();
    render_prompt_with_tools(tokenizer, template, &turns, &[], enable_thinking)
}

/// 渲染带工具的对话。
///
/// `messages` 是模板用的 turn 列表（`role` / `content` / `tool_calls` /
/// `tool_call_id`），`tools` 是工具声明。官方模板会把工具声明渲染成
/// `<|message_system|>tool_declare<|content_xml|>[…]<|end_message|>`，
/// 并把助手的工具调用渲染成
/// `<|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>`。
pub(crate) fn render_prompt_with_tools(
    tokenizer: &BPETokenizer,
    template: &JinjaChatTemplate,
    messages: &[Value],
    tools: &[Value],
    enable_thinking: Option<bool>,
) -> Result<Vec<u32>, String> {
    let special = crate::prompt::jinja::special_token_literals(tokenizer);
    let mut context = json!({
        "messages": messages,
        "tools": tools,
        "bos_token": special.bos,
        "eos_token": special.eos,
        "add_generation_prompt": true,
    });
    if let Some(enable) = enable_thinking {
        context["enable_thinking"] = json!(enable);
        context["reasoning_effort"] = json!(if enable { "high" } else { "none" });
    }
    let mut text = template.render_context(&context)?;
    // The effort hint alone still lets the model open a thinking message.
    if enable_thinking == Some(false) && !text.ends_with("<|message_model|><|content_text|>") {
        if !text.ends_with("<|message_model|>") {
            text.push_str("<|message_model|>");
        }
        text.push_str("<|content_text|>");
    }
    Ok(tokenizer.encode(
        &text,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    ))
}

pub struct InklingTextRuntime {
    // options owns the immutable source and drops after the borrowed weights.
    model: Model<'static>,
    options: RuntimeOptions,
    output: OutputProjection,
}

impl InklingTextRuntime {
    pub fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        if options.mmproj.is_some() || options.max_context == 0 {
            return Err("Inkling 2 requires text input and a positive context capacity".into());
        }
        crate::core::prefill::checked_prefill_batch_size(Some(options.prefill_batch_size))?;
        let model = Model::load(
            options.source.as_ref(),
            options.pool.clone(),
            options.tokenizer.vocab_size(),
        )?;
        // SAFETY: options holds the mmap and drops after model. Neither field is exposed.
        let model = unsafe { std::mem::transmute::<Model<'_>, Model<'static>>(model) };
        let output = OutputProjection::new(options.compute, &model.output)?;
        if options.compute == crate::compute::ComputePolicy::Vulkan {
            eprintln!("Inkling 2 Vulkan accelerates the LM head; loop, attention and expert layers run on CPU");
        }
        Ok(Self {
            model,
            options,
            output,
        })
    }

    pub(crate) fn tokenizer(&self) -> &crate::core::tokenizer::BPETokenizer {
        &self.options.tokenizer
    }

    pub(crate) fn forward_logits(
        &mut self,
        ids: &[u32],
    ) -> Result<(Vec<f32>, std::time::Duration), String> {
        if ids.len() > self.context_length() {
            return Err("Inkling 2 input exceeds model context".into());
        }
        let _scope = self.options.compute.enter_legacy_scope();
        let mut session = Session::new(&self.model, self.options.kv_format, ids.len())?;
        let started = std::time::Instant::now();
        let logits = session.forward(ids, &mut self.output)?;
        Ok((logits, started.elapsed()))
    }
}

impl TextRuntime for InklingTextRuntime {
    fn arch(&self) -> &str {
        self.model.arch
    }

    fn context_length(&self) -> usize {
        self.model.cfg.context.min(self.options.max_context)
    }

    fn validate_request(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        if !images.is_empty() {
            return Err("Inkling 2 supports text only".into());
        }
        let budget = token_ids.len().saturating_add(max_new_tokens);
        if token_ids.is_empty() || budget > self.context_length() {
            return Err("Empty Inkling 2 prompt or context capacity exceeded".into());
        }
        if token_ids
            .iter()
            .any(|&id| id as usize >= self.model.cfg.vocab)
        {
            return Err("Invalid Inkling 2 token ID".into());
        }
        Ok(())
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        let capacity = request.token_ids.len() + request.max_new_tokens.saturating_sub(1);
        let _scope = self.options.compute.enter_legacy_scope();
        let mut session = Session::new(&self.model, self.options.kv_format, capacity)?;
        let mut logits = session.forward(&request.token_ids, &mut self.output)?;
        let mut sampler = Lfm2MoeSampler::new();
        sampler.prime(&request.token_ids);
        let mut decoder = self.options.tokenizer.streaming_decoder(false);
        let mut scanner = Scanner::default();
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        for step in 0..request.max_new_tokens {
            let id = sampler.sample(
                &mut logits,
                request.sampling.temperature,
                request.sampling.repetition_penalty,
            );
            let token = self.options.tokenizer.token_str(id);
            if Some(id) == self.options.tokenizer.eos_id() || token == "<|endoftext|>" {
                finish = Finish::Eos;
                break;
            }
            token_ids.push(id);
            // 特殊标记是词表里的控制 token，解码器不会渲染它们，所以在这里
            // 交给语法扫描器；普通文本先进解码器。
            let mut events = Vec::new();
            if Scanner::is_marker(token) {
                let fresh = self.options.tokenizer.streaming_decoder(false);
                let tail = std::mem::replace(&mut decoder, fresh).finish();
                events.extend(scanner.text(&tail));
                events.extend(scanner.marker(token)?);
            } else {
                events.extend(scanner.text(&decoder.push(id)));
            }
            let mut cancelled = false;
            for event in events {
                match event {
                    tool_calls::Event::Text(chunk) => {
                        text.push_str(&chunk);
                        if !chunk.is_empty() && sink.push_text(&chunk) == Flow::Stop {
                            cancelled = true;
                            break;
                        }
                    }
                    tool_calls::Event::ThinkStart => {
                        text.push_str("<think>");
                        let _ = sink.push_text("<think>");
                    }
                    tool_calls::Event::ThinkEnd => {
                        text.push_str("</think>");
                        let _ = sink.push_text("</think>");
                    }
                    tool_calls::Event::ToolCall { name, arguments } => {
                        if sink.push_tool_call(&name, &arguments) == Flow::Stop {
                            cancelled = true;
                            break;
                        }
                    }
                }
            }
            if cancelled {
                finish = Finish::Cancelled;
                break;
            }
            if step + 1 < request.max_new_tokens {
                logits = session.forward(&[id], &mut self.output)?;
            }
        }
        if finish != Finish::Cancelled {
            let tail = decoder.finish();
            let mut events = Vec::new();
            events.extend(scanner.text(&tail));
            events.extend(scanner.finish()?);
            for event in events {
                match event {
                    tool_calls::Event::Text(chunk) => {
                        text.push_str(&chunk);
                        if !chunk.is_empty() {
                            let _ = sink.push_text(&chunk);
                        }
                    }
                    tool_calls::Event::ThinkStart => {
                        text.push_str("<think>");
                        let _ = sink.push_text("<think>");
                    }
                    tool_calls::Event::ThinkEnd => {
                        text.push_str("</think>");
                        let _ = sink.push_text("</think>");
                    }
                    tool_calls::Event::ToolCall { name, arguments } => {
                        let _ = sink.push_tool_call(&name, &arguments);
                    }
                }
            }
        }
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }
}

#[cfg(test)]
#[test]
fn tool_call_scanner_separates_calls_from_text() {
    use super::tool_calls::{Event, Scanner, CONTENT_INVOKE_TOOL_JSON, MESSAGE_MODEL};
    let mut scanner = Scanner::default();
    assert!(scanner.marker(MESSAGE_MODEL).unwrap().is_empty());
    assert!(scanner.text("weather").is_empty());
    assert!(scanner.marker(CONTENT_INVOKE_TOOL_JSON).unwrap().is_empty());
    let events = scanner.text("{\"name\":\"weather\",\"args\":{\"city\":\"北京\"}}");
    assert!(events.is_empty());
    let events = scanner.marker("<|end_message|>").unwrap();
    assert_eq!(
        events,
        vec![Event::ToolCall {
            name: "weather".to_string(),
            arguments: serde_json::json!({"city": "北京"}),
        }]
    );
}
