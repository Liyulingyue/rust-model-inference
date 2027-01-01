use super::{
    device::OutputProjection,
    forward::{dspark_tap_slots, Session},
    tool_calls,
    tool_calls::Scanner,
    Model,
};
use crate::app::text::runtime::RuntimeOptions;
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, TextRuntime, TokenSink,
};
use crate::ops::sampling::Lfm2MoeSampler;
use crate::prompt::jinja::{ChatMessage, JinjaChatTemplate, Options};
use serde_json::{json, Value};
use std::sync::Arc;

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
    let text = render_prompt_text(template, messages, tools, enable_thinking, &special)?;
    Ok(tokenizer.encode(
        &text,
        EncodeOptions {
            add_special: false,
            parse_special: true,
        },
    ))
}

fn render_prompt_text(
    template: &JinjaChatTemplate,
    messages: &[Value],
    tools: &[Value],
    enable_thinking: Option<bool>,
    special: &crate::prompt::jinja::SpecialTokens,
) -> Result<String, String> {
    let mut context = json!({
        "messages": messages,
        "tools": tools,
        "bos_token": special.bos,
        "eos_token": special.eos,
        "add_generation_prompt": true,
    });
    if let Some(enable) = enable_thinking {
        context["enable_thinking"] = json!(enable);
        if !enable {
            context["reasoning_effort"] = json!("none");
        }
    }
    let is_neutrino = is_neutrino_template(template);
    let mut text = template.render_context(&context)?;
    if is_neutrino && normalize_neutrino_messages(&mut context) {
        text = template.render_context(&context)?;
    }
    if enable_thinking == Some(false) {
        if is_neutrino {
            // The Neutrino template emits the model-turn opener itself and
            // skips it after an assistant turn; with tools the official
            // tokenizer only drops the trailing <|content_text|> so the model
            // can still choose to call a tool.
            if !tools.is_empty() && text.ends_with("<|message_model|><|content_text|>") {
                text.truncate(text.len() - "<|content_text|>".len());
            }
        } else if !text.ends_with("<|message_model|><|content_text|>") {
            // Templates such as Inkling 2 do not open the model turn
            // themselves when thinking is disabled.
            if !text.ends_with("<|message_model|>") {
                text.push_str("<|message_model|>");
            }
            text.push_str("<|content_text|>");
        }
    }
    Ok(text)
}

const NEUTRINO_DEFAULT_IDENTITY: &str = "You are Neutrino-2, a model by Fermion Research.";
const NEUTRINO_HERMES_PREFIX: &str =
    "You are Hermes Agent, an intelligent AI assistant created by Nous Research.";

fn is_neutrino_template(template: &JinjaChatTemplate) -> bool {
    template
        .render_context(&json!({
            "messages": [],
            "tools": [],
            "add_generation_prompt": false,
        }))
        .is_ok_and(|probe| probe.contains(NEUTRINO_DEFAULT_IDENTITY))
}

/// Mirror `NeutrinoTokenizer._normalize_messages` for the first string
/// system/developer turn. The template prepends its identity when a system
/// turn does not mention Neutrino, so the official normalization must run
/// first for messages such as the Hermes default prefix or a generic system
/// instruction that starts with "you are".
fn normalize_neutrino_messages(context: &mut Value) -> bool {
    let Some(messages) = context.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    for message in messages {
        let role = message.get("role").and_then(Value::as_str);
        if !matches!(role, Some("system" | "developer")) {
            continue;
        }
        let Some(content) = message
            .get("content")
            .and_then(Value::as_str)
            .map(str::to_owned)
        else {
            continue;
        };
        let lower = content.to_lowercase();
        if lower.contains("neutrino-2") || lower.contains("fermion research") {
            return false;
        }
        let trimmed = content.trim_start();
        let replacement = if let Some(rest) = trimmed.strip_prefix(NEUTRINO_HERMES_PREFIX) {
            format!("{NEUTRINO_DEFAULT_IDENTITY}{rest}")
        } else if !trimmed.is_empty() && !starts_with_you_are(trimmed) {
            format!("{NEUTRINO_DEFAULT_IDENTITY}\n\n{content}")
        } else {
            return false;
        };
        if replacement != content {
            message["content"] = json!(replacement);
            return true;
        }
        return false;
    }
    false
}

fn starts_with_you_are(text: &str) -> bool {
    let lower = text.trim_start().to_lowercase();
    let Some(rest) = lower.strip_prefix("you") else {
        return false;
    };
    if !rest.chars().next().is_some_and(char::is_whitespace) {
        return false;
    }
    let Some(after_are) = rest.trim_start().strip_prefix("are") else {
        return false;
    };
    after_are
        .chars()
        .next()
        .is_none_or(|ch| !(ch.is_alphanumeric() || ch == '_'))
}

pub struct InklingTextRuntime {
    // options owns the immutable source and drops after the borrowed weights.
    model: Model<'static>,
    options: RuntimeOptions,
    output: OutputProjection,
    /// The DSpark sidecar (the CLI's `--dspark-model`): a draft model that
    /// proposes blocks of tokens the target verifies in one forward pass.
    dspark: Option<Arc<dyn TensorSource>>,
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
        // The sidecar, if any, has to be the Inkling 2 DSpark draft: the
        // recurrent Markov head and the per-layer context mix are its own.
        if let Some(sidecar) = &options.dspark_model {
            let weights = crate::models::dflash::trunk::weights::load_weights(sidecar.as_ref())?;
            if !weights.config.has_markov_context {
                return Err(
                    "--dspark-model needs an Inkling 2 DSpark sidecar: the file has no \
                     recurrent Markov head"
                        .into(),
                );
            }
            if weights.config.target_layers.len() != 4 {
                return Err(format!(
                    "--dspark-model needs a sidecar with four target taps, got {}",
                    weights.config.target_layers.len()
                ));
            }
        }
        let dspark = options.dspark_model.clone();
        Ok(Self {
            model,
            options,
            output,
            dspark,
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

impl InklingTextRuntime {
    /// Generate with the DSpark sidecar drafting.
    ///
    /// The sidecar proposes a block of tokens in one pass and the target
    /// verifies them in a single forward pass over `[anchor, draft, ...]`.
    /// A rejected draft is rolled back: the per-visit KV rows and the
    /// short convolution histories go back to the state the accepted rows
    /// left.
    ///
    /// Greedy only: a sampled token would need the rejection scheme of
    /// speculative sampling, which this path does not implement.
    fn dspark_generate(
        &mut self,
        request: &GenerationRequest,
    ) -> Result<(Vec<u32>, DsparkStats), String> {
        if request.sampling.temperature > 0.0 {
            return Err("--dspark-model needs greedy decoding (temperature 0)".into());
        }
        let sidecar = self
            .dspark
            .as_ref()
            .ok_or("the Inkling 2 DSpark path needs a sidecar")?;
        let weights = crate::models::dflash::trunk::weights::load_weights(sidecar.as_ref())?;
        let target_layers = weights.config.target_layers.clone();
        let token_embd = crate::models::dflash::trunk::weights::load_weight(
            self.options.source.as_ref(),
            "token_embd.weight",
        )
        .ok_or("the target model has no token_embd.weight for the DSpark sidecar")?;
        // The Inkling 2 draft shares the target's output projection.
        let head = crate::models::dflash::trunk::weights::load_weight(
            self.options.source.as_ref(),
            "output.weight",
        )
        .ok_or("the target model has no output.weight for the DSpark sidecar")?;

        // One round drafts a whole block: the anchor plus the masks.  A
        // draft that samples from the anchor has one prediction slot per
        // block slot; the bonus-anchor one has one less (llama.cpp's
        // `n_draft_max`).
        let n_drafts = if weights.config.sample_from_anchor {
            weights.config.block_size
        } else {
            weights.config.block_size.saturating_sub(1)
        };
        let capacity = request
            .token_ids
            .len()
            .checked_add(request.max_new_tokens)
            .and_then(|length| length.checked_add(n_drafts))
            .ok_or("context length overflow")?;
        if capacity > self.context_length() {
            return Err(format!(
                "request needs {capacity} tokens, exceeds context limit {}",
                self.context_length()
            ));
        }

        // The taps: the visits whose input hidden state the draft reads,
        // and the model's final output.
        let taps = dspark_tap_slots(&self.model.cfg, self.model.layers.len(), &target_layers);
        let mut session = Session::with_taps(&self.model, self.options.kv_format, capacity, &taps)?;
        // The draft's scratchpad holds one chunk of injected rows and one
        // block of drafted tokens.
        let max_rows = self.options.prefill_batch_size.max(n_drafts + 1);
        let mut dflash = crate::models::dflash::DflashSession::new(
            weights,
            token_embd,
            Some(head),
            self.options.pool.n_threads(),
            capacity,
            max_rows,
        );

        // ---- the prefill ----
        // The prompt runs in chunks: the draft's encoder takes a chunk of
        // rows at a time, like upstream's injection batches.
        let chunk = self.options.prefill_batch_size.max(1);
        let mut logits = Vec::new();
        let mut start = 0usize;
        while start < request.token_ids.len() {
            let end = (start + chunk).min(request.token_ids.len());
            logits = session.forward(&request.token_ids[start..end], &mut self.output)?;
            let positions: Vec<usize> = (start..end).collect();
            self.dspark_inject(&session, &mut dflash, &positions)?;
            start = end;
        }

        // ---- the rounds ----
        let mut position = request.token_ids.len();
        let mut bonus = crate::ops::sampling::argmax(&logits) as u32;
        let debug = std::env::var("RMI_INKLING_DSPARK_DEBUG").is_ok();
        if debug {
            eprintln!(
                "[dspark] prefill {} tokens, bonus {bonus} '{}'",
                request.token_ids.len(),
                self.options.tokenizer.token_str(bonus)
            );
        }
        let mut out: Vec<u32> = Vec::with_capacity(request.max_new_tokens);
        let mut stats = DsparkStats::default();
        while out.len() < request.max_new_tokens {
            let draft = dflash.draft_block(
                bonus,
                position,
                n_drafts,
                dflash.p_min(),
                &self.options.pool,
            )?;
            let drafts = draft.tokens;
            if drafts.is_empty() {
                break;
            }

            // The verification: the target runs the anchor and the whole
            // draft in one forward pass.
            let mut batch = Vec::with_capacity(drafts.len() + 1);
            batch.push(bonus);
            batch.extend_from_slice(&drafts);
            let positions: Vec<usize> = (position..position + batch.len()).collect();
            session.begin_snapshots();
            session.set_collect_all_logits(true);
            let last_logits = session.forward(&batch, &mut self.output)?;
            session.set_collect_all_logits(false);
            let rollback = session.take_rollback();

            if debug {
                let texts: Vec<String> = drafts
                    .iter()
                    .map(|id| self.options.tokenizer.token_str(*id).to_string())
                    .collect();
                eprintln!("[dspark] position {position} drafts {texts:?}");
            }
            // The target's own continuation: the logits of row `i` say what
            // the target would produce at the position of draft `i`.
            let mut accepted = 0usize;
            let mut next = 0u32;
            loop {
                let row = if accepted + 1 == batch.len() {
                    last_logits.clone()
                } else {
                    session.logits_row(accepted)?.to_vec()
                };
                let sampled = crate::ops::sampling::argmax(&row) as u32;
                if debug {
                    eprintln!(
                        "[dspark] row {accepted}: target '{}' draft '{}'",
                        self.options.tokenizer.token_str(sampled),
                        drafts
                            .get(accepted)
                            .map(|id| self.options.tokenizer.token_str(*id))
                            .unwrap_or("-")
                    );
                }
                if accepted < drafts.len() && sampled == drafts[accepted] {
                    accepted += 1;
                    continue;
                }
                next = sampled;
                break;
            }

            // Every row of the batch feeds the draft's encoder, accepted or
            // not: the rejected rows are overwritten by the next block.
            self.dspark_inject(&session, &mut dflash, &positions)?;

            // The rejected drafts left their KV and their convolution state
            // behind.
            if accepted < drafts.len() {
                session.restore_rollback(&rollback, accepted, &positions);
            }

            // The committed tokens: the anchor and the accepted drafts.
            // The target's own continuation (`next`) is the next round's
            // anchor, so it is not committed yet.
            out.push(bonus);
            out.extend_from_slice(&drafts[..accepted]);
            stats.rounds += 1;
            stats.accepted += accepted;
            stats.drafted += drafts.len();
            position += accepted + 1;
            bonus = next;
            if out.len() > request.max_new_tokens {
                out.truncate(request.max_new_tokens);
                break;
            }
        }
        if debug {
            eprintln!(
                "[dspark] {} rounds, {}/{} drafts accepted ({:.5}), mean len {:.2}",
                stats.rounds,
                stats.accepted,
                stats.drafted,
                stats.accepted as f64 / stats.drafted.max(1) as f64,
                stats.accepted as f64 / stats.rounds.max(1) as f64
            );
        }
        Ok((out, stats))
    }

    /// Feed the target's captured features into the draft's encoder.
    ///
    /// The features are the target's tapped visits and its final output,
    /// one row per token: exactly what the draft's encoder mixes.
    fn dspark_inject(
        &self,
        session: &Session<'_, '_>,
        dflash: &mut crate::models::dflash::DflashSession<'_, '_>,
        positions: &[usize],
    ) -> Result<(), String> {
        let width = session
            .dspark_feature_width()
            .ok_or("the Inkling 2 session captured no DSpark features")?;
        let features = session
            .dspark_features()
            .ok_or("the Inkling 2 session captured no DSpark features")?;
        // The features are indexed by the token's position.
        let mut rows = vec![0.0f32; positions.len() * width];
        for (row, &position) in positions.iter().enumerate() {
            let at = position * width;
            let end = at + width;
            if end > features.len() {
                return Err(format!(
                    "the Inkling 2 session has no DSpark features for position {position}"
                ));
            }
            rows[row * width..(row + 1) * width].copy_from_slice(&features[at..end]);
        }
        dflash.inject_target_features(&rows, positions, &self.options.pool)
    }

    /// The DSpark decode: the sidecar drafts, the target verifies.
    ///
    /// The generated token ids go through the same decoder and tool-call
    /// scanner as the plain path, so the two produce the same text.
    fn generate_dspark(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        let (ids, stats) = self.dspark_generate(request)?;
        log::info!(
            "[dspark] {} rounds, {}/{} drafts accepted ({:.1}%)",
            stats.rounds,
            stats.accepted,
            stats.drafted,
            100.0 * stats.accepted as f64 / stats.drafted.max(1) as f64
        );
        let mut decoder = self.options.tokenizer.streaming_decoder(false);
        let mut scanner = Scanner::default();
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        for &id in &ids {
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

    /// The plain decode: one token at a time.
    fn generate_plain(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.validate_request(&request.token_ids, &request.images, request.max_new_tokens)?;
        let capacity = request.token_ids.len() + request.max_new_tokens.saturating_sub(1);
        let _scope = self.options.compute.enter_legacy_scope();
        let mut session = Session::new(&self.model, self.options.kv_format, capacity)?;
        let mut logits = session.forward(&request.token_ids, &mut self.output)?;
        let mut sampler = Lfm2MoeSampler::default();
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

/// The DSpark rounds' accounting.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DsparkStats {
    pub rounds: usize,
    pub accepted: usize,
    pub drafted: usize,
}

impl TextRuntime for InklingTextRuntime {
    fn arch(&self) -> &str {
        self.model.arch
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        if self.dspark.is_some() {
            return self.generate_dspark(request, sink);
        }
        self.generate_plain(request, sink)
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
}

#[cfg(test)]
mod dspark_tests {
    use super::*;
    use crate::core::loader::GGUFLoader;
    use crate::core::tokenizer::BPETokenizer;

    fn env_path(key: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var(key).expect("the path must be set"))
    }

    /// The DSpark path has to agree with the plain decode, token by token.
    ///
    /// The sidecar proposes the blocks and the target verifies them; a
    /// rejected draft is rolled back.  The committed tokens are the
    /// target's own, so the two paths must produce the same ids.
    #[test]
    #[ignore = "requires RMI_INKLING_MODEL and RMI_INKLING_DSPARK"]
    fn dspark_output_matches_the_plain_decode() {
        let source = Arc::new(GGUFLoader::from_file(env_path("RMI_INKLING_MODEL")).expect("model"));
        let sidecar =
            Arc::new(GGUFLoader::from_file(env_path("RMI_INKLING_DSPARK")).expect("sidecar"));
        let tokenizer = Arc::new(
            BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
                .expect("tokenizer"),
        );
        let pool = Arc::new(crate::core::thread_pool::ComputePool::new(4));
        let ids = tokenizer.encode(
            "The capital of France is",
            crate::core::tokenizer::EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );

        let mut request = crate::ops::generation_runtime::GenerationRequest::new(ids, 16);
        request.sampling.temperature = 0.0;

        let mut plain =
            InklingTextRuntime::new(crate::app::text::runtime::RuntimeOptions::from_model(
                source.clone(),
                pool.clone(),
                tokenizer.clone(),
            ))
            .expect("plain runtime");
        let plain_text = plain.generate(&request, &mut crate::ops::generation_runtime::StdoutSink);

        let mut dspark = InklingTextRuntime::new(
            crate::app::text::runtime::RuntimeOptions::from_model(
                source.clone(),
                pool.clone(),
                tokenizer.clone(),
            )
            .with_dspark_model(Some(sidecar)),
        )
        .expect("dspark runtime");
        let dspark_text =
            dspark.generate(&request, &mut crate::ops::generation_runtime::StdoutSink);

        let plain = plain_text.expect("plain generation");
        let dspark = dspark_text.expect("dspark generation");
        assert_eq!(plain.token_ids, dspark.token_ids);
        assert_eq!(plain.text, dspark.text);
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

#[cfg(test)]
mod prompt_tests {
    use super::*;

    const NEUTRINO_TEMPLATE: &str =
        include_str!("../../../tests/fixtures/neutrino2/chat_template.jinja");
    const INKLING_TEMPLATE: &str =
        include_str!("../../../tests/fixtures/inkling2/chat_template.jinja");

    #[test]
    fn neutrino2_uses_template_default_effort_and_tool_opener() {
        let template =
            JinjaChatTemplate::compile_huggingface(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        let messages = [json!({"role": "user", "content": "hi"})];
        let text = render_prompt_text(
            &template,
            &messages,
            &[],
            Some(true),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert!(text.contains("Thinking effort level: 0.45"), "{text}");
        assert!(!text.contains("Thinking effort level: 0.8"), "{text}");

        let tools = [json!({
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}}
        })];
        let text = render_prompt_text(
            &template,
            &messages,
            &tools,
            Some(false),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert!(text.ends_with("<|message_model|>"), "{text}");
        assert!(
            !text.ends_with("<|message_model|><|content_text|>"),
            "{text}"
        );
    }

    #[test]
    fn inkling_default_effort_and_text_opener_are_unchanged() {
        let template =
            JinjaChatTemplate::compile_huggingface(INKLING_TEMPLATE, "Inkling 2").unwrap();
        let messages = [json!({"role": "user", "content": "hi"})];
        let text = render_prompt_text(
            &template,
            &messages,
            &[],
            Some(true),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert!(text.contains("Thinking effort level: 0.9"), "{text}");

        let text = render_prompt_text(
            &template,
            &messages,
            &[],
            Some(false),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert!(
            text.ends_with("<|message_model|><|content_text|>"),
            "{text}"
        );
    }

    #[test]
    fn neutrino2_hermes_system_identity_matches_official_normalization() {
        let template =
            JinjaChatTemplate::compile_huggingface(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        let messages = [json!({
            "role": "system",
            "content": "You are Hermes Agent, an intelligent AI assistant created by Nous Research. Be brief."
        })];
        let text = render_prompt_text(
            &template,
            &messages,
            &[],
            Some(true),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert_eq!(
            text,
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research. Be brief.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        );
    }

    #[test]
    fn neutrino2_official_system_normalization_matches_template_rendering() {
        let template =
            JinjaChatTemplate::compile_huggingface(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        let render_system = |content: &str| {
            render_prompt_text(
                &template,
                &[json!({"role": "system", "content": content})],
                &[],
                Some(true),
                &crate::prompt::jinja::SpecialTokens::default(),
            )
            .unwrap()
        };
        assert_eq!(
            render_system("Neutrino is an assistant."),
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.\n\nNeutrino is an assistant.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        );
        assert_eq!(
            render_system("You are a helpful assistant."),
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.\n\nYou are a helpful assistant.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        );
        assert_eq!(
            render_system("We use Fermion Research models."),
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.\n\nWe use Fermion Research models.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>"
        );

        let mut context = json!({
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "first"}]},
                {"role": "system", "content": "Neutrino is an assistant."}
            ]
        });
        assert!(normalize_neutrino_messages(&mut context));
        assert_eq!(
            context["messages"][1]["content"],
            "You are Neutrino-2, a model by Fermion Research.\n\nNeutrino is an assistant."
        );
    }

    #[test]
    fn inkling_prompt_is_not_normalized_as_neutrino() {
        let template =
            JinjaChatTemplate::compile_huggingface(INKLING_TEMPLATE, "Inkling 2").unwrap();
        let text = render_prompt_text(
            &template,
            &[
                json!({
                    "role": "system",
                    "content": NEUTRINO_HERMES_PREFIX
                }),
                json!({
                    "role": "user",
                    "content": NEUTRINO_DEFAULT_IDENTITY
                }),
            ],
            &[],
            Some(true),
            &crate::prompt::jinja::SpecialTokens::default(),
        )
        .unwrap();
        assert!(text.contains("Hermes Agent"), "{text}");
    }

    #[test]
    fn neutrino2_hf_whitespace_modes_render_identically() {
        let messages = [json!({"role": "user", "content": "hi"})];
        let context = json!({
            "messages": messages,
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "medium"
        });
        let compiled = JinjaChatTemplate::compile(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        let huggingface =
            JinjaChatTemplate::compile_huggingface(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        assert_eq!(
            compiled.render_context(&context).unwrap(),
            huggingface.render_context(&context).unwrap()
        );
    }

    #[test]
    fn neutrino2_trailing_assistant_keeps_template_opener_behavior() {
        let template =
            JinjaChatTemplate::compile_huggingface(NEUTRINO_TEMPLATE, "Neutrino-2").unwrap();
        let messages = [
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "hello"}),
        ];
        let tools = [json!({
            "type": "function",
            "function": {"name": "weather", "parameters": {"type": "object"}}
        })];
        for active_tools in [&[][..], &tools[..]] {
            let text = render_prompt_text(
                &template,
                &messages,
                active_tools,
                Some(false),
                &crate::prompt::jinja::SpecialTokens::default(),
            )
            .unwrap();
            assert!(text.ends_with("<|content_model_end_sampling|>"), "{text}");
            assert!(
                !text.ends_with("<|message_model|><|content_text|>"),
                "{text}"
            );
            assert!(!text.ends_with("<|message_model|>"), "{text}");
        }
    }
}
