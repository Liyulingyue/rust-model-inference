//! Inkling 2 的 assistant 消息语法。
//!
//! 官方 chat template（Thinking Machines 发布的 `chat_template.jinja`，与 GGUF
//! 里内嵌的模板逐字节相同）把一次 assistant 输出渲染成三段里的任意组合：
//!
//! ```text
//! <|message_model|><|content_thinking|>…<|end_message|>
//! <|message_model|><|content_text|>…<|end_message|>
//! <|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>
//! ```
//!
//! 第三段是工具调用：`<|message_model|>` 之后是工具名（普通文本，不是标记），
//! 再是 `<|content_invoke_tool_json|>`，然后是 `{"name":…,"args":{…}}`，
//! 最后 `<|end_message|>` 收尾。正文与思考段都以标记开头，所以「标记之间
//! 的裸文本」只能是工具名 —— 这是把工具调用和正文区分开的唯一依据。
//!
//! 标记本身是词表里的特殊 token（`<|message_model|>` = 200001、
//! `<|content_invoke_tool_json|>` = 200049 …），解码器默认不渲染它们，
//! 所以这里在 token 层识别，工具调用不会漏进用户可见的文本。

use serde_json::Value;

/// `<|message_model|>`：一次 assistant 输出的开头。
pub const MESSAGE_MODEL: &str = "<|message_model|>";
/// `<|content_thinking|>`：思考正文。
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
/// `<|content_text|>`：普通正文。
pub const CONTENT_TEXT: &str = "<|content_text|>";
/// `<|content_invoke_tool_json|>`：工具调用 JSON 的开头。
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// `<|end_message|>`：一段内容的结尾。
pub const END_MESSAGE: &str = "<|end_message|>";

/// 扫描器产出的事件。
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// 要交给用户的文本。
    Text(String),
    /// 思考块开始。
    ThinkStart,
    /// 思考块结束。
    ThinkEnd,
    /// 模型请求调用一个工具。
    ToolCall { name: String, arguments: Value },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum State {
    /// 普通文本。
    #[default]
    Body,
    /// 刚收到 `<|message_model|>`，后面可能是工具名。
    Named,
    /// 思考正文。
    Thinking,
    /// `<|content_text|>` 之后的正文。
    Content,
    /// 工具调用的 JSON。
    Tool,
}

/// Inkling 2 消息语法扫描器。
///
/// 运行时把解码后的文本和特殊标记分别喂进来，扫描器把两者还原成
/// 「思考 / 正文 / 工具调用」三类事件。
#[derive(Debug, Default)]
pub struct Scanner {
    state: State,
    /// `<|message_model|>` 之后的候选工具名。
    name: String,
    /// 工具调用 JSON。
    json: String,
    /// `<|content_invoke_tool_json|>` 之前的工具名。
    tool_name: String,
}

impl Scanner {
    /// 这个字面量是不是扫描器认识的标记？
    pub fn is_marker(literal: &str) -> bool {
        matches!(
            literal,
            MESSAGE_MODEL
                | CONTENT_THINKING
                | CONTENT_TEXT
                | CONTENT_INVOKE_TOOL_JSON
                | END_MESSAGE
        )
    }

    /// 处理一个特殊标记。
    pub fn marker(&mut self, literal: &str) -> Result<Vec<Event>, String> {
        let mut events = Vec::new();
        match literal {
            MESSAGE_MODEL => {
                self.flush_name(&mut events);
                self.state = State::Named;
            }
            CONTENT_THINKING => {
                self.flush_name(&mut events);
                if self.state != State::Thinking {
                    events.push(Event::ThinkStart);
                }
                self.state = State::Thinking;
            }
            CONTENT_TEXT => {
                self.flush_name(&mut events);
                if self.state == State::Thinking {
                    events.push(Event::ThinkEnd);
                }
                self.state = State::Content;
            }
            CONTENT_INVOKE_TOOL_JSON => {
                self.tool_name = std::mem::take(&mut self.name);
                self.json.clear();
                self.state = State::Tool;
            }
            END_MESSAGE => {
                match self.state {
                    State::Thinking => events.push(Event::ThinkEnd),
                    State::Tool => events.push(self.parse_tool()?),
                    State::Named => self.flush_name(&mut events),
                    _ => {}
                }
                self.state = State::Body;
            }
            _ => {}
        }
        Ok(events)
    }

    /// 处理一段普通文本。
    pub fn text(&mut self, chunk: &str) -> Vec<Event> {
        if chunk.is_empty() {
            return Vec::new();
        }
        match self.state {
            // 工具名要等到 `<|content_invoke_tool_json|>` 才算数，先攒着。
            State::Named => {
                self.name.push_str(chunk);
                Vec::new()
            }
            // 工具 JSON 要攒到 `<|end_message|>` 才能解析。
            State::Tool => {
                self.json.push_str(chunk);
                Vec::new()
            }
            _ => vec![Event::Text(chunk.to_string())],
        }
    }

    /// 生成结束：把没闭合的状态收尾。
    ///
    /// 未闭合的思考块**不**补 `</think>`：模型被预算截断时，思考块就是
    /// 没闭合的，服务端靠这一点把思考内容当作「没有答案」的兜底交回。
    pub fn finish(&mut self) -> Result<Vec<Event>, String> {
        if self.state == State::Tool {
            return Err("Inkling 2 tool call was truncated at the end of the generation".into());
        }
        let mut events = Vec::new();
        self.flush_name(&mut events);
        self.state = State::Body;
        Ok(events)
    }

    /// 攒着的工具名不是工具调用，按普通文本吐出。
    fn flush_name(&mut self, events: &mut Vec<Event>) {
        if !self.name.is_empty() {
            let name = std::mem::take(&mut self.name);
            events.push(Event::Text(name));
        }
    }

    /// 解析工具调用：模板写的是 `{"name":…,"args":{…}}`。
    fn parse_tool(&self) -> Result<Event, String> {
        let value: Value = serde_json::from_str(self.json.trim())
            .map_err(|error| format!("Inkling 2 tool call is not valid JSON: {error}"))?;
        let call = value
            .as_object()
            .ok_or("Inkling 2 tool call must be a JSON object")?;
        let args = call
            .get("args")
            .and_then(Value::as_object)
            .ok_or("Inkling 2 tool call must carry an \"args\" object")?;
        let name = match (
            self.tool_name.is_empty(),
            call.get("name").and_then(Value::as_str),
        ) {
            (true, Some(name)) => name.to_string(),
            (true, None) => {
                return Err("Inkling 2 tool call is missing its function name".into());
            }
            (false, Some(name)) if name != self.tool_name => {
                return Err(format!(
                    "Inkling 2 tool call name mismatch: {name} in the payload, {} in the header",
                    self.tool_name
                ));
            }
            (false, _) => self.tool_name.clone(),
        };
        Ok(Event::ToolCall {
            name,
            arguments: Value::Object(args.clone()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(parts: &[&str]) -> Vec<Event> {
        let mut scanner = Scanner::default();
        let mut events = Vec::new();
        for part in parts {
            if Scanner::is_marker(part) {
                events.extend(scanner.marker(part).unwrap());
            } else {
                events.extend(scanner.text(part));
            }
        }
        events.extend(scanner.finish().unwrap());
        events
    }

    #[test]
    fn plain_text_passes_through() {
        assert_eq!(scan(&["Blue."]), vec![Event::Text("Blue.".to_string())]);
    }

    #[test]
    fn thinking_block_maps_to_think_markers() {
        assert_eq!(
            scan(&[
                MESSAGE_MODEL,
                CONTENT_THINKING,
                "hmm",
                END_MESSAGE,
                CONTENT_TEXT,
                "hi",
                END_MESSAGE
            ]),
            vec![
                Event::ThinkStart,
                Event::Text("hmm".to_string()),
                Event::ThinkEnd,
                Event::Text("hi".to_string()),
            ]
        );
    }

    #[test]
    fn tool_call_is_recognised() {
        assert_eq!(
            scan(&[
                MESSAGE_MODEL,
                "weather",
                CONTENT_INVOKE_TOOL_JSON,
                "{\"name\":\"weather\",\"args\":{\"city\":\"北京\"}}",
                END_MESSAGE,
            ]),
            vec![Event::ToolCall {
                name: "weather".to_string(),
                arguments: serde_json::json!({"city": "北京"}),
            }]
        );
    }

    #[test]
    fn tool_call_json_may_be_split_across_chunks() {
        assert_eq!(
            scan(&[
                MESSAGE_MODEL,
                "weather",
                CONTENT_INVOKE_TOOL_JSON,
                "{\"name\":\"weather\",",
                "\"args\":{\"city\":\"北京\"}}",
                END_MESSAGE,
            ]),
            vec![Event::ToolCall {
                name: "weather".to_string(),
                arguments: serde_json::json!({"city": "北京"}),
            }]
        );
    }

    #[test]
    fn text_between_message_tags_is_not_a_tool_call() {
        // `<|message_model|>` 后面跟的是正文标记：攒下的文本按正文吐出。
        assert_eq!(
            scan(&[MESSAGE_MODEL, CONTENT_TEXT, "hi", END_MESSAGE]),
            vec![Event::Text("hi".to_string())]
        );
    }

    #[test]
    fn truncated_tool_call_is_an_error() {
        let mut scanner = Scanner::default();
        scanner.marker(MESSAGE_MODEL).unwrap();
        scanner.marker(CONTENT_INVOKE_TOOL_JSON).unwrap();
        scanner.text("{\"name\":\"weather\"");
        assert!(scanner.finish().is_err());
    }

    #[test]
    fn mismatched_tool_name_is_an_error() {
        let mut scanner = Scanner::default();
        scanner.marker(MESSAGE_MODEL).unwrap();
        scanner.text("weather");
        scanner.marker(CONTENT_INVOKE_TOOL_JSON).unwrap();
        scanner.text("{\"name\":\"clock\",\"args\":{}}");
        assert!(scanner.marker(END_MESSAGE).is_err());
    }
}
