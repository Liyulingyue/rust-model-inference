use rust_model_inference::prompt::jinja::JinjaChatTemplate;
use rust_model_inference::{BPETokenizer, EncodeOptions, GGUFLoader};
use serde_json::json;

const TEMPLATE: &str = include_str!("fixtures/neutrino2/chat_template.jinja");

fn render(context: serde_json::Value) -> String {
    JinjaChatTemplate::compile_huggingface(TEMPLATE, "Neutrino-2")
        .unwrap()
        .render_context(&context)
        .unwrap()
}

#[test]
fn neutrino2_template_matches_official_plain_and_effort_fixtures() {
    assert_eq!(
        render(json!({
            "messages": [{"role": "user", "content": "The capital of France is"}],
            "tools": [],
            "add_generation_prompt": true
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>\
         <|message_user|><|content_text|>The capital of France is<|end_message|>"
    );
    assert_eq!(
        render(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "low"
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>"
    );
    assert_eq!(
        render(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "medium",
            "enable_thinking": false
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|><|message_model|><|content_text|>"
    );
}

#[test]
fn neutrino2_template_renders_developer_parts_like_official() {
    assert_eq!(
        render(json!({
            "messages": [
                {"role": "developer", "content": [{"type": "text", "text": "You are Neutrino-2. Be exact."}]},
                {"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}]}
            ],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "low"
        })),
        "<|message_system|><|content_text|>You are Neutrino-2. Be exact.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
         <|message_user|><|content_text|>What is 2+2?<|end_message|>"
    );
    assert_eq!(
        render(json!({
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Be exact."}]},
                {"role": "user", "content": "hi"}
            ],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "medium"
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Be exact.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>"
    );
}

#[test]
fn neutrino2_template_renders_tools_and_history_like_official() {
    let weather = json!({
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}}
            }
        }
    });
    let declaration = "<|message_system|>tool_declare<|content_xml|>\
        [{\"description\":\"Get weather\",\"name\":\"weather\",\"parameters\":\
        {\"properties\":{\"city\":{\"type\":\"string\"}},\"type\":\"object\"},\
        \"type\":\"function\"}]<|end_message|>";
    let expected = [
        declaration,
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>",
        "<|message_user|><|content_text|>weather in Beijing<|end_message|>",
        "<|message_model|>weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"city\":\"北京\"}}<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|message_tool|>weather<|content_text|>晴 25C<|end_message|>",
    ]
    .concat();
    assert_eq!(
        render(json!({
            "messages": [
                {"role": "user", "content": "weather in Beijing"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": {"city": "北京"}}
                }]},
                {"role": "tool", "content": "晴 25C", "tool_call_id": "call_1"}
            ],
            "tools": [weather],
            "add_generation_prompt": true,
            "reasoning_effort": "medium"
        })),
        expected
    );
    assert_eq!(
        render(json!({
            "messages": [{"role": "user", "content": "weather"}],
            "tools": [{"type": "function", "function": {
                "name": "weather",
                "parameters": {"type": "object", "properties": {}}
            }}],
            "add_generation_prompt": true,
            "reasoning_effort": "medium",
            "enable_thinking": false
        })),
        "<|message_system|>tool_declare<|content_xml|>\
         [{\"description\":\"\",\"name\":\"weather\",\"parameters\":\
         {\"properties\":{},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>\
         <|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_user|><|content_text|>weather<|end_message|>\
         <|message_model|><|content_text|>"
    );
}

#[test]
fn neutrino2_template_renders_reasoning_and_mixed_parts_like_official() {
    assert_eq!(
        render(json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "answer", "reasoning_content": "thought"}
            ],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "medium"
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>\
         <|message_user|><|content_text|>hi<|end_message|>\
         <|message_model|><|content_thinking|>thought<|end_message|>\
         <|message_model|><|content_text|>answer<|end_message|>\
         <|content_model_end_sampling|>"
    );
    assert_eq!(
        render(json!({
            "messages": [{"role": "user", "content": ["hello ", {"type": "text", "text": "world"}]}],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "medium"
        })),
        "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>\
         <|message_user|><|content_text|>hello <|end_message|>\
         <|message_user|><|content_text|>world<|end_message|>"
    );
}

#[test]
fn neutrino2_template_rejects_invalid_effort_and_content() {
    let template = JinjaChatTemplate::compile_huggingface(TEMPLATE, "Neutrino-2").unwrap();
    let error = template
        .render_context(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "add_generation_prompt": true,
            "reasoning_effort": "impossible"
        }))
        .unwrap_err();
    assert!(error.contains("Unknown reasoning_effort"), "{error}");

    let error = template
        .render_context(&json!({
            "messages": [{"role": "user", "content": [{"type": "audio", "data": "x"}]}],
            "tools": [],
            "add_generation_prompt": true
        }))
        .unwrap_err();
    assert!(error.contains("does not accept audio"), "{error}");
}

#[test]
#[ignore = "set RMI_NEUTRINO_GGUF to a converted Neutrino-2 GGUF"]
fn neutrino2_tokenizer_matches_official_fixtures() {
    let path = std::env::var("RMI_NEUTRINO_GGUF").expect("RMI_NEUTRINO_GGUF is required");
    let loader = GGUFLoader::from_file(&path).expect("load Neutrino-2 GGUF");
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| loader.metadata(key).cloned()).unwrap();
    assert_eq!(tokenizer.vocab_size(), 200_058);
    assert_eq!(tokenizer.eos_id(), Some(200_006));
    let cases: &[(&str, &[u32])] = &[
        (
            "The capital of France is",
            &[371, 151451, 149879, 151194, 149884],
        ),
        (
            "  中文 Ελληνικά can't e\u{301} 12345 <|message_model|><|content_text|>",
            &[
                220, 220, 114903, 151001, 110549, 5367, 82530, 149951, 6, 83, 174962, 220, 70904,
                68358, 220, 200001, 200004,
            ],
        ),
    ];
    for &(text, expected) in cases {
        assert_eq!(
            tokenizer.encode(
                text,
                EncodeOptions {
                    add_special: false,
                    parse_special: true,
                },
            ),
            expected,
            "{text:?}"
        );
    }
}
