use super::{http_tests::state, text_backend_routes, AppState, Backend};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, RankedSampling, TextRuntime, TokenSink,
};
use crate::prompt::jinja::JinjaChatTemplate;
use crate::BPETokenizer;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const ARCH: &str = crate::models::minicpm5_moe::ARCH;

type SamplingLog = Arc<Mutex<Vec<(usize, Option<f64>, Option<u64>)>>>;

struct FixtureRuntime {
    tokenizer: Arc<BPETokenizer>,
    reply: &'static str,
    sampling: SamplingLog,
}

impl TextRuntime for FixtureRuntime {
    fn arch(&self) -> &str {
        ARCH
    }

    fn context_length(&self) -> usize {
        1024
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.sampling.lock().unwrap().push((
            request.sampling.top_k,
            request.sampling.top_p,
            request.sampling.seed,
        ));
        let mut reply = GeneratedText {
            text: String::new(),
            token_ids: Vec::new(),
            finish: Finish::Eos,
        };
        // Every delimiter is split across chunks. CJK characters still reach
        // the parser as valid UTF-8, just like the real streaming tokenizer.
        for ch in self.reply.chars() {
            let mut bytes = [0; 4];
            let text = ch.encode_utf8(&mut bytes);
            reply.text.push_str(text);
            reply.token_ids.push(0);
            if sink.push_text(text) == Flow::Stop {
                reply.finish = Finish::Cancelled;
                break;
            }
        }
        Ok(reply)
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        let prompt = self.tokenizer.decode(&request.token_ids, true);
        assert!(prompt.starts_with("PINNED|"), "{prompt}");
        assert!(prompt.contains(r#""context": "ctx""#), "{prompt}");
        let mut logits = vec![0.0; self.tokenizer.vocab_size()];
        for (label, value) in [("A", 1.0), ("B", 2.0), ("C", 1.0), ("D", 3.0)] {
            logits[self.tokenizer.token_id(label).unwrap() as usize] = value;
        }
        Ok(logits)
    }
}

async fn serve(state: AppState) -> (String, tokio::task::JoinHandle<()>) {
    let text = state.model.text_backend().unwrap();
    let router = text_backend_routes(text).with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (url, server)
}

fn fixture(reply: &'static str, sampling: SamplingLog) -> AppState {
    let mut state = state();
    let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
        unreachable!();
    };
    text.arch = ARCH.into();
    text.compiled_chat_template = Arc::new(Some(
        JinjaChatTemplate::compile_huggingface(
            "PINNED|{% for m in messages %}{{ m.role }}|{{ m.content }}\n{% endfor %}",
            "MiniCPM5 HTTP fixture",
        )
        .unwrap(),
    ));
    text.runtime = Some(Mutex::new(Box::new(FixtureRuntime {
        tokenizer: text.tokenizer.clone(),
        reply,
        sampling,
    })));
    text.ranked_sampling = RankedSampling {
        top_k: Some(0),
        top_p: Some(0.75),
        seed: true,
    };
    state
}

async fn post(url: &str, path: &str, body: &Value) -> reqwest::Response {
    Client::new()
        .post(format!("{url}{path}"))
        .header("content-type", "application/json")
        .body(body.to_string())
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .unwrap()
}

async fn post_json(url: &str, path: &str, body: &Value) -> Value {
    let response = post(url, path, body).await.error_for_status().unwrap();
    serde_json::from_slice(&response.bytes().await.unwrap()).unwrap()
}

#[tokio::test]
async fn minicpm5_routes_count_text_and_use_runtime_for_jev() {
    let state = fixture("plain answer", Arc::default());
    let slot = Arc::clone(&state.generation_slot);
    let (url, server) = serve(state).await;
    let body = json!({"messages":[{"role":"user","content":"hello"}]});
    let count = post_json(&url, "/v1/messages/count_tokens", &body).await;
    let chat = post_json(&url, "/v1/chat/completions", &body).await;
    assert_eq!(chat["choices"][0]["message"]["content"], "plain answer");
    assert_eq!(count["input_tokens"], chat["usage"]["prompt_tokens"]);

    for path in ["/v1/messages/count_tokens", "/v1/chat/completions"] {
        let mut body = body.clone();
        body["modalities"] = json!(["text", "audio"]);
        assert_eq!(
            post(&url, path, &body).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    for path in ["/v1/jev/image", "/v1/jev/image_grouped"] {
        assert_eq!(
            post(&url, path, &body).await.status(),
            StatusCode::NOT_FOUND
        );
    }

    for (path, mut body, result, choice) in [
        (
            "/v1/jev/score",
            json!({"context":"ctx","questions":[{"text":"pick","options":["first","second"]}]}),
            "/results/0",
            "B",
        ),
        (
            "/v1/jev/grouped",
            json!({"context":"ctx","mode":"block_choice","questions":[{"text":"pick","groups":[
                {"label":"first","options":["a","b"]}, {"label":"second","options":["c","d"]}
            ]}]}),
            "/results/0/groups/1",
            "D",
        ),
    ] {
        let value = post_json(&url, path, &body).await;
        assert_eq!(value.pointer(result).unwrap()["choice"], choice);
        {
            let _permit = slot.clone().try_acquire_owned().unwrap();
            assert_eq!(
                post(&url, path, &body).await.status(),
                StatusCode::TOO_MANY_REQUESTS
            );
        }
        body["questions"] = json!([]);
        assert_eq!(
            post(&url, path, &body).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    server.abort();
}

fn chat_request() -> Value {
    json!({"messages":[{"role":"user","content":"look up a record"}],"tools":[
        {"type":"function","function":{"name":"lookup","parameters":{"type":"object",
            "properties":{"name":{"type":"string"},"count":{"type":"integer"}},
            "required":["name","count"]}}}
    ]})
}

#[tokio::test]
async fn minicpm5_fragmented_xml_has_the_same_arguments_in_json_and_sse() {
    let raw = concat!(
        r#"<function name="lookup"><param name="name"><![CDATA[猫 </param> </think><think>]]></param>"#,
        r#"<param name="count">2</param></function>"#,
    );
    let sampling = Arc::default();
    let (url, server) = serve(fixture(raw, Arc::clone(&sampling))).await;
    let mut body = chat_request();
    let value = post_json(&url, "/v1/chat/completions", &body).await;
    let choice = &value["choices"][0];
    let args = &choice["message"]["tool_calls"][0]["function"];
    let expected = json!({"name":"猫 </param> </think><think>","count":2});
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null());
    assert_eq!(args["name"], "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(args["arguments"].as_str().unwrap()).unwrap(),
        expected
    );

    body["top_p"] = json!(0.25);
    body["top_k"] = json!(32);
    body["seed"] = json!(42);
    body["stream"] = json!(true);
    let sse = post(&url, "/v1/chat/completions", &body)
        .await
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    let mut fragments = String::new();
    let mut names = Vec::new();
    let mut events = sse.lines().filter_map(|line| line.strip_prefix("data: "));
    let first: Value = serde_json::from_str(events.next().unwrap()).unwrap();
    assert_eq!(
        first["choices"][0]["delta"],
        json!({"role":"assistant","content":""})
    );
    let mut finished = false;
    for event in events {
        if event == "[DONE]" {
            assert!(finished);
            break;
        }
        let value: Value = serde_json::from_str(event).unwrap();
        let choice = &value["choices"][0];
        assert!(choice["delta"]["content"].is_null());
        finished |= choice["finish_reason"] == "tool_calls";
        let call = &choice["delta"]["tool_calls"][0];
        if !call.is_null() {
            assert_eq!(call["index"], 0);
            if let Some(name) = call["function"]["name"].as_str() {
                names.push(name.to_owned());
            }
            if let Some(fragment) = call["function"]["arguments"].as_str() {
                fragments.push_str(fragment);
            }
        }
    }
    assert!(sse.contains("data: [DONE]"));
    assert_eq!(names, ["lookup"]);
    assert_eq!(serde_json::from_str::<Value>(&fragments).unwrap(), expected);
    assert_eq!(
        *sampling.lock().unwrap(),
        [(0, None, None), (32, Some(0.25), Some(42))]
    );
    server.abort();
}

#[tokio::test]
async fn minicpm5_incomplete_xml_is_private_with_tools_and_literal_without_them() {
    let raw = r#"text<function name="lookup"><param name="name"><![CDATA[猫"#;
    let (url, server) = serve(fixture(raw, Arc::default())).await;
    let mut body = chat_request();
    body["stream"] = json!(true);
    let sse = post(&url, "/v1/chat/completions", &body)
        .await
        .text()
        .await
        .unwrap();
    assert!(sse.contains("truncated tool call"), "{sse}");
    assert!(!sse.contains("CDATA"), "{sse}");
    assert!(!sse.contains("tool_calls"), "{sse}");
    body["stream"] = json!(false);
    let response = post(&url, "/v1/chat/completions", &body).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    body.as_object_mut().unwrap().remove("tools");
    let value = post_json(&url, "/v1/chat/completions", &body).await;
    assert_eq!(value["choices"][0]["message"]["content"], raw);
    assert!(value["choices"][0]["message"]["tool_calls"].is_null());
    server.abort();
}

fn translation_fixture(reply: &'static str, sampling: SamplingLog) -> AppState {
    let mut state = fixture(reply, sampling);
    let Backend::Text(text) = Arc::get_mut(&mut state.model).unwrap() else {
        unreachable!()
    };
    text.arch = crate::models::confucius4_t3po::ARCH.into();
    state
}

#[tokio::test]
async fn confucius4_t3po_idle_sse_reader_releases_generation_slot() {
    let calls = Arc::default();
    let state = translation_fixture("Hi", Arc::clone(&calls));
    let slot = state.generation_slot.clone();
    let request = serde_json::from_value(json!({
        "direction": "zh2en", "chunks": vec!["好"; 12], "stream": true
    }))
    .unwrap();
    let response =
        super::translations::translate(super::State(state), Ok(super::Json(request))).await;
    assert_eq!(response.status(), StatusCode::OK);
    // Don't poll the SSE body. A slow reader must not keep the decoder locked.
    let _permit = tokio::time::timeout(Duration::from_secs(5), slot.acquire())
        .await
        .expect("generation slot held by the response body")
        .unwrap();
    assert_eq!(calls.lock().unwrap().len(), 12);
    drop(response);
}

#[tokio::test]
async fn confucius4_t3po_resume_preserves_ambiguous_word_boundaries() {
    let (url, server) = serve(translation_fixture("", Arc::default())).await;
    let path = "/v1/translations";
    let first = post_json(
        &url,
        path,
        &json!({
            "direction":"zh2en","chunks":["天气's","20°C"],"flush":false
        }),
    )
    .await;
    assert_eq!(first["pending"], "天气's20°C");
    assert_eq!(first["pending_breaks"], json!(["天气's".len()]));
    let mut next = json!({
        "direction":"zh2en","pending":first["pending"],"pending_breaks":first["pending_breaks"],
        "chunks":["上海"],"flush":false
    });
    let resumed = post_json(&url, path, &next).await;
    assert_eq!(resumed["events"], json!([{"type":"wait","source_units":8}]));
    assert_eq!(resumed["pending_breaks"], first["pending_breaks"]);
    for invalid in [json!([1]), json!([0]), json!([6, 3]), json!([99])] {
        next["pending_breaks"] = invalid;
        assert_eq!(
            post(&url, path, &next).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    server.abort();
}

#[tokio::test]
async fn confucius4_t3po_routes_preserve_state_and_reject_unknown_controls() {
    let state = translation_fixture("Hello!", Arc::default());
    let slot = state.generation_slot.clone();
    let (url, server) = serve(state).await;
    let path = "/v1/translations";
    let body = json!({"direction":"zh2en","chunks":["学 Ru","st"],"flush":false});
    let first = post_json(&url, path, &body).await;
    assert_eq!(first, json!({"events":[],"pending":"学 Rust","history":[]}));
    let next = json!({
        "direction":"zh2en","pending":first["pending"],
        "history":[["我","I"]],"chunks":["。"]
    });
    let reply = post_json(&url, path, &next).await;
    assert_eq!(
        reply["history"],
        json!([["我", "I"], ["学 Rust。", "Hello!"]])
    );
    assert_eq!(reply["pending"], "");
    let sse = post(
        &url,
        path,
        &json!({"direction":"en2zh","chunks":["Hello"],"stream":true}),
    )
    .await
    .text()
    .await
    .unwrap();
    assert!(
        sse.contains("\"type\":\"translation\"") && sse.contains("\"type\":\"done\""),
        "{sse}"
    );
    for invalid in [
        json!({}),
        json!({"direction":"zh2fr","chunks":["hi"]}),
        json!({"direction":"zh2en","chunks":["啊"],"max_tokens":0}),
        json!({"direction":"en2zh","chunks":["Hi"],"latency_mode":"fast"}),
    ] {
        assert_eq!(
            post(&url, path, &invalid).await.status(),
            StatusCode::BAD_REQUEST
        );
    }
    let _permit = slot.try_acquire().unwrap();
    assert_eq!(
        post(&url, path, &next).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    server.abort();
    let (url, server) = serve(fixture("answer", Arc::default())).await;
    assert_eq!(
        post(&url, path, &body).await.status(),
        StatusCode::NOT_FOUND
    );
    server.abort();
}

#[test]
fn confucius4_t3po_validates_chat_controls_before_streaming() {
    let state = translation_fixture("", Arc::default());
    let parse = |mut body: Value| {
        body["messages"] = json!([{"role":"user","content":"Hello"}]);
        body["max_tokens"] = json!(8);
        body["stream"] = json!(true);
        super::parse_request(&state, super::Protocol::Chat, &body, true)
    };
    let req = parse(json!({
        "min_tokens": 1, "logit_bias": {"151645": -0.5},
        "repetition_penalty": 1.0, "temperature": 0
    }))
    .unwrap();
    assert_eq!(req.controls.min_tokens, Some(1));
    assert_eq!(req.controls.logit_bias.unwrap()[&151645], -0.5);
    assert_eq!(req.controls.repetition_penalty, Some(1.0));
    assert_eq!(
        parse(json!({})).unwrap().controls.repetition_penalty,
        Some(1.05)
    );
    let defaults = parse(json!({"min_tokens":null,"logit_bias":null,"temperature":null})).unwrap();
    assert_eq!(defaults.temperature, 0.7);
    assert!(defaults.controls.logit_bias.is_none() && defaults.controls.min_tokens.is_none());
    for bad in [
        json!({"min_tokens":9}),
        json!({"min_tokens":-1}),
        json!({"logit_bias":{"-1":0.5}}),
        json!({"logit_bias":{"152065":0.5}}),
        json!({"logit_bias":{"150":-101}}),
        json!({"repetition_penalty":0}),
    ] {
        assert!(parse(bad).is_err());
    }
}
