use super::*;
use crate::core::tensor::{MetaValue, TensorInfo};
use std::collections::HashMap;

#[derive(Default)]
struct Source(HashMap<String, MetaValue>);

impl TensorSource for Source {
    fn metadata(&self, name: &str) -> Option<&MetaValue> {
        self.0.get(name)
    }
    fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
        None
    }
    fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
        None
    }
}

#[test]
fn only_official_qwen2_names_claim_simultaneous_translation() {
    let mut source = Source::default();
    source.0.insert(
        "general.architecture".into(),
        MetaValue::String("qwen2".into()),
    );
    for name in ["Qwen2.5", "Confucius4-R2T2", "Not-Confucius4-T3PO"] {
        source
            .0
            .insert("general.name".into(), MetaValue::String(name.into()));
        assert!(!matches_source(&source));
    }
    for name in ["Confucius4-T3PO", "Confucius4-SimulTrans"] {
        source
            .0
            .insert("general.name".into(), MetaValue::String(name.into()));
        assert!(matches_source(&source));
        assert_eq!(crate::app::text::text_arch(&source), ARCH);
        assert!(super::super::template_text::for_arch(ARCH).is_some());
        assert!(validate_source(&source).is_err());
    }
    source.0.insert(
        "general.architecture".into(),
        MetaValue::String("qwen3".into()),
    );
    assert!(!matches_source(&source));
}

#[test]
fn required_bias_is_checked_before_borrowing_weights() {
    struct Bias(TensorInfo, Vec<u8>);
    impl TensorSource for Bias {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == self.0.name).then_some(&self.0)
        }
        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            (name == self.0.name).then_some(&self.1)
        }
    }
    let key = "blk.0.attn_q.bias";
    let mut source = Bias(
        TensorInfo {
            name: key.into(),
            dims: vec![5120],
            ggml_type: GGMLType::F32,
            offset: 0,
        },
        vec![0; 5120 * 4],
    );
    assert!(validate_weights(&source)
        .unwrap_err()
        .contains("blk.0.attn_k.bias"));
    source.1.pop();
    assert!(validate_weights(&source).unwrap_err().contains(key));
    source.1.push(0);
    source.0.dims = vec![1024, 5];
    assert!(validate_weights(&source).unwrap_err().contains(key));
    source.0.dims = vec![5120];
    source.0.ggml_type = GGMLType::F16;
    source.1.truncate(5120 * 2);
    assert!(validate_weights(&source).unwrap_err().contains(key));
}

#[test]
fn bias_then_repetition_then_minimum_length() {
    let mut logits = vec![0.; VOCAB];
    logits[10] = 3.;
    logits[11] = -1.;
    let mut settings = crate::ops::generation_runtime::SamplingParams {
        min_tokens: 1,
        logit_bias: vec![(10, 1.), (11, -1.), (STOP[1], 100.)],
        repetition_penalty: 2.,
        ..Default::default()
    };
    let seen = HashMap::from([(10, 1), (11, 1)]);
    runtime::adjust(&mut logits, &settings, &seen, 0).unwrap();
    assert!((logits[10] - 2.).abs() < 1e-6 && (logits[11] + 4.).abs() < 1e-6);
    assert!(STOP.iter().all(|&i| logits[i as usize] == f32::MIN));
    logits.fill(0.);
    runtime::adjust(&mut logits, &settings, &seen, 1).unwrap();
    assert!((logits[STOP[1] as usize] - 100.).abs() < 1e-6);
    settings.logit_bias = vec![(VOCAB as u32, 0.)];
    assert!(runtime::adjust(&mut logits, &settings, &seen, 0).is_err());
}

#[test]
fn ranked_sampling_draws_from_the_retained_probability_mass() {
    let mut settings = crate::ops::generation_runtime::SamplingParams {
        temperature: 1.,
        top_k: 3,
        top_p: Some(0.85),
        ..Default::default()
    };
    // The retained weights are 6 and 3, so the boundary is 2/3.
    let logits = [1_f32.ln(), 3_f32.ln(), 6_f32.ln()];
    assert_eq!(runtime::sample(&logits, &settings, 0.64).unwrap(), 2);
    assert_eq!(runtime::sample(&logits, &settings, 0.70).unwrap(), 1);
    settings.top_k = 1;
    settings.top_p = Some(1.);
    assert_eq!(runtime::sample(&[0., 1., 1.], &settings, 0.75).unwrap(), 2);
    settings.temperature = 0.;
    assert_eq!(runtime::sample(&[0., 1., 1.], &settings, 0.75).unwrap(), 1);
    assert!(runtime::sample(&[f32::NAN], &settings, 0.).is_err());
}

#[test]
fn streaming_policy_preserves_pending_and_commits_once() {
    use translation::*;
    let mut session = Session::new("zh2en", "low").unwrap();
    let mut prompts = vec![];
    let mut answers = ["", "<TRANS> Try Rust¦now§<|im_end|>", ""].into_iter();
    for (input, expected) in [
        (Some("试试 Ru"), None),
        (Some("st"), None),
        (
            Some("。"),
            Some(serde_json::json!({"type":"wait","source_units":4})),
        ),
        (
            None,
            Some(
                serde_json::json!({"type":"translation","source":"试试 Rust。","text":"Try Rust｜now；","source_units":4}),
            ),
        ),
        (None, None),
        (
            Some("好"),
            Some(serde_json::json!({"type":"wait","source_units":1})),
        ),
    ] {
        let event = session
            .step(input, |message, settings| {
                prompts.push((message, settings));
                Ok(answers.next().unwrap().into())
            })
            .unwrap();
        assert_eq!(event.map(|e| serde_json::to_value(e).unwrap()), expected);
    }
    assert_eq!(prompts[0].0, prompts[1].0);
    assert_eq!(prompts[0].1.logit_bias.len(), 2);
    assert!(prompts[1].1.logit_bias.is_empty());
    assert_eq!(prompts[1].1.min_tokens, 1);
    assert!(prompts[2]
        .0
        .ends_with("<STREAMING_HISTORY>\n试试 Rust。¦Try Rust｜now；§\n\n<CURRENT_INPUT>\n好"));
    assert_eq!(session.pending(), "好");
}

#[test]
fn translation_thresholds_and_history_match_the_provider() {
    use translation::Session;
    for (text, forced, probed) in [
        (" ".to_owned(), false, false),
        ("中".repeat(19), false, true),
        ("中".repeat(20), true, true),
        ("中".repeat(199) + "a", true, true),
        ("中".repeat(198) + "a", false, false),
    ] {
        let mut session = Session::new("zh2en", "high").unwrap();
        let mut called = false;
        session
            .step(Some(&text), |_, settings| {
                called = true;
                assert_eq!(settings.min_tokens, usize::from(forced));
                assert_eq!(settings.logit_bias.is_empty(), forced);
                if !forced {
                    let [(151643, a), (151645, b)] = settings.logit_bias.as_slice() else {
                        panic!("expected both stop token biases")
                    };
                    assert!((a - 0.39).abs() < 1e-6 && (b - 0.4095).abs() < 1e-6);
                }
                Ok("< WAIT >".into())
            })
            .unwrap();
        assert_eq!(called, probed);
        assert_eq!(session.pending(), text);
    }
    let history = (0..32).map(|i| (i.to_string(), "a§".to_owned())).collect();
    let mut session = Session::new("en2zh", "native")
        .unwrap()
        .with_state(history, " look ", &[])
        .unwrap();
    session
        .step(Some("  at \t this "), |msg, params| {
            assert!(
                msg.contains("English-to-Chinese") && msg.contains("<STREAMING_HISTORY>\n2¦a；§")
            );
            assert!(msg.ends_with("<CURRENT_INPUT>\nlook at this"));
            assert!(params.logit_bias.is_empty());
            Ok("TRANS： 看这个".into())
        })
        .unwrap();
    assert_eq!(session.history.len(), 30);
    assert_eq!(
        session.history[29],
        ("look at this".into(), "看这个".into())
    );
}

#[test]
fn translation_cli_is_explicit_and_exclusive() {
    for (args, ok) in [
        ("--translate zh2en", true),
        ("--translate en2zh --latency-mode high --prompt Hello", true),
        ("--translate fr2de", false),
        ("--translate zh2en --temp 1", false),
        ("--translate zh2en --latency-mode fast", false),
        ("--translate zh2en --jev", false),
        ("--prompt text --thinking", false),
        ("--prompt text --temp invalid", false),
        ("--prompt text --repetition-penalty bad", false),
        ("--prompt text --latency-mode low", false),
        ("--translate zh2en --prompt", false),
        ("--translate zh2en --prompt --thinking", false),
        ("--prompt --gpu --translate en2zh", false),
        ("--translate zh2en --max-tokens 0", false),
    ] {
        let argv = format!("rmi --model m.gguf {args}")
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let check = |arch| {
            crate::app::parse_cli_options(&argv)
                .and_then(|opts| crate::app::text::validate_template_text_options(arch, &opts))
        };
        assert_eq!(check(ARCH).is_ok(), ok, "{args}");
        if ok {
            assert!(check("qwen2").is_err());
        }
    }
}

/// Offline replay against the *same* GGUF in llama.cpp. See tools/oracle/confucius4_t3po.
#[test]
#[ignore = "requires the 14B checkpoint and the provider fixtures"]
fn replay_reference() {
    use crate::compute::ComputePolicy;
    use crate::core::{scratchpad::KvFormat, thread_pool::ComputePool};
    use crate::format::ggufrs::ComponentRole;
    use crate::ops::generation_runtime::GenerationRequest;
    use crate::prompt::jinja::render_text_conversation;
    use std::{env, fs, path::PathBuf, sync::Arc, time::Instant};

    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        direction: String,
        source: String,
        history: Vec<(String, String)>,
        ids: Vec<u32>,
        replay: Vec<u32>,
    }
    let path = |key| PathBuf::from(env::var_os(key).unwrap());
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(path("T3PO_CASES")).unwrap()).unwrap();
    let out = path("T3PO_OUT");
    fs::create_dir_all(&out).unwrap();
    let policy = match env::var("T3PO_COMPUTE").unwrap().as_str() {
        "cpu" => ComputePolicy::Cpu,
        "auto" => ComputePolicy::Auto,
        "vulkan" => ComputePolicy::Vulkan,
        _ => panic!("bad compute policy"),
    };
    let kv = match env::var("T3PO_KV").unwrap().as_str() {
        "f16" => KvFormat::F16,
        "f32" => KvFormat::F32,
        _ => panic!("bad KV format"),
    };
    let _scope = policy.configure_cli().unwrap();
    crate::app::init_rayon_global_pool(8);
    let source: Arc<dyn TensorSource> =
        Arc::from(crate::open_model_source(&path("T3PO_MODEL"), ComponentRole::Llm).unwrap());
    let tokenizer =
        Arc::new(BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned()).unwrap());
    let template = Template.load_template(source.as_ref(), None).unwrap();
    for case in &cases {
        let session = translation::Session::new(&case.direction, "native")
            .unwrap()
            .with_state(case.history.clone(), "", &[])
            .unwrap();
        let user = session.message(&case.source);
        let ids = render_text_conversation(
            tokenizer.as_ref(),
            &template,
            Some("You are a helpful assistant."),
            &user,
            None,
        )
        .unwrap();
        assert_eq!(ids, case.ids, "{}", case.name);
    }
    let options = RuntimeOptions::from_model(source, Arc::new(ComputePool::new(8)), tokenizer)
        .with_compute(policy)
        .with_kv_format(kv)
        .with_threads(8)
        .with_max_context(1024)
        .with_prefill_batch_size(128);
    let mut runtime = Template.build_runtime(options).unwrap();
    for case in cases.into_iter().filter(|c| !c.replay.is_empty()) {
        let mut req = GenerationRequest::new(case.ids, 1);
        let mut times = vec![];
        for (i, token) in case.replay.into_iter().enumerate() {
            let started = Instant::now();
            let logits = runtime.logits(&req).unwrap();
            times.push(started.elapsed().as_secs_f64());
            assert_eq!(logits.len(), VOCAB);
            assert!(logits.iter().all(|v| v.is_finite()));
            fs::write(
                out.join(format!("{}.{i}.f32", case.name)),
                bytemuck::cast_slice(&logits),
            )
            .unwrap();
            req.token_ids.push(token);
        }
        fs::write(
            out.join(format!("{}.json", case.name)),
            serde_json::to_vec(&times).unwrap(),
        )
        .unwrap();
    }
}

/// Projection-only numerical check. It deliberately makes no full-model claim.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires projection.cpp fixtures and a Vulkan device"]
fn projection_formats() {
    use crate::compute::{
        linear::{LinearBinding, LinearExecutor, LinearMode},
        ComputePolicy, UsedBackend,
    };
    use crate::core::thread_pool::ComputePool;
    use crate::ops::kernel::{QuantizedTensor, Weight};
    use std::{env, fs, path::PathBuf, sync::Arc};
    let dir = PathBuf::from(env::var_os("T3PO_PROJECTION_DIR").unwrap());
    let x = fs::read(dir.join("x.f32")).unwrap();
    let x: &[f32] = bytemuck::cast_slice(&x);
    let batch = x.len() / 5120;
    assert!(matches!(batch, 1 | 128) && x.len() == batch * 5120);
    let pool = Arc::new(ComputePool::new(8));
    let mut failures = Vec::new();
    for &kind in MATRICES {
        let prefix = dir.join((kind as i32).to_string());
        let packed = fs::read(prefix.with_extension("bin")).unwrap();
        let (block, bytes) = kind.type_traits();
        assert_eq!(packed.len(), 5120 * 1024 / block * bytes);
        let expected = fs::read(prefix.with_extension("f32")).unwrap();
        let reference: &[f32] = bytemuck::cast_slice(&expected);
        assert_eq!(reference.len(), batch * 1024);
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(&packed, kind, 5120, 1024));
        for policy in [
            ComputePolicy::Cpu,
            ComputePolicy::Auto,
            ComputePolicy::Vulkan,
        ] {
            let _scope = policy.configure_cli().unwrap();
            let binding = LinearBinding {
                weight: &weight,
                mode: LinearMode::Prepared,
            };
            let mut exec = LinearExecutor::new_with_prepared_lowbit_device(
                policy,
                vec![binding],
                batch,
                pool.clone(),
            )
            .unwrap();
            let mut actual = vec![0.; reference.len()];
            let used = exec
                .run(exec.id(0).unwrap(), x, batch, &mut actual)
                .unwrap();
            if policy == ComputePolicy::Vulkan {
                assert_eq!(used, UsedBackend::Vulkan);
            }
            if policy == ComputePolicy::Cpu {
                assert_eq!(used, UsedBackend::Cpu);
            }
            let (mut rel_l2, mut cosine) = (0_f64, 1_f64);
            for (want, got) in reference.chunks_exact(1024).zip(actual.chunks_exact(1024)) {
                let (mut error, mut aa, mut bb, mut dot) = (0., 0., 0., 0.);
                for (&a, &b) in want.iter().zip(got) {
                    let (a, b) = (a as f64, b as f64);
                    error += (a - b).powi(2);
                    aa += a * a;
                    bb += b * b;
                    dot += a * b;
                }
                let (l2, cos) = ((error / aa).sqrt(), dot / (aa * bb).sqrt());
                assert!(l2.is_finite() && cos.is_finite(), "{kind:?} {policy:?}");
                rel_l2 = rel_l2.max(l2);
                cosine = cosine.min(cos);
            }
            println!("projection {kind:?} {policy:?} {used:?} {rel_l2:.9} {cosine:.9}");
            if !(rel_l2 <= 0.05 && cosine >= 0.998) {
                failures.push((kind, policy));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
