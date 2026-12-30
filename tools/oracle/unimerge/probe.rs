//! Capture production Qwen3.5 session logits without enabling token-major tracing.
use rust_model_inference::app;
use rust_model_inference::app::server::api::{protocol::Protocol, tools::build_prompt};
use rust_model_inference::compute::ComputePolicy;
use rust_model_inference::format::ggufrs::ComponentRole;
use rust_model_inference::models::hybrid::HybridTextModel;
use rust_model_inference::models::qwen35::Qwen35Session;
use rust_model_inference::prompt::jinja;
use rust_model_inference::{
    open_model_source, qwen_text_positions, BPETokenizer, ComputePool, EncodeOptions, GGMLType,
};
use std::{env, fs, path::Path, sync::Arc, time::Instant};

fn save(path: &Path, logits: &[f32]) {
    assert_eq!(logits.len(), 248320);
    assert!(logits.iter().all(|v| v.is_finite()));
    fs::write(
        path,
        logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let source = open_model_source(Path::new(&args[1]), ComponentRole::Llm).unwrap();
    let source = source.as_ref();
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned()).unwrap();
    assert_eq!(tokenizer.bos_id(), None);
    assert_eq!(tokenizer.eos_id(), Some(248046));
    if args.len() == 3 {
        let cases: Vec<serde_json::Value> =
            serde_json::from_slice(&fs::read(&args[2]).unwrap()).unwrap();
        for body in cases {
            let request = Protocol::Chat.parse(&body).unwrap();
            let (ids, images) = build_prompt(
                source,
                &tokenizer,
                "qwen35",
                &request.messages,
                &request.tools,
                &request.choice,
                request.enable_thinking,
                &Default::default(),
                None,
            )
            .unwrap();
            assert_eq!(
                images.len(),
                request
                    .messages
                    .iter()
                    .map(|m| m.images.len())
                    .sum::<usize>()
            );
            println!("{}", serde_json::to_string(&ids).unwrap());
        }
        return;
    }
    let dir = Path::new(&args[3]);
    let policy = match args[4].as_str() {
        "cpu" => ComputePolicy::Cpu,
        "auto" => ComputePolicy::Auto,
        "vulkan" => ComputePolicy::Vulkan,
        _ => panic!("expected cpu, auto or vulkan"),
    };
    let _scope = policy.configure_cli().unwrap();
    let gpu = (policy != ComputePolicy::Cpu)
        .then(rust_model_inference::ops::get_vulkan_context)
        .flatten();
    let submissions = || gpu.map_or(0, |ctx| ctx.submission_count());
    if args.get(5).is_some_and(|mode| mode == "video-jev") {
        let template = jinja::template_from_source(&|k| source.metadata(k).cloned())
            .unwrap()
            .unwrap();
        let question = app::JevQuestionInput {
            text: "What color appears last?".into(),
            options: vec!["Red".into(), "Blue".into()],
        };
        let questions = app::prepare_jev_questions(&[question], Some("A")).unwrap();
        let payload = app::jev_payload_json("Watch the clip.", &questions[0]).unwrap();
        let system = app::jev_system_prompt(app::JevMode::Binary);
        let user = format!("<0.2 seconds><|vision_start|><|video_pad|><|vision_end|><1.2 seconds><|vision_start|><|video_pad|><|vision_end|>{payload}");
        let ids = jinja::render_text_conversation(
            &tokenizer,
            &template,
            Some(system),
            &user,
            Some(false),
        )
        .unwrap();
        let expected: Vec<u32> =
            serde_json::from_slice(&fs::read(dir.join("video-jev.json")).unwrap()).unwrap();
        assert_eq!(
            jinja::expand_vision_placeholders(&ids, 248057, &[9, 9]).unwrap(),
            expected
        );
        let before = submissions();
        let (logits, _) = app::run_qwen35_family_multimodal_logits(
            source,
            Path::new(&args[2]),
            None,
            Some(&dir.join("video.mp4")),
            None,
            &payload,
            8,
            64,
            128,
            Some(system),
            Some(&template),
        )
        .unwrap();
        save(&dir.join(format!("{}.video-jev.f32", args[4])), &logits);
        println!("{}", submissions() - before);
        return;
    }
    let fixtures: Vec<(String, Vec<u32>)> =
        serde_json::from_slice(&fs::read(dir.join("tokens.json")).unwrap()).unwrap();
    for (text, expected) in fixtures {
        let ids = tokenizer.encode(
            &text,
            EncodeOptions {
                add_special: true,
                parse_special: true,
            },
        );
        assert_eq!(ids, expected, "{text:?}");
    }
    let oracle = fs::read_to_string(dir.join("text.txt")).unwrap();
    let mut lines = oracle.lines();
    let prompt: Vec<u32> = lines
        .next()
        .unwrap()
        .strip_prefix("prompt ")
        .unwrap()
        .split_whitespace()
        .map(|id| id.parse().unwrap())
        .collect();
    let steps: Vec<u32> = lines
        .map(|line| line.split_whitespace().nth(2).unwrap().parse().unwrap())
        .collect();
    assert!(!prompt.is_empty() && steps.len() >= 2);
    {
        let HybridTextModel::Qwen35(mut model) = HybridTextModel::from_source(source).unwrap()
        else {
            panic!("expected the Qwen3.5 trunk");
        };
        assert!(model.mtp.is_some());
        for layer in &model.layers {
            let up = layer.ffn_up.as_ref().unwrap();
            assert_eq!(
                up.kernel.rounds_bf16_input(),
                up.ggml_type == GGMLType::BF16
            );
        }
        let mut session = Qwen35Session::new_with_compute(
            &mut model,
            1024,
            128,
            Arc::new(ComputePool::new(8)),
            policy,
        )
        .unwrap();
        let before = submissions();
        let start = Instant::now();
        let mut logits = session
            .step_with_tokens(&prompt, &qwen_text_positions(prompt.len()))
            .unwrap();
        let prefill = start.elapsed().as_secs_f64();
        let mut decode = 0.0;
        for (step, token) in steps.iter().enumerate() {
            save(&dir.join(format!("actual.{step}.f32")), &logits);
            if step + 1 < steps.len() {
                let pos = prompt.len() + step;
                let start = Instant::now();
                logits = session
                    .step_with_tokens(&[*token], &[[pos, pos, pos, 0]])
                    .unwrap();
                decode += start.elapsed().as_secs_f64();
            }
        }
        println!("text {prefill} {decode} {}", submissions() - before);
    }
    let image = dir.join("red.png");
    let video = dir.join("video.mp4");
    for (name, picture, clip, prompt) in [
        (
            "image",
            Some(image.as_path()),
            None,
            "What color is the image? Answer with one word.",
        ),
        (
            "video",
            None,
            Some(video.as_path()),
            "What color appears last? Answer with one word.",
        ),
    ] {
        let before = submissions();
        let (logits, _) = app::run_qwen35_family_multimodal_logits(
            source,
            Path::new(&args[2]),
            picture,
            clip,
            None,
            prompt,
            8,
            64,
            128,
            None,
            None,
        )
        .unwrap();
        save(&dir.join(format!("actual.{name}.f32")), &logits);
        println!("{name} {}", submissions() - before);
    }
}
