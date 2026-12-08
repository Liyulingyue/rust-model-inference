use super::*;
use crate::compute::ComputePolicy;
#[test]
fn rope_shares_spatial_phases_and_leaves_text_positions_unchanged() {
    let mut input: Vec<_> = (0..5 * HIDDEN).map(|i| (i % 2 == 0) as u8 as f32).collect();
    dit::rope(&mut input, (2, 2, 4));
    for token in 0..5 {
        for head in input[token * HIDDEN..(token + 1) * HIDDEN].chunks_exact(128) {
            for (start, position) in [
                (0, 0.),
                (44, (token / 2) as f64 * 0.5),
                (86, (token % 2) as f64 * 0.5),
            ] {
                let pairs = if start == 0 { 22 } else { 21 };
                for pair in 0..pairs {
                    let angle = if token == 4 {
                        0.
                    } else {
                        position / 10000f64.powf(pair as f64 / pairs as f64)
                    };
                    let (s, c) = angle.sin_cos();
                    assert!((head[start + 2 * pair] - c as f32).abs() < 1e-7);
                    assert!((head[start + 2 * pair + 1] - s as f32).abs() < 1e-7);
                }
            }
        }
    }
}
#[test]
fn loader_rejects_invalid_contract_shape_type_and_payload() {
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo};
    struct Source {
        architecture: MetaValue,
        contract: MetaValue,
        info: Option<TensorInfo>,
    }
    impl TensorSource for Source {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            match key {
                "general.architecture" => Some(&self.architecture),
                "pjit.contract" => Some(&self.contract),
                _ => None,
            }
        }
        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.info.as_ref().filter(|info| info.name == name)
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            Some(&[])
        }
    }
    let source = |dims, kind, contract| {
        Arc::new(Source {
            architecture: MetaValue::String("pjit".into()),
            contract: MetaValue::Uint32(contract),
            info: Some(TensorInfo {
                name: "patch_embed.proj1.weight".into(),
                dims,
                ggml_type: kind,
                offset: 0,
            }),
        })
    };
    for (dims, kind, contract, message) in [
        (vec![3072, 1024], GGMLType::F32, 2, "contract 1"),
        (vec![32, 1024], GGMLType::F32, 1, "Invalid tensor"),
        (vec![3072, 1024], GGMLType::I8, 1, "Invalid tensor"),
        (vec![3072, 1024], GGMLType::Q8_0, 1, "data length"),
    ] {
        let error = PjitDit::load(source(dims, kind, contract), 1)
            .err()
            .unwrap();
        assert!(error.contains(message), "{error}");
    }
}
#[test]
fn parallel_attention_preserves_head_and_token_order() {
    let input: Vec<_> = (0..3 * 23 * 128)
        .map(|i| ((i % 31) as f32 - 15.) / 11.)
        .collect();
    let spec = crate::ops::nn::AttentionSpec {
        query_tokens: 3,
        key_tokens: 3,
        query_heads: 23,
        key_value_heads: 23,
        head_dim: 128,
        causal: false,
        scale: 1. / 128f32.sqrt(),
    };
    let expected = crate::ops::nn::attention_on_cpu(&input, &input, &input, spec).unwrap();
    for threads in [1, 4] {
        assert_eq!(
            dit::cpu_attention(&input, &input, &input, spec, &ComputePool::new(threads)).unwrap(),
            expected
        );
    }
}
#[test]
#[ignore = "requires RMI_PJIT_TEXT and RMI_PJIT_TOKENS JSON fixtures"]
fn pjit_released_tokenizer_matches_official() {
    let source = crate::format::ggufrs::open_model_source(
        std::path::Path::new(&std::env::var("RMI_PJIT_TEXT").unwrap()),
        crate::format::ggufrs::ComponentRole::Llm,
    )
    .unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(std::env::var("RMI_PJIT_TOKENS").unwrap()).unwrap())
            .unwrap();
    for case in cases {
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(
            caption_ids(source.as_ref(), case["prompt"].as_str().unwrap()).unwrap(),
            expected
        );
    }
}
#[test]
fn sampling_timesteps_match_pinned_torch_linspace() {
    let expected = [
        1000, 980, 960, 940, 920, 900, 880, 860, 840, 820, 800, 780, 760, 740, 720, 700, 680, 660,
        640, 620, 600, 580, 560, 540, 520, 500, 480, 459, 440, 420, 399, 380, 359, 340, 320, 299,
        280, 260, 240, 220, 199, 179, 160, 140, 120, 99, 80, 60, 40, 20,
    ];
    assert_eq!(
        (0..50)
            .map(|i| (sampling_time(i, 50) * 1000.) as usize)
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(sampling_time(50, 50), 0.);
}
#[test]
fn pixel_patch_order_and_crop_round_trip() {
    let pixels: Vec<_> = (0..3 * 33 * 35).map(|i| i as f32).collect();
    let patches = patchify(&pixels, 35, 33);
    let mut interleaved = vec![0.0; 4 * 3072];
    for p in 0..4 {
        for c in 0..3 {
            for i in 0..1024 {
                interleaved[p * 3072 + i * 3 + c] = patches[p * 3072 + c * 1024 + i];
            }
        }
    }
    assert_eq!(unpatchify(&interleaved, 35, 33), pixels);
}
#[test]
fn options_reject_unbounded_shapes_and_nonfinite_guidance() {
    let mut options = PjitOptions::default();
    options.width = usize::MAX;
    assert!(options.validate().is_err());
    options = PjitOptions::default();
    options.guidance = f32::NAN;
    assert!(options.validate().is_err());
    options = PjitOptions::default();
    options.steps = 0;
    assert!(options.validate().is_err());
}
#[test]
fn apg_is_orthogonal_and_clips_norm() {
    let cond = [1., 0., 0.];
    let other = [1., -100., 0.];
    let mut momentum = vec![0.; 3];
    let guided = apg(&cond, &other, &mut momentum, 2.0);
    assert_eq!(momentum, vec![0., 100., 0.]);
    assert!((guided[0] - 1.).abs() < 1e-6);
    assert!((guided[1] - 20.).abs() < 1e-5);
    assert!(apg(&[0.; 3], &[0.; 3], &mut vec![0.; 3], 15.)
        .iter()
        .all(|x| x.is_finite()));
    // Pinned official APG, with nonzero momentum and active norm clipping.
    let mut momentum = [-0.4382, 1.3445, -3.1212, 4.4567, -0.05287, 1.67458];
    let actual = apg(
        &[1.2345, -0.4321, 2.3456, -3.4567, 0.01637, -0.29871],
        &[0.9876, 0.3456, -1.7654, 2.1212, -0.9763, 0.0198],
        &mut momentum,
        15.,
    );
    for (actual, expected) in actual.iter().zip([
        -31.858047, -9.836471, 10.436587, -7.596448, 13.149012, -11.299533,
    ]) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
}
#[test]
fn text_template_disables_thinking() {
    assert_eq!(
        render_caption("猫"),
        "<|im_start|>user\n猫<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
}
#[test]
#[ignore = "requires RMI_PJIT_GGUF, RMI_PJIT_FIXTURE directory; writes only requested fixture outputs"]
fn pjit_released_dit_matches_fixture() {
    let path = std::env::var("RMI_PJIT_GGUF").unwrap();
    let root = std::path::PathBuf::from(std::env::var("RMI_PJIT_FIXTURE").unwrap());
    let spec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("input.json")).unwrap()).unwrap();
    let read = |name: &str| {
        std::fs::read(root.join(name))
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let source = Arc::from(
        crate::format::ggufrs::open_model_source(
            std::path::Path::new(&path),
            crate::format::ggufrs::ComponentRole::Llm,
        )
        .unwrap(),
    );
    let dit = PjitDit::load(source, 8).unwrap();
    let policy = match std::env::var("RMI_PJIT_COMPUTE").as_deref() {
        Ok("vulkan") => ComputePolicy::Vulkan,
        Ok("auto") => ComputePolicy::Auto,
        _ => ComputePolicy::Cpu,
    };
    let _scope = policy.configure_cli().unwrap();
    let started = std::time::Instant::now();
    let mut session = dit.session().unwrap();
    eprintln!(
        "PJIT_SESSION_SECONDS={:.6}",
        started.elapsed().as_secs_f64()
    );
    let image = read("image.f32");
    let text = read("text.f32");
    let repeats = std::env::var("RMI_PJIT_REPEAT")
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(1);
    assert!((1..=100).contains(&repeats));
    let mut output = Vec::new();
    for iteration in 0..repeats {
        let started = std::time::Instant::now();
        output = session
            .predict(
                &image,
                spec["width"].as_u64().unwrap() as usize,
                spec["height"].as_u64().unwrap() as usize,
                &text,
                spec["timestep"].as_u64().unwrap() as usize,
            )
            .unwrap();
        eprintln!(
            "PJIT_PREDICT_SECONDS[{iteration}]={:.6}",
            started.elapsed().as_secs_f64()
        );
    }
    let out = std::env::var("RMI_PJIT_OUTPUT").unwrap();
    std::fs::write(
        out,
        output
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}
#[test]
#[ignore = "requires RMI_PJIT_GGUF, RMI_PJIT_TEXT and RMI_PJIT_TEXT_OUTPUT"]
fn pjit_released_caption_features() {
    let open = |var: &str| {
        Arc::from(
            crate::format::ggufrs::open_model_source(
                std::path::Path::new(&std::env::var(var).unwrap()),
                crate::format::ggufrs::ComponentRole::Llm,
            )
            .unwrap(),
        )
    };
    let pipeline = PjitPipeline::load(open("RMI_PJIT_GGUF"), open("RMI_PJIT_TEXT"), 8).unwrap();
    let text = pipeline
        .encode(
            &std::env::var("RMI_PJIT_PROMPT")
                .unwrap_or_else(|_| "A red cube on a white table.".into()),
        )
        .unwrap();
    std::fs::write(
        std::env::var("RMI_PJIT_TEXT_OUTPUT").unwrap(),
        text.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
}

/// The caption features of the released text encoder, read on the host.
///
/// The env vars name the text GGUF and the prompt; the DiT is not needed.
fn released_caption_features(prompt: &str) -> Vec<f32> {
    let text = Arc::from(
        crate::format::ggufrs::open_model_source(
            std::path::Path::new(&std::env::var("RMI_PJIT_TEXT").unwrap()),
            crate::format::ggufrs::ComponentRole::Llm,
        )
        .unwrap(),
    );
    let pipeline = PjitPipeline::load(
        Arc::from(
            crate::format::ggufrs::open_model_source(
                std::path::Path::new(&std::env::var("RMI_PJIT_GGUF").unwrap()),
                crate::format::ggufrs::ComponentRole::Llm,
            )
            .unwrap(),
        ),
        text,
        8,
    )
    .unwrap();
    pipeline.encode(prompt).unwrap()
}

#[test]
#[ignore = "requires RMI_PJIT_GGUF and RMI_PJIT_TEXT"]
fn pjit_released_caption_features_match_the_truncated_prefixes() {
    // The caption feature is the raw output of the blocks 7, 15 and 27. The
    // shared path captures the residual stream of one run; the three
    // truncated prefixes it replaced read the same values, block by block.
    let prompt =
        std::env::var("RMI_PJIT_PROMPT").unwrap_or_else(|_| "A red cube on a white table.".into());
    let captured = released_caption_features(&prompt);

    let text: Arc<dyn crate::core::tensor::TensorSource> = Arc::from(
        crate::format::ggufrs::open_model_source(
            std::path::Path::new(&std::env::var("RMI_PJIT_TEXT").unwrap()),
            crate::format::ggufrs::ComponentRole::Llm,
        )
        .unwrap(),
    );
    let _scope = crate::compute::ComputePolicy::Cpu.cpu_scope();
    let mut model = crate::models::qwen35::Qwen35Model::from_source(text.as_ref()).unwrap();
    model.config.n_ctx = 256;
    model.config.n_nextn = 0;
    let ids = super::caption_ids(text.as_ref(), &prompt).unwrap();
    let mut prefixes = vec![0.; ids.len() * 7680];
    for (slot, count) in [8, 16, 28].into_iter().enumerate() {
        model.config.n_layer = count;
        let mut scratch = crate::models::qwen35::Qwen35Scratchpad::new(&model.config, ids.len());
        let mut kv =
            crate::core::scratchpad::KvCache::new_f32(count, 256, model.config.n_embd_gqa());
        scratch
            .x
            .copy_from_slice(&model.embed_tokens(&ids).unwrap());
        let positions: Vec<[usize; 4]> = (0..ids.len()).map(|i| [i; 4]).collect();
        let pool = crate::core::thread_pool::ComputePool::new(8);
        model
            .forward(ids.len(), &mut kv, &mut scratch, &pool, &positions)
            .unwrap();
        for (dst, src) in prefixes
            .chunks_exact_mut(7680)
            .zip(scratch.x.chunks_exact(2560))
        {
            for i in 0..2560 {
                dst[slot * 2560 + i] = half::bf16::from_f32(src[i]).to_f32();
            }
        }
    }
    assert_eq!(
        captured, prefixes,
        "the captured residual stream must be the one the truncated prefixes read"
    );
}

#[test]
#[ignore = "requires RMI_PJIT_GGUF, RMI_PJIT_TEXT and a Vulkan device"]
fn pjit_released_caption_features_match_on_the_device() {
    let prompt =
        std::env::var("RMI_PJIT_PROMPT").unwrap_or_else(|_| "A red cube on a white table.".into());
    // The second prompt is the empty negative prompt of a request: the
    // device session runs it after the first one, so it covers the reset of
    // the cache between two runs.
    for prompt in [prompt, String::new()] {
        let host = {
            let _scope = crate::compute::ComputePolicy::Cpu.configure_cli().unwrap();
            released_caption_features(&prompt)
        };
        let device = {
            let _scope = crate::compute::ComputePolicy::Auto.configure_cli().unwrap();
            released_caption_features(&prompt)
        };
        assert_eq!(host.len(), device.len());
        let mut error = 0.0f64;
        let mut reference = 0.0f64;
        let mut dot = 0.0f64;
        let mut host_norm = 0.0f64;
        let mut device_norm = 0.0f64;
        for (a, b) in host.iter().zip(device.iter()) {
            let (a, b) = (*a as f64, *b as f64);
            error += (a - b) * (a - b);
            reference += b * b;
            dot += a * b;
            host_norm += a * a;
            device_norm += b * b;
        }
        let count = host.len() as f64;
        let nrmse = (error / count).sqrt() / (reference / count).sqrt();
        let cosine = dot / (host_norm.sqrt() * device_norm.sqrt());
        // The device kernels and the host kernels sum in a different order,
        // so the two run the same numbers to a small difference. The final
        // hidden state of the same model differs by the same amount, so the
        // capture is not off by more than the backend's own difference.
        assert!(
            nrmse < 2e-2,
            "the device caption features differ from the host ones: nrmse={nrmse:.3e}"
        );
        assert!(
            cosine > 0.999,
            "the device caption features differ from the host ones: cosine={cosine:.9}"
        );
    }
}
