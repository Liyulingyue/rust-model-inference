use super::*;

#[test]
fn cfg_zero_star_skips_the_first_evaluation_and_integrates_remaining_sway_times() {
    let mut calls = Vec::new();
    let values = euler(&[1.0, -1.0], 3, 2.0, |x, time| {
        calls.push((x.to_vec(), time));
        Ok([vec![3.0, 0.0], vec![1.0, 1.0]])
    })
    .unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, [1.0, -1.0]);
    assert!((calls[0].1 - 0.833_333_3).abs() < 2.0e-7);
    assert!((calls[1].1 - 0.532_692_1).abs() < 2.0e-7);
    assert!((values[0] + 2.75).abs() < 2.0e-6);
    assert!((values[1] - 0.25).abs() < 2.0e-6);
}

#[test]
fn fsq_uses_ties_to_even_in_both_directions() {
    let mut values = [0.125, 0.375, -0.125, -0.375, 0.875, -0.875];
    round_fsq_inplace(&mut values, 4.0);
    assert_eq!(values, [0.0, 0.5, 0.0, -0.5, 1.0, -1.0]);
}

#[test]
fn longrope_uses_per_pair_factors_and_half_split_coordinates() {
    let table = Rope::build(4, 4, 16.0, &[1.0, 2.0], 1.0);
    let mut values = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    table.apply(&mut values, 8, 4, 1);
    let expected = [
        0.540_302_3,
        -0.124_674_73,
        0.841_470_96,
        0.992_197_7,
        -0.841_470_96,
        0.992_197_7,
        0.540_302_3,
        0.124_674_73,
    ];
    for (got, want) in values.iter().zip(expected) {
        assert!((got - want).abs() < 3.0e-7, "got {got}, want {want}");
    }
}

use crate::core::tensor::{GGMLType, MetaValue, TensorInfo};
use std::collections::HashMap;

struct ToyStack(HashMap<String, (TensorInfo, Vec<u8>)>, MetaValue);

impl ToyStack {
    fn new() -> Self {
        let mut tensors = HashMap::new();
        let mut add = |name: String, dims: &[u64], seed: usize| {
            let data = (0..dims.iter().product::<u64>())
                .flat_map(|i| {
                    let value = if dims.len() == 1 {
                        1.0
                    } else {
                        ((i as usize * 7 + seed * 11) % 17) as f32 / 16.0 - 0.5
                    };
                    value.to_le_bytes()
                })
                .collect();
            let info = TensorInfo {
                name: name.clone(),
                dims: dims.to_vec(),
                ggml_type: GGMLType::F32,
                offset: 0,
            };
            tensors.insert(name, (info, data));
        };
        for layer in 0..2 {
            let prefix = format!("decoder.layers.{layer}");
            for (i, (name, dims)) in [
                ("self_attn.q_proj", [8, 8]),
                ("self_attn.k_proj", [8, 4]),
                ("self_attn.v_proj", [8, 4]),
                ("self_attn.o_proj", [8, 8]),
                ("mlp.gate_proj", [8, 12]),
                ("mlp.up_proj", [8, 12]),
                ("mlp.down_proj", [12, 8]),
            ]
            .into_iter()
            .enumerate()
            {
                add(format!("{prefix}.{name}.weight"), &dims, i + layer);
            }
            for name in ["input_layernorm", "post_attention_layernorm"] {
                add(format!("{prefix}.{name}.weight"), &[8], 0);
            }
        }
        add("decoder.norm.weight".into(), &[8], 0);
        Self(tensors, MetaValue::String("f32".into()))
    }

    fn load(&self) -> Result<Stack<'_>, String> {
        Stack::load(
            self,
            "decoder",
            config::StackShape {
                width: 8,
                ffn: 12,
                heads: 2,
                kv_heads: 1,
                head_dim: 4,
                layers: 2,
                epsilon: 1.0e-5,
            },
            AttentionMode::Causal,
        )
    }
}

impl TensorSource for ToyStack {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        match key {
            "voxcpm2.format" => Some(&self.1),
            "general.file_type" if self.1.to_string_val() == Some("f16") => {
                Some(&MetaValue::Uint32(1))
            }
            "general.file_type" => Some(&MetaValue::Uint32(0)),
            _ => None,
        }
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.0.get(name).map(|(info, _)| info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.0.get(name).map(|(_, data)| data.as_slice())
    }
}

#[test]
fn projection_loader_rejects_query_shape_from_incorrect_attention_layout() {
    let mut fixture = ToyStack::new();
    let name = "decoder.layers.0.self_attn.q_proj.weight";
    fixture.0.get_mut(name).unwrap().0.dims = vec![16, 4];
    let error = fixture.load().err().expect("reject swapped query geometry");
    assert!(error.contains(name));
    assert!(error.contains("shape"));
}

#[test]
fn causal_chunking_and_decode_match_full_prefill_with_rope_and_gqa() {
    let fixture = ToyStack::new();
    let stack = fixture.load().unwrap();
    let mut linears = Vec::new();
    stack.linears(&mut linears);
    let bindings = linears
        .iter()
        .map(|linear| linear.weight_only_binding())
        .collect();
    let executor = LinearExecutor::new(
        ComputePolicy::Cpu,
        bindings,
        4,
        Arc::new(ComputePool::new(2)),
    )
    .unwrap();
    let mut executor = Executor::Linear(executor);
    let rope = Rope::build(4, 4, 16.0, &[1.0, 2.0], 1.0);
    let input: Vec<_> = (0..32).map(|i| (i as f32 * 0.871).sin()).collect();
    let err = stack
        .forward(&mut executor, input.clone(), 4, 1, Some(&rope), None)
        .unwrap_err();
    assert!(err.contains("attention mode"));
    let mut reference = stack
        .forward(
            &mut executor,
            input.clone(),
            4,
            1,
            Some(&rope),
            Some(&mut stack.cache()),
        )
        .unwrap();
    let mut kv = stack.cache();
    let mut actual = stack
        .forward(
            &mut executor,
            input[..16].to_vec(),
            2,
            1,
            Some(&rope),
            Some(&mut kv),
        )
        .unwrap();
    for token in input[16..].chunks_exact(8) {
        actual.extend(
            stack
                .forward(
                    &mut executor,
                    token.to_vec(),
                    1,
                    1,
                    Some(&rope),
                    Some(&mut kv),
                )
                .unwrap(),
        );
    }
    for (actual, expected) in actual.iter().zip(&mut reference) {
        assert!(
            (*actual - *expected).abs() < 3.0e-6,
            "got {actual}, want {expected}"
        );
    }
}

#[test]
fn reject_mislabelled_storage_and_wrong_projection_dtype() {
    let mut fixture = ToyStack::new();
    fixture.1 = MetaValue::String("q4_k".into());
    assert!(fixture.load().err().unwrap().contains("general.file_type"));
    fixture.1 = MetaValue::String("iq1_s".into());
    assert!(fixture.load().err().unwrap().contains("voxcpm2.format"));
    fixture.1 = MetaValue::String("f32".into());
    let name = "decoder.layers.0.self_attn.k_proj.weight";
    fixture.0.get_mut(name).unwrap().0.ggml_type = GGMLType::BF16;
    let error = fixture.load().err().unwrap();
    assert!(error.contains(name) && error.contains("F32"));
}

#[test]
fn projection_storage_tracks_converter_block_alignment() {
    let projection = "decoder.layers.0.self_attn.q_proj.weight";
    let head = "enc_to_lm_proj.weight";
    assert_eq!(
        projection_storage(projection, &[256, 128], GGMLType::Q4K),
        GGMLType::Q4K
    );
    assert_eq!(
        projection_storage(projection, &[128, 256], GGMLType::Q4K),
        GGMLType::BF16
    );
    assert_eq!(
        projection_storage(projection, &[128, 256], GGMLType::Q8_0),
        GGMLType::Q8_0
    );
    assert_eq!(
        projection_storage(head, &[256, 128], GGMLType::Q8_0),
        GGMLType::BF16
    );
    assert_eq!(
        projection_storage(head, &[256, 128], GGMLType::F32),
        GGMLType::F32
    );
}

#[test]
fn f16_batched_projection_keeps_small_f32_input_changes() {
    let name = "decoder.layers.0.self_attn.q_proj.weight";
    let mut fixture = ToyStack::new();
    fixture.1 = MetaValue::String("f16".into());
    let (info, bytes) = fixture.0.get_mut(name).unwrap();
    info.ggml_type = GGMLType::F16;
    *bytes = 0x3c00_u16.to_le_bytes().repeat(64);
    let linear = linear(&fixture, "decoder.layers.0.self_attn.q_proj", 8, 8, false).unwrap();
    let exec = LinearExecutor::new(
        ComputePolicy::Cpu,
        vec![linear.weight_only_binding()],
        2,
        Arc::new(ComputePool::new(2)),
    )
    .unwrap();
    let mut exec = Executor::Linear(exec);
    let mut input = [1.0; 16];
    input[8..].fill(1.0003);
    let out = project(&linear, &mut exec, &input, 2).unwrap();
    for (&actual, expected) in out.iter().zip(input) {
        assert!((actual - expected * 8.0).abs() < 1.0e-5);
    }
}

#[test]
fn rotary_and_time_phases_track_the_analytic_functions() {
    for i in -8192..=8192 {
        let phase = i as f32 * 0.125;
        let (s, c) = sin_cos(phase);
        let (expected_s, expected_c) = (phase as f64).sin_cos();
        assert!((s as f64 - expected_s).abs() < 3e-7, "sin({phase})");
        assert!((c as f64 - expected_c).abs() < 3e-7, "cos({phase})");
    }
}

#[test]
fn sway_matches_the_reference_schedule_across_the_step_range() {
    // Captured from the upstream F32 linspace and cosine at ten steps.
    let reference = [
        1., 0.9564344, 0.90901697, 0.8539905, 0.78778523, 0.70710677, 0.60901695, 0.49100655,
        0.3510565, 0.1876883, 0.,
    ];
    for (i, expected) in reference.into_iter().enumerate() {
        assert!((sway(i, 10) - expected).abs() < 2.0e-7);
    }
    for steps in 1..=MAX_FLOW_STEPS {
        let mut previous = 2.;
        for index in 0..=steps {
            let t = (steps - index) as f64 / steps as f64;
            let ideal = 2. * t + (t * std::f64::consts::FRAC_PI_2).cos() - 1.;
            let actual = sway(index, steps);
            assert!(actual < previous && (actual as f64 - ideal).abs() < 4e-7);
            previous = actual;
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires Vulkan and VOXCPM2_TEST_MODEL"]
fn resident_stacks_reuse_weights_and_reset_both_caches_after_a_long_prefix() {
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    let path = std::path::PathBuf::from(std::env::var_os("VOXCPM2_TEST_MODEL").unwrap());
    let source = open_model_source(&path, ComponentRole::Llm).unwrap();
    let network = Network::load(
        source.as_ref(),
        super::super::required_metadata(source.as_ref(), "voxcpm2.config.json").unwrap(),
    )
    .unwrap();
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    let pool = Arc::new(ComputePool::new(4));
    let run = |tokens: usize| {
        let mut session = network
            .session(ComputePolicy::Vulkan, Arc::clone(&pool))
            .unwrap();
        assert!(matches!(session.exec, Executor::Resident(_)));
        let inputs: Vec<_> = (0..tokens).map(|i| Input::Token(1000 + i as u32)).collect();
        session.prefill(&inputs).unwrap();
        let patch = vec![0.03; network.patch_width()];
        session.advance(&patch).unwrap();
        let (semantic, residual) = session.hidden();
        (semantic.to_vec(), residual.to_vec())
    };
    let first = run(4);
    let loaded = context.compute_stats();
    let long = run(PREFILL_ROWS + 7);
    let second = run(4);
    let delta = context.compute_stats().since(loaded);
    assert!(delta.submissions > 0);
    assert_eq!(delta.static_uploads, 0);
    for (a, b, other) in [
        (&first.0, &second.0, &long.0),
        (&first.1, &second.1, &long.1),
    ] {
        assert!(a.iter().zip(other).any(|(x, y)| (x - y).abs() > 1e-3));
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5));
    }
}

/// Re-evaluate every official step, including any beyond a native early stop.
/// Feeding the reference back is strictly local to this diagnostic.
#[test]
#[ignore = "requires VOXCPM2_TEST_MODEL and VOXCPM2_REPLAY from reference.py"]
fn official_history_predicts_each_patch_and_stop() {
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    #[derive(serde::Deserialize)]
    struct Trace {
        prefix: Vec<u32>,
        noise: Vec<Vec<f32>>,
        latent: Vec<Vec<f32>>,
        stop: Vec<[f32; 2]>,
        steps: usize,
        cfg: f32,
    }
    let path = std::path::PathBuf::from(std::env::var_os("VOXCPM2_TEST_MODEL").unwrap());
    let source = open_model_source(&path, ComponentRole::Llm).unwrap();
    let network = Network::load(
        source.as_ref(),
        super::super::required_metadata(source.as_ref(), "voxcpm2.config.json").unwrap(),
    )
    .unwrap();
    let file = std::fs::read(std::env::var_os("VOXCPM2_REPLAY").unwrap()).unwrap();
    let reference: Trace = serde_json::from_slice(&file).unwrap();
    let count = reference.latent.len();
    assert!(count > 0 && reference.noise.len() == count && reference.stop.len() == count);
    let prefix = reference
        .prefix
        .into_iter()
        .map(Input::Token)
        .collect::<Vec<_>>();
    let pool = Arc::new(ComputePool::new(4));
    let mut policies = vec![ComputePolicy::Cpu];
    if cfg!(feature = "vulkan") {
        policies.push(ComputePolicy::Vulkan);
    }
    for policy in policies {
        let mut session = network.session(policy, pool.clone()).unwrap();
        session.prefill(&prefix).unwrap();
        let zeros = vec![0.0; network.patch_width()];
        let mut cond = &zeros;
        let mut worst = 0.0_f64;
        let mut max_stop = 0.0_f32;
        let mut disagreements = Vec::new();
        for (i, expected) in reference.latent.iter().enumerate() {
            let actual = session
                .diffuse(&reference.noise[i], cond, reference.steps, reference.cfg)
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            let l2 = |x: f32| f64::from(x).powi(2);
            let diff = actual
                .iter()
                .zip(expected)
                .map(|(&a, &b)| l2(a - b))
                .sum::<f64>();
            let norm = expected.iter().copied().map(l2).sum::<f64>();
            assert!(diff.is_finite() && norm.is_finite() && norm > 0.0);
            worst = worst.max((diff / norm).sqrt());
            let stop = session.stop_logits().unwrap();
            let oracle = reference.stop[i];
            if (stop[1] > stop[0]) != (oracle[1] > oracle[0]) {
                disagreements.push(i + 1);
            }
            for (x, y) in stop.into_iter().zip(oracle) {
                assert!(x.is_finite() && y.is_finite());
                max_stop = max_stop.max((x - y).abs());
            }
            if i + 1 < count {
                session.advance(expected).unwrap();
                cond = expected;
            }
        }
        eprintln!("{policy:?} {count} steps, worst latent relRMSE {worst:.6e}, max stop error {max_stop:.6e}, mismatched decisions {disagreements:?}");
        assert!(worst <= 0.01 && max_stop <= 0.05 && disagreements.is_empty());
    }
}
