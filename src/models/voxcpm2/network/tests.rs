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
    let mut executor = LinearExecutor::new(
        ComputePolicy::Cpu,
        bindings,
        4,
        Arc::new(ComputePool::new(2)),
    )
    .unwrap();
    let rope = Rope::build(4, 4, 16.0, &[1.0, 2.0], 1.0);
    let input: Vec<_> = (0..32).map(|i| (i as f32 * 0.871).sin()).collect();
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
fn f16_batched_projection_keeps_small_f32_input_changes() {
    let name = "decoder.layers.0.self_attn.q_proj.weight";
    let mut fixture = ToyStack::new();
    fixture.1 = MetaValue::String("f16".into());
    let (info, bytes) = fixture.0.get_mut(name).unwrap();
    info.ggml_type = GGMLType::F16;
    *bytes = 0x3c00_u16.to_le_bytes().repeat(64);
    let linear = linear(&fixture, "decoder.layers.0.self_attn.q_proj", 8, 8, false).unwrap();
    let mut exec = LinearExecutor::new(
        ComputePolicy::Cpu,
        vec![linear.weight_only_binding()],
        2,
        Arc::new(ComputePool::new(2)),
    )
    .unwrap();
    let mut input = [1.0; 16];
    input[8..].fill(1.0003);
    let out = project(&linear, &mut exec, &input, 2).unwrap();
    for (&actual, expected) in out.iter().zip(input) {
        assert!((actual - expected * 8.0).abs() < 1.0e-5);
    }
}
