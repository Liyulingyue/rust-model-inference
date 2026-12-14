use super::{
    config::Config,
    runtime::sample,
    session::{select_experts, Session},
    weights::{matrix, Model},
};
use crate::compute::ComputePolicy;
use crate::core::scratchpad::KvFormat;
use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
use crate::core::thread_pool::ComputePool;
use std::collections::HashMap;
use std::sync::Arc;

struct Tensor {
    info: TensorInfo,
    values: Vec<f32>,
}

struct Source {
    metadata: HashMap<String, MetaValue>,
    tensors: HashMap<String, Tensor>,
}

impl TensorSource for Source {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|tensor| &tensor.info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        let values = &self.tensors.get(name)?.values;
        Some(bytemuck::cast_slice(values))
    }
}

impl Source {
    fn add(&mut self, name: &str, dims: &[u64], f: impl Fn(usize) -> f32) {
        let values = (0..dims.iter().product::<u64>() as usize).map(f).collect();
        self.tensors.insert(
            name.to_owned(),
            Tensor {
                info: TensorInfo {
                    name: name.to_owned(),
                    dims: dims.to_vec(),
                    ggml_type: GGMLType::F32,
                    offset: 0,
                },
                values,
            },
        );
    }
}

fn source() -> Source {
    let mut metadata = HashMap::from([(
        "general.architecture".into(),
        MetaValue::String("minicpm5_moe".into()),
    )]);
    for (key, val) in [
        ("embedding_length", 8),
        ("context_length", 32),
        ("block_count", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
        ("rope.dimension_count", 4),
        ("feed_forward_length", 16),
        ("leading_dense_block_count", 1),
        ("expert_count", 3),
        ("expert_used_count", 2),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 4),
        ("expert_gating_func", 2),
    ] {
        metadata.insert(format!("minicpm5_moe.{key}"), MetaValue::Uint32(val));
    }
    metadata.extend([
        (
            "minicpm5_moe.rope.freq_base".into(),
            MetaValue::Float32(5e6),
        ),
        (
            "minicpm5_moe.attention.layer_norm_rms_epsilon".into(),
            MetaValue::Float32(1e-6),
        ),
        (
            "minicpm5_moe.expert_weights_scale".into(),
            MetaValue::Float32(3.66),
        ),
        (
            "minicpm5_moe.expert_weights_norm".into(),
            MetaValue::Bool(true),
        ),
    ]);
    Source {
        metadata,
        tensors: HashMap::new(),
    }
}

#[test]
fn gated_gqa_does_not_infer_head_width_from_embedding() {
    let mut source = source();
    let config = Config::load(&source).unwrap();
    assert_eq!((config.query_width(), config.kv_width()), (16, 8));
    source.metadata.insert(
        "minicpm5_moe.attention.value_length".into(),
        MetaValue::Uint32(8),
    );
    assert!(Config::load(&source).unwrap_err().contains("head"));
}

#[test]
fn projection_rejects_transposed_same_size_tensor() {
    let mut source = source();
    source.add("blk.0.attn_gate.weight", &[16, 8], |_| 0.0);
    let Err(error) = matrix(&source, "blk.0.attn_gate.weight", 8, 16) else {
        panic!("transposed attention gate was accepted");
    };
    assert!(error.contains("shape"), "{error}");
}

#[test]
#[cfg(target_endian = "little")]
fn rejects_bitnet_storage_and_unsupported_attention_layouts_before_inference() {
    let mut source = tiny_model();
    let name = "blk.0.attn_gate.weight";
    source.tensors.get_mut(name).unwrap().info.ggml_type = GGMLType::I2_S;
    assert!(matches!(matrix(&source, name, 8, 16), Err(e) if e.contains("I2_S")));

    let mut source = tiny_model();
    let name = "blk.1.ffn_down_exps.weight";
    source.tensors.get_mut(name).unwrap().info.ggml_type = GGMLType::I2_S;
    assert!(
        matches!(Model::load(Arc::new(source), 12), Err(e) if e.contains(name) && e.contains("I2_S"))
    );

    let mut source = tiny_model();
    let name = "blk.0.attn_q.bias";
    source.add(name, &[16], |_| 0.0);
    assert!(matches!(Model::load(Arc::new(source), 12), Err(e) if e.contains(name)));
}

#[test]
fn router_bias_controls_selection_but_does_not_enter_weights() {
    let mut probs: [f32; 4] = [0.5, 0.75, 0.25, 0.5];
    let mut ids = [0; 4];
    select_experts(&mut probs, &[0.0, 0.0, 1.0, 0.0], &mut ids, 3, true, 3.66).unwrap();
    assert_eq!(ids[..3], [2, 1, 0]);
    for (id, p) in [(2, 0.25), (1, 0.75), (0, 0.5)] {
        assert!((probs[id] - p * 3.66 / 1.5).abs() < 1e-6);
    }
}

#[test]
fn routing_breaks_rounded_score_ties_by_expert_id() {
    let mut probs = [0.5, 0.500_001];
    let bias = [227.0, 227.0];
    assert_eq!(probs[0] + bias[0], probs[1] + bias[1]);
    let mut ids = [0; 2];
    select_experts(&mut probs, &bias, &mut ids, 1, false, 3.66).unwrap();
    assert_eq!(ids[0], 0);
    assert!((probs[0] - 1.83).abs() < 1e-6);
}

#[test]
fn nucleus_retains_logits_and_applies_temperature_after_filtering() {
    let logits = [9.0f32.ln(), 0.0, -100.0];
    assert_eq!(sample(&logits, 1.0, 0, 0.95, 0.8).unwrap(), 0);
    assert_eq!(sample(&logits, 0.5, 0, 0.95, 0.995).unwrap(), 1);
    assert_eq!(
        sample(&logits, f32::MIN_POSITIVE, 0, 0.95, 0.999).unwrap(),
        0
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn expert_plan_rejects_heap_overcommit() {
    use super::expert::expert_plan_fits;

    assert!(expert_plan_fits(6, 10, 1));
    assert!(expert_plan_fits(8, 10, 1));
    assert!(!expert_plan_fits(9, 10, 1));
    assert!(!expert_plan_fits(u64::MAX, u64::MAX, 1));
}

fn tiny_model() -> Source {
    tiny_model_layers(2)
}

fn tiny_model_layers(layers: usize) -> Source {
    let mut source = source();
    source.add("token_embd.weight", &[8, 12], |i| {
        ((i * 43 % 37) as f32 - 18.0) / 29.0
    });
    source.add("output_norm.weight", &[8], |i| 0.9 + i as f32 / 25.0);
    source.metadata.insert(
        "minicpm5_moe.block_count".into(),
        MetaValue::Uint32(layers as u32),
    );
    for layer in 0..layers {
        let prefix = format!("blk.{layer}");
        for name in ["attn_norm", "ffn_norm"] {
            source.add(&format!("{prefix}.{name}.weight"), &[8], |_| 1.0);
        }
        let mut matrix = |name: &str, dims: &[u64], salt: usize| {
            source.add(&format!("{prefix}.{name}.weight"), dims, |i| {
                (((i * (31 + salt) + layer * 5) % 53) as f32 - 26.0) / 97.0
            });
        };
        matrix("attn_q", &[8, 16], 0);
        matrix("attn_k", &[8, 8], 1);
        matrix("attn_v", &[8, 8], 2);
        matrix("attn_gate", &[8, 16], 3);
        matrix("attn_output", &[16, 8], 4);
        if layer == 0 {
            matrix("ffn_gate", &[8, 16], 5);
            matrix("ffn_up", &[8, 16], 6);
            matrix("ffn_down", &[16, 8], 7);
        } else {
            matrix("ffn_gate_inp", &[8, 3], 8);
            matrix("ffn_gate_exps", &[8, 4, 3], 9);
            matrix("ffn_up_exps", &[8, 4, 3], 10);
            matrix("ffn_down_exps", &[4, 8, 3], 11);
            matrix("ffn_gate_shexp", &[8, 4], 12);
            matrix("ffn_up_shexp", &[8, 4], 13);
            matrix("ffn_down_shexp", &[4, 8], 14);
            source.add(&format!("{prefix}.exp_probs_b.bias"), &[3], |i| {
                (i as f32 - 1.0) * 0.3
            });
        }
    }
    source
}

#[cfg(target_endian = "little")]
pub(super) fn runtime_options(
    threads: usize,
    top_p: Option<f64>,
) -> crate::app::text::RuntimeOptions {
    use crate::core::tensor::MetaValueType;
    use crate::core::tokenizer::BPETokenizer;

    let mut source = tiny_model();
    source.metadata.extend([
        (
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetaValue::String("minicpm5".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetaValue::Array(
                MetaValueType::String,
                [
                    "a",
                    "b",
                    "c",
                    "d",
                    "e",
                    "f",
                    "g",
                    "h",
                    "i",
                    "j",
                    "</s>",
                    "<|im_end|>",
                ]
                .map(|s| MetaValue::String(s.into()))
                .to_vec(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetaValue::Array(
                MetaValueType::Uint32,
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3]
                    .map(MetaValue::Uint32)
                    .to_vec(),
            ),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetaValue::Array(MetaValueType::String, vec![]),
        ),
        ("tokenizer.ggml.eos_token_id".into(), MetaValue::Uint32(10)),
    ]);
    if let Some(top_p) = top_p {
        source
            .metadata
            .insert("general.sampling.top_p".into(), MetaValue::Float64(top_p));
    }
    // Uniform logits make the retained nucleus size and the greedy tie deterministic.
    source.add("output.weight", &[8, 12], |_| 0.0);
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
    crate::app::text::RuntimeOptions::from_model(
        Arc::new(source),
        Arc::new(ComputePool::new(threads)),
        Arc::new(tokenizer),
    )
    .with_threads(threads)
}

fn all_dense_tiny_model() -> Source {
    let mut source = tiny_model();
    source.metadata.insert(
        "minicpm5_moe.leading_dense_block_count".into(),
        MetaValue::Uint32(2),
    );
    for name in [
        "blk.1.ffn_gate_inp.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
        "blk.1.exp_probs_b.bias",
    ] {
        source.tensors.remove(name);
    }
    let mut matrix = |name: &str, dims: &[u64], salt: usize| {
        source.add(&format!("blk.1.{name}.weight"), dims, |i| {
            (((i * (31 + salt) + 5) % 53) as f32 - 26.0) / 97.0
        });
    };
    matrix("ffn_gate", &[8, 16], 5);
    matrix("ffn_up", &[8, 16], 6);
    matrix("ffn_down", &[16, 8], 7);
    source
}

#[test]
#[cfg(target_endian = "little")]
fn chunked_prefill_and_decode_match_single_token_steps_for_both_kv_formats() {
    let model = Model::load(Arc::new(tiny_model()), 12).unwrap();
    let pool = Arc::new(ComputePool::new(2));
    let prompt = [0, 3, 1, 4, 2];
    let followup = [6];
    let mut f32_decode = None;
    for kv in [KvFormat::F32, KvFormat::F16] {
        let make_session =
            |batch| Session::new(&model, pool.clone(), ComputePolicy::Cpu, kv, 6, batch).unwrap();
        let mut single = make_session(1);
        let mut chunked = make_session(3);
        let check = |a: Vec<f32>, b: Vec<f32>| {
            assert_eq!(a.len(), 12);
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() <= 2e-6, "{a} vs {b} with {kv:?}");
            }
        };
        check(
            single.prefill(&prompt).unwrap(),
            chunked.prefill(&prompt).unwrap(),
        );
        let decoded = single.prefill(&followup).unwrap();
        check(decoded.clone(), chunked.prefill(&followup).unwrap());
        assert!(chunked.prefill(&followup).is_err());
        if let Some(f32_decode) = f32_decode.as_ref() {
            assert_ne!(f32_decode, &decoded, "F16 cache must round its storage");
        } else {
            f32_decode = Some(decoded);
        }
    }
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn resident_gated_moe_matches_cpu_for_chunked_prefill_and_decode() {
    let model = Model::load(Arc::new(tiny_model()), 12).unwrap();
    let pool = Arc::new(ComputePool::new(2));
    let context = crate::vulkan::leaked_test_context();
    let initial_uploads = context.compute_stats().static_uploads;
    let mut resident_uploads = None;
    for kv in [KvFormat::F16, KvFormat::F32] {
        let mut cpu = Session::new(&model, pool.clone(), ComputePolicy::Cpu, kv, 6, 3).unwrap();
        let mut gpu = Session::with_device(
            &model,
            pool.clone(),
            ComputePolicy::Vulkan,
            kv,
            6,
            3,
            Some(context),
        )
        .unwrap();
        let uploads = context.compute_stats().static_uploads;
        if let Some(resident_uploads) = resident_uploads {
            assert_eq!(
                uploads, resident_uploads,
                "each request has fresh KV and reuses weights"
            );
        } else {
            assert!(uploads > initial_uploads);
            resident_uploads = Some(uploads);
        }
        for tokens in [&[0, 3, 1, 4, 2][..], &[6][..]] {
            let expected = cpu.prefill(tokens).unwrap();
            let before = context.compute_stats();
            let actual = gpu.prefill(tokens).unwrap();
            let after = context.compute_stats();
            assert!(after.submissions > before.submissions);
            assert_eq!(
                after.host_read_bytes - before.host_read_bytes,
                (13 * size_of::<f32>()) as u64,
                "only logits and one status word cross the device boundary"
            );
            for (&actual, &expected) in actual.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= 1e-4 + 1e-5 * expected.abs(),
                    "{kv:?}, tokens {tokens:?}: {actual} vs {expected}"
                );
            }
        }
        assert!(gpu.prefill(&[6]).is_err());
    }
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn expert_window_reuses_one_layer_without_leaking_ranks_or_kv() {
    use super::{device::DeviceSession, session::Prediction};

    let context = crate::vulkan::leaked_test_context();
    if context.is_discrete() {
        return;
    }
    let model = Model::load(Arc::new(tiny_model_layers(3)), 12).unwrap();
    let pool = Arc::new(ComputePool::new(2));
    // Two routed layers share the same window. The second session inherits
    // the first cache's storage policy but has its own scratch and KV.
    for (kv, budget) in [(KvFormat::F32, 0), (KvFormat::F16, u64::MAX)] {
        let mut cpu = Session::new(&model, pool.clone(), ComputePolicy::Cpu, kv, 6, 3).unwrap();
        let mut gpu = DeviceSession::with_cache_limit(
            &model,
            context,
            ComputePolicy::Vulkan,
            kv,
            6,
            3,
            budget,
        )
        .unwrap();
        let mut base = 0;
        for chunk in [&[0, 3, 1][..], &[4, 2][..], &[6][..]] {
            let expected = cpu.prefill(chunk).unwrap();
            let before = context.compute_stats();
            let Some(Prediction::Logits(actual)) =
                gpu.forward(&model, chunk, base, true, None).unwrap()
            else {
                panic!("expected logits");
            };
            let after = context.compute_stats();
            assert_eq!(
                after.host_read_bytes - before.host_read_bytes,
                ((13 + 2 * 2 * chunk.len()) * size_of::<f32>()) as u64
            );
            assert_eq!(after.static_uploads, before.static_uploads);
            assert_eq!(actual.len(), expected.len());
            for (x, y) in actual.iter().zip(expected) {
                assert!(
                    (x - y).abs() <= 1e-4 + 1e-5 * y.abs(),
                    "{kv:?} {chunk:?}: {x} vs {y}"
                );
            }
            base += chunk.len();
        }
    }
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn host_expert_vulkan_matches_cpu_and_reuses_weights() {
    let model = Model::load(Arc::new(tiny_model()), 12).unwrap();
    let pool = Arc::new(ComputePool::new(2));
    crate::ops::enable_gpu();
    let context = ComputePolicy::Vulkan
        .context()
        .unwrap()
        .expect("Vulkan device required by this test");
    let initial_uploads = context.compute_stats().static_uploads;
    let mut expert_weights = None;
    for kv in [KvFormat::F16, KvFormat::F32] {
        let mut cpu = Session::new(&model, pool.clone(), ComputePolicy::Cpu, kv, 6, 3).unwrap();
        let mut gpu =
            Session::with_device(&model, pool.clone(), ComputePolicy::Vulkan, kv, 6, 3, None)
                .unwrap();
        for tokens in [&[0, 3, 1, 4, 2][..], &[6][..]] {
            let expected = cpu.prefill(tokens).unwrap();
            let before = context.compute_stats();
            let actual = gpu.prefill(tokens).unwrap();
            let after = context.compute_stats();
            assert!(after.submissions > before.submissions);
            for (&actual, &expected) in actual.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= 1e-4 + 1e-5 * expected.abs(),
                    "{kv:?}, tokens {tokens:?}: {actual} vs {expected}"
                );
            }
        }
        let current = model
            .expert_weights
            .lock()
            .unwrap()
            .as_ref()
            .map(Arc::clone)
            .expect("host scheduler did not build the expert executor");
        if let Some(expected) = expert_weights.as_ref() {
            assert!(
                Arc::ptr_eq(expected, &current),
                "expert weights are shared across sessions"
            );
        } else {
            assert!(
                context.compute_stats().static_uploads > initial_uploads,
                "expert executor did not upload any weights"
            );
            expert_weights = Some(current);
        }
    }
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn all_dense_strict_vulkan_skips_expert_executor() {
    let model = Model::load(Arc::new(all_dense_tiny_model()), 12).unwrap();
    let pool = Arc::new(ComputePool::new(2));
    crate::ops::enable_gpu();
    let mut cpu = Session::new(
        &model,
        pool.clone(),
        ComputePolicy::Cpu,
        KvFormat::F32,
        6,
        3,
    )
    .unwrap();
    let mut gpu = Session::new(&model, pool, ComputePolicy::Vulkan, KvFormat::F32, 6, 3).unwrap();
    assert!(model.expert_weights.lock().unwrap().is_none());

    let expected = cpu.prefill(&[0, 3, 1]).unwrap();
    let actual = gpu.prefill(&[0, 3, 1]).unwrap();
    for (&actual, &expected) in actual.iter().zip(&expected) {
        assert!(
            (actual - expected).abs() <= 1e-4 + 1e-5 * expected.abs(),
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn top_k_precedes_nucleus_and_temperature() {
    // ID order and descending score order differ. K=0 disables truncation.
    let logits = [0.0, 2.0, 1.0];
    assert_eq!(sample(&logits, 1.0, 0, 1.0, 0.04).unwrap(), 0);
    assert_eq!(sample(&logits, 1.0, 1, 1.0, 0.99).unwrap(), 1);
    assert_eq!(sample(&logits, 1.0, 2, 1.0, 0.99).unwrap(), 2);
    assert_eq!(sample(&logits, 1.0, 2, 0.7, 0.99).unwrap(), 1);
    assert_eq!(sample(&logits, 1.0, 0, 0.7, 0.99).unwrap(), 2);
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn device_sampling_handles_ranked_tails_repetition_and_invalid_scores() {
    use crate::vulkan::ops::{
        f32_region, DeviceSampling, Qwen3Ops, RepetitionUpdate, SamplingRegions, TokenCommands,
    };
    let context = crate::vulkan::leaked_test_context();
    for vocab in [1, 19, 129, 513, 2051, 130_560] {
        let mut cursor = 0;
        let logits = f32_region(&mut cursor, vocab).unwrap();
        let output = f32_region(&mut cursor, 2).unwrap();
        let scratch = SamplingRegions::new(&mut cursor, vocab).unwrap();
        let ops = Qwen3Ops::new_with_size(context, cursor, 1).unwrap();
        let run = |values: &[f32], step: DeviceSampling, sticky: u32| {
            ops.write_f32(logits, values).unwrap();
            ops.write_f32(output, &[f32::from_bits(sticky), f32::NAN])
                .unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            ops.record_sampling(&commands, scratch, logits, output, vocab, step)
                .unwrap();
            commands.submit_and_wait().unwrap();
            let result = ops.read_f32(output, 2).unwrap();
            (result[0].to_bits(), result[1].to_bits())
        };
        let mut values: Vec<f32> = (0..vocab)
            .map(|i| ((i * 173 % 997) as f32 - 498.0) * 0.025)
            .collect();
        values[vocab - 1] = 13.0;
        let greedy = DeviceSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            draw: 0.55,
            repetition: RepetitionUpdate::Disabled,
        };
        for (temperature, top_k, top_p, draw) in [
            (0.0, 0, 0.95, 0.51),
            (0.8, 1, 1.0, 0.99),
            (1.0, 0, 1.0, 0.4321),
            (0.7, 0, 0.88, 0.3467),
            (1.8, 15, 0.86, 0.5917),
            (0.6, 127, 1.0, 0.7103),
            (0.9, 138, 0.97, 0.9876),
            (1.2, 1027, 0.75, 0.8412),
        ] {
            let step = DeviceSampling {
                temperature,
                top_k,
                top_p,
                draw,
                ..greedy
            };
            let (status, id) = run(&values, step, 0);
            assert_eq!(status, 0);
            let expected = sample(&values, temperature, top_k, top_p, draw).unwrap();
            assert_eq!(
                id, expected,
                "{vocab} temp={temperature} k={top_k} p={top_p} draw={draw}"
            );
        }
        if vocab == 130_560 {
            // The nucleus boundary lies within 1.35e-7 of this CDF.
            // The GPU must preserve the raw scores for a same-draw replay.
            let step = DeviceSampling {
                temperature: 0.7,
                top_k: 0,
                top_p: 0.93,
                draw: 0.3467,
                ..greedy
            };
            assert_eq!(run(&values, step, 0), (0, u32::MAX));
            let replay = ops.read_f32(logits, vocab).unwrap();
            assert_eq!(
                sample(&replay, step.temperature, step.top_k, step.top_p, step.draw).unwrap(),
                sample(&values, step.temperature, step.top_k, step.top_p, step.draw).unwrap()
            );
        }
        if vocab == 19 {
            for (draw, top_p) in [
                (0.0, 1.0),
                (1.0 - f64::EPSILON, 1.0),
                (0.4, 1.0 - f64::EPSILON),
                (0.4, f64::MIN_POSITIVE),
            ] {
                let step = DeviceSampling {
                    temperature: 1.0,
                    draw,
                    top_p,
                    ..greedy
                };
                assert_eq!(run(&values, step, 0), (0, u32::MAX));
            }
            values.fill(-1.0);
            values[1] = -0.0;
            values[3] = 0.0;
            assert_eq!(run(&values, greedy, 0), (0, 1));
            assert_eq!(
                run(
                    &values,
                    DeviceSampling {
                        temperature: 1.0,
                        top_k: 2,
                        draw: 0.3,
                        ..greedy
                    },
                    0
                ),
                (0, 3)
            );
            // The two equal weights put this draw on the F32 CDF boundary.
            assert_eq!(
                run(
                    &values,
                    DeviceSampling {
                        temperature: 1.0,
                        top_k: 2,
                        draw: 0.5,
                        ..greedy
                    },
                    0
                ),
                (0, u32::MAX)
            );
            values[0] = 5.0;
            values[3] = 4.0;
            let penalty = |repetition| {
                run(
                    &values,
                    DeviceSampling {
                        repetition,
                        ..greedy
                    },
                    0,
                )
            };
            assert_eq!(penalty(RepetitionUpdate::Initialize), (0, 0));
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 0, factor: 2.0 }),
                (0, 3)
            );
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 3, factor: 2.0 }),
                (0, 0)
            );
            assert_eq!(
                penalty(RepetitionUpdate::Token { id: 0, factor: 4.0 }),
                (0, 3)
            );
            assert_eq!(penalty(RepetitionUpdate::Initialize), (0, 0));
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                values[18] = bad;
                assert_eq!(run(&values, greedy, 1).0, 3);
            }
        }
    }
}

#[cfg(all(feature = "vulkan", target_endian = "little"))]
#[test]
#[ignore = "requires a Vulkan device"]
fn device_sampling_keeps_logits_resident_and_reuses_the_warm_graph() {
    use super::session::Prediction;
    use crate::vulkan::ops::{DeviceSampling, RepetitionUpdate};
    let model = Model::load(Arc::new(tiny_model()), 12).unwrap();
    let context = crate::vulkan::leaked_test_context();
    let pool = Arc::new(ComputePool::new(2));
    let mut cold_submissions = 0;
    for warm in [false, true] {
        let mut session = Session::with_device(
            &model,
            pool.clone(),
            ComputePolicy::Vulkan,
            KvFormat::F16,
            6,
            3,
            Some(context),
        )
        .unwrap();
        let step = DeviceSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 0.95,
            draw: 0.8,
            repetition: RepetitionUpdate::Disabled,
        };
        for (index, tokens) in [&[0, 3, 1][..], &[4]].into_iter().enumerate() {
            let before = context.compute_stats();
            let prediction = session.predict(tokens, Some(step)).unwrap();
            let Prediction::Token(id) = prediction else {
                panic!("GPU returned the full logits");
            };
            assert!(id < 12);
            let after = context.compute_stats();
            assert_eq!(after.host_read_bytes - before.host_read_bytes, 8);
            let submitted = after.submissions - before.submissions;
            if index == 0 {
                if warm {
                    assert!(
                        submitted < cold_submissions,
                        "warm={submitted} cold={cold_submissions}"
                    );
                } else {
                    cold_submissions = submitted;
                }
            } else if !context.is_discrete() {
                assert_eq!(after.host_write_bytes - before.host_write_bytes, 0);
                assert_eq!(submitted, 1);
            }
        }
    }
}
