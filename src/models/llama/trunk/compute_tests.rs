use super::session::{ForwardTail, LlamaSession};
use crate::app::cli::KvFormat;
use crate::compute::ComputePolicy;
use crate::core::prefill::ChunkedPrefill;
use crate::core::tensor::{GGMLType, MetaValue, MetaValueType, TensorInfo, TensorSource};
use std::collections::HashMap;

struct DenseFixture {
    metadata: HashMap<String, MetaValue>,
    tensors: HashMap<String, (TensorInfo, Vec<u8>)>,
}
impl TensorSource for DenseFixture {
    fn metadata(&self, name: &str) -> Option<&MetaValue> {
        self.metadata.get(name)
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|x| &x.0)
    }
    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|x| x.1.as_slice())
    }
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device in a fresh process"]
fn cpu_embeddings_inside_vulkan_keep_the_host_worker_partition() {
    let source = fixture();
    let mut decoder = LlamaSession::from_source_with_compute(
        &source,
        4,
        KvFormat::F32,
        96,
        1,
        ComputePolicy::Cpu,
    )
    .unwrap();
    let row: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
    let baseline = {
        let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
        decoder.forward_embedding(&row).unwrap();
        decoder.last_hidden().to_vec()
    };
    let _device = ComputePolicy::Vulkan.configure_cli().unwrap();
    for _ in 0..4 {
        decoder.reset();
        decoder.forward_embedding(&row).unwrap();
        close(decoder.last_hidden(), &baseline);
    }
}

fn fixture() -> DenseFixture {
    fixture_with_scale(0.0005)
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn llama_cli_forced_policy_reaches_shared_session() {
    use crate::compute::ComputePolicy;
    let source = fixture();
    let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    let before = context.submission_count();
    super::forward::run_inference_tokens(
        &source,
        vec![1, 2, 3],
        2,
        0.0,
        2,
        false,
        false,
        KvFormat::F16,
        96,
        1.0,
    )
    .unwrap();
    assert!(context.submission_count() > before);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn llama_auto_keeps_unmeasured_workloads_on_cpu() {
    use crate::compute::{ComputePolicy, UsedBackend};
    ComputePolicy::Vulkan.context().unwrap().unwrap();
    let source = fixture();
    let mut session = LlamaSession::from_source_with_compute(
        &source,
        2,
        KvFormat::F16,
        96,
        3,
        ComputePolicy::Auto,
    )
    .unwrap();
    session.forward_logits_chunked(&[1, 2, 3], 3).unwrap();
    assert_eq!(session.used_backend(), UsedBackend::Cpu);
}

fn fixture_with_scale(scale: f32) -> DenseFixture {
    dense_fixture(scale, "llama", 1)
}

/// A dense fixture, optionally in the loop architecture.
///
/// `loops > 1` turns it into a Nanbeige-shaped model: the same physical
/// weight sets run again, the logical layer count is the product, and the
/// residual stream is RMS-normalised between the loops.
fn dense_fixture(scale: f32, arch: &str, loops: usize) -> DenseFixture {
    let mut source = DenseFixture {
        metadata: HashMap::new(),
        tensors: HashMap::new(),
    };
    source.metadata.insert(
        "tokenizer.ggml.add_bos_token".into(),
        MetaValue::Bool(false),
    );
    for (name, value) in [
        ("general.architecture", arch),
        ("tokenizer.ggml.model", "llama"),
    ] {
        source
            .metadata
            .insert(name.into(), MetaValue::String(value.into()));
    }
    source.metadata.insert(
        "tokenizer.ggml.tokens".into(),
        MetaValue::Array(
            MetaValueType::String,
            (0..8).map(|i| MetaValue::String(format!("t{i}"))).collect(),
        ),
    );
    source.metadata.insert(
        "tokenizer.ggml.scores".into(),
        MetaValue::Array(
            MetaValueType::Float32,
            (0..8).map(|_| MetaValue::Float32(0.0)).collect(),
        ),
    );
    for (name, value) in [
        ("embedding_length", 256),
        ("block_count", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("feed_forward_length", 256),
        ("context_length", 96),
    ] {
        source
            .metadata
            .insert(format!("{arch}.{name}"), MetaValue::Uint32(value));
    }
    source.metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        MetaValue::Float32(1e-5),
    );
    if loops > 1 {
        // The loop architecture's own metadata: the head dimension comes
        // from the key and the value lengths, the RoPE covers it, and the
        // loops are announced with the inter-loop norm.
        for (name, value) in [
            ("attention.key_length", 64),
            ("attention.value_length", 64),
            ("rope.dimension_count", 64),
        ] {
            source
                .metadata
                .insert(format!("{arch}.{name}"), MetaValue::Uint32(value));
        }
        source.metadata.insert(
            format!("{arch}.rope.freq_base"),
            MetaValue::Float32(10_000.0),
        );
        source
            .metadata
            .insert(format!("{arch}.num_loops"), MetaValue::Uint32(loops as u32));
        source.metadata.insert(
            format!("{arch}.skip_loop_final_norm"),
            MetaValue::Bool(false),
        );
    }
    let mut add = |name: String, n_in: usize, n_out: usize, norm: bool, seed: usize| {
        let bytes = if norm {
            bytemuck::cast_slice(&vec![1.0f32; n_in]).to_vec()
        } else {
            (0..n_in * n_out)
                .flat_map(|i| {
                    crate::ops::f32_to_f16((((i * 17 + seed * 29) % 101) as f32 - 50.0) * scale)
                        .to_le_bytes()
                })
                .collect()
        };
        source.tensors.insert(
            name.clone(),
            (
                TensorInfo {
                    name,
                    dims: if norm {
                        vec![n_in as u64]
                    } else {
                        vec![n_in as u64, n_out as u64]
                    },
                    ggml_type: if norm { GGMLType::F32 } else { GGMLType::F16 },
                    offset: 0,
                },
                bytes,
            ),
        );
    };
    add("token_embd.weight".into(), 256, 8, false, 7);
    add("output.weight".into(), 256, 8, false, 9);
    add("output_norm.weight".into(), 256, 1, true, 0);
    for layer in 0..2 {
        for (i, (name, ni, no, norm)) in [
            ("attn_norm", 256, 1, true),
            ("ffn_norm", 256, 1, true),
            ("attn_q", 256, 256, false),
            ("attn_k", 256, 128, false),
            ("attn_v", 256, 128, false),
            ("attn_output", 256, 256, false),
            ("ffn_gate", 256, 256, false),
            ("ffn_up", 256, 256, false),
            ("ffn_down", 256, 256, false),
        ]
        .into_iter()
        .enumerate()
        {
            add(
                format!("blk.{layer}.{name}.weight"),
                ni,
                no,
                norm,
                i + layer * 11,
            );
        }
    }
    source
}
fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2e-3 + 2e-3 * b.abs(),
            "index {i}: {a} vs {b}"
        );
    }
}
#[test]
fn llama_dense_prefill_preserves_gate_and_up_roles() {
    let source = fixture_with_scale(0.003);
    let mut one =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F32, 96, 1).unwrap();
    let mut batch =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F32, 96, 3).unwrap();
    let reference = one.forward_logits_chunked(&[1, 2, 3], 1).unwrap();
    let actual = batch.forward_logits_chunked(&[1, 2, 3], 3).unwrap();
    close(&actual, &reference);
}

#[test]
fn llama_hidden_state_is_the_output_norm_and_skips_the_lm_head() {
    let source = fixture();
    let mut session =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, 1).unwrap();
    let hidden = session.forward_hidden_state(&[1, 2, 3], 1).unwrap();
    assert_eq!(hidden.len(), session.config.n_embd);
    // The embedding contract: the hidden state is the last token's
    // residual stream after the model's output RMSNorm — exactly what
    // `decoder_embedding` used to recompute by hand.
    let mut expected = vec![0.0f32; session.config.n_embd];
    crate::ops::rms_norm_grouped(
        &session.scratch.x[..session.config.n_embd],
        &session.weights.output_norm,
        &mut expected,
        session.norm_groups,
        session.config.eps,
    );
    assert!(
        hidden
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "hidden state does not match the output norm"
    );
    // The LM head was skipped: no logits were produced.
    assert!(
        session.scratch.logits.iter().all(|value| *value == 0.0),
        "hidden-state prefill projected the LM head"
    );
    // `last_hidden` publishes the same values to out-of-trunk callers.
    assert!(
        session
            .last_hidden()
            .iter()
            .zip(&hidden)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "last_hidden disagrees with forward_hidden_state"
    );
}

#[test]
fn llama_hidden_state_is_the_output_norm_on_the_non_dense_path() {
    // `logit_scale != 0` disqualifies the shared dense recipe, so the
    // single-token path (`forward_input`) runs instead of `dense::forward_cpu`.
    // The hidden-state contract has to hold on both.
    let mut source = fixture();
    source
        .metadata
        .insert("llama.logit_scale".into(), MetaValue::Float32(1.0));
    let mut session =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, 1).unwrap();
    assert!(
        super::dense::eligible(&session).is_err(),
        "the fixture must stay off the dense path"
    );
    let hidden = session.forward_hidden_state(&[1, 2, 3], 1).unwrap();
    let mut expected = vec![0.0f32; session.config.n_embd];
    crate::ops::rms_norm_grouped(
        &session.scratch.x[..session.config.n_embd],
        &session.weights.output_norm,
        &mut expected,
        session.norm_groups,
        session.config.eps,
    );
    assert!(
        hidden
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "hidden state does not match the output norm"
    );
}

#[test]
fn llama_dense_recipe_preserves_original_cpu_bits() {
    let source = fixture();
    for rows in [1, 3] {
        let mut legacy =
            LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, rows).unwrap();
        let mut shared =
            LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, rows).unwrap();
        let tokens = &[1, 2, 3][..rows];
        if rows == 1 {
            legacy.forward_one_token(1, ForwardTail::Logits).unwrap();
        } else {
            legacy
                .forward_chunk_batched_real(tokens, rows, 0, ForwardTail::Logits)
                .unwrap();
        }
        assert!(
            legacy.scratch.logits.iter().all(|v| v.is_finite()),
            "legacy CPU produced non-finite logits at rows {rows}"
        );
        let actual = shared.forward_logits_chunked(tokens, rows).unwrap();
        assert!(
            actual
                .iter()
                .zip(&legacy.scratch.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "rows {rows} changed CPU logits"
        );
        match (&legacy.kv_cache, &shared.kv_cache) {
            (
                crate::core::scratchpad::KvCache::F16(a),
                crate::core::scratchpad::KvCache::F16(b),
            ) => {
                assert!(a.k == b.k);
                assert!(a.v == b.v);
            }
            _ => unreachable!(),
        }
    }
}

fn check_unused_prefill_logits(policy: ComputePolicy, residual_scale: f32) {
    let mut source = fixture();
    source.metadata.insert(
        "llama.residual_scale".into(),
        MetaValue::Float32(residual_scale),
    );
    for rows in [1, 3] {
        let new_session = || {
            LlamaSession::from_source_with_compute(&source, 1, KvFormat::F16, 96, rows, policy)
                .unwrap()
        };
        let mut skipped = new_session();
        let mut projected = new_session();
        let input: Vec<_> = (0..rows * 2).map(|i| (i % 8) as u32).collect();
        skipped.scratch.logits.fill(f32::NAN);
        assert!(skipped
            .forward_chunk(&input, rows, 0, false)
            .unwrap()
            .is_none());
        assert!(skipped.scratch.logits.iter().all(|v| v.is_nan()));
        assert_eq!(skipped.seq_len, rows);
        projected.forward_chunk(&input, rows, 0, true).unwrap();
        let actual = skipped
            .forward_chunk(&input, rows, rows, true)
            .unwrap()
            .unwrap();
        let expected = projected
            .forward_chunk(&input, rows, rows, true)
            .unwrap()
            .unwrap();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        if let (
            crate::core::scratchpad::KvCache::F16(a),
            crate::core::scratchpad::KvCache::F16(b),
        ) = (&skipped.kv_cache, &projected.kv_cache)
        {
            assert_eq!(a.k, b.k);
            assert_eq!(a.v, b.v);
        } else {
            unreachable!();
        }
    }
}

fn check_prefill_projection_errors(policy: ComputePolicy) {
    for tensor in ["output.weight", "blk.1.ffn_down.weight"] {
        let mut source = fixture();
        for value in source
            .tensors
            .get_mut(tensor)
            .unwrap()
            .1
            .chunks_exact_mut(2)
        {
            value.copy_from_slice(&crate::ops::f32_to_f16(f32::NAN).to_le_bytes());
        }
        for rows in [1, 3] {
            let mut session =
                LlamaSession::from_source_with_compute(&source, 1, KvFormat::F16, 96, rows, policy)
                    .unwrap();
            let input = vec![1; rows * 2];
            if tensor == "output.weight" {
                assert!(session.forward_logits_chunked(&input, rows).is_err());
                assert_eq!(
                    session.seq_len, rows,
                    "only the final chunk projects logits"
                );
            } else {
                assert!(session.forward_chunk(&input, rows, 0, false).is_err());
                assert_eq!(session.seq_len, 0, "invalid hidden state must not commit");
            }
        }
    }
}

#[test]
fn llama_prefill_skips_unused_cpu_logits() {
    for residual_scale in [0.0, 0.5] {
        check_unused_prefill_logits(ComputePolicy::Cpu, residual_scale);
    }
}

#[test]
fn llama_prefill_cpu_projection_errors_preserve_prefix() {
    check_prefill_projection_errors(ComputePolicy::Cpu);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn llama_prefill_skips_unused_device_logits() {
    check_unused_prefill_logits(ComputePolicy::Vulkan, 0.0);
    check_prefill_projection_errors(ComputePolicy::Vulkan);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn llama_dense_device_prefill_decode_reset_and_failure() {
    use crate::compute::ComputePolicy;
    let source = fixture();
    for batch in [1, 3, 64] {
        let mut cpu = LlamaSession::from_source_with_compute(
            &source,
            1,
            KvFormat::F16,
            96,
            batch,
            ComputePolicy::Cpu,
        )
        .unwrap();
        let mut gpu = LlamaSession::from_source_with_compute(
            &source,
            1,
            KvFormat::F16,
            96,
            batch,
            ComputePolicy::Vulkan,
        )
        .unwrap();
        let tokens: Vec<_> = (0..65).map(|i| i % 8).collect();
        // Keep 32 decode positions within the fixture's context.
        let tokens = &tokens[..if batch == 64 { 63 } else { 5 }];
        for repeat in 0..2 {
            let mut reference = cpu.forward_logits_chunked(tokens, batch).unwrap();
            let mut actual = gpu.forward_logits_chunked(tokens, batch).unwrap();
            close(&actual, &reference);
            for step in 0..32 {
                let best = |values: &[f32]| {
                    values
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0 as u32
                };
                let token = best(&reference);
                assert_eq!(
                    best(&actual),
                    token,
                    "batch={batch} repeat={repeat} step={step} cpu={reference:?} gpu={actual:?}"
                );
                reference = cpu.forward_logits_chunked(&[token], batch).unwrap();
                actual = gpu.forward_logits_chunked(&[token], batch).unwrap();
                close(&actual, &reference);
            }
            assert_eq!(cpu.seq_len, gpu.seq_len);
            assert!(gpu.gpu.is_some(), "batch {batch} repeat {repeat} fell back");
            if let (
                crate::core::scratchpad::KvCache::F16(a),
                crate::core::scratchpad::KvCache::F16(b),
            ) = (&cpu.kv_cache, &gpu.kv_cache)
            {
                let a: Vec<_> =
                    a.k.iter()
                        .chain(&a.v)
                        .map(|&x| crate::ops::f16_to_f32(x))
                        .collect();
                let b: Vec<_> =
                    b.k.iter()
                        .chain(&b.v)
                        .map(|&x| crate::ops::f16_to_f32(x))
                        .collect();
                close(&b, &a);
            }
            cpu.reset();
            gpu.reset();
        }
        gpu.forward_logits_chunked(&[1], 1).unwrap();
        gpu.gpu.as_mut().unwrap().fail_after_row = Some(0);
        assert!(gpu.forward_logits_chunked(&[2], 1).is_err());
        assert_eq!(gpu.seq_len, 1);
        assert!(gpu.forward_logits_chunked(&[2], 1).is_err());
    }
}

#[test]
fn llama_dense_rejects_unsupported_semantics_before_device_setup() {
    for (name, value) in [
        ("llama.attention.sliding_window", MetaValue::Uint32(4)),
        ("llama.rope.dimension_count", MetaValue::Uint32(32)),
        ("llama.rope.scaling.attn_factor", MetaValue::Float32(2.0)),
        ("llama.embedding_scale", MetaValue::Float32(2.0)),
        ("llama.residual_scale", MetaValue::Float32(2.0)),
        ("llama.logit_scale", MetaValue::Float32(2.0)),
        ("llama.attn_logit_softcapping", MetaValue::Float32(30.0)),
    ] {
        let mut source = fixture();
        source.metadata.insert(name.into(), value);
        let cpu = LlamaSession::from_source_with_compute(
            &source,
            1,
            KvFormat::F16,
            96,
            3,
            crate::compute::ComputePolicy::Cpu,
        )
        .unwrap();
        assert!(super::dense::eligible(&cpu).is_err(), "{name}");
        #[cfg(feature = "vulkan")]
        {
            let _scope = crate::compute::ComputePolicy::Cpu.cpu_scope();
            let error = LlamaSession::from_source_with_compute(
                &source,
                1,
                KvFormat::F16,
                96,
                3,
                crate::compute::ComputePolicy::Vulkan,
            )
            .err()
            .unwrap();
            assert!(error.contains("standard Llama"), "{name}: {error}");
        }
    }
}

/// The loop architecture on the device.
///
/// The fixture is a two-weight-set model that runs its layers twice, so the
/// device has to repeat the weights over four logical layers, give each
/// logical layer its own KV slot, and normalise the residual stream between
/// the loops. The host runs the same model on the general path (the dense
/// CPU path is one weight set per layer), so this compares the two.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn nanbeige_loop_device_matches_cpu() {
    use crate::compute::{ComputePolicy, UsedBackend};
    let source = dense_fixture(0.0005, "nanbeige", 2);
    let mut cpu = LlamaSession::from_source_with_compute(
        &source,
        2,
        KvFormat::F16,
        96,
        1,
        ComputePolicy::Cpu,
    )
    .unwrap();
    let mut gpu = LlamaSession::from_source_with_compute(
        &source,
        2,
        KvFormat::F16,
        96,
        1,
        ComputePolicy::Vulkan,
    )
    .unwrap();
    // The logical layer count is the product of the weight sets and the
    // loops; the weights are the physical ones.
    assert_eq!(cpu.config.n_layer, 4);
    assert_eq!(cpu.weights.layers.len(), 2);
    let mut reference = cpu.forward_logits_chunked(&[1, 2, 3], 1).unwrap();
    let mut actual = gpu.forward_logits_chunked(&[1, 2, 3], 1).unwrap();
    close(&actual, &reference);
    for step in 0..8 {
        let best = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        let token = best(&reference);
        assert_eq!(best(&actual), token, "step {step}");
        reference = cpu.forward_logits_chunked(&[token], 1).unwrap();
        actual = gpu.forward_logits_chunked(&[token], 1).unwrap();
        close(&actual, &reference);
    }
    assert_eq!(gpu.used_backend(), UsedBackend::Vulkan);
}

#[test]
fn llama_dense_incremental_calls_preserve_cpu_state_and_check_bounds() {
    let source = fixture();
    let mut chunk =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, 3).unwrap();
    let mut token =
        LlamaSession::from_source_with_max_rows(&source, 1, KvFormat::F16, 96, 1).unwrap();
    chunk.forward_logits_chunked(&[1, 2, 3], 3).unwrap();
    token.forward_logits_chunked(&[1, 2, 3], 1).unwrap();
    close(
        &chunk.forward_logits_chunked(&[4, 5], 3).unwrap(),
        &token.forward_logits_chunked(&[4, 5], 1).unwrap(),
    );
    assert_eq!(chunk.seq_len, 5);
    assert!(chunk.forward_logits_chunked(&[99], 1).is_err());
    assert_eq!(chunk.seq_len, 5);
    chunk.reset();
    assert_eq!(chunk.seq_len, 0);
}

#[cfg(feature = "vulkan")]
fn mixed_fixture() -> DenseFixture {
    let mut source = fixture();
    for (name, (info, bytes)) in &mut source.tensors {
        let format = if name.contains("attn_q.weight") {
            GGMLType::Q8_0
        } else if name.contains("attn_k.weight") {
            GGMLType::Q4_0
        } else if name.contains("ffn_gate.weight")
            || name.contains("ffn_up.weight")
            || name.contains("attn_v.weight")
        {
            GGMLType::Q4K
        } else {
            continue;
        };
        let (block, size) = format.type_traits();
        let count = info.dims.iter().product::<u64>() as usize / block;
        bytes.clear();
        for row in 0..count {
            let mut packed = vec![0u8; size];
            packed[..2].copy_from_slice(&crate::ops::f32_to_f16(0.0005).to_le_bytes());
            match format {
                GGMLType::Q8_0 => {
                    for (i, v) in packed[2..].iter_mut().enumerate() {
                        *v = (((i + row) % 16) as i8 - 8) as u8;
                    }
                }
                GGMLType::Q4_0 => {
                    for (i, v) in packed[2..].iter_mut().enumerate() {
                        *v = ((i + row) % 16) as u8 | ((((i * 3 + row) % 16) as u8) << 4);
                    }
                }
                GGMLType::Q4K => {
                    packed[2..4].copy_from_slice(&crate::ops::f32_to_f16(0.0005).to_le_bytes());
                    packed[4..16].fill(1);
                    for (i, v) in packed[16..].iter_mut().enumerate() {
                        *v = ((i + row) % 16) as u8 | ((((i * 3 + row) % 16) as u8) << 4);
                    }
                }
                _ => unreachable!(),
            }
            bytes.extend(packed);
        }
        info.ggml_type = format;
    }
    source
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn llama_dense_device_mixed_quantization() {
    use crate::compute::ComputePolicy;
    let source = mixed_fixture();
    for batch in [1, 3, 64] {
        let mut cpu = LlamaSession::from_source_with_compute(
            &source,
            2,
            KvFormat::F16,
            96,
            batch,
            ComputePolicy::Cpu,
        )
        .unwrap();
        let mut gpu = LlamaSession::from_source_with_compute(
            &source,
            2,
            KvFormat::F16,
            96,
            batch,
            ComputePolicy::Vulkan,
        )
        .unwrap();
        let tokens: Vec<_> = (0..63).map(|i| i % 8).collect();
        let mut a = cpu.forward_logits_chunked(&tokens, batch).unwrap();
        let mut b = gpu.forward_logits_chunked(&tokens, batch).unwrap();
        for _ in 0..32 {
            close(&b, &a);
            let best = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32
            };
            let token = best(&a);
            assert_eq!(best(&b), token);
            a = cpu.forward_logits_chunked(&[token], 1).unwrap();
            b = gpu.forward_logits_chunked(&[token], 1).unwrap();
        }
        assert!(gpu.gpu.is_some());
    }
}
