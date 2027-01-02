//! Unit tests for the Qwen3.5 model + session layer.
//!
//! Position-builder tests live in `positions.rs`. Vision-encoder tests live in
//! `vision.rs`. This module covers:
//! - bit-exact `l2_norm` against the llama.cpp reference
//! - model loading (gated on `RMI_QWEN35_MODEL`)
//! - `Q8_0` quantized matmul dispatch (scalar fallback path)
//! - scratchpad sizing invariants
//! - dense-attention softmax + padded value reduction
//! - `Qwen35Session` state management + embed-lookup helpers

use crate::compute::ComputePolicy;

use super::forward::RecurrentInput;
use super::session::required_token_count;
use super::session::Qwen35Session;
use super::weights::MtpWeights;
use super::*;
use crate::core::scratchpad::KvCache;
use crate::core::tensor::GGMLType;
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::PreparedRows;
use crate::ops::kernel::{Kernel, QuantizedTensor, Weight};
use crate::ops::quant::{self, BlockQ8K};
use std::sync::Arc;

fn f32_test_weight(data: Vec<f32>, n_in: usize, n_out: usize) -> Weight<'static> {
    let mut weight = Weight::from_quantized(QuantizedTensor::F32 { data, n_in, n_out });
    weight.n_in = n_in;
    weight.n_out = n_out;
    weight
}

fn tiny_qwen4_session_model() -> Qwen35Model<'static> {
    use super::config::{Qwen35Moe, Qwen4Params};
    use super::weights::{Qwen35MoeWeights, Qwen4LayerWeights, Qwen4TrunkWeights};
    let mut model = tiny_recurrent_session_model();
    let weight = |n_in, n_out| f32_test_weight(vec![0.1; n_in * n_out], n_in, n_out);
    model.config.qwen4 = Some(Qwen4Params {
        hc: 2,
        hc_low_rank: 2,
        indexer_n_head: 1,
        indexer_head_dim: 2,
        indexer_top_k: 4,
        compress_ratios: vec![0],
        ple_layer: Some(0),
        ple_ngram_size: 2,
        ple_heads_per_ngram: 1,
        ple_conv_kernel: 2,
        ple_eos_token_id: 7,
        ple_image_token_id: 0,
        ple_layer_multipliers: vec![5, 7],
        ple_head_offsets: vec![0],
        ple_head_vocab_sizes: vec![7],
        ple_row_dim: 2,
    });
    model.config.moe = Some(Qwen35Moe {
        n_expert: 1,
        n_expert_used: 1,
        n_ff_exp: 1,
        n_ff_shexp: 0,
        weights_scale: 1.0,
        reference_arithmetic: true,
    });
    model.qwen4 = Some(Qwen4TrunkWeights {
        hc_head_norm: vec![1.0; 8],
        hc_head_down: weight(8, 2),
        hc_head_up: weight(2, 8),
        per_layer_tok_embd: Some(f32_test_weight(
            (0..14).map(|v| (v as f32 - 6.0) / 10.0).collect(),
            2,
            7,
        )),
        per_layer_tok_embd_scale: None,
    });
    let layer = &mut model.layers[0];
    layer.qwen4 = Some(Qwen4LayerWeights {
        hc_attn_norm: vec![1.0; 8],
        hc_attn_down: weight(8, 2),
        hc_attn_inject: weight(8, 2),
        hc_attn_up: weight(2, 8),
        hc_ffn_norm: vec![1.0; 8],
        hc_ffn_down: weight(8, 2),
        hc_ffn_inject: weight(8, 2),
        hc_ffn_up: weight(2, 8),
        ple_key: Some(weight(2, 8)),
        ple_value: Some(weight(2, 4)),
        ple_norm_key: Some(vec![1.0; 8]),
        ple_norm_query: Some(vec![1.0; 8]),
        ple_norm_conv: Some(vec![1.0; 8]),
        ple_conv1d: Some(vec![0.125; 16]),
        qsa: None,
    });
    layer.moe = Some(Qwen35MoeWeights {
        gate_inp: weight(4, 1),
        up_exps: &[0; 16],
        gate_exps: &[0; 16],
        down_exps: &[0; 16],
        up_type: GGMLType::F32,
        gate_type: GGMLType::F32,
        down_type: GGMLType::F32,
        round_bf16_expert_input: false,
        n_expert: 1,
        n_ff_exp: 1,
        n_embd: 4,
        stride_up: 16,
        stride_gate: 16,
        stride_down: 16,
        gate_inp_shexp: None,
        up_shexp: None,
        gate_shexp: None,
        down_shexp: None,
    });
    model
}

#[test]
fn qwen4_and_qwen35_constructors_reject_foreign_architectures() {
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    use crate::models::qwen4::Qwen4Model;
    struct ArchSource(MetaValue);
    impl TensorSource for ArchSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture").then_some(&self.0)
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            panic!("architecture must be rejected before loading tensors")
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            panic!("architecture must be rejected before loading tensors")
        }
    }
    let qwen35 = ArchSource(MetaValue::String("qwen35".into()));
    let error = match Qwen4Model::from_qwen4_source(&qwen35) {
        Ok(_) => panic!("Qwen4 must reject a qwen35 checkpoint"),
        Err(error) => error,
    };
    assert!(error.contains("qwen4exp"), "{error}");
    let qwen4 = ArchSource(MetaValue::String("qwen4exp".into()));
    let error = match Qwen35Model::from_source(&qwen4) {
        Ok(_) => panic!("Qwen3.5 must reject a qwen4exp checkpoint"),
        Err(error) => error,
    };
    assert!(error.contains("Qwen4Model::from_qwen4_source"), "{error}");
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a real Vulkan compute device"]
fn qwen4_hc_session_keeps_all_cpu_hidden_rows_and_falls_back_after_fence_failure() {
    use crate::vulkan::qwen4::VulkanOutput;
    let context = ComputePolicy::Auto
        .context()
        .unwrap()
        .expect("hardware Vulkan device");
    let new_model = || {
        let mut model = tiny_qwen4_session_model();
        model.qwen4.as_mut().unwrap().hc_head_norm =
            vec![0.51, 0.72, 0.83, 0.91, 1.04, 1.19, 1.27, 1.41];
        model.output_weight = f32_test_weight(
            (0..32).map(|i| (i as f32 * 0.4 + 0.3).sin()).collect(),
            4,
            8,
        );
        model
    };
    let mut a = new_model();
    let mut b = new_model();
    let pool = Arc::new(ComputePool::new(1));
    let mut cpu = super::session::Qwen35Session::new_with_compute(
        &mut a,
        8,
        4,
        pool.clone(),
        ComputePolicy::Cpu,
    )
    .unwrap();
    let mut gpu =
        super::session::Qwen35Session::new_with_compute(&mut b, 8, 4, pool, ComputePolicy::Cpu)
            .unwrap();
    // Test-only graph attachment avoids global opt-in mutation in the test process.
    gpu.scratch_mut().qwen4.as_mut().unwrap().vulkan_output = Some(VulkanOutput::Mixer {
        context,
        runtime: None,
        legacy_requested: false,
    });
    let ids = [1, 5, 7];
    let positions = [[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0]];
    let expected = cpu.step_with_tokens(&ids, &positions).unwrap();
    let observed = gpu.step_with_tokens(&ids, &positions).unwrap();
    assert!(observed
        .iter()
        .zip(&expected)
        .all(|(a, b)| (a - b).abs() < 1e-4));
    assert_eq!(gpu.last_hidden(3).unwrap(), cpu.last_hidden(3).unwrap());
    assert_eq!(gpu.scratch().qwen4.as_ref().unwrap().ple_tokens, ids);
    gpu.reset();
    cpu.reset();
    let before = context.compute_stats();
    let expected = cpu.step_with_tokens(&ids, &positions).unwrap();
    let observed = gpu.step_with_tokens(&ids, &positions).unwrap();
    assert!(observed
        .iter()
        .zip(&expected)
        .all(|(a, b)| (a - b).abs() < 1e-4));
    let warm = context.compute_stats().since(before);
    assert_eq!(warm.submissions, 1);
    assert_eq!(warm.transfer_submissions, 0);
    assert_eq!(warm.static_uploads, 0);
    assert_eq!(warm.host_write_bytes, 8 * 4);
    assert_eq!(warm.host_read_bytes, 8 * 4);
    let Some(VulkanOutput::Mixer {
        runtime: Some(runtime),
        ..
    }) = &gpu.scratch().qwen4.as_ref().unwrap().vulkan_output
    else {
        panic!("fused projection did not stay enabled")
    };
    runtime.fail_fence_for_test();
    let before_failure = context.compute_stats();
    let token = [2];
    let pos = [[3, 3, 3, 0]];
    let expected = cpu.step_with_tokens(&token, &pos).unwrap();
    let observed = gpu.step_with_tokens(&token, &pos).unwrap();
    assert_eq!(observed, expected);
    assert_eq!(gpu.last_hidden(1).unwrap(), cpu.last_hidden(1).unwrap());
    assert_eq!(
        gpu.scratch().qwen4.as_ref().unwrap().ple_tokens,
        [1, 5, 7, 2]
    );
    assert_eq!(gpu.processed_tokens(), 4);
    let failed = context.compute_stats().since(before_failure);
    assert_eq!(
        (
            failed.submissions,
            failed.static_uploads,
            failed.host_read_bytes
        ),
        (1, 0, 0)
    );
    let after_failure = context.compute_stats();
    let next = [3];
    let next_pos = [[4, 4, 4, 0]];
    assert_eq!(
        gpu.step_with_tokens(&next, &next_pos).unwrap(),
        cpu.step_with_tokens(&next, &next_pos).unwrap()
    );
    assert_eq!(gpu.last_hidden(1).unwrap(), cpu.last_hidden(1).unwrap());
    assert_eq!(gpu.processed_tokens(), 5);
    assert_eq!(
        gpu.scratch().qwen4.as_ref().unwrap().ple_tokens,
        [1, 5, 7, 2, 3]
    );
    assert_eq!(context.compute_stats().since(after_failure).submissions, 0);
    assert!(gpu
        .scratch()
        .qwen4
        .as_ref()
        .unwrap()
        .vulkan_output
        .is_none());
    let before = context.compute_stats();
    gpu.reset();
    cpu.reset();
    assert_eq!(
        gpu.step_with_tokens(&ids, &positions).unwrap(),
        cpu.step_with_tokens(&ids, &positions).unwrap()
    );
    assert_eq!(context.compute_stats().since(before).submissions, 0);
}

#[cfg(test)]
pub(crate) fn tiny_qwen4_mtp_model() -> Qwen35Model<'static> {
    use super::qwen4_qsa::QsaWeights;
    use super::weights::Qwen4MtpWeights;
    let mut model = tiny_qwen4_session_model();
    model.config.n_layer = 3;
    model.config.n_nextn = 1;
    model.config.is_recurrent = vec![true, false];
    let params = model.config.qwen4.as_mut().unwrap();
    params.indexer_head_dim = 4;
    params.indexer_top_k = 2;
    params.compress_ratios = vec![0, 2, 2];
    let dense_layer = || {
        let mut layer = tiny_dense_session_model().layers.remove(0);
        let mut with_hc = tiny_qwen4_session_model().layers.remove(0);
        with_hc.qwen4.as_mut().unwrap().qsa = Some(QsaWeights::two_row_test_fixture());
        layer.qwen4 = with_hc.qwen4;
        layer.moe = with_hc.moe;
        layer
    };
    model.layers.push(dense_layer());
    let mut draft = dense_layer();
    draft.wv = Some(f32_test_weight(vec![0.03; 16], 4, 4));
    draft.wo = Some(f32_test_weight(vec![-0.04; 16], 4, 4));
    model.output_weight = f32_test_weight(
        (0..32).map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.1).collect(),
        4,
        8,
    );
    model.qwen4_mtp = Some(Qwen4MtpWeights {
        layer: draft,
        eh_proj: f32_test_weight(
            (0..32)
                .map(|i| ((i * 3 % 13) as f32 - 4.0) * 0.04)
                .collect(),
            8,
            4,
        ),
        enorm: vec![0.75, 1.2, 0.9, 1.3],
        hnorm: vec![0.6, 0.8, 1.2, 0.9, 1.3, 1.1, 0.7, 0.4],
        hc_head_norm: vec![1.1, 0.8, 1.4, 0.6, 0.7, 1.1, 0.5, 0.8],
        hc_head_down: f32_test_weight(vec![0.17; 16], 8, 2),
        hc_head_up: f32_test_weight(vec![-0.14; 16], 2, 8),
    });
    model
}

#[test]
fn qwen4_ple_chunk_decode_and_reset_agree() {
    let tokens = [1, 5, 7, 2];
    let positions = [[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0], [3, 3, 3, 0]];
    let mut model = tiny_qwen4_session_model();
    let pool = Arc::new(ComputePool::new(1));
    let mut session =
        Qwen35Session::new_with_compute(&mut model, 4, 4, pool, ComputePolicy::Cpu).unwrap();
    let baseline = session.step_with_tokens(&tokens, &positions).unwrap();
    assert!(baseline.iter().all(|x| x.is_finite()));
    session.reset();
    let embeddings = session.embed_tokens(&tokens[..2]).unwrap();
    assert!(session
        .step(&embeddings, 2, &positions[..2])
        .unwrap_err()
        .contains("one token ID"));
    session
        .step_with_tokens(&tokens[..2], &positions[..2])
        .unwrap();
    session.fail_cpu_chunk_after_row_for_test(0);
    assert!(session
        .step_with_tokens(&tokens[2..], &positions[2..])
        .is_err());
    assert_eq!(session.processed_tokens(), 2);
    session
        .step_with_tokens(&tokens[2..3], &positions[2..3])
        .unwrap();
    let decoded = session
        .step_with_tokens(&tokens[3..], &positions[3..])
        .unwrap();
    assert!(decoded
        .iter()
        .zip(&baseline)
        .all(|(a, b)| (a - b).abs() < 1e-5));
}

#[test]
fn qwen35_model_rejects_edge0_architecture() {
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};

    struct Edge0Source(MetaValue);
    impl TensorSource for Edge0Source {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture").then_some(&self.0)
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }

    let source = Edge0Source(MetaValue::String("edge0".into()));
    let error = match Qwen35Model::from_source(&source) {
        Ok(_) => panic!("Edge0 must not construct Qwen35Model"),
        Err(error) => error,
    };
    assert!(error.contains("Edge0Model"), "{error}");
}

#[test]
fn qwen35_bf16_matmul_rounds_activations_before_dot() {
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    struct Source(TensorInfo, Vec<u8>);
    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            Some(&self.0)
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            Some(&self.1)
        }
    }
    let source = Source(
        TensorInfo {
            name: "blk.0.attn_qkv.weight".into(),
            dims: vec![3, 1],
            ggml_type: GGMLType::BF16,
            offset: 0,
        },
        [1.0f32, 2.0, -1.0]
            .into_iter()
            .flat_map(|x| crate::ops::f32_to_bf16(x).to_le_bytes())
            .collect(),
    );
    let weight = super::weights::load_weight(&source, &source.0.name).unwrap();
    let input = [1.00390625, 1.01171875, 0.501953125];
    // RNE BF16 inputs are 1.0, 1.015625, 0.5; llama.cpp's scalar dot = 2.53125.
    assert_eq!(weight.matmul(&input)[0].to_bits(), 2.53125f32.to_bits());
}

fn dense_test_config(n_ctx: usize) -> Qwen35Config {
    Qwen35Config {
        n_nextn: 0,
        n_embd: 32,
        n_layer: 1,
        n_head: 4,
        n_head_kv: 1,
        n_ff: 64,
        n_ctx,
        vocab_size: 32,
        rope_freq_base: 1_000_000.0,
        norm_eps: 1e-6,
        rope_dimension_count: 8,
        rope_dimension_sections: [2; 4],
        ssm_d_conv: 2,
        ssm_d_state: 8,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 8,
        full_attention_interval: 1,
        is_recurrent: vec![false],
        key_length: 32,
        value_length: 8,
        bidirectional: false,
        moe: None,
        qwen4: None,
    }
}

fn tiny_dense_model(k_weight: [f32; 4], v_weight: [f32; 4]) -> Qwen35Model<'static> {
    let config = Qwen35Config {
        n_nextn: 0,
        n_embd: 2,
        n_layer: 1,
        n_head: 1,
        n_head_kv: 1,
        n_ff: 2,
        n_ctx: 256,
        vocab_size: 2,
        rope_freq_base: 1_000_000.0,
        norm_eps: 0.0,
        rope_dimension_count: 2,
        rope_dimension_sections: [0; 4],
        ssm_d_conv: 1,
        ssm_d_state: 2,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 2,
        full_attention_interval: 1,
        is_recurrent: vec![false],
        key_length: 2,
        value_length: 2,
        bidirectional: false,
        moe: None,
        qwen4: None,
    };
    let weight = |data: Vec<f32>, n_rows| {
        let n_in = data.len() / n_rows;
        f32_test_weight(data, n_in, n_rows)
    };
    let identity = || weight(vec![1.0, 0.0, 0.0, 1.0], 2);
    let layer = Qwen35LayerWeights {
        attn_norm: vec![1.0; 2],
        attn_post_norm: vec![1.0; 2],
        qwen4: None,
        wq: Some(weight(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4)),
        wk: Some(weight(k_weight.to_vec(), 2)),
        wv: Some(weight(v_weight.to_vec(), 2)),
        wo: Some(identity()),
        attn_q_norm: Some(vec![1.0; 2]),
        attn_k_norm: Some(vec![4.0, 1.0]),
        wqkv: None,
        wqkv_gate: None,
        ssm_conv1d: None,
        ssm_dt: None,
        ssm_a: None,
        ssm_beta: None,
        ssm_alpha: None,
        ssm_norm: None,
        ssm_out: None,
        ffn_gate: Some(identity()),
        ffn_up: Some(identity()),
        ffn_down: Some(identity()),
        moe: None,
    };
    Qwen35Model {
        interleaved_mrope: false,
        config,
        tok_embd: f32_test_weight(Vec::new(), 0, 0),
        output_norm: vec![1.0; 2],
        output_weight: identity(),
        layers: vec![layer],
        mtp: None,
        qwen4_mtp: None,
        qwen4: None,
        #[cfg(feature = "vulkan")]
        tiled_q8_prefill: false,
        #[cfg(feature = "vulkan")]
        gpu: None,
        #[cfg(feature = "vulkan")]
        mapped_file: None,
        cls_score: None,
        cls_score_bias: Vec::new(),
    }
}

struct RejectQ8KKernel;

impl Kernel for RejectQ8KKernel {
    fn forward_prequantized(
        &self,
        _input_q8: &[u8],
        _input_scales: &[f32],
        output: &mut [f32],
        _n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let per_thread = n_out.div_ceil(nth);
        let start = ith * per_thread;
        let end = (start + per_thread).min(n_out);
        output[start..end].fill(0.0);
    }

    fn forward_prepared(
        &self,
        _input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        q8_k: Option<&[BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        assert!(
            q8_k.is_none(),
            "non-K-quant weights must not receive Q8_K input"
        );
        self.forward_prequantized(input_q8, input_scales, output, n_in, n_out, ith, nth);
    }
}

fn reject_q8k_weight(n_in: usize, n_out: usize) -> Weight<'static> {
    Weight {
        kernel: Box::new(RejectQ8KKernel),
        ggml_type: GGMLType::F32,
        n_in,
        n_out,
    }
}

#[test]
fn qwen35_non_k_quant_weights_do_not_receive_q8_k_input() {
    let mut model = tiny_dense_model([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    let layer = &mut model.layers[0];
    layer.wq = Some(reject_q8k_weight(2, 4));
    layer.wk = Some(reject_q8k_weight(2, 2));
    layer.wv = Some(reject_q8k_weight(2, 2));
    layer.ffn_gate = Some(reject_q8k_weight(2, 2));
    layer.ffn_up = Some(reject_q8k_weight(2, 2));

    let mut scratch = Qwen35Scratchpad::new(&model.config, 1);
    let mut kv_cache = KvCache::new_f32(1, model.config.n_ctx, 2);
    let pool = ComputePool::new(1);
    let hidden = [1.0, 0.0];

    scratch.x[..2].copy_from_slice(&hidden);
    model
        .forward(1, &mut kv_cache, &mut scratch, &pool, &[[0; 4]])
        .unwrap();
}

#[test]
#[should_panic(expected = "Qwen3.5 attention input width 2 must be a multiple of 256")]
fn qwen35_k_quant_weights_reject_non_block_width() {
    let mut model = tiny_dense_model([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    let mut bad_wq = reject_q8k_weight(2, 4);
    bad_wq.ggml_type = GGMLType::Q4K;
    model.layers[0].wq = Some(bad_wq);

    let mut scratch = Qwen35Scratchpad::new(&model.config, 1);
    let mut kv_cache = KvCache::new_f32(1, model.config.n_ctx, 2);
    let pool = ComputePool::new(1);
    scratch.x[..2].copy_from_slice(&[1.0, 0.0]);
    let _ = model.forward(1, &mut kv_cache, &mut scratch, &pool, &[[0; 4]]);
}

#[test]
fn qwen35_gdn_norm_matches_pinned_llama_cpp_numerically() {
    // Holo4 token 248045, layer 0, head 0, captured from the pinned
    // llama.cpp b96806d `ggml_l2_norm` (eps = 1e-6). The older golden came
    // from 11fe0215's `build_gdn_l2_norm`, which put the epsilon inside the
    // square root; upstream moved it to a floor on the norm, and the two
    // differ by a few ULP.
    const INPUT_BITS: [u32; 128] = [
        0x3b314673, 0xbcd3cc3c, 0x3ac03a72, 0xbc665313, 0xbb8ce72d, 0x394956d0, 0x3cb3b1a4,
        0x3d2d63a7, 0xbd4432a2, 0x3b9e0daf, 0xbd454c6e, 0xbd0c2a00, 0xbc52b8e4, 0xbc26d947,
        0x3c52681d, 0x3c7d27ce, 0xbb04c994, 0x39186d4c, 0x3ab50494, 0xbbad7a37, 0xbc3aa816,
        0x3c709926, 0xbd023fe1, 0xbb1deced, 0xbb96f74d, 0x39702d9e, 0xbb2ec019, 0xbbb1b57e,
        0xba0a624d, 0xbc9ecf17, 0x3a3b896a, 0xbbda97be, 0xbb584933, 0xbbb7f206, 0xbcd43915,
        0xbb248636, 0xb9b8c7d6, 0x3ab2b2fb, 0xbab28506, 0xbc89bae6, 0xb98a9e66, 0x3927b1ba,
        0x3992fa6e, 0x3b1076ac, 0x3c780e4d, 0xbc3845d7, 0xbcecdf07, 0x3cc35da7, 0xbc9c43f4,
        0x3c7cfbb0, 0xba29b845, 0xb9426d83, 0xbce6e917, 0xba8513fd, 0x3cf09e99, 0xbac795da,
        0x3c9627b3, 0xbc158569, 0xba1e227b, 0xbcd4caee, 0xb8ea0558, 0x3a5312fb, 0xbca3eb3e,
        0x3ba28167, 0xbb6e3b70, 0x38c25258, 0xbc3734a9, 0xbc974ab4, 0xbc626a45, 0xbb8f8e97,
        0x3c106b26, 0xbc20e625, 0xbc6b3698, 0x3912b427, 0x3d252b07, 0xbc346737, 0xbc05008f,
        0xbd087b49, 0xbc4bbc50, 0x3d0e6711, 0x3b038c3a, 0x3b885cbc, 0xbcb6be5a, 0x3cb44f19,
        0x3bc259c5, 0xbca1e5f7, 0x3906a7a0, 0x3b41c46a, 0xbd06228b, 0xbce3e0cf, 0xbce3c22c,
        0xbc2d1f87, 0xbc73902f, 0xbc08c8f7, 0xba542758, 0x3bab3ad3, 0xb8291ee9, 0x3c19f953,
        0xbc866fcc, 0xbd1bcd0f, 0x3c19aeb1, 0x3cffe3a0, 0x3881396a, 0xbcc819f6, 0xba2b12d6,
        0x3c987165, 0xbe587097, 0xbc284abb, 0xbcd8690d, 0x3d439a11, 0xbb39e030, 0x3f8c382d,
        0x3bb31f34, 0xbca198c5, 0x3ab43a43, 0xb6a90963, 0xbbfe4bc2, 0x3bc05db5, 0x3b5d6787,
        0xbc61c462, 0x3d052fdc, 0xb9d086cd, 0xbc657353, 0xbc35c2d0, 0xbcc4778b, 0x3ae26c27,
        0xba2aede9, 0x3c0b4aa0,
    ];
    const EXPECTED_BITS: [u32; 128] = [
        0x3b1c8cf8, 0xbcbb0990, 0x3aa9c173, 0xbc4b65f0, 0xbb78dc7b, 0x3931cd26, 0x3c9eafc6,
        0x3d191e78, 0xbd2d42d7, 0x3b8b9378, 0xbd2e3bb1, 0xbcf78e5c, 0xbc3a1669, 0xbc1357d7,
        0x3c39cf13, 0x3c5f8f61, 0xbaea870d, 0x39069b79, 0x3a9fdb16, 0xbb993265, 0xbc24d5d7,
        0x3c54788a, 0xbce60b8f, 0xbb0b768b, 0xbb855133, 0x39541995, 0xbb1a522e, 0xbb9cef08,
        0xb9f46982, 0xbc8c3e44, 0x3a259cd3, 0xbbc109b7, 0xbb3f0035, 0xbba270eb, 0xbcbb69b0,
        0xbb114a57, 0xb9a32dbc, 0x3a9dcee2, 0xba9da64d, 0xbc7341d8, 0xb974d3a7, 0x391416fc,
        0x3981cbad, 0x3aff265a, 0x3c5b0e80, 0xbc22baef, 0xbcd12df6, 0x3cac86c2, 0xbc89ff40,
        0x3c5f686d, 0xba15e0e8, 0xb92bb2b1, 0xbccbea6a, 0xba6b0a79, 0x3cd47d5a, 0xbab040ad,
        0x3c8499de, 0xbc040a8d, 0xba0ba5d6, 0xbcbbea7c, 0xb8cea995, 0x3a3a65f8, 0xbc90c17d,
        0x3b8f81f3, 0xbb5261a4, 0x38ab9ab3, 0xbc21c9b1, 0xbc859ada, 0xbc47f222, 0xbb7d8c74,
        0x3bff1200, 0xbc0e16c5, 0xbc4fb726, 0x39018d9d, 0x3d11dbe3, 0xbc1f501f, 0xbbeae828,
        0xbcf10d59, 0xbc33eaed, 0x3cfb8280, 0x3ae8568c, 0x3b70d763, 0xbca16137, 0x3c9f3ad3,
        0x3baba142, 0xbc8ef8af, 0x38edd35f, 0x3b2b1d5c, 0xbcece853, 0xbcc93ce3, 0xbcc921d5,
        0xbc18e24f, 0xbc5716d7, 0xbbf1968b, 0xba3b5a06, 0x3b973645, 0xb815597a, 0x3c07f934,
        0xbc6d70c5, 0xbd099642, 0x3c07b74c, 0x3ce1f964, 0x38643bff, 0xbcb0b557, 0xba1712f5,
        0x3c869f18, 0xbe3f22fe, 0xbc149e1a, 0xbcbf1c56, 0x3d2cbc1c, 0xbb242550, 0x3f77a765,
        0x3b9e2e75, 0xbc8eb483, 0x3a9f286c, 0xb6954678, 0xbbe09135, 0x3ba9e097, 0x3b43855a,
        0xbc475fa4, 0x3ceb3bb3, 0xb9b82608, 0xbc4aa058, 0xbc208315, 0xbcad7fb1, 0x3ac7f3cc,
        0xba16f259, 0x3bf603d6,
    ];

    let mut actual = INPUT_BITS.map(f32::from_bits);
    super::util::l2_norm(&mut actual, 1e-6);
    for (actual, expected) in actual.into_iter().zip(EXPECTED_BITS.map(f32::from_bits)) {
        assert!((actual - expected).abs() < 2e-7, "{actual} != {expected}");
    }
}

#[test]
fn qwen35_gdn_norm_floors_the_norm_at_eps() {
    // ggml's `ggml_l2_norm` scales by `1 / max(sqrt(sum(x²)), eps)`: the
    // epsilon floors the norm instead of being added inside the square
    // root, so a vector far below the epsilon is scaled up to `eps` rather
    // than to `sqrt(eps)`.
    let mut tiny = [1e-8f32; 128];
    super::util::l2_norm(&mut tiny, 1e-6);
    for value in tiny {
        assert!((value - 1e-2).abs() < 1e-9, "{value}");
    }
    let mut zero = [0.0; 128];
    super::util::l2_norm(&mut zero, 1e-6);
    assert_eq!(zero, [0.0; 128]);
}

#[test]
fn qwen35_gdn_norm_differs_from_the_pre_b96806d_formula_by_eps_over_two_sum() {
    // llama.cpp used `build_gdn_l2_norm` (`x / sqrt(sum(x^2) + eps)`) before
    // `b96806d`. The two formulas differ by `eps / (2 * sum)` relative, so a
    // model compared against a pre-`b96806d` Oracle carries exactly that
    // error -- it is a formula-version difference, not an implementation
    // defect.
    const EPS: f32 = 1e-5;
    let input: Vec<f32> = (0..128).map(|index| 0.1 + (index as f32) * 0.001).collect();
    let sum: f64 = input
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum();

    let mut upstream = input.clone();
    super::util::l2_norm(&mut upstream, EPS);
    let mut legacy = input.clone();
    super::util::l2_norm_legacy(&mut legacy, EPS);

    let expected = EPS as f64 / (2.0 * sum);
    for (upstream, legacy) in upstream.iter().zip(&legacy) {
        let relative = ((upstream - legacy) / legacy).abs() as f64;
        // The difference itself is around 1e-7 of a value near 0.1, so the
        // f32 resolution of the two results bounds how exactly the relative
        // difference can be measured.
        assert!(
            (relative - expected).abs() <= expected * 0.1,
            "relative difference {relative} is not the expected {expected}"
        );
    }
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_QWEN35_PROMPT_TOKENS"]
fn qwen35moe_single_token_trace() {
    // Runs exactly one token so the MoE checkpoints can be joined against the
    // oracle on (name, layer, step=0).
    //
    // The tokens come from an env var rather than a prompt string on purpose.
    // The oracle prints the ids it tokenised and then processes that many
    // tokens; re-tokenising the same text here could add a BOS or split
    // differently and quietly compare two different tokens. Handing both sides
    // the same ids is the only way "one token" means one token on both.
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let ids = std::env::var("RMI_QWEN35_PROMPT_TOKENS")
        .expect("RMI_QWEN35_PROMPT_TOKENS must be a comma-separated list");
    let tokens: Vec<u32> = ids
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("token id must be a u32"))
        .collect();
    assert!(
        !tokens.is_empty(),
        "RMI_QWEN35_PROMPT_TOKENS must name at least one token"
    );

    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
    let n_ctx = model.config.n_ctx.min(tokens.len() + 1);
    let pool = session_pool();
    let mut session =
        Qwen35Session::new_with_prefill_batch_size(&mut model, n_ctx, tokens.len(), pool).unwrap();
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|i| [i; 4]).collect();
    // The trace is emitted from moe.rs during this call; nothing to assert here
    // beyond it succeeding, because the comparison is done offline by
    // tools/oracle/qwen35/check_moe.py against the oracle's manifest.
    session.step_with_tokens(&tokens, &positions).unwrap();
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_QWEN35_PROMPT_TOKENS"]
fn qwen35_mtp_head_drafts_the_token_the_target_would_pick() {
    // The MTP head is the block after the main stack: it takes the target's
    // last hidden state and the next token and predicts the token after that.
    // The number that says whether the head is wired up correctly is the
    // acceptance rate -- how many drafts the target would have accepted.
    // llama.cpp reports 0.656 for the same model and prompt
    // (`llama-server --spec-type draft-mtp`).
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let ids = std::env::var("RMI_QWEN35_PROMPT_TOKENS")
        .expect("RMI_QWEN35_PROMPT_TOKENS must be a comma-separated list");
    let tokens: Vec<u32> = ids
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("token id must be a u32"))
        .collect();
    assert!(
        !tokens.is_empty(),
        "the prompt must name at least one token"
    );
    let steps: usize = std::env::var("RMI_QWEN35_MTP_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);
    let drafts_per_step: usize = std::env::var("RMI_QWEN35_MTP_DRAFTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);

    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
    assert!(
        model.mtp.is_some(),
        "the checkpoint has no MTP head, so there is nothing to draft"
    );
    let n_ctx = model
        .config
        .n_ctx
        .min(tokens.len() + steps + drafts_per_step + 2);
    let pool = session_pool();
    let mut session =
        Qwen35Session::new_with_prefill_batch_size(&mut model, n_ctx, tokens.len(), pool).unwrap();

    // Prefill, then keep the target's own greedy sequence as the reference
    // the drafts are checked against.
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    let mut logits = session.step_with_tokens(&tokens, &positions).unwrap();
    // The head's KV cache has to cover the committed prompt before the first
    // draft: the draft block attends over the committed positions, so a
    // cache that starts at the first generated token would leave the draft
    // with almost no context.
    let prompt_hidden = session.last_hidden(tokens.len()).unwrap().to_vec();
    let prompt_positions: Vec<usize> = (0..tokens.len()).collect();
    session
        .mtp_catch_up(&tokens, &prompt_positions, &prompt_hidden)
        .unwrap();
    let mut generated: Vec<u32> = Vec::new();
    let mut drafts: Vec<Vec<u32>> = Vec::new();
    let mut position = tokens.len();

    for _ in 0..steps {
        let token = crate::ops::sampling::argmax(&logits) as u32;
        generated.push(token);

        // The head runs at the position of the token it is given and pairs it
        // with the hidden state of the position before it, so its logits are
        // the token after that one.
        let proposed = session
            .mtp_draft_tokens(token, position, drafts_per_step)
            .unwrap();
        drafts.push(proposed);

        // Feed the target its own greedy token and keep going.
        logits = session
            .step_with_tokens(&[token], &[[position, position, position, 0]])
            .unwrap();
        // The committed token now has a hidden state of its own: catch the
        // head's KV cache up with it so the next draft sees it.
        let hidden = session.last_hidden_state().unwrap().to_vec();
        session
            .mtp_catch_up(&[token], &[position], &hidden)
            .unwrap();
        position += 1;
    }

    // The drafts are checked against the target's own sequence: draft `i` of
    // step `s` should be the token the target produces at step `s + i + 1`.
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    for (step, proposed) in drafts.iter().enumerate() {
        for (offset, &token) in proposed.iter().enumerate() {
            let target = step + offset + 1;
            drafted += 1;
            if target < generated.len() && generated[target] == token {
                accepted += 1;
            }
        }
    }
    eprintln!("Qwen3.5 MTP target tokens: {generated:?}");
    eprintln!("Qwen3.5 MTP drafts: {drafts:?}");
    eprintln!(
        "Qwen3.5 MTP acceptance = {:.4} ({accepted} accepted / {drafted} drafted)",
        accepted as f64 / drafted.max(1) as f64
    );
    assert!(drafted > 0, "no drafts were produced");
    // A head that is wired up wrongly drafts noise, and noise is accepted
    // at the rate of a coin flip at best. llama.cpp measures 0.656 for this
    // model, so anything below a quarter means the head is not working.
    assert!(
        accepted * 4 >= drafted,
        "MTP acceptance {accepted}/{drafted} is too low for a working draft head"
    );
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_QWEN35_PROMPT_TOKENS"]
fn qwen35_mtp_speculative_decoding_matches_greedy() {
    // Speculative decoding has to produce exactly the tokens the target
    // would have produced on its own -- that is the whole point of the
    // verify/accept loop. The number that says whether the draft head is
    // any good is the acceptance rate: how many of the drafted tokens the
    // target accepted.
    //
    // llama.cpp measures 10/19 for the same model and prompt
    // (`llama-server --spec-type draft-mtp --spec-draft-n-max 4`).
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let ids = std::env::var("RMI_QWEN35_PROMPT_TOKENS")
        .expect("RMI_QWEN35_PROMPT_TOKENS must be a comma-separated list");
    let tokens: Vec<u32> = ids
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.parse().expect("token id must be a u32"))
        .collect();
    assert!(
        !tokens.is_empty(),
        "the prompt must name at least one token"
    );
    let steps: usize = std::env::var("RMI_QWEN35_MTP_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16);
    let drafts_per_step: usize = std::env::var("RMI_QWEN35_MTP_DRAFTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);

    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
    assert!(
        model.mtp.is_some(),
        "the checkpoint has no MTP head, so there is nothing to draft"
    );
    // The verification writes the KV of the rejected drafts too, so the
    // cache has to hold the whole run.
    let n_ctx = model
        .config
        .n_ctx
        .min(tokens.len() + steps * (drafts_per_step + 1) + 2);
    let pool = session_pool();
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    // `RMI_QWEN35_MTP_DEVICE=1` runs the target on the device; the draft
    // head stays on the CPU either way. Without the flag the session uses
    // whatever the build and the machine offer.
    #[cfg(feature = "vulkan")]
    let policy = if std::env::var("RMI_QWEN35_MTP_DEVICE").is_ok_and(|value| value == "1") {
        crate::compute::ComputePolicy::Vulkan
    } else {
        crate::compute::ComputePolicy::legacy()
    };
    #[cfg(not(feature = "vulkan"))]
    let policy = crate::compute::ComputePolicy::legacy();

    // The reference: the target on its own.
    let mut greedy: Vec<u32> = Vec::with_capacity(steps);
    {
        let mut session =
            Qwen35Session::new_with_compute(&mut model, n_ctx, tokens.len(), pool.clone(), policy)
                .unwrap();
        let mut logits = session.step_with_tokens(&tokens, &positions).unwrap();
        let mut position = tokens.len();
        for _ in 0..steps {
            let token = crate::ops::sampling::argmax(&logits) as u32;
            greedy.push(token);
            logits = session
                .step_with_tokens(&[token], &[[position, position, position, 0]])
                .unwrap();
            position += 1;
        }
    }

    // The same run with the draft head.
    let mut speculative: Vec<u32> = Vec::with_capacity(steps);
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    let mut rounds = 0usize;
    {
        let mut session =
            Qwen35Session::new_with_compute(&mut model, n_ctx, tokens.len(), pool.clone(), policy)
                .unwrap();
        #[cfg(all(test, feature = "vulkan"))]
        eprintln!(
            "Qwen3.5 MTP target backend: {}",
            if session.gpu_enabled_for_test() {
                "vulkan"
            } else {
                "cpu"
            }
        );
        // The draft context has to cover the prompt before the first draft:
        // the draft block attends over the committed positions. The prefill
        // hands the head the target's hidden state of every prompt row.
        let mut logits = session.prefill_with_mtp(&tokens, &positions).unwrap();

        let mut position = tokens.len();
        let mut bonus = crate::ops::sampling::argmax(&logits) as u32;
        while speculative.len() < steps {
            let step = session
                .mtp_speculative_step(bonus, position, drafts_per_step)
                .unwrap();
            accepted += step.accepted;
            drafted += step.drafted;
            rounds += 1;
            position += step.tokens.len();
            bonus = step.next;

            for token in step.tokens {
                speculative.push(token);
                if speculative.len() >= steps {
                    break;
                }
            }
        }
    }

    eprintln!("Qwen3.5 MTP greedy tokens: {greedy:?}");
    eprintln!("Qwen3.5 MTP speculative tokens: {speculative:?}");
    eprintln!(
        "Qwen3.5 MTP acceptance = {:.4} ({accepted} accepted / {drafted} drafted, {rounds} rounds)",
        accepted as f64 / drafted.max(1) as f64
    );

    assert_eq!(
        greedy, speculative,
        "speculative decoding must produce the target's own tokens"
    );
    assert!(drafted > 0, "no drafts were produced");
    // A head that is wired up wrongly drafts noise, and noise is accepted at
    // the rate of a coin flip at best.
    assert!(
        accepted * 4 >= drafted,
        "MTP acceptance {accepted}/{drafted} is too low for a working draft head"
    );
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_DFLASH_SIDECAR"]
fn qwen35_dspark_speculative_decoding_matches_greedy() {
    dspark_greedy_parity(ComputePolicy::Cpu, DsparkCase::OneChunk);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_DFLASH_SIDECAR"]
fn qwen35_dspark_speculative_decoding_matches_greedy_on_the_device() {
    // The same contract on the device: the sidecar changes how many
    // forward passes the tokens take, never which tokens come out. The
    // reference is the device's own greedy output -- the backends sum in a
    // different order, so their greedy outputs differ in the last bits and
    // the two runs are not expected to match across backends.
    crate::ops::enable_gpu();
    assert!(
        crate::ops::get_vulkan_context().is_some(),
        "the DSpark device path needs a Vulkan device"
    );
    dspark_greedy_parity(ComputePolicy::Auto, DsparkCase::OneChunk);
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_DFLASH_SIDECAR"]
fn qwen35_dspark_speculative_decoding_matches_greedy_with_a_chunked_prefill() {
    dspark_greedy_parity(ComputePolicy::Cpu, DsparkCase::ChunkedPrefill);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires RMI_QWEN35_MODEL and RMI_DFLASH_SIDECAR"]
fn qwen35_dspark_speculative_decoding_matches_greedy_on_the_device_with_a_chunked_prefill() {
    crate::ops::enable_gpu();
    assert!(
        crate::ops::get_vulkan_context().is_some(),
        "the DSpark device path needs a Vulkan device"
    );
    dspark_greedy_parity(ComputePolicy::Auto, DsparkCase::ChunkedPrefill);
}

/// The shape of a DSpark run.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
enum DsparkCase {
    /// The prompt fits in one prefill chunk.
    OneChunk,
    /// The prompt is longer than the prefill chunk: the prefill runs in
    /// several chunks, and the per-layer capture is placed per chunk -- the
    /// sidecar reads each chunk's rows as they come.
    ChunkedPrefill,
}

/// The DSpark round against the target's own greedy output.
///
/// `policy` picks the backend the target runs on.
#[cfg(test)]
fn dspark_greedy_parity(policy: ComputePolicy, case: DsparkCase) {
    // Speculative decoding has to produce exactly the tokens the target
    // would have produced on its own -- that is the whole point of the
    // verify/accept loop. The number that says whether the DSpark sidecar
    // is any good is the acceptance rate: how many of the drafted tokens
    // the target accepted.
    //
    // The prompt is tokenised with the target's own embedded tokenizer so
    // the ids mean the same tokens on both sides.
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let sidecar_path = std::env::var("RMI_DFLASH_SIDECAR").expect("RMI_DFLASH_SIDECAR must be set");
    let steps: usize = std::env::var("RMI_QWEN35_DSPARK_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16);
    let drafts_per_step: usize = std::env::var("RMI_QWEN35_DSPARK_DRAFTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8);

    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let sidecar_source = crate::open_model_source(
        std::path::Path::new(&sidecar_path),
        crate::ComponentRole::Llm,
    )
    .unwrap();
    let tokenizer = crate::core::tokenizer::BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })
    .unwrap();
    let (prompt, chunked_batch) = match case {
        DsparkCase::OneChunk => ("The capital of France is", None),
        DsparkCase::ChunkedPrefill => (
            "The capital of France is a city that many travellers like to visit",
            Some(drafts_per_step + 1),
        ),
    };
    let tokens = tokenizer.encode(prompt, crate::core::tokenizer::EncodeOptions::default());
    assert!(
        !tokens.is_empty(),
        "the prompt must tokenize to at least one token"
    );
    let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
    // The verification writes the KV of the rejected drafts too, so the
    // caches have to hold the whole run.
    let n_ctx = model
        .config
        .n_ctx
        .min(tokens.len() + steps * (drafts_per_step + 1) + 2);
    let pool = session_pool();
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    // The scratchpad is sized for the larger of the prompt chunk and the
    // verification batch (the anchor plus the draft).
    let batch = chunked_batch.unwrap_or_else(|| tokens.len().max(drafts_per_step + 1));
    if let Some(chunked) = chunked_batch {
        assert!(
            tokens.len() > chunked,
            "the chunked-prefill case needs a prompt longer than its chunk"
        );
    }

    // The reference: the target on its own.
    let mut greedy: Vec<u32> = Vec::with_capacity(steps);
    {
        let mut session =
            Qwen35Session::new_with_compute(&mut model, n_ctx, batch, pool.clone(), policy)
                .unwrap();
        // The backend the session actually picked has to be the one the
        // caller asked for: a device that silently fell back to the CPU
        // would make the device case pass without testing the device.
        #[cfg(feature = "vulkan")]
        assert_eq!(
            session.gpu_enabled_for_test(),
            policy != ComputePolicy::Cpu,
            "the DSpark reference did not run on the expected backend"
        );
        let mut logits = session.step_with_tokens(&tokens, &positions).unwrap();
        let mut position = tokens.len();
        for _ in 0..steps {
            let token = crate::ops::sampling::argmax(&logits) as u32;
            greedy.push(token);
            logits = session
                .step_with_tokens(&[token], &[[position, position, position, 0]])
                .unwrap();
            position += 1;
        }
    }

    // The same run with the sidecar drafting.
    let mut speculative: Vec<u32> = Vec::with_capacity(steps);
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    let mut rounds = 0usize;
    {
        // The verification projects the logits of every row of its batch, so
        // the device arena has to hold them: the anchor plus the drafts. The
        // rollback of a rejected draft replays the recurrent state from the
        // layers' projections, so the arena has to hold those too.
        let mut session = Qwen35Session::new_with_compute_and_row_logits(
            &mut model,
            n_ctx,
            batch,
            pool.clone(),
            policy,
            drafts_per_step + 1,
            true,
        )
        .unwrap();
        #[cfg(feature = "vulkan")]
        assert_eq!(
            session.gpu_enabled_for_test(),
            policy != ComputePolicy::Cpu,
            "the DSpark round did not run on the expected backend"
        );
        let dflash_weights =
            crate::models::dflash::trunk::weights::load_weights(sidecar_source.as_ref()).unwrap();
        let token_embd = crate::models::dflash::trunk::weights::load_weight(
            source.as_ref(),
            "token_embd.weight",
        )
        .unwrap();
        // The draft context has to cover the whole run: the draft block
        // attends over the committed positions.
        let mut dflash = crate::models::dflash::DflashSession::new(
            dflash_weights,
            token_embd,
            None,
            pool.n_threads(),
            n_ctx,
            batch,
        );

        let logits = session
            .prefill_with_dspark(&mut dflash, &tokens, &positions)
            .unwrap();
        let mut position = tokens.len();
        let mut bonus = crate::ops::sampling::argmax(&logits) as u32;
        while speculative.len() < steps {
            let step = session
                .dspark_speculative_step(&mut dflash, bonus, position, drafts_per_step)
                .unwrap();
            accepted += step.accepted;
            drafted += step.drafted;
            rounds += 1;
            position += step.tokens.len();
            bonus = step.next;

            for token in step.tokens {
                speculative.push(token);
                if speculative.len() >= steps {
                    break;
                }
            }
        }
        eprintln!("Qwen3.5 DSpark acceptance: {accepted}/{drafted} over {rounds} rounds");
    }

    for (index, (speculative_token, greedy_token)) in
        speculative.iter().zip(greedy.iter()).enumerate()
    {
        assert_eq!(
            speculative_token, greedy_token,
            "DSpark speculative decoding diverged from greedy at step {index}"
        );
    }
    assert!(
        accepted >= 1,
        "the sidecar never had a draft accepted across {rounds} rounds"
    );
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL"]
fn qwen35_ngram_speculative_decoding_matches_greedy() {
    // Same invariant as the DSpark test, with the token history drafting
    // instead of a sidecar: the n-gram lookup only changes how many
    // forward passes the tokens take, never which tokens come out. The
    // acceptance rate (drafts the target accepted) is what says the
    // lookup is finding anything at all.
    //
    // The prompt is a repeating number sequence so the history contains
    // real n-gram matches from the start; the small lookup/draft sizes
    // (4/4, against the upstream defaults of 12/48) keep the required
    // history length within the prompt.
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let steps: usize = std::env::var("RMI_QWEN35_NGRAM_STEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(24);
    let config = crate::core::ngram::NgramSimpleConfig {
        size_n: 4,
        size_m: 4,
    };

    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let tokenizer = crate::core::tokenizer::BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })
    .unwrap();
    let tokens = tokenizer.encode(
        "1 2 3 4 5 6 7 8 9 10 11 12 1 2 3 4 5 6 7 8 9 10 11 12 1 2 3",
        crate::core::tokenizer::EncodeOptions::default(),
    );
    assert!(
        !tokens.is_empty(),
        "the prompt must tokenize to at least one token"
    );
    let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
    // The speculative round writes the KV of the drafted tokens before it
    // knows whether the target accepts them, so the cache needs one round
    // of drafts on top of the committed tokens.
    let n_ctx = model
        .config
        .n_ctx
        .min(tokens.len() + steps + config.size_m + 2);
    let pool = session_pool();
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    // The scratchpad is sized for the larger of the prompt chunk and the
    // verification batch (the bonus token plus the draft).
    let batch = tokens.len().max(config.size_m + 1);

    // The reference: the target on its own.
    let mut greedy: Vec<u32> = Vec::with_capacity(steps);
    {
        let mut session =
            Qwen35Session::new_with_prefill_batch_size(&mut model, n_ctx, batch, pool.clone())
                .unwrap();
        let mut logits = session.step_with_tokens(&tokens, &positions).unwrap();
        let mut position = tokens.len();
        for _ in 0..steps {
            let token = crate::ops::sampling::argmax(&logits) as u32;
            greedy.push(token);
            logits = session
                .step_with_tokens(&[token], &[[position, position, position, 0]])
                .unwrap();
            position += 1;
        }
    }

    // The same run with the committed history drafting.
    let mut speculative: Vec<u32> = Vec::with_capacity(steps);
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    let mut rounds = 0usize;
    {
        let mut session =
            Qwen35Session::new_with_prefill_batch_size(&mut model, n_ctx, batch, pool.clone())
                .unwrap();
        let logits = session.step_with_tokens(&tokens, &positions).unwrap();
        let generation = session
            .ngram_generate_after_prefill(logits, &tokens, &positions, steps, &config)
            .unwrap();
        accepted += generation.accepted;
        drafted += generation.drafted;
        rounds += generation.rounds;
        speculative.extend_from_slice(&generation.tokens[..steps.min(generation.tokens.len())]);
        eprintln!("Qwen3.5 ngram acceptance: {accepted}/{drafted} over {rounds} rounds");
    }

    for (index, (speculative_token, greedy_token)) in
        speculative.iter().zip(greedy.iter()).enumerate()
    {
        assert_eq!(
            speculative_token, greedy_token,
            "ngram speculative decoding diverged from greedy at step {index}"
        );
    }
    assert!(
        drafted >= 1,
        "the lookup never drafted across {rounds} rounds: the history had no \
         n-gram matches to propose"
    );
}

#[test]
#[ignore = "requires RMI_QWEN35_MODEL"]
fn qwen38_q4_0_model_metadata_and_load() {
    let path = std::env::var("RMI_QWEN35_MODEL").expect("RMI_QWEN35_MODEL must be set");
    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let config = Qwen35Config::from_source(source.as_ref()).unwrap();
    assert_eq!(
        (config.n_layer, config.n_layer_impl(), config.n_nextn),
        (65, 64, 1)
    );
    assert_eq!(
        (config.n_embd, config.n_head, config.n_head_kv),
        (5120, 24, 4)
    );
    assert_eq!((config.key_length, config.value_length), (256, 256));
    assert_eq!((config.ssm_d_conv, config.ssm_d_state), (4, 128));
    assert_eq!(
        (config.ssm_n_group, config.ssm_dt_rank, config.ssm_d_inner),
        (16, 48, 6144)
    );
    assert_eq!(
        source.tensor_info("token_embd.weight").unwrap().ggml_type,
        GGMLType::Q4_0
    );
    let model = Qwen35Model::from_source(source.as_ref()).unwrap();
    assert_eq!(model.tok_embd.n_out, 248320);
    assert_eq!(model.layers.len(), 64);
}

#[test]
fn qwen35_q8_0_quantize_and_matmul_dispatches() {
    let mut data = Vec::with_capacity(2 * 8 * quant::BLOCK_Q80_SIZE);
    for quantized_value in [1u8, (-2i8) as u8] {
        for _ in 0..8 {
            data.extend_from_slice(&[0x00, 0x3c]);
            data.extend(std::iter::repeat_n(quantized_value, 32));
        }
    }
    let weight = QuantizedTensor::Q8_0 {
        data: &data,
        n_cols: 256,
        n_rows: 2,
    };
    let input = [1.0f32; 256];
    let mut q8k_buf = vec![
        BlockQ8K {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16]
        };
        1
    ];
    let mut output = [0.0f32; 2];

    weight.quantize_and_matmul(&input, &mut q8k_buf, &mut output);

    for (actual, expected) in output.into_iter().zip([256.0f32, -512.0]) {
        assert!(
            (actual - expected).abs() < 0.05,
            "actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn qwen35_scratch_covers_dense_attention_output_projection() {
    let config = dense_test_config(8);
    let dense_attn_out_dim = config.n_embd_head() * config.n_head;
    assert!(dense_attn_out_dim > config.n_embd.max(config.n_ff).max(config.value_dim()));

    let scratch = Qwen35Scratchpad::new(&config, 1);

    assert!(
        scratch.q8_buf.len() >= dense_attn_out_dim
            && scratch.scale_buf.len() >= (dense_attn_out_dim + 31) / 32,
        "dense_attn_out_dim={dense_attn_out_dim}, q8={}, scales={}",
        scratch.q8_buf.len(),
        scratch.scale_buf.len(),
    );
}

#[test]
fn qwen35_scratch_pads_attention_buffers_to_ggml_row_size() {
    let scratch = Qwen35Scratchpad::new(&dense_test_config(257), 1);

    assert_eq!(scratch.score_buf.len(), 512);
    assert_eq!(scratch.attention_value_buf.len(), 512);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn qwen35_dense_attention_softmax_uses_ggml_padded_row() {
    let model = tiny_dense_model([1.0, 1.0, 0.0, 0.5], [1.0, 0.0, 0.0, 1.0]);
    let mut scratch = Qwen35Scratchpad::new(&model.config, 2);
    let mut kv_cache = crate::core::scratchpad::KvCache::new_f32(1, model.config.n_ctx, 2);
    let pool = ComputePool::new(1);

    model.forward_dense_attn_layer(
        0,
        0,
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &mut kv_cache,
        &mut scratch,
        &pool,
        &[[0; 4]; 2],
        None,
        false,
        #[cfg(feature = "parity-trace")]
        false,
    );

    for (got, expected) in [
        scratch.score_buf[0].to_bits(),
        scratch.score_buf[1].to_bits(),
    ]
    .into_iter()
    .zip([0x3f25_1fe0, 0x3eb5_c040])
    {
        assert_eq!(got, expected);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn qwen35_dense_attention_value_uses_ggml_padded_reduction() {
    let model = tiny_dense_model([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    let n_tokens = 18;
    for capacity in [n_tokens, model.config.n_ctx] {
        let mut scratch = Qwen35Scratchpad::new(&model.config, n_tokens);
        let mut kv_cache = crate::core::scratchpad::KvCache::new_f32(1, capacity, 2);
        let pool = ComputePool::new(1);
        let input: Vec<f32> = std::iter::repeat_n([1.0, 0.0], n_tokens)
            .flatten()
            .collect();

        let output = model.forward_dense_attn_layer(
            0,
            0,
            &input,
            n_tokens,
            &mut kv_cache,
            &mut scratch,
            &pool,
            &vec![[0; 4]; n_tokens],
            None,
            false,
            #[cfg(feature = "parity-trace")]
            false,
        );

        assert_eq!(output[(n_tokens - 1) * 2].to_bits(), 0x3f00_0000);
    }
}

#[test]
fn qwen35_half_kv_uses_the_same_padded_value_reduction_for_dense_and_selected_rows() {
    use crate::core::scratchpad::KvFormat;

    // Identical keys give uniform scores in both storage formats. The values
    // vary, cancel, and are exactly representable in F16, isolating the value
    // reduction from the rounding of K/V when writing the cache.
    let mut model = tiny_dense_model([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, -0.5]);
    model.config.n_ctx = 513;
    model.layers[0].wq = Some(f32_test_weight(
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        2,
        4,
    ));
    let tokens = 257;
    let input: Vec<f32> = (0..tokens)
        .flat_map(|i| [1.0, ((i * 13 % 37) as f32 - 18.0) / 16.0])
        .collect();
    let positions = vec![[0; 4]; tokens];
    let all_rows: Vec<Vec<usize>> = (0..tokens).map(|i| (0..=i).collect()).collect();
    let sparse_rows: Vec<Vec<usize>> = (0..tokens).map(|i| (0..=i).step_by(3).collect()).collect();
    let pool = ComputePool::new(1);
    let run = |format, capacity, selected: Option<&[Vec<usize>]>| {
        let mut cache = match format {
            KvFormat::F32 => KvCache::new_f32(1, capacity, 2),
            KvFormat::F16 => KvCache::new_f16(1, capacity, 2),
        };
        let mut scratch = Qwen35Scratchpad::new(&model.config, tokens);
        model
            .forward_dense_attn_layer_with(
                &model.layers[0],
                0,
                0,
                1,
                &input,
                tokens,
                &mut cache,
                &mut scratch,
                &pool,
                &positions,
                Some(0),
                false,
                None,
                selected,
                false,
                #[cfg(feature = "parity-trace")]
                false,
            )
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let dense_reference = run(KvFormat::F32, tokens, None);
    let sparse_reference = run(KvFormat::F32, tokens, Some(&sparse_rows));
    assert!(dense_reference
        .iter()
        .chain(&sparse_reference)
        .all(|&bits| f32::from_bits(bits).is_finite()));
    for capacity in [tokens, model.config.n_ctx] {
        for (name, selected, expected) in [
            ("dense", None, &dense_reference),
            ("all rows", Some(all_rows.as_slice()), &dense_reference),
            ("sparse", Some(sparse_rows.as_slice()), &sparse_reference),
        ] {
            let actual = run(KvFormat::F16, capacity, selected);
            assert_eq!(actual.len(), expected.len());
            for (i, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(value, reference, "{name}: capacity={capacity}, element={i}");
            }
        }
    }
}

// ------------------------------------------------------------------
// Qwen35Session tests
// ------------------------------------------------------------------

/// Tiny dense-only Qwen35Model used to construct a Session.
/// `tok_embd` row i = [4*i+0, 4*i+1, 4*i+2, 4*i+3]; n_embd=4, vocab=8.
fn tiny_dense_session_model_with_embedding(
    tok_embd: Weight<'static>,
    n_embd: usize,
    vocab_size: usize,
) -> Qwen35Model<'static> {
    let config = Qwen35Config {
        n_nextn: 0,
        n_embd,
        n_layer: 1,
        n_head: 1,
        n_head_kv: 1,
        n_ff: n_embd,
        n_ctx: 16,
        vocab_size,
        rope_freq_base: 1_000_000.0,
        norm_eps: 1e-6,
        rope_dimension_count: n_embd,
        rope_dimension_sections: [0; 4],
        ssm_d_conv: 1,
        ssm_d_state: 2,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 2,
        full_attention_interval: 1,
        is_recurrent: vec![false],
        key_length: n_embd,
        value_length: n_embd,
        bidirectional: false,
        moe: None,
        qwen4: None,
    };
    let mk_weight = |n_out| f32_test_weight(vec![1.0; n_embd * n_out], n_embd, n_out);
    let layer = Qwen35LayerWeights {
        attn_norm: vec![1.0; n_embd],
        attn_post_norm: vec![1.0; n_embd],
        qwen4: None,
        wq: Some(mk_weight(2 * n_embd)),
        wk: Some(mk_weight(n_embd)),
        wv: Some(mk_weight(n_embd)),
        wo: Some(mk_weight(n_embd)),
        attn_q_norm: Some(vec![1.0; n_embd]),
        attn_k_norm: Some(vec![1.0; n_embd]),
        wqkv: None,
        wqkv_gate: None,
        ssm_conv1d: None,
        ssm_dt: None,
        ssm_a: None,
        ssm_beta: None,
        ssm_alpha: None,
        ssm_norm: None,
        ssm_out: None,
        ffn_gate: Some(mk_weight(n_embd)),
        ffn_up: Some(mk_weight(n_embd)),
        ffn_down: Some(mk_weight(n_embd)),
        moe: None,
    };
    Qwen35Model {
        interleaved_mrope: false,
        config,
        tok_embd,
        output_norm: vec![1.0; n_embd],
        output_weight: mk_weight(vocab_size),
        layers: vec![layer],
        mtp: None,
        qwen4_mtp: None,
        qwen4: None,
        #[cfg(feature = "vulkan")]
        tiled_q8_prefill: false,
        #[cfg(feature = "vulkan")]
        gpu: None,
        #[cfg(feature = "vulkan")]
        mapped_file: None,
        cls_score: None,
        cls_score_bias: Vec::new(),
    }
}

pub(crate) fn tiny_dense_session_model() -> Qwen35Model<'static> {
    let tok_embd = f32_test_weight((0..32).map(|i| i as f32).collect(), 4, 8);
    tiny_dense_session_model_with_embedding(tok_embd, 4, 8)
}

/// A tiny dense-only model with `n_layer` blocks.
///
/// Every block scales its weights differently, so the residual stream differs
/// from block to block and a capture that reads the wrong block shows up.
fn tiny_dense_layered_model(n_layer: usize) -> Qwen35Model<'static> {
    let n_embd = 4;
    let vocab_size = 8;
    let config = Qwen35Config {
        n_nextn: 0,
        n_embd,
        n_layer,
        n_head: 1,
        n_head_kv: 1,
        n_ff: n_embd,
        n_ctx: 16,
        vocab_size,
        rope_freq_base: 1_000_000.0,
        norm_eps: 1e-6,
        rope_dimension_count: n_embd,
        rope_dimension_sections: [0; 4],
        ssm_d_conv: 1,
        ssm_d_state: 2,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 2,
        full_attention_interval: 1,
        is_recurrent: vec![false; n_layer],
        key_length: n_embd,
        value_length: n_embd,
        bidirectional: false,
        moe: None,
        qwen4: None,
    };
    let layers = (0..n_layer)
        .map(|index| {
            let scale = 1.0 - 0.25 * index as f32;
            let mk_weight = |n_out| f32_test_weight(vec![scale; n_embd * n_out], n_embd, n_out);
            Qwen35LayerWeights {
                attn_norm: vec![1.0; n_embd],
                attn_post_norm: vec![1.0; n_embd],
                qwen4: None,
                wq: Some(mk_weight(2 * n_embd)),
                wk: Some(mk_weight(n_embd)),
                wv: Some(mk_weight(n_embd)),
                wo: Some(mk_weight(n_embd)),
                attn_q_norm: Some(vec![1.0; n_embd]),
                attn_k_norm: Some(vec![1.0; n_embd]),
                wqkv: None,
                wqkv_gate: None,
                ssm_conv1d: None,
                ssm_dt: None,
                ssm_a: None,
                ssm_beta: None,
                ssm_alpha: None,
                ssm_norm: None,
                ssm_out: None,
                ffn_gate: Some(mk_weight(n_embd)),
                ffn_up: Some(mk_weight(n_embd)),
                ffn_down: Some(mk_weight(n_embd)),
                moe: None,
            }
        })
        .collect();
    Qwen35Model {
        interleaved_mrope: false,
        config,
        tok_embd: f32_test_weight((0..32).map(|i| i as f32).collect(), 4, 8),
        output_norm: vec![1.0; n_embd],
        output_weight: f32_test_weight(vec![1.0; n_embd * vocab_size], n_embd, vocab_size),
        layers,
        mtp: None,
        qwen4_mtp: None,
        qwen4: None,
        #[cfg(feature = "vulkan")]
        tiled_q8_prefill: false,
        #[cfg(feature = "vulkan")]
        gpu: None,
        #[cfg(feature = "vulkan")]
        mapped_file: None,
        cls_score: None,
        cls_score_bias: Vec::new(),
    }
}

/// The residual stream after `blocks` blocks, read from a run truncated at
/// that many blocks.
fn truncated_residual(
    n_layer: usize,
    blocks: usize,
    token_ids: &[u32],
    pool: &ComputePool,
) -> Vec<f32> {
    let mut model = tiny_dense_layered_model(n_layer);
    model.config.n_layer = blocks;
    let n_embd = model.config.n_embd;
    let mut scratch = Qwen35Scratchpad::new(&model.config, token_ids.len());
    let mut kv = KvCache::new_f32(blocks, model.config.n_ctx, model.config.n_embd_gqa());
    scratch
        .x
        .copy_from_slice(&model.embed_tokens(token_ids).unwrap());
    let positions: Vec<[usize; 4]> = (0..token_ids.len()).map(|i| [i; 4]).collect();
    model
        .forward(token_ids.len(), &mut kv, &mut scratch, pool, &positions)
        .unwrap();
    scratch.x[..token_ids.len() * n_embd].to_vec()
}

#[test]
fn multi_layer_capture_reads_the_residual_stream_of_every_block() {
    let pool = ComputePool::new(1);
    let tokens = [1u32, 2, 3, 4];
    let mut model = tiny_dense_layered_model(3);
    let mut extractor = FeatureExtractor::new();
    let features = extractor
        .extract(&mut model, &tokens, &[1, 2, 3], 16, &pool)
        .expect("capture");

    assert_eq!(features.len(), 3);
    for (slot, blocks) in [1usize, 2, 3].iter().enumerate() {
        assert_eq!(features[slot].blocks, *blocks);
        let expected = truncated_residual(3, *blocks, &tokens, &pool);
        assert_eq!(
            features[slot].values, expected,
            "the capture of {blocks} blocks must be the residual stream of that block"
        );
    }
    // The blocks differ, so a capture that always read the same block would
    // not pass the comparison above.
    assert_ne!(features[0].values, features[1].values);
    assert_ne!(features[1].values, features[2].values);
}

#[test]
fn multi_layer_capture_rejects_a_request_it_cannot_answer() {
    let pool = ComputePool::new(1);
    let tokens = [1u32, 2];
    let mut model = tiny_dense_layered_model(3);
    let mut extractor = FeatureExtractor::new();
    assert!(extractor.extract(&mut model, &[], &[1], 16, &pool).is_err());
    assert!(extractor
        .extract(&mut model, &tokens, &[], 16, &pool)
        .is_err());
    assert!(extractor
        .extract(&mut model, &tokens, &[0], 16, &pool)
        .is_err());
    assert!(extractor
        .extract(&mut model, &tokens, &[4], 16, &pool)
        .is_err());
    assert!(extractor
        .extract(&mut model, &tokens, &[1], 1, &pool)
        .is_err());
}

#[test]
fn qwen35_q4_0_embedding_lookup_is_row_local_and_checked() {
    let block = |scale: f32, nibble: u8| {
        let mut bytes = crate::ops::f32_to_f16(scale).to_le_bytes().to_vec();
        bytes.extend(std::iter::repeat_n(nibble | (nibble << 4), 16));
        bytes
    };
    let bytes = Box::leak([block(0.5, 8), block(0.5, 10)].concat().into_boxed_slice());
    let embedding =
        Weight::from_quantized(QuantizedTensor::from_bytes(bytes, GGMLType::Q4_0, 32, 2));
    let model = tiny_dense_session_model_with_embedding(embedding, 32, 2);

    assert_eq!(model.embed_tokens(&[1]).unwrap(), vec![1.0; 32]);
    assert!(model.embed_tokens(&[2]).unwrap_err().contains("vocab=2"));
}

fn tiny_q8_session_model() -> Qwen35Model<'static> {
    fn q8_weight(n_rows: usize) -> Weight<'static> {
        const N_COLS: usize = 256;
        let mut data = Vec::with_capacity(n_rows * N_COLS / 32 * quant::BLOCK_Q80_SIZE);
        for _ in 0..n_rows {
            for _ in 0..N_COLS / 32 {
                data.extend_from_slice(&crate::ops::f32_to_f16(0.01).to_le_bytes());
                data.extend(std::iter::repeat_n(1, 32));
            }
        }
        let data = Box::leak(data.into_boxed_slice());
        Weight::from_quantized(QuantizedTensor::Q8_0 {
            data,
            n_cols: N_COLS,
            n_rows,
        })
    }

    let config = Qwen35Config {
        n_nextn: 0,
        n_embd: 256,
        n_layer: 1,
        n_head: 1,
        n_head_kv: 1,
        n_ff: 256,
        n_ctx: 3,
        vocab_size: 32,
        rope_freq_base: 1_000_000.0,
        norm_eps: 1e-6,
        rope_dimension_count: 256,
        rope_dimension_sections: [0; 4],
        ssm_d_conv: 1,
        ssm_d_state: 2,
        ssm_n_group: 1,
        ssm_dt_rank: 1,
        ssm_d_inner: 2,
        full_attention_interval: 1,
        is_recurrent: vec![false],
        key_length: 256,
        value_length: 256,
        bidirectional: false,
        moe: None,
        qwen4: None,
    };
    let layer = Qwen35LayerWeights {
        attn_norm: vec![1.0; 256],
        attn_post_norm: vec![1.0; 256],
        qwen4: None,
        wq: Some(q8_weight(512)),
        wk: Some(q8_weight(256)),
        wv: Some(q8_weight(256)),
        wo: Some(q8_weight(256)),
        attn_q_norm: Some(vec![1.0; 256]),
        attn_k_norm: Some(vec![1.0; 256]),
        wqkv: None,
        wqkv_gate: None,
        ssm_conv1d: None,
        ssm_dt: None,
        ssm_a: None,
        ssm_beta: None,
        ssm_alpha: None,
        ssm_norm: None,
        ssm_out: None,
        ffn_gate: Some(q8_weight(256)),
        ffn_up: Some(q8_weight(256)),
        ffn_down: Some(q8_weight(256)),
        moe: None,
    };
    Qwen35Model {
        interleaved_mrope: false,
        config,
        tok_embd: f32_test_weight(
            (0..32 * 256)
                .map(|index| (index % 17 + 1) as f32 * 0.01)
                .collect(),
            256,
            32,
        ),
        output_norm: vec![1.0; 256],
        output_weight: q8_weight(32),
        layers: vec![layer],
        mtp: None,
        qwen4_mtp: None,
        qwen4: None,
        #[cfg(feature = "vulkan")]
        tiled_q8_prefill: false,
        #[cfg(feature = "vulkan")]
        gpu: None,
        #[cfg(feature = "vulkan")]
        mapped_file: None,
        cls_score: None,
        cls_score_bias: Vec::new(),
    }
}

fn session_pool() -> Arc<ComputePool> {
    Arc::new(ComputePool::new(1))
}

#[test]
fn qwen35_scratch_rows_are_bounded_by_prefill_batch_size() {
    let mut model = tiny_dense_session_model();
    let width = model.config.n_embd;
    let session =
        Qwen35Session::new_with_prefill_batch_size(&mut model, 16, 3, session_pool()).unwrap();
    assert_eq!(session.scratch().x.len(), 3 * width);
}

#[test]
fn qwen35_scratch_is_independent_of_prompt_length_and_mrope_axes_are_batched() {
    let embedding = f32_test_weight((0..64).map(|i| i as f32 / 10.0).collect(), 8, 8);
    let mut model = tiny_dense_session_model_with_embedding(embedding, 8, 8);
    model.config.n_ctx = 128;
    model.config.rope_dimension_sections = [1; 4];
    let positions = [[2, 3, 5, 7], [11, 13, 17, 19], [23, 29, 31, 37]];
    let mut run = |batch| {
        let mut session =
            Qwen35Session::new_with_prefill_batch_size(&mut model, 128, batch, session_pool())
                .unwrap();
        let logits = session.step_with_tokens(&[1, 2, 3], &positions).unwrap();
        let before = session.scratch_bytes();
        let snapshot = snapshot_qwen35_recurrent_state(&session);
        session.step_with_tokens(&[1; 64], &[[40; 4]; 64]).unwrap();
        assert_eq!(session.scratch_bytes(), before);
        (
            logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            snapshot,
        )
    };
    assert_eq!(run(64), run(1));
}

fn greedy_decode_three(session: &mut Qwen35Session<'_, '_>, mut logits: Vec<f32>) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(3);
    for _ in 0..3 {
        let token = logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap()
            .0 as u32;
        tokens.push(token);
        let position = session.next_position();
        logits = session
            .step_with_tokens(&[token], &[[position; 4]])
            .unwrap();
    }
    tokens
}

fn run_qwen35_dense_fixture(
    prompt_len: usize,
    batch_size: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut model = tiny_dense_session_model();
    model.config.n_ctx = prompt_len + 3;
    let mut session = Qwen35Session::new_with_prefill_batch_size(
        &mut model,
        prompt_len + 3,
        batch_size,
        session_pool(),
    )
    .unwrap();
    let tokens = (0..prompt_len)
        .map(|index| (index % 8) as u32)
        .collect::<Vec<_>>();
    let positions = (0..prompt_len).map(|index| [index; 4]).collect::<Vec<_>>();
    let logits = session.step_with_tokens(&tokens, &positions).unwrap();
    let KvCache::F32(cache) = session.kv_cache() else {
        panic!("Qwen3.5 KV cache must be F32");
    };
    let prompt_logits = logits.iter().map(|value| value.to_bits()).collect();
    let prompt_kv = cache
        .k
        .iter()
        .chain(&cache.v)
        .map(|value| value.to_bits())
        .collect();
    let generated = greedy_decode_three(&mut session, logits);
    (prompt_logits, prompt_kv, generated)
}

#[test]
fn qwen35_dense_prefill_matches_batch_one_bits() {
    for len in [1, 2, 3, 63, 64, 65, 127, 128] {
        let expected = run_qwen35_dense_fixture(len, 1);
        for batch_size in [2, 3, 63, 64, 65, 127, 128] {
            assert_eq!(
                run_qwen35_dense_fixture(len, batch_size),
                expected,
                "len={len} batch={batch_size}"
            );
        }
    }
}

fn tiny_recurrent_session_model() -> Qwen35Model<'static> {
    let mut model = tiny_dense_session_model();
    model.config.is_recurrent = vec![true];
    model.config.ssm_d_conv = 2;
    let layer = &mut model.layers[0];
    let weight = |n_in, n_out| f32_test_weight(vec![0.05; n_in * n_out], n_in, n_out);
    layer.wqkv = Some(weight(4, 6));
    layer.wqkv_gate = Some(weight(4, 2));
    layer.ssm_beta = Some(weight(4, 1));
    layer.ssm_alpha = Some(weight(4, 1));
    layer.ssm_conv1d = Some(vec![0.5; 12]);
    layer.ssm_dt = Some(vec![0.1]);
    layer.ssm_a = Some(vec![-0.25]);
    layer.ssm_norm = Some(vec![1.0; 2]);
    layer.ssm_out = Some(weight(2, 4));
    model
}

#[test]
fn hf_gdn_heads_repeat_in_pairs_and_visit_caches_are_independent() {
    let mut model = tiny_recurrent_session_model();
    model.config.n_layer = 2;
    model.config.is_recurrent = vec![true; 2];
    model.config.ssm_n_group = 2;
    model.config.ssm_dt_rank = 4;
    model.config.ssm_d_inner = 8;
    let layer = &mut model.layers[0];
    let weight = |n_out| f32_test_weight(vec![0.05; 4 * n_out], 4, n_out);
    let mut qkv = vec![0.; 16 * 4];
    // Orthogonal Q/K heads, identical V heads make the replication order observable.
    for row in [0, 4] {
        qkv[row * 4] = 0.1;
    }
    for row in [3, 7] {
        qkv[row * 4] = 0.2;
    }
    for row in 8..16 {
        qkv[row * 4] = 0.1;
    }
    layer.wqkv = Some(f32_test_weight(qkv, 4, 16));
    layer.wqkv_gate = Some(weight(8));
    layer.ssm_beta = Some(weight(4));
    layer.ssm_alpha = Some(weight(4));
    layer.ssm_conv1d = Some(vec![0.5; 32]);
    layer.ssm_dt = Some(vec![0.1; 4]);
    layer.ssm_a = Some(vec![-0.25; 4]);
    layer.ssm_out = Some(f32_test_weight(vec![0.05; 8 * 4], 8, 4));
    let pool = ComputePool::new(1);
    for hf_order in [false, true] {
        let mut scratch = Qwen35Scratchpad::new(&model.config, 1);
        let mut run = |slot, scratch: &mut Qwen35Scratchpad| {
            model
                .forward_recurrent_layer(
                    0,
                    slot,
                    RecurrentInput::Project(&[1., 2., 3., 4.]),
                    1,
                    scratch,
                    &pool,
                    false,
                    hf_order,
                    None,
                    #[cfg(feature = "parity-trace")]
                    false,
                )
                .unwrap();
        };
        run(0, &mut scratch);
        let first = scratch.ssm_states[0].clone();
        assert!(scratch.ssm_states[1].iter().all(|&v| v == 0.));
        let heads: Vec<_> = first.chunks_exact(4).collect();
        if hf_order {
            assert_eq!(heads[0], heads[1]);
            assert_eq!(heads[2], heads[3]);
            assert_ne!(heads[0], heads[2]);
        } else {
            assert_eq!(heads[0], heads[2]);
            assert_eq!(heads[1], heads[3]);
            assert_ne!(heads[0], heads[1]);
        }
        run(1, &mut scratch);
        assert_eq!(scratch.ssm_states[0], first);
        assert_eq!(scratch.ssm_states[1], first);
        let conv = scratch.conv_states[1].clone();
        run(0, &mut scratch);
        assert_eq!(scratch.ssm_states[1], first);
        assert_eq!(scratch.conv_states[1], conv);
        assert_ne!(scratch.ssm_states[0], first);
    }
}

#[test]
fn qwen35_recurrent_replay_restores_the_state_after_the_accepted_rows() {
    let model = tiny_recurrent_session_model();
    let pool = ComputePool::new(1);

    // The state the committed row leaves behind.
    let mut committed = Qwen35Scratchpad::new(&model.config, 1);
    model
        .forward_recurrent_layer(
            0,
            0,
            RecurrentInput::Project(&[1., 2., 3., 4.]),
            1,
            &mut committed,
            &pool,
            false,
            false,
            None,
            #[cfg(feature = "parity-trace")]
            false,
        )
        .unwrap();

    // The verification: the committed row and a draft that gets rejected.
    // The forward captures what the state update consumes.
    let mut scratch = Qwen35Scratchpad::new(&model.config, 2);
    scratch.recurrent_replay.resize_with(1, Default::default);
    scratch.capture_recurrent_replay = true;
    model
        .forward_recurrent_layer(
            0,
            0,
            RecurrentInput::Project(&[1., 2., 3., 4., 5., 6., 7., 8.]),
            2,
            &mut scratch,
            &pool,
            false,
            false,
            None,
            #[cfg(feature = "parity-trace")]
            false,
        )
        .unwrap();
    scratch.capture_recurrent_replay = false;
    assert_ne!(scratch.ssm_states[0], committed.ssm_states[0]);

    // The rollback: put the state back where the verification found it and
    // replay the committed row. The state has to come out exactly where the
    // committed row leaves it -- the replay reuses the captured projections
    // instead of projecting the row again.
    scratch.ssm_states[0].fill(0.0);
    scratch.conv_states[0].fill(0.0);
    model
        .replay_recurrent_state(1, &mut scratch, &pool)
        .unwrap();
    assert_eq!(scratch.ssm_states[0], committed.ssm_states[0]);
    assert_eq!(scratch.conv_states[0], committed.conv_states[0]);
}

fn tiny_mixed_session_model() -> Qwen35Model<'static> {
    let mut model = tiny_dense_session_model();
    let mut recurrent = tiny_recurrent_session_model();
    model.config.n_layer = 2;
    model.config.ssm_d_conv = 2;
    model.config.rope_dimension_sections = [1, 1, 0, 0];
    model.config.is_recurrent = vec![false, true];
    model.layers.push(recurrent.layers.remove(0));
    model
}

#[cfg(all(test, feature = "vulkan"))]
fn run_qwen35_cpu_fixture(prompt_len: usize, batch_size: usize) -> Vec<u32> {
    let _cpu = ComputePool::disable_gpu_matmul_for_scope();
    run_qwen35_chunk_fixture(prompt_len, batch_size, None, ComputePolicy::Cpu)
}

#[cfg(all(test, feature = "vulkan"))]
fn run_qwen35_gpu_failure_fixture(
    prompt_len: usize,
    batch_size: usize,
    fail_after_row: usize,
) -> Vec<u32> {
    crate::ops::enable_gpu();
    assert!(crate::ops::get_vulkan_context().is_some());
    run_qwen35_chunk_fixture(
        prompt_len,
        batch_size,
        Some(fail_after_row),
        ComputePolicy::Auto,
    )
}

#[cfg(test)]
fn run_qwen35_chunk_fixture(
    prompt_len: usize,
    batch_size: usize,
    fail_after_row: Option<usize>,
    policy: ComputePolicy,
) -> Vec<u32> {
    let mut session = mixed_fixture_session(prompt_len + 3, batch_size, policy);
    #[cfg(feature = "vulkan")]
    if let Some(row) = fail_after_row {
        assert!(session.gpu_enabled_for_test());
        session.fail_gpu_after_row_for_test(row);
    }
    #[cfg(not(feature = "vulkan"))]
    assert!(fail_after_row.is_none());
    let tokens = (0..prompt_len).map(|i| (i % 8) as u32).collect::<Vec<_>>();
    let positions = (0..prompt_len)
        .map(|i| [i, i + 1, i + 2, i + 3])
        .collect::<Vec<_>>();
    let logits = session.step_with_tokens(&tokens, &positions).unwrap();
    let mut result = vec![session.processed_tokens() as u32];
    result.extend(logits.iter().map(|v| v.to_bits()));
    let KvCache::F32(cache) = session.kv_cache() else {
        unreachable!()
    };
    result.extend(
        cache
            .k
            .iter()
            .chain(&cache.v)
            .chain(session.scratch().conv_states.iter().flatten())
            .chain(session.scratch().ssm_states.iter().flatten())
            .map(|v| v.to_bits()),
    );
    result.extend(greedy_decode_three(&mut session, logits));
    result
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_gpu_chunk_failure_restarts_from_chunk_base() {
    let expected = run_qwen35_cpu_fixture(5, 5);
    let actual = run_qwen35_gpu_failure_fixture(5, 5, 2);
    assert_eq!(actual, expected);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_cpu_scope_skips_full_session_gpu() {
    crate::ops::enable_gpu();
    assert!(crate::ops::get_vulkan_context().is_some());
    let _cpu = ComputePool::disable_gpu_matmul_for_scope();
    let session = mixed_fixture_session(8, 5, ComputePolicy::Auto);
    assert!(
        !session.gpu_enabled_for_test(),
        "CPU scope must exclude the full Vulkan executor too"
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_gpu_chunk_failure_preserves_a_committed_gpu_prefix() {
    crate::ops::enable_gpu();
    let tokens = [0, 1, 2, 3, 4, 5, 6, 7];
    let positions = (0..8).map(|i| [i, i + 1, i + 2, i + 3]).collect::<Vec<_>>();
    let mut actual = mixed_fixture_session(11, 3, ComputePolicy::Auto);
    let mut expected = mixed_fixture_session(11, 3, ComputePolicy::Auto);
    for session in [&mut actual, &mut expected] {
        session
            .step_with_tokens(&tokens[..3], &positions[..3])
            .unwrap();
    }
    let prefix = snapshot_qwen35_recurrent_state(&actual);
    assert_eq!(prefix, snapshot_qwen35_recurrent_state(&expected));
    actual.fail_gpu_after_row_for_test(2);
    expected.fail_gpu_once_for_test("retry from the same committed GPU prefix");
    let a = actual
        .step_with_tokens(&tokens[3..], &positions[3..])
        .unwrap();
    let b = expected
        .step_with_tokens(&tokens[3..], &positions[3..])
        .unwrap();
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        snapshot_qwen35_recurrent_state(&actual),
        snapshot_qwen35_recurrent_state(&expected)
    );
    assert_eq!(
        greedy_decode_three(&mut actual, a),
        greedy_decode_three(&mut expected, b)
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_vulkan_chunks_match_token_bits_and_submission_count() {
    crate::ops::enable_gpu();
    let context = crate::ops::get_vulkan_context().unwrap();
    let baseline = run_qwen35_chunk_fixture(5, 1, None, ComputePolicy::Auto);
    for batch in [2, 3, 5] {
        let before = context.submission_count();
        let actual = run_qwen35_chunk_fixture(5, batch, None, ComputePolicy::Auto);
        assert_eq!(actual, baseline, "batch={batch}");
        assert_eq!(
            context.submission_count() - before,
            2 * (5usize.div_ceil(batch) as u64 + 3)
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_vulkan_dense_chunks_preserve_four_mrope_axes() {
    crate::ops::enable_gpu();
    let run = |batch, positions: &[[usize; 4]]| {
        let embedding = f32_test_weight((0..64).map(|i| i as f32 / 10.0).collect(), 8, 8);
        let mut model = tiny_dense_session_model_with_embedding(embedding, 8, 8);
        model.config.rope_dimension_sections = [1; 4];
        let mut session =
            Qwen35Session::new_with_prefill_batch_size(&mut model, 6, batch, session_pool())
                .unwrap();
        assert!(session.gpu_enabled_for_test());
        let logits = session.step_with_tokens(&[1, 2, 3], positions).unwrap();
        let KvCache::F32(cache) = session.kv_cache() else {
            unreachable!()
        };
        logits
            .iter()
            .chain(&cache.k)
            .chain(&cache.v)
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    let positions = [[2, 3, 5, 7], [11, 13, 17, 19], [23, 29, 31, 37]];
    let baseline = run(1, &positions);
    assert_eq!(run(3, &positions), baseline);
    for axis in 0..4 {
        let mut changed = positions;
        changed[1][axis] += 1;
        assert_ne!(run(3, &changed), baseline, "mRoPE axis {axis} was ignored");
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn qwen35_forced_vulkan_failure_preserves_state_without_cpu_retry() {
    let _cpu = ComputePool::disable_gpu_matmul_for_scope();
    let mut session = mixed_fixture_session(8, 5, ComputePolicy::Cpu);
    session.step_with_tokens(&[1], &[[0; 4]]).unwrap();
    let before = snapshot_qwen35_recurrent_state(&session);
    session.force_vulkan_policy_for_test();
    session.fail_gpu_once_for_test("forced Vulkan failure");
    session.fail_cpu_chunk_after_row_for_test(0);
    let input = [[1, 2, 3, 4], [5, 6, 7, 8]];
    let error = session.step_with_tokens(&[2, 3], &input).unwrap_err();
    assert_eq!(error, "forced Vulkan failure");
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);
    assert!(session
        .step_with_tokens(&[2, 3], &input)
        .unwrap_err()
        .contains("unavailable"));
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);
}

#[cfg(feature = "vulkan")]
#[test]
fn qwen35_gpu_and_cpu_chunk_failure_preserves_committed_state_and_both_errors() {
    let _cpu = ComputePool::disable_gpu_matmul_for_scope();
    let mut session = mixed_fixture_session(8, 5, ComputePolicy::Cpu);
    session.step_with_tokens(&[1], &[[0; 4]]).unwrap();
    let before = snapshot_qwen35_recurrent_state(&session);
    session.fail_gpu_once_for_test("Vulkan chunk error");
    session.fail_cpu_chunk_after_row_for_test(2);
    let error = session
        .step_with_tokens(&[2, 3, 4, 5, 6], &[[1; 4], [2; 4], [3; 4], [4; 4], [5; 4]])
        .unwrap_err();
    assert!(
        error.contains("CPU chunk failure")
            && error.contains("original Vulkan error: Vulkan chunk error"),
        "{error}"
    );
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);
}

#[test]
fn qwen35_cpu_failure_stops_inside_recurrent_scan() {
    let mut model = tiny_mixed_session_model();
    let mut scratch = Qwen35Scratchpad::new(&model.config, 5);
    let embeddings = model.embed_tokens(&[0, 1, 2, 3, 4]).unwrap();
    let positions = [[0; 4], [1; 4], [2; 4], [3; 4], [4; 4]];
    let mut run = |rows, failure| {
        let mut cache = KvCache::new_f32(2, 8, 4);
        scratch.x[..embeddings.len()].copy_from_slice(&embeddings);
        let mut conv = scratch.conv_states.clone();
        let mut ssm = scratch.ssm_states.clone();
        super::forward::set_cpu_scan_failure(failure);
        let result = model.forward_chunk(
            rows,
            0,
            &mut cache,
            &mut scratch,
            &mut conv,
            &mut ssm,
            &session_pool(),
            &positions[..rows],
        );
        super::forward::set_cpu_scan_failure(None);
        (
            result,
            ssm.into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        )
    };
    let expected = run(3, None);
    assert!(expected.0.is_ok());
    let actual = run(5, Some(2));
    assert!(actual.0.unwrap_err().contains("row 2"));
    assert_eq!(actual.1, expected.1);
}

#[cfg(test)]
fn recurrent_fixture_session(
    capacity: usize,
    batch_size: usize,
) -> Qwen35Session<'static, 'static> {
    let model = Box::leak(Box::new(tiny_recurrent_session_model()));
    Qwen35Session::new_with_compute(
        model,
        capacity,
        batch_size,
        session_pool(),
        crate::compute::ComputePolicy::Cpu,
    )
    .unwrap()
}

fn mixed_fixture_session(
    capacity: usize,
    batch_size: usize,
    policy: ComputePolicy,
) -> Qwen35Session<'static, 'static> {
    let model = Box::leak(Box::new(tiny_mixed_session_model()));
    model.config.n_ctx = capacity;
    Qwen35Session::new_with_compute(model, capacity, batch_size, session_pool(), policy).unwrap()
}

/// A tiny model with an MTP draft head.
///
/// The main stack has a recurrent layer, so a rejected draft has to put the
/// state back, and the head is a dense block like the main stack's.
fn tiny_mtp_session_model() -> Qwen35Model<'static> {
    let mut model = tiny_mixed_session_model();
    let n_embd = model.config.n_embd;
    let vocab_size = model.config.vocab_size;
    // The head sits after the main stack: it is the block the nextn tensors
    // turn into a draft head.
    model.config.n_layer = 3;
    model.config.n_nextn = 1;
    model.config.is_recurrent = vec![false, true];
    let mk_weight = |n_in, n_out| f32_test_weight(vec![0.1; n_in * n_out], n_in, n_out);
    // The target's answer depends on the token it read: the output weight
    // picks out the components of the hidden state, so the target's choice
    // changes from step to step. The head has its own projection and
    // proposes its own token, so some of its drafts are accepted and some
    // are rejected -- which is the case the round has to recover from.
    let mut output_weight = vec![0.0f32; n_embd * vocab_size];
    for index in 0..n_embd.min(vocab_size) {
        output_weight[index * vocab_size + index] = 1.0;
    }
    model.output_weight = f32_test_weight(output_weight, n_embd, vocab_size);
    let mut head_weight = vec![0.0f32; n_embd * vocab_size];
    for row in head_weight.chunks_exact_mut(vocab_size) {
        row[1] = 1.0e6;
    }
    let head_layer = Qwen35LayerWeights {
        attn_norm: vec![1.0; n_embd],
        attn_post_norm: vec![1.0; n_embd],
        qwen4: None,
        wq: Some(mk_weight(n_embd, 2 * n_embd)),
        wk: Some(mk_weight(n_embd, n_embd)),
        wv: Some(mk_weight(n_embd, n_embd)),
        wo: Some(mk_weight(n_embd, n_embd)),
        attn_q_norm: Some(vec![1.0; n_embd]),
        attn_k_norm: Some(vec![1.0; n_embd]),
        wqkv: None,
        wqkv_gate: None,
        ssm_conv1d: None,
        ssm_dt: None,
        ssm_a: None,
        ssm_beta: None,
        ssm_alpha: None,
        ssm_norm: None,
        ssm_out: None,
        ffn_gate: Some(mk_weight(n_embd, n_embd)),
        ffn_up: Some(mk_weight(n_embd, n_embd)),
        ffn_down: Some(mk_weight(n_embd, n_embd)),
        moe: None,
    };
    model.mtp = Some(MtpWeights {
        layer: head_layer,
        // The head fuses the normalized embedding and the normalized hidden
        // state, so its projection takes twice the width.
        eh_proj: mk_weight(2 * n_embd, n_embd),
        enorm: vec![1.0; n_embd],
        hnorm: vec![1.0; n_embd],
        // The main model's output weight and norm are the head's own, except
        // for the projection: the head gets its own, so it proposes a token
        // the target never picks.
        shared_head_head: Some(f32_test_weight(head_weight, n_embd, vocab_size)),
        shared_head_norm: None,
    });
    model
}

fn mtp_fixture_session(
    capacity: usize,
    batch_size: usize,
    policy: ComputePolicy,
) -> Qwen35Session<'static, 'static> {
    let model = Box::leak(Box::new(tiny_mtp_session_model()));
    model.config.n_ctx = capacity;
    Qwen35Session::new_with_compute(model, capacity, batch_size, session_pool(), policy).unwrap()
}

/// The greedy continuation of a prompt, as the target produces it.
fn mtp_fixture_greedy(policy: ComputePolicy, tokens: &[u32], steps: usize) -> Vec<u32> {
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    let mut session = mtp_fixture_session(tokens.len() + steps + 8, tokens.len(), policy);
    let mut logits = session.step_with_tokens(tokens, &positions).unwrap();
    let mut position = tokens.len();
    let mut generated = Vec::with_capacity(steps);
    for _ in 0..steps {
        let token = crate::ops::sampling::argmax(&logits) as u32;
        generated.push(token);
        logits = session
            .step_with_tokens(&[token], &[[position, position, position, 0]])
            .unwrap();
        position += 1;
    }
    generated
}

/// The same continuation, produced by the draft head.
///
/// The counters say how the round went: how many drafts the target
/// accepted, and how many it rejected. A rejected draft is the interesting
/// case, because the round has to put the recurrent state back.
fn mtp_fixture_speculative(
    policy: ComputePolicy,
    tokens: &[u32],
    steps: usize,
    drafts: usize,
) -> (Vec<u32>, usize, usize) {
    let positions: Vec<[usize; 4]> = (0..tokens.len()).map(|index| [index; 4]).collect();
    let mut session = mtp_fixture_session(
        tokens.len() + steps * (drafts + 1) + 8,
        tokens.len(),
        policy,
    );
    let logits = session.prefill_with_mtp(tokens, &positions).unwrap();
    let mut position = tokens.len();
    let mut bonus = crate::ops::sampling::argmax(&logits) as u32;
    let mut generated: Vec<u32> = Vec::with_capacity(steps);
    let mut accepted = 0usize;
    let mut drafted = 0usize;
    while generated.len() < steps {
        let step = session
            .mtp_speculative_step(bonus, position, drafts)
            .unwrap();
        position += step.tokens.len();
        bonus = step.next;
        accepted += step.accepted;
        drafted += step.drafted;
        for token in step.tokens {
            generated.push(token);
            if generated.len() >= steps {
                break;
            }
        }
    }
    (generated, accepted, drafted)
}

/// The draft head must not change what the target produces.
///
/// The head proposes, the target decides: a speculative round has to commit
/// exactly the tokens the target would have produced on its own, whether it
/// runs on the CPU or on the device. On the device the round is the harder
/// one: it reads the target's answer at every drafted position, and a
/// rejected draft has to put the recurrent state back.
#[test]
fn qwen35_mtp_speculative_matches_greedy_on_the_cpu() {
    let tokens = [0u32, 1, 2, 3];
    let greedy = mtp_fixture_greedy(ComputePolicy::Cpu, &tokens, 8);
    let (speculative, accepted, drafted) =
        mtp_fixture_speculative(ComputePolicy::Cpu, &tokens, 8, 2);
    assert_eq!(speculative, greedy);
    assert!(drafted > accepted, "the fixture has to reject a draft");
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_mtp_speculative_matches_greedy_on_the_device() {
    crate::ops::enable_gpu();
    assert!(crate::ops::get_vulkan_context().is_some());
    let tokens = [0u32, 1, 2, 3];
    let greedy = mtp_fixture_greedy(ComputePolicy::Vulkan, &tokens, 8);
    let (speculative, accepted, drafted) =
        mtp_fixture_speculative(ComputePolicy::Vulkan, &tokens, 8, 2);
    assert_eq!(speculative, greedy);
    assert!(drafted > accepted, "the fixture has to reject a draft");
}

/// The draft head has to propose the same tokens wherever it runs.
///
/// The head is a block of its own: it has an attention over a cache of its
/// own, a feed-forward of its own and a vocabulary projection of its own.
/// On the device it runs over the device's own copy of those weights, so
/// the two paths have to agree on the drafts -- otherwise the target would
/// see a different round on each backend.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_mtp_device_head_matches_the_cpu_head() {
    crate::ops::enable_gpu();
    assert!(crate::ops::get_vulkan_context().is_some());
    let n_embd = tiny_mtp_session_model().config.n_embd;
    let tokens = [0u32, 1, 2, 3];
    let positions = [0usize, 1, 2, 3];
    // The head's input: the target's hidden states, one row per token.
    let hidden: Vec<f32> = (0..tokens.len() * n_embd)
        .map(|index| (index as f32) * 0.125 - 1.0)
        .collect();
    let mut cpu = mtp_fixture_session(64, 8, ComputePolicy::Cpu);
    let mut device = mtp_fixture_session(64, 8, ComputePolicy::Vulkan);
    // The same catch-up over the same tokens: the head's cache and its
    // carry-over row have to match too.
    cpu.mtp_catch_up(&tokens, &positions, &hidden).unwrap();
    device.mtp_catch_up(&tokens, &positions, &hidden).unwrap();
    assert_eq!(
        cpu.mtp_pending_hidden().unwrap(),
        device.mtp_pending_hidden().unwrap()
    );
    let cpu_drafts = cpu.mtp_draft_tokens(7, tokens.len(), 2).unwrap();
    let device_drafts = device.mtp_draft_tokens(7, tokens.len(), 2).unwrap();
    assert_eq!(cpu_drafts, device_drafts);
}

#[test]
fn qwen35_mixed_boundaries_preserve_prompt_and_decode_state() {
    for len in [1, 2, 3, 63, 64, 65, 127, 128] {
        let baseline = run_qwen35_chunk_fixture(len, 1, None, ComputePolicy::Cpu);
        assert_eq!(
            run_qwen35_chunk_fixture(len, 64, None, ComputePolicy::Cpu),
            baseline,
            "len={len}"
        );
    }
}

#[cfg(test)]
fn snapshot_qwen35_recurrent_state(
    session: &Qwen35Session<'_, '_>,
) -> (usize, usize, Vec<u32>, Vec<u32>, Vec<u32>) {
    let committed = session.next_position();
    let KvCache::F32(cache) = session.kv_cache() else {
        panic!("expected F32 KV");
    };
    let layers = session.config().n_layer_impl();
    let stride = session.config().n_embd_gqa();
    let capacity = cache.k.len() / layers / stride;
    let layer_len = capacity * stride;
    let mut kv = Vec::new();
    for layer in 0..layers {
        let base = layer * layer_len;
        kv.extend(
            cache.k[base..base + committed * stride]
                .iter()
                .map(|value| value.to_bits()),
        );
        for dimension in 0..stride {
            let column = base + dimension * capacity;
            kv.extend(
                cache.v[column..column + committed]
                    .iter()
                    .map(|value| value.to_bits()),
            );
        }
    }
    let conv = session
        .scratch()
        .conv_states
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect();
    let ssm = session
        .scratch()
        .ssm_states
        .iter()
        .flatten()
        .map(|value| value.to_bits())
        .collect();
    (session.processed_tokens(), committed, kv, conv, ssm)
}

#[cfg(test)]
fn run_qwen35_recurrent_fixture(
    prompt_len: usize,
    batch_size: usize,
) -> (
    Vec<u32>,
    (usize, usize, Vec<u32>, Vec<u32>, Vec<u32>),
    Vec<u32>,
) {
    let mut session = recurrent_fixture_session(8, batch_size);
    let tokens = (0..prompt_len)
        .map(|index| (index % 8) as u32)
        .collect::<Vec<_>>();
    let positions = (0..prompt_len).map(|index| [index; 4]).collect::<Vec<_>>();
    let logits = session.step_with_tokens(&tokens, &positions).unwrap();
    let prompt_logits = logits.iter().map(|value| value.to_bits()).collect();
    let prompt_state = snapshot_qwen35_recurrent_state(&session);
    let generated = greedy_decode_three(&mut session, logits);
    (prompt_logits, prompt_state, generated)
}

#[test]
fn qwen35_recurrent_prefill_and_state_match_batch_one_bits() {
    let baseline = run_qwen35_recurrent_fixture(5, 1);
    for batch_size in [2, 3, 5] {
        assert_eq!(run_qwen35_recurrent_fixture(5, batch_size), baseline);
    }
}

#[test]
fn qwen35_failed_chunk_keeps_dense_and_recurrent_state() {
    let mut session = mixed_fixture_session(8, 4, ComputePolicy::Cpu);
    session.step_with_tokens(&[1], &[[0; 4]]).unwrap();
    let before = snapshot_qwen35_recurrent_state(&session);
    session.fail_cpu_chunk_after_row_for_test(1);
    assert!(session
        .step_with_tokens(&[2, 3, 4], &[[1; 4], [2; 4], [3; 4]])
        .is_err());
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);

    let actual = session.step_with_tokens(&[2], &[[1; 4]]).unwrap();
    let actual_state = snapshot_qwen35_recurrent_state(&session);
    let mut baseline = mixed_fixture_session(8, 4, ComputePolicy::Cpu);
    baseline.step_with_tokens(&[1], &[[0; 4]]).unwrap();
    let expected = baseline.step_with_tokens(&[2], &[[1; 4]]).unwrap();
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(actual_state, snapshot_qwen35_recurrent_state(&baseline));
}

#[test]
fn qwen35_nonfinite_input_commits_no_state() {
    let mut session = mixed_fixture_session(4, 2, ComputePolicy::Cpu);
    let before = snapshot_qwen35_recurrent_state(&session);
    assert!(session.step(&[f32::NAN; 4], 1, &[[0; 4]]).is_err());
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);
}

#[test]
fn qwen35_dense_chunk_finite_check_covers_key_and_value_layouts() {
    let model = tiny_mixed_session_model();
    let cfg = &model.config;
    let capacity = 4;
    let stride = cfg.n_embd_gqa();
    let mut cache = KvCache::new_f32(cfg.n_layer_impl(), capacity, stride);
    assert!(super::session::dense_kv_chunk_is_finite(
        &cache, cfg, capacity, 1, 2
    ));

    let KvCache::F32(values) = &mut cache else {
        unreachable!();
    };
    values.k[stride] = f32::NAN;
    assert!(!super::session::dense_kv_chunk_is_finite(
        &cache, cfg, capacity, 1, 2
    ));
    let KvCache::F32(values) = &mut cache else {
        unreachable!();
    };
    values.k[stride] = 0.0;
    values.v[1] = f32::INFINITY;
    assert!(!super::session::dense_kv_chunk_is_finite(
        &cache, cfg, capacity, 1, 2
    ));
}

#[test]
fn prepared_rows_bytes_keeps_peak_allocation_after_a_short_tail() {
    let mut prepared = PreparedRows::new(4, 32);
    prepared
        .prepare(&vec![1.0; 4 * 32], 4, 32, true, false)
        .unwrap();
    let peak = prepared.bytes();
    prepared
        .prepare(&vec![1.0; 32], 1, 32, true, false)
        .unwrap();
    assert_eq!(prepared.bytes(), peak);
}

#[cfg(feature = "parity-trace")]
#[test]
#[ignore]
fn qwen35_trace_two_tokens_child() {
    let batch_size = std::env::var("RMI_TEST_TRACE_BATCH_SIZE")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let mut session = mixed_fixture_session(2, batch_size, ComputePolicy::Cpu);
    if std::env::var_os("RMI_TEST_TRACE_FAIL_ROW").is_some() {
        session.fail_cpu_chunk_after_row_for_test(1);
        assert!(
            session
                .step_with_tokens(&[1, 2], &[[0; 4], [1; 4]])
                .is_err(),
            "trace must execute a real multi-row chunk"
        );
        return;
    }
    session
        .step_with_tokens(&[1, 2], &[[0; 4], [1; 4]])
        .unwrap();
}

#[cfg(feature = "parity-trace")]
#[test]
fn qwen35_trace_metadata_is_independent_of_prefill_batch_size() {
    use std::process::Command;

    let mut traces = Vec::new();
    for batch_size in [1, 64] {
        let trace = std::env::temp_dir().join(format!(
            "rmi-qwen35-prefill-trace-{}-{batch_size}.jsonl",
            std::process::id()
        ));
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "models::qwen35::trunk::tests::qwen35_trace_two_tokens_child",
            ])
            .env("RMI_PARITY_TRACE", &trace)
            .env("RMI_TEST_TRACE_BATCH_SIZE", batch_size.to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let values = std::fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        traces.push(
            values
                .iter()
                .map(|value| {
                    (
                        value["name"].clone(),
                        value["layer"].clone(),
                        value["shape"].clone(),
                        std::fs::read(value["binary_path"].as_str().unwrap()).unwrap(),
                    )
                })
                .collect::<Vec<_>>(),
        );
        for record in values {
            std::fs::remove_file(record["binary_path"].as_str().unwrap()).unwrap();
        }
        std::fs::remove_file(trace).unwrap();
    }
    assert_eq!(traces[1], traces[0]);
    let trace = std::env::temp_dir().join(format!(
        "rmi-qwen35-trace-chunk-{}.jsonl",
        std::process::id()
    ));
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "models::qwen35::trunk::tests::qwen35_trace_two_tokens_child",
        ])
        .env("RMI_PARITY_TRACE", trace)
        .env("RMI_TEST_TRACE_BATCH_SIZE", "64")
        .env("RMI_TEST_TRACE_FAIL_ROW", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn session_new_initializes_state_and_allocates_cache() {
    let mut model = tiny_dense_session_model();
    let pool = session_pool();
    let session = Qwen35Session::new(&mut model, 4, pool.clone()).unwrap();

    assert_eq!(session.next_position(), 0);
    assert_eq!(session.config().vocab_size, 8);
    assert_eq!(session.config().n_embd, 4);
    let cfg = session.config().clone();
    assert_eq!(session.model().config.n_layer, cfg.n_layer);
    assert_eq!(session.pool().n_threads(), 1);
    assert_eq!(session.scratch().x.len(), 4 * 4);
}

#[test]
fn session_capacity_must_fit_model_context() {
    let mut model = tiny_dense_session_model();

    assert!(Qwen35Session::new(&mut model, 0, session_pool()).is_err());
    assert!(Qwen35Session::new(&mut model, 17, session_pool()).is_err());
}

#[test]
fn session_step_rejects_tokens_above_capacity() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    let err = session.step(&[0.0; 8], 2, &[[0; 4]; 2]).unwrap_err();
    assert!(
        err.contains("session capacity is 1"),
        "unexpected error: {err}"
    );
}

#[test]
fn session_step_fills_capacity_exactly_without_committing_an_extra_row() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 4, session_pool()).unwrap();
    let logits = session
        .step_with_tokens(&[0, 1, 2, 3], &[[0; 4], [1; 4], [2; 4], [3; 4]])
        .unwrap();
    assert_eq!(session.processed_tokens(), 4);
    assert!(logits.iter().all(|value| value.is_finite()));
    let before = snapshot_qwen35_recurrent_state(&session);
    assert!(session.step_with_tokens(&[0], &[[4; 4]]).is_err());
    assert_eq!(session.processed_tokens(), 4);
    assert_eq!(snapshot_qwen35_recurrent_state(&session), before);
}

#[test]
fn session_new_sizes_state_to_requested_limit() {
    let mut model = tiny_dense_session_model();
    let cfg = model.config.clone();
    let session = Qwen35Session::new(&mut model, 4, session_pool()).unwrap();

    assert_eq!(session.scratch().x.len(), 4 * cfg.n_embd);
    let KvCache::F32(cache) = session.kv_cache() else {
        panic!("Qwen3.5 KV cache should be F32");
    };
    assert_eq!(cache.k.len(), cfg.n_layer_impl() * 4 * cfg.n_embd_head());
    assert_eq!(cache.v.len(), cache.k.len());
}

#[test]
fn dense_kv_snapshots_return_token_major_post_rotary_values() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 4, session_pool()).unwrap();
    session.step(&[0.0; 8], 2, &[[0; 4], [1; 4]]).unwrap();
    let KvCache::F32(cache) = session.kv_cache_mut() else {
        panic!("Qwen3.5 KV cache should be F32");
    };
    cache.k[..8].copy_from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    cache.v.copy_from_slice(&[
        100.0, 101.0, 0.0, 0.0, 110.0, 111.0, 0.0, 0.0, 120.0, 121.0, 0.0, 0.0, 130.0, 131.0, 0.0,
        0.0,
    ]);

    let snapshots = session.dense_kv_snapshots(&[0], 2).unwrap();

    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].shape(), [2, 1, 4]);
    assert_eq!(snapshots[0].key, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    assert_eq!(
        snapshots[0].value,
        [100.0, 110.0, 120.0, 130.0, 101.0, 111.0, 121.0, 131.0]
    );
}

#[test]
fn feature_session_keeps_its_output_contract_across_window_resets() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new_for_features(
        &mut model,
        2,
        2,
        session_pool(),
        crate::compute::ComputePolicy::Cpu,
        crate::core::scratchpad::KvFormat::F16,
    )
    .unwrap();
    #[cfg(feature = "parity-trace")]
    if super::trace::token_major() {
        return;
    }
    for _ in 0..3 {
        session.reset();
        session.enable_hidden_rows(&[]).unwrap();
        let logits = session.step(&[1.0; 8], 2, &[[0; 4], [1; 4]]).unwrap();
        assert!(logits.is_empty());
        assert_eq!(session.last_hidden(2).unwrap().len(), 8);
    }
}

#[test]
fn independent_feature_windows_reset_on_success_and_error() {
    let mut model = tiny_dense_session_model();
    let mut s = Qwen35Session::new_for_features(
        &mut model,
        2,
        2,
        session_pool(),
        crate::compute::ComputePolicy::Cpu,
        crate::core::scratchpad::KvFormat::F16,
    )
    .unwrap();
    let positions = [[0; 4], [1; 4]];
    let expected = s.independent_rows(&[1.; 8], &positions).unwrap();
    assert_eq!(expected.len(), 8);
    s.step_features(&[0.5; 4], &positions[..1]).unwrap();
    assert!(s.independent_rows(&[0.5; 4], &positions).is_err());
    assert_eq!(expected, s.independent_rows(&[1.; 8], &positions).unwrap());
    s.step_features(&[0.5; 8], &positions).unwrap();
}

#[test]
fn half_kv_snapshots_include_both_prefill_and_decode_at_odd_capacity() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new_with_kv(
        &mut model,
        3,
        2,
        session_pool(),
        crate::compute::ComputePolicy::Cpu,
        crate::core::scratchpad::KvFormat::F16,
    )
    .unwrap();
    session.step(&[0.0; 8], 2, &[[0; 4], [1; 4]]).unwrap();
    session.step(&[0.0; 4], 1, &[[2; 4]]).unwrap();
    let KvCache::F16(cache) = session.kv_cache_mut() else {
        panic!("requested F16 KV");
    };
    for i in 0..12 {
        cache.k[i] = crate::ops::f32_to_f16(i as f32);
        cache.v[i] = crate::ops::f32_to_f16(100. + i as f32);
    }
    let snapshots = session.dense_kv_snapshots(&[0], 3).unwrap();
    assert_eq!(snapshots[0].shape(), [3, 1, 4]);
    assert_eq!(
        snapshots[0].key,
        [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.]
    );
    assert_eq!(
        snapshots[0].value,
        [100., 103., 106., 109., 101., 104., 107., 110., 102., 105., 108., 111.]
    );
}

/// Exercise packed KV across two layers, grouped queries, chunk boundaries,
/// the 256-score boundary, and subsequent single-token decoding.
#[cfg(test)]
fn half_kv_logit_fixture(
    format: crate::core::scratchpad::KvFormat,
    policy: ComputePolicy,
) -> Vec<Vec<f32>> {
    let mut model = tiny_dense_layered_model(2);
    model.config.n_ctx = 263;
    model.config.n_head = 2;
    model.config.key_length = 2;
    model.config.value_length = 2;
    model.config.rope_dimension_count = 2;
    let weight = |rows, phase| {
        f32_test_weight(
            (0..4 * rows)
                .map(|i| ((i * 7 + phase) % 17) as f32 / 13.0 - 0.6)
                .collect(),
            4,
            rows,
        )
    };
    for (index, layer) in model.layers.iter_mut().enumerate() {
        let phase = index * 3;
        layer.wq = Some(weight(8, phase));
        layer.wk = Some(weight(2, phase + 1));
        layer.wv = Some(weight(2, phase + 2));
        layer.wo = Some(weight(4, phase + 3));
        layer.attn_q_norm = Some(vec![0.75, 1.0]);
        layer.attn_k_norm = Some(vec![1.0, 0.75]);
        layer.ffn_gate = Some(weight(4, phase + 4));
        layer.ffn_up = Some(weight(4, phase + 5));
        layer.ffn_down = Some(weight(4, phase + 6));
    }
    model.output_weight = f32_test_weight(
        vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0,
            0.0, 0.0, 0.25, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, -0.25,
        ],
        4,
        8,
    );
    let input: Vec<f32> = (0..259)
        .flat_map(|i| {
            [
                1.0 + (i % 3) as f32 / 7.0,
                ((i % 11) as f32 - 5.0) / 7.0,
                0.5 + (i % 5) as f32 / 6.0,
                (i % 7) as f32 / 9.0 - 0.4,
            ]
        })
        .collect();
    let positions: Vec<_> = (0..259).map(|i| [i; 4]).collect();
    let mut session =
        Qwen35Session::new_with_kv(&mut model, 263, 64, session_pool(), policy, format).unwrap();
    #[cfg(feature = "vulkan")]
    assert_eq!(
        session.gpu_enabled_for_test(),
        policy == ComputePolicy::Vulkan
    );

    let mut start = 0;
    let mut output = Vec::new();
    for rows in [255, 2, 1, 1] {
        let end = start + rows;
        output.push(
            session
                .step(&input[start * 4..end * 4], rows, &positions[start..end])
                .unwrap(),
        );
        start = end;
    }
    output
}

#[cfg(test)]
fn assert_half_kv_logits_close(reference: &[Vec<f32>], actual: &[Vec<f32>]) {
    assert_eq!(reference.len(), actual.len());
    for (step, (expected, logits)) in reference.iter().zip(actual).enumerate() {
        assert_eq!(expected.len(), 8);
        assert_eq!(logits.len(), expected.len());
        assert!(expected.iter().chain(logits).all(|v| v.is_finite()));
        let greedy = crate::ops::sampling::argmax(expected);
        // Make sure the fixture has a meaningful winner, even with rounded KV.
        let margin = expected[greedy]
            - expected
                .iter()
                .enumerate()
                .filter_map(|(i, &value)| (i != greedy).then_some(value))
                .fold(f32::NEG_INFINITY, f32::max);
        assert!(margin > 0.002, "step {step}: logit margin {margin}");
        assert_eq!(crate::ops::sampling::argmax(logits), greedy, "step {step}");
        // F16 storage rounds both K and V. Device arithmetic also uses its
        // own reduction kernels; compare the complete logit vector.
        let max_abs = expected
            .iter()
            .zip(logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 0.002, "step {step}: max logit error {max_abs}");
    }
}

#[test]
fn qwen35_half_kv_logits_match_f32_on_cpu() {
    use crate::core::scratchpad::KvFormat;
    let reference = half_kv_logit_fixture(KvFormat::F32, ComputePolicy::Cpu);
    let half = half_kv_logit_fixture(KvFormat::F16, ComputePolicy::Cpu);
    assert_half_kv_logits_close(&reference, &half);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn qwen35_half_kv_logits_match_cpu_and_f32_on_device() {
    use crate::core::scratchpad::KvFormat;
    crate::ops::enable_gpu();
    let context = crate::ops::get_vulkan_context().unwrap();
    let cpu_f32 = half_kv_logit_fixture(KvFormat::F32, ComputePolicy::Cpu);
    let cpu_f16 = half_kv_logit_fixture(KvFormat::F16, ComputePolicy::Cpu);
    let before = context.submission_count();
    let gpu_f32 = half_kv_logit_fixture(KvFormat::F32, ComputePolicy::Vulkan);
    let gpu_f16 = half_kv_logit_fixture(KvFormat::F16, ComputePolicy::Vulkan);
    assert!(context.submission_count() > before);
    assert_half_kv_logits_close(&cpu_f32, &gpu_f32);
    assert_half_kv_logits_close(&cpu_f16, &gpu_f16);
    assert_half_kv_logits_close(&gpu_f32, &gpu_f16);
}

#[test]
fn last_hidden_borrows_all_final_norm_rows_from_the_last_step() {
    let mut model = tiny_dense_session_model();
    model.config.norm_eps = 0.0;
    model.layers[0].wo = Some(f32_test_weight(vec![0.0; 16], 4, 4));
    model.layers[0].ffn_down = Some(f32_test_weight(vec![0.0; 16], 4, 4));
    let mut session = Qwen35Session::new_with_compute(
        &mut model,
        2,
        2,
        session_pool(),
        crate::compute::ComputePolicy::Cpu,
    )
    .unwrap();
    session
        .step(
            &[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            2,
            &[[0; 4], [1; 4]],
        )
        .unwrap();

    assert_eq!(
        session.last_hidden(2).unwrap(),
        &[1.2, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]
    );
}

#[test]
fn last_hidden_rejects_rows_not_produced_by_the_last_step() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 2, session_pool()).unwrap();
    session.step(&[0.0; 4], 1, &[[0; 4]]).unwrap();

    assert!(session.last_hidden(2).unwrap_err().contains("last step"));
}

#[test]
fn session_step_rejects_empty_token_batches() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    let error = session.step(&[], 0, &[]).unwrap_err();

    assert!(
        error.contains("requires at least one token"),
        "unexpected error: {error}"
    );
}

#[test]
fn session_step_rejects_embedding_length_overflow() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    let error = session.step(&[], usize::MAX, &[]).unwrap_err();

    assert!(
        error.contains("embedding length overflow"),
        "unexpected error: {error}"
    );
}

#[test]
fn session_step_enforces_capacity_across_calls() {
    let error = required_token_count(1, 1, 1).unwrap_err();

    assert!(
        error.contains("requires 2 tokens; session capacity is 1"),
        "unexpected error: {error}"
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn cpu_scope_prevents_model_from_creating_a_second_vulkan_session() {
    crate::ops::float::enable_gpu();
    assert!(crate::ops::get_vulkan_context().is_some());
    let mut model = tiny_q8_session_model();
    let pool = ComputePool::new(2);
    let mut scratch = Qwen35Scratchpad::new(&model.config, 3);
    let mut cache = KvCache::new_f32(1, 3, 256);
    scratch.x[..256].copy_from_slice(&model.embed_tokens(&[0]).unwrap());
    let _scope = ComputePool::disable_gpu_matmul_for_scope();
    model
        .forward(1, &mut cache, &mut scratch, &pool, &[[0; 4]])
        .unwrap();
    assert!(
        model.gpu.is_none(),
        "CPU fallback must not create a model-level GPU session"
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn gpu_failure_rechunks_the_remaining_prompt_with_bounded_scratch() {
    let mut model = tiny_dense_session_model();
    let mut baseline_model = tiny_dense_session_model();
    let mut fallback =
        Qwen35Session::new_with_prefill_batch_size(&mut model, 3, 1, session_pool()).unwrap();
    let mut baseline =
        Qwen35Session::new_with_prefill_batch_size(&mut baseline_model, 3, 1, session_pool())
            .unwrap();
    fallback.fail_gpu_once_for_test("prompt failure");

    let actual = fallback
        .step_with_tokens(&[0, 1, 2], &[[0; 4], [1; 4], [2; 4]])
        .unwrap();
    let expected = baseline
        .step_with_tokens(&[0, 1, 2], &[[0; 4], [1; 4], [2; 4]])
        .unwrap();

    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        snapshot_qwen35_recurrent_state(&fallback),
        snapshot_qwen35_recurrent_state(&baseline)
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn later_gpu_failure_recomputes_from_committed_cpu_shadow_and_stays_session_local() {
    // With parity tracing on, the MoE trunk reduces on the host instead of
    // the device (`moe.rs`'s `host_reduce`), so the GPU path no longer
    // computes what the CPU path does and this comparison has nothing to
    // say. The variable is process-global and another test in the same run
    // sets it, so skip rather than fail on the suite's scheduling.
    if std::env::var_os("RMI_PARITY_TRACE").is_some() {
        return;
    }
    // The device is process-wide, so whether this test sees a GPU session
    // depends on which test ran first. Hold the device lock and opt in
    // explicitly; the reference session below is pinned to the CPU policy so
    // the comparison always has a CPU baseline.
    let _device = crate::ops::float::gpu_test_guard();
    crate::ops::enable_gpu();
    let mut model = tiny_q8_session_model();
    let mut cpu_model = tiny_q8_session_model();
    let fallback_pool = Arc::new(ComputePool::new(2));
    let mut fallback = Qwen35Session::new(&mut model, 3, fallback_pool.clone()).unwrap();
    let mut cpu = Qwen35Session::new_with_compute(
        &mut cpu_model,
        3,
        crate::core::prefill::DEFAULT_PREFILL_BATCH_SIZE,
        Arc::new(ComputePool::new(2)),
        ComputePolicy::Cpu,
    )
    .unwrap();

    let first = fallback.embed_tokens(&[0]).unwrap();
    let second = fallback.embed_tokens(&[1]).unwrap();
    let third = fallback.embed_tokens(&[2]).unwrap();
    fallback.step(&first, 1, &[[0; 4]]).unwrap();
    cpu.step(&first, 1, &[[0; 4]]).unwrap();
    let KvCache::F32(committed) = fallback.kv_cache() else {
        panic!("Qwen3.5 KV cache should be F32");
    };
    assert!(committed
        .k
        .iter()
        .chain(&committed.v)
        .any(|value| *value != 0.0));

    fallback.fail_gpu_once_for_test("later token failure");
    assert!(fallback.gpu_enabled_for_test());
    assert!(!crate::vulkan::gpu_broken());
    fallback_pool.clear_gpu_disabled_workers_for_test();

    let actual = fallback.step(&second, 1, &[[1; 4]]).unwrap();
    let expected = cpu.step(&second, 1, &[[1; 4]]).unwrap();

    assert_eq!(
        actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        expected
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    );
    assert!(!fallback.gpu_enabled_for_test());
    assert!(!crate::vulkan::gpu_broken());
    assert_eq!(
        fallback_pool.gpu_disabled_workers_for_test() & 0b11,
        0b11,
        "the failed Q8_0 token must keep every worker out of legacy Vulkan",
    );
    fallback_pool.clear_gpu_disabled_workers_for_test();

    let actual = fallback.step(&third, 1, &[[2; 4]]).unwrap();
    let expected = cpu.step(&third, 1, &[[2; 4]]).unwrap();
    assert_eq!(
        actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
        expected
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        fallback_pool.gpu_disabled_workers_for_test() & 0b11,
        0b11,
        "subsequent Q8_0 tokens must keep every worker out of legacy Vulkan",
    );
    assert!(!crate::vulkan::gpu_broken());
    let (KvCache::F32(actual_cache), KvCache::F32(expected_cache)) =
        (fallback.kv_cache(), cpu.kv_cache())
    else {
        panic!("Qwen3.5 KV cache should be F32");
    };
    assert_eq!(actual_cache.k, expected_cache.k);
    assert_eq!(actual_cache.v, expected_cache.v);
}

#[test]
fn session_embed_token_returns_expected_row() {
    let mut model = tiny_dense_session_model();
    let session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    // token id 3 -> row offset 12 -> [12, 13, 14, 15]
    let row = session.embed_token(3).unwrap();
    assert_eq!(row, vec![12.0, 13.0, 14.0, 15.0]);

    // token id 0 -> [0, 1, 2, 3]
    let row0 = session.embed_token(0).unwrap();
    assert_eq!(row0, vec![0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn session_embed_token_out_of_range_errors() {
    let mut model = tiny_dense_session_model();
    let session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    let err = session.embed_token(8).unwrap_err();
    assert!(err.contains("out of range"), "unexpected error: {err}");
    let err2 = session.embed_token(u32::MAX).unwrap_err();
    assert!(err2.contains("out of range"));
}

#[test]
fn session_embed_tokens_concatenates_rows() {
    let mut model = tiny_dense_session_model();
    let session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    let all = session.embed_tokens(&[0, 1, 2]).unwrap();
    assert_eq!(all.len(), 12);
    assert_eq!(&all[0..4], &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(&all[4..8], &[4.0, 5.0, 6.0, 7.0]);
    assert_eq!(&all[8..12], &[8.0, 9.0, 10.0, 11.0]);
}

#[test]
fn session_embed_tokens_rejects_out_of_range_ids() {
    let mut model = tiny_dense_session_model();
    let session = Qwen35Session::new(&mut model, 1, session_pool()).unwrap();

    assert!(session
        .embed_tokens(&[0, 99, 2])
        .unwrap_err()
        .contains("vocab=8"));
}

#[test]
fn session_set_next_position_and_reset() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 2, session_pool()).unwrap();

    assert_eq!(session.next_position(), 0);
    session.set_next_position(42);
    assert_eq!(session.next_position(), 42);

    session.reset();
    assert_eq!(session.next_position(), 0);
    // Cache should be empty (all zeros) after reset
    if let KvCache::F32(c) = session.kv_cache() {
        assert!(c.k.iter().all(|v| *v == 0.0));
        assert!(c.v.iter().all(|v| *v == 0.0));
    } else {
        panic!("Qwen3.5 KV cache should be F32");
    }
}

#[test]
fn session_step_validates_embedding_and_position_lengths() {
    let mut model = tiny_dense_session_model();
    let mut session = Qwen35Session::new(&mut model, 2, session_pool()).unwrap();

    // embeddings.len() != n_tokens * n_embd
    let bad = vec![0.0f32; 7];
    let positions = [[0usize; 4]; 2];
    let err = session.step(&bad, 2, &positions).unwrap_err();
    assert!(err.contains("embeddings length"), "unexpected error: {err}");

    // positions.len() != n_tokens
    let good = vec![0.0f32; 8];
    let one_pos = [[0usize; 4]; 1];
    let err = session.step(&good, 2, &one_pos).unwrap_err();
    assert!(err.contains("positions length"), "unexpected error: {err}");
}
