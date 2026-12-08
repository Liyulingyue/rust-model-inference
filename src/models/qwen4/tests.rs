//! Small Qwen4-specific fixtures for HC, PLE, QSA and MTP.

use crate::compute::ComputePolicy;
use crate::core::tensor::GGMLType;
use crate::core::thread_pool::ComputePool;
use crate::models::hybrid::trunk::tests::{
    f32_test_weight, tiny_dense_session_model, tiny_recurrent_session_model,
};
use crate::models::hybrid::trunk::{Qwen35Model, Qwen35Session};
use std::sync::Arc;

fn tiny_qwen4_session_model() -> Qwen35Model<'static> {
    use super::config::Qwen4Params;
    use super::weights::{Qwen4LayerWeights, Qwen4TrunkWeights};
    use crate::models::hybrid::trunk::config::Qwen35Moe;
    use crate::models::hybrid::trunk::weights::Qwen35MoeWeights;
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

#[cfg(test)]
pub(crate) fn tiny_qwen4_mtp_model() -> Qwen35Model<'static> {
    use super::weights::Qwen4MtpWeights;
    use crate::models::qwen4::qsa::QsaWeights;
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
fn qwen4_and_qwen35_require_their_own_constructors() {
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
    struct Qwen35Source(MetaValue);
    impl TensorSource for Qwen35Source {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "general.architecture").then_some(&self.0)
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            panic!("a foreign architecture must fail before loading tensors")
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            panic!("a foreign architecture must fail before loading tensors")
        }
    }
    let source = Qwen35Source(MetaValue::String("qwen35".into()));
    assert!(super::Qwen4Model::from_source(&source)
        .err()
        .unwrap()
        .contains("qwen4exp"));
    let source = Qwen35Source(MetaValue::String("qwen4exp".into()));
    assert!(Qwen35Model::from_source(&source)
        .err()
        .unwrap()
        .contains("Qwen4Model::from_source"));
}
