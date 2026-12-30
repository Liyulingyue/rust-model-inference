//! Test fixtures shared by `util::tests`, `base::tests`, and downstream
//! integration tests (ASR / TTS) that need a minimal Qwen3Model or a
//! mock GGUF metadata source.

#![cfg(test)]

use crate::core::scratchpad::{KvCache, KvFormat, KvState};
use crate::core::tensor::{GGMLType, MetaValue, MetaValueType, TensorInfo, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::BPETokenizer;
use crate::models::qwen3::trunk::config::{Qwen3Config, Qwen3Rope, Qwen3VlSwitches};
use crate::models::qwen3::trunk::forward::{Qwen3GenerateOptions, Qwen3Input};
use crate::models::qwen3::trunk::session::Qwen3Session;
use crate::models::qwen3::trunk::weights::{Qwen3LayerWeights, Qwen3Model};
use crate::ops::kernel::{QuantizedTensor, Weight};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) struct TestTensorSource;

impl TensorSource for TestTensorSource {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, _name: &str) -> Option<&TensorInfo> {
        None
    }

    fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
        None
    }
}

#[derive(Default)]
pub(crate) struct MapTensorSource {
    pub(crate) metadata: HashMap<String, MetaValue>,
    pub(crate) tensors: HashMap<String, TensorInfo>,
}

impl TensorSource for MapTensorSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    fn tensor_slice(&self, _name: &str) -> Option<&[u8]> {
        None
    }
}

pub(crate) fn qwen3vl_metadata_source() -> MapTensorSource {
    MapTensorSource {
        metadata: HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen3vl".into()),
            ),
            ("qwen3vl.embedding_length".into(), MetaValue::Uint32(1024)),
            ("qwen3vl.block_count".into(), MetaValue::Uint32(28)),
            ("qwen3vl.attention.head_count".into(), MetaValue::Uint32(16)),
            (
                "qwen3vl.attention.head_count_kv".into(),
                MetaValue::Uint32(8),
            ),
            (
                "qwen3vl.attention.key_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen3vl.attention.value_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen3vl.feed_forward_length".into(),
                MetaValue::Uint32(3072),
            ),
            ("qwen3vl.context_length".into(), MetaValue::Uint32(65_536)),
            (
                "qwen3vl.rope.freq_base".into(),
                MetaValue::Float32(1_000_000.0),
            ),
            (
                "qwen3vl.rope.dimension_sections".into(),
                MetaValue::Array(
                    MetaValueType::Int32,
                    [24, 20, 20, 0].map(MetaValue::Int32).to_vec(),
                ),
            ),
            (
                "qwen3vl.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("qwen3vl.n_deepstack_layers".into(), MetaValue::Uint32(3)),
            ("qwen3vl.vocab_size".into(), MetaValue::Uint32(151_936)),
        ]),
        tensors: HashMap::new(),
    }
}

/// `qwen2vl` metadata for the Qwen2.5-VL-7B text tower that the LongCat text
/// encoder drives: `n_embd=3584`, 28 layers, 28 heads, 4 KV heads,
/// `head_dim=128`, `n_ff=18944`, `freq_base=1_000_000.0`,
/// `mrope_section=[16, 24, 24]`. `qwen2vl` is the only arch with QKV bias and
/// the only one that must not be given QK norm.
pub(crate) fn qwen2vl_metadata_source() -> MapTensorSource {
    MapTensorSource {
        metadata: HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen2vl".into()),
            ),
            ("qwen2vl.embedding_length".into(), MetaValue::Uint32(3584)),
            ("qwen2vl.block_count".into(), MetaValue::Uint32(28)),
            ("qwen2vl.attention.head_count".into(), MetaValue::Uint32(28)),
            (
                "qwen2vl.attention.head_count_kv".into(),
                MetaValue::Uint32(4),
            ),
            (
                "qwen2vl.attention.key_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen2vl.attention.value_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen2vl.feed_forward_length".into(),
                MetaValue::Uint32(18_944),
            ),
            ("qwen2vl.context_length".into(), MetaValue::Uint32(32_768)),
            (
                "qwen2vl.rope.freq_base".into(),
                MetaValue::Float32(1_000_000.0),
            ),
            // Qwen2.5-VL's mrope_section is [16, 24, 24]; the loader pads the
            // fourth axis with 0, which `rope_mrope` must treat as "no fourth
            // axis" rather than as a fourth rotary segment.
            (
                "qwen2vl.rope.dimension_sections".into(),
                MetaValue::Array(
                    MetaValueType::Int32,
                    [16, 24, 24, 0].map(MetaValue::Int32).to_vec(),
                ),
            ),
            (
                "qwen2vl.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("qwen2vl.vocab_size".into(), MetaValue::Uint32(152_064)),
        ]),
        tensors: HashMap::new(),
    }
}

/// `qwen3vl` metadata for `Qwen3-VL-4B-Instruct` (Qwen/Qwen3-VL-4B-Instruct-GGUF).
/// The LLM backbone is the Qwen3-4B dense trunk (`n_embd=2560`, 36 layers,
/// 32 heads, 8 KV heads, `head_dim=128`, `n_ff=9728`, 256 K context,
/// `freq_base=5_000_000.0`, `mrope_section=[24, 20, 20]`).
pub(crate) fn qwen3vl_4b_metadata_source() -> MapTensorSource {
    MapTensorSource {
        metadata: HashMap::from([
            (
                "general.architecture".into(),
                MetaValue::String("qwen3vl".into()),
            ),
            ("qwen3vl.embedding_length".into(), MetaValue::Uint32(2560)),
            ("qwen3vl.block_count".into(), MetaValue::Uint32(36)),
            ("qwen3vl.attention.head_count".into(), MetaValue::Uint32(32)),
            (
                "qwen3vl.attention.head_count_kv".into(),
                MetaValue::Uint32(8),
            ),
            (
                "qwen3vl.attention.key_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen3vl.attention.value_length".into(),
                MetaValue::Uint32(128),
            ),
            (
                "qwen3vl.feed_forward_length".into(),
                MetaValue::Uint32(9728),
            ),
            ("qwen3vl.context_length".into(), MetaValue::Uint32(262_144)),
            (
                "qwen3vl.rope.freq_base".into(),
                MetaValue::Float32(5_000_000.0),
            ),
            (
                "qwen3vl.rope.dimension_sections".into(),
                MetaValue::Array(
                    MetaValueType::Int32,
                    [24, 20, 20, 0].map(MetaValue::Int32).to_vec(),
                ),
            ),
            (
                "qwen3vl.attention.layer_norm_rms_epsilon".into(),
                MetaValue::Float32(1e-6),
            ),
            ("qwen3vl.n_deepstack_layers".into(), MetaValue::Uint32(3)),
            ("qwen3vl.vocab_size".into(), MetaValue::Uint32(151_936)),
        ]),
        tensors: HashMap::new(),
    }
}

pub(crate) fn test_model(tokenizer: Arc<BPETokenizer>, n_ctx: usize, n_embd: usize) -> Qwen3Model {
    assert!(n_embd > 0 && n_embd % 32 == 0);
    let row_bytes = n_embd / 32 * 34;
    let embd_box = vec![0u8; tokenizer.vocab_size() * row_bytes].into_boxed_slice();
    let embd_bytes: &'static [u8] = Box::leak(embd_box);
    let token_embedding = Weight::from_quantized(QuantizedTensor::from_bytes(
        embd_bytes,
        GGMLType::Q8_0,
        n_embd,
        tokenizer.vocab_size(),
    ));
    let output = Weight::from_quantized(QuantizedTensor::from_bytes(
        embd_bytes,
        GGMLType::Q8_0,
        n_embd,
        tokenizer.vocab_size(),
    ));
    Qwen3Model {
        source: Arc::new(TestTensorSource),
        pool: Arc::new(ComputePool::new(1)),
        config: Qwen3Config {
            architecture: "qwen3".into(),
            n_embd,
            n_layer: 0,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head_k: n_embd,
            n_embd_head_v: n_embd,
            n_ff: n_embd,
            vocab: tokenizer.vocab_size(),
            n_ctx,
            eps: 1e-6,
            freq_base: 1_000_000.0,
            has_qk_norm: false,
            has_qkv_bias: false,
            n_deepstack_layers: 0,
            moe: None,
            rope: Qwen3Rope::Neox,
        },
        tokenizer,
        layers: Vec::new(),
        output_norm: vec![1.0; n_embd],
        token_embedding,
        output,
        cls_score: None,
        switches: Qwen3VlSwitches::default(),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct KvSnapshot {
    seq_len: usize,
    words: Vec<u32>,
}

fn fixture_tokenizer() -> Arc<BPETokenizer> {
    let tokens = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let metadata: HashMap<String, MetaValue> = HashMap::from([
        (
            "tokenizer.ggml.model".into(),
            MetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetaValue::String("qwen2".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetaValue::Array(
                MetaValueType::String,
                tokens
                    .into_iter()
                    .map(|token| MetaValue::String(token.into()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetaValue::Array(
                MetaValueType::Uint32,
                vec![MetaValue::Uint32(1); tokens.len()],
            ),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetaValue::Array(MetaValueType::String, Vec::new()),
        ),
    ]);
    Arc::new(BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned()).unwrap())
}

fn f32_weight(n_in: usize, n_out: usize, seed: usize) -> Weight<'static> {
    let mut bytes = Vec::with_capacity(n_in * n_out * std::mem::size_of::<f32>());
    for row in 0..n_out {
        for column in 0..n_in {
            let value = ((row * 7 + column * 13 + seed) % 23) as f32 / 64.0 - 0.171875;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let mut weight = Weight::from_quantized(QuantizedTensor::from_bytes(
        Box::leak(bytes.into_boxed_slice()),
        GGMLType::F32,
        n_in,
        n_out,
    ));
    weight.n_in = n_in;
    weight.n_out = n_out;
    weight
}

/// The same fixture in F16, because the F16 kernel is the only one that
/// rounds the *activation* to F16 on the prepared-row path -- and that is
/// what [`Qwen3Model::use_f32_f16_activations`] turns off.
fn f16_weight(n_in: usize, n_out: usize, seed: usize) -> Weight<'static> {
    let mut bytes = Vec::with_capacity(n_in * n_out * std::mem::size_of::<u16>());
    for row in 0..n_out {
        for column in 0..n_in {
            let value = ((row * 7 + column * 13 + seed) % 23) as f32 / 64.0 - 0.171875;
            bytes.extend_from_slice(&crate::ops::f32_to_f16(value).to_le_bytes());
        }
    }
    Weight::from_quantized(QuantizedTensor::from_bytes(
        Box::leak(bytes.into_boxed_slice()),
        GGMLType::F16,
        n_in,
        n_out,
    ))
}

pub(super) fn deterministic_session_model(n_ctx: usize) -> Qwen3Model {
    const WIDTH: usize = 32;
    const VOCAB: usize = 8;
    Qwen3Model {
        source: Arc::new(TestTensorSource),
        tokenizer: fixture_tokenizer(),
        pool: Arc::new(ComputePool::new(2)),
        config: Qwen3Config {
            architecture: "qwen3".into(),
            n_embd: WIDTH,
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head_k: WIDTH,
            n_embd_head_v: WIDTH,
            n_ff: WIDTH,
            vocab: VOCAB,
            n_ctx,
            eps: 1e-6,
            freq_base: 10_000.0,
            has_qk_norm: false,
            has_qkv_bias: false,
            n_deepstack_layers: 0,
            moe: None,
            rope: Qwen3Rope::Neox,
        },
        layers: vec![Qwen3LayerWeights {
            attn_norm: vec![1.0; WIDTH],
            ffn_norm: vec![1.0; WIDTH],
            q_norm: None,
            k_norm: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            moe_router: None,
            moe_gate: None,
            moe_up: None,
            moe_down: None,
            wq: f32_weight(WIDTH, WIDTH, 1),
            wk: f32_weight(WIDTH, WIDTH, 2),
            wv: f32_weight(WIDTH, WIDTH, 3),
            wo: f32_weight(WIDTH, WIDTH, 4),
            w_gate: f32_weight(WIDTH, WIDTH, 5),
            w_up: f32_weight(WIDTH, WIDTH, 6),
            w_down: f32_weight(WIDTH, WIDTH, 7),
        }],
        output_norm: vec![1.0; WIDTH],
        token_embedding: f32_weight(WIDTH, VOCAB, 8),
        output: f32_weight(WIDTH, VOCAB, 9),
        cls_score: None,
        switches: Qwen3VlSwitches::default(),
    }
}

/// Search-ASR's MoE decoder has to reach the device in both phases: the
/// prefill's batched rows and the decode's single row.
///
/// This used to be `#[ignore = "requires Vulkan hardware"]`, which meant CI
/// never ran it -- and CI *has* a Vulkan ICD (Lavapipe). A device path whose
/// only test never runs can rot silently, so it now skips only when there is
/// no device at all, and CI runs it on Lavapipe.
#[cfg(feature = "vulkan")]
#[test]
fn search_asr_moe_prefill_and_decode_use_device() {
    use crate::compute::ComputePolicy;
    crate::ops::float::enable_gpu();
    if crate::ops::get_vulkan_context().is_none() {
        eprintln!("no vulkan context; skip");
        return;
    }
    let mut model = deterministic_session_model(16);
    model.config.architecture = "qwen3vlmoe".into();
    model.config.moe = Some(crate::core::loader::Qwen3MoeConfig {
        expert_count: 2,
        expert_used_count: 2,
        expert_ffn: 32,
        shared_expert_ffn: 0,
    });
    let layer = &mut model.layers[0];
    layer.moe_router = Some(vec![0.01; 64]);
    layer.moe_gate = Some(vec![f32_weight(32, 32, 10), f32_weight(32, 32, 11)]);
    layer.moe_up = Some(vec![f32_weight(32, 32, 12), f32_weight(32, 32, 13)]);
    layer.moe_down = Some(vec![f32_weight(32, 32, 14), f32_weight(32, 32, 15)]);
    let positions = super::positions::qwen_text_positions(3);
    let embeddings: Vec<_> = (0..96).map(|index| (index as f32 * 0.17).sin()).collect();
    let generate = |policy: ComputePolicy| {
        let _scope = policy.configure_cli().unwrap();
        model
            .generate_asr(
                Qwen3Input {
                    token_ids: &[1, 2, 3],
                    positions: &positions,
                    embeddings: Some(&embeddings),
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: 3,
                    temperature: 0.0,
                    prefill_batch_size: 3,
                },
                1.0,
            )
            .unwrap()
    };
    let reference = generate(ComputePolicy::Cpu);
    let actual = generate(ComputePolicy::Vulkan);
    assert_eq!(actual.token_ids, reference.token_ids);
    assert!(actual.prompt_submissions > 0 && actual.decode_submissions > 0);
    eprintln!(
        "MoE prompt={} decode={} tokens={:?}",
        actual.prompt_submissions, actual.decode_submissions, actual.token_ids
    );
}

/// The Qwen3-VL inference switches are read once, at load time, and only the
/// boolean `true` turns one on.
///
/// The rule used to be spelled out at each of the three use sites, so the
/// sites could disagree about what "on" means. It lives in
/// [`Qwen3VlSwitches`] now; this pins it.
#[test]
fn qwen3vl_switches_only_accept_the_boolean_true() {
    let source_with = |value: MetaValue| MapTensorSource {
        metadata: HashMap::from([("qwen3vl.weight_only_projections".into(), value)]),
        tensors: HashMap::new(),
    };

    let switches = Qwen3VlSwitches::from_source(&source_with(MetaValue::Bool(true)));
    assert!(switches.weight_only_projections);
    // The other two are absent from that source.
    assert!(!switches.vulkan_f32_kv);
    assert!(!switches.compensated_rms_norm);

    // Anything that is not the boolean `true` means "off": a different type,
    // a different value, a missing key.
    for value in [
        MetaValue::Bool(false),
        MetaValue::Uint32(1),
        MetaValue::String("true".into()),
    ] {
        let switches = Qwen3VlSwitches::from_source(&source_with(value));
        assert!(
            !switches.weight_only_projections,
            "only the boolean true enables a switch"
        );
    }
    let switches = Qwen3VlSwitches::from_source(&MapTensorSource {
        metadata: HashMap::new(),
        tensors: HashMap::new(),
    });
    assert!(!switches.weight_only_projections);
}

/// A model whose projections are all F16, with one MoE expert and a
/// classification head.
///
/// The Sophon Talker is the only caller of
/// [`Qwen3Model::use_f32_f16_activations`]: its greedy speech IDs depend on
/// how the activations are rounded, so every F16 projection it runs has to
/// keep the F32 activation. The fixture is exhaustive on purpose -- a new
/// field in `Qwen3LayerWeights` stops this from compiling instead of
/// silently escaping the policy.
fn f16_model() -> Qwen3Model {
    const WIDTH: usize = 32;
    const VOCAB: usize = 8;
    Qwen3Model {
        source: Arc::new(TestTensorSource),
        tokenizer: fixture_tokenizer(),
        pool: Arc::new(ComputePool::new(2)),
        config: Qwen3Config {
            architecture: "qwen3".into(),
            n_embd: WIDTH,
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            n_embd_head_k: WIDTH,
            n_embd_head_v: WIDTH,
            n_ff: WIDTH,
            vocab: VOCAB,
            n_ctx: 16,
            eps: 1e-6,
            freq_base: 10_000.0,
            has_qk_norm: false,
            has_qkv_bias: false,
            n_deepstack_layers: 0,
            moe: Some(crate::core::loader::Qwen3MoeConfig {
                expert_count: 1,
                expert_used_count: 1,
                expert_ffn: WIDTH,
                shared_expert_ffn: WIDTH,
            }),
            rope: Qwen3Rope::Neox,
        },
        layers: vec![Qwen3LayerWeights {
            attn_norm: vec![1.0; WIDTH],
            ffn_norm: vec![1.0; WIDTH],
            q_norm: None,
            k_norm: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            moe_router: None,
            moe_gate: Some(vec![f16_weight(WIDTH, WIDTH, 10)]),
            moe_up: Some(vec![f16_weight(WIDTH, WIDTH, 11)]),
            moe_down: Some(vec![f16_weight(WIDTH, WIDTH, 12)]),
            wq: f16_weight(WIDTH, WIDTH, 1),
            wk: f16_weight(WIDTH, WIDTH, 2),
            wv: f16_weight(WIDTH, WIDTH, 3),
            wo: f16_weight(WIDTH, WIDTH, 4),
            w_gate: f16_weight(WIDTH, WIDTH, 5),
            w_up: f16_weight(WIDTH, WIDTH, 6),
            w_down: f16_weight(WIDTH, WIDTH, 7),
        }],
        output_norm: vec![1.0; WIDTH],
        token_embedding: f32_weight(WIDTH, VOCAB, 8),
        output: f16_weight(WIDTH, VOCAB, 9),
        cls_score: Some(f16_weight(WIDTH, 2, 13)),
        switches: Qwen3VlSwitches::default(),
    }
}

#[test]
fn f16_projections_keep_f32_activations() {
    let mut model = f16_model();
    // Before the policy the F16 kernels round the activation to F16.
    assert!(!model.layers[0].wq.kernel.keeps_f32_activation());
    assert!(!model.output.kernel.keeps_f32_activation());
    assert!(!model
        .cls_score
        .as_ref()
        .expect("cls_score")
        .kernel
        .keeps_f32_activation());

    model.use_f32_f16_activations();

    let layer = &model.layers[0];
    for (name, weight) in [
        ("wq", &layer.wq),
        ("wk", &layer.wk),
        ("wv", &layer.wv),
        ("wo", &layer.wo),
        ("w_gate", &layer.w_gate),
        ("w_up", &layer.w_up),
        ("w_down", &layer.w_down),
    ] {
        assert!(
            weight.kernel.keeps_f32_activation(),
            "{name} must keep the F32 activation"
        );
    }
    for (name, experts) in [
        ("moe_gate", layer.moe_gate.as_ref().expect("moe_gate")),
        ("moe_up", layer.moe_up.as_ref().expect("moe_up")),
        ("moe_down", layer.moe_down.as_ref().expect("moe_down")),
    ] {
        for (index, weight) in experts.iter().enumerate() {
            assert!(
                weight.kernel.keeps_f32_activation(),
                "{name}[{index}] must keep the F32 activation"
            );
        }
    }
    assert!(model.output.kernel.keeps_f32_activation());
    assert!(model
        .cls_score
        .as_ref()
        .expect("cls_score")
        .kernel
        .keeps_f32_activation());
}

#[test]
fn mage_projection_session_keeps_host_kv_and_cpu_numerics() {
    use crate::compute::ComputePolicy;
    let _scope = ComputePolicy::Cpu.enter_legacy_scope();
    let mut model = deterministic_session_model(16);
    let ids = [0, 1, 2];
    let positions = super::positions::qwen_text_positions(ids.len());
    let input = || super::forward::Qwen3Input {
        token_ids: &ids,
        positions: &positions,
        embeddings: None,
        deepstack_embeddings: None,
    };
    let expected = Qwen3Session::new_with_compute(
        &model,
        16,
        KvFormat::F32,
        crate::KvLifecycle::Ephemeral,
        ComputePolicy::Cpu,
    )
    .unwrap()
    .forward_logits(input(), 2)
    .unwrap()
    .0;
    model.config.architecture = crate::models::mage_vl::ARCH.into();
    for policy in [ComputePolicy::Cpu, ComputePolicy::Auto] {
        let mut session = Qwen3Session::new_with_compute(
            &model,
            16,
            KvFormat::F32,
            crate::KvLifecycle::Ephemeral,
            policy,
        )
        .unwrap();
        assert_eq!(session.compute_policy, policy);
        assert_eq!(
            session.hidden_linear.is_some(),
            policy == ComputePolicy::Auto
        );
        assert_eq!(session.forward_logits(input(), 2).unwrap().0, expected);
        assert_eq!(session.kv_state().format, KvFormat::F32);
    }
    #[cfg(not(feature = "vulkan"))]
    assert!(Qwen3Session::new_with_compute(
        &model,
        16,
        KvFormat::F32,
        crate::KvLifecycle::Ephemeral,
        ComputePolicy::Vulkan
    )
    .err()
    .unwrap()
    .contains("vulkan"));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires hardware Vulkan; run alone with RUST_GPU_MIN_OUTPUTS=0 and --test-threads=1"]
fn mage_projection_session_runs_quantized_prefill_and_decode_on_device() {
    use crate::compute::ComputePolicy;
    assert_eq!(crate::ops::kernel::vulkan::min_gpu_matmul_outputs(), 0);
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    for dtype in [GGMLType::F32, GGMLType::BF16, GGMLType::Q8_0, GGMLType::Q4K] {
        let mut model = deterministic_session_model(16);
        model.config.architecture = crate::models::mage_vl::ARCH.into();
        model.config.n_embd = 256;
        model.config.n_embd_head_k = 256;
        model.config.n_embd_head_v = 256;
        model.config.n_ff = 256;
        model.output_norm = vec![1.0; 256];
        model.token_embedding = f32_weight(256, 8, 8);
        model.output = f32_weight(256, 8, 9);
        let layer = &mut model.layers[0];
        layer.attn_norm = vec![1.0; 256];
        layer.ffn_norm = vec![1.0; 256];
        for (seed, weight) in [
            &mut layer.wq,
            &mut layer.wk,
            &mut layer.wv,
            &mut layer.wo,
            &mut layer.w_gate,
            &mut layer.w_up,
            &mut layer.w_down,
        ]
        .into_iter()
        .enumerate()
        {
            let bytes: Vec<u8> = match dtype {
                GGMLType::F32 | GGMLType::BF16 => (0..256 * 256)
                    .flat_map(|i| {
                        let value = ((i * 13 + seed * 7) % 23) as f32 / 256.0 - 0.043;
                        if dtype == GGMLType::F32 {
                            value.to_le_bytes().to_vec()
                        } else {
                            crate::ops::f32_to_bf16(value).to_le_bytes().to_vec()
                        }
                    })
                    .collect(),
                GGMLType::Q8_0 => (0..256 * 8)
                    .flat_map(|block| {
                        let mut bytes = crate::ops::f32_to_f16(0.0005).to_le_bytes().to_vec();
                        bytes.extend(
                            (0..32)
                                .map(|i| ((i * 13 + block * 7 + seed) % 179) as i8 - 89)
                                .map(|q| q as u8),
                        );
                        bytes
                    })
                    .collect(),
                GGMLType::Q4K => (0..256)
                    .flat_map(|row| {
                        let mut bytes = vec![0; 144];
                        bytes[..2].copy_from_slice(&crate::ops::f32_to_f16(0.0001).to_le_bytes());
                        bytes[2..4].copy_from_slice(&crate::ops::f32_to_f16(0.0007).to_le_bytes());
                        bytes[4..16].fill(0x11);
                        for (i, b) in bytes[16..].iter_mut().enumerate() {
                            *b = (i * 13 + row * 7 + seed) as u8;
                        }
                        bytes
                    })
                    .collect(),
                _ => unreachable!(),
            };
            *weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                Box::leak(bytes.into_boxed_slice()),
                dtype,
                256,
                256,
            ));
        }
        for kv in [KvFormat::F32, KvFormat::F16] {
            let mut cpu = Qwen3Session::new_with_compute(
                &model,
                16,
                kv,
                crate::KvLifecycle::Ephemeral,
                ComputePolicy::Cpu,
            )
            .unwrap();
            for policy in [ComputePolicy::Vulkan, ComputePolicy::Auto] {
                cpu.reset_kv();
                let mut device = Qwen3Session::new_with_compute(
                    &model,
                    16,
                    kv,
                    crate::KvLifecycle::Ephemeral,
                    policy,
                )
                .unwrap();
                assert!(
                    device.gpu.is_none(),
                    "Mage uses projections, not the Qwen resident graph"
                );
                for ids in [&[0, 1, 2][..], &[3][..], &[4][..]] {
                    let base = cpu.kv_state().seq_len;
                    let positions: Vec<_> = (base..base + ids.len()).map(|i| [i; 4]).collect();
                    let input = || Qwen3Input {
                        token_ids: ids,
                        positions: &positions,
                        embeddings: None,
                        deepstack_embeddings: None,
                    };
                    let expected = cpu.forward_logits(input(), 2).unwrap().0;
                    let before = context.compute_stats().submissions;
                    let actual = device.forward_logits(input(), 2).unwrap().0;
                    assert!(
                        context.compute_stats().submissions > before,
                        "{dtype:?}/{kv:?}/{policy:?}"
                    );
                    super::session::validate_model_logits(&actual, &expected).unwrap();
                    assert_eq!(device.kv_state().seq_len, cpu.kv_state().seq_len);
                    eprintln!(
                        "Mage synthetic {dtype:?}/{kv:?}/{policy:?} tokens={} max_abs={}",
                        ids.len(),
                        actual
                            .iter()
                            .zip(&expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max)
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(not(feature = "vulkan"))]
fn hidden_layer_capture_honors_policy_without_vulkan() {
    let mut model = deterministic_session_model(16);
    model
        .layers
        .push(deterministic_session_model(16).layers.remove(0));
    model.config.n_layer = 2;
    let _scope = crate::compute::ComputePolicy::Vulkan.enter_legacy_scope();
    let result = model.text_encode_hidden_layers(&[0, 1], &[[0; 4], [1; 4]], &[true, false], &[1]);
    if crate::ops::scalar_mode() {
        assert!(result.is_ok());
    } else {
        let error = result.unwrap_err();
        assert!(error.contains("vulkan"), "{error}");
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a hardware Vulkan device; run alone with --test-threads=1"]
fn hidden_layer_capture_auto_dispatches_with_padding_and_tiles() {
    use crate::compute::ComputePolicy;
    let mut model = deterministic_session_model(260);
    model
        .layers
        .push(deterministic_session_model(260).layers.remove(0));
    model.config.n_layer = 2;
    let ids: Vec<_> = (0..257).map(|i| i % 8).collect();
    let mut mask = vec![true; ids.len()];
    mask[2] = false;
    let positions: Vec<_> = (0..ids.len())
        .map(|i| [if mask[i] { i } else { 1 }; 4])
        .collect();
    let expected = {
        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        model
            .text_encode_hidden_layers(&ids, &positions, &mask, &[1])
            .unwrap()
    };
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    let before = context.compute_stats();
    let actual = {
        let _scope = ComputePolicy::Auto.enter_legacy_scope();
        model
            .text_encode_hidden_layers(&ids, &positions, &mask, &[1])
            .unwrap()
    };
    assert!(
        context.compute_stats().submissions > before.submissions,
        "hidden-layer extraction must reach GPU projections"
    );
    let l2 = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>()
        / expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    assert!(l2.sqrt() < 0.005, "relative L2 {}", l2.sqrt());
    let before_cpu = context.compute_stats();
    let cpu = {
        let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
        let _auto = ComputePolicy::Auto.enter_legacy_scope();
        model
            .text_encode_hidden_layers(&ids, &positions, &mask, &[1])
            .unwrap()
    };
    assert_eq!(cpu, expected);
    assert_eq!(context.compute_stats().submissions, before_cpu.submissions);
}

#[test]
fn hidden_layer_capture_is_token_major_and_respects_padding() {
    let mut model = deterministic_session_model(16);
    model
        .layers
        .push(deterministic_session_model(16).layers.remove(0));
    model
        .layers
        .push(deterministic_session_model(16).layers.remove(0));
    model.config.n_layer = 3;
    let positions = [[0; 4], [1; 4], [1; 4], [3; 4]];
    let mask = [true, true, false, true];
    let captured = model
        .text_encode_hidden_layers(&[0, 1, 2, 3], &positions, &mask, &[1, 2])
        .unwrap();
    assert_eq!(captured.len(), 4 * 2 * 32);
    for (index, depth) in [1, 2].into_iter().enumerate() {
        model.config.n_layer = depth;
        let expected = model
            .text_encode_embeddings(
                model.embed_tokens(&[0, 1, 2, 3]).unwrap(),
                &positions,
                &mask,
            )
            .unwrap();
        for token in 0..4 {
            let start = (token * 2 + index) * 32;
            let mut normalized = [0.0; 32];
            crate::ops::rms_norm(
                &captured[start..start + 32],
                &model.output_norm,
                &mut normalized,
                model.config.eps,
            );
            assert_eq!(&normalized, &expected[token * 32..(token + 1) * 32]);
        }
    }
    model.config.n_layer = 3;
    let changed = model
        .text_encode_hidden_layers(&[0, 1, 7, 3], &positions, &mask, &[1, 2])
        .unwrap();
    assert_eq!(&captured[3 * 64..], &changed[3 * 64..]);
    assert_ne!(&captured[2 * 64..3 * 64], &changed[2 * 64..3 * 64]);
    for layers in [&[][..], &[0], &[2, 1], &[1, 1], &[3]] {
        assert!(model
            .text_encode_hidden_layers(&[0, 1, 2, 3], &positions, &mask, layers)
            .is_err());
    }
}

#[test]
fn text_embeddings_mask_hides_middle_padding_from_later_tokens() {
    let model = deterministic_session_model(16);
    let positions = [[0, 0, 0, 0], [1, 1, 1, 0], [2, 2, 2, 0], [3, 3, 3, 0]];
    let mask = [true, true, false, true];
    let baseline = model.embed_tokens(&[0, 1, 2, 3]).unwrap();
    let expected = model
        .text_encode_embeddings(baseline.clone(), &positions, &mask)
        .unwrap();
    let mut changed = baseline;
    changed[64..96].fill(10.0);
    let actual = model
        .text_encode_embeddings(changed, &positions, &mask)
        .unwrap();
    assert_eq!(&actual[96..128], &expected[96..128]);
    assert_ne!(&actual[64..96], &expected[64..96]);
}

fn snapshot_qwen3_kv(state: &KvState) -> KvSnapshot {
    let stride = state.arch.n_head_kv * state.arch.n_embd_head_k.max(state.arch.n_embd_head_v);
    let mut words = Vec::new();
    match &state.cache {
        KvCache::F16(cache) => {
            for layer in 0..state.arch.n_layer {
                let start = layer * state.capacity * stride;
                let end = start + state.seq_len * stride;
                words.extend(cache.k[start..end].iter().map(|&value| value as u32));
                words.extend(cache.v[start..end].iter().map(|&value| value as u32));
            }
        }
        KvCache::F32(cache) => {
            for layer in 0..state.arch.n_layer {
                let start = layer * state.capacity * stride;
                let end = start + state.seq_len * stride;
                words.extend(cache.k[start..end].iter().map(|value| value.to_bits()));
                words.extend(cache.v[start..end].iter().map(|value| value.to_bits()));
            }
        }
    }
    KvSnapshot {
        seq_len: state.seq_len,
        words,
    }
}

fn prefill_qwen3_tokens(
    session: &mut Qwen3Session<'_>,
    token_ids: &[u32],
    batch_size: usize,
) -> Result<(), String> {
    let base = session.kv_state().seq_len;
    let positions = (base..base + token_ids.len())
        .map(|position| [position, 0, 0, 0])
        .collect::<Vec<_>>();
    session
        .prefill(
            &Qwen3Input {
                token_ids,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            },
            batch_size,
            true,
        )
        .map(|_| ())
}

fn run_qwen3_fixture(prompt_len: usize, batch_size: usize) -> (Vec<u32>, KvSnapshot, Vec<u32>) {
    let model = deterministic_session_model((prompt_len + 3).max(160));
    let mut session = Qwen3Session::new(&model, prompt_len + 3).unwrap();
    let token_ids = (0..prompt_len)
        .map(|index| (index % 7) as u32)
        .collect::<Vec<_>>();
    let positions = (0..prompt_len)
        .map(|position| [position, 0, 0, 0])
        .collect::<Vec<_>>();
    let generation = session
        .generate(
            Qwen3Input {
                token_ids: &token_ids,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            },
            Qwen3GenerateOptions {
                max_new_tokens: 3,
                temperature: 0.0,
                prefill_batch_size: batch_size,
            },
        )
        .unwrap();
    (
        session
            .last_logits()
            .iter()
            .map(|value| value.to_bits())
            .collect(),
        snapshot_qwen3_kv(session.kv_state()),
        generation.token_ids,
    )
}

fn run_qwen3_prompt_snapshot(prompt_len: usize, batch_size: usize) -> (Vec<u32>, KvSnapshot) {
    let model = deterministic_session_model(prompt_len.max(160));
    let mut session = Qwen3Session::new(&model, prompt_len).unwrap();
    let token_ids = (0..prompt_len)
        .map(|index| (index % 7) as u32)
        .collect::<Vec<_>>();
    prefill_qwen3_tokens(&mut session, &token_ids, batch_size).unwrap();
    (
        session
            .last_logits()
            .iter()
            .map(|value| value.to_bits())
            .collect(),
        snapshot_qwen3_kv(session.kv_state()),
    )
}

#[test]
fn qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries() {
    for len in [1, 2, 3, 63, 64, 65, 127, 128] {
        let prompt = run_qwen3_prompt_snapshot(len, 1);
        let baseline = run_qwen3_fixture(len, 1);
        for batch_size in [2, 3, 63, 64, 65, 127, 128] {
            assert_eq!(
                run_qwen3_prompt_snapshot(len, batch_size),
                prompt,
                "prompt len={len} batch={batch_size}"
            );
            assert_eq!(
                run_qwen3_fixture(len, batch_size),
                baseline,
                "len={len} batch={batch_size}"
            );
        }
    }
}

/// A forward that continues from the start of another prompt's cache is the
/// same computation as a forward of the whole prompt, not merely an equal
/// one: the rows of every chunk are the rows the whole-prompt forward reads.
#[test]
fn qwen3_continues_from_another_prompts_kv_like_a_whole_forward() {
    let model = deterministic_session_model(256);
    // A pattern with no short period, so that copying the wrong rows cannot
    // happen to copy equal ones.
    let token = |index: usize| ((index as u32).wrapping_mul(0x9E37_79B1) >> 29) & 7;
    let first: Vec<u32> = (0..70).map(token).collect();
    let second: Vec<u32> = (0..95)
        .map(|index| token(index) ^ u32::from(index >= 40))
        .collect();
    let logits = |session: &Qwen3Session<'_>| {
        session
            .last_logits()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    for batch_size in [1, 2, 3, 7, 16, 64] {
        // Whole chunks only, which is where a whole-prompt forward starts its
        // own chunks.
        let shared = 40 / batch_size * batch_size;
        let mut whole = Qwen3Session::new(&model, second.len()).unwrap();
        prefill_qwen3_tokens(&mut whole, &second, batch_size).unwrap();

        // Room for the longer prompt: this session continues in place.
        let mut source = Qwen3Session::new(&model, second.len()).unwrap();
        prefill_qwen3_tokens(&mut source, &first, batch_size).unwrap();
        // Another session picks up the shared rows of that cache.
        let mut restored = Qwen3Session::new(&model, second.len() + 5).unwrap();
        restored
            .restore_kv_prefix(source.kv_state(), shared)
            .unwrap();
        assert_eq!(restored.kv_state().seq_len, shared);
        prefill_qwen3_tokens(&mut restored, &second[shared..], batch_size).unwrap();
        // The same session, cut back to the shared rows.
        source.truncate_kv(shared).unwrap();
        prefill_qwen3_tokens(&mut source, &second[shared..], batch_size).unwrap();

        for (name, session) in [("restored", &restored), ("cut back", &source)] {
            assert_eq!(
                logits(session),
                logits(&whole),
                "{name} logits, batch={batch_size}"
            );
            assert_eq!(
                snapshot_qwen3_kv(session.kv_state()),
                snapshot_qwen3_kv(whole.kv_state()),
                "{name} KV, batch={batch_size}"
            );
        }
    }

    // A cache does not lend rows it does not hold, and cutting back never
    // invents them.
    let mut source = Qwen3Session::new(&model, first.len()).unwrap();
    prefill_qwen3_tokens(&mut source, &first, 8).unwrap();
    let held = source.kv_state().seq_len;
    let mut other = Qwen3Session::new(&model, first.len() - 10).unwrap();
    assert!(other
        .restore_kv_prefix(source.kv_state(), held + 1)
        .is_err());
    assert!(other.restore_kv_prefix(source.kv_state(), held).is_err());
    assert_eq!(
        other.kv_state().seq_len,
        0,
        "a refused restore leaves the session as it was"
    );
    source.truncate_kv(held + 10).unwrap();
    assert_eq!(source.kv_state().seq_len, held);
}

#[test]
fn qwen3_four_axis_positions_and_deepstack_match_across_chunks() {
    let mut model = deterministic_session_model(128);
    model.config.rope = Qwen3Rope::Interleaved {
        sections: [4; 4],
        n_dims: 32,
    };
    model.config.n_deepstack_layers = 1;
    let tokens = (0..65).map(|i| (i % 8) as u32).collect::<Vec<_>>();
    let positions = (0..65)
        .map(|i| [i + 2, i * 2 + 3, i * 3 + 5, i * 5 + 7])
        .collect::<Vec<_>>();
    let deepstack = (0..65 * 32)
        .map(|i| (i % 17) as f32 / 64.0)
        .collect::<Vec<_>>();
    let run = |batch| {
        let mut session = Qwen3Session::new(&model, 128).unwrap();
        #[cfg(feature = "vulkan")]
        assert!(
            session.gpu.is_none(),
            "deepstack must be ineligible for the full Vulkan executor"
        );
        session
            .prefill(
                &Qwen3Input {
                    token_ids: &tokens,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: Some(&deepstack),
                },
                batch,
                true,
            )
            .unwrap();
        (
            session
                .last_logits()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            snapshot_qwen3_kv(session.kv_state()),
        )
    };
    assert_eq!(run(64), run(1));
}

#[test]
fn qwen3_capacity_and_scratch_boundaries() {
    let model = deterministic_session_model(128);
    let mut session = Qwen3Session::new(&model, 128).unwrap();
    assert!(prefill_qwen3_tokens(&mut session, &[], 64).is_err());
    prefill_qwen3_tokens(&mut session, &[1; 64], 64).unwrap();
    let bytes = session.scratch_bytes();
    prefill_qwen3_tokens(&mut session, &[1; 64], 64).unwrap();
    assert_eq!(session.kv_state().seq_len, 128);
    assert_eq!(session.scratch_bytes(), bytes);
    let before = snapshot_qwen3_kv(session.kv_state());
    assert!(prefill_qwen3_tokens(&mut session, &[1], 64).is_err());
    assert_eq!(snapshot_qwen3_kv(session.kv_state()), before);
    let mut one = Qwen3Session::new(&model, 128).unwrap();
    prefill_qwen3_tokens(&mut one, &[1; 128], 1).unwrap();
    assert!(one.scratch_bytes() < bytes);
}

#[test]
fn qwen3_oversized_prompt_commits_nothing() {
    let model = deterministic_session_model(4);
    let mut session = Qwen3Session::new(&model, 4).unwrap();
    let before = snapshot_qwen3_kv(session.kv_state());
    assert!(prefill_qwen3_tokens(&mut session, &[1, 2, 3, 4, 5], 64).is_err());
    assert_eq!(snapshot_qwen3_kv(session.kv_state()), before);
}

#[test]
fn qwen3_failed_cpu_chunk_keeps_visible_kv_at_base_position() {
    let model = deterministic_session_model(8);
    let mut session = Qwen3Session::new(&model, 8).unwrap();
    prefill_qwen3_tokens(&mut session, &[1, 2], 4).unwrap();
    let before = snapshot_qwen3_kv(session.kv_state());
    session.fail_cpu_prefill_after_layer_for_test(0);
    assert!(prefill_qwen3_tokens(&mut session, &[3, 4, 5], 4).is_err());
    assert_eq!(snapshot_qwen3_kv(session.kv_state()), before);
}

#[test]
fn qwen3_nonfinite_tentative_kv_never_commits() {
    let mut model = deterministic_session_model(16);
    let mut bad_key = Weight::from_quantized(QuantizedTensor::F32 {
        data: vec![f32::NAN; 32 * 32],
        n_in: 32,
        n_out: 32,
    });
    model.layers[0].wk = bad_key;
    let mut session = Qwen3Session::new(&model, 8).unwrap();
    let before = snapshot_qwen3_kv(session.kv_state());
    assert!(prefill_qwen3_tokens(&mut session, &[1, 2], 2).is_err());
    assert_eq!(snapshot_qwen3_kv(session.kv_state()), before);
}

#[cfg(feature = "parity-trace")]
#[test]
#[ignore = "run in a child process to isolate trace environment variables"]
fn qwen3_trace_two_tokens_child() {
    let batch_size = std::env::var("RMI_TEST_TRACE_BATCH_SIZE")
        .unwrap()
        .parse()
        .unwrap();
    let model = deterministic_session_model(2);
    let mut session = Qwen3Session::new(&model, 2).unwrap();
    let singleton_scratch = session.scratch_bytes();
    prefill_qwen3_tokens(&mut session, &[1, 2], batch_size).unwrap();
    if batch_size > 1 {
        assert!(
            session.scratch_bytes() > singleton_scratch,
            "trace must retain the requested multi-row scratch"
        );
    }
}

#[cfg(feature = "parity-trace")]
#[test]
fn qwen3_trace_keeps_token_major_checkpoints_for_every_prompt_row() {
    use std::process::Command;

    let expected_row = [
        "model.input_embed",
        "attn_norm-0",
        "Qcur_raw-0",
        "Kcur_raw-0",
        "Qcur_normed-0",
        "Kcur_normed-0",
        "Qcur-0",
        "Kcur-0",
        "kqv_out-0",
        "attn_proj-0",
        "ffn_out-0",
        "result_norm",
        "result_output",
    ];
    let mut baseline = None;
    for batch_size in [1, 64] {
        let trace = std::env::temp_dir().join(format!(
            "rmi-qwen3-prefill-trace-{}-{batch_size}.jsonl",
            std::process::id()
        ));
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "models::qwen3::trunk::tests::qwen3_trace_two_tokens_child",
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
        let records = std::fs::read_to_string(&trace).unwrap();
        let values = records
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        let names = values
            .iter()
            .map(|value| value["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(names, expected_row.repeat(2), "batch={batch_size}");
        let snapshot = values
            .iter()
            .map(|record| {
                (
                    record["name"].clone(),
                    record["layer"].clone(),
                    record["shape"].clone(),
                    std::fs::read(record["binary_path"].as_str().unwrap()).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        if let Some(expected) = &baseline {
            assert_eq!(&snapshot, expected, "batch={batch_size}");
        } else {
            baseline = Some(snapshot);
        }
        for record in values {
            std::fs::remove_file(record["binary_path"].as_str().unwrap()).unwrap();
        }
        std::fs::remove_file(trace).unwrap();
    }
}

#[test]
fn raw_hidden_sequence_preserves_normalization_and_compute_policy() {
    use crate::compute::ComputePolicy;
    use crate::core::scratchpad::{KvFormat, KvLifecycle};
    let model = deterministic_session_model(8);
    let tokens = [1, 2, 1];
    let positions = super::positions::qwen_text_positions(tokens.len());
    let input = || Qwen3Input {
        token_ids: &tokens,
        positions: &positions,
        embeddings: None,
        deepstack_embeddings: None,
    };
    let session = || {
        Qwen3Session::new_with_compute(
            &model,
            8,
            KvFormat::F32,
            KvLifecycle::Ephemeral,
            ComputePolicy::Cpu,
        )
        .unwrap()
    };
    let mut raw_session = session();
    let raw = raw_session.forward_hidden_sequence_raw(input()).unwrap();
    let mut normalized_session = session();
    let normalized = normalized_session.forward_hidden_sequence(input()).unwrap();
    assert_eq!(raw_session.kv_state().seq_len, tokens.len());
    assert_eq!(normalized_session.kv_state().seq_len, tokens.len());
    let mut cpu_only = session();
    assert!(cpu_only
        .forward_hidden_sequence_raw_with_linear_offload(input(), ComputePolicy::Auto)
        .is_err());
    assert_eq!(cpu_only.kv_state().seq_len, 0);
    assert!(raw
        .iter()
        .zip(&normalized)
        .any(|(a, b)| a.to_bits() != b.to_bits()));
    let width = model.config.n_embd;
    let mut expected = vec![0.0; normalized.len()];
    for (source, destination) in raw
        .chunks_exact(width)
        .zip(expected.chunks_exact_mut(width))
    {
        crate::ops::rms_norm(source, &model.output_norm, destination, model.config.eps);
    }
    assert_eq!(
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        normalized.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    for raw in [false, true] {
        let mut forced = session();
        // Check the shared API guard without initializing a physical device.
        forced.compute_policy = ComputePolicy::Vulkan;
        let result = if raw {
            forced.forward_hidden_sequence_raw(input())
        } else {
            forced.forward_hidden_sequence(input())
        };
        assert!(result.unwrap_err().contains("Vulkan"));
        assert_eq!(forced.kv_state().seq_len, 0);
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a hardware Vulkan device"]
fn raw_hidden_projection_offload_preserves_f32_kv_and_all_rows() {
    use crate::{
        compute::ComputePolicy,
        core::scratchpad::{KvFormat, KvLifecycle},
    };
    let model = deterministic_session_model(8);
    let tokens = [1, 2, 1];
    let positions = super::positions::qwen_text_positions(tokens.len());
    let input = || Qwen3Input {
        token_ids: &tokens,
        positions: &positions,
        embeddings: None,
        deepstack_embeddings: None,
    };
    let mut cpu = Qwen3Session::new_with_compute(
        &model,
        8,
        KvFormat::F32,
        KvLifecycle::Ephemeral,
        ComputePolicy::Cpu,
    )
    .unwrap();
    let expected = cpu.forward_hidden_sequence_raw(input()).unwrap();
    let mut gpu = Qwen3Session::new_with_compute(
        &model,
        8,
        KvFormat::F32,
        KvLifecycle::Ephemeral,
        ComputePolicy::Auto,
    )
    .unwrap();
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    let before = context.submission_count();
    let actual = gpu
        .forward_hidden_sequence_raw_with_linear_offload(input(), ComputePolicy::Vulkan)
        .unwrap();
    assert!(context.submission_count() > before);
    assert_eq!(actual.len(), tokens.len() * model.config.n_embd);
    assert!(actual
        .iter()
        .zip(&expected)
        .all(|(a, b)| (a - b).abs() <= 1e-5));
    assert_eq!(gpu.kv_state().seq_len, tokens.len());
    assert!(matches!(gpu.kv_state().cache, KvCache::F32(_)));
    assert!(gpu.hidden_linear.is_none());
}

#[test]
fn raw_hidden_projection_offload_auto_falls_back_without_vulkan() {
    use crate::{
        compute::ComputePolicy,
        core::scratchpad::{KvFormat, KvLifecycle},
    };
    // Disable device use without depending on the machine's installed Vulkan driver.
    let _cpu_scope = ComputePolicy::Cpu.enter_legacy_scope();
    let model = deterministic_session_model(8);
    let tokens = [1, 2, 1];
    let positions = super::positions::qwen_text_positions(tokens.len());
    let input = || Qwen3Input {
        token_ids: &tokens,
        positions: &positions,
        embeddings: None,
        deepstack_embeddings: None,
    };
    let session = |policy| {
        Qwen3Session::new_with_compute(&model, 8, KvFormat::F32, KvLifecycle::Ephemeral, policy)
            .unwrap()
    };
    let mut cpu = session(ComputePolicy::Cpu);
    let expected = cpu.forward_hidden_sequence_raw(input()).unwrap();
    let mut auto = session(ComputePolicy::Auto);
    let actual = auto
        .forward_hidden_sequence_raw_with_linear_offload(input(), ComputePolicy::Auto)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(auto.kv_state().seq_len, tokens.len());
    assert!(matches!(auto.kv_state().cache, KvCache::F32(_)));
    assert!(auto.hidden_linear.is_none());
    let mut forced = session(ComputePolicy::Auto);
    assert!(forced
        .forward_hidden_sequence_raw_with_linear_offload(input(), ComputePolicy::Vulkan)
        .is_err());
    assert_eq!(forced.kv_state().seq_len, 0);
    assert!(forced.hidden_linear.is_none());
}

#[test]
fn hidden_sequence_preserves_every_f32_kv_row() {
    use crate::core::scratchpad::{KvFormat, KvLifecycle};
    let model = deterministic_session_model(8);
    let tokens = [1, 2, 1];
    let positions = super::positions::qwen_text_positions(tokens.len());
    let mut batched =
        Qwen3Session::new_with_kv_state(&model, 8, KvFormat::F32, KvLifecycle::Ephemeral).unwrap();
    let actual = batched
        .forward_hidden_sequence(Qwen3Input {
            token_ids: &tokens,
            positions: &positions,
            embeddings: None,
            deepstack_embeddings: None,
        })
        .unwrap();
    let mut sequential =
        Qwen3Session::new_with_kv_state(&model, 8, KvFormat::F32, KvLifecycle::Ephemeral).unwrap();
    let mut expected = Vec::new();
    for i in 0..tokens.len() {
        expected.extend(
            sequential
                .forward_last_hidden(
                    Qwen3Input {
                        token_ids: &tokens[i..i + 1],
                        positions: &positions[i..i + 1],
                        embeddings: None,
                        deepstack_embeddings: None,
                    },
                    1,
                )
                .unwrap(),
        );
    }
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(batched
        .forward_hidden_sequence(Qwen3Input {
            token_ids: &tokens,
            positions: &positions,
            embeddings: None,
            deepstack_embeddings: None
        })
        .is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires hardware Vulkan; run with RUST_GPU_MIN_OUTPUTS=0"]
fn projection_session_preserves_qkv_bias_and_f32_kv_across_decode() {
    use crate::compute::ComputePolicy;
    assert_eq!(crate::ops::kernel::vulkan::min_gpu_matmul_outputs(), 0);
    let context = ComputePolicy::Vulkan.context().unwrap().unwrap();
    let mut model = deterministic_session_model(16);
    model.config.architecture = "qwen2".into();
    model.config.has_qkv_bias = true;
    let layer = &mut model.layers[0];
    layer.q_bias = Some(vec![0.01; 32]);
    layer.k_bias = Some(vec![-0.02; 32]);
    layer.v_bias = Some(vec![0.03; 32]);
    let mut cpu = Qwen3Session::new_with_projection_compute(
        &model,
        16,
        KvFormat::F32,
        crate::KvLifecycle::Ephemeral,
        ComputePolicy::Cpu,
    )
    .unwrap();
    for policy in [ComputePolicy::Auto, ComputePolicy::Vulkan] {
        cpu.reset_kv();
        let mut gpu = Qwen3Session::new_with_projection_compute(
            &model,
            16,
            KvFormat::F32,
            crate::KvLifecycle::Ephemeral,
            policy,
        )
        .unwrap();
        for ids in [&[0, 1, 2][..], &[3][..], &[4][..]] {
            let base = cpu.kv_state().seq_len;
            let positions: Vec<_> = (base..base + ids.len()).map(|p| [p, p, p, 0]).collect();
            let input = || Qwen3Input {
                token_ids: ids,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            };
            let expected = cpu.forward_logits(input(), 2).unwrap().0;
            let before = context.submission_count();
            let actual = gpu.forward_logits(input(), 2).unwrap().0;
            assert!(context.submission_count() > before);
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-5));
            assert!(matches!(gpu.kv_state().cache, KvCache::F32(_)));
            assert_eq!(gpu.kv_state().seq_len, cpu.kv_state().seq_len);
        }
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires hardware Vulkan"]
fn weight_only_prefill_growth_keeps_vulkan_projections() {
    use crate::compute::ComputePolicy;
    let mut model = deterministic_session_model(64);
    model.source = Arc::new(MapTensorSource {
        metadata: HashMap::from([(
            "qwen3vl.weight_only_projections".into(),
            MetaValue::Bool(true),
        )]),
        tensors: HashMap::new(),
    });
    let mut session = Qwen3Session::new_with_projection_compute(
        &model,
        64,
        KvFormat::F32,
        crate::KvLifecycle::Ephemeral,
        ComputePolicy::Vulkan,
    )
    .unwrap();
    assert_eq!(session.hidden_linear.as_ref().unwrap().max_rows(), 32);
    session
        .forward_logits(
            Qwen3Input {
                token_ids: &[0; 33],
                positions: &(0..33).map(|p| [p, p, p, 0]).collect::<Vec<_>>(),
                embeddings: None,
                deepstack_embeddings: None,
            },
            33,
        )
        .unwrap();
    let linear = session.hidden_linear.as_ref().unwrap();
    assert_eq!(linear.max_rows(), 33);
    assert!(linear.uses_vulkan());
}
