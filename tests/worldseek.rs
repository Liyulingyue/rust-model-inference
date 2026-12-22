//! Integration tests for `WorldSeek-AI/WorldSeek-Embedding-Mini` — the
//! llama.cpp-native `gemma-embedding2` text GGUF + `clip` mmproj
//! (`projector_type = gemma4v`) flavor of the EmbeddingGemma-2 family.
//!
//! Run with:
//!   RMI_WORLDSEEK=/path/to/WorldSeek-Embedding-Mini-mixed34.gguf \
//!   RMI_WORLDSEEK_MMPROJ=/path/to/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
//!   cargo test --profile release-fast --test worldseek
//!
//! This pins the llama.cpp GGUF metadata contract + tensor inventory and the
//! tokenizer contract against the llama.cpp oracle (see
//! tools/oracle/worldseek/README.md for the real-weight commands).

use rust_model_inference::GGUFLoader;
use rust_model_inference::TensorInfo;

fn text_loader() -> Option<GGUFLoader> {
    let path = std::env::var_os("RMI_WORLDSEEK")?;
    Some(GGUFLoader::from_file(path).expect("load WorldSeek text GGUF"))
}

fn mmproj_loader() -> Option<GGUFLoader> {
    let path = std::env::var_os("RMI_WORLDSEEK_MMPROJ")?;
    Some(GGUFLoader::from_file(path).expect("load WorldSeek mmproj GGUF"))
}

fn pick(loader: &GGUFLoader, key: &str) -> usize {
    loader
        .metadata(key)
        .and_then(|v| v.to_u64())
        .map(|v| v as usize)
        .unwrap_or(0)
}

fn pick_str<'a>(loader: &'a GGUFLoader, key: &str) -> Option<&'a str> {
    loader.metadata(key).and_then(|v| match v {
        rust_model_inference::core::tensor::MetaValue::String(s) => Some(s.as_str()),
        _ => None,
    })
}

fn shape<'a>(loader: &'a GGUFLoader, name: &str) -> Option<&'a TensorInfo> {
    loader.tensor_info(name)
}

#[test]
fn arch_is_gemma_embedding2() {
    let Some(loader) = text_loader() else { return };
    assert_eq!(
        pick_str(&loader, "general.architecture"),
        Some("gemma-embedding2")
    );
}

#[test]
fn mmproj_is_clip_gemma4v() {
    let Some(loader) = mmproj_loader() else {
        return;
    };
    assert_eq!(pick_str(&loader, "general.architecture"), Some("clip"));
    assert_eq!(
        pick_str(&loader, "clip.vision.projector_type"),
        Some("gemma4v")
    );
    assert_eq!(pick(&loader, "clip.vision.block_count"), 16);
    assert_eq!(pick(&loader, "clip.vision.embedding_length"), 768);
    assert_eq!(pick(&loader, "clip.vision.attention.head_count"), 12);
    assert_eq!(pick(&loader, "clip.vision.patch_size"), 16);
    assert_eq!(pick(&loader, "clip.vision.projection_dim"), 512);
}

#[test]
fn tokenizer_uses_gemma4_bpe_with_bos_and_eos() {
    let Some(loader) = text_loader() else { return };
    assert_eq!(pick_str(&loader, "tokenizer.ggml.model"), Some("gemma4"));
    assert_eq!(
        loader
            .metadata("tokenizer.ggml.add_bos_token")
            .and_then(|value| match value {
                rust_model_inference::core::tensor::MetaValue::Bool(value) => Some(*value),
                _ => None,
            }),
        Some(true)
    );
    assert_eq!(
        loader
            .metadata("tokenizer.ggml.add_eos_token")
            .and_then(|value| match value {
                rust_model_inference::core::tensor::MetaValue::Bool(value) => Some(*value),
                _ => None,
            }),
        Some(true)
    );
}

#[test]
fn text_config_parses_the_llama_cpp_contract() {
    let Some(loader) = text_loader() else { return };
    let config =
        rust_model_inference::models::embeddinggemma2::EmbeddingGemmaTextConfig::from_metadata(
            &loader,
        )
        .expect("parse gemma-embedding2 metadata");
    assert_eq!(config.n_embd, 512);
    assert_eq!(config.n_layer, 24);
    assert_eq!(config.n_head, 4);
    assert_eq!(config.n_ff, 2048);
    assert_eq!(config.n_vocab, 262_144);
    assert_eq!(config.embedding_dim, 768);
    assert_eq!(config.sliding_window, 1024);
    assert_eq!(config.n_ctx, 262_144);
    assert_eq!(config.kv_heads.len(), 24);
    assert_eq!(config.head_dims.len(), 24);
    // Full-attention layers (5/11/17/23) use head_dim 512 and 1 KV head;
    // sliding layers use 256 and 2 KV heads.
    for (i, (head_dim, kv)) in config.head_dims.iter().zip(&config.kv_heads).enumerate() {
        if [5, 11, 17, 23].contains(&i) {
            assert_eq!(*head_dim, 512, "layer {i}");
            assert_eq!(*kv, 1, "layer {i}");
        } else {
            assert_eq!(*head_dim, 256, "layer {i}");
            assert_eq!(*kv, 2, "layer {i}");
        }
    }
    assert_eq!(
        config.flavor,
        rust_model_inference::models::embeddinggemma2::text::TextGgufFlavor::LlamaCpp
    );
}

#[test]
fn text_backbone_tensor_inventory() {
    let Some(loader) = text_loader() else { return };
    use rust_model_inference::core::tensor::GGMLType;
    let tok = shape(&loader, "token_embd.weight").expect("token_embd.weight");
    assert_eq!(tok.dims, [512, 262_144]);
    assert!(matches!(tok.ggml_type, GGMLType::Q3K));
    let out = shape(&loader, "output.weight").expect("output.weight");
    assert_eq!(out.dims, [512, 768]);
    assert!(matches!(out.ggml_type, GGMLType::F16));
    let plm = shape(&loader, "per_layer_model_proj.weight").expect("per_layer_model_proj");
    assert_eq!(plm.dims, [512, 12_288]);
    for i in 0..24 {
        let q = shape(&loader, &format!("blk.{i}.attn_q.weight")).expect("attn_q.weight");
        // Full-attention layers have head_dim 512 x 4 heads; sliding have 256 x 4.
        let expected_q = if [5, 11, 17, 23].contains(&i) {
            [512, 2048]
        } else {
            [512, 1024]
        };
        assert_eq!(q.dims, expected_q, "layer {i} attn_q");
        let gate = shape(&loader, &format!("blk.{i}.ffn_gate.weight")).expect("ffn_gate.weight");
        assert_eq!(gate.dims, [512, 2048], "layer {i} ffn_gate");
        let inp = shape(&loader, &format!("blk.{i}.inp_gate.weight")).expect("inp_gate.weight");
        assert_eq!(inp.dims, [512, 512], "layer {i} inp_gate");
    }
}

#[test]
fn tokenizer_contract_matches_the_llama_cpp_oracle() {
    let Some(loader) = text_loader() else { return };
    use rust_model_inference::core::tokenizer::{BPETokenizer, EncodeOptions};
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| loader.metadata(key).cloned())
        .expect("build tokenizer");
    let cases: &[(&str, &[u32])] = &[
        (
            "Hello, 世界! 123",
            &[
                2, 9259, 236764, 84679, 236888, 236743, 236770, 236778, 236800, 1,
            ],
        ),
        ("The quick brown fox", &[2, 818, 3823, 8864, 37423, 1]),
        (
            "task: search result | query: a cat lying on a keyboard",
            &[
                2, 8071, 236787, 3927, 1354, 1109, 7609, 236787, 496, 5866, 17164, 580, 496, 15422,
                1,
            ],
        ),
    ];
    for (text, expected) in cases {
        let ids = tokenizer.encode(
            text,
            EncodeOptions {
                add_special: true,
                parse_special: true,
            },
        );
        assert_eq!(&ids, expected, "tokens for {text:?}");
    }
}

#[test]
fn media_placeholder_literals_are_single_special_tokens() {
    let Some(loader) = text_loader() else { return };
    use rust_model_inference::core::tokenizer::{BPETokenizer, EncodeOptions};
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| loader.metadata(key).cloned())
        .expect("build tokenizer");
    assert_eq!(tokenizer.token_id("<|image>"), Some(255_999));
    assert_eq!(tokenizer.token_id("<image|>"), Some(258_882));
    assert_eq!(tokenizer.token_id("<|image|>"), Some(258_880));
    for literal in ["<|image>", "<image|>", "<|image|>"] {
        let ids = tokenizer.encode(
            literal,
            EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        // Gemma4 pre always forces a BOS; the literal must be a single token
        // after it.
        assert_eq!(ids.len(), 2, "literal {literal:?}");
    }
}

#[test]
fn mmproj_tensor_inventory() {
    let Some(loader) = mmproj_loader() else {
        return;
    };
    use rust_model_inference::core::tensor::GGMLType;
    let patch = shape(&loader, "v.patch_embd.weight").expect("v.patch_embd.weight");
    assert_eq!(patch.dims, [16, 16, 3, 768]);
    assert!(matches!(patch.ggml_type, GGMLType::F16));
    let pos = shape(&loader, "v.position_embd.weight").expect("v.position_embd.weight");
    assert_eq!(pos.dims, [768, 10_240, 2]);
    let proj = shape(&loader, "mm.input_projection.weight").expect("mm.input_projection.weight");
    assert_eq!(proj.dims, [768, 512]);
    for i in 0..16 {
        let q = shape(&loader, &format!("v.blk.{i}.attn_q.weight")).expect("attn_q.weight");
        assert_eq!(q.dims, [768, 768], "layer {i} attn_q");
        let down = shape(&loader, &format!("v.blk.{i}.ffn_down.weight")).expect("ffn_down.weight");
        assert_eq!(down.dims, [3072, 768], "layer {i} ffn_down");
    }
}
