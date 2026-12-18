use rust_model_inference::core::loader::model_config_from_source;
use rust_model_inference::core::tensor::{MetaValue, MetaValueType, TensorInfo, TensorSource};
use rust_model_inference::core::tokenizer::{EncodeOptions, SPMTokenizer};
use std::collections::HashMap;

#[derive(Default)]
struct MapTensorSource {
    metadata: HashMap<String, MetaValue>,
}
impl TensorSource for MapTensorSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }
    fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
        None
    }
    fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
        None
    }
}
#[test]
fn nanbeige_uses_explicit_head_dimension() {
    let mut source = MapTensorSource::default();
    source.metadata.insert(
        "general.architecture".into(),
        MetaValue::String("nanbeige".into()),
    );
    for (key, value) in [
        ("embedding_length", 3072),
        ("block_count", 22),
        ("attention.head_count", 48),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("feed_forward_length", 10752),
        ("context_length", 262144),
        ("vocab_size", 166144),
    ] {
        source
            .metadata
            .insert(format!("nanbeige.{key}"), MetaValue::Uint32(value));
    }
    source.metadata.insert(
        "nanbeige.attention.layer_norm_rms_epsilon".into(),
        MetaValue::Float32(1e-5),
    );
    assert_eq!(model_config_from_source(&source).unwrap().n_embd_head, 128);
    source
        .metadata
        .insert("nanbeige.attention.key_length".into(), MetaValue::Uint32(0));
    assert!(model_config_from_source(&source).is_err());
}

#[test]
fn spm_merges_highest_score_then_leftmost_pair() {
    let metadata = HashMap::from([
        ("tokenizer.ggml.model", MetaValue::String("llama".into())),
        ("tokenizer.ggml.add_space_prefix", MetaValue::Bool(false)),
        ("tokenizer.ggml.add_bos_token", MetaValue::Bool(false)),
        (
            "tokenizer.ggml.tokens",
            MetaValue::Array(
                MetaValueType::String,
                ["<unk>", "<s>", "</s>", "a", "b", "c", "ab", "bc"]
                    .map(|s| MetaValue::String(s.into()))
                    .to_vec(),
            ),
        ),
        (
            "tokenizer.ggml.scores",
            MetaValue::Array(
                MetaValueType::Float32,
                [-1000., -1000., -1000., 0., 0., 0., 10., 1.]
                    .map(MetaValue::Float32)
                    .to_vec(),
            ),
        ),
    ]);
    let tokenizer = SPMTokenizer::from_gguf_metadata(|k| metadata.get(k).cloned()).unwrap();
    let options = EncodeOptions {
        add_special: false,
        parse_special: false,
    };
    assert_eq!(tokenizer.encode("abc", options), [6, 5]);
    let mut equal = metadata;
    if let MetaValue::Array(_, scores) = equal.get_mut("tokenizer.ggml.scores").unwrap() {
        scores[7] = MetaValue::Float32(10.);
    }
    let tokenizer = SPMTokenizer::from_gguf_metadata(|k| equal.get(k).cloned()).unwrap();
    assert_eq!(tokenizer.encode("abc", options), [6, 5]);
}

/// The declared error bound for the chunked-vs-per-token comparison in a
/// SIMD build.
///
/// In scalar mode (`RMI_SCALAR=1`) the two paths are bit-identical: both
/// compute the SwiGLU with libm's `expf`, and the loop's KV slots are the
/// same on both sides. That is the bit-exact check.
///
/// In a SIMD build they are not bit-identical, and that is by design rather
/// than by bug: the per-token path applies the approximate exponential
/// (`exp_approx_avx2` / `exp_approx_neon`), while the chunked prefill path
/// applies the exact one (libm `expf`). The dense path encodes the same
/// split as `approximate_silu: rows == 1`
/// (`src/models/llama/trunk/dense.rs`), so this is the repository's
/// convention for "the decode step and the prefill step differ in the last
/// bits" and not something specific to Nanbeige.
///
/// The difference is about one ULP per activation, and the 44 logical layers
/// amplify it. Measured on this host (x86-64 / AVX2+FMA, Nanbeige4.3-3B
/// Q8_0, the five tokens below): relative L2 1.63e-2 with an F32 KV cache
/// and 1.38e-2 with an F16 KV cache.
///
/// The bound is a regression alarm for the loop itself -- 44 logical layers
/// over 22 physical ones, each with its own KV slot. A wrong loop mapping
/// (weights shared across the wrong layer, or two loops sharing a KV slot)
/// moves the logits by orders of magnitude more than this.
const CHUNKED_VS_PER_TOKEN_RELATIVE_L2: f64 = 5e-2;

/// Relative L2 distance between two logit vectors.
fn relative_l2(actual: &[f32], expected: &[f32]) -> f64 {
    let mut difference = 0.0f64;
    let mut norm = 0.0f64;
    for (&actual, &expected) in actual.iter().zip(expected.iter()) {
        difference += ((actual as f64) - (expected as f64)).powi(2);
        norm += (expected as f64).powi(2);
    }
    (difference / norm).sqrt()
}

#[test]
#[ignore = "requires RMI_NANBEIGE_MODEL"]
fn nanbeige_has_shared_weights_and_independent_loop_kv() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::models::llama::trunk::LlamaSession;
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    for kv_format in [KvFormat::F32, KvFormat::F16] {
        let mut session = LlamaSession::from_source(&loader, 1, kv_format, 32).unwrap();
        assert_eq!(session.config.n_layer, 44);
        assert_eq!(session.weights.layers.len(), 22);
        let tokens = [166100, 52338, 152372, 1716, 152956];
        let expected = session.forward_logits_per_token(&tokens).unwrap();
        let mut batched =
            LlamaSession::from_source_with_max_rows(&loader, 4, kv_format, 32, 2).unwrap();
        let actual = batched.forward_logits_chunked(&tokens, 2).unwrap();
        assert_eq!(actual.len(), expected.len());
        if rust_model_inference::ops::scalar_mode() {
            for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{kv_format:?} logit {index}"
                );
            }
        } else {
            let distance = relative_l2(&actual, &expected);
            assert!(
                distance <= CHUNKED_VS_PER_TOKEN_RELATIVE_L2,
                "{kv_format:?} chunked-vs-per-token relative L2 {distance:.3e} exceeds \
                 {CHUNKED_VS_PER_TOKEN_RELATIVE_L2:.1e}"
            );
        }
        match &session.kv_cache {
            rust_model_inference::core::scratchpad::KvCache::F32(cache) => {
                let stride = 32 * 1024;
                assert_ne!(&cache.k[..2048], &cache.k[22 * stride..22 * stride + 2048]);
            }
            rust_model_inference::core::scratchpad::KvCache::F16(cache) => {
                let stride = 32 * 1024;
                assert_ne!(&cache.k[..2048], &cache.k[22 * stride..22 * stride + 2048]);
            }
        }
    }
}

#[test]
#[ignore = "requires RMI_NANBEIGE_MODEL"]
fn nanbeige_tokenizer_matches_pinned_oracle() {
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    let tokenizer = SPMTokenizer::from_gguf_metadata(|k| loader.metadata(k).cloned()).unwrap();
    // llama.cpp b96806d96061049a5b574269b049bf6241d63d46, add_special/parse_special=true.
    for (text, ids) in [
        ("", vec![166100]),
        ("Hello", vec![166100, 23877]),
        ("你好，世界！", vec![166100, 52338, 152372, 1716, 152956]),
        ("a  b\t\nc", vec![166100, 261, 259, 152364, 12, 13, 152355]),
        (
            "é e\u{301} 日本語 😀",
            vec![166100, 5354, 90391, 35632, 156612, 152343, 158621],
        ),
        (
            "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n",
            vec![
                166100, 166100, 2028, 13, 22779, 166101, 152343, 13, 166100, 13886, 13, 166103,
                152343, 13,
            ],
        ),
    ] {
        assert_eq!(
            tokenizer.encode(
                text,
                EncodeOptions {
                    add_special: true,
                    parse_special: true
                }
            ),
            ids,
            "{text:?}"
        );
    }
    assert_eq!(tokenizer.bos_id(), Some(166100));
    assert_eq!(tokenizer.eos_id(), Some(166101));
}

struct ChangedSource<'a> {
    inner: &'a rust_model_inference::GGUFLoader,
    key: &'a str,
    value: MetaValue,
    tensor: Option<TensorInfo>,
}
impl TensorSource for ChangedSource<'_> {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        if key == self.key {
            Some(&self.value)
        } else {
            self.inner.metadata(key)
        }
    }
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor
            .as_ref()
            .filter(|t| t.name == name)
            .or_else(|| self.inner.tensor_info(name))
    }
    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.inner.tensor_slice(name)
    }
}

#[test]
#[ignore = "requires RMI_NANBEIGE_MODEL"]
fn nanbeige_rejects_invalid_metadata_and_projection_shape() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::models::llama::trunk::LlamaSession;
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    for (key, value) in [
        ("nanbeige.num_loops", MetaValue::Uint32(0)),
        ("nanbeige.num_loops", MetaValue::Uint32(u32::MAX)),
        ("nanbeige.skip_loop_final_norm", MetaValue::Uint32(0)),
        ("nanbeige.attention.value_length", MetaValue::Uint32(64)),
    ] {
        let source = ChangedSource {
            inner: &loader,
            key,
            value,
            tensor: None,
        };
        assert!(
            LlamaSession::from_source(&source, 1, KvFormat::F32, 32).is_err(),
            "{key}"
        );
    }
    let mut tensor = loader.tensor_info("blk.0.attn_q.weight").unwrap().clone();
    tensor.dims[1] = 3072;
    let source = ChangedSource {
        inner: &loader,
        key: "",
        value: MetaValue::Bool(false),
        tensor: Some(tensor),
    };
    let error = LlamaSession::from_source(&source, 1, KvFormat::F32, 32)
        .err()
        .unwrap();
    assert!(error.contains("blk.0.attn_q.weight shape"), "{error}");
}

/// Read a parity-trace manifest: one JSON record per line, each naming the
/// binary file that holds its F32 values.
#[cfg(feature = "parity-trace")]
fn read_manifest(path: &std::path::Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

/// Read one trace record's F32 values.
#[cfg(feature = "parity-trace")]
fn read_blob(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Relative L2 between two trace records, and how many elements differ at all.
#[cfg(feature = "parity-trace")]
fn record_gap(left: &serde_json::Value, right: &serde_json::Value) -> (f64, usize, usize) {
    let a = read_blob(left["binary_path"].as_str().unwrap());
    let b = read_blob(right["binary_path"].as_str().unwrap());
    assert_eq!(a.len(), b.len(), "trace record length");
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    let mut differing = 0usize;
    for (u, v) in a.iter().zip(&b) {
        diff += ((u - v) as f64) * ((u - v) as f64);
        norm += (*v as f64) * (*v as f64);
        if u.to_bits() != v.to_bits() {
            differing += 1;
        }
    }
    let relative = if norm > 0.0 {
        (diff / norm).sqrt()
    } else {
        0.0
    };
    (relative, differing, a.len())
}

#[test]
#[cfg(feature = "parity-trace")]
#[ignore = "requires RMI_NANBEIGE_MODEL, RMI_NANBEIGE_ORACLE_TRACE with matching CPU/KV mode"]
fn nanbeige_matches_oracle_bit_for_bit() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::core::tokenizer::load_tokenizer;
    // The F32 KV path is the one that can be bit-exact.  The F16 KV path
    // cannot, on any architecture: upstream rounds the attention activations
    // to F16 (ggml's F16 `vec_dot_type` forces `from_float` on the F32
    // src1) while this repository keeps them in F32 end to end.  That gap has
    // its own test below -- see `nanbeige_f16_kv_matches_the_oracle_within_the_declared_tolerance`.
    assert!(
        std::env::var_os("RMI_NANBEIGE_F16").is_none(),
        "the F16 KV path is not bit-exact; point this test at an F32 oracle trace"
    );
    let kv_format = KvFormat::F32;
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    let oracle_path = std::env::var("RMI_NANBEIGE_ORACLE_TRACE").unwrap();
    let read = read_manifest;
    let oracle = read(std::path::Path::new(&oracle_path));
    let prompt = std::env::var("RMI_NANBEIGE_PROMPT").unwrap_or_else(|_| "Hello".into());
    let tokenizer = load_tokenizer(|k| loader.metadata(k).cloned()).unwrap();
    let tokens = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    assert_eq!(
        serde_json::json!(tokens),
        oracle[0]["token_ids"],
        "tokenizer IDs"
    );
    let max_tokens = oracle.last().unwrap()["token_ids"]
        .as_array()
        .unwrap()
        .len();
    let trace = std::env::temp_dir().join(format!("nanbeige-rust-{}.jsonl", std::process::id()));
    std::env::set_var("RMI_PARITY_TRACE", &trace);
    rust_model_inference::models::llama::run_inference_tokens(
        &loader, tokens, max_tokens, 0.0, 1, false, false, kv_format, 512, 1.0,
    )
    .unwrap();
    let rust = read(&trace);
    assert_eq!(
        rust.len(),
        oracle.len(),
        "trace count; retained {}",
        trace.display()
    );
    for (index, (actual, expected)) in rust.iter().zip(&oracle).enumerate() {
        if actual.get("token_ids").is_some() {
            assert_eq!(actual["name"], expected["name"]);
            assert_eq!(actual["token_ids"], expected["token_ids"]);
            continue;
        }
        for key in [
            "name",
            "layer",
            "step",
            "shape",
            "len",
            "occurrence",
            "token_ids",
        ] {
            assert_eq!(
                actual[key],
                expected[key],
                "record {index}, field {key}; retained {}",
                trace.display()
            );
        }
        if let Some(path) = actual["binary_path"].as_str() {
            let got = std::fs::read(path).unwrap();
            let want = std::fs::read(expected["binary_path"].as_str().unwrap()).unwrap();
            assert_eq!(got.len(), want.len());
            for (lane, (a, b)) in got.chunks_exact(4).zip(want.chunks_exact(4)).enumerate() {
                assert_eq!(a, b, "first divergence: record={index} name={} layer={} step={} lane={lane}; retained {}", actual["name"], actual["layer"], actual["step"], trace.display());
            }
        }
    }
    for record in &rust {
        if let Some(path) = record["binary_path"].as_str() {
            std::fs::remove_file(path).unwrap();
        }
    }
    let mut session = rust_model_inference::models::llama::trunk::LlamaSession::from_source(
        &loader, 1, kv_format, 512,
    )
    .unwrap();
    let mut token = None;
    for record in &oracle {
        if record["name"] == "input_token" {
            token = Some(record["token_ids"][0].as_u64().unwrap() as u32);
        }
        if record["name"] == "result_output" {
            let actual = session
                .forward_logits_per_token(&[token.take().unwrap()])
                .unwrap();
            let expected = std::fs::read(record["binary_path"].as_str().unwrap()).unwrap();
            for (lane, (got, want)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    u32::from_le_bytes(want.try_into().unwrap()),
                    "session logits step={} lane={lane}",
                    record["step"]
                );
            }
        }
    }
    std::fs::remove_file(trace).unwrap();
}

/// How far the F16 KV path may sit from upstream's F16 KV path.
///
/// Measured 2026-12-18 on Nanbeige4.3-3B Q8_0, F16 KV, prompt "Hello", two
/// greedy steps, against the scalar oracle at llama.cpp `b96806d`:
///
/// | checkpoint | relative L2 (engine vs oracle) |
/// | --- | --- |
/// | `attn_values` | 1.0e-2 (worst layer/step) |
/// | `attn_proj` | 1.2e-2 (worst layer/step) |
/// | `result_output` (logits) | 1.8e-3 (worst step) |
///
/// The bounds below sit an order of magnitude above those numbers and well
/// below the "gross error" level (`1e-1` relative is a wrong norm, a wrong
/// RoPE or a transposed layout).  They are regression alarms, not an error
/// budget: they catch a change in the F16 KV path, they do not certify it.
const F16_KV_ATTENTION_RELATIVE_L2: f64 = 5e-2;
const F16_KV_LOGITS_RELATIVE_L2: f64 = 1e-2;

#[test]
#[cfg(feature = "parity-trace")]
#[ignore = "requires RMI_NANBEIGE_MODEL, RMI_NANBEIGE_ORACLE_TRACE_F16"]
fn nanbeige_f16_kv_matches_the_oracle_within_the_declared_tolerance() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::core::tokenizer::load_tokenizer;
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    let oracle_path = std::env::var("RMI_NANBEIGE_ORACLE_TRACE_F16").unwrap();
    let oracle = read_manifest(std::path::Path::new(&oracle_path));
    let prompt = std::env::var("RMI_NANBEIGE_PROMPT").unwrap_or_else(|_| "Hello".into());
    let tokenizer = load_tokenizer(|k| loader.metadata(k).cloned()).unwrap();
    let tokens = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    assert_eq!(
        serde_json::json!(tokens),
        oracle[0]["token_ids"],
        "tokenizer IDs"
    );
    let max_tokens = oracle.last().unwrap()["token_ids"]
        .as_array()
        .unwrap()
        .len();
    let trace =
        std::env::temp_dir().join(format!("nanbeige-f16-rust-{}.jsonl", std::process::id()));
    std::env::set_var("RMI_PARITY_TRACE", &trace);
    rust_model_inference::models::llama::run_inference_tokens(
        &loader,
        tokens,
        max_tokens,
        0.0,
        1,
        false,
        false,
        KvFormat::F16,
        512,
        1.0,
    )
    .unwrap();
    let rust = read_manifest(&trace);
    assert_eq!(
        rust.len(),
        oracle.len(),
        "trace count; retained {}",
        trace.display()
    );

    let mut worst_attention = 0.0f64;
    let mut worst_logits = 0.0f64;
    for (index, (actual, expected)) in rust.iter().zip(&oracle).enumerate() {
        if actual.get("token_ids").is_some() {
            assert_eq!(actual["name"], expected["name"]);
            assert_eq!(actual["token_ids"], expected["token_ids"]);
            continue;
        }
        for key in ["name", "layer", "step", "shape", "len", "occurrence"] {
            assert_eq!(
                actual[key],
                expected[key],
                "record {index}, field {key}; retained {}",
                trace.display()
            );
        }
        if actual.get("binary_path").is_none() {
            continue;
        }
        let (relative, differing, len) = record_gap(actual, expected);
        let name = actual["name"].as_str().unwrap();
        if name == "result_output" {
            worst_logits = worst_logits.max(relative);
            assert!(
                relative <= F16_KV_LOGITS_RELATIVE_L2,
                "logits relative L2 {relative:.4e} exceeds the declared bound \
                 {F16_KV_LOGITS_RELATIVE_L2:.1e}; record={index} step={}; retained {}",
                actual["step"],
                trace.display()
            );
        } else if name.starts_with("attn_") {
            worst_attention = worst_attention.max(relative);
            assert!(
                relative <= F16_KV_ATTENTION_RELATIVE_L2,
                "{name} relative L2 {relative:.4e} exceeds the declared bound \
                 {F16_KV_ATTENTION_RELATIVE_L2:.1e}; record={index} layer={} step={}; \
                 {differing}/{len} elements differ; retained {}",
                actual["layer"],
                actual["step"],
                trace.display()
            );
        }
    }
    println!(
        "F16 KV against the oracle: worst attention relative L2 {worst_attention:.4e}, \
         worst logits relative L2 {worst_logits:.4e}"
    );
    for record in &rust {
        if let Some(path) = record["binary_path"].as_str() {
            let _ = std::fs::remove_file(path);
        }
    }
    let _ = std::fs::remove_file(trace);
}

/// The F16 KV path may not cost more than the F16 format itself.
///
/// This one needs no oracle: the F32 KV path is the reference (it is
/// bit-exact against upstream), so the F16 KV run is compared against the
/// F32 KV run of the same model.
///
/// Measured 2026-12-18 on the fixture below (five tokens, greedy): relative
/// L2 1.7e-2 in a SIMD build, 2.4e-2 in a scalar build (`RMI_SCALAR=1`) --
/// the two differ because the F16 dot product has its own scalar and SIMD
/// accumulation orders.  The greedy token is the same in every case.  The
/// gap also grows with the context (2.0e-3 at two tokens, 1.8e-2 at
/// sixteen), so this is a fixture, not a bound on the format.
const F16_KV_FORMAT_FLOOR_RELATIVE_L2: f64 = 5e-2;

#[test]
#[ignore = "requires RMI_NANBEIGE_MODEL"]
fn nanbeige_f16_kv_stays_inside_the_f16_rounding_floor() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::models::llama::trunk::LlamaSession;
    let loader =
        rust_model_inference::GGUFLoader::from_file(&std::env::var("RMI_NANBEIGE_MODEL").unwrap())
            .unwrap();
    let tokens = [166100u32, 52338, 152372, 1716, 152956];
    let mut f32_session = LlamaSession::from_source(&loader, 1, KvFormat::F32, 32).unwrap();
    let f32_logits = f32_session.forward_logits_per_token(&tokens).unwrap();
    let mut f16_session = LlamaSession::from_source(&loader, 1, KvFormat::F16, 32).unwrap();
    let f16_logits = f16_session.forward_logits_per_token(&tokens).unwrap();

    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (a, b) in f32_logits.iter().zip(&f16_logits) {
        diff += ((a - b) as f64) * ((a - b) as f64);
        norm += (*b as f64) * (*b as f64);
    }
    let relative = (diff / norm).sqrt();
    assert!(
        relative <= F16_KV_FORMAT_FLOOR_RELATIVE_L2,
        "the F16 KV path moved the logits by relative L2 {relative:.4e}, more than the \
         declared floor {F16_KV_FORMAT_FLOOR_RELATIVE_L2:.1e}"
    );
    let argmax = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(index, _)| index)
            .unwrap()
    };
    assert_eq!(
        argmax(&f32_logits),
        argmax(&f16_logits),
        "the F16 KV path changed the greedy token"
    );
    println!("F32 KV vs F16 KV: relative L2 {relative:.4e}");
}
