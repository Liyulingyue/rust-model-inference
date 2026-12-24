//! The DSpark draft's reduction against the upstream's own script.
//!
//! The upstream reduces the draft before it runs
//! (`acemusic/backend/pytorch/lm_reduce_drafter.py`): the head and the Markov
//! projection keep the rows from the text limit up, the draft's own
//! embedding is dropped, and a `d2t` table maps a draft row to a token id.
//!
//! The oracle transcribes that script:
//!
//! ```sh
//! python tools/oracle/ace_music/drafter_reduce.py \
//!   --checkpoint models/ACE-Music-V1-Flash --quant bf16 --dump /tmp/drafter_ref.bin
//! ```
//!
//! and the engine writes the same bytes out of the converted package:
//!
//! ```sh
//! RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DRAFTER_DUMP=/tmp/drafter_engine.bin \
//!   cargo test --profile release-fast --lib ace_music::drafter_tests -- --ignored --nocapture
//! ```
//!
//! The two files have to be byte-identical.

use std::collections::HashMap;
use std::sync::Arc;

use crate::core::tensor::{GGMLType, MetaValue, MetaValueType, TensorInfo, TensorSource};

use super::drafter::{DrafterPolicy, DrafterSource};

/// A source that carries the metadata and the tensors the reduction reads.
struct StubSource {
    metadata: HashMap<String, MetaValue>,
    tensors: HashMap<String, (TensorInfo, Vec<u8>)>,
}

impl StubSource {
    fn new(vocabulary: usize, limit: usize, taps: &[usize]) -> Self {
        let mut metadata = HashMap::new();
        metadata.insert(
            "ace_music.drafter.text_limit".to_string(),
            MetaValue::Uint64(limit as u64),
        );
        metadata.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            MetaValue::Uint64(limit as u64),
        );
        metadata.insert(
            "ace_music.drafter.target_layers".to_string(),
            MetaValue::Array(
                MetaValueType::Uint32,
                taps.iter()
                    .map(|tap| MetaValue::Uint32(*tap as u32))
                    .collect(),
            ),
        );

        // The head: [hidden, vocabulary], BF16.  Every row holds its own
        // value, so a cut row is recognisable.
        let hidden = 4usize;
        let mut bytes = Vec::with_capacity(vocabulary * hidden * 2);
        for row in 0..vocabulary {
            for column in 0..hidden {
                let value = (row * hidden + column) as f32;
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "drafter.output.weight".to_string(),
            (
                TensorInfo {
                    name: "drafter.output.weight".to_string(),
                    dims: vec![hidden as u64, vocabulary as u64],
                    ggml_type: GGMLType::F32,
                    offset: 0,
                },
                bytes,
            ),
        );
        let rank = 2usize;
        let mut markov = Vec::with_capacity(vocabulary * rank * 2);
        for row in 0..vocabulary {
            for column in 0..rank {
                let value = (row * rank + column) as f32;
                markov.extend_from_slice(&value.to_le_bytes());
            }
        }
        tensors.insert(
            "drafter.markov_head.markov_w1.weight".to_string(),
            (
                TensorInfo {
                    name: "drafter.markov_head.markov_w1.weight".to_string(),
                    dims: vec![rank as u64, vocabulary as u64],
                    ggml_type: GGMLType::F32,
                    offset: 0,
                },
                markov.clone(),
            ),
        );
        tensors.insert(
            "drafter.markov_head.markov_w2.weight".to_string(),
            (
                TensorInfo {
                    name: "drafter.markov_head.markov_w2.weight".to_string(),
                    dims: vec![rank as u64, vocabulary as u64],
                    ggml_type: GGMLType::F32,
                    offset: 0,
                },
                markov,
            ),
        );
        Self { metadata, tensors }
    }
}

impl TensorSource for StubSource {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|(info, _)| info)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|(_, bytes)| bytes.as_slice())
    }
}

/// The policy reads the limit and the taps out of the package.
#[test]
fn the_policy_reads_the_limit_and_the_taps() {
    let source = StubSource::new(16, 8, &[1, 6, 9]);
    let policy = DrafterPolicy::from_source(&source, 12).unwrap();
    assert_eq!(policy.text_limit, 8);
    assert_eq!(policy.taps, vec![1, 6, 9]);
    assert_eq!(policy.visits, 12);
    assert_eq!(policy.draft_vocab(16), 8);
}

/// A tap outside the loop's visits is a broken package.
#[test]
fn a_tap_outside_the_loop_is_rejected() {
    let source = StubSource::new(16, 8, &[1, 6, 12]);
    let error = DrafterPolicy::from_source(&source, 12).unwrap_err();
    assert!(error.contains("visits"), "{error}");
}

/// The limit has to be the target's end-of-text id: the upstream's limit is
/// exactly that token.
#[test]
fn a_limit_that_is_not_the_eos_token_is_rejected() {
    let mut source = StubSource::new(16, 8, &[1]);
    source.metadata.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        MetaValue::Uint64(7),
    );
    let error = DrafterPolicy::from_source(&source, 12).unwrap_err();
    assert!(error.contains("eos token"), "{error}");
}

/// The reduction cuts the head and the Markov projection at the limit and
/// writes the row-to-token map.
#[test]
fn the_reduction_cuts_the_head_and_the_markov_projection() {
    let source = StubSource::new(16, 8, &[1, 6, 9]);
    let policy = DrafterPolicy::from_source(&source, 12).unwrap();
    let view = DrafterSource::new(Arc::new(source), &policy).unwrap();

    // The head keeps the rows from the limit up: eight rows of four values.
    let head = view.tensor_info("output.weight").unwrap();
    assert_eq!(head.dims, vec![4, 8]);
    let bytes = view.tensor_slice("output.weight").unwrap();
    assert_eq!(bytes.len(), 8 * 4 * 4);
    // The first kept row is the limit's row.
    let value = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(value, 8.0 * 4.0);
    // The last kept row is the vocabulary's last row.
    let last_row = bytes.len() - 4 * 4;
    let value = f32::from_le_bytes(bytes[last_row..last_row + 4].try_into().unwrap());
    assert_eq!(value, 15.0 * 4.0);

    // The Markov projection is cut the same way.
    let markov = view.tensor_info("markov_w2.weight").unwrap();
    assert_eq!(markov.dims, vec![2, 8]);
    assert_eq!(
        view.tensor_slice("markov_w2.weight").unwrap().len(),
        8 * 2 * 4
    );

    // The map names the token id of every draft row.
    let map = view.tensor_slice("d2t").unwrap();
    assert_eq!(map.len(), 8 * 8);
    for row in 0..8usize {
        let at = row * 8;
        let id = i64::from_le_bytes(map[at..at + 8].try_into().unwrap());
        assert_eq!(id, (8 + row) as i64);
    }
}

/// The package's draft names map onto the DFlash sidecar's names.
#[test]
fn the_package_names_map_onto_the_dflash_names() {
    let source = StubSource::new(16, 8, &[1]);
    let policy = DrafterPolicy::from_source(&source, 12).unwrap();
    let view = DrafterSource::new(Arc::new(source), &policy).unwrap();
    // The stub only carries the three tensors the reduction reads, so the
    // names that have no counterpart are absent rather than wrong.
    assert!(view.tensor_info("fc.weight").is_none());
    assert!(view.tensor_info("markov_w1.weight").is_some());
    assert!(view.tensor_info("enc.output_norm.weight").is_none());
}

/// The engine writes the reduced draft out, so the oracle can compare it
/// with the upstream's own reduction.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_reduced_draft_matches_the_upstreams_reduction() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let config = super::AceMusicConfig::from_source(source.as_ref()).unwrap();
    let policy = DrafterPolicy::from_source(source.as_ref(), config.plan.len()).unwrap();
    assert_eq!(policy.text_limit, config.text_limit);
    assert_eq!(policy.taps, vec![1, 6, 23, 26, 29]);
    assert_eq!(policy.visits, 32);

    let view = DrafterSource::new(Arc::clone(&source), &policy).unwrap();
    let vocabulary = 280845usize;
    let rows = policy.draft_vocab(vocabulary);
    assert_eq!(rows, 32801);
    let head = view.tensor_info("output.weight").unwrap();
    assert_eq!(head.dims, vec![2048, rows as u64]);
    let markov = view.tensor_info("markov_w2.weight").unwrap();
    assert_eq!(markov.dims, vec![256, rows as u64]);
    // The Markov table keeps the whole vocabulary.
    let table = view.tensor_info("markov_w1.weight").unwrap();
    assert_eq!(table.dims, vec![256, vocabulary as u64]);

    // The bytes the oracle compares with.
    let head_bytes = view.tensor_slice("output.weight").unwrap();
    let markov_bytes = view.tensor_slice("markov_w2.weight").unwrap();
    let map = view.tensor_slice("d2t").unwrap();
    let mut dump = Vec::new();
    dump.extend_from_slice(b"ACEDRAFT1");
    dump.extend_from_slice(&(vocabulary as u64).to_le_bytes());
    dump.extend_from_slice(&(policy.text_limit as u64).to_le_bytes());
    dump.extend_from_slice(&(rows as u64).to_le_bytes());
    dump.extend_from_slice(&(head_bytes.len() as u64).to_le_bytes());
    dump.extend_from_slice(&(markov_bytes.len() as u64).to_le_bytes());
    dump.extend_from_slice(head_bytes);
    dump.extend_from_slice(markov_bytes);
    dump.extend_from_slice(map);
    if let Ok(path) = std::env::var("RMI_ACE_DRAFTER_DUMP") {
        std::fs::write(path, &dump).unwrap();
        eprintln!("[ace-music] wrote {} draft bytes", dump.len());
    }
}

/// The package's draft loads as a DSpark sidecar.
///
/// The view translates the metadata and the names, and applies the
/// reduction; the shared loader then reads it as if the package carried a
/// DFlash file.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_package_draft_loads_as_a_dspark_sidecar() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let config = super::AceMusicConfig::from_source(source.as_ref()).unwrap();
    let policy = DrafterPolicy::from_source(source.as_ref(), config.plan.len()).unwrap();
    let view = DrafterSource::new(Arc::clone(&source), &policy).unwrap();
    let weights = super::drafter::load_weights(&view).unwrap();

    // The draft's own shape, as the release's config declares it.
    assert_eq!(weights.config.n_layer, 5);
    assert_eq!(weights.config.n_embd, 2048);
    assert_eq!(weights.config.n_ff, 6144);
    assert_eq!(weights.config.n_head, 8);
    assert_eq!(weights.config.n_head_kv, 2);
    assert_eq!(weights.config.n_embd_head_k, 256);
    assert_eq!(weights.config.n_embd_head_v, 256);
    assert_eq!(weights.config.norm_eps, 1e-6);
    assert_eq!(weights.config.rope_freq_base, 10_000_000.0);
    assert_eq!(weights.config.block_size, 8);
    assert!(weights.config.sample_from_anchor);
    assert!(weights.config.has_confidence_head);
    // The recurrent Markov head is the Inkling 2 variant; this draft is the
    // plain one, whose confidence head reads the Markov state.
    assert!(!weights.config.has_markov_context);
    assert_eq!(weights.config.mask_token, 248077);

    // The taps: the loop's logical visits.
    assert_eq!(weights.config.target_layers, vec![1, 6, 23, 26, 29]);

    // The vocabularies: the target's and the reduced draft's.
    assert_eq!(weights.config.n_vocab, 280845);
    assert_eq!(weights.config.n_vocab_draft, 32801);
    assert_eq!(weights.config.markov_rank, 256);

    // The encoder reads the taps' hidden states: five visits of the
    // target's 2048-wide rows.
    let fc = weights.fc.as_ref().expect("the draft has an encoder");
    assert_eq!(fc.n_in, 5 * 2048);
    assert_eq!(fc.n_out, 2048);
    assert_eq!(weights.n_embd_enc, 5 * 2048);

    // The blocks and the heads.
    assert_eq!(weights.layers.len(), 5);
    assert_eq!(weights.enc_output_norm.len(), 2048);
    assert_eq!(weights.output_norm.len(), 2048);
    let head = weights.output.as_ref().expect("the draft has a head");
    assert_eq!(head.n_in, 2048);
    assert_eq!(head.n_out, 32801);
    assert!(weights.markov_w1.is_some());
    let markov = weights
        .markov_w2
        .as_ref()
        .expect("the draft has a Markov head");
    assert_eq!(markov.n_in, 256);
    assert_eq!(markov.n_out, 32801);
    let confidence = weights
        .conf_proj
        .as_ref()
        .expect("the draft has a confidence head");
    assert_eq!(confidence.n_in, 2048 + 256);

    // The map: every draft row names its token id.
    let map = weights.d2t.as_ref().expect("the draft has a d2t map");
    assert_eq!(map.len(), 32801);
    assert_eq!(map[0], 248044);
    assert_eq!(map[32800], 280844);
}
