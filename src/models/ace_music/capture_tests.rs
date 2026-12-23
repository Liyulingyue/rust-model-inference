//! The DSpark capture: the hidden states the draft reads.
//!
//! The draft reads the target's hidden state at a few *logical visits* of
//! the loop. The engine captures them at the top of the visit — the layer's
//! input, before the core block's injection — and the reference captures
//! the same states at the same logical layers.
//!
//! ```sh
//! python tools/oracle/ace_music/reference_lm.py \
//!   --checkpoint models/ACE-Music-V1-Flash --max-tokens 4 --dtype float32 \
//!   --dump-taps /tmp/taps_ref.bin
//!
//! RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_TAPS_DUMP=/tmp/taps_engine.bin \
//!   cargo test --profile release-fast --lib ace_music::capture_tests -- --ignored --nocapture
//!
//! python tools/oracle/ace_music/compare_capture.py \
//!   --reference /tmp/taps_ref.bin --engine /tmp/taps_engine.bin
//! ```
//!
//! The comparison is the *last row* of every step: the prefill's last row
//! and then one row per decode step, which is the same convention the
//! parity work follows.

use std::sync::Arc;

use crate::core::scratchpad::KvCache;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::models::qwen35::trunk::Qwen35Scratchpad;

use super::session::AceMusicModel;

/// The upstream's taps for depth 2: the logical visits the draft reads.
const TAPS: &[usize] = &[1, 6, 23, 26, 29];

/// The chat prompt the reference run uses.
const PROMPT: &[u32] = &[
    248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383, 279, 2574, 4530, 25,
    248046, 198, 248045, 846, 198, 2, 36356, 198, 64, 7948, 42606, 16488, 271, 2, 15482, 2147, 198,
    58, 54431, 278, 60, 198, 248046, 198, 248045, 74455, 198,
];

/// The number of decode steps the capture's gate covers.
///
/// The reference's `--max-tokens 4` runs the prefill and three decode
/// steps, so the two dumps hold four rows per tap.
const STEPS: usize = 3;

/// Configure the capture for the loop's visits.
///
/// The slot index is the *visit*: the draft's taps name the loop's logical
/// visits, and the loop has one cache slot per visit.
fn set_capture(scratch: &mut Qwen35Scratchpad, visits: usize, max_rows: usize, width: usize) {
    let mut capture_at = vec![None; visits];
    for (slot, &tap) in TAPS.iter().enumerate() {
        assert!(tap < visits, "the tap {tap} is outside the {visits} visits");
        capture_at[tap] = Some(slot);
    }
    scratch.layer_capture_at = capture_at;
    scratch.layer_capture_active = true;
    scratch.layer_capture_hidden = vec![0.0f32; TAPS.len() * max_rows * width];
}

/// The captured rows of the last forward, in the taps' order.
fn captured_rows(scratch: &Qwen35Scratchpad, rows: usize, width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(TAPS.len() * width);
    for (slot, _) in TAPS.iter().enumerate() {
        let at = slot * rows * width + (rows - 1) * width;
        out.extend_from_slice(&scratch.layer_capture_hidden[at..at + width]);
    }
    out
}

/// The captured hidden states match the reference's logical layers.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_capture_matches_the_references_tapped_layers() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn crate::core::tensor::TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();
    let config = model.trunk().config.clone();
    let visits = config.n_layer;
    assert_eq!(visits, 32, "the plan expands to 32 visits");

    let capacity = 64;
    model.set_capacity(capacity);
    let mut kv_cache = KvCache::new_f32(visits, capacity, config.n_embd_gqa());
    let mut scratch = Qwen35Scratchpad::new(&config, PROMPT.len());
    set_capture(&mut scratch, visits, PROMPT.len(), config.n_embd);
    let pool = ComputePool::new(4usize);

    let mut dump: Vec<f32> = Vec::new();
    let rows = PROMPT.len();
    let hidden = model.trunk().embed_tokens(PROMPT).unwrap();
    scratch.x[..rows * config.n_embd].copy_from_slice(&hidden);
    let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();
    let logits = model
        .forward_at(rows, 0, &mut kv_cache, &mut scratch, &pool, &positions)
        .unwrap();
    dump.extend(captured_rows(&scratch, rows, config.n_embd));

    let mut token = crate::ops::sampling::argmax(&logits) as u32;
    for step in 1..=STEPS {
        let embedding = model.trunk().embed_tokens(&[token]).unwrap();
        scratch.x[..config.n_embd].copy_from_slice(&embedding);
        let position = rows + step - 1;
        let positions = vec![[position, position, position, 0]];
        let logits = model
            .forward_at(1, position, &mut kv_cache, &mut scratch, &pool, &positions)
            .unwrap();
        dump.extend(captured_rows(&scratch, 1, config.n_embd));
        token = crate::ops::sampling::argmax(&logits) as u32;
    }

    if let Ok(path) = std::env::var("RMI_ACE_TAPS_DUMP") {
        let mut bytes = Vec::with_capacity(dump.len() * 4);
        for value in &dump {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, &bytes).unwrap();
        eprintln!("[ace-music] wrote {} captured values", dump.len());
    }
}

/// The batched projection gives the per-row projection's values.
///
/// The verification needs the target's logits for every row of a batch, and
/// the batched projection reads the vocabulary matrix once instead of once
/// per row. The values have to be the same either way.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_batched_projection_gives_the_per_row_logits() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn crate::core::tensor::TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();
    let config = model.trunk().config.clone();
    let capacity = 64;
    model.set_capacity(capacity);
    let mut kv_cache = KvCache::new_f32(config.n_layer, capacity, config.n_embd_gqa());
    let mut scratch = Qwen35Scratchpad::new(&config, PROMPT.len());
    let pool = ComputePool::new(4usize);

    let rows = PROMPT.len();
    let hidden = model.trunk().embed_tokens(PROMPT).unwrap();
    scratch.x[..rows * config.n_embd].copy_from_slice(&hidden);
    let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();

    // The forward with the flag on: every row's logits are projected.
    scratch.collect_all_logits = true;
    let last = model
        .forward_at(rows, 0, &mut kv_cache, &mut scratch, &pool, &positions)
        .unwrap();
    scratch.collect_all_logits = false;
    assert!(scratch.logits_rows_collected);
    let vocab = config.vocab_size;
    assert_eq!(scratch.logits_rows.len(), rows * vocab);

    // The last row is the forward's own answer.
    assert_eq!(
        last,
        scratch.logits_rows[(rows - 1) * vocab..rows * vocab].to_vec()
    );

    // Every row is the per-row projection of that row's hidden state.
    for row in 0..rows {
        let normed = &scratch.normed_buf[row * config.n_embd..(row + 1) * config.n_embd];
        let mut single = vec![0.0f32; vocab];
        model
            .trunk()
            .output_weight
            .quantize_and_matmul_with_scratch(
                normed,
                &mut scratch.q8k_buf,
                &mut scratch.q8_buf,
                &mut scratch.scale_buf,
                &mut single,
                &pool,
            );
        let batched = &scratch.logits_rows[row * vocab..(row + 1) * vocab];
        let mut worst = 0.0f32;
        let mut scale = 0.0f32;
        for (left, right) in single.iter().zip(batched.iter()) {
            worst = worst.max((left - right).abs());
            scale = scale.max(left.abs());
        }
        assert!(
            worst <= scale * 1e-5,
            "row {row}: the batched projection differs by {worst} (scale {scale})"
        );
    }
}
