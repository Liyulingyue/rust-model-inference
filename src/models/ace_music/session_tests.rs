//! The looped language model against the converted package.
//!
//! ```sh
//! RMI_ACE_MUSIC_MODEL=... cargo test --profile release-fast --lib ace_music -- --ignored --nocapture
//! ```
//!
//! The parity test compares the engine's greedy tokens with the ones the
//! torch reference produces:
//!
//! ```sh
//! python tools/oracle/ace_music/reference_lm.py \
//!   --checkpoint models/ACE-Music-V1-Flash --max-tokens 4
//! ```

use std::sync::Arc;

use crate::core::scratchpad::KvCache;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen35::trunk::session::HybridTrunkModel;
use crate::models::qwen35::trunk::Qwen35Scratchpad;

use super::AceMusicModel;

/// The chat prompt the reference run uses: the upstream's system turn, the
/// caption, the lyric line and the assistant's opening.
const PROMPT: &[u32] = &[
    248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383, 279, 2574, 4530, 25,
    248046, 198, 248045, 846, 198, 2, 36356, 198, 64, 7948, 42606, 16488, 271, 2, 15482, 2147, 198,
    58, 54431, 278, 60, 198, 248046, 198, 248045, 74455, 198,
];

/// The tokens the reference runtime generates from that prompt, greedy.
///
/// Sixteen steps, so the gate exercises the KV cache and the per-visit
/// recurrent state across decode steps and not just the prefill.
const EXPECTED: &[u32] = &[
    248068, 198, 65, 5022, 25, 220, 16, 15, 15, 198, 22622, 25, 357, 9613, 321, 91243,
];

/// The reference's top-5 of one step, as `(id, logit)` pairs.
fn top5(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut best: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    best.sort_by(|left, right| right.1.total_cmp(&left.1));
    best[..5]
        .iter()
        .map(|(id, value)| (*id as u32, *value))
        .collect()
}

#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn looped_language_model_runs_the_whole_stack() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();

    {
        let config = &model.trunk().config;
        assert_eq!(config.n_layer, 32, "the plan expands to 32 visits");
        assert_eq!(config.n_embd, 2048);
        assert_eq!(config.vocab_size, 280845);
    }

    let capacity = 64;
    model.set_capacity(capacity);
    let config = model.trunk().config.clone();
    let mut kv_cache = KvCache::new_f32(config.n_layer, capacity, config.n_embd_gqa());
    let mut scratch = Qwen35Scratchpad::new(&config, PROMPT.len());
    let pool = ComputePool::new(4usize);

    let rows = PROMPT.len();
    let hidden = model.trunk().embed_tokens(PROMPT).unwrap();
    assert_eq!(hidden.len(), rows * config.n_embd);
    scratch.x[..rows * config.n_embd].copy_from_slice(&hidden);

    let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();
    let logits = model
        .forward_at(rows, 0, &mut kv_cache, &mut scratch, &pool, &positions)
        .unwrap();
    assert_eq!(logits.len(), config.vocab_size);
    assert!(
        logits.iter().all(|value| value.is_finite()),
        "the logits carry a non-finite value"
    );

    // The music block is the LM's output vocabulary; a text prompt may land
    // outside it, but the logits have to be a real distribution.
    let mut best: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    best.sort_by(|left, right| right.1.total_cmp(&left.1));
    println!("[ace-music] top-5 ids: {:?}", &best[..5]);
    println!(
        "[ace-music] top-5 in the music block: {:?}",
        best[..5]
            .iter()
            .filter(|(id, _)| model.config().is_music_token(*id as u32))
            .count()
    );

    // One decode step on top of the prefill.
    let last = best[0].0 as u32;
    let embedding = model.trunk().embed_tokens(&[last]).unwrap();
    scratch.x[..config.n_embd].copy_from_slice(&embedding);
    let positions = vec![[rows, rows, rows, 0]];
    let logits = model
        .forward_at(1, rows, &mut kv_cache, &mut scratch, &pool, &positions)
        .unwrap();
    assert!(logits.iter().all(|value| value.is_finite()));
    let mut best: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    best.sort_by(|left, right| right.1.total_cmp(&left.1));
    println!("[ace-music] decode top-5 ids: {:?}", &best[..5]);

    // The pool is shared; drop it before the model so the borrow ends.
    drop(pool);
    drop(scratch);
    drop(kv_cache);
    let _ = Arc::strong_count(&Arc::new(()));
}

/// A prefill split across two forward passes has to give the same logits as
/// one whole prefill.
///
/// The second pass is a single row, so it takes the decode path: the
/// recurrent layers step from their saved state and the attention layers
/// read the cache. This is the engine compared with itself, so a difference
/// here is the engine's own and not the reference's.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn a_split_prefill_matches_a_whole_prefill() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();
    let capacity = 128;
    model.set_capacity(capacity);
    let config = model.trunk().config.clone();

    let run = |model: &mut AceMusicModel<'_>, split: Option<usize>| {
        let mut kv_cache = KvCache::new_f32(config.n_layer, capacity, config.n_embd_gqa());
        let mut scratch = Qwen35Scratchpad::new(&config, PROMPT.len());
        let pool = ComputePool::new(4usize);
        let mut logits = None;
        let mut start = 0usize;
        while start < PROMPT.len() {
            let end = split
                .unwrap_or(PROMPT.len())
                .min(PROMPT.len())
                .max(start + 1);
            let rows = end - start;
            let hidden = model.trunk().embed_tokens(&PROMPT[start..end]).unwrap();
            scratch.x[..rows * config.n_embd].copy_from_slice(&hidden);
            let positions: Vec<[usize; 4]> =
                (start..end).map(|index| [index, index, index, 0]).collect();
            logits = Some(
                model
                    .forward_at(rows, start, &mut kv_cache, &mut scratch, &pool, &positions)
                    .unwrap(),
            );
            start = end;
        }
        drop(pool);
        drop(scratch);
        drop(kv_cache);
        logits.unwrap()
    };

    let whole = run(&mut model, None);
    let split = run(&mut model, Some(PROMPT.len() - 1));
    let difference = whole
        .iter()
        .zip(split.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    println!("[ace-music] whole prefill top-5: {:?}", &top5(&whole));
    println!("[ace-music] split prefill top-5: {:?}", &top5(&split));
    println!("[ace-music] largest difference: {difference:.6}");
    assert!(
        difference < 0.05,
        "the single-row path disagrees with the chunk path by {difference}"
    );
}

/// The parity gate: the engine's logits against the reference's, step by step.
///
/// The run is **teacher forced**: every step is fed the reference's token,
/// not the engine's own pick, so a disagreement at one step is reported on
/// its own instead of dragging every later step away with it. Agreeing on
/// every step's argmax under identical contexts is what makes the free
/// running decode agree too — the contexts stay identical by induction.
/// With `RMI_ACE_LOGITS_DUMP=<path>` the logits of every step are written as
/// float32 rows for `tools/oracle/ace_music/compare_logits.py`.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn looped_language_model_matches_the_reference_tokens() {
    use std::io::Write;

    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source =
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap();
    let mut model = AceMusicModel::from_source(source.as_ref()).unwrap();

    let capacity = 128;
    model.set_capacity(capacity);
    let config = model.trunk().config.clone();
    let mut kv_cache = KvCache::new_f32(config.n_layer, capacity, config.n_embd_gqa());
    let mut scratch = Qwen35Scratchpad::new(&config, PROMPT.len());
    let pool = ComputePool::new(4usize);

    let rows = PROMPT.len();
    let hidden = model.trunk().embed_tokens(PROMPT).unwrap();
    scratch.x[..rows * config.n_embd].copy_from_slice(&hidden);
    let positions: Vec<[usize; 4]> = (0..rows).map(|index| [index, index, index, 0]).collect();
    let mut logits = model
        .forward_at(rows, 0, &mut kv_cache, &mut scratch, &pool, &positions)
        .unwrap();

    let mut produced = Vec::with_capacity(EXPECTED.len());
    let mut collected: Vec<Vec<f32>> = Vec::with_capacity(EXPECTED.len());
    for step in 0..EXPECTED.len() {
        let best = top5(&logits);
        println!("[ace-music] step {step}: top-5 {best:?}");
        produced.push(best[0].0);
        collected.push(logits.clone());
        if step + 1 == EXPECTED.len() {
            break;
        }
        // Teacher forcing: the reference's token is the next input.
        let token = EXPECTED[step];
        let embedding = model.trunk().embed_tokens(&[token]).unwrap();
        scratch.x[..config.n_embd].copy_from_slice(&embedding);
        let position = rows + step;
        let positions = vec![[position, position, position, 0]];
        logits = model
            .forward_at(1, position, &mut kv_cache, &mut scratch, &pool, &positions)
            .unwrap();
    }

    if let Some(path) = std::env::var_os("RMI_ACE_LOGITS_DUMP") {
        let mut file = std::fs::File::create(&path).unwrap();
        for row in &collected {
            for value in row {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        println!("[ace-music] logits written to {:?}", path);
    }

    println!("[ace-music] engine ids: {produced:?}");
    println!("[ace-music] reference ids: {EXPECTED:?}");
    assert_eq!(
        produced, EXPECTED,
        "the engine's tokens differ from the reference's"
    );

    drop(pool);
    drop(scratch);
    drop(kv_cache);
}
