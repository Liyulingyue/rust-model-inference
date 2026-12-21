//! The diffusion transformer's text towers against the upstream's reference.
//!
//! ```sh
//! RMI_ACE_MUSIC_MODEL=<package>.gguf \
//!   cargo test --profile release-fast --lib ace_music::dit_tests -- --ignored --nocapture
//! ```
//!
//! The reference run is the upstream's own tower, transcribed into
//! `tools/oracle/ace_music/reference_dit.py`:
//!
//! ```sh
//! python tools/oracle/ace_music/reference_dit.py \
//!   --checkpoint models/ACE-Music-V1-Flash --tower prompt \
//!   --token-ids 248045,8678,198,2,28103 --dump /tmp/prompt.bin
//! ```
//!
//! With `RMI_ACE_DIT_DUMP=<path>` the engine's hidden states are written as
//! float32 rows, so `tools/oracle/ace_music/compare_dit.py` can compare the
//! two.

use std::sync::Arc;

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;

use super::dit::{TextTower, TextTowerKind};

/// The token ids the reference run encodes.
const TOKEN_IDS: &[u32] = &[248045, 8678, 198, 2, 28103];

/// The tower's hidden size.
const HIDDEN: usize = 1024;

/// The prompt tower encodes a caption the way the upstream's does.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_prompt_tower_encodes_the_caption() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let mut tower = TextTower::from_source(Arc::clone(&source), TextTowerKind::Prompt).unwrap();

    // The tower is the language model's shape with its own width, its own
    // feed-forward and its own vocabulary.
    assert_eq!(tower.config().n_embd, HIDDEN);
    assert_eq!(tower.config().n_ff, 3584);
    assert_eq!(tower.config().n_layer, 24);
    assert_eq!(tower.vocab_size(), 248320);
    assert_eq!(tower.config().n_head, 8);
    assert_eq!(tower.config().n_head_kv, 2);

    let pool = Arc::new(ComputePool::new(4usize));
    let hidden = tower.encode(TOKEN_IDS, &pool).unwrap();
    assert_eq!(hidden.len(), TOKEN_IDS.len() * HIDDEN);
    assert!(
        hidden.iter().all(|value| value.is_finite()),
        "the tower produced a non-finite hidden state"
    );

    // The rows are not a constant: a tower that collapsed would still be
    // finite.
    let first = &hidden[..HIDDEN];
    let second = &hidden[HIDDEN..2 * HIDDEN];
    let difference = first
        .iter()
        .zip(second.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    assert!(
        difference > 1e-3,
        "the tower's rows are the same: {difference}"
    );

    println!(
        "[ace-music] prompt tower: {} rows, first row {:?}",
        TOKEN_IDS.len(),
        &first[..4]
    );

    if let Some(path) = std::env::var_os("RMI_ACE_DIT_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).unwrap();
        for value in &hidden {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] hidden states written to {path:?}");
    }
}

/// The lyric tower is the other half of the same pair.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL"]
fn the_lyric_tower_encodes_the_lyric() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let mut tower = TextTower::from_source(Arc::clone(&source), TextTowerKind::Lyric).unwrap();
    assert_eq!(tower.config().n_embd, HIDDEN);
    assert_eq!(tower.vocab_size(), 248320);
    let pool = Arc::new(ComputePool::new(4usize));
    let hidden = tower.encode(TOKEN_IDS, &pool).unwrap();
    assert_eq!(hidden.len(), TOKEN_IDS.len() * HIDDEN);
    assert!(hidden.iter().all(|value| value.is_finite()));

    if let Some(path) = std::env::var_os("RMI_ACE_DIT_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).unwrap();
        for value in &hidden {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] hidden states written to {path:?}");
    }
}
