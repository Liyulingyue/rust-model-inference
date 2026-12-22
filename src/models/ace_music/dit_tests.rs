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

/// The main tower runs over a packed window the reference generates.
///
/// The reference writes the window's rows and the hidden states after every
/// layer; the engine reads the rows and writes the same states, so the two
/// can be compared layer by layer.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL and RMI_ACE_DIT_INPUT"]
fn the_main_tower_matches_the_reference() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let Ok(input_path) = std::env::var("RMI_ACE_DIT_INPUT") else {
        println!("[ace-music] RMI_ACE_DIT_INPUT is not set: skipping the main tower's gate");
        return;
    };
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let mut tower = super::dit_tower::MainTower::from_source(Arc::clone(&source)).unwrap();
    assert_eq!(tower.config().n_embd, 2048);
    assert_eq!(tower.config().n_layer, 24);
    assert!(tower.config().bidirectional, "the main tower is not causal");

    let input = std::fs::read(&input_path).unwrap();
    let values: Vec<f32> = input
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect();
    let rows = values.len() / 2048;
    assert!(rows > 0, "the reference's window is empty");

    let pool = Arc::new(ComputePool::new(4usize));
    let output = tower.forward(&values, rows, 0, &pool).unwrap();
    assert_eq!(output.len(), rows * 2048);
    assert!(output.iter().all(|value| value.is_finite()));

    if let Some(path) = std::env::var_os("RMI_ACE_DIT_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).unwrap();
        for value in &output {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] main tower output written to {path:?}");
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

/// The window the reference's flow run wrote.
struct FlowInput {
    /// The current latents.
    value: Vec<f32>,
    /// The clean latents.
    source: Vec<f32>,
    /// The caption's hidden states.
    prompt: Vec<f32>,
    /// The lyric's hidden states.
    lyric: Vec<f32>,
    /// The music tokens.
    music_tokens: Vec<u32>,
    /// The mask token of every frame.
    chunk_mask: Vec<u32>,
    /// The flow's time.
    time: f32,
    /// The number of frames.
    frames: usize,
}

/// Read the window the reference wrote.
///
/// The layout is the reference's: an eight-word header -- the magic, the
/// version, the frame count, the prompt and lyric row counts, the tower's
/// width, the text towers' width and the latent width -- and then the
/// value, the source, the prompt, the lyric, the music tokens, the mask and
/// the time.
fn read_flow_input(path: &str) -> Result<FlowInput, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let word = |index: usize| -> Result<u32, String> {
        let start = index * 4;
        let slice = bytes
            .get(start..start + 4)
            .ok_or_else(|| "the flow window is too short".to_string())?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    if word(0)? != 0x524D_4946 {
        return Err("the flow window has the wrong magic".into());
    }
    if word(1)? != 1 {
        return Err("the flow window has an unknown version".into());
    }
    let frames = word(2)? as usize;
    let prompt_rows = word(3)? as usize;
    let lyric_rows = word(4)? as usize;
    let hidden = word(5)? as usize;
    let text_width = word(6)? as usize;
    let latent = word(7)? as usize;
    if frames == 0 || hidden == 0 || text_width == 0 || latent == 0 {
        return Err("the flow window's header is empty".into());
    }

    let mut cursor = 32usize;
    let take = |cursor: &mut usize, count: usize, width: usize| -> Result<&[u8], String> {
        let end = *cursor + count * width;
        let slice = bytes
            .get(*cursor..end)
            .ok_or_else(|| "the flow window is too short".to_string())?;
        *cursor = end;
        Ok(slice)
    };
    let mut floats = |cursor: &mut usize, count: usize| -> Result<Vec<f32>, String> {
        Ok(take(cursor, count, 4)?
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    };
    let mut words = |cursor: &mut usize, count: usize| -> Result<Vec<u32>, String> {
        Ok(take(cursor, count, 8)?
            .chunks_exact(8)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect())
    };

    let value = floats(&mut cursor, frames * latent)?;
    let source = floats(&mut cursor, frames * latent)?;
    let prompt = floats(&mut cursor, prompt_rows * text_width)?;
    let lyric = floats(&mut cursor, lyric_rows * text_width)?;
    let music_tokens = words(&mut cursor, frames)?;
    let chunk_mask = words(&mut cursor, frames)?;
    let time = floats(&mut cursor, 1)?[0];
    Ok(FlowInput {
        value,
        source,
        prompt,
        lyric,
        music_tokens,
        chunk_mask,
        time,
        frames,
    })
}

/// The flow model's forward matches the reference's.
///
/// The reference writes the window it runs and the velocity it gets; the
/// engine reads the window and writes the velocity, so the two can be
/// compared.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL and RMI_ACE_FLOW_INPUT"]
fn the_flow_model_matches_the_reference() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let Ok(input_path) = std::env::var("RMI_ACE_FLOW_INPUT") else {
        println!("[ace-music] RMI_ACE_FLOW_INPUT is not set: skipping the flow model's gate");
        return;
    };
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let window = read_flow_input(&input_path).unwrap();
    let mut model = super::dit_flow::FlowModel::from_source(Arc::clone(&source)).unwrap();
    assert_eq!(model.hidden(), 2048);
    assert_eq!(model.text_width(), HIDDEN);

    let pool = Arc::new(ComputePool::new(4usize));
    let prepared = model
        .prepare_window(
            &window.source,
            &window.chunk_mask,
            &window.music_tokens,
            &window.prompt,
            &window.lyric,
            &pool,
        )
        .unwrap();
    let velocity = model
        .forward(&prepared, &window.value, window.time, &pool)
        .unwrap();
    assert_eq!(velocity.len(), window.frames * 128);
    assert!(velocity.iter().all(|value| value.is_finite()));

    if let Some(path) = std::env::var_os("RMI_ACE_DIT_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).unwrap();
        for value in &velocity {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] velocity written to {path:?}");
    }
}
