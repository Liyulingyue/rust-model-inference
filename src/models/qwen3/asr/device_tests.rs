//! The audio tower's device path, against the host's.
//!
//! The device runs the Transformer's arithmetic in a different order --
//! the shared matmul kernels reduce across lanes, the attention's softmax
//! is online, the LayerNorm's reduction is a tree -- so the two sides do
//! not agree bit for bit.  The gate is the **relative** distance between
//! the two embeddings: the device's answer has to be the host's answer to
//! within a rounding error, or the transcript it produces is a different
//! model's answer.

use std::path::Path;
use std::sync::Arc;

use crate::core::thread_pool::ComputePool;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::models::qwen3::asr::mel_encoder::Qwen3AudioModel;
use crate::ops::audio::frontend::{MelWindow, CHUNK_FRAMES, MEL_BINS};

/// The relative distance the device's embeddings have to keep from the
/// host's.
const GATE: f32 = 1e-5;

/// A window of pseudo-random mel values.
fn window() -> MelWindow {
    let mut values = vec![0.0f32; MEL_BINS * CHUNK_FRAMES];
    for (index, value) in values.iter_mut().enumerate() {
        let phase = index as f32 * 0.37;
        *value = phase.sin() * 0.5 + phase.cos() * 0.25;
    }
    MelWindow {
        values,
        frames: CHUNK_FRAMES,
        valid_frames: CHUNK_FRAMES,
    }
}

/// The relative L2 distance between two embedding rows.
fn relative_l2(left: &[f32], right: &[f32]) -> f32 {
    let mut difference = 0.0f64;
    let mut norm = 0.0f64;
    for (left, right) in left.iter().zip(right) {
        difference += ((left - right) as f64).powi(2);
        norm += (*left as f64).powi(2);
    }
    (difference / norm.max(f64::MIN_POSITIVE)).sqrt() as f32
}

#[test]
#[ignore = "requires a Vulkan device and RMI_QWEN3A_MMPROJ"]
fn the_device_transformer_matches_the_host() {
    let path = std::env::var("RMI_QWEN3A_MMPROJ").expect("RMI_QWEN3A_MMPROJ must be set");
    let source = Arc::from(
        open_model_source(Path::new(&path), ComponentRole::Mmproj)
            .expect("the audio tower's GGUF opens"),
    );
    let pool = Arc::new(ComputePool::new(8));
    let model = Qwen3AudioModel::from_source(source, pool).expect("the audio tower loads");

    let host = model.encode(&[window()]).expect("the host encodes");
    model.enable_device_with(crate::compute::ComputePolicy::Vulkan);
    let device = model.encode(&[window()]).expect("the device encodes");

    assert_eq!(host.tokens, device.tokens, "the token counts differ");
    assert_eq!(host.dim, device.dim, "the embedding widths differ");
    assert!(host.tokens > 0, "the window produced no tokens");
    let distance = relative_l2(&host.values, &device.values);
    let largest = host
        .values
        .iter()
        .zip(&device.values)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[asr-device] the device's embeddings are {distance} from the host's (the gate is {GATE}; \
         the largest absolute difference is {largest})"
    );
    assert!(
        distance <= GATE,
        "the device's embeddings are {distance} away from the host's (the gate is {GATE})"
    );
}
