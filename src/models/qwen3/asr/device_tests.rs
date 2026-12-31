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
use crate::vulkan::ops::{ArenaRegion, Qwen3Ops, TokenCommands};

/// The relative distance the device's embeddings have to keep from the
/// host's.
const GATE: f32 = 1e-5;

/// A window of pseudo-random mel values.
///
/// `frames` is the window's length: one chunk (thirteen tokens) or the
/// widest window the tower sees (eight chunks, 104 tokens).
fn window(frames: usize) -> MelWindow {
    let mut values = vec![0.0f32; MEL_BINS * frames];
    for (index, value) in values.iter_mut().enumerate() {
        let phase = index as f32 * 0.37;
        *value = phase.sin() * 0.5 + phase.cos() * 0.25;
    }
    MelWindow {
        values,
        frames,
        valid_frames: frames,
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

    // One chunk (thirteen tokens) and the widest window the tower sees
    // (eight chunks, 104 tokens): the second one is the shape the tower
    // runs on, and the one the measurements are over.
    //
    // The host's runs come first, all of them: once the device session is in
    // place every run goes to the device, so a host run after it would
    // compare the device against itself.
    let windows = [
        window(CHUNK_FRAMES),
        window(crate::ops::audio::frontend::WINDOW_FRAMES),
    ];
    let hosts: Vec<_> = windows
        .iter()
        .map(|window| model.encode(&[window.clone()]).expect("the host encodes"))
        .collect();
    model.enable_device_with(crate::compute::ComputePolicy::Vulkan);
    for (window, host) in windows.iter().zip(&hosts) {
        let device = model.encode(&[window.clone()]).expect("the device encodes");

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
            "[asr-device] {} tokens: the device's embeddings are {distance} from the host's \
             (the gate is {GATE}; the largest absolute difference is {largest})",
            host.tokens
        );
        assert!(
            distance <= GATE,
            "the device's embeddings are {distance} away from the host's (the gate is {GATE})"
        );
    }
}

/// Run a custom shader over an arena of `values` and read the region back.
///
/// The three shaders this drives are the transcriptions of the host's
/// arithmetic, and they are compared to the host **bit for bit**.  That
/// needs a hardware device with `shaderFloat64`: a software ICD does not
/// fuse the multiply-add, so its f32 arithmetic rounds differently from the
/// host's, and the comparison would fail for a reason that is not the
/// contract's fault.  The same guard as `src/vulkan/dory.rs`.
fn run_custom(
    shader: &[u8],
    arena: &[f32],
    push: &[u32],
    dispatch: [u32; 3],
    output: ArenaRegion,
) -> Vec<f32> {
    let context = crate::compute::ComputePolicy::Vulkan
        .context()
        .expect("the policy")
        .expect("a Vulkan context");
    assert!(
        !context.is_software_icd() && context.supports_shader_float64(),
        "the exact-arithmetic shaders need a hardware Vulkan device with shaderFloat64"
    );
    let mut ops = Qwen3Ops::new_device_local_with_size(context, arena.len() * 4, 4)
        .expect("the device arena");
    let pipeline = ops.add_shader(shader).expect("the shader");
    ops.write_f32(
        ArenaRegion {
            offset: 0,
            size: arena.len() * 4,
        },
        arena,
    )
    .expect("the upload");
    let mut commands = TokenCommands::begin(ops.context()).expect("the commands");
    ops.record_custom(&mut commands, pipeline, None, push, dispatch)
        .expect("the dispatch");
    commands.submit_and_wait().expect("the run");
    let mut result = vec![0.0f32; output.size / 4];
    ops.read_f32_into(output, &mut result)
        .expect("the read back");
    result
}

/// The exact LayerNorm reproduces the host's bits, not just its rounding.
///
/// The Q8_0 activation quantization turns a one-ULP difference into a
/// flipped int8 byte (COMPLETED_NOTES §1.15), so "close" is not a contract here.
#[test]
#[ignore = "requires a Vulkan device"]
fn the_device_exact_layer_norm_matches_the_host_bits() {
    const LAYER_NORM_EXACT_SHADER: &[u8] =
        include_bytes!("../../../../shaders/bin/layer_norm_exact.spv");

    let width = 896usize;
    let rows = 13usize;
    let eps = 1e-6f32;
    let mut state = 0x1234_5678u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xffff) as f32 / 65535.0 * 4.0 - 2.0
    };
    let input: Vec<f32> = (0..rows * width).map(|_| next()).collect();
    let weight: Vec<f32> = (0..width).map(|_| 1.0 + next() * 0.1).collect();
    let bias: Vec<f32> = (0..width).map(|_| next() * 0.1).collect();

    let input_words = rows * width;
    let output_words = rows * width;
    let weight_words = width;
    let bias_words = width;
    let mut arena = Vec::new();
    arena.extend_from_slice(&input);
    arena.extend_from_slice(&vec![0.0f32; output_words]);
    arena.extend_from_slice(&weight);
    arena.extend_from_slice(&bias);
    let output = ArenaRegion {
        offset: input_words * 4,
        size: output_words * 4,
    };
    let device = run_custom(
        LAYER_NORM_EXACT_SHADER,
        &arena,
        &[
            0,
            (input_words) as u32,
            (input_words + output_words) as u32,
            (input_words + output_words + weight_words) as u32,
            width as u32,
            eps.to_bits(),
        ],
        [rows as u32, 1, 1],
        output,
    );

    for row in 0..rows {
        let mut host = vec![0.0f32; width];
        crate::ops::audio::transformer::layer_norm(
            &input[row * width..(row + 1) * width],
            &weight,
            &bias,
            eps,
            &mut host,
        )
        .expect("the host's layer norm");
        for (d, (expected, actual)) in host
            .iter()
            .zip(&device[row * width..(row + 1) * width])
            .enumerate()
        {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "row {row} column {d}: device {actual:?} vs host {expected:?}"
            );
        }
    }
    let _ = bias_words;
}

/// The exact GELU reproduces the host's bits, not just its rounding.
#[test]
#[ignore = "requires a Vulkan device"]
fn the_device_exact_gelu_matches_the_host_bits() {
    const BIAS_GELU_EXACT_SHADER: &[u8] =
        include_bytes!("../../../../shaders/bin/bias_gelu_exact.spv");

    let width = 1024usize;
    let rows = 13usize;
    let mut state = 0x9e37_79b9u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xffff) as f32 / 65535.0 * 12.0 - 6.0
    };
    let input: Vec<f32> = (0..rows * width).map(|_| next()).collect();
    let bias: Vec<f32> = (0..width).map(|_| next() * 0.5).collect();
    // The extremes and the saturation boundary.
    let mut arena = input.clone();
    arena.extend_from_slice(&bias);
    let device = run_custom(
        BIAS_GELU_EXACT_SHADER,
        &arena,
        &[0, (rows * width) as u32, width as u32],
        [(width as u32).div_ceil(64), 1, rows as u32],
        ArenaRegion {
            offset: 0,
            size: rows * width * 4,
        },
    );

    for row in 0..rows {
        for column in 0..width {
            let x = input[row * width + column] + bias[column];
            let expected = crate::ops::gelu_erf_exact(x);
            let actual = device[row * width + column];
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "row {row} column {column}: x={x}, device {actual:?} vs host {expected:?}"
            );
        }
    }
}

/// The exact attention reproduces the host's bits, not just its rounding.
///
/// The attention is the last place where the two sides used to diverge: the
/// device's is an online softmax, the host's is materialized, and the two
/// differ by 2e-7 to 5e-7 relative -- enough to flip an int8 byte in the
/// Q8_0 path (COMPLETED_NOTES §1.15).  "Close" is not a contract here: the Q8_0
/// activation quantization turns a one-ULP difference into a flipped byte.
///
/// The shapes cover the tail of the value dot (13 tokens is one group of
/// eight plus five, 26 is three groups plus two), the widest window (104
/// tokens) and a head dim that is not a multiple of eight.
#[test]
#[ignore = "requires a Vulkan device"]
fn the_device_exact_attention_matches_the_host_bits() {
    const ATTENTION_EXACT_SHADER: &[u8] =
        include_bytes!("../../../../shaders/bin/attention_exact.spv");

    for (tokens, heads, head_dim) in [
        (13usize, 14usize, 64usize),
        (26, 14, 64),
        (104, 14, 64),
        (13, 4, 60),
    ] {
        let width = heads * head_dim;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state & 0xffff) as f32 / 65535.0) * 4.0 - 2.0
        };
        let query: Vec<f32> = (0..tokens * width).map(|_| next()).collect();
        let key: Vec<f32> = (0..tokens * width).map(|_| next()).collect();
        let value: Vec<f32> = (0..tokens * width).map(|_| next()).collect();

        let mut arena = Vec::with_capacity(tokens * width * 4);
        arena.extend_from_slice(&query);
        arena.extend_from_slice(&key);
        arena.extend_from_slice(&value);
        arena.extend_from_slice(&vec![0.0f32; tokens * width]);
        let device = run_custom(
            ATTENTION_EXACT_SHADER,
            &arena,
            &[
                0,
                (tokens * width) as u32,
                (tokens * width * 2) as u32,
                (tokens * width * 3) as u32,
                heads as u32,
                head_dim as u32,
                tokens as u32,
                width as u32,
                (1.0f32 / (head_dim as f32).sqrt()).to_bits(),
            ],
            [heads as u32, tokens as u32, 1],
            ArenaRegion {
                offset: tokens * width * 3 * 4,
                size: tokens * width * 4,
            },
        );

        let mut scores = Vec::new();
        let mut host = Vec::new();
        crate::ops::audio::transformer::full_attention_exact_into(
            &query,
            &key,
            &value,
            tokens,
            heads,
            head_dim,
            &mut scores,
            &mut host,
        )
        .expect("the host's attention");
        for (index, (expected, actual)) in host.iter().zip(&device).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{tokens} tokens, {heads} heads, head dim {head_dim}, value {index}: \
                 device {actual:?} vs host {expected:?}"
            );
        }
    }
}
