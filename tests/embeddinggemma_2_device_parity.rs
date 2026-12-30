//! CPU and device parity for the EmbeddingGemma-2 towers.
//!
//! The vision tower is the one EmbeddingGemma-2 path whose attention ran on
//! the device first: the patches attend in both directions over every patch,
//! which the decoder-shaped device attention cannot express, so the tower uses
//! the fused bidirectional kernel instead.
//!
//! The text tower is the other: its attention takes the device too, with a
//! token-distance band mask (the sliding layers see the keys within 512
//! tokens of the query, on both sides). The audio tower's conformer attention
//! stays on the host -- it is 1% of the audio path's arithmetic, and the
//! kernel it would need (a relative position bias with a tanh gate) does not
//! exist -- but its projections take the device like the other two towers'.
//!
//! The projections of all three towers take the device's batched matmul when
//! the shape pays for it (the trace shows 218 device matmuls with 260 rows
//! for the text tower on the media path). That path had never been checked
//! numerically, so it is checked here too: a device path that no test pins is
//! a path nobody knows.
//!
//! Run with:
//!   RMI_EMBEDDINGGEMMA_2=/path/to/embeddinggemma-2-F16.gguf \
//!   cargo test --profile release-fast --features vulkan \
//!     --test embeddinggemma_2_device_parity -- --nocapture

use rust_model_inference::compute::ComputePolicy;
use rust_model_inference::core::tokenizer::EncodeOptions;
use rust_model_inference::models::embeddinggemma2::{
    EmbeddingGemmaAudioModel, EmbeddingGemmaTextModel, EmbeddingGemmaVisionModel,
};
use rust_model_inference::TensorSource;
use std::sync::Arc;

fn relative_l2(actual: &[f32], expected: &[f32]) -> f32 {
    let mut difference = 0.0f64;
    let mut norm = 0.0f64;
    for (a, b) in actual.iter().zip(expected.iter()) {
        difference += f64::from(*a - *b) * f64::from(*a - *b);
        norm += f64::from(*b) * f64::from(*b);
    }
    (difference / norm).sqrt() as f32
}

fn cosine(actual: &[f32], expected: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut actual_norm = 0.0f64;
    let mut expected_norm = 0.0f64;
    for (a, b) in actual.iter().zip(expected.iter()) {
        dot += f64::from(*a) * f64::from(*b);
        actual_norm += f64::from(*a) * f64::from(*a);
        expected_norm += f64::from(*b) * f64::from(*b);
    }
    (dot / (actual_norm.sqrt() * expected_norm.sqrt())) as f32
}

#[test]
fn vision_tower_device_matches_cpu() {
    let Some(path) = std::env::var_os("RMI_EMBEDDINGGEMMA_2") else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the device parity check");
        return;
    };
    let loader = rust_model_inference::GGUFLoader::from_file(path).expect("load GGUF");
    let source: Arc<dyn TensorSource> = Arc::new(loader);
    let model = EmbeddingGemmaVisionModel::from_source(&source, 8).expect("vision model");

    // 768x768 is the tower's default output length: 2304 patches, which is
    // the shape the media path actually runs.
    let (image_h, image_w) = (768usize, 768usize);
    let pixels: Vec<f32> = (0..image_h * image_w * 3)
        .map(|i| (i as f32 * 0.0013).sin() * 0.5 + 0.5)
        .collect();

    let cpu = {
        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        model
            .encode_tower(&pixels, image_h, image_w)
            .expect("vision tower on the CPU")
    };

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let device = {
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        model
            .encode_tower(&pixels, image_h, image_w)
            .expect("vision tower on the device")
    };

    // 768x768 is 48x48 patches, merged into 16x16 tokens of 768 floats.
    assert_eq!(cpu.len(), 16 * 16 * 768);
    assert_eq!(device.len(), cpu.len());
    let l2 = relative_l2(&device, &cpu);
    let similarity = cosine(&device, &cpu);
    eprintln!("vision tower device vs cpu: relative_l2={l2:.8} cosine={similarity:.8}");
    assert!(
        l2 < 0.02,
        "device vision tower drifted from the CPU result: relative_l2={l2}"
    );
    assert!(
        similarity > 0.999,
        "device vision tower drifted from the CPU result: cosine={similarity}"
    );
}

/// The text tower's projections and its attention take the device. That path
/// had never been compared against the CPU one, so this is the first number
/// for it.
#[test]
fn text_tower_device_matches_cpu() {
    let Some(path) = std::env::var_os("RMI_EMBEDDINGGEMMA_2") else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the device parity check");
        return;
    };
    let loader = rust_model_inference::GGUFLoader::from_file(path).expect("load GGUF");
    let source: Arc<dyn TensorSource> = Arc::new(loader);
    let tokenizer =
        rust_model_inference::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .expect("tokenizer");
    // The media path's size: the soft tokens of an image run the text tower
    // with about 260 tokens, and a short prompt would hide the difference
    // between the two summation orders (a five-token prompt came out
    // bit-identical).
    let prompt = "a photo of a cat on a mat in front of a window ".repeat(20);
    let token_ids = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    assert!(
        token_ids.len() > 200,
        "the prompt is too short: {}",
        token_ids.len()
    );
    let model = EmbeddingGemmaTextModel::from_source(source.as_ref(), 8).expect("text model");

    let cpu = {
        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        model.forward(&token_ids).expect("text tower on the CPU")
    };

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let device = {
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        model.forward(&token_ids).expect("text tower on the device")
    };

    assert_eq!(device.len(), cpu.len());
    let l2 = relative_l2(&device, &cpu);
    let similarity = cosine(&device, &cpu);
    eprintln!("text tower device vs cpu: relative_l2={l2:.8} cosine={similarity:.8}");
    assert!(
        l2 < 0.02,
        "device text tower drifted from the CPU result: relative_l2={l2}"
    );
    assert!(
        similarity > 0.999,
        "device text tower drifted from the CPU result: cosine={similarity}"
    );
}

/// The text tower's sliding window only prunes once the sequence is longer
/// than twice the window. The media path's 260 tokens are shorter than that,
/// so the band the device kernel applies is inactive there -- a long prompt
/// is what puts the mask under test.
#[test]
fn text_tower_device_matches_cpu_across_the_sliding_window() {
    let Some(path) = std::env::var_os("RMI_EMBEDDINGGEMMA_2") else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the device parity check");
        return;
    };
    let loader = rust_model_inference::GGUFLoader::from_file(path).expect("load GGUF");
    let source: Arc<dyn TensorSource> = Arc::new(loader);
    let tokenizer =
        rust_model_inference::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .expect("tokenizer");
    // The window is 512 tokens, so the band only prunes beyond 1025 tokens.
    let prompt = "a photo of a cat on a mat in front of a window ".repeat(85);
    let token_ids = tokenizer.encode(
        &prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    assert!(
        token_ids.len() > 1025,
        "the prompt is too short to reach the window: {}",
        token_ids.len()
    );
    let model = EmbeddingGemmaTextModel::from_source(source.as_ref(), 8).expect("text model");

    let cpu = {
        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        model.forward(&token_ids).expect("text tower on the CPU")
    };

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let device = {
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        model.forward(&token_ids).expect("text tower on the device")
    };

    assert_eq!(device.len(), cpu.len());
    let l2 = relative_l2(&device, &cpu);
    let similarity = cosine(&device, &cpu);
    eprintln!(
        "text tower across the window ({} tokens): relative_l2={l2:.8} cosine={similarity:.8}",
        token_ids.len()
    );
    assert!(
        l2 < 0.02,
        "device text tower drifted from the CPU result: relative_l2={l2}"
    );
    assert!(
        similarity > 0.999,
        "device text tower drifted from the CPU result: cosine={similarity}"
    );
}

/// The forced policy has no size threshold: everything that is wired goes to
/// the device, however small the shape is.
///
/// The text tower's attention is the case that shows it: a five-token prompt
/// is far below the threshold the automatic policy uses, so under `--compute
/// auto` it stays on the host, and under `--compute vulkan` all 24 layers run
/// on the device. The submissions are the evidence.
#[cfg(feature = "vulkan")]
#[test]
fn the_forced_policy_takes_the_text_tower_even_when_it_is_small() {
    let Some(path) = std::env::var_os("RMI_EMBEDDINGGEMMA_2") else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the device parity check");
        return;
    };
    let loader = rust_model_inference::GGUFLoader::from_file(path).expect("load GGUF");
    let source: Arc<dyn TensorSource> = Arc::new(loader);
    let tokenizer =
        rust_model_inference::BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .expect("tokenizer");
    let token_ids = tokenizer.encode(
        "hello",
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    assert!(
        token_ids.len() < 16,
        "the prompt is not short: {}",
        token_ids.len()
    );
    let model = EmbeddingGemmaTextModel::from_source(source.as_ref(), 8).expect("text model");

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let Some(context) = rust_model_inference::ops::float::get_vulkan_context() else {
        eprintln!("no Vulkan context; skipping the device parity check");
        return;
    };
    let before = context.submission_count();
    {
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        model.forward(&token_ids).expect("text tower on the device");
    }
    let submissions = context.submission_count() - before;
    eprintln!(
        "forced policy: {submissions} device submissions for {} tokens",
        token_ids.len()
    );
    // 24 layers, each with one attention dispatch, plus the projections.
    assert!(
        submissions >= 24,
        "the forced policy did not take the text tower's attention: {submissions} submissions"
    );
}

/// The audio tower's projections take the same device path. Its conformer
/// attention stays on the host.
#[test]
fn audio_tower_device_matches_cpu() {
    let Some(path) = std::env::var_os("RMI_EMBEDDINGGEMMA_2") else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the device parity check");
        return;
    };
    let loader = rust_model_inference::GGUFLoader::from_file(path).expect("load GGUF");
    let source: Arc<dyn TensorSource> = Arc::new(loader);
    let model = EmbeddingGemmaAudioModel::from_source(&source, 8).expect("audio model");

    // Two seconds of mono at 16 kHz: the size the oracle fixture uses.
    let pcm: Vec<i16> = (0..32000)
        .map(|index| ((index as f32) * 0.05).sin() as i16 * 3000)
        .collect();

    let cpu = {
        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        model.encode(&pcm).expect("audio tower on the CPU")
    };

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let device = {
        let _scope = ComputePolicy::Vulkan.enter_legacy_scope();
        model.encode(&pcm).expect("audio tower on the device")
    };

    assert_eq!(device.len(), cpu.len());
    let l2 = relative_l2(&device, &cpu);
    let similarity = cosine(&device, &cpu);
    eprintln!("audio tower device vs cpu: relative_l2={l2:.8} cosine={similarity:.8}");
    assert!(
        l2 < 0.02,
        "device audio tower drifted from the CPU result: relative_l2={l2}"
    );
    assert!(
        similarity > 0.999,
        "device audio tower drifted from the CPU result: cosine={similarity}"
    );
}
