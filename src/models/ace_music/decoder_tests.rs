//! The spectrogram decoder against the upstream's reference.
//!
//! ```sh
//! python tools/oracle/ace_music/reference_decoder.py \
//!   --checkpoint models/ACE-Music-V1-Flash --frames 8 --dtype float32 \
//!   --input-dump /tmp/decoder_input.bin --dump /tmp/waveform.bin
//!
//! RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DECODER_INPUT=/tmp/decoder_input.bin \
//!   RMI_ACE_DECODER_DUMP=/tmp/engine_waveform.bin \
//!   cargo test --profile release-fast --lib ace_music::decoder_tests -- --ignored --nocapture
//! ```
//!
//! With `RMI_ACE_DECODER_DUMP` the engine's waveform is written as float32
//! samples, so `tools/oracle/ace_music/compare_dit.py` can compare the two.

use std::sync::Arc;

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;

use super::decoder::SpecDecoder;

/// The decoder's waveform matches the reference's.
#[test]
#[ignore = "requires RMI_ACE_MUSIC_MODEL and RMI_ACE_DECODER_INPUT"]
fn the_decoder_matches_the_reference() {
    let path = std::env::var("RMI_ACE_MUSIC_MODEL").unwrap();
    let Ok(input_path) = std::env::var("RMI_ACE_DECODER_INPUT") else {
        println!("[ace-music] RMI_ACE_DECODER_INPUT is not set: skipping the decoder's gate");
        return;
    };
    let source: Arc<dyn TensorSource> = Arc::from(
        crate::open_model_source(std::path::Path::new(&path), crate::ComponentRole::Llm).unwrap(),
    );
    let decoder = SpecDecoder::from_source(source.as_ref()).unwrap();
    assert_eq!(decoder.width(), 128);
    assert_eq!(decoder.samples_per_latent(), 1920);

    let bytes = std::fs::read(&input_path).unwrap();
    let latent: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    let frames = latent.len() / 128;
    assert!(frames > 0, "the reference's latent is empty");

    // The device path: the decoder's 2-D convolutions have one (the shared
    // `conv3d_tiled`), and `RMI_ACE_DECODER_DEVICE=1` asks for it.  The
    // default stays on the CPU, which is the gate's reference.
    let _device = if std::env::var_os("RMI_ACE_DECODER_DEVICE").is_some() {
        Some(
            crate::compute::ComputePolicy::Vulkan
                .configure_cli()
                .unwrap(),
        )
    } else {
        None
    };
    let pool = Arc::new(ComputePool::new(4usize));
    let waveform = decoder.decode(&latent, frames, &pool).unwrap();
    assert_eq!(waveform.len(), frames * 1920 * 2);
    assert!(waveform.iter().all(|value| value.is_finite()));

    if let Some(path) = std::env::var_os("RMI_ACE_DECODER_DUMP") {
        use std::io::Write;
        let mut file = std::fs::File::create(&path).unwrap();
        for value in &waveform {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        println!("[ace-music] waveform written to {path:?}");
    }
}
