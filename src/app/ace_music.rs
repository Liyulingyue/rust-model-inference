//! The ACE-Music song route: a caption and a lyric in, a waveform out.
//!
//! The route is the upstream's own chain: the language model writes the
//! plan and the music tokens, the diffusion transformer turns the tokens
//! into audio latents, and the spectrogram decoder renders them.
//!
//! The decoder's two convolutions run in the plane-wise form (the
//! `conv2d_plane` and `conv_transpose2d_phases` kernels), which is the
//! shared kernels' arithmetic bit for bit but 30x faster on the CPU: the
//! eight frames of the parity gate take 5.7 seconds, against 181 seconds
//! before.

use std::sync::Arc;
use std::time::Instant;

use super::cli::AceMusicCliOptions;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::Tokenizer;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::format::wav::write_wav_f32_channels;
use crate::models::ace_music::pipeline::{AceMusicPipeline, SongRequest};

/// Render one song.
pub fn run_ace_music_cli(options: AceMusicCliOptions, n_threads: usize) -> Result<(), String> {
    let started = Instant::now();
    let source: Arc<dyn TensorSource> = Arc::from(
        open_model_source(&options.model, ComponentRole::Llm).map_err(|error| {
            format!(
                "Failed to load the ACE-Music package from {}: {error}",
                options.model.display()
            )
        })?,
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::from(crate::core::tokenizer::load_tokenizer(|key| {
        source.metadata(key).cloned()
    })?);
    let pool = Arc::new(ComputePool::new(n_threads));
    let mut pipeline = AceMusicPipeline::from_source(Arc::clone(&source))?;

    let request = SongRequest {
        duration_seconds: options.duration_seconds,
        bpm: options.bpm.clone(),
        keyscale: options.keyscale.clone(),
        timesignature: options.timesignature.clone(),
        language: options.language.clone(),
        seed: options.seed,
        steps: options.steps,
        sampler: options.sampler,
        streaming: options.streaming,
        drafter: options.drafter,
        ..SongRequest::new(
            options.caption.clone(),
            options.lyrics.clone(),
            options.seed,
        )
    };
    let song = pipeline.run(&request, tokenizer.as_ref(), &pool)?;

    write_wav_f32_channels(&options.out, &song.pcm, song.sample_rate as u32, 2)
        .map_err(|error| error.to_string())?;

    println!("ACE-Music plan:\n{}", song.plan);
    println!(
        "ACE-Music: {} music tokens, {} latent frames, {} stereo samples at {} Hz in {:.1} s",
        song.music_tokens.len(),
        song.frames,
        song.pcm.len() / 2,
        song.sample_rate,
        started.elapsed().as_secs_f64()
    );
    println!("ACE-Music: the waveform is at {}", options.out.display());
    Ok(())
}
