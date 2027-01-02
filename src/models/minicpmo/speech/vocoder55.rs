//! MiniCPM-o 5.5 causal HiFT vocoder.
//!
//! The reference runner keeps 31 mel frames of decoder history, 8 frames of
//! F0/decoder lookahead and emits 16-frame blocks. Replaying the retained
//! prefix through `HiFTStream` is mathematically equivalent because the causal
//! receptive field is under 64 frames; only the noise generator differs
//! (StdRng instead of mt19937), which is lossy by contract.
use super::*;
use crate::models::sophon_realtime::hift::{HiFT, HiFTStream};
use rand::{Rng, SeedableRng};

const HOP: usize = 480;
const HARMONICS: usize = 9;
const F0_RIGHT: usize = 3;
const DELAY: usize = 8;
const ZERO_PREFIX: usize = DELAY * HOP;

pub(super) struct Vocoder<'a> {
    hift: HiFT<'a>,
    stream: HiFTStream,
    pool: &'a ComputePool,
    mel: Vec<f32>,
    noise: Vec<f32>,
    rng: rand::rngs::StdRng,
    first: bool,
    pub(super) finished: bool,
}

impl<'a> Vocoder<'a> {
    pub(super) fn new(model: &'a Speech, seed: u64) -> Result<Self, String> {
        Ok(Self {
            hift: HiFT::load_causal_hift_with_compute(
                model.hift.as_ref(),
                crate::compute::ComputePolicy::legacy(),
            )?,
            stream: HiFTStream::default(),
            pool: model.pool.as_ref(),
            mel: Vec::new(),
            noise: Vec::new(),
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            first: true,
            finished: false,
        })
    }

    pub(super) fn push(
        &mut self,
        new: &[f32],
        last: bool,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        if self.finished && new.is_empty() {
            return Ok(());
        }
        self.finished = last;
        self.mel.extend_from_slice(new);
        if self.mel.is_empty() {
            return Ok(());
        }
        let frames = self.mel.len() / MEL;
        let pitch_frames = frames - if last { 0 } else { F0_RIGHT };
        let needed = pitch_frames * HOP * HARMONICS;
        if self.noise.len() < needed {
            let start = self.noise.len();
            self.noise.resize(needed, 0.);
            for value in &mut self.noise[start..] {
                *value = self.rng.gen();
            }
        }
        let prefix = channels(&self.mel);
        let mut pcm =
            self.stream
                .push_until(&self.hift, &prefix, last, &self.noise, self.pool, cancel)?;
        if self.first && !pcm.is_empty() {
            self.first = false;
            if !last {
                let mut padded = vec![0.0; ZERO_PREFIX];
                padded.extend_from_slice(&pcm);
                pcm = padded;
            }
        }
        if !pcm.is_empty() {
            emit(&pcm)?;
        }
        Ok(())
    }
}

fn channels(mel: &[f32]) -> Vec<f32> {
    (0..MEL)
        .flat_map(|channel| mel.chunks_exact(MEL).map(move |frame| frame[channel]))
        .collect()
}
