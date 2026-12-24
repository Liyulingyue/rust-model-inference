//! The song's timeline: the windows, the overlap and the published audio.
//!
//! The upstream's default recipe is **streaming**: the song is cut into
//! windows of 768 frames with a 256-frame overlap, every window is
//! denoised on its own, and the windows' audio is blended where they
//! overlap so that the published sound never moves
//! (`acemusic/timeline.py`).
//!
//! This module is that timeline: which window comes next, which latents
//! the window before left behind, and how much of the window's audio can
//! be published before the next window arrives.

/// The frames of context a window keeps: the overlap with the window
/// before.
pub const CONTEXT: usize = 256;

/// The frames a window advances by.
pub const HOP: usize = 512;

/// The frames of the longest window.
pub const WINDOW_FRAMES: usize = CONTEXT + HOP;

/// The music tokens one second of music carries.
pub const FRAME_RATE: usize = 25;

/// The waveform's sample rate.
pub const SAMPLE_RATE: usize = 48_000;

/// The samples one latent frame carries.
pub const SAMPLES_PER_FRAME: usize = SAMPLE_RATE / FRAME_RATE;

/// The latent's width.
pub const LATENT_DIM: usize = 128;

/// One window of the song.
///
/// `start` and `end` are the window's frame range, `overlap` is the number
/// of frames it shares with the window before, and `redo` is the number of
/// frames at the end of the overlap the DiT writes again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// The window's first frame.
    pub start: usize,
    /// The window's last frame, exclusive.
    pub end: usize,
    /// The frames the window shares with the window before.
    pub overlap: usize,
    /// The frames at the end of the overlap the DiT writes again.
    pub redo: usize,
    /// Whether the window is the song's last one.
    pub final_: bool,
}

impl Window {
    /// The frames the window keeps from the window before.
    ///
    /// Those frames are locked: the DiT may not change them, so the audio
    /// published for them never moves.
    pub fn locked(&self) -> usize {
        self.overlap - self.redo
    }

    /// The sample boundary that is safe to publish before the next window
    /// arrives.
    pub fn stable_pcm_end(&self) -> usize {
        let frames = if self.final_ {
            self.end
        } else {
            self.end.saturating_sub(CONTEXT)
        };
        frames * SAMPLES_PER_FRAME
    }
}

/// The song's timeline.
///
/// The timeline keeps the latents the windows have agreed on, the audio
/// that has been published, and the audio that is still waiting for the
/// next window.
#[derive(Debug, Clone)]
pub struct Timeline {
    /// The latents the windows have agreed on.
    latent: Vec<f32>,
    /// The samples that have been published.
    committed: usize,
    /// The audio that is waiting for the next window: interleaved stereo.
    pending: Vec<f32>,
    /// The frames the DiT writes again at the end of every overlap.
    redo: usize,
    /// Whether every window has the same length.
    ///
    /// The upstream's `fixed_window`: the window is `WINDOW_FRAMES` long
    /// from the window before's start, instead of advancing by the hop.
    fixed_window: bool,
}

impl Timeline {
    /// A timeline whose windows write `redo` frames again.
    pub fn new(redo: usize) -> Self {
        Self {
            latent: Vec::new(),
            committed: 0,
            pending: Vec::new(),
            redo,
            fixed_window: false,
        }
    }

    /// A timeline whose windows all have the same length.
    pub fn fixed_window(redo: usize) -> Self {
        Self {
            fixed_window: true,
            ..Self::new(redo)
        }
    }

    /// The frames the song has so far.
    pub fn frames(&self) -> usize {
        self.latent.len() / LATENT_DIM
    }

    /// The samples that have been published.
    pub fn committed(&self) -> usize {
        self.committed
    }

    /// The latents the windows have agreed on.
    pub fn latents(&self) -> &[f32] {
        &self.latent
    }

    /// The next window, if there is one.
    ///
    /// `available` is the number of frames the language model has written
    /// so far and `closed` says whether the song is over.  A window waits
    /// for the whole hop unless the song ended.
    pub fn next_window(&self, available: usize, closed: bool) -> Option<Window> {
        let previous = self.frames();
        if available <= previous {
            return None;
        }
        let overlap = previous.min(CONTEXT);
        // The first window is the context alone; the later ones advance by
        // the hop.  A fixed timeline's windows all have the same length.
        let target = if self.fixed_window {
            previous - overlap + WINDOW_FRAMES
        } else if previous > 0 {
            previous + HOP
        } else {
            CONTEXT
        };
        if !closed && available < target {
            return None;
        }
        let end = available.min(target);
        let redo = overlap.min(self.redo);
        Some(Window {
            start: previous - overlap,
            end,
            overlap,
            redo,
            final_: closed && end == available,
        })
    }

    /// The latents the window before left behind.
    ///
    /// They are the window's reference: the DiT keeps its locked frames and
    /// writes the rest again.
    pub fn reference(&self, window: &Window) -> Vec<f32> {
        let start = window.start * LATENT_DIM;
        let end = start + window.overlap * LATENT_DIM;
        self.latent[start..end.min(self.latent.len())].to_vec()
    }

    /// Take a window's latents into the timeline, without its audio.
    ///
    /// The upstream's `accept` takes the latents and the audio in one step,
    /// but the latents do not depend on the audio -- and the upstream's own
    /// DiT and decoder are separate workers, so the two halves are separate
    /// there too.
    pub fn accept_latents(&mut self, window: &Window, latent: &[f32]) -> Result<(), String> {
        if self.frames() != window.start + window.overlap {
            return Err("stale DiT window".into());
        }
        let length = window.end - window.start;
        if latent.len() != length * LATENT_DIM {
            return Err("the window's latents do not match its frame count".into());
        }
        // The upstream checks that the locked rows came through unchanged.
        let locked = window.locked() * LATENT_DIM;
        if locked > 0 && latent[..locked] != self.reference(window)[..locked] {
            return Err("the locked prefix changed".into());
        }
        self.latent.truncate(window.start * LATENT_DIM);
        self.latent.extend_from_slice(latent);
        Ok(())
    }

    /// Take a window's audio into the timeline and publish the stable part.
    ///
    /// The audio the window published before is blended with the audio that
    /// is still waiting, so the overlap is written once.  The return value
    /// is the sample the published audio starts at and the audio itself.
    pub fn accept_audio(
        &mut self,
        window: &Window,
        pcm: &[f32],
    ) -> Result<(usize, Vec<f32>), String> {
        let length = window.end - window.start;
        if pcm.len() != length * SAMPLES_PER_FRAME * 2 {
            return Err("the window's audio does not match its frame count".into());
        }
        // The samples of this window that have been published already.
        let skip = self
            .committed
            .saturating_sub(window.start * SAMPLES_PER_FRAME)
            * 2;
        let mut continuation = pcm[skip.min(pcm.len())..].to_vec();
        // The audio that is still waiting is blended with the window's, over
        // the overlap.
        let fade = self.pending.len().min(continuation.len());
        if fade > 0 {
            let samples = fade / 2;
            for index in 0..samples {
                // The upstream's `fade_weights`: a line from zero to one
                // over the fade.  A fade of one sample is all zero.
                let weight = if samples > 1 {
                    index as f32 / (samples - 1) as f32
                } else {
                    0.0
                };
                for channel in 0..2 {
                    let old = self.pending[index * 2 + channel];
                    let new = continuation[index * 2 + channel];
                    continuation[index * 2 + channel] = (1.0 - weight) * old + weight * new;
                }
            }
        }
        // Only the samples that no later window can change are published.
        let published = window
            .stable_pcm_end()
            .saturating_sub(self.committed)
            .min(continuation.len() / 2);
        let count = published * 2;
        let begin = self.committed;
        self.committed += count / 2;
        self.pending = continuation[count..].to_vec();
        Ok((begin, continuation[..count].to_vec()))
    }

    /// The audio that is still waiting, released at the end of the song.
    pub fn finish(&mut self) -> (usize, Vec<f32>) {
        let begin = self.committed;
        let tail = std::mem::take(&mut self.pending);
        self.committed += tail.len() / 2;
        (begin, tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window's latents, filled with one value.
    fn render(window: &Window, value: f32, overlap: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let length = window.end - window.start;
        let mut latent = vec![value; length * LATENT_DIM];
        let locked = window.locked();
        for row in 0..locked {
            for channel in 0..LATENT_DIM {
                latent[row * LATENT_DIM + channel] = overlap[row * LATENT_DIM + channel];
            }
        }
        let pcm = vec![value; length * SAMPLES_PER_FRAME * 2];
        (latent, pcm)
    }

    #[test]
    fn the_live_sequence_follows_the_upstream() {
        let mut flow = Timeline::new(16);
        let mut emitted = Vec::new();
        for (available, expected) in [(256, (0, 256)), (768, (0, 768)), (1280, (512, 1280))] {
            let window = flow.next_window(available, false).unwrap();
            assert_eq!((window.start, window.end), expected);
            let (latent, pcm) = render(
                &window,
                emitted.len() as f32 + 1.0,
                &flow.reference(&window),
            );
            flow.accept_latents(&window, &latent).unwrap();
            let (index, audio) = flow.accept_audio(&window, &pcm).unwrap();
            assert_eq!(
                index,
                emitted
                    .iter()
                    .map(|chunk: &Vec<f32>| chunk.len() / 2)
                    .sum::<usize>()
            );
            emitted.push(audio);
        }
        let (index, tail) = flow.finish();
        assert_eq!(
            index,
            emitted
                .iter()
                .map(|chunk: &Vec<f32>| chunk.len() / 2)
                .sum::<usize>()
        );
        assert_eq!(index + tail.len() / 2, 1280 * SAMPLES_PER_FRAME - 0);
        // The second window's audio starts where the first one's stopped.
        assert_eq!(emitted[1][0], 1.0);
        assert_eq!(*emitted[1].last().unwrap(), 2.0);
    }

    /// The upstream's own fixed-window sequence.
    ///
    /// `src/tests/test_timeline.py` in the upstream: the windows are 768
    /// frames long, the last one ends at the song's end, and the audio
    /// that is published adds up to the song's samples.
    #[test]
    fn the_fixed_windows_preserve_the_hop_and_trim_the_tail() {
        let mut flow = Timeline::fixed_window(16);
        assert!(flow.next_window(766, false).is_none());
        let mut position = 0usize;
        for (available, closed, expected) in [
            (768, false, (0, 768)),
            (1280, false, (512, 1280)),
            (1301, true, (1024, 1301)),
        ] {
            let window = flow.next_window(available, closed).unwrap();
            assert_eq!((window.start, window.end), expected);
            let (latent, pcm) = render(&window, 1.0, &flow.reference(&window));
            flow.accept_latents(&window, &latent).unwrap();
            let (start, audio) = flow.accept_audio(&window, &pcm).unwrap();
            assert_eq!(start, position);
            position += audio.len() / 2;
        }
        assert_eq!(position, 1301 * SAMPLES_PER_FRAME);
        assert!(flow.pending.is_empty());
    }

    #[test]
    fn the_bridge_blends_the_overlap() {
        let mut flow = Timeline::fixed_window(16);
        let first = flow.next_window(768, false).unwrap();
        let (latent, _) = render(&first, 0.0, &flow.reference(&first));
        let pcm = vec![0.0f32; 768 * SAMPLES_PER_FRAME * 2];
        flow.accept_latents(&first, &latent).unwrap();
        let (_, published) = flow.accept_audio(&first, &pcm).unwrap();
        // Only the stable part of the first window is published.
        assert_eq!(published.len() / 2, 512 * SAMPLES_PER_FRAME);

        let window = flow.next_window(900, true).unwrap();
        assert_eq!((window.start, window.locked(), window.redo), (512, 240, 16));
        let (latent, _) = render(&window, 1.0, &flow.reference(&window));
        let pcm = vec![1.0f32; (window.end - window.start) * SAMPLES_PER_FRAME * 2];
        flow.accept_latents(&window, &latent).unwrap();
        let (start, published) = flow.accept_audio(&window, &pcm).unwrap();
        assert_eq!(start, 512 * SAMPLES_PER_FRAME);
        // The overlap is written once: the fade from the old audio to the
        // new one.
        let fade = 256 * SAMPLES_PER_FRAME;
        assert!((published[0] - 0.0).abs() < 1e-6, "{}", published[0]);
        assert!(
            published[fade * 2 - 1] > 0.999,
            "{}",
            published[fade * 2 - 1]
        );
        assert_eq!(flow.committed(), 900 * SAMPLES_PER_FRAME);
    }

    #[test]
    fn a_short_song_is_one_window() {
        let mut flow = Timeline::new(32);
        assert!(flow.next_window(199, false).is_none());
        let window = flow.next_window(199, true).unwrap();
        assert_eq!((window.start, window.end, window.final_), (0, 199, true));
        let (latent, pcm) = render(&window, 1.0, &flow.reference(&window));
        flow.accept_latents(&window, &latent).unwrap();
        let (_, audio) = flow.accept_audio(&window, &pcm).unwrap();
        assert_eq!(audio.len() / 2, 199 * SAMPLES_PER_FRAME);
    }

    #[test]
    fn the_window_waits_for_the_whole_hop() {
        let flow = Timeline::new(16);
        assert!(flow.next_window(100, false).is_none());
        assert!(flow.next_window(255, false).is_none());
        let window = flow.next_window(256, false).unwrap();
        assert_eq!((window.start, window.end), (0, 256));
        assert_eq!(window.overlap, 0);
        assert_eq!(window.redo, 0);
        assert!(!window.final_);
    }

    /// The fade's weights are the upstream's, bit for bit.
    ///
    /// The upstream's `fade_weights` is `np.linspace(0, 1, samples,
    /// dtype=np.float32)`, and numpy computes it in float64 and casts.  The
    /// engine's own arithmetic is float32 throughout, so the weights have to
    /// land on the same float32 values -- the values below are numpy's own,
    /// for the fade the 300-frame song uses (the overlap's 256 frames).
    #[test]
    fn the_fade_weights_are_numpy_s_linspace() {
        let samples = 256 * SAMPLES_PER_FRAME;
        // numpy's `np.linspace(0, 1, 491520, dtype=np.float32)`.
        let expected = [
            (0usize, 0x0000_0000u32),
            (1, 0x3608_889b),
            (2, 0x3688_889b),
            (12345, 0x3ccd_c01b),
            (245760, 0x3f00_0011),
            (491518, 0x3f7f_ffde),
            (491519, 0x3f80_0000),
        ];
        for (index, bits) in expected {
            let weight = if samples > 1 {
                index as f32 / (samples - 1) as f32
            } else {
                0.0
            };
            assert_eq!(
                weight.to_bits(),
                bits,
                "the weight at {index} differs from numpy's"
            );
        }
    }
}
