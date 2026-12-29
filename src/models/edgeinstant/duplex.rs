//! Frame clock, state estimation, endpoint and interruption policy.
//! The monitor and reply use separate Thinker sessions. Neither owns a socket.
use super::{media, net::Result, state, voice::Session, Voice};
use crate::{
    core::tensor::load_f32_tensor,
    models::{hybrid::HybridTextModel, qwen35::trunk::HybridSession},
    ops::{
        generation_runtime::{GeneratedText, GenerationRequest, TokenSink},
        vec_add_into,
    },
};

pub(crate) const FRAME: usize = 2560;
const WINDOW: usize = 24 * FRAME;
const DEPTH: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Trigger {
    Endpoint,
    Interrupt,
    BeforePlayback,
    Backchannel(&'static str),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Answer,
    Listen,
    Ignore,
    Yield,
    Continue,
}
impl Action {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Answer => "answer",
            Self::Listen => "listen",
            Self::Ignore => "ignore",
            Self::Yield => "yield",
            Self::Continue => "continue",
        }
    }
}
fn choose(p: [f32; 3], playing: bool) -> Action {
    match (playing, argmax(&p)) {
        (false, 0) if p[0] >= 0.548 => Action::Answer,
        (false, 0 | 1) => Action::Listen,
        (true, 0) => Action::Yield,
        (true, 1) => Action::Continue,
        _ => Action::Ignore,
    }
}
fn argmax(p: &[f32]) -> usize {
    (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading {
    pub scores: [f32; 8],
    pub playing: bool,
    pub since: usize,
    pub silence: usize,
    pub frame: usize,
}
impl Reading {
    pub(crate) fn speaking(self) -> bool {
        matches!(argmax(&self.scores[..6]), 1 | 4)
    }
    fn endpoint(self) -> f32 {
        self.scores[0] + self.scores[2]
    }
}
#[derive(Default)]
pub(crate) struct Detector {
    previous: Option<Reading>,
    open: bool,
    onset: Option<usize>,
    decision: Option<usize>,
    backchannel: Option<usize>,
}
impl Detector {
    /// Keep the audio from onset (including pre-roll). While idle only the
    /// last three frames can be included in a future utterance.
    pub(crate) fn retain_from(&self, frame: usize) -> usize {
        self.onset.unwrap_or_else(|| (frame + 1).saturating_sub(3))
    }
    pub(crate) fn reset_turn(&mut self) {
        self.onset = None;
        self.decision = None;
        self.previous = None;
        self.open = false;
    }
    pub(crate) fn observe(
        &mut self,
        now: Reading,
        reply: bool,
        played: bool,
    ) -> (Option<(bool, usize)>, Option<Trigger>) {
        if now.speaking() {
            // Keep the full interval since the previous observation when a
            // busy monitor consumed several microphone frames at once.
            let first = self.previous.map_or(0, |p| p.frame + 1);
            self.onset.get_or_insert((first + 1).saturating_sub(3));
            self.decision = None;
        }
        let Some(prev) = self.previous.replace(now) else {
            return (None, None);
        };
        let edge = if prev.speaking() == now.speaking() && now.speaking() != self.open {
            self.open = !self.open;
            Some((self.open, prev.frame))
        } else {
            None
        };
        let trigger = if reply {
            if !played && !now.playing && now.speaking() && prev.speaking() {
                Some(Trigger::BeforePlayback)
            } else if now.playing && now.scores[4] >= 0.7 {
                Some(Trigger::Interrupt)
            } else {
                None
            }
        } else if let Some(start) = self.onset {
            if prev.endpoint().min(now.endpoint()) >= 0.55
                && self.decision.is_none_or(|last| now.frame >= last + 3)
            {
                self.decision = Some(now.frame);
                Some(Trigger::Endpoint)
            } else if !now.playing
                && now.frame + 1 >= start + 8
                && self.backchannel.is_none_or(|last| now.frame >= last + 38)
                && argmax(&now.scores[..6]) == 1
                && now.scores[6] >= 0.5
            {
                self.backchannel = Some(now.frame);
                Some(Trigger::Backchannel(if now.scores[7] >= 0.5 {
                    "Mm-hm."
                } else {
                    "嗯。"
                }))
            } else {
                None
            }
        } else {
            None
        };
        (edge, trigger)
    }
}

pub(crate) struct MicrophoneFrame {
    pub samples: Vec<f32>,
    pub playing: bool,
    pub reset: bool,
    pub automatic: bool,
}

impl Voice {
    pub(super) fn prefix_model(&self, depth: usize) -> Result<HybridTextModel<'_>> {
        let mut trunk = super::thinker(self.opts.source.as_ref())?;
        trunk.config.n_layer = depth;
        trunk.config.is_recurrent.truncate(depth);
        trunk.layers.truncate(depth);
        Ok(HybridTextModel::Qwen35(trunk))
    }

    /// Run on one worker. Each read samples playback at microphone capture time.
    pub(crate) fn monitor(
        &self,
        mut read: impl FnMut() -> Option<Vec<MicrophoneFrame>>,
        mut emit: impl FnMut(Reading) -> bool,
    ) -> Result<()> {
        #[cfg(feature = "parity-trace")]
        let _trace = super::outer_trace_scope();
        let mut model = self.prefix_model(DEPTH)?;
        let mut session = HybridSession::new_for_features(
            &mut model,
            52,
            52,
            self.opts.pool.clone(),
            self.opts.compute,
            self.opts.kv_format,
        )?;
        let mut window = vec![0.; WINDOW];
        let mut mel = crate::ops::audio::frontend::RollingMel::default();
        let (mut frame, mut silence, mut last) = (0usize, 0, None);
        while let Some(batch) = read() {
            // If work backed up, roll every captured frame into the window
            // before classifying the latest one. The audio itself is retained.
            let playing = batch.last().ok_or("Empty microphone batch")?.playing;
            let advance = batch.len() * (FRAME / crate::ops::audio::frontend::HOP);
            for input in batch {
                if input.samples.len() != FRAME || !input.samples.iter().all(|x| x.is_finite()) {
                    return Err("Expected 160 ms of 16 kHz mono audio".into());
                }
                if input.reset {
                    window.fill(0.);
                    last = None;
                    silence = 0;
                }
                window.copy_within(FRAME.., 0);
                window[WINDOW - FRAME..].copy_from_slice(&input.samples);
                if input.playing {
                    last = Some(frame);
                }
                frame += 1;
            }
            let since = last.map(|x| frame - 1 - x);
            let scores = self.read_state(
                &mut session,
                &window,
                playing,
                since.unwrap_or(0),
                Some((&mut mel, advance)),
            )?;
            silence = if scores[0] + scores[2] >= 0.5 {
                silence + 1
            } else {
                0
            };
            if !emit(Reading {
                frame: frame - 1,
                scores,
                playing,
                silence,
                since: since.unwrap_or(50),
            }) {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn read_state(
        &self,
        session: &mut Session<'_, '_>,
        window: &[f32],
        playing: bool,
        since: usize,
        cache: Option<(&mut crate::ops::audio::frontend::RollingMel, usize)>,
    ) -> Result<[f32; 8]> {
        let s = self
            .opts
            .mmproj
            .as_deref()
            .ok_or("EdgeInstant microphone requires --mmproj")?;
        if window.len() != WINDOW {
            return Err("Expected a 24-frame microphone window".into());
        }
        #[cfg(feature = "vulkan")]
        let stage = || {
            (self.opts.compute != crate::compute::ComputePolicy::Cpu).then(|| self.schedule.enter())
        };
        let vectors = self.encode_rolling(s, window, 48, cache)?;
        let mut embeds = session.embed_tokens(&[248045, 846, 198, 248070])?;
        vec_add_into(
            &load_f32_tensor(s, "audio_special.weight", &[2048, 3])?[..2048],
            &mut embeds[3 * 2048..],
        );
        embeds.extend(vectors);
        let positions: [_; 52] = std::array::from_fn(|p| [p, p, p, 0]);
        // The short state head belongs to the same tick as the Thinker.
        // Do not queue it behind a third PCM frame.
        #[cfg(feature = "vulkan")]
        let _turn = stage();
        let rows = session.independent_rows(&embeds, &positions)?;
        let hidden = &rows[4 * 2048..];
        let net = self.net();
        #[cfg(feature = "vulkan")]
        let lease = self.encoder.acquire(self.opts.compute, false)?;
        #[cfg(feature = "vulkan")]
        let net = super::net::Net {
            device: lease.graph.as_ref(),
            ..net
        };
        let probs = state::acoustic(net, hidden, playing, since)?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "edgeinstant.microphone",
            None,
            &[8],
            &probs,
        ));
        Ok(probs)
    }

    pub(crate) fn candidate(&self, turn: &Turn, reading: Reading) -> Result<(Action, [f32; 3])> {
        #[cfg(feature = "parity-trace")]
        let _trace = super::outer_trace_scope();
        let inputs = self.conversation(&turn.history, turn.limit)?;
        let plan = media::Plan::new(&self.opts, &inputs, &turn.audio)?;
        let clip = plan.last_clip().ok_or("Expected a microphone turn")?;
        // The final tap is the input of the zero-based layer 12.
        // Layers 13..24 cannot contribute to a turn decision.
        let mut model = self.prefix_model(13)?;
        let mut embeddings = model.trunk().embed_tokens(&plan.ids)?;
        plan.inject(&self.opts, &turn.audio, &mut embeddings, Some(self))?;
        let mut session = self.decision.lease(
            &mut model,
            &self.opts.source,
            super::runtime::cache_capacity(&self.opts, plan.ids.len()),
            self.opts.prefill_batch_size,
            self.opts.pool.clone(),
            self.opts.compute,
            self.opts.kv_format,
            crate::models::qwen35::trunk::session::resident::Output::Features,
        )?;
        session.enable_streaming()?;
        session.enable_hidden_rows(&[8, 10, 12])?;
        let mut hidden = vec![0.; 9 * 2048];
        // Take all three taps from their containing physical chunk. Do not
        // split a full batch at the first and last audio positions.
        let taps = [plan.ids.len() - 1, clip.end - 1, clip.start];
        let batch = session.capture_batch_size();
        for start in (0..plan.ids.len()).step_by(batch) {
            let end = (start + batch).min(plan.ids.len());
            session.step_features(
                &embeddings[start * 2048..end * 2048],
                &plan.positions[start..end],
            )?;
            for (slot, pos) in taps.into_iter().enumerate() {
                if !(start..end).contains(&pos) {
                    continue;
                }
                for layer in 0..3 {
                    let offset = (slot * 3 + layer) * 2048;
                    hidden[offset..offset + 2048]
                        .copy_from_slice(session.captured_row(layer, end - 1 - pos)?);
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "edgeinstant.candidate",
            None,
            &[3, 3, 2048],
            &hidden,
        ));
        let net = self.net();
        #[cfg(feature = "vulkan")]
        let lease = self.encoder.acquire(self.opts.compute, false)?;
        #[cfg(feature = "vulkan")]
        let net = super::net::Net {
            device: lease.graph.as_ref(),
            ..net
        };
        let p = state::decision(
            net,
            &hidden,
            &reading.scores,
            reading.playing,
            reading.silence,
            reading.since,
        )?;
        Ok((choose(p, reading.playing), p))
    }

    pub(crate) fn answer(
        &self,
        turn: &Turn,
        sink: &mut dyn TokenSink,
        emit: &mut (dyn FnMut(&[f32], usize) -> bool + Send),
    ) -> Result<GeneratedText> {
        let mut request: GenerationRequest = self.conversation(&turn.history, turn.limit)?;
        request.sampling.temperature = 0.;
        #[cfg(all(feature = "vulkan", target_os = "macos", target_arch = "aarch64"))]
        if self.opts.compute == crate::compute::ComputePolicy::Auto
            && self
                .opts
                .compute
                .context()
                .map_err(|e| e.to_string())?
                .is_some_and(|c| c.device_name().starts_with("Apple M"))
        {
            return self.concurrent_reply(&request, &turn.audio, sink, emit);
        }
        self.reply(&request, &turn.audio, sink, emit)
    }
}

pub(crate) struct Turn {
    history: Vec<String>,
    audio: Vec<Vec<f32>>,
    limit: usize,
}
impl Turn {
    pub(crate) fn new(history: &[(Vec<f32>, String)], input: &[f32], limit: usize) -> Self {
        let (mut audio, history): (Vec<_>, Vec<_>) = history.iter().cloned().unzip();
        audio.push(input.to_vec());
        Self {
            history,
            audio,
            limit,
        }
    }
}

#[cfg(test)]
mod detector_tests {
    use super::*;
    fn reading(frame: usize, class: usize) -> Reading {
        let mut scores = [0.; 8];
        scores[class] = 1.;
        Reading {
            frame,
            scores,
            playing: class == 4,
            since: 0,
            silence: 0,
        }
    }
    #[test]
    fn endpoint_requires_onset_two_readings_and_interval() {
        let mut d = Detector::default();
        let mut read = |i, c| d.observe(reading(i, c), false, false);
        assert_eq!(read(0, 0), (None, None));
        assert_eq!(read(1, 0), (None, None));
        read(2, 1);
        assert_eq!(read(3, 1), (Some((true, 2)), None));
        assert_eq!(read(4, 2), (None, None));
        assert_eq!(read(5, 0), (Some((false, 4)), Some(Trigger::Endpoint)));
        assert_eq!(read(6, 0), (None, None));
        assert_eq!(read(8, 0), (None, Some(Trigger::Endpoint)));
    }
    #[test]
    fn silence_preserves_only_preroll_and_speech_keeps_onset() {
        let mut d = Detector::default();
        for i in 0..160 {
            d.observe(reading(i, 0), false, false);
            assert_eq!(d.retain_from(i), (i + 1).saturating_sub(3));
        }
        d.observe(reading(160, 1), false, false);
        d.observe(reading(161, 1), false, false);
        assert_eq!(d.retain_from(161), 158);
        d.reset_turn();
        assert_eq!(d.retain_from(180), 178);
        d.observe(reading(180, 0), false, false);
        d.observe(reading(190, 1), false, false);
        assert_eq!(d.retain_from(190), 179);
        assert_eq!(
            d.observe(reading(201, 1), false, false).0,
            Some((true, 190))
        );
    }
    #[test]
    fn playback_changes_both_trigger_and_decision() {
        let mut d = Detector::default();
        d.observe(reading(0, 1), true, false);
        assert_eq!(
            d.observe(reading(1, 1), true, false).1,
            Some(Trigger::BeforePlayback)
        );
        assert_eq!(
            d.observe(reading(2, 4), true, true).1,
            Some(Trigger::Interrupt)
        );
        assert_eq!(choose([0.54, 0.34, 0.12], false), Action::Listen);
        assert_eq!(choose([0.54, 0.34, 0.12], true), Action::Yield);
        assert_eq!(choose([0.6, 0.3, 0.1], false), Action::Answer);
    }
}

#[derive(Default)]
pub(crate) struct Playback {
    pub(crate) text: String,
    pub(crate) ends: Vec<usize>,
    pub(crate) ack: usize,
    pub(crate) done: bool,
}
impl Playback {
    pub(crate) fn acknowledge(&mut self, seq: usize) -> Result<()> {
        if seq == 0 || seq <= self.ack || seq > self.ends.len() {
            return Err("ACK must advance to an emitted frame".into());
        }
        self.ack = seq;
        Ok(())
    }
    pub(crate) fn heard(&self) -> &str {
        let end = if self.ack == 0 {
            0
        } else {
            self.ends[self.ack - 1]
        };
        self.text.get(..end).unwrap_or("")
    }
    pub(crate) fn complete(&self) -> bool {
        self.done && self.ack == self.ends.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ack_cannot_commit_future_or_unheard_text() {
        let mut p = Playback {
            text: "你好".into(),
            ends: vec![0, 3, 6],
            ..Default::default()
        };
        assert_eq!(p.heard(), "");
        assert!(p.acknowledge(0).is_err());
        assert!(p.acknowledge(4).is_err());
        p.acknowledge(2).unwrap();
        assert_eq!(p.heard(), "你");
        assert!(p.acknowledge(2).is_err());
        assert!(p.acknowledge(1).is_err());
        p.done = true;
        assert!(!p.complete());
        p.acknowledge(3).unwrap();
        assert!(p.complete());
        assert_eq!(p.heard(), "你好");
    }
}
