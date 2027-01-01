//! Explicit MiniCPM-o streaming units. The LLM consumes the next microphone
//! second even while the previous unit is being rendered to speech.
use super::{
    audio::AudioStream,
    conversation::{feed, text_token, VoiceEngine, TTS_BOS},
    speech::{Stream, Talker, CHUNK},
    video, IMAGE, QUERIES, WIDTH,
};
use crate::models::qwen3::Qwen3Session;
use crate::ops::{argmax, softmax_inplace};
use rand::{Rng, SeedableRng};
use std::collections::{HashSet, VecDeque};

pub(crate) const SAMPLES: usize = 16000;
const UNIT: u32 = 151683;
const END_UNIT: u32 = 151684;
const LISTEN: u32 = 151705;
const TURN_END: u32 = 151717;
const CHUNK_END: u32 = 151718;
const SPEECH_END: u32 = 151721;
const TTS_PAD: u32 = 151722;
const LIMIT: usize = 20;
// Two unit markers, ten audio embeddings and space to close an interrupted turn.
const UNIT_BUDGET: usize = 2 + 10 + LIMIT + 1;

pub(crate) struct Chunk {
    ids: Vec<u32>,
    hidden: Vec<f32>,
    pub end: bool,
}

impl Chunk {
    pub(crate) fn text_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.ids.iter().copied().filter(|&id| id < 151643)
    }

    pub(crate) fn render(
        &self,
        talker: &mut Talker<'_>,
        stream: &mut Stream<'_>,
        first: bool,
        temperature: f32,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut codes = Vec::with_capacity(CHUNK);
        talker.generate(
            &self.ids,
            &self.hidden,
            Some(self.end),
            temperature,
            CHUNK,
            cancel,
            &mut |block| {
                codes.extend_from_slice(block);
                Ok(())
            },
        )?;
        stream.decode(&codes, self.end, first, cancel, emit)
    }
}

pub(crate) struct Decision {
    pub tokens: Vec<u32>,
    pub speech: Option<Chunk>,
}

struct Unit {
    ids: Vec<u32>,
    rows: Vec<f32>,
}

pub(crate) struct Session<'a> {
    engine: &'a VoiceEngine,
    decoder: Qwen3Session<'a>,
    microphone: AudioStream,
    prefix: usize,
    units: VecDeque<Unit>,
    forbidden: &'a [u32],
    recent: VecDeque<u32>,
    speaking: bool,
    pending_suffix: Option<[u32; 2]>,
    temp: f32,
    rng: rand::rngs::StdRng,
}

impl<'a> Session<'a> {
    pub(crate) fn new(
        engine: &'a VoiceEngine,
        reference: Option<&[f32]>,
        temp: f32,
        seed: u64,
    ) -> Result<Self, String> {
        if engine.audio.is_none() {
            return Err("Duplex requires --audio-mmproj".into());
        }
        let clips: Vec<_> = reference.iter().map(|pcm| pcm.to_vec()).collect();
        let prefill = engine.input(
            engine.reference_prefix(reference, true),
            &clips,
            &[],
            None,
            engine.capacity.saturating_sub(UNIT_BUDGET),
        )?;
        let mut decoder = engine.session()?;
        decoder.prefill(&prefill.as_input(), 32, false)?;
        Ok(Self {
            engine,
            decoder,
            microphone: AudioStream::default(),
            prefix: prefill.tokens.len(),
            units: VecDeque::new(),
            forbidden: engine
                .forbidden
                .as_deref()
                .ok_or("Missing MiniCPM-o duplex token mask")?,
            recent: VecDeque::new(),
            speaking: false,
            pending_suffix: None,
            temp,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
        })
    }

    fn make_room(&mut self, needed: usize, cancel: &dyn Fn() -> bool) -> Result<(), String> {
        let high = self.engine.capacity.min(8000);
        if self.prefix + needed > high {
            return Err("MiniCPM-o duplex unit exceeds context".into());
        }
        let mut length =
            self.decoder.kv_state.seq_len + 2 * usize::from(self.pending_suffix.is_some());
        if length + needed <= high {
            return Ok(());
        }
        // Retain complete units and their original input rows. After moving
        // them the decoder must recompute the rotary positions.
        while length + needed > high * 3 / 4 {
            let Some(unit) = self.units.pop_front() else {
                break;
            };
            length -= unit.ids.len();
        }
        self.decoder.truncate_kv(self.prefix)?;
        self.pending_suffix = None;
        for unit in &self.units {
            if cancel() {
                return Err("duplex cancelled".into());
            }
            feed(&mut self.decoder, &unit.ids, Some(&unit.rows), false)?;
        }
        Ok(())
    }

    pub(crate) fn interrupt(&mut self) -> Result<(), String> {
        if !self.speaking {
            return Ok(());
        }
        self.speaking = false;
        // Close the interrupted unit in both the live cache and the
        // replay buffer. Otherwise the next silent unit continues its text.
        let unit = self.units.back_mut().ok_or("Missing interrupted unit")?;
        let remove = 2;
        let suffix = [TURN_END, CHUNK_END, END_UNIT];
        if self.pending_suffix.take().is_none() {
            self.decoder
                .truncate_kv(self.decoder.kv_state.seq_len - remove)?;
        }
        feed(&mut self.decoder, &suffix, None, false)?;
        unit.ids.truncate(unit.ids.len() - remove);
        unit.rows.truncate(unit.ids.len() * WIDTH);
        unit.ids.extend(suffix);
        unit.rows.extend(self.engine.llm.embed_tokens(&suffix)?);
        Ok(())
    }

    pub(crate) fn step(
        &mut self,
        pcm: &[f32],
        frame: Option<&image::RgbImage>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Decision, String> {
        self.make_room(
            UNIT_BUDGET + usize::from(frame.is_some()) * (QUERIES + 2),
            cancel,
        )?;
        // The last two markers need no logits. On a resident decoder put
        // them in the next prefill to save an entire pass over the weights.
        let mut ids = self
            .pending_suffix
            .take()
            .map(Vec::from)
            .unwrap_or_default();
        let carried = ids.len();
        ids.push(UNIT);
        let mut rows = self.engine.llm.embed_tokens(&ids)?;
        if let Some(frame) = frame {
            let vision = self
                .engine
                .vision
                .as_deref()
                .ok_or("Duplex frames require --mmproj")?;
            ids.push(IMAGE);
            ids.extend(std::iter::repeat_n(0, QUERIES));
            ids.push(IMAGE + 1);
            rows.extend(self.engine.llm.embed_tokens(&[IMAGE])?);
            rows.extend(video::encode_frame(vision, frame, &self.engine.llm.pool)?);
            rows.extend(self.engine.llm.embed_tokens(&[IMAGE + 1])?);
        }
        let source = self
            .engine
            .audio
            .as_deref()
            .ok_or("Missing audio projector")?;
        let mic = self
            .microphone
            .append(source, &self.engine.llm.pool, pcm, cancel)?;
        if mic.len() != 10 * WIDTH {
            return Err("Invalid MiniCPM-o microphone projection".into());
        }
        ids.extend([0; 10]);
        rows.extend(mic);
        feed(&mut self.decoder, &ids, Some(&rows), true)?;
        if carried != 0 {
            ids.drain(..carried);
            rows.drain(..carried * WIDTH);
        }
        let mut chunk = Chunk {
            ids: vec![],
            hidden: vec![],
            end: false,
        };
        let mut tokens = Vec::new();
        for j in 0..LIMIT {
            if cancel() {
                return Err("duplex cancelled".into());
            }
            let mut id = if j + 1 == LIMIT {
                CHUNK_END
            } else {
                sample(
                    &mut self.decoder.scratch.logits,
                    &mut self.recent,
                    self.forbidden,
                    self.temp,
                    &mut self.rng,
                )
            };
            if id == LISTEN && self.speaking {
                id = TTS_BOS
            }
            tokens.push(id);
            if matches!(id, LISTEN | CHUNK_END | SPEECH_END) {
                break;
            }
            feed(&mut self.decoder, &[id], None, true)?;
            chunk.end = id == TURN_END;
            self.speaking = !chunk.end;
            // The initial listen/speak control is never a conditioning row.
            if j > 0 {
                chunk.ids.push(id);
                self.decoder.extend_last_hidden(&mut chunk.hidden)?;
            }
        }
        let suffix = [*tokens.last().ok_or("Missing duplex terminator")?, END_UNIT];
        #[cfg(feature = "vulkan")]
        if self.decoder.gpu.is_some() {
            self.pending_suffix = Some(suffix);
        }
        if self.pending_suffix.is_none() {
            feed(&mut self.decoder, &suffix, None, false)?;
        }
        ids.extend_from_slice(&tokens);
        ids.push(END_UNIT);
        rows.extend(self.engine.llm.embed_tokens(&ids[rows.len() / WIDTH..])?);
        self.units.push_back(Unit { ids, rows });
        let speech = (tokens.last() != Some(&LISTEN)).then_some(chunk);
        Ok(Decision { tokens, speech })
    }
}

// Upstream checks chunk termination before applying the text penalty.
fn sample(
    logits: &mut [f32],
    recent: &mut VecDeque<u32>,
    forbidden: &[u32],
    temp: f32,
    rng: &mut impl Rng,
) -> u32 {
    let eos = CHUNK_END as usize;
    let stop = if temp < f32::EPSILON {
        argmax(logits) == eos
    } else {
        let mut probs = logits.to_vec();
        softmax_inplace(&mut probs);
        rng.gen::<f32>() < probs[eos]
    };
    if stop {
        return CHUNK_END;
    }
    // StreamDecoder excludes chunk_eos from the second draw.
    logits[eos] = f32::NEG_INFINITY;
    logits[TTS_PAD as usize] = f32::NEG_INFINITY;
    for &id in forbidden {
        logits[id as usize] = f32::NEG_INFINITY;
    }
    for id in recent.iter().copied().collect::<HashSet<_>>() {
        logits[id as usize] /= 1.05;
    }
    let id = text_token(logits, temp, rng);
    if recent.len() == 512 {
        recent.pop_front();
    }
    recent.push_back(id);
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplex_control_ids_condition_speech_but_stay_out_of_transcripts() {
        let chunk = Chunk {
            ids: vec![TTS_BOS, 9707, 0, TURN_END],
            hidden: vec![],
            end: true,
        };
        assert_eq!(chunk.text_tokens().collect::<Vec<_>>(), [9707, 0]);
    }

    #[test]
    fn check_stop_before_penalty_and_filter_padding() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut history = VecDeque::from([30, 30]);
        let mut logits = vec![-10.; 152064];
        logits[30] = 10.;
        logits[29] = 9.4;
        logits[CHUNK_END as usize] = 11.;
        assert_eq!(
            sample(&mut logits, &mut history, &[7], 0., &mut rng),
            CHUNK_END
        );
        assert_eq!(history.len(), 2);
        // After masking the padding and bad IDs, chunk_eos would win a redraw.
        logits[CHUNK_END as usize] = 10.;
        logits[7] = 19.;
        logits[TTS_PAD as usize] = 20.;
        assert_eq!(sample(&mut logits, &mut history, &[7], 0., &mut rng), 30);
        logits[29] = 9.6;
        assert_eq!(sample(&mut logits, &mut history, &[7], 0., &mut rng), 29);
    }
}
