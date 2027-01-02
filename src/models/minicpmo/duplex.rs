//! Explicit MiniCPM-o streaming units. The LLM consumes the next microphone
//! second even while the previous unit is being rendered to speech.
use super::{
    audio::AudioStream,
    conversation::{feed, text_token, Ids, LanguageModel, VoiceEngine, TTS_BOS},
    runtime55,
    speech::{Stream, Talker, CHUNK},
    video, IMAGE, QUERIES, WIDTH,
};
use crate::models::qwen3::Qwen3Session;
use crate::models::qwen35::{Qwen35Model, Qwen35Session};
use crate::ops::{argmax, sample_top_k, softmax_inplace};
use rand::{Rng, SeedableRng};
use std::collections::{HashSet, VecDeque};
use std::sync::MutexGuard;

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
const V55_SPEAK_THRESHOLD: f32 = 0.3;

pub(crate) struct Chunk {
    ids: Vec<u32>,
    hidden: Vec<f32>,
    pub end: bool,
    text_limit: u32,
    codes_limit: usize,
}

impl Chunk {
    pub(crate) fn text_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.ids.iter().copied().filter(|&id| id < self.text_limit)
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
        let mut codes = Vec::with_capacity(self.codes_limit);
        talker.generate(
            &self.ids,
            &self.hidden,
            Some(self.end),
            temperature,
            self.codes_limit,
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
    positions: Vec<[usize; 4]>,
    start: usize,
}

struct Prefix55 {
    tokens: Vec<u32>,
    embeddings: Vec<f32>,
    positions: Vec<[usize; 4]>,
}

/// A Qwen3.5 session borrows its model, while the model lives behind the
/// engine's mutex. Keep the guard next to the session so the borrow stays
/// valid for the lifetime of the duplex session. `session` is declared before
/// `_guard`, so it is dropped first.
struct V55Decoder<'a> {
    session: Qwen35Session<'a, 'static>,
    _guard: Box<MutexGuard<'a, Qwen35Model<'static>>>,
}

impl<'a> V55Decoder<'a> {
    fn new(engine: &'a VoiceEngine) -> Result<Self, String> {
        let LanguageModel::V55 { model, .. } = &engine.llm else {
            return Err("MiniCPM-o 5.5 duplex requires the Qwen3.5 model".into());
        };
        let mut guard = model.lock().map_err(|error| error.to_string())?;
        let mut session = Qwen35Session::new_with_kv(
            &mut *guard,
            engine.capacity,
            32,
            engine.pool().clone(),
            engine.compute,
            engine.kv,
        )?;
        session.use_device_state_only()?;
        // SAFETY: the guard is stored in this struct and the model lives in
        // the engine's `Arc<Mutex<_>>`, so its address does not move while
        // `_guard` is held. `session` is dropped before `_guard`.
        let session: Qwen35Session<'a, 'static> = unsafe { std::mem::transmute(session) };
        Ok(Self {
            session,
            _guard: Box::new(guard),
        })
    }
}

enum Decoder<'a> {
    V45(Qwen3Session<'a>),
    V55(V55Decoder<'a>),
}

pub(crate) struct Session<'a> {
    engine: &'a VoiceEngine,
    decoder: Decoder<'a>,
    microphone: AudioStream,
    prefix: usize,
    prefix55: Option<Prefix55>,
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
        let microphone = AudioStream::default();
        let recent = VecDeque::new();
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        match engine.version() {
            super::Version::V45 => {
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
                    decoder: Decoder::V45(decoder),
                    microphone,
                    prefix: prefill.tokens.len(),
                    prefix55: None,
                    units: VecDeque::new(),
                    forbidden: engine
                        .forbidden
                        .as_deref()
                        .ok_or("Missing MiniCPM-o duplex token mask")?,
                    recent,
                    speaking: false,
                    pending_suffix: None,
                    temp,
                    rng,
                })
            }
            super::Version::V55 => {
                let prefill = engine.prepare55(
                    engine.reference_prefix(reference, true),
                    &clips,
                    &[],
                    None,
                    engine.capacity.saturating_sub(256),
                )?;
                let mut decoder = V55Decoder::new(engine)?;
                decoder.session.step(
                    &prefill.embeddings,
                    prefill.tokens.len(),
                    &prefill.positions,
                )?;
                let prefix = prefill.tokens.len();
                Ok(Self {
                    engine,
                    decoder: Decoder::V55(decoder),
                    microphone,
                    prefix,
                    prefix55: Some(Prefix55 {
                        tokens: prefill.tokens,
                        embeddings: prefill.embeddings,
                        positions: prefill.positions,
                    }),
                    units: VecDeque::new(),
                    forbidden: &[],
                    recent,
                    speaking: false,
                    pending_suffix: None,
                    temp,
                    rng,
                })
            }
        }
    }

    fn make_room_v45(&mut self, needed: usize, cancel: &dyn Fn() -> bool) -> Result<(), String> {
        let high = self.engine.capacity.min(8000);
        if self.prefix + needed > high {
            return Err("MiniCPM-o duplex unit exceeds context".into());
        }
        let mut length = match &self.decoder {
            Decoder::V45(decoder) => {
                decoder.kv_state.seq_len + 2 * usize::from(self.pending_suffix.is_some())
            }
            Decoder::V55(_) => unreachable!(),
        };
        if length + needed <= high {
            return Ok(());
        }
        while length + needed > high * 3 / 4 {
            let Some(unit) = self.units.pop_front() else {
                break;
            };
            length -= unit.ids.len();
        }
        let Decoder::V45(decoder) = &mut self.decoder else {
            unreachable!()
        };
        decoder.truncate_kv(self.prefix)?;
        self.pending_suffix = None;
        for unit in &self.units {
            if cancel() {
                return Err("duplex cancelled".into());
            }
            feed(decoder, &unit.ids, Some(&unit.rows), false)?;
        }
        Ok(())
    }

    fn make_room_v55(&mut self, needed: usize, cancel: &dyn Fn() -> bool) -> Result<(), String> {
        let high = self.engine.capacity;
        if self.prefix + needed > high {
            return Err("MiniCPM-o duplex unit exceeds context".into());
        }
        let mut length = match &self.decoder {
            Decoder::V55(decoder) => decoder.session.processed_tokens(),
            Decoder::V45(_) => unreachable!(),
        };
        if length + needed <= high {
            return Ok(());
        }
        while length + needed > high * 3 / 4 {
            let Some(unit) = self.units.pop_front() else {
                break;
            };
            length -= unit.ids.len();
        }
        if length + needed > high {
            return Err("MiniCPM-o duplex context exhausted".into());
        }
        let prefix = self
            .prefix55
            .as_ref()
            .ok_or("Missing MiniCPM-o 5.5 duplex prefix")?;
        let prefix_tokens = prefix.tokens.clone();
        let prefix_embeddings = prefix.embeddings.clone();
        let prefix_positions = prefix.positions.clone();
        let mut cursor = prefix_positions
            .last()
            .map(|position| position[0].saturating_add(1))
            .unwrap_or(prefix_tokens.len());
        let Decoder::V55(decoder) = &mut self.decoder else {
            unreachable!()
        };
        decoder.session.reset();
        decoder
            .session
            .step(&prefix_embeddings, prefix_tokens.len(), &prefix_positions)?;
        for unit in &mut self.units {
            if cancel() {
                return Err("duplex cancelled".into());
            }
            let delta = cursor as isize - unit.start as isize;
            let shifted: Vec<[usize; 4]> = unit
                .positions
                .iter()
                .map(|position| {
                    [
                        (position[0] as isize + delta) as usize,
                        (position[1] as isize + delta) as usize,
                        (position[2] as isize + delta) as usize,
                        0,
                    ]
                })
                .collect();
            let next = shifted
                .last()
                .map(|position| position[0].saturating_add(1))
                .unwrap_or(cursor);
            decoder.session.step(&unit.rows, unit.ids.len(), &shifted)?;
            unit.start = cursor;
            unit.positions = shifted;
            cursor = next;
        }
        Ok(())
    }

    pub(crate) fn interrupt(&mut self) -> Result<(), String> {
        if !self.speaking {
            return Ok(());
        }
        self.speaking = false;
        match self.engine.version() {
            super::Version::V55 => Ok(()),
            super::Version::V45 => {
                let unit = self.units.back_mut().ok_or("Missing interrupted unit")?;
                let remove = 2;
                let suffix = [TURN_END, CHUNK_END, END_UNIT];
                if self.pending_suffix.take().is_none() {
                    let Decoder::V45(decoder) = &mut self.decoder else {
                        unreachable!()
                    };
                    let length = decoder.kv_state.seq_len - remove;
                    decoder.truncate_kv(length)?;
                }
                let Decoder::V45(decoder) = &mut self.decoder else {
                    unreachable!()
                };
                feed(decoder, &suffix, None, false)?;
                unit.ids.truncate(unit.ids.len() - remove);
                unit.rows.truncate(unit.ids.len() * WIDTH);
                unit.ids.extend(suffix);
                unit.rows.extend(self.engine.llm.embed_tokens(&suffix)?);
                Ok(())
            }
        }
    }

    pub(crate) fn step(
        &mut self,
        pcm: &[f32],
        frame: Option<&image::RgbImage>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Decision, String> {
        if matches!(self.decoder, Decoder::V45(_)) {
            self.step_v45(pcm, frame, cancel)
        } else {
            self.step_v55(pcm, frame, cancel)
        }
    }

    fn step_v45(
        &mut self,
        pcm: &[f32],
        frame: Option<&image::RgbImage>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Decision, String> {
        self.make_room_v45(
            UNIT_BUDGET + usize::from(frame.is_some()) * (QUERIES + 2),
            cancel,
        )?;
        let Decoder::V45(decoder) = &mut self.decoder else {
            unreachable!()
        };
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
            rows.extend(video::encode_frame(vision, frame, self.engine.llm.pool())?);
            rows.extend(self.engine.llm.embed_tokens(&[IMAGE + 1])?);
        }
        let source = self
            .engine
            .audio
            .as_deref()
            .ok_or("Missing audio projector")?;
        let mic = self
            .microphone
            .append(source, self.engine.llm.pool(), pcm, cancel)?;
        if mic.len() != 10 * WIDTH {
            return Err("Invalid MiniCPM-o microphone projection".into());
        }
        ids.extend([0; 10]);
        rows.extend(mic);
        feed(decoder, &ids, Some(&rows), true)?;
        if carried != 0 {
            ids.drain(..carried);
            rows.drain(..carried * WIDTH);
        }
        let mut chunk = Chunk {
            ids: vec![],
            hidden: vec![],
            end: false,
            text_limit: 151643,
            codes_limit: CHUNK,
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
                    &mut decoder.scratch.logits,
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
            feed(decoder, &[id], None, true)?;
            chunk.end = id == TURN_END;
            self.speaking = !chunk.end;
            if j > 0 {
                chunk.ids.push(id);
                decoder.extend_last_hidden(&mut chunk.hidden)?;
            }
        }
        let suffix = [*tokens.last().ok_or("Missing duplex terminator")?, END_UNIT];
        #[cfg(feature = "vulkan")]
        if decoder.gpu.is_some() {
            self.pending_suffix = Some(suffix);
        }
        if self.pending_suffix.is_none() {
            feed(decoder, &suffix, None, false)?;
        }
        ids.extend_from_slice(&tokens);
        ids.push(END_UNIT);
        rows.extend(self.engine.llm.embed_tokens(&ids[rows.len() / WIDTH..])?);
        self.units.push_back(Unit {
            ids,
            rows,
            positions: Vec::new(),
            start: 0,
        });
        let speech = (tokens.last() != Some(&LISTEN)).then_some(chunk);
        Ok(Decision { tokens, speech })
    }

    fn step_v55(
        &mut self,
        pcm: &[f32],
        frame: Option<&image::RgbImage>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Decision, String> {
        let ids = self.engine.ids();
        let width = runtime55::WIDTH;
        let source = self
            .engine
            .audio
            .as_deref()
            .ok_or("Missing audio projector")?;
        if pcm.len() != 16_000
            || pcm
                .iter()
                .any(|sample| !sample.is_finite() || sample.abs() > 1.)
        {
            return Err("MiniCPM-o duplex requires one second of mono audio at 16 kHz".into());
        }
        let frame_data = match frame {
            Some(frame) => {
                let vision = self
                    .engine
                    .vision
                    .as_deref()
                    .ok_or("Duplex frames require --mmproj")?;
                Some(runtime55::encode_frame(vision, frame, self.engine.pool())?)
            }
            None => None,
        };
        // Unit markers and slots, up to LIMIT - 1 generated tokens, and the
        // closing terminator/slot/end triple.
        let mut needed = 14 + (LIMIT - 1) + 3;
        if let Some((rows, cols, _)) = &frame_data {
            needed += 4 + rows * cols;
        }
        self.make_room_v55(needed, cancel)?;
        let mic = self
            .microphone
            .append(source, self.engine.pool(), pcm, cancel)?;
        if mic.len() != 10 * width {
            return Err("Invalid MiniCPM-o 5.5 microphone projection".into());
        }

        let Decoder::V55(decoder) = &mut self.decoder else {
            unreachable!()
        };
        let start = decoder.session.next_position();
        let mut cursor = start;
        let mut unit_ids = Vec::new();
        let mut positions = Vec::new();
        unit_ids.push(ids.unit);
        positions.push([cursor, cursor, cursor, 0]);
        cursor += 1;
        let mut vision_rows = None;
        if let Some((rows, cols, features)) = frame_data {
            unit_ids.push(ids.video_slot.0);
            positions.push([cursor, cursor, cursor, 0]);
            cursor += 1;
            let base = cursor;
            let canvas = runtime55::canvas_frame_positions(base, rows, cols);
            unit_ids.push(ids.image);
            positions.push(canvas[0]);
            let visual_start = unit_ids.len();
            unit_ids.extend(std::iter::repeat_n(0, rows * cols));
            positions.extend_from_slice(&canvas[1..1 + rows * cols]);
            unit_ids.push(ids.image_end);
            positions.push(canvas[1 + rows * cols]);
            vision_rows = Some((visual_start, features));
            cursor = base + rows.max(cols) + 1;
            unit_ids.push(ids.video_slot.1);
            positions.push([cursor, cursor, cursor, 0]);
            cursor += 1;
        }
        unit_ids.push(ids.audio_slot.0);
        positions.push([cursor, cursor, cursor, 0]);
        cursor += 1;
        let audio_start = unit_ids.len();
        unit_ids.extend(std::iter::repeat_n(0, 10));
        for _ in 0..10 {
            positions.push([cursor, cursor, cursor, 0]);
            cursor += 1;
        }
        unit_ids.push(ids.audio_slot.1);
        positions.push([cursor, cursor, cursor, 0]);
        cursor += 1;
        unit_ids.push(ids.spoken_slot.0);
        positions.push([cursor, cursor, cursor, 0]);

        let mut rows = decoder.session.embed_tokens(&unit_ids)?;
        if let Some((visual_start, features)) = vision_rows {
            let start = visual_start * width;
            rows[start..start + features.len()].copy_from_slice(&features);
        }
        let audio_start = audio_start * width;
        rows[audio_start..audio_start + mic.len()].copy_from_slice(&mic);
        let mut logits = decoder.session.step(&rows, unit_ids.len(), &positions)?;

        let mut tokens = Vec::new();
        let mut fed_ids = Vec::new();
        let mut fed_positions = Vec::new();
        let mut chunk = Chunk {
            ids: Vec::new(),
            hidden: Vec::new(),
            end: false,
            text_limit: ids.text_limit,
            codes_limit: CHUNK,
        };
        for j in 0..LIMIT {
            if cancel() {
                return Err("duplex cancelled".into());
            }
            let mut id = if j + 1 == LIMIT {
                ids.chunk_end
            } else {
                sample55(
                    &mut logits,
                    &mut self.recent,
                    &ids,
                    j == 0,
                    self.speaking,
                    self.temp,
                    &mut self.rng,
                )
            };
            if j == 0 && id == ids.listen && self.speaking {
                id = ids.tts_bos;
            }
            tokens.push(id);
            if id == ids.listen || id == ids.chunk_end || id == ids.chunk_tts_end {
                break;
            }
            let position = decoder.session.next_position();
            logits = decoder
                .session
                .step_with_tokens(&[id], &[[position, position, position, 0]])?;
            let hidden = decoder.session.last_hidden(1)?;
            chunk.end = id == ids.turn_end;
            self.speaking = !chunk.end;
            if j > 0 {
                chunk.ids.push(id);
                chunk.hidden.extend_from_slice(hidden);
            }
            fed_ids.push(id);
            fed_positions.push([position, position, position, 0]);
        }

        let closing = [
            *tokens.last().ok_or("Missing duplex terminator")?,
            ids.spoken_slot.1,
            ids.end_unit,
        ];
        let mut position = decoder.session.next_position();
        let closing_positions: Vec<[usize; 4]> = closing
            .iter()
            .map(|_| {
                let current = [position, position, position, 0];
                position += 1;
                current
            })
            .collect();
        decoder
            .session
            .step_with_tokens(&closing, &closing_positions)?;

        let mut all_fed = fed_ids;
        all_fed.extend_from_slice(&closing);
        let mut all_positions = fed_positions;
        all_positions.extend_from_slice(&closing_positions);
        let fed_rows = decoder.session.embed_tokens(&all_fed)?;
        rows.extend_from_slice(&fed_rows);
        unit_ids.extend_from_slice(&all_fed);
        positions.extend_from_slice(&all_positions);

        self.units.push_back(Unit {
            ids: unit_ids,
            rows,
            positions,
            start,
        });
        let speech = (tokens.last() != Some(&ids.listen)).then_some(chunk);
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

fn sample55(
    logits: &mut [f32],
    recent: &mut VecDeque<u32>,
    ids: &Ids,
    decision: bool,
    speaking: bool,
    temp: f32,
    rng: &mut impl Rng,
) -> u32 {
    let mut lg = logits.to_vec();
    for id in [
        ids.video_slot.0,
        ids.video_slot.1,
        ids.audio_slot.0,
        ids.audio_slot.1,
        ids.spoken_slot.0,
        ids.spoken_slot.1,
        ids.input_event.0,
        ids.input_event.1,
        ids.standalone.0,
        ids.standalone.1,
    ] {
        if (id as usize) < lg.len() {
            lg[id as usize] = f32::NEG_INFINITY;
        }
    }
    if decision {
        // Official LSDecisionConfig defaults: binary over {listen, speak} on raw
        // logits, threshold 0.3, and an unfinished turn stays locked on speak.
        if speaking {
            return ids.speak;
        }
        let p_speak = 1.0 / (1.0 + (lg[ids.listen as usize] - lg[ids.speak as usize]).exp());
        return if p_speak > V55_SPEAK_THRESHOLD {
            ids.speak
        } else {
            ids.listen
        };
    }
    // strict_unit: listen/speak only exist at the decision position, so they
    // are masked before the chunk_eos pre-sample as well.
    for id in [ids.listen, ids.speak] {
        if (id as usize) < lg.len() {
            lg[id as usize] = f32::NEG_INFINITY;
        }
    }
    let greedy = temp < f32::EPSILON;
    let eos = ids.chunk_end as usize;
    let stop = if greedy {
        argmax(&lg) == eos
    } else {
        let mut probs = lg.clone();
        softmax_inplace(&mut probs);
        rng.gen::<f32>() < probs[eos]
    };
    if stop {
        return ids.chunk_end;
    }
    lg[eos] = f32::NEG_INFINITY;
    if (ids.tts_pad as usize) < lg.len() {
        lg[ids.tts_pad as usize] = f32::NEG_INFINITY;
    }
    for id in recent.iter().copied().collect::<HashSet<_>>() {
        if (id as usize) < lg.len() {
            let value = lg[id as usize];
            lg[id as usize] = if value > 0.0 {
                value / 1.05
            } else {
                value * 1.05
            };
        }
    }
    let id = if greedy {
        argmax(&lg) as u32
    } else {
        for value in &mut lg {
            *value /= temp;
        }
        let mut options = sample_top_k(&lg, 100);
        super::conversation::draw(&mut options, 0.8, 1, 100, rng) as u32
    };
    if id < ids.text_limit {
        if recent.len() == 512 {
            recent.pop_front();
        }
        recent.push_back(id);
    }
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
            text_limit: 151643,
            codes_limit: CHUNK,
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

    #[test]
    fn o5_decision_uses_binary_threshold_and_locks_speaking_turn() {
        let ids = super::super::conversation::ids(super::super::Version::V55);
        let mut history = VecDeque::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let mut logits = vec![-100.; 248168];
        logits[ids.chunk_end as usize] = 50.;
        logits[ids.speak as usize] = 10.;
        logits[ids.listen as usize] = 9.;
        assert_eq!(
            sample55(&mut logits, &mut history, &ids, true, false, 0., &mut rng),
            ids.speak
        );
        // sigmoid(-1) = 0.269 < 0.3: an ended turn listens even with a
        // higher text token and a large chunk_eos logit.
        logits[ids.speak as usize] = 9.;
        logits[ids.listen as usize] = 10.;
        logits[198] = 90.;
        assert_eq!(
            sample55(&mut logits, &mut history, &ids, true, false, 0., &mut rng),
            ids.listen
        );
        // An unfinished turn is locked on speak regardless of the margin.
        logits[ids.speak as usize] = -50.;
        logits[ids.listen as usize] = 50.;
        assert_eq!(
            sample55(&mut logits, &mut history, &ids, true, true, 0., &mut rng),
            ids.speak
        );
    }

    #[test]
    fn o5_non_decision_masks_listen_speak_before_chunk_eos_presample() {
        let ids = super::super::conversation::ids(super::super::Version::V55);
        let mut history = VecDeque::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let mut logits = vec![-100.; 248168];
        logits[ids.listen as usize] = 50.;
        logits[ids.speak as usize] = 49.;
        logits[ids.chunk_end as usize] = 10.;
        logits[198] = 9.;
        assert_eq!(
            sample55(&mut logits, &mut history, &ids, false, false, 0., &mut rng),
            ids.chunk_end
        );
    }

    #[test]
    fn o5_chunk_transcript_drops_control_tokens() {
        let chunk = Chunk {
            ids: vec![198, 248043, 248044, 248100, 248143],
            hidden: vec![],
            end: true,
            text_limit: 248044,
            codes_limit: CHUNK,
        };
        assert_eq!(chunk.text_tokens().collect::<Vec<_>>(), [198, 248043]);
    }
}
