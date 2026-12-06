use super::SileroVadSession;
use crate::core::tokenizer::Tokenizer;
use crate::ops::generation_runtime::{GenerationRequest, TextRuntime};
use crate::prompt::jinja::{
    render_text_conversation, render_tokens_with_suffix, ChatMessage, JinjaChatTemplate,
};
use std::sync::Arc;

pub(crate) const INPUT_RATE: usize = 16_000;
pub(crate) const MAX_TURN_SAMPLES: usize = INPUT_RATE * 60;
const ENERGY_FRAME: usize = 320;
const PRE_ROLL: usize = INPUT_RATE * 6 / 10;
const TURN_CHECKS: [(usize, f32); 6] = [
    (200, 0.95),
    (350, 0.85),
    (500, 0.7),
    (800, 0.5),
    (1300, 0.35),
    (2000, 0.25),
];

#[derive(Clone, Copy, Default)]
pub(crate) enum Language {
    #[default]
    Chinese,
    English,
}

impl Language {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Chinese => "zh",
            Self::English => "en",
        }
    }

    pub(crate) fn instructions(self) -> &'static str {
        match self {
            Self::Chinese => "你是智子（Sophon），AI降临派（Adventists AI）训练的 Sophon 系列模型，能听、能看，也能说。你会直接听到用户的语音，你的回复会被直接合成为语音说出来。请像真人对话一样，用自然的口语一两句话回应用户，注意用户的情绪。只写要说出口的话，不要写括号说明、表情或格式符号；数字、日期、金额、符号和英文缩写都直接写成口语念法。需要时可以用声音标签表现笑声、咳嗽和重读。",
            Self::English => "You are Sophon, a model of the Sophon series trained by Adventists AI (AI降临派); you can hear, see and speak. You hear the user's speech directly, and your reply will be spoken aloud. Respond the way a person would in conversation, in one or two natural spoken sentences, paying attention to the user's emotion. Write only the words to be spoken: no parenthetical notes, emoji or formatting; write numbers and symbols the way they are read aloud. When it fits, you may use sound tags for laughter, coughs and emphasis.",
        }
    }

    pub(crate) fn camera_instructions(self) -> &'static str {
        match self {
            Self::Chinese => "用户开着摄像头，每轮会附上你此刻看到的画面。需要时自然地提到你看到的东西，不要每次都描述画面。",
            Self::English => "The user's camera is on; each turn includes what you currently see. Mention what you see naturally when relevant; don't describe the scene every time.",
        }
    }

    fn turn_question(self, last_said: &str) -> (String, usize, usize) {
        // The four options have fixed BLAKE2b-seeded permutations in the released Tag policy.
        let said = last_said.split_whitespace().collect::<Vec<_>>().join(" ");
        let tail = said.char_indices().rev().nth(299).map_or(0, |(i, _)| i);
        let said = &said[tail..];
        let (prefix, question, finished, backchannel) = match self {
            Self::Chinese => (
                format!("助手刚才说的是：“{said}”\n\n"),
                "用户说：<|audio|>\n\n问题：用户现在处于什么话轮状态？\n\n选项：\nA. 句子没说完，还在继续\nB. 还在组织语言，或要求先等一下\nC. 简短附和，不是要接话\nD. 话说完了，可以接话\n\n请只回答正确选项的字母。",
                3,
                2,
            ),
            Self::English => (
                format!("The assistant had just said: \"{said}\"\n\n"),
                "The user said: <|audio|>\n\nQuestion: Has the user finished speaking?\n\nOptions:\nA. just a backchannel, not taking the turn\nB. not finished, still talking\nC. finished, the assistant can reply\nD. hesitating or asking to wait\n\nAnswer with only the letter of the correct option.",
                2,
                0,
            ),
        };
        let prefix = if said.is_empty() { "" } else { &prefix };
        (format!("{prefix}{question}"), finished, backchannel)
    }
}

#[derive(Clone)]
pub(crate) struct HistoryTurn {
    pub user: Arc<Vec<f32>>,
    pub assistant_audio: Option<Vec<f32>>,
    pub spoken: String,
}

pub(crate) struct TurnPrompt<'a> {
    pub history: &'a [HistoryTurn],
    pub audio: &'a [f32],
    pub image: Option<&'a [u8]>,
    pub instructions: Option<&'a str>,
    pub language: Language,
    pub max_tokens: usize,
    pub assistant_prefix: Option<&'a str>,
}

impl TurnPrompt<'_> {
    pub(crate) fn prepare(
        self,
        runtime: &dyn TextRuntime,
        tokenizer: &dyn Tokenizer,
        template: &JinjaChatTemplate,
    ) -> Result<(GenerationRequest, Vec<Vec<f32>>), String> {
        let mut instructions = self
            .instructions
            .unwrap_or_else(|| self.language.instructions())
            .to_owned();
        let user = if self.image.is_some() {
            instructions.push('\n');
            instructions.push_str(self.language.camera_instructions());
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([{"type":"image"}, {"type":"text", "text":"<|audio|>"}]),
            }
        } else {
            ChatMessage::text("user", "<|audio|>")
        };
        for skip in 0..=self.history.len() {
            let mut messages = vec![ChatMessage::text("system", &instructions)];
            let mut audio = Vec::new();
            for turn in &self.history[skip..] {
                messages.push(ChatMessage::text("user", "<|audio|>"));
                audio.push(turn.user.as_ref().clone());
                if let Some(reply) = &turn.assistant_audio {
                    messages.push(ChatMessage::text("assistant", "<|audio|>"));
                    audio.push(reply.clone());
                } else if !turn.spoken.is_empty() {
                    messages.push(ChatMessage::text("assistant", &turn.spoken));
                }
            }
            messages.push(user.clone());
            audio.push(self.audio.to_vec());
            let ids = render_tokens_with_suffix(
                tokenizer,
                template,
                &messages,
                true,
                Some(false),
                self.assistant_prefix.unwrap_or_default(),
            )?;
            let mut request = GenerationRequest::new(ids, self.max_tokens);
            request.images = self.image.into_iter().map(<[u8]>::to_vec).collect();
            match runtime.validate_audio_request(&request, &audio) {
                Ok(()) => return Ok((request, audio)),
                Err(error) if skip == self.history.len() => return Err(error),
                Err(_) => (),
            }
        }
        unreachable!("includes the current turn without history")
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TurnProbabilities {
    pub finished: f32,
    pub backchannel: f32,
}

pub(crate) fn score_turn(
    runtime: &mut dyn TextRuntime,
    tokenizer: &dyn Tokenizer,
    template: &JinjaChatTemplate,
    language: Language,
    last_said: &str,
    audio: &[f32],
) -> Result<TurnProbabilities, String> {
    let (prompt, finished, backchannel) = language.turn_question(last_said);
    let ids = render_text_conversation(tokenizer, template, None, &prompt, Some(false))?;
    // The release feeds the turn check a PCM16 WAV through its chat endpoint.
    let pcm = audio
        .iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0) as i16 as f32 / 32768.0)
        .collect();
    let logits = runtime.audio_logits(&ids, &[pcm])?;
    let probabilities = turn_option_probabilities(tokenizer, &logits)?;
    Ok(TurnProbabilities {
        finished: probabilities[finished],
        backchannel: probabilities[backchannel],
    })
}

fn turn_option_probabilities(
    tokenizer: &dyn Tokenizer,
    logits: &[f32],
) -> Result<[f32; 4], String> {
    if logits.len() < 20 || logits.iter().any(|value| !value.is_finite()) {
        return Err("invalid Sophon turn-check logits".into());
    }
    let mut ranking: Vec<_> = (0..logits.len()).collect();
    ranking.select_nth_unstable_by(19, |&a, &b| {
        logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
    });
    let mut scores = [-1e9_f64; 4];
    for &id in &ranking[..20] {
        let piece = tokenizer.token_piece_bytes(id as u32, false);
        if let Ok(text) = std::str::from_utf8(&piece) {
            if let [label @ b'A'..=b'D'] = text.trim().as_bytes() {
                let score = &mut scores[usize::from(*label - b'A')];
                *score = score.max(f64::from(logits[id]));
            }
        }
    }
    let max = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let weights = scores.map(|score| (score - max).exp());
    let sum = weights.iter().sum::<f64>();
    Ok(weights.map(|value| (value / sum) as f32))
}

/// Tag uses the energy pause for turn checks and Silero for overlap detection.
pub(crate) struct TurnAudio {
    pending: Vec<f32>,
    pre_roll: Vec<f32>,
    pub(crate) utterance: Vec<f32>,
    noise: f32,
    pub(crate) speech_ms: usize,
    voiced_ms: usize,
    silence_ms: usize,
    next_check: usize,
    checking: bool,
    revision: u64,
    fallback_score: TurnProbabilities,
}

impl Default for TurnAudio {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pre_roll: Vec::new(),
            utterance: Vec::new(),
            noise: 0.003,
            speech_ms: 0,
            voiced_ms: 0,
            silence_ms: 0,
            next_check: 0,
            checking: false,
            revision: 0,
            fallback_score: TurnProbabilities::default(),
        }
    }
}

impl TurnAudio {
    pub(crate) fn append(&mut self, samples: &[f32]) -> Result<bool, String> {
        if self.utterance.len() + self.pre_roll.len() + self.pending.len() + samples.len()
            > MAX_TURN_SAMPLES
        {
            return Err("input audio exceeds the 60-second turn limit".into());
        }
        self.pending.extend_from_slice(samples);
        let pending = std::mem::take(&mut self.pending);
        let mut frames = pending.chunks_exact(ENERGY_FRAME);
        let mut started = false;
        for frame in &mut frames {
            let rms =
                (crate::ops::dot_f32(frame, frame, ENERGY_FRAME) / ENERGY_FRAME as f32).sqrt();
            let voiced = rms > 0.012_f32.max(self.noise * 3.5);
            if self.speech_ms == 0 {
                self.pre_roll.extend_from_slice(frame);
                if self.pre_roll.len() > PRE_ROLL {
                    self.pre_roll.drain(..self.pre_roll.len() - PRE_ROLL);
                }
                if voiced {
                    self.voiced_ms += 20;
                    if self.voiced_ms >= 100 {
                        self.speech_ms = self.voiced_ms;
                        self.utterance.append(&mut self.pre_roll);
                        started = true;
                    }
                } else {
                    self.voiced_ms = 0;
                    self.noise = 0.98 * self.noise + 0.02 * rms.min(0.05);
                }
            } else {
                self.utterance.extend_from_slice(frame);
                if voiced {
                    if self.silence_ms > 0 {
                        self.invalidate_check();
                    }
                    self.speech_ms += 20;
                    self.silence_ms = 0;
                } else {
                    self.silence_ms += 20;
                }
            }
        }
        self.pending.extend_from_slice(frames.remainder());
        Ok(started)
    }

    pub(crate) fn prepend(&mut self, previous: &[f32]) -> bool {
        let samples = previous.len() + self.utterance.len();
        if samples + self.pre_roll.len() + self.pending.len() > MAX_TURN_SAMPLES {
            return false;
        }
        let mut merged = Vec::with_capacity(samples);
        merged.extend_from_slice(previous);
        merged.append(&mut self.utterance);
        self.utterance = merged;
        true
    }

    pub(crate) fn invalidate_check(&mut self) {
        self.revision += 1;
        self.next_check = 0;
        self.checking = false;
    }

    pub(crate) fn speculative_revision(
        &self,
        pause_ms: usize,
        min_speech_ms: usize,
    ) -> Option<u64> {
        (pause_ms > 0 && self.silence_ms >= pause_ms && self.speech_ms >= min_speech_ms.max(120))
            .then_some(self.revision)
    }

    pub(crate) fn next_check(&mut self) -> Option<(u64, f32)> {
        let &(ms, threshold) = TURN_CHECKS.get(self.next_check)?;
        if self.checking || self.speech_ms < 120 || self.silence_ms < ms {
            return None;
        }
        self.next_check += 1;
        self.checking = true;
        Some((self.revision, threshold))
    }

    pub(crate) fn complete_check(&mut self, revision: u64) -> bool {
        if !self.check_is_current(revision) {
            return false;
        }
        self.checking = false;
        true
    }

    pub(crate) fn check_is_current(&self, revision: u64) -> bool {
        self.checking && revision == self.revision
    }

    pub(crate) fn record_score(&mut self, score: TurnProbabilities) {
        self.fallback_score.finished = self.fallback_score.finished.max(score.finished);
        self.fallback_score.backchannel = score.backchannel;
    }

    pub(crate) fn fallback_score(&self) -> TurnProbabilities {
        self.fallback_score
    }

    pub(crate) fn is_backchannel(&self, score: TurnProbabilities) -> bool {
        self.speech_ms < 1500 && score.backchannel >= 0.5 && score.backchannel > score.finished
    }

    pub(crate) fn waiting_for_backchannel_score(&self, within_window: bool) -> bool {
        self.speech_ms < 1500 && (self.checking || (within_window && self.next_check == 0))
    }

    pub(crate) fn fallback(&self, fallback_ms: usize) -> bool {
        self.speech_ms >= 120 && self.silence_ms >= fallback_ms
    }

    pub(crate) fn take(&mut self) -> Vec<f32> {
        let mut audio = std::mem::take(&mut self.utterance);
        if !audio.is_empty() {
            audio.append(&mut self.pending);
        }
        self.clear();
        audio
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.pre_roll.clear();
        self.utterance.clear();
        self.speech_ms = 0;
        self.voiced_ms = 0;
        self.silence_ms = 0;
        self.fallback_score = TurnProbabilities::default();
        self.invalidate_check();
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VadConfig {
    pub threshold: f32,
    pub prefix_padding_ms: usize,
    pub silence_duration_ms: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
        }
    }
}

const VAD_SAMPLES: usize = 512;
const VAD_MS: usize = VAD_SAMPLES * 1000 / INPUT_RATE;

#[derive(Default)]
pub(crate) struct VadEvents {
    pub start_ms: Option<usize>,
    pub end_ms: Option<usize>,
}

#[derive(Default)]
struct VadTiming {
    start_ms: usize,
    cursor_ms: usize,
    active: bool,
    candidate_ms: usize,
    silence_ms: usize,
}

impl VadTiming {
    fn advance(&mut self, p: f32, config: VadConfig, events: &mut VadEvents) {
        self.cursor_ms += VAD_MS;
        if self.active {
            if p >= config.threshold {
                self.silence_ms = 0;
                return;
            }
            let below = p < (config.threshold - 0.15).max(0.01);
            if below || self.silence_ms > 0 {
                self.silence_ms += VAD_MS;
            }
            if below && self.silence_ms >= config.silence_duration_ms.max(1) {
                self.active = false;
                self.silence_ms = 0;
                events.end_ms = Some(self.cursor_ms);
            }
        } else if p >= config.threshold {
            self.candidate_ms += VAD_MS;
            if self.candidate_ms >= 96 {
                events.start_ms = Some(
                    (self.cursor_ms - self.candidate_ms)
                        .saturating_sub(config.prefix_padding_ms)
                        .max(self.start_ms),
                );
                self.active = true;
                self.candidate_ms = 0;
            }
        } else {
            self.candidate_ms = 0;
        }
    }
}

pub(crate) struct StreamingVad {
    session: SileroVadSession,
    pending: Vec<f32>,
    timing: VadTiming,
}

impl StreamingVad {
    pub(crate) fn new(session: SileroVadSession) -> Self {
        Self {
            session,
            pending: Vec::new(),
            timing: VadTiming::default(),
        }
    }

    pub(crate) fn append(
        &mut self,
        samples: &[f32],
        config: VadConfig,
    ) -> Result<VadEvents, String> {
        self.pending.extend_from_slice(samples);
        let mut chunks = self.pending.chunks_exact(VAD_SAMPLES);
        let mut events = VadEvents::default();
        for frame in &mut chunks {
            self.timing.advance(
                self.session.score(frame.try_into().unwrap())?,
                config,
                &mut events,
            );
        }
        let consumed = self.pending.len() - chunks.remainder().len();
        self.pending.drain(..consumed);
        Ok(events)
    }

    pub(crate) fn reset(&mut self, cursor_ms: usize) {
        self.session.reset();
        self.pending.clear();
        self.timing = VadTiming {
            start_ms: cursor_ms,
            cursor_ms,
            ..VadTiming::default()
        };
    }

    pub(crate) fn finish(&mut self, cursor_ms: usize) -> Option<usize> {
        let end_ms = self.timing.active.then_some(cursor_ms);
        self.reset(cursor_ms);
        end_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_check_requires_a_pause_and_discards_stale_results() {
        let mut turn = TurnAudio::default();
        assert!(!turn.append(&[0.0; 3200]).unwrap());
        assert!(turn.append(&[0.1; 1920]).unwrap());
        assert_eq!(turn.utterance.len(), 5120);
        assert!(turn.next_check().is_none());
        turn.append(&[0.0; 3200]).unwrap();
        let (revision, threshold) = turn.next_check().unwrap();
        assert_eq!(threshold, 0.95);
        assert!(turn.next_check().is_none());
        turn.append(&[0.1; 320]).unwrap();
        assert!(!turn.complete_check(revision));
        turn.append(&[0.0; 3200]).unwrap();
        assert_eq!(turn.next_check(), Some((revision + 1, 0.95)));
        turn.take();
        assert!(!turn.complete_check(revision + 1));
        assert!(turn.utterance.is_empty());
    }

    #[test]
    fn vad_hysteresis_does_not_close_on_resumed_speech() {
        let mut timing = VadTiming::default();
        let config = VadConfig {
            silence_duration_ms: 64,
            ..VadConfig::default()
        };
        let mut events = VadEvents::default();
        for p in [0.6, 0.6, 0.6, 0.2, 0.4, 0.6, 0.2] {
            timing.advance(p, config, &mut events);
        }
        assert_eq!(events.start_ms, Some(0));
        assert_eq!(events.end_ms, None);
        timing.advance(0.2, config, &mut events);
        assert_eq!(events.end_ms, Some(256));
    }

    #[test]
    fn backchannel_requires_short_speech_and_a_stronger_score_than_finished() {
        let mut turn = TurnAudio {
            speech_ms: 1499,
            silence_ms: 2000,
            ..TurnAudio::default()
        };
        let mut score = TurnProbabilities {
            finished: 0.4,
            backchannel: 0.5,
        };
        assert!(turn.is_backchannel(score));
        assert!(turn.waiting_for_backchannel_score(true));
        assert!(!turn.waiting_for_backchannel_score(false));
        let (revision, _) = turn.next_check().unwrap();
        assert!(turn.waiting_for_backchannel_score(false));
        assert!(turn.complete_check(revision));
        assert!(!turn.waiting_for_backchannel_score(true));
        score.finished = 0.5;
        assert!(!turn.is_backchannel(score));
        score.finished = 0.1;
        score.backchannel = 0.49;
        assert!(!turn.is_backchannel(score));
        score.backchannel = 0.7;
        turn.speech_ms = 1500;
        assert!(!turn.is_backchannel(score));
    }

    #[test]
    fn fallback_keeps_max_finished_and_latest_backchannel_until_commit() {
        let mut turn = TurnAudio::default();
        turn.record_score(TurnProbabilities {
            finished: 0.7,
            backchannel: 0.2,
        });
        turn.invalidate_check();
        let latest = TurnProbabilities {
            finished: 0.1,
            backchannel: 0.6,
        };
        turn.record_score(latest);

        assert!(turn.is_backchannel(latest));
        assert!(!turn.is_backchannel(turn.fallback_score()));
        assert_eq!(turn.fallback_score().finished, 0.7);
        assert_eq!(turn.fallback_score().backchannel, 0.6);

        turn.take();
        assert_eq!(turn.fallback_score().finished, 0.0);
        assert_eq!(turn.fallback_score().backchannel, 0.0);
    }

    #[test]
    fn prompt_drops_oldest_history_until_the_current_turn_fits() {
        struct Budget;
        impl TextRuntime for Budget {
            fn arch(&self) -> &str {
                super::super::ARCH
            }
            fn context_length(&self) -> usize {
                24
            }
            fn generate(
                &mut self,
                _: &GenerationRequest,
                _: &mut dyn crate::ops::generation_runtime::TokenSink,
            ) -> Result<crate::ops::generation_runtime::GeneratedText, String> {
                unreachable!("test only prepares the prompt")
            }
            fn validate_audio_request(
                &self,
                request: &GenerationRequest,
                audio: &[Vec<f32>],
            ) -> Result<(), String> {
                assert_eq!(request.images, [vec![9]]);
                if audio.len() > 2 {
                    Err("context budget".into())
                } else {
                    Ok(())
                }
            }
        }

        let tokenizer = crate::core::tokenizer::BPETokenizer::from_qwen3_embedded_merges().unwrap();
        let template = JinjaChatTemplate::compile(
            "{% for message in messages %}{{ message.role }}:{{ message.content }}\n{% endfor %}",
            "duplex-test",
        )
        .unwrap();
        let history = [
            HistoryTurn {
                user: Arc::new(vec![0.1]),
                assistant_audio: Some(vec![0.2]),
                spoken: "old".into(),
            },
            HistoryTurn {
                user: Arc::new(vec![0.3]),
                assistant_audio: None,
                spoken: "recent".into(),
            },
        ];
        let prompt = TurnPrompt {
            history: &history,
            audio: &[0.4],
            image: Some(&[9]),
            instructions: Some("test"),
            language: Language::English,
            max_tokens: 1,
            assistant_prefix: None,
        };
        let (_, audio) = prompt.prepare(&Budget, &tokenizer, &template).unwrap();
        assert_eq!(audio, [vec![0.3], vec![0.4]]);
    }
}
