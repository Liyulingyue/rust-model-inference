//! Streaming policy from netease-youdao/Confucius4-T3PO (Apache-2.0).
//! prompt.txt combines the two prompts from inference/prompts.py at 0ac9d0c8.
use super::{ARCH, STOP};
use crate::core::tokenizer::BPETokenizer;
use crate::ops::generation_runtime::{CollectSink, GenerationRequest, SamplingParams, TextRuntime};
use crate::prompt::jinja::{render_text_conversation, JinjaChatTemplate};
use regex::Regex;
use serde::Serialize;
use std::sync::LazyLock;

pub(crate) const PENALTY: f32 = 1.05;
pub(crate) const TEMPERATURE: f32 = 0.7;
pub(crate) const MAX_TOKENS: usize = 128;
const WINDOW: usize = 30;

pub(crate) fn supports(arch: &str) -> bool {
    arch == ARCH
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum Event {
    Wait {
        source_units: usize,
    },
    Translation {
        source: String,
        text: String,
        source_units: usize,
    },
}

#[derive(Debug)]
pub(crate) enum TranslationError {
    Input(String),
    Inference(String),
}

impl From<TranslationError> for String {
    fn from(e: TranslationError) -> Self {
        match e {
            TranslationError::Input(e) | TranslationError::Inference(e) => e,
        }
    }
}

pub(crate) struct Session {
    zh2en: bool,
    tau: f64,
    buffer: String,
    units: usize,
    latin_tail: bool,
    pub pending_breaks: Vec<usize>,
    pub history: Vec<(String, String)>,
}

fn clean(text: &str) -> String {
    text.trim().replace('¦', "｜").replace('§', "；")
}

fn parse_output(raw: &str) -> String {
    static EMPTY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^<?\s*(WAIT|TRANS)\s*>?$").unwrap());
    static PREFIX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^(<\s*TRANS\s*>\s*|TRANS(\s*[:：]\s*|\s+))").unwrap());
    let raw = raw.replace("<|im_end|>", "");
    let raw = raw.trim();
    if EMPTY.is_match(raw) {
        return String::new();
    }
    clean(&PREFIX.replace(raw, ""))
}

fn split(source: &str, zh2en: bool) -> impl Iterator<Item = &str> {
    static UNITS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\s+|[A-Za-z0-9_'][A-Za-z0-9_'-]*|.").unwrap());
    static WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\S+").unwrap());
    let pattern = if zh2en { &UNITS } else { &WORDS };
    pattern.find_iter(source).map(|m| m.as_str())
}

impl Session {
    pub(crate) fn new(direction: &str, mode: &str) -> Result<Self, String> {
        let zh2en = match direction {
            "zh2en" => true,
            "en2zh" => false,
            _ => return Err("translation direction must be zh2en or en2zh".into()),
        };
        let tau = match mode.trim() {
            s if s.is_empty() || s.eq_ignore_ascii_case("native") => 0.0,
            s if s.eq_ignore_ascii_case("low") => 0.9375009536743164,
            s if s.eq_ignore_ascii_case("high") => -0.39,
            _ => return Err("latency mode must be low, native or high".into()),
        };
        Ok(Self {
            zh2en,
            tau,
            buffer: String::new(),
            units: 0,
            latin_tail: false,
            pending_breaks: Vec::new(),
            history: Vec::new(),
        })
    }

    pub(crate) fn with_state(
        mut self,
        history: Vec<(String, String)>,
        pending: &str,
        breaks: &[usize],
    ) -> Result<Self, TranslationError> {
        let skip = history.len().saturating_sub(WINDOW);
        self.history = history
            .into_iter()
            .skip(skip)
            .map(|(s, t)| (clean(&s), clean(&t)))
            .collect();
        let mut start = 0;
        for &end in breaks {
            if !self.zh2en || end <= start || end >= pending.len() || !pending.is_char_boundary(end)
            {
                return Err(TranslationError::Input("invalid pending_breaks".into()));
            }
            self.append(&pending[start..end]);
            start = end;
        }
        self.append(&pending[start..]);
        Ok(self)
    }

    // A split Latin word counts once even if it arrived in several ASR updates.
    fn append(&mut self, chunk: &str) -> bool {
        static LATIN: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r"^[A-Za-z0-9]+([._'’-][A-Za-z0-9]+)*$").unwrap());
        let before = self.buffer.len();
        for (i, part) in split(chunk, self.zh2en).enumerate() {
            let latin = self.zh2en && LATIN.is_match(part);
            if !part.trim().is_empty() && !(i == 0 && self.latin_tail && latin) {
                self.units += 1;
                // Preserve ASR boundaries a fresh split would lose, e.g. "'s" followed by "20".
                let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '\'' | '-');
                if i == 0 && self.zh2en && self.buffer.ends_with(word) && part.starts_with(word) {
                    self.pending_breaks.push(before);
                }
            }
            if !self.zh2en && !self.buffer.is_empty() {
                self.buffer.push(' ');
            }
            self.buffer.push_str(part);
            self.latin_tail = latin;
        }
        self.buffer.len() != before
    }

    pub(crate) fn pending(&self) -> &str {
        &self.buffer
    }

    pub(super) fn message(&self, source: &str) -> String {
        let direction = if self.zh2en {
            "Chinese-to-English"
        } else {
            "English-to-Chinese"
        };
        let prompt = include_str!("prompt.txt")
            .trim_end()
            .replace("{direction}", direction);
        let history: String = self
            .history
            .iter()
            .map(|(s, t)| format!("{s}¦{t}§"))
            .collect();
        format!("{prompt}\n\n<STREAMING_HISTORY>\n{history}\n\n<CURRENT_INPUT>\n{source}")
    }

    fn sampling(&self, force: bool) -> SamplingParams {
        let mut settings = SamplingParams {
            temperature: 0.0,
            repetition_penalty: PENALTY,
            min_tokens: usize::from(force),
            ..Default::default()
        };
        if !force && self.tau != 0.0 {
            settings.logit_bias = vec![
                (STOP[0], -self.tau as f32),
                (STOP[1], (-self.tau * 1.05) as f32),
            ];
        }
        settings
    }

    /// None is an explicit flush. A partial Latin word is held without probing.
    pub(super) fn step(
        &mut self,
        input: Option<&str>,
        complete: impl FnOnce(String, SamplingParams) -> Result<String, TranslationError>,
    ) -> Result<Option<Event>, TranslationError> {
        if input.is_some_and(|chunk| !self.append(chunk)) {
            return Ok(None);
        }
        if self.buffer.is_empty() {
            return Ok(None);
        }
        let units = self.units;
        if input.is_some() && (units == 0 || (units < 200 && self.latin_tail)) {
            return Ok(None);
        }
        let source = self.pending();
        let text = if units == 0 {
            String::new()
        } else {
            let force = input.is_none() || units >= 20;
            parse_output(&complete(self.message(source), self.sampling(force))?)
        };
        if text.is_empty() {
            return Ok(Some(Event::Wait {
                source_units: units,
            }));
        }
        let source_units = split(source, self.zh2en)
            .filter(|s| !s.trim().is_empty())
            .count();
        let source = clean(source);
        self.history.push((source.clone(), text.clone()));
        if self.history.len() > WINDOW {
            self.history.remove(0);
        }
        self.buffer.clear();
        self.pending_breaks.clear();
        self.units = 0;
        self.latin_tail = false;
        Ok(Some(Event::Translation {
            source,
            text,
            source_units,
        }))
    }

    pub(crate) fn translate(
        &mut self,
        input: Option<&str>,
        runtime: &mut dyn TextRuntime,
        tokenizer: &BPETokenizer,
        template: &JinjaChatTemplate,
        max_tokens: usize,
    ) -> Result<Option<Event>, TranslationError> {
        self.step(input, |user, sampling| {
            let ids = render_text_conversation(
                tokenizer,
                template,
                Some("You are a helpful assistant."),
                &user,
                None,
            )
            .map_err(TranslationError::Input)?;
            runtime
                .validate_request(&ids, &[], max_tokens)
                .map_err(TranslationError::Input)?;
            let mut request = GenerationRequest::new(ids, max_tokens);
            request.sampling = sampling;
            runtime
                .generate(&request, &mut CollectSink::default())
                .map(|g| g.text)
                .map_err(TranslationError::Inference)
        })
    }
}
