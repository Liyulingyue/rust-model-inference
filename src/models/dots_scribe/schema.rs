//! The dots.scribe-mini answer schema.
//!
//! The model answers with one JSON object:
//!
//! ```json
//! {"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,"end_s":2.18,"text":"..."}]}
//! ```
//!
//! The rules below are the upstream's (`dots.scribe.schema.parse_scribe_json`),
//! one for one: the same keys, the same rounding, the same repair of the
//! recoverable deviations -- and the same `strict_json_ok` flag that says
//! whether the answer needed any of them.

use serde_json::{Map, Value};

/// One speaker-attributed utterance.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub speaker: String,
    pub start_s: f64,
    pub end_s: f64,
    pub text: String,
}

/// The parsed answer.
#[derive(Debug, Clone, PartialEq)]
pub struct ScribeTranscript {
    /// The number of distinct speakers in `segments`.
    pub speaker_count: usize,
    pub segments: Vec<Segment>,
    /// `false` when the answer needed a repair (or could not be parsed).
    pub strict_json_ok: bool,
    /// The model's raw text, before the repair.
    pub raw_text: String,
}

impl ScribeTranscript {
    /// The canonical two-field JSON object, the way the upstream writes it.
    pub fn to_json(&self) -> String {
        let mut root = Map::new();
        root.insert("speaker_count".to_string(), Value::from(self.speaker_count));
        let mut segments = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            let mut item = Map::new();
            item.insert("speaker".to_string(), Value::from(segment.speaker.clone()));
            item.insert("start_s".to_string(), Value::from(segment.start_s));
            item.insert("end_s".to_string(), Value::from(segment.end_s));
            item.insert("text".to_string(), Value::from(segment.text.clone()));
            segments.push(Value::Object(item));
        }
        root.insert("segments".to_string(), Value::Array(segments));
        Value::Object(root).to_string()
    }

    /// The human-readable form: one timestamped line per segment.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for segment in &self.segments {
            out.push_str(&format!(
                "[{:07.2} - {:07.2}] {}: {}\n",
                segment.start_s, segment.end_s, segment.speaker, segment.text
            ));
        }
        out
    }
}

/// Python's `round(value, 2)`: the nearest double to the two-decimal
/// rounding, ties to even. Rust's `f64::round` rounds halves away from
/// zero, so the rounding is done through the formatter instead.
fn round2(value: f64) -> f64 {
    format!("{value:.2}").parse().unwrap_or(value)
}

/// A speaker label: `speaker_` followed by digits.
fn is_speaker_label(value: &str) -> bool {
    let Some(digits) = value.strip_prefix("speaker_") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Strip the model's framing and parse the answer.
pub fn parse(raw_text: &str) -> ScribeTranscript {
    let cleaned = raw_text
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .trim()
        .to_string();
    let mut strict_ok = true;
    let parsed = match parse_json(&cleaned) {
        Some(value) => Some(value),
        None => {
            strict_ok = false;
            let unfenced = strip_code_fence(&cleaned);
            match parse_json(&unfenced) {
                Some(value) => Some(value),
                None => {
                    let left = unfenced.find('{');
                    let right = unfenced.rfind('}');
                    match (left, right) {
                        (Some(left), Some(right)) if right > left => {
                            parse_json(&unfenced[left..=right])
                        }
                        _ => None,
                    }
                }
            }
        }
    };

    let Some(parsed) = parsed else {
        return ScribeTranscript {
            speaker_count: 0,
            segments: Vec::new(),
            strict_json_ok: false,
            raw_text: raw_text.to_string(),
        };
    };
    let Some(object) = parsed.as_object() else {
        return ScribeTranscript {
            speaker_count: 0,
            segments: Vec::new(),
            strict_json_ok: false,
            raw_text: raw_text.to_string(),
        };
    };
    let Some(items) = object.get("segments").and_then(Value::as_array) else {
        return ScribeTranscript {
            speaker_count: 0,
            segments: Vec::new(),
            strict_json_ok: false,
            raw_text: raw_text.to_string(),
        };
    };

    let mut keys: Vec<&String> = object.keys().collect();
    keys.sort();
    if keys != vec!["segments", "speaker_count"] {
        strict_ok = false;
    }

    let mut segments: Vec<Segment> = Vec::with_capacity(items.len());
    for item in items {
        let Some(entry) = item.as_object() else {
            strict_ok = false;
            continue;
        };
        let mut keys: Vec<&String> = entry.keys().collect();
        keys.sort();
        if keys != vec!["end_s", "speaker", "start_s", "text"] {
            strict_ok = false;
        }
        let (Some(start), Some(end)) = (
            entry.get("start_s").and_then(Value::as_f64),
            entry.get("end_s").and_then(Value::as_f64),
        ) else {
            strict_ok = false;
            continue;
        };
        let Some(text) = entry.get("text").and_then(Value::as_str) else {
            strict_ok = false;
            continue;
        };
        let text = text.trim();
        let speaker = entry
            .get("speaker")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if !is_speaker_label(speaker) {
            strict_ok = false;
        }
        let speaker = if speaker.is_empty() {
            "speaker_0"
        } else {
            speaker
        };
        if text.is_empty() {
            strict_ok = false;
            continue;
        }
        if start < 0.0 || end <= start {
            strict_ok = false;
        }
        let start = round2(start).max(0.0);
        let end = round2(end).max(start);
        if end <= start {
            strict_ok = false;
            continue;
        }
        segments.push(Segment {
            speaker: speaker.to_string(),
            start_s: start,
            end_s: end,
            text: text.to_string(),
        });
    }

    let mut sorted = segments.clone();
    sorted.sort_by(|left, right| {
        left.start_s
            .partial_cmp(&right.start_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                left.end_s
                    .partial_cmp(&right.end_s)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    if sorted != segments {
        strict_ok = false;
    }
    segments = sorted;

    let mut speakers: Vec<&str> = segments
        .iter()
        .map(|segment| segment.speaker.as_str())
        .collect();
    speakers.sort_unstable();
    speakers.dedup();
    let speaker_count = speakers.len();

    match object.get("speaker_count") {
        Some(Value::Number(count)) if count.as_u64() == Some(speaker_count as u64) => {}
        _ => strict_ok = false,
    }

    ScribeTranscript {
        speaker_count,
        segments,
        strict_json_ok: strict_ok,
        raw_text: raw_text.to_string(),
    }
}

fn parse_json(text: &str) -> Option<Value> {
    serde_json::from_str::<Value>(text).ok()
}

/// Remove a leading ```` ```json ```` fence and a trailing one.
fn strip_code_fence(text: &str) -> String {
    let trimmed = text.trim();
    let mut out = trimmed;
    if let Some(rest) = out.strip_prefix("```") {
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        out = rest.trim_start();
    }
    if let Some(rest) = out.strip_suffix("```") {
        out = rest.trim_end();
    }
    out.to_string()
}
