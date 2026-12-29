//! The language model's plan: the YAML the planning stage writes.
//!
//! The upstream reads the plan with `yaml.safe_load`
//! (`acemusic/lm/contract.py`) and keeps six fields out of it.  The plan is
//! a flat mapping, and a value may run over several lines -- the caption
//! usually does -- which YAML folds into one line.
//!
//! Only the subset the plans use is parsed here: a flat mapping of
//! `key: value` lines, with folded continuation lines and plain scalars.

/// The plan's metadata: the six fields the upstream reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// The song's description.
    pub caption: Option<String>,
    /// The tempo.
    pub bpm: Option<String>,
    /// The key and the mode.
    pub keyscale: Option<String>,
    /// The time signature.
    pub timesignature: Option<String>,
    /// The song's length, in seconds.
    pub duration: Option<String>,
    /// The vocal language, a code such as `en`.
    pub language: Option<String>,
}

/// The upstream's `extract_cot`: the plan and whether it was closed.
///
/// The plan is the text up to the `</think>` marker; the flag says whether
/// that marker was there, so an unfinished plan can be told from a finished
/// one.
pub fn extract_cot(text: &str) -> (String, bool) {
    match text.split_once("</think>") {
        Some((head, _)) => (format!("{head}</think>"), true),
        None => (text.to_string(), false),
    }
}

/// The upstream's `usable_caption`: a description, or nothing.
///
/// The placeholders the plan writes when it has no description to give are
/// not descriptions.
pub fn usable_caption(value: &str) -> Option<String> {
    let text = value.trim();
    if text.is_empty() {
        return None;
    }
    let folded = text.to_lowercase();
    if matches!(folded.as_str(), "n/a" | "none" | "null") {
        return None;
    }
    Some(text.to_string())
}

/// Parse the plan.
///
/// The upstream parses the plan as YAML and keeps the six fields it knows.
/// The values are the YAML scalars as Python would print them: a number is
/// normalised (`100` stays `100`, `100.5` stays `100.5`), everything else
/// keeps its text.
pub fn parse_plan(cot: &str) -> Result<Plan, String> {
    let body = cot.replace("<think>", "").replace("</think>", "");
    let fields = parse_fields(&body);
    let mut plan = Plan::default();
    for (key, value) in fields {
        // The upstream drops the values it has nothing to say about.
        if value.is_empty() || value == "N/A" {
            continue;
        }
        match key.as_str() {
            "caption" => plan.caption = usable_caption(&value),
            "bpm" => plan.bpm = Some(value),
            "keyscale" => plan.keyscale = Some(value),
            "timesignature" => plan.timesignature = Some(value),
            "duration" => plan.duration = Some(value),
            "language" => plan.language = Some(value),
            _ => {}
        }
    }
    Ok(plan)
}

/// Parse a flat YAML mapping into its fields.
///
/// A line that starts a field is `key: value`; the lines that follow it and
/// are indented further continue that value, which YAML folds into one line.
fn parse_fields(body: &str) -> Vec<(String, String)> {
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut current: Option<(String, Vec<String>)> = None;
    for line in body.lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            continue;
        }
        let indented = trimmed.starts_with(' ') || trimmed.starts_with('\t');
        if !indented {
            if let Some((key, parts)) = current.take() {
                fields.push((key, fold(&parts)));
            }
            let Some((key, value)) = split_field(trimmed) else {
                continue;
            };
            current = Some((key, vec![value]));
        } else if let Some((_, parts)) = current.as_mut() {
            parts.push(trimmed.trim().to_string());
        }
    }
    if let Some((key, parts)) = current.take() {
        fields.push((key, fold(&parts)));
    }
    fields
}

/// Split a `key: value` line.
fn split_field(line: &str) -> Option<(String, String)> {
    let (key, value) = line.split_once(':')?;
    let key = key.trim();
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((key.to_string(), scalar(value.trim())))
}

/// Fold the parts of a value into one line, the way YAML folds a plain
/// multi-line scalar.
fn fold(parts: &[String]) -> String {
    parts
        .iter()
        .filter(|part| !part.is_empty())
        .cloned()
        .collect::<Vec<String>>()
        .join(" ")
}

/// A YAML scalar, as Python would print it.
///
/// A quoted scalar loses its quotes, a number is normalised and everything
/// else keeps its text.
fn scalar(text: &str) -> String {
    let text = text.trim();
    if text.len() >= 2 {
        let bytes = text.as_bytes();
        if (bytes[0] == b'"' && bytes[text.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[text.len() - 1] == b'\'')
        {
            return text[1..text.len() - 1].to_string();
        }
    }
    if let Some(value) = integer(text) {
        return value;
    }
    if let Some(value) = float(text) {
        return value;
    }
    text.to_string()
}

/// A decimal integer, as Python prints it.
fn integer(text: &str) -> Option<String> {
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse::<i64>().ok().map(|value| value.to_string())
}

/// A decimal float, as Python prints it.
///
/// PyYAML's float pattern needs a dot: `1e2` is a string there, and so it is
/// here.
fn float(text: &str) -> Option<String> {
    let body = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (mantissa, exponent) = match body.split_once(|c| c == 'e' || c == 'E') {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (body, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (mantissa, None),
    };
    if whole.is_empty() || !whole.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if let Some(fraction) = fraction {
        if fraction.is_empty() || !fraction.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
    }
    if let Some(exponent) = exponent {
        let exponent = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
        if exponent.is_empty() || !exponent.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
    }
    if fraction.is_none() {
        return None;
    }
    text.parse::<f64>().ok().map(|value| format!("{value:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_holds_the_six_fields() {
        let plan = parse_plan(
            "<think>\nbpm: 100\ncaption: a warm guitar\nduration: 30\nkeyscale: C major\n\
             language: en\ntimesignature: 4/4\n</think>",
        )
        .unwrap();
        assert_eq!(plan.bpm.as_deref(), Some("100"));
        assert_eq!(plan.caption.as_deref(), Some("a warm guitar"));
        assert_eq!(plan.duration.as_deref(), Some("30"));
        assert_eq!(plan.keyscale.as_deref(), Some("C major"));
        assert_eq!(plan.language.as_deref(), Some("en"));
        assert_eq!(plan.timesignature.as_deref(), Some("4/4"));
    }

    #[test]
    fn a_folded_caption_becomes_one_line() {
        let plan = parse_plan(concat!(
            "<think>\n",
            "bpm: 100\n",
            "caption: A bright and uplifting acoustic pop track driven by\n",
            "  crisp, strummed steel-string\n",
            "  guitars that establish an inviting chord\n",
            "  progression.\n",
            "</think>",
        ))
        .unwrap();
        assert_eq!(
            plan.caption.as_deref(),
            Some(
                "A bright and uplifting acoustic pop track driven by crisp, strummed \
                 steel-string guitars that establish an inviting chord progression."
            )
        );
    }

    #[test]
    fn a_placeholder_is_not_a_value() {
        let plan = parse_plan("<think>\nbpm: N/A\ncaption: N/A\nduration: 30\n</think>").unwrap();
        assert_eq!(plan.bpm, None);
        assert_eq!(plan.caption, None);
        assert_eq!(plan.duration.as_deref(), Some("30"));
    }

    #[test]
    fn a_placeholder_caption_is_not_a_description() {
        assert_eq!(usable_caption("N/A"), None);
        assert_eq!(usable_caption("none"), None);
        assert_eq!(usable_caption("null"), None);
        assert_eq!(usable_caption("  "), None);
        assert_eq!(usable_caption(" a song "), Some("a song".to_string()));
    }

    #[test]
    fn the_numbers_are_normalised_the_way_python_prints_them() {
        assert_eq!(scalar("100"), "100");
        assert_eq!(scalar("100.5"), "100.5");
        assert_eq!(scalar("100.0"), "100.0");
        // PyYAML's float pattern needs a dot, so this stays a string.
        assert_eq!(scalar("1e2"), "1e2");
        assert_eq!(scalar("4/4"), "4/4");
        assert_eq!(scalar("C major"), "C major");
        assert_eq!(scalar("\"quoted\""), "quoted");
    }

    #[test]
    fn the_plan_is_closed_by_the_marker() {
        let (text, complete) = extract_cot("<think>\nbpm: 100\n</think>");
        assert!(complete);
        assert_eq!(text, "<think>\nbpm: 100\n</think>");
        let (text, complete) = extract_cot("<think>\nbpm: 100\n");
        assert!(!complete);
        assert_eq!(text, "<think>\nbpm: 100\n");
    }
}
