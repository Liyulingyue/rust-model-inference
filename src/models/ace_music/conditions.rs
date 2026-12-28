//! The conditions the language model's plan hands to the diffusion transformer.
//!
//! The upstream builds two plain texts out of the plan
//! (`acemusic/lm/conditions.py`):
//!
//! * the **caption text** the prompt tower reads -- the instruction, the
//!   caption and the plan's metadata;
//! * the **lyric text** the lyric tower reads -- the language and the lyric.
//!
//! Both texts end with the end-of-text token, and both are tokenized by the
//! towers themselves, so nothing here needs the model.

/// The upstream's task instruction: the first line of the caption text.
pub const TASK_INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";

/// The upstream's system prompt, the same instruction with its framing.
pub const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";

/// The language code of an instrumental.
pub const INSTRUMENTAL_LANGUAGE: &str = "zxx";

/// The conditions of one song.
///
/// The fields are the plan's metadata.  A missing field is written as the
/// upstream writes it: `N/A`.
#[derive(Debug, Clone, Default)]
pub struct Condition {
    /// The song's description.
    pub caption: String,
    /// The song's words, as the user wrote them.
    pub lyrics: String,
    /// The song's length in seconds.
    pub duration_seconds: f64,
    /// The tempo.
    pub bpm: Option<String>,
    /// The time signature.
    pub timesignature: Option<String>,
    /// The key and the mode.
    pub keyscale: Option<String>,
    /// The plan's vocal language, a code such as `en`.
    pub vocal_language: Option<String>,
}

impl Condition {
    /// Build the condition from the plan's metadata and the user's input.
    pub fn new(
        caption: impl Into<String>,
        lyrics: impl Into<String>,
        duration_seconds: f64,
    ) -> Self {
        Self {
            caption: caption.into(),
            lyrics: lyrics.into(),
            duration_seconds,
            ..Self::default()
        }
    }
}

/// The upstream's `_meta_text`: a missing or placeholder value is `N/A`.
///
/// The placeholders are the ones the plan writes when it has nothing to say:
/// the empty string, `-1`, `None`, `none`, `null` and `N/A` itself.
pub fn meta_text(value: Option<&str>) -> String {
    let Some(value) = value else {
        return "N/A".to_string();
    };
    let text = value.trim();
    match text {
        "" | "-1" | "None" | "none" | "null" | "N/A" => "N/A".to_string(),
        _ => text.to_string(),
    }
}

/// The upstream's `dit_language`: the language code the DiT was trained with.
///
/// The upstream's rule, in order:
///
/// 1. lyrics with no words outside their section tags are an instrumental,
///    and an instrumental is `zxx`;
/// 2. otherwise the plan's first language code wins;
/// 3. otherwise the lyrics' own language is classified by `py3langid`.
///
/// The third step is the one the engine cannot do, and so is the upstream's:
/// `py3langid`'s model has no `nb` class (it has `no` and `nn`), and
/// `set_languages` refuses a code the model does not know, so the upstream
/// raises `ValueError: Unknown language code(s): {'nb'}` before it
/// classifies anything (`tools/oracle/ace_music/reference_language.py`
/// reproduces it).  A song whose plan carries no language therefore fails
/// on both sides.  The engine says so instead of guessing a language, so the
/// caller can give the language explicitly.
pub fn dit_language(planned: Option<&str>, lyrics: &str) -> Result<String, String> {
    let words = strip_section_tags(lyrics);
    if words.trim().is_empty() {
        return Ok(INSTRUMENTAL_LANGUAGE.to_string());
    }
    let first = planned.unwrap_or("").split(',').next().unwrap_or("").trim();
    if !first.is_empty()
        && !matches!(
            first,
            "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A"
        )
    {
        return Ok(first.to_string());
    }
    Err(
        "the plan has no language and the lyric carries words: the upstream classifies \
         the lyric with py3langid, and that classification raises in the pinned release \
         (py3langid's model has no 'nb' class, so the upstream's own song fails here \
         too) -- give the language explicitly"
            .to_string(),
    )
}

/// The words of a lyric: every section tag becomes a space.
///
/// The upstream's `dit_language` removes every bracketed span -- the section
/// markers and the timestamps alike -- and looks at what is left.  The
/// regular expression replaces the span with a space rather than with
/// nothing, so the words around a tag stay apart.
pub fn strip_section_tags(lyrics: &str) -> String {
    let mut out = String::with_capacity(lyrics.len());
    let mut rest = lyrics;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        match rest[open..].find(']') {
            Some(close) => {
                out.push(' ');
                rest = &rest[open + close + 1..];
            }
            // An unclosed bracket is not a tag: the rest of the lyric is text.
            None => {
                out.push_str(&rest[open..]);
                return out;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The upstream's `format_condition`: the caption text and the lyric text.
///
/// The caption text is the instruction, the caption and the plan's metadata;
/// the lyric text is the language and the lyric.  Both end with the
/// end-of-text token, which the towers tokenize as the special token it is.
pub fn format_condition(condition: &Condition) -> Result<(String, String), String> {
    if condition.caption.trim().is_empty() {
        return Err("The ACE-Music caption cannot be empty".into());
    }
    if !condition.duration_seconds.is_finite() || condition.duration_seconds < 0.0 {
        return Err("The ACE-Music duration must be a finite number of seconds".into());
    }
    let timesignature = {
        let text = meta_text(condition.timesignature.as_deref());
        if text == "N/A" {
            text
        } else {
            let text = text.replace("time signature", "").trim().to_string();
            if text.is_empty() {
                "N/A".to_string()
            } else {
                text
            }
        }
    };
    let metadata = format!(
        "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
        meta_text(condition.bpm.as_deref()),
        timesignature,
        meta_text(condition.keyscale.as_deref()),
        condition.duration_seconds.ceil() as i64,
    );
    let caption_text = format!(
        "# Instruction\n{TASK_INSTRUCTION}\n\n# Caption\n{}\n\n# Metas\n{metadata}<|endoftext|>\n",
        condition.caption
    );
    let language = dit_language(condition.vocal_language.as_deref(), &condition.lyrics)?;
    let lyric_text = format!(
        "# Languages\n{language}\n\n# Lyric\n{}<|endoftext|>\n",
        condition.lyrics
    );
    Ok((caption_text, lyric_text))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn condition() -> Condition {
        Condition {
            caption: "a warm acoustic guitar".into(),
            lyrics: "[Instrumental]".into(),
            duration_seconds: 30.0,
            bpm: Some("100".into()),
            timesignature: Some("4/4".into()),
            keyscale: Some("C major".into()),
            vocal_language: Some("en".into()),
        }
    }

    #[test]
    fn the_caption_text_is_the_upstreams_template() {
        let (caption, _) = format_condition(&condition()).unwrap();
        assert_eq!(
            caption,
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n\
             # Caption\na warm acoustic guitar\n\n# Metas\n\
             - bpm: 100\n- timesignature: 4/4\n- keyscale: C major\n- duration: 30 seconds\n\
             <|endoftext|>\n"
        );
    }

    #[test]
    fn the_lyric_text_is_the_upstreams_template() {
        let (_, lyric) = format_condition(&condition()).unwrap();
        // The instrumental rule comes first: a lyric without words is `zxx`
        // whatever the plan says.
        assert_eq!(
            lyric,
            "# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n"
        );
    }

    #[test]
    fn a_missing_field_is_written_as_not_available() {
        let mut condition = condition();
        condition.bpm = None;
        condition.timesignature = None;
        condition.keyscale = None;
        let (caption, _) = format_condition(&condition).unwrap();
        assert!(caption.contains("- bpm: N/A\n"), "{caption}");
        assert!(caption.contains("- timesignature: N/A\n"), "{caption}");
        assert!(caption.contains("- keyscale: N/A\n"), "{caption}");
    }

    #[test]
    fn the_placeholder_values_are_not_available() {
        for value in ["", "  ", "-1", "None", "none", "null", "N/A"] {
            assert_eq!(meta_text(Some(value)), "N/A", "{value:?}");
        }
        assert_eq!(meta_text(Some(" 100 ")), "100");
    }

    #[test]
    fn the_time_signature_loses_its_spelling() {
        let mut condition = condition();
        condition.timesignature = Some("time signature 4/4".into());
        let (caption, _) = format_condition(&condition).unwrap();
        assert!(caption.contains("- timesignature: 4/4\n"), "{caption}");
        condition.timesignature = Some("time signature".into());
        let (caption, _) = format_condition(&condition).unwrap();
        assert!(caption.contains("- timesignature: N/A\n"), "{caption}");
    }

    #[test]
    fn the_duration_is_rounded_up() {
        let mut condition = condition();
        condition.duration_seconds = 30.2;
        let (caption, _) = format_condition(&condition).unwrap();
        assert!(caption.contains("- duration: 31 seconds\n"), "{caption}");
    }

    #[test]
    fn an_instrumental_is_zxx() {
        assert_eq!(dit_language(Some("en"), "[Instrumental]").unwrap(), "zxx");
        assert_eq!(
            dit_language(Some("en"), "[Chorus]\n[00:30] [Bridge]").unwrap(),
            "zxx"
        );
        assert_eq!(dit_language(Some("en"), "").unwrap(), "zxx");
        assert_eq!(dit_language(Some("en"), "   \n  ").unwrap(), "zxx");
    }

    #[test]
    fn the_plans_first_language_code_wins() {
        assert_eq!(dit_language(Some("en"), "hello world").unwrap(), "en");
        assert_eq!(dit_language(Some("en, de"), "hello world").unwrap(), "en");
        assert_eq!(dit_language(Some(" ko "), "hello world").unwrap(), "ko");
    }

    #[test]
    fn a_placeholder_language_falls_through_to_the_classifier() {
        for planned in ["unknown", "und", "zxx", "None", "none", "null", "N/A", ""] {
            let error = dit_language(Some(planned), "hello world").unwrap_err();
            assert!(error.contains("py3langid"), "{error}");
            // The upstream's own classification raises there, so the engine
            // refuses the same way.
            assert!(error.contains("'nb'"), "{error}");
        }
    }

    #[test]
    fn the_section_tags_are_dropped() {
        assert_eq!(strip_section_tags("[Chorus]\nhello"), " \nhello");
        // The tag becomes a space, so the words around it stay apart.
        assert_eq!(strip_section_tags("[00:12] hello"), "  hello");
        assert_eq!(strip_section_tags("hello [world]"), "hello  ");
        // An unclosed bracket is text, not a tag.
        assert_eq!(strip_section_tags("hello [world"), "hello [world");
    }
}
