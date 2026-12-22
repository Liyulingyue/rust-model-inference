//! The stage protocol: the plan, the ABC score and the music tokens.
//!
//! The upstream's language model runs three stages out of one set of weights
//! (`acemusic/lm/stages.py`):
//!
//! | stage | its prompt | what it may emit |
//! | --- | --- | --- |
//! | `plan` | the chat prompt with the caption, the lyric and the reference | any token but a music token; it ends at `</think>` |
//! | `abc` | the chat prompt, the plan and `<abc>` | the text vocabulary only; it ends at `</abc>` |
//! | `music` | the chat prompt, the plan, the ABC score | the music tokens only |
//!
//! The vocabulary rules are a hard boundary, not a preference: the music
//! tokens are the DiT's input, and the text stages must not put anything
//! else in front of it. The upstream masks the logits before it samples
//! (`acemusic/backend/pytorch/lm_transformers.py`):
//!
//! ```python
//! if stage == "plan":
//!     allowed[self.first : self.last + 1] = False
//! elif stage == "abc":
//!     allowed[self.text_limit :] = False
//! elif stage == "music":
//!     allowed[:] = False
//!     allowed[self.first : self.last + 1] = True
//!     for token in self.stops:
//!         allowed[token] = True
//! ```

use crate::models::ace_music::AceMusicConfig;

/// The three stages of the language model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// The private planning pass: the model writes the song's plan as YAML.
    Plan,
    /// The ABC score, when the plan asks for one.
    Abc,
    /// The music tokens the DiT turns into audio.
    Music,
}

impl Stage {
    /// The stage's name, as the upstream reports it.
    pub fn name(self) -> &'static str {
        match self {
            Stage::Plan => "plan",
            Stage::Abc => "abc",
            Stage::Music => "music",
        }
    }
}

/// The upstream's system prompt (`acemusic/lm/contract.py`).
pub const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";

/// The upstream's `contract.prepare_user_prompt`: the caption and the lyric.
pub fn prepare_user_prompt(caption: &str, lyrics: &str) -> Result<String, String> {
    let caption = caption.trim_start_matches('\u{feff}').trim();
    if caption.is_empty() {
        return Err("The ACE-Music caption cannot be empty".into());
    }
    let lyrics = lyrics
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let normalized: Vec<&str> = lyrics.lines().map(|line| line.trim()).collect();
    let normalized = if is_instrumental_lyric(&normalized) {
        "[Instrumental]".to_string()
    } else {
        normalized.join("\n")
    };
    let prompt = format!("# Caption\n{caption}\n\n# Lyric\n{normalized}\n");
    Ok(prompt.chars().take(4096).collect())
}

/// Whether the lyric carries no words: empty, or only section markers.
///
/// The upstream's `contract.is_instrumental_lyric`: a line that is only a
/// `[*]` marker or only bracketed sections (with optional timestamps) is a
/// structure marker, not a word.
fn is_instrumental_lyric(lines: &[&str]) -> bool {
    for line in lines {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        if is_marker_only(stripped) {
            continue;
        }
        return false;
    }
    true
}

/// Whether the line is a structure marker and nothing else.
///
/// The upstream's rule is a regular expression
/// (``contract.is_instrumental_lyric``): a run of optional `[mm:ss]`
/// timestamps followed by one or more bracketed sections, or the single
/// `[*]` marker.
fn is_marker_only(line: &str) -> bool {
    let line = line.trim();
    // The `[*]` marker.
    if let Some(inner) = bracketed(line) {
        if inner.trim().trim_matches('*').trim().is_empty() {
            return true;
        }
    }
    let mut rest = line;
    // The optional timestamps.
    while let Some(inner) = bracketed(rest) {
        if !is_timestamp(inner) {
            break;
        }
        rest = rest[inner.len() + 2..].trim_start();
    }
    // One or more bracketed sections.
    let mut sections = 0;
    while let Some(inner) = bracketed(rest) {
        if inner.is_empty() {
            return false;
        }
        sections += 1;
        rest = rest[inner.len() + 2..].trim_start();
    }
    sections > 0 && rest.is_empty()
}

/// The content of the bracket the line starts with, if it starts with one.
fn bracketed(line: &str) -> Option<&str> {
    let rest = line.strip_prefix('[')?;
    let close = rest.find(']')?;
    Some(&rest[..close])
}

/// Whether the bracket's content is a `[mm:ss]` timestamp.
fn is_timestamp(inner: &str) -> bool {
    let Some((minutes, seconds)) = inner.split_once(':') else {
        return false;
    };
    !minutes.is_empty()
        && minutes.len() <= 2
        && minutes.chars().all(|value| value.is_ascii_digit())
        && seconds.len() == 2
        && seconds.chars().all(|value| value.is_ascii_digit())
}

/// The upstream's `contract.build_chat_prompt`.
pub fn build_chat_prompt(user_prompt: &str) -> String {
    format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n",
        SYSTEM_PROMPT.trim_end()
    )
}

/// The prompt of the plan stage.
///
/// The upstream appends the reference and the `use_abc` flag to the user
/// prompt (`acemusic/lm/stages.py`).
pub fn plan_prompt(caption: &str, lyrics: &str, use_abc: bool) -> Result<String, String> {
    let user = prepare_user_prompt(caption, lyrics)?;
    Ok(build_chat_prompt(&format!(
        "{user}\n\n# Reference\nnone\nuse_abc: {}",
        if use_abc { "true" } else { "false" }
    )))
}

/// The prompt of the ABC stage: the chat prompt, the plan and the marker.
pub fn abc_prompt(chat_prompt: &str, plan: &str) -> String {
    format!("{chat_prompt}{plan}\n<abc>\n")
}

/// The prompt of the music stage: the chat prompt, the plan and the score.
pub fn music_prompt(chat_prompt: &str, plan: &str, score: &str) -> String {
    format!("{chat_prompt}{plan}\n<abc>\n{score}\n\n")
}

/// The prompt of the music stage of a song without an ABC score.
///
/// The upstream's own layout: the chat prompt, the plan and a blank line
/// where the score would be.
pub fn music_prompt_without_score(chat_prompt: &str, plan: &str) -> String {
    format!("{chat_prompt}{plan}\n\n")
}

impl AceMusicConfig {
    /// The vocabulary rules the stages follow.
    pub fn vocabulary(&self) -> StageVocabulary {
        StageVocabulary {
            music_first: self.music_token_first,
            music_last: self.music_token_last,
            text_limit: self.text_limit,
        }
    }
}

/// The vocabulary rules the stages follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageVocabulary {
    /// The first music token.
    pub music_first: u32,
    /// The last music token.
    pub music_last: u32,
    /// The first id outside the text vocabulary: the end-of-text id.
    pub text_limit: u32,
}

impl StageVocabulary {
    /// Whether an id belongs to the music block.
    pub fn is_music_token(&self, id: u32) -> bool {
        id >= self.music_first && id <= self.music_last
    }

    /// Whether a stage may emit an id.
    ///
    /// `stops` are the ids that end the music stage: the upstream's
    /// `contract.stop_token_ids`, the end-of-text and the end-of-turn.
    pub fn allows(&self, stage: Stage, id: u32, stops: &[u32]) -> bool {
        match stage {
            Stage::Plan => !self.is_music_token(id),
            Stage::Abc => id < self.text_limit,
            Stage::Music => self.is_music_token(id) || stops.contains(&id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's vocabulary: the text ends at the end-of-text id and the
    /// music block is the last 32768 ids.
    fn vocabulary() -> StageVocabulary {
        StageVocabulary {
            music_first: 248077,
            music_last: 280844,
            text_limit: 248044,
        }
    }

    #[test]
    fn the_plan_stage_may_not_emit_a_music_token() {
        let vocabulary = vocabulary();
        assert!(vocabulary.allows(Stage::Plan, 42, &[]));
        assert!(vocabulary.allows(Stage::Plan, 248068, &[]));
        assert!(!vocabulary.allows(Stage::Plan, 248077, &[]));
        assert!(!vocabulary.allows(Stage::Plan, 280844, &[]));
    }

    #[test]
    fn the_abc_stage_may_only_emit_text() {
        let vocabulary = vocabulary();
        assert!(vocabulary.allows(Stage::Abc, 0, &[]));
        assert!(vocabulary.allows(Stage::Abc, 248043, &[]));
        assert!(!vocabulary.allows(Stage::Abc, 248044, &[]));
        assert!(!vocabulary.allows(Stage::Abc, 248077, &[]));
    }

    #[test]
    fn the_music_stage_may_only_emit_music_tokens() {
        let vocabulary = vocabulary();
        assert!(vocabulary.allows(Stage::Music, 248077, &[]));
        assert!(vocabulary.allows(Stage::Music, 280844, &[]));
        assert!(!vocabulary.allows(Stage::Music, 42, &[]));
        assert!(!vocabulary.allows(Stage::Music, 248044, &[]));
        // The stop ids end the stage, so they are allowed.
        assert!(vocabulary.allows(Stage::Music, 248044, &[248044, 248046]));
    }

    #[test]
    fn the_user_prompt_holds_the_caption_and_the_lyric() {
        let prompt = prepare_user_prompt("a warm guitar", "[Instrumental]").unwrap();
        assert_eq!(
            prompt,
            "# Caption\na warm guitar\n\n# Lyric\n[Instrumental]\n"
        );
    }

    #[test]
    fn an_empty_lyric_becomes_the_instrumental_marker() {
        let prompt = prepare_user_prompt("a warm guitar", "  \n  ").unwrap();
        assert!(prompt.contains("# Lyric\n[Instrumental]\n"));
        assert!(prepare_user_prompt("   ", "[Instrumental]").is_err());
    }

    #[test]
    fn a_lyric_with_words_is_kept() {
        let prompt = prepare_user_prompt("a song", "hello\nworld").unwrap();
        assert!(prompt.contains("# Lyric\nhello\nworld\n"));
    }

    #[test]
    fn a_lyric_of_section_markers_is_instrumental() {
        for lyric in [
            "[*]",
            "[Chorus]",
            "[00:12] [Chorus]",
            "[00:12.00] [Chorus]",
            "[Verse]\n[00:30] [Bridge]",
        ] {
            let prompt = prepare_user_prompt("a song", lyric).unwrap();
            assert!(
                prompt.contains("# Lyric\n[Instrumental]\n"),
                "{lyric} should be instrumental"
            );
        }
    }

    #[test]
    fn a_timestamp_alone_is_a_word() {
        // The upstream's rule wants a bracketed section after the timestamps.
        let prompt = prepare_user_prompt("a song", "[00:12]").unwrap();
        assert!(prompt.contains("# Lyric\n[00:12]\n"));
    }

    #[test]
    fn the_chat_prompt_is_the_upstream_template() {
        let prompt = build_chat_prompt("# Caption\nx\n");
        assert!(prompt.starts_with("<|im_start|>system\n# Instruction\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
        assert!(prompt.contains("<|im_start|>user\n# Caption\nx\n<|im_end|>\n"));
    }

    #[test]
    fn the_stage_prompts_carry_their_markers() {
        let chat = build_chat_prompt("user");
        assert!(abc_prompt(&chat, "<think>plan</think>").ends_with("<think>plan</think>\n<abc>\n"));
        assert!(music_prompt(&chat, "plan", "K:C\n").ends_with("plan\n<abc>\nK:C\n\n\n"));
    }

    #[test]
    fn the_plan_prompt_names_the_reference_and_the_flag() {
        let prompt = plan_prompt("a warm guitar", "[Instrumental]", false).unwrap();
        assert!(prompt.contains("# Reference\nnone\nuse_abc: false<|im_end|>"));
        let prompt = plan_prompt("a warm guitar", "[Instrumental]", true).unwrap();
        assert!(prompt.contains("use_abc: true<|im_end|>"));
    }
}
