//! The language rule against the upstream's reference.
//!
//! ```sh
//! python tools/oracle/ace_music/reference_language.py \
//!   --cases tools/oracle/ace_music/language_cases.json --dump /tmp/languages.txt
//!
//! RMI_ACE_LANGUAGE_CASES=tools/oracle/ace_music/language_cases.json \
//! RMI_ACE_LANGUAGE_DUMP=/tmp/languages.txt \
//!   cargo test --profile release-fast --lib ace_music::language_tests -- --ignored --nocapture
//! ```
//!
//! The reference is the upstream's `acemusic/lm/conditions.py`, transcribed
//! into `tools/oracle/ace_music/reference_language.py` **with** the
//! `py3langid` fallback.  The dump holds one line per case: the language
//! code, or `!` followed by the exception's type and message when the
//! upstream's own rule raises.
//!
//! The upstream's third rule raises in the pinned release -- `py3langid`'s
//! model has no `nb` class -- so the cases that fall through to it expect
//! the engine to refuse as well.

use super::conditions::dit_language;

/// The engine's language rule is the upstream's, including where it raises.
#[test]
#[ignore = "requires RMI_ACE_LANGUAGE_CASES and RMI_ACE_LANGUAGE_DUMP"]
fn the_language_rule_matches_the_reference() {
    let cases_path = std::env::var("RMI_ACE_LANGUAGE_CASES").unwrap();
    let dump_path = std::env::var("RMI_ACE_LANGUAGE_DUMP").unwrap();
    let raw = std::fs::read_to_string(&cases_path).expect("the language cases are missing");
    let cases: serde_json::Value =
        serde_json::from_str(&raw).expect("the language cases are not JSON");
    let cases = cases.as_array().expect("the language cases are not a list");
    let expected = std::fs::read_to_string(&dump_path).expect("the language dump is missing");
    let expected: Vec<&str> = expected.lines().collect();
    assert_eq!(
        expected.len(),
        cases.len(),
        "the reference dump holds {} cases, the file holds {}",
        expected.len(),
        cases.len()
    );

    for (index, case) in cases.iter().enumerate() {
        let planned = case
            .get("vocal_language")
            .and_then(|value| value.as_str())
            .map(|value| value.to_string());
        let lyrics = case
            .get("lyrics")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let language = dit_language(planned.as_deref(), lyrics);
        match (language, expected[index]) {
            (Ok(language), expected) => assert_eq!(
                language, expected,
                "case {index} differs: the engine says {language}, the reference says {expected}"
            ),
            (Err(error), expected) => {
                assert!(
                    expected.starts_with('!'),
                    "case {index}: the engine refuses ({error}), the reference says {expected}"
                );
                // The reference's own failure is the `py3langid` one, and the
                // engine says so.
                assert!(
                    expected.contains("Unknown language code(s): {'nb'}"),
                    "case {index}: the reference failed differently: {expected}"
                );
            }
        }
    }

    println!(
        "[ace-music] {} language cases match the reference",
        expected.len()
    );
}
