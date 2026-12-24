//! The condition format against the upstream's reference.
//!
//! ```sh
//! python tools/oracle/ace_music/reference_conditions.py \
//!   --cases tools/oracle/ace_music/condition_cases.json --dump /tmp/conditions.bin
//!
//! RMI_ACE_CONDITION_CASES=tools/oracle/ace_music/condition_cases.json \
//! RMI_ACE_CONDITION_DUMP=/tmp/conditions.bin \
//!   cargo test --profile release-fast --lib ace_music::conditions_tests -- --ignored --nocapture
//! ```
//!
//! The reference is the upstream's `acemusic/lm/conditions.py`, transcribed
//! into `tools/oracle/ace_music/reference_conditions.py`: the two texts the
//! diffusion transformer reads, the metadata rules and the language rule.

use super::conditions::{format_condition, Condition};

/// Read the reference's dump: two texts per case, each a little-endian
/// `uint32` length followed by that many UTF-8 bytes.
fn read_dump(path: &str) -> Vec<(String, String)> {
    let raw = std::fs::read(path).expect("the condition dump is missing");
    let mut cursor = 0usize;
    let mut texts = Vec::new();
    while cursor < raw.len() {
        let mut texts_of_case = Vec::new();
        for _ in 0..2 {
            let length = u32::from_le_bytes(
                raw[cursor..cursor + 4]
                    .try_into()
                    .expect("the condition dump's length is truncated"),
            ) as usize;
            cursor += 4;
            let text = String::from_utf8(raw[cursor..cursor + length].to_vec())
                .expect("the condition dump is not UTF-8");
            cursor += length;
            texts_of_case.push(text);
        }
        texts.push((texts_of_case[0].clone(), texts_of_case[1].clone()));
    }
    texts
}

/// Read one case out of the JSON file.
fn read_case(case: &serde_json::Value) -> Condition {
    let text = |key: &str| {
        case.get(key)
            .and_then(|value| value.as_str())
            .map(|value| value.to_string())
    };
    Condition {
        caption: case
            .get("caption")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_string(),
        lyrics: case
            .get("lyrics")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_string(),
        duration_seconds: case
            .get("duration_seconds")
            .and_then(|value| value.as_f64())
            .unwrap_or_default(),
        bpm: text("bpm"),
        timesignature: text("timesignature"),
        keyscale: text("keyscale"),
        vocal_language: text("vocal_language"),
    }
}

/// The engine's condition texts are the upstream's.
#[test]
#[ignore = "requires RMI_ACE_CONDITION_CASES and RMI_ACE_CONDITION_DUMP"]
fn the_conditions_match_the_reference() {
    let cases_path = std::env::var("RMI_ACE_CONDITION_CASES").unwrap();
    let dump_path = std::env::var("RMI_ACE_CONDITION_DUMP").unwrap();
    let raw = std::fs::read_to_string(&cases_path).expect("the condition cases are missing");
    let cases: serde_json::Value =
        serde_json::from_str(&raw).expect("the condition cases are not JSON");
    let cases = cases
        .as_array()
        .expect("the condition cases are not a list");
    let expected = read_dump(&dump_path);
    assert_eq!(
        expected.len(),
        cases.len(),
        "the reference dump holds {} cases, the file holds {}",
        expected.len(),
        cases.len()
    );

    for (index, case) in cases.iter().enumerate() {
        let condition = read_case(case);
        let (caption_text, lyric_text) = format_condition(&condition).unwrap();
        assert_eq!(
            caption_text, expected[index].0,
            "the caption text of case {index} differs"
        );
        assert_eq!(
            lyric_text, expected[index].1,
            "the lyric text of case {index} differs"
        );
    }

    println!(
        "[ace-music] {} condition texts match the reference",
        expected.len()
    );
}
