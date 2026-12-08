//! The JEV label set has to be pairwise distinguishable by its **first** token.
//!
//! The JEV scorer reads one logit per candidate label, and that logit is the
//! logit of the label's *first* token
//! (`src/app/jev/single.rs`, `compute_jev_result`: the label is encoded and
//! `.into_iter().next()` takes the first id). Two labels that start with the
//! same token therefore land on the same logit and cannot be told apart --
//! the scorer would silently score them as one candidate.
//!
//! That is what makes the letter labels `A..Z` safe (26 single tokens, all
//! distinct) and what makes the *numeric* labels unsafe: `1` and `10` share
//! their first token whenever the tokenizer splits `10` into `1` + `0`.
//!
//! Measured on the Qwen3-0.6B tokenizer (2026-12-08):
//!
//! * `A..Z` -- 26 of 26 are single tokens, all first tokens distinct;
//! * `1..=255` -- **246 of 255 are not single tokens** (only `1`..`9` are),
//!   and **9 groups** of labels share their first token: `1`/`10`..`19`/
//!   `100`..`199`, `2`/`20`..`29`/`200`..`255`, and `3`..`9` with their
//!   multiples of ten.
//!
//! So the high-cardinality extension cannot relabel the candidates as
//! numbers; it has to split them into groups of at most 26 (see
//! `docs/develop/TODO.md`, the JEV cardinality item). This test keeps the
//! measurement reproducible.
//!
//! ```sh
//! RMI_JEV_LABEL_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
//! cargo test --locked --test jev_label_tokens -- --ignored --nocapture
//! ```

use rust_model_inference::core::tokenizer::{BPETokenizer, EncodeOptions};
use rust_model_inference::format::ggufrs::{open_model_source, ComponentRole};
use std::collections::BTreeMap;
use std::path::Path;

fn encode(tokenizer: &BPETokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(
        text,
        EncodeOptions {
            add_special: false,
            parse_special: false,
        },
    )
}

fn open_tokenizer() -> BPETokenizer {
    let path = std::env::var("RMI_JEV_LABEL_MODEL").expect("RMI_JEV_LABEL_MODEL is required");
    let source = open_model_source(Path::new(&path), ComponentRole::Llm)
        .expect("failed to open the model source");
    BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
        .expect("failed to build the tokenizer")
}

/// The letters are the label set the scorer uses today, so they have to be
/// single tokens with pairwise distinct first tokens.
#[test]
#[ignore = "requires RMI_JEV_LABEL_MODEL"]
fn the_letter_labels_are_single_tokens_with_distinct_first_tokens() {
    let tokenizer = open_tokenizer();
    let mut firsts = BTreeMap::new();
    for letter in b'A'..=b'Z' {
        let text = (letter as char).to_string();
        let ids = encode(&tokenizer, &text);
        assert_eq!(
            ids.len(),
            1,
            "label {text:?} must be one token, got {ids:?}"
        );
        let first = ids[0];
        assert!(
            firsts.insert(first, text.clone()).is_none(),
            "labels {text:?} and {:?} share the first token {first}",
            firsts.get(&first)
        );
    }
}

/// The numeric label set: report whether it could replace the letters.
///
/// This is a measurement, not an assertion about the tokenizer: it prints
/// whether every number is a single token and whether any two numbers share
/// a first token. A tokenizer where both hold could use `1..=255` as labels;
/// the Qwen3 tokenizer cannot (see the module doc).
#[test]
#[ignore = "requires RMI_JEV_LABEL_MODEL"]
fn the_numeric_labels_are_measured_against_the_first_token_rule() {
    let tokenizer = open_tokenizer();
    let mut not_single = Vec::new();
    let mut firsts: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for number in 1..=255u32 {
        let text = number.to_string();
        let ids = encode(&tokenizer, &text);
        if ids.len() != 1 {
            not_single.push(text.clone());
        }
        if let Some(first) = ids.first().copied() {
            firsts.entry(first).or_default().push(text);
        }
    }
    let shared: Vec<_> = firsts
        .iter()
        .filter(|(_, labels)| labels.len() > 1)
        .collect();
    println!(
        "numbers that are not one token: {} of 255 (e.g. {:?})",
        not_single.len(),
        &not_single[..not_single.len().min(10)]
    );
    println!("labels sharing their first token: {} groups", shared.len());
    for (first, labels) in shared.iter().take(3) {
        println!("  first token {first}: {labels:?}");
    }
    if not_single.is_empty() && shared.is_empty() {
        println!("this tokenizer could carry the numeric label set 1..=255");
    } else {
        println!("this tokenizer cannot: the numeric label set is ambiguous here");
    }
}
