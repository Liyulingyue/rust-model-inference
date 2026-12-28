//! The upstream's anti-repetition guard
//! (`dots.scribe.mini_decoding.TextGuard`), ported rule for rule.
//!
//! A greedy decoder can lock into a loop -- the same word, or the same
//! segment, over and over until the token budget runs out -- when the
//! audio gives it little to hold on to.  The upstream's answer is a
//! logits processor that runs at every step of the greedy decode and
//! **damps** the token that would continue a repetition, so that the
//! second-best token wins instead.  It never masks anything: the penalty
//! is subtracted from the logit (25 or 50), and a token that is far
//! enough ahead still wins.
//!
//! The guard follows the answer inside its JSON, and has two rules:
//!
//! * **A stuck text value.**  A `text` value opens at the token after
//!   `"text":"` and closes at the first quote that is not escaped.  Over
//!   the value's tokens so far (`loop_penalties`): a token that is among
//!   the last three and fills a third of the recent window loses 25, and
//!   a suffix that repeats four times (one token) or three times (a
//!   longer pattern) makes its *next* token lose 50.
//! * **A third identical segment.**  A segment opens at its `speaker`
//!   key.  When the two segments before the one being written have the
//!   same length and the same tokens, the one being written is at least
//!   ten tokens in and still shorter than the second, and repeats the
//!   second token for token, the second's next token loses 50.
//!
//! Only the tokens the decoder *picked* are the answer -- the prompt is
//! not -- so the guard sees those and nothing else.

use std::collections::BTreeMap;

use crate::core::tokenizer::BPETokenizer;

/// What a token that fills the recent window loses.
const STUCK_PENALTY: f32 = 25.0;

/// What the next token of a repeating suffix -- or of a third identical
/// segment -- loses.
const REPEAT_PENALTY: f32 = 50.0;

/// The penalties on the token that would continue a repeating suffix.
///
/// The upstream's `loop_penalties`, rule for rule.  `tokens` is the tail
/// of what was written inside the text value so far.  A later rule
/// overrides an earlier one on the same token, which is why the result is
/// a map and not a list.
pub(crate) fn loop_penalties(tokens: &[u32]) -> BTreeMap<u32, f32> {
    let mut penalties = BTreeMap::new();
    if tokens.len() >= 24 {
        // A token that is among the last three and fills a third of the
        // recent window is a stuck one.  The window is the whole tail
        // when there are fewer than 32 tokens.
        let window = &tokens[tokens.len().saturating_sub(32)..];
        let recent = &window[window.len() - 3..];
        for (index, &token) in recent.iter().enumerate() {
            let first_time = !recent[..index].contains(&token);
            let stuck = window.iter().filter(|&&other| other == token).count() >= 12;
            if first_time && stuck {
                penalties.insert(token, STUCK_PENALTY);
            }
        }
    }
    // A suffix of `period` tokens repeated at the end: four times for a
    // single token, three times for a longer pattern.  Its first token is
    // the one that would come next.
    for period in 1..=16.min(tokens.len() / 3) {
        let copies = if period == 1 { 4 } else { 3 };
        let pattern = &tokens[tokens.len() - period..];
        let repeated = period * copies;
        let tail = tokens
            .len()
            .checked_sub(repeated)
            .map(|start| &tokens[start..]);
        if tail.is_some_and(|tail| tail.chunks_exact(period).all(|copy| copy == pattern)) {
            penalties.insert(pattern[0], REPEAT_PENALTY);
        }
    }
    penalties
}

/// The three tokens the guard reads the answer by: the `text` key, the
/// `speaker` key and the `":"` that ends a key and opens its value.
///
/// Named, because the three are looked up the same way and a guard built
/// on two of them swapped would run -- and never fire.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GuardTokens {
    pub text: u32,
    pub speaker: u32,
    pub separator: u32,
}

impl GuardTokens {
    /// The tokens of a dots.scribe tokenizer.
    ///
    /// The upstream looks them up the same way, and fails the same way
    /// when one is missing.
    pub(crate) fn from_tokenizer(tokenizer: &BPETokenizer) -> Result<Self, String> {
        let id = |literal: &str| {
            tokenizer.token_id(literal).ok_or_else(|| {
                format!(
                    "dots.scribe: the tokenizer has no `{literal}` token, so the \
                     anti-repetition guard cannot run (--no-text-guard turns it off)"
                )
            })
        };
        Ok(Self {
            text: id("text")?,
            speaker: id("speaker")?,
            separator: id("\":\"")?,
        })
    }
}

/// The guard over one transcription: the answer's tokens so far, and
/// where the answer is inside its JSON.
#[derive(Debug)]
pub(crate) struct TextGuard {
    text_key: u32,
    speaker_key: u32,
    separator: u32,
    ids: Vec<u32>,
    /// Where every `speaker` key starts.
    starts: Vec<usize>,
    /// Where the open text value's first token sits.
    text_start: Option<usize>,
    /// Whether the next quote is escaped by the token before it.
    escaped: bool,
}

impl TextGuard {
    pub(crate) fn new(tokens: GuardTokens) -> Self {
        Self {
            text_key: tokens.text,
            speaker_key: tokens.speaker,
            separator: tokens.separator,
            ids: Vec::new(),
            starts: Vec::new(),
            text_start: None,
            escaped: false,
        }
    }

    /// Take the token the decoder just picked.
    ///
    /// `decode` is the tokenizer's text for one token, the way the
    /// upstream's `tokenizer.decode([token])` gives it.
    pub(crate) fn advance(&mut self, token: u32, decode: &dyn Fn(u32) -> String) {
        self.ids.push(token);
        if self.text_start.is_some() {
            for character in decode(token).chars() {
                if self.escaped {
                    self.escaped = false;
                } else if character == '\\' {
                    self.escaped = true;
                } else if character == '"' {
                    self.text_start = None;
                    break;
                }
            }
        } else if token == self.separator && self.ids.len() >= 2 {
            let key = self.ids[self.ids.len() - 2];
            if key == self.text_key {
                self.text_start = Some(self.ids.len());
            } else if key == self.speaker_key {
                self.starts.push(self.ids.len() - 2);
            }
        }
    }

    /// The penalties on the next token, from the answer so far.
    pub(crate) fn penalties(&self) -> BTreeMap<u32, f32> {
        let mut result = BTreeMap::new();
        if let Some(start) = self.text_start {
            let from = start.max(self.ids.len().saturating_sub(48));
            result = loop_penalties(&self.ids[from..]);
        }
        // Only a third identical segment is discouraged, timestamps
        // included: a short reply at another time is a different segment.
        if self.starts.len() >= 3 {
            let count = self.starts.len();
            let (a, b, c) = (
                self.starts[count - 3],
                self.starts[count - 2],
                self.starts[count - 1],
            );
            let written = self.ids.len() - c;
            if 10 <= written
                && written < c - b
                && b - a == c - b
                && self.ids[a..b] == self.ids[b..c]
                && self.ids[c..] == self.ids[b..b + written]
            {
                if let Some(&next) = self.ids.get(b + written) {
                    result.insert(next, REPEAT_PENALTY);
                }
            }
        }
        result
    }

    /// One step of the logits processor.
    ///
    /// `generated` holds the tokens the decoder has picked so far: empty
    /// on the first step, which follows the prompt.  Returns the
    /// penalties that were applied.
    pub(crate) fn apply(
        &mut self,
        logits: &mut [f32],
        generated: &[u32],
        decode: &dyn Fn(u32) -> String,
    ) -> BTreeMap<u32, f32> {
        let Some(&token) = generated.last() else {
            return BTreeMap::new();
        };
        self.advance(token, decode);
        let penalties = self.penalties();
        for (&token, penalty) in &penalties {
            if let Some(logit) = logits.get_mut(token as usize) {
                *logit -= penalty;
            }
        }
        penalties
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic vocabulary: token `n` decodes to `PIECES[n - 1]`.
    const PIECES: [&str; 13] = [
        "text",
        "speaker",
        "\":\"",
        "\"",
        "\\",
        "a",
        "b",
        "c",
        "hello",
        "speaker_0",
        ",",
        "{",
        "\\\"",
    ];
    const TEXT: u32 = 1;
    const SPEAKER: u32 = 2;
    const SEPARATOR: u32 = 3;
    const QUOTE: u32 = 4;
    const BACKSLASH: u32 = 5;
    const A: u32 = 6;
    const B: u32 = 7;
    const C: u32 = 8;
    const HELLO: u32 = 9;
    const SPEAKER0: u32 = 10;
    const COMMA: u32 = 11;
    const OPEN_BRACE: u32 = 12;
    const ESCAPED_QUOTE: u32 = 13;

    fn decode(token: u32) -> String {
        PIECES[token as usize - 1].to_string()
    }

    fn guard() -> TextGuard {
        TextGuard::new(GuardTokens {
            text: TEXT,
            speaker: SPEAKER,
            separator: SEPARATOR,
        })
    }

    /// `t14`, `t15`, ... for the tokens past the vocabulary, for the cases
    /// that need a longer run of harmless tokens.
    fn decode_indexed(token: u32) -> String {
        format!("t{token}")
    }

    fn map(entries: &[(u32, f32)]) -> BTreeMap<u32, f32> {
        entries.iter().copied().collect()
    }

    fn advanced(guard: &mut TextGuard, tokens: &[u32]) {
        for &token in tokens {
            guard.advance(token, &decode);
        }
    }

    fn repeated(tokens: &[u32], copies: usize) -> Vec<u32> {
        tokens.repeat(copies)
    }

    /// `{"speaker":"speaker_0","text":"` -- the text value then opens.
    fn text_value() -> Vec<u32> {
        vec![
            QUOTE, SPEAKER, SEPARATOR, SPEAKER0, COMMA, QUOTE, TEXT, SEPARATOR,
        ]
    }

    #[test]
    fn loop_penalties_match_the_upstream() {
        // The expected maps are the upstream's own `loop_penalties`, run
        // on each of these lists.
        let cases: Vec<(Vec<u32>, Vec<(u32, f32)>)> = vec![
            (vec![], vec![]),
            (vec![1; 23], vec![(1, 50.0)]),
            (vec![1; 24], vec![(1, 50.0)]),
            ([1, 2].repeat(12), vec![(1, 50.0), (2, 25.0)]),
            ([1, 2, 3].repeat(8), vec![(1, 50.0)]),
            (
                [5; 10].into_iter().chain([1; 12]).collect(),
                vec![(1, 50.0)],
            ),
            (vec![7; 4], vec![(7, 50.0)]),
            (vec![7; 3], vec![]),
            (vec![8, 9, 8, 9, 8, 9], vec![(8, 50.0)]),
            (vec![8, 9, 8, 9], vec![]),
            (vec![3, 4, 5, 3, 4, 5, 3, 4, 5, 9], vec![]),
            (vec![3, 4, 5, 3, 4, 5, 3, 4, 6, 9], vec![]),
            (
                (1..=20)
                    .chain([1; 4])
                    .chain([2; 10])
                    .chain([3; 8])
                    .collect(),
                vec![(3, 50.0)],
            ),
        ];
        for (tokens, expected) in cases {
            assert_eq!(loop_penalties(&tokens), map(&expected), "{tokens:?}");
        }
    }

    #[test]
    fn the_longest_pattern_is_sixteen_tokens() {
        // The rule looks for patterns of up to 16 tokens: a 17-token one
        // is not seen, and a 16-token one is seen even with a phase shift
        // or 60 tokens of noise before it.  The upstream's numbers.
        let sixteen: Vec<u32> = (1..=16).collect();
        let seventeen: Vec<u32> = (1..=17).collect();
        let fifteen: Vec<u32> = (1..=15).collect();
        let cases = vec![
            (repeated(&sixteen, 3), vec![(1, 50.0)]),
            (repeated(&seventeen, 3), vec![]),
            (
                repeated(&sixteen, 2)
                    .iter()
                    .copied()
                    .chain(sixteen[..15].iter().copied())
                    .collect(),
                vec![],
            ),
            (
                repeated(&sixteen, 3)[..47]
                    .iter()
                    .copied()
                    .chain([99])
                    .collect(),
                vec![],
            ),
            (
                fifteen
                    .iter()
                    .copied()
                    .chain(repeated(&fifteen, 2))
                    .chain(fifteen[..14].iter().copied())
                    .collect(),
                vec![(15, 50.0)],
            ),
            (
                [vec![5; 60], repeated(&sixteen, 3)].concat(),
                vec![(1, 50.0)],
            ),
            (
                [vec![5; 61], repeated(&sixteen, 3)].concat(),
                vec![(1, 50.0)],
            ),
        ];
        for (tokens, expected) in cases {
            assert_eq!(loop_penalties(&tokens), map(&expected), "{tokens:?}");
        }
    }

    #[test]
    fn a_text_value_is_watched_for_its_last_forty_eight_tokens() {
        // Three copies of a 16-token pattern close a text value, however
        // much came before: the guard hands the rule the last 48 tokens,
        // which is exactly the three copies.  With 40 tokens of one
        // letter before them, that letter is stuck for the pattern's
        // first two tokens -- it is still among the last three.  The
        // upstream's numbers.
        let pattern: Vec<u32> = (14..30).collect();
        let long: [(usize, u32, f32); 3] = [(1, A, 25.0), (2, A, 25.0), (48, 14, 50.0)];
        let short: [(usize, u32, f32); 1] = [(48, 14, 50.0)];
        let cases = [
            (0, &short[..]),
            (1, &short[..]),
            (16, &short[..]),
            (17, &short[..]),
            (40, &long[..]),
        ];
        for (noise, expected) in cases {
            let mut guard = guard();
            for &token in &[QUOTE, TEXT, SEPARATOR] {
                guard.advance(token, &decode_indexed);
            }
            for _ in 0..noise {
                guard.advance(A, &decode_indexed);
            }
            let mut fired = Vec::new();
            for (index, &token) in repeated(&pattern, 3).iter().enumerate() {
                guard.advance(token, &decode_indexed);
                let penalties = guard.penalties();
                if let (Some(&token), Some(&penalty)) =
                    (penalties.keys().next(), penalties.values().next())
                {
                    fired.push((index + 1, token, penalty));
                }
            }
            assert_eq!(fired, expected, "{noise} tokens of noise");
            assert_eq!(guard.text_start, Some(3));
        }
    }

    #[test]
    fn the_guard_follows_the_answer_through_its_json() {
        // One object: a speaker key, a text value with an escaped quote,
        // then the next speaker key.  Every row is the upstream's state
        // after the token: `text_start`, `starts`, `escaped`.
        let sequence = [
            OPEN_BRACE,
            QUOTE,
            SPEAKER,
            SEPARATOR,
            SPEAKER0,
            COMMA,
            QUOTE,
            TEXT,
            SEPARATOR,
            HELLO,
            BACKSLASH,
            QUOTE,
            HELLO,
            ESCAPED_QUOTE,
            A,
            QUOTE,
            B,
            QUOTE,
            QUOTE,
            SPEAKER,
            SEPARATOR,
            SPEAKER0,
        ];
        let states: [(Option<usize>, Vec<usize>, bool); 22] = [
            (None, vec![], false),
            (None, vec![], false),
            (None, vec![], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (Some(9), vec![2], false),
            (Some(9), vec![2], false),
            (Some(9), vec![2], true),
            (Some(9), vec![2], false),
            (Some(9), vec![2], false),
            (Some(9), vec![2], false),
            (Some(9), vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2], false),
            (None, vec![2, 19], false),
            (None, vec![2, 19], false),
        ];
        let mut guard = guard();
        for (&token, (text_start, starts, escaped)) in sequence.iter().zip(states) {
            guard.advance(token, &decode);
            assert_eq!(guard.text_start, text_start, "after {token}");
            assert_eq!(guard.starts, starts, "after {token}");
            assert_eq!(guard.escaped, escaped, "after {token}");
            assert_eq!(guard.penalties(), map(&[]), "after {token}");
        }
    }

    #[test]
    fn a_stuck_text_value_loses_its_next_token() {
        // The upstream's answer for 12, 23, 24 and 40 copies of one
        // token: 50 on that token, whichever rule fired last.
        for copies in [12, 23, 24, 40] {
            let mut guard = guard();
            advanced(&mut guard, &text_value());
            advanced(&mut guard, &vec![HELLO; copies]);
            assert_eq!(guard.text_start, Some(8));
            assert_eq!(guard.penalties(), map(&[(HELLO, 50.0)]), "{copies} copies");
        }
    }

    #[test]
    fn an_alternating_text_value_penalizes_both_tokens() {
        let mut guard = guard();
        advanced(&mut guard, &text_value());
        advanced(&mut guard, &[HELLO, A].repeat(12));
        assert_eq!(guard.penalties(), map(&[(A, 25.0), (HELLO, 50.0)]));
    }

    #[test]
    fn a_third_identical_segment_loses_its_next_token() {
        // Three segments of the same tokens; the third is cut short.  The
        // third is ten tokens in when the rule fires.
        let segment = [
            QUOTE, SPEAKER, SEPARATOR, QUOTE, SPEAKER0, COMMA, A, B, C, A, B, C, A, B, C, COMMA,
        ];
        let mut sequence = vec![OPEN_BRACE];
        sequence.extend_from_slice(&segment);
        sequence.extend_from_slice(&segment);
        sequence.extend_from_slice(&segment[..12]);
        let mut guard = guard();
        for (index, &token) in sequence.iter().enumerate() {
            guard.advance(token, &decode);
            let expected: &[(u32, f32)] = match index {
                43 => &[(C, 50.0)],
                44 => &[(A, 50.0)],
                _ => &[],
            };
            assert_eq!(guard.penalties(), map(expected), "after step {index}");
        }
        assert_eq!(guard.starts, vec![2, 18, 34]);
    }

    #[test]
    fn the_third_segment_is_left_alone_once_it_is_as_long_as_the_second() {
        // Four identical segments, twelve tokens apart.  The rule fires
        // while the third is ten and eleven tokens in, and not once it has
        // reached the second's length -- nor in the token after that, the
        // fourth segment's opening quote.  The upstream's numbers.
        let segment = [
            QUOTE, SPEAKER, SEPARATOR, SPEAKER0, COMMA, A, B, C, A, B, C, COMMA,
        ];
        let mut sequence = vec![OPEN_BRACE];
        sequence.extend(repeated(&segment, 4));
        let mut guard = guard();
        let mut fired = Vec::new();
        for (index, &token) in sequence.iter().enumerate() {
            guard.advance(token, &decode);
            let step = index + 1;
            let expected: &[(u32, f32)] = match step {
                36 | 48 => &[(COMMA, 50.0)],
                37 | 49 => &[(QUOTE, 50.0)],
                _ => &[],
            };
            if !expected.is_empty() {
                fired.push(step);
            }
            assert_eq!(guard.penalties(), map(expected), "after step {step}");
        }
        assert_eq!(fired, vec![36, 37, 48, 49]);
        assert_eq!(guard.starts, vec![2, 14, 26, 38]);
    }

    #[test]
    fn a_shorter_third_segment_is_left_alone() {
        // The same, with the third segment nine tokens in: the rule wants
        // ten.
        let segment = [
            QUOTE, SPEAKER, SEPARATOR, QUOTE, SPEAKER0, COMMA, A, B, C, A, B, C, A, B, C, COMMA,
        ];
        let mut sequence = vec![OPEN_BRACE];
        sequence.extend_from_slice(&segment);
        sequence.extend_from_slice(&segment);
        sequence.extend_from_slice(&segment[..10]);
        assert_eq!(sequence.len(), 43);
        let mut guard = guard();
        advanced(&mut guard, &sequence);
        assert_eq!(guard.starts, vec![2, 18, 34]);
        assert_eq!(guard.penalties(), map(&[]));
    }

    #[test]
    fn a_different_segment_is_left_alone() {
        // The third segment repeats the second, but the first two differ:
        // this is a new segment, not a loop.
        let segment = [
            QUOTE, SPEAKER, SEPARATOR, QUOTE, SPEAKER0, COMMA, A, B, C, A, B, C, A, B, C, COMMA,
        ];
        let other = [
            QUOTE, SPEAKER, SEPARATOR, QUOTE, SPEAKER0, COMMA, C, B, A, C, B, A, C, B, A, COMMA,
        ];
        let mut sequence = vec![OPEN_BRACE];
        sequence.extend_from_slice(&other);
        sequence.extend_from_slice(&segment);
        sequence.extend_from_slice(&segment[..12]);
        let mut guard = guard();
        advanced(&mut guard, &sequence);
        assert_eq!(guard.penalties(), map(&[]));
    }

    #[test]
    fn the_processor_leaves_the_first_step_alone() {
        let mut guard = guard();
        let mut logits = vec![0.0; 16];
        assert_eq!(guard.apply(&mut logits, &[], &decode), map(&[]));
        assert_eq!(logits, vec![0.0; 16]);
        assert_eq!(guard.ids, Vec::<u32>::new());
    }

    #[test]
    fn the_processor_damps_the_repeating_token() {
        // The decode loop's order: the logits of a step are handed over
        // with the tokens picked before it, then the picked token joins
        // them.
        let mut picked: Vec<u32> = Vec::new();
        let mut guard = guard();
        let mut logits = vec![0.0; 16];
        let mut fired_at = Vec::new();
        let to_pick = text_value()
            .iter()
            .copied()
            .chain([HELLO; 30])
            .collect::<Vec<_>>();
        for (step, &token) in to_pick.iter().enumerate() {
            logits.fill(0.0);
            let penalties = guard.apply(&mut logits, &picked, &decode);
            assert!(penalties.iter().all(|(&token, _)| token == HELLO));
            if logits[HELLO as usize] != 0.0 {
                assert_eq!(logits[HELLO as usize], -50.0, "at step {step}");
                fired_at.push(step);
            }
            assert!(
                logits
                    .iter()
                    .enumerate()
                    .all(|(index, &value)| index == HELLO as usize || value == 0.0),
                "at step {step}"
            );
            picked.push(token);
        }
        assert_eq!(guard.text_start, Some(8));
        // The text value holds its fourth copy at step 12 -- four single
        // tokens are the first repeat -- and every step after that.
        assert_eq!(fired_at, (12..=37).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod random_cases {
    use super::*;
    use std::collections::BTreeMap;

    /// The upstream's answer on 400 random answers, step by step, written
    /// by `tools/oracle/dots_scribe/guard_cases.py`.
    const CASES: &str = include_str!("../../../tools/oracle/dots_scribe/guard_cases.txt");

    /// The same synthetic vocabulary as `tests::PIECES`.
    const PIECES: [&str; 13] = [
        "text",
        "speaker",
        "\":\"",
        "\"",
        "\\",
        "a",
        "b",
        "c",
        "hello",
        "speaker_0",
        ",",
        "{",
        "\\\"",
    ];

    fn decode(token: u32) -> String {
        PIECES[token as usize - 1].to_string()
    }

    /// Every case, every step: the port's penalties are the upstream's.
    #[test]
    fn the_port_matches_the_upstream_on_random_answers() {
        let mut cases = 0usize;
        let mut firings = 0usize;
        for line in CASES
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
        {
            let (tokens, events) = line.split_once('|').expect("a case is <tokens>|<events>");
            let tokens: Vec<u32> = tokens
                .split(',')
                .filter(|token| !token.is_empty())
                .map(|token| token.parse().expect("a token id"))
                .collect();
            let mut expected: BTreeMap<usize, BTreeMap<u32, f32>> = BTreeMap::new();
            for event in events.split(';').filter(|event| !event.is_empty()) {
                let (step, penalty) = event
                    .split_once(':')
                    .expect("an event is <step>:<token>=<penalty>");
                let (token, penalty) = penalty
                    .split_once('=')
                    .expect("an event is <step>:<token>=<penalty>");
                expected
                    .entry(step.parse().expect("a step"))
                    .or_default()
                    .insert(
                        token.parse().expect("a token id"),
                        penalty.parse().expect("a penalty"),
                    );
            }
            firings += expected.values().map(BTreeMap::len).sum::<usize>();
            let mut guard = TextGuard::new(GuardTokens {
                text: 1,
                speaker: 2,
                separator: 3,
            });
            for (index, &token) in tokens.iter().enumerate() {
                guard.advance(token, &decode);
                let step = index + 1;
                assert_eq!(
                    guard.penalties(),
                    expected.get(&step).cloned().unwrap_or_default(),
                    "case {cases} at step {step}"
                );
            }
            cases += 1;
        }
        // The totals are pinned too, so an emptied file cannot pass.
        assert_eq!(cases, 400);
        assert_eq!(firings, 7_693);
    }
}
