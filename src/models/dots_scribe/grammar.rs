//! The upstream's JSON grammar constraint, ported.
//!
//! The upstream compiles the answer's schema into an XGrammar grammar
//! (`dots_scribe/mini_decoding.py`: `compile_json_schema(schema,
//! any_whitespace=False, separators=(",", ":"))`) and masks the logits
//! with it at every step of the greedy decode.  The mask is the same thing
//! as a small automaton over the answer's bytes, plus one vocabulary mask
//! per automaton state -- which is what this is.
//!
//! What the upstream's grammar accepts (xgrammar 0.1.33, measured: the
//! `tools/oracle/dots_scribe/grammar_cases.py` script writes down its
//! answers, and the tests here replay them).  One compact JSON object, its
//! keys in the schema's order and no others, no whitespace anywhere:
//!
//! ```text
//! {"speaker_count":INT,"segments":[SEG,SEG,...]}
//! SEG = {"speaker":"speaker_N","start_s":NUM,"end_s":NUM,"text":STR}
//! INT = 0 | -?[1-9][0-9]*
//! NUM = -?(0 | [1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
//! N   = [0-9] | [1-9][0-9]
//! ```
//!
//! The strings are **bytes**, not characters: a token is allowed when its
//! bytes keep the answer a prefix of that language.  A string holds the
//! ASCII characters from a space to DEL (except `"` and `\`), a character
//! written as a UTF-8 shape (a lead byte `C0`..`F7` and one to three
//! continuation bytes `80`..`BF`), or an escape (`" \ / b f n r t`, and
//! `u` with four hex digits).  The shape is XGrammar's own: it does not
//! reject an overlong encoding or a surrogate, only the bytes that cannot
//! be a character at all (`F8`..`FF`).
//!
//! A token whose text holds a NUL byte is cut there, as XGrammar cuts it.
//! The two stop tokens are allowed once the answer is complete, and then
//! they are the only tokens that are.

use std::collections::HashMap;

use crate::core::tokenizer::BPETokenizer;

/// What a hidden token's logit is set to.  Finite, because the sampler
/// refuses non-finite logits, and below any logit a model produces.
const MASKED_LOGIT: f32 = -1.0e30;

/// The automaton's nodes: the segment is compiled once per place it
/// appears, so there are a few hundred.
const WORDS: usize = 8;

/// The node the whole answer ends at.
const MATCH: usize = 0;

/// A set of automaton nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Bits([u64; WORDS]);

impl Bits {
    fn single(node: usize) -> Self {
        let mut bits = Self::default();
        bits.put(node);
        bits
    }

    fn put(&mut self, node: usize) {
        self.0[node / 64] |= 1 << (node % 64);
    }

    fn has(&self, node: usize) -> bool {
        self.0[node / 64] >> (node % 64) & 1 == 1
    }

    fn is_empty(&self) -> bool {
        self.0 == [0; WORDS]
    }

    fn union(&mut self, other: &Self) {
        for (mine, theirs) in self.0.iter_mut().zip(other.0) {
            *mine |= theirs;
        }
    }

    fn nodes(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(word, &bits)| {
            (0..64)
                .filter(move |bit| bits >> bit & 1 == 1)
                .map(move |bit| word * 64 + bit)
        })
    }
}

/// What a transition consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// One byte.
    Byte(u8),
    /// The bytes in a range.
    Range(u8, u8),
    /// A digit.
    Digit,
    /// A digit but not zero.
    NonZeroDigit,
    /// A hex digit.
    HexDigit,
    /// The bytes of a JSON string's content: from a space to DEL, except
    /// the quote and the backslash.
    StringByte,
    /// The bytes that continue a character.
    Continuation,
}

impl Class {
    fn has(self, byte: u8) -> bool {
        match self {
            Self::Byte(expected) => byte == expected,
            Self::Range(low, high) => (low..=high).contains(&byte),
            Self::Digit => byte.is_ascii_digit(),
            Self::NonZeroDigit => (b'1'..=b'9').contains(&byte),
            Self::HexDigit => byte.is_ascii_hexdigit(),
            Self::StringByte => (0x20..=0x7f).contains(&byte) && byte != b'"' && byte != b'\\',
            Self::Continuation => (0x80..=0xbf).contains(&byte),
        }
    }
}

/// A piece of the grammar.  The text is the schema's, read left to right.
#[derive(Clone, Copy)]
enum Part {
    Text(&'static str),
    Class(Class),
    Rule(Rule),
    /// The parts in a row.
    All(&'static [Part]),
    /// Exactly one of the parts.
    OneOf(&'static [Part]),
    /// Zero or more of the parts in a row.
    Repeat(&'static [Part]),
    /// The parts in a row, or nothing.
    Optional(&'static [Part]),
}

#[derive(Clone, Copy)]
enum Rule {
    Integer,
    Number,
    String,
    Segment,
}

/// One continuation byte.
const CONTINUATION: Part = Part::Class(Class::Continuation);

/// A character of one to three continuation bytes: the UTF-8 shape, the
/// way XGrammar's grammar has it.
const CHARACTER: Part = Part::OneOf(&[
    Part::All(&[Part::Class(Class::Range(0xc0, 0xdf)), CONTINUATION]),
    Part::All(&[
        Part::Class(Class::Range(0xe0, 0xef)),
        CONTINUATION,
        CONTINUATION,
    ]),
    Part::All(&[
        Part::Class(Class::Range(0xf0, 0xf7)),
        CONTINUATION,
        CONTINUATION,
        CONTINUATION,
    ]),
]);

/// The bytes of a JSON escape.
const ESCAPE: Part = Part::OneOf(&[
    Part::Class(Class::Byte(b'"')),
    Part::Class(Class::Byte(b'\\')),
    Part::Class(Class::Byte(b'/')),
    Part::Class(Class::Byte(b'b')),
    Part::Class(Class::Byte(b'f')),
    Part::Class(Class::Byte(b'n')),
    Part::Class(Class::Byte(b'r')),
    Part::Class(Class::Byte(b't')),
    Part::All(&[
        Part::Class(Class::Byte(b'u')),
        Part::Class(Class::HexDigit),
        Part::Class(Class::HexDigit),
        Part::Class(Class::HexDigit),
        Part::Class(Class::HexDigit),
    ]),
]);

/// The answer: one object, its two keys in the schema's order.
fn answer(builder: &mut Builder, next: usize) -> usize {
    builder.then(
        next,
        &[
            Part::Text(r#"{"speaker_count":"#),
            Part::Rule(Rule::Integer),
            Part::Text(r#","segments":["#),
            // The array is empty, or segments separated by commas.
            Part::Optional(&[
                Part::Rule(Rule::Segment),
                Part::Repeat(&[Part::Text(","), Part::Rule(Rule::Segment)]),
            ]),
            Part::Text("]}"),
        ],
    )
}

fn segment(builder: &mut Builder, next: usize) -> usize {
    builder.then(
        next,
        &[
            Part::Text(r#"{"speaker":"speaker_"#),
            Part::OneOf(&[
                Part::Class(Class::Digit),
                Part::All(&[Part::Class(Class::NonZeroDigit), Part::Class(Class::Digit)]),
            ]),
            Part::Text(r#"","start_s":"#),
            Part::Rule(Rule::Number),
            Part::Text(r#","end_s":"#),
            Part::Rule(Rule::Number),
            Part::Text(r#","text":"#),
            Part::Rule(Rule::String),
            Part::Text("}"),
        ],
    )
}

/// `0`, or a minus and a number without a leading zero.
fn integer(builder: &mut Builder, next: usize) -> usize {
    builder.then(
        next,
        &[Part::OneOf(&[
            Part::Text("0"),
            Part::All(&[
                Part::Optional(&[Part::Text("-")]),
                Part::Class(Class::NonZeroDigit),
                Part::Repeat(&[Part::Class(Class::Digit)]),
            ]),
        ])],
    )
}

/// A JSON number.
fn number(builder: &mut Builder, next: usize) -> usize {
    builder.then(
        next,
        &[
            Part::Optional(&[Part::Text("-")]),
            Part::OneOf(&[
                Part::Text("0"),
                Part::All(&[
                    Part::Class(Class::NonZeroDigit),
                    Part::Repeat(&[Part::Class(Class::Digit)]),
                ]),
            ]),
            Part::Optional(&[
                Part::Text("."),
                Part::All(&[
                    Part::Class(Class::Digit),
                    Part::Repeat(&[Part::Class(Class::Digit)]),
                ]),
            ]),
            Part::Optional(&[
                Part::OneOf(&[Part::Text("e"), Part::Text("E")]),
                Part::Optional(&[Part::OneOf(&[Part::Text("+"), Part::Text("-")])]),
                Part::All(&[
                    Part::Class(Class::Digit),
                    Part::Repeat(&[Part::Class(Class::Digit)]),
                ]),
            ]),
        ],
    )
}

/// A JSON string: content bytes, or an escape.
fn json_string(builder: &mut Builder, next: usize) -> usize {
    builder.then(
        next,
        &[
            Part::Text("\""),
            Part::Repeat(&[Part::OneOf(&[
                Part::Class(Class::StringByte),
                CHARACTER,
                Part::All(&[Part::Text("\\"), ESCAPE]),
            ])]),
            Part::Text("\""),
        ],
    )
}

/// A node of the raw automaton, before the empty moves are folded away.
enum RawNode {
    Class { class: Class, next: usize },
    Split { first: usize, second: usize },
    Match,
}

/// Compiles the grammar into an automaton.
struct Builder {
    raw: Vec<RawNode>,
}

impl Builder {
    fn new() -> Self {
        Self {
            raw: vec![RawNode::Match],
        }
    }

    fn class(&mut self, class: Class, next: usize) -> usize {
        self.raw.push(RawNode::Class { class, next });
        self.raw.len() - 1
    }

    fn split(&mut self, first: usize, second: usize) -> usize {
        self.raw.push(RawNode::Split { first, second });
        self.raw.len() - 1
    }

    /// The parts in a row, ending at `next`.
    fn then(&mut self, next: usize, parts: &[Part]) -> usize {
        parts
            .iter()
            .rev()
            .fold(next, |tail, part| self.part(part, tail))
    }

    fn part(&mut self, part: &Part, next: usize) -> usize {
        match *part {
            Part::Text(text) => text
                .as_bytes()
                .iter()
                .rev()
                .fold(next, |tail, &byte| self.class(Class::Byte(byte), tail)),
            Part::Class(class) => self.class(class, next),
            Part::Rule(rule) => match rule {
                Rule::Integer => integer(self, next),
                Rule::Number => number(self, next),
                Rule::String => json_string(self, next),
                Rule::Segment => segment(self, next),
            },
            Part::All(parts) => self.then(next, parts),
            Part::OneOf(parts) => {
                let entries: Vec<usize> = parts.iter().map(|part| self.part(part, next)).collect();
                entries
                    .into_iter()
                    .rev()
                    .reduce(|second, first| self.split(first, second))
                    .expect("OneOf has a part")
            }
            Part::Repeat(parts) => {
                // A split that either skips the parts or runs them and
                // comes back to itself.
                let entry = self.split(next, next);
                let body = self.then(entry, parts);
                self.raw[entry] = RawNode::Split {
                    first: next,
                    second: body,
                };
                entry
            }
            Part::Optional(parts) => {
                let body = self.then(next, parts);
                self.split(next, body)
            }
        }
    }

    /// Which nodes can still reach the end.
    fn live(&self) -> Bits {
        let mut live = Bits::single(MATCH);
        let mut grew = true;
        while grew {
            grew = false;
            for (node, raw) in self.raw.iter().enumerate().skip(1) {
                if live.has(node) {
                    continue;
                }
                let reaches = match *raw {
                    RawNode::Class { next, .. } => live.has(next),
                    RawNode::Split { first, second } => live.has(first) || live.has(second),
                    RawNode::Match => true,
                };
                if reaches {
                    live.put(node);
                    grew = true;
                }
            }
        }
        live
    }
}

/// One node of the folded automaton: what it consumes, and the live nodes
/// -- empty moves followed -- that it leads to.
type Step = (Class, Bits);

/// The state the answer is in when it left the language.
const DEAD: u32 = u32::MAX;

/// The grammar as a DFA over the answer's bytes.
///
/// The NFA the builder makes is turned into a DFA by the subset
/// construction: a DFA state is a set of NFA nodes, and the transition
/// table is a flat `state x byte -> state`.  With a table, building the
/// mask for one state -- a scan over every token in the vocabulary -- is
/// a lookup per byte instead of a walk over the NFA.
struct Automaton {
    transitions: Vec<[u32; 256]>,
    /// Whether a state can end the answer.
    complete: Vec<bool>,
    start: u32,
}

impl Automaton {
    fn compile() -> Self {
        let mut builder = Builder::new();
        let entry = answer(&mut builder, MATCH);
        assert!(
            builder.raw.len() <= WORDS * 64,
            "the automaton outgrew its words"
        );
        let live = builder.live();
        // Where each node leads with its empty moves followed, and only
        // the live nodes kept.  A fixpoint, because a repetition leads
        // back to its own entry.
        let mut followed: Vec<Bits> = vec![Bits::default(); builder.raw.len()];
        let mut grew = true;
        while grew {
            grew = false;
            for node in (0..builder.raw.len()).rev() {
                if !live.has(node) {
                    continue;
                }
                let mut set = Bits::single(node);
                if let RawNode::Split { first, second } = builder.raw[node] {
                    for target in [first, second] {
                        if live.has(target) {
                            set.union(&followed[target]);
                        }
                    }
                }
                if set != followed[node] {
                    followed[node] = set;
                    grew = true;
                }
            }
        }
        // The NFA's steps, with their targets already closed.
        let steps: Vec<Option<(Class, Bits)>> = builder
            .raw
            .iter()
            .map(|raw| match *raw {
                RawNode::Class { class, next } => Some((class, followed[next])),
                _ => None,
            })
            .collect();

        // The subset construction.
        let mut sets: Vec<Bits> = Vec::new();
        let mut ids: HashMap<Bits, u32> = HashMap::new();
        let mut rows: Vec<Option<[u32; 256]>> = Vec::new();
        let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let start = intern(followed[entry], &mut sets, &mut ids, &mut rows, &mut queue);
        while let Some(id) = queue.pop_front() {
            let set = sets[id as usize];
            let mut row = [DEAD; 256];
            for byte in 0..=255u8 {
                let mut target = Bits::default();
                for node in set.nodes() {
                    if let Some((class, next)) = &steps[node] {
                        if class.has(byte) {
                            target.union(next);
                        }
                    }
                }
                if !target.is_empty() {
                    row[byte as usize] = intern(target, &mut sets, &mut ids, &mut rows, &mut queue);
                }
            }
            rows[id as usize] = Some(row);
        }
        let transitions: Vec<[u32; 256]> = rows
            .into_iter()
            .map(|row| row.expect("every DFA state has a row"))
            .collect();
        let complete = sets.iter().map(|set| set.has(MATCH)).collect();
        Self {
            transitions,
            complete,
            start,
        }
    }

    /// The state `bytes` leads to from `state`.
    fn after(&self, state: u32, bytes: &[u8]) -> u32 {
        let mut state = state;
        for &byte in bytes {
            state = self.transitions[state as usize][byte as usize];
            if state == DEAD {
                return DEAD;
            }
        }
        state
    }

    /// Is `bytes` a complete, valid answer?
    fn accepts(&self, bytes: &[u8]) -> bool {
        let state = self.after(self.start, bytes);
        state != DEAD && self.complete[state as usize]
    }

    /// How many of `bytes` stay inside the language.
    fn alive_prefix(&self, bytes: &[u8]) -> usize {
        let mut state = self.start;
        let mut alive = 0;
        for &byte in bytes {
            state = self.transitions[state as usize][byte as usize];
            if state == DEAD {
                break;
            }
            alive += 1;
        }
        alive
    }
}

/// Give a set of NFA nodes its DFA state number.
fn intern(
    set: Bits,
    sets: &mut Vec<Bits>,
    ids: &mut HashMap<Bits, u32>,
    rows: &mut Vec<Option<[u32; 256]>>,
    queue: &mut std::collections::VecDeque<u32>,
) -> u32 {
    if let Some(&id) = ids.get(&set) {
        return id;
    }
    let id = sets.len() as u32;
    ids.insert(set, id);
    sets.push(set);
    rows.push(None);
    queue.push_back(id);
    id
}

/// The grammar over one tokenizer: the automaton, where the answer is in
/// it, and one vocabulary mask per visited state.
pub(crate) struct JsonGrammar {
    automaton: Automaton,
    /// The DFA state the answer is at; `DEAD` once a stop token was taken.
    state: u32,
    stop: [u32; 2],
    /// Each token's bytes, cut at the first NUL; `None` for a row the
    /// vocabulary was padded with, which is not a token at all.
    texts: Vec<Option<Vec<u8>>>,
    masks: HashMap<u32, Vec<bool>>,
}

impl JsonGrammar {
    /// The grammar for a dots.scribe tokenizer, with the tokens that end
    /// the answer.
    pub(crate) fn new(tokenizer: &BPETokenizer, stop: [u32; 2]) -> Self {
        let texts = (0..tokenizer.vocab_size())
            .map(|id| {
                if tokenizer.token_is_unused(id as u32) {
                    return None;
                }
                Some(tokenizer.token_piece_bytes(id as u32, true))
            })
            .collect();
        Self::from_texts(texts, stop)
    }

    /// The grammar over a vocabulary given as bytes: a token's bytes, cut
    /// at the first NUL byte (XGrammar cuts them there), or nothing for a
    /// row that is not a token at all.
    pub(crate) fn from_texts(texts: Vec<Option<Vec<u8>>>, stop: [u32; 2]) -> Self {
        let automaton = Automaton::compile();
        let texts = texts
            .into_iter()
            .map(|text| {
                text.map(|bytes| {
                    let cut = bytes
                        .iter()
                        .position(|&byte| byte == 0)
                        .unwrap_or(bytes.len());
                    bytes[..cut].to_vec()
                })
            })
            .collect();
        let state = automaton.start;
        Self {
            automaton,
            state,
            stop,
            texts,
            masks: HashMap::new(),
        }
    }

    /// The tokens allowed from the current state: by index.
    fn mask(&mut self) -> &Vec<bool> {
        if !self.masks.contains_key(&self.state) {
            let state = self.state;
            let complete = state != DEAD && self.automaton.complete[state as usize];
            let mask = self
                .texts
                .iter()
                .enumerate()
                .map(|(id, text)| {
                    if self.stop.contains(&(id as u32)) {
                        return complete;
                    }
                    text.as_deref().is_some_and(|text| {
                        // An empty text never moves the answer on, and
                        // XGrammar never allows one.
                        !text.is_empty() && self.automaton.after(state, text) != DEAD
                    })
                })
                .collect();
            self.masks.insert(state, mask);
        }
        &self.masks[&self.state]
    }

    /// Take the token the decoder picked.
    pub(crate) fn advance(&mut self, token: u32) {
        if self.stop.contains(&token) {
            self.state = DEAD;
        } else if let Some(text) = self
            .texts
            .get(token as usize)
            .and_then(|text| text.as_deref())
        {
            self.state = self.automaton.after(self.state, text);
        }
    }

    /// Back to an empty answer, keeping the masks built so far.
    #[cfg(test)]
    fn reset(&mut self) {
        self.state = self.automaton.start;
    }

    /// One step of the logits processor: hide every token the grammar does
    /// not allow from the state the answer is at.
    ///
    /// Returns the token the greedy pick would have taken and the one it
    /// takes now, when the mask moved the pick.
    pub(crate) fn apply(&mut self, logits: &mut [f32]) -> Option<(u32, u32)> {
        let mask = self.mask();
        let before = greedy_pick(logits);
        for (id, logit) in logits.iter_mut().enumerate() {
            // Past the tokenizer's vocabulary there is nothing to allow.
            if !mask.get(id).is_some_and(|&allowed| allowed) {
                *logit = MASKED_LOGIT;
            }
        }
        let after = greedy_pick(logits);
        match (before, after) {
            (Some(before), Some(after)) if before != after => Some((before, after)),
            _ => None,
        }
    }
}

/// The token the greedy pick takes, the way `sample_token` does.
fn greedy_pick(logits: &[f32]) -> Option<u32> {
    let (&first, rest) = logits.split_first()?;
    let mut best = 0usize;
    let mut top = first;
    for (index, &logit) in rest.iter().enumerate() {
        if logit > top {
            top = logit;
            best = index + 1;
        }
    }
    u32::try_from(best).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the script wrote: pinned so that the file cannot shrink.
    const STRINGS: usize = 521;
    const STRINGS_THAT_LEAVE: usize = 362;
    const SYNTHETIC: usize = 193;

    const CASES: &str = include_str!("../../../tools/oracle/dots_scribe/grammar_cases.txt");

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("hex"))
            .collect()
    }

    #[test]
    fn the_grammar_is_the_upstreams() {
        let grammar = Automaton::compile();
        // One compact object, its two keys in the schema's order, JSON
        // numbers, a JSON string.
        for text in [
            r#"{"speaker_count":0,"segments":[]}"#,
            r#"{"speaker_count":-12,"segments":[]}"#,
            r#"{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":3.12,"text":"Good morning."},{"speaker":"speaker_9","start_s":-0.5e+3,"end_s":1E+05,"text":"中 é \uD800 \n"}]}"#,
        ] {
            assert!(grammar.accepts(text.as_bytes()), "{text}");
        }
        // Not: other keys or another order, whitespace, a leading zero, a
        // signed zero for the count, three-digit or zero-padded speakers,
        // a trailing comma, a raw control character in a string, anything
        // after the object.
        for text in [
            "",
            "{}",
            r#"{"segments":[],"speaker_count":0}"#,
            r#"{"speaker_count":0,"segments":[],"x":1}"#,
            r#"{"speaker_count": 0,"segments":[]}"#,
            r#"{"speaker_count":0,"segments":[]} "#,
            r#"{"speaker_count":-0,"segments":[]}"#,
            r#"{"speaker_count":01,"segments":[]}"#,
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_00","start_s":0,"end_s":0,"text":""}]}"#,
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_100","start_s":0,"end_s":0,"text":""}]}"#,
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":00,"end_s":0,"text":""}]}"#,
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":0,"text":""},]}"#,
            // A raw newline in the string.
            concat!(
                r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":0,"text":"a"#,
                "\n",
                r#"b"}]}"#,
            ),
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":0,"text":"a\u00"}]}"#,
        ] {
            assert!(!grammar.accepts(text.as_bytes()), "{text}");
        }
        // The count takes no fraction or exponent; the times do.
        assert!(!grammar.accepts(r#"{"speaker_count":1.0,"segments":[]}"#.as_bytes()));
        assert!(grammar.accepts(
            r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":-0,"end_s":0.5e+1,"text":""}]}"#.as_bytes()
        ));
    }

    #[test]
    fn an_answer_is_a_prefix_until_it_closes() {
        let grammar = Automaton::compile();
        let text = r#"{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":"a"}]}"#;
        for length in 0..text.len() {
            let prefix = &text.as_bytes()[..length];
            assert_eq!(grammar.alive_prefix(prefix), length, "{prefix:?}");
            assert!(!grammar.accepts(prefix), "{prefix:?}");
        }
        assert!(grammar.accepts(text.as_bytes()));
        // The first byte already leaves the language.
        assert_eq!(grammar.alive_prefix(b"x"), 0);
        assert_eq!(grammar.alive_prefix(r#"{"speaker_count":1"#.as_bytes()), 18);
    }

    /// The upstream's own answers (xgrammar 0.1.33), for whole strings and
    /// byte by byte -- `tools/oracle/dots_scribe/grammar_cases.py`.
    #[test]
    fn every_byte_agrees_with_the_upstream() {
        let grammar = Automaton::compile();
        let mut strings = 0usize;
        let mut left = 0usize;
        for line in CASES.lines().filter_map(|line| line.strip_prefix("S ")) {
            let mut fields = line.splitn(3, ' ');
            let alive: usize = fields.next().unwrap().parse().unwrap();
            let complete: u8 = fields.next().unwrap().parse().unwrap();
            let text: String = serde_json::from_str(fields.next().unwrap()).unwrap();
            let bytes = text.as_bytes();
            assert_eq!(grammar.alive_prefix(bytes), alive, "{text:?}");
            assert_eq!(grammar.accepts(bytes), complete == 1, "{text:?}");
            strings += 1;
            left += usize::from(alive < bytes.len());
        }
        // The totals are pinned too, so an emptied file cannot pass.
        assert_eq!(strings, STRINGS);
        assert_eq!(left, STRINGS_THAT_LEAVE);
    }

    /// The bytes no real vocabulary holds: what XGrammar allows inside a
    /// string, and after a backslash in one.
    #[test]
    fn the_byte_rules_are_the_upstreams() {
        let grammar = Automaton::compile();
        let prefix = CASES
            .lines()
            .find_map(|line| line.strip_prefix("P "))
            .expect("the prefix line");
        let prefix = hex(prefix.trim());
        let mut cases = 0usize;
        let mut allowed = 0usize;
        let backslash = [prefix.clone(), b"\\".to_vec()].concat();
        for (kind, context) in [("T", &prefix[..]), ("E", &backslash[..])] {
            let state = grammar.after(grammar.start, context);
            assert_ne!(state, DEAD);
            for line in CASES
                .lines()
                .filter_map(|line| line.strip_prefix(&format!("{kind} ")))
            {
                let mut fields = line.split(' ');
                let text = fields.next().unwrap();
                let mut bytes = hex(text);
                // XGrammar cuts a token's text at the first NUL byte.
                if let Some(cut) = bytes.iter().position(|&byte| byte == 0) {
                    bytes.truncate(cut);
                }
                let expected: u8 = fields.next().unwrap().parse().unwrap();
                let got = u8::from(!bytes.is_empty() && grammar.after(state, &bytes) != DEAD);
                assert_eq!(got, expected, "{kind} {text}");
                cases += 1;
                allowed += usize::from(got == 1);
            }
        }
        assert_eq!(cases, SYNTHETIC);
        assert!(allowed > 0);
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;
    use crate::core::tokenizer::BPETokenizer;
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    const CASES: &str = include_str!("../../../tools/oracle/dots_scribe/grammar_cases.txt");
    const STOP: [u32; 2] = [151643, 151645];
    /// What the script wrote: pinned so that the file cannot shrink.
    const WALKS: usize = 125;
    const STEPS: usize = 7_859;
    const MASKS: usize = 70;

    fn packed(mask: &[bool]) -> Vec<u8> {
        let mut packed = vec![0u8; mask.len().div_ceil(8)];
        for (index, &allowed) in mask.iter().enumerate() {
            if allowed {
                packed[index / 8] |= 1 << (index % 8);
            }
        }
        packed
    }

    /// Every step of every walk: the port's mask is XGrammar's.
    ///
    /// Needs the tokenizer: `RMI_DOTS_SCRIBE_MODEL=<the text GGUF>`.
    #[test]
    #[ignore = "needs models/dots.scribe-mini: RMI_DOTS_SCRIBE_MODEL=<the text GGUF>"]
    fn every_mask_is_the_upstreams() {
        let path = std::env::var_os("RMI_DOTS_SCRIBE_MODEL").expect("RMI_DOTS_SCRIBE_MODEL");
        let source = open_model_source(std::path::Path::new(&path), ComponentRole::Llm)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
            .unwrap_or_else(|error| panic!("{error:?}"));
        let vocab: usize = CASES
            .lines()
            .find_map(|line| line.strip_prefix("V "))
            .expect("the vocabulary line")
            .parse()
            .unwrap();
        // The same vocabulary, token for token: the hashes below are over
        // exactly the tokens XGrammar masked.
        assert_eq!(tokenizer.vocab_size(), vocab);

        let started = Instant::now();
        let mut grammar = JsonGrammar::new(&tokenizer, STOP);
        let setup = started.elapsed();
        let mut walks = 0usize;
        let mut steps = 0usize;
        let mut hashes = std::collections::BTreeSet::new();
        let mut building = std::time::Duration::ZERO;
        let mut looking_up = std::time::Duration::ZERO;
        for line in CASES.lines().filter_map(|line| line.strip_prefix("W ")) {
            grammar.reset();
            for record in line.split(';').filter(|record| !record.is_empty()) {
                let mut fields = record.split(':');
                let count: usize = fields.next().unwrap().parse().unwrap();
                let hash = fields.next().unwrap();
                let token: u32 = fields.next().unwrap().parse().unwrap();
                let started = Instant::now();
                let cached = grammar.masks.contains_key(&grammar.state);
                let mask = grammar.mask().clone();
                if cached {
                    looking_up += started.elapsed();
                } else {
                    building += started.elapsed();
                }
                assert_eq!(mask.len(), vocab);
                assert_eq!(
                    mask.iter().filter(|&&allowed| allowed).count(),
                    count,
                    "step {steps}"
                );
                let digest = Sha256::digest(&packed(&mask));
                let got: String = digest[..6]
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                assert_eq!(got, hash, "step {steps}");
                hashes.insert(hash.to_string());
                grammar.advance(token);
                steps += 1;
            }
            walks += 1;
        }
        assert_eq!(walks, WALKS);
        assert_eq!(steps, STEPS);
        assert_eq!(hashes.len(), MASKS);
        let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1e3;
        println!(
            "setup (the automaton and every token's bytes): {:.0} ms",
            ms(setup)
        );
        println!(
            "{steps} steps over {} states: building a mask {:.1} ms ({:.2} ms each), a cached lookup {:.4} ms",
            hashes.len(),
            ms(building),
            ms(building) / hashes.len() as f64,
            ms(looking_up) / (steps - hashes.len()) as f64,
        );
    }
}

#[cfg(test)]
mod vocabulary_tests {
    use super::*;

    /// A tiny vocabulary: the answer's opening, one token that holds all
    /// of it but the closing brace, the closing brace, a token with a NUL
    /// in it, an empty one, a row that is not a token at all, and the stop
    /// token.
    fn vocabulary() -> Vec<Option<Vec<u8>>> {
        vec![
            Some(b"{".to_vec()),
            Some(
                b"{\"speaker_count\":0,\"segments\":[{\"speaker\":\"speaker_0\",\"start_s\":0,\"end_s\":0,\"text\":\""
                    .to_vec(),
            ),
            Some(b"a\x00b".to_vec()),
            Some(b"\"}]}".to_vec()),
            Some(Vec::new()),
            None,
            Some(Vec::new()),
        ]
    }

    const STOP: [u32; 2] = [6, 7];

    fn allowed(grammar: &mut JsonGrammar) -> Vec<bool> {
        grammar.mask().clone()
    }

    #[test]
    fn a_token_is_cut_at_its_first_nul() {
        let mut grammar = JsonGrammar::from_texts(vocabulary(), STOP);
        // The empty answer: the opening brace, and the token that opens
        // a text value.
        assert_eq!(
            allowed(&mut grammar),
            vec![true, true, false, false, false, false, false]
        );
        // Inside the text value, the token with a NUL is cut to "a" --
        // which the grammar allows.  Without the cut it would still hold
        // the NUL, and a string holds no control byte.
        grammar.advance(1);
        assert!(allowed(&mut grammar)[2], "the token cut at its NUL");
        // The closing part of the answer.
        assert!(allowed(&mut grammar)[3]);
    }

    #[test]
    fn an_empty_token_and_a_padded_row_are_never_allowed() {
        let mut grammar = JsonGrammar::from_texts(vocabulary(), STOP);
        let mask = allowed(&mut grammar);
        assert!(!mask[4], "an empty token");
        assert!(!mask[5], "a padded row");
    }

    #[test]
    fn the_stop_tokens_are_allowed_only_when_the_answer_is_complete() {
        let mut grammar = JsonGrammar::from_texts(vocabulary(), STOP);
        // Nothing generated: the answer cannot end yet.
        assert!(!allowed(&mut grammar)[6]);
        grammar.advance(1);
        assert!(!allowed(&mut grammar)[6], "the answer is not closed yet");
        // The closing part of the answer, and then the stop token is the
        // only thing left.
        grammar.advance(3);
        let mask = allowed(&mut grammar);
        assert!(mask[6], "the stop token after a complete answer");
        assert!(!mask[0], "the opening brace after a complete answer");
        assert!(!mask[1], "the rest of the answer after a complete answer");
    }
}
