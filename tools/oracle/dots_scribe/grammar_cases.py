"""Pin the upstream's JSON grammar on this tokenizer, for the Rust port.

The Rust port (``src/models/dots_scribe/grammar.rs``) is checked against
this file, and the expectations here are the **upstream's own** tool: the
schema of ``mini_decoding.py`` compiled by ``xgrammar==0.1.33`` -- the
version the upstream pins -- with the dots.scribe tokenizer.  Never a
second implementation.

    models/.venv/Scripts/python.exe tools/oracle/dots_scribe/grammar_cases.py

writes ``grammar_cases.txt`` next to this script:

``V <n>``      the vocabulary XGrammar masks over
``S <k> <c> <json>``   a string (JSON-escaped): XGrammar accepts its first
              ``k`` bytes and no more, and the whole of it is a complete
              answer when ``c`` is 1
``W <count>:<hash>:<token>;...``   a walk through the grammar: at every
              step the tokens XGrammar allows -- how many, and the first 48
              bits of the SHA-256 of the packed bitmask -- then the token
              the walk took.  A walk ends with a stop token.
``P <hex>``    the prefix token of the synthetic vocabulary below: one token
              holding the bytes that open a ``text`` value
``T <hex> <0|1>``  a synthetic token's bytes, and whether XGrammar allows it
              inside the string the prefix opens
``E <hex> <0|1>``  the same after one backslash inside the string
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random

import numpy as np
import xgrammar as xgr
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEED = 20261226
WALKS = 70
WALK_STEPS = 80
MUTANTS_PER_ANSWER = 70

STOP_IDS = [151643, 151645]


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


# The upstream's schema, byte for byte (mini_decoding.py).
_SEGMENT = _object(
    {
        "speaker": {"type": "string", "pattern": "^speaker_([0-9]|[1-9][0-9])$"},
        "start_s": {"type": "number"},
        "end_s": {"type": "number"},
        "text": {"type": "string"},
    }
)
_SCHEMA = _object(
    {
        "speaker_count": {"type": "integer"},
        "segments": {"type": "array", "items": _SEGMENT},
    }
)


def segment(speaker="speaker_0", start="0.0", end="1.0", text="a"):
    return '{"speaker":"%s","start_s":%s,"end_s":%s,"text":"%s"}' % (speaker, start, end, text)


def answer(count, *segments):
    return '{"speaker_count":%s,"segments":[%s]}' % (count, ",".join(segments))


class Upstream:
    """The upstream's grammar on the dots.scribe tokenizer."""

    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/dots.scribe-mini"))
        # The width the upstream passes: the text tower's vocabulary, which
        # is wider than the tokenizer -- the rows past it are empty strings
        # to XGrammar, and never allowed.
        config = json.loads((ROOT / "models/dots.scribe-mini/config.json").read_text(encoding="utf-8"))
        width = config["thinker_config"]["text_config"]["vocab_size"]
        info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer, vocab_size=width, stop_token_ids=STOP_IDS
        )
        self.vocab_size = info.vocab_size
        grammar = xgr.GrammarCompiler(info).compile_json_schema(
            json.dumps(_SCHEMA), any_whitespace=False, separators=(",", ":")
        )
        self.grammar = grammar
        self.bitmask = xgr.allocate_token_bitmask(1, self.vocab_size)
        self.texts = [self.tokenizer.decode([i]) if i < len(self.tokenizer) else "" for i in range(self.vocab_size)]

    def matcher(self) -> xgr.GrammarMatcher:
        return xgr.GrammarMatcher(self.grammar)

    def mask(self, matcher: xgr.GrammarMatcher) -> np.ndarray:
        matcher.fill_next_token_bitmask(self.bitmask, index=0)
        raw = np.asarray(self.bitmask.numpy()).view(np.uint8)
        return np.unpackbits(raw, bitorder="little")[: self.vocab_size].astype(bool)

    def accepts(self, data: bytes) -> tuple[bool, bool]:
        """(every byte accepted, complete)."""
        matcher = self.matcher()
        return bool(matcher.accept_string(data)), bool(matcher.is_completed())

    def alive_prefix(self, text: str) -> tuple[int, bool]:
        """How many leading bytes XGrammar accepts, and whether all of it
        is a complete answer.  Acceptance is monotone in the length, so
        the boundary is found by bisection.  The count is in bytes, the
        way the grammar counts."""
        data = text.encode("utf-8")
        whole, complete = self.accepts(data)
        if whole:
            return len(data), complete
        low, high = 0, len(data)  # data[:low] is accepted, data[:high] is not
        while high - low > 1:
            middle = (low + high) // 2
            if self.accepts(data[:middle])[0]:
                low = middle
            else:
                high = middle
        return low, False


# ------------------------------------------------------------ the strings
BS = chr(92)
HAND_WRITTEN = [
    "",
    "{",
    "{}",
    '{"speaker_count":0,"segments":[]}',
    '{"segments":[],"speaker_count":0}',
    '{"speaker_count":0,"segments":[],"x":1}',
    '{"speaker_count": 0,"segments":[]}',
    '{"speaker_count":0,"segments":[] }',
    '{"speaker_count":0,\n"segments":[]}',
    '{"speaker_count":0,\t"segments":[]}',
    '{"speaker_count":0,"segments":[]} x',
    '{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1}]}',
    '{"speaker_count":1,"segments":[{"start_s":0,"speaker":"speaker_0","end_s":1,"text":"a"}]}',
    '{"speaker_count":1,[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":"a"}]}',
    '{"speaker_count":1,"segments":[' + segment() + ",]}",
    '{"speaker_count":1,"segments":[' + segment() + "," + segment("speaker_1") + "]}",
    '{"speaker_count":3,"segments":[' + ",".join(segment() for _ in range(3)) + "]}",
]
for value in ["0", "-0", "-1", "-5", "-12", "00", "01", "10", "007", "123456789012345678901234567890", "0.0", "1e1"]:
    HAND_WRITTEN.append(answer(value))
for speaker in ["speaker_00", "speaker_01", "speaker_5", "speaker_55", "speaker_055", "speaker_100", "speaker_1234567890", "speaker_x", ""]:
    HAND_WRITTEN.append(answer(1, segment(speaker)))
for start in ["00", "-0", "0.5", ".5", "1.", "1e5", "1E+05", "1e-5", "1.5e", "+1", "--1", "1.0e0.5", "1.00", "0e0", "-0.5e+3", "1e05", "-"]:
    HAND_WRITTEN.append(answer(1, segment(start=start)))
for text in [
    "Good morning.", "a\nb", "a" + BS + "nb", "a\tb", "a\x7fb", "a\x85b", 'a' + BS + '"b', "a" + BS + BS + "b",
    "a" + BS + "/b", "a" + BS + "xb", "a" + BS + "u", "a" + BS + "u4e2db", "a" + BS + "u4E2Db", "a" + BS + "u42b",
    "a" + BS + "u00e9b", "a" + BS + "uD800b", "中", "\U0001F600", "\U0002F800", "", "<|im_start|>", 'a"b', "a" + BS,
]:
    HAND_WRITTEN.append(answer(1, segment(text=text)))

VALID = [
    answer("0"),
    answer("12"),
    answer("-3"),
    answer("1", segment()),
    answer("2", segment("speaker_0", "0", "3.5", "Good morning. This is the first speaker."),
           segment("speaker_1", "3.52", "7.14", "Yes, I can hear you clearly.")),
    answer("3", segment("speaker_9", "-0.25", "1e2"), segment("speaker_99", "1E+05", "1.5e-3", "a" + BS + "nb"),
           segment("speaker_12", "0.0", "0.5e+1", "中" + BS + BS + BS + "u00e9" + BS + '"')),
    answer("1", segment(text="\U0001F600 \x7f \x85 /")),
]


def mutants(rng: random.Random) -> list[str]:
    alphabet = sorted(set("".join(VALID) + '{}[]",:+-.eE0123456789abcdfnprstuxX \n\t中'))
    out = []
    for base in VALID:
        for _ in range(MUTANTS_PER_ANSWER):
            chars = list(base)
            for _mutation in range(rng.choice([1, 1, 1, 2, 3])):
                position = rng.randrange(len(chars) + 1)
                op = rng.choice(["delete", "insert", "replace", "truncate", "duplicate"])
                if op == "delete" and chars:
                    del chars[min(position, len(chars) - 1)]
                elif op == "insert":
                    chars.insert(position, rng.choice(alphabet))
                elif op == "replace" and chars:
                    chars[min(position, len(chars) - 1)] = rng.choice(alphabet)
                elif op == "truncate":
                    chars = chars[:position]
                    break
                elif op == "duplicate" and chars:
                    start = min(position, len(chars) - 1)
                    stop = min(start + rng.randint(1, 12), len(chars))
                    chars[start:start] = chars[start:stop]
            out.append("".join(chars))
    return out


# ------------------------------------------------------------- the walks
SKELETON = set('{}",:+-.eE0123456789abcdfnprstux_')


def structural(text: str) -> bool:
    return 0 < len(text) <= 8 and all(c in SKELETON for c in text)


def walk(up: Upstream, rng: random.Random, tokens: list[int]) -> list[tuple[int, int, str, int]]:
    """(step, allowed count, mask hash, token taken) for every step."""
    matcher = up.matcher()
    record = []
    for token in tokens:
        allowed = up.mask(matcher)
        record.append((len(record), int(allowed.sum()), mask_hash(allowed), token))
        if not matcher.accept_token(token):
            raise AssertionError(f"the walk left the grammar at {up.texts[token]!r}")
    while True:
        allowed = up.mask(matcher)
        ids = np.flatnonzero(allowed)
        candidates = [i for i in ids if structural(up.texts[i])]
        if candidates and rng.random() < 0.7:
            token = int(rng.choice(candidates))
        else:
            token = int(rng.choice(ids))
        record.append((len(record), int(allowed.sum()), mask_hash(allowed), token))
        if not matcher.accept_token(token):
            raise AssertionError("the mask allowed a token the matcher refuses")
        if token in STOP_IDS:
            return record
        if len(record) >= WALK_STEPS:
            record.pop()
            return record


def mask_hash(allowed: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(allowed, bitorder="little").tobytes()).hexdigest()[:12]


# ------------------------------------------------- the synthetic vocabulary
# The real vocabulary cannot say what XGrammar does with a token whose text
# is an overlong or a half-finished character, or holds a NUL byte: it has
# no such token.  A vocabulary made of them does.
PREFIX = b'{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":0,"end_s":1,"text":"'
BSB = BS.encode()
SYNTHETIC = [
    # ASCII
    b"\x20", b"\x21", b"\x22", b"\x23", b"\x5b", b"\x5c", b"\x5d", b"\x7e", b"\x7f", b"\x1f", b"\x00", b"\x0a", b"\x09",
    # lead and continuation bytes on their own
    b"\x80", b"\xbf", b"\xc0", b"\xc1", b"\xc2", b"\xdf", b"\xe0", b"\xed", b"\xef", b"\xf0", b"\xf4", b"\xf5", b"\xf7", b"\xf8", b"\xff",
    # two bytes
    b"\xc0\x80", b"\xc0\xbf", b"\xc1\x80", b"\xc1\xbf", b"\xc2\x80", b"\xc2\xbf", b"\xdf\xbf", b"\xc2\x7f", b"\xc2\xc0", b"\xc2\x00", b"\xc2\xff",
    # three bytes
    b"\xe0\x80\x80", b"\xe0\x9f\xbf", b"\xe0\xa0\x80", b"\xe0\xbf\xbf", b"\xe1\x80\x80", b"\xe1\xbf\xbf", b"\xec\xbf\xbf",
    b"\xed\x80\x80", b"\xed\x9f\xbf", b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xee\x80\x80", b"\xef\xbf\xbf", b"\xe0\xa0", b"\xe0\x80",
    b"\xed\xa0", b"\xe4\xb8\xad", b"\xe4\xb8", b"\xe4",
    # four bytes
    b"\xf0\x80\x80\x80", b"\xf0\x8f\xbf\xbf", b"\xf0\x90\x80\x80", b"\xf0\xbf\xbf\xbf", b"\xf1\x80\x80\x80", b"\xf3\xbf\xbf\xbf",
    b"\xf4\x80\x80\x80", b"\xf4\x8f\xbf\xbf", b"\xf4\x90\x80\x80", b"\xf4\xbf\xbf\xbf", b"\xf5\x80\x80\x80", b"\xf7\xbf\xbf\xbf",
    b"\xf8\x80\x80\x80", b"\xf8\xbf\xbf\xbf", b"\xf0\x90", b"\xf0\x90\x80", b"\xf4\x80", b"\xf0\x9f\x98\x80", b"\xf0\x9f\x98", b"\xf4\xbf",
    # structure inside a token that starts with a character
    b"\xc2\x80\x22", b"\xe4\xb8\x22", b"\x22\xc2\x80", b"\xc2\x80\x5c", b"\xc2\x80\x01", b"\xc2\x80\x7f",
    b"\xc2\x80\x22\x7d", b"\xc2\x80\x22\x7d\x5d", b"\xc2\x80\x22\x2c", b"\xc2\x80\x22\x00", b"\xc2\x80\x22\x7d\x5d\x7d",
    b"\xc2\x80\x22\x7d\x5d\x7d\x00", b"\x20\x22", b"\x20\x22\x7d",
    # escapes
    b"\xc2\x80" + BSB + b"n", b"\xc2\x80" + BSB + b"x", b"\xc2\x80" + BSB + b"u0041", b"\xc2\x80" + BSB + b"u00",
    b"\xc2\x80" + BSB + b"u00e9", b"\xc2\x80" + BSB + b"uD800", b"\xc2\x80" + BSB + b"u0041A", b"\xc2\x80" + BSB + b'"',
    b"\xc2\x80" + BSB + BSB, b"\xc2\x80" + BSB + b"/", b"\xc2\x80" + BSB + b"b", b"\xc2\x80" + BSB + b"f", b"\xc2\x80" + BSB + b"r",
    b"\xc2\x80" + BSB + b"t", b"\xc2\x80" + BSB + b"u", b"\xc2\x80" + BSB,
    # a NUL inside the token
    b"a\x00", b"a\x01", b"\x00a", b"\x00\x00", b"\x22\x00", b"\x22\x01", b"\x22\x00\x7d", b"\x22\x01\x7d",
    b"\x7d\x00\x5d", b"\x7d\x00", b"\x7d\x01", b"a\x00b", b"a\x00\x22", b"a" + BSB + b"n\x00", b"a" + BSB + b"n\x01",
    b"\xc2\x80\x22\x00\x7d", b"\xc2\x80\x22\x01\x7d",
    # a longer token
    b"Hello", b"Hello\x20world", b"\xc2\x80Hello\x22\x7d\x5d\x7d",
]
AFTER_BACKSLASH = [
    b'"', b"/", BSB, b"b", b"f", b"n", b"r", b"t", b"u", b"a", b"0", b"\xc2\x80",
    b"u0", b"u00", b"u000", b"u0000", b"u00000", b"u000A", b"u000a", b"u000g", b"u0000\x22", b"n\x22", b"\x22\x7d",
    b"z", b"w", b"x", b"A", b"F", b"U", b"Z", b"g", b"y", b"v", b"k", b"e", b"E", b"B", b"D",
    b"G", b"H", b"I", b"J", b"K", b"L", b"M", b"N", b"O", b"P", b"Q", b"R", b"S", b"T", b"V",
    b"W", b"X", b"Y", b"1", b"9", b" ", b"\t", b"\n", b"\r", b"\x7f", b"\x01", b"\xc2\x80",
]


def synthetic_lines() -> list[str]:
    """What XGrammar allows inside a string, and after a backslash, for
    tokens no real vocabulary holds."""
    out = [f"P {PREFIX.hex()}"]
    for context, cases in (("T", SYNTHETIC), ("E", AFTER_BACKSLASH)):
        vocab = [PREFIX] + ([BSB] if context == "E" else []) + cases
        info = xgr.TokenizerInfo(
            encoded_vocab=vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[len(vocab)]
        )
        grammar = xgr.GrammarCompiler(info).compile_json_schema(
            json.dumps(_SCHEMA), any_whitespace=False, separators=(",", ":")
        )
        bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
        matcher = xgr.GrammarMatcher(grammar)
        head = 1 + (1 if context == "E" else 0)
        for token in range(head):
            assert matcher.accept_token(token)
        matcher.fill_next_token_bitmask(bitmask, index=0)
        allowed = np.unpackbits(
            np.asarray(bitmask.numpy()).view(np.uint8), bitorder="little"
        )[: info.vocab_size]
        for index, case in enumerate(cases):
            out.append(f"{context} {case.hex()} {int(bool(allowed[head + index]))}")
    return out


def main() -> None:
    up = Upstream()
    rng = random.Random(SEED)
    lines: list[str] = [f"V {up.vocab_size}"]

    strings = list(dict.fromkeys(HAND_WRITTEN + mutants(rng)))
    rejected = 0
    for text in strings:
        alive, complete = up.alive_prefix(text)
        rejected += alive < len(text.encode("utf-8"))
        lines.append(f"S {alive} {int(complete)} {json.dumps(text, ensure_ascii=True)}")

    # The deterministic walks: hand-written prefixes, each one a walk.
    s = '{"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":1,"end_s":2,"text":"'
    t = '{"speaker_count":1,"segments":[{"speaker":"speaker_0","start_s":'
    prefixes = [
        "", "{", '{"speaker', '{"speaker_count":', '{"speaker_count":-', '{"speaker_count":0', '{"speaker_count":12',
        '{"speaker_count":2,', '{"speaker_count":2,"segments":', '{"speaker_count":2,"segments":[',
        '{"speaker_count":2,"segments":[{', '{"speaker_count":2,"segments":[{"', '{"speaker_count":2,"segments":[{"speaker":"',
        '{"speaker_count":2,"segments":[{"speaker":"s', '{"speaker_count":2,"segments":[{"speaker":"speaker_',
        '{"speaker_count":2,"segments":[{"speaker":"speaker_0"', '{"speaker_count":2,"segments":[{"speaker":"speaker_0",',
        t, t + "-", t + "0", t + "12", t + "12.", t + "12.5", t + "12.5e", t + "12.5e+", t + "12.5e+1", t + "12.5E1",
        t + "1e", t + "1e5", t + "1,", t + '1,"', t + "-0",
        t + '1,"end_s":', t + '1,"end_s":2', t + '1,"end_s":2,', t + '1,"end_s":2,"',
        t + '1,"end_s":2,"text":', s, s + "a", s + "a" + BS, s + "a" + BS + "n", s + "a" + BS + "u", s + "a" + BS + "u0",
        s + "a" + BS + "u00", s + "a" + BS + "u000", s + "a" + BS + "u0000", s + "a" + BS + "u00e9", s + "a" + BS + "u4e2d",
        s + "中", s + '"}', s + '"},', s + '"},{', s + '"},{"', s + '"},{"speaker":"',
        '{"speaker_count":2,"segments":[]}',
    ]
    walks = 0
    for prefix in prefixes:
        tokens = up.tokenizer.encode(prefix, add_special_tokens=False)
        record = walk(up, rng, tokens)
        lines.append("W " + ";".join(f"{c}:{h}:{t}" for _, c, h, t in record))
        walks += 1
    for _ in range(WALKS):
        record = walk(up, rng, [])
        lines.append("W " + ";".join(f"{c}:{h}:{t}" for _, c, h, t in record))
        walks += 1

    header = (
        "# The upstream's JSON grammar (xgrammar 0.1.33, the schema of mini_decoding.py) on\n"
        "# the dots.scribe tokenizer.  Generated with a fixed seed by\n"
        "# tools/oracle/dots_scribe/grammar_cases.py; do not edit by hand.\n"
    )
    lines += synthetic_lines()
    out = pathlib.Path(__file__).with_name("grammar_cases.txt")
    out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    steps = sum(1 for line in lines if line.startswith("W ") for part in line[2:].split(";") if part)
    hashes = {
        part.split(":")[1]
        for line in lines
        if line.startswith("W ")
        for part in line[2:].split(";")
        if part
    }
    print(
        f"{len(strings)} strings ({rejected} leave the language), {walks} walks, {steps} steps,"
        f" {len(hashes)} distinct masks, vocab {up.vocab_size} -> {out}"
    )


if __name__ == "__main__":
    main()
