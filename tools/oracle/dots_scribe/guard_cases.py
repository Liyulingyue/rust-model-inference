"""Pin the upstream's ``TextGuard`` on random answers, for the Rust port.

The Rust port (``src/models/dots_scribe/guard.rs``) is checked against
this file's cases step by step: for every case the port must report the
upstream's penalties after every token, and nothing at the steps the
upstream left alone.

The cases are drawn with a fixed seed from a small vocabulary and a loose
JSON shape, so that they open and close ``text`` values, escape quotes,
repeat tokens, repeat patterns and repeat segments.  The expectations are
the upstream's own code -- ``loop_penalties`` and ``TextGuard`` as copied
into ``reference_mini.py`` -- never a second implementation.

    models/.venv/Scripts/python.exe tools/oracle/dots_scribe/guard_cases.py

writes ``guard_cases.txt`` next to this script.  A case is one line::

    <tokens, comma separated>|<step>:<token>=<penalty>;...

``step`` counts the tokens taken so far, so it is the index of the step
whose next token is damped; the event list is empty when the guard never
fired.
"""

from __future__ import annotations

import pathlib
import random

import reference_mini

CASES = 400
SEED = 20261226

# The vocabulary of the Rust test's ``PIECES``: token ``n`` decodes to
# ``PIECES[n - 1]``.
PIECES = [
    "text",
    "speaker",
    '":"',
    '"',
    "\\",
    "a",
    "b",
    "c",
    "hello",
    "speaker_0",
    ",",
    "{",
    '\\"',
]
TEXT, SPEAKER, SEPARATOR, QUOTE, BACKSLASH = 1, 2, 3, 4, 5
A, B, C, HELLO, SPEAKER0, COMMA, OPEN_BRACE, ESCAPED_QUOTE = 6, 7, 8, 9, 10, 11, 12, 13

# The pieces that neither open nor close a text value: what a long pattern
# can be drawn from.
CONTENT = [TEXT, SPEAKER, A, B, C, HELLO, SPEAKER0, COMMA, OPEN_BRACE]


class FakeTokenizer:
    def __init__(self, pieces):
        self.table = {text: i for i, text in enumerate(pieces, start=1)}
        self.by_id = {i: text for i, text in enumerate(pieces, start=1)}

    def convert_tokens_to_ids(self, tokens):
        return [self.table[t] for t in tokens]

    def decode(self, ids):
        return "".join(self.by_id[i] for i in ids)


def text_value(rng: random.Random) -> list[int]:
    """A ``"text":"...`` key with a value that may loop and may close."""
    tokens = [QUOTE, TEXT, SEPARATOR]
    style = rng.choice(
        ["plain", "stuck", "alternating", "pattern", "escaped", "closed", "long"]
    )
    length = rng.randint(0, 40)
    pattern = rng.choice([[HELLO], [A], [HELLO, A], [A, B], [A, B, C], [HELLO, HELLO, A], [B, C]])
    if style == "long":
        # A pattern as long as the rule's limit (16), or one token past it,
        # behind some noise: the limit and the 48-token window both show.
        long = [rng.choice(CONTENT) for _ in range(rng.randint(14, 18))]
        tokens += [rng.choice(CONTENT) for _ in range(rng.randint(0, 20))]
        copies = [long for _ in range(rng.randint(2, 4))]
        if rng.random() < 0.5:
            copies[-1] = copies[-1][: rng.randint(0, len(long))]
        for copy in copies:
            tokens += copy
        return tokens
    for index in range(length):
        if style == "stuck" and index >= 3:
            tokens.append(tokens[-1])
        elif style in ("alternating", "pattern") and index >= 3:
            tokens.append(pattern[index % len(pattern)])
        elif style == "escaped" and rng.random() < 0.3:
            tokens.append(rng.choice([BACKSLASH, ESCAPED_QUOTE, QUOTE]))
        else:
            tokens.append(rng.choice([HELLO, A, B, C, COMMA]))
    if style == "closed" and rng.random() < 0.7:
        tokens.append(QUOTE)
    return tokens


def speaker_segment(rng: random.Random) -> list[int]:
    """``"speaker":"speaker_0",`` -- the start of a segment."""
    tokens = [QUOTE, SPEAKER, SEPARATOR]
    tokens.append(SPEAKER0 if rng.random() < 0.8 else rng.choice([A, B, C]))
    tokens.append(COMMA)
    return tokens


def answer(rng: random.Random) -> list[int]:
    style = rng.choice(["random", "structured", "segments", "loops"])
    tokens: list[int] = [OPEN_BRACE] if rng.random() < 0.8 else []
    if style == "random":
        for _ in range(rng.randint(0, 140)):
            tokens.append(rng.randint(1, len(PIECES)))
        return tokens
    if style == "segments":
        # The segment rule wants identical segments, so the copies are
        # copies more often than chance would make them -- three to five of
        # them, so the rule fires, stops at the second's length and starts
        # again on the next one.  The last one is cut anywhere.
        segments = [speaker_segment(rng) + text_value(rng) + [QUOTE, COMMA]]
        for _ in range(rng.randint(2, 4)):
            if rng.random() < 0.7:
                segments.append(list(segments[-1]))
            else:
                segments.append(speaker_segment(rng) + text_value(rng) + [QUOTE, COMMA])
        for segment in segments[:-1]:
            tokens += segment
        last = segments[-1]
        tokens += last[: rng.randint(0, len(last))]
        return tokens
    for _ in range(rng.randint(1, 4)):
        if style == "structured":
            tokens += speaker_segment(rng) + text_value(rng)
            if rng.random() < 0.5:
                tokens += [QUOTE, COMMA]
        else:
            tokens += text_value(rng)
            if rng.random() < 0.4:
                tokens += [QUOTE]
            if rng.random() < 0.3:
                tokens += [COMMA] + speaker_segment(rng)
        if rng.random() < 0.1:
            for _ in range(rng.randint(1, 12)):
                tokens.append(rng.randint(1, len(PIECES)))
    return tokens


def main() -> None:
    tokenizer = FakeTokenizer(PIECES)
    rng = random.Random(SEED)
    lines: list[str] = []
    fired = 0
    for _ in range(CASES):
        tokens = answer(rng)
        guard = reference_mini.TextGuard(tokenizer)
        events: list[str] = []
        for step, token in enumerate(tokens, start=1):
            guard.advance(token)
            for penalized, penalty in sorted(guard.penalties().items()):
                events.append(f"{step}:{penalized}={penalty:g}")
        fired += len(events)
        lines.append(
            ",".join(str(token) for token in tokens) + "|" + ";".join(events)
        )
    header = (
        "# The upstream's TextGuard on random answers: one case per line,\n"
        "# <tokens>|<step>:<token>=<penalty>;...  Generated with a fixed seed by\n"
        "# tools/oracle/dots_scribe/guard_cases.py; do not edit by hand.\n"
    )
    out = pathlib.Path(__file__).with_name("guard_cases.txt")
    out.write_text(header + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{CASES} cases, {fired} firings, {sum(len(line.split('|')[0].split(',')) for line in lines)} tokens -> {out}")


if __name__ == "__main__":
    main()
