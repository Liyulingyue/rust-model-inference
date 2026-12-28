"""The upstream's condition format, transcribed, and a dump for the engine.

The upstream hands the diffusion transformer two plain texts
(``acemusic/lm/conditions.py``): the caption text the prompt tower reads and
the lyric text the lyric tower reads.  This script transcribes that file --
the templates, the metadata rules and the language rule -- and writes the
two texts of every case so the engine's own formatting can be compared
against them.

The cases are a JSON list; every field may be ``null``:

```json
[{"caption": "a warm acoustic guitar", "lyrics": "[Instrumental]",
  "duration_seconds": 30.0, "bpm": "100", "timesignature": "4/4",
  "keyscale": "C major", "vocal_language": "en"}]
```

The dump is the two texts per case, each a little-endian ``uint32`` length
followed by that many UTF-8 bytes.

```bash
python tools/oracle/ace_music/reference_conditions.py \
  --cases tools/oracle/ace_music/condition_cases.json \
  --dump /tmp/conditions.bin
```

The upstream's third language rule -- ``py3langid`` classifying the lyric
when the plan has no language -- is not transcribed here: ``py3langid`` is
not a dependency of this repository's environment.  The cases carry a
language whenever the lyric has words, which is the case the engine can
reproduce.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
CAPTION_PROMPT = """# Instruction
{}

# Caption
{}

# Metas
{}<|endoftext|>
"""
LYRIC_PROMPT = """# Languages
{}

# Lyric
{}<|endoftext|>
"""

#: The upstream's `dit_language` drops every bracketed span.
_SECTION_TAG = re.compile(r"\[[^\]]*\]")

#: The values the plan writes when it has nothing to say.
_PLACEHOLDERS = {"", "-1", "None", "none", "null", "N/A"}


def _meta_text(value) -> str:
    """The upstream's `_meta_text`."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in _PLACEHOLDERS else text


def dit_language(planned, lyrics: str) -> str:
    """The upstream's `dit_language`, without the `py3langid` fallback."""
    words = _SECTION_TAG.sub(" ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    raise ValueError("the case needs a language: the upstream classifies it with py3langid")


def format_condition(case: dict) -> tuple[str, str]:
    """The upstream's `format_condition`."""
    timesignature = _meta_text(case.get("timesignature"))
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(case.get('bpm'))}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {_meta_text(case.get('keyscale'))}\n"
        f"- duration: {math.ceil(case['duration_seconds'])} seconds\n"
    )
    caption_text = CAPTION_PROMPT.format(
        MUSIC_TOKEN_TASK_INSTRUCTION,
        case["caption"],
        metadata,
    )
    lyric_text = LYRIC_PROMPT.format(
        dit_language(case.get("vocal_language"), case.get("lyrics", "")),
        case.get("lyrics", ""),
    )
    return caption_text, lyric_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--print", action="store_true", help="print the texts instead of dumping them")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    payload = bytearray()
    for case in cases:
        caption_text, lyric_text = format_condition(case)
        if args.print:
            print("=" * 60)
            print(caption_text, end="")
            print("-" * 60)
            print(lyric_text, end="")
        for text in (caption_text, lyric_text):
            encoded = text.encode("utf-8")
            payload += struct.pack("<I", len(encoded))
            payload += encoded
    args.dump.write_bytes(bytes(payload))
    print(f"[ace-music] {len(cases)} conditions written to {args.dump}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
