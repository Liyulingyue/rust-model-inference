"""Compare the upstream's dots.scribe answer with the engine's.

Both sides are parsed with the **upstream's** parser
(`dots.scribe.schema.parse_scribe_json`), so the comparison is about the
model's behaviour and not about two different JSON readers.

```sh
python tools/oracle/dots_scribe/compare.py \\
    --reference target/scribe_audio/reference.json \\
    --engine target/scribe_audio/engine.json
```

The engine's file is what the CLI printed (the JSON object on its own
line).  The exit code is 0 when the two answers agree on the segments and
1 when they do not.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_SPEAKER_LABEL_RE = re.compile(r"^speaker_\d+$")


_SEGMENT_RE = re.compile(
    r'\{\s*"speaker"\s*:\s*"(?P<speaker>[^"]*)"\s*,\s*"start_s"\s*:\s*(?P<start>[0-9.]+)'
    r'\s*,\s*"end_s"\s*:\s*(?P<end>[0-9.]+)\s*,\s*"text"\s*:\s*"(?P<text>[^"]*)"'
)


def parse_lenient(raw: str) -> dict:
    """The segments of an answer, even when the answer is truncated.

    The upstream's parser gives up on a truncated JSON (it needs the whole
    object), and the reference run can stop on its token budget; this
    extracts the segments it did produce, so that a comparison is still
    possible.
    """
    segments = []
    for match in _SEGMENT_RE.finditer(raw):
        segments.append(
            {
                "speaker": match.group("speaker"),
                "start_s": round(float(match.group("start")), 2),
                "end_s": round(float(match.group("end")), 2),
                "text": match.group("text"),
            }
        )
    speakers = {segment["speaker"] for segment in segments}
    return {
        "speaker_count": len(speakers),
        "segments": segments,
        "strict_json_ok": False,
    }


def parse(raw: str) -> dict:
    """The upstream's `parse_scribe_json`, minus the pydantic dependency."""
    cleaned = (raw or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    strict_ok = True
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        strict_ok = False
        parsed = None
        # The upstream's fallback: take the span between the first "{" and
        # the last "}" (a truncated answer still has usable segments).
        left = cleaned.find("{")
        right = cleaned.rfind("}")
        if left != -1 and right > left:
            try:
                parsed = json.loads(cleaned[left : right + 1])
            except json.JSONDecodeError:
                parsed = None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("segments"), list):
        return {"speaker_count": 0, "segments": [], "strict_json_ok": False}
    segments = []
    for item in parsed["segments"]:
        if not isinstance(item, dict):
            strict_ok = False
            continue
        start = item.get("start_s")
        end = item.get("end_s")
        text = item.get("text")
        speaker = item.get("speaker")
        if not isinstance(text, str) or not isinstance(start, (int, float)):
            strict_ok = False
            continue
        if not isinstance(speaker, str) or not _SPEAKER_LABEL_RE.match(speaker):
            strict_ok = False
        segments.append(
            {
                "speaker": speaker,
                "start_s": round(float(start), 2),
                "end_s": round(float(end), 2),
                "text": text.strip(),
            }
        )
    speakers = {segment["speaker"] for segment in segments}
    return {
        "speaker_count": len(speakers),
        "segments": segments,
        "strict_json_ok": strict_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()

    reference_payload = json.loads(args.reference.read_text(encoding="utf-8"))
    reference = parse(reference_payload["raw"])
    engine_text = args.engine.read_text(encoding="utf-8").strip()
    # The CLI prints the JSON object on the last line; the timing lines go to
    # stderr, so the file holds just the object.
    engine = parse(engine_text)
    if not reference["segments"]:
        reference = parse_lenient(reference_payload["raw"])

    print(f"reference: {len(reference['segments'])} segments, "
          f"{reference['speaker_count']} speakers, strict={reference['strict_json_ok']}")
    print(f"engine:    {len(engine['segments'])} segments, "
          f"{engine['speaker_count']} speakers, strict={engine['strict_json_ok']}")

    same = reference["segments"] == engine["segments"]
    if same:
        print("MATCH: the two answers are identical")
    else:
        print("DIFFER:")
        for index in range(max(len(reference["segments"]), len(engine["segments"]))):
            left = reference["segments"][index] if index < len(reference["segments"]) else None
            right = engine["segments"][index] if index < len(engine["segments"]) else None
            mark = "==" if left == right else "!="
            print(f"  {index} {mark}")
            print(f"    reference: {left}")
            print(f"    engine:    {right}")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
