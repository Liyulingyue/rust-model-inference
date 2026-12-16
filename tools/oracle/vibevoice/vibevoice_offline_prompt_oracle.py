#!/usr/bin/env python3
"""Oracle for the VibeVoice ASR offline (non-streaming) prompt.

The offline checkpoint does not use the streaming prompt. The upstream
`VibeVoiceASRProcessor._process_single_audio` builds a chat template with a
system turn and a user turn whose content is

    <|object_ref_start|> + one <|box_start|> per latent frame +
    <|object_ref_end|> + the duration line

and the placeholder run is replaced by the projected audio features. This
script writes the token ids around that run, so the Rust prompt builder can be
checked against the upstream tokenizer.

The upstream `VibeVoiceASRTextTokenizerFast` overrides the chat template with
the plain ChatML one (no default system prompt), so the rendered text is
fixed and can be built here directly. Verified against the upstream class:
both produce the same ids.

Usage:
  python3 tools/oracle/vibevoice/vibevoice_offline_prompt_oracle.py \
      --tokenizer-dir models/VibeVoice-ASR-Streaming-7B \
      --frames 26 --duration 17.28 --out /tmp/vv-oracle/offline_prompt.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a helpful assistant that transcribes audio input into text output in JSON format."
)
KEYS = ["Start time", "End time", "Speaker ID", "Content"]
SPEECH_START = "<|object_ref_start|>"
SPEECH_END = "<|object_ref_end|>"
SPEECH_PAD = "<|box_start|>"


def build_text(frames: int, duration: float, context_info: str | None) -> str:
    keys = ", ".join(KEYS)
    if context_info:
        suffix = (
            f"This is a {duration:.2f} seconds audio, with extra info: {context_info}\n\n"
            f"Please transcribe it with these keys: {keys}"
        )
    else:
        suffix = (
            f"This is a {duration:.2f} seconds audio, please transcribe it with these keys: {keys}"
        )
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{SPEECH_START}"
        + SPEECH_PAD * frames
        + f"{SPEECH_END}\n{suffix}<|im_end|>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VibeVoice offline prompt oracle")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--context-info", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    text = build_text(args.frames, args.duration, args.context_info)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    pad_id = tokenizer.convert_tokens_to_ids(SPEECH_PAD)
    if ids.count(pad_id) != args.frames:
        raise SystemExit(
            f"expected {args.frames} {SPEECH_PAD} placeholders, found {ids.count(pad_id)}"
        )
    first = ids.index(pad_id)
    prefix = ids[:first]
    suffix = ids[first + args.frames :]

    payload = {
        "tokenizer_dir": str(Path(args.tokenizer_dir).resolve()),
        "frames": args.frames,
        "duration": args.duration,
        "context_info": args.context_info,
        "speech_pad_id": pad_id,
        "prefix": prefix,
        "suffix": suffix,
        "text": text,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: prefix {len(prefix)} ids, suffix {len(suffix)} ids")


if __name__ == "__main__":
    main()
