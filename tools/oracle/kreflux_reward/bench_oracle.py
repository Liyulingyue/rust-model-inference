#!/usr/bin/env python3
"""Measure the official Transformers forward on one fixed Kreflux case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


QUERY = "How can I return a sorted copy of a Python list called values without changing the original?"
RESPONSE = "Call sorted(values). It returns a new list and leaves values unchanged."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": QUERY},
            {"role": "assistant", "content": RESPONSE},
        ],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    config = AutoConfig.from_pretrained(args.model, num_labels=1)
    config.get_text_config().num_labels = 1
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, config=config, dtype=torch.bfloat16
    ).eval()
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        for _ in range(args.warmups):
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
            samples.append((time.perf_counter() - start) * 1000.0)
        score = float(logits[0, 0].float().item())
    result = {
        "reference": "transformers-5.3.0",
        "dtype": "bfloat16",
        "threads": args.threads,
        "tokens": len(token_ids),
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "score": score,
    }
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
