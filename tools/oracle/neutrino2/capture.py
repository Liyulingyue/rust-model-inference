#!/usr/bin/env python3
"""Capture reference token IDs and complete logits from fermion-research."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="plain text prompt (used unless --prompt-file is set)",
    )
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--kv", choices=["fp16"], default="fp16")
    opts = parser.parse_args()
    if opts.steps < 1:
        raise ValueError("--steps must be positive")
    prompt = (
        opts.prompt_file.read_text(encoding="utf-8")
        if opts.prompt_file
        else opts.prompt
    )

    from fermion._neutrino2.engine import ColliderNativeEngine
    from fermion._neutrino2.runtime import NeutrinoTokenizer

    tokenizer = NeutrinoTokenizer(opts.model_dir)
    prompt_ids = list(tokenizer.tok.encode(prompt, add_special_tokens=False).ids)
    engine = ColliderNativeEngine(
        opts.model_dir / "neutrino-2-mac.weights",
        max_seq=4096,
        kv_mode=opts.kv,
        quiet=True,
    )
    engine.reset_cache()
    started = time.monotonic()
    next_id, logits = engine.prefill_tokens(prompt_ids, need_logits=True)
    prefill_seconds = time.monotonic() - started
    steps: list[int] = []
    rows: list[np.ndarray] = []
    decode_seconds: list[float] = []
    for step in range(opts.steps):
        rows.append(np.asarray(logits, dtype=np.float32).copy())
        steps.append(int(next_id))
        if step + 1 == opts.steps:
            break
        started = time.monotonic()
        next_id, logits = engine.step_token(next_id, need_logits=True)
        decode_seconds.append(time.monotonic() - started)

    np.savez(
        opts.output_prefix.with_suffix(".npz"),
        prompt_ids=np.asarray(prompt_ids, dtype=np.uint32),
        steps=np.asarray(steps, dtype=np.uint32),
        logits=np.stack(rows),
        prefill_seconds=np.asarray(prefill_seconds, dtype=np.float64),
        decode_seconds=np.asarray(decode_seconds, dtype=np.float64),
    )
    with opts.output_prefix.with_suffix(".ids").open("w", encoding="utf-8") as output:
        output.write("prompt " + " ".join(map(str, prompt_ids)) + "\n")
        for step, token_id in enumerate(steps):
            output.write(f"step {step} {token_id} 0.0\n")
    print(
        f"prompt={prompt_ids} steps={steps} "
        f"prefill={prefill_seconds:.3f}s decode={np.mean(decode_seconds) * 1000:.1f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
