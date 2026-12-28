"""Compare the engine's logits with the reference's, step by step.

Both sides dump one float32 row of logits per step for the **same** inputs
(the reference's greedy tokens, fed to both as teacher forcing):

```sh
models/.venv/Scripts/python.exe tools/oracle/ace_music/reference_lm.py \\
    --checkpoint models/ACE-Music-V1-Flash --max-tokens 16 \\
    --dtype float32 --dump-logits /tmp/ace/reference_logits.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_LOGITS_DUMP=/tmp/ace/engine_logits.bin \\
    cargo test --profile release-fast --lib ace_music -- --ignored --nocapture

models/.venv/Scripts/python.exe tools/oracle/ace_music/compare_logits.py \\
    --reference /tmp/ace/reference_logits.bin --engine /tmp/ace/engine_logits.bin
```

A step passes when both sides pick the same token, or when the reference's
first two are so close that the engine's error reaches across them. The
second case is reported on its own, with the margin and the error side by
side, so a flip can never be waved through as noise without the numbers that
say so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def load(path: Path, steps: int, vocab: int) -> np.ndarray:
    raw = np.fromfile(path, dtype="<f4")
    if raw.size != steps * vocab:
        raise SystemExit(
            f"{path} holds {raw.size} values, expected {steps} x {vocab}: "
            "the two dumps must cover the same steps"
        )
    return raw.reshape(steps, vocab)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=280845)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.0,
        help="a flip passes when the margin is at most this many times the step's max error",
    )
    args = parser.parse_args()

    reference = load(args.reference, args.steps, args.vocab)
    engine = load(args.engine, args.steps, args.vocab)

    print(f"{'step':>4}  {'max abs':>9}  {'mean abs':>9}  {'margin':>8}  top-2 of the reference  engine")
    unexplained = []
    for step in range(args.steps):
        difference = np.abs(engine[step] - reference[step])
        order = np.argsort(-reference[step], kind="stable")
        first, second = int(order[0]), int(order[1])
        margin = float(reference[step][first] - reference[step][second])
        engine_pick = int(np.argmax(engine[step]))
        agrees = engine_pick == first
        max_abs = float(difference.max())
        if agrees:
            verdict = "same"
        elif margin <= args.tolerance * max_abs:
            verdict = f"flip, within the error ({engine_pick})"
        else:
            verdict = f"FLIP, {margin / max_abs:.1f}x the error ({engine_pick})"
            unexplained.append(step)
        print(
            f"{step:>4}  {max_abs:>9.5f}  {float(difference.mean()):>9.6f}  {margin:>8.4f}"
            f"  {first} / {second:<7}  {verdict}"
        )

    worst = float(np.abs(engine - reference).max())
    print(f"largest difference over all steps and ids: {worst:.5f}")
    if unexplained:
        print(f"steps whose flip the error does not explain: {unexplained}")
        sys.exit(1)
    print("every step agrees, or flips only within its own error")


if __name__ == "__main__":
    main()
