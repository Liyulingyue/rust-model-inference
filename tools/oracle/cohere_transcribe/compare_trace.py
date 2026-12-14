"""Gate an `RMI_PARITY_TRACE` run against `dump_golden.py` output.

The comparison checks the prompt and generated token IDs exactly, then applies
per-stage numerical tolerances. It exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Stage -> (max_abs, min_cosine). These are deliberately loose enough for
# different conv/attention/BF16 reduction orders but tight enough to catch a
# wrong layout, prompt, or missing stage.
LIMITS = {
    "mel": (1e-3, 0.9999),
    "pre": (1e-2, 0.9999),
    "blk_0": (1e-2, 0.9999),
    "blk_1": (1e-2, 0.9999),
    "blk_2": (1e-2, 0.9999),
    "enc": (1e-2, 0.999),
    "logits0": (1e-2, 0.9999),
}


def load(row: dict) -> np.ndarray:
    return np.fromfile(row["binary_path"], dtype=np.float32).reshape(row["shape"])


def compare_stage(
    name: str, got: np.ndarray, reference: np.ndarray, failures: list[str]
) -> None:
    if got.shape != reference.shape:
        failures.append(f"{name}: shape {got.shape} != {reference.shape}")
        return
    left = got.reshape(-1).astype(np.float64)
    right = reference.reshape(-1).astype(np.float64)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        failures.append(f"{name}: non-finite values")
        return
    delta = left - right
    max_abs = float(np.abs(delta).max(initial=0.0))
    rmse = float(np.sqrt((delta * delta).mean()))
    denominator = float(np.linalg.norm(right))
    relative = float(np.linalg.norm(delta) / denominator) if denominator else 0.0
    cosine = float(left @ right / (np.linalg.norm(left) * denominator + 1e-30))
    print(
        f"{name:8s} max_abs={max_abs:.6g} rmse={rmse:.6g} "
        f"rel={relative:.6g} cos={cosine:.9f}"
    )
    max_limit, cosine_limit = LIMITS[name]
    if max_abs > max_limit:
        failures.append(f"{name}: max_abs {max_abs:.6g} > {max_limit:.6g}")
    if cosine < cosine_limit:
        failures.append(f"{name}: cosine {cosine:.9f} < {cosine_limit:.9f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("golden", type=Path)
    args = parser.parse_args()

    golden = np.load(args.golden)
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        by_name.setdefault(row["name"], []).append(row)

    failures: list[str] = []
    if "mel" in by_name:
        compare_stage("mel", load(by_name["mel"][0]).T, golden["mel"], failures)
    else:
        failures.append("mel: missing from trace")
    for name in ["pre", "blk_0", "blk_1", "blk_2", "enc"]:
        if name in by_name:
            compare_stage(name, load(by_name[name][0]), golden[name], failures)
        else:
            failures.append(f"{name}: missing from trace")
    if "logits" in by_name:
        logits = load(by_name["logits"][0])
        compare_stage("logits0", logits, golden["logits0"], failures)
        got = int(logits.argmax())
        reference = int(golden["logits0"].argmax())
        print("argmax", got, "reference", reference)
        if got != reference:
            failures.append(f"logits0: argmax {got} != {reference}")
    else:
        failures.append("logits: missing from trace")

    if "prompt" in golden:
        expected = golden["prompt"].tolist()
        if "prompt" not in by_name:
            failures.append("prompt: missing from trace")
        else:
            got = [int(value) for value in by_name["prompt"][0]["token_ids"]]
            print("prompt", got, "reference", expected)
            if got != expected:
                failures.append(f"prompt: {got} != {expected}")
    if "ids" in golden:
        expected = golden["ids"].tolist()
        if "ids" not in by_name:
            failures.append("ids: missing from trace")
        else:
            got = [int(value) for row in by_name["ids"] for value in row["token_ids"]]
            print("ids", got, "reference", expected)
            if got != expected:
                failures.append(f"ids: {len(got)} tokens != {len(expected)}")
    if "text" in golden and "ref_text" in golden:
        print("text", str(golden["text"]))
        print("ref ", str(golden["ref_text"]))
        if str(golden["text"]) != str(golden["ref_text"]):
            failures.append("text: golden text differs from the reference transcript")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
