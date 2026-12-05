#!/usr/bin/env python3
"""Compare complete logits on the same reference-driven decode trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np


def log_probs(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def metrics(ref, actual):
    ref = ref.astype(np.float64)
    actual = actual.astype(np.float64)
    err = actual - ref
    a, b = log_probs(ref), log_probs(actual)
    ref_best, actual_best = int(ref.argmax()), int(actual.argmax())
    return {
        "greedy_reference": ref_best,
        "greedy_actual": actual_best,
        "reference_margin": float(np.sort(ref)[-1] - np.sort(ref)[-2]),
        "max_abs": float(np.abs(err).max()),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(ref)),
        "kl_reference_actual": float(np.dot(np.exp(a), a - b)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle_ids", type=Path)
    parser.add_argument("oracle_prefix", type=Path)
    parser.add_argument("rust_trace", type=Path)
    parser.add_argument("--max-relative-l2", type=float, default=0.02)
    parser.add_argument("--max-kl", type=float, default=0.01)
    opts = parser.parse_args()
    counts = opts.oracle_ids.read_text().splitlines()
    if not counts or not counts[0].startswith("prompt ") or len(counts) < 2:
        raise ValueError("Oracle must capture prompt IDs and at least one step")
    fields = [line.split() for line in counts[1:]]
    if any(len(row) != 4 or row[0] != "step" for row in fields):
        raise ValueError("Malformed oracle step records")
    indices = [int(row[1]) for row in fields]
    if indices != list(range(len(indices))):
        raise ValueError(f"Noncontiguous oracle step indices: {indices}")
    rust = [
        row
        for line in opts.rust_trace.read_text().splitlines()
        if (row := json.loads(line))["name"] == "inkling2.logits"
    ]
    if len(rust) != len(indices):
        raise ValueError(f"Expected {len(indices)} steps; got {len(rust)}")
    reports = []
    for index, entry in zip(indices, rust, strict=True):
        ref = np.fromfile(f"{opts.oracle_prefix}.{index}.f32", dtype="<f4")
        actual = np.fromfile(entry["binary_path"], dtype="<f4")
        if ref.shape != (200_058,) or ref.shape != actual.shape:
            raise ValueError(f"Invalid logit shape: {ref.shape}, {actual.shape}")
        if not np.isfinite(ref).all() or not np.isfinite(actual).all():
            raise ValueError(f"Nonfinite logits at step {index}")
        report = metrics(ref, actual)
        if report["greedy_reference"] != int(fields[index][2]):
            raise ValueError(f"Reference IDs and logits disagree at step {index}")
        report["step"] = index
        report["greedy_match"] = report["greedy_reference"] == report["greedy_actual"]
        report["numeric_pass"] = (
            report["relative_l2"] <= opts.max_relative_l2
            and report["kl_reference_actual"] <= opts.max_kl
        )
        report["pass"] = report["greedy_match"] and report["numeric_pass"]
        reports.append(report)
    print(json.dumps(reports, indent=2))
    return 0 if all(row["pass"] for row in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
