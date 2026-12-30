#!/usr/bin/env python3
"""Compare Neutrino-2 reference logits with a parity-trace capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PROFILES = {
    # Calibrated from official Metal 4 vs Metal 3.2 fp16 variability
    # (up to 4.7% relative L2, 0.00201 KL, 0.99899 cosine).
    "f16": (0.06, 0.01, 0.998),
    # Lossy quantized exports add storage error on top of fp16 variability.
    "q8_0": (0.10, 0.025, 0.995),
    "q4_k": (0.20, 0.06, 0.980),
}


def log_probs(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    shifted = values - values.max()
    return shifted - np.log(np.exp(shifted).sum())


def metrics(reference: np.ndarray, actual: np.ndarray) -> dict[str, float | int | bool]:
    reference = reference.astype(np.float64)
    actual = actual.astype(np.float64)
    error = actual - reference
    reference_log = log_probs(reference)
    actual_log = log_probs(actual)
    reference_best = int(reference.argmax())
    actual_best = int(actual.argmax())
    sorted_reference = np.sort(reference)
    cosine = float(
        np.dot(reference.ravel(), actual.ravel())
        / (np.linalg.norm(reference.ravel()) * np.linalg.norm(actual.ravel()))
    )
    return {
        "greedy_reference": reference_best,
        "greedy_actual": actual_best,
        "reference_margin": float(sorted_reference[-1] - sorted_reference[-2]),
        "max_abs": float(np.abs(error).max()),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(reference)),
        "cosine": cosine,
        "kl_reference_actual": float(
            np.dot(np.exp(reference_log), reference_log - actual_log)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle_npz", type=Path)
    parser.add_argument("rust_trace", type=Path)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="f16")
    parser.add_argument("--max-relative-l2", type=float)
    parser.add_argument("--max-kl", type=float)
    parser.add_argument("--min-cosine", type=float)
    parser.add_argument("--allow-greedy-mismatch", action="store_true")
    opts = parser.parse_args()
    max_relative_l2, max_kl, min_cosine = PROFILES[opts.profile]
    if opts.max_relative_l2 is not None:
        max_relative_l2 = opts.max_relative_l2
    if opts.max_kl is not None:
        max_kl = opts.max_kl
    if opts.min_cosine is not None:
        min_cosine = opts.min_cosine

    oracle = np.load(opts.oracle_npz)
    reference_logits = oracle["logits"]
    reference_ids = oracle["steps"].astype(np.uint32)
    rust = [
        entry
        for line in opts.rust_trace.read_text(encoding="utf-8").splitlines()
        if (entry := json.loads(line))["name"] == "inkling2.logits"
    ]
    if reference_logits.ndim != 2 or reference_logits.shape[1] != 200_058:
        raise ValueError(f"Invalid reference shape: {reference_logits.shape}")
    if len(rust) != reference_logits.shape[0]:
        raise ValueError(
            f"Expected {reference_logits.shape[0]} steps; got {len(rust)}"
        )

    reports = []
    for step, (reference, entry, expected_id) in enumerate(
        zip(reference_logits, rust, reference_ids, strict=True)
    ):
        actual = np.fromfile(entry["binary_path"], dtype="<f4")
        if actual.shape != reference.shape:
            raise ValueError(
                f"Step {step}: reference {reference.shape}, actual {actual.shape}"
            )
        if not np.isfinite(reference).all() or not np.isfinite(actual).all():
            raise ValueError(f"Nonfinite logits at step {step}")
        report = metrics(reference, actual)
        if report["greedy_reference"] != int(expected_id):
            raise ValueError(f"Reference IDs and logits disagree at step {step}")
        greedy_match = report["greedy_reference"] == report["greedy_actual"]
        numeric_pass = (
            report["relative_l2"] <= max_relative_l2
            and report["kl_reference_actual"] <= max_kl
            and report["cosine"] >= min_cosine
        )
        reports.append(
            {
                "step": step,
                "expected_id": int(expected_id),
                **report,
                "greedy_match": greedy_match,
                "numeric_pass": numeric_pass,
                "pass": numeric_pass
                and (opts.allow_greedy_mismatch or greedy_match),
            }
        )

    print(json.dumps(reports, indent=2))
    return 0 if all(report["pass"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
