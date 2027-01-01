#!/usr/bin/env python3
"""Compare a Rust Search-ASR parity trace with the Python audio oracle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Declared acceptance gates. The mel checkpoints use the repository's existing
# audio-frontend gate. Convolution and transformer rows accumulate F16/F32
# rounding, so they use relative error instead of a fixed absolute bound on
# deep activations; PCM must match because both sides decode the same WAV.
GATES: dict[str, tuple[float | None, float, float]] = {
    "audio.pcm": (0.0, 0.0, 1.0),
    # Raw log-Mel includes pre-clamp low-energy bins that the model never
    # sees; only the normalized/padded tensors carry a max-abs gate.
    "audio.raw_log_mel": (None, 1e-4, 0.99999999),
    "audio.normalized_mel": (1e-3, 1e-4, 0.99999999),
    "audio.padded_mel": (1e-3, 1e-4, 0.99999999),
    "asr.after_conv_blocks": (1e-3, 1e-3, 0.999999),
    "asr.after_transformer": (None, 1e-3, 0.999999),
    "asr.projected": (None, 1e-3, 0.999999),
}


def load_trace(path: Path) -> dict[str, list[np.ndarray]]:
    entries: dict[str, list[np.ndarray]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        values = np.fromfile(entry["binary_path"], dtype="<f4")
        expected = int(np.prod(entry["shape"], dtype=np.int64))
        if values.size != expected:
            raise ValueError(
                f"{entry['name']}: {entry['binary_path']} has {values.size} values, "
                f"shape needs {expected}"
            )
        entries.setdefault(entry["name"], []).append(values.reshape(entry["shape"]))
    return entries


def metrics(actual: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: actual {actual.shape}, expected {expected.shape}")
    actual64 = actual.astype(np.float64).reshape(-1)
    expected64 = expected.astype(np.float64).reshape(-1)
    difference = actual64 - expected64
    max_abs = float(np.max(np.abs(difference)))
    rmse = float(np.sqrt(np.mean(difference * difference)))
    reference_rms = float(np.sqrt(np.mean(expected64 * expected64)))
    relative_rmse = rmse / max(reference_rms, 1e-30)
    actual_norm = float(np.linalg.norm(actual64))
    expected_norm = float(np.linalg.norm(expected64))
    cosine = (
        1.0
        if max_abs == 0.0
        else min(
            1.0,
            float(np.dot(actual64, expected64) / max(actual_norm * expected_norm, 1e-30)),
        )
    )
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "relative_rmse": relative_rmse,
        "cosine": cosine,
        "actual_norm": actual_norm,
        "expected_norm": expected_norm,
    }


def compare_named(
    results: list[dict],
    name: str,
    actual: list[np.ndarray],
    expected: list[np.ndarray],
) -> None:
    if len(actual) != len(expected):
        raise ValueError(f"{name}: {len(actual)} trace values, {len(expected)} oracle values")
    for occurrence, (left, right) in enumerate(zip(actual, expected)):
        result = metrics(left, right)
        max_abs, max_relative_rmse, min_cosine = GATES[name]
        result.update(
            {
                "name": name,
                "occurrence": occurrence,
                "shape": list(left.shape),
                "gate": {
                    "max_abs": max_abs,
                    "max_relative_rmse": max_relative_rmse,
                    "min_cosine": min_cosine,
                },
            }
        )
        result["passed"] = (
            (max_abs is None or result["max_abs"] <= max_abs)
            and result["relative_rmse"] <= max_relative_rmse
            and result["cosine"] >= min_cosine
        )
        results.append(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero when any checkpoint misses its declared gate",
    )
    args = parser.parse_args()

    trace = load_trace(args.trace)
    oracle = np.load(args.oracle)
    padded_frames = [int(value) for value in oracle["window_padded_frames"]]
    padded_mel = np.split(oracle["padded_mel"], np.cumsum(padded_frames)[:-1], axis=1)
    expected = {
        "audio.pcm": [oracle["pcm"]],
        "audio.raw_log_mel": [oracle["raw_log_mel"]],
        "audio.normalized_mel": [oracle["normalized_mel"]],
        "audio.padded_mel": padded_mel,
        "asr.after_conv_blocks": [
            value.reshape(1, *value.shape) for value in oracle["after_conv"]
        ],
        "asr.after_transformer": [oracle["after_transformer"]],
        "asr.projected": [oracle["projected"]],
    }
    actual = {
        "asr.after_transformer": [
            np.concatenate(trace["asr.after_transformer"], axis=0)
        ],
        "asr.projected": [np.concatenate(trace["asr.projected"], axis=0)],
    }
    actual.update(
        {
            name: trace[name]
            for name in (
                "audio.pcm",
                "audio.raw_log_mel",
                "audio.normalized_mel",
                "audio.padded_mel",
                "asr.after_conv_blocks",
            )
        }
    )

    results: list[dict] = []
    for name in (
        "audio.pcm",
        "audio.raw_log_mel",
        "audio.normalized_mel",
        "audio.padded_mel",
        "asr.after_conv_blocks",
        "asr.after_transformer",
        "asr.projected",
    ):
        compare_named(results, name, actual[name], expected[name])

    print(f"{'checkpoint':30} {'occ':>3} {'shape':>18} {'max_abs':>12} {'rmse':>12} {'rel_rmse':>12} {'cosine':>14} {'gate':>6}")
    for result in results:
        shape = "x".join(str(value) for value in result["shape"])
        print(
            f"{result['name']:30} {result['occurrence']:3d} {shape:>18} "
            f"{result['max_abs']:12.6g} {result['rmse']:12.6g} "
            f"{result['relative_rmse']:12.6g} {result['cosine']:14.12f} "
            f"{'PASS' if result['passed'] else 'FAIL':>6}"
        )
    if args.json_out:
        args.json_out.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.json_out}")
    failures = [result for result in results if not result["passed"]]
    if failures:
        names = ", ".join(f"{row['name']}[{row['occurrence']}]" for row in failures)
        summary = f"FAIL: {len(failures)}/{len(results)} checkpoints missed the declared gate: {names}"
        print(summary, flush=True)
        print(summary, file=sys.stderr)
        if args.check:
            raise SystemExit(1)
    elif args.check:
        print(f"all {len(results)} checkpoints passed")


if __name__ == "__main__":
    main()
