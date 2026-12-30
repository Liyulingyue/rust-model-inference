#!/usr/bin/env python3
"""Compare a Rust CLI score dump against the official Transformers oracle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read_cli_scores(path: Path) -> dict[int, float]:
    scores = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("rank\t") or line.startswith("---"):
            break
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        _, index, score = parts
        scores[int(index)] = float(score)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--rust-cli", required=True, type=Path)
    parser.add_argument("--max-abs", type=float, required=True)
    parser.add_argument("--relative-l2", type=float, required=True)
    parser.add_argument("--cosine-min", type=float, required=True)
    args = parser.parse_args()

    oracle = json.loads(args.oracle.read_text(encoding="utf-8"))
    expected = [case["score"] for case in oracle["cases"]]
    actual = read_cli_scores(args.rust_cli)
    if len(actual) != len(expected):
        raise SystemExit(f"score count {len(actual)} != oracle count {len(expected)}")
    got = [actual[index] for index in range(len(expected))]
    diffs = [a - e for a, e in zip(got, expected)]
    max_abs = max(abs(d) for d in diffs)
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    expected_norm = math.sqrt(sum(e * e for e in expected))
    diff_norm = math.sqrt(sum(d * d for d in diffs))
    relative_l2 = diff_norm / max(expected_norm, 1e-30)
    cosine = sum(a * e for a, e in zip(got, expected)) / max(
        math.sqrt(sum(a * a for a in got)) * expected_norm, 1e-30
    )
    print(
        json.dumps(
            {
                "n": len(expected),
                "max_abs": max_abs,
                "rmse": rmse,
                "relative_l2": relative_l2,
                "cosine": cosine,
                "expected": expected,
                "actual": got,
            },
            indent=2,
        )
    )
    if max_abs > args.max_abs:
        raise SystemExit(f"max_abs {max_abs} > {args.max_abs}")
    if relative_l2 > args.relative_l2:
        raise SystemExit(f"relative_l2 {relative_l2} > {args.relative_l2}")
    if cosine < args.cosine_min:
        raise SystemExit(f"cosine {cosine} < {args.cosine_min}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
