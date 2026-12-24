#!/usr/bin/env python3
"""Compare one greedy decoding receipt against the pinned llama.cpp oracle."""
import argparse
from array import array
import json
import math
from pathlib import Path
import sys


def read_f32(path):
    values = array("f")
    values.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    return values


def errors(ref, actual):
    if not ref or len(ref) != len(actual) or not all(math.isfinite(x) for x in ref + actual):
        raise ValueError("expected equal, nonempty, finite tensors")
    norm_sq = sum(x * x for x in ref)
    if norm_sq == 0.0:
        raise ValueError("relative L2 requires a nonzero reference tensor")
    return {"relative_l2": math.sqrt(sum((x - y) ** 2 for x, y in zip(ref, actual)) / norm_sq),
            "max_abs": max(abs(x - y) for x, y in zip(ref, actual))}


def measure(ref, actual):
    result = errors(ref, actual)
    peak = max(ref)
    actual_peak = max(actual)
    terms = [math.exp(x - peak) for x in ref]
    normalize = sum(terms)
    kl = sum(p * (a - b) for p, a, b in zip(terms, ref, actual)) / normalize
    kl += actual_peak - peak + math.log(sum(math.exp(x - actual_peak) for x in actual) / normalize)
    return result | {"kl": max(0.0, kl)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle_ids", type=Path)
    parser.add_argument("oracle_logits", type=Path)
    parser.add_argument("rust_trace", type=Path)
    parser.add_argument("--media", action="store_true", help="Compare expanded image or video token IDs")
    parser.add_argument("--projection", type=Path, help="Also measure a single image against projected.f32")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.rust_trace.read_text().splitlines()]
    reference = {line.split()[0]: line.split()[1:] for line in args.oracle_ids.read_text().splitlines()}
    prompt, = [row["token_ids"] for row in records if row["name"] == "muse-glimmer.prompt_ids"]
    generated = [row["token_ids"][0] for row in records if row["name"] == "muse-glimmer.generated_id"]
    if args.media:
        prompt_ok = (prompt == list(map(int, reference["media_prompt"]))
                     and len(prompt) == int(reference["expanded"][0]))
    else:
        prompt_ok = prompt == list(map(int, reference["prompt"]))
    expected = list(map(int, reference["generated"]))
    steps = [row for row in records if row["name"] == "muse-glimmer.logits"]
    raw = read_f32(args.oracle_logits)
    if not expected or not steps or len(raw) != len(expected) * steps[0]["len"]:
        raise ValueError("oracle receipt has inconsistent logit shapes")
    metrics = []
    for i, row in enumerate(steps[:len(expected)]):
        if generated[:i] != expected[:i]:
            break
        width = row["len"]
        observed = read_f32(Path(row["binary_path"]))
        ref = raw[i * width:(i + 1) * width]
        metrics.append(measure(ref, observed))
    report = {"prompt_ok": prompt_ok, "generated": generated, "oracle": expected,
              "shared_history": metrics}
    if args.projection:
        image, = [r for r in records if r["name"] == "muse-glimmer.vision"]
        report["projection"] = errors(read_f32(args.projection), read_f32(Path(image["binary_path"])))
    print(json.dumps(report, indent=2))
    return 0 if (prompt_ok and generated == expected and len(metrics) == len(expected)
                 and all(m["relative_l2"] <= 0.02 and m["kl"] <= 0.01 for m in metrics)) else 1


if __name__ == "__main__":
    sys.exit(main())
