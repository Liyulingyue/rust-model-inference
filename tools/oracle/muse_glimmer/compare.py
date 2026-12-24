#!/usr/bin/env python3
"""Compare one greedy decoding receipt against the pinned llama.cpp oracle."""
import argparse
from array import array
from collections import Counter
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


def layer_errors(records, directory, media):
    """Measure matching checkpoints independently of the end-to-end verdict."""
    occurrences = Counter()
    metrics = {}
    for row in records:
        if not row["name"].startswith("muse-glimmer.") or "binary_path" not in row:
            continue
        name = row["name"].split(".", 1)[1]
        # mtmd and the runtime split mixed text/media prefill at different boundaries.
        if media and name not in {"after_posemb", "layer_out", "encoder_out", "vision"}:
            continue
        if name == "vision":
            name = "projected"
        if row.get("layer") is not None:
            name += f"-{row['layer']}"
        count = occurrences[name]
        occurrences[name] += 1
        key = f"{name}.{count}" if count else name
        source = directory / f"{key}.f32"
        if not source.is_file():
            continue
        ref = read_f32(source)
        actual = read_f32(Path(row["binary_path"]))
        # llama.cpp selects the requested logits row before the final residual.
        if name.startswith("l_out-") and len(ref) == row["shape"][-1]:
            actual = actual[-len(ref):]
        metrics[key] = errors(ref, actual)
    if not metrics:
        raise ValueError("no layer checkpoints in common")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle_ids", type=Path)
    parser.add_argument("oracle_logits", type=Path)
    parser.add_argument("rust_trace", type=Path)
    parser.add_argument("--media", action="store_true", help="Compare expanded image or video token IDs")
    parser.add_argument("--projection", type=Path, nargs="+", help="Projected tensors in image or video frame-pair order")
    parser.add_argument("--layers", type=Path, help="Directory of matching oracle checkpoints")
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
    if (not expected or not steps or len(steps) != len(generated)
            or len(raw) != len(expected) * steps[0]["len"]
            or any(row["len"] != steps[0]["len"] for row in steps)):
        raise ValueError("oracle receipt has inconsistent logit shapes")
    metrics = []
    divergence = None
    for i, row in enumerate(steps[:len(expected)]):
        width = row["len"]
        observed = read_f32(Path(row["binary_path"]))
        ref = raw[i * width:(i + 1) * width]
        metrics.append(measure(ref, observed))
        if generated[i] != expected[i]:
            oracle_id, rust_id = expected[i], generated[i]
            if not (0 <= oracle_id < width and 0 <= rust_id < width):
                raise ValueError("generated ID outside vocabulary")
            divergence = {
                "step": i + 1, "oracle_id": oracle_id, "rust_id": rust_id,
                "oracle_margin": ref[oracle_id] - ref[rust_id],
                "rust_margin": observed[rust_id] - observed[oracle_id],
            }
            break
    report = {"prompt_ok": prompt_ok, "generated": generated, "oracle": expected,
              "shared_history": metrics}
    if divergence:
        report["first_divergence"] = divergence
    if args.layers:
        report["layers"] = layer_errors(records, args.layers, args.media)
    if args.projection:
        images = [r for r in records if r["name"] == "muse-glimmer.vision"]
        if len(images) != len(args.projection):
            raise ValueError("expected one projection file per image or video frame pair")
        projections = [errors(read_f32(path), read_f32(Path(row["binary_path"])))
                       for path, row in zip(args.projection, images)]
        if len(projections) == 1:
            report["projection"] = projections[0]
        else:
            report["projections"] = projections
    print(json.dumps(report, indent=2))
    return 0 if (prompt_ok and generated == expected and len(metrics) == len(expected)
                 and all(m["relative_l2"] <= 0.02 and m["kl"] <= 0.01 for m in metrics)) else 1


if __name__ == "__main__":
    sys.exit(main())
