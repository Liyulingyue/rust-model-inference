"""Check full EdgeInstant logit traces for two KV storage formats or backends."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    inputs = []
    logits = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["name"] == "edgeinstant.input":
            inputs.append(event["token_ids"])
        elif event["name"] == "edgeinstant.logits":
            values = np.fromfile(event["binary_path"], dtype="<f4").astype(np.float64)
            if (not event["finite"] or event["shape"] != [values.size]
                    or event["len"] != values.size or not np.isfinite(values).all()):
                raise ValueError(f"{path}: invalid logits at step {event['step']}")
            logits.append((event["step"], values))
    if len(inputs) != 1 or not inputs[0] or not logits:
        raise ValueError(f"{path}: expected one input and at least one logit row")
    if [step for step, _ in logits] != list(range(len(logits))):
        raise ValueError(f"{path}: missing or repeated decoding steps")
    return inputs[0], logits


def compare(reference, actual, max_abs, max_relative_rmse):
    ref_input, ref_rows = load(reference)
    actual_input, actual_rows = load(actual)
    if ref_input != actual_input or len(ref_rows) != len(actual_rows):
        raise ValueError("input token IDs or number of decoding steps differ")
    metrics = []
    for (step, expected), (_, values) in zip(ref_rows, actual_rows):
        if expected.shape != values.shape or not expected.size:
            raise ValueError(f"step {step}: logit shapes differ")
        greedy = int(expected.argmax())
        if greedy != int(values.argmax()):
            raise ValueError(f"step {step}: greedy ID {values.argmax()} differs from {greedy}")
        difference = values - expected
        absolute = float(np.max(np.abs(difference)))
        relative = float(np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-12))
        if absolute > max_abs or relative > max_relative_rmse:
            raise ValueError(f"step {step}: max_abs={absolute}, relative_rmse={relative}")
        metrics.append(dict(step=step, greedy_id=greedy, max_abs=absolute, relative_rmse=relative))
    return dict(input_tokens=len(ref_input), steps=metrics,
                max_abs=max(row["max_abs"] for row in metrics),
                max_relative_rmse=max(row["relative_rmse"] for row in metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--max-abs", type=float, required=True)
    parser.add_argument("--max-relative-rmse", type=float, required=True)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v >= 0 for v in (args.max_abs, args.max_relative_rmse)):
        parser.error("tolerances must be finite and nonnegative")
    print(json.dumps(compare(args.reference, args.actual, args.max_abs,
                             args.max_relative_rmse), indent=2))


if __name__ == "__main__":
    main()
