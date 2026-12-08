"""Compare full Iris tensors and exact token IDs from the same inputs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

# These gates apply to distinct side-by-side implementations. Block storage
# loss and native BF16 activation rounding are measured separately.
GATES = {
    "float": (0.010, 0.9990, 0.012),
    "packed": (0.030, 0.9980, 0.025),
    "native-bf16": (0.100, 0.9950, 0.040),
}

# Checkpoints whose count follows from the rollout length. A run that lost a
# checkpoint must fail instead of comparing a shorter prefix, so these counts
# stay exact.
STRUCTURAL = {
    "iris.global_ids": lambda blocks: 1,
    "iris.first_frame": lambda blocks: 1,
    "iris.dit.layer.0": lambda blocks: 5 * blocks + 1,
    "iris.dit.layer.14": lambda blocks: 5 * blocks + 1,
    "iris.dit.layer.29": lambda blocks: 5 * blocks + 1,
    "iris.step.input": lambda blocks: 4 * blocks,
    "iris.step.flow": lambda blocks: 4 * blocks,
    "iris.block": lambda blocks: blocks,
    "iris.rgb": lambda blocks: 1 + 12 * blocks,
}

# Checkpoints whose count depends on how many control states a request uses.
# The reference records one per block while the runtime records one per state
# change, so the two sides only have to agree on the checkpoints they share.
STATEFUL = ("iris.local_ids", "iris.text", "iris.dit.text", "iris.action")

TRACKED = tuple(STRUCTURAL) + STATEFUL


def load(path):
    counts = Counter()
    rows = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record["name"]
        if name not in TRACKED:
            continue
        at = (name, counts[name])
        counts[name] += 1
        rows[at] = record
    return rows, counts


def rollout_blocks(counts, path):
    blocks = counts["iris.block"]
    if blocks == 0:
        raise ValueError(f"{path}: no iris.block checkpoint, the rollout did not run")
    return blocks


def check_counts(reference, actual, path):
    """Return the stateful checkpoints that only one side recorded."""
    skipped = {}
    for name in STATEFUL:
        expected, found = reference[name], actual[name]
        if expected == 0 or found == 0:
            raise ValueError(f"{path}: missing {name} checkpoint")
        if expected != found:
            skipped[name] = {"reference": expected, "actual": found}
    return skipped


def compare(reference_path, actual_path, gate):
    limit, cosine_limit, rgb_limit = GATES[gate]
    reference, reference_counts = load(reference_path)
    actual, actual_counts = load(actual_path)
    blocks = rollout_blocks(reference_counts, reference_path)
    if rollout_blocks(actual_counts, actual_path) != blocks:
        raise ValueError(
            f"{actual_path}: rollout length differs from the reference "
            f"({actual_counts['iris.block']} vs {blocks} blocks)"
        )
    for name, expected in STRUCTURAL.items():
        wanted = expected(blocks)
        if reference_counts[name] != wanted or actual_counts[name] != wanted:
            raise ValueError(
                f"incomplete checkpoint {name}: {reference_counts[name]}/{actual_counts[name]}, "
                f"expected {wanted} for {blocks} blocks"
            )
    skipped = check_counts(reference_counts, actual_counts, actual_path)

    results = []
    for key, expected in reference.items():
        if key not in actual:
            continue
        row = actual[key]
        result = dict(name=key[0], occurrence=key[1])
        if "token_ids" in expected:
            result["pass"] = row.get("token_ids") == expected["token_ids"]
            result["expected_ids"], result["actual_ids"] = expected["token_ids"], row.get("token_ids")
        else:
            if row["shape"] != expected["shape"]:
                raise ValueError(f"{key}: shape {row['shape']} vs {expected['shape']}")
            a, b = (np.fromfile(value["binary_path"], dtype="<f4").astype(np.float64)
                    for value in (row, expected))
            if a.size != b.size or a.size != np.prod(expected["shape"]):
                raise ValueError(f"{key}: bad payload length")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"{key}: non-finite tensor")
            diff = a - b
            norm_a, norm_b, norm_diff = (float(np.linalg.norm(t)) for t in (a, b, diff))
            rmse = norm_diff / np.sqrt(a.size)
            rel_rmse = norm_diff / max(1e-20, norm_b)
            cosine = float(a @ b) / (norm_a * norm_b) if norm_a and norm_b else float(not norm_diff)
            passed = rmse <= rgb_limit if key[0] == "iris.rgb" else rel_rmse <= limit
            result.update({"pass": bool(passed and cosine >= cosine_limit),
                           "max_abs": float(np.abs(diff).max()), "rmse": float(rmse),
                           "relative_rmse": rel_rmse, "cosine": cosine})
        results.append(result)
    return {"gate": gate, "blocks": blocks, "passed": sum(r["pass"] for r in results),
            "total": len(results), "skipped_stateful": skipped, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--gate", choices=tuple(GATES), default="float")
    args = parser.parse_args()
    report = compare(args.reference, args.actual, args.gate)
    print(json.dumps(report, indent=2))
    raise SystemExit(report["passed"] != report["total"])


if __name__ == "__main__":
    main()
