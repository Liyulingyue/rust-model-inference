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
REQUIRED = {
    "iris.global_ids": 1, "iris.local_ids": 2, "iris.first_frame": 1,
    "iris.text": 2, "iris.dit.text": 2, "iris.action": 2,
    "iris.dit.layer.0": 11, "iris.dit.layer.14": 11, "iris.dit.layer.29": 11,
    "iris.step.input": 8, "iris.step.flow": 8, "iris.block": 2, "iris.rgb": 25,
}


def load(path):
    counts = Counter()
    rows = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record["name"]
        if name not in REQUIRED:
            continue
        at = (name, counts[name])
        counts[name] += 1
        rows[at] = record
    if counts != REQUIRED:
        raise ValueError(f"{path}: incomplete or extra checkpoints: {dict(counts)}")
    return rows


def compare(reference, actual, gate):
    limit, cosine_limit, rgb_limit = GATES[gate]
    reference, actual = load(reference), load(actual)
    results = []
    for key, expected in reference.items():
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
    return {"gate": gate, "passed": sum(r["pass"] for r in results),
            "total": len(results), "results": results}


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
