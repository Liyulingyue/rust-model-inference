"""Compare all official Loop visit states/logits, with floating-point error gates."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.oracle.shared.q8_0_activation import q8_0_reciprocal_recipe


def activation_recipe_mismatch(oracle: Path):
    """Report a fixture whose activation QDQ does not match this host.

    The reference's block QDQ is platform dependent and the two variants differ
    by one F32 ULP, so a fixture generated on another host describes a
    different trajectory: the visits stay bit identical for a while and then
    diverge on their own. Comparing across hosts is still useful, but it must
    not be read as a numerical verdict.
    """
    provenance = oracle / "precision-reference.json"
    if not provenance.exists():
        return None
    recorded = json.loads(provenance.read_text(encoding="utf-8")).get("activation_recipe")
    if not recorded:
        return None
    local = q8_0_reciprocal_recipe()
    if recorded.get("reciprocal") == local["reciprocal"]:
        return None
    return {"fixture": recorded, "host": local}


def metrics(actual, expected, *, lossy=False):
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"nonfinite or mismatched tensors: {a.shape} vs {b.shape}")
    delta = a - b
    rmse = float(np.sqrt(np.mean(delta * delta)))
    rms = float(np.sqrt(np.mean(b * b)))
    max_abs = float(np.max(np.abs(delta)))
    scale = float(np.max(np.abs(b)))
    denom = float(np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()))
    cosine = (
        float(np.dot(a.ravel(), b.ravel()) / denom)
        if denom
        else float(np.array_equal(a, b))
    )
    max_gate, rms_gate = ((0.1 + 0.05 * scale, 0.02 + 0.02 * rms) if lossy
                          else (1e-3 + 1e-4 * scale, 1e-5 + 1e-4 * rms))
    return {
        "max_abs": max_abs,
        "rmse": rmse,
        "relative_rmse": rmse / max(rms, 1e-12),
        "cosine": cosine,
        "pass": max_abs <= max_gate and rmse <= rms_gate and (not lossy or cosine >= 0.995),
    }


def token_topk(actual, expected, k=5):
    """How the reference's choice ranks in the native run's own ordering.

    A block quantized path amplifies a 1e-07 implementation difference into a
    whole LSB, and a near tie can flip the argmax. The exact token sequence is
    then a coin flip rather than a verdict, so the rank of the reference's
    argmax in the native ordering is the number that says how far apart the
    two runs really are.
    """
    actual = np.asarray(actual, dtype=np.float64)
    expected_index = int(np.argmax(expected))
    order = np.argsort(-actual, kind="stable")
    rank = int(np.where(order == expected_index)[0][0])
    top = np.sort(actual)[-2:]
    return {
        "top1": rank == 0,
        "rank": rank,
        "in_topk": rank < k,
        "margin": float(top[1] - top[0]),
    }


def compare(oracle, native, *, lossy=False):
    fixtures = json.loads((oracle / "fixtures.json").read_text(encoding="utf-8"))
    results = json.loads((native / "results.json").read_text(encoding="utf-8"))
    summary = {"tokenizer_exact": True, "generated_exact": True, "checks": []}
    topk = []
    mismatch = activation_recipe_mismatch(oracle)
    if mismatch:
        summary["activation_recipe_mismatch"] = mismatch
    for case, fixture in enumerate(fixtures):
        records = [
            json.loads(line)
            for line in (native / f"case{case}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        groups = defaultdict(list)
        logits_at_row = {}
        seen_rows = 0
        final_visit = f"loop.visit.{len(fixture['steps'][0]['visits']) - 1}"
        for record in records:
            groups[record["name"]].append(record)
            if record["name"] == final_visit:
                seen_rows += record["shape"][0]
            elif record["name"] == "loop.logits":
                logits_at_row[seen_rows] = record
        total_rows = sum(info["rows"] for info in fixture["steps"])
        visits = len(fixture["steps"][0]["visits"])
        if any(len(groups[f"loop.visit.{v}"]) != total_rows for v in range(visits)):
            raise ValueError(f"case{case}: checkpoint count mismatch")
        generated = results[case]["generated"]
        summary["generated_exact"] &= generated == fixture["generated"]
        offset = 0
        for step, info in enumerate(fixture["steps"]):
            same_input_prefix = generated[:step] == fixture["generated"][:step]
            rows = info["rows"]
            for visit, shape in enumerate(info["visits"]):
                name = f"loop.visit.{visit}"
                chosen = groups[name][offset : offset + rows]
                if len(chosen) != rows:
                    raise ValueError(f"missing checkpoint {case}/{step}/{name}")
                if any(record["shape"] != [1, shape[1]] for record in chosen):
                    raise ValueError(f"wrong checkpoint shape {case}/{step}/{name}")
                actual = np.concatenate(
                    [
                        np.fromfile(record["binary_path"], dtype="<f4")
                        for record in chosen
                    ]
                ).reshape(shape)
                expected = np.load(oracle / f"case{case}.step{step}.visit{visit}.npy")
                summary["checks"].append(
                    {
                        "case": case,
                        "step": step,
                        "name": name,
                        "same_input_prefix": same_input_prefix,
                        **metrics(actual, expected, lossy=lossy),
                    }
                )
            record = logits_at_row.get(offset + rows)
            if record is None:
                raise ValueError(f"missing final-position logits {case}/{step}")
            actual = np.fromfile(record["binary_path"], dtype="<f4")
            expected = np.load(oracle / f"case{case}.step{step}.logits.npy")
            topk.append(
                {
                    "case": case,
                    "step": step,
                    "same_input_prefix": same_input_prefix,
                    **token_topk(actual, expected),
                }
            )
            summary["checks"].append(
                {
                    "case": case,
                    "step": step,
                    "name": "loop.logits",
                    "same_input_prefix": same_input_prefix,
                    **metrics(actual, expected, lossy=lossy),
                }
            )
            offset += rows
        if "image" in fixture:
            expected = np.load(oracle / "vision.npy")
            actual = np.fromfile(native / "vision.f32", dtype="<f4").reshape(
                expected.shape
            )
            summary["checks"].append(
                {
                    "case": case,
                    "step": 0,
                    "name": "vision.output",
                    "same_input_prefix": True,
                    **metrics(actual, expected),
                }
            )
    comparable = [row for row in summary["checks"] if row["same_input_prefix"]]
    summary["same_input_prefix_checkpoints"] = len(comparable)
    summary["same_input_prefix_failed"] = sum(not row["pass"] for row in comparable)
    ranked = [row for row in topk if row["same_input_prefix"]]
    summary["token_topk"] = {
        "k": 5,
        "steps": len(ranked),
        "top1_matches": sum(row["top1"] for row in ranked),
        "topk_hits": sum(row["in_topk"] for row in ranked),
        "worst_rank": max((row["rank"] for row in ranked), default=0),
        "smallest_margin": min((row["margin"] for row in ranked), default=0.0),
    }
    # A quantized format can flip an argmax on a near tie, and the reference is
    # an F32 forward, so the exact sequence is not the verdict: what the lossy
    # gate asks is that the reference's choice is still in the native run's top
    # k. The strict gate keeps the exact sequence.
    summary["tokens_pass"] = summary["generated_exact"] or (
        lossy and bool(ranked) and all(row["in_topk"] for row in ranked)
    )
    summary["pass"] = summary["tokens_pass"] and all(
        row["pass"] for row in summary["checks"]
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lossy", action="store_true", help="Use the predeclared quantized-activation error gates")
    args = parser.parse_args()
    summary = compare(args.oracle, args.native, lossy=args.lossy)
    args.output.write_text(json.dumps(summary, indent=2))
    failed = [r for r in summary["checks"] if not r["pass"]]
    print(
        json.dumps(
            {
                "pass": summary["pass"],
                "generated_exact": summary["generated_exact"],
                "tokens_pass": summary["tokens_pass"],
                "token_topk": summary["token_topk"],
                "checkpoints": len(summary["checks"]),
                "same_input_prefix_checkpoints": summary["same_input_prefix_checkpoints"],
                "same_input_prefix_failed": summary["same_input_prefix_failed"],
                "failed": len(failed),
                "first_failure": next(iter(failed), None),
                "worst": max(summary["checks"], key=lambda r: r["relative_rmse"]),
                "activation_recipe_mismatch": summary.get("activation_recipe_mismatch"),
            },
            indent=2,
        )
    )
    raise SystemExit(0 if summary["pass"] else 1)
