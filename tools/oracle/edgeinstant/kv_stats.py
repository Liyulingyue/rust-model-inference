"""Report drift in the selected logits and JEV scores across matched KV runs."""
import argparse
import json
import math
from pathlib import Path

from tools.oracle.edgeinstant.check import FORMATS, KINDS


def load(root, model, compute, kv):
    path = root / f"edgeinstant-{model}-{compute}" / "results.json"
    rows = json.loads(path.read_text())
    if any(row.get("kv_cache", "f32") != kv for row in rows.values()):
        raise ValueError(f"unexpected KV precision in {path}")
    return rows


def compare(a, b):
    logits, probabilities = [], []
    for kind in KINDS:
        left, right = (r[f"cli-chat-{kind}"] for r in (a, b))
        if not left["ids"] or left["ids"] != right["ids"] or left["input"] != right["input"]:
            raise ValueError(f"unmatched prompt or generation for {kind}")
        for token, x, y in zip(left["ids"], left["scores"], right["scores"], strict=True):
            if x[0][0] != token or y[0][0] != token:
                raise ValueError(f"invalid greedy logit record for {kind}")
            logits.append(abs(x[1][0] - y[1][0]))
        p, q = (r[f"cli-jev-{kind}"]["output"] for r in (a, b))
        if p["choice"] != q["choice"]:
            raise ValueError(f"unmatched JEV choice for {kind}")
        probabilities.append(abs(p["probabilities"]["A"] - q["probabilities"]["A"]))
    if not all(map(math.isfinite, logits + probabilities)):
        raise ValueError("non-finite measurement")
    return max(logits), max(probabilities)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("f32", type=Path)
    p.add_argument("f16", type=Path)
    p.add_argument("--formats", choices=FORMATS, nargs="+", default=FORMATS)
    args = p.parse_args()
    for model in args.formats:
        cells = []
        for compute in ("cpu", "auto", "vulkan"):
            x = load(args.f32, model, compute, "f32")
            y = load(args.f16, model, compute, "f16")
            logit, probability = compare(x, y)
            cells.append(f"{logit:.5f} / {probability:.6f}")
        print("|", model, "|", " | ".join(cells), "|")


if __name__ == "__main__":
    main()
