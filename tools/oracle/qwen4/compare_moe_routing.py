#!/usr/bin/env python3
"""Compare the host routing and the device routing of a Qwen4 layer.

The routed experts are the one part of Qwen4 the device owns end to end: the
router runs on the device, the selection never reaches the host, and the
projections read the experts the router picked. That makes the routing the
first thing to compare, because a difference there is not a rounding
difference in the output -- it is a different set of experts, and it changes
the text of the whole generation.

The two runs are joined on `(name, layer, step)`, which is the same key the
parity trace writes on both sides:

| name | what it holds |
|---|---|
| `ffn_moe_input` | the activation the experts read |
| `ffn_moe_logits` | the router's output, one per expert |
| `ffn_moe_probs` | the softmax of the logits |
| `ffn_moe_topk` | the selected expert IDs, in selection order |
| `ffn_moe_weights_norm` | the selected weights, normalized over the selection |
| `ffn_moe_weights_scaled` | the same, scaled by the router's scale |
| `ffn_moe_out` | the routed output of the layer |

Usage:
    compare_moe_routing.py --reference cpu.jsonl --candidate device.jsonl
"""
import argparse
import array
import json
import math
import sys
from pathlib import Path

NAMES = [
    "ffn_moe_input",
    "ffn_moe_logits",
    "ffn_moe_probs",
    "ffn_moe_topk",
    "ffn_moe_weights_norm",
    "ffn_moe_weights_scaled",
    "ffn_moe_out",
]
# The routing decisions, in the order they decide the experts.
DECISIONS = ["ffn_moe_logits", "ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights_norm"]


def load(trace):
    records = {}
    path = Path(trace)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key = (record["name"], record.get("layer"), record.get("step"))
        records.setdefault(key, []).append(record)
    return records


def values(record):
    data = array.array("f")
    data.frombytes(Path(record["binary_path"]).read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    return data


def metrics(reference, candidate):
    if len(reference) != len(candidate):
        return None
    max_abs = 0.0
    error = 0.0
    energy = 0.0
    for a, b in zip(reference, candidate):
        max_abs = max(max_abs, abs(a - b))
        error += (a - b) ** 2
        energy += a * a
    rel = math.sqrt(error / energy) if energy else (0.0 if not error else math.inf)
    return max_abs, rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="the host run's trace")
    parser.add_argument("--candidate", type=Path, required=True, help="the device run's trace")
    parser.add_argument("--layer", type=int, default=None, help="only this layer")
    parser.add_argument("--json", type=Path, default=None, help="write the per-layer table here")
    args = parser.parse_args()

    reference = load(args.reference)
    candidate = load(args.candidate)
    if not reference or not candidate:
        raise SystemExit("FAIL: one of the traces is empty")

    worst = {name: (0.0, 0.0) for name in NAMES}
    topk_diff = []
    layers = sorted({key[1] for key in reference if key[1] is not None})
    table = []
    for layer in layers:
        if args.layer is not None and layer != args.layer:
            continue
        entry = {"layer": layer}
        for name in NAMES:
            key = (name, layer, None)
            steps = sorted(
                {k[2] for k in reference if k[0] == name and k[1] == layer and k[2] is not None}
            )
            layer_max = 0.0
            layer_rel = 0.0
            for step in steps:
                left = reference.get((name, layer, step))
                right = candidate.get((name, layer, step))
                if not left or not right:
                    continue
                result = metrics(values(left[0]), values(right[0]))
                if result is None:
                    continue
                layer_max = max(layer_max, result[0])
                layer_rel = max(layer_rel, result[1])
            entry[name] = {"max_abs": layer_max, "rel_rmse": layer_rel}
            if name in worst:
                worst[name] = (
                    max(worst[name][0], layer_max),
                    max(worst[name][1], layer_rel),
                )
        # The decisions, per step: the same experts, or not.
        steps = sorted(
            {k[2] for k in reference if k[0] == "ffn_moe_topk" and k[1] == layer and k[2] is not None}
        )
        entry["steps"] = []
        for step in steps:
            left = reference.get(("ffn_moe_topk", layer, step))
            right = candidate.get(("ffn_moe_topk", layer, step))
            if not left or not right:
                continue
            ids_left = [int(v) for v in values(left[0])]
            ids_right = [int(v) for v in values(right[0])]
            same = ids_left == ids_right
            overlap = len(set(ids_left) & set(ids_right))
            entry["steps"].append(
                {"step": step, "same": same, "overlap": overlap, "ids": ids_left, "device": ids_right}
            )
            if not same:
                topk_diff.append((layer, step, overlap, ids_left, ids_right))
        table.append(entry)

    print(f"layers compared: {len(table)}")
    print("worst over the whole run:")
    for name in NAMES:
        max_abs, rel = worst[name]
        print(f"  {name:24s} max_abs={max_abs:.6g} rel_rmse={rel:.6g}")
    total = sum(len(entry["steps"]) for entry in table)
    same = sum(1 for entry in table for step in entry["steps"] if step["same"])
    print(f"top-k: {same}/{total} steps agree")
    # The first disagreement matters most: everything after it is a
    # different generation, so the numbers below it are not comparable.
    first = None
    for entry in table:
        for step in entry["steps"]:
            if not step["same"]:
                first = (entry["layer"], step)
                break
        if first:
            break
    if first:
        layer, step = first
        print(f"first top-k disagreement: layer {layer} step {step['step']} (overlap {step['overlap']}/8)")
        print(f"    host:   {step['ids']}")
        print(f"    device: {step['device']}")
        entry = next((e for e in table if e["layer"] == layer), None)
        if entry:
            print(f"    layer {layer} logits: {entry['ffn_moe_logits']}")
            print(f"    layer {layer} probs:  {entry['ffn_moe_probs']}")
    else:
        print("the top-k agrees everywhere")
    if topk_diff:
        print(f"top-k disagreements: {len(topk_diff)}")
        for layer, step, overlap, left, right in topk_diff[:10]:
            print(f"  layer {layer} step {step}: overlap {overlap}/8")
            print(f"    host:   {left}")
            print(f"    device: {right}")
    if args.json:
        args.json.write_text(
            json.dumps(table, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys_exit = __import__("sys").exit
    sys_exit(main())
