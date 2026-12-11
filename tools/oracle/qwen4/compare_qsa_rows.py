#!/usr/bin/env python3
"""Compare two parity traces that carry the Qwen4 sparse attention rows.

`qwen4.qsa_sparse_rows` holds the KV rows the indexer picked for every
token. The indexer picks them by score, so two rows with nearly the same
score can swap places when the numbers move in the last bits -- and the
attention then reads a different part of the cache.

The comparison is on `(layer, step)`, the same key the rest of the trace
uses.
"""
import json
import sys
from pathlib import Path

NAME = "qwen4.qsa_sparse_rows"


def load(trace):
    out = {}
    for line in Path(trace).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("name") != NAME:
            continue
        out[(record.get("layer"), record.get("step"))] = record
    return out


def main():
    reference = load(sys.argv[1])
    candidate = load(sys.argv[2])
    if not reference or not candidate:
        print("FAIL: one of the traces has no sparse rows")
        return 1
    same = 0
    different = 0
    first = None
    for key in sorted(reference, key=lambda k: (k[0] if k[0] is not None else 0, k[1] or 0)):
        left = reference[key]["usize_values"]
        right = candidate.get(key, {}).get("usize_values")
        if right is None:
            continue
        if left == right:
            same += 1
        else:
            different += 1
            if first is None:
                first = (key, left, right)
    print(f"rows equal: {same}, different: {different}")
    if first:
        key, left, right = first
        print(f"first difference at layer {key[0]} step {key[1]}")
        print(f"  host:   {left[:24]}")
        print(f"  device: {right[:24]}")
        print(f"  host rows {len(left)}, device rows {len(right)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
