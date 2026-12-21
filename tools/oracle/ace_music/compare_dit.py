"""Compare the engine's DiT hidden states with the reference's.

Both files are float32 rows in the same order: the reference's come from
`reference_dit.py` and the engine's from the `RMI_ACE_DIT_DUMP` environment
variable of the `ace_music::dit_tests` tests.

```sh
python tools/oracle/ace_music/compare_dit.py \
  --reference /tmp/prompt.bin --engine /tmp/engine_prompt.bin
```

The report carries the largest and the mean difference and the norm of the
reference's rows, so a difference can be read against the size of the values
it is a difference of.

The per-layer dumps are the same file with one block per layer state; pass
`--block` with the number of floats in a block to compare them block by
block and to see the first layer the two disagree at:

```sh
python tools/oracle/ace_music/compare_dit.py \
  --reference /tmp/main_layers.bin --engine /tmp/engine_main_layers.bin \
  --block 16384
```
"""

from __future__ import annotations

import argparse

import numpy as np


def read(path: str) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size == 0:
        raise SystemExit(f"{path} is empty")
    return values


def compare_blocks(reference: np.ndarray, engine: np.ndarray, block: int) -> None:
    """Compare two dumps block by block and report the first divergence."""
    if reference.size % block or engine.size % block:
        raise SystemExit(
            f"the dumps are not a whole number of {block}-float blocks:"
            f" {reference.size} and {engine.size}"
        )
    count = reference.size // block
    print(f"blocks: {count} of {block} floats")
    worst = 0.0
    worst_block = 0
    first_bad = None
    for index in range(count):
        left = reference[index * block : (index + 1) * block]
        right = engine[index * block : (index + 1) * block]
        difference = float(np.abs(left - right).max())
        if difference > worst:
            worst = difference
            worst_block = index
        if first_bad is None and difference > 0:
            first_bad = (index, difference)
    for index in range(count):
        left = reference[index * block : (index + 1) * block]
        right = engine[index * block : (index + 1) * block]
        difference = float(np.abs(left - right).max())
        print(f"block {index:3d}: largest difference {difference:.8f}")
    print(f"largest difference: {worst:.8f} (block {worst_block})")
    if first_bad is not None:
        print(f"the first block that differs is {first_bad[0]}, by {first_bad[1]:.8f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--block",
        type=int,
        help="the number of floats in one block, for the per-layer dumps",
    )
    args = parser.parse_args()

    reference = read(args.reference)
    engine = read(args.engine)
    if reference.shape != engine.shape:
        raise SystemExit(
            f"the two dumps have different shapes: {reference.shape} against {engine.shape}"
        )

    difference = np.abs(reference - engine)
    scale = np.maximum(np.abs(reference), 1e-6)
    print(f"values: {reference.size}")
    print(f"largest difference: {difference.max():.8f}")
    print(f"mean difference: {difference.mean():.8f}")
    print(f"largest relative difference: {(difference / scale).max():.8f}")
    print(f"reference norm: {np.linalg.norm(reference):.6f}")

    if args.block:
        compare_blocks(reference, engine, args.block)
    else:
        rows = (
            reference.reshape(-1, 1024)
            if reference.size % 1024 == 0
            else reference.reshape(1, -1)
        )
        for index, row in enumerate(rows):
            row_difference = np.abs(row - engine.reshape(rows.shape)[index])
            print(f"row {index}: largest difference {row_difference.max():.8f}")

    if difference.max() > args.tolerance:
        raise SystemExit(
            f"the engine's hidden states differ from the reference by {difference.max():.8f},"
            f" over the {args.tolerance} tolerance"
        )
    print("the engine's hidden states agree with the reference")


if __name__ == "__main__":
    main()
