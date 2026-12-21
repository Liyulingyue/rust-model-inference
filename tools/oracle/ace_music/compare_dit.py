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
"""

from __future__ import annotations

import argparse

import numpy as np


def read(path: str) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size == 0:
        raise SystemExit(f"{path} is empty")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    reference = read(args.reference)
    engine = read(args.engine)
    if reference.shape != engine.shape:
        raise SystemExit(
            f"the two dumps have different shapes: {reference.shape} against {engine.shape}"
        )

    difference = np.abs(reference - engine)
    scale = np.maximum(np.abs(reference), 1e-6)
    rows = reference.reshape(-1, 1024) if reference.size % 1024 == 0 else reference.reshape(1, -1)
    print(f"values: {reference.size}")
    print(f"largest difference: {difference.max():.8f}")
    print(f"mean difference: {difference.mean():.8f}")
    print(f"largest relative difference: {(difference / scale).max():.8f}")
    print(f"reference norm: {np.linalg.norm(reference):.6f}")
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
