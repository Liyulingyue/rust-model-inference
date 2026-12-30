"""Compare the engine's captured hidden states with the reference's.

    python tools/oracle/ace_music/compare_capture.py \
        --reference /tmp/taps_ref.bin --engine /tmp/taps_engine.bin

The DSpark draft reads the target's hidden state at a few logical visits of
the loop.  The reference captures the same states at the same logical
layers (``reference_lm.py --dump-taps``), and the engine captures them at
the top of the visit (``RMI_ACE_TAPS_DUMP``).

Both files hold float32 rows in the same order: every step, every tap.  The
numbers are printed per row, so a difference that only shows up at one tap
cannot hide behind the mean.
"""

import argparse
from pathlib import Path

import numpy as np

#: The upstream's taps for depth 2.
TAPS = (1, 6, 23, 26, 29)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    options = parser.parse_args()

    reference = np.fromfile(options.reference, dtype="<f4")
    engine = np.fromfile(options.engine, dtype="<f4")
    if reference.shape != engine.shape:
        raise SystemExit(
            f"the two dumps have different shapes: {reference.shape} vs {engine.shape}"
        )
    rows = reference.reshape(-1, options.hidden)
    other = engine.reshape(-1, options.hidden)

    print(f"rows: {rows.shape[0]} ({options.steps} steps x {len(TAPS)} taps)")
    worst = 0.0
    worst_relative = 0.0
    for index, (left, right) in enumerate(zip(rows, other)):
        difference = np.abs(left - right)
        scale = float(np.abs(left).max())
        relative = float(difference.max()) / max(scale, 1e-12)
        step, tap = divmod(index, len(TAPS))
        print(
            f"step {step} tap {TAPS[tap]:>2}: max {float(difference.max()):.3e} "
            f"mean {float(difference.mean()):.3e} relative {relative:.3e}"
        )
        worst = max(worst, float(difference.max()))
        worst_relative = max(worst_relative, relative)

    print(f"worst absolute: {worst:.3e}")
    print(f"worst relative: {worst_relative:.3e}")
    if worst > options.tolerance:
        raise SystemExit(
            f"the capture differs by {worst:.3e}, above the tolerance {options.tolerance:.3e}"
        )
    print("the capture matches the reference")


if __name__ == "__main__":
    main()
