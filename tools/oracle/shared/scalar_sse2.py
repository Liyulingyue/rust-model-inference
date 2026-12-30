#!/usr/bin/env python3
"""Switch ggml's SSE2 layer off (or back on) **in the source**.

Why this has to happen in the source
------------------------------------
`-U__SSE2__` on the command line does *not* take the SSE2 layer off: ggml's
own headers include `<emmintrin.h>`, and the Intel intrinsics headers define
`__SSE2__` themselves, so the `#elif defined(__SSE2__)` branches in
`ggml/src/ggml-cpu/vec.h` / `vec.cpp` still compile in (the preprocessed
translation unit proves it).

What those branches carry:

* the polynomial `exp` behind `ggml_v_silu` -- so a SwiGLU product is not
  libm's `expf` (measured on Nanbeige: 26.5% of the elements differ by
  1-4 ULP, 3.07e-7 relative);
* the vector-order reduction in `ggml_vec_cvar_f32` (the LayerNorm variance);
* the vector-order reduction in `ggml_vec_soft_max_f32` (the softmax
  denominator).

Their scalar fallbacks reduce in f64 sequentially, which is what this
repository's `RMI_SCALAR=1` build does -- so an x86-64 oracle that keeps the
SSE2 layer disagrees with the repository by about one ULP on every
normalized activation, and a bit-exact comparison cannot pass.

The switch is therefore a *source* switch: the guards become
`(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))` and the build defines
`GGML_RMI_NO_SSE2`. ARM is untouched -- the NEON branch is guarded
separately and `-U__ARM_NEON` takes it off on the command line.

Doing it in the source also keeps the vendored miniaudio buildable: miniaudio
picks its MP3 SIMD path by architecture rather than by macro, so the
command-line `-U__SSE2__` leaves the define set empty and its check failing
("MA_DR_MP3_ONLY_SIMD used, but SSE/NEON not enabled").

Usage
-----
    scalar_sse2.py LLAMA_DIR --disable   # switch the SSE2 layer off
    scalar_sse2.py LLAMA_DIR --enable    # switch it back on

Both directions are idempotent, so a builder can be re-run against the same
checkout without accumulating edits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

GUARDS = (
    "ggml/src/ggml-cpu/vec.h",
    "ggml/src/ggml-cpu/vec.cpp",
)

# The guarded form once the switch is in place. `GGML_RMI_NO_SSE2` is a
# *compile* definition, so the build has to pass `-DGGML_RMI_NO_SSE2`.
MARKED = "(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))"


def patch(root: Path, disable: bool) -> None:
    for rel in GUARDS:
        path = root / rel
        if not path.is_file():
            if disable:
                raise SystemExit(f"{rel}: not found under {root}")
            # Nothing to restore in a tree that does not have the file.
            continue
        text = path.read_text()
        if disable:
            if "GGML_RMI_NO_SSE2" in text:
                # Already switched off.
                continue
            if "defined(__SSE2__)" not in text:
                raise SystemExit(f"{rel}: no __SSE2__ guard to switch off")
            text = text.replace("defined(__SSE2__)", MARKED)
        else:
            if MARKED not in text:
                # Already switched on.
                continue
            text = text.replace(MARKED, "defined(__SSE2__)")
        path.write_text(text)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_dir", help="the llama.cpp / ggml checkout to patch")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--disable", action="store_true", help="switch the SSE2 layer off")
    group.add_argument("--enable", action="store_true", help="switch the SSE2 layer back on")
    args = parser.parse_args(argv)

    root = Path(args.llama_dir)
    if not root.is_dir():
        raise SystemExit(f"{root}: not a directory")
    patch(root, disable=args.disable)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
