#!/usr/bin/env python3
"""Reconcile the oracle builders against the one place that builds a scalar oracle.

A "scalar oracle" is a llama.cpp / ggml build whose vector layers are all
off, so that it can be compared with this repository's `RMI_SCALAR=1` build
check by check. Getting there on x86-64 is not one flag:

* `GGML_NATIVE=OFF` only drops `-march=native`; ggml's own defaults still
  compile the AVX / AVX2 / FMA / F16C branches, and with
  `GGML_CPU_ALL_VARIANTS` on it also builds a runtime-selected AVX2 copy of
  every kernel;
* SSE2 is x86-64 baseline and **no command-line flag turns it off**: ggml's
  own headers include `<immintrin.h>`, and that header defines `__SSE2__`
  itself, so `-U__SSE2__` on the command line is undone and the
  `#elif defined(__SSE2__)` branches in `vec.h` / `vec.cpp` still compile in.
  Under SSE2, `ggml_vec_cvar_f32` reduces the LayerNorm variance in f32 with
  a vector order and `ggml_vec_soft_max_f32` reduces the softmax denominator
  the same way, while their scalar fallbacks reduce in f64 -- so an SSE2
  oracle disagrees with the repository by about one ULP on every normalized
  activation, and a bit-exact comparison cannot pass.

The SSE2 layer therefore has to be switched off **in the source**
(`GGML_RMI_NO_SSE2`), and that switch plus the flag set that goes with it
live in `tools/oracle/shared/scalar_oracle.sh` -- one place, so the builders
cannot drift apart.

This script is the check:

1. every oracle builder that builds ggml either uses that shared helper, or
   is listed in `EXCEPTIONS` below with the reason it still builds an SSE2
   oracle on x86-64. A new builder cannot join that list silently;
2. no exception entry points at a file that is gone (the list cannot rot);
3. no builder outside `tools/oracle/shared/` carries its own copy of the
   source switch -- the inline patch is what let five builders drift apart
   in the first place.

The census rules live here, in the script, rather than in a hand-written
`grep` line: a `grep` command and the rule it stands for drift apart the
moment either one changes.

Usage:
    scripts/oracle_scalar_audit.py            # print the census
    scripts/oracle_scalar_audit.py --check    # fail if a builder drifts
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ORACLE = ROOT / "tools" / "oracle"
SHARED = "tools/oracle/shared/scalar_oracle.sh"
PATCHER = "tools/oracle/shared/scalar_sse2.py"

# The one place that knows how to build a scalar oracle.
HELPER = "shared/scalar_oracle.sh"

# The builders that still build an SSE2 oracle on x86-64, with the reason.
#
# The list is frozen on purpose: adding an entry means admitting that the
# builder's recorded numbers were taken against an SSE2 oracle, and the
# reason has to say what that means for them. The right fix is to move the
# builder onto the shared helper, not to extend this list.
EXCEPTIONS: dict[str, str] = {
    "tools/oracle/dory/build_oracle.sh": (
        "its only build is the scalar-ish one; the recorded comparison is a "
        "relative-L2 bound (1%), which an SSE2 oracle stays inside -- but the "
        "build is not a scalar oracle, so a bit-exact claim against it would "
        "be wrong"
    ),
    "tools/oracle/ernie_image/build_oracle.sh": (
        "builds stable-diffusion.cpp's ggml *submodule*; the source switch has "
        "to be applied to the submodule's tree, which is not wired up yet -- "
        "recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/z_image/build_stable_diffusion_oracle.sh": (
        "builds stable-diffusion.cpp's ggml *submodule*; the source switch has "
        "to be applied to the submodule's tree, which is not wired up yet -- "
        "recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/gemma4/build_oracle.sh": (
        "the recorded comparison is bit-exact, but it was recorded on aarch64 "
        "(no SSE2 layer there); on x86-64 this build is an SSE2 oracle, so "
        "the record cannot be reproduced bit-for-bit here"
    ),
    "tools/oracle/gemma4/build_audio_oracle.sh": (
        "same as the text oracle: recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/holo4/27b/build_oracles.sh": (
        "the 27B variant's build; the recorded comparison is tolerance-based "
        "and was recorded on aarch64"
    ),
    "tools/oracle/iq_types/build.sh": (
        "the quantized-type comparison is a relative-L2 bound; recorded on "
        "aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/lfm2moe/build_lfm2moe_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/longcat/build.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/mellum/build_mellum_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/minicpm5_moe/build_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/minicpmv/build_minicpmv_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/nemotron3_nano/build_oracle.sh": (
        "the comparison is a relative-L2 bound, not a bit-exact one (the "
        "script says so); recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/ovisocr3/build_oracles.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/qwen3_tts/build_qwen3_tts_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh": (
        "recorded on aarch64; on x86-64 this build is an SSE2 oracle"
    ),
    "tools/oracle/qwen_image_2_1/build_oracle.sh": (
        "builds stable-diffusion.cpp's ggml; the recorded comparison claims "
        "scalar bitwise parity, but on x86-64 the build keeps the SSE2 layer, "
        "so that claim only holds for the aarch64 recording"
    ),
}

# A builder is a shell script under tools/oracle/ that configures a ggml
# build. The name pattern keeps the oracle's *harness* scripts (which only
# run a prebuilt binary) out of the census.
BUILD_NAME = "build*.sh"

# The markers that say "this script builds ggml".
GGML_MARKERS = ("cmake -S", "llama.cpp", "ggml")


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def builders() -> list[str]:
    """Every oracle builder that configures a ggml build."""
    found = []
    for path in sorted(ORACLE.rglob(BUILD_NAME)):
        if not path.is_file():
            continue
        text = read(path)
        if not any(marker in text for marker in GGML_MARKERS):
            continue
        found.append(path.relative_to(ROOT).as_posix())
    return found


def uses_helper(text: str) -> bool:
    """True if the script calls the shared helper.

    The path has to be followed by a quote or a space, so that renaming the
    file (`scalar_oracle.sh.disabled`) does not count as calling it.
    """
    return re.search(r"scalar_oracle\.sh[\"'\s]", text) is not None


def has_inline_switch(text: str) -> bool:
    """True if the script carries its own copy of the source switch.

    The marker is the *rewritten guard* itself: a script that only mentions
    `GGML_RMI_NO_SSE2` in a comment is not carrying a second copy.
    """
    return '(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))' in text


def main(argv: list[str]) -> int:
    # `argv` is already the arguments after the program name.
    check = "--check" in argv
    problems: list[str] = []

    for required in (SHARED, PATCHER):
        if not (ROOT / required).is_file():
            problems.append(f"missing {required}")

    census: list[tuple[str, str]] = []
    for rel in builders():
        text = read(ROOT / rel)
        if uses_helper(text):
            state = "scalar (shared helper)"
        else:
            state = "SSE2 on x86-64"
            if rel not in EXCEPTIONS:
                problems.append(
                    f"{rel}: builds ggml without {HELPER}; add it to EXCEPTIONS "
                    "with the reason, or move it onto the shared helper"
                )
        if has_inline_switch(text) and "tools/oracle/shared/" not in rel:
            problems.append(
                f"{rel}: carries its own copy of the SSE2 source switch; the "
                f"switch belongs in {HELPER}"
            )
        census.append((rel, state))

    for rel in EXCEPTIONS:
        if not (ROOT / rel).is_file():
            problems.append(f"EXCEPTIONS lists {rel}, which no longer exists")
        elif uses_helper(read(ROOT / rel)):
            problems.append(
                f"EXCEPTIONS lists {rel}, but that builder now uses the shared "
                "helper -- remove the stale entry"
            )

    if check:
        if problems:
            for problem in problems:
                print(f"oracle_scalar_audit: {problem}", file=sys.stderr)
            return 1
        print(
            f"oracle_scalar_audit: {len(census)} oracle builders, "
            f"{sum(1 for _, state in census if state.startswith('scalar'))} "
            f"on the shared scalar helper, "
            f"{sum(1 for _, state in census if state.startswith('SSE2'))} "
            "still building an SSE2 oracle on x86-64"
        )
        return 0

    print(f"{len(census)} oracle builders that configure a ggml build:\n")
    for rel, state in census:
        print(f"  {rel}\n      {state}")
    print()
    for rel, reason in sorted(EXCEPTIONS.items()):
        print(f"  exception: {rel}\n      {reason}")
    if problems:
        print("\nproblems:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
