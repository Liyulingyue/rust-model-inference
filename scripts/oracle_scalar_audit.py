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
   in the first place;
4. a builder that uses the helper takes the helper's flags with
   `printf '%s\\n'` -- `printf '\\n'` prints a literal backslash-n, so the
   flags come out empty and the "scalar" build silently keeps the SSE2 layer;
5. a builder that uses the helper takes the helper's **third** line (the ggml
   ISA knobs) -- without it the scalar build keeps ggml's AVX2 backends and
   is an AVX2 oracle wearing a scalar label.

Rules 4 and 5 exist because both failures are *silent*: the binary is built,
looks normal, and is not a scalar oracle. The only way to catch them is to
count the SIMD intrinsics in the preprocessed translation unit, which is why
the builders are checked by measurement rather than by inspection.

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
    "tools/oracle/ernie_image/build_oracle.sh": (
        "builds stable-diffusion.cpp's ggml *submodule*; the source switch has "
        "to be applied to the submodule's tree, which is not wired up yet -- "
        "recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/iq_types/build.sh": (
        "deliberately built for the host's own ISA (the comparison is against "
        "the same-ISA kernel); recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/lfm2moe/build_lfm2moe_oracle.sh": (
        "its flags are the MSVC spelling (`/fp:precise`), so the shared "
        "helper's GCC-style flags do not fit it; recorded on aarch64, an SSE2 "
        "oracle on x86-64"
    ),
    "tools/oracle/longcat/build.sh": (
        "builds stable-diffusion.cpp's ggml *submodule*; the source switch has "
        "to be applied to the submodule's tree, which is not wired up yet -- "
        "recorded on aarch64, an SSE2 oracle on x86-64"
    ),
    "tools/oracle/qwen_image_2_1/build_oracle.sh": (
        "builds stable-diffusion.cpp's ggml; the recorded comparison claims "
        "scalar bitwise parity, but on x86-64 the build keeps the SSE2 layer, "
        "so that claim only holds for the aarch64 recording"
    ),
    "tools/oracle/z_image/build_stable_diffusion_oracle.sh": (
        "builds stable-diffusion.cpp's ggml *submodule*; the source switch has "
        "to be applied to the submodule's tree, which is not wired up yet -- "
        "recorded on aarch64, an SSE2 oracle on x86-64"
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
        # `printf '\n' "$scalar_flags"` prints a *literal* backslash-n, so the
        # flags come out empty and the scalar build silently keeps the SSE2
        # layer. It is the one way to use the helper and still get an SSE2
        # oracle, and it fails silently -- so it is checked here.
        if "printf '\\n'" in text:
            problems.append(
                f"{rel}: extracts the helper's flags with `printf '\\n'`; that "
                "prints a literal backslash-n and the flags come out empty -- "
                "use `printf '%s\\n'`"
            )
        # The helper prints the ggml ISA knobs on its third line. A builder that
        # takes only the first two lines gets the source switch and the
        # auto-vectorizer flags, but ggml's *vector backends* stay on: the
        # build then compiles the `#if defined(__AVX2__)` branches and is an
        # AVX2 oracle wearing a scalar label. It fails silently -- the binary
        # looks fine -- so it is checked here.
        if uses_helper(text) and "sed -n 3p" not in text:
            problems.append(
                f"{rel}: uses the shared helper but does not take its ISA line "
                f"(`sed -n 3p`); without it the scalar build keeps ggml's AVX2 "
                f"backends and is not a scalar oracle"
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
