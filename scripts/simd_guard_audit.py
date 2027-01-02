#!/usr/bin/env python3
"""Check that every SIMD entry point's guard proves the features it declares.

The invariant
-------------

A function that carries `#[target_feature(enable = ...)]` may run
instructions the baseline does not have. Two things have to be true before
it runs:

* the **guard** in front of the call must prove that the CPU really has
  those extensions, and
* the guard must be a **runtime** check. A `#[cfg(target_arch = ...)]`
  dispatch only proves the *architecture*, and an architecture does not
  imply an extension: ARMv8-A has NEON but no half-precision arithmetic
  (FEAT_ASIMDHP), and x86-64 has SSE2 but neither AVX2 nor F16C.

Two SIGILLs came out of breaking that invariant:

* **#548** -- `ops/dot.rs` guarded the half-precision dot with
  `is_aarch64_feature_detected!("fp16")`. That macro expands to `true`
  when the feature is enabled at compile time, and enabling it is what
  the `fmla .8h` assembly needs to be *assembled* at all -- so a consumer
  that had to pass `-C target-feature=+fp16` made the guard constant.
  On a Kirin 970 (ARMv8.0, no FEAT_ASIMDHP) the first `fmla` killed the
  process.
* **`ops/float.rs`** -- `f16_slice_to_f32_avx2` declares `avx2 + f16c`
  but the guard only checked `has_f16c()`, and the compiler duly emitted
  `vbroadcastss ymm` (AVX2) inside it. An x86 CPU with F16C and no AVX2
  would take that path and die the same way.

What this script verifies
-------------------------

1. **Runtime guards** (R1): at every call site whose guard proves
   something, the proof must cover every extension the callee declares.
2. **Compile-time dispatch** (R2): a call site that is reached *only*
   because of a `#[cfg(target_arch = ...)]` block -- no runtime check in
   front of it -- may only call a callee whose extensions the
   architecture guarantees (NEON on aarch64, SSE2 on x86_64). Anything
   else is an AVX2/FP16 instruction waiting for a CPU that lacks it.
3. **Census** (R3): call sites whose guard is neither visible here -- the
   "thin wrapper" shape, where the guard sits at the wrapper's own call
   site -- are counted, not failed. Following those needs the call graph,
   which a script over the source text does not have; the number is
   printed so the blind spot stays visible.

A guard may be a probe (`has_avx2_fma()`), a local variable holding one
(`let use_avx2 = has_avx2_fma();`), or one of the helpers listed in
`HELPERS`, whose contract is written down next to it.

Usage:
    scripts/simd_guard_audit.py            # print the census
    scripts/simd_guard_audit.py --check    # fail if an invariant broke
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# --- What a guard proves ------------------------------------------------
#
# The key is the probe; the value is the set of extensions it therefore
# proves. `has_avx2_fma()` checks AVX2 *and* FMA, so it proves both.
PROBES: dict[str, set[str]] = {
    "has_avx2_fma()": {"avx2", "fma"},
    "has_f16c()": {"f16c"},
    "has_avx512_fma()": {"avx512f", "fma"},
    "has_avx512bw()": {"avx512bw"},
    "has_neon()": {"neon"},
    # The three aarch64-only probes prove NEON as well: FEAT_AdvSIMD is
    # mandatory in ARMv8-A, so an aarch64 CPU always has it.
    "has_fp16_simd()": {"asimdhp", "neon"},
    "has_fp16_fml()": {"asimdfhm", "neon"},
    'is_x86_feature_detected!("avx2")': {"avx2"},
    'is_x86_feature_detected!("fma")': {"fma"},
    'is_x86_feature_detected!("f16c")': {"f16c"},
    'is_x86_feature_detected!("avx512f")': {"avx512f"},
    'is_x86_feature_detected!("avx512bw")': {"avx512bw"},
    'is_x86_feature_detected!("avx512vnni")': {"avx512vnni"},
    'is_x86_feature_detected!("avxvnni")': {"avxvnni"},
    'is_aarch64_feature_detected!("neon")': {"neon"},
    'is_aarch64_feature_detected!("dotprod")': {"dotprod", "neon"},
    'is_aarch64_feature_detected!("fp16")': {"asimdhp", "neon"},
    'is_aarch64_feature_detected!("fhm")': {"asimdfhm", "neon"},
}

# --- What a callee's declaration demands -------------------------------
#
# The key is the extension the callee declares; the value is the proof the
# guard has to provide. `fp16` is LLVM's `fullfp16` (the vector
# half-precision arithmetic, FEAT_ASIMDHP) and `fhm` is FEAT_ASIMDFHM.
DEMANDS: dict[str, str] = {
    "avx2": "avx2",
    "fma": "fma",
    "f16c": "f16c",
    "avx512f": "avx512f",
    "avx512bw": "avx512bw",
    "avx512vl": "avx512vl",
    "avx512vnni": "avx512vnni",
    "avxvnni": "avxvnni",
    "neon": "neon",
    "dotprod": "dotprod",
    "fp16": "asimdhp",
    "fhm": "asimdfhm",
}

# --- What the architecture itself guarantees ----------------------------
#
# ARMv8-A makes AdvSIMD (NEON) mandatory; x86-64 makes SSE2 mandatory.
# Those are the only extensions a `#[cfg(target_arch = ...)]` dispatch may
# rely on.
BASELINE: dict[str, set[str]] = {
    "aarch64": {"neon"},
    "x86_64": {"sse2"},
}

# --- Guards that are a call, not a probe -------------------------------
#
# A guard may also be a helper whose contract is "the CPU has what this
# build's kernel needs". `f16_uses_neon_accumulators` is the one: it
# answers with the half-precision capability the *compiled* kernel needs
# (FEAT_ASIMDHP for the `fmla .8h` form, FEAT_ASIMDFHM for `fmlal`).
HELPERS: dict[str, set[str]] = {
    "f16_uses_neon_accumulators": {"asimdhp", "asimdfhm"},
}

TARGET_FEATURE = re.compile(r"#\[target_feature\(([^\]]*)\)\][^;{]*?\bfn\s+(\w+)", re.S)
FEATURE_NAME = re.compile(r'"([a-z0-9_,]+)"')
PROBE_CALL = re.compile(r"\b(" + "|".join(re.escape(p) for p in PROBES) + r")")
HELPER_CALL = re.compile(r"\b(" + "|".join(re.escape(h) for h in HELPERS) + r")\s*\(")


def declared_features(attrs: str) -> set[str]:
    out: set[str] = set()
    for group in FEATURE_NAME.findall(attrs):
        for part in group.split(","):
            if part.strip():
                out.add(part.strip())
    return out


def matching_brace(text: str, brace: int) -> int:
    level, cursor = 0, brace
    while cursor < len(text):
        if text[cursor] == "{":
            level += 1
        elif text[cursor] == "}":
            level -= 1
            if level == 0:
                return cursor
        cursor += 1
    return len(text)


def if_blocks(text: str) -> list[tuple[int, str, int, int]]:
    """Every `if ... { ... }`: (keyword position, condition, brace, close)."""
    out: list[tuple[int, str, int, int]] = []
    for match in re.finditer(r"\bif\b", text):
        depth, index = 0, match.end()
        while index < len(text):
            char = text[index]
            if char == "{" and depth == 0:
                break
            if char in "([":
                depth += 1
            elif char in ")]":
                depth -= 1
            elif char == "{":
                depth += 1
            elif char == "}":
                if depth == 0:
                    break
                depth -= 1
            index += 1
        if index >= len(text) or text[index] != "{":
            continue
        out.append(
            (match.start(), text[match.end() : index], index, matching_brace(text, index))
        )
    return out


def cfg_blocks(text: str) -> list[tuple[int, str, int, int]]:
    """Every `#[cfg(...)] { ... }`: (attribute position, attribute, brace, close).

    An attribute in front of an *item* says "this code exists on that
    architecture"; an attribute in front of an `if` picks which runtime
    guard runs. Neither is a dispatch on the architecture, so only the
    ones in front of a plain block count.
    """
    out: list[tuple[int, str, int, int]] = []
    for match in re.finditer(r"#\[cfg\(", text):
        depth, index = 0, match.end() - 1
        while index < len(text):
            if text[index] == "(":
                depth += 1
            elif text[index] == ")":
                depth -= 1
                if depth == 0:
                    break
            index += 1
        if index >= len(text) or text[index + 1 : index + 2] != "]":
            continue
        cursor = index + 2
        while cursor < len(text):
            if text[cursor] in " \t\r\n":
                cursor += 1
                continue
            # `unsafe { ... }` and `safe { ... }` are block expressions too.
            word = re.match(r"(?:unsafe|safe|const|mut)\b", text[cursor:])
            if word:
                cursor += word.end()
                continue
            break
        if text[cursor : cursor + 1] != "{":
            continue
        out.append(
            (
                match.start(),
                text[match.start() : index + 2],
                cursor,
                matching_brace(text, cursor),
            )
        )
    return out


def function_spans(text: str) -> list[tuple[int, int]]:
    """The body span of every function: (start of the body, end)."""
    out: list[tuple[int, int]] = []
    for match in re.finditer(r"\bfn\s+\w+", text):
        brace = text.find("{", match.end())
        if brace < 0:
            continue
        out.append((brace, matching_brace(text, brace)))
    return out


def test_regions(text: str) -> list[tuple[int, int]]:
    """The bodies of `#[cfg(test)]` modules: the tests call the kernels on
    purpose, and the runner is required to have the extensions."""
    regions: list[tuple[int, int]] = []
    for match in re.finditer(r"#\[cfg\(test\)\]", text):
        brace = text.find("{", match.end())
        if brace < 0:
            continue
        regions.append((brace, matching_brace(text, brace)))
    return regions


def probes_in(text: str) -> set[str]:
    """The extensions a piece of code proves."""
    proven: set[str] = set()
    for probe in PROBE_CALL.findall(text):
        proven |= PROBES[probe]
    for helper in HELPER_CALL.findall(text):
        proven |= HELPERS[helper]
    return proven


def local_probe_names(text: str) -> dict[str, set[str]]:
    """`let NAME = <probe>;` inside one function: the name and what it proves."""
    names: dict[str, set[str]] = {}
    for match in re.finditer(r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*([^;]+);", text):
        proven = probes_in(match.group(2))
        if proven:
            names[match.group(1)] = proven
    return names


def main() -> int:
    check = "--check" in sys.argv
    failures: list[str] = []
    runtime_ok = runtime_bad = compile_time = invisible = 0
    for path in sorted(SRC.rglob("*.rs")):
        text = path.read_text(encoding="utf-8", errors="replace")
        targets: dict[str, tuple[set[str], int, int]] = {}
        for match in TARGET_FEATURE.finditer(text):
            features = declared_features(match.group(1))
            if features:
                targets.setdefault(match.group(2), (features, match.start(), match.end()))
        if not targets:
            continue
        ifs = if_blocks(text)
        cfgs = cfg_blocks(text)
        spans = function_spans(text)
        tests = test_regions(text)
        for name, (features, start, end) in targets.items():
            needed = {DEMANDS[f] for f in features if f in DEMANDS}
            if not needed:
                continue
            for call in re.finditer(r"\b" + re.escape(name) + r"\s*\(", text):
                if start <= call.start() < end:
                    continue
                if any(a <= call.start() <= b for a, b in tests):
                    continue
                where = f"{path.relative_to(ROOT)}:{text[: call.start()].count(chr(10)) + 1}"
                conditions = [
                    cond for _, cond, brace, close in ifs if brace < call.start() < close
                ]
                dispatch = [
                    attr for _, attr, brace, close in cfgs if brace < call.start() < close
                ]
                proven: set[str] = set()
                for cond in conditions:
                    proven |= probes_in(cond)
                if proven:
                    # A guard may be a local variable holding a probe.
                    body = next(
                        (text[a:b] for a, b in spans if a <= call.start() <= b), ""
                    )
                    for local, features_of in local_probe_names(body).items():
                        if re.search(r"\b" + local + r"\b", " ".join(conditions)):
                            proven |= features_of
                if dispatch and not proven:
                    arch = re.search(r'target_arch = "([a-z0-9_]+)"', dispatch[-1])
                    arch = arch.group(1) if arch else "?"
                    missing = needed - BASELINE.get(arch, set())
                    if missing:
                        compile_time += 1
                        failures.append(
                            f"{where}: `{name}` declares {sorted(features)}, which "
                            f"{arch} does not guarantee ({sorted(missing)} missing): the "
                            f"call is reached through a #[cfg(target_arch = \"{arch}\")] "
                            f"dispatch with no runtime check in front of it"
                        )
                    continue
                if not proven:
                    invisible += 1
                    continue
                missing = needed - proven
                if missing:
                    runtime_bad += 1
                    guard = " | ".join(" ".join(c.split()) for c in conditions)[:100]
                    failures.append(
                        f"{where}: `{name}` declares {sorted(features)} but the guard "
                        f"only proves {sorted(proven)} ({sorted(missing)} missing) "
                        f"-- guard: {guard}"
                    )
                else:
                    runtime_ok += 1
    print(f"runtime guards that cover the declaration : {runtime_ok}")
    print(f"runtime guards that do not                  : {runtime_bad}")
    print(f"compile-time dispatches that need a feature : {compile_time}")
    print(f"call sites with no visible guard            : {invisible}")
    if failures:
        print("")
        for failure in failures:
            print(f"::error::{failure}")
        if check:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
