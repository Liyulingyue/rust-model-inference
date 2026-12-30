#!/bin/sh
# Shared "scalar oracle" setup for the llama.cpp / ggml oracle builders.
#
# usage: scalar_oracle.sh LLAMA_DIR scalar|default
#
#   scalar   switch ggml's SSE2 layer off in LLAMA_DIR's *source* and print
#            the build flags for a scalar oracle, one group per line:
#              line 1: the base C/CXX flags
#              line 2: the auto-vectorizer flags (compiler-specific)
#              line 3: the cmake ISA flags (-D...)
#   default  switch the SSE2 layer back on in LLAMA_DIR's source and print
#            nothing. The caller keeps its own default flags.
#
# The auto-vectorizer flags are on their own line because the builders that
# were recorded against a *bit-exact* baseline did not carry them, and
# changing a recorded build's flags would move the numbers it is the
# baseline for. A builder that never recorded a bit-exact baseline can use
# lines 1 and 2 together.
#
# This file is the *only* place that knows how to build a scalar oracle, so
# the flag set and the source switch cannot drift apart between builders.
# `tools/oracle/shared/scalar_sse2.py` does the source switch; the reasoning
# (why `-U__SSE2__` on the command line is empty, and what the SSE2 layer
# carries) lives in that file's docstring.
#
# What the two flag groups are for:
#
#   * the C flags take NEON off on ARM (`-U__ARM_NEON`), keep the compiler
#     from fusing multiply-add (`-ffp-contract=off`), defeat the
#     auto-vectorizer (the spelling is compiler-specific), and carry the
#     `-DGGML_RMI_NO_SSE2` compile definition the source switch needs;
#   * the cmake ISA flags take ggml's own vector backends off. `GGML_NATIVE=OFF`
#     alone is *not* enough: it only drops `-march=native`, while ggml's
#     defaults still compile the `#if defined(__AVX2__)` branches and -- with
#     `GGML_CPU_ALL_VARIANTS` on -- build a runtime-selected AVX2/FMA copy of
#     every kernel. That drifts roughly 2 ULP per dot product, which is
#     enough to move a greedy argmax.
#
# The builder's *own* ISA list stays where it is: every knob in this list is
# `=OFF`, so a builder that lists some of them itself ends up with the union
# of the two -- never less strict than this list. A builder that forgets one
# knob therefore cannot make its scalar build drift away from the others.
#
# On aarch64 NEON is part of the base ISA and cannot be switched off, so
# ggml always takes its ARM kernels; the repository picks its kernels at
# *runtime* and ggml at *compile* time. The `-U__ARM_NEON` flag is what
# makes the ARM build take the scalar fallbacks, which is why a conclusion
# recorded on ARM still stands against a build made with these flags.
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 LLAMA_DIR scalar|default" >&2
    exit 2
fi

llama_dir=$1
mode=$2
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

case "$mode" in
    scalar) python3 "$script_dir/scalar_sse2.py" "$llama_dir" --disable ;;
    default) python3 "$script_dir/scalar_sse2.py" "$llama_dir" --enable ;;
    *) echo "mode must be scalar or default" >&2; exit 2 ;;
esac

if [ "$mode" != scalar ]; then
    exit 0
fi

# The flag spellings are compiler-specific, and there are three of them:
# MSVC (`cl.exe`), clang (including clang-cl) and gcc.
#
# * MSVC: `/U__ARM_NEON` undefines a macro, `/DGGML_RMI_NO_SSE2` defines one,
#   and `/fp:precise` is MSVC's "keep the FP order, do not contract `a*b+c`
#   into FMA" -- the same contract as gcc's `-ffp-contract=off`;
# * clang and gcc: the same three things with the `-` spelling.
#
# The MSVC spelling is not decoration: `tools/oracle/lfm2moe` recorded its
# parity on an MSVC machine, and its build script used to hardcode
# `/fp:precise` unconditionally -- which gcc rejects, so the script could not
# build anywhere else at all.
#
# clang-cl is *not* the MSVC spelling: it prints "Target: ...-msvc" but it
# accepts the gcc-style flags, which is what it gets here.
if "${CC:-cc}" --version 2>&1 | grep -qi "Microsoft"; then
    cflags="/U__ARM_NEON /U__ARM_NEON__ /DGGML_RMI_NO_SSE2 /fp:precise"
else
    cflags="-U__ARM_NEON -U__ARM_NEON__ -DGGML_RMI_NO_SSE2 -ffp-contract=off"
fi
# No `-U__SSE2__` here on purpose.
#
# It used to be needed before the source switch existed: the flag alone could
# not take ggml's SSE2 layer off (ggml's own `<immintrin.h>` defines
# `__SSE2__` again), so it only ever papered over the *other* TUs. Now that
# the layer is switched off in the source, the flag has no numeric effect on
# anything that matters: llama.cpp's own code has **no** `__SSE2__` tier (the
# only users of the macro in the tree are the vendored libraries), and ggml's
# layer is governed by `GGML_RMI_NO_SSE2`.
#
# Keeping it is not harmless: the vendored miniaudio picks its MP3 SIMD path
# by architecture rather than by macro, so with `-U__SSE2__` its own check
# fails ("MA_DR_MP3_ONLY_SIMD used, but SSE/NEON not enabled") and every
# builder that needs an mtmd tool cannot compile.
#
# The auto-vectorizer flags are compiler-specific: clang, gcc and MSVC each
# spell them differently. MSVC's `/Qvec-` turns the auto-vectorizer off (it
# is on by default at `/O2`); gcc's is `-fno-tree-vectorize`; clang's is
# `-fno-vectorize -fno-slp-vectorize`.
if "${CC:-cc}" --version 2>&1 | grep -qi "Microsoft"; then
    autovec="/Qvec-"
elif "${CC:-cc}" --version 2>&1 | grep -qi clang; then
    autovec="-fno-vectorize -fno-slp-vectorize"
else
    autovec="-fno-tree-vectorize"
fi

# `GGML_NATIVE=OFF` has to be in the list: it is what stops cmake from
# passing `-march=native`, and without it the *base* translation unit still
# compiles ggml's `#if defined(__AVX2__)` branches -- the ISA knobs below
# only govern ggml's *extra* variants, not the base one.
isa="-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF"
isa="$isa -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF"
isa="$isa -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF"
isa="$isa -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF"

printf '%s\n%s\n%s\n' "$cflags" "$autovec" "$isa"
