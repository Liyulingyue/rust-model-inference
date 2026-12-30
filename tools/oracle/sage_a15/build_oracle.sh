#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 PINNED_LLAMA_CPP WORK_DIR" >&2
    exit 2
fi
scripts=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sh "$scripts/qwen35/build_qwen35_oracle.sh" "$1" "$2"
work=$(CDPATH= cd -- "$2" && pwd)
export GIT_CEILING_DIRECTORIES="$work"
# macOS Make can miss patches applied in the same second as the first build.
sleep 1
git -C "$work/llama.cpp" apply "$scripts/qwen35/qwen35moe-ffn-dump.patch"
git -C "$work/llama.cpp" apply "$scripts/sage_a15/sequential-trace.patch"
# GGML_NATIVE=OFF leaves baseline NEON/SSE2 activation kernels enabled.
#
# The qwen35 builder this script delegates to may have switched ggml's SSE2
# layer off in the *source* (`RMI_ORACLE_SCALAR=1`); this cmake call replaces
# the flags it set, so it has to carry the compile definition as well --
# otherwise the source switch has no effect. The switch and the flag set live
# in `tools/oracle/shared/scalar_oracle.sh`.
cflags="-ffp-contract=off -U__ARM_NEON -U__SSE2__"
cxx_flags="-DRMI_QWEN35_SCALAR_SOFTMAX -ffp-contract=off -U__ARM_NEON -U__SSE2__"
isa=
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
    scalar_flags=$(sh "$scripts/shared/scalar_oracle.sh" "$work/llama.cpp" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
    cxx_flags="$cxx_flags $cflags"
else
    sh "$scripts/shared/scalar_oracle.sh" "$work/llama.cpp" default
fi
cmake -S "$work/llama.cpp" -B "$work/build" \
    -DCMAKE_C_FLAGS="$cflags" \
    -DCMAKE_CXX_FLAGS="$cxx_flags" \
    $isa
cmake --build "$work/build" --target llama-eval-callback llama-tokenize --parallel "${RMI_BUILD_JOBS:-4}"
printf '%s\n' "$work/build/bin/llama-eval-callback"
