#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 LLAMA_CPP_CHECKOUT" >&2
    exit 2
fi

source_dir=$(cd "$1" 2>/dev/null && pwd -P) || {
    echo "not a directory: $1" >&2
    exit 2
}
if ! git -C "$source_dir" rev-parse --git-dir >/dev/null 2>&1; then
    echo "not a git checkout: $source_dir" >&2
    exit 2
fi

pin=3173a56471c1753650cd806694145ffd6dcace67
actual=$(git -C "$source_dir" rev-parse HEAD)
if [[ "$actual" != "$pin" ]]; then
    echo "llama.cpp must be pinned to $pin, got $actual" >&2
    exit 1
fi

script_dir=$(cd "$(dirname "$0")" && pwd -P)
patch="$script_dir/llama-gemma4-trace.patch"
build_root=$(mktemp -d "${TMPDIR:-/tmp}/gemma4-oracle.XXXXXX")
build_dir="$build_root/llama.cpp"

git clone --no-hardlinks "$source_dir" "$build_dir" >&2
git -C "$build_dir" checkout --detach "$pin" >&2
git -C "$build_dir" apply --check "$patch" >&2
git -C "$build_dir" apply "$patch" >&2
# `GGML_NATIVE=OFF` alone is not a scalar oracle: it only drops
# `-march=native`, while ggml's own defaults still enable AVX / AVX2 / FMA /
# F16C / SSE4.2 (`INS_ENB` is ON unless the compiler defaults to non-native),
# so the SIMD kernels compile in and the "scalar" oracle is a SIMD one. On
# ARM the C flags below (`-U__ARM_NEON`) have the same effect, which is why a
# conclusion recorded on ARM still stands; on x86 these switches are what
# makes the build scalar. See tools/oracle/shared/build_llama_oracle.sh and
# docs/develop/REFERENCE_IMPLEMENTATIONS.md.
#
# `RMI_ORACLE_SCALAR=1` additionally turns ggml's **SSE2** layer off in the
# source: the command line cannot do it (ggml's own `<immintrin.h>` defines
# `__SSE2__` again, so `-U__SSE2__` is empty), and that layer carries the
# vector-order LayerNorm and softmax reductions -- about one ULP away from
# this repository's f64 reductions. The switch and the flag set live in
# `tools/oracle/shared/scalar_oracle.sh`, the one place that knows how to
# build a scalar oracle.
#
# The default build keeps the SSE2 layer: it is the build the recorded
# numbers were taken against.
scalar_cflags=
isa=
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "$build_dir" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" "$build_dir" default
fi
cmake -S "$build_dir" -B "$build_dir/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$scalar_cflags" \
    -DCMAKE_CXX_FLAGS="$scalar_cflags" \
    $isa \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_ACCELERATE=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_CCACHE=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_OPENSSL=OFF >&2 \
    -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF \
    -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$build_dir/build" --target llama-gemma4-trace --parallel "${RMI_BUILD_JOBS:-4}" >&2

binary="$build_dir/build/bin/llama-gemma4-trace"
if [[ ! -x "$binary" ]]; then
    echo "oracle build did not produce $binary" >&2
    exit 1
fi
printf '%s\n' "$binary"
