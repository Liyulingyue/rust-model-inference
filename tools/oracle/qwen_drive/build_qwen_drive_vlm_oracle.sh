#!/bin/sh
set -eu

pin=b96806d96061049a5b574269b049bf6241d63d46
if [ "$#" -ne 2 ]; then
    echo "usage: $0 LLAMA_CPP_CHECKOUT WORK_DIR" >&2
    exit 2
fi

source_dir=$(CDPATH= cd -- "$1" && pwd)
work_dir=$2
actual=$(git -C "$source_dir" rev-parse HEAD)
if [ "$actual" != "$pin" ]; then
    echo "llama.cpp must be $pin, got $actual" >&2
    exit 1
fi
if [ -n "$(git -C "$source_dir" status --porcelain)" ]; then
    echo "llama.cpp checkout must be clean: $source_dir" >&2
    exit 1
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
qwen35_dir=$(CDPATH= cd -- "$script_dir/../qwen35" && pwd)
clone_dir=$work_dir/llama.cpp
build_dir=$work_dir/build
git clone --shared --no-checkout "$source_dir" "$clone_dir"
git -C "$clone_dir" checkout --detach "$pin"
git -C "$clone_dir" apply "$script_dir/qwen_drive_vlm_trace.patch"
git -C "$clone_dir" apply "$qwen35_dir/qwen35-llama-trace.patch"
git -C "$clone_dir" apply "$qwen35_dir/qwen35-scalar-softmax.patch"
# `GGML_NATIVE=OFF` alone is not a scalar oracle: it only drops
# `-march=native`, while ggml's own defaults still enable AVX / AVX2 / FMA /
# F16C / SSE4.2 (`INS_ENB` is ON unless the compiler defaults to non-native),
# so the SIMD kernels compile in and the "scalar" oracle is a SIMD one. On
# ARM the C flags below (`-U__ARM_NEON`) have the same effect, which is why a
# conclusion recorded on ARM still stands; on x86 these switches are what
# makes the build scalar. See tools/oracle/shared/build_llama_oracle.sh and
# docs/develop/REFERENCE_IMPLEMENTATIONS.md.
# `RMI_ORACLE_SCALAR=1` turns ggml's **SSE2** layer off in the source: the
# command line cannot do it (ggml's own `<immintrin.h>` defines `__SSE2__`
# again, so `-U__SSE2__` is empty), and that layer carries the vector-order
# LayerNorm and softmax reductions -- about one ULP away from this
# repository's f64 reductions. The switch and the flag set live in
# `tools/oracle/shared/scalar_oracle.sh`, the one place that knows how to
# build a scalar oracle.
#
# The default build keeps the SSE2 layer: it is the build the recorded
# numbers were taken against.
scalar_cflags=
isa=
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" ""$clone_dir"" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" ""$clone_dir"" default
fi
cmake -S "$clone_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$scalar_cflags" \
    -DCMAKE_CXX_FLAGS="-DRMI_QWEN35_SCALAR_SOFTMAX $scalar_cflags" \
    $isa \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_ACCELERATE=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_CCACHE=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF \
    -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$build_dir" \
    --target llama-eval-callback llama-debug llama-mtmd-debug \
    --parallel "${RMI_BUILD_JOBS:-4}"
printf 'text=%s\nembedding=%s\nvision=%s\n' \
    "$build_dir/bin/llama-eval-callback" \
    "$build_dir/bin/llama-debug" \
    "$build_dir/bin/llama-mtmd-debug"
