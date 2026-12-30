#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 ]] || { echo 'usage: build.sh SD_CPP_CHECKOUT' >&2; exit 2; }
reference_dir=$(cd "$1" && pwd -P)
work_dir=$(mktemp -d "${TMPDIR:-/tmp}/rmi-longcat-oracle.XXXXXX")
source_dir="$work_dir/stable-diffusion.cpp"
git clone --no-checkout "$reference_dir" "$source_dir" >&2
git -C "$source_dir" checkout --detach 3f8527a46c54ecf4cb4ed6003da8e8982283c73c >&2
git -C "$source_dir" submodule update --init ggml >&2
script_dir=$(cd "$(dirname "$0")" && pwd -P)
[[ $(git -C "$source_dir" rev-parse HEAD) == 3f8527a46c54ecf4cb4ed6003da8e8982283c73c ]] || { echo 'wrong Oracle commit' >&2; exit 1; }
[[ $(git -C "$source_dir/ggml" rev-parse HEAD) == 89c4413f5da6fb20cc796f16033d37f129be81fd ]] || { echo 'wrong ggml commit' >&2; exit 1; }
# Applies checkpoint instrumentation and selects existing generic CPU kernels only.
python3 "$script_dir/instrument.py" "$source_dir"
cp "$script_dir/oracle.cpp" "$source_dir/longcat-oracle.cpp"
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
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "$source_dir" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" "$source_dir" default
fi
cmake -S "$source_dir" -B "$source_dir/build-longcat" \
    -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF \
    -DSD_METAL=OFF -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_CPU_REPACK=OFF \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    $isa \
    "-DCMAKE_C_FLAGS=-ffp-contract=off -fno-vectorize -fno-slp-vectorize -U__ARM_NEON -U__ARM_NEON__ -U__ARM_FEATURE_MATMUL_INT8 -U__ARM_FEATURE_DOTPROD $scalar_cflags" \
    "-DCMAKE_CXX_FLAGS=-ffp-contract=off -fno-vectorize -fno-slp-vectorize -U__ARM_NEON -U__ARM_NEON__ -U__ARM_FEATURE_MATMUL_INT8 -U__ARM_FEATURE_DOTPROD $scalar_cflags" >&2 -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$source_dir/build-longcat" --target longcat-oracle --parallel "${RMI_BUILD_JOBS:-4}" >&2

printf '%s\n' "$source_dir/build-longcat/bin/longcat-oracle"
