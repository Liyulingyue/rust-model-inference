#!/usr/bin/env bash
set -euo pipefail

[[ $# -eq 1 ]] || { echo "usage: $0 STABLE_DIFFUSION_CPP_CHECKOUT_OR_URL" >&2; exit 2; }
script_dir=$(cd "$(dirname "$0")" && pwd -P)
repo_root=$(cd "$script_dir/../../.." && pwd -P)
mkdir -p "$repo_root/target"
clone=$(mktemp -d "$repo_root/target/ernie-oracle-source.XXXXXX")
pin=3f8527a46c54ecf4cb4ed6003da8e8982283c73c
ggml_pin=89c4413f5da6fb20cc796f16033d37f129be81fd
git clone --no-checkout "$1" "$clone" >&2
git -C "$clone" cat-file -e "$pin^{commit}" || git -C "$clone" fetch origin "$pin" >&2
git -C "$clone" checkout --detach "$pin" >&2
git -C "$clone" submodule update --init --recursive >&2
[[ $(git -C "$clone/ggml" rev-parse HEAD) == "$ggml_pin" ]]
git -C "$clone" apply --check "$script_dir/stable-diffusion-trace.patch"
git -C "$clone/ggml" apply --check "$script_dir/ggml-trace.patch"
git -C "$clone" apply "$script_dir/stable-diffusion-trace.patch"
git -C "$clone/ggml" apply "$script_dir/ggml-trace.patch"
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
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "$clone" scalar)
    isa=$(printf '%%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" "$clone" default
fi
cmake -S "$clone" -B "$clone/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-U__ARM_NEON -U__ARM_NEON__ -ffp-contract=off $scalar_cflags" \
    -DCMAKE_CXX_FLAGS="-U__ARM_NEON -U__ARM_NEON__ -ffp-contract=off $scalar_cflags" \
    -DSD_METAL=OFF -DSD_VULKAN=OFF -DSD_CUDA=OFF -DSD_HIPBLAS=OFF \
    -DGGML_METAL=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_CPU_KLEIDIAI=OFF \
    $isa \
    -DGGML_NATIVE=OFF -DGGML_CPU_REPACK=OFF \
    -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
    -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_SSE42=OFF \
    -DSD_SERVER_BUILD_FRONTEND=OFF >&2 \
    -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$clone/build" --target sd-cli --parallel "${RMI_BUILD_JOBS:-8}" >&2
printf '%s\n' "$clone/build/bin/sd-cli"
