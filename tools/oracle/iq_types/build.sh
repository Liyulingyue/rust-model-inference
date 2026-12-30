#!/usr/bin/env bash
# Build the IQ-type dot-product oracle against a pinned llama.cpp checkout.
#
# The oracle has to be built on the architecture whose llama.cpp kernel you
# want to compare against: the ARM NEON kernels and the x86 AVX2 kernels
# reduce in different orders, so they are different numbers.
#
# Usage:
#   LLAMA_SRC=/path/to/llama.cpp ./build.sh
#
# LLAMA_SRC has to be a checkout of llama.cpp at the pinned commit
# (b96806d96061049a5b574269b049bf6241d63d46). The script checks it.
#
# The result is an executable next to this script; point the repository's
# test at it with RMI_LLAMA_ORACLE.

set -euo pipefail

LLAMA_PIN="b96806d96061049a5b574269b049bf6241d63d46"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
llama_src="${LLAMA_SRC:-}"
if [[ -z "$llama_src" ]]; then
    echo "set LLAMA_SRC to the llama.cpp checkout" >&2
    exit 1
fi
llama_src="$(cd "$llama_src" && pwd)"

pin="$(git -C "$llama_src" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ "$pin" != "$LLAMA_PIN" ]]; then
    echo "the checkout is at $pin, but the oracle is pinned to $LLAMA_PIN" >&2
    echo "the kernels change between llama.cpp versions, so the comparison" >&2
    echo "is only meaningful against the pinned one" >&2
    exit 1
fi

build="$llama_src/build-oracle"

# GGML_NATIVE makes ggml pick the kernels of the machine it is built on,
# which is the point: the oracle has to run the same kernels as the code
# under test.
if [[ ! -d "$build" ]]; then
    cmake -S "$llama_src" -B "$build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_CURL=OFF \
        -DGGML_OPENMP=OFF
fi
cmake --build "$build" --target ggml -j "$(nproc)"

cc -O2 -o "$here/iq_types_oracle" "$here/iq_types_oracle.c" \
    -I"$llama_src/ggml/include" \
    -I"$llama_src/ggml/src" \
    -L"$build/bin" \
    -lggml -lggml-cpu -lggml-base \
    -Wl,-rpath,"$build/bin"

# The dequantization oracle: llama.cpp's own `dequantize_row_iq1_s` /
# `dequantize_row_iq1_m`, one f32 per element.
#
# It lives in ggml-quants.c (the base library), not in ggml-cpu, so it does
# **not** need `ggml_cpu_init()`: the base library converts f16 with bit
# arithmetic, while the CPU dot products go through the lookup table that
# `ggml_cpu_init()` fills in. The dot-product oracle above is the one that
# needs the call.
cc -O2 -o "$here/iq_dequant_oracle" "$here/iq_dequant_oracle.c" \
    -I"$llama_src/ggml/include" \
    -I"$llama_src/ggml/src" \
    -L"$build/bin" \
    -lggml -lggml-cpu -lggml-base \
    -Wl,-rpath,"$build/bin"

echo "built $here/iq_types_oracle"
echo "built $here/iq_dequant_oracle"
echo "run the comparison with:"
echo "  RMI_LLAMA_ORACLE=$here/iq_types_oracle \\"
echo "    cargo test --locked --lib -- --ignored ops::quant::avx2_kq_parity"
