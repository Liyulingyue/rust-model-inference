#!/bin/sh
# Download the pinned llama.cpp source and build the CPU probe and quantizer.
set -eu

pin=e18d1b21505423004e48b85403e3c699407e97c1
sha=7fdf56c296e71e322b09c77b79f7d6a74ad7ada96ed3785a0f35377b8204916b
script=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
work=${1:-"$script/../../../target/minicpm5-oracle"}
mkdir -p "$work"
work=$(CDPATH= cd -- "$work" && pwd)
archive="$work/llama.cpp-$pin.tar.gz"
src="$work/llama.cpp-$pin"

check_archive() {
    actual=$(shasum -a 256 "$1")
    test "${actual%% *}" = "$sha"
}

if ! [ -f "$archive" ]; then
    curl -fSL --retry 5 --retry-all-errors --connect-timeout 15 --max-time 300 \
        "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$pin" -o "$archive.download"
    check_archive "$archive.download" || { echo 'llama.cpp SHA-256 mismatch' >&2; exit 1; }
    mv "$archive.download" "$archive"
fi
check_archive "$archive" || { echo 'llama.cpp SHA-256 mismatch' >&2; exit 1; }
if ! [ -f "$src/.rmi-extracted-$sha" ]; then
    tar -xf "$archive" -C "$work"
    touch "$src/.rmi-extracted-$sha"
fi

cmake=${CMAKE:-cmake}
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
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" ""$src"" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" ""$src"" default
fi
"$cmake" -S "$script" -B "$work/cpu-build" \
    -DCMAKE_C_FLAGS="$scalar_cflags" \
    -DCMAKE_CXX_FLAGS="$scalar_cflags" \
    $isa \
    -DLLAMA_SOURCE="$src" -DLLAMA_BUILD_COMMIT="$pin" -DLLAMA_BUILD_NUMBER=12847 \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_CPU_KLEIDIAI=OFF \
    -DGGML_CPU_REPACK=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF \
    -DGGML_METAL=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_RPC=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF
"$cmake" --build "$work/cpu-build" --target minicpm5-llama-oracle llama-quantize \
    --parallel "${RMI_BUILD_JOBS:-4}"
printf '%s\n' "$work/cpu-build/bin/minicpm5-llama-oracle"
