#!/bin/sh
set -eu

# Build both precision references from the same pinned, disposable CPU tree.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$#" -ne 2 ]; then
    echo "usage: $0 PINNED_LLAMA_CPP FRESH_WORK_DIR" >&2
    exit 2
fi
RMI_QWEN35_SCALAR_KQUANT=1 sh "$script_dir/../../qwen35/build_qwen35_oracle.sh" "$1" "$2"
work_dir=$(CDPATH= cd -- "$2" && pwd)
source_dir=$work_dir/llama.cpp
build_dir=$work_dir/build
cp "$build_dir/bin/llama-eval-callback" "$build_dir/bin/llama-eval-callback-scalar"
cmake_file=$source_dir/tools/mtmd/CMakeLists.txt
for probe in vision image; do
    cat >> "$cmake_file" <<EOF

add_executable(rmi-holo4-$probe "$script_dir/$probe.cpp")
target_link_libraries(rmi-holo4-$probe PRIVATE mtmd)
target_compile_features(rmi-holo4-$probe PRIVATE cxx_std_17)
EOF
done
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
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" ""$source_dir"" scalar)
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" ""$source_dir"" default
fi
cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_C_FLAGS="$scalar_cflags" \
    -DCMAKE_CXX_FLAGS="$scalar_cflags" \
    $isa
cmake --build "$build_dir" --target rmi-holo4-image --parallel "${RMI_BUILD_JOBS:-4}"
cp "$build_dir/bin/rmi-holo4-image" "$build_dir/bin/rmi-holo4-image-scalar"
# Only the K-quant dot product changes; flags, softmax and graph instrumentation stay fixed.
git -C "$source_dir" apply -R "$script_dir/../../qwen35/qwen35-scalar-kquant.patch"
# Force relinking even when Make considers a same-second archive update unchanged.
rm "$build_dir/bin/llama-eval-callback" "$build_dir/bin/rmi-holo4-image"
cmake --build "$build_dir" --target llama-eval-callback rmi-holo4-image --parallel "${RMI_BUILD_JOBS:-4}"
test "$(git -C "$source_dir" rev-parse HEAD)" = b96806d96061049a5b574269b049bf6241d63d46
for backend in ACCELERATE BLAS METAL; do
    grep -q "^GGML_$backend:BOOL=OFF$" "$build_dir/CMakeCache.txt" || {
        echo "Oracle must disable GGML_$backend" >&2
        exit 1
    }
done
cmake --build "$build_dir" --target rmi-holo4-vision llama-tokenize --parallel "${RMI_BUILD_JOBS:-4}"
printf '%s\n' "$build_dir/bin/rmi-holo4-vision"
