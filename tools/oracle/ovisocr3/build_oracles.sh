#!/bin/sh
set -eu
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null

pin=b96806d96061049a5b574269b049bf6241d63d46
converter_pin=b96806d96061049a5b574269b049bf6241d63d46
if [ "$#" -ne 2 ]; then
    echo "usage: $0 LLAMA_CPP_CHECKOUT FRESH_WORK_DIR" >&2
    exit 2
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source_dir=$(CDPATH= cd -- "$1" && pwd)
work_dir=$2
if [ ! -e "$source_dir/.git" ] || [ "$(git -C "$source_dir" rev-parse HEAD)" != "$pin" ]; then
    echo "llama.cpp must be a git checkout at $pin" >&2
    exit 1
fi
if [ -e "$work_dir" ]; then
    echo "refusing to overwrite $work_dir" >&2
    exit 1
fi
git clone --shared --no-checkout "$source_dir" "$work_dir/llama.cpp"
git -C "$work_dir/llama.cpp" checkout --detach "$pin"
work_dir=$(CDPATH= cd -- "$work_dir" && pwd)
clone_dir=$work_dir/llama.cpp

# Runtime and conversion share one pin now: the runtime Oracle used to sit on
# 11fe0215, whose GDN q/k normalization is the pre-ggml_l2_norm formula, so the
# shared Rust implementation looked "wrong" against it. Re-pinning here removes
# that exception. The eval-callback source still comes from the
# conversion pin so the trace harness stays the one the patches were written for.
git -C "$clone_dir" show "$converter_pin:examples/eval-callback/eval-callback.cpp" \
    > "$clone_dir/examples/eval-callback/eval-callback.cpp"
git -C "$clone_dir" apply "$script_dir/../qwen35/qwen35-llama-trace.patch"
git -C "$clone_dir" apply "$script_dir/../qwen35/qwen35-scalar-softmax.patch"
git -C "$clone_dir" diff --exit-code --quiet -- src
cat >> "$clone_dir/tools/mtmd/CMakeLists.txt" <<EOF

add_executable(rmi-ovisocr3-vision "$script_dir/../holo4/27b/vision.cpp")
target_link_libraries(rmi-ovisocr3-vision PRIVATE mtmd)
target_compile_features(rmi-ovisocr3-vision PRIVATE cxx_std_17)
EOF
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
cmake -S "$clone_dir" -B "$work_dir/build" \
    -DCMAKE_C_FLAGS="$scalar_cflags" \
    -DCMAKE_CXX_FLAGS="$scalar_cflags" \
    $isa \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_METAL=OFF \
    -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF \
    -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF \
    -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF \
    -DGGML_AMX=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_CXX_FLAGS=-DRMI_QWEN35_SCALAR_SOFTMAX
cmake --build "$work_dir/build" --target llama-eval-callback rmi-ovisocr3-vision \
    --parallel "${RMI_BUILD_JOBS:-4}"
printf '%s\n' "$work_dir/build/bin/llama-eval-callback" "$work_dir/build/bin/rmi-ovisocr3-vision"
