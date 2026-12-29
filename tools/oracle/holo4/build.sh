#!/bin/sh
set -eu

pin=11fe02151f79c41d0d4af7da708755d73b9c0da6
if [ "$#" != 2 ]; then
    echo "usage: $0 TEMPORARY_LLAMA_CHECKOUT BUILD_DIRECTORY" >&2
    exit 2
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "$(git -C "$1" rev-parse HEAD)" != "$pin" ]; then
    echo "llama.cpp must be pinned to $pin" >&2
    exit 1
fi
patch="$script_dir/llama-trace.patch"
if git -C "$1" apply --check "$patch" 2>/dev/null; then
    git -C "$1" apply "$patch"
elif ! git -C "$1" apply --reverse --check "$patch" 2>/dev/null; then
    echo "Oracle patch neither applies nor is already applied" >&2
    exit 1
fi
flags=
llamafile=ON
isa=
targets="llama-eval-callback llama-mtmd-debug llama-mtmd-cli llama-tokenize"
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
    # A scalar oracle needs more than turning NEON off. `GGML_NATIVE=OFF`
    # only drops `-march=native`; ggml's own defaults stay on, so on x86
    # `GGML_SSE42`/`GGML_AVX`/`GGML_AVX2` -- and `GGML_FMA`/`GGML_F16C`
    # inside the x86 block -- still compile in, and the "scalar" oracle is
    # a SIMD one. SSE2 is x86-64 baseline and no cmake flag turns it off:
    # under SSE2 `ggml_vec_cvar_f32` reduces the LayerNorm variance in f32
    # with a vector order and `ggml_vec_soft_max_f32` reduces the softmax
    # denominator the same way, while their scalar fallbacks reduce in f64.
    # The switch therefore happens *in the source*, and the switch and the
    # flag set live in one place -- tools/oracle/shared/scalar_oracle.sh --
    # so every builder builds the same scalar oracle.
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "$1" scalar)
    flags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
    isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
    # The mtmd tools are not built in scalar mode: they pull in the vendored
    # miniaudio, which picks its MP3 SIMD path by architecture rather than by
    # macro, so `-U__SSE2__` leaves the define set and the check failing
    # ("MA_DR_MP3_ONLY_SIMD used, but SSE/NEON not enabled"). The scalar mode
    # is for the text path; the vision comparisons are tolerance-based and
    # use the ordinary build's `llama-mtmd-debug`.
    targets="llama-eval-callback llama-tokenize"
    printf '%s\n' "scalar mode: the mtmd tools are skipped (vendored miniaudio needs SSE2)" >&2
    llamafile=OFF
else
    # The default build is the one the recorded baselines were taken against.
    # On x86-64 that is an SSE2 oracle (the source switch is undone here, so
    # a re-run after a scalar build does not silently move the baseline).
    sh "$script_dir/../shared/scalar_oracle.sh" "$1" default
fi
# CPU numerical reference; quantized activations and approximate ops are not bitwise checks.
cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DGGML_LLAMAFILE="$llamafile" \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF \
    -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    $isa \
    -DGGML_CPU_KLEIDIAI=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF
cmake --build "$2" --target $targets \
    --parallel "${RMI_BUILD_JOBS:-4}"
