#!/bin/sh
# Build the upstream llama.cpp reference used to check the
# `nemotron_h_moe` forward pass.
#
# The source tree is read-only: only the example harness is replaced.
#
# On x86 this build is **not** scalar: SSE2 is the x86-64 baseline and
# cmake cannot switch it off, so `ggml_vec_silu_f32` still runs upstream's
# 4-lane SSE2 kernel with an unfused `MADD128`. The repository uses the
# fused polynomial (`silu_ggml`), so the two differ by up to one ULP on
# ~0.46% of the values -- the x86 side of this comparison is therefore
# expected to be red on the SSM branch. The bit-exact claim recorded for
# nemotron is an **aarch64** one (both sides built for
# armv8.2-a+dotprod, see below); the x86 build exists to run the
# comparison at all, not to be bit-exact.
#
# Note that `-U__SSE2__` would not make it bit-exact either: it drops the
# whole vector onto libm's `expf`, which differs from the polynomial on
# ~26% of the values. There is no x86 build of upstream that matches the
# repository's polynomial bit for bit -- see the "口径" section in
# docs/develop/GGML_PARITY_BOUNDARY.md.
#
# For the record, the SSE2 layer *can* be switched off, but only in the
# source: `-U__SSE2__` on the command line is undone by ggml's own
# `<emmintrin.h>`, which defines `__SSE2__` again, so the `#elif
# defined(__SSE2__)` branches still compile in. The source-level switch is
# `GGML_RMI_NO_SSE2` (see tools/oracle/nanbeige/build_oracle.sh). This
# script does not use it: the comparison it serves is the aarch64 one, and
# its x86 build exists to run the comparison at all, not to be bit-exact.
#
# On aarch64 that is not enough: NEON is part of the base ISA and cannot
# be switched off, so ggml always takes its ARM kernels. The repository
# picks its kernels at *runtime* (it detects `dotprod` and uses the native
# `vdotq_s32`), while ggml picks them at *compile* time. If the two run
# different instructions the comparison is meaningless: ggml's own
# fallback for `ggml_vdotq_s32` produces "the same total sum as native
# vdotq_s32 but with different per-lane grouping", and for the quantized
# dot products those lanes are scaled and accumulated separately in F32,
# so the grouping decides the rounding.
#
# So on aarch64 the build enables `dotprod` explicitly -- the same
# extension the repository detects at runtime -- and leaves `i8mm` off so
# that ggml's Q4_K kernel stays on the NEON path the repository mirrors.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 LLAMA_CPP_SOURCE [WORK_DIR]" >&2
    exit 2
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
work_dir=${2:-"$script_dir/../../../target/nemotron3-nano-oracle"}
mkdir -p "$work_dir"
work_dir=$(CDPATH= cd -- "$work_dir" && pwd)
source_dir="$work_dir/source"
if [ ! -d "$source_dir" ]; then
    mkdir -p "$source_dir"
    tar xzf "$1" -C "$source_dir" --strip-components=1
fi
if [ -n "$(git -C "$source_dir" status --porcelain --untracked-files=normal -- src ggml include common 2>/dev/null || true)" ]; then
    echo "refusing a modified Oracle graph or backend" >&2
    exit 1
fi
cp "$script_dir/oracle.cpp" "$source_dir/examples/eval-callback/eval-callback.cpp"
arch_flags=""
if [ "$(uname -m)" = "aarch64" ]; then
    arch_flags="-march=armv8.2-a+dotprod"
fi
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
cmake -S "$source_dir" -B "$work_dir/build" \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_C_FLAGS=-ffp-contract=off -fno-builtin-sinf -fno-builtin-cosf $arch_flags $scalar_cflags" \
    "-DCMAKE_CXX_FLAGS=-ffp-contract=off -fno-builtin-sinf -fno-builtin-cosf $arch_flags $scalar_cflags" \
    $isa \
    -DGGML_NATIVE=OFF \
    -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_AVX512=OFF \
    -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_F32C=OFF \
    -DBUILD_SHARED_LIBS=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
    -DGGML_METAL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$work_dir/build" --target llama-eval-callback --parallel "${RMI_BUILD_JOBS:-8}"
echo "$work_dir/build/bin/llama-eval-callback"
