#!/bin/sh
set -eu

pin=749f688fcaa4c472ec034b08cb8a907c45cfaa02
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 LLAMA_CPP_CHECKOUT [BUILD_DIR]" >&2
    exit 2
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
llama_dir=$(CDPATH= cd -- "$1" && pwd)
build_dir=${2:-"$llama_dir/build-rmi-parity"}
actual=$(git -C "$llama_dir" rev-parse HEAD)
if [ "$actual" != "$pin" ]; then
    echo "llama.cpp must be pinned to $pin, got $actual" >&2
    exit 1
fi

patch="$script_dir/llama-scalar-trace.patch"
if git -C "$llama_dir" apply --check "$patch" 2>/dev/null; then
    git -C "$llama_dir" apply "$patch"
elif git -C "$llama_dir" apply --reverse --check "$patch" 2>/dev/null; then
    :
else
    echo "oracle patch neither applies cleanly nor is already applied" >&2
    exit 1
fi

# `RMI_ORACLE_SCALAR=1` turns the SSE2 layer off **in the source**.
#
# `-U__SSE2__` on the command line does NOT take that layer off: ggml's own
# headers include <emmintrin.h>, and the Intel intrinsics headers define
# `__SSE2__` themselves, so the `#elif defined(__SSE2__)` branches in
# vec.h / vec.cpp still compile in.  What they carry is the polynomial `exp`
# behind `ggml_v_silu` (so the SwiGLU product is not libm's `expf`) plus the
# vector-order reductions in `ggml_vec_cvar_f32` and `ggml_vec_soft_max_f32`.
# An x86-64 oracle that keeps them is an SSE2 oracle.
#
# Why this is opt-in rather than the default: the models verified against
# this script took their numbers against the SSE2 oracle, so switching the
# default would move their baseline.  The scalar mode is the *debugging*
# reference -- the one that matches this repository's `RMI_SCALAR=1` build,
# so a divergence can be attributed to the engine instead of to the oracle.
# `tools/oracle/nanbeige/build_oracle.sh` always builds the scalar one,
# because Nanbeige's own contract is a bit-exact comparison.
scalar_flags=""
case "${RMI_ORACLE_SCALAR:-0}" in
    1) scalar_flags="-DGGML_RMI_NO_SSE2" ;;
    0) ;;
    *) echo "RMI_ORACLE_SCALAR must be 0 or 1" >&2; exit 2 ;;
esac
python3 - "$llama_dir" "$scalar_flags" <<'PY'
import sys
from pathlib import Path

llama_dir = Path(sys.argv[1])
enable = len(sys.argv) > 2 and sys.argv[2]
for rel in ("ggml/src/ggml-cpu/vec.h", "ggml/src/ggml-cpu/vec.cpp"):
    path = llama_dir / rel
    text = path.read_text()
    marked = "(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))"
    if enable:
        if "GGML_RMI_NO_SSE2" in text:
            continue
        if "defined(__SSE2__)" not in text:
            raise SystemExit(f"{rel}: no __SSE2__ guard to switch off")
        text = text.replace("defined(__SSE2__)", marked)
    else:
        if marked not in text:
            continue
        text = text.replace(marked, "defined(__SSE2__)")
    path.write_text(text)
PY

# `GGML_NATIVE=OFF` on its own is NOT enough to get a scalar oracle.
#
# It only stops cmake from passing -march=native. It does not change ggml's own
# defaults, so at this pin:
#   * GGML_CPU_ALL_VARIANTS stays ON, which compiles a separate AVX2 / AVX512 /
#     FMA copy of every kernel and picks one at runtime, each with its own ISA
#     flags regardless of the baseline;
#   * GGML_AVX2 / GGML_FMA / GGML_F16C / GGML_AVX512* stay ON, so ggml's
#     `#if defined(__AVX2__)` branches in arch/x86/quants.c compile in and Q4_0
#     dots accumulate through `_mm256_fmadd_ps`.
#
# A "scalar" oracle built that way differs from the reference implementation by
# roughly 2 ULP per dot product, which is enough to move a greedy argmax. Every
# arch that claims bit-exact parity through this script has to turn these off
# explicitly. -ffp-contract=off additionally stops the compiler from fusing
# multiply-add in the scalar paths.
#
# SSE2 is the one layer a cmake flag cannot switch off: it is x86-64
# baseline. Under SSE2, `ggml_vec_cvar_f32` reduces the LayerNorm variance in
# f32 with a vector order and `ggml_vec_soft_max_f32` reduces the softmax
# denominator the same way, while their scalar fallbacks reduce in f64
# sequentially -- so an SSE2 oracle and a scalar oracle disagree by about
# one ULP on every normalized activation. That is exactly the layer
# `RMI_ORACLE_SCALAR=1` switches off in the source (see above).
cmake -S "$llama_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-U__ARM_NEON -U__ARM_NEON__ -U__SSE2__ $scalar_flags -ffp-contract=off" \
    -DCMAKE_CXX_FLAGS="-U__ARM_NEON -U__ARM_NEON__ -U__SSE2__ $scalar_flags -ffp-contract=off" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_ACCELERATE=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_CCACHE=OFF \
    -DGGML_LLAMAFILE=OFF \
    -DGGML_METAL=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_AVX=OFF \
    -DGGML_AVX2=OFF \
    -DGGML_FMA=OFF \
    -DGGML_F16C=OFF \
    -DGGML_AVX512=OFF \
    -DGGML_AVX512_VBMI=OFF \
    -DGGML_AVX512_VNNI=OFF \
    -DGGML_AVX512_BF16=OFF \
    -DGGML_AVX_VNNI=OFF \
    -DGGML_AMX=OFF \
    -DGGML_CPU_ALL_VARIANTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build_dir" --target llama-eval-callback --parallel "${RMI_BUILD_JOBS:-4}"

echo "$build_dir/bin/llama-eval-callback"
