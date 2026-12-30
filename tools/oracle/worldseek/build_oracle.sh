#!/usr/bin/env bash
# Build the llama.cpp oracle for WorldSeek-Embedding-Mini's `gemma-embedding2`
# text GGUF + `clip` mmproj (gemma4v). llama.cpp commit 4fbc76dec is the first
# with `gemma-embedding2` support; the image oracle in validation.md uses
# a1798caa4, so the commit is selectable as the first argument.
#
# Usage: build_oracle.sh [LLAMA_PIN] [BUILD_DIR]
#
# `RMI_ORACLE_SCALAR=1` builds a scalar oracle instead: ggml's SSE2 layer is
# switched off in the source and the vector backends come off the cmake line
# (`GGML_NATIVE=OFF` alone only drops `-march=native`). The switch and the
# flag set live in `tools/oracle/shared/scalar_oracle.sh` -- one place, so
# every builder builds the same scalar oracle. The default build keeps the
# SSE2 layer: it is the build the recorded cosine numbers in validation.md
# were taken against, and the WorldSeek contract on lossy mixed Q3_K/Q4_K
# weights is a cosine contract, not bit-exact.
set -euo pipefail

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PIN="${1:-4fbc76dec}"
OUT="${2:-$root_dir/target/oracle/worldseek/build-$PIN}"
SRC="${LLAMA_SRC:-$root_dir/target/oracle/worldseek/llama.cpp-$PIN}"

if [ ! -d "$SRC" ]; then
  mkdir -p "$(dirname "$SRC")"
  git clone https://github.com/ggml-org/llama.cpp "$SRC"
fi
if ! git -C "$SRC" rev-parse --verify --quiet "${PIN}^{commit}" >/dev/null; then
  git -C "$SRC" fetch origin
fi
git -C "$SRC" checkout --detach "$PIN"

scalar_cflags=
isa=
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
  scalar_flags=$(sh "$root_dir/tools/oracle/shared/scalar_oracle.sh" "$SRC" scalar)
  isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
  scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
  sh "$root_dir/tools/oracle/shared/scalar_oracle.sh" "$SRC" default
fi

jobs="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
cmake -S "$SRC" -B "$OUT" \
  -DCMAKE_C_FLAGS="$scalar_cflags" \
  -DCMAKE_CXX_FLAGS="$scalar_cflags" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=OFF \
  $isa
cmake --build "$OUT" --config Release -j"$jobs" --target llama-server
echo "oracle server in $OUT/bin/llama-server"
