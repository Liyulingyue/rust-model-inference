#!/usr/bin/env bash
# Build the llama.cpp oracle for WorldSeek-Embedding-Mini's `gemma-embedding2`
# text GGUF + `clip` mmproj (gemma4v). llama.cpp commit 4fbc76dec is the first
# with `gemma-embedding2` support; the image oracle in validation.md uses
# a1798caa4, so the commit is selectable as the first argument.
#
# Usage: build_oracle.sh [LLAMA_PIN] [BUILD_DIR]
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

jobs="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
cmake -S "$SRC" -B "$OUT" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=OFF
cmake --build "$OUT" --config Release -j"$jobs" --target llama-server
echo "oracle server in $OUT/bin/llama-server"
