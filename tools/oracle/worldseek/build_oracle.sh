#!/usr/bin/env bash
# Build the llama.cpp oracle for WorldSeek-Embedding-Mini's `gemma-embedding2`
# text GGUF + `clip` mmproj (gemma4v). llama.cpp commit 4fbc76dec is the first
# with `gemma-embedding2` support; the tree is fine for the server too.
set -euo pipefail

PIN="${1:-4fbc76dec}"
OUT="${2:-$PWD/build-oracle}"

if [ ! -d llama.cpp ]; then
  git clone https://github.com/ggml-org/llama.cpp llama.cpp
fi
git -C llama.cpp fetch origin "$PIN"
git -C llama.cpp checkout "$PIN"

cmake -S llama.cpp -B "$OUT" -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF
cmake --build "$OUT" --config Release -j"$(sysctl -n hw.ncpu)" \
  --target llama-server llama-embedding
echo "oracle build in $OUT"
