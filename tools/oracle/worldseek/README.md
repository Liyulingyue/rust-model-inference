# WorldSeek-Embedding-Mini oracle

Fixed inputs:

- Model cards / weights: https://modelscope.cn/models/WorldSeek-AI/WorldSeek-Embedding-Mini
- Text GGUF: `WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf`
  (`arch = gemma-embedding2`, 173,860,064 bytes)
- Vision mmproj: `WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf`
  (`arch = clip`, `projector_type = gemma4v`, 109,176,448 bytes)
- Oracle text: llama.cpp server (deterministic mean pooling, L2) at the commit
  under `build_oracle.sh` (default `4fbc76dec`, the embeddinggemma2 support
  commit #30054). Oracle image / image+text: llama.cpp master `a1798caa4` /
  trunk `3d945ca` — the pinned `4fbc76dec` gemma4v image path differs from
  master by cosine 0.9888, so it is not used for images. See `validation.md`
  for the exact numbers.

The model is the EmbeddingGemma-2 text+vision backbone with audio removed,
distilled into a mixed 3/4-bit format. The GGUF re-quantizes to Q3_K/Q4_K
(lossy), so alignment is numerical (cosine / max-abs / relative L2), not
bitwise; tokenization and the L2-normalized output contract are exact.

## Build / run the oracle

```sh
tools/oracle/worldseek/build_oracle.sh                 # text oracle: llama-server at 4fbc76dec
target/oracle/worldseek/build-4fbc76dec/bin/llama-server \
  -m /Volumes/ROG银-2T/llm_models/WorldSeek-Embedding-Mini/WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf \
  --mmproj /Volumes/ROG银-2T/llm_models/WorldSeek-Embedding-Mini/WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
  --embedding --pooling mean --image-max-tokens 280 -ngl 0 -c 2048 -np 1 \
  --flash-attn off --host 127.0.0.1 --port 18080

# image / image+text oracle: the validation numbers use master a1798caa4
tools/oracle/worldseek/build_oracle.sh a1798caa4 target/oracle/worldseek/build-image
target/oracle/worldseek/build-image/bin/llama-server ...
```

## Compare

```sh
python3 tools/oracle/worldseek/compare_embedding.py \
  --model <text.gguf> --mmproj <mmproj.gguf> \
  --image /tmp/ws_test.png \
  --cli target/release-fast/rust-model-inference
```

Text prompts cover `task:`/`title:` prefix conventions and non-ASCII text; with
`--image`, the script checks both image-only and image+text (using
`--image-prompt`, defaulting to the first text prompt). The CLI side must run
the same L2-normalized path (`gemma-embedding2` arch).

## Coverage notes

- Rust text path: `arch = gemma-embedding2` routes to
  `models::embeddinggemma2` with a llama.cpp-flavored config/tensor loader.
- Rust image path: `--embedding --mmproj <clip> --image` → the `gemma4v`
  vision tower (Q3_K/Q4_K projections, F16 patch/position/projection) +
  the text backbone with `[BOI, <image> × n, EOI]` soft-token slots.
- Image resize follows llama.cpp mtmd's `calc_size_preserved_ratio` (align to
  48, min 70 / max 280 soft tokens), not the HF `image_size()` used by the
  Google single-GGUF flavor.
- See `validation.md` for the recorded numbers and `performance.json` for
  wall-clock times.
