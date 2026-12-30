# WorldSeek-Embedding-Mini validation

Status: PASS (2026-12-23, Apple M4 macOS, CPU + Vulkan/MoltenVK, optimized build).

## Fixed inputs

- Text GGUF `WorldSeek-Embedding-Mini-mixed34.gguf`:
  `32111cd9a42699f278ea245f5c510a44896abf8e40abb1fdb4459c444a469731`, 173,860,064 B.
- mmproj GGUF `mmproj-WorldSeek-Embedding-Mini-mixed34.gguf`:
  `a2a544620f8c35f82b6e85a4a691847dd4d269275f24f3d798b2ba4a9c750419`, 109,176,448 B.
- Oracle text: llama.cpp `4fbc76dec` (`llama-server` + `--pooling mean`, L2 output).
- Oracle image / image+text: llama.cpp master `a1798caa4` / trunk `3d945ca`.
  The pinned `4fbc76dec` gemma4v image path differs from master by cosine 0.9888
  and is not used as the image oracle.
- Rust: `target/release-fast/rust-model-inference` (this branch).
- Image: `/tmp/ws_test.png` (768×512 synthetic), resized by mtmd
  `calc_size_preserved_ratio` to 48-aligned 768×528 → 176 soft tokens.

Reproduce with `tools/oracle/worldseek/README.md`: build the text server at
`4fbc76dec` and the image server at `a1798caa4`, then run
`compare_embedding.py --image ...`. The script now checks both image-only and
image+text (using `--image-prompt`, defaulting to the first text prompt).

## Measured

| Case | oracle vs rust cosine | max-abs | note |
|---|---|---|---|
| text `task: search result \| query: a cat lying on a keyboard` | 0.999430 | 0.004562 | pinned oracle; trunk oracle gives 0.999389 / 0.004509 |
| text `title: none \| text: the quick brown fox jumps over the lazy dog` | 0.999507 | 0.003609 | Q3_K/Q4_K lossy |
| text `task: question answering \| query: What is the capital of France?` | 0.999592 | 0.003401 | Q3_K/Q4_K lossy |
| text (zh) `中文测试：今天天气怎么样？` | 0.999461 | 0.004418 | Q3_K/Q4_K lossy |
| image-only | 0.999788 | 0.002839 | `gemma4v` tower, borrowed Q3_K/Q4_K weights |
| image + text (same prompt as row 1) | 0.999651 | 0.003547 | full multimodal path |

All vectors are L2-normalized (norm = 1.0) on both sides. The mixed
3/4-bit GGUF is lossy, so the contract is cosine ≥ 0.999 with max-abs on the
normalized vectors — not bitwise equality. Tokenization (incl. the
`[BOS] task:… : query: …[EOS]` layout and the `255999/258880/258882`
image placeholder literals) is exact and covered by `tests/worldseek.rs`.

The default aarch64 Q3_K NEON kernel keeps the scalar order bit for bit.
Setting `RMI_Q3K_NEON_DOTPROD=1` selects the llama.cpp-style dotprod path,
which applies the signed scale per 16-element span and rounds once per block;
that differs from the scalar-order AVX2 kernel and Vulkan shader by at most
one ULP in the float epilogue, so an opt-in dotprod run is validated by the
lossy cosine/max-abs contract rather than a bitwise claim. Q2_K/Q4_K/Q5_K/Q6_K
GPU↔CPU parity remains bitwise on the synthetic parity test.

The existing Google `gemma4-embedding` single-GGUF vision path shares
`cpu_attention` with this model. The pre-optimization strided layout and the
new head-major layout are compared bit for bit by
`head_major_attention_matches_pre_optimization_bits` (35 patches, 12 heads,
head_dim 64, 1/2/8 threads): 0 differing bits on the test host. No Google
checkpoint was available locally, so this synthetic bitwise comparison is the
regression evidence for that shared path.

Vulkan (MoltenVK on the same M4) against the master oracle:
text 0.999501 / max-abs 0.005442, image 0.999730 / 0.002990,
image+text 0.999583 / 0.003898. CPU vs Vulkan: text 0.999515,
image 0.999794, image+text 0.999602.

## Performance

See `performance.json` for the steady-state `/v1/embeddings` table (our CPU /
Vulkan / auto, native llama.cpp CPU / Metal). Headline on Apple M4:
CPU 33 ms text, 2.65 s image (768x512), 2.73 s image+text — about 4.5x faster
for images and 15x faster for text than the pre-optimization build.

The table was measured while the aarch64 Q3_K dotprod fast path was the
default. On the current tree the default is the bit-exact NEON kernel; set
`RMI_Q3K_NEON_DOTPROD=1` to reproduce those numbers (the opt-in dotprod path
uses llama.cpp's ARM grouping and is validated by the lossy cosine/max-abs
contract). No clean benchmark of the default bit-exact path was recorded yet.
