# WorldSeek-Embedding-Mini validation

Status: PASS (2026-12-22, Apple M4 macOS, CPU-only).

## Fixed inputs

- Text GGUF `WorldSeek-Embedding-Mini-mixed34.gguf`:
  `32111cd9a42699f278ea245f5c510a44896abf8e40abb1fdb4459c444a469731`, 173,860,064 B.
- mmproj GGUF `mmproj-WorldSeek-Embedding-Mini-mixed34.gguf`:
  `a2a544620f8c35f82b6e85a4a691847dd4d269275f24f3d798b2ba4a9c750419`, 109,176,448 B.
- Oracle: llama.cpp `4fbc76dec` / trunk `3d945ca`, `llama-server` + `--pooling mean`, L2 output.
- Rust: `target/release-fast/rust-model-inference` (this branch).
- Image: `/tmp/ws_test.png` (768×512 synthetic), resized by mtmd
  `calc_size_preserved_ratio` to 48-aligned 768×528 → 176 soft tokens.

## Measured

| Case | oracle vs rust cosine | max-abs | note |
|---|---|---|---|
| text `task: search result | query: a cat lying on a keyboard` | 0.999532 | 0.003680 | Q3_K/Q4_K lossy |
| text `title: none | text: the quick brown fox jumps over the lazy dog` | 0.999383 | 0.004686 | Q3_K/Q4_K lossy |
| text `task: question answering | query: What is the capital of France?` | 0.999607 | 0.003894 | Q3_K/Q4_K lossy |
| text (zh) `中文测试：今天天气怎么样？` | 0.999461 | 0.004697 | Q3_K/Q4_K lossy |
| image-only | 0.999895 | 0.001520 | `gemma4v` tower, F16 patch/pos |
| image + text (same prompt as row 1) | 0.999718 | 0.003107 | full multimodal path |

All vectors are L2-normalized (norm = 1.0) on both sides. The mixed
3/4-bit GGUF is lossy, so the contract is cosine ≥ 0.999 with max-abs on the
normalized vectors — not bitwise equality. Tokenization (incl. the
`[BOS] task:… : query: …[EOS]` layout and the `255999/258880/258882`
image placeholder literals) is exact and covered by `tests/worldseek.rs`.

## Performance

see `performance.json`.
