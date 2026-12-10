# PaddleOCR-VL-1.8 validation

Measured on 2026-12-10, Apple M4 / 16 GiB RAM, macOS 27.2.1 (26B131), Rust 1.100.1 `release-fast`, four compute threads unless noted. Vulkan Loader 1.4.363 and MoltenVK 1.4.2 ran on the M4 GPU. The CPU/F32 oracle was Transformers 5.25.0 with PyTorch 2.15.0, eager attention and KV cache enabled for generation. [Reproduction commands](README.md) · [Timing samples](performance.json)

## Checkpoint contract

- [ModelScope snapshot](https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8/files) `d3ae8884f5c465fbbc45b4ce6bf1639c3642bb89`. `model.safetensors` has 620 BF16 tensors and 1,917,255,968 bytes. [SHA-256 checks for weights, configuration and tokenizer](source.sha256)
- Both `config.model_type` and GGUF `general.architecture` are `paddleocr_vl`. GGUF embeds the processor, generation config, tokenizer JSON and template. The text tower has width 1024, 18 layers, 16 query heads, two KV heads, head size 128 and contiguous `[16,24,24]` temporal/height/width RoPE sections. The vision tower has 27 layers, width 1152, 16 heads, patch size 14 and a 2×2 spatial merge. [Pinned config](../../../src/models/paddleocr_vl/contract.json)
- Tensor shapes in source order include `visual.vision_model.embeddings.patch_embedding.weight` `[1152,3,14,14]`, `mlp_AR.linear_2.weight` `[1024,4608]`, `model.layers.0.self_attn.q_proj.weight` `[2048,1024]`, `model.layers.0.self_attn.k_proj.weight` `[256,1024]` and `lm_head.weight` `[103424,1024]`. The GGUF directory puts the contiguous input axis first. The converter checks all 620 names, shapes, types and source spans. The runtime validates the 608 used tensors. Packing-position and pooling-head tensors are preserved by the converter. [Tensor inventory and conversion](../../converter/paddleocr_vl/convert.py)
- The official template uses BOS 100273, image start/end 101305/101306, image placeholder 100295 and EOS 2. The processor expands one placeholder per merged patch. The ignored real-tokenizer test was run separately and matched the Transformers fixtures exactly, including mixed Unicode, whitespace and the media span. [Tokenizer inputs and expected IDs](tokenizer-fixture.json)

### GGUF artifacts

Hashes are for the final exports with unsigned `general.file_type` metadata. The initial OCR matrix used exports with the same tensor names, dimensions, types and byte-identical tensor payloads. The final Q4_K export was replayed end to end on strict Vulkan, and the final Q8_0 export on CPU with two threads. All JEV cells used the final exports. Packed rows that cannot hold a complete block, as well as biases, norms, patch convolution and learned positions, keep their original BF16 storage in quantized exports.

| Export | Bytes | Tensor storage | SHA-256 |
| --- | ---: | --- | --- |
| F32 | 3,845,602,624 | 620 F32 | `bfa855e6c0676c91b86df7c953763b613f95fde57fc481aa27dfc1f2801013bd` |
| F16 | 1,928,425,152 | 620 F16 | `589db9183f8978efd40355e63fa8ab658ab672e9e3a2d9c2dd36b5b37551627c` |
| BF16 | 1,928,425,152 | 620 BF16 | `fa697b0f76bc899e08ce7b1f56cb3063cf6cee22723d79dc7e58587fba155386` |
| Q8_0 | 1,197,143,232 | 268 Q8_0 + 352 BF16 | `e17103c75ce67dd9367e797946b7282a80c2d09c5b536faaa91ac791eeb6dffd` |
| Q4_0 | 807,126,208 | 268 Q4_0 + 352 BF16 | `30fa4954e4e505631b7ada3d17223235f3d81d4fb69171a5429f00d55f39e79b` |
| Q4_1 | 855,878,336 | 268 Q4_1 + 352 BF16 | `6b6effd6be63a66c76138758bb4cb1f9428f88a66efed94126848fec3732cc2d` |
| Q4_K | 1,220,357,824 | 130 Q4_K + 490 BF16 | `d191fa86191638f9fcc11e3054d008ed80e9d081de6cb374dbf03e4abf5db70c` |
| Q5_K | 1,281,928,896 | 130 Q5_K + 490 BF16 | `5737adcc768ae90e52251772153b3c165b94e790db9c7ea826e955a55cba1011` |
| Q6_K | 1,347,348,160 | 130 Q6_K + 490 BF16 | `017db0dbbac522bb1912d086e259f171590b89bbc1d69ad585f941575542dd8d` |

## OCR and JEV matrix

The invoice fixture is 448×252 (18×32 patches, 144 visual tokens, 157 prompt tokens). All rows exercise the vision tower, projector and decoder with F32 activations, accumulation and KV. Each row also exercises single-pass JEV both with and without the image. `original` refers to BF16 safetensors.

The acceptance gate requires exact prompt IDs, positions and greedy IDs, including EOS in the CLI trace. The maximum per-step relative RMSE (`||Rust − reference||₂ / ||reference||₂`) must be ≤ `0.003`, with cosine ≥ `0.99999`, for both the same-weight reference and device-vs-CPU runs. The quantized oracle uses `gguf-py` 0.19.0 to decode the weights into F32 for the official graph. JEV candidate probabilities must agree with the reference within `1e-4` and between frontends within `1e-6`. Floating-point and image resampling stages use tolerances.

`verify.py --http --stream` runs the CLI and sends the same image to `POST /v1/ocr/elements` twice. The CLI text matches the oracle. Both HTTP responses match the CLI text and token trace, and concatenated SSE deltas match the `done` event. `verify_jev.py` compares the CLI with `POST /v1/jev/score` and `POST /v1/jev/image`. JEV choices matched the respective oracle and actual CLI/HTTP candidate probabilities were identical for every row. [Commands and request parameters](README.md)

| Format | Policy | CLI IDs incl. EOS | HTTP OCR | OCR Vulkan submissions CLI / HTTP | OCR rRMSE vs oracle | OCR rRMSE vs CPU | JEV max absolute error |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 4.28e-6 | — | 9.54e-7 |
| Original | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.12e-6 | 3.60e-6 | 2.21e-6 |
| Original | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.71e-6 | 5.31e-6 | 2.21e-6 |
| F32 | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 5.08e-6 | — | 1.49e-6 |
| F32 | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.16e-6 | 2.89e-6 | 2.53e-6 |
| F32 | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.44e-6 | 5.11e-6 | 2.53e-6 |
| F16 | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 4.10e-6 | — | 1.27e-6 |
| F16 | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.12e-6 | 1.78e-6 | 4.25e-7 |
| F16 | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.12e-6 | 1.78e-6 | 4.25e-7 |
| BF16 | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 4.28e-6 | — | 9.54e-7 |
| BF16 | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.12e-6 | 3.60e-6 | 2.21e-6 |
| BF16 | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.71e-6 | 5.31e-6 | 2.21e-6 |
| Q8_0 | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 3.80e-6 | — | 7.90e-7 |
| Q8_0 | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.82e-6 | 2.41e-6 | 2.09e-7 |
| Q8_0 | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.82e-6 | 2.41e-6 | 2.09e-7 |
| Q4_0 | CPU | 17 exact | JSON/SSE exact | 0 / 0 | 6.99e-6 | — | 2.47e-6 |
| Q4_0 | Auto | 17 exact | JSON/SSE exact | 1044 / 2087 | 7.10e-6 | 3.78e-6 | 1.07e-6 |
| Q4_0 | Vulkan | 17 exact | JSON/SSE exact | 2196 / 4391 | 7.10e-6 | 3.78e-6 | 1.07e-6 |
| Q4_1 | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 5.50e-6 | — | 1.07e-6 |
| Q4_1 | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 8.28e-6 | 4.20e-6 | 8.05e-7 |
| Q4_1 | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 8.28e-6 | 4.20e-6 | 8.05e-7 |
| Q4_K | CPU | 17 exact | JSON/SSE exact | 0 / 0 | 7.79e-6 | — | 8.94e-7 |
| Q4_K | Auto | 17 exact | JSON/SSE exact | 1044 / 2087 | 5.57e-6 | 3.04e-6 | 5.96e-7 |
| Q4_K | Vulkan | 17 exact | JSON/SSE exact | 2196 / 4391 | 5.57e-6 | 3.04e-6 | 5.96e-7 |
| Q5_K | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 3.90e-6 | — | 1.25e-6 |
| Q5_K | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 3.54e-6 | 1.65e-6 | 6.04e-7 |
| Q5_K | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 3.54e-6 | 1.65e-6 | 6.04e-7 |
| Q6_K | CPU | 18 exact | JSON/SSE exact | 0 / 0 | 5.31e-6 | — | 1.01e-6 |
| Q6_K | Auto | 18 exact | JSON/SSE exact | 1063 / 2125 | 4.96e-6 | 2.90e-6 | 3.58e-7 |
| Q6_K | Vulkan | 18 exact | JSON/SSE exact | 2287 / 4573 | 4.96e-6 | 2.90e-6 | 3.58e-7 |

Every row is implemented and passed for CLI and HTTP. The original strict Vulkan OCR trace has 1,935 device linear calls and 351 device attention calls. The Auto trace has 711 device linear calls, 351 device attention calls and 1,224 CPU linear calls. All device rows exercised both kinds of device operators. The CPU rows recorded zero submissions. For JEV the device runs recorded 92 CLI submissions for text, 740 for image, and 831 in the HTTP process across both requests. Strict Vulkan used device projection and attention throughout these traces. The invoice matrix's maximum logit absolute error was `9.10e-5` and minimum cosine was `0.9999999999686`. The fixture with no resize had normalized pixel maximum absolute error `5.92e-8`.

The harness writes `report.json`, stdout/stderr, parity traces and raw HTTP JSON/SSE under its output directory. The recorded OCR cells came from `target/paddleocr-vl/results/f32-rope/<format>/<policy>/report.json` and the JEV cells from `results/jev/<format>/jev-<policy>.json`. Replays can write under `target/paddleocr-vl/replay/`. Model weights and raw traces stay local.

### Quantization changes relative to original

Compare PyTorch results against the original BF16 weights evaluated in F32. The first top-1 difference for Q4_0 and Q4_K is decision 9, where both turn `INVOICE 2026\nTotal: $42.50` into `INVOICE 2026 Total: $42.50`. Their token edit distance is 2 and character edit distance is 1. Distances are zero for the other exports on this fixture. Text JEV selected A at every precision. For image JEV the oracle assigns A probability 0.192 with the original weights, 0.630 with Q4_0 and 0.309 with Q4_K. The A/B choice flips only with Q4_0. These are fixture-level model outputs, and validation checks Rust's agreement with the oracle.

| GGUF | Max logit rRMSE vs original (through first divergence) | Token / character edit distance |
| --- | ---: | ---: |
| F32 | lossless widening of BF16 | 0 / 0 |
| F16 | 3.53e-6 | 0 / 0 |
| BF16 | unchanged payload | 0 / 0 |
| Q8_0 | 0.0457 | 0 / 0 |
| Q4_0 | 0.451 | 2 / 1 |
| Q4_1 | 0.720 | 0 / 0 |
| Q4_K | 0.467 | 2 / 1 |
| Q5_K | 0.265 | 0 / 0 |
| Q6_K | 0.134 | 0 / 0 |

### Other element tasks and interpolation

All rows below passed using the original BF16 checkpoint. CLI, HTTP JSON and device SSE matched the reference text and exact token IDs. CPU SSE was also checked for spotting and the invoice in the main matrix. The resized invoice fixture differed from Pillow by up to two uint8 levels (`0.00784319` after normalization), exceeding the initial one-level pixel diagnostic target. The harness regression bound is two levels and the resized case passed the same logit and token gates as the unresized invoice. The spotting fixture exercises the additional 2× Lanczos pass.

| Fixture | Exact IDs incl. EOS | Max logit rRMSE for CPU / Auto / Vulkan | Submissions CLI / HTTP for Auto and Vulkan | Output |
| --- | ---: | --- | --- | --- |
| `resize` | 18 | 7.05e-5 / 6.59e-5 / 6.85e-5 | 1063/2125 and 2287/4573 | Invoice with line break |
| `table` | 17 | 1.05e-5 / 5.79e-6 / 5.89e-6 | 1044/2087 and 2196/4391 | OTSL rows for Item/Qty, Apple/2 and Pear/5 |
| `formula` | 9 | 1.12e-5 / 1.14e-5 / 1.19e-5 | 892/1783 and 1468/2935 | `\[E=mc^{2}\]` |
| `chart` | 14 | 4.80e-6 / 4.60e-6 / 6.80e-6 | 987/1973 and 1923/3845 | Category/Value, A/2 and B/4 |
| `seal` | 4 | 4.73e-6 / 5.70e-6 / 6.71e-6 | 797/1593 and 1013/2025 | `APPROVED` |
| `spotting` | 21 | 3.36e-6 / 3.62e-6 / 5.82e-6 | 1120/2239 and 2560/5119 | `HELLO` and `WORLD` with eight location IDs each |

The model card's 1200×900 Chinese OCR image also passed with original weights. CPU and strict Vulkan matched 29/29 IDs including EOS, with the same 60×82 patch grid and 1,243 prompt tokens. HTTP JSON and SSE matched the CLI on both backends. Logit rRMSE against the oracle was `1.13e-4` on CPU and `1.41e-4` on Vulkan. Vulkan differed from CPU by `5.01e-5` rRMSE and recorded 7,586 CLI submissions and 15,171 across both HTTP requests. The normalized pixel difference was within two uint8 levels. For a replay, save the image as `ocr.png`, use its directory for `reference.py --inputs`, and pass `--max-tokens 48` to both scripts. The image SHA-256 is `1fe8bc3111a1b78ab49d931d1ff0f8728e5d1b77e914c8d10b6a55b94a97214b`. [Published image](https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/paddle_general_ocr_001.png)

The suite covers six fixed tasks and two additional OCR images. Cross-format coverage for tasks other than OCR and JEV, broad document benchmarks, full 131k context and other Vulkan drivers remain unverified. The shared loader also accepts Q2_K, Q3_K, IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS on compatible matrices. Those additional loader types lack real-checkpoint validation here. Page layout, reading order and PDF handling belong to the separate PaddleOCR pipeline. The deployed vision input is one image.

## Self-review and regressions

- The first numeric drift appeared at vision block 0. The initial RoPE helper rounded its intermediates to BF16 in a graph that uses F32. Both towers now use the shared F32 coefficient helper. The original CPU OCR maximum logit rRMSE dropped from `5.96e-3` to `4.28e-6`.
- Spotting's resize needed the horizontal Lanczos pass to clip into an intermediate 8-bit image before the vertical pass. On the spotting fixture, the maximum normalized pixel error fell from `0.172549` to `5.92e-8` and CPU logit rRMSE from `6.60e-3` to `3.36e-6`. The CPU, Auto and Vulkan reruns matched all 21 IDs.
- The CLI checks the PaddleOCR architecture before other task-mode dispatch. Both server entry points validate their flags before loading the graph. Strict Vulkan now checks the online attention capability at load. With a missing ICD, Auto ran CPU with zero submissions and strict Vulkan reported the missing driver in both CLI and server. CPU-only builds also rejected strict Vulkan.
- SSE reports worker errors to the stream. Replay checked PNG stdin, JSON and SSE equality, 400 for conflicting task/prompt, malformed images and invalid budgets, and 404 for incompatible routes. Converter tests require numeric `general.file_type`, preserve BF16 payloads and reject invalid spans or output overwrite.
- `cargo test --locked --profile release-fast --lib` passed 2,179 tests with 156 ignored (baseline 2,171 passed and 155 ignored). The original-tokenizer test, CLI integration in both CPU-only and Vulkan/parity builds, and two converter tests passed separately. The same nine binary targets were present in `cargo metadata` before and after. CI runs the local model, CLI and converter tests without weights.
- The only shared arithmetic moved was the existing JEV readout so both tokenizers could feed candidate logits into it. With Qwen3-0.6B Q8_0, the CPU CLI and HTTP choice, probabilities and all other response fields matched baseline exactly apart from elapsed time. The Qwen2.5 Q4_0 CLI result also matched, and both baseline and new HTTP builds returned the same existing 400 for the tested request. No other model implementation or kernel was edited.
