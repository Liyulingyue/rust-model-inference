# PaddleOCR-VL-1.8 validation

The local replays used an Apple M4 with 16 GiB RAM, macOS 27.2.1 (26B131), Rust 1.100.1 `release-fast`, and four compute threads unless noted. Vulkan Loader 1.4.363 and MoltenVK 1.4.2 ran on the M4 GPU. The CPU/F32 oracle used Transformers 5.25.0, PyTorch 2.15.0, eager attention, and KV caching for generation. [December 11 results](#resident-vision-compact-readback-and-layer-local-kv-2026-12-11) · [Reproduction commands](README.md) · [Timing samples](performance.json)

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

## Baseline OCR and JEV matrix

These are the operator-by-operator results from 2026-12-10 and the control revision `e599825e7bd487b87bc102a2d84a335a12e3afab` for the resident decoder. In this baseline, the GPU ran projection and attention separately. Normalization, rotary application, and KV handling ran on the CPU between submissions.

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

The suite covers six fixed tasks and two additional OCR images. Cross-format coverage for tasks other than OCR and JEV, broad document benchmarks and full 131k context remain unverified. The shared loader also accepts Q2_K, Q3_K, IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS on compatible matrices. This model's converter emits only the nine formats listed above, so those types are not reachable for PaddleOCR-VL and have no checkpoint to validate against. Page layout, reading order and PDF handling belong to the separate PaddleOCR pipeline. The deployed vision input is one image.

An independent replay on a second vendor is on record: an NVIDIA shared-memory device (aarch64, 20 cores, 121 GiB, driver 580.173.02, Vulkan 1.4.312). All 92 oracle cells passed there -- CLI, HTTP JSON and HTTP SSE over CPU, Auto and strict Vulkan, across the nine weight formats and the eight fixtures -- with token IDs, positions and text exact against the same-weight Transformers 5.25.0 / PyTorch 2.15.0 F32 oracle and logit relative RMSE inside the `0.003` gate. The 24 JEV cells matched between CLI and HTTP, all nine GGUF exports reproduced byte-for-byte by SHA-256, and the 620 exported tensor names matched the 620 source tensors in both directions. The `--max-context 131072 --max-tokens 130915` path allocated `capacity=131071 kv_layout=per_layer` and completed; inference *at* the 131k limit is still unverified.

## Initial adaptation review and regressions

- The first numeric drift appeared at vision block 0. The initial RoPE helper rounded its intermediates to BF16 in a graph that uses F32. Both towers now use the shared F32 coefficient helper. The original CPU OCR maximum logit rRMSE dropped from `5.96e-3` to `4.28e-6`.
- Spotting's resize needed the horizontal Lanczos pass to clip into an intermediate 8-bit image before the vertical pass. On the spotting fixture, the maximum normalized pixel error fell from `0.172549` to `5.92e-8` and CPU logit rRMSE from `6.60e-3` to `3.36e-6`. The CPU, Auto and Vulkan reruns matched all 21 IDs.
- The CLI checks the PaddleOCR architecture before other task-mode dispatch. Both server entry points validate their flags before loading the graph. Strict Vulkan now checks the online attention capability at load. With a missing ICD, Auto ran CPU with zero submissions and strict Vulkan reported the missing driver in both CLI and server. CPU-only builds also rejected strict Vulkan.
- SSE reports worker errors to the stream. Replay checked PNG stdin, JSON and SSE equality, 400 for conflicting task/prompt, malformed images and invalid budgets, and 404 for incompatible routes. Converter tests require numeric `general.file_type`, preserve BF16 payloads and reject invalid spans or output overwrite.
- `cargo test --locked --profile release-fast --lib` passed 2,179 tests with 156 ignored (baseline 2,171 passed and 155 ignored). The original-tokenizer test, CLI integration in both CPU-only and Vulkan/parity builds, and two converter tests passed separately. The same nine binary targets were present in `cargo metadata` before and after. CI runs the local model, CLI and converter tests without weights.
- The only shared arithmetic moved was the existing JEV readout so both tokenizers could feed candidate logits into it. With Qwen3-0.6B Q8_0, the CPU CLI and HTTP choice, probabilities and all other response fields matched baseline exactly apart from elapsed time. The Qwen2.5 Q4_0 CLI result also matched, and both baseline and new HTTP builds returned the same existing 400 for the tested request. No other model implementation or kernel was edited.

## Resident Vulkan decoder, 2026-12-10

The 18 Ernie layers and vocabulary head now use the shared dense Vulkan recorder. Activations and F32 KV stay in the device arena. The CPU supplies the embeddings and the checkpoint's three-axis rotary coefficients, then reads the final row of logits for greedy selection or JEV. Prefill is split into chunks of up to 128 input rows. On the M4, floating projection weights use one submission per chunk or decode step. Packed weights use three submissions, with 8, 8 and 2 layers per submission. The same bounded split is used on other vendors. Image preprocessing runs on the CPU. Vision and the projector use the existing operator-by-operator path.

### Real-checkpoint alignment on Apple M4

The invoice uses the same prompt, image and numeric gates as the baseline. Each cell verifies exact prompt IDs, positions and generated IDs including EOS in the CLI. The JSON and SSE responses match the CLI. Each device trace must cover the entire prefill and every decode step independently in the CLI, JSON and SSE. CPU runs record zero Vulkan submissions. The table reports values in CPU / Auto / Vulkan order where there are three values.

| Weights | Exact OCR IDs incl. EOS | Logits rRMSE vs same-weight oracle | Device rRMSE vs CPU (Auto / Vulkan) | CLI Vulkan submissions (Auto / Vulkan) | JEV max absolute error |
| --- | ---: | --- | --- | --- | --- |
| Original BF16 | 18 | 4.28e-6 / 6.32e-6 / 6.32e-6 | 4.77e-6 / 4.77e-6 | 596 / 596 | 9.54e-7 / 1.19e-6 / 1.19e-6 |
| F32 | 18 | 5.08e-6 / 4.77e-6 / 4.77e-6 | 5.34e-6 / 5.34e-6 | 596 / 596 | 1.49e-6 / 1.61e-6 / 1.61e-6 |
| F16 | 18 | 4.10e-6 / 3.64e-6 / 3.64e-6 | 1.77e-6 / 1.77e-6 | 596 / 596 | 1.27e-6 / 4.54e-7 / 4.54e-7 |
| BF16 | 18 | 4.28e-6 / 6.32e-6 / 6.32e-6 | 4.77e-6 / 4.77e-6 | 596 / 596 | 9.54e-7 / 1.19e-6 / 1.19e-6 |
| Q8_0 | 18 | 3.80e-6 / 5.16e-6 / 5.16e-6 | 2.53e-6 / 2.53e-6 | 634 / 634 | 7.90e-7 / 3.58e-7 / 3.58e-7 |
| Q4_0 | 17 | 6.99e-6 / 8.27e-6 / 8.27e-6 | 3.58e-6 / 3.58e-6 | 631 / 631 | 2.47e-6 / 1.37e-6 / 1.37e-6 |
| Q4_1 | 18 | 5.50e-6 / 7.79e-6 / 7.79e-6 | 3.52e-6 / 3.52e-6 | 634 / 634 | 1.07e-6 / 2.68e-7 / 2.68e-7 |
| Q4_K | 17 | 7.79e-6 / 5.17e-6 / 5.17e-6 | 3.61e-6 / 3.61e-6 | 631 / 631 | 8.94e-7 / 4.17e-7 / 4.17e-7 |
| Q5_K | 18 | 3.90e-6 / 3.31e-6 / 3.31e-6 | 1.72e-6 / 1.72e-6 | 634 / 634 | 1.25e-6 / 7.53e-7 / 7.53e-7 |
| Q6_K | 18 | 5.31e-6 / 4.87e-6 / 4.87e-6 | 2.99e-6 / 2.99e-6 | 634 / 634 | 1.01e-6 / 5.66e-7 / 5.66e-7 |

The 30 OCR cells passed. The maximum logit absolute error was `9.07e-5` and the minimum cosine was `0.9999999999661`. Q4_0 and Q4_K still replace the invoice line break with a space, as in their respective quantized references. The original strict CLI run split the 157 prompt tokens into 128 and 29, then submitted once for each of 17 decode steps. Whole-request submissions dropped from 2,287 to 596. The server recorded 1,191 across JSON and SSE, with the decoder reused for SSE. The starting Vulkan context warmup accounts for the extra submission in the CLI and in the combined server count.

All 30 JEV cells passed on both the text and image fixtures. CLI and HTTP probabilities were identical. The largest reference error was `2.47e-6`. The invoice and JEV reports were recorded under `target/paddleocr-vl/resident/matrix/ocr/<format>/<policy>/report.json` and `target/paddleocr-vl/resident/matrix/jev/<format>/jev-<policy>.json`. After fixing mapped-logit synchronization and merging upstream `5653eda`, strict Vulkan replays with original BF16 and Q4_K reproduced the OCR metrics and traces. Original-weight text and image JEV replays also matched in Auto and strict Vulkan on the merged build.

Original-weight replays of the six synthetic fixtures passed in 18 combinations. CLI, JSON and SSE matched the reference output. Values for the two device policies were identical in this table. Spotting matched all location IDs, and the resized invoice remained within two uint8 pixel levels.

| Fixture | Exact IDs incl. EOS | Logits rRMSE (CPU / Auto / Vulkan) | Device submissions (CLI / JSON and SSE combined) |
| --- | ---: | --- | ---: |
| `resize` | 18 | 7.05e-5 / 6.43e-5 / 6.43e-5 | 596 / 1191 |
| `table` | 17 | 1.05e-5 / 7.12e-6 / 7.12e-6 | 595 / 1189 |
| `formula` | 9 | 1.12e-5 / 1.21e-5 / 1.21e-5 | 587 / 1173 |
| `chart` | 14 | 4.80e-6 / 6.51e-6 / 6.51e-6 | 592 / 1183 |
| `seal` | 4 | 4.73e-6 / 7.64e-6 / 7.64e-6 | 582 / 1163 |
| `spotting` | 21 | 3.36e-6 / 4.04e-6 / 4.04e-6 | 599 / 1197 |

The model card's 1200×900 image passed on the merged build in CPU, Auto and strict Vulkan. All three matched 29 IDs including EOS in CLI, with matching JSON and SSE results. The 1,243 input tokens used 10 prefill chunks on the device. The logits rRMSE was `1.13e-4` on CPU and `1.39e-4` on both device policies. Device-vs-CPU rRMSE was `5.02e-5`. Strict Vulkan submission counts fell from 7,586 to 4,337 for the CLI and from 15,171 to 8,673 across the two HTTP requests.

### Timing on Apple M4

The paired trial ran on the local M4 with the original BF16 checkpoint, one 448×252 invoice, four CPU threads and `release-fast`, with tracing disabled. It measured the resident path before the final mapped-readback barrier and the upstream merge. CLI measurements include startup and model loading. SSE measurements start after `/health`. The first request includes decoder setup and weight upload, and subsequent requests reuse these allocations when capacity allows. Values below are seconds. [Raw samples and control commit](performance.json)

| Policy | CLI median before → resident | First SSE request before → resident | Subsequent SSE median before → resident |
| --- | ---: | ---: | ---: |
| CPU | 13.73 → 12.50 | 13.68 → 10.33 | 13.77 → 7.89 |
| Auto | 14.17 → 13.58 | 20.60 → 20.87 | 20.12 → 12.49 |
| Strict Vulkan | 15.00 → 13.10 | 19.25 → 18.02 | 18.37 → 10.87 |
| Transformers CPU/F32 | 10.71 | — | — |

Strict Vulkan latency fell by 13% for the CLI and 41% for subsequent SSE requests in this trial. CPU had the lowest warmed request latency on this fixture. Background work and swapping varied during the trial, including in the CPU control. The figures apply to this paired run. Startup and weight upload remain in cold requests. The vision linear and attention operators still exchange their activations through host buffers. The CPU also reads back a 103,424-element logits vector for each greedy decision. The benchmark captures first-delta time and subsequent streaming time separately. These phases include frontend work and are not isolated GPU kernel timings.

### Review, recovery and regression checks

- The mixed-format test exercises split Q/K/V and gate/up bindings through all 18 layers and compares single-chunk prefill with chunked prefill after logical reset. Review fixed descriptor capacity for this case and removed unused attention-score storage. Weight transposition preserves the original bytes, including unaligned views.
- On discrete GPUs the new arena uses device-local allocation with staging for embeddings, rotary coefficients and logits. The M4 uses mapped unified memory. The readback path uses an explicit device-to-host barrier. Each head dispatch starts with a NaN sentinel so stale logits from a missing write are rejected.
- The original-weight failure-injection test covers a failed prefill after one completed chunk and a failed decode after valid prefill. Auto discards the decoder arena and replays accepted embeddings and positions in bounded CPU chunks. Strict Vulkan reports the device error. Missing-ICD Auto also ran both CLI and HTTP on CPU with zero submissions. Both strict entry points rejected the missing driver. Queue recovery uses the existing device-idle handling.
- The legacy dense launch policy and KV readback are retained for Qwen3, Qwen3-VL and Llama-family callers. Real Qwen3-0.6B Q8_0 with F16 KV gave the same CLI text and HTTP choices and usage on CPU and strict Vulkan before and after. Qwen2.5-0.5B Q4_0 CLI CPU results and strict-mode rejection also matched. The two Llama dense synthetic device tests passed. Real-weight Llama and Qwen3-VL replays were not part of this run.
- The resident build's Vulkan/parity-trace library suite had 2,346 passes, 8 failures and 358 ignored tests. The same-host control had 2,345 passes, 8 failures and 356 ignored tests. The failure names match across Z-Image, Gemma4, Qwen3 and Nemotron-H. Three explicitly selected ignored Qwen3 tests request the aligned tier and fail on both builds because MoltenVK lacks `shaderFloat64`. New resident tests, the real-tokenizer check and converter tests passed. Cargo metadata still lists nine binaries.

At this revision, physical discrete-GPU execution, full 131k context, and formats outside the matrix were unverified. Strict mode checked for online attention and adequate storage-buffer limits, including for the vocabulary head and the combined KV arena.

## Resident vision, compact readback, and layer-local KV, 2026-12-11

The 27 SigLIP blocks and 2×2 projector run in one device arena across batches of one to three visual blocks. The scheduler uses three blocks per batch at 576 patches and one block at 4,920 patches. The server reuses immutable uploads and scratch across image sizes that fit the arena. The CPU handles image preprocessing, computes rotary coefficients and token embeddings, and copies the projector output into the decoder input. Decoder prefill uses chunks of up to 128 input tokens. The device performs vocabulary projection and top-1 selection, and the CPU reads one token ID and handles streaming. Intermediate prefill chunks request no head readback. JEV and explicitly enabled logit diagnostics still read full logits.

### Invoice OCR and JEV

Original BF16 and the nine final GGUFs passed all 30 invoice OCR and 30 text/image JEV cells across CPU, Auto, and strict Vulkan. Each OCR cell compared CLI prompt IDs, three-axis positions, output IDs including EOS, and text with the same-weight oracle. GPU cells compared both logits and compact CLI runs, verified the actual vision and decoder backend for each request, and checked that JSON and SSE matched the CLI. Float activations, accumulation and KV use F32. Resampling and the float and quantized paths use the original tolerance gates above. The GGUF reference independently decodes each packed weight with `gguf-py` before running the unchanged Transformers graph.

| Format | Exact OCR IDs incl. EOS | OCR rRMSE vs oracle CPU / Auto / Vulkan | CLI submissions (Apple M4) CPU / Auto / Vulkan | JEV max abs error CPU / Auto / Vulkan |
| --- | ---: | --- | --- | --- |
| Original BF16 | 18 | 4.28e-6 / 7.10e-6 / 7.10e-6 | 0 / 29 / 29 | 9.54e-7 / 7.75e-7 / 7.75e-7 |
| F32 | 18 | 5.08e-6 / 4.88e-6 / 4.88e-6 | 0 / 29 / 29 | 1.49e-6 / 7.75e-7 / 7.75e-7 |
| F16 | 18 | 4.10e-6 / 4.26e-6 / 4.26e-6 | 0 / 29 / 29 | 1.27e-6 / 4.54e-7 / 4.54e-7 |
| BF16 | 18 | 4.28e-6 / 7.10e-6 / 7.10e-6 | 0 / 29 / 29 | 9.54e-7 / 7.75e-7 / 7.75e-7 |
| Q8_0 | 18 | 3.80e-6 / 5.14e-6 / 5.14e-6 | 0 / 67 / 67 | 7.90e-7 / 1.79e-7 / 1.79e-7 |
| Q4_0 | 17 | 6.99e-6 / 7.16e-6 / 7.16e-6 | 0 / 64 / 64 | 2.47e-6 / 1.07e-6 / 1.07e-6 |
| Q4_1 | 18 | 5.50e-6 / 8.88e-6 / 8.88e-6 | 0 / 67 / 67 | 1.07e-6 / 5.66e-7 / 5.66e-7 |
| Q4_K | 17 | 7.79e-6 / 4.61e-6 / 4.61e-6 | 0 / 64 / 64 | 8.94e-7 / 1.56e-7 / 1.56e-7 |
| Q5_K | 18 | 3.90e-6 / 3.55e-6 / 3.55e-6 | 0 / 67 / 67 | 1.25e-6 / 7.75e-7 / 7.75e-7 |
| Q6_K | 18 | 5.31e-6 / 4.74e-6 / 4.74e-6 | 0 / 67 / 67 | 1.01e-6 / 7.15e-7 / 7.15e-7 |

The submission column is an Apple M4 reading. `dense_resident_batch_layers` in `src/vulkan.rs` gives the Apple vendor id one submission per chunk for floating-point projections, while every other vendor splits the same 18 layers into 8/8/2 and submits three times per chunk. On an NVIDIA shared-memory device (driver 580.173.02, Vulkan 1.4.312) the invoice run records 67 submissions instead of 29, and the model-card image records 142 instead of 66. The prompt IDs, positions, logits and generated IDs are unchanged.

The invoice logits had maximum absolute error `1.13e-4`, minimum cosine `0.9999999999627`, and maximum device-vs-CPU rRMSE `7.54e-6`. CLI and HTTP JEV candidate probabilities were identical. Q4_0 and Q4_K reproduced their oracle's replacement of the invoice line break with a space. The image JEV choice switched from B at original precision to A with Q4_0, following the same-weight reference. This measures implementation parity on fixed samples.

### Extended element fixtures

All 57 supplemental cases passed the same logits tolerance and exact token and position checks, with matching CLI, HTTP JSON, and HTTP SSE output. The table gives the number of decisions and maximum same-weight rRMSE across CPU, Auto, and strict Vulkan in each cell. The decision count includes EOS when reached.

| Fixture | Original BF16 | Q4_K | Q8_0 |
| --- | --- | --- | --- |
| Resized invoice | 18 / `7.05e-5` | 17 / `7.22e-5` | 18 / `6.98e-5` |
| Table | 17 / `1.05e-5` | 17 / `7.69e-6` | 17 / `1.41e-5` |
| Formula | 9 / `1.14e-5` | 9 / `9.24e-6` | 9 / `8.51e-6` |
| Chart | 14 / `7.21e-6` | 24 (length limit) / `9.33e-6` | 14 / `5.19e-6` |
| Seal | 4 / `5.73e-6` | 6 / `6.88e-6` | 4 / `6.01e-6` |
| Spotting | 21 / `4.15e-6` | 21 / `4.61e-6` | 21 / `2.48e-6` |
| Model card OCR | 29 / `1.33e-4` | Unverified | Unverified |

The model card image used 1,243 prompt tokens. Its strict Vulkan CLI run used 66 submissions, down from 4,337 with the previous resident decoder. Its device-vs-CPU rRMSE was `4.58e-5`.

Q4_K differed from the original BF16 oracle in four fixtures. It replaced the resized invoice's line break with a space at decision 9, added empty table rows to the chart and reached the 24-token limit (first difference at decision 14), added two trailing newlines to the seal (decision 4), and changed six location IDs in spotting (first difference at decision 4). The Q4_K runs reproduced the Q4_K oracle in all four cases. Table and formula matched the original as well. Q8_0 reproduced the original output IDs on all six synthetic fixtures.

### Vision diagnostics and cache reuse

An original-weight diagnostic compared 31 CPU and Vulkan checkpoints from patch embedding through the projector. The maximum checkpoint rRMSE was `1.47e-5` at block 20 (zero-based). Projector rRMSE was `1.11e-5`. A single HTTP process served image grids of 576, 4,920, then 576 patches. The vision graph uploaded its 165 matrices once, submitted 9, 27, then 9 batches, and matched the same-weight first decision for each image.

### Context and failure handling

- The M4 reports `maxStorageBufferRange = 4,294,967,295`. At 131,072 slots the 18 layers need 36 K or V planes of 128 MiB each, 4.5 GiB in total. The runtime switches from a single arena to per-layer buffers when the combined arena exceeds the device's descriptor range. Integrated Vulkan devices can allocate the planes from shader-addressable host memory. The external and in-arena paths share the narrow online attention shader body and F32 KV arithmetic.
- Original BF16 with `--max-context 131072 --max-tokens 130915` allocated 131,071 slots in the per-layer layout. The short fixture reached EOS after 18 decisions and wrote 174 cache rows. CLI, JSON, and SSE matched the reference. The HTTP test verified allocation reuse and both device readback modes. A synthetic device test reaches the last slot of a small cache, then compares a changed, shorter prefix after logical reset. The separate 2,079-token real prefill and five subsequent decode steps matched all six emitted IDs in CPU and strict Vulkan, with maximum oracle logits rRMSE `4.24e-5` and matching JSON and SSE. Inference near the full 131k length and discrete GPU execution remain unverified.
- With an unavailable ICD, Auto replayed the original invoice, matched the reference in CLI, JSON, and SSE, and recorded zero device submissions. Strict CLI and server both reported the missing driver. A hardware failure-injection test covers compact generation with a partially completed prefill and a failed decode. Auto rebuilds CPU state and strict Vulkan surfaces device errors.

### Timing and review

Strict Vulkan reduced the original invoice's CLI submissions from 596 to 29 on the M4, comprising nine visual batches, two prefill chunks, 17 decoder steps, and one device initialization. Compact generation reduced each decision's host readback from 413,696 bytes to four bytes. The paired tests compared `0689f869` and `843cae9` before the upstream merge. Each policy used three CLI trials and three warmed SSE trials after the first request. In the repeat below, the one-minute load average moved from 2.98 to 19.37, and swap use stayed near 480 MiB. [Raw samples](performance.json)

| Policy | CLI median before → after | Warm SSE median before → after |
| --- | ---: | ---: |
| CPU | 6.94 → 6.98 s | 6.97 → 6.96 s |
| Auto | 4.77 → 3.36 s | 6.21 → 2.66 s |
| Strict Vulkan | 4.72 → 3.24 s | 6.42 → 2.65 s |
| Transformers CPU/F32 | 4.71 s | — |

The table above is an Apple M4 reading. A second vendor was measured on an NVIDIA shared-memory device (20 aarch64 cores, 121 GiB, driver 580.173.02, Vulkan 1.4.312) with the same original BF16 checkpoint. There the strict Vulkan CLI median was 2.70 s for the 448×252 invoice and 10.77 s for the 1200×900 model card, against 5.54 s and 119.7 s for the CPU at four threads. A resident server answered the same two images in 0.956 s and 9.03 s over warm SSE, against 4.81 s and 134.4 s for the CPU; the large-image CPU requests spread over 119.7–147.0 s because the host was shared. Peak RSS was 1.73 GiB on the CPU path and 3.67 GiB on the Vulkan path. These are not comparable with the M4 numbers above, because the submission counts differ by vendor; both sets are kept in [performance.json](performance.json).

With strict Vulkan the warmed time to first SSE text fell from 5.14 to 1.50 seconds, and the median for the subsequent stream fell from 1.28 to 1.15 seconds. The updated CPU build took 6.57 and 0.40 seconds for the same phases. Each Vulkan decode step synchronizes with the CPU. In the first paired run, concurrent compilation and inference drove the load average near 40, with 6–7 GiB of swap in use. Strict Vulkan measured 26.45 → 22.58 seconds CLI and 34.74 → 16.49 seconds warm SSE. The CPU CLI medians also varied by 25 seconds under that load. The raw file preserves both paired trials and the earlier control-only run.

- Review fixed F16 weight-only validation for input widths with a partial compute tile, including the 588-value patch projection. The prepared F16 dot-product constraint remains in its own mode. A geometry test compares GPU interpolated positions with CPU using tolerance and compares the pure 2×2 rearrangement exactly.
- The top-1 reduction reuses the existing `usvg_argmax` kernel. The test measures the actual readback counter, checks that ties select the lowest ID, and checks rejection of NaN and infinity. The new output word starts with a sentinel every step to detect a missed write. The cache layout gate checks the allocated capacity and strategy on all relevant entry points.
- The oracle now checks logits shape and the number of compared steps against the generated IDs. A deliberately truncated trace is rejected. All 30 invoice traces, 18 synthetic task traces, the two long-input traces, the capacity test and the CPU fallback passed the complete-row gate on saved data.
- After merging upstream `7bdd510`, the original BF16 and Q4_K invoice reruns reproduced the same IDs and metrics on all three policies. Original BF16 JEV and the strict Vulkan 131,071-slot capacity replay also passed. Qwen3-0.6B Q8_0 CPU and strict CLI and HTTP matched the control. Qwen2.5-0.5B Q4_0 CLI output and status matched, including the existing strict device rejection.
- The merged `vulkan,parity-trace` library suite finished with 2,385 passed, 8 failed, and 381 ignored. The same-host `0689f869` control had 2,351 passed, 8 failed, and 359 ignored. The eight failing test names match across Z-Image, Gemma4, Qwen3, and Nemotron-H. The count is host specific: on an aarch64 host with an NVIDIA shared-memory device the same suite reports 2,378 passed, 9 failed and 380 ignored, because the yue2 and rope bit-exact cases fail there as well. Those nine names are identical on the `43643567` base, so they are not caused by this branch. All 15 selected tests on the merged build passed, including CLI validation, the real tokenizer, device failure recovery, compact readback, and per-layer KV. The CPU-only library and binary check, the two converter tests, and the nine-binary metadata comparison passed.
- The four changed SPIR-V modules rebuilt with both glslang 15.1 and 16.7 and passed validation. The local whole-repository shader check stopped at `sophon_audio.spv` with glslang 15.1 and the local SPIR-V optimizer, and at `nemotron_moe_route.spv` with glslang 16.7. Both mismatches also occurred on the same-host control.

Local evidence is under `target/paddleocr-vl/followup/`. Invoice reports are in `matrix/ocr/<format>/<policy>/report.json`, with `cli`, `cli_compact`, and `http_by_mode` fields. Extended fixtures are in `matrix/tasks/<format>/<fixture>/<policy>/report.json` and JEV reports are in `matrix/jev/<format>/jev-<policy>.json`. Vision evidence is in `vision-trace/metrics.json` and `vision-reuse/report.json`. Context and fallback reports are in `max-context-final/`, `long/` and `fallback-final/`. The invoice and JEV matrices used the in-arena build before the final external-KV change. The capacity, long-input, and missing-ICD checks used the reviewed build. The final integration replays are under `merged-replay/`.

The delivery scope is single-image element recognition and JEV. Whole-page layout, reading order, PDF handling, and multi-image batches are outside that scope. The additional K and IQ types listed in the baseline section still lack real-weight replays. Fixed fixtures cover implementation parity. Broader OCR accuracy and inference near the context limit remain unverified; the second-driver replay is recorded in the baseline section above.
