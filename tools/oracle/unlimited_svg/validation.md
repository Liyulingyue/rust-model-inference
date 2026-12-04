# Unlimited-SVG validation

The reference is fixed to ModelScope revision `7afd4592d56cfcf2a2a970afd4872567cfacf04f` and Baidu's public recipe at Git commit `576e8e6b0b5d81c3cd673707f9e1ae3bfb5b6050`. The checkpoint contains 2710 BF16 tensors including SAM positions `[1,64,64,768]`, CLIP positions `[257,1024]`, projector weights `[1280,2048]`, decoder Q/K/V/O `[1280,1280]`, and each MoE gate `[64,1280]`. The runtime interpolates the absolute and relative position grids for the 2048px image. Its prefix is BOS (0), 1057 copies of `<image>` (128815), then 125430 and 28. EOS is 1.

## Acceptance gates

- Exact prompt IDs, tensor shapes and normalized BF16 input pixels. Source hashes are checked before the oracle loads the model.
- For the same stored weights widened to F32 in PyTorch, SAM features, projected features and matched-context logits must meet relative RMSE ≤0.01 for BF16/F16/F32 and ≤0.06 for block formats. The cosine floor is `1 - relative_rmse_limit²`. These tolerances cover floating-point reductions across kernels. Report max absolute error and the first free-running token divergence separately.
- The raw output must contain a complete SVG. Rendering compared with the oracle must satisfy RGB RMSE ≤0.12 and foreground IoU ≥0.60. Float differences and SVG string differences can pass when the rendered task output meets both gates.

The comparison requires the pixel checkpoint on both sides and records the number of matched logit contexts. A comparison limited to prefill needs a teacher-forced run to cover decode. Teacher forcing checks that both sides used the same prior tokens and leaves the free-running SVG result to the separate generation run.

## Coverage

The format and transport matrix is original BF16 safetensors plus GGUF BF16, F16, F32, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K, each on CPU/Auto/strict Vulkan through CLI and HTTP. The December 2 matrix used hybrid Vulkan, first for decoder Q/K/V/O and then also for the SAM feed-forward projections. The current device-resident pipeline has real-weight coverage for original BF16 and GGUF Q8_0 on Apple M3 Max. The official SVG recipe takes one global image and returns a complete document, so JEV, additional media, and SSE are outside that entry point. [Performance records](../../../docs/develop/UNLIMITED_SVG.md)

## Observed on 2026-12-01

The ModelScope shard and reference sources passed SHA256 verification on Linux x86_64. The ROCm reference used PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, Transformers 4.46.3 and Pillow 12.2.0. The `shapes` fixture produced XML-valid SVG in 138 generated tokens in both F32 and BF16 reference runs. The measured vision/decoder times were 43.80 s / 15.34 s in F32 and 16.51 s / 8.86 s in BF16. These timings came from separate runs on the same host during setup.

The full checkpoint converted to BF16, F16, F32, Q8_0, Q4_0 and Q4_1 on that host. The Rust CLI and HTTP binaries built with `vulkan,parity-trace`. The SSH endpoint disconnected before a Rust checkpoint trace could be read back.

A subsequent Linux session downloaded the original BF16 shard directly from ModelScope and verified the same SHA256. Its 3,567,158,496-byte Q8_0 export had SHA256 `fd224342f776d464b9b79ab3ad2a88c9fe809ee2372c626f6220a83c85a621d6`. The runtime comparison results remained unavailable after the SSH connection closed.

Local tests verify explicit CLI/HTTP dispatch to the model validator, SVG boundary validation, the full 2048×2048 BF16 pixel SHA256 against Pillow/PyTorch, and the absolute/relative position interpolation fixtures. The preprocessing regression also checks Pillow's grayscale conversion, RGB channel conversion, alpha compositing, and transparency keys for 16-bit PNGs.

The standalone Python converter and comparator unit tests passed six cases before their removal in `9c111ba5e` during test-artifact cleanup. The converter tests covered every advertised export format. The [reproduction commands](README.md) exercise conversion and comparison with real checkpoints.

## Full-weight alignment on 2026-12-02 Asia/Shanghai

The Linux x86_64 host used an AMD EPYC 9334 and RADV NAVI31. The BF16 shard passed SHA256 after a direct ModelScope download. Rust ran the `shapes` fixture with `--compute cpu --threads 12 --max-tokens 384` using the prebuilt CLI whose SHA256 was `d387157a4f4e6d80fde7cdb232dd4dc22a2f02ca405e060cfa42a5cdbe6581c6`. The PyTorch reference ran on the same machine with F32 computation from the same BF16 weights.

| Check | Observed |
| --- | --- |
| Prompt IDs and normalized pixels | Exact |
| SAM output relative RMSE | 3.50e-6 |
| Projected vision output relative RMSE | 1.66e-5 |
| Logits across 16 matched contexts | Maximum relative RMSE 1.17e-4, minimum cosine 0.9999999932, maximum absolute error 0.002205 |
| Greedy token sequence | 138 of 138 tokens matched |
| SVG render | RGB RMSE 0, foreground IoU 1.0 |

Rust emitted the same SVG bytes as the PyTorch reference and finished in 22 min 44 s while other validation jobs shared the host. The PyTorch reference measured 8.27 s to load, 11.50 s for vision and 6.78 s for decoding.

The native server built from `f4b09b105` accepted the same image on `POST /v1/images/vectorizations` and returned HTTP 200 in 616.20 s. Invalid base64 and a zero token budget each returned HTTP 400. The HTTP trace matched all 138 greedy tokens and all 16 compared argmaxes. Its largest logit relative RMSE was 1.17e-4, and its SVG bytes matched the reference. The CPU HTTP server used 12 threads.

The prebuilt CLI passed strict Vulkan on RADV NAVI31 with eight threads. It matched all 138 greedy tokens and the SVG bytes, with maximum logit relative RMSE 1.17e-4 across 16 contexts. `RMI_COMPUTE_TRACE=1` reported 3,385 Vulkan submissions for decoder Q/K/V/O. The run shared the host with CPU builds and inference and took 2,253.16 s. The exact Linux build also rejected strict CLI execution with exit 1 and refused strict server startup with exit 2 when the Vulkan ICD was unavailable. Both errors named the missing Vulkan driver.

The exact Linux build passed all six original-BF16 CPU, Auto and strict Vulkan CLI/HTTP cases. The HTTP server returned 200 in 374.91 s in strict Vulkan mode and in 479.50 s in Auto mode. Both matched all 138 tokens and the reference render, with 3,385 and 73 device submissions respectively. With the Vulkan ICD unavailable, Auto CLI passed on the CPU in 680.43 s with eight threads during concurrent validation.

On the same host, the pinned Unlimited-OCR-2 checkpoint passed all 259 checkpoints in a single-page, eight-token CPU regression. The 43 vision checkpoints had maximum peak-relative error 8.98e-6 and the full run had maximum 1.40e-5. The build with the Unlimited-SVG weight-only changes repeated the 259-checkpoint pass and reproduced the text bytes. The generated input fixture had SHA256 `62fba328e8abc8dbaf62ee9a0f3fc9eab9fca677a4687514e9475875d7782131`.

## Q8_0 numerical investigation

The exported Q8_0 weights reproduced the earlier SHA256. The independently dequantized PyTorch reference produced the same 138 tokens and render as the original BF16-weight reference, with first-step logit relative RMSE 0.0467 between the two weight formats.

The first Rust Q8_0 run matched the reference render and tokens with relative RMSE 0.0654 for projected features and maximum 0.0932 for logits. Feeding the Rust SAM output into the reference CLIP and projector reproduced 0.0535 projected-feature error. Replaying 16 contexts with the same Rust visual features in both decoders still yielded maximum logit relative RMSE 0.1059. These two effects motivated the local opt-in to F32 activations for Unlimited-SVG packed-weight projections.

The Q8_0 Auto CLI rerun used the same GGUF and the same reference, with `--threads 10`. SAM and projected-feature relative RMSE fell to 3.64e-6 and 1.84e-5. Maximum logit relative RMSE across 16 contexts was 3.08e-5. All 138 tokens matched and the rendered SVG had RGB RMSE 0 and foreground IoU 1.0. RADV executed 73 submissions. The run took 458.13 s while other validation jobs shared the host.

The exact repaired build subsequently passed all six Q8_0 CLI/HTTP combinations. The largest relative RMSE across 16 logit contexts in both entry points was 3.02e-5 on CPU, 3.08e-5 on Auto and 2.92e-5 on strict Vulkan. All runs matched 138 tokens and the reference render. The strict Vulkan runs recorded 3,385 device submissions each.

The same build passed Q4_K strict Vulkan CLI using four threads and the same-format PyTorch reference. It matched all 136 tokens with zero rendering RMSE, maximum logit relative RMSE 5.77e-5 across 16 contexts, and 3,337 device submissions. The Q4_K file SHA256 was `9f182f74931a174af0cef9031fc9aa1f3acc023f4b3482ed43ed1f60d99101cc`.

## Post-review matrix on 2026-12-02 Asia/Shanghai

The Linux x86_64 validation used AMD EPYC 9334 and RADV NAVI31. The `release-fast` build used `vulkan,parity-trace` and the runtime source at `71a1964f9`. The `shapes` PNG had SHA256 `f8e3571c53d7d07089f310cac2f3513eec3b072384f825e41079678fb4432f1e`. The token budget was 384 and the KV cache was F32 in every case. The provisional matrix reused six original BF16 results from `f4b09b105`. The repaired runtime repeated those six runs and passed all 60 cases below.

Each elapsed-time cell gives two passing runs in CLI / HTTP order. The HTTP results measure the generation request after startup. Each server returned HTTP 200 for the valid request and HTTP 400 for invalid base64 and a zero token budget. CLI wall time includes process startup. The matrix ran under concurrent load. The serial runs provide the same-host performance comparison. [Serial measurements](../../../docs/develop/UNLIMITED_SVG.md)

| Stored weights | CPU CLI / HTTP (s) | Auto CLI / HTTP (s) | Strict Vulkan CLI / HTTP (s) | Max rel. RMSE, SAM / projection / logits | Greedy tokens matched | Auto / strict Vulkan submissions |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Original BF16 | 185.11 / 404.77 | 401.39 / 470.81 | 224.73 / 488.60 | 3.50e-6 / 1.66e-5 / 1.17e-4 | 138 / 138 | 73 / 3,385 |
| GGUF BF16 | 255.76 / 206.35 | 242.83 / 219.88 | 226.37 / 240.58 | 3.50e-6 / 1.66e-5 / 1.17e-4 | 138 / 138 | 73 / 3,385 |
| GGUF F16 | 233.09 / 227.88 | 224.51 / 226.62 | 228.58 / 237.35 | 2.78e-4 / 1.25e-3 / 2.16e-3 | 138 / 138 | 73 / 3,385 |
| GGUF F32 | 224.45 / 226.78 | 232.20 / 218.40 | 232.77 / 224.40 | 3.48e-6 / 1.65e-5 / 1.17e-4 | 138 / 138 | 73 / 3,385 |
| GGUF Q8_0 | 174.48 / 189.43 | 221.93 / 154.32 | 235.86 / 166.95 | 3.64e-6 / 1.84e-5 / 3.08e-5 | 138 / 138 | 73 / 3,385 |
| GGUF Q4_0 | 251.42 / 241.91 | 249.32 / 249.86 | 240.17 / 230.41 | 3.40e-6 / 1.69e-5 / 7.11e-5 | 136 / 136 | 73 / 3,337 |
| GGUF Q4_1 | 267.66 / 217.00 | 260.29 / 232.48 | 235.38 / 253.57 | 3.34e-6 / 1.78e-5 / 3.19e-5 | 140 / 140 | 73 / 3,433 |
| GGUF Q4_K | 234.03 / 229.96 | 241.47 / 240.81 | 443.66 / 237.67 | 3.43e-6 / 1.12e-5 / 5.83e-5 | 136 / 136 | 73 / 3,337 |
| GGUF Q5_K | 245.96 / 236.96 | 240.72 / 242.66 | 240.76 / 241.03 | 3.58e-6 / 2.22e-5 / 2.63e-5 | 138 / 138 | 73 / 3,385 |
| GGUF Q6_K | 257.33 / 257.77 | 256.65 / 258.33 | 248.69 / 242.09 | 3.53e-6 / 2.17e-5 / 2.85e-5 | 138 / 138 | 73 / 3,385 |

All 60 cases matched the reference prompt IDs and normalized pixels exactly, passed the RMSE and cosine gates across 16 matched logit contexts each, and had SVG-render RMSE 0 and foreground IoU 1.0 against the same stored weights in PyTorch. The minimum measured cosine across the SAM, projector and logit checkpoints was 0.9999977456 (GGUF F16). All CPU cases recorded zero submissions. Both Auto and strict Vulkan selected and submitted to RADV in each CLI and HTTP case. Remote per-case records are under `target/accept-f4/<format>/<mode>-<entry>/` for the GGUF files and `target/accept-final-original/safetensors/<mode>-<entry>/` for original BF16. Each contains `result.json`, `comparison.json` and `runtime.log`.

The separate cross-format comparison used the original BF16 reference render as the baseline. CPU CLI renders for GGUF BF16, F16, F32, Q8_0 and Q5_K matched the original render exactly. Q4_0 had RGB RMSE 0.0413 and foreground IoU 0.9766. Q4_1, Q4_K and Q6_K had RGB RMSE 0.00891, 0.00681 and 0.00825 respectively, with foreground IoU 1.0 in all three cases.

The separate `triangle` fixture passed Q8_0 Auto CLI with four threads and 73 Vulkan submissions. All 131 greedy tokens matched the same-format reference. Across 16 contexts the maximum logit relative RMSE was 2.18e-5, and the SVG render had RGB RMSE 0 and foreground IoU 1.0. The PNG SHA256 was `ae2ad9fad9381989aeb45bf32f4c9bbe538db94bd741c432bc2fd4d2a90776cb`. Its remote comparison is `target/accept-triangle/comparison.json`.

The exact export SHA256s can be checked from the model directory with `sha256sum -c`.

```text
f2d291e4d52ae169ff6d283560b607d1bdbd8814ed4e0c6967a730e245b3c89f  Unlimited-SVG.bf16.gguf
ceb4fc698e4b7139653443a4cb563b0c13afaa8438ebf27e18ef3fffddaec93e  Unlimited-SVG.f16.gguf
12dbaf14ded9a55dfe55df931c2bf3f1b2724ca390c1d82c25300518f5a1b4ae  Unlimited-SVG.f32.gguf
fd224342f776d464b9b79ab3ad2a88c9fe809ee2372c626f6220a83c85a621d6  Unlimited-SVG.q8_0.gguf
5a64ebf012436591e15d5d7239de7ec263f11cfcec4a37f848b82c013850ebb0  Unlimited-SVG.q4_0.gguf
a7a5b9ebad90fca970e4e4a5c30dbb3eae77e733f6258d89343460fc6b259316  Unlimited-SVG.q4_1.gguf
9f182f74931a174af0cef9031fc9aa1f3acc023f4b3482ed43ed1f60d99101cc  Unlimited-SVG.q4_k.gguf
21a95c8c3be130a1cdd3be14fe38b2565e87c347aeb230c4b20a61b018e24ef8  Unlimited-SVG.q5_k.gguf
eefb54167764ca8344c7379af82bc3e20359ed0fdb00f057542558eef321e341  Unlimited-SVG.q6_k.gguf
```

## Review and repository checks

The CLI and server use the same model implementation for preprocessing, loading and generation. The shared DeepEncoder keeps the 1024px Unlimited-OCR path. The packed-weight F32 activation mode is selected by Unlimited-SVG, and the common `Linear` constructor still selects the existing prepared path. The post-repair Unlimited-OCR-2 comparison exercised the shared code with real weights and reproduced the earlier output bytes.

The entry-point regression is `cargo test --locked --test unlimited_svg_cli`. It covers CLI dispatch, malformed, missing and zero token or context budgets, and valid explicit budgets. It also checks that server startup rejects a malformed `--max-context`.

The macOS arm64 `cargo test --locked --offline --lib` comparison used PR base `5412f7f868009608e088e5d1d33376504258ae8b`. The base had 1,899 passed, 12 failed and 129 ignored. The adaptation had 1,906 passed, 12 failed and 129 ignored. The failure names were identical across Qwen Drive's scalar fixture, the K-quant NEON tests and the RoPE bitwise tests. All four CLI integration tests passed. The two binaries passed `cargo check` with `vulkan,parity-trace`, and Cargo metadata reported the same nine binary targets as the base.

## SAM feed-forward projection offload

The runtime at `47018e89811ec7b3570af91f5c4100883f110c07` repeated 14 real-weight cases on AMD EPYC 9334 and RADV NAVI31 on December 2, 2026 (Asia/Shanghai). All cases used six threads and the same PyTorch reference and acceptance gates as above. Each recorded 384 SAM Vulkan projections, exact normalized pixels and prompt IDs, 16 matched logit contexts, and identical SVG renders with RMSE 0 and foreground IoU 1.0. Each HTTP case returned 200 for the valid image and 400 for invalid base64 and for a zero token budget.

| Weights | Mode and entry | Fixture | Max relative logit RMSE | Greedy tokens matched |
| --- | --- | --- | ---: | ---: |
| Original BF16 | Strict Vulkan CLI | `shapes` | 2.57e-5 | 138 / 138 |
| GGUF BF16 | Strict Vulkan CLI | `shapes` | 2.47e-5 | 138 / 138 |
| GGUF F16 | Strict Vulkan CLI | `shapes` | 1.74e-3 | 138 / 138 |
| GGUF F32 | Strict Vulkan CLI | `shapes` | 2.49e-5 | 138 / 138 |
| GGUF Q8_0 | Strict Vulkan CLI | `shapes` | 2.99e-5 | 138 / 138 |
| GGUF Q4_0 | Strict Vulkan CLI | `shapes` | 7.05e-5 | 136 / 136 |
| GGUF Q4_1 | Strict Vulkan CLI | `shapes` | 3.14e-5 | 140 / 140 |
| GGUF Q4_K | Strict Vulkan CLI | `shapes` | 5.62e-5 | 136 / 136 |
| GGUF Q5_K | Strict Vulkan CLI | `shapes` | 2.60e-5 | 138 / 138 |
| GGUF Q6_K | Strict Vulkan CLI | `shapes` | 2.86e-5 | 138 / 138 |
| Original BF16 | Auto HTTP | `shapes` | 2.50e-5 | 138 / 138 |
| GGUF Q8_0 | Auto HTTP | `shapes` | 2.92e-5 | 138 / 138 |
| GGUF Q4_K | Strict Vulkan HTTP | `shapes` | 5.62e-5 | 136 / 136 |
| GGUF Q8_0 | Auto CLI | `triangle` | 2.23e-5 | 131 / 131 |

The device unit test passed with a partial final batch, projection biases and a residual. Strict CLI with the Vulkan ICD unavailable returned exit 1. The shared Unlimited-OCR-2 CPU path passed all 259 checkpoints and reproduced the earlier text SHA256 `e96c1092fef687ba25bef5055c24af640e81826d5aaf8caca25f26afe6093343`. The four CLI integration tests passed, and the macOS full library suite repeated the same 12 failures as the baseline. Remote numerical records are under `target/usvg-opt/validate/`. [Performance measurements](../../../docs/develop/UNLIMITED_SVG.md)

## Fused SAM feed-forward validation on Apple M3 Max

The December 3, 2026 (Asia/Shanghai) runs used MoltenVK 1.4.2, eight threads and the `shapes` raster with PNG SHA256 `7dc630d6b4d49ec3319c71117ec82526d7e7e7d344570574408044bc44e39cab`. The local copy of the ModelScope checkpoint passed all pinned hashes, and the Q8_0 conversion reproduced the published export SHA256 above. The PyTorch 2.9.1 reference widened the same stored weights to F32 on CPU for each comparison.

| Stored weights | Mode and entry | Relative RMSE, SAM / projection / max logit | Max absolute logit error | Matched contexts | Greedy tokens matched |
| --- | --- | --- | ---: | ---: | ---: |
| Original BF16 | Strict Vulkan CLI at `c81042e52` | 3.86e-6 / 1.68e-5 / 2.44e-5 | 5.75e-4 | 16 | 138 / 138 |
| GGUF Q8_0 | Auto HTTP at `e224b0922` | 3.80e-6 / 2.01e-5 / 8.06e-5 | 2.70e-3 | 16 | 138 / 138 |

Both runs matched the prompt IDs and normalized pixels exactly. Both matched their respective reference SVG bytes, with render RMSE 0 and foreground IoU 1.0. The BF16 CLI executed 192 fused SAM batches, 24 decoder prefill projections and 3,312 single-token decoder projections on Vulkan. The Q8_0 HTTP request executed 192 fused SAM batches and 24 decoder prefill projections on Vulkan. The valid request returned 200 in 721.21 s with checkpoint tracing enabled. Invalid base64 and a zero token budget each returned 400.

The partial-final-batch SAM device test and two shared grouped linear tests passed on MoltenVK. After merging upstream, both model entry points remained in CLI help and the Tessera-only preview option rejected Unlimited-SVG. [Performance measurements](../../../docs/develop/UNLIMITED_SVG.md)

## Device-resident Vulkan validation on Apple M3 Max

The December 4, 2026 (Asia/Shanghai) runs used MoltenVK 1.4.2, `release-fast`, eight threads, the same `shapes` raster and the same-weight PyTorch references. Each case matched the prompt IDs and normalized pixels exactly. Both generated the full 138-token reference sequence and identical SVG bytes. The SVG render had RGB RMSE 0 and foreground IoU 1.0.

| Stored weights | Mode and entry | Relative RMSE, SAM / projection / max logit | Max absolute logit error | Matched contexts |
| --- | --- | ---: | ---: | ---: |
| Original BF16 | Strict Vulkan CLI | 2.23e-5 / 6.32e-5 / 4.85e-5 | 1.15e-3 | 16 |
| GGUF Q8_0 | Auto HTTP | 2.22e-5 / 6.28e-5 / 8.98e-5 | 1.89e-3 | 16 |

The Q8_0 HTTP request returned 200 in 186.16 s with parity tracing enabled. Invalid base64 and a zero token budget each returned 400. The full-weight matrix for the device-resident path is limited to these two cases. [Performance measurements](../../../docs/develop/UNLIMITED_SVG.md)

Seven Vulkan device tests passed on MoltenVK. They cover attention with partial tiles, window and convolution layouts, softmax routing and greedy selection, BF16/F16/Q8_0 selected experts, and the shared linear and Qwen3.5 MoE recorders. The focused host library run passed 22 tests and the SVG and OCR CLI runs passed four. Strict CLI execution with a missing ICD reported that no driver was available. The shader manifest, SPIR-V validation and reproducible compilation passed with the Ubuntu 26.04 CI toolchain.

## Maintainer review follow-up on 2026-12-04 Asia/Shanghai

The shared Vulkan baseline was upstream `03f0a60255cd19adf36f94e7a19e03aa6a992320`. Both builds used `release-fast`, `vulkan,parity-trace` and eight threads on Apple M3 Max with MoltenVK 1.4.2. Strict Vulkan selected the physical device on each run. The comparisons checked finite values, equal shapes and relative RMSE ≤ 1e-5. Aion also matched every greedy argmax and the emitted text. Both comparisons observed identical F32 bytes.

| Shared caller | Compared output | Maximum absolute error / relative RMSE | Vulkan submissions, baseline / PR |
| --- | --- | ---: | ---: |
| Qwen3-VL-2B-Instruct Q8_0 vision | 196 × 2,048 projected features and three DeepStack outputs of the same shape | 0 / 0 | 25 / 25 |
| Aion-1.0-Instruct-2.3B Q8_0 `WeightOnly` | Six logit vectors of 200,029 values, steps 47–52 | 0 / 0 | 847 / 847 |

The Qwen3 probe ran `models::qwen3::vision::VisionEncoder::encode_image` on a 448 × 448 RGB buffer with value `(i as f32 * 0.0021).sin() * 0.5 + 0.5` at index `i`. The official `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` had SHA256 `f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82`. `RUST_GPU_SUBMIT_TRACE=1` recorded the submissions.

Aion used `Aion-2.3B-Q8_0.gguf` with SHA256 `ab847849b5951c48bf21765e7271dba8ca12b4a65802fb062cedaec86bbc9655` and the prompt `List three primary colors, separated by commas.` Run the CLI with `--compute vulkan --temp 0 --max-tokens 8 --max-context 256 --kv-cache f32 --threads 8`, `RMI_COMPUTE_TRACE=1` and `RMI_PARITY_FILTER=aion.token_embd.output` with a fresh `RMI_PARITY_TRACE` file per build. Both runs emitted `red, blue, yellow` and logged Q8_0 in `WeightOnly` mode.

The original BF16 Unlimited-SVG strict-Vulkan CLI rerun matched the PyTorch reference prompt IDs, normalized pixels, all 138 greedy tokens and the complete SVG bytes. Relative RMSE was 2.23e-5 for SAM, 6.32e-5 for the visual projection and at most 4.85e-5 across 16 logit contexts. The SVG render had RMSE 0 and foreground IoU 1.0.
