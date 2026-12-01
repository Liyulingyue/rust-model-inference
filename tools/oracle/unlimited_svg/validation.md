# Unlimited-SVG validation

The reference is fixed to ModelScope revision `7afd4592d56cfcf2a2a970afd4872567cfacf04f` and Baidu's public recipe at Git commit `576e8e6b0b5d81c3cd673707f9e1ae3bfb5b6050`. The checkpoint contains 2710 BF16 tensors including SAM positions `[1,64,64,768]`, CLIP positions `[257,1024]`, projector weights `[1280,2048]`, decoder Q/K/V/O `[1280,1280]`, and each MoE gate `[64,1280]`. The runtime interpolates the absolute and relative position grids for the 2048px image. Its prefix is BOS (0), 1057 copies of `<image>` (128815), then 125430 and 28. EOS is 1.

## Acceptance gates

- Exact prompt IDs, tensor shapes and normalized BF16 input pixels. Source hashes are checked before the oracle loads the model.
- For the same stored weights widened to F32 in PyTorch, SAM features, projected features and matched-context logits must meet relative RMSE ≤0.01 for BF16/F16/F32 and ≤0.06 for block formats. The cosine floor is `1 - relative_rmse_limit²`. These tolerances cover floating-point reductions across kernels. Report max absolute error and the first free-running token divergence separately.
- The raw output must contain a complete SVG. Rendering compared with the oracle must satisfy RGB RMSE ≤0.12 and foreground IoU ≥0.60. Float differences and SVG string differences can pass when the rendered task output meets both gates.

The comparison requires the pixel checkpoint on both sides and records the number of matched logit contexts. A comparison limited to prefill needs a teacher-forced run to cover decode. Teacher forcing checks that both sides used the same prior tokens and leaves the free-running SVG result to the separate generation run.

## Coverage

The expected matrix is original BF16 safetensors plus GGUF BF16, F16, F32, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K, each on CPU/Auto/strict Vulkan through CLI and HTTP. Vulkan coverage refers to a hybrid run with device Q/K/V/O projections. The official SVG recipe takes one global image and returns a complete document, so JEV, additional media, and SSE are outside that entry point.

## Observed on 2026-12-01

The ModelScope shard and reference sources passed SHA256 verification on Linux x86_64. The ROCm reference used PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, Transformers 4.46.3 and Pillow 12.2.0. The `shapes` fixture produced XML-valid SVG in 138 generated tokens in both F32 and BF16 reference runs. The measured vision/decoder times were 43.80 s / 15.34 s in F32 and 16.51 s / 8.86 s in BF16. These timings came from separate runs on the same host during setup.

The full checkpoint converted to BF16, F16, F32, Q8_0, Q4_0 and Q4_1 on that host. The Rust CLI and HTTP binaries built with `vulkan,parity-trace`. The SSH endpoint disconnected before a Rust checkpoint trace could be read back.

A subsequent Linux session downloaded the original BF16 shard directly from ModelScope and verified the same SHA256. Its 3,567,158,496-byte Q8_0 export had SHA256 `fd224342f776d464b9b79ab3ad2a88c9fe809ee2372c626f6220a83c85a621d6`. The runtime comparison results remained unavailable after the SSH connection closed.

Local tests verify explicit CLI/HTTP dispatch to the model validator, SVG boundary validation, the full 2048×2048 BF16 pixel SHA256 against Pillow/PyTorch, and the absolute/relative position interpolation fixtures. The preprocessing regression also checks Pillow's grayscale conversion, RGB channel conversion, alpha compositing, and transparency keys for 16-bit PNGs. The converter fixtures exercise every advertised output format.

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
