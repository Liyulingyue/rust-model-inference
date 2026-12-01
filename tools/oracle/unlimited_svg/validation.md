# Unlimited-SVG validation

The reference is fixed to ModelScope revision `7afd4592d56cfcf2a2a970afd4872567cfacf04f` and Baidu's public recipe at Git commit `576e8e6b0b5d81c3cd673707f9e1ae3bfb5b6050`. The checkpoint contains 2710 BF16 tensors including SAM positions `[1,64,64,768]`, CLIP positions `[257,1024]`, projector weights `[1280,2048]`, decoder Q/K/V/O `[1280,1280]`, and each MoE gate `[64,1280]`. The runtime interpolates the absolute and relative position grids for the 2048px image. Its prefix is BOS (0), 1057 copies of `<image>` (128815), then 125430 and 28. EOS is 1.

## Acceptance gates

- Exact prompt IDs, tensor shapes and normalized BF16 input pixels. Source hashes are checked before the oracle loads the model.
- For the same stored weights widened to F32 in PyTorch, SAM features, projected features and matched-context logits must meet relative RMSE ≤0.01 for BF16/F16/F32 and ≤0.06 for block formats. The cosine floor is `1 - relative_rmse_limit²`. These tolerances cover SIMD reductions and activation quantization. Report max absolute error and the first free-running token divergence separately.
- The raw output must contain a complete SVG. Rendering compared with the oracle must satisfy RGB RMSE ≤0.12 and foreground IoU ≥0.60. Float differences and SVG string differences can pass when the rendered task output meets both gates.

The comparison requires the pixel checkpoint on both sides and records the number of matched logit contexts. A comparison limited to prefill needs a teacher-forced run to cover decode. Teacher forcing checks that both sides used the same prior tokens and leaves the free-running SVG result to the separate generation run.

## Coverage

The expected matrix is original BF16 safetensors plus GGUF BF16, F16, F32, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K, each on CPU/Auto/strict Vulkan through CLI and HTTP. Vulkan coverage refers to a hybrid run with device Q/K/V/O projections. The official SVG recipe takes one global image and returns a complete document, so JEV, additional media, and SSE are outside that entry point.

## Observed on 2026-12-01

The ModelScope shard and reference sources passed SHA256 verification on Linux x86_64. The ROCm reference used PyTorch `2.10.0+rocm7.2.4.git3d3aa833`, Transformers 4.46.3 and Pillow 12.2.0. The `shapes` fixture produced XML-valid SVG in 138 generated tokens in both F32 and BF16 reference runs. The measured vision/decoder times were 43.80 s / 15.34 s in F32 and 16.51 s / 8.86 s in BF16. These timings came from separate runs on the same host during setup.

The full checkpoint converted to BF16, F16, F32, Q8_0, Q4_0 and Q4_1 on that host. The Rust CLI and HTTP binaries built with `vulkan,parity-trace`. The SSH endpoint disconnected before a Rust checkpoint trace could be read back. The remaining K-format exports and all real-model Rust inference rows still require observed results.

A subsequent Linux session downloaded the original BF16 shard directly from ModelScope and verified the same SHA256. Its 3,567,158,496-byte Q8_0 export had SHA256 `fd224342f776d464b9b79ab3ad2a88c9fe809ee2372c626f6220a83c85a621d6`. The runtime comparison results remained unavailable after the SSH connection closed.

Local tests verify explicit CLI/HTTP dispatch to the model validator, SVG boundary validation, the full 2048×2048 BF16 pixel SHA256 against Pillow/PyTorch, and the absolute/relative position interpolation fixtures. The preprocessing regression also checks Pillow's grayscale conversion, RGB channel conversion, alpha compositing, and transparency keys for 16-bit PNGs. The converter fixtures exercise every advertised output format. Unlimited-OCR-2's focused tests passed and its real-weight regression remains pending.
