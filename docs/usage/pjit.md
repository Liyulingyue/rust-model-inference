# P-JiT 21K (Experimental / partial)

The released Linum-AI model generates still images directly in pixel space. It
combines a 2.184B-parameter DiT with Qwen3.5-4B raw block 7/15/27 caption features;
no VAE or image projector is required. The existing inference binary accepts a
`pjit` DiT GGUF plus `--text-encoder`; the existing server exposes
`POST /v1/images/generations`. Model computation is shared in
`src/models/diffusion/pjit`. See the [run instructions](../../tools/oracle/pjit/README.md).

Converters/loaders support F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K.
Unaligned K rows retain source floats. Storage, shared activation rounding and
F32 accumulation are recorded separately; BF16 storage does not imply native
BF16 activation arithmetic. All 18 exports have verified
[hash/type manifests](../../tools/oracle/pjit/gguf_hashes.json). Weights remain on
the authorized Linux host; only small validation records/images are on the Mac.

All 27 storage/backend combinations passed real CLI and HTTP requests, including
PNG shape and malformed-request checks. Corresponding CLI/HTTP PNG bytes match.
Float DiT single-forward CPU/Auto/Vulkan gates and the post-APG-fix seven-step F32
sampling chain pass. The chain's final NRMSE is 0.0197263 / cosine 0.99980654,
superseding the pre-fix 0.03215 failure. A real 1024×1024 / 50-step F16 CPU
generation also completed; its official same-feature/noise replay passes all
50 gates (final NRMSE 0.0196754, cosine 0.99980697). Decoded PNG RGB RMSE is
1.15923 on the 0–255 scale (PSNR 46.85 dB). This is one prompt, not a broad
perceptual-quality evaluation. Exact token IDs for eight Unicode,
whitespace, special-token and truncation cases match the official template.
See the [full matrix and measurements](../../tools/oracle/pjit/validation.md).

## Quantized storage

The quantized DiT storages (Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K) **run and produce
images**: all 27 storage/backend combinations were exercised over real CLI and
HTTP requests, and the CLI/HTTP PNG bytes match. They do **not** pass the
predeclared numerical gate (NRMSE ≤ 0.02, cosine ≥ 0.999) -- the measured NRMSE is
0.039–0.052.

That gap is a property of the quantization, not a defect in the runtime:

* a **single forward** with the same input and only the weights quantized already
  measures 0.039–0.052 (`oracle_batch_sensitivity` in
  [results_snapshot.json](../../tools/oracle/pjit/results_snapshot.json)), before
  any sampling step accumulates anything;
* the **same-input projection replay** -- 217 projections fed the exact Rust
  inputs, decoded independently from the GGUF -- fails none of them, worst NRMSE
  5e-7 to 1e-3.

So the quantized path is usable where a small numerical difference is acceptable,
and F16/BF16/F32 is the choice where it is not. The thresholds were not changed
and the full-forward failures are not hidden.

CPU uses existing SIMD kernels and the compute pool. Auto/Vulkan executes DiT
projections and supported attention on the device; norms, RoPE, elementwise work
and sampling stay on CPU.

The **caption features are computed on the CPU even when the DiT runs on the
device**. That is a missing API, not a limitation of the model: P-JiT consumes the
*raw* block 7/15/27 outputs of Qwen3.5-4B, while the resident device decoder only
exposes the *normalized final* hidden states and logits. The current workaround
recomputes three truncated CPU prefixes (`n_layer` 8/16/28) through the public
Qwen API and concatenates their final states into the 7680-wide feature. Adding
multi-layer feature extraction to the shared compute/Qwen path would let the
caption encoder move to the device; until then it costs three 4B-model CPU passes
per request.

No other model or shared kernel implementation was changed for this adapter.

Same-host release warm F32 single-forward baseline (33×35, 18 caption tokens,
batch 1, four repeats, median of the final three): CPU **0.771232 s**, Vulkan
**3.058170 s**, official PyTorch ROCm **0.197731 s**. The Vulkan path remains
slower. It includes synchronous per-projection transfers/submits and host work.
The container has a 16-CPU quota and 55 GiB RAM despite reporting 128 logical CPUs;
other work shares the host. Timing scopes, cold samples and limits are in
[performance.json](../../tools/oracle/pjit/performance.json).

The model batches up to 256 projection rows and reuses spatial RoPE phases across
tokens/heads. Default-size output, preserved 1024×1024 old/new forward checks and
remaining numerical limits are recorded in the validation matrix. This remains
an Experimental partial adaptation until the numerical and shared-device gaps
are closed.
