# P-JiT 21K (float storages verified, quantized storages experimental)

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
[hash/type manifests](../../tools/oracle/pjit/gguf_hashes.json). The weights are
fetched from the pinned ModelScope revision and checked against their SHA256
before use; the exports reproduce byte for byte -- the text encoder's `f32`,
`f16`, `bf16` and `q8_0` exports match the recorded hashes exactly -- so the
measurements recorded for the original exports apply to a fresh one. Which
storage runs where is the auto-dispatch's business: a storage the device
supports runs there, the rest runs on the host.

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

The **caption features run on the device** when there is one. P-JiT consumes the
*raw* block 7/15/27 outputs of Qwen3.5-4B, and the shared Qwen path extracts
them: the device session captures the residual stream at the block boundaries
(after 8, 16 and 28 blocks) while the stack runs, and the host does the same
capture when there is no device. One run replaces the three truncated CPU
prefixes the adapter used before, and the host capture is bit-for-bit the
values those prefixes read.

The two backends differ the way the backends always differ: their kernels sum
in a different order. On the released text encoder the captured stream differs
by NRMSE 7.8e-3 (cosine 0.99997) after 28 blocks -- the same difference the
model's *final* hidden state shows between the two backends (7.4e-3), so the
capture is not off by more than the backend's own difference. A rendered image
differs from the host-caption one by NRMSE 9.7e-3 (cosine 0.99995).

The device session holds the text encoder on the device, so building it
uploads the weights (about 8.4 GB for the bf16 export, a few seconds); the
P-JiT pipeline keeps it between the prompt and the negative prompt of a
request, and between requests.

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
