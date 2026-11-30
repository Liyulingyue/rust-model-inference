# Ming-Image-0.2-Design validation

Status is **Experimental**. The checkpoint and source pins are in the
[Oracle README](README.md). This record distinguishes a completed device
submission, successful inference, and a passing numerical comparison.

## Checkpoint and exact contracts

On 2026-11-30, ModelScope downloaded directly to the designated Linux host.
All 16 safetensors files passed size and SHA-256 checks. [File manifest](weights.json)

| Component | Storage | Example native tensor (PyTorch dimensions) |
| --- | --- | --- |
| Bailing MoE and image tower | BF16 | `model.model.word_embeddings.weight` [157184, 2048], `vision.patch_embed.proj.weight` [1280, 3, 2, 14, 14] |
| Qwen2 connector | F32 | `model.layers.0.self_attn.q_proj.weight` [1536, 1536] |
| Conditioning projections | F32 | `proj_directvlm.1.weight` [3840, 6144] |
| DiT | BF16 | `all_x_embedder.2-1.weight` [3840, 64], `layers.0.feed_forward.w1.weight` [10240, 3840] |
| RGBA VAE | BF16 | `decoder.conv_in.weight` [384, 16, 3, 3, 3], `decoder.conv_out.weight` [4, 96, 3, 3, 3] |

For the prompt `小熊 holding a "WELCOME" sign.`, the Rust CPU trace matched
294 token IDs, 882 M-RoPE coordinate values, and all 602,112 input embedding
values exactly. The three-step scheduler matched the pinned Diffusers values
`[1, 0.8571428656578064, 0, 0]`. Both runtimes take a zero-length last Euler
interval with this pinned scheduler.

The native package CPU trace uses BF16 text and vision activation boundaries
with F32 SIMD reductions, and F32 DiT and VAE residuals. The graph processes a
whole prompt and does not persist a token KV cache. Token IDs, shapes and
positions are checked exactly. Floating-point gates were fixed before checking
the native result. Text requires cosine ≥ 0.999 and relative RMSE ≤ 0.05.
F32 DiT uses cosine ≥ 0.9995 and relative RMSE ≤ 0.03, BF16 DiT uses
≥ 0.997 and ≤ 0.08, VAE uses ≥ 0.997 and ≤ 0.08, and RGBA samples use
MAE ≤ 6 and worst-channel MAE ≤ 10. The seed and sigma tolerance is max absolute
error ≤ 1e-6. See [comparison script](compare.py).

## Measured comparisons

The remote machine has x86-64 EPYC 9334 CPU, AMD Radeon gfx1100 with 48 GiB
VRAM, Mesa RADV 25.2.8 and PyTorch 2.10.0+rocm7.2.4. The CPU allocation is
limited to 16 cores by cgroup. Measurements are from a shared host.

| Comparison of real inputs | Result |
| --- | --- |
| Rust CPU routing-sum revision vs official original full-GPU text output | Combined connector condition passed (relative RMSE 0.00904). Direct condition failed (0.07978; gate 0.05). |
| Same Rust revision vs official offloaded BF16 text traces | Layer 5 0.01137; layer 12 0.03109; final normalized layer 0.40876, above the gate. |
| Earlier Rust CPU first DiT step vs official F32 step, shared seed | Timestep, image embedding and both noise refiners pass (relative RMSE below 1e-6). Caption embedding fails at 0.06794 with the independently produced text condition. |
| Seeded Rust noise vs official PyTorch on the same host | Relative RMSE 1.80e-7, max absolute 2.205e-6, above the fixed 1e-6 maximum gate. The external F32 noise file can isolate this difference. |
| Official BF16 vs official F32 with the same saved condition, 3 steps | Quantities at latent step 1 differ by relative RMSE 0.09909. PNG MAE is 2.277. For the native F32 DiT and VAE compare against F32, where available. |
| Official ROCm top-k rerun on the captured layer 1 graph | Identical BF16 logits. 156 of 256 image-query rows selected a different expert set on one immediate rerun. Among 25 reruns, 224 rows changed at least once. The Rust default resolves tied scores by lower ID. The deterministic official comparison remains pending. [Probe](router_probe.py) |

The routing review used live ROCm tensor dtypes. Gate matmul logits, sigmoid,
and corrected scores are BF16 in the official eager path. Group scores,
selected weight normalization, and weighted expert accumulation are F32.
The first Rust implementation rounded those reductions to BF16 and was
corrected. Other review fixes cover directory names with dots in the HTTP
model ID, validation before weights are loaded, the edit decoder's allocation
bounds, and tracing raw VAE outputs before clamping.

## Coverage

The initial real CLI trace reached text conditioning and DiT on CPU and
strict Vulkan. Strict Vulkan reported 951 cumulative submissions, including
67 static transfers, while running native BF16 DiT weights. This earlier
build offloaded only DiT projections. The implementation now also dispatches
DiT attention and eligible decoder convolutions through shared device
operators. Its final remote end-to-end and submission evidence is pending.

| Weight | CPU, CLI / HTTP | Auto, CLI / HTTP | Strict Vulkan, CLI / HTTP |
| --- | --- | --- | --- |
| Original mixed BF16/F32 safetensors | CLI stages ran and text oracle failed; HTTP started and malformed requests returned 400. Completed Rust images pending. | Server accepted requests; end-to-end and fallback evidence pending. | CLI projected weights on RADV; end-to-end and HTTP runs pending. |
| Native GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| F32 GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| F16 GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| BF16 GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| Q8_0 GGUF | Full GGUF converted and hashed; inference pending | Implemented / not run | Implemented / not run |
| Q4_0 GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| Q4_1 GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| Q4_K GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| Q5_K GGUF | Implemented / not run | Implemented / not run | Implemented / not run |
| Q6_K GGUF | Implemented / not run | Implemented / not run | Implemented / not run |

The GGUF converter passed unit checks for all formats and produced the real
Q8_0 pack with SHA-256
`d48e1ec3ef371b74fb644f635f0befe2a41d39dd09b93f967a624fd1e4a37d00`.
The matrix applies to both text-to-image and reference editing. The official
reference produced 1024 × 1024 RGBA outputs for both. The native edit entry
validates the reference input in the HTTP handler, and its Vision tests
include a fixed official preprocessor patch fixture. Actual Rust edit
rendering remains unverified. There is no scoring or streamed image capability
in this checkpoint, so JEV and streaming checks are inapplicable.

## Reproduction and gaps

See the [commands](README.md) and [CLI and HTTP usage](../../../docs/develop/MING_IMAGE.md).
The requested target started closing SSH before key exchange while the Rust
renders and stable-router Oracle were still live. Their terminal results could
not be confirmed from the client. Resume on the same host and pin the exact
build for each result. Run the official stable-router comparison and repeat
the original router with the same prompt to measure the natural image variance.
Run native and mixed quantized formats under CPU, Auto, and strict Vulkan
through both entry points, compare the exact stage ordering and numerical
gates, and record actual backend counters and same-host performance. The
reference 1024 × 1024 three-step warm timings are in [performance.json](performance.json).
