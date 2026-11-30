# Iris validation

Validated on 2026-11-30 on the supplied Linux x86-64 host with AMD EPYC 9334,
AMD Radeon gfx1100 (48 GiB), and PyTorch 2.10 / ROCm 7.2.4. The Rust build used
`release-fast` with `vulkan,parity-trace`. The adaptation was tested against
repository base `ac215d7425c50d53531e1e13152258ef3afd409c`.
All source weights and converted bundles stayed on the Linux host.

## Acceptance

The primary reference uses the released weights with FP32 computation. The
native BF16 trace measures the effect of the upstream reduced-precision recipe.
The independently decoded GGUF reference measures implementation error for the
same packed weights. Quality loss between GGUF formats is a separate comparison
against the original weights.

| Gate | Relative RMSE for intermediate tensors | Minimum cosine | RGB RMSE |
| --- | ---: | ---: | ---: |
| Float same weights | 0.010 | 0.9990 | 0.012 |
| Packed same weights | 0.030 | 0.9980 | 0.025 |
| Native BF16 versus F32 computation | 0.100 | 0.9950 | 0.040 |

The two-block fixture produces 86 checks, including three exact token ID
sequences, image latent, prompt rows, action adapter, selected DiT layer
residuals, each denoising input and velocity, both final latents, and all 25
uncompressed RGB frames. The fixture uses a 64 × 32 canvas and one reference.
The stream changes movement keys and local prompt at block 1.

## Numerical and transport results

Results use the [reproduction commands](README.md). Each CLI case uses shared
noise. The HTTP request uses seed 42 and exercises transport and decoded frame
counts. The native BF16 reference, which also uses an F16 TAEW2.2 decoder,
passed 75/86 when compared with the F32-compute BF16 GGUF. Its final latent
relative RMSE reached 0.07985 and RGB RMSE reached 0.02499. The worst velocity
relative RMSE was 0.11262. The FP32-compute runs below use the same original
weight coefficients and are the primary implementation comparison.

| DiT | Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE | HTTP |
| --- | --- | --- | ---: | ---: | ---: | --- |
| BF16 | TAEW2.2 | CPU | 86/86 | 8.47e-5 | 4.76e-5 | MP4 and SSE sent 25 frames |
| BF16 | TAEW2.2 | Auto | 86/86 | 5.75e-5 | 2.67e-5 | Pending |
| F32 | TAEW2.2 | CPU | 86/86 | 8.47e-5 | 4.76e-5 | Pending |
| F16 | TAEW2.2 | CPU | 84/86 | 0.01634 | 0.00882 | Pending |
| Q8_0 | TAEW2.2 | CPU weight-only | 86/86 | 1.19e-4 | 3.36e-5 | Pending |

The Auto run recorded 2,719 Vulkan DiT projection calls. The F16 storage path
uses a shared kernel that also rounds activations to F16. Two intermediate
residual checks exceeded the F32-activation gate. Its 25 decoded RGB frames
passed. All three token ID sequences passed in every row displayed above.

With a missing pair, both executables returned an error that names the
component GGUF. Forcing strict Vulkan with an invalid ICD returned a device
error before generation in both executables. The HTTP smoke rejected a local
path and an invalid canvas with 400 and returned 422 for an unknown field.

## Engineering review

- The original Wan2.2 checkpoint names the skip projection `.shortcut.`.
  The converter maps it to the shared VAE loader's `.residual.shortcut.` contract.
- The review found that prepared Q8_0 projections also quantized activations.
  That version passed 54/86 checks against the independently decoded Q8_0 file.
  Iris uses the shared weight-only projection mode for packed storage, keeping
  F32 activations and reusing the CPU thread pool, SIMD dot products and Vulkan
  kernels. Existing prepared-projection callers keep their previous mode.
- Cross-attention computes identical padded text projections once and restores
  all padding positions before attention. The layer and output checks cover
  the expanded result. Both decoders reset per request.
- Strict Vulkan convolution verification checks each output element once
  when the whole tensor fits in the sample budget. Larger tensors retain
  the existing sampling path. This avoids repeatedly scanning the same
  elements at small rollout sizes.
- Existing entry points remain the two standard binaries. Cargo metadata lists
  the same nine binary targets. Direct video generation checks architecture,
  matching components, image bounds and control changes before running.
- Local `cargo test --locked --lib` reported 1855 passed, 12 failed, 129 ignored.
  The base reported 1848 passed, 12 failed, 129 ignored. All 12 failing test
  names match the base (Qwen-Drive, ARM K-quants and ARM RoPE).
- Iris emits images from a diffusion state with no token-candidate scoring
  semantics, so JEV is inapplicable.

## Boundaries

The fixed input validates short rollout numerical parity, request handling,
and transport on the test host. The 720p default and a long-running interactive
session have separate performance and memory behavior. The Vulkan path uses
the shared host-driven projection and offload interfaces. Conditioning and
cache management remain host-driven, with convolution and attention placement
following the shared operators' capability checks.
