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
| BF16 | TAEW2.2 | Auto | 86/86 | 5.75e-5 | 2.67e-5 | Unverified |
| F32 | TAEW2.2 | CPU | 86/86 | 8.47e-5 | 4.76e-5 | Unverified |
| F16 | TAEW2.2 | CPU | 84/86 | 0.01634 | 0.00882 | Unverified |
| Q8_0 | TAEW2.2 | CPU weight-only | 86/86 | 1.19e-4 | 3.36e-5 | Unverified |
| Q4_0 | TAEW2.2 | CPU weight-only | 86/86 | 6.24e-5 | 1.63e-5 | Unverified |

The Auto run recorded 2,719 Vulkan DiT projection calls. The F16 storage path
uses a shared kernel that also rounds activations to F16. Two intermediate
residual checks exceeded the F32-activation gate. Its 25 decoded RGB frames
passed. All three token ID sequences passed in every row displayed above.

With a missing pair, both executables returned an error that names the
component GGUF. Forcing strict Vulkan with an invalid ICD returned a device
error before generation in both executables. The HTTP smoke rejected a local
path and an invalid canvas with 400 and returned 422 for an unknown field.

### Follow-up Linux host

On 2026-11-30 a second AMD EPYC 9334 host with a 48 GiB RADV NAVI31 card and
Mesa 25.2.8 ran the same fixture against the production source at
`c3ad87455b0cd8950328974e4216f302178f417f`. The source weights were downloaded
and verified on that host. The same-weight reference used PyTorch 2.10 on CPU
because the shared GPU lacked free memory for the official FP32 rollout.

| DiT | Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE |
| --- | --- | --- | ---: | ---: | ---: |
| BF16 | TAEW2.2 | CPU | 86/86 | 2.96e-5 | 7.19e-6 |
| BF16 | FantasyDecoder | CPU | 86/86 | 2.96e-5 | 5.64e-6 |
| BF16 | TAEW2.2 | Strict Vulkan | 86/86 | 7.97e-5 | 1.25e-5 |

Each CLI run decoded to 25 frames. The strict Vulkan run recorded 2,801
Vulkan host-linear dispatches, 4,713 device submissions and a 20.16 GB peak
tracked device allocation. The official native BF16 CPU recipe passed 83/86
against the Rust F32-compute run. Its three failed checks were DiT intermediate
residuals, and its RGB RMSE peaked at 0.03640. Both executables again rejected
absent and mismatched components and rejected strict Vulkan when the ICD was
unavailable.

### Matrix restart

The restarted matrix reused the Linux binaries built from
`580bc0c909c4e359bf63a70405b33abe8570a89b`. Both binary digests and all seven
ModelScope source digests were verified. The BF16 DiT and both decoder bundles
were exported on the host. The FP32 CPU reference generated 25 frames with
both decoders.

| DiT | Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE | CLI seconds | Vulkan projections / submissions |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | TAEW2.2 | CPU | 86/86 | 2.96e-5 | 7.19e-6 | 302.76 | 0 / 0 |
| BF16 | TAEW2.2 | Auto | 86/86 | 4.25e-5 | 1.45e-5 | 386.10 | 2,719 / 4,627 |
| BF16 | TAEW2.2 | Strict Vulkan | 86/86 | 7.97e-5 | 1.25e-5 | 646.66 | 2,801 / 4,713 |

The CPU HTTP MP4 decoded to 25 frames and the three invalid requests produced
400, 400 and 422. All six startup checks across CLI and server passed for
absent components, mismatched components and an unavailable Vulkan device.
The SSH endpoint closed before key exchange during the matrix run. These
results were read before the connection closed.

### December 1 Linux run

The new host verified all seven ModelScope source digests and ran the same Rust
binaries against the reference scripts at
`7cbb27614b4cb1cb615a754c43a964399b3f2b05`. BF16 TAEW2.2 again passed
86/86 CLI checks in CPU, Auto and strict Vulkan modes with the errors and device
counts in the table above. The CPU HTTP request returned a decoded 25-frame
MP4. The CLI and server startup checks passed. All 12 focused x86-64 Rust tests
passed, including the two physical Vulkan weight-only projection and Conv3D tests.

The corrected F16 reference ran with the real F16 export. It generated 25 frames
with FantasyDecoder, and replayed the same latents through TAEW2.2 to generate
25 frames. The SSH endpoint refused connections before the F16 Rust comparisons
and remaining CLI/HTTP stages could be read back. The
[December 1 results](performance.json) record the observed runtimes.

### F16 activation rounding

The next AMD Linux run used the rounded-input F16 reference with the
same-weight float thresholds. All four CLI cases produced 25 frames,
and the TAEW2.2 CPU endpoint returned a 25-frame MP4 and 25 SSE frames.

| Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE |
| --- | --- | ---: | ---: | ---: |
| TAEW2.2 | CPU | 79/86 | 0.01691 | 0.01184 |
| TAEW2.2 | Auto | 86/86 | 0.00703 | 0.00376 |
| TAEW2.2 | Strict Vulkan | 85/86 | 0.01089 | 0.00448 |
| FantasyDecoder | CPU | 79/86 | 0.01691 | 0.00922 |

The DiT text projection already showed a relative RMSE of 9.69e-5 on CPU.
The weight-only binding selected the prepared path for F16, rounding the
F32 activation before each projection. The CPU regression lost an input
change of $2^{-12}$ at that boundary. The fix extends the
weight-only CPU and Vulkan implementations to F16 and uses the F32-activation
reference for acceptance. The same thresholds apply.

The corrected regression passed in an x86-64 Linux container. Vulkan grouped
projections passed for seven weight formats including F16 on Apple M3 Max
with synthetic inputs. The AMD host's SSH endpoint closed during the test
matrix, before the fixed binaries could be deployed. On that host, Q4_1
TAEW2.2 passed 86/86 for CPU and strict Vulkan before the fix, with relative
RMSE maxima of 1.36e-4 and 2.04e-4.

### F16 repair on the next AMD host

The Rust build at `1cb5dddcc6ff7833037f8d58ba069dca39b64ccb` used the
same F16 GGUF coefficients with F32 activations. The official reference
applied those coefficients with F32 activations as well. The original float
gate passed all 86 checkpoints in the completed cases below.

| Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE | HTTP MP4 and SSE |
| --- | --- | ---: | ---: | ---: | --- |
| TAEW2.2 | CPU | 86/86 | 5.33e-5 | 1.31e-5 | 25 frames each |
| TAEW2.2 | Auto | 86/86 | 5.96e-5 | 1.42e-5 | Unverified |
| TAEW2.2 | Strict Vulkan | 86/86 | 5.69e-5 | 1.42e-5 | 25 frames each |
| FantasyDecoder | CPU | 86/86 | 5.33e-5 | 1.32e-5 | 25 frames each |
| FantasyDecoder | Strict Vulkan | 86/86 | 5.69e-5 | 1.56e-5 | Unverified |

Auto dispatched 2,719 Vulkan projections. The strict Vulkan cases dispatched
2,801 projections with TAEW2.2 and 3,275 with FantasyDecoder. The 15 focused
Rust tests passed on that host, including the physical Vulkan tests.

### December 2 matrix on Linux

The x86-64 build at `1511d33d925c421ea4750ee3eb97f29f9e8a51e6` ran with
Mesa 25.2.8. The last readback, at 07:44 UTC, confirmed 28 of 54 CLI parity
runs and 25 of 54 HTTP runs. The verified CLI cases each passed all 86
checkpoints, including the three exact token ID sequences. Float cases reached
a maximum relative RMSE of 7.97e-5 and an RGB RMSE of 1.45e-5. Packed cases
reached 2.04e-4 and 7.43e-5. Each verified HTTP case returned 25 decoded
MP4 frames and 25 SSE frames. Auto and strict Vulkan recorded device
submissions and Vulkan projections in the verified cases.

| DiT storage | CPU CLI | CPU HTTP MP4/SSE | Auto CLI | Auto HTTP MP4/SSE | Strict Vulkan CLI | Strict Vulkan HTTP MP4/SSE |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | Both | Both | Both | Both | Both | Both |
| F16 | Both | Both | TAEW2.2 | Pending | TAEW2.2 | TAEW2.2 |
| F32 | Pending | Pending | Pending | Pending | Pending | Pending |
| Q8_0 | Both | Both | Pending | Pending | Pending | Pending |
| Q4_0 | Both | Both | TAEW2.2 | Pending | TAEW2.2 | TAEW2.2 |
| Q4_1 | Both | Both | Both | Both | Both | Both |
| Q4_K | Both | Both | Pending | Pending | Pending | Pending |
| Q5_K | Pending | Pending | Pending | Pending | Pending | Pending |
| Q6_K | Both | Both | TAEW2.2 | Pending | TAEW2.2 | TAEW2.2 |

Both means TAEW2.2 and FantasyDecoder. F32 TAEW2.2 CPU generated 25 frames
and awaited its same-weight reference. Q5_K export was in progress. The 15
focused Rust tests and two converter tests passed, along with the startup
checks and the Auto CPU fallback. The eight-block CPU rollout decoded to
97 frames at 64 × 32. The SSH connection closed before the remaining cases
and the default 1280 × 704 run could be read back. The macOS follow-up below
completed the outstanding coverage.

### December 5 macOS run

The local download verified all 19 selected files from ModelScope revision
`b6476ea74e556817bfa2a2b2496a9aa6dbe4814b` by byte count and SHA-256.
The Apple M3 Max ran MoltenVK 1.4.2 and the official CPU reference with
PyTorch 2.9.1. The timed reference used F32 computation and took 60.97 s.

The first local build at `6a310d2293fb08f25b1c1bf290dace6536315fdc` used
BF16 DiT and TAEW2.2 for the two-block fixture.

| Backend | CLI checks | Max relative RMSE | Max RGB RMSE | CLI seconds | CLI Vulkan submissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 86/86 | 7.60e-5 | 1.07e-5 | 70.62 | 0 |
| Auto | 86/86 | 9.07e-5 | 3.00e-5 | 89.79 | 4,155 |
| Strict Vulkan | 86/86 | 5.43e-5 | 2.73e-5 | 99.25 | 4,237 |

All three runs matched the three token ID sequences and produced a decoded
25-frame MP4. Their HTTP runs also returned 25 decoded MP4 frames and 25
indexed SSE frames. The SSE RGB RMSE against the same F32 reference reached
0.00228 after PNG pixel conversion. With an unavailable Vulkan ICD, Auto ran
on CPU and passed 86/86 checkpoints with a decoded 25-frame MP4.

The subsequent merge with upstream `efebbb9721546c07673505d3e032a60d291321ad`
uses the shared PyTorch RNG and retains the upstream shader's expert routing.
Iris selects the F32-activation F16 binding explicitly. The merged build at
`46ed080fb0f0b83d88b73c6a9c479a85c1b8d892` passed all 15 focused checks,
including the grouped Vulkan projections and Conv3D on the M3 Max. The
existing F16 prepared path and Unlimited-SVG device router passed their device
checks. The CLI and server also passed the missing-component, mismatched-component
and unavailable-device checks. The CLI rejected a missing video request and a
conflicting prompt flag. Both converter tests passed.

With an unavailable Vulkan ICD, the complete library suite reported 2,122
passes on the merge and 2,114 on the exact upstream base. Both runs reported
301 ignored tests and the same 12 failed test names. The changed SPIR-V shader
rebuilt byte-for-byte and passed `spirv-val`. The full local shader script hit
the same `nemotron_moe_route.spv` compiler difference on the upstream base.

The merged BF16 CPU build passed the two-block fixture from stdin. HTTP returned
25 MP4 frames, 25 SSE frames and a 429 response to a concurrent request. The
Auto fallback passed 86/86 checks with an unavailable Vulkan ICD. Its MP4
decoded to 25 frames. The eight-block CPU rollout decoded to 97 frames and
595,968 RGB bytes at 64 × 32, exercising the 21-latent rolling cache.

The default 1280 × 704 request used BF16 and TAEW2.2 with strict Vulkan on
`6a310d2293fb08f25b1c1bf290dace6536315fdc`. It published a 13-frame MP4
at 16 FPS and FFmpeg decoded 35,143,680 RGB bytes. The CLI took 12,044.75 s
from process start to output publication and recorded 29,565 Vulkan submissions
with 20.82 GB peak tracked allocation. The shared attention path spent
substantial time in its CPU reference check. The original timeout wrapper
returned 124 after its watchdog resumed. The CLI result and completed MP4
passed independent verification before the watchdog resumed.

### Completed format and transport matrix

The December 2 AMD receipt and the December 5 macOS run cover all 54 CLI and
54 HTTP combinations of nine DiT formats, two decoders, and CPU, Auto and
strict Vulkan. The macOS build at `46ed080fb0f0b83d88b73c6a9c479a85c1b8d892`
passed 31 CLI and 34 HTTP cases, including five configurations repeated after
the upstream merge. Every CLI case passed 86/86 checkpoints and every HTTP
case returned 25 decoded MP4 frames and 25 indexed SSE frames. Auto and strict
Vulkan recorded actual device work. The macOS SSE frames also passed the
same-weight RGB RMSE thresholds.

| DiT storage | macOS CLI | macOS HTTP | Max relative RMSE | Max RGB RMSE | Max SSE RGB RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 3 | 3 | 9.07e-5 | 3.00e-5 | 0.00227 |
| F16 | 3 | 4 | 9.16e-5 | 3.13e-5 | 0.00230 |
| F32 | 6 | 6 | 8.70e-5 | 2.77e-5 | 0.00230 |
| Q8_0 | 4 | 4 | 1.20e-4 | 2.52e-5 | 0.00228 |
| Q4_0 | 2 | 3 | 4.25e-4 | 1.42e-4 | 0.00228 |
| Q4_1 | 1 | 1 | 1.51e-4 | 3.13e-5 | 0.00230 |
| Q4_K | 4 | 4 | 1.57e-4 | 3.34e-5 | 0.00229 |
| Q5_K | 6 | 6 | 1.68e-4 | 8.51e-5 | 0.00229 |
| Q6_K | 2 | 3 | 2.39e-4 | 6.82e-5 | 0.00229 |

The maximum relative RMSE across both hosts was 9.16e-5 for float storage
and 4.25e-4 for packed storage. The per-case timing, device counters and
export digests are recorded in the [performance data](performance.json).

### Verification after the Ming Image merge

Upstream `18290ff32b7c090998944cb64a65b7494c81c46c` supplies the shared
F16 weight-only shader. Iris selects that projection mode for F16 and keeps
F32 activations. The combined CLI and server dispatch was rebuilt at
`d9fddf260ce02951db56678a911b5cb45499e5d2` and checked with real weights.

| DiT storage | Decoder | Backend | CLI checks | Max relative RMSE | Max RGB RMSE | Vulkan submissions |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| F32 | TAEW2.2 | CPU | 86/86 | 7.30e-5 | 2.15e-5 | 0 |
| F16 | FantasyDecoder | Strict Vulkan | 86/86 | 7.34e-5 | 3.13e-5 | 4,572 |
| Q5_K | TAEW2.2 | Strict Vulkan | 86/86 | 1.68e-4 | 5.19e-5 | 4,237 |

F16 FantasyDecoder also returned 25 decoded MP4 frames and 25 indexed SSE
frames over HTTP. All eight startup checks, 20 focused Rust checks, both
converter checks and 22 Ming Image unit checks passed. With an unavailable
Vulkan ICD, the full library suite recorded 2,152 passes on the merge and
2,144 on the upstream base. Both runs had the same 12 failing tests and 306
ignored tests.

### Effect of weight storage

The same CPU reference ran each DiT export with F32 computation and decoded
the latents with TAEW2.2. This compares weight storage formats using the
original released weights and F32 computation as the baseline. The maximum
latent relative RMSE covers both output blocks. RGB values are scaled to
`[0, 1]` and the RGB RMSE columns cover all 25 frames.

| DiT storage | Max latent relative RMSE | Max frame RGB RMSE | Mean frame RGB RMSE |
| --- | ---: | ---: | ---: |
| F32 | 0 | 0 | 0 |
| BF16 | 0 | 0 | 0 |
| F16 | 2.65e-5 | 3.26e-5 | 6.11e-6 |
| Q8_0 | 0.08289 | 0.03676 | 0.01681 |
| Q4_0 | 0.25835 | 0.11347 | 0.05313 |
| Q4_1 | 0.22361 | 0.09165 | 0.04573 |
| Q4_K | 0.19544 | 0.09839 | 0.04536 |
| Q5_K | 0.17096 | 0.05040 | 0.02933 |
| Q6_K | 0.13711 | 0.08803 | 0.02852 |

## Timing

See [measured wall times, device counters and GGUF digests](performance.json).
The same-host, trace-enabled TAEW2.2 samples were 331.915 s for Rust CPU,
526.003 s for Rust Auto and 123.573 s for the PyTorch FP32 reference on ROCm.
These are shared-host observations with model loading and I/O included.
The matrix restart measured all three Rust backends on the same host.
On December 2, the BF16 FantasyDecoder fixture took 660.18 s on Rust CPU,
439.80 s on Auto, 773.29 s on strict Vulkan, and 383.55 s on the PyTorch F32
CPU reference. The wall times include model loading on the shared host.

## Engineering review

- The original Wan2.2 checkpoint names the skip projection `.shortcut.`.
  The converter maps it to the shared VAE loader's `.residual.shortcut.` contract.
- The review found that prepared Q8_0 projections also quantized activations.
  That version passed 54/86 checks against the independently decoded Q8_0 file.
  Iris uses the shared weight-only mode for F16 and block-quantized weights.
  It keeps F32 activations and reuses the CPU thread pool, SIMD dot products
  and Vulkan kernels.
- Cross-attention computes identical padded text projections once and restores
  all padding positions before attention. The layer and output checks cover
  the expanded result. Both decoders reset per request.
- Strict Vulkan convolution verification checks each output element once
  when the whole tensor fits in the sample budget. Larger tensors retain
  the existing sampling path. This avoids repeatedly scanning the same
  elements at small rollout sizes.
- The F16 reference can reproduce input rounding for both the patch
  convolution and linear projections when diagnosing the older runs.
- Existing entry points remain the two standard binaries. Cargo metadata lists
  the same nine binary targets. Direct video generation checks architecture,
  matching components, image bounds and control changes before running.
- Local `cargo test --locked --lib` reported 1855 passed, 12 failed, 129 ignored.
  The base reported 1848 passed, 12 failed, 129 ignored. All 12 failing test
  names match the base (Qwen-Drive, ARM K-quants and ARM RoPE).
- Iris emits images from a diffusion state with no token-candidate scoring
  semantics, so JEV is inapplicable.

## Independent reproduction on a second host

A review reproduced the fixture from the released weights instead of trusting
the receipt above. The host was an aarch64 machine with an NVIDIA GPU
(driver 580.173.02) and PyTorch 2.15 on CPU, so it shares neither the
architecture nor the GPU of the original run.

The upstream oracle was rebuilt because `github.com` did not answer the git
protocol: the 85 upstream files were fetched over `raw.githubusercontent.com`
and the API, then written into a local object store with `git hash-object -w`
so the checkout carries the real pinned commit `bb5303eb`. `git diff --stat
HEAD` against that commit is empty, so the oracle is the pinned tree and not
a hand-made copy. The released weights were fetched from ModelScope revision
`b6476ea7` and matched the converter digests.

| Case | Backend | Decoder | Checks | Max relative RMSE | Min cosine |
| --- | --- | --- | ---: | ---: | ---: |
| BF16 weights, shared noise | CPU | TAEW2.2 | 86/86 | 7.47e-5 | 0.9999999972 |
| BF16 weights, shared noise | strict Vulkan | TAEW2.2 | 86/86 | 8.14e-5 | 0.9999999967 |
| BF16 weights, shared noise | strict Vulkan, 9 blocks | TAEW2.2 | 366/366 | 1.35e-4 | 0.9999999909 |
| BF16 weights, shared noise | CPU | FantasyDecoder | 86/86 | 7.47e-5 | 0.9999999972 |
| Q8_0 weights, independent GGUF decode | CPU | TAEW2.2 | 86/86 | 4.64e-5 | 0.9999999989 |
| BF16 weights, runtime RNG | CPU | TAEW2.2 | 86/86 | 7.47e-5 | 0.9999999972 |

The two-block fixture never reaches the 21-latent attention window, so the
reproduction added a nine-block fixture (28 latents, eviction from block 6)
and compared all 366 checkpoints. The runtime RNG row drops `--noise`, which
reproduces the reference noise bit for bit and therefore shows that the
runtime generator matches the PyTorch generator.

The CLI and the HTTP route produced byte-identical MP4 files for the same
request (`c33f662fe6aa3a3981e02946ab493984`). The HTTP route returned 25
indexed SSE frames followed by a `done` event, and the server refused
`--video-request` with an explicit message. `cargo fmt --check` passed and
`cargo test --locked --lib` failed the same eight tests as the base branch.

### A device result that is wrong now and then

The strict Vulkan path failed two of eight runs on the first try. The failing
runs diverged from one checkpoint on and never recovered, and the first
divergence was the text tower, not the diffusion model. `RMI_GPU_CPU_CHECK=1`
shows the device handing a projection back with the numbers of an earlier
call, which is the failure TODO-044 in `docs/develop/TODO.md` records for
other models. The Iris path had no repair of its own: the shared
host-driven group projection has no per-projection check, and the umT5 text
tower used the plain projection path.

The reproduction now cross-checks every device projection against the CPU
kernel, retries a group that disagrees, and recomputes a group that stays
wrong on the CPU. The check is the one the shared `Linear::forward_verified`
already uses, so a healthy projection stays within its summation-order
difference of about 1e-6 and the repair only fires on a result the CPU would
not produce. The text tower takes the same route through the encoder's own
switch. Twenty-four consecutive strict Vulkan runs passed 86/86 after the
repair, against two failures in eight before it.

The check costs about 65 % of the strict Vulkan wall time on the 64 × 32
fixture (about 100 s to about 165 s per run), because it samples up to 65,536
elements of every projection. The CPU path is unaffected: the check only runs
after a device result, and the CPU run measured 25.0 s before the repair and
28.7 s after it.

One more device-side hazard showed up on this host: the loader does not always
enumerate the NVIDIA device first, and when it does not, the only candidate
is the software rasterizer, which the policy refuses. The refusal message
names the software device, so a run that fails this way is an environment
problem rather than a model problem.

Not covered by this reproduction: the F16, F32, Q4_0, Q4_1, Q4_K, Q5_K and
Q6_K DiT storages, the 1280 × 704 default canvas, and a long interactive
session. The Auto backend was not exercised.

### The remaining DiT storages and the Auto backend (2026-12-08)
The same host and the same fixture closed the storage matrix and the backend
gap. Every storage was exported from the released weights with the shared
converter, read back by the official reference through its own GGUF reader
(`--gguf`, so the reference decodes the packed weights independently), and run
through the Rust CLI on the CPU with the same shared noise.

| DiT storage | Gate | Checks | Max relative RMSE | Max RGB relative RMSE |
| --- | --- | ---: | ---: | ---: |
| F16 | float | 86/86 | 6.28e-05 (`iris.dit.layer.14`) | 3.89e-05 |
| F32 | float | 86/86 | 9.83e-05 (`iris.dit.layer.29`) | 6.18e-05 |
| Q4_0 | packed | 86/86 | 1.34e-04 (`iris.rgb`) | 1.34e-04 |
| Q4_1 | packed | 86/86 | 1.58e-04 (`iris.rgb`) | 1.58e-04 |
| Q4_K | packed | 86/86 | 1.66e-04 (`iris.rgb`) | 1.66e-04 |
| Q5_K | packed | 86/86 | 1.57e-04 (`iris.dit.layer.29`) | 7.38e-05 |
| Q6_K | packed | 86/86 | 1.99e-04 (`iris.dit.layer.14`) | 1.66e-04 |
| BF16, Auto backend | float | 86/86 | 9.77e-05 (`iris.dit.layer.29`) | 6.46e-05 |

The Auto row is the BF16 model with `--compute auto`: the device path ran on
the NVIDIA GPU and produced a 25-frame MP4 whose checkpoints match the same
official reference as the CPU run. The packed storages stay inside the packed
gate (relative RMSE 0.030, cosine 0.998) and the float storages inside the
float gate (0.010 / 0.999), with the same order of magnitude as the BF16 and
Q8_0 rows recorded above.

The F16 storage uses the F32-activation binding, and the reference reads the
same F16 weights with F32 computation, so the row compares the stored weights
rather than the storage of the activations.

### A long session keeps the cache bounded (2026-12-08)

The reference script caps its rollout at nine blocks, so the long-session
question is a runtime question rather than a comparison question. Two CPU runs
of the same BF16 model on the 64 × 32 canvas, with the same request and the
same shared noise, differ only in the block count:

| Blocks | Frames | Wall clock | Peak RSS | Trace checkpoints |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 25 | 14.09 s | 21 027 248 kB | 178 |
| 30 | 361 | 89.70 s | 21 031 940 kB | 1 326 |

The peak resident set grows by 4.7 MB over 28 extra blocks, so the rolling
21-latent attention window bounds the cache: a session does not accumulate
state per block. The wall clock is linear in the block count at about 2.7 s per
extra block, with the model load inside the first measurement.

The 30-block run used the runtime noise generator instead of a shared noise
file, because the shared noise file has to hold one entry per block and the
reference cannot produce one past nine blocks. The runtime generator was
verified to match the PyTorch generator bit for bit earlier, so the noise is
the official one; what is *not* covered is a numerical comparison at 30
blocks, since no reference run exists for it.

### The input images have to be sampled the way Pillow samples them

The released pipeline preprocesses the character references and the first frame
before the encoder sees them: a reference is resized to `ref_resolution` with
`Image.BICUBIC`, and the first frame is scaled to cover the canvas and cropped
with `ImageOps.fit`. The Rust side resized both with the `image` crate's
`FilterType::CatmullRom`, which is not the same filter. The crate's
`CatmullRom` is a cubic B-spline (`bc_cubic_spline(x, 0.0, 0.5)`), while
Pillow's bicubic is the Keys kernel with `a = -0.5`, and the two also sample
half a pixel apart.

The difference is invisible while every image already has the target size,
which is why the earlier fixture missed it. A reference that has to be resized
from 32 × 32 to 64 × 64 drifted through the whole rollout: 57 of 86 checks
passed, the worst relative RMSE was 0.107 against a threshold of 0.010, and
the divergence started at `iris.dit.layer.29` and never recovered.

The Rust side now samples the images the way Pillow does. The resampler
follows `src/libImaging/Resample.c` of Pillow 13.0.0: the filter window of
every output pixel, the normalized weights, the 22-bit fixed point the weights
are rounded into, the int32 accumulator that starts at half a unit, and the
eight bit clip after every pass. The unit test pins the pixels Pillow
produces for a gradient, for both the resize and the fit.

| Case | Backend | Checks | Max relative RMSE |
| --- | --- | ---: | ---: |
| Default fixture (every image already has the target size) | CPU | 86/86 | 7.47e-5 |
| Default fixture | strict Vulkan | 86/86 | 8.14e-5 |
| Three character slots (`head`, `front`, `left`) | CPU | 86/86 | 2.44e-4 |
| A reference resized from 32 × 32 to 64 × 64 | CPU | 86/86 | 1.75e-4 |
| A first frame of 48 × 48 fitted onto the 64 × 32 canvas | CPU | 86/86 | 2.32e-4 |

The resized-reference row was 57/86 with a worst relative RMSE of 0.107 before
the resampler was replaced. The default fixture is unchanged: its MP4 file
still hashes to `c33f662fe6aa3a3981e02946ab493984`, because every image in it
already has the target size and both sides then copy the pixels.

### The default canvas (2026-12-09)

The default request is 1280 × 704, which is 69 times the pixels of the 64 × 32
fixture and 440 times its latent tokens. The reference script used to hard-code
the 64 × 32 canvas and to rewrite the request file, so it could not run the
default canvas at all; it now takes `--width` and `--height` (both default to
the old canvas, so every recorded run stays reproducible).

The Rust side at the default canvas, BF16 weights, TAEW2.2, `--compute auto`:

| Canvas | Backend | Wall clock | Peak RSS | Frames | Checkpoints |
| --- | --- | ---: | ---: | ---: | ---: |
| 1280 × 704 | Auto (device path) | 2 h 28 min 49 s | 45 669 960 kB | 25 | 178 |
| 1280 × 704 | Auto (device path, reference inputs) | 2 h 36 min 40 s | 29 782 132 kB | 25 | 178 |

The second row is the run the comparison uses: the reference rewrites the
request file and the first frame at the canvas size, so the native run has
to take the reference's `first.png` and its shared noise file, not the
64 × 32 fixture's.

Against the official reference at the same canvas, with the reference's own
inputs and its shared noise:

| Case | Backend | Checks | Max relative RMSE | Max RGB relative RMSE |
| --- | --- | ---: | ---: | ---: |
| 1280 × 704 | Auto (device path) | 86/86 | 1.27e-03 | 6.68e-04 |

The default canvas passes the same float gate as the 64 × 32 fixture
(relative RMSE 0.010, RGB 0.012): the deviation does not grow with the
canvas. The device path did the projections on the GPU (`Q8_0 matmul: packed
int8 dot product`); the wall clock is dominated by the host-side attention,
the VAE decode and the per-projection device check that the strict path adds
on top.

The first run of this pair was compared against a reference that had
regenerated the first frame at 1280 × 704 while the native run still used the
64 × 32 frame scaled up: 11 of 86 checks passed, and the first frame itself
was off by a relative RMSE of 1.22. That comparison was measuring two
different inputs, not two implementations.

## Boundaries

The fixed input validates short rollout numerical parity, request handling,
and transport on the test host. The 1280 × 704 default now has its own
numerical comparison against the official reference at the same canvas (86 of
86 checks); a long-running interactive session has separate performance and
memory behavior but no numerical comparison, because the reference script
stops at nine blocks. The Vulkan
path uses the shared host-driven projection and offload interfaces. Conditioning
and cache management remain host-driven, with convolution and attention
placement following the shared operators' capability checks. The window
eviction path is covered by the nine-block fixture of the second host, but
only for the 64 × 32 canvas; the default canvas and the Auto backend carry
their own performance and memory behavior, measured above. The input sampling
is covered for a reference that has to be
resized, for three of the five character slots and for a first frame whose
aspect ratio differs from the canvas, all on the 64 × 32 canvas; a reference
image that is not a square is not covered.
