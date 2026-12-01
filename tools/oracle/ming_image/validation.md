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

## Repeat on the replacement Linux session

On 2026-11-30, the replacement instance fetched the pinned 52,881,462,331-byte
package directly from ModelScope. All 16 weight shards passed their published
size and SHA-256 checks. The Q8_0 converter reproduced the original GGUF hash
and its exact 26,947,367,424-byte size.

The fixed lower-index and stock top-k runs used the same official BF16
text model, prompt, and GPU. Token IDs, M-RoPE positions, input embeddings,
and layer 1 activations matched. Changing the tie-break alone moved the final
normalized hidden state by 0.42403 relative RMSE and the direct condition by
0.09090. The connector output stayed within tolerance at 0.00835. The first
deterministic Rust comparison ran on the later instance below.

The stable-router reference generated a 1024 × 1024 RGBA PNG in one and
three F32 diffusion steps. The stock router reference also generated a
1024 × 1024 RGBA PNG in three BF16 diffusion steps. The stable-router edit
text stage ran with a transparent RGBA reference. The first F32 edit attempt
ran out of shared GPU memory in a 3D convolution. The replacement SSH endpoint
disconnected during the retry and before a Rust release binary could be run.

The self-review found that Pillow resamples RGBA in premultiplied form. The
Rust edit preprocessor and output resize now follow that alpha handling.
A Pillow fixture caught transparent RGB bleeding into the neighboring pixel
before the fix and passed afterward. On macOS, the reviewed branch had
1,868 passing library tests against 1,850 on the base. Both runs had the
same 12 failures in Qwen Drive, NEON block quantization, and RoPE.

The official BF16 loader casts the Qwen2 connector and conditioning
projections, including norms and biases. Rust now casts those F32 parameters
and keeps BF16 boundaries for the direct RMSNorm and projection, with F32
accumulation. The projection matched a two-row PyTorch 2.9.1 CPU
fixture within 0.002 absolute error on the default and scalar paths. The
old F32 path produced 2.277493 where PyTorch produced 2.28125. The text
comparison includes the output of the first MoE layer as a checkpoint.
The published tokenizer was verified by SHA-256 and streamed into the
generation and edit token fixture. Full-checkpoint text and image gates
still need a run with the fix.

On the next Linux session, a same-host probe against the pinned PyTorch
confirmed the seeded-noise error came from the Box–Muller angle. ATen's
AVX2 kernel rounds the `2π` constant to F32 before multiplying. The generic
kernel rounds after multiplication. The updated Rust RNG passed the
unchanged `1e-6` gate on four complete latent arrays, with maximum absolute
error `4.7684e-7`. Its tolerance fixture covers the default and AVX2 forms.
The Rust CLI and HTTP renders remain separate runtime gates.

The same host built both release-fast binaries from `9e7ec46f0` with Vulkan
and parity tracing enabled. At the last log snapshot, one-step CPU and
strict Vulkan renders had started with the original checkpoint. Vulkan
identified RADV NAVI31 and completed warmup. The HTTP run was queued behind
the CPU render. The SSH tunnel closed before a completed PNG, generation
submission count, or Q4_K export hash could be collected.

The macOS library run for `9e7ec46f0` reported 1,869 passing tests against
1,850 at the base. The same 12 tests failed in both runs. Rustfmt, x86
dispatch regressions, and the Vulkan build and shader checks passed in CI.

## Full-weight deterministic text comparison

A new Linux instance downloaded and verified all 16 ModelScope shards. The
release-fast CLI and server built from `851146a1` with Vulkan and parity
tracing. Independently decoding the full Q8_0 GGUF with its reproduced
SHA-256 completed and produced the official checkpoint layout on the host.

The fixed seed 42 and 1024 × 1024 text-to-image case compared Rust CPU
against official PyTorch on ROCm with lower-index ties. All 294 token IDs,
882 positions, and input embeddings matched exactly. The existing text
gates are cosine ≥ 0.999 and relative RMSE ≤ 0.05.

| Checkpoint | Cosine | Relative RMSE | Gate |
| --- | ---: | ---: | --- |
| Bailing layer 1 | 0.999999 | 0.001720 | Pass |
| Bailing layer 2 | 0.999995 | 0.003159 | Pass |
| Bailing layer 5 | 0.999992 | 0.004000 | Pass |
| Bailing layer 12 | 0.999892 | 0.014761 | Pass |
| Bailing final normalized state | 0.965273 | 0.263442 | Fail |
| Direct condition | 0.998297 | 0.058397 | Fail |
| Connector input projection | 0.989655 | 0.143553 | Fail |
| Connector hidden state | 0.999894 | 0.014582 | Pass |
| Connector condition | 0.999983 | 0.005796 | Pass |

This initial sampled trace first failed at the final normalized state.
It collected layers 12 and 20 across that interval. Both runtimes now
trace every layer and its MoE routing inputs and decisions.
The single-layer replay uses the official input tensor, token IDs, and
positions for the selected block. Synthetic dense and MoE fixtures verified
the replay entry and its failure gate. The later full-weight replay is
recorded below.

The official block replay also accepts a Rust text trace. A two-layer
Safetensors fixture covered a dense block, a routed block, and the final
normalization using the pinned PyTorch implementation. Both output
checkpoints passed. Perturbing the expected routed output gave relative
RMSE 1.59958 and exit status 1. The published Safetensors headers list all
57 MoE router biases as BF16, matching the reference runtime dtype.

The official F32 one-step reference produced a 1024 × 1024 RGBA PNG
with SHA-256
`ec373eb68e8be7604a1a487f9be36e2df73eaa891b06450bf2e656d718c766ef`.
Rust CPU reached the DiT transformer with the original weights. RADV
25.2.8 reported an accelerated device, and the strict Vulkan render was
queued behind the official runs. SSH refused the connection before Rust
PNGs or further numerical results could be collected.

On the next Linux instance, prebuilt x86-64 CLI, server, and test executables
from `a567521bd` were transferred and verified by SHA-256. All 16 model shards
were downloaded and verified on the instance. The focused checks reported
17 passing Ming model tests, 4 passing HTTP tests, and 7 passing Python
converter and oracle tests. The CPU CLI completed text conditioning in
256.346 seconds with eight threads and reached DiT. Strict Vulkan identified
RADV NAVI31. The SSH endpoint closed before the final PNG and complete
device-dispatch trace could be collected.

## Same-input text replay and Vulkan attention

On 2026-12-01, all 16 shards were verified again on the EPYC 9334 and NAVI31
host. With identical Rust block inputs, the BF16 official ROCm replay passed
all four checkpoints with stable lower-index router ties.

| Block output | Cosine | Relative RMSE |
| --- | ---: | ---: |
| 13 | 0.999999597 | 0.000897 |
| 16 | 0.999999505 | 0.000995 |
| 19 | 0.999999399 | 0.001097 |
| 20 with final RMSNorm | 0.999980428 | 0.006258 |

The image expert sets still differed on 2–6 of the 256 image rows per block.
In the full-stack run, layers 1–16 passed. Layer 17 was the first to cross
the cosine gate, at cosine `0.998780` and relative RMSE `0.049391`. Layer
18 first crossed the relative RMSE gate, at `0.056810`. The direct
conditioning failure reproduced at relative RMSE `0.058397`.

Feeding official layer 16 into the Rust layer 17 replay passed with cosine
`0.99999985` and relative RMSE `0.00054287`. In the full-stack traces, the
relative RMSE of the input to layer 17's router was `0.275422`. The expert
set differed in 195 of 256 image rows and 17 of 38 text rows. The reproduced
gap grows across layers with independently computed hidden states and
routing decisions.

The untiled strict Vulkan CLI completed text conditioning in 197.059 seconds
with 12 host threads and reported 78 Vulkan submissions before RADV lost
the device at DiT `noise_refiner.0`. The isolated 30-head, width-128
attention probe ran all 4096 queries and keys with 128 queries per submission.
It passed with both full and reduced query arena capacities. In both cases
the sampled worst relative error was `5.222e-6` against the `8e-4` limit.
Ming's Vulkan attention now submits up to 128 queries at a time and attends
over the full set of keys in each submission.
The Ming runtime regression passed at 4097 queries and keys, with sampled
worst relative error `6.643e-6` against the `8.001e-4` limit.
With the released weights, the tiled strict CLI dispatched both the
4096-row image attention and 4388-row combined attention on RADV and
advanced into the DiT blocks. The first 4096-row result had sampled worst
relative error `2.572e-6` against `8e-4`. The SSH endpoint refused new
connections before the final PNGs or isolated diffusion comparisons could
be collected.

The query tiles now reuse a single K/V upload per attention call. The
4097-row regression on Apple M3 Max with MoltenVK 1.4.2 passed its existing
sampled CPU comparison while reducing host writes from 4,216,304,640 bytes
to 188,789,760 bytes. The existing MiniCPM-V full and windowed Vulkan
attention regression passed on the same host before and after the change.
The upload change still needs a real-weight RADV run.

## Coverage

The initial real CLI trace reached text conditioning and DiT on CPU and
strict Vulkan. Strict Vulkan reported 951 cumulative submissions, including
67 static transfers, while running native BF16 DiT weights. This earlier
build offloaded only DiT projections. The implementation now also dispatches
DiT attention and eligible decoder convolutions through shared device
operators. The tiled run verified real DiT attention dispatch. The final
decoder dispatch and end-to-end result remain pending.

| Weight | CPU, CLI / HTTP | Auto, CLI / HTTP | Strict Vulkan, CLI / HTTP |
| --- | --- | --- | --- |
| Original mixed BF16/F32 safetensors | CLI reached DiT and full-stack text parity failed. HTTP started and malformed requests returned 400. Completed Rust images pending. | Server accepted requests. End-to-end and fallback evidence pending. | CLI ran DiT projections and attention on RADV. End-to-end and HTTP runs pending. |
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
The isolated DiT and VAE test and Rust PNG results remain pending after
the SSH endpoint closed. The full-stack text gate still fails after layer
16. Compare the stock and stable routers with the same diffusion dtype to
quantify their effect on the generated image.
Run native and mixed quantized formats under CPU, Auto, and strict Vulkan
through both entry points, compare the exact stage ordering and numerical
gates, and record actual backend counters and same-host performance. The
reference 1024 × 1024 timings are in [performance.json](performance.json).

For the same-GGUF comparison, the [reference command](README.md#compare-a-gguf-against-the-official-pipeline)
reconstructs the official safetensors layout with upstream block decoding.
All ten export formats reopened with the expected tensor shapes on small
fixtures. The Q8_0 fixture also matched the expected dequantized values.
Real-weight comparisons still require a working inference host.
