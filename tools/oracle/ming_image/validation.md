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

The Qwen2 connector and conditioning projections also apply the BF16 cast
to F16 GGUF parameters. In the same two-row fixture, the F16 loading path
previously produced `0.53515625` where PyTorch produced `0.5390625`.
The F32 and F16 storage cases now use their own PyTorch 2.9.1 CPU reference
values and pass the `0.002` absolute tolerance on both Rust paths.
The full-checkpoint F16 run is recorded below.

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

The later all-block CPU replay gave every BF16 block the matching Rust
input, with lower-index ties and the captured router dtypes. All 20 outputs
passed. The final normalization had the highest relative RMSE, `0.00259847`
with cosine `0.999996627`. An independent F32 diagnostic used the released
weights and identical starting embeddings, with F32 activations and routing
in both runtimes. All 20 checkpoints passed with worst relative RMSE
`0.00206249` at the final normalization. Changing only the official CPU
replay precision from F32 to BF16 moved that final state by relative RMSE
`0.461999`, measured against the official F32 state.

The official CPU probe with the observed ROCm router dtypes independently
processed the fixed generation prompt. It first failed at Bailing layer 18.
Relative RMSE was `0.223514` at the final normalization and `0.0549213` at
the direct condition, with a text gate of `0.05`. A continuation from the
same embeddings that shared the Rust expert IDs and weights at each layer
passed all 20 blocks. Its maximum relative RMSE was `0.0221991` at the
final normalization.

On the EPYC 9334 instance on 2026-12-02, the pinned CPU reference replayed
the Q5_K generation trace from the same initial embeddings using the exact
GGUF, BF16 activations, and stable lower-index routing. The RMSNorm probe
changed only the mean of the F32 squares to an F64 reduction followed by an
F32 cast, `rsqrt` to `sqrt().reciprocal()`, or both. All variants retained
the same BF16 rounding boundaries.

| Reference RMSNorm | Layer 1 relative RMSE | First sampled layer outside gate | Final relative RMSE | Layer 19 differing image routes (256 rows) |
| --- | ---: | ---: | ---: | ---: |
| Pinned implementation | 0.00131631 | 17 | 0.233035 | 198 |
| F64 reduction | 0.00103189 | 18 | 0.229152 | 214 |
| Square root and reciprocal | 0.00131631 | 18 | 0.236822 | 208 |
| Both changes | 0.00103189 | 18 | 0.235449 | 204 |

The lower first-layer error from the F64 reduction still led to a final
relative RMSE above `0.05` in every run.

The non-autocast official CPU gate was also tested with F32 routing and
the same BF16 hidden states. The final relative RMSE between the original
and F64-reduction RMSNorm runs was `0.133239` with F32 routing and
`0.215480` with BF16 routing. The last block changed the expert set in
125 and 193 image rows, respectively, out of 256. Each pair used a fixed
thread count, three for the F32 pair and five for the BF16 pair. With the
pinned RMSNorm, switching routing precision changed the selected experts
in 241 of 256 image rows by layer 2. The F32 router probe exceeded the
same `0.05` final-state gate. Rust keeps the published BF16 routing dtypes.

For the edit prompt, all 20 Bailing blocks also passed when given matching
BF16 inputs, with a worst relative RMSE of `0.00341338`. In the independent
edit, the embedding input already exceeded the gate. Matching the router
dtypes reduced the direct condition error to `0.250210`. The reference
image embeddings still measured `0.0941103`.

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

## Real-weight generation and decoder comparison

On 2026-12-01, an EPYC 9334 instance with RADV NAVI31 verified all 16 shards
and built both release-fast binaries from `b4d29ed1f`. The released tokenizer
case and the 4097-row Vulkan attention regression passed on the instance.
The attention regression counted 188,789,760 host-write bytes for Q/K/V
after warmup. The real strict Vulkan CLI completed 34 DiT attention calls
and 37 decoder convolution calls on the device, with 6,015 cumulative
submissions.

For the fixed WELCOME sign prompt, seed 42, and one sampling step, both native
CLIs and `POST /v1/images/generations` under CPU returned 1024 × 1024 RGBA
PNGs. The CPU CLI and HTTP images had zero pixel error. CLI CPU and strict
Vulkan passed all 45 checks for conditioning, noise, DiT, latent and decoder
outputs. The final latent had relative RMSE `9.5101e-6` against the `0.03`
gate. Their PNG MAE was `0.001374` against the `6.0` gate, with a maximum
channel difference of one byte. The concurrent run timings are in
[performance.json](performance.json).

With the same Rust text conditioning and seed, pinned official F32 PyTorch
on the same machine's CPU passed comparisons for all 30 DiT blocks against
both Rust backends. The Rust CPU and Vulkan latent relative RMSE values were
`4.6074e-6` and `8.2617e-6`. Their PNG MAE values against the official image
were `0.0004652` and `0.0010183`.

Running the pinned official F32 VAE on the CPU CLI's exact latent isolated
the decoder. Relative RMSE was `9.1404e-8` after post-quant convolution and
`5.0608e-7` before clamping, within the `0.08` gate. The PNG MAE against Rust
was `2.3127e-5`. The older reference recorded its decoder output after
clamping, which added `0.017802` relative RMSE on this case. The reference
now captures the decoder tensor before clamping. The PNG comparison covers
the clamped and quantized output.

PyTorch ROCm initialized and allocated the first eight BF16 elements but
stalled at `fill_`. The minimal test timed out with exit 124 both with the
default environment and with SDMA disabled. The VAE comparison used the
pinned F32 implementation on the same machine's CPU.

The independent PyTorch CPU text run used F32 router logits. Its first
failed relative RMSE check was layer 6 at `0.055781` against `0.05`.
Direct conditioning was `0.103912`. The pinned ROCm run above used BF16
router logits and first failed at layer 17. The independent CPU text and
F32 diffusion pipeline gave PNG MAE `8.2313` against the `6.0` gate and
alpha MAE `13.3400` against `10.0`. A CPU replay with the captured ROCm
router dtypes first failed at layer 18, with cosine `0.998882` and relative
RMSE `0.047285`.

The native strict Vulkan CLI also edited a 512 × 512 RGBA reference, producing
a 1024 × 1024 RGBA PNG. RADV ran the 8192-row noise refiner and 9064-row
joint attention. In the independent official CPU edit text stage, all token
IDs and M-RoPE coordinates matched. Before the RoPE fix, the reference-image
embeddings measured relative RMSE `0.104585` against `0.05`. The first HTTP
CPU edit request reached inference and timed out after 42 minutes.

Feeding both editing pipelines the same RGB-alpha reference tensor, text
conditioning and seed passed all 47 checks. The Rust Vulkan output had
relative RMSE `2.7704e-5` for the VAE encoder mean and `2.5206e-5` for the
final latent. Its PNG MAE was `0.000599` against pinned F32 PyTorch on CPU.
Both HTTP Auto requests dispatched DiT attention to RADV and returned
1024 × 1024 RGBA PNGs. Generation had MAE `0.000793` against the CPU CLI.
The edit had MAE `0.000825` against the strict Vulkan CLI on the same
reference image, with a maximum channel difference of one byte.
The strict Vulkan HTTP generation also completed on RADV. Its PNG had MAE
`0.001374` and a maximum channel difference of one byte against CPU HTTP.
The strict Vulkan HTTP edit then returned HTTP 200 with a 1024 × 1024 RGBA
PNG that matched the CLI edit pixel for pixel. The server reported 17,821
cumulative Vulkan submissions after both requests.
The CPU HTTP edit retry returned HTTP 200 in 4,823.921 seconds with 12 host
threads. Against the strict Vulkan CLI edit, its PNG had MAE `0.001553`
and a maximum channel difference of one byte.
On the later EPYC 9334 instance, explicit CPU CLI editing also returned a
1024 × 1024 RGBA PNG from the original Safetensors. The `edbf2de67` build
took 6,133.374 seconds with five host threads and concurrent workloads.
The runtime recorded 208 CPU dispatches and zero Vulkan submissions.

The real Q8_0 GGUF also produced a 1024 × 1024 RGBA PNG under strict Vulkan.
Against the unquantized Vulkan render at the same prompt and seed, its
pixel MAE was `19.964` with alpha-channel MAE `49.353`. Both exceed the
existing image gates. Using the same pack dequantized independently into
F32 and the same Q8_0 conditioning, the relative RMSE values were `0.021832`
for DiT velocity and `0.038090` for the latent, with a `0.03` gate for each.
The decoder output also exceeded its `0.08` relative RMSE gate at `0.116226`.

Ming DiT now keeps F32 activations with packed weights through the shared
weight-only projection mode. The same Q8_0 pack and conditioning passed all
45 checks on strict Vulkan. Latent relative RMSE was `8.4928e-6`, raw decoder
relative RMSE was `2.6080e-5`, and PNG MAE was `0.000859` against the
independently dequantized F32 reference. The Q8_0 result compared with the
unquantized render had PNG MAE `23.608` and alpha MAE `56.952`.
The Q8_0 CPU CLI passed the same 45 checks with latent relative RMSE
`4.7843e-6`, raw decoder relative RMSE `1.2500e-5`, and PNG MAE
`0.000440` against that F32 reference. Its image differed from the Q8_0
strict Vulkan image by MAE `0.001239` and at most one channel value.
An explicit CPU CLI edit on the later Linux instance received the same
Q8_0 GGUF and returned a 1024 × 1024 RGBA PNG in 6,346.168 seconds with
five host threads. It recorded 208 CPU dispatches and zero Vulkan submissions.

At `c6ac6d0`, Q8_0 HTTP Auto returned 1024 × 1024 RGBA PNGs for generation
and reference editing. Each request logged 34 Vulkan attention calls and
37 Vulkan decoder convolution calls on RADV. Generation differed from
the strict Vulkan CLI by PNG MAE `0.0001047` and at most one channel value.

The packed text projection now uses weight-only matmul and keeps the existing
BF16 activation boundaries. The previous projection could round small
activations to zero in its second quantization step. An independent Bailing
stack replay preserved the reconstructed Q8_0 weights in F32 for each
packed linear and cast projected values back to the input dtype. Relative
RMSE against this replay fell from `0.00761985` to `0.000971977` at the
first block and from `0.261593` to `0.239266` at the final normalization.
The final normalization still exceeds the text gate.

The Bailing replay now reads the GGUF block by block with an independent
decoder. In a two-block fixture
using the pinned official code, perturbing the saved first-block output
moved the second-block same-input comparison to relative RMSE `1.04632`.
Starting from the saved embeddings and chaining the official blocks gave
`0.00139419` against the same second-block checkpoint. A packed projection
fixture also detects a second BF16 weight cast under autocast. [Commands](README.md)

The full PyTorch BF16 loader casts those reconstructed weights again.
Against that full-model reference, first-block relative RMSE changed from
`0.00766672` to `0.00409491`, the connector condition from `0.00570276`
to `0.00555246`, and the direct condition from `0.0460778` to `0.0552014`.
The direct condition missed the cosine gate before and after the change.
On the original Safetensors, the first and last hidden states and both
conditioning tensors matched the previous Rust trace byte for byte.

## Vision rotation and regression

The Rust and official eager CPU preprocessing produced identical patch tensors
for the 512 × 512 edit reference. In a block-0 replay with the same F32 patch
embeddings, QKV projection had relative RMSE `1.8607e-7`. Applying the old
Rust rotary kernel raised it to `0.0023521`. That kernel rounded each product
to BF16. The official vision tower computes both products and their sum in
F32, then casts the rotated tensor back to its activation dtype.

Ming now uses the shared F32 rotary kernel before rounding the vision queries
and keys to BF16. The fix was checked on the EPYC 9334 with the same weights
and reference image. The F32 diagnostic used the native stored weights and
the same BF16-preprocessed input in both runtimes.

| Paired eager vision comparison | Final cosine after fix | Final relative RMSE before → after | Gate |
| --- | ---: | ---: | --- |
| F32 activation diagnostic with the same final BF16 cast | 0.999998626 | 0.0598534 → 0.00165744 | Pass |
| Native BF16 activation boundaries | 0.995571442 | 0.104585 → 0.0941103 | Fail |

The corrected F32 output before the final cast had relative RMSE
`0.0000396053` and cosine `0.999999999`.
The native comparison passes the existing vision bound when both pre-fix
runtimes receive the same BF16 block-15 output, with relative RMSE
`0.0275601` and cosine `0.999620284`. The independent native error continues
to accumulate across blocks. The gates remain cosine ≥ 0.999 and relative
RMSE ≤ 0.05.

With the same BF16 inputs, weights and eager model, the two official CPU
runs with oneDNN enabled and disabled differed by relative RMSE `0.0912039`
at the final vision embedding. Rust measured `0.0941103` and `0.0964071`
against those two runs. The existing gate applies to the independent runs.

The replacement EPYC 9334 host replayed the first global attention block
(zero-based block 7) with the same 2,304 × 1,280 BF16 block-6 tensor in both
official CPU configurations. The full block output differed by relative
RMSE `4.64765e-4` with oneDNN on and off. Sharing the projected QKV reduced
that difference to `2.70970e-4`. A temporary test at `d1767a31` called
Rust's production `Block::forward` on the same tensor with two CPU threads.
Against the oneDNN-on and oneDNN-off outputs, relative RMSE was `5.84295e-4`
and `5.08443e-4`, respectively. Both cosines exceeded `0.9999998`.

A follow-up test at `fb14711d` ran the entire Rust vision implementation
with the same official input at each block. It checked the patch projection
and all 32 blocks in window order, then ran the merger, projection, and
normalization on the official final block state. All 34 checkpoints passed
the existing vision gates. The largest relative RMSE was `0.00132605` at
zero-based block 15. The final embedding measured `0.00107349` and cosine
`0.9999994238`. The independent full vision chain remains above `0.05`.

The normal CLI at `c6ac6d0` reproduced the native vision result on the same
reference image. Its token IDs and M-RoPE coordinates matched the official CPU
edit trace exactly. The connector and direct conditions had relative RMSE
`0.00948570` and `0.304402`, respectively.
Auto ran all 30 joint DiT attention calls on RADV and reported 11,704
cumulative submissions. The CLI returned a 1024 × 1024 RGBA PNG.
Against a separate official CPU edit with independent text conditioning and
F32 diffusion, the CLI output had PNG MAE `15.8940` and alpha-channel MAE
`52.8609`. Both exceed the unchanged image gates of 6 and 10 for this
one-step, seed-42 reference edit. Relative RMSE was `0.00142537` for the
input reference pixels, `0.00213175` for the VAE encoder mean, and
`0.0889968` for the final latent.

The edit preprocessor now also applies the official BF16 input cast before
the VAE encoder. The Pillow and PyTorch fixture checked four RGBA channels
against a maximum absolute error of `1e-6`. The previous code produced
`0.003921628` for a resized alpha value of 128, compared with the official
`0.003936768`. The fixture passed after the cast. The end-to-end edit
metrics above are from the earlier revision.

On the next Linux session, the split official probe now saved the reference
tensor after the published input cast, transferring it to CPU for the
diffusion stage. The previous snapshot retained the F32 processor output.
With the released weights and a 512 × 512 transparent PNG, the saved
`[1, 4, 1024, 1024]` BF16 tensor matched the pinned processor followed by
the BF16 cast with maximum absolute error `0` against the `1e-6` limit.

After updating the branch to upstream `c6ee7632e`, the macOS release-fast
library run with `vulkan,parity-trace` passed 2,084 tests. The upstream run
passed 2,063 with the same nine failing cases. The 19 Ming model checks,
four image-route checks and the Vulkan weight-only projection fixture all
passed. Both revisions expose nine Cargo binary targets.

The macOS `release-fast` library suite passed 1,924 tests at `c6ac6d0`
and 1,904 at base `d700e2e`, with zero failures in either run. The new
vision rotation fixture failed before the fix and passed afterward. The
base and branch resolved the same nine Cargo binary targets.

## Native GGUF Auto CLI

On a later EPYC 9334 Linux instance on 2026-12-01, the published checkpoint
downloaded directly from ModelScope and all 16 weight shards passed SHA-256.
The native and Q8_0 exports reproduced the hashes below. The F16 export
completed at 48,598,962,144 bytes.

The prebuilt x86-64 CLI at `63dd4e9e` returned a 1024 × 1024 RGBA PNG from
native GGUF with Auto, eight host threads, seed 42 and one step. Vulkan
completed 5,912 cumulative submissions. Wall time was 369.755 seconds with
concurrent exports and reference inference.

The independent official CPU text comparison matched token IDs and M-RoPE
positions exactly. Embeddings passed their tolerance as part of the 22 of
27 passing checks. Layer 18 was the first outside tolerance. Relative RMSE
was `0.0011331` at layer 1,
`0.223514` at the final normalized layer, `0.0549213` for the direct
condition, and `0.00511131` for the connector condition. With independently
computed conditioning in the two runtimes, 22 of 45 diffusion and decoder
checks passed. The final latent's relative RMSE was `0.0814524` and the
PNG MAE was `15.5072`, above their respective `0.03` and `6` gates.
The connection closed before the current Q8_0 CLI and matched-condition
native-GGUF comparisons returned results.

## Q8_0 chained replay on the replacement host

The replacement EPYC 9334 instance verified all 16 ModelScope shards and
reproduced the Q8_0 SHA-256. Its 48,598,962,144-byte F16 export had SHA-256
`3c7a7a08b558883598f471cbcf63996a1f369088935b7e881fd956a1264b8d25`.

The Q8_0 Auto HTTP generation used the Rust binaries from `d7a55a6f`.
Starting from the same Rust embeddings, the official CPU replay chained
all 20 Bailing blocks with the exact Q8_0 pack, F32 weight-only projection,
BF16 activations and lower-index ties. Its first 17 checkpoints passed.
Layer 18 was the first failure, with cosine `0.99879582` against `0.999`
and relative RMSE `0.04907967` against `0.05`. Layer 19 exceeded both gates.
The final normalized state had relative RMSE `0.24221935`.

The HTTP trace reached DiT on RADV with at least 2,915 cumulative Vulkan
submissions. SSH closed before the final response and edit trace could be
collected. The Linux Python converter and Oracle suites passed all 10 tests.

## Q8_0 HTTP and F16 conditioning on the next Linux instance

On 2026-12-01, the next EPYC 9334 and RADV instance reproduced both the
Q8_0 and F16 pack hashes after directly downloading and verifying the
16 ModelScope shards.
At `63acd4c`, the Q8_0 Auto generation route returned HTTP 200 with a
1024 × 1024 RGBA PNG in 309.645 seconds. The edit route returned HTTP 200
with a 1024 × 1024 RGBA PNG in 731.928 seconds. Each server recorded 34
Vulkan DiT attention calls and 37 Vulkan decoder convolution calls. The
edit's reference pixels passed against the pinned preprocessor with
relative RMSE `0.00141966` against `0.08` and were representable in BF16.
The edit also passed all 47 diffusion and image checks against the
independently dequantized Q8_0 checkpoint with common conditioning and
seed. The reference VAE encoder mean and final latent measured relative
RMSE `3.05114e-5` and `2.25707e-5`, respectively. The PNG MAE was
`0.000614882` against `6`.

The exact-pack chained Bailing replay reproduced the layer 18 failure.
Using the same Rust input for each individual block, all 20 passed and
the worst relative RMSE was `0.00417482`. At block 18, the chained run
selected a different expert set for 189 of 256 image query tokens. The
same-input comparison differed for 3 of those tokens. At the router input,
relative RMSE was `0.258500` in the chained case and `0.000399` in the
same-input case.

The fixed F16 conditioning loader passed three PyTorch comparisons using
the exact F16 GGUF and shared inputs to each projection. The direct,
connector input, and connector output relative RMSEs were `1.59060e-5`,
`2.03853e-5`, and `9.74442e-6` against `0.05`. The initial strict Vulkan
F16 render stopped at DiT `layers.12` with a non-finite down-projection.
The independent F32 replay measured an activation of `68718.65625` at
that down-projection, above F16's maximum finite value `65504`. Ming's
F16 DiT now uses the weight-only projection with F32 activations on CPU
and Vulkan. The grouped Vulkan regression passed for all seven weight-only
formats, including the F16 test with input `131072`.

At `edbf2de67`, the strict Vulkan F16 CLI generated a 1024 × 1024 RGBA PNG
in 336.456 seconds. RADV recorded 6,015 submissions, including 34 DiT
attention calls and 37 decoder convolutions. With the same F16 checkpoint
converted for the pinned official reference, and shared text conditioning
and seed, all 45 F32 diffusion and image checks passed. Final latent
relative RMSE was `7.76268e-6` against `0.03`. The raw decoder output
relative RMSE was `3.91265e-5` against `0.08`. PNG MAE was `0.00146914`
against `6`, with worst-channel MAE `0.00334740` against `10`.

With independently computed text conditioning from the same F16 pack,
Bailing first crossed the cosine gate at layer 18 (`0.998935` against
`0.999`). The final normalized state measured relative RMSE `0.224591`
against `0.05`. DiT caption embeddings measured relative RMSE `0.0313162`
against `0.03`. The final latent measured `0.0599584`. PNG MAE was
`7.51604` against `6`, and alpha MAE was `16.3172` against `10`.
These exceedances keep the F16 path Experimental.

Both F16 strict Vulkan HTTP routes returned 1024 × 1024 RGBA PNGs at
`edbf2de67`. Generation took 356.875 seconds and matched the CLI pixels.
Editing took 718.120 seconds. Each request recorded 34 DiT attention calls
and 37 VAE decoder convolutions on RADV.
On the later Linux instance, Auto HTTP generation returned 200 in
1,042.545 seconds with 5,912 RADV submissions. The explicit CPU CLI
generation with the same F16 pack passed the PNG comparison against that
Auto run with MAE `0.0110109` and a maximum channel difference of one byte.
The edit passed all 47 checks with the same F16 pack and shared
conditioning, reference pixels, and seed. Relative RMSE was `0.000527131`
for the VAE encoder mean and `0.00132048` for the final latent. PNG MAE
was `0.256405`, and alpha MAE was `0.879282`.

The macOS release-fast library suite passed 1,933 tests with zero failures
and 130 ignored at the same code revision. Rustfmt, x86 dispatch regressions,
and Vulkan compilation and shaders passed in the upstream PR checks.

## Additional GGUF formats on the same Linux instance

The six-worker real-weight Q4_K export was 15,399,474,688 bytes, with SHA-256
`d1a7e6ac0cea5b7182284edf8daed40da2c8950ac5cf884454ae306c2be6f44a`.
The strict Vulkan CLI at `63acd4c` generated a 1024 × 1024 RGBA PNG and
recorded 6,015 Vulkan submissions. Comparing against the independently
decoded Q4_K pack with common conditioning and seed passed all 45 checks.
Final latent relative RMSE was `1.07820e-5`, and PNG MAE was `0.00309944`.
The same-pack Bailing replay passed all 20 blocks with shared block inputs,
with worst relative RMSE `0.00198186`. The chained run first failed at
block 19 and finished at relative RMSE `0.218476` against `0.05`.

The 48,598,962,144-byte BF16 and 97,184,151,744-byte F32 packs had SHA-256
`e034ae7e00a065c8b26d57da27a32b6d853e8668754131f6da6b61a6d9a5f694` and
`bef45219b5862c26d6898eedf76dd3a720020cce7e2ef27761db1e60f6b4e166`,
respectively. At `edbf2de67`, both generated 1024 × 1024 RGBA images.
BF16 Auto used 5,912 Vulkan submissions in 251.941 seconds, and F32
strict Vulkan used 6,015 in 360.301 seconds. Both recorded 34 DiT attention
calls and 37 VAE decoder convolutions on RADV.
The independently reconstructed BF16 and F32 packs each passed all 45
checks with shared conditioning and seed. Final latent relative RMSE
was `7.58896e-6` for BF16 and `7.98641e-6` for F32. PNG MAE was
`0.000356674` and `0.000494242`, respectively.

Q4_0 and Q4_1 strict Vulkan CLI generation completed in 266.019 and
275.596 seconds at `edbf2de67`. Each returned a 1024 × 1024 RGBA PNG with
6,015 Vulkan submissions. The 15,399,121,408-byte Q4_0 pack had SHA-256
`6f4b3819d441e1219c53b9ed73005bb64b701cb78ebc5a229c6deca055bd50c6`.
The 16,842,652,160-byte Q4_1 pack had SHA-256
`d493c94b2289e9600e33cd288fe886dbf9b951fd937633d33f1bc0c27c686db0`.
Q4_0 and Q4_1 each passed all 45 same-pack checks with common conditioning.
Final latent relative RMSE was `6.21836e-6` and `7.91492e-6`, respectively.
PNG MAE was `0.000184774` and `0.000205040`, respectively.
The six-worker Q5_K export was 18,286,505,472 bytes, with SHA-256
`8e4ee3223935357e54001ee366ea1fa8a93b407c8101c59e536f93a0d71220b1`.
The strict Vulkan CLI at `edbf2de67` generated a 1024 × 1024 RGBA PNG
in 422.623 seconds with 6,015 Vulkan submissions.

## Entry-point review

Prompt token layout and reference geometry now fail as input errors. HTTP
maps these to 400 and inference failures to 500. The new regression uses
a synthetic tokenizer and a metadata-only GGUF to distinguish the
two paths. The CLI rejects unsupported edit dimensions before opening the
checkpoint components. A CLI smoke using a 4096 × 1 PNG and a metadata-only
GGUF returned the reference aspect error. The final macOS release-fast
library test run passed 1,934 tests with zero failures and 130 ignored.
The Linux Q4_K server built from `155e3d067` returned HTTP 400 for a
video token in a generation prompt, duplicate edit placeholders, and a
4096 × 1 reference. All three replies arrived within 22 milliseconds on
loopback. The x86-64 CLI and server from `fb14711d` were also transferred
and verified by SHA-256. Against the repository Q6_K export, the CLI exited
with the reference aspect error and the server rejected the video token with
HTTP 400. A separate strict Vulkan CLI probe with an absent ICD exited
before writing a PNG and reported that the Vulkan driver was unavailable.
With the same F32 checkpoint and missing ICD, Auto completed the CLI
generation on CPU in 1,282.764 seconds. Its PNG MAE against the strict
Vulkan run was `0.00105453` and its largest channel difference was one
byte. The trace recorded the Vulkan initialization failure and CPU path.
The reviewed Q4_K Auto HTTP generation returned 200 and used RADV. Its
PNG MAE against the strict Vulkan CLI was `0.000336885`, with a maximum
channel difference of one byte.
The SSH session ended before the Q4_K Auto edit, F16 CLI edit, Q5_K
same-pack comparison, and Q6_K export receipts could be collected.

## F16 CLI editing and K-quant validation on the replacement instance

The replacement EPYC 9334 and RADV instance downloaded and verified all
16 shards. Its F16 conversion reproduced the previous SHA-256. The strict
Vulkan CLI at `edbf2de67` edited the same reference with seed 42 and one
step. It returned a 1024 × 1024 RGBA PNG in 1,780.011 seconds while the
CPU and device were shared with other workloads. RADV recorded 11,807
submissions, including 34 DiT attention calls and 37 decoder convolutions.
The CLI PNG had the same SHA-256 as the strict Vulkan HTTP edit on the
previous instance. The pinned F32 CPU reference passed all 47 checks with
the same F16 pack, conditioning, reference pixels, and seed. The encoder
mean and final latent relative RMSE were `0.000527131` and `0.00132048`.
The PNG and alpha MAE were `0.256405` and `0.879282`, respectively.

The Q6_K pack used a temporary compiled implementation of the converter's
inner search on Linux. It passed ten golden payload digests and three
F32/BF16 fixtures. Its first 3,765,487,872 bytes matched the same checkpoint's
partial output from the repository converter. The complete pack was
21,353,975,680 bytes with SHA-256
`17626f007b8eb8ddadc01dfbbd568a50c0ed5e6e5672a10d45c1c5ea15e4c232`.
The repository converter then completed the full Q6_K export with
`--format q6_k --workers 8` in 6,803.706 seconds on the same Linux host.
The 21,353,975,680-byte output matched the complete pack's SHA-256.
On the same instance, subsequent repository exports for native, F32, BF16,
Q8_0, Q4_0, Q4_1, and Q4_K reproduced their previous SHA-256 values. This
put all ten verified GGUF formats on one Linux host. The six-worker Q4_K
repeat completed in 3,273.231 seconds.
The strict Vulkan CLI at `edbf2de67` generated a 1024 × 1024 RGBA PNG
from the pack in 819.027 seconds. RADV recorded 6,015 submissions,
including 34 DiT attention calls and 37 decoder convolutions.
Compared against the independently decoded Q6_K pack with common
conditioning and seed, all 45 checks passed. Final latent relative RMSE
was `7.82191e-6`, and PNG MAE was `0.000389099`.

Using the repository export, strict Vulkan HTTP generation returned 200
and the same PNG as the strict Vulkan CLI. The server built from
`155e3d067` recorded 34 DiT attention calls, 37 VAE decoder convolutions,
and 6,015 total submissions in 1,311.947 seconds. Explicit CPU CLI
generation at `edbf2de67` finished in 2,167.141 seconds and had PNG MAE
`0.000456572`, with a maximum channel difference of one byte against the
strict Vulkan CLI. Both used six host threads and ran concurrently.
The same strict Vulkan server returned HTTP 200 and a 1024 × 1024 RGBA PNG
for the reference edit in 1,957.754 seconds. The edit recorded 34 DiT
attention calls and 37 decoder convolutions, bringing the two-request
submission count to 17,821. The strict Vulkan CLI edit finished in 982.347
seconds with 11,807 submissions. The CLI and HTTP edit PNGs had identical
SHA-256 and zero pixel error.
The explicit CPU CLI edit finished in 7,117.449 seconds with six host
threads and zero Vulkan submissions. PNG MAE against the strict Vulkan CLI
edit was `0.00230598`, with a maximum channel difference of one byte.
The Auto HTTP generation returned 200 in 914.431 seconds and recorded
5,912 RADV submissions, including 34 DiT attention calls and 37 decoder
convolutions. PNG MAE against strict Vulkan was `0.000535488`, with a
maximum channel difference of one byte.
The Auto CLI generated the same PNG in 371.252 seconds and also recorded
5,912 submissions on RADV.
Auto HTTP editing returned 200 in 2,078.110 seconds and brought the
cumulative RADV submission count to 17,615. PNG MAE against the strict
Vulkan CLI edit was `0.0000958443`, with a maximum channel difference of
one byte.
The Auto CLI edit ran in 990.348 seconds with 11,704 RADV submissions and
matched the Auto HTTP PNG by SHA-256.

On the replacement instance a temporary compiled Q5_K search reproduced
the entire SHA-256 of the Q5_K pack previously produced by the repository
converter. Strict Vulkan generated the same PNG checksum as the previous
instance. The repeat took 519.207 seconds and recorded 6,015 device
submissions. The F32 reference decoded the same pack independently.
With common conditioning and seed, all 45 checks passed. Final latent
relative RMSE was `6.95855e-6`, and PNG MAE was `0.000223398`.
Explicit CPU CLI generation with the same Q5_K pack finished in 2,020.661
seconds on six host threads. PNG MAE against strict Vulkan was `0.000248909`
with a maximum channel difference of one byte.
Explicit CPU CLI editing finished in 5,094.885 seconds with six host
threads and zero Vulkan submissions. PNG MAE against the strict Vulkan
CLI edit was `0.00502324` and the maximum channel difference was one byte.
The Q5_K Auto HTTP generation from `155e3d067` returned 200 in 1,026.261
seconds. It recorded 5,912 RADV submissions, including 34 DiT attention
calls and 37 decoder convolutions. PNG MAE against the strict Vulkan CLI
was `0.0000517368`, with a maximum channel difference of one byte.
The Auto CLI generated the same PNG in 353.542 seconds and also recorded
5,912 submissions on RADV.
Auto HTTP editing also returned 200 in 2,416.753 seconds with 34 RADV DiT
attention calls and 37 decoder convolutions. The strict Vulkan CLI edit
finished in 999.372 seconds with 11,807 submissions. The two 1024 × 1024
RGBA images had MAE `0.000444651` and a maximum channel difference of
one byte with the same reference image and seed.
The Auto CLI edit matched the Auto HTTP PNG by SHA-256. It took 915.098
seconds and recorded 11,704 RADV submissions.
Strict Vulkan HTTP generation returned 200 in 1,420.880 seconds with
6,015 submissions and zero pixel error against the strict Vulkan CLI.
Its HTTP edit returned 200 in 2,968.531 seconds. The cumulative submission
count reached 17,821 and the edit PNG matched the strict CLI PNG by SHA-256.

## macOS Q5_K export and same-weight comparison

On December 3, the repository converter on Apple M3 Max with NumPy 1.26.4
produced an 18,286,505,472-byte Q5_K pack with SHA-256
`94314cb5c50f0e802026843c3ed91e394a6407e40fb36a0396d33801aa48f123`.
The temporary compiled search reproduced the Mac hash. The Linux export
above has a different hash. The Mac readback matched the tokenizer and all
16,302 tensor names, shapes and storage types against the source contract.
An independent decoder sampled finite Q5_K blocks in the text, connector,
projection and transformer components.

The pinned PyTorch reference independently decoded the Mac pack's DiT and
VAE weights. Rust Auto and the reference used the same saved text condition,
noise and schedule. All 41 compared DiT and VAE tensors passed, with a
largest relative RMSE of `5.55730e-6` at the DiT velocity. The Rust latent
passed at `9.63e-6` relative RMSE. Decoding the official latent in Rust gave
a PNG MAE of `0.0000288486`, with a maximum channel difference of one byte.

The same Mac pack returned 1024 × 1024 RGBA PNGs for Auto CLI generation and
editing in 375.396 and 1,172.430 seconds. With 12 host threads, both runs
recorded 34 DiT attention calls and 37 decoder convolutions on MoltenVK.
Generation logged 5,672 Vulkan submissions, and editing logged 11,464.

Explicit CPU HTTP generation on the same Mac pack returned 200 in
2,009.521 seconds. It recorded 34 CPU DiT attention calls and zero Vulkan
submissions. The PNG SHA-256 was
`6150f7bec2dd9ca23a5d13fb6ba9f035b276715abe377ac2e807eb8822dd5298`.
Against the same-pack Auto CLI PNG, MAE was `0.000260115` and the maximum
channel difference was one byte. CPU HTTP editing returned 200 in
3,147.284 seconds with the same CPU attention calls and submission count.
Its PNG had SHA-256
`fe21db8870a5dc95881b37f8ea59da70c935539b92d950ffd1d8b438c42e9d4e`
and passed against the Mac Auto CLI edit at MAE `0.00479245`, with a maximum
channel difference of one byte. Q5_K completed all 12 runtime combinations
across the two verified exports. The runtime matrix reached 73 of 132.

## macOS checkpoint and component checks

On 2026-12-02, the M3 Max downloaded all 16 native Safetensors shards and
18 configuration, tokenizer, index, and documentation files from the pinned
ModelScope revision. The 52,881,466,081-byte download passed size and SHA-256
verification for each file.

The M3 Max CLI and server accepted the pinned ModelScope
component configuration and reached tokenizer loading with a metadata-only
fixture. Each entry rejected a vision window of 128 or an explicit sliding
connector layer at configuration validation. The original build accepted
both substitutions. The follow-up confirmed that omitting the vision window
or setting connector layer types to null still uses the upstream defaults.
The 20 focused Rust tests, seven-format grouped Vulkan projection regression,
and tiled 4,097-query Vulkan attention test passed on MoltenVK 1.4.2. With
the same `release-fast` profile and `vulkan,parity-trace` features, the full
library suite reported 2,086 passes and 293 ignored tests. Upstream
`19193c173` reported 2,063 passes and 289 ignored tests. Both runs had the
same nine failures, with no new failures in the reviewed branch.

On the same machine, the production CPU noise generator and PyTorch 2.9.1
produced a maximum absolute difference of `0` across four F32 latent arrays,
below the `1e-6` gate. The cases used seeds 7, 42 and 4294967338 with square
128 and 256 latent sides and a 96 × 160 rectangle.

The pinned native VAE shard also passed a 128 × 128 RGBA replay on the M3
Max. Rust and the official F32 model used the same reference pixels and
16 × 16 latent. Relative RMSE was `1.628e-6` for the CPU encoder mean,
`1.185e-6` for the raw CPU decoder output, and `1.122e-6` for the raw
Vulkan decoder output, against `0.08`. The decoder and post-quantization
checks passed on both backends. The Vulkan run recorded 38 submissions.

The native BF16 vision replay used one 64-patch window from a 512 × 512
transparent reference. Grid dimensions, patch groups and window offsets
matched exactly, and normalized patch pixels had zero error. Relative RMSE
was `3.553e-8` after patch projection and `3.030e-4` after block 0. Both
passed the `0.05` gate. The reference PNG SHA-256 was
`5f90e024a77c3eef2b2e317283894c71f057a5a8cdd6b2de89bea507f15d554b`.

## macOS Auto CLI and independent generation

The original Safetensors completed Auto CLI generation on the M3 Max at
`ae63fb4ff`. The fixed prompt, seed 42 and one step produced a 1024 × 1024
RGBA PNG with SHA-256
`1c82c57d3da4c9fc818b011b7916a64c58c383ca3ab0928fefa60b4b06ad2b9a`.
MoltenVK recorded 5,672 submissions, 34 DiT attention calls, and 37 VAE
decoder convolutions.

The pinned PyTorch 2.9.1 reference on the same Mac used independently
computed BF16 text conditions and F32 diffusion. It matched all 294 token
IDs, 882 position values, and the initial noise. Of 72 checks, 55 passed.
Bailing layer 18 first crossed the cosine gate at `0.99880693` against
`0.999`. The final normalized state had relative RMSE `0.237227`. The
combined connector and direct conditions passed at `0.00481686` and
`0.0309332`, respectively. The final latent exceeded `0.03` at `0.0971478`.
The output PNG MAE was `16.3003` against `6`, with alpha MAE `39.7845`
against `10`. The model remains Experimental.

Replaying the first failing Bailing block from the Rust layer-17 input
passed with cosine `0.999999771` and relative RMSE `0.000676221`. On that
input, the official image-router projection had relative RMSE `4.719e-5`
against the Rust logits. Feeding the same captured logits to both selectors
gave the same expert IDs in all 256 active image rows. Swapping the logits
between the two same-input runs changed the selected set in two rows. In the
independent chain, the router input relative RMSE was `0.257602` and the
selected sets differed in 191 of 256 active image rows and 11 of 38 text
rows.

The first independent Bailing divergence on this host is the first layer's
BF16 QKV projection. The embeddings and the normalized QKV input matched.
With that input, 122 of 903,168 projected values rounded differently. The
QKV relative RMSE was `2.82e-5`, and the first block ended at `8.53e-4`.
For the 122 differing values, the unrounded Rust accumulations had RMSE
`4.26e-9` against an F64 sum of the same BF16 products. Once rounded,
both runtimes were within `5.446e-5` RMSE of that arithmetic reference.
Replacing those 122 sites with the nearest BF16 value from the F64 sum
changed 93 values and reduced first-block relative RMSE to `5.79e-4` in
the diagnostic.
At the first routed block, a shared router input produced the same expert
sets for all 256 image and 38 text rows. The independent logits changed
the sets for eight image rows and one text row.

On December 4, two pinned PyTorch 2.9.1 CPU runs with two threads used the
original Safetensors and the same BF16 gate dtypes and group ordering. The
second changed only the final expert selection from a stable descending
sort to `torch.topk` on the masked scores. Token IDs, positions, the dense
block output, and the first routed logits matched exactly. The selected
adjusted scores matched after sorting. The expert sets changed in 232 of
256 image rows and 29 of 38 text rows. The final normalized
state changed by `0.417520` relative RMSE, the direct condition by `0.0987199`,
and the connector by `0.00847201`.

Both conditions then ran through the pinned F32 diffusion and VAE with the
same noise, schedule, seed, and two host threads. The one-step latent error
was `0.110494` relative RMSE against `0.03`. PNG MAE was `11.3645` against
`6`, and alpha MAE was `22.9180` against `10`.

A continuation ran the same Rust blocks 2 through 20 from each first-block
output. The unmodified Rust input exactly reproduced the seven sampled
checkpoints from the earlier Rust trace. Replacing the first-block output
with the F64-rounding diagnostic moved the final normalized relative RMSE
from `0.237227` to `0.236574`. The exact official first-block output moved
it to `0.212858` and delayed the first failed sampled checkpoint from block
18 to block 19. Every continuation exceeded the original `0.05` final
gate. The improvement in first-block rounding therefore did not resolve
the independent BF16 comparison.

With the same official conditioning and initial noise, the Rust Auto DiT
passed at relative RMSE `5.22e-6` for velocity and `9.29e-6` for the final
latent. The decoder received the official final latent and passed at
`6.4e-7` relative RMSE. These checks used the same reference run and fixed
gates as the independent comparison.

The CPU replay of the two caption refiners reproduced the saved official
and Rust traces within `8.03e-7` relative RMSE for their respective inputs.
Starting from the projected official caption and changing only its direct
rows to Rust's values produced relative RMSE `0.00625024` after the second
refiner. Changing just the connector rows produced `0.0224452`. Changing
both sets produced `0.0231907`. Each replay used the same native refiner
weights, positions, and CPU operators.

An official F32 diffusion run with two host threads and the original
official text condition matched the eight-thread run in the noise,
schedule, final latent, and pre-clamp decoder output. The process was
stopped after saving that decoder tensor to limit swap use. Applying
the official clamp and pixel postprocessing reproduced the eight-thread
PNG by SHA-256. With the same two-thread setup and the official connector
held fixed, replacing the direct condition with the Rust tensor produced
final latent relative RMSE `0.0930969` and PNG MAE `16.8032` against the
two-thread control. Both exceed their `0.03` and `6` gates.

The direct projection concatenates Bailing layers 5 and 12 and the final
normalized layer 20. On the same Rust hidden states, the pinned BF16
projection reproduced Rust's direct condition at relative RMSE `3.89e-5`.
Using the official layer-19 state, the reviewed Rust layer 20 passed at
`0.001125` relative RMSE across all rows. The 36 direct prompt rows measured
`0.001006` with that shared input and `0.081257` in the independent chain.

The pinned CPU BF16 replay of the final Bailing block used each runtime's
own layer-19 input. On the direct prompt rows, relative RMSE rose from
`0.0109464` before the post-attention RMSNorm to `0.0769688` after it.
Holding the official expert IDs and weights fixed in both runs moved the
final hidden-state error from `0.0811623` to `0.0688456`, above the `0.05`
gate.

The two-thread official F32 diffusion used identical noise, schedule and
weights for these condition replacements. The original gates are `0.03`
relative RMSE for the final latent, `6` PNG MAE, and `10` alpha MAE.

| Rust condition supplied to official diffusion | Final latent relative RMSE | PNG MAE | Alpha MAE |
| --- | ---: | ---: | ---: |
| Connector only | 0.017467 | 0.774344 | 0.739265 |
| Layers 5 and 12 in the direct condition only | 0.035607 | 4.742458 | 10.993225 |
| Layer 20 in the direct condition only | 0.055261 | 7.983216 | 18.995748 |
| Full direct condition only | 0.093097 | 16.803165 | 41.305269 |
| Both full conditions | 0.097149 | 16.301502 | 39.787765 |

With both Rust conditions fixed, the official and Rust diffusion outputs
passed with final latent relative RMSE `7.74e-6` and PNG MAE `0.00143862`.
The maximum channel difference was one byte. The independently computed
direct condition accounts for the PNG gate failure on this sample.

An official F32 three-step replay compared the original conditions with
both Rust conditions using the same noise and schedule. The first latent
update passed at relative RMSE `0.0127438`. The second reached `0.330241`
and exceeded the `0.03` gate. The last scheduler update had zero step
size. The resulting PNG had MAE `27.1737` and alpha MAE `60.1363`.

The Mac repeated the repository Q8_0 export in 206.21 seconds. The resulting
26,947,367,424 bytes reproduced the Linux pack SHA-256
`d48e1ec3ef371b74fb644f635f0befe2a41d39dd09b93f967a624fd1e4a37d00`.
Its Auto CLI generation returned a 1024 × 1024 RGBA PNG in 408.213 seconds
with eight host threads, 5,672 Vulkan submissions, 34 DiT attention calls,
and 37 decoder convolutions. The PNG SHA-256 was
`a4fd6fd60f7ca148e41471f9f81d2543b4ce268c946fff3a945d72da28ed3c34`.
The Auto CLI edit returned a 1024 × 1024 RGBA PNG in 943.896 seconds with
11,464 submissions, 34 DiT attention calls, and 37 decoder convolutions.
Its PNG SHA-256 was
`7ed6ef952e00d193a7bbc5653df8b613369d3b70979aa9c1160fff5a25e7892f`.
The same Q8_0 pack on the Mac returned HTTP 200 from
`/v1/images/generations` on CPU with eight threads. The request took
1,231.685 seconds and recorded 34 CPU DiT attention calls and zero Vulkan
submissions. With the same prompt, seed and one-step schedule, the CPU HTTP
and Auto CLI images passed the PNG gate at MAE `0.000528574` and a maximum
channel difference of one byte. The CPU HTTP PNG SHA-256 was
`0969eb459348214e9bfc51c9a7b2049175a03e164dc21420337787324031fa27`.
The Q8_0 CPU request to `/v1/images/edits` also returned HTTP 200 and a
1024 × 1024 RGBA PNG. With eight host threads it took 2,929.436 seconds and
logged 34 CPU DiT attention calls with zero Vulkan submissions. The Mac
also ran PyTorch diagnostics during part of this request. With reference,
prompt, seed and schedule fixed, the PNG passed against the Q8_0 Auto CLI
edit at MAE `0.00117683`, with a maximum channel difference of one byte.
The CPU HTTP edit PNG SHA-256 was
`f53747e11e9f6d67e71d2c89ded01c23b21e67777cc94a03994baa30d360ceb2`.

The Mac completed the remaining Q8_0 strict Vulkan cases. Each ran 34 DiT
attention calls and 37 VAE decoder convolutions on MoltenVK. Both HTTP
routes returned 200. The strict HTTP generation PNG passed the comparison
against the Auto CLI with MAE `0.000382185` and a maximum channel difference
of one byte. Strict CLI and HTTP edits matched by SHA-256
`2262378d03f118ba2de7646fc03d711940428c36365c0a64a384f32d4ee02447`.
The edit PNG passed against the Auto CLI edit with MAE `0.000186205` and a
maximum channel difference of one byte. Q8_0 has completed all 12 runtime
combinations across the two hosts.

The independent BF16 vision run used the transparent image from the window
probe above. The first failed checkpoint was zero-based block 17 at
relative RMSE `0.256379`. Five patch rows accounted for 81.9% of the squared
error at that block. The final embedding had relative RMSE `0.102060`
against the unchanged `0.05` gate.
All 34 vision checkpoints passed with shared inputs, with a worst relative
RMSE of `0.00126765` at block 15. Sharing the official block-16 input brought
block 17 relative RMSE to `2.853e-5`. The merger and projection used the
official block-31 state and produced relative RMSE `0.00109042`.

Replaying four affected windows through the pinned official block 17 with
each runtime's own block-16 input reproduced the saved Rust output at
relative RMSE `2.52e-5`. For those 256 patch rows, zero-based MLP intermediate
channel 1727 accounted for 99.99886% of the squared error in `SiLU(gate) × up`.
Replacing only that channel in the diagnostic reduced the block output
difference norm from `10942.54` to `74.40`. An F32 replay of the same block
and two inputs retained the amplification. The block's shared-input gate
still passes, and the independent vision embedding error remains above `0.05`.

## Integration with upstream image routes

The merge with upstream `8c4d122d` retained Tessera's batched and streaming
generation and Ming's single-image generation and edit requests. The shared
PNG encoder keeps RGBA output for both models. Ming uses the upstream
`TorchMt19937` implementation and retains its PyTorch CPU rounding rule.
Ming's tiled attention reuses the shared Vulkan dispatch and uploads K/V
once per call.

The merged build passed 20 Ming tests, four image route tests, the released
Ming tokenizer check, and the 4,097-query Vulkan attention regression. The
real Q6_K server returned HTTP 400 for a prompt batch, a streaming request,
a Tessera sampling option, a video token and a file URI edit reference.

The real Tessera F32 CLI and HTTP outputs matched the saved official
sample across all 256 pixels on CPU, Auto and strict Vulkan. Auto and
strict Vulkan ran 1,840 device denoiser projections per entry. The CPU
batch check reproduced the CLI previews in SSE, checked 20 ordered
preview events across two batches, and recovered the generation slot
after the streaming client disconnected.

With `release-fast` and `vulkan,parity-trace`, the full macOS library
suite reported 2,126 passes and 301 ignored tests. Upstream `8c4d122d`
reported 2,103 passes and 297 ignored tests. Both had the same eight
failures, including the exact RNG tail check in `core::rng`.

## Coverage

The initial real CLI trace reached text conditioning and DiT on CPU and
strict Vulkan. Strict Vulkan reported 951 cumulative submissions, including
67 static transfers, while running native BF16 DiT weights. This earlier
build offloaded only DiT projections. The newer natively weighted run above
verified DiT attention, eligible decoder convolutions, and the complete CLI
generation path on the device.

The native GGUF conversion on the Linux host produced a 51,282,061,760-byte
pack with SHA-256
`2cd237bf290d86326bdb5e32d37e027de9e3d907bc8f3a7b4a51a76fef0d87a4`.
An independent readback matched the tokenizer, names, shapes, storage types,
and payloads for all 16,302 retained tensors against the source Safetensors.
The replacement host also completed native GGUF CLI generation on explicit
CPU with four host threads, in 2,638.495 seconds. The pinned F32 CPU
reference used the original Safetensors with matching tensor payloads and
the same conditioning and seed. It passed all 45 diffusion, decoder, and
PNG checks. The final latent relative RMSE was `4.60737e-6`, the raw decoder
relative RMSE was `9.14674e-6`, and PNG MAE was `0.000465155`. The largest
PNG channel difference was one byte. All ten GGUF formats now have a
passing shared-conditioning generation comparison against the reference.

| Weight | CPU, CLI / HTTP | Auto, CLI / HTTP | Strict Vulkan, CLI / HTTP |
| --- | --- | --- | --- |
| Original mixed BF16/F32 safetensors | CLI and HTTP each completed generation and editing. Generation PNGs matched, and the HTTP edit passed the comparison against strict Vulkan. CLI edit pixel comparison is pending. The full-stack text gate failed. | HTTP generation and edit used RADV and passed comparison against their CLI outputs. The fixed CLI edit also completed on RADV. Mac Auto CLI generation completed on MoltenVK. The independent BF16 text and final image gates failed. Fallback check pending. | CLI generation and edit passed when supplied common conditioning. HTTP generation passed comparison against CPU, and HTTP edit matched CLI pixels. Independent BF16 edit vision alignment remains above the gate. |
| Native GGUF | CLI and HTTP completed generation and editing. Linux CLI generation passed all 45 diffusion and image checks with common conditioning. On the Mac, CPU CLI and HTTP editing produced identical PNGs, and both CPU HTTP PNGs passed against Auto. | CLI and HTTP completed generation and editing on MoltenVK with matching PNGs across entry points. Independent text and image gates failed on Linux. | Both CLI and HTTP tasks passed against Auto on the Mac. The strict PNGs matched across entry points for each task. |
| F32 GGUF | CLI and HTTP completed generation and editing with zero Vulkan submissions. The PNGs matched across entry points and passed the comparisons against Auto for both tasks. | CLI and HTTP completed generation and editing on MoltenVK. The PNGs matched across entry points for both tasks. CLI without a Vulkan driver fell back to CPU and passed the image comparison against strict Vulkan. | CLI and HTTP completed generation and editing. CLI generation passed all 45 same-pack diffusion and image checks with common conditioning. The strict edit PNG matched across CLI and HTTP on the Mac. |
| F16 GGUF | CLI and HTTP completed generation and editing. Same-pack PNG comparisons against Auto passed, and the Mac edit PNG matched across both CPU entry points. | CLI and HTTP completed generation and editing across both hosts. HTTP generation on RADV passed against CPU CLI, and the Mac edit PNGs matched across CLI and HTTP. | CLI generation passed 45 checks. CLI and HTTP editing each passed 47 checks with common conditioning. Both CLI and HTTP capabilities completed on RADV with matching PNGs for each capability. Independent text and image exceeded their gates. |
| BF16 GGUF | CLI and HTTP completed generation and editing with zero Vulkan submissions. The PNGs matched across CPU entry points and passed the comparisons against Auto for both tasks. | CLI and HTTP completed generation and editing across both hosts. CLI generation passed all 45 same-pack diffusion and image checks with common conditioning. The Mac edit PNG matched across CLI and HTTP. | CLI and HTTP completed both tasks on MoltenVK. Within strict Vulkan, the CLI and HTTP PNGs matched. The same-pack comparison against Auto passed for both tasks. |
| Q8_0 GGUF | CLI generation passed the same-GGUF DiT and decoder checks with common conditioning. CLI edit returned a 1024 × 1024 RGBA PNG. Both HTTP routes passed the same-pack Mac Auto CLI pixel comparisons. The CPU CLI edit pixel comparison is pending. | HTTP generation and edit completed on RADV at `63acd4c`. The edit passed all 47 same-pack diffusion and image checks with common conditioning. Auto CLI generation and editing completed on MoltenVK with the same GGUF. Independent text replay exceeded the gate. | CLI and HTTP generation and editing completed on RADV or MoltenVK. The strict Mac CLI and HTTP edits matched by SHA-256. CLI generation passed the same-GGUF DiT and decoder checks with common conditioning. The image gate against unquantized weights failed. |
| Q4_0 GGUF | CLI and HTTP completed generation and editing with zero Vulkan submissions. The PNGs matched across CPU entry points and passed against Auto. | CLI and HTTP completed generation and editing on MoltenVK. The PNGs matched across entry points for both tasks. | CLI and HTTP completed both tasks across the two hosts. CLI generation passed all 45 same-pack checks with common conditioning. The Mac edit PNGs matched across entry points, and both strict HTTP PNGs passed against Auto. |
| Q4_1 GGUF | CLI and HTTP completed generation and editing with zero Vulkan submissions. The PNGs matched across CPU entry points and passed against Auto using the Mac pack. | Both CLI and HTTP tasks completed with the verified Mac pack. Each PNG matched across entry points. The independent exact-pack DiT and VAE comparison passed with common conditioning. | CLI and HTTP completed both tasks with the Mac pack. Each PNG matched across strict entry points and passed against Auto. The Linux pack passed all 45 same-pack generation checks with common conditioning. |
| Q4_K GGUF | CLI and HTTP completed generation and editing. Each CPU PNG matched across entry points and passed against the Auto PNG. | CLI and HTTP completed generation and editing across both hosts. HTTP generation on RADV passed against strict CLI, and the Mac edit PNG matched across CLI and HTTP. | CLI and HTTP completed generation and editing across both hosts. CLI generation passed all 45 same-pack diffusion and image checks with common conditioning. Mac edit PNGs matched across strict entry points. Chained Bailing replay exceeded the text gate. |
| Q5_K GGUF | Linux CLI generation and editing passed the PNG comparisons against strict Vulkan. Both CPU HTTP routes returned 200 with the Mac pack and passed against its Auto CLI PNGs. | CLI and HTTP generation and editing ran on RADV with matching PNGs for each capability. Both tasks passed the PNG comparisons against strict Vulkan. The Mac pack also completed both CLI tasks on MoltenVK. | CLI and HTTP generation and editing ran on RADV with matching PNGs for each capability. CLI generation passed all 45 same-pack checks with common conditioning. |
| Q6_K GGUF | CLI generation and editing completed on CPU and passed the PNG comparisons against strict Vulkan. Both HTTP requests returned 200 on the Mac. | CLI and HTTP generation and editing ran on RADV with matching PNGs for each capability. Both tasks passed the PNG comparisons against strict Vulkan. | CLI and HTTP generation and editing ran on RADV with matching PNGs for each capability. CLI generation passed all 45 same-pack checks with common conditioning. |

The GGUF converter passed unit checks for all formats and produced the real
Q8_0 pack with SHA-256
`d48e1ec3ef371b74fb644f635f0befe2a41d39dd09b93f967a624fd1e4a37d00`.
The Mac also reproduced the 97,184,151,744-byte F32 export with the Linux
pack's SHA-256
`bef45219b5862c26d6898eedf76dd3a720020cce7e2ef27761db1e60f6b4e166`.
The Mac's Auto CLI generation used this pack and returned a 1024 × 1024
RGBA PNG in 645.476 seconds with 12 host threads. MoltenVK ran 34 DiT
attention calls and 37 VAE decoder convolutions with 5,672 submissions.
The PNG SHA-256 was
`0424e9b51749d395c551b2967a22b899113b8cdd321ae92202c51739fd268827`.

On December 3, the `7dda7d63` build on the same Mac repeated F32 Auto
generation in 430.537 seconds in the CLI. The HTTP generation returned
200 in 429.440 seconds. Both reproduced the PNG SHA-256 and recorded 5,672
Vulkan submissions. The Auto CLI edit took 853.499 seconds, and the HTTP
edit returned 200 in 903.791 seconds. Both recorded 11,464 submissions and
returned the same 1024 × 1024 RGBA PNG with SHA-256
`54d4ec299bfb6f1b9a027963633bf668d91b11ce2be91326284267dd43c7b60a`.
Each run used 12 host threads and logged 34 DiT attention calls and 37 VAE
decoder convolutions on MoltenVK.

The Mac repeated the strict Vulkan F32 edit through both entry points on
the same build. The CLI completed in 939.564 seconds and HTTP returned 200
in 952.146 seconds. They produced the same PNG with SHA-256
`57b9f5f38ecf130a37301953557b37653720b6f2f7e62f71925ba81f64fdbb62`.
Against the F32 Auto PNG, edit MAE was `0.00108218`. Strict HTTP generation
returned 200 in 437.892 seconds and passed against the Auto PNG at MAE
`0.000190973`. The maximum channel difference was one byte for both tasks.
Strict Vulkan ran 67 additional device linear projections during denoising
in each task, with 5,739 submissions for generation and 11,531 for editing.
It kept 34 DiT attention calls and 37 decoder convolutions on the device
per run.

With the same F32 GGUF on the Mac, the strict CLI and server each exited
with status 2 when both `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` pointed to
a missing ICD manifest. They reported that strict Vulkan requires a usable
Vulkan device. The Linux Auto CPU fallback above remains a separate case.

Sampling the F32 CPU render with a Vulkan-enabled binary showed every
active projection worker in the per-token F32 row kernel. The Vulkan
wrapper had hidden the CPU kernel's token-tiled capability. The wrapper now
delegates the capability and the batched call, so explicit CPU and Auto
fallback can use the existing F32, F16, and BF16 tiled kernels. The wrapper
regression failed before the fix and passed afterward. The existing tiled
matmul test matched the per-token output bits for all three types. The Mac
library run had 2,127 passes and reproduced the same eight failures as the
prior build. Tessera F32 repeated CLI and HTTP generation on CPU, Auto, and
Vulkan and matched all 256 official pixels in each run.

The reviewed F32 CPU CLI then completed generation in 718.785 seconds with
12 host threads. A live sample showed the F32 NEON tiled kernel in the
projection workers. The log recorded 34 CPU DiT attention calls and zero
Vulkan submissions. Its PNG SHA-256 was
`eb58e813a7ef66b7d82c8590f424f115761d1eca0782335b202157ea5d7f94b2`.
With the same weight, prompt, seed and schedule, the PNG passed against
Auto with MAE `0.000879765` and a maximum channel difference of one byte.
HTTP generation returned 200 on the same CPU build in 850.442 seconds and
reproduced the CLI generation PNG by SHA-256. The CPU CLI edit completed in
2,156.743 seconds, and the CPU HTTP edit returned 200 in 1,907.216 seconds.
Both produced PNG SHA-256
`5412a6010e47c34c59f8832c3b72a55e72613d7bf8597cc621edac397c017778`.
The CPU edit PNG passed against Auto at MAE `0.00336814` and a maximum
channel difference of one byte. Each CPU run used 12 threads and logged 34
CPU DiT attention calls and zero Vulkan submissions. F32 completed all 12
runtime combinations. The matrix reached 71 of 132 across both hosts.

The temporary compiled Q6_K search from the Linux export also passed ten
golden payload checks and three F32/BF16 fixtures on the M3 Max. Its first
4,796,723,968 bytes matched the concurrent repository export. The complete
21,353,975,680-byte pack took 317.05 seconds with four workers and matched
the repository export's Linux SHA-256
`17626f007b8eb8ddadc01dfbbd568a50c0ed5e6e5672a10d45c1c5ea15e4c232`.
With that pack, the Mac's explicit CPU HTTP generation returned 200 and a
1024 × 1024 RGBA PNG in 1,096.980 seconds using 12 host threads. It recorded
34 CPU DiT attention calls and zero Vulkan submissions. The PNG SHA-256 was
`6add94c8c105d362dc42fe2e86b21a0facd9af754428ce380486ac97fe19df30`.
At the same pack SHA-256, the merged `7dda7d63` build returned HTTP 200 and
a 1024 × 1024 RGBA PNG from `/v1/images/edits` on explicit CPU in 2,034.904
seconds. It used 12 host threads and recorded 34 CPU DiT attention calls
with zero Vulkan submissions. The PNG SHA-256 was
`d7b4f7db8d75a8f98d969cad075468d6c0145fcd196807ccdbcd9af031fc8bd5`.
Q6_K has completed all 12 runtime combinations across the two hosts.

The Mac reproduced the 48,598,962,144-byte F16 GGUF and its Linux SHA-256
`3c7a7a08b558883598f471cbcf63996a1f369088935b7e881fd956a1264b8d25`.
Auto CLI generation and editing took 281.222 and 596.576 seconds. The
Mac's Auto HTTP edit returned 200 in 587.194 seconds and reproduced the
CLI edit PNG SHA-256
`38c6ac0cf8b85478ccf24e8c3ee5849429a6beddc382132bf727a780c7126735`.
Each run used 12 threads and recorded 34 DiT attention calls and 37 VAE
decoder convolutions on MoltenVK. Generation used 5,672 Vulkan submissions,
and each edit used 11,464. F16 Auto completed all four entry-point cases
across the two hosts.

With the same F16 pack, the Mac CPU CLI edit finished in 1,866.628 seconds.
On December 4, CPU HTTP editing returned 200 in 2,557.216 seconds and
reproduced its PNG SHA-256
`1dd8b210c2c9dac41e9a0fb977cc9b1e8c3b256fc012da08465e13250f6e1098`.
The explicit CPU HTTP generation returned 200 in 610.366 seconds with PNG
SHA-256 `89775effb9375d4de96b45ff53904d93eb99d06cbb40d44aada9c78a8e735265`.
Each run used 12 host threads and recorded 34 CPU DiT attention calls and
zero Vulkan submissions. The PNGs passed against the Mac Auto CLI outputs
at MAE `0.0108111` for editing and `0.0102775` for generation, with maximum
channel differences of one byte. F16 completed all 12 runtime combinations.
The matrix reached 79 of 132 across both hosts.

On December 4, the Mac reproduced the 15,399,474,688-byte Linux Q4_K GGUF
with SHA-256
`d1a7e6ac0cea5b7182284edf8daed40da2c8950ac5cf884454ae306c2be6f44a`.
Auto CLI generation and editing completed in 459.732 and 983.383 seconds.
The Mac Auto HTTP edit returned 200 in 768.572 seconds and matched the
Auto CLI edit PNG SHA-256
`363b4a3d34eb891827ba3d05a21bbc2e054b14b32e362ec14d637693896957a0`.
With 12 host threads, each run recorded 34 DiT attention calls and 37 VAE
decoder convolutions on MoltenVK. Generation logged 5,672 submissions and
both edits logged 11,464. Q4_K Auto completed all four entry-point cases
across both hosts.

The same Q4_K pack completed strict Vulkan CLI editing in 774.381 seconds.
HTTP generation and editing returned 200 in 360.468 and 773.198 seconds.
The strict edit PNG matched across CLI and HTTP by SHA-256
`f48d37206b56b8d26a1c74d883c9349f23a9da36212faa0aced9bccc28170864`.
Against the Mac Auto outputs, the strict generation and edit PNGs passed
at MAE `0.000640869` and `0.0000462532`, respectively. The largest channel
difference was one byte. The strict runs used 12 threads and recorded 34
DiT attention calls and 37 VAE decoder convolutions on MoltenVK. Generation
logged 5,739 Vulkan submissions and each edit logged 11,531. Q4_K strict
Vulkan completed all four entry-point cases across both hosts.

On explicit CPU, the same Mac Q4_K pack completed CLI generation and editing
in 639.705 and 1,844.387 seconds. Both HTTP requests returned 200, with
622.302 seconds for generation and 1,780.436 seconds for editing. The PNGs
matched across CPU entry points with generation SHA-256
`d43bbaf1da1c97effd3499e329b61712ffd516985c2d1dbaf31f63652e42c2f1`
and edit SHA-256
`9fcd3f0ebfc7caae5c00a133f74ee8861ad833a4e44c358558f163f012ebecb3`.
Each run recorded 34 CPU DiT attention calls and zero Vulkan submissions.
Against Auto, PNG MAE was `0.00200391` for generation and `0.000599861` for
editing, with a maximum channel difference of one byte. Q4_K completed
all 12 runtime combinations. The matrix reached 89 of 132 across both hosts.

The Mac reproduced the 48,598,962,144-byte Linux BF16 GGUF with SHA-256
`e034ae7e00a065c8b26d57da27a32b6d853e8668754131f6da6b61a6d9a5f694`.
Auto CLI editing finished in 315.244 seconds. Auto HTTP generation and
editing returned 200 in 136.865 and 287.103 seconds. The generation PNG
reproduced the native Safetensors Auto CLI sample by SHA-256, and the Auto
HTTP edit reproduced the BF16 Auto CLI PNG by SHA-256
`b4a58a9ceb03fc617706a66c294cdbdd02269be690d26e5559bfc20bf41408ad`.

Strict Vulkan CLI generation and editing finished in 142.971 and 287.294
seconds. The strict HTTP routes returned 200 in 144.315 and 287.138 seconds
and matched the corresponding strict CLI PNGs. Against Auto, strict Vulkan
generation and edit PNG MAEs were `0.000193834` and `0.00136566`, respectively,
with a maximum channel difference of one byte. Each Mac device run used
12 host threads and logged 34 DiT attention calls and 37 decoder convolutions.
BF16 completed all eight Auto and strict Vulkan combinations across both
hosts. The runtime matrix reached 96 of 132.

With the same BF16 GGUF, explicit CPU CLI generation and editing finished
in 533.461 and 1,591.699 seconds. The CPU HTTP requests returned 200 in
524.623 and 1,578.765 seconds and reproduced the corresponding CLI PNGs
by SHA-256. All four CPU runs used 12 threads, recorded 34 host DiT
attention calls, and made zero Vulkan submissions. Against Auto, CPU PNG
MAE was `0.00246263` for generation and `0.00359607` for editing, with a
maximum channel difference of one byte. BF16 completed all 12 runtime
combinations. The matrix reached 100 of 132 across both hosts.

The Mac reproduced the 15,399,121,408-byte Linux Q4_0 GGUF with SHA-256
`6f4b3819d441e1219c53b9ed73005bb64b701cb78ebc5a229c6deca055bd50c6`.
Auto CLI generation and editing took 243.044 and 541.825 seconds. Both Auto
HTTP requests returned 200 and reproduced the CLI PNGs by SHA-256. The
strict Vulkan HTTP routes returned 200 in 247.868 and 541.055 seconds.
The strict edit reproduced the corresponding strict CLI PNG by SHA-256.
Against Auto, strict HTTP PNG MAE was `0.0000574589` for generation and
`0.0000355244` for editing, with a maximum channel difference of one byte.
All seven Mac device runs used 12 host threads and recorded 34 DiT attention
calls and 37 decoder convolutions. Q4_0 completed all eight Auto and strict
Vulkan combinations across both hosts. The runtime matrix reached 107 of 132.

On the same Q4_0 pack, explicit CPU generation and editing finished in
485.982 and 2,034.496 seconds in the CLI. The CPU HTTP routes returned 200 in
769.896 and 2,253.005 seconds and reproduced the corresponding CLI PNGs.
Each run recorded 34 CPU DiT attention calls and zero Vulkan submissions.
Against Auto, PNG MAE was `0.000174761` for generation and `0.000573158`
for editing, with a maximum channel difference of one byte. The CPU CLI edit
and both CPU HTTP runs overlapped with Q4_1 device runs. Q4_0 completed all 12
combinations.

The Mac Q4_1 export used the same source revision and produced
16,842,652,160 bytes with SHA-256
`8172f4d9f4ae6deeb91a93f152d828286d4d1f454e75e2d38201f2ec2bf18453`.
The readback matched the tokenizer and the names, shapes, and storage types
of all 16,302 retained tensors. An independent decoder checked 36 finite
Q4_1 blocks across Bailing, the connector, the projections, and DiT.
With six host threads and concurrent Q4_0 CPU validation, Auto CLI generation
and editing took 451.610 and 1,132.472 seconds. The HTTP routes returned 200 in
445.174 and 1,097.589 seconds. Each Auto CLI PNG matched the corresponding
HTTP PNG by SHA-256. Both strict Vulkan CLI PNGs passed against Auto, with
MAE `0.0000500679` for generation and `0.0000913143` for editing and a maximum
channel difference of one byte. The matrix reached 116 of 132 across verified
exports.

The pinned CPU reference independently decoded the Mac Q4_1 DiT and VAE
with `gguf` 0.18.0 and rendered in 141.480 seconds with two threads. Rust
Auto used the same conditioning, initial noise, and schedule. All 41 DiT
and VAE tensor comparisons passed. The largest relative RMSE was
`7.12468e-6` at the final DiT block. The sampled latent passed at `7.4e-6`
relative RMSE. Decoding the official latent gave PNG MAE `0.0000247955`
and a maximum channel difference of one byte.

Strict Vulkan HTTP generation and editing with the Mac Q4_1 pack returned
200 in 410.131 and 1,069.011 seconds. Both reproduced their strict CLI PNGs
by SHA-256. All eight Mac device runs used six host threads and recorded
34 DiT attention calls and 37 decoder convolutions each. On explicit CPU
with 12 host threads, CLI generation took 832.166 seconds, logged 34 CPU
attention calls and zero Vulkan submissions, and passed against Auto at
PNG MAE `0.000231504`. The matrix reached 119 of 132 across verified exports.

The Q4_1 CPU CLI edit finished in 2,802.629 seconds. CPU HTTP generation and
editing returned 200 in 815.296 and 1,751.688 seconds and reproduced the CPU
CLI PNGs by SHA-256. Each CPU run logged 34 host DiT attention calls and zero
Vulkan submissions. The CPU edit passed against Auto at PNG MAE `0.00104809`,
with a maximum channel difference of one byte. Q4_1 completed all 12
combinations across verified exports.

The Mac reproduced the 51,282,061,760-byte native Linux GGUF with SHA-256
`2cd237bf290d86326bdb5e32d37e027de9e3d907bc8f3a7b4a51a76fef0d87a4`.
Auto CLI and HTTP generation both reproduced the original Safetensors Auto
CLI PNG by SHA-256. The Auto CLI and HTTP edit PNGs also matched each other.
The Auto HTTP routes returned 200 in 385.944 and 705.222 seconds. Both strict
Vulkan CLI PNGs passed against Auto with MAE `0.000193834` for generation and
`0.00136566` for editing. The largest channel difference was one byte. The
six Mac device requests used six host threads and ran alongside Q4_1 CPU
validation. Each recorded 34 DiT attention calls and 37 decoder convolutions.
The runtime matrix reached 127 of 132 across verified exports.

The strict Vulkan HTTP routes returned 200 in
175.327 and 341.601 seconds and reproduced their matching CLI PNGs
by SHA-256. They recorded 34 device DiT attention calls and 37 decoder
convolutions, with 5,739 and 11,531 submissions for generation and editing.

Explicit CPU CLI editing finished in 2,183.701 seconds. CPU HTTP generation and
editing returned 200 in 716.266 and 2,340.422 seconds. The CPU edit PNG
matched across CLI and HTTP by SHA-256. Against Auto, CPU HTTP PNG MAE was
0.0024626255 for generation and 0.00359606743 for editing, with a maximum channel
difference of one byte. Each CPU request recorded 34 host DiT attention calls
and zero Vulkan submissions. Both strict Vulkan HTTP requests and the three
explicit CPU runs on the Mac used 12 host threads.

All 132 entry-point combinations completed across Linux RADV and macOS
MoltenVK. The original Safetensors and GGUF files matching the Linux export
hashes cover 119 combinations. The separately verified Mac exports cover
the remaining 11 Q4_1 and two Q5_K combinations. The matrix uses fixed
1024 × 1024, seed-42, one-step generation and edit requests. The separate
F32 Auto CPU fallback also completed.

The matrix applies to both text-to-image and reference editing. The official
reference produced 1024 × 1024 RGBA outputs for both. The native edit entry
validates the reference input in the HTTP handler, and its Vision tests
include a fixed official preprocessor patch fixture. There is no scoring or
streamed image capability in this checkpoint, so JEV and streaming checks
are inapplicable.

## Reproduction and gaps

See the [commands](README.md) and [CLI and HTTP usage](../../../docs/usage/ming-image.md).
The independent full-stack text gate still fails after layer 16 in the
pinned ROCm run. On the Mac, native generation with independent conditioning
exceeds the PNG and alpha gates, and the independently evaluated BF16 edit
vision embedding exceeds the vision gate. See the component replays and
router controls above. The 1024 × 1024 timings are in
[performance.json](performance.json).

For the same-GGUF comparison, the [reference command](README.md#compare-a-gguf-against-the-official-pipeline)
reconstructs the official safetensors layout with upstream block decoding.
All ten export formats reopened with the expected tensor shapes on small
fixtures. The Q8_0 fixture also matched the expected dequantized values.

The K-quant converter fixture checked serial and three-worker exports for
Q4_K, Q5_K and Q6_K. The files matched in each pair. An overflow in a
worker left no published or partial GGUF. On an Apple M3 Max, converting
eight synthetic 512 × 2048 BF16 matrices to Q4_K took 2.35 seconds with
one worker and 0.69 seconds with four, averaged over two runs per setting.
The four runs produced the same GGUF SHA-256. The full-weight Q4_K, Q5_K,
and Q6_K exports and CLI runs are recorded above.
