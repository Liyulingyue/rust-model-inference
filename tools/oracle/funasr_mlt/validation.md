# Fun-ASR-MLT-Nano-2512 validation

2026-12-25, x86_64 AVX-512 host, Linux 6.14, NVIDIA Ada Lovelace machine
(driver 575.64.03, NVIDIA Vulkan ICD), the same six bundled GGUF files,
the official upstream FunASR as the reference, CLI and HTTP, with CPU,
Auto and strict Vulkan compute. 72/72 passed; see
[Official upstream reference on Linux and NVIDIA](#official-upstream-reference-on-linux-and-nvidia).

2026-12-23, Apple M3 Max, arm64 macOS, MoltenVK 1.4.2. Bundled GGUF,
language-controlled offline transcription, CLI and HTTP, with CPU, Auto
and strict Vulkan compute.

## Contract

- GGUF revision `08f28dadd984030331802b2f9fbd9ecac97bf834`.
- All six weights were downloaded and their SHA-256 verified against the
  publisher's pinned revision (the expected hashes are in [verify.py](verify.py)).
- All six published GGUF headers contain the same 1,260 tensor names and
  shapes and the same STT metadata. The initial projection has shape
  `[560, 1536]`, FSMN weights have shape `[11, 1, 512]`, the encoder has
  50 + 20 SAN-M layers, the adaptor has 2 blocks, and the Qwen3 decoder has
  28 layers, hidden width 1024, 16 Q heads, 8 KV heads, head width 128 and
  vocabulary size 151936.
- The bundled contract uses LayerNorm epsilon `1e-12`, 31 languages, and
  `use_low_frame_rate=false`.

## Official upstream reference on Linux and NVIDIA

2026-12-25, x86_64 AVX-512 host, Linux 6.14, NVIDIA Ada Lovelace machine
(driver 575.64.03, `libGLX_nvidia.so.0` ICD). The reference is the
**official upstream FunASR** (`QwenAudio/Fun-ASR` `model.py` with
`funasr` 1.4.30 and the `FunAudioLLM/Fun-ASR-MLT-Nano-2512` checkpoint
`cf67a93`), not the third-party `transcribe.cpp` used for the MoltenVK
run. `official_reference.py` collects the upstream text plus the prompt
and generated token ids; `verify.py --official-reference` replays them.

| GGUF storage | File bytes | Reference | CPU CLI / HTTP | Auto CLI / HTTP | Vulkan CLI / HTTP |
| --- | ---: | --- | --- | --- | --- |
| Q8_0 | 891,271,392 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q4_K_M | 556,975,328 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q5_K_M | 631,129,312 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q6_K | 690,744,544 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| F16 | 1,667,504,352 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| BF16 | 1,667,504,352 | upstream FunASR | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |

**72/72 passed** (36 CLI, 18 multipart HTTP, 18 JSON HTTP). Every prompt
id array, every generated id array and every transcript matched the
upstream reference byte for byte; the upstream `generate()` keeps the
trailing `<|im_end|>` id, so the comparison drops it. The recorded
arrays, dispatch counts and timings are in
[official-verification-linux-nvidia-ada-lovelace.json](official-verification-linux-nvidia-ada-lovelace.json).

- The Korean sample (103 prompt ids, 20 generated ids) and the English
  sample (143 prompt ids, 20 generated ids) produce the upstream
  transcripts: `조금만 생각을 하면서 살면 훨씬 편할 거야.` and
  `The tribal chieftain called for the boy, and presented him with fifty pieces of gold.`
- All 24 strict Vulkan runs recorded 294 encoder/adaptor linear projections,
  72 noncausal attention operations in the resident encoder and 22 resident
  decoder dispatches, with zero CPU decoder dispatches.
- All 24 Auto runs on this host took the same full-device path as strict
  Vulkan (294 + 72 device dispatches, resident encoder, 22 device decoder
  dispatches, zero CPU linear or attention dispatches). MoltenVK keeps CPU
  decoding in Auto because it lacks `shaderFloat64`; the NVIDIA device has
  it, so Auto does not fall back.
- The frontend matches the upstream Kaldi frontend: with the upstream
  dither disabled, the 80-mel LFR features agree to 1.6e-4 max and 3.5e-6
  mean over the 77x560 matrix. The upstream `WavFrontend` defaults to
  Kaldi `dither=1.0`, which adds Gaussian noise to the int16-scaled
  waveform, so the upstream features are not reproducible run to run;
  `official_reference.py` turns the dither off to compare the
  deterministic pipeline.

### Root cause found by the upstream reference: the AVX2 strict F16 dot

The upstream reference did not match at first: the Rust encoder produced
about half of the upstream encoder output, and every transcript differed
in wording (for example `조 금만 ...` instead of `조금만 ...`). The
weights, the frontend and the prompt ids were all verified against the
upstream checkpoint and matched, so the fault was in the projection
arithmetic.

`dot_f16_f16_strict_avx2` reduced its four f64 accumulator lanes with
`_mm_add_sd(lo, hi)`, which only adds the low double of each 128-bit
half, so the upper double of both halves was dropped and the strict F16
dot returned roughly half of the real product on AVX2+F16C hosts. The
FunASR encoder uses `forward_f16_strict` for its F16 projections, so
every encoder layer was halved. The NEON path sums both lanes, which is
why the MoltenVK validation never saw it and why the third-party
`transcribe.cpp` reference (a separate llama.cpp implementation) did not
expose it either.

The fix sums all four doubles of each lane and a regression test compares
the strict F16 forward against a scalar reference over 16, 24 and 560
columns. After the fix the encoder output matches the upstream within
about 1% relative (the residual is the F16 activation rounding the
strict path applies), and all 72 rows above match token for token.

### Shared operator impact

`dot_f16_f16_strict_avx2` is shared, so the change reaches every caller
of `forward_f16_strict`: the FunASR encoder CPU path
(`src/models/funasr/encoder.rs`) and the `LinearExecutor` F16 modes
(`src/compute/linear.rs`). Both the bundled MLT model and the base
Fun-ASR-Nano model ship F16 encoder weights, so both were affected.
Same host, same audio (`zh.wav`, 16 kHz mono), only the kernel change
between the two columns:

| Model | Before the fix | After the fix | Upstream reference |
| --- | --- | --- | --- |
| Fun-ASR-MLT-Nano-2512 (Q8_0) | `开放时间：早上九点至下午五点。` | `開放時間早上九點至下午五點。` | `開放時間早上九點至下午五點。` |
| Fun-ASR-Nano base (F16 encoder) | `/sil` | `开放时间早上九点至下午五点。` | `开饭时间早上九点至下午五点。` |

The base model is a Chinese-only checkpoint, so it is compared against
its own upstream checkpoint rather than the MLT one; it now produces a
sensible transcript instead of the `/sil` garbage the halved encoder
produced on x86. The remaining difference from the upstream base
transcript is one word, which the F16 activation rounding of the strict
path explains.

## Scope and coverage

CPU inference reuses the existing encoder, frontend, Qwen3 trunk and
quantized kernels. Strict Vulkan records the complete SAN-M encoder and adaptor
into the shared projection arena, including LayerNorm, FSMN, QKV splitting,
bias/ReLU, noncausal attention and residuals. Auto uses the same graph when
all projections meet the device threshold, and the per-operator path otherwise.
Fbank and decoder input preparation remain on the host. F16 encoder device projections use
the existing weight-only F16 kernel with F32 activation input; CPU retains
the legacy strict F16 activation path. Decoder KV storage is F16. All FunASR
encoder and adaptor projections consume the output of the shared
`LinearExecutor` once, including CPU fallback in Auto. Each bias is added once.
CPU row parallelism is provided by the executor's compute pool.

Every row below is implemented and passed real-weight inference with both
official samples (Korean hint and English auto-language). The two HTTP
requests use multipart and JSON respectively.

| GGUF storage | File bytes | Reference backend | CPU CLI / HTTP | Auto CLI / HTTP | Vulkan CLI / HTTP |
| --- | ---: | --- | --- | --- | --- |
| Q8_0 | 891,271,392 | CPU | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q4_K_M | 556,975,328 | CPU | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q5_K_M | 631,129,312 | CPU | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| Q6_K | 690,744,544 | CPU | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| F16 | 1,667,504,352 | Metal | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |
| BF16 | 1,667,504,352 | CPU | 2/2 + 2/2 | 2/2 + 2/2 | 2/2 + 2/2 |

**72/72 passed** (36 CLI, 18 multipart HTTP, 18 JSON HTTP). All 8,856
prompt IDs and 1,440 generated IDs matched the same-format reference
exactly. All transcripts matched. The actual arrays, dispatch counts and
timings are retained in [verification.json](verification.json).

- All 24 strict Vulkan runs recorded 294 encoder/adaptor linear projections,
  72 noncausal attention operations in the resident encoder and 22 (Korean) or 23 (English) resident
  decoder dispatches, with zero CPU decoder dispatches.
- All 24 Auto runs recorded the same 294 + 72 encoder device dispatches.
  Qwen3 Auto retains CPU decoding when the device lacks shaderFloat64, as
  on MoltenVK. Strict Vulkan selects the existing faster F32 reduction tier.
- All 12 second HTTP requests that ran the resident encoder recorded zero
  additional static GPU weight uploads compared with their first request on
  the same server. This includes the six strict Vulkan decoder sessions.
- All 24 CPU runs recorded 294 CPU projections and 72 CPU attention
  operations, with zero device dispatches.
- Fixed reference F16 CPU on this machine returned repeated token 0, exit 1.
  Its first decoder block contained 105,472 finite values, but block 27
  contained 105,472 non-finite values and all 151,936 first-step logits
  were non-finite. The same pinned oracle and weight on Metal produced
  correct output; its token IDs match all 12 Rust F16 runs. No arithmetic in
  the oracle was modified. This is token-level evidence, not whole-network
  bitwise floating-point equivalence.

## Mixed CPU/Vulkan dispatch

All six weights were also run with Auto and `RUST_GPU_MIN_OUTPUTS=50000`
through both CLI and HTTP. **24/24 passed**, with 2,952 prompt IDs and 480
generated IDs matching the same-format reference exactly. All transcripts
matched. Each of the 24 runs used both CPU and Vulkan projections.

| Sample | CPU projections | Vulkan projections | Total | Vulkan attention |
| --- | ---: | ---: | ---: | ---: |
| Korean | 142 | 152 | 294 | 72 |
| English | 2 | 292 | 294 | 72 |

These counts were identical across all six formats and both entry points.
The verifier checks the total projection and attention dispatch counts for
every request. The actual IDs and counts are in
[fallback-verification.json](fallback-verification.json).

## Before fusion: traced same-machine timing

Korean 4.644-second sample, eight threads, traced one-shot CLI wall time
(seconds, including initialization and loading). Reference uses the backend
in the coverage table and F16 KV. These are individual matrix measurements
with concurrent local workload, not a warmed throughput benchmark.

| Format | Rust CPU | Rust Auto | Rust Vulkan | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 3.118 | 1.291 | 6.651 | 0.91 |
| Q4_K_M | 0.825 | 1.942 | 10.178 | 0.82 |
| Q5_K_M | 0.937 | 1.160 | 6.276 | 4.87 |
| Q6_K | 0.973 | 1.209 | 6.112 | 0.87 |
| F16 | 1.662 | 1.943 | 7.105 | 0.88 |
| BF16 | 2.227 | 2.157 | 6.769 | 7.49 |

Strict Vulkan is slower for these short clips on M3 Max. It uploads the
weight set for each encoder execution and Qwen3 session, and synchronizes
between host-side encoder arithmetic and device projections and attention.
HTTP keeps the mapped model resident; the device execution arenas are
request-scoped.

## Earlier FFN fusion and profiling

The shared executor now records the two FFN projections and intermediate
`bias_relu` shader in one submission when both projections qualify for the
device. This uses the existing quantized, F16 and BF16 projection kernels.
Auto applies its normal threshold independently to each projection and
executes the ordinary path if either uses CPU. The status word preserves
the device's intermediate finite-value check.

Q8_0 Korean sample, 77 frames, M3 Max (MoltenVK), eight threads, F16 KV.
The following cumulative compute counters were observed at the end of the
encoder, including the same initial device warmup in both runs:

| Counter | Before | After |
| --- | ---: | ---: |
| Submissions | 367 | 294 |
| Static weight uploads | 295 | 295 |
| Static weight bytes | 248,218,688 | 248,218,688 |
| Host write bytes | 116,394,468 | 72,035,080 |
| Host read bytes | 115,275,904 | 70,332,836 |
| Explicit transfer submissions | 0 | 0 |

The 73 pairs eliminate 73 submit/wait round trips and 89,302,456 bytes of
host-visible intermediate copying (38.5%). These are mapped memory copies
on M3 Max's unified memory, with explicit transfer submissions absent.
The resident decoder still uploads another 633,496,576 weight bytes and reads
another 41,577,404 activation/KV/logit bytes per request.

Three alternating untraced `release-fast` CLI runs per configuration using
the same Korean sample on the same machine gave these median stage times
in seconds (internal total includes model setup):

| Format | Backend | Encoder before → after | Generate before → after | Total before → after |
| --- | --- | ---: | ---: | ---: |
| Q8_0 | CPU | 0.104 → 0.105 | 0.327 → 0.330 | 0.493 → 0.497 |
| Q8_0 | Auto | 0.818 → 0.832 | 0.330 → 0.334 | 1.257 → 1.226 |
| Q8_0 | Vulkan | 0.829 → 0.822 | 0.912 → 0.902 | 1.800 → 1.788 |
| Q4_K_M | CPU | 0.105 → 0.106 | 0.357 → 0.360 | 0.521 → 0.528 |
| Q4_K_M | Auto | 1.182 → 1.140 | 0.364 → 0.356 | 1.609 → 1.567 |
| Q4_K_M | Vulkan | 1.174 → 1.130 | 2.532 → 2.528 | 3.772 → 3.719 |

The large reduction in intermediate copying yields only a small end-to-end
latency change on this short clip. CPU SIMD is already fast. Remaining work
includes repeated request-scoped weight allocation/copies, per-layer host
boundaries, and the slower observed K-quant device decoder.

Parity tracing previously called `write_all` for every individual F32 value.
The Q8_0 Vulkan sample produced 21 logits sidecars containing 3,190,656 values
(12,762,624 bytes). Buffered output preserves the sidecar format; all 21
files were byte-identical before/after. Traced generation time for the sample
went from 5.861 s to 0.918 s in individual runs. Inference-only timings above
exclude this diagnostic overhead.

### Reusing the existing K-quant tiled kernel

The shared projection recorder already has tiled DP4A kernels for Q4_K and
Q5_K. Its `RMI_GPU_KQUANT_TILED=1` switch is process-wide. On the M3 Max,
three alternating Q4_K_M Korean CLI runs with strict Vulkan, tracing off,
gave the following medians:

| Kernel selection | Encoder | Generate | Total |
| --- | ---: | ---: | ---: |
| Default row kernels | 1.133 s | 2.541 s | 3.725 s |
| Existing tiled kernels | 0.354 s | 0.849 s | 1.260 s |

All six runs produced the same transcript. The overall time decreased by
66.2%. The existing default was established from Intel iGPU measurements
where tiling slowed down the resident decoder. A separate three-run alternating
Q5_K_M measurement on M3 Max also favored its default row kernel (total
1.029 s, encoder 0.336 s, generate 0.627 s) over the tiled kernel (total
1.357 s, encoder 0.385 s, generate 0.909 s). The switch is therefore useful
for the tested Q4_K_M configuration. At that stage the global default was
retained.

With the switch enabled, all six real weights passed the full 72/72
CPU/Auto/Vulkan CLI/HTTP matrix and 24/24 mixed Auto requests at threshold
50000. Prompt and generated IDs and dispatch counts matched the same gates as
the default path. See [tiled-verification.json](tiled-verification.json) and
[tiled-fallback-verification.json](tiled-fallback-verification.json).

The resident SAN-M implementation below consumes the shared projection,
attention and residual recorders. It adds parameterized LayerNorm, the
centered FSMN and fused-QKV splitting device recorders.
The resident decoder also has a compact top-1 path in `vulkan/dense.rs`;
using it for ASR requires preserving repetition penalties, parity diagnostics
and the KV shadow/recovery contract.

## Resident SAN-M and weight reuse

The model holds a reusable device encoder and a reusable Qwen3 device session.
The encoder uses the existing `BatchedLinearRuntime` weight and descriptor
cache, with all intermediate activations in its arena. The decoder uses the
existing `DenseVulkanSession` and resets its committed KV length for each
independent generation. The normal encoder arena reserves 512 frames; the
decoder reserves at least 1024 positions (bounded by the context limit), so
different sample lengths and typical HTTP requests reuse the same weights.
Larger requests rebind the existing immutable weight buffers to grown arenas
and refresh the encoder's small constants in the new arena. Decoder capacity
growth resets the KV state for the independent generation.
Mixed Auto dispatch retains the previous per-operator, request-scoped path.

The Q8_0 Korean sample on M3 Max with strict Vulkan recorded the following
cumulative counters at the end of encoding, including one device warmup.
The baseline is the already fused FFN implementation.

| Counter | FFN fusion | Resident SAN-M |
| --- | ---: | ---: |
| Submissions | 294 | 10 |
| Static weight bytes | 248,218,688 | 248,218,688 |
| Host write bytes | 72,035,080 | 3,709,800 |
| Host read bytes | 70,332,836 | 315,524 |
| End-to-end submissions | 329 | 45 |
| Peak live device allocation bytes | 710,538,592 | 1,178,112,336 |

The first resident request uploads the matrices and small constants. The next
HTTP request (120 frames) uses the same immutable weights and arenas. Its
encoder records nine compute submissions and copies only the input, status
and final embedding across the host boundary. The decoder still reads shadow
KV and logits back for the existing generation and fallback contract. The
larger retained GPU allocation is the cost of keeping both models' device
weights and their reserved scratch/KV arenas resident.

All 72 normal and 24 forced mixed Auto real-weight runs passed with the new
graph. Full resident encoder dispatch was recorded on the 48 Auto/Vulkan
normal runs. The shared LayerNorm (including the 1e-12 epsilon), centered FSMN
and QKV split were also tested directly against CPU implementations on Vulkan.

Encoder arena growth was tested with all six published GGUFs by rebinding
the graph from a 512-frame to a 1024-frame capacity and repeating the same
77-frame input. All embedding values matched exactly and static upload counts
and bytes stayed unchanged. In the normal CLI/HTTP matrix the second strict
Vulkan request also increased its maximum output budget from 128 to 1100
tokens. All six decoder arenas grew and retained their static weight buffers,
with the reference prompt IDs, generated IDs and transcripts preserved.

### Untraced performance across six files

Two alternating CLI runs and three warmed HTTP requests per format, policy
and version were measured with `release-fast`, eight threads and the same
4.644-second Korean clip. The baseline is the previous FFN-fused binary.
The warm HTTP request medians (seconds) are:

| Format | CPU before → after | Auto before → after | Vulkan before → after | Vulkan encoder before → after |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 0.403 → 0.392 | 0.636 → 0.535 | 1.122 → 0.958 | 0.300 → 0.213 |
| Q4_K_M | 0.436 → 0.440 | 1.293 → 1.179 | 3.270 → 3.145 | 0.943 → 0.820 |
| Q5_K_M | 0.601 → 0.581 | 0.668 → 0.549 | 0.732 → 0.593 | 0.170 → 0.089 |
| Q6_K | 0.611 → 0.598 | 0.708 → 0.580 | 0.744 → 0.612 | 0.165 → 0.084 |
| F16 | 1.078 → 1.056 | 1.211 → 1.090 | 1.594 → 1.370 | 0.464 → 0.353 |
| BF16 | 1.517 → 1.453 | 1.171 → 0.988 | 0.996 → 0.762 | 0.246 → 0.117 |

With the existing Q4_K tiled switch enabled, warm strict Vulkan Q4_K_M
improved from 0.990 s to 0.844 s (encoder 0.195 s to 0.123 s). Warm Auto
improved from 0.569 s to 0.483 s. See the individual runs in
[resident-benchmark.json](resident-benchmark.json) and
[resident-tiled-benchmark.json](resident-tiled-benchmark.json). These
measurements preceded the resize-only weight rebinding refinement. The
normal request path uses the same graph, capacity and resident weights.

The final binary was remeasured against the same baseline with one untraced
CLI run and three warmed HTTP requests per weight in strict Vulkan:

| Format | Warm HTTP before → final (s) | Encoder before → final (s) | HTTP time reduction |
| --- | ---: | ---: | ---: |
| Q8_0 | 1.097 → 0.961 | 0.307 → 0.210 | 12.4% |
| Q4_K_M | 3.246 → 3.095 | 0.923 → 0.818 | 4.7% |
| Q5_K_M | 0.701 → 0.576 | 0.165 → 0.083 | 17.8% |
| Q6_K | 0.699 → 0.570 | 0.160 → 0.077 | 18.5% |
| F16 | 1.565 → 1.380 | 0.466 → 0.353 | 11.8% |
| BF16 | 1.022 → 0.789 | 0.258 → 0.119 | 22.8% |

Q4_K_M with the optional tiled kernel measured 0.952 s → 0.874 s (encoder
0.194 s → 0.123 s) on the final build. Individual measurements are in
[resident-final-benchmark.json](resident-final-benchmark.json) and
[resident-final-tiled-benchmark.json](resident-final-tiled-benchmark.json).

The final default and tiled matrices each passed 72 normal requests and 24
mixed Auto requests, including all six strict Vulkan decoder expansions.

## Device timestamp profile

The resident graph now marks each encoder operation and dense decoder
operation through the existing Vulkan timestamp query pool
(`RMI_GPU_TIMESTAMPS=1`). Each reopened command buffer retains its starting
mark. `profile_gpu.py` checks all 294 encoder projection marks, 72 attention
marks and the presence of prefill and token steps. These measurements use
the CLI and a fresh process for every run, with the 77-frame Korean sample,
strict Vulkan, eight threads and `release-fast`. They cover GPU execution,
including device-side memory accesses and barriers. Host allocation,
weight upload, command recording and HTTP are outside the device intervals.

Three runs per format gave the following medians in milliseconds. The
row control sets `RMI_GPU_KQUANT_TILED=0`; the automatic run uses the final
device/format/row-count selection. The total is the median of the sum of the
three phases for each run.

| Format | Encoder GPU | Prefill GPU | Token GPU (20 steps) | Row control total | Automatic total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 202.7 | 355.6 | 316.9 | 894.3 | 878.7 |
| Q4_K_M | 111.4 | 250.2 | 283.5 | 3151.4 | 649.9 |
| Q5_K_M | 76.0 | 163.0 | 298.6 | 537.2 | 537.3 |
| Q6_K | 70.1 | 135.0 | 291.3 | 517.8 | 511.1 |
| F16 | 358.6 | 593.2 | 387.5 | 1306.9 | 1333.6 |
| BF16 | 113.3 | 214.2 | 382.8 | 718.5 | 708.0 |

The automatic shared operator selection uses the existing Q4_K DP4A tiled
kernel on Apple M3 Max when there are at least 32 activation rows. It retains
the measured row kernel for short projections and Q5_K. On Q4_K_M, forcing
row kernels gave encoder/prefill/token medians of 835.7/2002.8/295.3 ms.
Forcing tiled kernels gave 112.0/252.4/397.0 ms. The automatic path combines
the faster multi-row and single-row kernels, reducing total device intervals
by 79.4% versus the row control. Host encoder and decoder setup medians
remained similar (160 + 91 ms versus 155 + 85 ms).

Three alternating untraced CLI runs of each setting, including initialization
and weight upload, independently reproduced the improvement:

| Q4_K_M selection | Encoder (s) | Generate (s) | CLI internal total (s) |
| --- | ---: | ---: | ---: |
| Force row | 0.990 | 2.506 | 3.554 |
| Force tiled | 0.273 | 0.835 | 1.175 |
| Automatic | 0.274 | 0.709 | 1.043 |

With the automatic selection, three alternating untraced CPU/Vulkan CLI
runs per format on the same clip gave the following median internal stage
times, in seconds. The total includes model loading and device setup;
these host-clock measurements are separate from the device intervals above.

| Format | CPU encoder | CPU generate | CPU total | Vulkan encoder | Vulkan generate | Vulkan total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 0.109 | 0.335 | 0.510 | 0.384 | 0.880 | 1.322 |
| Q4_K_M | 0.106 | 0.372 | 0.541 | 0.296 | 0.712 | 1.060 |
| Q5_K_M | 0.142 | 0.450 | 0.653 | 0.250 | 0.627 | 0.938 |
| Q6_K | 0.144 | 0.467 | 0.672 | 0.244 | 0.616 | 0.921 |
| F16 | 0.371 | 0.750 | 1.189 | 0.562 | 1.230 | 1.847 |
| BF16 | 0.596 | 0.936 | 1.600 | 0.357 | 0.870 | 1.281 |

The BF16 Vulkan CLI is faster than the CPU CLI on this workload. For Q5_K_M
and Q6_K, the measured device interval is already shorter than the full CPU
CLI time, while the fresh-process Vulkan CLI still has higher latency.
For Q8_0, Q4_K_M and F16, even the device interval exceeds the full CPU
CLI time, leaving additional opportunities in the GPU kernels. See the
36 individual untraced runs in [gpu-cpu-cli.json](gpu-cpu-cli.json).

The Q5_K tiled variant was slower on all three phases; Q8_0 transposed
weights produced only a small device-time change and additional setup work.
Both retain their usual default. The main remaining compute costs are
the F16 encoder's F32-activation weight-only projections (330.7 ms of
358.6 ms) and decoder prefill projections (554.8 ms of 593.2 ms for F16).
Single-token decoder attention takes approximately 105 ms over 20 decode
steps across the six formats. Its prepared F16 path rounds queries and
attention probabilities before reductions; the existing online F32 attention
has a different numerical contract. Encoder LayerNorm, FSMN, and splitting
account for only a few milliseconds, so the projection kernels dominate.

Raw per-run data is retained in [row control](gpu-profile-row.json),
[automatic](gpu-profile-auto.json), [forced tiled](gpu-profile-kquant-tiled.json),
[Q8 transposed](gpu-profile-q8-transposed.json), and
[untraced CLI comparison](gpu-cli-ab.json).

The automatic kernel selection passed the full six-weight validation again:
72/72 normal CLI/HTTP requests and 24/24 forced mixed Auto requests. All
11,808 prompt IDs and 1,920 generated IDs matched their references. Each
request recorded 294 total encoder/adaptor projections and 72 attention
operations, and all six strict Vulkan decoder expansions reused their
static weights. [verification.json](verification.json) and
[fallback-verification.json](fallback-verification.json) contain the
current results.

## F16 tiling, prepared attention fusion and Q8_0 compact tiling

2026-12-24, Apple M3 Max/MoltenVK 1.4.2. All three selectors live in
the shared Vulkan operator recorder.

- F16 weight-only projections reuse the existing floating-point tiled
  matmul with a native F16 weight loader and F32 activations. The tile uses
  F32 FMA accumulation in the fast tier. Prepared F16 projections have a
  four-column, eight-token tile that rounds the input once and keeps the
  16 independent F32 accumulation streams and reduction order. The latter
  is selected for the mode-2 prepared contract. Both require at least 32
  token rows and an input width of at least 128.
- The prepared-F16 attention kernel computes causal scores, compensated
  softmax and values in one dispatch. A 128-lane group handles one query
  head, retaining normalized F16 probabilities in shared memory, and writes
  the existing score scratch once. It keeps the 64-lane softmax tree and
  16-stream score/value reductions. The fast tier selects it for head
  dimension 128, up to 1,024 visible keys, and the mode-2 reduction. Longer
  contexts and other numerical modes use the existing three-stage recorder.
- For native-layout Q8_0 on the NEON reduction contract, the eight-token
  compact DP4A tile reuses the wide kernel's weight decode and accumulation.
  Its 4.5 KiB shared tile (previously 18 KiB) and flattened activation loads
  reduce workgroup resource demand on the tested device. The selector applies from 32
  token rows; transposed layouts and single-token projections keep their
  existing kernels.

The M3 Max defaults can be overridden with `RMI_GPU_F16_TILED`,
`RMI_GPU_FUSED_ATTENTION` and `RMI_GPU_Q8_COMPACT`. The previous binary was
profiled before editing. The final binary was then profiled with all three
new selectors disabled and with automatic selection, alternating the two
conditions three times per weight. Each run uses the same 77-frame Korean
sample and 20 generated tokens, strict Vulkan, F16 KV and `release-fast`.
All durations below are Vulkan device-clock intervals in milliseconds.
The control retains the earlier automatic Q4_K selection.

| Format | Previous binary total | Matched control total | Automatic encoder | Automatic prefill | Automatic token | Automatic total | Reduction vs control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 871.0 | 937.5 | 140.4 | 242.9 | 256.1 | 635.0 | 32.3% |
| Q4_K_M | 639.1 | 641.2 | 99.8 | 205.1 | 266.8 | 571.0 | 11.0% |
| Q5_K_M | 526.2 | 546.8 | 66.4 | 113.8 | 261.9 | 440.7 | 19.4% |
| Q6_K | 497.6 | 536.0 | 72.8 | 130.6 | 274.0 | 479.0 | 10.6% |
| F16 | 1316.6 | 1453.3 | 159.5 | 180.6 | 347.6 | 678.8 | 53.3% |
| BF16 | 706.8 | 707.4 | 111.7 | 196.8 | 319.1 | 628.8 | 11.1% |

The total is the median of each run's summed stages. The separate stage
medians need not add up to the total median. The matched comparison uses
the same executable and changes only the three kernel selectors.

| Projection / attention | Matched control | Automatic |
| --- | ---: | ---: |
| F16 encoder matmul | 360.1 | 129.5 |
| F16 decoder prefill projections (QKV, output, gate/up, down) | 599.1 | 163.4 |
| Q8_0 encoder matmul | 182.8 | 111.5 |
| Q8_0 decoder prefill projections | 335.8 | 217.5 |
| Q6_K decoder prefill attention | 24.2 | 7.8 |
| Q6_K decoder token attention (20 steps) | 109.2 | 51.0 |

Across all six formats, decoder prefill attention measured 23.7–24.7 ms
in the control and 6.9–7.8 ms with fusion. Token attention measured
104.3–111.1 ms and 47.9–54.7 ms respectively. The GPU intervals include
device memory access and synchronization barriers. Host allocations,
weight uploads, command recording and HTTP are outside those intervals.

Individual runs and stage breakdowns are retained in
[previous binary](gpu-profile-before-optimization.json),
[matched control](gpu-profile-kernel-control.json) and
[automatic selection](gpu-profile-f16-q8-attention.json).

The automatic path passed all 72 normal CLI/HTTP cases and 24 mixed Auto
cases again (11,808 prompt IDs and 1,920 generated IDs identical to the
same-format references, with all transcripts matching). Every request
recorded 294 projections and 72 attention operations in the SAN-M encoder
and adaptor. All six strict Vulkan decoder capacity increases reused the
resident weights. A separate four-case strict Vulkan Q8_0 run with
transposed weights forced also passed ([verification](q8-transposed-verification.json)).

The physical grouped-projection test covers unequal column widths, token
tails and a width of 160. Prepared F16 results match the original shader
bit for bit. The F16 weight-only tile preserves activations outside the
half range, with the per-element gate `2e-5 * max(1, abs(reference))`
against the compensated device kernel. Compact Q8_0 matches the wide DP4A
tile bit for bit, including a final chunk with only one 32-value block. The fused
attention test compares both probabilities and outputs bit for bit with the
three-stage implementation, at multiple causal bases including 1,024
visible keys, grouped KV heads and F16 subnormal values. All three tests
passed on MoltenVK.

## End-to-end CPU and Vulkan retest

2026-12-24, Apple M3 Max/MoltenVK 1.4.2, `release-fast`, eight threads,
F16 KV, greedy decoding, maximum output budget 128, and prefill batch size
64. All six GGUF files passed their pinned SHA-256 checks. The official
Korean clip is 4.644 seconds with 103 prompt tokens. The English clip is
7.176 seconds with 143 prompt tokens and automatic language selection.
Both clips generated 20 tokens in every run.

The table gives median elapsed seconds as CPU → strict Vulkan. Each cell
uses five runs per backend in alternating order on the same build. CLI
times span process start to exit with the model files in the OS page cache.
HTTP times span a localhost multipart request to its complete response,
with one warmup per clip and backend and one request in flight. Tracing was
off during these 240 measurements. Q8_0 and F16 were retested after separate
local compilation and test work affected the initial CPU timings. The
timed runs and warmups matched the previously verified transcripts.

| GGUF | Korean CLI | Korean warm HTTP | English CLI | English warm HTTP |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 0.702 → 1.362 | 0.428 → 0.775 | 0.797 → 1.525 | 0.556 → 0.956 |
| Q4_K_M | 0.688 → 1.311 | 0.539 → 0.784 | 1.061 → 1.817 | 0.657 → 1.205 |
| Q5_K_M | 0.879 → 1.203 | 0.618 → 0.625 | 1.080 → 1.361 | 0.933 → 0.706 |
| Q6_K | 0.861 → 1.196 | 0.681 → 0.606 | 1.184 → 1.296 | 0.909 → 0.712 |
| F16 | 1.354 → 1.494 | 1.083 → 0.830 | 1.727 → 1.668 | 1.533 → 1.004 |
| BF16 | 1.768 → 1.506 | 1.467 → 0.793 | 2.253 → 1.609 | 1.997 → 0.929 |

In warm HTTP, Vulkan reduced BF16 latency by 46.0–53.5%, F16 latency by
23.4–34.5%, and Q6_K latency by 11.1–21.7%. Q5_K_M was close on Korean and 24%
faster on English. CPU led on Q8_0 and Q4_K_M on both clips. The first
Vulkan request uploaded 522–1,581 MiB of static weights and constants,
depending on the file. All profiled warm requests recorded zero static
uploads.

### Warm Vulkan device time and remaining costs

These milliseconds come from three additional timestamped HTTP requests
per clip and weight. Each triplet is SAN-M encoder / decoder prefill /
20 autoregressive decoder steps. The timings include device memory access
and barriers within the timestamped submissions.

| GGUF | Korean GPU (ms) | English GPU (ms) |
| --- | ---: | ---: |
| Q8_0 | 141 / 246 / 308 | 171 / 363 / 325 |
| Q4_K_M | 108 / 222 / 305 | 153 / 591 / 302 |
| Q5_K_M | 72 / 127 / 304 | 95 / 183 / 309 |
| Q6_K | 74 / 126 / 279 | 107 / 183 / 277 |
| F16 | 157 / 194 / 345 | 171 / 328 / 371 |
| BF16 | 120 / 211 / 349 | 131 / 290 / 357 |

**Prefill chunk tails.** The English prompt splits into 64 + 64 + 15
rows. Q4_K_M spent 131, 131 and 327 ms on those chunks. The last chunk
falls below the 32-row cutoff for tiled Q4_K and uses the ordinary kernel.
Setting `--prefill-batch-size 48` gives 48 + 48 + 47 rows with the same
three submissions. A separate alternating test on the same English clip
gave these medians, with five untraced requests and three device-profiled
requests per setting. The 48-row CLI probes reproduced all 143 prompt
and 20 generated token IDs for each of the three weights.

| GGUF | Prefill GPU 64 → 48 (ms) | Warm HTTP 64 → 48 (s) |
| --- | ---: | ---: |
| Q4_K_M | 574.4 → 307.0 | 1.102 → 0.855 |
| F16 | 341.1 → 283.9 | 1.013 → 0.948 |
| Q8_0 | 361.8 → 348.4 | 0.988 → 0.965 |

The 48-row experiment motivates balancing chunk sizes within the existing
64-row capacity. A fixed size of 48 gives the Korean prompt a seven-row
tail. Projection selection depends on both the weight format and row count.

**Projection kernels.** The 20 single-token steps take 277–371 ms across
both clips. Their QKV, attention output, FFN and vocabulary projections
account for 120–238 ms. F16 and BF16 have the largest single-token
projection totals. Q8_0 also spends 107–129 ms in encoder matmul and
218–323 ms in prefill projections. Decode attention accounts for 49–76 ms.
SAN-M LayerNorm and FSMN together account for roughly 3–5 ms. The shared
matvec kernels and Q8_0 multi-row projections are the main compute targets
after the prefill tail.

**Host-visible reads.** Warm Vulkan requests use 31 submissions for
Korean and 32 for English, including 20 sequential decode submissions.
Host-read counters report 39.94 and 49.02 MiB per request respectively,
with zero separate transfer submissions on this unified-memory device.
Of this volume, the GPU returns 26.91 or 35.66 MiB of KV deltas as F32 for
the CPU shadow and 12.17 MiB of full vocabulary logits over 21 outputs.
A strictly device-resident F16 KV path and the shared device top-1
reduction could reduce those reads. They need to retain the numeric mode,
finite checks, commit behavior, and the existing sampling and trace
contracts. The counters quantify read volume. The latency savings still
require an implementation and direct timing.

Per-run elapsed times, device timestamps, memory counters and the prefill
probe are in [e2e-cpu-vulkan.json](e2e-cpu-vulkan.json).

## Balanced Vulkan prefill

The resident Qwen3 decoder divides the prompt into `ceil(rows / 64)`
chunks at the default Vulkan row cap. Chunk sizes differ by at most one
row. A split prompt has at least 32 rows per chunk, enough for the M3 Max
Q4_K tiled path. Korean now uses `52 + 51` rows instead of `64 + 39`.
English uses `48 + 48 + 47` instead of `64 + 64 + 15`. CPU and explicitly
smaller batches keep their fixed-size grouping.

### End-to-end latency

2026-12-24, Apple M3 Max and MoltenVK 1.4.2, `release-fast`, eight CPU
threads, F16 KV and greedy decoding. Both official clips generated 20
tokens on all six SHA-256-verified weights. The table gives median seconds
as **CPU / previous Vulkan / balanced Vulkan**. Each cell uses three
untraced runs per variant in rotating order. CLI time starts at process
launch with model pages warm in the OS cache. HTTP time covers the complete
localhost multipart request after one warmup per clip and server.

| GGUF | Korean CLI | Korean warm HTTP | English CLI | English warm HTTP |
| --- | ---: | ---: | ---: | ---: |
| Q8_0 | 0.645 / 1.317 / 1.315 | 0.454 / 0.781 / 0.794 | 0.790 / 1.480 / 1.483 | 0.554 / 1.007 / 0.964 |
| Q4_K_M | 0.669 / 1.169 / 1.187 | 0.448 / 0.683 / 0.672 | 0.847 / 1.574 / 1.290 | 0.619 / 1.090 / 0.841 |
| Q5_K_M | 0.818 / 1.095 / 1.045 | 0.596 / 0.567 / 0.557 | 1.050 / 1.196 / 1.185 | 0.896 / 0.675 / 0.652 |
| Q6_K | 0.901 / 1.110 / 1.122 | 0.750 / 0.585 / 0.589 | 1.179 / 1.232 / 1.230 | 0.984 / 0.690 / 0.704 |
| F16 | 1.530 / 1.604 / 1.557 | 1.571 / 0.930 / 0.931 | 1.995 / 1.711 / 1.676 | 1.981 / 1.242 / 1.158 |
| BF16 | 2.230 / 1.581 / 1.689 | 1.868 / 0.905 / 0.826 | 2.851 / 1.703 / 1.715 | 2.615 / 1.077 / 1.104 |

English Q4_K_M saves 284 ms in CLI (18.0%) and 249 ms in warm HTTP
(22.9%). Warm Vulkan serves both clips faster than CPU for Q5_K_M, Q6_K,
F16 and BF16. CPU leads Q8_0 and Q4_K_M on both clips. BF16 Korean saw
108 ms longer CLI latency and 79 ms shorter warm HTTP latency in this run.

### Device prefill time

Separate warm HTTP requests with Vulkan timestamps give prefill medians in
milliseconds. The four quantized weights use three samples per variant and
clip. F16 and BF16 use five additional alternating samples because their
initial timestamp runs varied in both prefill and single-token decode.
The evidence includes both series, individual chunk times and stage totals.

| GGUF | Korean GPU prefill (ms) | English GPU prefill (ms) |
| --- | ---: | ---: |
| Q8_0 | 239.2 → 235.4 | 360.7 → 340.8 |
| Q4_K_M | 215.2 → 222.5 | 552.8 → 299.1 |
| Q5_K_M | 119.8 → 116.5 | 177.2 → 174.4 |
| Q6_K | 134.4 → 128.0 | 190.9 → 186.8 |
| F16 | 185.5 → 198.9 | 307.4 → 257.8 |
| BF16 | 194.4 → 196.4 | 275.7 → 281.4 |

The old English Q4_K_M 15-row tail alone took 299.9 ms. All three balanced
chunks use the tiled kernel, and their total prefill time fell by 45.9%.
The old Korean blocks already met the 32-row cutoff. English F16 saved
49.6 ms in the repeat, while Korean F16 cost 13.4 ms more in prefill and
had nearly identical untraced warm HTTP latency. Warm requests on both
builds used 31 GPU submissions for Korean and 32 for English with zero
static uploads. [Per-run timings](balanced-prefill-performance.json).

### Token alignment

All 72 CPU, Auto and strict Vulkan CLI/HTTP cases passed again. All 8,856
prompt IDs, 1,440 generated IDs and 72 transcripts match the same-format
`transcribe.cpp` reference and the previous matrix. F16 used the pinned
Metal reference. The other five formats used the pinned CPU reference.
The six strict Vulkan decoder cache increases reused their resident weights.
[Token and dispatch evidence](balanced-prefill-verification.json).

## Initial Q8_0 real-weight results (CPU-only stage)

Oracle: transcribe.cpp `c5f26f94503e1dfe1ba48856e08feff4e74915a9`,
CPU, F16 KV, ITN on, eight threads. [oracle.patch](oracle.patch) only maps the
two ISO language codes to the official prompt names and logs token IDs.
Rust: release-fast, CPU, F16 KV, greedy, eight threads. WAV inputs are from
the upstream checkpoint revision `cf67a93`.

| Example | Language hint | Prompt IDs identical | Generated IDs identical | Transcript |
| --- | --- | ---: | ---: | --- |
| ko.wav | ko | 103/103 | 20/20 | 조금만 생각을 하면서 살면 훨씬 편할 거야. |
| ko.wav | auto | 100/100 | 20/20 | same |
| en.wav | en | 145/145 | 20/20 | The tribal chieftain called for the boy, and presented him with fifty pieces of gold. |
| en.wav | auto | 143/143 | 20/20 | same |

- `ko.wav` SHA-256: `1cd75fb206fd89cba8e12b83c9338801467718e8f05491d8fb182e7da5de6f35`.
- `en.wav` SHA-256: `f317ba6abfda62cdd2e9e72f756c2e4cfedbe32a1bc64cbe9735ee897a2b94d9`.
- The official tokenizer's Korean/auto prompt and suffix IDs matched the
  actual bundled GGUF tokenizer in the ignored real-weight test (1 passed).
- Auto compute in the default build used CPU and produced the same Korean
  transcript. Unsupported language `ru`, redundant `--mmproj` and strict
  Vulkan in the non-Vulkan build each returned an error with nonzero exit.
- In release-fast on this machine, the auto-hint runs took 0.614 s (Korean)
  and 0.788 s (English) including model loading; reference model load +
  mel + encoder + decode timings were 0.692 s and 0.764 s respectively.
  These single-run timings are informational, not a throughput benchmark.

## Engineering checks

- `cargo check --locked --bin rust-model-inference` passed.
- `cargo build --locked --profile release-fast --features vulkan,parity-trace
  --bin rust-model-inference --bin rust-model-server` passed.
- `cargo test --locked --profile release-fast --features vulkan,parity-trace
  --lib funasr`: 15 passed, 2 ignored (requires real assets). The new counting
  kernel regression verifies one CPU projection per input row and one bias
  addition for CPU and Auto fallback.
- `cargo test --locked --profile release-fast --features vulkan,parity-trace
  --lib compute::linear::tests`: 12 passed, 9 ignored by default. All eight
  device-specific ignored tests passed on MoltenVK when run serially,
  including threshold dispatch, device failure recovery, F16 rounding, and
  the new single-submission ReLU projection pair.
  The remaining scalar selection test passed in a fresh process with
  `RMI_SCALAR=1`.
- The ignored real-weight tokenizer and tensor-contract test passed for
  all six checkpoint files; the shared HTTP cancellation/slot test passed.
- Both binaries passed the default-feature `cargo check`.
- The full library suite with `vulkan,parity-trace` changed from 2,532 passed,
  9 failed, 435 ignored to 2,533 passed, 9 failed, 436 ignored. All nine
  failed test names were identical across the two runs. The parity trace
  schema and repeated-sidecar tests passed.
- After the resident encoder and arena-rebind changes, the full library suite
  recorded 2,533 passed, 9 failed, 438 ignored. The nine failures were again
  identical to the pre-residency baseline. The two new ignored device tests
  were run explicitly: the row operators passed against CPU, and the encoder
  resize test passed with each of the six real weights. The eight shared
  Vulkan linear device tests also passed, along with the CPU-only binary check.
- After the device profiling and automatic K-quant selection changes, the
  full library suite recorded 2,534 passed, 9 failed, 438 ignored. All nine
  failed test names match the previous run. The new selection test passed,
  all eight shared Vulkan linear device tests passed again, and
  `q4_k_cooperative_matches_row_kernel_in_both_reductions` passed on MoltenVK.
  Both Vulkan release-fast binaries built and both default-feature binaries
  passed `cargo check`.
- After the F16, Q8_0 and prepared-attention changes, the full library suite
  recorded 2,535 passed, 9 failed, 441 ignored. The nine failures match the
  2,534/9/438 pre-change run by test name. The three new physical tests,
  existing Q8 CPU-reduction and wide/tail/fallback tests, the F32 grouped
  projection test, eight shared linear device tests, the scalar selection
  test, the SAN-M row-operator test and all six real-weight encoder resize
  tests passed explicitly. Both release-fast executables built and both
  default-feature executables passed `cargo check`.
- After balanced Vulkan prefill, the full library suite recorded 2,536
  passed, 9 failed and 441 ignored. The nine failures match the before-run
  list by name. The chunk partition test and physical Vulkan Qwen3 test
  for logits, KV bits and submission counts passed. Both Vulkan release-fast
  binaries built and both default-feature binaries passed `cargo check`.
- All 345 manifest hashes and all 156 registered SPIR-V modules passed their
  hash and Vulkan 1.1 validation checks. The eight shaders changed or added
  for this optimization rebuilt to identical module bodies with glslang
  16.7.0, and their workgroup dimensions and shared-memory sizes passed.
  The four previously added SAN-M row shaders are now registered and also
  rebuild from source. The full shader rebuild comparison stops at the
  unchanged `q4_k_weight_only_tiled.spv` because its module body differs from
  this compiler's output.
- HTTP rejected unsupported language, response format, non-greedy temperature,
  zero token budget, custom prompt, missing input, malformed WAV, excessive
  context, and more than 30 seconds of audio. Default server language worked.
- CLI architecture dispatch test passed.
- Changed Rust files passed rustfmt; `git diff --check` passed.
- Cargo binary target inventory unchanged.
- The legacy split-format FunASR math regression tests passed. Its original
  real-weight fixture was unavailable in this worktree.
