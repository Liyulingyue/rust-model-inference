# Majorana 1 validation

Status is **Experimental**. BF16 has real-weight CPU evidence. Q4_K mixed has
real-weight CPU, HTTP, SSE, Auto, and strict Vulkan evidence. F32, F16, Q8_0,
and IQ4_NL have a converter path and a runtime path but no real-weight export
yet: the support is there, the evidence is not. The ladder below says what
each of those rows would still have to show and what it would cost.

## Fixed inputs

| Item | Pin or value |
| --- | --- |
| ModelScope repository | `SyzygyResearch/Majorana-1` |
| ModelScope revision | `8d58a811097f32dabe9507a4e10b4baafc1e74f8` |
| Packed format | `inkling_packed_v1` |
| Text parameters | 26,070,742,528 |
| Packed text bytes | 5,587,433,034 |
| Architecture | `inkling2_loop` |
| Width / layers | 2,304 / 24 |
| Experts / top-k | 128 / 8 |
| Loop | layers 6 through 17, three passes, rank 64 |
| Vocabulary | 201,024 rows, 200,058 active tokens |
| Sliding window | 1,024 tokens |
| Reference | llama.cpp `e18d1b21505423004e48b85403e3c699407e97c1` |
| KV baseline | F32 |
| Sampling baseline | greedy, temperature 0 |

The complete source hash manifest is stored in
`tools/converter/majorana_1/source.json`. The downloaded ModelScope source
files and the tokenizer fixtures passed SHA-256 and exact token-ID checks on
the Apple M4 host. The pinned reference and Rust tokenizer produced these IDs
for `The capital of France is`.

```text
[371, 151451, 149879, 151194, 149884]
```

## Coverage matrix

| Weight format | CPU CLI / HTTP | Auto | Strict Vulkan | Alignment | Status |
| --- | --- | --- | --- | --- | --- |
| BF16 | passed | passed | passed | 6/6 CPU (M4); 6/6 greedy, 5/6 numeric on the NVIDIA host | six-step CPU logits, greedy IDs, tokenizer fixtures, and CPU CLI/HTTP/SSE |
| F32 | pending | pending | pending | pending | converter and runtime path present; the 104 GB export buys no new separation (see the ladder below) |
| F16 | pending | pending | pending | pending | converter and runtime path present; the 52 GB export is the cheap near-zero-noise row |
| Q8_0 | pending | pending | pending | pending | converter and runtime path present; would add the Q8_0 activation path on the 128 expert banks |
| Q4_K mixed | passed | passed | passed | 3/6 each CPU and Vulkan (M4); 6/6 greedy, 2/6 numeric on the NVIDIA host | 17.6 GiB export, Q8_0 fallback for 1,152-wide expert down rows |
| IQ4_NL | pending | pending | pending | pending | converter and runtime path present; 32-value blocks divide the 1,152-wide expert rows, so the export stays single-type |

The existing Inkling 2 device path offloads the output projection. Attention,
short convolution, loop controllers, routing, and expert layers execute on the
CPU. Q4_K Auto and strict Vulkan passed the CLI, HTTP JSON, SSE, and overflow
checks with five and nine recorded output-projection submissions. Auto with a
missing ICD fell back to CPU and passed the same checks. We compared BF16 on
CPU and Q4_K on CPU and Vulkan against the pinned reference.
Strict Vulkan with the ICD hidden rejected startup with a nonzero exit.

Two empty cells are worth writing down. The JEV surface is the shared decision
engine rather than a model feature: it renders the model's own chat template
and reads the label probabilities, so Majorana 1 would take the same path as
the legacy Inkling 2 files, with the same model-agnostic fixture in
`tools/oracle/inkling2/check_interfaces.py`. It is untested here, not
unimplemented, and the same harness would close it -- the fixture's inputs do
not mention the model, though the label it expects ("Blue" for "The sky is
blue.") is a property of the model's own template, so the first run reports
whether that expectation holds here. The BF16 row had no Auto or strict Vulkan
cell on the M4 host: the device path offloads the output projection only, and the
Q4_K row already shows what that path costs -- its Vulkan and CPU columns are
identical (3/6 steps within tolerance, max relative L2 0.032178 on both), so
the device output projection adds nothing to the residual. The NVIDIA
re-measurement below filled those two cells for BF16, and the device columns
are identical to the CPU column there as well.

### The weight-format ladder

The four pending rows are missing evidence, not support: the converter takes
`--outtype f32`, `f16`, `bf16`, and `q8_0` directly, `q4_k` and `iq4_nl`
through the pinned quantizer, and the runtime loads F32, F16, BF16, Q8_0,
IQ4_NL, and Q4_K weights through the shared kernels. `check_export` reads
the GGML type of every tensor it expects, so an export that lands in the
wrong format is caught by the converter itself.

What each pending row would still have to show differs, and the price differs
with it. The weight quantization noise and the observed residual sit in
different places: BF16 rounds every weight to eight significant bits, which
is about 0.11% in relative L2, while the BF16 replay's worst step is 1.967%
-- roughly eighteen times the weight noise. The residual of that row is
therefore arithmetic, not weight storage: removing the weight rounding
entirely would move the worst step by well under a tenth of a percentage
point and would not change any step's verdict against the 2% gate. An F32
export costs 104 GB of GGUF on top of the 52 GB materialized checkpoint for
that, so it stays conversion-only; F16 is the near-zero-noise row at the
same 52 GB as the BF16 export, with 0.024% of weight noise against a
reference that reads the same rounded weights. Q8_0 rounds to eight bits
with a per-32 F16 scale, so its weight noise is the same order as BF16's,
and it would place one step between the 4-bit K-quant and the dense rows.
IQ4_NL is the cheapest of the four to close: its 32-value blocks divide the
1,152-wide expert rows exactly, so unlike the Q4_K export it needs no Q8_0
fallback and stays a single-type file.

## Six-step replay

The shared Inkling 2 comparator checks greedy IDs exactly and uses relative L2
≤ 0.02 and KL ≤ 0.01 for floating-point logits. Each implementation consumed
the same reference tokens. Each row compares Rust with llama.cpp on the same
GGUF across all 200,058 active logits per step.

| Weights and device | Greedy matches | Within both tolerances | Max relative L2 | Max KL |
| --- | --- | --- | --- | --- |
| BF16 CPU | 6/6 | 6/6 | 0.019670 | 0.002479 |
| Q4_K mixed CPU | 6/6 | 3/6 | 0.032178 | 0.002658 |
| Q4_K mixed Vulkan | 6/6 | 3/6 | 0.032178 | 0.002658 |

The original limits apply to every step. Before the changes BF16 passed 5/6
(maximum relative L2 0.020228) and Q4_K passed 3/6 (0.036464). On replay,
BF16 passes all steps. Mixed Q4_K exceeds relative L2 at steps 0, 1 and 5
(zero-based) on both backends. All three KL series pass.

| Step | BF16 CPU relative L2 | Q4_K CPU relative L2 | Q4_K Vulkan relative L2 |
| ---: | ---: | ---: | ---: |
| 0 | 0.016643 | 0.031641 | 0.031641 |
| 1 | 0.019670 | 0.022756 | 0.022756 |
| 2 | 0.003629 | 0.016947 | 0.016947 |
| 3 | 0.002628 | 0.014024 | 0.014024 |
| 4 | 0.012016 | 0.019752 | 0.019752 |
| 5 | 0.016401 | 0.032178 | 0.032178 |

### Where the deviations grow

The pinned Inkling 2 graph clips channel-scaled vectors with a denominator
of `max(norm, threshold)`. Adding an epsilon to the norm shrank vectors near
the threshold. Correcting clipping alone still left BF16 at 5/6. The revised
BF16 projection rounds activations to BF16, then widens the product sums to
F64. The NEON and AVX2 wide kernels keep the scalar `dot_wide` reference's
four independent F64 lanes and reduction order, so the SIMD dispatch is
bitwise identical to the scalar fallback. The wide accumulation is opt-in
per architecture: `inkling2_loop` uses it, and the legacy `inkling2` runtime
keeps the F32 accumulation that its own record
([`../inkling2/validation.md`](../inkling2/validation.md)) pinned against the
reference trace. The F32 router uses ggml's four-accumulator
`ggml_vec_dot_f32` order, because a one-ULP difference in the router is
enough to flip the expert selection, and the selected expert scores are
summed in F64 before normalization.

Intermediate captures on the first prompt token show how rounding affects
the loop. During diagnosis, the BF16 expert input at visit 0 had a relative
L2 of 1.52e-7 before activation rounding. Two values near -0.000121355
rounded to adjacent BF16 values. On mixed Q4_K, the expert down projections
consume Q8_0 activation blocks. At visit 10, the relative L2 of the expert
inputs was 2.05e-7. The maxima of one 32-element block were 0.81463057 and
0.81463045. Dividing by 127 and storing the scale in FP16 produced 0.00641632
and 0.00641251. These diagnostic snapshots precede the final run and
illustrate the amplification mechanism.

A second CPU capture with expert IDs enabled reproduced the final six
Q4_K logit vectors. On the last prompt token, the first differing top-eight
set was at visit 9. Rust selected expert 62 and llama.cpp selected expert
100 alongside seven common experts. The largest CPU-to-Vulkan relative L2
over the six steps was zero. Both paths execute the expert loop on CPU.

Quantization loss was measured by replaying the BF16 history in llama.cpp
with Q4_K. The maximum relative L2 was 0.07693 and maximum KL was 0.01599.
All six greedy IDs agreed.

### Re-measurement on the NVIDIA shared-memory machine

The conversion and the runtime were run again on an aarch64 Linux host with
121 GiB of unified memory and 20 cores, against the same pinned source release
and the same pinned reference commit.

The source came from ModelScope revision `8d58a811097f32dabe9507a4e10b4baafc1e74f8`:
all 40 files matched `source.json` by size and SHA-256. The materializer turned
the packed payload into 28 shards (28,444,577,352 bytes) and a
`majorana_1_materialized_v1` receipt with 742 tensors (F32 74, BF16 572,
F8_E4M3 48, U8 48); the converter's own `verify_checkpoint` accepted that
receipt against the shard headers. The BF16 export through the pinned
llama.cpp exporter produced 52,226,509,312 bytes and 704 tensors; the mixed
Q4_K export, quantized by the pinned `llama-quantize` built from a Git checkout
at the pinned commit, produced 18,880,210,432 bytes.

| Weights and device | Greedy matches | Within both tolerances | Max relative L2 | Max KL |
| --- | ---: | ---: | ---: | ---: |
| BF16 CPU | 6/6 | 5/6 | 0.020846 | 0.000557 |
| BF16 strict Vulkan | 6/6 | 5/6 | 0.020846 | 0.000557 |
| Q4_K mixed CPU | 6/6 | 2/6 | 0.057166 | 0.004471 |
| Q4_K mixed strict Vulkan | 6/6 | 2/6 | 0.057166 | 0.004471 |

The reference is the pinned llama.cpp commit built with the CPU backend only, and
the prompt IDs are the ones above. The greedy IDs agree with the Apple M4 row on
all six steps for both formats; the numeric residuals are larger than the M4
numbers (BF16 5/6 against 6/6, Q4_K 2/6 against 3/6), which is what a different
reference build on a different CPU produces -- the same effect the shared
Inkling 2 record documents for its own matrix. The device rows are identical to
their CPU rows, as the M4 rows are. A repeat of the BF16 CPU oracle reproduced
the 200,058 logits bit for bit, so the residuals come from the contracts and the
reference build, not from run-to-run noise.

The BF16 runtime run on this host produced six greedy tokens in 14.61 s with a
27.5 GB resident set (the 52 GB file is mapped, so only the touched pages are
resident). Auto and strict Vulkan each recorded six output-projection submissions
and 926,319,680 uploaded bytes -- the same counts the M4 row records -- and
produced the same text as the CPU path. The shared Inkling 2 interface harness
passed CLI, JSON HTTP, SSE and context overflow for the Q4_K file on CPU, Auto
and strict Vulkan, with Vulkan submissions in the two device rows.

## Short decode benchmark before the precision changes

Apple M4, 16 GiB, external SSD, Q4_K mixed, eight threads, F32 KV, one
sequence. The five-token prompt above produced 33 greedy predictions. Replay
used the same history throughout. Each cell shows the median of three runs.
The first step includes prompt processing after model setup. Decode throughput
divides the number of steps by their summed durations.

| Path | First step (s) | Next 32 (tokens/s) | Last 16 (tokens/s) |
| --- | ---: | ---: | ---: |
| Rust CPU | 2.96 | 3.36 | 3.90 |
| Rust Vulkan output projection | 3.90 | 2.96 | 3.05 |
| llama.cpp CPU | 6.76 | 2.95 | 3.96 |

The 17.6 GiB file exceeds physical memory and file cache state varied between
runs. The llama.cpp probe used CPU, batched prompt, disabled flash attention
and disabled repacking. Its step timer includes a local logits dump. The Rust
release-fast oracle ran with parity dumps disabled. All three Vulkan traces
recorded 33 output projections. The CPU handles the remaining layers.

## BF16 short decode benchmark

Apple M4, 16 GiB, external SSD, BF16, eight threads, F32 KV, one sequence.
The six-token reference history from the alignment run above was replayed
through both implementations. Each row is the median of three runs; the first
step includes prompt processing and paging the 49 GiB checkpoint, which is
three times physical memory. The previous-SIMD row used the pre-precision
change release binary from the same host.

| Path | First step (s) | Next 5 (tokens/s) | Steps 1-5 total (s) |
| --- | ---: | ---: | ---: |
| Rust CPU, SIMD wide F64 | 24.14 | 0.214 | 23.36 |
| Rust CPU, previous SIMD F32 | 25.17 | 0.204 | 24.50 |
| Rust Vulkan output projection | 27.74 | 0.196 | 25.51 |
| llama.cpp CPU | 23.15 | 0.182 | 27.47 |

The 49 GiB checkpoint dominates these timings: every decode step streams
weights from the external SSD because they do not fit in 16 GiB of RAM. The
Rust CPU and llama.cpp numbers are therefore not a projection-throughput
comparison. Vulkan executes only the BF16 output projection (six submissions,
926 MB uploaded); the loop, attention, routing, and experts stay on the CPU.

To isolate the wide-accumulation kernel, the ignored unit benchmark
`ops::kernel::bf16::tests::wide_bf16_benchmark` compares the SIMD wide path
with the scalar `dot_wide` reference on one thread. Medians of five runs on
the same host:

| Shape (rows × width) | SIMD wide (ms) | Scalar wide (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 2304 × 2304 (8 iterations) | 7.37 | 8.01 | 1.07× |
| 2304 × 256 (64 iterations) | 5.03 | 7.17 | 1.44× |
| 512 × 512 (64 iterations) | 2.31 | 3.27 | 1.41× |

The 2304 × 2304 working set (10.6 MB of BF16 weights) is memory-bound, while
the smaller shapes show the SIMD gain. The SIMD kernels keep the scalar
reference's four independent F64 lanes and reduction order, and the unit test
`wide_bf16_simd_dispatch_matches_scalar_dot_wide` requires bitwise equality.
After the change, the BF16 six-step replay still passes 6/6 with maximum
relative L2 0.019670 and maximum KL 0.002479.

Run the kernel benchmark with:

```bash
cargo test --locked --profile release-fast --lib \
  ops::kernel::bf16::tests::wide_bf16_benchmark -- --exact --ignored --nocapture
```

## Outstanding evidence

- Reduce the remaining Q4_K replay error and repeat both backends at the original limits.
- Export an IQ4_NL GGUF and run the six-step reference-fed logit matrix: its 32-value blocks divide the 1,152-wide expert rows, so it is the cheapest of the pending formats and needs no Q8_0 fallback.
- Export a Q8_0 GGUF for the activation path on the 128 expert banks, and an F16 GGUF for the near-zero-noise row. The F32 export buys no new separation and stays conversion-only.
- Add real-weight JEV coverage for the Majorana chat template.
