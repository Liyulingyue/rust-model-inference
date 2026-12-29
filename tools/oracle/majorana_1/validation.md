# Majorana 1 validation

Status is **Experimental**. BF16 has real-weight CPU evidence. Q4_K mixed has
real-weight CPU, HTTP, SSE, Auto, and strict Vulkan evidence. F32, F16, Q8_0,
and IQ4_NL remain conversion-only rows until they receive the same matrix.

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
| BF16 | passed | untested | untested | 5/6 CPU | six-step CPU logits, greedy IDs, tokenizer fixtures, and CPU CLI/HTTP/SSE |
| F32 | pending | pending | pending | pending | converter path present, real export not captured |
| F16 | pending | pending | pending | pending | converter path present, real export not captured |
| Q8_0 | pending | pending | pending | pending | converter path present, real export not captured |
| Q4_K mixed | passed | passed | passed | 3/6 each CPU and Vulkan | 17.6 GiB export, Q8_0 fallback for 1,152-wide expert down rows |
| IQ4_NL | pending | pending | pending | pending | converter path present, real export not captured |

The existing Inkling 2 device path offloads the output projection. Attention,
short convolution, loop controllers, routing, and expert layers execute on the
CPU. Q4_K Auto and strict Vulkan passed the CLI, HTTP JSON, SSE, and overflow
checks with five and nine recorded output-projection submissions. Auto with a
missing ICD fell back to CPU and passed the same checks. We compared BF16 on
CPU and Q4_K on CPU and Vulkan against the pinned reference.
Strict Vulkan with the ICD hidden rejected startup with a nonzero exit.

## Six-step replay

The shared Inkling 2 comparator checks greedy IDs exactly and uses relative L2
≤ 0.02 and KL ≤ 0.01 for floating-point logits. Each implementation consumed
the same reference tokens. Each row compares Rust with llama.cpp on the same
GGUF across all 200,058 active logits per step.

| Weights and device | Greedy matches | Within both tolerances | Max relative L2 | Max KL |
| --- | --- | --- | --- | --- |
| BF16 CPU | 6/6 | 5/6 | 0.02023 | 0.00214 |
| Q4_K mixed CPU | 6/6 | 3/6 | 0.03646 | 0.00337 |
| Q4_K mixed Vulkan | 6/6 | 3/6 | 0.03646 | 0.00337 |

The earlier report raised the L2 limits to 0.025 and 0.04 after observing the
results. The table uses the original comparator defaults. BF16 exceeded the
L2 limit at step 1 and Q4_K at steps 0, 4 and 5 (zero-based). The cause of
the implementation differences remains open.

Quantization loss was measured by replaying the BF16 history in llama.cpp
with Q4_K. The maximum relative L2 was 0.07693 and maximum KL was 0.01599.
All six greedy IDs agreed.

## Short decode benchmark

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

## Outstanding evidence

- Investigate the relative L2 outliers above and rerun the original gates.

- Export and inspect F32, F16, Q8_0, and IQ4_NL GGUFs.
- Run the six-step reference-fed logit matrix for the remaining formats.
- Add real-weight JEV coverage for the Majorana chat template.
