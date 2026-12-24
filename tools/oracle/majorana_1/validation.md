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
| BF16 | passed | untested | untested | passed | six-step CPU logits, greedy IDs, tokenizer fixtures, and CPU CLI/HTTP/SSE |
| F32 | pending | pending | pending | pending | converter path present, real export not captured |
| F16 | pending | pending | pending | pending | converter path present, real export not captured |
| Q8_0 | pending | pending | pending | pending | converter path present, real export not captured |
| Q4_K mixed | passed | passed | passed | passed | 18.0 GiB export, Q8_0 fallback for 1,152-wide expert down rows |
| IQ4_NL | pending | pending | pending | pending | converter path present, real export not captured |

The existing Inkling 2 device path offloads the output projection. Attention,
short convolution, loop controllers, routing, and expert layers execute on the
CPU. Q4_K Auto and strict Vulkan passed the CLI, HTTP JSON, SSE, and overflow
checks with five and nine recorded output-projection submissions. Auto with a
missing ICD fell back to CPU and passed the same checks. BF16 was aligned on
CPU, while Q4_K was aligned on CPU and Vulkan against the pinned reference.
Strict Vulkan with the ICD hidden rejected startup with a nonzero exit.

## Acceptance gates

Discrete contracts require exact architecture metadata, tensor names, shapes,
storage types, tokenizer IDs, special tokens, and chat template. BF16 uses
relative L2 ≤ 0.025, KL ≤ 0.01, and greedy-token agreement. Q4_K implementation
alignment uses relative L2 ≤ 0.04, KL ≤ 0.01, and greedy-token agreement because
the quantized path is lossy. The converter reports quantization loss against
BF16 independently from implementation error against the pinned reference.

The BF16 six-step CPU replay passed with maximum relative L2 `0.02023`, maximum
KL `0.00214`, and six matching greedy IDs. Q4_K CPU and Vulkan both passed the
implementation comparison with maximum relative L2 `0.03646`, maximum KL
`0.00337`, and six matching greedy IDs. Q4_K versus BF16 on the same token
history had maximum relative L2 `0.07693`, maximum KL `0.01599`, and six
matching greedy IDs. Those latter values are quality-loss measurements, not
bitwise alignment requirements.

## Outstanding evidence

- Export and inspect F32, F16, Q8_0, and IQ4_NL GGUFs.
- Run the six-step reference-fed logit matrix for the remaining formats.
- Add real-weight JEV coverage for the Majorana chat template.
