# Kreflux-Reward-9B validation

Validated on 2026-12-25 UTC. Host: Apple M4, 16 GiB unified memory,
macOS 27.2.1 (26B131), 8 compute threads unless stated otherwise.

## Fixed inputs

| Item | Value |
| --- | --- |
| Model | `Kreflux-AI/Kreflux-Reward-9B` |
| ModelScope revision | `9ab32077a19a73b78cf999e66647c3032561b21e` |
| `model.safetensors` | 15,873,433,624 bytes; SHA-256 `70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897` |
| `config.json` | SHA-256 `f9906f80e5250f08c82d6914e10957eca9130ff9d0d062000d4161329a513a6a` |
| `tokenizer.json` | SHA-256 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` |
| `tokenizer_config.json` | SHA-256 `83febe739ecefd99f984f546dfdc10149cedf293b9ee0291b99894341188b613` |
| `chat_template.jinja` | SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |
| llama.cpp conversion reference | `b96806d96061049a5b574269b049bf6241d63d46` |
| Official oracle | `torch==2.10.0`, `transformers==5.3.0` |
| Oracle artifact | `/Volumes/ROG银-2T/llm_models/kreflux-oracle.json` |

The checkpoint has 427 BF16 tensors: 425 trunk tensors plus
`model.language_model.embed_tokens.weight` and `score.weight [1, 4096]`.
It has no `output.weight` LM head and no MTP tensors, despite
`mtp_num_hidden_layers=1` in the config. The GGUF converter writes
`qwen35.classifier.task=scalar_reward`,
`qwen35.classifier.prompt_format=kreflux_reward_v1`,
`qwen35.classifier.num_labels=1`, `qwen35.pooling_type=3`, and
`tokenizer.ggml.normalizer.nfc=true`.

## Final GGUF artifacts

All seven files were produced from the pinned safetensors by
`tools.converter.kreflux_reward.convert`. Quantized exports keep the scalar
head (`cls.output.weight`) at BF16 so the single-logit projection does not
inherit block-quantization error.

| Format | Bytes | SHA-256 |
| --- | ---: | --- |
| BF16 | 15,886,468,832 | `38dbc633e923e24c73afedfefc694cf48b8c21c6a4a0d2faf20f5067a30a43b6` |
| F16 | 15,886,468,832 | `86252735b53ee098ea52ae362bc0f4c9001f914f21742842e36555d5a9fdb2a4` |
| F32 | 31,757,723,360 | `8e749cac1e804bc5ff2a83616beb2c31fa6b7868bc89e18a0b4a0378cbb082b0` |
| Q8_0 | 8,446,822,208 | `de31acf8e7bd4076a8598640d47fb242eaa2914e64534ca4b441d121e9624a0d` |
| Q4_K | 4,479,010,624 | `3af286d62ddb23b27b6898b5351afc98f3608eefb8ee6e46da22acb4b3feaae1` |
| Q5_K | 5,470,963,520 | `de3f07346b5f68a1ae8ab8015cd628ef5a7545fec2bb374e25b2381f3911eaf7` |
| Q6_K | 6,524,913,472 | `33cb384fde5192b6ba5dcbae3ab612e88da6828b513722226279974b4b7e5659` |

## Acceptance contract

Rendered chat text and token IDs are exact discrete checks. Score checks use
the thresholds predeclared in `tests/kreflux_reward.rs`; the task is a scalar
reward logit, so no sigmoid or softmax is applied. The BF16/F16/F32 and
SIMD/GPU paths are not required to be bit-exact because they change
floating-point association and storage precision. Lossy block-quantized
formats are evaluated against the same BF16 Transformers oracle, separately
from implementation error.

| Format | max_abs limit | relative L2 limit | cosine minimum |
| --- | ---: | ---: | ---: |
| F32 / F16 / BF16 | 0.25 | 0.05 | 0.998 |
| Q8_0 | 1.00 | 0.25 | 0.95 |
| Q6_K | 0.75 | 0.15 | 0.98 |
| Q5_K | 1.50 | 0.30 | 0.92 |
| Q4_K | 4.00 | 0.50 | 0.85 |

The five fixed cases include the two answer pairs (Python `sorted` vs
in-place `sort`, Paris vs Lyon), an NFC/whitespace case, exact rendered chat
text, and exact token IDs. The oracle scores are:

| Case | Oracle score |
| --- | ---: |
| `python-sort` | +5.000000000 |
| `python-sort-wrong` | -12.312500000 |
| `capital-fact` | +8.000000000 |
| `capital-wrong` | -14.687500000 |
| `unicode-whitespace` | +5.343750000 |

Transformers 5.3.0 emitted its generic tokenizer regex warning while loading
the official checkpoint. The recorded token IDs were still compared exactly
against the Rust tokenizer, including the NFC/whitespace case, and matched.

## Numerical alignment

Run with the real GGUF and the official oracle:

```bash
RMI_KREFLUX_REWARD_GGUF=/path/to/Kreflux-Reward-9B-<format>.gguf \
RMI_KREFLUX_REWARD_ORACLE=/Volumes/ROG银-2T/llm_models/kreflux-oracle.json \
RMI_KREFLUX_REWARD_QUANT=<format> \
RMI_KREFLUX_REWARD_COMPUTE=<cpu|auto|vulkan> \
cargo test --locked --profile release-fast --features vulkan \
  --test kreflux_reward -- --nocapture --test-threads=1
```

| Format | Backend | max_abs | RMSE | relative L2 | cosine | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| BF16 | CPU | 0.100997 | 0.061183 | 0.006213 | 0.99998343 | pass |
| F16 | CPU | 0.093315 | 0.063382 | 0.006436 | 0.99998003 | pass |
| F32 | CPU | 0.095127 | 0.064683 | 0.006568 | 0.99997920 | pass |
| Q8_0 | CPU | 0.100938 | 0.070528 | 0.007162 | 0.99997604 | pass |
| Q8_0 | Vulkan | 0.100899 | 0.085695 | 0.008702 | 0.99996591 | pass |
| Q4_K | CPU | 0.913181 | 0.673247 | 0.068367 | 0.99877703 | pass |
| Q4_K | Vulkan | 1.036146 | 0.691869 | 0.070258 | 0.99832809 | pass |
| Q5_K | CPU | 0.429627 | 0.258719 | 0.026272 | 0.99969715 | pass |
| Q5_K | Vulkan | 0.451385 | 0.311758 | 0.031658 | 0.99955934 | pass |
| Q6_K | CPU | 0.299899 | 0.255759 | 0.025972 | 0.99966604 | pass |
| Q6_K | Vulkan | 0.385399 | 0.275172 | 0.027943 | 0.99960983 | pass |

Every completed run asserted exact rendered chat text and token IDs for all
five cases, preserved both correct-over-wrong orderings, and matched batched
versus individual session-reset scores within `1e-4`.

The shared classifier entry (`run_classify_qwen35_with_batch`, used by the
non-reward Qwen3.5 path) was checked against the reward entry on the real
Q6_K CPU weights: `shared classifier=+5.299899101`, `reward=+5.299899101`,
`diff=0.000000`.

## Entry and backend coverage

The following matrix records actual CLI and HTTP evidence. `cpu`, `auto`, and
strict `vulkan` are distinct compute policies. Auto is only called a device
path when `RMI_COMPUTE_TRACE=1` reports `backend=Vulkan`; a CPU fallback is
recorded as such. The entry tests are `tests/kreflux_reward_entries.rs`, run
with `RMI_KREFLUX_REWARD_COMPUTE=<policy>`:

```bash
RMI_KREFLUX_REWARD_GGUF=/path/to/Kreflux-Reward-9B-<format>.gguf \
RMI_KREFLUX_REWARD_COMPUTE=<cpu|auto|vulkan> \
cargo test --locked --profile release-fast --features vulkan \
  --test kreflux_reward_entries -- --nocapture --test-threads=1
```

| Format | Compute policy | CLI evidence | HTTP evidence | Actual backend / trace | Status |
| --- | --- | --- | --- | --- | --- |
| BF16 | CPU | `kreflux_reward_entries` 2/2 (CLI score + all rejection paths) | `/v1/rerank`, repeated resident request, invalid instruction/thinking rejected | `compute requested=Cpu scope=hybrid_decoder backend=Cpu` | verified |
| BF16 | Auto | 45 s upload timeout on this host | not run | — | not verified (16 GiB host) |
| BF16 | Vulkan | strict run did not return after several minutes on this host | not run | — | not verified (16 GiB host) |
| F16 | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| F16 | Auto | not run | not run | — | not verified (16 GiB host) |
| F16 | Vulkan | 45 s upload timeout on this host | not run | — | not verified (16 GiB host) |
| F32 | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| F32 | Auto | not run | not run | — | not verified (16 GiB host) |
| F32 | Vulkan | 45 s upload timeout on this host | not run | — | not verified (16 GiB host) |
| Q8_0 | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| Q8_0 | Auto | CLI trace `backend=Vulkan` | `bench_http.py` trace `backend=Vulkan`, resident | Vulkan; submissions 30→46, static uploads 428 unchanged | verified |
| Q8_0 | Vulkan | strict CLI score + `RMI_COMPUTE_TRACE=1` | `bench_http.py` strict, resident | `backend=Vulkan`; CLI submissions 30, static upload 7.36 GB | verified |
| Q4_K | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| Q4_K | Auto | CLI trace `backend=Vulkan` | `bench_http.py` trace `backend=Vulkan`, resident | Vulkan; submissions 30→46, static uploads 428 unchanged | verified |
| Q4_K | Vulkan | strict CLI score + `RMI_COMPUTE_TRACE=1` | `bench_http.py` strict, resident | `backend=Vulkan`; CLI submissions 30, static upload 3.90 GB | verified |
| Q5_K | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| Q5_K | Auto | CLI trace `backend=Vulkan` | `bench_http.py` trace `backend=Vulkan`, resident | Vulkan; submissions 30→46, static uploads 428 unchanged | verified |
| Q5_K | Vulkan | strict CLI score + `RMI_COMPUTE_TRACE=1` | `bench_http.py` strict, resident | `backend=Vulkan`; CLI submissions 30, static upload 4.76 GB | verified |
| Q6_K | CPU | `kreflux_reward_entries` 2/2 | same test | `backend=Cpu` | verified |
| Q6_K | Auto | CLI trace `backend=Vulkan` | `bench_http.py` trace `backend=Vulkan`, resident | Vulkan; submissions 30→46, static uploads 428 unchanged | verified |
| Q6_K | Vulkan | strict CLI score + `RMI_COMPUTE_TRACE=1` | `bench_http.py` strict, resident | `backend=Vulkan`; CLI submissions 30, static upload 5.68 GB | verified |

The CPU entry runs (`kreflux_reward_entries`, 2/2) took 568.12 s (BF16),
240.19 s (F16), 482.55 s (F32), 24.78 s (Q8_0), 23.01 s (Q4_K), 33.69 s
(Q5_K), and 36.14 s (Q6_K) on this host.

The real-entry test also verifies that Kreflux rejects
`--rerank-instruction`, `--thinking`, `--mmproj`, `--embedding`, JEV, and
explicit non-F32 `--kv-cache` rather than silently ignoring them. The server
rejects `--thinking`, `--embedding`, and `--kv-cache f16` at startup (exit 1).
The HTTP test verifies `instruction` and `thinking=true` return `400` with an
explanatory error.

On the 16 GiB host the full-precision GPU runs were not completed: BF16
strict Vulkan ran for several minutes without returning, F16/F32 strict
Vulkan and BF16 Auto hit a 45-second upload timeout, and F16/F32 Auto were not
run. The BF16/F16/F32 files are 15.9/15.9/31.8 GB before device allocation, so
these rows need a larger-memory host. They are not counted as verified GPU
paths.

## Performance

Same host, one fixed 46-token prompt/response, 8 threads, one document. The
official reference is BF16 Transformers on CPU. Quantized Rust timings are
shown separately because they are not the same weight precision as the
official BF16 reference. CPU and BF16 entries use 2 timed samples; the
quantized Auto/Vulkan entries are single samples and should be read with
noise in mind.

| Implementation | Weight storage | Compute | Samples | Median |
| --- | --- | --- | ---: | ---: |
| Transformers 5.3.0 | BF16 | CPU | 2 | 29,641.56 ms |
| Rust | BF16 | CPU | 2 | 64,479.81 ms |
| Rust | Q8_0 | CPU | 2 | 1,482.76 ms |
| Rust | Q4_K | CPU | 2 | 2,164.27 ms |
| Rust | Q5_K | CPU | 2 | 2,927.95 ms |
| Rust | Q6_K | CPU | 2 | 3,230.29 ms |
| Rust | Q8_0 | Vulkan | 1 | 4,905.98 ms |
| Rust | Q4_K | Vulkan | 1 | 63,520.72 ms |
| Rust | Q5_K | Vulkan | 1 | 2,126.66 ms |
| Rust | Q6_K | Vulkan | 1 | 2,937.25 ms |
| Rust | Q8_0 | Auto | 1 | 4,723.35 ms |
| Rust | Q4_K | Auto | 1 | 45,490.34 ms |
| Rust | Q5_K | Auto | 1 | 2,046.82 ms |
| Rust | Q6_K | Auto | 1 | 2,893.95 ms |

The Vulkan runs used a resident 4096-token session: startup includes the
one-time weight upload (Q8_0 about 27 s, Q4_K about 13 s, Q5_K about 4 s,
Q6_K about 12 s), and warm requests do not re-upload the trunk. On this
Apple M4 unified-memory host the Q4_K Vulkan kernel is about 29x slower than
Q4_K CPU, while Q8_0 Vulkan is about 3.3x slower than Q8_0 CPU; Q5_K and
Q6_K Vulkan are slightly faster than their CPU paths. The BF16 CPU
implementation is about 2.2x slower than the official BF16 Transformers
reference on this host. The raw measurements are in
[performance.json](performance.json).

## Shared code and residual limits

- `forward_classify` now requests hidden-state collection on the device;
  without it a Vulkan classifier read a stale host buffer. The CPU path and
  existing Qwen3/Jina rerank paths are unchanged.
- The reward model uses `Qwen35Session::new_for_features`, which skips the
  248,320-vocab LM-head projection on both CPU and Vulkan. Legacy classifier
  sessions keep producing and discarding those logits, so their behavior is
  unchanged.
- `quantize_gguf` gained an exclusive no-clobber publish fallback for volumes
  that do not support hard links (for example exFAT); its existing
  no-overwrite behavior is covered by the Python tests.
- No new binary target is added. `cargo metadata --locked --no-deps` retains
  the existing binary target set, and no external acceleration library is
  introduced.
- Residual limits: only F32 KV is supported; the default resident HTTP
  session is 4,096 tokens with left truncation, and `0` requests the full
  262,144-token context, which requires a large KV allocation not exercised on
  this 16 GiB host. BF16/F16/F32 GPU paths are unverified on 16 GiB hardware.
  Q4_K Vulkan is functional but much slower than CPU on this host. JEV,
  embedding, multimodal input, rerank instructions, and thinking mode are
  unsupported and rejected explicitly.
