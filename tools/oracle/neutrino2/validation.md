# Neutrino-2 validation

Status on 2026-12-28: **Experimental（部分适配）**. The converter, loader,
tokenizer/template behavior, CLI/HTTP/SSE, tools and JEV are implemented on
the existing Inkling 2 (`inkling2_loop`) path; F16, Q8_0 and Q4_K real weights
were aligned against the official engine, and Q8_0/Q4_K were exercised through
CPU, Auto and strict Vulkan on this host. F32/BF16, F16 tools/JEV and long
contexts were not run; see [Known gaps](#known-gaps).

## Pinned inputs

ModelScope revision `86a875cbd340c91098e2fe1875b0719be78b7fbc`, file sizes and
SHA-256 hashes are in [README.md](README.md). The official reference is
`fermion-research==0.3.44` (`NeutrinoTokenizer` +
`ColliderNativeEngine`, Metal 4, fp16 KV) together with `marfrit/arcint`
`af83421583e4480266a9c2d2c97312ffbca792a5` for the FV51 container format.
The pinned `chat_template.jinja` (9,861 bytes, SHA-256 `49a49856…`) is
embedded byte for byte in every GGUF and mirrored in
`tests/fixtures/neutrino2/chat_template.jinja`.

## Host

* Apple M4 (10 cores), 16 GiB RAM, macOS 27.2.1, MoltenVK 1.4.2.
* `release-fast` binaries with `vulkan,parity-trace`; 8 inference threads.
* Model files live on an external volume. Q8_0 (27.8 GB) and F16 (52.2 GB)
  exceed the host's RAM, so CPU timings include mmap page faults from disk.

## Tokenizer and template

The tokenizer matches the official `fermion` tokenizer exactly:

* `The capital of France is` → `[371, 151451, 149879, 151194, 149884]`
* `  中文 Ελληνικά can't e\u0301 12345 <|message_model|><|content_text|>` →
  `[220, 220, 114903, 151001, 110549, 5367, 82530, 149951, 6, 83, 174962,
  220, 70904, 68358, 220, 200001, 200004]`

`tests/neutrino2_contract.rs` covers plain, effort, developer, tool-call,
reasoning-content and mixed-part template fixtures; the ignored tokenizer test
was run against the Q8_0 GGUF (`RMI_NEUTRINO_GGUF=…`). The runtime mirrors the
official first-system-turn identity normalization and keeps each template's
default effort (`0.45` for Neutrino, `0.9` for Inkling). Thinking disabled with
tools drops the trailing `<|content_text|>` opener, as the official tokenizer
does. `src/models/inkling2/runtime.rs` `prompt_tests` cover both templates.

## Numerical alignment

Fixed prompt `The capital of France is` (5 tokens), greedy decoding, F16 KV,
8 threads. The official engine's greedy IDs are
`[152717, 13, 68014, 371, 151451, 149879]` (` Paris`, `.`, `\n\n`, `The`,
` capital`, ` of`). Rust is fed the reference token at every step so all six
200,058-wide logit vectors compare on the same context.

Thresholds were fixed before the Rust runs in `compare.py` and calibrated from
the official engine's own Metal 4 vs Metal 3.2 variability (6 steps, same
prompt: 4.699% relative L2, 0.002011 KL, 0.998990 cosine, 1.3739 max abs,
identical greedy IDs). Cross-framework and lossy paths are accepted by
tolerance plus greedy agreement, never by bitwise equality.

| GGUF | Bytes | SHA-256 | Greedy | Max rel. L2 (gate) | Max KL (gate) | Min cosine (gate) | Max abs | Result |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| F16 | 52,215,011,168 | `f9b7dbec…55c6df5` | 6/6 | 3.894% (6%) | 0.001935 (0.01) | 0.999295 (0.998) | 1.151 | pass |
| Q8_0 | 27,803,209,568 | `a7239f53…f5911817` | 6/6 | 3.617% (10%) | 0.002176 (0.025) | 0.999349 (0.995) | 1.186 | pass |
| Q4_K | 18,863,984,480 | `fce7c06e…cd4394` | 6/6 | 8.651% (20%) | 0.015671 (0.06) | 0.997007 (0.980) | 2.329 | pass |

`verify.py` passed for Q8_0 and Q4_K (62 metadata keys, 704-tensor directory,
tokenizer, template, SHA-256). The F16 file was produced before the
`general.size_label` fix: re-reading it shows 62/62 metadata keys present with
exactly one value difference (`general.size_label = "128x1.8B"` instead of
`"26.4B"`), and its 704 tensor entries equal `expected_tensors("f16")`.

## Coverage matrix

| Capability | Format | Compute / KV | Requested backend | CLI | HTTP | Observed backend / evidence | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Text, 6-step logits oracle | F16 | F32 compute / F16 KV | CPU | `real_weight_oracle` test | — | CPU; table above; `F16` steps 25.556/3.976/5.904/3.047/3.822/5.054 s | implemented / pass |
| Text, 6-step logits oracle | Q8_0 | F32 compute / F16 KV | CPU | `real_weight_oracle` test | — | CPU; table above; steps 11.931/1.112/1.914/1.529/1.410/1.518 s | implemented / pass |
| Text, 6-step logits oracle | Q4_K | F32 compute / F16 KV | CPU | `real_weight_oracle` test | — | CPU; table above; steps 6.656/0.500/0.752/0.522/0.443/0.396 s | implemented / pass |
| Text generation + overflow | F16 | F32 KV | CPU | `check_interfaces.py … cpu`: `Blue.` | `/v1/chat/completions` JSON+SSE `Blue.`; overflow 400 | CPU (`scope=inkling2.output backend=Cpu`) | implemented / pass |
| Text generation + overflow | F16 | F32 KV | Auto | `check_interfaces.py … auto`: `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 9 server submissions) | implemented / pass |
| Text generation + overflow | F16 | F32 KV | Vulkan | `check_interfaces.py … vulkan`: `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 9 server submissions) | implemented / pass |
| Text generation + overflow | Q8_0 | F32 KV | CPU | `Blue.` | JSON+SSE `Blue.`; 400 | CPU | implemented / pass |
| Text generation + overflow | Q8_0 | F32 KV | Auto | `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 200 server submissions) | implemented / pass |
| Text generation + overflow | Q8_0 | F32 KV | Vulkan | `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 200 server submissions) | implemented / pass |
| Text generation + overflow | Q4_K | F32 KV | CPU | `Blue.` | JSON+SSE `Blue.`; 400 | CPU | implemented / pass |
| Text generation + overflow | Q4_K | F32 KV | Auto | `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 196 server submissions) | implemented / pass |
| Text generation + overflow | Q4_K | F32 KV | Vulkan | `Blue.` | JSON+SSE `Blue.`; 400 | Vulkan (5 CLI / 196 server submissions) | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q8_0 | F32 KV | CPU | — | `get_weather {"city":"Beijing"}` in JSON and SSE; answer `Beijing is sunny with a temperature of 25°C.` | CPU | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q8_0 | F32 KV | Auto | — | same call and answer | Vulkan | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q8_0 | F32 KV | Vulkan | — | same call and answer | Vulkan | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q4_K | F32 KV | CPU | — | same call; answer `Beijing is sunny, 25°C.` | CPU | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q4_K | F32 KV | Auto | — | same call and answer | Vulkan | implemented / pass |
| Tools (JSON + SSE + follow-up) | Q4_K | F32 KV | Vulkan | — | same call and answer | Vulkan | implemented / pass |
| Tools | F16 | F32 KV | CPU/Auto/Vulkan | — | not run | — | implemented / not run |
| JEV single + grouped | Q8_0 | F32 KV | CPU | CLI JSON | `/v1/jev/score`, `/v1/jev/grouped` | CLI == HTTP within 1e-6; choice `A` (Blue); 158.1 s / 251.1 s | implemented / pass |
| JEV single + grouped | Q8_0 | F32 KV | Auto/Vulkan | — | not run | — | implemented / not run |
| JEV single + grouped | Q4_K, F16 | F32 KV | CPU/Auto/Vulkan | — | not run | — | implemented / not run |
| F32, BF16 export | F32 / BF16 | — | — | `convert.py --format f32/bf16` | — | unit tests only | implemented / not run |
| Long context (131,072) | all | — | — | — | — | — | not run |
| Draft head (`Neutrino-2-Draft`) | — | — | — | — | — | — | not implemented (out of scope) |

The transport harness is `tools/oracle/neutrino2/check_interfaces.py`. Each
run checks CLI `--prompt "Say blue." --no-thinking --temp 0 --max-tokens 8`,
the same request over JSON HTTP and SSE, HTTP 400 for a 1,024-token request
with `--max-context 512`, and (with `--tools`) a `tool_choice: "required"`
`get_weather` request in JSON and SSE followed by a tool-result turn. Raw
`RMI_COMPUTE_TRACE=1` logs show `scope=inkling2.output backend=…` and, for
Vulkan, cumulative device submissions. Strict Vulkan runs use the same
partial-path notice as Inkling 2: only the LM head runs on the device.

Auto fallback with the Vulkan ICD hidden and strict Vulkan rejection of a
missing driver were not re-run for Neutrino-2; they share the Inkling 2
`OutputProjection` gate, which is covered by the existing Inkling tests.

## Performance

Same host, same prompt (`The capital of France is`, 5 tokens, 6 greedy
steps), F16 KV, 8 threads. Step 0 includes prompt prefill. Numbers are in
[performance.json](performance.json).

| Path | Prefill (s) | Decode per token (s) |
| --- | ---: | ---: |
| Official `fermion-research` Metal 4 (fp16 KV) | 6.77 | 0.026–0.029 |
| Rust CPU F16 | 25.56 | 3.05–5.90 |
| Rust CPU Q8_0 | 11.93 | 1.11–1.91 |
| Rust CPU Q4_K | 6.66 | 0.40–0.75 |

On this 16 GiB host the 18.9–52.2 GB weights are mmap'd from an external SSD,
so Rust CPU decode is dominated by page faults and is far slower than the
official Metal engine. Vulkan only accelerates the 201,024 × 2,304 output
projection; loop, attention, short convolutions and expert layers stay on the
CPU. Short `Say blue.` CLI wall times (37-token prompt, 3 completion tokens,
including model load) were 148.0 / 160.3 / 155.3 s for F16 CPU / Auto /
Vulkan, 61.7 / 59.0 / 54.6 s for Q8_0 CPU / Auto / Vulkan (CPU ran during
the Q4_K conversion), and 20.6 / 22.7 / 22.0 s for Q4_K CPU / Auto / Vulkan.

## Known gaps

* **F32/BF16 not run.** F32 needs 104.28 GB of tensor data (more than the free
  space on the 16 GiB validation host) and BF16 needs 52.20 GB, like F16.
  Both exports are implemented in `convert.py` and covered by unit tests.
* **F16 tools/JEV not run.** The 52 GB F16 weights make a single tools request
  take roughly 20 minutes on this host. The arch-level prompt, parser and JEV
  code is shared and was verified on Q8_0 (CPU/Auto/Vulkan) and Q4_K
  (CPU/Auto/Vulkan).
* **Long context and Draft head.** 131,072-token context was not exercised;
  the separate `Neutrino-2-Draft` speculative head is not adapted.
* **Vulkan coverage.** Only the LM head runs on the device; there is no device
  path for the loop, attention, short convolution or expert layers yet.
* **`tool_choice: "required"`.** The runtime enforces it and returns
  `Required tool choice produced no tool call` (HTTP 500) when the model
  answers in prose; the official server treats `required` as best effort and
  returns prose with `finish_reason: "stop"`. With thinking disabled the model
  still emits a short reasoning segment (about 100 tokens on the fixture
  above) before the tool call, so give `max_tokens` enough headroom.
* **EOS.** `config.json` sets EOS 200006 (`<|content_model_end_sampling|>`).
  The official Python tokenizer also lists 200011, which is
  `<|unused_200011|>` in this revision's `tokenizer.json`; the GGUF stores
  200006 and the runtime also stops on `<|endoftext|>`.
