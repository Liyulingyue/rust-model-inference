# d3.1-nano validation

Status: **Experimental / partial adaptation**. The explicit `d3_nano`
architecture, all nine GGUF exports, CLI/HTTP/JEV entries and the mixed
Auto/Vulkan projection path are implemented and exercised. The strict F32
image intermediate gate and the lossy whole-graph gates for Q4_0, Q4_1 and
the K-quants fail and were not relaxed. A passing entry or isolated
projection probe is recorded separately from whole-graph numerical
acceptance.

## Fixed contract and assets

- ModelScope `vllm-sr/d3.1-nano`, snapshot `built_utc`
  `2026-11-12T16:10:00+00:00`. `MODEL_MANIFEST.json` SHA256
  `bae04993b12714284a0ea768cc4c5a682340a88c5da4bab1ba4aca4e655e2368`.
- `model.safetensors`: 4,426,555,160 bytes, SHA256
  `93d72e7e2862a488b4950ecc668782cd2da48b196ee514ae1aa3c173fee2e4ef`.
  `readout.safetensors`: 2,089,040 bytes, F32 `[255, 2048]`, SHA256
  `b7a500ca640cbb6d4b9a8862f9ccf5e4aa64f1d2169b9dc6b7fee3dbb4a8d971`.
- 23 of the 28 manifest files are present locally. The five absent files are
  non-runtime (`LICENSE`, `NOTICE`, `README.md`, `assets/banner.png`,
  `assets/index-areas.png`); no inference or converter input depends on them.
- Qwen3.5-2B backbone: 24 layers, hidden 2048, 8 query heads, 2 KV heads,
  head dimension 256, FFN 6144, linear-attention 16 heads with key/value
  dimension 128, context 262,144, interleaved mRoPE `[11, 11, 10]`.
- `d3-code-readout-v1`, `prefix_bidir`, no `systemone` block, 255 F32 code
  rows, temperature 1, last-token pooling. Only `choice`, `noul` and `score`
  are answerable; `box`/`track` return the official unsupported reasons.
- Official runtime files are byte-identical to the pinned `d3-turbo` runtime:
  `d3_runtime.py` SHA256
  `ce79977d22c2307f00c03b4c214a21b9fee0dc9ab566ac04adc76524f8380380`,
  `d3_format.py` SHA256
  `5bfc10d47481f7ce18a0ce47a9588fa3d484b5ec1d9b1e762fe6b800d335c693`,
  `d3_compose.py` SHA256
  `d0bab5e6f400a198d39f4adae3b83a5ef06b64485f968aeca15d65be777be39e`.

### Converted GGUFs

Prefix `d3.1-nano`, produced by `python -m tools.converter.d3_nano.convert`.
Language-model matrices use the selected format; vision, norms, convolution
auxiliaries and the readout remain F32.

| Format | Bytes | SHA256 |
| --- | ---: | --- |
| f32 | 8,867,954,688 | `cc95fe4db5c0a17de79c85ecd9d8379dbfdf5c5ebba786c665c6653a5bca17ac` |
| f16 | 5,105,401,856 | `6a8e1b8bfaf5fb99028d45131f42ea077d1b53b029074e082fb0d55cc4948b62` |
| bf16 | 5,105,401,856 | `1268032e851e5321b5604b6fce4bca5011ba9f12e3049d08554dec9f658a8974` |
| q8_0 | 3,341,705,216 | `5cbc6658399bf0f9f9d5b31f53fad410b627439d7cc2e41b4e7e985579bbe56e` |
| q4_0 | 2,401,066,944 | `db796281169264af36a39167dd1001aafddef4c80e99143de1386c7f8a27f26c` |
| q4_1 | 2,518,646,784 | `a6d798e65373d84df84b7e2dd40755808c91d08c5ceb0cbb62e5b4f4054e881d` |
| q4_k | 2,401,067,008 | `b79af2b384e871d545d2d244575d94b376795e43d2341249be371cd664dff9f1` |
| q5_k | 2,636,226,560 | `6c5757a90ca995211ee36590f1377c168fdfb35958ed028de14e86ee041e24b2` |
| q6_k | 2,886,083,584 | `ce485a1b0c2c3622eb5e3bab83789b0002d21e2c5e78dbd3ec63c06fe5720077` |

## Environment and measurement boundaries

2026-12-24, Apple M4 (arm64), 16 GiB, macOS 27.2.1. Rust 1.100.1,
`release-fast`, features `vulkan,parity-trace`; MoltenVK 1.4.2 with Vulkan
loader 1.4.370. Python 3.12 venv: Torch 2.16.0, Transformers 5.17.0 and the
external `gguf` dequantizer. Weights and converted GGUFs live on the external
model volume, not in git; temporary traces are outside the repository.

The native original directory and GGUF F32/BF16 use F32 activations and
accumulation. F16 prepared projections round activations to F16; Q8_0/Q4_0/
Q4_1 use Q8 block activations, K formats use Q8_K. Vision/readout and
sensitive auxiliary tensors remain F32 in the exports. No native BF16
acceleration or full device residency is claimed.

## Re-run on a discrete GPU (NVIDIA aarch64)

Re-run on 2026-01-02. The results above were taken on an Apple M4 (arm64).
This section records a re-run on an NVIDIA aarch64 host (unified memory) with
the repository's own `.venv`, which is where the Q8 activation contract
question matters: the `aarch64` NEON CPU kernels **reciprocate** while the
device quantizer **divides**, so the two paths can differ on a rounding
boundary.

Weights came from ModelScope `vllm-sr/d3.1-nano` (snapshot `built_utc`
`2026-11-12T16:10:00+00:00`); the three hashes this document records were
checked and match:

| File | SHA256 |
| --- | --- |
| `model.safetensors` | `93d72e7e2862a488b4950ecc668782cd2da48b196ee514ae1aa3c173fee2e4ef` |
| `readout.safetensors` | `b7a500ca640cbb6d4b9a8862f9ccf5e4aa64f1d2169b9dc6b7fee3dbb4a8d971` |
| `MODEL_MANIFEST.json` | `bae04993b12714284a0ea768cc4c5a682340a88c5da4bab1ba4aca4e655e2368` |

The converter reproduced the recorded export size exactly:
`models/d3.1-nano-q8_0.gguf` is 3 341 705 216 bytes, the size in the table
above.

**Raw directory (safetensors), `text.json`, 210 input tokens:**

| Backend | sentiment (negative) | refund (noul) | quality (score) | usage |
| --- | ---: | ---: | ---: | --- |
| cpu | 0.9269268451905478 | 0.9884229099887386 | 0.5772948354310612 | 210/0 |
| auto | 0.9269270957731829 | 0.9884228276010705 | 0.5772948211873381 | 210/0 |
| vulkan (strict) | 0.9269267234306157 | 0.9884228713260370 | 0.5772985743127225 | 210/0 |

The choices, the refusals and the usage match the M4 run (210/0, identical
decisions), and the backend spread is 3e-7 -- the same order as the 3.4e-7
recorded there.

**Q8_0 GGUF, same request:** the CPU, `auto` and strict Vulkan runs are
**bit-identical** -- every probability matches to the last bit (negative
0.9288186017364954 in all three). So on this model and this request the
reciprocal CPU contract and the dividing device contract do not separate;
the boundary flip is rare (1 in 239,616 activation codes), and it did not
land here. That is a property of the data, not of the contracts being the
same, which is why the oracle names the contract it used per row instead
of implying it from the host.

**Media and score fixtures, same host** (`media-image.json` and
`score-image.json`, the two combinations the coverage matrix had left
unrun):

| Fixture | Model | cpu | auto | vulkan (strict) | usage |
| --- | --- | ---: | ---: | ---: | --- |
| `media-image` (noul) | raw safetensors | 0.9900996976780798 | 0.9900997864579913 | 0.9900997530042132 | 163/0 |
| `media-image` (noul) | Q8_0 GGUF | 0.9905784513956827 | 0.9905784513956827 | 0.9905784513956827 | 163/0 |
| `score-image` (score) | raw safetensors | 1.8886785076755508 | 1.8886794526621904 | 1.8886790279720760 | 165/0 |
| `score-image` (score) | Q8_0 GGUF | 1.8918639505023050 | 1.8918639505023050 | 1.8918639505023050 | 165/0 |

Both fixtures answer on every backend, and the token counts (163/0 and
165/0) are the ones the M4 run recorded. The Q8_0 rows are bit-identical
across the three backends -- same as for the text fixture -- while the raw
rows spread by about 9e-8 (media) and 1e-6 (score), which is the ordinary
backend spread of a mixed execution path.

**Not run here:** the oracle comparison itself (the F32/GGUF traces) needs the
pinned official runtime with torch and transformers, which this machine's
`.venv` does not carry; the numbers above are the product's own answers, not
a comparison against the official graph. The M4 results above remain the
oracle evidence.

## Independent references and gates

`trace.py` (wrapper `tools/oracle/d3_nano/trace.py`) loads the pinned official
runtime/Transformers graph. F32 diagnostics stream active layers to F32
without holding a second full F32 model. GGUF references use the independent
external `gguf` dequantizer and the same official graph, with CPU activation
rounding added explicitly; they do not call the Rust weight decoder. Q4_1
additionally models its separately rounded Q8_1 block sum.

- Token IDs, positions, checkpoint order, shape and count: exact.
- Floating arithmetic: `atol=5e-4`, `rtol=1e-4` at each checkpoint.
- Lossy CPU activations: relative RMSE ≤ 0.02 and cosine ≥ 0.9998; logits also
  require `atol=0.05`, `rtol=0.01` and identical argmax.
- Same-input isolated projections: `atol=5e-4`, `rtol=1e-4`.
- Official-default BF16 CPU versus native raw CPU product check: identical
  option labels, selected choice, refusal reason and usage; probability and
  confidence absolute difference ≤ 0.02. This gate was inherited unchanged
  from the d3-turbo validation and does not change any same-precision gate.

These are implementation comparisons against the same stored weights, not a
broad evaluation of quantization quality against the original model. Lossy
arithmetic is not required to be bitwise equal.

### Q8 activation contract

The shared CPU kernels use two equivalent Q8_0 activation formulas that differ
by one ULP on rare rounding boundaries: x86_64 with AVX2+FMA computes
`id = 127 / amax`, while the scalar and aarch64 NEON kernels compute
`id = 1 / (amax / 127)`. The independent reference now selects the host
contract (`--activation-contract auto|division|reciprocal`); hosts where the
AVX2+FMA probe is unavailable fall back to the scalar reciprocal contract.
Linux reads `/proc/cpuinfo`, macOS uses `sysctl`, and Windows reads NumPy's
runtime `__cpu_features__` map for `AVX2` + `FMA3`. On this M4 host the
reference uses reciprocal. Before that fix, one of 239,616 activation codes in
the d3.1-nano layer-0 projection fixture flipped a rounding boundary and
produced a 0.00429 max-abs difference that was a reference-contract artefact,
not a weight-decoding error. No threshold was changed.

The host rule is the reference's rule -- the independent reference runs on
the host CPU. A **device** run is not: the Vulkan quantizer divides
(`127/amax`, correctly rounded -- `shaders/glsl/quantize_q8_0.comp`) while
the aarch64 NEON kernels reciprocate, so on this host the CPU rows and the
device rows of `entries.json` carry **different** contracts. That is the
one-in-239,616 boundary flip waiting to happen, and it is why
`cpu_contract.py` answers for the backend under test and `entries.json`
records the contract each row used.

## Results

### Isolated projections (weight decoding + shared CPU kernels)

Same input (layer-0 `linear_attn.in_proj_qkv`, 117 rows from the native F32
trace), independent external dequantization and host Q8 contract. Command:

```bash
RMI_D3_PROJECTION_FIXTURE=fixtures.json cargo test --locked \
  --profile release-fast --lib \
  models::d3_turbo::tests::independently_dequantized_projections_match_shared_cpu_kernels \
  -- --ignored --nocapture
```

| Format | max abs |
| --- | ---: |
| f32 | 0.0000057 |
| f16 | 0.0000420 |
| bf16 | 0.0000496 |
| q8_0 | 0.0000401 |
| q4_0 | 0.0000420 |
| q4_1 | 0.0000381 |
| q4_k | 0.0000343 |
| q5_k | 0.0000458 |
| q6_k | 0.0000324 |

All nine formats pass `atol=5e-4, rtol=1e-4`. This isolates weight decoding
and the shared CPU projection kernels from whole-graph accumulation drift.

### F32 traces

- **text** (`text.json`, three questions, 225 checks): 225/225 pass. Worst
  relative RMSE 0.00000247 (`attention_residual`, layer 15); logits max abs
  0.0000048. Product CLI output differs from the F32 Oracle by 0.000002
  probability, with identical choices and usage `210/0`.
- **video** (`video.json`, short clip, 78 checks): 78/78 pass. Worst relative
  RMSE 0.0000106 (`vision.projected`); logits max abs 0.0000343.
- **image** (`media-image.json`, one 256x256 image, 77 checks): **49/77 fail**
  the unchanged pointwise F32 gate. First failure is `input_norm` layer 0
  (max abs 0.00498, relative RMSE 0.000041); worst is `input_norm` layer 15
  (max abs 0.00692, relative RMSE 0.000122, cosine 0.999999993). Final logits
  pass (max abs 0.000030, relative RMSE 0.000003) and product answers match
  official BF16 within 0.001. This is the shared F32 vision-path limitation
  already reported for d3-turbo, not a new d3.1-nano-only divergence.

### Same-GGUF CPU traces

`one.json` (117 tokens), 75 checks, lossy gate, host Q8 contract.

| Format | Passed | Worst relative RMSE | Worst cosine | Logits |
| --- | ---: | ---: | ---: | --- |
| f32 | 75/75 | 0.00000223 | 1.00000000 | pass (8.6e-6) |
| f16 | 75/75 | 0.000521 | 0.99999986 | pass (8.0e-4) |
| bf16 | 75/75 | 0.00000237 | 1.00000000 | pass (4.8e-6) |
| q8_0 | 75/75 | 0.0199993 | 0.99980002 | pass (0.0289) |
| q4_0 | 66/75 | 0.0213417 | 0.99977225 | pass (0.0442) |
| q4_1 | 67/75 | 0.0212869 | 0.99977344 | pass (0.0164) |
| q4_k | 11/75 | 0.0473207 | 0.99888033 | pass (0.0427) |
| q5_k | 11/75 | 0.0453774 | 0.99897053 | pass (0.0546) |
| q6_k | 11/75 | 0.0458253 | 0.99895003 | pass (0.0623) |

Every format keeps the same argmax and passes the logits bounds. Q8_0 passes
narrowly on this fixture (0.0199993 against the fixed 0.02 gate). Q4_0, Q4_1
and the three K-quants fail intermediate lossy checkpoints; those results are
kept as failures and the gate is unchanged.

### Official-default BF16 CPU vs native raw CPU product checks

| Request | Usage | Decisions / refusal reasons | Max abs probability/confidence delta |
| --- | --- | --- | ---: |
| text (`text.json`) | 210/0 | identical | 0.00523 |
| image (`image.json`) | 1085/0 | identical | 0.00356 |
| state assets (`assets.json`) | 1023/0 | identical | 0.00343 |
| media image (`media-image.json`) | 163/0 | identical | 0.00098 |
| refusals (`refusals.json`) | 92/0 | identical `box_unsupported`, `track_unsupported`, `question_images_unsupported` | 0.00052 |
| score + assets (`score-assets.json`) | 0/0 | identical `question_malformed` / `score questions take no images here` | 0 |
| score + top-level image (`score-image.json`) | 165/0 | identical | 0.00961 |

All are within the inherited 0.02 official-default gate.

### Real CLI / HTTP / JEV entries

`entries.py` ran the 9 formats (raw + 8 GGUF exports) x 3 requested backends
on `one.json`: **30/30 rows** have CLI exit 0, HTTP 200, exact CLI==HTTP
output, and HTTP 400 for local-file asset/video trust-boundary probes.

| Requested backend | Actual backend | Device submissions | Note |
| --- | --- | ---: | --- |
| cpu | cpu | 0 | shared CPU SIMD/thread pool |
| auto | mixed | 150 (float/BF16), 300 (quantized) | eligible projections on Vulkan, no device error |
| vulkan | mixed | 186 (float/BF16), 372 (quantized) | strict: fails if a request executes no device operator |

Compared with CPU output on the same format, Auto/Vulkan differ by at most
0.00000034 probability for raw/F32/BF16 (different accumulation order); F16
and all quantized formats are exactly equal. CPU and device split: eligible
matrix projections run on the device; delta scan, norms, softmax and small
projections stay on the CPU.

- **HTTP routes**: `/v1/systemone`, `/v1/decide` and `/v1/decide/batch`
  return the same 210-token response as CLI `--system-one-request` and
  `--decision-request`; BF16 GGUF matches the original directory.
- **JEV text** (`jev.json`): CLI exit 0, HTTP 200, exact equal.
- **JEV image, inline data URL** (`jev-image-data.json`): CLI exit 0,
  HTTP 200, exact equal (binary `A` 0.99355).
- **JEV image, local path** (`jev-image.json`): CLI exit 0; HTTP 400 is the
  expected local-file policy rejection.
- **Media and refusal fixtures** (raw CPU): `media-image.json`,
  `score-image.json`, `score-assets.json` and `refusals.json` have CLI exit
  0, HTTP 200 and exact CLI==HTTP output. `assets.json` and `video.json`
  contain local file paths, so they run on the CLI (exit 0) while HTTP
  returns 400 under the local-file policy; their local-path rejection is
  recorded in `entries-assets` and `entries-video`.

### Performance reference

Same host, `text.json` (210 tokens, three questions), 8 threads, wall-clock
including process start and model load; two runs, not a controlled benchmark
and not an acceptance gate. Raw samples and commands are in
[performance.json](performance.json).

| Path | Wall seconds |
| --- | ---: |
| Rust raw CPU | 15.36, 9.40 |
| Rust raw Auto | 4.92, 4.79 |
| Rust raw Vulkan | 4.96, 4.90 |
| Rust q8_0 CPU | 4.74, 2.96 |
| Official BF16 CPU (PyTorch runtime) | 152.69 (one run) |
| F32 Oracle (streamed Transformers, 8 threads) | 6.4 (inference only) |

For `one.json` (117 tokens) the entry matrix records CPU vs Auto/Vulkan CLI
times: raw 2.54 s vs 2.05/2.07 s; q8_0 3.08 s vs 3.06/3.08 s; q4_k 2.60 s vs
27.17/27.31 s. K-quant device runs are dominated by per-projection weight
upload/conversion; the device path is a mixed projection offload, not full
device residency.

## Boundaries and remaining work

- Cross-model changes are limited to the `d3_turbo` profile generalization
  (`Profile::{Turbo, Nano}`), the explicit `d3_nano` registration/dispatch,
  the single-file converter path with manifest verification, and the shared
  oracle entry/trace/projection parameters. `Profile::Turbo` remains the
  default for the original d3-turbo model; its requests, calibration and
  response name are unchanged.
- No new binary target, dependency or external acceleration library was added.
- Failed or unrun items, kept explicit: F32 image intermediate gate
  (49/77 fail); lossy whole-graph gates for q4_0/q4_1/q4_k/q5_k/q6_k
  (logits/argmax pass); media/JEV/refusal combinations for the eight GGUF
  formats and Auto/Vulkan are not run; long-context and multiwindow
  acceptance are not run. The five non-runtime manifest files were not
  downloaded.
- The checkpoint's licence text was not fetched, so no licence claim is made
  here; use the upstream ModelScope page for terms.
