# Neutrino-2

[Fermion Research Neutrino-2](https://modelscope.cn/models/FermionResearch/Neutrino-2)
is a 26.4B text-only model built on Thinking Machines Inkling-2-Mini. It ships
as a compressed `FV51MAC1` container (`neutrino-2-mac.weights`, 4,841,920,896
bytes) rather than GGUF. The converter in `tools/converter/neutrino2/` decodes
that container into a standard `inkling2_loop` GGUF that the existing Inkling 2
loader, CLI, server and JEV paths can run.

## Pinned inputs

ModelScope revision `86a875cbd340c91098e2fe1875b0719be78b7fbc`:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `neutrino-2-mac.weights` | 4,841,920,896 | `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2` |
| `tokenizer.json` | 26,178,678 | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| `chat_template.jinja` | 9,861 | `49a498565f6e2b8c8a168380b581dbbc65aac52d18413abaa33942b887374dc6` |

The repository `README.md` and `WEIGHTS_MANIFEST.json` in that revision still
quote the previous 9,552-byte template (`e0246c3b…`). The pinned files above
are the ones that revision actually serves and that the converter embeds;
`tests/fixtures/neutrino2/chat_template.jinja` is byte-identical to it.

The weights are licensed under the Fermion Community License 1.1. Free use is
limited to individuals for non-commercial purposes, research and education, and
organisations below the revenue/funding thresholds in the license; other
commercial use needs a license from Fermion. The GGUF metadata carries the
license name and link. `Neutrino-2-Draft` (the separate 131 MB speculative
head) is not part of this adaptation.

## Model contract

The container header (`format: fermion_v51_mac_v1`) pins:

* `inkling2_loop` text architecture, 24 physical layers, loop core layers
  `[6, 18)` run three times (48 visits), loop gate rank 64, no variable loop.
* Width 2,304; 24 attention heads, 8 KV heads, head dimension 128; sliding
  window 1,024 on every layer except 5, 11, 17 and 23; relative attention
  length 16 with extent 1,024; short-convolution kernel 4.
* 128 routed experts with 8 selected per token, no shared expert, expert
  intermediate width 1,152; SITU activation softcaps 4.0/25.0, route scale 8.0.
* 200,058 active vocabulary rows padded to 201,024; context length 131,072
  (the header's `model_max_length` is 1,048,576, while the published
  `config.json` and model card pin 131,072).
* RMSNorm epsilon `1e-6`, QK clip threshold 22.627416997969522, relative clip
  8.0, log-scaling floor 8,192 and alpha 0.1, final logit softcap 30.0.

The FV51 payload is not a plain quantized matrix format. Embeddings and the LM
head are split into four tiers (4-bit NF4, 3-bit NF3, a rate-7/rate-8 trellis
and an F32 tail); attention projections use 4-bit or 5-bit NF4/NF5 blocks with
an inverse R51 rotation and optional low-rank correction; experts are trellis
coded with rates 4–8 and an inverse R51 rotation. `tools/converter/neutrino2/fv51.py`
implements those decoders from the reference specification and ships unit
tests for the trellis, rotation and tiling math. The converted GGUF has 704
tensors whose names, shapes and byte sizes are pinned by
`tools/converter/neutrino2/verify.py`.

The tokenizer is the published 200,058-token BPE (`tokenizer.ggml.pre =
inkling2`). Two fixed fixtures agree with the official `fermion` tokenizer:

* `The capital of France is` → `[371, 151451, 149879, 151194, 149884]`
* `  中文 Ελληνικά can't e\u0301 12345 <|message_model|><|content_text|>` →
  `[220, 220, 114903, 151001, 110549, 5367, 82530, 149951, 6, 83, 174962, 220, 70904, 68358, 220, 200001, 200004]`

`config.json` sets EOS to 200006 (`<|content_model_end_sampling|>`). The
official Python tokenizer also lists 200011, which in this revision's
`tokenizer.json` is `<|unused_200011|>`; the GGUF stores the configured EOS
200006 and the runtime also stops on `<|endoftext|>`.

## Reference implementation

The FV51 decoder, tensor layout and chat-template behavior follow:

* `marfrit/arcint` commit `af83421583e4480266a9c2d2c97312ffbca792a5`, files
  `docs/neutrino2-fv51-spec.md` and `tools/neutrino2_ref.py`.
* Official `fermion-research==0.3.44` (`fermion._neutrino2.runtime.NeutrinoTokenizer`
  and `fermion._neutrino2.engine.ColliderNativeEngine`).

The official tokenizer normalizes the first string system/developer turn
before rendering: a Hermes default identity prefix is replaced by the Neutrino
identity, and a non-empty system turn that neither mentions Neutrino nor starts
with `you are` gets the identity prepended. The runtime in
`src/models/inkling2/runtime.rs` mirrors that normalization only for the
Neutrino template; Inkling 2 templates are untouched. Thinking effort keeps
each template's own default (`0.45` for Neutrino, `0.9` for Inkling) and
disabling thinking with tools drops the trailing `<|content_text|>` opener so
the model can still emit a tool call, matching the official runtime.

## Conversion

Run from the repository root with Python 3 and NumPy:

```bash
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-F16.gguf --format f16
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q8_0.gguf --format q8_0
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q4_K.gguf --format q4_k
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-BF16.gguf --format bf16
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-F32.gguf --format f32
python -m tools.converter.neutrino2.verify \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q8_0.gguf
```

`f32` and `f16`/`bf16` store every tensor in the named type except that
metadata-sized tensors stay F32. `q8_0` quantizes every matrix row-wise to
Q8_0. `q4_k` uses Q4_K for 256-aligned rows, keeps the 1,152-wide expert down
projections at Q8_0 (1,152 is not a multiple of 256), and keeps the
`ffn_gate_inp` routers at Q8_0 so expert selection stays accurate. Small
vectors, biases, clips, loop controllers and relative-bias tables always stay
F32. The converter mmaps the container, streams chunks directly into the GGUF
writer, uses a temporary `.tmp` file plus `os.replace` so an interrupted run
leaves no partial output, and never needs the 104 GB F32 expansion in memory.
`verify.py` re-reads the raw container and checks the complete metadata set,
the 704-tensor directory (names, shapes, types, byte sizes), tokenizer and
template, then prints the file SHA-256.

Expected tensor bytes:

| Format | Tensor bytes | Notes |
| --- | ---: | --- |
| `f32` | 104,281,540,608 | 104.28 GB; cannot be generated on the 16 GiB validation host |
| `f16` / `bf16` | 52,203,030,528 | 52.20 GB |
| `q8_0` | 27,791,228,928 | 27.79 GB |
| `q4_k` | 18,852,003,840 | 18.85 GB; 1152-wide down experts and routers are Q8_0 |

## Reference capture and numerical comparison

The official engine runs the FV51 weights directly. Capture prompt IDs, six
greedy token IDs and all 200,058 logits per step:

```bash
python tools/oracle/neutrino2/capture.py /path/to/Neutrino-2 \
  /tmp/neutrino2-fp16-oracle-logits --prompt "The capital of France is" \
  --steps 6 --kv fp16
```

The reference greedy IDs are `[152717, 13, 68014, 371, 151451, 149879]`
(` Paris`, `.`, `\n\n`, `The`, ` capital`, ` of`).

The Rust real-weight oracle reuses the existing Inkling 2 test and checks the
exact prompt IDs first, then feeds the reference's greedy token back at every
step so all six logit vectors compare on the same context:

```bash
cargo test --locked --profile release-fast --features parity-trace --lib \
  models::inkling2::forward::real_weight_oracle --no-run
RMI_INKLING_MODEL=/path/to/Neutrino-2-F16.gguf \
RMI_INKLING_PROMPT=/tmp/neutrino2-prompt.txt \
RMI_INKLING_ORACLE_IDS=/tmp/neutrino2-oracle.ids \
RMI_INKLING_THREADS=8 RMI_INKLING_KV=f16 RMI_INKLING_COMPUTE=cpu \
RMI_PARITY_TRACE=/tmp/neutrino2-f16-rust.jsonl \
RMI_PARITY_FILTER=inkling2.logits \
cargo test --locked --profile release-fast --features parity-trace --lib \
  models::inkling2::forward::real_weight_oracle -- --exact --ignored --nocapture
python tools/oracle/neutrino2/compare.py \
  /tmp/neutrino2-fp16-oracle-logits.npz /tmp/neutrino2-f16-rust.jsonl --profile f16
```

Write the prompt without a trailing newline and create the oracle IDs file from
the capture (first line `prompt <ids…>`, then one `step N <id> 0.0` per step).
`--profile` selects the acceptance thresholds:

| Profile | Max relative L2 | Max reference→actual KL | Min cosine | Greedy |
| --- | ---: | ---: | ---: | --- |
| `f16` | 0.06 | 0.01 | 0.998 | all steps match |
| `q8_0` | 0.10 | 0.025 | 0.995 | all steps match |
| `q4_k` | 0.20 | 0.06 | 0.980 | all steps match |

The `f16` profile is calibrated from the official engine's own run-to-run
variability: Metal 4 versus Metal 3.2 on the same prompt reaches 4.699%
relative L2, 0.00201 KL and 0.998990 cosine with identical greedy tokens. The
quantized profiles add storage error on top of that. Cross-framework and lossy
paths are accepted by tolerance plus greedy-token agreement, never by bitwise
equality. `compare.py` still reports max abs, RMSE, relative L2, cosine, KL and
greedy agreement per step.

## Transport checks

```bash
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
python tools/oracle/neutrino2/check_interfaces.py \
  target/release-fast /path/to/Neutrino-2-Q8_0.gguf cpu /tmp/neutrino2-q8-cpu \
  --jev --tools
python tools/oracle/neutrino2/check_interfaces.py \
  target/release-fast /path/to/Neutrino-2-Q8_0.gguf auto /tmp/neutrino2-q8-auto \
  --expect-backend Vulkan --jev --tools
python tools/oracle/neutrino2/check_interfaces.py \
  target/release-fast /path/to/Neutrino-2-Q8_0.gguf vulkan /tmp/neutrino2-q8-vk \
  --expect-backend Vulkan --jev --tools
```

The harness starts the server on an ephemeral port and checks:

* CLI `--prompt "Say blue." --no-thinking --temp 0 --max-tokens 8` returns the
  same direct answer as JSON HTTP and SSE.
* Context overflow returns HTTP 400.
* With `--jev`, single and grouped JEV scores match between CLI and HTTP and
  choose label `A`.
* With `--tools`, `tool_choice: "required"` returns a `get_weather` call in
  JSON and SSE with the same arguments, and a tool-result follow-up returns a
  text answer.
* `RMI_COMPUTE_TRACE=1` logs for the CLI and server contain
  `scope=inkling2.output` with the expected `backend=` value; Vulkan runs also
  record nonzero cumulative device submissions.

Vulkan only accelerates the LM head on this architecture; the loop, attention,
short convolutions and expert layers stay on the CPU. Strict `--compute vulkan`
prints the partial-path notice and still runs the head on the device. See
[validation.md](validation.md) for the measured matrix and
[performance.json](performance.json) for same-host timings.
