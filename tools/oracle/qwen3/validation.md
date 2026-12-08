# Qwen3 validation

Acceptance is set before the run. The reference for this model is the
**official implementation**, not llama.cpp: `docs/develop/GGML_PARITY_BOUNDARY.md`
puts the declared reference first in the authority order (upstream
implementation > pinned llama.cpp > this repository's own reference), and the
declared reference for Qwen3 is the upstream one — the repository already
carries `pytorch_qwen3.py` for it. llama.cpp is only the third leg here.

Because the engine reads a **quantized** GGUF while the official reference
runs on the original safetensors weights, the logits cannot be compared bit
for bit. The criterion is therefore the greedy token sequence, at the level
where a difference is visible to a user:

* both sides must see the **same prompt token ids** (the engine applies the
  ChatML template itself; the reference renders the same template with the
  tokenizer's own `apply_chat_template`), and
* the greedy token ids must be equal. The reference reports the trailing
  end-of-text token; the engine stops before emitting it, so that token is
  not counted as a disagreement.

Reproduce with:

```sh
RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
    cargo build --profile release-fast --features parity-trace --bin rust-model-inference
./.venv/bin/python tools/oracle/qwen3/compare_pytorch.py \
    --model models/Qwen3-0.6B \
    --gguf models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
    --max-tokens 8
```

The official weights are not in the repository; fetch them with the
repository's own downloader (`models/.venv`, ModelScope):

```sh
models/.venv/bin/python -c "from modelscope import snapshot_download; \
    snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"
```

## Runs on 2026-12-08

Commit `2210b902`, x86_64 (Intel Core Ultra 5 125H), one thread, F32 KV,
greedy (`--temp 0`). The engine ran both paths: `RMI_SCALAR=1` and the
default AVX2 path produce the same token ids. The llama.cpp leg is the
scalar oracle built by `tools/oracle/shared/build_llama_oracle.sh` at its
pinned commit `749f688f` (F32 KV, flash attention off, one token per
batch, one thread).

| Prompt | prompt tokens | official PyTorch | this repository | llama.cpp |
|---|---:|---|---|---|
| `17 + 25 =` | 19 | `16 22 488 220 17 20 284 220` | same | same |
| `The capital of France is` | 17 | `785 6722 315 9625 374 3070 59604 334` | same | same |
| `你好` | 13 | `108386 6313 104139 111728 103929 101037 11319 151645` | same except the trailing EOS | same |

All three implementations agree on every generated token. The engine
reports 7 tokens for `你好` where the reference reports 8: it stops before
the end-of-text token instead of emitting it.

## The logit distance to llama.cpp, and why it is not a defect

With the **same** Q4_0 weights on both sides, the engine's logits and
llama.cpp's agree to 1.4e-06 absolute at the first prompt position (ULP
level) and diverge by 3-7% relative rms at the later positions. That
difference is a difference between two implementations, not between one
implementation and the truth:

* against the official reference on the **same BF16 weights**
  (`Qwen3-0.6B-BF16.gguf` against the safetensors), the engine and
  llama.cpp are equally far away — 0.6-1.7% relative rms at every position,
  with the engine slightly closer at the later ones;
* the divergence flips **no** token: 24 generated tokens across the three
  prompts, all three implementations identical.

A bit-level claim against the official implementation is **not** wanted
here. `docs/develop/GGML_PARITY_BOUNDARY.md` is explicit that bit-exact
parity is a *diagnostic* instrument — a way to bisect two implementations
down to the first diverging tensor — and not an acceptance criterion, and
that quantization is itself a bit-level loss, so chasing a bitwise result
across it produces a number nobody can judge. What Qwen3 needs is the
token-level comparison above, plus the scalar oracle and the trace
comparison kept around as the instrument that localizes a divergence when
one shows up.

## Where the two implementations first differ (2026-12-08)

`tests/inference_parity.rs` is the diagnostic half of the criterion: it runs the
engine and the scalar oracle on the **same token ids**, dumps the anchors both
sides lay out identically (`attn_norm`, `attn_proj`, and `ffn_out` against
llama.cpp's `ffn_down`), and reports the **first** checkpoint that is not
bit-identical. Both sides are scalar (`RMI_SCALAR=1`; the oracle is the build
from `tools/oracle/shared/build_llama_oracle.sh` at pin `749f688f`), one thread,
F32 KV.

| model | first divergence | values differing | largest per-row relative L2 |
|---|---|---:|---:|
| Q4_0 | layer 0 `attn_proj`, row 0 element 1 (`0x3fcf130e` vs `0x3fcf130d`) | 11397 / 13312 | 1.9e-07 (one row at 3.6e-04) |
| Q4_K_M | layer 0 `attn_proj`, row 1 element 0 (`0xbf64b491` vs `0xbf64b495`) | 10108 / 13312 | 5.6e-07 |

Layer 0's `attn_norm` is bit-identical in both models -- the walk is in order, so
reaching `attn_proj` already means `attn_norm` matched -- and in the Q4_0 run
that also traced layers 0-2, layer 0's `ffn_out` was bit-identical too, which is
what puts the difference inside layer 0's **attention** path rather than its FFN.
The later layers only carry it: in that same run layer 1's `attn_norm` reaches
2e-07 and layer 2's `ffn_out` 1.7e-02 relative L2, because a difference
accumulates as it passes through 28 layers. The test stops at the first
divergence, so `ffn_out` is not re-checked on every run; the propagation numbers
come from one retained trace (Q4_0, prompt `a`, 13 rows).

Two magnitudes show up, and neither is a defect:

* **last-bit**, about 2e-07 relative: a different accumulation order in the
  quantized `wo` matmul;
* **one row at 3.6e-04**, about 4.5e-04 absolute: an activation-quantization
  boundary flip -- a last-bit difference in the attention output moves one
  value across a Q8_0 step, and that row's dot products shift with it.

That is the shape `docs/develop/GGML_PARITY_BOUNDARY.md` predicts ("换一种累加
顺序只是换了一种舍入，不是更正确"), and it flips no token: the three-way
comparison above is unchanged. The test therefore stops at the first divergence
and asserts only that its magnitude stays below `1e-2` relative -- coarse enough
for rounding and for a quantization flip, tight enough to catch a wrong norm, a
wrong RoPE or a transposed layout. Fixing a divergence by changing a shared
operator or by disabling the default SIMD path to reach bit-equality would be
the wrong direction.

Reproduce with:

```sh
RMI_Q4_0_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
RMI_Q4_K_M_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf \
RMI_LLAMA_ORACLE=/path/to/llama-eval-callback \
RMI_QWEN3_TRACE_LAYERS=0,1,2 \
cargo test --locked --features parity-trace --test inference_parity -- \
    --ignored --test-threads=1 --nocapture
```

## Limits

* Only `Qwen3-0.6B` is covered; the other Qwen3 sizes do not inherit this
  result (`docs/develop/SUPPORTED_MODELS.md` says so explicitly).
* Only the CPU path, greedy decoding, one thread.
* The official reference runs in float32 on CPU; it is slow (about 8 s per
  generated token), which is why the comparison is a handful of prompts
  rather than a sweep.
* The prompt set is small and hand-picked; a near-tie flip would need a
  larger sweep to surface.
* The per-layer trace comparison covers layers 0-2 of the engine side
  (`RMI_QWEN3_TRACE_LAYERS=0,1,2`); the first divergence is in layer 0, so the
  later numbers are propagation, not new divergences.
