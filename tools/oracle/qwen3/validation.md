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

## Limits

* Only `Qwen3-0.6B` is covered; the other Qwen3 sizes do not inherit this
  result (`docs/develop/SUPPORTED_MODELS.md` says so explicitly).
* Only the CPU path, greedy decoding, one thread.
* The official reference runs in float32 on CPU; it is slow (about 8 s per
  generated token), which is why the comparison is a handful of prompts
  rather than a sweep.
* The prompt set is small and hand-picked; a near-tie flip would need a
  larger sweep to surface.
