# BERT family scalar architecture parity

Scope: three checkpoints of the BERT family — `jina-embeddings-v2-base-en-q8_0.gguf`
(architecture `jina-bert-v2`), `bert-base-uncased-Q8_0.gguf` and
`bge-small-en-v1.5-q8_0.gguf` (architecture `bert`) — against llama.cpp
`b96806d96061049a5b574269b049bf6241d63d46` on Linux x86-64. The encoder is
bidirectional and has no KV cache, logits or greedy generation. Other weights
and accelerated paths are outside this result.

## Fixed model contracts

| Checkpoint | Architecture | SHA256 | Bytes | Layers | Hidden | Heads | Pooling |
|---|---|---|---|---|---|---|---|
| `jina-embeddings-v2-base-en-q8_0.gguf` | `jina-bert-v2` | `c4743c5c…dcd22` | 146,218,816 | 12 | 768 | 12 × 64 | mean |
| `bert-base-uncased-Q8_0.gguf` | `bert` | `d03fa752…72460` | 117,852,384 | 12 | 768 | 12 × 64 | mean |
| `bge-small-en-v1.5-q8_0.gguf` | `bert` | `f046db1d…4804` | 36,685,152 | 12 | 384 | 12 × 32 | CLS |

The full digests are in [verification.json](verification.json). All three are
Q8_0 matrices with F32 vectors, WordPiece (`tokenizer.ggml.model=bert`),
LayerNorm epsilon `1e-12` and noncausal attention. `jina-embeddings-v2-base-en`
adds the ALiBi bias and a `token_types` table; the two `bert` checkpoints use
an absolute learned position table (`position_embd.weight [768,512]` /
`[384,512]`) instead.

`bge-small-en-v1.5` ships `bert.pooling_type = 2` (CLS). The other two ship no
`pooling_type` key, and the repository falls back to mean pooling
(`bert_family::compute`), so the oracle is told `mean` for them — see
"Pooling has to be pinned on both sides" below.

## Reproduce

`build.sh` checks the reference commit, clones it into a new work directory,
and adds checkpoint names/capture only. It does not alter reference arithmetic
or the original checkout. Its flags disable NEON, automatic vectorization,
FMA contraction, weight repacking, BLAS, Accelerate, Metal and OpenMP.

The build has to be a **scalar** oracle, and that takes more than
`GGML_NATIVE=OFF` (see
[`docs/develop/REFERENCE_IMPLEMENTATIONS.md`](../../../docs/develop/REFERENCE_IMPLEMENTATIONS.md)):
the script turns off ggml's own ISA defaults (`GGML_SSE42/AVX/AVX2/FMA/F16C/
AVX512*/AVX_VNNI/AMX/CPU_ALL_VARIANTS`).

SSE2 is the layer a command line flag cannot switch off: it is x86-64
baseline, and ggml's own headers include `<immintrin.h>`, which defines
`__SSE2__` itself — so `-U__SSE2__` on the command line leaves the
`#elif defined(__SSE2__)` branches in `vec.h` / `vec.cpp` compiled in (the
preprocessed translation unit shows the SIMD intrinsics). Under SSE2,
`ggml_vec_cvar_f32` reduces the LayerNorm variance in f32 with a vector order
and `ggml_vec_soft_max_f32` reduces the softmax denominator the same way,
while their scalar fallbacks reduce in f64 sequentially — so an SSE2 oracle
and a scalar oracle disagree by about one ULP on every normalized activation,
and the comparison against the repository (which reduces in f64) cannot pass.
The script therefore rewrites the guards in the source
(`(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))`) and compiles with
`-DGGML_RMI_NO_SSE2`; this is the same layer
`tools/oracle/shared/build_llama_oracle.sh` turns off with
`RMI_ORACLE_SCALAR=1`. On ARM the `-U__ARM_NEON` flag is what makes the build
scalar, because there the NEON include does not re-define the macro.

The compiler can be clang or gcc: the flags that defeat the auto-vectorizer
are spelled differently, so the script picks them from `$CC`, the way
`tools/oracle/qwen_image_2_1/build_oracle.sh` does.

```sh
LLAMA_CPP=/path/to/llama.cpp # checkout at the pinned commit above
sh tools/oracle/jina_bert_v2/build.sh "$LLAMA_CPP" target/jina-bert-v2-oracle
RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
  cargo build --profile release-fast --features parity-trace --bin rust-model-inference
python3 tools/oracle/jina_bert_v2/verify.py \
  --model models/jina-embeddings-v2-base-en-Q8_0-GGUF/jina-embeddings-v2-base-en-q8_0.gguf \
  --model models/bert-base-uncased-Q8_0-GGUF/bert-base-uncased-Q8_0.gguf \
  --model models/bge-small-en-v1.5-Q8_0-GGUF/bge-small-en-v1.5-q8_0.gguf \
  --oracle target/jina-bert-v2-oracle/build/bin/llama-eval-callback \
  --rust target/release-fast/rust-model-inference \
  --output target/jina-bert-v2-verification
```

`--model` may be repeated. The output directory must be new. The verifier
checks the model hash against a table of known checkpoints, runs both real
CLIs with one thread (`RMI_SCALAR=1` for Rust), and retains logs, JSONL
manifests, complete little-endian F32 arrays and `verification.json`. It
compares token IDs and each checkpoint's canonical order, layer, shape,
occurrence and **every raw F32 bit**, stopping at the first difference.
Canonical order removes only backend scheduling differences.

## Pooling has to be pinned on both sides

The repository reads the pooling type from the GGUF (`<arch>.pooling_type`,
mean when the key is missing). llama.cpp reads the same key, but its own
default for a `bert` checkpoint **without** the key is `none` — and `none`
makes `build_pooling` reuse the encoder's output tensor, so the pooled node
and `result_embd` are the same tensor and only the last name survives. The
oracle therefore takes the pooling type from the environment
(`RMI_PARITY_POOLING`), because `--pooling` is not registered for the
eval-callback example.

`none` also hides a checkpoint: with it, the graph's last layer output is
named `result_embd_pooled` and `result_embd` is gone, which is why the
`missing checkpoint: result_embd` report appears. It is **not** the
`inp_out_ids` truncation in `bert.cpp` — that one is a no-op here, because
`llama_encode` marks every token as an output and `llama_batch_allocr::
split_simple` therefore gives the identity row selection. The last layer
keeps all rows; the node dump (`RMI_PARITY_TRACE_NODES=1`) shows the shapes.

## Verified coverage

Six fixtures cover English punctuation, whitespace-only input, accents/NFD,
CJK, emoji, `[MASK]`/`[SEP]`, and an 82-token sequence. Each fixture has 76
tensor checkpoints for every model: the input embedding and its
normalization, Q/K/V, the attention projection, the FFN input and the layer
output for all 12 layers, the pooled row and the final normalized vector.
The token counts are the same for the three checkpoints (9, 2, 11, 9, 11, 82
tokens) and the token IDs are compared as well.

| Checkpoint | Checkpoints | F32 values |
|---|---|---|
| `jina-embeddings-v2-base-en-q8_0` | 456 | 7,056,384 |
| `bert-base-uncased-q8_0` | 456 | 7,056,384 |
| `bge-small-en-v1.5-q8_0` | 456 | 3,528,192 |

Total: **1,368 checkpoints / 17,640,960 F32 values**, all bit-identical to the
pinned scalar oracle. The recorded run is in
[verification.json](verification.json), including model and binary hashes,
the exact prompts and token IDs, and per-fixture counts.

Confirmed fixes on the way there: punctuation/CJK splitting, accent
normalization and special token parsing; duplicated attention residual;
LayerNorm rounding; attention dot reductions; mean-pooling multiply/reduce
order; L2's F32 products; and the scalar GELU table's accidental FMA.
Ordinary accelerated GELU keeps its existing branch. No tolerance or cosine
criterion is used for parity.

```sh
RMI_SCALAR=1 RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
  cargo test --profile release-fast --features parity-trace --lib gelu_ggml_f16_matches_pinned_oracle_bits
RMI_JINA_V2_BASE_EN_MODEL="$JINA_MODEL" \
  RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
  cargo test --profile release-fast --features parity-trace --test jina_v2_base_en
```

The CLI intentionally rejects a literal empty prompt; whitespace exercises the
two-special-token encoder input, and the tokenizer unit tests cover empty text.
Repository-wide `cargo fmt --all -- --check` and `git diff --check` pass.
