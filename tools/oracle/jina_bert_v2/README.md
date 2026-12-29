# BERT family and Gemma embedding scalar architecture parity

Scope: four checkpoints of three architectures — `jina-embeddings-v2-base-en-q8_0.gguf`
(`jina-bert-v2`), `bert-base-uncased-Q8_0.gguf` and `bge-small-en-v1.5-q8_0.gguf`
(`bert`), and `embeddinggemma-300M-Q8_0.gguf` (`gemma-embedding`) — against llama.cpp
`b96806d96061049a5b574269b049bf6241d63d46` on Linux x86-64. The encoders are
bidirectional and have no KV cache, logits or greedy generation. Other weights
and accelerated paths are outside this result.

`gemma4-embedding` (the `EmbeddingGemma-2` checkpoint) is **not** in this
scope: it is a different architecture with a vision and an audio tower, and it
has its own line in `docs/develop/SUPPORTED_MODELS.md`.

## Fixed model contracts

| Checkpoint | Architecture | SHA256 | Bytes | Layers | Hidden | Heads | Pooling |
|---|---|---|---|---|---|---|---|
| `jina-embeddings-v2-base-en-q8_0.gguf` | `jina-bert-v2` | `c4743c5c…dcd22` | 146,218,816 | 12 | 768 | 12 × 64 | mean |
| `bert-base-uncased-Q8_0.gguf` | `bert` | `d03fa752…72460` | 117,852,384 | 12 | 768 | 12 × 64 | mean |
| `bge-small-en-v1.5-q8_0.gguf` | `bert` | `f046db1d…4804` | 36,685,152 | 12 | 384 | 12 × 32 | CLS |
| `embeddinggemma-300M-Q8_0.gguf` | `gemma-embedding` | `b5ce9d77…0d63` | 333,590,944 | 24 | 768 | 3 × 256 | mean |

The full digests are in [verification.json](verification.json). The three BERT
family checkpoints are Q8_0 matrices with F32 vectors, WordPiece
(`tokenizer.ggml.model=bert`), LayerNorm epsilon `1e-12` and noncausal
attention. `jina-embeddings-v2-base-en` adds the ALiBi bias and a
`token_types` table; the two `bert` checkpoints use an absolute learned
position table (`position_embd.weight [768,512]` / `[384,512]`) instead.

`bge-small-en-v1.5` ships `bert.pooling_type = 2` (CLS). The other two BERT
checkpoints ship no `pooling_type` key, and the repository falls back to mean
pooling (`bert_family::compute`), so the oracle is told `mean` for them — see
"Pooling has to be pinned on both sides" below.

`embeddinggemma-300M` is a Gemma-3 style encoder: four RMS norms per layer
(`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`), a QK norm
per head before RoPE, a symmetric sliding window (`n_swa = 512`) on every
layer but `il % 6 == 5`, two RoPE bases (1e4 for the windowed layers, 1e6 for
the dense ones), RMSNorm epsilon `1e-6`, mean pooling, and the
sentence-transformers dense head (`dense_2` 768→3072, `dense_3` 3072→768,
**no activation** — the ST config says `Identity` for both).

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
  --model models/EmbeddingGemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf \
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
CJK, emoji, `[MASK]`/`[SEP]`, and an 82-token sequence.

The three BERT family checkpoints have 76 tensor checkpoints each: the input
embedding and its normalization, Q/K/V, the attention projection, the FFN
input and the layer output for all 12 layers, the pooled row and the final
normalized vector. Their token counts are the same for the three checkpoints
(9, 2, 11, 9, 11, 82 tokens).

`embeddinggemma-300M` has 317 tensor checkpoints: the scaled token
embedding, and per layer the pre-attention norm, the QK norms, Q/K/V, the
attention projection, the post-attention norm, the attention residual, the
pre-FFN norm, the FFN output, the post-FFN norm and the layer output — then
the final norm, the pooled row, the dense head and the final normalized
vector.

| Checkpoint | Checkpoints | F32 values |
|---|---|---|
| `jina-embeddings-v2-base-en-q8_0` | 456 | 7,056,384 |
| `bert-base-uncased-q8_0` | 456 | 7,056,384 |
| `bge-small-en-v1.5-q8_0` | 456 | 3,528,192 |
| `embeddinggemma-300m-q8_0` | 1,902 | 28,001,280 |

Total: **3,270 checkpoints / 45,642,240 F32 values**, all bit-identical to the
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
