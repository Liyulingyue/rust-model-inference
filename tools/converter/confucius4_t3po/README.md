# Confucius4-T3PO converter

Streams Youdao's sharded BF16 `Confucius4-T3PO` checkpoint into one Qwen2 GGUF
that `rust-model-inference` reads with `--translate`. The GGUF is
self-contained: it carries the Qwen2 BPE tokenizer (152064 slots, 151387
merges) and the ChatML template, so no `--mmproj` is needed.

## Pinned source

- Model: [`netease-youdao/Confucius4-T3PO`](https://huggingface.co/netease-youdao/Confucius4-T3PO)
  at `070c30dfbca9944f9bef52e0968334090e55e2b5`; the Python
  `TranslationEngine` used as the behavioural reference is pinned to
  `0ac9d0c8`.
- The external GGUF reference is the publisher's
  [`Confucius4-T3PO-GGUF`](https://huggingface.co/netease-youdao/Confucius4-T3PO-GGUF)
  at `86d10983`, read with the publisher's llama.cpp pin `5202104b`.
- The exact file hashes, the per-format coverage and the replay results are
  in [`tools/oracle/confucius4_t3po/validation.md`](../../oracle/confucius4_t3po/validation.md).

## Usage

Run from the repository root, with the converter's Python environment:

```bash
./.venv/bin/python -m tools.converter.confucius4_t3po.convert \
    /path/to/Confucius4-T3PO \
    /path/to/Confucius4-T3PO-bf16.gguf

./.venv/bin/python -m tools.converter.confucius4_t3po.convert \
    /path/to/Confucius4-T3PO \
    /path/to/Confucius4-T3PO-q5_k_m.gguf \
    --format q5_k_m
```

`--format` takes `f32`, `f16`, `bf16` (the default), `q8_0`, `q4_0`, `q4_1`,
`q4_k`, `q5_k`, `q5_k_m` or `q6_k`. Vectors stay F32 whatever the matrix
type is; only the matrices are quantized.

## What it checks

- 579 required tensors, each with the shape, storage type and byte count the
  released checkpoint has; a missing or differently shaped tensor is an
  error, not a warning.
- The decoder contract the runtime also validates: 48 layers, width 5120,
  SwiGLU 13824, 40 query heads, 8 KV heads, head width 128, RoPE base 1e6,
  RMSNorm epsilon 1e-6, context 32768.
- The tokenizer: 152064 slots, 151387 merges, `tokenizer.ggml.model=gpt2`,
  `tokenizer.ggml.pre=qwen2`, no automatic BOS, and the three control tokens
  (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`) at their released IDs.
- The ChatML template from `tokenizer_config.json`.

The converter writes `general.name=Confucius4-T3PO` (the official GGUF says
`Confucius4-SimulTrans`); the runtime accepts either together with
`general.architecture=qwen2`. **Do not rename the model inside the GGUF**:
the entry point recognises this model by that name, and a renamed file loads
as an ordinary Qwen2 model with the translation entry, template and
validation silently disabled.

## Tests

```bash
./.venv/bin/python -m pytest tools/converter/confucius4_t3po
```
