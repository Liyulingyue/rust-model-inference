# Cohere Transcribe 2 converter

Converts `CohereLabs/cohere-transcribe-2.0` and
`CohereLabs/cohere-transcribe-2.0-nano` into the self-contained
`cohere_asr_v2` GGUF read by `rust-model-inference`.

## Pinned source

- Model: `CohereLabs/cohere-transcribe-2.0`
- `model.safetensors`: 4,294,823,566 bytes, SHA256
  `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`
- Model: `CohereLabs/cohere-transcribe-2.0-nano`
- `model.safetensors`: 912,147,414 bytes, SHA256
  `4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`
- The converter hashes `model.safetensors`, `config.json`,
  `processor_config.json`, `generation_config.json` and `tokenizer.json`
  before reading them, then rejects a different inventory, dtype, shape or
  tokenizer contract. The profile is detected from the `config.json` hash
  and recorded as `cohere_asr_v2.profile` (`2.0` or `2.0-nano`).

## Usage

```bash
./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0 \
    /path/to/cohere-transcribe-2.0-bf16.gguf \
    --verify

./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0-nano \
    /path/to/cohere-transcribe-2.0-nano-bf16.gguf \
    --verify

./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0 \
    /path/to/cohere-transcribe-2.0-q4_k.gguf \
    --outtype q4_k
```

`--outtype` accepts `bf16` (default, the source dtype), `f16`, `f32`,
`q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k` and `q6_k`. Quantized exports first
write a temporary BF16
GGUF and then run `tools/converter/utils/quantize_gguf.py`; the tied
embedding/output tensor `dec.emb.weight` stays BF16 so the embedding row
lookup remains exact.

## Profiles

The two released checkpoints share the tokenizer, the mel front end and the
prompt contract, and differ in the encoder and decoder widths:

| Profile | Encoder | Decoder | Tensors |
|---|---|---|---|
| `2.0` | 48 layers, 1280 wide, FFN 3840 | 8 layers, 1024 wide, 1280 encoder bridge | 1746 |
| `2.0-nano` | 24 layers, 768 wide, FFN 2304 | 4 layers, 1024 wide, 768 encoder bridge | 882 |

The runtime reads the profile from the GGUF and validates the shapes
against it, so a GGUF written before the profile key existed has to be
converted again.

## What the GGUF carries

- 48-layer FastConformer encoder (1280 wide, 8 heads, FFN 3840, conv
  kernel 9), 8-layer encoder-decoder decoder (1024 wide, 8 Q / 4 KV heads,
  head dim 128, FFN 3072), tied 16384-token BPE (24-layer / 768-wide
  encoder and 4-layer decoder for the nano profile).
- The 128-bin log-mel filterbank and 400-sample window as F32 tensors. The
  official feature extractor ignores the checkpoint's BF16
  `preprocessor.featurizer.*` copies and rebuilds both tables in F32; the
  converter ports that construction (`frontend.py`) instead of widening the
  stored BF16 values.
- The tokenizer JSON and the prompt/audio/chunking contract as metadata.

Two details matter when reading the tensors:

- GGUF reverses PyTorch shape dimensions but **keeps the raw PyTorch data
  order**. The mel filterbank is `[1, 128, 257]` in the checkpoint and
  `[257, 128, 1]` in GGUF, while its elements remain mel-major
  (`mel * 257 + frequency`). Convolution kernels likewise stay
  `[out, in, kH, kW]` in memory.
- The tied embedding is stored once as `dec.emb.weight`; the runtime uses
  the same rows for token lookup and the transposed output projection.

## Timestamp heads

The auxiliary heads (`aux_ctc.*`) are written: the word timestamp (CTC) head
(`align.ts.head.*`, 14965 classes) and the word boundary head
(`align.bnd.*`, a dilated CNN over the encoder states and the log-mel
features). The alignment tokenizer, the vocabulary of the CTC head, is
embedded as `tokenizer.huggingface.alignment_json`. The converter records
`cohere_asr_v2.timestamp_heads = "word_ctc_boundary"`, which the runtime
requires.

Only the batch-norm `num_batches_tracked` counters are skipped.

## Verification

`--verify` re-reads the finished GGUF and checks the architecture, file
type, profile, source hash, timestamp-head marker, embedded tokenizers, and
the exact tensor inventory (1779 tensors for the `2.0` profile, 915 for
`2.0-nano`) including each tensor's GGML type and shape.
The initial write streams tensor payloads instead of retaining the whole output
in memory, so F32 export does not need an 8.5 GB heap. All six export
formats pass `--verify`. Numerical and entry-point validation lives in
[`tools/oracle/cohere_transcribe/validation.md`](../../oracle/cohere_transcribe/validation.md).
