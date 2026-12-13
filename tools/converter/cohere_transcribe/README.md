# Cohere Transcribe 2 converter

Converts `CohereLabs/cohere-transcribe-2.0` into the self-contained
`cohere_asr_v2` GGUF read by `rust-model-inference`.

## Pinned source

- Model: `CohereLabs/cohere-transcribe-2.0`
- `model.safetensors`: 4,294,823,566 bytes, SHA256
  `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`
- The converter hashes `model.safetensors`, `config.json`,
  `processor_config.json`, `generation_config.json` and `tokenizer.json`
  before reading them, then rejects a different inventory, dtype, shape or
  tokenizer contract.

## Usage

```bash
./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0 \
    /path/to/cohere-transcribe-2.0-bf16.gguf \
    --verify

./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0 \
    /path/to/cohere-transcribe-2.0-q4_k.gguf \
    --outtype q4_k
```

`--outtype` accepts `bf16` (default, the source dtype), `f16`, `f32`,
`q8_0`, `q4_0` and `q4_k`. Quantized exports first write a temporary BF16
GGUF and then run `tools/converter/utils/quantize_gguf.py`; the tied
embedding/output tensor `dec.emb.weight` stays BF16 so the embedding row
lookup remains exact.

## What the GGUF carries

- 48-layer FastConformer encoder (1280 wide, 8 heads, FFN 3840, conv
  kernel 9), 8-layer encoder-decoder decoder (1024 wide, 8 Q / 4 KV heads,
  head dim 128, FFN 3072), tied 16384-token BPE.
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

## Skipped tensors

The auxiliary CTC/timestamp heads (`aux_ctc.*`, 14965 classes) and the
batch-norm `num_batches_tracked` counters are not part of transcription
and are not written. The converter records
`cohere_asr_v2.timestamp_heads = "unimplemented"`, which the runtime
requires.

## Verification

`--verify` re-reads the finished GGUF and checks the architecture, file
type, source hash, timestamp-head marker, embedded tokenizer, and the exact
1746-tensor inventory including each tensor's GGML type and shape. The
initial write streams tensor payloads instead of retaining the whole output
in memory, so F32 export does not need an 8.5 GB heap. All six export
formats pass `--verify`. Numerical and entry-point validation lives in
[`tools/oracle/cohere_transcribe/validation.md`](../../oracle/cohere_transcribe/validation.md).
