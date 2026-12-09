# Cohere Transcribe 2 oracle

Independent PyTorch reference and reproduction assets for
`CohereLabs/cohere-transcribe-2.0`.

## Pins

- Checkpoint: ModelScope `CohereLabs/cohere-transcribe-2.0`;
  `model.safetensors` 4,294,823,566 bytes, SHA256
  `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`.
- Reference implementation:
  `transformers` commit `a6a6a0d6dffeb6d589aeaffcb0ac5bf2d3a4108c`
  (`models/cohere_asr_v2`) used as the semantic contract; `oracle.py` is an
  independent F32 reimplementation from the checkpoint tensors and configs,
  not the upstream model class. It verifies the checkpoint SHA256 before
  loading and rebuilds the official F32 Hann window and Slaney filterbank.
- Environment: Python 3.9 venv, Torch CPU, NumPy, `safetensors`,
  `soundfile`. No GPU is required for the oracle.

## Reproduce

```bash
./.venv/bin/python -m tools.converter.cohere_transcribe.convert \
    /path/to/cohere-transcribe-2.0 \
    /private/tmp/cohere-transcribe-2.0-bf16.gguf --verify

./.venv/bin/python tools/oracle/cohere_transcribe/dump_golden.py \
    /path/to/cohere-transcribe-2.0 \
    --output /private/tmp/cohere_golden_en.npz

RMI_PARITY_TRACE=/private/tmp/cohere_trace \
RMI_PARITY_FILTER=mel,pre,blk_0,blk_1,blk_2,enc,logits,prompt,ids \
RMI_COHERE_ASR_DITHER=0 \
./target/release-fast/rust-model-inference \
    --model /private/tmp/cohere-transcribe-2.0-bf16.gguf \
    --audio /path/to/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav \
    --language en --max-tokens 64 --threads 8

./.venv/bin/python tools/oracle/cohere_transcribe/compare_trace.py \
    /private/tmp/cohere_trace /private/tmp/cohere_golden_en.npz
```

The trace build is
`cargo build --profile release-fast --features parity-trace --bin rust-model-inference`.
`compare_trace.py` checks `prompt` and `ids` exactly, checks the first
logits argmax, and applies per-stage max-abs/cosine limits; it exits
non-zero on any mismatch.

The released `tests/samples.json` matrix (28 samples × verbatim/clean) is
run with the checkpoint's dither enabled:

```bash
./.venv/bin/python tools/oracle/cohere_transcribe/run_samples.py \
    --model-dir /path/to/cohere-transcribe-2.0 \
    --gguf /private/tmp/cohere-transcribe-2.0-bf16.gguf \
    --binary ./target/release-fast/rust-model-inference \
    --jobs 2 --threads 8 --dither on
```

## Contract notes

- The checkpoint has 1746 tensors in the runtime inventory after skipping the
  auxiliary CTC/timestamp heads and batch-norm counters.
- The official feature extractor recomputes a symmetric 400-sample Hann
  window and a Slaney-normalized F32 filterbank; the checkpoint's stored
  `preprocessor.featurizer.*` tensors are BF16 copies that the model class
  explicitly ignores.
- The official feature extractor treats `n // hop` frames as valid; the
  masked final STFT frame is padding and is not part of the encoder input.
- Dither is a lossy preprocessing step. The oracle stage dumps run without
  dither, so stage comparisons must set `RMI_COHERE_ASR_DITHER=0`;
  production dither uses a different deterministic Gaussian stream and is
  not bit-aligned. The checkpoint's `tests/samples.json` transcripts were
  generated with dither on, so transcript-matrix runs use the runtime
  default (dither enabled).
- GGUF reverses PyTorch shape dims but preserves the raw data order. This is
  why the mel filterbank is mel-major in memory and convolution kernels keep
  PyTorch `[out, in, kH, kW]` indexing.
- Encoder and decoder attention, softmax, conv accumulation and BF16
  projection reductions have different reduction orders from Torch. They are
  accepted by task output/token IDs and stage tolerances, not bit equality.

See [`validation.md`](validation.md) for the measured coverage matrix.
