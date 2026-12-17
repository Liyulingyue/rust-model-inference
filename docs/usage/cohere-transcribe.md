# Cohere Transcribe 2

`CohereLabs/cohere-transcribe-2.0` is a 48-layer FastConformer encoder with
an 8-layer encoder-decoder Transformer. It transcribes 16 kHz mono PCM16 WAV
in one of 14 languages, with `verbatim` or `clean` punctuation/casing.

`CohereLabs/cohere-transcribe-2.0-nano` is the same model with a 24-layer
768-wide encoder and a 4-layer decoder. Both checkpoints are converted with
the same converter, which records the release in the GGUF as
`cohere_asr_v2.profile`; the runtime reads that key and validates the
shapes against it, so the two profiles share every entry point.

Convert the checkpoint first (see
[`tools/converter/cohere_transcribe/README.md`](../../tools/converter/cohere_transcribe/README.md)).
The GGUF is self-contained: it carries the mel front end, encoder, decoder,
tokenizer and request contract, so no `--mmproj` is needed.

## CLI

```bash
./target/release/rust-model-inference \
    --model cohere-transcribe-2.0-bf16.gguf \
    --audio speech.wav \
    --language en \
    --transcript-mode verbatim
```

- `--language` accepts `auto` (the default) or `ar`, `de`, `el`, `en`, `es`,
  `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`.
- `--transcript-mode` is `verbatim` (default) or `clean`.
- `--max-tokens` caps generated tokens per audio chunk; the model's hard
  limit is 512 including the six prompt tokens. A value above the 506-token
  generation budget is rejected instead of silently clamped.
- `--temp` may be omitted or `0`; a non-zero value is rejected. `--prompt`
  and `--mmproj` are rejected.
- `--srt` writes the word times as SRT entries instead of the transcript.
  The times come from the checkpoint's own word timestamp (CTC) head and
  word boundary head, refined to the 10 ms spectrogram frames. Chinese and
  Japanese are timed token by token, like the upstream.

Long audio follows the checkpoint's own chunker: clips up to 30 s take the
fast path, longer clips are split into up to 35 s chunks at the quietest
1,600-sample (100 ms) energy window in the last 5 s of each chunk. Chunk
texts are joined with a space, except for Chinese/Japanese (or auto-detected
CJK output), which are concatenated without one.

## HTTP

```bash
./target/release/rust-model-inference --serve \
    --model cohere-transcribe-2.0-bf16.gguf \
    --audio speech.wav --language en --port 8080
```

Multipart:

```bash
curl -F file=@speech.wav -F language=en -F transcript_mode=clean \
    -F max_tokens=128 \
    http://127.0.0.1:8080/v1/audio/transcriptions
```

Base64 JSON:

```bash
curl -H 'Content-Type: application/json' \
    -d '{"input":"<base64 WAV>","language":"en","transcript_mode":"verbatim","max_tokens":128}' \
    http://127.0.0.1:8080/v1/audio/transcriptions_json
```

`response_format` must be `json` (or omitted) or `verbose_json`, and
`temperature` must be `0`. `max_tokens` is optional and applies only to
Cohere Transcribe 2. `verbose_json` adds the word times:

```json
{"text": "Congress began ...", "words": [{"word": "Congress", "start": 0.46, "end": 0.89}]}
```

The server serializes transcriptions because the encoder and decoder share
one compute pool.

## Precision and compute

All nine exports (BF16, F16, F32, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K) have
been run through the real CLI and JSON HTTP endpoint on CPU and reproduce the
35-token fixed sample. Activations, mel, convolutions, attention and the
greedy loop stay in F32; quantized formats only change projection storage.
The tied embedding stays BF16 in quantized exports, and so do the word
timestamp heads: they are a few kilobytes and they decide the word
boundaries.

The block formats are not ordered by their bit width. Over the released
28-sample × 2-mode matrix the exact count is 56/56 for BF16, 48/56 for
Q4_1, 47/56 for Q5_K and 51/56 for Q6_K — a K-quant's scale search can land
on a worse fit than a legacy 4-bit block for some tensors. The differences
are quantization drift (punctuation, a kana, one near-tie in
`en_us-1852__row_000300`), not an implementation error; each tier's rows
are listed in the validation matrix.

The GGUF carries the official F32 Hann window and Slaney filterbank rebuilt
by the converter, not the checkpoint's BF16 `preprocessor.featurizer.*`
copies that the official model class ignores.

`--compute auto` lets the shared linear-projection path use Vulkan when the
binary is built with `--features vulkan`; mel, convolutions, attention and
decoding remain on the CPU. Strict `--compute vulkan` asks for the device
explicitly: the shared projections go to it and the rest stays on the CPU,
which is reported as a partial device path. On the local NVIDIA GPU the
device path reproduces the CPU transcript exactly.

**A one-shot CLI run stays on the CPU.** The device path has to transpose
the weights on the host and copy them over before the first token, and for
this model that setup costs more than the whole run: on a 48-thread Xeon
with an NVIDIA GPU the device run takes 3.10–3.29 s against 2.30–2.50 s on
the CPU (16 threads, the fixed sample). `--compute auto` therefore falls
back to the CPU for a one-shot request and says so:

```
compute requested=Auto backend=Cpu reason=device_setup_costs_more_than_the_run arch=cohere_asr_v2
```

`--compute vulkan` still reaches the device when it is asked for explicitly
(the same 3.10–3.29 s one-shot cost, plus the strict policy: a device
failure is an error instead of a silent fallback).

A resident server keeps the device: it reuses the uploaded weights, so the
steady state is faster on the device than on the CPU (2.3 s against 3.5 s
per HTTP request, against 5.47 s against 4.88 s for the first one). See
[`tools/oracle/cohere_transcribe/validation.md`](../../tools/oracle/cohere_transcribe/validation.md)
for measured CPU and device results and the coverage matrix.

Long-audio smoke: a 50.1 s WAV (the fixed sample repeated five times)
produces two chunks and the expected five repeated transcripts joined with
spaces. The chunker follows the upstream half-open search range, so the
final 100 ms window is not a split candidate; see
[`tools/oracle/cohere_transcribe/performance.json`](../../tools/oracle/cohere_transcribe/performance.json)
for the measured times.

## Limits

- The word times are computed only when they are asked for: `--srt` on the
  command line, `response_format=verbose_json` over HTTP.
- The word times are the upstream's own: over the released 28-sample matrix
  of the `2.0` checkpoint, 910 of 942 words are equal to the released
  reference and the rest differ by one 80 ms CTC frame or less (the worst
  difference is 400 ms, on the word whose CTC frame shifted). The nano
  profile is at 924 of 953 words.
- Output flags (`--out`, `--output`), VAD/chunk flags, KV-cache selection
  and sampling controls are rejected instead of being silently ignored. The
  transcript is written to stdout.
- The official dither uses a Torch MT19937 stream. This runtime uses its own
  deterministic Gaussian dither at the same 1e-5 amplitude; it is not
  bit-identical. Set `RMI_COHERE_ASR_DITHER=0` for checkpoint-level
  comparisons. The released sample transcripts were generated with dither
  on, so the 28-sample × 2-mode matrix is run with the default.
- JEV and text generation routes are not applicable to this ASR-only model.
