# Cohere Transcribe 2

## Contract

`cohere_asr_v2` is a FastConformer encoder plus an encoder-decoder
Transformer. The GGUF records the released checkpoint it came from as
`cohere_asr_v2.profile` (`2.0` or `2.0-nano`), and the runtime validates
the shapes against that profile instead of against a hard-coded release.

- Encoder: 48 layers, 1280 wide, 8 heads × 160, FFN 3840, conv kernel 9,
  RMSNorm eps `2.44140625e-10`, NEOX RoPE theta 10000, FF residual scale
  0.5. Subsampling is three stride-2 convolutions around two pointwise
  projections: 128 mel bins × 8 → 16 × 256 → 4096 → 1280.
  The nano profile is 24 layers, 768 wide, 8 heads × 96, FFN 2304.
- Decoder: 8 layers, 1024 wide, 8 query / 4 KV heads × 128, FFN 3072,
  causal self-attention with per-head QK RMSNorm and RoPE, cross-attention
  with QK RMSNorm and no RoPE, SwiGLU, tied 16384-token output head.
  The nano profile is 4 layers with the same width and a 768-wide encoder
  bridge.
- Audio: 16 kHz mono, 128 mel bins, 512-point FFT, 400-sample window,
  160-sample hop, pre-emphasis 0.97, dither 1e-5, 35 s chunks with a 5 s
  overlap search. The converter stores the official F32 symmetric Hann
  window and Slaney filterbank; the checkpoint's BF16
  `preprocessor.featurizer.*` copies are ignored, matching the official
  feature extractor.
- Prompt: `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`,
  `<|verbatim|>` or `<|clean|>`, `<|language|>` or `<|unklang|>`.
  The released IDs are `[13764, 7, 4, 5, 221/222, language]`.

The converter keeps `aux_ctc.*`: the word timestamp head (a 14965-class CTC
head over the encoder's block 8) and the word boundary head (a dilated CNN
over the block 24 states and the log-mel features). The runtime rejects a
GGUF that does not declare `cohere_asr_v2.timestamp_heads =
"word_ctc_boundary"`, so a checkpoint with a different timestamp layout
cannot be mistaken for this transcription path.

The word times follow the upstream processor: the transcript is split at the
word-start marker, every word is encoded with the alignment tokenizer's
vocabulary (the second BPE, embedded as `tokenizer.huggingface.alignment_json`),
the labels are force-aligned on the CTC head's 80 ms frames, and the word
boundary head places the word starts and ends on the 10 ms spectrogram
frames. Chinese and Japanese are timed token by token, like the upstream:
every token of the transcript becomes a word, and the tokens the tokenizer
cannot encode (punctuation, the bytes of a character outside the basic
plane) carry no label and stay untimed.

The boundary head reads the projected encoder states and the log-mel
features: the states of one encoder block are projected to the head's width,
expanded into the eight sub-frames of every 80 ms encoder frame, cut to the
length of the mel spectrogram and added to the mel projection.

## Runtime layout

- `src/models/cohere_asr_v2/` owns the GGUF contract, mel front end,
  encoder, decoder, tokenizer, chunker, greedy loop and chunk joining.
- `src/app/asr/cohere_asr_v2.rs` is the CLI orchestration only.
- `src/app/server/mod.rs` adds `Backend::CohereAsr`, selected by
  `general.architecture == "cohere_asr_v2"` inside the `--audio` branch.
- Projections go through the shared `LinearExecutor`, so CPU SIMD, BF16 /
  F16 / F32 storage, Q8_0 / Q4_0 / Q4_K and the Vulkan projection path are
  shared rather than model-local. Mel, convolutions, attention, softmax and
  decoding are model-local scalar/SIMD calls.

## Precision and compute

| Format | Storage | CPU CLI | CPU HTTP | Notes |
|---|---|---|---|---|
| BF16 | BF16 projections, F32 mel/conv/norm | verified | multipart + JSON verified | source dtype; 35-token golden match |
| F16 | F16 projections | verified | JSON verified | 35-token golden match |
| F32 | F32 projections | verified | JSON verified | 35-token golden match |
| Q8_0 | Q8_0 projections, BF16 tied embedding | verified | JSON verified | 35-token golden match |
| Q4_0 | Q4_0 projections, BF16 tied embedding | verified | JSON verified | 35-token golden match |
| Q4_K | Q4_K projections, BF16 tied embedding | verified | JSON verified | 35-token golden match |

Activations and accumulation stay F32 for every format. The tied
`dec.emb.weight` stays BF16 in quantized exports so the embedding lookup is
exact; the output projection uses the same tensor.

Measured load/transcribe times and peak RSS for all six formats are in
[`tools/oracle/cohere_transcribe/performance.json`](../../tools/oracle/cohere_transcribe/performance.json).

`--compute auto` may put shared linear projections on Vulkan when built with
`--features vulkan`; mel, convolutions, attention and the greedy loop stay
on the CPU. No Vulkan-capable host was available for this adaptation, so
Auto/device execution is **implemented / not run**. Strict `--compute
vulkan` is rejected because only the shared projections are device-capable.

## Numerical acceptance

The fixed sample is
`tests/audio/en_us-1671__row_000110.wav` (160,320 samples), language `en`,
mode `verbatim`, greedy, dither disabled for oracle comparison. The PyTorch
golden produces 35 tokens and the transcript
`Congress began funding the Obscenity Initiative in fiscal 2005 and
specified that the FBI must devote 10 agents to adult pornography.`

Stage evidence (BF16, CPU, 8 threads) is recorded in
[`tools/oracle/cohere_transcribe/validation.md`](../../tools/oracle/cohere_transcribe/validation.md):
mel is within `1.17e-4` max abs; `pre` is within `3.94e-6`; encoder blocks
0–2 are within `9.0e-5`; the final encoder is within `5.97e-4` max abs
(cosine `0.999999989`); the first logits are within `5.5e-5`. The later
encoder residual stream grows to ~7e3, so absolute stage errors are not
bit-aligned; the acceptance is the exact 35-token sequence and text, plus
the per-stage max-abs/cosine gate in `compare_trace.py`. The first logits
argmax is exactly `10994`.

The checkpoint's own `tests/samples.json` matrix (28 samples × verbatim /
clean) is 56/56 exact with the production dither. With
`RMI_COHERE_ASR_DITHER=0`, 54/56 are exact; `en_us-1852__row_000300`
becomes a near-tie (`Eroctive 2002` vs `(RockTiv, 2002)`), which is why the
released transcripts must be compared with dither enabled.

## Limits

- The word times are the upstream's own, but the log-mel front end is not
  bit-aligned: over the released 28-sample matrix of the `2.0` checkpoint,
  910 of 942 words are equal to the released reference and the rest differ
  by one 80 ms CTC frame or less (the worst is 400 ms, on the word whose CTC
  frame shifted); the nano profile is at 924 of 953 words.
- CLI output, VAD/chunk, KV-cache and sampling flags are rejected; only
  `--language`, `--transcript-mode`, `--max-tokens`, `--threads`, `--compute`
  and `--srt` are meaningful.
- Dither is deterministic but uses a different Gaussian stream from Torch;
  it is a lossy preprocessing step and is not bit-aligned.
- The HTTP route is non-streaming. JEV, chat and text generation are not
  applicable to this ASR-only model.
- No GPU hardware was available; Auto's Vulkan projection execution remains
  unverified. Strict Vulkan is rejected by design because mel, convolutions,
  attention and decoding stay on the CPU.
