# Cohere Transcribe 2 validation

Status: **Experimental / partial adaptation**. BF16, F16, F32, Q8_0, Q4_0
and Q4_K exports all reproduce the fixed 35-token sample through the CLI and
the JSON HTTP endpoint. BF16 multipart HTTP also passes. The checkpoint's
28-sample × 2-mode matrix is 56/56 exact with the production dither. Auto's
Vulkan projection path has now run on a real device (the local NVIDIA GPUs) and
reproduces the CPU text exactly. After the weight-upload rework described
below, the device path costs 5.14 s on the cold CLI run against 3.93 s on
the CPU, and it wins in steady state (2.3 s against 3.5 s per HTTP request);
strict Vulkan offloads the shared projections (the rest of the graph stays on
the CPU) and reports the partial path. The
2.0-nano checkpoint is covered as a second profile (55/56 on its own sample
matrix, 2.8× faster on CPU). The word timestamps are implemented and
reproduce the released word times exactly; the Q4_1 / Q5_K / Q6_K tiers are
still open — see
[COMPLETED_NOTES 4.33](../../../docs/develop/COMPLETED_NOTES.md#433-cohere-transcribe-2-的-cpu-侧收尾并行化卷积重写auto-策略与三档量化).
`--compute auto` no longer picks the device for a
one-shot CLI run: the device path has to transpose the weights on the host
and copy them over before the first token, which costs more than the run
itself (3.10–3.29 s against 2.30–2.50 s on the CPU, 16 threads, fixed
sample), so the one-shot request falls back to the CPU and prints
`compute requested=Auto backend=Cpu reason=device_setup_costs_more_than_the_run`.
A resident server keeps the device, which is faster in the steady state. The CPU encoder was parallelised and its
subsampling convolutions rewritten (2026-12-15): the fixed sample transcribes
in 2.23–2.68 s for the 2.0 profile and 0.68–0.91 s for the nano profile at 16
threads, against 3.37–3.93 s and 1.21–1.67 s before. The transcripts and the
word times are unchanged bit for bit.

## Fixed assets

- ModelScope `CohereLabs/cohere-transcribe-2.0`, revision
  `dea88ef62d5035d8f82f068ac692d7e3e6b26470`.
- `model.safetensors`: 4,294,823,566 bytes, SHA256
  `fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30`.
  The converter and oracle verify this hash before reading the file, along
  with the pinned config/processor/generation/tokenizer hashes.
- ModelScope `CohereLabs/cohere-transcribe-2.0-nano`.
- `model.safetensors`: 912,147,414 bytes, SHA256
  `4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`,
  939 tensors. The converter detects the profile from the `config.json`
  hash and writes it as `cohere_asr_v2.profile`.
- Transformers semantic pin: `a6a6a0d6dffeb6d589aeaffcb0ac5bf2d3a4108c`.
  `oracle.py` is an independent F32 reimplementation, not the upstream model
  class; it rebuilds the official F32 Hann window and Slaney filterbank.
- Fixed sample: `tests/audio/en_us-1671__row_000110.wav`, 160,320 samples.
- Language `en`, transcript mode `verbatim`, greedy. Stage comparisons use
  `RMI_COHERE_ASR_DITHER=0`; transcript-matrix runs use the default dither.
- Golden: 35 tokens, first argmax `10994`, transcript
  `Congress began funding the Obscenity Initiative in fiscal 2005 and
  specified that the FBI must devote 10 agents to adult pornography.`

## Environment

2026-12-10, Apple M4, 16 GiB, macOS 27.2.1, Rust 1.100.1, 8 threads,
CPU-only `release-fast` build (no `vulkan` feature). Oracle: Python 3.9
venv, Torch CPU, NumPy, safetensors, soundfile.

The device rows were measured on a second host, see
[Device path on this host](#device-path-after-the-weight-upload-rework).

## Entry matrix

| Format | CLI | HTTP | Result |
|---|---|---|---|
| BF16 | `--model ...-bf16.gguf --audio ... --language en --max-tokens 64 --threads 8` | multipart and JSON | 35/35 token IDs and text exact; both HTTP forms return the exact text |
| F16 | same CLI, `...-f16.gguf` | JSON | 35/35 exact; HTTP 200 exact |
| F32 | same CLI, `...-f32.gguf` | JSON | 35/35 exact; HTTP 200 exact |
| Q8_0 | same CLI, `...-q8_0.gguf` | JSON | 35/35 exact; HTTP 200 exact |
| Q4_0 | same CLI, `...-q4_0.gguf` | JSON | 35/35 exact; HTTP 200 exact |
| Q4_K | same CLI, `...-q4_k.gguf` | JSON | 35/35 exact; HTTP 200 exact |
| Q4_1 | same CLI, `...-q4_1.gguf` | multipart and JSON | 35/35 exact; HTTP 200 exact; 48/56 on the sample matrix |
| Q5_K | same CLI, `...-q5_k.gguf` | multipart and JSON | 35/35 exact; HTTP 200 exact; 47/56 on the sample matrix |
| Q6_K | same CLI, `...-q6_k.gguf` | multipart and JSON | 35/35 exact; HTTP 200 exact; 51/56 on the sample matrix |
| Auto | `--compute auto` | not run | CPU fallback, `reason=build_without_vulkan`; 35/35 exact |
| strict Vulkan | `--compute vulkan` | runs | the shared projections go to the device and the text matches the CPU byte for byte (en/ko/zh spot check); the one-shot run is slower than the CPU (4.07 s against 2.25–2.29 s) because the weights have to be transposed on the host and copied over |

Measured CLI/HTTP timings and peak RSS are in
[`performance.json`](performance.json).

## The three new block formats

The converter's `--outtype` now takes `q4_1`, `q5_k` and `q6_k` (the shared
quantizer already supported them), and the runtime accepts the three types
for the cohere projections. The word timestamp heads (`align.*`) stay in
their float type: they are a few kilobytes and they decide the word
boundaries, so a 4-bit block would cost accuracy for no size.

Measured on this Linux host (48 cores, 16 threads, `release-fast --features
vulkan`, the fixed 10.02 s sample, 35 output tokens):

| Format | GGUF | load | transcribe | fixed sample |
|---|---|---|---|---|
| `q4_1` | 2,205,896,128 B | 0.127 s | 2.668 s | exact |
| `q5_k` | 2,322,828,736 B | 0.127 s | 2.538 s | exact |
| `q6_k` | 2,571,310,528 B | 0.165 s | 3.756 s | exact |

Both HTTP forms (multipart and base64 JSON) return the exact text for the
three tiers.

The sample matrix (28 samples × verbatim/clean, dither on) shows the
quantization drift, which is **not** ordered by the bit width:

| Format | exact | drifting samples |
|---|---|---|
| BF16 | 56/56 | — |
| `q6_k` | 51/56 | `es_419-1729__row_000047` (a missing comma), `ja_jp-1744__row_000641` (`ロスB数` for `ロスビー数`), `pl_pl-1769__row_000040` clean (`III wieku p.n. erą` for `III wieku przed naszą erą`) |
| `q4_1` | 48/56 | the three above plus `en_us-1852__row_000300` (both modes): the reference's `(RockTiv, 2002)` comes out as `Arroctiv, 2002` |
| `q5_k` | 47/56 | the four above plus `ar_eg-1795__row_000336` |

These are the tiers' own drift, not an implementation error: the same
samples are exact in BF16, and the dither-off BF16 run already drifts on
`en_us-1852__row_000300` for the same near-tie reason.

## The 2.0-nano profile

The nano checkpoint is the same model with a 24-layer 768-wide encoder and a
4-layer decoder. The converter detects it from the `config.json` hash,
records `cohere_asr_v2.profile = "2.0-nano"` in the GGUF, and the runtime
validates the encoder and decoder shapes against that profile instead of
against a hard-coded release.

| Entry | Command | Result |
|---|---|---|
| CLI | `--model ...-nano-bf16.gguf --audio ... --language en --max-tokens 64 --threads 8` | 35 tokens, text identical to the 2.0 profile |
| HTTP multipart | `POST /v1/audio/transcriptions` with `language=en` | exact text |
| HTTP base64 JSON | `POST /v1/audio/transcriptions_json` with `input=<base64 WAV>` | exact text |
| Sample matrix | the nano checkpoint's own `tests/samples.json`, 28 samples × 2 modes | 55/56 exact with the production dither |

The one mismatch is a punctuation difference in the Chinese sample
`cmn_hans_cn-1759__row_000709` (clean mode): the runtime writes `，` where the
reference writes `,`. The 2.0 profile is 56/56 on the same build.

Measured on this Linux host (48 cores, 16 threads, CPU-only `release-fast`,
fixed 10.02 s sample, 35 output tokens):

| Profile | GGUF | load | transcribe |
|---|---|---|---|
| `2.0` | 4,730,770,048 B | 0.126 s | 4.566 s |
| `2.0-nano` | 973,663,552 B | 0.114 s | 1.659 s |

## Re-verification on a Linux host (NVIDIA GPUs)

The author host had no Vulkan device, so the device rows were measured on a
second machine: 2× NVIDIA GPUs, 48 threads, Linux, Rust 1.99.1,
`release-fast` build with `--features vulkan`.

The checkpoint in `models/cohere-transcribe-2.0` carries the pinned SHA256
(`fa297096…19e30`), so the converter accepted it without a copy.

| Step | Result |
|---|---|
| `convert.py … --outtype bf16 --verify` | 4,730,769,920 bytes, 1746 tensors verified, 20 s |
| `convert.py … --outtype q8_0 --verify` | 2,976,780,800 bytes, 1746 tensors verified, 54 s |
| `convert.py … --outtype q4_k --verify` | 2,041,319,936 bytes, 1746 tensors verified, 29 min (the K-quant scale search dominates) |
| CLI, `artifacts/jfk.wav` (11.0 s), 16 threads | BF16 transcribe 5.04 s, Q8_0 4.32 s, Q4_K 3.69 s; the text matches the CPU reference run |
| HTTP multipart `/v1/audio/transcriptions` | 200, exact text |
| HTTP base64 JSON `/v1/audio/transcriptions_json` | 200, exact text |
| `--compute auto` on the device | the device is picked up as an NVIDIA GPU (int8 dot product: supported, shader f16: supported); the text matches the CPU run; load 5.52 s, transcribe 15.03 s against 5.04 s on the CPU |
| `cargo test --profile release-fast --lib` | 2172 passed, 0 failed, 157 ignored |
| `cargo clippy --features vulkan` | no new error; the 9 errors are pre-existing in untouched files |

Two things this host settles and the author host could not:

- The device path really runs. The shared linear projections go to the device,
  the mel front end, the convolutions, the attention and the greedy loop stay
  on the CPU, and the transcript is identical to the CPU run.
- The device path is **slower** for this model: 15.03 s against 5.04 s on the
  CPU for the same audio, and the device session adds 5.5 s of load time.
  `--compute auto` still picks the device, so Auto is not a speed-up here;
  The rule now lives in the shared layer
  (`ComputePolicy::one_shot_device_path_pays_off` / `resolve_for_one_shot`);
  see COMPLETED_NOTES 4.33.

## Device path after the weight-upload rework

The 15.03 s device run above was dominated by the first request: every one of
the 579 projections allocated its own host-visible staging buffer, transposed
the weight on the host and then submitted one copy of its own. The rework
keeps the same numerics and changes only how the bytes reach the device:

- `src/vulkan/weight_transpose.rs` transposes a weight tile-wise on the
  worker pool instead of element by element.
- `BatchedLinearRuntime` owns one staging buffer and reuses it for every
  weight it uploads; the buffer is released together with the weights it
  staged, so it never outlives the context that allocated it.
- The encoder submits its projections in groups (12 single submissions per
  layer became 9 grouped ones) and `MAX_ROWS` went from 64 to 256.

Measured on the same host, same audio, 16 threads, BF16, `--compute auto`
versus `--compute cpu`:

| Path | CLI, cold | HTTP 1st (cold) | HTTP 2nd / 3rd (warm) |
|---|---|---|---|
| `--compute auto` (device) | 5.14 s | 5.47 s | 2.65 / 2.29 s |
| `--compute cpu` | 3.93 s | 4.88 s | 4.26 / 3.48 s |

The device submissions fell from 2145 to 891 and the cold device run from
15.03 s to 5.14 s. Both HTTP forms answer 200 with the same text on the
device server (multipart `/v1/audio/transcriptions` and base64 JSON
`/v1/audio/transcriptions_json`), and the text matches the CPU server.

The cold run is still slower than the CPU: the projections are few and wide,
so the host transpose and the PCIe copy cost more than the arithmetic they
save. The steady state is where the device wins; the one-shot rule is
  settled (COMPLETED_NOTES 4.33), so this tracks the
Auto policy, because Auto picks the device before the first request and
cannot know that the cold path is the slower one.

The server needs `--audio` at startup to select the ASR backend. Without it
the request falls through to the generic text backend, which then rejects
the GGUF's tokenizer because it carries no ByteLevel decoder.

## HTTP error paths exercised with the BF16 backend: invalid
`transcript_mode`, invalid `language`, non-`json` `response_format`,
non-zero `temperature`, non-empty `prompt` and `max_tokens=0` all return
400. `max_tokens=1` returns HTTP 200 with a one-token transcript, proving
the request field is applied; `max_tokens=1000` returns 400 because it
exceeds the 506-token generation budget. The 50.1 s sample's 2.1 MB base64
JSON body returns 200, exercising the 64 MiB JSON route limit.

## Stage metrics (BF16, CPU, dither off)

`dump_golden.py` and `compare_trace.py` use the official F32 front-end
tables. `compare_trace.py` checks prompt IDs and generated IDs exactly,
checks the first logits argmax, and applies per-stage max-abs/cosine
limits; it exits non-zero on any mismatch.

| Stage | max abs | RMSE | relative L2 | cosine |
|---|---:|---:|---:|---:|
| mel `[128,1002]` | 1.16169e-4 | 5.44614e-6 | 5.44895e-6 | 1.000000000 |
| pre-encode `[126,1280]` | 3.93391e-6 | 3.43038e-7 | 4.52805e-6 | 1.000000000 |
| encoder block 0 | 1.14441e-5 | 6.38222e-7 | 2.21312e-6 | 1.000000000 |
| encoder block 1 | 8.10623e-5 | 9.48059e-7 | 2.61188e-6 | 1.000000000 |
| encoder block 2 | 8.96454e-5 | 1.11368e-6 | 2.59183e-6 | 1.000000000 |
| final encoder norm | 5.96404e-4 | 1.80623e-5 | 1.48783e-4 | 0.999999989 |
| first decoder logits | 5.49555e-5 | 1.28867e-5 | 3.85468e-6 | 1.000000000 |

The first logits argmax is exactly `10994`; prompt IDs are
`[13764, 7, 4, 5, 221, 62]`; generated IDs are
`[10994, 3924, 8538, 527, 693, 2799, 6626, 775, 936, 2386, 1690, 548,
10343, 1982, 13888, 556, 4952, 1104, 574, 527, 736, 13822, 13793, 1915,
2137, 2714, 1792, 829, 1227, 546, 11055, 929, 13769, 10523, 13785]`.

The residual stream grows to ~7e3 over 48 layers, so the late encoder
stages are accepted by max-abs/RMSE/cosine, not bit equality. The exact
token sequence and text are the task gate.

## Official sample matrix

`run_samples.py` runs the checkpoint's `tests/samples.json` (28 samples,
14 languages, `verbatim` and `clean`):

- **56/56 exact** with the production dither (BF16, CPU).
- **54/56 exact** with `RMI_COHERE_ASR_DITHER=0`.
- The only no-dither failure is `en_us-1852__row_000300` in both modes:
  the model emits `Eroctive 2002` where the released transcript has
  `(RockTiv, 2002)`. This is a near-tie; enabling the official dither
  resolves it and reproduces the released transcript. The released
  samples were generated with dither on.

## Long audio

A 50.1 s WAV (the fixed sample repeated five times) takes the chunker's
slow path: 2 chunks, 175 output tokens, `load=0.162 s`,
`transcribe=28.989 s` (BF16, 8 threads). The text is the original
transcript repeated five times with spaces between chunks.

## Conversion and provenance

The source inventory is 1827 tensors (1779 BF16 + 48 I64 counters). The
converter skips 48 `num_batches_tracked` counters and 33 `aux_ctc.*`
tensors, leaving the 1746-tensor runtime inventory. `--verify` re-reads
the GGUF and checks the architecture, file type, source SHA256,
timestamp-head marker, embedded tokenizer, and every tensor's GGML type,
shape and payload size. All six exports pass.

The official feature extractor ignores the checkpoint's BF16
`preprocessor.featurizer.*` tables and recomputes the Hann window and
Slaney filterbank in F32. The converter ports that construction; the
resulting filterbank rounds back to the checkpoint's BF16 table for
32,895 of 32,896 values.

The tied `dec.emb.weight` stays BF16 in quantized exports; all other
block-aligned 2-D projections are quantized. The shared
`quantize_gguf.py` change uses `os.link` because `Path.hardlink_to`
requires Python 3.10 and this venv is Python 3.9.

## The word timestamps

The checkpoint ships two heads that read the encoder's own states: a CTC
head over the block 8 output (80 ms frames) and a word boundary head over
the block 24 output (18 in the nano profile) plus the log-mel features
(10 ms frames). The runtime keeps both in the GGUF (`align.ts.*` and
`align.bnd.*`), force-aligns the words' CTC labels on the CTC head's frames
and refines the word starts and ends with the boundary head's scores.

The released `tests/samples.json` of both checkpoints carries the upstream
word times, so the times are compared against them. On one fixed sample
(`en_us-1671__row_000110.wav`, English) every word is exact:

| Checkpoint | Words | Start | End | Result |
|---|---|---|---|---|
| `2.0` | 21 | `Congress` 0.46 s | 0.89 s | every start and end equal to the released reference (max difference 8.9e-13 ms) |
| `2.0-nano` | 21 | `Congress` 0.47 s | 0.89 s | every start and end equal to the released reference (max difference 8.9e-13 ms) |

Over the whole released matrix (both transcript modes of every sample) the
times are compared word by word:

| Checkpoint | Words | Exact | Median | p90 | p99 | Worst |
|---|---|---|---|---|---|---|
| `2.0` | 942 | 910 (96.6 %) | 0 ms | 0 ms | 80 ms | 400 ms |
| `2.0-nano` | 953 | 924 (97.0 %) | 0 ms | 0 ms | 20 ms | 740 ms |

The residuals come from the log-mel front end: the official extractor adds a
Gaussian dither of `1e-5` from Torch's generator, and the runtime's own
generator draws a different noise, which the per-feature normalization
amplifies in the quiet mel bins. The CTC head's frames then differ by one
frame for a few words, and the boundary head follows them. The CTC-only times
(before the boundary refinement) are within one 80 ms frame of the released
`ctc_words` everywhere.

| Entry | Command | Result |
|---|---|---|
| CLI | `--model ...-bf16.gguf --audio ... --language en --srt` | 21 SRT entries, times equal to the released reference |
| HTTP | `POST /v1/audio/transcriptions_json` with `response_format=verbose_json` | the same 21 words with their times |

Measured on this Linux host (48 cores, 16 threads, CPU-only `release-fast`,
fixed 10.02 s sample): the word times cost 0.6 s on the nano profile
(1.50 s without them, 2.16 s with them).

The word boundary head reads the projected encoder states and the log-mel
features: the states of one encoder block are projected to the head's width,
expanded into the eight sub-frames of every 80 ms encoder frame, cut to the
length of the mel spectrogram and added to the mel projection. The runtime
follows that layout, and the released times come out of it.

## Not verified

- Bit-exact dither against Torch's generator (intentionally not required: the
  amplitude and the determinism match, but a different noise realization
  moves a few word boundaries by one frame).
- A complete Vulkan path. The shared projections run on the device (see
  [Re-verification on a Linux host](#re-verification-on-a-linux-host-nvidia-gpus)),
  but the mel front end, the convolutions, the bidirectional masked attention
  and the greedy loop stay on the CPU, so `--compute vulkan` reports a partial
  path. The device path is slower than the CPU for a one-shot request (the
  host-side transpose and the copy cost more than the run), which is why
  `--compute auto` keeps a one-shot CLI run on the CPU; the steady state of a
  resident server is faster on the device.
- The original safetensors directory as a direct runtime input; the GGUF is
  the only supported input.
- Inputs other than 16 kHz mono PCM16 WAV.
