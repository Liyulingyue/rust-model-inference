# Reproducing EdgeIn-Omni-2B checks

Use the complete [ModelScope release](https://modelscope.ai/models/EdgeInstant/EdgeIn-Omni-2B) at `927510e582bdaf975425fb592f0262249a60af41`. The model-side Python modules, configuration, tokenizer and processor are part of the reference. The corresponding [upstream implementation](https://github.com/EdgeInstant/EdgeIn-Omni-2B/tree/ce60d86f8f25127a1659fc9dfb05f5825c7750f4) also has a separate conversation runtime. These checks target `EdgeInstantForConditionalGeneration`, including image, video and audio conditioning.

Run from the repository root. Use an isolated Python environment with the release requirements, NumPy, PyTorch, Transformers 5.12.1 and gguf 0.19.0, and put ffmpeg and ffprobe on PATH. Review the pinned model code before running `reference.py` or `projector.py`. They use `trust_remote_code=True` on the local snapshot. The converter and Rust executables do not import that code.

## Weights and inputs

```sh
export PYTHONPATH="$PWD"
SRC=/path/to/EdgeIn-Omni-2B
G=/path/to/EdgeIn-Omni-2B-GGUF
W=target/edgeinstant
B=target/release
mkdir -p "$W/fixtures" "$W/oracle" "$W/measure"
python -m tools.converter.edgeinstant.convert "$SRC" "$G" --format bf16 f16 f32 q8_0 q4_0 q4_1 q4_k q5_k q6_k q4_k_m
python -m tools.converter.edgeinstant.voice "$SRC" "$G/edgeinstant-voice.gguf"
python -m tools.oracle.edgeinstant.inventory "$SRC" "$G"/edgeinstant-*.gguf
ffmpeg -f lavfi -i color=c=red:s=256x256 -frames:v 1 "$W/fixtures/red.png"
ffmpeg -f lavfi -i color=c=red:s=64x64:r=2:d=2 -c:v libx264 -pix_fmt yuv420p "$W/fixtures/red.mp4"
ffmpeg -f lavfi -i sine=frequency=440:sample_rate=16000:duration=0.32 "$W/fixtures/tone.wav"
ffmpeg -f lavfi -i sine=frequency=754:sample_rate=16000:duration=1.13 "$W/fixtures/long.wav"
```

## Reference and Rust runs

```sh
O=tools/oracle/edgeinstant
python "$O/reference.py" "$SRC" "$W/fixtures" "$W/oracle" --auto
python "$O/reference.py" "$SRC" "$W/fixtures" "$W/oracle" --auto --gguf "$G"/edgeinstant-q*.gguf
cargo build --locked --release --features vulkan,parity-trace --bin rust-model-inference --bin rust-model-server
python "$O/validate.py" "$B" "$W/fixtures" "$W/measure" "$W/oracle/source.json" \
  "$G/edgeinstant-bf16.gguf" "$G/edgeinstant-f16.gguf" "$G/edgeinstant-f32.gguf" \
  "$G"/edgeinstant-q*.gguf
python "$O/validate.py" "$B" "$W/fixtures" "$W/measure" "$W/oracle/source.json" "$G/edgeinstant-q8_0.gguf" --compute cpu --routes cli-grouped http-grouped
python "$O/check.py" "$W/oracle" "$W/measure" --require-all
python "$O/boundaries.py" "$B" "$G/edgeinstant-q8_0.gguf" "$W/fixtures"
EDGEINSTANT_GGUF="$G/edgeinstant-q8_0.gguf" cargo test --locked --test edgeinstant -- --include-ignored
python -m unittest tools.converter.edgeinstant.test_convert
```

Pass one or more Thinker GGUFs to `validate.py`. The default runs four fixtures against CLI generation, CLI JEV, HTTP JSON, HTTP SSE and HTTP JEV on CPU, Auto and Vulkan. Use `--compute`, `--routes` and `--kinds` to select specific cells. Use an empty output directory for a new build, or pass `--force` to replace cached results. The harness starts a local server on port 19652 by default. CLI generation captures input IDs and logits through the opt-in parity feature. The shared Vulkan decoder switches to token-by-token prefill for internal trunk traces. The EdgeInstant-only filters preserve normal prefill batches. Compare wall times with tracing off. HTTP requests run with compute diagnostics and without parity tracing.

`check.py` checks the requested backends, input IDs, generation, rendered replies and per-option probabilities. It prints a dash for unmeasured cells and exits nonzero on failures. Add `--require-all` to reject missing cells too. The grouped smoke uses `--jev-multi`, `/v1/jev/grouped`, `/v1/jev/image_grouped`, `/v1/jev/audio_grouped` and `/v1/jev/video_grouped`. The checker compares the grouped choices and per-option probabilities separately from the five main columns. The full traces can contain prompt content and stay under `target/`.

For the longer answer check, run both `reference.py` and `validate.py` with `--tokens 12` and fresh output paths. Use the corresponding same-format reference JSON as the fourth argument to `validate.py`.

## Speech transcription

Use a separate folder so the spoken recording can replace the sinusoid without changing the main matrix. The test below uses the macOS Samantha voice. Voice versions can differ across machines. Compare both implementations with the same WAV file.

```sh
S="$W/speech"
mkdir -p "$S"
say -v Samantha -r 145 -o "$S/numbers.aiff" 'One, two, three, four, five.'
ffmpeg -i "$S/numbers.aiff" -ar 16000 -ac 1 -c:a pcm_s16le "$S/tone.wav"
python "$O/reference.py" "$SRC" "$S" "$S/oracle" --auto --tokens 24 --kinds audio \
  --audio-prompt 'Transcribe this audio.' --gguf "$G/edgeinstant-q8_0.gguf"
python "$O/validate.py" "$B" "$S" "$S/measure" "$S/oracle/edgeinstant-q8_0.json" \
  "$G/edgeinstant-q8_0.gguf" --kinds audio --compute cpu --tokens 24 \
  --routes cli-chat http-chat http-stream
python "$O/check.py" "$S/oracle" "$S/measure"
```

## Audio projection

```sh
RMI_PARITY_TRACE="$W/long.jsonl" RMI_PARITY_FILTER=edgeinstant.audio "$B/rust-model-inference" \
  --model "$G/edgeinstant-q8_0.gguf" --mmproj "$G/edgeinstant-mmproj.gguf" \
  --compute cpu --threads 4 --max-context 512 --max-tokens 1 --temp 0 \
  --audio "$W/fixtures/long.wav" --prompt 'Is there a sound?'
python "$O/projector.py" "$SRC" \
  "$W/fixtures/tone.wav" "$W/measure/edgeinstant-q8_0-cpu/audio.jsonl.edgeinstant.audio.f32" \
  "$W/fixtures/long.wav" "$W/long.jsonl.edgeinstant.audio.f32"
```

The hook reads the official FP32 aligner output before casting into the Thinker. See [validation](validation.md) for thresholds, measured coverage and limitations.

## JEV label scores

To compare JEV with the official model, capture the four CLI prompts in a fresh directory. The prompt template is independent of weight storage. The script reconstructs the repository's A/B choice task through the official processor, checks all prompt IDs including media spans, and normalizes only the two letter logits. It also runs the unmodified checkpoint before installing the independently decoded matrices.

```sh
J="$W/jev-probe"
mkdir -p "$J"
RMI_PARITY_TRACE="$J/choice.jsonl" RMI_PARITY_FILTER=edgeinstant.input \
  python "$O/validate.py" "$B" "$W/fixtures" "$J" "$W/oracle/source.json" \
    "$G/edgeinstant-q4_k.gguf" --compute cpu --routes cli-jev
python -m tools.oracle.edgeinstant.choices "$SRC" "$W/fixtures" "$J/choice.jsonl" \
  "$J/probabilities.json" --gguf "$G"/edgeinstant-q*.gguf
python "$O/check.py" "$W/oracle" "$W/measure" --require-all --choices "$J/probabilities.json"
```

With `--choices` the selected labels must match the reference. Probability differences between backends are recorded separately from mismatches between CLI and HTTP on the same backend.

## Half precision KV

Use the same fixtures, oracle files and probabilities in a separate directory. A results directory cannot mix cache formats. This changes dense attention storage. Recurrent convolution and SSM state remain F32.

```sh
python "$O/validate.py" "$B" "$W/fixtures" "$W/half" "$W/oracle/source.json" \
  "$G/edgeinstant-bf16.gguf" "$G/edgeinstant-f16.gguf" "$G/edgeinstant-f32.gguf" \
  "$G"/edgeinstant-q*.gguf --kv-cache f16
python "$O/check.py" "$W/oracle" "$W/half" --choices "$J/probabilities.json" --require-all
```

Compare the complete logits for the same weights and input using the traces
from the two directories. For the Q8_0 fixtures, require identical input and
greedy token IDs, relative RMSE at most 0.04, and maximum absolute logit error
at most 0.5 for text and image or 0.65 for audio. The audio fixture already
had a larger error before the KV reduction correction (see [validation.md](validation.md)).
F16 storage rounds K and V, and device kernels have different floating-point
reduction orders, so these are tolerance-based comparisons.

```sh
for mode in cpu vulkan; do
  for kind in text image; do
    python "$O/compare_kv.py" "$W/measure/edgeinstant-q8_0-$mode/$kind.jsonl" \
      "$W/half/edgeinstant-q8_0-$mode/$kind.jsonl" \
      --max-abs 0.5 --max-relative-rmse 0.04
  done
  python "$O/compare_kv.py" "$W/measure/edgeinstant-q8_0-$mode/audio.jsonl" \
    "$W/half/edgeinstant-q8_0-$mode/audio.jsonl" \
    --max-abs 0.65 --max-relative-rmse 0.04
done
```

For the text-only BF16 and Q4_K regression, use both storage formats and
compare same-format CPU/Vulkan traces as well. The max-absolute / relative
RMSE limits are 0.15 / 0.015 and 0.85 / 0.06 respectively. See
[validation.md](validation.md) for the measured baseline and the audio
CPU/Vulkan limits.

The shared Qwen3.5 CPU regression exercises dense and selected rows with
exactly representable values on both sides of the 256-score boundary. The
synthetic logit tests compare F32 and F16 storage through prefill and decode,
including a full resident session on an accelerator. Two operator tests bind
the Vulkan device directly, checking packed cache writes and padded attention
across the 256-score boundary, as well as the packed online-attention kernel
above 4096 tokens. The Vulkan CI job runs the operator tests on Lavapipe.

```sh
cargo test --locked --profile release-fast --lib qwen35_half_kv
cargo test --locked --profile release-fast --features vulkan --lib \
  qwen35_half_kv_logits_match_cpu_and_f32_on_device -- --ignored --test-threads=1
cargo test --locked --profile release-fast --features vulkan --lib \
  qwen35_half_kv_attention_matches_padded_cpu_on_device -- --ignored --test-threads=1
cargo test --locked --profile release-fast --features vulkan --lib \
  qwen35_online_attention_respects_cache_layer_causal_rows_and_gate -- --ignored --test-threads=1
```

## Talker, codec and duplex decisions

Use the pinned upstream Python repository for the reference only. Set `UPSTREAM` to its local checkout. Review the repository and snapshot before loading the Python modules. Use the 16 kHz recording from the speech transcription check above. Set `PYTHONPATH` to the repository root or invoke the scripts as modules.

```sh
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = ce60d86f8f25127a1659fc9dfb05f5825c7750f4
cp "$S/tone.wav" "$W/fixtures/spoken.wav"
export EDGEINSTANT_REFERENCE="$W/voice-ref"
export EDGEINSTANT_GGUF="$G/edgeinstant-bf16.gguf"
export EDGEINSTANT_MMPROJ="$G/edgeinstant-mmproj.gguf"
export EDGEINSTANT_VOICE="$G/edgeinstant-voice.gguf"
python -m tools.oracle.edgeinstant.live_reference "$SRC" "$UPSTREAM" \
  "$W/fixtures/spoken.wav" "$EDGEINSTANT_REFERENCE"
python -m tools.oracle.edgeinstant.voice_reference "$SRC" "$UPSTREAM" \
  "$EDGEINSTANT_REFERENCE" --conditioning "$EDGEINSTANT_REFERENCE/conditioning.f32"
EDGEINSTANT_GPU=1 cargo test --release --locked --features vulkan,parity-trace --lib \
  edgeinstant::probes -- --ignored --test-threads 1 --nocapture
```

Omit both GPU variables for CPU only. Set `EDGEINSTANT_GPU=1` for all three microphone backends and the default CPU speech probes. Set both `EDGEINSTANT_GPU=1` and `EDGEINSTANT_PROBE_GPU=1` to run the fixed Talker, codec and head comparisons on Vulkan as well as the Auto and strict Vulkan microphone probes. The probes check the F32 heads with fixed inputs and also run the real microphone, acoustic encoder and dialogue prefix for both KV formats. The prompted utterance checks all codes, completed-token offsets, EOS and audio. See [gates and limitations](voice.md).

The loopback client additionally requires the Python `websockets` package with its synchronous client. Use fresh output directories. The CLI will refuse to overwrite generated files. The default run checks CLI synthesis and spoken answers, WAV versus streaming PCM, an overlapping microphone frame, ACK, cancellation, stale events, a second answer and final playback. Supplying fixtures adds audio and video answer checks. The separate stdio run sends the recorded speech in microphone frames and waits for an automatic decision.

```sh
python "$O/check_voice.py" "$B" "$G/edgeinstant-q8_0.gguf" "$W/voice-cpu" \
  --compute cpu --kv-cache f16 --fixtures "$W/fixtures"
python "$O/check_voice.py" "$B" "$G/edgeinstant-q8_0.gguf" "$W/duplex" \
  --compute vulkan --kv-cache f16 --only stdio --fixtures "$W/fixtures"
```

To distinguish Thinker feature error from a change in the subsequent discrete code sequence, replay the exact two conditioning rows of the greedy `Hello.` request through the Python Talker and streaming codec. Compare the WAV against that reference. Keep the original full-model reference for a separate comparison.

```sh
V="$W/voice-vulkan"
python "$O/check_voice.py" "$B" "$G/edgeinstant-q8_0.gguf" "$V" \
  --compute vulkan --kv-cache f16 --trace --only cli
cat "$V/trace.edgeinstant.voice_feature.f32" "$V/trace.edgeinstant.voice_feature.1.f32" \
  > "$V/conditioning.f32"
python -m tools.oracle.edgeinstant.voice_reference "$SRC" "$UPSTREAM" "$V" \
  --conditioning "$V/conditioning.f32" --wav "$V/read.wav"
```

Run `python -m tools.oracle.edgeinstant.kv_stats "$W/measure" "$W/half"` after checking both matrices. The paired report requires matching inputs, greedy sequences and choices. It reports maximum changes in selected logits and probabilities for each precision and backend. Use `--formats q8_0` for a single storage format.

For a clocked microphone test replace `--only stdio` above with `--only paced` and use a fresh directory. This sends a warm-up frame, clears the acoustic window, sends the recording plus silence every 160 ms and checks that the reported frame counts account for the entire input. It adds up to two silence frames after draining the queue to allow two consecutive endpoint observations.

For a sampled Chinese utterance, keep the published sampling policy and fix the Rust seed to 42. This check compares CLI output against the HTTP service using the same weights and sampler. The transcription is a smoke check on one short utterance.

```sh
python "$O/check_voice.py" "$B" "$G/edgeinstant-q8_0.gguf" "$W/sampled" \
  --compute cpu --kv-cache f16 --only sampled
"$B/rust-model-inference" --model "$G/edgeinstant-q8_0.gguf" --mmproj "$G/edgeinstant-mmproj.gguf" \
  --audio "$W/sampled/zh.wav" --prompt 'Transcribe this audio.' --temp 0 \
  --kv-cache f16 --max-tokens 38 --threads 4 --compute cpu
```


### Resident decoders and streaming projections

Use a single server for the cold prompt, streaming repetition, a different prompt and the original prompt again. The last two calls must reuse both the device decoder and the fixed silence prefix. The check compares PCM samples exactly across equal greedy requests and requires zero additional static upload bytes. It does not apply the prefix to replies.

```sh
for fmt in bf16 q8_0; do
  python3 tools/oracle/edgeinstant/check_voice.py "$B" "$G/edgeinstant-$fmt.gguf" \
    "$W/residency-$fmt" --only http --compute vulkan --kv-cache f16 --residency
done
cargo test --locked --features vulkan --lib streaming_bf16_handles -- --ignored --nocapture
cargo test --locked --lib trimmed_mel_tests
```

The device test covers three projections with unequal widths, padded input and output strides, activation rounding and 1, 7, 8 and 35 rows. The rolling mel tests compare the raw and normalized columns bitwise. See [the M4 runs](streaming.md) for backend choices, upstream errors, timings and playback stalls.

### Apple MPS reference

Use the local checkout and F32 probes generated above. Run one process at a time. The first command waits for device completion at the measured boundaries, including the first audio chunk. The second also waits between stages to match the instrumented profile. Both use four CPU threads, BF16 on MPS, greedy speech and the original upstream runtime. These probes time model computations and do not run concurrent capture and playback.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python "$O/mps_clock.py" "$SRC" "$UPSTREAM" \
  "$EDGEINSTANT_REFERENCE" "$W/mps.json"
PYTORCH_ENABLE_MPS_FALLBACK=0 python "$O/mps_clock.py" "$SRC" "$UPSTREAM" \
  "$EDGEINSTANT_REFERENCE" "$W/mps-stages.json" --stage-sync
```

Each series excludes one warm-up. Compare the eight microphone calls to `duplex_clock.py --serial 9` below. Compare the three candidate calls and four utterances to the resident candidate and warm utterance lines of the Vulkan probes. For the HTTP read comparison, keep the Rust server running, issue four greedy streaming `Hello.` requests to `/v1/audio/speech` using PCM, and time the first 3,840 bytes and the complete body. Retain the cold request separately. Use the same device policy, KV type, context capacity and prompt batch size throughout a series.

### Concurrent capture and playback

Run the following on a quiet machine. Leave parity and compute tracing unset for timings. The client warms up one microphone window, commits manually, then starts replaying the recording when the first PCM frame arrives. It feeds 2,560 samples every 160 ms and acknowledges each 1,920-sample output only after 80 ms of simulated playback. It verifies sequence numbers, the amount of audio played and every microphone state including the backlog after playback. During an underrun, the client reports that playback is inactive. The recording is padded with silence if needed. No audio devices are opened.

```sh
python "$O/duplex_clock.py" "$B" "$G/edgeinstant-q8_0.gguf" "$W/fixtures/spoken.wav" \
  --compute vulkan --kv-cache f16
```

Pass `--serial 9` instead to send only the first nine microphone frames and wait for each reply. The median excludes the first call. Run again in a separate process with `RMI_COMPUTE_TRACE=1` to check deltas between consecutive `state_head` counters. Stop other benchmarks before comparing timings.

Use `--capture-frames 6` for a bounded 960 ms recording. The default keeps recording until playback ends. A full manual queue is an error. The first PCM interval includes reply setup, excluding microphone warm-up. Playback stalls are measured with no initial playback buffer. `states_over_160ms` counts microphone observations that arrived after the next input deadline. `gaps_over_80ms` counts long PCM intervals. A burst can build a playback buffer, so check `playback_stall_s` independently. Serial replay reports `warm_states_over_160ms` after excluding the cold first observation. For the automatic endpoint policy, run `check_voice.py --only paced` separately. State events there may cover several frames.

### Additional alignment checks

For a voiced window with an empty history, run the following for each Thinker GGUF and both KV formats. The fixture starts 1 s into `spoken.wav` and spans 160 ms. Compare the eight probabilities in `window.json` at matching weight and KV formats. Check the top class over the first six scores, a CPU versus Vulkan maximum absolute difference below 0.02 and an Auto versus Vulkan difference below 0.0001 when Auto selects the device. Check the actual backends of `audio_tower`, `feature_window` and `state_head` in the trace.

```sh
for mode in cpu auto vulkan; do
  for kv in f16 f32; do
    RMI_COMPUTE_TRACE=1 python "$O/check_voice.py" "$B" "$G/edgeinstant-q8_0.gguf" \
      "$W/window-q8_0-$mode-$kv" --compute "$mode" --kv-cache "$kv" \
      --fixtures "$W/fixtures" --only window
  done
done
```

Generate a separate reference for the codec KV ring, which wraps at frame 72. This checks both whole-wave and streaming upstream decoders. Omit `EDGEINSTANT_PROBE_GPU` to repeat on CPU.

```sh
python -m tools.oracle.edgeinstant.voice_reference "$SRC" "$UPSTREAM" "$W/ring" --codec-frames 80
EDGEINSTANT_REFERENCE="$W/ring" EDGEINSTANT_PROBE_GPU=1 \
  cargo test --locked --profile release-fast --features vulkan,parity-trace --lib \
  edgeinstant::probes::voice_against_reference -- --ignored --nocapture
```
