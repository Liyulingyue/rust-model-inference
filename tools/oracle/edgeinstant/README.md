# Reproducing EdgeIn-Omni-2B Thinker checks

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

Pass one or more Thinker GGUFs to `validate.py`. The default runs four fixtures against CLI generation, CLI JEV, HTTP JSON, HTTP SSE and HTTP JEV on CPU, Auto and Vulkan. Use `--compute`, `--routes` and `--kinds` to select specific cells. Use an empty output directory for a new build, or pass `--force` to replace cached results. The harness starts a local server on port 19652 by default. CLI generation captures input IDs and logits through the opt-in parity feature. The shared Vulkan decoder switches to token-by-token prefill while tracing. Compare wall times with tracing off. HTTP requests run with compute diagnostics and without parity tracing.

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
