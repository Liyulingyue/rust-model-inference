# MiniCPM-o 4.5 / 5.5 fixtures

Measured 2026-12-26–27 and rechecked 2026-12-29 for 4.5, and 2027-01-01 for 5.5, on Apple M3 Max, macOS 27.3 arm64. Revision-specific results are in [validation](validation.md); the 4.5 entry-point measurements are in [entry points](entrypoints.md).

Reproduction uses the same quantized language weights and the same F16 projectors on both sides. Keep the Python/C++ references outside the runtime. See [validation](validation.md) for acceptance criteria, raw measurements and limits, and the [usage guide](../../../docs/develop/MINICPMO.md) for the CLI and HTTP.

## MiniCPM-o 5.5

5.5 is the `qwen35moe` + `minicpmo5` + `causal_hift` model. The two source repositories are [OpenBMB/MiniCPM-o-5_5](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-5_5) and [OpenBMB/MiniCPM-o-5_5-GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-GGUF). The validated language file is Q4_K_M at revision `71d5672675cf656431ee4866001a28cf3b3e605d`; the source files and GGUF hashes are in [pins.json](pins.json) under the `5_5/` prefix. Q8_0, F16 and BF16 were not downloaded or verified. There is no `reference.gguf`: 5.5 does not support acoustic cloning, and `--ref-audio` in duplex is language context only.

```sh
M=models/MiniCPM-o-5_5-GGUF
modelscope download --model OpenBMB/MiniCPM-o-5_5-GGUF \
  MiniCPM-o-5_5-Q4_K_M.gguf \
  vision/MiniCPM-o-5_5-vision-F16.gguf \
  audio/MiniCPM-o-5_5-audio-F16.gguf \
  tts/MiniCPM-o-5_5-tts-F16.gguf \
  token2wav-gguf/encoder.gguf token2wav-gguf/flow_extra.gguf \
  token2wav-gguf/flow_matching.gguf token2wav-gguf/prompt_cache.gguf \
  token2wav-gguf/causal_hift.gguf --local_dir "$M"
export MINICPMO_LLM="$M/MiniCPM-o-5_5-Q4_K_M.gguf"
export MINICPMO_VISION="$M/vision/MiniCPM-o-5_5-vision-F16.gguf"
export MINICPMO_AUDIO="$M/audio/MiniCPM-o-5_5-audio-F16.gguf"
export MINICPMO_TTS="$M/tts/MiniCPM-o-5_5-tts-F16.gguf"
export MINICPMO_TOKEN2WAV="$M/token2wav-gguf"
```

The fixed language/vision/audio Oracle is OpenBMB/llama.cpp-omni at commit `de250a94fbeb31711891e702b12963002bf676a7`. The 5.5 tests check the exact 26-token prompt and greedy IDs, then compare the 8×8×2048 vision projection and the 32×2048 audio projection using the pinned feature dumps. The offline audio path follows the official 1.0 s (50-frame) chunked-attention contract and is not claimed to be value-identical to llama.cpp-omni's full-attention audio path. Streaming microphone attention follows the official streaming path.

For the Q4_K_M performance comparison, use 8 threads, context 512, F16 KV and the same 26-token prompt with 14 generated tokens. `RMI_COMPUTE_TRACE=1` reports `backend=Vulkan`, `device_upload_fallbacks=0`, and the static upload counters; on Apple unified memory the language-only path imports the read-only GGUF pages and reports 464 uploads / 96,784,960 bytes (warm-up session initialization about 0.44 s). `RMI_SCALAR=1` forces the scalar reference path for comparison, and `RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=0` selects the staged Q4_K cooperative kernel. The measured CPU/Auto/Vulkan and llama.cpp CPU/Metal results are in [validation](validation.md#same-load-cpu-vulkan-and-reference-comparison) and [performance.json](performance.json).

```sh
export MINICPMO_IMAGE=/tmp/o55-red.png
export MINICPMO_VISION_ORACLE=/tmp/o55-vision-oracle.bin
export MINICPMO_WAV=/tmp/o55-question16-32.wav
export MINICPMO_AUDIO_F32=/tmp/o55-audio-py32.f32
cargo test --locked --profile release-fast --lib \
  minicpmo::runtime55::tests::prompt_and_greedy_match_official_v55 \
  -- --ignored --nocapture
cargo test --locked --profile release-fast --lib \
  minicpmo::runtime55::tests::vision_frame_matches_oracle_v55 \
  -- --ignored --nocapture
cargo test --locked --profile release-fast --lib \
  minicpmo::audio::tests::audio_projection_matches_oracle_v55 \
  -- --ignored --nocapture
```

Use the 3.2 s `o55-question16-32.wav` fixture for the 32-row audio oracle. A 3.12 s file produces 31 pooled rows and fails the shape assertion even when the projection is correct.

For the CLI matrix, build the existing binaries with Vulkan enabled and run the same commands under `cpu`, `auto`, and `vulkan`:

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
CLI=target/release-fast/rust-model-inference
"$CLI" --model "$MINICPMO_LLM" --threads 8 --max-context 512 \
  --compute cpu --prompt '写出前五个质数。' --temp 0 --max-tokens 32
"$CLI" --model "$MINICPMO_LLM" --mmproj "$MINICPMO_VISION" \
  --threads 8 --max-context 512 --compute cpu --image /tmp/o55-red.png \
  --prompt 'What color is this image? Answer with one word.' --temp 0 --max-tokens 8
"$CLI" --model "$MINICPMO_LLM" --mmproj "$MINICPMO_VISION" \
  --audio-mmproj "$MINICPMO_AUDIO" --threads 8 --max-context 512 \
  --compute cpu --audio "$MINICPMO_WAV" --prompt '逐字转录。' --temp 0 --max-tokens 32
"$CLI" --model "$MINICPMO_LLM" --tts-model "$MINICPMO_TTS" \
  --tts-mmproj "$MINICPMO_TOKEN2WAV" --threads 8 --compute cpu --tts \
  --prompt 'The little red train arrived at the station.' --temp 0 --seed 17 \
  --max-tokens 96 --out /tmp/o55-tts.wav
```

The duplex path uses `--audio-mmproj`, `--tts-model`, `--tts-mmproj` and (for a camera frame) `--mmproj`; the 5.5 T2W streaming boundary follows llama.cpp-omni O5 (first-block force-flush 10, otherwise 28; no 3×4218 silence prefix, `short_turn_pad` or seam notch), which differs from the default HF `cap_duplex.py` policy. See [the 5.5 validation section](validation.md#minicpm-o-55) for the measured matrix, CPU/Auto/Vulkan timings, HTTP/WebSocket smoke results and the lossy-path limits. The 4.5 instructions below remain the reference for 4.5 components, voice cloning and the 4.5 entry-point measurements.

## Components

The language model lives in the base directory, with separate `vision/` and `audio/` subdirectories. [pins.json](pins.json) records SHA-256, byte length and per-file ModelScope revision. The two source repositories are [OpenBMB/MiniCPM-o-4_5](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5) and [OpenBMB/MiniCPM-o-4_5-GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-GGUF). The Python source is used to inspect the architecture. Inference takes the GGUF components.

```sh
M=models/MiniCPM-o-4_5-GGUF
modelscope download --model OpenBMB/MiniCPM-o-4_5-GGUF \
  MiniCPM-o-4_5-Q4_K_M.gguf MiniCPM-o-4_5-Q8_0.gguf \
  vision/MiniCPM-o-4_5-vision-F16.gguf audio/MiniCPM-o-4_5-audio-F16.gguf \
  --local_dir "$M"
export MINICPMO_LLM="$M/MiniCPM-o-4_5-Q4_K_M.gguf"
export MINICPMO_VISION="$M/vision/MiniCPM-o-4_5-vision-F16.gguf"
export MINICPMO_AUDIO="$M/audio/MiniCPM-o-4_5-audio-F16.gguf"
```

## Language and vision references

Point `LLAMA` at llama.cpp commit `7d7f0287530bc8981690f361d8c1627dbae1c99a`, with an existing CPU build at `B`. The language reference renders the non-thinking suffix explicitly. The ignored Rust test checks the prompt IDs against `--verbose-prompt` before checking the greedy continuation. The vision fixture calls mtmd on one 448×448 solid red RGB tile, without generation. The C++ helper stays in the oracle directory and is never linked into Rust.

```sh
B="$LLAMA/build/bin"
P=$'<|im_start|>user\nList the first five prime numbers separated by commas. No other text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
"$B/llama-completion" -m "$MINICPMO_LLM" -ngl 0 -t 8 -c 512 -n 14 -no-cnv \
  --no-warmup --temp 0 --verbose-prompt -p "$P"

c++ -std=c++17 -I "$LLAMA/include" -I "$LLAMA/ggml/include" -I "$LLAMA/tools/mtmd" \
  tools/oracle/minicpmo/vision.cpp -L "$B" -Wl,-rpath,"$B" \
  -lmtmd -lllama -lggml -lggml-base -o /tmp/cpmo-vision
export MINICPMO_RED_F32=/tmp/cpmo-red.f32
/tmp/cpmo-vision "$MINICPMO_LLM" "$MINICPMO_VISION" "$MINICPMO_RED_F32"
```

## Audio reference

Use a mono PCM16 WAV at 16 kHz. The measured sample was synthesized locally with macOS Samantha. The independent checker uses GGUFReader, NumPy and PyTorch CPU in a separate process. It implements the official `MiniCPMO.get_audio_embedding` contract, including the mask from `subsequent_chunk_mask`, the projector and the five-row average pool. The checkpoint's own filter bank supplies the mel coefficients. For other hosts a different recording works when the reference and native test both use that recording.

```sh
say -v Samantha -o /tmp/cpmo-other.aiff 'Today is Tuesday. The yellow umbrella costs seven dollars.'
export MINICPMO_WAV=/tmp/cpmo-other.wav
ffmpeg -v error -y -i /tmp/cpmo-other.aiff -ar 16000 -ac 1 "$MINICPMO_WAV"
export MINICPMO_AUDIO_F32=/tmp/cpmo-audio.f32
PYTHONPATH="$LLAMA/gguf-py" python3 tools/oracle/minicpmo/audio.py \
  "$MINICPMO_AUDIO" "$MINICPMO_WAV" "$MINICPMO_AUDIO_F32"
```

Create the PNG used by the entry-point tests and a single-color video.

```sh
ffmpeg -v error -y -f lavfi -i 'color=red:size=448x448,format=rgb24' -frames:v 1 red.png
ffmpeg -v error -y -loop 1 -i red.png -t 0.6 -c:v libx264 -pix_fmt yuv420p red.mp4
```

## Speech and streaming fixtures

Follow the [speech setup](../../../docs/develop/MINICPMO.md#朗读语音回答与音色复刻) to get the GGUF speech bundle, original tokenizer configuration and two ONNX files and to create `reference.gguf`. Only the oracle also needs the fourth original shard and the two PyTorch checkpoints. Use one fixture directory per language precision. Reuse the WAV and red tile above.

These offline references used Python 3.12, NumPy 2.5.3, torch and torchaudio 2.9.1, transformers 5.19.0, safetensors 0.8.0, ONNX 1.18, ONNX Runtime 1.21, librosa 0.10.2.post1, soundfile 0.14 and websockets 17.4. The Step-Audio modules come from the unpacked `minicpmo-utils==1.0.6` sdist (SHA-256 `3b35de45a46db449079d96fc96723df4151ab8db319888016edfd9475f9406c3`). Put its `src` directory on `PYTHONPATH` ahead of any other copy. The scripts import the individual Torch layers without initializing the CUDA service. They do not load the complete remote-code model.

```bash
O=tools/oracle/minicpmo
S=models/MiniCPM-o-4_5
W="$M/token2wav-gguf"
export PYTHONPATH="$LLAMA/gguf-py:$PYTHONPATH"
modelscope download --model OpenBMB/MiniCPM-o-4_5 \
  model-00004-of-00004.safetensors assets/token2wav/flow.pt assets/token2wav/hift.pt \
  --local_dir "$S"

c++ -std=c++17 -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
  "$O/duplex.cpp" -L "$B" -Wl,-rpath,"$B" -lllama -lggml -lggml-base -o /tmp/cpmo-duplex
export MINICPMO_SPEECH="$M"
export MINICPMO_FIXTURES="$(mktemp -d)"
D="$MINICPMO_FIXTURES"
export MINICPMO_STREAM_F32="$D/stream.f32"
python3 "$O/audio.py" "$MINICPMO_AUDIO" "$MINICPMO_WAV" "$MINICPMO_STREAM_F32" --streaming
/tmp/cpmo-duplex "$MINICPMO_LLM" --speech "$D/hidden.f32"
python3 "$O/speech.py" "$M" "$S" "$D" --llm-hidden "$D/hidden.f32"
python3 "$O/speech.py" "$M" "$S" "$D"
python3 "$O/speech.py" "$M" "$S" "$D" --reference "$MINICPMO_WAV"
```

The first speech comparison supplies the independently computed final language rows. The talker consumes the four spoken tokens once as a reading and in two groups in duplex mode. The second uses known codes and exports a fixed noise bank, streaming cache transitions, excitation, individual waveform and four overlapping chunks. After cropping, the fourth chunk reads the first 16 noise frames of the third chunk again. The third comparison exports the ONNX speaker vector, S3 values before ternary quantization (`s3_digits`), packed IDs and the first acoustic chunk after priming a new voice. The shipped GGUF prompt has five Euler steps. The reference uses five for both cache types.

## Run comparisons

```bash
cargo test --release --locked --lib minicpmo -- --include-ignored --nocapture --test-threads=1
for mode in cpu auto vulkan; do
  MINICPMO_COMPUTE="$mode" RMI_COMPUTE_TRACE=1 cargo test --release --locked \
    --features vulkan --lib minicpmo -- --include-ignored --nocapture --test-threads=1
done
```

Repeat the language and speaker-head comparison after replacing `MINICPMO_LLM` with `"$M/MiniCPM-o-4_5-Q8_0.gguf"` and regenerating the two hidden-state commands above. `MINICPMO_COMPUTE` selects the backend for speech, streaming and the offline vision and Whisper projections. The standalone language oracle uses CPU. For a same-input cross-check set `MINICPMO_HIDDEN_OUT="$D/rust.f32"` on `spoken_rows_against_llama_cpp`, run `speech.py` with a fresh output directory and `--llm-hidden "$D/rust.f32"`, then point `MINICPMO_FIXTURES` at that directory for `talker_oracle` only. Keep the independent language reference separate.

To assess an alternative reference precision, copy or link the other files in `$W` into a new component directory, then use that directory for `--tts-mmproj`. Run the reference and clone tests against the matching dequantized ONNX graph.

```bash
for typ in f16 bf16 q8_0 q4_k q5_k q6_k; do
  component="reference-$(printf '%s' "$typ" | tr '[:lower:]' '[:upper:]')"
  r="$M/$component"
  mkdir -p "$r"
  for name in encoder.gguf flow_extra.gguf flow_matching.gguf hifigan2.gguf prompt_cache.gguf tokenizer_config.json; do
    test -e "$r/$name" || ln -s "../token2wav-gguf/$name" "$r/$name"
  done
  python3 tools/converter/minicpmo/reference.py "$S/assets/token2wav" "$r/reference.gguf" --outtype "$typ"
  python3 "$O/speech.py" "$M" "$S" "$D/$typ" --reference "$MINICPMO_WAV" --packed-reference "$r/reference.gguf"
  for mode in cpu auto vulkan; do
    MINICPMO_COMPUTE="$mode" MINICPMO_REFERENCE="$component/reference.gguf" MINICPMO_FIXTURES="$D/$typ" \
      cargo test --release --locked --features vulkan --lib -- --include-ignored \
      --test-threads=1 --nocapture voice_reference_oracle cloned_prompt_oracle
  done
done
```

Check the duration limits and a length that does not divide evenly into hops. Run the following with a 16 kHz mono source, using a fresh output directory per length.

```bash
for samples in 8000 17023 160000; do
  d="$D/length-$samples"
  mkdir -p "$d"
  ffmpeg -v error -stream_loop -1 -i "$MINICPMO_WAV" -af "atrim=end_sample=$samples" -c:a pcm_s16le "$d/source.wav"
  python3 "$O/speech.py" "$M" "$S" "$d" --reference "$d/source.wav"
  for mode in cpu auto vulkan; do
    MINICPMO_COMPUTE="$mode" MINICPMO_WAV="$d/source.wav" MINICPMO_FIXTURES="$d" \
      cargo test --release --locked --features vulkan --lib -- --include-ignored \
      --test-threads=1 --nocapture voice_reference_oracle cloned_prompt_oracle
  done
done
```

Use two different, authorized recordings A and B to synthesize the same sentence with seed 17 and temperature 0.8. Recording A is the Samantha sample above. The second sample is a separate local synthesis.

```bash
say -v Daniel -o "$D/second.aiff" 'Please read the next paragraph with care. It contains an important message.'
ffmpeg -v error -i "$D/second.aiff" -ar 16000 -ac 1 "$D/second.wav"
# Run the reading command below separately with each file as --ref-audio.
python3 "$O/speech.py" "$M" "$S" "$D" --speakers "$MINICPMO_WAV" "$D/second.wav" clone-a.wav clone-b.wav
```

Each row of the resulting matrix must favor its own reference. Check the spoken content separately. For a short free-running comparison, reuse the exported language rows. This command renders “Hello, world!” with greedy decoding, a 96-code budget and two different minimum lengths. The Rust short-input policy uses 20 for these four text tokens. The original minimum is 50.

```bash
python3 "$O/speech.py" "$M" "$S" "$D/reading" --llm-hidden "$D/hidden.f32" --reading
for file in "$D"/reading/reading-*.wav; do
  target/release/rust-model-inference --model "$M/MiniCPM-o-4_5-Q4_K_M.gguf" \
    --compute cpu --threads 8 --max-context 512 --mmproj "$MINICPMO_VISION" \
    --audio-mmproj "$MINICPMO_AUDIO" --audio "$file" --temp 0 --max-tokens 40 \
    --prompt 'Please transcribe this English speech verbatim.'
done
```

Run the same transcription on the CLI and HTTP readings. This is a content smoke test with the same family of models. Use the fixed-code, shared-noise tests above for waveform error.

### Speech entry points

Keep seed 17, speech temperature 0.8, 96 speech codes, eight threads and a 512-token context. The language files, compute policies and component directories are those in the tables in [validation](validation.md). Use a fresh output path for each invocation. Omit `--ref-audio` and `reference_audio` to select the default voice.

```bash
T="$M/tts/MiniCPM-o-4_5-tts-F16.gguf"
args=(--model "$MINICPMO_LLM" --threads 8 --compute cpu --max-context 512
      --mmproj "$MINICPMO_VISION" --audio-mmproj "$MINICPMO_AUDIO"
      --tts-model "$T" --tts-mmproj "$W")
target/release/rust-model-inference "${args[@]}" --seed 17 --temp 0.8 --max-tokens 96 \
  --tts --prompt 'The little red train arrived at the station.' --ref-audio "$MINICPMO_WAV" --out "$D/read.wav"
target/release/rust-model-inference "${args[@]}" --seed 17 --temp 0 --max-tokens 24 \
  --audio "$MINICPMO_WAV" --prompt 'Transcribe the speech in English.' --out "$D/reply.wav"
target/release/rust-model-server "${args[@]}" --host 127.0.0.1 --port 8080
```

Send `POST /v1/audio/speech` with `{"input":"The little red train arrived at the station.","seed":17,"temperature":0.8,"max_tokens":96,"reference_audio":"<base64 WAV>"}`. Repeat with `"stream":true,"response_format":"pcm"`. Strip the WAV header from the regular response and compare the mono PCM at 24000 Hz. For answers, use `POST /v1/audio/chat` with `{"prompt":"Transcribe the speech in English.","audio":"<base64 WAV>","output_audio":true,"temperature":0,"max_tokens":24,"seed":17}`. In SSE mode concatenate the audio events in order and compare with the regular response. See the [request examples](../../../docs/develop/MINICPMO.md#http-示例) for text and images.

For a repeatable comparison, write the two JSON requests above to `read.json` and `reply.json`, filling in the Base64 from the same WAV. The following commands use jq to set streaming fields locally and keep the Base64 out of shell arguments.

```bash
url=http://127.0.0.1:8080/v1/audio
post() {
  curl -fsS -H 'Content-Type: application/json' --data-binary @- "$url/$1"
}
post speech < read.json > "$D/http.wav"
jq '.stream=true | .response_format="pcm"' read.json | post speech > "$D/http.pcm"
post chat < reply.json > "$D/http.json"
jq '.stream=true' reply.json | post chat > "$D/http.sse"
python3 "$O/compare.py" "$D/read.wav" "$D/http.wav" "$D/http.pcm"
python3 "$O/compare.py" "$D/reply.wav" "$D/http.json" "$D/http.sse"
```

The checker requires matching text, IDs, sample counts and speech-code counts between JSON and SSE. It checks PCM relative L2 only between invocations with identical weights, policy, seed and input. Re-run the same check with `Say hello in English.` as the text-only prompt and `Name the color in one word.` with the red tile or clip. Use a limit of 24 text tokens, or 12 for video. For a greedy reading use `Hello, world!`, temperature zero and a limit of 96 codes.

#### Check a short spoken answer

An answer with a single ID exposes unwanted continuation when only the text decoder is greedy. Capture the normalized row **after** the word. Use the red PNG above and the Q8_0 or Q4_K_M language GGUF. The answer is `Red` (ID 6033). Check the spoken content as well as its length.

```bash
cargo build --release --locked --features parity-trace --bin rust-model-inference
RMI_PARITY_TRACE="$D/word.trace" RMI_PARITY_FILTER=result_norm \
  target/release/rust-model-inference "${args[@]}" --image red.png --temp 0 --seed 17 \
  --prompt 'Name the color in one word.' --max-tokens 24 --out "$D/word.wav" > "$D/word.txt"
test "$(cat "$D/word.txt")" = Red
row=$(tail -1 "$D/word.trace" | jq -r .binary_path)
python3 "$O/speech.py" "$M" "$S" "$D/word" --llm-hidden "$row" --reading 6033
python3 - "$D/word.wav" "$D/word/reading-5.wav" <<'PY'
import sys, wave
frames = []
for path in sys.argv[1:]:
    with wave.open(path) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
        frames.append(w.getnframes())
assert 0 < frames[0] < 96 * 960 and abs(frames[0] - frames[1]) <= 8 * 480, frames
PY
```

The reference renders two EOS policies on the same language row. Compare the short variant with Rust. The duration check allows one overlap of eight Mel frames and rejects a run that reaches the 96-code cap. Noise in these free runs is independent, so use the supplied excitation fixtures for the PCM tolerance test.

## Duplex replay

Use the ten-unit fixture below for both entry points. Each unit has one second of microphone input. The control reference consumes the independent Whisper rows, applies the tokenizer mask and decodes with CPU llama.cpp and F32 KV. It does not render audio. For each language precision regenerate the control sequence. Run the WebSocket commands with the [voice server](../../../docs/develop/MINICPMO.md#朗读语音回答与音色复刻) on the same weights.

```bash
python3 "$O/duplex.py" "$D" --prepare "$W/tokenizer_config.json" "$MINICPMO_WAV"
python3 "$O/audio.py" "$MINICPMO_AUDIO" "$D/microphone.wav" "$D/mic.f32" --duplex
/tmp/cpmo-duplex "$MINICPMO_LLM" "$D/mic.f32" "$D/mask.txt" > "$D/tokens.jsonl"
target/release/rust-model-inference --model "$MINICPMO_LLM" --threads 8 --max-context 512 \
  --audio-mmproj "$MINICPMO_AUDIO" --tts-model "$M/tts/MiniCPM-o-4_5-tts-F16.gguf" \
  --tts-mmproj "$W" --duplex --compute cpu < "$D/input.jsonl" > "$D/events.jsonl"
python3 "$O/duplex.py" "$D" --events "$D/events.jsonl" --tokens "$D/tokens.jsonl" --output "$D/cli.wav"
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/realtime --tokens "$D/tokens.jsonl" --output "$D/ws.wav"
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/duplex --cancel
python3 "$O/compare.py" "$D/cli.wav" "$D/ws.wav"
```

For a timed replay, use the same server and feed 500 packets of 20 ms each. The client reads replies between packets and prints timestamps in seconds. With `--paced --cancel` it interrupts on the first audio packet and keeps sending the rest of the microphone recording. Without pacing, the cancellation probe interrupts at response creation.

```bash
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/realtime --paced \
  --tokens "$D/tokens.jsonl" --output "$D/paced.wav"
python3 "$O/compare.py" "$D/cli.wav" "$D/paced.wav"
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/duplex --paced --cancel
```

### Compare CPU and Vulkan

Build both entry points once with `cargo build --release --locked --features vulkan`. Keep the fixture, thread count, KV precision and language weights fixed. The fixture sets seed 17, text temperature 0 and speech temperature 0.8. For a second run with greedy speech, set `tts_temperature` to 0 in the first JSON line for **both** backends. Always record the number of generated PCM samples. Sampling can change the amount of synthesis even when all language tokens agree.

```bash
live=(--model "$MINICPMO_LLM" --threads 8 --max-context 512 --kv-cache f32
      --audio-mmproj "$MINICPMO_AUDIO" --tts-model "$M/tts/MiniCPM-o-4_5-tts-F16.gguf"
      --tts-mmproj "$W")
for mode in cpu vulkan; do
  time target/release/rust-model-inference "${live[@]}" --compute "$mode" --duplex \
    --temp 0 --seed 17 < "$D/input.jsonl" > "$D/$mode.jsonl"
  python3 "$O/duplex.py" "$D" --events "$D/$mode.jsonl" \
    --tokens "$D/tokens.jsonl" --output "$D/$mode.wav"
done
```

Alternate the order for repeat runs. CLI time includes process startup and final audio drain. For server timing run `target/release/rust-model-server "${live[@]}" --compute "$mode" --host 127.0.0.1 --port 8080` for each policy. Use a fresh connection for every replay. Record the first request separately. Unpaced `session.closed` measures throughput with input available immediately. Paced `session.closed` includes the ten seconds of input. Subtract `response.created` from the first `response.audio.delta` for synthesis latency. Time from connection to first audio also includes listening and the model's decision.

For the thread sweep, repeat the CLI test at 8, 12 and 16 threads on both backends. Rotate the starting thread count each round. For the separate low-contention run, check for other Rust inference, server and compiler processes before starting, once per second during a trial and at request boundaries. Start when the reported GPU utilization is below 90%. Keep trials with overlapping processes separate and repeat that configuration. Use three fresh server processes per device and weight file. Each serves an unpaced cold connection, an unpaced warm connection and a paced warm connection in that order. Leave tracing off while timing.

For an equal-duration comparison, match the cumulative sample counts in `PCM samples per packet` to the corresponding `response.audio.delta` timestamps. The first three packets of this replay each contain 24,000 mono PCM16 samples. Compare the third timestamp across backends. The last packet can differ in length. To estimate how much extra buffering continuous playback would need, take the maximum of `arrival[i] - arrival[0] - sum(samples[:i]) / 24000` over all packets. This assumes immediate local playback once the buffer is full and excludes hardware latency.

For a separate diagnostic run, prefix the command with `RMI_COMPUTE_TRACE=1`. Check the backend of `resident_decoder`, `minicpmo_microphone`, `minicpmo_conformer`, `minicpmo_dit` and `minicpmo_hift`. Use the maximum cumulative submission and static upload counters in that process. Imported read-only pages are excluded from static uploads. These counters do not measure physical memory traffic.

To repeat the microphone check with F16 language KV, pass `--kv-cache f16` to the CLI and server. Build a separate reference from `duplex.cpp` with `conf.type_k = conf.type_v = GGML_TYPE_F16` and regenerate the token file. Compare each waveform with the corresponding CLI at that KV precision.

To exercise a cloned voice and the first camera frame in the same session, pass the matching independently exported rows after the mask. For voice alone omit the image argument and `--image`. For the image alone pass `-` for the reference tensor and omit `--reference`. Keep the same microphone input. Use the `args` array from the speech section with both projectors on the server and CLI.

```bash
U="$D/combined"
python3 "$O/duplex.py" "$U" --prepare "$W/tokenizer_config.json" "$MINICPMO_WAV" \
  --reference "$MINICPMO_WAV" --image red.png
/tmp/cpmo-duplex "$MINICPMO_LLM" "$D/mic.f32" "$U/mask.txt" \
  "$MINICPMO_AUDIO_F32" "$MINICPMO_RED_F32" > "$U/tokens.jsonl"
target/release/rust-model-inference "${args[@]}" --duplex < "$U/input.jsonl" > "$U/events.jsonl"
python3 "$O/duplex.py" "$U" --events "$U/events.jsonl" --tokens "$U/tokens.jsonl" --output "$U/cli.wav"
python3 "$O/duplex.py" "$U" --url ws://127.0.0.1:8080/v1/realtime --tokens "$U/tokens.jsonl" --output "$U/ws.wav"
python3 "$O/compare.py" "$U/cli.wav" "$U/ws.wav"
```

The token check is strict. The extra media cases include [known first differences](validation.md#streaming-and-duplex). The checker saves the WAV before reporting a token mismatch, so the CLI and WebSocket audio can still be compared separately.

For the combined case use a fresh trace with CPU and F32 KV. Dump the reference scores **before** the stop check, mask and repetition penalty. The checker selects the logits after each unit's tenth microphone embedding and after each generated token. It stops comparing scores at the first different prediction. A repeated text or control token has its score divided by 1.05 when choosing between non-stop IDs. For a voice-only replay omit the image argument on the reference side and prepare the input without `--image`.

```bash
cargo build --release --locked --features parity-trace --bin rust-model-inference
MINICPMO_DUPLEX_LOGITS="$U/scores.f32" /tmp/cpmo-duplex "$MINICPMO_LLM" \
  "$D/mic.f32" "$U/mask.txt" "$MINICPMO_AUDIO_F32" "$MINICPMO_RED_F32" > "$U/tokens.jsonl"
RMI_PARITY_TRACE="$U/trace" RMI_PARITY_FILTER=result_output \
  target/release/rust-model-inference "${args[@]}" --duplex < "$U/input.jsonl" > "$U/events.jsonl"
python3 "$O/duplex.py" "$U" --events "$U/events.jsonl" --tokens "$U/tokens.jsonl" \
  --output "$U/cli.wav" --trace "$U/trace" "$U/scores.f32"
```

For a window-boundary check, repeat the 16 kHz source to 31 seconds. The stream input includes the first eviction of ten seconds of waveform history and a reset of Whisper positional embeddings.

```bash
ffmpeg -v error -stream_loop -1 -i "$MINICPMO_WAV" -t 31 -ar 16000 -ac 1 "$D/window.wav"
python3 "$O/audio.py" "$MINICPMO_AUDIO" "$D/window.wav" "$D/window.f32" --duplex
MINICPMO_WAV="$D/window.wav" MINICPMO_STREAM_F32="$D/window.f32" \
  cargo test --release --locked --lib streaming_whisper_oracle -- --ignored --nocapture
```

### Three-turn interruption

Concatenate two copies of the padded ten-second microphone input, the Daniel sample from the [speaker check](#run-comparisons) padded to twelve seconds, and 20 ms of silence. Send the 1,601 PCM16 packets at 20 ms intervals. Pause when twelve full seconds of input are waiting for decisions. At the first audio delta of response 2, send `{"type":"response.cancel","response_id":2}`. Keep reading and sending until the last packet, then finish the session. Check for 33 decisions, one cancellation, no deltas for the cancelled ID after acknowledgement and complete responses 1 and 3. Repeat with `--max-context 512` and `128`.

To isolate timing differences between builds, set both temperatures to zero. Send one second of packets at a time and wait for the corresponding decision. After decision 18, wait for the first audio packet of response 2 if needed. Cancel before sending the next second and wait for the acknowledgement. Compare the text, every frame's token IDs and the PCM of the completed responses between builds.

### Live server comparison

Use an explicit question for this comparison. An isolated statement can yield only listen events. On macOS prepare the question as follows, then run the independent microphone and token commands from [Duplex replay](#duplex-replay) in this new directory.

```bash
Q="$D/question"
mkdir -p "$Q"
say -v Samantha -o "$Q/query.aiff" \
  'The yellow umbrella costs seven dollars. How much does the yellow umbrella cost?'
ffmpeg -v error -i "$Q/query.aiff" -ar 16000 -ac 1 -c:a pcm_s16le "$Q/query.wav"
python3 "$O/duplex.py" "$Q" --prepare "$W/tokenizer_config.json" "$Q/query.wav"
python3 "$O/audio.py" "$MINICPMO_AUDIO" "$Q/microphone.wav" "$Q/mic.f32" --duplex
/tmp/cpmo-duplex "$MINICPMO_LLM" "$Q/mic.f32" "$Q/mask.txt" > "$Q/tokens.jsonl"
```

The unpadded PCM had 77,099 samples, or 4.8186875 s. Its SHA-256 was `0426645192af9eceeaf6431c96bf6fcb9357b0ed9b7432897d1c6a9387c95706`. A different system voice can change the duration. Recompute the end-of-input offset and the reference decisions in that case. Check the decision sequence without a reference voice first. Adding a voice changes the language prefix.

For the Mandarin check, repeat the same commands in a separate directory with `say -v Tingting` and the question “黄色雨伞的价格是七元。请问这把雨伞多少钱？” The unpadded input had 80,427 samples. Its PCM16 SHA-256 was `0a15faa9ae976e74b19f2de5684fdc995e69ed62024946beda243ef3eff65c19`. Score each frame's complete ID list against its own language reference and also concatenate the text deltas. This separates a change in the emission time of a word from a change in the answer.

For a separate first-audio measurement, use [OpenBMB/llama.cpp-omni at a64932ec](https://github.com/OpenBMB/llama.cpp-omni/tree/a64932ec615e1463158129feaf2f0752d0c07a2e) with all the official sidecars beside the language GGUF. Build the `llama-omni-server` target twice in Release with `GGML_ACCELERATE=OFF`, `GGML_BLAS=OFF` and `GGML_METAL=OFF` or `ON`. The CPU build prevents accidental offload by the TTS and Flow backends. The only source change in these runs was binding the server to `127.0.0.1` in `tools/server/server-omni.cpp`. That version otherwise listens on all interfaces. Run from a directory containing the original `tools/omni/assets`. Use one session per process.

```bash
# B points to the CPU or Metal build. Use 0 for CPU, 99 for Metal.
"$B/bin/llama-omni-server" --offline -m "$MINICPMO_LLM" -ngl "$LAYERS" \
  -c 4096 -t 8 --seed 17 --host 127.0.0.1 --port 8080
```

Send this initial message to `ws://127.0.0.1:8080/backend` and time the wait for `session.created`. Keep the default listen scale of 1. Use text temperature 0.01 on both servers for this comparison. At the pinned revision, [the WebSocket handler](https://github.com/OpenBMB/llama.cpp-omni/blob/a64932ec615e1463158129feaf2f0752d0c07a2e/tools/server/ws_handler.cpp#L250-L255) also passes text temperature to [the speech sampler](https://github.com/OpenBMB/llama.cpp-omni/blob/a64932ec615e1463158129feaf2f0752d0c07a2e/tools/omni/omni.cpp#L3189-L3244). A zero value selects greedy speech even with `tts_temperature` set to 0.8. Keep the other fixtures at text temperature zero for their deterministic ID comparisons.

```json
{"type":"session.init","payload":{"mode":"full_duplex","use_tts":true,"config":{"temperature":0.01,"tts_temperature":0.8,"listen_prob_scale":1}}}
```

Start the input clock after that event, or after `session.updated` for Rust. Use the same ten one-second units from `input.jsonl` for both servers, one per second with the first at 1 s. Read responses while sending. Send the Rust append messages unchanged. For the upstream server convert each unit to little-endian F32 and wrap it as follows.

```python
pcm = np.frombuffer(base64.b64decode(unit["audio"]), "<i2").astype("<f4") / 32768.0
message = {"type": "input.append", "input": {"audio": base64.b64encode(pcm).decode()}}
```

Record the first nonempty upstream `kind=audio` or Rust `response.audio.delta`. Count a missing packet as a miss. Check that the first packet has finite samples and nonzero RMS after decoding F32 upstream or PCM16 in Rust. Its timestamp includes any leading padding. The upstream server lacks the Rust final drain event, so compare only first audio across runtimes. Record the time from connection and the time from the start of the input clock separately. For this fixture subtract 4.8186875 s from the latter to measure the wait after the question.

Check the words in the audio as well as the text. For an estimate of when speech starts, split the concatenated 24 kHz waveform into 480-sample windows. Find the first three consecutive windows whose RMS values each reach 10% of the loudest window. Reject a near-silent clip if no window exceeds −45 dBFS. Start each packet at the later of its arrival and the end of the previous packet. Add the first qualifying window's offset within its packet to that start time. This estimates playback on an ideal client, without device latency.

The servers use their own system prompts, sampling and turn policies. Upstream includes a reference WAV in the language prompt. Match it with the upstream recording, 4,096 positions and F16 KV. Set `OMNI` to the path of the upstream checkout and `mode` to `cpu` or `vulkan`. In the first line of `$Q/voice/input.jsonl`, change `temperature` to 0.01 and leave `tts_temperature` at 0.8. Send the update and ten units to `/v1/realtime` on the same schedule. Send `session.finish` after the last unit.

```bash
mkdir -p "$Q/voice"
python3 "$O/duplex.py" "$Q/voice" --prepare "$W/tokenizer_config.json" "$Q/query.wav" \
  --reference "$OMNI/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
target/release/rust-model-server --model "$MINICPMO_LLM" --threads 8 --max-context 4096 \
  --kv-cache f16 --compute "$mode" --audio-mmproj "$MINICPMO_AUDIO" \
  --tts-model "$M/tts/MiniCPM-o-4_5-tts-F16.gguf" --tts-mmproj "$W" \
  --host 127.0.0.1 --port 8080
```

## Scoring

With the runtime started as described in the usage guide, score the same two options on both entry points.

```sh
target/release/rust-model-inference --model "$MINICPMO_LLM" --mmproj "$MINICPMO_VISION" \
  --image red.png --jev --jev-context 'Observe the image.' \
  --jev-question 'Which color is shown?' --jev-option Red --jev-option Blue --jev-output json
```

Leave the speech bundle off the CLI scoring command. The voice server can score without being restarted. For `POST /v1/jev/image` send `{"context":"Observe the image.","image_url":"data:image/png;base64,...","questions":[{"text":"Which color is shown?","options":["Red","Blue"]}]}`. For `/v1/jev/audio` or `/v1/jev/video`, use the corresponding bare base64 field and the same question schema.

## Entry-point probes

Use a release build with `--features vulkan`. For each language GGUF, run the CLI examples below and start the server with the same arguments for each of `cpu`, `auto` and `vulkan`. Set `RMI_COMPUTE_TRACE=1` when inspecting submissions. Use a context of 512 for the single-tile fixtures.

```bash
export MINICPMO_LLM="$M/MiniCPM-o-4_5-Q4_K_M.gguf"
args=(--model "$MINICPMO_LLM" --threads 8 --max-context 512 --compute vulkan)
media=(--mmproj "$MINICPMO_VISION" --audio-mmproj "$MINICPMO_AUDIO")
cli=target/release/rust-model-inference
"$cli" "${args[@]}" --temp 0 --max-tokens 14 --prompt 'List the first five prime numbers separated by commas. No other text.'
"$cli" "${args[@]}" --temp 0 --max-tokens 10 --mmproj "$MINICPMO_VISION" --image red.png --prompt 'What color is this? One word.'
"$cli" "${args[@]}" --temp 0 --max-tokens 42 "${media[@]}" --audio "$MINICPMO_WAV" --prompt 'Please transcribe this English speech verbatim.'
"$cli" "${args[@]}" --temp 0 --max-tokens 10 --mmproj "$MINICPMO_VISION" --video red.mp4 --prompt 'What color is the video? One word.'
target/release/rust-model-server "${args[@]}" "${media[@]}" --host 127.0.0.1 --port 8080
```

Use the [HTTP helper](../../../docs/develop/MINICPMO.md#http) with the same prompts and token budgets. For SSE, pass `stream=true` in the JSON body, concatenate the content deltas and require a final `[DONE]`. For text scoring use `POST /v1/jev/score` with `{"context":"Two plus two equals four.","questions":[{"text":"Which number is correct?","options":["Four","Nine"]}]}`.
