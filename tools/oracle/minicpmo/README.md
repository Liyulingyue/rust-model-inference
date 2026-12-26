# MiniCPM-o 4.5 fixtures

Reproduction uses the same quantized language weights and the same F16 projectors on both sides. Keep the Python/C++ references outside the runtime. See [validation](validation.md) for acceptance criteria, raw measurements and limits, and the [usage guide](../../../docs/develop/MINICPMO.md) for the CLI and HTTP.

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

For a timed CPU replay, use the same server and feed 500 packets of 20 ms each. The client reads replies between packets and prints timestamps in seconds. With `--paced --cancel` it interrupts on the first audio packet and keeps sending the rest of the microphone recording. Without pacing, the cancellation probe interrupts at response creation.

```bash
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/realtime --paced \
  --tokens "$D/tokens.jsonl" --output "$D/paced.wav"
python3 "$O/compare.py" "$D/cli.wav" "$D/paced.wav"
python3 "$O/duplex.py" "$D" --url ws://127.0.0.1:8080/v1/duplex --paced --cancel
```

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
