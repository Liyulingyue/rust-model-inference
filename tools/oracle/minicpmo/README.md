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
ffmpeg -v error -y -f lavfi -i color=red:size=448x448 -frames:v 1 -pix_fmt rgb24 red.png
ffmpeg -v error -y -loop 1 -i red.png -t 0.6 -c:v libx264 -pix_fmt yuv420p red.mp4
```

## Run comparisons

```sh
cargo test --release --locked --lib minicpmo -- --include-ignored --nocapture
export MINICPMO_LLM="$M/MiniCPM-o-4_5-Q8_0.gguf"
cargo test --release --locked --features vulkan --lib minicpmo -- --include-ignored --nocapture
```

The tests use normal CPU kernels even when Vulkan is compiled in. Select `--compute vulkan` on the CLI or the server to exercise the actual device. With the runtime started as described in the usage guide, score the same two options on both entry points.

```sh
target/release/rust-model-inference --model "$MINICPMO_LLM" --mmproj "$MINICPMO_VISION" \
  --image red.png --jev --jev-context 'Observe the image.' \
  --jev-question 'Which color is shown?' --jev-option Red --jev-option Blue --jev-output-json
```

For `POST /v1/jev/image` send `{"context":"Observe the image.","image_url":"data:image/png;base64,...","questions":[{"text":"Which color is shown?","options":["Red","Blue"]}]}`. For `/v1/jev/audio` or `/v1/jev/video`, use the corresponding bare base64 field and the same question schema.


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
