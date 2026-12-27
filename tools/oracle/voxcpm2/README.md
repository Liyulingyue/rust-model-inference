# Reproducing VoxCPM2 speech parity

[Usage](../../../docs/usage/voxcpm2.md) · [Results](validation.md) · [Measurements](performance.json)

Run from the repository root. The Python tools here are offline checks. Production inference uses the existing Rust CLI and server. The checks use generated signals for both conditioning clips and require no recording of a person.

## Sources and conversion

Use Python 3.12 with [these package versions](requirements.txt) in an isolated environment. Put the six [ModelScope files](sources.json) from [OpenBMB/VoxCPM2](https://www.modelscope.cn/models/OpenBMB/VoxCPM2) revision `8d81fcb3ba8f2aeb5a6ea5c219e9eb9d171e0bac` in `models/VoxCPM2`. Use the [OpenBMB implementation](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b) at the pinned commit. No upstream source edits are needed.

```sh
o=tools/oracle/voxcpm2
m=models/VoxCPM2
w=target/voxcpm2-check
mkdir -p "$w"
python -m pip install -r "$o/requirements.txt"
git clone https://github.com/OpenBMB/VoxCPM.git target/voxcpm-upstream
git -C target/voxcpm-upstream checkout --detach 300e4260b509066151d623dc9c0aa922cf82232b
python -m unittest tools.converter.voxcpm2.test_convert
for f in bf16 f32 f16 q8_0 q4_0 q4_1 q4_k q5_k q6_k; do
    name=$(printf '%s' "$f" | tr '[:lower:]' '[:upper:]')
    python -m tools.converter.voxcpm2.convert "$m" "$m/VoxCPM2-$name.gguf" --type "$f" || exit 1
done
python "$o/audit.py" --checkpoint "$m" --output "$w/exports.json"
diff -u "$o/exports.json" "$w/exports.json"
```

Skip the conversion loop if the files already exist. `audit.py` verifies each source SHA-256, then reads the actual directory, tensor types, dimensions and metadata with gguf-py. All network values in the three floating exports are checked against the corresponding storage cast. [exports.json](exports.json) records the observed file hashes and the SHA-256 of each sorted JSON list of name, PyTorch shape and storage. An export hash difference warrants inspection of storage, converter dependencies and payloads before comparing inference.

The file hash also covers the AudioVAE's pre-folded weight-norm values. Torch folds those in F32 and rounds the last bit by whatever reduction its kernel runs, so the same converter, the same sources and the same torch version produce a different file hash on another host (macOS Accelerate against Linux MKL/OpenBLAS). The layout digest and the value checks are the stable anchors; a file hash that only differs in the folded values is the expected cross-platform outcome, not a broken export.

## Official model

```sh
python "$o/reference.py" --output "$w/ref/source"
diff -u "$o/tokens.json" "$w/ref/source/tokens.json"
for f in F16 Q8_0 Q4_0 Q4_1 Q4_K Q5_K Q6_K; do
    python "$o/reference.py" --gguf "$m/VoxCPM2-$f.gguf" --output "$w/ref/$f" \
        --cases combined plain reference continuation || exit 1
done
python "$o/codec_reference.py" --upstream target/voxcpm-upstream \
    --checkpoint "$m" --output "$w/codec" --threads 4
```

`reference.py` imports the unmodified v2 modules directly, avoiding v1 dependencies. It skips random initialization, checks each populated parameter and runs `VoxCPM2Model._generate_with_prompt_cache` on CPU with F32 arithmetic, four threads and batch one. This keeps activation precision consistent with Rust. BF16 and F32 use the original safetensors, verified equivalent by the audit. For every lossy storage type gguf-py independently decodes each stored network matrix into a contiguous F32 parameter. AudioVAE always loads the original `audiovae.pth`. If loading the reference causes excessive swapping, pass `--mmap-lm` to place the decoded base LM feed-forward matrices in a temporary file mapping. This needs about 4.3 GB in the temporary directory and may increase I/O time.

The Python hooks collect the masked prefix, the two LM outputs sent to diffusion, initial noise, generated latent patches and stop logits. The official buffered and streaming calls are recorded independently. Continuation decoding uses previous audio for buffered context only. The codec-only script captures the posterior mean and compares whole and causal incremental decoding with identical latents.

## Native entry points

Use a Vulkan build with a working ICD. On macOS ensure both the loader and MoltenVK are visible to the child processes. Run without Python's `-O` flag so the oracle assertions remain enabled.

```sh
export CARGO_PROFILE_RELEASE_FAST_LTO=off CARGO_PROFILE_RELEASE_FAST_DEBUG=0
cargo build --locked --profile release-fast --features vulkan,parity-trace \
    --bin rust-model-inference --bin rust-model-server
cargo test --locked --profile release-fast --features vulkan,parity-trace --test voxcpm2_cli
cargo test --locked --profile release-fast --lib voxcpm2
VOXCPM2_CHECKPOINT="$m" VOXCPM2_TEST_MODEL="$m/VoxCPM2-BF16.gguf" \
    VOXCPM2_CODEC_ORACLE="$w/codec" VOXCPM2_REPLAY="$w/ref/source/greeting-replay.json" \
    cargo test --locked --profile release-fast \
    --lib voxcpm2 -- --ignored --nocapture --test-threads=1

for f in BF16 F32 F16 Q8_0 Q4_0 Q4_1 Q4_K Q5_K Q6_K; do
    for b in cpu auto vulkan; do
        device_check=""
        if [ "$b" != cpu ]; then device_check="--require-resident"; fi
        python "$o/check_interfaces.py" "$m/VoxCPM2-$f.gguf" --compute "$b" $device_check \
            --output "$w/native/$f/$b" --cases combined plain reference continuation || exit 1
    done
done
python "$o/compare.py" --reference "$w/ref" --native "$w/native" \
    --cases combined plain reference continuation --output "$w/results.json" --matrix "$w/matrix.tsv"
```

`check_interfaces.py` invokes the release CLI with `--tts`, then binds a server to loopback and makes real HTTP requests. CLI traces require `RMI_PARITY_TRACE`. `RMI_COMPUTE_TRACE` records completed projection groups or whole transformer stacks and cumulative device counters. The optional `--require-resident` flag rejects the projection-only fallback, checks both LM stacks, the encoder and the number of DiT evaluations, and checks that the server reuses its static uploads. The runner saves WAVs, raw PCM, sampled tensors, process logs and timing reports under each output directory. Retain those files for diagnostics, outside Git. The comparison requires matching token IDs, stop decisions and lengths, then applies [floating point limits](validation.md) to continuous data. It also reports differences to the CPU and the unquantized source separately.

## Natural stop, longer speech and device availability

```sh
for b in cpu auto vulkan; do
    device_check=""
    if [ "$b" != cpu ]; then device_check="--require-resident"; fi
    python "$o/check_interfaces.py" "$m/VoxCPM2-BF16.gguf" --compute "$b" $device_check \
        --output "$w/long/BF16/$b" --cases natural greeting journey --modes cli wav pcm stream || exit 1
done
python "$o/compare.py" --reference "$w/ref" --native "$w/long" --pcm \
    --formats BF16 --cases natural --output "$w/natural.json"

mkdir -p "$w/fallback/BF16"
ln -s "$(pwd)/$w/native/BF16/cpu" "$w/fallback/BF16/cpu"
VK_ICD_FILENAMES="$w/missing.json" VK_DRIVER_FILES="$w/missing.json" \
    python "$o/check_interfaces.py" "$m/VoxCPM2-BF16.gguf" --compute auto --expect cpu \
    --output "$w/fallback/BF16/auto" --cases combined --serve --disconnect
python "$o/compare.py" --reference "$w/ref" --native "$w/fallback" \
    --formats BF16 --backends auto --fallback --output "$w/fallback.json"
```

With the same missing ICD environment, both programs must reject `--compute vulkan`. The CLI needs `--model`, `--tts --prompt Hi --out "$w/unexpected.wav"` and the server needs `--model` and `--tts`. The disconnect check reads a single streaming patch, verifies that a concurrent generation is refused, closes the stream and checks that the next request can use the model.

### Independent generation and replay

The greeting supplies only the text and seed to both entry points. The longer riverside sentence uses seed 321. Compare each free-running utterance against its own official generation. A length mismatch fails the independent comparison. Keep the original audio lengths, including any early or late stop. The diagnostics below also isolate single-step drift in both directions.

```sh
python "$o/compare.py" --reference "$w/ref" --native "$w/long" --pcm \
    --formats BF16 --cases natural greeting --output "$w/greeting.json" --matrix "$w/long.tsv"
python "$o/history.py" --reference "$w/ref" --native "$w/long" \
    --backends cpu vulkan --cases greeting journey --pcm --output "$w/history.json"
```

`history.py` records the official prediction before substituting a native patch as the next input. It discards substituted audio and writes both reports before returning a failure if either trajectory misses its limits. See [the observations](validation.md#longer-speech) for the known failures.

In the opposite direction, `reference.py` saves the official prefix, F32 noise, generated patches and stop logits to local JSON. The opt-in Rust test uses these inputs to check **all** official steps, even if native free generation stopped earlier. The Vulkan build runs both CPU and Vulkan in sequence. The other real-weight test alternates a short, a 39-token and another short prefix in the same arena.

```sh
export VOXCPM2_TEST_MODEL="$m/VoxCPM2-BF16.gguf"
for c in greeting journey; do
    VOXCPM2_REPLAY="$w/ref/source/$c-replay.json" cargo test --locked \
        --profile release-fast --features vulkan,parity-trace --lib official_history_predicts \
        -- --ignored --nocapture
done
cargo test --locked --profile release-fast --features vulkan,parity-trace \
    --lib resident_stacks_reuse -- --ignored --nocapture
```

### Timing

Build each revision with the same flags. Keep both binaries from each in separate directories. Run one set at a time on the same machine without other workloads. The script disables tracing, waits for server health, then measures the first request separately from subsequent WAV and streaming requests. It reads and validates the entire response.

```sh
python "$o/benchmark.py" "$m/VoxCPM2-BF16.gguf" --case natural --repeat 2 \
    --bin-dir target/release-fast --output "$w/timing"
```
