# Reproducing VoxCPM2 speech parity

[Usage](../../../docs/develop/VOXCPM2.md) · [Results](validation.md) · [Measurements](performance.json)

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

`reference.py` imports the unmodified v2 modules directly, avoiding v1 dependencies. It skips random initialization, checks each populated parameter and runs `VoxCPM2Model._generate_with_prompt_cache` on CPU with F32 arithmetic, four threads and batch one. This keeps activation precision consistent with Rust. BF16 and F32 use the original safetensors, verified equivalent by the audit. For every lossy storage type gguf-py independently decodes each stored network matrix into a contiguous F32 parameter. AudioVAE always loads the original `audiovae.pth`. If loading the GGUF reference causes excessive swapping, pass `--mmap-lm` to place the decoded base LM feed-forward matrices in a temporary file mapping. This needs about 4.3 GB in the temporary directory and may increase I/O time.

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
    VOXCPM2_CODEC_ORACLE="$w/codec" cargo test --locked --profile release-fast \
    --lib voxcpm2 -- --ignored --nocapture

for f in BF16 F32 F16 Q8_0 Q4_0 Q4_1 Q4_K Q5_K Q6_K; do
    for b in cpu auto vulkan; do
        python "$o/check_interfaces.py" "$m/VoxCPM2-$f.gguf" --compute "$b" \
            --output "$w/native/$f/$b" --cases combined plain reference continuation || exit 1
    done
done
python "$o/compare.py" --reference "$w/ref" --native "$w/native" \
    --cases combined plain reference continuation --output "$w/results.json" --matrix "$w/matrix.tsv"
```

`check_interfaces.py` invokes the release CLI with `--tts`, then binds a server to loopback and makes real HTTP requests. CLI traces require `RMI_PARITY_TRACE`. `RMI_COMPUTE_TRACE` records per-request projection groups and cumulative device counters. The runner saves WAVs, raw PCM, sampled tensors, process logs and timing reports under each output directory. Retain those files for diagnostics, outside Git. The comparison requires matching token IDs, stop decisions and lengths, then applies [floating point limits](validation.md) to continuous data. It also reports differences to the CPU and the unquantized source separately.

## Natural stop and fallback

```sh
for b in cpu auto vulkan; do
    python "$o/check_interfaces.py" "$m/VoxCPM2-BF16.gguf" --compute "$b" \
        --output "$w/natural/BF16/$b" --cases natural --modes cli wav pcm stream || exit 1
done
python "$o/compare.py" --reference "$w/ref" --native "$w/natural" --pcm \
    --formats BF16 --cases natural --output "$w/natural.json"
python "$o/check_interfaces.py" "$m/VoxCPM2-BF16.gguf" --compute cpu \
    --output "$w/defaults/BF16/cpu" --cases greeting
python "$o/history.py" --reference "$w/ref" --native "$w/defaults" --output "$w/greeting-history.json"

mkdir -p "$w/fallback/BF16"
ln -s "$(pwd)/$w/native/BF16/cpu" "$w/fallback/BF16/cpu"
VK_ICD_FILENAMES="$w/missing.json" VK_DRIVER_FILES="$w/missing.json" \
    python "$o/check_interfaces.py" "$m/VoxCPM2-BF16.gguf" --compute auto --expect cpu \
    --output "$w/fallback/BF16/auto" --cases combined --serve --disconnect
python "$o/compare.py" --reference "$w/ref" --native "$w/fallback" \
    --formats BF16 --backends auto --fallback --output "$w/fallback.json"
```

With the same missing ICD environment, both programs must reject `--compute vulkan`. The CLI needs `--model`, `--tts --prompt Hi --out "$w/unexpected.wav"` and the server needs `--model` and `--tts`. The disconnect check reads a single streaming patch, verifies that a concurrent generation is refused, closes the stream and checks that the next request can use the model.

### Inspecting autoregressive drift

The extra greeting runs on the BF16 CPU with only the input and seed supplied. `history.py` checks the independently generated audio, text prefix and stop decisions. It also runs the official model with native patch history. Each prediction is saved **before** the native patch replaces it as the input for the next step. The substituted waveform is discarded. This isolates single-step errors without connecting either production entry point to the reference.

For a separate stress test, apply the short-request intermediate limits to the two freely evolving trajectories. The measured 16-patch fixture fails those two internal limits on this host even though its waveform and stop decisions pass. The command below reproduces that failure and writes the unmodified metrics before exiting nonzero. See [the investigation](validation.md#default-parameter-greeting).

```sh
python "$o/compare.py" --reference "$w/ref" --native "$w/defaults" \
    --formats BF16 --backends cpu --cases greeting --output "$w/greeting-independent.json"
```
