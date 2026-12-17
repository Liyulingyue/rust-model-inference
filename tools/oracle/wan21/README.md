# Wan2.1 T2V 1.3B CPU parity

The oracle loads the official Alibaba Wan code at commit `9737cba9c1c3c4d04b33fcad41c111989865d315` and the tokenizer and weights from ModelScope revision `020b9e59db399efa534e408fb295b14a75700daf`. Run these commands from the repository root with a Python 3.11+ virtual environment. Set `WAN_PYTHON` if its executable differs from `.venv/bin/python`, and place an ffmpeg with `libx264` on `PATH`. Set `IMAGEIO_FFMPEG_EXE` to the same executable to use identical encoding in both paths. Use a fresh output directory for each oracle run. [Download and convert the checkpoint](../../converter/wan21/README.md) · [Validation results](validation.md)

```sh
mkdir -p target/wan21
git clone https://github.com/Wan-Video/Wan2.1 target/wan21/official
git -C target/wan21/official checkout 9737cba9c1c3c4d04b33fcad41c111989865d315

PY=${WAN_PYTHON:-.venv/bin/python}
"$PY" -m pip install torch==2.8.0 transformers==4.53.3 diffusers==0.35.2 \
    safetensors numpy ftfy sentencepiece einops imageio-ffmpeg==0.8.2
MODEL=${WAN_MODEL_DIR:-models/Wan2.1-T2V-1.3B}
OUT=target/wan21/reference-source
(
  set -e
  for STAGE in text dit vae; do
    "$PY" tools/oracle/wan21/reference.py --official target/wan21/official \
      --model-dir "$MODEL" --output "$OUT" --stage "$STAGE"
  done
)
```

Defaults are 16×16 pixels, 5 frames at 16 fps, 4 UniPC steps, shift 5, guidance 5 and Torch CPU seed 42. The prompts are `A red kite in the wind.` and `blur`. The staged run releases process memory between components. To reproduce the additional fixtures, use `--solver dpm++` or `--width 96 --height 64 --frames 9` in every reference stage and match those options on the native CLI and HTTP runs.

The runner uses the official tokenizer, encoder blocks, DiT, flow scheduler and causal decoder. F32 PyTorch SDPA implements the full unmasked attention calls on CPU. Evaluation omits masked padding queries in the text encoder, pads the resulting context to 512 zero-filled rows, and includes all 512 projected positions in DiT cross-attention. It widens each BF16 umT5 block separately. The original DiT weight file is mapped into memory. For formatted comparisons the GGUF directory provides the tensor locations, independent NumPy decoders expand block formats, and temporary F32 DiT mappings use approximately 5 GiB of scratch disk.

## Run the same-weight oracle

```sh
FMT=${WAN_FORMAT:-bf16}
GGUF="$MODEL/gguf/Wan2.1-T2V-1.3B-$FMT.gguf"
SAME="$OUT"
if [ "$FMT" != f32 ]; then
  SAME="target/wan21/reference-$FMT"
  (
    set -e
    for STAGE in text dit vae; do
      "$PY" tools/oracle/wan21/reference.py --official target/wan21/official \
        --model-dir "$MODEL" --output "$SAME" --gguf "$GGUF" \
        --noise "$OUT/wan21.noise.f32" --stage "$STAGE"
    done
    "$PY" tools/oracle/wan21/compare.py "$OUT/reference.jsonl" "$SAME/reference.jsonl" \
      --candidate-video "$SAME/reference.mp4" --format-drift --report "$SAME/format-drift.json"
  )
fi
```

The independent reader supports F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K. Formatted references use decoded weights with F32 activations, so the comparisons also measure runtime accumulation and activation quantization error. Source-to-format drift is reported separately from implementation parity.

## Exercise the CLI and HTTP API

Run these blocks in the same shell as the reference commands. Set `WAN_COMPUTE` to `auto` or `vulkan` to exercise a physical device. See [Vulkan setup](../../../docs/usage/vulkan.md) for loader configuration.

```sh
cargo build --locked --profile release-fast --features parity-trace,vulkan \
  --bin rust-model-inference --bin rust-model-server
COMPUTE=${WAN_COMPUTE:-cpu}
RUN=$(mktemp -d target/wan21/native.XXXXXX)

RMI_PARITY_TRACE="$RUN/cli.jsonl" RMI_COMPUTE_TRACE=1 \
  target/release-fast/rust-model-inference --model "$GGUF" --compute "$COMPUTE" --threads 8 \
  --prompt 'A red kite in the wind.' --negative-prompt 'blur' \
  --width 16 --height 16 --video-frames 5 --fps 16 --steps 4 --cfg 5 \
  --video-solver unipc --video-shift 5 --seed 42 --noise "$OUT/wan21.noise.f32" \
  --out "$RUN/cli.mp4" 2>"$RUN/cli.log"

"$PY" tools/oracle/wan21/compare.py "$SAME/reference.jsonl" "$RUN/cli.jsonl" \
  --candidate-video "$RUN/cli.mp4" --report "$RUN/cli-parity.json"

(
  set -e
  PORT=${WAN_PORT:-8080}
  BASE="http://127.0.0.1:$PORT"
  RMI_PARITY_TRACE="$RUN/http.jsonl" RMI_COMPUTE_TRACE=1 \
    target/release-fast/rust-model-server --model "$GGUF" --compute "$COMPUTE" --threads 8 \
    --host 127.0.0.1 --port "$PORT" >"$RUN/server.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
  for ATTEMPT in $(seq 1 60); do
    kill -0 "$SERVER_PID"
    curl -fs "$BASE/health" >/dev/null && break
    sleep 1
  done
  curl -fsS "$BASE/health" >/dev/null
  curl -fsS "$BASE/v1/videos/generations" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"A red kite in the wind.","negative_prompt":"blur","width":16,"height":16,"frames":5,"fps":16,"steps":4,"guidance":5,"shift":5,"seed":42,"solver":"unipc"}' \
    -D "$RUN/http.headers" -o "$RUN/http.mp4"
  rg -qi '^content-type: video/mp4' "$RUN/http.headers"
)

"$PY" tools/oracle/wan21/compare.py "$SAME/reference.jsonl" "$RUN/http.jsonl" \
  --candidate-video "$RUN/http.mp4" --seeded-noise --report "$RUN/http-parity.json"
```

Token IDs, timesteps, tensor shapes and the injected CLI noise must match exactly. HTTP generates its own noise using the supplied seed. `--seeded-noise` applies the floating-point thresholds to account for differences in host math libraries. The recorded HTTP runs omitted this flag and matched the noise exactly on Apple M4. For floating checkpoints through the last latent, require relative RMSE ≤ 0.003 and cosine ≥ 0.9999. For VAE RGB in [−1, 1], require RMSE / 2 ≤ 0.015. Decode both MP4s to RGB24 and require equal shape and frame rate, plus RMSE / 255 ≤ 0.03. The comparator reports the first checkpoint outside threshold and fails for implementation mismatches. Use `--checkpoints-only` when omitting the video check.

To compare device runs with native CPU, repeat the CLI and HTTP block with `WAN_COMPUTE=cpu` and save its run directory as `CPU_RUN`. Compare each device trace using the matching CPU entry point.

```sh
for ENTRY in cli http; do
  "$PY" tools/oracle/wan21/compare.py "$CPU_RUN/$ENTRY.jsonl" "$RUN/$ENTRY.jsonl" \
    --reference-video "$CPU_RUN/$ENTRY.mp4" --candidate-video "$RUN/$ENTRY.mp4" \
    --report "$RUN/$ENTRY-vs-cpu.json"
done
```

## Q4_K tiled DiT projections

Use the same-weight procedure above with `WAN_FORMAT=q4_k` and `--width 96 --height 64 --frames 9` for the source noise and reference stages. Match the dimensions in the CLI and HTTP requests. Use a fresh directory for each of 4 and 12 UniPC steps. The 96×64 clip has 72 patch tokens. The default 16×16 fixture has two tokens and exercises the small-batch path.

With `RMI_COMPUTE_TRACE=1`, count `compute shader=q4_k_weight_only_tiled` lines separately for each run. The four-step clip uses 1,440 tiled projection groups in Auto, including the three-way QKV groups. Strict Vulkan also offloads the eight output projections for a total of 1,448. The twelve-step Auto count is 4,320. Short batches, time embeddings, the text encoder and cached cross-attention K/V use their previous kernels. The tiled kernel keeps F32 activations and accumulates F32 dot products in a different order. Use the same tolerances as above.

Save the four-step Auto and strict Vulkan directories as `AUTO_RUN` and `VK_RUN`. The `decoded_mp4.normalized_rmse` check below compares the two modes directly. [Recorded values](q4_k_tiled.json) include the per-frame squared differences and projection counts by grid.

```sh
for LOG in "$AUTO_RUN"/{cli,server}.log "$VK_RUN"/{cli,server}.log; do
  grep '^compute shader=q4_k_weight_only_tiled ' "$LOG" | sort | uniq -c
done
"$PY" tools/oracle/wan21/compare.py "$AUTO_RUN/cli.jsonl" "$VK_RUN/cli.jsonl" \
  --reference-video "$AUTO_RUN/cli.mp4" --candidate-video "$VK_RUN/cli.mp4" \
  --report "$VK_RUN/auto-vs-strict.json"
```

For [wall times](../../../docs/develop/WAN21.md), build with `cargo build --locked --release --features vulkan --bin rust-model-inference`. Use one traced warmup per backend, then unset `RMI_COMPUTE_TRACE`, `RMI_GPU_VERIFY_TRACE` and `RMI_PARITY_TRACE`. Run the release CLI in fresh processes with identical noise, rotating the three backends for three rounds. Keep the 12-step CPU and Auto check separate.

For the [same-build comparison](q4_k_tiled.json), repeat the four-step Auto trace in separate processes with `RUST_GPU_TILED=0` and `RUST_GPU_TILED=1`. Timestamp stderr lines with a monotonic clock. Measure from the first `scope=host_linear` line with `shape=1536x64` to the last `scope=host_linear backend=` line. Compare the final `device_cumulative` counters and the decoded frames with the corresponding baseline and default runs.

Run the device tail and grouped projection test with a configured Vulkan device and the default tiling setting. Ordered tracing checks the actual tiled shader name. Aggregate counters still group it with other weight-only projections.

```sh
RUST_GPU_DISPATCH_TRACE=2 cargo test --locked --profile release-fast --features vulkan --lib \
  batched_linear_device_review_tiled_weight_only_q4_k -- --ignored --test-threads=1
```

## Check the recorded results

Each `evidence` path in [matrix.json](matrix.json) is relative to this directory. [Paired reports](reports/) keep separate CLI and HTTP outcomes and hashes. The two entries returned identical per-checkpoint metrics, stored once as `same_weight` and, where applicable, `vs_cpu`. The following test verifies the summaries and the Q4_K comparisons using only the Python standard library.

```sh
"$PY" -m unittest discover -s tools/oracle/wan21 -p 'test_*.py'
```

## Asset-backed tests

```sh
WAN21_TOKENIZER="$MODEL/google/umt5-xxl/tokenizer.json" WAN21_GGUF="$GGUF" \
  cargo test --locked --lib models::diffusion::wan21 -- --ignored --test-threads=1
"$PY" -m unittest tools.converter.wan21.test_convert
```
