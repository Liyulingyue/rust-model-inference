# MiniCPM5-15B-A2.5B verification

The probe uses llama.cpp `e18d1b21505423004e48b85403e3c699407e97c1` (tag `b12847`). The build checks the source archive SHA-256 and builds ggml's native CPU kernels with BLAS, Accelerate, Metal and weight repacking disabled.

```sh
tools/oracle/minicpm5_moe/build_oracle.sh
cargo build --locked --profile release-fast --features parity-trace \
    --bin rust-model-inference --bin rust-model-server

assets="${MINICPM5_GGUF_DIR:-models/MiniCPM5-15B-A2.5B-GGUF}"
work=target/minicpm5-oracle
oracle="$work/cpu-build/bin/minicpm5-llama-oracle"
python3 tools/oracle/minicpm5_moe/verify.py \
    "$assets/MiniCPM5-15B-A2.5B-Q8_0.gguf" "$oracle" "$work/q8-cpu-f32" \
    --compute cpu --kv f32
python3 tools/oracle/minicpm5_moe/verify.py \
    "$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" "$oracle" "$work/q4-cpu-f32" \
    --compute cpu --kv f32 --jev
python3 tools/oracle/minicpm5_moe/verify.py \
    "$assets/MiniCPM5-15B-A2.5B-BF16.gguf" "$oracle" "$work/bf16-cpu-f32" \
    --compute cpu --kv f32 --case raw --cli-only --steps 2
```

If CMake is unavailable, it can be installed in a local environment.

```sh
python3 -m venv target/minicpm5-oracle/build-venv
target/minicpm5-oracle/build-venv/bin/python -m pip --no-cache-dir install cmake==4.1.3
CMAKE="$PWD/target/minicpm5-oracle/build-venv/bin/cmake" \
    tools/oracle/minicpm5_moe/build_oracle.sh
```

`verify.py` uses Python 3.9 or newer and the standard library. It writes a fresh output directory with exact subprocess commands, HTTP bodies, model SHA-256, prompt IDs, sampled IDs, little-endian F32 logits and `summary.json`. The two default fixtures cover a no-thinking chat turn and a raw prompt with Unicode, whitespace and a special token. Both use the same GGUF, KV format, prefill chunk size and threads on both sides. The comparison covers the last prefill row and up to three single-token decode rows. Each row compares the full vocabulary. A different native greedy continuation triggers a llama.cpp replay on the native prefix so that every numerical comparison uses the same input history.

The gates are fixed from the SenseNova Loop oracle. With `peak` and `rms` measured over the reference vocabulary logits, the strict gate requires exact greedy IDs, finite logits, max absolute error at most `0.001 + 0.0001 × peak`, and RMSE at most `0.00001 + 0.0001 × rms`. Packed formats and F16 KV use the lossy gate. The reference argmax must rank in the first five native IDs, cosine must be at least `0.995`, max absolute error must be at most `0.1 + 0.05 × peak`, and RMSE must be at most `0.02 + 0.02 × rms`. The summary also records exact sequence agreement, top-1 margins, relative L2 and KL. [Loop oracle](../sensenova_loop/compare.py)

The chat case exercises CLI, `/v1/chat/completions` JSON and SSE, and a context overflow rejection. `--jev` tests the single-choice and grouped CLI and HTTP routes, compares their exact prompt IDs, and checks the reported probabilities against the candidate logits. It records the choices, probability deltas and full-logit metrics against llama.cpp. The command exits with status 1 when a gate fails and writes `summary.json` with the results.

`--compute auto --expect-backend Cpu` checks fallback on a CPU-only build or host. For Vulkan and Auto device runs, build with `--features parity-trace,vulkan`. On macOS with a local Vulkan loader, use a Python executable that preserves `DYLD_LIBRARY_PATH` for child processes and set `VK_DRIVER_FILES` to the MoltenVK ICD. The recorded runs used a standalone CPython 3.12.16, Vulkan loader 1.4.363.0 and MoltenVK 1.4.2. Set `VULKAN_PYTHON`, `VULKAN_LOADER_DIR` and `VULKAN_ICD` to the paths for that setup.

```sh
cargo build --locked --profile release-fast --features parity-trace,vulkan \
    --bin rust-model-inference --bin rust-model-server
for policy in vulkan auto; do
    expected=Vulkan
    if [ "$policy" = auto ]; then expected=mixed; fi
    DYLD_LIBRARY_PATH="$VULKAN_LOADER_DIR" VK_DRIVER_FILES="$VULKAN_ICD" \
        "$VULKAN_PYTHON" tools/oracle/minicpm5_moe/verify.py \
        "$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" "$oracle" "$work/q4-$policy-f32" \
        --reference-dir "$work/q4-cpu-f32" --compute "$policy" --expect-backend "$expected" \
        --case chat --kv f32
done
```

The receipt counts completed CPU and Vulkan linear calls and cumulative Vulkan submissions. Attention, routed experts and the output head run on CPU.

Use `--oracle-only` to capture llama.cpp before the Rust binaries are ready. Pass its output as `--reference-dir` to a later run with the same model and settings. A request with `steps: 0` and `manifest: true` sent directly to the probe reports all GGUF tensor names, shapes and types without reading the weight payload.

`--dump-hidden` records relative L2 and maximum absolute error at block outputs and at attention and FFN checkpoints in the first three layers. It also records selected expert IDs and the reference score gap at the top-k cutoff. `--stable-router-ties` is an optional diagnostic for raw CLI runs. The probe orders exact score ties by ascending expert ID, matching the Rust tie rule. The receipt labels the diagnostic with `router_tie_break: expert_id`. The default probe uses llama.cpp's native order.

```sh
python3 tools/oracle/minicpm5_moe/verify.py \
    "$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" "$oracle" "$work/q4-early-layer-final" \
    --compute cpu --kv f32 --case raw --cli-only --steps 1 --dump-hidden

for format in F32 F16; do
    model="$assets/local-conversions/MiniCPM5-15B-A2.5B-$format.local.gguf"
    python3 tools/oracle/minicpm5_moe/verify.py "$model" "$oracle" "$work/$format-id-ties" \
        --compute cpu --kv f32 --case raw --cli-only --steps 2 --dump-hidden --stable-router-ties
done
```

## Conversion

The wrapper calls the same pinned `convert_hf_to_gguf.py` for a local HF safetensors directory. It uses the pinned `llama-quantize` for mixed K/IQ exports or for re-encoding a floating-point GGUF. Install the llama.cpp converter requirements in a local Python environment compatible with the pinned requirements. The dense-GGUF path needs only the probe, quantizer and Python standard library.

```sh
python3 -m tools.converter.minicpm5_moe.convert models/MiniCPM5-15B-A2.5B \
    --outfile models/MiniCPM5-15B-A2.5B-local-BF16.gguf --format BF16
python3 -m tools.converter.minicpm5_moe.convert "$assets/MiniCPM5-15B-A2.5B-BF16.gguf" \
    --outfile models/MiniCPM5-15B-A2.5B-local-Q4_K_M.gguf --format Q4_K_M
```

The output directory must exist and have space for the output and any intermediate BF16 GGUF. A packed preset that needs calibration accepts `--imatrix PATH`. For a dense GGUF source, `--dry-run` checks llama.cpp's quantization plan and output size. The [validation report](validation.md#export-coverage) lists the full exports, hashes and remaining formats.
