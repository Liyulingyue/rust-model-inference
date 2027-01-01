# MiniCPM5-15B-A2.5B verification


The converter and reference probe run independently. End-to-end Rust comparisons require the runtime from [MiniCPM5 model support](https://github.com/Liyulingyue/rust-model-inference/pull/359).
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

### What the checks measure

- Compare lossy operators on the same input. The shared K-quant projection tests use `abs(actual - reference) <= 0.003 + 0.003 × abs(reference)`. More specific tests retain their tighter bounds. Both sides must be finite and shapes must match.
- For native Q8_K and Q8_0, check sign, scale, zero blocks, code range and reconstructed values. Allow half a quantization step plus the error in storing the scale and a 0.0001-step rounding allowance. The native SwiGLU fixture uses `1e-5 + 1e-4 × abs(reference)`. A different packed code at a rounding boundary can still satisfy this bound.
- Check tokenization, row offsets, causal histories, expert indices on unambiguous inputs, and token/status encoding exactly. Correction bias ranks experts. Only the unbiased probabilities enter the normalized weighted sum. For JEV the selected label must maximize the native candidate scores. Equal maxima are allowed.
- Run the stock end-to-end logit comparison separately. When a greedy token differs, replay the native prefix in llama.cpp. A later logit row with different input tokens cannot establish a numerical error.

The full-vocabulary gates come from the SenseNova Loop oracle. With `peak` and `rms` measured over the reference vocabulary logits, the strict gate requires exact greedy IDs, finite logits, max absolute error at most `0.001 + 0.0001 × peak`, and RMSE at most `0.00001 + 0.0001 × rms`. Packed weights, BF16 activations and F16 KV use the lossy gate. The reference argmax must rank in the first five native IDs, cosine must be at least `0.995`, max absolute error must be at most `0.1 + 0.05 × peak`, and RMSE must be at most `0.02 + 0.02 × rms`. The summary also records exact sequence agreement, top-1 margins, relative L2 and KL. [Loop oracle](../sensenova_loop/compare.py)

The chat case exercises CLI, `/v1/chat/completions` JSON and SSE, and a context overflow rejection. `--jev` tests the single-choice and grouped CLI and HTTP routes, compares their exact prompt IDs, and checks the reported choices and probabilities against the candidate logits. It records the choices, probability deltas and full-logit metrics against llama.cpp. The command exits with status 1 when a gate fails and writes `summary.json` with the results.

`--compute auto --expect-backend Cpu` checks fallback on a CPU-only build or host. For Vulkan and Auto device runs, build with `--features parity-trace,vulkan`. On macOS with a local Vulkan loader, use a Python executable that preserves `DYLD_LIBRARY_PATH` for child processes and set `VK_DRIVER_FILES` to the MoltenVK ICD. The recorded runs used a standalone CPython 3.12.16, Vulkan loader 1.4.363.0 and MoltenVK 1.4.2. Set `VULKAN_PYTHON`, `VULKAN_LOADER_DIR` and `VULKAN_ICD` to the paths for that setup.

```sh
cargo build --locked --profile release-fast --features parity-trace,vulkan \
    --bin rust-model-inference --bin rust-model-server
export DYLD_LIBRARY_PATH="$VULKAN_LOADER_DIR" VK_DRIVER_FILES="$VULKAN_ICD"
model="$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/verify.py \
    "$model" "$oracle" "$work/q4-resident-f32" \
    --reference-dir "$work/q4-cpu-f32" --cpu-dir "$work/q4-cpu-f32" \
    --compute vulkan --expect-graph resident --kv f32 --jev
for policy in vulkan auto; do
    expected=Vulkan
    if [ "$policy" = auto ]; then expected=mixed; fi
    RMI_MINICPM5_DEVICE_GRAPH=0 "$VULKAN_PYTHON" tools/oracle/minicpm5_moe/verify.py \
        "$model" "$oracle" "$work/q4-host-$policy-f32" \
        --reference-dir "$work/q4-cpu-f32" --cpu-dir "$work/q4-cpu-f32" \
        --compute "$policy" --expect-backend "$expected" --expect-graph host \
        --case chat --kv f32
done
```

## Resident Vulkan

`--compute vulkan` first attempts a resident graph. If the device cannot accommodate the graph shape or estimated allocation, the default policy reports why and tries the Vulkan host scheduler. Set `RMI_MINICPM5_DEVICE_GRAPH=1` with strict Vulkan to require residency or `0` to select the host scheduler. Auto uses host scheduling by default. The examples expect the mix of CPU and Vulkan projections observed on Apple M4. Other devices may make different Auto decisions. `--cpu-dir` compares Rust CPU and device logits only over identical token histories.

The resident graph keeps embeddings, rotary coefficients, attention, KV, routing, expert projections, reduction, the output head and ordinary sampling on the device. The host supplies token IDs and seeded draws. Top-K filtering precedes nucleus filtering and temperature. A draw too close to an F32 probability boundary is replayed in F64 on the host with the original draw. JEV and explicit logit traces also read the vocabulary. The host scheduler offloads regular projections and routed experts while keeping attention, KV, routing, reduction, output head and sampling on CPU. [Device verification](validation.md#resident-vulkan)

The routed-expert window is opt-in: set `RMI_MINICPM5_EXPERT_WINDOW=1` to force `expert_window=true`. It is off by default and no device or memory heuristic enables it. This still runs the projections and routing on the GPU. It adds a fence and an expert-ID readback for each routed layer and row stage, then the host stages only the selected weights into one reusable layer buffer, packed into compact `selected` slots (the selection region carries the slot numbers). The startup message and traced counters identify the window. Include `host_write_bytes` in addition to static uploads when comparing these runs. Each session has its own scratch buffer. The window needs a host-mapped arena.

To repeat the packed-weight sweep, build the two release programs below and use the local exports listed in [the conversion table](validation.md#export-coverage). Run one GGUF at a time. The older CPU fixtures use F16 KV for Q3_K_S and four steps for Q4_0. A failed numerical gate returns 1 and leaves its measurements in `summary.json`. A missing summary indicates that the run did not finish.

```sh
for fmt in IQ1_M IQ1_S IQ2_M IQ2_S IQ2_XS IQ2_XXS IQ3_M IQ3_S IQ3_XS IQ3_XXS IQ4_NL IQ4_XS \
           Q2_K Q2_K_S Q3_K_L Q3_K_M Q3_K_S Q4_K_M Q4_K_S Q5_K_M Q5_K_S Q6_K Q1_0 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0; do
    kv=f32
    steps=2
    if [ "$fmt" = Q3_K_S ]; then kv=f16; fi
    if [ "$fmt" = Q4_0 ]; then steps=4; fi
    file="$assets/local-conversions/MiniCPM5-15B-A2.5B-$fmt.local.gguf"
    out="$work/resident-matrix/$fmt"
    RMI_MINICPM5_DEVICE_GRAPH=1 "$VULKAN_PYTHON" tools/oracle/minicpm5_moe/verify.py \
        "$file" "$oracle" "$out" --bin-dir target/release --compute vulkan --expect-graph resident \
        --kv "$kv" --steps "$steps" --case chat --cli-only || {
        test -s "$out/summary.json" || exit 1
        printf 'Review numerical gates in %s/summary.json\n' "$out"
    }
done
```

For the [floating-point exports](validation.md#floating-point-results-with-native-activations), run the two-step raw prompt with F32 KV. The local ModelScope BF16 conversion and the official BF16 GGUF are different files. The loop checks the original llama.cpp reference first. Keep the optional expert-ID tie diagnostic in a separate directory.

```sh
for variant in F16.local F32.local BF16.modelscope BF16; do
    folder="$assets/local-conversions"
    if [ "$variant" = BF16 ]; then folder="$assets"; fi
    file="$folder/MiniCPM5-15B-A2.5B-$variant.gguf"
    out="$work/resident-float/$variant"
    RMI_MINICPM5_DEVICE_GRAPH=1 "$VULKAN_PYTHON" tools/oracle/minicpm5_moe/verify.py \
        "$file" "$oracle" "$out" --bin-dir target/release --compute vulkan --expect-graph resident \
        --case raw --cli-only --steps 2 --kv f32 --threads 4 --context 512 --batch-size 8 || {
        test -s "$out/summary.json" || exit 1
        printf 'Review numerical gates in %s/summary.json\n' "$out"
    }
done
```

For F16 and F32, repeat with `--dump-hidden --stable-router-ties` and a fresh output directory to compare against a probe that orders equal expert scores by ID. This option changes only the reference. To compare Vulkan logits directly with Rust CPU, add `--cpu-dir` pointing to a matching CPU run of the same GGUF, KV format, prompt and steps.

### Performance reproduction

Build both existing programs in the same profile. Run throughput and transfer measurements separately. A fresh server per policy receives a cold one-token call, a warmup and three measured pairs of one-token and full requests. The output includes usage counts and decoded text. Keep other model loads and compilations idle while measuring.

```sh
cargo build --locked --release --features parity-trace,vulkan \
    --bin rust-model-inference --bin rust-model-server
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/throughput" \
    --mode vulkan --mode cpu --repeat 3 --tokens 64
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/reversed" \
    --mode cpu --mode vulkan --repeat 3 --tokens 64
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/short" \
    --mode cpu --mode vulkan --repeat 3 --tokens 32
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/stream" \
    --mode vulkan --mode cpu --repeat 3 --tokens 64 --stream
RUST_GPU_TILED=0 "$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/short-untiled" \
    --mode vulkan --repeat 3 --tokens 32
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/host-and-auto" \
    --mode host --mode auto --repeat 3 --tokens 64

"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/counters" \
    --mode vulkan --repeat 1 --tokens 4 --trace
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/copied" \
    --mode vulkan --resident-weights copy --repeat 1 --tokens 4 --trace
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/ranked" \
    --mode vulkan --repeat 1 --tokens 16 --trace --temperature 0.7 --top-k 32 --top-p 0.9 --seed 42
```

Compare the text in `summary.json` as well as the token counts. Different greedy choices change later expert assignments. Check that the short replies match before interpreting them as a same-output comparison. Reversing the order of the longer runs helps detect sensitivity to the file cache. On macOS, add `--process-io` to record server disk reads and page-ins outside each timed HTTP call. The per-request `process_io` object in `summary.json` reports the changes in `ri_diskio_bytesread` and `ri_pageins` from `proc_pid_rusage` with `RUSAGE_INFO_V2`, plus the resident size and physical footprint after the request. All sizes are in bytes. Each policy's `task_usage_medians` excludes cold start and warmup. These counters describe the server process. Use `--trace` in a separate run to measure host-to-device transfers.

With `--stream`, the Rust server reports token counts in the final SSE usage event. The client timestamps nonempty text deltas. Empty role changes, the finish marker and usage do not count as text. `median_first_text_seconds` measures time to visible text on the full requests. `median_post_first_text_tps` divides the remaining token count by the time between the first and last visible deltas. It is omitted from comparisons if any measured response has fewer than two deltas or its delta count differs from the completion token count. These are client-side timings and include HTTP delivery.

To exercise longer attention windows, send the long fixture as a user message. The HTTP template adds tokens to the raw sequence in the numerical comparison. The single pair below is a latency check.

```sh
long_prompt=$("$VULKAN_PYTHON" -c 'from tools.oracle.minicpm5_moe.verify import PROMPTS; print(PROMPTS["long"]["prompt"], end="")')
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/long-stream" \
    --mode vulkan --mode cpu --repeat 1 --tokens 2 --context 2048 --batch 64 \
    --prompt "$long_prompt" --stream
```

`--mode vulkan` exercises the default strict Vulkan path, `--mode resident` explicitly requires residency, and `--mode host` selects Vulkan with host scheduling. Add `--mode auto` to measure the automatic policy. The script creates a new output directory. It rejects incomplete generations and changed prompt lengths within a series. A host fallback in either Vulkan series is reported as an error even when tracing is off. Use `--prompt` with a suitable fixture when testing another model variant. [Timings and transfer counts](validation.md#current-server-performance)

The first request includes weight setup and faults in pages for the model's first forward pass. Later requests start with fresh KV. With `--trace`, compare `weight_reused`, `mapped_weight_bytes` and the first step's `static_upload_bytes` separately. The mapped byte count is the size of the live views, so it can remain nonzero when a request copies no static data. A zero count indicates the ordinary upload path. `--resident-weights mapped` allows imports when supported and `--resident-weights copy` disables them. Use a fresh process for each comparison.

For the CPU reference, enable the server in the pinned CMake build created by `build_oracle.sh`. Keep the same native CPU settings. Disable the UI build and asset downloads.

```sh
"${CMAKE:-cmake}" -S tools/oracle/minicpm5_moe -B "$work/cpu-build" \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
"${CMAKE:-cmake}" --build "$work/cpu-build" --target llama-server --parallel 3
"$VULKAN_PYTHON" tools/oracle/minicpm5_moe/benchmark.py "$model" "$work/llama-throughput" \
    --llama-server "$work/cpu-build/bin/llama-server" --repeat 3 --tokens 64
```

The reference uses the same HTTP endpoint, no-thinking user message, greedy decoding and request order. It disables prefix caching, sets one slot and requires the reported prefill count to equal prompt usage on every request. Use the measured end-to-end rate to compare servers. The decode-only estimate divides the 63 remaining tokens by the difference between the two warm medians.

### Numerical diagnostics

Use `--oracle-only` to capture llama.cpp before the Rust binaries are ready. Pass its output as `--reference-dir` to a later run with the same model and settings. A request with `steps: 0` and `manifest: true` sent directly to the probe reports all GGUF tensor names, shapes and types without reading the weight payload.

`--dump-hidden` records relative L2 and maximum absolute error at block outputs and at attention and FFN checkpoints in the first three layers. It also records selected expert IDs and the reference score gap at the top-k cutoff. `--stable-router-ties` is an optional diagnostic for CLI runs including chat and raw prompts. The probe orders exact score ties by ascending expert ID, matching the Rust tie rule. The receipt labels the diagnostic with `router_tie_break: expert_id`. The default probe uses llama.cpp's native order.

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

The [earlier ARM arithmetic experiment](validation.md#q4_k_m-reference-arithmetic) is historical. The current CPU path uses the regular prepared projections, softmax over visible positions, SwiGLU and vector multiply-add. The tie diagnostic still operates on the llama.cpp probe only.

To reproduce the IQ2_XXS [expert comparison](validation.md#iq2_xxs-same-history-replay), build with `parity-trace,vulkan` and configure the Vulkan loader as above. The `expert_rows` checkpoint contains the selected projections before weighting, flattened in rank order for each token. Tracing reads back device buffers and adds submission boundaries. Run benchmarks with tracing disabled.

```sh
for backend in cpu vulkan; do
    RMI_MINICPM5_DEVICE_GRAPH=1 RMI_PARITY_TRACE="$work/isolate-$backend.jsonl" \
    RMI_PARITY_FILTER='minicpm5_moe.attn_gated,minicpm5_moe.ffn_inp,minicpm5_moe.ffn_norm,minicpm5_moe.ffn_moe_logits,minicpm5_moe.expert_rows,minicpm5_moe.hidden,minicpm5_moe.logits' \
    target/release-fast/rust-model-inference \
        --model "$assets/local-conversions/MiniCPM5-15B-A2.5B-IQ2_XXS.local.gguf" \
        --compute "$backend" --kv-cache f16 --threads 4 --prefill-batch-size 8 \
        --max-context 128 --prompt A --bench --max-tokens 2 --temp 0 --seed 42 --repetition-penalty 1
done
```

Use `--case long --context 2048 --batch-size 64 --steps 2 --cli-only` to compare multi-chunk raw prefill and a decode step over a longer history.

The release Vulkan run selected `[129968,1497]` and reached RMSE `0.414297` and `0.446258` with F16 KV. The earlier CPU/F16 KV Q4_K_M long-context run used 1,068 prompt tokens, selected `[129968,1497]`, and reached RMSE `0.242536` and `0.261934`. Rust took `699.123 s` and llama.cpp took `441.021 s`. The full-vocabulary gate still fails.

## Tool calls and official BF16 reference

The tool fixture tests OpenAI-style HTTP JSON and SSE, including a second request with the assistant call and a fixed client tool result.

```sh
python3 tools/oracle/minicpm5_moe/verify_tools.py \
    "$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" "$work/q4-xml-tools" \
    --server target/release-fast/rust-model-server
```

The final Q4_K_M CPU/F32 run passed tool-call JSON, tool-call SSE, tool-result continuation JSON and tool-result continuation SSE. The first prompt matched all 231 llama.cpp token IDs and the continuation matched all 70. Focused prompt/parser regressions cover CDATA, typed arguments, named and required choices, split SSE fragments and literal XML passthrough.

The official BF16 reference uses the ModelScope safetensors, Transformers 5.25.0, Torch 2.11.0 and Accelerate 1.16.0. It runs eager attention and experts on CPU and offloads decoder-layer weights to disk. The offload directory must be new and its parent must have at least 30 GB free. Use a repository-local Python environment. The reference emits one full-vocabulary row per step and compares identical token histories when given `--cpu-dir`.

```sh
HF_HUB_OFFLINE=1 HF_DEACTIVATE_ASYNC_LOAD=1 \
    "$HF_PYTHON" -m tools.oracle.minicpm5_moe.hf_reference \
    "$MINICPM5_HF_DIR" "$work/hf-bf16-raw" --offload-dir "$OFFLOAD_DIR" \
    --case raw --steps 2 --cpu-dir "$work/bf16-cpu-f32"
```

The official reference and Rust BF16 GGUF selected `[242,42]`. Their RMSE was `0.247403` and `0.202956`, above the `0.061654` and `0.059742` limits.

## Validation summary

See the [Qwen3 Q3_K reproduction](validation.md#q3_k-cross-model-regression) and [post-merge HTTP and MoltenVK regressions](validation.md#pr-review-and-upstream-merge).

The [verification report](validation.md#verification-and-regressions) records library results, baseline failures, targeted device tests, shader checks and the Python suite.

The Q3_K_S host receipts match the llama.cpp prompt and greedy IDs `[16660,33]` on CPU and host Vulkan. CPU RMSE is `0.319244` and `0.280818`. Host Vulkan uses 556 device linears and 557 submissions with RMSE `0.406496` and `0.311945`. Q2_K host Vulkan selected `[608,1688]` with RMSE `0.516739` and `0.451536`. IQ4_XS selected `[16660,33]` on CPU and host Vulkan with maximum RMSE `0.250710` and `0.320481`. These cases retain exact IDs but fail the full-vocabulary lossy gate.

After the review sync, the Qwen3-0.6B Q8_0 regression again matched prompt and output text on CPU and host Vulkan with F16 KV, including 24 byte-identical CPU logit rows and four byte-identical Vulkan rows. CLI stdout differs only in model-load and elapsed-time lines.

## Conversion

The wrapper calls the same pinned `convert_hf_to_gguf.py` for a local HF safetensors directory. It uses the pinned `llama-quantize` for mixed K/IQ exports or for re-encoding a floating-point GGUF. Install the llama.cpp converter requirements in a local Python environment compatible with the pinned requirements. The dense-GGUF path needs only the probe, quantizer and Python standard library.

```sh
python3 -m tools.converter.minicpm5_moe.convert models/MiniCPM5-15B-A2.5B \
    --outfile models/MiniCPM5-15B-A2.5B-local-BF16.gguf --format BF16
python3 -m tools.converter.minicpm5_moe.convert "$assets/MiniCPM5-15B-A2.5B-BF16.gguf" \
    --outfile models/MiniCPM5-15B-A2.5B-local-Q4_K_M.gguf --format Q4_K_M
```

The output directory must exist and have space for the output and any intermediate BF16 GGUF. A packed preset that needs calibration accepts `--imatrix PATH`. For a dense GGUF source, `--dry-run` checks llama.cpp's quantization plan and output size. The [validation report](validation.md#export-coverage) lists the full exports, hashes and CPU comparisons.

All 31 presets passed full conversion, readback of 418 tensors per file and raw and chat tokenizer checks. The export table records SHA-256 hashes for each file. The additional two-step CPU chat sweep matched all 24 prompts and 22 greedy sequences. Q5_K_M and IQ1_M differed at the first step. All 24 exceeded the full-vocabulary tolerances. [Per-format results](validation.md#additional-cpu-chat-sweep)

Run the sweep fixture for one local GGUF with the existing verifier.

```sh
python tools/oracle/minicpm5_moe/verify.py "$GGUF" "$ORACLE" "$OUT" \
  --case chat --compute cpu --cli-only --kv f32 --steps 2
```
