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

The gates are fixed from the SenseNova Loop oracle. With `peak` and `rms` measured over the reference vocabulary logits, the strict gate requires exact greedy IDs, finite logits, max absolute error at most `0.001 + 0.0001 × peak`, and RMSE at most `0.00001 + 0.0001 × rms`. Packed weights, BF16 activations and F16 KV use the lossy gate. The reference argmax must rank in the first five native IDs, cosine must be at least `0.995`, max absolute error must be at most `0.1 + 0.05 × peak`, and RMSE must be at most `0.02 + 0.02 × rms`. The summary also records exact sequence agreement, top-1 margins, relative L2 and KL. [Loop oracle](../sensenova_loop/compare.py)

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
        --reference-dir "$work/q4-cpu-f32" --cpu-dir "$work/q4-cpu-f32" \
        --compute "$policy" --expect-backend "$expected" --expect-graph host \
        --case chat --kv f32
done
```

The host scheduler can offload regular projections and routed-expert gate, up and down projections. Attention, KV, expert routing, correction-bias tie-breaking, score normalization, rank-order weighted reduction and the output head remain on CPU. `--cpu-dir` compares the native CLI logits with the saved Rust CPU trace up to the point where the token histories diverge. The receipt counts completed projections, backend calls by stage and Vulkan submissions.

The focused selected-expert Vulkan suite covers 19 packed formats on MoltenVK. Q8_K activation quantization is shared across a heterogeneous gate/up group. Q4_K, Q5_K and Q6_K execute all selected slots in one dispatch, with Q4_K/Q5_K using cooperative kernels. Q8_0 and the other block formats use their projection-specific activation contract. Auto falls back to CPU experts when the selected device path is unavailable, while strict Vulkan reports the error. The focused suite exercises changing selected-expert IDs, multiple row groups, shared and per-slot activation layouts, mixed-format fallback, descriptor capacity and arena bounds.

The Q4_K_M benchmark at `0ce4d93` uses `target/minicpm5-oracle/perf-final-audit/run_benchmark.py` and stores receipts under `target/minicpm5-oracle/perf-final-audit/`. It runs that server with four threads, F16 KV, prefill batch 8, temperature zero and three measured 64-token requests per policy. The server receives the highest throughput and latency tiers with `taskpolicy`, and `ToDesk_Session` is temporarily moved to background QoS and restored after the run. Other system activity is not controlled, so the measurements are not claimed to be absolutely noise-free. CPU/Auto/Vulkan medians are `4.007015 s`, `10.590031 s` and `11.529232 s`, or `15.971988`, `6.043419` and `5.551107` completion tokens per second. CPU remains `2.643x` faster than Auto and `2.877x` faster than strict Vulkan in this run. The receipt records the benchmark binary SHA-256 and a deterministic hash of the source tree used to build it. See [Host Vulkan performance](validation.md#historical-host-vulkan-performance) for the samples, cold upload timings and trace counters.

Set `RMI_MINICPM5_DEVICE_GRAPH=1` and use `--expect-graph resident --expect-backend Vulkan` to check the experimental resident path. It uploads and reuses weights across server requests, keeps attention/KV and routed experts on the device, and reads back final-row logits for sampling. It requires device memory for the packed weights and session KV. Q4_K_M completed CLI, JSON and SSE with the expected four IDs. IQ2_XXS still differs on the second token. Both exceed the logit tolerances. The focused tests exercise the stages and reuse on synthetic weights. [Device results](validation.md#resident-vulkan)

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

On ARM with NEON dotprod, `RMI_MINICPM5_GGML_ORDER=1` selects the CPU reference arithmetic for F32 KV and packed activations. It changes F32 router batching, Q4_K and Q6_K reductions, attention value accumulation, K-quant SwiGLU and expert reduction. It incurs extra work, especially for long histories. The environment switch and the probe's tie policy are independent. The summary records both. Run each with a fresh output directory.

```sh
model="$assets/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
RMI_MINICPM5_GGML_ORDER=1 python3 tools/oracle/minicpm5_moe/verify.py \
    "$model" "$oracle" "$work/q4-ordered-id-ties" --compute cpu --kv f32 \
    --case raw --case chat --cli-only --dump-hidden --stable-router-ties
RMI_MINICPM5_GGML_ORDER=1 python3 tools/oracle/minicpm5_moe/verify.py \
    "$model" "$oracle" "$work/q4-ordered-stock" --compute cpu --kv f32 \
    --case raw --case chat --cli-only --dump-hidden
```

The stock run exits 1 on the recorded M4. See [Q4_K_M diagnostics](validation.md#q4_k_m-reference-arithmetic) and [server timings](validation.md#current-server-performance).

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

The retained Q4_K_M long-context run used 1,068 prompt tokens, selected `[129968,1497]`, and reached RMSE `0.242536` and `0.261934`. Rust took `699.123 s` and llama.cpp took `441.021 s`. The full-vocabulary gate still fails.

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

The final default release-fast library run passed 2,251 tests with 156 ignored and zero failures. The Vulkan-feature suite passed 2,423 tests with 380 ignored and six failures that reproduce at clean baseline `127a815`. The Python harness passed 24 tests. Both existing binaries build with `parity-trace,vulkan`.

The final Q3_K_S receipts match the llama.cpp prompt and greedy IDs `[16660,33]` on CPU and host Vulkan. CPU RMSE is `0.319244` and `0.280818`. Host Vulkan uses 556 device linears and 557 submissions with RMSE `0.406496` and `0.311945`. Q2_K host Vulkan selected `[608,1688]` with RMSE `0.516739` and `0.451536`. IQ4_XS selected `[16660,33]` on CPU and host Vulkan with maximum RMSE `0.250710` and `0.320481`. These cases retain exact IDs but fail the full-vocabulary lossy gate.

After the final upstream sync, the Qwen3-0.6B Q8_0 regression again matched prompt and output text on CPU and host Vulkan with F16 KV, including 24 byte-identical CPU logit rows and four byte-identical Vulkan rows. CLI stdout differs only in model-load and elapsed-time lines.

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
