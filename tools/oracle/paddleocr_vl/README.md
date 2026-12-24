# PaddleOCR-VL-1.8 oracle

The checkpoint is PaddlePaddle's 0.9B element recognizer. The reference is the model card's Transformers 5.25.0 implementation running on PyTorch CPU in F32. The reference script uses the installed Transformers graph and its processor with local files, greedy decoding and KV caching. For GGUF it loads the original graph and independently dequantizes each parameter with `gguf-py`. The Rust model uses the same activation and KV precision. See the [latest validation results](validation.md#resident-vision-compact-readback-and-layer-local-kv-2026-12-11) and [CLI and HTTP usage](../../../docs/usage/paddleocr-vl.md).

## Prepare the checkpoint and tools

Run the commands in Bash from the repository root. The ModelScope snapshot is `d3ae8884f5c465fbbc45b4ce6bf1639c3642bb89`. Rust reads the config, tokenizer, template and `model.safetensors`. Transformers also uses the processor and tokenizer sidecars. The source manifest and measured sizes are available in [source.sha256](source.sha256) and [validation.md](validation.md).

```bash
model="$PWD/models/PaddleOCR-VL-1.8"
work="$PWD/target/paddleocr-vl"
oracle=tools/oracle/paddleocr_vl
source_checks="$PWD/$oracle/source.sha256"
rev=d3ae8884f5c465fbbc45b4ce6bf1639c3642bb89
mkdir -p "$model" "$work"
while read -r digest file; do
  if [ ! -f "$model/$file" ]; then
    curl -fLSs --retry 3 --connect-timeout 15 \
      "https://www.modelscope.cn/models/PaddlePaddle/PaddleOCR-VL-1.8/resolve/$rev/$file" \
      -o "$model/$file.part" && mv "$model/$file.part" "$model/$file" || exit 1
  fi
done < "$source_checks"
(cd "$model" && shasum -a 256 -c "$source_checks") || exit 1

python3.12 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.15.0' 'torchvision==0.29.2'
"$py" -m pip install 'transformers==5.25.0' 'gguf==0.19.0' 'numpy==2.5.5' \
  'pillow==13.0.0' 'tokenizers==0.23.3' 'safetensors==0.8.0' 'sentencepiece==0.2.3'

cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
```

`torch` and `torchvision` must come from the same index. Installing `torch` from the CPU wheel and `torchvision` from PyPI mixes two libtorch builds and the `torchvision::nms` operator goes missing, which makes `transformers` fail to import `AutoProcessor`.

For CPU-only validation use `--features parity-trace` and loop over `cpu` below. The macOS device test used the Vulkan Loader 1.4.363 and the MoltenVK 1.4.2 hardware driver. Install or unpack them in the workspace and point these variables at their locations. Run the binaries directly or launch them from the Python harness so macOS preserves the library search path.

```bash
export DYLD_LIBRARY_PATH="$work/vulkan/vulkan-loader/1.4.363.0/lib"
export VK_DRIVER_FILES="$work/vulkan/molten-vk/1.4.2/etc/vulkan/icd.d/MoltenVK_icd.json"
```

## Run the matrix

Generate small synthetic documents. The recorded fixtures were rendered with Pillow 13.0.0 / FreeType 2.14.3 and Menlo Regular (face 0 of `Menlo.ttc`, SHA-256 `f2d400484a6aace67980730ec0a9ef24ce9e535a2604f118e6fdc2510021b85f`). Another font can be used to compare new runs against freshly generated references. The recorded `ocr.png` SHA-256 is `da61b2133f7839a0079f81a855a282e94f8767637b14d2ab29308a0552ea21d2`; it identifies that Menlo, Pillow and FreeType combination only, so it will not match a Linux render. `Menlo.ttc` ships with macOS only.

When a different font is used, the acceptance gates still apply, but the recorded values split into two groups:

| Quantity | Depends on the font | Recorded value |
| --- | --- | --- |
| Normalized pixel max-abs error, `spotting` fixture | no | `5.92e-8` |
| Normalized pixel max-abs error, `resize` fixture | no | `0.00784319` |
| Logit rRMSE, `resize` fixture | yes | `7.05e-5` on the M4 |
| Logit rRMSE, model-card image | no, the image is downloaded | `1.13e-4` on the M4 |

```bash
"$py" "$oracle/fixtures.py" "$work/fixtures" /System/Library/Fonts/Menlo.ttc
policies='cpu auto vulkan'
jev_device=(--device)
for dtype in original f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q6_k; do
  weights="$model"
  gguf_args=()
  if [ "$dtype" != original ]; then
    weights="$work/gguf/paddleocr-vl-1.8-$dtype.gguf"
    if [ ! -f "$weights" ]; then
      "$py" -m tools.converter.paddleocr_vl.convert "$model" "$weights" --type "$dtype" || exit 1
    fi
    gguf_args=(--gguf "$weights")
  fi
  ref="$work/reference/$dtype"
  "$py" "$oracle/reference.py" "$model" "$ref" "${gguf_args[@]}" \
    --inputs "$work/fixtures" --sample ocr || exit 1
  out="$work/replay/ocr/$dtype"
  for policy in $policies; do
    device_args=()
    if [ "$policy" != cpu ]; then
      device_args=(--device --cpu-trace "$out/cpu/trace.jsonl")
    fi
    "$py" "$oracle/verify.py" "$weights" "$work/fixtures/ocr.png" "$ref/ocr" \
      "$out/$policy" --compute "$policy" --http --stream "${device_args[@]}" || exit 1
  done
  "$py" "$oracle/verify_jev.py" "$model" "$weights" "$work/fixtures/ocr.png" \
    "$work/replay/jev/$dtype" --compute $policies "${jev_device[@]}" || exit 1
done
```

For a CPU-only build set `policies=cpu` and `jev_device=()`. The device gate checks the vision graph, all prefill rows, and every decode step independently for CLI, JSON, and SSE. The first CLI pass reads logits for numeric comparison. The second CLI pass and both HTTP requests exercise production top-1 selection and require a four-byte readback for every generated decision. Text and image JEV requests still read full logits. Floating-point results use the tolerances in [validation.md](validation.md).

Replay the other fixtures with the original checkpoint. The model card image exercises a longer prefill on a 1200×900 document.

```bash
"$py" "$oracle/reference.py" "$model" "$work/reference/original" \
  --inputs "$work/fixtures" --sample resize table formula chart seal spotting || exit 1
mkdir -p "$work/fixtures-official"
curl -fLsS --retry 3 \
  https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/paddle_general_ocr_001.png \
  -o "$work/fixtures-official/ocr.png" || exit 1
printf '%s  %s\n' 1fe8bc3111a1b78ab49d931d1ff0f8728e5d1b77e914c8d10b6a55b94a97214b \
  "$work/fixtures-official/ocr.png" | shasum -a 256 -c - || exit 1
"$py" "$oracle/reference.py" "$model" "$work/reference/official" \
  --inputs "$work/fixtures-official" --sample ocr --max-tokens 48 || exit 1
for fixture in resize table formula chart seal spotting official; do
  image="$work/fixtures/$fixture.png"
  ref="$work/reference/original/$fixture"
  sample="$fixture"
  budget=24
  if [ "$fixture" = official ]; then
    image="$work/fixtures-official/ocr.png"
    ref="$work/reference/official/ocr"
    sample=ocr
    budget=48
  fi
  out="$work/replay/tasks/$fixture"
  for policy in $policies; do
    device_args=()
    if [ "$policy" != cpu ]; then
      device_args=(--device --cpu-trace "$out/cpu/trace.jsonl")
    fi
    "$py" "$oracle/verify.py" "$model" "$image" "$ref" "$out/$policy" \
      --sample "$sample" --max-tokens "$budget" --compute "$policy" --http --stream \
      "${device_args[@]}" || exit 1
  done
done
```

Replay the six synthetic fixtures with Q4_K and Q8_0 using the GGUFs exported above. Each format has its own reference and CPU trace.

```bash
for dtype in q4_k q8_0; do
  weights="$work/gguf/paddleocr-vl-1.8-$dtype.gguf"
  ref="$work/reference/$dtype"
  "$py" "$oracle/reference.py" "$model" "$ref" --gguf "$weights" \
    --inputs "$work/fixtures" --sample resize table formula chart seal spotting || exit 1
  for fixture in resize table formula chart seal spotting; do
    out="$work/replay/tasks/$dtype/$fixture"
    for policy in $policies; do
      device_args=()
      if [ "$policy" != cpu ]; then
        device_args=(--device --cpu-trace "$out/cpu/trace.jsonl")
      fi
      "$py" "$oracle/verify.py" "$weights" "$work/fixtures/$fixture.png" "$ref/$fixture" \
        "$out/$policy" --sample "$fixture" --compute "$policy" --http --stream \
        "${device_args[@]}" || exit 1
    done
  done
done
```

For transport and error checks, add `--stdin --errors` to the OCR replay. For a Vulkan build with an unavailable driver, run the Auto replay with `VK_DRIVER_FILES="$work/missing-icd.json"` and the `--fallback` flag. Strict Vulkan should report the missing driver in both entry points.

```bash
cargo test --locked --profile release-fast --lib
cargo test --locked --profile release-fast --test paddleocr_vl_cli
cargo test --locked --profile release-fast --features vulkan,parity-trace --test paddleocr_vl_cli
RMI_PADDLEOCR_VL_MODEL="$model" cargo test --locked --profile release-fast --lib \
  tokenizer_matches_pinned_processor_for_whitespace_unicode_and_media -- --ignored
"$py" -m unittest tools.converter.paddleocr_vl.test_convert
```

The resident tests exercise mixed projection formats, logical cache reset, and recovery from partial device execution. Run them with the hardware ICD configured.

```bash
for test in resident_dense_mixed_groups_match_single_and_chunked_prefill \
    resident_dense_top1_reads_one_word_and_rejects_non_finite_logits \
    interpolated_positions_and_merge_match_rectangular_cpu_layout \
    external_kv_matches_in_arena_attention_at_last_slot_and_after_reset; do
  cargo test --locked --profile release-fast --features vulkan,parity-trace --lib \
    "$test" -- --ignored || exit 1
done
RMI_PADDLEOCR_VL_MODEL="$model" \
  cargo test --locked --profile release-fast --features vulkan,parity-trace --lib \
  resident_decoder_replays_after_partial_prefill_and_decode_failures -- --ignored
```

### Replay context capacity and chunked prefill

The first replay allocates the largest request budget on the M4. It uses the short invoice oracle because the sequence reaches EOS after 18 decisions for either generation budget. The M4 takes the per-layer cache path and allocates 131,071 slots for 157 input tokens plus 130,915 possible output tokens. Budget at least 4.5 GiB for F32 KV, plus weights and workspace, and run this separately from other memory-intensive checks. `--require-kv-layout per_layer` is intended for a device where this budget exceeds a single descriptor range and each K or V plane fits.

```bash
"$py" "$oracle/verify.py" "$model" "$work/fixtures/ocr.png" \
  "$work/reference/original/ocr" "$work/replay/max-context" --compute vulkan \
  --max-context 131072 --max-tokens 130915 --require-kv-layout per_layer --http --stream
```

A separate replay exercises 2,079 actual input tokens followed by five decode steps after prefill. Prepending text to the instruction avoids using a larger image to test the decoder.

```bash
"$py" -c 'print("text " * 1920 + "\nOCR:", end="")' > "$work/long-instruction.txt"
"$py" "$oracle/reference.py" "$model" "$work/reference/long" --inputs "$work/fixtures" \
  --sample ocr --max-tokens 6 --instruction-file "$work/long-instruction.txt" || exit 1
for policy in cpu vulkan; do
  device_args=()
  if [ "$policy" = vulkan ]; then
    device_args=(--cpu-trace "$work/replay/long/cpu/trace.jsonl")
  fi
  "$py" "$oracle/verify.py" "$model" "$work/fixtures/ocr.png" "$work/reference/long/ocr" \
    "$work/replay/long/$policy" --compute "$policy" --max-tokens 6 \
    --instruction-file "$work/long-instruction.txt" --http --stream "${device_args[@]}" || exit 1
done
```

## Measure wall-clock time

Compare the original checkpoint on the invoice fixture. Use the same Cargo profile, four threads, and disable tracing for both revisions. Keep the Vulkan environment above for the device runs. Measure each CLI trial from process launch to exit, including startup. For the December 11 paired test, build control revision `0689f869d4fdd1a95e77166151d3ed89ac971754` in a separate source and target directory. The December 10 resident-decoder test used control revision `e599825e7bd487b87bc102a2d84a335a12e3afab`. Alternate the two builds and rotate the policy order across the three repeats. The recorded samples use Python's `time.perf_counter` around each subprocess. On macOS, a subprocess launched directly from Python inherits `DYLD_LIBRARY_PATH`. [Samples and setup](performance.json)

```bash
"$py" - "$model" "$work" "$oracle" <<'PY'
from pathlib import Path
import subprocess
import sys
from time import perf_counter

model, work, oracle = sys.argv[1:]
work = Path(work)
fixtures = work / "fixtures"

def measure(name, command):
    start = perf_counter()
    subprocess.run(command, check=True)
    print(f"{name} {perf_counter() - start:.3f} s")

for policy in ("cpu", "auto", "vulkan"):
    measure(policy, ["target/release-fast/rust-model-inference", "--model", model,
                     "--image", fixtures / "ocr.png", "--threads", "4",
                     "--max-tokens", "24", "--compute", policy])
measure("transformers_cpu", [sys.executable, Path(oracle) / "reference.py", model,
                             work / "perf-ref", "--inputs", fixtures, "--threads", "4",
                             "--sample", "ocr", "--max-tokens", "24"])
PY
```

For server measurements start `rust-model-server` with the same model, policy and threads, then wait for `/health`. Send four serial SSE requests to each process. Time each request from send through the `done` event. Record time to first nonempty `delta` when measuring the streaming phase separately. The first request includes device setup and upload. Report it separately from the median of the next three requests. This client command records the total request time.

```bash
"$py" - "$work/fixtures/ocr.png" > "$work/perf-request.json" <<'PY'
import base64
import json
from pathlib import Path
import sys

image = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
print(json.dumps({"image": image, "task": "ocr", "max_tokens": 24, "stream": True}))
PY
for run in 1 2 3 4; do
  curl -fsS -H 'Content-Type: application/json' --data-binary "@$work/perf-request.json" \
    -o "$work/perf-$run.sse" -w '%{time_total}\n' http://127.0.0.1:8080/v1/ocr/elements
done
```
