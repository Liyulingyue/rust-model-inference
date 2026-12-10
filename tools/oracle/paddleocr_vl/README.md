# PaddleOCR-VL-1.8 oracle

The checkpoint is PaddlePaddle's 0.9B element recognizer. The reference is the model card's Transformers 5.25.0 implementation running on PyTorch CPU in F32. The reference script uses the installed Transformers graph and its processor with local files, greedy decoding and KV caching. For GGUF it loads the original graph and independently dequantizes each parameter with `gguf-py`. The Rust model uses the same activation and KV precision. See [results and scope](validation.md) and [CLI and HTTP usage](../../../docs/usage/paddleocr-vl.md).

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
"$py" -m pip install 'transformers==5.25.0' 'torch==2.15.0' 'torchvision==0.29.2' \
  'gguf==0.19.0' 'numpy==2.5.5' 'pillow==13.0.0' 'tokenizers==0.23.3' \
  'safetensors==0.8.0' 'sentencepiece==0.2.3'

cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
```

For CPU-only validation use `--features parity-trace` and loop over `cpu` below. The macOS device test used the Vulkan Loader 1.4.363 and the MoltenVK 1.4.2 hardware driver. Install or unpack them in the workspace and point these variables at their locations. Run the binaries directly or launch them from the Python harness so macOS preserves the library search path.

```bash
export DYLD_LIBRARY_PATH="$work/vulkan/vulkan-loader/1.4.363.0/lib"
export VK_DRIVER_FILES="$work/vulkan/MoltenVK/MoltenVK/dynamic/dylib/macOS/MoltenVK_icd.json"
```

## Run the matrix

Generate small synthetic documents. The recorded fixtures were rendered with Pillow 13.0.0 / FreeType 2.14.3 and Menlo Regular (face 0 of `Menlo.ttc`, SHA-256 `f2d400484a6aace67980730ec0a9ef24ce9e535a2604f118e6fdc2510021b85f`). Another font can be used to compare new runs against freshly generated references. The recorded `ocr.png` SHA-256 is `da61b2133f7839a0079f81a855a282e94f8767637b14d2ab29308a0552ea21d2`.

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

For a CPU-only build set `policies=cpu` and `jev_device=()`. Reference fixtures for the other tasks use `reference.py --sample resize table formula chart seal spotting`. Replay each image with `verify.py --sample <name>`. For transport and error checks, add `--stdin --errors` to the OCR replay. For a Vulkan build with an unavailable driver, run the Auto replay with `VK_DRIVER_FILES="$work/missing-icd.json"` and the `--fallback` flag. Strict Vulkan should report the missing driver in both entry points.

```bash
cargo test --locked --profile release-fast --lib
cargo test --locked --profile release-fast --test paddleocr_vl_cli
cargo test --locked --profile release-fast --features vulkan,parity-trace --test paddleocr_vl_cli
RMI_PADDLEOCR_VL_MODEL="$model" cargo test --locked --profile release-fast --lib \
  tokenizer_matches_pinned_processor_for_whitespace_unicode_and_media -- --ignored
"$py" -m unittest tools.converter.paddleocr_vl.test_convert
```

## Measure wall-clock time

Compare the same original checkpoint with the same OCR fixture. Collect three runs after building, with trace variables unset. Measure each whole process with `/usr/bin/time -p` or Python `time.perf_counter` around `subprocess.run`. The Rust command omits a prompt to use `OCR:`. The reference uses the same task and token budget by default. Keep the Vulkan environment above for the device runs. See [recorded samples](performance.json).

```bash
for policy in cpu auto vulkan; do
  /usr/bin/time -p target/release-fast/rust-model-inference \
    --model "$model" --image "$work/fixtures/ocr.png" --threads 4 --max-tokens 24 --compute "$policy"
done
/usr/bin/time -p "$py" "$oracle/reference.py" "$model" "$work/perf-ref" \
  --inputs "$work/fixtures" --threads 4 --sample ocr --max-tokens 24
```
