# Unlimited-SVG

Unlimited-SVG redraws one raster image as an editable SVG. The public 2048×2048 recipe applies EXIF orientation, composites alpha onto white, and uses a gray bicubic letterbox. The input prompt is `<image> SVG:`. The greedy decoder can generate up to 30,000 tokens in a 32,768-token context. A successful response contains one complete, XML-valid SVG. The HTTP response carries the SVG as a JSON string.

[Baidu inference recipe](https://github.com/baidu/Unlimited-SVG/tree/576e8e6b0b5d81c3cd673707f9e1ae3bfb5b6050) · [ModelScope checkpoint](https://www.modelscope.cn/models/baidu/Unlimited-SVG)

## CLI and HTTP

```sh
cargo build --locked --profile release-fast --features vulkan,parity-trace
target/release-fast/rust-model-inference --model models/Unlimited-SVG \
  --image input.png --out output.svg --compute cpu
target/release-fast/rust-model-server --model models/Unlimited-SVG \
  --host 127.0.0.1 --port 8080 --threads 8 --compute auto
```

```sh
python3 -c 'import base64,json,sys; print(json.dumps({"image_base64":base64.b64encode(open(sys.argv[1],"rb").read()).decode(),"max_tokens":2048}))' input.png \
  | curl --fail-with-body -H 'Content-Type: application/json' \
      --data-binary @- http://127.0.0.1:8080/v1/images/vectorizations
```

The CLI writes SVG to stdout by default. `--out` writes atomically and requires `--overwrite` to replace an existing file. HTTP accepts base64 raster bytes, with a 16 MiB JSON body limit. A decode failure or invalid budget returns 400, a generated SVG that is invalid or incomplete returns 422, and a busy server returns 429.

Auto can place the decoder's Q/K/V/O projections and SAM feed-forward blocks on Vulkan. When both SAM projections select Vulkan, each batch of up to 1,024 rows runs the up projection, bias, GELU and down projection in one submission. Rust reads back the down projection for the final bias and residual addition. Strict Vulkan requires the decoder projections to execute on a usable device and propagates their execution failures. SAM uses Auto selection in both device modes. The remaining vision operations, decoder MoE, attention and KV run on the CPU. `RMI_COMPUTE_TRACE=1` reports actual device submissions, and `RUST_GPU_SUBMIT_TRACE=1` prints aggregate CLI submit and wait timings. The task uses the official non-streaming SVG recipe and has no JEV scoring.

## Weight conversion

Use ModelScope revision `7afd4592d56cfcf2a2a970afd4872567cfacf04f`. The original BF16 shard is 6,672,547,088 bytes with SHA256 `50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc`. Its config, index and tokenizer sit beside the shard. The checkpoint architecture is `UnlimitedSVGForCausalLM` under the shared upstream `deepseek_vl_v2` model type. The Rust GGUF uses the explicit `unlimited-svg` architecture and embeds the original config and tokenizer.

Run the download on the inference host to keep the checkpoint on its disk.

```sh
modelscope download --model baidu/Unlimited-SVG \
  --revision 7afd4592d56cfcf2a2a970afd4872567cfacf04f --local_dir models/Unlimited-SVG
```

If only the local machine can reach ModelScope, stream the large shard from `curl` into SSH. Replace `inference-host` and the remote repository directory as needed. Fetch the small config, tokenizer and Python reference files at the same revision.

```sh
revision=7afd4592d56cfcf2a2a970afd4872567cfacf04f
shard=model-00001-of-000001.safetensors
curl -fsSL "https://www.modelscope.cn/api/v1/models/baidu/Unlimited-SVG/repo?Revision=$revision&FilePath=$shard" \
  | ssh inference-host '
    set -eu
    cd /workspace/rust-model-inference
    mkdir -p models/Unlimited-SVG
    cd models/Unlimited-SVG
    shard=model-00001-of-000001.safetensors
    cat > "$shard.partial"
    printf "%s  %s\n" 50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc "$shard.partial" | sha256sum -c
    mv "$shard.partial" "$shard"'
```

```sh
.venv/bin/python -m tools.converter.unlimited_svg.convert \
  models/Unlimited-SVG models/Unlimited-SVG.q8_0.gguf --type q8_0
```

The converter accepts `bf16`, `f16`, `f32`, `q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k` and `q6_k`. Block formats quantize eligible aligned matrices and preserve the router, position tables, convolutions, vectors and unaligned rows at their original precision. The runtime uses F32 residuals and KV. Projections with packed weights use the shared weight-only kernels with F32 activations.

## Oracle

The reference uses the pinned Baidu SAM, CLIP, projector and DeepSeek-V2 decoder modules. It verifies source SHA256s, loads the unmodified checkpoint payload, and can use the independent `gguf` reader to run the same dequantized export in PyTorch. It splits SAM's 16,384-query attention in the oracle to fit ROCm memory. Prompt IDs and the BF16-normalized pixels are discrete checks. Stage outputs and matched-context logits use relative RMSE and cosine. The rendering check compares the two generated SVGs on a white 256×256 canvas.

Use a repository-local Python environment with the machine's PyTorch/torchvision backend and Pillow, then install the small reference dependencies.

```sh
.venv/bin/python -m pip install transformers==4.46.3 tokenizers==0.20.3 \
  einops==0.8.2 addict==2.4.0 easydict==1.13 gguf==0.17.1 CairoSVG==2.8.2
```

```sh
.venv/bin/python -m tools.oracle.unlimited_svg.reference \
  --checkpoint models/Unlimited-SVG --image target/shapes.png --fixture shapes \
  --out target/usvg-reference --pixels --max-tokens 384
RMI_COMPUTE_TRACE=1 \
RMI_PARITY_TRACE=target/usvg.jsonl \
RMI_PARITY_FILTER=usvg.prompt,usvg.pixels,usvg.sam,usvg.visual,usvg.logits,usvg.generated \
target/release-fast/rust-model-inference --model models/Unlimited-SVG \
  --image target/shapes.png --out target/shapes.svg --max-tokens 384 --threads 8 --compute cpu
.venv/bin/python -m tools.oracle.unlimited_svg.compare \
  --trace target/usvg.jsonl --reference target/usvg-reference --svg target/shapes.svg \
  --weight-kind bf16 --out target/usvg-comparison.json
```

For GGUF comparisons, pass the same file to the reference with `--gguf` and to Rust with `--model`, then pass its format as `--weight-kind`. For HTTP, set the same trace variables on `rust-model-server`, post the raster with `max_tokens=384` as shown above, and extract the `.svg` string from the response for the comparison. Use a fresh trace file for each request. Run each entry with `--compute cpu`, `--compute auto`, and `--compute vulkan`.

See [validation](validation.md) for the runtime versions, numeric gates and results.
