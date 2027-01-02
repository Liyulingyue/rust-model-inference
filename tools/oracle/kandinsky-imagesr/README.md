# Kandinsky ImageSR 2.0 oracle

Use the ModelScope `Kandinsky-ImageSR-2.0` Diffusers snapshot at revision `e71c10730bc3a65a65742e97d110ff517397544d` and the `Kandinsky-ImageSR-2.0-GGUF` snapshot at `c00b2b5c9a3406f67d7eea096036506e3b69dbe4`. The reference is Kandinsky ImageSR 1.2.0, source commit `83ef6c71adf153be4a8c7ef1bef62a26a72ccb18`, with PyTorch 2.10.0, Diffusers 0.43.0, transformers 5.24.1 and gguf 0.19.0. Download the weights on the validation host.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| Diffusers transformer | 7,929,931,224 | `ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af` |
| FLUX.1 VAE | 167,666,902 | `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| `Kandinsky-ImageSR-2.0-x1-Q8_0.gguf` | 4,243,504,000 | `4e56a9da4e37f0114283d2a62bdcf240a7047a3e2252d9fd73568b8f4aff5ac7` |
| Reference wheel | 30,281 | `1f0de54f72a80e4f63c994a4f1709d17fbde1ac6d8e8711f9061a300fb6bfffc` |

Download on the target machine from the ModelScope URL pattern `https://modelscope.cn/models/kandinskylab/<repo>/resolve/<revision>/<file>`. Keep `model_index.json`, `transformer/config.json`, `vae/config.json`, and both `diffusion_pytorch_model.safetensors` files in the snapshot layout. Run `curl --fail --location --continue-at - --output <destination>.part <url>` to resume a partial download, then verify its hash before renaming it. If only the workstation can reach ModelScope, pipe `curl --fail --location <url>` into `ssh … 'cat > <destination>.part'` with pipefail enabled, then verify the hash on the target. The transformer and reference use the MIT license, and the bundled VAE is the Apache-2.0 FLUX.1-schnell VAE.

The fixed contract has a 16-channel FLUX VAE, 4096 DiT tokens per tile, 50 visual blocks of width 2560 and 20 heads of width 128. There is no tokenizer, KV cache, or scoring interface. The first projection reads patches in spatial-major order and the last emits them in channel-major order. The model uses the VAE posterior mode, latent scale 0.3611, and a single `latent - t * prediction` step with baked text conditioning. Output pixels are truncated only after the overlapped tiles have been blended.

### Acceptance gates

Tile indices, replication, patch permutations, baked row selection, checkpoint shapes and output dimensions are exact. Bicubic and Hann values use absolute tolerance `2e-6`. For finite stage arrays, use relative RMSE at most `0.025` at VAE encode, `0.06` at the DiT prediction, and `0.04` at the corrected latent. Compare decoded RGB images at PSNR ≥ 32 dB, including the seam when a fixture takes more than one tile. Use the same gates for each storage format against that format's reference. Report its change from BF16 separately. These bands allow BF16 rounding at cut points, different dot-product reductions and clamping to 8-bit output. CLI and HTTP on the same backend and weights must decode to identical RGB bytes for the same input.

### Reproduce

Install the reference wheel and Diffusers in a local virtual environment with PyTorch. Select the official reference backend with `--device cuda` for CUDA or ROCm, `--device mps` for Apple Silicon, or `--device cpu`. Set `bundle` to the Diffusers snapshot directory and `tool` to `tools/oracle/kandinsky-imagesr`.

ImageSR 1.2.0 accepts CPU, CUDA and MPS BF16 autocast directly, so the reference runs the published transformer and VAE without device-guard patching. The GGUF wrapper only materializes BF16 buffers that ImageSR 1.2 still wraps as `GGUFParameter`; packed linear weights remain quantized.

Use fresh output directories for each fixture and weight format. When timing repeated renders with `--repeat`, the reference saves the first render's PNG and checkpoints. The verifier requires every mandatory checkpoint for each output tile.

```sh
tool=tools/oracle/kandinsky-imagesr
bundle=models/Kandinsky-ImageSR-2.0
oracle=target/imagesr-reference
native=target/imagesr-native
reference_device=mps  # Use cuda for CUDA or ROCm, or cpu for a CPU reference.
mkdir -p "$native"
python "$tool/reference.py" --bundle "$bundle" --device "$reference_device" \
  --scale 2 --out "$oracle" --trace
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
export RMI_PARITY_FILTER=kandinsky_imagesr.tile,kandinsky_imagesr.vae.encoded,kandinsky_imagesr.dit.prediction,kandinsky_imagesr.latent.corrected
RMI_COMPUTE_TRACE=1 RMI_PARITY_TRACE="$PWD/$native/trace.jsonl" \
  target/release-fast/rust-model-inference --image-upscale --model "$bundle" \
  --image "$oracle/input.png" --out "$native/cli.png" --upscale-factor 2 \
  --threads 8 --compute vulkan
python "$tool/compare.py" --oracle "$oracle" --png "$native/cli.png" \
  --trace "$native/trace.jsonl" --scale 2
```

For the published quantized checkpoint or a converted GGUF, pass `--gguf <file>` to `reference.py` and `--model <file> --vae "$bundle/vae"` to Rust. The reference script materializes the converter's plain BF16 tensors before handing the checkpoint to the official ImageSR loader. Its `GGUFLinear` consumes the packed matrices.

For HTTP, start the server with the same weights, policy, thread count, and parity filter. Add `--vae "$bundle/vae"` when `--model` is a GGUF file.

```sh
RMI_COMPUTE_TRACE=1 RMI_PARITY_TRACE="$PWD/$native/http.trace.jsonl" \
  target/release-fast/rust-model-server --host 127.0.0.1 --port 8080 \
  --image-upscale --model "$bundle" --compute vulkan --threads 8
```

From a second terminal, set the same paths and run the probe and checkpoint verifier.

```sh
python "$tool/probe_http.py" --image "$oracle/input.png" --scale 2 \
  --cli-png "$native/cli.png" --out "$native/http.png"
python "$tool/compare.py" --oracle "$oracle" --png "$native/http.png" \
  --trace "$native/http.trace.jsonl" --scale 2
```

Use `--scale 1` to reproduce the lossless tile extraction check and `--scale 4` for two overlapped tiles on the 257 × 113 fixture. The [validation matrix](validation.md) records which real-weight runs were exercised.
