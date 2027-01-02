# Kandinsky ImageSR 2.0

Kandinsky ImageSR restores images at ×1 and upscales at ×2 or ×4. The default is ×4 with creativity level 4. The model takes one RGB image and returns an RGB PNG.

## CLI

Build the existing binaries with `cargo build --locked --profile release-fast --features vulkan --bin rust-model-inference --bin rust-model-server`.

```sh
result=target/release-fast
bundle=models/Kandinsky-ImageSR-2.0
"$result/rust-model-inference" --image-upscale --model "$bundle" \
  --image input.png --out output.png --upscale-factor 2 --compute auto
```

Pass `--image -` to read encoded image bytes from stdin. Use `--overwrite` to replace an existing output. Creativity accepts integers from 0 to 8. To select a timestep directly, pass `--one-step-t T` with a value from the baked schedule. The two strength options are mutually exclusive.

Use `--model <transformer.gguf> --vae "$bundle/vae"` with the official Q8_0 GGUF or a converted transformer. The VAE may also live in a sibling `vae/` directory beside the GGUF. GGUF stores the transformer config in metadata. Keep the supplied FLUX.1 VAE `config.json` beside its safetensors file in either layout. Startup rejects incompatible model settings.

## HTTP

```sh
"$result/rust-model-server" --host 127.0.0.1 --port 8080 \
  --image-upscale --model "$bundle" --compute auto
python3 -c 'import base64,json,sys; print(json.dumps({
    "image": base64.b64encode(open(sys.argv[1], "rb").read()).decode(),
    "options": {"upscale_factor": 2, "creativity": 4}}))' input.png |
  curl --fail-with-body http://127.0.0.1:8080/v1/images/upscale \
    -H 'Content-Type: application/json' --data-binary @- -o output.png
```

The route takes inline base64 or a base64 data URL and returns `image/png`. Request options are `upscale_factor`, `creativity`, and `one_step_t`. A server in this mode allows one active render and responds with HTTP 429 while it is busy. The CLI keeps the historical limits: 16 MiB for the encoded input and 64 Mi pixels for the output. The HTTP endpoint has **tighter** limits than the CLI, because one request holds the only generation slot for as long as it runs: 16 Mi pixels of output, 8192 pixels on the longest side, and 1024 tiles. A request over them is rejected with HTTP 400 **before** the VAE or the DiT runs. The endpoint also has a request timeout (600 s, `RMI_UPSCALE_TIMEOUT_SECS` to change it): a render that runs past it answers HTTP 504, and the render stops at its next tile boundary. A client that goes away cancels the render the same way. The decoder applies EXIF orientation and converts embedded RGB and grayscale ICC profiles to sRGB. An unusable profile produces a CLI error or HTTP 400. Convert CMYK inputs to sRGB before submitting them.

## Weights and compute

```sh
python -m tools.converter.kandinsky_imagesr.convert "$bundle" \
  models/imagesr-Q8_0.gguf --format q8_0
```

The converter selects the storage format of the 300 repeated attention and FFN weight matrices. It preserves the source types of the modulation tables, bias vectors and input/output projections. Accepted converter formats are `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k` and `q6_k`.

CPU runs shared SIMD reductions and the compute pool. On AArch64, BF16 projections use a 4×4 NEON microkernel, and long attention batches queries so each key/value load is reused. Vulkan dispatches the DiT projections, VAE convolution matrices, and spatial attention through 64×64 float matmul tiles, the shared 64-token × 128-column K-quant weight-only tile (Q4_K/Q5_K/Q6_K/Q8_0), and a compact 32-query full-attention kernel on devices limited to 32 KiB of shared memory; devices that can run the 48-query kernel keep it, and optional kernels fall back to the ordinary path when unavailable. Q8_0 weights are dequantized into F32 dots with F32 activations to preserve the weight-only Q8 oracle rather than introducing activation quantization. Patch packing, normalization, activations, image interpolation and blending run on the host. `--compute auto` can fall back to CPU at operator level. Strict Vulkan requires successful device execution of the projection and attention paths. The first render includes lazy weight read, host transpose, and upload. Set `RMI_KANDINSKY_PROFILE=1` to print per-stage and operator timings to stderr. See the [validation matrix](../../tools/oracle/kandinsky-imagesr/validation.md) for the combinations exercised on physical hardware.
