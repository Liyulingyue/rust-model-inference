# Ming-Image-0.2-Design

Ming Image Design returns a single RGBA PNG from a prompt or a prompt and one reference image. The released graph uses the Bailing MoE text tower, Qwen2 connector, 6B DiT, and a four-channel VAE. The edit request also uses the Qwen2.5 ViT in the same package. Layer decomposition belongs to the separate layer checkpoint. [ModelScope](https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design)

## CLI

Use the original checkpoint directory or a self-contained GGUF with architecture
`ming_image`. The directory needs `mllm/`, `connector/`, `mlp/`,
`transformer/`, `vae/`, and `scheduler/`. The converter embeds the tokenizer
and puts the five weight components into one file.

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

target/release-fast/rust-model-inference \
  --model "$MING_MODEL_DIR" --prompt 'A paper fox with a WELCOME sign' \
  --width 1280 --height 720 --steps 12 --seed 42 --out design.png

target/release-fast/rust-model-inference \
  --model "$MING_MODEL_DIR" --image reference.png \
  --prompt 'Make the blue circle orange. Keep the transparent background.' \
  --out edit.png
```

Generation defaults to 2048 × 2048, 12 steps, CFG 1 and seed 42. Pass both
`--width` and `--height` for an exact rectangular size or `--resolution N`
for an exact N × N output. The model still samples in a 1024- or 2048-level
bucket before resizing. An edit uses the 1024-level bucket closest to the
reference aspect ratio and rounds normalized reference pixels to BF16 before
VAE encoding. `--cfg` above 1 applies zero-conditioned guidance, as in the
official pipeline. `--noise FILE` supplies raw little-endian F32 values in
channel-first order with shape `[16, bucket_height/8, bucket_width/8]` and
takes precedence over the seed.

With `--steps N` for `N > 1`, the first `N - 1` scheduler pairs update
the latent. The final pair is `0 → 0`, and Ming still runs its denoiser
pass to match the official pipeline. A one-step run uses `1 → 0`.

`--compute cpu` uses SIMD and the host thread pool. `--compute auto` may move
eligible DiT projections, attention, and VAE decoder convolutions to Vulkan.
`--compute vulkan` requires an accelerated Vulkan device and device execution
for eligible operations. Text, vision, the reference VAE encoder, and VAE
attention run on the host. Set `RMI_COMPUTE_TRACE=1` to check device submissions.

## HTTP

```sh
target/release-fast/rust-model-server \
  --model "$MING_MODEL_DIR" --host 127.0.0.1 --port 8080 --compute cpu

curl -fsS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  --data '{"prompt":"A paper fox with a WELCOME sign","size":"1280x720","seed":42}'
```

`POST /v1/images/generations` defaults to 1024 × 1024. Set the server default
with `--resolution N` or `--width N --height N`, or override it per request
with `size` or a `width` and `height` pair.

`POST /v1/images/edits` takes JSON with `prompt` and one PNG or JPEG `image`
as base64 or an image data URI. The edit derives its size from the reference
image. Both routes return one PNG in `data[0].b64_json` and take optional
`seed`, `steps`, and `guidance`. To supply the same explicit noise as the
CLI, put the file's raw bytes in the `noise` field as standard base64.
The generation and edit JSON body limits are 8 MiB and 16 MiB, respectively.
Unknown JSON fields, invalid prompt token layouts, and unsupported reference
geometry return HTTP 400.

## Conversion and validation

```sh
python -m tools.converter.ming_image.convert_ming_image \
  "$MING_MODEL_DIR" Ming-Image-0.2-Design-Q8_0.gguf --format q8_0

python -m tools.converter.ming_image.convert_ming_image \
  "$MING_MODEL_DIR" Ming-Image-0.2-Design-Q4_K.gguf --format q4_k --workers 4
```

The converter accepts `native`, `f32`, `f16`, `bf16`, `q8_0`, `q4_0`,
`q4_1`, `q4_k`, `q5_k`, and `q6_k`. Block quantization preserves float
convolutions, vision weights, embedding and router tensors, and rows that
do not fit a block. The Qwen2 connector and conditioning projections load
F32 and F16 parameters in BF16, matching the official BF16 pipeline.
DiT projections keep F32 activations when multiplying F16 or block-quantized
weights. Q4_K, Q5_K and Q6_K accept `--workers` to encode a bounded
number of source chunks concurrently while preserving file order. The
quality and performance evidence is tracked with
the [validation matrix](../../tools/oracle/ming_image/validation.md).
