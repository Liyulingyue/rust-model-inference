# ABot-World 0.5 Iris

Iris generates action-conditioned video from a starting image. Its GGUF architecture is
`abot_world_iris`. Each diffusion block generates three latents and 12 video frames.
The independently encoded initial latent adds one frame. The model keeps the most
recent 21 video latents and five optional character reference slots.

## Convert the release

Use the [pinned ModelScope release](https://modelscope.cn/models/amap_cvlab/ABot-World-0-5-5B-Iris)
on the machine that will run inference. The converter checks the source files against
the published SHA-256 values and writes an atomic GGUF using row chunks.

```sh
python -m tools.converter.abot_world_iris.convert "$IRIS_RELEASE" models/iris-bf16.gguf
python -m tools.converter.abot_world_iris.convert "$IRIS_RELEASE" models/iris-tae.gguf --component components
python -m tools.converter.abot_world_iris.convert "$IRIS_RELEASE" models/iris-fantasy.gguf --component components --decoder fantasy
```

The DiT converter supports `f32`, `bf16`, `f16`, `q8_0`, `q4_0`, `q4_1`, `q4_k`,
`q5_k`, and `q6_k`. The action adapter and tensors ineligible for block quantization
keep their released representation. The DiT uses F32 activations with F16 and
block-quantized weights. The component GGUF contains umT5-XXL, its
tokenizer, the Wan2.2 image encoder and one selected decoder. The default TAEW2.2
decoder has F16 weights. FantasyDecoder has F32 weights and buffers groups of three
latents, decoding any tail when the rollout finishes. Both produce the same
number of frames.

## CLI

Save a JSON request and reference images locally on the inference machine.

```json
{
  "prompt": "The camera follows a cyclist along a tree-lined path.",
  "first_frame": "first.png",
  "references": {"front": "cyclist-front.png"},
  "keys": "W",
  "local_prompt": "The camera moves forward.",
  "changes": [{"block": 1, "keys": "IJ", "local_prompt": "The camera looks left."}],
  "width": 128,
  "height": 96,
  "blocks": 2,
  "fps": 16,
  "seed": 42
}
```

```sh
rust-model-inference --model models/iris-bf16.gguf --mmproj models/iris-tae.gguf \
  --video-request request.json --out iris.mp4 --compute auto
```

`--video-request -` reads stdin. Image paths are relative to the current working
directory. Dimensions must be positive multiples of 32, with sides up to 1280
and an area up to 1280 × 704. The default resolution is 1280 × 704.
`reference_size` is a multiple of 32 from 32 to 512 and defaults to 512.
A reference that does not have that size is resized to it, and the first frame
is scaled to cover the canvas and cropped, both the way the released pipeline
samples them.
The reference keys are `head`, `front`, `left`, `right` and `back`. Omitted
slots are masked. Controls change at zero-based block indices and persist until
updated. An empty `keys` releases all keys. The valid movement and camera keys
are `WASDIJKL`. Local prompts use an independent 128-token context alongside the
384-token global prompt.

Video files require `ffmpeg` on `PATH`. The CLI publishes the complete file
atomically. `--overwrite` replaces an existing destination.

## HTTP

```sh
rust-model-server --model models/iris-bf16.gguf --mmproj models/iris-tae.gguf \
  --host 127.0.0.1 --port 8080 --compute auto
curl -fsS http://127.0.0.1:8080/v1/videos/generations \
  -H 'Content-Type: application/json' --data-binary @request-inline.json --output iris.mp4
```

The HTTP request uses the same fields as the CLI JSON. Provide the first frame
and any reference images as PNG, JPEG or WebP base64 data URLs. `stream: true`
returns SSE `frame` events with zero-based `index` and base64 `png`, followed by
`done` with `frames` and `fps`. An inference failure after streaming has started
produces an `error` event. The server runs one Iris generation at a time.

CPU generation can take substantially longer than real time even at small
resolutions. The default-resolution BF16 rollout with TAEW2.2 took about
3 h 21 min for 13 frames on an Apple M3 Max using strict Vulkan.
[Validation and timings](../../tools/oracle/abot_world_iris/validation.md)

## Attribution

The Iris port follows ABot-World, copyright 2026 AMAP CV LAB, and the Wan2.2
components, copyright 2024–2025 The Alibaba Wan Team Authors. The upstream
release retains the [ABot-World notice](https://github.com/amap-cvlab/ABot-World/blob/bb5303ebf3b4a85c80ce471a66072f4a7ff41ba9/NOTICE)
and [third-party attributions](https://github.com/amap-cvlab/ABot-World/blob/bb5303ebf3b4a85c80ce471a66072f4a7ff41ba9/THIRD_PARTY_NOTICES.md).
