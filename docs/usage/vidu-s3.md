# Vidu-S3-VTuber

Vidu-S3-VTuber is a streaming virtual-avatar video model: a first frame (and an
optional 24 fps context/pose video plus up to three reference images) drives a
causal dense DiT with a T5Gemma text encoder, Wan2.2 VAE encoder and a
streaming LightVAE decoder. This repository runs the released ModelScope
checkpoint directory directly (no GGUF conversion) on CPU, with the existing
`rust-model-inference` CLI and `rust-model-server` HTTP route.

Reference implementation: DiffSynth-Studio
`6bca5727541b64d80af11476bd028b6a172892a4` (`diffsynth/pipelines/vidu_s3_streaming.py`,
`diffsynth/models/vidu_s3_dit.py`).

## Model directory

Download `DiffSynth-Studio/Vidu-S3-VTuber` (for example under `models/Vidu-S3-VTuber`)
and the tokenizer `google/t5gemma-9b-9b-prefixlm-it` as a sibling directory:

```text
models/
  Vidu-S3-VTuber/
    dit_int8.json                  # must contain "ViduS3AvatarDiTPruned"
    dit_int8.safetensors           # EntroPack INT8 dense DiT (14.3B)
    text_encoder.json
    text_encoder.safetensors       # EntroPack INT8 T5Gemma encoder (9.2B)
    vae.safetensors                # Wan2.2 VAE, BF16
    lightvae_decoder.safetensors   # streaming decoder, BF16
    audio_embedding.safetensors    # fixed silent-audio conditioning
  t5gemma-9b-9b-prefixlm-it/
    config.json
    tokenizer.json
```

The tokenizer directory is looked up next to the model directory
(`t5gemma-9b-9b-prefixlm-it` or `google--t5gemma-9b-9b-prefixlm-it`); use
`--components <dir>` to point at it explicitly. The model directory is
recognised by `dit_int8.json` naming the `ViduS3AvatarDiTPruned` model class.
Input images and video frames are resized with Pillow-compatible bicubic
filtering; RGBA images are composited onto white after EXIF orientation.

`ffmpeg` and `ffprobe` must be on `PATH`: MP4 encoding and context-video
decoding shell out to them.

The released weights materialize to roughly 27 GB of host memory (DiT 14.3B
INT8, T5Gemma 9.2B INT8, VAE/LightVAE in F32) plus activations; allocate at
least 32 GB RAM for the full pipeline.

## CLI

```sh
cargo build --profile release-fast --bin rust-model-inference
target/release-fast/rust-model-inference \
  --model models/Vidu-S3-VTuber \
  --image first_frame.png \
  --prompt 'A calm portrait, soft lighting' \
  --out avatar.mp4 \
  --width 512 --height 512 --duration 1.0 --seed 42 \
  --compute cpu --threads 8
```

Optional flags:

- `--video context.mp4`: 24 fps context/pose video. A full-length input
  (1 + 12 × chunks frames) drops its first frame and is sliced into 12-frame
  chunks, one per 0.5 s segment; shorter videos are padded with black frames.
- `--reference image.png` (repeatable, at most three): identity references,
  resized to the target area in multiples of 16.
- `--noise noise.f32`: raw little-endian F32 noise in
  `[chunk, frame, y, x, channel]` order (replaces the built-in seeded noise).
- `--components <dir>`: T5Gemma tokenizer directory override.
- `--overwrite`: replace an existing output MP4.

Validation rules:

- `--width` / `--height`: multiples of 16 between 16 and 2048. Defaults to the
  first frame size.
- `--duration`: 0.5 s steps between 0.5 and 10 s. The first segment emits 13
  frames (head + 12), each later segment emits 12 frames at 24 fps.
- `--prompt`: non-empty, at most 64 KiB; `--image`, `--prompt`, `--out` are
  required and `--out` must end in `.mp4`.
- Decoded context video is capped at 512 MiB; larger decoded inputs are
  rejected before `ffmpeg` starts.

## HTTP

```sh
cargo build --profile release-fast --bin rust-model-server
target/release-fast/rust-model-server \
  --model models/Vidu-S3-VTuber --host 127.0.0.1 --port 8080 --threads 8
```

`GET /v1/models` returns the directory name. `POST /v1/videos/generations`
accepts JSON and returns `video/mp4`:

```json
{
  "prompt": "A calm portrait, soft lighting",
  "image": "data:image/png;base64,...",
  "width": 512,
  "height": 512,
  "duration": 1.0,
  "seed": 42,
  "video": "data:video/mp4;base64,...",
  "references": ["data:image/png;base64,..."],
  "noise": "data:application/octet-stream;base64,...",
  "model": "Vidu-S3-VTuber"
}
```

Only `prompt` and `image` are required; other fields fall back to server
defaults or the first-frame size. Inline images are capped at 16 MiB, inline
videos at 64 MiB, decoded context video at 512 MiB, and the JSON body at
192 MiB. Missing or unknown JSON fields return HTTP 422 from Axum
deserialization and malformed JSON syntax returns 400. An unknown `model`,
invalid dimensions/duration, malformed data URLs or an oversized decoded
context video return 400; a busy generation slot returns 429.

## Precision and backends

- The released DiT and text encoder are EntroPack raw INT8 weights with
  per-row scales and a 4-way Hadamard (`convrot`) rotation applied to weights
  and activations. This repository loads the INT8 codes directly as Q8_0
  (weights stay quantized, scales are stored as F16), rotates activations
  with the same Kronecker Hadamard transform, and accumulates in F32. The
  48-input patch projection is dequantized and inverse-rotated to F32.
- VAE, LightVAE and the fixed audio embedding are BF16 in the checkpoint and
  are converted to F32 at load.
- Activations are quantized to Q8_0 (32-element blocks) before Q8_0
  projections; this is a lossy path, so numerical alignment is checked with
  tolerance metrics rather than bit equality. See
  `tools/oracle/vidu_s3/validation.md`.
- Default build: CPU only. `--compute auto` runs on CPU when the binary has no
  Vulkan support or no usable device. `--compute vulkan` is rejected with an
  explicit error because attention, RoPE and the VAE graphs do not have a
  complete device path yet.

## Not implemented

- Audio-driven motion (requires the external `GensPI/Vidu-S3` audio VAE,
  wav2vec and refiner assets). Only the released fixed silent-audio embedding
  is used; `--audio` is rejected.
- Super-resolution / refiner pass and loading `lora.safetensors`.
- GGUF export of the DiT or text encoder.
- Complete Vulkan device path for attention/RoPE/VAE.

## Verification

See `tools/oracle/vidu_s3/README.md` for the independent oracle and
`tools/oracle/vidu_s3/validation.md` for the measured alignment, CLI/HTTP
smoke results and the coverage matrix.
