# Motubrain2.0-Base

`motubrain2` loads the released Base Euler checkpoint. It takes encoded video,
language and geometry features and returns predicted video latents and
normalized action rows. CLI and HTTP use the same Rust sampler.

## Run an encoded request

```bash
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

MODEL=models/Motubrain2.0-Base  # Or a motubrain2 GGUF
target/release-fast/rust-model-inference \
  --model "$MODEL" --compute cpu --threads 4 \
  --world-action-request request.json > prediction.json

# In a separate terminal
target/release-fast/rust-model-server \
  --model "$MODEL" --compute cpu --threads 4 --host 127.0.0.1 --port 8080

curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @request.json http://127.0.0.1:8080/v1/world/actions
```

Use `--world-action-request -` to read from stdin. The CLI writes one JSON
prediction to stdout. HTTP returns the same `{"video": [...], "action": [...]}`
object. Video rows with `observed: true` preserve the input values. Invalid
action cells are zero. Each server accepts one world/action request at a time.
Malformed inputs receive HTTP 400, unsupported content types 415, oversized
bodies 413, stalled uploads 408 after 120 seconds, and concurrent requests 429.

| Request field | Base format |
| --- | --- |
| `video`, `video_positions`, `observed`, `view_ids` | 1–4096 rows. One 48-channel latent, `[t, y, x]` position, observation bit and camera ID (0–2) per row. |
| `text`, `text_valid` | Up to 4096 rows of 3584 floats and a matching boolean mask. `[]` for both selects learned null text. |
| `features`, `features_valid` | Eight arrays of 1024-channel geometry tokens, in the order of `feature_layers`, with one shared mask of up to 4096 tokens. Use eight empty arrays and an empty mask for zero feature rows. |
| `action_valid` | 1–256 rows of 55 booleans. The released Astribot S1 profile uses 24 rows. |
| `video_noise`, `action_noise`, `seed` | Supply both noise arrays (same shapes as `video` and `action_valid`) or a single unsigned seed. Omitting all three uses seed 0. |
| `steps` | An optional integer in 1–128. The release defaults to 30 shifted Euler steps. |

The request size limit is 384 MiB. There is no persistent KV cache. The Base
configuration uses the same global timestep within each stream and a directional
video/text-to-action attention bridge. The endpoint returns continuous predictions.

## Recorded observations

The offline Python bridge uses the pinned upstream code to encode recorded
observations and decode the released Astribot S1 action layout. It needs a local
Wan2.2 48-channel VAE, the T5Gemma tokenizer and encoder, DA3-LARGE-1.1, and the
release profile and statistics. The bridge validates the two robot assets against
`sampling.json`. See the required JSON fields and commands in the
[Oracle README](../../tools/oracle/motubrain2/README.md).

## Storage and execution

- The native directory contains `config.json`, `sampling.json` and
  `model.safetensors`. The converter exports `motubrain2` GGUF with F32, F16,
  BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K or Q6_K storage.
- CPU uses the shared SIMD and thread pools. Vulkan dispatches projections
  and noncausal attention. The host handles rotary embedding, normalization,
  elementwise updates, and Euler state. Vulkan stages one block at a time.
  Auto also selects CPU for small projections or when the device is unavailable.
- Strict Vulkan requires enough device storage-buffer range for the largest
  projection (340 MiB in F32 or 170 MiB in BF16/F16) and support for the shared
  online attention kernel. Input length determines the transient attention
  allocation. Weight transfers dominate runtime on the measured 16 GB M4 host.
  The same-host Base BF16 two-step CLI took 205.5 s on CPU and 573.8 s on Vulkan.
  The official PyTorch CPU sample took 184.6 s excluding model load.

This is a partial adaptation. The short true-weight numerical results,
full-resolution observation prerequisites, per-format status, and outstanding
device work are recorded in the [validation matrix](../../tools/oracle/motubrain2/validation.md).
