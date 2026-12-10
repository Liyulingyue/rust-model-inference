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
Malformed inputs and requests beyond the active Vulkan device's attention
capacity receive HTTP 400. Unsupported content types receive 415, oversized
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
`sampling.json`. The released encoders were used to build a synthetic
three-camera request that passed Q4_0 CPU on CLI and HTTP. The CPU text
encoder's eager loader requires substantially more than 16 GiB. See the
[Oracle README](../../tools/oracle/motubrain2/README.md).

## Storage and execution

- The native directory contains `config.json`, `sampling.json` and
  `model.safetensors`. The converter exports `motubrain2` GGUF with F32, F16,
  BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K or Q6_K storage.
- F16 and block-quantized projections use the shared weight-only operators
  and keep activations in F32. BF16 rounds activations at the model's graph
  boundaries.
- CPU uses the shared SIMD and thread pools. Vulkan dispatches projections
  and noncausal attention. The host handles rotary embedding, normalization,
  elementwise updates, and Euler state. Vulkan stages one block at a time.
  Auto uses the CPU for small projections, when the device is unavailable, or
  for attention that exceeds the device's capacity.
- Strict Vulkan requires enough device storage-buffer range for the largest
  projection (340 MiB in F32 or 170 MiB in BF16/F16) and support for the shared
  online attention kernel. The transient attention buffer depends on the
  number of valid tokens and can reach 400 MiB at the Base row limits.
  The runtime reports the required and available capacity when exceeded.
  Weight transfers limit GPU throughput on the measured 16 GiB M4 host.
  The same-host native BF16 two-step CLI took 205.5 s on CPU with the
  external drive and 277.9 s on Vulkan after staging on the internal SSD.
  The official PyTorch CPU sample took 184.6 s excluding model load.
  With Q4_0 storage, the Rust CLI took 77.4 s on CPU, 148.6 s in Auto and 256.3 s
  in strict Vulkan. The official CPU graph using independently decoded Q4_0
  weights took 245.8 s. These timings include concurrent host workloads.
  The F32 GGUF passed CPU, Auto and strict Vulkan on two-step requests when
  staged on the internal SSD. The first external-drive run hit device and
  HTTP timeouts.
  The [performance record](../../tools/oracle/motubrain2/performance.json)
  includes the other formats and the full observation replay.

This adaptation is experimental. Raw observations require the offline Python
bridge. The BF16 video latents exceed the reference tolerance in strict Vulkan.
The three-camera replay used one Euler step. See the
[validation matrix](../../tools/oracle/motubrain2/validation.md) for the results.
