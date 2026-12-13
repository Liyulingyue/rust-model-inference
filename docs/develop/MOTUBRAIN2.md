# Motubrain2.0-Base

`motubrain2` loads the released Base Euler checkpoint. CLI and HTTP share the
Rust sampler. Both accept encoded features or an Astribot S1 observation with
three cameras. An observation needs a local component manifest.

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

## Run a native Astribot S1 observation

Create `components.json` next to the local `models` directory. Relative paths
resolve from this manifest. Even with a GGUF main model, keep the original
Base `sampling.json`, robot profile and statistics in `bundle`. The runtime
verifies the two asset hashes in the release contract.

```json
{
  "bundle": "models/Motubrain2.0-Base",
  "wan_vae": "models/Wan2.2-TI2V-5B-Diffusers/vae",
  "text_encoder": "models/t5gemma-9b-9b-prefixlm-it",
  "geometry_encoder": "models/DA3-LARGE-1.1"
}
```

Use the Diffusers Wan2.2 48-channel VAE, T5Gemma configuration, tokenizer,
index and encoder shards, and the DA3 configuration and safetensors. These
paths are set by the operator at startup. Requests contain inline image bytes.
The following example makes a one-step request from local frames and an
`observation.json` with the release's instruction, state and camera transform.

```bash
python3 - <<'PY' > raw.json
import base64, json
from pathlib import Path
record = json.loads(Path("observation.json").read_text())
obs = {name: record[name] for name in ("instruction", "state", "camera_extrinsic")}
obs["cameras"] = {
    name: base64.b64encode(Path(name + ".png").read_bytes()).decode("ascii")
    for name in ("head_camera", "left_camera", "right_camera")
}
obs["decode_video"] = True
print(json.dumps({"observation": obs, "steps": 1, "seed": 42}))
PY

MODEL=models/Motubrain2.0-Base/gguf/Motubrain2.0-Base-q4_0.gguf
target/release-fast/rust-model-inference --model "$MODEL" --compute auto \
  --world-action-components components.json --world-action-request raw.json > raw-output.json

# In a separate terminal
target/release-fast/rust-model-server --model "$MODEL" --compute auto \
  --world-action-components components.json --host 127.0.0.1 --port 8080
curl --fail-with-body -H 'Content-Type: application/json' \
  --data-binary @raw.json http://127.0.0.1:8080/v1/world/actions > raw-http.json
```

Each camera accepts one standard base64 PNG or JPEG, up to 8 MiB of compressed
bytes, 2048 pixels per side and 8 bits per channel. Supply the 25-element S1
state and a rigid 4×4 `camera_extrinsic` using the release's coordinate system.
The instruction must be nonempty and fit in 16 KiB. Use the same top-level
noise and step controls as for encoded input. Omit `steps` for 30 Euler steps.
Mixing encoded feature fields with `observation` is an error.

The response adds `decoded_action` and `decoded_valid` (24×25 in S1 coordinates)
to `video` and `action`. Set `observation.decode_video` to request
`decoded_video`, an ordered array of head, left and right views. Each has
`source`, `width`, `height` and 13 base64 RGB PNG `frames`, including the
observed prefix. This step adds VAE decode time and response bytes.

Choose `cpu` or `auto` with a component manifest. The Wan codec uses operators
that can run on CPU, so strict Vulkan rejects a component manifest before
loading the weights. Use the encoded interface for strict Vulkan. The
[Oracle README](../../tools/oracle/motubrain2/README.md) includes an offline
Python bridge, asset hashes, a synthetic observation and parity commands.

## Storage and execution

- The native directory contains `config.json`, `sampling.json` and
  `model.safetensors`. The converter exports `motubrain2` GGUF with F32, F16,
  BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K or Q6_K storage.
- F16 and block-quantized projections use the shared weight-only operators
  and keep activations in F32. BF16 rounds activations at the model's graph
  boundaries. For BF16 projections below 16,384 output elements, strict
  Vulkan uses the device dot reduction on hosts with NEON or AVX2/FMA.
  The Q4_0 path can tile across 32 tokens and 64 output channels. Smaller
  inputs continue to use the shared weight-only kernel.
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
  external drive. The official PyTorch CPU sample took 184.6 s excluding
  model load. After staging the BF16 GGUF on internal SSD, strict Vulkan
  took 243.6 s on CLI and 220.5 s over HTTP.
  With Q4_0 storage, the Rust CLI took 77.4 s on CPU, 148.6 s in Auto and 256.3 s
  in strict Vulkan. The official CPU graph using independently decoded Q4_0
  weights took 245.8 s. These timings include concurrent host workloads.
  The F32 GGUF passed CPU, Auto and strict Vulkan on two-step requests when
  staged on the internal SSD. The first external-drive run hit device and
  HTTP timeouts.
  The [performance record](../../tools/oracle/motubrain2/performance.json)
  includes the other formats and the full observation replay.

The three-camera fixture is synthetic and uses the published robot profile.
Q4_0 passed the default 30-step replay with encoded inputs on strict Vulkan
and a separate one-step native camera replay with PNG decoding on Auto.
Both checks covered the CLI and HTTP server.
Validation measures continuous model outputs and image reconstruction.
Operation on a recorded, synchronized S1 sequence remains unverified.
See the [validation matrix](../../tools/oracle/motubrain2/validation.md)
for the tested inputs, steps, backend and precision of each run.
