# Motubrain2.0-Base

`motubrain2` loads the released Base Euler checkpoint. CLI and HTTP share the
Rust sampler. Both accept encoded features or an Astribot S1 observation with
three cameras. An observation needs a local component manifest.

## Run an encoded request

```bash
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

MODEL="${MODEL_ROOT:-models}/Motubrain2.0-Base"
# To use a converted file instead, set the path before starting either binary.
# MODEL="$MODEL/gguf/Motubrain2.0-Base-q4_0.gguf"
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

MODEL="${MODEL_ROOT:-models}/Motubrain2.0-Base/gguf/Motubrain2.0-Base-q4_0.gguf"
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
  boundaries. WAM uses the shared Vulkan projections and online attention.
  The CPU and GPU may sum terms in different orders. Validation compares
  generated video and valid actions to the official outputs using the
  tolerances for each storage format.
- T5Gemma keeps F32 activations with BF16 weights. Its Vulkan projections
  reduce partial sums across 32 lanes independently of the host instruction
  set. Its tests compare features numerically and token IDs exactly.
- Q4_0 keeps F32 activations. The CPU uses direct register decoding for one
  to eight rows and reuses panels for larger batches on NEON and AVX2/FMA.
  It widens each 32-element partial sum to F64 before combining blocks.
  Vulkan uses 8- or 32-row tiles across 64 output channels on supported
  devices, with a generic weight-only kernel available as a fallback.

## Device memory and execution

With a compatible Vulkan device, Auto and strict Vulkan use the same WAM
graph. It uploads the conditioning, masks, initial F32 state and RoPE
coefficients once per request. Projections, attention, RMSNorm, RoPE,
SiLU, residuals, gates and Euler steps operate in a shared device arena.
The fused projection postprocessing uses native GPU exponentials, reciprocal
square roots and division. RoPE uses the same vector rotation on all hosts.
Only the final state is read back, except when a parity trace requests
intermediate outputs. Time projections, modulation and geometry K/V can
be reused within a request. They are recomputed for the next request.

The runtime chooses a tile up to the full input length, subject to the
available heap and storage-buffer range. It can shrink scratch space and
drop optional tables. The weight budget is sampled again at each step
using `VK_EXT_memory_budget` where available. Without the extension,
the planner uses 75% of the relevant heap less live allocations. It
reserves 5% of the remaining space and, when needed, room for a streaming
stage. The cache can hold every projection on a sufficiently large device.
With less memory, a stable subset of reused matrices stays pinned while
the rest stream through reusable staging buffers. The HTTP service retains
the cache for requests with the same input shape and step count.

The first pass measures the input, transformer blocks and output stages.
Later passes combine short resident stages. A stage with transient weights
or pending device copies ends a batch. Layer traces force a boundary after
each block. Discrete devices record weight copies together with compute.
On unified memory the host writes into mapped allocations.

Set `RMI_COMPUTE_TRACE=1` to inspect the selected plan, per-step cumulative
uploads, hits, resident bytes, command submissions and fence times.
`RMI_MOTUBRAIN_CACHE_MIB` optionally caps pinned weights for experiments.
Unset it for automatic sizing. Zero disables retention of projection weights
while keeping the device activations and packed constants.

If the arena cannot fit, the runtime can still run tiled projections and
attention with host updates. Strict Vulkan requires storage-buffer range
for the largest projection (340 MiB in F32 or 170 MiB in BF16/F16) and
the shared online attention kernel. Tiled attention can require up to
400 MiB at the Base row limits. The runtime reports the required and
available capacity when a request exceeds that limit. Auto also permits
CPU fallback. See the [device measurements](../../tools/oracle/motubrain2/device-graph.md)
for separate layer, full model, CPU and device results. The
[earlier performance record](../../tools/oracle/motubrain2/performance.json)
records input fixtures and timings from the previous tiled executor.

The three-camera fixture is synthetic and uses the published robot profile.
Q4_0 passed the default 30-step replay with encoded inputs on strict Vulkan
and a separate one-step native camera replay with PNG decoding on Auto.
Both checks covered the CLI and HTTP server.
Validation measures continuous model outputs and image reconstruction.
Operation on a recorded, synchronized S1 sequence remains unverified.
See the [validation matrix](../../tools/oracle/motubrain2/validation.md)
for the tested inputs, steps, backend and precision of each run.
