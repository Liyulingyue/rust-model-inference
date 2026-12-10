# Motubrain2.0-Base Oracle

The [validation record](validation.md) pins the ModelScope revision and weight
digests and reports the real-weight and fixture results. The published release
is licensed CC BY-NC-SA 4.0. The conversion and tests use files you acquire locally.

## Prepare the release and the reference

From the repository root, using the repository's Python environments:

```bash
MODEL=models/Motubrain2.0-Base
P=target/motubrain2-contract
mkdir -p "$MODEL" "$P"
models/.venv/bin/modelscope download --model GensPI/Motubrain2.0-Base \
  --revision 1ba260c7f8cf68327731e12194e19a5566320668 \
  config.json sampling.json model.safetensors astribot_s1_profile.json \
  astribot_s1_action_stats.json LICENSE --local_dir "$MODEL"

git clone https://github.com/shengshu-ai/Motubrain-2.0.git "$P/official"
git -C "$P/official" checkout --detach 4480684c46293bd875de448d42e8efa349e16699
.venv/bin/python -m pip install 'torch==2.9.1' 'gguf==0.19.0' safetensors pytest

.venv/bin/python -m tools.oracle.motubrain2.compare input \
  "$MODEL/config.json" "$P/base-request.json" --steps 2
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$MODEL" "$P/base-request.json" "$P/official-bf16.json" --official "$P/official" --threads 4
```

To convert, choose any format in `bf16 f32 f16 q8_0 q4_0 q4_1 q4_k q5_k q6_k`.
The export verifies checkpoint, config and sampling hashes, validates the
tensor inventory, and writes bounded row groups. Quantized files retain BF16
for unaligned projections, biases, norm weights, camera embeddings and null text.

```bash
mkdir -p "$MODEL/gguf"
format=q4_0
GGUF="$MODEL/gguf/Motubrain2.0-Base-$format.gguf"
.venv/bin/python -m tools.converter.motubrain2.convert "$MODEL" "$GGUF" --format "$format"
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$GGUF" "$P/base-request.json" "$P/official-$format.json" --official "$P/official" --threads 4
```

The GGUF reference reads the payload through `gguf-py` and uses the official
PyTorch graph. It dequantizes packed projections independently on demand,
which bounds memory on hosts smaller than the expanded model. The F32 reference
uses exactly widened BF16 weights. Use it separately to measure storage loss.

## CLI, HTTP and block checkpoints

```bash
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server

.venv/bin/python tools/oracle/motubrain2/smoke.py \
  "$GGUF" "$P/base-request.json" "$P/$format-cpu" --compute cpu --threads 4 \
  --reference "$P/official-$format.json" --gate quant
```

Run the same command with `--compute auto` and `--compute vulkan` in separate
output directories. For native BF16, use `$MODEL`, `official-bf16.json` and
`--gate bf16`. The other gate names are `f32` and `f16`. On macOS, make the
MoltenVK library visible to the test processes. The tool records the outputs,
HTTP statuses, wall times and per-transport GPU operation counts in `report.json`.
`--skip-cli` or `--skip-http` controls the entry points. `--cli-output` or
`--http-output` can reuse a saved prediction and the respective compute trace.

```bash
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$MODEL" "$P/base-request.json" "$P/official-bf16.json" --official "$P/official" \
  --threads 4 --trace "$P/official-blocks.npz"
RMI_PARITY_TRACE="$P/rust-blocks.jsonl" \
  target/release-fast/rust-model-inference --model "$MODEL" --compute cpu --threads 4 \
  --world-action-request "$P/base-request.json" > "$P/rust.json"
.venv/bin/python -m tools.oracle.motubrain2.compare trace-diff \
  "$P/official-blocks.npz" "$P/rust-blocks.jsonl"
```

`test_smoke.py` covers CLI and HTTP collection. `test_observation.py` covers
the offline bridge. Generate the small fixture with the seeded official graph
and the converter's library function.

```bash
.venv/bin/python -m tools.oracle.motubrain2.compare tiny "$P/tiny" --official "$P/official"
.venv/bin/python -m tools.oracle.motubrain2.compare input \
  "$P/tiny/config.json" "$P/tiny-request.json" --steps 3
.venv/bin/python - "$P/tiny" <<'PY'
from pathlib import Path
import sys
from tools.converter.motubrain2.convert import FILE_TYPES, sha256, write_bundle

root = Path(sys.argv[1])
source = root / 'model.safetensors'
digest = sha256(source)
for fmt in FILE_TYPES:
    write_bundle(source, root / f'{fmt}.gguf', fmt,
                 (root / 'config.json').read_text(), (root / 'sampling.json').read_text(),
                 digest)
PY
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$P/tiny/f32.gguf" "$P/tiny-request.json" "$P/tiny-ref-f32.json" \
  --official "$P/official" --threads 2
.venv/bin/python -m pytest -q tools/oracle/motubrain2
```

## Offline Astribot S1 bridge

An observation JSON follows the pinned upstream raw format. Provide
`instruction` as raw text, `cameras` with `head_camera`, `left_camera` and
`right_camera` matching the release profile, the 25-value `state` and the 4×4
`camera_extrinsic`. A camera window can be an ordered array of local frame paths
or an indexed local video. Paths are relative to the observation JSON. See the
pinned upstream `docs/usage.md` and `motubrain2/data/raw.py` for frame windows and
pose conventions.

Install the official Python dependencies in the repository venv. The optional
`geometry` dependency pins the DA3 code. The text model is
`google/t5gemma-9b-9b-prefixlm-it` and its encoder weights require an approved
account. Use the release-compatible local assets from the upstream model card.

```bash
.venv/bin/python -m pip install "$P/official[geometry]"
.venv/bin/python tools/oracle/motubrain2/observation.py encode \
  observation.json request.json --official "$P/official" --bundle "$MODEL" \
  --wan /path/to/wan2.2-diffusers/vae --text-encoder /path/to/t5gemma \
  --da3 /path/to/DA3-LARGE-1.1 --device cpu --seed 42

# Use request.json with the Rust CLI or POST /v1/world/actions.
.venv/bin/python tools/oracle/motubrain2/observation.py decode \
  observation.json prediction.json decoded.json --official "$P/official" --bundle "$MODEL"
```

The `encode` command applies the release's prompt template and preserves the
official feature positions and masks. `decode` saves `decoded_action` and
`decoded_valid` in the original profile's 25-channel coordinates. Video remains
in the model's latent space. The [usage guide](../../../docs/develop/MOTUBRAIN2.md)
documents both Rust entry points.
