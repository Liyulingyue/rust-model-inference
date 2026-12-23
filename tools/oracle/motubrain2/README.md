# Motubrain2.0-Base Oracle

The [validation record](validation.md) pins the ModelScope revision and weight
digests and reports the real-weight and fixture results. The published release
is licensed CC BY-NC-SA 4.0. The conversion and tests use files you acquire locally.

## Prepare the release and the reference

Run these commands from the repository root in the repository's Python
environment. Set `MODEL_ROOT` to your model library before starting. The
checkpoint, full GGUF exports and test models stay together under that
root. Requests, reference outputs and timing logs go under `target/`.
If the library is on a removable volume, check that it is mounted before
running the download or export. The converter writes its temporary output
next to the destination and refuses to overwrite an existing GGUF.

```bash
MODEL="${MODEL_ROOT:-models}/Motubrain2.0-Base"
P=target/motubrain2-contract
REVISION=1ba260c7f8cf68327731e12194e19a5566320668
mkdir -p "$MODEL/fixtures" "$P"
# ModelScope's file API accepts commit SHAs, including releases without tags.
for file in config.json sampling.json model.safetensors astribot_s1_profile.json \
  astribot_s1_action_stats.json LICENSE; do
  if [ -s "$MODEL/$file" ]; then continue; fi
  curl --fail --silent --show-error --location --get \
    --data-urlencode "Revision=$REVISION" --data-urlencode "FilePath=$file" \
    https://www.modelscope.cn/api/v1/models/GensPI/Motubrain2.0-Base/repo \
    --output "$MODEL/$file.partial" || exit 1
  mv "$MODEL/$file.partial" "$MODEL/$file" || exit 1
done

git clone https://github.com/shengshu-ai/Motubrain-2.0.git "$P/official"
git -C "$P/official" checkout --detach 4480684c46293bd875de448d42e8efa349e16699
.venv/bin/python -m pip install 'torch==2.9.1' 'gguf==0.19.0' 'numpy==2.5.5' \
  'diffusers==0.35.2' 'transformers==4.57.6' 'accelerate==1.16.0' pytest \
  'motubrain2 @ git+https://github.com/shengshu-ai/Motubrain-2.0.git@4480684c46293bd875de448d42e8efa349e16699'

.venv/bin/python -m tools.oracle.motubrain2.compare input \
  "$MODEL/config.json" "$P/base-request.json" --steps 2
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$MODEL" "$P/base-request.json" "$P/official-native-bf16.json" --official "$P/official" --threads 4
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
CARGO_PROFILE_RELEASE_FAST_LTO=off \
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server

case "$format" in
  f32|f16|bf16) gate=$format ;;
  *) gate=quant ;;
esac
for policy in cpu auto vulkan; do
  .venv/bin/python tools/oracle/motubrain2/smoke.py \
    "$GGUF" "$P/base-request.json" "$P/$format-$policy" --compute "$policy" --threads 4 \
    --reference "$P/official-$format.json" --gate "$gate"
done
```

For native BF16, use `$MODEL`, `official-native-bf16.json`, `--gate bf16` and
report directories such as `native-bf16-cpu`. On macOS, make the MoltenVK
library visible to the test processes.
The tool records the outputs, HTTP statuses, wall times and per-transport GPU
operation counts in `report.json`.
`--skip-cli` or `--skip-http` controls the entry points. `--cli-output` or
`--http-output` can reuse a saved prediction and the respective compute trace.

```bash
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$MODEL" "$P/base-request.json" "$P/official-native-bf16.json" --official "$P/official" \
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
TINY="$MODEL/fixtures/tiny"
.venv/bin/python -m tools.oracle.motubrain2.compare tiny "$TINY" --official "$P/official"
# The tests locate this model through a link in the test output directory.
if [ ! -e "$P/tiny" ]; then ln -s "$(cd "$TINY" && pwd -P)" "$P/tiny"; fi
test "$P/tiny" -ef "$TINY" || exit 1
.venv/bin/python -m tools.oracle.motubrain2.compare input \
  "$P/tiny/config.json" "$P/tiny-request.json" --steps 3
.venv/bin/python - "$TINY" <<'PY'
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
for format in f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q6_k native; do
  case "$format" in
    f32|f16|bf16) weights="$TINY/$format.gguf"; gate=$format ;;
    native) weights="$TINY"; gate=bf16 ;;
    *) weights="$TINY/$format.gguf"; gate=quant ;;
  esac
  .venv/bin/python -m tools.oracle.motubrain2.compare reference \
    "$weights" "$P/tiny-request.json" "$P/tiny-ref-$format.json" \
    --official "$P/official" --threads 2
  for policy in cpu auto vulkan; do
    .venv/bin/python tools/oracle/motubrain2/smoke.py \
      "$weights" "$P/tiny-request.json" "$P/tiny-matrix/$format-$policy" \
      --compute "$policy" --threads 2 --reference "$P/tiny-ref-$format.json" --gate "$gate"
  done
done
.venv/bin/python -m pytest -q --import-mode=importlib tools/oracle/motubrain2
```

## Cache, batching and precision checks

Exercise heap sizing separately from hardware allocation. These tests use
synthetic budget values, including 48 and 96 GiB of available space. They
also exercise a budget drop below live usage and a smaller activation arena.

```bash
CARGO_PROFILE_RELEASE_FAST_LTO=off cargo test --locked --profile release-fast \
  --features vulkan,parity-trace --lib -- \
  cache_budget_reserves_only_the_streaming_overflow \
  cache_shrinks_even_when_other_allocations_exceed_free_memory \
  activation_plan_shrinks_scratch_then_drops_optional_tables \
  stage_batches_stop_at_unknown_expensive_or_long_recordings
```

Run the optional device tests after creating the tiny bundle and all references
above. The tests change the conditioning on a warm server, resize the arena,
enable per-block traces and exercise both uniform and shifted Euler updates.

```bash
RMI_MOTUBRAIN_TEST_VULKAN=1 .venv/bin/python -m pytest -q \
  --import-mode=importlib tools/oracle/motubrain2
CARGO_PROFILE_RELEASE_FAST_LTO=off cargo test --locked --profile release-fast \
  --features vulkan,parity-trace --lib -- --ignored --test-threads=1 --nocapture \
  tiled_q4_0_weight_only_handles_grouped_and_partial_tiles \
  two_device_projections_share_a_fence_and_recycle_full_descriptors \
  streaming_rewrites_mapped_buffers_and_batches_device_copies \
  parallel_bf16_projections_cover_uneven_groups_and_tails \
  text_projection_vulkan_preserves_cancellation \
  text_encoder_vulkan_matches_cpu_softcap \
  tiled_q4_0_projection_cost
```

To test full residency with less device memory, extract original BF16 blocks
0 and 23 plus the input and output modules. Use a new directory. The fixture
remaps the bridge and geometry inputs, preserving the asymmetric last block.
The reference must use this same slice. The production loader has no layer
selection option.

```bash
SLICE="$MODEL/fixtures/blocks-0-23"
.venv/bin/python -m tools.oracle.motubrain2.compare layers \
  "$MODEL" "$P/base-request.json" "$SLICE" 0 23
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$SLICE" "$SLICE/request.json" "$P/layers-reference.json" \
  --official "$P/official" --threads 4 --trace "$P/layers-reference.npz"
for limit in default 512 0; do
  (
    unset RMI_MOTUBRAIN_CACHE_MIB
    if [ "$limit" != default ]; then export RMI_MOTUBRAIN_CACHE_MIB="$limit"; fi
    .venv/bin/python tools/oracle/motubrain2/smoke.py \
      "$SLICE" "$SLICE/request.json" "$P/layers-$limit" --compute vulkan \
      --threads 4 --reference "$P/layers-reference.json" --gate bf16
  )
done
RMI_PARITY_TRACE="$P/layers.jsonl" \
RMI_PARITY_FILTER=motubrain2.block.video,motubrain2.block.action,motubrain2.block.text \
  target/release-fast/rust-model-inference --model "$SLICE" --compute vulkan \
  --threads 4 --world-action-request "$SLICE/request.json" > "$P/layers.json"
.venv/bin/python -m tools.oracle.motubrain2.compare trace-diff \
  "$P/layers-reference.npz" "$P/layers.jsonl"
```

Read `cli.graph` and `http.graph` in the smoke reports. The plan shows the
chosen tile, initial budget and whether all weights are expected to fit. Step
counters accumulate within a request. Verify full retention with zero streamed
weights and no increase in uploads after the first step. A warm request of
the same shape should need no new projection uploads in this case. Device
counters include startup and other work in the process. The byte counts
measure writes to buffers, including mapped memory on unified devices.

To compare two HTTP requests without restarting the service, start
`RMI_COMPUTE_TRACE=1 target/release-fast/rust-model-server --model "$SLICE" --compute vulkan --threads 4 --host 127.0.0.1 --port 8091`.
In a second terminal, set the same `P` and `SLICE` variables and run

```bash
for run in cold warm; do
  curl --fail --silent --show-error -H 'Content-Type: application/json' \
    --data-binary "@$SLICE/request.json" -o "$P/$run.json" -w '%{time_total}\n' \
    http://127.0.0.1:8091/v1/world/actions
  .venv/bin/python tools/oracle/motubrain2/smoke.py \
    "$SLICE" "$SLICE/request.json" "$P/layers-$run" --compute vulkan \
    --skip-cli --http-output "$P/$run.json" --reference "$P/layers-reference.json" --gate bf16
done
```

Inspect the server's two sets of counters separately. The output-only scoring
commands validate predictions and cannot infer the backend from the JSON.

For a 30-step cache test on the same layers, export a Q4_0 test file and
remove the two-step override. The release converter CLI requires the intact
checkpoint, so use its tensor writer only for this isolated fixture.

```bash
LAYER_GGUF="$MODEL/fixtures/split-0-23-Q4_0.gguf"
.venv/bin/python - "$SLICE" "$P" "$LAYER_GGUF" <<'PY'
from pathlib import Path
import sys
from tools.converter.motubrain2.convert import sha256, write_bundle
from tools.oracle.motubrain2.compare import read, write
part, out, target = map(Path, sys.argv[1:])
sample = read(part / "request.json")
assert sample.pop("steps") == 2
weights = part / "model.safetensors"
assert not target.exists() and not (out / "layers-default.json").exists()
write_bundle(weights, target, "q4_0", (part / "config.json").read_text(),
             (part / "sampling.json").read_text(), sha256(weights))
write(out / "layers-default.json", sample)
PY
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$LAYER_GGUF" "$P/layers-default.json" "$P/layers-default-ref.json" \
  --official "$P/official" --threads 4
for limit in default 512 0; do
  (
    unset RMI_MOTUBRAIN_CACHE_MIB
    if [ "$limit" != default ]; then export RMI_MOTUBRAIN_CACHE_MIB="$limit"; fi
    .venv/bin/python tools/oracle/motubrain2/smoke.py \
      "$LAYER_GGUF" "$P/layers-default.json" "$P/layers-default-$limit" \
      --compute vulkan --threads 4 --reference "$P/layers-default-ref.json" --gate quant
  )
done
```

To measure steady-state HTTP time, start a fresh server with
`--model "$LAYER_GGUF"` for each limit. Use `--compute vulkan`
with the limit set on the server, then run a fourth server with
`--compute cpu`. For each server set `LABEL` to `vulkan-default`,
`vulkan-512`, `vulkan-0` or `cpu` as appropriate and run the following
loop. Use the median of requests 1 through 5. Request 0 warms up
the weight cache. Check the server log for each request's graph counts.

```bash
LABEL=vulkan-default
for run in 0 1 2 3 4 5; do
  curl --fail --silent --show-error -H 'Content-Type: application/json' \
    --data-binary "@$P/layers-default.json" -o "$P/$LABEL-$run.json" \
    -w '%{time_total}\n' http://127.0.0.1:8091/v1/world/actions
  .venv/bin/python tools/oracle/motubrain2/smoke.py \
    "$LAYER_GGUF" "$P/layers-default.json" "$P/$LABEL-$run" \
    --compute "${LABEL%%-*}" --skip-cli --http-output "$P/$LABEL-$run.json" \
    --reference "$P/layers-default-ref.json" --gate quant
done
```

On a host sharing memory with other tasks, the full 24-block measurements
can use `RMI_MOTUBRAIN_CACHE_MIB=512` in front of each smoke command.
This only caps the retained projection weights. A zero cap still permits
in-flight buffers, constant vectors and a resident activation arena.
Leave the variable unset for normal inference and large-device tests.

## Offline Astribot S1 bridge

An observation JSON follows the pinned upstream raw format. Provide
`instruction` as raw text, `cameras` with `head_camera`, `left_camera` and
`right_camera` matching the release profile, the 25-value `state` and the 4×4
`camera_extrinsic`. A camera window can be an ordered array of local frame paths
or an indexed local video. Paths are relative to the observation JSON. See the
pinned upstream `docs/usage.md` and `motubrain2/data/raw.py` for frame windows and
pose conventions. The CPU replay used the pinned DA3 backbone and verified
these ModelScope weights against the release manifests.

| Component | ModelScope revision | Weight SHA256 |
| --- | --- | --- |
| Wan2.2 VAE | `Wan-AI/Wan2.2-TI2V-5B-Diffusers@7f40289b8635c09abeaa1319a8ee660c30002205` | `vae/diffusion_pytorch_model.safetensors`: `62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b` |
| DA3 | `depth-anything/DA3-LARGE-1.1@36524905cae6200ad00b4b085a9fdde51db9842b` | `model.safetensors`: `739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64` |
| T5Gemma | `google/t5gemma-9b-9b-prefixlm-it@041f254457a14abb68dfef1136da714b0c561101` | `model-00001-of-00009.safetensors`: `6a2170addf84b88499bda86cfd28a9a564f99767d7ece61d327dcc1e464f1b5b` |
| | | `model-00002-of-00009.safetensors`: `8766bfc50c605b72627fd93b88f48890f00a69dc7d79da04655c4075781f2e6f` |
| | | `model-00003-of-00009.safetensors`: `9b9147f88bba9deb7510f5165783ff90616201cc364163f42f4ad9f3b83fc0ac` |
| | | `model-00004-of-00009.safetensors`: `3b6a024a4528c801fbcfa08ed67ad6716292d9b8c6d6774ae74a7660cb7df482` |

The T5Gemma tokenizer JSON has SHA256
`7794135caa3ea73918949c902a781cc61dab674a4b59c17d85931c77c1114cbd`.
The tested four shards contain the encoder. The validation run used an
encoder-only index retaining the `model.encoder.*` entries and staged one
module's weights at a time. The `encode` command uses the official eager
loader and accepts the complete local T5Gemma checkpoint. On CPU the encoder
weights are widened to F32, which requires substantially more than 16 GiB.

```bash
.venv/bin/python -m pip install einops addict omegaconf
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git "$P/depth-anything-3"
git -C "$P/depth-anything-3" checkout --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
.venv/bin/python tools/oracle/motubrain2/make_observation.py "$MODEL" "$P/observation"
PYTHONPATH="$P/depth-anything-3/src${PYTHONPATH:+:$PYTHONPATH}" \
.venv/bin/python tools/oracle/motubrain2/observation.py encode \
  "$P/observation/observation.json" "$P/observation-request.json" \
  --official "$P/official" --bundle "$MODEL" \
  --wan /path/to/wan2.2-diffusers/vae --text-encoder /path/to/t5gemma \
  --da3 /path/to/DA3-LARGE-1.1 --device cpu --noise-seed 42 --steps 1

GGUF="$MODEL/gguf/Motubrain2.0-Base-q4_0.gguf"
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$GGUF" "$P/observation-request.json" "$P/observation-reference.json" \
  --official "$P/official" --threads 4
.venv/bin/python tools/oracle/motubrain2/smoke.py \
  "$GGUF" "$P/observation-request.json" "$P/observation-cpu" \
  --compute cpu --threads 4 --timeout 7200 --reference "$P/observation-reference.json" --gate quant

.venv/bin/python tools/oracle/motubrain2/observation.py decode \
  "$P/observation/observation.json" "$P/observation-cpu/cli.json" \
  "$P/observation-cpu/decoded.json" --official "$P/official" --bundle "$MODEL"
```

The `encode` command applies the release's prompt template and preserves the
official feature positions and masks. The recorded replay serialized explicit
noise from the CPU PyTorch generator at seed 42. The command above embeds
both noise arrays. Repeat `decode` with `http.json` to compare the
two transports. `decode` saves `decoded_action` and
`decoded_valid` in the original profile's 25-channel coordinates. Video remains
in the model's latent space. The [usage guide](../../../docs/develop/MOTUBRAIN2.md)
documents both Rust entry points.

## Default sampler replay

Use the same encoded fixture, weights and explicit noise. Remove the step
override so both implementations read the released sampling default (30).
Keep the original numeric JSON spelling to avoid rounding the input again.
The recorded run reused an official prediction with `steps=30` set explicitly.
The command below generates the same reference from the default in the GGUF.

```bash
.venv/bin/python - "$P/observation-request.json" "$P/default-request.json" <<'PY'
from pathlib import Path
import json, re, sys
source = Path(sys.argv[1]).read_bytes()
output, count = re.subn(rb',\s*"steps"\s*:\s*1(?=\s*[,}])', b'', source)
assert count == 1 and "steps" not in json.loads(output)
Path(sys.argv[2]).write_bytes(output)
PY
.venv/bin/python -m tools.oracle.motubrain2.compare reference \
  "$GGUF" "$P/default-request.json" "$P/default-reference.json" \
  --official "$P/official" --threads 4
for policy in vulkan auto cpu; do
  threads=4
  if [ "$policy" = cpu ]; then threads="${CPU_THREADS:-4}"; fi
  RMI_MOTUBRAIN_CACHE_MIB=512 .venv/bin/python tools/oracle/motubrain2/smoke.py \
    "$GGUF" "$P/default-request.json" "$P/default-$policy" \
    --reference "$P/default-reference.json" --gate quant --compute "$policy" \
    --threads "$threads" --timeout 43200
done
```

## Native cameras, action decoding and pixels

Prepare the `components.json` manifest in the [usage guide](../../../docs/develop/MOTUBRAIN2.md).
Use the `vulkan,parity-trace` binaries above. The following command checks the
one-step fixture using the official tokenizer and encoders as the reference.

```bash
.venv/bin/python - "$MODEL" "$P" <<'PY'
from pathlib import Path
from transformers import AutoTokenizer
import json, sys
model, root = map(Path, sys.argv[1:])
spec = json.loads((model / 'sampling.json').read_bytes())['io_contract']['embodiments']['astribot_s1']
instruction = json.loads((root / 'observation/observation.json').read_bytes())['instruction']
text = spec['prompt_template'].format(instruction=instruction)
tokenizer = AutoTokenizer.from_pretrained(json.loads(Path('components.json').read_bytes())['text_encoder'],
                                          local_files_only=True)
ids = tokenizer(text, truncation=True, max_length=4096)['input_ids']
(root / 'text-token-ids.json').write_text(json.dumps(ids))
PY
for policy in auto cpu; do
  RMI_MOTUBRAIN_CACHE_MIB=512 .venv/bin/python tools/oracle/motubrain2/native_observation.py smoke \
    "$GGUF" components.json "$P/observation/observation.json" \
    "$P/observation-request.json" "$P/observation-reference.json" "$P/native-$policy" \
    --official "$P/official" --token-ids "$P/text-token-ids.json" --compute "$policy" \
    --gate quant --threads 4 --timeout 28800 --decode-video
done
```

The driver embeds the three PNGs and the saved noise arrays. It checks HTTP
admission, token IDs, coordinates, masks, the observed prefix and the masked
prediction. Each side's own predicted action is decoded by the pinned S1
codec. Each distinct set of predicted video latents is decoded on CPU with
the pinned Diffusers Wan2.2 VAE. PNG comparisons use decoded RGB values.
The CLI and HTTP outputs are also compared with each other. The driver writes
`transports.json` after each side so timing and HTTP status survive an
interrupted reference decode. Inspect `report.json` for the final decision,
measured device counters and errors.

To regrade saved outputs, select a new output directory and add
`--reuse-dir "$P/native-auto"`. The driver checks the saved request SHA256.
To prepare only the raw payload for the server, use
`native_observation.py input OBSERVATION ENCODED OUTPUT --decode-video`.

## Text feature check

The encoded fixture and tokenizer output above also isolate T5Gemma from
the WAM. Extract the released prompt's F32 features and run the Rust
encoder separately. Use the same local encoder directory as in the manifest.

```bash
.venv/bin/python - "$P" <<'PY'
import json, sys, torch
from pathlib import Path
from safetensors.torch import save_file
root = Path(sys.argv[1])
inputs = json.loads((root / 'observation-request.json').read_bytes())
save_file({'text': torch.tensor(inputs['text'], dtype=torch.float32),
           'text_valid': torch.tensor(inputs['text_valid'], dtype=torch.bool)},
          root / 'text-reference.safetensors')
PY
.venv/bin/python tools/oracle/motubrain2/test_text.py \
  --sampling "$MODEL/sampling.json" --token-ids "$P/text-token-ids.json" \
  --reference "$P/text-reference.safetensors" --output "$P/text-fixture"
export RMI_T5GEMMA_MODEL="$(.venv/bin/python -c 'import json; print(json.load(open("components.json"))["text_encoder"])')"
export RMI_T5GEMMA_FIXTURE="$P/text-fixture" RMI_T5GEMMA_THREADS=4
for policy in cpu auto vulkan; do
  RMI_COMPUTE_TRACE=1 RMI_T5GEMMA_COMPUTE="$policy" CARGO_PROFILE_RELEASE_FAST_LTO=off \
    cargo test --locked --profile release-fast --features vulkan,parity-trace --lib -- \
    --ignored --test-threads=1 --nocapture text_encoder_released_checkpoint_matches_official_features
done
```

Check all 154 token IDs. Over the 154 × 3,584 features, the maximum absolute
error must be below 0.003 and relative RMSE below 0.0005. The Vulkan tree
reduction uses 32 lanes per output. It is independent of the CPU's SIMD width.
The short cancellation test also compares against a wider sum with tolerances.
