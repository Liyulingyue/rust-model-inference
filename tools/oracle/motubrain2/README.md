# Motubrain2.0-Base Oracle

The [validation record](validation.md) pins the ModelScope revision and weight
digests and reports the real-weight and fixture results. The published release
is licensed CC BY-NC-SA 4.0. The conversion and tests use files you acquire locally.

## Prepare the release and the reference

Run these commands from the repository root in the repository's Python environment.

```bash
MODEL=models/Motubrain2.0-Base
P=target/motubrain2-contract
REVISION=1ba260c7f8cf68327731e12194e19a5566320668
mkdir -p "$MODEL" "$P"
# ModelScope's file API accepts commit SHAs, including releases without tags.
for file in config.json sampling.json model.safetensors astribot_s1_profile.json \
  astribot_s1_action_stats.json LICENSE; do
  curl --fail --silent --show-error --location --get \
    --data-urlencode "Revision=$REVISION" --data-urlencode "FilePath=$file" \
    https://www.modelscope.cn/api/v1/models/GensPI/Motubrain2.0-Base/repo \
    --output "$MODEL/$file.partial" || break
  mv "$MODEL/$file.partial" "$MODEL/$file" || break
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
for format in f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q6_k native; do
  case "$format" in
    f32|f16|bf16) weights="$P/tiny/$format.gguf"; gate=$format ;;
    native) weights="$P/tiny"; gate=bf16 ;;
    *) weights="$P/tiny/$format.gguf"; gate=quant ;;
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
.venv/bin/python -m pytest -q tools/oracle/motubrain2
```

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
.venv/bin/python tools/oracle/motubrain2/smoke.py \
  "$GGUF" "$P/default-request.json" "$P/default-vulkan" \
  --reference "$P/default-reference.json" --gate quant --compute vulkan --threads 4 --timeout 28800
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
.venv/bin/python tools/oracle/motubrain2/native_observation.py smoke \
  "$GGUF" components.json "$P/observation/observation.json" \
  "$P/observation-request.json" "$P/observation-reference.json" "$P/native-auto" \
  --official "$P/official" --token-ids "$P/text-token-ids.json" --compute auto \
  --gate quant --threads 4 --timeout 7200 --decode-video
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
