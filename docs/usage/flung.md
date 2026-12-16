# FLUNG-8B usage

FLUNG-8B runs from either the official safetensors directory or a
self-contained GGUF produced by this repository. The CLI and non-streaming HTTP
route default to CPU; `--compute auto|vulkan` moves linear projections to the
device while attention, embedding lookup and the sampler stay on the host.

## Download layout

```text
models/FLUNG-8B/
  config.json
  configuration_flung.py
  generation_flung.py
  modeling_flung.py
  model.safetensors
  tokenizer.json
  tokenizer_config.json
```

`model.safetensors` is 18,064,204,440 bytes. The expected SHA-256 is
`44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e`.

## GGUF conversion

```bash
models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py \
  models/FLUNG-8B models/FLUNG-8B-BF16.gguf --type bf16

models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py \
  models/FLUNG-8B models/FLUNG-8B-Q4_0.gguf --type q4_0
```

The GGUF embeds `config.json`, `tokenizer.json` and `tokenizer_config.json`, so
`--model` can point directly at the `.gguf`. See
[`tools/converter/flung/README.md`](../../tools/converter/flung/README.md) for
`q4_k_mixed` / `q4_k` and the size table.

## CLI

Safetensors directory:

```bash
cargo build --profile release-fast --bin rust-model-inference

target/release-fast/rust-model-inference.exe \
  --model models/FLUNG-8B \
  --prompt "What is the capital of France? Answer in one short sentence." \
  --steps 4 \
  --max-tokens 32 \
  --threads 8 \
  --compute cpu \
  --temp 0.3 \
  --top-p 0.9 \
  --seed 1973
```

GGUF:

```bash
target/release-fast/rust-model-inference.exe \
  --model models/FLUNG-8B-BF16.gguf \
  --prompt "Hello! Reply briefly." \
  --steps 2 --max-tokens 128 --threads 8 \
  --compute cpu --temp 0.3 --top-p 0.9 --seed 1973
```

The prompt is rendered with the Qwen3 chat template used by the official
`FlungSamplingMixin.render` (no tools, no empty think block). The reply is
printed to stdout; diagnostics such as source, prompt tokens, steps, block
count and elapsed time go to stderr.

## HTTP

```bash
target/release-fast/rust-model-server.exe   --model models/FLUNG-8B-BF16.gguf   --host 127.0.0.1 --port 8080   --threads 8 --compute cpu
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions   -H 'Content-Type: application/json'   -d '{
    "messages": [{"role": "user", "content": "Hello! Reply briefly."}],
    "max_tokens": 32, "temperature": 0.3, "top_p": 0.9, "seed": 1973,
    "steps": 2, "stable_stop": 2
  }'
```

`steps` and `stable_stop` are FLUNG-specific extensions; they default to the
checkpoint's `generation_config.json` values (64 / 4). The route is
non-streaming because FLUNG commits whole 128-token blocks; `stream=true`
returns a 400 instead of pretending to stream sub-block tokens.

`--compute cpu` is the default. On an 8 GB card use the **Q4_0 GGUF** for
Vulkan: its 4.8 GB of weights plus the normalized embedding table and attention
arena fit in VRAM, and the per-weight runtime stays resident across forwards.
Q4_0 strict Vulkan ran 2-step/32 in about 7.1 s, 4-step/32 in 11–18 s and
64-step/128 in 213.8 s, with the same token IDs as BF16. The first expected-state
matmul is warmed at load and the host top-p sort uses a BF16 radix sort.

With a Q4_0 GGUF and a Vulkan device the model runs on the **persistent device
graph**: one denoising step is a single command buffer that holds all 34
layers, the final LayerNorm and the output head, so the activations never
leave VRAM. Measured on an RTX 3060 Ti 8 GB (128-token block, `--steps 64
--stable-stop 0`, prompt `"Hello! Reply briefly."`, seed 1973): **60.9 s** end
to end against **198.8 s** for the per-operator path
(`RMI_FLUNG_DEVICE_GRAPH=0`), a 3.3x speedup, and **7.4x** against the CPU
path on the same weights (451.6 s). Both paths produce the same
token IDs, `[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30]`, which is also
what the BF16 CPU reference produces.

The device graph's numerical contract differs from the per-operator path: it
keeps the activations in F32 instead of rounding them to BF16 at every
operator boundary, and it caches K/V in F32 instead of BF16. On the 64-step
run that difference did not change a single token. It is not a licence to
compare two different prompts though: FLUNG's reply is the argmax of a whole
128-token block, so a different prompt, a different `--steps` or a different
`--max-tokens` (the block length) lands on a different answer. Compare paths
with the same prompt, step count and block length.
See [`docs/develop/FLUNG_GPU_GRAPH.md`](../develop/FLUNG_GPU_GRAPH.md) for the
op mapping, the memory budget and the environment switches.

BF16 strict Vulkan also works and matches CPU, but 18 GB of weights cannot stay
resident on 8 GB; the per-forward upload path takes about 535 s, so it is only a
correctness/reference path. The remaining host-side sampler control
(top-p/softmax/argmax, SDE noise, block commit) is unchanged.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--steps` | 64 from `generation_config.json` | Denoising forwards per 128-token block; must be >= 2 |
| `--stable-stop` | 4 from config | Stop a block after this many unchanged argmax reads; clamped to `--steps` |
| `--max-tokens` | 2048 from config | Reply budget, capped by the 16384-token context |
| `--temp` | 0.3 | Temperature of the clean-state estimate |
| `--top-p` | 0.9 | Nucleus mass of the clean-state estimate |
| `--seed` | 1973 from config | Rust `StdRng` seed; not PyTorch's RNG |
| `--threads` | resolved from the host | CPU worker threads |
| `--compute cpu` | CPU | The only accepted backend |

`--compute auto` / `vulkan` are accepted for linear projections; strict Vulkan
requires a Vulkan build and a usable device. With a Q4_0 GGUF and a device,
Vulkan additionally selects the persistent device graph (all 34 layers in one
command buffer). Media, projector, JEV, rerank and embedding flags are rejected
as unsupported.

### Environment switches

| Variable | Effect |
|---|---|
| `RMI_FLUNG_DEVICE_GRAPH=0` | Disable the persistent device graph; run the per-operator path (the A/B baseline) |
| `RMI_FLUNG_DEVICE_CONTEXT=N` | KV cache size of the device graph, in tokens (default: the largest that fits) |
| `RMI_FLUNG_EXPECTED_CPU=1` | Compute `expected_state` on the host instead of uploading the 1.09 GB normalized embedding table |
| `RMI_FLUNG_PROFILE=1` | Print per-step timings (forward, top-p, expected state, device upload/record/submit/read) |

## Runtime notes

- 2-step sampling is a smoke test, not the quality recipe. The official
  default is 64 steps with stable-stop 4. On the tested 13-token prompt the
  2-step BF16 safetensors and GGUF reply IDs matched the official PyTorch run
  exactly.
- Q4_0 is a real quantized path: on the same 2-step prompt its first token
  changed (`Hello` → `Hi`) while the other 8 IDs stayed the same; on the
  4-step capital prompt it matched BF16 exactly. Treat this as a measured
  quantization boundary, not as a loader error.
- HTTP is non-streaming; `stream=true` is rejected. JEV/embedding are not
  applicable to this generation-only model.
- A 128-token reply block costs two full forwards at `--steps 2`; the
  default 64-step recipe is much slower on CPU. The full 64-forward path was
  validated with `--steps 64 --stable-stop 0` (729.8 s) and produced
  `Hello! How can I assist you today?`; the default `stable_stop=4` converged
  after 6 forwards in 56.8 s.
- The released `flow_velocity_head` is all zeros; the adapter detects this and
  skips that projection.
- K/V cache is BF16; activations and attention math are F32 with BF16
  rounding at the boundaries the official BF16 autocast would round. The
  persistent device graph is the exception: it keeps everything in F32 and
  caches K/V in F32, so its numbers are the same kind of approximation as the
  quantized path but not the same numbers.
- The 64-step Q4_0 device-graph run (`--steps 64 --stable-stop 0`, seed 1973,
  prompt `"Hello! Reply briefly."`) produced `Hello! How can I assist you today?`
  in 60.9 s on an RTX 3060 Ti — the same tokens as the per-operator path and
  the BF16 CPU reference. A different prompt lands on a different answer:
  `"Hello!"` gives `Hello! How can I help you today?`. That is the block
  sampler being sensitive to where the prompt sits in the 128-token block,
  not a routing error.
