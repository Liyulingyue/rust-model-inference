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
requires a Vulkan build and a usable device. Media, projector, JEV, rerank and
embedding flags are rejected as unsupported.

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
  rounding at the boundaries the official BF16 autocast would round.
