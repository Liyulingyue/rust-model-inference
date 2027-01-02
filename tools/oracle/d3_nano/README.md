# d3.1-nano oracle

Measured results and the per-combination status are in
[validation.md](validation.md) and [coverage.csv](coverage.csv).

The pinned checkpoint is ModelScope `vllm-sr/d3.1-nano` (snapshot verified
2026-12-24). `MODEL_MANIFEST.json` has SHA256
`bae04993b12714284a0ea768cc4c5a682340a88c5da4bab1ba4aca4e655e2368`; its
`files_sha256` and `files_bytes` pin `model.safetensors`,
`readout.safetensors`, the tokenizer/template/preprocessors, and the official
runtime files. The runtime files are byte-identical to the pinned `d3-turbo`
runtime (`d3_runtime.py` SHA256
`ce79977d22c2307f00c03b4c214a21b9fee0dc9ab566ac04adc76524f8380380`,
`d3_format.py` SHA256
`5bfc10d47481f7ce18a0ce47a9588fa3d484b5ec1d9b1e762fe6b800d335c693`).

The checkpoint is a Qwen3.5-2B `prefix_bidir` model with the
`d3-code-readout-v1` protocol, 255 F32 code rows, and no `systemone` block.
Only `choice`, `noul`, and `score` are supported; `box` and `track` are
refused with the official reasons. State `assets` are supported, question
`assets` are refused, and direct top-level images/videos are shared by score
questions.

## Reproduce

Run from the repository root with the model at `models/d3.1-nano` (a symlink
to the external weight volume is fine):

```bash
python -m tools.converter.d3_nano.convert models/d3.1-nano \
  target/d3-nano/d3.1-nano-bf16.gguf --type bf16

PYTHONPATH=tools/oracle/vela3 python tools/oracle/d3_nano/trace.py \
  --model models/d3.1-nano --request tools/oracle/d3_nano/one.json \
  --out target/d3-nano/oracle-f32.jsonl --threads 8

RMI_PARITY_TRACE=$PWD/target/d3-nano/native-f32.jsonl \
  rust-model-inference --model models/d3.1-nano \
  --system-one-request tools/oracle/d3_nano/one.json --compute cpu --threads 8

python tools/oracle/d3_turbo/compare.py \
  target/d3-nano/oracle-f32.jsonl target/d3-nano/native-f32.jsonl
```

For a converted GGUF, pass `--gguf <file>` to `trace.py` and use the same
file in the native run. For F16 and block-quantized formats pass
`--activation-quantization` to the oracle and `--lossy` to `compare.py`; the
independent `gguf` package dequantizes the file and applies the shared CPU
activation rounding contract. The default comparison gate is the existing D3
gate: exact token IDs/positions, pointwise `atol=5e-4, rtol=1e-4` for F32,
and relative RMSE ≤ 0.02 / cosine ≥ 0.9998 (plus logit bounds) for lossy CPU
activations.

`--activation-contract auto|division|reciprocal` selects the Q8 activation
rounding formula; `auto` follows the host kernel (x86_64 AVX2 division,
aarch64 NEON/scalar reciprocal).

The shared `tools/oracle/d3_turbo/entries.py` probes real CLI/HTTP entries;
for d3.1-nano use:

```bash
python tools/oracle/d3_turbo/entries.py \
  --model models/d3.1-nano \
  --ggufs target/d3-nano/gguf --gguf-prefix d3.1-nano \
  --request tools/oracle/d3_nano/one.json \
  --out target/d3-nano/entries --threads 8
```

`--compute cpu|auto|vulkan` and `--formats` select the matrix rows. Set
`RMI_COMPUTE_TRACE=1` (the probe does this) and inspect `device_submissions`;
an Auto CPU fallback or a strict-Vulkan refusal is not GPU execution
evidence.
