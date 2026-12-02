# SenseNova-U1.6-8B-MoT F16/F32 converter

Converts the primary `SenseNova/SenseNova-U1.6-8B-MoT` BF16 safetensors to a
single GGUF that the runtime loads natively. `--quant`:

- `f16` (default, ~34 GB): 589 linear slots (both branches' q/k/v/o + MLP
  projections + `lm_head`) are re-encoded BF16 → F16 and run through the F16
  kernel. BF16→F16 is lossless within f16's range; the 527 F32 slots (norms,
  vision towers, embedders, ConvDecoder, `embed_tokens`) are upcast to F32
  exactly. Fast path keeps **f16 activations** — see the caveat below.
- `f32` (~67 GB): the 589 linear slots stay F32, so the default threaded
  kernel path runs **f32 activations × f32 weights** — the reference
  arithmetic at full speed. This is the accuracy configuration.

```bash
models/.venv/bin/python -m tools.converter.sensenova_u1.convert_sensenova_u1 \
  /mnt/data/SenseNova-U1.6-8B-MoT \
  --out /mnt/data/SenseNova-U1.6-8B-MoT-F16/SenseNova-U1.6-8B-MoT-F16.gguf \
  --reference /mnt/data/SenseNova-U1.6-8B-MoT-GGUF/SenseNova-U1.6-8B-MoT-Q8_0.gguf
```

- 1116-tensor contract identical to the published GGUF (names + GGUF dims);
  `--reference` diffs the export against a published file if provided.
- `config.json` must hash to the pinned `source_config_sha256`
  `b5c28b64…`; shard SHA-256s are recorded in the GGUF metadata.
- F16 exponent-range violations: |x| > 65504 or non-finite sources abort the
  export; nonzero values below the smallest subnormal (~6e-8) flush to zero
  and are reported on stderr (absolute loss per value < 6e-8, far below F16
  rounding).

Why these formats: the released GGUFs are Q4_0/Q6_K/Q8_0 only, and the Q8_0
fast path quantises *activations*, which is the measured root cause of the
port's divergence from the oracle (psnr 7.83 dB). On an F16 file,
`RMI_F32_ACTIVATIONS=1` swaps to the reference arithmetic (f32 activations ×
dequantised weights, sequential parity mode); the `f32` export runs the same
arithmetic through the normal threaded path without the env flag.
