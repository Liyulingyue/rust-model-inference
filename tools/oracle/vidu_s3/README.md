# Vidu-S3-VTuber Oracle

`dit_oracle.py` is an independent PyTorch (CPU F32) implementation of the
released dense DiT graph. It reads the EntroPack INT8 checkpoint directly
(no DiffSynth import) and dequantizes the convrot-rotated weights in F32.
`vae_oracle.py` and `lightvae_oracle.py` load the official Wan2.2 VAE and
LightVAE model modules directly (without importing DiffSynth's CUDA/Triton
top-level package) and compare the fixed Rust traces.

## Contract pin

- Reference: DiffSynth-Studio `6bca5727541b64d80af11476bd028b6a172892a4`
  (`diffsynth/pipelines/vidu_s3.py`, `vidu_s3_streaming.py`,
  `diffsynth/models/vidu_s3_dit.py`, `vidu_s3_kernels.py`,
  `vidu_s3_text_encoder.py`, `vidu_s3_light_vae.py`).
- Model: `DiffSynth-Studio/Vidu-S3-VTuber` on ModelScope.
- Tokenizer: `google/t5gemma-9b-9b-prefixlm-it` (`config.json`,
  `tokenizer.json`).

Released files (SHA256):

| File | SHA256 |
|---|---|
| `dit_int8.safetensors` | `f99767f102db955354f788e6d0718b0ddce83b4036851c1075b6739db1425288` |
| `text_encoder.safetensors` | `cbd314a020dd00af59eebc8d112ee0e3e41fe46f4893036e392e1228c90d4dd3` |
| `vae.safetensors` | `0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996` |
| `lightvae_decoder.safetensors` | `e6b3b7e8d4e418bc4dc1f3f79531246ef00e3fdca449f9eeea9663ef7a6d06b4` |
| `audio_embedding.safetensors` | `8ef35f7f5c061c80c60a15abafefc0f6126043a45f6eae19943a6fd83c14ed0e` |
| `dit_int8.json` | `3df7f4ae7c8b033ef3598e71d79652f6f84923b9ad6884afccadc0d53e90f7a2` |
| `text_encoder.json` | `ceecca1a001325a032b8d2c640e40a793adbb7cf9f0f1e15206dd421191d9c29` |

## What the oracle reproduces

- EntroPack raw INT8 codes + per-row `weight_quant_scale` (F16-rounded Q8_0
  row scale for the 32-wide blocks, exact F32 scale for the 48-wide patch
  projection).
- Convrot 4-way Hadamard rotation (`choose_group(..., 256)`), patch embedding
  inverse rotation, RMSNorm, SwiGLU MLP, dense attention with 32 heads × 128,
  video/audio RoPE, identity embeddings, modulation tables, final layer.
- Head forward fixed input used by the Rust ignored test:
  video `((i*17 % 101) - 50) / 50` (48), caption `((i*13 % 97) - 48) / 48`
  (2 × 3584), audio `((i*7 % 89) - 44) / 44` (8 × 832), grid 1 × 1 × 1,
  `step=0`, `write=true`, no history/references/context.

Because the checkpoint and the production kernel both quantize activations
(lossy), the oracle is compared by tolerance, not bit equality. The
`--q8-activation` mode additionally emulates the aarch64 NEON Q8_0 block-32
activation quantization (F16 block scales, round-to-nearest-even, integer
block dot + F32 accumulation) for a tighter diagnostic comparison.
`lightvae_oracle.py` calls the official streaming decoder once on the
concatenated 1+3-frame first chunk (production call shape), while the Rust
trace test splits that into 1-frame and 3-frame `decode_chunk` calls.

## Commands

```sh
python3 -m venv /tmp/vidu-oracle-venv
/tmp/vidu-oracle-venv/bin/pip install torch numpy safetensors einops tqdm

git clone https://github.com/modelscope/DiffSynth-Studio /tmp/DiffSynth-Studio
git -C /tmp/DiffSynth-Studio checkout 6bca5727541b64d80af11476bd028b6a172892a4

/tmp/vidu-oracle-venv/bin/python tools/oracle/vidu_s3/dit_oracle.py \
  --model models/Vidu-S3-VTuber --q8-activation \
  --rust /tmp/vidu-rust-head.f32

RMI_VIDU_MODEL_DIR="$PWD/models/Vidu-S3-VTuber" \
RMI_VIDU_TRACE_OUT=/tmp/vidu-rust-head.f32 \
cargo test --locked --profile release-fast --lib \
  models::diffusion::vidu_s3::model::tests::real_weight_head_forward_writes_trace \
  -- --ignored --nocapture

RMI_VIDU_MODEL_DIR="$PWD/models/Vidu-S3-VTuber" \
RMI_VIDU_LIGHTVAE_OUT=/tmp/vidu-lightvae-rust.rgb \
cargo test --locked --lib \
  models::diffusion::vidu_s3::pipeline::tests::real_weight_streaming_lightvae_writes_trace \
  -- --ignored --nocapture
/tmp/vidu-oracle-venv/bin/python tools/oracle/vidu_s3/lightvae_oracle.py \
  --model models/Vidu-S3-VTuber --rust /tmp/vidu-lightvae-rust.rgb

RMI_VIDU_MODEL_DIR="$PWD/models/Vidu-S3-VTuber" \
RMI_VIDU_VAE_OUT=/tmp/vidu-vae-rust.f32 \
cargo test --locked --lib \
  models::diffusion::vidu_s3::pipeline::tests::real_weight_vae_encoder_writes_trace \
  -- --ignored --nocapture
/tmp/vidu-oracle-venv/bin/python tools/oracle/vidu_s3/vae_oracle.py \
  --model models/Vidu-S3-VTuber --rust /tmp/vidu-vae-rust.f32
```

`VIDU_TRACE_LAYERS=1` prints the first four hidden values after patch
embedding and after each block for divergence hunting; the patch embedding
row matches the Rust trace to six decimal places.

## Notes

- The reference pipeline runs the DiT and text encoder in BF16 on CUDA with
  per-row W8A8 activation quantization; this repository computes in F32 with
  Q8_0 block-32 activation quantization. Both are lossy and neither is
  bit-exact against the other.
- LightVAE denormalization in the reference rounds the reciprocal standard
  deviation to BF16 (`z / (1/std) + mean`); this repository uses the exact
  F32 `z * std + mean` (the more accurate form).
