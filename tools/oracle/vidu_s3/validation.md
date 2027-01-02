# Vidu-S3-VTuber validation

Date: 2027-01-02. Host: Apple M3 Max (arm64, 16 cores, 64 GB), macOS 27.3,
rustc 1.99.1. Base commit: `660883bc7ff86ee575ee02d4f8ba71347b6655a4`.
Reference: DiffSynth-Studio `6bca5727541b64d80af11476bd028b6a172892a4`.
Model: `/Volumes/家用服务器专用/models/Vidu-S3-VTuber` + tokenizer
`/Volumes/家用服务器专用/models/t5gemma-9b-9b-prefixlm-it`.

## Contract

- Dense DiT (`ViduS3AvatarDiTPruned`): 24 layers, hidden 4096, 32 heads ×
  128, FFN 10880, video 48, text 3584, audio 64+768, 8 reference identity
  embeddings, sink 4 frames (`sink_chunks=2`), window 5 chunks (max 7),
  `sigmas = [1.0, 0.953125, 0.75, 0.0]`, modulation steps
  `[0, 750, 953.125, 1000]` × 1000.
- Text encoder: T5Gemma encoder, 42 layers, hidden 3584, 16 q / 8 kv heads,
  head dim 256, FFN 14336, sliding window 4096, attention logit softcap 50,
  convrot group 256.
- VAE: Wan2.2 48-channel causal VAE (encoder 2 residual blocks/stage, decoder
  3 residual blocks/stage, temporal down `[false, true, true]`).
- LightVAE: streaming decoder dims `[256, 256, 256, 128, 64]`, 48-channel
  latent input, temporal upsample at stages 0 and 1.
- Tokenizer: `t5gemma-9b-9b-prefixlm-it`, special tokens enabled, truncation
  4096, no padding.
- Weight storage: DiT + text encoder EntroPack raw INT8 (`compress_method:
  raw`, `dtype: int8`, per-row F32 `weight_quant_scale`, convrot group
  `choose_group(in_features, 256)`); VAE/LightVAE/audio embedding BF16.
  No F32/BF16 DiT release or GGUF export exists upstream; no converter was
  added.
- Architecture match: `dit_int8.json` contains `ViduS3AvatarDiTPruned`.

## Coverage matrix

| Capability | Weight format | Compute/KV | Backend | CLI evidence | HTTP evidence | Status (impl / verified) |
|---|---|---|---|---|---|---|
| First-frame avatar video, 0.5 s chunks | EntroPack INT8 DiT + T5Gemma, BF16 VAE/LightVAE | F32 activations with Q8_0 block-32 activation quantization, F32 KV | CPU | `16×16` 0.5 s → 13 frames; `64×64` 0.5 s → 13 frames, body mean 126–142 | `POST /v1/videos/generations` 16×16 0.5 s → 200 `video/mp4`, pixel-identical to CLI (`max_abs_diff=0`) | 已实现 / 通过（小尺寸） |
| Context video (24 fps pose) | same | same | CPU | `64×64` 0.5 s with 13-frame context video → 13 frames | not run separately | 已实现 / CLI 通过，HTTP 未单独运行 |
| Reference images (≤3) | same | same | CPU | `64×64` 0.5 s with 1 reference → 13 frames | request parser accepts `references`; not run | 已实现 / CLI 通过，HTTP 未单独运行 |
| Multi-chunk (>0.5 s, KV history + trim) | same | same | CPU | not run with real weights | not run | 已实现 / 未运行（真实权重） |
| Prompt cache | same | same | CPU | exercised on repeated prompts within a process only | not run | 已实现 / 单元测试 |
| `--compute auto` | same | same | Auto | no Vulkan feature in this build → CPU fallback (same as CPU) | same | 已实现 / 通过（CPU fallback） |
| `--compute vulkan` | same | — | Vulkan | rejected: `Vidu-S3 currently supports --compute cpu and --compute auto; strict Vulkan is unavailable` | server startup rejected with same message | 未实现（attention/RoPE/VAE 无完整设备路径）/ 门禁通过 |
| Audio-driven motion | external audio VAE + wav2vec | — | — | `--audio` rejected | no field accepted | 未实现（缺外部 `GensPI/Vidu-S3` 资产） |
| Refiner / super-resolution | external refiner | — | — | not accepted | not accepted | 未实现 |
| LoRA loading (`lora.safetensors`) | BF16 base LoRA | — | — | not accepted | not accepted | 未实现 |
| GGUF export | — | — | — | — | — | 未实现（上游仅发布 safetensors） |
| JEV | — | — | — | — | — | 不适用（纯生成，无概率/评分语义） |

## Numerical alignment (DiT head forward, real weights)

Command: see `tools/oracle/vidu_s3/README.md`.

- Fixed input trace, 48 F32 outputs.
- Independent PyTorch oracle (F32 activations, F16-rounded Q8_0 weight row
  scales, dequantized convrot weights):
  - vs Rust production path (Q8_0 block-32 activation quantization):
    `max_abs = 0.02407`, `rmse = 0.009363`, `rel_rmse = 2.14%`,
    `cosine = 0.999784`.
  - vs Rust with `--q8-activation` oracle emulation of the NEON Q8_0 block
    quantizer: `max_abs = 0.01852`, `rmse = 0.008890`,
    `rel_rmse = 2.02%`, `cosine = 0.999797`.
- First divergence: patch embedding + RMSNorm match to six decimal places;
  differences appear at block 0 and grow through 24 residual layers.
- Sensitivity control: perturbing every oracle linear output by `1e-7`
  relative (pure F32 reduction-order noise) changes the final output by
  `max_abs = 0.03128`, `rel_rmse = 2.69%` — larger than the Rust/oracle
  difference. The observed gap is dominated by lossy quantization boundary
  flips amplified by the 24-layer stack, not a graph mismatch.
- Threshold: lossy path accepted at `cosine ≥ 0.999`, `rel_rmse ≤ 5%`; no
  bit-exact claim.
- Reference BF16 + per-row W8A8 CUDA oracle was not executed (DiffSynth
  import requires Triton/CUDA); the independent F32 oracle above uses the
  same released weights and graph contract.

## End-to-end smoke

- CLI 16×16, 0.5 s, seed 42, CPU 8 threads: 13 frames, 24 fps, H.264 MP4
  (`/tmp/vidu16_run3.mp4`); head frame mean 119.66 (input mean ~122.7);
  body frames are dark at 1×1 latent grid (out-of-distribution).
- CLI 64×64, 0.5 s, seed 42, CPU 8 threads: 13 frames, body frame mean
  126–142, std 39–62.
- CLI 64×64 with `--video` (13-frame 24 fps context) and `--reference`:
  13 frames, mean 121–134, std 36–43.
- HTTP 16×16 0.5 s: `200 video/mp4`, 2021 bytes, 13 frames, pixel-identical
  to the CLI output (`max_abs_diff = 0`).
- Error paths: missing `--image`, `--duration 0.75`, `--audio`, strict
  Vulkan all rejected with explicit messages; HTTP invalid width / unknown
  model / malformed image data URL return 400 with JSON errors.

## Shared-code impact

- `src/models/motubrain2/text.rs`: adds `TextEncoder::from_source` and an
  opt-in `convrot_group`; existing `TextEncoder::open` keeps
  `convrot_group=None` and the same default path. `load_linear` additionally
  accepts Q8_0 storage (new path only; existing F32/F16/BF16 callers
  unchanged).
- `src/models/diffusion/dreamx/video_vae.rs`: adds
  `StreamingLightVaeDecoder` reusing `LightVaeDecoderCore` and `CausalCache`;
  existing `LightVaeDecoderCore::decode_frames` unchanged.
- `src/ops/convrot.rs`: new shared op with dense-Kronecker unit tests.
- No new binary targets; existing `rust-model-inference` /
  `rust-model-server` are reused.

## Not verified / limitations

- Real-weight multi-chunk generation (>0.5 s, history window eviction) and
  HTTP context-video / reference requests.
- Text encoder numerical alignment against the official T5Gemma oracle
  (tokenization and end-to-end prompt encoding run; per-layer logits not
  compared).
- VAE / LightVAE numerical alignment against the official Wan VAE oracle.
- Auto with a Vulkan-enabled build and a usable device (no Vulkan feature or
  device test on this host); GPU performance comparison.
- Audio-driven motion, refiner, LoRA loading, GGUF export.
