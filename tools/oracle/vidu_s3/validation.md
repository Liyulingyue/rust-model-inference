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
- Image/video preprocessing: EXIF orientation, RGBA composited on white,
  Pillow-compatible bicubic resize (including reference dimensions rounded to
  16-pixel multiples); context video decoded at 24 fps and capped at 512 MiB
  of decoded RGB frames.
- Weight storage: DiT + text encoder EntroPack raw INT8 (`compress_method:
  raw`, `dtype: int8`, per-row F32 `weight_quant_scale`, convrot group
  `choose_group(in_features, 256)`); VAE/LightVAE/audio embedding BF16.
  No F32/BF16 DiT release or GGUF export exists upstream; no converter was
  added.
- Architecture match: `dit_int8.json` names the
  `ViduS3AvatarDiTPruned` model class.

## Coverage matrix

| Capability | Weight format | Compute/KV | Backend | CLI evidence | HTTP evidence | Status (impl / verified) |
|---|---|---|---|---|---|---|
| First-frame avatar video, 0.5 s chunks | EntroPack INT8 DiT + T5Gemma, BF16 VAE/LightVAE | F32 activations with Q8_0 block-32 activation quantization, F32 KV | CPU | `16×16` 0.5 s → 13 frames; `64×64` 0.5 s with context/reference → 13 frames | `POST /v1/videos/generations` 16×16 0.5 s → 200 `video/mp4`, pixel-identical to CLI (`max_abs_diff=0`) | 已实现 / 通过（小尺寸） |
| Context video (24 fps pose) | same | same | CPU | `64×64` 0.5 s with 13-frame context video + 1 reference → 13 frames | 16×16 0.5 s and 1.0 s with 13/25-frame context video → 200, 13/25 frames | 已实现 / 通过 |
| Reference images (≤3) | same | same | CPU | `64×64` 0.5 s with 1 reference → 13 frames | included in the context requests above; 1 reference → 200 | 已实现 / 通过 |
| Multi-chunk (>0.5 s, KV history + trim) | same | same | CPU | not run separately (HTTP covers 2 and 8 chunks) | 16×16 1.0 s → 25 frames; 4.0 s → 97 frames (8 chunks, history trim after 7 entries) | 已实现 / 通过（CPU smoke；未做逐层 oracle） |
| Prompt cache | same | same | CPU | exercised on repeated prompts within a process | reused across the HTTP requests in one server process | 已实现 / 通过 |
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

## Numerical alignment (VAE encoder and streaming LightVAE, real weights)

Commands: see `tools/oracle/vidu_s3/README.md`.

- VAE encoder fixed trace: 13 frames at 16×16, 48×4×1×1 F32 latent, compared
  with the official `WanVideoVAE38` module loaded from `vae.safetensors` in
  F32. Metrics: `max_abs = 4.77e-6`, `rmse = 1.18e-6`,
  `rel_rmse = 9.28e-7`, `cosine = 0.9999999999996`.
- Streaming LightVAE fixed trace: one 1-frame head chunk followed by one
  3-frame body chunk in Rust, 48×depth×2×2 latent, compared with the official
  `ViduS3LightVAE` module loaded from `lightvae_decoder.safetensors` in F32
  called once on the concatenated 1+3 latent frames (the production streaming
  call shape; concatenated vs split differs by `8.3e-7` in F32). Both
  implementations emit 13 frames at 32×32 with `max_abs = 0`, `rmse = 0`
  after the same `[-1, 1]` to uint8 conversion.
- These traces validate the VAE/LightVAE graphs and streaming cache semantics;
  they are fixed-input checks, not a claim that all lossy BF16/CUDA paths are
  bit-exact. The DiT head trace above remains the tolerance-based lossy check.

## End-to-end smoke

- CLI 16×16, 0.5 s, seed 42, CPU 8 threads: 13 frames, 24 fps, H.264 MP4
  (`/tmp/vidu16_review.mp4`); head frame mean 119.66; 1×1 latent grid output
  is out-of-distribution. Wall clock 71.5 s including model load.
- CLI 64×64, 0.5 s, seed 42, CPU 8 threads, with `--video` (13-frame 24 fps
  context) and `--reference` (`/tmp/vidu64_review_ctx_ref.mp4`): 13 frames,
  head mean/std 121.09/39.83, body frame mean 115.5–138.8, std 35.0–44.5;
  wall clock 60.9 s including model load.
- HTTP 16×16 0.5 s plain: `200 video/mp4`, 2009 bytes, 13 frames,
  pixel-identical to the CLI output (`max_abs_diff = 0`, 2.2 s).
- HTTP 16×16 0.5 s with context video + 1 reference: `200 video/mp4`,
  2011 bytes, 13 frames (3.1 s).
- HTTP 16×16 1.0 s with 25-frame context video + 1 reference: `200 video/mp4`,
  2536 bytes, 25 frames (4.9 s).
- HTTP 16×16 4.0 s plain: `200 video/mp4`, 5271 bytes, 97 frames (14.4 s);
  covers the 7-entry history cap and eviction path.
- Error paths: missing `--image`, `--duration 0.75`, `--audio`, strict
  Vulkan all rejected with explicit messages; HTTP empty/oversized prompt,
  invalid width, too many references, unknown model, malformed image data URL
  and oversized decoded context video return 400 with JSON errors; missing
  or unknown JSON fields return 422 and malformed JSON returns 400.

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

- Per-layer numerical alignment of references, context video, history, and
  multi-step (steps 1–3) DiT forwards; the real-weight DiT oracle trace covers
  only the step-0 head forward without history/context/reference.
- Text encoder numerical alignment against the official T5Gemma oracle
  (tokenization and end-to-end prompt encoding run; per-layer logits not
  compared).
- Auto with a Vulkan-enabled build and a usable device (no Vulkan feature or
  device test on this host); GPU performance comparison.
- Audio-driven motion, refiner, LoRA loading, GGUF export.
