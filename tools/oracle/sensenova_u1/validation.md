# SenseNova-U1.6-8B-MoT — validation record

Two sessions are recorded here:

- **2026-11-26, remote** — AMD Radeon Cloud box (`36.150.116.206`, 128 cores,
  cgroup `memory.max` ≈ 55 GB, ROCm 7.2.4 / 1 × gfx1100 visible).
- **2026-12-01, local** — 48-core host, 251 GB RAM, 2 × NVIDIA Ada Lovelace machine,
  Vulkan build. This session re-ran the oracle **locally** and closed the
  remaining gap.

Oracle: `github.com/OpenSenseNova/SenseNova-U1` @ `d2d9bd1`.
Weights: `SenseNova/SenseNova-U1.6-8B-MoT-GGUF`, `Q8_0`,
20,695,981,472 B, sha256 `097ca40a942211c89fe0e945add3d159839e904a16feb5f9d0d14ba8e6644806`
(verified on the box before any run).

## Status: numeric alignment PASSING (image parity)

The port now reproduces the oracle's image. 512×512, 4 steps, cfg 4.0, seed 42,
Q8_0 weights, CPU fast path: **43.83 dB PSNR** against the oracle CLI smoke PNG,
with the same content (red apple 5.4 %, white table 61.5 % vs oracle 5.4 % /
63.4 %). The two bugs that caused the earlier mismatch were **layout bugs in the
port**, not precision — see §4.

## 1. What is verified

| Check | Result | Evidence |
| --- | --- | --- |
| Tensor contract (names) | **1115 / 1115 exact** | `gguf_dump.py` on the real GGUF vs the names `trunk.rs`/`vision.rs`/`fm.rs` build. Only `language_model.lm_head.weight` is unread (T2I never emits logits). |
| Tensor contract (shapes) | **0 mismatches / 1115** | Same dump, per-tensor `dims` compared against `config.rs`. |
| Unit tests | **pass** | `cargo test --profile release-fast` (1891 tests on `main` @ `d700e2ea`; 52 of them SenseNova). |
| Tokenizer | **matches the oracle exactly** | Conditional prompt 266 ids, unconditional 9 ids, pinned in `tokenizer.rs` tests and cross-checked against `added_tokens.json`; `merges.txt` byte-identical to the HF copy. |
| Chat template | **exact** | `neo1_0` MPT render including the "empty system message emits no system block" quirk. |
| `timesteps` | **bit-identical** | Rust vs oracle `timesteps.npy`: `[0, 0.10000002, 0.25, 0.5, 1.0]`, `max_abs = 0`. |
| Initial noise (`TorchMt19937`) | **matches** | `noise_init`: `max_abs 4.4e-6`, rel `4.6e-7` — the repo's torch-compatible MT19937 reproduces `torch.randn(Generator('cpu').manual_seed(42))`. |
| Vision tower + timestep/noise embedders | **matches** | `step0_image_embeds`: rel `1.4e-6`, `max_abs 1.8e-3`. Proves patch-embed conv, 2-D interleaved RoPE, 2×2 downsample conv, exact-erf GELU, both MLP embedders and patchify ordering. |
| ConvDecoder (pixel head) | **exact** | Fed the same input to the Rust decoder and a torch rebuild from the GGUF (`probe_decoder.py`): every stage — ps1, conv1, GELU, ps2, conv2, ps3 — `rel ≤ 3.2e-6`. |
| Trunk (gen branch) | **matches** | Post-`norm_mot_gen` hidden and the `decoder_in` tensor it feeds: rel `2.5e-7` vs the oracle (same F32 weights on both sides). |
| Prefix pass (understanding branch) | **correct** | `prefix_kv_layer{00,01,21,41}_{k,v}` `corr ≥ 0.9996`; `prefix_last_hidden_state_cond` `corr 0.99965`. |
| 4-step trajectory | **matches** | Same-weight (F32 GGUF) replay against `make_reference.py`: `z_next` rel `4.2e-7 → 6.3e-7 → 1.7e-6 → 2.2e-5` over the four steps; final latent rel `2.2e-5`. |
| End-to-end CLI | **matches** | `--model …Q8_0.gguf --prompt … --width 512 --height 512 --steps 4 --cfg 4.0 --seed 42 --out …` → PNG in **110.6 s**, **43.83 dB** vs the oracle smoke PNG. |

## 2. Performance

Same machine, same weights, same input (512×512, 4 steps).

### Local host (48 cores, 2 × Ada Lovelace machine, 2026-12-01)

| Implementation | Wall clock | Notes |
| --- | --- | --- |
| Oracle (torch, CPU, f32 compute, Q8_0 weights) | **123.9 s** generate | `manifest.json` of `make_reference.py`; `--verify-png` ⇒ `match_exact = true`. |
| Rust, CPU, Q8_0 fast path (Q8_0 activations) | **110.6 s** | 43.83 dB vs oracle. |
| Rust, CPU, F16 GGUF (F16 activations) | **397.5 s** | 50.86 dB vs oracle. |
| Rust, GPU `--compute auto` | **188.8 s** | 42.31 dB vs oracle; 50.51 dB vs the CPU run. |
| Rust, GPU `--compute vulkan` | **273.0 s** | 42.31 dB vs oracle. |
| Rust, F16 GGUF + `RMI_F32_ACTIVATIONS=1` | **3247 s** | reference-arithmetic parity path (f32 activations, f16 weights). |
| Rust, F32 GGUF + `RMI_F32_ACTIVATIONS=1` | **5292 s** | exact-weight parity path; latent rel `2.2e-5`. |

The GPU paths are **slower** on this host, and that is expected: only the linear
projections move to the device (attention / conv / decoder stay on the host), and
this model issues ≈ 5000 *small* GEMMs per run (4 steps × 2 CFG branches × 42
layers × ~7 linears, plus both vision towers and the ConvDecoder). Each one pays
a host↔device round trip of a few MB, which costs more than the GEMM itself on
48 host cores. The GPU path pays off on machines with few cores; it is not a
regression.

### Remote box (128 cores, AMD, 2026-11-26)

| Implementation | Wall clock, 512×512, 4 steps | Peak RSS |
| --- | --- | --- |
| Python oracle (CPU, f32, dequant-on-forward) | **1057.2 s** | 33.8 GiB |
| Rust port (CPU, f32, `Weight` Q8_0 kernels) | **152–190 s** | ~17 GiB |

≈ **6–7× faster than the reference** on the CPU path.

## 3. Coverage matrix

| Weight format | Load | CPU forward | GPU `--compute auto` | GPU `--compute vulkan` | CLI | HTTP |
| --- | --- | --- | --- | --- | --- | --- |
| `Q8_0` (published) | 已实现 / 通过 | 已实现 / **通过** (43.83 dB) | 已实现 / **通过** (42.31 dB) | 已实现 / **通过** (42.31 dB) | 已实现 / 已验证 | 未接线¹ |
| `Q6_K` | 已实现 / 未运行 | 已实现 / 未运行 | 未运行 | 未运行 | 已实现 / 未运行 | 未接线¹ |
| `Q4_0` | 已实现 / 未运行 | 已实现 / 未运行 | 未运行 | 未运行 | 已实现 / 未运行 | 未接线¹ |
| `F16` (自建转换器) | 已实现 / 已验证 | 已实现 / **通过** (50.86 dB) | 未运行 | 未运行 | 已实现 / 已验证 | 未接线¹ |
| `F32` (自建转换器) | 已实现 / 已验证 | 已实现 / **通过** (latent rel 2.2e-5) | 未运行 | 未运行 | 已实现 / 已验证 | 未接线¹ |

¹ HTTP is **not wired for this model**. `main` now serves
`POST /v1/images/generations` for P-JiT / Z-Image / ERNIE-Image, but the backend
is selected by the model's weights and SenseNova-U1.6 is not registered on it —
so the capability exists in the repo and this model is simply not connected.
That is a real remaining gap, not "not applicable".

`Q6_K` / `Q4_0` were downloaded on an earlier instance of the box but that
instance was reclaimed before they could be exercised; only `Q8_0` was run.

The Vulkan rows are **hybrid**: the device runs the linear projections
(`Weight::from_quantized` wraps each one in a `VulkanKernel`); attention, RoPE,
norms, the ConvDecoder and the sampler stay on the host. There is no complete
device path for this architecture.

## 4. Root cause of the earlier mismatch — two layout bugs in the port

**Superseded:** the 2026-11-26 session concluded "activation quantization, not a
porting bug" (§4.6 below keeps those measurements, they are real). The
conclusion was wrong: the image mismatch was caused by two layout bugs, and
activation quantization costs ~40 dB of PSNR, not the image.

### 4.1 Bug 1 — the pixel→patch repack used `PATCH_SIZE` instead of `TOKEN_SIDE`

The oracle rearranges the ConvDecoder's pixel output into the latent token
layout with

```python
smoothed = out.view(B, 3, token_h, 32, token_w, 32)
x_pred = torch.einsum("b c h p w q -> b h w p q c", smoothed).view(B, L, 3072)
```

i.e. **each token owns a 32×32 pixel block** (`TOKEN_SIDE = PATCH_SIZE *
MERGE_SIZE = 32`), stored as `(p, q, c)`. The Rust port looped `p`/`q` over
`PATCH_SIZE` (16) and used 16 as the destination stride, so each token received
only the top-left 16×16 quarter of its block, at the wrong offsets.

Symptom in the trace: token 0's first 48 values (16 pixels) matched the oracle
exactly and **every value from index 48 on was wrong** — index 48 is exactly
`(p = 0, q = 16) × 3 channels`, the first pixel of the block that the 16-wide
loop never reached. 95 % of all values differed.

Fix: loop bounds and destination stride use `TOKEN_SIDE` (32).

The root of the mistake was the contract document: `docs/develop/SENSENOVA_U1.md`
§5 wrote `x_pred = out.permute(0,2,3,1).view(1, L, 3072)`, which is *not* what
the oracle does — it hides the per-token 32×32 blocking that the repack has to
respect. §5 of that document has been corrected.

### 4.2 Bug 2 — `to_rgb8` treated the channel-major image as interleaved RGB

`unpatchify` returns `[3, H, W]` (channel-major). `to_rgb8` copied it
index-for-index into the interleaved `[H, W, 3]` PNG buffer, so the PNG was a
channel-major image read as interleaved RGB.

This is why the bug survived the earlier statistics: the **value multiset is
unchanged**, so the mean (215.6) and the white fraction (61–77 %) kept looking
plausible while the picture was scrambled and the red apple turned into grey
blobs.

Evidence: the dumped `final_image_prediction` matched the oracle's
`final_image_prediction.npy` at rel `2.2e-5`, yet the PNG was 9.67 dB from the
oracle's; repacking the *same array* with the corrected layout gave 84.06 dB.

Fix: explicit `c`/`y`/`x` → `(y * W + x) * 3 + c` conversion; the unit test now
pins the interleaved layout.

### 4.3 Why the earlier probes missed both

- `probe_decoder.py` compares the ConvDecoder's **internal** stages (ps1 … ps3).
  It never covered the repack *out of* the decoder into the latent layout — which
  is exactly where bug 1 lives.
- `probe_trunk.py` compares hidden states inside the trunk. It never covered the
  image write path — which is exactly where bug 2 lives.

Both probes stopped one boundary before the bug. A probe that compares the
**final PNG** (or the final latent) would have caught both immediately.

### 4.4 Same-weight parity, measured against the oracle (F32 GGUF)

The oracle can load a GGUF directly, so the reference was regenerated from an
F32 GGUF built by `tools/converter/sensenova_u1/convert_sensenova_u1.py --quant
f32` (exact BF16 values — the F32 slots are the BF16 values themselves). Both
sides then run the same numbers.

| checkpoint | rel (max_abs / max) |
| --- | --- |
| `noise_init` / `step0_z` | 4.6e-7 |
| `step0_image_embeds` | 1.4e-6 |
| post-`norm_mot_gen` hidden | 2.5e-7 |
| `decoder_in` | 2.5e-7 |
| `step0_v_pred_cond` | 4.4e-7 |
| `step0_v_pred` (CFG-combined) | 1.3e-6 |
| `step0_z_next` | 4.2e-7 |
| `step1_z_next` | 6.3e-7 |
| `step2_z_next` | 1.7e-6 |
| `step3_z_next` | 2.2e-5 |
| `final_image_prediction` | 2.2e-5 |

The growth from 4e-7 to 2e-5 is the flow's own sensitivity (cfg 4.0 multiplies
the branch difference by 4 every step), not an error in the port: the same
growth appears between the oracle's Q8_0 and F32 runs.

### 4.5 End-to-end image parity

| Run | vs oracle smoke PNG | vs CPU run |
| --- | --- | --- |
| CPU, Q8_0 (Q8_0 activations) | **43.83 dB** | — |
| CPU, F16 GGUF (F16 activations) | **50.86 dB** | — |
| GPU `--compute auto`, Q8_0 | **42.31 dB** | 50.51 dB |
| GPU `--compute vulkan`, Q8_0 | **42.31 dB** | — |
| F32 weights, f32 activations (final latent repacked) | **84.06 dB** | — |

Content matches the oracle in every case: red apple 5.3–5.4 %, white table
60.6–64.5 % (oracle 5.4 % / 63.4 %). The F16 run lands on the oracle's *F32*
picture (50.86 dB vs 50.87 dB for oracle-F32 vs oracle-Q8) — the published
Q8_0 checkpoint is the only one that differs from the exact weights.

### 4.6 Activation quantization — still real, but not the blocker

The 2026-11-26 measurements on the prefix branch stand (Q8_0 weights, Rust Q8_0
activations vs the oracle's f32 activations):

| point | corr | rel |
| --- | --- | --- |
| `prefix_embed` (embed_tokens output) | **1.00000000** | 0 |
| `prefix_l0_normed` (input_layernorm) | **1.00000000** | 7.97e-8 |
| `prefix_l0_q` (q_proj output) | 0.99999654 | **1.96e-3** |
| `prefix_l0_k` | 0.99999721 | 9.43e-4 |
| `prefix_l0_v` | 0.99998262 | 1.12e-3 |

The port multiplies through `PreparedRows`
(`Weight::quantize_and_matmul_with_scratch`), which **quantizes the activation to
Q8_0** before the matmul — the llama.cpp-style fast path. The oracle dequantizes
the weights and multiplies by **f32 activations**, so ~1e-3 relative error per
projection is expected and matches the measurement.

What changed is the conclusion: with the two layout bugs fixed, that same
Q8_0-activation path reaches **43.83 dB** against the oracle PNG, while the
f32-activation path reaches **84.06 dB**. So activation quantization costs
≈ 40 dB of PSNR on this model — visible in a diff, invisible to the eye. It is
not what broke the image, and the fast path stays the default because it is
≈ 27× faster.

### 4.7 The two "bit-identical" readings were stale binaries

`RMI_F32_ACTIVATIONS=1` and `RMI_DEQUANT_WEIGHTS=1` both reported results
*identical to the last bit* to the quantized path, which was impossible for
three different arithmetic configurations. Both were stale binaries; the
switches do work. The dequant path is still unusable as written (it
re-dequantises all 42 layers inside `run_layer`, i.e. per forward), so it stays
a diagnostic switch.

## 5. How to reproduce

### Remote (the original flow)

```bash
# 0. weights (hash-verified, single process — see the warning in download_quant.sh)
bash tools/oracle/sensenova_u1/download_quant.sh Q8_0

# 1. oracle reference (≈18 min on CPU)
bash tools/oracle/sensenova_u1/bootstrap_remote.sh
bash tools/oracle/sensenova_u1/run_reference.sh

# 2. Rust port with checkpoint tracing
RMI_SENSENOVA_TRACE=/root/trace \
  rust-model-inference --model <dir>/SenseNova-U1.6-8B-MoT-Q8_0.gguf \
  --prompt "A studio photograph of a red apple on a white table, soft daylight." \
  --width 512 --height 512 --steps 4 --cfg 4.0 --seed 42 --out rust.png

# 3. compare
python3 tools/oracle/sensenova_u1/compare_trace.py /root/trace <ref512>
python3 tools/oracle/sensenova_u1/compare_png.py rust.png oracle.png
```

### Local (the 2026-12-01 flow — the oracle runs on the same box)

```bash
# 1. oracle source + venv (torch cpu)
#    https://github.com/OpenSenseNova/SenseNova-U1 @ d2d9bd1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e <oracle-src> diffusers transformers gguf numpy pillow

# 2. oracle reference PNG (official CLI, Q8_0 gguf, f32 compute)
python <oracle-src>/examples/t2i/inference.py \
  --model_path <dir>/SenseNova-U1.6-8B-MoT-Q8_0.gguf --model_format gguf \
  --prompt "A studio photograph of a red apple on a white table, soft daylight." \
  --width 512 --height 512 --num_steps 4 --seed 42 \
  --device cpu --dtype float32 --attn_backend sdpa --output smoke.png

# 3. captured replay (dumps 52 tensors; --verify-png checks the PNG)
python tools/oracle/sensenova_u1/make_reference.py \
  --model_path <dir>/SenseNova-U1.6-8B-MoT-Q8_0.gguf --model_format gguf \
  --device cpu --dtype float32 --out_dir ref512 --verify-png smoke.png

# 4. Rust port
target/release-fast/rust-model-inference \
  --model <dir>/SenseNova-U1.6-8B-MoT-Q8_0.gguf \
  --prompt "A studio photograph of a red apple on a white table, soft daylight." \
  --width 512 --height 512 --steps 4 --cfg 4 --seed 42 --out rust.png

# 5. compare
python tools/oracle/sensenova_u1/compare_png.py rust.png smoke.png
```

Same-weight parity (F32 GGUF on both sides) additionally needs
`tools/converter/sensenova_u1/convert_sensenova_u1.py --quant f32`, then
`make_reference.py --model_path <f32.gguf> --model_format gguf` and
`RMI_F32_ACTIVATIONS=1` on the Rust side.

## 6. Notes / gotchas found along the way

- **Q8_0 is 20.7 GB, not ~9 GB**: only 589 of 1116 tensors are quantized; 527
  (embeddings, norms, convs, timestep MLPs) stay full precision. Budget ~21 GB
  RSS for weights alone.
- **`noise_scale` at 512² is 2.0**, not 4.0 — the formula divides by
  `merge_size²` (`sqrt(32·32 / 4 / 64) = 2`).
- **`_apply_time_schedule` hardcodes `time_schedule = "standard"`**, so the
  `dynamic` / `base_shift` / `max_shift` / `time_shift_type` values in
  `config.json` are dead code in this release.
- **The unconditional prompt has no system block**: `get_prompt()` emits nothing
  when `system_message == ''`, but the empty *user* message still emits
  `role + sep`.
- **Vision RoPE is interleaved** (`apply_rotary_emb_1d` pairs `(2i, 2i+1)`),
  while the LLM trunk is half-split (`rotate_half`). Same frequencies, different
  pairing; they diverge from position 1.
- **GGUF conv dims are the reversed torch shape but the payload is already
  torch-order** `[out][in][kh][kw]`; permuting the data scrambles the kernel.
- **A token owns a 32×32 pixel block, not a 16×16 one**: `PATCH_SIZE` (16) is
  the *vision* patch size, `TOKEN_SIDE` (32) is `PATCH_SIZE * MERGE_SIZE` and is
  what the latent layout uses. Mixing them up corrupts the latent silently.
- **Channel-major vs interleaved**: `unpatchify` output is `[3, H, W]`; anything
  that writes a PNG must interleave it. A pure index-for-index copy keeps the
  mean and the white fraction intact, which makes it very easy to miss.
- **Never run two `wget` downloads of the same GGUF at once**: `-c -O` on a
  shared path interleaves and produced a 22,692,593,723-byte file instead of
  20,695,981,472. `download_quant.sh` now enforces one process plus a sha256 gate.
- The Radeon Cloud Template was reclaimed **four times** during this work
  (`/root` is wiped; `/workspace` persists), which is why the reference run and
  the port run were eventually done on a fifth instance.
