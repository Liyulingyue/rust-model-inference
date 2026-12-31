# Kandinsky ImageSR 2.0 validation

The current contract pin is ModelScope `e71c10730bc3a65a65742e97d110ff517397544d`, GGUF `c00b2b5c9a3406f67d7eea096036506e3b69dbe4`, and reference source `83ef6c71adf153be4a8c7ef1bef62a26a72ccb18` (Kandinsky ImageSR 1.2.0). The sections below dated before 2026-12-24 record the earlier 1.1.1 pin; their retained traces remain historical evidence, while the current pin is revalidated here.

## v1.2.0 revalidation on Apple M4

On 2026-12-24, an Apple M4 with 16 GiB unified memory (macOS 27.2, arm64, MoltenVK) verified the three release hashes: transformer `ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af`, VAE `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3`, and Q8_0 GGUF `4e56a9da4e37f0114283d2a62bdcf240a7047a3e2252d9fd73568b8f4aff5ac7`. The reference used the 30,281-byte wheel `1f0de54f72a80e4f63c994a4f1709d17fbde1ac6d8e8711f9061a300fb6bfffc`, built from source `83ef6c71`, with PyTorch 2.10.0, Diffusers 0.43.0, transformers 5.24.1, and gguf 0.19.0. The official MPS reference ran without device-guard patching; only BF16 non-linear GGUF buffers were materialized before the official loader.

The 157 × 113 fixture was used at ×1 and ×2, and the 257 × 113 fixture at ×4. CLI and HTTP used `--threads 8`, creativity 4 (`t=0.15`), and the same input and weights. Timings include parity tracing; CLI timings include model load and PNG output, HTTP timings start after server startup. Auto recorded Vulkan plus CPU operators and 11,565 device submissions per ×1/×2 render (23,129 for ×4); strict Vulkan recorded 12,077.

| Transformer | Backend | CLI | HTTP | CLI/HTTP decoded RGB | PNG PSNR / max RGB | VAE encode relative RMSE | DiT prediction relative RMSE | Corrected latent relative RMSE | Wall time CLI / HTTP |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Released BF16 | Auto | Pass | Pass | Identical (`685ec26b…`) | 55.99361 dB / 6 | 0.0106367 | 0.0837896 | 0.0152034 | 248.90 / 245.25 s |
| Released BF16 | Strict Vulkan | Pass | Pass | Identical (`afd42e5d…`) | 55.99386 dB / 6 | 0.0106367 | 0.0837896 | 0.0152034 | 245.02 / 245.72 s |
| Released BF16 | CPU | Pass | Pass | Identical (`cce06042…`) | 54.93173 dB / 18 | 0.0142335 | 0.0709971 | 0.0175350 | 904.38 / 1230.20 s |
| Released Q8_0 | Auto | Pass | Pass | Identical (`ca01bffe…`) | 55.68031 dB / 11 | 0.0106367 | 0.0842701 | 0.0152440 | 1300.59 / 1380.51 s |
| Released Q8_0 | Strict Vulkan | Pass | Pass | Identical (`e7be900c…`) | 55.68008 dB / 11 | 0.0106367 | 0.0842701 | 0.0152440 | 1305.81 / 1074.88 s |

The exact tile check passed at 0. The corrected latent and final PNG passed their fixed gates. The diagnostic DiT-prediction gate (0.06) remained over tolerance. This is an input-sensitive intermediate: two official references using the same weights and source but PyTorch 2.10 versus 2.16 differ by 0.0266 at VAE encode and 0.0922 at DiT prediction, while their final PNGs differ by 54.38 dB PSNR. The native result is therefore closer to the pinned 2.10 reference at DiT prediction than the 2.16 reference is, and the task output remains above 55 dB. The gate is retained as a diagnostic failure rather than converted into a bitwise requirement.

One first Q8_0 strict Vulkan HTTP attempt returned HTTP 500 after 1169.39 s and 5,648 device submissions with `compute device failure: GPU fence wait failed (ERROR_DEVICE_LOST)`. Two isolated reruns completed at 1074.88 s and 1088.84 s (the latter under `caffeinate`), both with 12,077 submissions and decoded RGB SHA-256 `e7be900c…`, identical to the strict CLI. This remains an intermittent MoltenVK device-loss observation on this M4; the successful reruns do not erase the failed attempt.

The ×4 BF16 Auto path exercised two tiles on the 257 × 113 fixture. CLI and HTTP both produced 1028 × 452 RGB with identical decoded SHA-256 `e108285f…`, 23,129 device submissions, and 55.89337 dB overall / 55.89671 dB in the overlap (maximum RGB error 4). Both tile extractions were exact; corrected-latent relative RMSE was 0.03858 and 0.03489 (both within 0.04), while VAE encode was 0.02857 / 0.02885 and DiT prediction was 0.09260 / 0.07254. CLI and HTTP wall times were 464.88 s and 454.03 s.

The ×1 BF16 Auto path produced the 157 × 113 output through both entries with identical decoded SHA-256 `5fac1f87…`, 11,565 device submissions, and 54.89962 dB PSNR (maximum RGB error 4). Its exact tile check passed; VAE encode and corrected-latent relative RMSE were 0.02192 and 0.02281, while the DiT diagnostic was 0.06617. CLI and HTTP wall times were 242.10 s and 236.32 s.

On the rebuilt binary, HTTP boundary checks returned 400 for factor 3, 422 for an unknown option, 404 on `/v1/images/generate`, and 400 before decoding pixels for a 1025 × 1024 input at ×4 (`Kandinsky ImageSR HTTP requests are limited to 16 Mi output pixels`). A real render disconnected after 35 s; device submissions stopped at 5,889 and remained there for a 15 s stable window. A second valid request was accepted at 70 s total (35 s after disconnect), and `/health` remained 200. This exercises the cooperative cancellation path between VAE/DiT blocks and proves the single-generation slot is released only after the worker exits.

## v1.2.0 CPU and Vulkan optimization on Apple M4

On 2026-12-25, the same Apple M4 host re-ran the fixed 157 × 113 ×1 fixture with `release-fast`, 8 threads, creativity 4 (`t=0.15`), and the pinned PyTorch 2.10.0 MPS reference. The profiled runs set `RMI_KANDINSKY_PROFILE=1`; the reference measured 28.3686 s load and 123.9656 s inference. CLI wall time includes the lazy first-use weight read, transpose, and upload, while the stage total below excludes process startup and PNG encoding.

| Path | Stage total | CLI wall | Encode | DiT | Decode | Weight prepare | Previous baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 CPU | 230.21 s | 231.50 s | 25.62 s | 154.62 s | 49.95 s | n/a | 961.31 s |
| BF16 strict Vulkan | 168.31 s | 168.93 s | 21.89 s | 102.43 s | 43.78 s | 36.02 s | 242.10 s (×1 Auto) |
| Q8_0 strict Vulkan | 129.13 s | 129.72 s | 22.00 s | 65.04 s | 41.88 s | 16.33 s | 1300.59 s (×2 Auto) |

The profile-off confirmation reruns reproduced the same three output hashes in 232.64 s (CPU), 167.29 s (BF16 strict Vulkan), and 129.40 s (Q8_0 strict Vulkan). After rebasing onto upstream `main@f86d90fd` and applying the review fixes, the ×1 BF16 and Q8_0 strict Vulkan reruns reproduced the same decoded RGB SHA-256 values (`2f912a70…` and `7b3cf19b…`) and the same stage metrics: BF16 PSNR 54.8079165 dB, VAE encode `0.0219164`, DiT prediction `0.0659941`, corrected latent `0.0228040`; Q8_0 PSNR 54.704745 dB, VAE encode `0.0219164`, DiT prediction `0.0669079`, corrected latent `0.0228026`. Those reruns took 169.7 s and 145.1 s while the host was under load (load average ≈ 20–27), so the table keeps the quieter 2026-12-25 timings.

The CPU path now uses an AArch64 4×4 BF16 NEON microkernel and batches attention queries over shared key/value loads, with 4×4 score tiles and register-blocked value accumulation. The BF16 run produced SHA-256 `71c7f4bfc4bbac7c359dd07fcaa9a33c70f34fa0e70c357bfd83e58fe73e026d`, scoring 56.600838 dB against the previous CPU output and 54.386713 dB against the pinned reference (maximum RGB error 5). The trace against the pinned reference recorded an exact tile (`0`), VAE encode relative RMSE `0.00682985`, DiT prediction `0.06577072`, and corrected latent `0.00610621`. The pixel and corrected-latent gates passed; the diagnostic DiT gate remains above 0.06 for the reason recorded above.

The BF16 strict Vulkan path now uses 64-token ×64-column float matmul tiles, a compact 32-query attention kernel on devices limited to 32 KiB of shared memory, typed host transpose written directly into the mapped upload buffer, and specialized VAE im2col/scatter stages. Its decoded RGB SHA-256 is `2f912a709bb02d41f96edcfc7bd1d332be32b72b78266319734dfc9a747f68cd`, byte-identical to the pre-optimization output. It scored 54.807917 dB against the pinned reference (maximum RGB error 4) with exact tile extraction, VAE encode `0.0219164`, DiT prediction `0.0659941`, and corrected latent `0.0228040`. Excluding the 36.02 s lazy weight preparation, pure inference was 132.29 s versus 123.97 s (1.07×); including load it was 168.31 s versus 152.33 s (1.10×).

The released Q8_0 GGUF uses the shared 64-token × 128-column `q4_k_weight_only_tiled` kernel through `enable_tiled_q8_and_k` (the rebase dropped the separate Q8_0 tile; the shared kernel decodes Q8_0/Q5_K/Q6_K as well as Q4_K) while retaining F32 activations and dequantized F32 dots, so it remains a weight-only oracle path rather than introducing activation quantization. Its decoded RGB SHA-256 is `7b3cf19b9cdc6d93713b542a8a8c1f9e2b746357a62ae23aeeff181c2310516c`; it scored 56.034710 dB against the BF16 GPU output, 54.556413 dB against the pinned BF16 reference, and 54.704745 dB (maximum RGB error 4) against a fresh same-shape Q8_0 reference on PyTorch 2.10.0 MPS. Against that Q8 oracle the trace recorded an exact tile, VAE encode `0.0219164`, DiT prediction `0.0669079`, and corrected latent `0.0228026`; the pixel and corrected-latent gates passed while the diagnostic DiT gate remains above 0.06. The Q8 reference measured 8.9482 s load and 56.0157 s traced inference (7.49 s load and 49.04 s inference on the 2026-12-31 rerun). Native pure inference was 112.80 s (2.01×); including the lazy prepare path it was 129.13 s versus 64.96 s (1.99×). The remaining Q8 gap is primarily the F32 dequantized dot path plus the MPS tensor-core/fused-convolution advantage described in [performance.json](performance.json).

The compact attention kernel is selected only when full attention has `head_dim <= 128` and the device cannot fit the 48-query kernel; devices that can fit 48 queries retain it. The Q8 tiled regression poisons the output slot through the ordinary kernel before enabling the tile so omitted token rows cannot pass by reading stale results. Device tests compared the compact kernel with CPU attention (`max_abs = 1.56e-7`) and the tiled Q8 path with the ordinary kernel. CPU attention, NEON tile coverage, grouped projections, VAE im2col, and VAE GroupNorm paths have direct regression tests. The lossy FMA/reduction changes are not claimed bit-exact; the BF16 strict Vulkan output is the bit-exact regression anchor.

### Shared operator impact

The performance work changes shared operators, so the callers and their controls are recorded here:

* `src/ops/kernel/bf16/neon.rs` — the 4×4 BF16 NEON microkernel is used by the Kandinsky prepared BF16 path and by LongCat-Image's DiT direct calls. It changes token reuse and register layout only; every output element keeps the old vector accumulation order. `neon_batched_4x4_covers_tiles_and_row_ranges_bitwise` compares every tile and unaligned row range with the row kernel bit for bit.
* `shaders/glsl/float_matmul_tiled.glsl` — the 64-token × 64-column tile is included by `float_matmul_tiled.comp` (F32/BF16 projections of z-image, tessera, ERNIE-Image and any other model with more than 32 token rows) and by `f16_weight_only_tiled.comp` (F16 weight-only projections). Staging and barriers changed; the reduction axis did not. `f16_tiled_projections_preserve_activation_and_reduction_contracts` compares the tiled and old kernels on a device (2e-5 for the weight-only contract, bitwise for the prepared path), and `batched_linear_device_rows_match_and_reuse_weights` covers the tiled float path. The tile needs exactly 16 KiB of shared memory (Vulkan's guaranteed minimum), so `FLOAT_MATMUL_TILED` and `F16_WEIGHT_ONLY_TILED` are both listed in `operator_workgroup_bytes`; a device reporting less gets the placeholder and the recorders skip the tile (`UnsupportedShape` for float, the ordinary weight-only projection for F16).
* `src/vulkan/weight_transpose.rs` — every Vulkan BF16/F32 weight upload uses the typed transpose; output layout and 8-byte packing are unchanged, pinned by `transposes_the_expected_layout`, `pooled_transpose_matches_the_serial_one` and `transposes_across_tile_and_column_block_boundaries`.
* `src/vulkan/ops.rs` `tiled_weight_only_dispatch` — Q4_K (Wan2.1, Motubrain, ERNIE-Image Q4_K_M, …) keeps its `tiled_q4_k_enabled` opt-in and grid. The rebased ImageSR Q8_0 path reuses the same `q4_k_weight_only_tiled` kernel via `enable_tiled_q8_and_k` instead of adding a second Q8_0 tile. `q8_matmul_lane_row` only handles single-token Q8_0 matvecs, while the tiled weight-only kernel requires at least 64 tokens, so the two never select the same dispatch.
* `src/ops/nn.rs` `group_norm_ncthw_parallel` — the shared GroupNorm now owns the chunked + optional BF16-rounding variant; `group_norm_ncthw` is unchanged for WEVISONE-VL, Qwen-Drive and Mage-Flow. ImageSR's test compares the parallel result with `group_norm_ncthw`.

As a real-weight control outside ImageSR, the same Apple M4 built commit `ce291976` (the feature commit before the performance changes) and the rebased final source, then ran Wan2.1-T2V-1.3B (96×64, 9 frames, 4 steps, seed 42, CLI, Auto) on the same GGUFs. The Q4_K run recorded 1,440 `q4_k_weight_only_tiled` dispatches and produced MP4 SHA-256 `bbbfbb2317b4b1de6f829f932b1a6223cd1c862982e5e4aea7b1715b204006e4` on both builds; the BF16 run (which exercises the 64×64 float tile and typed transpose) produced MP4 SHA-256 `c8b947cf5b6b299f0ea94a0918a8f1ccf008d7d33ee32efc480f23dcbd539015` on both builds. (The 2026-12-17 `q4_k_tiled.json` hash no longer matches because upstream shared Q4_K CPU kernels changed between `054428ea` and `5359c379`; the pre-performance build on the current base already gives the new hash.)

The final source passed `cargo fmt --all -- --check`, `cargo check --locked --all-targets --features vulkan,parity-trace`, the release build of both binaries, the shader manifest check, and the targeted ImageSR/attention/kernel/Vulkan tests. The changed shaders are `shaders/glsl/float_matmul_tiled.glsl` (included by `float_matmul_tiled.comp` and `f16_weight_only_tiled.comp`) and the new `attention_online_compact.comp`; their checked-in SPIR-V was rebuilt with the repository toolchain, `spirv-val`-checked, body-compared with the local glslang, and registered in `shaders/manifest.sha256` (`shasum -a 256 -c` passes). The repository-wide `vulkan-shaders.sh check` still stops on the existing local-glslang module-body mismatch. The default full library suite reported 2722 passed, 4 failed, and 229 ignored; the four failures (`ops::math::exp_exact`, `ops::math::tanh_exact`, `ops::matmul::neon_tests::the_two_f32_ggml_dots_are_different_orders`, `ops::rope::tests::mrope_matches_ggml_sincos_bits`) also fail on unmodified `upstream/main@f86d90fd` and are unrelated to ImageSR. With `vulkan,parity-trace` enabled, ImageSR passed 21 with 1 ignored, `ops::nn` 34 with 1 ignored, BF16 kernels 17, F32 kernels 21 with 3 ignored, and the five device tests (`batched_linear_device_review_tiled_weight_only_q4_k`, `compact_attention_matches_cpu_attention`, `batched_linear_device_rows_match_and_reuse_weights`, `f16_tiled_projections_preserve_activation_and_reduction_contracts`, `batched_linear_device_f16_tiled_preserves_storage_layouts`) passed, along with `operator_indices_match_shader_modules`, `the_gated_operators_shared_memory_matches_their_shaders`, `q4_k_weight_only_tile_matches_host_and_fits_baseline_shared_memory` and `ordered_trace_distinguishes_tiled_weight_only_from_the_logical_operator`.

The v1.2 decoder runs GroupNorm under BF16 autocast and keeps its F32 output before the next convolution on CUDA, ROCm, and MPS. Native code now preserves that boundary; the encoder continues to match MPS BF16 GroupNorm's F32-moment/BF16-output path. A unit test pins both cast points.

Validation host on 2026-11-30 was Linux x86_64 with AMD EPYC 9334 and AMD Radeon Graphics (RADV NAVI31, Mesa 25.2.8). The fixed PyTorch reference ran on the same GPU with ROCm 7.2.4. Model weights and trace blobs were stored on the validation host. See [weights and reproduction](README.md).

## Calibration and review fixes

The first ×2 BF16 run matched bicubic tile preprocessing to `1.79e-7` max abs. VAE encoder stage 0 relative RMSE was `0.00602` on CPU and Vulkan. The error grew to `0.06437` CPU and `0.06590` Vulkan at the encoded latent. The first Vulkan output scored `52.78 dB` PSNR while the three internal stage gates failed.

The oracle's first Conv2d was identical to a BF16 convolution followed by the bias add. Fusing the bias before the BF16 conversion gave a relative RMSE of `0.00318` at that operation. The VAE convolution epilogue now stores the intermediate in BF16 before adding bias, matching the CUDA and ROCm execution order. The projection test covers this rounding boundary. The acceptance gates stay fixed.

Matching the convolution epilogue reduced the Vulkan encoder error to `0.04125`. A probe on the same GroupNorm inputs found `0.00285–0.00304` relative RMSE when the statistics stayed in F32. The BF16 encoder stores the group mean and inverse standard deviation in BF16 before applying the affine transform. A dtype hook confirmed that decoder GroupNorm and SiLU produce F32 under autocast and the decoder convolutions produce BF16. The reviewed implementation preserves these cast points.

After both fixes, the Vulkan ×2 encoder stage 0 relative RMSE was `0.00305125` and the encoded latent was `0.01689068`, passing the `0.025` gate. CPU stage 0 relative RMSE was `0.00061183`. These are full-array comparisons against the released BF16 oracle. The target closed SSH before key exchange while the reviewed jobs were running, so their final stage results could not yet be retrieved.

The pre-GroupNorm-fix Q8_0 Auto HTTP smoke returned a 314 × 226 PNG at `53.55 dB` against the same-weight reference. It also returned 400 for an unsupported factor and a file URI, 422 for an unknown option, and 404 on the text-to-image route. These results establish the transport and output shape for that build.

The release Q8_0 oracle itself differed from the BF16 oracle by `55.96 dB` PSNR with max absolute error 4 at ×2. This measures the effect of changing weight storage. The implementation comparison uses the release Q8_0 oracle.

## Artifact contract

The BF16 transformer has 707 tensors (654 BF16, 53 F32). The released GGUF declares `general.architecture=kandinsky-imagesr` with 300 Q8_0, 354 F16 and 53 F32 tensors. Example dimensions in GGUF order are `[64, 2560]` for `visual_embeddings.in_layer.weight`, `[2560, 10240]` for each FFN up projection and `[15360, 26]` for each visual modulation table. The separate FLUX.1 VAE has 244 BF16 tensors. There is no tokenizer or JEV path, since this pipeline consumes an image and returns an image.

## Linux coverage

CPU, Auto, and strict Vulkan are implemented for the format rows below. All rows use BF16 activation boundaries and F32 accumulation. The released Q8_0 ×2 Auto run confirmed identical RGB output through the CLI and HTTP on the same host. The final PNG passed the pixel gate and the DiT prediction exceeded its relative RMSE gate on both entry points.

| Transformer | CPU CLI / HTTP | Auto CLI / HTTP | Vulkan CLI / HTTP |
| --- | --- | --- | --- |
| Released BF16 safetensors | CLI PNG gate passed, VAE encode and DiT gates failed / Pending | Pending / Pending | Identical RGB across both entries, PNG gates passed, DiT gates failed |
| Released Q8_0 GGUF | Pending / Pending | Identical RGB across both entries, PNG gates passed, DiT gates failed | Identical RGB across both entries, PNG gates passed, DiT gates failed |
| Converted F32 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted F16 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted BF16 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted Q8_0 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted Q4_0 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted Q4_1 GGUF | Pending / Startup passed, render pending | Pending / Pending | Pending / Pending |
| Converted Q4_K GGUF | Pending / Pending | Pending / Pending | Pending / Pending |
| Converted Q5_K GGUF | Pending / Pending | Pending / Pending | Pending / Pending |
| Converted Q6_K GGUF | Pending / Pending | Pending / Pending | Pending / Pending |

The first host completed F32, F16, BF16, Q8_0, Q4_0 and Q4_1 exports. The nine-format unit fixture covers the format selection and preserves the unquantized modulation payload. The [performance log](performance.json) contains same-host reference and calibration timings.

Diffusers 0.41.0 presented the converter's BF16 bias as a packed parameter, which the official ImageSR loader rejected. The reference script now materializes BF16 tensors while reading the GGUF. A synthetic checkpoint verified native BF16 bias, projection and modulation tensors, the F32 time table, and retention of the Q8_0 projection bytes through the pinned loader.

## References on the replacement host

On 2026-11-30 a replacement Ubuntu 24.04.4 host with AMD EPYC 9334 and Radeon Graphics downloaded and verified all three weight SHA-256 hashes directly from ModelScope. The official reference ran on ROCm 7.2.4 with Diffusers 0.41.0. The replacement wheel was built from the same pinned source commit. Its SHA-256 was `aec91a4207ca9abb399e8f45bac5f7e6406a27949c9244e3fbf2abcc0dd4b6b6`.

The BF16 reference returned 157 × 113 at ×1, 314 × 226 at ×2 and 1028 × 452 at ×4. The ×4 fixture crosses a tile seam. The ×2 reference comparisons below measure the effect of weight storage. Native comparisons use each row's own reference PNG and checkpoints.

| Reference transformer | ×2 PSNR versus released BF16 | Pixel max abs |
| --- | ---: | ---: |
| Released Q8_0 | 55.96 dB | 4 |
| Converted F32 | Identical RGB | 0 |
| Converted F16 | 57.06 dB | 2 |
| Converted BF16 | Identical RGB | 0 |
| Converted Q8_0 | 55.90 dB | 3 |
| Converted Q4_0 | 44.17 dB | 22 |
| Converted Q4_1 | 46.38 dB | 21 |

Weight files, reference checkpoints and results are under `/workspace/rmi-kandinsky-imagesr` on the replacement host. The converted weight files are under `/root/rmi-kandinsky-imagesr-derived`.

The replacement host completed the six exports above and Q6_K. Q4_K and Q5_K were still exporting at the last observation. The Linux `release-fast` build of `ce7aa6a18b3f0b276fe17b8f7efed556faf5793d` reached compilation of the main crate. SSH closed before key exchange again, so the final build and queued native CLI and HTTP results are pending readback.

## Native runs on the third host

On 2026-11-30 the third Linux host verified the three release files and ran the cross-built `release-fast` CLI from `edc1cf4ea14c7f6e2747456e17448c22563b1853` against the same-weight ROCm reference. The archived binaries' SHA-256 hashes were checked after the upload. The CLI also rejected factor 3 at argument validation.

The released BF16 ×2 strict Vulkan CLI produced a 314 × 226 image at 54.67 dB PSNR with pixel max absolute error 6. It passed the VAE encode gate with relative RMSE 0.01689068 and the corrected-latent gate with 0.01805455. The DiT prediction relative RMSE was 0.06252397 against a 0.06 gate. The CPU VAE encode relative RMSE was 0.02573452 against a 0.025 gate.

Feeding the native Vulkan encoded latent to the official DiT reduced the relative RMSE against the native prediction to 0.02135651. The official DiT's own prediction changed by 0.06285203 from the different encoded latent. For CPU, the native continuation and official encoder continuation had the same stage-0 input and differed by 0.01098025 at the encoded latent. The difference from replacing just the stage-0 input in the official continuation was 0.02223014 at the latent. These controlled comparisons localize the largest propagated errors to the VAE encoder. The full-pipeline comparisons retain the original input and gates.

The third host's SSH endpoint closed before key exchange during the HTTP comparison and the next encoder probe. The CPU end-to-end output, HTTP result, and further precision rows are pending readback.

## First encoder block and bicubic accumulation

The fourth Linux host verified all three release weight hashes. Its official VAE produced relative RMSE 0.00243888 at the encoded latent when fed the native bicubic tile. With that same tile, the native first encoder block had relative RMSE 0.00061109 on CPU and 0.00305118 on strict Vulkan. On identical BF16 activations, the first three GroupNorm probes reproduced the reference output. The fourth had one differently rounded group mean and relative RMSE 0.00019210.

Using fused multiply-add for both bicubic passes reduced the reference-encoder input perturbation at ×2 from relative RMSE 1.64157e-6 to 2.03899e-7. The official encoder's latent error caused by substituting that tile decreased from 0.00243887 to 0.00146219. At ×4, the first tile's input error decreased from 9.88647e-6 to 7.96446e-6. Rust now uses one rounding per interpolation tap. A three-crop regression measured RMSE 0.00056390 before the change and passes a 0.00035 tolerance after it.

With the earlier build, the released Q8_0 ×2 Auto CLI used Vulkan and CPU operators and produced a 314 × 226 image at 54.44 dB PSNR. VAE encode and corrected latent passed at relative RMSE 0.01689068 and 0.01809243. DiT prediction relative RMSE was 0.06312880 against 0.06. The SSH port began refusing connections during the HTTP comparison. That comparison and the new Rust build's end-to-end parity are pending.

## Native encoder rerun with fused bicubic

On 2026-12-01 China Standard Time, a fresh Ubuntu 24.04.4 x86_64 host downloaded and verified all three release weights directly from ModelScope. Both Linux binaries from `0cbee385aff9332ec9286b00e565adb0a4950efc` passed SHA-256 verification after transfer. The pinned ROCm reference produced the 314 × 226 BF16 ×2 image and checkpoints.

| BF16 ×2 checkpoint | CPU CLI | Strict Vulkan CLI | Gate |
| --- | ---: | ---: | ---: |
| Bicubic tile max absolute error | 1.78814e-7 | 1.78814e-7 | 2e-6 |
| VAE stage 0 relative RMSE | 0.00061120 | 0.00305118 | Diagnostic |
| VAE encoded latent relative RMSE | 0.02567075 (failed) | 0.01706157 (passed) | 0.025 |

The strict run recorded Vulkan dispatches. With Vulkan discovery disabled, the strict CLI and server exited with codes 1 and 2 and reported that a usable Vulkan device was required. The CLI rejected factor 3 before model loading.

The host completed and hashed F32, F16, BF16, Q8_0, Q4_0 and Q4_1 transformer exports. Both native BF16 ×2 runs reached DiT before SSH closed. Their final PNGs and HTTP results, the same-input encoder diagnostics, and the remaining format matrix are pending readback.

## Released Q8_0 HTTP with fused bicubic

On 2026-12-01, another Ubuntu 24.04.4 x86_64 host verified all three release weights and ran the pinned BF16 and Q8_0 references on the Radeon GPU. Both produced 314 × 226 PNGs. The same-host Q8_0 versus BF16 reference comparison measured 55.96292 dB PSNR and maximum pixel error 4. The VAE encoded latents agreed with relative RMSE 0. The Q8_0 DiT prediction and corrected latent differed from BF16 by relative RMSE 0.02750150 and 0.00290104, respectively. The native Q8_0 comparison uses the Q8_0 reference.

The fused bicubic server returned `ok` on health. It returned 400 for factor 3, 422 for an unknown option, 404 for the text-to-image route, and 429 for a second request while the valid request was rendering. The valid Auto request dispatched Vulkan work. Against the Q8_0 reference, its bicubic tile had maximum absolute error 1.78814e-7 and its encoded latent had relative RMSE 0.01706157 against 0.025.

The reference PNG and mandatory checkpoints for each released precision were archived with checksums for reuse across validation hosts. The last native HTTP snapshot on that host recorded 40 attention calls and a DiT block 24 checkpoint before SSH began refusing connections. The merged build completed the HTTP comparison on a later host.

## Merged build with released Q8_0 on the Radeon host

On 2026-12-01, the Linux x86_64 Radeon host verified all three ModelScope weight hashes and both `release-fast` binaries from `95398312952aeee27f6aea13c08184df8031b9b8`. The official ×2 reference PNG and required checkpoints were restored from the verified Q8_0 archive. The 157 × 113 fixture produced a 314 × 226 PNG through `POST /v1/images/upscale` with `--threads 8 --compute auto`. The request took 403.19 s with tracing and recorded 11,936 Vulkan submissions. The logs show Vulkan and CPU operators.

| Q8_0 ×2 HTTP comparison | Observed | Gate | Result |
| --- | ---: | ---: | --- |
| Tile maximum absolute error | 1.78814e-7 | ≤ 2e-6 | Pass |
| VAE encoded latent relative RMSE | 0.01706157 | ≤ 0.025 | Pass |
| DiT prediction relative RMSE | 0.06254117 | ≤ 0.06 | Fail |
| Corrected latent relative RMSE | 0.01829585 | ≤ 0.04 | Pass |
| Final PNG PSNR | 54.63633 dB | ≥ 32 dB | Pass |

The maximum absolute pixel error was 8 on the 8-bit RGB output. The health check passed. The server returned 400 for an unsupported factor and a file URI, 422 for an unknown option, and 404 on the text-to-image route. The matching CLI run reached DiT before the SSH connection closed. CLI and HTTP RGB equality and the queued precision and backend runs are pending readback.

## Released Q8_0 CLI and HTTP on the same host

On 2026-12-02, a Linux x86_64 host with an AMD EPYC 9334 and Radeon Graphics verified the three published weight hashes and both binaries built from `97fe230b00843aa847636e8d372ace2dc207612b`. It generated new official BF16 and Q8_0 ×2 references with PyTorch `2.10.0+rocm7.2.4.git3d3aa833` and Diffusers 0.41.0. The official Q8_0 path used the native Diffusers GGUF decoder.

With the released Q8_0 GGUF, `--threads 8 --compute auto` and a 157 × 113 input, both Rust entry points produced identical 314 × 226 RGB pixels. The decoded RGB SHA-256 was `9f4123f081a8fceb5c71dade38e6deb3e5bc0503f5eb6a32de3babeaa66d4b6d`. Each run recorded 11,936 Vulkan submissions and used CPU and Vulkan operators. The server passed the health check. It returned 400 for an unsupported factor and a file URI, 422 for an unknown option, and 404 on the text-to-image route.

Both entry points reproduced the four stage measurements in the preceding table against the fresh same-weight reference. The final PNG passed at 54.63633 dB. The verifier returned exit status 1 on both entry points because the DiT prediction relative RMSE was 0.06254117 against the 0.06 gate.

Feeding the official Q8_0 DiT the Rust VAE latent reduced the prediction relative RMSE to 0.02256251 against the Rust DiT. Changing only the latent in the official Q8_0 pipeline moved its own DiT prediction by relative RMSE 0.06252566.

On the exact official input tile and with the same released VAE, the official PyTorch CPU encoder differed from the official ROCm encoder by relative RMSE 0.06540107. Rust CPU differed from the official ROCm encoder by 0.02567075 on the pipeline input.

The BF16 ×2 strict Vulkan CLI and HTTP runs on the same host produced identical RGB pixels with SHA-256 `5344768307faa4bd6dc56da9ceeaf942c310480ec25d00f9ccc34be1dbbb300d`. Both scored 54.74684 dB with a maximum pixel error of 7 and recorded 12,449 Vulkan submissions per render. They passed VAE encode and corrected latent at relative RMSE 0.01706157 and 0.01828621. DiT measured 0.06259452 against the 0.06 gate. With Vulkan discovery disabled, both CLI and server rejected startup in strict mode.

On the same reference tile, replacing the official ROCm encoder's 22 GroupNorm calls with two-pass F64 accumulation and the same BF16 statistics boundaries moved the stage 0 output by relative RMSE 0.00074865 and the final encoded latent by 0.01398980. Two-pass F32 produced the same measured displacement. Using PyTorch's F32 Welford reduction or the statistics returned by the official GroupNorm kernel reduced the final displacement to 0.00045131 in the same probe. Convolutions, activations and attention stayed on the official path.

The BF16 ×2 CPU CLI completed in 4,415.8 s. The 314 × 226 PNG measured 55.08287 dB against the same-host ROCm reference with a maximum pixel error of 7. The VAE encode and DiT prediction gates failed at relative RMSE 0.02567075 and 0.06465058. The corrected latent passed at 0.02808005. Compared directly to the strict Vulkan CLI PNG, the CPU PNG measured 54.35778 dB with a maximum pixel error of 8. The HTTP probe allows four hours for a valid CPU render. Its rejection checks still use a short timeout.

After merging upstream at `19193c173`, the Linux CLI built from `75084bfb` reran the released Q8_0 ×2 Auto case in 705.7 s. It reproduced the RGB digest and all four checkpoint measurements from `97fe230b0`.

The released Q8_0 ×2 strict Vulkan CLI and HTTP renders from `97fe230b0` produced identical RGB with SHA-256 `f0c331e0e6e4a4f9dfeebedcf2e718c5f997e838aa62822c54a61be27df5fd3a`. Each recorded 12,449 Vulkan submissions. The PNGs scored 54.63615 dB with a maximum pixel error of 8. The four stage measurements agreed with the Q8_0 Auto case, including the 0.06254117 DiT result against the 0.06 gate.

On 2026-12-02, the Linux server built from `75084bfb` opened the real F32, F16, BF16, Q8_0, Q4_0 and Q4_1 converter exports with the released VAE and `--compute cpu`. For each file, `/health` returned `ok` and `POST /v1/images/upscale` returned 400 for factor 3. These startup checks validate that the server accepts the converted checkpoint and exposes the right route. The full renders for those format rows are pending.

## macOS on Apple M3 Max

On 2026-12-05 the Mac downloaded and verified all three published ModelScope weight files. PyTorch 2.10.0 and Diffusers 0.41.0 produced the local MPS references. The reference wrapper uses BF16 autocast on MPS for the baked DiT, whose released implementation guards for CUDA. The VAE uses the package's native MPS execution.

With the same BF16 VAE input tile, the MPS and ROCm reference latents differed by relative RMSE 0.06432851. On macOS, a probe of the first VAE convolution measured relative RMSE 0.00244281 when the accumulator was rounded before adding bias. Adding bias before the BF16 cast measured 0 on MPS and 3.35e-9 on CPU. Keeping GroupNorm moments in F32 moved the MPS encoder latent by 0.00678143 relative RMSE, compared with 0.05285374 after storing its moments in BF16. The macOS adapter now adds the convolution bias before casting and materializes the BF16 GroupNorm result from F32 statistics.

The 157 × 113 ×2 fixture produced a 314 × 226 PNG. The Rust CLI used strict Vulkan through MoltenVK on the same Mac as the PyTorch MPS reference.

| BF16 ×2 checkpoint | Original CLI `3ddd393e` | Corrected CLI `e9051fb8` | Gate |
| --- | ---: | ---: | ---: |
| Tile maximum absolute error | 0 | 0 | ≤ 2e-6 |
| VAE encoded latent relative RMSE | 0.06475806 | 0.01396116 | ≤ 0.025 |
| DiT prediction relative RMSE | 0.10115160 | 0.05310116 | ≤ 0.06 |
| Corrected latent relative RMSE | 0.06928343 | 0.01599957 | ≤ 0.04 |
| Final PNG PSNR | 52.91661 dB | 55.53439 dB | ≥ 32 dB |

The corrected CLI and HTTP returned identical RGB pixels with SHA-256 `f026a3bbc6833166ee3ce12edc2b9391ec9dcb8cee4714455c79a22762a83ab7`. Each recorded 12,077 Vulkan submissions and passed all four stage checks and the PNG gate. The maximum RGB pixel error against the MPS reference was 10. The HTTP probe passed health and request validation.

The released BF16 ×1 fixture produced 157 × 113 output. Both strict Vulkan entry points recorded 12,077 device submissions and passed all gates. The decoded RGB matched across the two entry points with SHA-256 `d3af3b8de052ab9f47d4f9ca5236df40b9ff406e4a3f954f0edfea94f5513d4a`. The ×4 reference used a 257 × 113 input and produced a 1028 × 452 output with two overlapping tiles.

| Weights | Scale | Requested backend | CLI / HTTP gates | Tile max abs | VAE encode relative RMSE | DiT relative RMSE | Corrected latent relative RMSE | PNG PSNR |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Released BF16 | 1 | CPU | Fail / Fail | 0 | 0.02282799 | 0.06059243 | 0.02318236 | 53.51518 dB |
| Released BF16 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Released BF16 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Released Q8_0 | 1 | CPU | Pass / Pass | 0 | 0.02282799 | 0.05814144 | 0.02312902 | 53.67395 dB |
| Released Q8_0 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04251780 | 0.00517613 | 54.28792 dB |
| Released Q8_0 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04251780 | 0.00517613 | 54.28792 dB |
| Converted F32 | 1 | CPU | Pass / Pass | 0 | 0.02282799 | 0.05939256 | 0.02317449 | 53.71065 dB |
| Converted F32 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Converted F32 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Converted F16 | 1 | CPU | Fail / Fail | 0 | 0.02282799 | 0.06003147 | 0.02318670 | 53.61701 dB |
| Converted F16 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04279151 | 0.00516440 | 54.58878 dB |
| Converted F16 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04279151 | 0.00516440 | 54.58914 dB |
| Converted BF16 | 1 | CPU | Fail / Fail | 0 | 0.02282799 | 0.06059243 | 0.02318236 | 53.51518 dB |
| Converted BF16 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Converted BF16 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04277196 | 0.00516858 | 54.50123 dB |
| Converted Q8_0 | 1 | CPU | Pass / Pass | 0 | 0.02282799 | 0.05830920 | 0.02314894 | 53.69388 dB |
| Converted Q8_0 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04280233 | 0.00515650 | 54.48463 dB |
| Converted Q8_0 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04280233 | 0.00515650 | 54.48463 dB |
| Converted Q4_0 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04180979 | 0.00517621 | 54.48358 dB |
| Converted Q4_0 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04180979 | 0.00517621 | 54.48358 dB |
| Converted Q4_1 | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.03976413 | 0.00516959 | 54.50689 dB |
| Converted Q4_1 | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.03976413 | 0.00516959 | 54.50689 dB |
| Converted Q4_K | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04189755 | 0.00520232 | 54.37398 dB |
| Converted Q4_K | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04189755 | 0.00520232 | 54.37398 dB |
| Converted Q5_K | 1 | Auto | Pass / Pass | 0 | 0.00479139 | 0.04465157 | 0.00523706 | 54.22572 dB |
| Converted Q5_K | 1 | Vulkan | Pass / Pass | 0 | 0.00479139 | 0.04465157 | 0.00523706 | 54.22572 dB |
| Released BF16 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Released BF16 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Released BF16 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04861877 | 0.01729868 | 54.85756 dB |
| Released Q8_0 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05285286 | 0.01598759 | 55.41433 dB |
| Released Q8_0 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05285286 | 0.01598759 | 55.41411 dB |
| Released Q8_0 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04848090 | 0.01729735 | 54.60895 dB |
| Converted Q4_K | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05221532 | 0.01589115 | 55.58676 dB |
| Converted Q4_K | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05221532 | 0.01589115 | 55.58676 dB |
| Converted Q4_K | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04682746 | 0.01715378 | 54.31139 dB |
| Converted Q5_K | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05319853 | 0.01603013 | 55.60132 dB |
| Converted Q5_K | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05319853 | 0.01603013 | 55.60144 dB |
| Converted Q5_K | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04851153 | 0.01732860 | 54.75115 dB |
| Converted Q6_K | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05300033 | 0.01597082 | 55.52128 dB |
| Converted Q6_K | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05300033 | 0.01597082 | 55.52106 dB |
| Converted Q6_K | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04859573 | 0.01728181 | 54.66700 dB |
| Converted F16 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05295203 | 0.01599609 | 55.47234 dB |
| Converted F16 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05295203 | 0.01599609 | 55.47223 dB |
| Converted F16 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04855215 | 0.01728936 | 54.77642 dB |
| Converted BF16 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Converted BF16 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Converted BF16 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04861877 | 0.01729868 | 54.85756 dB |
| Converted Q8_0 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05334234 | 0.01601154 | 55.41892 dB |
| Converted Q8_0 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05334234 | 0.01601154 | 55.41881 dB |
| Converted Q8_0 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04857435 | 0.01730103 | 54.75368 dB |
| Converted Q4_0 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05130935 | 0.01605090 | 55.65117 dB |
| Converted Q4_0 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05130935 | 0.01605090 | 55.65106 dB |
| Converted Q4_0 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.05523837 | 0.01777050 | 55.28700 dB |
| Converted Q4_1 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05153989 | 0.01613202 | 55.61902 dB |
| Converted Q4_1 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05153989 | 0.01613202 | 55.61902 dB |
| Converted Q4_1 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04676499 | 0.01746838 | 54.49964 dB |
| Converted F32 | 2 | Vulkan | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Converted F32 | 2 | Auto | Pass / Pass | 0 | 0.01396116 | 0.05310116 | 0.01599957 | 55.53439 dB |
| Converted F32 | 2 | CPU | Pass / Pass | 0 | 0.01587297 | 0.04864045 | 0.01729747 | 54.76166 dB |
| Released BF16 | 4 | CPU | Fail / Fail | 0 | 0.03419765 | 0.08057599 | 0.04115970 | 55.73324 dB |
| Released BF16 | 4 | Auto | Fail / Fail | 0 | 0.03030858 | 0.09384789 | 0.03899509 | 55.79202 dB |
| Released BF16 | 4 | Vulkan | Fail / Fail | 0 | 0.03030858 | 0.09384789 | 0.03899509 | 55.79192 dB |
| Released Q8_0 | 4 | CPU | Fail / Fail | 0 | 0.03419765 | 0.08071126 | 0.04119397 | 55.69856 dB |
| Released Q8_0 | 4 | Auto | Fail / Fail | 0 | 0.03030858 | 0.09229759 | 0.03879361 | 55.69410 dB |
| Released Q8_0 | 4 | Vulkan | Fail / Fail | 0 | 0.03030858 | 0.09229759 | 0.03879361 | 55.69406 dB |

With CPU execution, the precision fix reduced BF16 ×2 encoded latent relative RMSE from 0.06204744 to 0.01587297. Both corrected CPU entry points produced 314 × 226 RGB with SHA-256 `ee797b18737c40c43e82599c71b06f3a573e3bbd88dcc369b1a292c47fbc8864` and passed every gate. The HTTP RGB digest matched the value captured before the CLI scratch output was removed. The strict Vulkan render wrote about 146 GB of data to device buffers and read 35 GB back. VAE convolution packs its patches on the host and transfers them for each projection. The last table column compares each row with its own MPS reference.

The released Q8_0 Auto CLI and HTTP each recorded 11,565 Vulkan submissions and used CPU and Vulkan operators. The decoded 314 × 226 RGB output matched across both entry points with SHA-256 `f49a85a920735c1a040b83c10d524828b7440e9c0977df5f43edfad3aca7030b`. The HTTP probe confirmed health and returned 400 for scale 3 and a file URI, 422 for an unknown option, and 404 on the text-to-image route.

The released Q8_0 strict Vulkan CLI and HTTP each recorded 12,077 Vulkan submissions and passed every gate. Their 314 × 226 decoded RGB shared SHA-256 `53f4bdb4070c7db8320ee68df38d111357414b445fb502bc872d3c6905fa99c9`. Both CPU entry points also passed every gate with matching decoded RGB SHA-256 `0fd8c8bd7dfa19e639279db9f25429bdb9d91d8501a996d15b3c5c76e37805f5`.

The released BF16 ×2 Auto pair passed every gate and used both CPU and Vulkan operators, with 11,565 device submissions each. Both entry points produced RGB with SHA-256 `6e80788584387b46c4affc66b35fc3044b69b4bd2b393645c0f9b2625aabf3fd`. During the valid HTTP render, a second valid request received 429.

The BF16 ×4 strict Vulkan CLI and HTTP returned matching 1028 × 452 RGB with SHA-256 `c25b68a9488404a16e5ad8422654564a54e84dc0d7ff2df428ae001af2322896`. Each recorded 24,153 device submissions. The overlapping pixels scored 55.79548 dB. The table reports the largest error observed across the two tiles. The second tile also exceeded the VAE and DiT gates at relative RMSE 0.02912013 and 0.07136221.

The BF16 ×4 Auto pair reproduced the strict Vulkan stage errors on both tiles and recorded 23,129 Vulkan submissions per render. Its matching 1028 × 452 RGB had SHA-256 `3fab40cb3c19a2bc5b5bbcaa996da7a9448ccb1f797d1eb2845d19b1608923a9`. Overlap PSNR was 55.79559 dB. The BF16 ×1 Auto pair passed all gates, reproduced the strict Vulkan RGB digest and recorded 11,565 device submissions per render.

The released Q8_0 ×4 strict Vulkan pair rendered in 1,320.278 and 1,346.110 seconds for CLI and HTTP, with 24,153 device submissions each. Their 1028 × 452 decoded RGB matched with SHA-256 `0dc70f56dde7622d9b5aac2ada8e98abd5171905487749620a742ac88be0480c`. The full PNG and its overlap passed the pixel gates. The overlap scored 55.70215 dB. Both tiles passed the extraction and corrected latent gates and exceeded the VAE encode and DiT gates.

The released Q8_0 ×4 Auto pair reproduced the strict Vulkan stage metrics on both tiles and recorded 23,129 Vulkan submissions per render. Its matching 1028 × 452 decoded RGB had SHA-256 `47ef4e5c18c454856eb78de659bf3794fe4f4cd83ba6603957e5abf2c05226`. The overlap scored 55.70218 dB. The CPU pair matched in decoded RGB with SHA-256 `211c80b0e48e319342dc6f5147cb70ab2de3f0dfb04f6cb57f9e15d068d94a24` and scored 55.70825 dB in the overlap. Both CPU renders exceeded the VAE encode and DiT gates on both tiles and the corrected-latent gate on the second tile.

Within 16 pixels of the ×4 overlap boundaries, the BF16 CPU pair scored 54.64 dB and the Auto and strict Vulkan pairs scored 54.98 dB and 54.99 dB, respectively. Their maximum RGB errors in these bands were 4 on CPU and 2 on both device policies. In the same bands, released Q8_0 scored 54.53 dB on CPU and 54.64 dB on both device policies, with a maximum RGB error of 3.

On 2026-12-06 the BF16 ×4 CPU CLI and HTTP rendered both tiles in 3,894.350 and 4,168.226 seconds while other local validation ran. The matching 1028 × 452 RGB had SHA-256 `c2d743706117f7819c165383880457c4f59b705ea522b98844f6b92c3f003ac3` and measured 55.73324 dB overall and 55.73867 dB in the overlap. Both entries passed the tile extraction and PNG gates. The VAE encode and DiT gates failed on both tiles, and the corrected latent exceeded its 0.04 gate on the second tile.

Giving the MPS DiT the two Rust CPU encoded latents reduced prediction relative RMSE from 0.08057599 and 0.07601661 to 0.03350547 and 0.01989696. The Rust CPU PNG and that substituted-input MPS PNG measured 58.30316 dB against each other.

The released BF16 ×1 CPU pair returned matching 157 × 113 RGB with SHA-256 `a64fb46f5315699f29bb09fa774d4b5de8c47166aa11642713f66f62e84c21ce`. Its DiT prediction was the only failed gate. The converted BF16 CPU pair reproduced the RGB digest and stage metrics. With the Rust CPU encoded latent as input, the ×1 MPS DiT prediction differed from Rust by relative RMSE 0.02286294. Changing only the latent moved the MPS prediction by 0.05970471.

On 2026-12-06 the released Q8_0 ×1 CPU, Auto and strict Vulkan CLI and HTTP completed on the same Mac. All six renders passed every gate. The 157 × 113 decoded RGB matched across the two entry points for each policy. The CPU pair produced SHA-256 `5179cb1b6c85e485288f8ee31c93bc19c7f0d9d8e24ff7b70428602f861c9a21`. Auto and strict Vulkan produced `dff0139269d18ac18d335ec5da8dd1970dcf4a3c740c5250c6f518e982b34dcd`, with 11,565 and 12,077 device submissions per render, respectively.

The converted F32 ×1 CPU, Auto and strict Vulkan pairs passed every gate, as did the converted F16 and BF16 ×1 Auto and strict Vulkan pairs. The decoded RGB matched across entry points in each case. The F32 CPU pair produced RGB SHA-256 `c6225d8074e136e3429f5d846f52aaba82784bdd11518c008c66349090251301`. The F32 and BF16 device pairs reproduced the released BF16 ×1 device RGB digest. Each Auto render used both CPU and Vulkan operators with 11,565 device submissions. Each strict Vulkan render recorded 12,077.

The converted Q8_0 ×1 Auto and strict Vulkan pairs passed every gate and shared RGB SHA-256 `7883214cfaad7da3a6f6ea5a32bc21dc7e22d061800ae05a3a35cd71b5cf2d01`. The CPU pair passed every gate with matching RGB SHA-256 `91ed57f4f79d3326a3c70d921064007bc16b24df49b9d7681cb2674b2204d6a0`.

The converted Q4_0 ×1 Auto and strict Vulkan pairs passed every gate and shared RGB SHA-256 `cb1da26ce298182ca0b82c2459836e135415880de380e7079e234f6121bf167a`. The CPU pair passed every gate at 53.74321 dB and returned matching RGB with SHA-256 `14bedc8bff95913c1a56cfd4d6ff74e352a8b876581c44e44f11348a58d00c54`.

The converted F16 ×1 CPU pair completed at 53.61701 dB with matching RGB SHA-256 `67163b84475ff0bbf6952d502b5f53e18e5d7049b4e4d262ded2f8f826950fb4`. Its DiT prediction was the sole failed gate at relative RMSE 0.06003147 for both entries.

Using the Rust F16 ×1 CPU encoded latent as input to the same-weight MPS DiT reduced the prediction relative RMSE to 0.02259782. The substituted input moved the MPS prediction by relative RMSE 0.05978204. The Rust CPU and substituted-input MPS renders scored 56.68600 dB against each other with a maximum pixel error of 3.

The converted Q4_1 ×1 Auto and strict Vulkan pairs passed every gate and returned the same decoded RGB with SHA-256 `846c8196a71a1817710db9c0126e550480e3e88d352a3bafdaa427f120502c5c`. Each Auto render recorded 11,565 Vulkan submissions and each strict Vulkan render recorded 12,077. The CPU pair passed all gates at 53.79102 dB and matched in decoded RGB with SHA-256 `8666ab4dd2f3e23ade3639560476ed5b2ff08bd0d849c5adb0bbbbe036e929ef`.

The converted Q4_K ×1 CPU pair passed every gate at 53.75184 dB and matched in decoded RGB with SHA-256 `ef26c529640da0580e2fbf99a7edfbbf3f0f96e8364759710f1a0950b85f59a3`.

The converted Q5_K ×1 Auto and strict Vulkan pairs passed all gates and shared decoded RGB with SHA-256 `98ccf89a2f7c7e80e37398227cdcc784130d5f8a39baab75cacf930ef97090c1`. Each Auto render recorded 11,565 Vulkan submissions and each strict Vulkan render recorded 12,077. On merge `63d3d421`, the CPU pair passed every gate at 53.51659 dB and matched in decoded RGB with SHA-256 `997eefee23f0a8e1e3458c863db12754e2f93c379e589f1540650b9751d8f412`.

The converted Q6_K ×1 Auto and strict Vulkan pairs passed all gates at 54.44394 and 54.44429 dB. Both entry points matched in decoded RGB within each policy. Auto recorded 11,565 Vulkan submissions per render and RGB SHA-256 `ae1b4f68712c2b006843e20427d774cc457f4b253a9392539e913bbbc7ccb517`. Strict Vulkan recorded 12,077 submissions per render and RGB SHA-256 `bebee27f1421fc0f1695a2752fa6a97242de7823a071680110744c571078ccd4`. On merge `63d3d421`, the CPU pair passed every gate at 53.71360 dB and matched in decoded RGB with SHA-256 `c0421329a1e2f6f306dbf349fe7798c688856728d9f1a0941c36c168565cb300`.

Feeding the Rust ×4 encoded latents to the same MPS DiT reduced the prediction error to 0.03041331 and 0.01777472. That input change moved the MPS predictions by 0.09419220 and 0.07149935 relative RMSE. The two PNGs with the same encoded latents scored 58.31998 dB against each other. On the original tiles, replacing only the MPS GroupNorm with F32 mean and a centered two-pass variance moved the reference VAE latent by 0.01735215 and 0.01829004. The substituted-latent comparison locates most of the ×4 prediction error in VAE encoding. The full pipeline uses the original reference and gates.

For the first ×4 tile, the Rust CPU encoder's first down block differed from the MPS block by relative RMSE 0.00067416. Rust CPU's final encoded latent differed by 0.03012343. Passing the CPU block output to the rest of the MPS encoder moved its latent by 0.03005191. With that shared block output, the remaining CPU and MPS encoder relative RMSE was 0.01000857. This isolates the amplification from a small early VAE difference on CPU as well as the end-to-end effect observed on Vulkan.

An independent PyTorch 2.10.0 CPU probe used the published BF16 VAE and both exact ×4 tiles from the MPS trace. With the pinned pipeline's BF16 input cast, posterior mode and 0.3611 scale, PyTorch CPU versus MPS relative RMSE was 0.02828363 and 0.02496372 over the full tiles. Over the first 57 rows that intersect the output, the errors were 0.02692753 and 0.02756426. Against the PyTorch CPU latents, Rust CPU measured 0.01935526 and 0.02945976 and Rust Vulkan measured 0.03633179 and 0.02512238 over the full tiles. Full-pipeline acceptance still uses the same-weight MPS reference and the fixed gates.

On the second ×4 tile, replaying the MPS first down block through the remainder of the Vulkan encoder reduced its latent relative RMSE from 0.02912013 to 0.01742081. The encoder-only replay verified the exact tile and the injected block output before comparing latents.

On the first ×4 tile, the first convolution outputs from Vulkan and MPS were within relative RMSE 2.1499e-5 and 2.1542e-5 of a direct F64 convolution rounded to BF16. At the first residual convolution, replacing its input with the Rust activation gave relative RMSE 6.86e-5 between Vulkan and MPS. Replaying the first convolution output from F64 or MPS through the rest of the Vulkan encoder gave latent relative RMSE 0.03649 and 0.03459, respectively, against the unmodified MPS latent. The unmodified Vulkan encoder measured 0.03031. The errors accumulate across the BF16 encoder.

In a sensitivity probe on MPS, the input convolution and first down block split their convolution sums into 32-channel groups with compensated summation in F32 and a BF16 output cast after bias. A control run reproduced both tiles' checkpoints and RGB exactly. With the changed accumulation order, the first down block moved by relative RMSE 0.00063335 and 0.00064015 on the two ×4 tiles. The same MPS pipeline's final encoded latent moved by 0.02623460 and 0.01912551, and its DiT prediction moved by 0.08612410 and 0.07016767. The rendered PNG was 55.88128 dB from the original with a maximum RGB error of 5.

Changing only the memory layout of the MPS VAE's input and convolution weights to channels-last gave zero relative RMSE at the first down block and the encoded latent on all four fixture tiles, including both ×4 tiles.

In an encoder-only probe, reflecting the first 113 source rows down to fill a 256 × 256 input reduced the strict Vulkan versus MPS latent relative RMSE from 0.03030858 on the replicated tile to 0.02442385 on the full tile. On the first 57 latent rows, relative RMSE fell from 0.02836896 to 0.02583548.

On the actual ×4 fixture, the first 57 latent rows intersect the 452 output rows. Across both released weights, both tiles and all three compute policies, relative RMSE on those rows was 0.02593–0.02837 at VAE encode and 0.07337–0.08125 at DiT prediction.

The local files matched all three published SHA-256 checksums on 2026-12-06. All nine GGUF exports preserved the 707 tensor names and shapes and the types of the non-projection tensors. Each stored the 300 repeated projection matrices in its selected type. The Q4_K, Q5_K and Q6_K exports passed CPU server startup and returned 400 for scale 3.

The converted Q4_K strict Vulkan pair passed all gates against its own MPS reference, with 12,077 Vulkan submissions in each render. Its decoded 314 × 226 RGB matched across the two entry points with SHA-256 `ef0ef29ed92fe3092161c52986f1026760156f8195134bcb1b88195394af1650`. The Auto pair produced the same RGB digest on both entry points with 11,565 Vulkan submissions per render. The CPU pair also passed with matching RGB SHA-256 `92e0cec5276375f0be9229ab9cb50cd898c0efaed932cab242e177504d34d111`.

The converted Q5_K strict Vulkan CLI and HTTP each recorded 12,077 device submissions and passed all gates, returning matching 314 × 226 RGB with SHA-256 `aff7c457f0849351088abc64ce78332c8ef9084425911534882b0df277dab213`. The Auto pair passed every gate with 11,565 Vulkan submissions per render and matching RGB SHA-256 `9fff1e3ddd9f4d00abd08276c94817b2fa12be3f40e33a186e71d52a19ddbc3f`. The CPU pair passed with matching RGB SHA-256 `53ebce15b28d8faaeecbfc9754ed688d37d43b756611f3c292d0656522b78e25`.

The converted Q6_K CLI and HTTP pairs passed all gates and matched internally on CPU, strict Vulkan and Auto. The CPU RGB SHA-256 was `34ec86c6430e53ab3fb86c6ae6475bd11efc5fae23f0035736f90ef4cc2ceff5`. The strict pair recorded 12,077 submissions per render and RGB SHA-256 `780166396aa42cadbb37f014549e6828cec28dc7bd5ba663b8713dcc0ffb2863`. The Auto pair recorded 11,565 submissions per render and RGB SHA-256 `0fbfc6e11aca1367d432725f861e975e24c70506cd75b96f0050e5247d6a81c9`.

The converted F16 strict Vulkan pair passed all gates and recorded 12,077 submissions per render. Both entries returned the same RGB with SHA-256 `ec54a2c87306613f8c24bfb8578d0c91b45047e5a94b488bf98e5c0478c09344`. The Auto pair passed all gates with 11,565 submissions per render and matching RGB SHA-256 `a682242df10bdade4a73ceb8d65ed7f582fcfbd8daec8910649ae71e121bf75e`. The CPU pair passed with matching RGB SHA-256 `690aadeb8d2791a5eeda83e89a5cb15c1c59fd11e8efc2592a7ecddaa6633424`.

The converted BF16 CPU, strict Vulkan and Auto pairs passed all gates and matched the released BF16 RGB digest for their respective backends. Each strict Vulkan render recorded 12,077 device submissions and each Auto render recorded 11,565.

The converted Q8_0 strict Vulkan pair passed all gates and returned matching RGB with SHA-256 `bf14070de5f8162ecd744cab955b4627c868363c9835db25ad04042f36486eaa`. Each render recorded 12,077 device submissions. Its Auto pair passed every gate with 11,565 submissions per render and matching RGB SHA-256 `15f745560a8caaa65988dfbc250dfefa85e5ac9f11cf7dea5538c3783090cdf0`. The CPU pair passed with matching RGB SHA-256 `819c47537fe43868353fa03ea1e73adadea369d671a1fde470704145b591705b`.

The converted Q4_0 strict Vulkan pair passed all gates and returned matching RGB with SHA-256 `9f251aa949635f4c9abe3ac1dd072a2507ab4dd14de6b9064eebec92b37f2362`. Each render recorded 12,077 device submissions. The Auto pair also passed with 11,565 submissions per render and matching RGB SHA-256 `d88cab1b732486513f90f09f54973513fa8fe2cf7a12df65ff45a14d7068eb72`. The CPU pair passed and matched internally with RGB SHA-256 `4b7d15c723d9f702344ee115e8756a1a88c7b27fe4d80181e41fbecffc8f31ee`.

The converted Q4_1 strict Vulkan, Auto and CPU pairs passed all gates and matched across their respective entry points. Strict Vulkan recorded 12,077 device submissions per render with RGB SHA-256 `506e99c9dc48c7adc1d04f1a3d43aa3933a7a4e995990f3f7f57162b0b86f`. Auto recorded 11,565 per render with RGB SHA-256 `4abd0d0abe8fdf90df1138b3b46536e584e6b31dc50d7e6f51a33da5f2c97604`. The CPU pair shared RGB SHA-256 `5df758d4bc69d711fe2f93f2790eb0da141dc2bc384b74195e852cd7802cd95f`.

The converted F32 strict Vulkan and Auto pairs passed all gates and matched the released BF16 RGB digest for their respective backends. Each strict Vulkan render recorded 12,077 device submissions and each Auto render recorded 11,565. The CPU pair also passed with matching RGB SHA-256 `53941fe230acc64bcec2b30555dc143cadac9017d65f47386b59b9128df18f9e`.

The released Q8_0 MPS reference scored 55.80735 dB against the released BF16 MPS reference, with a maximum pixel error of 7. On the same ×2 fixture, converted F32 and BF16 references matched the released BF16 reference's RGB byte for byte. Converted F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K references scored 56.97492, 56.00260, 44.43541, 46.30825, 46.47869, 51.32516 and 52.75656 dB against it.

With Vulkan driver discovery disabled on the Mac, the strict CLI and server exited with codes 1 and 2 and reported that a usable Vulkan device was required. A subsequent Auto CLI render read the BF16 ×2 fixture from stdin and ran its projections and attention on CPU. It passed every gate at 54.85756 dB and reproduced the explicit CPU RGB digest. The CLI rejected a missing VAE with an explicit component error before rendering.

### macOS ×2 precision coverage

All 33 weight and backend combinations passed through both CLI and HTTP on the 157 × 113 fixture. Each entry passed the four stage gates and the final PNG gate against the same-weight MPS reference. Each CLI/HTTP pair matched in decoded RGB.

The final column directly compares CPU and strict Vulkan RGB from the same transformer weights. The released BF16 comparison uses the retained converted BF16 strict Vulkan PNG, which has the recorded released BF16 strict Vulkan RGB digest.

| Transformer | CPU CLI / HTTP | Auto CLI / HTTP | Vulkan CLI / HTTP | CPU vs. strict Vulkan PSNR / max RGB error |
| --- | --- | --- | --- | --- |
| Released BF16 safetensors | Pass / Pass | Pass / Pass | Pass / Pass | 54.67519 dB / 20 |
| Released Q8_0 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.69049 dB / 21 |
| Converted F32 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.58679 dB / 21 |
| Converted F16 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.72686 dB / 20 |
| Converted BF16 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.67519 dB / 20 |
| Converted Q8_0 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.64418 dB / 21 |
| Converted Q4_0 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 55.18673 dB / 9 |
| Converted Q4_1 GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.54577 dB / 23 |
| Converted Q4_K GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.13601 dB / 23 |
| Converted Q5_K GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.85832 dB / 20 |
| Converted Q6_K GGUF | Pass / Pass | Pass / Pass | Pass / Pass | 54.40830 dB / 22 |

### macOS ×1 and ×4 native coverage

Each cell gives the CLI and HTTP gate results in that order. All 99 pairs across the three scales matched in decoded RGB within the pair and passed the PNG gate. PNG PSNR ranged from 53.52 to 56.31 dB overall and from 55.54 to 56.31 dB in the ×4 overlaps. In total, 63 pairs passed every stage gate and 36 exceeded at least one stage gate.

| Transformer | ×1 CPU | ×1 Auto | ×1 Vulkan | ×4 CPU | ×4 Auto | ×4 Vulkan |
| --- | --- | --- | --- | --- | --- | --- |
| Released BF16 | Fail / Fail | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Released Q8_0 | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted F32 | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted F16 | Fail / Fail | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted BF16 | Fail / Fail | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q8_0 | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q4_0 | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q4_1 | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q4_K | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q5_K | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |
| Converted Q6_K | Pass / Pass | Pass / Pass | Pass / Pass | Fail / Fail | Fail / Fail | Fail / Fail |

The converted F32 ×4 Auto and strict Vulkan pairs reproduced the released BF16 decoded RGB and all eight checkpoint measurements for their respective policies. Each render recorded 23,129 Vulkan submissions on Auto and 24,153 on strict Vulkan. Both policies scored approximately 55.79 dB overall and 55.80 dB in the overlap. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted F32 ×4 CPU pair matched in decoded RGB with SHA-256 `a4eaf4fe4901db75f67c69cddcd57f51c2338124ce5e7cef231f8ab01d18a88a` and scored 55.70283 dB overall and 55.70899 dB in the overlap. Both tiles exceeded the VAE encode and DiT prediction gates. The second tile also exceeded the corrected-latent gate at relative RMSE 0.04116393.

Comparing strict Vulkan directly with CPU on all 11 ×4 weight files gave 55.44–56.02 dB overall and 55.44–56.03 dB in the overlap, with a maximum difference of eight RGB code values.

The converted F16 ×4 Auto pair matched in decoded RGB at 55.76984 dB overall and 55.77376 dB in the overlap. The strict Vulkan pair used merge `63d3d421` and matched in decoded RGB at 55.76992 dB overall and 55.77383 dB in the overlap. Both tiles exceeded the VAE encode and DiT prediction gates on both policies. Each entry recorded 23,129 Vulkan submissions on Auto and 24,153 on strict Vulkan.

The converted F16 ×4 CPU pair matched in decoded RGB with SHA-256 `cffc60dd079e5ff43776d3b0b651fe210e71e90ad095ddc435e444d81c5a0fa9` and scored 55.69278 dB overall and 55.70100 dB in the overlap. The VAE and DiT gates were exceeded on both tiles, and the second tile exceeded the corrected-latent gate at relative RMSE 0.04115821.

The converted BF16 ×4 pairs used merge `63d3d421` and reproduced the released BF16 decoded RGB and all eight checkpoint measurements for their respective policies. CPU scored 55.73324 dB overall and 55.73867 dB in the overlap. Auto and strict Vulkan scored about 55.79 dB overall and 55.80 dB in the overlap, with 23,129 and 24,153 Vulkan submissions per entry, respectively. Both tiles exceeded the VAE encode and DiT prediction gates on all three policies. The second CPU tile also exceeded the corrected-latent gate.

On merge `63d3d421`, the converted Q8_0 ×4 Auto and strict Vulkan pairs matched in decoded RGB within each policy. Auto recorded 23,129 Vulkan submissions per render and RGB SHA-256 `220645a01083ad770d1118ac32c08ca7c0bb48414b24c625bad8f44a9806eaed`. Strict Vulkan recorded 24,153 submissions and RGB SHA-256 `843195b4e168cd966f3c65df7c6a74a7aab2567a1373a07e960d032c3293ef04`. Both policies scored about 55.73 dB overall and in the overlap. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted Q8_0 ×4 CPU pair matched in decoded RGB with SHA-256 `76d15396d66d1e26462ceaaff09d2eaddf266dc46467037187fc90f8612a035b` and scored 55.72199 dB overall and 55.73291 dB in the overlap. Both tiles exceeded the VAE encode and DiT prediction gates, and the second tile exceeded the corrected-latent gate at relative RMSE 0.04117485.

The converted Q4_0 ×4 pairs on merge `63d3d421` matched in decoded RGB within each policy. CPU scored about 56.31 dB overall and in the overlap, and both device policies scored about 56.13 dB. Each render recorded 23,129 Vulkan submissions on Auto and 24,153 on strict Vulkan. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted Q4_1 ×4 Auto and strict Vulkan pairs on merge `63d3d421` matched in decoded RGB within each policy at about 55.81 dB overall and 55.82 dB in the overlap. They recorded 23,129 and 24,153 Vulkan submissions per render, respectively. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted Q4_1 ×4 CPU pair matched in decoded RGB with SHA-256 `7eda0ce6dfddb5acdd0ddc9f6325f848beeb9ef05915e8a443faed29b5abc0e9` and scored 55.81580 dB overall and 55.82475 dB in the overlap. The VAE and DiT gates were exceeded on both tiles, and the second tile exceeded the corrected-latent gate at relative RMSE 0.04121045.

The converted Q4_K ×4 Auto and strict Vulkan pairs on merge `63d3d421` matched in decoded RGB within each policy and scored about 55.53 dB overall and 55.54 dB in the overlap. Each render recorded 23,129 Vulkan submissions on Auto and 24,153 on strict Vulkan. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted Q4_K ×4 CPU pair matched in decoded RGB and scored 55.64153 dB overall and 55.64515 dB in the overlap. Both tiles exceeded the VAE and DiT gates. The second tile also exceeded the corrected-latent gate at relative RMSE 0.04126967.

The converted Q5_K ×4 Auto and strict Vulkan pairs on merge `63d3d421` matched in decoded RGB within each policy and scored about 55.63 dB overall and in the overlap. Each render recorded 23,129 Vulkan submissions on Auto and 24,153 on strict Vulkan. Both tiles exceeded the VAE encode and DiT prediction gates.

The converted Q5_K ×4 CPU pair matched in decoded RGB and scored 55.65826 dB overall and 55.66300 dB in the overlap. Both tiles exceeded the VAE and DiT gates. The second tile also exceeded the corrected-latent gate at relative RMSE 0.04133344.

The converted Q6_K ×4 Auto and strict Vulkan pairs on merge `63d3d421` matched in decoded RGB within each policy. Both scored about 55.72 dB overall and in the overlap, with 23,129 submissions per render on Auto and 24,153 on strict Vulkan. Both tiles exceeded the VAE and DiT gates. The two policies' outputs measured 99.16 dB against each other, with 11 RGB channel values differing by one code value.

The converted Q6_K ×4 CPU pair matched in decoded RGB and scored 55.59039 dB overall and 55.59455 dB in the overlap. Both tiles exceeded the VAE and DiT gates. The second tile also exceeded the corrected-latent gate at relative RMSE 0.04142536.

### macOS ×1 and ×4 reference precision

The same-host MPS references completed both scales for all 11 checkpoint files. Their VAE encodings agreed within each scale. The table measures the effect of transformer storage on the decoded RGB versus the released BF16, as PSNR and the largest 8-bit RGB error. Native runs use their own same-weight references for acceptance.

| Transformer | ×1 PSNR / max RGB error | ×4 PSNR / max RGB error |
| --- | --- | --- |
| Released Q8_0 GGUF | 56.02817 dB / 2 | 57.33596 dB / 7 |
| Converted F32 GGUF | Identical RGB | Identical RGB |
| Converted F16 GGUF | 56.66266 dB / 3 | 58.36634 dB / 2 |
| Converted BF16 GGUF | Identical RGB | Identical RGB |
| Converted Q8_0 GGUF | 56.07722 dB / 4 | 57.39528 dB / 4 |
| Converted Q4_0 GGUF | 45.70249 dB / 21 | 47.29629 dB / 13 |
| Converted Q4_1 GGUF | 48.23937 dB / 19 | 48.47702 dB / 19 |
| Converted Q4_K GGUF | 48.99474 dB / 22 | 47.88059 dB / 17 |
| Converted Q5_K GGUF | 52.11412 dB / 7 | 52.03344 dB / 11 |
| Converted Q6_K GGUF | 53.70388 dB / 9 | 55.07039 dB / 8 |

## Engineering checks

The reviewed macOS arm64 build passed 1,867 library tests with 129 ignored. The Vulkan and parity-trace all-targets check, Rustfmt, and the nine-format converter fixture passed. Cargo retained the same nine binary targets. The new model uses shared linear, attention, activation and reduction operators without editing their implementations. The only existing code paths changed are model registration and mode dispatch.

After the upstream merge, the focused Linux x86_64 tests passed six model checks and one CLI validation check. The checkpoint comparison regression rejects transposed dimensions with the same element count and the saved Q8_0 traces still reproduce the reported metrics.

On macOS, `cargo test --locked --lib -- --test-threads=4` passed 1,988 tests after the ICC fix, including all nine ImageSR model and CLI checks. The pre-ICC build passed 1,987 tests and the pinned upstream base `18290ff32` passed 1,979. All three runs used the same local build settings and had 136 ignored tests and the same 13 named failures in K-quantization, RoPE, RNG, and Qwen-Drive.

The comparator also derives the required checkpoint count from the output tile grid. A two-tile fixture whose reference and native traces both omitted the second tile reproduced a false pass before the fix and is rejected now. The saved ×4 Auto and strict Vulkan runs each contain both tiles for both entry points. The real BF16 ×4 reference with `--trace --repeat 2` wrote two timing samples and one complete two-tile trace.

On 2026-12-06, ignoring the Display P3 profile of a 157 × 113 PNG gave a maximum RGB channel error of 79 code values against Pillow's sRGB conversion. With color conversion applied, the CLI tile input differed from Pillow's conversion by at most one code value and measured RGB RMSE 0.19664. The CLI reconstructed the exact RGB bytes from the three untagged validation fixtures.

Starting with converted Q4_K ×1 Auto, newly launched runs use the ICC-aware build from `26ffc582f`. Both Q4_K device pairs passed all gates and produced the same decoded RGB with SHA-256 `7219ad269a24dd66d180bdda0d48b4a33331de6bef4f8a5878486911a13a0bd9`. Auto recorded 11,565 Vulkan submissions per entry point and strict Vulkan recorded 12,077.

The tagged PNG rendered through the strict Vulkan ×2 CLI and HTTP, each with 12,077 device submissions. Both returned the same 314 × 226 decoded RGB with SHA-256 `6cb399f87fae193d0bcd1fabfb103fba25a83969bece2e6f1c8ca8d87be79c37` and scored 47.93837 dB against the official P3 reference. The full-stage comparison failed. Feeding the exact Rust-decoded sRGB pixels to the MPS reference matched the tile inputs, while the VAE and DiT relative RMSE were 0.04802262 and 0.18549178.

For those same sRGB pixels, the first down block relative RMSE was 0.00063753. Feeding the MPS block output to the rest of the Vulkan encoder reduced its latent relative RMSE to 0.01208777. Giving the MPS DiT the Rust latent reduced the prediction relative RMSE to 0.01819350. Compensated F32 channel-group sums through the MPS encoder's convolutions moved that backend's own VAE latent by relative RMSE 0.04606854.

The two Python oracle tests and the converter test passed on the Mac.

The 27 creativity presets and the three scale defaults matched the pinned official bundle. The CLI and HTTP endpoint rejected simultaneous creativity and timestep options, creativity outside 0–8 and a timestep outside the baked schedule. During the converted Q8_0 ×1 CPU render, the endpoint returned HTTP 400 for an invalid scale and HTTP 429 for a second request with an allowed scale.

A local readback reran the stage and pixel comparisons from both outputs of 98 pairs. It also reran the released BF16 ×2 CPU HTTP comparison and checked its RGB against the retained CLI digest. The three previously archived device pairs now have raw artifacts from the merged build.

## Upstream Sophon integration

Merge `63d3d421` incorporates upstream `21506a81`. Its shared packed projection accumulates in F64 on CPU and uses compensated accumulation on Vulkan. Both `release-fast` binaries built on the Mac with `vulkan,parity-trace`. The CLI rejected scale 3 before loading a model, and the server help includes `POST /v1/images/upscale`. With Vulkan driver discovery disabled, strict mode rejected startup with exit code 1 on the CLI and 2 on the server.

The build switched at the boundary between CLI/HTTP pairs. All 42 earlier packed configurations were replayed on the merge, and the December 7 readback verified matching CLI and HTTP decoded RGB and passing PNGs for each pair. Both entries met every stage gate in 39 configurations. The three released Q8_0 ×4 replays exceeded stage gates. Against the earlier Rust build, the replayed PNGs scored 56.46 to 58.39 dB with a maximum difference of six RGB code values. The timings record the source used by each pair.

The first packed replay used converted Q4_K at ×2 on strict Vulkan. CLI and HTTP each recorded 12,077 Vulkan submissions, matched in decoded RGB, and passed all gates at 55.67939 dB against the same-weight MPS reference. Comparing the merged and earlier renders gave 56.96212 dB with a maximum RGB difference of three code values. The encoded VAE latent matched between builds and the DiT prediction moved by relative RMSE 0.01823308.

The released Q8_0 ×2 CPU replay passed every gate at 54.80071 dB and matched in decoded RGB between CLI and HTTP. The merged and earlier renders measured 56.94470 dB against each other with a maximum RGB difference of three code values. The encoded VAE latent matched between builds and the DiT prediction moved by relative RMSE 0.01880918.

The converted Q8_0 ×2 CPU replay passed every gate at 54.72798 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 57.00158 dB against each other with a maximum RGB difference of five code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01815999.

The converted Q4_0 ×2 CPU replay passed every gate at 55.21104 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 56.90637 dB against each other with a maximum RGB difference of four code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01712872.

The converted Q4_1 ×2 CPU replay passed every gate at 54.35376 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 56.90313 dB against each other with a maximum RGB difference of two code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01768962.

The converted Q4_K ×2 CPU replay passed every gate at 54.39214 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 56.75693 dB against each other with a maximum RGB difference of three code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01909630.

The converted Q5_K ×2 CPU replay passed every gate at 54.80621 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 57.11294 dB against each other with a maximum RGB difference of three code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01856554.

The converted Q6_K ×2 CPU replay passed every gate at 54.77284 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 57.10327 dB against each other with a maximum RGB difference of five code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01859123.

The released Q8_0 ×1 CPU replay passed every gate at 53.59513 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 56.51000 dB against each other with a maximum RGB difference of two code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.02214291.

The converted Q8_0 ×1 CPU replay passed every gate at 53.75005 dB with matching CLI and HTTP RGB. Its merged and earlier renders measured 56.60084 dB against each other with a maximum RGB difference of four code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.02137686.

The released Q8_0 ×2 strict Vulkan replay passed every gate at 55.48430 dB with matching CLI and HTTP RGB and 12,077 Vulkan submissions per render. Its merged and earlier renders measured 56.92379 dB against each other with a maximum RGB difference of two code values. The encoded VAE latent matched between builds, and the DiT prediction moved by relative RMSE 0.01829090.

The converted Q8_0 ×2 Auto and strict Vulkan replays each passed every gate at 55.49063 dB with matching CLI and HTTP RGB. Both measured about 56.88 dB against the earlier renders with a maximum RGB difference of three code values. The encoded VAE latent matched between builds, and DiT prediction relative RMSE was 0.01911401 across builds.

The CLI and HTTP decoded RGB matched within each of the following replays. Their encoded VAE latents match the earlier build.

| Weights | Scale | Policy | Stage gates | PNG vs. MPS | PNG vs. earlier build | Max RGB difference vs. earlier build | Max DiT relative RMSE vs. earlier build |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Converted Q4_0 | ×1 | CPU | Pass | 53.69535 dB | 56.57567 dB | 3 | 0.02206497 |
| Converted Q4_0 | ×2 | Auto | Pass | 55.39527 dB | 56.55632 dB | 4 | 0.01713395 |
| Converted Q4_0 | ×2 | Strict Vulkan | Pass | 55.39538 dB | 56.55660 dB | 4 | 0.01713395 |
| Converted Q4_1 | ×2 | Auto | Pass | 55.61022 dB | 57.02144 dB | 2 | 0.01770108 |
| Converted Q4_1 | ×1 | CPU | Pass | 53.86494 dB | 56.57681 dB | 2 | 0.02042431 |
| Converted Q4_1 | ×2 | Strict Vulkan | Pass | 55.61011 dB | 57.02128 dB | 2 | 0.01770108 |
| Converted Q4_K | ×2 | Auto | Pass | 55.67939 dB | 56.96212 dB | 3 | 0.01823308 |
| Converted Q4_K | ×1 | CPU | Pass | 53.62481 dB | 56.53988 dB | 3 | 0.02133908 |
| Converted Q5_K | ×2 | Auto | Pass | 55.53159 dB | 56.97289 dB | 3 | 0.01916117 |
| Converted Q5_K | ×2 | Strict Vulkan | Pass | 55.53147 dB | 56.97289 dB | 3 | 0.01916117 |
| Released Q8_0 | ×4 | Strict Vulkan | Over limit | 55.71804 dB (55.72590 dB overlap) | 58.38761 dB | 2 | 0.03141661 |
| Converted Q6_K | ×2 | Auto | Pass | 55.71129 dB | 56.88625 dB | 6 | 0.01904901 |
| Converted Q6_K | ×2 | Strict Vulkan | Pass | 55.71129 dB | 56.88656 dB | 6 | 0.01904901 |
| Released Q8_0 | ×4 | CPU | Over limit | 55.70365 dB (55.71149 dB overlap) | 58.36200 dB | 2 | 0.03068579 |
| Released Q8_0 | ×4 | Auto | Over limit | 55.71798 dB (55.72585 dB overlap) | 58.38758 dB | 2 | 0.03141661 |
| Released Q8_0 | ×1 | Auto | Pass | 54.24335 dB | 56.65452 dB | 2 | 0.02196896 |
| Released Q8_0 | ×1 | Strict Vulkan | Pass | 54.24369 dB | 56.65394 dB | 2 | 0.02196896 |
| Converted Q6_K | ×1 | Strict Vulkan | Pass | 54.39430 dB | 56.46195 dB | 6 | 0.02165643 |
| Converted Q8_0 | ×1 | Auto | Pass | 54.37192 dB | 56.72184 dB | 4 | 0.02115077 |
| Converted Q6_K | ×1 | Auto | Pass | 54.39430 dB | 56.46251 dB | 6 | 0.02165643 |
| Converted Q8_0 | ×1 | Strict Vulkan | Pass | 54.37227 dB | 56.72243 dB | 4 | 0.02115077 |
| Converted Q5_K | ×1 | Strict Vulkan | Pass | 54.20353 dB | 56.54781 dB | 3 | 0.02094848 |
| Converted Q4_0 | ×1 | Auto | Pass | 54.50973 dB | 56.82451 dB | 2 | 0.02057387 |
| Converted Q5_K | ×1 | Auto | Pass | 54.20353 dB | 56.54781 dB | 3 | 0.02094848 |
| Converted Q4_0 | ×1 | Strict Vulkan | Pass | 54.50973 dB | 56.82451 dB | 2 | 0.02057387 |
| Converted Q4_K | ×1 | Strict Vulkan | Pass | 54.36369 dB | 56.50327 dB | 4 | 0.02154476 |
| Converted Q4_1 | ×1 | Auto | Pass | 54.59492 dB | 56.51562 dB | 5 | 0.02046807 |
| Converted Q4_K | ×1 | Auto | Pass | 54.36369 dB | 56.50327 dB | 4 | 0.02154476 |
| Converted Q4_1 | ×1 | Strict Vulkan | Pass | 54.59492 dB | 56.51562 dB | 5 | 0.02046807 |

Two archived strict Vulkan pairs for released BF16 were rerun with trace output. Both reproduced the earlier decoded RGB SHA-256 and passed all gates at 54.50123 dB for ×1 and 55.53439 dB for ×2. Each entry recorded 12,077 Vulkan submissions. The archived released Q8_0 ×2 Auto pair also passed all gates at 55.48430 dB with matching CLI and HTTP decoded RGB and 11,565 Vulkan submissions per render.

With `cargo test --locked --offline --lib -- --test-threads=4`, the merged build passed 2,074 tests, including all nine ImageSR tests. Upstream `21506a81` passed 2,065. Both runs had 144 ignored tests and the same 13 named failures.

A merge snapshot of the PR source and upstream `540ff219` compiled on the Mac with `release-fast` and `vulkan,parity-trace`. It passed all nine ImageSR tests, nine CPU weight-only tests, and the hardware Vulkan grouped weight-only test on MoltenVK. The hardware test checks the ordinary and compensated accumulation pipelines against decoded weights with F32 inputs, including each format that ImageSR stores as packed weights. The real-weight matrix uses the pinned build for each receipt as recorded in the timings.

A second merge snapshot at upstream `e7c7e45e` passed all nine ImageSR tests, eight F32 kernel tests and four compute pool tests. The mixed F32/BF16 projection and grouped weight-only tests both ran on MoltenVK and passed.
