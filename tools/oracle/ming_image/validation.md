# Ming-Image-0.2-Design validation

Ming Image is **Experimental**. See the [reference and reproduction commands](README.md) and [CLI and HTTP usage](../../../docs/usage/ming-image.md).

## Checkpoint and exact contracts

The Linux and macOS runs verified all 16 Safetensors shards from ModelScope
revision `7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e` by size and SHA-256.
The official implementation is pinned to inclusionAI/Ming-Image
`d5615110e3ae7d27f270eafe5556d669b2069971` with Diffusers 0.36.0 and
Transformers 4.57.1. [Source weight manifest](weights.json)

| Component | Original storage | Example tensor and shape in PyTorch |
| --- | --- | --- |
| Bailing MoE and image tower | BF16 | `model.model.word_embeddings.weight` [157184, 2048], `vision.patch_embed.proj.weight` [1280, 3, 2, 14, 14] |
| Qwen2 connector | F32 | `model.layers.0.self_attn.q_proj.weight` [1536, 1536] |
| Conditioning projections | F32 | `proj_directvlm.1.weight` [3840, 6144] |
| DiT | BF16 | `all_x_embedder.2-1.weight` [3840, 64], `layers.0.feed_forward.w1.weight` [10240, 3840] |
| RGBA VAE | BF16 | `decoder.conv_in.weight` [384, 16, 3, 3, 3], `decoder.conv_out.weight` [4, 96, 3, 3, 3] |

For `小熊 holding a "WELCOME" sign.`, the native CPU trace matched 294
token IDs, 882 M-RoPE coordinates, and 602,112 input embedding values
exactly. The three-step sigma schedule matched
`[1, 0.8571428656578064, 0, 0]`. The corrected CPU noise generator matched
the PyTorch reference within `4.7684e-7` max absolute error over four full
latent arrays on Linux and exactly on the four macOS samples.

The GGUF architecture is `ming_image` and embeds the tokenizer. An
independent readback verified the Native export's tokenizer and all
16,302 retained tensor names, shapes, storage types, and payloads against
the Safetensors checkpoint. The native text and vision paths use BF16
activation boundaries with F32 reductions. DiT and VAE residuals use F32.
DiT projections also keep F32 activations with F16 and block-quantized
weights. Prompt conditioning runs without a persistent token KV cache.

| GGUF format | Linux bytes | Linux SHA-256 |
| --- | ---: | --- |
| Native | 51,282,061,760 | `2cd237bf290d86326bdb5e32d37e027de9e3d907bc8f3a7b4a51a76fef0d87a4` |
| F32 | 97,184,151,744 | `bef45219b5862c26d6898eedf76dd3a720020cce7e2ef27761db1e60f6b4e166` |
| F16 | 48,598,962,144 | `3c7a7a08b558883598f471cbcf63996a1f369088935b7e881fd956a1264b8d25` |
| BF16 | 48,598,962,144 | `e034ae7e00a065c8b26d57da27a32b6d853e8668754131f6da6b61a6d9a5f694` |
| Q8_0 | 26,947,367,424 | `d48e1ec3ef371b74fb644f635f0befe2a41d39dd09b93f967a624fd1e4a37d00` |
| Q4_0 | 15,399,121,408 | `6f4b3819d441e1219c53b9ed73005bb64b701cb78ebc5a229c6deca055bd50c6` |
| Q4_1 | 16,842,652,160 | `d493c94b2289e9600e33cd288fe886dbf9b951fd937633d33f1bc0c27c686db0` |
| Q4_K | 15,399,474,688 | `d1a7e6ac0cea5b7182284edf8daed40da2c8950ac5cf884454ae306c2be6f44a` |
| Q5_K | 18,286,505,472 | `8e4ee3223935357e54001ee366ea1fa8a93b407c8101c59e536f93a0d71220b1` |
| Q6_K | 21,353,975,680 | `17626f007b8eb8ddadc01dfbbd568a50c0ed5e6e5672a10d45c1c5ea15e4c232` |

Two additional macOS exports have the same tensor contracts and sizes as
their Linux counterparts. The Q4_1 SHA-256 is
`8172f4d9f4ae6deeb91a93f152d828286d4d1f454e75e2d38201f2ec2bf18453`.
The Q5_K SHA-256 is
`94314cb5c50f0e802026843c3ed91e394a6407e40fb36a0396d33801aa48f123`.
Each passed 41 same-input DiT and VAE tensor comparisons against PyTorch
using independently decoded weights. The largest relative RMSE was
`7.12468e-6` for Q4_1 and `5.55730e-6` for Q5_K.

## Coverage

All 132 runtime combinations completed between November 30 and
December 4, 2026, across Linux EPYC 9334 / Radeon gfx1100 (RADV) and
macOS Apple M3 Max (MoltenVK). The fixed requests used 1024 × 1024,
seed 42, CFG 1, and one step. Each backend column counts CLI generation,
CLI editing, HTTP generation, and HTTP editing.

| Weights | CPU | Auto | Strict Vulkan | Entry-point evidence |
| --- | ---: | ---: | ---: | --- |
| Original Safetensors | 4/4 | 4/4 | 4/4 | CPU generation and strict Vulkan editing matched across CLI and HTTP. |
| Native GGUF | 4/4 | 4/4 | 4/4 | Auto and strict Vulkan matched across entries. Both CPU HTTP images passed against Auto, with at most one byte of channel error. |
| F32 | 4/4 | 4/4 | 4/4 | CLI and HTTP matched within CPU and Auto. Both tasks passed CPU versus Auto, with PNG MAE 0.000880 and 0.00337. |
| F16 | 4/4 | 4/4 | 4/4 | Strict Vulkan PNGs matched across entries. Both CPU tasks passed against Auto. |
| BF16 | 4/4 | 4/4 | 4/4 | Strict Vulkan PNGs matched across entries. CPU and strict Vulkan passed against Auto for both tasks, with at most one byte of channel error. |
| Q8_0 | 4/4 | 4/4 | 4/4 | Both CPU HTTP routes passed against Auto. The strict Vulkan edit PNGs matched across entries. |
| Q4_0 | 4/4 | 4/4 | 4/4 | CPU and Auto PNGs matched across entries. Both strict Vulkan HTTP PNGs passed against Auto. |
| Q4_1 | 4/4 | 4/4 | 4/4 | On the Mac export, CLI and HTTP matched within each backend. CPU and strict Vulkan passed against Auto. |
| Q4_K | 4/4 | 4/4 | 4/4 | CPU PNGs matched across entries and passed against Auto. The Mac strict Vulkan edit PNGs matched. |
| Q5_K | 4/4 | 4/4 | 4/4 | Linux Auto and strict Vulkan matched within each backend. The two Mac CPU HTTP PNGs passed against the Mac Auto CLI. |
| Q6_K | 4/4 | 4/4 | 4/4 | Linux Auto and strict Vulkan matched within each backend. Both CPU CLI PNGs passed against strict Vulkan, and both Mac CPU HTTP routes returned 200. |

The original Safetensors and GGUF files matching the Linux hashes cover
119 matrix cases. The remaining 11 Q4_1 cases and two Q5_K cases use the
verified Mac exports. Representative device runs recorded 34 DiT
attention calls and 37 VAE decoder convolutions. Explicit CPU runs had
zero Vulkan submissions. F32 on Linux also passed the separate Auto CPU
fallback with its Vulkan driver disabled. Strict Vulkan CLI and HTTP
server startup on the Mac returned status 2 with a missing ICD.
Original Safetensors on the Mac also passed Auto fallback with the Vulkan
ICD disabled. The 1024 × 1024, one-step CLI generation used the CPU and
matched the accelerated Auto output at PNG MAE `0.002463` and maximum
channel error of one byte.

Original Safetensors CPU CLI editing on the Mac matched Native GGUF Auto
with the same source tensor payloads and reference image. The 1024 × 1024,
one-step edit had PNG MAE `0.003596` and maximum channel error of one byte.
Q8_0 CPU CLI editing on the Mac matched Auto on the same GGUF and
reference image at PNG MAE `0.001177` and maximum channel error of one
byte.

The default CLI generation with the original Safetensors ran all 12
steps on the Mac and returned a 2048 × 2048 RGBA PNG. Auto recorded 408
Vulkan DiT attention calls and 36 Vulkan VAE convolutions. The run took
8345.24 seconds wall time and overlapped the CPU edit validations. JEV
and image streaming are inapplicable to this checkpoint.

## Same-weight numerical checks

The following comparisons held conditioning and noise fixed. The official
reference used F32 diffusion and an independent GGUF decode, with the
matching original tensor payloads for Native. The fixed tolerances are
implemented in the [comparison script](compare.py).

| Check | Acceptance |
| --- | --- |
| Token IDs, shapes and positions | Exact |
| Noise and sigma | Max absolute error ≤ 1e-6 |
| BF16 text and vision | Cosine ≥ 0.999 and relative RMSE ≤ 0.05 |
| F32 DiT | Cosine ≥ 0.9995 and relative RMSE ≤ 0.03 |
| BF16 DiT and VAE | Cosine ≥ 0.997 and relative RMSE ≤ 0.08 |
| 8-bit RGBA PNG | MAE ≤ 6 and worst-channel MAE ≤ 10 |

Each of these Linux generation runs passed all 45 checks.

| GGUF | Engine | Final latent relative RMSE | PNG MAE |
| --- | --- | ---: | ---: |
| Native | CPU CLI | 4.60737e-6 | 0.000465155 |
| F32 | Strict Vulkan CLI | 7.98641e-6 | 0.000494242 |
| F16 | Strict Vulkan CLI | 7.76268e-6 | 0.00146914 |
| BF16 | Auto CLI | 7.58896e-6 | 0.000356674 |
| Q8_0 | CPU CLI | 4.7843e-6 | 0.000440 |
| Q8_0 | Strict Vulkan CLI | 8.4928e-6 | 0.000859 |
| Q4_0 | Strict Vulkan CLI | 6.21836e-6 | 0.000184774 |
| Q4_1 | Strict Vulkan CLI | 7.91492e-6 | 0.000205040 |
| Q4_K | Strict Vulkan CLI | 1.07820e-5 | 0.00309944 |
| Q5_K | Strict Vulkan CLI | 6.95855e-6 | 0.000223398 |
| Q6_K | Strict Vulkan CLI | 7.82191e-6 | 0.000389099 |

| Same-weight edit | Checks passed | Final latent relative RMSE | PNG MAE |
| --- | ---: | ---: | ---: |
| F16 strict Vulkan CLI and HTTP | 47/47 per entry | 0.00132048 | 0.256405 |
| Q8_0 Auto HTTP | 47/47 | 2.25707e-5 | 0.000614882 |

Q8_0 compared against the **unquantized** reference had PNG MAE 23.608
and alpha MAE 56.952. Its same-pack comparison is in the table above.

## Independent end-to-end limits

| Case | First reported failure and final result |
| --- | --- |
| Original weights, independent generation on macOS | Bailing layer 18 cosine 0.998807. The comparison passed 55/72 checkpoints. PNG MAE 16.3003 and alpha MAE 39.7845. |
| Original weights, stable routing on Linux ROCm | Bailing layer 17 cosine 0.998780. The final direct condition had relative RMSE 0.058397. |
| Original BF16 edit vision | Final relative RMSE 0.0941103 and cosine 0.995571442. Shared-input replay passed 34/34 checkpoints with worst relative RMSE 0.00132605. |
| Native GGUF, Linux Auto generation | The independent CPU reference first failed at Bailing layer 18. Final latent relative RMSE was 0.0814524 and PNG MAE was 15.5072. |
| F16 independent generation | Bailing layer 18 cosine 0.998935 and final text relative RMSE 0.224591. PNG MAE 7.51604 and alpha MAE 16.3172. |
| Q8_0 chained text replay | Layer 18 cosine 0.998796 and final relative RMSE 0.242219. Shared-input replay passed 20/20 blocks. |
| Q4_K chained text replay | First failure at block 19 and final relative RMSE 0.218476. Shared-input replay passed 20/20 blocks. |
| Q5_K chained text replay | The pinned normalization first failed at sampled layer 17 and ended at relative RMSE 0.233035. Every tested RMSNorm variant exceeded the 0.05 final-state gate. |

Replaying Bailing layer 18 on the Mac with the same input gave relative
RMSE `0.000676221`. Swapping only the direct condition into official
diffusion gave PNG MAE `16.8032`. Swapping only the connector gave
`0.774344`. Supplying both Rust conditions to official diffusion
reproduced the Rust output at PNG MAE `0.00143862` and at most one byte
of channel error. The three-step control using the independently
computed conditions reached PNG MAE `27.1737`.

The official PyTorch CPU control changed only the ordering of tied
experts, with the BF16 router logits and diffusion noise fixed. This
changed the expert set in 232 of 256 image rows and gave PNG MAE
`11.3645`. Repeated ROCm top-k on a captured input also changed the
expert set at identical logits. [Router probe](router_probe.py)

The pinned PyTorch 2.9.1 reference on the M3 Max also exceeded the gates
when comparing its own CPU and MPS runs. Bailing started from the same
embeddings, used the same weights and stable BF16 router, and ended at
relative RMSE `0.250991` and cosine `0.968594`. The vision tower first
failed at block 17 and its final embedding had relative RMSE `0.080271`
and cosine `0.996778`.

Projecting the MPS Bailing states from layers 5, 12, and 20 through the
original CPU conditioning projection gave direct-condition relative RMSE
`0.032572`. The same projection reproduced the saved CPU condition from
the CPU states exactly. Feeding the MPS-derived direct condition to the
same official F32 DiT and VAE, with the CPU connector and identical noise,
gave PNG MAE `32.324965` and alpha MAE `77.543167`. The independent checks
retain their original tolerances.

## Performance and regression checks

[Performance measurements](performance.json) include same-host CPU,
Vulkan and pinned PyTorch timings. The accompanying input, host-thread,
revision and workload fields describe each comparison. DiT projections
and attention and eligible VAE decoder convolutions run on Vulkan.
Text, vision, reference VAE encoding, and VAE attention run on the CPU.

The self-review fixed F16 DiT overflow by retaining F32 activations,
premultiplied RGBA resize and BF16 reference preprocessing, native
configuration and HTTP input checks, and token-tiled CPU matmul dispatch
through Vulkan wrappers. The Vulkan attention regression passed at
4,097 queries with K/V reused across tiles. Real Q6_K server requests
returned 400 for unsupported prompt, streaming, token and edit input
combinations.

The focused checks passed 20 Ming model tests, four HTTP image route
tests, the released tokenizer fixture, two device regressions, and ten
Python converter and Oracle tests. Those Python checks cover all ten
exports, including deterministic serial and parallel K-quant output and
cleanup on conversion failure. The reviewed macOS full library run with
`vulkan,parity-trace` passed 2,127 tests and reproduced the eight
failures seen on upstream `8c4d122d`. Tessera F32 CLI and HTTP generated
all 256 official pixels on CPU, Auto and strict Vulkan. Its batched SSE
previews and disconnect recovery passed.
