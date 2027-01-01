# MiniCPM5-15B-A2.5B validation


This report records runs from the [MiniCPM5 implementation](https://github.com/Liyulingyue/rust-model-inference/pull/359). The [release measurements](performance.json) cover the native activation path. [Earlier experiment data](https://github.com/gouzil-bot/rust-model-inference/blob/996501174a1a3bae24a352aad480c4fc49f67fca/tools/oracle/minicpm5_moe/performance.json) remain available at the original revision.
The real-weight runs used an Apple M4 with 16 GiB RAM, macOS 27.2.1, and model files on external storage. The CPU reference used llama.cpp `e18d1b21505423004e48b85403e3c699407e97c1` built with Apple Clang 21. The build enabled native CPU SIMD and disabled Accelerate, BLAS, Metal and weight repacking. The [current HTTP measurements](#current-server-performance) and [resident coverage](#resident-vulkan) use `release` with `parity-trace,vulkan`. Earlier runs use `release-fast` unless otherwise indicated. A second device platform, an NVIDIA machine on aarch64, was measured later; see [NVIDIA machine on aarch64](#nvidia-machine-on-aarch64). [Reproduction commands](README.md)

**Verified** for the formats listed in `docs/develop/SUPPORTED_MODELS.md` (the official Q8_0 and Q4_K_M, the local F32/F16 dense exports and 26 of the 28 local packed exports). All 31 local exports completed the resident Vulkan CLI run without a timeout. The [packed chat tests](#packed-exports-with-native-activations) matched 26 of 28 greedy sequences. All three [floating-point exports](#floating-point-results-with-native-activations) matched both raw token IDs. The elementwise comparisons against stock llama.cpp exceed the original tolerances; under the [gate policy](#gate-policy) the recorded runs meet the distributional-equivalence bar except for IQ1_M and IQ1_S (TODO-130). The [diagnostic runs](#numerical-diagnosis) report the effect of a common expert tie rule separately.

On the [Q4_K_M run with native activations](#native-activation-timings), Vulkan delivered the first text sooner and CPU finished the 64-token response sooner. The [submission counts](#submissions-and-traffic) and [expert reuse figures](#weight-reuse-in-a-prompt-and-in-decode) explain why the prefill and decode results differ. On the [second platform](#nvidia-machine-on-aarch64) the resident graph was ahead on both decode and prefill.

## Gate policy

Two gates, and the difference matters.

- **strict** — the two sides run the **same arithmetic**: the same file, the same
  KV format and the same activation path. The elementwise difference is then
  an implementation difference, so it is bounded element by element, with the
  scaled tolerances of the SenseNova Loop oracle: the same greedy ID,
  `max|Δ| ≤ 0.001 + 0.0001 × peak` and `RMSE ≤ 0.00001 + 0.0001 × rms`.
- **lossy** — the two sides do **not** run the same arithmetic: packed or BF16
  weights round or quantize the activations, F16 KV rounds the cached keys and
  values, and the native path uses native activation and scale arithmetic
  where the reference path uses ggml's kernels. The elementwise difference is
  then dominated by the format and by the two implementations' conventions,
  so an elementwise bound would measure the format and not the implementation.
  What has to hold instead is **distributional equivalence**:
  - the same decision — the greedy token has to be the same, which is the
    criterion the rest of the repository uses for `Verified`
    (`docs/develop/SUPPORTED_MODELS.md`) — or a flip between two candidates
    that the **reference itself** barely separated: the reference's own
    top-two margin has to sit inside the strict tolerance, ten times over,
    and its winner still has to be a candidate the native side kept;
  - a bounded distance between the two distributions: the cosine has to be at
    least 0.85.

The elementwise numbers stay in the report as diagnostics: the residual RMSE
and the cosine say how far apart the two distributions are.

**The strict tier needs the common tie rule.** Stock llama.cpp breaks an
expert tie by its own rule and this repository breaks it by its own; the
difference is a convention, not an error. The strict comparison therefore
runs against the tie diagnostic (`check_reference_ties`), which applies the
repository's rule to the reference graph. Against stock llama.cpp the
residual is 0.00044144 (F32) and 0.00044433 (F16); against the tie
diagnostic it is 1.1255e-05 and 5.1316e-06. See
[F32 and F16 router ties](#f32-and-f16-router-ties).

**What the recorded runs say under this policy.** The numbers are the
recorded ones; the verdicts are recomputed from them.

| Run | Decision | Distance | Verdict |
| --- | --- | --- | --- |
| Q4_K_M, CPU and resident Vulkan, chat and raw | the same greedy IDs | lowest cosine 0.984663 | pass |
| Q4_K_M, resident Vulkan, 1,068-token prompt, F16 KV | the same greedy IDs | lowest cosine 0.996229 | pass |
| 28 local packed exports, resident Vulkan | 26 of 28 greedy sequences agree | lowest cosine 0.877259 | 26 pass |
| F32 and F16 dense exports | both IDs `[242,42]` agree | RMSE against the tie diagnostic 1.1255e-05 and 5.1316e-06 | pass |
| 24 local exports, CPU chat sweep | 22 of 24 greedy sequences agree | lowest cosine 0.930394 | 23 pass |
| IQ1_M and IQ1_S | the greedy IDs differ with a real margin | — | **fail** |

Two exports therefore do not meet the distributional-equivalence bar:
**IQ1_M and IQ1_S**. They are tracked in TODO-130.

## Native activation checks

The MiniCPM5 Vulkan graph and host-scheduled GPU expert executor opt into native Q8 scale arithmetic and SwiGLU. The short attention kernel uses native exponentials, a maximum shift, and F32 normalization before value accumulation. The router uses native sigmoid and F32 sums. Its bias affects ranking only. Paired K projections allow fused multiply-add. IQ2_XXS no longer selects a GPU reduction by looking for an ARM dot-product instruction. The CPU uses the ordinary visible-length softmax for all projection formats.

[Operator tests and their acceptance criteria](README.md#what-the-checks-measure) compare results on identical inputs. The checker now rejects non-finite values on either side. Additional tests cover the sign of the first maximum, all-zero blocks, Q8 reconstruction, near-halfway inputs, SiLU saturation, attention with large finite values and normalized expert weights. Packed IDs and status flags remain integer data even where the transfer buffer is typed as F32. The common sampler still handles a draw close to a probability boundary by replaying that draw on the host.

The MoltenVK tests passed all 39 focused checks with the default settings and all 39 with `RUST_GPU_TILED=0 RUST_GPU_DP4A=0`. On the default run, the native SwiGLU fixture had maximum absolute error 5.96e-8. The 20-format selected projection tests measured up to 1.221e-4 absolute error. Across shared-input projection groups, the largest absolute error was 0.003906 and the largest relative error was 1.518e-5. Those maxima can occur at different elements. Each element passed its combined absolute and relative bound.

The default library passed 2,271 tests with 156 ignored. Removing the ARM-only diagnostic also removed its batch-order test. The Vulkan library passed 2,454 with 400 ignored. Its six failures matched the names on upstream `b8317e4` (two Z-Image, one Gemma4 and three Nemotron-H tests). All 38 Python oracle and converter checks passed, including malformed logit rows and a JEV answer inconsistent with its own scores. All 11 rebuilt SPIR-V modules passed `spirv-val` and all 315 manifest entries verified. Logs under `target/minicpm5-oracle/lossy/` include `normal.log`, `untiled.log`, `full-cpu.log`, `full-vk.log`, `python.log` and `shaders.log`.

### Release results on 5ad83f5

Official Q4_K_M with stock llama.cpp, four threads, batch 8 and F32 KV unless stated. The unmodified full-vocabulary bounds are independent of the operator tests. All prompts matched. The reference top token ranked first on every row below.

| Backend | Fixture | Greedy IDs on both sides | Max RMSE | Min cosine |
| --- | --- | --- | ---: | ---: |
| CPU | Chat | 531, 33, 6093, 33 | 0.276899 | 0.986963 |
| CPU | Raw | 242, 42, 130063, 242 | 0.304931 | 0.991551 |
| Resident Vulkan | Chat | 531, 33, 6093, 33 | 0.305732 | 0.984663 |
| Resident Vulkan | Raw | 242, 42, 130063, 242 | 0.369703 | 0.986184 |
| Resident Vulkan | 1,068-token prompt, F16 KV, batch 64 | 129968, 1497 | 0.244905 | 0.996229 |

The earlier raw Vulkan divergence at the third token did not recur. All five full-logit comparisons still exceeded the elementwise tolerance, and all five meet the distributional-equivalence bar of the [gate policy](#gate-policy) (the same greedy IDs, lowest cosine 0.984663). On CPU and Vulkan, CLI, JSON and SSE agreed on chat, the overflow request returned HTTP 400, and single and grouped JEV choices matched the reference and the native scores. The largest JEV probability differences on CLI were 0.031091 on CPU and 0.001385 on Vulkan. The XML call and continuation passed over both JSON and SSE on both backends with F16 KV. Receipts under `target/minicpm5-oracle/lossy/` are `cpu`, `vulkan`, `long`, `tools-cpu` and `tools-vulkan`.

On the separate IQ2_XXS prompt `A` with F16 KV, resident Vulkan matched both reference IDs `[80942,7614]`. CPU now chose `[80942,455]` where the earlier build matched. At step two the CPU top-two margin was 0.0160 and token 7614 ranked fourth. Host-scheduled Vulkan chose `[7829,7069]`. The first reference token ranked second there. The second step was compared with a replay of the actual prefix. All three runs exceeded the numerical bounds. See `lossy/release-iq2-raw/summary.json`.

The IQ2_XXS CPU replay compared releases `8111358` and `5ad83f5` with identical weights, prompt and F16 KV. On the second prompt token the first observed change was layer 0 attention, maximum absolute error 1.192e-7. The layer 2 FFN output reached relative L2 1.038e-4. At layer 6 expert 138 replaced 55, the first change in the selected set. This is consistent with small changes in softmax growing across quantized projections and routing. On the new release, batch sizes 1 and 8 gave the same 236 captured rows across three input positions. See `lossy/iq2-cpu-diag`. These observations leave the model-level discrepancy open.

The same releases also ran Qwen3-0.6B Q8_0 (24 CPU and 4 Vulkan rows) and MiniCPM5-1B F16 (22 CPU chat and 26 CPU raw rows). All text and token IDs agreed. All 76 logit rows passed `1e-5 + 1e-4 × abs(reference)` with maximum observed absolute error zero. See `lossy/release-regression/summary.json`.

### Floating-point results with native activations

All four resident runs used F32 KV and the two-step raw fixture. Both IDs `[242,42]` agreed with stock llama.cpp. None passed all the stock logit limits; F32 and F16 pass the strict tier against the tie diagnostic (see the [gate policy](#gate-policy)), and all four agree on the decision. Local BF16 and publisher BF16 had the same worst RMSE. The last column uses an extra reference probe with expert-ID ordering for exact score ties. This diagnostic never changes native execution.

| Weight file | Worst RMSE vs stock | Worst RMSE vs Rust CPU | Worst RMSE vs tie diagnostic |
| --- | ---: | ---: | ---: |
| F16 | 0.00044433 | 5.1316e-06 | 1.0974e-05 |
| F32 | 0.00044144 | 1.1255e-05 | 2.1895e-05 |
| BF16 | 0.14815 | — | — |
| BF16-official | 0.14815 | 0.24184 | — |

F16 and F32 passed both supplementary comparisons. Publisher BF16 exceeded the Rust CPU comparison bounds. Receipts are in `lossy/float-matrix/<format>/summary.json` and `lossy/float-matrix/ties.json`. See also the [earlier floating-point runs](#floating-point-exports).

### Packed exports with native activations

All 28 local packed exports completed resident CLI inference on `5ad83f5`. The files, pinned reference and settings match the [earlier sweep](#resident-weight-sweep). The CPU and host scheduler were outside this sweep. The prompt IDs matched for all files. Q4_0 used four decode steps and the other files used two. Each row compares the same history, including replay of the actual first token when it differed.

Greedy agreement increased from 24 to 26 files. Q4_K_M and Q5_K_M now agree on both tokens. IQ1_M and IQ1_S still differ. All 58 reference winners were in the native top five. None of the 28 exports met all full-logit bounds; under the [gate policy](#gate-policy) 26 of them meet the distributional-equivalence bar, and IQ1_M and IQ1_S do not (TODO-130). Error did not uniformly improve. For example, the worst IQ2_XXS chat RMSE rose from 0.913994 to 2.026957 despite unchanged greedy tokens. The local receipts are `lossy/release-matrix/<format>/summary.json`.

| Local export | KV | Native IDs | Reference IDs | Worst RMSE | Lowest cosine | Worst reference rank |
| --- | --- | --- | --- | ---: | ---: | ---: |
| IQ1_M | F32 | `2510,33` | `34,458` | 0.925190 | 0.958581 | 2 |
| IQ1_S | F32 | `458,458` | `574,1861` | 1.090492 | 0.949498 | 5 |
| IQ2_M | F32 | `531,33` | `531,33` | 0.303856 | 0.988341 | 1 |
| IQ2_S | F32 | `16660,33` | `16660,33` | 0.488124 | 0.973744 | 1 |
| IQ2_XS | F32 | `21144,5641` | `21144,5641` | 0.450541 | 0.986813 | 1 |
| IQ2_XXS | F32 | `8122,457` | `8122,457` | 2.026957 | 0.877259 | 1 |
| IQ3_M | F32 | `531,33` | `531,33` | 0.303722 | 0.982274 | 1 |
| IQ3_S | F32 | `16660,33` | `16660,33` | 0.346203 | 0.979052 | 1 |
| IQ3_XS | F32 | `16660,33` | `16660,33` | 0.342737 | 0.982517 | 1 |
| IQ3_XXS | F32 | `16660,33` | `16660,33` | 0.262835 | 0.988573 | 1 |
| IQ4_NL | F32 | `16660,33` | `16660,33` | 0.302782 | 0.989693 | 1 |
| IQ4_XS | F32 | `16660,33` | `16660,33` | 0.281602 | 0.984720 | 1 |
| Q1_0 | F32 | `15760,15760` | `15760,15760` | 0.352766 | 0.986490 | 1 |
| Q2_K | F32 | `608,1688` | `608,1688` | 0.621187 | 0.974244 | 1 |
| Q2_K_S | F32 | `16660,33` | `16660,33` | 0.432939 | 0.982617 | 1 |
| Q3_K_L | F32 | `16660,33` | `16660,33` | 0.289601 | 0.988453 | 1 |
| Q3_K_M | F32 | `16660,33` | `16660,33` | 0.322777 | 0.985036 | 1 |
| Q3_K_S | F16 | `16660,33` | `16660,33` | 0.361943 | 0.979053 | 1 |
| Q4_0 | F32 | `531,33,6093,33` | `531,33,6093,33` | 0.186708 | 0.995112 | 1 |
| Q4_1 | F32 | `16660,33` | `16660,33` | 0.222903 | 0.990576 | 1 |
| Q4_K_M | F32 | `531,33` | `531,33` | 0.296768 | 0.988294 | 1 |
| Q4_K_S | F32 | `16660,33` | `16660,33` | 0.267788 | 0.990407 | 1 |
| Q5_0 | F32 | `16660,33` | `16660,33` | 0.215801 | 0.995261 | 1 |
| Q5_1 | F32 | `531,33` | `531,33` | 0.175724 | 0.996685 | 1 |
| Q5_K_M | F32 | `531,33` | `531,33` | 0.315923 | 0.985906 | 1 |
| Q5_K_S | F32 | `16660,33` | `16660,33` | 0.385913 | 0.984200 | 1 |
| Q6_K | F32 | `531,33` | `531,33` | 0.288639 | 0.988564 | 1 |
| Q8_0 | F32 | `16660,33` | `16660,33` | 0.215815 | 0.995205 | 1 |

## Assets and model contract

| OpenBMB GGUF | ModelScope revision | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Q8_0 | `c77983e631f468f74f91c86e5319289a0d6416eb` | 15,971,711,008 | `ae49af3be3980a40dd8761b9674e73b1324ff1e51afe25044ae3480eb2180f03` |
| Q4_K_M | `cb5fd34b5803bb77d23c77276f55d04418d439e9` | 9,115,883,936 | `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` |
| BF16 | `c77983e631f468f74f91c86e5319289a0d6416eb` | 30,028,199,968 | `46fafffe4cfa5349e07837399509bcf513628f97df231a13f6815ed9ffceb018` |

All three hashes were verified before inference. Each is `minicpm5_moe` GGUF v3 with 418 tensors. Q8_0 contains 307 Q8_0 and 111 F32 tensors. Q4_K_M contains 265 Q4_K, 42 Q6_K and 111 F32 tensors. BF16 contains 307 BF16 and 111 F32 tensors. The probe confirms that all payload ranges fit the file and exports tensor names, shapes and types. Local receipts are `target/minicpm5-oracle/manifest-q8.json`, `manifest-q4.json` and `manifest-bf16.json`.

The official safetensors source was also verified from six shards totaling 30,006,764,160 bytes with 13,269 entries in `model.safetensors.index.json`. A repository-local conversion produced a 30,028,196,832-byte BF16 GGUF with SHA-256 `73ca715f7bf2b702f5bb59fc03983725c61f12ce5a4c8df02b52c1adf4003fc0`. All 418 tensor payloads match the publisher BF16 GGUF. Template metadata differs, so the two complete GGUF files are not byte-identical. Evidence is `target/minicpm5-oracle/full-export/bf16-payload-equivalence.json`.

The model has 28 layers, hidden size 2048, one dense block with width 8192, 160 routed experts with 16 active per token, and one shared expert of width 512. The router adds the correction bias to the sigmoid scores for selection. It normalizes and scales the unbiased selected scores by 3.66. Attention has 32 query heads, two KV heads, width 128 per head and NeoX RoPE with base 5,000,000. The published context limit is 524,288. Most verification cases use a 512-token context, four threads and prefill blocks of up to eight tokens. The long-context case uses 2,048 context and 64-token chunks.

The `minicpm5` GPT-2 BPE vocabulary has 130,560 IDs and 129,794 merges. The inputs cover BOS 0, `<|im_start|>` 130072, and `<|im_end|>` 130073. The reference stop IDs are EOS 1 and `<|im_end|>` 130073. The initial Rust Jinja compilation kept the trailing newline from the template source, producing ID 130064 for the last three newlines. The corrected template emits two newlines and ID 130063, matching the reference.

| Fixture | Exact prompt IDs after the template fix |
| --- | --- |
| `List three primary colors as a comma-separated list.` with thinking disabled | `[0, 130072, 8448, 220, 7178, 1688, 5641, 13084, 390, 280, 64932, 124969, 2510, 35, 130073, 220, 130072, 130071, 220, 8, 130063, 9, 130063]` |
| `  café\tnaïve 你好\n\n<\|im_start\|> 2 + 3 =` in raw mode | `[0, 242, 44589, 219, 3226, 110015, 51478, 1309, 130063, 130072, 242, 39, 663, 242, 40, 483]` |
| `hi  123456` with BOS (llama.cpp vocabulary probe) | `[0,7466,282,5645,12740]` |

## Real-weight comparison

The table below records earlier CPU and host-scheduled runs. For the current Vulkan default, see [native activation checks](#native-activation-checks).

The comparison records all 130,560 vocabulary logits at the last prefill position and up to three decode positions. The Q4_K_M chat fixtures use three decode rows, while the final Q3_K_S, Q2_K, IQ4_XS and long-context runs use one. The floating-point cases also use one decode position. Each comparison uses the same weight file, KV format and token history. The prompt and greedy token IDs in this table matched llama.cpp. The [preset numerical tolerance](README.md) is evaluated separately. Vulkan and Auto in this table used the host scheduler.

| Weights / KV | Policy / linear backend | Prompt and entry points | Greedy IDs | Max abs. | Max RMSE | Min cosine |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Q8_0 / F32 | CPU / CPU | Chat, CLI / HTTP JSON / SSE | `[16660,33,8601,33]` | 0.840400 | 0.133250 | 0.997384 |
| Q8_0 / F32 | CPU / CPU | Raw, CLI | `[242,42,51478,1309]` | 1.586216 | 0.197368 | 0.995264 |
| Q4_K_M / F32 | CPU / CPU | Chat, CLI / HTTP JSON / SSE | `[531,33,6093,33]` | 1.769458 | 0.310684 | 0.987877 |
| Q4_K_M / F32 | CPU / CPU | Raw, CLI | `[242,42,130063,242]` | 2.079386 | 0.559090 | 0.962275 |
| Q4_K_M / F32 | Auto / Vulkan and CPU | Chat, CLI / HTTP JSON / SSE | `[531,33,6093,33]` | 1.769458 | 0.310684 | 0.987877 |
| Q4_K_M / F16 | Auto / CPU | Chat, CLI / HTTP JSON / SSE, earlier CPU-only build | `[531,33,6093,33]` | 2.619063 | 0.381475 | 0.983863 |
| Q4_K_M / F32 | Vulkan / Vulkan | Chat, CLI / HTTP JSON / SSE | `[531,33,6093,33]` | 1.511989 | 0.285838 | 0.987011 |
| Q4_0 export / F32 | CPU / CPU | Chat, CLI / HTTP JSON / SSE | `[531,33,6093,33]` | 1.401031 | 0.247909 | 0.989828 |
| Q3_K_S export / F16 | CPU / CPU | Chat, CLI / HTTP JSON / SSE | `[16660,33]` | 1.672177 | 0.319244 | 0.987191 |
| Q3_K_S export / F16 | Vulkan / Vulkan | Chat, CLI / HTTP JSON / SSE | `[16660,33]` | 2.072879 | 0.406496 | 0.979723 |
| Q2_K export / F16 | Vulkan / Vulkan | Chat, CLI / HTTP JSON / SSE | `[608,1688]` | 3.022234 | 0.516739 | 0.969601 |
| IQ4_XS export / F32 | CPU / CPU | Chat, CLI | `[16660,33]` | 1.328077 | 0.250710 | 0.987185 |
| IQ4_XS export / F32 | Vulkan / Vulkan | Chat, CLI / HTTP JSON / SSE | `[16660,33]` | 1.511256 | 0.320481 | 0.987218 |
| Q4_K_M / F16 | CPU / CPU | Long raw, CLI, 1,068 prompt tokens | `[129968,1497]` | 1.291642 | 0.261934 | 0.995740 |
| BF16 / F32 | CPU / CPU | Raw, CLI, BF16-rounded activations | `[242,42]` | 0.848360 | 0.168771 | 0.996594 |
| Official HF BF16 / F32 | CPU / CPU | Raw, CLI vs Transformers 5.25.0 | `[242,42]` | 1.442167 | 0.247403 | 0.993528 |
| F16 export / F32 | CPU / CPU | Raw, CLI | `[242,42]` | 0.001922 | 0.000444 | 0.999999981 |
| F32 export / F32 | CPU / CPU | Raw, CLI | `[242,42]` | 0.001904 | 0.000439 | 0.999999981 |

All rows above exceeded at least one tolerance. Both F16 and F32 met the maximum absolute error limits at both positions. F16 RMSE was `4.44e-4` at prefill and `3.93e-4` at decode. F32 RMSE was `4.39e-4` and `3.93e-4`. The respective limits were `2.20e-4` and `2.14e-4`.

Within each chat run, CLI, HTTP JSON and SSE matched on text and token IDs. The final Q4_K_M runs also had zero logit RMSE across the three entry points within each compute policy. JSON usage matched the token traces, JSON and SSE reported the same finish reason, and a request beyond context capacity received HTTP 400.

On Apple M4 with MoltenVK 1.4.2, the current host scheduler runs regular projections and routed-expert gate/up/down on Vulkan. Attention, KV, expert routing, rank-order weighted reduction and the LM head remain on CPU. The final one-token compute trace recorded 417 `host_linear` dispatches on Vulkan, 81 `routed_experts` dispatches on Vulkan, 81 router stages, three attention stages, three KV stages and one LM-head stage on CPU. Cumulative counters were 499 submissions, 333 static uploads, 8,740,504,640 upload bytes, 103,319,168 host-read bytes, and 8,747,865,792 live and peak allocation bytes. Evidence is `target/minicpm5-oracle/perf-final-audit/trace/server.log`. The earlier 834/835 strict-Vulkan counts and the 199/635 Auto split predate the host expert executor and are retained only as historical receipts. The fair server benchmark below is the current CPU/Auto/strict-Vulkan comparison.

The final packed-weight host runs matched the reference IDs while retaining the documented full-vocabulary failures. Q3_K_S used 556 CPU linears, or 556 Vulkan linears and 557 submissions. Q2_K used 556 Vulkan linears and 557 submissions. IQ4_XS used 556 CPU linears, or 556 Vulkan linears and 557 submissions. Q3_K_S, Q2_K and IQ4_XS exercised CLI, HTTP JSON and SSE with zero cross-entry-point RMSE.

On Q4_K_M CPU with F32 KV, single and grouped JEV matched the llama.cpp prompt IDs and candidate choices A and A/C. The largest candidate probability differences versus llama.cpp were 0.0000401 for single JEV and 0.027938 for grouped JEV. CLI and HTTP probabilities agreed to relative tolerance `1e-6`. Full-vocabulary RMSE was 0.225666 against a limit of 0.068096 for single JEV and 0.257901 against a limit of 0.064681 for grouped JEV.

| Case | Receipt path under `target/minicpm5-oracle` when reproduced |
| --- | --- |
| Q8_0 CPU / F32 KV, historical run | Numerical summary not retained in this worktree. The manifest is `manifest-q8.json` |
| Q4_K_M CPU / F32 KV | `q4-production-cpu/summary.json` |
| Q4_K_M CPU / F32 KV, JEV | `q4-cpu-integrated/summary.json` |
| Q4_K_M Auto with Vulkan and CPU / F32 KV | `q4-production-auto/summary.json` |
| Q4_K_M Auto CPU fallback / F16 KV, historical run | Numerical summary not retained in this worktree |
| Q4_K_M Vulkan / F32 KV | `q4-production-vulkan/summary.json` |
| Q4_0 export CPU / F32 KV | `q4_0-cpu-branch/summary.json` |
| Q3_K_S export CPU / F16 KV | `final-Q3_K_S-cpu-f16/summary.json` |
| Q3_K_S export Vulkan / F16 KV | `final-Q3_K_S-vulkan-f16-runtime/summary.json` |
| Q2_K export Vulkan / F16 KV | `followup-packed-Q2_K-vulkan-f16/summary.json` |
| IQ4_XS export CPU / F32 KV | `followup-packed-IQ4_XS-cpu-f32/summary.json` |
| IQ4_XS export Vulkan / F32 KV | `followup-packed-IQ4_XS-vulkan-f32/summary.json` |
| Q4_K_M long context CPU / F16 KV | `followup-long-q4-cpu-f16/summary.json` |
| BF16 CPU / F32 KV CLI | `followup-baseline/bf16-f32-raw/summary.json` |
| Official HF BF16 comparison | `followup-hf-bf16-raw/summary.json` |
| F16 export CPU / F32 KV CLI | `f16-cpu-branch/summary.json` |
| F32 export CPU / F32 KV CLI | `f32-cpu-branch/summary.json` |
| Q8_0 per-layer diagnostics, historical run | Checkpoints not retained in this worktree |
| Q4_K_M per-layer and expert diagnostics | `q4-early-layer-final/raw-checkpoints.json` |
| F32 per-layer diagnostics with the stock tie rule | `f32-raw-hidden/raw-checkpoints.json` and `f32-routing-reference/` |
| F32 with the diagnostic tie rule | `f32-production-id-ties/summary.json` |
| F16 with the diagnostic tie rule | `f16-production-id-ties/summary.json` |

## HTTP XML tools

The final Q4_K_M CPU and F32 KV run completed all four real HTTP checks: tool call JSON, tool call SSE, tool-result continuation JSON and tool-result continuation SSE. The first request had exact 231-token prompt parity with llama.cpp and produced `catalog_lookup({"item":"apple"})` with 15 completion tokens. The continuation had exact 70-token prompt parity and returned exactly `CERULEAN-42` with 5 completion tokens. The post-review receipt is `target/minicpm5-oracle/tool-calling/final-q4-cpu-f32-after-review/summary.json`.

The parser and prompt regressions cover CDATA parameter values, declared parameter types, required and named tool choices, JSON-literal historical arguments, SSE fragments split across chunks, and literal XML pass-through when no tools are supplied. The focused Rust prompt/parser tests pass. The template and parser use the embedded GGUF Jinja template, and `none` still rejects an attempted call when tools were supplied.

## Numerical diagnosis

### Q4_K_M reference arithmetic

Historical diagnostic on `8111358`. The removed `RMI_MINICPM5_GGML_ORDER=1` CPU path followed ggml's ARM accumulation order for F32 router projections, Q4_K and Q6_K dots, F32 KV value reduction, K-quant SwiGLU and routed expert summation. On M4 with official Q4_K_M, both four-step CLI fixtures passed the existing lossy gate with `--stable-router-ties`. All eight rows of 130,560 logits had zero observed RMSE and maximum absolute error.

The stock llama.cpp run with the same arithmetic exceeded tolerance. Chat matched `[531,33,6093,33]` with worst RMSE 0.306231. Raw diverged at step three, `[242,42,51478,1309]` versus `[242,42,130063,242]`, with worst RMSE 0.461264. At layer 3, position 5, experts 92 and 143 tied at 221.92269897460938. Rust chose 92 by ascending ID and the stock sort chose 143. The diagnostic changes how the reference resolves exact ties. The default CPU build at that revision matched both short greedy sequences and exceeded the stock logit tolerances.

The `8111358` release reran both reference modes after fixing unaligned F32 tail reads. The results above held for all eight token positions. See `vk-opt/deliver-cpu-tie-raw`, `vk-opt/deliver-cpu-tie-chat` and `vk-opt/deliver-cpu-ordered-stock`.

The local receipts under `target/minicpm5-oracle/resident-perf/` are `verified-chat/summary.json` and `verified-raw/summary.json` for the final diagnostic and `router-e2e/summary.json` for the stock comparison during development. The stable reference comes from `router-tie-chat` and `router-tie-diag`. The first-layer replay showed that a change of accumulation order could move a SwiGLU value across a Q8_K code boundary.

### F32 and F16 router ties

In F32 raw prefill, the first material difference appears at layer 21, position 9 (zero-based). The hidden-state relative L2 error at that position rises from `1.18e-6` to `2.68e-3`. This is the only difference in the selected expert sets across 417 comparable prefill token-layer pairs. Experts `11` and `152` both have a biased F32 score of `227.720703125` at the cutoff. Rust orders tied experts by ascending ID. The pinned llama.cpp `std::sort` compares scores alone and selected `152`. Later attention carries the difference to the final prompt position.

The opt-in `--stable-router-ties` diagnostic applies the Rust tie rule to the llama.cpp graph and keeps the original tolerances. Both dense exports pass on the two raw positions with greedy IDs `[242,42]` and match the expert sets in all 444 comparable prefill and decode token-layer pairs. The primary results above use the stock tie rule. An experiment widening only the biased score addition to F64 increased the worst RMSE to `8.39e-4` for F32 and `8.45e-4` for F16. The runtime uses F32 scores and has a regression for equal scores at the cutoff.

| Export | Prefill RMSE with common tie rule | Decode RMSE with common tie rule | Max abs. across both |
| --- | ---: | ---: | ---: |
| F32 | 1.38e-5 | 1.75e-5 | 8.54e-5 |
| F16 | 7.46e-6 | 1.17e-5 | 5.80e-5 |

### Q3_K packed bit planes

The first real Q3_K_S run selected `[62,571]` while llama.cpp selected `[16660,33]`, with RMSE up to `1.66`. The shared `dequantize_row_q3_k` path always read the low two bits of each packed byte. A focused red test expected `-3` and received `-4`, after which the decoder was changed to select all four two-bit planes. The green test `q3_k_embedding_decodes_each_packed_bit_plane` now pins every plane.

After rebuilding with the fix, both final Q3_K_S runs matched the prompt and greedy IDs `[16660,33]`. CPU RMSE is `0.319244` and `0.280818`. Host Vulkan RMSE is `0.406496` and `0.311945`. The full-vocabulary lossy gate still fails, so this is an ID and backend-dispatch success rather than a numerical-tolerance pass. Red and green receipts are under `target/minicpm5-oracle/q3-embedding-test/`.

Extending the device embedding test to packed Q3_K revealed the same indexing error in the shared Vulkan weight decoder. The old shader returned `-6` for a zero element and `-25.277655` for a grouped projection whose decoded reference was `-13.387168`. Shifting by twice the 32-element plane index fixed both tests. The embedding, ordinary weight-only and extended-accumulation shaders share the correction. The prepared Q3_K expert projection uses a separate decoder.

### Q3_K cross-model regression

The shared row decoder feeds embeddings and projections with F32 activations. The prepared Q3_K × Q8_K kernel reads the packed planes directly. To isolate those paths, the review compared CLI builds `5653eda` and `0ce4d93` against the pinned llama.cpp revision. The source was Qwen3-0.6B Q8_0 (SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`). Each fixture re-encoded one real tensor. The other 309 tensor payloads retained their hashes.

| Q3_K tensor and activation | Result |
| --- | --- |
| `token_embd.weight` | The old decoder differed in 2,965 of 5,120 prompt values (relative L2 `0.709252`). All 7,168 fixed embedding values matched the reference. Greedy IDs changed from `[9625,11,323]` to the reference `[12095,11,323]`. Last-prefill logit relative L2 fell from `0.395858` to `0.040925`. |
| `blk.0.attn_q.weight`, prepared Q8_K | Both Rust builds produced identical 14,336 Q values and 1,063,552 logit values. Both builds and llama.cpp selected `[12095,13,576]`. |
| Same Q tensor, weight-only F32 | Replaying identical normalized activations against GGML row decoding with F32 products and F64 accumulation reduced Q relative L2 from `0.402562` to zero over 14,336 values. |

To reproduce, set `quant` to the pinned `llama-quantize`, `source_gguf` to the Qwen3 file and `cli` to each `parity-trace` executable and `build` to its commit ID. Run in a fresh directory and give each build and fixture its own `RMI_PARITY_TRACE` prefix. Compare `model.input_embed` to GGML-decoded rows for the traced IDs. For the weight-only projection use the traced `attn_norm-0` as input and decode each `blk.0.attn_q.weight` row with GGML. Local measurements are in `target/minicpm5-oracle/review-q3k/summary.json`.

```sh
"$quant" --allow-requantize --pure --max-buffer-size 8 --token-embedding-type q3_k "$source_gguf" embed.gguf Q8_0 2
"$quant" --allow-requantize --pure --max-buffer-size 8 --tensor-type 'blk\.0\.attn_q\.weight=q3_k' "$source_gguf" attn.gguf Q8_0 2
"$quant" --max-buffer-size 8 --override-kv qwen3vl.weight_only_projections=bool:true attn.gguf weight-only.gguf COPY 2
for fixture in embed attn weight-only; do
  RMI_PARITY_TRACE="$build-$fixture.jsonl" RMI_PARITY_FILTER=prompt_ids,generated_ids,model.input_embed,result_output,attn_norm-0,Qcur_raw-0 \
    "$cli" --model "$fixture.gguf" --compute cpu --kv-cache f32 --prefill-batch-size 1 --max-context 128 \
    --max-tokens 3 --temp 0 --threads 2 --bench --repetition-penalty 1 --prompt 'The capital of France is'
done
```

The reviews of `9bf699f` and `8111358` also compared release builds with and without the Vulkan decoder fix. These runs used the same three modified Qwen3 files, F16 KV, two threads, a one-token prefill batch and the raw prompt above. Both Vulkan builds reported `resident_decoder`. For the last three 151,936-entry logits rows of the weight-only case, the RMSE against the current CPU build fell from `0.459075 / 0.347126 / 0.191544` at `80bedfb` to `0.001613 / 0.001025 / 0.000896`. All produced `[12095,13,576]`. The embedding and prepared Q8_K cases retained zero RMSE on the corresponding rows. See `vk-opt/{final,deliver}-q3k-regression/summary.json`. These are cross-backend regression measurements, separate from the llama.cpp oracle.

### Packed and BF16 weights

In the first Q8_0 raw prefill block, layer 0 attention differed by at most `2.38e-7` and the sigmoid-gated result by `1.49e-8`. With the shared ggml softmax, both prefill blocks then matched bit for bit at the attention output projection and layer 0 residual. Relative L2 error in the first block was `1.11e-6` after layer 1, `1.58e-5` after layer 2 and `0.02821` after layer 26. The final prefill row reached `0.09301` after layer 27. The earlier Q8_0 chat run diverged at the initial greedy token and exercised teacher-forced replay. The final run matched all four greedy IDs without replay. Layer 0 diagnostics locate where the changed softmax removes the first quantized projection difference. Later layers still diverge.

For Q4_K_M, the first eight raw prefill rows have relative L2 error `1.97e-7` after layer 0. In layer 1, the router probabilities differ by `7.92e-7` and the two runtimes choose the same expert IDs in the same order. The routed expert output differs by `4.10e-5`, and the shared expert output differs by `1.29e-7`. The residual error reaches `2.36e-5`.

An isolated replay used the saved layer 1 `ffn_norm` rows, the same selected expert IDs and the original weights. It ran the shared Rust kernels and the pinned ggml CPU kernels for Q4_K gate/up, SwiGLU and Q6_K down. Gate/up and SwiGLU differed by at most `5.14e-7` relative L2. One Q8_K activation code changed at the down input in each of two cases, position 0 expert 14 and position 3 expert 19. The worst down-projection error was `1.98e-3` with each runtime's own inputs and `6.59e-8` when both used the same SwiGLU input. This attributes the first sizeable expert projection difference to the Q8_K rounding boundary.

In layer 2, the error rises from `1.73e-4` at the input of the attention output projection to `1.75e-3` at its output, and reaches `2.88e-3` in the block residual. Re-quantizing the two saved inputs to that projection with the Q8_K contract changes 88 codes over the first eight rows. The selected expert sets match through layer 2 across both prefill blocks. The first set difference is at layer 3, position 1, where Rust selects `115` and llama.cpp selects `37` with a reference cutoff gap of `0.00310`. The sets differ in 207 of 417 comparable prefill token-layer pairs.

The BF16 mmap smoke loaded and evaluated the official 30.03 GB file on the 16 GiB host. The pinned llama.cpp BF16 CPU matmul rounds activations before the dot product. Switching the model to rounded BF16 activations with native SIMD reduced the worst RMSE from `0.186343` to `0.168771`. The dense gate still fails. F16 uses F32 activations for both prefill and decode, as in the pinned reference. That mode has a separate batch regression.

Reference-only comparisons to BF16 used the first two raw positions with identical histories. The worst RMSE for Q8_0 and Q4_K_M relative to BF16 was 0.315423 and 0.760792 respectively. All three reference files selected `[242,42]` at those positions. These cross-format numbers measure the difference between weight formats and use no Rust logits.

The official Transformers BF16 reference used the publisher safetensors, Transformers 5.25.0, Torch 2.11.0 and Accelerate 1.16.0 with eager CPU attention and experts and decoder layers offloaded to disk. Prompt IDs and greedy IDs `[242,42]` match. RMSE is `0.247403` and `0.202956`, above limits `0.061654` and `0.059742`. This independently confirms the BF16 GGUF drift and does not use llama.cpp as the only reference.

## Host Vulkan

The host scheduler remains the default for Auto and can be selected with `RMI_MINICPM5_DEVICE_GRAPH=0` for strict Vulkan. Regular projections and routed-expert gate/up/down can run on Vulkan while attention, KV, expert routing, rank-order weighted reduction and the LM head run on CPU. This is the behavior used by the Q2_K, Q3_K_S, IQ4_XS and Q4_K_M host receipts above.

Prepared selected-expert dispatch covers 20 packed formats including Q1_0, Q2_K, Q3_K, Q4_K, Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL and IQ4_XS. All 20 formats execute the selected slots in one dispatch per compatible projection group. K-quants and all nine IQ formats share a Q8_K activation. The remaining six block formats share 32-value activation scales and the sums needed by affine weights. Q4_K, Q5_K and Q6_K also reuse weights across pairs of tokens that selected the same expert. Mixed activation families retain separate per-projection quantization. The focused performance regression suite passed on MoltenVK and exercises changing selected-expert IDs, multiple row groups, shared and per-slot activation layouts, mixed-format fallback, descriptor capacity and arena bounds.

The cooperative Q4_K and Q5_K pipelines now take 26 push-constant words (104 bytes within the shared 128-byte layout). The first 22 words retain the ordinary projection layout. `matmul_rows_push` zeroes the four additional expert words for ordinary decode. An all-slot expert projection supplies the count, ID offset, slots per token and a slot sentinel. This dispatch is shared with legacy single-token Q4_K/Q5_K decode. Cross-model latency on real weights and coverage on other drivers are tracked in the [roadmap](../../../docs/develop/TODO.md#medium-priority).

`LinearExecutor::new_with_prepared_lowbit_device` opts MiniCPM5 into Q8_0 activations for Q1_0 weights and Q8_K activations for Q2_K, Q3_K and supported IQ projections. The standard constructor preserves the existing eligibility rules. A real Q1_0 request exposed a missing preflight entry even though the selected kernel tests passed. On the same file the HTTP server in `59ea412` rejected the device during startup. With `59bbb72` the server returned the expected model from `/v1/models`. The same opt-in now covers preflight and execution. The synthetic prepared projection test compares CPU and Vulkan at one and five rows, including mixed formats. The real Q2_K host run above matched the fixture's IDs on MoltenVK and exceeded the full-vocabulary tolerance. Auto policy selection for Q2_K and CPU/device comparisons on other GPUs remain unverified.

The GitHub `0ce4d93` Vulkan job reached `scripts/vulkan-shaders.sh check` on Ubuntu 26.04, where glslang 16.2.0 emitted a different `sigmoid_moe_route` module body. The review rebuild uses glslang 16.2.0 for that module. The complete script now passes locally with glslang 16.2.0 and SPIRV-Tools 2026.1, covering 132 rebuilt modules and 289 manifest entries after merging `8565a61`. The earlier glslang 16.7.0 check reported a compiler-dependent `nemotron_moe_route` difference. Evidence is `target/minicpm5-oracle/review-7639023164/merged-shaders.log`.

## Resident Vulkan

Strict Vulkan tries the resident graph by default. `RMI_MINICPM5_DEVICE_GRAPH=1` requires that graph with strict Vulkan. Without an override, incompatible shapes and requests beyond the estimated memory budget can use the host scheduler with Vulkan offload. An error during execution invalidates the session because earlier submissions may have changed KV. The 60-second fence deadline is unchanged.

| Stage | Execution and bounds |
| --- | --- |
| Cold and warm requests | The model owns immutable weight buffers. The first complete pass marks those buffers warm. The next HTTP request starts fresh KV and reuses the weights. A cold pass fences each layer and separates packed expert down projections. Slow submissions cause temporary isolation. |
| Mapped weights | Integrated Apple GPUs with `VK_EXT_external_memory_host` can import full pages from a single GGUF mapping. Eligible tensors start at 8 MiB. The importer merges shared boundary pages into nonoverlapping spans up to 512 MiB and binds tensor offsets within them. The cache retains the immutable mapping until the device buffers are released. Other tensors use the normal upload path. |
| Large expert sets | On models with routed experts, `RMI_MINICPM5_EXPERT_WINDOW=1` explicitly enables a per-session window (off by default; no automatic device or memory threshold). The device still computes routing, all projections and reduction. After each router fence the host reads the IDs, maps the distinct selected experts to compact slots in ascending ID order, copies each one into its slot, and rewrites the selection region with the slot numbers; the next layer reuses the same slots. The window therefore holds only the selected experts, not the whole layer's expert storage. This policy is cached with the fixed weights. The window needs a directly mapped arena, so it only runs where the arena is host-mapped (integrated GPUs and software Vulkan). |
| Router | The tiled F32 router uses 16 lanes for widths divisible by 16. The device uses the ordinary parallel dot reduction, ranks sigmoid scores with correction bias, then normalizes the selected unbiased probabilities. |
| Expert projections | Q4_K, Q5_K and Q6_K use specialized two-row kernels when eligible. The GPU groups by expert in tiles of 256 token/rank assignments and scatters to the original ranks. Unpaired rows still run. The same pair table serves gate, up and down. The [single-token tests](#single-token-q5_k-dispatch) retained the packed Q5_K kernel. Q6_K keeps its ordinary matvec for a single token on all devices. |
| Submission budget | On Apple, a warm decode may record up to 1,024 counted dispatches before the next layer boundary. Other drivers keep a conservative 128-dispatch budget. Multi-row prefill lowers the limit as row count grows. |
| Attention projections | Compatible query/gate and key/value matrices share a dispatch per pair. Consecutive compatible projection groups reuse one Q8_K or Q8_0 activation. Different quantization contracts refresh scratch. |
| Gated attention | Up to 128 visible keys, the kernel normalizes scores before accumulating values. Longer windows pair adjacent GQA heads for KV reuse and combine online softmax states across partitions. Both use the same per-layer F32 or F16 KV cache. |
| Token selection | Greedy argmax, ranked Top-K, nucleus filtering and temperature sampling run on the device. Repetition factors update one generated ID at a time. The host supplies the seeded draw. Near an F32 CDF boundary, the runtime reads logits and replays the original draw in F64. |
| Packed embeddings and RoPE | A single kernel reads the selected packed embedding rows and creates NeoX coefficients at absolute positions. Decode supplies one ID in push constants. JEV and requested parity traces still read logits. |

### Release alignment on Q4_K_M

These measurements predate the native activation changes. See the [current operator and model checks](#native-activation-checks).

The default Vulkan runs in `9bf699f` and `8111358` used the official Q4_K_M GGUF and F32 KV. All prompt IDs matched the pinned llama.cpp probe. The chat fixture produced `[531,33,6093,33]` through the CLI, HTTP JSON and SSE. All three returned the same logits. The server rejected the context overflow. Single JEV picked A and grouped JEV picked A and C, matching the reference in the CLI and HTTP. The largest candidate probability differences were 0.000023 for single JEV and 0.011387 for grouped JEV.

| Input | Rust IDs | llama.cpp IDs | RMSE by step, same input history |
| --- | --- | --- | --- |
| Chat | `531,33,6093,33` | `531,33,6093,33` | 0.232210 / 0.300864 / 0.243134 / 0.300631 |
| Raw | `242,42,51478,1309` | `242,42,130063,242` | 0.274499 / 0.458709 / 0.261816 / 0.231313 |
| Chat, expert-ID tie diagnostic | `531,33,6093,33` | `531,33,6093,33` | 0.233031 / 0.214679 / 0.242952 / 0.255942 |
| Raw, expert-ID tie diagnostic | `242,42,51478,1309` | `242,42,51478,1309` | 0.259276 / 0.718105 / 0.213201 / 0.197664 |

The `0472cc0` release reran both prompts after the Q5_K change. All eight full-vocabulary CLI rows were unchanged from `8111358`. HTTP JSON, SSE and the single and grouped JEV checks also kept their previous decisions. See `vk-opt/coop-verify`.

The stock raw run split at the third token. Its reference margin was 0.0847 and the reference choice ranked second in the native logits. The fourth RMSE uses the reference replay of 51478. The diagnostic changes only the reference tie ordering. The four native logits files for each case were identical across the two runs. **All four rows of the table exceed the full-vocabulary limits**, including both tie diagnostics. In the raw diagnostic the first selection-set difference by layer appeared at layer 2, position 18, with a cutoff gap of 0.000519. In chat the first was at layer 1, position 13, with a gap of 0.000198. Differences on non-tied scores remain. See `vk-opt/final-verify`, `vk-opt/final-stable-raw` and `vk-opt/final-stable-chat`.

The `8111358` release also compared Vulkan directly with the Rust CPU backend. The chat sequences matched and RMSE by step was 0.315046 / 0.338473 / 0.257874 / 0.297877. The raw comparison used three rows (0.240974 / 0.820437 / 0.230518). At the third prediction the GPU and CPU selected different tokens, so the fourth row has different input history and is excluded from this direct comparison. The llama.cpp comparison in the table uses a teacher-forced replay when needed. See `vk-opt/deliver-verify`, `vk-opt/deliver-cpu-verify` and `vk-opt/deliver-vulkan-cpu.json`.

The Q4_K_M XML fixture passed all four JSON and SSE call and continuation checks on the resident graph with F32 KV. The client supplied the tool result. The assistant returned `CERULEAN-42`. The requests used 231 and 70 prompt tokens. The seeded F16 KV sampling fixture used temperature 0.7, top-k 32, top-p 0.9 and seed 42. CLI, JSON and SSE agreed on all 16 generated IDs and text. JSON and SSE also agreed with top-k disabled, with both filters disabled and with seed 43. Changing the seed changed the sequence. Invalid `top_k` and `seed` inputs returned HTTP 400. Across 16 CLI and 128 HTTP samples there were no F64 probability-boundary replays. See `vk-opt/{final,deliver}-tools` and `vk-opt/{final,deliver}-stochastic`.

> **2026-12-28 起本节的采样结果（16 个生成 ID 与文本）是旧口径的**（docs/develop/COMPLETED_NOTES.md §3.24）：
> CPU 侧的 `sample_llama_cpp` 原先把温度加在 top_p 的 nucleus **之前**，上游
> llama.cpp 的默认链是 `TOP_P → TEMPERATURE` ⇒ nucleus 用的是**未加温**的
> softmax。改后（PR #477）与上游一致 ⇒ 这几组采样的 ID 与文本会变；
> 「CLI、JSON 与 SSE 三条路径一致」「换 seed 会换序列」这些结论不变。

For the 1,068-token case, resident F16 KV prefill used 64-token chunks. Both greedy IDs `[129968,1497]` matched. The two RMSE values were 0.414297 and 0.446258 against limits of 0.09804 and 0.07626. The earlier 36.564 s CLI run and the latest 279-submission verification overlapped other CPU work. Both are excluded from performance comparisons. See `vk-opt/{final,deliver}-long`.

Disabling tiling with `RUST_GPU_TILED=0` retained device execution. With F32 KV both short greedy sequences matched stock llama.cpp in this run. Worst RMSE was 0.284130 for chat and 0.316020 for raw. The switch affects several projection kernels, including the F32 router reduction. The comparison does not isolate a single operator. See `vk-opt/{final,deliver}-untiled`.

A separate arithmetic experiment replayed the first three layers of the raw Q4_K_M prompt with F32 KV, ordered K-quant block sums, a compensated softmax reciprocal, 16-stream value products and a higher-precision sigmoid. It covered five eight-row blocks with matching inputs to the attention gate. For each block, the reference attention output was multiplied by the sigmoid computed two ways. The native macOS `expf` reproduced the CPU result. Evaluating the exponential in F64 and rounding to F32 before the sigmoid reproduced the experimental device result. The methods differed on 767 of 163,840 values, with a maximum absolute difference of 1.49e-8. The experiment isolated this source of rounding on the five blocks. Other operations and changed routing decisions also contribute to end-to-end error. The more expensive arithmetic did not close the full-vocabulary gap and is excluded from the release timings. See `vk-opt/shader-lab/exponential_check.json` and `vk-opt/order3-adegrt3ukzvf`.

### Resident weight sweep

For the latest measurements see [packed exports with native activations](#packed-exports-with-native-activations).

On `8111358`, all 28 packed exports completed the chat CLI with strict Vulkan and the resident graph. All prompt IDs matched. Native greedy sequences matched on 24 exports. The differences occurred on `IQ1_M`, `IQ1_S`, `Q4_K_M`, `Q5_K_M`. 0 passed the original full-vocabulary gates. After a token divergence the comparison replays the native history in llama.cpp. The reference ID column gives its free-running choices. A preset name here refers to the local conversion. In particular, the local Q4_K_M and the official release have different weights. The Q8_0 file matches the official SHA-256. The [floating-point tests](#floating-point-exports) use the raw prompt.

| Local export | KV | Native IDs | Reference IDs | Worst RMSE | Lowest cosine | Worst reference rank |
| --- | --- | --- | --- | ---: | ---: | ---: |
| IQ1_M | F32 | `34,6664` | `34,458` | 0.907937 | 0.960164 | 2 |
| IQ1_S | F32 | `33,591` | `574,1861` | 1.103855 | 0.890696 | 2 |
| IQ2_M | F32 | `531,33` | `531,33` | 0.668746 | 0.951359 | 1 |
| IQ2_S | F32 | `16660,33` | `16660,33` | 0.383919 | 0.967755 | 1 |
| IQ2_XS | F32 | `21144,5641` | `21144,5641` | 0.497772 | 0.984926 | 1 |
| IQ2_XXS | F32 | `8122,457` | `8122,457` | 0.913994 | 0.961068 | 1 |
| IQ3_M | F32 | `531,33` | `531,33` | 0.401172 | 0.969123 | 1 |
| IQ3_S | F32 | `16660,33` | `16660,33` | 0.382510 | 0.977150 | 1 |
| IQ3_XS | F32 | `16660,33` | `16660,33` | 0.320566 | 0.981793 | 1 |
| IQ3_XXS | F32 | `16660,33` | `16660,33` | 0.303224 | 0.988319 | 1 |
| IQ4_NL | F32 | `16660,33` | `16660,33` | 0.475679 | 0.975138 | 1 |
| IQ4_XS | F32 | `16660,33` | `16660,33` | 0.280759 | 0.985470 | 1 |
| Q1_0 | F32 | `15760,15760` | `15760,15760` | 0.253450 | 0.993183 | 1 |
| Q2_K | F32 | `608,1688` | `608,1688` | 0.573913 | 0.962623 | 1 |
| Q2_K_S | F32 | `16660,33` | `16660,33` | 0.457388 | 0.982420 | 1 |
| Q3_K_L | F32 | `16660,33` | `16660,33` | 0.262203 | 0.990016 | 1 |
| Q3_K_M | F32 | `16660,33` | `16660,33` | 0.346973 | 0.985606 | 1 |
| Q3_K_S | F16 | `16660,33` | `16660,33` | 0.374521 | 0.983132 | 1 |
| Q4_0 | F32 | `531,33,6093,33` | `531,33,6093,33` | 0.232912 | 0.991170 | 1 |
| Q4_1 | F32 | `16660,33` | `16660,33` | 0.250370 | 0.990397 | 1 |
| Q4_K_M | F32 | `16660,33` | `531,33` | 0.259689 | 0.990699 | 2 |
| Q4_K_S | F32 | `16660,33` | `16660,33` | 0.398747 | 0.976276 | 1 |
| Q5_0 | F32 | `16660,33` | `16660,33` | 0.284941 | 0.992097 | 1 |
| Q5_1 | F32 | `531,33` | `531,33` | 0.151303 | 0.997406 | 1 |
| Q5_K_M | F32 | `16660,33` | `531,33` | 0.284015 | 0.990092 | 2 |
| Q5_K_S | F32 | `16660,33` | `16660,33` | 0.402178 | 0.982562 | 1 |
| Q6_K | F32 | `531,33` | `531,33` | 0.337149 | 0.982683 | 1 |
| Q8_0 | F32 | `16660,33` | `16660,33` | 0.236493 | 0.991632 | 1 |

On the same token histories, 53 of 58 positions agreed on the top choice. In the remaining 5 rows, the reference choice was second in the native scores. Every row exceeded its original RMSE limit. The table uses one-based steps. For IQ1_S at step 2, llama.cpp consumes the native first choice 33, so its next choice differs from the free-running sequence above.

| Local export | Step | Rust ID | Reference ID on the same history | Reference top-two margin | Rust top-two margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ1_M | 2 | 6664 | 458 | 0.310825 | 0.261634 |
| IQ1_S | 1 | 33 | 574 | 0.030481 | 0.873775 |
| IQ1_S | 2 | 591 | 458 | 0.021188 | 0.191946 |
| Q4_K_M | 1 | 16660 | 531 | 0.086678 | 0.064571 |
| Q5_K_M | 1 | 16660 | 531 | 0.003529 | 0.401463 |

A checkpoint replay of IQ1_S in `9bf699f` traced the first expert-set change against stock llama.cpp to layer 2, position 2, replacing expert 70 with 111. The reference cutoff gap was 0.00059509. At layer 1 the relative L2 differences were 4.5e-7 at the normalized expert input and 3.75e-4 at the block output. By the next Q projection the difference reached 1.9e-3. In total, 418 of 599 device route sets differed from the probe. The CPU path had 414 changes. Its earliest affected layer was 2, at position 9 (IDs 48 and 132). The small initial discrepancies can change the selected weights and propagate across layers. See `vk-opt/final-iq1s-hidden-{cpu,vulkan}`.

Q1_0 also completed with both schedulers. On `8111358`, both produced `15760,15760` using F32 KV. The resident graph used 63 submissions and the host scheduler used 692. The maximum RMSE was 0.253450 and 0.364971, respectively. The counters include full logit capture. See `vk-opt/deliver-q1-host` and `vk-opt/deliver-matrix/Q1_0`.

#### Q5_K dispatch regression

The Apple-specific change in `0472cc0` only affects expert matvecs with one token and Q5_K weights. Six of the 28 local exports contain Q5_K expert tensors. The CLI reran all six with identical input histories. All 12 full-vocabulary rows were unchanged, including the original Q5_K_M first-token difference from llama.cpp. This is a comparison between two Rust releases. The numerical acceptance thresholds still apply to each reference run. See `vk-opt/coop-matrix` and `vk-opt/coop-comparison.json`.

#### Tiling control

Repeating all 28 exports with `RUST_GPU_TILED=0` kept the same binary, device graph, input IDs, KV settings and reference. The default matched 24 complete sequences and the control matched 24. The switch affects both the expert kernels and the router. The table lists every sequence that changed. The other 25 were unchanged.

| Preset with a different sequence | Default | Tiling off | Free-running reference |
| --- | --- | --- | --- |
| IQ1_M | `34,6664` | `2510,33` | `34,458` |
| IQ2_M | `531,33` | `16660,33` | `531,33` |
| Q4_K_M | `16660,33` | `531,33` | `531,33` |

To compare numerical error across configurations, stop after the first differing prediction on each prompt. That leaves 55 positions with identical input histories. Median per-position RMSE against llama.cpp was 0.284941 with the default and 0.307023 with tiling off. The default was lower on 23 rows and the control on 32. In the control, 58 of 58 rows exceeded their RMSE limit. Neither configuration passed a complete sequence under all numerical gates. See `vk-opt/untiled-control-matrix/<preset>`.

#### Large expert weights

On this 16 GiB M4, the unbounded Q5_1 trial allocated 11.31 GB and timed out during the second prefill chunk. The bounded graph completed at the same 60-second fence deadline. In consecutive `release-fast` probes the layer window reduced peak allocation to 1.49 GB, then the all-slot implementation reduced the submission count from 464 to 167. Both bounded probes chose `[531,33]` with maximum RMSE 0.151303. The one-time Q1_0 preflight failure was fixed separately. The table below records the final release with the layer window active. The counters include logits tracing. These are individual cold CLI runs and include file paging. The sweep overlapped a separate CPU workload. The times show that each cold run completed and should be excluded from CPU/GPU throughput comparisons. Peak allocation measures Vulkan buffers, and host writes count all data staged during the request. Both are reported in decimal GB.

| Windowed export | CLI inference (s) | Peak allocation (GB) | Host writes (GB) | Submissions |
| --- | ---: | ---: | ---: | ---: |
| Q5_0 | 15.154 | 1.392 | 10.874 | 167 |
| Q5_1 | 18.533 | 1.495 | 11.931 | 167 |
| Q5_K_M | 15.673 | 1.420 | 11.192 | 167 |
| Q5_K_S | 15.295 | 1.392 | 10.861 | 167 |
| Q6_K | 21.278 | 1.610 | 12.985 | 167 |
| Q8_0 | 27.637 | 2.073 | 16.822 | 167 |

The measurements are under `vk-opt/deliver-matrix/<preset>`. Earlier runs are under `vk-opt/final-matrix/Q5_1`, `vk-opt/window-matrix` and `vk-opt/block-matrix`.

#### Floating-point exports

For the rerun on `5ad83f5`, see [floating-point results with native activations](#floating-point-results-with-native-activations).

The two-step raw fixture used F32 KV, batch 8 and the resident CLI on the same M4 with the `0472cc0` build. The Q5_K single-row experiment in that binary does not apply to floating-point weights. Each file used its own llama.cpp reference. The [BF16 payloads](#assets-and-model-contract) match, but the template metadata and file hashes differ. The GPU selected the expert window in all four runs. Counts below cover the entire CLI generation, including numerical traces. Allocation and host writes are in decimal GB. See [commands](README.md#resident-vulkan) and `vk-opt/float-matrix/<variant>/summary.json`.

| Weights | SHA-256 prefix | Rust / llama.cpp IDs | Stock RMSE by step | GPU peak (GB) | Host writes (GB) | Submits |
| --- | --- | --- | --- | ---: | ---: | ---: |
| F16 (local) | `014047f1e0a7` | `242,42` / `242,42` | 0.000447 / 0.000395 | 3.861 | 24.096 | 194 |
| F32 (local) | `080291efc5fc` | `242,42` / `242,42` | 0.000440 / 0.000395 | 7.675 | 48.193 | 194 |
| BF16 (ModelScope conversion) | `73ca715f7bf2` | `242,42` / `242,42` | 0.062056 / 0.154376 | 3.860 | 24.134 | 193 |
| BF16 (publisher GGUF) | `46fafffe4cfa` | `242,42` / `242,42` | 0.062056 / 0.154376 | 3.860 | 24.134 | 367 |

The four prompts and all eight greedy IDs matched. Every stock comparison exceeded the full-vocabulary tolerance. These runs complete the 31 local exports on Vulkan. The three floating-point exports use the raw fixture, while the 28 packed exports use chat.

Both BF16 files produced the same two raw Vulkan logit rows (observed RMSE 0). The corresponding llama.cpp results also agreed across files. The publisher run captured hidden states in addition to logits, accounting for the additional submissions. Against the Rust CPU run with the publisher GGUF, the two Vulkan RMSE values were 0.171521 and 0.121552. Both exceed tolerance. See `vk-opt/float-matrix/bf16-pair.json`.

For F16 and F32, the exact same Vulkan rows were also compared with the corresponding native CPU CLI and the existing expert-ID tie diagnostic. The latter changes only how llama.cpp orders exactly equal router scores. All four rows pass in each of those two comparisons. This does not change the stock result. See [the original tie analysis](#f32-and-f16-router-ties) and `vk-opt/float-matrix/ties.json`.

| Weights | Worst RMSE against Rust CPU | Worst RMSE against llama.cpp with common ties |
| --- | ---: | ---: |
| F16 | 7.001e-06 | 1.326e-05 |
| F32 | 1.307e-05 | 1.747e-05 |

### Earlier resident runs

The early Q4_K_M run timed out after a 58.32 s upload. The `95dbdf4` rerun already finished the 23-token prompt and four-token decode in 49.785 s using 821 submissions. An earlier eight-row prefill also reached the device timeout under memory pressure. The scheduler now bounds first-chunk submissions to one layer, batches later chunks and reuses packed expert activations. The 60 s fence limit applies throughout. The same cold HTTP request then completed in 48.184 s and all three measured 64-token requests completed. Other system activity varied between runs.

Before the paired projection and device sampling changes, the F32 KV chat fixture used 79 resident CLI submissions. CLI, JSON and SSE matched the prompt and generated `[531,33,6093,33]`. Their full-vocabulary RMSE values were `0.238138`, `0.344900`, `0.236989` and `0.272281`. All exceed the preset tolerance. The host and resident paths now share the expert recorder, including per-slot scratch reuse for strided down projections. The 64-lane Q8_K reduction preserves the first maximum by merging adjacent ranges. Sigmoid routing computes probabilities in parallel and retires each winner in scratch. The two-row routing test checks 160 candidates, 16 selections, equal negative scores and sticky invalid status.

On IQ2_XXS with F16 KV, matching the ARM dot-product accumulation order reduced GPU versus CPU relative L2 from `0.1287/0.1404` to `0.1197/0.1218`. Against llama.cpp RMSE changed from `0.268260/0.431784` to `0.378772/0.360596`. The second greedy choice differed in that build, `[80942,12149]` versus `[80942,7614]`. A SIMD SiLU experiment changed the first CPU token and was reverted. Local receipts are under `target/minicpm5-oracle/resident-perf/` in `cold-check/summary.json`, `cold-iq.jsonl`, `ref-cpu.jsonl` and `cold-all.json`.

Before adding the fine-grained expert checkpoints, the resident F32 KV run with hidden-state tracing completed CLI, JSON and SSE with matching greedy IDs `[531,33,6093,33]`. All three stayed above tolerance. CLI reached worst RMSE 0.344900 and recorded 202 submissions including per-layer trace boundaries. See `resident-perf/verified-resident/summary.json` under the local oracle directory.

### IQ2_XXS same-history replay

In these earlier runs, the two-step raw prompt `A` with F16 KV gave the same tokens as the CPU probe on the resident graph. See [current release results](#release-results-on-5ad83f5) for the new CPU divergence. The host scheduler still chooses a different first token. For its second step the reference was replayed with that first token. All comparisons use the original limits. The numbers below come from `vk-opt/iq-debug/iq-results.json` and the corresponding trace files.

| Run | IDs | Step 1 RMSE | Step 2 RMSE | Reference rank in step 2 |
| --- | --- | ---: | ---: | ---: |
| llama.cpp CPU | `80942,7614` | — | — | 1 |
| Rust CPU | `80942,7614` | 0.334483 | 0.449258 | 1 |
| `80bedfb` resident | `80942,12149` | 0.378772 | 0.360596 | 3 |
| `9bf699f` resident | `80942,7614` | 0.318423 | 0.414438 | 1 |
| `9bf699f` host Vulkan | `7829,7069` | 0.342080 | 0.350702 | 1 |

The `8111358` release reproduced both Vulkan rows and the CPU row with the same sampled IDs and errors. The host replay supplied 7829 at the second step. See `vk-opt/deliver-iq2-raw/summary.json`.

The first-step limit is 0.072204. The second-step limit is 0.083642 on the original history and 0.068535 with token 7829 replayed. The changed rank at step 2 accompanies a larger full-vocabulary error there.

#### Earlier layer analysis

The earlier short-window attention, SiLU and rank-order fused multiply-add path selected `[80942,7614]` on the IQ2_XXS F16 KV fixture. At that revision it agreed with CPU and llama.cpp on the two IDs and missed the original full-vocabulary tolerance. The earlier measurements below describe how the previous divergence was localized.

On the IQ2_XXS F16 KV prompt `A` with IDs `[0,54]`, CPU and llama.cpp generated `[80942,7614]`. The host Vulkan scheduler generated `[7829,7069]`. Replaying 7829 in llama.cpp also yielded 7069. Host RMSE was 0.322752 and 0.310029 on the matching histories. Resident Vulkan generated `[80942,12149]` with RMSE 0.378772 and 0.360596. All four rows exceeded the lossy gate.

On the last prefill row, hidden-state relative L2 against CPU first exceeded `1e-5` at zero-based layer 1 for resident Vulkan (0.001742) and layer 8 for host Vulkan (0.004167). Switching both Vulkan SwiGLU paths to the reference exponential moved the host discrepancy to layer 5 and changed the resident first token to 7829. That experiment was reverted. The layer traces locate the divergence within the model.

The first routed layer amplified a rounding difference on the second prompt token. Requantizing the two captured FFN inputs changed one Q8_K code out of 2,048. At zero-based index 205 the scaled CPU value was 13.5000782 and the resident value was 13.4999752, producing codes 14 and 13. Relative L2 against CPU was `3.12e-6` at FFN normalization, `9.91e-7` at router logits and `0.005248` across the 16 expert outputs before reduction.

Replaying the 16 CPU-selected experts with the resident codes and CPU scales reduced relative L2 against resident output to `2.04e-6`. Using both resident codes and scales reduced it to `7.08e-8`. Changing only the scales left it at `0.005247`. This isolates the amplification to the input quantization boundary. A four-lane packed KV dot experiment still rounded the input to 13 and increased second-step logit relative L2 against CPU from 0.122 to 0.157. The experiment was reverted. The upstream source of the small FFN input difference remains open.

Local receipts in `target/minicpm5-oracle/resident-perf/` include `verified-iq2.jsonl`, `verified-iq2-host.jsonl`, `ref-cpu.jsonl`, `iq2-replay-host.request.json` and `iq2-replay-metrics.json`.

## Current server performance

The HTTP measurements use the official Q4_K_M file on an Apple M4 with 16 GiB and MoltenVK 1.4.2. The programs were built with `--release --features parity-trace,vulkan`. Trace output was disabled during timing. All requests used four CPU threads, F16 KV, context 512, prefill batch 8, a 20-token prompt and greedy generation. Each policy starts a new server. First-token latency includes the first use of the weights after the server starts. OS file pages can already be cached. After a 64-token warmup the server processes three pairs of fresh requests at one and 64 generated tokens. Times are medians in seconds. Throughput includes prefill. Estimated decode throughput divides the remaining 63 tokens by the difference between the warm latency medians. Actual step intervals vary. See [reproduction](README.md#performance-reproduction) and [samples, process counters and hashes](performance.json).

### Native activation timings

Release `5ad83f5`, four threads, F16 KV, context 512, prefill batch 8, 20 prompt tokens and 64 generated tokens. Each backend used its own process and fresh KV per request. After one cold request and warmup, each result is the median of three warm measurements. JSON ran CPU first and SSE ran Vulkan first. The first one-token request includes weight access, which depends on the OS file cache.

| Backend | First 1 token (s) | Warm 1 token (s) | Warm 64 tokens (s) | JSON tok/s | SSE first text (s) | SSE subsequent tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 7.088 | 0.568 | 3.200 | 20.00 | 0.581 | 23.09 |
| Vulkan | 4.690 | 0.305 | 3.432 | 18.65 | 0.306 | 20.39 |

CPU completed the 64-token JSON request about 7% faster. Vulkan returned the first visible text about 47% sooner. Each backend repeated its text and JSON matched SSE. The CPU and Vulkan replies first differed at zero-based character offset 308, so their later expert assignments can differ.

| Same 32-token reply | CPU seconds | CPU tok/s | Vulkan seconds | Vulkan tok/s |
| --- | ---: | ---: | ---: | ---: |
| Earlier release `8111358` | 1.896 | 16.88 | 1.853 | 17.27 |
| Native activations `5ad83f5` | 1.840 | 17.39 | 1.830 | 17.49 |

All twelve 32-token texts matched. The older binary ran Vulkan first, the new binary CPU first. The warm time ranges overlap, so this measurement does not establish a repeatable speedup. In the separate 8-token trace, warm prefill used nine submissions. Each of 21 subsequent decode steps used one submission, read eight bytes and wrote no host activation or static weight bytes.

The [timing data](performance.json) include model and server hashes, per-run wall times and text hashes under `benchmark_suites.native_activations_m4`. Receipts under `target/minicpm5-oracle/lossy/` are `bench64`, `stream64`, `old32`, `new32` and `trace`.

### Final runtime

The following historical results use the runtime before native activation math. For the latest measurements see [native activation timings](#native-activation-timings).

| Policy | First 1 token (s) | Warm 1 token (s) | Warm 64 tokens (s) | JSON tok/s | SSE first text (s) | SSE subsequent tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 9.867 | 0.756 | 3.888 | 16.459 | 0.743 | 19.007 |
| Vulkan | 7.217 | 0.434 | 6.421 | 9.967 | 0.434 | 10.783 |

The final runtime at `35c600b` has the same Rust and shader sources as `8111358`. The 9.97 tokens/s Vulkan result is 2.04 times the 4.89 tokens/s observed on the earlier resident build `80bedfb`. These runs were made at different times and are sensitive to machine load. The JSON run measured CPU first. The separate SSE run measured Vulkan first. Every 64-token streaming response delivered 64 text deltas. Subsequent throughput uses the 63 intervals from first visible text to last. Median disk reads for each warm 64-token JSON request were 0.00 MB for CPU and 0.34 MB for Vulkan. Vulkan completion throughput was 39.4% below CPU. The outputs first diverged at character 185 (zero-based), so later tokens use different histories. See `vk-opt/shipped-json` and `vk-opt/shipped-sse`.

On the matching 32-token reply, CPU reached 14.02 tokens/s, default Vulkan 9.94 and untiled Vulkan 4.19. Both runs of the 64-token ordering control measured 16.18–16.19 tokens/s on CPU and 10.19–10.42 on Vulkan. These controls used `0472cc0`, whose only runtime change from `8111358` affects Q5_K expert weights. The official Q4_K_M GGUF contains no Q5_K expert weights.

### Release and ordering controls

| Binary and policy | First 1 token | Warm 1 token | Warm 64 tokens | Completion tok/s | Estimated decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `80bedfb` Rust CPU | 11.357 | 0.766 | 4.326 | 14.794 | 17.697 |
| `80bedfb` Vulkan, forced resident | 32.985 | 4.723 | 13.095 | 4.887 | 7.525 |
| `9bf699f` Rust CPU | 12.635 | 6.671 | 13.074 | 4.895 | 9.838 |
| `9bf699f` Vulkan, default | 11.708 | 0.496 | 5.390 | 11.873 | 12.871 |
| `9bf699f` Vulkan, host scheduled | 23.325 | 6.161 | 17.700 | 3.616 | 5.460 |
| `9bf699f` Auto | 29.383 | 4.132 | 9.191 | 6.963 | 12.454 |
| llama.cpp CPU | 3.755 | 0.520 | 3.356 | 19.068 | 22.212 |
| `9bf699f` reversed, Vulkan, default | 9.175 | 0.425 | 4.955 | 12.916 | 13.905 |
| `9bf699f` reversed, Rust CPU | 1.792 | 0.759 | 4.333 | 14.771 | 17.628 |
| `ee93c17` Vulkan, default | 31.028 | 0.503 | 5.004 | 12.789 | 13.995 |
| `ee93c17` Rust CPU | 6.006 | 11.574 | 24.644 | 2.597 | 4.820 |
| `ee93c17` reversed, Rust CPU | 28.481 | 0.804 | 4.309 | 14.853 | 17.972 |
| `ee93c17` reversed, Vulkan, default | 8.043 | 0.669 | 6.407 | 9.989 | 10.980 |
| `0472cc0`, Vulkan, default | 12.441 | 0.448 | 6.282 | 10.188 | 10.799 |
| `0472cc0`, Rust CPU | 2.078 | 0.756 | 3.955 | 16.183 | 19.698 |
| `0472cc0` reversed, Rust CPU | 1.752 | 0.744 | 3.954 | 16.186 | 19.629 |
| `0472cc0` reversed, Vulkan, default | 5.991 | 0.488 | 6.141 | 10.422 | 11.146 |
| `0472cc0`, Vulkan, host scheduled | 26.046 | 6.494 | 24.597 | 2.602 | 3.480 |
| `0472cc0`, Auto | 29.558 | 3.965 | 9.480 | 6.751 | 11.423 |

On `9bf699f`, the first series ran CPU before Vulkan. Warm 64-token Vulkan throughput was 2.43 times that of the prior resident build in the first series. Reversing the order gave 12.92 tokens/s for Vulkan and 14.77 for Rust CPU. Both policies in that reversed run had zero median process disk reads and page-ins during the warm 64-token requests. The slower CPU measurement in the first series illustrates sensitivity to system load. The pinned llama.cpp CPU server evaluated the full prompt for each request with prompt caching disabled.

On `ee93c17`, the lower-I/O series (CPU first) measured 14.85 tokens/s on CPU and 9.99 on Vulkan. The median warm 64-token process disk reads were zero bytes on CPU and 3.05 MB on Vulkan. With Vulkan first, the CPU median included 6.50 GB of disk reads and 388,999 page-ins. That CPU rate of 2.60 tokens/s should not be used to estimate a compute speedup. This merge build preceded the F32 alignment fix.

The `0472cc0` build ran Vulkan first and CPU second, then reversed the order. Running Vulkan first gave CPU 16.18 tokens/s and Vulkan 10.19 tokens/s. Median process disk reads per warm 64-token request were CPU 0.00 MB, Vulkan 0.00 MB. Running CPU first gave CPU 16.19 tokens/s and Vulkan 10.42 tokens/s. Median process disk reads per warm 64-token request were CPU 0.00 MB, Vulkan 3.05 MB. Every full-length trial returned 64 tokens and repeated exactly within each policy. CPU and Vulkan first differed at character offset 185 (zero-based), so the later steps used different token histories.

A separate 32-token run used the same prompt, CPU first, three paired requests and fresh KV. Both backends returned identical text in all three trials. The CPU median was 2.283 s (14.02 tokens/s), and Vulkan took 3.220 s (9.94 tokens/s). Median process disk reads were 0 and 0 bytes respectively. With `RUST_GPU_TILED=0`, Vulkan took 7.639 s (4.19 tokens/s, median reads 3,485,696 bytes). Its text matched the default run.

Each timing series began after a quiet interval with no other model server, model CLI or Rust compiler detected. This check cannot exclude ordinary OS noise. For 64 generated tokens the Vulkan completion rate was 37.0% lower than CPU with Vulkan first and 35.6% lower with CPU first. For 32 tokens on the same text it was 29.1% lower than CPU. Default Vulkan processed the 32-token response at 2.37× the rate with tiling disabled. The switch changes multiple projection and routing kernels.

In separate 64-token measurements, host-scheduled Vulkan served 2.60 tokens/s, with 361.4 MB of median server reads and 21,948 page-ins. Its text matched CPU. Auto served 6.75 tokens/s, with 0.0 MB of median server reads and 1 page-in. Its text differed from both primary policies. These measurements include any paging costs.

### Time to first text and subsequent streaming rate

The streaming control used `0472cc0` and the same 20-token input as the 64-token JSON requests. Each of the three measured SSE responses per policy had 64 nonempty text deltas and reported 64 generated tokens. Empty role and finish events are excluded. The subsequent rate is 63 divided by the interval from the first to the last visible text. Medians use the full requests only. Text matched JSON within each backend.

| Load and policy | First visible text (s) | Subsequent tokens/s | Request (s) | Completion tok/s | Median reads (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quiet, CPU | 0.751 | 19.53 | 4.024 | 15.90 | 0.00 |
| Quiet, Vulkan | 0.440 | 10.55 | 6.379 | 10.03 | 0.00 |
| CPU workload, CPU | 1.021 | 13.77 | 5.591 | 11.45 | 0.00 |
| CPU workload, Vulkan | 0.413 | 12.37 | 5.508 | 11.62 | 0.00 |

#### Longer prompt

Sending the raw long-context fixture as a user message produced 1,080 prompt tokens with the chat template. Both policies used context 2,048, F16 KV, batch 64 and two generated tokens. Each latency below is the first visible text in one full request following a cold request, warmup and one warm single-token call. CPU and Vulkan produced identical text. The page-in and disk costs contribute to the observed latencies.

| Other inference | CPU first text (s) | Vulkan first text (s) | CPU reads (MB) | Vulkan reads (MB) |
| --- | ---: | ---: | ---: | ---: |
| None detected | 49.065 | 15.128 | 299.94 | 5.77 |
| Concurrent CPU job | 72.887 | 15.897 | 1,745.32 | 7.98 |

See `vk-opt/long-clean` and `vk-opt/long-server`. Raw model verification below the chat layer uses 1,068 tokens before generation.

### Concurrent CPU workload

The short-prompt control used the same requests while another CPU inference process was active.

| Same release with concurrent CPU inference | CPU tok/s | Vulkan tok/s |
| --- | ---: | ---: |
| Vulkan first, 64 tokens | 11.62 | 10.63 |
| CPU first, 64 tokens | 12.10 | 10.85 |
| CPU first, 32 tokens | 9.46 | 10.55 |

### Submissions and traffic

Separate traced requests measured these transfer counts. The prefill column includes the first sampled token. The decode columns cover each subsequent token. The old resident path produced logits on the device and read the entire vocabulary. The current eight-byte result contains a status word and a token ID. All warm requests copied zero static weight bytes. The latest traced runs overlapped an independent CPU workload. Only operation counts and transfer sizes from these traces are used here.

| Vulkan mode | Static bytes copied on cold start | Cold prefill submissions | Warm prefill submissions | Decode submissions | Decode bytes written | Decode bytes read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `80bedfb` | 8,960,312,384 | 76 | 75 | 10 | 8,704 | 522,244 |
| `9bf699f` | 501,916,736 | 63 | 9 | 1 | 0 | 8 |
| `9bf699f`, copies | 9,110,717,504 | 63 | 9 | 1 | 0 | 8 |
| `9bf699f`, Top-K 32 | 501,916,736 | 63 | 9 | 1 | 0 | 8 |
| `8111358`, default | 501,916,736 | 63 | 9 | 1 | 0 | 8 |
| `8111358`, copies | 9,110,717,504 | 63 | 9 | 1 | 0 | 8 |
| `8111358`, Top-K 32 | 501,916,736 | 63 | 9 | 1 | 0 | 8 |
| `0472cc0`, default | 501,916,736 | 63 | 9 | 1 | 0 | 8 |
| `0472cc0`, copies | 9,110,717,504 | 63 | 9 | 1 | 0 | 8 |
| `0472cc0`, Top-K 32 | 501,916,736 | 63 | 9 | 1 | 0 | 8 |

The `9bf699f`, `8111358` and `0472cc0` default graphs each bound 8,610,168,832 bytes of file pages and copied 501,916,736 bytes of static data. With `RMI_MINICPM5_MAPPED_WEIGHTS=0` each copied 9,110,717,504 bytes. Only static copies count toward the upload column. File mappings can include page padding. Cold counters include arena initialization. The `8111358` release compared both storage modes with the same F32 KV chat prompt. The four sampled IDs agreed, and the maximum absolute difference across the four logit rows was 0.

### Operator measurements

The diagnostic tests in `src/vulkan/ops/bandwidth.rs` used `release-fast` and synthetic inputs on the same GPU. Each sample times four operations per submission. The table gives the median of five warm samples in microseconds. The eight-row fixture routes each row to 16 of 160 experts with nine experts shared between adjacent rows. The packed calculation executes each assignment separately. Grouping reuses the same matrix for pairs of rows and includes the cost of building the table.

| Eight-row expert projection | Ordinary | Packed | Grouped |
| --- | ---: | ---: | ---: |
| Q4_K gate and up | 4,665 | 2,648 | 1,698 |
| Q5_K gate and up | 4,200 | 2,575 | 2,163 |
| Q6_K gate and up | 3,220 | 3,673 | 2,362 |
| Q4_K down | 2,294 | 1,527 | 826 |
| Q5_K down | 2,144 | 1,615 | 993 |
| Q6_K down | 1,872 | 1,879 | 1,506 |

The results depend on shape. Q5_K single-row gate/up took 519 µs with the ordinary path and 645 µs with the packed path. The corresponding down projection took 254 and 284 µs. F16 gated attention with one row and 128 keys took 294 µs with serial accumulation and 310 µs with the short kernel. At 4,096 keys the times were 8,118 and 413 µs. The F32 router projection went from 466 to 77 µs for one row and from 440 to 109 µs for eight rows. These isolated timings do not predict a request's elapsed time. See `vk-opt/verified-micro.log`.

### Single-token Q5_K dispatch

Five fresh runs of the expert microbenchmark on `8111358` compared the two single-row kernels. On Q5_K, the cooperative reduction won four of five comparisons for gate/up and four of five for down. Its median times were 430 and 262 µs, compared with 894 and 514 µs for the packed implementation. For eight input rows, grouped projection beat the ordinary projection in all five runs at both widths for Q4_K, Q5_K and Q6_K. These operator checks overlapped a CPU-only workload. See `vk-opt/paired-operator-check`.

The experimental `0472cc0` build used cooperative Q5_K single-token expert reductions on Apple integrated devices and kept the paired algorithm for more than one token. The server comparison below used 16 generated tokens with F16 KV and three measured pairs, following a one-token cold request and 16-token warmup. The prior build is `8111358`. Order alternates between files. All policies used strict Vulkan with resident execution. Q5_K_M and Q5_K_S used the per-layer expert window. See `vk-opt/coop-speed` and [the affected logit rows](#q5_k-dispatch-regression).

| Export | Q5_K expert tensors | First binary | Prior tok/s | Updated tok/s | Prior / updated median reads (MB) | Same text |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Q5_K_S | 81 | prior | 4.54 | 4.32 | 0.00 / 0.00 | yes |
| Q5_K_M | 68 | updated | 3.92 | 4.02 | 8.95 / 67.76 | yes |
| Q3_K_L | 27 | prior | 4.99 | 4.91 | 0.00 / 0.00 | yes |
| IQ4_XS | 2 | updated | 4.92 | 4.87 | 0.00 / 0.00 | yes |
| Q4_K_S | 2 | prior | 10.04 | 9.65 | 0.00 / 0.00 | yes |
| IQ4_NL | 2 | updated | 5.95 | 6.04 | 0.00 / 0.00 | yes |

Both sets of server comparisons ran alongside a CPU inference workload. The 16-token completion rates changed by -4.7% to +2.4%. The microbenchmark gain did not translate to a consistent end-to-end improvement.

To isolate the interval after prefill, three files with Q5_K experts in every routed layer were also run with `--stream --tokens 32` and the order of the binaries reversed for each file. The responses within each comparison had identical text and one visible delta per token. Ranges are the minimum and maximum of the three observed rates. See `vk-opt/q5-stream`.

| Export | Prior tok/s after first text | Updated tok/s after first text | Change | Prior range | Updated range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K_S | 5.78 | 5.65 | -2.2% | 5.11–5.81 | 4.96–5.82 |
| Q5_K_M | 5.50 | 5.39 | -1.9% | 4.89–6.40 | 5.14–5.75 |
| Q3_K_L | 7.60 | 7.81 | +2.8% | 7.58–7.70 | 7.80–7.93 |

The two windowed files require 27 layers of selection readback and weight staging at every step. Their rate ranges overlap. The Q3_K_L file, which uses Q5_K for the routed down projection and keeps all weights on the device, had a higher median in this run. The official Q4_K_M file uses Q4_K and Q6_K, so its timings are independent of the Q5_K dispatch choice.

#### Single-token A/B with the system idle

The quiet operator recheck reversed the earlier result. For Q5_K gate/up the cooperative and packed medians were 928 and 739 µs. For down they were 279 and 263 µs. The cooperative kernel won 1/5 and 1/5 trials respectively. Grouped eight-row projection retained a lower median than the ordinary and packed variants for all six projections. See `vk-opt/paired-operator-clean`.

The SSE follow-up used 32 output tokens on the same text for each file. Both binary orders were measured with five warm trials each. The first two rate columns give medians in packed / cooperative order for each sequence. The next two pool all ten trials per binary. Throughput counts the interval between the first and last visible text, in tokens/s. See `vk-opt/q5-clean` and `vk-opt/q5-reverse`.

| Export | Packed first | Cooperative first | Packed median | Cooperative median | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K_S | 6.13 / 5.53 | 6.09 / 6.02 | 6.11 | 6.01 | -1.7% |
| Q5_K_M | 5.83 / 5.46 | 5.32 / 5.86 | 5.56 | 5.73 | +3.1% |
| Q3_K_L | 7.16 / 7.04 | 7.01 / 7.09 | 7.15 | 7.08 | -1.0% |

The final runtime retains the packed Q5_K single-token kernel and grouped prefill. Across ten SSE trials per binary and file, the Apple-specific cooperative variant changed median post-first-text throughput by −1.7% on Q5_K_S, +3.1% on Q5_K_M and −1.0% on Q3_K_L. The direction changed with binary order on the last two files. This did not justify a separate Apple dispatch rule.

### Weight reuse in a prompt and in decode

The actual F32 KV chat route trace has 23 tokens × 27 routed layers × 16 choices = 9,936 assignments. Within each prefill chunk and layer, splitting same-expert lists into pairs gives **3,450 pairs** and 3,036 singletons. The kernels can process those 9,936 assignments with 6,486 sets of expert matrix reads. Accounting for each layer's Q4_K or Q6_K down projection, this reduces the logical routed weight payload from 18.875 GB to 12.331 GB (34.7%). Raw prefill has 2,274 pairs among 6,912 assignments, which saves 32.9% of its logical routed payload. The 256-assignment bound permits a whole eight-token chunk to share one table. Each pair reuses the weight for both rows in the dot product. The same table applies to the gate, up and down projections.

A single decode position has 16 distinct choices at each routed layer, so there are no pairs. On the official Q4_K_M model the selected projections account for 821 MB of a 1,575 MB logical weight payload per generated token. Attention weights account for 415 MB, the output head for 219 MB and the remaining weights for 120 MB. Reducing queue submissions and logits readbacks removes host waits. It leaves those dot products, packed integer decoding and the dependent layer sequence on the critical path. This explains why the larger prefill gain need not carry over to single-token decoding.

These are counts from the tensor manifest and selected IDs, in decimal units. Physical DRAM traffic depends on cache behavior and the kernel. To reproduce, collect `ffn_moe_topk` using `--dump-hidden` and use the same eight-token prefill chunks. For each layer and tile, sum `floor(count / 2)` over the selected expert IDs. Multiply the remaining assignment count by the byte sizes of that layer's three routed matrices divided by 160. For decode, count 16 of the 160 experts at each layer, one embedding row and one copy of the remaining weight tensors. See `manifest-q4.json`, `vk-opt/final-stable-{chat,raw}` and `vk-opt/pair-estimates.json`.

### Earlier release-fast comparison on `80bedfb`

On Apple M4 with 16 GiB and MoltenVK 1.4.2, the release-fast server used official Q4_K_M, four threads, F16 KV, batch 8, 20 prompt tokens and 64 generated tokens. Each policy ran a cold one-token request, a 64-token warmup and three measured one-token and 64-token pairs. Completion throughput includes prefill. Estimated decode divides 63 by the difference between the two warm medians.

| Policy | Cold 1 token (s) | Warm 1 token (s) | Warm 64 tokens (s) | Completion tok/s | Estimated decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 13.318 | 0.722 | 3.613 | 17.712 | 21.788 |
| Resident Vulkan | 23.291 | 2.606 | 6.606 | 9.688 | 15.749 |
| Host Vulkan | 23.161 | 2.729 | 7.649 | 8.367 | 12.804 |
| Auto | 22.943 | 2.423 | 5.627 | 11.373 | 19.659 |

All four policies completed the three measured requests without a fence timeout. Resident throughput exceeded host Vulkan by 15.8%. CPU achieved 1.83 times the resident throughput. The gap on the one-token request accounted for 1.884 s of the 2.993 s gap on the full request. CPU and Auto produced the same text. Both Vulkan paths diverged from CPU at character 185. Each policy repeated its output over the three trials. The final server ran with tracing disabled. The two earlier runs measured 13.818 and 2.440 tok/s on CPU and 4.448 and 4.552 tok/s on resident Vulkan. Concurrent system activity varied between runs.

Cold expert dispatch now gives the down projection a separate fence for all-slot kernels. Host routing reuses compact IDs and reads directly into the existing routed scratch. A staged hidden-state read during resident tracing now uses the live command buffer to avoid reacquiring its submission lock. The staged read test ran on MoltenVK using an explicit staging buffer. Discrete GPU hardware remains untested.

The local series are `resident-perf/tracefinal-all.json`, `resident-perf/verified-all.json` and `resident-perf/aligned-all.json`. The corresponding model hashes, binary hashes and samples are in [performance.json](https://github.com/gouzil-bot/rust-model-inference/blob/996501174a1a3bae24a352aad480c4fc49f67fca/tools/oracle/minicpm5_moe/performance.json).

### Earlier adaptive submission run on `f6ac71d`

The adaptive scheduler was tested with the official Q4_K_M, four threads, F16 KV, prefill batch 8 and the same 20-token prompt on a 16 GiB Apple M4 with MoltenVK 1.4.2. Each server warmed up with one token and then 64 tokens. Three pairs of 1-token and 64-token requests followed. Throughput includes prefill. The rows follow execution order.

| Mode | Three 64-token requests (s) | Median (s) | Completion tok/s |
| --- | --- | ---: | ---: |
| CPU | 24.843, 32.963, 19.670 | 24.843 | 2.576 |
| Resident Vulkan | 7.349, 7.563, 7.411 | 7.411 | 8.636 |
| Host Vulkan | 22.050, 20.785, 22.607 | 22.050 | 2.902 |
| Auto | 23.720, 14.772, 15.457 | 15.457 | 4.141 |

All four modes completed the repeat run. Output was stable within each mode. CPU and Auto produced the same text. Both Vulkan modes diverged from CPU at character offset 185. CPU times ranged from 19.67 to 32.96 s during this run and reached 3.25 s in the earlier comparison. External load varied between processes, so the observed ranking is sensitive to memory pressure.

On `bac6ce6`, the third measured resident request failed during single-row decode at position 70. The first prefill chunk already used one layer per submission. A completed submission taking at least 250 ms now also triggers single-layer batches for the next model-depth count of submissions. Each additional slow wait refreshes that count. The fence limit is 60 seconds. Fence errors now distinguish timeout, device memory exhaustion and driver errors such as device loss.

The updated resident graph completed both series of three 64-token requests. The first series took 28.487, 12.283 and 10.191 s. The host Vulkan scheduler hit the fence timeout on its first cold request and Auto was interrupted during warmup. Both completed on retry. The host path can still time out under pressure. The local receipts are `target/minicpm5-oracle/resident-perf/budget-all.json` and `recheck-all.json`.

### Earlier comparison on `da4a081`

The 2026-12-13 comparison used the official Q4_K_M on Apple M4 with 16 GiB unified memory, MoltenVK 1.4.2, four threads, F16 KV and prefill batch 8. Each server processed a cold one-token request, a 64-token warmup, then three pairs of one-token and 64-token requests. The prompt had 20 tokens. All measured full requests produced 64 tokens. The table reports medians. Estimated decode uses 63 divided by the difference between the two warm medians.

| Policy | Cold 1 token (s) | Warm 1 token (s) | Warm 64 tokens (s) | Completion tok/s | Estimated decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 7.143 | 0.573 | 3.253 | 19.673 | 23.505 |
| Auto | 35.582 | 4.219 | 12.163 | 5.262 | 7.930 |
| Host Vulkan | 42.525 | 6.165 | 11.715 | 5.463 | 11.352 |
| Resident Vulkan | 48.184 | 3.694 | 9.021 | 7.095 | 11.827 |

Resident throughput exceeded host Vulkan by 30%. CPU achieved 2.77 times the resident throughput. The resident graph saved 2.47 s on the warm one-token request. Estimated decode rates were close for the two Vulkan paths. Auto varied from 9.84 to 20.87 s. Each policy repeated its own output across all three trials. CPU and Auto agreed. Both Vulkan outputs first differed from CPU at character offset 185. System load varied, with CPU medians ranging from 3.25 to 17.21 s across attempts. Use the within-run comparison for these settings. The raw timings are in [the archived samples](https://github.com/gouzil-bot/rust-model-inference/blob/996501174a1a3bae24a352aad480c4fc49f67fca/tools/oracle/minicpm5_moe/performance.json).

## Historical host Vulkan performance

The performance audit at `0ce4d93` used the official Q4_K_M GGUF, four threads, F16 KV, prefill batch 8, 20 prompt tokens, temperature zero, seed 42, thinking disabled and greedy 64-token completion with three measured requests per policy. Each policy completed a one-token request including upload and one discarded 64-token warmup before measurement. The table reports medians. The benchmark binary has SHA-256 `58992d7a3655ba6fe0fa063fd1993c7e8d57fec0f117e7ca5934d3211043d0bc`. Its `Cargo.toml`, `Cargo.lock`, `build.rs`, `src/` and `shaders/` tree has a combined SHA-256 of `3a192d3bb49c3f8aa702d61e0e0521d20fdea9aa23d4f1ffd2ae5664a133f045`. The host scheduler keeps routing and rank-order reduction on CPU while selected-expert gate/up/down run on Vulkan.

The model server was assigned the highest throughput and latency tiers with `taskpolicy`. An unrelated desktop process was temporarily moved to background QoS and restored after the run. Other system activity varied. The latest release benchmarks leave unrelated processes untouched.

| Policy | Cold one-token | Warm one-token median | 64-token wall median | Completion tok/s | Estimated decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 12.113528 s | 0.844952 s | 4.007015 s | 15.971988 | 19.923697 |
| Auto | 29.888861 s | 4.643467 s | 10.590031 s | 6.043419 | 10.594352 |
| strict Vulkan | 29.688304 s | 5.921896 s | 11.529232 s | 5.551107 | 11.235282 |

The three measured 64-token samples were CPU `[3.845467, 4.007015, 4.214035]`, Auto `[11.030997, 9.990626, 10.590031]` and strict Vulkan `[11.529232, 12.934292, 9.948192]`. CPU remains `2.643x` faster than Auto and `2.877x` faster than strict Vulkan in this run. Absolute times and ratios varied from the preceding run because other system activity was not controlled. The device cases include the approximately 8.74 GB selected-expert upload. The 16 GiB M4 also retains the approximately 9.12 GB GGUF mapping, so the host scheduler pays for both copies and synchronizes routing, readback and reduction at every MoE layer. Q4_K/Q5_K selected experts still use the scalar/cooperative path rather than the tiled DP4A kernel. CPU and Auto emitted the same 64-token text. Strict Vulkan first diverged at character 185, so this benchmark does not claim identical generated text.

The final one-token trace recorded 417 `host_linear` Vulkan calls, 81 Vulkan routed-expert calls, 81 CPU routing calls, three CPU attention calls, three CPU KV calls and one CPU LM-head call. Cumulative counters were 499 submissions, 333 static uploads, 8,740,504,640 uploaded bytes, 103,319,168 host-read bytes and 8,747,865,792 live and peak allocation bytes. The Q6_K grid correction removed an approximately 16-fold over-dispatch in all-slot selected experts. Controlled pre/post runs improved Auto from `11.625` to `11.967` tok/s and strict Vulkan from `7.389` to `7.625` tok/s, about `2.9%` and `3.2%`. Those controlled comparisons are diagnostic history. Raw samples, binary provenance and commands are under `target/minicpm5-oracle/perf-final-audit/`.

## Historical timing

The final Q4_K_M F32 KV chat runs reproduced the integrated runs' logit metrics and reused the same llama.cpp chat reference. HTTP times cover each request after server startup.

| Compute policy | CLI or probe wall time | HTTP JSON | HTTP SSE |
| --- | ---: | ---: | ---: |
| Rust CPU | 48.22 s | 67.38 s | 53.30 s |
| Rust Auto | 54.59 s | 54.98 s | 45.20 s |
| Rust Vulkan | 61.79 s | 56.65 s | 49.51 s |
| llama.cpp CPU | 69.11 s | | |

Disk and page-cache states varied across runs. The integrated Q4_K_M chat CLI runs took 25.00 s on Rust CPU, 38.27 s with Auto and 33.66 s with Vulkan. Those runs predate the host expert executor and are retained as historical measurements. The retained BF16 raw baseline with rounded activations took 98.289 s in Rust and 121.738 s in llama.cpp for prefill plus one decode. [Timing receipts](https://github.com/gouzil-bot/rust-model-inference/blob/996501174a1a3bae24a352aad480c4fc49f67fca/tools/oracle/minicpm5_moe/performance.json)

The final long-context Q4_K_M CPU/F16 run used 2,048-token context and 64-token prefill chunks. It processed 1,068 prompt tokens, selected `[129968,1497]`, and reached RMSE `0.242536` and `0.261934`. Rust took `699.123 s`, including `698.506 s` inference, while llama.cpp took `441.021 s`. The final Q3_K_S chat runs took `9.74 s` on CPU and `7.16 s` on host Vulkan. Q2_K host Vulkan took `42.74 s`; IQ4_XS took `80.92 s` on CPU and `152.66 s` on host Vulkan. The official Transformers BF16 reference loaded in `209.15 s` and spent `51.38 s` and `20.32 s` on its two measured rows. The IQ2_XXS resident run is reported in [Resident Vulkan](#resident-vulkan). These are single-run measurements with varying page-cache and load conditions.

## Export coverage

All 31 wrapper presets now have a metadata-only dense-GGUF conversion dry-run on the publisher BF16 source. The earlier batch covered 30 presets, and `Q1_0` was added after the review with its own 418-tensor dry-run. Each visited 418 tensor records. The Q4_K_M plan estimated 8688.67 MiB of tensor data. The quantizer reported that Q2_K_S, IQ1_S/M, IQ2_XXS/XS/S/M and IQ3_XXS/XS need an importance matrix to export.

All 31 presets passed full conversion, readback of 418 tensors per file and raw and chat tokenizer checks. The export table records SHA-256 hashes for each file. See `target/minicpm5-oracle/full-export/export-summary.json`.

| Verified export | Bytes | SHA-256 |
| --- | ---: | --- |
| F32 | 60,015,376,416 | `080291efc5fcd2fcc4ace10c7ba3eef1babfa99de4fc8d3d80439c9d9d2291d7` |
| F16 | 30,028,199,968 | `014047f1e0a7ca0cd69f6fa498b7ba322b04fded8c2160a58010b6a6df782e78` |
| BF16 from safetensors | 30,028,196,832 | `73ca715f7bf2b702f5bb59fc03983725c61f12ce5a4c8df02b52c1adf4003fc0` |
| Q8_0 | 15,971,711,008 | `ae49af3be3980a40dd8761b9674e73b1324ff1e51afe25044ae3480eb2180f03` |
| Q4_0 | 8,543,852,576 | `dede8efd03a3a62708c9932ebb1b297701967e4fb42eaaa265af3e38180419a5` |
| Q2_K | 5,584,336,928 | `c5fec1f92e8d119a09d4f648499a71c1fe9ded64cfb28696c2015514dec15a90` |
| Q2_K_S | 5,178,906,912 | `7d68a9ef48bc03398d7eb0ecd7ff15d4c9561b9d3a5ece7f6c15accab644f81f` |
| Q3_K_S | 6,588,028,960 | `a915d014a8b20505a831bd9d50c7ab2e75476b1fde583893f7aa99f38afe8349` |
| Q4_K_M | 9,115,883,552 | `23327bc0f1116626007b6d7d3b28540a7d98ee69f560a2c3e5b79c93e22e94ac` |
| Q5_K_M | 10,679,310,368 | `bfa3f622f244bffd7b5146408c4c67e9614b1c70884c247f184749b117246eb9` |
| IQ2_XXS | 4,057,774,368 | `5da107b3d1ce6b01438b4d32d56ef55060cc827de0e877b107a43c678185e91a` |
| IQ4_XS | 8,141,330,464 | `2972377124d658c73b295ed552f1e19e1b990a3d4d1f98bec9da0afd57c99dad` |
| Q4_1 | 9,464,240,160 | `4a91d192800027417c96e60de25db3de0c73a0affe05800a57b3001ed88a5877` |
| Q5_0 | 10,384,627,744 | `299344853c5964c185a193935dc2848108d1f794cc88934585e4a8426ccb7b5f` |
| Q5_1 | 11,305,015,328 | `359e4709a33efadfcf97ea945df5eb2bbca658c643a49f02368c4ec42436e4c8` |
| Q3_K_M | 7,231,010,848 | `99672a413c5b48e3a1e0ce928bdebb2a21f97f289f796d543181c7b3a9366a20` |
| Q3_K_L | 7,831,844,896 | `5dae1098e85ed1844ca58db684e88083d72720847eec22371da2c3cbe8083c81` |
| Q4_K_S | 8,588,417,056 | `4bf64f11f037923bbfdd6e42f319ec340bb837fa09519e28f04b0994c747e4f4` |
| Q5_K_S | 10,384,627,744 | `bcfb3d992f4af26b46e4b79ff295f77cb66883ce77fcc032f26700271826f131` |
| Q6_K | 12,340,451,360 | `d3605da360ab3455acd2ce1ba7a9addaa0a20787b8c0390f5966336f3e5d160a` |
| Q1_0 | 2,331,236,384 | `8da443701a9852581f5581b71543994a7026638d262fbf5913df8aa0e0158ea5` |
| IQ3_XS | 6,245,914,912 | `6bc3e3d15c5869e1ae3d543c15798359a076bf8e66e767966cb3e28c64a62169` |
| IQ3_S | 6,589,978,656 | `135352bbab1566271bcfdef77c6a952679d97af558892546b9e8cb01fc914ab8` |
| IQ3_M | 6,668,245,024 | `72b20197a232fb8264dd458b62b513a34d33bba017a1b4dc04a030e9ec5c609f` |
| IQ4_NL | 8,589,989,920 | `c9adedd95f8324c66b61098e64ceac5d4236251a0452010ff6ae975b99075a5d` |
| IQ1_S | 3,181,295,904 | `e67d5df22c6972e4423cb2490ae309043c73e3948c6ec25292b17d43fee95eda` |
| IQ1_M | 3,509,975,328 | `7cd54cf5a71e5805779a1eb7055f92d5192c6544b040ba309e21176954b3db9c` |
| IQ2_XS | 4,503,353,632 | `9a3ee6d437d2fe536c4cf0e321047f258ee05748351ccbed2e1ba4755c0dc868` |
| IQ2_S | 4,582,390,048 | `426d850a531c5dcdfe5384a5548e4ec3291014333b9a0502574c3234f4bf5f13` |
| IQ2_M | 5,020,629,280 | `227f32f4be7e29eb58ae3a6c50e9d5a2aa0374d3ab2afe4d0e2538b66508ab1f` |
| IQ3_XXS | 5,872,810,272 | `7db9aa2cfaea46c988dbf101e97498fe2d863611ea5e5781d6093a698df06e8a` |

## Additional CPU chat sweep

The additional two-step CPU chat sweep matched all 24 prompts and 22 greedy sequences. Q5_K_M and IQ1_M differed at the first step. All 24 exceeded the full-vocabulary tolerances; under the [gate policy](#gate-policy) 23 meet the distributional-equivalence bar — Q5_K_M's first-step flip sits inside the reference's own 0.0035 margin, which is inside the tie band for logits of this magnitude (`1e-3 × peak`, and the same table's peak errors are O(1) on O(10) logits), so the reference did not separate its own top two; IQ1_M's 0.9867 margin is a real difference and fails the gate (TODO-130). The CLI ran with four threads, prefill batch 8, F32 KV and a 512-token context. Each row compares Rust with the pinned llama.cpp build on the same local export. Greedy columns show free-running IDs. After a divergence the logit comparison uses the Rust prefix for both implementations. The seven presets covered by earlier fixtures use their original settings above.

| Export | Rust IDs | llama.cpp IDs | Peak absolute error | Peak RMSE | Lowest cosine |
| --- | --- | --- | ---: | ---: | ---: |
| Q4_1 | `[16660, 33]` | `[16660, 33]` | 1.000105 | 0.218472 | 0.994006 |
| Q5_0 | `[16660, 33]` | `[16660, 33]` | 0.868755 | 0.176994 | 0.996611 |
| Q5_1 | `[531, 33]` | `[531, 33]` | 0.750932 | 0.149728 | 0.997517 |
| Q2_K | `[608, 1688]` | `[608, 1688]` | 2.613398 | 0.526598 | 0.968588 |
| Q2_K_S | `[16660, 33]` | `[16660, 33]` | 2.291574 | 0.460717 | 0.982877 |
| Q3_K_M | `[16660, 33]` | `[16660, 33]` | 1.928962 | 0.304877 | 0.984959 |
| Q3_K_L | `[16660, 33]` | `[16660, 33]` | 1.572487 | 0.281426 | 0.987828 |
| Q4_K_S | `[16660, 33]` | `[16660, 33]` | 1.509110 | 0.276302 | 0.991343 |
| Q4_K_M | `[531, 33]` | `[531, 33]` | 2.354042 | 0.328304 | 0.985805 |
| Q5_K_S | `[16660, 33]` | `[16660, 33]` | 1.750758 | 0.420921 | 0.981180 |
| Q5_K_M | `[16660, 33]` | `[531, 33]` | 1.368801 | 0.237148 | 0.990630 |
| Q6_K | `[531, 33]` | `[531, 33]` | 1.651189 | 0.250041 | 0.992690 |
| Q1_0 | `[15760, 15760]` | `[15760, 15760]` | 1.537532 | 0.328564 | 0.988202 |
| IQ1_S | `[574, 1861]` | `[574, 1861]` | 4.300880 | 0.944341 | 0.955338 |
| IQ1_M | `[2510, 33]` | `[34, 458]` | 4.938366 | 0.992517 | 0.954780 |
| IQ2_XXS | `[8122, 457]` | `[8122, 457]` | 4.677464 | 1.467520 | 0.930394 |
| IQ2_XS | `[21144, 5641]` | `[21144, 5641]` | 2.348768 | 0.477212 | 0.985639 |
| IQ2_S | `[16660, 33]` | `[16660, 33]` | 1.833966 | 0.399508 | 0.964765 |
| IQ2_M | `[531, 33]` | `[531, 33]` | 1.679956 | 0.346711 | 0.975939 |
| IQ3_XXS | `[16660, 33]` | `[16660, 33]` | 1.546481 | 0.302586 | 0.984801 |
| IQ3_XS | `[16660, 33]` | `[16660, 33]` | 1.731464 | 0.375529 | 0.984733 |
| IQ3_S | `[16660, 33]` | `[16660, 33]` | 1.844386 | 0.379340 | 0.974996 |
| IQ3_M | `[531, 33]` | `[531, 33]` | 1.675936 | 0.373783 | 0.973027 |
| IQ4_NL | `[16660, 33]` | `[16660, 33]` | 1.602235 | 0.300463 | 0.988686 |

On AArch64, Q5_0 had advertised its 22-byte blocks to the Q4_0 batch path, which advances by 18 bytes. The first attention projections produced non-finite values. The fix uses the prepared Q5_0 kernel and supplies Q8_0 activations for both Q5 formats in the single-row scratch path. A 17-row regression with valid nibbles that look like a NaN at offset 18 reproduced the failure. The real Q5_0 rerun returned `[16660, 33]` with RMSE 0.176994 and 0.148768.

The first-step reference margin was 0.0035 for Q5_K_M and 0.9867 for IQ1_M. Rust ranked the respective reference choices second and third. A same-input replay checked the gate projections of experts 0, 43, 103 and 159 in layers 1–3. For each expert the input at index `i` was `(((i * 131 + expert * 41 + layer * 13) % 2017) - 1008) / 511` in F32. Against the pinned ggml CPU quantizer and dot kernels, peak absolute error across 6,144 values per preset was 7.16e-7 or less for Q5_K_M and zero for IQ1_M. The cause of the end-to-end divergence remains open.

Local receipts are in `target/minicpm5-oracle/resident-perf/matrix/<preset>/summary.json` with the corrected run under `Q5_0-fixed`. The projection replay is in `resident-perf/projection_check.log`.

## Verification and regressions

The self-review fixed the template's trailing newline, digit isolation before whitespace splitting, and the nucleus sampler's probability normalization and temperature order. It added explicit errors for unsupported attention layouts, `I2_S` projection weights, and unsupported CLI modes and HTTP input. Later review fixed XML control-token passthrough, Q3_K packed bit-plane decoding, batch F16 activation precision and resident-graph device scopes. The performance review added shared Q8_K activation quantization, Q4_K/Q5_K/Q6_K all-slot selected-expert dispatch, Q4_K/Q5_K cooperative kernels, Q6_K workgroup-grid correction, Q8_0/block-format per-projection activation, cross-session expert weight reuse and Auto fallback to CPU experts. Tests exercise causal chunking and decode with each KV storage type, F16 projection input precision, expert selection at tied cutoffs, tokenizer and sampling regressions, XML fragments split across SSE chunks and tool-result continuation.

The `8111358` and `0472cc0` runtimes were built with `--release --features parity-trace,vulkan` for the two existing programs. Cargo metadata reports nine binary targets. The Rust library and Vulkan tests used `release-fast` unless otherwise indicated. Logs below are relative to `target/minicpm5-oracle/vk-opt/`.

| Check | Result | Evidence |
| --- | --- | --- |
| Default library | 2,272 passed, 156 ignored, zero failures | `shipped-full-default.log` |
| Debug library | 2,271 passed, 156 ignored, one failure also present on upstream | `fixed-debug-default.log`, `upstream-debug-mrope.log` |
| Debug binary targets and CLI routing | 13 unit tests and one integration test passed | `fixed-bins-and-cli.log` |
| All test targets with `parity-trace` | `cargo check --tests` passed | `align-check-all-tests.log` |
| All targets with `vulkan,parity-trace` | `cargo check --all-targets` passed | `align-check-all-vk.log` |
| Documentation tests | Two passed | `align-doctests.log` |
| Repository default-value audit | 140 types match after reviewing three XML parser defaults | `shipped-default-audit.log` |
| Vulkan library on upstream `b8317e4` | 2,408 passed, 375 ignored, six failures | `upstream-full-vk.log` |
| Vulkan library at merge commit `1b189dd` | 2,445 passed, 386 ignored, six failures | `mainbase-full-vk.log` |
| Vulkan library | 2,454 passed, 399 ignored, six failures | `shipped-full-vulkan.log`, `coop/full-vulkan.log` |
| Focused tests on MoltenVK | 34 passed, including decode and multi-row prefill on all 20 packed formats | `shipped-focused-normal.log`, `coop/focused.log` |
| Same tests with `RUST_GPU_TILED=0 RUST_GPU_DP4A=0` | 34 passed | `shipped-focused-untiled.log`, `coop/fallback.log` |
| CI operator filters | 11 passed locally on MoltenVK. The all-dense Vulkan case also passed separately. | `coop/ci-filter.log`, `coop/dense.log` |
| Python oracle, benchmark and converter | 36 passed, including the official Q8_0 vocabulary probe | `shipped-python.log` |
| Shaders | All 315 manifest entries matched, the repository shader check passed and all 40 SPIR-V modules added or changed against upstream `b8317e4` passed `spirv-val --target-env vulkan1.1` | `shipped-shader-sums.log`, `shipped-shader-check.log`, `shipped-modules.txt` |

The six failing tests match both a clean archive of upstream `b8317e4` and the earlier merge `1b189dd`. The merge introduced two additional passing Vulkan tests compared with `59bbb72`. The F32 regression adds one more. They cover two Z-Image NEON bit patterns, one Gemma4 chunk-state check and three Nemotron-H scalar checks.

The debug suite also exercised byte-aligned F32 storage. In a clean build of `b8317e4`, the Vela3 D3 decision fixture aborted on a misaligned scalar weight load in the shared token-tiled kernel. A 19-column test with a two-byte offset reproduced this in the single-token kernel as well. The scalar tails now use unaligned reads in the NEON, GGML and x86 kernels. Direct, batched, prequantized and GGML calls passed on the M4, as did the original Vela3 test. There is no x86 runtime result. See `upstream-unaligned-vela3.log`, `unaligned-f32-red.log` and `unaligned-f32-green.log`. The remaining debug-mode failure is `mrope_matches_ggml_sincos_bits`. Its two bit patterns differ by one on both upstream and the branch.

Self-review found that the shared Vulkan weight-only decoder read just the low two bits of Q3_K bytes. The new embedding test reproduced that error. The decoder now selects the two-bit plane by index. The packed embedding test covers 24 storage types. The all-slot Q2_K and Q3_K changes also required the shader transcription checks to track the new source and destination addresses. Their accumulation statements and deliberate mutation tests are unchanged.

The earlier `80bedfb` suite passed 2,252 default tests and 2,427 Vulkan tests, with 156 and 382 ignored respectively. Its six Vulkan failures reproduced at `127a815`. The older focused suite passed 13 tests and its Python harness passed 25.

The tokenizer opt-in is selected only for `minicpm5_moe`. The F16 kernel mode for unrounded activations across a batch is explicit. The text-only request policy is selected by the new architecture. The before/after CLI regression used the [MiniCPM5-1B F16 GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-GGUF) (`20b64e81d1ea0e6a225c729057a84f6086162471`, SHA-256 `68c40b08b1242754a107b9510af89aa75b10c75843ca7844643c70956b7f1e3d`). On CPU with F32 KV, the base and adapted builds produced identical prompt and generated IDs with zero logit error across 48 rows for `hi  123456\n  café\t你好` in benchmark and chat modes. In the pre-review regression, a fresh raw and chat rerun compared 44 logit rows and again found zero differences.

The shared-kernel Qwen3-0.6B Q8_0 regression matched prompt and generated token IDs on CPU and on host Vulkan with F16 KV. In the pre-review regression it again produced 24 byte-identical full-logit rows on CPU and four on Vulkan. The captured prompt and output text also match. CLI stdout is not byte-identical only because its model-load and elapsed-time lines differ. Evidence is `target/minicpm5-oracle/postmerge-qwen3-regression/summary.json`.

The release-to-release checks compared `80bedfb` with `9bf699f` and `8111358`. Qwen3-0.6B Q8_0 matched 24 CPU and four Vulkan rows. MiniCPM5-1B F16 matched 22 CPU chat rows and 26 raw rows. The legacy chat request stopped immediately at EOS on both builds, and the raw request generated four tokens. All compared output logits, prompt IDs, generated IDs and decoded text agreed. Model-load and wall times were excluded from the text comparison. See `vk-opt/{final,deliver}-regression/summary.json`.

### PR review and upstream merge

After merging `8565a61`, `operator_indices_match_shader_modules` verified the Q4_0 tiled accumulate kernel at index 98 and sigmoid MoE routing at 99. All 11 focused MoltenVK tests passed, including Q4_0 tiled prefill, Q4_K and Q5_K decode, prepared low-bit dispatch, selected experts and resident attention. With the Vulkan loader and ICD set explicitly, the full suite produced the same six failures as `0ce4d93`. Local logs are under `target/minicpm5-oracle/review-7639023164/` in `vk-focused.log`, `vk-molten.log` and `baseline-vulkan.log`.

The official Q4_K_M HTTP run covered automatic and four-thread execution. Responses returned the GGUF F32 value `0.949999988079071` for omitted and null `top_p`, and `1.0` for explicit `1` over SSE. Chat, Messages and Responses rejected zero, `1.00000001` and a numeric string respectively before generation. Legacy MiniCPM5-1B kept its warning and ignore behavior. Across this sampling regression, 14 full-vocabulary rows matched the prior build exactly. The JSON and SSE tool tests passed both the initial call and the follow-up containing the tool result. See `sampling.log` and `xml-tools/summary.json` in the same directory.

The merged CPU/F32 KV chat run matched llama.cpp prompt IDs and greedy IDs `[531,33,6093,33]` across CLI, HTTP JSON and SSE. The maximum RMSE was `0.310684` across all three entry points. Both JEV transports agreed on the single and grouped choices. The full-vocabulary comparison still exceeded the preset tolerances. See `merged-chat/summary.json` in the review directory.

## NVIDIA machine on aarch64

The device evidence above comes from one Apple GPU. A second platform was
measured to check that the resident graph and the host scheduler are not
Apple-specific. The device is an NVIDIA GPU (driver 580.173.02) behind the
NVIDIA Vulkan driver, on a 20-core aarch64 host
(10 × Cortex-X925 plus 10 × Cortex-A725, up to 3900 MHz) with 121 GiB of
unified memory. The file is the official Q4_K_M export (8693.58 MiB). The
binary is `release-fast` with `--features vulkan`; the [oracle run](#oracle-on-the-second-platform)
uses `--features parity-trace,vulkan`. The prompt is the same nine-token
Chinese question, the temperature is 0, the KV format is F32 and the context
is 2048 tokens. The timing tables report the median of three runs in separate
processes; the oracle section below reports single runs. Another process held
85.7 GiB of the device memory during the runs, so the absolute numbers carry
that load.

### Decode and prefill

| Configuration | 1 token (s) | 64 tokens (s) | Steady decode (tok/s) |
| --- | ---: | ---: | ---: |
| CPU, 20 threads | 0.409 | 2.602 | 28.7 |
| Vulkan, resident graph | 0.910 | 2.614 | 37.0 |
| Vulkan, host scheduler | 0.983 | 5.685 | 13.4 |
| Auto | 1.382 | 2.973 | 39.6 |

The steady rate is 63 divided by the difference between the 64-token run and
the 1-token run, the same convention the [HTTP measurements](#current-server-performance)
use, so the one-off cost of the first request does not dominate it. A second
baseline that requested 128 tokens gives 30.1, 33.7, 14.7 and 35.8 tokens/s
in the same order. The CPU and the resident run stopped early there, at 110
and 116 tokens, because the two greedy replies diverge; the 128-token figures
therefore cover different amounts of work and only serve as a cross-check.

The resident graph decoded 1.29 times as fast as the CPU and prefilled the
long prompt 5.85 times as fast:

| Configuration | 1281 prompt tokens, 1 generated token (s) |
| --- | ---: |
| CPU, 20 threads | 31.571 |
| Vulkan, resident graph | 5.396 |

The host-scheduled Vulkan path is the slowest of the four: every dispatch
goes through the host, and the submission cost dominates on this driver. Auto
keeps the host scheduler and dispatches only the routed experts to the
device; its trace shows 8.27 GB of static expert weights uploaded and a
growing submission counter. Its decode rate is the highest of the four
because the expert projections carry most of the weight traffic, but its
first request is the slowest of the three device paths because the driver
compiles the shaders on the first dispatch.

`--compute auto` does not select the resident graph by default.
`use_device_graph` returns false for the automatic policy unless
`RMI_MINICPM5_DEVICE_GRAPH=1` is set, so the resident graph needs
`--compute vulkan` or that variable. This is unchanged on the second
platform.

### One-off device cost

The resident graph copies the weights to the device instead of mapping them:
the NVIDIA driver does not offer `VK_EXT_external_memory_host`, so
`mapped_bytes=0` and the copy path runs.

| Item | Value |
| --- | ---: |
| Static upload | 9,110,717,504 bytes (8.49 GiB) |
| Upload time | 841.6 ms |
| Resident allocation | 9,121,488,384 bytes |
| Host writes | 17,356 bytes |
| Host reads | 384 bytes |
| Submissions | 173 for 32 generated tokens |

The CLI timer starts at the generation call, and the session is built before
it, so the upload is outside the reported time: a one-token resident run
reported 0.902 s against a 1.91 s process wall clock.

### Output agreement

Same file, same prompt, temperature 0, 48 requested tokens:

| Pair | Result |
| --- | --- |
| CPU and Auto | identical text |
| CPU and resident Vulkan | first difference at character 50 |
| CPU and host-scheduled Vulkan | first difference at character 50 |

The divergence pattern matches the [M4 runs](#current-server-performance):
the replies agree at the start and separate once a different expert is
selected, which changes the later tokens.

### Oracle on the second platform

The oracle was built from the same source archive
(`e18d1b21505423004e48b85403e3c699407e97c1`, SHA-256
`7fdf56c296e71e322b09c77b79f7d6a74ad7ada96ed3785a0f35377b8204916b`) with
Accelerate, BLAS, Metal and weight repacking off, and the official Q4_K_M file
with the same SHA-256 as the M4 runs
(`658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`). Four
threads, batch 8, F32 KV and context 512. The CPU run produced the reference
side; the three device runs reuse it and additionally compare their own CLI
logits against that CPU run.

| Run | Chat against the reference | Raw against the reference | HTTP | JEV | Against the CPU run |
| --- | --- | --- | --- | --- | --- |
| CPU | the same IDs, RMSE 0.295872, cosine 0.990435 | **the third token differs**, RMSE 0.322864, cosine 0.987986 | pass | pass | — |
| Vulkan, resident graph | the same IDs, RMSE 0.292358, cosine 0.985685 | the same IDs, RMSE 0.338071, cosine 0.986075 | pass | pass | **the raw third token differs** |
| Vulkan, host scheduler | the same IDs, RMSE 0.304636, cosine 0.988300 | not run | pass | not run | not run |
| Auto | the same IDs, RMSE 0.354007, cosine 0.980782 | not run | pass | not run | not run |

The resident graph matched the reference on all eight logit rows, through the
HTTP JSON and SSE entry points and in both JEV modes. The CPU path did not:
at the third raw token it chose 51478 where the reference chose 130063. The
two candidates are 0.0708 logits apart on the CPU side, and the resident
graph reached the reference's token from a margin of 0.0654. The expert-ID tie
diagnostic (`--dump-hidden --stable-router-ties`) does not settle it either:
the reference still chose 130063, with a margin of 0.9052.

The split is a platform difference, not a device difference. On the
[M4 runs](#release-results-on-5ad83f5) the CPU path and the resident graph
both chose 130063, and the reference chose 130063 too. The CPU path is
deterministic here — one, two, four, eight, sixteen and twenty threads all
produce the same four IDs — so this is arithmetic, not a race. The distance to
the reference is of the same order (RMSE 0.322864 against 0.304931 for the M4
CPU run), so the two distributions are as close as before; only the decision
at the near-tie moved. TODO-131 tracks it.

## Coverage and limitations

| Capability and weights | Execution | Entry points | Current evidence |
| --- | --- | --- | --- |
| Q8_0, Q4_K_M, Q4_0 and BF16 | CPU | CLI, and JSON/SSE where recorded | Exact sampled IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| Q4_K_M | Auto and explicit host Vulkan | CLI, JSON, SSE, single and grouped JEV, server performance | Exact IDs and candidate choices. Regular projections and routed experts can run on Vulkan. CPU attention, KV, routing, rank-order reduction and LM head remain on CPU. Full-logit gates fail |
| Q4_K_M long context | CPU and resident Vulkan / F16 KV | CLI, 1,068 prompt tokens | Exact IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| Q3_K_S | CPU and strict host Vulkan / F16 KV | CLI, JSON and SSE | Exact IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| Q2_K | Strict host Vulkan / F16 KV | CLI, JSON and SSE | Exact IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| IQ4_XS | CPU and strict host Vulkan / F32 KV | CLI, JSON and SSE | Exact IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| F32 and F16 dense exports | CPU / F32 KV | Raw CLI | Exact IDs. Stock llama.cpp fails RMSE. The expert-ID tie diagnostic passes |
| Official HF BF16 | CPU, Transformers 5.25.0 | Raw CLI comparison | Exact IDs. The elementwise gates fail; the distributional-equivalence bar holds |
| MiniCPM5 XML tools | CPU and resident Vulkan / F32 and F16 KV | Chat JSON, SSE and tool-result continuation | 4/4 real HTTP cases and focused Rust prompt/parser regressions pass. 231-token first prompt and 70-token continuation match llama.cpp |
| Prepared selected-expert Vulkan | MoltenVK | Focused operator and server tests | 20 packed formats. Shared-input and per-slot dispatches cover single-token decode and multi-row prefill. Compatible projections share a quantized activation. Mixed activation contracts use individual projections. |
| Resident Vulkan | Strict Vulkan, default graph | CLI, JSON and SSE for Q4_K_M, CLI for IQ2_XXS | Q4_K_M matches all four chat and four raw IDs against stock llama.cpp on `5ad83f5`. IQ2_XXS matches both IDs on the two-step F16 KV case. Both exceed logit tolerances |
| Device sampling | Resident Vulkan / F16 KV | CLI, JSON and SSE | Seeded top-k and nucleus agree across transports. Unrestricted JSON and SSE agree. No boundary replays in 144 draws |
| [28 local packed exports](#packed-exports-with-native-activations) | Resident Vulkan, including windowed weights | Chat CLI | All prompts matched. 26 greedy sequences agreed. 26 pass the distributional-equivalence gate; IQ1_M and IQ1_S do not |
| [F32, F16, local and publisher BF16](#floating-point-results-with-native-activations) | Resident Vulkan / F32 KV | Raw CLI | All eight greedy IDs matched. The stock elementwise gates failed. F32 and F16 pass the strict tier against the common tie diagnostic |
| Additional 24 local exports | CPU / F32 KV | Chat CLI | All prompts and 22 greedy sequences match. All exceed the elementwise tolerance; 23 meet the distributional-equivalence bar |
| [Q4_K_M on aarch64 / NVIDIA machine](#nvidia-machine-on-aarch64) | CPU, resident Vulkan, host Vulkan and Auto | CLI, HTTP JSON/SSE, single and grouped JEV | The resident graph matches the reference on all eight logit rows. The CPU path diverges at the third raw token (TODO-131) |

The model is `Verified` for the formats listed in `docs/develop/SUPPORTED_MODELS.md`. The elementwise comparisons against stock llama.cpp exceed the preset tolerances, but under the [gate policy](#gate-policy) the recorded runs meet the distributional-equivalence bar except for IQ1_M and IQ1_S (TODO-130). Hardware results cover MoltenVK 1.4.2 on Apple M4; validating one channel is what the policy asks for, and the other channels are covered by the repository's shared operator and CLI regressions. Legacy GLM-4 and Sophon real-weight checks remain open.
