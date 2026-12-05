# LuceLoop 26B Fast validation

Status on 2026-12-05 is **experimental**. The weight hashes, reference commits, and reproduction commands are in [README.md](README.md).

## Remote results

The AMD EPYC 9334 Linux host downloaded and SHA-256 verified all three GGUFs and the separate `mtp.safetensors`. The model files were stored under `/root/rmi-inkling/models` on the host. The host reported AMD RADV NAVI31. The initial builds and CPU captures used rust-model-inference base `be97d4795`, F32 KV, greedy decoding, and the raw prompt `The capital of France is`. The pinned references both tokenized it as `[371, 151451, 149879, 151194, 149884]`. The Rust CLI reported five input tokens and generated six tokens per file.

| GGUF | Initial CPU CLI | Greedy ID agreement | Logit steps within the 2% relative L2 and 0.01 KL gates | Peak relative L2 | Peak KL | Peak max abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IQ4_NL | ` Paris.\n\nA. Simple` | 6/6 | 2/6 | 0.03852 | 0.003415 | 1.028 |
| IQ4_NL-16GB | ` Paris.\n\nA. ` | 5/6 | 2/6 | 0.05520 | 0.03648 | 1.862 |
| UD-Q8_K_XL | ` Paris.\n\nA. ` | 6/6 | 2/6 | 0.03383 | 0.004010 | 0.9883 |

The first row uses the no-repack reference capture, with a batched prefill. The 16GB row uses the reference with extra CPU buffer types enabled. The legacy row uses the Unsloth reference built with CPU repacking disabled. The 16GB discrepancy is at decode step 5. The reference chooses token `161721` with a 0.312 logit margin over its runner-up, and Rust chooses `220`. The steps share the same input history up to that prediction. These are **initial implementation results**, preceding the final review edits.

In a no-repack, one-token-microbatch capture for IQ4_NL, the first prompt's full final logit vector had relative L2 0.01859 and max abs 0.38731. On the first input token, the first four layer output checkpoints had peak absolute error (1.5 × 10⁻⁵). The layer-4 FFN output then reached relative L2 0.000324 and max abs 0.004503. This localizes the first measured jump to the quantized MoE path. The final capture protocol uses one-token microbatches, checks the extra Unicode/special-token probe, and forces the same decode history. The SSH connection closed during authentication setup before the final remote results could be read.

The first Rust CLI runs took 24.5 s (IQ4_NL), 25.9 s (IQ4_NL-16GB) and 40.7 s (legacy) for five prompt tokens and six samples, including model initialization. The initial llama.cpp captures took 10.9 s, 4.2 s, and 5.0 s respectively for prefill plus five decode calls, excluding initialization. The machine was shared and the initial captures used different threading and prefill schedules. Comparable steady-state CPU/Vulkan throughput remains unmeasured.

### Follow-up host

On the replacement SSH endpoint at port 33138, the four publisher files passed SHA-256 checks again. The host identified an EPYC 9334 CPU and a discrete RADV NAVI31 GPU with Mesa 25.2.8. Both pinned references completed all six short captures across the three GGUFs and F32/F16 KV, plus all three tokenizer-only captures. They agreed on the Unicode, whitespace and special-token fixture `[220, 220, 114903, 162389, 70904, 68014, 40, 6, 76, 220, 74269, 70363, 111037, 77928, 200001, 200004]`. The IQ4_NL-16GB reference also decoded two steps after a 1,281-token prompt, beyond the 1,024-token sliding window.

Rust commit `539bb13a8` built both production binaries with Rust 1.99.1, Vulkan and parity tracing, using release-fast with LTO and debug information disabled. The first IQ4_NL-16GB F32 CLI and HTTP logs both showed CPU output projections. The SSH endpoint then closed the connection before key exchange. Reconnect attempts could not read back transport exit status, Rust oracle comparisons, long-context replay or device-execution results. Those rows remain unverified.

### Port 33312

All four publisher files passed SHA-256 on this host. The checked GGUF headers report 24 mainline layers or 48 legacy visits, a 2,304-wide embedding and a 1,024-token sliding window. The host reported discrete RADV NAVI31 with Mesa 25.2.8. Rust commit `cc6c7ab64` built both production binaries and the test executable with Rust 1.99.1, Vulkan and parity tracing. Both pinned llama.cpp references built on the same host.

The IQ4_NL-16GB F32 CLI, JSON HTTP and SSE case exposed the same disabled-thinking mismatch with CPU, Auto and strict Vulkan. CLI printed `<think>The user asks to say blue` and both HTTP paths returned the reasoning text as the answer. Auto recorded Vulkan output projection with ten device submissions in its CLI capture. A probe on the same binary used the publisher's Jinja template with the native text-answer prefix appended and returned `Blue.`. The shared Inkling prompt renderer now opens a model text message when thinking is disabled, and the interface verifier requires a direct answer to this fixture.

The published tokenizer's Unicode fixture also failed before the logits comparison. For `中文`, Rust emitted `[14798, 18004]` and the pinned llama.cpp emitted `[114903]`. The Inkling pre-tokenizer now uses the reference's Unicode word rules, with a regression covering uncased letters, combining marks, leading spaces and digit groups. A macOS metadata-only check streamed the same three pinned GGUF headers through the corrected Rust tokenizer and exactly matched both reference fixtures, with 5 and 16 token IDs per file.

SSH closed before key exchange while the follow-up tests were running. Final same-weight logits, long-context replay, and the full CLI/HTTP/SSE/JEV matrix on the corrected revision still need readback or a rerun.

### Port 31856

On 2026-11-30 UTC, the EPYC 9334 host downloaded the three GGUFs and `mtp.safetensors` directly from the pinned ModelScope revision and verified all four SHA-256 hashes. The sidecar header contains 54 BF16 tensors with contiguous data ranges. The host ran the hash-checked Linux binaries for `55f8c8ed1` with Rust 1.99.1 and AMD RADV NAVI31 with Mesa 25.2.8. Both pinned llama.cpp builds completed the six short references with eight threads, one-token microbatches and weight repacking disabled. They also captured two decode steps after 1,281 tokens on IQ4_NL-16GB with F32 KV.

The Rust runs below matched the exact prompt and Unicode tokenizer IDs before comparing all 200,058 logits per step. Passing a step requires relative L2 ≤ 2%, KL ≤ 0.01, and the same greedy token.

| GGUF | KV | Requested backend | Greedy agreement | Steps passed | Peak relative L2 | Peak KL | Observed output backend |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| IQ4_NL | F32 | CPU | 5/6 | 2/6 | 4.495% | 0.008736 | CPU |
| IQ4_NL | F16 | CPU | 5/6 | 4/6 | 2.314% | 0.003862 | CPU |
| IQ4_NL-16GB | F32 | CPU | 5/6 | 2/6 | 4.527% | 0.010642 | CPU |
| IQ4_NL-16GB | F32 | Auto | 5/6 | 2/6 | 4.527% | 0.010642 | Vulkan, 8 cumulative submissions |
| IQ4_NL-16GB | F32 | Vulkan | 5/6 | 2/6 | 4.527% | 0.010642 | Vulkan, 8 cumulative submissions |
| IQ4_NL-16GB | F16 | CPU | 6/6 | 2/6 | 6.816% | 0.011750 | CPU |
| UD-Q8_K_XL | F32 | CPU | 6/6 | 2/6 | 2.557% | 0.004332 | CPU |

The mainline F32 greedy differences occur at step 5 with margins of 0.1510 and 0.0244 on IQ4_NL and IQ4_NL-16GB respectively. Auto and strict Vulkan reproduce the same 16GB disagreement on the same prefix. In an independent one-token probe, the 16GB layer-1 attention output had relative error below 2 × 10⁻⁷ and the layer-1 FFN output reached 0.1324%. For IQ4_NL, the earliest recorded increase was at the layer-1 Q projection, with 0.0294% relative error after the previous layer output agreed to about 10⁻⁷. Dequantizing the first two reference layers' IQ4_NL weights and multiplying by their Q8_0 activations reproduced the sampled reference projections within 2 × 10⁻⁷ relative error. Inspection of the corresponding Rust activation and expert traces remains pending.

For CPU with F16 KV, both IQ4_NL files returned `Blue.` through the CLI, JSON HTTP and SSE with thinking disabled. The server returned HTTP 400 for context overflow and both entry points recorded CPU output projections. Generation and overflow also reached the JEV stage on IQ4_NL F32 CPU and IQ4_NL-16GB F32 CPU and Auto. In those three runs, single JEV scored the same label and probabilities in both entry points. Exact JSON comparison rejected differences such as entropy `1.1331644e-10` versus `1.1331643956502546e-10`. The verifier now applies relative tolerance 10⁻⁶ and absolute tolerance 10⁻¹² to floats and keeps exact checks for labels and response structure. The single and grouped JEV rerun was in progress when SSH closed.

With the ICD hidden, strict Vulkan returned code 2 in both the CLI and server startup checks. The Auto fallback check had started. For IQ4_NL-16GB F32, the six Rust inference steps took 6.67 s on CPU, 11.29 s on Auto and 29.41 s on strict Vulkan. The reference capture took 12.73 s including model loading. The captures ran under different concurrent loads. A controlled comparison still requires matching the run schedule and timing scope. The device path offloads the output projection while the CPU performs every layer visit.

SSH closed before key exchange while the remaining short matrix, the 1,281-token Rust replay and the Linux regression build were in flight. The remaining eleven short parity rows and the unfinished transport and regression results require readback or a rerun.

### Port 32844

On 2026-11-30 UTC, the EPYC 9334 and RADV NAVI31 host downloaded and SHA-256 verified all four files. The six short llama.cpp capture commands exited successfully. Rust `55f8c8ed1` reproduced the IQ4_NL-16GB short-sequence failure with two threads. F32 KV reached 4.527% peak relative L2 with CPU, Auto and strict Vulkan. F16 KV on CPU reached 6.816%. With F32 KV all six greedy tokens agreed between Rust CPU and Auto, and their peak relative L2 against each other was 1.81 × 10⁻⁷. The Auto parity trace recorded eight Vulkan submissions.

IQ4_NL-16GB F32 returned `Blue.` through CLI, JSON HTTP and SSE on CPU, Auto and strict Vulkan. Both device policies recorded six cumulative submissions in the CLI and ten in the server. IQ4_NL-16GB F16 also passed on CPU and Auto, and IQ4_NL F32 passed on CPU. The transport probes returned HTTP 400 for context overflow. Hiding the ICD sent Auto to CPU and caused strict Vulkan to exit 2 with `Unable to find a Vulkan driver` in both the CLI and server.

The legacy reference trace identified BF16 activation rounding as a difference in the first dense projections. An independent dot product using the captured layer-0 Q input reproduced the reference at relative L2 7.47 × 10⁻⁸ with BF16 activations and 0.1374% with F32 activations. The same check at the output head gave 5.20 × 10⁻⁸ and 0.0587% respectively. The implementation now uses the shared SIMD BF16 conversion before CPU and Vulkan BF16 projections. The two published IQ4_NL files contain F32, Q8_0 and IQ4_NL tensors. The legacy file contains F32, BF16 and NVFP4 tensors.

SSH closed before key exchange while the diagnostic build, patched build, Linux regression, long-context and remaining transport and parity probes were in flight. Legacy same-weight metrics after the BF16 change and the complete single/grouped JEV rerun remain pending.

### Port 32519

On 2026-12-01 UTC the EPYC 9334 host fetched the four files directly from the pinned ModelScope revision into `/root/rmi-inkling-32519/models`. All file hashes matched, including the 635,801,416-byte `mtp.safetensors` (`7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`). The matrix uses Linux x86-64 Rust 1.99.1 binaries at `a46c23f14`, `release-fast` with LTO and debug info disabled, four threads, and RADV NAVI31 on Mesa 25.2.8. The six pinned short reference captures cover all three files with F32 and F16 KV. Each Rust capture checks the prompt and Unicode fixture against its reference before comparing six full logit vectors.

For a single input token, the earliest material divergence on both mainline files is in physical layer 1. The 16GB file differs at the IQ4_NL expert gate/up projection and the ordinary IQ4_NL file at the Q8_0 query projection. Using each implementation's recorded input, an independent block dot product reproduced its projected output at relative L2 below 2 × 10⁻⁷. One lane crossed a Q8_0 activation rounding boundary in each case (−75/−76 and 109/108 respectively). Substituting the other input into the same dot product produced relative errors of 0.0446% and 0.0286% at those checkpoints. Subsequent layers amplify the difference.

On IQ4_NL-16GB with F32 KV, the pinned llama.cpp compared against itself on the same reference-fed trajectory reached relative L2 peaks of 3.144% with batched prefill, 4.909% with CPU weight repacking, and 3.378% with both, relative to its one-token, no-repacking run. All three variants kept all six greedy IDs. The Rust comparison retains the 2% relative L2 and 0.01 KL limits and records any greedy disagreement.

Diagnostic F32 KV runs compared scalar dispatch and two AVX2 IQ4_NL accumulation orders. Vector F32 accumulation reached 4.116% for 16GB and 3.395% for ordinary IQ4_NL. F64 accumulation reached 3.059% and 3.475%. Each of the two AVX2 variants recovered the sixth greedy token for one file. The scalar runs reached 2.395% and 3.509%. All six runs still exceeded the relative L2 limit. Production continues to use the existing SIMD path.

The short comparison results below are for the same weights and the reference-fed trajectory. Values in each row are rounded across the listed backends. `Steps passed` applies the relative L2, KL, and greedy gates together to each step.

| GGUF | KV | Tested backends | Greedy IDs | Steps passed | Peak relative L2 | Peak KL |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| IQ4_NL | F32 | CPU, Auto, Vulkan | 5/6 | 2/6 | 4.495% | 0.008736 |
| IQ4_NL | F16 | CPU, Auto, Vulkan | 5/6 | 4/6 | 2.314% | 0.003862 |
| IQ4_NL-16GB | F32 | CPU, Auto, Vulkan | 5/6 | 2/6 | 4.527% | 0.010642 |
| IQ4_NL-16GB | F16 | CPU, Auto, Vulkan | 6/6 | 2/6 | 6.816% | 0.011751 |
| UD-Q8_K_XL | F32 | CPU | 6/6 | 5/6 | 2.788% | 0.001810 |

All 13 completed Rust captures matched both tokenizer fixtures. The mainline Auto and strict Vulkan captures each recorded eight cumulative device submissions. The three mainline greedy disagreements occurred at step 5. Their reference margins were 0.1510 (IQ4_NL F32), 0.0483 (IQ4_NL F16), and 0.0244 (IQ4_NL-16GB F32). The corrected legacy BF16 path kept all six greedy IDs with F32 KV and missed the relative L2 limit at step 1.

Generation passed through CLI, JSON HTTP, and SSE in 14 of 18 configurations. Each answered the direct-answer fixture with thinking disabled and returned HTTP 400 for context overflow. The Auto fallback test passed with the Vulkan ICD hidden. Strict Vulkan rejected the missing driver in both entry points. Single and grouped JEV passed for IQ4_NL-16GB F32 on CPU and on Auto with observed Vulkan submissions in the server and both CLI scorers. The reference completed the 1,281-token replay and two decode steps.

The table below sums the per-step prefill/decode times from the F32 KV captures, excluding model initialization. All three paths used four threads and one-token microbatches on the same host. Runs overlapped other jobs on this shared machine, so the timings vary with load.

| GGUF | Rust CPU (s) | Rust strict Vulkan (s) | Pinned llama.cpp CPU (s) |
| --- | ---: | ---: | ---: |
| IQ4_NL | 26.42 | 27.08 | 2.06 |
| IQ4_NL-16GB | 6.71 | 11.59 | 1.79 |
| UD-Q8_K_XL | 216.99 | Result unavailable | 9.29 |

Vulkan offloads the output projection. Each run still executes the layer visits, attention, short convolution, and expert projections on the CPU.

The Linux library regression comparison against `be97d4795` had 1,986 passed, 25 failed, and 289 ignored at baseline. The `a46c23f14` build had 1,993 passed, 25 failed, and 290 ignored. The failure lists were identical. The self-review also resolved the server chat-template conflict against upstream `8ece3c699`, preserving both the Hy-MT3 and Inkling template selections in `5c2a70618`.

The endpoint began refusing SSH connections after 01:29 UTC. The remaining four legacy device transport rows, five legacy short logit comparisons, seven JEV rows, the Rust long-context result, and the post-merge native build/regression readback were unavailable. Completed logs and receipts were stored on the remote host under `/root/rmi-inkling-32519`.

### Port 35709

On 2026-12-01 UTC an EPYC 9334 host with RADV NAVI31 and Mesa 25.2.8 downloaded the three GGUFs and `mtp.safetensors` directly from the pinned ModelScope revision. All four sizes and SHA-256 hashes matched. Rust `064c92830` was built on the host with Rust 1.99.1, `release-fast` with LTO and debug info disabled, and the `vulkan` and `parity-trace` features. Both pinned llama.cpp binaries and their shared libraries passed the artifact hash check. Tests used four inference threads.

All 18 short captures completed with the exact reference token IDs for the five-token prompt and the Unicode fixture. This included both KV precisions on CPU, Auto, and strict Vulkan. Auto and strict Vulkan each recorded eight submissions in every capture. The table groups the three backends per row and reports the largest error across them.

| GGUF | KV | Greedy IDs per backend | Steps passed per backend | Peak relative L2 | Peak KL |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ4_NL | F32 | 5/6 | 2/6 | 4.495% | 0.008736 |
| IQ4_NL | F16 | 5/6 | 4/6 | 2.314% | 0.003862 |
| IQ4_NL-16GB | F32 | 5/6 | 2/6 | 4.527% | 0.010642 |
| IQ4_NL-16GB | F16 | 6/6 | 2/6 | 6.816% | 0.011751 |
| UD-Q8_K_XL | F32 | 6/6 | 5/6 | 2.788% | 0.001810 |
| UD-Q8_K_XL | F16 | 6/6 | 3/6 | 2.824% | 0.001878 |

Every run exceeded the 2% relative L2 limit on at least one step. The same three mainline cases changed their last greedy ID. Both legacy KV modes matched all six greedy IDs. On the same Rust trajectory, every Auto and Vulkan capture matched all six CPU greedy IDs and the largest CPU-to-device relative L2 was 4.63 × 10⁻⁷. The device executes the output projection.

Generation passed the CLI, JSON HTTP and SSE checks in all 18 configurations. Each configuration returned the same direct answer through all three entry points and rejected context overflow with HTTP 400. Auto and strict Vulkan recorded actual output-projection submissions in both the CLI and server. With the ICD hidden, Auto passed the same generation checks on CPU and strict Vulkan exited 2 in both entry points.

Single and grouped text JEV passed all nine F32 KV combinations of the three GGUFs and CPU, Auto, and strict Vulkan. Each CLI scorer matched its HTTP response within the serialization tolerance, and both modes selected `A`. The device rows recorded Vulkan submissions in the server and both CLI scorers.

The 1,281-token IQ4_NL-16GB F32 CPU replay crossed the 1,024-token sliding window and matched both reference greedy IDs. The two-step comparison reached 2.532% relative L2 and 0.009781 KL, with one step passing all three gates. Rust took 2,526.96 s and llama.cpp took 669.57 s for the measured prefill and decode steps under shared load.

The F32 KV captures gave the following same-host prefill and decode totals, excluding model initialization. The oracle used one-token microbatches without weight repacking. This was a shared machine with overlapping workloads.

| GGUF | Rust CPU (s) | Rust Auto (s) | Rust strict Vulkan (s) | Pinned llama.cpp CPU (s) |
| --- | ---: | ---: | ---: | ---: |
| IQ4_NL | 15.07 | 14.58 | 15.93 | 12.28 |
| IQ4_NL-16GB | 18.20 | 14.58 | 18.14 | 4.53 |
| UD-Q8_K_XL | 37.25 | 30.29 | 23.38 | 9.65 |

The native library regression against upstream `8ece3c699` found 1,995 passed, 22 failed, and 290 ignored at baseline. `064c92830` had 2,002 passed, 22 failed, and 291 ignored. The 22 failure names matched exactly. The binary targets matched the baseline metadata.

The published `mtp.safetensors` exposed a startup diagnostic mismatch. The CLI rejected DSpark for Inkling, while the server first attempted to open the sidecar as a GGUF. `d153c488` applies the same target-architecture check before opening the sidecar. On the same host, both entry points returned exit 1 and identified the missing DSpark verify path for `inkling2_loop` and `inkling2`. The repaired binaries passed the CLI, JSON HTTP, SSE, context overflow and device submission checks again for IQ4_NL-16GB F32 Auto and UD-Q8_K_XL F16 strict Vulkan. The eight-token thinking-enabled CPU probe matched the visible text in JSON and SSE with `finish_reason=length`, and the CLI emitted the expected `<think>` opener. The repaired library recorded 2,002 passed, 22 failed, and 291 ignored, with the same failure names as upstream.

The weight receipts, hashed binaries, captures and per-case results are under `/root/rmi-inkling-35709` on the validation host.

### Port 36206

On 2026-12-01, an EPYC 9334 host downloaded the three GGUF files directly from the pinned ModelScope revision and verified each SHA-256. The host built Rust `36a9d19f` with Rust 1.99.1, `release-fast`, LTO and debug information disabled, and the `vulkan` and `parity-trace` features. Both pinned llama.cpp builds passed the binary and shared-library hash checks. All runs below used four inference threads and CPU inference.

The short suite uses the five-token capital prompt, the English oxygen prompt, and a Chinese question about the color of the sky. All 18 captures matched the prompt and Unicode tokenizer IDs. Each case generated six reference-driven steps. The numeric columns use relative L2 ≤ 2% and KL ≤ 0.01.

| GGUF | KV | Numeric steps passed | Greedy IDs matched | Peak relative L2 | Peak KL |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ4_NL | F32 | 10/18 | 16/18 | 4.495% | 0.008736 |
| IQ4_NL | F16 | 10/18 | 17/18 | 6.794% | 0.003862 |
| IQ4_NL-16GB | F32 | 6/18 | 17/18 | 7.191% | 0.010642 |
| IQ4_NL-16GB | F16 | 6/18 | 17/18 | 6.816% | 0.011750 |
| UD-Q8_K_XL | F32 | 15/18 | 18/18 | 3.264% | 0.003318 |
| UD-Q8_K_XL | F16 | 12/18 | 18/18 | 4.643% | 0.002127 |

The five greedy differences had reference margins from 0.00507 to 0.15105. The IQ4_NL-16GB F32 replay across 1,281 prompt tokens reproduced the earlier window result. Both greedy IDs matched, one of two numeric steps passed, and the peaks were 2.532% relative L2 and 0.009781 KL.

On the first token of IQ4_NL-16GB with F16 KV, visit 4 had a relative L2 of 2.7 × 10⁻⁷ at the SiTU output. Applying the pinned Q8_0 quantizer to both inputs changed one of 9,216 activation codes, from 24 to 23. Running both activations through the same expert's down projection gave a relative L2 of 2.56 × 10⁻⁴ between the results. That kernel reproduced the captured reference output exactly and the captured Rust output within 9.83 × 10⁻⁸ relative L2 when fed their respective inputs. Across the capital replay, 55 of 480 visits selected a different set of experts. The decode step with the largest F16 logit error changed 13 of 48 expert sets. With F32 KV, a one-code difference appeared at the visit-1 FFN input, and the next visit's Q projection reached 2.46 × 10⁻³ relative L2.

Diagnostic builds tried wider clipping, residual mixing and routing reductions, attention dot and value accumulation changes, reciprocal scaling in SiTU, fused convolution, and alternate IQ4_NL accumulation orders. The combined vector candidate reduced capital F16 relative L2 from 6.816% to 3.822% and raised KL from 0.011750 to 0.023455. Fusing the last convolution tap reduced capital F32 relative L2 from 4.527% to 2.944%, with 9.192% on the oxygen prompt. These candidates failed the numeric limits.

The replay probe was checked with both pinned llama.cpp builds and both KV modes. Feeding the original greedy IDs reproduced the original logits. A different forced token changed the following step, and malformed or out-of-range inputs exited 2. The revised comparator reproduced the previous metrics and combined exit status on all 18 short captures while reporting the numeric and greedy checks separately.

With weight repacking enabled, the same pinned mainline reference replayed IQ4_NL-16GB on the original histories for all three prompts and both KV modes. All 36 greedy IDs matched. The peak relative L2 was 9.037% on oxygen with F32 KV. The peak KL was 0.004571 on the Chinese prompt with F16 KV.

Receipts, captures and diagnostic builds are under `/root/rmi-inkling-36206`.

### Apple M3 Max

On 2026-12-05, macOS ARM64 ran the adapter based on upstream `18290ff32` against the pinned mainline and legacy llama.cpp references. All three local GGUFs matched the publisher's SHA-256 for the pinned ModelScope revision. The references used CPU-only execution with Accelerate, weight repacking, and flash attention disabled. Both runtimes used eight threads. The three prompts use the same fixtures as port 36206 and retain the 2% relative L2 and 0.01 KL limits. [Reference builds and hashes](README.md)

| GGUF | KV | Numeric steps passed | Greedy IDs matched | Peak relative L2 | Peak KL |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ4_NL-16GB | F32 | 11/18 | 18/18 | 5.721% | 0.007023 |
| IQ4_NL-16GB | F16 | 11/18 | 18/18 | 5.427% | 0.004262 |
| IQ4_NL | F32 | 11/18 | 16/18 | 5.034% | 0.007514 |
| IQ4_NL | F16 | 11/18 | 18/18 | 17.119% | 0.022408 |
| UD-Q8_K_XL | F32 | 15/18 | 18/18 | 2.724% | 0.001949 |
| UD-Q8_K_XL | F16 | 10/18 | 18/18 | 2.405% | 0.002729 |

The IQ4_NL F32 greedy differences were at capital step 5 (`220` → `161721`) and Chinese step 1 (`18159` → `68111`), with zero-based step numbers and llama.cpp IDs first. The IQ4_NL-16GB F32 CPU replay after 1,281 prompt tokens matched one of two greedy IDs. The first step picked `68014` in Rust and `152717` in llama.cpp. Both steps exceeded at least one numeric limit, with peaks of 7.182% relative L2 and 0.021845 KL. A separate replay after 1,022 through 1,027 tokens matched all six greedy IDs. Relative L2 was already 6.981% after 1,022 tokens and reached 10.026% after 1,027.

On the single-token IQ4_NL-16GB F16 probe at visit 4, the normalized FFN inputs differed by 1.42 × 10⁻⁷ relative L2. The pinned Q8_0 quantizer changed one of 2,304 activation codes, from −30 to −31, with identical block scales. Feeding the two inputs through the same pinned IQ4_NL gate/up projection gave 2.85 × 10⁻⁴ relative L2 and reproduced each runtime's output within 1.85 × 10⁻⁷. On the 36-step short replay, enabling llama.cpp weight repacking on the same histories changed logits by up to 5.471% relative L2, with all 36 greedy IDs matching. Using a 128-token microbatch reproduced the original short captures.

Auto and strict Vulkan ran the IQ4_NL-16GB F32 output projection on MoltenVK and matched all six CPU greedy IDs with at most 9.39 × 10⁻⁸ relative L2. The IQ4_NL F32 Vulkan capital fixture also matched all six CPU greedy IDs, with zero relative L2 between those two outputs. All three GGUFs passed CLI, JSON HTTP, SSE, and context overflow checks on CPU, Auto, and strict Vulkan with both KV formats. All three passed single and grouped text JEV in F32 with each policy. The legacy Auto and strict Vulkan CLI captures each recorded five output-projection submissions. Their server captures recorded nine in F16 and eleven in F32 with JEV enabled. The IQ4_NL-16GB CPU HTTP tool call, SSE deltas, and tool result round trip were verified after the rollback fix.

#### Same-input projection diagnosis

On the M3 Max, the pinned GGML dot kernels and Rust consumed the same packed Q8_0 input. On 512 real NVFP4 weight rows, relative L2 against the reference was 2.22 × 10⁻⁷ for scalar accumulation and zero for a diagnostic NEON implementation. On 512 real IQ4_NL rows at each of widths 2,304 and 1,152, Rust's sequential accumulation was within 1.91 × 10⁻⁷ and pairing the block terms as in the pinned reference reached zero relative L2 in both samples.

Full fixed-token replay showed prompt-dependent results. For legacy F32, the NVFP4 candidate reduced the capital peak from 2.700% to 2.025% and increased the oxygen peak from 1.942% to 2.184%. Each build passed 15 of 18 F32 numeric steps and matched all 18 greedy IDs. On legacy F16 oxygen, the peak rose from 2.324% to 5.481%. On IQ4_NL-16GB F32 capital, paired accumulation changed numeric passes from 4/6 to 1/6, with peaks of 6.703% relative L2 and 0.015360 KL. These arithmetic variants were evaluated in a diagnostic build.

#### FFN input intervention

The IQ4_NL-16GB F32 capital probe replayed five logit steps over nine input positions, with 48 normalized FFN input rows captured per position. The reference capture reproduced all five original logit vectors. The diagnostic Rust build consumed the captured FFN inputs either through visit 6 or through all 48 visits.

| FFN inputs | Numeric steps passed | Greedy IDs matched | Peak relative L2 | Peak KL |
| --- | ---: | ---: | ---: | ---: |
| Rust throughout | 4/5 | 5/5 | 3.939% | 0.007023 |
| Reference through visit 6 | 2/5 | 5/5 | 2.745% | 0.002309 |
| Reference at every visit | 5/5 | 5/5 | 0.544% | 0.000123 |

The full intervention reduced step 4 from 3.939% to 0.312% relative L2, with zero-based step numbers. The shorter intervention improved that step and introduced two earlier tolerance failures. Both runs used injected reference data.

At visit 1 on the first token, both versions of the depth mix produced identical Q8_0 activation codes and scales when given the reference residual. With the Rust residual from visit 0, one FP16 scale rounded from 0.013317106292 to 0.013313293457. The reference scale landed on the midpoint 0.013317108154 and rounded to 0.013320922852. The Q8_0 codes stayed identical. Both the separate and fused depth-mix arithmetic reproduced the scale difference with the Rust residual. Running both packed rows through the pinned IQ4_NL Q projection and clipping gave 4.46 × 10⁻⁵ relative L2 between the outputs and reproduced each runtime's captured Q within 1.96 × 10⁻⁷ relative L2.

The fused depth-mix candidate passed 12 of 18 numeric steps on the IQ4_NL-16GB F32 short suite, compared with 11 for the baseline. On the Chinese prompt, passes fell from 3/6 to 1/6. Both builds matched all 18 greedy IDs. The candidate failed the full short suite.

#### Projection and attention follow-up

The F32 projection passed the entire output buffer to each worker, so workers wrote over the first partition. In the eight-worker trace with 128 router outputs, 112 outputs remained zero. The Vulkan wrapper also discarded the requested GGML CPU projection method when dispatching to the wrapped kernel. The two dispatch tests verify the output partition and delegated method.

The Inkling 2 forward path selects the prepared projection method explicitly. The legacy BF16 layers use the existing BF16 activation kernel, and the NVFP4 expert rows use an ARM dot-product kernel when available. The attention sink contributes to the denominator and masked values contribute zero. The replay checks use the original relative L2 ≤ 2% and KL ≤ 0.01 limits, with greedy IDs counted independently.

On Apple M3 Max on 2026-12-05, the integrated CPU build passed all 108 short steps for the three GGUFs with F16 and F32 KV across the capital, oxygen, and Chinese prompts. All 108 greedy IDs matched the pinned llama.cpp runs. Peak relative L2 was `6.8491e-8` and peak KL was `4.5364e-13`.

The build that compacted live sliding-window rows passed one of two steps of the 1,281-token IQ4_NL-16GB F32 CPU replay, with peak relative L2 of 3.271% and peak KL of 0.002208. Both greedy IDs matched. The updated attention path keeps the leading masked offset inside a reduction group. This keeps the live values in the same lanes as the pinned reference, which retains the masked cache cells. The final replay passed both steps with peak relative L2 of `6.6990e-8` and peak KL of `2.2664e-13`. Both greedy IDs were 152717 in both runtimes.

The full library run had 2,153 passes, seven failures and 306 ignored, with the same seven failure names as the local baseline. The real-weight DSpark regression matched the plain greedy token IDs and accepted 11 of 49 draft tokens. Rustfmt and the Vulkan/parity-trace all-targets check passed.

Strict MoltenVK matched all 36 CPU greedy IDs on the capital prompt across the three GGUFs and both KV formats. The peak device-to-CPU relative L2 was `1.7113e-7` and peak KL was `3.4249e-12`. With the Vulkan ICD disabled, strict Vulkan reported that a usable device was required. Auto used CPU for both the CLI and HTTP paths and passed the IQ4_NL-16GB F32 generation, SSE and overflow checks.

The final CLI and server builds passed generation, JSON HTTP, SSE, and context overflow in all 18 combinations of the three GGUFs, F16/F32 KV, and CPU, Auto, or strict Vulkan. Single and grouped JEV matched across the CLI and HTTP in all nine F32 combinations. Auto and strict Vulkan recorded device submissions for both CLI and HTTP. The original IQ4_NL-16GB F32 CPU tool fixture returned `get_weather` for Beijing through JSON and SSE, then used the supplied weather result in the next turn.

For the five-token capital prompt plus six fixed-history output steps, IQ4_NL-16GB F32 KV measured 1.886 s on pinned llama.cpp CPU, 8.351 s on Rust CPU, and 6.790 s on Rust with the MoltenVK output projection. Each run used eight inference threads on the M3 Max. These elapsed times cover prefill and decoding and were measured during other local workloads. Loop visits, attention, convolution and expert projections use CPU in both Rust runs.

## Coverage and remaining work

| Capability | Weight / KV | CPU | Auto | Strict Vulkan |
| --- | --- | --- | --- | --- |
| Generation on Apple M3 Max | All three / F32 and F16 | CLI, JSON HTTP, SSE and context overflow passed | Same checks passed with Vulkan submissions | Same checks passed with Vulkan submissions |
| Single and grouped text JEV on Apple M3 Max | All three / F32 | Both passed | Both passed with Vulkan submissions | Both passed with Vulkan submissions |
| Short fixed-token replay on Apple M3 Max | All three / F32 and F16 | 108/108 numeric steps passed and 108/108 greedy IDs matched after the projection and attention changes | IQ4_NL-16GB F32 capital compared against CPU on the baseline | Capital replay matched all 36 CPU greedy IDs and passed both numeric limits |
| Replay across the sliding window on Apple M3 Max | IQ4_NL-16GB / F32 | 2/2 numeric steps passed and 2/2 greedy IDs matched after 1,281 tokens | Unmeasured at this input length | Unmeasured at this input length |
| Batched prompt, full-model Vulkan | All three | Prefill currently visits one token at a time | CPU layer visits | CPU layer visits |
| Optional DSpark draft | IQ4_NL with converted `mtp.safetensors` | [CLI, HTTP and SSE matched plain greedy output](#the-runtime-side) | Unmeasured | Unmeasured |

The Vulkan path uses the shared output linear kernel. For an IQ4_NL head, it widens codebook values to signed bytes while preserving the original FP16 block scales. The CPU executes relative-position attention, short convolution, loop state, routing and expert projections. See the tool calling and DSpark results below. The replay probes the sliding-window boundary at one prompt length with IQ4_NL-16GB and F32 KV.

The review checked the legacy visit-to-layer fold, separated the replay caches, corrected the Q8_0 activation block contract for 1,152-wide IQ4_NL experts, and handled output reasoning and stop tokens. The first remote library baseline was 1,848 passed, 9 failed and 132 ignored. A Vulkan/parity-trace all-targets check passed before the last review edits. The macOS ARM64 release-fast library run completed with 1,865 passed, 0 failed, and 129 ignored. This included the synthetic IQ4_NL tail-block, NVFP4 scale, depth mix, short convolution, and reasoning tests. The pre-merge source passed the Vulkan/parity-trace all-targets compile check on macOS.

## Tool calling

The GGUF's `tokenizer.chat_template` is byte for byte the official Inkling 2
template (sha256 `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc`,
the same bytes as Thinking Machines' `chat_template.jinja`), and the template
already declares tools and spells an assistant tool call as
`<|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>`.

Measured on `LuceLoop-26B-Fast-IQ4_NL-16GB.gguf`, CPU, F32 KV:

| Check | Result |
| --- | --- |
| Prompt rendering against the official template (jinja2 oracle) | byte-identical: the tool declaration block, the assistant tool call and the tool result turn |
| `POST /v1/chat/completions` with one tool | `tool_calls` with `get_weather` / `{"city":"北京"}`, `finish_reason: tool_calls` |
| Tool result round trip | the model answers in text (`晴，26 摄氏度` → `北京今天天气：晴，26 摄氏度。`) |
| `stream: true` | the call arrives as `tool_calls` deltas (start, arguments, end) |
| CLI without tools | unchanged (`Blue.`) |

The runtime recognizes the grammar at the token level: the control tokens are
not rendered by the decoder, so the model side reads them and turns the call
into the protocol's `tool_calls` events.

## DSpark speculator

The release publishes `mtp.safetensors` (sha256 `7c3b651317f01f73…`, 607 MiB),
the DSpark draft for this target.  Its `mtp_config` (from the original
checkpoint's `config.json`) pins the contract:

| Key | Value |
| --- | --- |
| `num_hidden_layers` / `hidden_size` / `intermediate_size` | 3 / 2304 / 9216 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 24 / 8 / 128 |
| `target_layer_ids` | `[5, 23, 41, 48]` — the 48 inkling2 visits, not the 24 physical layers |
| `block_size` | 8 |
| `markov_rank` / `markov_head_type` | 256 / `rnn_hidden` |
| `local_layer_ids` / `sliding_window_size` | `[0, 2]` / 1024 |

`tools/converter/inkling2_dspark` exports it to the `dflash` layout upstream
llama.cpp expects (`conversion/inkling2.py::Inkling2DSparkModel`), using the
published artifacts instead of the 26B safetensors: `mtp.safetensors`, the
target GGUF (unembed, embedding norm, tokenizer) and the original
`config.json`.  The exported file carries `dflash.target_layers`,
`sample_from_anchor=false`, `has_markov_context=true`, the Inkling variant's
context projections, the fused target-feature mix and the rnn markov head.

### The exported sidecar, checked against upstream llama.cpp

ggml-org/llama.cpp master (fetched 2026-12-02) loads the exported file and
runs the DSpark path:

```
adding speculative implementation 'draft-dspark'
- n_max=8, n_min=0, p_min=0.00
- block_size=8, mask_token_id=0, n_extract=4
- sample_from_anchor=false, has_markov_context=true
```

and the speculative decode on `LuceLoop-26B-Fast-IQ4_NL.gguf` (prompt `The
capital of France is`, 16 greedy tokens) reports

```
draft acceptance = 1.00000 (13 accepted / 13 generated), mean len = 7.50
```

with an output **identical** to the plain greedy decode (`The user asks:
"The capital of France is". Need answer`).  A wrong export would draft
garbage and be rejected; a 100% acceptance rate means the fold, the fuse
mix and the tensor layout are right.

Two width rules the export has to follow, both found by running upstream:

* the markov head is folded over the **tokenizer's** vocabulary (200,058),
  not the target head's padded rows (201,024): upstream truncates the
  draft's logits to the same width when the file carries no `d2t`;
* the file carries **no `d2t`**: the Inkling 2 DSpark drafts with the
  *target's* output head, so the logits already carry the target's
  vocabulary.

### The runtime side

The repository's own DSpark path runs the exported sidecar against the
Inkling 2 target:

| Piece | State |
| --- | --- |
| `dflash` config: `has_markov_context` | done |
| `dflash` weights: the variant's context path, the Markov context, `joint_proj`, the mask embeddings, `token_embd_norm` | done |
| `dflash` encoder: the per-layer mix `rms_norm(sum_tap ctx_mix[tap] * target_tap) * ctx_norm` and the context K/V projections | done |
| `dflash` decoder: the mask slots take the draft's own `mask_embd`, the anchor keeps the target's embedding and the draft's `token_embd_norm` | done |
| `dflash` head: the draft shares the target's output projection, truncated to the tokenizer's vocabulary (200,058) | done |
| `dflash` markov head: the recurrent one -- `joint = [state, markov_w1[prev], hidden_i, f_rnn]`, `joint_proj`, the gated state, `markov = tanh(chunk 2)`, `bias = markov_w2 . markov + markov_w2_bias` | done -- upstream: `src/models/dspark.cpp::build_dspark_markov_head` |
| `dflash` context state: the mixed target features (`f_rnn`) kept per position, the head reads the token before the anchor | done -- upstream: `common_speculative_impl_draft_dspark::store_context_features` |
| `inkling2`: the target taps (the tapped visits' input hidden states and the model's final output) and llama.cpp's visit id to slot translation | done -- upstream: `src/models/inkling2-loop.cpp` |
| `inkling2`: the per-visit rollback of a rejected draft (the KV ring rows and the short convolution state of all 48 visits) | done |
| the CLI/HTTP entry point (`--dspark-model` for inkling2) | done |

Measured on `LuceLoop-26B-Fast-IQ4_NL.gguf` with
`LuceLoop-26B-Fast-DSpark.gguf`, CPU, 8 threads, greedy:

| Check | Result |
| --- | --- |
| CLI, prompt `The capital of France is`, 16 tokens | the DSpark output and the plain greedy output are byte-identical (`The user asks: "The capital of France is". Need answer`) |
| CLI, 64 tokens (the rejection path runs) | byte-identical to the plain greedy output |
| CLI, a 160-token prompt (the chunked prefill runs) | byte-identical to the plain greedy output |
| the acceptance rate, 16 tokens | `14/14 accepted (1.00000)`, the same 1.0 upstream reports for the same generation |
| HTTP `POST /v1/chat/completions` | the same content and the same 16 completion tokens as the plain server |
| HTTP `stream: true` | the same content in the deltas |
| HTTP with one tool (160 tokens) | the same `tool_calls` as the plain server: `get_weather` / `{"city":"北京"}`, `finish_reason: tool_calls`, 68 completion tokens |

The upstream reference for the whole path is
`ggml-org/llama.cpp@master` (`src/models/dflash.cpp::build_inject_ctx_mix`,
`src/models/dspark.cpp`, `src/models/inkling2-loop.cpp` for the visit
numbering).

### Rejection across a wrapped KV cache

A two-slot sliding-window regression on Apple M3 Max forced rejected drafts to overwrite already committed KV rows. With the original snapshot timing, one accepted draft produced a 0.24618 maximum absolute difference in the next logits. The fix snapshots each draft row's KV slots before writing them, then restores rejected rows in reverse order. The regression matches plain decoding within 10⁻⁶ for F16 and F32 KV with zero or one accepted draft. The local library run gained one passing test and had the same seven baseline failures.

On the same Mac, the published sidecar converted for IQ4_NL accepted 35 of 203 drafts with a 20-token prompt and 17 of 49 drafts with a 1,050-token prompt, past the 1,024-token window. Both CLI outputs matched plain greedy decoding byte for byte. The real-weight short regression also matched the exact token IDs. Plain and speculative CPU HTTP returned `Blue.` through JSON and SSE with three completion tokens. The speculative verifier accepted 11 of 35 drafts.

```bash
cargo test --locked --profile release-fast --lib \
  models::inkling2::forward::tests::rejected_drafts_restore_wrapped_kv_rows -- --exact
```

**Known limitation**: the Inkling 2 forward visits one token at a time
(the loop's short convolution state and the per-visit caches are
sequential), so a speculative batch does not speed the target up: the
DSpark path costs the draft's pass plus the per-row output projections.
Upstream's graph processes a whole batch at once, which is where its
speedup comes from.  The repository's dflash loader
speaks the Qwen3.5 DSpark variant (an `fc.weight` encoder and a plain markov
head); the Inkling variant replaces the encoder with the per-layer mix, adds
the context projections and the rnn markov head, and `sample_from_anchor` is
false (slot 0 is the anchor).  On top of that, inkling2's target side has to
expose the four tapped visits and roll back the per-visit KV and short
convolution state when a draft is rejected.
