# MiniCPM5-15B-A2.5B validation

The real-weight runs used an Apple M4 with 16 GiB RAM, macOS 27.2.1, and model files on external storage. The CPU reference used llama.cpp `e18d1b21505423004e48b85403e3c699407e97c1` built with Apple Clang 21. The build enabled native CPU SIMD and disabled Accelerate, BLAS, Metal and weight repacking. The Rust runs used `release-fast` with `parity-trace` and, for device runs, `vulkan`. [Reproduction commands](README.md)

## Assets and model contract

| OpenBMB GGUF | ModelScope revision | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Q8_0 | `c77983e631f468f74f91c86e5319289a0d6416eb` | 15,971,711,008 | `ae49af3be3980a40dd8761b9674e73b1324ff1e51afe25044ae3480eb2180f03` |
| Q4_K_M | `cb5fd34b5803bb77d23c77276f55d04418d439e9` | 9,115,883,936 | `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` |
| BF16 | `c77983e631f468f74f91c86e5319289a0d6416eb` | 30,028,199,968 | `46fafffe4cfa5349e07837399509bcf513628f97df231a13f6815ed9ffceb018` |

All three hashes were verified before inference. Each is `minicpm5_moe` GGUF v3 with 418 tensors. Q8_0 contains 307 Q8_0 and 111 F32 tensors. Q4_K_M contains 265 Q4_K, 42 Q6_K and 111 F32 tensors. BF16 contains 307 BF16 and 111 F32 tensors. The probe confirms that all payload ranges fit the file and exports tensor names, shapes and types. Local receipts are `target/minicpm5-oracle/manifest-q8.json`, `manifest-q4.json` and `manifest-bf16.json`.

The model has 28 layers, hidden size 2048, one dense block with width 8192, 160 routed experts with 16 active per token, and one shared expert of width 512. The router adds the correction bias to the sigmoid scores for selection. It normalizes and scales the unbiased selected scores by 3.66. Attention has 32 query heads, two KV heads, width 128 per head and NeoX RoPE with base 5,000,000. The published context limit is 524,288. The verification workload uses a 512-token context, four threads and prefill blocks of up to eight tokens.

The `minicpm5` GPT-2 BPE vocabulary has 130,560 IDs and 129,794 merges. The inputs cover BOS 0, `<|im_start|>` 130072, and `<|im_end|>` 130073. The reference stop IDs are EOS 1 and `<|im_end|>` 130073. The initial Rust Jinja compilation kept the trailing newline from the template source, producing ID 130064 for the last three newlines. The corrected template emits two newlines and ID 130063, matching the reference.

| Fixture | Exact prompt IDs after the template fix |
| --- | --- |
| `List three primary colors as a comma-separated list.` with thinking disabled | `[0, 130072, 8448, 220, 7178, 1688, 5641, 13084, 390, 280, 64932, 124969, 2510, 35, 130073, 220, 130072, 130071, 220, 8, 130063, 9, 130063]` |
| `  café\tnaïve 你好\n\n<\|im_start\|> 2 + 3 =` in raw mode | `[0, 242, 44589, 219, 3226, 110015, 51478, 1309, 130063, 130072, 242, 39, 663, 242, 40, 483]` |
| `hi  123456` with BOS (llama.cpp vocabulary probe) | `[0,7466,282,5645,12740]` |

## Real-weight comparison

The packed-weight cases compare all 130,560 vocabulary logits at the last prefill position and three decode positions. The floating-point cases use the last prefill position and one decode position. Each comparison uses the same weight file, KV format and token history. The reported prompt and greedy token IDs matched llama.cpp. The [preset numerical tolerance](README.md) is evaluated separately.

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
| BF16 / F32 | CPU / CPU | Raw, CLI, BF16-rounded activations | `[242,42]` | 0.848360 | 0.168771 | 0.996594 |
| F16 export / F32 | CPU / CPU | Raw, CLI | `[242,42]` | 0.001922 | 0.000444 | 0.999999981 |
| F32 export / F32 | CPU / CPU | Raw, CLI | `[242,42]` | 0.001904 | 0.000439 | 0.999999981 |

All rows above exceeded at least one tolerance. Both F16 and F32 met the maximum absolute error limits at both positions. F16 RMSE was `4.44e-4` at prefill and `3.93e-4` at decode. F32 RMSE was `4.39e-4` and `3.93e-4`. The respective limits were `2.20e-4` and `2.14e-4`.

Within each chat run, CLI, HTTP JSON and SSE matched on text and token IDs. The final Q4_K_M runs also had zero logit RMSE across the three entry points within each compute policy. JSON usage matched the token traces, JSON and SSE reported the same finish reason, and a request beyond context capacity received HTTP 400.

On Apple M4 with MoltenVK 1.4.2, strict Vulkan recorded 834 Vulkan linear calls and 835 submissions for the CLI, and 1668 calls and 1669 submissions across the two HTTP requests. Default Auto dispatched 199 Vulkan and 635 CPU linear calls for the CLI, and 398 Vulkan and 1270 CPU linear calls across the two HTTP requests. Auto recorded 200 and 399 submissions respectively. Attention, routed experts and the output head ran on CPU in both policies. Default Auto had zero logit RMSE versus Rust CPU at all four positions. Strict Vulkan versus Rust CPU had a maximum RMSE of 0.307600 and minimum cosine of 0.987667. The earlier Q4_K_M F16 KV Auto run on the CPU-only build used CPU linears with zero device submissions.

On Q4_K_M CPU with F32 KV, single and grouped JEV matched the llama.cpp prompt IDs and candidate choices A and A/C. The largest candidate probability differences versus llama.cpp were 0.0000401 for single JEV and 0.027938 for grouped JEV. CLI and HTTP probabilities agreed to relative tolerance `1e-6`. Full-vocabulary RMSE was 0.225666 against a limit of 0.068096 for single JEV and 0.257901 against a limit of 0.064681 for grouped JEV.

| Case | Receipt path under `target/minicpm5-oracle` when reproduced |
| --- | --- |
| Q8_0 CPU / F32 KV | `q8-f32-cpu-final/summary.json` |
| Q4_K_M CPU / F32 KV | `q4-production-cpu/summary.json` |
| Q4_K_M CPU / F32 KV, JEV | `q4-cpu-integrated/summary.json` |
| Q4_K_M Auto with Vulkan and CPU / F32 KV | `q4-production-auto/summary.json` |
| Q4_K_M Auto CPU fallback / F16 KV | `q4-f16-auto-cpu-fallback/summary.json` |
| Q4_K_M Vulkan / F32 KV | `q4-production-vulkan/summary.json` |
| Q4_0 export CPU / F32 KV | `q4_0-cpu-branch/summary.json` |
| BF16 CPU / F32 KV CLI | `bf16-f32-cpu-rounded/summary.json` |
| F16 export CPU / F32 KV CLI | `f16-cpu-branch/summary.json` |
| F32 export CPU / F32 KV CLI | `f32-cpu-branch/summary.json` |
| Q8_0 per-layer diagnostics | `q8-f32-cpu-final-diagnostic/raw-checkpoints.json` |
| Q4_K_M per-layer and expert diagnostics | `q4-early-layer-final/raw-checkpoints.json` |
| F32 per-layer diagnostics with the stock tie rule | `f32-raw-hidden/raw-checkpoints.json` and `f32-routing-reference/` |
| F32 with the diagnostic tie rule | `f32-production-id-ties/summary.json` |
| F16 with the diagnostic tie rule | `f16-production-id-ties/summary.json` |

## Numerical diagnosis

### F32 and F16 router ties

In F32 raw prefill, the first material difference appears at layer 21, position 9 (zero-based). The hidden-state relative L2 error at that position rises from `1.18e-6` to `2.68e-3`. This is the only difference in the selected expert sets across 417 comparable prefill token-layer pairs. Experts `11` and `152` both have a biased F32 score of `227.720703125` at the cutoff. Rust orders tied experts by ascending ID. The pinned llama.cpp `std::sort` compares scores alone and selected `152`. Later attention carries the difference to the final prompt position.

The opt-in `--stable-router-ties` diagnostic applies the Rust tie rule to the llama.cpp graph and keeps the original tolerances. Both dense exports pass on the two raw positions with greedy IDs `[242,42]` and match the expert sets in all 444 comparable prefill and decode token-layer pairs. The primary results above use the stock tie rule. An experiment widening only the biased score addition to F64 increased the worst RMSE to `8.39e-4` for F32 and `8.45e-4` for F16. The runtime uses F32 scores and has a regression for equal scores at the cutoff.

| Export | Prefill RMSE with common tie rule | Decode RMSE with common tie rule | Max abs. across both |
| --- | ---: | ---: | ---: |
| F32 | 1.38e-5 | 1.75e-5 | 8.54e-5 |
| F16 | 7.46e-6 | 1.17e-5 | 5.80e-5 |

### Packed and BF16 weights

In the first Q8_0 raw prefill block, layer 0 attention differed by at most `2.38e-7` and the sigmoid-gated result by `1.49e-8`. With the shared ggml softmax, both prefill blocks then matched bit for bit at the attention output projection and layer 0 residual. Relative L2 error in the first block was `1.11e-6` after layer 1, `1.58e-5` after layer 2 and `0.02821` after layer 26. The final prefill row reached `0.09301` after layer 27. The earlier Q8_0 chat run diverged at the initial greedy token and exercised teacher-forced replay. The final run matched all four greedy IDs without replay. Layer 0 diagnostics locate where the changed softmax removes the first quantized projection difference. Later layers still diverge.

For Q4_K_M, the first eight raw prefill rows have relative L2 error `1.97e-7` after layer 0. In layer 1, the router probabilities differ by `7.92e-7` and the two runtimes choose the same expert IDs in the same order. The routed expert output differs by `4.10e-5`, and the shared expert output differs by `1.29e-7`. The residual error reaches `2.36e-5`.

An isolated replay used the saved layer 1 `ffn_norm` rows, the same selected expert IDs and the original weights. It ran the shared Rust kernels and the pinned ggml CPU kernels for Q4_K gate/up, SwiGLU and Q6_K down. Gate/up and SwiGLU differed by at most `5.14e-7` relative L2. One Q8_K activation code changed at the down input in each of two cases, position 0 expert 14 and position 3 expert 19. The worst down-projection error was `1.98e-3` with each runtime's own inputs and `6.59e-8` when both used the same SwiGLU input. This attributes the first sizeable expert projection difference to the Q8_K rounding boundary.

In layer 2, the error rises from `1.73e-4` at the input of the attention output projection to `1.75e-3` at its output, and reaches `2.88e-3` in the block residual. Re-quantizing the two saved inputs to that projection with the Q8_K contract changes 88 codes over the first eight rows. The selected expert sets match through layer 2 across both prefill blocks. The first set difference is at layer 3, position 1, where Rust selects `115` and llama.cpp selects `37` with a reference cutoff gap of `0.00310`. The sets differ in 207 of 417 comparable prefill token-layer pairs.

The BF16 mmap smoke loaded and evaluated the official 30.03 GB file on the 16 GiB host. The pinned llama.cpp BF16 CPU matmul rounds activations before the dot product. Switching the model to rounded BF16 activations with native SIMD reduced the worst RMSE from `0.186343` to `0.168771`. The dense gate still fails. F16 uses F32 activations for both prefill and decode, as in the pinned reference. That mode has a separate batch regression.

Reference-only comparisons to BF16 used the first two raw positions with identical histories. The worst RMSE for Q8_0 and Q4_K_M relative to BF16 was 0.315423 and 0.760792 respectively. All three reference files selected `[242,42]` at those positions. These cross-format numbers measure the difference between weight formats and use no Rust logits.

## Timing and remaining coverage

The final Q4_K_M F32 KV chat runs reproduced the integrated runs' logit metrics and reused the same llama.cpp chat reference. HTTP times cover each request after server startup.

| Compute policy | CLI or probe wall time | HTTP JSON | HTTP SSE |
| --- | ---: | ---: | ---: |
| Rust CPU | 48.22 s | 67.38 s | 53.30 s |
| Rust Auto | 54.59 s | 54.98 s | 45.20 s |
| Rust Vulkan | 61.79 s | 56.65 s | 49.51 s |
| llama.cpp CPU | 69.11 s | | |

Disk and page-cache states varied across runs. The integrated Q4_K_M chat CLI runs took 25.00 s on Rust CPU, 38.27 s with Auto and 33.66 s with Vulkan. Earlier runs took 92.10 s on Rust CPU, 5.27 s with Auto, 14.92 s with Vulkan and 56.04 s in llama.cpp. Vulkan offloads regular projections, while attention and the bandwidth-heavy expert lookups and projections stay on CPU. The Q8_0 CPU chat took 28.34 s in the Rust CLI and 44.62 s in llama.cpp. The BF16 raw CLI with rounded activations took 89.11 s in Rust and 112.47 s in llama.cpp for prefill plus one decode. [Timing receipts](performance.json)

## Export coverage

All 30 wrapper presets passed a metadata-only dense-GGUF conversion dry-run on the publisher BF16 source. Each visited 418 tensor records. The Q4_K_M plan estimated 8688.67 MiB of tensor data. The quantizer reported that Q2_K_S, IQ1_S/M, IQ2_XXS/XS/S/M and IQ3_XXS/XS need an importance matrix to export. HF safetensors export and full exports for the other presets remain unverified.

Full conversion from the publisher BF16 file produced these GGUFs. Q4_0 contains 306 Q4_0 tensors, a Q6_K tensor and 111 F32 tensors. F16 contains 307 F16 and 111 F32 tensors.

| Export | Bytes | SHA-256 | Pinned llama.cpp probe |
| --- | ---: | --- | --- |
| F32 | 60,015,376,416 | `080291efc5fcd2fcc4ace10c7ba3eef1babfa99de4fc8d3d80439c9d9d2291d7` | Raw prefill and one decode |
| F16 | 30,028,199,968 | `014047f1e0a7ca0cd69f6fa498b7ba322b04fded8c2160a58010b6a6df782e78` | Raw prefill and one decode |
| Q4_0 | 8,543,852,576 | `dede8efd03a3a62708c9932ebb1b297701967e4fb42eaaa265af3e38180419a5` | Chat prefill and three decodes |

## Review and remaining coverage

The self-review fixed the template's trailing newline, digit isolation before whitespace splitting, and the nucleus sampler's probability normalization and temperature order. It added explicit errors for unsupported attention layouts, `I2_S` projection weights, and unsupported CLI modes and HTTP input. New tests exercise causal chunking and decode with each KV storage type, F16 projection input precision, expert selection at tied cutoffs, and the tokenizer and sampling regressions. `cargo test --locked --profile release-fast --lib` passed 2,184 tests with 155 ignored and zero failures. The captured pre-adaptation run passed 2,171 with 155 ignored and zero failures. The oracle harness passed eight tests with the official Q8_0 vocabulary-only probe enabled. `cargo metadata` gave the same nine binary targets before and after the change.

The tokenizer opt-in is selected only for `minicpm5_moe`. The F16 kernel mode for unrounded activations across a batch is explicit. The text-only request policy is selected by the new architecture. The before/after CLI regression used the [MiniCPM5-1B F16 GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-GGUF) (`20b64e81d1ea0e6a225c729057a84f6086162471`, SHA-256 `68c40b08b1242754a107b9510af89aa75b10c75843ca7844643c70956b7f1e3d`). On CPU with F32 KV, the `5653eda` and `730c2fb` builds produced identical prompt and generated IDs with zero logit error across 48 rows for `hi  123456\n  café\t你好` in benchmark and chat modes. The chat mode selected a stop token at the first generation step. Legacy GLM-4, Qwen3 and Sophon real-weight regression combinations remain unverified.

| Capability and weight families | Compute / KV | CLI execution | HTTP execution | Implementation | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| Q8_0 and Q4_K_M text | CPU / F32 | Chat and raw | JSON and SSE chat | Implemented | Exact sampled IDs. The full-logit gate failed |
| Q4_K_M text | Auto and Vulkan / F32 | Chat | JSON and SSE chat | Implemented with CPU attention and experts | Exact sampled IDs and device submissions. The full-logit gate failed |
| Q4_K_M text | Auto fallback / F16 | Chat | JSON and SSE chat | Implemented | Exact sampled IDs. The full-logit gate failed |
| Q4_K_M single and grouped JEV | CPU / F32 | Single and grouped | `/v1/jev/score` and `/v1/jev/grouped` | Implemented | Choices matched. The full-logit gate failed |
| BF16 text | CPU / F32 | Raw | Not run | Implemented | Exact sampled IDs. The full-logit gate failed |
| Q4_0 text | CPU / F32 | Chat | JSON and SSE chat | Implemented | Exact sampled IDs. The full-logit gate failed |
| F32 and F16 text | CPU / F32 | Raw | Not run | Implemented | Exact sampled IDs. RMSE exceeds the limit with stock llama.cpp and passes with the diagnostic tie rule |
| Q4_1, Q5_0, Q5_1, Q4_K_S, Q5_K_S/M, Q6_K | CPU, Auto, Vulkan / F16, F32 | Not run | Not run | Implemented using shared prepared kernels | Not run |
| Q2_K/S, Q3_K_S/M/L, IQ1_S/M, IQ2_XXS/XS/S/M, IQ3_XXS/XS/S/M, IQ4_NL/XS | CPU and Auto / F16, F32 | Not run | Not run | Implemented on CPU. Auto falls back for unsupported projection groups | Not run |
| Strict Vulkan for prepared Q2_K, Q3_K, IQ projection weights | Vulkan / F16, F32 | Rejected by shared linear executor | Same capability gate | Shared prepared device dispatch pending | Not run |

This PR covers the first layer of the adaptation. The remaining work follows in this order.

1. The MiniCPM5 runtime and oracle need further numerical validation against stock llama.cpp, including additional GGUF, KV, long-context and JEV combinations and actual HF safetensors exports.
2. The shared compute layer needs prepared Vulkan dispatch for low-bit projections, followed by resident attention/KV and routed-expert scheduling. Verify those paths across GPU drivers after the CPU baseline is established.
3. The chat entry point needs a MiniCPM5 prompt and output adapter for its XML tool format, with JSON and SSE fixtures for tool turns.
