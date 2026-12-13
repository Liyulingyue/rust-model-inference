# MiniCPM5-15B-A2.5B validation

The real-weight runs used an Apple M4 with 16 GiB RAM, macOS 27.2.1, and model files on external storage. The CPU reference used llama.cpp `e18d1b21505423004e48b85403e3c699407e97c1` built with Apple Clang 21. The build enabled native CPU SIMD and disabled Accelerate, BLAS, Metal and weight repacking. The Rust runs used `release-fast` with `parity-trace` and, for device runs, `vulkan`. [Reproduction commands](README.md)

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

The comparison records all 130,560 vocabulary logits at the last prefill position and up to three decode positions. The Q4_K_M chat fixtures use three decode rows, while the final Q3_K_S, Q2_K, IQ4_XS and long-context runs use one. The floating-point cases also use one decode position. Each comparison uses the same weight file, KV format and token history. The reported prompt and greedy token IDs matched llama.cpp. The [preset numerical tolerance](README.md) is evaluated separately. Unless a row says otherwise, Vulkan and Auto refer to the default host scheduler. The experimental resident graph is reported separately under [Resident Vulkan](#resident-vulkan).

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

### Packed and BF16 weights

In the first Q8_0 raw prefill block, layer 0 attention differed by at most `2.38e-7` and the sigmoid-gated result by `1.49e-8`. With the shared ggml softmax, both prefill blocks then matched bit for bit at the attention output projection and layer 0 residual. Relative L2 error in the first block was `1.11e-6` after layer 1, `1.58e-5` after layer 2 and `0.02821` after layer 26. The final prefill row reached `0.09301` after layer 27. The earlier Q8_0 chat run diverged at the initial greedy token and exercised teacher-forced replay. The final run matched all four greedy IDs without replay. Layer 0 diagnostics locate where the changed softmax removes the first quantized projection difference. Later layers still diverge.

For Q4_K_M, the first eight raw prefill rows have relative L2 error `1.97e-7` after layer 0. In layer 1, the router probabilities differ by `7.92e-7` and the two runtimes choose the same expert IDs in the same order. The routed expert output differs by `4.10e-5`, and the shared expert output differs by `1.29e-7`. The residual error reaches `2.36e-5`.

An isolated replay used the saved layer 1 `ffn_norm` rows, the same selected expert IDs and the original weights. It ran the shared Rust kernels and the pinned ggml CPU kernels for Q4_K gate/up, SwiGLU and Q6_K down. Gate/up and SwiGLU differed by at most `5.14e-7` relative L2. One Q8_K activation code changed at the down input in each of two cases, position 0 expert 14 and position 3 expert 19. The worst down-projection error was `1.98e-3` with each runtime's own inputs and `6.59e-8` when both used the same SwiGLU input. This attributes the first sizeable expert projection difference to the Q8_K rounding boundary.

In layer 2, the error rises from `1.73e-4` at the input of the attention output projection to `1.75e-3` at its output, and reaches `2.88e-3` in the block residual. Re-quantizing the two saved inputs to that projection with the Q8_K contract changes 88 codes over the first eight rows. The selected expert sets match through layer 2 across both prefill blocks. The first set difference is at layer 3, position 1, where Rust selects `115` and llama.cpp selects `37` with a reference cutoff gap of `0.00310`. The sets differ in 207 of 417 comparable prefill token-layer pairs.

The BF16 mmap smoke loaded and evaluated the official 30.03 GB file on the 16 GiB host. The pinned llama.cpp BF16 CPU matmul rounds activations before the dot product. Switching the model to rounded BF16 activations with native SIMD reduced the worst RMSE from `0.186343` to `0.168771`. The dense gate still fails. F16 uses F32 activations for both prefill and decode, as in the pinned reference. That mode has a separate batch regression.

Reference-only comparisons to BF16 used the first two raw positions with identical histories. The worst RMSE for Q8_0 and Q4_K_M relative to BF16 was 0.315423 and 0.760792 respectively. All three reference files selected `[242,42]` at those positions. These cross-format numbers measure the difference between weight formats and use no Rust logits.

The official Transformers BF16 reference used the publisher safetensors, Transformers 5.25.0, Torch 2.11.0 and Accelerate 1.16.0 with eager CPU attention and experts and decoder layers offloaded to disk. Prompt IDs and greedy IDs `[242,42]` match. RMSE is `0.247403` and `0.202956`, above limits `0.061654` and `0.059742`. This independently confirms the BF16 GGUF drift and does not use llama.cpp as the only reference.

## Host Vulkan

The default Vulkan path is the tested host scheduler. Regular projections and routed-expert gate/up/down can run on Vulkan while attention, KV, expert routing, rank-order weighted reduction and the LM head run on CPU. This is the behavior used by the Q2_K, Q3_K_S, IQ4_XS and Q4_K_M host receipts above.

Prepared selected-expert dispatch covers 17 packed formats: Q2_K, Q3_K, Q4_K, Q4_0, Q4_1, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL and IQ4_XS. Q8_K activation quantization is shared across a heterogeneous gate/up group. Q4_K, Q5_K and Q6_K execute all selected slots in one dispatch, with Q4_K/Q5_K using the cooperative kernel. Q8_0 and the other block formats use their projection-specific activation contract. The focused performance regression suite passed on MoltenVK and exercises changing selected-expert IDs, multiple row groups, shared and per-slot activation layouts, mixed-format fallback, descriptor capacity and arena bounds.

The cooperative Q4_K and Q5_K pipelines now take 26 push-constant words (104 bytes within the shared 128-byte layout). The first 22 words retain the ordinary projection layout. `matmul_rows_push` zeroes the four additional expert words for ordinary decode. An all-slot expert projection supplies the count, ID offset, slots per token and a slot sentinel. This dispatch is shared with legacy single-token Q4_K/Q5_K decode. Cross-model latency on real weights and coverage on other drivers are tracked in the [roadmap](../../../docs/develop/TODO.md#medium-priority).

`LinearExecutor::new_with_prepared_lowbit_device` opts MiniCPM5 into the prepared Q8_K activation contract for Q2_K, Q3_K and supported IQ projection weights. The standard constructor preserves the existing eligibility rules. The synthetic prepared projection test compares CPU and Vulkan at one and five rows, including mixed formats. The real Q2_K host run above matched the fixture's IDs on MoltenVK and exceeded the full-vocabulary tolerance. The remaining checks include Q2_K shape and device selection under Auto, per-format numerical coverage and CPU/device performance on other GPUs.

The GitHub `0ce4d93` Vulkan job reached `scripts/vulkan-shaders.sh check` on Ubuntu 26.04, where glslang 16.2.0 emitted a different `sigmoid_moe_route` module body. The review rebuild uses glslang 16.2.0 for that module. The complete script now passes locally with glslang 16.2.0 and SPIRV-Tools 2026.1, covering 132 rebuilt modules and 289 manifest entries after merging `8565a61`. The earlier glslang 16.7.0 check reported a compiler-dependent `nemotron_moe_route` difference. Evidence is `target/minicpm5-oracle/review-7639023164/merged-shaders.log`.

## Resident Vulkan

The resident graph is experimental and requires the explicit `RMI_MINICPM5_DEVICE_GRAPH=1` opt-in. It uploads immutable weights once and keeps attention, KV, sigmoid routing, selected experts and the LM head on Vulkan. It is separate from the default host scheduler and has no default or automatic enablement.

IQ2_XXS completed a two-step real-weight run with 275 Vulkan submissions. All attention, KV, route, routed-expert and LM-head scopes reported Vulkan. Initialization took `29.248 s`, inference took `105.826 s` and total wall time was `109.999 s`. The run selected `[80942,12149]` while llama.cpp and Rust CPU selected `[80942,7614]`. Resident-versus-CPU RMSE is `0.342883` and `0.444832`, so the full-vocabulary gate fails.

Q4_K_M completed the weight upload in `58.320 s` and initialized in `58.395 s`, then failed with `GPU dispatch timed out`. The total command wall time was `341.02 s`. No Q4_K_M resident parity result is claimed. Synthetic F32/F16 KV tests cover chunked prefill, decode and cross-request weight reuse.

## Host Vulkan performance

The performance audit at `0ce4d93` used the official Q4_K_M GGUF, four threads, F16 KV, prefill batch 8, 20 prompt tokens, temperature zero, seed 42, thinking disabled and greedy 64-token completion with three measured requests per policy. Each policy completed a one-token request including upload and one discarded 64-token warmup before measurement. The table reports medians. The benchmark binary has SHA-256 `58992d7a3655ba6fe0fa063fd1993c7e8d57fec0f117e7ca5934d3211043d0bc`. Its `Cargo.toml`, `Cargo.lock`, `build.rs`, `src/` and `shaders/` tree has a combined SHA-256 of `3a192d3bb49c3f8aa702d61e0e0521d20fdea9aa23d4f1ffd2ae5664a133f045`. The host scheduler keeps routing and rank-order reduction on CPU while selected-expert gate/up/down run on Vulkan.

The model server was assigned the highest throughput and latency tiers with `taskpolicy`. `ToDesk_Session` was temporarily moved to background QoS and restored after the run. Other system activity was not controlled, so these results are not claimed to be absolutely noise-free.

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

Disk and page-cache states varied across runs. The integrated Q4_K_M chat CLI runs took 25.00 s on Rust CPU, 38.27 s with Auto and 33.66 s with Vulkan. Those runs predate the host expert executor and are retained as historical measurements. The retained BF16 raw baseline with rounded activations took 98.289 s in Rust and 121.738 s in llama.cpp for prefill plus one decode. [Timing receipts](performance.json)

The final long-context Q4_K_M CPU/F16 run used 2,048-token context and 64-token prefill chunks. It processed 1,068 prompt tokens, selected `[129968,1497]`, and reached RMSE `0.242536` and `0.261934`. Rust took `699.123 s`, including `698.506 s` inference, while llama.cpp took `441.021 s`. The final Q3_K_S chat runs took `9.74 s` on CPU and `7.16 s` on host Vulkan. Q2_K host Vulkan took `42.74 s`; IQ4_XS took `80.92 s` on CPU and `152.66 s` on host Vulkan. The official Transformers BF16 reference loaded in `209.15 s` and spent `51.38 s` and `20.32 s` on its two measured rows. The IQ2_XXS resident run is reported in [Resident Vulkan](#resident-vulkan). These are single-run measurements with varying page-cache and load conditions.

## Export coverage

All 31 wrapper presets now have a metadata-only dense-GGUF conversion dry-run on the publisher BF16 source. The earlier batch covered 30 presets, and `Q1_0` was added after the review with its own 418-tensor dry-run. Each visited 418 tensor records. The Q4_K_M plan estimated 8688.67 MiB of tensor data. The quantizer reported that Q2_K_S, IQ1_S/M, IQ2_XXS/XS/S/M and IQ3_XXS/XS need an importance matrix to export.

`target/minicpm5-oracle/full-export/export-summary.json` records 12 verified full exports and 18 not run from the original 30-preset queue. Every verified export read back 418 tensors with the expected GGUF type. Its historical Q3_K_S inference links predate the packed-bit-plane fix; the final Q3_K_S receipts above supersede them. `Q1_0` is now exposed by the converter and has a 418-tensor dry-run, but it has not completed a full export or real-weight inference.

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

The 18 presets without a completed export are Q4_1, Q5_0, Q5_1, Q3_K_M, Q3_K_L, Q4_K_S, Q5_K_S, Q6_K, IQ1_S, IQ1_M, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_XS, IQ3_S, IQ3_M and IQ4_NL. Q6_K is incomplete rather than merely unstarted. Its log stopped while converting tensor 246 of 418 (`blk.16.ffn_down_exps.weight`) and has no exit receipt. It is not counted as verified.

Q1_0 is supported by the pinned quantizer as file type 40 and is now exposed by the MiniCPM5 converter's `FILE_TYPES` table. Its dry-run visited all 418 tensors; it is not counted among the 12 verified exports because no full export or real-weight inference was completed. The dry-run evidence is `target/minicpm5-oracle/full-export/q1_0-dry-run.log`.

The 17-format Vulkan coverage below is an operator and dispatch matrix. It does not imply that those presets have completed full-model exports.

## Verification and regressions

The self-review fixed the template's trailing newline, digit isolation before whitespace splitting, and the nucleus sampler's probability normalization and temperature order. It added explicit errors for unsupported attention layouts, `I2_S` projection weights, and unsupported CLI modes and HTTP input. Later review fixed XML control-token passthrough, Q3_K packed bit-plane decoding, batch F16 activation precision and resident-graph device scopes. The performance review added shared Q8_K activation quantization, Q4_K/Q5_K/Q6_K all-slot selected-expert dispatch, Q4_K/Q5_K cooperative kernels, Q6_K workgroup-grid correction, Q8_0/block-format per-projection activation, cross-session expert weight reuse and Auto fallback to CPU experts. Tests exercise causal chunking and decode with each KV storage type, F16 projection input precision, expert selection at tied cutoffs, tokenizer and sampling regressions, XML fragments split across SSE chunks and tool-result continuation.

The final default `cargo test --locked --profile release-fast --lib` run passed 2,251 tests with 156 ignored and zero failures. The Vulkan-feature suite passed 2,423 tests with 380 ignored and six failures. All six failures reproduce at clean baseline `127a815`: two Z-Image NEON bit-pattern checks, one Gemma4 chunk-state test and three Nemotron-H Vulkan scalar checks. The Python harness passed 24 tests with the official Q8_0 vocabulary-only probe enabled. The Rust XML prompt/parser regressions and the all-dense strict-Vulkan startup regression are included in the library suite, and the real Q4_K_M HTTP tool fixture passed 4 of 4 cases. The final two existing binaries built with `parity-trace,vulkan`. `cargo metadata` still reports the same nine binary targets.

The tokenizer opt-in is selected only for `minicpm5_moe`. The F16 kernel mode for unrounded activations across a batch is explicit. The text-only request policy is selected by the new architecture. The before/after CLI regression used the [MiniCPM5-1B F16 GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-GGUF) (`20b64e81d1ea0e6a225c729057a84f6086162471`, SHA-256 `68c40b08b1242754a107b9510af89aa75b10c75843ca7844643c70956b7f1e3d`). On CPU with F32 KV, the base and adapted builds produced identical prompt and generated IDs with zero logit error across 48 rows for `hi  123456\n  café\t你好` in benchmark and chat modes. In the pre-review regression, a fresh raw and chat rerun compared 44 logit rows and again found zero differences.

The shared-kernel Qwen3-0.6B Q8_0 regression matched prompt and generated token IDs on CPU and on host Vulkan with F16 KV. In the pre-review regression it again produced 24 byte-identical full-logit rows on CPU and four on Vulkan. The captured prompt and output text also match. CLI stdout is not byte-identical only because its model-load and elapsed-time lines differ. Evidence is `target/minicpm5-oracle/postmerge-qwen3-regression/summary.json`.

### PR review and upstream merge

After merging `8565a61`, `operator_indices_match_shader_modules` verified the Q4_0 tiled accumulate kernel at index 98 and sigmoid MoE routing at 99. All 11 focused MoltenVK tests passed, including Q4_0 tiled prefill, Q4_K and Q5_K decode, prepared low-bit dispatch, selected experts and resident attention. With the Vulkan loader and ICD set explicitly, the full suite produced the same six failures as `0ce4d93`. Local logs are under `target/minicpm5-oracle/review-7639023164/` in `vk-focused.log`, `vk-molten.log` and `baseline-vulkan.log`.

The official Q4_K_M HTTP run covered automatic and four-thread execution. Responses returned the GGUF F32 value `0.949999988079071` for omitted and null `top_p`, and `1.0` for explicit `1` over SSE. Chat, Messages and Responses rejected zero, `1.00000001` and a numeric string respectively before generation. Legacy MiniCPM5-1B kept its warning and ignore behavior. Across this sampling regression, 14 full-vocabulary rows matched the prior build exactly. The JSON and SSE tool tests passed both the initial call and the follow-up containing the tool result. See `sampling.log` and `xml-tools/summary.json` in the same directory.

The merged CPU/F32 KV chat run matched llama.cpp prompt IDs and greedy IDs `[531,33,6093,33]` across CLI, HTTP JSON and SSE. The maximum RMSE was `0.310684` across all three entry points. Both JEV transports agreed on the single and grouped choices. The full-vocabulary comparison still exceeded the preset tolerances. See `merged-chat/summary.json` in the review directory.

## Coverage and limitations

| Capability and weights | Execution | Entry points | Current evidence |
| --- | --- | --- | --- |
| Q8_0, Q4_K_M, Q4_0 and BF16 | CPU | CLI, and JSON/SSE where recorded | Exact sampled IDs. The retained Q4_K_M, Q4_0 and BF16 full-logit gates fail |
| Q4_K_M | Default Auto and strict host Vulkan | CLI, JSON, SSE, single and grouped JEV, server performance | Exact IDs and candidate choices. Regular projections and routed experts can run on Vulkan. CPU attention, KV, routing, rank-order reduction and LM head remain on CPU. Full-logit gates fail |
| Q4_K_M long context | CPU / F16 KV | CLI, 1,068 prompt tokens | Exact IDs. Full-logit gates fail |
| Q3_K_S | CPU and strict host Vulkan / F16 KV | CLI, JSON and SSE | Exact IDs. Full-logit gates fail |
| Q2_K | Strict host Vulkan / F16 KV | CLI, JSON and SSE | Exact IDs. Full-logit gates fail |
| IQ4_XS | CPU and strict host Vulkan / F32 KV | CLI, JSON and SSE | Exact IDs. Full-logit gates fail |
| F32 and F16 dense exports | CPU / F32 KV | Raw CLI | Exact IDs. Stock llama.cpp fails RMSE. The expert-ID tie diagnostic passes |
| Official HF BF16 | CPU, Transformers 5.25.0 | Raw CLI comparison | Exact IDs. Full-logit gates fail |
| MiniCPM5 XML tools | CPU / F32 KV | Chat JSON, SSE and tool-result continuation | 4/4 real HTTP cases and focused Rust prompt/parser regressions pass. 231-token first prompt and 70-token continuation match llama.cpp |
| Prepared selected-expert Vulkan | MoltenVK | Focused operator and server tests | 17 packed formats. Q8_K is quantized once per heterogeneous group. Q4_K/Q5_K/Q6_K use one all-slot dispatch. Mixed formats fall back to per-projection activation. CPU remains faster on the 16 GiB M4 |
| Experimental resident Vulkan | Explicit `RMI_MINICPM5_DEVICE_GRAPH=1` | CLI | IQ2_XXS completes but fails IDs and numerical gates. Q4_K_M times out |
| Other real-weight formats | CPU or Vulkan | Not run | Shared kernels exist for the 17 packed formats, but full export or inference coverage is incomplete |

The model remains `Experimental`. Stock llama.cpp full-vocabulary tolerances fail for the real-weight cases reported above. The resident graph is opt-in and has no production parity claim. Q4_K_M resident prefill timed out on MoltenVK after `58.320 s` upload and `58.395 s` initialization. IQ2_XXS resident completed but selected `[80942,12149]` instead of `[80942,7614]`. On this 16 GiB M4, Auto and strict Vulkan are `2.643x` and `2.877x` slower than CPU for the final hot-server comparison.

Full export is 12 verified and 18 not run in the original queue. Q6_K is incomplete at tensor 246 of 418. `Q1_0` is now exposed by the converter wrapper but has only a dry-run and is not counted as a full export. Real-weight inference is still absent for many of the unexported presets. Device validation is limited to MoltenVK 1.4.2 on Apple M4. Q5_0 and Q5_1 are accepted by the shared prepared-selection gate but are not in the current 17-format focused execution matrix. Legacy GLM-4 and Sophon real-weight regressions remain unverified, while Qwen3 and MiniCPM5-1B are covered above.
