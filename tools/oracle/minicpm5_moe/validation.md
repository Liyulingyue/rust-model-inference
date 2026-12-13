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

### Q4_K_M reference arithmetic

The opt-in `RMI_MINICPM5_GGML_ORDER=1` CPU path follows ggml's ARM accumulation order for F32 router projections, Q4_K and Q6_K dots, F32 KV value reduction, K-quant SwiGLU and routed expert summation. On M4 with official Q4_K_M, both four-step CLI fixtures passed the existing lossy gate with `--stable-router-ties`. All eight rows of 130,560 logits had zero observed RMSE and maximum absolute error.

The stock llama.cpp run with the same arithmetic exceeded tolerance. Chat matched `[531,33,6093,33]` with worst RMSE 0.306231. Raw diverged at step three, `[242,42,51478,1309]` versus `[242,42,130063,242]`, with worst RMSE 0.461264. At layer 3, position 5, experts 92 and 143 tied at 221.92269897460938. Rust chose 92 by ascending ID and the stock sort chose 143. The diagnostic changes how the reference resolves exact ties. Default CPU arithmetic still matches both short greedy sequences on the recorded fixtures and exceeds the stock logit tolerances.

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

Prepared selected-expert dispatch covers 19 packed formats: Q2_K, Q3_K, Q4_K, Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL and IQ4_XS. Q8_K activation quantization is shared across a heterogeneous gate/up group. Q4_K, Q5_K and Q6_K execute all selected slots in one dispatch, with Q4_K/Q5_K using the cooperative kernel. Q8_0 and the other block formats use their projection-specific activation contract. The focused performance regression suite passed on MoltenVK and exercises changing selected-expert IDs, multiple row groups, shared and per-slot activation layouts, mixed-format fallback, descriptor capacity and arena bounds.

The cooperative Q4_K and Q5_K pipelines now take 26 push-constant words (104 bytes within the shared 128-byte layout). The first 22 words retain the ordinary projection layout. `matmul_rows_push` zeroes the four additional expert words for ordinary decode. An all-slot expert projection supplies the count, ID offset, slots per token and a slot sentinel. This dispatch is shared with legacy single-token Q4_K/Q5_K decode. Cross-model latency on real weights and coverage on other drivers are tracked in the [roadmap](../../../docs/develop/TODO.md#medium-priority).

`LinearExecutor::new_with_prepared_lowbit_device` opts MiniCPM5 into the prepared Q8_K activation contract for Q2_K, Q3_K and supported IQ projection weights. The standard constructor preserves the existing eligibility rules. The synthetic prepared projection test compares CPU and Vulkan at one and five rows, including mixed formats. The real Q2_K host run above matched the fixture's IDs on MoltenVK and exceeded the full-vocabulary tolerance. The remaining checks include Q2_K shape and device selection under Auto, per-format numerical coverage and CPU/device performance on other GPUs.

The GitHub `0ce4d93` Vulkan job reached `scripts/vulkan-shaders.sh check` on Ubuntu 26.04, where glslang 16.2.0 emitted a different `sigmoid_moe_route` module body. The review rebuild uses glslang 16.2.0 for that module. The complete script now passes locally with glslang 16.2.0 and SPIRV-Tools 2026.1, covering 132 rebuilt modules and 289 manifest entries after merging `8565a61`. The earlier glslang 16.7.0 check reported a compiler-dependent `nemotron_moe_route` difference. Evidence is `target/minicpm5-oracle/review-7639023164/merged-shaders.log`.

## Resident Vulkan

The resident graph is experimental and requires the explicit `RMI_MINICPM5_DEVICE_GRAPH=1` opt-in. It uploads immutable weights once and keeps attention, KV, sigmoid routing, selected experts and the LM head on Vulkan. It is separate from the default host scheduler and has no default or automatic enablement.

The early Q4_K_M run timed out after a 58.32 s upload. The `95dbdf4` rerun already finished the 23-token prompt and four-token decode in 49.785 s using 821 submissions. During this round the first eight-row prefill again hit the device timeout under memory pressure. The scheduler now bounds first-chunk submissions to one layer, batches later chunks and reuses packed expert activations. The 60 s fence limit applies throughout. The same cold HTTP request then completed in 48.184 s and all three measured 64-token requests completed. Other system activity varied between runs.

On the F32 KV chat fixture the resident CLI used 79 submissions. CLI, JSON and SSE matched the prompt and generated `[531,33,6093,33]`. Their full-vocabulary RMSE values were `0.238138`, `0.344900`, `0.236989` and `0.272281`. All exceed the preset tolerance. The host and resident paths now share the expert recorder, including per-slot scratch reuse for strided down projections. The 64-lane Q8_K reduction preserves the first maximum by merging adjacent ranges. Sigmoid routing computes probabilities in parallel and retires each winner in scratch. The two-row routing test checks 160 candidates, 16 selections, equal negative scores and sticky invalid status.

On IQ2_XXS with F16 KV, matching the ARM dot-product accumulation order reduced GPU versus CPU relative L2 from `0.1287/0.1404` to `0.1197/0.1218`. Against llama.cpp RMSE changed from `0.268260/0.431784` to `0.378772/0.360596`. The second greedy choice still differs, `[80942,12149]` versus `[80942,7614]`. A SIMD SiLU experiment changed the first CPU token and was reverted. Local receipts are under `target/minicpm5-oracle/resident-perf/` in `cold-check/summary.json`, `cold-iq.jsonl`, `ref-cpu.jsonl` and `cold-all.json`.

Before adding the fine-grained expert checkpoints, the resident F32 KV run with hidden-state tracing completed CLI, JSON and SSE with matching greedy IDs `[531,33,6093,33]`. All three stayed above tolerance. CLI reached worst RMSE 0.344900 and recorded 202 submissions including per-layer trace boundaries. See `resident-perf/verified-resident/summary.json` under the local oracle directory.

### IQ2_XXS same-history replay

On the IQ2_XXS F16 KV prompt `A` with IDs `[0,54]`, CPU and llama.cpp generated `[80942,7614]`. The host Vulkan scheduler generated `[7829,7069]`. Replaying 7829 in llama.cpp also yielded 7069. Host RMSE was 0.322752 and 0.310029 on the matching histories. Resident Vulkan generated `[80942,12149]` with RMSE 0.378772 and 0.360596. All four rows exceeded the lossy gate.

On the last prefill row, hidden-state relative L2 against CPU first exceeded `1e-5` at zero-based layer 1 for resident Vulkan (0.001742) and layer 8 for host Vulkan (0.004167). Switching both Vulkan SwiGLU paths to the reference exponential moved the host discrepancy to layer 5 and changed the resident first token to 7829. That experiment was reverted. The layer traces locate the divergence within the model.

The first routed layer amplified a rounding difference on the second prompt token. Requantizing the two captured FFN inputs changed one Q8_K code out of 2,048. At zero-based index 205 the scaled CPU value was 13.5000782 and the resident value was 13.4999752, producing codes 14 and 13. Relative L2 against CPU was `3.12e-6` at FFN normalization, `9.91e-7` at router logits and `0.005248` across the 16 expert outputs before reduction.

Replaying the 16 CPU-selected experts with the resident codes and CPU scales reduced relative L2 against resident output to `2.04e-6`. Using both resident codes and scales reduced it to `7.08e-8`. Changing only the scales left it at `0.005247`. This isolates the amplification to the input quantization boundary. A four-lane packed KV dot experiment still rounded the input to 13 and increased second-step logit relative L2 against CPU from 0.122 to 0.157. The experiment was reverted. The upstream source of the small FFN input difference remains open.

Local receipts in `target/minicpm5-oracle/resident-perf/` include `verified-iq2.jsonl`, `verified-iq2-host.jsonl`, `ref-cpu.jsonl`, `iq2-replay-host.request.json` and `iq2-replay-metrics.json`.

## Current server performance

On Apple M4 with 16 GiB and MoltenVK 1.4.2, the release-fast server used official Q4_K_M, four threads, F16 KV, batch 8, 20 prompt tokens and 64 generated tokens. Each policy ran a cold one-token request, a 64-token warmup and three measured one-token and 64-token pairs. Completion throughput includes prefill. Estimated decode divides 63 by the difference between the two warm medians.

| Policy | Cold 1 token (s) | Warm 1 token (s) | Warm 64 tokens (s) | Completion tok/s | Estimated decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 13.318 | 0.722 | 3.613 | 17.712 | 21.788 |
| Resident Vulkan | 23.291 | 2.606 | 6.606 | 9.688 | 15.749 |
| Host Vulkan | 23.161 | 2.729 | 7.649 | 8.367 | 12.804 |
| Auto | 22.943 | 2.423 | 5.627 | 11.373 | 19.659 |

All four policies completed the three measured requests without a fence timeout. Resident throughput exceeded host Vulkan by 15.8%. CPU achieved 1.83 times the resident throughput. The gap on the one-token request accounted for 1.884 s of the 2.993 s gap on the full request. CPU and Auto produced the same text. Both Vulkan paths diverged from CPU at character 185. Each policy repeated its output over the three trials. The final server ran with tracing disabled. The two earlier runs measured 13.818 and 2.440 tok/s on CPU and 4.448 and 4.552 tok/s on resident Vulkan. Concurrent system activity varied between runs.

Cold expert dispatch now gives the down projection a separate fence for all-slot kernels. Host routing reuses compact IDs and reads directly into the existing routed scratch. A staged hidden-state read during resident tracing now uses the live command buffer to avoid reacquiring its submission lock. The staged read test ran on MoltenVK using an explicit staging buffer. Discrete GPU hardware remains untested.

The local series are `resident-perf/tracefinal-all.json`, `resident-perf/verified-all.json` and `resident-perf/aligned-all.json`. The corresponding model hashes, binary hashes and samples are in [performance.json](performance.json).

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

Resident throughput exceeded host Vulkan by 30%. CPU achieved 2.77 times the resident throughput. The resident graph saved 2.47 s on the warm one-token request. Estimated decode rates were close for the two Vulkan paths. Auto varied from 9.84 to 20.87 s. Each policy repeated its own output across all three trials. CPU and Auto agreed. Both Vulkan outputs first differed from CPU at character offset 185. System load varied, with CPU medians ranging from 3.25 to 17.21 s across attempts. Use the within-run comparison for these settings. The raw timings are in `performance.json`.

## Historical host Vulkan performance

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

The additional two-step CPU chat sweep matched all 24 prompts and 22 greedy sequences. Q5_K_M and IQ1_M differed at the first step. All 24 exceeded the full-vocabulary tolerances. The CLI ran with four threads, prefill batch 8, F32 KV and a 512-token context. Each row compares Rust with the pinned llama.cpp build on the same local export. Greedy columns show free-running IDs. After a divergence the logit comparison uses the Rust prefix for both implementations. The seven presets covered by earlier fixtures use their original settings above.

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

The final default `cargo test --locked --profile release-fast --lib` run passed 2,252 tests with 156 ignored and zero failures. The Vulkan-feature suite passed 2,427 tests with 382 ignored and six failures. All six failures reproduce at clean baseline `127a815`: two Z-Image NEON bit-pattern checks, one Gemma4 chunk-state test and three Nemotron-H Vulkan scalar checks. All thirteen focused Vulkan checks passed, including the submission budget and fence failure regressions. The Python harness passed 25 tests with the official Q8_0 vocabulary-only probe enabled. The Rust XML prompt/parser regressions and the all-dense strict-Vulkan startup regression are included in the library suite, and the real Q4_K_M HTTP tool fixture passed 4 of 4 cases. The final two existing binaries built with `parity-trace,vulkan`. `cargo metadata` still reports the same nine binary targets.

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
| Prepared selected-expert Vulkan | MoltenVK | Focused operator and server tests | 19 packed formats. Q8_K is quantized once per heterogeneous group. Q4_K/Q5_K/Q6_K use one all-slot dispatch. Mixed formats fall back to per-projection activation. Throughput varies with memory pressure on the 16 GiB M4 |
| Experimental resident Vulkan | Explicit `RMI_MINICPM5_DEVICE_GRAPH=1` | CLI, JSON and SSE for Q4_K_M, CLI for IQ2_XXS | Q4_K_M matches four IDs. IQ2_XXS diverges at step two. Both exceed logit tolerances |
| Additional 24 local exports | CPU / F32 KV | Chat CLI | All prompts and 22 greedy sequences match. All exceed logit tolerances |

The model remains `Experimental`. Stock llama.cpp full-vocabulary comparisons exceed preset tolerances. Resident execution requires explicit opt-in. Hardware results cover MoltenVK 1.4.2 on Apple M4. Legacy GLM-4 and Sophon real-weight checks remain open.
