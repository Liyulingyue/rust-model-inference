# Qwen4 self-review

Scope: experimental short-context CPU adaptation. No additional executable targets and no external inference backend. Qwen4's HC/PLE graph is in the Qwen4 module; the changes in the previous trunk supply the weights, state and two operators shared by the hybrid decoders.

## Fixed findings

- **Wrong PLE history on generation:** the enum dispatch originally dropped the token IDs, so all positions hashed a placeholder. Put token history in the session scratch, require one ID per PLE row, roll back token and convolution history on error, and reset both with the session. The synthetic test covers bulk prefill, retry after a recurrent error and token-wise decode.
- **Wrong multimodal RoPE layout and PLE stand-in:** select the interleaved RoPE sections for Qwen4; replace projected-row placeholder IDs with the configured PLE image token (EOS if absent). Equal text axes alone would not catch the RoPE error.
- **Split GGUF validation:** reject malformed metadata, wrong ordinals/count and duplicate tensors before inference; use indexed tensor lookup. Six synthetic cases and both actual UD-Q4_K_S shards passed.
- **FP8 converter layout and metadata:** tile the GDN value heads before quantizing, emit llama.cpp numeric metadata types, distinguish CONTROL tokenizer markers, preserve the PLE image ID and convert the two MTP gamma vectors. Tested against synthetic payloads and the official 33-shard header inventory.
- **Late or ignored requests:** cap the advertised and runtime context before generation, reject unsupported speculative modes, explicit non-F32 KV and embedding mode. In the raw session, strict Vulkan does not fall back to a different model path.
- **Optional shared expert:** skip the empty gate projection for checkpoints without a shared expert. The projection group for checkpoints with a shared expert is unchanged.

## CPU QSA follow-up review

- The indexer is local to Qwen4. The shared CPU attention receives optional original-KV row lists; GDN and older attention routes still use their original graph (Qwen3.5 trunk, its MTP path, and SenseNova pass no row list).
- The pinned graph uses the completed-block budget with an unconditional incomplete tail, not a context cap. Added real reduced-budget and stock 2,080-row oracle tests, and rejected unordered logical time rather than silently sorting a layout the session does not support.
- Apple M3 Max was enumerated by MoltenVK. Native Vulkan cannot reuse the Qwen3.5 graph unchanged: Qwen4 needs HC and PLE operators, a distinct GDN norm/output gate, an indexed sparse attention cache and selection shader path, and raw MoE branch output with real mixed expert formats. The real PLE table exceeds the device's 4.29 GB storage binding; a GPU implementation needs segmented storage or mixed CPU gather. See [coverage matrix](../../../docs/develop/QWEN4.md).

## Mixed Vulkan head follow-up review

- Kept strict Vulkan rejection, CPU default and the generic Qwen35 guard unchanged. The only exception is a Qwen4-local adapter, gated on explicit Auto opt-in and a validated Q8 activation contract.
- Review caught and fixed misleading legacy-policy CPU traces and invalid hidden rows being quantized on fallback. The model now validates the actual input/output tensor shape at load and rejects non-finite input before either projection. Failed device results are not reported as accepted; CPU recomputes from the same hidden row.
- Real Q6_K and Q8_0 vocabulary tests check all 248,320 values per step using tolerances. HTTP JSON/SSE and a no-ICD fallback were exercised. The first upload is costly per HTTP request and the Q8_0 warm path does not improve this sample; no default enablement or general end-to-end speedup is claimed.

## CPU MTP follow-up review

- The appended block loads its own HC/QSA/MoE weights and grouped norms. The runtime uses the target's pre-mixer HC residuals, not JEV's mixed hidden row. Ordinary and stripped checkpoints retain the same forward path.
- Target verification batches are bounded by row capacity and prefill chunk size. On rejection the runtime restores GDN and PLE, then replays accepted token IDs; it never exposes speculative KV/QSA suffixes. The draft cache is overwritten using committed target results. Unit tests inspect both caches' continuation across partial acceptance and a failed target scan.
- Tightened preflight: wrong hidden/shape or unsupported backend/mode does not enter the graph. Temperature checks reject both JSON and SSE before generation. Older backends retain the default preflight behavior. Scoped real short comparisons and the MTP-on/off Q8 chat-oracle caveat are in [validation](validation.md).

## Official BF16 and vision follow-up review

- Routed experts now honor the Qwen4 BF16 input narrowing contract with the existing SIMD-capable kernel. The shared Qwen3.5/Edge0 defaults remain unchanged. The new fixture checks all three selected expert views against an explicit rounding case.
- Three actual exports identify format-specific outcomes instead of extrapolating Q8_0. Q4_0/Q4_1 generation and transport work, but the Chinese greedy gate fails. BF16 score RMSE decreases on both samples without forcing reference accumulation order.
- Actual PLE gather IDs from both runtimes show that a whole-image oracle batch eliminates the discrete mismatch without eliminating the first-token difference. Do not copy the oracle chunk-boundary dependency into the Rust PLE contract. See [vision diagnostics](vision.md).

## Current upstream rerun

- Kept the historical oracle separate and verified the newer isolated CPU binary reports the exact new commit.
- Updated only the Qwen4 draft hidden normalization and per-token stream projection. A synthetic nonuniform-stream regression distinguishes flat from per-stream RMS; existing draft/target state and rollback tests still pass.
- Reran real Q4/Q8 MTP on/off and JSON/SSE against the newer reference; target parity passes for the pinned 18-input/10-output sample. Kept the Q4_0/Q4_1 Chinese and same-image first-token gates failed. See [new oracle results](upstream-recheck.md).

## ARM scheduling and grouped-image follow-up

- Reverted only the upstream ARM paired-row scheduling hunk in an isolated CPU library. Both real Q4 prompts recover all historical output IDs and top log-probabilities; the Q4_0 phase trace measures small early differences that grow at later layers. This documents a reference sensitivity, not Rust parity, and leaves the official comparison on the unmodified build.
- The Q4_1 input-sum regression uses an offset-only weight and distinguishes the Q8_1 float/prepared path from the raw Q8_0 prequantized entrypoint. No production accumulation rules changed.
- The shared grouped JEV expected-score helper now also serves weighted image HTTP responses from the same prepared option values as CLI. Real CPU CLI/HTTP matched choice, probability and score; unweighted requests preserve absence of the score field. No changes to model routing or weights.

## Draft cache-only replay review

- Trunk calls and older MTP paths explicitly request full attention. Only Qwen4's discarded replay outputs take the new cache-only return, after the same F32 K/V store. It still projects Q/K/V using the same group to avoid changing cache arithmetic. QSA appends the same physical keys and completed-block pools before dropping query work. Explicit tests cover overwriting a suffix and reading the subsequent sparse proposal with full-output replay as the control.
- Opt-in traces record sparse physical prefix/selection counts and exact draft input/prefill carries, without using float bit-equality as an acceptance gate. Two real weights were directly replayed through the current reference with identical prior hidden states; see [matched MTP replay](upstream-recheck.md).

## Internal Vulkan final mixer

- The new fixture uses one arena/command for per-stream RMS with distinct gamma, native prepared down/up, gated stream averaging and vocabulary projection. The existing model session lookup and all CPU mixed-hidden rows are untouched; no public CLI/HTTP routing or whole-model Vulkan coverage is claimed.
- Real checkpoint tests load only four tensors, use both synthetic input and same-checkpoint pre-mix activations, and check the full 248,320 scores, discrete ID, and device submissions/transfers. The mapped path exposes no intermediate host read; the CPU-side result changes only after successful, finite readback. A separate F32 fixture verifies stages and rejection after a real submit, and a Q8 multirow fixture exercises strided activations.
- Shared changes are limited to factoring the previous arena constructor; existing head ABI and CPU operators remain unchanged. See [hardware validation](vulkan-hc.md) for the scoped results and existing local Nemotron shader rebuild mismatch.

## Regression and coverage

- Rebased onto upstream `692955bbd`. The same host/profile ran `cargo test --locked --profile release-fast --lib`: upstream **2,148 passed / 0 failed / 154 ignored**, initial branch **2,161 / 0 / 154**; after QSA and GDN follow-up **2,165 / 0 / 154**; after CPU MTP **2,171 / 0 / 154**; after BF16 expert activation correction **2,172 / 0 / 154**, after MTP upstream correction **2,173 / 0 / 154**, and after the grouped-image score and Q4_1 activation regressions **2,175 / 0 / 154**, and after cache-only speculative replay **2,176 / 0 / 154**.
- `cargo check --locked --all-targets --features parity-trace,vulkan` compiled. Full-model Vulkan remains unimplemented. The opt-in Auto follow-up dispatches only the validated Q6_K/Q8_0 LM head. The rest of the model and its state remain CPU-only. The follow-up uses CPU operator dispatch and the Qwen4-specific GDN normalization. A/B repros of the original failure were run on real Q4 and Q8 weights; both pinned short-prompt lanes now pass. Old models' full-checkpoint parity was not rerun.
- [Validation](validation.md) records exact text IDs, numerical error for lossy arithmetic, real CLI/HTTP text/vision and JEV single and grouped text smoke. Later [vision diagnostics](vision.md) compare same-image logits (first token remains divergent) and grouped image JEV values between CLI and HTTP (pass). [Coverage matrix](../../../docs/develop/QWEN4.md) separates this from unexecuted precisions, full-model Vulkan, and remaining MTP/QSA boundaries.

## Model ownership follow-up

- Qwen4 has its own constructor, GGUF metadata, weights, scratch, forward, QSA, MTP, and direct tests under `models/qwen4`. Its draft implementation is an ordinary Qwen4 module, not a source-path include mounted under Qwen3.5. Qwen3.5's public trunk path remains a re-export for compatibility.
- Shared GDN, dense attention, MoE and session mechanics stay in `models/qwen35/trunk`; Qwen4-specific metadata, loaders, scratch, forward, QSA and MTP live in `models/qwen4`. The shared assembler/session keeps only narrow Qwen4 dispatch hooks, and each constructor rejects the other architecture before reading tensors.
- This refactor does not enable the experimental HC Vulkan session graph or change the original opt-in vocabulary head. The unfinished integration is separate from the ownership fix.
- Compared the pre-move and post-move release-fast CPU executables against the exact same real weights and inputs. Both UD-Q4_K_S and official FP8→Q8_0 matched all 4 generated IDs in plain and MTP modes; the Q4 image matched all 4 IDs too. The 26 corresponding 248,320-element target rows (including available MTP verifier rows) had observed maximum absolute error 0 and relative RMSE 0. This tests the refactor, not a new claim of cross-engine visual parity.
- Real UD-Q4_K_S HTTP checks passed: MTP JSON/SSE text and usage agreed (18 prompt and 6 completion tokens); the same image grouped JEV selected Red/A with the previous weighted score 0.9999886751. Full local Rust suite and Vulkan/parity all-target check passed.

## Opt-in Vulkan session integration

- Qwen4 scratch owns adapter selection, reset and disable state; no changes to the Qwen3.5 or shared hybrid trunk. Keep CPU hidden publication and MTP verification independent from the optional output graph.
- Fail closed to CPU on incompatible devices/formats and submit/readback errors. A strengthened device test checks the failed compute submission count, absence of partial readback, uninterrupted CPU PLE/hidden state and the next token before reset. The legacy head regression and pure policy test both pass.
- Verified 72 device CLI/HTTP rows on real Q4/Q8, no-ICD fallback, strict rejection, MTP routing and weighted image JEV. [Commands and numbers](vulkan-session.md).
