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

## Regression and coverage

- Rebased onto upstream `692955bbd`. The same host/profile ran `cargo test --locked --profile release-fast --lib`: upstream **2,148 passed / 0 failed / 154 ignored**, initial branch **2,161 / 0 / 154**; after QSA and GDN follow-up **2,165 / 0 / 154**.
- `cargo check --locked --all-targets --features parity-trace,vulkan` compiled. Device execution remains unimplemented; CPU-only Auto was verified in the first pass. The follow-up uses CPU operator dispatch and the Qwen4-specific GDN normalization. A/B repros of the original failure were run on real Q4 and Q8 weights; both pinned short-prompt lanes now pass. Old models' full-checkpoint parity was not rerun.
- [Validation](validation.md) records exact text IDs, numerical error for lossy arithmetic, real CLI/HTTP text/vision and JEV single and grouped text smoke. Image logits and grouped image JEV were not compared. [Coverage matrix](../../../docs/develop/QWEN4.md) separates this from unexecuted formats, GPU, MTP and long QSA.
