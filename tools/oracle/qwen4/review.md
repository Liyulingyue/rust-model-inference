# Qwen4 self-review

Scope: experimental short-context CPU adaptation. No additional executable targets and no external inference backend. Qwen4's HC/PLE graph is in the Qwen4 module; the changes in the previous trunk supply the weights, state and two operators shared by the hybrid decoders.

## Fixed findings

- **Wrong PLE history on generation:** the enum dispatch originally dropped the token IDs, so all positions hashed a placeholder. Put token history in the session scratch, require one ID per PLE row, roll back token and convolution history on error, and reset both with the session. The synthetic test covers bulk prefill, retry after a recurrent error and token-wise decode.
- **Wrong multimodal RoPE layout and PLE stand-in:** select the interleaved RoPE sections for Qwen4; replace projected-row placeholder IDs with the configured PLE image token (EOS if absent). Equal text axes alone would not catch the RoPE error.
- **Split GGUF validation:** reject malformed metadata, wrong ordinals/count and duplicate tensors before inference; use indexed tensor lookup. Six synthetic cases and both actual UD-Q4_K_S shards passed.
- **FP8 converter layout and metadata:** tile the GDN value heads before quantizing, emit llama.cpp numeric metadata types, distinguish CONTROL tokenizer markers, preserve the PLE image ID and convert the two MTP gamma vectors. Tested against synthetic payloads and the official 33-shard header inventory.
- **Late or ignored requests:** cap the advertised and runtime context before generation, reject unsupported speculative modes, explicit non-F32 KV and embedding mode. In the raw session, strict Vulkan does not fall back to a different model path.
- **Optional shared expert:** skip the empty gate projection for checkpoints without a shared expert. The projection group for checkpoints with a shared expert is unchanged.

## Regression and coverage

- Rebased onto upstream `692955bbd`. The same host/profile ran `cargo test --locked --profile release-fast --lib`: upstream **2,148 passed / 0 failed / 154 ignored**, branch **2,161 / 0 / 154**.
- `cargo check --locked --all-targets --features parity-trace,vulkan` compiled. Device execution remains unimplemented; CPU and CPU-only Auto yielded the same first four ranked logit rows for Hello. CPU SIMD vs scalar and old models' full-checkpoint parity were not measured in this round.
- [Validation](validation.md) records exact text IDs, numerical error for lossy arithmetic, real CLI/HTTP text/vision and JEV single and grouped text smoke. Image logits and grouped image JEV were not compared. [Coverage matrix](../../../docs/develop/QWEN4.md) separates this from unexecuted formats, GPU, MTP and long QSA.
