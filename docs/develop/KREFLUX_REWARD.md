# Kreflux-Reward-9B

Kreflux-Reward-9B is a text-only `Qwen3_5ForSequenceClassification`
checkpoint. It keeps the 32-layer Qwen3.5 text trunk (24 GatedDeltaNet layers
and 8 full-attention layers) and replaces the language-model head with one
`score.weight [1, 4096]` scalar projection. The checkpoint contains 427 BF16
tensors: 425 trunk tensors, the token embedding, and the scalar head. It has
no `output.weight` LM head and no MTP tensors.

## Runtime contract

- `general.architecture=qwen35` with explicit scalar-reward routing metadata.
- Last-token pooling after the final RMSNorm, projected to one raw reward
  logit. Scores are relative within a prompt; no sigmoid or softmax is applied.
- The checkpoint's chat template renders one user message and one assistant
  response with `enable_thinking=false` and no generation prompt.
- BPE tokenizer with NFC normalization, no BOS, EOS `<|im_end|>`, and PAD
  `<|endoftext|>`.
- Default scoring left-truncates to 4,096 tokens; `0` requests the full
  262,144-token context.

## Implementation

The model-specific contract and scoring pipeline live in
`src/models/qwen35/reward.rs`. It reuses `Qwen35Model`, `Qwen35Session`,
`forward_classify`, and the existing Qwen3.5 CPU/Vulkan operators; no new
kernel or binary target is added. Reward sessions use the shared
feature-only Qwen3.5 path, which skips the 248,320-way vocabulary projection
that no scalar-reward caller reads. The scalar head runs on the host after
the trunk. `forward_classify` requests hidden-state collection from the
device because the Vulkan path otherwise returns a stale host buffer.

The CLI uses the existing `--rerank` mode (`--rerank-query` is the prompt and
each `--rerank-doc` is a candidate response). The server uses the existing
`/v1/rerank` route. The response field remains `relevance_score` for schema
compatibility, but its value is the raw reward logit. The default HTTP session
is resident for 4,096 tokens, so its Vulkan upload is reused across requests;
larger explicit caps create a fresh session for that request.

`--rerank-instruction`, `--thinking`, `--mmproj`, `--embedding`, JEV, and
non-F32 KV are rejected because the checkpoint has no instruction slot, fixes
thinking off, is text-only, exposes only a scalar reward task, and currently
uses F32 KV. The legacy Qwen3 and Jina rerank paths retain their scoring
semantics and word-based truncation.

## Conversion

`tools/converter/kreflux_reward/convert.py` validates the pinned source files
and exact 427-tensor BF16 inventory, then delegates Qwen3.5 tensor mapping to
the pinned llama.cpp converter at `b96806d`. It disables the absent MTP block,
maps `score.weight` to `cls.output.weight [4096, 1]`, preserves NFC and the
routing metadata, and emits BF16/F16/F32/Q8_0/Q4_K/Q5_K/Q6_K GGUF files.
Block-quantized exports keep the scalar head in BF16.

## Validation

The format/backend/entry matrix, official Transformers oracle metrics, host
details, and same-machine performance results are in
[validation.md](../../tools/oracle/kreflux_reward/validation.md) and
[performance.json](../../tools/oracle/kreflux_reward/performance.json).

## Residual limits

- The default resident session covers 4,096 tokens. Full-context requests
  allocate KV state proportional to the requested length and can exceed a
  16 GiB host's memory.
- On the tested Apple M4 host, Q4_K Vulkan is functional but much slower than
  CPU; Q8_0 Vulkan is functional and closer to CPU. No separate Qwen3.5 NLI
  checkpoint was available for a real-weight regression run of the shared
  classifier path.
- BF16/F16/F32 GPU paths were not completed on the 16 GiB test host (upload
  timeout or no return within several minutes); the quantized Auto/Vulkan
  paths are the verified device paths.
