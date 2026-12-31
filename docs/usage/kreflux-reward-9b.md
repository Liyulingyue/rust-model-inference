# Kreflux-Reward-9B

Kreflux-Reward-9B is a text-only Qwen3.5 scalar reward model for ranking
candidate responses to the same prompt. It performs one prefill pass and
returns one raw logit; it does not generate tokens.

## Contract

- Architecture: `qwen35` (32 layers: 24 GatedDeltaNet + 8 full attention).
- Head: `score.weight [1, 4096]`, mapped to GGUF
  `cls.output.weight [4096, 1]`.
- Prompt: the checkpoint's own `chat_template.jinja` with one `user` and one
  `assistant` message, `add_generation_prompt=false`, `enable_thinking=false`.
- Tokenizer: Qwen3.5 BPE with NFC normalization, no BOS, EOS `<|im_end|>`.
- Score: last non-pad token after final RMSNorm, projected to one raw scalar.
  Scores are relative within a prompt and are not probabilities.
- Context: 262,144 tokens. Default scoring truncation is left-truncation to
  4,096 tokens, preserving the response and final `<|im_end|>\n`.
- Inputs: text only. The vision tower is absent from the checkpoint.

## Conversion

```bash
python -m tools.converter.kreflux_reward.convert \
  /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B \
  --llama-cpp /Volumes/ROG银-2T/llm_models/llama.cpp-b96806d \
  --outfile /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B-Q4_K.gguf \
  --quant q4_k
```

`--quant` accepts `bf16`, `f16`, `f32`, `q8_0`, `q4_k`, `q5_k`, and `q6_k`.
The converter validates the exact 427-tensor BF16 source inventory and keeps
the scalar head unquantized in block-quantized exports.

## CLI

The existing `--rerank` capability maps `--rerank-query` to the prompt and
each `--rerank-doc` to a candidate response:

```bash
target/release-fast/rust-model-inference \
  --model /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B-Q4_K.gguf \
  --rerank \
  --rerank-query "How can I return a sorted copy of a Python list called values without changing the original?" \
  --rerank-doc "Call sorted(values). It returns a new list and leaves values unchanged." \
  --rerank-doc "Call values.sort(). It sorts the original list in place." \
  --compute cpu
```

For Kreflux, the output `relevance_score` column is the raw reward logit.
`--rerank-max-tokens` is a token cap for this model (default 4096; `0` means
the full context). `--rerank-instruction`, `--thinking`, and `--mmproj` are
rejected rather than silently ignored, as are `--embedding` and an explicit
non-F32 `--kv-cache`.

## HTTP

Start the existing server; it detects the explicit Kreflux reward markers and
serves `/v1/rerank`:

```bash
target/release-fast/rust-model-server \
  --model /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B-Q4_K.gguf \
  --host 127.0.0.1 --port 8080 --threads 8 --compute cpu

curl -sS http://127.0.0.1:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{
    "query":"How can I return a sorted copy of a Python list called values without changing the original?",
    "documents":[
      "Call sorted(values). It returns a new list and leaves values unchanged.",
      "Call values.sort(). It sorts the original list in place."
    ],
    "top_n":2
  }'
```

`max_tokens_per_doc` has the same token-cap semantics as the CLI flag for
Kreflux. The response field remains `relevance_score` for compatibility with
the existing rerank schema; for this model it is the raw scalar reward logit.

## Compute

`--compute cpu`, `--compute auto`, and strict `--compute vulkan` use the
existing Qwen3.5 hybrid trunk. The scalar head runs on the host after the
trunk. The KV cache remains F32 and explicit `--kv-cache f16` is rejected;
weight storage follows the GGUF tensor types.
The HTTP backend keeps the default 4,096-token session resident, so Vulkan
weights are uploaded once at startup rather than once per request; explicit
larger token caps use a fresh session for that request. Auto reports the
actual backend through `RMI_COMPUTE_TRACE=1`, and strict Vulkan fails instead
of silently falling back to CPU.
See [the validation report](../../tools/oracle/kreflux_reward/validation.md)
for the tested formats, numerical metrics, and timing.

## Limits

- No JEV mode: the model returns one uncalibrated scalar, not per-option label
  logits or probabilities.
- No embedding mode: the reward head defines the task; `--embedding` is
  rejected instead of returning trunk hidden states as embeddings.
- No multimodal input: the checkpoint stripped the vision tower.
- Scores from different prompts are not calibrated against each other.
