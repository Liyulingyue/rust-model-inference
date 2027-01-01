# Kreflux-Reward-9B

Kreflux-Reward-9B is a text-only Qwen3.5 reward model. The checkpoint keeps
the 32-layer `qwen3_5_text` trunk (24 GatedDeltaNet layers + 8 full-attention
layers) and adds a scalar `score.weight [1, 4096]` head. The shipped chat
template renders a user message and an assistant response, including an empty
`<think>\n\n</think>\n\n` block, with `add_generation_prompt=false` and
`enable_thinking=false`. The final non-pad token's normalized hidden state is
projected to one raw scalar logit. Scores are relative within one prompt and
are not sigmoided or softmaxed.

## Fixed inputs

| Item | Pin |
| --- | --- |
| Model | `Kreflux-AI/Kreflux-Reward-9B` |
| ModelScope weight revision | `9ab32077a19a73b78cf999e66647c3032561b21e` |
| `model.safetensors` | 15,873,433,624 bytes, SHA-256 `70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897` |
| `config.json` | SHA-256 `f9906f80e5250f08c82d6914e10957eca9130ff9d0d062000d4161329a513a6a` |
| `tokenizer.json` | SHA-256 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` |
| `tokenizer_config.json` | SHA-256 `83febe739ecefd99f984f546dfdc10149cedf293b9ee0291b99894341188b613` |
| Tensor contract | 427 BF16 tensors: 425 trunk + embedding + scalar head |
| Converter reference | llama.cpp `b96806d96061049a5b574269b049bf6241d63d46` |
| Official oracle | `torch==2.10.0`, `transformers==5.3.0` |
| Tokenizer | BPE, NFC, Qwen3.5 pre-tokenizer, no BOS, EOS `<\|im_end\|>` |
| Chat template | `chat_template.jinja`, SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |

The source checkpoint has no MTP tensors even though `config.json` retains
`mtp_num_hidden_layers=1`. The converter explicitly disables MTP export so the
GGUF block count remains 32.

## Conversion

```bash
/Volumes/ROG银-2T/llm_models/.venv-kreflux/bin/python \
  -m tools.converter.kreflux_reward.convert \
  /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B \
  --llama-cpp /Volumes/ROG银-2T/llm_models/llama.cpp-b96806d \
  --outfile /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B-BF16.gguf \
  --quant bf16
```

`--quant` accepts `bf16`, `f16`, `f32`, `q8_0`, `q4_k`, `q5_k`, and `q6_k`.
Quantized exports keep `cls.output.weight` in BF16 so the scalar head does not
inherit a block-quantization error. The converter verifies the complete
427-tensor BF16 inventory and the pinned config/tokenizer/template hashes
before invoking the pinned llama.cpp mapping.

The emitted GGUF carries explicit routing metadata:

- `qwen35.classifier.task = "scalar_reward"`
- `qwen35.classifier.prompt_format = "kreflux_reward_v1"`
- `qwen35.classifier.num_labels = 1`
- `qwen35.pooling_type = 3` (last token)
- `tokenizer.ggml.normalizer.nfc = true`

The marker prevents the existing 3-class Qwen3.5 NLI path from being selected
by accident.

## Entries

CLI (the `relevance_score` column is the raw reward logit for this model):

```bash
target/release-fast/rust-model-inference \
  --model /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B-Q4_K.gguf \
  --rerank \
  --rerank-query "How can I return a sorted copy of a Python list called values without changing the original?" \
  --rerank-doc "Call sorted(values). It returns a new list and leaves values unchanged." \
  --rerank-doc "Call values.sort(). It sorts the original list in place." \
  --compute cpu
```

HTTP:

```bash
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

For Kreflux, `max_tokens_per_doc` / `--rerank-max-tokens` is a token cap,
default 4096, with left truncation that preserves the response and final
`<|im_end|>\n`. `0` means the full 262,144-token context. The legacy Qwen3 and
Jina paths keep their word-based cap. `--rerank-instruction` and
`--thinking` are rejected because this checkpoint's template has no
instruction slot and fixes thinking off. `--embedding`, JEV, `--mmproj`, and
explicit non-F32 KV are also rejected.

## Official oracle

```bash
/Volumes/ROG银-2T/llm_models/.venv-kreflux/bin/python \
  tools/oracle/kreflux_reward/oracle.py \
  --model /Volumes/ROG银-2T/llm_models/Kreflux-Reward-9B \
  --output /Volumes/ROG银-2T/llm_models/kreflux-oracle.json
```

The oracle records the rendered chat text, exact token IDs, and one scalar
score per fixed case. Numerical acceptance is declared in
`tests/kreflux_reward.rs`: token IDs must match exactly; BF16 scores must meet
max abs `0.25`, relative L2 `0.05`, cosine `0.998`, and both fixed answer pairs
must retain the correct ordering. The lossy BF16 trunk and matmul path are not
required to be bit-exact.

## Validation

The full format/backend/entry matrix, measured errors, host details, and
same-machine performance comparison are recorded in
[validation.md](validation.md).
