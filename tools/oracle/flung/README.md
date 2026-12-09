# FLUNG-8B oracle

## Fixed inputs

- Official repository: `black-forest-labs/flung-8b`
- Local directory: `models/FLUNG-8B/`
- `model.safetensors`: 18,064,204,440 bytes
- SHA-256: `44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e`
- Reference implementation: the unmodified `modeling_flung.py` and
  `generation_flung.py` shipped in the checkpoint directory.
- Python environment: `models/.venv` (torch 2.15.0+cpu, transformers).

## Prompt contract

For a single user message the official renderer produces:

```text
<|im_start|>user
Hello! Reply briefly.<|im_end|>
<|im_start|>assistant
```

Token IDs (Qwen2/Qwen3 BPE, 13 tokens):

```text
[151644, 872, 198, 9707, 0, 17841, 26753, 13, 151645, 198, 151644, 77091, 198]
```

The Rust CLI hard-codes this no-tools/no-thinking template and uses the same
`tokenizer.json`.

## Commands

Rust:

```bash
cargo build --profile release-fast --bin rust-model-inference
target/release-fast/rust-model-inference.exe \
  --model models/FLUNG-8B \
  --prompt "Hello! Reply briefly." \
  --steps 2 --max-tokens 128 --threads 8 \
  --compute cpu --temp 0.3 --top-p 0.9 --seed 1973
```

GGUF conversion and CLI:

```bash
models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py   models/FLUNG-8B models/FLUNG-8B-BF16.gguf --type bf16
models/.venv/Scripts/python.exe -I tools/converter/flung/convert.py   models/FLUNG-8B models/FLUNG-8B-Q4_0.gguf --type q4_0

target/release-fast/rust-model-inference.exe   --model models/FLUNG-8B-BF16.gguf   --prompt "Hello! Reply briefly."   --steps 2 --max-tokens 128 --threads 8   --compute cpu --temp 0.3 --top-p 0.9 --seed 1973
```

Official PyTorch (same 2-step recipe, CPU, 8 threads):

```bash
models/.venv/Scripts/python.exe -I - <<'PY'
import torch
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(8)
p = "models/FLUNG-8B"
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
model = AutoModel.from_pretrained(p, trust_remote_code=True, torch_dtype=torch.bfloat16)
r = model.generate_chat(
    [{"role": "user", "content": "Hello! Reply briefly."}], tok,
    steps=2, stable_stop=2, max_new_tokens=128,
    temperature=0.3, top_p=0.9, seed=1973,
)
print(r["text"])
print(r["reply_ids"])
PY
```

## Status

- Rust real-weight 2-step/128-token CLI run: **passed**; output
  `Hello! How can I help you today?` (9 reply tokens, 1 block, 2 forwards,
  reply IDs `[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30]`).
- Official PyTorch 2-step run: **passed**, identical text and identical 9
  reply token IDs; `nfe_per_block=2.0`, generation 954.62 s after a 24.37 s
  load.
- Rust real-weight 4-step/32-token CLI run: **passed**; output
  `The capital of France is Paris.`
- GGUF BF16 (17 GB, SHA-256
  `23102cb64fd85b878aa6dc8aed3f2d8c1b0c75132ce9d2b14e37c1d123a94e75`):
  **passed**, same 9 reply IDs as safetensors/official.
- GGUF Q4_0 (4.8 GB, SHA-256
  `a6ea8fd7d36dba54b84e8eaea85a7563c6ac1792d0c7aef819c17a0ea7dc0dd3`):
  **passed**; 2-step first token changes `Hello`→`Hi` (9707→13048), other 8
  IDs identical; 4-step capital prompt matches BF16 exactly.
- Q4_K_M conversion: writer implemented, not completed in this run (Python
  reference quantization is slow on 9B parameters).
- HTTP `/v1/chat/completions`: **passed** non-streaming; `stream=true` is
  rejected with 400. The response reports 13 prompt / 9 completion tokens.
- Strict Vulkan BF16: **passed**, same 9 reply IDs; linear projections,
  attention and the `expected_state` embedding projection run on the RTX
  3060 Ti. The 18 GB weights cannot stay resident on 8 GB, so this path took
  535.48 s and is a correctness/reference path.
- Strict Vulkan Q4_0: **passed**, same 9 reply IDs as BF16; 2-step/32 took
  about 7.1 s, 4-step/32 took 11–18 s, and 64-step/128 took 213.77 s after
  expected-state prewarm and BF16 radix top-p. The 4.8 GB weights,
  expected-state table and attention arena stay resident; this is the target
  GPU format for 8 GB.
- 64-step full (`--steps 64 --stable-stop 0`): **passed**, 64 forwards,
  `Hello! How can I assist you today?`, `elapsed=729.83s`.
- Tokenizer/template: **passed** (13 prompt tokens, IDs above).
- Token-level oracle for this prompt/recipe: **passed**; both implementations
  produce the same 9 IDs.
- Numerical logit/checkpoint oracle: **not run**. The two implementations use
  different random generators, so this token match is evidence for the tested
  2-step path, not a general bit-exact guarantee. A fixed-`x_t` logits
  comparison is the next step.
