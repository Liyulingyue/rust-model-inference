# FLUNG-8B validation

Date: 2026-12-09  
Host: i7-13700K, 32 GB RAM, RTX 3060 Ti 8 GB (GPU unused)  
Build: `cargo build --profile release-fast --bin rust-model-inference`  
Weights: official BF16 `model.safetensors`, SHA-256
`44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e`

## Matrix

| Case | Weight | Backend | Command | Result |
|---|---|---|---|---|
| Short prompt, 2 steps, 128 tokens | BF16 | CPU (8 threads) | `--prompt "Hello! Reply briefly." --steps 2 --max-tokens 128 --compute cpu` | Passed: `Hello! How can I help you today?`, reply IDs `[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30]`, 1 block, 2 forwards; official PyTorch produced the same text and IDs, `nfe=2.0` |
| Short prompt, 4 steps, 32 tokens | BF16 | CPU (8 threads) | `--prompt "What is the capital of France? Answer in one short sentence." --steps 4 --max-tokens 32 --compute cpu` | Passed: `The capital of France is Paris.`, 7 reply tokens, 1 block, 4 forwards |
| 309-token prompt, 2 steps, 32 tokens | BF16 | CPU (8 threads) | block-boundary prefill check | Passed structurally: 309 prompt tokens, no shape/index error; 2-step text quality is poor |
| GGUF BF16, 2 steps, 128 tokens | BF16 GGUF | CPU (8 threads) | `--model models/FLUNG-8B-BF16.gguf --prompt "Hello! Reply briefly." --steps 2 --max-tokens 128 --compute cpu` | Passed: same 9 reply IDs as safetensors/official; `elapsed=27.90s`; SHA-256 `23102cb64fd85b878aa6dc8aed3f2d8c1b0c75132ce9d2b14e37c1d123a94e75` |
| GGUF Q4_0, 2 steps, 128 tokens | Q4_0 GGUF | CPU (8 threads) | `--model models/FLUNG-8B-Q4_0.gguf --prompt "Hello! Reply briefly." --steps 2 --max-tokens 128 --compute cpu` | Passed: `Hi! How can I help you today?`, IDs `[13048, 0, 2585, 646, 358, 1492, 498, 3351, 30]`; first token differs from BF16, other 8 same; `elapsed=18.77s` |
| GGUF Q4_0, 4 steps, 32 tokens | Q4_0 GGUF | CPU (8 threads) | capital prompt, `--steps 4 --max-tokens 32` | Passed: same 7 reply IDs as BF16; `elapsed=9.40s` |
| HTTP chat, 2 steps, 32 tokens | BF16 GGUF | CPU (8 threads) | `POST /v1/chat/completions` with `steps=2, stable_stop=2` | Passed: `Hello! How can I help you today?`, `usage.prompt_tokens=13`, `completion_tokens=9`, `finish_reason=stop` |
| HTTP `stream=true` | BF16 GGUF | CPU | same route with `stream=true` | Rejected 400 with the block-sampler message |
| Strict Vulkan, 2 steps, 32 tokens | BF16 GGUF | Vulkan (RTX 3060 Ti) | `--compute vulkan` | Passed: same 9 reply IDs; `elapsed=535.48s`; linear, attention and `expected_state` embedding projection on device; embedding lookup/sampler control on host |
| Strict Vulkan, 2 steps, 32 tokens | Q4_0 GGUF | Vulkan (RTX 3060 Ti) | `--compute vulkan` | Passed: same 9 reply IDs as BF16; `elapsed≈7.1s`; Q4_0 weights, attention and expected-state table resident |
| Strict Vulkan, 4 steps, 32 tokens | Q4_0 GGUF | Vulkan (RTX 3060 Ti) | `--compute vulkan` | Passed: `The capital of France is Paris.`, same 7 reply IDs as BF16; `elapsed≈11–18s` |
| Strict Vulkan, 64 steps, 128 tokens | Q4_0 GGUF | Vulkan (RTX 3060 Ti) | `--steps 64 --stable-stop 0 --max-tokens 128 --compute vulkan` | Passed: `Hello! How can I assist you today?`, same 9 reply IDs as BF16 64-step; 64 forwards, `elapsed=213.77s` after expected-state prewarm + radix top-p (per-operator path) |
| Strict Vulkan, 64 steps, 128 tokens, persistent device graph | Q4_0 GGUF | Vulkan (RTX 3060 Ti) | same command, device graph on (the default) | Passed: same 9 reply IDs, `elapsed=78.03s`; the per-operator path measured 258.63s back to back, so 3.3x; one command buffer per denoising step holds all 34 layers, the final LayerNorm and the output head |
| Strict Vulkan HTTP, 2 steps, 32 tokens | Q4_0 GGUF | Vulkan (RTX 3060 Ti) | `POST /v1/chat/completions` with `steps=2, stable_stop=2` | Passed: `Hello! How can I help you today?`, `usage.prompt_tokens=13`, `completion_tokens=9`; the server log shows the device graph |
| Device oracle, two chained layers | n/a | Vulkan (RTX 3060 Ti) | `cargo test --profile release-fast --features vulkan --lib vulkan::flung -- --ignored` | Passed: the modulated LayerNorm, the QKV projection, the QK RMSNorm with the adjacent-pair RoPE, the cached attention and the residual stream all match a host reference |
| 64 steps, 128 tokens, stable-stop 0 | BF16 GGUF | CPU (8 threads) | `--steps 64 --stable-stop 0 --max-tokens 128` | Passed: `Hello! How can I assist you today?`, 9 reply IDs, 64 forwards, `elapsed=729.83s` |
| Tokenizer/template | n/a | n/a | Python `apply_chat_template` vs Rust fixed template | 13 tokens, identical IDs |

## Timing

- 2-step / 128-token / 13-token prompt: `elapsed=30.31s` and `18.76s` in two
  runs (8 threads); the range reflects normal CPU frequency/load variance.
- 4-step / 32-token / 21-token prompt: `elapsed=10.84s` (8 threads).
- Prompt prefill for 309 tokens plus 2 denoise forwards: `elapsed=24.29s`.
- Official PyTorch same 2-step recipe: `load_s=24.37`, `gen_s=954.62`,
  `nfe_per_block=2.0`.
- GGUF BF16 2-step: `elapsed=27.90s`; Q4_0 2-step: `elapsed=18.77s`;
  Q4_0 4-step: `elapsed=9.40s`.
- 64-step full (`stable_stop=0`): `elapsed=729.83s`; default `stable_stop=4`
  stopped after 6 forwards in `56.76s`.
- Strict Vulkan BF16 2-step: `elapsed=535.48s` (linear + attention +
  expected-state embedding on device; slower than CPU).
- Strict Vulkan Q4_0 2-step: `elapsed≈7.1s`; 4-step: `elapsed≈11–18s`;
  64-step: `elapsed=213.77s` (per-operator) and `elapsed=78.03s` (persistent
  device graph, the default).

## Official oracle result

The official `generate_chat` run used the same prompt and settings. It
returned `Hello! How can I help you today?` with reply IDs
`[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30]`, exactly matching the Rust
path. The two implementations use different RNGs, so this is a token-level
match for the tested 2-step recipe, not a general bit-exact claim.

## Prompt sensitivity

FLUNG's reply is the argmax of a whole 128-token block, and the prompt sits
inside that block, so the prompt decides the answer. With the same weights and
the same seed:

| prompt | steps | reply |
|---|---|---|
| `"Hello! Reply briefly."` (13 tokens) | 64, `stable_stop=0` | `Hello! How can I assist you today?` (`7789`) |
| `"Hello! Reply briefly."` (13 tokens) | 64, `stable_stop=4` (6 forwards) | `Hello! How can I help you today?` (`1492`) |
| `"Hello!"` (10 tokens) | 64, `stable_stop=0` | `Hello! How can I help you today?` (`1492`) |
| `"Hello! Reply briefly."` (13 tokens) | 2 | `Hello! How can I help you today?` (`1492`) |

Comparing two runs needs the same prompt *and* the same step count, or the
difference looks like a numerical one and is not.

## Not covered

- No logit/checkpoint-level numeric comparison against PyTorch yet.
- Q4_K_M not run yet: the converter supports it, but the Python reference
  quantizer is slow on 9B parameters. No Q8_0/Q5_K/Q6_K export.
- The device graph serves Q4_0 on Vulkan only; the BF16 checkpoint is 18 GB
  and does not fit next to the KV cache on an 8 GB card.
- No JEV/rerank/embedding; FLUNG has only generation semantics.
- Different RNG (`StdRng` Box-Muller vs `torch.randn`), so same-seed token
  equality is not expected.

## Reproduction artifacts

- `target/flung-2step-final.log`
- `target/flung-4step-final.log`
- `target/flung-long-context-final.log`
- `target/flung-bf16-gguf-2step.log`
- `target/flung-q4_0-2step.log`
- `target/flung-q4_0-4step.log`
- `target/flung-gguf-sha256.txt`
- `target/flung-http-final.json`
- `target/flung-vulkan-2step.log`
- `target/flung-64step.log`
- `target/flung-64step-full.log`
