# LuceLoop 26B Fast

The [ModelScope release](https://modelscope.cn/models/Lucebox/Inkling-2-Mini-Fast-GGUF) publishes three text GGUFs. All three share the 2,304-wide Inkling 2 backbone, 24 weight layers, three passes through layers `[6, 18)`, and 48 distinct attention and short-convolution states. There are 128 experts with eight selected per token, an intermediate width of 1,152, a 1,024-token local attention window, and a 200,058-token vocabulary backed by 201,024 weight rows.

| ModelScope file | GGUF architecture | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| LuceLoop-26B-Fast-IQ4_NL.gguf | `inkling2_loop` | 17,627,940,768 | `73f6c03d2e87f65fbd226662c8053eee79d097f87d5063b4c0eb7d2a3f01f684` |
| LuceLoop-26B-Fast-IQ4_NL-16GB.gguf | `inkling2_loop` | 15,034,927,008 | `47607d2c15d8b67c186a5d06a8f6c7d8f478e21b6a0966097e7e5e195bddb5c1` |
| LuceLoop-26B-Fast-UD-Q8_K_XL.gguf | `inkling2` | 22,867,451,616 | `aff01ab7aed4d7275687e1b4f017a14725995cd9570e52ddd4ba20c6b85d7bad` |

The weights use ModelScope revision `28ada33419fef3a84ebc46361dce3cdcfad23b9d`. The 16GB file primarily uses IQ4_NL projection storage. The ordinary IQ4 file uses IQ4_NL experts for the first 20 layers and Q8_0 for the remaining experts and most dense projections. The legacy file uses BF16 dense weights and BF16/NVFP4 experts. NVFP4 expert banks carry per-expert scale tensors.

The legacy header stores attention metadata by visit in execution order. It has two global message-query tables and `loop_attn_*` / `loop_mlp_*` controller names. The mainline header stores attention metadata by physical layer and places four message queries in each repeated layer. Both formats use one cache slot for each visit and share the physical weights on repeated visits.

## Reference builds

Use ggml-org/llama.cpp [`29b52d398b29`](https://github.com/ggml-org/llama.cpp/commit/29b52d398b294509746ec0a3f28948a3107c0213) for the two `inkling2_loop` files and unslothai/llama.cpp [`d4914d3e0220`](https://github.com/unslothai/llama.cpp/commit/d4914d3e02202b7556b4aa905e50d2c476b5f9a0) for the exact legacy file. Mainline at the first pin fails to load the legacy file because it expects a physical layer 24.

From the Rust repository, with the reference source in `$ORACLE` and weights on the validation machine:

```bash
cmake -S "$ORACLE" -B "$ORACLE/build" -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_METAL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build "$ORACLE/build" --target llama -j 8
c++ -std=c++17 -O2 -Wno-deprecated-declarations \
  -I"$ORACLE/include" -I"$ORACLE/ggml/include" \
  tools/oracle/inkling2/llama_logits.cpp \
  -L"$ORACLE/build/bin" -Wl,-rpath,"$ORACLE/build/bin" -lllama -lggml-base \
  -o "$ORACLE/build/inkling-logits"
printf 'The capital of France is' > /tmp/inkling-prompt.txt
"$ORACLE/build/inkling-logits" "$MODEL" /tmp/inkling-prompt.txt \
  /tmp/inkling-reference 6 8 f32 >/tmp/inkling-reference.ids
```

The probe defaults to one-token microbatches and disables weight repacking and flash attention. `INKLING_LLAMA_BATCH=1` enables a 128-token microbatch and `INKLING_LLAMA_REPACK=1` enables weight repacking. `INKLING_LLAMA_CHECKPOINTS=1` dumps intermediate F32 arrays. Context capacity grows to fit the input and the requested decode. Use a fresh output prefix on every capture.

To compare two llama.cpp settings on the same decode history, extract the first run's greedy IDs and pass the file as `INKLING_LLAMA_REPLAY_IDS` on the second run. Use the same prompt and a step count equal to the number of IDs in the file.

```bash
awk '$1 == "step" { print $3 }' /tmp/inkling-reference.ids >/tmp/inkling-replay.tokens
INKLING_LLAMA_REPLAY_IDS=/tmp/inkling-replay.tokens INKLING_LLAMA_REPACK=1 \
  "$ORACLE/build/inkling-logits" "$MODEL" /tmp/inkling-prompt.txt \
  /tmp/inkling-repacked "$(wc -l </tmp/inkling-replay.tokens)" 8 f32 >/tmp/inkling-repacked.ids
```

The second run records its own greedy predictions in `inkling-repacked.ids`. Compare the corresponding F32 arrays with `compare.metrics`.

```bash
RMI_INKLING_MODEL="$MODEL" \
RMI_INKLING_PROMPT=/tmp/inkling-prompt.txt \
RMI_INKLING_ORACLE_IDS=/tmp/inkling-reference.ids \
RMI_INKLING_THREADS=8 RMI_INKLING_KV=f32 RMI_INKLING_COMPUTE=cpu \
RMI_PARITY_TRACE=/tmp/inkling-rust.jsonl RMI_PARITY_FILTER=inkling2.logits \
cargo test --locked --profile release-fast --features vulkan,parity-trace --lib \
  models::inkling2::forward::real_weight_oracle -- --exact --ignored --nocapture

python3 tools/oracle/inkling2/compare.py /tmp/inkling-reference.ids \
  /tmp/inkling-reference /tmp/inkling-rust.jsonl
```

The Rust test checks exact prompt IDs, then feeds the reference's greedy tokens back for subsequent steps. This keeps every logit comparison on the same context even if a prediction changes. A second tokenizer fixture can be checked using `RMI_INKLING_TOKENIZER_PROBE` and `RMI_INKLING_TOKENIZER_IDS`. Capture tokenizer-only IDs with the C++ probe's step count set to zero. The comparator checks all 200,058 values at each step. It reports `greedy_match` and `numeric_pass` separately. The numeric limits are relative L2 ≤ 0.02 and reference-to-Rust KL ≤ 0.01. The combined `pass` field and exit status require both checks. Quantized projections and floating-point reductions are assessed with tolerances.

The six-step short replay uses `The capital of France is`, `The atomic number of oxygen is`, and `请用一句话解释为什么白天的天空通常是蓝色的。`. Store each prompt without a final newline.

The tokenizer fixture is `  中文 Ελληνικά can't é 12345 <|message_model|><|content_text|>`. It starts with two spaces and uses `e` followed by U+0301. The long-context probe uses `" Paris" * 1280 + "."` with no final newline and requests two decode steps. This yields 1,281 prompt tokens and crosses the 1,024-token sliding window.

## Transport checks

```bash
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
python3 tools/oracle/inkling2/check_interfaces.py \
  target/release-fast "$MODEL" cpu /tmp/inkling-cpu --jev
```

The harness uses an ephemeral local port and checks the same direct answer with thinking disabled through the CLI, JSON HTTP, and SSE. It also verifies that context overflow returns HTTP 400. Use both `--kv-cache f32` and `--kv-cache f16` for the generation matrix. With `--jev` it checks single and grouped label scores across CLI and HTTP. JEV uses F32 KV. Labels and response structure are checked exactly. Float fields allow relative tolerance 10⁻⁶ and absolute tolerance 10⁻¹² for rounding during JSON serialization. On a Vulkan host use `--expect-backend Vulkan` for Auto. Set `VK_DRIVER_FILES` to a nonexistent ICD and use `--expect-backend Cpu` to test Auto fallback. The harness checks the backend trace and nonzero device submission counters in the CLI and server logs.

The provided GGUF files require no conversion. The mainline reference includes the `Inkling2LoopModel` converter for original checkpoints. Layer widths and tensor types still need checking when exporting additional quantizations, especially the 1,152-wide expert down projection, which cannot use a 256-element quantization block.

See the [validation record](validation.md) for feature coverage and the [local fixed-token replay results](validation.md#projection-and-attention-follow-up).
