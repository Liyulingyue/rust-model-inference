# Majorana 1 oracle and reproduction

Majorana 1 is the `SyzygyResearch/Majorana-1` ModelScope release. Its packed
text weights use `inkling_packed_v1` and the existing `inkling2_loop` runtime
contract. The publisher excludes the vision tower and MTP drafter. This
adapter therefore exports the text backbone only and rejects missing or
unverified materialized shards before conversion.

## Pins and assets

The ModelScope revision is `8d58a811097f32dabe9507a4e10b4baafc1e74f8`.
The complete file manifest and SHA-256 values are in
`tools/converter/majorana_1/source.json`. The publisher decoder is checked
against the manifest before it runs. The text packed payload is 5,587,433,034
bytes and the complete source safetensors set is checked after every download.

The conversion oracle is llama.cpp commit
`e18d1b21505423004e48b85403e3c699407e97c1`. The converter checks the SHA-256
of its five Python exporter files. Build the oracle with CPU backends only and
keep the source checkout outside this repository if desired.
For Q4_K and IQ4_NL, build `llama-quantize` from a Git checkout at the same
commit. The converter checks the pinned quantizer source files and the commit
embedded in the binary's build info, so a local build from that commit works
on other platforms and compilers. Build it with:

```bash
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout e18d1b21505423004e48b85403e3c699407e97c1
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build llama.cpp/build --target llama-quantize -j
```

## Materialize and export

Run these commands from the repository root. Model files belong on the model
volume. A stopped materialization can be resumed with the same output path.

```bash
python3 -m tools.converter.majorana_1.materialize \
  models/Majorana-1 models/Majorana-1/materialized --threads 6

python3 -m tools.converter.majorana_1.materialize \
  models/Majorana-1 models/Majorana-1/materialized --threads 6 --resume

python3 -m tools.converter.majorana_1.convert \
  models/Majorana-1/materialized \
  models/Majorana-1/gguf/Majorana-1-BF16.gguf \
  --llama-cpp /path/to/llama.cpp --outtype bf16 --threads 4
```

The converter also accepts `f32`, `f16`, and `q8_0`. `q4_k` and `iq4_nl`
first create a checked BF16 GGUF and then call the pinned llama.cpp quantizer.
The 1,152-wide expert down projection keeps a Q8_0 fallback in the Q4_K
export because a 256-value K block cannot divide that row width.

## Alignment

Use the same prompt, tokenizer, greedy sampling, thread count, and F32 KV
format for both implementations. The exact tokenizer fixtures are the prompt
`The capital of France is` and the Unicode fixture from
`tools/oracle/inkling2/README.md`. Compare six full 200,058-value logits steps
on the reference-fed token history. Token IDs and tokenizer IDs are exact
checks. The shared comparator uses relative L2 ≤ 0.02 and KL ≤ 0.01 for logits.
The comparator exits with status 0 for BF16 CPU and 1 for mixed Q4_K on CPU
and Vulkan. See the per-step errors and the separate quantization measurement
in [validation.md](validation.md).

```bash
RMI_INKLING_MODEL=models/Majorana-1/gguf/Majorana-1-BF16.gguf \
RMI_INKLING_PROMPT=/tmp/majorana-prompt.txt \
RMI_INKLING_ORACLE_IDS=/tmp/majorana-reference.ids \
RMI_INKLING_THREADS=8 RMI_INKLING_KV=f32 RMI_INKLING_COMPUTE=cpu \
RMI_PARITY_TRACE=/tmp/majorana-rust.jsonl \
RMI_PARITY_FILTER=inkling2.logits \
cargo test --locked --profile release-fast --features parity-trace --lib \
  models::inkling2::forward::real_weight_oracle -- --exact --ignored --nocapture

python3 tools/oracle/inkling2/compare.py \
  /tmp/majorana-reference.ids /tmp/majorana-reference /tmp/majorana-rust.jsonl
```

The CLI, HTTP JSON, SSE, JEV, CPU, Auto, and strict Vulkan checks reuse
`tools/oracle/inkling2/check_interfaces.py`. Auto must record a Vulkan
submission when the device is available. With the ICD hidden, Auto must report
CPU and strict Vulkan must fail explicitly.

## Scope and remaining validation

The native packed format is an offline source format. Runtime support is
provided through the materialized GGUF export. The source release does not
contain the vision or MTP tensors, so those components remain unavailable for
this model asset. The current evidence and every unverified matrix row are
recorded in `validation.md`.
