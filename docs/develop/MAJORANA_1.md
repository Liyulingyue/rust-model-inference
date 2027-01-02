# Majorana 1

Majorana 1 is a packed 1.716-bit text release of the Inkling 2 loop model.
The repository supports it through a verified materialization step followed by
the existing `inkling2_loop` GGUF runtime.

```bash
python3 -m tools.converter.majorana_1.materialize \
  models/Majorana-1 models/Majorana-1/materialized --threads 6
python3 -m tools.converter.majorana_1.convert \
  models/Majorana-1/materialized \
  models/Majorana-1/gguf/Majorana-1-BF16.gguf \
  --llama-cpp /path/to/llama.cpp --outtype bf16
target/release-fast/rust-model-inference \
  --model models/Majorana-1/gguf/Majorana-1-BF16.gguf \
  --prompt 'The capital of France is' --max-tokens 6 --temp 0
```

Use `--compute cpu`, `--compute auto`, or `--compute vulkan` with a Vulkan
build. The model is text-only with the published Majorana asset because its
vision and MTP weights are not included. The current validation scope and
remaining matrix rows are in [the oracle record](../../tools/oracle/majorana_1/validation.md).

The BF16 and Q4_K mixed exports have been exercised on real weights. Q4_K keeps
the 1,152-wide expert down projection in Q8_0 because a 256-value K block does
not divide that row width. The Auto and strict Vulkan paths offload the output
projection and leave the loop, attention, routing, and experts on the CPU.

The converter also emits F32, F16, and Q8_0 directly, and the runtime loads
every format the Inkling 2 backbone uses. Those exports have no real-weight
replay yet, so they are supported but unmeasured; the oracle record explains
which row is worth closing first and why the F32 export is not.

Q4_K and IQ4_NL require a `llama-quantize` built from a Git checkout of
llama.cpp at `e18d1b21505423004e48b85403e3c699407e97c1`. The converter verifies
the pinned quantizer source files and the commit embedded in the binary instead
of one platform's executable hash; build instructions are in the
[converter README](../../tools/converter/majorana_1/README.md).
