# Majorana 1 converter

This converter validates and materializes the packed `SyzygyResearch/Majorana-1`
release, then delegates the GGUF tensor mapping to the pinned llama.cpp
Inkling 2 exporter. The source manifest in `source.json` fixes every packed
file by size and SHA-256. Materialization writes bounded safetensors shards and
a `materialized.json` receipt. Interrupted runs can resume from `.partial`
shards with `--resume`. Every partial shard records the source-manifest and
decoder SHA-256 in its safetensors metadata. Resume rejects shards from a
different manifest or decoder, discards trailing shards that contain an
incomplete expert layer or dense-phase tensors, and restarts from the last
complete layer. The materialization lock and the publish lock are advisory
`flock`s, so a killed process does not leave a lock that blocks the next
run. The lock files stay behind on purpose: only the advisory lock decides
whether an export is running.

The materialized checkpoint must contain the full dense tensor contract plus
all 24 expert banks. The GGUF exporter checks architecture metadata, tokenizer
metadata, loop metadata, required trunk/control tensors, expert shapes, and
standalone scale errors before publishing the output file.

The release has no vision tower or MTP tensors. Those components are not
materialized or silently substituted from another model. Q4_K and IQ4_NL use a
`llama-quantize` built from a Git checkout of llama.cpp at
`e18d1b21505423004e48b85403e3c699407e97c1`. The converter verifies the pinned
quantizer source files and the commit embedded in the binary, so a local build
from the same source commit works across platforms and compilers:

```bash
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout e18d1b21505423004e48b85403e3c699407e97c1
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build llama.cpp/build --target llama-quantize -j
```

Pass the resulting binary with `--llama-quantize llama.cpp/build/bin/llama-quantize`.
The binary must come from a Git checkout so its build info embeds the commit;
a source archive built without Git reports `commit unknown` and is rejected.
