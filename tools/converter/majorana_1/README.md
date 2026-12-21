# Majorana 1 converter

This converter validates and materializes the packed `SyzygyResearch/Majorana-1`
release, then delegates the GGUF tensor mapping to the pinned llama.cpp
Inkling 2 exporter. The source manifest in `source.json` fixes every packed
file by size and SHA-256. Materialization writes bounded safetensors shards and
a `materialized.json` receipt. Interrupted runs can resume from `.partial`
shards with `--resume`.

The materialized checkpoint must contain the full dense tensor contract plus
all 24 expert banks. The GGUF exporter checks architecture metadata, tokenizer
metadata, loop metadata, required trunk/control tensors, expert shapes, and
standalone scale errors before publishing the output file.

The release has no vision tower or MTP tensors. Those components are not
materialized or silently substituted from another model. Q4_K and IQ4_NL use
the pinned llama.cpp quantizer with SHA-256
`a3e5f5f80d3ad3f5ee9be06ff5263ce3944d63143e10f27a3b0c6cef9d728648`.
