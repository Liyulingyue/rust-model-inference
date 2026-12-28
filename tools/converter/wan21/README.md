# Wan2.1-T2V-1.3B GGUF converter

Run from the repository root with Python 3.11+, `torch`, `numpy`, and `safetensors`
in the repository virtual environment. Download the files listed under `source.files`
in [contract.json](../../../src/models/diffusion/wan21/contract.json) from
[Wan-AI/Wan2.1-T2V-1.3B](https://www.modelscope.cn/models/Wan-AI/Wan2.1-T2V-1.3B)
at the pinned ModelScope revision. The converter
verifies each file's size and SHA256 before it reads the tensors.

```sh
model_dir=${WAN_MODEL_DIR:-models/Wan2.1-T2V-1.3B}
wan_python=${WAN_PYTHON:-.venv/bin/python}
format=${WAN_FORMAT:-bf16}
models/.venv/bin/modelscope download --model Wan-AI/Wan2.1-T2V-1.3B \
  --revision 020b9e59db399efa534e408fb295b14a75700daf --local_dir "$model_dir" \
  config.json diffusion_pytorch_model.safetensors models_t5_umt5-xxl-enc-bf16.pth \
  Wan2.1_VAE.pth google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json \
  google/umt5-xxl/spiece.model google/umt5-xxl/special_tokens_map.json

"$wan_python" -m tools.converter.wan21.convert_wan21 \
  --model-dir "$model_dir" \
  --output "$model_dir/gguf/Wan2.1-T2V-1.3B-$format.gguf" \
  --format "$format"

"$wan_python" -m unittest tools.converter.wan21.test_convert
```

Supported formats are `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`,
`q4_k`, `q5_k`, and `q6_k`. The bundle includes the complete DiT and umT5
encoder, tokenizer JSON, VAE decoder, and post-quantization convolution. Only
the DiT patch projection is reshaped. VAE weights, umT5 relative position
tables, non-matrix tensors, and matrices whose rows are unaligned for the
selected quantization remain F32.

The converter memory-maps checkpoints and encodes tensor payloads in bounded
row chunks. Before publishing the staged GGUF, it reads back the directory
and checks the model metadata, tokenizer SHA-256, complete tensor inventory,
GGUF storage dimensions and tensor types against the contract. A mismatch
leaves both output paths unpublished. The adjacent `.gguf.json` records the
file format, size, SHA-256 and contract SHA-256.
If a ModelScope client cannot resolve a full revision hash, try `--revision master`
and use the converter’s size and SHA-256 checks to verify every source file.
