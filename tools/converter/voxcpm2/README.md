# OpenBMB/VoxCPM2 GGUF

Use the [pinned ModelScope files](../../oracle/voxcpm2/sources.json) in one directory. The converter requires NumPy and PyTorch. The Rust runtime uses the resulting GGUF alone.

```sh
m=models/VoxCPM2
python -m tools.converter.voxcpm2.convert "$m" "$m/VoxCPM2-BF16.gguf" --type bf16
python -m unittest tools.converter.voxcpm2.test_convert
```

The output directory must exist. Choose a new file name for each export. Storage choices are `bf16` (default), `f32`, `f16`, `q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k` and `q6_k`. See [exports.json](../../oracle/voxcpm2/exports.json) for sizes, hashes, tensor counts and sorted layout digests.

- `contract.py` specifies every source name and shape. The network has 577 BF16 tensors. The 420 attention and feed-forward matrices across 28 base, 8 residual, 12 local encoder and 12 diffusion layers use the requested storage. All 157 other tensors keep their original BF16 values, except in the all-F32 export. F32 widens the source exactly. F16 can round tiny weights. Block formats use the repository quantizers on whole rows.
- The export stores the weights only. The runtime keeps F32 activations and F32 KV for every storage, so the F16 export rounds the stored matrices and nothing else.
- AudioVAE has 312 source tensors. The converter verifies the integer sample-rate boundaries and uses the encoder mean for inference. It omits the unused log variance head and folds convolution weight normalization offline. All 233 resulting `audio_vae.*` tensors remain F32, including transposed convolution weights and rate embeddings.
- GGUF dimensions reverse PyTorch dimensions. Original network names are unchanged. `general.architecture` is `voxcpm2`, `general.file_type` and `voxcpm2.converter_version` (1) are UINT32. `voxcpm2.format` is the lowercase storage name. `voxcpm2.config.json`, `voxcpm2.tokenizer.json` and `voxcpm2.tokenizer_config.json` embed the original JSON. The separate tokenizer configuration is needed for literal special tokens.

[Usage](../../../docs/usage/voxcpm2.md) · [Independent export audit and inference checks](../../oracle/voxcpm2/README.md)
