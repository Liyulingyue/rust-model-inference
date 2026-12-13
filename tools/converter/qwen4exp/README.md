# Qwen4 FP8 → GGUF 转换器

把 `Qwen/Qwen4-35B-A3B-FP8`（safetensors，FP8 block-scaled 专家权重 + BF16 其余）
转换为 llama.cpp / 本仓库的 `qwen4exp` 架构 GGUF。

## 用法

```bash
# 1) 原始权重（约 60 GB）放到 models/Qwen4-35B-A3B-FP8
#    同时保留 tokenizer-compat/ 下的 tokenizer.json、tokenizer_config.json、chat_template.jinja
# 2) 转文本主模型
python -m tools.converter.qwen4exp.convert \
    models/Qwen4-35B-A3B-FP8 \
    models/Qwen4-35B-A3B-FP8/qwen4-35b-a3b-q8_0.gguf \
    --type q8_0

# 3) 可选：同时导出视觉塔 mmproj（同一份 safetensors 里的 vision tower）
python -m tools.converter.qwen4exp.convert \
    models/Qwen4-35B-A3B-FP8 \
    models/Qwen4-35B-A3B-FP8/qwen4-35b-a3b-q8_0.gguf \
    --type q8_0 \
    --mmproj models/Qwen4-35B-A3B-FP8/mmproj-f16.gguf --mmproj-type f16
```

`--type` 支持 `f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q6_k`（仓库统一格式表）。
输出先写 `*.partial`，成功后发布，且不覆盖已有目标；`modelscope-files.json` 存在时会逐文件校验
大小与 SHA256。

## 转换规则（与 llama.cpp `conversion/qwen4exp.py` 对齐）

- **FP8 反量化**：`F8_E4M3` 字节查 E4M3FN 表；`weight_block_size=[128,128]` 时按
  128×128 块乘 `weight_scale_inv`，其余按 per-tensor `weight_scale`。非 FP8 张量
  （BF16/F32）原样保留。
- **超连接**：`attn_hyper_connection.*` / `mlp_hyper_connection.*` 映射为
  `hc_attn_*` / `hc_ffn_*`；`hc_norm` 为 1-D `[hc*n_embd]`，转换时加 1（Gemma
  zero-centred gamma 约定）；`input_mix_weight_down` 与 `block_inject_weight` 按
  `dim=0` 合并成 `hc_*_down_inject`。
- **GDN**：`in_proj_qkv` / `in_proj_z` 合并为 `attn_qkv_gate`；`beta`/`alpha`
  合并为 `ssm_beta_alpha`；`A_log` 取 `-exp`；`dt_bias` → `ssm_dt.bias`；
  V-head 按 `_LinearAttentionVReorderBase` 重排。
- **QSA**：`indexer.index_qk_proj` 按 `n_heads*head_dim` 切成 `indexer.q_proj` /
  `indexer.k_proj`；`q_layernorm/k_layernorm` 加 1；`compress_ratios` 按
  `layer_types` 写 0/4。
- **PLE**：`ple.key_proj/value_proj/norm_*/conv1d` 映射为 `ple_*`；
  `ple_embedding.ngram_embedding.shard_*` 按 shard 顺序拼成
  `per_layer_token_embd.weight`（约 1.6 亿行 × 128，流式写出，不整体展开）；
  `layer_multipliers` / `head_offsets` / `head_vocab_sizes` 以 u64 数组写入
  metadata，保持整数精度。
- **MTP**：`nextn_fc_embedding` 与 `nextn_fc_hidden` 拼成 `nextn.eh_proj`；
  `nextn_hyper_connection_mixer` → `nextn.hc_head_*`；MTP 块作为
  `blk.{n_layer}` 写入。
- **视觉塔**：`--mmproj` 输出 `clip` 架构的 Qwen3-VL ViT + merger，供
  `--mmproj` 使用。

## 测试

```bash
python -m unittest tools.converter.qwen4exp.test_convert -v
```

测试用合成的小型 checkpoint 覆盖：FP8 block 反量化、全部九种输出格式、
超连接合并/拆分、GDN 合并、indexer 切分、PLE shard 拼接、MTP 拼接、
mmproj 导出与 metadata/张量名/形状契约。

## 限制

- 实测官方 FP8 源 33 个分片（60.17 GB，逐片 SHA256 已核对）完整转换为 **Q8_0 主模型 + F16 mmproj**。
  Q8_0 主模型 59.98 GB、912 张量，F16 mmproj 0.90 GB、334 张量。其他导出格式仅有合成测试。
  权重身份和运行结果见 [Oracle 记录](../../oracle/qwen4/validation.md)。
- PLE 表按 shard 流式读取，但最终 GGUF 仍是单文件；分片 GGUF 由 llama.cpp 的
  `--split` 逻辑处理，本转换器当前输出单文件。
