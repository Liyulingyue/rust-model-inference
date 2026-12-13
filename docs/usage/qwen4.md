# Qwen4-35B-A3B（`qwen4exp`）

Qwen4 是 Qwen3.5 混合 GDN 主干的下一个架构：把每层 layer norm 换成 4 条
hyper-connection 残差流，在 full-attention 层加 QSA indexer，并在第 2 层
（0-based 第 1 层）注入 PLE n-gram 哈希嵌入。MoE（256 experts / top-8 +
shared expert）、GDN 和 mRoPE 与 Qwen3.5 共用算子。

## 快速开始

```bash
# 文本（CPU）
./target/release-fast/rust-model-inference \
  --model models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --prompt '你好，请介绍一下你自己。' \
  --max-tokens 32 --temp 0 --compute cpu --max-context 256 --threads 16

# 图像（需要配套 mmproj）
./target/release-fast/rust-model-inference \
  --model models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --mmproj models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf \
  --image /tmp/qwen4_test.png \
  --prompt 'What colors are in this image?' \
  --max-tokens 16 --temp 0 --compute cpu --max-context 1024 --threads 16

# HTTP
./target/release-fast/rust-model-server --serve \
  --model models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --compute cpu --max-context 2048
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002","messages":[{"role":"user","content":"你好"}],"max_tokens":32,"temperature":0}'

# JEV（文本）
./target/release-fast/rust-model-inference --model ... --jev \
  --jev-context '今天天气很好，适合出门。' \
  --jev-question '天气如何？' --jev-option '好' --jev-option '坏' \
  --compute cpu --max-context 256 --threads 16
```

split GGUF 直接传第一个分片（`*-00001-of-000NN.gguf`），加载器会自动打开后续分片。

## 支持范围

| 项 | 状态 |
| --- | --- |
| 权重格式 | 真实权重验证：unsloth `UD-Q4_K_S`（含 IQ4_NL/IQ4_XS/BF16/Q6_K 混合）；转换器实现 F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K，官方 FP8 → Q8_0 + F16 mmproj 已完整转换并跑 CPU 推理 |
| 计算 | CPU（F32 KV；算子按权重格式准备激活，CPU SIMD 由算子自动分发） |
| 入口 | CLI 文本 / 图像、HTTP `/v1/chat/completions`、JEV 单题与分组 |
| QSA 上下文 | CPU 对完整块做 top-k 并保留不完整尾部。标准权重的预算是 2048 行，第 2052 行开始可能裁剪；它不是上下文上限。 |
| MTP | 含 `blk.40` 的权重可用 `--mtp-draft 3`；只接受纯文本 greedy、F32 KV、CPU/Auto |
| Vulkan | 实验性混合模式：`--compute auto` 加 `RMI_QWEN4_VULKAN_HC=1` 在设备上执行最后一行 final HC 和 Q6_K/Q8_0 词表投影；旧 `RMI_QWEN4_VULKAN_HEAD=1` 仅卸载词表；严格 Vulkan 未实现 |
| Tokenizer | `tokenizer.ggml.pre=qwen4` 的 `ignore_merges` 已实现；与 llama.cpp 的 18-token 中文 prompt 逐 ID 一致 |

## 已知限制

- CPU 是默认路径。实验混合模式需要包含 Vulkan 的构建；不设置环境变量、设备不可用、
  格式不受支持或设备计算失败时走 CPU。QSA / PLE / GDN / KV 和完整混合隐藏行仍在 CPU；HTTP 每请求
  重建会话，投影权重只在同一会话内复用。MTP 不用设备 HC；若显式开启旧 HEAD 则仍可用词表卸载。
  `RMI_COMPUTE_TRACE=1` 下，`scope=qwen4.output_hc backend=Vulkan` 确认接受了设备 HC 输出。
  见[支持格式和复现](../../tools/oracle/qwen4/vulkan-session.md)。
- 长提示请显式提高 `--max-context`，并预留生成 token；QSA 不压缩主 K/V 缓存。训练长度不是本机可用容量的保证。
- CLI 开 MTP 时设 `--temp 0`；HTTP 服务用 `--mtp-draft 3`，请求明确传 `"temperature":0`。
  不与 DSpark/ngram 或图像混用。也可用不含 MTP 的 checkpoint 跑普通推理。当前 HTTP MTP
  会在投机生成完成后逐段发送 SSE，还未优化首片延迟。
- 官方 FP8 转出的 BF16/Q8_0 及 Unsloth UD-Q4_K_S 都有通过的 CPU 短文本对照。
  Q4_0/Q4_1 CPU 可用，但中文样本未通过 greedy 对照；其余格式待真实整模验证。
- 图像路径已跑通；同一 256×256 图像的 [数值对照](../../tools/oracle/qwen4/vision.md) 中，
  投影器接近参考，但生成首 token 仍分歧。
- PLE 表为约 1.6 亿行 × 128，Q4_K_S 里是 IQ4_NL；按需读取行，不整体展开。

## 证据

- [Oracle 与对齐记录](../../tools/oracle/qwen4/validation.md)
- [架构说明](../develop/QWEN4.md)
- 转换器：[tools/converter/qwen4exp](../../tools/converter/qwen4exp/README.md)
