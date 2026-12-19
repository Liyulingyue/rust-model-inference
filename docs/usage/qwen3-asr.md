# Qwen3-ASR 用法

Qwen3-ASR（0.6B）是本仓库的第一个 ASR pipeline：`--model` 给 Qwen3 语言塔
（Q8_0），`--mmproj` 给音频编码器 mmproj（Q8_0），`--audio` 给 WAV。

> 共用前置：`cargo build --release --bin rust-model-inference`。
> 实现笔记（audio encoder、conv2d 权重布局、SIMD 优化路线）见
> [QWEN3_ASR](../develop/QWEN3_ASR.md)。

## 1. 准备权重

| 用途 | 来源 |
|---|---|
| 语言塔 | `Qwen3-ASR-0.6B-GGUF`（ModelScope `ggml-org`），Q8_0 |
| 音频编码器 mmproj | 同仓库的 mmproj 文件，Q8_0 |

两者都要给：LLM 与音频编码器是分开的 GGUF。

## 2. 转写

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Qwen3-ASR-0.6B-GGUF/Qwen3-ASR-0.6B-Q8_0.gguf \
  --mmproj models/Qwen3-ASR-0.6B-GGUF/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
  --audio input.wav
```

转写文本打到 stdout，统计信息打到 stderr。

## 3. 选项

| 选项 | 用途 | 默认 |
|---|---|---|
| `--model` | Qwen3 语言塔 GGUF（`general.architecture` = `qwen3vl`） | 必填 |
| `--mmproj` | 音频编码器 mmproj | 必填 |
| `--audio` | 输入 WAV | 必填（触发 ASR 路由） |
| `--language` | 指定语种；`auto`（或不给）表示自动 | 自动 |
| `--prompt` | 上下文提示 / 热词 | 无 |
| `--max-tokens` | 输出 token 上限 | 256 |
| `--temp` | 必须为 `0` | 贪心 |
| `--max-context` | KV cache 容量上限 | 8192 |

## 4. 已确认的限制

| 范围 | 行为 |
|---|---|
| 解码方式 | **仅支持 greedy**；`--temp` 非 0 时 CLI 在推理前拒绝（`ASR requires greedy decoding; --temp must be 0`） |
| 图像输入 | 不支持；`--audio` 与 `--image` 同时给出时 CLI 拒绝 |
| 语音合成 / 其他任务 | 同一份权重不走 TTS 路由；ASR 是 `--audio` 下的默认路径 |
| 状态词 | `Verified`；`src/format/ggufrs.rs` 有固定文件哈希的 raw GGUF / GGUFRS 转写等价测试 |

## 5. 相关文档

- [QWEN3_ASR](../develop/QWEN3_ASR.md) — audio encoder 实现与 conv2d 布局发现
- [SUPPORTED_MODELS](../develop/SUPPORTED_MODELS.md) — 各 ASR 型号的状态矩阵

## 6. Search-ASR（qwen3vlmoe）

同一条 `--audio` 入口也支持 `qwen3vlmoe` + audio-only `qwen3a` 的
[Search-ASR](search-asr.md)。它使用 Qwen3-Omni 的 ChatML 提示词（音频在前、
自然语言指令在后），`--prompt` 在该协议下表示**用户指令**而不是 system prompt。
搜索工具循环未实现；详见 [Search-ASR 用法](search-asr.md)。

> 2026-12-10 起，qwen3a 的 mel 前端改为 Transformers Whisper 的 trimmed 版本
> （丢最后一帧、`1e-10` floor），并修正了尾部不足 1 秒 chunk 的多余 token。
> 这会影响 Qwen3-ASR-0.6B 的 token 数与数值；转写文本应保持不变，但不再与
> 旧版本的逐 token 结果承诺一致。
