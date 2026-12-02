# `qwen35moe` 架构模型用法

`qwen35moe` 是本仓库为 35B-A3B 级语言塔新增的 MoE 架构（256 experts top-8 +
共享专家 + GDN 线性注意力）。目前走这条架构的模型：

| 模型 | 说明 |
|---|---|
| MiniCPM-V 4.7 35B-A3B | 语言塔 `qwen35moe`；视觉塔 `minicpmv4_7`（**须走 `--jinja`**） |
| Holo4 35B-A3B | 语言塔 `qwen35moe` + `qwen3vl_merger` |
| Sage-A1.5 35B-A3B | 语言塔 `qwen35moe`；设备路径按 Sage 记录验收 |
| Edge0-35B-A3B-preview | 语言塔 `qwen35moe`，不含视觉权重 |

> 共用前置：`cargo build --release --bin rust-model-inference`。
> 架构契约、权重绑定与路由语义见
> [QWEN35MOE](../develop/QWEN35MOE.md)。

## 1. 契约（Q8_0 GGUF 实读）

| key | value |
|---|---|
| `general.architecture` | `qwen35moe` |
| `block_count` | 40 |
| `embedding_length` | 2048 |
| `attention.head_count` / `head_count_kv` | 16 / 2 |
| `attention.key_length` / `value_length` | 256 / 256 |
| `expert_count` / `expert_used_count` | 256 / 8 |
| `expert_feed_forward_length` | 512 |
| `expert_shared_feed_forward_length` | 512 |
| `rope.dimension_sections` | `[11, 11, 10, 0]`，`dimension_count` 64，`section_order` `zyxt` |
| `rope.freq_base` | 1e7 |
| `ssm.*` | `conv_kernel` 4，`state_size` 128，`group_count` 16，`time_step_rank` 32，`inner_size` 4096 |
| `full_attention_interval` | 4 |
| `context_length` | 262144 |
| `tokenizer.ggml.pre` | `qwen35`（与 1B 同 tokenizer） |

权重：

- `MiniCPM-V-4_7-35B-A3B-Q8_0.gguf`，36,902,368,928 B，SHA-256
  `8543ee5b0f83152066f2fec58b8d9757d56bb7c4233b4fdd26ae364f0107d16b`
- mmproj SHA-256 `bff3b688e14c300eca273092c37c50a0ddfcc2054e079af1a0480edeed5d20f1`
- `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf`，21,166,255,008 B

## 2. 文本推理

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/MiniCPM-V-4.7-35B-A3B-gguf/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf \
  --prompt "Describe the picture." --max-tokens 64
```

视觉模型另需 `--mmproj`：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/MiniCPM-V-4.7-35B-A3B-gguf/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf \
  --mmproj models/MiniCPM-V-4.7-35B-A3B-gguf/mmproj-model-f16.gguf \
  --image input.png --prompt "Describe the picture." --max-tokens 64 --jinja
```

**MiniCPM-V 必须加 `--jinja`**：它的对话模板由 GGUF 自带的 Jinja2 模板给出，
内置的 per-architecture 模板不是它的正确格式。`--jinja` 的语义见
[chat-template](chat-template.md)。

## 3. 已确认的数值状态

| 范围 | 结果 |
|---|---|
| 语言塔（Q4_K_M）文本，2026-11-12 重跑 | 对 pinned llama.cpp `b96806d` 标量 Oracle **437 个检查点逐位一致**：router logits、router 概率、选中的 expert id（`ffn_moe_topk`）、路由权重、归一化权重、MoE 输出与共享专家门控输出（layer 0 / 3 / 39，19 步 × 57 检查点），外加 `result_norm` 与 `result_output`（最终 logits，各 19）。**expert id 在全部 19 步都是同样的专家、同样的顺序、同样的权重**——这是能证伪该结论的检查点 |
| 设备路径（Q4_K_M，2026-11-12） | 8 步 greedy token 与 CPU **逐个相同**，logits 相对 L2 `0.0313` |
| GDN 归一化 | 2026-11-12 改回上游 `ggml_l2_norm` 公式后重跑上面的对拍 |

## 4. 已确认的限制

| 范围 | 状态 |
|---|---|
| 逐层 `l_out` / attention 检查点、GDN 递归状态 | **未覆盖**（MiniCPM-V dump 路径不发这些；同架构由 Sage-A1.5 replay 覆盖） |
| 图像路径的数值对齐 | **未覆盖**（`minicpmv4_7` projector 需从上游仓库转换） |
| MiniCPM-V 的 oracle pin | 该模型记录的 `69f201a2` 需要比本机可获取的更新的 llama.cpp |
| 视觉塔差异 | 1B 与 35B 的 `minicpmv4_7` 视觉塔完全相同（448 / 14 / 1152 / 4304 / 27 blocks / 16 heads），只差 `clip.vision.projection_dim`（1024 vs 2048） |
| 设备默认归约 | 默认 `qwen35moe` 走参考算术归约，这会**禁用该架构的显式 CPU SIMD 分支**（Vulkan 仍保留 packed integer dot） |

## 5. 相关文档

- [QWEN35MOE](../develop/QWEN35MOE.md) — 架构契约、权重绑定、路由语义与对齐过程
- [MiniCPM-V oracle](../../tools/oracle/minicpmv/README.md) — 视觉塔与 35B 语言塔的对拍
- [Sage-A1.5 记录](../../tools/oracle/sage_a15/README.md) — 同架构的设备路径验证
