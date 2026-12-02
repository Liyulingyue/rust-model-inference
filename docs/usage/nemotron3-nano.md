# NVIDIA Nemotron-3 Nano 用法

[NVIDIA-Nemotron-3-Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
在本仓库是两个纯文本架构，靠 GGUF 的 `general.architecture` 自动分流：

| 架构 ID | 型号 | 结构 |
|---|---|---|
| `nemotron_h` | 4B | 42 层 SSM / FFN / Attention，GPT-2 `pixtral` tokenizer |
| `nemotron_h_moe` | 30B-A3B | 52 层（23 SSM / 23 MoE / 6 attention），128 专家选 6，sigmoid 路由 + 平方 ReLU + 共享专家 |

> 共用前置：`cargo build --release --bin rust-model-inference`。
> 两个架构都没有模型专属 CLI 参数，走标准文本生成入口。

## 1. 4B（`nemotron_h`）

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Nemotron-3-Nano-30B-A3B-GGUF/NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf \
  --prompt "Hello" --max-tokens 16
```

`NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf` 为 4,233,679,008 bytes，SHA-256
`81d4c5931c42f34789267445139dbdb196073760b99e11fbc7067fa2d2d7d629`。

## 2. 30B-A3B（`nemotron_h_moe`）

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Nemotron-3-Nano-30B-A3B-GGUF/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf \
  --prompt "Hello" --max-tokens 16
```

`Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf` 为 24,574,373,664 bytes，SHA-256
`0e7f6e51fdd9039928749d07eed9e846dbfd97681646544c5406bcdd788e5940`；
同目录另有 `-Q8_0.gguf`。

两个型号都支持 CLI / HTTP / JEV（单次与分组判定）。

## 3. 通用选项

| 选项 | 用途 | 默认 |
|---|---|---|
| `--model` | GGUF 路径 | 必填 |
| `--prompt` | 提示词 | 必填 |
| `--max-tokens` | 生成 token 上限 | 模型自带 |
| `--max-context` | KV cache 容量上限 | 8192 |
| `--compute` | `cpu` / `auto` / `vulkan` | `cpu` |
| `--threads` | 线程数 | 物理核数 |
| `--repetition-penalty` | logit 级重复抑制，`1.0` = 关闭 | `1.0` |

## 4. 已确认的数值状态

| 型号 | CPU | Vulkan 设备路径 |
|---|---|---|
| 4B（Q8_0） | `Verified`：42 层与最终归一化/输出检查点对 llama.cpp `b96806d` **逐位一致**；`Hello` → IDs `[1, 22177]`，4 步 greedy `[1044, 4304, 1033, 3075]` | 未验证 |
| 30B-A3B（Q4_K_M / Q8_0） | `Verified`：52 层 × 6 步与上游 llama.cpp **0 差异**，最终 logits 逐位一致（worst disagreement `0.0000`，argmax 领先 `2.2746`），138 个 top-k 路由决策的集合与顺序都一致 | 设备 52 层全在设备、路由不回读 host、MoE 层不与 host 同步；**不声明逐位一致**——设备 kernel 求和顺序与 host NEON 不同，Mamba-2 递归放大该差异，实测 logits 相对 L2 `1.9%–5.8%`。Q4_K_M 按 **8% 误差门限 + top-1 token 功能门限**验收；Q8_0 档实测 `relative_l2 = 0`（比门限更严） |

量化档覆盖：22 个量化档里 **20 个未实测**，已实测的是 CPU 的 Q4_K_M 与 Q8_0。

## 5. 已确认的限制

| 范围 | 行为 |
|---|---|
| 默认 llama.cpp SIMD 指数 / attention 路径与标量路径 | 不逐位一致；本仓库的对拍基线是 llama.cpp **标量**路径（SSM 用标量 SiLU、F16 KV、flash-attn 关闭） |
| 设备路径 vs CPU | 只按误差门限 + 功能门限验收，不声明逐位一致 |
| 4B 的其他量化格式 | 未验证 |
| 22 个量化档中的 20 个 | 未实测 |
| JEV | 单次与分组判定可用；`nemotron_h_moe` 的路由与 JEV 输出格式见契约文档 |

## 6. 相关文档

- [NEMOTRON3_NANO_30B_MOE](../develop/NEMOTRON3_NANO_30B_MOE.md) — 契约与适配清单（张量、MoE 语义、阻塞项与解除过程）
- [Oracle 工具](../../tools/oracle/nemotron3_nano/README.md) — llama.cpp 回调 harness 与对拍脚本
- [VULKAN](../develop/VULKAN.md) — 设备路径的验收与诊断判据
