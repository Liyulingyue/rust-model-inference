# Qwen4 MTP 实现与验收计划

参考与[文本 Oracle](README.md)使用同一 llama.cpp 修订。以下是源码复核，**不是运行结果**。

## Qwen4-CPU-MTP：独立 draft 图

- 目标图交给 draft 的是 FFN 合入后、最后一次 HC mixer 之前的 `[rows, streams, width]`，不是
  共用输出投影的 `[rows, width]`。不能改变现有 JEV 的 mixed hidden 接口。
- 第 p 行取其 token embedding，对每条流的前一行隐藏态分别 RMSNorm，然后按 embedding 在前、
  hidden 在后拼接，做该块的 `nextn.eh_proj`。专用 HC attention → QSA → HC FFN → MoE；
  每条流都参与合入。末级 `nextn.hc_head_*` 独立，复用目标 embedding、词表矩阵；不加额外 RMS。
  转换器已把零中心 gamma 的 +1 折进 GGUF。
- draft 单独使用 F32 KV 和 indexer QSA 缓存；head 没有 PLE/GDN。目标仍保留自己的 PLE token/
  conv 历史、GDN 和 QSA。不得给截短的 trunk recurrent mask 下标使用 appended block ID；
  只有请求 MTP 才要求对应 head 完整存在。第一层只接单序列 greedy text，拒绝不能验证的模式。
- 每轮 anchor 取前一已接受 **目标** 行；draft 多步使用前一 draft 的 pre-mix hidden。
  验证用 token IDs（需要 PLE），只将通过的目标前缀提交。先实现逐步验证；不要对照 Qwen3.5 的
  投机重放直接复用其 GDN-only snapshot。若实现批量验证并遇到拒绝，恢复 GDN 与 PLE（含 IDs）与
  游标，按物理 row 截断目标 KV/QSA 再回放接受前缀；draft 也退回到本轮起点再用已提交目标行补齐，
  不直接把接受 ID 所在的临时 proposal 隐藏态当作权威状态。

验收：不同流 gamma、非对称 e/h 投影，trunk/draft 权重故意不同；逐项比 pre-mix hidden、draft logits、
已提交目标 logits。覆盖首个拒绝、部分接受、全部接受、容量边界、session reset 和两个连续轮次。
部分接受要跨过 QSA 完整块边界，并带 EOS 后新 PLE n-gram；用 fresh target + head 重放对照，
不能只证明 greedy 文本不变。随后用原始 UD-Q4_K_S 与官方 Q8_0 在 CLI/HTTP 及固定参考实现验证
接受率、吞吐与容差；其他实际转换档位单列，不用合成夹具抵消缺口。

## Vulkan 分层

- **Qwen4-VK-1**：只 offload 已混合的最后一行到已有 prepared LM head，CPU 权威状态保持不变。
- **Qwen4-VK-2**：复用 GDN 投影/卷积和 scan，给 Q/K 加 epsilon-in-sum norm、输出加 sigmoid gate；
  独立实现 HC stream 混合与合入。PLE 表超过本机单 buffer binding 上限，需分段或 CPU gather。
- **Qwen4-VK-3**：设备 KV 和 QSA 状态一起提交，按每条 query 的原始行号做稀疏注意力；补齐真实
  Q4/IQ4/Q5 混合专家的 prepared 路径和 branch-only 合入。严格 Vulkan 只在全图可运行后开放。

后续实现由本适配分支维护；上述依赖缺失时分别保留为部分适配，不能计作整模 Vulkan/MTP 支持。
