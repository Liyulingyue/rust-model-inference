# Qwen4 / `qwen4exp` 实现说明

## 契约

| 项 | 值（unsloth UD-Q4_K_S 实测 GGUF） |
| --- | --- |
| `general.architecture` | `qwen4exp` |
| 层数 | 41（40 主干 + 1 MTP；`nextn_predict_layers=1`） |
| hidden / heads | 2048；16 Q heads / 2 KV heads；head_dim 256 |
| 位置编码 | mRoPE sections `[11,11,10,0]`，rope dim 64，theta 1e7 |
| GDN | conv 4 / state 128 / group 16 / time-step rank 32 / inner 4096 |
| MoE | 256 experts，top-8，expert FF 512，shared FF 512 |
| 超连接 | `hyper_connection.count=4`，`low_rank=256` |
| QSA | indexer 4 heads × 128，top_k 2048，compress ratio 4（full-attention 层与 MTP） |
| PLE | layer 1（0-based），ngram 3，8 heads/ngram → 16 heads，row dim 128，conv 4，EOS 248044，image 248056 |
| Tokenizer | GPT-2 BPE，`tokenizer.ggml.pre=qwen4`（`ignore_merges`） |

张量布局与 llama.cpp `src/models/qwen4exp.cpp`（pin `230c2d5d6`）一致；完整清单见
`tools/oracle/qwen4/README.md`。

## 代码结构

- `src/models/qwen4/forward.rs`：Qwen4 专属前向（4 条 HC 残差流、HC mix/combine、
  PLE 注入、共享 GDN/attention/MoE 调用）。
- `src/models/qwen35/trunk/config.rs`：`Qwen35Config.qwen4: Option<Qwen4Params>`，
  只解析 `qwen4exp.*` 的 HC/QSA/PLE metadata；其他 arch 保持 `None`。
- `src/models/qwen35/trunk/weights.rs`：`Qwen4LayerWeights` / `Qwen4TrunkWeights`；
  合并张量按整行切分（`hc_*_down_inject`、`attn_qkv_gate`、`ssm_beta_alpha`）。
- `src/models/qwen35/trunk/forward.rs`：`forward_impl` 在 `config.qwen4.is_some()`
  时转入 Qwen4 前向；GDN 输出门在 Qwen4 下用 sigmoid（Qwen3.5 用 silu）。
- `src/models/qwen35/trunk/scratch.rs`：`Qwen4Scratch`（HC 流、PLE key/value/conv
  历史）。
- `src/models/qwen35/trunk/session.rs`：`set_forward_tokens` 把 token id 交给
  PLE 哈希；token 历史与卷积状态保存在会话 scratch，chunk 失败时回滚，清空会话时一起清空。
- `src/models/hybrid.rs`：`HybridTextModel::Qwen4` 变体。
- `src/core/loader.rs`：split GGUF（`*-00001-of-000NN`）合并加载。
- `src/core/tokenizer/mod.rs`：`qwen4` pre-tokenizer + `ignore_merges`。

## 逐层执行顺序

```text
res_hc = repeat(embed(token), hc)
for layer:
    if layer == ple_layer:
        res_hc += ple_gated + ple_conv_out        # PLE n-gram 注入
    mixed, inject = hc_mix(res_hc, hc_attn_*)
    attn = dense_attention(mixed) or gdn(mixed)    # 共享算子
    res_hc += attn * (2*sigmoid(inject))           # 逐流 scatter
    mixed, inject = hc_mix(res_hc, hc_ffn_*)
    moe = routed_experts(mixed) + shared_expert(mixed) * sigmoid(gate)
    res_hc += moe * (2*sigmoid(inject))
hidden = hc_mix(res_hc, output_hc_*)               # 充当 output_norm
logits = output_weight @ hidden
```

## PLE

1. 对每个 token，取 `ngram_size=3` 窗口（EOS 或缺失前驱截断），
   `mixed_n = xor(token_i * multiplier_i)`（u64）。
2. 16 个 head：前 8 个 bigram、后 8 个 trigram；行号
   `mixed_n % head_vocab_sizes[h] + head_offsets[h]`，从 `per_layer_token_embd`
   gather 128 维行。
3. `ple_key`（2048→8192）与 `ple_value`（2048→2048）投影；key 与当前 HC 残差流
   做 grouped RMSNorm 后逐流点积，`sigmoid(sign*sqrt(abs(s)))` 作门。
4. 门控 value 广播到 4 条流，grouped RMSNorm 后做 kernel=4、dilation=3 的
   depthwise causal conv（历史 9 行）；`res_hc += gated + conv_out`。

## QSA 稀疏注意力（CPU）

每个启用 QSA 的 full-attention 层维护独立的 F32 indexer key 缓存：先保存未归一化、未旋转的
投影 key；每凑齐 4 行，求平均、做 RMSNorm，用该组第一行的位置做 IMRoPE。每个 query 对
每个完整可见块的分数为 `sum_h(relu(dot(q_h, k_pool)) / sqrt(128))`。主注意力只读取排名
最高的完整块内的原始 K/V，加上最后不完整的一组；不把 indexer 分数加到主注意力分数。

对这个 checkpoint，`indexer.top_k=2048` 是选中行数预算（512 个完整块），不是上下文长度；前 2051 行无需裁剪，
第 2052 行首次可能剔除一个完整块。状态按物理追加的 KV 行号维护，要求时间轴位置不递减，
相同时间坐标的图像行仍按写入顺序参与分组。缓存和位置随 session reset 清空；每个
chunk 按绝对行号覆盖，失败后重试不会复用未提交的池。等分时本实现优先最早的块；参考实现
没有给等分的块定义可移植的优先级。上下文容量仍由 CLI/HTTP 配额和实际内存决定。

## 数值对齐边界

- **精确项**：在固定提示、权重和后端下，比较 tokenizer 与 greedy token ID。图像 mRoPE 的
  相同视觉输入已逐位置对拍，见 [图像数值诊断](../../tools/oracle/qwen4/vision.md)。短路径仍维护 QSA key 缓存，只跳过选块评分。
- **有损项**：FP8 反量化、Q4/IQ4 量化、RMSNorm、softmax、RoPE、GDN scan、MoE
  top-k 边界不要求逐位一致；使用中心化分数 RMSE 与 top-5 交集做文本冒烟。
- 本机实测：英文 `Hello` 10 个（含结束 token）、中文自介 32 个 greedy ID 与
  llama.cpp `230c2d5d6` 一致；官方 FP8 → Q8_0 的中文 16 个 ID 与无 repack / F32 KV Oracle 一致。
  三个样本的中心化 top-10 交集分数 RMSE 为 0.961 / 0.945 / 0.869；非全词表对齐。

## 覆盖矩阵

| 能力/组件 | 权重格式 | 计算/KV | 后端 | CLI | HTTP | 证据 |
| --- | --- | --- | --- | --- | --- | --- |
| 文本 | UD-Q4_K_S（真实） | F32 激活/KV | CPU | 通过 | 通过 | 32-token greedy 与 llama.cpp 一致；HTTP usage 18/32 |
| 文本 | 官方 FP8 → Q8_0（真实） | F32 激活/KV | CPU | 通过冒烟 | 通过冒烟 | 同一权重，llama.cpp 无 repack/F32 KV，16/16 个 greedy ID 一致 |
| 图像 | 官方 FP8 → Q8_0 + F16 mmproj（真实） | F32 | CPU | 未运行 | 通过冒烟 | 256×256 测试图答 red/blue；未对拍 logits |
| 文本 | 官方 FP8 → BF16 | BF16 矩阵输入契约 / F32 KV | CPU | 英中各 8/8 | JSON/SSE 通过 | 通过该短样本数值门槛 |
| 文本 | 官方 FP8 → Q4_0/Q4_1 | 量化激活 / F32 KV | CPU | 可运行；英文对齐、中文分歧 | JSON/SSE 冒烟 | 未通过两个样本的对齐门槛 |
| 文本 | F32/F16/Q4_K/Q5_K/Q6_K | — | — | 转换器合成夹具 | — | 未验证真实整模 |
| 图像 | UD-Q4_K_S + mmproj-F16 | F32 | CPU | 通过语义冒烟（768×768，576 token） | 通过语义冒烟（256×256） | 同图像生成对照首 token 仍分歧 |
| JEV 文本 | UD-Q4_K_S | F32 | CPU | 通过（A 0.9938） | 通过（A 0.9937559） | 单题一致；分组文本同选 A |
| 分组图像 JEV | UD-Q4_K_S + mmproj-F16 | F32 | CPU | A/Red | A/Red | 概率与加权分数跨入口一致；不代表模型生成对齐 |
| QSA 长上下文 | UD-Q4_K_S | F32 KV / indexer | CPU | 已实现 | 已实现（共享会话） | 保留原始 KV；见验证记录 |
| MTP（纯文本 greedy） | UD-Q4_K_S / 官方 FP8 → Q8_0 | CPU；target/draft 独立 F32 KV/QSA | CPU / Auto | 通过 | JSON/SSE 通过 | 两档 10-token 与普通 Rust 解码及固定 llama.cpp raw completion 一致 |
| 实验性混合 Vulkan | UD-Q4_K_S 的 Q6_K head；官方 Q8_0 的 Q8_0 head | F32 KV 在 CPU；设备端 prepared GEMV | Auto + 显式开启 | 文本验证 | JSON/SSE 验证 | 只有词表投影卸载，严格 Vulkan 不支持 |

## 遗留项

1. MTP 支持 CPU 纯文本 greedy。已验证两档同输入、同缓存历史的两步 draft 张量，以及 UD-Q4_K_S
   原始 QSA 预算下 2080 行提示的 Rust MTP 开/关；长上下文跨引擎张量、更多提示和吞吐未验证。
   采样/媒体请求不支持。
2. 整模 Vulkan 未实现；公开实验性 Auto 只跑词表投影。已做 [final HC → 词表内部试验](../../tools/oracle/qwen4/vulkan-hc.md)，
   尚未接入会话。层内 HC 合入、GDN 输出门、PLE、稀疏 QSA 和混合格式专家仍需要设备路径。
   见 [MTP 与 Vulkan 分层计划](../../tools/oracle/qwen4/mtp-plan.md)。
3. 超大上下文尚无容量与吞吐测量；此实现是单序列追加式 CPU 缓存。
4. 官方 BF16 和 Q8_0 的限定 CPU 文本样例已通过；Q4_0/Q4_1 两档中文失败；其余转换档位待跑真实整模。
5. 图像已做同输入对拍；位置和 projector 接近，但首 token 分歧，见 [图像数值诊断](../../tools/oracle/qwen4/vision.md)。
6. 分组图像 JEV 的两入口已验证单图/单组；其余权重、多图和 GPU 组合未验证。
