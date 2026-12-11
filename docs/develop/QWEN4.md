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

- [Qwen4 入口](../../src/models/qwen4/mod.rs)：只接收 `qwen4exp` GGUF 的构造器和类型别名；[架构分发](../../src/models/hybrid.rs) 保留独立 Qwen4 变体。
- [Qwen4 前向](../../src/models/qwen4/forward.rs)：HC 残差流、HC mix/combine、PLE 注入，复用共享 GDN/attention/MoE。
- 变体数据与共享 trunk 同层，因为 trunk 的配置、权重、scratch 和会话直接持有它们：
  [config](../../src/models/qwen35/trunk/config.rs)（`Qwen4Params`）、[weights](../../src/models/qwen35/trunk/weights.rs)、
  [scratch](../../src/models/qwen35/trunk/scratch.rs)、[QSA](../../src/models/qwen35/trunk/qwen4_qsa.rs)、
  [MTP 驱动](../../src/models/qwen35/trunk/session/qwen4_mtp.rs)。
- [Vulkan 输出适配](../../src/vulkan/qwen4.rs) 在 `vulkan` 模块下，不在模型模块里。
- 层内 HC 设备路径：残差与 mix/combine 的设备实现见 [Vulkan HC 算子](../../src/vulkan/ops/qwen4_hc.rs)，
  模型侧的接线在 [Qwen4 前向](../../src/models/qwen4/forward.rs)，会话侧由 `RMI_QWEN4_VULKAN_HC_LAYERS=1`
  打开，MTP 启用时关闭。
- 分层规则：`models::qwen35::trunk` 不引用 `models::qwen4`；Qwen4 只单向依赖 trunk。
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
- **层内 HC 设备路径**：设备 mix 是量化 GEMV，host mix 是浮点 matmul，块输入因此差约 1 ulp。
  这个差在 MoE router 的 Q8_0 激活量化处跨桶，router 分数差约 0.03，top-k 边界随之换掉专家，
  残差差约 1e-3 并逐层放大。给 host 的块输入加同样量级的扰动可复现全部偏差，所以这是模型在
  量化边界上的敏感度，不是设备路径的缺陷。门禁因此只要求 greedy ID 相同与 logits 有限；
  数值报告见 [层内 HC 设备化](../../tools/oracle/qwen4/vulkan-hc-layers.md)。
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
| 实验性混合 Vulkan | Q8_0 HC；UD-Q4_K_S 的 Q6_K head / 官方 Q8_0 head | F32 KV 在 CPU；设备端 prepared GEMV | Auto + 显式开启 | 文本验证 | JSON/SSE 验证 | 单行 final HC + 词表，或者仅词表；严格 Vulkan 不支持 |
| 层内 HC 设备路径 | 原生 Q8_0 HC（官方 FP8 → Q8_0） | 残差常驻设备；PLE 前后同步；主干仍在 CPU | Auto + `RMI_QWEN4_VULKAN_HC_LAYERS=1` | 通过 | 未验证 | 18 token 提示 + 32 token greedy 与 host 逐 token 相同；统一内存机器上慢 30%（设备 HC 30.9 ms vs host 12.3 ms/token，权重带宽 10.9 vs 27.2 GB/s）；见[层内 HC 设备化](../../tools/oracle/qwen4/vulkan-hc-layers.md) |
| 路由专家设备路径 | 官方 FP8 → Q8_0 专家权重 | 专家表常驻设备；router 在设备上 | Auto + `RMI_QWEN4_VULKAN_MOE=1` | 未验证 | 未验证 | 合成夹具（2048 宽输入、512 宽专家、256 选 8）逐段实测：设备 0.150 ms vs host 0.256 ms，最大绝对差 3.8e-06；真模型 decode 的 MoE 段 27.3 → 17.6 ms（−36%），但统一内存上 CPU 侧的注意力与 mix 慢了同样的量，forward 整体持平；文本与 host 分叉；见[路由专家上设备](../../tools/oracle/qwen4/vulkan-moe.md) |
| 注意力投影设备路径 | 原生 Q8_0 | 只有 Q/K/V 的投影在设备上；归一化、RoPE、KV cache、cache 上的归约仍在 host | Auto + `RMI_QWEN4_VULKAN_ATTN=1` | 未验证 | 未验证 | 合成夹具：设备的 q/k/v 与 host **逐位相同**（worst_max_abs = 0.0，rows 1 与 2）；真模型上**更慢**（79.7~84.8 vs CPU 70~75 ms/token）：每层一次设备往返 452 µs，比 host 侧同样的投影（340 µs）还贵；见[路由专家上设备](../../tools/oracle/qwen4/vulkan-moe.md) |

## 遗留项

1. MTP 支持 CPU 纯文本 greedy。已验证两档同输入、同缓存历史的两步 draft 张量，以及 UD-Q4_K_S
   原始 QSA 预算下 2080 行提示的 Rust MTP 开/关；长上下文跨引擎张量、更多提示和吞吐未验证。
   采样/媒体请求不支持。
2. 整模 Vulkan 未实现；显式开启时，实验性 Auto 可在同一条提交中做最后一行 final HC 和词表投影。
   参见[会话验证](../../tools/oracle/qwen4/vulkan-session.md)；层内 HC 已接入设备路径（残差常驻
   设备 arena，mix/combine 在设备做），但 GDN、PLE、稀疏 QSA 和混合格式专家仍在 CPU；层内路径在
   统一内存的机器上比 host 慢，且与 MTP 互斥。见[层内 HC 设备化](../../tools/oracle/qwen4/vulkan-hc-layers.md)
   与 [MTP 与 Vulkan 分层计划](../../tools/oracle/qwen4/mtp-plan.md)。
3. 超大上下文尚无容量与吞吐测量；此实现是单序列追加式 CPU 缓存。
4. decode 的每 token 开销里有 11.2 ms 是纯开销：recurrent 状态的快照 clone（85.3 MB，
   3.87 ms，为 GPU 失败回退 CPU 准备）和紧接着的 NaN 扫描（同样 85.3 MB，7.30 ms）。
   两者都在模型 forward 之外，见[层内 HC 设备化](../../tools/oracle/qwen4/vulkan-hc-layers.md)
   的「模型 forward 之外还有 11.5 ms」。
5. 官方 BF16 和 Q8_0 的限定 CPU 文本样例已通过；Q4_0/Q4_1 两档中文失败；其余转换档位待跑真实整模。
6. 图像已做同输入对拍；位置和 projector 接近，但首 token 分歧，见 [图像数值诊断](../../tools/oracle/qwen4/vision.md)。
7. 分组图像 JEV 的两入口已验证单图/单组；其余权重、多图和 GPU 组合未验证。
8. 路由专家的设备路径已实现并接进 forward（`RMI_QWEN4_VULKAN_MOE=1`）：专家表常驻设备、
   router 在设备上、投影 kernel 一个 warp 一行、权重按扁平流读、shared expert 由 host 算。
   **端到端仍然持平**：真模型上 decode 的 MoE 段从 27.7 ms 降到 22.0 ms，但 CPU 侧的注意力与
   hyper-connection 慢了同样的量（76.8 vs 72.5 ms/token）。原因不是副本占内存，也不是 host 与
   设备抢带宽（host 线程狂读内存只让设备掉 13%），而是**设备一空就慢**：每层之间空转 1 ms，
   设备的读取速率从 220 GB/s 掉到 16.9 GB/s，真模型里设备每层要等 host 算完注意力（空 0.9 ms）。
   下一步是把注意力搬上设备（Q/K/V/O 投影占 host 注意力的 22 ms/token、权重 730 MB/token）。
   路径还要 34.2 GB 设备内存与一次 3.4 s 的上传（零拷贝不成立：本机驱动不接受普通文件的 fd）。
   设备与 host 的 MoE 输出差 2.6e-06（int8 dot 的归约顺序），top-8 在 760 步里 311 步完全相同，
   文本前十余 token 与 host 相同、之后分叉（残差经过 PLE 的符号门放大），因此这条路径只能走
   统计口径的门禁。实测见[路由专家上设备](../../tools/oracle/qwen4/vulkan-moe.md)。
9. **整层上设备是下一步**：一次提交覆盖多层，中间结果留在设备上。
   专家权重每层 26.7 MB（41 层合起来 1.09 GB/token），现在每层一次往返、每次只有 0.11 ms
   是真的读；同一份内存一次读完 1.09 GB 是 3 ms（855 MB 一次提交能跑 365 GB/s）。
   零件大部分已经有了（HC、路由专家、recurrent 层的设备 kernel、Qwen3.5 的整层设备 forward），
   缺的是 QSA 稀疏注意力的数学、Qwen4 的 recurrent 层接线、跨层的 command buffer，
   以及 PLE 那一层在 host 上。步骤与验证见[整层上设备](../../tools/oracle/qwen4/vulkan-whole-layer.md)。
10. **Qwen4-35B 的线程曲线（第三台机器）**：aarch64 20 核、NVIDIA GB10 统一内存，
    `--compute cpu`、同一提示 32 token：

    | 线程 | 8（默认） | 10 | 16 |
    |---|---|---|---|
    | ms/token | 71.6 | **62.5** | 71.6 |

    10 线程比默认快 13%，16 线程与 8 同速。这台机器上**大模型**要的线程数不是 8：
    Qwen4-35B 的专家是 Q8_0，host 的 MoE 段卡在反量化与 f32 乘加（27.7 ms/token，
    12.5 GB/s 的权重带宽），这段是并行的，线程数给它。**默认值不动**：默认 8 在大模型上
    无损失（用户可用 `--threads 10` 拿到），策略要同时认识机器与模型。
11. 注意力投影已上设备（`RMI_QWEN4_VULKAN_ATTN=1`），夹具里与 host 逐位相同，但真模型上更慢：
   每层一次设备往返的固定成本（452 µs）比 host 侧做同样的投影（340 µs）还贵。
   等 fence 的两种省唤醒写法（`get_fence_status` 轮询、零超时 `wait_for_fences` 轮询）都会把暖机
   搞坏、让整个 Vulkan 设备被禁用，这条路已经回退。保活（让设备在 host 忙的时候别闲下来，
   设备有 16 条 compute queue 可用）让设备每层快 50~90 µs，但墙钟不动，默认关闭。
   **颗粒度太小才是主因**：真模型每层只读 8 MB，读不满 DRAM 的流水线，每层 0.54 ms 里只有
   0.11 ms 是真的读；一次提交读 855 MB 的表能跑 365 GB/s。下一步是「整层上设备」：
   一次提交覆盖多层，中间结果（残差、注意力输出、专家输出、HC 状态）留在设备上。
