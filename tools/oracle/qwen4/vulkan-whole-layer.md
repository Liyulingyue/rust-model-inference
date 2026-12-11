# Qwen4 Vulkan：整层上设备

本文是下一步的方案：把设备的工作颗粒度从「一层一次往返」变成「多层一次提交」。
理由与数据在[路由专家上设备](vulkan-moe.md)的「颗粒度太小才是主因」一节里，这里只写怎么做。

## 为什么要整层

真模型每层读 26.7 MB 的专家权重（8 个专家 × 3 个投影），41 层合起来 1.09 GB/token。
现在每层一次往返，每次往返里只有 0.11 ms 是真的读，0.43 ms 是唤醒与调度。

同一份内存，颗粒度不同，速率差很多：

| 一次提交读多少 | 速率 |
| --- | ---: |
| 855 MB | 365 GB/s |
| 26.7 MB | 49 GB/s |

1.09 GB 一次读完是 3 ms/token，现在是 22 ms/token（专家段）。加上注意力权重（730 MB/token），
一次读完是 5 ms，现在是 host 侧的 25 ms。**两段合起来 47 ms/token 的地方可以压到 8 ms。**

代价是层间的中间结果不能再回 host：残差、注意力输出、专家输出、HC 的状态都得留在设备上。

## 既有零件

大部分已经在设备上了，缺的是把它们接成一条链。

| 零件 | 在哪 | 状态 |
| --- | --- | --- |
| hyper-connection 的 mix/combine | `src/vulkan/ops/qwen4_hc.rs` | 有（层内 HC 设备化，一次提交） |
| 路由专家（router + 投影 + 归约 + shared expert） | `src/vulkan/ops/qwen4_moe.rs` | 有（专家表常驻设备，一次提交） |
| recurrent（GDN）层的投影与状态更新 | `src/vulkan/qwen35.rs` | 有（Qwen3.5 的路径，Qwen4 还没接） |
| dense 层的 Q/K/V 投影 | `src/vulkan/ops/qwen4_attn.rs` | 有（与 host 逐位相同，一次提交） |
| Qwen3.5 的整层设备 forward | `src/vulkan/qwen35.rs` | 有（`Qwen35VulkanSession::forward_chunk`） |

**Qwen3.5 的设备 forward 已经存在**，它一次提交覆盖多层（每 16 个 dispatch 一次提交，
见 `MAX_DISPATCHES_PER_CHUNK`），recurrent 层与 MoE 都在里面。Qwen4 与 Qwen3.5 的差别是
三处：hyper-connection（多残差流 + 低秩 mixer）、PLE、QSA 稀疏注意力。

## 缺口

1. **QSA 稀疏注意力的数学**。投影在设备上了，但归一化、RoPE、KV cache、块选择与 cache 上的
   归约还在 host。稀疏的部分尤其要小心：QSA 用 pooled key 加一个 indexer 选块，选出来的块
   数量每个 token 不同，host 与设备要按同样的规则算。
2. **共享 arena**。HC、路由专家、recurrent 层、注意力投影各有一个自己的 runtime，
   各有自己的 arena → 中间结果无法从一个传给下一个。跨层的 command buffer 要求它们
   共用一个 arena（Qwen3.5 的 `Qwen35ArenaLayout` 就是这么做的）。这是第 3 步的前提，
   也是现在最大的一块。
3. **跨层的 command buffer**。Qwen4 的 forward 现在是 host 主导的 Rust 代码，每层各自
   `TokenCommands::begin` 一次就提交了。要一次提交覆盖多层，得把 forward 拆成
   「设备能做的部分」与「host 必须做的部分」两段。
4. **PLE 那一层在 host 上**。`ple_layer` 只有一个（41 层里的 1 层），它读写的残差在 host，
   所以那一层单独提交，其余层可以合在一起。
5. **recurrent 状态的回滚**。draft block 会把 recurrent 层再跑一遍，状态要能退回去；
   host 有 shadow state，设备没有。

## 步骤

每一步都要能单独验，且都能退回去。

| 步骤 | 做什么 | 怎么验 | 预期 |
| --- | --- | --- | --- |
| 1 | Qwen4 的 recurrent 层接上设备（状态留在设备） | 合成夹具里 recurrent 的输出与 host 逐位比较 | recurrent 段从 host 转到设备 |
| 2 | HC 的 mix/combine 与专家合并到同一次提交 | 真模型 A/B，每层一次往返 | 每层 2~3 次往返变 1 次 |
| 3 | 跨层：连续多层在一次提交里 | 真模型 A/B，看设备每层的耗时 | 专家段 22 ms → 3~5 ms/token |
| 4 | dense 层的注意力数学上设备（QSA） | 夹具里块选择与归约与 host 逐位比较 | 注意力段 25 ms → 2~3 ms/token |

第 3 步是主要收益，第 1 步是它的前提。

## 先要量的东西

- **设备的 heap 有多大**：**91.3 GB**（一条 heap）。专家表占 34.2 GB，注意力权重再加
  730 MB，HC 的状态与 recurrent 的状态还要一份 → **装得下**，内存不是天花板。
- **设备有几条 queue**：compute family 有 **16 条**。保活可以用第二条 queue 与真实工作
  并行（但真模型上净收益为零，见[路由专家上设备](vulkan-moe.md)）；跨层一次提交时，
  多条 queue 也让「提前准备下一层的权重」成为可能。
- **Qwen4 的 GDN 图与 Qwen3.5 的差多少**：**两处**，都不大。输出门是 sigmoid（Qwen3.5 是
  silu），query/key 的归一化是 legacy L2（`x / sqrt(sum(x^2) + eps)`，等于 kernel 的
  第二个相位）。输出归一化（RMSNorm）、delta rule、beta 的 sigmoid、alpha 的 softplus
  都与 Qwen3.5 相同。

## 已完成的部分

- **Qwen4 的 recurrent 层在设备上跑，且与 host 逐位相同**（`src/vulkan/ops/qwen4_gdn.rs`）。
  夹具照抄 host 的每一步：投影、卷积加 silu、legacy L2 归一化、delta rule、输出归一化、
  sigmoid 门、输出投影。worst_max_abs = 0.0。
  **但它还没有接进 forward**，因为单独接进去只是多一次往返：recurrent 层现在完全在 host 上，
  搬上设备而不与专家合并，收益是负的。它要等共享 arena（第 3 步的前提）。

## 遗留

1. 第 3 步之前，每层仍有一次设备往返，唤醒的 0.43 ms 还在。
2. 保活（让设备在 host 忙的时候别闲下来）在夹具上有效（39.7 → 41.0 GB/s），真模型上净收益
   为零，默认关闭。它证明了一件事：设备空着会掉频，但**填满设备并不能省下唤醒的代价**，
   因为填满设备本身要花时间。
3. 自旋等 fence 两条路都不可信（见[路由专家上设备](vulkan-moe.md)），这条路是死的。
