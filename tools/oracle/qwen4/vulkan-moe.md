# Qwen4 Vulkan：路由专家上设备

本文记录 Qwen4 路由专家（MoE）的设备路径：专家表常驻设备，router 在设备上跑，host 从头到尾
不知道一个 token 选了哪些专家。

路径由 `RMI_QWEN4_VULKAN_MOE=1` 打开（`--compute auto`）。它是 opt-in：默认仍是 CPU 权威路径。

[层内 hyper-connection 设备化](vulkan-hc-layers.md) 与[显式 Auto 会话](vulkan-session.md)另列。

## 为什么是算子的问题

这台机器（aarch64 + NVIDIA GB10 统一内存）上的带宽上限是量出来的，不是推的：

| 读什么 | 速率 |
| --- | ---: |
| 设备读内存（带宽探针，256 MB / 1 GB） | **250 GB/s** |
| 设备读内存（专家投影 kernel，855 MB 的表） | **365 GB/s** |
| 设备读缓存（16 MB） | 779 GB/s |
| host 读内存（16 线程，8 GB） | 121 GB/s |

带宽探针用的是 grid-stride 读，1 GB 的表上只有 250 GB/s；同一套内存用专家投影的 kernel
读同样的表能到 365 GB/s（[散读夹具](#设备的读取为什么在真模型上只有-62-gbs)）。所以 **250 GB/s 是探针的上限，
不是内存的上限**，上限至少是 365 GB/s。设备能读到的内存带宽是 host 的三倍，所以「GPU 追不上
CPU」不是硬件上限。但 host 的 MoE 只有 12.5 GB/s 的权重带宽（29.08 ms/token 里读了 365 MB），
**它卡在算术上**：host 把 Q8_0 块反量化成浮点再做 f32 乘加，设备的 int8 dot 流水线没有这个开销。

路由专家占 host forward 的 39.2%，是最大的一块，所以先把它做对。

## 设备路径长什么样

- 专家表整表常驻设备：每层 256 个专家 × 3 个投影 = 855 MB，41 层合计 **34.2 GB**。
- router 的输出（256 个分数）留在设备 arena 里，选中的 8 个专家 ID 也留在设备上。
- 投影 kernel 用设备上的专家 ID 去索引权重，host 看不到选择结果。
- 一次 dispatch 跑完 8 个专家：grid 的 y 维放 slot，激活只量化一次。

## 两个算子，以及它们之前的样子

### router：单线程的串行 kernel

原来的 router kernel 把整件事交给一个线程：先扫一遍专家求最大值和指数，再扫一遍求和，然后
**每个选中的 slot 再扫一遍全部专家**找 top-k。最后这一遍是从 arena 读概率的 2048 次依赖
加载 —— 每层 0.6 ms，而设备大部分时间是闲的。

现在的 kernel 一个 token 一个 workgroup：最大值、指数、归一化都是逐元素的，64 个 lane 并行；
top-k 变成每个 slot 一次并行 argmax，相等时取较小的专家 ID，与原来的串行扫描一致。

**指数之和仍然按专家下标顺序在单个线程上累加** —— host 就是这个顺序，而 top-k 的边界由最后
几位决定，换顺序会让概率动到 ulp 级。

这一项单独就值 16 倍：router 段从 0.6053 ms 降到 0.0256 ms。

### 专家投影：一个 warp 一行，权重按扁平流读

原来的 grouped kernel 是「一个 lane 负责一个输出列」，512 列宽的专家投影只有 8 个 workgroup，
warp 内 32 个 lane 读的是相隔数千字节的 32 行。

现在的 kernel 是「一行交给一个 warp」：每个 lane 读该行的一段连续 block，warp 把这一行当成
一条流读。被选中的专家 ID 在设备上，投影 kernel 用它去索引权重维度。

实测（真实形状：输入 2048 宽、专家 512 宽、256 个专家选 8 个）：

| kernel | 设备 | 带宽 |
| --- | ---: | ---: |
| grouped（一个 lane 一行） | 2.297 ms | 11.6 GB/s |
| 新 kernel（一个 warp 一行） | 1.134 ms | 23.6 GB/s |
| 新 kernel，一次 dispatch 跑 8 个专家 | 0.778 ms | 34.4 GB/s |

Q8_0 的 block 是 34 字节（2 字节 scale + 32 字节 int8），所以一个 lane 想要的 4 个字节
与下一个 lane 的 4 个字节相隔 34 字节：warp 的一次读跨 8~9 条 cache line 只用掉 128 字节，
内存系统要服务 9 倍的流量。**扁平布局**把一行的量化值放成一段、scale 放成另一段，
warp 读一行就是一条流，一次读 128 字节正好一条 cache line。

同一个 kernel 换布局（形状扫描，8 KB~71 MB 的矩阵）：

| n_in | n_out | block 布局 | 扁平布局 |
| ---: | ---: | ---: | ---: |
| 2048 | 8192 | 174 GB/s | **308 GB/s** |
| 2048 | 32768（71 MB，DRAM） | 141 GB/s | **241 GB/s** |
| 512 | 8192 | **264 GB/s** | 189 GB/s |
| 512 | 32768 | **457 GB/s** | 311 GB/s |

行越长扁平布局越划算（2048 宽的行是 512 宽的行的 4 倍迭代，摊得开每次迭代的开销），
所以 gate/up 用扁平布局、down 保留 block 布局。

## 分段实测（合成夹具）

Qwen4-35B-A3B 的形状（2048 宽输入、512 宽专家、256 个专家选 8 个），夹具里 8 个被选中的
专家的权重共 26.7 MB。同一份权重，设备与 host 各跑 50 轮取最小值。

```
device=0.1502 ms, host=0.2563 ms, worst_max_abs=3.815e-06, empty_submit=0.0404 ms
  whole (amortized) 0.1502 ms
  stage router   0.0182 ms
  stage route    0.0362 ms
  stage experts  0.0871 ms
  stage silu     0.0841 ms
  stage down     0.1470 ms
  stage reduce   0.0114 ms
```

分段是**累加**的（每个 stage 包含它之前的 stage），所以相邻两行之差才是这一段自己的时间：

| 段 | 自己的时间 | 搬运量 | 带宽 |
| --- | ---: | ---: | ---: |
| router 投影 `[2048 → 256]` | 18.2 µs | 0.56 MB | 31 GB/s |
| router kernel（softmax + top-8） | 18.0 µs | — | — |
| 8 个专家的 gate/up | 50.9 µs | 17.8 MB | 350 GB/s |
| SiLU | ~0 µs | — | — |
| 8 个专家的 down | 62.9 µs | 8.9 MB | 141 GB/s |
| 归约（加权求和 8 个专家） | 11.4 µs | — | — |

设备整体比 host 快 41%（0.1502 vs 0.2563 ms）。host 的 0.2965 ms 里有一大半是反量化与浮点
乘加，不是搬运。

**wall 与摊薄的差别**：一次提交（0.30~0.50 ms）里包含 fence 等待（空提交 0.036 ms）和首轮
冷启动；把同一个 stage 在一条 command buffer 里记录 20 次再提交，得到的是纯工作的时间。
真实推理里 41 层的 dispatch 都在同一条 command buffer 里连续记录，摊薄后的数才是该看的。

## 设备路径曾经是错的：两处

这条路径最初写出来的时候没有对拍，两处错误把它的输出整个带偏，直到把 host 与 device 的
routing 逐层对拍才暴露出来。

### 归约只算了第 0 行

设备路径的归约 kernel（`moe_reduce.comp`）的地址里**没有行号**：它读
`values[slot * width + index]`、写 `output[index]`，所以它只归约 batch 的第一行。
prefill 18 个 token 时，另外 17 行的输出是 arena 里的旧数据。这 17 行进了 KV cache，
整段生成就建立在未初始化的内存上：**同一份 build、同一个提示，两次跑出的文本不同**，
两次都对不上 host。

现在归约是 Qwen4 自己的 kernel（`qwen4_moe_reduce.comp`），行号在地址里
（`values` 是 `[rows, used, width]`、`scores` 是 `[rows, used]`、`output` 是 `[rows, width]`），
并且不再往残差上加东西：通用归约会加残差是因为用它的模型自己会把投影折进残差流，
Qwen4 是在 hyper-connection 的 combine 里做这件事，早一步加就重复计了。

### 少了 shared expert

Qwen4-35B-A3B 的 checkpoint 带 `expert_shared_feed_forward_length = 512`：这一层的输出是
路由项**加上** `sigmoid(gate_inp_shexp . input) * shared`。设备路径只算了路由项，
shared expert 整个没算。这不是舍入差异而是另一个模型：第一层之后残差就差了 0.47，
第 1 层的 top-8 有两个专家不同，生成从第一个 token 就分叉。

现在 shared expert 由 host 算，用的是 host 路径同一段代码（`add_shared_expert`），
两边是同一个数。host 路径把共享门和 router 的 logits 一起算（一次 prepared rows），
设备路径的 router 在设备上，所以共享门单独算（`shared_expert_gate`）；共享门是 F32 权重，
点积走的是 f32 激活，两边一致。

### 对拍怎么做的

设备路径把 routing 写进 parity trace，用的是 host 路径的同一批名字
（`ffn_moe_logits` / `ffn_moe_probs` / `ffn_moe_topk` / `ffn_moe_weights_norm` /
`ffn_moe_weights_scaled` / `ffn_moe_out`），两次运行按 `(name, layer, step)` 对齐：

```bash
RMI_PARITY_TRACE=$OUT/cpu.jsonl RMI_PARITY_FILTER=ffn_moe_logits,ffn_moe_probs,\
ffn_moe_topk,ffn_moe_weights_norm,ffn_moe_weights_scaled,ffn_moe_out \
  <cli> --compute cpu ...
RMI_QWEN4_VULKAN_MOE=1 RMI_PARITY_TRACE=$OUT/device.jsonl RMI_PARITY_FILTER=... \
  <cli> --compute auto ...
python3 tools/oracle/qwen4/compare_moe_routing.py \
  --reference $OUT/cpu.jsonl --candidate $OUT/device.jsonl
```

注意设备上的专家 ID 是**整数位模式**，用浮点读回来再转整数会全部截断成 0；
`read_router` 读的是位模式本身。

## 修好之后的数值边界

同一提示（"你好，请介绍一下你自己。"）、18 token 提示 + 32 token greedy，逐层对拍：

| 量 | 值 |
| --- | ---: |
| 第 0 层的 MoE 输入 | 完全相同 |
| 第 0 层的 router logits | max_abs 1.6e-05 |
| 第 0 层的路由输出 | max_abs 2.6e-06 |
| 第 0 层的 top-8 | 19/19 步完全相同 |
| 全部 40 层 760 步的 top-8 | 311 步完全相同（其余多为同一批专家的**顺序**不同，fp 结合律，无害） |
| 第 0 层之后残差的最大差 | 0.021（逐层放大） |

第 0 层的输入完全相同、输出差 2.6e-06：差的来源是 int8 dot 的**归约顺序**，不是量化
（两边都用 Q8_0 激活）。这一层之差会被放大：残差经过 hyper-connection 的 sigmoid 门和
PLE 的**符号门**（`sigmoid(sign(score) * sqrt(|score|))`，门是分数符号的阶跃），2.6e-06
的差可以让门翻转，残差就出现离散跳变。文本因此在十几 token 之后分叉（前面的 token 相同）。

所以这条路径的验收仍然只能走统计口径（中心化分数 RMSE、top-k 交集），不能要求整段文本
逐字相同；但「第一句就分叉」这种症状已经没有了。

## 真模型上的实测

Qwen4-35B-A3B（官方 FP8 → Q8_0），提示 18 token，greedy 生成 32 token。
`RMI_QWEN4_STAGE_TRACE=1` 的 decode 段（31 次 forward 的均值）。

16 线程（修好 shared expert 之后；shared expert 由 host 算，所以设备路径的 MoE 段里
多出 host 算 shared 的时间）：

| 段 | host | 设备 MoE | 差 |
| --- | ---: | ---: | ---: |
| 注意力 | 25.08 ms | 29.77 ms | +19% |
| **MoE** | **27.68 ms** | **22.03 ms** | **−20%** |
| hyper-connection mix | 12.35 ms | 16.19 ms | +31% |
| forward wall | 72.45 ms | 76.81 ms | +6% |

8 线程：

| 段 | host | 设备 MoE |
| --- | ---: | ---: |
| 注意力 | 22.60 ms | 20.58 ms |
| MoE | 22.71 ms | 27.96 ms |
| hyper-connection mix | 10.40 ms | 10.32 ms |

**MoE 段快了 36%，但 forward 整体没有变快**：CPU 侧的注意力与 mix 段在设备路径下慢了
5 ms 与 5 ms，正好抵消。

**这不是设备副本占内存造成的**：`RMI_QWEN4_VULKAN_MOE=upload` 只上传专家表、专家仍由 host
算，注意力段是 23.47 ms（与完全不上传的 24.98 ms 同量级），说明 34.2 GB 的副本本身不拖慢
CPU。是**设备在跑的时候** CPU 变慢：统一内存的主机与设备共用同一套 DRAM 与缓存，设备的
读取把 host 的热点挤掉了。8 线程时反过来 —— CPU 的流量小了，GPU 就饿着了（设备的 MoE 从
17.57 ms 变成 27.96 ms），两边在抢同一套内存带宽。

**结论**：在统一内存这台机器上，单把路由专家搬上设备是**持平**的：算子快了 20~36%，CPU 被拖慢
的部分吃掉了收益。

## 设备的读取为什么在真模型上只有 62 GB/s

真模型上每层 26.7 MB 的专家权重，设备只跑到 **62 GB/s**；同一个 kernel 在夹具里读同一张表
能到 365 GB/s。逐项排除之后，原因是**设备在两层之间空着**。

每层的分解（`RMI_COMPUTE_TRACE=1`，decode 段 40 层的最小/中位）：

| 段 | 时间 |
| --- | ---: |
| 写输入（arena 是映射内存） | 0 µs |
| 记录 command buffer | 30 µs |
| **提交 + 等 fence** | **422 µs** |
| 读输出（arena 是映射内存） | 1 µs |

提交追踪（`RUST_GPU_SUBMIT_TRACE=1`）说 `queue_submit` 只占 15 µs，其余 789 µs 是设备在跑
（一次 forward 161 次提交的平均）。所以时间在设备这一侧。

夹具把同样的读法拆成几种，差别只在提交与空闲：

| 读法 | 速率 |
| --- | ---: |
| 32 轮一次提交 | 365 GB/s（连续 8 个专家）/ 346 GB/s（打散的 8 个） |
| 每轮一次提交，中间不空转 | 220 GB/s |
| 每轮一次提交，中间空转 1 ms | **16.9 GB/s** |
| 每轮一次提交，旁边有 host 线程狂读内存 | 300~316 GB/s（掉 13%） |
| 表从 0.9 GB 换到 3.4 GB | 365 → 373 GB/s（不掉） |

结论：**设备的速率不是被内存系统限制的，是被"空着"限制的**。真模型里设备每层要等 host
算完注意力与 mix（约 0.9 ms），空转这段时间之后它的读取速率掉一个数量级。把 host 的
hyper-connection 也搬上设备（`RMI_QWEN4_VULKAN_HC_LAYERS=1`）后设备的空闲少了，每层的设备
时间从 501 µs 降到 351 µs（**设备确实因为更忙而更快**），但那条路径自己的往返把整条 forward
拖到 93.8 ms/token（host 72.0），得不偿失。

所以下一步不是继续抠 kernel，而是**把设备喂饱**：注意力（host 24.4 ms/token，Q/K/V/O 的
投影占其中 22 ms，权重 730 MB/token）搬上设备之后，设备每层就有 17.8 MB 的投影要读，
空闲时间也随之从 0.9 ms 降到 0.3 ms 量级。

## 上传：37.5 s → 5.6 s

设备副本是必须的：本机驱动不接受普通文件的 fd（`vkGetMemoryFdPropertiesKHR` 对 GGUF 文件
返回 `ERROR_UNKNOWN`），所以零拷贝这条路不通，34.2 GB 只能拷进去。

拷贝本身被**缺页**卡住，不是被内存带宽卡住：设备内存是新映射的，每一页都在第一次写入时
才被换入，34.2 GB 就是 870 万次缺页。拆成 16 个线程各写自己的一段之后，缺页也并行处理，
上传从 37.5 s 降到 5.6 s（0.91 → 6.1 GB/s）。

## 算子还差多少

设备的 DRAM 上限是 250 GB/s，专家投影在 DRAM 上跑到 **148 GB/s**（59%），在缓存里跑到
265~327 GB/s（缓存上限 779 GB/s 的 34~42%）。所以 kernel 还有 1.7~2.9 倍的空间。

形状扫描（同一份 kernel，只换形状；`n_in` 是激活宽度，`n_out` 是输出行数）：

| n_in | n_out | 最好的 lanes/行 | 带宽 |
| ---: | ---: | ---: | ---: |
| 512 | 8192 | 16 | 282 GB/s |
| 2048 | 8192 | 32 | 276 GB/s |
| 2048 | 32768（71 MB，DRAM） | 32 | 148 GB/s |

**一行 16 个 block 要 16 个 lane，一行 64 个 block 要 32 个 lane**：给一个 lane 两个以上的
block 反而更慢（down 的形状给 8 个 lane 只有 110~173 GB/s）。下采样投影 `[512 → 2048]`
比门控投影 `[2048 → 512]` 慢 3.3 倍（107 vs 354 GB/s），因为它的行只有 544 字节，warp 读
不满一行。

未验证的假设：把 Q8_0 的 scale 与数据**分开存放**（数据 4 字节对齐、scale 单独一段）可以让
warp 用一条连续的 128 字节读完整行，代价是上传时多做一次重排。这条路还没做。

## 数值边界

设备与 host 的 MoE 输出最大绝对差 **3.8e-06**，不是逐位相同。原因是 router 的投影换了
kernel：gate/up/down 的归约顺序没变，router 的变了（原来的 grouped kernel 是一个 lane 串行
累加整行，新的 kernel 是 warp 内分块归约），router 分数因此差几个 ulp。

top-k 的边界由最后几位决定，所以这个差**有可能**换掉边界上的专家。实测确实换了：同一提示
下设备路径与 host 生成的文本不同（中文提示的第一句就分叉）。这与[层内 HC 设备化](vulkan-hc-layers.md)
里记录的整条因果链是同一类问题：模型在量化边界上不连续，设备路径落在另一个分支上。

因此这条路径的验收只能走统计口径（中心化分数 RMSE、top-k 交集），不能要求 greedy ID 相同。
本机的对照见 `tools/oracle/qwen4/compare_hc_layers.py`（`--mode layers`）的用法。

## 注意力投影也搬上设备

Q/K/V 的投影是稠密注意力里最重的一段：权重 730 MB/token，host 在它上面花 24 ms/token，
因为 host 把 Q8_0 块反量化成浮点再乘。设备用 int8 流水线做同一个点积。

**只搬投影**：归一化、RoPE、KV cache、cache 上的归约都留在 host，设备交回 host 本来就会
填的那三块 buffer。夹具里设备的 q/k/v 与 host 的**逐位相同**（worst_max_abs = 0.0，
rows = 1 与 rows = 2 都是）。

路径是 opt-in（`RMI_QWEN4_VULKAN_ATTN=1`，`--compute auto`），设备失败退回 host 而不是结束运行。

真模型上它**更慢**：attn 档 79.7~84.8 ms/token，CPU 档 70~75 ms/token。原因不是算子，
是**每层一次设备往返**：投影 13.4 MB 按 220 GB/s 只要 61 µs，实测每层 452 µs，
多出来的 390 µs 是设备空闲后的唤醒。host 侧同样的投影只要 340 µs/层，于是设备比 host 慢。

## 等 fence 的两种方式都不可靠

设备路径每层要等一次 fence。等着的时候线程睡下去，唤醒的代价可能大于工作本身，于是试了
自旋等待（`RMI_GPU_SPIN_WAIT=1`）。

**两种写法都把暖机搞坏了**，而暖机一坏，整个 Vulkan 设备被禁用，进程退回 CPU：

| 写法 | 暖机失败 | 结果 |
| --- | --- | --- |
| `get_fence_status` 轮询 | 是（读到脏数据，期望 32 差 32） | 全设备路径关闭 |
| `wait_for_fences(超时 0)` 轮询 | 是 | 全设备路径关闭 |

这个驱动上 fence 的状态查询不可信。**自旋等待这条路是死的**，`src/vulkan.rs` 里的改动已经
回退。教训记在这里：唤醒的代价要靠别的地方省，不能靠等的方式。

## 保活：让设备在 host 忙的时候别闲下来

设备空下来会掉频，于是给它一件事做：保活 kernel 在 host 算别的东西的时候跑。

设备有 **16 条 compute queue**（family 0），保活用自己的 command buffer 和自己的 queue，
所以它与真实工作**真正并行**，不会排在后面拖住下一次提交。保活的 command buffer 只录制一次
（每次重录要多花几十 µs 的 host 时间，41 层乘下来就抵消了收益）。

夹具（读 64 MB，轮间空转 1 ms）：

| 保活 | 时长 | 速率 |
| --- | ---: | ---: |
| 无 | — | 39.7 GB/s |
| 10k 轮（占满 32768 线程） | 0.87 ms | 41.0 GB/s |
| 100k 轮 | 7.3 ms | 7.9 GB/s（抢走了真实工作的 SM） |
| 1M 轮 | 70 ms | 1.0 GB/s |

真模型上保活让**设备自己的时间**降了：both 档里每层 moe 从 419 µs 降到 367 µs、attn 从
344 µs 降到 303 µs。但**墙钟没动**（77.3 → 81.1 ms/token），保活排队与等待的开销正好抵消。
所以保活**默认关闭**（`RMI_QWEN4_KEEPALIVE_ROUNDS`，默认 0）。

## 统一内存的代价：host 的缓存被冲掉

真模型的四档（16 token，Qwen4-35B-A3B，aarch64 + GB10 统一内存）：

| 档位 | wall (min) | attention | moe | hc_mix | 设备每层 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 71.5 ms | 24.8 | 30.1 | 12.3 | — |
| 设备注意力 | **70.4 ms** | 28.4 | 28.4 | 13.5 | attn 448 µs |
| 设备专家 | 75.1 ms | 29.7 | **22.9** | 16.4 | moe 504 µs |
| 两者 | 74.9 ms | 31.1 | 22.0 | 16.7 | moe 419 / attn 370 µs |

设备专家那一档：MoE 段从 30.1 ms 降到 22.9 ms（**−24%**，设备的算子确实更快），
可 host 的注意力慢了 4.9 ms、hyper-connection 慢了 4.1 ms，**净亏 3.6 ms/token**。

原因不是抢带宽（host 线程狂读内存只让设备掉 13%，反过来的实验之前没做），
而是**缓存**：设备每 token 读 1.09 GB 的专家权重，host 的注意力权重与 HC 权重本来在
缓存里，那 1.09 GB 把它们冲了出去，于是 host 的每次访问都回到 DRAM。

**推论**：在统一内存的机器上，**只搬一部分是亏的**。要么把 host 侧还在读的那些权重也搬
上去（host 不再读大权重，就没有缓存可冲），要么就别搬。这把「整层上设备」从「更快一点」
变成了「要么全搬要么不搬」——这也是它值得做的理由。

## 颗粒度太小才是主因

把上面几组数据放在一起看：

| 读什么 | 速率 |
| --- | ---: |
| 一次提交读 855 MB 的专家表 | 365 GB/s |
| 每轮一次提交读 855 MB，轮间不空转 | 220 GB/s |
| 每轮一次提交读 855 MB，轮间空转 1 ms | 16.9 GB/s |
| 每轮一次提交读 64 MB，轮间空转 1 ms | 39.7 GB/s |
| 真模型：每层读 8 MB | ~11 GB/s |

真模型每层只读 8 MB（8 个专家 × 1 MB），读不满 DRAM 的流水线，于是每层 0.54 ms 里只有
0.11 ms 是真的读，**0.43 ms 是唤醒与调度**。颗粒度小是根因，唤醒是它的表现。

所以下一步不是把算子再调快，而是**把设备的工作颗粒度变大**：一次提交覆盖多层甚至整个模型，
让设备在一次唤醒里读几百 MB。这要求层间的中间结果（残差、注意力输出、专家输出、
HC 的状态）都留在设备上，也就是「整层上设备」。

## 遗留

1. **端到端持平**：算子快了 20~36%，但 CPU 侧的注意力与 mix 慢了同样的量。
2. **设备一空就慢**：每轮之间空转 1 ms，设备的读取速率从 220 GB/s 掉到 16.9 GB/s。
   真模型里设备每层空 0.9 ms（host 在算注意力与 mix），这是 62 GB/s 的来源。
   把注意力搬上设备是下一步：Q/K/V/O 的投影占 host 注意力的 22 ms/token、权重 730 MB/token，
   搬上去之后设备每层多 17.8 MB 的活、空闲时间降到 0.3 ms 量级。
   Qwen4 的注意力是稀疏的（QSA：pooled key + indexer 选块），投影本身是稠密 matmul，
   但 KV cache 与选择逻辑都在 host，动它之前要把 QSA 的形状摸清楚。
3. **shared expert 还在 host 上**：每 token 41 层 × 3.1 MB = 128 MB，host 的 Q8_0 反量化
   约 4.4 ms/token。搬上设备大约省 3.8 ms/token（0.6 ms/token 的设备读取），
   前提是设备有活干（见第 2 条）。
4. **34.2 GB 的设备内存**：路径要常驻整张专家表。上传 3.4 s（16 线程并行拷贝，缺页是瓶颈，
   单线程要 37.5 s）。零拷贝不成立：本机驱动不接受普通文件的 fd
   （`vkGetMemoryFdPropertiesKHR` 对 GGUF 文件返回 `ERROR_UNKNOWN`）。
5. **router 的 kernel 还要再快**：夹具里 28.2 µs，真模型上每层同样量级，占整段 MoE 的 15%。
   它的形状（256 个专家、1 个 token）只有 1 个 workgroup，跑在一个 SM 上。
6. **归约段**：11.5 µs 花在一个只读 64 KB 的 dispatch 上，是固定开销而不是计算。
7. **专家投影的带宽**：真模型上 8.9 MB 的 down 段只跑到 107 GB/s，而同样形状的裸矩阵能跑到
   282 GB/s。差异来自每层 8 个被选中的专家在 855 MB 的表里分散，读的是 8 段流
   （散读夹具里同样的 8 段流只慢 5%，所以分散本身不是主因）。
8. **注意力投影已上设备但更慢**：见上面「注意力投影也搬上设备」一节。每层一次往返的固定
   成本（452 µs）比 host 侧做同样的投影（340 µs）还贵，只有把整层交给设备才划算。
9. **保活留着但默认关闭**：夹具上有效（39.7 → 41.0 GB/s），真模型上净收益为零。
   它的 queue 与 command buffer 已经在位，第二条 queue 的存在（16 条）是将来做真并行的基础。
10. **下一步是「整层上设备」**：一次提交覆盖多层，中间结果留在设备上。
    这要求 host 与设备共享残差流，是个结构性的改动，不是加一个 kernel。
    方案见[整层上设备](vulkan-whole-layer.md)。
11. **只搬一部分是亏的**：设备每 token 读 1.09 GB 的专家权重，把 host 的缓存冲掉，
    host 的注意力与 HC 合计慢 9 ms，抵过设备自己省下的 7 ms。整层上设备是「要么全搬
    要么不搬」，不是「搬一点更好」。
12. **recurrent 层已在设备上**（`src/vulkan/ops/qwen4_gdn.rs`，与 host 逐位相同），
    但还没接进 forward：单独接进去只是多一次往返，而它要与专家合并到同一次提交才有收益，
    那要求共享 arena（HC、专家、recurrent 层、注意力投影现在各有自己的 arena）。
