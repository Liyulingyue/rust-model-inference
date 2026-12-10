# Qwen4 Vulkan：路由专家上设备

本文记录 Qwen4 路由专家（MoE）的设备路径：专家表常驻设备，router 在设备上跑，host 从头到尾
不知道一个 token 选了哪些专家。

[层内 hyper-connection 设备化](vulkan-hc-layers.md) 与[显式 Auto 会话](vulkan-session.md)另列。

**当前状态：设备路径已实现并有合成夹具的逐段实测，尚未接进 Qwen4 的 forward。** 下面记录的是
已经量到的数字和已经解决的算子问题，以及接线前必须解决的三件事（见[遗留](#遗留)）。

## 为什么是算子的问题

这台机器（aarch64 + NVIDIA GB10 统一内存）上的带宽上限是量出来的，不是推的：

| 读什么 | 速率 |
| --- | ---: |
| 设备读内存（256 MB / 1 GB） | **250 GB/s** |
| 设备读缓存（16 MB） | 779 GB/s |
| host 读内存（16 线程，8 GB） | 121 GB/s |

设备能读到的内存带宽是 host 的两倍，所以「GPU 追不上 CPU」不是硬件上限。但 host 的 MoE
只有 12.5 GB/s 的权重带宽（29.08 ms/token 里读了 365 MB），**它卡在算术上**：host 把 Q8_0
块反量化成浮点再做 f32 乘加，设备的 int8 dot 流水线没有这个开销。

路由专家占 host forward 的 39.2%，是最大的一块，所以先把它做对。

## 设备路径长什么样

- 专家表整表常驻设备：每层 256 个专家 × 3 个投影 = 855 MB，41 层合计 **35 GB**。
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

### 专家投影：一个 warp 一行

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

## 分段实测

Qwen4-35B-A3B 的形状（2048 宽输入、512 宽专家、256 个专家选 8 个），夹具里 8 个被选中的
专家的权重共 26.7 MB。同一份权重，设备与 host 各跑 50 轮取最小值。

```
device=0.1855 ms, host=0.2965 ms, worst_max_abs=3.815e-06, empty_submit=0.0358 ms
  whole (amortized) 0.1855 ms
  stage router   0.0130 ms
  stage route    0.0412 ms
  stage experts  0.0915 ms
  stage silu     0.0929 ms
  stage down     0.1760 ms
  stage reduce   0.0115 ms
```

分段是**累加**的（每个 stage 包含它之前的 stage），所以相邻两行之差才是这一段自己的时间：

| 段 | 自己的时间 | 搬运量 | 带宽 |
| --- | ---: | ---: | ---: |
| router 投影 `[2048 → 256]` | 13.0 µs | 0.56 MB | 43 GB/s |
| router kernel（softmax + top-8） | 28.2 µs | — | — |
| 8 个专家的 gate/up | 50.3 µs | 17.8 MB | 354 GB/s |
| SiLU | 1.4 µs | — | — |
| 8 个专家的 down | 83.1 µs | 8.9 MB | 107 GB/s |
| 归约（加权求和 8 个专家） | 11.5 µs | — | — |

设备整体比 host 快 37%（0.1855 vs 0.2965 ms）。host 的 0.2965 ms 里有一大半是反量化与浮点
乘加，不是搬运。

**wall 与摊薄的差别**：一次提交（0.30~0.50 ms）里包含 fence 等待（空提交 0.036 ms）和首轮
冷启动；把同一个 stage 在一条 command buffer 里记录 20 次再提交，得到的是纯工作的时间。
真实推理里 41 层的 dispatch 都在同一条 command buffer 里连续记录，摊薄后的数才是该看的。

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

top-k 的边界由最后几位决定，所以这个差**有可能**换掉边界上的专家 —— 与[层内 HC 设备化](vulkan-hc-layers.md)
里记录的整条因果链是同一类问题。接进 forward 之前必须先量清楚。

## 遗留

1. **接线**：设备 MoE 还没接进 `src/models/qwen4/forward.rs`。要处理的是：MoeRuntime 与 HC
   的 arena 共享、41 层各一套专家权重、PLE 前后同步、与 MTP 互斥、数值门禁。
2. **35 GB 的设备内存**：整表常驻意味着 35 GB 的额外占用和一次启动时的上传（本机约 3~5 s，
   未验证）。可行的一条路是导入 GGUF 文件的 fd（`VK_EXT_external_memory_fd`），让设备直接
   读页缓存里的专家权重，零拷贝零额外内存；本机驱动的支持情况未验证。
3. **router 的 kernel 还要再快**：现在是 28.2 µs，占整段 MoE 的 15%。它的形状（256 个专家、
   1 个 token）只有 1 个 workgroup，跑在一个 SM 上。
4. **归约段**：11.5 µs 花在一个只读 64 KB 的 dispatch 上，是固定开销而不是计算。
