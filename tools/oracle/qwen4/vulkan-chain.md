# Qwen4 Vulkan：设备链（一次提交覆盖一层）

本文记录 Qwen4 的**设备链**：hyper-connection 的 mixer、稠密注意力的投影、递归（GDN）层
和路由专家在**同一条 command buffer** 里记录，**一层两次提交**，层间的中间结果留在设备上。

[整层上设备](vulkan-whole-layer.md)是方案；[层内 hyper-connection 设备化](vulkan-hc-layers.md)、
[路由专家上设备](vulkan-moe.md)、[注意力投影上设备](vulkan-moe.md#注意力投影也搬上设备)是它的零件。
本路径是 opt-in（`RMI_QWEN4_VULKAN_CHAIN=1`，`--compute auto`），默认仍是 CPU 权威路径。

## 为什么要有它

设备上的每段工作各自提交、各自等一次栅栏，而栅栏这一侧的代价与工作本身同量级：

| 读什么 | 速率 |
| --- | ---: |
| 一次提交读 855 MB 的专家表 | 365 GB/s |
| 每轮一次提交读 855 MB，轮间不空转 | 220 GB/s |
| 每轮一次提交读 855 MB，轮间空转 1 ms | 16.9 GB/s |
| 真模型：每层读 8 MB（8 个专家 × 1 MB） | ~11 GB/s |

真模型每层只有 8 MB，读不满 DRAM 的流水线，于是每层 0.54 ms 里只有 0.11 ms 是真的读，
**0.43 ms 是唤醒与调度**。颗粒度小是根因。

既有分段路径（`RMI_QWEN4_VULKAN_HC_LAYERS` + `_MOE` + `_ATTN`）实测 **171 次提交 / forward**
（4.2 次/层）；设备链是 **82 次 / forward（2 次/层）**：

| 路径 | 每次 forward 的提交数 | 每次提交的 record 时间 | 设备侧总时间 |
| --- | ---: | ---: | ---: |
| 设备链 | 82 | 1.98 ms | 162 ms |
| 既有分段（HC 层内 + MoE + 投影） | 171 | 0.711 ms | 121 ms |

设备链的提交数少一半，每次提交里装的东西更多（多出来的 41 ms/forward 是设备上的 GDN，
既有分段路径的 GDN 在 host 上）。

## 路径长什么样

```
layer head: 折回上一层的 block → mix 出注意力的 block input →
            交给投影（稠密层）或递归层（GDN）→ 投影 Q/K/V 或跑 GDN
            [host: 稀疏注意力 / 什么都不做]
layer tail: 折回注意力的输出 → mix 出专家的 block input →
            交给专家 → 跑专家
            [host: 共享专家]
```

- **残差常驻设备**：4 条 HC 残差流在设备的 HC arena 里，forward 开始时用 token embedding
  播种一次，之后不再回 host（PLE 层除外，它要在 host 上读写残差，前后同步一次）。
- **GDN 在设备上，状态也在设备上**：卷积状态与扫描状态留在 arena 里，来回搬比层本身还贵。
  递归层的输出不回 host，直接交给 HC 的折回。
- **跨 arena 的 hand-off 走设备**：三个 runtime 各有自己的 arena（`BatchedLinearRuntime`
  各自持有 `Qwen3Ops`），交接用 `TokenCommands::copy_region` 记录一次 buffer copy，
  数据不经 host，提交边界留在 host 真正需要数值的地方。
  这不是[整层上设备](vulkan-whole-layer.md)里说的「共享 arena」，是它的等价但更小的做法：
  共享 arena 仍然更干净，代价是要改四个 op 的区域分配。
- **MTP 与本路径互斥**：draft 需要 host 侧的残差，而且要把递归状态退回去；设备上的状态
  还不能回退，所以启用 MTP 时本路径被关闭（`session/qwen4_mtp.rs`）。

## 数值边界

设备链把递归层**合并成一次提交**之后，mixed 行与不合并时**逐位相同**
（`qwen4.hc_mixed` 逐层对拍：10 个稠密层 × 13 次出现 = 130 次比较，max_abs = 0）——
合并提交只是把两段录进同一条 command buffer，不动数字。

设备链与「既有设备路径」（HC、注意力、MoE 都上设备，但没有整层提交）**并不逐位相同**
（同一组比较，最大 max_abs = 5.145e-01，130 次里有 108 次不同）：两条路径在专家路由的
边界上换掉了不同的专家，属于上面那条已知的分叉，不是链引入的新差异。

与 host 的差异是既有的那一份：设备 HC 的 mix 是量化 GEMV、host 的是浮点 matmul，块输入差
约 1 ulp；设备 MoE 的 int8 dot 的归约顺序也不同（2.6e-06）。逐层漂移：

| 层 | CPU vs 设备链（max_abs） | CPU vs 仅设备 HC |
| ---: | ---: | ---: |
| 0 | 2.4e-07 | 2.4e-07 |
| 1 | 1.7e-06 | 4.8e-07 |
| 3 | 2.7e-06 | 4.8e-07 |
| 4 | **4.0e-03** | 9.5e-07 |
| 9 | 2.2e-02 | 3.2e-06 |

第 4 层的跳变是 MoE 的 top-k 边界换掉了专家（量化边界上的不连续），与既有设备路径同源：
设备链 = 设备 HC + 设备 MoE 的叠加，所以比「仅设备 HC」早几层翻转。

**因此验收走统计口径**（`tools/oracle/qwen4/compare_moe_routing.py` 按 `(name, layer, step)`
对拍），不要求整段文本逐字相同。

## 真模型实测

Qwen4-35B-A3B（ModelScope `unsloth` 的 Q8_0，两个分片 59,993,231,392 B），aarch64 +
Nvidia 机器的统一内存，16 线程，18 token 提示 + 32 token greedy。

| 指标 | CPU | 设备链 | 差 |
| --- | ---: | ---: | ---: |
| prefill（18 行） | 0.90 s | 3.94 s | +338%（含 34.2 GB 权重上传 3–5 s） |
| decode（31 次） | 2.72 s | 3.13 s | **+15%** |
| 生成速度 | 11.4 t/s | 9.9 t/s | −13% |

分段计时（每 token）：

| 段 | CPU | 设备链 |
| --- | ---: | ---: |
| 注意力（host） | 24.9 ms | **3.5 ms** |
| MoE（含设备尾提交 + host 共享专家） | 27.0 ms | 30.0 ms |
| HC mix（host） | 11.4 ms | 0（设备） |
| 词表投影（host） | 6.6 ms | 6.3 ms |
| 其它（含每层的 head/tail 提交） | 0.8 ms | 39.2 ms |
| forward wall | ~72 ms | 79–88 ms |

**设备链把 host 的注意力段从 24.9 ms 压到 3.5 ms**（30/40 层是 GDN 递归层，现在在设备上，
host 只剩 10 层稠密注意力的稀疏部分），但**端到端仍比 CPU 慢 15%**，账在三处：

1. **设备做同样的活更慢**：设备侧 162 ms/forward，host 侧同样的活约 120 ms。差在
   hyper-connection 的 mixer：单行 GEMV 撑不满设备，权重带宽只有 10.9 GB/s，而 host 的
   16 线程浮点 matmul 是 27.2 GB/s（[层内 HC 设备化](vulkan-hc-layers.md)）。
2. **每层两次提交的固定开销**：82 次提交 × ~0.2 ms ≈ 16 ms/token。
3. **设备的读取仍在「空转」区间**：host 只在 10 层稠密注意力上做事，其余 30 层 host 全闲，
   设备与 host 仍然交替。

> **更正（2026-12-21）**：上面那句「**端到端仍比 CPU 慢 15%**」已经不成立 ✓ ——
> 设备链现在**比 CPU 快** ✓（2026-12-21 实测，6 轮顺序平衡 ✓，同一个提示 32 token
> greedy ✓）：decode **2.369 → 1.616 s（+31.8% ✓）** ✓、每 token **74.1 → 50.3 ms** ✓、
> prefill **3.87 → 3.51 s（+9.2% ✓）** ✓、端到端 **7.82 → 6.83 s（+12.6% ✓）** ✓。
> 三处账的现状：**提交数 82 → 52** ✓（递归层合成一次提交 ✓，
> 11 个稠密层仍是 head + tail 两次 ✓）；设备侧不再是主要的短板 ✓，**host 每层
> ~275 µs 的开销**（record 73 + shared expert 73 + fence 唤醒 130 ✓）乘以 41 层
> ≈ **11 ms/token** ✓ 成了最大的那一项 ✓（见下面「判决实验：设备每层空转的 ~11 ms
> 去哪了」✓）。

### 判决实验：合并提交不是瓶颈，布局才是

递归层在 head 与 tail 之间 host 什么都不做，所以这两段可以进同一条 command buffer。
实测（每层，aarch64 + Nvidia 机器，16 线程）：

| | 每层设备时间 | 提交数 |
| --- | ---: | ---: |
| 不合并（head + tail 两次提交） | ~1700 µs | 2 |
| 合并（一次提交） | ~1650 µs | 1 |

**合并只省了约 50 µs 一层（3%）**：提交开销不是主因，设备那 1.65 ms 是真活。
（墙钟仍有 6% 的差别：78.5 → 73.8 ms/token，decode 1.063 → 1.025 s，因为整条 forward
的提交数少了。合并因此是默认开的，`RMI_QWEN4_VULKAN_CHAIN_MERGE=0` 可以关掉。）

分层速率（每层的字节 ÷ 设备时间）：

| 段 | 字节/层 | 设备 | host |
| --- | ---: | ---: | ---: |
| HC mixer（两次 mix） | 8.4 MB | **15.6 GB/s** | 27.2 GB/s |
| GDN 的三个投影 | 33.7 MB | ~47 GB/s | ~40 GB/s |
| 路由专家（已经 flat 布局） | 25.2 MB | ~63 GB/s | 12.5 GB/s |

**设备最差的一段是 HC mixer**：它比 host 还慢一倍，而它正是 block 布局的受害者
（见上面的「设备的账」）。专家投影已经用 flat 布局拿到了 63 GB/s，HC mixer 与 GDN 还在
block 布局里 → 下一步是布局，不是提交结构，也不是共享专家。

### 更正（2026-12-18）：上面的「每段速率」是除出来的，不是量出来的

上面那张表（HC mixer 15.6 GB/s、GDN 47 GB/s、专家 63 GB/s）和「每 token 2.49 GB 只跑出
35 GB/s」这一段，都是**把每段的时间除以它读的字节**得到的。层里**读权重的那几段其实
很快**——实测（设备自己的钟 ✓，见下）：

| 段 | 字节 | 设备时间 | 速率 |
| --- | ---: | ---: | ---: |
| GDN qkv | 18.4 MB | 96 µs | **196 GB/s** |
| GDN gate | 8.4 MB | 51 µs | **165 GB/s** |
| GDN out | 8.4 MB | 55 µs | **153 GB/s** |
| 专家的 gate_up | 25.2 MB | 107 µs | **235 GB/s** |
| 专家的 down | 12.6 MB | 51 µs | **247 GB/s** |

这台机器的 DRAM 上限是 250 GB/s（带宽探针 ✓）→ **读权重的几段已经在上限附近** ✓，
不是「只用掉 14~24%」✓。夹具里那个 365 GB/s 高过 DRAM 的上限 ✓ → 那是 **L2 命中**的
数字 ✓，不能拿来当「设备能跑多快」的基准 ✓。

层慢在别处：**依赖链上每个 dispatch 的延迟**（连只读 8 KB 的量化都要 29 µs ✓）和**几段
真实的计算**（状态扫描 ✓、router ✓）。

### 设备自己的钟：GPU 时间戳

`RMI_GPU_TIMESTAMPS=1` 打开阶段打点 ✓：提交的阶段边界往 query pool 写时间戳 ✓，提交
结束后读回来 ✓。mark 之间的时间是**设备自己**在那段上花掉的 ✓ —— 隔离夹具做不到这件事 ✓
（设备空闲时 208 MHz、忙时 2020 MHz ✓，而且每段自己付一次提交 ✓）。

一个递归层的构成（Qwen4-35B-A3B ✓，GPU 自己的钟 ✓）：

| 段 | µs | 说明 |
| --- | ---: | --- |
| **chain.experts** | **273** | router 81 + route 27 + gate_up 107 + silu 6 + down 51 |
| gdn.scan | **94** | 状态扫描 ✓（128 lane ✓ 之后 126 ✓，**列主序**之后 94 ✓，原来 189 ✓） |
| gdn.qkv | 96 | 18.4 MB ✓ |
| gdn.gate / gdn.out | 51 / 55 | 各 8.4 MB ✓ |
| 两个 mixer | 253 | norms 50 + 低秩 74 + 门 54 + 逐元素 16 |
| gdn.quant / beta / alpha / conv | 29 / 14 / 12 / 21 | |
| **chain.copy ×3** | **42** | 三次跨 arena 的拷贝 ✓（97 ✓ 之后 ✓，每次只搬 8–32 KB ✓） |
| chain.combine ×2 | 13 | |

**多发一遍并行的 dispatch 是免费的** ✓（实测：把 mixer 的四个 norm 多发一遍 ✓，层时间
不变 ✓）→ 所以「层里有 32 个 dispatch」不是重点 ✓，**依赖链的长度**才是 ✓。

**一个 dispatch 慢，不一定是它读的字节多** ✓：状态扫描只动 64 KB 的状态 ✓，却比读
18 MB 的 qkv 还慢一倍 ✓。原因是它**每个 lane 的活多** ✓、而 workgroup 只有两个 warp
藏不住访存延迟 ✓（一个 workgroup 落在一个 SM 上 ✓）→ 改成 128 lane ✓（一个 lane 一行
✓）后 189 → 126 µs ✓，decode 快 4.02% ✓。

**剩下的 126 µs 里有一半是访存模式** ✓：一个 lane 拥有一行状态 ✓，行主序下 warp 读
同一列要落在 32 条不同的 cache line 上 ✓，每条只用 4 B ✓，而 lane 自己的私有数组
（512 B/lane ✓）把那些 line 挤出去 ✓ → 状态被**取 8 遍** ✓。改成**列主序** ✓
（`state[column * head_dim + row]` ✓，只改地址 ✓，数值逐位不变 ✓）：**126 → 94 µs** ✓，
decode **54.0 → 51.1 ms/token（+5.34% ✓，4 轮顺序平衡 ✓）** ✓，夹具 18/18 ✓、
门禁 8/8 ✓。

**剩下的 ~96 µs 还没有定论** ✓：把 key 与 query 暂存进 shared memory ✓（每个 lane
都读同一份 ✓）**没有收益** ✓（100 → 104 µs ✓，那些广播读本来就是 L1 命中 ✓）；去掉
状态的写回只省 4–8 µs ✓；去掉初始读反而更慢 ✓（但那时算术的输入变了 ✓，实验被污染
✓）。开销在**计算循环本身** ✓（私有数组 64 KB/workgroup ✓ + 依赖链 ✓）✓，而更早那个
「把一半状态搬进 shared memory」的实验是**更慢** ✓ → **做法未定** ✓。

### 设备的账：每 token 2.49 GB，只跑出 35 GB/s

| 读什么 | 每层 | 层数 | 每 token |
| --- | ---: | ---: | ---: |
| GDN 的三个投影（qkv 2048×8192、gate 2048×4096、out 4096×2048） | 33.7 MB | 30 | 1011 MB |
| 路由专家（8 个专家 × 3 个投影，width 2048、expert_ff 512） | 25.2 MB | 41 | 1033 MB |
| HC mixer（down/up/inject，两次 mix） | 8.4 MB | 41 | 344 MB |
| 注意力投影（q/k/v/o） | 13.6 MB | 10 | 136 MB |
| **合计** | | | **2.49 GB** |

设备约 70 ms/token → **35 GB/s**；host 读同样的字节用 63.4 ms → 39 GB/s（host 卡在
反量化与浮点乘加上）。DRAM 的上限是 250 GB/s（带宽探针），专家投影在 DRAM 上实测 148 GB/s
→ **设备只用掉 14~24%**。

GPU-TRACE 说这不是唤醒：`queue_submit` 只有 15 µs，`wait_for_fences`（设备在跑）是
1.64 ms/submission。

**根因是布局**：路由专家的投影用 **flat 布局**（量化值一段、scale 另一段），而 **GDN
（最大的单项）、HC mixer、注意力投影都还在 block 布局**——Q8_0 的 block 是 34 字节
（2 字节 scale + 32 字节 int8），warp 的一次读跨 8~9 条 cache line 只用掉 128 字节，
内存系统要服务 9 倍的流量。flat 布局在专家投影上已经量到 1.7~2.9×。
下一步见 [TODO](../../docs/develop/TODO.md) 的「稠密投影还在 block 布局」那一条。

### 判决实验：稠密投影的 flat 布局

仓库里已经有三种 Q8_0 布局，稠密投影的判决就是在它们之间选：

| 布局 | 读取分解 | 归约顺序 | 状态 |
| --- | --- | --- | --- |
| native（ggml 的） | 一 lane 一行 | 保序 | 稠密投影在用 |
| transposed（`q8_layout`） | 一 lane 一行 | **保序**（与 host 逐位相同） | 已有，`RMI_GPU_Q8_TRANSPOSED=1` |
| flat（`q8_layout`） | 一 warp 一行 | **变序** | 专家在用，稠密投影新接 |

三种布局在同一份权重、同一份激活、同一个量化 kernel 上量（`qwen4_dense_layouts_on_the_model_shapes`，
Nvidia 机器，16 线程，rows=1）：

| 形状 | 用在哪 | native | transposed | **flat** | flat 的优势 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2048→8192 | GDN qkv | 148.7 | 224.1 | **345.7 GB/s** | 2.3× |
| 2048→4096 | GDN gate | 108.3 | 155.4 | **304.2** | 2.8× |
| 4096→2048 | GDN out | 96.9 | 88.6 | **294.1** | 3.0× |
| 2048→4096 | 注意力 q | 107.1 | 154.8 | **292.8** | 2.7× |
| 2048→512 | 注意力 k/v | **61.9** | 19.6 | 60.6 | 0.98× |
| 8192→256 | HC mixer 的 down | **73.9** | 11.7 | 64.1 | 0.87× |
| 256→8192 | HC mixer 的 up | 104.8 | 124.5 | **122.6** | 1.17× |

三件事由此确定：

1. **flat 赢在行够长、输出够多的地方**（GDN 的三个投影与注意力的 q），输在输出行少的
   地方（HC 的 low-rank 投影只有 256 行、注意力 k/v 只有 512 行）→ **按形状选**，不是
   一刀切。规则写在 `qwen4_flat::flat_layout`：`n_in >= 2048 && n_out >= 1024`。
2. **保序的那条路（transposed）不够快**：0.66~1.13×，在 8192→256 上塌到 11.7 GB/s。
   它逐位相同，但稠密投影要的不是逐位相同，是带宽。
3. **变序的代价是 1.2e-6**（与 host 的 max_abs，专家路径的 2.6e-06 同级）。

#### 接进去的东西

- 新文件 `src/vulkan/ops/qwen4_flat.rs`：**flat 变体函数** `FlatProjection::record`，
  独立于共用的 `q8_matmul`（`q8_matmul` / `record_weight_matmul_rows` 被 8 个模块
  引用，语义一个字没动）。
- 权重在**上传时**由 host 侧重排（`flatten_q8_0_rows_into`），设备上**只留一份**
  （flat 版替掉 block 版，不是两份并存）；GGUF 一个字节不动。
- 开关：`RMI_QWEN4_VULKAN_FLAT=1` 强制 flat、`0` 强制 block，不设则按形状选。
- `Qwen3Ops::shared_shader`：同一个 shader 在一个 arena 里只编译一次。Qwen4 有 90 个
  flat 投影，逐个编译会把 prefill 拖慢 1.4 s。

#### 验收

| | prefill | decode |
| --- | ---: | ---: |
| native 布局 | 3.65–4.36 s | 1.011–1.035 s |
| **flat 布局** | 3.67–3.69 s | **0.941–0.962 s** |

decode 快 6.6%（每层设备时间 1535–1595 µs → 1242–1389 µs），prefill 持平。

（与 main 合并之后重测：block 1.027–1.032 s，flat 0.959–0.966 s，prefill 3.63–3.69 s。）

- **行为口径**：八个问题（首都、算术、自我介绍、法国首都、化学式、一周几天、平方、
  只答城市名），两种布局**全部答对**。其中六个的文本逐字相同；自我介绍与法国首都两个
  的**措辞不同**（变序布局不保证逐字相同，这是它换来的带宽），但答案都对。
  CPU 路径的文本与两条设备路径都不同——那是设备链**既有**的分叉（HC 1 ulp + MoE top-k
  翻转），与布局无关。
- **统计口径**（`qwen4.hc_mixed` 逐层，10 个稠密层 × 13 次出现 = 130 次比较，每次取
  max_abs）：

  | 对比 | 中位 | 均值 | 最大 |
  | --- | ---: | ---: | ---: |
  | CPU vs native（设备链**既有**漂移） | 7.280e-02 | 1.587e-01 | 1.688e+00 |
  | CPU vs flat | **6.390e-02** | **1.483e-01** | 1.262e+00 |
  | native vs flat | 6.401e-02 | 1.288e-01 | 7.937e-01 |

  flat 与 CPU 的偏差与 block 路径**同级**（中位与均值都略小，最大也小）——flat 没有引入
  额外的数值漂移。这一组数字在**与 main 合并前后逐位相同**，说明合并没有动过数值。

### 判决实验：共享专家上设备 —— 算子免费，端到端不划算

共享专家在 host 上是每层 438 µs（每 token 17.5 ms）：它把 3.3 MB 的 Q8_0 权重
**每个 token 重新反量化一遍**。搬上设备后，MoE 的输出就不出设备，连续的递归层才能进
同一条 command buffer——那是「一次提交覆盖多层」的前提。

**做了什么**：MoE 的运行时多带共享专家的四份权重（gate/up/down 的 Q8_0 与
`gate_inp_shexp` 的 F32），新 shader `sigmoid_scale_add.comp`
（`out += sigmoid(gate) * addition`，gate 每行一个标量），开关
`RMI_QWEN4_VULKAN_SHARED=1`。夹具 `qwen4_shared_expert_matches_the_host` 证明
设备端与 host 的公式一致（≤1e-3）。

**测到的**：

| | 每层 | 每 token |
| --- | ---: | ---: |
| host 的共享专家 | 438 µs | 17.5 ms |
| 设备的共享专家 | **100 µs** | **4 ms** |

**算子本身是划算的**——设备上几乎免费。但端到端是：

| | decode（32 token greedy，五次） |
| --- | ---: |
| 共享专家在 host | **2.61–2.64 s** |
| 共享专家在设备 | 3.14–3.24 s（**慢 20%**） |

**根因不是共享专家，是模型的末位数字**。设备端的归约顺序与 host 不同（gate 的
F32 点积差 1e-7，三个投影的 int8 树差 ~1e-4），共享项因此差一点，模型的末位随之
改变，而末位决定两件很硬的事：

- **MoE 的路由换了专家**：设备从 35 GB 的专家表里**散读**选中的 8 个专家，换一组
  就是换一种散读 → moe 段 +18 ms/token。
- **稀疏注意力的选块变了** → attention 段 +4 ms/token。

host 那份共享专家算出的数与 CPU 更接近，反而落在「快」的分支上。

**因此这条路径默认关**（`RMI_QWEN4_VULKAN_SHARED=1` 才开），实现留在树里：它是
「一次提交覆盖多层」的前提，而那一步要等这条路径划算。

顺带记下一个该知道的性质：**设备链的速度对模型的末位数字敏感**。同样的末位差，
在 dense 投影上让 decode 快 6.6%，在共享专家上让它慢 20%。任何改动设备链数值
的东西，都要重新量端到端，不能只看算子。

> **更正（2026-12-22）**：上一节的「慢 20%」是**末位数字**造成的，不是共享专家本身。
> 把末位查清楚之后（下一节），这条路径从慢 20% 变成**快 0.4% ~ 0.9%**，判据也从「答对了」
> 换成**逐位的夹具**。上一节的数字与结论保留在这里，作为「末位差会怎样」的证据。

### 判决实验（2026-12-22）：共享专家上设备 —— scale 留在 host，路径从慢 20% 变成快 0.4%~0.9%

**根因是 sigmoid 里的 exp，不是归约树**。上一节把末位差记成「gate 的 F32 点积差
1e-7、三个投影的 int8 树差 ~1e-4」；逐层逐行对拍之后，**唯一**剩下的差异是 scale
里的 exp：glibc aarch64 的 `expf` 比正确舍入**低 1 ULP**（设备用的是正确舍入的
`exp_accurate`），约 **0.2%** 的参数会差 1 ULP。而 scale 乘的是**整行** → 1 ULP
进残差 → 稀疏注意力按阈值**选块** → 块一变后面全变 → 门禁 7/8（差的那一题是
「阿里巴巴集团通义实验室」对「阿里巴巴通义实验室」）。

**改法**：设备只算两个投影（gate/up 的乘积再过 down，得到 **term**），**scale 留在
host**。host 本来就要算那一行激活（gate 的 F32 点积），scale 只是它的 sigmoid；
libm 的 `expf` 留在 host，末位就与 host 相同 → **逐位相同**。

**测到的**（Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0，40 层）：

| | 每层 | 每 token |
| --- | ---: | ---: |
| host 的共享专家（改前） | 54 µs | 2.2 ms |
| host 的共享专家（改后：只剩 gate 点积 + sigmoid + 相加） | **10 µs** | **0.4 ms** |
| 设备的共享专家（gate_up + silu + down） | **46.5 µs** | **1.86 ms** |

设备侧 46.5 µs 的分解（GPU 时间戳）：gate_up **26.0 µs**、silu **4.1 µs**、down
**16.4 µs**。

**端到端**（顺序平衡 A B B A，12 轮取中位数，32 token greedy；两次独立测量）：

| | ms/token |
| --- | ---: |
| `RMI_QWEN4_VULKAN_SHARED=0` | 48.4 / 48.3 / 48.2 |
| `RMI_QWEN4_VULKAN_SHARED=1` | **48.0 / 48.0 / 48.0（+0.4% ~ +0.9%）** |

对 main（PR #421）：50.1 / 50.6 → **48.4 / 48.1 ms/token（+3.4% ~ +4.9%）**。

**判据是逐位的，不是「答对了」**：夹具 `qwen4_shared_expert_matches_the_host` 现在比
**位模式**（`to_bits`）：设备端的 term 与 host 的 term **0 个元素不同**（夹具的输入是
固定的，所以这个数是确定的，不是掷硬币），乘上 host 的 scale 之后加到 routed 输出上
也**逐位相同**；金标准门禁 **8/8**（改前 7/8）。

**试过并否掉的两个布局**（记在这里，免得重做）：

- **transposed Q8_0**（`q8_layout`：把一 tile 的行放在一起读）：down 投影从
  **16.4 µs 变成 30.7 µs**（慢 1.9×）。这条形状下 native 的读并不散（一个 workgroup
  已经有 32 个），而 transposed 的 kernel 还要把输入搬进 shared memory，净亏。
- **flat 布局**（`qwen4_flat`，路由专家用的那个）：dense 投影上快 2.7–3.4×，但它的
  归约是「一行交给一个 workgroup 的 lane 们再按树相加」，与 host 的「按块顺序累加」
  **顺序不同** → 末位不同 → 回到上一节那个坑。

**设备侧还差在哪**：两个投影都不是带宽受限，是**并行度**受限：

| | 字节 | 设备时间 | 速率 | warp |
| --- | ---: | ---: | ---: | ---: |
| gate_up | 2.1 MB | 26.0 µs | 81 GB/s | 16（512 行 / 32 lane） |
| down | 1.05 MB | 16.4 µs | 64 GB/s | 64（2048 行 / 32 lane） |

DRAM 的上限约 250 GB/s，而路由专家的 down（flat 布局、8 个专家）跑到 **~215 GB/s**。
差的是**并行度**不是带宽：**一个 lane 一行**，所以并行度 = 输出行数 / 32 = 16 与 64 个
warp；每个 warp 串行走完一行的 64（或 16）个 block，每一步都在等 DRAM → 时间 =
步数 × 延迟 ≈ 26 µs。**再拆 workgroup 没有用**（warp 的总数由行数定死，一个 workgroup
覆盖 32 行还是 64 行，warp 数不变，只是换 SM）。
要真快只能像 flat / tiled kernel 那样**把归约轴拆给 lane**（每个 lane 走一部分 block，
再按树相加）—— 但那**改归约顺序** → 末位不同 → 回到上一节那个坑。
（顺带量到的一件事：**设备会让没有依赖的 dispatch 部分重叠**。把共享专家的 gate_up
再录一遍（deferred，中间没有 barrier），两次的 wall 时间是 26.0 + 16.4 µs 而不是
26.0 × 2 → 重叠了一半，合起来的带宽 99 GB/s 比单个的 81 GB/s 高。**但把它接到链上
是亏的**：让共享专家的 gate_up 与路由专家的 gate_up 并发（两者之间不设 barrier，
之后补一个），端到端**慢 4.6% ~ 7.8%**（10 轮顺序平衡：48.4 → 51.3 ms/token 与
47.9 → 51.6 ms/token）。连「共享专家不开、只把路由专家 gate_up 的 barrier 挪到同一处」
的对照也是慢 4.6% —— 录出来的命令流应当完全一样却更慢，**没解释清楚**；能说的结论
是**路由专家 gate_up 之后的那个 barrier 在这个驱动上是承重的**，动它之前要先有设备级
的测量。）

**仍然默认关**（`RMI_QWEN4_VULKAN_SHARED=1` 才开）。这台机器是 aarch64：host 的 Q8_0
kernel（NEON）是「每块一个精确的 int32 点积，再 fma 进一个累加器」，与设备的 mode-1
路径**逐位相同**。x86 的 AVX2 kernel 是 8 个 lane 各累加再按树求和，那棵树与设备的
mode-8 相同（`hsum_ps` 的形状一样），但它的**尾部行**（不足 4 行一组的）走的是另一个
归约（单个累加器）→ 与设备不同。本模型的共享专家输出行数（512、2048）都能被 4 整除，
所以尾部不出现 —— 但这没有在 x86 上验过。要默认开，先在 x86 上跑这个夹具。

**一个判据上的更正**：本文件与提交信息里「64 token greedy 与 main 逐字相同」这句话
**不可靠** —— 设备链的输出本身**不是逐位可复现的**（见下面「设备链的输出不是逐位
可复现的」一节）：同一个二进制、同一个 prompt，重复跑会给出不同的续写，16 线程下
约 1/6 的概率，**`--threads 1` 下也会出现**（main 的 64 token 跑与它自己的 32 token
跑在第 ~28 个 token 就分岔）。所以逐字对比只能当「这次碰巧一样」的旁证，判据要用
**逐位的夹具**与**金标准门禁**。

### 判决实验（2026-12-24）：scale 在 host 还是在设备，是接线之后的另一个开关

上一节把「scale 留在 host」写成了唯一的做法，其实**「保持设备接线」与「scale 由谁
算」是两件事**：设备照样算共享专家的两个投影（接线不变），scale 的位置只是接线
之后的一个变体。新增开关 `RMI_QWEN4_VULKAN_SHARED_SCALE=host|device`，**默认 host**；
`device` 时设备连 gate 的 F32 点积、sigmoid 与 `out += scale * term` 一起做，host 一行
都不碰（host 不再读回 term）。

**设备端可以做到逐位相同，但有两道坎**：

1. **gate 的点积顺序**。host 的 NEON 是「每 4 个乘积分开乘、分开加、左到右累加」
   （`src/ops/kernel/f32/neon.rs`），所以设备不能按树相加。新 shader
   `f32_dot_scale.comp`：**乘积并行算、lane 0 顺序相加**（顺序不能拆，乘积可以并行）。
   一个 lane 自己串行读 2048 个权重时是**访存延迟**受限（实测 ~275 µs/层），
   改成并行算乘积后降到 **24 µs**。
2. **设备的 f32 除法不是正确舍入**。`1 / (1 + exp(-gate))` 里，exp 与加法都与 host
   逐位相同（用仓库已有的 `glibc_expf.glsl` 转写 glibc 的 `expf`，需 `shaderFloat64`），
   但**除法**在约 **1/8** 的参数上差 1 ULP → scale 差 1 ULP → 整行差 → 门禁 5/8
   （capital / code / science 三题不同）。改法：**商在 f64 里取，再舍入一次到 f32**
   （单次舍入 vs 双重舍入的差别约 1/5 亿）→ 512 个 gate 上与 host **0 个不同**。

**判据**：新夹具 `qwen4_shared_gate_and_scale_match_the_host`（4096 行）—— gate 与
scale 都与 host **0 个元素不同**；金标准门禁 **8/8**（三个变体：SHARED=0、
SHARED=1+scale=host、SHARED=1+scale=device 全过）。

**测到的**（8 轮逐轮轮换，取中位，32 token greedy）：

| | ms/token |
| --- | ---: |
| `RMI_QWEN4_VULKAN_SHARED=0` | 48.16 |
| `RMI_QWEN4_VULKAN_SHARED=1` + `SCALE=host` | **47.89** |
| `RMI_QWEN4_VULKAN_SHARED=1` + `SCALE=device` | **61.84（慢 29%）** |

**慢的原因不是 kernel**：GPU 时间戳上 dot 24 µs + scale_add 4 µs。真正的账在
**链的时序**上 —— fence 等待 1538.8 → 1938.1 ms（1666 次提交，+240 µs/提交），
stage trace 上 attention 段 3.5 → 10 ms/token：**host 提前做完，得多等设备**。
对照实验：给 host 变体**加一个无害的额外 dispatch**只多 0.6 ms/token
（48.3 vs 47.9），所以**不是 dispatch 的数量**，是 host 不再读回 term 之后链的
等待位置变了。

**结论**：**scale 留在 host**（默认）。`device` 变体留着：它是「设备端能逐位复现
host 的 sigmoid」这件事的证据，也是以后链的时序改了之后可以重测的开关。

**更正（同日晚些时候）：上面那 29% 不是 GPU 侧慢，原因没有闭合。** 逐条排除：

| 怀疑 | 判决 | 证据 |
| --- | --- | --- |
| GPU 的 kernel 变慢 | **否** | GPU 时间戳：merged 层 +1.9%、dense tail **−10%** |
| dispatch 的数量/位置 | **否** | host 变体里加**同样**的两个 dispatch（gate 点积 + 末尾的
  scale+add）只多 **1 ms/token**（47.89 → 48.91） |
| 模型落在「重」的轨迹上 | **否** | 两变体的逐层状态（140 条 `qwen4.hc_mixed` 记录）**逐位相同**
  ⇒ 稀疏注意力选块一样、工作量一样 |
| 每次提交完成得更晚 | **是** | 按提交类型分账（`RMI_COMPUTE_TRACE`）：**merged 提交
  +239 µs/层**（2426 → 2665）、tail 不变、head +387 µs（纯粹是等得更久） |

⇒ 剩下唯一的嫌疑是 **device 变体的 host 路径**：它做的活**更少**（不读回 term、
不算 gate/scale/不加），却更慢 —— **这条因果链没有闭合**。

**判据上的教训**：**墙钟不是这条路径的判据**。两条路径的状态逐位相同、工作量相同，
墙钟仍差 30%。要判「变体值不值」，得先把两边落在同一条轨迹上（本例已经做到），
再解释剩下的差；否则量到的可能是轨迹差异，不是变体差异。
**设备链的输出本身不可逐位复现**（见下节），所以「同一条轨迹」这件事只能靠
「状态逐位相同」来保证，不能靠重复跑撞上同一���。

### 判决实验（2026-12-25）：那 29% 的原因闭合了 —— 是 host 的线程池在 park

上面那条「device 变体的 host 路径更慢」的因果链，答案是：**它没有更慢，是 host 的
线程池睡过去了**。

**怎么发现的**：device 变体的 stage trace 里 **attention 段比 host 变体慢一倍**
（6.97 vs 3.25 ms/token），而 attention 是**纯 host 的活**（稀疏注意力的选块与归约），
两边的输入逐位相同、工作量相同。把它按线程数拆开：

| `--threads` | host 变体的 attention | device 变体的 attention |
| --- | ---: | ---: |
| 1 | 5.93 ms | 7.01 ms |
| 16 | **2.49 ms** | **7.04 ms** |

**16 个线程在 device 变体里一点用都没有** —— 和单线程一样慢。

**原因**：`ComputePool` 的 worker 空闲 `PARK_AFTER = 2 ms` 就 park，唤醒一个 park 住的
worker 要几十微秒。**device 变体让 host 在层与层之间无事可做**（不读回 term、不算
gate/scale/不加、也不写 block），一段就是几十毫秒 ⇒ worker 全部 park ⇒ 稀疏注意力
（唯一需要它们的 host 活）每次都要付唤醒代价：**10 个稠密层/token × ~400 µs ≈ 4 ms**。

**修法**（`ComputePool::set_keep_warm`）：device 链在跑的时候让 worker 别 park，跑完
再让它们回去 park。默认关闭 ⇒ 别的路径行为不变。

**顺带修的**：**一次提交覆盖多层**。层布局是 3 递归 + 1 稠密（10 组），稠密层是 host
稀疏注意力的位置，所以它把链切开；**三个递归层之间 host 没有任何活**，而 device 变体
里 host 一层都不碰 ⇒ 一段递归层可以共用一个 command buffer：

| | merged 提交/token | 每 token（8 轮中位） |
| --- | ---: | ---: |
| 改前（每层一次提交） | 30 | 63.23 ms |
| 改后（3 层一次提交） | **11** | **59.49 ms** |

**一次提交约值 195 µs**（少 19 次 ⇒ 少 3.7 ms）。开关：`RMI_QWEN4_VULKAN_CHAIN_SEGMENT=0`
退回每层一次提交。

**两条一起之后的账**（8 轮轮换中位，32 token）：

| | 每 token |
| --- | ---: |
| `SHARED=1` + `SCALE=host` | 47.49 ms |
| `SHARED=1` + `SCALE=device`（每层一次提交） | 49.12 ms |
| **`SHARED=1` + `SCALE=device`（分段）** | **46.88 ms** |

**再加一条（同日）：稠密层的 tail 顺带装上它后面那段递归层** —— 稠密层的专家和后面
那段递归层之间**没有 host 的活**（tail 把 block 留在设备上，那段的第一层自己折回）。
于是 tail 的 command buffer 连那段一起录：

| | 提交/token | 每 token（8 轮中位） |
| --- | ---: | ---: |
| 分段（11 次 merged + 10 head + 10 tail + 1 PLE + 2） | 34 | 46.88 ms |
| **tail 携带下一段（2 次 merged + 10 head + 10 tail + 1 PLE + 2）** | **25** | **45.44 ms** |

同一次 A/B：host 的 scale 47.37、device 每层一次提交 49.02、device + 分段 45.44
⇒ **device 变体比 host 的 scale 快 4.1%**。

**再一条小的（同日）**：GDN 的 qkv 与 gate 两个投影原来各自以一条 barrier 收尾，但它们
写的是不相交的区域、读的是同一份预量化结果，而 alpha 之后那条显式 barrier 已经覆盖
四条投影 ⇒ 改成 deferred。**45.50 → 45.28 ms/token**（8 轮中位，0.5%），门禁过。

**⇒ 更正上一节的结论：`scale 留 host` 不再成立。** device 变体现在是最快的一条
（比 host 的 scale 快 1.3%），它的代价是 host 每层都不碰（这正是分段的必要条件）。
默认仍是 host：**1.3% 的差在测量噪声量级**，而 device 变体把 host 的每层工作整个去掉，
是「一次提交覆盖多层」这条更长的路的前提。

**更正（同日再更正）：上面那条「SM 时钟停在 208 MHz」是**测错了**。**
采样用的运行因为 `--max-context 128` 太小而失败（"Qwen4 needs 146 tokens"），
量到的是**模型加载阶段**（34.2 GB 的传输），不是 decode。`nvidia-smi dmon` 的最后一列
是 **pclk（PCIe 时钟）**，不是 SM 时钟 —— 我把列读错了。

**重新测**（`--max-context 4096`、256 token、`nvidia-smi --query-gpu=clocks.sm,
utilization.gpu` 每 0.2 s 一次）：

| 阶段 | utilization | sm 时钟 |
| --- | ---: | ---: |
| 加载（34.2 GB 传输） | 0% | 208 MHz |
| **decode** | **82%** | 208 MHz（读数不可信：同一台机器在 prefill 的密集段读到过 2288 MHz） |

**⇒ 能站得住的结论只有两条**：① **decode 期间设备利用率 82%** —— 设备**不是**闲着的，
「设备链有一半时间在等」这个说法不成立；② `clocks.sm` 在这台机器上**读数不可信**
（加载期与 decode 期都读 208，而 prefill 的密集段读到 2288），**不能用它判断时钟**。
**⇒ 「把时钟升上去」这条线索作废**（TODO 里那条更正），**下一步的杠杆回到 kernel
本身**：每层 ~33 个 dispatch、每层 ~1.2 ms，而 GPU 时间戳上每个 mark 之间只有几微秒
的活 ⇒ **成本在 dispatch 的延迟与 barrier 上，不在算术上**（时间戳本身把时间线放大
~4.6×，所以那些 mark 的绝对值只能横向比）。

### 判决实验（2026-12-25）：设备链 vs CPU 路径 —— 现在设备链快 1.72×

这份记录开头写的「设备做同样的活更慢、端到端比 CPU 慢 15%」，现在**整个反过来了**。
同一台机器、16 线程、32 token greedy、6 轮轮换取中位：

| | 每 token |
| --- | ---: |
| CPU 路径（`RMI_QWEN4_VULKAN_CHAIN=0`，共享专家在 host） | **80.65 ms** |
| 设备链（`CHAIN=1` + `SHARED=1` + `SCALE=device` + 分段） | **46.79 ms** |

**⇒ 1.72×**。三件事一起把这个前提翻过来的：

1. **共享专家的 scale 上设备**（host 一层都不碰）——它本来占每 token 17.5 ms；
2. **连续 3 个递归层一次提交**（merged 提交 30 → 11/token，一次提交约值 195 µs）；
3. **host 的线程池在设备路径上别 park**（稀疏注意力 6.97 → 3.29 ms/token）。

**判据上的教训（补）**：**「设备慢」这个前提本身也要重新量。** 那天三次测量都建立在
「共享专家在 host、每层两次提交、线程池会 park」这三件事上，它们改一条，结论就翻。
**推论**：任何「A 比 B 快」的结论，都要写清楚**它是在哪一组开关下测的**。

### 判决实验：设备端每层的时间去哪了

设备链的 decode 是 41 层 × 每层一次提交。**每层 1600 µs 的分布**（分相实测，每段
单独提交，因此每段都多付一次排空）：

| 阶段 | 每层 | 说明 |
| --- | ---: | --- |
| HC mixer ×2 | ~660 µs | 4 个流各一个 RMS norm + 低秩投影 + 门投影 |
| GDN | ~600 µs | 4 个投影 + 卷积 + 状态扫描 + 输出投影；其中 beta/alpha 两个小投影（各 32 个输出、1 个 workgroup）~0.2–0.5 ms 是纯 dispatch 成本 |
| MoE 路由专家 | ~400 µs | 25.2 MB 的散读 → **~56–68 GB/s** |
| 提交排空 | ~100 µs | 空的提交本身就要 54–110 µs |

**MoE 的散读不是瓶颈**（上一轮把它算成 20 GB/s 是错的，见 TODO 的更正）。真正的异常是
**mixer 与 GDN 在 1 行时只有 7–12 GB/s，64 行时却有 90–103 GB/s**（夹具
`qwen4_hc_layer_submit_cost_breakdown`）——decode 只有一行，设备填不满。

**延迟链**是原因：mixer 的四个流归一化写的是互不重叠的区域，却各自带着一条 barrier，
于是四个 dispatch 排队，每个 ~100–150 µs（只发 1 个 norm 时 mixer 的工作是 198 µs，
发 4 个是 643 µs）。去掉中间三条 barrier（**计算逐位不变**，生成结果逐字相同）后：

| | decode（32 token greedy） | 每 token |
| --- | ---: | ---: |
| 改前 | 2.648 s | 85.5 ms |
| 改后 | **2.460 s** | **79.4 ms** |

**MoE 的专家投影不是 24 次 dispatch** —— 它们是 grouped 的两次（gate/up 一次、down
一次）✓，所以那里没有「各自带 barrier 的 dispatch」可并 ✗。同理，「把 MoE 的 24 个专家
投影并行」这条待做是错的 ✗。

同一把尺子还要量别处：GDN 的四个投影、mixer 的低秩投影与 inject 投影、MoE 的 24 个
专家投影，都是互不相关却各自带 barrier 的 dispatch。

#### 判决实验：mixer 的低秩投影与 inject 投影并行

mixer 的低秩投影（down，8192→256）与 inject 投影（8192→4）读**同一份**归一化后的激活：
原来低秩投影自己量化一次（并带 barrier），inject 投影再读那份字节（再带一个 barrier）。
两个 dispatch 互不相关，却排成两趟。

做法：共享路径加**延迟 barrier 的变体**（`record_weight_matmul_rows_deferred` 等四个
新函数，既有函数与既有调用点一字未动），HC 的 mixer 改成：

```
显式量化一次 → inject 投影（不写 barrier）→ 低秩投影（照旧写 barrier）→ SiLU → 门投影 → 逐元素
```

**计算逐位不变**：量化的字节与原来完全一样（同一个 quantize kernel、同一份输入），低秩
投影改成读同一份字节（`PreQuantized` 模式），门投影照旧。32 token greedy 的生成结果与
改前**逐字相同**（金标准门禁 `tools/oracle/qwen4/device_behavior_gate.py` 8/8）。

| | decode（32 token greedy） | 每 token | prefill |
| --- | ---: | ---: | ---: |
| 改前 | 2.454 s | 76.7 ms | 3.7 s |
| 改后 | **2.384 s** | **74.5 ms** | 3.7 s |

4 轮**顺序平衡**的 A/B（两边的先后逐轮轮换）：2.458 / 2.463 / 2.444 / 2.451 vs
2.395 / 2.380 / 2.388 / 2.370 —— 两组完全不重叠 → **快 2.88%**。

**量设备链的规矩（2026-12-17 补）**：两边的先后要**逐轮轮换**。只按「基线先跑」量，
每轮里第一个跑的那次系统性地慢 ~1–2%（上一次提交之后设备降频，模型加载的 25 s 让
它凉下来 ✗），于是这个顺序把基线排在前面、把改动的好处压小了 —— 本条真实值 2.88%，
按「基线先跑」量出来的是 2.25% ✗（同一份代码 ✗，两次结论不同 ✗）。

**一条要更正的直觉**：原以为省掉一步 dispatch 值 ~40 µs（mixer 的 8 步去掉 1 步 → 端到端
~5%），实测只值 ~20 µs。**步数不是等价的**：一步的代价取决于那个 dispatch 有多满 ——
inject 那个 dispatch 的网格只有 2 个 workgroup，它短。省下的是它的延迟，不是「一整步」。
所以「把 N 个 dispatch 并成 1 个」的收益要按那个 dispatch 自己的长短估，不能按步数估。

**再更正一次（同一个量，2026-12-16）**：拿「多发一遍同样的 dispatch」去量边际代价（多发
的字节与原来一样，数字不变，所以没有末位混沌）：

| 多发的那一遍 | 网格 | 读的字节 | 端到端的变化 |
| --- | ---: | ---: | ---: |
| 低秩结果的量化 | 8 个 workgroup | 1 KB | **量不出来**（≤0.3 ms/token，在噪声里） |
| inject 投影 | 2 个 workgroup | 264 KB | 去掉它省 21 µs/mixer（1.7 ms/token） |

**结论**：一个 dispatch 的代价 ≈ 它自己的延迟，而延迟由「每个 workgroup 读多少字节」
决定（读得多、workgroup 少 → 延迟大）。所以：

- **mixer 里剩下的两个融合（elementwise 顺手写 Q8、norm 顺手写 Q8）值 ~0.3%** —— 那两个
  量化 dispatch 本来就便宜 ✗（原来的「各少一步 → ~10%」是错的 ✗）。
- 真正贵的是**读得多而 workgroup 少**的 dispatch：inject（2 个 workgroup / 264 KB）、
  GDN 的 beta/alpha（各 1 个 workgroup / 72 KB）、router。

**MoE 的读速率**：夹具在同样的表上能跑 **367 GB/s**（256 个专家、855 MB、32 轮一次提交）
和 **362 GB/s**（1024 个专家、3.4 GB）—— **表变大 4 倍，速率不掉** ✗，所以
「35 GB 的工作集 → TLB 撑不住」这个假设**不成立** ✗（至少到 3.4 GB 不成立 ✗）。真模型
的每层设备时间 ~1200–1380 µs、读 ~75 MB → **~64 GB/s**，与夹具差 **5.7×** ✗。剩下的
解释是**交错**：真模型的读取与 mixer、GDN 的读取排在同一条 command buffer 里 ✗，夹具里
只有专家表一种流 ✗。这条还没有判决实验 ✗。

**现在 decode 的分账**（每个 decode 步，`RMI_QWEN4_STAGE_TRACE=1`）：

| 段 | 每 token | 说明 |
| --- | ---: | --- |
| moe 段 | 44.5 ms (82%) | 设备链的一层（含两个 mixer、GDN、专家）+ host 的共享专家 |
| head | 6.3 ms (11%) | 注意力投影那侧 |
| other | 5.7 ms (9%) | 词表投影与采样 |
| attention | 3.6 ms (6%) | host 的稀疏注意力 |

**设备链的字节账**（每 token）：路由专家 1.03 GB + GDN 的权重与状态 ~1.2 GB +
mixer ~0.37 GB ≈ 2.6 GB。按设备能跑的 150 GB/s 算，地板在 ~17 ms/token，
现在是 74.5 ms —— 差的不是字节，是并行度。

> **这张表少算了 13 ms** —— 它只覆盖 forward，而 decode 的墙钟里还有 forward 之外的
> 那段（host 的递归状态快照与有限性扫描，~15 ms/token ✓）。见下面「判决实验：设备链下，
> host 的递归状态快照是纯浪费」。改完之后：**moe 段 45.4 ms (93%)、other 8.6 ms (8%)、
> attention 3.6 ms (8%)**（other 里现在含设备上的词表投影 2.7–3.4 ms ✓，head 段归零 ✓
> —— 投影走 `try_forward` 提前返回，不再计入 head 段），forward wall 57.5 ms，
> **decode 每 token 54.6 ms** ✓。

### 判决实验：设备每层空转的 ~11 ms 去哪了

**测法**：host 侧在提交前后各记一个时刻（`Instant`），与 GPU 时间戳（设备自己的钟）
对齐。递归层（41 层里的 30 层）一次提交：**墙钟 ~1070 µs，设备忙 ~800 µs**，差的
**~275 µs** 就是 host 在设备空转时做的事。按提交的时刻排出来，每层的时间线是：

```
record 73 µs │ 提交 → fence（设备忙 800 + 唤醒 ~130 µs）│ host 的 shared expert 73 µs │ …
```

- **record 73 µs**：CPU 录 ~40 个 dispatch，设备此时无事可做。拆开看是
  `combine 11 + mix1 18 + copy1 2 + gdn 9 + copy2 0 + combine2 0 + mix2 6 + copy3 0 +
  moe 8` µs —— 两个 mixer 的 `record_mix`（18 + 6 µs）是大头。
- **host 的 shared expert 73 µs**：CPU 算 shared expert 的 3 个投影。
- **fence 唤醒 ~130 µs**：从 `queue_submit` 返回到 `wait_for_fences` 返回，减去设备
  自己的忙时。

**所以设备的忙时就在关键路径上**：每层的墙钟 = 设备忙时 + ~275 µs 的 host 开销，
设备省下的每一 µs 都是墙钟上的一 µs（转置状态那次的对照：设备忙时 886 → 799 µs/层
✓，墙钟 1154 → 1080 µs/层 ✓，几乎 1:1 ✓；拷贝那次：799 → 783 ✓，墙钟 1080 → 1062 ✓）。
一个 token 有 52 次提交（30 个递归层各 1 次 + 11 个稠密层各 2 次），host 那 ~275 µs
就是 **~11 ms/token（占墙钟 20%）** ✓。

#### 排除掉的两个实验（别重做）

- **自旋轮询 fence 慢 56%**（1.65 s → 2.57 s，4 轮顺序平衡）。`wait_for_fences` 是
  阻塞等待，让出核心；`get_fence_status` 自旋把 16 线程要用的 CPU 抢了。**唤醒延迟
  不是空洞的主因**。
- **去掉 host 的 shared expert 反而「慢 26%」——这个实验无效**：没有 shared expert，
  输出是垃圾文本，可能提前 EOS，decode 自然变短。**任何用「输出变短」解释变快的
  实验都不成立**（同理，「host 侧更少工作 = 更快」也不能只看时间）。

#### 三次拷贝的 97 µs：贵的是 barrier，不是拷贝

先量了 **compute dispatch 的拷贝**（新 shader + 描述符池 + 两个 buffer 的绑定）：
拷贝 **97 → 40 µs**，**和「只等 compute stage、且不声明 HOST_READ」的拷贝变体一样
快**，但多花 300 行 → 不做。

根因是两条 barrier 过度同步：
- 拷贝前那条等到了 **HOST stage** → 驱动去刷 host 的脏页（~13 µs）；
- 拷贝后那条声明了 **HOST_READ** → 驱动去失效 host 缓存（~13 µs）。

两条都不需要：host 的写在**提交时就可见**（arena 是 coherent），拷贝出来的区域
**没有 host 从设备读**（下一段是 shader 读）。改完之后：三次拷贝 **97 → 42 µs/层**，
设备忙时 800 → 790 µs/层，decode **51.0 → 50.6 ms/token**（6 轮顺序平衡，+0.69%）。

### 判决实验：设备链下，host 的递归状态快照是纯浪费 —— decode 快 24%

**背景**：`session.step` 在每个 chunk 之前给递归状态做快照，好让一个在 GPU 上失败的
chunk 能在 CPU 上重试：

```rust
let mut working_conv = self.scratch.conv_states.clone();   // 5 MB
let mut working_ssm = self.scratch.ssm_states.clone();     // 80 MB
```

forward 之后又要把同一份 85 MB 扫一遍有限性（`all(|v| v.is_finite())`）。注释里写着
"On the CPU path the snapshot is pure overhead" —— 但**设备链下 forward 根本不推进 host
那份状态**（递归状态在设备的 arena 里，见上面 GDN 那一条），所以这份快照连"能回退"
都不是：它快照的是一份 forward 从没写过的状态。

**测到的**（`RMI_STATE_SNAPSHOT_TRACE=1`，每个 decode 步）：

| | 每次 | 说明 |
| --- | ---: | --- |
| clone | **3.7–39.7 ms** | 85 MB 的复制；尖峰是那 85 MB 分配时的缺页 |
| 有限性扫描 | **11.5 ms** | 85 MB 走 `is_finite` 链，约 7 GB/s |

两个加起来 ~15 ms/token —— **比整条层栈（44 ms）的一半还多**，而且它落在
**forward 之外**（快照在 `step` 里、forward 之前，扫描在之后）→ 这就是为什么阶段计时
报 61 ms 而 decode 是 74.5 ms/token：**差的 13 ms 一直没人看见**。

**做了什么**：设备链下把状态**移出来**而不是复制（`mem::take` + 留同层数的占位向量，
因为 forward 会检查层数 ✓），并且跳过有限性扫描（host 那份不是 forward 产出的状态 ✓，
它的有限性说明不了任何事；logits 的有限性检查还在 ✓）。出错的那条路把状态放回去
✓（CPU 回退要用它 ✓）。

| | 改前 | 改后 |
| --- | ---: | ---: |
| clone | 3.7–39.7 ms | **10–85 µs** |
| 有限性扫描 | 11.5 ms | **0** |

**测到的端到端**（顺序平衡的 A/B，3 轮）：main 2.406 s（75.2 ms/token）→ **1.824 s
（57.0 ms/token）**，**快 24.2%**。

**数值不变**：搬的是状态，不是数字 —— forward 读到的状态与改前逐位相同 ✓，生成结果
逐字相同 ✓（金标准门禁 8/8 ✓，同一 prompt 的答案哈希与 main 的众数答案一致 ✓）。

### 判决实验：词表投影上设备 —— transposed 布局，再快 2.6 ms/token

**背景**：词表投影（2048 → 151936，**311 MB** 的 Q8_0 权重）**在设备链下仍然在 host 上** ——
`VulkanOutput::for_session` 只有在 `RMI_QWEN4_VULKAN_HEAD=1` 时才建设备端的头，而设备链
不带那个开关。于是每 token 的最后一步是 host 的 16 线程 int8 matmul，**6.2 ms**。

**为什么能快**：词表投影是**输出行极多**的投影（151936 行），而这正是 transposed 布局
赢的形状（它把一个 tile 的输出行的块并在一起读，warp 读一条连续的 run）。夹具
`qwen4_dense_layouts_on_the_model_shapes`（新加了词表这个形状）：

| 布局 | 速率 | 与 host 的最大绝对差 |
| --- | ---: | ---: |
| native（现在用的） | 96.1 GB/s | 0.000e0 |
| **transposed** | **227.7 GB/s** | **0.000e0**（保序 ✓） |
| flat | 243.9 GB/s | 1.2e-6（变序 ✗） |

flat 更快 7%，但它**变序** → logits 差 ulp → 末位变 → 路由换专家 ✗。transposed
**保序**（一 lane 一行，归约顺序与 host 相同）→ **logits 逐位相同** ✓ → 金标准文件不用
重写 ✓。

**按形状选布局**：transposed 在输出行少的地方输（HC 的低秩投影 8192→256 是 11.7 GB/s ✗、
注意力的 k/v 2048→512 是 16.7 ✗）。规则是 `n_out >= 4096 && n_in >= 1024`
（`dense_projection_layout`），它与夹具里 8 个形状的测量全部一致 ✓。

**做了什么**：共享路径加**变体函数**（`matmul_rows_in_layout` / `ensure_weight_in_layout`，
既有 `matmul_rows` 的语义一字未动 ✓）；头按形状选布局 ✓；设备链下建设备端的头 ✓
（`VulkanOutput::for_session(policy, weight, chain)`）。

**测到的**：投影 **6.2 ms（host）→ 2.7–3.4 ms（设备）**；端到端 57.0 → **54.4 ms/token**
（再快 2.6 ms）。两条合起来（顺序平衡 A/B，5 轮）：main 2.392 s（74.8 ms/token）→
**1.748 s（54.6 ms/token）**，**快 26.9%**。

### 判决实验：启动那 3.1 s 的权重上传 —— 慢的是驱动的内存提交，不是拷贝

链启动要把 **35.4 GB** 传上设备（专家表 34.2 ✓ + GDN 的权重与状态 ✓ + mixer ✓）。短提示的
端到端里它占 **56%**（e2e 5.30 s 里有 3.1 s ✓）。

把三段分开量（`RMI_UPLOAD_TRACE=1` ✓，每 285 MB 一次）：

| | 总量 | 每 285 MB |
| --- | ---: | ---: |
| `vkAllocateMemory` | **2.1 s** | **17.6 ms**（16 GB/s） |
| 拷贝（已是 16 线程 ✓） | 0.68 s | 5.7 ms（50 GB/s） |
| flush | ~0 | ~0 |

**慢的是分配** —— 驱动在分配时就把那部分内存提交了（清零 ✓）；拷贝只是往里写 ✓（它跑在
50 GB/s ✓ = 纯 memcpy ✓，说明页已经提交过了 ✓）。

不成的几条（夹具 `qwen4_upload_allocation_cost` ✓）：合并成一次大分配 ✗（成本按字节 ✓，
64 MB 5.0 ms、2280 MB 142 ms ✓）；并行分配 ✗（驱动串行化 ✓：16 × 285 MB 并行 333 ms ✓）；
换内存类型 ✗（这台机器**没有** device_local ✓，统一内存 ✓）；PR #403 的 mapped import ✗
（macOS 专用 ✓，而且给的是 ggml 布局 ✓ → 读取会从 244 GB/s 掉到 96 ✓）。

**做成的**：把拷贝放到自己的线程上，与「下一个权重的分配」重叠 —— 分配是驱动调用 ✓，
拷贝是 memcpy ✓，Vulkan 规范不许分配与别的 Vulkan 调用并发 ✓，所以分配、flush、绑定都
留在原线程 ✓，只搬 memcpy ✓。上传 **3.1 s → 2.85 s**（交替顺序各 4 次 ✓），端到端
**5.22 → 5.09 s（-2.45%）** ✓，decode 不变 ✓，数值不变 ✓（夹具 17/17 ✓、门禁 8/8 ✓）。

**剩下的 2.1 s 压不动**：只有「少传」才行，而路由虽然集中（prefill 的 24 行只用每层
256 个专家里的 63.8 个 ✓），但 decode 每步每层要新增 ~1.2 个专家 ✓ → 每 token 要补传
~492 MB ✓ → decode 每 token 多 40 ms ✗✗ —— 亏本买卖 ✓。评估的细节见
[TODO](../../docs/develop/TODO.md)。

### 判决实验：设备链的输出不是逐位可复现的 —— 门禁必须单线程

**测到的**：同一个 prompt，重复跑会给出**不同的答案** —— 但**只在机器忙的时候**：

| 条件 | 次数 | 不同答案数 |
| --- | ---: | ---: |
| 空闲 | 6 | **1** |
| 16 个忙循环压着 | 6 | **3** |
| 空闲（main 的二进制） | 8 | 1 |
| 压着（main 的二进制） | 8 | **4** |

**根因不是设备**：host 的投影把活分给线程池，**部分和的相加顺序跟着调度走** → host 结果
的末位会动 → 设备链读那些末位（稀疏注意力按阈值**选块** ✓，块一变后面全变；MoE 的
top-k 边界也会翻 ✓）。

**证明**：`--threads 1`（host 的归约顺序固定）时，压着机器也稳定（4 次跑 1 个答案 ✓），
而 16 线程压着时 6 次里有 2 次翻了 ✗。

**对门禁的影响**：金标准文件门禁**默认用 1 线程**跑设备路径 ✓（答案可复现），金标准文件
里存的是**一个列表**（每道题可接受的答案不止一个）✓ —— 不可复现的配置用
`--save --repeats N` 把见过的变体一起记下来 ✓，命中任一个即通过 ✓。

> **更正（2026-12-22）：`--threads 1` 也不是「一定可复现」。** 在**空闲**机器上、
> `--threads 1`、64 token greedy，main 的二进制 6 次跑出 **3 种**续写（第 ~28 个
> token 就分岔；同一个二进制的 32 token 跑与它自己的 64 token 跑也不同），本分支的
> 二进制 8 次跑出 1 种。上面那条「1 线程就稳定」的证据是在**压着机器**的条件下测的，
> 空闲时反而会翻 → 还有**第二个**变化源，不是 host 的线程池调度（候选：host 写映射
> arena 与设备读之间的时序、两个 command buffer 的交替、设备 kernel 内部；预录开关
> 两侧结果相同，所以不是预录）。
> **后果**：**逐字对比不能当判据** —— 「64 token 与 main 逐字相同」这种说法不成立；
> 判据要用**逐位的夹具**（共享专家那条）与**金标准门禁**。

#### 还没接的

HC mixer 的两个投影（down 8192→256、up 256→8192）按形状规则留在 block 布局：down 的
flat 慢 15%，up 快 17% 但行太短。HC mixer 仍是设备上最差的一段（15.6 GB/s），它要的
不是布局而是别的东西 —— 256 行输出撑不满设备，共享专家上设备后可以让多个递归层进同
一条 command buffer。

### 判决实验：两个 command buffer 交替 —— 把下一层的录制压进设备的执行窗口

2026-12-22（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。

**背景**：每层的墙钟 = 设备忙时（~880 µs）+ host 的 276 µs ✓（record 73 + host 的
shared expert 73 + fence 唤醒 130 ✓，见上面那条）。那 73 µs 的**录制**是纯 CPU 的活，
而设备在这 73 µs 里无事可做 ✓ —— 把它挪到设备执行当前层的那段时间里，白赚 ✓。

**做法**：context 里加**第二条 command buffer + 自己的 fence + 自己的锁**
（`secondary_*`），两条交替使用 ✓：刚提交的那条还在飞行中，不能再录进去 ✓。链把递归层
拆成 `record_merged`（只录制）与「提交 / 等待」两段 ✓，每层的次序变成：

```
提交本层 → 录制下一层（设备正在跑本层） → 等本层
```

**踩到的坑（最容易再踩的一条）**：**PLE 层**（layer 1 之前）要把待折叠的块在设备上折掉、
并把残差读回 host ✓（`flush_pending`）。提前录制下一层时 `pending_combine` 还是
「上一层」的值 ✓ → **下一次折叠被提前录进了下一层** ✓ → 残差被折了两次 ✓（实测每层
残差和从 55 变 108 ✓）→ 生成结果变了，但**三次跑都一样** ✓（是逻辑错，不是竞态 ✓）。
修法：`flush_pending` 把提前录好的那一层**作废** ✓（`self.pending = None` ✓），
那一层回到自己的位置再录 ✓。

**怎么定位的**（这套顺序值得记下来）：
1. 逐层残差哈希 ✓ → 第一个分叉是**第 1 层** ✓（第 0 层一致 ✓）；
2. 录制的命令流 trace ✓（bind / dispatch / barrier + push constants ✓）→ 预录版在
   第 1 层**多了一次折叠** ✓；
3. `pending_combine` 的每个读写点各打一个标签 ✓ → 看到 `flush_pending` 清掉了它 ✓。

**测到的**：
- 每层墙钟（`RMI_COMPUTE_TRACE=1` ✓，decode 的 30 个递归层 ✓）：**1075 µs → 1028 µs** ✓
  （−47 µs/层 ✓，−4.4% ✓）；
- 每 token 的链层总时间：**32.90 ms → 31.26 ms** ✓（−1.65 ms/token ✓，−5.0% ✓）；
- 端到端（32 token greedy ✓，8 轮顺序平衡 A/B ✓，取中位 ✓）：**50.4 → 49.6 ms/token
  （+1.4%）** ✓；
- 行为门禁 8/8 ✓；64 token 的生成与 main **逐字相同** ✓。

**更正**：TODO 里估的是「省掉 record 的 73 µs/层 ≈ 3.8 ms/token」✓ —— **实测只省了
1.65 ms/token** ✓：录制**没有完全藏住** ✓，每层只藏掉 ~47 µs ✓（剩下的 ~26 µs 是提交
本身的延迟 ✓：设备拿到提交才开始跑 ✓，录制的前 ~26 µs 仍暴露在关键路径上 ✓）。

**开关**：`RMI_QWEN4_VULKAN_PRE=0` 关掉提前录制 ✓（回到「在用到的那一层录」✓），
A/B 与回退都用它 ✓。

### 接着把稠密层的 head/tail 也提前录了

2026-12-22（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。

**背景**：上面那条只覆盖了 30 个递归层 ✓ —— 11 个稠密层的 head/tail 仍在自己的
位置上录 ✓（实测 head 42 µs ✓、tail 43 µs ✓，设备在这两段里无事可做 ✓）。

**做法**：head 在设备跑上一层时录 ✓，tail 在设备跑 head 时录 ✓。tail 里「host 把
attention 输出写进块区」这一步留在原地 ✓ —— 录制只录命令 ✓，数据在提交执行时才读 ✓。

**第二个坑（比第一个更隐蔽）**：**PLE 层**（layer 1 之前）要把待折叠的块在设备上折掉、
再把残差读回 host ✓。**跨过它提前录制的层，会把那次折叠提前消费掉** ✓ —— PLE 层
再去找 pending 时已经没有了 ✓，于是 PLE 层读到的残差少了一次折叠 ✓。

- 症状：`RMI_QWEN4_VULKAN_CHAIN_MERGE=0`（递归层不合并）时，生成在**第 1 层**就与
  基线不同 ✓；而合并模式（默认）看起来是对的 —— 因为合并模式下预录层录完后把 pending
  设成了下一层 ✓，flush 仍然有东西可折 ✓（折的是同一个块 ✓，所以结果碰巧一样 ✓）。
- 定位：`pending_combine` 的每个读写点各打一个标签 ✓ → 看到 flush 时 pending 已经是
  `None` ✓。
- 修法：**链要知道 PLE 层的索引** ✓（`q4.ple_layer` ✓，`src/vulkan/qwen4_chain.rs`
  在 init 时读它 ✓），**不跨它预录** ✓（`next_layer` ✓）。

**测到的**（顺序平衡 A/B ✓）：
- 递归层 1076 → 1016 µs ✓；稠密 head 458 → 422 µs ✓；稠密 tail 586 → 544 µs ✓；
- 端到端 50.8 → 48.5 ms/token ✓（+4.5% ✓），对 main 50.5 → 48.3 ms/token ✓（+4.3% ✓）。

**行为**：门禁 8/8 ✓；64 token 生成与 main 逐字相同 ✓（合并开与关两种模式都验过 ✓）。

### 设备侧的时间都在哪（2026-12-22 的 GPU 时间戳）

把一次 decode 的每个 mark 的间隔按名字汇总（4 个 token，`RMI_GPU_TIMESTAMPS=1` ✓），
设备自己的时间的分布是：

| 段 | 占设备时间 | 每次 | 说明 |
| --- | ---: | ---: | --- |
| `hc.lowrank` | **32.5%** | 38.9 µs | mixer's 8192→256 低秩投影 |
| `moe.gate_up` | 15.3% | 120.8 µs | 8 个专家的 gate/up，**约 208 GB/s ✓（DRAM 上限）** |
| `gdn.scan` | 11.5% | 98.2 µs | SSM 扫描 |
| `moe.down` | 7.0% | 59.4 µs | 8 个专家的 down，**约 212 GB/s ✓（上限）** |
| `gdn.qkv` | 6.8% | 94.0 µs | |
| `hc.gate` | 3.3% | 30.5 µs | mixer's 256→8192 |
| `moe.router` | 3.0% | 57.3 µs | |
| `hc.norms` | 2.7% | 24.6 µs | 4 个 RMS norm（并行 ✓），**纯 dispatch 延迟** |

**=> 除了 mixer's 低秩投影，设备的活基本都在 DRAM 的上限附近 ✓；低秩投影是唯一
一块「设备闲着」的地方。**

#### 低秩投影为什么慢：4 个 workgroup

k-quant 的 matmul kernel（`shaders/glsl/q5_0_matmul.comp` ✓）是「**一个 lane 负责
一个输出行**」的设计 ✓，所以 64 行一个 workgroup ✓（`max_output_rows.div_ceil(64)`
✓）。8192→256 就是 **4 个 workgroup ✓** —— 一台有上百个 SM 的设备上跑 4 个
workgroup ✓，96% 的设备闲着 ✓，带宽只有 ~40 GB/s ✓（上限 ~250 ✓）。

**为什么不能拆？** 因为归约顺序被数值契约钉死 ✓：kernel 里 `precise float sum`
逐块串行累加 ✓，跟 host 的 `src/ops/kernel/q5_0/scalar.rs` 一个顺序 ✓，**拆成
多段并行就得换顺序，末位就变了 ✓**。

**试过的两条路**：
1. **仓库里的 split-k kernel**（`RMI_QWEN4_VULKAN_HC_SPLIT_K=1` ✓）：低秩投影
   **快 4× ✓**（626 → 159 µs ✓），**但门投影也被一起带上了 split-k，慢 7.5× ✗**
   （42.6 → 321.6 µs ✓，因为它给 8192 个输出行各开一个 workgroup ✓）→ 端到端
   **慢 1.9% ✗**（6 轮顺序平衡 ✓）。
2. **split-k 的数值**：**过不了行为门禁 ✗**（4/8 的答案与金标准不符 ✓ —— 归约顺序
   变了 ✓）。所以 split-k **不能开** ✓。

**=> 结论：低秩投影要提速，必须写一个「归约顺序不变、但并行度更高」的 kernel ✓**
（TODO 里那条「dense GEMM kernel 本身（M 小的时候的 tiling / split-K）」✓ 就是
这件事 ✓）。

#### 2026-12-25：lane-row Q8_0 kernel（已落地）

**更正上一条的分析（Q8_0 的实际路径）**：在实测的 main 上，这个形状（单 token、
256 输出行、无专家选择）的 Q8_0 投影并不走 `q8_matmul_grouped` 的 4 workgroup
路径，而是被 `record_linear_dispatch_inner` 切到 `q8_matmul_cooperative_dp4a`
（2 行/workgroup、DP4A）；`hc.lowrank` mark 实测 36.5 µs/次（含 quantize+inject+
down，约 61 GB/s）—— 仍然远低于 ~250 GB/s 上限，但「4 个 workgroup」这个数字
不适用于这个形状。原来引的 `q5_0_matmul.comp` 是 k-quant 的例子，不是 Q8_0
这里的 kernel。

**做法**：新增 `shaders/glsl/q8_matmul_lane_row.comp`（+ `_dp4a` 变体，设备支持
integer dot product 时原位替换）：1 个输出行 1 个 workgroup，64 lane 并行算每块
的 int 点积，lane 0 按块号顺序做 float 累加（NEON 用 `fma`、scalar 用 `+`，
与 CPU 契约逐位同序）；每块按 9 个连续 word 读（f16 scale + 32 B 体），每 256 块
一个 chunk（共享内存 2 KiB）。选择门槛：单 token、无专家选择、`q8_dot_mode()!=8`、
输出行数 `< 2048`；开关 `RUST_GPU_Q8_LANE_ROW=0`（默认开）。
旧路径保留为回退，语义不变。

**实测（Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）**：
- GPU 时间戳（8 token，同窗口）：`hc.lowrank` mark 2776 → 1816 µs（36.5 → 23.9
  µs/次，-34.6%）；临时拆 mark 得纯 down 18.4 µs/次 ≈ **121 GB/s**；`gdn.beta/alpha`
  418/410 → 347/335 µs。
- 端到端 6 轮顺序平衡 A/B（两侧逐轮轮换）：旧 **45.475** → 新 **43.867 ms/token**
  （**-3.54%**）。
- 验证：新增夹具 `vulkan_q8_lane_row_matches_grouped_bits` 与旧 kernel 逐位相同
  （5 组形状 × rows 1/3 × mode 0/1；scalar 用 `RUST_GPU_DP4A=0` 也过）；qwen4 夹具
  19/19；行为门禁 8/8（SHARED=0 / SHARED=1 SCALE=host / SHARED=1 SCALE=device）；
  lib 套件仍是基线 6 失败。
- 放弃的尝试：权重先 staging 到 shared 再算，结果 `hc.lowrank` 反而回到 2820 µs
  窗口（bank conflict + 额外 barrier），没有采用。

#### 2026-12-28：router 的 F32 投影（已落地）

**更正 2026-12-21 那条对 router 的判断**（两处不对）：
1. router 的权重在 GGUF 里是 **F32**（`ffn_gate_inp.weight` = `[2048, 256]` F32，
   **2.1 MB**，不是 Q8_0 的 0.56 MB），设备上走的是 **F32 的 float kernel**
   （`float_matmul_small.comp`），不是专家 kernel；而它的慢**不是 dispatch 的延迟**
   ——夹具里 20 次背靠背 dispatch，每次仍要 41–48 µs。
2. 「8 扇区放大**在不改变归约顺序的前提下修不掉**」：**前半句是真的**（权重上传时
   转置成 `[n_in][n_out]`，两个列的 8 字节只占 32 字节扇区的四分之一），**后半句
   是错的**。

那一版 kernel 每个 workgroup 只吃 **2 个输出列**、每个 chunk 只有 **32 个元素**，
一行 2048 宽要走 **64 个 chunk**，每个 chunk 两次 barrier 加一次内存往返 →
**57.8 µs/次**（≈ 36 GB/s）。

**做法**：新增 `shaders/glsl/float_matmul_small_wide.comp`：
- 一个 workgroup 吃 **8 个输出列**（= 一个 32 字节扇区，扇区吃满），
  **256 个 invocation**（8 列 × 32 个 k-lane，设备上的并行度和小 kernel 一样）；
- 每个 chunk **256 个元素**，且**下一个 chunk 预取进寄存器** → 一行只等一次内存
  往返；
- **归约顺序一字未改**：一列的 32 个 lane 仍各持一组 k、仍是同一棵归约树、仍是同样
  的 fma 链 → 与旧 kernel **逐位相同**（router 的末位决定选哪些专家，动不得）。

设备不支持 256 invocation 时该 pipeline 走占位 shader、录制器改用小 kernel；开关
`RUST_GPU_F32_SMALL_WIDE=0` 可关（默认开）。

**实测（Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）**：
- 夹具（2048→256，20 次背靠背 dispatch）：**41–48 µs → 18.9 µs**（2.1 MB →
  **110.9 GB/s**）；
- GPU 时间戳（8 token，同窗口 x43）：`moe.router` 2483.6 → **1595.5 µs**
  （**57.8 → 37.1 µs/次，-36%**）；
- 端到端 6 轮顺序平衡 A/B（两侧逐轮轮换）：只带 Q8 lane-row 的二进制 **44.053** →
  加上本条 **43.129 ms/token**（**-2.10%**）；相对 main：合并前（基线 849a9b91）
  **45.129 → 43.078 ms/token**（**-4.54%**），合并 main（0c955658）后两次 6 轮 A/B
  重测 **45.560 → 43.197**（-5.19%）与 **45.548 → 43.334**（-4.86%），合并 main
  （0f73eb1b）后两次 6 轮 A/B 重测 **45.149 → 42.835**（-5.13%）与
  **45.392 → 42.929**（-5.43%）。

**只在顺序归约上启用**（`push[1] == 0`）：小 kernel 的另两条路（宽 sum 把归约拆成
8/16 条 lane、scalar 模式的补偿项）的算术与本 kernel 不同 → 那些主机上仍走小 kernel。

**验证**：夹具 `vulkan_f32_small_wide_matches_small_bits` 逐位相同；qwen4 夹具 19/19；
lib 套件 **2774 passed / 7 failed**（与 main 0f73eb1b 的稳定失败完全相同 —— main 多出的
`recurrent_ssm_gpu_repeat_interleave_preserves_default_head_layout` 单跑通过，是整套
跑时的抖动）；行为门禁 8/8 三个变体（SHARED=0 / SHARED=1 SCALE=host /
SHARED=1 SCALE=device）。

**试过但放弃**：「2 列 + 512 元素 chunk」（58 → 44 µs）、「8 列 + 64 invocation」
（**135 µs** —— 网格只剩 32 个 workgroup，并发不够）。

## 还没做到的

1. **一次提交覆盖多层**。现在的两次提交是 host 的稀疏注意力切出来的：Q/K/V 要回 host 做
   归一化、RoPE、KV cache 与选块后的归约，专家的输出要回 host 加共享专家。
   把这两块搬到设备上（[整层上设备](vulkan-whole-layer.md)的第 3、4 步）之后，连续多层才能
   进同一条 command buffer，设备的读取才能离开「空转」区间。
   **这是下一步，也是唯一能兑现「一次提交覆盖多层」的那一步。**
2. **共享 arena**。现在三个 runtime 各有一块 arena，交接用设备内的 buffer copy。
   共享 arena（像 Qwen3.5 的 `Qwen35ArenaLayout`）更干净，但要改四个 op 的区域分配。
3. **递归状态的回退**，也就是与 MTP 的互斥。两条硬约束：
   (1) 残差在设备上，而 MTP 的草稿要从 host 残差取上一行的 hidden
   （`session/qwen4_mtp.rs` 读 `scratch.qwen4.hc_res`，链式路径下 host 那份是陈旧的）；
   (2) 设备的 `conv_state` / `ssm_state` 随 `record` 就地推进，没有影子也没有回退路径，
   而投机验证失败要能退回去。host 侧有 `scratch.conv_states` / `ssm_states`，但**设备链下
   它们不再被推进**（快照与有限性扫描已省掉，见上面那个判决实验）→ 回退仍然没有影子 ✗。
   另有一条设计约束（不阻塞解锁，但决定实现形态）：专家选择也在设备上，回退时的重放
   必须留在设备上做。
   Qwen3.5 侧零件现成：`commit_shadow_recurrent_state`（`src/vulkan/qwen35.rs:191`）、
   `restore_recurrent_state`（同文件 3048）、`TokenCommitState`（`src/compute/state.rs:3`）、
   recurrent capture（qwen35.rs 的 `capture_qkv/z/beta/alpha`）。
   **前提**：MTP 的验证本质是在设备上重放若干层，所以链式必须支持「从某个状态重放」，
   而这要求状态、投影捕获与回放缓冲在同一块 arena 里 —— 也就是共享 arena。
   解锁顺序与验收见 [TODO-069](../../docs/develop/TODO.md)。
4. **稀疏注意力的块选择**仍在 host，块数每个 token 不同，host 与设备要按同样的规则算。

## 复现入口

```bash
# 设备链（一次提交覆盖一层）
RMI_QWEN4_VULKAN_CHAIN=1 <cli> --model <gguf> --prompt '你好，请介绍一下你自己。' \
  --max-tokens 32 --temp 0 --compute auto --max-context 128 --threads 16

# 共享专家上设备（默认关），scale 的位置是另一个开关（默认 host）
RMI_QWEN4_VULKAN_CHAIN=1 RMI_QWEN4_VULKAN_SHARED=1 \
  RMI_QWEN4_VULKAN_SHARED_SCALE=host|device <cli> --model <gguf> \
  --prompt '你好，请介绍一下你自己。' --max-tokens 32 --temp 0 --compute auto \
  --max-context 128 --threads 16

# 提交数与每次提交的分解
RUST_GPU_SUBMIT_TRACE=1 <cli> --model <gguf> --max-tokens 2 --compute auto

# host 侧的分账（注意力 / MoE / HC / 词表投影）
RMI_QWEN4_STAGE_TRACE=1 <cli> --model <gguf> --prompt '你好' --max-tokens 32 --compute cpu

# 关闭 lane-row Q8_0 kernel（默认开；用于 A/B 回退）
RUST_GPU_Q8_LANE_ROW=0 <cli> --model <gguf> --compute auto ...

# 关闭宽 chunk 的 F32 投影（默认开；用于 A/B 回退）
RUST_GPU_F32_SMALL_WIDE=0 <cli> --model <gguf> --compute auto ...

# 逐层 mixed 行对拍（CPU vs 设备链）
RMI_PARITY_TRACE=$OUT/cpu.jsonl RMI_PARITY_FILTER=qwen4.hc_mixed \
  <cli> --model <gguf> --prompt '你好' --max-tokens 1 --compute cpu
RMI_QWEN4_VULKAN_CHAIN=1 RMI_PARITY_TRACE=$OUT/chain.jsonl RMI_PARITY_FILTER=qwen4.hc_mixed \
  <cli> --model <gguf> --prompt '你好' --max-tokens 1 --compute auto
```

trace 文件是追加写的，多轮对照前先删掉输出目录。
