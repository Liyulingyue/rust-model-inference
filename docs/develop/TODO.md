# TODO — RustModelInference Roadmap

This document is the repository's roadmap. The top carries the at-a-glance
priority checklist; the bottom carries the detailed investigation notes
(`### TODO-NNN` entries, one per open thread).

> **本文档只保留未完成的条目。** 已完成的条目已移除：
> - 做完了的**工作**：细节见 git history；
> - 做完了的**结论与教训**（踩过的坑、定下来的口径、验证过的配方）：见
>   [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md)；
> - 做完了的**契约**（某个模型/某个子系统的张量名、形状、参考 pin、复现命令）：见
>   各自的 oracle README 或 `docs/usage/`。
>
> 找不到某条历史记录时，先查上面这三处。
>
> **正文里出现的 `TODO-NNN` 编号可能是已经移出本文档的历史编号** —— 条目做完就删，
> 编号不会回收 ⇒ 看到本文档里没有的编号，按上面那三处找（`COMPLETED_NOTES.md`
> 的小节标题常常就写着那个编号，例如「TODO-004 结案」）。

CPU SIMD capability assumed throughout: see [SIMD extension inventory](#simd-extension-inventory)
at the bottom of this file (current x86-64 host: AVX-512 with
AVX2 + FMA + F16C + AVX-VNNI + AVX-512F/BW/VNNI; Core Ultra 5 125H / Meteor Lake has
AVX2 + FMA + F16C + AVX-VNNI without AVX-512; NEON on aarch64). F32/BF16/F16 zmm matmul
and the Q8_0 zmm VNNI kernel are runtime-gated and measured on the AVX-512 host — see
COMPLETED_NOTES §4.41 and §4.82.

---

## High Priority

- [x] **专家暂存窗口的稀疏布局，让「只拷选中的专家」省不下空间** ——
      **已修**（2027-01-01）：窗口改成**紧凑 slot**——只放选中的专家，slot 数 =
      `selected`（一行选中的专家数），forward 按行分块 staging，所有 MoE 层共用一块
      窗口；选择区原地改写成 slot，专家 kernel 照旧按 `chosen * rows` 寻址。权重
      绑定校验也按窗口 slot 容量走（`expert_slots`）。窗口是显式 opt-in，默认关闭
      （`RMI_MINICPM5_EXPERT_WINDOW=1`），不做设备/内存阈值自动启用。共享内存机器真实模型
      复测通过。详见 TODO-111。
- [ ] **Qwen4 的设备路径只搬了一部分，而只搬一部分在统一内存上是亏的** —
      2026-12-11 实测（aarch64 20 核，Nvidia 机器的统一内存，91.3 GB 单一 heap）：
      设备路由专家让 MoE 段 30.1 → **22.9 ms/token**（−24%），但设备每 token 读
      1.09 GB 专家权重**把 host 的权重挤出缓存**，host 的注意力慢 4.9 ms、
      hyper-connection 慢 4.1 ms → 端到端持平或更慢。设备注意力档 70.4 ms/token
      对 CPU 档 71.5 ms/token（min 值）。
      **推论：要么整层上设备，要么不搬。** 整层的方案与步骤见
      [整层上设备](../../tools/oracle/qwen4/vulkan-whole-layer.md)：一次提交覆盖多层，
      中间结果留在设备上（专家权重 1.09 GB/token 一次读完是 3 ms，现在是 22 ms；
      一次提交读 855 MB 能跑 365 GB/s，每层 26.7 MB 只有 49 GB/s）。
      **前提是先共享 arena**：HC、路由专家、recurrent 层、注意力投影现在各有自己的
      runtime 与 arena，中间结果无法从一个传给下一个，这是当前最大的一块。
      另有一处数值前提：Qwen4 的 QSA 稀疏注意力的数学（归一化、RoPE、KV cache、
      块选择、cache 上的归约）还在 host，块数每个 token 不同，host 与设备要按同样的
      规则算。
      **2026-12-11 更新（设备链已落地）**：`RMI_QWEN4_VULKAN_CHAIN=1` 把 HC mixer、
      稠密注意力投影、GDN 递归层与路由专家放进同一条 command buffer，**一层两次提交**
      （既有分段路径是 4.2 次/层），GDN 的状态留在设备上，host 的注意力段从 24.9 ms
      降到 3.5 ms。但**端到端仍比 CPU 慢 15%**（decode 3.13 s vs 2.72 s，32 token）：
      设备做同样的活更慢（HC 的单行 GEMV 只有 10.9 GB/s，host 的浮点 matmul 是
      27.2 GB/s）、每层两次提交仍有 ~16 ms/token 的固定开销、设备的读取还在「空转」
      区间。**没有共享 arena**——三个 runtime 各有一块 arena，交接用设备内的 buffer
      copy（`TokenCommands::copy_region`），这是更小的等价做法，不是方案里说的共享
      arena。**共享 arena 现在是两个方向共同的前提**：一次提交覆盖多层要它（中间结果
      留在同一块 arena 里），解锁 MTP 也要它（递归状态、投影捕获与回放缓冲要在同一块
      arena 里才能回退，见 GDN 那一条）。数字与复现见
      [设备链](../../tools/oracle/qwen4/vulkan-chain.md)。
      **更正（2026-12-25）：设备链现在比 CPU 路径快 1.72×**（**46.79 vs 80.65
      ms/token**，6 轮轮换中位，32 token，16 线程，Nvidia 机器）。那天记的「仍比 CPU
      慢 15%」是**三件事叠在一起**的结果，现在三件都处理了：
      ① **共享专家的 scale 上设备** ⇒ host 每层都不碰（它本来就占每 token 17.5 ms）；
      ② **连续 3 个递归层一次提交** ⇒ merged 提交 30 → 11/token（一次提交约值
      195 µs）；③ **host 的线程池在设备路径上 park** ⇒ 稀疏注意力每层白付唤醒代价
      （attention 段 6.97 → 3.29 ms/token，见共享专家那一条的更正）。
      **⇒ 「设备比 host 慢」这个前提整个反过来了**：在这台机器上，设备链是这个模型
      最快的路径。**下一步的杠杆是每层的 dispatch 数**（每层 ~33 个 dispatch、~1.2 ms，
      而 GPU 时间戳上每个 mark 之间只有几微秒的活 ⇒ 成本在延迟与 barrier 上，
      见下面「一次提交覆盖多层」那条）。
- [ ] **共享专家上设备：scale 留在 host 后与 host 逐位相同，端到端 +0.6%~0.9%（默认还关着）** —
      2026-12-15（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。
      **为什么做**：共享专家在 host 上每层 438 µs（每 token 17.5 ms）——它把
      3.3 MB 的 Q8_0 权重每个 token 重新反量化一遍。搬上设备后 MoE 的输出就不出
      设备，连续的递归层才能进同一条 command buffer（「一次提交覆盖多层」的前提）。
      **做了什么**：MoE 运行时多带共享专家的四份权重（gate/up/down 的 Q8_0 与
      `gate_inp_shexp` 的 F32），新 shader `sigmoid_scale_add.comp`
      （`out += sigmoid(gate) * addition`），开关 `RMI_QWEN4_VULKAN_SHARED=1`；
      夹具 `qwen4_shared_expert_matches_the_host` 证明设备端与 host 的公式一致
      （≤1e-3）。
      **测到的**：设备的共享专家只多 **100 µs/层**（host 的 438 → 设备的 100），
      **算子本身划算**；但 decode **慢 20%**（32 token greedy 3.14–3.24 s vs
      2.61–2.64 s，五次测量都稳）。
      **根因不是共享专家，是末位数字**：设备端的归约顺序与 host 不同（gate 的 F32
      点积差 1e-7、三个投影的 int8 树差 ~1e-4），共享项差一点 → **MoE 的路由换了
      专家**（设备从 35 GB 的表里散读选中的 8 个，换一组就是换一种散读）→ moe 段
      +18 ms/token；**稀疏注意力的选块也变了** → attention 段 +4 ms/token。host
      那份共享专家算出的数与 CPU 更接近，反而落在「快」的分支上。
      **结论**：设备链的速度**对模型的末位数字敏感**（同一个末位差，在 dense 投影
      上让 decode 快 6.6%，在共享专家上让它慢 20%）→ 这条路径**默认关**，实现
      留在树里（它是「一次提交覆盖多层」的前提）。
      **更正（2026-12-22）：末位差的根因不是归约树，是 sigmoid 里的 exp。**
      glibc aarch64 的 `expf` 比正确舍入**低 1 ULP**（设备用的是正确舍入的
      `exp_accurate`），约 **0.2%** 的参数会差 1 ULP；而 scale 乘的是**整行** →
      1 ULP 进残差 → 稀疏注意力按阈值**选块** → 块一变后面全变 → 门禁 7/8（差的
      那一题是「阿里巴巴集团通义实验室」对「阿里巴巴通义实验室」）。
      **改法**：设备只算两个投影（gate/up 的乘积再过 down = **term**），**scale 留在
      host**——host 本来就要算那一行激活，scale 只是它的 sigmoid，用 libm 的 `expf`。
      设备端的 Q8_0 投影与 host 的 Q8_0 kernel **逐位相同**（NEON 的「每块一个精确
      int32 点积再 fma」= 设备的 mode-1 路径）→ 末位回到 host 的数。
      **测到的**：host 侧 54 → **10 µs/层**（只剩 gate 点积 + sigmoid + 相加）；设备
      侧 **46.5 µs/层**（gate_up 26.0 + silu 4.1 + down 16.4）；端到端 **+0.4% ~ +0.9%**
      （三次 12 轮顺序平衡 A B B A：48.4 → 48.0、48.3 → 48.0、48.2 → 48.0 ms/token），
      对 main（PR #421）**+3.4% ~ +4.9%**（50.1 → 48.4 与 50.6 → 48.1 ms/token）。
      **判据**：夹具 `qwen4_shared_expert_matches_the_host` 改成比**位模式**
      （`to_bits`）：设备端的 term 与 host 的 term **0 个元素不同**，乘上 scale 加到
      routed 输出上逐位相同；金标准门禁 **8/8**（改前 7/8）。
      **试过并否掉的**：transposed Q8_0 布局（down 16.4 → 30.7 µs，慢 1.9×）与 flat
      布局（dense 投影上快 2.7×，但归约顺序不同 → 末位不同）。
      **还差在哪**：设备的两个投影是**并行度**受限，不是带宽受限——gate_up 2.1 MB /
      26.0 µs = 81 GB/s（16 个 warp），down 1.05 MB / 16.4 µs = 64 GB/s（64 个 warp），
      而 DRAM 上限约 250 GB/s、路由专家的 down 能跑到 ~215 GB/s。**一个 lane 一行**，
      所以并行度 = 输出行数 / 32，每个 warp 串行走完一行的 block，每一步都在等 DRAM
      → 时间 = 步数 × 延迟。**再拆 workgroup 没有用**（warp 数由行数定死）。
      要真快只能像 flat / tiled kernel 那样把**归约轴拆给 lane**（再按树相加）——
      但那**改归约顺序** → 末位不同 → 回到那个坑。
      **试过了，不划算（2026-12-22）**：让共享专家的 gate_up 与路由专家的 gate_up 并发
      （两者之间不设 barrier，之后再补一个）—— 端到端 **慢 4.6% ~ 7.8%**（10 轮顺序
      平衡：48.4 → 51.3 ms/token 与 47.9 → 51.6 ms/token）。**连「共享专家不开、只把
      路由专家 gate_up 的 barrier 挪到同一处」的对照也是慢 4.6%**：录出来的命令流
      应当完全一样却更慢，**没解释清楚**；能说的结论是**路由专家 gate_up 之后的那个
      barrier 在这个驱动上是承重的**，动它之前要先有设备级的测量。
      （设备确实会让没有依赖的 dispatch **部分重叠**：把共享专家的 gate_up 再录一遍、
      deferred、中间无 barrier，两次的 wall 是 26.0 + 16.4 µs 而不是 26.0 × 2，合起来
      99 GB/s 比单个的 81 GB/s 高。重叠本身可行，但把它接到链上就亏。）
      **更正与补充（2026-12-24）：「保持设备接线」与「scale 在哪边」是两件事。**
      上一条把「scale 留在 host」写成了唯一的做法，其实那是**接线之后的一个选择**：
      设备仍然算共享专家的两个投影（接线不变），只是 scale 由谁算可以是变体。新增
      开关 `RMI_QWEN4_VULKAN_SHARED_SCALE=host|device`（**默认 host**）：`device` 时
      设备连 gate 的 F32 点积、sigmoid 与 `out += scale * term` 一起做，host 一行
      都不碰。
      **设备端可以做到逐位相同，但要两件事**：① gate 的点积必须按 host 的**左到右**
      顺序（host 的 NEON 是「每 4 个乘积分开乘、分开加」，见
      `src/ops/kernel/f32/neon.rs`）→ 新 shader `f32_dot_scale.comp`：**乘积并行算、
      lane 0 顺序相加**（顺序不能拆，但乘积可以并行）；② **设备的 f32 除法不是正确
      舍入**（实测约 **1/8** 的参数差 1 ULP）→ 商要在 **f64** 里取、再舍入一次到 f32
      （单次舍入 vs 双重舍入的差别约 1/5 亿，可忽略）。exp 用仓库已有的
      `glibc_expf.glsl`（glibc `expf` 的逐位转写，需 `shaderFloat64`；本机支持，
      不支持的设备自动留在 host）。**没有 `shaderFloat64` 的设备走 host 那条**。
      **判据**：新夹具 `qwen4_shared_gate_and_scale_match_the_host`（4096 行）——
      gate 与 scale 都与 host **0 个元素不同**；金标准门禁 **8/8**（device 变体在
      修掉除法之前是 5/8，capital/code/science 三题不同）。
      **测到的**：device 变体端到端 **61.8 ms/token**，host 变体 **47.9** → **慢
      29%**（8 轮逐轮轮换取中位：48.16 / 47.89 / 61.84）。**慢的原因不是 kernel**：
      GPU 时间戳上 dot 24 µs + scale_add 4 µs，而**链上多出的 dispatch 让 host 早到
      早等**——fence 等待 +240 µs/提交（1538.8 → 1938.1 ms / 1666 次提交），stage
      trace 上 attention 段 3.5 → 10 ms/token。对照实验：给 host 变体**加一个无害的
      额外 dispatch**只多 0.6 ms/token（48.3 vs 47.9），所以不是 dispatch 的数量，
      是**host 不再读回 term 之后，链的时序变了**。
      **结论**：**scale 留在 host**（默认）；`device` 变体留着——它是「设备端能逐位
      复现 host 的 sigmoid」这件事的证据，也是以后链的时序改了之后可以重测的开关。
      **更正（同日晚些时候）：那 29% 的原因没有闭合，不是 GPU 侧慢。** 逐条排除：
      ① GPU 时间戳说 merged 层只 +1.9%、dense tail 反而 −10%；② host 变体里加
      **同样**的两个 dispatch 只多 1 ms/token ⇒ 不是 dispatch 的数量或位置；
      ③ 两变体的逐层状态（140 条 `qwen4.hc_mixed`）**逐位相同** ⇒ 不是落在「重」的
      轨迹上。⇒ 按提交类型分账，**慢的是 merged 提交（+239 µs/层）**，剩下的嫌疑是
      device 变体的 host 路径（它做的活更少却更慢），**因果链没闭合**。
      **判据上的教训**：**墙钟不是这条路径的判据** —— 状态逐位相同、工作量相同，
      墙钟仍差 30%。要判变体值不值，先让两边落在同一条轨迹上（本例做到了），
      再解释剩下的差。
      **更正（2026-12-25）：那 29% 的原因闭合了 —— 是 host 的线程池在 park。**
      device 变体让 host 在层与层之间**无事可做**（不读回 term、不算 gate/scale/不加、
      也不写 block），一段几十毫秒；而 `ComputePool` 的 worker 空闲 `PARK_AFTER = 2 ms`
      就 park，唤醒要几十微秒 ⇒ **唯一需要它们的 host 活（稀疏注意力）每次都付唤醒
      代价**。按线程数拆开就是证据：16 线程时 host 变体的 attention 2.49 ms、device
      变体 **7.04 ms**（≈ 单线程的 5.93 ms ⇒ **16 个线程一点用都没有**）。
      **修法两条**：① `ComputePool::set_keep_warm` —— device 链在跑时让 worker 别
      park（默认关，别的路径不变）；② **一次提交覆盖多层** —— 3 递归 + 1 稠密的布局里，
      三个递归层之间 host 没有任何活，device 变体里 host 一层都不碰 ⇒ 一段递归层共用
      一个 command buffer（merged 提交 30 → 11/token，一次提交约值 195 µs）。
      **更正上一条的结论**：**`scale 留 host` 不再成立** —— 8 轮中位 47.49（host 的
      scale）/ 49.12（device，每层一次提交）/ **46.88 ms（device，分段）**，device
      变体成了最快的一条。默认仍留 host：**1.3% 在噪声量级**，而 device 变体是
      「一次提交覆盖多层」这条路的前提。
      **~~顺带记下时钟~~（这条作废，2026-12-25 当日再更正）**：曾写「decode 期间 SM
      时钟停在 208 MHz、设备一半时间闲着」——**采样来自一个失败的运行**
      （`--max-context` 太小 ⇒ 量到的是加载阶段），而且 `dmon` 的最后一列是 **pclk**
      不是 SM 时钟。重新测：**decode 期间 utilization 82%**（设备不闲），`clocks.sm`
      的读数在这台机器上不可信。⇒ **「占空比/时钟」这条线索没有证据，撤回**；
      下面的「少提交」那一条仍然成立（它是按提交数量的实测）。

      **还开着**：① **x86 上核对 host 的 AVX2 Q8_0 kernel 的尾部行归约**（不足 4 行
      一组的走单个累加器，与设备的 mode-8 不同；本模型的 512/2048 行都能被 4 整除，
      尾部不出现，但没有在 x86 上验过）→ 核对后把 `RMI_QWEN4_VULKAN_SHARED` 默认
      打开；② 上面那条并发。
      **验收**：`RMI_QWEN4_VULKAN_SHARED=1` 的 decode 不慢于默认路径 —— **已达**
      （+0.4% ~ +0.9%）；默认打开还差 x86 的核对。
      **关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md#判决实验2026-12-22共享专家上设备--scale-留在-host路径从慢-20-变成快-0409)。

- [ ] **一次提交覆盖多层：设备的带宽在提交之间掉 14 倍，这是现在最大的杠杆** —
      2026-12-15（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。
      **量到的**（夹具 `qwen4_moe_scattered_read_bandwidth`，同一个 855 MB 的专家表）：

      | 访问方式 | 带宽 |
      | --- | ---: |
      | 一次提交读完 32 轮 | **332 GB/s** |
      | 每轮一次提交、轮间无空隙 | 165 GB/s |
      | 每轮一次提交、轮间空 1 ms | **23 GB/s** |

      专家在表里的**分散程度只值 5%**（相邻 351 GB/s vs 散开 332 GB/s）——真正贵的是
      **提交之间的空隙**：设备闲下来，带宽掉 14 倍。
      **更正（2026-12-16）**：当时据此推断"实战的 MoE 段 1.03 GB/51 ms = 20 GB/s，
      正落在'空隙'档"——**这是错的**。实测的提交空隙只有 **~85 µs**（递归层到下一个
      递归层：读回 + host 的共享专家 + 提交开销），不是 500 µs；MoE 的散读其实跑在
      **~56–68 GB/s**（每层 25.2 MB / 370–450 µs）。所以"让设备别闲"这一条只值
      **~7%**，不是 40%。
      **真正的瓶颈是延迟与占用，不是带宽**（见 [设备链](../../tools/oracle/qwen4/vulkan-chain.md)
      的「设备端每层的时间去哪了」那一节）：每层 1600 µs 里，HC mixer
      与 GDN 占了 ~75%，而它们在 1 行（decode）时只有 7–12 GB/s，64 行时却有
      90–103 GB/s。
      **仍要做的**（按收益排序已变）：
      (1) 缩短设备端的**依赖链**：每个 dispatch 之间的 barrier 让本可并行的 dispatch
      排队（已按此改掉 mixer 的四个流归一化，测得见同上一节）；
      (2) 递归层的块输出**留在设备上**（链里已有 `pending_combine`，但 host 每层还是
      要把它读回来再写回去），连续 2~3 个递归层录进**同一条 command buffer**
      （Qwen4-35B-A3B 的 30 个 GDN 层是每 4 层一个稠密层，也就是 3 个连续的递归层一组）；
      (3) 共享专家上设备（已实现，`RMI_QWEN4_VULKAN_SHARED=1`，但因末位数字的连锁
      反应默认关，见上上条）。
      **验收**：decode 的每 token 墙钟从 79 ms 继续往下走。
      **风险**：末位数字会变（设备链的速度对它敏感），所以必须重新量端到端、重新过
      行为门禁。**关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md)、上两条。
      **已做（2026-12-25）：上面第 (2) 条「连续 2~3 个递归层录进同一条 command
      buffer」实现了** —— 3 递归 + 1 稠密的布局里，三个递归层之间 host 没有任何活，
      而 device 的 scale 变体里 host 一层都不碰 ⇒ 一段递归层共用一个 command buffer
      （`src/vulkan/qwen4_chain.rs` 的 `record_segment`，开关
      `RMI_QWEN4_VULKAN_CHAIN_SEGMENT=0` 可退回每层一次提交）。
      **测到的**：merged 提交 **30 → 11/token**；每 token **63.23 → 59.49 ms**
      （8 轮轮换中位）⇒ **一次提交约值 195 µs**。门禁 8/8（三变体）、逐层状态
      140 条逐位相同 ✓。
      **同日再进一步**：**稠密层的 tail 顺带装上它后面那段递归层**（两者之间没有 host
      的活）⇒ 提交 **34 → 25/token**（merged 11 → 2，9 段跟着前一个稠密层的 tail 走），
      每 token **46.88 → 45.44 ms**（host 的 scale 47.37）⇒ device 变体比 host 的
      scale 快 **4.1%**。再一条小的：**GDN 的 qkv/gate 去掉各自的收尾 barrier**
      （写不相交的区域，alpha 之后那条显式 barrier 已覆盖四条）⇒ **45.50 → 45.28 ms**
      （0.5%）。**现在设备链 45.28 ms/token，CPU 路径 80.65 ⇒ 1.78×**。
      **还开着**：**每层 ~33 个 dispatch、每层 ~1.2 ms，而 GPU 时间戳上每个 mark 之间
      只有几微秒的活** ⇒ 成本在 **dispatch 的延迟与 barrier** 上，不在算术上。
      **⇒ 下一步是「少 dispatch / 少 barrier」，不是「少算」。**
      （~~把时钟升上去~~ **这条作废**：曾按 `nvidia-smi` 读到 decode 期间 SM 停在
      208 MHz 而推断「设备一半时间闲着、驱动把它压在最低档」——**那次采样来自一个
      失败的运行**（`--max-context` 太小，量到的是模型加载阶段），而且 `dmon` 的最后
      一列是 **pclk** 不是 SM 时钟。**重新测**：`--max-context 4096`、256 token、
      每 0.2 s 采样 ⇒ **decode 期间 utilization 82%**（设备不闲），而 `clocks.sm` 在
      这台机器上读数不可信（加载期与 decode 期都读 208，prefill 的密集段读到 2288）。
      ⇒ **「占空比/时钟」这条线索没有证据，撤回**；下面的「MTP/批处理让行数变多」
      也就失去了它的主要理由，**保留为待评估项**（多行确实能填满 kernel：仓库里早
      有「1 行 7–12 GB/s vs 64 行 90–103 GB/s」的夹具数字）。
      **验收**：decode 的每 token 墙钟继续下降（现在是 46.79 ms，CPU 路径 80.65）。

- [ ] **GDN 的两个小投影（beta/alpha，各 32 个输出）每层 ~0.2–0.5 ms：它们花的是 dispatch 的钱，不是字节的钱** —
      2026-12-16（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。
      **背景**：GDN 的四个投影读的是**同一个块输入**（n_in 都是 2048），但 beta 与
      alpha 各只有 32 个输出 → 网格只有 **1 个 workgroup** → 成本是 dispatch 的成本。
      **测到的**（夹具 `the_recurrent_layer_runs_at_the_model_shapes` 的分相）：
      GDN 整体 ~0.9–1.0 ms/层；qkv（2048→8192，18.4 MB）~150–310 µs（带宽够用）；
      beta（2048→32，**72 KB**）~185–480 µs —— 看起来两个小投影吃掉了大头。
      **更正（2026-12-16，同日）**：**上面的分相数字是隔离测的，放大了** —— 设备在
      两段之间是闲的，每一段都多付一次提交，而实战的设备一直有活干、时钟也高。
      实测证明：把 beta 与 alpha **合成一个 grouped dispatch**（一次 dispatch 而不是
      两次，归约顺序会变 → 末位会变），端到端只快 **0.5%**（2.460 → 2.447 s，
      夹具 16/16 通过、生成结果仍正确）—— 远不是分相数字暗示的 15–37%。
      **所以**：**只有端到端可比**；分相夹具只用来指出「哪一段值得看」，不用来估收益。
      **再更正一次（2026-12-17，实战路径直接量）**：beta 与 alpha 在**实战**里几乎免费 ——
      临时跳过这两个投影（诊断用 ✓，已撤 ✓）量每个递归层的设备时间：正常 1194/1219/1210 µs
      ✓，跳过 1214/1174/1168 µs ✓ → **差 ~36 µs/层**（30 层 → **~1.1 ms/token** ✓，
      2%）✓。**隔离夹具的 185–480 µs 几乎全是「每次单独 dispatch 要付一次提交」的
      开销** ✓ —— 实战里这些 dispatch 搭在同一次提交里 ✓ → 所以**不必**给它们写拆
      workgroup 的 kernel ✓（最多值 2% ✓，不值得一个新 shader ✓）。
      **待做**：
      (1) ~~给「输出很少、输入很宽」的投影一个跨 workgroup 拆归约的 kernel~~ ——
      **取消** ✓（见上面的更正 ✓）：实战里收益 ~1.1 ms/token ✓，不值得 ✓。
      (2) **顺带查清**：把 beta/alpha 改成复用 qkv 的量化结果（共享路径的
      `PreQuantized` 模式）时，夹具（rows=2）输出 NaN，而 decode（rows=1）与
      prefill（rows=24）正常 → 共享路径的 `PreQuantized` 分支在多行下**可疑**
      （行偏移或量化区的步长），定位并修掉。
      **验收**：decode 每 token 进 70 ms 档。
      **更正（2026-12-28 的重新剖面 ✓）**：这两段**已经跟着 lane-row 的 kernel 变快了**
      ✓ —— 它们的输出行数（Q8_0 的 `[2048, 64]` ✓ → 64 行 ✓）< 2048 ✓ → 走的正是
      那个 kernel ✓：**12.6 → 8.7 µs/次 ✓（beta ✓）与 12.6 → 8.4 µs/次 ✓（alpha ✓）**
      （**−31.5% / −33.3%** ✓，各 30 次/token ✓ ≈ **245 µs/token** ✓）—— 同一台机器、
      同一个二进制、两次重复 ✓（两次的差 < 1% ✓）。所以这条的「值得写拆 workgroup 的
      kernel」**不用做** ✓（那正是 lane-row 干的事 ✓）；剩下的 (2)（`PreQuantized` 在
      多行下出 NaN ✓）仍然有效 ✓。
      **关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md)。

- [ ] **设备每 token 有 ~22 ms 在空转（占 40%）：这比任何单个 kernel 都大** —
      2026-12-21（设备链，Nvidia 机器，16 线程，Qwen4-35B-A3B Q8_0）。
      **背景**：每 token 的墙钟 ~55 ms ✓，而**设备自己**（GPU 时间戳 ✓）只忙 ~33 ms ✓
      （30 个递归层 × 880 µs ✓ + 11 个稠密层 × 610 µs ✓）→ **~22 ms 在空转 ✓**
      （2026-12-22：提前录制把其中 2.5 ms 藏掉了 ✓ —— 递归层与稠密层的 head/tail
      都提前录了 ✓，还剩 ~19 ms ✓）。
      host 侧的时间线（提交时刻 + fence 返回时刻 ✓，与 GPU 时间戳对齐 ✓）给出每个
      递归层 **276 µs** 的空转 ✓：
      - **record 73 µs** —— CPU 录 ~40 个 dispatch ✓，设备此时无事可做 ✓；
      - **host 的 shared expert 73 µs** —— CPU 算 shared expert 的 3 个投影 ✓；
      - **fence 唤醒 ~130 µs** —— 从提交返回到 fence 返回 ✓。
      **为什么重要**：它**比最大的单个 kernel 还大** ✓（scan 94 µs ✓、qkv 88 µs ✓、
      router 55 µs ✓ 都是它的零头 ✓），而且**不会随设备变快而变小** ✓ —— 再抠 kernel
      只能拿到它的零头 ✓。
      **待做**（都需要评估，按可行性排序 ✓）：
      (1) **host 的 shared expert 上设备** —— 但要与 host **逐位相同** ✓，否则 MoE 的
      路由会换 ✓、稀疏注意力的选块会换 ✓（门禁 5/8 不过 ✓）→ 见上面「共享专家上设备」
      那两条 ✓。
      **更正（2026-12-22）**：当时以为「逐位相同」做不到 ✓，其实**差在哪已经找到了**
      ✓ —— host 的 shared expert 的三个投影里，**gate_up 与 down 用的是 Q5_0 权重
      ✓**，设备上的 Q5_0 kernel 与 host 的 `scalar.rs` **本来就是同一个归约顺序 ✓**
      ✓（`shaders/glsl/q5_0_matmul.comp` ✓）；**差的是 gate ✓**：host 用 CPU 的
      F32 点积（`gate_inp_shexp` 是 F32 ✓），设备用 transposed 的 F32 kernel ✓，
      归约顺序不同 ✓，再叠上 sigmoid 的 expf ✓（libm vs shader ✓）→ 末位差 ✓ →
      路由换 ✓（实测文本在**第 20 个 token** 才分叉 ✓）。
      **=> 可行的路径**：**gate 与 sigmoid 留在 host 上算 ✓**（host 本来就有那一行
      激活 ✓，算一个 2048 的点积 ~2 µs ✓），把算出来的 scale 写回 arena ✓（4 字节
      ✓），设备只算 gate_up/down ✓（Q5_0 kernel ✓ 顺序与 host 一致 ✓）→ 数值逐位
      相同 ✓ → 残差不用回 host ✓ → **「一次提交覆盖多层」的前提就具备了 ✓**；
      (1b) **host 的 sparse attention 上设备**（TODO 里另一条 ✓）—— 3.4 ms/token ✓；
      (2) **两个 command buffer 交替** —— **已做 ✓**（2026-12-22 ✓，见
      [设备链](../../tools/oracle/qwen4/vulkan-chain.md)）：递归层与稠密层的
      head/tail 都提前录制 ✓，设备执行当前层时 CPU 在录下一层 ✓。**实测每 token 省
      2.5 ms ✓**（端到端 50.8 → 48.5 ms/token ✓，+4.5% ✓；对 main 50.5 → 48.3
      ms/token ✓，+4.3% ✓）。
      **更正**：原来估「省掉 record 的 73 µs/层 ≈ 3.8 ms/token」✓ —— **实测省
      2.5 ms/token** ✓：录制没有完全藏住 ✓（提交的延迟还暴露 ~26 µs ✓）。
      **前提（已绕过 ✓）**：host 写的残差必须在下一层执行**之前**写进去 ✓ —— 做法是
      「录下一层」与「写残差」分开 ✓：录制只录命令 ✓，host 写残差仍在提交之前 ✓，
      所以**不依赖** shared expert 上设备 ✓。
      **坑**：PLE 层（layer 1 之前）的 `flush_pending` 会折掉待折叠的块 ✓ —— 提前录制
      会把这次折叠提前消费掉 ✓，PLE 层读到的残差就少了一次折叠 ✓（生成结果变了，
      但三次跑一样 ✓，是逻辑错不是竞态 ✓）→ 链现在知道 PLE 层的索引 ✓，不跨它预录 ✓；
      (3) **fence 的唤醒延迟** —— **已排除 ✓**：自旋轮询 `get_fence_status` 实测**慢
      56%** ✓（1.65 s → 2.57 s ✓，4 轮顺序平衡 ✓）：阻塞等待把核心让出去 ✓，自旋把
      16 线程要用的 CPU 抢了 ✓。
      **验收**：decode 每 token 进 45 ms 档 ✓；设备忙时占墙钟 > 80% ✓（GPU 时间戳量 ✓）。
      **更正（2026-12-28 的重新剖面 ✓）**：空转的量**已经小了很多** ✓ —— 墙钟从 ~55 ms
      降到 **43.3 ms/token** ✓，而**设备自己**忙 **34.0 ms/token** ✓（GPU 时间戳 ✓，
      decode 的单行口径 ✓，两次重复 ✓）→ **空转 ~9.3 ms（21%）✓**，不再是 ~22 ms
      （40%）✓。**这条仍然是最大的杠杆** ✓（9.3 ms 比任何单个 kernel 都大 ✓：
      `moe.gate_up` 4.6 ms ✓、`gdn.qkv` 2.9 ms ✓、`hc.gate` 2.3 ms ✓、
      `hc.norms` 2.1 ms ✓ 都是它的零头 ✓）。剩下的空转是 **host 侧**（稀疏注意力 ✓、
      KV ✓、选块 ✓）与**提交之间的空档** ✓ —— 要动它就得走上面那几条（shared expert
      上设备 ✓、稀疏注意力上设备 ✓、一次提交覆盖多层 ✓）。
      **另外**：设备侧现在有两处**明确的「闲着」** ✓（重新剖面 ✓，decode 的单行口径 ✓）：
      `hc.gate`（29.1 µs/次 ✓、80 次/token ✓、**~77 GB/s** ✓ ≈ DRAM 上限的 1/3 ✓）
      与 `hc.norms`（26.4 µs/次 ✓、80 次/token ✓、**纯 dispatch 延迟** ✓）→ 合计
      **4.4 ms/token（设备时间的 13%）✓** —— 这是「空转」之外的另一类（设备在跑，
      但跑得不饱 ✓）。
      **关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md)。

- [ ] **把 Qwen4 的稀疏注意力搬上设备：这是「一次提交覆盖多层」的前提** —
      设备链已经是每层两次提交，而这两次是 host 的稀疏注意力切出来的：Q/K/V 要回
      host 做归一化、RoPE、KV cache 与选块后的归约，专家的输出要回 host 加共享专家。
      只有这两块上了设备，连续多层才能进同一条 command buffer，设备的读取才能离开
      「空转」区间。
      **更正（2026-12-18）**：这里原来写着「真模型现在 62 GB/s，夹具里 365 GB/s」✓ ——
      **那是错的** ✓：62 GB/s 是把整层的时间除以它读的字节 ✓，而层里**读权重的那几段
      实测 150–250 GB/s** ✓（qkv 196 ✓、gate 165 ✓、专家 235–247 ✓）✓，已经在这台机器
      的 DRAM 上限（250 GB/s ✓）附近 ✓；夹具那个 365 GB/s 是 **L2 命中**的数字 ✓（高过
      DRAM 的上限 ✓）。**所以搬注意力上设备的理由不是「提高读速率」** ✓，而是**让 host
      的活与设备的活重叠** ✓（host 的稀疏注意力 3.4 ms/token ✓ + 共享专家 2.9 ms ✓
      现在都在设备的关键路径上 ✓，而且每层要等一次 fence ✓）。
      **待做**：(1) KV cache 搬到设备，索引与选块规则与 host 完全一致（块数每个 token
      不同）；(2) 共享专家（`ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp`）上设备
      ——它还是**多段提交的前提**：共享专家在 host 上时，MoE 的输出要回 host 加它再写回
      设备，链就断在那里；它上设备之后 MoE 的输出不出设备，**连续多个递归层可以进同一条
      command buffer**（30/40 层是递归层，它们之间没有 host 的活）；(3)
      `TokenCommands::flush()` 的分段上限（Qwen3.5 用 16 个 dispatch 一次）按 Qwen4
      的 dispatch 数重定；(4) Qwen4 的 PLE 层（layer 1，读写 host 残差）在多段提交里的
      位置。
      **验收**：同一权重下 CPU 与设备链的 decode 墙钟不再更差；每 forward 的提交数降到
      1/层量级；设备侧读取速率进入 200 GB/s 以上区间；数值仍按统计口径
      （`tools/oracle/qwen4/compare_moe_routing.py`）。
      **关联**：[整层上设备](../../tools/oracle/qwen4/vulkan-whole-layer.md)的第 3、4 步、
      [设备链](../../tools/oracle/qwen4/vulkan-chain.md)。
- [ ] **Qwen4 的 recurrent（GDN）层已在设备上；已接进设备链，但设备链与 MTP 互斥** —
      2026-12-11：设备跑投影、卷积、delta rule 与输出投影，状态留在设备（状态
      85 MB/token，来回搬比层本身还贵），合成夹具里与 host **逐位相同**
      （worst_max_abs = 0.0）。Qwen4 的 GDN 与 Qwen3.5 的差两处，已在 kernel 上处理：
      输出门是 **sigmoid**（Qwen3.5 是 silu，kernel 加了门模式作为 push constant）、
      query/key 用 **legacy L2 归一化**（`x / sqrt(sum(x^2) + eps)`，等于 kernel 的
      第二相位）。
      **不接进去的理由**：recurrent 层现在完全在 host 上，单独搬上设备而不同专家合并到
      同一次提交，只是多一次往返，收益是负的 → 等共享 arena（见下面「解锁顺序」的 (1) ✓）。
      **另一个缺口**：draft block 会把 recurrent 层再跑一遍，状态要能退回去；host 有
      shadow state，设备没有。
      **2026-12-11 更新（已接进设备链）**：设备链（`RMI_QWEN4_VULKAN_CHAIN=1`）把 GDN
      接进了 forward——递归层的输出不回 host，直接交给 HC 的折回，状态留在设备的 arena
      里（arena 分配时不清零，链在初始化时显式清零）。host 的注意力段因此从 24.9 ms
      降到 3.5 ms。与 host 的数值差异没有变大（逐层 mixed 行漂移与既有设备路径同源）。
      **与 MTP 互斥的两条硬约束**（`session/qwen4_mtp.rs` 里禁用设备链）：
      (1) **残差在设备上，MTP 的草稿要从 host 残差取上一行的 hidden**——该文件读
      `scratch.qwen4.hc_res`，而链式路径下 4 条残差常驻设备 arena，host 那份是陈旧的；
      (2) **递归状态在设备上，投机验证失败要能退回去**——设备的 `conv_state` / `ssm_state`
      随 `record` 就地推进，没有影子也没有回退路径；host 侧有 `scratch.conv_states` /
      `ssm_states`，**设备链下它们不再被推进**（每 chunk 的 clone 快照已省掉，见
      [设备链](../../tools/oracle/qwen4/vulkan-chain.md) 的「判决实验：设备链下，host 的
      递归状态快照是纯浪费」那一节 ✓）→ 回退仍然没有影子 ✗。
      另有一条**设计约束**（不阻塞解锁，但决定实现形态）：专家选择也在设备上，host 永远
      不知道某 token 选了哪些专家 → 回退时的重放必须留在设备上做（同一份输入重算，
      选中的专家自然一致）；一旦重放跑到 host 上，ulp 级差异可能换掉边界上的专家。
      **解锁顺序**（Qwen3.5 侧零件现成）：(1) **先共享 arena**——状态、投影捕获、回放
      缓冲要放在同一块 arena 里才能回退，现在三个 runtime 各有各的 arena，只能前向；
      (2) **递归状态的影子与回退**——抄 `commit_shadow_recurrent_state`
      （`src/vulkan/qwen35.rs:191`，把设备状态增量原子地写进 host shadow）、
      `restore_recurrent_state`（同文件 3048，把 host 保存的状态上传回设备）、
      `TokenCommitState`（`src/compute/state.rs:3`，提交/回退记账）；影子粒度要与 host
      对齐（host 是每 chunk 一份）；(3) **残差同步**——链式已有 `read_res` / `write_res`
      （PLE 层就在用），草稿前把设备残差读回 host、MTP 块跑完写回；(4) **recurrent
      capture**（可选优化）——回退时只重放 conv+scan、不重读权重，抄 qwen35.rs 的
      `capture_qkv/z/beta/alpha`（每个递归层一个 slot）；没有它也正确，只是慢。
      **前提**：MTP 的验证本质是在设备上重放若干层，所以链式必须支持「从某个状态重放」。
      **验收**：MTP 在设备链下能跑，且 draft 拒绝后递归状态与 host 一致（逐层对拍
      `qwen4.gdn_state`）；接受率与 host 路径的差异走统计口径（设备路径的 target 与 host
      差 ulp 级）。**关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md)。
- [ ] **Qwen4 的设备路径的验收只能走统计口径** —
      设备 MoE 输出与 host 的最大绝对差 2.6e-06（int8 dot 的归约顺序），760 步里
      311 步 top-8 完全相同；文本与 host 前十余 token 相同、之后分叉（残差经 PLE 的
      符号门放大）。**不能要求整段文本逐字相同**，门禁要用统计口径
      （`tools/oracle/qwen4/compare_moe_routing.py` 按 `(name, layer, step)` 对拍）。
      设备注意力投影与设备 recurrent 层是逐位相同的（夹具 worst_max_abs = 0.0）。
      **2026-12-16 补一条更严的门禁**：设备链的行为门禁改成**金标准文件**型
      （`tools/oracle/qwen4/device_behavior_gate.py` + `device_behavior_gate.json`）：
      8 道题的答案存在文件里，改动之后必须**逐字复现**它才算过（`--save` 重写金标准，
      `--cpu` 另跑一遍 CPU 路径做参照）。理由：设备链对末位数字敏感（MoE 路由换专家、
      QSA 换选块），**任何改末位的改动都要能一眼看出「答案变了」**；逐位不变的改动
      （例如上面「设备每 token 有 ~22 ms 在空转」那条里的「两个 command buffer 交替」
      ✓）就什么都不用改。
      **2026-12-17 更正：设备链的输出本身就不是逐位可复现的，门禁必须单线程** —
      同一个 prompt 重复跑会给出不同答案，**但只在机器忙的时候**（空闲 6 次 1 个答案；
      16 个忙循环压着时 6 次 3 个；main 的二进制同样如此：空闲 8 次 1 个、压着 8 次
      **4 个**）。**根因不在设备**：host 的投影把活分给线程池，部分和的相加顺序跟着
      调度走 → host 结果的末位会动 → 设备链读那些末位（稀疏注意力按阈值**选块** ✓、
      MoE 的 top-k 边界会翻 ✓）。**证明**：`--threads 1`（host 归约顺序固定）时压着机器
      也稳定（4 次 1 个答案 ✓），16 线程压着时 6 次里有 2 次翻 ✗。
      **做了什么**：金标准门禁**默认用 1 线程**跑设备路径 ✓；金标准文件里存的是**一个
      列表**（每道题可接受的答案不止一个）✓，`--save --repeats N` 把见过的变体一起记
      下来 ✓，命中任一个即通过 ✓。旧的单字符串格式仍可读 ✓。
      **更正（2026-12-22）：`--threads 1` 也不是「一定可复现」** ——
      在**空闲**机器上、`--threads 1`、64 token greedy，main 的二进制 6 次跑出
      **3 种**续写（第 ~28 个 token 就分岔；同一个二进制的 32 token 跑与它自己的
      64 token 跑也不同）；本分支的二进制 8 次跑出 1 种。**上面那条「1 线程就稳定」
      的证据不成立**：它是在「压着机器」的条件下测的（那时 1 线程稳定），空闲时反而
      会翻 → 还有**第二个**变化源，不是 host 的线程池调度。
      **候选**（都还没排除）：host 写映射 arena 与设备读之间的时序（`write_f32` 有
      flush ✓，`vkQueueSubmit` 的隐式 host→device 依赖 ✓）、两个 command buffer 的
      交替（`RMI_QWEN4_VULKAN_PRE=0` 与 `=1` 结果相同 ✓，所以不是预录）、设备 kernel
      内部（Qwen4 路径上没有原子加 ✓）。
      **后果**：**逐字对比不能当判据**——「64 token 与 main 逐字相同」这种说法在
      提交信息里出现过，不可靠 → 判据用**逐位的夹具**与**金标准门禁**（金标准文件
      存的是**列表** ✓，允许已见过的变体 ✓）。
      **待做**：找出 host 端归约顺序随调度变化的那几处（若能固定顺序，16 线程也能复现 ✓
      —— 门禁就可以回到 16 线程，不必单线程）；再定位第二个变化源（逐层的残差哈希对比
      两次跑的分支点，或给映射内存的读写加 tag）。
      **关联**：[设备链](../../tools/oracle/qwen4/vulkan-chain.md)。
- [ ] **Idol 设备路径的投影 CPU 复核把校验成本全压在 CPU 上** —
      2026-11-27 实测：一步 / 32768 高斯 / seed 42，设备路径比无复核的旧 head
      **慢 47%**（148.8 s → 218.5 s），全部落在 conditioning（73.6 s → 138.4 s）。
      复核的算术量只有设备 matmul 的 **6.44%**，却发起了 **5.10 亿次 `dot_f32`
      调用**（每次投影 17,247 次）—— 开销在调用次数，不在算术。覆盖也是反的：
      **97%** 的投影次数花在 conditioning 的卷积上（`n_out ≤ 64` 时整个卷积在
      设备上算两遍），决定最终高斯的大投影只查 0.03–2%；而复核在 aarch64 + NVIDIA 主机上 14 次 +
      AMD 1,273 次提交里**一次都没判定过**，可复现性的改善却与它同时出现
      ⇒ **它不是验证，是掩码**（把一个竞态盖住，不是修好）。
      **在 GPU 云实例 / 弱 CPU 主机上，这条路径会让 GPU 饿着等 CPU，甚至比纯
      CPU 路径更慢**；同一份代码在两类机器上的差距比慢本身更糟。
      终局是**CPU 零参与**：输出/输入哨兵 + 有限性检查（O(1)，零 CPU 算术）
      能覆盖 CPU 复核能覆盖的全部设备故障；根因（`BatchedLinearRuntime::matmul_rows`
      的 staging 复用与 host 写/读排序，代码注释写着"only ordered by luck"）
      在共享算子上，与 PR #233 同一处，**不属 #195 范围**。
      详见 [TODO-079](#todo-079-idol-设备路径的投影-cpu-复核把校验成本全压在-cpu-上)。
- [ ] **YuE2 的 AR/NAR 设备开销与融合（批提交 / 避免 host 往返）** —
      2026-11-12 实测：VAE 已上设备（77.0 s → 25.6 s，3.0x，输出差 ≤1 个 PCM16 档位），
      整链 277.9 s 对 CPU 315.6 s（-12%）。但 AR/NAR 仍慢：ABC 74.8 s、semantic 113.6 s、
      NAR 63.9 s。原因：AR 逐 token 调用一次 lm_head（rows=1 的 GEMV，设备 ~70 ms vs CPU
      ~8 ms，已用 rows>=4 门禁挡掉），NAR 每步两次全模型前向（每次 28 层投影，rows=256
      时设备与 CPU 持平）。下一步按review 提示做**融合 / 批提交 / 避免 host↔device 往返**：
      把每层的多个投影合成一次提交（共享 linear executor 已有 `run_group`），以及把
      NAR 的 prefix+velocity 两次前向的合成一次提交；设备侧 GEMV 的效率也需要单独看
      （每 workgroup 64 输出通道 × 32 帧的 tiling 对 rows=1 是否合适）。
- [ ] **AVX-VNNI-INT8 int8 dot 加速**（范围已缩小：AVX-512 VNNI zmm `vpdpbusd` 已在
      x86-64 AVX-512 主机上实现、逐位对拍并接入 dispatch，见 COMPLETED_NOTES §4.82；
      剩下真正的目标是 **AVX-VNNI-INT8 的 `_mm256_dpbssd_epi32` / `_mm512_dpbssd_epi32`**，
      待做）— 详见 [TODO-AVX-VNNI](#todo-avx-vnni-int8-dot-加速)。
      原条目的两处前提错误已查证并实测（2026-11-21，Meteor Lake dev box）：
      ① `_mm256_dpbssd_epi32` 不是 AVX-VNNI，是 **AVX-VNNI-INT8**（CPUID `avxvnniint8`），
      本机只有 plain AVX-VNNI，按原计划实现直接 SIGILL（gdb 定位到 `vpdpbssd`）；
      ② plain AVX-VNNI 只有 `vpdpbusd`（unsigned×signed），去不掉 sign fixup，在
      Meteor Lake 上实测比 AVX2 kernel 慢 2.2-2.4×（参考实现保留在
      `src/ops/kernel/q8_0/avxvnni.rs`，dispatch 未接线；2026-12-29 在 x86-64 AVX-512 主机上
      复测则比 AVX2 快 1.1-1.24×，两代机器结论相反，不据此全局接线）。
      **待做**：`avxvnniint8` 路径（`vpdpbssd`，signed×signed 直接点积，去 2 条 sign fixup、
      horizontal add 缩 1 条、无 -128 边角）。目标机型：Arrow Lake / Lunar Lake（消费端、
      无 AVX-512，它是那里唯一可用的单指令 int8 dot）、Granite Rapids / Zen 5（那里更优的
      是 zmm 版 `_mm512_dpbssd_epi32`）。前置：需要一台 `avxvnniint8` 机器实跑 parity
      测试（复用 `avxvnni.rs` 的 3 测试模板），本机无法验证，不能盲接 dispatch。
- [ ] **块量化档相对官方量化参考没有可达成的逐 visit 数值门禁** — 2026-12-09 从上一条拆出。
      偏差是块量化台阶的固有放大（一次块 QDQ 把 1e-07 的实现噪声变成 1e-04，visit 55 达
      1e-01 量级），因此 Q8_0 / Q4_0 这类档位对「官方 F32 前向 + 独立反量化 + 激活 QDQ」参考
      的逐 visit 门禁**不可达**：现在只能把这些数字当记录（lossy 127/570 与 142/570）。
      **未覆盖**：① 「设备路径的 CPU 与设备逐位一致」**不是一条可达的 CI 判据**。
      原话里的「本机 56/56」指的是**设备 trace 与它自己的参考**逐 visit 对上
      （见 COMPLETED_NOTES 3.9），不是两个后端互相逐位一致。逐位只在**块量化档 +
      x86_64 的物理设备**上成立（Q8_0 投影是**整数点积**，与归约顺序无关；F32 的
      attention 在 x86 上也按 host 的 8-lane 树归约），而 CI 的 **Lavapipe 是软件 ICD**
      （超越函数与 host 差 1 ulp）、浮点档则是**设备跑 Fast 档**（F32 64-lane 树）vs
      host 的 SIMD 树（差 1–2 ULP）⇒ **CI 上逐位不可达**。已改成可达的判据并**进了
      CI**：合成夹具 `the_device_path_agrees_with_the_cpu_on_every_loop_visit`
      （`src/models/sensenova_loop/tests.rs`）—— 同一夹具下两个后端**选同一个 token**，
      胜出间距要大于后端差值十倍且大于 1e-3（⇒ 不是近似平局蒙混过关），数值在模型
      合同的容差内，**位级差异记录**（本机实测 max logit 差 8.94e-08、max 状态差
      3.58e-07、1824 个值里 25 个位不同、四步贪心 token 全同）；CI 的 Vulkan 作业在
      Lavapipe 上跑它（`.github/workflows/ci.yml`）；② top-k 判据的 k 值、
      容差与「最小 logit 间距」的阈值都还没写进 CI；③ 换格式或换量化实现后要重新评估
      「可达/不可达」的结论。
      选项：① ~~把 CPU↔设备的逐位一致性做成一个可在 CI 跑的夹具~~ **已做，但判据是
      「同一个 token + 容差 + 位级差异记录」而不是逐位**（逐位在 CI 上不可达，理由
      如上；逐位的那一条仍由块量化档在 x86_64 物理设备上人工复跑）；
      ② 把 top-k 的 k 值与间距阈值写进门禁配置；③ 每次动量化路径后重跑一遍并更新记录。
### MiniCPM5-15B-A2.5B 常驻 Vulkan 解码

2026-12-15 在 Apple M4、MoltenVK 1.4.2、官方 Q4_K_M、F16 KV 上跟踪了 93 个解码步。
每步提交 1 次，包含 685 次计算调度和 686 条屏障命令，其中 167 次调度用于 Q8_K 激活量化。
按阶段和逐算子两次独立计时，MoE 占设备时间约 56%–58%，含投影的注意力路径占约 34%–39%。

- [ ] **P0 复用路由专家与共享专家的 Q8_K 输入**。在 [专家投影](../../src/models/minicpm5_moe/expert.rs)
      中分开保存归一化输入和下投影激活的量化结果，让[共享专家](../../src/models/minicpm5_moe/device.rs)
      复用前者。27 个 MoE 层的两路输入和量化参数相同，单独验证此改动能否将每步量化从 167 次降到 140 次。
- [ ] **P0 融合 RMSNorm 与 Q8_K 量化**。路由器仍要读取 F32 归一化结果，验证两路输出和专家选择。
- [ ] **P0 融合 SiLU、逐元素乘法与下投影输入量化**。覆盖每个专家独立的激活行，检查带步长的批量输入。
- [ ] **P0 按读写依赖合并屏障**。核对暂存区复用和 KV 写后读，验证分块预填充及连续解码的正确性。
- [ ] **P0 优化单 token 专家 GEMV**。分别测 Q4_K、Q5_K、Q6_K 的 gate/up 和 down 投影。
      交换内核测试顺序，复核[此前 Q5_K 单行优化的波动](../../tools/oracle/minicpm5_moe/validation.md#single-token-q5_k-dispatch)。
- [ ] **P1 合并共享专家与路由专家的投影调度**。比较同一批次中两路权重格式相同和混合的情况，保持按路由排名归约。
- [ ] **P1 融合注意力输出投影与残差加法**。分别核对短窗口和长上下文下的 F16、F32 KV 路径。

按[测速步骤](../../tools/oracle/minicpm5_moe/README.md#performance-reproduction)关闭跟踪复测同文 32 token
和 64 token 请求，分别记录首段延迟与后续吞吐。单独跟踪调度和屏障数。按[现有数值容差](../../tools/oracle/minicpm5_moe/validation.md#release-alignment-on-q4_k_m)
对照相同 token 历史的全词表误差，单列已有超差和新增分叉。

### MiniMax-H3 Vulkan 与端到端性能

PR #415 已完成 Q8_0 分块投影、SwiGLU 合并和长序列注意力抽检。组件级真实权重对照通过，
但最新 kernel 的完整入口性能还没有替换旧版本数据。严格 Vulkan 的长序列 Attention 时间戳约为
86 ms（1,797 行）到 560 ms（4,059 行），当前 DiT 和视频 VAE 仍会在每个 block 或 tile 之间回到主机编排。

- [ ] **P1 跨设备验证 Q8_0 分块投影**。在 NVIDIA、AMD 上分别复测 DiT 前两层和视频 VAE，
      记录驱动、实际分派、误差及加速比，现有 4.82× 和 6.58× 数据来自 Apple M3 Max。
      **NVIDIA 一格的端到端部分已经补掉（2027-01-02）**：NVIDIA 共享内存机器（Linux aarch64）
      上用同一份 Q8_0 权重跑 32×32、22 帧、2 个调度点的纯文本 FL2VA，
      严格 Vulkan 的 **2899 次线性投影全部走设备**、Auto 的 **1289 / 1610** 拆分与
      M3 Max **完全一致**；CLI 与 HTTP **逐字节相同**；设备对 CPU 的差别（封装后
      RGB 2.5e-03、PCM 2.7e-02）低于封装本身引入的误差。
      **这台机器上设备比 CPU 快**（22.3 秒对 44.2 秒，1.98×），而 M3 Max 上是
      262.6 对 121.3 秒（0.46×）⇒「设备路径比 CPU 慢」不是模型或 kernel 的性质。
      数据见[验证记录](../tools/oracle/minimax_h3/validation.md#nvidia-共享内存机器复测)
      与[实现说明](MINIMAX_H3.md#nvidia-共享内存机器复测)。
      **还差**：组件级（DiT 前两层、视频 VAE）的复测与提交数（提交轨迹的打印只接在
      Qwen3 与 Z-Image 上，H3 入口没有），以及 AMD 一格。
- [ ] **P1 升级 Diffusers 时复核参考噪声系数**。当前锁定版本先把时间步转到样本精度。
      对照 v0.43.0 时从原始双精度时间步计算 `1 - t` 后再转 F32，重跑首尾帧和混合参考的固定输入对齐。
- [ ] **P0 补齐最新 Q8_0 kernel 的 30-step 端到端性能矩阵**。用同一 Q8_0 权重分别重跑
      CLI 和 HTTP 的 CPU、Auto、严格 Vulkan，记录真实后端、提交数、墙钟、视频潜变量、RGB 和 PCM
      指标。更新 [`performance.json`](../../tools/oracle/minimax_h3/performance.json) 和
      [`MINIMAX_H3.md`](MINIMAX_H3.md) 的主表，不能继续沿用旧 kernel 的 30-step 数字。
- [ ] **P0 补齐 124 帧长视频的最新 kernel 复测**。执行 30-step FL2VA 长轨迹，保留每次更新的
      潜变量、最终 MP4、逐帧 RGB RMSE、双声道 PCM 误差和音视频封装检查。单独报告累计误差，避免用
      22 帧短样例代替长视频证据。
- [ ] **P1 复测 Ref2VA 的真实图片参考路径**。使用最新 kernel 运行 CLI、HTTP、Auto 和严格 Vulkan，
      覆盖图片预处理、参考条件、DiT、视频 VAE、音频 VAE 以及最终 MP4，补齐新 kernel 对 Ref2VA 的入口证据。
- [ ] **P0 让 DiT block 的 Q8_0 权重跨调度步驻留**。当前
      [`transformer.rs`](../../src/models/diffusion/minimax_h3/transformer.rs) 每次调用 `block`
      都创建新的执行器，30 个调度点会重复设备侧权重准备。设计有上限的 block 级 runtime 或共享
      权重缓存，先量上传、提交和显存占用，再以完整轨迹误差验收，避免一次性常驻 50 个 block 造成内存压力。
- [ ] **P0 把 Attention 和逐元素算子接成连续 GPU 图**。当前 QKV 拆分、RMSNorm、RoPE、残差、
      布局重排和部分回读仍在主机执行。优先复用现有 online attention kernel，让 QKV、归一化、旋转、
      Attention 输出和残差在同一设备缓冲区中流转，减少逐层提交与主机同步。每次融合都要保留 CPU、
      Auto、严格 Vulkan 的数值门禁。
- [ ] **P1 建立 H3 全链路传输与同步时间线**。统一记录权重上传、激活写入、command submit、设备
      计算、barrier、主机回读、主机算子和视频封装，按 DiT、Attention、视频 VAE、音频 VAE 分段统计。
      先用时间线确认收益最大的同步点，再决定融合和驻留的顺序。
- [ ] **P1 为其他权重格式评估同类分块 kernel**。对 F16、BF16、Q4、Q5、Q6 分别测量现有通用
      路径的权重读取、解量化、提交和回读成本，只为实际受益的形状增加 tiled kernel。每种新增格式
      需要独立的 CPU、Auto、严格 Vulkan 数值对照，不能把 Q8_0 的收益外推到其他格式。
- [ ] **P1 减少视频 VAE 空间分块之间的主机编排**。结合 Attention 时间戳和四块解码的逐帧 RMSE，
      评估重叠区混合、卷积、Attention、SwiGLU 和回读能否在设备上连续执行，优先处理高分辨率长视频。

### JEV 决策评分 follow-ups

`--jev` 已在 `src/app/jev/single.rs::run_jev_decision` 中按 `general.architecture`
自动路由到 10 个 per-arch scorer（Qwen3 / Qwen3.5 / Llama 家族 / Gemma4 /
LFM2 / LFM2.5 / Spark / Nemotron-H / Hunyuan / LFM2-MoE），每个 scorer 实现
`JevScorer` trait。Grouped 模式（MultiSelect + BlockChoice）在
`src/app/jev/grouped.rs::run_jev_grouped_decision` 通过 `JevGroupedScorer` trait。
通用协议与 per-arch chat template 见 [`docs/usage/qwen3.md` §10](../usage/qwen3.md) 与
[`docs/usage/jev.md`](../usage/jev.md) §14（源码索引）+ §15（trait 重构）。

- [~] **JEV Multi-question KV 共享 —— 走 `Qwen3Session` 的 scorer 已做，其余 trunk 还没有** —
      多 question 模式（`--jev-question × N`）原来每个 pass 都新建 session，从空 KV 把
      context 重新 prefill 一遍。
      **已做（2026-12-20）**：`src/app/jev/single/qwen3.rs` 的 `PassForwards` 记住上一个
      pass 留下的 KV，下一个 pass 的 prompt 开头与它相同时只前向从整块边界起的尾部。
      `Qwen3JevScorer`（`qwen2` / `qwen3` / `qwen3moe` / `minimind2moe` / `qwen3vl` /
      `qwen3vlmoe` / `mage_vl` 的文本路径）与 `HunyuanJevScorer`（`hunyuan-dense`）共用它，
      grouped 模式也走这两个 scorer。结果与不共享时**逐位相同**
      （`tests/jev_shared_prefix.rs`，真实权重按 bit 对拍）。
      实测（Q8_0，4 线程，release-fast，context 1031 token）：Qwen3-0.6B 第二题
      21.6 s → 3.1 s，Hy-MT2-1.8B 第二题 36.0 s → 4.0 s。
      `RMI_JEV_SHARED_KV=0` 关掉。契约与教训见 COMPLETED_NOTES §4.53。
      **剩下的**：
      (1) **`qwen35` / `gemma4` / `spark`**：有 Session API，但 scorer 每次 `forward_logits`
      都从空 KV 开始（qwen35 还在 free function 里把 model 和 session 一起重建）。要让
      KV 跨 pass 活下来，各 session 需要一个等价的续算入口；qwen35 的递归状态得和 KV
      一起保存，不只是截断。
      (2) **monolith trunk**（llama / lfm2 / lfm25 / lfm2moe / nemotron_h / falcon-h1 …）
      要先拆出 session API。
      (3) **设备 session**：**已做（2026-12-22）** —— `Qwen3Session::truncate_kv` 不再对
      设备 session 报「不能回滚」，而是先回退设备缓存
      （`DenseVulkanSession::truncate` → `commit_state.truncate`，现成的回退原语）再回退
      主机影子；`restore_kv_prefix` 仍限主机（设备行只有设备前向写得动）。JEV 的
      `PassForwards` 改成**常驻 session**：一个 pass 结束后 session 留着它的行，下一个
      pass 回到公共前缀、只前向尾部。实测（Ada Lovelace 架构机器，Qwen3-0.6B-Q8_0，10 KiB context，
      4 题）：每题 9.7 s → **0.25 s**（K=4 总 39 s → 10.4 s），「每 pass 从空缓存重来」
      的告警消失。契约与教训见 COMPLETED_NOTES §4.67。
      (4) **只在相邻两个 pass 之间共用**：换 mode 就换 system prompt，prompt 从第一个
      system token 起分叉，没有可共用的前缀（Score 模式那题实测没有提速）。按公共前缀
      重排 pass 能共用得更多，但会改变输出的顺序。
- [ ] **JEV 多问题合成一次前向（不是共享 prefix）** — 原设想是把 K 个 question 的尾部
      拼成一次前向（`[prefix; q1_suffix; ...; qK_suffix]`，attention 用 block-diagonal
      mask 让 K 题互不干扰），声称「prefill 提速近 K×」。
      **前提已被实测否掉**（2026-12-22，Qwen3-0.6B-Q8_0，4 线程，context 10104 B /
      3600 汉字）：
      - K=8 总 282 s vs K=1 总 223 s ⇒ prefix 共享已经把「近 K×」拿到了（K=8 的第
        2..8 题各 ~7.9 s，第 1 题 217 s 吃掉了整段 context）。
      - 每题 ~7.9 s 随 context **线性**涨（900 字 1.9 s / 1800 字 4.8 s / 3600 字
        7.7 s）⇒ 成本是 **suffix 对长 prefix 的 attention**，不是权重读取，也不是 chunk
        对齐的余数（chunk 16/32/64/128 扫过，每题 7.5–8.5 s，无差别）。
      - ⇒ 合成一次前向省的是权重读取与 KV 拷贝，**摊薄不了那笔 attention**；要摊薄只能
        让 prefix 的 KV 更小（量化/低秩），不是 mask 能解决的。
      - 另有一层：block-diagonal mask 要改 CPU 与 Vulkan 的 attention 内核，而 CPU↔GPU
        的逐位口径（§1）不允许 mask 改变归约顺序。
      ⇒ 降为低优先级：等 KV 量化把 suffix 读 cache 的成本降下来之后再评估。
      完整数据与契约见 COMPLETED_NOTES §4.67。
- [ ] **JEV instruct-tuned GGUF 文档** — 现状：本地 `models/qwen3-0.6b-gguf/`
      只有 base model Qwen3-0.6B（IQ4_NL / Q4_0 / Q8_0 等量化），不是
      Instruct 变体。OpenJEV 锁定 Qwen3-4B-Instruct-2507。要让 JEV 输出
      真正准确的 label，需要：
      1. 找/下载 `Qwen3-0.6B-Instruct` 的 GGUF（huggingface 上有）
      2. 同 §1（用 base model + IQ4_NL 跑通作为 baseline）
      3. 加 `tests/qwen3_instruct_jev_reference.rs` 比对 base vs instruct
- [ ] **JEV 与生成模式共享 KV（暂留）** — 当 `--prompt` 后面接 `--jev` 时，
      可以复用生成模式 prefill 出来的 KV cache，避免重复编码同一段 context。
      当前架构下两者用不同的 session path，需要在 dispatch 入口统一
      KV lifecycle（`KvLifecycle::Shared`）。
- [ ] **35B 视觉塔未与 oracle 做数值对照** — 1B 的 `pos_embed` 逐位比过，35B 完全没有。
      projector 代码零改动（两个尺寸共用同一 `minicpmv4_7` 实现，仅 `projection_dim`
      1024 → 2048），但 2048 维输出、`attn_post_norm` 全层 checkpoint 都没验证过。
      **对照按判据做**：MiniCPM-V 4.7 的声明参考就是 llama.cpp（`docs/MODEL_LIST.md` 的
      「参考实现」列），所以与 oracle 对照本身是对的；但**验收看行为**（视觉塔输出与参考在容差内、
      生成结果合理），**位级对照只是诊断手段**（真出分歧时用来二分到第一个分叉张量）——
      不要把「没做位级对照」当成未验收。
- [ ] **`qwen35moe` 的 Vulkan 整模数值验收未完成** — 共享路径已接入 GPU expert 投影与
      host 路由/归约。Holo4 在 M3 Max / RADV NAVI31 的 MoE 分层和 batch/reset 检查通过，
      整模 logits 的 0.02 CPU/GPU 门槛仍失败；此 MiniCPM 权重尚未验证 GPU。
      见 [Holo4 验证](../../tools/oracle/holo4/README.md)。
- [~] **decode 每个投影一次 pool dispatch：机制已就位且逐位一致，收益已复测 ——
      4–8%，不是记着的 1.66×** — 2026-12-14 aarch64 复测（20 核 Nvidia 机器的统一内存）：
      **一次 dispatch 的固定代价是 0.82 µs（8 线程），不是条目记着的 26 µs**（差 32 倍）。
      那个 26 µs 是**减出来的**（「44 ms − 23 ms 纯计算下界」），而那个 23 ms 用的是
      ~102 GB/s 的带宽**估计**；同一天的 oracle README 记的**实测**是 53 GB/s
      —— 2.35 GB/token ÷ 53 GB/s = 44.3 ms，**整个 44 ms 已经被带宽吃掉了**，
      里面没有 21 ms 的 dispatch 可找。⇒ 785 次 dispatch/token = **0.64 ms/token，占 2%**。
      **端到端**（128 输出 token、8 线程、**ABBA 顺序**、各 16 次、按中位数）：
      **32.41 → 31.09 ms/token（1.042×）**，两个四分位区间完全不重叠。
      线程扫描（32 token）：1 线程 −1.0%、2 −2.2%、4 −2.5%、8 −4.5%、16 −5.0%、
      **20 −8.2%** —— 收益随线程数单调变大，但机制**不是**「dispatch 在超订时爆炸」
      （aarch64 上 8→16 线程只从 0.82 涨到 1.18 µs），而是超订时**算术本身在退化**
      （1024×1024 投影 8 线程 3.2 µs、16 线程 4.5 µs），分组把每次退化的同步成本摊掉了。
      **逐位**：真权重 16 875 个张量 **0 处位差**，生成文本逐字节相同。
      **顺带更正**：44 ms/token（22.7 tok/s）**不复现** —— 当时的代码（`e026ce83`）在今天
      这台机器上跑 128 token 是 4050–4498 ms，不是记着的 5672–5742 ms ⇒ 那是**机器状态**，
      不是代码的性质。**剩下的空间不在「少几次 dispatch」**：decode 今天读 2.35 GB/token
      走 73 GB/s，而输出头单独能到 115 GB/s —— 差距在**每个投影跑不满带宽**。
      **未覆盖**：Qwen3.5 / Qwen4 / Dory / Spark 的解码路径还在逐投影 dispatch（专家投影
      形状与 Mellum 相同，机制已就位，逐个接入即可）；Mellum 的批量 prefill 走另一条
      路径（`batch.rs`），未改。
      **合并 PR #371 不结案这条 TODO** —— 合进来的是**机制**（两个分组入口 + Mellum
      解码路径接线）与它带来的 4–8%，不是「decode 的 dispatch 开销」这件事本身。
      详见 [TODO-052](#todo-052-decode-每个投影一次-pool-dispatch784-次里-26-次的开销大于活)。
- [~] **Nemotron-3-Nano 30B-A3B（`nemotron_h_moe`）已可用，剩按类型家族抽样复验** —
      B1–B7 全部完成：Q5_1 dequant kernel、arch/config、MoE 层、共享专家、oracle 对拍
      （全 52 层 × 6 步逐位一致，最终 logits 逐位一致，greedy 输出一致）、CLI / HTTP /
      JEV 三个入口（2026-11-09）与 Vulkan 设备路径（2026-11-10，52 层全部在设备上；
      Q8_0 档设备实测逐位，2026-11-11）。契约从 GGUF 头部读出（不必下完 24 GB），详见
      [TODO-053](#todo-053-nemotron-3-nano-30b-a3bnemotron_h_moe-剩按类型家族抽样复验)
      与 [NEMOTRON3_NANO_30B_MOE.md](NEMOTRON3_NANO_30B_MOE.md)。
      剩余（低优先）：按类型家族抽样 3 档真实权重复验（`Q6_K` / `Q4_0` / `IQ4_XS`）；
      10 个 i-quant / Q2_K / Q3_K 档没有设备 kernel，设备 session 建不起来。
- [ ] **Audio8 fused layer（单 submit/层）未完成** — 当前 GPU 模式每层 8 次 submit
       （2 norm + QKV + attention + O + gate_up + SiLU + down），每次 ~0.25ms 固定开销，
       36 层 × 116 步 ≈ 32K 次提交，submit 开销主导了 GPU 模式 13.5s 的总耗时
       （CPU 模式 10.5s 反而更快）。fused layer 的目标是把一整层的 8 个 op 录进同一个
       command buffer，单次 submit。**未实施原因**：
       1. 会破坏 `LinearExecutor` 的 CPU/GPU 自动分发——matmul 必须从 `LinearExecutor`
          抽到 fused path，`ComputePolicy::Auto` 的 per-op 粒度选择变成 per-layer 二元选择；
       2. `BatchedLinearRuntime` 和 `Audio8GpuCompute` 各有独立 `Qwen3Ops` arena，跨 arena
          数据必须经 CPU readback，不共享 arena 无法真正 fused；
       3. 需要大规模重构才能让数据在 GPU 内部流动（残差常驻设备、共享 arena 所有权）。
       **暂缓策略**：先把算子加速做好（F16/BF16 GPU matmul 带宽优化、k-quant shader
       u32 字解包、GPU attention/norm/SiLU 集成已完成），多探索几个模型验证通用性，
       再回头看 fused 问题——届时可能有更清晰的 session 所有权模型可以复用。
       关联文件：`src/models/audio8/gpu.rs`、`src/models/audio8/text.rs`、
       `src/compute/linear.rs`、`src/vulkan/ops.rs`。


## Medium Priority

- [ ] **MiniCPM-o 4.5 的对齐和实时验证**。定位 Q4 隐藏行与 Q8 首码差异，扩大权重、设备和声纹验证范围，复测实时输入与流控。见 [TODO-154](#todo-154-minicpm-o-45-的对齐和实时验证)。

- [ ] **VoxCPM2 降低合成延迟并复核长句停点** — M4 上生成 2.56 秒音频，
      热请求在 CPU 上用时 21.55 秒，在 Vulkan 上仍需 10.87 秒。先测 DiT 每步
      三次提交和读回的成本，再评估 AudioVAE 加速。长句的块数与分叉点随主机
      变（M4 与 x86-64 的翻转点不同），重测时要连主机一起记。详见
      [TODO-147](#todo-147-voxcpm2-合成延迟与长句停点)。

- [ ] **nanbeige 的设备端路径已接线，剩独显上的性能复测** ——
      `nanbeige` 是 `llama` 加一层「22 层物理权重循环两次、44 个逻辑层各自保存 KV、
      轮间 RMSNorm」；仓库的设备路径只覆盖 `llama` 的 dense 形态
      （`src/vulkan/dense.rs`），**没有循环展开与逐 loop KV 槽**。
      4.2 与 4.3 的 CPU 路径都已在 llama trunk 里可用（代码零改动），设备端是另一件事。
      **已经做到（2026-12-19）**：设备路径按条目里的设计接好了（物理层一次读、权重在
      两个 loop 间复用、KV 槽按逻辑层切、轮间 RMSNorm 上设备），在**核显**上验过数值
      （相对 L2 ≤ 8.2e-2，top-1 token 全同，门限 12%）。
      **要做什么**：在**独显**上复测交替基准与显存占用 —— 核显只验了「跑得对」，没验
      「跑得快」，而按仓库既有的实测口径（见「设备路径比 CPU 慢」那条），核显上设备
      路径**跑不过 CPU**（本机 -81%），验不出性能差距。详见 TODO-134。
- [ ] **记录 Vulkan native activations 的数值边界**。MiniCPM5-MoE 的设备会话和专家执行路径
      已启用该模式。改动该路径或接入其他模型时，重跑受影响模型的真实权重对照，记录误差上限。
      详见 [TODO-115](#todo-115-记录-vulkan-native-activations-的数值边界)。
- [ ] **native activations 一旦启用，SiLU 的数值就会变** ——
      #404 给 `silu_mul.comp` 加了 `exp_mode == 3u` 分支（**真 `exp`**），host 侧
      只在 `native_activations` 打开时设 3；而 `enable_native_activations()` 当前
      **只在测试里被调用** ⇒ 这条分支现在**不可达**。
      数值差异有三处：① 真 exp vs 近似指数；② 量化侧 `signed_scale == 2` 用
      `roundEven`（最近偶数）而其余模式用 `nearest_int` / `round_away`；③
      `scale = maximum / -127.0`、`inv = -127.0 / maximum` 用原生除法而不是
      `divide_finite_normal`。
      ⇒ **一旦 part 8 在生产启用 native activations，所有走该路径的模型的 SwiGLU
      数值都会变**，逐位 oracle 记录随之失效。
      **要做什么**：启用前重跑受影响模型的 oracle，并记下「native activations 与
      逐位参考的差异上限」。详见 TODO-115。
- [ ] **Confucius4-T3PO 是部分适配：整模格式只验了三档、没有常驻设备整图、对齐门槛只在
      M3 Max 上量过** —— 2026-12-26 起 `--translate` 与 `POST /v1/translations` 可用
      （#465）。**已验**：官方 Q5_K_M、自转 Q4_K、Q6_K（内存盘）与合并前的 Q4_0 的整模
      回放——标准用例 198/198、双段续译 102/102（相对 L2 ≤ 0.05、余弦 ≥ 0.998、
      KL ≤ 0.01，逐位置核对原始首选与施加重复惩罚后的贪心 ID）。
      **还差**：① Q8_0 / Q4_1 / BF16 等其它整模格式**没有跑过整模回放**（首层 K 投影的
      覆盖不能替代整模结果）；② **没有常驻设备的整图执行**——注意力与 KV 仍在主机，
      Vulkan 只接了每层 Q/K/V、注意力输出、gate、up、down 七个投影；③ 那组门槛与
      「K 量化投影按块求整数和」的路径**只在 Apple M3 Max（aarch64 + dotprod）上成立**，
      x86 走原有归约、行为相对改动前不变但**没有量过**；④ 有道原版的搜索 / 工具循环
      **没有实现**（模型会请求工具，仓库只做纯转写；对外口径已经一致，欠的是实现）。
      **要做什么**：① 在有权重的机器上补 Q8_0 / Q4_1 / BF16 的整模回放，记进
      `tools/oracle/confucius4_t3po/validation.md`；② 评估把注意力与 KV 搬上设备——
      共享的 Qwen3 整图缺这个模型需要的 QKV 偏置，这正是它现在走「保留主机计算的投影
      接口」的原因；③ 在一块 x86 设备上量同一组门槛，决定要不要在 x86 上启用按块归约；
      ④ 工具循环要么实现，要么在对外口径里继续写明「只做转写」。
- [ ] **EdgeIn-Omni-2B 在 M4 上持续实时全双工**。优先降低监听延迟和语音合成耗时，
      再处理队列积压、话轮判断和新对话首段等待。详见 [TODO-135](#todo-135-edgein-omni-2b-在-m4-上持续实时全双工)。
-
- [ ] **IQ1_M 和 IQ1_S 的贪心序列与参考不同** —— 这两个是**最低两档 i-quant**
      （1 bit），量化误差大到足以翻掉 token，不是「近似并列」。
      常驻 Vulkan 的打包导出实测：IQ1_M 出 `[2510,33]`、参考 `[34,458]`
      （RMSE 0.925190、余弦 0.958581、参考胜者排第 2）；IQ1_S 出 `[458,458]`、
      参考 `[574,1861]`（RMSE 1.090492、余弦 0.949498、参考胜者排第 5）。
      CPU 聊天扫过里 IQ1_M 同样翻转（RMSE 0.992517、余弦 0.954780），IQ1_S 在
      那次匹配。⇒ 按新的[门禁口径](../tools/oracle/minicpm5_moe/validation.md#gate-policy)
      （决策等价 + 分布距离有界）这两个是**唯一没过的导出**。
      **线索**：IQ1_M 那一步参考的 margin 是 0.9867（本仓库把参考的选择排在第 3）
      ⇒ 不是并列约定不同，是分布真的不同。
      **2026-12-30 排除掉的那一半**：IQ1_M / IQ1_S 的 **kernel 不是原因** ——
      CPU 点积与 llama.cpp **逐位相同**（七个 IQ 类型全部）、dequant 逐位相同、
      Vulkan 的 IQ1 matmul 与 CPU 逐位相同、激活的 q8_K 量化与 upstream 的
      signed 契约一致、导出走的又是 llama.cpp 自己的 `llama-quantize` ⇒ ⇒ ⇒
      而本机 Qwen3-0.6B 的 1 bit 导出上 **llama.cpp 自己也不复现官方实现**
      （见 [Qwen3 验证](../tools/oracle/qwen3/validation.md#the-two-lowest-i-quant-tiers-2026-12-30)）
      ⇒ ⇒ ⇒ ⇒ **剩下的问题变成**：kernel 都没错，那 0.925 的 RMSE 是从哪来的。
      **要做什么**：① 在 M4 上记下**参考自己在 1 bit 上的行为**（同一份文件、
      同一句提示，llama.cpp 的贪心序列 vs 它自己在 F16 导出上的）—— 若参考自己也
      翻 ⇒ 贪心序列这一档**不适用**，判据要换成分布口径；② 若参考不翻而本仓库翻 ⇒
      才是缺陷 ⇒ 用 `parity-trace` 定位分叉层，**重点看混档导出在常驻 Vulkan 上
      每个张量走了哪条路**；③ 文档侧已按「修不了就摘掉」办妥：IQ1_M / IQ1_S
      不在 `SUPPORTED_MODELS.md` 的「当前覆盖」列里，`docs/MODEL_LIST.md` 已注明
      这两档未验证。详见 TODO-130。
- [ ] **导入 GGUF 页的覆盖面没有实测，门槛对 MoE 不友好** ——
      `FileWeights` 只导入 ≥ `MIN_WEIGHT`（8 MiB）且单个 span ≤ `MAX_SPAN`
      （512 MiB）的张量，且要**同时**满足两个对齐条件（host pointer 对齐 + 页内余量是
      合法的 storage offset）。⇒ MoE 的单个专家矩阵（典型 `hidden × moe_ff × 3`，
      Q4_0 档约 1~3 MB）**全部低于 8 MiB 门槛**，专家权重一个都导不进来；超大模型的
      单个 FFN 矩阵（> 512 MiB）也导不进来。⇒ 实际覆盖的是**密集模型的中等大小权重**，
      而 #403 的另一半（专家暂存）恰恰是给 MoE 用的 ⇒ **两个原语的覆盖面互补不上**。
      **要做什么**：在有 Apple 集成 GPU 的机器上量一次命中率（哪些张量真的被导入、
      多少字节），据此决定门槛是否合理，结果记进 `tools/oracle/`。详见 TODO-112。
- [ ] **「什么时候上设备」这条规则刚被拆成两种语义（强制 = 无门，自动 = 按形状），
      它本身需要重新评估** — 2026-12-16。EG2 的文本塔与音频塔接上设备时，把
      `--compute vulkan` 的尺寸门去掉了（强制 = 接线的都走设备），把尺寸门留给
      `--compute auto`（按形状分）⇒ **默认的 CPU 路径逐位不变**（实测输出 MD5
      相同），但**这条规则全仓库每个模型都在吃**，而它此前没人当成一条规则评估过。
      本机 **Intel 核显**实测：核显一次 dispatch 的固定成本 **≈22 ms**，独显约
      **20 µs** ⇒ **同一条形状门槛在两种卡上差 1000×** ⇒ 现有门槛（按输出元素
      个数，16K）在核显上偏松 ⇒ 后果：EG2 媒体路径 `--compute auto` 比 CPU 慢
      **1.8×**（12.42 s → 22.75 s），文本塔单独慢 **3.6×**。⇒ 待讨论：门槛的单位
      要不要改成「每次 dispatch 的工作量」、要不要按设备类别标定（**按实测提交
      成本分档，不要按 `device_type` 一刀切** —— Apple Silicon 的核显很快）、
      `--compute auto` 要不要变成「先测一次再决定」。**当前合进去的版本没有恶劣
      影响**，核显上的用户应当用 `--compute cpu`。详见
      [TODO-109](#todo-109-两种策略的语义刚分开强制--都走设备自动--按形状分-auto-的判据与这次改动对全仓规则的影响都要重新讨论)。

      **2026-12-31 在本机（Intel 核显）量了这条规则本身**（探针
      `ops::kernel::vulkan::tests::the_auto_threshold_crossover`：同一条投影
      （4 行 × 1024 输入）在 CPU 与设备两边各量一次，设备侧用**严格档**以便把
      小形状也量到）：

      | 输出元素 | CPU（F32） | 设备（F32） | 设备（Q8_0） | 设备 Q8_0 / CPU |
      |---:|---:|---:|---:|---:|
      | 4 096 | 246 µs | 4 580 µs | 1 969 µs | **8.0×** |
      | 16 384 | 1 425 µs | 12 189 µs | 5 806 µs | **4.1×** |
      | 65 536 | 4 907 µs | 72 215 µs | 18 233 µs | **3.7×** |
      | 262 144 | 19 163 µs | 297 254 µs | 50 057 µs | **2.6×** |
      | 1 048 576 | 79 902 µs | 1 176 973 µs | 211 806 µs | **2.6×** |

      ⇒ **在这台设备上，设备路径在测到的每一个尺寸上都比 CPU 慢**（量化权重那条
      路是模型真走的路，而 CPU 的量化路径比它的 F32 路径**更快**，所以差距只会更大）；
      差距随尺寸收窄（8.0× → 2.6×）但**没有交叉点**。⇒ **按输出元素个数设的门槛在
      这类设备上救不了场**——门槛再高也只是把「慢」换成「更少地慢」，而这里连
      1 M 输出都还差 2.6×。
      ⇒ 由此得到的三个结论（**规则本身还没改，条目仍开着**）：
      ① 门槛的单位应该是「**这次 dispatch 的工作量**」而不是「输出元素个数」，
         前者能同时表达设备的固定成本与带宽；
      ② 门槛要**按实测提交成本分档**（仓库里已有先例：`kquant_cooperative_columns`
         的按设备表），**不要按 `device_type` 一刀切**——Apple Silicon 的核显很快，
         而 Intel 核显（MTL）不是；
      ③ 在「设备比 CPU 慢且没有交叉点」的那一档上，`--compute auto` 的诚实答案是
         **这类投影不上设备**，而不是给一个更大的门槛。
      ⇒ 探针留在仓库里当尺子（每个设备族自己量一遍）：
      `cargo test --profile release-fast --features vulkan --lib
      ops::kernel::vulkan::tests::the_auto_threshold_crossover -- --ignored --nocapture`。
      **没做**：改规则（需要有权重的机器做端到端验收）、按设备分档的表。
- [ ] **复核 Q4_K/Q5_K 协作 kernel 的共享 decode 路径**。为一次提交处理所有选定专家，
      push constants 由 22 个 `u32` 扩为 26 个，使用共享 pipeline layout 的 128 字节中的 104 字节。
      常规单 token decode 由同一 recorder 写 26 个字，新增的专家字段清零。还需在真实 Q4_K/Q5_K
      权重上跨旧模型和设备测数值及单 token 延迟，再评估是否沿用同一协作 kernel。
      [契约和测试](../../tools/oracle/minicpm5_moe/validation.md#host-vulkan)
- [ ] **复核低位量化 `Prepared` 的 Vulkan 分发**。MiniCPM5 显式为 Q1_0、Q2_K、Q3_K 和 IQ 权重
      启用此路径，其他调用方仍使用原设备资格判定。已有 MoltenVK 算子夹具和 MiniCPM5 Q2_K
      整模短样例，后者的全词表误差超限。还缺跨设备的真实模型数值和性能对照，尤其是 Q2_K 的
      prefill/decode 形状下是否适合由 Auto 上设备。[覆盖范围](../../tools/oracle/minicpm5_moe/validation.md#host-vulkan)
- [ ] **三条「设备路径比 CPU 慢」的修复一起放到大算力机器上做** — 2026-12-13
      归并。Idol（设备路径比无复核的旧 head 慢 47%，复核发起 5.10 亿次 `dot_f32`
      调用、算术量只占 6.44%，且在 14 次 aarch64 + NVIDIA 与 1,273 次 AMD 提交里
      **一次都没判定过** ⇒ 它是掩码不是验证）、Audio8 的 fused layer（每层 8 次
      submit，32K 次提交的固定开销主导，GPU 13.5 s 反而慢过 CPU 的 10.5 s）、
      YuE2 的 AR/NAR（AR 逐 token 一次 lm_head，rows=1 的 GEMV 设备 ~70 ms 对 CPU
      ~8 ms）。**三者是同一个病**：设备路径里的 host 侧开销（每次投影一次 submit、
      每次投影一次 CPU 复核、host↔device 往返）把 GPU 的优势吃掉了。
      **为什么放到大算力机器上做**：这三条的验收都要长时运行——Idol 一步 32768 高斯
      就要 148–218 s、Audio8 是 36 层 × 116 步、YuE2 的整链 277.9 s 对 CPU 315.6 s
      ——而且「GPU 比 CPU 慢」这个结论只有在**弱 CPU + 强 GPU** 的组合上才最明显，
      也就是 GPU 云实例。本机是 13700K + 3060 Ti，CPU 不弱，量出来的差距会小得多，
      改完也验不出收益。**⇒ 先记着，等有那台机器时一起做**（三条都会改共享层
      `BatchedLinearRuntime`/`LinearExecutor`，一起做比分开做省事）。
      参考：FLUNG 的设备图是同一类问题的另一种形状（34 层录进一条 command buffer，
      64 步 258.6 s → 60.9 s），它的经验（per-op submit 的固定开销、设备侧要贴着
      dp4a 速率上限）见 [`docs/develop/FLUNG_GPU_GRAPH.md`](../develop/FLUNG_GPU_GRAPH.md)。

- [ ] **Iris 的默认画布窗口淘汰、长交互会话数值对照与非方形参考图仍未覆盖** — 2026-12-09
      从上一条拆出。上一条覆盖的是「固定输入的短 rollout 数值对照、请求处理与传输」，
      以下三项是它明确留下的边界（见 `tools/oracle/abot_world_iris/validation.md` 的
      「Boundaries」一节）：
      * **窗口淘汰只在 64 × 32 覆盖过**：九 block 夹具（28 latent，block 6 起触发 21-latent
      窗口淘汰）在第二台主机的 64 × 32 画布上 366/366 通过，但默认画布（440 倍 latent token）
      的淘汰路径没有跑过；
      * **长交互会话只有性能与内存，没有数值对照**：30 block（361 帧）只验证了缓存有界
      （峰值 RSS 21 027 248 → 21 031 940 kB）与墙钟线性，参考脚本只到 9 block，所以会话
      后半段的数值没有任何参考可比；
      * **非方形参考图未覆盖**：输入采样只覆盖了三种字形与「首帧长宽比与画布不同」，
      参考图本身不是方形的情况没测过。
      选项：① 用 9 block 夹具在默认画布上跑一次窗口淘汰对照（参考侧要先扩到默认画布，
      单次约 15 min）；② 把参考脚本的 block 上限扩到 30（共享噪声要按 block 数给条目），
      再做一次 30 block 的数值对照；③ 补一个非方形参考图的采样对照。

- [ ] **复用 Unlimited-SVG 服务的视觉位置表** — 启动时的 `Model::load` 会完整校验
      `Vision` 和 `Decoder`，请求处理时会重新构建两者。2048px 路径每次重新插值 SAM 和
      CLIP 的绝对位置表，原始 SAM F32 表和两张放大表合计约 64 MiB 的分配，另有插值临时缓冲。
      让模型持有已计算的位置表并保留启动校验。用连续请求分别测位置表构建和 Vulkan 权重上传。
- [ ] **ZDTaichu5.0 视觉塔上 GPU（先打通能力，再做计算优化）** — **第一步已完成（2026-11-05）**：
      塔的矩阵权重改走 `Weight`（保持 GGUF 的 BF16、零拷贝借映射字节，不再反量化成 F32：
      匿名内存 3.3GB→无副本），matmul 先试 `try_vulkan_rows` 再回落共享 kernel → 视觉塔
      （RADIO v4-H）的投影现在**能在设备上跑**，CPU↔设备相对差 ~5e-7。
      验收判据（同一 llama.cpp 参考下 GPU relative L2 ≤ 0.001，CPU↔GPU 相对差 ≤ 1e-3）已达成：
      设备 0.00035911 / 0.00470339 / 0.00147061，CPU 侧数值不变（0.00035960 / 0.00470345 /
      0.00147076，与改动前差 ~1e-7）。
      改动前的现状（留档）：**文本塔**能上 Vulkan，**视觉塔恒在 CPU** ——
      `src/models/zdt/vision/` 把权重读成裸 `Vec<f32>`（`load_f32_tensor` 全部反量化）再用
      `crate::ops::dot_f32` 逐元素算，结构上没有设备路径；CLI 报 `backend=partial mode=mmproj`，
      HTTP 直接拒绝（`--compute vulkan` + `--mmproj` → "full Vulkan runtime supports text
      input only"）。
      实测（aarch64，Q4_K_M 文本 + BF16 mmproj）：**视觉投影**（单独计时）
      CPU 36.93s → 设备 27.62s；文本 40 步 decode CPU 13.5 t/s、Vulkan 6.6 t/s。
      ⚠ 旧记录里"图像 1 token 的 prefill CPU 7.94s / Vulkan 23.03s（视觉塔独占大头）"是
      **误归因**：CLI 报的 `prefill=` 只含文本 prefill，**不含视觉编码**，视觉塔的耗时当时
      没被计入（所以数字看着比实际小一个量级）。
      **第二步（再优化）仍在**：dispatch 开销、批量、权重常驻与上传、文本塔 GPU 效率；
      本机 GPU 对 9B 文本塔慢 2 倍，GPU 的真正收益在批量与长上下文。
      顺带：改用 `Weight` 后 `qwen3::vision::matmul_f32_weight` 已退回私有。
      **第二步（优化）仍在，且第一步不是"激活常驻"**：trace 把 27.6s 全部解释掉了 ——
      `GpuLinear` 的 runtime 缓存按**权重指针**分桶（`src/ops/kernel/vulkan.rs`），每个权重
      都要新建一次 runtime，实测 **213ms/次 × 131 个权重 = 27.9s**（≈100%）；fence 只有
      2.5ms × 229 = 0.57s，host↔device 传输 2.7GB ≈ 30ms，都不是瓶颈。
      塔的权重只有约 6 种形状 → 把缓存键改成 `(format, n_in, n_out, tile_rows)` 共享，
      创建次数从 131 降到个位数，预期 27.6s → ~2s。详见 **TODO-049**。之后才轮到 fence 批处理
      （`BatchedLinearRuntime::with_output_slots` + `matmul_rows_group` 已支持一层的多个 matmul
      进一个 command buffer）与激活常驻。另外本机 GPU 对 9B 文本塔反而慢 2 倍
      （dispatch 开销占比高），批量/长上下文才是 GPU 的强项。
      ⚠ **2026-12-18 更正（TODO-049 审阅）**：上面这组数是**那台 aarch64 统一内存主机特有的**，
      不是代码的性质 —— 同形状的 runtime 在独显上只要 **~0.27ms/次**（131 个权重 ≈ 35ms），
      而且那 213ms 里**不含管线编译**（算子管线每设备编译一次，2026-10-27 起就共享了）。
      所以「只快 25%」与「27.6s → ~2s」都不能外推到别的机器；真正的修复方案与复测清单见
      **TODO-049**。
- [ ] **讨论：MemoryArena 与 BlockAllocator 组合**
- [ ] **讨论：GPU 后端架构设计** — Vulkan / wgpu / CUDA 等多后端抽象
- [ ] **讨论：SIMD 扩展路线** — 当前 AVX2+FMA、NEON，以及已接线的 AVX-512F/BW/FMA zmm matmul 与 Q8_0 AVX-512 VNNI（2026-12-29，见 COMPLETED_NOTES §4.82；Q4_K/Q5_K 的 zmm VNNI 实测 0.81× 反而更慢，未接线，见 §4.83）。后续可考虑 AVX-VNNI-INT8 (`vpdpbssd`，待 `avxvnniint8` 机器)、ARM SVE
- [ ] **GLiNER 特性层补齐** — 12 个模型已 byte-exact，但用户可见**特性**未齐。
      详细清单、划界标准（模型家族特性 vs 框架层）、以及本轮抓到的三个真 bug
      见 [`GLINER_ADAPT_PLAN.md`](GLINER_ADAPT_PLAN.md) 的「特性层待办」一节。
      当前半成品：F-1 `choices` 解码侧（prefix 已进 prompt 流但无人消费，**优先收尾**）、
      F-2 `entity_attributes`（两套机制、零 ground truth）、
      F-3 长文本 `*_long` chunk+merge、F-4 relation 4 阶段 dedup。
- [ ] **讨论：两套线程调度统一** — ComputePool vs rayon。暂不统一（LLM 热路径不应轻易改动）
- [ ] **LFM3 的 GPU 路径只搬了 matmul，剩余算子占 CPU 解码时间 18%** — 详见
      [TODO-045](#todo-045-lfm3-的-gpu-路径只搬了-matmul剩余算子占-cpu-时间-18集显上-auto-比-cpu-慢-84925)。
      现状：GPU 只做线性投影，attention / shortconv / KV 留在 host。测算表明投影占 CPU
      解码约 82%，其余算子合计仅 18%，所以**在集显上继续搬算子没有收益**（实测 Auto
      输出与 CPU 逐字节相同，却慢 8.4–9.25×，瓶颈是权重过内存总线）。真要做应在独显上
      做，优先滑窗 attention、q/k norm+RoPE 合并、RMSNorm 融合、sigmoid head gate，
      shortconv 最后。
- [ ] **Q8_0 与 Q8_K 量化路径按需量化（消除冗余计算，保留两份 buffer）** — dispatch 按 layer 权重格式，省一次量化 pass
- [ ] **Qwen3.5：借用权重与 FFN gate/up 输入量化复用的取舍** — 中期重构，不阻塞局部 FFN 优化
- [ ] **SIMD 守卫的不变式只查了一半：117 个调用点的门在上一层** ——
      `scripts/simd_guard_audit.py`（COMPLETED_NOTES §4.123）把「守卫必须覆盖被调函数
      声明的扩展、且门必须是运行期的」变成 CI 的一档门 ⇒ 它查的是**调用点前面那道门
      看得见**的情况（现在 137 个调用点逐个核过）。**还有 117 个调用点看不见**：那是
      「薄包装」形状——包装函数自己没门，门在**它的调用点**
      （`unsafe fn` 中间层，例：`models/voxlock/signal.rs` 的 `matmul_nt_packed_panel`）。
      ⇒ ⇒ 脚本要跟调用图才能核，**而脚本读的是源码文本，没有调用图** ⇒ ⇒ 这 117 个
      调用点现在只被**计数**（脚本会把数字印出来），不判失败。
      **还差**：把这 117 个也纳入检查。两条路：① 脚本做一层**调用图**（从被调函数反查
      它的调用者，再看那个调用者前面有没有门）——能覆盖「一层」，但包装再套一层就又
      看不见了；② **改代码的形状**：让每个中间层 `unsafe fn` **自己带上
      `#[target_feature]`**（与它调用的内核一样）⇒ 那样「上一层有没有门」就变成
      「这一层有没有门」，脚本能查 ⇒ ⇒ 但**加 `#[target_feature]` 会放开编译器用那些
      扩展**（FMA 收缩、向量化 ⇒ **数值会变**）⇒ ⇒ 走这条要重跑受影响的 oracle。
      **要做什么**：先按①做（不改代码、不动数值）⇒ 把 117 降到 0 或者把剩下的列成
      清单 ⇒ 再决定要不要走②。
- [ ] **发布没有流程：没有 tag、没有 publish 的 CI、没有 release notes 的落点** ——
      0.1.0（2026-12-31）是**手工** `cargo publish` 上去的，仓库**一个 tag 都没有**，
      没有 `RELEASING.md`，CI 里也没有 publish 这一档。「谁有 crates.io token、
      什么时候发、版本号怎么写、tag 怎么打」只存在于一个人的脑子里，结果就是下游
      拿不到修复：0.1.0 里不含两个 SIGILL 修复（见 COMPLETED_NOTES §4.122/§4.123）。
      0.1.1 的版本号与 MSRV 声明已经改好，**但发布本身仍然要一个持有 crates.io
      token 的人手工执行**，所以这条还没结。
      **要做什么**：写一份 `RELEASING.md`（checklist：改版本号 → `cargo publish
      --dry-run` → `cargo publish` → 记下这一版对应哪个 commit → 发 GitHub release）；
      CI 加一档「准备发布」（`cargo publish --dry-run`，不需要 token）；release notes
      的落点定成 GitHub release body（仓库没有 CHANGELOG.md，细节已经在
      `COMPLETED_NOTES.md` 里）。
      **tag 暂缓**：0.x 阶段不打 tag（API 还没稳，打出来的 tag 也只是「某个不确定的
      快照」），所以「这一版对应哪个 commit」得靠文档记下来，而不是靠 tag。
      （crates.io 上 **0.1.1 这个版本号一旦用过就废了**——yank 也不行——所以后面再有
      修复只能发 0.1.2，不要指望重发同一个版本号。）
- [ ] **`KvFormat::Auto`：让 crate 自己按 CPU 能力选 KV 精度** ——
      #548 的第 5 条建议（可选）。现在 `KvFormat` 只有 `F32`（默认）与 `F16`
      （`src/core/scratchpad.rs`），**下游要选对精度得自己判断这台机器有没有半精度**
      ⇒ ⇒ 而这个坑正是「忘了判断」造成的：有人把 `with_kv_format(KvFormat::F16)` 写死，
      就撞上 aarch64 上的 SIGILL（那条路已经修好，见 COMPLETED_NOTES §4.122）。
      修完运行期探测后，`rust_model_inference::cpu_has_fp16()` 已经是现成的答案，
      但**crate 自己决定更彻底**：下游不可能忘记判断。
      **代价**：`KvFormat` 到处用（`KvCache` / `KvCacheF16` / `KvCacheF32` 与各模型的分发），
      给它加变体 `Auto` 是**公开 API 的破坏性改动**（下游的穷举 `match` 会编译不过）
      ⇒ ⇒ 更稳的形态是**不动现有变体**，另加一个解析函数（如
      `KvFormat::for_this_cpu()`，或 `KvFormat::Auto` 只在构造 `RuntimeOptions` 时解析成
      `F32`/`F16` 存起来）。
      **要做什么**：定 API 形态 ⇒ 解析一次、后续仍是具体格式 ⇒ 补「无 FP16 的机器上选
      F32」的单测（可用注入的探测结果写，不依赖真机）⇒ 文档写清判据与默认值。
- [ ] **没有 dotprod 的 ARM CPU 上，Q8_0 比 Q4_K_M 快** ——
      #548 的补充观察（Kirin 970 实测，同机器、同线程数、同 prompt、Qwen3-0.6B）：
      Q4_K_M **1.35 t/s**、**Q8_0 4.3 t/s**、Q4_0 1.9–2.5 t/s ⇒ ⇒ **位宽只影响带宽**
      （解码时每 token 要读一遍整个权重矩阵），**「内核有没有向量化」影响更多**：
      k-quant 与 Q4_0 在没有 dotprod 时整个掉回**纯标量**
      （`vec_dot_q4k_q8k` → `vec_dot_q4k_q8k_scalar`；Q4_0 → `matmul_q4_0_scalar_range`），
      只有 Q8_0 还留着 NEON 路径（`matmul_q8_0_vs_q8_0_neon`）。
      **还差**：这是**一台机器**上的数 ⇒ 「手机上该选哪个量化」的建议要写进 README 之前，
      得在**更多**没有 dotprod 的 ARM CPU 上复核（NEON 宽度、线程数、上下文长度都可能改比值）。
      **要做什么**：找 2–3 台没有 dotprod 的 ARM 机器（手机 / 树莓派 4 / 旧手机）复测
      Q4_K_M / Q5_K / Q6_K / Q8_0 / Q4_0 的 t/s ⇒ 结论站得住就写进 README 的「选量化方案」
      一节。⚠ `list_models` 那个端点只回**当前加载的模型**（`id` / `owned_by`，没有
      description 字段），所以「按 CPU 特性给不同推荐」落不到它身上。
### K-quant multi-row tile（vec_dot_q4k_q8k_avx2 / vec_dot_q6k_q8k_avx2）

目标：Q4_K_M 从 ~76 t/s → 120-150 t/s。详见 TODO-001 关联。

> **2026-12-29 探针结论（不接线）**：Q4_K/Q5_K × Q8_K 的 AVX-512 zmm VNNI 内核与 AVX2
> 逐位一致，但本机所有形状、tok=1 与 tok=8 都是 0.81-0.82×（更慢），因此未接线、也不再
> 给 Q6_K/Q2_K/Q3_K 铺 zmm 内核；详情与数据见 COMPLETED_NOTES §4.83。剩余路线是这里
> 的 multi-row tile（共享 q8 载入，对 AVX2 同样有效）。

### BitNet `I2_S` GGML type 的 provenance 与上游兼容性

`GGMLType::I2_S = 36` 和 `general.file_type = 40` (LLAMA_FTYPE_MOSTLY_I2_S) **不是上游
ggml-org/llama.cpp 的一部分**——它们是 `microsoft/BitNet` 私有 fork 在 `ggml.h` 中加的扩展，
转换脚本 `utils/convert-hf-to-gguf-bitnet.py` 用 `gguf.GGMLQuantizationType.I2_S`。后果：

- 这两种 BitNet GGUF **只能**在 BitNet-patched llama.cpp / `microsoft/BitNet` build / 本仓库 (`I2_S` 已注册) 里
  跑，stock `llama.cpp`、`ollama`、`koboldcpp` 等社区 GGML 引擎会在加载时报
  "unknown tensor type" 直接 abort。
- 跨生态分发 BitNet 模型时需要在 README / GGUF 描述里明确这一点，避免用户误以为
  `ollama run bitnet-embedding-0.6b` 能跑（实际上 GGUF 类型会被拒）。
- 长期：上游 PR 把 `I2_S` 合并进 ggml-org/ggml（需要 bitnet.cpp 团队与 ggml 维护者协调），
  或者在 GGUF 规范里加一个 `quantization_version` 字段，让 stock llama.cpp 把
  `file_type=40 + GGMLType=36` 解释成 "需要 BitNet-patched build" 错误并清晰报错。

当前会话的处理：commit message + `src/core/tensor.rs::GGMLType::I2_S = 36` 旁的注释明确写了
"Microsoft BitNet b1.58 I2_S extension; not upstream ggml"。`docs/usage/bitnet_embedding.md` 第一节
"已下载并验证的 GGUF" 提示兼容性受限。**没有自动对齐上游的工作；等上游 merge 或社区分流后再调整。**


- [ ] **严格 Vulkan 抓不到「投影静默回落 CPU」** — `--compute vulkan` 的语义是
      「请求真的在设备上」。共享投影器在若干情况下静默回落 CPU 且**不**把设备标记为
      故障：输出元素数小于 `RUST_GPU_MIN_OUTPUTS`（默认 16K）时、`RUST_GPU_MAX_ROWS`
      限流时、形状检查失败时。请求结束时的严格档检查只看「设备是否因队列故障被禁用」，
      抓不到这些 → 一次 `--compute vulkan` 请求可能全在 CPU 上跑完仍返回 200。
      「设备根本不存在」已由 `configure_cli()` 的前置检查挡住（实测两种情形都成立）；
      还没覆盖的是「设备在，但投影因形状或阈值回落」。
      这是**语义决策而非 bug**：把回落升级成错误，等于承诺严格档的每次投影都在设备上，
      而小投影留在 CPU 正是当前设计意图。
      详见 [TODO-066](#todo-066-严格-vulkan-抓不到投影静默回落-cpu)。
- [ ] **Vulkan 的每次 dispatch 后面都跟一次全屏障，实测每次约 9～23 µs** —
      `src/vulkan/ops.rs` 的 `record_linear_dispatch` 在每个 dispatch 之后无条件插
      一次 `compute_barrier`（`SHADER_WRITE → SHADER_READ|SHADER_WRITE`，compute→compute
      的全局屏障）。**这是共享层的策略，不是某个模型的问题**：每个走 Vulkan 的模型都
      按自己的 dispatch 数付这笔钱。
      PiVo 上实测（2026-12-09，Intel Core Ultra 5 125H + MTL 核显）：编码器的 67 次
      dispatch 在 1 token 时要 **1.56 ms**（≈23 µs/次）；把屏障临时去掉后同样的
      67 次 dispatch 只要 **0.98 ms** —— 屏障占固定开销的一半。屏障的成本**随工作集
      变大而变大**：21 token 时省 1.20 ms、400 token 时省 2.88 ms。
      换一块独显再测一次（2026-12-10，Intel Core i7-13700K + RTX 3060 Ti 8 GB）：
      同样的 67 次 dispatch 在 1 token 时要 **0.69 ms**（≈10 µs/次）—— 落在本条目
      记的 9～23 µs 区间的低端，**说明这不是核显特有的**，独立显卡也有这笔钱，只是
      便宜一半。宿主的边际成本两台机器几乎一样（0.113 vs 0.108 ms/token），而设备的
      边际成本从 0.050 掉到 **0.009 ms/token**（好 12×），交叉点从 ~70 token 提前到
      ~7 token ⇒ 屏障的开销虽然绝对值小了，在独显上占固定开销的比例反而更大。
      详见 [`tools/oracle/pivo/validation.md`](../../tools/oracle/pivo/validation.md)
      的「The same measurement on a discrete GPU」。
      规模参考：Qwen3.5-0.8B 在 Vulkan 上**每个 decode token 记录 230 次 dispatch**
      （`RUST_GPU_DISPATCH_TRACE=1` 实测，24 层），按 23 µs 算是 5.3 ms/token。
      **2026-12-10 跨模型实测（独显，RTX 3060 Ti 8 GB）**：Qwen3-0.6B-Q8_0
      （28 层）`--compute vulkan --kv-cache f16 --temp 0`，固定 100 token 的生成，
      临时把 `record_linear_dispatch` 的屏障去掉（结果会错，只量时间）：

      | | 100 token 墙钟 | 每 token |
      |---|---|---|
      | 有屏障 | 2151 ms（3 次最快） | 21.5 ms |
      | 无屏障 | 1638 ms | 16.4 ms |

      **屏障占设备解码时间的 24%**（5.1 ms/token）。按 28 层约 230 次 dispatch/token
      算，**每次 dispatch 约 22 µs** —— 落在本条目记的 9～23 µs 区间内，
      **说明这不是核显特有的**，独立显卡上同样要付。Qwen3-0.6B 是纯逐 token 解码，
      模型的算术很小，所以这 24% 几乎全额暴露出来；大模型上同样的 dispatch 数会被
      算术盖住一部分。
      选项：① 把屏障按依赖收窄（PiVo 的依赖链是显式的：q/k/v 三个彼此独立、
      gate/up 彼此独立，可以合成一次 dispatch 或至少省掉中间的屏障）；
      ② 换成 execution barrier + 精确的 access scope，而不是全局屏障；
      ③ ~~先在别的模型上量一遍，确认这不是核显特有的~~ —— **2026-12-10 已做**
      （上面的 Qwen3-0.6B 跨模型实测）。
      **风险**：屏障不能整体删 —— 实测去掉后结果会错（端到端从 1.009× 变成 1.431×，
      帧数分叉），所以只能按依赖关系收窄。

      #### 2026-12-14 实测结案：② 的收益是零，屏障的贵处在**排空**本身

      宿主侧 vs 设备侧分开量（`TokenCommands::barrier` 加了 host 计时，
      `[GPU-BARRIER] count=… host_avg=…us` 随 dispatch trace 一起打印）：

      | | 每个屏障 | 每 token |
      |---|---|---|
      | 宿主侧（驱动里的 `cmd_pipeline_barrier` 调用） | **0.21 µs** | 0.107 ms（507 次屏障） |
      | 设备侧（差值） | **≈5.2 µs** | ≈2.6 ms（占 15.1 ms GPU 时间的 17%） |

      屏障数比 dispatch trace 显示的多得多：**trace 只数线性 dispatch**，
      非线性的（norm / rope / kv 写 / scores / softmax / values / add / silu）
      不进计数器。Qwen3-0.6B 的 decode 每 token 是 **507 次屏障**
      （113 次 Q8_0 量化 + 112 次投影 + 280 次非线性 + 2 次 head）。

      **收窄范围没有用**：把全局 `vk::MemoryBarrier` 换成覆盖 arena 地址范围的
      `vk::BufferMemoryBarrier`（dst=SHADER_READ、`BY_REGION`），实测每 dispatch
      **11.23 µs → 11.52 µs**（噪声范围内，甚至更慢）。原因是结构性的：计算着色器
      只写 arena（权重由主机写、由 host barrier 排），所以「收窄到 arena」覆盖的
      写集合与全局屏障**完全相同**，区别只剩驱动实现 —— 而驱动的代价是**排空**
      （等前一个 dispatch 的全部 workgroup 退休），不是内存范围。端到端也是：
      global 54.5/55.0/55.0 t/s vs arena 55.7/55.3/54.5 t/s（噪声）。

      逐条依赖边也检查过：Qwen3 每层的 dispatch 链
      （norm → 量化 → 投影 → rope → kv 写 → scores → softmax → values →
      量化 → 投影 → add → norm → 量化 → gate/up → silu → 量化 → down → add）
      **每一对相邻 dispatch 都是一条真实依赖边**（scores 读的是 kv 写刚写的
      KV cache，values 读的是 softmax 刚写的 scores），而且 q/k/v 与 gate/up
      已经是 Grouped（各一次 dispatch）⇒ **① 对 Qwen3 也是零**。

      ⇒ **这条的收益上限是 17% 的 GPU 时间（≈10% 的 token）**，而且只能靠
      **减少 dispatch 数**拿到（融合算子），不能靠改屏障的形态拿到。
      剩下的 dispatch 数问题记在下面那条。

      **留下的仪器**（都是测量工具，默认行为不变）：
      `BarrierForm`（global / arena / none，`RMI_VULKAN_BARRIER` 选，none 会打印
      一行「结果会错」的告警）、`[GPU-BARRIER]` 计数与 host 计时、
      `vulkan_barrier_forms_cost_per_dispatch` 探针（三个形态各量一遍，
      在 `src/vulkan/ops.rs` 的测试里）。arena 形态虽然不更快，但它是**正确的**：
      `RMI_VULKAN_BARRIER=arena` 下 `RMI_MODEL_CONTRACT=1` 连跑 20 次，
      每次都与 CPU **逐位一致**（0/20 分叉）—— 这同时证明了「计算着色器只写
      arena」这个前提。

      #### 2026-12-31 复测（本机 Intel 核显 + lavapipe）：那条结论**没有在核显上复现**，
      而「arena 形态」在 main 上**已经不再满足前提**

      用仓库留下的仪器复测（`vulkan_barrier_forms_cost_per_dispatch`：256 次独立
      dispatch × 3 种形态 × 3 轮取最快，**µs/dispatch**）：

      | 形状 | global | arena | none | global−none | arena−none |
      |---|---:|---:|---:|---:|---:|
      | 1024×1024 | 60.24 | 54.00 | 36.16 | **24.08** | 6.24 |
      | 1024×3072 | 128.07 | 123.69 | 97.78 | **30.28** | 4.38 |
      | 3072×1024 | 136.29 | 127.50 | 94.82 | **41.47** | 8.79 |
      | 1024×4096 | 157.75 | 157.50 | 131.46 | **26.29** | 0.25 |

      （Intel Core Ultra 5 125H + MTL 核显）⇒ **在这台机器上收窄到 arena 形态是便宜的**：
      屏障代价从 24～41 µs/dispatch 降到 0.25～8.79 µs/dispatch ⇒ 2026-12-14 那条
      「收窄没有用」的结论**没有在这台机器上复现**（那次量的是 PiVo / Qwen3 的端到端，
      驱动与版本都不同）。同一探针在 lavapipe 上三个形态的差**全是噪声**
      （−460～+80 µs/dispatch）⇒ 软件光栅化下屏障根本不是成本项。

      **但 arena 形态现在不能直接切成默认**：它的前提是「计算着色器只写 arena」。
      main 上这条前提**已经不成立** —— F16 的 KV 缓存已按层挪出 arena
      （`ExternalKvCache` / `kv_write_external.comp` 写的是独立缓冲）⇒ 只覆盖 arena
      的屏障**排不到**那些写 ⇒ 直接切默认会引入竞态。

      **下一步（两条）**：
      ① **按真实写集合做 scoped barrier**：屏障覆盖「arena + 设备写的其它缓冲」
      （外部 KV 等），而不是只有 arena ⇒ 共享层要维护一份「设备写过哪些缓冲」的清单；
      ② **端到端逐位验证**：这条改动必须证明结果**逐位不变**
      （`RMI_MODEL_CONTRACT=1` 连跑 × 20 与 CPU 比）⇒ **需要有权重的机器**，
      本机做不了。
      ⇒ 在这两条落地之前**默认仍是 global**；仪器（`BarrierForm`、`[GPU-BARRIER]`
      计数与 host 计时、这个探针）**已接进 CI 的 vulkan job**（lavapipe）——
      这笔钱唯一的守门方式是**每个设备族都量一遍**。

      关联：`src/vulkan/ops.rs::record_linear_dispatch`、
      `src/vulkan.rs::compute_barrier`、
      `src/models/pivo/tests.rs::device_encoder_cost`、
      [`tools/oracle/pivo/validation.md`](../../tools/oracle/pivo/validation.md)。
- [ ] **Qwen3 的设备 decode 只跑到显存的 10%** — 2026-12-14 实测：每 token 要读
      468 MB 的 Q8_0 权重，GPU 用 15.1 ms ⇒ **31 GB/s**（这张卡能到 ~300 GB/s）。
      同一个投影核，**输出越宽字节率越差**：1024×1024 是 214 GB/s，1024×4096
      （QKV）只有 12 GB/s —— 差 18 倍；QKV 那一次就是 15.1 ms 里的 68%。
      屏障不是原因（宽投影开不开屏障一样慢）。详见
      [TODO-149](#todo-149-qwen3-的设备-decode-只跑到显存的-10--q8_0-投影核在宽输出上塌了)。
- [ ] **BitNet I2_S 的 GPU 路径（W1.58A8 契约）** — I2_S 是量化格式，但走 BitNet
      自己的 per-token absmax BitLinear 前向，不是共享的 Q8_0/Q8_K prepared 契约；
      通用 I2_S kernel 是 noop，BitNet trunk 目前 CPU-only、没有 `ComputePolicy`/
      Vulkan 上下文。要做得补 shader + `BitLinearGpu` + 入口透传，端到端还缺真实
      BitNet 权重。Trellis 不在此列：`record_trellis` 已经是 F32 输入的专用设备
      路径。详见 [TODO-089](#todo-089-bitnet-i2_s-的-gpu-路径w158a8-契约---未做)。

- [ ] **TODO-026：满负载下的 flaky —— 根因定位到了一半，集成测试已进 CI** —
      **2026-12-13：一半结案，一半仍开放。** 原条目记的是「同一个未改动的提交，重复跑
      全量 `cargo test --lib --features vulkan`，失败集合每轮都变；两个测试单独跑 13/13
      全过，只在全量并行时偶发」，五步待办里的第二步（定位根因）悬了两个月。
      **找到的根因是「GPU 请求是进程级的」**：2026-10-13 当时的 `src/ops/float.rs` 里
      `gpu_requested()` 与 `get_vulkan_context()` 读**同一个进程级 flag**
      `GPU_ENABLED`，而 `enable_gpu()` 是任何 GPU 测试都会调的公共入口 ⇒
      **邻居开了 GPU，同进程里所有并发跑的测试的 matmul 都改走设备** ⇒
      **CPU 逐位平价测试拿设备数值和 CPU 参考值比**；谁失败由调度决定
      ⇒ 「失败集合每轮都变」，隔离跑时没有邻居开 GPU ⇒ 「单独跑必过」。
      **但这条机制只解释了记录在案的两个里的一个**：
      - `models::qwen3::trunk::tests::qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries`
        —— **成立**。2026-10-13 当时的 prefill **没有 CPU 作用域**
        （`self.compute_policy.cpu_scope()` 是 `9ddf79f1`，**2026-10-21** 才加的，
        `src/models/qwen3/trunk/prefill.rs:172`），而 Q8_0 投影走
        `qtensor_owned.rs` 的 `matmul_q8_0_quantized_parallel_rows`（带设备分支）
        ⇒ 邻居开 GPU 就会把 prefill 送上设备 ⇒ 「batch=1 与 batch=N 逐位相同」这条
        **CPU** 契约不成立。#313 当时的 TODO 条目也点名过它。
      - `models::dots::vocoder::tests::q8_convolution_matches_scalar_layout_bias_stride_dilation_and_batch_tail`
        —— **实测证伪** ❌。设备路径**确实通到**（五层委派：
        `src/ops/kernel/mod.rs:530-531` → `src/ops/kernel/trait_.rs:255-280` →
        `:137-152` → `src/ops/kernel/q8_0/mod.rs:44-66` →
        `src/ops/kernel/q8_0/parallel.rs:43-88`；实测打出
        `[GPU] dispatch #N n_in=32 n_out=3`），**但结果与 CPU 逐位相同**
        （201 个元素 **0 个不同**）—— 因为那个 fixture 被刻意做成**可精确表示**
        （激活是整数、权重是小整数 × scale）⇒ 累加顺序不影响结果。该 fixture 自
        **2026-09-09** 起未改 ⇒ 当时同样成立 ⇒ **这个机制不可能让它失败**。
        ⇒ **它的成因仍然未知** —— 这就是本条剩下的全部内容。
      **修法（对已解释的那一半）**：`11fa565d`（#313，2026-12-06/07）两层隔离 ——
      ① lib 测试构建里 `enable_gpu()` 取进程级设备锁 `GPU_TEST_LOCK`（guard 存测试线程
      TLS）；② `cfg(test)` 下 `gpu_requested()` 改读**线程级** `GPU_ENABLED_TLS`，
      `ComputePool` 每次派发把发起线程的请求快照给 worker ⇒ **邻居开 GPU 不再传染**。
      回归测试两条：`src/ops/float.rs` 的 `gpu_request_is_scoped_to_the_test_thread`
      与 `compute_pool_copies_the_test_gpu_request_to_workers`。
      **验证**：2026-12-13 本机（x86_64 / 18 核 / 无独显，只有 Intel 核显与 lavapipe）
      `cargo test --locked --features vulkan --lib` 连跑 5 轮（每轮 ~160 s，
      2379 passed / 1 failed / 371 ignored），**失败集合逐轮完全相同**；
      两个记录在案的测试与两条回归测试 **5/5 轮全绿**。那唯一一条失败是
      `z_image::dit::gpu_interleaved_qk_norm_rope_…` —— 在 Intel 核显上它真跑了并差
      1 ULP，是**另一条**新问题（见下面那条），不是 flaky。CI 侧：vulkan job 里
      「全量 vulkan 套件」那一步是 2026-12-12 的 #367（`539d7ccf`）加的
      （`.github/workflows/ci.yml:558`），从那以后 **6 轮该 job 全绿**。
      其余四步：① 枚举结果是**空的**（空枚举 ≠ 没有 flaky）；④ CI 现在有 8 个 job，
      lib / bin / 集成 / examples / Python 全在跑；⑤「单轮全量回归不作回归判定」已写进
      [`OPTIMIZATION.md`](OPTIMIZATION.md)。完整记录与教训见
      [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.25。
      **下一步要什么**：一条**可复现**的样本 —— 或者一台当年的机器（48 核 + NVIDIA Ada Lovelace 架构机器）。
      本机（无独显）与 CI（lavapipe）都复现不出来；作者本机 2026-12-08 连跑 8 轮也没
      复现。⇒ 在拿到样本之前，这一条**不能算结案**。

      **2026-12-15 补充：CI 的 vulkan job 里有一条**在 main 上也反复红**的步骤** ——
      「Idol device attention agrees with the CPU kernel on Lavapipe」
      （`models::idol::gpu::tests::device_attention_agrees_with_the_cpu_kernel_on_the_idol_shapes`）。
      逐个 run 查（GitHub Actions API，`actions/runs?branch=main` + 每个 run 的 jobs）：

      | main 的提交 | run | 该步骤 |
      |---|---|---|
      | #389 `90d8406` | 49305632095 | **failure** |
      | #364 `d1e76ca` | 49243638810 | **failure** |
      | #371 `82a4051` | 49433990151 | **failure** |
      | #392 `c84f141` | 49437436677 | **failure** |
      | #393 `4d314ef` | 49452979953 | success |
      | #394 `e451414` | 49484642448 | success |
      | #395 `4cd6a66` | 49485598367 | success |

      ⇒ ⇒ **它在 main 上也红**，而且是**同一处**失败（该 job 后面的 17 步被跳过）⇒
      ⇒ **不是某条分支的锅**，是这条步骤在 lavapipe 上**时绿时红**。
      本机（x86_64 / lavapipe / 同一台机器）跑 CI 的那条命令
      （`cargo test --locked --features vulkan --lib models::idol::gpu::tests::device_attention_agrees_with_the_cpu_kernel_on_the_idol_shapes -- --ignored --test-threads=1`）
      ⇒ **2.52 s 通过**；CI 上同一步要 ~30 s ⇒ ⇒ **机器差异（CI runner 的 lavapipe 慢一个量级）**
      是最可能的来源，但**成因未定**。
      ⇒ **待做**：① 在 CI 上重跑该步骤，确认它会绿（绿 ⇒ 记为 flaky，红 ⇒ 要查它到底在比什么）；
      ② 本条 TODO 的「满负载下 flaky」的清单里**点名它**（之前没点名，所以第一次撞上的人
      会以为是自己那条分支的锅 —— 2026-12-15 的 #391 就是这样）。
      **需要复核**：
      - **需要在有独显的机器上复核 `dots::vocoder::tests::q8_convolution_…` 那次失败** ——
        本机（Intel 核显 + lavapipe，**无独显**）与 CI（lavapipe）都复现不出来；当年的
        环境是 **48 核 + NVIDIA Ada Lovelace 架构机器**。复核方式：在那台机器上对**未改动的提交**连跑
        `cargo test --locked --features vulkan --lib` ≥ 10 轮，逐轮记录失败集合，看那条
        测试是否复现。**在此之前，「它的成因未知」这条结论本身也只是「本机未复现」。**
      - **需要在有独显的机器上复核「qwen3 那条的解释」** —— 那条结论来自 **git 考古**
        （10-13 时 prefill 没有 `cpu_scope()`、Q8_0 投影有设备分支），**没有在真机上
        复现过它的失败**。复核方式：在有独显的机器上，分别对 `11fa565d^`（#313 之前）与
        `11fa565d`（#313 之后）跑
        `cargo test --locked --features vulkan --lib models::qwen3::trunk::tests::qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries`
        与全量套件各若干轮，看它在**旧代码上是否复现、在新代码上是否稳定**。

- [x] **Z-Image 的 Q/K norm 着色器统一之后，只在 Intel 核显与 lavapipe 上验过，
      需要在一台大算力机器上跑一遍 Z-Image** ——
      2026-12-31 把 `qk_norm_rope.comp` 与 `qk_norm_rope_interleaved.comp` 的 norm 体
      抽到共享的 `shaders/glsl/qk_norm_common.glsl`（interleaved 之前自己内联了倒数
      Newton），守卫改成 `16 × f32::EPSILON × pair_norm` 的容差（见
      [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.119）。
      **2026-01-01 在 NVIDIA 共享内存机器上复核完**（见 §4.120），三项待办都做了，另外**查出
      这条记录自己的两处错**：
      ① **吞吐**：共享实现里 `divide_finite_normal` 的 23 次整数移位循环**不是可忽略**
      ——生产形状（3840 行 × 30 heads）下每次 dispatch **3.060 ms**，换成硬件除法 +
      Newton 是 **2.504 ms**，慢 **21%**（端到端 < 0.3%，量不出来）。**已按本条的预案
      把它换掉**；换掉后精度不变（NVIDIA 仍逐位、lavapipe 仍 3.354 步），且整链成片
      与归一化前**逐字节相同**（md5 相同）⇒ 这次改动在成片层面行为零变化。
      ② **成片**：真权重下 Z-Image 整条链在 GPU 上跑通（40.7 s），与 CPU 参考（658 s）
      的成片 PSNR **30.87 dB**、luma 相关 0.9885（与别的主机记的 33.34 / 32.08 dB
      同量级）。
      ③ **别的设备**：NVIDIA 共享内存机器上两条守卫**逐位一致**（`worst 0.000`）。
      **顺带更正**：① 「lavapipe 上 0 位差」是错的 —— 实测 **3.354** 步（在 16 步窗口内，
      门仍然是真门）；② 根因不是 Intel 一家 —— **NVIDIA 的 `sqrt` 也不正确舍入**，
      llvmpipe 的才是 ⇒ ⇒ **没有任何倒数链能在所有设备上逐位**，16 步窗口是必需的。

- [ ] **共享音频塔的尾部语义改了 ⇒ 现有 Qwen3-ASR / Qwen3-Omni 的验收要重跑** ——
      Search-ASR（#355）把 qwen3a 音频塔的 mel 前端换成 Transformers Whisper 的
      trimmed 版本（丢最后一帧、`1e-10` floor），并让卷积之后**只投影有效 token**
      （`window_token_count`）⇒ **Qwen3-ASR-0.6B（`Verified`）与 Qwen3-Omni
      （`Supported`）在尾部不满的音频上数值都会变**。
      作者已在新语义上钉了测试（尾部 token 数、部分 chunk 只出有效行），oracle 只测了
      **新模型**的音频塔。
      同一个 PR 后来的 `475a687e` 又给**共享**的音频塔加了 Vulkan 路径（卷积/注意力/
      线性层）⇒ 现有两个模型在 `--compute auto` 下**也会走设备**，数值又多一条轴
      （同精度 CPU vs Vulkan 相对 RMSE ≈ 3.5e-5）。
      **前端**那条轴已经结掉（2027-01-01）：前端**按协议分派**，
      Qwen3-ASR-0.6B 的 mel 窗口与 main **逐字节相同** ⇒ §4.7 的验收记录继续有效。
      **剩下的是设备路径**：Qwen3-Omni 那一侧连说明都没有。
      **要做什么**：重跑这两个模型的**设备路径** oracle（真权重 + CLI/HTTP），
      把新旧数值记进 `tools/oracle/`；超容差就连标注一起改。详见 TODO-119。
- [ ] **共享音频塔的**设备路径**验收还没重跑** ——
      #355 之后前端已**按协议分派**（`AsrProtocol::mel_windows`）：
      Qwen3-ASR-0.6B 用上游 `Qwen3ASRFeatureExtractor` 那一版（与 main **逐字节
      相同**，§4.7 那条 2.7e-4 的验收记录继续有效），Search-ASR 用 trimmed 那一版
      ⇒ **前端**这条轴上的回归债已经结掉。
      但同一个 PR 给**共享**的音频塔加了 Vulkan 路径（卷积/注意力/线性层）
      ⇒ 现有两个模型在 `--compute auto` 下**也会走设备**，数值又多一条轴
      （同精度 CPU vs Vulkan 相对 RMSE ≈ 3.5e-5）。
      **要做什么**：重跑 Qwen3-ASR-0.6B 与 Qwen3-Omni 的**设备路径** oracle
      （真权重 + CLI/HTTP），把新旧数值记进 `tools/oracle/`；超容差就连标注一起改。
      详见 TODO-119。
- [ ] **Search-ASR 的 search 工具循环没实现** ——
      端到端那一半**已经补掉**（2027-01-01）：完整 63 GB 转换（Q8_0 主模型
      32.5 GB + 音频 mmproj）、30B CLI、HTTP 两个入口（与 CLI 逐字相同）、
      `--compute vulkan` 下音频塔走设备（答案与 CPU 逐字相同）——
      结果记在 `tools/oracle/search_asr/validation.md`。
      剩下的是**实现**：模型**会请求** web-search 工具，循环却没实现
      （`asr/model.rs` 直接返回「the search tool loop is not implemented」）
      ⇒ 一个叫 Search-ASR 的模型目前只能做**纯转写**（文档口径三处已经一致，
      欠的是实现）。
      **要做什么**：要么实现工具循环，要么把「只做转写」写进对外口径。详见 TODO-121。
- [ ] **aarch64 上 debug profile 跑全量 lib 测试会 abort 整个进程** ——
      仓库作者在 #355 的评审里报告（2026-12-16）：**aarch64 + debug profile** 跑全量
      lib 测试会因 **NEON 未对齐访问**把整个测试进程 abort 掉 ⇒ **后面那些真实失败
      全部看不到**；release-fast 正常。
      ⇒ 本地默认的 `cargo test`（test profile = debug）在这台机器上**不可用**：
      一次 abort 就抹掉整轮结果 ⇒ 「测试红了」与「测试崩了」分不清。
      CI 也**盖不住**：`ci-suite.sh` 用的是 `cargo test --locked`（**debug** profile），
      但它只跑在 x86 runner 上；aarch64 那档 job 是**交叉编译后在 qemu 上跑**
      `scripts/ci-aarch64-suite.sh` 的**过滤名单** ⇒ **aarch64 的全量 lib 测试在
      任何地方都没跑过**。
      **未验证**：本次审阅**没有复现**（debug profile 全量编译与运行成本高），也**没有
      定位到具体那一行**未对齐访问（`src/ops/kernel/f32/neon.rs` 的 `vld1q_f32` 与
      `src/ops/kernel/f16/neon.rs` 的权重加载都在候选名单里）。
      **要做什么**：① 复现并定位（拿到 abort 的栈）；② 改成 `read_unaligned` 或让
      偏移保证对齐；③ 或把 aarch64 的全量 lib 测试固定在 release-fast，并把它接进
      CI 的 aarch64 job（作者的建议是**另开 PR**）。详见 TODO-122。
- [ ] **波形输出模型的量化档没有可复核的验收判据，只能看「帧数 + RMS」** ——
      文本 LM 侧不缺判据（仓库有逐位 / 数值容差口径，ArkTTS 还有按格式分档的容差）；
      缺的是 **TTS 家族的「档位之间怎么排」**：这类模型的输出是波形，而帧数 / RMS /
      尾部能量**不是保真的单调读数**——AR + flow-matching 的输出对量化扰动是**混沌
      响应**，同机同日同二进制、单 prompt 单 seed 下，6-bit 的 Q6_K（每次 matmul 比
      4-bit 的 Q4_0 准 3.5 倍）反而比 Q4_0 更脏，帧数 29 / 26 / 45 / 50 跨档乱序
      （**不是 bug**，运行时已逐项验证正确；是 token 序列在 1–3 步内分叉后 utterance
      变成另一次抽样）。
      **代价**：档位推荐目前只有**单样本**支撑，下一个 TTS 或下一个量化格式会原样再
      踩一遍（「帧数最近就是保真最好」这个反直觉读数已被教训过一次）。
      **已做**：ASR 回读工具 `tools/oracle/breeze/asr_tier_check.py`（CER + 词间静音
      gap + 语音跨度）＋七档实测——CER 全 0（内容保真机器可复现确认），Q6_K 的
      gap 2.88s 把句末爆音自动抓了出来。
      **还差**：语料矩阵（≥5 prompt × ≥3 seed）、客观相似度（复用既有 PESQ/STOI）、
      AR token 一致率（需要 code 序列导出接口）、盲评 A/B、门槛值写进 `docs/usage/`。
      详见 TODO-136。

- [ ] **独显上的专家 offload 与 VRAM 装不下时的最后手段** ——
      专家暂存窗口（`ExpertWindow`）是显式 opt-in（`RMI_MINICPM5_EXPERT_WINDOW=1`，
      默认关闭）；独显上缺的是把 device-local arena 的窗口字节搬进去的传输路径
      （staging 镜像 + `vkCmdCopyBuffer`），以及按 VRAM 余量判断的用户侧指引。
      30B 级 MoE 在 F16 下专家几十 GB，24 GB 的卡装不下时仍会走
      `MiniCPM5 resident graph needs N bytes` 错误并退回 host scheduler。
      TODO-111 把窗口改成紧凑 `selected` slot 之后，footprint 从整层专家存储
      （30B 级 3.6 GB）降到 `selected × 一个专家`（225 MB）⇒ 前置已就绪。
      **要做什么**：① 独显舞台传输路径；② 手动/用户侧 VRAM 判据与提示；③ 明确
      每层每 token 从 mmap 读专家再拷进窗口比常驻 VRAM 慢一个数量级以上，是最后手段。
      详见 TODO-155。

- [ ] **统一内存的策略只认 Apple / 自动启用判据** ——
      2027-01-01 起策略闸门已改为显式环境变量 `RMI_MINICPM5_EXPERT_WINDOW=1`
      （默认关闭），不再按 Apple vendor id 或内存阈值自动判断；自动策略本身不再做。
      保留核显与共享内存机器的实测记录供以后可选参考；详见 TODO-156。

## Low Priority

-
- [ ] **Ternary Bonsai 2.5 的视频输入未纳入支持范围** — `MODEL_LIST` /
      `SUPPORTED_MODELS` 只声明文本、图像、JEV 和贪心文本 MTP；`qwen35` 的
      `--video` 路径（`encode_qwen35_frame_pairs` + `expand_qwen35_video`）没有用
      Bonsai 的 Prism Hadamard 权重做过真实权重验证，HTTP `/v1/video/chat` 也未测。
      当前不要把视频算作支持；需要时补 CPU / 严格 Vulkan 的视频 parity（帧对、
      时间戳 marker、占位符 ID），再更新模型列表。

- [ ] **Kandinsky ImageSR：CPU/Vulkan 性能继续收敛** — VAE mid attention（dim=512、
      16384 tokens）在 BF16 Vulkan 约 21 s，VAE host im2col/scatter 约 8 s，DiT 投影
      约 41 s；Q8 仍是 F32 激活 + 反量化 float dot。详见
      [TODO-094](#todo-094-kandinsky-imagesrcpuvulkan-性能继续收敛)。

- [ ] **Kandinsky ImageSR：v1.2 剩余验证、诊断门限与 MoltenVK 平台风险** —
      Q8_0 CPU、最终 Q8 HTTP、转换格式全矩阵、DiT/×4 VAE 诊断项和一次历史
      `ERROR_DEVICE_LOST` 仍需收口；GPU 只能算「部分适配 / 有已知限制」。详见
      [TODO-095](#todo-095-kandinsky-imagesrv12-剩余验证诊断门限与-moltenvk-平台风险)。

- [ ] **共享 weight-only CPU 投影的 F64 累加代价（Aion 端到端计时缺失）** —
      #233 为修 Sophon 的抵消问题，把共享 weight-only 投影的 CPU 点积从 SIMD
      `dot_f32` 换成八路 F64 累加 `dot_wide`（`src/ops/kernel/weight_only.rs`）。
      Aion 是既有调用方：数值侧有证据（两种预测的 greedy ID 在六种块量化格式的
      CPU/Vulkan 上都相同，before/after logit rRMSE `6.62e-7`），**但没有 Aion 的
      端到端 CPU 计时**。本机（aarch64，release-fast，Q8_0，8 个激活行）测得：
      点积本身慢 **2.12–2.22x**（宽度 1024/2048/4096），整条投影路径慢
      **1.34–1.47x**（去量化占大头）。复现：
      `cargo test --profile release-fast --lib ops::kernel::weight_only::microbench -- --ignored --nocapture`。
      待办：拿真实 Aion 权重补 before/after 端到端 CPU 计时；若回归可见，考虑改用
      F32 补偿累加，或按调用方门控宽累加（只有需要抵消保护的路径付这个代价）。
      记录见 [Aion 验证记录](../../tools/oracle/aion/validation.md#the-shared-weight-only-cpu-projection-got-slower-2026-12-07)。

- [ ] **Ming Image 的 BF16 MoE 并列顺序**。Rust 用较小的专家索引打破分数并列。
      官方 PyTorch 对照固定了 router logits 与扩散噪声，只改变并列顺序。
      256 个图像行中有 232 行的专家集合发生变化，PNG MAE 为 11.36。
      上游固定并列规则后再复核独立端到端对齐。 [验证记录](../../tools/oracle/ming_image/validation.md#independent-end-to-end-limits)

- [ ] **AuK：Vulkan 路径的渲染不是逐位可复现的**（2026-11-04 定位）— 同一进程内同一份
      prompt + seed 连着渲染：CPU 路径 8/8 逐位相同，Vulkan 路径约 6 次里有 1 次不同
      （latent rms 1.315 vs 1.162，更差时 rms 2.33）。用 `RMI_AUK_DIT_DUMP` 逐张量比对
      定位到：`text_conditioning.f32`、`latent_in_0/1.f32`、`velocity_0/1.f32` 都逐位
      相同，**差异从第 3 个 Euler 步（`velocity_2.f32`）开始**，`velocity_cond_2.f32`
      同样分叉 —— 采样参数、随机数、文本条件都是确定的，不稳定性在 DiT 的设备路径内部
      （嫌疑：tiled F16 kernel 的尾块 / scratch 处理，或共享 arena 的复用）。CLI 每次
      进程只渲染一次，用户拿到的是"抽签"结果；HTTP 服务连续渲染时更容易撞见。回归哨兵
      `tests/auk_pipeline_repeat.rs`（`#[ignore]`，CPU 过 / Vulkan 偶发失败）。
      **与 HTTP 接入无关**，是 GPU 路径的既有问题。详见
      [docs/usage/auk.md](../usage/auk.md) §已知限制。

- [ ] **AuK：数值校准 oracle-diff vs `references/audio.cpp/src/community_models/auk/flow.cpp`**
      — block forward magnitudes drift without the velocity clip。

- [ ] **AuK：Per-token matmul batching**（`linear_into` 一调一次 token，瓶颈；需新增
      batched Q8_0 matmul helper 或 thread-local Q8Scratch per rayon worker）。

- [ ] **AuK：VAE resblocks 的 causal padding**（当前用 symmetric，lossy 一点；low impact
      因 upsample 已用 linear interp）。

- [ ] **AuK：VAE SnakeBeta 的 FIR up/down filters**（audio.cpp 用 `build_activation`，
      我们 skip；lossy 一点，minor impact）。

- [ ] **Spark：Per-token prefill O(N²) 注意力** → batched prefill。

- [ ] **Spark：每次 `decode_step` 全量 `Vec::new`** → ExecutionScratchpad。

- [ ] **Spark：Generate 阶段没有 KV cache 预热**。

- [ ] **Spark：FFN gate 输入源**（pre-attention norm vs post-attention hidden）。

- [ ] **Spark：GeGLU 用 `0.5 * x * (1 + tanh(...))` 近似** vs llama.cpp 默认精确 GELU。

- [ ] **Spark：chat template 整段手写**，未走 `tokenizer.chat_template` 的 Jinja 引擎。

- [ ] **Spark：精度对齐 XFllama.cpp oracle**（参考实现还没 pin，见
      [docs/usage/spark.md](../usage/spark.md) §6）。

- [ ] **量化格式：IQ2_XXS / IQ1_M / IQ1_S 三档的整链输出仍偏或乱** — K-quant 一族已经齐了
      （Q2_K / Q3_K / Q4_K / Q5_K / Q6_K 在 [`docs/develop/OPTIMIZATION.md`](OPTIMIZATION.md)
      §4 的矩阵里都是 ✅），剩下这三档：IQ2_XXS「输出偏」、IQ1_M 与 IQ1_S「输出乱」
      ——单 block 与 llama.cpp 逐位一致，aarch64 的 NEON kernel 也已逐位对齐 llama.cpp 的
      ARM kernel，所以问题不在 kernel 而在整链行为（IQ1_M / IQ1_S 的 1.75 / 1.5 bpw
      精度本身）。选项：① 拿对应 GGUF + 参考权重复现 llama.cpp 的整链输出做对照；
      ② 或明确写清「这三档只保证单 block 逐位，不保证整链质量」，并在转换器侧加警告
      或收窄可选类型。
- [ ] **GGUfRS 的 V2：组件 role 扩展、CLI 的 `verify` / `info`、release 流水线** —
      **导出本身已经可用**（`src/format/ggufrs.rs` 的 `export_ggufrs` +
      `src/bin/ggufrs.rs` 的 `ggufrs export --llm … [--mmproj …] --output …`，
      契约见 [`docs/develop/GGUFRS.md`](GGUFRS.md) 的「导出与发布」），所以这条剩下的
      是 V2 的四步（GGUFRS.md §「V2 待办（按依赖顺序）」）：① role 枚举扩展
      （diffusion / text-encoder / vae / audio-encoder / audio-decoder / omni），
      V1 硬性限定「恰好一个 LLM + 最多一个 mmproj」；② CLI 补 `verify` / `info`
      子命令（底层 `GgufrsFile::verify_all` 与 `components()` 已就绪，差胶水）；
      ③ release 流水线接入打包，并以 `verify_all` 作为发版前门禁；
      ④ 远期 HF 直转原型。

- [ ] **ZDTaichu5.0 mmproj 的位置嵌入与归一化和上游 PyTorch 不一致** — 上游把 128x128
      位置表用 `align_corners=False` 插值到 32x32，而第三方 GGUF 转换用的是
      `align_corners=True`（实测该插值与 GGUF 的 `v.position_embd.weight` **逐位一致**，
      相对 L2 0.000000）；两张表相差相对 L2 **0.629774**，传到投影特征就是 **0.2015**。
      另外上游**双重归一化**（image processor 用 ImageNet 统计 → 塔内 conditioner 再用
      CLIP 统计），而 llama.cpp 与本引擎按 GGUF metadata 只归一化一次，忠实上游路径与
      llama.cpp 相差相对 L2 **4.54**。
      现状：本引擎实现的是 **GGUF 契约**（与 llama.cpp 一致，视觉投影 relative L2
      0.00036），**不是 Rust 的 bug**；但与上游自己的数字不一致。
      选项：① 写一个从原始 safetensors 转 mmproj 的转换器，按上游的
      `align_corners=False` 插值并只归一化一次，让引擎与上游对齐；② 维持现状并在
      文档里保留差异说明（当前做法）；③ 向上游/GGUF 转换作者反馈。
      证据：[oracle 记录](../../tools/oracle/zdt/README.md)。

- [ ] **`F32Kernel::new(Vec<f32>)` 的额外 bytes 拷贝与 `f32_slice` 二次解码** —
      内存构造路径现在先把 `Vec<f32>` 转成 LE `Vec<u8>`（瞬时 2×），如果这个 `Vec<u8>`
      不是 4 字节对齐，`f32_slice()` 还会再解码一份 `Vec<f32>`（稳态 2×）。当前调用方
      都是测试 / 小型运行时生成权重，影响小；如果以后出现大型运行时构造的 F32 权重，
      需要选一个方向：① 用 4 字节对齐的 owned bytes；② 加 owned-f32 快路径；
      ③ 把 owned bytes 移到 kernel 外，让 `F32Kernel` 变成裸 `&'a [u8]`（与 F16/BF16
      完全同构，但要改 `new` 的调用方与所有权模型）。
      另外 `QuantizedTensor` 直接作为 `Kernel` 用时，`clone_to_kernel` 对 `F32` 仍会
      clone 整个 `Vec<f32>`（少见路径；`QTensorOwned` 的每-forward clone 已在
      2026-12-06 用 `from_f32_slice` 修掉）。
      **2026-12-31：② 已做**——`F32Kernel` 的存储分成两种（借用的 bytes / 自有的
      `Vec<f32>`），自有那一种**原样持有**矩阵，**bytes 只在 matmul 与设备上传真的
      要它的时候才现算一次**（`OnceLock`），`f32_slice()` 直接把那份矩阵交回去
      （零拷贝、零解码）。⇒ 瞬时的第二份拷贝没了，`f32_slice` 的第三份也没了；
      `clone_to_kernel` 那条路从「clone + 转 bytes」变成「clone」。
      **③ 仍然没做**：`F32Kernel` 还没有变成裸 `&'a [u8]`，自有的那份仍然归 kernel
      所有（`new` 的调用方与所有权模型没动）。
- [ ] **F32 bytes-only 路径的 aarch64 / BE 验证** — 原先那台 x86 主机没有 aarch64
      target / 交叉 gcc，NEON 的 `matmul_f32_vs_f32_neon` / `matmul_f32_vs_q8_neon` /
      `matmul_f32_vs_f32_ggml` 只做了代码审查，没有本地交叉编译；BE 也没有实跑。
      **2026-12-08 在 aarch64 + NVIDIA 主机上原生验证**：这三个 kernel 现在由
      `cargo test --locked --lib ops::kernel::f32`（19 passed）与
      `cargo test --locked --lib ops::matmul::`（48 passed，含 ggml 四累加器归约的
      逐位对照）覆盖，跑的是本机真 NEON（含 dotprod），不是 QEMU 模拟。
      **CI 缺口已补**：aarch64 作业的 QEMU 列表原来只有 `ops::kernel::f32::neon`，
      而过滤器不匹配 `f32::neon_q8` —— `matmul_f32_vs_q8_neon` 从来没在 aarch64 上跑过；
      现在加上 `ops::kernel::f32::neon_q8` 与 ggml 归约的两条对照。
      **2026-12-09 BE 编译门禁跑通并抓到一个真错误**：CI 的 `bigendian` 作业第一次跑就红在
      `src/models/qwen35/vision/mod.rs:1996` —— attention value 的累加在非 x86_64 / 非 aarch64 上
      走 `vec_mad_f32` 回退路径，而顶部 import 块按 cfg 没有引入它（`E0425`）。修法是按同一
      cfg 条件导入。**本机随后把 BE 编译跑起来了**（两个坑：stable 通道的 rust-std 已到
      1.100.1，而本机 stable 是 1.99.1，std 必须与 rustc 同版本，否则报 `E0514`；`ring` 的 C
      代码要 libc 头文件，本机没有 `s390x-linux-gnu-gcc`，改用 clang 交叉编译）：
      `cargo check --locked --target s390x-unknown-linux-gnu --lib` 与
      `--features vulkan,parity-trace` 都通过（17.6 s），**撤掉修复后同一命令复现 `E0425`**，
      所以这个门禁确实在编译 BE 分支，不是空跑。本机这条路径固化成 `scripts/be-check.sh`
      （脚本里写明了上面两个坑：std 与 rustc 的版本必须一致、`ring` 的 C 代码要交叉编译器）。
      **CI 作业已从 soft 改成硬门禁**（`continue-on-error` 去掉）：修复后第一次跑就全绿。
      **限制**：BE 只有**编译**门禁，没有 BE 机器，所以 BE 分支的**运行时数值**仍未验证 ——
      `f32_slice` 的 BE 解码、`u32::from_le_bytes` 的字节交换都只编译过，没有跑过。
      `f32_slice` 在 BE 上解码一次的说明已经在 `src/ops/kernel/f32/mod.rs` 的
      `f32_slice` 文档注释里（BE 分支走 `decoded` 的一次性解码，matmul 路径不调用它）。

- [ ] **VibeVoice ASR 没有设备路径，全 CPU** — 声学/语义编码器（ConvNeXt 风格的
      causal ConvNet）、两个 connector、Qwen2 decoder 三段都得自己写：仓库没有对应
      的设备 kernel，而设备资格门 `src/vulkan/qwen3.rs` 放行的是 `qwen3` /
      `qwen3vl` / `qwen3vlmoe`，`qwen2` 不在列（`VibeVoiceAsrLlm` 也与 `Qwen3Model`
      是两套实现）。**大头在 decoder**（逐 chunk 自回归，RTF 13–16），编码器整段
      只跑一遍。但收益不确定：host↔device 往返很可能把 GPU 的优势吃掉（见上面
      「设备路径比 CPU 慢」那条），且本机 CPU 不弱、验不出差距。
      详见 [TODO-103](#todo-103-vibevoice-asr-没有设备路径--全-cpu且不是忘了接)。

- [ ] **1 个 oracle builder 不在共享的标量开关上** — 名单在
      `scripts/oracle_scalar_audit.py` 的 `EXCEPTIONS` 里（每条带理由）：
      `iq_types`。x86-64 的 SSE2 是基线且 ggml 自己的
      `<immintrin.h>` 会把 `__SSE2__` 定义回来 ⇒ 命令行的 `-U__SSE2__` 是空的，
      这些构建里 `ggml_vec_cvar_f32` / `ggml_vec_soft_max_f32` 走的仍是 SSE2 的
      f32 向量归约，而仓库侧是 f64 顺序归约 ⇒ 差一个 ULP。
      **它们的记录多半是在 aarch64 上取的**（那里没有 SSE2 层）⇒ 记录本身不因此
      失效，但**在 x86 上复跑它们拿不到同样的位级结论**。
      做法：照 `physbrain` / `intern_decision` / `zdt` / `pr169` / `holo4`、
      `gemma4` / `mellum` / `qwen_drive` / `nemotron3_nano` 现在的样子接到
      `tools/oracle/shared/scalar_oracle.sh` 上（**三行标志都要取** ⇒ 见
      [COMPLETED_NOTES §4.92](COMPLETED_NOTES.md)），**默认档不动**
      （默认档是那些记录取数时的构建，换默认等于换掉基准）⇒ 记录仍可复现，
      而「标量模式」这个调试参照变成真的标量。
      `iq_types` 是**故意**按主机 ISA 构建的（`GGML_NATIVE=ON` ⇒ 比的就是同 ISA
      的 kernel：x86 上比 x86 AVX2，aarch64 上比 ARM NEON），不改。
      详见 [COMPLETED_NOTES §4.87](COMPLETED_NOTES.md)。
---

## Detailed TODOs (merged from legacy docs/TODO.md)


### TODO-010: Prefill runtime 通用化，避免每个模型重复实现 chunk 调度

**状态**（2026-12-16 审阅更新）：四层设想（Runner / Context / ChunkTxn / Kernel）
实际走出了**轻量 trait 路线**——`ChunkedPrefill` 已落地（2026-09-21，#85 的
`6897a724`/`f49ddab6`），5 家接入；剩 qwen3 / qwen35 迁移与 ChunkTxn（后者需
重新评估值不值得做）。

#### 现状（2026-12-16 实测）

`src/core/prefill.rs` 的 **`ChunkedPrefill` trait** 已存在：default `prefill()`
循环负责 chunk 切分、`base_position`、末 chunk 才投 logits、`seq_len` 推进——
即实施顺序第 1 步的轻量版。**5 家已 `impl`**：llama、lfm2、lfm2moe、spark、
gemma4。

原描述「Qwen3、Qwen3.5、Gemma4 仍分别维护」已失实：**gemma4 已接 trait**
（`session.rs:274`）；反而是 TODO 点名的 **qwen3 / qwen35 没接**——qwen3 的
`prefill.rs`（1321 行）用 `prefill_chunks` 工具自管 loop（GPU fallback、DSpark
中间量捕获都在 loop 里）；qwen35 的 `session.rs` 三处自管 loop + MTP 影子状态。

trait 注释自己说明了取舍：「deliberately `forward_chunk(...)` rather than
something richer so trunks don't have to bend their internal data layout」——
即**刻意没做** Runner/Context/ChunkTxn 那套重抽象。

#### 剩余（本条真正的工作）

1. **qwen3 / qwen35 迁到 trait**：删重复 loop。qwen3 的 DSpark 中间量捕获与
   qwen35 的 GPU fallback 是「必须 override default 循环」的实例，trait 允许
   override——迁移是可行的，风险=数值行为不能变（有 parity 测试可锁）。
2. **`ChunkTxn`（commit/rollback/snapshot）零开工**：qwen35 的回滚是手写的
   （`commit_shadow_state_chunk` 等，仅它一家需要）。要不要抽，取决于第二家
   需要事务的模型出现——现在抽是为一份使用方造抽象，**建议等**。
3. singleton fallback（无 batch 能力声明）未做；gemma4 的 impl 是「rows !=
   input.len() 即报错」的退化处理，够用。

#### 原四层架构的判定（保留思路，降优先级）

参考 llama.cpp 的 `llama_batch_allocr` / `llama_memory_context_i` /
`process_ubatch` 分层在**当时是合理的对标**，但实践选择了更轻的形态：
trait default 循环 + 允许 override，比「Runner 负责一切（含失败重试、backend
fallback）」更贴合各 trunk 差异巨大的现状。Singleton fallback / ChunkTxn
留到有第二个使用方时再议。

#### 关联文件

- llama.cpp：`src/llama-batch.h`、`src/llama-memory.h`、`src/llama-context.cpp`、`src/llama-graph.h`
- 当前 Rust：`src/core/prefill.rs`（trait + default 循环）、`src/ops/kernel/mod.rs::PreparedRows`、`src/models/qwen3/trunk/prefill.rs`（未迁，1321 行）、`src/models/qwen35/trunk/session.rs`（未迁，3 处自管 loop）、`src/models/gemma4/trunk/session.rs:274`（已接）

---

### TODO-013: CLI interactive mode — multi-turn history + slash commands

**2026-12-18 状态（P1 档已实施，详见 COMPLETED_NOTES §4.43）**：lfm2/lfm2moe
家族的 REPL 已支持 multi-turn history（`/clear` 清空、`/system` 设置/清除 system
turn、assistant reply 回填 history，`run_interactive` 重写）；`--thinking` 在
generic REPL 全路径透传（lfm2 家族默认 false，其他 arch 沿用 `is_arch` 默认）；
qwen35 REPL 加了 `/exit`。真机验证：LFM2.5-2.6B-Q4_0 第二轮记住 "Alice"，
`/clear` 后遗忘，`/system` 海盗人设生效。**仍未做（后续档）**：streaming
token 输出（lfm2 主路径仍整段生成）、KV cache 增量（每轮重 prefill，代价是
history 正确性优先于速度）、qwen35 的 history（multimodal 路径单 turn）。
下方 2026-12-16 审阅快照保留作当时的 gap 记录。

**状态**（2026-12-16 审阅更新）：核心缺口（multi-turn history / system / slash
commands / KV 增量）**全部仍然成立**；`--thinking` 透传已修了一半（qwen35 REPL
已传 `options.thinking`，generic REPL 仍 hardcode false）。行号全部刷新。

#### 现状（2026-12-16 实测）

CLI interactive mode **已存在**（`src/app/text/generation.rs:431` 的
`run_interactive` 和 `:486` 的 `run_interactive_qwen35`），触发是
`main.rs:1722` 的 else 分支（prompt 为空即进 REPL）。REPL loop 完整，从 stdin
读行、Ctrl+C / EOF 退出。qwen35 分派覆盖 `qwen35 | qwen35moe | qwen4exp |
edge0 | sensenova_loop`（`main.rs:1756`），speculative flags 在进 REPL 前被
拦下报错（不再静默丢弃）。

但**核心功能缺失**（逐条验证过）：

| 功能 | 状态 |
|---|---|
| REPL loop（stdin → stdout） | ✅ |
| Ctrl+C / EOF 退出 | ✅ |
| 每次 input 独立生成 reply | ✅ |
| **multi-turn history** | ❌ 每行独立，模型看不到前文 |
| **system turn（CLI 配置）** | ❌ 无 CLI 接口；模型不知道角色 |
| **`/clear` / `/system "..."` / `/exit` 命令** | ❌ |
| **streaming token-by-token 输出** | ⚠️ 部分——较新的 runtime（aion / inkling2 / hy_v3，走 `generation_runtime` 的 `StdoutSink`）已流式；lfm2 主 CLI 路径仍整段生成完才 print |
| **`--thinking` / `--no-thinking` 生效** | ⚠️ qwen35 REPL 已透传 `options.thinking`（`main.rs:1770`）；generic REPL 的 `run_inference` 调用仍 hardcode `thinking=false`（`generation.rs:476`） |
| **KV cache 增量（不重 prefill）** | ❌ 每轮从 0 开始 |

注：lfm2 的 `run_inference_stream`（`trunk/forward.rs:115`）不是聊天流式/
多_turn 设施——它的 `Lfm2StreamItem` 是 vision prefill 的 Token/Embedding 混合
流，别被名字骗到。

**最大痛点**：
```bash
> Hi, I'm Alice.
Hello Alice!

> What is my name?
I don't know your name.  # ← 不记得 "Alice"
```

根因：`lfm2::run_inference` 和 `lfm2moe::run_inference_with_batch` 都签名是
`(..., prompt: &str, ...)`（`generation.rs:148` / `:280`），内部 chat prompt
builder 的消息列表被 hardcode 为单条 user，没有 history / system 概念。

HTTP 路径**已经完整**（PR #118 + `da6bbcb` + 后续）—— 缺的是 CLI。

#### 实施 cost（粗算）

| 步骤 | LOC | 风险 |
|---|---|---|
| `lfm2::run_inference` 加 `turns: &[Lfm2Message]` 替代 `prompt: &str` | ~15 | 低（纯重命名 + 调整） |
| `lfm25::run_inference` 同上 | ~15 | 低 |
| `run_interactive` 重写：维护 `Vec<(role, content)>` history + system + slash commands | ~80 | 低 |
| `run_interactive_qwen35` 同上（multimodal path） | ~80 | 低 |
| Streaming token 输出（可选） | ~50 | 中（要 token sink 接口） |
| 思考 flag 透传 | ~5 | 低 |
| 测试（stdin mock + 历史一致性） | ~80 | 中 |
| **总计** | **~325 LOC** | **触及多个 model forward 入口；可能影响 Oracle 测试 baseline** |

#### 为什么不立即实施

1. **interactive mode 是 partial feature，不是 bug**。当前 1-shot-per-line
   满足 smoke test / benchmark / debug 三大主要 CLI 场景。
2. **HTTP 路径已完整**（multi-turn, system, thinking, streaming）。
   真正需要 multi-turn 对话的用户走 HTTP。
3. **改 `lfm2::run_inference` 签名**会触动 CLI / benchmark / Oracle
   test 的多个调用点，需要回归测试全套 llm 模型的 greedy baseline。
4. **ROI 偏低**：LFM2.5-8B-A1B 等思考模型在 CLI 上调试时确实希望有 history，
   但生产场景主要是 HTTP API 调用方。

#### 触发条件

满足下列**任一**条件即应启动：

- 用户公开 issue / Discord 报告"interactive mode 不支持 multi-turn"（≥3 次）
- LFM2.5-Thinking 系列在 CLI 上成为常见调试 / 微调工作流
- 决定给仓库加一个"开发者本地 chat loop"功能，作为测试 / 微调工具

#### 关联文件（实施时）

- `src/models/lfm2/trunk/forward.rs` — `run_inference` 接受 turns
- `src/models/lfm2moe/trunk/forward.rs` — `run_inference_with_batch` 同上
- `src/app/text/generation.rs` — `run_interactive` 重写 + 加 streaming 接口
- `src/app/cli/parse.rs` — 加 `--system` CLI flag
- `src/main.rs` — interactive dispatch 把 `options.thinking` 透传（qwen35 已做，generic 补上即可）
- `tests/cli_history.rs`（新）— 多轮 history 一致性测试

### TODO-018: server 的两池超售（audio/diffusion 仍走 rayon；vision 已完成 2026-12-06）

**2026-12-16 审阅**：§1–§6 六段逐条实测复核**全部仍然成立**（server
`init_rayon_global_pool` 在 `server/mod.rs:2909` ✅；vision 两文件只剩注释性
rayon 字样 ✅；mel encoder / FunASR 无 rayon ✅；`conv.rs:35` 的 `None ⇒ rayon`
回退与 ArkTTS 传 `None` 如文中所述 ✅；`refuse_gpu_policy_from_rayon` 在
`ops/float.rs:89` ✅）。**失实处是「仍开放」清单漏了 5 条**，见文末更新。

**2026-12-06 状态**：vision 已经全部迁到 `ComputePool`，本条只剩 audio/diffusion 的
rayon 路径；详见第 3 节的更新。第 2 节是已结案的测量误报，保留作教训。

核对 jina-embeddings-v5-omni 的 image 路径时发现两件事，都还没修。共同背景是
`src/core/thread_pool.rs:45-72` 记录的双池设计：LLM 走 `ComputePool`（显式分区、
无 work-stealing），audio/diffusion 仍走 **rayon 全局池**（`into_par_iter` /
`par_chunks_mut`）；vision 最初也走 rayon，现已迁到 `ComputePool`（见第 3 节）。
文档说两池靠 `src/main.rs:130` 的 `init_rayon_global_pool(n)` 对齐线程数，且
"never run concurrently ... so oversubscription is not an issue"。

#### 1. server 从不调用 `init_rayon_global_pool` → 线程数不可控 + 与 ComputePool 超售

CLI 在 main.rs 解析 `--threads` 后就建好 rayron 池；**`src/app/server/mod.rs::run_server`
完全没有这一步**。于是 HTTP 进程里第一个用 rayron 的请求会懒建池，线程数取 rayron
自己的默认（本机 `num_cpus`=18），而 ComputePool 是 `resolve_thread_count(--threads, 18)`
= clamp 到 `DEFAULT_THREAD_CAP=8`。

在 CLI 里这无害（audio 与 LLM 不并发）。在 server 里并发请求可以让 audio（rayon）
与 LLM（ComputePool）真正重叠，于是 18+8 个线程抢 8 核。

曾试过在 server 里补 `init_rayon_global_pool(8)`（2 行），**已撤回**，原因是：
  (a) 它不解决第 2 条的分歧（实测差异数仍是 153/1024，一点没变）；
  (b) 它只把超售从 18+8=26 降到 8+8=16，没有消掉超售本身；
  (c) `rayon::ThreadPoolBuilder::build_global` 只能成功一次，若别处先建了池则我的
      调用静默失效，属于脆弱写法。
根治手段是第 3 条。

**2026-12-06 更正**：`run_server` 现在会调用 `init_rayon_global_pool`（#181，最初为
Timestral 加的），所以“线程数不可控”这一半已经解决；剩下的只是 audio/diffusion 与
LLM 并发时的 2×N 超售。vision 已不再走 rayon（见第 3 节），所以这一条不再包含
vision。

#### 2. 〔已结案：误报〕jina-v5-omni image 路径 CLI/HTTP "1 ULP 分歧"是测量假象

一度记录为未决 bug，**实为比对方法错误，两侧逐位一致**。保留此节是因为那个坑
很容易再踩，且我踩了两次。

现象：CLI 打印（`print_embedding` 用 `{:.9}`）与 HTTP JSON（serde_json 对 f32 用
ryu 最短往返）逐元素比，**153/1024 个 `%.9f` 文本不同**，max abs diff 5.0e-10。

错在比法：把 HTTP 的十进制字符串解析成 **f64** 之后直接 format。该字符串是
"能 round-trip 回同一个 f32 的最短表示"，但它对应的 f64 落在 f32 精确值之上，
二次取整后末位进一。元素 0 实证：

    f32 精确值 = 0.0010754974791780114   (bits 3a8cf7b5)
    Rust {:.9}            -> 0.001075497   (正确：第 10 位是 4，舍)
    JSON 最短往返字符串    -> 0.0010754975
    Python format(f64)    -> 0.001075498   (错误：f64 落在 .5 上，进)

正确比法：先 `struct.pack('<f', ...)` 还原成 f32，再 format。改用后
**0/1024 不一致**。旁证：`embedding.final` trace 二进制两份 md5 相同、
HTTP JSON 与其 trace 1024/1024 位一致、CLI 文本与其 trace 1024/1024 一致。

教训（写给你我他）：**跨 `%.9f` 文本与 serde_json 浮点比较，必须先过 f32。**
本轮先是在 BERT/Gemma encoder 上正确绕过（0/1024），随后在 jina image 路径上
又直接 format f64，顺着错方向排查了很多轮（rayron 线程数 / `--threads` /
`--max-context` / 图片路径 / vision 逐位比对都做了，全是白工）。

#### 3. vision 迁到 ComputePool — ✅ 已完成（2026-12-06）

原计划的迁移面已经过时，实际分两步完成：

- **qwen3 / qwen35 vision**：PR #131（2026-10-01）已经把 `VisionEncoder` 的
  `pool` 字段化，attention 与 patch 编码改用 `pool.compute`；这两个文件里已无
  rayon 引用。
- **Unlimited-OCR / Unlimited-SVG 共用的 `Vision::encode`**：本分支把
  `Conv::forward` 的 patch 填充与 `attention` 的 head 分块从 rayon 改成
  `pool.compute`，并加了两条池大小逐位一致测试：
  `convolution_patch_fill_is_bit_identical_across_pool_sizes`、
  `visual_attention_is_bit_identical_across_pool_sizes`。设备 parity 测试
  `packed_vision_attention_matches_cpu_with_partial_tiles` 在 RTX 3060 Ti 上通过。
- 迁移没有改 `encode_pair` / `encode_image` 的签名：pool 已经挂在 encoder 上
  （qwen3）或由调用方传入（qwen35 / Unlimited-OCR），所以原估的 13 个调用点不用动。
- 真实权重验收（2026-12-06）：本机下载官方 BF16 权重（`models/Unlimited-OCR-2`，
  6.5GB），`--compute cpu --threads 8` 跑 1024×1024 合成发票页：16 token 31s、
  64 token 40s（同命令连跑两次输出逐字节相同），输出
  `<PAGE><BLOCK>title...UNLIMITED OCR TEST / Invoice 2026-1028 / Item...`，
  说明迁移后的 CPU vision 路径在真实权重上正常。SVG 的真实权重本机没有。

#### 4. Qwen3-ASR mel encoder 迁到 ComputePool — ✅ 已完成（2026-12-07）

`encode_convolution` 的两条并行路径都改了：

- **chunk 级**：`(0..chunks).into_par_iter()` → `run_chunks_in_pool`
  （`pool.compute`，每个 chunk 写自己的 slot，再按 chunk 顺序拼回；错误按序传播）。
  新增 `chunk_scheduler_preserves_order_and_errors_across_pool_widths` 覆盖
  1/2/4 线程与错误路径。
- **投影**：旧代码每个 chunk 调一次 rayon 的 `project_f16`（13 行/次）；现在先拼成
  `chunks * 13` 行，一次 `project_f16_with_pool` 完成，行按 `(ith, nth)` 分区。
  新增 `project_f16_with_pool_is_bit_identical_across_pool_widths`，两种
  `round_activations` 都逐位对比。
- **Omni 一并迁完**：`Qwen25OmniAudioModel` 持有 `Arc<ComputePool>`，
  `encode_audio` 用已有的 `threads` 参数创建一次 pool 并同时传给 qwen3a / Omni 两座
  audio tower；14 个 `project_f16` 调用改成 `project_f16_with_pool`。rayon 版
  `project_f16` 已删除，`mel_encoder.rs` 里不再有 rayon 引用。
- 基准（debug，9 个等成本 chunk，4 线程）：ComputePool 0.90s vs 4 线程 rayon
  0.89s，差异在噪声内。真实 conv 的单 chunk 成本约 10s（debug），调度开销可忽略。
- 2026-12-07 真实权重 smoke：下载 Qwen3-ASR-0.6B Q8_0（768MB）+ mmproj
  （205MB），2 s 16 kHz PCM16 合成音调输入，`--compute cpu --threads 4`：
  exit 0，39 audio tokens，`[enc-conv] 3xconv2d=14.647s project_f16=0.399s`，
  `audio_encode=35.748s`。音调输入 0 个文本 token 属预期；合成 fixture 仍负责
  逐位 parity。

#### 5. Qwen3-TTS codec 卷积迁到 ComputePool — ✅ 已完成（2026-12-07）

- `conv1d_causal` 与 `conv_transpose1d_causal` 的 `par_chunks_mut` 改成
  `pool.compute` 行分区。`conv1d_causal` 现在必须传 `&ComputePool`；
  `conv_transpose1d_causal` 用 `Option<&ComputePool>`——Qwen3-TTS 传
  `Some(&self.pool)`，ArkTTS（`src/models/arktts/codec.rs`）仍传 `None`
  保留 rayon，等它自己的批次。
- `DacDecoder` 持有 `Arc<ComputePool>`，`Code2WavDecoder::from_source(source, pool)`
  把 talker 的 pool 传进来；`app/tts`、`app/server`、`codec_test` 都已更新。
- 新增 `causal_conv_is_bit_identical_across_pool_widths` 与
  `causal_transpose_conv_is_bit_identical_across_pool_widths`（1 vs 4 线程逐位）。
- `conv1d_causal_depthwise` 仍顺序执行（没有 rayon），未动。
- 真实权重 smoke：codec 的 ignored 测试与 `tests/qwen3_tts_reference.rs` 需要
  `QWEN3_TTS_MMPROJ`；ModelScope 的 Base-GGUF 仓库只有完整模型（Q8_0 1.85GB），
  没有单独 mmproj，本机未下载；合成测试覆盖 whole-vs-split 与 pool 宽度。

#### 6. FunASR FSMN-VAD 迁到 ComputePool — ✅ 已完成（2026-12-07）

- `FsmnVad` 持有 `Arc<ComputePool>`，`new(source, pool)`；`app/asr/funasr.rs`
  把已有的 pool 传进来。
- `vad_linear_fwd` 与 `fsmn_conv_shift` 的 `par_chunks_mut` 改成 `pool.compute`
  行分区；不再使用的 `SharedMut` 临时结构已删。
- 新增 `vad_linear_is_bit_identical_across_pool_widths` 与
  `fsmn_shift_is_bit_identical_across_pool_widths`（1 vs 4 线程逐位）。
- 真实权重 smoke 未跑：需要 fsmn-vad GGUF（约 2MB）和 FunASR 端到端入口；
  合成测试覆盖两个并行原语。

**仍开放的部分**：rayon 还服务 audio/diffusion，例如
`src/models/idol/*`、`src/models/breeze/*`（主图已不是问题，见下）；
ArkTTS 的 codec 仍通过 `conv_transpose1d_causal(..., None)` 走 rayon 回退。
这些路径没有一起迁，所以
`rayon` 依赖暂时不能从 `Cargo.toml` 移除；本条从“vision/audio 两池”收窄为
“audio/diffusion 两池”，vision、ASR mel encoder（含 Omni）、TTS codec 与
FunASR VAD 部分关闭。

**2026-12-18 更新（breeze 主图分离完成）**：breeze 接入 Vulkan auto 分发
（`COMPLETED_NOTES.md` §4.42）时把 GPU 决策移回了调用线程——`generate` 不再
被 `pool.install` 包住，transformer 自持模型池并把 install 收窄到 attention
`par_chunks_mut` 一处；`linear()` 的门禁查询因此发生在调用线程，满足本条的
「GPU 决策只发生在调用线程或 ComputePool」。breeze 剩余的 rayon 消费只剩
attention fan-out（专用池）与 codec（ambient/global），不在 ① 的迁移名单里。

**2026-12-16 审阅——开放清单的实测更正（漏了 5 条）**。全仓 grep 生产性
`into_par_iter` / `par_chunks_mut`（排除纯注释命中与 `#[cfg(test)]`），priority-①
枚举（idol、yue2、thx02、qwen_image_2_1、longcat、timestral、arktts、breeze）
之外还有：

- `src/models/nemotron_reuse/network.rs`（**6 处**，未列单条里最大头；SEMamba
  语音增强）；
- `src/models/qwen35/bonsai/packing.rs:27`（`repack` 的 `par_chunks_mut`）——
  **文本模型**的权重 repack 走 rayon，「audio/diffusion 仍走 rayon」的框架
  对它不成立；
- `src/models/unlimited_ocr/decoder.rs:244`（routed-expert MoE attention）——
  第 3 节迁的是 `Vision::encode`，同模型的 expert 路由路径没迁、也没列；
- `src/models/paddleocr_vl/compute.rs`（1 处）；
- **`src/vulkan/dense.rs`**（`:480` / `:519` / `:534` 调用的三个 transpose
  助手 `transpose_f32_weights` / `transpose_half_bytes` /
  `transpose_projection_bytes`，各用 `par_chunks_mut`）——在 `src/models/`
  **之外**、整个条目从未提及；这是 Vulkan 权重上传路径的生产 rayon 消费，
  恰好落在「GPU 决策/资源只应发生在调用线程或 ComputePool」的关切面上。

**与 GPU 测试隔离契约的关系（2026-12-06）**：测试构建的 GPU 请求是线程级的
（`GPU_ENABLED_TLS`），只有测试线程和 ComputePool worker 会继承；rayon worker
看不到，查询 GPU 策略会静默退回 CPU。**这道门现在恒定编译**（2026-12-14，
`src/ops/float.rs` 的 `refuse_gpu_policy_from_rayon`）：原先它是 `debug_assert!`
⇒ 在 `debug-assertions` 关闭的 `release-fast` 构建里**根本不存在** ⇒ 而
`release-fast` 恰好是真实权重跑用的那一档 ⇒ 静默回落能藏住的也正是那一档。
详见 [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.28。
所以剩余 rayon 路径不只是“两池统一”问题，也是“GPU 后端选择可预测”的前置条件。
优先级：① 与 GPU 分支共存的 CPU 回退（`idol/*`、`yue2/vae.rs`、`thx02/forward.rs`、
`qwen_image_2_1/{dit,vae}.rs`、`longcat/dit.rs`、`timestral/*`、`arktts/*`）——
保证 GPU 决策只发生在调用线程或 ComputePool（breeze 已于 2026-12-18 完成这一步，
见上方更新）；② 纯 CPU 批处理（Breeze 的 codec/attention fan-out 已归位：attention
用模型专用池、决策在调用线程，剩余仅 codec 的 ambient rayon）——
按原计划迁（ASR mel encoder 见第 4 节，TTS codec conv 见第 5 节，FunASR VAD
见第 6 节）。

注意：**这一条不修第 2 条**（vision 输出已证逐位相同）。

---

### TODO-027: FFN 尾部的 norm/gate/residual 融合上设备 — ❌ 未完成，实现已丢弃，但四个坑要记住

目标：`readback_norm_and_residual_rows` 在每个 block 末尾把投影结果下载到 host、
做 rms_norm + 门控残差加、再传回设备。512×512 下每 block 每 site 是 59 MB 下行 +
59 MB 上行，一个 step 走两次。融合成单个 kernel 可以省掉其中一次。

**实现已完成到「自检通过」这一步，但接进主路径后成图是坏的（PSNR 10.03 dB，
改动前 GPU↔CPU 是 33.5 dB），因此没有提交。** kernel 本身在生产规模下是逐位正确的，
自检钉住了这一点；错的是它周围的接线。下面四个坑每一个都真实造成过可观测的失败，
而且**每一个的失败方式都不是「报错了」，而是「继续跑出一个看起来合理的错结果」**。

#### 坑 1：等长的两个 bound buffer 会被 glslang 折叠成一个

gamma 和 gate 都是 `HIDDEN` 宽、从 slot 1 和 slot 2 绑定、offset push 常量都是 0、
读取长度相同——编译器因此证明两次读等价，把 gate buffer 从 SPIR-V 里整个删掉：

    $ spirv-dis shaders/bin/fused_norm_gate_residual.spv | grep Binding
    OpDecorate %arena Binding 0
    OpDecorate %weight Binding 1        # Gate 整个不见了

于是 shader 用 gamma 当 gate 读，产出一张 PSNR 9.9 dB 但**结构完整**的图。
试过把索引写成不同表达式（`channel = offset % pc.width` 而不是 `offset`），
**无效**——折叠与表达式无关。最后把两个都改成从 arena 读、用各自的 word offset 才解决。

> **教训**：新增一个 bound buffer 后，用 `spirv-dis ... | grep Binding` 确认它还在。
> 这一步不能省，也不能靠肉眼 review shader。

#### 坑 2：`ArenaRegion.size` 是字节，不是元素数

`Layout::build` 里写 `gate_tanh: take(HIDDEN)?` 而其他行宽区域写的是
`rows * HIDDEN * 4`。`take` 收的是元素数，所以 3840 元素被登记成 3840 字节，
而 `write_f32` 要 15360 字节。结果每层都失败并 fallback：

    [GPU] Z-Image block 0 fell back to the CPU: ... host write region
          offset=8785664 size=3840 cannot hold 15360 bytes

denoise 从 41 s 变成 **3176 s**（77 倍）。自检里没暴露，因为自检用了一个
`region(slot, elements) -> size: elements * 4` 的闭包，**而 session 里是手写的字面量**。

> **教训**：这类错误自检抓不到，因为自检和生产用了两套不同的写法。让它们共用同一个分配函数。

#### 坑 3：`bind_buffers` 从一个永不回收的 pool 分配

在每 block 的调用里 `bind_buffers(&[])` 拿一个新 descriptor set。pool 是固定大小、
分配后不释放，所以第 19 层开始 `ERROR_OUT_OF_POOL_MEMORY`，之后每一层都 fallback。
profile 里表现为「前 18 层正常、之后全崩」。

现有的 `bind_norm` / `bind_modulation` 就是 per-(layer, kind) 缓存的，照抄即可。

> **教训**：`bind_*` 一律 per-layer 缓存。这在仓库里已有先例，不必重新发现。

#### 坑 4：`take_gpu_session` 会把 session **取走**

每步开头需要把残差上传到 arena，我这样写：

```rust
if let Some(mut session) = take_gpu_session(scratch, total_tokens, &mut gpu_enabled) {
    session.upload_residual(...)?;      // session 在这里被 drop
}                                       // 没有放回 scratch
```

`take_gpu_session` 的最后一句是 `scratch.gpu.remove(&rows)`——它**移除**而非借用。
作用域结束 session 被丢弃，循环里每次 `take_gpu_session` 都新建一个，于是
**残差永不跨层累积**，每层都从初始 latent 重新开始。

> **教训**：`take_gpu_session` / `put_gpu_session` 这对「借出」语义的函数，调用后必须归还。
> 名字里的 `take` 已经暗示了，但很容易读成「获取一个引用」。

#### 还有一个没定位的错误

修完上面四个，PSNR 仍是 10.03 dB。**没有找到根因**，不排除还有第五个接线问题。
没有继续猜下去——按前面 `dot_f16` 的 f16 累加那条的教训，猜测式修复在这里已经失败过一次。

已确认与改动无关的对照：CPU 路径正常（459.7 s 出图正常）。

#### 已经确认正确、可以复用的部分

这些是这次调查的确定结论，即使实现被丢弃也有价值：

1. **参考必须是 `rms_norm.comp`，不是 `rms_norm_inplace`。**
   `rms_norm_inplace` 经由 `sum_sq_f32` 归约，而它返回 **f64** 并保持 64 位累加器
   （NEON 路径）。这是比任何 f32 GPU kernel 都更准的归约，**逐位一致根本达不到**——
   现有的 `rms_norm.comp` 从第一个元素就和它不一致。
   真正该对齐的是 `rms_norm.comp`：它是未融合路径实际跑的 kernel，
   也是残差流的来源。对齐它，融合才是数值上的 no-op。
   （本条修正了最初的假设，最初以为可以对齐 CPU 参考，结果自检永远过不了。）

2. **`tanh` 必须留在 host。** gate 是逐通道的（`HIDDEN` 宽，不是每行一个），
   而 GLSL 的 `tanh` 不保证和 Rust 的 `f32::tanh` 同位模式。在 host 算好再上传即可，
   代价只有 3840 次 tanh。

3. **无 AdaLN gate 的 refiner 用全 1 填充是数学等价的**：`add_modulated_residual`
   的 `None` 分支是 `tokens[i] += residual[i]`，而 `residual * 1.0 == residual`。

4. **数据流是自洽的**：`record_ffn` 之前会把 `attention` 重新上传到 `layout.x`，
   所以 FFN 输入不是 block 开头的那个陈旧值。

5. **normed 输出对主栈是死的**：`record_ffn` 直接吃 GPU 上的 `layout.x`，
   两个 site 写进 `attention` / `qkv` 的 normed 值，主栈都不读。
   真正需要回 host 的只有残差流。这决定了融合的价值上限。

#### 性能（实现本身是有效的，只是没跑对）

`w1 readback` 从 **1109 ms → 346 ms**。denoise 净持平（41.2 → 41.3 s），
因为省下的投影回读换成了残差回读——**除非残差也能跨层常驻**，
而那要求 session 在整个 step 生命周期内不被取走（见坑 4）。

所以这条路线的真实收益上限，取决于能否把残差真正留在设备上跨 34 层累积。
这需要一个比「每层 take 一次 session」更清晰的 session 所有权模型。

### TODO-028: f32 的 aarch64 NEON kernel 名不副实，BGE 在 ARM 上拿不到 SIMD 加速

**2026-12-16 审阅**：逐条复核，条目**全部仍然成立**——
`vmulq_f32` + 逐 lane `vget_lane` 抽回标量的形状原样在（`f32/neon.rs:36-43`
主 kernel、`:126-130` tiled 变体）、`vfmaq_f32` 在本文件 0 处、「有意的精度
选择换性能放弃」的动机注释在（`:31-33`）、CI aarch64 作业跑 `f32::neon`
（`ci-aarch64-suite.sh:62`，含 `neon_matches_scalar_with_tail` 与
`neon_tiled_matches_per_token_loop_bits`）、`decoder_embedding.rs` 走
`LlamaSession` 的影响面在。三方案与「先实测再动、别无实测放宽 decoder 求和
契约」的结论都不过时。

两处小更正（都不影响结论）：

- 上面引的「文件头原来写着 `TODO-005: once a CI target exposes aarch64, …`」
  **已被清掉**——现文件头改为正面陈述（「The scalar reference is checked on
  aarch64: the CI's aarch64 job runs this module's tests on the emulator」），
  即 2026-12-13 更正段描述的清理已完成；（引文里的 **TODO-005** 指的是当年那条
  「F32 / F16 / BF16 的 SIMD 收敛计划」，它已结案并移出本文档，见
  [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.41）
- 姊妹 kernel 对照表可补一行：`f16/neon.rs` 也是向量累加器形态（与
  bf16/neon 同构）——即 f32 是三档里唯一逐 lane 抽回标量的，与本仓库
  「f32↔BF16 bit-exact 是 pinned 门禁」的约束史一致。

在 `codex/bge-embedding-gguf` 上审 BGE embedding 支持时发现。BGE 的 decoder 变体
（Mistral / Qwen2 / Gemma2）走 `LlamaSession`（`src/models/decoder_embedding.rs`），
f32 权重落到 `src/ops/kernel/f32/neon.rs::matmul_f32_vs_f32_neon`。

**SIMD 路径是有的**（`forward_f32_rows_dispatch` 会分派过去，`dot_f32` 也有 NEON
实现），所以不是「缺 SIMD 路径」，而是**那个 kernel 基本不是 SIMD kernel**：

```rust
let product = vmulq_f32(
    vld1q_f32(weight_ptr.add(row_off + index)),
    vld1q_f32(input_ptr.add(index)),
);
total += vget_lane_f32(vget_low_f32(product), 0);   // 立刻拆回标量
total += vget_lane_f32(vget_low_f32(product), 1);
total += vget_lane_f32(vget_high_f32(product), 0);
total += vget_lane_f32(vget_high_f32(product), 1);
```

文件头写着「4-wide FMA per inner iteration」，但实现里**没有向量累加器、没有 FMA**：
每 4 个元素做一次 SIMD 乘，紧接着 4 次 `vget_lane` 把结果抽回标量相加。
相对纯标量只省了乘法，省不掉抽取开销和标量累加。

同仓库的姊妹 kernel 是对的：

| kernel | 向量累加器 |
|---|---|
| `f32/avx2.rs`（`avx2_matmul_packed!` 宏）| `_mm256_fmadd_ps` + 双累加器 |
| `bf16/neon.rs` | `vdupq_n_f32` + `vfmaq_f32` + `vaddvq_f32` |
| **`f32/neon.rs`** | **无**，逐 lane 抽回标量 |

`f32/neon.rs` 的文件头原来写着：

> `TODO-005: once a CI target exposes aarch64, validate against the scalar reference`

而本仓库 CI **没有任何 aarch64 runner**，所以这个 kernel 从未被验证过。

**2026-12-13 更正**：仓库**现在有** aarch64 CI 作业（交叉编译 + QEMU），那句
「validate against the scalar reference」**已经做了** —— `f32/neon.rs` 的
`neon_matches_scalar_with_tail`（与 `forward_f32_rows` 对拍）与
`neon_tiled_matches_per_token_loop_bits`（逐位）现在每次 push 都在模拟器上跑。
⇒ **本条剩下的只是性能那一半**：这个 kernel 仍然没有向量累加器，所以 BGE 在
ARM 上拿不到 SIMD 收益；**不是「没被验证」**了。

#### 为什么写成这样（不能直接当 bug 改）

代码里有明确的动机：

> Keep the scalar left-to-right accumulation contract. A vector accumulator
> changes the rounding order enough to cross BF16 boundaries in the autoregressive
> depth decoder.

改成 `vfmaq_f32` 会改变求和结合律 → 数值不再与标量一致。所以这是**有意的精度选择
换来的性能放弃**，不是疏忽。

#### 影响面

- **BGE embedding 在 aarch64 上拿不到 f32 SIMD 加速**，性能接近标量
- 同样影响任何 f32 权重走这个 kernel 的 decoder 模型（本机是 aarch64）

#### 三个方案（未实施）

1. **照 `bf16/neon.rs` 用 `vfmaq_f32` + 4 累加器** —— 最快，但求和顺序改变，
   结果**不再 bit-exact**。embedding 的 cosine 相似度通常不受影响，但这是需要
   实测确认的判断，不是可以假定的。
2. **维持现状** —— 数值契约不动，aarch64 上没有 f32 SIMD 收益。
3. **分路径**：保留严格标量路径给自回归解码，另加一条 embedding 专用的 SIMD 路径。
   **这个方案最稳**——embedding 的容差天然比逐 token 解码宽，
   且不需要牺牲 decoder 的精度契约。

若要推进，先做实测：同一批文本比对三种方案的 embedding 余弦相似度与端到端
检索一致性，再决定。**不要在没有实测的情况下放宽 decoder 的求和契约。**

### TODO-031: Qwen3 resident Vulkan decode 在 aarch64 上的结论待独占设备复测（旧数据取自被占用的设备）

**状态**（2026-12-17 审阅更新）：**结论待复测** —— §2 那张 aarch64 表是 2026-10-21
在**另一个租户占着 79–92% 设备**的机器上测的（见
[TODO-039](#todo-039-pytorch-参照证明-gpu-路径不是实现得不好是设备被占着)：**同一天
写下的** TODO-039 判断「设备空闲时 GPU 在 8B 上应该能到 20 t/s 以上、也就是会赢过 CPU 的
11.1 t/s」，并写明「这两个边界都需要在**独占设备**上重新测一遍」）⇒ **「aarch64 打不过
CPU」目前是一条证据基础已失效的结论**，不是今天的结论。

两条前提也已经过期：

- 标题里的「**默认根本不启用**」—— F16 KV 的门在 2026-12-14 放开（见
  [COMPLETED_NOTES 4.34](COMPLETED_NOTES.md#434-f32-kv-的设备路径与-cpu-逐位一致差的那-1-ulp-来自-value-归约)），
  `src/models/qwen3/trunk/session.rs:533-552` 现在直接接受**默认的 F32 KV** ⇒ **今天在 aarch64
  上默认配置就走设备**（aarch64 的 score 归约不是 CPU 的 AVX2 8 通道树 ⇒ 末位有差，仍在
  0.05 质量门内）。
- §4 的「**Q4_K 没有 rows=1 专用 kernel**」—— `#184`/`#187`（2026-10-27/28）之后单行的
  Q4_K 走 `Q4_K_MATMUL_COOPERATIVE`（`src/vulkan/ops.rs` 的 Q4_K/Q5_K 单行分支）。

排查「Qwen3 为什么没有 GPU 加速」时挖出三层问题，从表面到根因。

#### 1. 默认配置下 `--gpu` 是静默空操作（已修，a66705f）

Qwen3 唯一的 GPU 路径是常驻 Vulkan 解码器 `Qwen3VulkanSession`
（`src/vulkan/qwen3.rs`），它**当时要求 F16 KV**。而 CLI 默认是 F32
（`src/app/text/runtime.rs:52` 的 `defaults::KV_FORMAT = KvFormat::F32`），
于是 `src/models/qwen3/trunk/session.rs` 里 `compute_policy.context()` 那段
直接落到 `None` 分支，**不报错、不提示**，全程 CPU 跑完，日志里还照样打印
`[GPU] Vulkan device: NVIDIA <GPU>`。

```rust
} else if compute_policy == ComputePolicy::Vulkan {
    return Err("Qwen3 Vulkan currently requires F16 KV".into());
} else {
    None          // Auto + F32：请求被静默丢弃
}
```

`a66705f` 改成明确提示并给出正确 flag。**在此之前，本文件之前所有关于
「Qwen3 GPU 加速」的结论都是无效的** —— 那些数字测的是 CPU。

> **后续（x86 + 独显实测）**：F16 KV 这个限制**本身**是历史的 —— 设备侧的 F32 KV
> 契约（`kv_write_f32` + `attention_scores_f32` + `attention_values_f32_kv`）早就
> 实现了，只是 Qwen3 这道门没跟着放开。现在门已放开（见
> [COMPLETED_NOTES 4.34](COMPLETED_NOTES.md#434-f32-kv-的设备路径与-cpu-逐位一致差的那-1-ulp-来自-value-归约)）：
> `--compute vulkan` 在**默认配置**下直接可用。RTX 3060 Ti 上实测默认 F32 KV：
> 设备 **57.6 t/s** vs CPU **39.4 t/s**（1.46×）。
>
> **`auto` 与 `vulkan` 都接管 F32 KV**：设备后来补了两个归约档（score 用 CPU 的
> AVX2 FMA 树、value 用 CPU 的顺序累加），x86 + AVX2/FMA 主机上整条前向与 CPU
> **逐位一致**（logits、KV cache、16 步 greedy token、128 token 的长生成全都相同）；
> 其它主机的归约顺序不同，差在末位，仍在 0.05 的质量门内。

#### 2. 即使显式 `--kv-cache f16`，GPU 也赢不了

在 aarch64 Vulkan 主机（int8 dot product: supported）上实测，
同一台机器、同一 prompt（220 词）、`--threads 8`、等待 load<3、
多次重复取中位数：

> **这张表的数据来源与今天的代码、与这台机器独占时的样子，都对不上**
> （2026-12-17 审阅补注）：
>
> - **测量日期 2026-10-21**（表最后一次改动是 `9ddf79f1`）。当时算子表 **33** 个
>   shader，今天 main 上 **111** 个 ⇒ 中间换过 F32 KV 设备路径、Q4_K 单行协同核、
>   Q8_0 协同/tiled 核、MoE 投影分组、屏障收窄…… **这张表描述的是 2026-10-21 的代码**。
> - **口径是显式 `--kv-cache f16`**；今天的默认是 F32 KV ⇒ 走的是另一条设备路径
>   （attention 的归约档不同）⇒ 数字不能直接搬。
> - **设备不是独占的**：TODO-039 记着测量期间另一个租户占着 79–92% 的设备 ⇒ 这张表
>   既是「旧代码」的结果，也是「被占设备」的结果，**两个变量都没被隔离**。
>
> ⇒ **引用这张表时必须带上这三个限定**，否则会被当成「aarch64 的硬件属性」。

| 模型 | 大小 | 生成 ratio (GPU/CPU) | 端到端 ratio | wall CPU | wall GPU |
|---|---|---|---|---|---|
| Qwen3-0.6B-Q8_0 | 0.6G | 0.46x | 0.34x | 2.8s | 8.7s |
| Qwen3-0.6B-Q4_K_M | 0.4G | 0.11x | 0.11x | 3.9s | 33.8s |
| Qwen3-0.6B-BF16 | 1.1G | 0.38x | 0.43x | 5.9s | 15.7s |
| Qwen3-4B-Q4_K_M | 2.3G | 1.08x | 0.14x | 15.7s | 113.4s |
| Qwen3-4B-Q8_0 | 4.0G | **1.08x** | 0.56x | 16.8s | 31.2s |
| Qwen3-8B-Q4_K_M | 4.7G | 0.19x | 0.11x | 35.1s | 398.5s |
| Qwen3-8B-Q8_0 | 8.1G | **1.02x** | 0.54x | 49.0s | 100.1s |
| Qwen3-14B-Q4_K_M | 8.4G | 0.97x | 0.56x | 72.7s | 138.0s |

两个独立的结论：

- **生成（steady state）在 4B 以上才勉强追平**，逐次 ratio 紧密聚在 1.0 附近
  （4B Q8_0: 1.28 / 1.00 / 0.98；8B Q8_0: 1.00 / 1.02 / 0.94），
  **不是加速，是持平**。
- **端到端在所有尺寸上都是输的**（0.11x ~ 0.59x）。因为常驻解码器要先
  付一次性启动成本：~0.4s 的 pipeline JIT + 把整个权重上传进显存。

启动成本拆解（Qwen3-0.6B-Q8_0，`RMI_SETUP_TRACE`）：

```
Qwen3Ops::new (pipeline/descriptor)  211.0 ms
权重上传+bind  633.5 MB               169.0 ms
core_contract 校验                     31.5 ms   ← 已是 OnceLock memoize
q8_0_activation_contract 校验           6.4 ms   ← 同上
```

契约校验那两项**已经**是 `OnceLock::get_or_init`，只跑一次，没有优化空间；
pipeline JIT 和权重上传是一次性 CLI 进程无法摊销的成本。

#### 3. 根因：dense GEMM 在 M 很小时被饿死

用 `RUST_GPU_SUBMIT_TRACE` 测 Qwen3-8B-Q8_0 的 prefill：
一次 prefill 只产生 ~36 次 submission（**分块是合理的**，不是提交过碎），
但每次 `wait` 平均 **188 ms**，而驱动调用 `submit` 只有 35 µs。
即整条链路的开销不在提交，而在 GPU 执行本身。

折算下来整趟 forward 对 8GB 权重只跑到约 **1.2 GB/s 有效带宽**；
而同一块卡上 LM head 那一类（`rows=1`, `n_out` 很大）能跑到 22 GB/s。
差别在于 **M（行数）**：prefill M≈60、decode M=1，对 GPU 来说都太小，
填不满 SMs，既算不出强度也吃不到带宽。

对比同机 CPU：8B prefill 11.3 t/s vs GPU 5.7 t/s —— **CPU 快一倍**。
这台机器的 CPU（含 AVX2/FMA 路径）在这个工作负载上就是比这条 Vulkan
dense 路径强。

> **（2026-12-17 补注）** 这一节的三个数（1.2 GB/s 有效带宽、22 GB/s 的 LM head、
> 8B prefill 11.3 vs 5.7 t/s）与 §2 出自**同一次测量**：2026-10-21、同一台
> **被另一个租户占着 79–92% 设备**的机器（见 TODO-039）。根因分析本身仍然成立
> （M 太小 ⇒ 填不满 SMs ⇒ 既算不出强度也吃不到带宽），但**那三个数要在今天的
> 算子集（111 个 shader）上重测**才值得引用 —— 复测清单第 3 项。

#### 为什么先不写「按模型大小决定是否上 GPU」的阈值

本来想用上面的表定一个尺寸阈值，但数据不支持：**4B 以上生成只是持平，
没有出现真正的交叉点**，而且持平的区间里 e2e 依然全输。也就是说
「小模型不上 GPU」这个结论虽然成立，但真正的问题是
**常驻 dense 路径本身在这个硬件上就没赢过**，加阈值只能掩盖症状。

要真正修好，得动 dense GEMM kernel 本身（M 小的时候的 tiling / split-K），
那是重写 shader 的量级，不适合在没有回归基线的情况下顺手做。

#### 附带记录

- **Q4_K_M 在 GPU 上尤其糟**（8B: 0.19x，wall 398s）。
  `GpuMatmulMode::Dot`（GEMV/split-K 路径）只对 F16/BF16 存在，
  Q4_K 只能走 `Prepared` -> `Q4_K_MATMUL`，没有 rows=1 专用 kernel。
  这和 `7750eeb` 里 LFM2.5 MoE 的结论是同一件事的两个入口。
  **（2026-12-17 更正）**：后半句「没有 rows=1 专用 kernel」**已过期** —— `#184`/`#187`
  之后单行的 Q4_K/Q5_K 走 `Q4_K_MATMUL_COOPERATIVE`/`Q5_K_MATMUL_COOPERATIVE`
  （`src/vulkan/ops.rs` 的 Q4_K/Q5_K 单行分支：把块的归约拆到 8 个 lane，列宽 ≤ 4096）。
  ⇒ Q4_K_M 那几行（0.11x / 0.19x）**要在今天的代码上重测**，不能直接引用。
- **8B-Q8_0 的 GPU 运行峰值 RSS 约 18.7 GB**，超过 15 GiB 预算；
  一次性 CLI 同时持有 mmap 权重和显存副本是原因之一。

#### 复测清单（2026-12-17 定；待独占的 aarch64 设备）

前置：恢复那台**aarch64 NVIDIA 共享内存机器** 的访问 —— `192.168.0.143`(N150)
主机密钥不认、`192.168.0.193`(微星) 不认本机 key；`radeon-cloud` 是 AMD W7900，
不适用。**独占**是硬要求：这张表的历史数据就是被占设备测出来的。

| # | 要量的 | 口径 | 判据 |
|---|---|---|---|
| 1 | Qwen3-0.6B / 4B / 8B 的 Q8_0（另加 Q4_K_M、BF16）设备 vs CPU 的**生成**与**端到端** ratio | 今天的 main；**默认 F32 KV**（§2 是 F16 口径 ⇒ 另跑 F16 KV 作对照）；8 与 16 线程；**ABBA 交错**；多次取**中位数** | 独占时 8B 上 GPU 仍输 ⇒ §2 的结论成立，改写成「共享内存 aarch64 的硬件属性」，并把 TODO-039 的 20 t/s 预测标为不成立；独占时 GPU 赢 ⇒ **§2 那张表作废**，结论改成「此前的差距是被占设备的伪影」 |
| 2 | **设备占用** | 每次跑都采样 `nvidia-smi` 的利用率，占用率做成表格的一列而不是脚注 | 这正是 TODO-039 缺的那一列 |
| 3 | §3 的根因（dense GEMM 在 M 小时被饿死、1.2 GB/s 有效带宽、CPU 更快一倍） | 今天的算子集（111 个 shader）重测 lm_head 与其余投影形状 | 根因变了就改写 §3 |
| 4 | 端到端启动成本 | `RMI_SETUP_TRACE` 拆 pipeline JIT 与权重上传 | 算子 33 → 111 ⇒ JIT 只更贵 ⇒ e2e 只会更亏（这条目前是推论，要量） |

口径提醒：这张表用**中位数**，不用最小值 —— 仓库里有前例（分组前 16 次里混进一个
3998 ms 的离群值，最小值会把它翻过来）。另外 §2 那张表是 `--kv-cache f16` 下的，
今天的默认 F32 KV 在 aarch64 上**末位与 CPU 不同**（score 归约档不同，
`src/vulkan/ops.rs:5587` 的 `enable_f32_kv_cpu_reductions` 会打印那行说明）⇒
复测时用**同权重、同格式**的两条路径比，不要把 F32 的设备结果和 F16 的历史数字混着比。

### TODO-034: Z-Image GPU 路径罕见地不可复现（同 seed 约 1/20 次输出不同）

在 aarch64 上交替跑同 seed 的 Z-Image 256×256 八步，**大约每 20 次有一次输出不同**。
幅度很小：mean|Δ| 1.2/255、PSNR 41.5 dB（不是坏图，是舍入级差异），
其余各次逐字节一致。main 与 unified 分支都出现过，unified 修复前后都出现，
所以**不是本次 push constant 特化引入的**。

`main` 的历史记录里已经有同类现象（`docs/usage/z-image.md`「host 写 → device 读的
barrier」一节）：arena 是 CPU 直接写、shader 直接读的映射内存，缺失
HOST→COMPUTE barrier 时能否看见写入只取决于速度；旧 kernel 每次 dispatch 约 700 ms，
写入总来得及被「看见」，tiled kernel 约 64 ms 就可能错过。该记录同时说 512×512 才会
复现、256×256 逐位一致——**现在 256 也会出现，说明 tiled 化之后窗口更窄了**。

需要做的事：

1. 在 `VulkanContext::host_write_barrier` 之外，找出**哪一类** host 写入没有对应的
   barrier。`zimage_projection_kernel_costs`（`src/vulkan/ops.rs`，`#[ignore]`）
   可以先复现到单 kernel：同一形状连续录制多次，比较读回的激活是否逐字节一致。
2. 目标是让 256 与 512 都逐字节可复现，再谈「GPU 与 CPU 逐位一致」。
   在此之前，任何「GPU 输出逐字节一致」的测试结论都要注明运行次数。

### TODO-038: CPU/GPU 自动分发应该按实测选后端，而不是按模型大小

在 aarch64 上把 Qwen3 的 Q8_0 从 0.6B 扫到 8B（同 prompt、greedy、16 线程，
线程池修复后的构建）：

| 模型 | 每 token 权重 | CPU gen t/s | GPU gen t/s | CPU prefill t/s | GPU prefill t/s |
|---|---|---|---|---|---|
| 0.6B | 0.54 GB | **121.2** | 52.8 | **346.9** | 25.9 |
| 4B | 3.74 GB | **23.1** | contract 失败→CPU | 1.3 | — |
| 8B | 7.57 GB | **11.1** | 9.2 | **14.0** | 4.3 |

**没有出现 GPU 超越的点**，但差距随尺寸收窄：0.6B 差 2.3×，8B 差 1.2×。

把两边换算成有效带宽（每 token 把整个权重集读一遍）：

| 模型 | CPU GB/s | GPU GB/s |
|---|---|---|
| 0.6B | 65 | 28 |
| 8B | 84 | 70 |

于是结论是：**GPU 解码是带宽受限的，而它只跑到 70 GB/s；CPU 在同一台机器上跑到 84 GB/s。**
`qwen3_decode_gemv_bandwidth`（`src/vulkan/ops.rs`，`#[ignore]`）在真实解码形状上
量到 lm_head 一次 661 MB 的 GEMV 最快 8.9 ms（74 GB/s），其余形状 10–52 GB/s，
小矩阵被每次 dispatch 的固定开销吃掉。

**但这个 GPU 数字是带偏的**：测量期间另一个租户占着 85% 的 GPU（root 的 python，
96 GB 显存），nvidia-smi 采样 79–92%。GPU 这边还没拿到空闲机器，所以
「GPU 在大模型上能不能反超」在这台机器上无法判定。

因此自动分发的策略应当是**实测驱动**，不是按尺寸猜：

1. **先量设备忙不忙**。本机 GPU 常驻 85% 利用率时，GPU 路径在任何尺寸都不该被选中。
   可以用首 token 的实测延迟对比 CPU 基线，落后就回退——现在只有**算子级精确性**的
   contract 门（`src/vulkan/ops.rs` 的 `check_attention_scores_match_cpu_reduction` /
   `check_softmax_f16_rounding` / `check_attention_value_reduction` / Q8_0 tie-even /
   Q8_K 精确性），它的**效果**是让设备路径与 CPU 逐位一致（整模 logits relative L2 = 0，
   见 [UNIFIED_COMPUTE_VALIDATION.md](UNIFIED_COMPUTE_VALIDATION.md)），**但没有「谁更快」的门**。
2. **把 setup 成本算进去**。host→device 上传实测只有 5–9 GB/s（PCIe 路径在这台
   统一内存机器上不快），8B 的 7.5 GB 权重上传就要 1 s 起步；一次性的 CLI 短跑
   永远摊不平，serving 才能。策略需要知道预期 token 数。
3. **contract 门先修**。4B 现在直接被拒（合同门），在数值对齐修好之前，
   任何尺寸相关的策略表都是空谈。
   **门的口径要说清**：它是**逐位硬拒**（设备与 CPU 的算子输出不一致就整模拒用），
   而**同一份量化漂移在别的架构上已经被接受**（[UNIFIED_COMPUTE_VALIDATION.md](UNIFIED_COMPUTE_VALIDATION.md)
   第 110–112 行：设备 Q8_0 kernel 与 CPU 本来就不逐位一致，那套漂移在这些架构的纯文本路径上
   已被接受）⇒ 两条出路，判据上都能站住：(a) 把设备算子修到与 CPU 逐位一致；
   (b) 把门从「逐位硬拒」改成「**误差界 + 记录漂移**」，与已接受漂移的架构一致。
   **倾向 (a)**：这个门保护的是「设备的归约/舍入契约与 CPU 不同」这类差异，改算子比放宽门划算；
   而设备路径的**验收**判据本来就该是误差界（[GGML_PARITY_BOUNDARY.md](GGML_PARITY_BOUNDARY.md)），
   逐位在这里是**诊断手段** —— 顺带记一句取舍：(a) 保留「同一个输入在两个后端给同一个答案」
   这个更强的产品性质，(b) 放弃它、只保证误差界内。

顺带记一条实测的坑：这台机器上任何「GPU 更快/更慢」的结论都必须附带
**当次测量的 GPU 利用率**，否则数据没有可比性——合同门/线程等待/自动分发这几条里的数字都受此影响。

### TODO-039: PyTorch 参照证明 GPU 路径不是「实现得不好」，是设备被占着

用原始 safetensors 权重跑 PyTorch（`tools/oracle/qwen3/pytorch_qwen3.py`，
bf16，greedy，64 token），和本仓库的两条路径同台对照：

| 模型 | PyTorch CUDA bf16 | 我们的 Vulkan GPU (Q8_0) | 我们的 CPU (Q8_0) | PyTorch CPU fp32 |
|---|---|---|---|---|
| Qwen3-0.6B | 24.7 t/s | **52.8 t/s** | 121.2 t/s | 2.4 t/s |
| Qwen3-8B | 4.2 t/s（15.6 GB/token） | **9.2 t/s**（7.6 GB/token） | 11.1 t/s | — |

**我们的 Vulkan 路径比同卡 PyTorch 快 2.1–2.2×**（Q8_0 把每 token 的字节数减半，
kernel 也够快），所以「GPU 输给 CPU」**不是实现问题**。

真正的原因是带宽比：GPU 有效读取 70 GB/s，CPU 84 GB/s，而 GPU 这 70 GB/s 是在
**另一个租户占着 85% 设备**的情况下拿到的（nvidia-smi 采样 79–92%）。aarch64 的
DRAM 峰值在 273 GB/s 量级，设备空闲时 GPU 路径在 8B 上应该能到 20 t/s 以上，
也就是**会赢过 CPU 的 11.1 t/s**。

所以自动分发的正确形状是「按实测选」，而不是「按大小猜」：先量设备占用与首 token
延迟，落后 CPU 就回退。0.6B 上 GPU 无论如何都输（小模型权重装不进 cache，
CPU 直接吃 LPDDR），8B 以上在设备空闲时才可能赢——这两个边界都需要在
**独占设备**上重新测一遍。

顺带把 PyTorch 的输出也记下来：Q8_0 的 greedy 文本与 bf16 参考在十几个 token 后
就分叉（CPU 路径与 GPU 路径之间也分叉），这是量化 + 非逐位一致的正常表现，
不是 bug 的证据；要判对错得用同权重的 llama.cpp 参照（4B 的 contract
失败同理）。

### TODO-040: Astronex GPU 路径在同 seed 下不可复现（aarch64，2026-10-21）

同一个二进制、同一个 prompt、同一个 `--seed 42`，两次 GPU 跑出来的
256x144 视频逐帧 PSNR 只有 18.4–19.2 dB；把采样后的 latent 导出来
（`RMI_ASTRONEX_LATENT_OUT`）对比，61,440 个元素里有 61,439 个不同，
最大绝对差 1.78（latent 本身最大幅值 8.66）。差异在 VAE 之前就出现，
所以 VAE 和文本编码器都不是源头。

已经排除的：

- online attention kernel 与 BF16 投影 kernel **单独**反复调用都逐位一致
  （`examples/astronex_gpu_determinism.rs`）；
- 文本编码器里第一个出现差异的算子**永远是 GPU 投影**：输入哈希相同、
  权重相同，输出哈希不同（`examples/astronex_text_determinism.rs`）；
- 关掉 GPU matmul（`RUST_GPU_MIN_OUTPUTS`）或把 `ComputePool` 降到单线程，
  文本编码器就完全可复现 → CPU 路径和线程池自身的归约都不是源头；
- 差异是**间歇性**的：有些次编码逐位相同，而且首次出错的算子在几次运行之间会移动。

一个已知但未修的规范问题：`src/vulkan.rs` 的 `host_write_barrier` 是在
`begin_commands` 里记录的，位置在它本该覆盖的 host 写**之前**（权重上传与
输入写都在其后）。把屏障挪到 dispatch 之前能降低发生率但不能根除，
所以 host→device 可见性不是唯一原因。

下一步：在**独占设备**上重测（这台 aarch64 机器有另一个租户占着 65 GB 和 79–92% 利用率），
确认是驱动/内存压力导致的偶发，还是我们自己的同步缺口。

### TODO-042: Astronex 权重契约的 pinned commit 不公开

转换器的形状契约来自 `references/astronex-world-contract`，钉在
`dec4ec502f7113a1ab07b78ae40a7ac1b88b2eeb`；这个 commit 不在
`github.com/Astronex-Robotics/Astronex-World` 的任何 ref 里，也不在
gouzil/rust-model-inference 的远端分支里。本地只能用下载到的 safetensors
自己生成 header，等于 denoiser/VAE 的形状 pin 变成自证（张量数
898/242/196、dtype、`model.*` 前缀和 UMT5 的硬编码形状仍然生效）。
要么把契约 header 随仓库分发，要么让转换器在缺契约时明确报「未钉住」而不是静默通过。

顺带记一条：官方图的 trace 在本机跑到第 1,438 个 checkpoint（整个文本编码器 +
denoiser 大部分）后停在 `NotImplementedError: Uncovered floating factory:
linspace.default` —— scalar oracle 的算子白名单没覆盖 `linspace`（solver 的
timestep 网格），不是权重或图的问题。要跑完整官方图 trace，得先给 oracle 补
`linspace` 的白名单条目。

### TODO-044: Mage-Flow 的 GPU 路径 run-to-run 不确定，投影的 dispatch 结果偶发不完整

排查 BF16/F32 Prepared 新路径（TODO-043）时顺带发现的独立问题，2026-10-23。

**现象**：同一二进制、同一 seed、同一 prompt，Mage-Flow 在 GPU 上连续跑的结果互相
不同：512×512 对 CPU 参考的 PSNR 在 13.3 / 16.1 / 18.6 / 29.5 dB 之间跳，最差的
一次只剩 11 种颜色；256×256 连续六次跑出六个不同的文件。CPU 侧完全可复现（两次
CPU 跑 md5 相同）。

**定位工具**：`RMI_GPU_CPU_CHECK=1` 让每个 GPU 投影与 CPU 内核对拍（同一个权重、
同一份输入）。两种求和顺序不同，正常投影的相对差在 1e-6 附近；设备交回 arena
的旧内容时是 1.0；dispatch 只跑了一部分时落在两者之间。

**故障模式**：某个投影的 GPU 结果与 CPU 参照毫无关系（相对差 1.0，输出全零或
一半是零），**而在同一个 runtime 上立刻重算一次就对了**。这排除了权重、输入与
kernel 逻辑：三方仲裁（GPU / CPU NEON / f64 参照）显示三者都准，真实 BF16 权重
下 GPU 的相对误差 3.9e-7、CPU 的 1.2e-7。异常与形状无关，出现在 text 流
（rows=20）上，因为它的 dispatch 最短、最快完成。

**已排除**：kernel 逻辑（f64 参照下精确）；单算子非确定（真实权重 400 轮逐位
相同）；形状交替与多形状交错（144 个真实形状 × 4 轮逐位相同）；命令提交顺序
（`TokenCommands` 持 `context.mutex`，`submit_commands` 真的 `wait_for_fences`）；
CPU 并发（`--threads 1` 同样复现）；host 写可见性（屏障、`flush_mapped_memory_ranges`、
`vkInvalidateMappedMemoryRanges`、把 host 写提前到录制之前，四种手段都试过）；
pipeline JIT（共享 pipeline 后仍然复现）。

**已实施的修复**（把异常率从 18/2700 降到 1~2/2700）：

- **投影复用**（`src/models/diffusion/mage_flow/dit.rs`）：Denoiser 之前每个
  linear 都新建 `Linear`，于是每个投影都新建一次 runtime、一次 arena、一整套
  operator pipeline。现在投影建一次就复用。
- **operator pipeline 按设备共享**（`src/vulkan.rs`）：每个 arena 各编译一遍
  全部 shader，denoiser 每步要付一百多次编译的代价。
- **host 写提前到录制之前**（`src/vulkan/ops.rs`）：`begin_commands` 里的
  HOST→COMPUTE 屏障本该给 host 写排序，但权重上传与激活拷贝都落在它之后。
- **`flush_mapped` / `invalidate_mapped`**（`src/vulkan.rs`）：映射内存的写与读
  各自显式刷新/失效，不再只依赖 coherent 语义。

### 第二轮排查（2026-10-26）

**校验层**：机器上有 Khronos 校验层
（`/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json`）。在
`src/vulkan.rs` 里加了 `RMI_VULKAN_VALIDATION=1`（启用层 + `VK_EXT_debug_utils`
messenger + `VK_EXT_validation_features` 打开同步校验）后：

- 校验层能加载、能报消息（证明 messenger 与特性都生效）；
- 我们的 Vulkan 用法**没有报任何违规**；
- 但层开启后 NVIDIA 驱动在 `vkCreateComputePipelines` 里崩了：SIGTRAP 落在
  `libnvidia-gpucomp.so` 的着色器编译器里（GPU-AV 关掉也一样崩）。这是驱动侧的
  编译器缺陷，不是我们的用法问题，所以这条路查不下去。

**窄投影探针的假阳性**：`bf16_prepared_activation_round_is_visible` 一度报
4000 轮里失败 16 次。查下来是**探针自己的归一化 bug**——它用第 0 轮的量级当分母，
而输入每轮都在变大（`base + round * step`），于是健康的 1e-6 被放大成 1e-2。
改成每轮按当轮量级归一、并用精确参考代替外推参考后，**4000 轮 0 失败**
（rows=20 与 rows=256 各测）。结论：单投影的窄路径其实是健康的，之前那批
"失败" 全是探针假阳性。

**真正的漏网之鱼**：分歧不在 DiT，也不在单个投影，而在**VAE 解码器**。
逐阶段校验和（`RMI_MAGE_VAE_CHECKSUM=1`）显示 DiT 的投影与注意力逐位相同，
第一个分歧出现在 `pipeline.dec_net.res_blocks.*.mlp.0` 与
`pipeline.y_embedder_x`——这些是 **VAE 里没走校验的算子**（VAE 的 `linear` 用的是
`forward` 而不是 `forward_verified`，VAE 的卷积完全没有校验）。

**损坏形态**（`RMI_GPU_VERIFY_TRACE=1` 打出的形态表）：

| 形状 | 不同的元素 | 受影响的行 | 最差行的错列数 |
|---|---|---|---|
| rows=6, n_out=3072 | 18432/18432 (100%) | 6/6 | 3072 |
| rows=256, n_out=8192 | 1866527/2097152 (89%) | 256/256 | 7478/8192 |
| rows=65536, n_out=32 | 1635183/2097152 (78%) | 65536/65536 | 32/32 |

即：损坏是**整片**的（一个 dispatch 的结果整体不对），不是零星几个元素。

**已实施的修复**（把 16 次相同结果从 3/10 提到 19/20、14/14、10/10）：

- **VAE 的 `linear` 改走 `forward_verified`**（`src/models/diffusion/mage_flow/vae.rs`）。
- **卷积也做校验**（`src/models/diffusion/dreamx/kernels.rs`）：新增
  `conv3d_matches_cpu`，抽样 512 个输出元素与 CPU 卷积对拍；不对就重跑
  （`GPU_RETRY_LIMIT = 3` 次），仍旧不对就整块交给 CPU 卷积。同时把 CPU 卷积
  主体抽成 `conv3d_cpu` 供两条路径共用。
- **注意力校验加密**：每个 token 的每个 head 查 8 个元素（原来只查 1 个），
  设备只坏掉 head 的一部分时原来会漏。
- **投影校验加密**：每行查 32 个散布列 + 16 个连续列（原来 8 + 0），
  连续块用来抓"一整段连续列错"而散布列用来抓零星错列。
- **两级门禁保持不变**：默认 `--gpu` 仍然拒绝，`RMI_GPU_UNSAFE=1` 放行。

**Iris 的路径（2026-12-07）**：ABot-World 0.5 Iris 在第二台 aarch64 + NVIDIA 主机上
复现了同一形态的失败 —— 严格 Vulkan 路径 8 次里坏 2 次，**第一个出错的检查点是
umT5 文本塔**（`iris.text`），不是 DiT。坏掉的投影没有自带的修复：共享的
host-driven group 投影没有逐投影核对，文本塔走的是普通 `Linear::forward`。
修法沿用本条已有的两件武器：`LinearExecutor` 增加可选的设备结果核对（抽样 +
重试一次 + 仍旧不对就整组交给 CPU），Iris 的 DiT 打开它；文本塔改走
`forward_verified`（经由 `DreamXTextEncoder` 自己的开关，默认关闭，Iris 打开）。
CPU 路径不受影响（核对只在设备返回结果之后才做），严格 Vulkan 的墙钟时间约
+65%（100 s → 165 s / 次，64 × 32 夹具）。修好后 24 次连续严格 Vulkan 全部
86/86。**注意**：仓库自带的 `Linear::forward_verified` 是单投影路径，group 路径
此前一直没有这层保护，其它模型若走 group 也同样暴露。

**第三轮：抽样密度才是关键**。上面两轮修复把相同结果从 3/10 提到 19/20、24/30，
剩下的漏网之鱼用逐阶段校验和定位到 `pipeline.dec_net.cond_embed`
（rows=256, n_in=384, n_out=8192）——一个**投影**，而且差异极小
（和的相对差 4.4e-5，平方和的相对差 4.1e-5）。反推出大约**几百个元素**散落在
两百万个元素里，不是整片损坏。

抽样抓不住这种损坏：

- 投影检查每行只看 48 列（32 个散布列 + 16 个连续列）。两百万个元素里散落几百个
  错值，每行命中的概率只有 0.6%，256 行合起来也只有 37% 能抓到。
- 卷积检查抽 4096 个元素。98304 个元素里一个 64 元素的 tile 只有 33% 被命中，
  而乘法步长采样还可能整块整块地跳过。**把卷积抽样从 512 提到 4096 之后，
  24 次跑出 23 次相同**——卷积这一路的口子就是这样补上的。

修投影的办法是**换一种抽样方式**：除了"每行抽几列"，再加"**挑几行把每一列都
看一遍**"。散落的错值只要落在这几行里就一定看得见。`GPU_CHECK_ROWS = 4` 时
每次跑 1 分 10 秒（比加检查之前的 1 分 22 秒还快，因为重试少了），**30 次跑出
30 次相同**；`GPU_CHECK_ROWS = 16` 时 18/18 相同，但一次要 2 分 20 秒，比纯 CPU
（2 分 53 秒）快不了多少，不划算，所以取 4。

注意力检查同样加了一段连续维度（`GPU_ATTENTION_CHECK_BLOCK = 16`），抓"一个 head
里连续几个维度错"的情况。

**校验层那次的结论**：`RMI_VULKAN_VALIDATION=1` 打开校验层后，我们的 Vulkan 用法
**没有报任何违规**；但层一开，NVIDIA 驱动就在 `vkCreateComputePipelines` 里
SIGTRAP（落在 `libnvidia-gpucomp.so` 的着色器编译器），关掉 GPU-AV 也一样崩。
这是驱动侧缺陷，所以"用校验层定位到具体违规"这条路走不通。

**co-tenant 不是原因**：机器上的另一个租户后来退出了（`nvidia-smi` 显示 0% 利用率、
只有 Xorg），损坏照样出现，而且频率没有下降。

**第四轮：抽样的形状比密度更要紧**。把投影检查改成"按输出铺开"之后，正确率反而
掉到 22/24——因为采样被组织成了 1024 个**宽 64 列**的块，块空间只被覆盖了 8.3%。
改成**宽 8 列**的块之后，同样 65536 个样本能覆盖 67% 的块空间，正确率回到
**24/24、24/24（两批共 48/48）**。教训：抽样的**密度**一样时，**样本怎么组织**
决定了能覆盖多大的空间。

顺便量到了两个数（`RMI_GPU_VERIFY_TRACE=1` 会在跑完后打印）：

- 健康投影与 CPU 内核的最大相对差：**5.6e-6**；
- 损坏的投影与 CPU 内核的相对差：**7.8e-2**。

也就是说检查的阈值（1e-4）夹在中间很宽裕，**漏网跟阈值无关，是抽样没盖到**。
另外用这些数字可以把"损坏"和"求和顺序不同"分开：两者差三个数量级。

**检查本身也要并行**。检查原来是一个线程里的循环，一次跑要 2 分 38 秒（比纯 CPU
的 2 分 53 秒快不了多少）。把检查改成用 `ComputePool` 分给 16 个线程以后，
一次 1 分 36 秒。**卷积**的检查同理（`GPU_CONV_CHECK_SAMPLES = 65536`，
同样铺开采样）。

**六个变体在 GPU 上的实测**（256×256，各自的真实步数/CFG）：

| 变体 | 配置 | 结果 |
|---|---|---|
| base | 2 步 CFG 5 | **72/72 逐位相同**（三批 24/24 + 24/24） |
| flow | 8 步 CFG 5 | 3/3 逐位相同；与 CPU 参考的 **PSNR 81.24 dB** |
| turbo | 4 步 CFG 1 | 3/3 逐位相同 |
| edit | 4 步 CFG 1 + 参考图 | 3/3 逐位相同 |
| edit-turbo | 4 步 CFG 1 + 参考图 | 3/3 逐位相同 |
| edit-base | 8 步 CFG 5 + 参考图 | **未测**（CPU 上就要 11 分 40 秒，测的时候机器被别人占满） |

健康样本与 CPU 参考的 PSNR 是 **80 dB 上下**，损坏样本是 26~36 dB，所以 flow 的
81.24 dB 说明 GPU 结果的内容也是对的，不只是"自己跟自己一样"。

单次 1 分 36 秒（CPU 路径 2 分 53 秒）。CPU 路径的输出没有变（md5 与基线一致）。
门禁文案仍然写着 "not reproducible"，因为这不是数学保证，只是"这段时间内没再
看到不一样的"。

#### 第二次排查（2026-10-24）：投影偶发出错已经能复现

这一轮把故障缩小到一个具体形状，并拿到了一个能稳定复现的用例。

**可复现用例**：`src/ops/kernel/vulkan.rs` 里的
`bf16_prepared_narrow_projection_survives_many_rounds`，用真实的
`transformer_blocks.8.attn.to_k.weight`（n_in=3072、n_out=3072、rows=20）反复调用，
每次与 CPU 内核比对。`PROBE_ROUNDS=4000` 时失败率约 1/667，与真实流程里
2749 次调用出现 1 次严重错误同量级。**这是之前所有探针都复现不出来的原因：
400 轮根本命中不了 1/667 的事件。**

**失败形态**：

- 每次失败，20 行全部有误差，但「整行全零」的行是随机子集，且偏向行号大的一侧；
- 错值既不等于「只用输入前一半 k 的结果」，也不等于「只用后一半 k 的结果」
  （匹配数为 0），所以不是输入的某一段坏掉；
- 第一次算出的元素总是对的，说明 dispatch 本身跑起来了。

**GPU 路径本身是确定的**：同一进程里连续四次 256×256 完整流程，第三与第四次
逐位相同，对 CPU 参考的 PSNR 达到 80.13 dB（差异只来自 GPU 与 CPU 的求和
顺序不同）。另外两次分别是 26.51 dB 与 36.05 dB，正好对应投影出错的那一档。
所以状态是「好窗口」与「坏窗口」：好窗口里 GPU 与 CPU 逐位一致，坏窗口里某一个
投影出错，之后整条采样链被污染。

**这一轮排除的**：

- **系统内存压力**：另一租户从 74 GB 降到 36 GB、系统可用内存从 42 GB 升到
  79 GB 时，坏窗口依然出现；
- **GPU 竞争强度**：平均利用率 84% 的窗口里 4000 轮零失败，而利用率更低的
  窗口反而失败 6 到 8 次，两者无对应关系；
- **主机写的可见性**：`begin_commands` 里的 HOST→COMPUTE 屏障本来就盖住了权重
  上传（上传发生在屏障之前），另外还加了 `flush_mapped_memory_ranges` 与
  `invalidate_mapped_memory_ranges`，三重保护下仍然出错；
- **kernel 逻辑与投影复用**：f64 参照下 GPU 精确，复用投影把真实流程的异常率从
  18/2700 降到 1/2749。

**这一轮的处置**：GPU 路径改成两级。

- 默认仍然拒绝 `--gpu`，错误消息直接说明原因与开关名；

**2026-11-11 的复测**（本机 aarch64，`RMI_GPU_UNSAFE=1` 放行，256×256 / 4 步 /
CFG 1 / seed 42）：连跑 **6 次，PNG 逐位相同**（6 个 md5 一致），这是 TODO-044
记下「相同结果」之后的又一次观察。门禁**仍然保留**：TODO-044 自己写明这
不是数学保证，只是「这段时间内没再看到不一样的」，而本条的根因（设备投影
偶发整片出错）至今没有定位到具体成因。6/6 不能替代那个定位。

对照：同一台机器上 ERNIE-Image 的设备路径（[TODO-073](#todo-073-ernie-image-的设备路径--剩-k-quant-的-dit-设备-kernel)）
也是连跑 3 次逐位相同 —— 说明「可复现」这条门禁判据本身是可测的，
Mage-Flow 缺的仍然是根因，不是证据。
- `RMI_GPU_UNSAFE=1` 放行 GPU，速度约为 CPU 的两倍（256×256 约 1.5 分钟对 2 分
  53 秒），代价是结果不保证可复现；
- 采样器每步检查 latent 是否还可用（非有限或整体塌成零就拒绝），被拒绝时
  自动用 CPU 重采样（`ComputePool::disable_gpu_matmul_for_scope`），因此最严重的
  坏窗口会变成「慢但正确」而不是一张平涂图。CPU 路径逐位不变。

**下一步**：

- 用 `examples/mage_conditioning_probe.rs` 可以把两半分开验：Qwen3-VL 的 prefill
  与 DiT 的一步各自连跑三次都逐位相同，所以问题不在条件编码，也不在单步；
- 复现依赖「窗口」，因此要在无邻居的机器上连续跑 `PROBE_ROUNDS=4000` 若干轮，
  抓住一个坏窗口再抓现场；一旦能在受控环境里复现，就可以在 `float_matmul_tiled`
  里加一个校验和来定位是哪些 workgroup 没写；
- `RMI_GPU_CPU_CHECK=1` 现在会打印每个投影与 CPU 的相对差（健康值在 1e-6 附近），
  两次运行对比即可找到第一个出错的投影。

**下一步**：

- 这台机器是共享的：另一租户的进程占 74 GB 统一内存、GPU 利用率 93%、
  系统内存可用仅 42 GB。**先在没有邻居的时段复测**，再判断剩下的是驱动问题
  还是代码问题。
- 若要继续查，需要一个能在真实流程里稳定复现的用例：探针（144 形状 × 4 轮）
  始终不复现，只有完整的 Mage-Flow 流程会。下一步应把「文本编码器的 GPU
  prefill 之后」这一段纳入复现范围——这是真实流程与探针之间最后没被覆盖的差异。
- `src/models/diffusion/dreamx/kernels.rs` 里的 `RMI_GPU_CPU_CHECK=1` 就是为
  继续查这件事留的开关。

**顺带**：`float_matmul_tiled` 的 GPU 求和顺序与 CPU 的 vec4 累加器不同，真实
权重下差 1e-3，被 8 步扩散放大到约 29.5 dB。f64 仲裁显示 GPU 更接近真值
（7.79e-5 vs 1.18e-4），所以这不是错误，不要为了「和 CPU 一致」去改 kernel。

### TODO-045: LFM3 的 GPU 路径只搬了 matmul；剩余算子占 CPU 时间 18%，集显上 Auto 比 CPU 慢 8.4–9.25×

**状态**（2026-12-17 审阅更新）：**结论未变**（GPU 只搬投影、其余算子仍在 host、集显上
Auto 是亏的），但**「下一步」清单要按今天的 shader 库存重排**（下面表里三行已过期），
另外那条 18% 的拆分是**某一台机器的数字**、不是模型的性质。详见下文各处补注。

**现状**：`src/models/lfm3/trunk/session.rs:102-127` 把每层的 `w_gate/w_up/w_down`、
`wq/wk/wv/wo/attn_gate`（attention 层）或 `shortconv_in/shortconv_out`（shortconv 层）
加上最后的 `model.output` 注册成 `LinearBinding`，这就是 GPU 上的全部负载。诊断行
`LFM3 projections: requested=Auto backend=Vulkan; attention/shortconv/KV=Cpu` 描述得准确：
**GPU 只做线性投影，attention / shortconv / KV cache 全在 host。**

仍在 CPU 上的算子与仓库现成 shader 的对应关系：

| 算子 | 次数 | 仓库里有没有现成 shader |
| --- | --- | --- |
| RMSNorm（attn/q/k/ffn/post_*/out_norm） | ~5/层 | ✅ `shaders/glsl/rms_norm.comp`（另有 `rms_norm_exact.comp`、`rms_norm_compensated.comp`） |
| q_norm+k_norm+RoPE（双 freq_base 1e6 / 1e4） | 1/层 | ✅ `shaders/glsl/qk_norm_rope.comp`（freq_base 走系数缓冲，`fill_rope_neox` 已有） |
| SwiGLU（silu*up） | 1/层 | ✅ `shaders/glsl/silu_mul.comp` |
| 残差加 | 2/层 | ✅ `shaders/glsl/add.comp` |
| softmax | 1/层 | ✅ `shaders/glsl/softmax.comp`（另有 exact / f32 两档） |
| KV 写入 + F32/F16 转换 | 1/层 | ✅ `shaders/glsl/kv_write.comp`（另有 `kv_write_f32.comp`） |
| attention（full + **SWA**） | 1/层 | ⚠️ **仍然没有滑窗 shader**（2026-12-17 复核：`attention_online.comp` 里没有窗口参数，`src/vulkan/` 下也搜不到 `sliding_window`/`window_size`）；LFM3 有 5 个 SWA 层（layer 4/8/12/16/20）。设备侧倒是多了一批 attention 核（`attention_online_multi`、`gated_cached_attention`、`gated_short_attention`、`cached_attention`、`attention_scores_tiled`…），但**都不能吃 LFM3 的 SWA** |
| head gate（sigmoid） | 1/层 | ⚠️ **2026-12-17 更正**：不再是「一个 sigmoid shader 都没有」—— 有了 `shaders/glsl/sigmoid_scale_add.comp`（`target += sigmoid(gate) * addition` 的**固定形状**）。head gate 只有 16 个标量 ⇒ 要么一个小 kernel，要么复用 `silu_mul.comp` 的 `exp_mode` 字段 |
| shortconv（`l_cache=7` + b/c 三路门控） | 1/层 | ⚠️ **2026-12-17 更正**：仓库现在有 `qwen35_recurrent_conv.comp`、`conv1d_tiled.comp`、`pivo_conv1d.comp`、`nemotron_h_ssm_conv.comp` ⇒ 不是「只有 LFM3 特有结构」，而是**LFM3 这一种布局（7 tap + b/c 三路门控）还没有对应核** |

**但"算子没上 GPU"不是主要矛盾。** LFM3 每 token 的投影工作量与本机实测：

- 配置：24 层，d=2048，16 head × 128，n_ff=7680，vocab=128000，11 个 attention 层 +
  13 个 shortconv 层，5 个 SWA 层，`lfm3.attention.head_count_kv` 为 0 的层即 shortconv 层。
- 每 token 投影 **1.728 G MAC = 3.46 GFLOP**（含 lm_head 2048×128000）。
- 本机 Q8_0 GEMM 实测 **80 GFLOPS**（`target/release-fast/micro-bench`，AVX2/FMA）→
  投影理论 **43.2 ms/token**。
  **（2026-12-17 补注）** `micro-bench` 这个例子已经不在仓库里（`examples/` 现在是
  `bench_kquant_dot.rs`、`bitlinear_bench.rs`、`dit_vk_bench.rs`、`pool_dispatch_bench.rs`、
  `prefill_bench.rs`）⇒ **这 80 GFLOPS 现在复现不出来**，要引用就得重测（见上面的
  18% 补注）。**
- 实测 CPU 解码 **52.6 ms/token**（`--profile`：947.02 ms / 18 token）。

→ **投影占 CPU 解码约 82%，其余所有算子加起来约 18%。**

> **（2026-12-17 补注）** 这 82/18 是**某一台机器的数字**，不是模型的性质：配置那几行
> 是模型自己的（`src/models/lfm3/trunk/config.rs` 从 GGUF 元数据读：24 层 / d=2048 /
> n_ff=7680 / vocab=128000 / 11 attention + 13 shortconv / 5 个 SWA），而 **80 GFLOPS 的
> Q8_0 GEMM 与 52.6 ms/token 的 CPU 解码都是 Meteor Lake 集显那台机器上的数**
> （2026-10-29/30 的记录，见 `tools/oracle/lfm3/README.md`）。
> ⇒ 在更强的 CPU 上这个比例会往「其余算子」那边挪：投影是 compute-bound（跟着核心数与
> SIMD 走），而 attention / shortconv / norm 是 memory-bound（跟着内存带宽走）⇒
> **18% 是下界，不是上界**。引用这个数时要带机器。

**影响**：

1. **在这类集成显卡上继续往上搬算子收益有限**。本机（Intel Meteor Lake 集显）
   实测 Auto 路径输出与 CPU 路径逐字节相同，但比 CPU **慢 8.4×**（32 步 greedy：
   2.65 s 对 22.34 s）、**慢 9.25×**（216 token prompt + 8 步 decode：13.80 s 对
   127.63 s）。原因是集显的设备内存就是系统内存，1.85 GB 权重"放进显存"后每次投影
   都要过内存总线，比 CPU 直接读 RAM 更慢。把剩下 18% 的算子搬上 GPU，还要付 GPU
   往返开销，净亏。
2. **在独显上结论相反**：投影一旦真的快起来，host 端那 18% 会立刻变成主要瓶颈，
   那时搬 attention / norm / RoPE 才有意义。
3. **`--gpu` 与 `--compute auto` 都不提示"这次比 CPU 慢"**。用户看到的是"GPU 好慢"，
   而不是"这个后端在这个设备上不划算"。这与 TODO-038 的结论同源：自动分发应当
   **按实测选后端**（首 token 实测延迟对比 CPU 基线，落后就回退），而不是按模型
   大小或"用户要求了 GPU"。
   **（2026-12-17 补注）** 要分清两件事：**已经有的**那行提示是
   `policy.validate_text_arch("lfm3")`（`src/models/lfm3/trunk/session.rs:94`）打的
   `compute requested=Vulkan backend=partial arch=lfm3 note=no complete device path …`
   —— 它说的是「**部分算子在 CPU**」，**不是**「比 CPU 慢」；而且它**只在
   `--compute vulkan` 下打印**（`validate_text_arch` 只在 Vulkan 档打印，
   `src/compute/mod.rs:196`）⇒
   **`--compute auto` 这一路一行提示都没有**。**还缺**的是「比 CPU 慢」那句。
   而「按实测选后端」的机制今天只有
   `ComputePolicy::one_shot_device_path_pays_off`（`src/compute/mod.rs:152`），
   它目前只把 `cohere_asr_v2` 排除掉 ⇒ **LFM3 这种「设备类别不划算」的情况还没进
   那个机制**，而它要判的是**设备类别**（集显 vs 独显），不是模型 ⇒ 落点应当是
   「按设备能力/类别判」，不是再往 arch 白名单里加一条。

**下一步（建议顺序，仅当有独显可测时）**：

1. **滑窗 attention** —— 给 `attention_online.comp` 加 window 参数。影响 5/11 个
   attention 层，且 SWA 层是最吃 attention 的；这是唯一一处"必须新写"的 attention 逻辑。
   **（2026-12-17 复核：这条仍然成立 —— `attention_online.comp` 至今没有窗口参数，
   `src/vulkan/` 下也搜不到 `sliding_window`/`window_size`。但落点可以重新选：设备侧
   已经有 `attention_online_multi.comp`、`cached_attention.comp` 等新核，窗口参数加在
   哪个核上取决于 LFM3 要不要跟别的模型共用 attention 路径。）**
2. **q/k norm + RoPE 合并** —— `qk_norm_rope.comp` 现成，push constant 已有
   `q_heads/k_heads/head_dim/norm_flags/eps`，只需喂两组 freq_base 的系数缓冲
   （`fill_rope_coefficients` / `fill_rope_neox` 已在 `src/vulkan/ops.rs`）。
3. **RMSNorm 融合进投影后处理** —— 照抄 `silu_mul.comp` 的 `exp_mode` 模式。
4. **head gate 的 sigmoid** —— 每层只有 16 个标量，最便宜，放哪儿都行。
   **（2026-12-17 复核：`sigmoid_scale_add.comp` 的形状是
   `target += sigmoid(gate) * addition`，而 head gate 是 `x *= sigmoid(gate)` ⇒
   形状不同，仍要一个小 kernel；好消息是 sigmoid 的表达式与主机侧已经一致。）**
5. **shortconv** —— 13 层 × 6144 × 7 tap，FLOPs 最小但结构最 bespoke，最后做。
   **（2026-12-17 复核：仓库已有 `qwen35_recurrent_conv.comp`、`conv1d_tiled.comp`、
   `pivo_conv1d.comp` 三个近邻可参照 ⇒ 这条不再是「没有先例」，而是「LFM3 的
   7 tap + b/c 三路门控要落成哪一种核」。）**

**尚未验证**：以上任何一项都没有实机数据；集显上 GPU 路径本就不该作为加速路径。
**（2026-12-17 复核）** 「需要一台有独立显存的机器」这个前置**今天满足了**（本机是
RTX 3060 Ti 独显）；**现在卡在权重上** —— 本地没有 LFM3 的 GGUF，oracle 用的是官方
`LiquidAI/LFM3-1.7B-GGUF`（2026-10-29 下载校验，见 `tools/oracle/lfm3/README.md`）。
⇒ 拿到权重后，**复测口径沿用 oracle 那套**（32 步 greedy 与 216 token prompt + 8 步
decode 两种输入，CPU / Auto / 严格 Vulkan 三路，输出逐字节对比），在**独显**上补一组
与 §「同一台机器上的 Auto/Vulkan 投影路径」同格式的表 —— 集显那组 8.4×/9.25× 留在原地，
**两组都要带设备类别**。

**关联**：[TODO-038](#todo-038-cpugpu-自动分发应该按实测选后端而不是按模型大小)、
`docs/develop/SUPPORTED_MODELS.md` 的 LFM3 行（状态 `Verified`（CPU/Q8_0 运行）；
`Experimental`（Vulkan 投影））、`tools/oracle/lfm3/README.md` 的
「同一台机器上的 Auto/Vulkan 投影路径」一节。

---

### TODO-049: `GpuLinear` 的 runtime 缓存按**权重指针**分桶（机制仍在；213ms/次 是那台统一内存主机特有的）

**状态**（2026-12-18 审阅更新）：**根因未变，但成本归因与影响面都要重写**。
缓存键今天仍是权重指针（`src/ops/kernel/vulkan.rs:153`），机制照旧；
但条目里「每次都要建管线」这句**是错的** —— 算子管线是**每设备编译一次**的，
2026-10-27（#182）就改成共享了，比 213ms 的测量日（2026-11-05）早 9 天 ⇒ **那 213ms 里没有管线编译**。
把成本拆开重测后（RTX 3060 Ti，x86_64）：同样形状的 runtime **~0.27ms/次**，
131 个权重合计 **~35ms**，与共享内存机器上的 27.9s 差 **~800×**。
⇒ 「ZDT 视觉塔上设备只快 25%」与「修好后 27.6s → ~2s」两个数**只在共享内存机器那台上成立**；
在有独显的机器上 runtime 创建根本不是瓶颈。条目降级为**共享层优化**，
不再是 ZDT 的阻塞项。

> **2026-12-08 起，PR #342（`codex/todo-049-062`，**未合**）已经在做待办 1**，而且
> **它的实测独立地证伪了这条旧的归因**：它把 131 次 runtime 创建压成个位数，那台
> 统一内存主机上的时间**一点没变**（稳态 25.43 s → 25.44 s）⇒
> 「213ms × 131 = 27.9s」**连在测出它的那台机器上都不成立**。它带来的收益是**显存**
> （131 个 ~21 MB 的 per-weight arena 塌成几个共享的，省 **2.14 GB**），不是时间。
> 真正的开销在别处：**它的 trace 显示 GPU 只执行了 0.70 s**（229 次提交，fence 合计
> 701 ms = 2.7%），**其余 97% 在 host 侧** —— 每次投影 1.21 GB 激活暂存 + 1.55 GB 结果读回；
> 根源是**塔被劈成两半**（线性投影在设备上，注意力/归一化/softmax 仍在 CPU）
> ⇒ 下一步的杠杆是**别把塔劈开**，不是少建 runtime。

> **2026-11-06 补充（EmbeddingGemma-2）已过期**：那条补充说「EG2 的自动策略把文本塔与
> 音频塔的投影都留在主机 ✓」「修好这个 TODO（runtime 按形状共享 ✓）后，文本塔与音频塔
> 就能一起上设备 ✓」—— **#409（2026-12-16）已经把它们放上设备了，而且没有等这个 TODO**：
> 去掉的是**策略门**（`ComputePolicy::legacy() == Vulkan`），改由形状决定
> （`src/compute/mod.rs:188-194` 的 `shape_pays_for_dispatch`：`--compute vulkan` 全要，
> `--compute auto` 过 16K 阈值）。投影数也从补充里的 145 变成 #409 记的 **218**。
> 剩下的真问题变成：在**真 GPU 主机**上文本塔/音频塔上设备是赚是亏（TODO-107 第一项）——
> #409 手上那台只有 iGPU，「设备比 CPU 慢」是那台机器的性质，不能外推。
> 而按今天的数：这 218 个投影在独显上约 5ms，在统一内存主机上则可能是几百 ms ⇒ 需要实测。


**现象**：ZDTaichu5.0 的视觉塔上设备后，投影只快 25%（CPU 36.93s → 设备 27.62s）。
一开始以为是激活往返，逐项量下来不是（**这张表全是 2026-11-05 在共享内存机器上测的**）：

| 项 | 实测 | 占比 |
| --- | --- | --- |
| runtime 创建 | **213ms × 131 个权重 = 27.9s** | ~100% |
| fence 延迟 | 2.5ms × 229 次 submission = 0.57s | 2% |
| host↔device 传输 | 写 1.21GB + 读 1.55GB ≈ 30ms | 0.1% |
| 权重上传 | 1.64GB ≈ 1.3ms | ~0% |

`BatchedLinearRuntime::new` → `Qwen3Ops::new_with_size` 每次都要建一个 **arena + 描述符池**，
**实测 213ms/次**（`BatchedLinearRuntime::new(ctx, 1034, 1280, 3840, 2)` 连建 10 次 = 2.13s）。
**不是管线** —— 见下面的「成本归因」。

#### 成本归因（2026-12-18 重查）

`new_with_arena`（`src/vulkan/ops.rs:5439`）每个 runtime 做三件事：

1. `context.operator_pipelines()` —— **每设备一次**的管线集（`src/vulkan.rs:1617`）。
   注释写着「The operator pipelines belong to the device ... Sharing them removes the
   per-arena cost of compiling every shader again, which the denoiser paid for each of its
   hundred odd projections per step」。这个共享 2026-10-27（#182）就有了 ⇒
   **测量日已经在共享之后**，213ms 里不含管线编译。
2. `allocate_operator_arena(size)` —— 主机可见映射 + **整块 arena 零填充**
   （`std::ptr::write_bytes(host.mapped, 0, size)`，`src/vulkan.rs:2007`）。
   这是**唯一与大小成正比**的一次性成本（ZDT 形状 = 22.8 MB）。
3. 描述符池 + arena 绑定（`create_descriptor_pool` + `allocate_bindings`）。

**RTX 3060 Ti（x86_64，2026-12-18 实测；探针见 `src/vulkan/ops.rs` 的
`batched_linear_runtime_creation_cost`）**：

| 项 | 独显（本机） | 共享内存机器（条目原值） |
| --- | --- | --- |
| 每设备一次：112 个算子着色器的管线编译 | **19–28 ms** | 未测 |
| 每个 runtime（1034×1280→3840，arena 22.8 MB） | **0.23–0.32 ms**（中位 ~0.27） | **213 ms** |
| └ arena 映射 + 零填充 | ≈0.28 ms | 未拆 |
| └ 只映射（不零填充） | ≈0.17 ms | 未拆 |
| 131 个权重合计 | **≈35 ms** | 27.9 s |

⇒ 差 **~800×**。共享内存机器是**统一内存**主机：主机可见的那块 arena 落在设备内存里，
首次触碰每一页都要更新 GPU 页表（22.8 MB = 5.6k 页，~35 µs/页 ≈ 195 ms，量级对得上）；
另一个候选是驱动的分配本身慢 —— 探针的「只映射」那一栏正好能分开这两者。
**不是被占用**：那个租户在 2026-11-04 就退出了（见 TODO-051 的 CUDA 对照记录），
ZDT 是 11-05 测的 ⇒ 设备当时应该是空的（这一条是推断，条目没留下占用采样）。

**根因**：`src/ops/kernel/vulkan.rs` 的 `GpuLinear` 持有
`state: Mutex<Option<LinearState>>`，而 `LinearState.weight` 是**权重指针**：

```rust
let key = (weight.as_ptr() as usize, weight.len());
...
if state.as_ref().is_none_or(|cached| {
    cached.weight != key
        || cached.spec != spec
        || cached.shape.0 < tile_rows
        || cached.shape.1 != n_in
        || cached.shape.2 != n_out
})
```

（2026-11-06 那份写的是 `cached.shape != shape`；今天 `shape.0` 放宽成 `< tile_rows`
—— 行数变大时不再重建。）

每个 `Weight` 的 `VulkanKernel` 各有一个 `GpuLinear`（`src/ops/kernel/vulkan.rs:1892-1907`）
→ 每个权重一份缓存 → 第一次用这个权重就建一次 runtime。视觉塔 131 个权重**每个只用一次**
→ 131 次创建。而塔的权重只有约 6 种形状（每层 4 种 × 32 + head 2 种）→ 同一形状被重复建了几十次。

**影响面**：任何**权重多、每个权重用得少**的模型都中招（视觉塔、DiT、多投影塔）。
权重少但复用多的模型（LLM 的每层权重被很多 token 复用）看不出来，因为第一次创建后
命中缓存了。**但代价多大取决于主机**：独显上 131 个权重 ≈ 35ms（无所谓），
统一内存主机上 ≈ 28s（致命）—— 这就是为什么这条不能按「到处都慢」来排优先级。

**待办**（按 2026-12-18 的重查修订）：

1. 把 runtime 缓存的键从权重指针改成 `(format, n_in, n_out, tile_rows)`，进程级共享
   —— **前提要改**：与权重无关的是**管线**，不是 runtime。runtime 自己持有权重设备 buffer
   与其描述符绑定（`weights: HashMap<WeightCacheKey, (GpuBuffer, OperatorBindings)>`，
   `src/vulkan/ops.rs:2436`），而 `GpuLinear` 用的 `BatchedLinearRuntime::new(..., 2)`
   给出 `weight_capacity = descriptor_capacity - 1 = 1` ⇒ **一个 runtime 只装得下一个权重**。
   按形状共享 runtime 必须同时放大描述符池，否则第二个权重就
   `batched linear descriptor capacity exhausted`。**收益按 PR #342 的实测重写**：
   把 131 次创建压成个位数后，那台统一内存主机上的时间**没变**（25.43 → 25.44 s）
   ⇒ 这条待办的收益在那台机器上是**显存**（省 2.14 GB）而不是时间；在独显上则是
   ~35ms → <1ms（本就不值钱）。⇒ **这条待办已被 PR #342 覆盖**，别再做一遍。
2. 缓存要挂在比 `GpuLinear` 更外层的地方（`GpuLinear` 是 per-weight 的），且要考虑
   `descriptor_capacity` / `output_slots` 也进键。**更省的做法是只共享 arena**：
   arena 是纯 scratch（输入/q8/scales/sums/输出），按尺寸共享一块就能砍掉那笔与大小
   成正比的零填充，同时保留 per-weight 的权重 buffer 与描述符绑定，也就绕开了第 1 条的
   描述符容量问题。代价：两个权重不能同时用同一块 arena（现在 per-weight 独占反而安全），
   共享时要加锁或按调用序列行。
3. 改完要复核：共享 runtime/arena 的并发安全性（多个 `Weight` 同时用同一 runtime）、
   显存里权重 buffer 的生命周期、以及现有 GPU 路径的数值不变。
   **与 TODO-051（Mellum）的方向不同，别互相顶替**：TODO-051 要的是 runtime **跨形状存活**
   ——prefill 的多行与 decode 的单行形状不同，形状一变就重建 runtime，权重跟着重传
   （2 token 时 1047 次上传 / 2.92 GB）。而**按形状共享 runtime 解决不了它**：形状变了
   就是另一个键、另一个 runtime、还是一次重传。真要解决，得让**权重的 device buffer
   归权重自己所有**、而不是随 runtime 生死。这与本条的第 1/2 条是两件事，可以一起做。
4. 之后再看 fence 批处理（229 次 × 2.5ms = 0.57s，**共享内存机器的数**）：
   `BatchedLinearRuntime::with_output_slots`（`src/vulkan/ops.rs:2528`）+
   **`matmul_rows_group`**（`src/vulkan/ops.rs:2801`）已支持把多个 matmul 记进同一个
   command buffer —— 条目里写的 `run_group_gpu` **仓库里没有这个名字**；
   现有调用方是 `src/compute/linear.rs:599` 与 `src/models/yue2/ar.rs:3238`。

**不做**：激活常驻。当前传输只有 ~30ms，**不是瓶颈**；等 1、4 做完再谈。

#### 复测清单（2026-12-18 定；待那台 aarch64 统一内存主机）

| # | 做什么 | 判据 |
| --- | --- | --- |
| 1 | 在那台机器上跑探针：`cargo test --profile release-fast --features vulkan --lib batched_linear_runtime_creation_cost -- --ignored --nocapture`，拿三个数：每设备一次的管线编译、每 runtime、arena 映射+零填充 vs 只映射 | 「只映射」就吃掉 ~200ms ⇒ 是驱动的分配慢，共享 arena 没用，得另想；「零填充」吃掉 ⇒ 是统一内存的首次触碰缺页，共享 arena（或免零填充）可解 |
| 2 | 同机重跑 ZDT 视觉塔（131 权重）的设备路径总时间，并记 `nvidia-smi` 占用 | runtime 创建占比 < 5% ⇒ 这条在真 GPU 上不再是瓶颈，条目按「共享层优化」归档；仍占 ~100% ⇒ 保留原结论，但要写清它是这台主机的属性。**注意**：PR #342 在这台机器上的 trace 已经给出答案 —— 创建占比 **≈ 0**（压成个位数后时间不变），真正的开销是 host 侧激活暂存与结果读回（占 97%） |
| 3 | 同条件下量 EG2 文本塔 218 个投影的设备 vs CPU | 设备更快 ⇒ 文本塔留在设备（今天已经在了）；更慢 ⇒ 要等第 1 条修好才能留 |

**关联**：`src/ops/kernel/vulkan.rs`（`GpuLinear::state` / `LinearState`）、
`src/vulkan/ops.rs`（`BatchedLinearRuntime::new` → `Qwen3Ops::new_with_size`，
以及 `operator_pipelines` 的每设备缓存）、`tools/oracle/zdt/README.md` 的 device path 一节。
交叉引用：同文件的 ZDT 那条 checklist 与 TODO-051（Mellum）都写着同一机制。

---

### TODO-051: Mellum 的 GPU 路径能跑但打不过 CPU——decode 是单行投影，设备带宽只有 NEON 的一半

Mellum 12B-A2.5B（Q8_0，12.9 GB）在 aarch64 上接 Vulkan device 路径，
**功能上没问题**：`RMI_PARITY_TRACE` 双后端对拍 15466 个检查点**逐位一致**
（sum/min/max/head 全同），JEV 单问也一致（A 0.2219 / B 0.7781）。
但 `--compute auto` 比 `--compute cpu` **慢 40%**。

#### 已做：批量 prefill（真正的形状修复）

`MellumRunner::forward_tokens`（`src/models/mellum/trunk/batch.rs`）把 prompt
作为一批求值，每个投影一次拿到全部行，权重矩阵每批只读一次而不是每 token 一次。
**逐位一致**：投影是逐行乘加，Q8_0 kernel 每行独立累加，一行的结果与同批有多少行无关
（实测输出头 2304→98304 在 2/4/8 行下与单行设备路径、与 CPU 路径都是 **0 mismatch**）；
attention、MoE 路由、专家折叠都按行、按 slot 顺序走，与逐 token 路径同序。
哨兵 `tests/mellum_batched_prefill.rs`（42 token / 98304 logits 逐位相同）。

收益（权重流量，不是设备速度）：

| 测量（8 线程，各 3 次） | 逐 token | 批量 |
|---|---|---|
| JEV prefill（21 token prompt） | 2585 ms | 1014–1102 ms |
| 端到端（21 token prompt + 8 output token） | 1006–1119 ms | 594–643 ms |
| 端到端（183 token prompt + 8 output token） | 7558–8211 ms | 2911–3078 ms |

单 token 要流过 2.1 GB 权重（每层 22.5 MB attention + 24 专家 × 3 × 2.19 MB，28 层），
批量后每个权重每批只读一次。

#### 新证据（2026-11-04，PyTorch CUDA 对照跑通）

之前"Mellum 的 CUDA 对照跑不了"（另一个租户占 82.7 GB 统一内存，CUDA 路径要
~48 GB 峰值）这一条作废：机器空出来之后 `tools/bench_mellum_pytorch.py --device cuda`
跑通了（PyTorch 2.15.0+cu132，23.13 GB peak，空闲 GPU）：

| | bytes/token | decode | 有效带宽 |
|---|---|---|---|
| PyTorch CUDA bf16 | 4.42 GB | 29.4 tok/s（33.9 ms/token） | **130 GB/s** |
| 我们的 CPU Q8_0 | 2.35 GB | 22.7 tok/s（44 ms/token） | 53 GB/s |
| 我们的 Vulkan Q8_0（实测只有输出头） | 2.35 GB | — | 66 GB/s |

**这台机器上的设备能跑到 130 GB/s，我们的 Q8_0 device kernel 只到 66 GB/s
——一半。** 所以"设备赢不了"不是设备的天花板，是我们 kernel 的访问模式：
`q8_matmul_dp4a.comp` 让**每个线程独占一个输出行**，一个 warp 的 64 个线程
因此读 64 个相距 2448 字节的扇区，而不是连续字节；PyTorch/cuBLAS 的 GEMV
是让 warp 协同读连续权重再做归约。

如果 Q8_0 kernel 打到 130 GB/s，Mellum 的 decode 是 2.35 GB / 130 GB/s =
18 ms/token = **55 tok/s，对 CPU 的 22.7 tok/s 赢 2.4×**——那才是 Mellum
设备路径真正该有的样子。仓库里已经有转置权重的机制（BF16/F32 走
`record_transposed_float_matmul_rows`，"上传时转置，让 tiled float kernel
沿归约轴 unit stride 走"），**Q8_0 没有走这条路**。

顺带纠正一条旧结论：我们的 CPU decode 只跑到 53 GB/s，而输出头单独测能到
115 GB/s → **CPU decode 不是带宽受限，是 785 次 pool dispatch 受限**。

#### 现状：设备仍然赢不了，原因是上传而不是形状

批量形状对设备**友好**（设备一次读完权重，CPU 每行重读）：
输出头 2304→98304 在 8 行时设备 3.53 ms vs CPU 17.55 ms（5×），
32 行时 5.32 ms vs 75.60 ms（14×）。但 prefill 只需要**最后一个位置**的 logits，
所以这个形状用不上；而能用的形状（`wq`/`wo` 各 10 MB）设备只有 ~12 GB/s
（`n_out=4096` 只有 64 个 workgroup，喂不饱设备），CPU 是 ~100 GB/s。

更关键的是**上传**：host→device 只有 ~10 GB/s（DRAM 读是 ~100 GB/s），
prefill 里每个权重只用一次，上传就是纯开销。实测 JEV prefill：
CPU 1073 ms → 设备接管 `wq`/`wo` 后 1460 ms。
所以**批量 prefill 默认走 CPU**，`RMI_MELLUM_DEVICE_PREFILL=1` 可以打开设备路径
（serving 场景权重常驻，上传可摊销，这条值得在服务器上复测）。

#### 已做：Q8_0 转置权重布局 + 新 kernel（设备带宽 60 → 163 GB/s）

新增 `shaders/glsl/q8_matmul_transposed.comp` 和 `src/vulkan/q8_layout.rs`：
上传时把 Q8_0 权重按 **64 行一组**重排（每个 block 的 64 行 payload 连续，
scale 紧跟其后），于是一个 warp 读到的 32 行是**连续字节**，4 字节 load 也对齐。

| 设备 kernel（输出头 2304→98304，单行） | 时间 | 有效带宽 |
|---|---|---|
| ggml 原生布局 | 4.0 ms | 60 GB/s |
| 转置布局 | 1.47 ms | **163 GB/s**（2.71×） |
| 设备纯流式（element-wise，240 MB 读+写） | — | 171 GB/s（设备天花板） |

**逐位一致**：转置版与原生版输出 0 mismatch（哨兵
`q8_0_transposed_layout_matches_and_faster`）。

这条路只用在**单行**（decode）。多行走 tiled kernel，而 tiled kernel 的瓶颈是
**激活的 shared-memory 暂存**（每个 block 每 lane 要做 32 token × 8 次 LDS），
不是权重布局——转置版实测只有 0.60×，所以多行仍用原生布局。
（中间试过"按 block 排序"的布局，tiled 仍然更慢；按 64 行分组才让单行版
保持 2.7×。）

host 端转置 240 MB 约 26 ms（9 GB/s），一次性，直接写进设备 buffer
（`upload_static_filled`），所以上传只比原生多约 9 ms。

**默认关闭**（`RMI_GPU_Q8_TRANSPOSED=1` 才开）。转置只搬字节不算数，
数值契约一字未改（round-trip 测试证明布局可逆、黄金位测试证明三种
reduction mode 下与原生 kernel 逐位相同、边界形状 n_out=1/63/64/65/127/129
逐位相同），但寻址写错会**越界读 → GPU fault**（进程崩，不是静默错值），
而目前 Mellum 还没有任何投影真的走设备，所以先不开。

#### 新证据：设备的一次性开销在驱动初始化，不在 kernel

| 一次性开销 | 时间 |
|---|---|
| Vulkan 上下文（instance + device，驱动初始化） | **279 ms** |
| 50 个 compute pipeline 编译 | 11.7 ms |
| 输出头权重上传（240 MB） | 17 ms（转置后 26 ms） |

这 279 ms 之前算在生成时间里，是"`--compute auto` 慢 40%"的主要来源。
现在 `compute_policy().configure_cli()` 在**后台线程**初始化设备，和 12 GB
模型加载重叠 → 21 token prompt + 16 output 的生成时间 1009 ms → 685–750 ms。

#### 现状：kernel 不再是瓶颈，但端到端仍然打平

（下面的"设备转置"是**打开** `RMI_GPU_Q8_TRANSPOSED=1` 测的；默认关闭时
设备走原生布局，输出头 4.0 ms/token，比 CPU 的 2.6 ms 慢，scope 必须留着。）

打开后设备端 Q8_0 kernel 超过 PyTorch CUDA 的 130 GB/s，但 128 token 的生成
CPU 5672–5742 ms、设备转置 5134–5951 ms，**打平**。原因：

1. 单行投影只占每 token 2.35 GB 权重里的 240 MB（10%）；
2. CPU decode 不是带宽受限，是 785 次 pool dispatch 受限（整模型 53 GB/s，
   单个投影 115 GB/s）；
3. 设备每 token 还要付一次提交往返（~0.4 ms）和 logits 读回。

所以 `project()` 的 CPU scope 仍然保留——打平不是赢。

#### 剩下的

1. **prefill 和 decode 之间来回重传权重**（最高优先级）：权重在**同一形状**下
   是常驻的（`GpuLinear` 是 per-weight 的，它缓存自己那一份），但 `GpuLinear::state`
   里的 runtime 是按 (权重, 形状) 建的，而 prefill 是多行、decode 是单行
   → 形状一变 runtime 就重建，权重跟着重传。实测（Mellum 全投影走设备）：
   2 token 时 1047 次上传 / 2.92 GB，8 token 时 2250 次 / 5.56 GB
   （第二份是 decode 重建 runtime 后的重传），32 token 时 2268 次 / 5.60 GB
   —— 即 **每次 prefill 都要重传 2.9 GB**。显存不是问题（旧副本随 runtime 释放，
   峰值 4.36 GB，开关两档一样），问题是**时间和带宽**。
   要让 serving 场景能摊销，得让 runtime 跨形状存活（缓存按 (权重, 形状) 分开）。
2. **把一层的投影合并成一次提交**：每 token 785 次提交，每次 ~0.4 ms = 314 ms，
   比 kernel 本身还贵。仓库里已有 `record_group_matmul`（多权重共用一个
   command buffer），Mellum 的 trunk 还没用。
3. **decode 阶段仍然是单行**（每 token 785 次 pool dispatch，20 线程比 8 线程慢：
   1426–1711 ms vs 1006–1119 ms）。等待逻辑已经改过一次（自旋 → yield），
   但 Mellum 这个规模仍然不划算。**小投影不该扇出整个线程池**——1 行的 matmul 分给
   8 个 worker，唤醒成本可能超过计算本身。
2. **设备端 Q8_0 kernel 的带宽（最高优先级）**。PyTorch CUDA 在同一台机器上跑到
   **130 GB/s**，我们的 Q8_0 device kernel 只有 **66 GB/s**。差在访问模式：
   `q8_matmul_dp4a.comp` 让每个线程独占一个输出行，warp 的 64 个线程读 64 个
   相距一行的扇区；而 BF16/F32 已经有转置权重的路子
   （`record_transposed_float_matmul_rows`，上传时转置让 kernel 沿归约轴
   unit stride 走），**Q8_0 没走**。给 Q8_0 加一条转置权重 + warp 协同归约的
   路径，是让 Mellum（以及所有 Q8_0 模型）设备路径能赢 CPU 的前提。
   另有一个次要因素：输出头能跑 66 GB/s（`n_out=98304`，1536 个 workgroup），
   `wq` 只有 12 GB/s（`n_out=4096`，64 个 workgroup）——小 `n_out` 喂不饱设备。
3. **每 token 的输出头 240 MB**。decode 每 token 都要读一遍 240 MB 的输出头，
   CPU 2.09 ms（115 GB/s）vs 设备 3.6 ms（66 GB/s）。设备 kernel 的带宽只有 CPU 的
   57%，这是设备端 Q8_0 kernel 本身的问题。
4. 设备空闲时重测。TODO-038/039 指出这台机器上的 GPU 数字都受另一个租户占用影响
   （nvidia-smi 采样 79–92%），上面的对比在 GPU 0% 利用率下测得，但仍需在独占时复测。


### TODO-052: decode 每个投影一次 pool dispatch，784 次里 26 次的开销大于活

#### 现象与账单

Mellum 12B Q8_0（8 线程）在 aarch64 上 decode 44 ms/token（22.7 tok/s）。拆开：

- 纯计算下界 **23 ms/token**（每 token 读 2.35 GB 权重，CPU 多线程有效带宽 ~102 GB/s；
  单投影实测 115 GB/s）
- pool dispatch 固定开销 **~21 ms/token（48%）**

每 token **785 次** `ComputePool::compute`（28 层 × 28 个投影）。每次的固定成本约 26 µs：
等所有 worker 空闲 → `notify_all()` 唤醒 7 个线程 → 主线程自己也做一份 → 等最后一个
完成（尾部效应）。

> **2026-12-14 更正：这个 26 µs 是减出来的，不是量出来的 —— 直接量是 0.82 µs。**
> 上面的「纯计算下界 23 ms」用的是 ~102 GB/s 的**量级估计**（下面那张机器表自己
> 写着「不是实测」），于是总时间减去它，差额就全记到了 dispatch 头上。同一天的
> oracle README 记的**实测**带宽是 53 GB/s —— 2.35 GB/token ÷ 53 GB/s = 44.3 ms，
> **整个 44 ms 已经被带宽解释完了**，里面没有 21 ms 的 dispatch 可找。
> 完整的复测记录见本条末尾的「2026-12-14 aarch64 复测」。

而每个投影**每 worker**的活只有 12–98 µs：

| 投影 | 每 worker 读 | 每 worker 算 |
|---|---|---|
| `wq` (2304→4096) | 1.25 MB | ~98 µs |
| `wk` / `wv` (2304→512) | 154 KB | **~12 µs** |
| `wo` (2304→2304) | 693 KB | ~54 µs |
| 专家 up/gate/down (2304→896 / 896→2304) | 258 KB | **~20 µs** |
| 输出头 (2304→98304) | 10 MB | ~784 µs |

→ 784 次里 **26 次的活比 dispatch 开销还小**（wk/wv + 24 个专家投影）。

#### 证据：线程曲线

1→8 线程只有 3.17× 加速（不是 8×），16/20 线程直接倒退 —— 唤醒成本随线程数增长，
8 线程已经吃完并行收益（64 token prompt，best-of-2）：

| threads | 64 token | 相对 1 线程 |
|---|---|---|
| 1 | 8986 ms | 1× |
| 2 | 5050 ms | 1.78× |
| 4 | 3309 ms | 2.72× |
| **8** | **2833 ms** | **3.17×** |
| 16 | 3669 ms | 倒退 |
| 20 | 4212 ms | 更慢 |

#### 改法：把能并行的投影合并进一次 dispatch

一层的依赖结构（`forward.rs` 的单 token 路径）：

```
{wq, wk, wv}        共享同一输入 ✓ 同组
   ↓ attention（逐 query 行）
{wo}                单独一个 ✗
   ↓
{8 专家的 up+gate}  16 个投影，专家之间彼此独立 ✓ 同组
   ↓ silu(gate) * up
{8 专家的 down}     8 个投影，彼此独立 ✓ 同组
```

→ 每层 **4 次** dispatch（现在 28 次）→ 113 次/token（现在 785，含输出头那 1 次）→ 开销
20.4 → 2.9 ms/token → **44 → 26.5 ms/token（1.66×，22.7 → 39 tok/s）**。
（**2026-12-14：这一行的 26 µs 前提不成立，实测端到端是 32.08 → 30.82 ms/token
（1.041×），不是 1.66×。**）

实现上**不需要新的 pool 原语**：现有的 `compute` 就够，closure 里让每个 worker 顺序做
多个投影（各自按 `ith/nth` 切分）：

```rust
pool.compute(|ith, nth| {
    wq.forward_prepared(..., ith, nth);   // 98 µs
    wk.forward_prepared(..., ith, nth);   // 12 µs ← 被 wq 掩盖，不再单独付一次 dispatch
    wv.forward_prepared(..., ith, nth);   // 12 µs
});
```

「每层 1 次」需要阶段 barrier + 动态领活（新 pool 原语；`compute_with_chunks` 因为
barrier 与常驻 worker 不兼容而不可用），收益 1.66× → 1.8×，先不做。

#### 风险

1. **位序 / 依赖**（真风险，可控）：组的顺序不变 → 依赖天然满足；必须用现有 Mellum 哨兵
   验证（`tests/mellum_batched_prefill.rs` 逐位 + `RMI_PARITY_TRACE` 的 15466 个检查点）。
2. **DRAM 局部性**（真风险，5–15%，需实测）：现在是 8 个 worker 读**同一矩阵的相邻区间**
   （地址接近，命中同一批 DRAM 行），合并后 8 个 worker 读 8 个相距很远的矩阵 → 行缓冲
   命中率可能下降 → 有效带宽可能从 102 GB/s 掉一点。
3. **「`wo` 单独一次」的浪费**（已知，可接受）：7 个 worker 空转 54 µs × 28 层
   = 0.7 ms/token。
4. **专家阶段的输入准备**：8 个专家的 `group_input` 要同时在位（`batch.rs` 里
   `group_input` 是每专家一份，单 token 路径要新建）。
5. **不是风险**：带宽总量（2.35 GB/token 不变）、计算量、显存。

#### 跨机器稳健性

省掉的 dispatch 次数与机器无关（672 次 ≈ 17.5 ms/token），但**相对收益**取决于 CPU
带宽 —— CPU 越强，纯计算被压得越短，dispatch 开销的占比越高：

| 机器 | CPU 有效带宽 | 纯计算/token | 现在 | 合并后 | 加速 |
|---|---|---|---|---|---|
| aarch64（18 核共享内存） | ~102 GB/s | 23 ms | 44 ms | 26.5 ms | 1.66× |
| Intel Ultra 5（LPDDR5X-8533） | ~110 GB/s | 21 ms | 42 ms | 24.5 ms | 1.7× |
| i7-12700（DDR4-3200 双通道） | ~45 GB/s | 52 ms | 72 ms | 55 ms | 1.3× |
| 老 i7 / 单通道 DDR4 | ~25 GB/s | 94 ms | 114 ms | 97 ms | 1.18× |

（这些带宽是量级估计，不是实测；TODO-038/039 记的那台机器就是共享内存的 aarch64。）
**2026-12-14：aarch64 那一行整行作废** —— 直接量到的是 32.08 → 30.82 ms/token
（1.041×），而不是 44 → 26.5 ms（1.66×）；其余各行是同一套减法，同样没有实测支撑。

#### 顺带

这条对**所有模型**都成立（任何走 `pool.compute` 做逐投影 dispatch 的 trunk），不只 Mellum。
改的时候顺带把接口设计成能同时喂给 CPU 和设备（照 `record_group_matmul` 的形状：一层一次、
多个权重共用一个 command buffer），以后接设备就只是换个 backend，而不是再改一遍 trunk。

**2026-12-05 在 x86 上量了「dispatch 固定开销」本身，前提不成立**：
`ops::kernel::prepared_rows_dequant_tests::dispatch_overhead_probe`（`#[ignore]`，
release-fast + `--nocapture`）把 N 个共享输入的投影分别 dispatch 与合并进一次
dispatch 对比，三种尺度：

| 投影形状（F32） | 单次 dispatch | 四个合并 | 四个分开 | 合并省下 |
|---|---|---|---|---|
| 32×8（活可忽略） | **103 ns** | 413 ns | 412 ns | ~0 |
| 1024×1024 | 131 µs | 523 µs | 524 µs | **0%** |
| 2048×2048 | 1.42 ms | 5.53 ms | 5.69 ms | **3%** |

热循环里一次 dispatch 只要 **~0.1 µs**，不是条目假设的 26 µs：decode 的 dispatch
间隔约 50 µs，worker 一直在自旋（`PARK_AFTER = 2 ms`），从不停车，所以没有唤醒成本。
真实模型也印证：Qwen3-0.6B Q2_K_L 在 8 线程 70.5 t/s（14 ms/token），而每 token 约
196 次 dispatch × 0.1 µs = 20 µs，占 0.1%。
**结论**：在 x86 上「把投影合并进一次 dispatch」最多省 3%，不值得动 trunk。
条目原来的 26 µs / 48% 是 aarch64（20 核）上测的，机制可能不同（尾效应、唤醒 19 个
线程）；**如果要继续这条，得在 aarch64 上重新量**，不能把 x86 的结论直接反过来用。

**2026-12-12 更正：那把尺子量的不是 dispatch。** 上表三行走的是 **F32 权重**，
而 `prepare_f32` 选的是 `PreparedRows::matmul_group` 的 **dequant 分支** —— 那一支
在 `pool.compute` **之前**就 `return` 了（它按设计顺序算参考算术）。所以那三行量的
是**顺序 matmul**，里面一次 dispatch 都没有；103 ns 是一个 32×8 顺序 matmul 的价
钱，不是 dispatch 的钱。**「热循环里一次 dispatch 只要 0.1 µs」这个数字不成立**。

**2026-12-12 用 Q8_0 真实解码路径重测（本机，Windows x86_64，8 线程，重复取最小值）**：

| 投影形状（Q8_0） | 单独 dispatch | 四个合并 | 四个分开 | 合并省下 | dispatch 占比 |
|---|---|---|---|---|---|
| 32×8（活可忽略） | **0.70 µs** | 0.90 µs | 2.80 µs | **64–68%** | ~0.5 µs |
| 1024×1024 | 10.3 µs | 39.3 µs | 41.2 µs | **5%** | ~0.5 µs |
| 2048×2048 | 39.0 µs | 153.9 µs | 156.0 µs | **1%** | ~0.5 µs |

⇒ **一次 dispatch 的固定开销是 ~0.5 µs**（8 线程），不是 0.1 µs。分组省下的正好是
dispatch 的份额：投影越小，省得越多。

**但真正决定这笔账的是线程数**（`examples/pool_dispatch_bench`，同机、同法）：

| 线程 | 空 dispatch | 32×8 投影 |
|---|---|---|
| 1 | ~0 | 0.1 µs |
| 2 | 0.3 µs | 0.4 µs |
| 4 | 0.4 µs | 0.5 µs |
| **8** | **0.5–0.6 µs** | 0.7–0.8 µs |
| **16** | **11.9–12.0 µs** | 11.7–11.9 µs |

⇒ **dispatch 的代价随 worker 数爆炸**（8→16 线程 20×），这与线程曲线（8→16 线程
倒退）和「默认上限 8 是护栏」是同一件事。于是 Mellum 12B 的账按线程数分档
（每 token 省 672 次 dispatch，44 ms/token）：

| 场景 | dispatch 代价 | 省下 | 端到端 |
|---|---|---|---|
| 本机 x86，8 线程 | 0.5 µs | 0.34 ms | 44 → 43.7 ms（**0.8%**） |
| 本机 x86，16 线程 | 12 µs | 8.1 ms | 44 → 36 ms（**~18%**） |
| aarch64 记录，8 线程 | 26 µs | 17.5 ms | 44 → 26.5 ms（**1.66×**） |

⇒ **分组的价值正比于 dispatch 的代价，而 dispatch 的代价恰好在「池子超订」时爆炸**
—— 也就是线程曲线里 8→16 线程倒退的那一段。**x86 的 8 线程默认配置上这条几乎不值
（0.8%），aarch64 上按记录值是 1.66×，本机 16 线程上是 ~18%。**

> **2026-12-14：aarch64 那一行作废。** 实测那次 dispatch 是 **0.82 µs**（8 线程），
> 不是 26 µs ⇒ 省下 0.55 ms/token，端到端 **32.08 → 30.82 ms/token（1.041×）**。
> 而且 aarch64 上 8→16 线程**不**爆炸（0.82 → 1.18 µs，1.45×）——「超订时 dispatch
> 爆炸」是那台 Windows x86 的性质，不是这一类机器的通性。aarch64 上超订时退化的是
> **算术本身**（1024×1024 投影 8 线程 3.2 µs、16 线程 4.5 µs），分组把每次退化的
> 同步成本摊掉了，所以收益仍然随线程数单调变大（8 线程 −4.5%、20 线程 −8.2%），
> 但机制不是「dispatch 爆炸」。

**2026-12-05 补测（本机，Qwen3.5-0.8B Q8_0 + 核显，`--compute vulkan`，32 token）**：
GPU 模式下 `compute()` 的固定开销同样按 worker 数线性增长，每 worker 约 0.21 s 的
`sys` 时间（每次 12 s 的运行）：1 线程 0.45 s、2 线程 0.66 s、4 线程 1.08 s、
8 线程 1.93 s。`user` 时间不变、GPU 提交耗时也不变（`wait_for_fences` 8.6 ms/次对
9.0 ms），所以它在这台 16 核机器上不拖慢设备——但它是同一条账：**每个小任务都把
N-1 个 worker 全部叫醒**。CPU 侧同一现象的可观测后果见上面的线程曲线（8→16 线程倒退）。

#### 已实现（2026-12-12）：分组机制 + Mellum 解码路径（机制到位，**不是这条 TODO 的结案**）

> **合并 PR #371 ≠ 结案这条 TODO。** 合进来的是**机制**（两个分组入口 + Mellum 解码路径
> 接线）以及它带来的 4–8%；这条 TODO 关心的是「decode 的 dispatch 开销」这件事本身，
> 而**更大的那部分杠杆一动没动** —— 差距在**每个投影跑不满带宽**（见本条末尾的
> 「这条还剩什么」）。⇒ 顶层保持 `[~]`，**不要因为 PR 合并了就把这条标成完成**。

**共享算子层**（`src/ops/kernel/mod.rs`）加了两个分组入口，都是一次
`ComputePool::compute` 覆盖整组：

| 入口 | 形状 | 用途 |
| --- | --- | --- |
| `quantize_and_matmul_group` | 一份输入 + N 个权重 | q/k/v、16 个专家的 up+gate |
| `quantize_and_matmul_group_per_input` | N 个输入 + N 个权重 | 8 个专家的 down（各读各的 SwiGLU） |

两条入口的算术与逐投影路径**逐位相同**：同一份激活量化（`quantize_q8_0_into` /
`quantize_row_q8_k_into`）、同一个 kernel、同一个 `(ith, nth)` 分区。分组只改「进池子
几次」，不改「算什么」。

**两类拒绝要分清**（两条入口都先查形状，再查激活格式）：

| 拒绝原因 | 性质 | 调用方能退回逐投影吗 |
|---|---|---|
| 激活格式不统一（Q8_K 与 Q8_0 舍入不同，混组就得量化两次） | 算术细节 | **能** —— 逐投影算的是同一个东西 |
| 形状不符（成员宽度不同 / 输出长度与权重不符） | **调用方的 bug** | **不能** —— 组只有一份输入，回退拿不到成员要的那份 |

顺序反过来就会出事：回退路径传的是权重声明的宽度，而 `project` 的断言拿它跟共享
输入的长度比 —— debug 版 panic，release 版断言被编译掉、内核用错的宽度去读权重。
Mellum 的三组按构造宽度一致，今天走不到；但这是共享算子的入口，下一个调用方可能
走到，所以形状先查、回退传缓冲区真实长度。

**Mellum 解码路径**（`src/models/mellum/trunk/forward.rs`）按层收成 **4 次 dispatch**：

```
{8 专家的 down}     8 个投影，各读各的输入 → per-input 分组
```

即 28 → 4 次/层，113 次/token（原 785，含输出头那 1 次）。MoE 的执行顺序因此变了（先全部 up、全部
gate、再 SwiGLU、再全部 down），专家的折叠顺序与五个 trace checkpoint 不变。

**逐位一致由两条合成夹具守住**（不需要真权重）：

- `ops::kernel::grouped_matmul_tests` —— 分组 vs 逐投影，Q8_0 与 Q4_K 两种激活格式、
  1 与 4 线程；外加「激活格式混组必须被拒」。
- `models::mellum::trunk::forward::grouped_projection_tests` —— MoE 分组 vs 逐投影的
  专家序列，连输出与五个 trace checkpoint（up / gate / swiglu / down / weighted）一起比。

**一个踩过的坑**：分组持有一份激活时，Q8_K 的槽位步长要用 `div_ceil(QK_K)` 而不是
整除 —— 量化器把宽度**向上**取整到整个 super-block，整除会少给一个 block（调试版
`debug_assert`，发布版越界写）。共享层的 `PreparedRows::prepare` 早有「宽度必须是
256 的倍数」这条检查，两个分组入口都跟它对齐。

**本机实测的 dispatch 开销**（`examples/pool_dispatch_bench`，Windows x86_64，
重复取最小值；表格与推导见上一节「2026-12-12 更正」）：8 线程 **0.5 µs**，
16 线程 **12 µs**。所以这条改动的收益是**分档**的：本机 8 线程约 **0.8%**、
本机 16 线程约 **18%**。**aarch64 那一档已复测，见下一节。**

#### 2026-12-14 aarch64 复测（共享内存的 aarch64 Nvidia 机器那台，TODO-038/039 记的那台机器；驱动 580.173.02）

复测清单的三项都做了。**结论与记录里的预期不同：aarch64 的 dispatch 代价不是 26 µs，
是 0.82 µs —— 差 32 倍。于是 1.66× 的预期变成 1.04×。**

**第 2 项（地基）：一次 dispatch 的固定代价**（`examples/pool_dispatch_bench`，
5 轮 × 30 000 次，取最小值）：

| 线程 | 空 dispatch | 32×8 | 1024×1024 | 2048×2048 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 µs | 0.000 µs | 18.448 µs | 73.296 µs |
| 2 | 0.576 µs | 0.752 µs | 9.664 µs | 36.960 µs |
| 4 | 0.528 µs | 0.832 µs | 5.120 µs | 17.648 µs |
| **8** | **0.816 µs** | 0.880 µs | 3.200 µs | 9.680 µs |
| 10 | 0.928 µs | 1.088 µs | 3.104 µs | 8.272 µs |
| 16 | 1.184 µs | 1.408 µs | 4.496 µs | 13.392 µs |
| 20 | 1.488 µs | 1.664 µs | 4.080 µs | 11.600 µs |

⇒ **8 线程 0.82 µs，不是 26 µs**（差 32 倍）。785 次 dispatch/token ⇒
**0.64 ms/token，占一步 decode 的 2%**，不是 48%。
**「代价由线程数决定、不由投影形状决定」在 aarch64 上成立**（空 dispatch 与形状无关，
形状只决定有多少活搭在同一次 dispatch 上）。
但**「8→16 线程贵 20 倍」不成立**：aarch64 上 8 → 16 线程是 0.816 → 1.184 µs
（1.45×），不是 20×。爆炸的是**投影本身**：1024×1024 在 8 线程是 3.200 µs，
16 线程反而 4.496 µs；2048×2048 是 9.680 → 13.392 µs。
⇒ 线程曲线里「8→16 线程倒退」**在算术里，不在 dispatch 里**。

**第 1 项：端到端 decode 墙钟**（同一个 Q8_0 权重、同一个 prompt
「The quick brown fox jumps over the lazy dog.」、8 线程、128 个输出 token、
两个二进制**交错**跑、重复取最小值）：

| | 总时间（128 token） | decode | tok/s |
| --- | ---: | ---: | ---: |
| 分组前（`origin/main`） | 4410 ms | 32.08 ms/token | 31.2 |
| 分组后（PR #371） | **4216 ms** | **30.82 ms/token** | **32.4** |

⇒ **1.041×（省 1.26 ms/token，4.1%）**，不是 1.66×。
用 **ABBA 顺序**复测（两边轮流先跑，各 16 次，消掉「谁后跑谁占便宜」的偏差）：
128 token 下分组前中位 **4460 ms**（四分位 4449–4475）、分组后中位 **4286 ms**
（4267–4298）—— **两个四分位区间完全不重叠**；8 token 下 572 vs 556 ms 同样不重叠
⇒ 这 4% 不是噪声。（**不要用最小值比**：分组前那 16 次里有一次 3998 ms 的离群值，
最小值会把它翻过来。）
**省下的 1.26 ms/token 对应 672 次省掉的 dispatch ⇒ 每次约 1.9 µs**，
比空 dispatch 的 0.82 µs 大 2.3 倍 —— 多出来的是**尾效应**：分组后每个 worker
连着做 4 个投影，中途不再同步。

**线程扫描**（32 个输出 token，交错，取最小值）：

| 线程 | 分组前 | 分组后 | 差 |
| ---: | ---: | ---: | ---: |
| 1 | 4521 ms | 4478 ms | −1.0% |
| 2 | 2605 ms | 2547 ms | −2.2% |
| 4 | 1626 ms | 1586 ms | −2.5% |
| 8 | 1369 ms | 1308 ms | −4.5% |
| 16 | 1470 ms | 1396 ms | −5.0% |
| 20 | 1411 ms | 1295 ms | **−8.2%** |

⇒ 分组的收益**随线程数单调变大**（1% → 8.2%），但机制**不是**「dispatch 在超订时
爆炸」，而是「超订时算术本身在退化，分组把每次退化的同步成本摊掉了」。

**第 3 项：真权重的逐位**（`RMI_PARITY_TRACE` + `tools/oracle/mellum/check_scalar.py`，
同一 prompt、同一 greedy、8 线程）：

```
checked 16875 tensors, 0 bitwise mismatches, 0 failures
PARITY OK: all compared tensors are bit-identical
```

生成文本也逐字节相同（`Output: 2 + 2`）。17 576 个 trace 文件、17 575 行 manifest，
含 prefill 与 4 个 decode 步。⇒ 「机制正确」推到「这个模型正确」成立。

**顺带更正了记录里的两个基线**

1. **44 ms/token（22.7 tok/s）不复现。** 那个数来自 2026-11-05 的
   「128 tokens: CPU 5672–5742 ms」。把**当时的代码**（`e026ce83`）在今天这台机器上
   编出来、用同一口径跑 128 个输出 token：**中位 ≈ 4500 ms、最小 4050 ms**
   （31.6–35.5 ms/token），今天的 `origin/main` 是 4413–4468 ms。
   ⇒ **44 ms/token 是当时的机器状态，不是代码的性质**；不能拿来当 aarch64 的基线。
2. **26 µs 是减出来的，不是量出来的。** 它来自「44 ms − 23 ms（纯计算下界）」，
   而那个 23 ms 用的是 **~102 GB/s 的带宽估计**（条目里明写「这些带宽是量级估计，
   不是实测」）。同一天的 Mellum oracle README 记的是**实测** 53 GB/s ——
   2.35 GB/token ÷ 53 GB/s = 44.3 ms，**整个 44 ms 已经被带宽吃掉了**，
   里面没有 21 ms 的 dispatch 可找。今天直接量是 0.82 µs。

⇒ **时间到底花在哪**：decode 读 2.35 GB/token，今天这一步是 32.08 ms ⇒
73 GB/s；而输出头单独跑能到 115 GB/s。**差距在每个投影跑不满带宽**
（每层 28 次投影、每次约 3 MB、8 个 worker 各读一小段，尾效应 + 每次 dispatch 的
同步），**不在 dispatch 的固定开销**。要继续提这块，往「让投影读得更满」走
（每层一次 command buffer / 更大粒度的批），不是往「少几次 dispatch」走。

**复测清单**（PR #371 的评论里有同一份；三项都做完了）：

| # | 要量的 | 结果 |
| --- | --- | --- |
| 1 | Mellum 12B 的 decode 墙钟（分组前后各一次） | 32.08 → 30.82 ms/token（**1.041×**，31.2 → 32.4 tok/s）；**不是预期的 1.66×** |
| 2 | 一次 dispatch 的固定代价 | 8 线程 **0.82 µs**、16 线程 1.18 µs、20 线程 1.49 µs；**不是 26 µs**；代价由线程数决定 ✓，8→16 线程**不**爆炸 ✗ |
| 3 | 真权重的逐位（logits 与 greedy token） | 16 875 个张量 **0 处位差**，生成文本逐字节相同 ✓ |

**这条还剩什么**：分组机制本身已落地且逐位一致，收益是 **4–8%**（随线程数）。
**更大的那部分收益（44 → 26.5 ms/token）不存在** —— 它建立在「dispatch 占 48%」
这个由减法得出的数上，而那个数与直接测量差 32 倍。
剩下的空间在「每个投影跑不满带宽」，那要换一层机制（批更大 / 每层一次提交），
不是再合并几次 dispatch。
⇒ **合并 PR #371 不结案这条 TODO**：合的是机制与那 4–8%，「让每个投影读得更满」这个
更大的杠杆**仍未动**。这条保持 `[~]`。
第 3 项把「机制正确」推到「这个模型正确」——本 PR 的夹具已经守住前者（合成权重），
但那是合成夹具。

量的时候：**取最小值不要取均值**（这类测量的噪声是单边的，均值会把「机器当时在干什么」
一起测进去 —— `scripts/thread-sweep.sh` 写明了这条，本 PR 的探针照它改了），
并且**空 dispatch 与真实投影交错测**（别让先测的那组吃亏于时钟爬坡）。

**顺带可以一起验**：#342（TODO-049，`HOLD ON`）的 hold 条件正是「需要一个 runtime 创建
代价高的机器」，那台 aarch64 正好是 —— 两件事合成一次远端测量。

**未覆盖**：Qwen3.5 / Qwen4 / Dory / Spark 的解码路径还在逐投影 dispatch（它们的专家
投影形状与 Mellum 相同，机制已就位，逐个接入即可）；Mellum 的批量 prefill 走
`batch.rs` 的另一条路径，未改。

### TODO-053: Nemotron-3-Nano 30B-A3B（`nemotron_h_moe`）—— 剩按类型家族抽样复验

B1–B7 已完成（Q5_1 dequant kernel、arch 与 config 前缀、MoE 层分支、共享专家与平方
ReLU、oracle 对拍全 52 层 × 6 步逐位一致、CLI / HTTP / JEV 入口、Vulkan 设备路径），
完整契约、量化档对照表与逐项记录都在
[NEMOTRON3_NANO_30B_MOE.md](NEMOTRON3_NANO_30B_MOE.md)。

**剩余（低优先）**：按类型家族抽样 3 档做真实权重复验——`Q6_K`（k-quant 家族，设备
可跑）、`Q4_0`（无 k-quant 的 4-bit 家族）、`IQ4_XS`（i-quant 家族，CPU-only 路径）。
其余维持「类型层面的契约」：上游 22 个量化档的 CPU 路径类型全部支持（`Q4_K_M` 与
`Q8_0` 已下载验证），但未下载权重；10 个 i-quant / Q2_K / Q3_K 档没有设备 kernel，
设备 session 建不起来（`auto` 回退 CPU，`--compute vulkan` 严格报错），给它们做
「设备 vs CPU」评估没有意义。

### TODO-055: Occamy-1.0 的 logits 包络不跨主机（step 6 越界），且 CPU 与设备的 greedy 不同

**现象一：包络越界。** `tools/oracle/pr169` 的 Occamy 默认路径界限是 relative L2 ≤ 0.1，
记录那次（Apple Silicon）逐步为 0.0848/0.0775/0.0390/0.0426/0.0497/0.0707/0.0617/0.0580
—— 自身最大值 0.0848 已经贴边。2026-11-05 在 aarch64 上用同一份权重复验，逐步为
0.0873/0.0491/0.0243/0.0240/0.0336/0.0684/**0.1198**/0.0805 → **step 6 越界**。

不是实现问题：argmax 与 llama.cpp **每一步都一致**（8/8 greedy 逐 token 相同，且与
记录那次相同）；视觉投影 relative L2 0.00070（记录 0.00336）；tokenizer 精确一致。
脆弱点是 step 4 —— llama.cpp 的 top-2 margin 是 0.247，Rust 侧只有 0.039，
host 之间的近似差异足以翻这一步的 token（记录那次就翻了）。

**现象二：CPU 与设备的 greedy 不同。** 同一提示、同为 `--temp 0`：

- CPU：`2 + 2 = 4`
- Vulkan：`2 + 2 equals **4**.`

**在 `origin/main`（不含任何 Occamy 改动）上完全复现** → 不是这条分支引入的。
而 TODO-043 那段写的「occamy-1.0 在 `--temp 0` 下 GPU 与 CPU 逐位一致」用的是**另一份
权重**（含 110 个 F32 二维权重），对这份 Q8_0 checkpoint 不成立。

**待办**：

1. Occamy 的逐步界限改成**两台主机都如实记录**的形式（做法见
   `docs/develop/COMPLETED_NOTES.md` §2.9 与
   `tools/oracle/intern_decision/verification.json`：把界限放宽到能容纳所有跑它的
   主机的实测值，并把逐 step 数值如实记下来），不要让界限只对一台主机成立。
2. 现象二要么定位到具体算子（MoE 路由在设备上的专家选择、还是 Q8_0 量化路径），
   要么把 TODO-043 里那句「逐位一致」限定清楚（哪份权重、哪个 host、哪个 arch）。
   设备侧 MoE 路由目前没有逐层专家 id 的对拍手段 —— `src/models/qwen35/trunk/moe.rs`
   有 `ffn_moe_topk` 的 trace，但 llama.cpp 参考侧没有对应 dump。
   **2026-12-09 清理**：这条的第 2 个分支（「限定 TODO-043 那句」）**已做完** ——
   TODO-043 里补了限定说明（测的是哪份权重、哪台主机、对哪个 checkpoint 不成立），
   依据是 `tools/oracle/pr169/verification.json` 的
   `occamy_reverification_2026_11_05.cpu_vs_device` 与 README 同名小节。
   ⇒ 剩下的只有第 1 个分支：**定位到具体算子**（仍未做，设备侧缺逐层专家 id 的对拍
   手段）。

**关联**：`tools/oracle/pr169/{README.md,verification.json}`（`occamy_reverification_2026_11_05`）、
`src/models/qwen35/trunk/moe.rs`、`src/ops/kernel/qtensor_owned.rs`（设备 Q8_0 路径）。

---

### TODO-057: qwen35moe（Occamy-1.0）的设备 decode 比 CPU 慢 4 倍 —— 每 token 320 次专家投影太碎

**实测**（aarch64，Q8_0，8 线程，`--temperature 0`）：

| 场景 | | CPU | Vulkan | 设备/CPU |
| --- | --- | --- | --- | --- |
| 文本 32 token | prefill | 1.088 s | **0.632 s** | **0.58×** ✅ |
| | decode 32 token | 2.034 s | 8.164 s | **4.0×** ❌ |
| | 生成速率 | **15.2 t/s** | 3.8 t/s | 0.25× ❌ |
| | 端到端 | 10.2 tok/s | 3.6 tok/s | 0.35× ❌ |
| 图像（1 token） | 视觉编码 | 0.540 s | 0.539 s | 1.00×（塔的注意力/SSM 仍在 CPU） |
| | prefill | 1.596 s | **1.032 s** | 0.65× ✅ |

**原因**：Occamy 每 token 每层要算 **8 个路由专家**（256 选 8）+ 1 个共享专家，
40 层 → 每 token **360 次极小的投影**（1×2048 → 1×512）。设备的 prefill（一次几百行）
划算 ✓，但 decode 是 360 次单行 dispatch ✗ → 每次的固定开销大于那点算力 ✗。

与仓库里已有的结论同源：TODO-052（每投影一次 pool dispatch，784 次里 26 次的开销大于活）、LFM2.5 的
`min_gpu_matmul_outputs` 阈值（单行投影留在 CPU）。**qwen35moe 的 decode 目前没有
类似的"留在 CPU"策略** —— 单行专家投影在设备上必然亏。

**待办**：

1. 给 qwen35moe 的 decode 加阈值：专家投影的行数太少时留在 CPU（与
   `min_gpu_matmul_outputs` 同思路），至少让 `--compute vulkan` 的 decode 不比 CPU 慢。
2. 或者让专家权重常驻设备、按层合并成一次 dispatch（`BatchedLinearRuntime::with_output_slots`
   + `run_group_gpu` 已支持一个 command buffer 里记多个 matmul ✓）。
3. 视觉塔那边：只有 matmul 上了设备，注意力/SSM 仍在 CPU → 视觉编码在设备上没有收益
   （0.539 s vs 0.540 s）。要么补齐，要么在文档里说明。

**关联**：`src/models/qwen35/trunk/moe.rs`、`src/models/qwen35/vision/mod.rs`、
`src/ops/kernel/vulkan.rs`（`min_gpu_matmul_outputs`）、TODO-052。

---

### TODO-058: qwen35 的 CLIP 视觉塔（mmproj）已接线，剩铺开与逐模型 oracle

**现状**（2026-12-21 更新：设备路径**已接线**、默认关，见下）：文本塔在设备上，视觉塔的
**投影与注意力也有了设备路径**。

- 文本塔（`qwen35moe` / Occamy-1.0）：**完整在设备上** —— trace 显示
  `scope=resident_hybrid_decoder backend=Vulkan`（prefill rows=19、decode rows=1），
  733 个权重张量一次性上传 36.35 GB，之后每 token 41 次 submission；但比 CPU 慢 4 倍
  （3.8 vs 15.2 t/s）→ 见 TODO-055。
- 视觉塔（mmproj）：**已有设备路径，默认关** —— 两个开关：
  `RMI_VISION_DEVICE_ATTENTION=1`（注意力）与 `RMI_VISION_DEVICE_MATMUL=1`（投影）。
  核显上注意力**持平**、投影**慢 25-38%**（两者一起慢约 20%）；**独显上翻转**（塔级
  整塔 6.1×、端到端 vision 阶段 3.02×：81.2 s → 26.9 s）。漂移在仓库口径内（塔级相对
  L2：F16 塔 7.3e-3、BF16 塔 1.7e-3；行为门限 top-1 相同）⇒ 测量与逐段归因见下面
  「第 1 步 / 之二 / 之三」与 `COMPLETED_NOTES.md` §4.54-§4.56。
- ZDTaichu5.0 的 RADIO 塔**已经**接上设备（`src/models/zdt/vision/mod.rs:115` 先试
  `weight.try_vulkan_rows(...)`）→ 同一仓库里两种做法并存。

**影响面**：qwen35 的 CLIP 塔是多模型共用的底座（Qwen3.5-0.8B/2B、Qwen3.8-27B、
OvisOCR3、Sage-A1.5、Holo4-27B、LensVLM-9B、Occamy-1.0、Intern-Decision-0.8B、
PhysBrain1.5-2B、Qwen-Drive、LongCat 图像、Omni、BGE-VL-Screenshot，≥12 个），
改它会改掉所有这些模型的图像输出 ⇒ **默认关**：测量已经做完（第 1 步 / 之二 / 之三），
剩下的活是**逐模型跑各自的 oracle**，逐个模型验过再开。

---

#### 第 1 步（已完成，2026-12-19）：F16 的设备/CPU 差已量出

**做法**（默认路径不动）：`src/models/qwen35/vision/mod.rs` 的
`matmul_weight_batch_pooled` 加了一个**默认关闭**的分支
（`RMI_VISION_DEVICE_MATMUL=1` 打开）：F16 权重走
`weight.try_vulkan_rows(...)`，即 ZDT 塔那条路。设备的 F16 kernel（`f16_matmul` /
`f16_matmul_tiled`）**在寄存器里把激活舍入到 F16**，与 CPU 的批量路径
（`forward_batched` 每个 token 舍入一次再跑 F16×F16 点积）**同一契约** ⇒ 两侧的激活
相同，只可能是归约顺序不同。

**机器**：Intel Core Ultra 5 125H 核显（ANV），Qwen3.5-0.8B + `mmproj-F16`
（12 层、768 维、F16 ViT 权重、768×768 ⇒ 2304 patch），`tests` 里的
`qwen35_vision_device_f16_difference`（逐层 trace）与
`qwen35_vision_device_embeddings_keep_the_text_tower_answer`（行为门限）。

| 量 | 值 | 说明 |
| --- | --- | --- |
| **逐投影的差**（第 0 层的 `query`） | **3.39e-7** 相对 L2 | ≈1-2 ULP of F32；**纯归约顺序差** |
| 轮转后的 query | 3.41e-7 | mRoPE 是 CPU 上的逐元素算子，两侧相同 |
| 逐层输出 `layer_out[0…11]` | 4.70e-5 → 2.50e-4 → 4.17e-4 → 5.11e-4 → 6.33e-4 → 1.20e-3 → … → **3.07e-3** | 单调放大 |
| **塔的最终投影** | **8.77e-3** 相对 L2（scaled max 5.57e-2） | 逐位相同的元素 6/589824 |
| **文本塔的 logits** | **5.81e-2** 相对 L2 | 文本塔自己又放大 6.6 倍 |
| **行为门限** | **top-1 相同**（都是 token 357） | margin 1.64 → 0.97，**不是翻转边缘** |
| 速度（本机核显） | CPU 9.9-11.2 s vs 设备 15.0-16.1 s | **设备慢 ~45%** |
| 设备侧开销 | 111 submissions、51 次权重上传、195 MB、峰值 1.1 GB | 塔有 51 个 F16 权重 |

#### 第 1 步之二（已完成）：注意力也上设备

**做法**：`src/models/qwen35/vision/mod.rs` 的 `forward_vit_layer` 在注意力那一段加了
第二个**默认关闭**的分支（`RMI_VISION_DEVICE_ATTENTION=1`）：把 q/k/v 从 ViT 的
`[head, token, dim]` 重排成设备的 `[token, head, dim]`，交给共享的 `AttentionRuntime`
（`causal=false`），再排回去。这座塔没有 `clip.vision.n_wa_pattern` ⇒ **全局双向注意力**
⇒ 共享 runtime 能直接表达（qwen3-vl 的塔已有同一套实现）。
**窗口层留在 CPU**：`n_wa_pattern == 8` 的塔有窗口注意力，共享 runtime 只有 causal 开关，
表达不了 mask ⇒ 那类塔（Qwen2.5-VL 系的 CLIP）自动留在 CPU。

**同一台机器、同一 fixture 的三种配置**（每种 2-3 次，取范围）：

| 配置 | 设备上的部分 | CPU 塔 | 设备塔 | 塔输出相对 L2 | 文本 logits 相对 L2 | 行为门限 | 设备侧 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `matmul` | 4 个 F16 投影 | 10.2-11.1 s | 13.3-14.1 s | 8.77e-3 | 5.81e-2 | top-1 同（357），margin 1.64→0.97 | 111 提交、195 MB 上传 |
| `attention` | 12 层注意力 | 10.4-11.4 s | **10.4-11.3 s** | 7.80e-3 | 4.51e-2 | top-1 同（357），margin 1.64→1.38 | 13 提交、255 MB 写 / 85 MB 读 |
| `device` | 两者 | 10.3-11.5 s | 12.8-13.2 s | 7.25e-3 | 5.02e-2 | top-1 同（357），margin 1.64→1.09 | 123 提交、195 MB 上传 |

**逐层归因（attention 模式）**：`query` 与 `rotated_query` **逐位相同**（投影还在 CPU）⇒
差异确实起自第 0 层的注意力（`layer_out[0]` = 6.00e-5，比投影那次的 3.4e-7 大两个量级
—— 注意力是 2304 长度的归约，顺序差累积得更多），随后同样被 12 层放大到 3.38e-3。

**读法**：

1. **注意力上设备在核显上是「持平」**（10.4-11.3 vs 10.4-11.4）—— 设备的注意力与 CPU
   的注意力一样快（注意力的访存模式对 GPU 友好，而 iGPU 的算力与 CPU 同量级）。
   **投影上设备则是亏的**（慢 25-38%）：每个权重建一个 runtime、195 MB 上传，而 F16 的
   float 路径在 iGPU 上没有优势 ⇒ **投影那部分要等独显**（那里权重常驻与 F16 吞吐才有
   意义），**注意力这部分在核显上就已经中性**。
2. **两个机制的漂移量级相当**（投影 8.8e-3、注意力 7.8e-3、两者 7.3e-3），且**行为门限
   都过**（top-1 相同、margin 健康）⇒ 数值上仍然没有阻止铺开的理由。
3. 这次也印证了「**注意力是塔的主要成本**」：2304 patch 的注意力是 O(n²)，768² 的图
   一层 0.645 s、12 层 7.7 s，占塔的 60% 以上（448² 时占 27%）。

**读法**：

1. **F16 那道闸不是闸**。逐投影的差在 **F32 的舍入地板**（3.4e-7）上 —— 设备侧不是
   「另一种 F16 语义」，只是归约顺序不同（CPU 的 AVX2 点积是 8 lane + hsum，设备的
   tiled F16 kernel 沿 n_in 串行累加）。TODO 里担心的「F32 激活 vs F16 激活的投影差
   0.0268」**不适用**：设备在寄存器里做了与 CPU 一样的激活舍入。
2. **放大来自塔自己**。3.4e-7 → 8.8e-3 是 12 层 ViT 的放大（×26000），不是设备误差
   在变大；文本塔再放大 6.6 倍到 5.8e-2 —— 与仓库其他设备路径的量级相同
   （nanbeige 的设备路径 logits 差 8.2e-2，门限 12%）。
3. **行为门限过了**，且 margin 健康 ⇒ 数值上**没有**阻止铺开的理由。

#### 第 1 步之三（2026-12-21）：**独显复核** —— iGPU 的「持平 / 亏」在独显上翻转

**做了什么**：在 NVIDIA 机器（aarch64 20 核、121 GiB 统一内存、驱动 580.173.02）上把上面
两个机制重测一遍，fixture 换成 **Qwen-Drive 的 BF16 mmproj**（768² ⇒ 2304 patch、
**24 层**、hidden 1024、FFN 4096）⇒ 顺带补上本条目一直缺的一格：**BF16 的塔**。
BF16 塔能上设备是因为它的 CPU 契约**不把激活舍入**（激活留在 F32），设备的 BF16 路径
同样 F32 累加 ⇒ 两侧乘积相同、只有归约顺序不同（与 F16 那条论证同形，理由不同）。

**塔级逐段**（塔自己的差异测试 + `PROFILE_VIT_LAYER=1`，第 23 层稳态，单位秒）：

| 段 | CPU | 只搬注意力 | 只搬投影 | 两者 |
| --- | --- | --- | --- | --- |
| ln1+qkv | 0.081 | 0.086 | **0.020** | **0.020** |
| rope | 0.012 | 0.012 | 0.012 | 0.012 |
| **attn** | 0.869 | **0.016（54×）** | 0.871 | **0.014（62×）** |
| attn_out | 0.029 | 0.029 | **0.009** | **0.012** |
| ln2+ffn_up | 0.110 | 0.115 | **0.020** | **0.026** |
| act | 0.113 | 0.112 | 0.112 | 0.112 |
| ffn_down | 0.261 | 0.260 | **0.024** | **0.024** |
| **层合计** | **1.476** | **0.629** | **1.068** | **0.220** |

⇒ **收益严格可加**：CPU − 只搬注意力 = 0.847，CPU − 只搬投影 = 0.408，和 1.255，而
CPU − 两者 = **1.256**。

**塔级整塔与设备侧的账**：

| 配置 | 塔（CPU，4 线程） | 塔（设备） | 倍数 | 相对 L2 | scaled max_abs | 提交 | 权重上传 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 只搬投影 | 35.9 s | 26.5 s | 1.36× | 1.98e-3 | 5.92e-3 | 268 | 99 次 / 658 MB |
| 只搬注意力 | 35.9 s | 16-23 s | 2.2× | 1.55e-3 | 4.30e-3 | 25 | **1 次 / 1 KB** |
| 两者 | 34.5 s | **5.9 s** | **6.1×** | 1.73e-3 | 5.69e-3 | 292 | 99 次 / 658 MB |

**端到端**（Qwen-Drive 官方 demo 单场景，18 帧，20 线程，`--compute vulkan`）：

| 配置 | vision | prefill | planner | 墙钟 | 用户 CPU |
| --- | --- | --- | --- | --- | --- |
| 基线（塔在 CPU） | 81.20 s | 100.28 s | 6.78 s | 3:09.55 | 783.5 s |
| 只搬注意力 | 42.62 s（1.91×） | 100.10 s | 6.58 s | 2:30.57 | 358.4 s |
| 只搬投影 | 71.03 s（1.14×） | 101.36 s | 6.67 s | 3:00.51 | 487.8 s |
| 两者 | **26.92 s（3.02×）** | 100.08 s | 6.48 s | **2:14.89（1.38×）** | **45.2 s** |

行为门限：三种配置的规划轨迹**逐 token 相同、文本逐字相同**，轨迹最大差 0.0403 m / 量程
6.4 m（0.63%）—— 与 PR #428 记录的**文本塔自己的设备差**同值 ⇒ 塔上设备没有额外贡献
可见的漂移。

**读法**：

1. **「等独显」兑现了，但兑现的方式不是「独显算得快」，而是「独显的固定成本占比低」**。
   注意力没有权重 ⇒ 上传 1 KB；投影要 99 次上传 / 658 MB（每个权重建一个 runtime）
   ⇒ **在算力弱的核显上，投影那部分被固定成本吃掉（亏 25-38%），在独显上变成赚**
   （塔级 1.36×、端到端 vision 1.14×）。
2. **注意力的加速比最大（单段 54-62×）但它只占层成本的 59%；投影只占 33%** ⇒ 两个
   机制都上设备才有整塔的 6.1×；只上一个时端到端 vision 只有 1.14-1.91×。
3. **塔的 dtype 决定漂移的量级**：BF16 塔的投影漂移 1.98e-3，比 F16 塔（8.77e-3）小
   4.4 倍 —— BF16 塔两侧都不舍入激活，乘积相同、只有归约顺序不同；F16 塔两侧都把激活
   舍入到 F16，误差在投影那层就已经更大。**漂移是契约的函数，不是硬件的函数**。
4. **~~有一个未复现的异常读数要盯~~ —— 已定位并修掉**（2026-12-22，见 TODO-138 /
   COMPLETED_NOTES §4.66）：注意力档的相对 L2 连跑 9 次逐位相同（1.550408e-3），
   两者档 3 次也相同（1.728701e-3）；**但最早一批的第 3 次运行给出 1.76e-2**（大 11 倍、
   逐位相同的元素从 60 掉到 8），之后的 14 次（空闲 / 与跑测并发 / 紧跟投影档）全部回到
   稳态。**根因就是 host 读设备写的映射内存读得比写入落地还早**（fence 只管执行顺序，
   不管可见性）⇒ 那次跑测读到的是**上一次调用留在同一区域里的旧值**，于是差值突然放大
   11 倍。**注意力的读回与投影的读回都补上了 `SHADER_WRITE → HOST_READ` 的边**
   （`VulkanContext::host_read_barrier`）⇒ 修后同一测试连跑多次都是 1.728701e-3，
   端到端同一场景两遍的规划轨迹逐位相同（`max_abs_diff = 0`，改前差 0.043 m / 6.4 m）。
   ⇒ **这条不再是回归项，改成了「host 读回映射内存必须有那条边」的通则**（仓库里还没扫完
   的读回点见 TODO-138 第 2 项）。

**第 2 步的结论**：差**在界内**（按仓库的设备路径口径：误差 + 行为等价）⇒ 可以谈铺开，
但**铺开本身还没做**，剩下的按原条目：

0. **与 Qwen-Drive 那条设备路径的条目合流 —— 已合**（2026-12-21）：两条目都进了 main，
   TODO-133（Qwen-Drive 的设备路径）把本塔列为第 ⑤ 项（「CLIP 视觉塔的设备路径（并入
   TODO-058）」），它的设备覆盖矩阵里「CLIP 视觉塔（mmproj）」那一行已改成「✅ 已有设备
   路径（注意力 + 投影，默认关）」⇒ 两边对得上。
0.5 **⚠ 铺开的前置条件多了一条：设备路径要逐次可复现**（2026-12-21 撞上，2026-12-22
   **根因定位并修掉**，见 **TODO-138** 与 COMPLETED_NOTES §4.66）。塔的设备路径在**帧大小
   变化**之后**不是逐次可复现的**：同一次二进制、同一张图，两次跑测的结果不同（轨迹差
   0.043 m / 6.4 m），而 CPU 塔基线连跑 5 次逐字节相同。根因是 **host 读设备写的映射
   内存读得比写入落地还早**（fence 只管执行顺序，不管可见性；仓库在 `submit_read_f32`
   里早有这条边，注意力的读回与投影的读回都缺）⇒ 已修（`VulkanContext::host_read_barrier`），
   修后 device 模式 8/8 连跑逐位相同、端到端同一场景两遍轨迹逐位相同。⇒ 铺开前的检查表
   要加「同一输入跑两遍、要求逐位相同」，**这条结案之前不铺开**。
1. **逐模型跑各自的 oracle**（≥12 个模型共用这座塔）。Qwen-Drive 的 oracle 工具链是齐的
   （`tools/oracle/qwen_drive/`：llama.cpp 的 VLM/vision trace patch + PyTorch 的 planner
   oracle），**本机只是没有那份 checkpoint**（原始权重 VLM 9.08 GB + planner 2.08 GB +
   perception 0.5 GB，按 SHA256 锁定）⇒ 拿到权重就能跑，不是「跑不了」。
2. **CPU 路径必须继续逐位**（它是参考）：本分支默认关闭，CPU 路径一行未改 ✓。
3. **收益上限**（原第 3 步）：**已做** —— 注意力与投影都能上设备（见上）。核显上：注意力
   **持平**、投影**慢 25-38%**、两者一起**慢 ~20%**；**独显上翻转**（第 1 步之三）：
   塔级注意力单段 54-62×、投影单段 2.3-10.9×、整塔 6.1×，端到端 vision 阶段 3.02×
   （81.20 s → 26.92 s），整条规划路径 3:09.55 s → 2:14.89 s。⇒ 「等独显」这个赌注
   兑现了，但兑现的机制是**固定成本占比**（见第 1 步之三的读法 1），不是「算得快」。
4. **设备侧的工程问题**：F16 塔有 51 个权重、BF16 塔有 99 个，`try_vulkan_rows`
   **每个权重建一个 runtime**（F16：195 MB 上传、111 次提交；BF16：**658 MB 上传、
   268 次提交**）—— 这与 ZDT 塔那条已知结论一致（「权重多、每个权重用得少」的模型要压
   runtime 创建）。**注意力没有这个问题**（1 次上传 / 1 KB）⇒ 上塔的设备路径时，
   **注意力先上、投影后上**。
5. **BF16 的塔已放行**（2026-12-21）：塔的 BF16 权重走**不舍入激活**的普通 kernel，
   设备的 BF16 路径同样 F32 累加 ⇒ 两侧乘积相同、只有归约顺序不同（塔级相对 L2
   1.98e-3）。F16 的塔仍按原路径放行。

**关联**：`src/models/qwen35/vision/mod.rs`（分支 + 两个测试）、
`src/app/text/mod.rs`（行为门限测试）、`src/models/zdt/vision/mod.rs`、
`src/ops/kernel/vulkan.rs`、`src/compute/linear.rs`、TODO-055。

---

### TODO-059: EmbeddingGemma-2 的媒体路径慢在**视觉塔**，不在文本塔（2026-12-14 更正）

> **2026-12-14 更正**：本条原先的标题与「根因」**与现行代码不符**，实测已否证。
> 原文保留在下面（「原记录」），更正与新证据在前面。

**更正一：文本塔一直走线程池。** 原记录说 `forward_inputs`「从不通过它分发」、
`per_layer_model_proj` / `text_embproj`「逐 token 直接调 `Weight::forward`」——
**这在 #211（`3f798030`，2026-11-06）之后的代码里不成立**：`src/models/embeddinggemma2/text.rs`
的 Step 2/3/4 全部走 `forward_rows(&self.pool, …)`，而 `forward_rows` 用
`pool.compute` 按行分区。原记录那几条测量是在**合并前的分支**上做的
（`65b8ca11` 那版确实没有 `forward_rows`）。

**更正二：媒体路径不是单核。** 本机（x86_64 / 18 核 / Intel 核显 + lavapipe，
768×768 图，`--compute cpu`）实测：

| 线程 | Embedding 耗时 | CPU% |
|---|---|---|
| 1 | 60.6 s | 99% |
| 8 | 15.9 s | **551%** |

⇒ 8 线程快 **3.8×** ⇒ 「`user ≈ real` ⇒ 只用一个核」在本机不成立。

**更正三：「比文本慢 50 倍」的两个数不可比。** 原记录比的是**文本 ~5 token（1.0 s）**
与**媒体 ~280 soft token（50.8 s）** ⇒ 媒体路径的 token 数是文本的 56 倍；
而且媒体路径还要跑**视觉塔**（768×768 ⇒ 48×48 = **2304 个 patch**），
文本路径根本没有这一段 ⇒ 两者本来就不是同一件事。

**现在的真实成本结构**（本机实测，768×768 图）：

| 段 | 耗时 |
|---|---|
| 视觉塔（2304 patch，16 层，含 O(n²) 双向注意力） | **≈ 14.8 s** |
| 文本塔（≈ 280 soft token） | ≈ 1.6 s |

⇒ ⇒ **媒体路径的成本在视觉塔**。它的注意力**已经是并行的**
（`src/models/embeddinggemma2/vision.rs:639` 用 `pool.compute` 分发 (patch, head) 任务），
慢的原因是**算法量本身**：每个 (patch, head) 要扫全部 2304 个 key ⇒
27 层 × 2304² × 8 head × 64 dim ⇒ **O(n²) 的算子量**，
而 `dot_f32` 被调用 2304 × 8 × 2304 × 27 ≈ **11 亿次**（调用开销本身就很可观）。

> **2026-12-15 补充**：上面的「27 层 / 8 head」是旧记录，实际是 **16 层 / 12 head**
> （`gemma4-embedding.vision.depth=16`、`attention.head_count=12`）。
> 而「慢的原因是算法量本身」**这个归因是错的**：16 层 × 2304² × 12 head × 64 dim
> ≈ **130 GFLOP**，在本机上不到 1 s ⇒ ⇒ **瓶颈是实现，不是算子量**
> （每个任务重新分配一条 scores 行、11 亿次 64 宽的 `dot_f32`、手写的标量 V 归约）。
> 分块 + SIMD 归约之后视觉塔注意力 8.5 s → 4.5 s ⇒ 详见
> [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §4.30 ✓。

**待做**（**需要另开一条**，本条只更正事实）：

1. ~~视觉塔注意力的**分块/tiled** 实现~~ ⇒ **已完成（2026-12-15）**：判据取
   **声明过的误差界**（不是逐位），视觉塔注意力 8.5 s → 4.5 s，整图 18.5 s → 14.5 s
   ⇒ 详见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §4.30 ✓。
2. `dot_f32` 的**调用开销**：11 亿次小函数调用 ⇒ 换成内联/批量 kernel 是一条低风险的路。
   ⇒ **部分完成（2026-12-15）**：分块后调用次数不变（分块省的是 K 的访存，不是调用数）
   ⇒ 要真正减少调用数，得把 QK^T 写成一次 GEMM ⇒ **仍未做** ✓。
3. 视觉塔里剩下的串行段（RMSNorm + 轴向 RoPE，逐 patch 逐 head，31M 次超越函数）
   也可以分发到池上。⇒ **实测不是瓶颈**（每层 6.5 ms / 16 层 0.1 s，占比 1%）✓。

**原记录（2026-10，已否证的根因）**：

**实测**（aarch64，8 线程可用，`--embedding`，同一个 1.29 GB GGUF）：

| 路径 | token 数 | 耗时 | user/real |
| --- | --- | --- | --- |
| 文本 | ~5 | **1.0 s** | 0.88 / 1.00 |
| 图像（媒体路径） | ~300（280 个视觉 soft token + 提示） | **50.8 s** | 50.75 / 50.97 |

`user ≈ real` → **只用了一个核** ✗。视觉塔本身不慢
（`tests/embeddinggemma_2_vision_smoke` 48×48 输入 0.76 s ✓）。

**根因（已否证）**：`src/models/embeddinggemma2/text.rs` 的 `EmbeddingGemmaTextModel` 持有
`pool: Arc<ComputePool>`（第 295 行 ✓、构造于第 306 行 ✓），但 `forward_inputs`
**从不通过它分发** ✓ —— 全文只有字段、构造和一句 "mean pool" 注释引用 `pool` ✓：

- Step 2 的 `per_layer_model_proj`（768 → 24×per_layer_width）**逐 token** 直接调
  `Weight::forward` ✓
- Step 3 的 24 层 transformer ✓
- Step 4 的 `text_embproj` 也是**逐 token** ✓

其它模型（qwen35 / llama / gemma4 …）都在这些循环里用 `ComputePool` ✓。

**待办（已由 2026-12-14 的改动部分完成）**：

1. 把 `forward_inputs` 的逐 token 循环按 token 分块交给 `ComputePool::compute` ✓
   —— **这条本来就已经满足**（`forward_rows`），无需改动 ✓。
2. Step 2 的 `per_layer_model_proj` 是逐 token 独立的 ✓，可以**一次算完整批**
   （`PreparedRows::matmul_group` 或批量 kernel ✓）—— **也已满足** ✓。
3. 改完复测：媒体路径应从 50 s 降到个位数秒 ✓ —— **媒体路径没降**
   （本机 15.9 s，瓶颈在视觉塔 ⇒ 见上）✓；但**文本塔的注意力被并行化 + 窗口化**了
   （2000 token：46.9 s → 14.9 s）⇒ 详见
   [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.29 ✓。

**同一处的第三个后果：`--compute vulkan` 下 EG2 一个算子都不上设备。**

实测（`--embedding --prompt 'The sky is blue'`，同一份 GGUF）：

| 后端 | 耗时 | trace |
| --- | --- | --- |
| CPU | 779 ms | — |
| Vulkan | 762 ms | **没有任何 `scope=` 行** ✓ |

CLI 接受 `--compute vulkan` 并如实报 `backend=partial mode=embedding` ✓，但耗时与 CPU 一样 ✓。

> **2026-12-14 更正**：原文把原因判成「塔的 matmul 直接调 `Weight::forward` ✗，
> 没有 `try_vulkan_rows` 分支 ✗」—— **这条已过期**：`forward_rows` 现在**有**
> `try_vulkan_rows` 分支（`src/models/embeddinggemma2/text.rs`，
> `#[cfg(feature = "vulkan")]` 块内）⇒ 设备不接活的原因在别处。
> **需要复核**：本机没有独显（只有 lavapipe），**「设备为什么没接活」这条要在有独显的
> 机器上重新测**；复核方式：`--compute vulkan` + `RMI_PARITY_TRACE_NODES=1`，
> 看文本塔的投影有没有进 `scope=`。

**收益预估**：文本路径本来就快（0.8 s ✓ → 收益小 ✓）；媒体路径的收益取决于
**视觉塔**能不能上设备（那才是 15 s 的大头 ✓）⇒ 见上面的待办 ✓。

**关联**：`src/models/embeddinggemma2/text.rs`、`src/models/embeddinggemma2/mod.rs`
（`compute_media_embedding`）、`tests/embeddinggemma_2_vision_smoke.rs`、TODO-058。

---

### TODO-060: EmbeddingGemma-2 的设备路径与 CPU 差 0.033 —— 设备的量化归约契约未对齐

**背景**：EG2 的文本塔已改为持 `Weight`（GGUF 契约 ✓）并批量化 ✓，
`--compute vulkan` 下设备确实接活 ✓（trace：`backend=Vulkan rows=263` ✓、
媒体路径 1083 次 submission ✓）。但实测：

| 对比 | relative L2 | cosine |
| --- | --- | --- |
| CPU kernel vs Vulkan（同一提示、768 维输出） | **0.03330** | 0.99948 |
| CPU kernel vs 上游 HF transformers 参考 | 0.05069 | 0.99873 |

即：**设备的量化 matmul 与 CPU 的量化 matmul 本身就不一致** ✗（0.033 ✓），
这与 F16 契约缺口同类 ✓ —— 设备侧的 Q8_0/BF16 归约（shader 的
累加顺序/中间精度 ✓）与 CPU kernel 不同 ✓。

**影响**：嵌入模型对向量敏感 ✓ —— 同一提示在 CPU 与 GPU 上会得到不同的 768 维向量 ✓
（cosine 0.9995 ✓，看起来接近但不是同一个向量 ✓）。仓库的惯例是
「GPU 路径必须与 CPU 一致 ✓」（ZDTaichu5.0 实测差 ~5e-7 ✓），这里差 0.033 ✗。

**2026-11-06 定位结果**（视觉塔注意力上设备 ✓）：

| 对比 | relative L2 | cosine |
| --- | --- | --- |
| 视觉塔：设备 vs CPU | **0.00000858** | 1.00000000 ✓ |
| 媒体最终向量：设备 vs CPU（自动策略） | **0.006413** | 0.99998 |
| 媒体最终向量：设备 vs CPU（`--compute vulkan`） | 0.006492 | 0.99998 |
| 纯文本：设备 vs CPU | 0.008853 | 0.99996 |
| 纯音频：设备 vs CPU | 0.018612 | 0.99983 |

差异**不在注意力** ✓ —— 视觉塔的设备注意力走 F32 的融合双向 kernel ✓
（`AttentionRuntime` ✓、`shaders/glsl/attention_online.comp` ✓，无 mask ✓、
Gemma4 的单位 scale ✓），两边一致到 1e-5 ✓。

差异在 **F16 matmul 的激活精度** ✓：设备的 `shaders/glsl/f16_matmul.comp` ✓
把激活舍入到 F16（`round_f16_rte` ✓，对齐 ggml ✓），而 CPU 的 F16 kernel ✓
（`src/ops/kernel/f16/neon.rs` ✓）只把**权重**转成 F32 ✓、激活保持 F32 ✓。
也就是说**设备侧才是 ggml 语义 ✓，CPU 侧更精确 ✓** —— 差 0.0089 的方向与
F16 契约缺口一致 ✓。

**待办**：

1. 决定契约方向 ✓：要么让 CPU 也把激活舍入到 F16 ✓（对齐 ggml/llama.cpp ✓，
   但会拉大 CPU 与上游 HF 的差 ✓ —— 目前 CPU vs HF 是 0.0507 ✓），
   要么让设备保留 F32 激活 ✓（偏离 ggml ✓）。
2. 对齐之前如实记录数值 ✓（已写进 `tools/oracle/pr169/verification.json` ✓
   的 `device_attention_2026_11_06` ✓ 与 README ✓）。
3. 媒体最终向量仍差 0.0064 ✓（自动策略）/ 0.0065 ✓（`--compute vulkan` ✓），
   都在 oracle 的 0.02 界内 ✓；CPU 路径是 0.0147 ✓。

**关联**：`src/ops/kernel/vulkan.rs`（`try_matmul` ✓）、
`shaders/glsl/f16_matmul.comp`、`src/ops/kernel/f16/neon.rs`、
`src/models/embeddinggemma2/text.rs`、`src/models/embeddinggemma2/vision.rs`
（设备注意力 ✓）、`tests/embeddinggemma_2_device_parity.rs` ✓。
---

### TODO-061: Nemotron-3 Nano 4B 的 Mamba-2 SSM 层上设备 —— 剩长上下文与其它显卡验收

阶段 2 已完成（2026-11-09，42 层全部在设备上，`nemotron_h` 已列入
`ComputePolicy::has_complete_device_path`；GPU↔CPU 逐位一致）。

**待办**：

1. 30B-A3B（`nemotron_h_moe`）的 expert routing 还没有设备路径（TODO-053）。
2. 单 token 的 DP4A Q8_0 matmul（共用 kernel，影响所有模型）→ 见
   [TODO-062](#todo-062-q8_0-权重的-transposed-layout共用-kernel影响所有模型)。
3. 更长的上下文与其它显卡/驱动未验收。

**关联**：`src/vulkan/nemotron_h.rs`、`src/models/nemotron_h/trunk/forward.rs`、
`src/vulkan/ops.rs`（`record_kv_write_rows_f32`、`record_attention_scores_f32_rows`、
`record_softmax_f32_rows`、`record_attention_values_f32_kv_rows`）、
`shaders/glsl/nemotron_h_ssm_*.comp`、`shaders/glsl/exp_ggml.glsl`、
`shaders/glsl/nemotron_h_ssm_libm.glsl`、TODO-053（30B 契约）。
阶段 2 的记录与九个 GLSL/SSM 踩坑清单见
[COMPLETED_NOTES.md](COMPLETED_NOTES.md) §3.10。

---

### TODO-062: Q8_0 权重的 transposed layout（共用 kernel，影响所有模型）

**状态**：⚠️ 已实现（`RMI_GPU_Q8_TRANSPOSED=1` 开启），默认关闭；逐位一致已验证。
x86/AVX2 + NVIDIA 的硬件验收已完成（2026-12-08）；标量主机与全量测试 flake 仍待处理。

**问题**：单 token 生成慢，瓶颈在**权重访存模式**，不在 int8 算力。
`q8_matmul_grouped.comp` 给每个 lane 一行权重，一个 warp 于是读 32 个
「相隔一整行」的扇区，而且每个 4 字节的 payload 读取都跨过 34 字节的 block
边界，要从两个字里拼出来。`src/vulkan/q8_layout.rs` 里记过实测：
这个 kernel 在 aarch64 上只有 **55-59 GB/s**，而设备读同样的字节能到
**138-171 GB/s** —— kernel 输给了自己的访存模式，不是输给内存系统。

**做法**：仓库里早就有 transposed layout（把 64 行 tile 的 block 归到一起，
payload 连续且 4 字节对齐），但**它从来没跑起来过**：

- `Q8_MATMUL_TRANSPOSED` 常量写的是 `OPERATOR_SHADERS.len() - 1`，
  只有在该 shader 排在表尾时才对。Nemotron 的算子追加到表尾之后，
  这个常量就跟着表长走，**「转置 matmul」实际跑的是 SSM norm shader**：
  dispatch 正常完成、什么都不写。已修（见 `8c50c59`），并加了一个
  「每个 pipeline 常量都必须指向它命名的 shader」的测试，防止再漂移。
- transposed layout 原来只服务 one-row kernel。tiled kernel 给每个 lane 一列
  输出、读那一列的 block，64 个 lane 触到的 64 行同样相隔
  `blocks_per_row * 34` 字节 —— **访存模式是一样的**，所以给 tiled kernel
  也补了转置版本（`scripts/transposed-tiled-shader.py` 生成，保证两者同步）。

**结果（aarch64，8 线程）**：

| 场景 | native layout | transposed layout |
|---|---|---|
| one-row Q8_0 matmul（仓库自带 benchmark） | 55-59 GB/s | **138-162 GB/s（2.5-2.7×）** |
| Nemotron-3 Nano 4B 单 token 生成 | 21.4 t/s | **28.7-29.7 t/s（1.35×）** |
| Nemotron-3 Nano 4B 11 token prefill | 113 ms | **66 ms（1.7×）** |
| Nemotron-3 Nano 4B 1211 token prefill | 3.44 s（352 t/s） | **2.66 s（455 t/s，1.29×）** |
| Nemotron-3 Nano 4B 端到端 | 17.8 tok/s | **24.8-25.3 tok/s（1.4×）** |
| Spark-X2.5-1.7B-Q8_0 端到端 | 4.5 tok/s | **11.2 tok/s（2.5×）** |

**逐位一致**：Nemotron-3 Nano 4B 的 1/2/3 token prefill 全部
`relative_l2=0`、`scaled_max_abs=0`；Spark-X2.5 的输出文本逐字相同。
layout 只是把字节换个位置，kernel 的归约顺序不变。

**代价**：每个 Q8_0 权重在上传时转置一次（240 MB 约 26 ms，9 GB/s），
设备显存与 native 相同（只多了最后一个 tile 的 padding）。转置后的 buffer
同时服务 one-row 和 tiled 两条路径，**不需要两份**。

**默认关闭**：地址写错会越界读 device buffer。开启前要在所有架构上跑一遍
硬件测试。

**2026-12-08 x86/AVX2 + NVIDIA 验收**（i7-13700K + RTX 3060 Ti，Vulkan 610.88）：

- `q8_0_transposed_layout_matches_on_edge_shapes`：`(32,1)`、`(32,63)`、
  `(32,64)`、`(32,65)`、`(64,127)`、`(32*5,130)`、`(2304,129)` 全部 0 mismatch。
- `q8_0_transposed_layout_matches_and_faster`（release-fast）：
  native `356.588 ms`（`0.7 GB/s`）、transposed `25.354 ms`（`9.5 GB/s`），
  `14.06x`，0 mismatch。绝对带宽和 aarch64 的 55–163 GB/s 不同，但方向一致；
  这是 3060 Ti 上这条一行为主的 kernel 的实测，不当作跨设备常数。
- 端到端 Qwen3-0.6B Q8_0（`--compute vulkan --kv-cache f16 --threads 8
  --max-tokens 16 --temp 0`）：flag off/on 都输出
  `The capital of France is **Paris**.`；Generation `56.3` vs `56.5 t/s`，
  end-to-end `35.7` vs `37.2 tok/s`，差异在噪声内。
- 这次覆盖的是 **x86 AVX2 主机 + NVIDIA 独显**；纯标量主机仍未验收。

**待办**：

1. 转置 layout 还没有覆盖 `q8_matmul_cooperative_dp4a`（窄投影的单行路径会
   退回 transposed 的 one-row kernel，实测没有变慢，但少了一个并行度来源）。
2. `RUST_GPU_DISPATCH_TRACE` 的日志里还没有区分 native / transposed 的
   一行 matmul，只能靠 shader 名看。
3. ~~在 AVX2 与标量主机上还没有硬件验收~~：x86/AVX2 + NVIDIA 已完成（见上），
   纯标量主机仍未验收。
4. **开启 flag 后跑全量 `cargo test --lib`，偶尔会多出 1 个失败，而且每次
   多出来的那个都不一样**（8 次全量跑里出现过 vocoder / dit / speaker 各一次）。
   单独跑这三个测试 20 次全过；失败的数值也只差一行（某个 time step 拿到了
   上一个 time step 的结果）。这三个测试都不走转置路径 —— vocoder / speaker
   的 conv 走的是 CPU 的 `forward_batched`，dit 的 GPU session 用的是
   `bind_weight_buffers_mode`（native layout），所以**更像是全量并行跑测试
   时的既有 flake**，而不是转置 layout 引入的。定位方法：并行的 GPU 测试会
   共用一个 Vulkan context，怀疑有别的测试把 host 内存写坏了。下次要查就
   从这里入手（`cargo test --lib -- --test-threads=1` 作为对照）。

**关联**：`src/vulkan/q8_layout.rs`、`src/vulkan/ops.rs`、
`shaders/glsl/q8_matmul_transposed.comp`、
`shaders/glsl/q8_matmul_tiled_dp4a*_transposed.comp`、
`scripts/transposed-tiled-shader.py`、TODO-061（Nemotron 设备路径）。

---

### TODO-063: JEV / 多问题永远拿不到「完整设备路径」（所有架构）

**状态**：⚠️ 已知缺口，未排期。

**现象**：`--compute vulkan` 起 server 时，server 自己会打印

```
compute requested=Vulkan backend=partial mode=jev
note=no complete device path for this mode; only the offloadable parts run on the device
```

（`src/app/server/mod.rs`、`src/app/cli/types.rs`）。JEV 走的
`run_forward_logits_*` 家族**没有**「把整个模型挂到设备」的入口：
Nemotron 的 `attach_gpu` 只有 `src/models/nemotron_h/trunk/runtime.rs`
（文本生成）一个调用点，JEV 的 scoring 路径不走它；其它架构连
`attach_gpu` 都没有，只有按投影的 `ComputePolicy` 卸载，所以 JEV 在它们
身上最多是「部分卸载」，不是完整设备路径。

**实测**（Nemotron-3 Nano 30B-A3B，Q4_K_M，aarch64，8 线程）：CLI `--jev`
两个问题（同一 context）12.3 s；HTTP `/v1/jev/score` 两个问题 42.6 s
（含冷启动）。两者都是纯 CPU 结果 —— 与 CPU 运行逐位相同，因为根本没有
上设备。

**为什么不是 30B 独有的问题**：覆盖矩阵的「JEV × GPU」这一格在所有架构上
都是空的。30B 只是把它显式暴露出来（它的文本路径有完整设备路径，JEV
没有），因此不能靠补 Nemotron 解决。

**方向**（未定）：

1. JEV 的 scoring 本质是「同一 context + N 个 option 的 logits」，设备
   session 已经有 `prefill`，缺的是把 JEV 的 `forward_logits` 接到 session
   上（每个 option 一次短 prefill，或把 option 拼成多行一次算）。
2. 先要定 KV 复用语义：`docs/usage/jev.md` 里 multi-question 目前是
   「每个 question 重新 prefill」，接设备后要不要保留这个语义、还是共享
   KV，会改变数值与耗时。
3. 验收：JEV 的判定概率在设备路径上按误差界验收（不能要求逐位，理由同
   `NEMOTRON3_NANO_30B_MOE.md` §B7.2），并加一条「top-1 option 与 CPU
   相同」的功能门限。

**关联**：`src/app/jev/`、`src/models/*/trunk/forward.rs` 的
`run_forward_logits_*`、`src/models/nemotron_h/trunk/runtime.rs`、
`docs/usage/jev.md`、TODO-053（30B 适配）。

### TODO-066: 严格 Vulkan 抓不到「投影静默回落 CPU」

**状态**：⚠️ 已知缺口，未排期。

**现象**：`--compute vulkan` 的语义是「请求真的在设备上」。共享投影器在
若干情况下会**静默**回落 CPU，并且不把设备标记为故障：

- `try_matmul` 在输出元素数小于 `RUST_GPU_MIN_OUTPUTS`（默认 16K）时
  返回 `false`，让投影留在 CPU 池上 —— 这是为避免 fence 延迟拖慢小投影
  的**有意设计**；
- `RUST_GPU_MAX_ROWS` 限流、形状检查、CPU scope 也走同一出口。

这些出口**不调用** `mark_gpu_broken`，所以请求结束时的严格档检查
（`ComputePolicy::context()`，只看「设备是否因队列故障被禁用」）**抓不到
它们**。结果是：一次 `--compute vulkan` 请求可能全部在 CPU 上跑完，
仍然返回 200 和完整响应。

**已经覆盖的场景**：「设备根本不存在」由 `configure_cli()` 的前置检查
挡住 —— 严格档在加载权重之前就报 `requires a usable Vulkan device`；
未编译 `--features vulkan` 时报 `--features vulkan`。Vela3 混合投影
（`codex/vela3-gpu`）实测这两种情形都成立。

**还没覆盖的场景**：设备存在但投影因形状或阈值回落 CPU。仓库现有惯例是
把这种回落当作正常行为（共享投影器对所有模型都这样），因此要不要把它
升级成严格档的错误，**是语义决策而非 bug**：改了就等于承诺「严格档的每
一次投影都在设备上」，而小投影留在 CPU 恰恰是当前的设计意图。

**2026-12-31 更正与进展**：上面那条「输出元素数小于 `RUST_GPU_MIN_OUTPUTS` 时回落」
**只对自动档成立**——共享投影器的形状门走 `ComputePolicy::shape_pays_for_dispatch`：
**只有 `Auto` 才看阈值，严格档不看**（`Self::Vulkan => true`）⇒ 严格档的回落只剩
「行数 < 4」「输入非有限」「`RUST_GPU_MAX_ROWS` 限流」「CPU scope」「设备缺失或已坏」
「这个架构没有设备路径」几类。⇒ **「严格档的每一次投影都在设备上」这个承诺本来就不
成立**：decode 一步只有 1 行，投影必然回落 ⇒ 不去立那个承诺。

**已定的语义**：严格档承诺的是**「设备可用」＋「这次请求有没有真的在设备上跑过」**，
后者必须**可见**。做法：请求作用域（`LegacyComputeScope`）记下打开时的设备提交数，
结束时若**一次设备提交都没有**，打印一行标记
（`[GPU] strict Vulkan: this request did no device work (device submissions = 0); …`）；
共享投影器的门拒次数也计数（`gate_rejected_count`），标记里带上它。判定逻辑是纯
函数 `strict_vulkan_device_work_marker`，有单测。

**还差**：① 标记现在是 **stderr**（CLI 可见，HTTP 在服务端日志），**还没进 HTTP 响应体**；
② 回落原因只有一个总数，**没有分类**（行数不足 / 非有限输入 / 限流 / 没有设备路径）；
③ 端到端验收（一次真的全部落回 CPU 的严格档请求）**需要有权重的机器**。

**方向**（未定）：

1. 先定语义：严格档到底承诺「设备可用」还是「每一次投影都在设备上」。
2. 若取后者，需要一个能区分「回落原因」的接口（形状不支持 / 阈值太小 /
   设备故障），并让严格档在出现「非设备故障」的回落时报错或计数上报。
3. 验收：一次全部落回 CPU 的严格档请求，要么被拒，要么在响应里带一个
   可观测的「设备投影数 = 0」标记。

**关联**：`src/ops/kernel/vulkan.rs`（`try_matmul`、
`min_gpu_matmul_outputs`）、`src/compute/mod.rs`（`context`）、
`src/models/vela3/mod.rs`（严格档事后检查）。

---

### TODO-069: MTP / DSpark / n-gram 投机解码 —— qwen35 的 MTP、DSpark 与 n-gram 已实现，EAGLE3 未做

**状态**：⚠️ 调研完成（2026-11-11）。**`qwen35` 稠密档的 MTP 起草头与验证/接受
回路已实现**（见 TODO-072 与 PR #241：草稿逐 token 与 pinned llama.cpp 一致，
接受率 0.58 vs 0.53，投机解码与 greedy 逐 token 相同）；**DSpark / DFlash
sidecar 的起草侧与验证侧也已端到端实现**（`src/models/dflash/`，目标为
`qwen35` 系：per-layer 输入 hidden 捕获 → DFlash 编码器注入 → 噪声块去噪 →
Markov/conf 头 → 批量验证 + KV/状态回滚；**入口 CLI `--dspark-model` 与 HTTP
`--serve --dspark-model` 都已接线**（`RuntimeOptions::with_dspark_model`，
哨兵 `cli_and_http_agree_on_dspark_speculative_decode` 断言 CLI/HTTP 逐字节
一致且与 greedy 输出相同）），与 llama.cpp `b96806d` 的 `draft-dspark` 对同一
prompt 逐 token 一致，复现记录见
[tools/oracle/dspark/README.md](../../tools/oracle/dspark/README.md)；**n-gram
self-speculative（上游 `ngram-simple`）也已实现**（`src/core/ngram.rs` 移植
+ `HybridSession::{ngram_speculative_step, ngram_generate}` 复用同一验证/回滚
机制，无需第二份权重；CLI `--ngram-draft N` / `--ngram-lookup N` 与 HTTP
`--serve --ngram-draft` 经 `RuntimeOptions::with_ngram_draft/with_ngram_lookup`
接线，哨兵 `cli_and_http_agree_on_ngram_speculative_decode` 断言 CLI/HTTP
一致且与 greedy 相同；oracle 侧 `--spec-type ngram-simple` 的输出与其 plain
greedy byte 级一致——同一契约两侧成立，fresh 跨引擎对拍被 chat 模板差异
挡住，与 DSpark 轮同因）；EAGLE3 仍未实现（standalone draft 决定不做，见下）。

**背景**：[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md) 是 2026-09-23 的设计稿。
按上游 llama.cpp 的 pin `b96806d` 重新核对了一遍契约，并盘点了真实模型里
到底哪些带这些头（unsloth 名下 354 个 `-GGUF` 仓库，逐个读 GGUF 头部）。

**上游契约**（`common/speculative.cpp::common_speculative_types_from_gguf` 自动识别）：

| 类型 | 识别条件 | draft 是什么 |
|---|---|---|
| `draft-mtp` | arch 不是 `dflash`，且有 `blk.{block_count-1}.nextn.eh_proj.weight` | 主模型里多出来的 MTP block |
| `draft-dflash` | arch 是 `dflash`，且没有 `markov_w1.weight` | 独立的 DFlash 小模型 |
| `draft-dspark` | arch 是 `dflash`，且有 `markov_w1.weight` | DFlash + Markov 头（+ 可选 Confidence 头） |
| `draft-eagle3` | 独立的小 EAGLE3 模型 | |

- **MTP 计算**（`src/models/deepseek4.cpp::graph_mtp`）：
  `concat(RMSNorm(embed(next_token), nextn.enorm), RMSNorm(h_last, nextn.hnorm))`
  → `eh_proj` → 一层普通 block → `shared_head_head(shared_head_norm(out))`。
  张量：`blk.%d.nextn.{eh_proj,embed_tokens,enorm,hnorm,shared_head_head,shared_head_norm}`；
  metadata：`<arch>.nextn_predict_layers`。
- **DSpark 计算**（`src/models/dflash.cpp`）：DFlash 小模型读主模型若干层的
  hidden state（`target_layers`），内部 conv + selector；**Markov 头**按「上一个
  已提交的 token」给每个位置的 draft logits 加偏置
  （`logits[i] = base[i] + markov_w2 @ markov_w1[prev(i)]`，链式），
  **Confidence 头**预测每个位置的接受概率
  （`sigmoid(conf_proj · [embd[i]; markov_w1[prev(i)]] + b)`）。
- **sidecar 约定**：上游下载器认 draft repo 里的 `MTP/`、`dflash/`、`dspark/`、
  `eagle3/` 子目录（`dspark` 优先于 `dflash`）。

**真实模型**（unsloth 的发布就是按这个约定）：

| 模型 | sidecar | arch / 备注 |
|---|---|---|
| Gemma-4 全系（E2B/E4B/12B/26B-A4B/31B，含 qat 变体） | `MTP/` 0.06–0.95 GB | `gemma4-assistant`，`nextn_predict_layers = 4`，形状不同（`nextn.pre_projection` / `post_projection`） |
| Qwen3.8-27B | `MTP/` 1.37 GB (Q4_0) | `qwen35`，`nextn_predict_layers = 1` |
| Qwen3.8-Flash-Next | `MTP/` 2.79–7.77 GB | `qwen4exp`，带 mHC 头（`nextn.hc_head_{up,down,norm}`） |
| DeepSeek-V4-Flash-0731 / V4.1-Flash-1017 | `dspark/` 8.5–11.3 GB | `dflash`，3 个 DSV4 block，128 专家 top-3，`target_layers=[37,38,39]`，`block_size=5` |
| Mistral-Large-4-1T-A52B | `dspark/` 4.21 GB | `dflash` |
| MiniMax-M3.1-Flash | 根目录 `dspark-*.gguf` 2.09 GB | `dflash` |

**本仓库现状（2026-11-18，MTP 与 DSpark 均已落地）**：

- **MTP（PR #241 / #250）**：`qwen35` 稠密档与 Vulkan 设备路径都已实现，见
  TODO-072。Qwen3.8-27B 主 GGUF 自带的 `blk.64.nextn.*` 头由
  `src/models/qwen35/trunk/mtp.rs` 使用，不再静默忽略。
- **DSpark（PR #252）**：`src/models/dflash/` 起草 + `qwen35` trunk 层循环顶部
  的 hidden 捕获 + `HybridSession` 的验证/回滚。CLI `--dspark-model` 与 HTTP
  `--serve --dspark-model` 都走 `RuntimeOptions::with_dspark_model`：
  `build_text_runtime` 对非 `qwen35` target 显式报错（flag 不静默丢弃），
  temp>0 / 带图请求在请求时显式报错。
- **n-gram（本次）**：`src/core/ngram.rs` 是上游
  `common_ngram_simple_draft` 的逐行移植（含其全部边界：位置 0 是 not-found
  哨兵、倒序搜索跳过当前出现、`copy_max < size_n` 不起草、
  `cur_len <= n+m+1` 不起草），单测钉住每条边界；session 侧
  `ngram_speculative_step` / `ngram_generate` 与 dspark step 共享同一
  greedy 验证与 KV/recurrent 回滚。入口门控与 dspark 同构：非 `qwen35`
  显式报错、Vulkan 显式报错、与 `--mtp-draft`/`--dspark-model` 叠加显式
  报错、`ngram_draft < ngram_lookup` 显式报错（上游在该区间永不起草）；
  Qwen3.5-2B 实测 `--ngram-draft 8 --ngram-lookup 4`：48 token 47 轮
  （1/8 草稿接受——接受率本质上是工作负载相关的，重复文本才起草）。
- **standalone draft（draft-simple）决定不做**：所有可跑 target 已有更强的
  draft 轴（27B 有 MTP、2B 有 DSpark、qwen35 全系有 n-gram）；standalone 是
  谱系最弱形态（无 target 内部状态 + draft 自身 autoregressive），且缺跨 arch
  的 KV 回滚基建。
- **设备路径的 DSpark 已实现**（2026-12-09，TODO-072 之后的设备侧活已做完）：
  Vulkan forward 有了 per-layer 捕获（`capture_after` + 捕获缓冲），sidecar 的
  编码器在设备上读到与 CPU 路径同一批数值；验证批的逐行 logits 与循环层投影捕获
  改成按需分配——原先只在模型自带草稿头时分配，无草稿头的目标（DSpark 的 target
  就是）会把投影写进 size=0 的区域，越界写把残差流打成 NaN。实测见
  [tools/oracle/dspark/README.md](../../tools/oracle/dspark/README.md) 与
  [usage/qwen35.md](../usage/qwen35.md)。**未做**：n-gram 轮仍是 CPU-only。

**关联**：[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md)、
[tools/oracle/dspark/README.md](../../tools/oracle/dspark/README.md)、
`src/models/dflash/`、`src/models/qwen35/trunk/session.rs`、
`src/app/text/runtime.rs`、TODO-072。

### TODO-072: MTP 投机解码 —— 剩 per-row GEMV 访存效率、算子融合、其它权重档的 tiled kernel

起草头已与 pinned llama.cpp **逐轮同草稿**，CPU 与设备路径上的投机解码都比 greedy
快（CPU 1.3×、设备 1.55×，2 个草稿）。**完整的图、逐位对拍、三条配对坑、CPU/设备
实测与复现配方**都在
[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md) 的「The MTP path as implemented」。

**剩下三块都是大活**，按性价比排在后面：

1. **per-row GEMV 的访存效率**：设备单行只跑到 44 GB/s（Q4_0）/ 74 GB/s（Q8_0），
   而 CPU 是 91 / 106 GB/s，设备自己的大词表投影能跑 104 GB/s —— 模型的 matmul
   只跑到了设备自身能力的三四成。现在的 per-row kernel 是「一个 lane 负责一个输出
   列」，于是 64 个 lane 各读不同的权重行，访存不合并；tiled kernel 用共享内存
   staging 解决了它，但只在多行时启用。要让单行也快，得换个读法，同时**保住每列
   的累加顺序**（否则破坏与 CPU 的逐位一致）。
2. **算子融合**：把 norm 融进 matmul 的 prologue、把残差 add 融进下一个 norm。
   前向里每层十来个 dispatch，64 层就是六百多个；但融合要么改归约顺序（norm 的
   Kahan 修正树形归约是这个仓库与 CPU 逐位一致的基础），要么只融不改数值的那部分
   （add+norm），收益减半。风险与收益不对称，放最后。
3. **其它权重档位的 tiled kernel**（Q4_1 / Q5_0 / Q5_1 / Q4_K / Q5_K / Q6_K）：
   纯覆盖面，加速不了手上的 checkpoint。那些档位的多行前向仍然要付 N 倍权重流量，
   投机解码在设备上没有收益。

**另一条没做完的**：CPU 上前向是访存瓶颈，投机解码的收益只有 1.4×；要多草稿才有
倍数收益的话，得先让每个草稿的词表投影不再单独读一遍 1.3 GB（草稿之间是串行的，
没法合并成一批）。

**关联**：`src/models/qwen35/trunk/mtp.rs`、`src/models/qwen35/trunk/session.rs`、
`src/models/qwen35/trunk/forward.rs`、`src/models/qwen35/trunk/weights.rs`、
`src/models/qwen35/trunk/scratch.rs`、`src/ops/kernel/q8_0/neon.rs`、
`src/vulkan/qwen35.rs`、`src/compute/state.rs`、
`docs/develop/SUPPORTED_MODELS.md`、`docs/develop/SPECULATIVE_DECODING.md`。

---

### TODO-073: ERNIE-Image 的设备路径 —— 剩 K-quant 的 DiT 设备 kernel

K-quant 的 DiT 在设备上没有优势（Q4_K_M 档 256×256 / 8 步：CPU 251.8 s vs 设备
559.5 s，慢 2.2 倍）⇒ 要么给 K-quant 写设备 kernel（Q4_K/Q5_K/Q6_K DP4A 的结论
见 `docs/develop/GGML_PARITY_BOUNDARY.md`），要么这类模型就该留在 CPU。

**为什么 K-quant 上不了设备**：它只有一个标量 kernel —— **块缩放 int32 累加塞不进
int8 dot product**（Q8_0 的量化把乘积压在 int8 内）；要吃 DP4A 得写一个
「块缩放 + int32 提升」的 int8 dot kernel。

Q8_0 档已解决（快 2.8 倍，PSNR 69.78 dB）。「权重量化格式 + 投影形状决定设备投影
能不能赢」这个结论、以及两个坑（共享内核自带设备 dispatch 模型层拦不住；小规格测
不出真实表现）见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §3.11。

**关联**：`src/models/diffusion/ernie_image/{gpu.rs,dit.rs,mod.rs}`、
`src/models/diffusion/ernie_image/text.rs`（文本编码器留在 CPU）、
`src/ops/kernel/q4_k.rs`、`src/ops/kernel/q8_0/parallel.rs`。

---

### TODO-075: Qwen-Image-2.1 的基础版设备路径 —— 现在能跑了，但与 CPU 的差异和那个偶发的首轮差异都还没定位

**状态**：⚠️ 部分完成（2026-11-16）。设备路径能跑、能出图、能复现；与 CPU 的数值差异
和那个偶发的首轮差异待定位。

**发布权重是混合格式**：Q8_0 的 DiT GGUF 一共 265 个张量 = 192 个 Q8_0 + 73 个 BF16。

- **Q8_0**：每个 block 的 `attn.to_q/to_k/to_v/to_out.0`、`img_mlp.gate_up`、
  `img_mlp.out`。
- **BF16**：`img_in`、`modulation.1`、`norm_out.linear`、`proj_out`、
  `time_text_embed.timestep_embedder.linear_1/2`、`txt_in.in_layer`、
  `txt_in.out_layer`。
- **全部 65 个一维 norm 向量也是 BF16**：每个 block 的 `attn.norm_q.weight` 与
  `attn.norm_k.weight`，加上 `txt_in.text_norm.weight`。

⇒ 加载器原来把「二维矩阵」和「一维向量」分成两条路，**两条都硬编码了格式** ✓✓：
一维向量按 F32 读（长度对不上 ⇒ `Invalid ... weight length` ✓✓），
`norm_out.linear` 按 F32 读（切片越界 panic ✓✓）。

⇒ 现在**格式由张量自己声明**（`tensor_info().ggml_type` ✓✓），调用点不再假设格式 ✓✓。

**分派器自己写错过一次** ✓✓：把 14 个 `q8_linear` 调用点换成按 dtype 分派的 `linear()`
时，分派器的默认分支写成了 `self.linear(...)` ⇒ **无限自递归** ✓✓。release 构建把尾递归
优化成了循环 ⇒ **模型永远出不来**（单核 100% 死转，30 分钟无输出 ✓✓）。
`rustc` 的 `unconditional_recursion` lint 报了，但淹没在 148 条 warning 里 ✓✓。

**实测**（CFG 4 / seed 42 / 16 线程 ✓✓）：

| 规格 | 路径 | 时间 | 复现性 |
|---|---|---|---|
| 128×128 / 2 步 | CPU | 22 s | 4/4 逐位相同 ✓✓ |
| 128×128 / 2 步 | 设备（`--gpu`） | 15 s | 4/4 逐位相同 ✓✓ |
| 256×256 / 4 步 | CPU | 106.8 s | 2/2 逐位相同 ✓✓ |
| 256×256 / 4 步 | 设备（`--gpu`） | 58.3 s | 合并 main 前 **4 次里 3 个结果不同** ✗✗；合并后 4/4 逐位相同 ✓✓ |

⇒ 设备路径**快 1.83 倍**（256×256 / 4 步 ✓✓）✓✓。

**CPU 与设备的 PNG 差异**（PSNR ✓✓）：

| 规格 | CPU vs 设备 | 设备自己 vs 设备自己 |
|---|---|---|
| 128×128 / 2 步 | 36.30 dB（max_abs 57 ✓✓） | 逐位相同 ✓✓ |
| 256×256 / 4 步 | 42.96 dB（max_abs 70 ✓✓） | 逐位相同 ✓✓（合并 main 后 ✓✓） |

⇒ 合并 main 前，设备自己跟自己之间的差异（44.42 dB ✓✓）和它跟 CPU 的差异
（41.51 / 42.58 dB ✓✓）是同一个量级 ⇒ 那时的抖动**不是**「设备算得不准」，而是**结果
不确定** ✓✓；合并 main 后这个抖动没有了 ✓✓。

**仍未定位的两件事**：

1. ~~**设备路径在 256×256 下不可复现**~~ ✅ **已解决**（2026-11-17）✓✓。

   原来的现象：4 次跑出 3 个不同的 PNG ✓✓，而 128×128 / 2 步是 4/4 逐位相同 ✓✓、
   CPU 在 256×256 下也是 2/2 逐位相同 ✓✓ ⇒ 与规模相关，且只在设备上出现 ✓✓。

   **根因是 main 的 Q8_0 内核改动，不是这个模型** ✓✓。合并 main（含 **#244「在批内共享
   Q8_0 权重读」** ✓✓ 与 **#247「Q8_0 内核用 sdot」** ✓✓）之后，同样的
   256×256 / 4 步跑 4 次**全部逐位相同** ✓✓，CPU 的结果也没有变 ✓✓（md5 `5cf7aae0`
   ✓✓）⇒ 之前那 3/4 不同确实是随机的 ✓✓。

   ⇒ 教训：**设备路径的可复现性要在最新的 main 上测** ✓✓ —— Q8_0 内核换实现之后，
   旧分支上的设备结果就不可比了 ✓✓。

   **当时记下的两条线索**（都留档 ✓✓）：Qwen-Image 用到而 ERNIE 不用的是 **BF16 投影**
   （`GpuMatmulMode::RoundedBf16` ✓✓）与 **VAE 的设备卷积矩阵** ✓✓；共享的 `ops::nn`
   路径里有一道 `verify` 防护 ✓✓，注释写明**这个设备曾经返回过前一次调用的数字** ✓✓
   （陈旧缓冲 / 未同步的上传 ✓✓），而 Qwen-Image 的 `gpu.run` 没有这道防护 ✗✗。
   ⇒ 上面的根因就落在这两条里（**具体是哪一条没有单独验证** ✓✓）。

2. **偶发的首轮差异** ⚠️ ⚠️：换了二进制之后的**头一两轮**跑出来的 PNG 与之后的不一样
   （`261e954d` vs `d3b846d3` ✓✓），之后就 4/4 逐位相同 ✓✓；加满 CPU 负载也复现不出来 ✓✓。
   单线程、2 / 4 / 16 线程的结果都与「稳定值」一致 ⇒ **与线程数无关** ✓✓。
   **用固定的 `--qwen-context-file` 绕过文本编码器后两次逐位相同** ✓✓ ⇒ 差异来自
   **Qwen3-VL 的文本编码器** ✓✓，不是 DiT、不是 VAE、不是采样 ✓✓。

   ⇒ Qwen3-VL 的文本编码器在多线程下偶发不可复现 ⇒ 这是**共享代码**的问题
   （`src/models/qwen3/trunk/` ✓✓），**不是本 PR 引入的**
   （`git diff origin/main -- src/models/qwen3/trunk/` 为空 ✓✓）。

3. **设备与 CPU 的数值契约不同** ⚠️：设备路径的 Q8_0 投影把激活量化到 int8 ✓✓，
   BF16 投影用 `RoundedBf16` 模式在设备上做 f32 累加 ✓✓，而 CPU 的 BF16 路径是 f64
   累加 ✓✓ ⇒ **数值契约不同** ✓✓。哪一条占主导没有量 ✓✓。

**方向**（未定）：

1. 给 Qwen3-VL 的文本编码器补一条「同 seed 连跑逐位相同」的门禁 ✓✓，再定位那个偶发差异
   （先怀疑线程池的归约顺序与 KV cache 的写入顺序 ✓✓）。
2. 设备路径的数值对齐按仓库既有做法：设备对齐用 `RMI_SCALAR=1` ✓✓，或者把 CPU 的
   BF16 累加也降到 f32 ✓✓。

**验收**：Qwen-Image-2.1 基础版在 256×256 / 4 步下，CPU 连跑 3 次逐位相同 ✓✓、
**设备连跑 3 次逐位相同** ✓✓，且 PSNR 与同规格的 Turbo 水平相当 ✓✓。

**关联**：`src/models/diffusion/qwen_image_2_1/dit.rs`（`linear()` / `vector()` 的 dtype
分派 ✓✓）、`src/models/diffusion/qwen_image_2_1/mod.rs`（`PrefixedSource` ✓✓、类型集合
校验 ✓✓）、`src/models/qwen3/trunk/`（文本编码器的复现性，待定位 ✓✓）、
[TODO-073](#todo-073-ernie-image-的设备路径--剩-k-quant-的-dit-设备-kernel)（同一套「按权重量化
格式选后端」的结论 ✓✓）。

### TODO-076: Z-Image 的 F16 DiT 档在设备路径上第二步全 NaN —— 剩设备端缺「带预缩放的中间量」入口

NaN 已修（2026-11-18）：主栈的 W2 投影落回 CPU 行路径（CPU 路径自带那份 1/128），
其余四个投影照常上设备 ⇒ F16 档 128×128 / 2 步 CPU 22.0 s → 设备 **7.4 s（快
3.0×）**，与 CPU 的 PNG 差 58.33 dB，不再有 NaN。根因、定位过程与顺带修掉的
F32 档加载缺口见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §3.12。

**还差什么**：

1. **共享算子**：设备的浮点 matmul 要能接住「带预缩放的中间量」⇒ 具体缺口是
   **设备端没有缩放激活的入口**（`record_ffn` 记 W2 时只能原样上传），补上以后
   FFN 的下投影也能留在设备上。
2. **设备端还差 F32 的绑定**（`bind_block_weights` 的 `_ => continue`）：F32 档的
   主栈是 Q8_0 所以照常上设备，但 refiner 的 F32 矩阵留在 CPU；设备其实有
   BF16/F32 的转置浮点 matmul，要用它需要主机侧把 F32 权重转置后再传（共享算子的
   布局约定）。
3. **设备 attention 与 CPU 差 ~1%**：这是**与 F16 无关**的差异 —— Q8_0 档的设备
   路径同样有它（PSNR 49.7 dB ≈ 1% 相对误差），根因在共享的 attention kernel，
   2026-11-18 那轮没有动它。

**关联**：`src/models/diffusion/z_image/dit.rs`（`bind_block_weights`、
`f16_projections_enabled`）、`src/models/diffusion/z_image/dit_gpu.rs`
（`record_ffn`、缺预缩放的地方）。

---

### TODO-077: Z-Image 的设备路径不可复现 —— 同一 seed 的两次设备运行会出不同的图

**状态**：🔴 **未定位**（2026-11-18 新发现）。已定位到「设备的 attention 链」这一层，
再往里（哪一段、还是屏障不够）还没定。

**现象**（Q8_0 档 ✓✓，`models/z-image-gguf-mine/z-image-turbo-q8_0.gguf` ✓✓，
128×128 / 2 步 / seed 42 ✓✓，`--gpu` ✓✓）：

| 连跑次数 | 不同的 PNG | 说明 |
|---|---|---|
| 8 次 | **5 个** | 多数输出占 4/8 ✓✓ |
| 6 次（1 步） | **2 个** | ⇒ 不是跨步的状态 ✓✓ |
| 8 次（`RUST_GPU_ATTENTION=0`） | **1 个** | ⇒ **分叉在设备的 attention** ✓✓ |
| 8 次（`RUST_GPU_F16=0`） | **5 个** | ⇒ 与 refiner 走 CPU 行路径无关 ✓✓ |
| 6 次（`RUST_GPU_TILED=0`） | **4 个** | ⇒ 与 tiled matmul 无关 ✓✓ |
| 8 次（attention 链三段各自单独提交） | **4 个** | ⇒ **段与段之间的屏障不是问题** ✓✓ |
| 8 次（`SPLIT_FFN=1`） | **5 个** | ⇒ 不是 FFN 链的提交粒度 ✓✓ |
| 8 次（`FFN_BATCH_MAX=0`，FFN 不批量） | **5 个** | ⇒ 不是批量 FFN 链 ✓✓ |

⇒ **把 attention 链的三段（`kv_write` → `attention_scores_tiled` → `softmax` →
`attention_values`）改成各自单独提交并等待，不确定性不变** ✓✓；把 FFN 链拆开也不变 ✓✓
⇒ **竞态在单个 dispatch 内部** ✓✓ ⇒ 只剩 Z-Image 专有的那几个着色器 ✓✓：
`attention_scores_tiled.comp` ✓✓ 与 `qk_norm_rope_interleaved.comp` ✓✓
（ERNIE 走的是标准的 `attention_scores.comp` + 同一份 softmax/values ✓✓，而它是确定的 ✓✓）。

⇒ 差异幅度从**末位舍入**（PSNR 65.6 dB、max_abs 1 ✓✓）到**整张图都不同**
（PSNR 23.1 dB、max_abs 154 ✓✓）都有 ✓✓ ⇒ 不是固定的某个系数写错 ✓✓，
更像**读到了竞态下的数据** ✓✓。

**已排除** ✓✓：

1. **CPU 路径是确定的** ✓✓：F32 档 CPU 连跑 4 次逐位相同 ✓✓。
2. **文本编码器不在设备上** ✓✓：`RUST_GPU_TEXT` 默认关 ✓✓，编码在 CPU ✓✓。
3. **不是设备路径的通病** ✓✓：ERNIE-Image Q8_0 档的设备路径（256×256 / 2 步）
   连跑 4 次**逐位相同** ✓✓（它走的是标准的 `record_attention_rows` ✓✓，
   而 Z-Image 走自己的 `record_diy_attention_full` ✓✓）。
4. **VAE 不是源头** ✓✓：关掉设备 attention 之后 VAE 照旧在设备上 ✓✓，而那时是确定的 ✓✓。

⇒ **所以分叉在 Z-Image 特有的那条 attention 链上** ✓✓：
`kv_write` → `attention_scores_tiled` → `softmax` → `attention_values` ✓✓
（`record_diy_attention_full` ✓✓，全部录进**同一个** command buffer ✓✓，
中间只有 `compute_barrier` ✓✓）。

**算子级测试：三段都单独跑过，都确定** ✓✓（新增在 `src/vulkan/zimage_probe.rs` ✓✓，
`RUST_ZIMAGE_VK_PROBE=1` 才跑 ✓✓）：

| 单跑的一段 | 同一输入连跑 8 次 |
|---|---|
| `attention_scores_tiled`（含 kv_write ✓✓） | **8/8 逐位相同** ✓✓ |
| 融合的 Q/K norm + RoPE ✓✓ | **8/8 逐位相同** ✓✓ |
| 整条 attention 链（kv_write → scores → softmax → values）✓✓ | **8/8 逐位相同** ✓✓ |

⇒ **三个着色器单独跑都没有竞态** ✓✓ ⇒ 竞态在**它们之外** ✓✓。

**逐 block 探针查到了竞态的样子** ✓✓（临时加在 `z_image/dit.rs` 上，测完已删 ✓✓）：
每次运行打出每个 block 的 attention 输出指纹 ✓✓（求和 + 最大绝对值 + 前 4 个值 ✓✓），
两次运行对比 ⇒ **分叉从某一个 block 开始** ✓✓（实测分别落在 layer 4 / 5 / 8 / 15 / 31 ✓✓
⇒ 与时序有关 ✓✓，不是固定的那一层 ✓✓）。

⇒ **而且不是「算错」，是「读早了」** ✓✓：出问题的那个 block，它的 attention 输出
**前 4 个值和上一个 block 一模一样** ✓✓（例：某次运行的 layer 8 输出
`head=[3.9762678, -0.04423639, 1.6983759, -1.7022396]` ✓✓，
与另一次运行的 layer 7 **逐位相同** ✓✓），
而求和与前一个 block 不同 ✓✓ ⇒ **缓冲区是「新旧混在一起」的** ✓✓
⇒ **读回拷贝和设备的 values dispatch 撞上了** ✓✓
（有时整块都是旧的 ✓✓，有时只有一部分是旧的 ✓✓ ⇒ 拷贝发生在 dispatch 写到一半的时候 ✓✓）。

⇒ **这与「屏障」无关** ✓✓：三个着色器内部、段与段之间、链与链之间都各有屏障 ✓✓，
而单独跑都确定 ✓✓ ⇒ **要么某次提交里根本没有那个 dispatch** ✓✓，
要么**读回的拷贝没有排在那个 dispatch 之后** ✓✓。
（提交机制本身看起来是对的：`submit_commands` 会 `end_command_buffer` → `reset_fences` →
`queue_submit` → `wait_for_fences` ✓✓，命令缓冲与 fence 都在互斥锁下 ✓✓。）

**下一步** ✓✓：

1. **在提交层查**：给 `submit_commands` 加一条断言 —— 提交前检查命令缓冲里
   确实记录了该有的 dispatch ✓✓（`recorded_dispatches` 计数已经有 ✓✓，
   但它是全局的 ✓✓，要按提交分组才有用 ✓✓）；同时在 `record_diy_attention` 之后
   立刻读回 `attention_out` 的前几个值 ✓✓，与提交后的值比对 ✓✓ ——
   若提交后立刻读是对的、而几微秒后 `run_block_gpu` 再读却变了 ✓✓，
   那就是**读回路径**的问题 ✓✓（`read_f32_into` 的 staging 拷贝 ✓✓），
   否则就是**提交丢 dispatch** ✓✓。
2. 若提交确实带了那个 dispatch ✓✓，查 `read_f32_into` 的 staging 拷贝路径 ✓✓：
   它把 arena 拷到 staging 再由主机读 ✓✓，拷贝本身也在同一个队列上 ✓✓，
   理论上排在 compute 之后 ✓✓ —— 但**读到的「新旧混合」说明它没有** ✓✓。
3. 修好之前，**文档里不能再写「同一 seed 两次设备运行逐位相同」** ✓✓ ——
   那句话是**样本太少**得出的 ✓✓（同一份二进制连跑 3 次恰好相同 ✓✓），
   已更正 ✓✓（`docs/MODEL_LIST.md` ✓✓、`docs/develop/SUPPORTED_MODELS.md` ✓✓）。

**验收**：Z-Image 的设备路径在同一规格下连跑 8 次**逐位相同** ✓✓；
CPU 与设备的 PSNR 维持 ≥ 40 dB ✓✓。

**关联**：`src/models/diffusion/z_image/dit_gpu.rs`（`record_diy_attention` ✓✓）、
`src/vulkan/ops.rs`（`record_diy_attention_full` ✓✓、`record_diy_attention_scores` ✓✓、
`record_softmax_rows` ✓✓、`record_attention_values_rows` ✓✓、`compute_barrier` ✓✓、
`read_f32_into` ✓✓）、`src/vulkan.rs`（`submit_commands` ✓✓、`compute_barrier` ✓✓）、
`src/vulkan/zimage_probe.rs`（本轮新增的三个算子级探针 ✓✓：
`tiled_attention_scores_are_reproducible` ✓✓、
`fused_qk_norm_rope_is_reproducible` ✓✓、
`diy_attention_chain_is_reproducible` ✓✓）、
`shaders/glsl/attention_scores_tiled.comp` ✓✓、`shaders/glsl/softmax.comp` ✓✓、
`shaders/glsl/attention_values.comp` ✓✓、
[TODO-076](#todo-076-z-image-的-f16-dit-档在设备路径上第二步全-nan--剩设备端缺带预缩放的中间量入口)（同一套设备路径的其它缺口 ✓✓）。

### TODO-078: 图像编辑模型的 HTTP 入口未实现 —— LongCat-Image-Edit 与 Qwen-Image-2.1

**状态**：📌 未实现（本轮未接）。

**结论**：本轮把文生图的 HTTP 入口接上了（Z-Image、ERNIE-Image 共用
`POST /v1/images/generations`，与 CLI 逐位相同），但**图像编辑类**的两个模型
还没有入口 —— 这是**缺实现**，不是「不适用」。

| 模型 | 缺什么 | 为什么不能套用现成的路由 |
|---|---|---|
| LongCat-Image-Edit / Edit-Turbo | 参考图入口 | 请求要带一张待编辑的图加一段指令，`/v1/images/generations` 的「prompt → 一张图」形状装不下 |
| Qwen-Image-2.1 | 参考图 + 自有编排 | 除了参考图，它还驱动正负 CFG 两路、Euler 调度、Qwen3-VL 视觉塔与 DeepStack，编排不在 `DiffusionPipeline` 里 |

**已就位的基础**：

- 路由本身是通用的（`src/app/server/image_generation.rs`），请求体是
  `prompt` / `size` / `width` / `height` / `steps` / `seed` / `guidance` /
  `n` / `response_format`；要接编辑模型，需要加 `image`（base64 或路径）字段。
- 模型层已经有可复用的切分：`src/models/diffusion/longcat/`（Transformer 与
  图文条件）与 `src/models/diffusion/qwen_image_2_1/`（DiT / 组件契约）。
  缺的只是**把它们编排成一次生成**，再映射到请求 —— 这部分属于 models 层
  （模型管线），HTTP 层仍然只做输入映射。

**下一步**：

1. 定请求形状：编辑类模型用 `/v1/images/edits`（multipart 还是 JSON+base64），
   还是复用 `/v1/images/generations` 加 `image` 字段。按 OpenAI 的惯例是前者。
2. 把 LongCat 的完整编辑入口下沉成 models 层的管线（现在是 CLI 编排），
   再让 CLI 与 HTTP 共用 —— 现在的 CLI 编排住在 `src/app/diffusion.rs`，
   按分层红线它应该搬进 `src/models/diffusion/longcat/`。
3. Qwen-Image-2.1 同理：把 `src/app/diffusion.rs` 里的 `run_qwen_image_2_1`
   编排下沉成 models 层管线。

**验收**：两个模型各有一个 HTTP 请求，返回的 PNG 与同参数的 CLI 输出逐位相同；
请求缺参考图、参考图非方形、参考图尺寸不符这三种情况各自报 400。

**关联**：`src/app/server/image_generation.rs`、`src/app/server/diffusion.rs`、
`src/app/diffusion.rs`（`run_longcat_image_edit` / `run_qwen_image_2_1`）、
`src/models/diffusion/longcat/`、`src/models/diffusion/qwen_image_2_1/`、
[SUPPORTED_MODELS.md](SUPPORTED_MODELS.md)（两行的 HTTP 状态）。

### TODO-079: Idol 设备路径的投影 CPU 复核把校验成本全压在 CPU 上

**状态**：📌 **未修**（2026-11-27 实测发现）。设备路径的**可复现性**已经拿到，
但代价是**每个投影都在 CPU 上再算一遍**；在 CPU 弱的机器上（GPU 云实例、瘦主机、
ARM 板子）这条路径会让 GPU 提交完在等 CPU。

**问题**：Idol 的设备路径在每次成功的设备投影之后，跑一次
`projection_matches_cpu`（`src/models/idol/gpu.rs`），把采样到的输出列用
`crate::ops::dot_f32` 在 CPU 上重算并比对。采样上限是
`PROJECTION_CHECK_SAMPLES = 2048` 个 block，每个 block 8 列，外加 4 个整行。

**实测代价**（NVIDIA，aarch64；一步 / 32768 高斯 / seed 42 / avocado 样图；
29,551 次设备 matmul 由 `RMI_GPU_TRACE_MATMUL=1` 抓出）：

| | 数字 |
| --- | --- |
| 有复核（当前 head） | **218.5 s** |
| 无复核（`03b2fc00`） | **148.8 s**（2 次实测 2:30.17 / 2:27.46） |
| 差 | **+47%** |
| 差的落点 | conditioning **73.6 s → 138.4 s（1.88×）**；sampling / decode 基本没变 |
| 复核的算术量 | 设备 matmul 的 **6.44%** |
| 复核的调用次数 | **5.10 亿次 `dot_f32`**（每次投影 17,247 次） |

⇒ **开销不在算术，在调用次数**：`dot_f32` 被逐列调用（每次投影 16,896 次），
最贵的一档是 `rows=256, n_in=27, n_out=128`（4096 次）—— 对 **27 个元素**做
16,896 次调用。

**覆盖是反的**：

| | 投影次数占比 | 复核覆盖的输出比例 | 复核 / 投影算术量 |
| --- | --- | --- | --- |
| conditioning 卷积（`rows=256`） | **97%** | 50% / 26% / 14% / **100%** | 14%–**102%** |
| denoiser / decoder 大投影 | 3% | **0.03%–2%** | 0.1%–2.8% |

⇒ 复核在**便宜且不影响最终几何**的层上查得很细（`n_out ≤ 64` 时
`total_blocks = 256 × ceil(n_out/8) ≤ 2048`，采样数 = 全部 ⇒ 整个卷积在设备上
算两遍），在**决定最终高斯**的层上几乎不查。

**它一次都没判定过**：aarch64 + NVIDIA 主机上 14 次设备运行、AMD RADV 上 1,273 次提交，
`[GPU] Idol projection failed CPU verification` 出现 **0 次**。

**但可复现性确实变好了**（同一台机器、同一个二进制、同一个 seed 与图像）：

| head | 运行次数 | 不同的 PLY SHA256 |
| --- | --- | --- |
| `03b2fc00`（无复核） | 8 | **6 个** |
| `f2f86447`（有复核） | 14 | **1 个**（13/14 逐位相同） |

⇒ **收益不可能来自「比较」**（它一次都没判定过），只能来自「跑过一遍」的副作用：
额外的主机侧回读 / 同步，或单纯的时序延迟。**这一点必须先测清楚**，
否则「保留 2048 个 block」是没有依据的。

⇒ 更准确的说法：**它不是验证，是掩码。** 一个始终判定不出东西的检查不可能在
验证正确性；它能做的是把某个竞态**掩盖**掉 —— 竞态没被修，只是不再发作。
**掩码不是修复**：竞态还在原处，换台机器、换个驱动、换个负载就可能回来
（AMD RADV 上确实记录过发散）。所以「删掉复核」现在还不能做，而「保留 2048
个 block」也没有依据 —— 两头都不该是终点。

**为什么这条不能就这么算了**：设备路径的成本模型不该由**主机 CPU**决定。
GPU 云实例上 CPU 往往又少又弱，复核全落在 CPU 上 ⇒ GPU 提交完在等 CPU，
「上设备」的意义被抵掉一大半；反过来在 CPU 强的机器上，这 47% 又被算成
「设备的开销」，让人以为设备比 CPU 慢。同一份代码在两类机器上的差距，
比慢本身更糟。弱 CPU 主机上这条路径甚至会**比纯 CPU 路径更慢**。

**能走到「CPU 零参与」吗**：能，而且不需要 CPU 参考。复核真正能覆盖的设备
故障只有三类，三类都能用 **O(1) 的哨兵**覆盖，一次 CPU 算术都不用：

| 设备故障 | 现在的 CPU 复核 | O(1) 哨兵 |
| --- | --- | --- |
| 输出 NaN / Inf | 要算一遍才知道 | 有限性检查（本就有） |
| 回读拿到上一次的陈旧数据 | 能测出 | **输出哨兵**：投影前把单调递增的调用号写进输出缓冲区头部，回读后比对；不是本次的号就是陈旧 |
| GPU 读到了被覆写的输入 | 能测出 | **输入哨兵**：同一个号写进激活缓冲区；读到别的调用的号就是覆写 |
| 设备算出了**数值上**的错（着色器 bug） | 能测出 | 测不出 —— 但这属于 Oracle 的活，不属于生产路径 |

⇒ 也就是说：**CPU 复核实际能覆盖的故障类别，哨兵全都覆盖，而算术成本归零。**
终点不是「少查一点」，是**不查数值、只查缓冲区**。

**根因在共享层**（`src/vulkan/ops.rs`），代码自己写着：

```
// src/vulkan/ops.rs:1955
// The activation copy has to land before the command buffer starts
// recording. The barrier that begin_commands places is the one that
// orders host writes against the dispatches that read them, and a
// write that lands after it is only ordered by luck: the tiled
// kernel reads the activation region within microseconds of the copy.
let host_writes_early = self.ops.staging.is_none();
```

`write_f32`（`src/vulkan/ops.rs:4208`）直接在 mapped staging 上
`copy_nonoverlapping`，而 staging 是复用的 ⇒ 上一次提交可能还在读。
`BatchedLinearRuntime::matmul_rows` 没有可复现性测试也没有 CPU 复核，
与 PR #233 同一个根因（见 TODO-044 / TODO-077）。

**该做什么**（三件事，顺序不能换）：

1. **先测清楚收益的来源**。四个变体各跑 8 次设备路径，比 PLY SHA256：
   A 现状（2048 block + 回读）、B 只比 8 个元素 + 回读、C 只回读不比较、
   D 旧 head（无复核）。
   - B 或 C 也稳定 ⇒ 收益是**同步**不是比较 ⇒ 把采样数降到 O(1)，
     47% 立刻拿回而稳定性不变；
   - B 不稳定而 A 稳定 ⇒ 比较本身在抓东西 ⇒ 需要说明它抓到了什么
     （本机 14 次 + AMD 1,273 次都没看到）。
2. **把「哨兵」和「全量对拍」分开**。生产路径（CLI / HTTP）只保留 O(1) 的
   哨兵：有限性检查 + 输入/输出哨兵（见上表）；
   **全量 CPU 对拍属于 oracle / CI，不属于生产推理路径**。
   若走「比少量元素」这条过渡路线，数量取 8–16 个（与 attention 的
   `attention_matches_cpu_sampled` 同量级），覆盖也要反过来：
   真正决定高斯的大投影该查得比 conditioning 的卷积多。
3. **根因在共享设备归约，不在 Idol**。Idol 这条路是在本地打补丁；
   `src/vulkan/ops.rs::BatchedLinearRuntime::matmul_rows` 没有可复现性测试也没有
   CPU 复核（与 PR #233 同一个根因，见 TODO-044 / TODO-077）。共享层修好之前，
   「设备路径可复现」只是权宜。

**范围**：第 2 条的哨兵与第 3 条的屏障/复用修正**都落在 `src/vulkan/ops.rs`
这个共享算子上**，改它要追全部调用方，且与 PR #233 是同一处工程
⇒ **不属于 #195（模型适配）的范围**，应作为共享算子的工作单独立项；
#195 这边要做的是**别把全量 CPU 对拍留在生产路径上**，并在共享层修好后把它删掉。

**验收**：

- 设备路径在 CPU 弱的机器上（GPU 云实例 / 瘦主机）相对 CPU 路径仍有
  **≥ 2×** 的优势，且这个比值不再由主机 CPU 强弱主导；
- 复核成本降到设备路径墙钟的 **≤ 5%**（现在 47%），且**生产路径上的 CPU
  算术为零** —— 哨兵方案落地后，设备路径不因校验在 CPU 上算任何东西；
- 上面第 1 条的四个变体各跑 8 次**逐位相同**（B/C 与 A 同等稳定），
  或给出「比较本身在抓什么」的证据；
- 设备路径连跑 8 次逐位相同这条门槛**不因降采样而放宽**；
- 共享层的竞态修好之前，本条目**不得**被标成完成 —— 掩码不等于修复。

**关联**：`src/models/idol/gpu.rs`（`Projection::linear`、
`projection_matches_cpu`、`PROJECTION_CHECK_SAMPLES`）、
`src/models/idol/denoiser.rs`、`src/models/idol/background.rs`、
`src/models/idol/conditioning_vae.rs`、
`src/vulkan/ops.rs`（`BatchedLinearRuntime::matmul_rows`）、
[SUPPORTED_MODELS.md](SUPPORTED_MODELS.md)（Idol 行）。

### TODO-081: aarch64 的 Q2_K/Q3_K/Q6_K —— 剩 TODO-082 结案后仍留的测试缺口

Q2_K / Q3_K / Q6_K 已修复并验证（2026-12-07，x86_64 + NVIDIA Ada Lovelace 架构机器实测；aarch64 侧
由构造保证）：三个格式各定一份「规范顺序」，CPU 内核与 GPU shader 全部对齐，Q6_K 的
`push[14]` 可移植模式删除。三份规范顺序与「标量顺序」的浮点尾部见
[COMPLETED_NOTES.md](COMPLETED_NOTES.md) §1.4。

**2026-12-23 WorldSeek 优化补记**：aarch64 新增 Q3_K NEON 内核——默认走与 scalar 逐位一致的
`vec_dot_q3k_q8k_neon`；设置 `RMI_Q3K_NEON_DOTPROD=1` 且 CPU 支持 dotprod 时，才走 llama.cpp
ARM 同款的 16 元素 span 整数分组（`vec_dot_q3k_q8k_neon_dotprod`）。后者与 scalar 顺序只差
浮点尾部（≤1 ULP），因此 Q3_K 的 AVX2 / Vulkan shader 继续实现 scalar 顺序；启用该开关时
CPU 快路径与 GPU 按有损 cosine/max-abs 契约验收，默认路径仍逐位一致（GPU↔CPU parity 测试在
aarch64 对 Q3_K 以 scalar 顺序为参考）；Q2_K/Q4_K/Q5_K/Q6_K 的逐位 parity 不变。

**TODO-082 结案后仍留的测试缺口**（2026-12-05）：

- Lavapipe 上 Q5_K 只能验到容差（llvmpipe 不做融合乘加）；硬件设备上仍逐位。
- `iq_and_k_quant_gpu_matches_cpu_bitwise_on_real_weights` 仍跳过软件 ICD、依赖本地模型。
- 源码绑定只读 GLSL 的 F32 层；真实模型形状与只在硬件上出现的驱动行为仍有盲区。

---

### TODO-085: `hy.rs` 的 expert 格式门禁比共享层窄，注释还写着「镜像共享门禁」

**现状**（2026-12-04 review Unlimited-SVG 时查证）：共享的 MoE expert 选择门禁
（`src/vulkan/ops.rs` 的 `record_selected_weight_matmul_rows`）在本分支被**放宽**了：
白名单从 `Q8_0 | Q5_0 | Q5_1 | Q4_K | Q6_K | F32` 增加到再加 `F16 | BF16`，并且
weight-only 模式直接绕过整个白名单（`!weight_only && !matches!(...)`）。

`src/vulkan/hy.rs` 的 `check_expert_format` 门禁**没有跟着放宽**，它的注释写着：

> Whether a weight format has a device kernel that can read the expert the routing
> chose. **Mirrors the gate in `record_selected_weight_matmul_rows`.**

这句已经不成立了——共享层现在比 hy 自己的门禁宽。`src/vulkan/nemotron_h.rs` 里的
那道门禁同样更窄，只是没写这句注释。现有 MoE 模型的行为没变（它们自己更严，等于
多了一道闸），但共享层与模型层的门禁已经分叉，注释还在说它们是同一份。

**为什么现在不做**：这是注释与门禁收敛，不影响任何现有模型的行为；而 hy / nemotron_h
是否要跟随共享层放宽，是一个**需要设备实测**的问题（放宽了之后 F16/BF16 的 expert
在设备上的数值是否仍与 CPU 对齐，没有证据）。

**待做**：

1. ~~先把 `src/vulkan/hy.rs` 的那句注释改准~~ — **✅ 已做（2026-12-09）**：
   `src/vulkan/hy.rs` 的 `check_expert_format` 注释不再写「Mirrors the gate in
   `record_selected_weight_matmul_rows`」，改成明说**比共享门禁窄**（共享层还收
   `F16 | BF16` 且 weight-only 直接绕过白名单，本门禁止于 `F32`），并写明模型层门禁
   「是额外的一道闸，不是洞」。
2. **决定 hy / nemotron_h 是否跟随共享门禁放宽。若跟随，需要先在真机上验证 F16/BF16
   expert 的 GPU 与 CPU 一致（相对 RMSE + cosine），再改门禁。** —— **仍未做**，
   需要设备实测（本机无真 GPU）。
3. ~~如果不跟随，在共享层写明「模型层可以有更窄的门禁」~~ — **✅ 已做（2026-12-09）**：
   `src/vulkan/ops.rs` 的 `record_selected_weight_matmul_rows` 现在带一段 doc comment，
   写明它是**共享**门禁（设备 kernel 能读的最宽集合）、模型可以再叠一层**更窄**的
   门禁（指向 `hy.rs` / `nemotron_h.rs`），并明说「模型层门禁不是本层的镜像」。

**2026-12-09 清理**：三条里 ① ③ 已落地（本 PR），**只剩 ② 开着** —— 它需要真机上的
F16/BF16 expert 数值对照，本机（仅 lavapipe）做不了 ⇒ 本条**保持开放**，但可做的
部分已经做完。

### TODO-089: BitNet I2_S 的 GPU 路径（W1.58A8 契约） — ❌ 未做

**现状**（2026-12-06 盘点 weight-only / prepared 覆盖时确认）：I2_S 是量化格式
（GGML type 36，`file_type=40`，Microsoft BitNet fork 扩展，不是上游 ggml），
128 元素/块、32 字节/块，2-bit 三值 `00→-1 / 01→0 / 10→+1 / 11→0`，**块内没有
scale**；权重尺度被转换器吸收进前置的 `*_norm_in` RMSNorm gain。

它没有 GPU 路径，但原因不是「没加 decode 分支」：

- BitNet 的 BitLinear 是 **W1.58A8**：先 RMSNorm，再按 token 做 `absmax`
  量化到 int8 `[-127,127]`，与三值权重做整数点积，最后乘 `absmax/127`。
  共享 prepared 路径假设的是 Q8_0/Q8_K 的 per-32/per-256 scale，契约不同。
- 通用 `Weight` 里的 I2_S kernel 是 **noop 占位**（`QuantizedTensor::I2S`），
  真正的 forward 在 `src/models/bitnet/forward.rs`，由 `BitLinearWeights`
  直接拿原始字节调用。
- BitNet trunk（`src/models/bitnet/qwen3_arch.rs` /
  `src/models/bitnet/gemma3_arch/forward.rs`）目前是 CPU-only，没有
  `ComputePolicy`、没有 Vulkan context、没有 `LinearExecutor`；
  `text_encode` / `run_embedding` 也没有 GPU 入口。

**待做**：

1. `shaders/glsl/i2_s_matmul.comp`：F32 输入 + per-token absmax（host 侧算好
   后传 push constant 或 buffer），2-bit ternary 解码，int dot，乘
   `absmax/127`。shader 本身不大。
2. `BitLinearGpu`：上传 I2_S / 预解包 int8 权重、按投影缓存 buffer、dispatch、
   读回；类似 `record_trellis` 的专用路径，不要硬塞进
   `GpuMatmulMode::WeightOnly`（激活契约不同）。
3. 把 `ComputePolicy` 从 CLI/HTTP 透传到 `text_encode` / `run_embedding`，
   加 GPU/CPU fallback；这是主要工作量。
4. 测试：合成权重 GPU vs `bitlinear_forward_scalar`（多 token、absmax=0
   边界）；真实 BitNet 权重本地没有，端到端只能等有模型再补。

**不是同一件事的**：Trellis（NariQ v1）不是标量量化，而是 trellis code +
输入/输出 Hadamard + 每 16 元素 s16 + band；它的 `record_trellis` 已经吃
F32 输入，语义上就是 prepared/weight-only，已有设备路径。I2_S 是唯一还没有
设备路径的量化格式。

**关联**：`src/models/bitnet/forward.rs`、`src/models/bitnet/slot.rs`、
`src/models/bitnet/qwen3_arch.rs`、`src/models/bitnet/gemma3_arch/forward.rs`、
`src/ops/kernel/i2_s.rs`、`src/vulkan/ops/trellis.rs`（专用路径的模板）。

### TODO-094: Kandinsky ImageSR：CPU/Vulkan 性能继续收敛

**2026-12-25 进展**（Apple M4、16 GiB、`release-fast`、157×113 ×1 单 tile、8 线程）：
CPU BF16 从 961.31 s 降到 230.21 s（约 4.2×），DiT attention 46.84 s；strict Vulkan
BF16 总 168.31 s，扣除首次权重读取/转置/上传 36.02 s 后纯推理 132.29 s，对固定
PyTorch 2.10 MPS 参考 123.97 s 为 1.07×；Q8_0 strict Vulkan 总 129.13 s，纯推理
112.80 s，对同形状 ×1 traced 参考 56.02 s 为 2.01×。优化包括 AArch64 BF16 4×4 NEON
微内核、CPU 批量 attention 的 4×4 分数分块与寄存器分块 value 累加、Vulkan 64×64
float tile、32 KiB 设备上的 compact 32-query attention、typed 权重转置直写 mapped
upload buffer，以及 VAE im2col / host stage 并行化。rebase 到 main 后 Q8_0 改用共享
的 64×128 tiled weight-only 内核（`enable_tiled_q8_and_k`），不再维护单独的 Q8_0
tile。BF16 strict Vulkan 输出与优化前逐字节一致；CPU 与 Q8 的 FMA/归约重排属于有损
路径，最终 PNG 分别达到 56.60 dB（对优化前 CPU）和 56.03 dB（对 BF16 GPU），完整
阶段指标与诊断限制见
[`tools/oracle/kandinsky-imagesr/validation.md`](../../tools/oracle/kandinsky-imagesr/validation.md)。

**剩余热点**：

1. VAE mid attention（dim=512、16384 tokens）仍走 wide kernel，在 BF16 Vulkan
   约 21 s；需要为 32 KiB shared memory 设计专用分组，同时保持当前门限。
2. VAE 的 host im2col/scatter 在 decode 约 8 s，且单 tile 仍有约 1.2 万次提交；
   下一步是减少 host/device 往返或融合相邻 stage。
3. Q8_0 为保持 weight-only oracle，仍用 F32 激活和反量化 float dot；改走 int8
   激活点积会额外引入激活量化误差，必须重新校准 Q8 oracle 后才能考虑。
4. 对 PyTorch 2.16 MPS 的 BF16 41.36 s 参考仍有约 3.2×差距，主要来自 MPS
   tensor-core GEMM 与融合卷积；当前便携 Vulkan 路径没有 cooperative matrix，
   glslang 也不暴露对应扩展。

**验收**：继续压缩 VAE wide attention 与提交次数，所有数值门限和最终 PNG 不退化；
新算子必须在无该共享内存能力的设备上保留回退路径。

### TODO-095: Kandinsky ImageSR：v1.2 剩余验证、诊断门限与 MoltenVK 平台风险

**2026-12-25 现状**：当前 v1.2.0 pin 的真实权重验证覆盖 released BF16 的
CPU/Auto/strict Vulkan 和 released Q8_0 的 Auto/strict Vulkan，均含 CLI/HTTP；
BF16 Auto 另覆盖 ×1 与 ×4 双 tile。以下项目仍未闭环，不能把“CI 全绿”理解为所有
格式和后端都已实机覆盖，模型状态只能写「部分适配 / 有已知限制」。

**待做**：

1. **最终优化二进制的 Q8_0 CPU 与 Q8_0 HTTP**：最终源码只重跑了 BF16 HTTP；
   Q8_0 CPU 的 v1.2 实机矩阵尚未重跑。补 ×1/×2 的 Q8_0 CPU CLI/HTTP 和最终 Q8_0
   HTTP，逐项对比 Q8 Oracle 与 PNG 门限。
2. **转换格式的 v1.2 全矩阵**：F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K
   的转换/启动检查与旧 1.1.1 的 99 组记录不能替代当前 pin 的实机验证。至少逐档补
   ×2 的 CPU/Auto/strict Vulkan × CLI/HTTP，BF16/Q8_0 再保留 ×1 与 ×4 双 tile；
   每行写明实际权重哈希、后端、入口和阶段门槛。
3. **诊断门限**：DiT prediction relative RMSE 仍超过 0.06（BF16 约 0.06599，
   Q8_0 约 0.06691），×4 VAE encode 仍超过 0.025；最终 PNG 与 corrected latent
   通过。保持现有门限不放宽，先固定 PyTorch 2.10 参考并定位版本/中间层漂移；若
   改用版本稳定的次级参考，必须先写清预注册阈值和变更理由。
4. **MoltenVK device-loss 风险**：曾有一次 Q8_0 strict Vulkan HTTP 在 5,648 次提交
   后返回 `ERROR_DEVICE_LOST`，随后两次隔离复跑成功，最终版本未复现。main 的
   device-loss 改动（COMPLETED_NOTES §3.26）已把 device loss 变成独立的
   `VulkanError::DeviceLost` 变体并拉下进程级闸门：`auto` 下一次拿设备直接退回
   CPU，strict Vulkan 明确报错；仍需补带驱动/MoltenVK/构建信息的长时压力测试与
   失败后的设备路径处置证据，未复现前保留为平台风险，不要用成功复跑抹掉失败记录。
5. **性能 backlog**：VAE wide attention（约 21 s）、host im2col/scatter（约 8 s）、
   Q8 F32 反量化路径和约 1.2 万次提交的优化继续放在 TODO-094，不在本条重复计数。

**验收**：当前 pin 的每个适用权重格式 × CPU/Auto/strict Vulkan × CLI/HTTP 都有
独立证据或明确的失败/限制；诊断门限有固定决策且不事后放宽；最终 Q8 HTTP 与 CLI
一致；device-loss 有压力证据或明确处置。完成后更新 `validation.md`、模型清单与
本 TODO，并把 TODO-094 的性能状态单独保留。

### TODO-099: DSpark 的设备目标路径只在小模型上测过 —— 大模型上的收益未验证 — ❌ 未做

**状态**：❌ 未做（2026-12-09 记下）。PR #346 把 DSpark 的 target 路径接上了
Vulkan 设备（TODO-069 最后一条「设备路径的 DSpark 仍不可用」已更正为已实现），
但**只有 Qwen3.5-2B Q8_0 + 其 DSpark sidecar 一档的实测**。

**已知的数**（本机 aarch64 / Nvidia 机器，同机对照，prompt `The capital of France is`）：

| | 设备 | CPU | 比值 |
|---|---|---|---|
| DSpark 轮（24 token 预算，8 轮） | 7.6～7.9 t/s | 11.4～12.4 t/s | 0.63× |
| 普通文本路径（64 token） | 23.6～24.5 t/s | 34.9～38.7 t/s | 0.61× |

两行的比值几乎一样 ⇒ **2B 上的劣势是设备的单行开销，不是捕获的代价**（捕获是每
chunk 5 次「提交+读回」，sidecar 点名 `dflash.target_layers = [1, 6, 11, 16, 21]`）。
普通文本路径的同机 A/B（本分支 vs `origin/main`）落在噪声内 ⇒ 改动本身没有让普通
路径变慢。

**为什么这条要紧**：仓库对 27B 档的结论是「单行 decode 设备反而慢、**批量**才快」
（8 行前向 设备 103 ms/行 vs CPU 187 ms/行）。DSpark 的验证批正好是 9 行
（1 anchor + 8 草稿）⇒ **理论上**是设备占优的区间，但没测过 ⇒ 现在既不能说
「设备路径更快」，也不能说「它没用」。2B 的 0.63× 不能外推。

**待做**：

1. 备齐 **大档 target + sidecar**：上游只给 DeepSeek-V4-Flash-0731 / V4.1-Flash-1017
   （`dspark/` 8.5～11.3 GB，`target_layers=[37,38,39]`）、Mistral-Large-4-1T-A52B
   （4.21 GB）、MiniMax-M3.1-Flash（2.09 GB）发布了 sidecar，但它们的 target 不是
   `qwen35` 架构，本仓库的 DSpark 路径只服务 `qwen35` / `inkling2` ⇒ **需要一个
   `qwen35` 大档的 sidecar**。可行路径：Qwen3.8-27B（GGUF 自带 `blk.64.nextn.*`
   起草头）按 `tools/converter/inkling2_dspark` 的做法导出成 `dflash` 布局。
2. 设备侧要有地方放得下：27B Q8_0 的权重本身 ~30 GB，加上设备的常驻显存，得用
   大显存的机器（48 GB 卡的 AMD 云机 / 大显存 Linux box），不是本机。
3. 复测口径（≥3 次取中位数，greedy，固定 prompt 与 token 预算，CLI 与 HTTP 各
   一遍）：设备 vs CPU 的吞吐；验证批的行数扫描（1 / 4 / 9 行）找设备开始占优的批
   大小；捕获那 5 次提交+读回的单独开销（设备端计时，或减少 sidecar 点名的层数
   做对照）。
4. 顺带量显存：DSpark 的设备 session 每请求比普通 session 多 ~10～12 MB arena
   （逐行 logits 9 行 × 248320 × 4 = 8.9 MB + 循环层捕获 1.1～3.3 MB，取决于 24
   层里 GDN 占几层）。

**验收**：有一份同机 CPU/设备的对照数字和一句明确结论（这个档上 DSpark 该走哪条
路）；结论同步到 `docs/MODEL_LIST.md` / `docs/develop/SUPPORTED_MODELS.md` 的
DSpark 行与 `tools/oracle/dspark/README.md`。若结论是「设备更快」，还要把
`--compute auto` 下的选择写成规则而不是留给用户猜。

**关联**：PR #346、TODO-069、`docs/usage/qwen35.md`、
`tools/oracle/dspark/README.md`（2B 的数字与运行注意已记在那里）。

### TODO-102: llama 的 dense Vulkan 路径仍要求 F16 KV —— 与 Qwen3 同源的限制

Qwen3 放开 F16 KV 限制后（TODO-031 §1 的后续、COMPLETED_NOTES 4.34 的前提），同族的 llama
dense 路径还留着同一道门：`src/models/llama/trunk/session.rs` 里
`kv_format != KvFormat::F16` ⇒ `dense Vulkan currently requires F16 KV`。

但 llama 的设备形状（`src/models/llama/trunk/dense.rs`）用的
`AttentionMode::OnlineF32` 本身就是 F32 算子的路径 —— 它读的是 F32 的 KV 区，
只是 KV **写入**仍然走 `record_kv_write_rows`（F16 舍入）。所以这道门更像是
「写入端还没切」而不是「设备端算不了」。

**待做**：给 `AttentionMode::OnlineF32` 配一个 F32 的 KV 写入（复用
`record_kv_write_rows_f32`），再把门放开；之后 llama 与 Qwen3 的默认 KV 语义
一致，CLI 默认（F32）在 llama 上也能直接用设备路径。

**前置**：已满足 —— COMPLETED_NOTES 4.34（2026-12-14）把 Qwen3 的 F32 归约对齐做完了，设备侧
也有了 CPU 归约的档（`f32_kv_cpu_reductions`）。llama 走的是
`AttentionMode::OnlineF32`，那是另一套归约，两者的偏差别混在一起比。

**关联**：`src/models/llama/trunk/session.rs`、`src/models/llama/trunk/dense.rs`、
`src/vulkan/dense.rs`（`DenseOp::AppendKv` 的 `AttentionMode` 分派）。

### TODO-103: VibeVoice ASR 没有设备路径 —— 全 CPU，且不是「忘了接」

**状态：未做。** VibeVoice ASR（`src/models/vibevoice_asr/`）**没有任何设备算子**：
模型层与 CLI 层里 `vulkan` / `gpu` / `device` 零处命中，`--compute vulkan` 对它
无意义。文档里已经这么写了（`docs/usage/vibevoice.md` §2、
`tools/oracle/vibevoice/validation.md` §11）。

**这不是「忘了接」，是三段都得自己写：**

| 段 | 是什么 | 能不能复用仓库现成的东西 |
|---|---|---|
| 声学/语义编码器 | ConvNeXt 风格的 causal ConvNet（im2col + row-major matmul + depthwise mixer 的 kernel-tap FIR），两个 | **不能**：仓库没有对应的设备 kernel。`shaders/glsl/conv1d_tiled.comp` 与 `pivo_conv1d.comp` 是先例，但形状与语义都不匹配 |
| 两个 connector | `SpeechConnector`（线性投影 + 标准化） | 可能能复用 `weight_only_matmul` 一类的通用 kernel，要逐个看 |
| Qwen2 decoder | 自回归逐 chunk 解码 | **不能**：设备路径的资格检查 `src/vulkan/qwen3.rs:20` 的 `check_eligibility` 放行的是 `qwen3` / `qwen3vl` / `qwen3vlmoe`，**`qwen2` 不在列**（那里有 `unsupported_architecture_stays_on_cpu` 这个测试守着）。而且 VibeVoice 的 decoder 不是 `Qwen3Model`，是 `src/models/vibevoice_asr/llm.rs` 里自己的 `VibeVoiceAsrLlm`（只复用了 `Qwen3Config` 解析配置）；两者都带 Q/K/V bias，差别在输出头：7B 的 `lm_head` 与输入 embedding **不绑**，而 1.5B 是 `tie_word_embeddings = true` |

**代价多大，先看时间都花在哪。** 2026-12-11 的真权重实测（aarch64 + Nvidia 机器）：
流式 7B 的 RTF 15.8、流式 1.5B 14.7、离线 7B 13.1 —— 也就是比实时慢十几倍。
分段看：编码器每个 window 跑一次（整段音频只跑一遍），**decoder 是逐 chunk
自回归的**，每 chunk 要解码到 EOS 或上限。所以**大头在 decoder，不在编码器**；
把编码器搬上设备能省的是小头。

**待做**（按收益从大到小）：

1. **decoder 上设备**：要么给 `qwen2` 解开资格门（`src/vulkan/qwen3.rs:20` 的
   `check_eligibility`，它现在只放行 `qwen3` / `qwen3vl` / `qwen3vlmoe`），要么给
   VibeVoice 单独写一条设备路径（`VibeVoiceAsrLlm` 与 `Qwen3Model` 是两套实现，
   输出头的绑定关系也不同：7B 不绑、1.5B 绑）。这是大头。
2. **connector 上设备**：线性投影，可能能复用通用 kernel。
3. **编码器上设备**：最贵，要新写 conv1d / depthwise / mixer 的设备 kernel。

**为什么先记着、别急着做**：

- **收益不确定**。上设备要过 host↔device 往返这一关，而 Medium Priority 那条
  「三条『设备路径比 CPU 慢』的修复」记的就是同一个病：**host 侧开销把 GPU 的
  优势吃掉了**（Idol 慢 47%、Audio8 的 fused layer 13.5 s 慢过 CPU 的 10.5 s、
  YuE2 的 GEMV 设备 ~70 ms 对 CPU ~8 ms）。VibeVoice 的 decoder 每 chunk 一次
  投影，如果照搬那个形状，很可能也变成「设备比 CPU 慢」。
- **本机的验收条件不够**。同一条 TODO 已经写明：这三类结论只有在**弱 CPU + 强
  GPU** 的组合上才最明显，本机 CPU 不弱，量出来的差距会小得多，也验不出收益。
- **要占的机器时间不小**：一段 17 s 的音频在 CPU 上就要跑 3–4 分钟。

**前置**：无（不依赖别的 TODO）。**关联**：
`src/models/vibevoice_asr/`（`encoder.rs` 的 `TokenizerEncoder` /
`SpeechConnector`、`generate.rs` 的 `VibeVoiceAsrLlm`）、
`src/vulkan/qwen3.rs`（`check_eligibility` 的架构门）、
`src/app/asr/vibevoice.rs`、`docs/usage/vibevoice.md`、
`tools/oracle/vibevoice/validation.md`（§11「未覆盖」的设备路径那条）。

### TODO-104: 「GPU 策略守卫在非 debug 构建里也在」这句话，CI 还没实测

§4.28 把那道门从 `debug_assert!` 改成**恒定编译**的 `panic!`
（`cfg(test)` / `cfg(feature = "vulkan")` 都与 build profile 无关）⇒ **结构上**它
不依赖 `debug-assertions`。

本机在 `--profile release-fast`（`debug-assertions` 关）下实测过：新测试**通过**；
把门降级回 `debug_assert!` 则**失败** ⇒ **那一档以前是没有门的**（静默回落 CPU）。

**但 CI 没有任何 job 用非 debug-assertions 的 profile** ⇒「门在每个 test+vulkan
构建里都在」这句结论目前**只由代码结构保证**，**没有被 CI 实测**。

**待做**：给 `vulkan` job 加一步

```
cargo test --locked --profile release-fast --features vulkan --lib ops::float::tests::
```

本机实测成本：该 profile 的 lib 构建 ≈ 1 min，测试二进制链接 ≈ 2.5 min（依赖已有
缓存）；CI 冷构建更贵 ⇒ **2026-12-14 由人决定先不加**。

**关联**：`src/ops/float.rs`（`refuse_gpu_policy_from_rayon`）、
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.28。

### TODO-107: EG2 的设备路径缺的不是视觉塔注意力（它已经在设备上），而是文本/音频塔 —— 且所有设备数字都得在有独显的机器上重测

> **2026-12-16 进展**：**文本塔与音频塔已经接上设备了** ⇒ ⇒ 本条只剩
> 「在有独显的机器上复核」这一件事：
>
> - 那两道**显式策略门**（`text.rs` / `audio.rs` 里的
>   `ComputePolicy::legacy() == Vulkan`）**删掉了** ⇒ 现在是**按形状判断**：
>   `try_vulkan_rows` 里面那道共享门（`rows * n_out` 小于
>   `min_gpu_matmul_outputs()` 就不上设备）说了算 ⇒ **策略只决定「允不允许」，
>   形状决定「上不上」** ⇒ ⇒ `--compute auto` 现在真的会走设备；
> - **文本塔的注意力也上了设备** ⇒ 它需要一种新 mask：**token 距离带**
>   （滑动窗口层看 ±512 个 token，全注意力层看全部）⇒ 现有的
>   `window`/`grid` 是 vit_merger 的**二维 patch 网格块**，形状不对
>   ⇒ ⇒ 三个 online kernel 的 push 常量里加了 `band`（第 16 个字）；
> - **音频塔的 conformer 注意力还在 CPU 上** ⇒ 实测它只占音频路径的
>   **1%**（每层 1.1 ms × 12 层 ≈ 13 ms / 整条音频路径 1.28 s）
>   ⇒ ⇒ 设备路径对音频塔的价值在**投影**（占算术量 99%），注意力那 1%
>   要上设备得写一个**带相对位置偏置 + tanh 门**的新 kernel
>   ⇒ 记在下面第 5 条；
> - **数值验过了**（`tests/embeddinggemma_2_device_parity.rs`，4 项，
>   **本机 Intel 核显**）：视觉塔 6.31e-6、文本塔 7.74e-3（260 token）/
>   9.03e-3（1108 token，跨过窗口）、音频塔 1.53e-6；
> - **两种策略的语义分开了**（`ComputePolicy::shape_pays_for_dispatch`）：
>   `--compute vulkan`（强制）⇒ **接线的都走 GPU**，尺寸门**不适用**；
>   `--compute auto`（自动）⇒ **按经验一部分 GPU 一部分 CPU**，尺寸门说了算
>   ⇒ ⇒ 改前这两者是同一套规则 ⇒ ⇒ 现在强制模式下 trace 里
>   **一次 `gate-rejected` 都没有**（短提示的文本塔 24 层注意力全在设备上），
>   自动模式下短提示仍留主机 ⇒ ⇒ **这就是两种策略的区别**
>   ⇒ ⇒ 还留着一道**两种策略都适用**的门：kernel 自己的 `rows < 4`
>   （一行是 GEMV，设备上那次提交比 CPU 贵一个量级）⇒ ⇒ 所以 3 token 的提示
>   在强制模式下是「注意力在设备、投影在 CPU」；
> - **媒体路径整体**：图像 3.21e-2、音频 2.02e-2（CPU ↔ 自动策略）⇒
>   ⇒ **图像那个数是改动前就有的**（改动前 3.12e-2，来源是视觉塔早就在设备上），
>   **音频那个数是改动前 `--compute vulkan` 就有的**（改动前 2.02e-2，
>   改动前 `--compute auto` 是逐位相同的 0.0）⇒ ⇒ **本次改动没有引入新的误差**，
>   只是让 `auto` 也吃到了设备路径**本来的**误差；
> - **误差的来源已定位**（2026-12-16 实测）：视觉塔的 soft token 相对 L2
>   **5.87e-6** ⇒ 同一批 token 喂给**同一个在 CPU 上的**文本塔 ⇒ 最终 embedding
>   相对 L2 **6.62e-3** ⇒ ⇒ **文本塔把输入的扰动放大了约 1100×**
>   ⇒ ⇒ 再加文本塔自己设备路径的舍入（7.74e-3）⇒ ⇒ 媒体路径最终是
>   **百分点级** ⇒ ⇒ **不是设备路径的 bug，是塔的性质**（详见第 7 条）。
>
> - **耗时（本机 Intel 核显 / 8 线程 / 换顺序取 3 次的最小值）**：
>   768×768 图 **CPU 12.42 s / auto 22.75 s / vulkan 23.36 s**；
>   文本塔单独（260 token）**CPU 1.89 s / auto 6.78 s** ⇒ ⇒ **核显上设备路径
>   慢 1.8×（媒体路径）/ 3.6×（文本塔单独）** ⇒ ⇒ 而且**不是启动成本**
>   （常驻服务端连续 4 个请求 21.5~22.6 s，CPU 服务端 12.0 s）⇒ ⇒
>   **原因实测到了：核显上每次 dispatch 的固定成本 ≈22 ms**
>   （文本塔 218 次小投影多花 4.9 s ⇒ 4.9/218 ≈ 22 ms）⇒ ⇒ 视觉塔那 113 次
>   **大**投影（每次 ≈2.7 GFLOP）就刚好打平 ⇒ ⇒ **门槛该按「每次 dispatch
>   的工作量」定，不该按「输出元素个数」定**（见第 7 条）；
> - ⇒ ⇒ **「上了设备赚不赚」在本机核显上有答案了：赚不到**
>   ⇒ ⇒ 但 pr169 在**另一台真独显**上记的是「自动 6.3 s vs CPU 14.3 s」
>   （设备快 2.3×，那时只有视觉塔在设备上）⇒ ⇒ **独显上文本塔的设备路径
>   仍然没测** ⇒ 留在第 1 条。
>
> 细节、逐项数字与「哪些是核显上的、哪些必须在独显上重测」见
> [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §4.37。

> **2026-12-15 补充**：视觉塔的 CPU 注意力刚被重做（分块 + 共享归约改序，
> 8.50 s → 4.54 s ⇒ 整图 18.5 s → 13.4 s，
> 见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §4.30）⇒ ⇒ **CPU 那条变快了，
> 设备路径的相对优势需要重新复核**，而本机只有 lavapipe ⇒ **复核做不了**。

**现状（2026-12-15 的 trace 实测，`--compute auto` 与 `--compute vulkan`，768×768 图）**
⇒ ⇒ **下面这张表是改动前（2026-12-15）的状态**；文本/音频那两行在
2026-12-16 之后**变了**（自动策略也上设备了），其余不变：

| 段 | `--compute auto` | `--compute vulkan` | 证据 |
|---|---|---|---|
| 视觉塔的线性投影（patch embed + 16 层 × 7 个投影） | **设备** | 设备 | trace 里 **113** 次 `scope=linear backend=Vulkan rows=2304` |
| `vision_embed`（3×3 空间池化后的 256 行） | **设备** | 设备 | 1 次 `rows=256` |
| 视觉塔的注意力 | **设备** | 设备 | `AttentionRuntime` + `attention_online.comp`（F32、双向、单位 scale） |
| 视觉塔的 RMSNorm / 轴向 RoPE / 激活 / 残差 | CPU | CPU | 实测占比 **1%**（rope 每层 6.5 ms / 16 层 0.1 s）⇒ **不值得上** |
| **文本塔**（媒体路径 260 个 soft token）的投影 | ~~**CPU**~~ → **设备**（2026-12-16） | **设备** | auto 下 0 次 → 2026-12-16 起 **218** 次 `rows=260`；文本塔的注意力也在设备（`scope=attention backend=Vulkan rows=260 band=512`） |
| **音频塔**的投影 | ~~**CPU**~~ → **设备**（2026-12-16） | 设备 | `src/models/embeddinggemma2/audio.rs` 同样的门；**conformer 注意力仍在 CPU**（占 1%） |

⇒ ⇒ **「视觉塔上设备」这件事早就做完了**（2026-11-06）⇒ 剩下的是
**文本塔与音频塔**，而它们在 auto 模式下**是被代码显式挡住的**，不是「试了不行」
（**下面是改动前的代码，2026-12-16 已删**）：

```rust
// src/models/embeddinggemma2/text.rs:260（改前）
#[cfg(feature = "vulkan")]
if crate::compute::ComputePolicy::legacy() == crate::compute::ComputePolicy::Vulkan
    && self.weight.try_vulkan_rows(input, output, rows, Some(pool))
```

⇒ 门上的注释写着「批量的线性 runtime 每个权重重建一次（TODO-049），
所以在这个塔看到的尺寸下，setup 比投影本身更贵」⇒ ⇒ **那道门的前提是错的**
（PR #342 实测：共享 runtime 省显存但不省时间）⇒ ⇒ 2026-12-16 直接把门删了，
改成按形状判断。

⇒ **权重上传本身不是问题**：trace 的累计计数是 **115 个权重上传 115 次**
（`static_uploads=115`、`static_upload_bytes=304 MB`）⇒ **每个权重只上传一次**
⇒ 真正的固定成本是 **runtime/管线创建**（TODO-049 实测 213 ms/个），
不是 PCIe 传输（304 MB 在真 GPU 上 ≈ 30 ms）。

**为什么还是该上设备**：

| | CPU | 设备（pr169 记录，真 GPU） |
|---|---|---|
| 改前（2026-11-06 记录） | 14.3 s | **6.3 s**（自动策略）/ 6.8 s（`--compute vulkan`） |
| 改后（本机 2026-12-15 实测） | **13.4 s** | 未复测（设备注意力没动 ⇒ 仍应是 ≈6.3 s） |

⇒ 设备仍然是媒体路径的**主战场**（快一倍以上），而且**视觉塔注意力在 CPU 上
现在只要 4.5 s** ⇒ ⇒ **设备注意力的相对收益比改前更大**，不是更小。

**待做**：

1. **在有独显的机器上复核**（本机**只有核显**：`Intel(R) Graphics (MTL)`，
   没有独显 ⇒ ⇒ 核显上的设备数字**不代表独显**：
   本机 `--compute auto` 整图 **22.75 s**，比 CPU 的 **12.42 s** 还慢 1.8×）：
   - 复核 `--compute cpu / auto / vulkan` 三档在 768×768 图上的耗时；
   - 复核**自动策略的取舍还成不成立**：pr169 记录「自动 6.3 s vs CPU 14.3 s」，
     现在 CPU 降到 12.4~13.4 s ⇒ 差距从 2.27× 变成 2.0~2.1×
     ⇒ **结论不变，但数字要更新**；
   - 复核设备注意力的**归约契约**（shaders 的 `add_pair` 补偿求和 vs CPU 的 f64）
     ⇒ 现有差值 6.31e-6 是**核显上**测的（真独显的记录是 8.58e-6）。
   - ⇒ **一条命令跑完**：`tools/oracle/pr169/device_recheck.sh <GGUF> [IMAGE] [ROUNDS]`
     ⇒ 它建 `release-fast` + `vulkan` 的二进制、逐档计时（每轮换顺序，取最小与中位）、
     打印三档的最终媒体 embedding 的相对 L2，并跑设备平价测试拿四个塔的
     CPU↔设备相对 L2 ⇒ **只报本机数字**，不引用别机的记录。
     （2026-12-15 在本机试过：三档 12.4 / 18.6 / 34.6 s，
     媒体 embedding 的 CPU↔设备相对 L2 0.00628 / 0.00686，
     视觉塔 6.31e-6 ⇒ 脚本本身可用，只是本机不是有独显的机器。）
2. ~~**TODO-049 修好后，把文本塔与音频塔上设备**~~ ⇒ **2026-12-16 已做**
   ⇒ 两道显式策略门删掉，文本塔的注意力也上了设备（token 距离带）
   ⇒ **注意**：TODO-049 本身仍是 HOLD ON（PR #342 的 aarch64 数据：共享
   runtime 省了 2.14 GB 显存但没省时间）⇒ ⇒ 也就是说**这次上设备并不依赖
   TODO-049**：真正的固定成本不是「每个权重重建 runtime」，而是**设备上只跑
   一段、另一段留在主机**的撕裂。
3. ~~**严格 `--compute vulkan` 下的文本塔已经在设备上，那条路径的数值要单独验**~~
   ⇒ **2026-12-16 已做** ⇒ `tests/embeddinggemma_2_device_parity.rs`：
   文本塔 7.74e-3（260 token）、9.03e-3（1108 token，跨过滑动窗口）、
   音频塔 1.53e-6（强制模式现在连小投影也走设备）⇒ ⇒ **把滑动窗口那条带关掉的话，跨窗口的相对 L2 会从
   9.03e-3 涨到 2.32e-1** ⇒ ⇒ 那个数**确实在测 mask**，不是空跑。
4. **TODO-060**（设备与 CPU 在媒体路径整体差 0.0064，来源是设备 F16 matmul 舍入
   激活而 CPU 不舍入）**未动** ⇒ 本次改动也没有动它 ⇒ ⇒ **但它的数要更新**：
   本机（**Intel 核显**）2026-12-16 实测媒体路径整体相对 L2：**图像 3.21e-2、
   音频 2.02e-2** ⇒ ⇒ 之前记的 0.0064 是**另一张图**（平滑）的数
   ⇒ ⇒ **媒体路径的最终 embedding 误差是随输入走的**，不是常数
   ⇒ ⇒ 「最终媒体 embedding <2%」这个声明**对高频图不成立**（3.2%），
   要么改成声明「设备路径的最终 embedding 与 CPU 差**几个百分点**」，
   要么把误差归因查清楚（见第 7 条）。
5. **音频塔的 conformer 注意力还在 CPU 上**（实测占音频路径 1%）⇒ ⇒ 要上设备
   得写一个**带相对位置偏置（`q · rel_k[distance]`）+ tanh 门 + 每维 Q 缩放**
   的新 kernel ⇒ 现有的 online kernel 一个都不支持这三样 ⇒ ⇒
   **要新写 shader + 新接线**，不是接线问题，是算子问题。
6. **（新）自动策略的门槛按「输出元素个数」定，对核显是错的** ⇒ 实测
   （2026-12-16，本机 Intel 核显）：文本塔的 218 次小投影（每次 260×512×512
   ≈136 MFLOP）在核显上比 CPU 多花 **4.9 s** ⇒ ⇒ **每次 dispatch 的固定成本
   ≈22 ms**，而这 218 次的算术量在 CPU 上只要 0.3 s ⇒ ⇒ 视觉塔那 113 次
   **大**投影（每次 ≈2.7 GFLOP）就刚好打平 ⇒ ⇒ **同一套形状门槛在核显与独显上
   差 1000×**：核显上一次 dispatch 要覆盖 22 ms ⇒ 需要 **~2 GFLOP**，
   独显上一次提交约 20 µs ⇒ 需要 **~2 MFLOP** ⇒ ⇒ **门槛该按「每次 dispatch
   的工作量」定，而且要按设备类别标定** ⇒ ⇒ 这不是 EG2 独有的问题
   （仓库里每个模型都吃这条门槛）⇒ ⇒ 但**在核显上它让 `--compute auto`
   慢 1.8×** ⇒ ⇒ 修法有两条：**(a) 按设备类别标定门槛**（核显的门槛高一个量级）
   或 **(b) 减少 dispatch 次数**（把多个投影合并成一次提交 ⇒ 那是 TODO-049
   的另一个方向：它省的不是显存，是**提交次数**）。
   ⇒ ⇒ **注意**：这条**不能**用「核显不算设备」这种粗规则来解
   ⇒ Apple Silicon 的核显很快（统一内存），一刀切会砍掉那边的收益
   ⇒ ⇒ 要按**实测的提交成本**分档
   ⇒ ⇒ **这条已经单独拆成 TODO-109**（讨论优先，代码其次）⇒ 本条只留作
   本机核显上的实测记录。
7. **文本塔会把输入的扰动放大约 1100×**（实测，2026-12-16）：
   视觉塔的 soft token 相对 L2 **5.87e-6** ⇒ 同一批 token 喂给**同一个在
   CPU 上的**文本塔 ⇒ 最终 embedding 相对 L2 **6.62e-3**
   ⇒ ⇒ 加上文本塔自己设备路径的舍入（7.74e-3）⇒ 媒体路径最终落在
   **1e-2 ~ 3e-2** ⇒ ⇒ **这不是设备路径的 bug，是塔的性质**（24 层双向 +
   PLE + 均值池化）⇒ ⇒ **任何设备路径的舍入在最终向量上都是百分点级**
   ⇒ ⇒ 「最终媒体 embedding <2%」这个声明**对高频图不成立**（3.21e-2），
   要改成「设备路径的最终 embedding 与 CPU 差**几个百分点**」
   ⇒ ⇒ **放大发生在哪一层还没定位**（是逐层放大还是均值池化那一步的抵消，
   没查）⇒ 记在这里。

**判据**（沿用仓库惯例，不变）：

- 数值：CPU ↔ 设备用**相对 L2** 对比（本例的界是 1e-4 量级，设备注意力自身的
  差值是 6e-6 量级）；
- 性能：**同一台机器**实测 CPU / 自动 / 严格设备三档，**不得引用官方 README 或
  他人机器的数字** ⇒ 上面的 6.3 s / 14.3 s 是 pr169 在**另一台真 GPU** 上记录的，
  **本机复核前不得当作本机数字用**；
- 差距要归因到具体算子（哪个 kernel 没实现、哪段回退 CPU）。

**关联**：`src/models/embeddinggemma2/{vision,text,audio}.rs`、
`src/vulkan/ops.rs`（`AttentionRuntime`、`forward_banded`）、
`shaders/glsl/attention_online*.glsl`、
TODO-049、TODO-060、`tools/oracle/pr169/README.md`、
`tools/oracle/pr169/device_recheck.sh`（上面第 1 条那条命令）、
`tests/embeddinggemma_2_device_parity.rs`、
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.30 与 **§4.37**。

---

### TODO-108: EG2 视觉塔的 FFN —— 「81 GFLOPS 已经到顶」的结论是错的，病根是**串行的激活**

> **2026-12-15 更正**：本条原先的结论（「FFN 已经跑到 81 GFLOPS，要提速得换算法
> 而不是调循环」）**是错的**，而且它自己的第 1 条待办就写着「先测清楚那 21% 去哪了」
> ⇒ 测完的结果推翻了它 ⇒ **更正记录在下面，数字全部重测**。

**原记录（错的）**：按「FFN ≈ 400 ms/层」反推，FFN 的算子量 32.6 GFLOP/层 ⇒
**81 GFLOPS**；8 线程 AVX2 FMA 的理论峰值 ~384 GFLOPS ⇒ 只到 21% ⇒ 「已经接近上限，
要换算法」。

**实测（隔离测量，**同一进程内背靠背**，8 线程，`release-fast`，
权重与激活都按视觉塔的真实形状 2304×768 / 2304×3072 / BF16 权重）：

| 投影 | 耗时 | GFLOPS |
|---|---|---|
| gate [768 → 3072] | 93.8 ms | **115.9** |
| down [3072 → 768] | 108.0 ms | **100.7** |
| qk [768 → 768] | 25.0 ms | 104.4 |
| **fused gate+up [768 → 6144]** | 173.4 ms | 125.4 |

⇒ ⇒ **kernel 本身在 100–125 GFLOPS**，不是 81 ⇒ **「81 GFLOPS 到顶」是错的**：
那 400 ms 里有 **62 ms 是激活**，不是 matmul。

**融合 gate+up 不值得做**：两次 gate（187.6 ms）对比一次融合（173.4 ms）⇒
**省 14 ms/层**（实测两次 fused 的结果在 ±5% 内抖动）⇒ 收益在噪声里，
而它要改权重布局（GGUF 里 gate/up 是两个张量）⇒ **不做**。

**真正的病根：激活是串行的**。

```rust
// 改前（src/models/embeddinggemma2/vision.rs，Step h）
for j in 0..gate_buf.len() {
    gate_buf[j] = crate::ops::activation::gelu(gate_buf[j]) * up_buf[j];
}
```

`gate_buf.len()` = 2304 × 3072 = **708 万个元素/层** ⇒ 16 层 = **1.13 亿次
`gelu`**（`tanh` 形式，每次一个 libm `tanhf`）⇒ 而这个循环**完全没上池**
⇒ ⇒ **7.4% 的整图时间花在 8 个核里的 1 个上**。

| 形式 | 每层 | 16 层 |
|---|---|---|
| 串行标量（改前） | 62.1 ms | **993 ms** |
| 池并行 + 精确 `gelu`（**已落地**） | 14.3 ms | 229 ms |
| 池并行 + 共享 SIMD `gelu_mul_approx_inplace` | 3.4 ms | 54 ms |

**已落地的是中间那行**（`gelu_mul_inplace` 上池）：**逐位不变**
（`gelu(gate) * up` 与 `up *= gelu(gate)` 是同一个乘积，IEEE 乘法可交换）
⇒ 新测试 `the_pooled_activation_matches_the_serial_one_bitwise` 用三种池宽钉住
⇒ HF fixture 的数字也**一位没变**（视觉塔 relative L2 1.07e-5 前后相同）。

**为什么不用最快的那行（SIMD tanh）**：它的 tanh 是多项式近似 ⇒ 数值会变
（实测相对 ~1e-8，比声明的界小得多）⇒ 属于判据 2 的改动；**而它多出来的那
10.9 ms/层在这台机器上根本测不出来**（见下）⇒ ⇒ **不值得引入一个有损改动**。

**这台机器分辨不出这个效应（2026-12-15 实测的灵敏度标定）**：

| 做法 | 结果 |
|---|---|
| 隔离测量（同进程、同数据、背靠背） | 62.1 ms → 14.3 ms，**4.3×** ✓ |
| 就地分层计时（两种形式交替） | 每层少 ~30 ms ⇒ 整塔 ~0.5 s |
| 端到端（12 轮同二进制配对） | 中位差 **-0.10 s**（噪音内） |
| **标定：把激活整个去掉**（结果错，只为计时） | 端到端只差 **0.3–0.65 s** |

⇒ ⇒ 最后一行的意思是：**这台机器的分辨率就是 ~0.5 s**，而 run-to-run 的波动是
±0.7 s ⇒ ⇒ **「端到端没变化」不是「没收益」，是「测不出来」** ⇒
**任何小于 0.5 s 的效应在这台机器上都不能用端到端数字宣称**。

**待做**（按性价比）：

1. **在安静机器上复核**（或等 CI/别的机器）：把 §4.30 的注意力数字和这里的激活数字
   一起用**同机三档**（CPU / auto / vulkan）重测一遍 ⇒ 这台机器上媒体的端到端数字
   （13.4–14.6 s）本身就带 ±12% 的不确定度，不该再往下拆。
2. ~~**文本塔与音频塔的激活也是串行的**~~ ⇒ **已测（2026-12-15），两条都不值得做**：
   - **文本塔**：`text.rs` 的 FFN 有一份
     `for j in 0..gate.len() { gate[j] = gelu(gate[j]) * up[j]; }` ⇒ 280 token × 2048
     ≈ **57 万元素/层** ⇒ 约 1.1 ms ⇒ **不值得**；
   - **音频塔**：`audio.rs` 有**两处**串行激活（conformer FFN 的 SiLU 与 lconv1d 后的
     SiLU）。**实测**（隔离测量，同进程背靠背，8 线程，2 s 单声道片段 ⇒
     32000 采样 ⇒ 199 个 mel 帧 ⇒ 两层 stride-2 下采样 ⇒ **50 行**）：

     | 段 | 元素数（12 层） | 串行耗时 | 上池后 |
     |---|---|---|---|
     | conformer FFN 的 SiLU | 50 × 4096 × 12 = **246 万** | **4.60 ms** | 1.63 ms |
     | lconv1d 后的 SiLU | 50 × 1024 × 12 = **61 万** | ≈ 1.2 ms | ≈ 0.4 ms |
     | 残差加法（两处） | 61 万 + 61 万 | ≈ 0.3 ms | — |

     ⇒ ⇒ **上池能省 ~4 ms**，而**整条音频路径本机是 1.28 s** ⇒ ⇒ **0.3%**
     ⇒ ⇒ 比这台机器 0.5 s 的分辨率还小两个数量级 ⇒ ⇒ **不做**。

   ⇒ ⇒ **结论**：EG2 三个塔里**只有视觉塔的 FFN 激活值得上池**（因为它的行数是
   2304 而不是 50）；文本塔与音频塔的串行激活**保留**（它们不是瓶颈）。
3. **视觉塔的 FFN 剩下的 279.7 ms/层**（三个 matmul）⇒ 100–125 GFLOPS，
   离 AVX2 的理论峰值还有距离，但**在没有 AVX-512 的机器上这已经接近该 kernel
   的上限** ⇒ 要再快只能换 kernel（AVX-512 路径这台机器没有）⇒ **低优先级**。

**关联**：`src/models/embeddinggemma2/vision.rs`（Step h 的 GeGLU）、
`src/ops/activation/gelu.rs`（`gelu_mul_inplace` / `gelu_mul_approx_inplace`）、
`src/ops/kernel/bf16/`、
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.30、§4.31。

### TODO-109: 两种策略的语义刚分开（强制 = 都走设备，自动 = 按形状分）—— **`auto` 的判据与这次改动对全仓规则的影响，都要重新讨论**

> **2026-12-16 新增**：EG2 的文本塔与音频塔接上设备时，顺手把两种策略的语义
> 分开了：**`--compute vulkan`（强制）不再有尺寸门，接线的都走设备**；
> **`--compute auto`（自动）按形状分**。分开的理由与实测见
> [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §4.37。
>
> **本条记的是「这件事本身需要重新讨论」，不是「做错了」**：当前合进去的版本
> **没有恶劣影响**（默认的 CPU 路径逐位不变，CI 全绿），但它动到了**全仓库
> 「什么时候上设备」的规则**，而那条规则此前没有被人当成一条**规则**来评估过。

**改了什么**（`src/compute/mod.rs` 的 `ComputePolicy::shape_pays_for_dispatch`）：

| 策略 | 改前 | 改后 |
|---|---|---|
| `--compute cpu` | CPU | CPU（**逐位不变**，实测输出 MD5 相同） |
| `--compute auto` | 尺寸门 | 尺寸门（**规则逐条等价**，只是搬了位置） |
| `--compute vulkan` | **尺寸门** | **无门**：接线的都走设备 |

⇒ ⇒ **尺寸门（「这个形状够不够大，够不够付一次提交」）从「两种策略都用」变成了
「只有自动策略用」** ⇒ ⇒ 这条规则**全仓库每个模型都在吃** ⇒ ⇒ 所以它值得
被单独拿出来评估一次，而不是夹在 EG2 的接线里顺手改掉。

**为什么这条规则现在可疑**（本机 **Intel 核显**实测，2026-12-16）：

- 核显上**一次 dispatch 的固定成本 ≈22 ms**（文本塔 218 次小投影多花 4.9 s
  ⇒ 4.9/218）；独显上一次提交约 **20 µs** ⇒ ⇒ **同一条形状门槛在两种卡上
  差 1000×**：核显上一次 dispatch 要覆盖 ~2 GFLOP 才回本，独显 ~2 MFLOP 就够；
- ⇒ ⇒ **门槛该按「每次 dispatch 的工作量」定，而且要按设备类别标定**
  ⇒ ⇒ 现有门槛是按「输出元素个数」定的（`min_gpu_matmul_outputs`，默认 16K）
  ⇒ ⇒ **在核显上它偏松** ⇒ 后果实测到了：EG2 媒体路径 `--compute auto`
  比 CPU 慢 **1.8×**（12.42 s → 22.75 s），文本塔单独慢 **3.6×**
  （1.89 s → 6.78 s）⇒ ⇒ 而**同一台机器上视觉塔那一半是打平的**
  ⇒ ⇒ 也就是说**这条门槛现在会把「一个塔」判错**；
- ⇒ ⇒ **不能**用「核显不算设备」这种粗规则来解：Apple Silicon 的核显很快
  （统一内存），一刀切会砍掉那边的收益 ⇒ ⇒ 要按**实测的提交成本**分档。

**自动策略的语义本身也还没定**：

- 现在 `--compute auto` 的判据是**形状**，不是**实测盈亏** ⇒ ⇒ 「自动」这个
  名字承诺的其实是「按经验分」，而那条经验是**一条固定门槛**，不是测量；
- ⇒ ⇒ 也许该问的是：**auto 要不要变成「先测一次再决定」**（仓库里已经有
  `ComputePolicy::one_shot_device_path_pays_off(arch)` 这个「按 arch 判定
  一次性请求值不值得上设备」的口子，但它按 **arch** 判，不按**设备类别**判
  ⇒ ⇒ EG2 在核显上亏、在独显上赚，arch 级的清单表达不了）；
- ⇒ ⇒ 也可能该保留形状门槛，只把它**按设备类别标定**（最小改动）。

**待做**（讨论优先，代码其次）：

1. **把「什么时候上设备」当成一条规则来评估**（不是夹在某个模型的接线里）：
   - 门槛的单位（输出元素个数 vs 每次 dispatch 的工作量）⇒ 建议后者；
   - 门槛要不要按设备类别分档（核显 / 独显 / 软件 ICD）⇒ 建议要，
     但**按实测提交成本分档**，不要按 `device_type` 一刀切；
   - 两种策略的语义（强制无门 / 自动有门）要不要保留 ⇒ 本次先按「保留」落地。
2. **在有独显的机器上复核强制模式的新行为**（尺寸门取消后，小形状也上设备了）
   ⇒ 本机核显上最坏的一例实测是 EG2 3-token 提示 1.28 s → 1.57 s（1.23×）
   ⇒ 独显上应当更好（提交便宜 ~1000 倍）⇒ **但没测过**。
3. **EG2 的自动策略在核显上要不要退**（媒体路径 1.8× 慢）⇒ 这就是第 1 条的
   一个具体落点 ⇒ 在第 1 条定下来之前，核显上的用户应当用 `--compute cpu`
   （媒体路径）或 `--compute vulkan`（明知更慢但要设备语义）。
4. **不要在讨论之前继续扩散这条规则**：本次的改动范围是「把已有的规则按两种
   策略分开」，**没有**改门槛的值，也**没有**改门槛的单位 ⇒ 任何进一步的改动
   （改单位、改数值、按设备分档）都应该单独一次提交、单独一次评估。

**关联**：`src/compute/mod.rs`（`shape_pays_for_dispatch`）、
`src/compute/linear.rs`（`use_vulkan_for_outputs`）、
`src/ops/kernel/vulkan.rs`（`try_matmul` 的门）、
`src/ops/kernel/vulkan.rs`（`min_gpu_matmul_outputs`）、
`src/models/embeddinggemma2/{text,audio}.rs`、
TODO-107（第 1/5/6/7 条）、[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.37。

### TODO-111: 专家暂存窗口的稀疏布局，让「只拷选中的专家」省不下空间

**状态**：✅ 已修（2026-12-28）：窗口改成**紧凑 slot**——只放**选中的**专家，
空间按 **slot** 算，不再按全量专家算。

**当初的现象**（2026-12-16 审阅 #403 时查证）：`ExpertWindow::stage` 把选中的专家拷到
arena 的 **expert id × stride** 处（`matrix.shifted(i * stride)`），也就是**按专家 id
稀疏摆放**。

这个布局是**有意**的，而且有理由：现有 MoE 的权重 buffer 本来就是「专家 id × stride」
（`weights.stride_gate` / `stride_up` / `stride_down`），设备端的专家 shader 也按 id
寻址（`shaders/glsl/q8_expert_flat.comp`：`row_index = chosen * rows`）⇒ 稀疏布局
让**现有 shader 不用改**就能吃下这个窗口。正文里「keep the router's original IDs as
sparse offsets … without remapping token ranks」说的就是这件事。

**代价**：空间按**全量专家**算，不是按选中的算。30B 级 MoE（128 专家 × 每专家约
9.4 MB F16）⇒ **一个矩阵**的**单层**专家存储是 1.2 GB，而窗口预留的是 gate/up/down
**三个**矩阵 ⇒ **3.6 GB（每个 session 一次**——窗口是每个 session 一个、逐层重新
`stage`，不是每层一个）。而 `stage` 只拷贝被选中的专家 ⇒ **绝大部分 arena 空间是
没写过的**。（旧版这里写的「1.2 GB/层，52 层不可接受」把两个数混在了一起：52 层
× 1.2 GB ≈ 62 GB 说的是**上传**的专家权重总量，那才是 `cache_limit` 要挡的东西；
窗口这份 arena 预留只是一次，3.6 GB。）

**修法**（`src/vulkan/ops/expert_window.rs`）：窗口改成**紧凑 slot**。

* **slot 分配**（`assign_slots`）：把这一层被选中的专家 id 去重、**按 id 升序**发给
  slot `0..used`；没选中的专家拿 `NO_SLOT`。升序 ⇒ 映射与路由碰巧先挑了谁无关。
* **拷贝**（`copy_plan`）：第 `slot` 个 slot 放第 `slot` 个被选中的专家，源是层存储里
  那段字节（`expert * stride`）。窗口每个 slot 的大小 = **一个专家**的大小。
* **选择区改写**：stage 把这一层的选择区（路由写的专家 id）**原地改成 slot**，
  设备上的专家 kernel 读到的就是 slot。

**为什么一个 shader 都不用改**：专家 kernel 读的是选择区里的那个 uint，然后算
`chosen * rows`。slot 与专家 id 是一一对应的，**同一个寻址**（`chosen * rows`）落在
窗口的 slot 上。成对打包那个 kernel（`pack_expert_pairs.comp`）只拿 id 做**相等**比较
（配对同一专家的两个 token），换成 slot 之后配对结果一样。

**空间**（`ExpertWindow::new`）：slot 数 = `selected`——一行选中的专家数，不再乘
`max_rows`。forward 用 `rows_per_stage = capacity / selected` 把行分块，每块一次
stage/fence/拷贝 ⇒ 解码（1 行）和 prefill（多行）的窗口都只有 `selected` 个 slot，
prefill 的代价是每行一次 stage。128 专家的层，arena 预留从 3.6 GB 降到
3 × selected × 9.4 MB（selected = 8 ⇒ **225 MB**）。

**绑定约定**：窗口的权重 buffer 只有 `selected` 个专家的大小，所以传给
`ExpertSelection.count` 与 shader `expert_count` 的必须是**窗口 slot 容量**，不是
`cfg.experts`；`expert::Layout::record` 因此接收 `expert_slots`。否则
`OperatorBindings::require` 仍按全量专家检查，报
`expert weights buffer has ... bytes, needs ...`（2027-01-01 在共享内存机器真实模型上复现并修）。

**数值不变**：权重是同一份字节，只是换了地址；一个 token 的贡献顺序由路由的 top-k
顺序决定，与 slot 的顺序无关 ⇒ 输出不变。

**限制（要说清楚）**：这条路径要求 arena 是**host 可映射**的——窗口要把专家的字节
从 host 直接写进 arena，`ExpertWindow::ranges` 与 `write_mapped_bytes` 都要求
「没有 staging 镜像 + arena 已映射」⇒ **UMA 集成显卡**（Apple M4、Intel Xe）与
**软件 Vulkan（Lavapipe，device_type 是 CPU）**满足；**独显**拿的是 device-local 的
arena 加一份同样大的 host 镜像（staging）⇒ 这条路走不了（本机 RTX 3060 Ti 就是）。

**开关**（2027-01-01 起）：窗口是显式 opt-in，默认关闭——只有
`RMI_MINICPM5_EXPERT_WINDOW=1`（或 `true` / `on`）才打开，不做设备/内存阈值自动判断；
用户自己决定要不要用它换内存。因此不支持 host-mapped arena 的设备要由用户自己避免
开启它。

**覆盖到哪一步了**：

* **CI 覆盖了这条路径**：`ci.yml` 的 "MiniCPM5 resident operators on Lavapipe"
  点名跑 `expert_window_reuses_one_layer_without_leaking_ranks_or_kv`；Lavapipe 不是
  discrete ⇒ 测试不 early-return，而且它用 `cache_limit = 0` 强行打开窗口（第二档
  虽然传 `u64::MAX`，但继承第一档缓存的 windowed=true，也走窗口）⇒ 测试还断言窗口
  slot 数 = `selected` < `experts`，**换 id→slot、专家拷到 slot、选择区回写 slot、
  绑定用 slot 容量**这几件事错一件就会红。
* **主机侧**的映射（slot 分配、拷贝计划、越界拒绝、换层时清空）有 5 条单测钉住。
* **真硬件复测**（2027-01-01，共享内存机器）：Vulkan 报 `INTEGRATED_GPU`（不是 discrete，
  arena host-mapped），`expert_window_reuses...` 在真实 NVIDIA Vulkan 上通过；强制
  `cache_limit = 0` 跑 MiniCPM5-15B-A2.5B Q4_K_M（`experts=160, selected=16`）
  真实模型，batch 8 / 64 都输出与默认路径一致的 `red, green, blue`（冷启动 CLI
  约 2.7–2.8 s）。M4 上的数字仍是**旧布局**的，需在 M4 上用新布局复测一次。

**顺带**：`bounded` 那个词容易读反——它指的是**调用方给的 `capacities` 上限**，不是
「只放选中的专家」。现在窗口的空间就是「选中的那些」，这个歧义没有了。

### TODO-112: 导入 GGUF 页的覆盖面没有实测，门槛对 MoE 不友好

**现状**（2026-12-16 审阅 #403 时查证）：`FileWeights` 只导入满足**全部**这些条件的
张量：

- ≥ `MIN_WEIGHT`（8 MiB）；
- 完整落在该映射内、覆盖的页完整；
- 起点按 host pointer 对齐 **且** 页内余量是合法的 storage offset
  （`min_storage_buffer_offset_alignment` 的倍数）；
- 单个 span ≤ `MAX_SPAN`（512 MiB）。

**推论**：
- MoE 的单个专家矩阵（典型 `hidden × moe_ff × 3`）在 Q4_0 档约 1~3 MB ⇒
  **全部低于 8 MiB 门槛** ⇒ 专家权重一个都导不进来；
- 超大模型的单个 FFN 矩阵（> 512 MiB）⇒ 超过 `MAX_SPAN` ⇒ 导不进来；
- ⇒ 实际覆盖的是**密集模型的中等大小权重**。而 #403 的另一半（专家暂存）恰恰是给
  MoE 用的 ⇒ **两个原语的覆盖面互补不上**。

**未验证**：真机（Apple 集成 GPU）上 GGUF 的实际张量对齐与设备的
`min_storage_buffer_offset_alignment` ⇒ **命中率没有量过**。作者的测试用
`MmapMut::map_anon` 手工构造了 page 对齐的起点，所以必然命中；真实 GGUF 的布局
没测过。

**要做什么**：在有 Apple 集成 GPU 的机器上量一次：哪些张量真的被导入、导入多少
字节、命中率多少；据此决定 `MIN_WEIGHT` / `MAX_SPAN` 是否合理。结果记进
`tools/oracle/`。顺便记下该设备实际的 `min_storage_buffer_offset_alignment` ——
它决定「页内余量」那个条件能不能过。

### TODO-113: device loss 没有独立的错误变体

**现状**（2026-12-16 审阅 #403 时查证）：#403 把 fence 等待的错误分了类：
timeout ⇒ `Timeout`，host/device 两侧的分配失败 ⇒ `OutOfMemory`，其余 ⇒
`FenceWaitFailed(vk::Result)`。

**缺口**：**device loss 落在 `FenceWaitFailed` 里**，与普通的 fence 失败混在一起。
两者的处置完全不同：device lost 之后**整条设备路径都不可用**（后续的每一次提交
都会失败），而「这次 fence 没等到」可能只是慢。调用方要判别得再 match 一次
`vk::Result`。

**要做什么**：给 `VulkanError` 加一个 `DeviceLost` 变体，或在 `FenceWaitFailed` 上加
一个 `is_device_lost()`；并让「设备没了」这条路径有明确处置（停用整条设备路径，
而不是当作单次投影失败重试）。

**顺带**：这次改动把 host 侧的 `ERROR_OUT_OF_HOST_MEMORY` 也归进了 `OutOfMemory`
（原来只有 device 侧），两侧现在对称。
---

### TODO-114: K-quant 的成对内核（pairs）不是逐位的，与仓库既有的逐位口径不同

**现状**（2026-12-16 审阅 #404 时查证）：#404 新增了 `shaders/glsl/k_pairs.glsl` 与
`q4_k_pairs` / `q5_k_pairs` / `q6_k_pairs` 三个设备内核。它的做法是把两个激活字节
打包成 `x + 65536·y`（mod 2³²），用一次 multiply-add 取两个整数点积，**在应用 group
scale 之前解包**。

**缺口**：这些内核的浮点累加用 **native FMA**，累加顺序与逐位参考不同 ⇒ 设备投影
**不能逐位相等**，只能按数值容差验收。作者在 `src/vulkan/kquant_parity.rs` 的模块
文档里写明了这一点：

> The paired kernels in `k_pairs.glsl` use native FMA. Their integer packing is
> tested below and **device projections use numeric tolerances**.

而这个模块的既有设计是「同一格式的三条路径（row / tiled DP4A / cooperative）共享
同一套 F32 操作顺序，只有整数和的展开方式不同」⇒ **pairs 是第一条不共享这个顺序的
路径**。

**为什么必须记**：仓库对 K-quant 设备路径的承诺是**逐位**（见 `SUPPORTED_MODELS.md`
各 K-quant 档的验收口径）。pairs 是唯一的例外。不写下来的话，两个后果：① 有人看到
容差会当成 bug 去「修」；② 有人把容差下的结果当成逐位结果去用（比如写进 oracle
记录）。

**已经有的保障**：整数打包的**借位语义**有纯 CPU 的穷举对拍
（`k_pair_integer_dots_keep_negative_low_half_borrows_out_of_the_second_row`：覆盖
完整 i8 范围、正负号相反、块内抵消、负的低半部分借位到第二行）✓。缺的只是浮点
累加顺序这一层。

**要做什么**（二选一）：
1. **给 pairs 一条逐位路径**：不用 native FMA，按标量参考的顺序累加 ⇒ 慢一些，但守
   住「同一格式的所有设备路径逐位」这条口径；
2. **正式承认容差**：在设备路径的精度声明（`SUPPORTED_MODELS.md` 与各模型的验收段）
   里把 pairs 单列成「容差验收」，写清哪些模型、哪些档位走 pairs、容差是多少。

**触发时机**：part 8 把 pairs 接进模型会话之前。

### TODO-115: 记录 Vulkan native activations 的数值边界

MiniCPM5-MoE 的[设备会话](../../src/models/minicpm5_moe/device.rs)和
[专家执行路径](../../src/models/minicpm5_moe/expert.rs)在生产中调用 `enable_native_activations()`。
#404 为该模式启用了 `silu_mul.comp` 的 `exp_mode == 3u` 分支，使用 GLSL 的 `exp` 和原生除法。
#415 恢复了合并中遗漏的分支，同时保留 packed SwiGLU 的 bias 与输出步长。

该模式的量化路径也使用 `roundEven` 和原生除法。对照结果需注明实际启用的 SiLU 和量化路径。
改动该行为或为其他模型启用时，用同一真实权重和固定输入重跑受影响模型的 oracle，
在模型验证记录中报告误差上限以及生成或任务输出。

### TODO-119: 共享音频塔的尾部语义改了 ⇒ 现有 Qwen3-ASR / Qwen3-Omni 的验收要重跑

**状态更新（2027-01-01）**：**这条已经结掉了**，而且是**用另一种方式**结的 ——
不是「重跑了两个模型的验收」，而是**让两个模型的前端各自归自己所有**。

**原来担心的是什么**：`AsrRuntime::transcribe_wav` 是仓库里唯一的 mel 入口，
`AsrProtocol::detect` 把 `"qwen3vl"`（Qwen3-ASR-0.6B）判成 `Qwen3Asr`，
而那个协议分支只换 prompt 构造与输出解析、**不换前端** ⇒ 0.6B 被顺手换成了
trimmed 那一版。而两个上游的前端**根本不是同一件事**：

| | 上游 | 尾部 | 帧数 |
|---|---|---|---|
| Qwen3-ASR | `Qwen3ASRFeatureExtractor` | 补到 30 s，末尾几帧是**零** | `ceil(n / hop)` |
| Qwen3-Omni / Search-ASR | Transformers `WhisperFeatureExtractor` | **反射**尾部，**丢最后一帧** | `n / hop + 1` 减一帧 |

实测同一段 PCM 上两者末帧差 3.7e-1 ~ 1.4（mel 归一化量级），且样本数不是
hop 整数倍的长度里约 1/17 会让**音频 token 数**不同 ⇒ prompt 长度都变了。

**怎么结的**：`AsrProtocol::mel_windows` 按协议分派前端 ——
`Qwen3Asr` 用 `log_mel_windows`（`compute_log_mel_asr`，与上游逐位相同的那一版），
`Qwen3Omni` 用 `log_mel_windows_trimmed`。
⇒ **Qwen3-ASR-0.6B 的数字与 main 完全一致**（单测
`each_protocol_uses_its_own_mel_front_end` 断言它的 mel 窗口与 main 的
**逐字节相同**）⇒ §4.7 那条「与上游逐点对齐 2.7e-4」的验收记录**继续有效**，
**不需要重跑**。

**因此这一条下面写的「要做什么」已经不适用**：Qwen3-Omni 的多模态音频入口
（`src/models/qwen3/omni.rs`）走的是 `log_mel_windows`（main 的那一版），
**没有被这个 PR 改过** ⇒ Qwen3-Omni 的 `Supported` 标注不受影响。

**教训**：**「共享路径改了」与「共享路径的某个模型被改了」是两件事** ——
前者要问「谁的契约变了」，后者才是回归债。正确的做法是让前端**归协议所有**，
而不是让一个模型的前端覆盖另一个模型的。

**下面保留原始记录**（2026-12-16 审阅 PR #355 时查证）：

**现状**：`src/models/qwen3/asr/mel_encoder.rs`
的 `encode_convolution`（第 432 行起）在卷积之后**只投影有效 token**：
`tokens = window_token_count(window)`（第 447 行），再把 `tokens` 传给
`conv_out.project_f16_with_pool`。
改之前是**投影全部 token**：窗口尾部不满时，padding 那一段也进了投影。

同一个 PR 还把 **qwen3a 音频塔的 mel 前端**换成 Transformers Whisper 的 trimmed
版本（`log_mel_windows_trimmed`）⇒ **Qwen3-ASR-0.6B 的前端被顺手改了**
（这一条就是上面结掉的那件事）。

**新语义是对的**（官方 transformers 的尾部规则；作者用
`window_token_counts_match_the_transformers_tail_rule`、
`partial_mel_chunks_emit_only_the_valid_conv_rows` 两个测试钉住，
`tools/oracle/search_asr/validation.md` 里的 1.01 s / 1.50 s 尾部 fixture 也对上了）。

**设备路径**（#355 的 `475a687e` 之后）：同一个 PR 又给**共享**的音频塔加了 Vulkan 路径
（三层 conv 走共享的 `conv3d_tiled`，音频注意力与线性层走设备）⇒ **共享代码又多了一条
会改数值的轴**：

- 设备侧的卷积输入先按 **F16 舍入**再展开到 F32（CPU 路径不这么做）；
- 设备注意力与 CPU 的 `full_attention_into` 累加顺序不同；
- 作者在 Apple M4 上实测：**同精度 CPU vs Vulkan 的相对 RMSE ≈ 3.5e-5**（BF16/F16）
  ⇒ 数值不同，但很小。

⇒ 而这条路径是**共享**的：`--compute auto` / `vulkan` 下，**Qwen3-ASR 0.6B
（`Verified`）与 Qwen3-Omni（`Supported`）的音频塔也会走设备** ⇒ 它们的验收记录
同样要重跑；而文档里**只有 Search-ASR 那一行**写了这件事
（`docs/develop/SUPPORTED_MODELS.md` 与 `docs/usage/search-asr.md`）。

**剩下的一半（设备路径）仍未做**：Qwen3-ASR-0.6B 与 Qwen3-Omni 的
**设备路径**验收记录还没有重跑。2027-01-01 这次只在 Search-ASR 侧实测了
（`--compute vulkan` 下音频塔的 Transformer 走设备，1.199 s → 0.043 s，
答案与 CPU 逐字相同），那两个共享模型的设备路径**没有**顺手测。
⇒ 仍然要跑：真权重 + CLI/HTTP，CPU 与设备两条路径，把新旧数值记进
`tools/oracle/`；如果差异超出容差，`Verified` / `Supported` 标注也要改。

**触发时机**：Search-ASR 合并之后立刻 —— 这是共享路径的回归债，不能只算在新模型头上。

### TODO-121: Search-ASR 的端到端验证欠账 + search 工具循环没实现

**状态更新（2027-01-01）**：**端到端那一半已经做掉**（完整 63 GB 转换 +
30B CLI/HTTP 端到端，CPU 与 Vulkan 两条路），结果记在
`tools/oracle/search_asr/validation.md` 的「30B 端到端」一节。
**剩下的是 search 工具循环**，那是**实现**，不是措辞。

**原来欠的是什么**（2026-12-16 审阅 Search-ASR PR #355 时查证）：PR 自带的
`tools/oracle/search_asr/validation.md` 写明：**完整 63 GB 转换、CLI/HTTP 生成、
F16/Q8_0 mmproj 运行时、GPU 和 Search 工具循环都未验证**。

**半成品的地方**：模型会**请求** web-search 工具，但循环没实现 ——
`src/models/qwen3/asr/model.rs` 的 `parse_omni_model_output` 直接返回
`"Search-ASR requested a web-search tool call; the search tool loop is not implemented"`。
⇒ 一个叫 Search-ASR 的模型目前只能做**纯转写**。
（文档口径已经一致 ✓：`docs/MODEL_LIST.md` 标「ASR（纯转写；搜索工具循环未实现）」，
`docs/develop/SUPPORTED_MODELS.md` 的状态是 `Experimental`，`docs/usage/search-asr.md`
第 7 行明说「本仓库不会伪造搜索结果」⇒ 欠的是**实现**，不是**措辞**。）

**已经做掉的（2027-01-01）**：

- **完整 63 GB 转换**：Q8_0 主模型 32,484,494,112 B（30.25 GiB，579 张量）
  + 音频 mmproj 710,826,272 B（526 张量）；转换器流式读取，不需要把整个模型
  放进内存。
- **30B CLI 端到端**：37 prompt tokens / 20 audio tokens / 2 output tokens。
- **30B HTTP 端到端**：`/v1/audio/transcriptions` 与
  `/v1/audio/transcriptions_json` 两个入口，输出与 CLI **逐字相同**。
- **Vulkan 端到端**：`--compute vulkan` 下音频塔的 Transformer 与 projector
  走设备（1.199 s → 0.043 s），答案与 CPU **逐字相同**。
  （解码器那一档是 **partial** 模式：MoE 解码器没有整条设备路径。）

**还欠的**：要么实现 search 工具循环，要么在对外口径里明确「Search-ASR 在本仓库
只做转写」（模型名可以保留，文档已经这么写了 —— 三处口径一致，
`docs/MODEL_LIST.md` / `docs/develop/SUPPORTED_MODELS.md` / `docs/usage/search-asr.md`）。

**触发时机**：Search-ASR 合并之后 —— 它是**欠账**，不是阻塞合并的问题。

### TODO-122: aarch64 上 debug profile 跑全量 lib 测试会 abort 整个进程

**现状**（2026-12-16，PR #355 上仓库作者的评审意见第 3 条）：在 aarch64 上用
**debug profile** 跑全量 lib 测试，会因 **NEON 未对齐访问**触发**进程 abort**
⇒ 后面那些真实失败全部看不到；**release-fast 正常**。

**为什么要紧**：本地默认的 `cargo test`（test profile = debug）在这台机器上**不可用**
—— 一次 abort 就把整轮结果抹掉 ⇒ 「测试红了」与「测试崩了」分不清 ⇒ 真实回归很容易
被当成噪声放过。

**CI 也盖不住**：`scripts/ci-suite.sh` 用的是 `cargo test --locked`（**debug** profile），
但它只跑在 x86 runner 上；aarch64 那档 job 是**交叉编译后在 qemu 模拟器上**跑
`scripts/ci-aarch64-suite.sh` 的**过滤名单**（只跑 aarch64-only 的那些测试模块）
⇒ **aarch64 的全量 lib 测试在任何地方都没跑过**。

**未验证**：本条**没有**在本次审阅里复现（debug profile 的全量编译与运行成本高），
也**没有定位到**具体哪一行未对齐访问。候选：`src/ops/kernel/f32/neon.rs` 的
`vld1q_f32` 权重/输入加载、`src/ops/kernel/f16/neon.rs` 的 F16 权重加载
（`vld1q_u16` / `vld1q_f32`），以及 `src/models/embeddinggemma2/audio.rs` 里
`std::ptr::read` 的那处卷积输入读取。

**要做什么**：
① 复现并定位（aarch64 + debug profile 跑全量 lib 测试，拿到 abort 的栈）；
② 修掉未对齐访问（`read_unaligned`，或让偏移保证对齐）；
③ 或者：把 aarch64 的全量 lib 测试固定在 release-fast，并把它接进 CI 的 aarch64 job
（现在那档只跑过滤名单）；作者的**建议是另开 PR**。

**触发时机**：aarch64 上有人第一次用 debug profile 跑全量测试时（也就是下次本地
回归之前）—— 这条会让「跑一遍全量」这个动作本身失去意义。

### TODO-130: IQ1_M 和 IQ1_S 的贪心序列与参考不同

**现状**（2026-12-30 更新；原始记录是 2026-12-17 审阅 #359、改门禁口径时记下）：
把 MiniCPM5 的全词表门禁分成两档之后（见
`tools/oracle/minicpm5_moe/validation.md#gate-policy`），28 个本地打包导出里
**26 个**满足「分发等效」，**两个**不满足：

| 导出 | 本仓库 | 参考 | RMSE | 余弦 | 参考胜者的名次 |
|---|---|---|---:|---:|---:|
| IQ1_M | `[2510,33]` | `[34,458]` | 0.925190 | 0.958581 | 2 |
| IQ1_S | `[458,458]` | `[574,1861]` | 1.090492 | 0.949498 | 5 |

（CPU 聊天扫过里 IQ1_M 同样翻转，RMSE 0.992517、余弦 0.954780；IQ1_S 在那次匹配，
只有常驻 Vulkan 那次不一致。）

**2026-12-30：kernel 这一层排除掉了**。IQ1_M / IQ1_S 的 **CPU 点积与 llama.cpp
逐位相同**（七个 IQ 类型全部过，`tools/oracle/iq_types/`），**dequant 逐位相同**
（新增的 `iq_dequant_oracle`，iq1_s 与 iq1_m 各 16384 个元素全对），**Vulkan 的
IQ1 matmul 与 CPU 逐位相同**（`src/vulkan/matmul_iq.rs` 的真权重测试本来就覆盖
这两个类型），**激活的 q8_K 量化与 upstream 的 signed 契约一致**，导出走的又是
llama.cpp 自己的 `llama-quantize`（权重字节与参考相同）⇒ ⇒ ⇒ **那 0.925 的 RMSE
不可能来自 IQ1 的 kernel** ⇒ ⇒ ⇒ ⇒ 问题换了一个：**kernel 都没错，差是从哪来的。**

**2026-12-30：本地复现（Qwen3-0.6B，本机有的 1 bit 导出）**。三条腿：官方 PyTorch
（原始 safetensors，fp32）/ 本仓库 / llama.cpp，提示 `17 + 25 =`：

| 导出 | 官方 PyTorch | 本仓库 | llama.cpp |
|---|---|---|---|
| `Q4_0`（对照） | `16 22 488 220 17 20 284 220` | 相同 | 相同 |
| `UD-IQ2_XXS`（2 bit 对照） | `16 22 488 220 17 20 284 220` | `108599 107605 3837 112934 46944 82587 1773 99817` | `60765 25 220 16 22 488 220 17` |
| `UD-IQ1_M` | `16 22 488 220 17 20 284 220` | `3253 198 19 198 17 198 198 198` | `8294 198 38264 198 3253 198 17 198` |
| `UD-IQ1_S` | `16 22 488 220 17 20 284 220` | `6801 311 198 576 2701 315 198 220` | `6801 311 220 16 13 220 16 13` |

⇒ ⇒ ⇒ **对照组三条腿全同** ⇒ ⇒ ⇒ **1 bit 的两档，llama.cpp 自己也不复现官方
实现**，本仓库与 llama.cpp 之间也不相同 ⇒ ⇒ ⇒ ⇒ ⇒ **在 1 bit 这一档，贪心序列
不是权重的稳定函数** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **拿贪心序列当判据，分不出「有缺陷」和
「这一档就是这么粗」** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ （2 bit 那一行把同一件事提前一档说清楚了：
两条腿**前几个 token 相同**、随后才漂开 ⇒ ⇒ 也就是说两个实现算的是差不多同一个
东西，是前两名的差距小到由噪声决定 ⇒ ⇒） （完整记录见
`tools/oracle/qwen3/validation.md`。）

**为什么这不是「口径」问题**：门禁对「翻转」的豁免只有一种情形 —— **参考自己就没把
它的前两名分开**（margin ≤ 逐值容差的十倍）。IQ1_M 那一步的参考 margin 是 **0.9867**
（本仓库把参考的选择排在第 3 名）⇒ 参考确实分开了前两名，而本仓库选了另一个 ⇒
**是两个分布真的不同**，不是并列约定。

**为什么要紧**：IQ1_M / IQ1_S 是最低的两档 i-quant（1 bit）。它们翻掉的是**用户
看得见的 token**，所以这两个导出不能算「可用」；而 26 个通过的导出里已经包含了
Q4_K_M、Q5_K_M、Q6_K、Q8_0 这些主流档 ⇒ 缺口是窄的，但它是**真的**。

**要做什么**：
① 在 M4 上记下**参考自己在 1 bit 上的行为**：同一份导出、同一句提示，llama.cpp 的
贪心序列 vs 它自己在 F16 导出上的贪心序列 ⇒ 若参考自己也翻 ⇒ 这一档的判据要换
成分布口径（RMSE / 余弦 vs **同一个实现**的 F16 导出），而不是贪心相等；
② 若参考不翻而本仓库翻 ⇒ 那才是缺陷 ⇒ 用 `parity-trace` 定位分叉层，**重点看
混档导出在常驻 Vulkan 上每个张量走了哪条路**（kernel 已排除 ⇒ 嫌疑在路径，
不在算术）；
③ 文档侧已按「修不了就摘掉」办妥：IQ1_M / IQ1_S 不在
`docs/develop/SUPPORTED_MODELS.md` 的「当前覆盖」列里，`docs/MODEL_LIST.md`
注明这两档未验证。

**顺带**：按新口径**重跑一次**全部导出与 BF16 —— 记录里没有 BF16 的余弦，所以
它在新口径下的判定还缺一个数（BF16 的决策与参考一致，RMSE 对 stock 是 0.14815）。
重跑需要 M4 与官方 Q4_K_M 之外的本地导出。

**触发时机**：下一次在 M4 上跑 MiniCPM5 的导出矩阵时。

### TODO-131: aarch64/Linux 上 CPU 路径与常驻 Vulkan 在 raw 第三个 token 上分叉

**现状**（2026-12-17 在 NVIDIA 机器（aarch64）上复跑 MiniCPM5 的 oracle 时记下）：
用官方 Q4_K_M、同一个 llama.cpp 参考（`e18d1b21505423004e48b85403e3c699407e97c1`）
跑完整门禁，**常驻 Vulkan 路径八个 logit 行全部与参考一致**，而 **CPU 路径在 raw
的第三个 token 上与参考不同**：

| 侧 | raw 贪心序列 | 与参考的关系 |
|---|---|---|
| llama.cpp 参考 | `[242,42,130063,242]` | — |
| 常驻 Vulkan | `[242,42,130063,242]` | 四个 ID 全同 ✅ |
| CPU | `[242,42,51478,1309]` | 第三个 token 分叉 ❌ |

**这不是设备的差别，是平台的差别**：M4 上（见
`tools/oracle/minicpm5_moe/validation.md#release-results-on-5ad83f5`）CPU 路径与
常驻 Vulkan **都**选 130063，参考也选 130063 ⇒ 三个一致。本机上是「常驻 Vulkan 跟
参考一致，CPU 跟参考不一致」。

**为什么不是并发或不确定性**：1 / 2 / 4 / 8 / 16 / 20 线程跑同一条 raw 样例，
四个 ID 完全一样 ⇒ 是算术，不是竞态。

**差多少**：两个候选在 CPU 侧只差 **0.0708** logit（常驻 Vulkan 侧差 0.0654），
而参考自己把 130063 拉前了 0.7536（对着共同并列规则的诊断参考是 0.9052）⇒
两边都没有「明确分开前两名」，但门禁的并列带只有 `0.001 × peak` ≈ 0.013 ⇒ 判不过。
与参考的距离没变（RMSE 0.322864，M4 的 CPU 跑是 0.304931；余弦 0.987986 对
0.991551）⇒ **分布一样近，只是这个近并列的决策翻了**。

**要做什么**：
① 用仓库现成的 `--dump-hidden --stable-router-ties` 逐层对比（`--features parity-trace`
+ `RMI_GPU_DISPATCH_TRACE=2`）：定位 CPU 路径从第几层开始与参考分叉，以及分叉点是
**路由的近并列**（选中的专家集合变了）还是**投影的数值漂移**（专家集合没变、输出变了）；
② 若①给出的是路由近并列 ⇒ 与 TODO-130 一起看：并列带的口径要不要同时看**两侧**的
margin（现在只看参考侧的），以及并列规则要不要在两个平台之间统一；
③ 若①给出的是数值漂移 ⇒ 查 aarch64 的量化 dot（Q4_K/Q5_K 的 NEON kernel）与
M4 上的编译差异 —— 仓库已经记过同类问题（TODO-025：「同一个函数在不同主机上含义不同」）；
④ 修不了就在 `docs/develop/SUPPORTED_MODELS.md` 的 MiniCPM5 行限制列里写明
「aarch64/Linux 上 CPU 路径在近并列处可能与设备路径选到不同的 token」。

**触发时机**：下一次在 aarch64 或 x86 上重跑 MiniCPM5 的 oracle 矩阵时。
---

### TODO-133: Qwen-Drive 的设备路径还差「常驻 planner 图」与感知侧的三个算子

**怎么发现的**（2026-12-18，给 Qwen-Drive-1.0-4B 接 GPU 时逐段核对）：把官方
WOD-E2E demo 场景跑起来后，设备路径一段一段补齐，剩下的是主机上的算子。

| 段 | 设备状态 |
| --- | --- |
| VLM 解码器（`qwen35`） | ✅ 常驻设备图：`scope=resident_hybrid_decoder backend=Vulkan` |
| planner 的 32 层线性投影 | ✅ 投影级 offload：`scope=linear backend=Vulkan rows=50`（单场景 1340 次） |
| planner 的 attention（joint scene/self KV） | ✅ 设备 attention（`AttentionRuntime`），全可见掩码 + `scale=1/√head_dim` |
| planner 的 waypoint mRoPE / RMSNorm / adaLN 融合 | ❌ 纯 CPU，无设备 kernel |
| CLIP 视觉塔（mmproj） | ✅ 已有设备路径（注意力 + 投影，`RMI_VISION_DEVICE_ATTENTION` / `RMI_VISION_DEVICE_MATMUL`，**默认关**；见 TODO-058 第 1 步之三：独显上 vision 阶段 81.2 s → 26.9 s） |
| perception 的 `grid_sample_bilinear` / `voxel_pool_depth` / `ms_deform_attn` | ❌ 无设备 kernel |

**实测**（本机：NVIDIA 机器 / aarch64，20 核，121 GiB 统一内存，驱动 580.173.02；
官方 demo 单场景，三视角 × 四帧，50 点轨迹，`--num-steps 10`）：

| 配置 | 墙钟 | 用户 CPU | vision | prefill | planner |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全 CPU | 16m56.2s | 10594 s | 85.3s | 761.2s | 166.7s |
| 仅 VLM 上设备 | 10m15.9s | 1388 s | — | — | 164.1s |
| VLM + planner 投影上设备 | 9m43.6s | 918 s | — | — | 132.1s |
| VLM + planner 投影 + attention 上设备 | 7m34.4s | 791 s | 83.6s | 360.4s | 7.6s |
| **＋ BF16 投影走并行补偿路径** | **3m15.0s** | 778 s | 83.4s | **100.8s** | 9.4s |
| **＋ CLIP 塔上设备**（注意力 + 投影，默认关） | **2m14.9s** | **45 s** | **26.9s** | 100.1s | 6.5s |

⇒ 端到端 **5.22×**（vs 全 CPU）；**再把 CLIP 塔上设备 ⇒ 7.5×**（16m56.2s → 2m14.9s，
其中 vision 阶段 83.4 s → 26.9 s）。两笔最大的：planner 的 attention 上设备（planner
阶段 166.7s → 7.6s，标量 kernel 要为每个 query、每个 head 走一遍整个 scene KV）；
**共享的 BF16 matmul 路径**（prefill 360.4s → 100.8s，见下）；**塔的注意力 + 投影上设备**
（vision 阶段 81.2 s → 26.9 s，见 TODO-058 第 1 步之三的逐段归因）。

**要做什么**（按收益排序）：
① **planner 常驻设备图**：现在每个投影、每个 attention 各付一次 fence（本机约
   2.5 ms），joint scene/self 的 key set 也要为每层每步重新上传；把 32 层录进
   一条 command buffer、把 scene KV 常驻显存，能再省下这一段；
② **planner 的 mRoPE / RMSNorm / adaLN 融合**上设备——三轴 waypoint mRoPE 不是
   文本塔那套四轴 interleaved，要新写 kernel；
③ **感知侧的三个自定义算子**上设备——这是感知路径能上设备的前提（官方 CPU 口径
   22,886 s / 15.4 GiB RSS，没有设备 kernel 就没法谈端到端 parity）；
④ **HTTP 入口**：Qwen-Drive 目前只有 CLI，`src/app/server/mod.rs` 直接拒绝
   `--planner` / `--perception`，要按能力命名补一条路由；
⑤ **CLIP 视觉塔的设备路径（并入 TODO-058）**：**已接线**（`RMI_VISION_DEVICE_ATTENTION` /
   `RMI_VISION_DEVICE_MATMUL`，默认关）；本机（NVIDIA 机器）实测 vision 阶段
   81.2 s → **26.9 s**（3.02×），整条路径 3m09.6 s → 2m14.9 s ⇒ 剩下的是逐模型 oracle
   与铺开（见 TODO-058 第 1 步之三）。

**prefill 的真根因在共享的 BF16 matmul 路径**（不是 Qwen-Drive 自己的问题）：

- 这个 VLM 的权重是 BF16，且模型用的是 llama.cpp 的 **BF16 激活 + 标量累加
  契约**（`BF16Kernel::with_bf16_input` → `ActivationMode::ScalarReference`）：
  激活先舍入到 BF16，乘积在 F32 里**精确**，和用 **F64 累加**后一次性舍入。
  设备要跟它逐位一致，就不能用普通的 F32 累加（差 ~1 ULP），得带**补偿**。
- 设备侧原来把这个契约落在 shader 的**串行补偿路径**上（`reduction_lanes = 1`）：
  一个线程算一个输出元素、逐列串行、权重访存完全不合并、也没有 batch 复用 ⇒
  64 行 chunk 的每层投影要 57~85 ms，整个 prefill 的权重流量 = 矩阵大小 ×
  token 行数（本机 FFN 一次 94 MB × 64 ≈ 6 GB）⇒ 实际是**带宽受限**，不是算力
  受限。
- 现在改成**并行补偿路径**：4 lane（NEON）/ 8 lane（AVX2，与主机 kernel 的 FMA
  流同数），每个 lane 用补偿对累加自己的列，再把各 lane 的补偿对合并；四行
  token 共享一次权重读取（`batch_rows = 4`）。权重流量降 4 倍、访存变合并 ⇒
  每层投影快 3.6~4.9×（FFN gate+up：84.9ms → 24.3ms）。
- **数值不变**：补偿对保证求和仍是正确舍入 ⇒ 设备输出与改前**逐字节一致**
  （真实场景跑测 `max_abs_diff = 0`），设备↔CPU 的 BF16 检查也是**逐位**一致
  （`max_abs = 0`）。这是硬约束：`compute::linear` 的
  `rounded_bf16_prepared_linear_matches_cpu_with_tails` 钉的就是它。
- **踩过的坑**：补偿的两个字必须 `precise`，否则编译器可以重结合/收缩补偿算术，
  结果就与主机差 1 ULP——症状是「快路径跑得飞快但对拍差 1 ULP」。

⇒ 剩下的空间在**访存**：现在每层投影仍要把激活按输出行重读一遍（FFN 一次
6 GB 的 L2 流量），要再快需要**分块 matmul**（把输入行搬进 shared memory 再算
多个输出行），这是共享路径的独立立项。

**顺带更正一个曾经的误判**：prefill 慢**不是** SSM 递归层造成的。逐段量过：
SSM dispatch（`qwen35_recurrent_ssm.comp`，32 个 workgroup 串行扫 64 行）一个
64 行 chunk 只要 **7.5 ms**，24 层合计 180 ms，相对 360 s 的 prefill 可以忽略。
真正的量级差在权重投影上——**先量每一段的耗时，再下结论**。

**数值提醒**：设备路径与 CPU 路径不是逐位一致（BF16 累加顺序、attention 归约
不同），本机实测轨迹最大绝对差 0.0403 m / 量程 6.4 m，其中几乎全部来自 VLM 常驻
图，planner 的设备 kernel 贡献 ~0.001 m ⇒ **CPU 路径仍是位级参考**，设备路径按
容差验收。

**关联**：`src/models/qwen_drive/weights.rs`、`src/models/qwen_drive/planning.rs`、
`src/models/qwen_drive/perception/ops.rs`、`src/vulkan/qwen_drive.rs`、
`src/vulkan/qwen35.rs`、`src/vulkan/ops.rs`、`shaders/glsl/bf16_matmul.comp`、
`src/app/qwen_drive.rs`、`src/app/cli/types.rs`、`tools/oracle/qwen_drive/README.md`、
TODO-058。

### TODO-134: nanbeige 的设备端路径已接线，剩独显上的性能复测

**现状**（2026-12-19）：设备路径**已实现并在本机核显上验过**。CPU 路径依旧不需要新代码 ——
4.2 与 4.3 共用 `src/models/llama/trunk/` 的同一套实现，差别只在 metadata（`rope.freq_base`、
`context_length`）。仓库的 Vulkan 侧原本只覆盖 `llama` 的 dense 形态（`src/vulkan/dense.rs`），
没有「物理权重在多个 loop 间复用、但每个 loop 有独立 KV 槽、轮间还要插一次 RMSNorm」这套机制。

**已经做到的**（`src/vulkan/dense.rs` + `src/models/llama/trunk/dense.rs`）：

1. **循环展开**：`DenseShape` 现在有 `n_layer`（逻辑层，拥有 KV 槽）与 `n_physical_layer`
   （物理权重组）两个数。nanbeige 是 22 组物理权重跑 44 个逻辑层 ⇒ 权重**只上传一次**，
   两个 loop 复用同一份绑定（`src/vulkan/dense.rs` 的 `build()` 只按物理层建
   `LayerBindings`）。
2. **逐 loop 的 KV 槽**：arena 的 KV 区按 `n_layer`（44）切，注意力读写用的
   `layer_index` 是**逻辑层号** ⇒ 每个逻辑层一份 K/V（Nanbeige4.3 的 F16 KV 是
   176 KiB/token）。
3. **轮间 RMSNorm**：`loop_final_norm` 为真时，在每个 loop 末尾（最后一个 loop 除外），
   设备上对残差流做一次**原地** RMSNorm（用 `output_norm` 权重），下一轮读到的就是
   归一化后的残差。原地安全：`rms_norm.comp` 的第二阶段每个 lane 读一个元素、写同一个
   元素，跨 lane 无依赖。
4. **CPU 参考不动**：CPU 的 dense 路径仍然只认「一层一组权重」，所以 nanbeige 在 CPU 上
   走原来的通用路径（`forward_one_token` / `forward_chunk_batched_real`），那条路径是
   与上游逐位对上的。设备路径新增的 `eligible_device()` 只放宽**设备**侧。

**验收结果**（2026-12-19，Intel Meteor Lake 核显 ANV，Nanbeige4.3-3B Q8_0，F16 KV，
`tests/nanbeige_device.rs` + `examples/vk_model_check nanbeige`）：

| 对照 | 最差相对 L2 |
| --- | --- |
| 设备 vs host | **8.2e-2**（37 token prompt + 32 步 greedy；prefill 5.1e-2） |
| **host 自己的 F32 KV vs F16 KV** | **5.2e-2**（同一 fixture） |

⇒ 设备离 host 的距离，和 host 自己两种 KV 格式之间的距离同量级：设备站在 F16 舍入的
另一侧，不是算错了。**门限 12%**（相对 L2 与 scaled max 同时卡），**功能门限是
top-1 token 相同**（32 步 greedy 全部相同）。KV cache 对照 3.4e-2。

**不依赖真模型的回归**（`src/models/llama/trunk/compute_tests.rs` 的
`nanbeige_loop_device_matches_cpu`）：合成的 2 物理层 × 2 loop = 4 逻辑层 fixture，
CPU 与设备各跑一遍 prefill + 8 步 greedy。这条测试**有牙**：三种改坏都能被抓到 ——
① 去掉轮间 RMSNorm；② 让 KV 槽跟着物理层走（第二轮覆盖第一轮）；③ 让所有逻辑层都读
第一组权重。测的是接线本身，不用 3B 的 GGUF 也能跑。

**性能**：核显上**设备比 CPU 慢**（batch=1：prompt 2.93 vs 5.36 tok/s，decode 2.74 vs
4.92 tok/s，wall 24.3 s vs 13.4 s，-81%）。这与仓库既有口径一致（核显上设备路径跑不过
CPU），nanbeige 还多一层不利因素：权重每个 token 要读两遍（两个 loop）。

**还差什么**：

1. **独显上复测**：核显只验了「跑得对」，没验「跑得快」。要记的是独显上的交替基准
   （`vk_model_check nanbeige --benchmark`）与设备缓冲峰值（核显上是 4.08 GB：3.3 GB
   权重 + arena）。
2. **长上下文的显存**：arena 的 KV 区按 `n_layer × capacity` 切，32k 上下文在 F32 尺寸的
   区里要 11.5 GB ⇒ 设备路径在长上下文上会顶到显存墙，要记清楚适用区间。

**关联**：`src/vulkan/dense.rs`、`src/models/llama/trunk/dense.rs`、
`src/models/llama/trunk/weights.rs::layer_loop_config`、
`src/models/llama/trunk/compute_tests.rs::nanbeige_loop_device_matches_cpu`、
`tests/nanbeige_device.rs`、`examples/vk_model_check.rs`、`docs/usage/llama.md` §3.1。

### TODO-135: EdgeIn-Omni-2B 在 M4 上持续实时全双工

[PR #420](https://github.com/Liyulingyue/rust-model-inference/pull/420) 的
[分段实测](../../tools/oracle/edgeinstant/streaming.md)和[逐次记录](../../tools/oracle/edgeinstant/streaming-m4.json)
以 `4827aa35` 为基线。M4 16 GiB、4 线程、F16 KV，以下按优先顺序推进。

- [ ] **监听**。完整 release 关闭跟踪后，BF16、Q8_0 串行监听中位数分别为
      685、843 毫秒，预热后的 24 窗各自全部超时。分测音频塔卷积、双向注意力和
      Thinker 前 8 层的投影，评估把音频特征和状态头输入留在设备上，减少每窗
      819,232 字节的回读。滑窗移动后保留完整双向上下文，验证跨窗复用的正确性。
- [ ] **语音合成**。固定条件生成 7 帧共 560 毫秒音频，Vulkan 用时 5.43 秒，
      同期 MPS 用时 4.70 秒。分别测 Talker、残差码本预测、流式 codec 的提交和等待，
      评估合并帧内调度、复用中间缓冲，并对照 Auto 的 CPU 合成路径。
- [ ] **并发调度**。Q8_0 严格 Vulkan 两轮都报麦克风队列满，Auto 播放 0.96 秒
      累计停顿 235～1040 毫秒。按录放截止时间安排设备任务，检查积压期间的插话、
      取消、播放确认和重答。手动模式逐帧返回状态，自动模式另报合并数与漏检情况。
- [ ] **话轮判断**。追踪从语音结束到动作返回的各段排队时间。尝试复用未变化的
      对话前缀和媒体特征，核对三个位置的隐藏状态。30 帧自动回放只有 7 次状态读取，
      从采集开始到返回 `listen` 用了 10.14 秒。
- [ ] **新对话首段**。Q8_0 Auto 从提交到首段 PCM 等待 10.65～12.87 秒。
      拆分首次设备初始化、权重上传、预填充和首帧合成，评估预热与跨会话共享只读权重，
      同时记录峰值内存，验证新回答不会继承上次的 KV 和递归状态。单列朗读静音前缀命中。

**验收**。按[复现步骤](../../tools/oracle/edgeinstant/README.md)在同机相近负载下交替跑
原版 MPS 和 Rust，分开记录冷启动与预热后的中位数、P95 和超时次数。用
`duplex_clock.py` 复测 BF16、Q8_0 的 Auto 与严格 Vulkan，再用长对话和真实音频设备
检查持续录放。目标为每 160 毫秒收到监听状态、每 80 毫秒供给一帧音频，零预缓冲下
无停顿、无队列溢出，打断后历史只包含已确认播放的文字。

每项改动复跑 CPU、Auto、Vulkan 和两种 KV 的对齐。固定条件核对码本、EOS、播放位置与
波形，允许有损加速算子按误差验收。另查 Q8_0 加 F32 KV 对官方浮点参考的最大绝对差
0.02429 超过 0.02，以及 Q8_0 Vulkan 独立朗读多出一帧的问题，保留原阈值。

### TODO-136: 波形输出模型的量化档验收协议 —— ASR 回读已落地，剩语料矩阵 / 客观指标 / 盲评 / 门槛

**状态**（2026-12-21 自 TODO-004 结案时带出；同日补上第一块实现）：Breeze 的量化档位轴已结案
（COMPLETED_NOTES §4.44 / §4.48 / §4.49 / §4.50 / §4.51），但它暴露的**方法论缺口**是跨模型的，
必须单独立项。2026-12-21 已落第一块：ASR 回读工具 + 七档实测表（§4.52）。

**缺口在哪一层**：文本 LM 侧**不缺判据**——仓库对上游有逐位 / 数值容差口径
（`tests/inference_parity.rs`、各模型 oracle），ArkTTS 也有按格式分档的容差
（`docs/usage/arktts.md`）。缺的是**波形输出模型（TTS 家族）的「档位之间怎么排」**：
输出是波形，而现有读数（帧数、RMS、尾部能量）**不是保真的单调读数**。

**问题**（Breeze 作为 worked example）：§4.50 用同机同日同二进制的单 prompt（"你好。"）单 seed
实测，给出的读数是：Q6_K（6-bit、每次 matmul 比 Q4_0 准 3.5 倍）比 Q4_0（4-bit）更脏；
帧数 29 / 26 / 45 / 50 跨档乱序。原因不是 bug（运行时逐项验证正确），而是
**AR + flow-matching 的输出对量化扰动是混沌响应**：首步 token 各档一致，之后 1–3 步内分叉，
分叉后的 utterance 等于另一次抽样。§4.51 的人耳试听进一步确认「劣化的是实现、不是内容」
（各档都还能听出是「你好」）。

**为什么不能就此收工**：Breeze 的档位推荐（Q8_0 / Q8_MIXED / Q4_MIXED）目前只有**单样本**
支撑；下一个 TTS 模型（或下一个量化格式）会原样再踩一遍——「帧数最近就是保真最好」这个反直觉
读数已被 §4.46 教训过一次。

**要做什么**：

1. **语料矩阵**：≥5 条 prompt（覆盖不同长度 / 标点 / 纯数字）× ≥3 个 seed × 各量化档，
   产物按 `<tier>/<prompt-id>/<seed>.wav` 组织。这是下面所有读数的前提——**单 prompt 的 CER
   没有分辨力**（两字参考错一字即 0.5）。
2. **读数**（按「先自动化、后人」排序）：
   - **ASR 回读 CER + 词间静音 gap + 语音跨度**：**已落地**——
     `tools/oracle/breeze/asr_tier_check.py`（numpy + scipy；用法与三个陷阱见
     `tools/oracle/breeze/README.md`）。七档实测（§4.52）：**CER 全 0**（内容保真机器
     可复现确认）、**Q6_K 的 gap = 2.88s**（句末爆音被自动抓到：两字相隔 2.9s）、
     **QK_MIXED 的 span = 1.68s**（连续噪声被读成一整段语音，BF16 只有 0.46s）。
     三个陷阱已写进工具：24k→16k 是 **1.5 倍**（按 3 抽取 ⇒ 音频快一倍 ⇒ ASR 返回
     **空**）、识别器必须 **BF16**（仓库里也有 q4_1/q5_k/q6_k 版）、单 prompt 的 CER
     没有分辨力；
   - **客观相似度（以 BF16 档为参考）**：复用仓库既有的
     `tools/oracle/nemotron_reuse/quality.py`（**PESQ + STOI**，已带阈值
     `pesq=0.05 / stoi=0.005`），量「这一档相对基线劣化了多少」。**不要另造指标**——
     仓库已经有现成且校准过的语音质量口径（旁证：YuE2 的 Q8_0/Q4_0 毁掉 NAR 音频流，
     那一课正是靠客观指标而非试听定性的）；
   - **波形尾部能量占比**：句末爆音（Q4_0 的那种）在 ASR 的 gap 上**不显形**，需要波形
     这一维补上——单一指标不够，gap（断裂）/ span（连续性）/ 尾部能量（爆音）三者互补；
   - **AR token 序列一致率**：与 BF16 基线比最长公共前缀。**目前没有导出接口**——§4.50
     只能 dump lm_head logits，TTS 侧还需要能导出采样出的 code 序列；
3. **盲评 A/B**：顺序随机化、隐藏档位标签，≥3 名评分者，至少 MOS-CRQ + 偏好对；
4. **口径落地**：把协议与阈值写进 `docs/usage/`（各 TTS 的量化档表）与
   `tools/converter/README.md`；此后新增量化档一律按协议验收。**推广面不止 Breeze**——
   其他 TTS 的档位表目前仍在用帧数 / 试听这类读数。

**现状与边界**：Breeze 现有可用档仍是 **Q8_0 / Q8_MIXED / Q4_MIXED**；Q6_K 与
QK_MIXED 的转换器能力保留但不作部署档（§4.50）。本条不改变任何现有结论，只补
「怎么可复核地判定一个量化档」。

---

### TODO-138: 视觉塔的设备路径**逐次不可复现** —— 根因已找到并修掉，剩「把可复现性做成门」

**状态**（2026-12-21 接手 PR #433 的独显复核时撞上；2026-12-22 **根因定位并修掉**）：
塔的设备路径（注意力 + 投影都上设备）**不是逐次可复现的**。同一次二进制、同一个输入、
同一组开关，两次跑测的规划轨迹差 **0.043 m / 量程 6.4 m（0.67%）**；而**同一个场景的 CPU 塔
基线连跑 5 次逐字节相同**（`max_abs_diff = 0`）⇒ 不在 CPU 侧，在设备侧。

**根因（已修，见 COMPLETED_NOTES §4.66）**：**host 读设备写的映射内存读得比写入落地还早**。
Vulkan 的 fence 只保证**执行顺序**；设备写的值要**对 host 可见**需要一条
`SHADER_WRITE → HOST_READ` 的边。仓库在 `submit_read_f32` 里早就带着这条边（注释写着
「The fence orders execution, but shader writes must also become visible to the host」），
**缺的是注意力的读回与投影的读回**。改法：新增 `VulkanContext::host_read_barrier`，在
注意力、投影组、conv3d、F16 tiled matmul 的读回提交里补上。

**判据（这次的关键）**：**同一个输出区读两遍读数不同** ⇒ 是 host 侧读早了，不是设备算错。
这条判据把「kernel 有竞态」的猜想（多 warp 变体坏、单 warp 变体不坏）排除了 —— 那只是**时序**
（换 kernel 就换了速度，竞态窗口跟着变）。排查里的死路都记在 §4.66。

**复现**：`src/models/qwen35/vision/mod.rs` 的
`qwen35_vision_device_frame_sequence_repeats`（`#[ignore]`，要 `RMI_QWEN35_MMPROJ` 与一块
硬件 Vulkan 设备）：12 帧（两种尺寸交替）编码两遍，比较同一帧的两遍输出。

| 配置 | 改前 | 改后 |
| --- | --- | --- |
| 只搬注意力 | 12 帧全部逐位相同 ✓ | ✓ |
| 只搬投影 | 12 帧全部逐位相同 ✓ | ✓ |
| 两者都搬 | **大帧**（2304 patch）在第二遍与第一遍不同（实测 1474521/1474560 个值不同，max\|d\| 3.5e-2 ~ 1.4） | **8/8 连跑逐位相同** ✓ |

⇒ 改前的触发条件是「帧大小变化」+「两个机制同时开」，复现率随**时序**变（加
`RMI_GPU_TRACE_MATMUL=1` 后 6/6 必现，不加约 1/3）⇒ 与「读早了」一致。

**修完之后的读数**：device 模式 8/8 连跑逐位相同 ✓；attention / matmul / cpu 模式各 3/3 ✓；
塔级 device-vs-CPU 的**相对 L2 仍是 1.728701e-3（没变）** ✓；CPU 塔逐字节不变 ✓。

**为什么现在还要紧**：塔的设备路径虽然默认关着，但「**同一张图两次算出来不一样**」是铺开的
前置条件里最硬的一条 —— 铺开意味着这条路径要接管 ≥12 个共用这座塔的模型的图像输出，而它们的
oracle 是**逐位对拍** ⇒ **不可复现的路径过不了逐位对拍**。

**要做什么**：

1. **把可复现性做成门**：塔的设备路径每次铺开前要连跑 N 次（同一输入）并要求**逐位相同**。
   现有的 `qwen35_vision_device_f16_difference` 只比「设备 vs CPU」一次，**比不出这种漂移**
   （设备侧两次结果不同这件事，只有「同输入跑两遍」才看得出来）。
2. **~~扫一遍别的读回点~~ —— 已扫完**（2026-12-22）：这条 `SHADER_WRITE → HOST_READ` 的边
   现在补在**所有「提交完就把映射内存读回 host」的地方**上，共 30 余处：注意力与投影
   （塔）、Qwen4 的注意力/词表投影/专家/合流、Qwen3.5 的常驻图（捕获、MTP 输出、
   conv/ssm 状态、逐行 logits、KV delta）、dense 的 logits 与 KV delta、Dory 的 logits、
   MiniCPM5-MoE 的路由状态与 logits、ArkTTS、Audio8、Sophon、Z-Image、Tessera、
   Unlimited-OCR、Hunyuan、Nemotron-H、Timestral、Yue2、Qwen4-HC、Expert-Window，
   以及 `zimage_probe` 的五处读回。边是 `TokenCommands::host_reads_arena()` ——
   **调用方在提交前说一句「我要读了」**，不用去摸命令缓冲。
   ⇒ 扫描脚本的口径：**写那个区域的提交里必须带着这条边**；仓库里现在没有例外
   （`read_f32_region` 的映射分支读的是**上一次**提交的结果，那次提交自己带着边 ✓）。
   ⇒ **口径本身也被修正过一次**：原先按「读回点前面有 submit」找，漏掉了
   `record_group_matmul` —— 它的提交藏在 helper 内部、区域返回给调用方去读 ⇒
   按写入方找才对（这条是被 Wan21 的分支撞出来的）。
3. **这条结案之前不铺开**（两个开关保持默认关），并把「同一输入跑两遍」加进铺开前的检查表。

**关联**：`src/models/qwen35/vision/mod.rs`（复现测试）、`src/vulkan/ops.rs`
（`AttentionRuntime::forward_tile` 与投影读回）、`src/vulkan.rs`（`host_read_barrier`）、
TODO-058、COMPLETED_NOTES §4.56 / **§4.65** / **§4.66**。
### TODO-139: 设备 session 的容量只能换、不能长 —— 换 session 时搬不动设备行

**状态**：⚠️ 已知缺口，未排期。（2026-12-22 由 JEV 设备路径的 prefix 共享带出）

**现象**：JEV 多问题在设备上共享 prefix（COMPLETED_NOTES §4.67）时，若后一题比前一题
长出整块（session 的容量不够），那一 pass 只能**整段重新 prefill**：`PassForwards` 的扩容
分支会另起一个更大的 session，再把旧 session 的行拷进去，而
`Qwen3Session::restore_kv_prefix` 是**主机操作**（`require_host_kv()`：设备行只有设备前向
写得动）⇒ 设备上拷不过去 ⇒ 那一 pass 从空缓存开始（正确，但慢一个数量级）。

**为什么这不是「设备不能增长」**：设备 session **能**原地增长 ——
`DenseVulkanSession::reserve_dense_rows` 会按新的行数重建自己，把 K/V 拷过去并把
`commit_state` 一起搬走（`src/vulkan/dense.rs`）⇒ **它自己的行在增长后还在**。缺的是
**session 层面的「长大」入口**：

- `Qwen3Session` 的 `capacity` 在构造时定死（`capacity == 0 || capacity > n_ctx` 即报错），
  没有 `grow`；
- 主机影子 `KvState` 的容量也是构造时定死的，且**没有 in-place grow**（只有 `truncate`）
  ⇒ 主机上只能「新 session + 拷行」（今天 CPU 路径走的就是这条）；
- 设备路径上主机影子只是账本（`seq_len` / arch / format），设备前向不写它 ⇒ 设备上
  「换账本」即可，行不用动。

**要做什么**（按代价从低到高）：

1. **JEV 侧：先量出最长的 prompt，一次把 session 开够** ⇒ 根本不增长 ⇒ 边界消失。
   代价：所有 prompt 要先渲染出来（token id 都在内存里，量级可忽略），内存按最长题算。
2. **session 侧：给 `Qwen3Session` 加 `grow(new_capacity)`** ——
   - 设备：`gpu.reserve_rows(model, new_capacity)`（行随 session 一起搬过去）+ 换主机影子；
   - 主机：要么给 `KvState` 加 in-place grow（把行拷进更大的 buffer），要么沿用
     「新 session + `restore_kv_prefix`」；
   ⇒ 之后 JEV 的扩容分支在设备上也不用整段 prefill。
3. **通用版：设备 → 设备的行拷贝**（把 A 的 [0, n) 行搬进 B）—— 比 1/2 通用得多
   （HTTP 多会话、prefill 续算、跨请求复用都缺它），但也最贵：需要一条 copy-region 的
   命令缓冲入口，且**只能搬同一个 token 序列算出来的行**（否则逐位契约不成立）。

**验收**：设备上「扩容后继续从公共前缀前向」的 logits 与整段前向**逐位相同**（形状照
`models::qwen3::trunk::session::vulkan_tests::a_rewound_session_scores_the_same_bits_as_a_whole_prompt`）；
JEV 题长递增的场景在设备上不再出现整段 prefill（读每题的 `prefill_ms`）。

**关联**：`src/models/qwen3/trunk/session.rs`（`restore_kv_prefix` / `truncate_kv` /
`capacity`）、`src/vulkan/dense.rs`（`reserve_dense_rows` / `truncate`）、
`src/core/scratchpad.rs`（`KvState`）、`src/app/jev/single/qwen3.rs`（`PassForwards` 的
扩容分支）、COMPLETED_NOTES §4.67、TODO-063（JEV 的完整设备路径）。

### TODO-140: #420 的 `default_top_k()` 会把采样能力重新分成两个答案

**状态**：✅ 已消解（2026-12-29）。**那件事没有发生**：#420 已 closed，它的
`default_top_k()` 从未进过树；而且 TODO 要的形状**早就在树里**。剩下的是给它钉一道
门，让它不能悄悄回来。

**当初的现象**（2026-12-22 第二轮审阅 #420 时带出）：#438 已把 `TextRuntime` 的采样
能力收成**一个**入口 `ranked_sampling() -> RankedSampling`（`src/ops/
generation_runtime.rs`）——「这个 runtime 支不支持 per-request top_k」与「它的
top_k 默认值是多少」本该是同一个答案。#420 在同一个 trait 上**另加**了
`fn default_top_k(&self) -> usize`（EdgeInstant 覆写为 0 = 不截断分布）。

**为什么危险**：`git merge-tree --write-tree origin/main pr-420` 显示
`src/ops/generation_runtime.rs` **能自动合并、无文本冲突** ⇒ 合进去之后，trait 上会同时
存在「top_k 能力」与「top_k 默认值」两个答案，HTTP 一处用前者定档位、另一处用后者
定值 ⇒ 这正是 TODO-126 刚清掉的漂移，会**静默**回来（没有编译错误，也没有测试变红）。

**现在的状态**（逐条核实，2026-12-29）：

* **#420 已 closed**（`pr_state.py 420` ⇒ `"state": "closed"`），它的那套代码从未合入；
* `grep -rn "default_top_k" src/` ⇒ **空** ⇒ trait 上从没有过第二个答案；
* **TODO 要的形状已经在树里**：`RankedSampling { top_k: Option<usize>, top_p:
  Option<f64>, seed: bool }`（`src/ops/generation_runtime.rs:55`）——「支不支持
  per-request top_k」与「它自己的 top_k 默认值」是**同一个字段**的两种读法
  （`Some(0)` = 接受覆盖且默认不截断；`None` = 不接受覆盖）；
* **一个能力值决定三处**：CLI 的 `apply_ranked_sampling`
  （`src/app/text/template_cli.rs`）、HTTP 的 `sampling_support`
  （`src/app/server/api.rs:441`）、音频聊天路径（`src/app/server/audio_chat.rs:620`）
  —— 三处都只读 `ranked_sampling()`（或它的 `ranked`）。

**F8 / F9 / F10 / F11 的现状**：

* **F8**（把默认值并回同一个结构、删掉 `default_top_k()`）⇒ **已经是这个形状**，无需
  再做；
* **F9**（分支基点落后 main ⇒ rebase）⇒ #420 已 closed，moot；
* **F10**（三处 dead-code 收进 test 模块或写明接线计划）⇒ **三处都已是生产代码**：
  `new_with_prepared_lowbit_device` 在 `minicpm5_moe/session.rs:516` 与
  `vulkan/ops.rs:23571` 都是**生产调用**；`processed_tokens` 被
  `ace_music/speculative.rs:287` 调用；`TextTurn` 的 `role` / `text` / `calls` /
  `call_id` 四个字段被 `minicpm5_moe/tool_xml.rs` 的工具调用渲染**全部读到**；
* **F11**（`/v1/jev/image` 在 EdgeInstant 不带 mmproj 时的文案要提「需要 mmproj」）⇒
  **已在**：`src/app/server/api.rs:1842` 报「EdgeInstant media requires --mmproj」。

**钉住**（新增 `the_sampling_capability_has_one_answer`，
`src/ops/generation_runtime.rs`）：读**源码**——

* trait `TextRuntime` 的声明里**不得**有第二个带 `top_k` 的成员（`fn ... top_k ...`）；
* 整棵 `src/` 里**不得**出现 `default_top_k` 这个名字（针脚在运行时拼出来，免得这条
  测试匹配自己；注释行不算）。

两半都**验过会红**：往 trait 里加 `fn default_top_k(&self) -> usize` ⇒ 红；在别的
文件里加同名自由函数 ⇒ 红（同名 trait 方法在别的 impl 上根本编译不过 ⇒ 已经是更强的
保证，但自由函数能编译，所以要查）。

⇒ 「这条会不会悄悄回来」从此不是靠人记得，而是有门。

**关联**：#438（TODO-126 的 `ranked_sampling()` 契约）、#420（已 closed）、
`src/ops/generation_runtime.rs`（trait 与 `RankedSampling`）、
`src/app/text/template_cli.rs`（CLI 那一侧）、
`src/app/server/api.rs`（HTTP 的档位）、
`src/app/cli/validate.rs`（`validate_cli_options_with_sampling`）。
### TODO-141: Wan2.1 默认档（832×480 / 81 帧 / 50 步）的 CFG 两次前向是串行的

**状态**：⚠️ 已知缺口，未排期。（2026-12-23 在 NVIDIA 机器上探测默认档时带出）

**现象**：默认档（`Options::default()`：832×480、81 帧、50 步、CFG 5）在这台机器上**跑得通**
（实测：1 步墙钟 20:23、峰值 RSS 13.1 GiB、设备注意力分块、不 OOM），但**50 步要约 10.6 小时**。
时间几乎全在 DiT：81 帧那档一步的 DiT 是 755.83 s（32 760 个 token），VAE 解码 464.34 s。

**为什么值得做**：采样器把 **cond 分支和 uncond 分支串行跑成两次完整前向**
（`src/models/diffusion/wan21/dit.rs` 的 `Run::predict` 里 `for (b, flow) in flows.iter_mut().enumerate()`，
每个分支 30 个 block）⇒ 每步的设备工作量是必要量的两倍。**把两个分支拼成一次前向**
（batch 维）⇒ 理论上接近 **2×**，默认档从 10.6 小时降到 6 小时上下。

**要做什么**：

1. 先量清楚两个分支能不能真的批：注意力是逐 batch 独立的 ⇒ **逐位相同**；投影与 RoPE
   也要按 batch 切 ⇒ 共享层（`src/compute/linear.rs` / `src/ops/nn.rs`）要能吃 batch 维。
2. 批处理会动共享层 ⇒ 门禁按老规矩来：**全量 lib 测试 + 44 个 Vulkan 测试（串行）**，
   改前改后失败集合必须逐项一致；Wan 的成片**逐位不变**（MP4 的 SHA-256 相同）。
3. 如果共享层吃不了 batch 维，退一步：**只在 Wan 的 DiT 里把两个分支的 token 拼成一行**
   （self-attention 跨分支会串 ⇒ 不行）⇒ 那就只剩「两个分支的投影批成一次」这一小步，
   收益看测量结果再定。

**实测数据**（NVIDIA 机器，832×480，Q4_K，1 步，CFG 5）：

| 画布 | latent 帧 | token | 文本编码 | DiT | VAE | 墙钟 | 峰值 RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 帧 | 3 | 4 680 | 9.41 s | 68.56 s | 54.01 s | 132.84 s | 12.7 GiB |
| 21 帧 | 7 | 10 920 | 1.92 s | 146.31 s | 120.07 s | 269.31 s | 12.8 GiB |
| **81 帧（默认）** | 21 | **32 760** | 1.84 s | **755.83 s** | 464.34 s | **1 223.46 s** | 13.1 GiB |

⇒ 线程数无关（8 / 16 / 20 线程差 <2%，投影与注意力都在设备上）；strict Vulkan 比 auto 慢 2%。

**关联**：`src/models/diffusion/wan21/dit.rs`（`Run::predict`）、`src/models/diffusion/wan21/mod.rs`、
`docs/develop/WAN21.md`、报告 `tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas` 段。

### TODO-143: ACE-Music 的循环语言模型上不了设备 —— 整条歌曲路线剩下最大的一块

**状态**：⚠️ 已知缺口，未排期；**第 1 步「先量」已做**（2026-01-02：缺口是 32 次
前向，不是往返 ⇒ 先做「切 3 段」，见下），**第 2 步「循环上设备」已落地**（2026-01-02：
visit 列表 + 2 个 host 切点都在设备上跑通了，设备 55.7 ms/token vs CPU 150.2 ms/token，
**33 步的贪心 token 逐步相同**；**根因已查清**：差在共享递归层那 2e-6 的已知容差，
被循环放大成 ~1% 的 logit 差 ⇒ 设备路径默认仍关着，见下面「剩下的那一步」）。
**第 3 步「在 NVIDIA 共享内存机器上复测」已做**（2027-01-03：循环照样通、贪心 token
照样逐步相同，但**这台机器上 CPU 比设备快**（31.4 对 41.4 ms/token）⇒ 循环 LM 上
设备不划算；而且**门在第 25 步就失败**（一对 logit 差 0.468 > 容差 0.456）⇒
设备路径的数值契约**按机器不同**；顺带把 softplus 的 log 那条「要实测」答了：
F32 的 `libm_log` 与 glibc 的 `logf` 在 softplus 的取值范围上逐位相同 ⇒ 修法
不必上 F64）。
（2026-12-23 的 ACE-Music 适配阶段 9 收尾时
带出；阶段 0–9 已落地，见 #432）

**现象**：ACE-Music-V1-Flash 的语言模型是**循环**的——24 个物理层展成 32 个
逻辑 visit（8 prelude + 8 core×2 + 8 coda），每个 visit 有自己的 KV 槽与
递归状态。所以：

* `--compute vulkan` 明确拒绝（`This hybrid model does not support full-model
  Vulkan`），像别的没有设备路径的混合架构一样；
* `--compute auto` 找到设备，但**整段留在 CPU**（输出相同）。

**为什么这不是「把循环摊平就行」**（2026-01-02 更正：原文写「32 次提交加上 32 次
host↔device 的往返」，把注入数成了每个 visit 一次，多算了 16 倍）：仓库里的设备
路径是**常驻的设备图**——权重常驻显存、前向录进 command buffer。循环本身不是
障碍：SenseNova-Loop 的循环（visit 列表 over 物理层，`src/models/sensenova_loop/mod.rs`
的 `StreamRouting.plan`）已经在设备上跑。ACE 比它多的是**注入**（`inject()`：
正交注入把保留态沿写入方向的分量去掉；`src/models/ace_music/session.rs` 的
`starts_core`），而注入只在**每个 core 块的起点**发生（visit 8 与 16）⇒ **每 token
2 次**；每个 visit 内部没有别的 host 侧运算（抓取与 trace 是调试开关）。所以一个
token 的设备图要么把注入做成设备算子（**整图**，现在没有专门的 kernel），要么在
2 个注入点切开、注入留在 host（**切 3 段**：多 2 次提交、2 次往返，每次往返一行
`n_embd` = 8 KB）。

**它卡住的东西**（按影响排序）：

1. **投机解码的便宜**。契约、抓取、验证/回滚与**精确拒绝采样**都接上了
   （贪心接受下音乐阶段的 token 与普通跑**逐个相同**；拒绝采样抽出来的确实是
   目标的分布，6 万次抽样 0.5/0.3/0.2），但实测在 CPU 上**慢 1.7 倍**（同样
   50 个 token，投机的 70.1 秒、普通的 40.8 秒）——投机轮要把目标在整个草稿块
   上跑一遍（8 个草稿 = 9 行），而 CPU 从更宽的批里拿不到便宜（矩阵乘按行
   线性计价）。**投机的便宜在设备的批处理上**，所以语言模型上了设备，投机才
   值得打开（现在靠 `--song-drafter` / `"drafter": true` 手动开）。
2. **DiT 的去噪速度**。DiT 那侧是 flow-matching 的多步采样（默认 16 个区间
   ⇒ 32 次前向），现在也在 CPU 上。
3. **整首歌的时间**。解码器那头已经解决了（八帧 181 秒 → **5.7 秒**，见阶段
   7），所以剩下的时间主要在语言模型与 DiT 上。

**要做什么**：

1. **先量 —— 已量**（2026-01-02，RTX 3060 Ti，8 线程，`ACE-Music-V1-Flash-q8_0.gguf`；
   探针 `src/models/ace_music/device_probe_tests.rs`：`RMI_ACE_MUSIC_MODEL=<包>
   cargo test --profile release-fast --features vulkan --lib ace_music::device_probe_tests
   -- --ignored --nocapture`，连跑三遍；每个计时的数前面都先跑一次同形状的预热）：

   | 量的是什么 | 三遍 | 说明 |
   | --- | ---: | --- |
   | CPU 循环 decode（32 visit，现状） | 100.2 / 101.6 / 107.1 ms/token | |
   | 设备上同一主干按 24 个物理层跑一遍（不含第二次 core、不含注入） | 25.03 / 25.17 / 25.51 ms/token | 前向本身；一次 `forward_token` 自己就有 25 次提交（每条 command buffer 最多 16 个 dispatch） |
   | 一次提交（begin + submit + 等栅栏，空缓冲） | 33 / 33 / 33 µs | 另有一遍量到 110 µs（系统状态）；按 110 算，下面的结论不变 |
   | 一次注入往返（读回 8 KB → host 算 `inject` → 送回），**设备本地 arena** | 81 / 79 / 80 µs（2 次提交） | host 算 `inject` 本身 1 µs；映射 arena 上只要 1–3 µs，但稠密主干的会话用的不是它（`src/vulkan/qwen35.rs` 的 `host_routed` 为假 ⇒ `new_device_local_with_size`） |
   | 43 行 prefill：CPU 循环 / 设备 | 492–507 ms / 513–524 ms | 各预热一遍之后 |

   按「32 visit = 32/24 个前向」投影到一个 token：

   | 设计 | 比整图多付的 | 每 token | 相对整图 |
   | --- | --- | ---: | ---: |
   | 整图（注入是设备算子） | — | 33.4–34.0 ms | — |
   | **切 3 段**（2 个注入点各 1 次提交 + 1 次往返） | 2 × (33 + 80) µs ≈ 0.23 ms | 33.6–34.2 ms | **+0.7%** |
   | 每个 visit 一次提交（原文问的那种） | 32 × 33 µs ≈ 1.06 ms | 34.6–35.2 ms | +3% |
   | CPU 循环（现状） | | 100–107 ms | 慢 3.0–3.2× |

   **结论**：
   * **缺口是 32 次前向，不是往返**：往返每 token 0.16 ms（0.5%）；两种设备设计
     只差 0.7%。
   * ⇒ 先做**切 3 段**：`inject` 原样留在 host，设备图只在 2 个点断开，改动小，
     拿到整图 99% 以上的收益。整图要把注入做成设备算子（拼现有 kernel，或者新
     shader——后者受工具链约束），只多换 0.7% ⇒ 不值。
   * 设备上一个 token ≈ 34 ms，是 CPU 的 1/3。剩下的大头在设备前向本身（每层每
     token ≈ 1.05 ms，25 次提交只占其中 0.8 ms），那是 TODO-149 的事；循环只是
     把它乘上 32/24。
   * 探针**没有**量的：循环的写入投影（`compute_write`，每 token 一次
     `n_embd × n_embd`，比一层小得多）；投机解码的批处理（投机的便宜在批上，
     得另外量）。
2. **注入的落点**：按上面的数，落在 host（切 3 段）。每次往返传的是一行
   `n_embd` = 2048 个 float32 = **8 KB**（原文写 32 KB/visit，不对：`inject`
   读写的是 `hidden`，宽是 `n_embd`）。
3. **数值契约**：设备路径要保住仓库既有的**逐位一致**口径（见
   `docs/develop/GGML_PARITY_BOUNDARY.md`）。Qwen3.5 的主干在设备上已经
   有路径（`src/vulkan/qwen35.rs`），但 ACE-Music 的主干加载走 **float32
   激活**（上游口径，不是 llama.cpp 的 BF16 收窄）⇒ 设备的算子得按 float32
   契约选，不是按 llama.cpp 那套。
4. **门**：设备上的循环 LM 与 CPU 的**逐 token 相同**（用现有的
   `RMI_ACE_LOGITS_DUMP` 对拍，逐 step 比 logits 而不是只比贪心 token），
   加上整首歌的波形门（CPU 与设备各 1 × 10⁻⁴ 以内）。

### 第 2 步：循环上设备 —— 机制已通，**数还没到位**

**已落地**（2026-01-02，本分支）：

* **visit 列表就是设备会话的 plan**。设备会话本来就有「按 visit 跑」的形状
  （SenseNova-Loop 的 `StreamRouting.plan` 在用）；ACE 这边把它走通了两条路：
  * `src/vulkan/qwen35.rs` 新增 `HostCutLoop`（plan + 切点 + 两个口径开关）与
    `LoopBoundary`（host 侧的边界），会话在切点处**提交 → 把残差流读回 host →
    写回 → 续录**，和设备会话原有的「抓取」用的是同一套机制；
  * `src/models/qwen35/trunk/session.rs` 的 `HybridTrunkModel` 加了两个 Vulkan 钩子
    （`device_loop` / `loop_boundary`），`HybridSession` 把模型的边界接进前向。
* **注入留在 host**（切 3 段）：`inject()` 原样不动，CPU 与设备**共用同一份代码**
  （`AceMusicModel::apply_boundary`），每 token 2 次、每次一行 2048 个 float32。
* **两个口径开关**（设备与 CPU 的上游口径不同，设备要跟着走）：
  * `add_norm_epsilon`：递归层的 q/k norm 用上游的「eps 加在平方和上」；
  * `interleaved_mrope`：稠密层的 mRoPE 用交错的频率半区。
  这两个开关一开，前 7 个 block（递归 0–2、4–6 与稠密 3）**逐位相同**。
* **设备路径默认仍关着**：`supports_vulkan()` 只在 `RMI_ACE_LM_DEVICE=1` 时为真，
  生产里 `--compute vulkan` 还是明确拒绝（理由见下）。

**量到的**（RTX 3060 Ti，8 线程，q8_0；门在
`src/models/ace_music/device_tests.rs`，`RMI_ACE_LM_DEVICE=1`）：

| | 数 |
| --- | ---: |
| CPU 循环 decode | 150.2 ms/token（32 步那一遍） |
| **设备循环 decode** | **55.7 ms/token**（快 2.7×） |
| 贪心 token | **33/33 步相同**（prompt + 32 步，`RMI_ACE_DEVICE_STEPS=32`） |
| logit 最大差 | 0.4（logit 量级 20–50 ⇒ 相对 ~1%） |

**根因已经查清了**：差在**共享的递归层**上，而且**它就是共享主干自己文档化的容差**。

1. **节点级定位**（`the_shared_trunks_nodes_against_the_cpu` 探针，两边各写一个
   parity trace，按节点名与出现次序一一配对）：

   | 节点 | 差 |
   | --- | ---: |
   | `q_conv_predelta-{il}`（投影 + q/k norm） | **0**（逐位相同） |
   | `k_conv_predelta-{il}` | **0** |
   | `attn_residual-{il}` / `attn_post_norm-{il}` | **0** |
   | `final_output-{il}`（**门控扫描输出**） | 2.4e-7 … 9.5e-6 |

   ⇒ 投影、q/k norm、注意力输出都**逐位相同**；差异只在**扫描的输出**里。而那正是
   仓库自己写明的口径：`src/vulkan/ops.rs` 的 `check_qwen35_ssm_reduction` 断言
   **状态逐位相同**（`to_bits()`），但**输出只保证 2e-6**
   （`check_close("qwen35_ssm_output", …, 2e-6, 2e-6)`）。我们量到的 2.4e-7…9.5e-6
   就在这条带子里。
2. **循环把它放大了**（`how_much_a_small_perturbation_moves_the_logits` 探针）：
   在两个切点处给残差流加 **2e-6 的相对扰动**（共享主干自己的容差），logits 就动了
   **0.09–0.33**——与 CPU 和设备之间的差距（0.30）**同一量级**。
   ⇒ **那 0.3 不是设备路径的额外缺陷**：它是共享主干已知的 2e-6 被循环放大后的样子。
   任何落在 2e-6 内的实现（上游的 PyTorch 运行时也是）在这个循环里都会看到同样的放大。
3. **首个偏差的位置**（`where_the_two_backends_part_company` 探针）：**row 15、
   物理层 5** 之后，残差流上 2048 个元素全差、幅度 2.964e-4（相对 2.2e-6）；
   **与分块无关**（43 行与 16 行的 chunk 位置幅度一字不差）；**两端各自自洽**
   （CPU 的 prefill == decode，设备的 prefill == decode）⇒ 不是某一边的批处理坏了；
   **数据相关**（换 prompt 就在别的行分岔）。

**剩下的那一步（这条待办真正的收尾）**：让**共享的递归层在设备上逐位一致**。
下面是排查到的地方（2026-01-02）：

* **已经排除的**（逐项核对过，结论是「不是它」）：
  * **norm 的累加顺序**：CPU 的 `sum_sq_f32` 是 **f64 树形**，设备的 f32 Kahan；
    用同一组输入算过，**结果完全一致**（f64 与 Kahan 都等于正确舍入的和）。
  * **exp 近似**：CPU 的 `exp_approx_avx2` 与设备的 `exp_approx`（GLSL）**常数逐位相同**、
    多项式结构相同（`lead*r + (low + high*r²)*r²`）。
  * **sqrt 链**：设备的 `sqrt_f32` 做了 Newton 修正（因为设备不保证 sqrt 正确舍入），
    但 x86 的 sqrt 本来就正确舍入 ⇒ 修正后与 CPU 相同（稠密层的 norm **逐位相同**
    就是证据：它用的是同一条 `inverse_sqrt_f32`）。
  * **强制打开 `host_glibc_libm`**（宿主的特化常量，见下）**没有**消掉差异，有两层
    反而变差 ⇒ 那条路不是解。
* **剩下的两处可疑**，**都在共享路径上，都要改 shader**：
  1. **softplus 里的 `log`**：设备用 GLSL 内建的 `log()`（规范只保证 **3 ulp**），
     CPU 用本机 libm 的 `ln`（**0.5 ulp**）。宿主的特化常量
     `host_glibc_libm`（`src/vulkan.rs`）**只在 x86_64-gnu 上为真**，本机是
     Windows ⇒ 设备走的是 GLSL 内建 `log`。仓库在 Nemotron-H 上已经解决过同一类
     问题（`shaders/glsl/nemotron_h_ssm_libm.glsl`：「CPU 用 host 的 libm 算
     softplus……」）⇒ 修法是让设备的 log 与**本机**的 libm 对齐。
  2. **递归层输出上的 norm**：CPU 是 `rms_norm_inplace`（f64 累加），设备是 SSM
     shader 里内联的 f32 Kahan；稠密层用的是**另一套对齐过的** shader
     （`rms_norm_exact.comp` / `rms_norm_compensated.comp`），递归层还是内联的旧版。
* ⇒ **两条修法都要重新编译 SPIR-V** ⇒ 被工具链约束堵死（本机没有 glslang；
  见 `shaders/manifest.sha256` 的规矩）。

**另一条不碰 shader 的路，是改契约**：仓库的契约是**逐位一致**，而这个循环把主干的
2e-6 放大成 ~1% 的 logit 差（上面量过）。**要点是：这不是设备的额外缺陷** ——
即使设备与 CPU 逐位一致，**上游的 PyTorch 运行时**（同样是 ~1e-7 级的算术差）在
这个 32 visit 的循环里也会看到同样的放大。⇒ 循环自己的数值契约恐怕本来就不能是
「与参考逐位一致」，而是「与参考的 logits 相差 ~1%」。**这是口径决定，不是 bug**：
要么接受一个写明的容差，要么把递归层的算子对齐到逐位（要工具链）。

**在那之前，设备路径默认关着**（`supports_vulkan()` 只在 `RMI_ACE_LM_DEVICE=1` 时
为真）。**但生成是稳的**：33 步的贪心 token 与 CPU 逐步相同（门就是这个断言），
所以「设备上跑循环 LM」这件事本身是通的，卡的只是它与 CPU 的**最后一位**。

### 第 3 步：NVIDIA 共享内存机器上的复测 —— 机制同样通，**数值更差**

（2027-01-03，aarch64 Linux，121 GiB 统一内存，20 核，NVIDIA 集成 GPU，
Vulkan 1.x，`shaderFloat64 = true`；模型是仓库转换器出的
`ACE-Music-V1-Flash-q8_0.gguf`，10,342,381,696 字节、1466 个张量，源是
ModelScope `acemusic/ACE-Music-V1-Flash` 的五个 safetensors 组件、13.6 GB。
**这台机器有 shader 工具链**（glslangValidator / spirv-as / spirv-dis /
spirv-opt / spirv-val），`scripts/vulkan-shaders.sh check` 退出 0 ⇒ 本机逐字节
重建已入库的 SPIR-V ⇒ 上面「剩下的那一步」的两个 shader 修法在这台机器上做得。）

**结论先说**：循环在设备上照样跑得通（贪心 token 逐步相同），但**这台机器上
设备路径连仓库写下的 logit 容差都不满足**：门（容差 `0.35 + 0.35·|logit|`）在
**第 25 步**就差 0.468（设备 −0.165204 对 CPU 0.30270517，容差 0.4559），而
RTX 3060 Ti 那台 33 步全过 ⇒ 「设备路径的数值契约」这件事**按机器不同**，
不能从一台推到另一台。

| 量 | 这台（NVIDIA 共享内存） | RTX 3060 Ti（上面那张表） |
| --- | ---: | ---: |
| CPU 循环 decode（32 visit） | **31.4 ms/token** | 100.2 / 101.6 / 107.1 ms/token |
| 设备上 24 个物理层跑一遍 | **31.0 ms/token**（13 次提交） | 25.03 / 25.17 / 25.51 ms/token |
| 一次提交（begin + submit + 等栅栏） | 51 µs | 33 µs |
| 一次注入往返（8 KB） | 设备本地 arena 2 µs；映射 arena 2 µs | 81 / 79 / 80 µs |
| 每 token 投影：整图 / 切 3 段 / 每 visit 一次提交 | 41.4 / 41.5 / 43.0 ms | 33.4–34.0 / 33.6–34.2 / 34.6–35.2 ms |
| 43 行 prefill：CPU 循环 / 设备 | 249.3 / 115.8 ms | 492–507 / 513–524 ms |

⇒ **这台机器上 CPU 循环比设备快**（31.4 对 41.4 ms/token）⇒ 循环 LM 上设备在
这台机器上**不划算**，与 RTX 3060 Ti 那台的 2.7× 正好相反 ⇒ 要不要开设备路径
是**按机器**的决定。

**节点级定位**（`the_shared_trunks_nodes_against_the_cpu`）：前 10 个物理层的
`q_conv_predelta` / `k_conv_predelta` / `attn_residual` / `attn_post_norm`
**逐位相同**（0），`final_output` 在 1.8e-7…3.8e-6 —— 与 RTX 那台的
2.4e-7…9.5e-6 **同一带** ✓。但**从物理层 10/11 起差开始长大**：层 11 的
`attn_post_norm` 1.1e-3、层 15 的 1.0e-2、层 23 的 3.5e-2 ⇒ 这台设备上循环把
共享递归层那点差放大的**起点更早、幅度更大**。

**放大倍数与设备无关**（`how_much_a_small_perturbation_moves_the_logits`）：在两个
切点上加 **2e-6** 的相对扰动，logits 动了 **0.090–0.318**（RTX 那台 0.09–0.33）
⇒ 差的是**起点那点差的大小**，不是循环的放大倍数。

**首个偏差**（`where_the_two_backends_part_company`）：43 行里**第 17 行、物理层
4** 之后开始差，幅度 4.730e-4（RTX：第 15 行、物理层 5，2.964e-4）⇒ 与分块无关。

**软 maxplus 的 log：上面那条「要实测」现在有答案了**（CPU 侧，不依赖设备）——
把仓库的两份 GLSL 实现原样搬到 Rust（`host_libm.glsl` 的 F32 双双精度算、
`nemotron_h_ssm_libm.glsl` 的 F64 版），与本机 glibc 的 `logf`（`f32::ln`）逐位比：

| 实现 | softplus 的 602,021 个参数 | 原始参数 [0.5, 2^24) 的 41,943,040 个 |
| --- | ---: | ---: |
| `host_libm.glsl` 的 `libm_log`（F32） | **0 处不同** | **1 处不同**（x = 4.320346355，差 1 ulp） |
| `nemotron_h_ssm_libm.glsl` 的 `glibc_logf`（F64） | **0 处不同** | **0 处不同** |

⇒ ① 仓库那份 **F32** 的 `libm_log` 在 softplus 的取值范围上**与 glibc 的 `logf`
逐位相同**（Nemotron-H 那条注释里「softplus 上差 1 ulp」在本机不成立）⇒ 设备
要跟 glibc 的 logf 对齐**不必**上 F64 ⇒ 两个修法里最省的一条是直接用 F32 的
`libm_log`；② Nemotron-H 那份 F64 抄写**与 glibc 的 `logf` 逐位相同**
（41,943,040 个参数 0 处不同）⇒ 要在 softplus 之外也精确就得用它（要 FP64）；
③ 上面问的「ARM 那份 logf 与 UCRT 的 logf 是否逐位相同」在 Linux 这边是
「**是**」（在 softplus 的取值范围上），Windows/UCRT 那边本机测不了，仍缺。

**关联**：`src/models/ace_music/session.rs`（逐 visit 驱动与注入）、
`src/models/ace_music/plan.rs`（循环的展开）、`src/models/qwen35/trunk/`
（共享主干）、`src/vulkan/qwen35.rs`（主干那侧的设备路径）、
`src/models/diffusion/auk/vae_gpu.rs`（设备驻留运行时的形状参考）、
`src/vulkan/dense.rs`（常驻设备图）、TODO-063（JEV 的完整设备路径）、
TODO-069 / TODO-072（投机解码的设备侧）、#432。

### TODO-151: Wan2.1 的设备路径比官方 PyTorch CUDA 慢一个量级 —— 默认档现在是「能跑但不可用」

**状态**：⚠️ 已知缺口，未排期。（2026-12-24 在 NVIDIA 机器上做默认档的正确性比对时量出）

**现象**：默认档（832×480 / 81 帧 / 50 步）**跑得通**（10:35:41、成片正常、逐检查点 45/45 过，
见 `docs/develop/COMPLETED_NOTES.md` §4.70 / §4.71），但**速度差官方 PyTorch CUDA 一个量级**。
同一块 GPU、同一份 Q4_K GGUF、同一画布、同一份噪声（逐位相同）、同样 4 步、同样 CFG 5、
两边都串行跑 cond/uncond 两次前向、两边都写同样的 trace（4 步约 2.5 GB，各占几秒，不影响比值）：

| 阶段（832×480、81 帧、4 步） | 本仓库（Vulkan） | 官方 PyTorch CUDA | 差异 |
| --- | ---: | ---: | ---: |
| DiT 4 步 | 3 777.8 s | 203.0 s | **慢 18.6×** |
| VAE 解码 81 帧 | 493.8 s | 61.5 s | **慢 8.0×** |
| 合计 | 4 272 s | 265 s | **慢 16.2×** |
| 50 步端到端 | **10 h 36 min**（实测） | 约 **43 min**（外推） | **慢 ~15×** |

**为什么重要**：默认档是现在唯一有大画布端到端证据的一档，但它**只能当正确性基准用，不是可用档**：
拿官方 PyTorch 跑 43 分钟就能拿到的东西，我们要 10.6 小时 ⇒ 任何人拿 PyTorch 对照都会以为我们的
设备路径和官方一个量级，而事实是差 16-19 倍。**这个数字以前没记过**，是这一条要留下的原因。

**差距在哪（归因）**：**在 kernel 质量上，不在算法上** —— 两边的调度、采样器、CFG、量化权重、
画布、帧数全一样。

| 环节 | 官方 | 本仓库 |
| --- | --- | --- |
| 注意力（32 760 token × 40 头，O(n²)） | flash / mem-efficient SDPA（Triton 模板，针对 sm_121 JIT 出来） | 自写 Vulkan shader |
| 线性层 | cuBLAS / cuBLASLt | 自写 shader + 权重上传与回读 |
| 卷积（VAE） | cuDNN | 自写 shader |

⇒ **TODO-141（CFG 批处理，理论上 2×）只是零头**：即使把两次前向批成一次，10.6 h 也只到 6 h。

**设备侧已经拆开了**（`RMI_WAN_STEP_TIME=1`，默认档 832×480 / 81 帧 / 4 步 / 1 步，60 个
block）：

| 去噪一步 | 时间 | 占一步 |
| --- | ---: | ---: |
| **自注意力** | **375.06 s** | **50%** |
| **投影** | **335.00 s** | **44%** |
| 交叉注意力 | 18.64 s | 2.5% |
| 主机侧（归一化、RoPE、采样器、布局） | 2.60 s | 0.4% |

（合计 731.3 s，与实测的 DiT 755.83 s 对得上。）投影内部再拆（`RMI_GPU_LINEAR_PROFILE=1`）：
写输入 2.92 s、**记录并提交 75.97 s**、读回 5.69 s ⇒ 剩下的 250 s 是「q,k,v 三合一」那条路径
的设备计算 ⇒ **投影的时间几乎全在设备上**，不是同步。

**分支上的收益**（都在本分支上，**成片逐位不变**；默认档 832×480 / 81 帧 / 1 步）：

| 去噪一步 | 分支起点 | 分支终点 | 加速 |
| --- | ---: | ---: | ---: |
| 自注意力 | 375.06 s | **97.01 s** | **3.87×** |
| 投影 | 335.00 s | **53.54 s** | **6.26×** |
| 交叉注意力 | 18.64 s | **6.07 s** | 3.07× |
| 主机侧 | 2.60 s | **2.13 s** | — |
| GELU | （在投影里、主机侧） | **0**（在设备上） | — |
| **一步合计** | **728.02 s** | **158.75 s** | **4.59×** |
| VAE 解码 81 帧 | 490 s 上下 | **118.57 s** | 4.13× |
| **墙钟** | **1 218.13 s** | **298.99 s** | **4.08×** |

（成片的 SHA-256 全程是 **`35a27e528802f9a6`** ⇒ **同一个文件**。21 帧 / 1 步那一档全程是
`da3f9fe54d7100c1`，96×64 / 9 帧 / 4 步的严格 Vulkan 档是 `cb8134e4f8ec7170`。
逐段的数在 `tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas.step_split.stages`。）

分别是：

1. **注意力的提交粒度**（`src/models/diffusion/wan21/dit.rs`）：Wan 把 query 按
   **128 个 token 一批**提交，每批只有 **36 个 workgroup**（3 个 query 组 × 12 个头）⇒
   设备有 48 个多处理器，只用上 36 个，而且每个只有 1 个 block（6 个 warp，12.5% 占用）⇒
   **注意力慢 2.8 倍**。把一批改成 **4 224 个 token**（1 056 个 workgroup，设备一次跑 96 个
   ⇒ 十一整波）后：自注意力 **375.06 s → 137.90 s**。
   ⚠️ 注意这是**提交粒度**，不是 kernel 改动 ⇒ 逐位相同。
   （`src/vulkan/wan_bench.rs` 里的 bench 量了这条：128 token 6.04 s、256 3.16 s、
   512 3.07 s、1 024 2.26 s、1 056 2.23 s、2 112 2.29 s、**4 224 2.13 s**、8 448 2.15 s。）
2. **FFN 的 GELU 在主机侧单线程跑**：默认档上 FFN 的中间量是 **50 亿个元素**，AVX2 路径把
   `tanh` 逐元素交给 libm ⇒ **单线程 44.12 s**，比整条投影链的设备时间还多 ⇒ 改成按
   线程池切分（每个元素仍走同一个 `gelu_inplace` ⇒ **位元不变**）⇒ **44.12 s → 12.35 s**
   （8 线程）。
3. **打包投影的行批次**：打包的 kernel 对任何批次大小都给同样的数 ⇒ 批次从 128 行改成
   **1 024 行**（两个 F32 投影保持 128 行，见 TODO-152）⇒ 投影 **200.57 s → 175.23 s**。
4. **投影的输出过了三遍内存**：设备 → executor 的 staging → 那一批的输出 → 模型的累加器，
   而且每次调用都把这些向量丢掉（> 32 MiB 的向量还给系统 ⇒ 下次一页一页重新缺页）
   ⇒ executor 直接写进调用方的缓冲区、模型那侧一直用同一批缓冲区 ⇒
   **175.23 s → 118.81 s**（21 帧口径 **51.25 s → 35.75 s**）。
   顺带把「输入/输出有没有 NaN」的检查改成**硬件比较**（一个值的模小于无穷大就是有限的）。
5. **解码器的卷积 kernel**：原来每个 lane 拿 1 个通道与 32 个 token，输入**一个元素一个元素
   地聚**（每个元素四次整数除法）⇒ 改成每个 lane 拿 **4 个通道与 8 个 token**（每次乘加的
   共享内存流量降到四分之一）、tile 的 token 挨在一起（两次向量读）、输入按顺序读、
   除法每个 chunk 付一次 ⇒ **每秒乘加 0.84 → 1.97 tera**，21 帧口径的解码
   **105.85 s → 76.04 s**，默认档的 VAE 解码 **390.91 s → 289.76 s**。
6. **解码器的归一化取指数改成四个值一次**（`src/ops/math/exp_exact.rs`）：几十亿个
   元素逐个调 libm 的 `expf` 比整条卷积链还贵 ⇒ 改成**平台自己的** `expf` kernel
   四个值一次（同样的归约、同样的多项式、同样的乘加合并）⇒ **每一位都是库返回的那一位**
   ⇒ 21 帧口径的归一化 **2.25 s → 1.70 s**、解码 **38.93 s → 37.87 s**，
   默认档的 VAE 解码 **156.73 s → 140.25 s**。
7. **解码器的张量走缓冲池**（`src/models/diffusion/wan21/vae.rs`）：探针量出 21 帧口径
   的解码**分配了 54.7 GB** 的缓冲，分配器把大块还给系统 ⇒ 下一次一页一页重新缺页
   （约 3.1 GB/s）⇒ 页比卷积还贵 ⇒ **先用 glibc 的 `MALLOC_MMAP_THRESHOLD_=1G` 验证**
   （解码 **37.87 s → 34.91 s**、成片不变）⇒ **再用缓冲池做掉**（卷积写进调用方自己的
   缓冲，`conv3d_with_options_into`）⇒ 分配量 **54.7 GB → 0** ⇒ 解码 **37.87 s → 35.01 s**、
   默认档的 VAE 解码 **140.25 s → 129.66 s** ⇒ **每个值在读之前都被写满** ⇒ 逐位相同。
8. **FFN 的中间量留在设备上**（`BatchedLinearRuntime::feed_forward`）：中间量是这一步里
   最宽的张量（每 token 8 960 个值，一步 40 GB），而它在主机与设备之间过了三遍
   ⇒ 一条命令缓冲里：投影 up 写进 arena、激活在 arena 里就地改写、投影 down 从 arena
   里读，**只有结果回到主机** ⇒ 主机那份最宽的张量没有了 ⇒ 默认档的投影
   **84.66 s → 53.54 s**、主机侧的 GELU **22.30 s → 0**（设备的同一个 kernel
   **4.85 G 值/秒** 对主机的 **0.12 G 值/秒**）、墙钟 **336.89 s → 305.06 s**。
   ⚠️ **激活必须是主机的那个激活**：设备照抄平台自己的 `tanhf`（**GLSL 的 `fma` 是
   `x * y + z`，与主机的 `mul_add` 相反**；**设备的 f32 除法不保证正确舍入** ⇒ 改用
   双精度；**NaN 与无穷按主机算完的样子写出去**）⇒ 逐位对拍（一百万个值 +
   每个分支边界）**0 处不同** ⇒ 成片逐位不变。
9. **解码器的卷积 kernel 换 tile**（`shaders/glsl/conv3d_tiled.comp`）：tile 从 32 个
   token 改成 **64 个**（每个 lane 从 8 个 token 改成 16 个）⇒ **一个 workgroup 的
   权重读次数减半**；**输出不过共享内存**（lane 直接从自己的寄存器写自己的 token）
   ⇒ 共享内存 **16 640 B → 8 448 B**（每个多处理器上多放一倍的 workgroup）⇒
   21 帧口径的设备卷积 **21.61 s → 18.53 s**、默认档的 VAE 解码
   **128.40 s → 118.57 s**、墙钟 **305.06 s → 298.99 s**。
   ⚠️ 之前那个 bench 的形状是**自己编的**（输出比输入大四倍，多出来的四分之三的 token
   取到的是零）⇒ 它量出来的 2.1-2.6 T MAC/s **不代表解码器**；新 bench 用解码器
   自己的形状，真实的速度是 **1.11-1.65 T MAC/s** ⇒ 改后 **1.47-1.88**。
   ⚠️ **两处踩过的坑**：`floatBitsToUint(vec4)` 返回的是 **uvec4**，写进一个 uint
   元素**只写进去四个值里的第一个**；**主机按 `CONV3D_TOKENS` 算 workgroup 数、
   shader 按 `TOKENS` 算 token 的起点**，两者不一致时设备**只算前一半**。


**已经试过并放弃的两条**（都留在这个分支的记录里）：

- **投影 kernel：把每列的四个权重向量提到寄存器**（四个 token 复用）⇒ shared 读降 2.5× ⇒
  **没有收益**（21 帧 / 1 步，三轮交替：276.12 / 278.22、265.46 / 267.16 s，改后反而略慢 1%：
  多了 16 个寄存器，occupancy 降了）⇒ **瓶颈不是 shared 读**。
- **为什么投影的天花板不高**：`precise` 禁止 FMA 收缩 ⇒ 每次乘加两条指令；F32 的带宽是 BF16 的
  两倍 ⇒ 而官方是 BF16 + FMA ⇒ **在「逐位相同」的契约下，这两条都动不了** ⇒ 剩下的空间
  （tile 大小、解码摊销）实测都在 10% 以内。

**2026-12-30 合并 main（#492..#511）之后的复核**：base 把 tiled 投影 kernel 大改成多格式
（Q8_0/Q5_K/Q6_K/Q4_K）⇒ 我们的 64×128 tile **重新落到新版本上**；操作符表里 base 的
`q8_matmul_cooperative_prefetch` 排在我们的 `attention_online_multi_f16` 前面。⇒ 复核：
**三个成片的 SHA-256 逐位不变**（§4.95 之后的三个基线原样），分段计时一致（自注意力
70.18 s、投影 32.48 s、VAE 115.87 s）；全量单测 2863 过 / 7 失败——第 7 个
`the_two_f32_ggml_dots_are_different_orders` 在 `origin/main` 的干净 worktree 里同样失败
（aarch64），是 base 带进来的，与本分支无关。开 PR 后 main 又进了 #499（碰
`src/ops/float.rs` 与 `src/core/thread_pool.rs`）⇒ 又合了一次：三个哈希**仍逐位不变**、
测试集合一致。详见 COMPLETED_NOTES §4.100。

**2026-12-29 这一轮拿到的第五条**：**投影的 tile 加宽到 128 列**（128 个线程）⇒ 激活的
读取次数减半 ⇒ 每做一次 MAC 要搬的字节从 0.071 B 降到 0.049 B ⇒ **投影
35.07 s → 32.01 s（-8.7%）** ⇒ 默认档墙钟 **236.72 s → 234.50 s** ⇒ **一个数都没变**。
（列加到 256 反而慢 5.9%：共享内存到 40 960 B ⇒ 每个多处理器只放得下两个 workgroup ⇒
占用率的损失大于省下的读取 ⇒ **128 列是甜点**。）

**2026-12-29 这一轮拿到的第四条**：**投影的 tile 从 32 个 token 加到 64 个** ⇒ 每个权重
服务的行数翻倍 ⇒ 每列权重的读取次数减半 ⇒ **投影 37.57 s → 35.07 s（-6.7%）** ⇒ 默认档
墙钟 **239.73 s → 236.72 s** ⇒ **一个数都没变**（三个成片的 SHA-256 与上一条一样）⇒
共享内存 12 288 B → 16 384 B。

**2026-12-29 这一轮拿到的第三条**：**主机侧的工作全部走线程池** ⇒ 注意力校验的 CPU 参考
（按头分）与输出的 finite 扫描走线程池 ⇒ **自注意力 76.21 s → 70.31 s**；投影的**偏置加法**
走线程池 ⇒ **投影 44.08 s → 37.57 s**；Wan 的**逐元素工作**（调制 / layer_norm / rms_norm /
RoPE / 残差）走线程池，且调制不再每次分配并清零一个 200 MB 的张量 ⇒ **16.21 s → 4.01 s**
⇒ 默认档墙钟 **265.41 s → 239.73 s（-9.7%）** ⇒ 50 步外推 **1.82 h → 1.61 h**（按墙钟
1.73 h）⇒ **一个数都没变**（三个成片的 SHA-256 与上一条一样）。

**2026-12-29 这一轮拿到的另两条**：**投影的 tile 从 16 个 token 加到 32 个**
（`q4_k_weight_only_tiled.comp`）⇒ 每列的权重读被两倍的行摊薄 ⇒ 投影
**52.75 s → 44.08 s（-16.5%）**；**投影的「值是不是有限」检查走线程池**
（`all_finite_parallel`）⇒ 21 帧口径的 input 检查 1019 ms → 238 ms、group 桶
16 820 ms → 6 822 ms。⇒ 两个都**不改数字** ⇒ 三个成片的 SHA-256 与上一条一样。

**2026-12-29 这一轮拿到的一条加速**：**注意力的 query 暂存成 F16** ⇒ 共享内存每 query
从 512 B 降到 256 B ⇒ 一个 workgroup 能拥有 **80 个 query 而不是 48 个** ⇒ K/V 的读取
降到 0.6 倍 ⇒ **自注意力 96.02 s → 76.21 s（-20.7%）**、默认档墙钟 **290.06 → 265.41 s
（-8.5%，含下面两条投影的改动）** ⇒ 50 步外推 **2.17 h → 1.82 h**。⇒ 它是**自己的 pipeline**
（`attention_online_multi_f16`），别的模型一个字没动 ⇒ 守卫与数字都不变。⇒ 数值契约
**故意**变了（设备快路径把 query 舍入到 F16）：新的三个基线是默认档
`017e9f1f8f31616f`、21 帧 `e2162cc621b1005d`、严格 Vulkan 档 `2a7a93ee7e6feaf2`；
**对齐路径仍是 CPU 路径**（逐位），设备守卫放宽 8 倍（离「坏实现」还有 26 倍）。
⇒ 成片的 normalized_rmse **0.0054**（门槛 0.03）、cosine 0.99995、41.6% 的像素完全
相同；全量单测 2806 过 / 6 失败，失败集合逐项一致。详见 COMPLETED_NOTES §4.95。

**2026-12-29 这一轮又排除的三条**（新 main 上实测，成片哈希全程不变）：

先重新量了默认档（832×480 / 81 帧 / 1 步）的分段（`RMI_WAN_STEP_TIME=1`）：去噪一步
**157.67 s**（自注意力 **96.41 s**、投影 **53.62 s**、交叉注意力 5.52 s、主机侧 2.12 s）
＋ VAE 解码 **116.67 s** ＋ 前置约 15 s ⇒ 墙钟 **291 s**。50 步时去噪占 97% ⇒ 只有去噪的
大头有账可算。

1. **注意力：把 `query_stage` 从共享内存去掉、query 直接从 arena 读**
   （`shaders/glsl/attention_online_base.glsl`）⇒ 共享内存 48 000 B → 23 424 B ⇒ 每 SM 能放
   2 个 workgroup（occupancy 2×）⇒ **但自注意力 9.58 s → 20.73 s（慢 2.16×）**。
   ⇒ **query 必须住在共享内存里**：去掉它之后每轮（32 个 key）每 lane 要读 8 个 float 的
   query ⇒ 与 K/V 的 32 KB/轮 同量级的读取，L1 命中也扛不住。而保留 `query_stage` 时
   GROUP 的上限就是 (49 152 − 16 384) / 656 = **49 ⇒ 48 已经顶满** ⇒ 共享内存是硬约束。
2. **投影：打包投影的行批次 4 096 → 8 192**（`PACKED_PROJECTION_ROWS`）⇒ 每步的提交次数
   减半（默认档 8 块 → 4 块）⇒ 投影 **52.38 s → 51.08 s（-2.5%）**、21 帧口径
   15.43 → 14.97 s（-3%）⇒ 哈希不变 ⇒ 但收益太小、而 arena 的 input 区域翻倍（+168 MB）
   ⇒ **不保留**。顺带量出**每次提交约 1.4 ms**（不是以为的 20 ms）：投影的 52 s 是设备计算
   本身（1536×1536 的 qkv 三投影约 **1.03 T MAC/s**，bench 是 1.5）。
3. **CFG 批处理：两个分支的自注意力合成一次 dispatch**（`z` 维 = heads × batch，kernel 加
   4 个 batch 步长；逐位相同的单元测试过）⇒ **自注意力 9.58 s → 10.29 s（慢 7%）**。
   ⇒ **注意力本来就是带宽受限的**：两个分支同时读两倍的 K/V，同一个 head 的 L2 复用被
   破坏 ⇒ 填进来的空闲被多出来的带宽吃掉。

**GPU 利用率时间线**（0.4 s 采样 + 日志时间戳对齐）：去噪一步**中位 86%**（均值 69%）、
**VAE 解码中位只有 66%**（均值 59%）⇒ 设备空转的 34%（约 40 s）**全在 VAE 解码的主机侧**：
`normalize` 两次（6.99 + 7.13 s）、上采样搬移（9.17 + 1.75 s）、加（1.38 s）与卷积的读写。
这些**已经多线程 + NEON**，剩下的成本是逐元素的 `expf` 必须与平台 libm 逐位一致
⇒ 逐位契约下不可动。VAE 的「拼接」（`[CONV-SHAPE]` 的 join 合计 **2.09 s**，21 帧口径）比
之前估的小一个量级 ⇒ 「拼接 + 写进设备合成一处」那条**不值得做**。

**新查到的一条（投影的批次大小会改数字）**：把投影的行批次从 128 行改成 1 024 行，
投影从 33.61 s 降到 25.87 s（21 帧 / 1 步，**-23%**），但**成片的 SHA-256 变了**
（`da3f9fe54d7100c1` → `66770b624b1b597c`）。逐层对拍找到原因：**F32 的两个投影
（patch embedding 与 head）按「这一批有多少行」选 kernel**（≤ 32 行走
`float_matmul_small`，它把输入维**按树归约**；更多行走 `float_matmul_tiled`，它
**按顺序累加**）⇒ 两个 kernel 的最后几位不同 ⇒ **128 行那批的尾巴 16 行走了树归约，
1 024 行那批的尾巴 144 行走了顺序累加** ⇒ 数字不同。
⇒ 这条**先不改**：改了就得重建成片哈希基线，而收益只有 5% 左右。⚠️ 但它是共享层的一个
**真问题**（同一个投影换个批次大小就换答案），要单独立一条。

**要做什么**：

1. **注意力还要再快**：现在是 **7.11 s**（21 帧 / 1 步）⇒ 默认档上 **70.8 s**。
   ⚠️ **它不是访存受限**（这一点上一轮判断错了，2026-12-30 量出来的）：21 帧口径下
   全局内存只有 **1.9 GB/s**（13.5 GB / 7.11 s）、算力只有 **0.63 T MAC/s** ⇒ 两个都是
   峰值的百分之一二 ⇒ 是**发射与延迟**受限 ⇒ 于是量出三条约束（详见 COMPLETED_NOTES
   §4.107）：**共享内存读总量 ∝ warp 数**（加 warp 慢 26%）、**K/V 全局读总量 ∝
   1 / GROUP**（GROUP 减半慢 25%）、**每轮的固定开销很大**（每轮 32 → 16 个 key 慢
   35%）。三者被**同一块 49 152 B 的共享内存预算**绑在一起：每个 query 占 400 B
   （query stage 256 + scores 128 + 标量 16）⇒ GROUP 80 正好 48 512 B ⇒ **顶满**。
   ⇒ 加大 GROUP 得先省别处，而省 scores 就是把每轮 key 减半（拖慢）、省 query stage
   已经是 F16 ⇒ **再省就得改数值契约**（分数也存 F16 ⇒ GROUP 96 ⇒ 全局读只少 17%，
   余量从 5.6× 降到 3×）⇒ **代价与收益不成比例**。
   ⇒ 原先记的路线（提高每个 workgroup 的 query 数来摊薄 K/V 的读）**方向对但已到头**：
   F16 的 query 已经把它从 48 个推到 80 个，而剩下的空间被共享内存预算卡住。
2. **VAE 解码（默认档 116.8 s，比自注意力还多）**：两个大卷积占 21 帧口径的 **69%**
   （conv1 10.68 s + conv2 11.03 s）⇒ 它们的带宽只有 2–7 GB/s、每秒乘加只有 FP32 峰值的
   13% ⇒ **延迟与占用率受限**。⚠️ **tile 加宽到 128 个 token 是负路**（慢 14%：共享内存
   8.4 KB → 12.5 KB ⇒ 每个多处理器放得下的 workgroup 从五个掉到三个）⇒ 而且那个 kernel 的
   token 数**不能超过四个 token 组**（`4 * (tg + 4 * q)` 的一一对应）⇒ 详见 COMPLETED_NOTES
   §4.108。⇒ 剩下可试的是**别的分工**（每 lane 的通道数与 token 数怎么分、每轮多少个
   输入元素），而不是加宽 tile。⚠️ **每轮吃少一点（CHUNK 16 → 8）也是负路**（慢 5%：
   共享内存减半换来的更多 workgroup 抵不过轮数翻倍）⇒ ⇒ 分工这条路也到顶了。
2. **注意力 kernel 的其余部分要分清哪些能改**（O(n²)，32 760 token 时它占大头）⇒ 路线有两条：把注意力改写成
   **QKᵀ + softmax + AV 三步 GEMM**（能复用已有的分块 kernel，而不是自写 fused shader），
   或者保留 fused 但按块分块并让设备侧的 softmax 与访存对齐 ⇒ **逐位不变**是硬要求
   （仓库的契约：归约顺序不能变），所以只能选后者能保位元的写法。
3. **线性层**：设备侧 arena 常驻 722 MiB、静态权重上传 3.31 GB、主机写/读 3.12 / 1.62 GB ⇒
   看能不能像 PyTorch 那样把权重常驻设备、少上传少回读。
   ✅ **投影的输出过三遍内存已经改掉**（本分支）：executor 直接写进调用方的缓冲区，
   模型那侧一直用同一批缓冲区 ⇒ 默认档一步省掉 310 GB 的拷贝，投影 **175.23 → 118.81 s**。
   ✅ **共享层多了两个入口，旧的入口一个字没改**：`Linear::forward_group_into` 与
   `LinearExecutor::run_group_into`（**按引用**收缓冲区）—— 只有 Wan 用得上（它要留住
   缓冲区好复用），别的模型要的是「把缓冲区交给你，写完我不用了」，那正是旧入口
   `LinearExecutor::run_group` 的语义 ⇒ **直接调用它的 13 个模型文件（aion、audio8、
   cohere_asr_v2、ming_image、flung、gemma4、hy_simulmt ×2、lfm3、minicpm5_moe、
   motubrain2、qwen3、yue2）一行没动**，共享层的改动是**纯增量**。
   ⇒ **三份收益不是人人都拿到**：去掉 staging 中转那一遍（设备路径上的整块输出 memcpy）
   **人人有份**；「缓冲区跨调用复用 ⇒ 不再每次新建/丢弃/重新缺页」**只有 Wan 有**
   （别的模型仍然每次 `vec![0.0; rows * n_out]` 新建 ⇒ 超过 32 MiB 的照样还给系统）。
   ⚠️ **剩下的**：别的模型要拿到第二份，就得改成用按引用的入口并自己持有缓冲区 ——
   那是逐个模型的改动，不在这个分支里（TODO-153）。
4. **VAE 卷积**：cuDNN 级的卷积 ⇒ 可试把 VAE 的 1×1 与 3×3 卷积改写成 GEMM 形式走我们的分块 kernel。
   ✅ **卷积 kernel 本分支已经重写两次**（`shaders/glsl/conv3d_tiled.comp`）：第一次是
   每个 lane 拿 4 个通道与 8 个 token、tile 的 token 挨在一起、输入按顺序读、除法每个
   chunk 付一次 ⇒ 每秒乘加 **0.84 → 1.97 tera**；第二次是 **tile 换成 64 个 token、
   输出不过共享内存** ⇒ 解码器的真实形状上 **1.11-1.65 → 1.47-1.88 T MAC/s**、
   默认档的 VAE 解码 **128.40 s → 118.57 s**。
   ⚠️ **剩下能做的**（这一轮重新量过）：
   - **换 tile 这件事只有配合「输出不过共享内存」才有收益**：单独把 tile 改成 64 个
     token、而输出仍走共享内存时，共享内存从 8 448 B 涨到 16 640 B ⇒ **一点收益都没有**
     （每个多处理器上能放的 workgroup 少了一半）；
   - **双缓冲**（把下一批的取数与这一批的乘法叠起来）要多 4.4 KiB 共享内存 ⇒ 占用从
     11 个 block 掉到 7 个 ⇒ **实测更慢** ⇒ 要先想清楚怎么把共享内存压下去；
   - **每个 lane 8 个通道**要 64 个累加器 ⇒ 寄存器压力 ⇒ **实测慢 1.5 倍**；
   - **剩下的时间里约 35% 是权重的取数**（权重每个 workgroup 重读一遍）⇒ 靠更大的
     token tile 摊薄，而更大的 token tile 又要求更多累加器 ⇒ **同一个矛盾**；
   - **取数（gather）本身是剩下的一大块**：把取数换成常量读，21 帧口径的 stage3 卷积
     从 0.211 s 降到 0.177 s（**-16%**）⇒ 下一步是把取数的整数运算摊薄（边界判断、
     下标递推），而不是改 tile；
   - **head 那次卷积（96→3）是浪费的**：kernel 按 64 个输出通道算，3 个通道的那次有
     **95% 的乘加是白算的**（21 帧口径 0.101 s）⇒ 给小输出通道数单独一条路径。
5. **验收**：任何 kernel 改动都要过**全量 lib 测试 + 44 个 Vulkan 测试（串行）**，改前改后失败集合
   必须逐项一致；Wan 的成片**逐位不变**（MP4 的 SHA-256 相同）；默认档的逐检查点比对
   （45/45）要重新跑一遍。
6. **目标**：定一个可接受的口径再动手（例如默认档 50 步 ≤ 2 小时，即相对官方慢 < 3×）。
   ⚠️ 当前的口径：默认档 50 步外推 **约 2.25 h**（相对官方慢 ~3.1×）；下一步的大头是
   **自注意力（97.01 s）**、**VAE 解码（128.40 s）** 与 **投影（53.54 s）**。
   ⇒ **VAE 解码**里剩下的 128.40 s（21 帧口径拆开）：卷积的设备时间 **23.23 s**
   （**已经到 kernel 的 bench 速度** 1.85-2.56 tera 乘加/秒，再快要改 kernel）、
   **读回 1.57 s** 与**写进设备 1.25 s**（都改成多线程拷了）、**拼接 3.98 s**、
   **主机侧的归一化约 4.85 s**、上采样的搬移约 4.2 s ⇒ 默认档上大约是
   **86 / 6 / 5 / 15 / 18 / 15 s**。
   ⇒ **拼接 + 写进设备**可以合成一处：让主机侧归一化**直接写进设备的 arena**，
   历史那几帧再拷进去 ⇒ 一份中间张量都不用建（默认档约 20 s）。
   ⇒ **设备 kernel 都在峰值的四分之一**：用 FMA 探针量出这台设备的浮点峰值约
   **8.6 tera FMA/s**，而卷积 kernel 是 **2.38**、注意力 **2.04**、投影 **约 2**
   ⇒ **还有三到四倍**，但还没找到卡在哪（试过的：投影的寄存器 tile、软件预取、
   注意力的 3 warp × 16 query，全都没有赢）。
   ⇒ **主机侧的线程数**：默认档上主机侧那几段是**设备闲着的**，所以给模型的线程数
   比语言模型解码那一档多更好（本机 20 核：`--threads 16` 比 `--threads 8` 让 21 帧
   口径的一步 **42.9 s → 38.4 s**）⇒ CLI 的默认 `DEFAULT_THREAD_CAP=8` 是按语言模型
   解码的曲线定的，视频路径要不要另定一个，是**待定的策略问题**。

6. **注意力的 key 改成和 value 一样取**（`shaders/glsl/attention_online_base.glsl`）：
   原来一个线程取一个 key 的四个连续维度，但**分四次读**，而且那个循环编译器展不开
   ⇒ 改成一次读四个连续维度，共享内存里的 key 每 128 维留一个空位（写的时候摊到不同的
   bank 上），query 与 score 也按向量放 ⇒ 自注意力 **137.84 s → 97.17 s**，
   bench 上 4 224 token 那一档 **2.133 s → 1.454 s** ⇒ **归约顺序没动** ⇒ 逐位相同。
7. **设备的结果改成用硬件比较查非有限值**（`src/ops/float.rs`）：逐元素扫 ⇒ 四个值一次
   ⇒ 解码器中间块那个注意力**只查三行**（一百万次乘加以上）⇒ VAE 解码
   **289.76 s → 235.92 s**。
8. **激活的 tanh 改成四个值一次跑平台自己的 kernel**（`src/ops/math/tanh_exact.rs`）：
   FFN 的中间量在默认档上是**一百七十亿个元素**，逐元素的库调用比整条投影链还贵
   ⇒ kernel 就是库的那个（同样的归约、同样的多项式、同样的乘加合并），分支变成掩码
   ⇒ **每一位都是库返回的那一位** ⇒ GELU **44.42 s → 23.61 s**。
9. **解码器拼出来的张量整趟解码共用一块缓冲**（`src/models/diffusion/wan21/vae.rs`）：
   最宽的卷积要九百兆字节，每次拼一次就重新缺页一遍 ⇒ VAE 解码 **235.92 s → 175.30 s**。
10. **打包投影的行批次改成 4 096 行**（`src/models/diffusion/wan21/dit.rs`）：bench 量的是
    一千零二十四行 **1.5 tera MAC/s**、四千行 **1.8**，而每一趟的来回也随行数变少
    ⇒ 投影 **99.02 s → 91.16 s** ⇒ **打包 kernel 对任何批次给同样的数** ⇒ 逐位相同。
11. **主机与设备之间的拷贝用主机的线程做**（`src/vulkan/ops.rs` 的 `copy_bytes` /
    `copy_f32_into`）：arena 在统一内存的设备上是主机可见的，所以设备算出来的每个数
    都是主机拷过去的 ⇒ 一个线程每秒搬约 4 GB、十六个线程搬约 20 GB ⇒ 21 帧口径的
    读回 **7.68 s → 1.57 s**、写进设备 **2.80 s → 1.25 s** ⇒ 解码 **48.48 s → 42.48 s**、
    默认档 **175.30 s → 156.73 s** ⇒ **字节还是那些字节、还在那些位置** ⇒ 逐位相同。

**关联**：TODO-141（CFG 批处理）、`docs/develop/COMPLETED_NOTES.md` §4.69 / §4.70 / §4.71 /
§4.74 / §4.75 / §4.76 / §4.77 / §4.78 / §4.79、`docs/develop/WAN21.md`、报告
`tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas` 段。

3. **tensor core（F16 的矩阵乘）是卷积剩下的唯一一条 2 倍量级的路**：**数值关已经过了**
   （把卷积的权重改成 F16 舍入 ⇒ 成片 normalized_rmse 0.0054，门槛 0.03，余量 5.6×；
   用真实 VAE 权重在主机上量的单层相对 RMS 误差：只舍入权重 2.1e-4、权重与激活都舍入
   3.0e-4）⇒ 但**工具链关过不了**：这台机器有 `VK_NV/KHR_cooperative_matrix`，可**核心
   subgroup 算子没有 DOT**、`VK_EXT_shader_subgroup_matrix_multiply` 也没有，而仓库的
   shader 是 GLSL 过 glslang 16.0.0，**glslang 不实现 `GL_KHR_cooperative_matrix`** ⇒
   ⇒ 要走这条路得**放弃 glslang、手写 SPIR-V**。退回 int8 的 DP4A 也不行（8 位尾数，
   串联几十层远超门槛）。详见 COMPLETED_NOTES §4.109。⇒ **要做的话，先估手写 SPIR-V
   的代价**，别先动数值。
### TODO-152: F32 投影的答案取决于「这一批有多少行」—— 同一份权重换个批次就换数字

**状态**：⚠️ 已知缺口，未排期。（2026-12-24 在 NVIDIA 机器上优化 Wan 的投影时撞出来）

**现象**：`record_transposed_float_matmul_rows` 按**这一批的行数**选 kernel：
`token_rows <= 32 && n_out <= 4096` 走 `float_matmul_small`，否则走 `float_matmul_tiled`。
两个 kernel 求的是同一个和，但**归约顺序不同**：

- `float_matmul_tiled.comp`：每个 lane 负责一组列，**按 k 的顺序**用 FMA 累加
  （没有跨 lane 的归约）；
- `float_matmul_small.comp`：32 个 lane 各拿一段 k，累加完再**按树归约**。

⇒ **同一个投影、同一份权重、同一个输入，只要换一批的行数（跨过 32 这个界），最后几位
就会不同**。实测：Wan 的默认档把 executor 的行批次从 128 改成 1 024，成片的 SHA-256 从
`da3f9fe54d7100c1` 变成 `66770b624b1b597c`（21 帧 / 1 步）⇒ 差异出在**尾巴那一批**
（128 行那批的尾巴是 16 行 ⇒ 走树归约；1 024 行那批的尾巴是 144 行 ⇒ 走顺序累加）。

**为什么重要**：仓库的契约是「设备与 CPU 逐位相同」，而这里**设备自己跟自己都不相同**
⇒ 任何依赖「同一段权重、同样输入 ⇒ 同样输出」的推理（比如 KV cache 的复用、批处理的
拼接、跨步的增量）都会踩到这条。Wan 现在只是**恰好**每次都用 128 行（`PROJECTION_ROWS`），
所以它的基线哈希是稳的；但这个稳定性是巧合，不是设计。

**要做什么**：

1. **先定口径**：两个 kernel 哪个是「对的那个」？`float_matmul_tiled` 的顺序累加与 CPU
   的 `dot_f32` 同序 ⇒ 看起来它更接近 CPU 的契约 ⇒ 那么 `float_matmul_small` 就是偏离的
   那个 ⇒ 要么让它也按顺序累加（32 个 lane 各拿一段、但**按 k 的顺序串起来**），要么在
   ≤ 32 行时也用 tiled kernel。
2. **核对 CPU**：用现成的 `projection_matches_cpu` 对两个 kernel 各对拍一次，确认哪个与
   CPU 一致（现在只有 BF16 权重走这条核对，F32 权重没有）。
3. **改完之后**：Wan 的成片哈希要重建基线（§4.71 那套 45/45 的逐检查点证据也要重跑），
   仓库里所有记着 Wan 成片哈希的地方都要更新。
4. **收益**：把批次放大（1 024 行）本身能让 Wan 的投影快 23%（21 帧 / 1 步：33.61 s →
   25.87 s），但要先解决这条。

**关联**：TODO-151（Wan 的速度差）、`docs/develop/COMPLETED_NOTES.md` §4.74、
`shaders/glsl/float_matmul_small.comp`、`shaders/glsl/float_matmul_tiled.comp`、
`src/vulkan/ops.rs` 的 `record_transposed_float_matmul_rows`。

### TODO-151 追加（2026-12-31）：tensor core 的账结清了 —— **驱动**这条路径在真实形状上不可用

Wan 的 VAE 解码占默认档的最大一块（§4.107/§4.108），而它的两个大卷积已经是 1.9 T MAC/s
（FP32 峰值的一小部分，带宽只有 2–7 GB/s ⇒ 不是带宽受限）⇒ 要再快只能换算术 ⇒ 唯一的
候选是 tensor core。§4.109 把**数值**与**工具链**两关都算清了（数值：权重走 F16 舍入 ⇒
成片 normalized_rmse 0.0054，门槛 0.03，余量 5.6×；工具链：glslang 不实现
`GL_KHR_cooperative_matrix` ⇒ 要手写 SPIR-V）。

**这一轮把工具链关打通了**（手写 SPIR-V 汇编 + `spirv-as`/`spirv-val`）：最小尖刺
（16×16 的 F16 矩阵乘）设备上跑通且与主机**逐位一致**（max_abs = 0），设备报的 11 个形状里
含 `16x16x16 a=f16 b=f16 c=f32 result=f32 scope=subgroup` ⇒ 形状正是卷积要的 ⇒
「真 tensor core，不是软件模拟」（一次矩阵乘 ≤ 0.2 µs）。

**但驱动这条路径有一个约五轮的上限，超过就死等**（fence 60 s 超时、GPU 96%）：卷积要
27 个 tap × 24/12/6 个输入通道组 ⇒ 真实形状远超上限 ⇒ 即便绕过去，累加器在全局内存里
往返的代价（stage3 约 37 GB）也比标量 kernel 整层的 209 ms 还贵 ⇒ **本轮不产生加速**。

⇒ **要做的事（换驱动/换设备之前不用做）**：

1. **在别的驱动上重试这条 kernel**：树里留了能力探针（`src/vulkan/cooperative.rs`、
   `print_cooperative_matrix_shapes`）与逐位一致的尖刺
   （`shaders/spirv/coop_gemm_f16.spvasm`、`cooperative_matrix_gemm_matches_the_host`）⇒
   换一台机器先跑这两个测试；若尖刺过而「五轮」不成问题，卷积 kernel 的设计与三个坑
   （链式算式的 id、tile 切法顺序、行边界的半个 tile）见
   `docs/develop/COMPLETED_NOTES.md` §4.110。
2. **别在没有确认驱动行为之前重写这条 kernel**：它一旦卡住是**不返回**，不是慢 ⇒ 每次实验
   都要带 60 s 的 fence 超时与 GPU 空闲等待，否则后一次测量会被上一次的残留作业污染
   （本轮踩过：GPU 占用 96% 的残留让「steps=1 也挂」的假象出现过一次）。
3. **卷积这条线剩下的空间**在标量 kernel 自己：1.9 T MAC/s、带宽 2–7 GB/s ⇒ 延迟与占用率
   受限 ⇒ 值得试的方向仍是「workgroup 数 / 每 workgroup 的 token 数 / 每轮吃多少输入
   元素」这三个变量（§4.108 量过前两个，第三个只有一轮数据）。

**关联**：TODO-151、`docs/develop/COMPLETED_NOTES.md` §4.107 / §4.108 / §4.109 / §4.110、
`src/vulkan/cooperative.rs`、`shaders/spirv/coop_gemm_f16.spvasm`。

### TODO-151 追加（2026-12-31 续）：卷积 kernel 的分解扫完了 —— tile 的**形状**不是杠杆，**通道数**才是

§4.108 / §4.111 之后，卷积这条线剩下的问题只有一句：**1.9 T MAC/s，离 FP32 峰值还很远，
瓶颈在延迟与占用率**。这一轮把「分解」这个词能拆的变量都扫了：

* **tile 的形状**（`CHUNK` 16→24/32、`(TM,TN)` 4/16→8/8、`CHANNELS` 64→32、
  `TOKENS` 128 + `CHANNELS` 32）⇒ **全是持平或略慢** ⇒ tile 的形状不是杠杆。
* **唯一暴露出来的浪费**：解码器最后一层（96 → **3** 通道）的 tile 覆盖 64 个通道 ⇒
  **21 倍的乘加是白算** ⇒ 换成窄 tile（4 通道）后这一层 **0.101 → 0.048 s（-52%）**，
  端到端约解码的 1%。
* **藏着的浪费不用管**：96 通道的卷积有两个 tile、第二个只有一半是真的（33% 的浪费），
  换成 32 通道的 tile **没有收益** ⇒ 那种浪费和别的 workgroup 的活重叠着，暴露不出来。

⇒ **要做的事**（按性价比排）：

1. **量出 FP32 峰值**：仓库里 1.9 T MAC/s 一直被说成「峰值的一小部分」，但**峰值本身
   没有量过**（13% 那句话是按 48 SM × 128 核 × 2.4 GHz 估的）⇒ **先量峰值**，才知道
   kernel 还剩 2 倍还是 7 倍的空间；一个 FMA 打满的微基准就够（`ncu` 抓不到本仓库的
   Vulkan kernel，只能自己写计时）。
2. **内核里累加器是不是在内存里**：SPIR-V 可见 `acc[m][q]` 是 `Function` 存储类 ⇒ 每次
   `vec4 fma` 前后各一次 load/store ⇒ 若能留在寄存器里，内层循环能瘦一大截。
   ⚠️ 本机的 `spirv-opt --loop-unroll` 对这些循环**不生效**（最小样例也不展开）⇒
   要么在源码里写成具名变量，要么靠驱动自己展开（它大概已经展开了 ⇒ **先量，别先信**）。
3. **staging 的延迟链**：两个 staging 循环在 SPIR-V 里没有展开 ⇒ 每个元素的全局加载
   延迟被串行暴露 ⇒ 方向对，但**直接加 `[[unroll]]` 会让所有层慢 16–41%**（寄存器的
   代价更大）⇒ 要更小心（只展开权重那一段？手动预取四个元素再写共享内存？）。
4. **每 SM 的并发度**：共享内存 8 448 B ⇒ 若每 SM 只有 49 152 B，就是 5 个 workgroup
   （10 warp）；Vulkan **不报每 SM 的共享内存总量** ⇒ 只能靠实验（workgroup 尺寸
   64 → 128 ⇒ `TOKENS` 与线程数绑在一起 ⇒ 得先把 staging 的映射写成一般的形式）。

⚠️ **两个测量口径的坑**（这一轮踩的）：① bench 报的 GB/s **只算输入与输出**，
**权重流量没算**（stage1 的真实流量约 12.4 GB ⇒ ≈112 GB/s）⇒ 「带宽没饱和」这句话在
权重那条流上不成立；② `ncu` 抓不到本仓库的 Vulkan kernel ⇒ 只能「单变量 + 每配置跑两次
+ 跑前等 GPU 空闲」。

**关联**：TODO-151、`docs/develop/COMPLETED_NOTES.md` §4.108 / §4.109 / §4.111、
`shaders/glsl/conv3d_tiled.comp`、`src/vulkan/ops.rs`。

### TODO-151 追加（2026-12-31 续二）：加「诊断用的东西」之前，先问那三句（外加两条）

这一轮往树里加了设备能力探针与手写 SPIR-V 的尖刺（`VK_KHR_cooperative_matrix`），**没有
加速** ⇒ 于是更要问：**它对生产路径有没有干扰** ⇒ **本来有四个，都修掉了**：

1. 尖刺的 pipeline 是「每个设备开箱就建」的那一批 ⇒ **不支持该扩展的设备**上模块创建失败
   ⇒ 那个失败原本直接往上抛 ⇒ **整个 Vulkan 设备路径挂掉，所有模型都失去 GPU**（本机测不出来，
   这台设备支持该扩展）⇒ 现在它跟其它可选 kernel 一样拿占位。
2. 尖刺要**启用 Vulkan 内存模型**（它的 SPIR-V 声明 `OpMemoryModel Logical Vulkan`）⇒ 内存
   模型**改变驱动对每个 shader 的编译** ⇒ 「为了一个诊断改了所有模型 kernel 的编译方式」⇒
   现在**模型跑的那个设备不启用**它（探针只**查询**，查询是只读的），**尖刺的测试自己建一个
   设备**。
3. 启用特性要往 `vkCreateDevice` 的 `pNext` 链里塞结构体 ⇒ 而 Vulkan 1.2 那个结构体当时
   **写在 `if` 分支里面** ⇒ 链里存着它的地址，**分支一结束那块栈就没了** ⇒ 驱动顺着链走时
   **读到已释放的栈** ⇒ **在加载器里段错误**。症状：**随机**崩在「第一个建设备的那个测试」上
   （连着两轮崩的不是同一个测试），**单独跑那个测试是通过的** ⇒ ⇒ **生产路径也走同一段代码**
   ⇒ 模型那个设备创建读的是同一块已释放的栈，只是**碰巧**没被覆盖 ⇒ 能跑 ⇒ 「能跑」不代表「对」。
4. 文档里那句「生产设备不启用内存模型」**一开始是假的**：1.2 那条路径无条件写了它 ⇒ ⇒
   「这条干扰其实没修掉」⇒ 现在两个路径都按 `diagnostics` 门控，**并加了一条测试**钉住这件事
   （生产设备与诊断设备各建一次，断言前者没开那两个特性）。

⇒ ⇒ **给下一个人**：往树里加诊断用的东西（探针、尖刺、实验 kernel）时，问三遍：① 它会不会在
**别的设备**上失败？② 它会不会改变**生产路径**的行为（启用的特性、编译方式、pipeline 的建法）？
③ 它的失败会不会**牵连别人**？⇒ 再加两条：④ **「单跑通过」不等于「没问题」**（随机崩的 bug
要整套跑才抓得到）；⑤ **文档里的断言要有一条测试钉着**，否则它会悄悄变成假的。⇒ 参考 §4.110 的 ⑦。

### TODO-151 追加（2026-12-31 续三）：往「开箱就建的那一批」里加 slot 之前，先问两句

窄 tile（输出通道 ≤ 4 的卷积用窄 tile）是**加进生产路径**的东西 ⇒ 它引出两个问题，**两个都
在合并之后才查出来**：

1. **失败怎么办**：窄 tile 的 pipeline 在「每个设备开箱就建」的那一批里 ⇒ 创建失败会**直接
   往上抛** ⇒ **整个 Vulkan 设备路径挂掉，所有模型都失去 GPU** —— 而它**只服务输出通道 ≤ 4 的
   卷积**，绝大多数模型根本用不到 ⇒ 比例上是坏的。⇒ 现在它**拿占位**，运行时的选择逻辑**会退**
   到宽 tile（**同样的数字**，只是多算几十个通道扔掉）⇒ 设备路径活着。
2. **什么时候才知道答案**：pipeline 是**第一次 dispatch 时**才构建的 ⇒ 「设备建出窄 tile 了
   没有」这个标志在第一次卷积时**还是 false** ⇒ **第一次走宽 tile**（21 倍白算）⇒ 现在
   `Conv3dRuntime::new` 就把 pipeline 建好。

⚠️ **第 1 条与 §4.110 的 ⑦ 第 1 条是同一类坑，而那条教训正是在 #527 上学到的** ⇒ ⇒ **同一个
坑在下一个分支上又踩了一次** ⇒ ⇒ **教训要写成规则**：凡是往「开箱就建的那一批」里加 slot，
先问「失败怎么办」；再问「我什么时候才知道能不能用」。

⇒ ⇒ **给下一个人**：**「失败怎么办」与「什么时候才知道答案」是两个问题**，两个都要问。

### TODO-153: 别的模型还没拿到「缓冲区跨调用复用」那一份收益 —— 先量，再改

**状态**：⚠️ 待量。（2026-12-28 在 Wan2.1 设备路径那一轮收尾时带出）

**背景**：这一轮把投影的输出**直接写进调用方的缓冲区**，共享层为此多了两个入口
（`Linear::forward_group_into` 与 `LinearExecutor::run_group_into`，**按引用**收缓冲区），
而**旧的那两个入口一个字没改** ⇒ 直接调用 `run_group` 的 13 个模型文件一行没动
（aion、audio8、cohere_asr_v2、ming_image、flung、gemma4、hy_simulmt ×2、lfm3、
minicpm5_moe、motubrain2、qwen3、yue2）。

⇒ **但三份收益不是人人都拿到**：

| 收益 | 谁拿到了 |
|---|---|
| ① 去掉 executor 内部 staging 中转那一遍（设备路径上整块输出的 memcpy） | **人人有份** |
| ② 模型侧累加器那一遍（Wan 分块拼接才有） | 只有 Wan |
| ③ **缓冲区跨调用复用 ⇒ 不再每次新建/丢弃/重新缺页** | **只有 Wan** |

③ 的门槛是**单次投影输出 > 32 MiB**（glibc 的 mmap 阈值上限）：小于它，分配器把那块
留在堆里，下一次直接复用 ⇒ 没有「还给系统、再一页一页重新缺页」的问题。

**已经能确定的两头**：

- **LLM 形状的那些不是问题**：它们的投影按块走（`qwen3` 的 executor `max_rows` 就是
  `PROJECTION_ROWS = 128` 行 ⇒ 宽度 4096 时单次输出 **2 MiB**，离阈值差一个数量级；
  `hy_simulmt`、`audio8` 是逐 token 的，`cohere_asr_v2` 按 executor 的 `max_rows` 分块）
  ⇒ **不必改**。
- **扩散形状的那些是候选**：`ming_image` 一次投影的 rows 是**全部 token**、宽度是模型
  宽度 ⇒ 很容易越过阈值（本机没有它的权重 ⇒ 量不了 ⇒ 就是下面第 1 条要量的）。

**要做什么**：

1. **量**：对每个直接调用 `run_group` 的模型，算出它**单次调用**的投影输出字节
   （分块后的行数 × `n_out` × 4），列出越过 32 MiB 的那些。本机有权重的是 audio8、
   cohere_asr_v2（Search-ASR）、hy_simulmt（Hy-MT3）、minicpm5_moe、qwen3（Qwen3.8/4）、
   yue2；**aion、flung、gemma4、lfm3、ming_image、motubrain2 的权重本机没有** ⇒
   要么在有它们的机器上量，要么按它们的配置上限算。
2. **改**：越过阈值的那些，改用按引用的入口（`run_group_into` / `forward_group_into`），
   并**让模型自己持有那批缓冲区**（像 Wan 的 `Buffers` 那样跨调用复用）⇒ 少一遍缺页。
3. **注意**：这是**逐个模型**的改动，不是一个共享层的改动 ⇒ 每个模型都要自己验一遍
   （那 13 个模型的输出哈希本机没有基线 ⇒ 先记基线再改）。

**关联**：TODO-151（那三份收益的账）、`docs/develop/COMPLETED_NOTES.md` §4.75。

### TODO-154: MiniCPM-o 4.5 的对齐和实时验证

参考[独立对照与实测](../../tools/oracle/minicpmo/validation.md)和[使用说明](MINICPMO.md)。以下各项仍需验证或实现。

- 定位 Q4_K_M 原始语言隐藏行相对 L2 超过 0.05 的来源，以及 Q8_0 在 CPU 上首个语音码与参照分叉的原因。继续比较有图像和参考音时的双工决策与句尾截断。
- 逐档验证 Q4_K_M、Q8_0 以外的语言权重。原始完整 safetensors 尚无运行时加载器。
- 在 Apple M3 Max 之外验证 Vulkan 设备路径和性能。评估 TTS 解码、音高、激励和波形重建剩余的 CPU 工作。
- 补充真实麦克风、扬声器和视频连续采集的测试，验证回声消除和自动打断。两次不限速回放曾触及麦克风队列上限，需用长会话复测流控和取消延迟。
- 扩充音色复刻的说话人与录音环境。现有相似度检查只用了两个本地合成音的短句。


### TODO-142: dots.scribe-mini 的解码约束与量化都还缺

**状态**：⚠️ 部分已还，其余未排期。（2026-12-24 的 dots.scribe-mini 适配收尾时
带出；协议、转换器、CLI 与 HTTP 路线已落地，见
`docs/develop/DOTS_SCRIBE.md`）

**已还的：JSON 语法约束**（2026-12-27，下面第 1 条）。上游把答案的 schema 编译成
XGrammar 语法再遮蔽 logits；引擎这一侧把它做成**字节级 DFA**（`grammar.rs`）：
答案的每一个字节都过一遍自动机，一个状态一张词表掩码，掩码按状态缓存。上游钉的
`xgrammar==0.1.33` 在 Windows 上有轮子，装进 `models/.venv` 就能当**对照**用——
引擎的掩码与它的**逐位相同**（见下面的「怎么确认」）。dots.scribe 这一路默认
开着，`--no-json-grammar` 关掉。

**已还的：防复读**（2026-12-26，下面第 2 条）。上游的 `TextGuard` 逐条搬进
`src/models/dots_scribe/guard.rs`，接在解码循环新增的一个**可选** logits 钩子上
（`Qwen3Session::generate_with_asr_trace_and_processor`；其它调用方全传 `None`，
数字不变）；dots.scribe 这一路默认开着，`--no-text-guard` 关掉。

**怎么确认搬对了**：期望值全部来自上游自己的代码，不另写第二份实现——手挑的
边界用例逐个钉死，再加 400 条随机回答（35 629 个 token、7 693 次处罚）逐步对比
（`tools/oracle/dots_scribe/guard_cases.txt`）。然后做一遍**变异检查**：把移植
故意改错 19 处，测试必须报错——第一版漏了 4 处真漏洞（16 token 的长模式、只看
最近 48 个 token 的窗口、第三个片段写到和第二个一样长就停、三个 token 的
顺序），补完才收（19 处里 17 处被抓，剩下 2 处是改了也不变的等价变异）。

**语法约束的对照**（2026-12-27）：上游的 `xgrammar==0.1.33` 装进 `models/.venv`
（`tools/oracle/dots_scribe/requirements.txt`），拿它自己编出来的语法当标准：
* **521 条整串**逐字节对（`grammar_cases.txt` 的 `S` 行：XGrammar 接受前几个
  字节、整串是不是一个完整答案）；
* **193 条合成用例**（`T`/`E` 行）：真实词表里没有的 token——半个多字节字符、
  过长编码、含 NUL 的 token——问 XGrammar 允不允许；
* **125 次游走、7 859 步**（`W` 行）：每一步 XGrammar 的掩码与引擎的**逐位相同**
  （掩码的 SHA-256）；
* 变异检查：把移植故意改错 19 处，18 处被抓（剩下 1 处在只有分词器的那条路径上，
  由上面的游走回放抓住）。

**实测**：正常录音开/关 guard 的答案逐字节相同、一次不触发；一段 40 遍
「buffalo」的录音，关 guard 时贪心解码停不下来（3000 token 预算跑满，553 秒，
答案不闭合、0 个片段），开 guard 47 秒出一份合法转写。代价：音频里真的在重复
时，转写会提前收尾（40 遍只留 25 遍）——这是上游的设计取舍。数字见
`tools/oracle/dots_scribe/validation.md`。

**现象**：`dots.scribe-mini` 的答案是一个 JSON 对象，上游在**解码**上还有
两件引擎做不到的事：

1. **XGrammar 的 JSON 约束**——上游把答案的 schema 编译成 XGrammar 语法，
   用它遮蔽 logits（`dots_scribe/mini_decoding.py` 的
   `xgr.contrib.hf.LogitsProcessor`）。仓库的 venv 里没有 XGrammar，引擎也
   没有「语法约束采样」这个东西。
2. **防复读**——上游的 `TextGuard` 是一个 logits processor：它在 `text`
   值里看到重复的后缀就把下一次出现的概率压下去；它还压掉「第三个完全
   一样的片段」。~~引擎的贪心解码没有 logits processor 的钩子。~~ **已还**
   （见上）。

⇒ 没有 XGrammar，引擎这一路的答案**可能不是合法 JSON**（`strict_json_ok`
会是 `false`）。对拍时 XGrammar **两侧都关着**，所以对拍比的是模型行为，
不是解码器差别。

**还欠的**：

1. **语法约束采样**（引擎侧）——仓库里没有任何「按语法遮蔽 logits」的原语。
   要做的话，最小的形状是一个**增量式**的 JSON 状态机：每步给合法 token
   集合打掩码。XGrammar 是现成的实现，但它是 Rust 侧没有的 Python 依赖；
   自己写一个 JSON 子集的增量状态机是可做的（上游的 schema 只用对象、
   数组、字符串、数字、整数五种类型），但要接进 `src/ops/generation_runtime.rs`
   的采样路径。
2. **防复读**（引擎侧）——比第 1 条小得多：一个「最近 48 个 token 里某个
   token 出现 12 次以上就罚它」+「最近 16 个 token 是某个短模式的 3–4 次
   重复就罚它」的 logits 处理器。仓库的采样路径需要一个新的钩子。
3. **量化档**——上游只发布 BF16。
   - **Q8_0：已量**（2026-12-26）。`--quant q8_0` 第一次真跑：文本塔
     4.07 GB → **2.17 GB**，音频塔 642 MB → **356 MB**。三段录音上主机的答案与
     BF16 档**逐字节相同**，设备上的答案与主机**逐字节相同**（音频塔也走
     设备）；空载下 CPU **更快**（7.17 s 的录音 15.8 s，BF16 是 25.2 s）。
     音频嵌入与 BF16 档差 **1.5%**（相对 L2）——那是量化本身，不是缺陷。
     逐条的数字在 `tools/oracle/dots_scribe/validation.md`。
     **这一档还没量的**：HTTP、`--compute auto`、中文、长录音。
     顺带记一条教训：和编译抢着 CPU 量出来的耗时是**反的**（Q8_0 读成
     52.8 s、BF16 43.0 s）——量耗时必须在空载下量。
   - **Q4_K_M**：转换器没有 k-quants，还没接。配方照 ACE-Music 那条
     （见 TODO-140 第 3 条）。
4. **长录音**——上游的上下文是 81 920 token（音频、时间标记、提示词与输出
   共享），默认输出预算 22 000 token；仓库的 CLI 默认 `--max-tokens` 远小于
   那个数，长会议需要显式给。
5. **设备路径**——文本塔在设备上（仓库既有的 `qwen3vl` 设备会话），音频塔的
   Transformer 与 projector 也走设备（卷积栈留在 CPU 上，答案逐字相同，详见
   [`QWEN3_ASR.md`](QWEN3_ASR.md) §4.8）。输出预算在设备上**不再是硬上限**了：F16 那一档的 KV 缓存按**层**
   分到 arena 之外的 buffer 里（arena 只剩注意力的分数与激活，**不再随容量增
   长**），剩下的上限是**显存**（RTX 3060 Ti 上 `--max-tokens` 60 000 **通**，
   70 000 报 `Out of GPU memory`；上游的默认预算 22 000 当然装得下）。`--kv-cache
   f32` 那一档仍在 arena 里，上限还是 ≈ 17 600（见
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §3.27）。

上面第 1、2 条**已经还了**（2026-12-26/27，见上面的「已还的」两段）：防复读是
`guard.rs`，JSON 语法约束是 `grammar.rs`（上游那份 schema 的字节级 DFA，接在
同一个 logits 钩子上、排在防复读之后，与上游的 processor 顺序一致；它只管
dots.scribe 这一族的 schema，不是通用的「按语法采样」原语）。两条都默认开着，
各有一个 `--no-text-guard` / `--no-json-grammar` 可以关掉。

**关联**：`src/models/dots_scribe/`（协议层；`guard.rs` 是防复读、`grammar.rs` 是语法约束）、
`src/ops/generation_runtime.rs`（采样路径）、
`src/app/asr/dots_scribe.rs`（CLI）、`src/app/server/mod.rs`（HTTP）、
`tools/converter/dots_scribe/`（转换器）、
`tools/oracle/dots_scribe/`（对拍）、TODO-140（Q4_K_M 的配方）、
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §3.27（设备 arena 的容量上限）。

### TODO-147: VoxCPM2 合成延迟与长句停点

2026-12-16 在 Apple M4（16 GiB，4 线程）用 `3640eac`、BF16、10 步、
seed 123 跑 `greeting`。关闭跟踪后，16 块音频共 2.56 秒，HTTP WAV 热请求
两次均值为 CPU 21.55 秒、Vulkan 10.87 秒。按耗时除以音频时长计算，
实时率分别为 8.42 和 4.25，持续实时合成需要降到 1 以内。

- [ ] **先测扩散循环的同步开销。** 每块的第一个 Euler 步跳过模型求值，余下
      9 步各调用一次 [`Dit::predict`](../../src/models/voxcpm2/network.rs)，依次执行
      输入投影、DiT 主干和输出投影。
      [设备路径](../../src/models/voxcpm2/network/transformer/device.rs)每段都提交并读回，
      CPU 拼接两路输入、截取输出并做 CFG 和 Euler 更新。仅这三段就有
      16 × 9 × 3 = 432 次提交，生成阶段共 655 次。主干每次读回 22 行，
      输出投影只用每路的最后 4 行。先计时区分计算与等待，再试把两次投影、
      输入拼接和主干放进同一命令缓冲区，只读回两路预测。若同步等待仍占大头，
      再将 CFG 和 Euler 更新留在设备上。用端到端耗时验证收益，提交次数占比
      不能直接推算耗时占比。
- [ ] **分开测解码和冷启动。** [AudioVAE](../../src/models/voxcpm2/mod.rs)
      在 CPU 上解码，流式路径每块同步调用 `decode_chunk`。测首块延迟和整段
      解码耗时，再决定是否将卷积移到设备。另测权重转置、上传和 KV 分配，
      严格 Vulkan 启动需准备约 4.28 GB 静态数据，短句 `natural` 的单次 CLI
      含加载耗时 9.85 秒，高于 CPU 的 6.52 秒。复用权重只惠及后续请求。
- [ ] **优化时保留独立生成对照。** `journey` 第 7 块的语义差异与 FSQ 第 243 列
      （从 0 起）变化一档吻合。生成的音频块会作为下一步输入，舍入误差可能
      逐步放大。官方在 48 块停止，CPU 为 47 块，Auto 和 Vulkan 为 49 块，
      每块相差 160 毫秒。**这组块数是 Apple M4 的记录，换主机会变**：
      2026-12-26 在 x86-64（Intel Core Ultra 5 125H）用同一份 BF16 权重重跑
      `greeting`，官方与 Auto、Vulkan 都是 16 块，**CPU 是 15 块**——分叉点在
      第 7 块（前 6 块的语义相对误差约 1.2e-07，第 7 块跳到 7.3e-03，
      正是那次 FSQ 档位翻转），随后逐块放大，第 14 块的停止判定翻转。
      同一台机器上逐块回放官方历史的 16 块时，CPU 的潜变量相对 RMSE 是
      4.81e-05、Vulkan 是 3.42e-05，停止判定零分歧 ⇒ 分叉来自自由生成时的
      单次离散翻转，不是实现错误。先对照量化前的值与舍入边界，再用相同历史
      逐步重放定位误差。`greeting` 的设备路径也要复查潜变量和停止分数。沿用
      [原容差和完整长度检查](../../tools/oracle/voxcpm2/validation.md#longer-speech)，
      单步重放通过后仍须验证独立生成，不能裁剪波形或放宽阈值。

按[计时说明](../../tools/oracle/voxcpm2/README.md#timing)分别跑 `--case natural`
和 `--case greeting`，对比 CPU、Auto、严格 Vulkan 的单次 CLI、服务首请求、
后续 WAV 和流式整段耗时。另开跟踪核对[提交与传输计数](../../tools/oracle/voxcpm2/performance.json)。

### TODO-149: Qwen3 的设备 decode 只跑到显存的 10% —— Q8_0 投影核在宽输出上塌了

量屏障的时候量出来的东西比屏障本身大得多。

#### 事实一：decode 的字节率只有显存的 10%

Qwen3-0.6B（1024 宽 / 28 层 / n_ff 3072 / Q8_0 权重）的 decode 每 token 要读
**整份权重**：

| 每层 | 权重个数 |
|---|---|
| QKV（1024 → 16×128 + 8×128 + 8×128） | 4.19 M |
| AttnOut（2048 → 1024） | 2.10 M |
| GateUp（1024 → 2×3072） | 6.29 M |
| Down（3072 → 1024） | 3.15 M |
| **每层合计** | **15.73 M** |

28 层 = 440 M 个 Q8_0 权重 = **468 MB**（head 不在设备上，见下）。
RTX 3060 Ti 上实测 GPU 时间 **15.1 ms/token** ⇒ **31 GB/s**。
这张卡的峰值是 448 GB/s，一次普通顺序读能拿到 ~300 GB/s ⇒ **设备 decode 只跑到
可达到的 10%**。CPU 那边同样这些字节要 25.4 ms/token（18 GB/s，走系统内存），
所以设备只有 CPU 的 **1.7 倍**字节率，而显存的带宽是主机内存的十几倍。

⚠️ **「10%」是这张卡（RTX 3060 Ti）的数字，不是设备的**（2026-12-28 补）：
同一个形状在 NVIDIA 独显机器上能跑到 **153–351 GB/s** ⇒ 落差来自**这张卡的 L2 装不下
那几 MB 权重**（事实三 + 事实十）⇒ 换一张卡结论就要重测。

#### 事实二：越宽的投影，字节率越差（同一个核）

> **（2026-12-31 更正：这一节和下一节的绝对数全是错的 —— 探针的权重在系统内存里，
> 核是过 PCIe 读的。见下面的事实十四。表留着，是因为「哪一列」还有用；
> 「多少 GB/s」那一列不要引用。）**

微基准（`vulkan_q8_projection_kernels_on_the_decode_shapes`，rows=1，64 次
dispatch 取最小；三个核各量一遍）：

| 形状 | 权重 | cooperative（decode 用的） | row | tiled（prefill 用的） |
|---|---|---|---|---|
| 1024 × 1024 | 1.11 MB | 13.0 µs（86 GB/s） | 44.8（25） | 48.3（23） |
| 1024 × 2048 | 2.23 MB | 19.7 µs（113 GB/s） | 63.9（35） | 77.0（29） |
| 1024 × 3072 | 3.34 MB | 160.6 µs（**21 GB/s**） | 502.4（7） | 615.0（5） |
| 1024 × 4096（QKV） | 4.45 MB | 365.1 µs（**12 GB/s**） | 967.6（5） | 952.8（5） |
| 3072 × 1024 | 3.34 MB | 165.1 µs（20 GB/s） | 365.1（9） | 460.4（7） |

**cooperative 是三个核里最快的，decode 已经用它了** ⇒ 换核不是答案。
按模型算：**QKV 那一次投影 365 µs × 28 层 ≈ 10.2 ms，就是 15.1 ms 里的 68%。**

#### 事实三：断崖在**工作集**，不在列数

> **（2026-12-31 更正：那个「断崖」不是 L2 的，是 PCIe 的。权重在系统内存里时，
> 装得进 L2 的小权重被缓存住（快），装不下的就每次过 PCIe（慢 14 倍）——
> 换成设备内存后同一个核在 1024×3072 与 1024×4096 上是 170 / 162 GB/s，没有断崖。
> 见事实十四。）**

| 形状 | 列数 | 权重 | 字节率 |
|---|---|---|---|
| 256 × 4096 | 4096 | 0.35 MB | 73 GB/s |
| 512 × 4096 | 4096 | 0.70 MB | 118 GB/s |
| 1024 × 2048 | 2048 | 2.23 MB | 113 GB/s |
| 1024 × 3072 | 3072 | 3.34 MB | **21 GB/s** |
| 2048 × 2048 | 2048 | 4.45 MB | **9 GB/s** |
| 3072 × 1024 | 1024 | 3.34 MB | **20 GB/s** |

列数一样（4096）而工作集小 ⇒ 快；工作集一样而列数不同 ⇒ 一样慢。
断崖在 **2.2 MB 与 3.3 MB** 之间 —— 那是 L2 装不装得下权重的地方。
装得下时是 113–118 GB/s（**这已经是核自己的天花板，不是 L2 的**）；
装不下时掉到 9–21 GB/s（DRAM + 扇区浪费）。

⇒ 两个独立的损失：**核的天花板只有 ~120 GB/s**（离 L2 能给的差一个量级），
**装不进 L2 时再掉一个量级**。

#### 事实十四：**探针的权重在系统内存里 —— 那些绝对数是 PCIe 的，不是核的**（2026-12-31）

PR #520 查 Qwen3.5 的词表投影时抓到一个东西，顺着查下去发现它污染了**这一整节里
所有微基准**：**探针用 `upload_static` 上传合成权重**，而 `upload_static` 要的是
`HOST_VISIBLE | HOST_COHERENT`（优先 `HOST_CACHED`）的内存类型。

这台机器（RTX 3060 Ti）的内存类型是：

| 类型 | 堆 | 大小 | 标志 |
|---|---|---|---|
| 1 / 2 | 0 | 8024 MB | `DEVICE_LOCAL` |
| 3 | 1 | 16043 MB | `HOST_VISIBLE \| HOST_COHERENT` |
| **4** | 1 | 16043 MB | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` ← **`upload_static` 选的是这个** |
| 5 | 0 | 8024 MB | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`（没有 `HOST_CACHED`，选不上） |

⇒ **探针的权重落在 16 GB 的系统内存堆里** ⇒ **核每读一次权重都过 PCIe**。
而**模型的权重本来就在显存里**（`UploadedBuffers::upload` 走
`upload_device_static`）⇒ **探针量的不是模型跑的那条路**。

**同一个核、同一份权重，只换权重放在哪种内存里**（`the_weight_memory_basis_of_a_probe`，
Q8_0 cooperative 核，5 遍取中位数）：

| 形状 | 权重 | host 可见 | 设备内存 | 比值 |
|---|---|---:|---:|---:|
| 1024 × 1024 | 1.11 MB | 11.8 µs | **9.1** | 1.30× |
| 1024 × 4096 | 4.45 MB | 395.7 µs | **27.5** | **14.4×** |

⇒ **小权重只差 1.3×**（1.11 MB 装得进 L2：第一次过 PCIe 之后就缓存在卡上了），
**大权重差 14.4×**（4.45 MB 装不下，每次都过 PCIe）⇒ **这正是事实三那个
「2.2 MB 与 3.3 MB 之间的断崖」的成因 —— 它不是 L2 装不下权重，是 L2 装不下
*系统内存里的* 权重。**

**修法**：六个计时探针的权重改成 `upload_device_static`（模型走的就是这条）。
**下面这些表是改完之后量的**（RTX 3060 Ti，5 遍取中位数）。

**Q8_0 的三个核**（`vulkan_q8_projection_kernels_on_the_decode_shapes`，rows=1，µs）：

| 形状 | cooperative（decode 用的） | row | tiled（prefill 用的） | 旧表里的 cooperative |
|---|---:|---:|---:|---:|
| 1024 × 1024 | **10.4** | 40.1 | 42.5 | 13.0 |
| 1024 × 2048 | **14.5** | 39.6 | 46.5 | 19.7 |
| 1024 × 3072 | **19.7** | 50.9 | 73.4 | **160.6** |
| 1024 × 4096 | **27.4** | 52.6 | 75.5 | **365.1** |
| 2048 × 2048 | **27.7** | 105.6 | 106.0 | — |
| 3072 × 1024 | **26.0** | 136.2 | 143.4 | **165.1** |
| 256 × 4096 | 15.1 | **12.2** | 20.5 | — |
| 512 × 4096 | **16.0** | 20.7 | 36.8 | — |

⇒ **cooperative 仍然是最快的那个**（除 256×4096），**但宽形状上旧表把差距放大了
6–13 倍**（1024×4096：365.1 → 27.4 µs）⇒ **「越宽越差」这个结论是错的**
（10.4 → 27.4 µs，宽度翻 4 倍时间只翻 2.6 倍）。

**K-quant 的核**（`vulkan_kquant_projection_kernels_on_the_decode_shapes`，rows=1，µs；
`—` 是这个格式没有那个核）：

| 形状 | Q2_K row | Q3_K row | Q4_K row / coop / pairs | Q5_K row / coop / pairs | Q6_K row / pairs |
|---|---:|---:|---|---:|---|
| 1024 × 256 | 18.9 | 42.9 | 19.6 / 9.4 / **8.1** | 20.1 / 9.6 / **8.2** | 23.8 / **13.5** |
| 1024 × 512 | 19.1 | 43.0 | 19.6 / 10.9 / **8.3** | 20.3 / 11.0 / **8.3** | 23.5 / **13.1** |
| 1024 × 1024 | 19.1 | 43.2 | 20.4 / 13.3 / **8.3** | 20.5 / 13.4 / **9.2** | 24.2 / **13.7** |
| 1024 × 2048 | 19.6 | 42.6 | 20.3 / 16.6 / **9.5** | 20.3 / 16.5 / **9.2** | 24.1 / **13.8** |
| 1024 × 3072 | 19.2 | 56.2 | 20.4 / 22.2 / **10.1** | 21.1 / 22.1 / **10.4** | 24.9 / **14.4** |
| 1024 × 4096 | 19.2 | 66.6 | 20.7 / 27.1 / **10.6** | 22.4 / 26.7 / **11.4** | **24.0** / 25.4 |
| 2048 × 2048 | 35.2 | 80.4 | 41.3 / 28.8 / **14.8** | 43.8 / 31.2 / **16.7** | 42.5 / **41.2** |
| 256 × 4096 | 7.9 | 14.9 | 7.3 / 9.7 / **5.0** | 7.0 / 9.1 / **5.3** | 9.2 / **7.3** |
| 512 × 4096 | 11.4 | 31.2 | 11.3 / 15.0 / **7.1** | 11.4 / 14.7 / **7.3** | 14.3 / **10.1** |
| 3072 × 1024 | 50.8 | 121.2 | 54.4 / 33.2 / **19.3** | 55.8 / 33.5 / **19.3** | 66.3 / **34.1** |
| 3072 × 512 | 50.5 | 121.6 | 53.9 / 25.9 / **18.0** | 55.1 / 26.4 / **18.8** | 66.1 / **33.1** |

四条结论：

① **pairs 核在这台设备上、在这张表的每一个形状上都是最快的**（Q4_K 比 cooperative
快 **1.16–2.56×**，Q5_K 快 **1.17–2.34×**；Q6_K 也快，只有 1024×4096 打平），
**而稠密模型的 decode 永远走不到它**（`enable_paired_k_quants` 只有 MoE 模型调）
⇒ **这是下一条待办**（见 TODO-150 末尾新开的那条）。
**注意这张表比 2026-12-28 那张（125H 核显）更硬**：那一台是统一内存，探针的
权重本来就在显存里，所以**那张表是对的**；这一台是独显，**旧数是 PCIe 的**。

② **按设备选 cooperative 的那张表（`default_kquant_cooperative_columns`）不用改**
—— **它是比值，PCIe 的代价两个核一起付**：

| 输出列数 | 3060 Ti 旧（host 基准） | 3060 Ti 新（设备内存） |
|---|---:|---:|
| 256 | 2.07 | 2.09 |
| 512 | 1.91 | 1.80 |
| 1024 | 1.50 | 1.53 |
| 2048 | 1.17 | 1.22 |
| 3072 | 0.93 | 0.92 |
| 4096 | 0.86 | 0.76 |

⇒ **分界点没动**（2048 与 3072 之间）⇒ PR #516 的结论站得住。

③ **Q3_K 仍然是慢的那个**（43 µs vs Q4_K row 的 20 µs，同形状 2.1×），
Q2_K **不慢**（19 µs，与 Q4_K 的 row 核一样）⇒ 「Q3_K 的 row 核按字读权重」
那条待办的前提还在。

④ **端到端的数一个都不用改**：那些是真模型跑的，权重在显存里。

**新开的问题**：事实一那个 **15.1 ms/token（31 GB/s）** 现在解释不通了 ——
按设备内存下的字节率，Qwen3-0.6B 每 token 的 468 MB 权重应该 3–4 ms 读完，
而旧表那句「QKV 365 µs × 28 层 ≈ 10.2 ms，占 68%」用的是 PCIe 上的数
（真数是 27.4 µs × 28 ≈ 0.8 ms）。**剩下的 ~11 ms 不在投影的权重流量里**
⇒ 嫌疑是 **784 次 dispatch 的固定开销**（每次 ~14 µs 就够 11 ms）或注意力 / KV
那一侧 ⇒ **这是下一个该量的东西**，不是这条 PR 的范围。

#### 事实十六：**decode 的时间不在权重流量里，在 dispatch 的数量里**（2026-12-31）

事实十四留的那个问题有答案了。**量法**：`RUST_GPU_DISPATCH_TRACE=2` 给出**有序的**
dispatch 序列（`dump_dispatch_log`，Qwen3 文本路以前只 dump 计数、不 dump 顺序，
这一条把它补上了），`RUST_GPU_SUBMIT_TRACE=1` 给出提交与 fence 等的拆分，
`RMI_QWEN3_DECODE_PROFILE=1`（新加）给出**主机侧的三段拆分**：
① 设备前向、② KV delta 提交到主机的 shadow cache、③ logits 拷贝。

**RTX 3060 Ti，Qwen3-0.6B-Q4_K_M.gguf，Vulkan 设备路径**：

**每个 decode token 的 dispatch 序列**（`dump_dispatch_log`，28 层 + lm_head）：

| | 次数 | 占比 |
|---|---:|---:|
| `quantize_q8_k` | **141** | **46%** |
| `q4_k_pairs` / `q6_k_pairs`（投影） | 141 | 45% |
| `silu_mul` | 28 | 9% |
| **合计** | **310** | |

⇒ **每 token 310 个 dispatch，每个后面跟一次全屏障**。

**每层 11 个**（模式稳定，28 层一样）：5 个 `quantize_q8_k` + 5 个投影 + 1 个
`silu_mul`。**5 个量化里有 3 个是重复的**：Q、K、V 三个投影读**同一个**激活
（attention 的 norm 输出），却**各自量化了一遍**（dispatch log 里是连续三个
`quantize_q8_k grid=4x1x1`）。⇒ **每 token 少做 56 个量化 dispatch 就等于少
56 次屏障**（18%）。

**时间分布**（同一台机器，同一个模型；`RMI_QWEN3_DECODE_PROFILE=1`）：

| 段 | 每 token |
|---|---:|
| 设备前向（录制 + 提交 + 等） | **6.6 ms** |
| 其中：GPU 执行 | ~2.9 ms |
| 其中：主机录制 310 个 dispatch | ~0.6 ms |
| KV delta 提交到主机 shadow cache | 0.10 ms |
| logits 拷贝（993 KB） | 0.02 ms |
| 主机上的贪心采样（扫 248320 个 f32） | 0.13 ms |

⇒ **事实一那个 15.1 ms/token 现在解释通了**：它是**旧设备路径**的数（那时 784 个
dispatch/token、没有 pairs 核、权重还在 PCIe 上读）。**pairs 核 + 设备内存之后
同一个模型是 6.6–7.8 ms/token**（Q4_K_M，113–135 t/s）⇒ **比事实一那个数快 2–2.3×**。

##### 更正（2026-12-31 当天）：**第一版的「GPU 只跑 2.9 ms」是算错了**

那 2.9 ms 是**把 fence 等的时间除以全部 335 次提交**算出来的 ⇒ 而 **326 次提交是
加载期的权重上传**（每个权重一次 transfer 提交）⇒ 那些提交几乎不做事，
把它们平均进去就把 decode 的 GPU 时间摊薄了 30 倍。

**正确的数**：**decode 期间只有 10 次提交**（每 token 一次，28 层一次提交）
⇒ 用两次运行相减（`--max-tokens 1` 与 `--max-tokens 40`）：

| | 提交数 | fence 等总计 |
|---|---:|---:|
| 加载 + 1 个 token | 326 | 118.9 ms |
| 加载 + 40 个 token | 335 | 185.1 ms |
| **差（39 个 token）** | **9** | **66.2 ms** |

⇒ **GPU 执行 ≈ 7.4 ms/token**（不是 2.9）⇒ **decode 的时间基本上全在 GPU 上**
⇒ **（2026-12-31 当天晚些时候又更正一次两个数：）**
① **7.4 ms 是整个 decode step 的墙钟**，其中**设备等是 6.0 ms**
（`RUST_GPU_SUBMIT_TRACE`：41 个 token 的跑比 1 个 token 的跑多等
353.0 − 113.4 = 239.6 ms ⇒ ÷ 40 = **5.96 ms/token** ⇒ 占 step 的 **81%**）⇒
**GPU 是瓶颈，host 不是**（host 侧的三段加起来只有 0.1 ms/token）；
② **权重流量是 390.8 MB，不是 263 MB** —— **263 MB 只是 28 层**
（28 × 9.40 MB），**lm_head 还有 127.6 MB**（151936 × 1024 的 Q6_K）
⇒ 每 token 读 **390.8 MB** ⇒ 按 7.4 ms 算是 **53 GB/s**，不是 35 GB/s。
**结论不变**：**28 层那 263 MB 落在核的冷读速率上**（37–44 GB/s ⇒ 6.6 ms），
**lm_head 的 grid 很大（9496 个 workgroup）读得更快**（127.6 MB ⇒ ~1.3 ms）
⇒ 两者相加 ≈ 7.9 ms ≈ 量到的 7.4 ms ⇒ **瓶颈仍是层投影的冷读**，
**但「35 GB/s」这个数是错的**（它拿 28 层的流量除以包含 lm_head 的时间）。

##### 瓶颈是什么：**核读冷权重的速率**

`the_kernel_rate_over_a_cold_weight`（新加的探针）**轮着读 8 个不同的矩阵**
（每个 0.6–4.7 MB，总量远超 L2）—— 这就是模型读每一层的样子：

| 形状 | 热（同一个矩阵，连读 64 次） | 冷（8 个矩阵轮着） | 差 |
|---|---:|---:|---:|
| Q4_K 1024×1024 | 57 GB/s | **37 GB/s** | 1.54× |
| Q4_K 3072×1024 | 72 | **44** | 1.64× |
| Q4_K 3072×8192 | 134 | 128 | 1.05× |
| Q5_K 1024×1024 | 62 | **41** | 1.51× |
| Q5_K 3072×1024 | 99 | **55** | 1.80× |
| Q5_K 3072×8192 | 131 | 131 | 1.00× |

**模型的投影就在这些形状上**（Q 1024→2048、K/V 1024→1024、attn_out 1024→1024、
gate_up 1024→6144、down 3072→1024）⇒ **模型实测的 35 GB/s ≈ 核读冷权重的
37–44 GB/s** ⇒

⇒ **模型已经跑在核读冷权重的速率上** ⇒ **瓶颈不是字节总量，也不是 dispatch 的
个数，而是「一个冷的矩阵要多久读完」**（核的访存模式：每个 workgroup 读 16 个
输出列的块，跨列的步长很大 ⇒ DRAM 的行命中率低；而且工作集小 ⇒ 并发读不够，
打不满带宽）。

⇒ **「去掉重复的量化」量了：不是答案**（见下面那条待办）⇒ **下一刀在访存模式上**，
不在 dispatch 的个数上。

⇒ **（2026-12-31 当天晚些时候补两条与「下一刀」有关的量：）**
① **Q+K 合进一个 dispatch 是小赢**（同格式的投影合一个 ⇒ grid 变 2 倍 ⇒
并发读更多）⇒ **+3.7~3.9%**（见「把同格式的投影合进一个 dispatch」那条）；
② **但 pairs 核吃不下「拆成多次 dispatch」**（见那条）⇒ **两条路都试过了，
下一刀仍在访存模式上** —— 而访存模式要改核 ⇒ **要可复现的 shader 工具链**。
③ **另外查出一条纯 host 侧的浪费**：每个 decode token 都把整份权重表建一遍
（196 次张量查找，查找是在 GGUF 张量表上**线性扫 + 字符串比较**），建完
`reserve_dense_rows` 的第一行就把它扔了 ⇒ **省掉每 token ~0.2 ms**
（端到端 +0.8%，13 组配对赢 11 组）。

#### 事实十五：**探针现在说得出权重落在哪种内存里**（2026-12-31）

事实十四那条修法（探针改用 `upload_device_static`）有一个**静默的失效模式**：
`upload_device_static_filled_staged` 在独显上先分配 staging buffer 再分配设备
buffer，**`alloc_device_buffer` 返回 `OutOfMemory` 时它直接拿 staging buffer
（host 可见）当设备 buffer 返回，不报错也不打印** ⇒ 显存被占满的机器上，探针会
**量回 PCIe 上的数**，而输出与量对了的时候一模一样。

**现在**：

① **退回被计数，并且第一次会说**：`ComputeCounters` / `ComputeStats` 新增
`device_upload_fallbacks`（`context.device_upload_fallbacks()` 读它）；
进程里第一次退回打一行
（`[GPU] Device memory is full: a {bytes}-byte upload fell back to host memory, ...`）
⇒ **模型那条路也一起覆盖了**（权重上传走的是同一个函数 ⇒ 一个显存装不下权重的
模型以前只是慢，现在会说）。
② **每个探针都标出自己量的是哪种内存**（`report_weight_basis`）：
`[GPU] probe weight: device memory` / `host memory (upload_static)` /
`HOST memory (the device heap was full, so the upload fell back)`
⇒ 八个探针的上传点都有（六个设备内存的 + 两个仍走 `upload_static` 的 +
basis 探针的两臂）。
③ **basis 探针的设备臂是硬门**：它存在的意义就是「两臂的**内存**不同」，所以
设备臂一旦退回 host 内存就 `assert` 失败（否则两臂都在系统内存里，它会报一个
其实是总线的平手）。
④ **计数器的语义有测试**：`only_a_device_upload_that_fell_back_counts`（需设备）
——成功的设备上传不计、host 上传不计（host 上传本来就是 host 内存，不是退回）。

**顺手查出来的**（**下一条待办**）：**还有两个计时探针在用 `upload_static`**
——`q8_layouts_and_kernels`（`q8_decode_shapes_layouts_and_kernels`）与
`q8_chunked_dispatch`，两个都是**布局**探针（native / transposed / split）。
它们现在会诚实标出 `host memory`，但**这意味着事实五（「仓库里已有的 transposed
布局在 decode 上没有收益」）与事实七（「split 布局量过了，不赢」）是在 PCIe 上量的**
⇒ 两臂都过 PCIe 时，「布局」那点差别可能被总线盖住 ⇒ **要在设备内存上重量**。
（这跟 #520/#522 查词表投影时抓到的那个是同一类：那一次是 native 在 host、
transposed 在设备内存，两臂根本不可比；这两个探针两臂都在 host，可比但都被
总线盖住。）

#### 事实四：**同步要分两种核看**（2026-12-16 补测）

同一个形状、同一个屏障，只换核（`q8_decode_shapes_layouts_and_kernels`，
64 次 dispatch 取最小，单位 µs，括号里是 GB/s）：

| 形状 | native+cooperative（decode 在用） | native+row | transposed+row |
|---|---|---|---|
| 1024 × 1024 | 12.2（92） | 45.7（24） | 31.2（36） |
| 1024 × 3072 | 150.7（22） | 381.0（9） | 160.0（21） |
| 3072 × 1024 | 190.3（18） | 440.0（8） | 207.4（16） |
| 1024 × 4096 | 374.9（12） | 907.0（5） | 366.3（12） |

**三个核的结果逐位相同**（布局与核都只改字节的位置，不改算术 ⇒ 数值不变，
这条门过了）。

把屏障去掉（结果会错，只量时间）：

| 形状 | cooperative | native+row | transposed+row |
|---|---|---|---|
| 1024 × 1024 | 8.0 | 10.6 | **4.6** |
| 1024 × 3072 | 110.6 | 37.5 | **20.0** |
| 3072 × 1024 | 104.2 | 25.4 | **12.7** |
| 1024 × 4096 | 310.8 | 73.0 | **45.7（96 GB/s）** |

⇒ **两个核各缺一半**：

- **row 核能填满显存**（96 GB/s，7 倍），但**填不满是因为屏障**：
  屏障把上一次 dispatch 的权重读**排干**了，下一次 dispatch 只能从空的
  内存管线起步。换成 arena 范围的 buffer barrier 只从 365 µs 降到 323 µs
  ⇒ **排干是驱动的屏障语义给的，不是范围给的**（`RMI_VULKAN_BARRIER=arena`）。
- **cooperative 核不被屏障影响**（403 vs 404 µs）⇒ 它**自己就填不满**：
  一次 dispatch 2048 个 workgroup 也不够把 DRAM 打满。

⇒ ⇒ **想要 96 GB/s，两个条件缺一不可**：① 读要连续（transposed 布局，
仓库里已经有了）；② 相邻 dispatch 的权重读要能重叠（**屏障不让**）。

#### 事实五：仓库里已有的 transposed 布局在 decode 上**没有**收益（2026-12-16）

`RMI_GPU_Q8_TRANSPOSED=1` 端到端跑 Qwen3-0.6B（64 token，greedy，F32 KV）：

| 布局 | 生成速度 |
|---|---|
| native（默认） | 54.0 / 55.0 t/s |
| transposed | 54.7 / 55.4 t/s |

⇒ **没有差别**，与上面的表一致：开了 transposed 之后 decode 走的是
`q8_matmul_transposed`（row 核），它比 cooperative 核**并行度低得多**
（1024×4096 上 64 个 workgroup vs 2048 个）⇒ 连续读的好处被并行度的损失
吃掉了。而 transposed 布局是**按 64 行分块**的，cooperative 核一个 warp
读的是**一行**的 32 个块 ⇒ 两者的寻址方式不兼容 ⇒ **transposed 布局
配不上 decode 现在用的核**。

⇒ **教训**：transposed 布局是为 row/tiled 核设计的（它把 64 行放在一起），
cooperative 核要的是「一行自己的块挨在一起」⇒ **那是 split 布局
（数据 32 字节一块连续 + scale 单独一个数组）**，两者不是一回事。

⇒ **（2026-12-31 更正：这个探针当时是**在 PCIe 上**量的（`upload_static`
⇒ 权重在系统内存里）⇒ 上面那张表是**总线的**，不是布局的。在设备内存上重测
（`q8_decode_shapes_layouts_and_kernels` 现在用 `upload_device_static`）：）

| 形状 | native+cooperative | native+row | transposed+row |
|---|---:|---:|---:|
| 1024 × 1024 | **60.2 µs**（19 GB/s） | 343.4 µs（3） | 236.7 µs（5） |
| 1024 × 3072 | **25.2 µs**（132 GB/s） | 55.7 µs（60） | 45.2 µs（74） |
| 3072 × 1024 | **32.6 µs**（103 GB/s） | 151.0 µs（22） | 121.6 µs（27） |
| 1024 × 4096 | **28.0 µs**（159 GB/s） | 54.3 µs（82） | 42.1 µs（106） |

⇒ **两件事变了**：
① **转置布局对 row 核确实更快**（比 native 快 **19–31%**）—— 这在 PCIe 上
看不出来（那里两臂都被总线盖住）⇒ **原来那句「布局没差别」只对
native/transposed 之间的比较成立，对「转置 vs 不转置」不成立**；
② **但 decode 用的还是 cooperative 核**（上表第一列）⇒ **它在四个形状上都是
最快的**（25–60 µs，比 transposed+row 快 1.5–4 倍）⇒ **本条事实的结论不变**
（decode 不该换成 transposed 布局），**理由要改**：不是「转置布局配不上
decode 的核」，而是「**配得上，但 cooperative 核更快**」。
⇒ 顺带：同一张表在 PCIe 上是 **11.8 / 158.1 / 158.6 / 350.3 µs** ⇒
**设备内存上的数是 PCIe 上的 3–11 倍快** ⇒ **凡是当年在这两个探针上量的
「没赢」，都是在总线的 regime 里量的**（见事实六、事实七）。

#### 事实六：四个"看起来该赢"的改法都**量过了，没测出收益**（2026-12-16）

⚠️ **先说量法的散布**：同一份代码、同一张卡，**跑两遍能差 1.5–2 倍**
（GPU 的时钟爬坡 + 一次提交里 dispatch 的条数都会影响）。
⇒ 下面这张表里"没赢"的结论都是"**在跑间散布之内**"，
只有**跨越散布**的差（事实四里那个 7 倍）才算数。

| 试的东西 | 怎么试的 | 1024 × 4096 的结果 |
|---|---|---|
| **拆成多次 dispatch**（块与块之间不插屏障） | `q8_decode_shapes_chunked_dispatch`：把 4096 行拆成 16 块各 256 行，各绑各的权重区间，块之间不插屏障，最后插一次 | 两遍跑出来是 349.9 µs（不赢）和 337.4 µs（赢 2 倍，但同一遍里的 whole 是 640 µs）⇒ **在散布之内，定不了** ⇒ **（2026-12-31 在设备内存上重测：宽形状上是小赢，见下）** |
| **每个 workgroup 处理的列数**（`OUTPUT_ROWS` 2/4/8/16） | 改 `q8_matmul_cooperative_dp4a.comp` 的常量重编 SPIR-V | 宽形状全是 11-26 GB/s ⇒ 不赢。**顺带证伪了"并发权重流太多"这个猜想**；而且 **OUTPUT_ROWS > 8 在结构上就不可能**：归约的 8 条流每行要 8 个 lane，64 个 lane 只够 8 行 ⇒ rows=16 的结果里有 8 行是垃圾 |
| **共享内存块的大小**（`CHUNK_BLOCKS` 8/16/32/64） | 同上，改常量重编 | 32（现状）与 64、16、8 的差别都在散布之内 ⇒ 不赢 ⇒ **共享内存挤占 L1 不是主因** |
| **共享数组的步长 8 → 9**（消 4 路 bank 冲突，见下"修法 A"） | 同上，改常量重编 | 389.6 → 398.4 µs ⇒ 不赢 ⇒ **bank 冲突不是主因**（变体与现状逐位相同 ✓） |

⇒ ⇒ **L1 的扇区浪费、共享内存的 bank 冲突、并发流数量、拆 dispatch**
这四个候选机制**都不像是主因**。主因是**事实四**里那一条：**内存管线填不满**。

⇒ **（2026-12-31：「拆成多次 dispatch」这一条在设备内存上重测过 ⇒ 宽形状上是
**小赢**，不再是「定不了」。）** `q8_decode_shapes_chunked_dispatch` 的权重现在
也上设备内存（当年是 `upload_static` ⇒ 两臂都过 PCIe ⇒ 差被总线盖住）：

| 形状 | whole（PCIe） | chunks-1024（PCIe） | whole（设备内存） | chunks-1024（设备内存） |
|---|---:|---:|---:|---:|
| 1024 × 1024 | 41.2 µs | 39.5 µs | 34.0 µs | **32.3 µs** |
| 1024 × 3072 | 165.1 µs | 154.3 µs | **48.1 µs** | 49.4 µs |
| 3072 × 1024 | 210.9 µs | 203.7 µs | 133.4 µs | **125.0 µs**（−6%） |
| 1024 × 4096 | 356.7 µs | 356.7 µs | 58.5 µs | **51.9 µs**（−11%） |

⇒ **在设备内存上，拆成多次 dispatch（块之间不插屏障）在两个宽形状上赢 6–11%**
⇒ **「内存管线填不满」这条在设备内存上拿到了正面的证据**（当年在 PCIe 上
定不了，是因为两臂都被总线盖住）。
⇒ **注意这是 row 核的数**（这个探针用的是 transposed 布局的 row 核）⇒
**decode 现在用的 pairs 核与 cooperative 核的 grid 更大（64 → 384 个
workgroup）⇒ 拆不拆还没量** ⇒ 见下面新开的那条。

#### 事实七：**split 布局量过了，不赢**（2026-12-16）

「修法 B」写得很具体：数据 32 字节一块连续 + scale 单独一个数组 ⇒ 一个 lane
的 payload 是 8 个对齐的字、warp 的 32 个 scale 是 64 个连续字节 ⇒ 取指令从
17 次降到 9 次。**照着写出来了**（`q8_matmul_cooperative_split.comp`，
外加一个用 `uvec4` 数组取 16 字节的变体），也编出来了（远程 glslang 16.2.0，
`spirv-val` 过），**数值逐位相同** ✓（三种布局与 CPU 参考都一致）。

| 形状（1024×4096 等） | native | split | split-vec4 |
|---|---|---|---|
| 1024 × 3072 | 287.4 µs | 277.3 | 274.2 |
| 3072 × 1024 | 224.0 µs | 300.3 | 301.3 |
| 1024 × 4096 | 635.3 µs | 549.2 | 544.4 |

⇒ **在散布之内，不赢**（3072×1024 还更慢）。
⇒ **（2026-12-31 补一句：这组数是**PCIe 时代**的** —— 1024×3072 的 native
当时是 287.4 µs，而**同一个形状在设备内存上是 25.2 µs**（快 11 倍）⇒
**「不赢」是在总线的 regime 里量的**；而且**那个 split 核
（`q8_matmul_cooperative_split.comp`）不在仓库里**（当年是远程编译的）⇒
**本机没法重测** ⇒ **这条的结论仍然成立，但它是 PCIe 时代的结论**，别当成
「在设备内存上量过了」。
⇒ ⇒ **「DRAM 流量本来就是 1 倍」这个推论被测量支持**：如果流量真是 8 倍，
split 布局把它降到 1 倍就该看到 8 倍的收益 ⇒ **没有** ⇒ **扇区重取不是主因**。

**顺带证伪了一条路**：`uvec4 data[]` 在 storage buffer 里 glslang 不收；
用「结构体数组套一个 uvec4」能编过，但**反汇编出来还是 32 位的标量取**
⇒ **16 字节的宽取在这个仓库里写不出来** ⇒ 任何依赖宽取的方案都不用想了。

⇒ **⇒ 剩下的路只有一条**：让**相邻 dispatch 的权重读能重叠**
（= 不被屏障排干），而且**不能靠预取**（见下）。

#### 事实八：预取这条路被 **L2 的大小**堵死（2026-12-16）

预取（在 matmul 之前插一个只读权重的 dispatch，不插屏障 ⇒ 权重在别的算子算
的时候进 L2 ⇒ matmul 命中 L2）⇒ **L2 装不装得下**是全部：
- 实测的有效工作集是 **2.2 MB（快）～ 3.3 MB（慢）**（事实三）；
- decode 的投影：QKV 的权重 **4.19 MB**、Gate/Up 与 Down 各 **3.34 MB**、
  AttnOut 1.11 MB；
⇒ **三个最大的投影都超过有效工作集** ⇒ 预取只能热起来一部分 ⇒ 而预取读
还要**把 KV cache 挤出 L2** ⇒ **这条路在 3060 Ti 上堵死**。

#### 事实九：**唯一赢的那一刀：不要把激活暂存进共享内存**（2026-12-16）

`q8_matmul_cooperative_dp4a.comp` 的每个 workgroup 先把激活**暂存**进共享
内存、**barrier 之后**才读权重 ⇒ **每个 workgroup 在碰权重之前先付一次
内存往返**。而激活**每个 lane 只要自己那一块**、而且 L1 里就有 ⇒ 暂存买不到
任何东西，只买来那次往返。

**去掉暂存**（`q8_matmul_cooperative_direct.comp`：激活在用到的地方直接从
arena 读）⇒ **算术一个字没改**（同样的激活字节、同样的次序）⇒ **逐位相同** ✓
（黄金位测试 `vulkan_q8_reduction_modes_match_golden_bits` 把它加进核的名单 ✓）。

微基准（同一个 run 内比，`q8_cooperative_activation_staging_variants`）：

| 形状 | staged | direct |
|---|---|---|
| 1024 × 1024 | 13.2 µs | **11.7** |
| 1024 × 3072 | 246.4 µs | **215.6** |
| 3072 × 1024 | 243.0 µs | **191.6** |
| 1024 × 4096 | 517.2 µs | **445.4** |

⇒ **孤立看宽投影快 11–21%** ✓。

**但端到端只有 ~2%**（56.6 vs 55.2 t/s，四对里三对是新的快）：
微基准的 arena 里**只有**激活，模型的 arena 里还有 KV cache 与残差 ⇒
**direct 版把激活的读摊成了 32 个扇区（L1 命中没问题，模型的 L1 压力大）
⇒ 那 11–21% 里有一大半被吃掉了**。

⇒ **默认关**（`RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1` 才开 ✓）：跟
`RMI_GPU_Q8_TRANSPOSED` 一个口径 —— **各架构都量过再开** ✓。
关掉时 decode 走的就是**原来那个暂存核** ⇒ **对其它模型零行为变化** ✓。

**四个架构都量过了**（3060 Ti，Q8_0，中位数，交替跑）：

| 模型 | 架构 | 层/embd/ff | direct 关 | direct 开 | 差 |
|---|---|---|---|---|---|
| Qwen3-0.6B | qwen3 | 28 / 1024 / 3072 | 5488 ms | **5433** | 快 1.0% |
| Qwen3-ASR-0.6B | qwen3vl | 28 / 1024 / 3072 | 2220 ms | **2164** | 快 2.5% |
| MiniCPM5-1B | llama | 24 / 1536 / 4608 | 3830 ms | **3691** | 快 3.6% |
| OvisOCR3 | qwen35 | 24 / 1024 / 3584 | 5.612 s | **5.555** | 快 1.0% |

⇒ **四个都赢，没有一个输** ✓，**输出逐字节相同** ✓（四家各跑一遍对比），
**换核的 dispatch 数一个不多一个不少**（Qwen3-0.6B 784 次、OvisOCR3 672 次、
MiniCPM5-1B 936 次从暂存核搬到 direct 核 ✓）。
⇒ 但**幅度只有 1–3.6%**，而且 Nemotron-H / HY / Flung / Qwen4 / 更大的
Qwen3 **仍没量过**（本地没有权重）⇒ **默认还是关**，先当**可选项**用着。

#### 事实十：**在 NVIDIA 独显机器上复测：收益是设备相关的，而且更好**（2026-12-28）

上面所有数字都来自 RTX 3060 Ti。同一份代码（合完 main 之后的
`d830c174`）在 NVIDIA 独显机器（48 GB 显存，驱动 575.64.03）上复测：

**微基准**（同一个 run 内比，`q8_cooperative_activation_staging_variants`）：

| 形状 | staged | direct | 差 |
|---|---|---|---|
| 1024 × 1024 | 7.3 µs（153 GB/s） | **6.5（171）** | 快 11% |
| 1024 × 3072 | 16.0（209） | **11.0（305）** | 快 31% |
| 3072 × 1024 | 13.7（243） | **11.4（294）** | 快 17% |
| 1024 × 4096 | 19.3（231） | **12.7（351）** | 快 34% |

（`free` —— 完全不暂存激活的上限 —— 是 **488–530 GB/s** ⇒ 暂存的代价占
自由带宽的 1/3～1/2 ✔。）

⇒ **direct 在 NVIDIA 独显机器上比 3060 Ti 更值钱**（11–21% → 11–34%）；
而且 **3060 Ti 那个「工作集断崖」在 NVIDIA 独显机器上不复现**：staged 版本本身就有
153–243 GB/s（3060 Ti 上同样形状只有 21–113 GB/s）⇒ **断崖是 L2 大小的问题，
不是核的问题** ⇒ 事实一里那个「10%」同样只是 3060 Ti 的。

> **（2026-12-31 更正：这段推理的前提是错的。** 3060 Ti 上那 21–113 GB/s 是
> **探针的权重在系统内存里**量出来的（过 PCIe），不是那张卡的上限 ——
> 权重换成设备内存后同样形状是 **109–170 GB/s**，与这台 48 GB 的机器同一个量级
> ⇒ **「断崖是 L2 的问题」不成立，「direct 在 3060 Ti 上更不值钱」也不成立**
> （设备内存下 3060 Ti 的 direct 一样赢 9–30%）。见事实十四。）
> **仍然成立的**：端到端那几个数（1–3.6% 与 2.8% 等）是真模型跑的，权重在显存里。**）**

**端到端**（NVIDIA 独显机器，本地已有的 Q8_0 权重，5 轮交替跑取中位数，
`RMI_VULKAN_Q8_COOPERATIVE_DIRECT` 开 / 关，只换这一个环境变量）：

| 模型 | 架构 | 端到端 | 解码段 | 输出 |
|---|---|---|---|---|
| Qwen3-0.6B | qwen3 | 快 2.8% | 664 → **618** ms（-6.9%） | 逐字节相同 ✓ |
| Qwen3-4B | qwen3 | 快 0.3% | 2435 → **2316** ms（-4.9%） | 逐字节相同 ✓ |
| gemma-4-E2B-It | gemma4 | 快 3.2% | — | 逐字节相同 ✓ |
| Aion-2.3B | aion_instruct | **慢 2.6%** | — | 逐字节相同 ✓ |
| Fun-ASR-MLT-Nano-2512 | qwen3vl | 快 2.6% | 1106 → **1037** ms（-6.2%） | 逐字节相同 ✓ |
| Breeze-TTS-2 | breeze | 快 2.3% | — | 波形 sha256 相同 ✓ |

⇒ **六个架构五个赢一个输**（Aion 那 +2.6% 在跑间散布之内 ✔），
**解码段稳定快 5–7%**（3060 Ti 上只有 1–3.6%）✔，
**所有输出逐字节相同** ✔（TTS 比的是 WAV 的 sha256 ✔）。
⇒ **更大的 Qwen3 现在量过了**（Qwen3-4B ✔）；**仍没量过的**：Qwen4 /
Nemotron-H / HY / Flung（本地没有权重）✔。

⇒ ⇒ **NVIDIA 独显机器上的设备字节率**：468 MB 权重 / 8.6 ms/token（618 ms ÷ 72 token）
= **~55 GB/s**，是 3060 Ti 那 31 GB/s 的 1.8 倍 ⇒ **「设备 decode 只能跑到
显存的 10%」是那张卡的读数，不是这条路的天花板** ✔。
**CPU 基线**（同一台机，8 线程）：1207 ms / 72 token = **16.8 ms/token**
（27.9 GB/s，走系统内存）⇒ 设备只比 CPU 快 **1.96 倍**（3060 Ti 那台 1.7 倍）
—— 而 VRAM 的带宽是系统内存的十几倍 ⇒ **设备侧还差着一大截**，这才是这条路的
真问题（不换核能解决的那种）✔。

⇒ ⇒ **仍然默认关** ✔：端到端只有 2–3%，而且**有输的案例**（Aion）；
但「各架构都量过再开」这条现在有 **6 个架构 + 2 张卡**的数据 ⇒
**要不要默认开是产品决定**（想开就 `RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1` ✔）。

⇒ ⇒ **下一刀就在这里**：**既保留暂存的合并读，又不付那次往返** ⇒
**先把权重的取发出去，再暂存激活**（权重进寄存器，激活进共享内存），
两个都到位了才 barrier ⇒ 代价是寄存器与一个特判（宽输入时一个 lane 要管
好几块 ⇒ 只能预取第一块）。**这是目前最值得做的一步。**
（⇒ **这一刀已经砍下去了**，见下面的事实十三。）

#### 事实十三：**「权重先取、激活后暂存」写出来了，量过了：不赢**（2026-12-29）

`q8_matmul_cooperative_prefetch.comp`：保留暂存（也就保留了它的合并读），但把
**lane 的第一块权重**的取发在暂存**之前** ⇒ 权重字节在激活往返的那段时间里已经在
路上。两个都到位了才 barrier。

**实现上的两个坑（都踩过）**：

* **预取的值不能放在数组里**。写成 `uint prefetch_a[8]` 的话，glslang 把它变成
  `OpVariable %_ptr_Function__arr_uint_uint_8 Function` ⇒ **scratch 内存**，
  预取变成「存进去、再读出来」——**那正是它要消掉的那次往返**。
  ⇒ 必须写成**具名变量**（`pw0`…`pw8`），才留在寄存器里。
  （这一版的 SPIR-V 里十个取都在第一个 barrier 之前。）
* **GLSL 的 `>>` 比 `+` 优先级低** ⇒ `(x) >> 2u + 1u` 是 `(x) >> 3u`。
  写错的时候**黄金位门会红**（`width=96 mode=0 pipeline=121`）——这正是那道门的用处。

**逐位**：黄金位门（`vulkan_q8_reduction_modes_match_golden_bits`）把它加进核的名单
⇒ 与 CPU 的参考**逐位相同** ✓；探针跑 7 遍 × 4 个形状，**没有一个 [DIFFERS]** ✓；
端到端三种变体的**输出文本 sha256 相同** ✓。

**微基准**（3060 Ti，7 遍取中位数，`q8_cooperative_activation_staging_variants`）：

| 形状 | staged | direct | prefetch |
|---|---:|---:|---:|
| 1024 × 1024 | 12.4 µs | **11.0** | 11.1 |
| 1024 × 3072 | 173.8 | **133.2** | 177.1 |
| 3072 × 1024 | 210.7 | **192.1** | 209.6 |
| 1024 × 4096 | 414.8 | **355.5** | 366.6 |

**端到端**（Qwen3-0.6B Q8_0，128 token，greedy，F32 KV，7 轮交替跑取中位数）：

| 变体 | 生成 | 端到端 |
|---|---|---|
| staged | 49.3 t/s | 44.0 t/s |
| direct | **50.1 t/s** | 44.5 t/s |
| prefetch | **50.1 t/s** | **44.7 t/s** |

⇒ ⇒ **prefetch 与 direct 打平，比 staged 快 1.6%** ⇒ **不赢**。

⇒ ⇒ **而且它说明了为什么 direct 是最好的那个**：事实九说 direct 在微基准里快
11–21%、端到端只有 1–3.6%，当时猜是「arena 压力把 direct 的一半收益吃掉了」
（direct 把激活的读摊成 32 个扇区）。**prefetch 正是那个「保留合并读」的版本** ——
如果合并读真的值钱，prefetch 应当在端到端**明显赢过** direct。**它没有** ⇒
⇒ **合并读根本不值钱，那次往返才是全部的代价**，而 `direct` 已经把它消掉了 ⇒
**direct 就是最好的那个核**，prefetch 只是用更复杂的办法走到了同一个地方。

⇒ **这一刀砍完了，这条路的收益到此为止**。剩下的是事实四里那条「让屏障不排干」
（驱动的语义 ⇒ 要么换排序原语，要么把两个算子融进一个 kernel ⇒ 又是一次大改），
和「权重常驻 L2」（NVIDIA 没暴露 L2 保留 ⇒ 不行）。

#### 事实十一：**同一个「先暂存激活、再读权重」的写法，在别的量化路径上也有**（2026-12-28）

把仓库里所有 **decode（单行）路径**的核过了一遍，找那两行：

```glsl
input_words[index] = arena.data[...];   // 暂存激活
barrier();                              // 等它从内存回来
```

| 核 | 量化 | 暂存激活？ |
|---|---|---|
| `q8_matmul_cooperative_dp4a.comp` | Q8_0 | **是**（`input_words[CHUNK_BLOCKS * 8]`）—— 事实九说的那个 |
| `q8_matmul_cooperative_direct.comp` | Q8_0 | 否（本 PR 新加的那个） |
| `q8_matmul_grouped.comp` | Q8_0 | **是**（row 核，96 GB/s 的那个） |
| `q8_matmul_transposed.comp` | Q8_0 | **是** |
| `q8_matmul_lane_row.comp` | Q8_0 | 否（上游 #458 新加的，本来就不暂存） |
| `q4_k_matmul.comp`、`q4_k_matmul_cooperative.comp` | Q4_K | **是**（`input_q8[256]`） |
| `q5_k_matmul.comp`、`q5_k_matmul_cooperative.comp` | Q5_K | **是** |
| `q6_k_matmul.comp` | Q6_K | **是** |
| `q2_k_matmul.comp`、`q3_k_matmul.comp` | Q2_K / Q3_K | **是** |
| `f16_matmul.comp` | F16 | 否（F16 那条路慢是**另一个**原因，见「顺带记下」） |
| `f32_matmul.comp` | F32 | 否 |

⇒ **凡是 K-quant 的 decode 核都在暂存激活** ⇒ 事实九那把刀（激活在用到的地方直接读）
**对它们同样成立**，而且**一份都还没做** ⇒ 见 **TODO-150**。

**哪些核不算这个问题**：多行 tile 的核（`q8_matmul_tiled_dp4a_compact`、
`q4_k_matmul_tiled_dp4a`、`q4_0_matmul_tiled_dp4a`）也暂存激活，但那是**有意的**：
一批 token 共用一次权重读，暂存换来的正是「权重读被复用 N 次」⇒ 那里暂存是赚的。

**这个问题有多大**：同一个 Qwen3-0.6B，换量化档，量设备 decode 的字节率
（NVIDIA 独显机器；每 token 读的层权重 ÷ 每 token 的时间；CPU 侧同样量一遍）：

| 档位 | 每 token 读的层权重 | 设备 ms/token | 设备 GB/s | CPU ms/token | CPU GB/s |
|---|---|---|---|---|---|
| Q8_0 | 468 MB | **9.0** | **52.0** | 16.3 | 28.7 |
| Q5_K_M | 311 MB | 10.1 | 30.7 | 16.8 | 18.5 |
| Q4_K_M | 263 MB | 9.8 | 26.7 | 15.7 | 16.8 |
| Q3_K_XL | 223 MB | 14.6 | 15.2 | 22.8 | 9.8 |
| Q2_K_XL | 168 MB | 21.2 | 7.9 | 27.1 | 6.2 |

⇒ **权重少读 44%，时间一点没少**（Q4_K_M 每 token 9.8 ms，比 Q8_0 的 9.0 ms 还慢）⇒
**decode 的瓶颈不是权重有多大，而是那条往返** ⇒ 而且 **K-quant 的核按字节算比 Q8_0 的
慢一半**（26.7 vs 52.0 GB/s）⇒ 事实九那句「暂存换来的只有往返」在它们身上更成立。

#### 核里的机制（读 `shaders/glsl/q8_matmul_cooperative_dp4a.comp`）

Q8_0 的块是 **34 字节**：2 字节 F16 scale + 32 字节 int8。核的内层循环是：

```glsl
uint byte_offset = offset + 2u + part * 4u;
uint a = weight_word(slot, byte_offset >> 2u);
uint b = weight_word(slot, (byte_offset >> 2u) + 1u);   // 无条件取，shift==0 时也取
uint shift = (byte_offset & 3u) * 8u;
uint packed = shift == 0u ? a : (a >> shift) | (b << (32u - shift));
```

⇒ **每个块 17 次 4 字节取**（1 次 scale + 8 组 × 2 次），而一个 warp 的 64 个 lane
各自读**不同的列**（列间距 = blocks_per_row × 34 字节）⇒ **每次取指令都碰 32 个
不同的 32 字节扇区**，一个 warp-load 只用掉 128 字节里的 128，但 L1 要搬 32 个
扇区（1024 字节）⇒ **L1 带宽被浪费 8 倍**。
而且数据在块内偏移 2（34 不是 4 的倍数）⇒ 一半的块还要两次取加移位才能凑出
4 个字节。

还有一处：`dots[shared_block * 8u + part]` 与 `input_words[block * 8u + part]`
的**跨 lane 步长是 8 个 int** ⇒ 一个 warp 的 32 个 lane 只落在 8 个 bank 上 ⇒
**4 路 bank 冲突**（每块约 26 次共享访问 × 4）。

⇒ **上面这两个机制都不是主因**（事实六）⇒ 真正的机制是**事实四**：
**一次 dispatch 的权重读填不满 DRAM，而屏障又不让相邻 dispatch 接着填。**

#### 待做：能赢的只有一条路，而且要两半一起做

**要的东西**：① 权重读连续（不要 34 字节块里那个 2 字节偏移）；
② 相邻 dispatch 的权重读能重叠（不要被屏障排干）。

- **①（读要连续）：split 布局量过了，不赢**（事实七）⇒ 而且 16 字节宽取在
  这个仓库里写不出来 ⇒ **这条路封了**。
- **②（相邻 dispatch 的读要重叠）：没有现成答案**。屏障排干是驱动的语义
  （`membar` 等的是**所有**在飞的内存操作，包括没人要的权重读）；
  预取被 L2 的大小堵死（事实八）；把相邻的独立投影合并成一次 dispatch 这条
  在 Qwen3 上已经用完（Q/K/V 合并了、Gate/Up 合并了）。

⇒ **⇒ 下一步**（按收益/代价排）：
1. ~~**权重先取、激活后暂存**（事实九的尾巴）~~ ⇒ **已做，量过了：不赢**
   （事实十三）⇒ 剩下的是「让屏障不排干」与「权重常驻 L2」两条；
2. **让屏障不排干**：这是 4 倍那条路的真正入口，但它是驱动的语义 ⇒
   要么找一个更便宜的排序原语（event？semaphore？），
   要么**证明某个依赖边其实不需要跨 dispatch**（⇒ 把两个算子融进一个
   kernel ⇒ 又是一次大改）；
3. 换一条完全不同的路：**权重常驻 L2**（把 decode 常用的那几层权重钉在
   L2 里 ⇒ 需要一个"钉住"机制 ✗ NVIDIA 没有暴露 L2 保留 ✗）⇒ 不行。

**⇒ 测的时候要注意**：一次提交里的 dispatch 条数会改结果（GPU 时钟爬坡），
⇒ **每个变体都要和现状在同一遍里比**，且**至少跑三遍**取中位数。
上面两个探针（`q8_decode_shapes_layouts_and_kernels`、
`q8_decode_shapes_chunked_dispatch`）已经按同遍对比写好了。

#### 顺带记下

- **head（1024 × 151936 = 155 MB）不在设备上**：模型在 CPU 上算它（dispatch trace
  每 token 113 次量化 = 112 次层内投影 + 1 次 head 的输入量化，但投影只有 112 次）。
  设备上跑 head 的形状实测 **254 ms/次**（0.6 GB/s）⇒ head 上设备是另一件事，
  得先修核。
- **换 F16 权重**（设备上存 F16，用连续对齐的 F16 核）是另一个方向：内存 ×2，
  数值不再是 CPU 的整数点积（**逐位一致会丢**），属于取舍不是纯性能改动。
  **但别拿仓库现在的 F16 核当带宽参照**：`vulkan_f16_projection_kernels_on_the_decode_shapes`
  量到的 F16 row 核在这些形状上是 **4–8 GB/s**（比 Q8_0 的 cooperative 核还
  低一个量级）—— 它也是一行一列地读权重，同样散 ⇒ **它说明的是"F16 这条路
  现在也慢"，不是"内存能做多快"**。

**关联**：`shaders/glsl/q8_matmul_cooperative_dp4a.comp`、
`shaders/glsl/q8_matmul_grouped{,_dp4a}.comp`、
`shaders/glsl/q8_matmul_tiled_dp4a.comp`、`src/vulkan/ops.rs`
（`split_q8_0_blocks`、`vulkan_q8_projection_kernels_on_the_decode_shapes`、
`vulkan_f16_projection_kernels_on_the_decode_shapes`、
`q8_decode_shapes_layouts_and_kernels`、`q8_decode_shapes_chunked_dispatch`）。

### TODO-150: K-quant 的 decode 核也在暂存激活 —— 把 Q8_0 那把刀复制过去

TODO-149 的事实十一查过：仓库里凡是 **decode（单行）路径**的核都是「先把激活拷进
共享内存、等屏障回来、再读权重」。Q8_0 的那个已经被本 PR 的 unstaged 核覆盖，
**K-quant 的一个都还没有**：

* `q2_k_matmul.comp`、`q3_k_matmul.comp`、`q4_k_matmul.comp`、
  `q5_k_matmul.comp`、`q6_k_matmul.comp`（row 核）
* `q4_k_matmul_cooperative.comp`、`q5_k_matmul_cooperative.comp`（cooperative 核）
* `k_pairs.glsl` 的 `q4_k_pairs` / `q5_k_pairs` / `q6_k_pairs`（pairs 核，**MoE 模型的
  路径**——它把激活暂存在 `shared uint input_pair[256]`；稠密模型走不到它，见下）

同一批模型量出来的字节率说明这件事不小：Qwen3-0.6B 的 **Q4_K_M 每 token 读的字节
比 Q8_0 少 44%，时间却一样**（9.8 vs 9.0 ms/token）⇒ **decode 的瓶颈不是权重有多大，
是那趟往返**；而且 K-quant 的核按字节算只有 Q8_0 的一半（26.7 vs 52.0 GB/s）。

- [x] **先量 K-quant 的 decode 核在 decode 形状上的字节率。** 探针已加：
      `vulkan_kquant_projection_kernels_on_the_decode_shapes`（`src/vulkan/ops.rs`，
      合成权重 + 单 token 行，覆盖 Q2_K / Q3_K / Q4_K / Q5_K / Q6_K 的 row 核、
      Q4_K / Q5_K 的 cooperative 核、Q4_K / Q5_K / Q6_K 的 pairs 核）。
      **2026-12-28 在 Intel Core Ultra 5 125H 的 Intel 核显（Vulkan，MTL 驱动）实测**
      （µs / GB/s，取三次中位；同机 Q8_0 的三个核作对照）：

      | 形状 | Q8_0 coop / row | Q2_K row | Q3_K row | Q4_K row / coop / pairs | Q5_K row / coop / pairs | Q6_K row / pairs |
      |---|---|---|---|---|---|---|
      | 1024×1024 | 54.8 / 99.7 | 104.6 (3) | 426.4 (1) | 41.0 (14) / 52.7 (11) / **23.7 (25)** | 42.3 (17) / 49.2 (15) / **25.9 (28)** | **31.6 (27)** / 32.2 (27) |
      | 1024×3072 | 133.4 / 207.0 | 104.2 (10) | 493.4 (3) | 65.6 (27) / 83.1 (21) / **54.3 (33)** | 73.6 (29) / 80.4 (27) / **59.4 (36)** | **39.5 (65)** / 67.1 (38) |
      | 1024×4096 | 151.0 / 304.8 | 120.2 (11) | 545.0 (3) | 82.8 (28) / 103.9 (23) / **62.6 (38)** | 101.5 (28) / 103.5 (28) / **67.2 (43)** | **39.4 (87)** / 70.9 (49) |
      | 3072×1024 | 125.5 / 245.5 | 196.7 (5) | 1153.8 (1) | 92.0 (19) / 125.2 (14) / **57.4 (31)** | 113.1 (19) / 139.2 (16) / **63.0 (34)** | **78.2 (33)** / 80.9 (32) |
      | 2048×2048 | 158.9 / 323.3 | 166.1 (8) | 850.8 (2) | 89.2 (26) / 128.8 (18) / **72.5 (33)** | 99.6 (29) / 132.9 (22) / **79.8 (36)** | **57.5 (60)** / 86.9 (40) |
      | 1024×512 | — | 73.3 (2) | 419.7 (1) | 42.5 (7) / 32.8 (9) / **23.4 (13)** | 39.4 (9) / 33.8 (11) / **23.5 (15)** | 30.7 (14) / **25.7 (17)** |
      | 1024×256 | — | 73.5 (1) | 423.0 (0) | 44.6 (3) / 28.2 (5) / **24.8 (6)** | 38.6 (5) / 26.1 (7) / **22.5 (8)** | 31.4 (7) / **25.4 (8)** |
      | 3072×512 | — | 193.5 (3) | 1161.4 (1) | 111.7 (8) / 77.6 (11) / **48.6 (18)** | 104.8 (10) / 82.2 (13) / **58.3 (19)** | 74.2 (17) / **60.8 (21)** |

      四个结论：
      ① **pairs 核在这台设备上最快**（比同形状的 Q8_0 cooperative 核快 1.7–2.4×，
      而权重字节只有它的一半）⇒ 「K-quant 的核按字节算只有 Q8_0 的一半」在这台设备上
      不成立。
      **（2026-12-30 更正：这一条原本还写着「pairs 核是 Q4_K / Q5_K 的生产 decode
      路径」，那半句是错的 —— 见下面「查清 decode 走哪个核」那条。）**
      ② **Q2_K 与 Q3_K 没有 pairs 核也没有 cooperative 核**，只能走 row 核，而 row 核
      对它们只有 0–11 GB/s（Q4_K 的 row 核是 3–28 GB/s）⇒ 这两个格式在设备上基本没有
      可用的核。（2026-12-29 补正：这里的「Q3_K 比 Q4_K 慢 5–9×」是**宽投影上跟
      Q4_K 的 cooperative 核**比出来的 5.3–9.2×；跟 Q4_K 的 **row 核**比是
      6.6–12.5×，跟 Q4_K 的 **pairs 核**（宽投影的生产核）比是 8.7–23.9×。
      比法不同，区间不同，两个都在这儿。）
      ③ **Q6_K 的 row 核比 pairs 快**（14–87 vs 8–47 GB/s），与路由里「Q6_K 不进 pairs」
      的既有判断一致；
      ④ **pairs 核在本机每个形状都最快，包括生产选 cooperative 的窄投影**
      （1024×512：23.4 vs 32.8 µs；3072×512：48.6 vs 77.6 µs ⇒ 快 1.4–1.6×）
      ⇒ 「columns >= 1024 才走 pairs」这条阈值是按设备定的，不是按形状定的。
      **（2026-12-30 更正：「生产选 cooperative」这半句的前提是错的 —— 稠密模型压根
      走不到 pairs 核；这条结论说的是「若开了 pairs，它在这些窄形状上也更快」。）**
- [x] **查清 decode 走哪个核（动手前的前置，已查）。** **（2026-12-30 查完，结论与
      原来写的不一样。）** 原来这条写的是「选择逻辑没有开关：单 token 行且不是专家路径
      时，Q4_K / Q5_K 先看 `columns >= 1024` ⇒ pairs 核，否则 cooperative 核」。
      **那是照着探针里一个写死的标签说的，那个标签本身错了。**

      真相：**选择逻辑有一个开关，而且稠密模型走不到 pairs 核。** pairs 核在
      `enable_paired_k_quants()` 后面，而**只有 minicpm5_moe 调它**
      （`src/models/minicpm5_moe/device.rs:584` 与 `expert.rs:307`）⇒ 稠密模型
      （Qwen3 / Qwen3.5 等）的 decode 投影**永远选不到 pairs 核**，无论多宽。

      规则现在写在一处：`src/vulkan/ops.rs` 的 `kquant_decode_kernel`，**路由器自己
      调它**，探针的「production picks」标签也调它 ⇒ 标签不会再和代码走偏。

      | 权重格式 | 单 token 行（decode） | 多 token 行（预填） |
      |---|---|---|
      | Q4_K | **cooperative**（`columns <= 4096`），否则 row | row |
      | Q5_K | **cooperative**（任何宽度） | row |
      | Q6_K | row | row |
      | Q2_K / Q3_K | row | row |
      | 开了 pairs 开关的模型（minicpm5_moe） | Q4_K / Q5_K 且 `columns >= 1024` ⇒ pairs；Q6_K 仍 row | pairs |

      三条门把它钉住：
      * `the_dense_decode_kernel_choice_is_the_table`（纯 CPU，不需设备）——把上面
        这张表钉成一张测试表；
      * `the_dense_decode_path_selects_the_cooperative_or_row_kernel`（需设备 +
        `RUST_GPU_DISPATCH_TRACE=2`）——**跑真的 dispatcher，看它选的核是不是上表
        那一个**（2026-12-30 在 RTX 3060 Ti 上过：Q4_K/Q5_K 走 cooperative，其余
        走 row）；
      * `k_quant_gpu_matches_cpu_bitwise_on_synthetic_weights`（需设备）——核选对了，
        逐位也还是 CPU 的。

      ⇒ **对上一个 todo（写 unstaged 变体）的影响：生产 decode 路径上的核是
      cooperative，不是 pairs** ⇒ 第一个 unstaged 变体该做的是
      `q4_k_matmul_cooperative.comp`，不是 `k_pairs.glsl`。
- [x] **写 K-quant 的 unstaged 变体。** **（2026-12-30 做了两个，量了，其余八个
      没做 —— 理由在下面。）** 照 `q8_matmul_cooperative_direct.comp` 的形状改：
      激活在用到的地方直接读，不进共享内存 ⇒ **算术不能动**（K-quant 的归约次序
      有约束，见 `src/ops/quant/kquant_i32_first.rs`）⇒ 与现核**逐位**比对通过才能用。
      **先量收益再动手**：同一台设备上 Q8_0 的「暂存 vs 直读」只差 **0.97×–1.32×**
      （`q8_cooperative_activation_staging_variants`：1024×3072 是 1.32×，1024×4096
      反而是 0.97×）⇒ 那趟往返在核算术面前不是大头，收益**随设备与形状变化**。
      **（2026-12-30 更正核的清单的排序依据。）** 清单还是 10 个（row 核 5 个 +
      cooperative 核 2 个 + pairs 核 3 个，`k_pairs.glsl` 同样把激活暂存在
      `shared uint input_pair[256]`），但**先后次序变了**：稠密 decode 路径上的核是
      **cooperative**（不是 pairs，见上面「查清 decode 走哪个核」那条）⇒ **第一个
      unstaged 变体该做 `q4_k_matmul_cooperative.comp`**；pairs 核排在最后，因为
      只有 MoE 模型走它。

      **写了两个**：稠密 decode 路径上跑的两个 cooperative 核 ——
      `q4_k_matmul_cooperative_direct.comp` 与 `q5_k_matmul_cooperative_direct.comp`
      （激活直接读 arena，不进 `shared int input_q8[256]`）。**其余八个没做**，
      理由见下面的「为什么另外八个没做」。

      **逐位**：与现核**逐位相同**（`the_unstaged_cooperative_k_quant_kernel_matches_the_staged_one_bits`，
      Q4_K / Q5_K × 四个形状 × 1/2 个 token 行；还带一条「现核必须真的算出了东西」
      的防空判）。两个新核也进了 `src/vulkan/kquant_parity.rs` 的**转写表** ⇒ 它们的
      F32 次序与现核**同一张表**钉住（`Q4_COOPERATIVE_STATEMENTS` /
      `Q5_COOPERATIVE_STATEMENTS`）⇒ 有人改了它们的归约次序，那道门会红。
      **并且验过这道门会红**：把 Q4_K 新核的激活字节序换了个方向，测试立刻报出
      不同的位。

      **微基准**（RTX 3060 Ti，7 遍，**两个核交替计时**、各取中位数，
      `kquant_cooperative_activation_staging_variants`；比值 = 直读 / 暂存，
      **小于 1 是直读更快**）：

      | 格式 / 形状 | 暂存 | 直读 | 比值 | 7 遍的比值范围 | 暂存的 7 遍范围 |
      |---|---:|---:|---:|---|---|
      | Q4_K 1024×1024 | 14.8 µs | 15.3 | 1.03 | 0.99–1.06 | 14.0–15.7 |
      | Q4_K 1024×3072 | 27.7 | 28.1 | 1.01 | 0.99–1.03 | 26.4–29.5 |
      | Q4_K 3072×1024 | 37.7 | 39.5 | 1.05 | 1.03–1.05 | 36.7–40.8 |
      | Q4_K 1024×4096 | 41.3 | 40.6 | 0.98 | 0.90–1.02 | 36.5–158.8 |
      | **Q5_K 1024×1024** | 15.4 | **13.1** | **0.85** | **0.81–0.91** | 14.4–16.3 |
      | Q5_K 1024×3072 | 34.8 | 33.5 | 0.96 | 0.95–1.00 | 31.8–36.2 |
      | Q5_K 3072×1024 | 57.6 | 58.0 | 1.01 | 0.89–1.03 | 39.1–78.2 |
      | Q5_K 1024×4096 | 212.3 | 209.0 | 0.98 | 0.97–1.17 | 122.1–256.4 |

      ⇒ **只有一处是真的赢了**：**Q5_K 的 1024×1024（窄投影）**，直读快 **15%**，
      **7 遍全在 0.81–0.91**（一遍都没输）。Q5_K 的 1024×3072 略赢（0.96），
      **其余六处都是打平**（0.98–1.05）。

      ⇒ **为什么 Q5_K 的窄投影赢、Q4_K 不赢**（读数，不是断言）：那个形状上两个
      核的耗时**几乎一样**（14.8 vs 15.4 µs），可 Q5_K 的块比 Q4_K 大 22%（176 vs
      144 字节）⇒ **Q5_K 那个核更贴带宽，Q4_K 那个不是** ⇒ **那趟往返是延迟，
      只有在等权重的时候才暴露**。Q5_K 的 1024×4096 就不赢了（输出列够多，
      并行度把延迟盖住）⇒ 与这个读法一致。

      ⇒ **默认关**（`RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=1` 才开 ✓）——**理由是
      还没到能默认开的时候**：上面这 15% 是**微基准**，而 TODO 要求的口径是
      **端到端**（各架构交替跑取中位数，输出逐字节相同才算过）。
      再加上**这台机器的时钟不稳**（见下面「按设备选」那条：840 ↔ 1845 MHz），
      宽形状那几行的绝对值 7 遍能差 2 倍（Q5_K 1024×4096 是 122–256 µs）⇒
      **只有窄投影那几行（14–16 µs，7 遍差 < 15%）算数**。

      **（2026-12-30：端到端量了 —— 那个 15% 没有兑现。）** 本机原先没有
      K-quant 的模型 ⇒ 从 ModelScope 下了 **`unsloth/Qwen3-0.6B-GGUF`** 的
      `Qwen3-0.6B-Q4_K_M.gguf` 与 `Qwen3-0.6B-Q5_K_M.gguf`（两个都是 K-quant，
      稠密模型 ⇒ 走 cooperative 核）⇒ **RTX 3060 Ti**，Vulkan 设备路径，贪心
      解码 128 个 token，**两个档交替跑**（`RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=0`
      ⇒ 暂存、`=1` ⇒ 直读）、各 7 遍取 `Generation: X t/s` 的**中位数**：

      | 权重 | 暂存 | 直读 | 比值 |
      |---|---:|---:|---:|
      | Q4_K_M | 85.5 t/s | 86.0 | 1.006 |
      | Q5_K_M | 85.7 t/s | 85.7 | **1.000** |

      ⇒ **端到端是平手**（Q4_K 那 0.6% 在散布之内）⇒ **微基准那个 15% 兑现不了**
      ⇒ **默认关是对的**，而且**理由比「还没量」更硬**：量过了，是平手。
      ⇒ **输出逐字节相同**（Q4_K 212 字符、Q5_K 337 字符）⇒ 两个核**在真实
      decode 上也是同一个结果**（不只是那个合成权重的逐位对拍）。
      ⇒ **为什么不兑现**（读数，不是断言）：那 15% 赢在**一个形状**上
      （Q5_K 1024×1024 的窄投影），而**整条 decode 里那个形状占的比重小**
      （Qwen3-0.6B 的投影宽度是 1024/2048 与 3072）⇒ 摊到整条 decode 上就被
      摊平了 ⇒ **这正是微基准不能当结论的原因**。

      **为什么另外八个没做**（row 核 5 个 + pairs 核 3 个）：
      * **row 核**（`q{2,3,4,5,6}_k_matmul.comp`）：暂存的是**同一份** 256 字节，
        但一个 invocation 只算**一条**输出行 ⇒ 权重那边是 8 倍的流量 ⇒ **激活
        那趟往返占比更小** ⇒ Q4_K 的 cooperative 核（同一份暂存、8 条输出行）都
        没赢，它更不会赢；
      * **pairs 核**（`k_pairs.glsl`）：暂存 1 KB（两条行），是三个里最多的 ⇒
        **可能有收益**，但它只有 MoE 模型走（`enable_paired_k_quants`）⇒ 要量的
        是**专家矩阵**的形状，收益也要在那边量 ⇒ 与「decode 路径」这条待办无关，
        该跟 MoE 那条一起量；
      * ⇒ **要推翻这个结论，需要的是一台安静的机器**（独占 GPU）加上**一个
        K-quant 的模型**（端到端）⇒ 那两样到位之前，先把这两个核的数记在这儿。

      ⇒ **这一条结案**（写了两个、量了、其余八个有理由地没做）。
- [x] **给 Q2_K / Q3_K 补 pairs 核 —— 做不到，别做。**（2026-12-28 更正：先前写的
      「补 pairs 核」是错的。）pairs 那把刀的机制是「权重**一个字节一个码**，激活两个
      字节打包成 `x + 65536·y`，一次乘法取出两行的整数点积」：Q4_K 靠拆半字节
      （`lo = packed & 0x0f0f0f0f` / `hi = packed >> 4`）、Q5_K 再补一个高位来做到，
      Q6_K 另有一套。**Q2_K 与 Q3_K 是一个字节四个码**（2 位 / 3 位一组），要变成
      「一字节一码」得把权重摊开 ⇒ 权重字节涨 2–4 倍，正好抵消 K-quant 的意义
      ⇒ **这两个格式不可能有 pairs 核**。真正该做的是把这件事记清楚：
      **（2026-12-30 记清楚了，结论在下面三条地方）**
      ① **机制**：`k_pairs.glsl` 的 `dot_pair` 每次乘的是**一个字节的一个码**
      （`code = bitfieldExtract(w, 8 * k, 8)`）⇒ 权重得是「一字节一码」的布局；
      而 **Q2_K / Q3_K 是「一字节四个码」**（2 位 / 3 位一组）⇒ 要喂给它就得把
      码摊开 ⇒ **权重字节涨 2–4 倍**（Q2_K 的块 84 字节 → 256 字节；Q3_K 的块
      110 字节 → 256 字节）⇒ **正好抵消 K-quant 的意义**（省下来的带宽全被摊开的
      字节吃掉）⇒ **这两个格式不可能有 pairs 核**。
      ② **量化到底差多少**：**RTX 3060 Ti 实测**（探针
      `vulkan_kquant_projection_kernels_on_the_decode_shapes`，同一个 run 内，
      两个核交替计时；**单位是 µs，越小越好**；最后两列是**比值**）：

      | 形状 | Q2_K row | Q3_K row | Q4_K row | Q4_K coop（生产选的那个） | Q3_K/Q4_K coop | Q2_K/Q4_K coop |
      |---|---:|---:|---:|---:|---:|---:|
      | 256×4096 | 8.3 | 16.2 | 8.5 | 10.5 | **1.54×** | 0.79× |
      | 512×4096 | 16.3 | 36.5 | 15.5 | 18.2 | **2.01×** | 0.90× |
      | 1024×256 | 19.9 | 44.5 | 21.3 | 11.0 | **4.05×** | 1.81× |
      | 1024×512 | 19.3 | 47.5 | 24.9 | 16.4 | **2.90×** | 1.18× |
      | 1024×1024 | 24.0 | 48.8 | 23.4 | 16.4 | **2.98×** | 1.46× |
      | 1024×2048 | 25.4 | 53.5 | 28.8 | 23.9 | **2.24×** | 1.06× |
      | 1024×3072 | 24.4 | 84.4 | 44.8 | 38.9 | **2.17×** | 0.63× |
      | 1024×4096 | 24.6 | 84.8 | 41.9 | 45.1 | **1.88×** | 0.55× |
      | 2048×2048 | 39.6 | 99.9 | 51.2 | 37.0 | **2.70×** | 1.07× |
      | 3072×512 | 51.0 | 125.0 | 58.0 | 32.3 | **3.87×** | 1.58× |
      | 3072×1024 | 54.6 | 125.9 | 60.6 | 38.4 | **3.28×** | 1.42× |

      ⇒ **Q3_K 的 row 核比「Q4_K 模型真正跑的那个核」慢 1.5–4.1×**（125H 核显上
      是 5.3–15.0× ⇒ **慢多少是设备的事，不是格式的事**）；**比 Q4_K 的 row 核慢
      1.9–2.4×**。
      **（2026-12-31 更正：上面这张表是权重在系统内存里量的 —— 见事实十四。
      换成设备内存后两个比值是 1.54–4.69× 与 1.95–3.22×（5 遍中位数）⇒
      区间略宽，结论不变：慢的是 Q3_K，不是 Q2_K。）**
      ⇒ **Q2_K 的 row 核在这台机器上并不慢**（0.55–1.81×，**多数形状上比 Q4_K 的
      cooperative 核还快**）⇒ **「Q2_K / Q3_K 没有快核 ⇒ 慢」这个说法是设备相关
      的**：125H 核显上 Q2_K 的 row 比 Q4_K 的 row 慢 1.5–2.6×，这台独显上却
      与 Q4_K 的 cooperative 核大体相当 ⇒ **慢的是 Q3_K，不是 Q2_K**。
      ⇒ **（这台机器的时钟会跳 ⇒ 同一形状连量几遍能差 2 倍（宽形状那几行尤其
      明显）⇒ 上面的数取自一次 run，**结论只取那些几遍都不动的比值** ⇒ 窄投影
      那几行（Q3_K/Q4_K coop = 1.9–4.1×）是最稳的。）**
      ③ **慢在哪（读数，不是断言）**：**看两个核读权重的方式**：
      * **Q4_K**（`q4_k_matmul.comp`）：**按 32 位字取**（36 个字/块），
        内层 **4×8 = 32** 次字级运算 ⇒ **7–80 GB/s**；
      * **Q2_K**（`q2_k_matmul.comp`）：**16 个字**取码（`qs_w[16]`，因为**块是
        84 字节、84 % 4 == 0 ⇒ 起点本来就对齐到字**，shader 的注释里写了这一句），
        再展开成 64 个字节；**16 个字节**取标度（`wbyte`，那 16 个字节是 4 个字
        却按字节取）；内层 **2×4×16 = 128** 次标量运算 ⇒ **4–61 GB/s**；
      * **Q3_K**（`q3_k_matmul.comp`）：**96 次按字节取**（`hm[32]` + `qs_b[64]`，
        因为**块是 110 字节、110 % 4 == 2 ⇒ 起点只对齐到半字** ⇒ 注释里写了
        「the hmask and qs regions are read byte by byte」），内层 **2×4×32 = 256**
        次标量运算 ⇒ **3–28 GB/s**；
      * **Q4_K**（`q4_k_matmul.comp`）：**36 个字**（整块 144 字节），内层
        **4×8 = 32** 次字级运算 ⇒ **7–80 GB/s**。
      ⇒ **Q3_K 的核每块要 96 次字节读与 256 次标量迭代，Q2_K 是 16 次字读 + 16
      次字节读与 128 次迭代，Q4_K 是 36 次字读与 32 次字级运算** ⇒ **Q3_K 慢在
      「按字节读」加上「迭代数翻倍」**，不是慢在格式本身。
      ⇒ **能不能按字读？** **Q2_K 不用改摆法**（块已经对齐到字）⇒ 只需把那 16 个
      标度字节按 4 个字取、内层直接从 `qs_w` 取码（不展开成 `qs_b[64]`）。
      **Q3_K 要改摆法**：把块按 4 字节对齐（110 → **112 字节，+1.8%**）⇒ hmask
      8 个字 + qs 16 个字 + 标度 4 个字 = **28 次字读**（替掉 96 次字节读），
      内层也能直接从字里取码 ⇒ **⇒ 另起一条 TODO（下面那条）。**
      **（数字的出处：TODO-150 事实十一那张表是 125H 核显的；上面这张是 RTX 3060 Ti
      的 ⇒ **两个设备都要看，别把一个设备的比值当另一个设备的。**）**
- [x] **让稠密模型的 decode 走得到 pairs 核 —— 设备内存下它在每个形状都最快**
      **（2026-12-31 从事实十四拆出来；**2026-12-31 做了：Q4_K_M 的 decode
      73.1 → 101.4 t/s（1.39×），Q5_K_M 80.8 → 103.0 t/s（1.27×），输出逐字节
      相同**。）**
      **问题**：把探针的权重换成设备内存之后（事实十四那张表，RTX 3060 Ti，5 遍
      中位数），**pairs 核在这张表的每一个形状上都是最快的**：

      | 形状 | Q4_K coop（decode 现在跑的） | Q4_K pairs | Q5_K coop | Q5_K pairs |
      |---|---:|---:|---:|---:|
      | 1024 × 256 | 9.4 | **8.1** | 9.6 | **8.2** |
      | 1024 × 1024 | 13.3 | **8.3** | 13.4 | **9.2** |
      | 1024 × 3072 | 22.2 | **10.1** | 22.1 | **10.4** |
      | 1024 × 4096 | 27.1 | **10.6** | 26.7 | **11.4** |
      | 2048 × 2048 | 28.8 | **14.8** | 31.2 | **16.7** |
      | 3072 × 1024 | 33.2 | **19.3** | 33.5 | **19.3** |

      ⇒ **Q4_K 快 1.16–2.56×、Q5_K 快 1.17–2.34×**（Q6_K 也快，11 个形状里赢 10 个，
      只有 1024×4096 打平）⇒ **而稠密模型的 decode 永远走不到它**：
      `enable_paired_k_quants()` 只有 minicpm5_moe 调（`src/vulkan/dense.rs:1562`
      那个分支要 Apple 统一内存 + mmap 权重，Windows 上是死路）⇒ 稠密模型
      `paired_k == false` ⇒ `kquant_decode_kernel` 只能返回 Cooperative 或 Row。
      **机制上单行是合法的**：`k_pairs.glsl` 在 `pc.experts == 0`（非路由）时
      `item *= 2; mate = min(item + 1, pc.tokens - 1)` ⇒ `tokens == 1` 时
      `mate == item` ⇒ `paired = false` ⇒ 第二条 lane 空转、**只写一行**
      ⇒ **探针量的就是这个形状**，所以上表不是「多行才有的数」。
      **要做的事**：
      ① **按设备 + 格式开 pairs**，别用一条通用阈值 —— 照
      `default_kquant_cooperative_columns` 那三件套来：**静态默认表**（设备名 +
      格式写死，依据是实测）+ **env 开关** + **一条钉住默认值的测试**；
      ② **逐位门禁**：稠密单行的 pairs dispatch 要与现核**逐位相同**。现在
      pairs 的对拍只在**路由**路径上
      （`paired_k_quant_experts_match_the_per_slot_kernel_bit_for_bit`）⇒ 要补一条
      稠密的；注意 `k_pairs.glsl` 的 Q4_K 分支用 `precise` 把乘加拆开（保 host 的
      舍入），Q5_K 走 `correction` 另一条路 ⇒ **门禁要按格式分别钉**；
      ③ **端到端量**（本地已有 `Qwen3-0.6B-Q4_K_M.gguf` / `Q5_K_M.gguf`）：
      两个档**交替**跑取中位数，**输出逐字节相同**才算过；
      ④ **Q6_K 那条「不进 pairs」的规则要按设备重看**（这台机器上 pairs 赢 10/11）。
      **风险**：pairs 的网格是 `columns/16 × rows/2` ⇒ 窄投影（1024×256）只有 16 个
      workgroup，并行度可能不够（**但探针里它仍然最快**）；另外
      `enable_paired_k_quants` 现在跟着 `tiled_matmul_enabled()`（env
      `RUST_GPU_TILED`）⇒ **别把两个开关缠在一起**。
      **验收**：Qwen3-0.6B Q4_K_M / Q5_K_M 的 decode t/s 提升，输出逐字节相同；
      探针上 pairs 仍是每个形状最快。

      **做了的（2026-12-31）**：
      ① **规则**：`dense_kquant_decode_kernel`（`src/vulkan/ops.rs`）——**单 token 行**
      且设备在实测表里（`default_dense_pairs_columns`：3060 Ti 的 Q4_K / Q5_K
      从 256 列起；**Q6_K 那一格在 2026-01-01 删掉了**，见下面）就走 pairs；
      **多行仍走共享规则**（pairs 会把行配对，那是 MoE 模型
      的路，稠密 prefill 的网格不是那个）；**没量过的设备或格式一律不变**。
      `RMI_GPU_KQUANT_DENSE_PAIRS=0|1` 覆盖（0 = 处处走共享规则，1 = 任意宽度都走 pairs）。
      ② **开关是新的一个字段**（`dense_paired_k`），**不是** `paired_k`：稠密模型没有
      pair table，而专家那条路读的是 `paired_k` ⇒ 开稠密这个不会动 MoE 的专家 dispatch。
      接在 `src/vulkan/dense.rs`（Qwen3 / Llama 那条会话）与 `src/vulkan/qwen35.rs`
      （Qwen3.5 自己建 ops）两处。
      ③ **门**（三道）：
      * `the_dense_pairs_rule_is_the_table`（纯 CPU）——把上面那张表钉住，含
        「没量过的设备不赚」与「Q2_K / Q3_K 没有 pairs 核」；
      * `the_dense_opt_in_selects_the_pairs_kernel`（需设备 +
        `RUST_GPU_DISPATCH_TRACE=2`）——**看 dispatcher 真的选了 `q{4,5,6}_k_pairs`**，
        期望值读的是共享规则（不是第二份拷贝）；没有这道门，下面的逐位对拍在
        「两边跑的是同一个核」时也会过；
      * `the_dense_pairs_kernel_matches_the_shared_kernel_bit_for_bit`（需设备）——
        **稠密单行的 pairs 与现在 decode 跑的核逐位相同**（Q4_K / Q5_K / Q6_K ×
        256 / 1024 / 4096 列，带一条「共享那一档必须真的算出了东西」的防空判）。
        **2026-01-01 改过**：两臂用测试专用 override 强制走**不同的核**，并断言
        dispatcher **实际绑定的 shader 不同**（原来在没入表的设备上两臂跑同一个核，
        这道门等于没做）；**按格式分级**：Q4_K / Q5_K 必须**逐位相同**，Q6_K 只要求
        相对误差 < 1e-4（有些厂商的编译器上那两种转写的末位会差 —— Apple 的
        MoltenVK 上实测有差 ⇒ **Q6_K 不进任何表的默认值**，不拿它当门）。
        这道门是必须的：pairs 保的是**逐 slot 核**的 F32 次序（`kquant_parity` 钉住，
        路由路径有设备测试），而稠密 decode 今天跑的是 **cooperative** 核 ⇒ 那是另一份
        转写 ⇒ **不能拿路由那条对拍代替这一条**。
      ④ **端到端**（RTX 3060 Ti，Vulkan 设备路径，贪心解码 128 token，**两个档交替**
      跑、各 7 遍取 `Generation: X t/s` 的中位数；`RMI_GPU_KQUANT_DENSE_PAIRS=0`
      是共享规则，`=1` 是 pairs）：

      | 权重 | 共享规则 | pairs | 比值 | 7 遍里 pairs 赢了几遍 |
      |---|---:|---:|---:|---:|
      | Qwen3-0.6B **Q4_K_M** | 73.1 t/s | **101.4** | **1.39×** | **7/7** |
      | Qwen3-0.6B **Q5_K_M** | 80.8 t/s | **103.0** | **1.27×** | **7/7** |
      | Qwen3-0.6B Q8_0（对照，Q8_0 没有 pairs 核） | 50.2 | 52.9 | 1.05× | — |

      ⇒ **输出逐字节相同**（三档都是同一段 35 字符）⇒ **pairs 保住了稠密 decode 的
      归约次序**，这不是「换个核算得快一点」，是同一个结果的另一种走法。
      ⇒ **Q8_0 那一行是噪声底**：那个格式没有 pairs 核，两个档跑的是同一段代码，
      1.05× 就是这台机器的散布（共享那档自己 7 遍是 46.9–54.7）⇒ **1.27–1.39× 远在
      噪声之外**。
      ⑤ **没量的**（**2026-01-01 补齐了，见下面那一段**）：**Qwen3.5 那条路径接了
      同一个 opt-in，但当时本地只有 Q8_0 的 Qwen3.5-0.8B**（没有 K-quant 的
      Qwen3.5 权重）⇒ **那条路径的端到端当时没量过**；**Q6_K** 在探针上 11 个形状
      赢 10 个，但**当时没有 Q6_K 的端到端权重** ⇒ 它的默认值只有微基准支撑。
      ⇒ **下面那段把这两处都量上了**（Qwen3.5-0.8B 的 Q4_K_M / Q5_K_M / Q6_K
      与 Qwen3-0.6B 的 Q6_K），**探针的网格也修了** ⇒ 上面的「Q6_K 没有默认值」
      与「11 个形状」都是**旧探针**的数。

      **（2026-01-01 NVIDIA 共享内存补测与修正）** 在 **NVIDIA 共享内存**
      （统一内存、aarch64）上跑同一个探针（权重仍标 `device memory`）。
      ⇒ **先把探针修对，再谈表**：旧探针给**所有**格式都用
      `row_dispatch(outputs/64)` 的网格，而 **Q6_K 的 row 核每 4 个 lane 才算
      1 列**（生产网格是 `outputs/16`）⇒ **Q6_K 的 row 那一臂只算了 1/4 的输出**
      ⇒ 那个数不是「row 核有多快」，是「row 核干了 1/4 的活有多快」。
      现在探针**直接用 `matmul_rows_push()` 返回的生产网格**，并在计时前检查
      **每个核的网格覆盖了每一列输出**（输出先填 NaN，再看有没有 NaN 剩下或全零）
      ⇒ **量出来的每个数都是「整份工作」的数**。
      ⇒ 修正后（同一台机器、同一探针、修正后的网格）：

      | 格式 | pairs 赢的形状 | 例外 / 结论 |
      |---|---|---|
      | Q4_K | **11/12**（1.01–1.67× cooperative） | 唯一的例外是 `1024×3072`（0.98×，打平）⇒ 从 **256** 列起 |
      | Q5_K | 8/12 | **≥2048 列的每一个形状都赢**（1.16–1.73×）；1024 列那一档是**混合**的（`1024×1024` 0.96×、`1024×512` 0.96×、`1024×256` 打平），`3072×512` 0.95× ⇒ 从 **2048** 列起 |
      | Q6_K | **11/12**（1.07–1.51× row） | 唯一的例外是 `1024×3072`（0.93×）⇒ 从 **512** 列起 |

      ⇒ **表按这台机器自己的读数来，不照搬 3060 Ti 的「从 256 起」**：
      `default_dense_pairs_columns` 现在是 3060 Ti 的 **Q4_K / Q5_K = 256**
      （**Q6_K 那一格删掉了** —— 旧读数来自只算 1/4 工作的探针，不能用），
      加上这台机器的 **Q4_K = 256 / Q5_K = 2048 / Q6_K = 512**。
      统一内存并不是「pairs 失效」——宽投影上它仍有 1.1–1.7× 收益。
      **端到端**（这台机器，Vulkan，贪心 128 token，`--kv-cache f16 --threads 4
      --temp 0`，**三个档交替跑**、各 7 遍取 `Generation: X t/s` 的中位数；
      **off** = 共享规则、`RMI_GPU_KQUANT_DENSE_PAIRS=0`；**default** = 表本身；
      **on** = `=1`，处处走 pairs）：

      | 权重 | off（共享规则） | default（表） | on（处处 pairs） | default 比 off | on 比 off | default 赢的遍数 |
      |---|---:|---:|---:|---:|---:|---:|
      | Qwen3-0.6B Q4_K_M | 76.8 t/s | **82.5** | 82.2 | **1.074×** | 1.070× | 7/7 |
      | Qwen3-0.6B Q5_K_M | 75.6 | **79.2** | 79.2 | **1.048×** | 1.048× | 7/7 |
      | Qwen3-0.6B Q6_K | 67.4 | **73.1** | **74.5** | **1.085×** | **1.105×** | 6/7 |
      | Qwen3.5-0.8B Q4_K_M | 42.8 | **44.9** | 44.6 | **1.049×** | 1.042× | 7/7 |
      | Qwen3.5-0.8B Q5_K_M | 42.0 | 41.5 | 41.3 | 0.988× | 0.983× | 5/7 |
      | Qwen3.5-0.8B Q6_K | 39.3 | **42.1** | 41.7 | **1.071×** | 1.061× | 7/7 |

      ⇒ **三档的输出逐字节相同**（Qwen3.5 的 stdout 直接全等；Qwen3 去掉
      `loaded in` 与 `[N output tokens in Xms]` 两个时间戳后全等）⇒ 那不是
      「换个核算得快一点」，是**同一个结果的两种走法**。
      ⇒ **Q5_K 那一档单独看过**（两个只差「Q5_K 的下限」的 build **交替跑**、
      各 7 遍取中位数，其余完全一样）：Qwen3-0.6B 上 **+2.8%**（下限 2048 ⇒
      FFN 的 3072 列那两条走 pairs 赢）、Qwen3.5-0.8B 上 **+1.0%**（打平，
      在噪声内）⇒ **2048 这一档保留**：赢的模型上是赚的，打平的模型上不亏。
      （那台机器当时还有别的任务在占着 GPU ⇒ **绝对值被压低**（21 t/s 而不是
      42 t/s），但两臂是交替跑的 ⇒ 比值仍然有意义。）
      ⇒ **default 那一列是「按实测表开」的收益，`on` 那一列是「不管形状都开」
      的收益** ⇒ **default 不总是赢**（表按形状挑，比「处处开」保守）⇒ 这就是
      **表存在的理由**：它只在量过的形状上开。
      ⇒ **顺手修掉三处**：
      ① 探针的 `production picks` 标签改读 `dense_kquant_decode_kernel`
      （原来还读旧的共享规则，在 3060 Ti 上会标 `cooperative` 而实际模型已走
      pairs）；
      ② `RMI_GPU_KQUANT_DENSE_PAIRS` 只认 `0|1`，且先查格式白名单再应用
      override（否则强制 =1 时 Q2_K / Q3_K 也会被规则函数说成 pairs，虽然
      dispatcher 找不到 pipeline 会静默退回）；
      ③ **两个开关的优先级写死**：`RMI_GPU_KQUANT_DENSE_PAIRS`（0|1）最大；
      它没设而 `RMI_GPU_KQUANT_COOPERATIVE` 设了 ⇒ **稠密 pairs 的表让位**，
      共享规则按那个开关走（row / cooperative）；两个都没设 ⇒ 表本身
      ⇒ **旧的 row / cooperative 对照命令仍然量的是那两个核**，不会被稠密
      pairs 截走。
      ⇒ **审查提的四条也一并修掉**（逐位对拍必须真的跑两个不同的核）：
      **探针网格**（上面那条）、**逐位对拍的两臂用测试专用 override 强制走不同
      的核并断言实际绑定的 shader 不同**（原来两臂在没入表的设备上会跑同一个核，
      对拍等于没做）、**开关优先级**（上面 ③）、**三档端到端**（上面那张表）。

      **顺手记一条探针的坑**（2026-12-31，**#526 已经做掉了**）：
      `upload_device_static_filled_staged` 在**显存堆满**时（`alloc_device_buffer`
      返回 `OutOfMemory`）会**直接把 staging buffer（host 可见）当设备 buffer 返回，
      不报错也不打印** ⇒ **六个计时探针在显存被占满的机器上会静默量回 PCIe 上的数**，
      而输出看起来一模一样。**#526 把这条关掉了**：退回被计数（进程里第一次会打
      一行），每个探针上传后也标出自己量的是哪种内存 ⇒ 「量错了」和「量对了」不再
      长得一样 ⇒ **量这张表之前先看那行标记**（`[GPU] probe weight: ...`）。

      **关联**：本文件里事实十四、本文件里「查清 decode 走哪个核」那条、
      `src/vulkan/ops.rs` 的 `dense_kquant_decode_kernel` /
      `enable_dense_paired_k_quants` / `kquant_decode_kernel`、
      `shaders/glsl/k_pairs.glsl`。
- [ ] **核读一个冷矩阵只有 37–44 GB/s（DRAM 能给 448）—— 访存模式是 decode 真正的瓶颈**
      **（2026-12-31 从事实十六与「每 token 310 个 dispatch」那两条拆出来。）**
      **问题**：事实十六量出来的事实：
      * **模型实测 35 GB/s**（263 MB 的权重 ÷ 7.4 ms 的 GPU 执行）；
      * **核读冷矩阵只有 37–44 GB/s**（`the_kernel_rate_over_a_cold_weight`：8 个矩阵
        轮着读，总量远超 L2）⇒ **模型已经跑在核的冷读速率上**；
      * **同一个核读热矩阵（连读 64 次，权重在 L2 里）是 57–134 GB/s** ⇒ 差的不是
        带宽，是**访存模式**；
      * **DRAM 的峰值是 448 GB/s** ⇒ 37–44 只占 **8–10%**。
      ⇒ **「decode 只跑到显存的 10%」（事实一）这个说法今天有了机制**：不是字节
      总量不够，也不是 dispatch 的个数（去掉 9% 的 dispatch 量了，0% 收益）⇒
      **是每个 workgroup 的访存模式**。
      **机制（读 `shaders/glsl/k_pairs.glsl`）**：一个 workgroup 管 **16 个输出列**，
      每个 lane 处理一个列 ⇒ **同一时刻读的是 16 个相距很远的位置**（列间距 =
      一个输出行的全部块）⇒ DRAM 每次要开很多行 ⇒ **行命中率低**；而且**工作集小**
      （一个投影 0.6–4.7 MB）⇒ **并发读不够**，打不满带宽。
      **要做的**（按可能性排序，**每一步都要量**）：
      ① **让一个 workgroup 读连续的字节**：把「16 个输出列 × 一个块」改成
      「一个输出列 × 16 个块」⇒ 访存变成顺序的 ⇒ **但那会改核的布局**
      （`k_pairs.glsl` 的 `column` 计算与 `input_pair` 的打包都跟着变）
      ⇒ **这是要改 shader 的** ⇒ **门禁是那条逐位对拍**
      （`the_dense_pairs_kernel_matches_the_shared_kernel_bit_for_bit`）**加上
      `src/vulkan/kquant_parity.rs` 的转写表**（`k_pairs` 的 F32 次序在里面）；
      ② **加大工作集**：一次 dispatch 读多个矩阵（⇒ 权重打包得更连续）
      ⇒ 与「一次提交覆盖多层」那条是同一件事的两面；
      ③ **换核**：Q8_0 的 transposed 布局（`q8_matmul_transposed.comp`）就是
      **为了连续读而重排的** ⇒ **K-quant 没有 transposed 布局** ⇒ 也许那才是
      K-quant 缺的布局（与「Q2_K / Q3_K 按字读权重」那条是同一类：布局跟着权重走）。
      **验收**：冷读速率（`the_kernel_rate_over_a_cold_weight`）上到 **100 GB/s 以上**
      ⇒ 端到端 t/s 相应上升，**输出逐字节相同**。
      **风险**：① 改 shader ⇒ **要有可复现的工具链**
      （`scripts/vulkan-shaders.sh update` + `shaders/manifest.sha256`，manifest 保持 LF）
      ⇒ **本机没有那个工具链** ⇒ **先在别的机器上做**，或者先做 ②/③。
      **关联**：本文件里事实十四、事实十六（含当天的更正）、「每 token 310 个
      dispatch」那条、事实一、`shaders/glsl/k_pairs.glsl`、
      `src/vulkan/kquant_parity.rs`。
- [x] **每 token 310 个 dispatch，其中 141 个是重复的量化 —— 做了，量了：不是答案**（2026-12-31）
      **（2026-12-31 从事实十六拆出来；**当天就量完了：改动是对的，输出逐字节相同，
      但端到端**没有收益** ⇒ 原因见下 ⇒ 这条待办的**前提是错的**，真正的瓶颈在
      访存模式上，不在 dispatch 的个数上**。）**
      **问题**：事实十六量出来：**Qwen3-0.6B 的每个 decode token 有 310 个 dispatch**
      （28 层 × 11 + 2），**141 个是 `quantize_q8_k`**。而 **Q、K、V 三个投影读同一个
      激活，却各自量化了一遍**（dispatch log 里是连续三个 `quantize_q8_k grid=4x1x1`）。
      **要做的**：让 Q/K/V 与 gate/up 共享一次量化 —— 仓库里**已经有这个机制**
      （`record_shared_input_projections`，MiniCPM5 的 MoE 路径在用），稠密路径没用它。
      **做了**：`record_shared_input_projections` 加了 Q8_K 的两个区域参数
      （`q8k` / `q8k_scales`），稠密路径的 split 投影组（Q/K/V、gate/up）改走它
      ⇒ **每层从 11 个 dispatch 降到 9 个**（4 个量化 + 4 个投影 + 1 个 silu）
      ⇒ **每 token 282 个（原 310）**，**输出逐字节相同**。
      **量了**（Qwen3-0.6B Q4_K_M，128 token，两个档**交替**跑、各 7 遍取中位数，
      `RMI_VULKAN_DENSE_SHARED_QUANTIZE=0|1`）：

      | 档 | 中位数 | 7 遍 |
      |---|---:|---|
      | 每投影各量化一次 | 131.2 t/s | 116.3–135.1 |
      | 共享一次量化 | 132.0 t/s | 127.2–137.0 |

      ⇒ **+0.6%，在散布之内**（两个档的 7 遍范围大幅重叠）⇒ **省 28 个
      dispatch/token（9%）换不到时间** ⇒ **dispatch 的固定开销不是瓶颈**。
      ⇒ **默认关**（`RMI_VULKAN_DENSE_SHARED_QUANTIZE=1` 才开 ✓）—— 与仓库里
      `RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT` 那条「微基准赢了 15%、端到端是平手、
      所以默认关」的先例同形。
      ⇒ 这与事实十六的更正一致：**GPU 执行约 7.4 ms/token**（不是 2.9），
      **模型已经跑在核读冷权重的速率上**（35 GB/s vs 核的 37–44 GB/s）⇒
      **下一刀在访存模式上**（每个 workgroup 读 16 个输出列的块，跨列步长大 ⇒
      DRAM 的行命中率低；工作集小 ⇒ 并发读不够）。
      ⇒ **这条待办结案**：机制做对了（少 9% 的 dispatch），但那不是瓶颈 ⇒
      **默认关**。**留下的**：`RMI_VULKAN_DENSE_SHARED_QUANTIZE=0|1` 这个开关
      （0 = 每投影各量化一次，1 = 共享）与 `record_shared_input_projections` 的
      K-quant 支持留在仓库里 —— 前者是复现那个测量用的，后者让别的走同一条路的
      模型能用（MoE 那条已经在用了）。
      **关联**：本文件里事实十六（含当天的更正）、本文件里「Vulkan 的每次 dispatch
      后面都跟一次全屏障」那条、`src/vulkan/ops.rs` 的
      `record_shared_input_projections` / `record_selected_weight_matmul_rows_inner`、
      `src/vulkan/dense.rs` 的 `record_projection_group`。

- [x] **把同格式的投影合进一个 dispatch（Q+K）—— 做了，量了：+3.7~3.9%，真的赢了**（2026-12-31）
      **（2026-12-31 从「核读一个冷矩阵只有 37–44 GB/s」那条的第 ② 步「加大工作集」
      拆出来。）**
      **问题**：**Qwen3-0.6B 的分层量化是混的**：28 层里 **14 层全是 Q4_K**
      （⇒ Q、K、V 已经合进一个 dispatch，`grid=128x1x3`）、**14 层的 V 与 down 是
      Q6_K**（⇒ Q、K、V 各一个 dispatch）。而 **Q 与 K 在所有层里都是 Q4_K**
      ⇒ **它们可以合进一个 dispatch**（核有槽位：`w0/w1/w2` + `output0-2`）。
      **为什么值得试**：不是「少一次 dispatch」（事实十六：dispatch 的固定开销不是
      瓶颈）⇒ 而是 **grid 变大**：一个 dispatch 覆盖 2 倍的 workgroup ⇒ **并发读
      更多** ⇒ 冷矩阵读得更快（`the_kernel_rate_over_a_cold_weight`：64 个 workgroup
      时 37 GB/s，512 个时 128 GB/s）。
      **做了**：`src/vulkan/dense.rs` 的投影分组规则从「全同格式才 grouped」改成
      **按格式切成连续的 run**（`format_runs`）⇒ Q+K 一个 dispatch（`grid=128x1x2`）、
      V 一个 ⇒ **310 → 282 个 dispatch/token（−9%）**，**输出逐字节相同**。
      **量了**（RTX 3060 Ti，200 token 的长输出，两个档**交替**跑，取中位数）：

      | 模型 | 档 | 中位数 | 最小 | 最大 |
      |---|---|---:|---:|---:|
      | Q4_K_M | 每个投影一个 dispatch | 90.30 t/s | 88.20 | 99.60 |
      | Q4_K_M | **同格式的合一个 dispatch** | **93.90 t/s** | 90.10 | 99.70 |
      | Q5_K_M | 每个投影一个 dispatch | 93.60 t/s | 87.50 | 97.20 |
      | Q5_K_M | **同格式的合一个 dispatch** | **97.10 t/s** | 88.80 | 99.70 |

      ⇒ **+3.9% / +3.7%**，且**配对里赢了 17/21（Q4_K_M）与 12/15（Q5_K_M）**
      ⇒ **不是平手** ⇒ **默认开**（`RMI_VULKAN_DENSE_GROUP_PROJECTIONS=0` 才关）——
      与仓库里 `RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT`（默认开）那条同形；
      与 `RMI_VULKAN_DENSE_SHARED_QUANTIZE`（默认关，因为量出来是平手）不同形。
      **为什么只赢这么点**：pairs 核的 grid 按**最宽的槽**算
      （`columns = max(rows0, rows1, rows2)`）⇒ **K 只有 Q 的一半宽**
      （1024 vs 2048 列）⇒ **一半的 workgroup 是白做的**（`valid = column < rows`
      为假的那些仍要走完整个 block 循环 —— barrier 不许它们提前退）⇒
      **并发度的收益被这份浪费抵掉** ⇒ **等 pairs 核的 grid 改成按槽算**，
      这条能拿到的更多。
      **（2026-01-01 在 NVIDIA 共享内存机器上复核）** 同一台机器（统一内存、
      aarch64）上重跑同一组对照（`RMI_VULKAN_DENSE_GROUP_PROJECTIONS=0` 关、
      `=1` 开，**交替 9 遍取中位数**；`--kv-cache f16 --threads 4 --temp 0`、
      贪心 128 token）：

      | 模型 | 关（每投影一个 dispatch） | 开（默认） | 比值 | 每 token 的 dispatch | 输出 |
      |---|---:|---:|---:|---:|---|
      | Qwen3-0.6B Q4_K_M | 78.9 t/s | **80.2** | **1.017×** | 310 → **282** | 逐字节相同 |
      | Qwen3-0.6B Q5_K_M | 79.4 | **80.9** | **1.019×** | 310 → **282** | 逐字节相同 |
      | Qwen3.5-0.8B Q4_K_M | 47.0 | 46.5 | 0.989×（噪声内） | 40706 → 40706（**没变**） | 逐字节相同 |
      | Qwen3-0.6B Q6_K | — | — | 计数全同 | — | — |

      ⇒ **这里只赚 +1.7~1.9%**（3060 Ti 是 +3.7~3.9%）⇒ **赢，但赢得少一半**
      ⇒ 这台机器的冷读速率就是瓶颈（事实十六）⇒ 省下来的 dispatch 固定开销在
      带宽受限下不值钱 ⇒ **默认开的决定在两台机器上都成立**（两台都是正的）。
      ⇒ **两个缺口**：
      ① **覆盖**：分组只在 `src/vulkan/dense.rs`（Qwen3 / Llama 那条路）；
      **Qwen3.5 自己建 ops**（`src/vulkan/qwen35.rs`）**没有这层分组** ⇒
      Qwen3.5-0.8B 两档的 dispatch 数**一模一样**（40706）⇒ 端到端也没差别。
      而 Qwen3.5 的形状更偏（**Q=4096、K=512**）⇒ 若照搬同样的分组，
      **浪费会是 78%**（8192 vs 4608 列单位）⇒ **现在没接反而是对的**。
      ② **浪费**：这台机器上 Qwen3-0.6B 的 [Q,K] 合成一个 dispatch
      （`grid=128x1x2`，2048 列宽）而 **K 只有 1024 列** ⇒ **槽 1 的一半
      workgroup 是死的** ⇒ 这个 dispatch 做了 4096 列单位的活、有用的只有 3072
      ⇒ **33% 白做**（烧的是算力与 L2，不是 DRAM ⇒ 带宽受限的机器上代价小）。
      ⇒ **两个缺口都要先有「pairs 核的 grid 按槽算」** ⇒ 见下面那条待办。
      ⇒ **留下的**：`RMI_VULKAN_DENSE_GROUP_PROJECTIONS=0|1` 这个开关、
      投影分组规则（`ProjectionGroup` 的 part 结构）、`format_runs`。
      **关联**：本文件里事实十六、「核读一个冷矩阵只有 37–44 GB/s」那条、
      「每 token 310 个 dispatch」那条、`src/vulkan/dense.rs` 的
      `record_projection_group` / `format_runs` / `dense_group_projections_enabled`。

- [ ] **pairs 核的 grid 按槽算 —— 现在最宽的槽决定整个 dispatch 的列宽，窄槽的一半 workgroup 是白做的**
      **（2026-01-01 在 NVIDIA 共享内存机器上量「把同格式的投影合进一个 dispatch」
      时查出来的。）**
      **问题**：pairs 核的 push 里 `pc.rows0/rows1/rows2` **已经带了每个槽的行数**
      ⇒ 核知道哪个 workgroup 无效（`valid = column < rows`）⇒ 但 **grid 的 x 只有
      一个跨度**（`columns = max(rows0, rows1, rows2)`）⇒ **窄槽的那一半 workgroup
      是死的**：它们仍要走完整个 block 循环（barrier 不许提前退），读的是 row 0 的
      权重 ⇒ **烧算力与 L2，不烧 DRAM**。
      **浪费有多大**（按列单位算）：

      | 模型 | 分组 | grid | 各槽列宽 | 做了 / 有用 | 白做 |
      |---|---|---|---|---|---:|
      | Qwen3-0.6B | [Q,K] | `128x1x2` | Q 2048 / K 1024 | 4096 / 3072 | **33%** |
      | Qwen3.5-0.8B | [Q,K]（**还没接**那层分组） | — | Q 4096 / K 512 | — | 若接：**78%** |

      **要做的**：改 pairs 核的**列映射**（每个槽自己的列跨度 ⇒ push 里加「每槽列宽」
      或按槽的 x 起点）+ dispatch 的 x 跨度跟着变 ⇒ **这是核的改动，不是 dispatch 层
      能解决的** ⇒ 改完要把 `kquant_parity` 与稠密那条逐位对拍再跑一遍。
      **顺序**：**先量那 33% 值多少钱，再决定改不改**（本机带宽受限 ⇒ 算力被掩盖 ⇒
      代价可能接近 0；**这个代价本机没单独量过**，只量了「分组开 vs 关」的净值：
      Qwen3-0.6B Q4_K_M **+1.65%**、Q5_K_M **+1.89%**，3060 Ti 上 +3.9% / +3.7%）。
      ⇒ **量完再把 `format_runs` 那层接到 `src/vulkan/qwen35.rs`**（Qwen3.5 自己建
      ops ⇒ 现在没有这层分组；它的形状更偏 ⇒ 现在不接是对的）。
      **关联**：上面那条「把同格式的投影合进一个 dispatch」、本文件里事实十六、
      `shaders/glsl/k_pairs.glsl` 里 `column` / `valid` 那两行、
      `src/vulkan/dense.rs` 的 `record_projection_group` / `format_runs`。

- [x] **两个布局探针（native / transposed / split）还在 PCIe 上量 —— 做了：搬上设备内存重测，事实五与事实六的结论要改**（2026-12-31）
      **（2026-12-31 从事实十五拆出来；当天就量完了。）**
      **问题**：`q8_layouts_and_kernels`（`q8_decode_shapes_layouts_and_kernels`）与
      `q8_chunked_dispatch` 仍用 `upload_static` 上传权重 ⇒ **两臂都在系统内存里，
      核都是过 PCIe 读的**（它们现在会标 `host memory (upload_static)`）。
      事实五「仓库里已有的 transposed 布局在 decode 上**没有**收益」与事实七
      「split 布局量过了，不赢」就是从它们来的 ⇒ **两臂都被总线盖住时，布局那点
      差别可能量不出来**。
      **做了**：两个探针的权重都改成 `upload_device_static`，并把「设备堆满了
      退回 host 内存」变成**硬门**（`assert`）⇒ 两臂都可比、且一定在设备内存里。
      **量了**（RTX 3060 Ti，同一台机器）：
      * **事实五**：**转置布局对 row 核快 19–31%**（PCIe 上看不出来）⇒
        「布局没差别」这句只对 native/transposed 之间的比较成立；**但 decode
        用的 cooperative 核在四个形状上仍然最快**（25–60 µs）⇒ **结论不变，
        理由要改**；
      * **事实六的「拆成多次 dispatch」**：**在设备内存上是小赢**（宽形状
        1024×4096 **58.5 → 51.9 µs（−11%）**、3072×1024 133.4 → 125.0（−6%））
        ⇒ 「内存管线填不满」这条拿到了正面证据（当年在 PCIe 上定不了）；
      * **事实七**：它的数是 **PCIe 时代**的（同一个形状 287.4 vs 现在的
        25.2 µs）而且**那个 split 核不在仓库里** ⇒ **本机没法重测** ⇒
        结论仍成立，但它是 PCIe 时代的结论。
      ⇒ **留下的**：两个探针现在一定在设备内存里量（并且退回 host 内存会
      直接 `assert` 失败，而不是安静地量出总线的数）。
      **关联**：本文件里事实五、事实六、事实七、事实十四、事实十五；
      `src/vulkan/ops.rs` 的 `q8_layouts_and_kernels` / `q8_chunked_dispatch`。
- [x] **「拆成多次 dispatch、块之间不插屏障」在设备内存上是小赢 —— pairs 核的窄投影能不能这么拆？—— 量了：不能**（2026-12-31）
      **（2026-12-31 新开，当天就量完了。）**
      **问题**：事实六里那条「拆成多次 dispatch」在 **PCIe 上定不了**，在
      **设备内存上是小赢**（1024×4096：58.5 → 51.9 µs，−11%；3072×1024：
      133.4 → 125.0 µs，−6%）⇒ **「内存管线填不满」这条机制第一次拿到了正面
      证据**。
      **但那是在 row 核（transposed 布局）上量的**：decode 现在用的是
      **pairs 核**（每个 workgroup 16 个输出列）与 **cooperative 核**（一个
      workgroup 一行）⇒ **它们的 grid 更大**（Qwen3-0.6B 的投影：Q 128 个
      workgroup、K/V/wo/down 各 64 个、gate_up 384 个）⇒ **窄投影的 grid 仍然
      填不满 38 个 SM** ⇒ **拆不拆还没量**。
      **要做的**：
      ① **拆的粒度**：输出列（pairs 核的 `column` 区间）或输出行（row 核），
      **每个 dispatch 绑各的权重区间**（探针里已经有这个机制：
      `q8_chunked_dispatch` 的 per-chunk 绑定）；
      ② **块之间不插屏障**（这正是这个机制的全部）；
      ③ **量**：在 **pairs 核**上量「一个投影拆成 2 / 4 块」⇒ 门是
      **输出逐字节相同** + **dispatch 数多了但时间少了**；
      ④ **注意**：拆分是**每个投影**的事，而 dense 路径的分组（Q+K 一个
      dispatch）**与它正交** ⇒ 两个开关要能同时开。
      **风险**：**多出来的 dispatch 每个都要绑一份描述符**（探针里是
      「每个块一份」）⇒ 描述符池要够；**拆分不改变读到的字节** ⇒ 数值上安全。
      **量了**（新探针 `the_pairs_kernel_split_into_dispatches`，RTX 3060 Ti，
      权重在设备内存上，**输出逐字节相同**）：

      | 形状 | whole | 拆 2 块 | 拆 4 块 |
      |---|---:|---:|---:|
      | 1024 × 1024 | **13.2 µs**（45 GB/s） | 13.5 µs（44） | 15.1 µs（39） |
      | 1024 × 3072 | **16.5 µs**（107 GB/s） | 16.5 µs（107） | 17.3 µs（102） |
      | 3072 × 1024 | **24.3 µs**（73 GB/s） | 26.3 µs（67） | 27.7 µs（64） |

      ⇒ **对 pairs 核是负收益**（拆得越细越慢）⇒ **这条待办结案**。
      ⇒ **为什么和 row 核相反**：row 核一个 workgroup 只做 64 行 ⇒ 拆开的
      块之间那点「跨 dispatch 的重叠」能省下波次量化（事实四）；而 **pairs 核
      一个 workgroup 做 16 个输出列 × 整行输入** ⇒ **dispatch 边界的尾巴小
      得多** ⇒ 省下的不够多出来的那次 `bind` + `dispatch`。
      ⇒ **所以事实六那条「拆成多次 dispatch 是小赢」只对 row 核成立** ⇒
      **decode 现在用的核不吃这个招** ⇒ **下一刀不在这里**。
      ⇒ **留下的**：探针 `the_pairs_kernel_split_into_dispatches`（含 per-chunk
      绑定的样板：每块各绑各的权重区间与输出区间，块之间不插屏障）。
      **关联**：本文件里事实四（内存管线填不满）、事实六（那条表格）、
      事实十四、事实十六；`src/vulkan/ops.rs` 的 `q8_chunked_dispatch`
      （per-chunk 绑定的样板）与 `the_pairs_kernel_split_into_dispatches`。
- [x] **同一个组里的两个投影能不能不插屏障、让它们的权重读重叠？**
      **（2026-12-31 新开，当天量完：屏障是真的贵，但端到端赢得很少
      （+0.8% / +3.2%）—— 开关留着，默认关，用户可主动开。）**
      **问题**：decode 的 step 里，**设备等是 6.0 ms / 7.4 ms（81%）** ⇒
      **GPU 是瓶颈** ⇒ 而 GPU 的时间在**读冷权重** ⇒ ⇒ **能让两次读同时在飞里，
      就是直接对着瓶颈加并发**。
      **现在的样子**：Q、K、V 三个投影读同一个激活，但它们是**三个 dispatch**，
      每个 dispatch 后面跟一次**全屏障** ⇒ **Q+K 那一组（#537 之后是一个
      dispatch）与 V 之间也有屏障** ⇒ **两次读不重叠**。
      **为什么没被量过**：「去掉重复的量化」那个实验（#529）省掉的是**工作量**
      （56 个量化 dispatch + 它们的屏障），**不是序列化** ⇒ 它量的是「屏障的
      固定开销」，不是「屏障挡住的并发」⇒ **两件事不一样**。
      **要做的**：
      ① **共享量化 + 不插屏障**：Q/K/V 三个投影共享一次量化（那个开关已经
      在仓库里：`RMI_VULKAN_DENSE_SHARED_QUANTIZE=1`）⇒ 三个投影之间就没有
      数据依赖了（读同一份量化激活、写不相交的输出）⇒ **屏障可以去掉**
      ⇒ 两次读的权重可以同时在飞里；
      ② **门禁**：输出**逐字节相同**（屏障去掉不改变算术，只改变顺序）；
      ③ **量**：端到端 t/s（两个档交替，各 13 遍取中位数）+ 提交跟踪里的
      设备等（**必须变短**，否则说明屏障本来就不挡并发）；
      ④ **注意**：这与 #537 的「同格式的投影合一个 dispatch」是**正交**的
      （一个是「几个矩阵一个 dispatch」，一个是「几个 dispatch 不隔开」）
      ⇒ 两个开关要能同时开。
      **风险**：**屏障去掉后，依赖关系要一条条对清楚** —— Q/K/V 写的是不相交的
      输出区域，读的是同一份量化激活 ⇒ **可以**；但**共享量化**意味着 V 的
      量化字节是 Q/K 那次写的 ⇒ **V 的 dispatch 之前必须有一次屏障**
      ⇒ **去掉的是「投影之间的屏障」，不是「量化与投影之间的屏障」**。
      **关联**：本文件里事实十六（含当天的两次更正）、「把同格式的投影合进一个
      dispatch」那条、「每 token 310 个 dispatch」那条；
      `src/vulkan/ops.rs` 的 `record_linear_dispatch_deferred` /
      `record_selected_weight_matmul_rows_inner`；`src/vulkan/dense.rs` 的
      `record_projection_group`。

      #### 2026-12-31 实测：屏障本身 3.7～13.2 µs/次，端到端赢，但很小

      **先量屏障本身**（`vulkan_barrier_forms_cost_per_dispatch`，RTX 3060 Ti，
      每个形状取最快的一遍）：

      | 形状 | 全局屏障 | arena | 无屏障 | **屏障本身** |
      |---|---|---|---|---|
      | 1024×1024 | 9.42 µs | 9.72 | 5.77 | **3.65 µs** |
      | 1024×3072 | 20.05 µs | 21.86 | 14.75 | **5.30 µs** |
      | 3072×1024 | 27.28 µs | 28.10 | 14.08 | **13.20 µs** |
      | 1024×4096 | 26.86 µs | 28.27 | 19.10 | **7.76 µs** |

      ⇒ **屏障不是免费的，而且越宽越贵**（最贵的那档正是 `3072×1024`）；
      `arena` 那种窄化**不便宜**（-0.3～-1.8 µs，噪声里）—— 这与 2026-12-14
      「② 的收益是零」一致。

      **再量端到端**（`RMI_VULKAN_DENSE_SHARED_QUANTIZE=1` 两档都开，两个档
      交替跑 13 遍取中位数，Qwen3-0.6B，`--compute vulkan --temp 0`，128 token）：

      | 档 | 有屏障 | 不插屏障 | 中位数 | 逐对胜负 |
      |---|---|---|---|---|
      | Q4_K_M | 106.30 t/s | 107.10 t/s | **+0.8%** | 11 / 2 |
      | Q5_K_M | 95.20 t/s | 98.20 t/s | **+3.2%** | 13 / 0 |

      ⇒ **两档的输出逐字节相同**（212 / 337 字符）⇒ 门禁 ① 过；
      **提交跟踪**（Q5_K_M 一次）：**屏障数 66 702 → 64 910**（-1 792 ⇒
      **每 token 14 次**，正好是那 14 层「V 是 Q6_K、Q/K 是 Q4_K」的双 part 层）、
      **设备等 1260.0 → 1231.0 ms（-2.3%）** ⇒ 门禁 ② 过（屏障确实挡了并发）。

      ⇒ **赢，但很小**：中位数 +0.8% / +3.2%，26 对里 24 胜 2 负。
      **（这一组数是 #525 合进来之后量的** —— 那一版把 3060 Ti 的 pairs 表里
      那一格 Q6_K 删掉了 ⇒ V 投影改走共享规则 ⇒ **绝对值低了**（Q4_K_M
      113 → 106 t/s）⇒ **赢的比例没变**。合并前量过一遍：中位数一样
      （+0.8% / +3.4%），但逐对胜负是 7/6 与 8/5 ⇒ **中位数是稳的那个，
      逐对胜负是噪声**，两遍一起看才说得清。）

      ⇒ **为什么这么小**：每 token 只省 14 次屏障（0.23 ms/token 的设备等），
      而一次 decode 的设备等是 6 ms ⇒ **上限本来就只有 ~3%**。

      ⇒ **结论：默认关**（`RMI_VULKAN_DENSE_DEFER_GROUP_BARRIER=1` 才开），用户可主动开：
      **量了，赢，但很小**（每 token 只省 14 次屏障 ⇒ 上限本来就只有 ~3%）
      ⇒ 不值得为它改默认路径。
      **验证范围**：只在 Qwen3-0.6B（Q4_K_M / Q5_K_M，RTX 3060 Ti）上量过。
      MiniCPM5-MoE 的设备路径（`src/models/minicpm5_moe/device.rs`）走的是同一个
      `record_shared_input_projections` ⇒ 开着这个开关它同样会去掉投影之间的屏障，
      **那条路径没量过**。
      **开关留着**，因为它是这条的复现方式，而且**代码里那条依赖关系是真的**：
      `record_shared_input_projections` 只在**下一个投影读同一份量化字节**时
      才去掉屏障 —— 一个不共享、要重新量化的投影会**覆盖上一个投影还在读的
      scratch** ⇒ 那道屏障是承重的，不是装饰。
- [ ] **Q2_K / Q3_K 的 row 核按字读权重（把块对齐到 4 字节）** ——
      **（2026-12-30 从上一条拆出来：上一条量出来的「慢在哪」指向这里。）**
      **问题**：Q3_K 的 row 核**每块 96 次按字节读**权重（`hm[32]` + `qs_b[64]`），
      因为**块是 110 字节、起点只对齐到半字** ⇒ 内层还要 **256 次标量迭代**
      （Q2_K 是 16 次字读 + 128 次迭代，Q4_K 是 36 次字读 + 32 次字级运算）
      ⇒ **Q3_K 的 row 核比「Q4_K 模型真正跑的那个核」慢 1.5–4.1×**（RTX 3060 Ti
      实测；125H 核显上是 5.3–15.0×）。**Q2_K 不慢**（这台机器上它的 row 核与
      Q4_K 的 cooperative 核大体相当 ⇒ **要改的是 Q3_K**）。
      **改法**：
      * **Q3_K**：**要改权重的摆法** —— 块 110 → **112 字节**（**+1.8%**）⇒
        hmask 8 个字 + qs 16 个字 + 标度 4 个字 = **28 次字读**（替掉 96 次字节读）
        ⇒ 内层直接从字里取码（不再展开成 `qs_b[64]`）⇒ 迭代数也能从 256 降下来；
      * **Q2_K**：**不用改摆法**（块 84 字节、84 % 4 == 0 ⇒ 起点本来就对齐到字）
        ⇒ 只需把那 **16 个标度字节按 4 个字取**（现在是 16 次 `wbyte`）、
        内层直接从 `qs_w[16]` 取 2 位码（不展开成 `qs_b[64]`）。
      ⇒ **数值上必须逐位相同**（Q3_K 的整数部分「和的次序是自由的」⇒ 摆法不影响
      整数部分；**但那个浮点尾巴的次序不能动**：一个舍入后的 `d_total`，然后八
      个 `total += d * float(aux32[l])` **依次、不融合**地加 ⇒ 见
      `q3_k_matmul.comp` 顶上的注释）⇒ **门禁是「与现在的核逐位相同」**。
      **怎么摆**：这是**上传路径**的事（跟
      [`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.106 里 Qwen3.5 词表投影换
      transposed 布局那条同一类：布局跟着权重走）⇒ **要动 `GpuWeightLayout`**（现在只有
      `Native` / `Transposed` / `Flat` 三个）⇒ 加第四个（`Q3_KAligned` 之类）
      ⇒ **host 侧重排的代价**：Q3_K_M 的权重要整体重排一遍（字节涨 1.8%）。
      **验收**：探针 `vulkan_kquant_projection_kernels_on_the_decode_shapes` 上
      **Q3_K / Q2_K 的 row 核的速率**（现在 3–28 / 4–61 GB/s）⇒ 目标是**至少
      追平 Q4_K 的 row 核**（7–80 GB/s）；**且与现在的核逐位相同**。
      **风险**：**末位不变** ⇒ 没有「路由换专家」那条连锁；真正的风险是**上传变慢**
      与**重排写错**（逐位门禁能抓住后者）。
      **前置**：**先量一下上传重排要多久**（Q3_K_M 那个规模），别把它当成免费的。
      **关联**：上一条（量出来的「慢在哪」）、本文件里「记下设备路径的格式覆盖不均」
      那条、`shaders/glsl/q{2,3}_k_matmul.comp`。
- [x] **记下设备路径的格式覆盖不均。** Q3_K 的投影比 Q4_K 慢 5–9×（上表的 row 核），
      而设备门禁只按 arch（`ComputePolicy::has_complete_device_path` 是 arch 的清单，
      不看权重格式）⇒ 拿 Q3_K_M / Q2_K 权重的模型会走上设备路径，但每条投影都按最慢
      的核跑，**没有任何提示**。至少写进 `docs/develop/SUPPORTED_MODELS.md` 相关行
      的限制列（"Q3_K/Q2_K 的设备投影没有快核"），更好的做法是让门禁看格式。
      **（2026-12-29 已做）** ⇒ 三处都落了：

      ① **代码里有一张表**（`src/vulkan/ops.rs` 的
      `GpuWeightFormat::decode_projection_is_slow`）：判据是**「这个格式的 row 核
      按字节取权重」**——Q4_K/Q5_K/Q6_K 的 row 核按 32 位字取，Q2_K/Q3_K 的按字节取
      （Q3_K 的块是 110 字节，hmask 与 codes 都按字节读）⇒ **Q2_K 与 Q3_K 既没有
      pairs 核也没有 cooperative 核**，只有那一个慢核。这条判据由
      `the_slow_decode_formats_are_the_ones_whose_row_kernel_reads_bytes` 钉住
      （它读的是 shader 源码 ⇒ 表不会和核走偏）。

      ② **门禁看格式了**：设备路径绑定这两档权重时打一行
      （`[GPU] Vulkan weight format Q3_K has no fast decode kernel; ...`），
      每进程每种格式一次 ⇒ **不再静默**。**路径仍然完整，跑得动**（这跟
      `has_complete_device_path` 的「有没有完整设备路径」是两个问题：那两个格式
      的**稠密投影**是有核的，只是没有快核；**专家**矩阵另有格式白名单，见
      `check_expert_format`）⇒ 这次**没有动门禁的准入**，只加了提示。

      ③ **文档**：`docs/develop/VULKAN.md` 新增「设备路径的格式覆盖」一节
      （格式 → decode 用的核 → 权重怎么取 → 实测 GB/s 的逐项范围），
      `docs/develop/SUPPORTED_MODELS.md` 里**架构有完整设备路径且已验证格式含
      K-quant 的 11 行**加了限制列的提示（Nemotron 那行本来就有更强的一句
      ⇒ 没重复加）。

      ⇒ **这一条结案**。剩下的「让门禁按格式选核」是下一条（要两台机器的实测）。
- [x] **K-quant 的核该按设备选，不该按阈值选。** **（2026-12-30：前提变了 —— 稠密
      模型压根走不到 pairs 核，所以这条问的是「cooperative 核的阈值该不该按设备选」，
      而不是「pairs 的阈值」。）** 上表结论 ④：pairs 在每个形状都最快，包括生产选
      cooperative 的窄投影（快 1.4–1.6×）。
      **但探查结论不能直接变成默认值机制**，也别在启动时校准一次两个核来定路由
      （TODO-039：设备被别的任务占着时，单次计时会骗人，而启动正是最容易骗人的
      时刻；那样选出来的核每次运行可能不同，设备路径的规划也不再可复现）。仓库里
      正确的形状是 `kquant_tiled_enabled`（`src/vulkan/ops.rs`）那三件套：
      **静态默认值**（`default_kquant_tiled`：设备名 + 格式 + 形状写死，依据是实测表）
      + **env 开关可覆盖**（`RMI_GPU_KQUANT_TILED=0|1`）+ **一条钉住默认值的测试**。
      所以这一步是：① 先补第二台机器的实测（两台一致才动默认值；不一致就只把两张表
      记进本文，默认值不动）；② 若一致，按上面那个形状写成静态规则 + 开关 + 测试；
      ③ 若不一致，阈值就按设备列一张表，别用一条通用阈值。
      前提是先确认 pairs 核在窄投影上的正确性（它现在的调用方都是宽投影，要过
      `src/vulkan/kquant_parity.rs` 那套逐位对拍）。

      **（2026-12-30：两台机器量了，而且它们**不一致** ⇒ 按设备列了一张表。）**
      本机的独显是 RTX 3060 Ti，**它和 Windows 桌面共用**（合成器一直在跑），
      **时钟在 840 MHz 与 1845 MHz 之间来回跳**（上限 2100）⇒ **一个一个核顺序
      量是不行的**（第一个核占便宜，时钟在它量的时候是低的）⇒ **先把探针改成
      两个核交替计时**（`kquant_projection_kernels_on_the_decode_shapes`：
      **每一遍轮换顺序**，每个核取它 **3 遍里最好的一遍**）⇒ 这样一个时钟抖动
      打不到两个核（**一遍的先后不再有便宜可占**）。

      ⇒ **两台机器的分歧点**（cooperative 核 vs row 核，输出列数；比值 =
      **row / cooperative**，**大于 1 是 cooperative 更快**；**3060 Ti 那两列是
      探针所有记录遍的中位数** —— 一次跑里的那个「最好的一遍」不作为结论，
      它会把桌面合成器的抖动算成收益）：

      | 输出列数 | 3060 Ti（Q4_K） | 3060 Ti（Q5_K） | 125H 核显（Q4_K） |
      |---|---:|---:|---:|
      | 256 | 2.07 | 1.99 | 1.58 |
      | 512 | 1.91 | 1.89 | 1.30 |
      | 1024 | 1.50 | 1.47 | **0.77**（row 更快） |
      | 2048 | 1.17 | 1.13 | **0.69**（row 更快） |
      | 3072 | **0.93**（row 更快） | **0.98**（row 更快） | **0.75**（row 更快） |
      | 4096 | **0.86**（row 更快） | **0.84**（row 更快） | **0.80**（row 更快） |

      ⇒ **4096 列那一行散布大**（3060 Ti 的 Q4_K 是 0.76–1.27，中位数 0.86）——
      那个形状本身就慢，桌面合成器一醒就抖 ⇒ **结论取中位数**，不取最好看的那遍。

      ⇒ **同一个形状，两台机器给出相反的答案**（1024×1024：3060 Ti 上 cooperative
      快 1.50×，125H 上 row 快 1.30×）⇒ **分歧是 4 倍**（分界点在 2048 与 512），
      **不是噪声** ⇒ ⇒ **一条通用阈值serve不了两台** ⇒ **按设备列一张表**
      （就是上面 ③ 那条说的做法）。

      ⇒ **表长这样**（`src/vulkan/ops.rs` 的 `default_kquant_cooperative_columns`，
      **两把键：设备 + 格式**）：

      | 设备 | 格式 | cooperative 核用到多少输出列 |
      |---|---|---|
      | `NVIDIA GeForce RTX 3060 Ti` | Q4_K | 2048 |
      | `NVIDIA GeForce RTX 3060 Ti` | Q5_K | 2048 |
      | `Intel(R) Graphics (MTL)` | Q4_K | 512 |
      | **没量过的设备或格式** | | **原来的通用规则**（Q4_K ≤ 4096、Q5_K 任意宽度）⇒ **既不赚也不亏** |

      ⇒ **为什么表要按格式再分一把**：3060 Ti **两个格式都量了**（两条曲线在
      **同一处**交叉 ⇒ 同一行 2048），而 **125H 核显只量了 Q4_K** ⇒ 它的 Q5_K
      **没有条目** ⇒ 仍走通用规则（任意宽度都用 cooperative）⇒ **表里每一格都有
      实测撑着**，没量的格子不猜。（**125H 的 Q5_K 若跟它的 Q4_K 一样地在那里
      亏，现在还没改** —— 要在那台机器上补一次 Q5_K 的量。）

      三件套照 `kquant_tiled_enabled` 的形状：**静态默认值**（设备名写死的表）
      + **env 开关可覆盖**（`RMI_GPU_KQUANT_COOPERATIVE=0|1`，0 一律 row、1 一律
      cooperative）+ **一条钉住默认值的测试**
      （`the_cooperative_kernel_ceiling_is_per_device`）。

      ⇒ **路由规则本身也按设备走**（`kquant_decode_kernel` 多一个设备参数），
      **探针的「production picks」标签与那条路由共用同一个函数** ⇒ 标签不会和代码
      走偏；三条门（纯 CPU 的表 + 设备上跑真 dispatcher 的那条 + K-quant 核与 CPU
      逐位相同的那条）把它钉住。

      ⇒ **专家矩阵那条路径没动**（`all_expert_slots`）：它保留原来的通用规则 ——
      上面的表量的是**稠密 decode 路径**的形状，专家矩阵是另一种形状，**没有
      实测 ⇒ 不动它**。

      ⇒ **端到端也量了**（Qwen3-0.6B，K-quant 的两个 build，**RTX 3060 Ti**，
      Vulkan 设备路径，贪心解码 128 个 token，**三个档交替跑**、各 9 遍取
      **中位数**；`RMI_GPU_KQUANT_COOPERATIVE=0|1` 强行全走 row 或全走
      cooperative，`default` 是表本身）：

      | 权重 | default（表） | 全 row | 全 cooperative | default 比 row | default 比 coop |
      |---|---:|---:|---:|---:|---:|
      | Q4_K_M | **89.4 t/s** | 83.0 | 85.7 | **+7.7%** | **+4.3%** |
      | Q5_K_M | **86.2 t/s** | 78.8 | 84.0 | **+9.4%** | **+2.6%** |

      ⇒ **表比两个极端都快** ⇒ 表里那句话（窄投影走 cooperative、宽投影走
      row）**在整条 decode 上也成立**，不只是微基准 ⇒ **这张表不是只对探针
      成立**。
      ⇒ **三个档的输出逐字节相同**（Q4_K 212 字符、Q5_K 337 字符，同一个模型
      内三档一致）⇒ 那不是「换个核算得快一点」，是**同一个结果的两种走法**。
      ⇒ **怎么复现**（三个档交替跑，各 9 遍，取 `Generation: X t/s` 的中位数）：

      ```sh
      target/release-fast/rust-model-inference.exe \
        --model models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf \
        --prompt "Explain, in detail, how a refrigerator works:" \
        --max-tokens 128 --compute vulkan --temp 0
      # RMI_GPU_KQUANT_COOPERATIVE=0 ⇒ 全 row；=1 ⇒ 全 cooperative；不设 ⇒ 表本身
      # （2026-01-01：稠密 pairs 的表接上之后，两个开关有固定优先级 ——
      #  RMI_GPU_KQUANT_DENSE_PAIRS（0|1）最大；它没设而上面那个设了 ⇒
      #  稠密 pairs 的表让位，共享规则按那个开关走；两个都没设 ⇒ 表本身。
      #  ⇒ 旧的 row / cooperative 对照命令仍然量的是那两个核，不会被稠密 pairs
      #  截走。）
      ```
      ⇒ 形状上说得通：Qwen3-0.6B 的投影宽度是 1024/2048（q/k/v/o）与 3072
      （ffn 的 gate/up）⇒ 表把前四个给 cooperative、后两个给 row ⇒ 正好是
      两头都占。

      ⇒ **这一条结案**（两台不一致 ⇒ 按设备列表，而不是一条通用阈值；表再按
      格式分一把 ⇒ 每个默认值都有实测撑着）。
      **（上面 ① 说的「不一致就只把两张表记进本文，默认值不动」与 ③ 的「按设备
      列一张表」怎么取舍：取 ③。）** 理由是**每一条默认值背后都有那台设备自己
      的读数**（3060 Ti 的 2048、125H 的 512），而**没量过的设备与格式一行表
      都没有 ⇒ 仍走原来的通用规则** ⇒ ① 要防的那个「两条不一致的读数硬凑成
      一个默认值」没有发生 ⇒ **表里的数会改，通用规则不会改**。
      **还差的是第三台机器** —— 有了第三台，才知道「核显 vs 独显」是不是那条
      分界线，还是三个设备三个答案。
      **还差 125H 的 Q5_K**（那台机器只量了 Q4_K）⇒ 补上之前，那台机器的 Q5_K
      仍走通用规则。
- [x] **量收益，再决定要不要默认开。** **（2026-12-30 量了：收益是 0 ⇒ 维持
      默认关。**）** 口径与 Q8_0 那把刀一样（隔离 + 端到端，各架构交替跑取中位数，
      输出逐字节相同才算过）。用了 ModelScope 上 `unsloth/Qwen3-0.6B-GGUF` 的
      **Q4_K_M 与 Q5_K_M** 两个 build ⇒ 端到端**平手**（1.006× / 1.000×），
      输出逐字节相同 ⇒ **结论：默认关**（`RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=1`
      才开）——**理由从「还没量」变成「量了，是平手」**，比原来更硬。
- [ ] **Q8_0 的 row 核与 transposed 核也在暂存激活**（事实十一的表）⇒ 若 unstaged
      的收益确实来自「少一趟往返」，这两个核也该各有一个 unstaged 变体；但 row 核
      是 96 GB/s 那个（事实四）⇒ 它的瓶颈不在这条往返上，**别顺手改**。

**关联**：`shaders/glsl/q4_k_matmul{,_cooperative}.comp`、
`shaders/glsl/q5_k_matmul{,_cooperative}.comp`、`shaders/glsl/q6_k_matmul.comp`、
`shaders/glsl/q2_k_matmul.comp`、`shaders/glsl/q3_k_matmul.comp`、
`shaders/glsl/q8_matmul_cooperative_direct.comp`、`src/vulkan/ops.rs`、
TODO-149 的事实九与事实十一。

### TODO-155: 独显上的专家 offload 与 VRAM 装不下时的最后手段

**状态**：⚠️ 已知缺口，未排期。（2026-12-28 做 TODO-111（专家窗口的紧凑 slot）时
查证；2027-01-01 窗口改为显式 `RMI_MINICPM5_EXPERT_WINDOW=1`、默认关闭）

**现象**：专家暂存窗口今天**只为统一内存存在**。

* 它要解决的是「专家权重 + 主干 + KV 超出**同一个** heap」——那是 Apple 集成显卡
  的约束（M4 的 16 GB 里三者共用一个 heap）。
* 独显上，专家权重走 `DeviceWeights::upload` → `buffers.upload_parallel(bytes)`
  ⇒ 进的是 **VRAM 的 device-local buffer**，与 host RAM 是两个池子 ⇒ 统一内存的
  压力不存在。
* 窗口现在是显式 opt-in（默认关闭），独显上即使用户设置环境变量，也会因为
  arena 不是 host-mapped 而在绑定阶段被拒 ⇒ **独显缺的是传输路径，不是开关**。

**缺口**：独显的约束是 **VRAM**，不是统一内存。30B 级 MoE 的路由专家在 F16 下是
几十 GB，24 GB 的卡装不下 ⇒ 现在走的是预算检查那条错误：

```rust
if bytes > available { return Err(UnsupportedShape("MiniCPM5 resident graph needs N bytes, device budget is M bytes")) }
```

⇒ `--compute auto` 退回 host scheduler，`--compute vulkan` 直接报错。
**没有任何「专家太大就流式送选中的专家」这条路。**

**而窗口这个原语正是干这个的**：它每层只把**选中的**那几个专家的字节从 host 端
拷进一块小窗口 ⇒ 它本来就是**专家 offload** 机制，不只是「省统一内存」。
⇒ 这不是「独显不需要」，而是**独显需要它的另一个理由，而那条理由今天没有接线**。

**前置已经就绪**（TODO-111，2026-12-28）：窗口改成**紧凑 slot** 之后，footprint 从
「整层的专家存储」（30B 级那档：gate/up/down 三个矩阵 × 1.2 GB = **3.6 GB**）降到
`slots × 一个专家`（batch = 1、selected = 8 ⇒ **225 MB**）⇒ 既塞得进
`maxStorageBufferRange`，也塞得进任何卡的 VRAM 余量。

**要做什么**（三件，缺一不可）：

1. **传输路径**：独显的 arena 是 device-local，窗口不能像 UMA 那样从 host 直接写
   进去（`write_mapped_bytes` 要求「arena 已映射 + 没有 staging 镜像」）。
   但独显的 arena **已经有一份同样大的 host 镜像**
   （`allocate_operator_arena` 里的 `host` 就是 staging，`arena_copies = 2` 就是
   这个意思）⇒ 窗口可以写进镜像，再录一段 `vkCmdCopyBuffer` 把 slot 那几段搬进
   arena。代价是每层多一次中转拷贝——但那些字节**本来就得传到 VRAM**，所以本质是
   同一条路。
2. **判据**：现在显式环境变量只负责开关，不做自动判断。若以后要自动启用，独显需要
   一个**按 VRAM 算**的判据（专家权重总量 > VRAM 余量 ⇒ 开窗口），并一起定开了窗口
   之后主干权重还留不留在 VRAM。
3. **代价要写清楚**：这条路每层每 token 要从 mmap 的 GGUF 里读专家（冷页）再拷进
   窗口 ⇒ 比常驻 VRAM 慢一个数量级以上 ⇒ 它是**最后手段**，不是常规路。
   文档与 CLI 的提示都要说清楚「这是专家 offload 档」。

**为什么现在不做**：① 没有能验证它的机器——要一个「专家装不进 VRAM」的 MoE（本机
是 8 GB 的 RTX 3060 Ti，跑不了）；② 这是「策略 + 传输路径」的组合，不是布局问题，
布局那一半已经在 TODO-111 里做完了；③ 现在退回 host scheduler 的行为至少是**可用**
的，不是坏掉。

**门**：独显上开了窗口之后，答案要与 CPU **逐字相同**（同一段录音/同一段提示）；
记录峰值分配（VRAM）与墙钟，并写明它是「能跑但慢」的档。

**关联**：TODO-111（窗口的紧凑 slot，本条的前置）、
`src/vulkan/ops/expert_window.rs`（窗口本体）、
`src/models/minicpm5_moe/device.rs`（`cache_limit` / `windowed` / 预算检查）、
`src/vulkan/ops.rs`（`write_mapped_bytes` / staging 镜像）、
`src/vulkan.rs`（`allocate_operator_arena`）、
`tools/oracle/minicpm5_moe/validation.md`（M4 上窗口那条记录）。

### TODO-156: 统一内存的策略只认 Apple —— 核显与一致性内存的独显都够不着窗口

**状态**：⚠️ 自动策略未做；2027-01-01 起改为显式环境变量
`RMI_MINICPM5_EXPERT_WINDOW=1`（默认关闭），不再按 vendor id 自动判断，也不做内存
预算判断——由用户自己决定是否用窗口换内存。下面记录的是改成显式开关之前的自动策略
调查；如果将来要做“自动按内存压力启用”，这些结论仍然适用。

**当初的现象**：专家暂存窗口的**策略**只认 Apple：

```rust
// src/vulkan.rs
pub(crate) fn is_apple_integrated(&self) -> bool {
    properties.vendor_id == 0x106b
        && properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
}

// src/models/minicpm5_moe/device.rs
let cache_limit = if context.is_apple_integrated() { heap / 5 * 3 } else { u64::MAX };
```

⇒ 别的设备上 `cache_limit = u64::MAX` ⇒ `windowed` 恒为 false ⇒ **窗口只在 M4 上
存在**。现已被显式 `RMI_MINICPM5_EXPERT_WINDOW` 开关取代。

**两道闸门要分开看**：

| 闸门 | 在哪 | 决定什么 | 核显（Intel Xe） | 一致性内存的独显（DGX Spark） |
| --- | --- | --- | --- | --- |
| **A 策略**：`is_apple_integrated()` 按 vendor id 认 Apple | `src/vulkan.rs:828` | 窗口**会不会被创建** | 不过 | 不过 |
| **B 机制**：arena 是不是 host 可映射（`is_discrete()` 决定） | `src/vulkan.rs:2341` | 窗口的写路径通不通 | **过** | **过**（2027-01-01 共享内存机器实测：报 `INTEGRATED_GPU`、arena host-mapped） |

**核显**（Intel Ultra 5 125H / Xe）：物理上共享 DRAM，Vulkan 报 INTEGRATED_GPU ⇒
`allocate_operator_arena` 走 `!is_discrete()` 那一支 ⇒ **arena 是 host 映射的、没有
staging** ⇒ 机制那一关本来就通，**只差策略那一行**。但：

* 带宽与 M4 差一个量级，而窗口每层多一次 fence + 一次 id readback + 一次 host 拷贝
  ⇒ 适合当「**能跑通**」的验证机器，不适合当性能机器；
* Windows 上 `device_heap_bytes()` 报的是**共享系统内存**（不是 GPU 配额）⇒ 60% 这个
  阈值要重新定（32 GB 的机器上 60% ≈ 19 GB，而 OS 自己就吃掉一大块）。

**一致性内存的独显**（DGX Spark：aarch64 20 核、121 GiB 统一内存、驱动
580.173.02——**仓库里已有这台机器的实测记录**，Qwen4 的设备链与 Qwen-Drive 的复核都在
那台上）：动机比 M4 更强——几十 GB 的专家权重 vs 121 GiB 共享，OS 也要占——但机制上
大概率过不去：

* 2027-01-01 在共享内存机器上实测：Vulkan 报的是 **INTEGRATED_GPU**（不是 DISCRETE_GPU），
  `is_discrete()` 为 false ⇒ arena 是 host-mapped 的单份分配，窗口的写路径**本来就通**
  （强制 `cache_limit = 0` 跑 MiniCPM5-15B 真实模型通过）；所以 Spark 上缺的只是
  TODO-156 的策略闸门，不需要 TODO-155 的 staging 传输路径；
* NVIDIA/Linux 上 `VK_EXT_external_memory_host` 通常**不可用** ⇒ 权重不能像 Apple
  那样 import GGUF 的页（oracle 里那张 "Mapped weights" 一行是 Apple 独有的）⇒
  「省内存」这条路要多一层。

**关键的差别**：M4 的「统一内存」与 Spark 的「一致性内存」**不是一回事**——

* M4：CPU 与 GPU 共用一块 DRAM，Vulkan 上**一个 heap、处处 HOST_VISIBLE** ⇒ host
  写进去 device 直接看得见；
* Spark：一致性内存是 NVLink-C2C 那一套，Vulkan 上看到的是「**独显类设备 + 共享物理
  内存**」⇒ 能不能 host 映射**取决于驱动**。

⇒ Spark 上要实测三件事：**device type**、**heap 表**、**arena 那次分配是不是
HOST_VISIBLE**。

**要做什么**（按顺序）：

1. **先量**（两台各一次）：device type、heap 表、arena 那次分配的 flags、
   `VK_EXT_external_memory_host` 有没有。`memory_type_report()`（`src/vulkan.rs:799`）
   已经会打印「每个 memory type 的 heap 与 flags」，但**没有 CLI 出口**（只有那个打印
   subgroup 的 ignored 测试）⇒ **先加一个诊断开关**（`--vulkan-device-info` 之类），
   否则每次都要改代码。
2. **把策略闸门从「Apple 专属」改成「按内存模型判」**：判据应当是「这块设备上 host
   与 device 是不是同一块内存」，而不是 vendor id。
3. **阈值按平台重定**：`cache_limit = heap / 5 * 3` 是按「统一内存里要塞下专家 +
   主干 + KV」定的；Windows 核显上那个 heap 是**共享系统内存**⇒ 60% 不成立。
4. **Spark 还要 TODO-155 的传输路径**（本条是它的策略那一半）。

**门**：两个平台各跑一次专家窗口的对拍（设备 vs CPU **逐字**），并记峰值分配与墙钟；
核显上尤其要记「窗口的代价占比」（每层的 fence + readback + host 拷贝）。

**关联**：TODO-111（窗口的紧凑 slot）、TODO-155（独显的专家 offload 与传输路径）、
`src/vulkan.rs`（`is_apple_integrated` / `is_discrete` / `device_heap_bytes` /
`memory_type_report`）、`src/models/minicpm5_moe/device.rs`（`cache_limit` /
`windowed`）。

### TODO-157: 混合模型每层的 dispatch 数 —— 下一根杠杆是**屏障的条数**

**状态**：⚠️ 未做。命令缓冲的分段长度已按设备放开（见下），**每层那 22 个 dispatch
后面跟着的 22 条屏障**还没有动。

**现象**（NVIDIA 共享内存机器，aarch64 集成 GPU、统一内存、驱动 580.173.02；MiniCPM-o 5.5
Q4_K_M；`RMI_QWEN35_LAYER_TRACE=1`）：

* 40 层里 10 层是全注意力、30 层是 SSM（`full_attention_interval=4`）；
* **每层 22 个 dispatch**，每层 2 051–3 123 µs（中位 2 465 µs）⇒ **平均约 118 µs 一个
  dispatch**；
* 这个 session 的 activation arena 是 **163 665 840 B（156.1 MiB）**；
* 提交追踪（`RUST_GPU_SUBMIT_TRACE=1`）里 **99 % 的墙钟是设备在执行**（2 805 ms 中
  2 783 ms 在 `wait_for_fences`），`wait_idle` 是 0 ⇒ 不是提交开销，也不是主机在等，
  **是 GPU 自己跑得慢**。

**根因是屏障，不是算子，也不是 arena**。operator arena 在**每个 dispatch 后面**发一条
**设备级**的 `vk::MemoryBarrier`，所以两个 dispatch 永远不重叠。探针量的是同一条投影
（2 048×2 048 的 Q4_K）：

| | 有屏障 | 无屏障 | 倍数 |
| --- | ---: | ---: | ---: |
| Q4_K | 35.4–38.4 µs | 23.4–24.9 µs | **约 1.5×** |
| Q6_K | 44.4–70.9 µs | 25.0–51.1 µs | 1.4–1.8× |

⇒ **一条屏障约 12–20 µs**；一个 token 约 880 个 dispatch ⇒ **约 13 ms / 86.6 ms**。
仓库里已经有「把两条屏障合并」的机制（`record_linear_dispatch_deferred`、
`dense_defer_group_barrier()`），但只用在稠密投影的成对场景，**没有用到混合模型这条
链上**。

**已经排除的两条**（都量过，别再走一遍）：

* **arena 尺寸无关**。先前一次**顺序**测量给出「16 MiB 上 63.3 µs、256 MiB 上
  104.0 µs」，读起来像「屏障是全局的，buffer 越大越贵」。**复现不了**：把每个 arena
  只建一次、**轮转**测量之后，16 MiB 上最快 35.57 µs、1 024 MiB 上最快 35.70 µs ——
  **同一个数**，而 buffer 大了六十四倍。机制上也说得通：`vk::MemoryBarrier` **没有
  buffer 范围**，不可能因为被它守着的 buffer 更大就更贵。顺序测量看到的是**时钟**：
  这台机器上**最小值稳、中位数在 70–120 µs 之间跑**，于是「后测的那个尺寸」看起来
  像「比先测的那个贵」。
* **算子不缺**。Q6_K 的 all-slots 路径在 rows=1 **可用**，而且更快（228–274 µs 对
  per-slot 的 309–316 µs）。原来的覆盖矩阵在 rows=1 跳过了这个组合，所以**解码真正用的
  那个核从来没被量过**（探针已放开）。

**其它核的账**（探针在 `src/vulkan/ops/bandwidth.rs`，decode 形状）：

| 探针 | rows=1 | rows=8 |
| --- | ---: | ---: |
| recurrent SSM 更新（32 value heads、128 宽 head） | 218–269 µs | 615–767 µs |
| 专家 Q4_K all-slots（2 048→512） | 158–211 µs | 927 µs |
| 专家 Q6_K all-slots（512→2 048） | 228–274 µs | 1 094 µs |

⇒ 一个 SSM 层的 2.5 ms 里，SSM 本身约 0.22 ms、三个专家投影约 0.7 ms，**剩下 1.5 ms
是那 18 个小 dispatch（norm / 量化 / silu / reduce / attention）和它们的屏障**。

**已经落地的那一半**：16-dispatch 的分段上限会把一个 token 切成 41 次提交，每次提交
之间的 fence 等待都会排空流水线。改成按设备表（Apple M\* 与 NVIDIA 用 512，其余 16）
之后，同一段 88-token 生成从 0.1052 s/token（9.5 tok/s）到 **0.0822–0.0866 s/token
（11.5–12.2 tok/s）**，**输出逐位相同**，提交次数从 999 降到 159（48 token）。
**这一条是本轮的净收益，剩下的都还没动。**

**要做什么**（按代价从低到高）：

1. **把屏障的条数降下来**：把「每个 dispatch 一条设备级屏障」换成「**一组** dispatch
   一条」，或者换成 **range 屏障**（`compute_barrier_range` 已经有，`BY_REGION`，
   只覆盖被写的字节区间）。**先量**：哪几对 dispatch 真的互相依赖？仓库里
   `dense_defer_group_barrier()` 已经能推迟同组内的屏障，但只在稠密投影上生效。
2. **把每层的 dispatch 数降下来**：22 个里有 norm、量化、silu、reduce、recurrent
   投影这几类可以合并（融合 kernel）。少一个 dispatch 就是少一条屏障。
3. **让 Q6_K 的 down 投影走 all-slots**：它已经是 decode 里更快的那条路，先确认融合
   / 合并的收益没有被别处抵消。

**门**（三条同时满足）：

* **对齐路径逐位不动**：CPU 路径的输出逐位不变；
* **不劣化**：设备路径与 CPU 的 `normalized_rmse` ≤ 0.03；
* **加速**：同一段生成（88 token、context 1024、8 线程、页缓存已热）的每 token 墙钟
  下降，且**输出逐位相同**（这一步是本轮 dispatch 上限改动用过的判据，继续沿用）。

**量的时候注意**：这台机器的**最小值才是稳的**（中位数在 70–120 µs 之间跑）。任何
「A 比 B 快」的结论，都要**轮转测量 + 报最小值**，否则量到的是时钟。而且这几个探针
**必须一次只跑一个**（`--test-threads=1`）：它们都是 `#[ignore]` 的，但过滤出来的
测试仍然并行跑，四个一起跑时它们互相干扰（SSM 更新量成 554 µs，实际是 244 µs）。

**关联**：`src/vulkan/qwen35.rs`（分段上限、逐层诊断）、`src/vulkan/ops.rs`
（`compute_barrier` / `compute_barrier_range` / `record_linear_dispatch_deferred` /
`dense_defer_group_barrier`）、`src/vulkan/ops/bandwidth.rs`（四个新探针）、
TODO-151（tensor core 的账）、
[5.5 验证记录](../../tools/oracle/minicpmo/validation.md#re-run-on-an-nvidia-shared-memory-machine-2027-01-02)。

## 归档：已完成适配的模型

已完成适配的模型，其**契约**（张量名、形状、参考 pin、复现命令）都在各自的
oracle README 或 usage 文档里，这里不再重复；只列**还没做完的部分**。

### ERNIE-Image / Turbo (8B, single-stream DiT) — CPU 实验支持（2026-10-05）

契约与复现命令见
[`tools/oracle/ernie_image/README.md`](../../tools/oracle/ernie_image/README.md)。

**待完成**：

- Turbo 独立权重；
- SIMD/FMA 数值对齐，及 512/1024 的生成质量验证（CPU 路径；尚无 ERNIE
  Vulkan/GPU 支持验证，不能继承 Z-Image 的加速结论）。

### AuK-Base (1.5B, Flux2Edit 音频 DiT) — 🚧 进行中（2026-10）

契约见 [`docs/usage/auk.md`](../usage/auk.md)，数值对齐与复现见
[`tools/oracle/auk/README.md`](../../tools/oracle/auk/README.md)。

**待优化**（follow-up，no rush）已挪到上面的 Low Priority 清单里。

### ACE-Music-V1-Flash (循环 LM + flow-matching DiT + 频谱解码器) — 阶段 0–9 已落地（2026-12-23）

契约、门与复现命令见
[`tools/oracle/ace_music/README.md`](../../tools/oracle/ace_music/README.md)
与
[`validation.md`](../../tools/oracle/ace_music/validation.md)；工程说明见
[`docs/develop/ACE_MUSIC.md`](ACE_MUSIC.md)。

**总账在 [#432](https://github.com/Liyulingyue/rust-model-inference/issues/432)** ——
所有 ACE 相关的进展都沉淀在那个 issue 里：正文是当前状态，每落一步发一条
评论（阶段、提交、门、数字）。要往这个模型上加东西，先去那里记一笔。

**待完成**（按性价比排序；做完了的阶段与踩过的坑见 #432 与 git history）：

- **语言模型的设备路径** —— 循环**逐层驱动**主干（每个逻辑 visit 一次前向），
  所以常驻的设备执行器接不了手；`--compute vulkan` 明确拒绝
  （`This hybrid model does not support full-model Vulkan`），`--compute auto`
  找到设备但整段留在 CPU。**这是整条歌曲路线剩下的最大一块**：它同时决定
  投机的便宜（见下）、DiT 的去噪速度与整首歌的时间。参考同仓库别的混合架构
  （`src/models/diffusion/auk/vae_gpu.rs` 那种设备驻留的运行时），
  但循环的 32 个 visit 每个都有自己的 KV 槽与递归状态 ⇒ 不是一个现成的形状。
  （2026-01-02 量过了：循环本身不是障碍——SenseNova-Loop 的 `StreamRouting.plan`
  已经是按 visit 的 KV 槽；ACE 多的只是每 token 2 个注入点，往返只占 0.5%，
  设备上一个 token ≈ 34 ms、CPU 的 1/3。）
  **深挖在 [TODO-143](#todo-143-ace-music-的循环语言模型上不了设备--整条歌曲路线剩下最大的一块)**；
- **投机解码默认关着** —— 契约、抓取、验证/回滚与**精确拒绝采样**都接上了
  （贪心接受下音乐阶段的 token 与普通跑**逐个相同**；拒绝采样的单测证明它
  抽出来的确实是目标的分布），但实测在 CPU 上**慢 1.7 倍**（同样 50 个 token，
  投机的 70.1 秒、普通的 40.8 秒）——投机轮要把目标在整个草稿块上跑一遍
  （8 个草稿 = 9 行），而 CPU 从更宽的批里拿不到便宜（矩阵乘按行线性计价）。
  **投机的便宜在设备的批处理上**，所以这一条是上面那条的下游：语言模型上了
  设备，投机才值得打开。CLI 的 `--song-drafter` 与 HTTP 的 `"drafter": true`
  可以现在打开；
- **Q4_K_M 的质量验证** —— 故意没跑；配方写在
  [ACE_MUSIC.md](ACE_MUSIC.md#the-q4_k_m-quality-validation)，三步按顺序：
  ① 转换器要能出**混合**的 Q4_K_M（现在 `--quant q4_k` 写的是**纯** Q4_K，
  混合类型要共享量化器 `tools/converter/utils/quantize_gguf.py` 为这个模型
  做逐行的 Q4_K/Q6_K/Q8_0 选择）；② 引擎自己的门要在那个包上跑一遍
  （LM 阶段的 43 个 prompt token 与 16 个贪心 token、流水线的 latent 与波形、
  流式配方的 latent）；③ 与上游**同一批提示和 seed** 的质量比较
  （WildSongBench 192 条 × 2 首，取 PER 较低的那首；ASB 上游那 200 条，各一首），
  用公开的评分器打分。比较的是**均值**，不是逐首的门——上游说同一个 seed 在
  不同运行时给出不同的歌，SongBench 均值在提示重采样下的标准差约 0.03，
  那个量级的差是**平级**，不是退化。**注意**：上游的**质量验证**是那两个外部
  基准；上游自己的配方是 16/15/50 步（`midpoint` 16 步 ⇒ 32 次前向、
  `ab3` 15 个区间、`euler50` 50 步），**没有**「64 步」那一说；
- **转置卷积的设备路径** —— 解码器的两个卷积已经走**平面式**的核
  （`conv2d_plane` 与转置卷积的相位分解 `conv_transpose2d_phases`），两者都是
  共享核的**逐位相同**算术（单测断言位相同）但快 42–114 倍，八帧解码从
  **181 秒到 5.7 秒**（31 倍），波形与上游的差还是 **2.75e-6**。**剩下的**
  是转置卷积自己的设备核：它没有，而新写一个着色器需要 CI 那套可复现的
  工具链（glslang **15.1.0** 逐字节重建全部 SPIR-V）——这台机器上还没有。
  **优先级已经变了**：CPU 这一侧不再是歌曲的瓶颈，所以设备核是「锦上添花」
  而不是「不做就慢」；
- **上游 `py3langid` 那条规则（去掉 `nb` 的版本）** —— 上游的第三条规则在
  钉住的版本里**跑不起来**（`py3langid==0.4.0` 的模型没有 `nb` 类别，
  `set_languages` 拒绝它 ⇒ 上游在分类之前就抛 `ValueError`），所以引擎同样
  拒绝并把原因说清楚，门是逐条对拍上游自己的规则（参考脚本带真的
  `py3langid`）：8/8，含上游抛错的三条。**想跑上游「本来想要」的那条规则**
  是可以的，而且**不依赖 Python**：特征是字节 n-gram（长度 2–6），它那 39 MB
  的 DFA **不用带**——行为等价于「每个位置取最长的、在特征词表里的后缀」
  （在上游自己的 160 条歌词上逐个特征的计数完全相同，在 3000 条随机字节串上
  也完全相同）；特征词表 101 381 条（约 400 KB），朴素贝叶斯的表 100 053 × 49
  个 float16（约 10 MB）。也就是说那条规则**可以**跑，只是那 10 MB 的表得进
  GGUF 包，而那已经**比上游多走一步**（上游是崩，我们是出语言）⇒ 先记着，
  不擅自做。

### Standard gemma3 trunk —— 剩 4B/12B/27B standard gemma3 的前置

270M-it 的 embedding 提取路径已完成（`src/models/gemma3/` 同时服务 BitNet 270M 与
standard gemma3-270m-it，两条 forward 共享 `text_encode`、`cfg.is_bitnet` 在 7 个投影
处分发）；契约、e2e 与已知的模型限制见
[`docs/usage/gemma.md`](../../docs/usage/gemma.md) 与
`tests/gemma3_270m_it_e2e_embed.rs` / `tests/gemma3_270m_it_q4_k_m.rs`。

**未做**（4B/12B/27B standard gemma3 的前置）：

1. KV cache + decode loop（生成模式；当前只有 embedding extraction = last-token）。
2. IT chat template（`tokenizer.chat_template` 已在 contract test 里锁定含
   `<start_of_turn>{role}\n…<end_of_turn>\n`，但 `run_shared_inference` 仍返回 error）。
3. **Bit-exact 对照 oracle**：本机没有 cmake/PyTorch/bitnet.cpp build；任何
   "对得上 llama.cpp b96806d --temp 0 --top-k 1 golden log" 的工作需 cmake 工具链，
   目前不可达。Forward 通过有限 golden test 验证（shape / finite / range /
   determinism / discrimination）—— 跟 BitNet-270M 的 e2e 套件同级别。

---

## SIMD extension inventory

This project targets the following SIMD instruction sets:

| Architecture | Extensions used | Detection | Files |
|---|---|---|---|
| **x86_64** (Intel Core Ultra 5 125H, AMD Zen 4, etc.) | SSE2 / SSE4.2 / AVX / **AVX2** / **FMA** / **F16C** / **BMI2** | `is_x86_feature_detected!` | `src/ops/simd_avx2.rs`, `src/ops/kernel/*/avx2*.rs` |
| x86_64 (带 AVX-512 的 Intel/AMD 处理器) | + **AVX-512F** / **AVX-512BW** / **AVX-512VNNI** | runtime gate | `src/ops/kernel/simd_avx512.rs`（F32/BF16/F16 zmm matmul 已接线，见 COMPLETED_NOTES §4.41）与 `src/ops/kernel/q8_0/avx512vnni.rs`（Q8_0 zmm VNNI 已接线，见 §4.82） |
| x86_64 (Intel Alder Lake+, Zen 5) | + **AVX-VNNI** (`vpdpbusd`/`vpdpwssd`) | CPUID `avx_vnni` | `src/ops/kernel/q8_0/avxvnni.rs`（仅参考实现：Meteor Lake 慢 2.2-2.4×、x86-64 AVX-512 主机快 1.1-1.24×，dispatch 未接线——见 TODO-AVX-VNNI） |
| x86_64 (Arrow Lake, Lunar Lake, Granite Rapids, Zen 5) | + **AVX-VNNI-INT8** (`vpdpbssd`) | CPUID `avxvnniint8` | (not yet wired — see TODO-AVX-VNNI below) |
| **aarch64** | NEON / NEON-F16 / NEON-F32 | `is_aarch64_feature_detected!` | `src/ops/kernel/*/neon*.rs` |
| aarch64 (Apple M1+) | + NEON-DOT / SME | runtime | (not yet wired) |

### AVX-VNNI / AVX-512 background

**AVX-VNNI**（CPUID `avx_vnni`，Intel Tiger Lake 2020 / AMD Zen 5 起支持；dev box
Core Ultra 5 125H, Meteor Lake 有此位）提供 **`vpdpbusd`（unsigned×signed int8 dot，
`_mm256_dpbusd_epi32`）** 与 `vpdpwssd`（i16×i16）。每条指令把 32 个 int8 乘积按
8 个 int32 lane 水平累加。**注意**：`_mm256_dpbssd_epi32`（signed×signed）、
`_mm256_dpbuud_epi32` 等属于 **AVX-VNNI-INT8**（CPUID `avxvnniint8`，Granite Rapids /
Zen 5），是另一个更少见的 CPUID 位——在只有 AVX-VNNI 的机器上执行直接 SIGILL。

**AVX-512 VNNI** (`vpdpbusd` with 64-lane / 16-int32 ops on zmm registers) is the server-class
extension of the same idea: 2× the throughput per instruction (server-class and newest
x86 CPUs support it). The current x86-64 dev host has `avx512_vnni`, so the Q8_0 zmm
kernel was implemented, verified
bit-exact against AVX2, and wired on 2026-12-29 (COMPLETED_NOTES §4.82); its measured
advantage over AVX2 is only 0.98-1.13× on that host.

### TODO-AVX-VNNI: int8 dot 加速

> 状态：**开放项（范围缩小）**。原条目前提已修正——`_mm256_dpbssd_epi32` 属
> AVX-VNNI-INT8（非 AVX-VNNI）；plain AVX-VNNI 的 `vpdpbusd` 在 Meteor Lake 上已否证，
> 但 AVX-512 VNNI 的 zmm `vpdpbusd` 已在 x86-64 AVX-512 主机上实现并接线（COMPLETED_NOTES
> §4.82，与 AVX2 逐位一致，微基准 0.98-1.13×）。剩下的目标是 `avxvnniint8` 的
> `vpdpbssd`（见下方"待做"）。

**原始目标**：在 `q8_0/avx2.rs` 的 int8 dot（`_mm256_maddubs_epi16` → `_mm256_madd_epi16`）
基础上用 AVX-VNNI 缩成 1 条指令，预期 1.3-1.5×。

**调查结论（2026-11-21，Core Ultra 5 125H / Meteor Lake 实测）**：

1. **原条目指令名写错了**。`_mm256_dpbssd_epi32`（signed×signed int8 dot）属于
   **AVX-VNNI-INT8**（CPUID `avxvnniint8`，Granite Rapids / Zen 5），不是 AVX-VNNI；
   在 dev box 上按原计划实现直接 `SIGILL`（gdb 定位到 `vpdpbssd %ymm`）。
   AVX-VNNI（CPUID `avx_vnni`）只有 `vpdpbusd`（unsigned×signed）/ `vpdpwssd`（i16×i16）。
2. **AVX-VNNI 无法去掉 sign fixup**。Q8_0 权重和 activation 都是有符号 int8，`vpdpbusd`
   要求第一操作数无符号，`_mm256_sign_epi8` ×2 必须保留；能省的只有
   `maddubs → madd` 两条里的 1 条，还要多 1 条 `vpxor` 清零三操作数累加器。
3. **实测更慢**。release 单线程、Qwen3-0.6B `blk.0.attn_q`（1024×2048）交替测量 5 轮：
   AVX2 kernel 5.4-5.8 ms / 100 次 vs AVX-VNNI kernel 12.5-13.2 ms / 100 次
   （**0.42-0.47×**）。Meteor Lake 上 `vpdpbusd ymm` 的 uop 成本高于流水良好的
   `vpmaddubsw` + `vpmaddwd` 组合。

**落地产物**：`src/ops/kernel/q8_0/avxvnni.rs`（`vpdpbusd` 版 kernel + 3 个测试：uniform、
±127 极端值、Qwen3-0.6B 真实权重）。kernel 与 AVX2 路径**逐位一致**（两者每 block 的
int32 点积都精确、无 lane 可饱和），测试守住了这个断言。**dispatch 保持 AVX2 默认**；
该文件仅作测量记录，任何机型启用前必须重测 A/B。

**顺手修的契约边界**：`_mm256_sign_epi8(-128, …)` 在 int8 里无法取负（|-128| 仍是 -128），
权重或 activation 含 -128 时 sign fixup 会算错。仓库 Q8_0 量化器
（`quantize_q8_0_into_scalar_range`）clamp 到 ±127，真实权重文件同样是 ±127，生产不会
触发；`avx2.rs` / `avxvnni.rs` real-model 测试的输入生成已改到契约内（原来 `(i as i8)`
会造出 -128，且此前因模型路径 `../models/...` 在本机从未真正跑过）。

**2026-12-29 更新（本机 x86-64 AVX-512 主机）**：AVX-512 VNNI（zmm
`_mm512_dpbusd_epi32`）已实现并接入 Q8_0 dispatch（`src/ops/kernel/q8_0/avx512vnni.rs`，
见 COMPLETED_NOTES §4.82）。与 AVX2 逐位一致；release-fast 单线程 50 次均值的
`zmm/avx2` 为 0.98-1.13×（五个 Qwen3 形状），收益很小。同机复测 ymm 版
`avxvnni.rs` 反而比 AVX2 快 1.08-1.24×，与 Meteor Lake 的 0.42-0.47× 相反 ⇒ 更加说明
plain AVX-VNNI 的 A/B 结果依机型而变，不能为了一台机器全局接线；仍需在
`avxvnniint8` 目标机上实测后再决定 `vpdpbssd` 路径。

**待做（开放项，非否决）**：`avxvnniint8` 路径（`_mm256_dpbssd_epi32`，signed×signed
直接点积）——去掉 2 条 sign fixup、horizontal add 缩 1 条、无 -128 边角，结构上就是
原条目想要的收益。按机型分两档：

| 机型 | CPUID | 应做的 kernel |
|---|---|---|
| **Arrow Lake / Lunar Lake**（消费端，无 AVX-512） | `avxvnniint8` | ymm `_mm256_dpbssd_epi32` —— 那里**唯一可用的单指令 int8 dot**，原条目的预期收益在这档成立 |
| Granite Rapids / Zen 5 | `avxvnniint8` + AVX-512 | zmm `_mm512_dpbssd_epi32`（2× lane 宽），优于 ymm 版；即上方 SIMD 表中 Q8_0 zmm VNNI 内核的 avxvnniint8 延伸（去掉 sign fixup） |

前置条件：本机（Meteor Lake）无法验证 `avxvnniint8`，需要一台目标机型实跑 parity
测试（复用 `avxvnni.rs` 的 3 测试模板：uniform / ±127 极端值 / 真实权重）通过后才能接
dispatch——`vpdpbssd` 在有该 CPUID 的机器上语义更简单（无 sign fixup），但**没实测过的
kernel 不接线**的纪律不变。

### LLama trunk matmul 真实瓶颈（per-token）

解码时 n_out=1，所有 matmul kernel 的内并行（按 n_out 切 rows）失效——线程利用率 12.5%（1/8）。
**这是 autoregressive decode 慢的真凶**，不是 SIMD 缺位。

修复路径见 TODO-010（batched prefill）+ 自动接受单 token decode 慢的现实（llama.cpp 同样慢）。
