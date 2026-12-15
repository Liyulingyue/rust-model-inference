# Z-Image 当前状态与加速路线（2026-10-06 实测）

> **这是 2026-10-06 的性能快照**，结论以当时的代码与权重为准。
> 设备路径后来的结论（F16 档的 NaN 与修复、F32 档的加载与设备行为、
> 设备路径不可复现）见 [TODO-076](TODO.md) 与 [TODO-077](TODO.md)，
> 逐条状态见 [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md)。

本文件是当前 HEAD（`Yue_Xing`，基于合入 #148/#151/#152）的权威性能快照与后续加速路线。
**所有数字都是这台机器（aarch64 Vulkan 主机，20 核）同会话实测**，配置：8 步 / 512×512 /
seed 42 / 20 线程 / Q8_0 GGUF。绝对值会随机器状态漂移，**只有同会话 A/B 差值可信**
（见文末"方法论"）。

相关文档：
- `docs/usage/z-image.md` —— 用户向的用法、性能表、画质对比
- `docs/usage/yue2.md`（§5 Vulkan 历史调查）/ `docs/usage/yue2-vae-profiling.md` —— YuE2 侧的同类记录
- `docs/develop/ZIMAGE_OPTIMIZATION.md` —— **已过时**（64×64 baseline、SIMD/CPU 视角）

---

## 1. 速度快照：三条路径

| 路径 | denoise | VAE | 总计 | 每次 forward |
|---|---|---|---|---|
| **本仓库 GPU**（`--gpu`） | 110.3 s | 18.2 s | **130.3 s** | **13.9 s** |
| **本仓库 CPU** | 479.0 s | 19.2 s | **499.8 s** | **59.9 s** |
| **PyTorch 2.11 + CUDA**（同一权重） | 15.06 s 总计 | — | **15.06 s** | **1.88 s** |

- GPU 比 CPU 快 **3.8×**
- GPU 比 PyTorch **慢 8.7×**（这是要缩小的主差距）
- CPU 比 PyTorch 慢 33×

> PyTorch 用 9 步/8 forwards；本仓库 8 步跑 8 次 forward（sigma→0.003 的收尾也算
> 一次）。口径略有差异，但量级结论不变。1024×1024 时 PyTorch 为 6.68 s/forward。

**本轮（2026-10-06）速度提升为 0。** 详见第 4 节。

---

## 2. 每步 13.9 s 的完整归因

`[gpu-block-profile]`（代码内已有分段计时，`GPU_PHASE_LABELS`），8 步合计 107.2 s：

| 阶段 | 8 步 | 占比 | 在哪跑 |
|---|---|---|---|
| ffn: main stack | 50.7 s | 47.3% | GPU（Q8_0 tiled dp4a） |
| out proj | 21.8 s | 20.4% | GPU |
| ffn: refiner | 11.5 s | 10.7% | GPU（F16 tiled） |
| **attention** | **10.9 s** | **10.1%** | **host** |
| norm+adaln+qkv | 10.6 s | 9.9% | GPU |
| **rope** | **1.7 s** | **1.6%** | **host** |
| &nbsp;&nbsp;├ w1 readback | 3.1 s | 2.9% | host |
| &nbsp;&nbsp;└ **host silu** | **12.3 s** | **11.5%** | host |
| modulation | 0.02 s | 0.0% | host |

**26% 的时间在 host 上。** 标签里的 `(host)` 不是笔误：attention 与 FFN 里的 silu
都在 CPU 逐元素跑。旧的单步分解表只列了 9.03 s，遗漏的 4.87 s 主要就是这些 host 段。

### 同步次数是硬约束

`RUST_GPU_SUBMIT_TRACE=1`（3 步）：3308 次提交 = **每步 1103 次 `submit_and_wait`**，
而每步只有 320 次 dispatch —— 平均 3.4 次同步才凑一次有意义的 GPU 工作。
`queue_submit` 本身 0.009 ms，费用全在 `wait_for_fences`（设备真的在等）。

根源：`run_block_gpu` 每 block 有 **5 次 readback**（QKV、out proj、w1/w3/w2），
34 block × 5 ≈ 170 次/步，加上其他同步凑到 1103。

---

## 3. 本轮合入的两个 PR 的效果（同会话交错 A/B）

| | 合 PR 前 | 当前 | 变化 |
|---|---|---|---|
| GPU denoise | 110.6 / 109.1 s | 111.6 / 109.2 s | 无变化 |
| GPU VAE | 75.8 / 73.1 s | 18.7 / 19.1 s | **3.8–4.0×** |
| GPU 总计 | 188.4 / 184.2 s | 132.1 / 130.2 s | 1.42× |
| CPU VAE | 82.5 s | 19.7 s | 4.2× |

- **#151（VAE 空间注意力并行化）**：VAE 4× 提速，两组配对复现，输出 md5 与合入前逐位
  相同（纯并行、零精度代价）。
- **#152（Vulkan 中间值常驻显存，+773 行）**：**denoise 无可测收益**。denoise
  13.9 s/forward 接近此前测到的 Q8 投影流式上限（4088–5320 GOP/s），可能已贴顶。

---

## 4. 本轮（2026-10-06）做了什么 / 没做成

### 交付的 4 个 commit

| commit | 内容 | 速度影响 |
|---|---|---|
| `b2c9b70` | 每步归因：26% 在 host、每步 1103 次同步 | 0（诊断） |
| `724439b` | FFN 合批尝试记录 + 卡点 | 0（失败回退） |
| `9d99ff4` | barrier 修复：quantize↔matmul | 0（正确性） |
| `69db637` | GPU dispatch trace 工具 | 0（工具） |

### 找到一个真 bug（`9d99ff4`）

`record_weight_matmul_tiled_rows` 记录两个 dispatch —— QUANTIZE 把激活写进 arena，
Q8_MATMUL_GROUPED_TILED 再读它 —— **两者之间没有 barrier**。这个依赖是真实的。

它从未暴露，因为每个调用方都在这对之后紧跟一个 `submit_and_wait`，而提交边界是全
刷新。这让缺失的 barrier 对单次投影不可见，但**对任何把多个投影录进同一个 command
buffer 的代码是致命的**（Z-Image 的 FFN 就是三个）。缺它时该层产生全 -inf。

这是独立于 batching 的正确性修复：任何将来合批的代码否则会静默读到过期激活。
修复后 8 步渲染不变（110.3 s），输出与修复前逐位一致（mean|Δ| = 0）。

### FFN 合批：已尝试，未完成（`724439b`）

**目标**：把 `run_block_gpu` 的 w1 → w3 → silu → w2 录进**同一个**
`TokenCommands`，一次 submit 一次 readback，替掉 3 次 `project_scaled` + host silu。
预期收益：消掉 12.3 s host silu + 3.1 s readback + 每 block 3 次 submit→1 次，
13.9 s/步 → 约 11 s/步。

**已验证 silu 上 GPU 数值可行**（`DitGpuSession::record_ffn` 逐步 readback，Z_DEBUG_FFN=1，
512×512，rows=3840）：

```
after w1  : finite 327680/327680  min -1.73e1  max 1.37e1
after w3  : finite 327680/327680  min -3.91e1  max 2.69e1
after silu: finite 327680/327680  min -4.78e2  max 3.44e2
after w2  : finite 122880/122880  min -1.02e3  max 4.08e3
```

silu 区间 [-477.8, 343.8] 与 CPU 参考一致（按 w1/w3 实测极值算 silu(gate)*up 得
[-531.8, 365.8]），所以 `SILU_MUL_SHADER`（pipeline 15）+ `Layout.gate/up` 这条路可行。

**但合批后输出全 -inf，而分开提交正确。** 已排除的解释（都不是原因）：各步之间缺
barrier、quantize↔matmul 缺 barrier、descriptor set 混叠、arena 区域重叠、形状/格式、
q8 暂存脏数据。`record_ffn` 单独跑三种组合（w1+w2 / w1+w3+w2 / w1+w3+silu+w2）都
finite，值域与原路径一致 —— **差别只在于真实序列前面跑过 QKV/attention/out proj**。

改动已回退。`69db637` 的 trace 工具就是为此造的：应能一次定位失败序列里第几个
dispatch 出问题。**顺序上本该先写 trace 再改，这里搞反了。**

---

## 5. 加速路线（按性价比）

### 已有的工具

- `RUST_GPU_DISPATCH_TRACE=1` —— 每 pipeline 的 dispatch 计数
- `RUST_GPU_DISPATCH_TRACE=2` —— **有序 dispatch 日志**（pipeline / descriptor set /
  workgroup 网格，按 submit 分组）。诊断用，见 `69db637`
- `RUST_GPU_SUBMIT_TRACE=1` —— 提交三段计时（record / queue_submit / wait_for_fences）
- `RUST_GPU_DIAG=1` —— 每步 `blocks_on_gpu` / `projections` 计数
- `cargo run --release --features vulkan --example gpu_ceiling` —— 设备算力上限

### 优先级

1. **定位并完成 FFN 合批**（用 `69db637` 的 trace）
   预期 13.9 → 约 11 s/步。**明天第一件事。**
2. **out proj 查因**（20.4%，277 ms/call）
   远超此前测到的 Q8 投影流式上限（5320 GOP/s 对应约 55 ms），同样值得查。
3. **attention + RoPE 彻底上 GPU**（10.1% + 1.6%，全在 host）
   QKV 每 block 往返 177 MB，8 步合计约 80 GB PCIe。`qk_norm_rope.comp` shader 已存在
   （YuE2 AR 在用）。RoPE 上 GPU 可消掉一次同步 + 一次大往返。
4. **减少每 block 同步次数**（5 readback → 尽量 1）
   需要重构 `run_block_gpu` 数据流，工程量最大，但天花板最高（6.0 s/步里大部分是
   同步等待）。
5. **FFN 主栈（47.3%）暂不动** —— 文档称"105% 理论地板"，但理论算过（我曾漏乘一个
   维度导致误判）。做 1 之后重测该项 FLOPS 再判断。

### 关于追平 PyTorch 的现实预期

PyTorch 用 int8 tensor core（mma），而本机 `GL_KHR_cooperative_matrix` glslang 16
**不实现**（记录在 `c0c1db4`），手写 SPIR-V 是唯一路径但工程量巨大。
**现实短期目标是吃掉那 26% host 段和同步开销，把 13.9 s 推到 9–10 s 区间
（≈4.7–5.3× PyTorch），而不是追到 1.88 s。**

---

## 6. 方法论（本轮最大的教训）

这台机器的吞吐漂移大到**单次前后对比不可用**：

- 同一份未改动代码、同一 seed，两次运行的 ABC 波动 43%（24.1 s vs 34.4 s）、
  semantic 波动 50%
- 纯 CPU 的 VAE 解码在重复运行里给出 34.5 / 44.8 / 77.2 s（2.2× 噪声）
- 我曾用**跨运行的输出**做减法，算出两个"黑洞"（QKV norms 1.55 s、VAE 157 s），
  两次都是把不同运行的时间戳混着减 —— 都是假的，已在各自文档更正

**必须遵守的顺序**：

1. 先测（分段计时 + 流量 + FLOPS 核算），**再**动代码
2. 改完**先验证正确性**（图像 PSNR / 数值对拍），**再**测速度。
   本轮两次"改完直接测速、发现 -inf 才发现错了"，其中一次其实前 3 步都对
3. 单次前后对比一律不可信；用**同会话交错 A/B**（after/before/after/before）
4. 排除法猜测有上限；造工具（trace）比猜第 7 轮快

---

## 7. 每 block 一次的 AdaLN gate（2026-12-12）

> 本节记录的是 **2026-12-12** 在 aarch64 主机（NVIDIA 驱动 580.173.02，
> Vulkan 1.4.312）上的实测，与上文 2026-10-06 的快照不是同一条基线：
> 第 1 节的 13.9 s/forward 早被后续 commit 改写（FFN 合批、attention 上设备、
> Q/K norm 与交错 RoPE 上设备），今天同配置是 **4.99 s/forward**。

### 7.1 现状：host 只剩残差尾段

`[gpu-block-profile]` 的 8 步合计（512×512 / 8 步 / seed 42 / `--threads 8` / `--gpu`）：

| slot | 8 步 | 占比 |
|---|---:|---:|
| ffn: main stack (gpu) | 17.6 s | 42.4% |
| attention (gpu) | 10.4 s | 25.0% |
| norm+adaln+qkv (gpu) | 6.9 s | 16.6% |
| out proj (gpu) | 4.6 s | 11.1% |
| ffn: refiner | 1.9 s | 4.5% |
| **host norm+residual 尾段（FFN 后）** | **2.5 s** | **5.9%** |
| modulation (host) | 0.13 s | 0.3% |

slot 7 的标签原先写 `w1 readback (of ffn)`，但在合批路径下它统计的是
`readback_norm_and_residual_rows`——回读 W2 的输出后逐行做 `rms_norm_inplace` 加
门控残差加。标签已改成 `host norm+residual (of ffn)`；`host silu` 那一项在合批后
恒为 0，profile 会自动跳过。

### 7.2 改了什么

AdaLN 的 gate 是 **per-channel** 的：一个 block 里所有 token 看到同一组
`HIDDEN = 3840` 个 gate 值。残差加却是**逐行**调的，于是每个 block 要做
`rows * HIDDEN = 3840 × 3840 ≈ 1470 万` 次 `tanh`，而只有 3840 个不同的值；
aarch64 上 `tanh` 是标量 libm 调用（`tanh_inplace_avx2` 与 `tanh_approx_avx2`
都是 x86 only），单次约 20 ns。

改法：每 block 算一次 `tanh(gate)`，行循环直接用结果。**`tanh` 是纯函数**，
所以只改调用次数、不改结果——算术逐位不变，由
`the_hoisted_gate_matches_the_per_row_form_for_every_row` 断言。CPU 路径的
`run_block` 是同一个调用形状，一并受益。

### 7.3 同会话交替 A/B

两个二进制（base 与本节改动）逐轮交替，各四轮，其余参数完全一致：

| 指标 | base（中位） | 改动后（中位） | 变化 |
|---|---:|---:|---:|
| denoise | 44.35 s | **39.95 s** | **−9.9%** |
| `[gpu-block-profile]` 合计 | 42.24 s | **37.92 s** | **−10.2%** |
| out proj（含尾段） | 4.68 s | **2.64 s** | −43.6% |
| host norm+residual 尾段 | 2.36 s | **0.28 s** | **−88.0%** |

**输出逐字节一致**：八次运行的 PNG md5 全部相同
（`e00a8c9c644fd0b8d5ef3bf920a72291`）。

CPU 路径走同一个残差加、同样逐行调用，但那里 denoise 以矩阵乘为主，尾段占比小：
同会话对照（2 步 / 512×512 / seed 42 / `--threads 20`，空载）denoise 105.0 s →
102.3 s（**−2.6%**），PNG md5 同样逐字节一致。

### 7.4 剩下的瓶颈在设备侧

`[GPU-TRACE]`（2 步）：

```
record (end+reset_fences+submit+wait): 8831.4 ms, 32.350 ms/submission
  queue_submit: 6.1 ms, 0.022 ms/submission
  wait_for_fences (GPU executes): 8823.7 ms, 32.321 ms/submission
```

273 次提交、每次 32.3 ms 几乎全在 `wait_for_fences` 上——**设备是满负荷的**，
`queue_submit` 只占 0.022 ms。提交数已是每步 136 次（34 blocks × 4 阶段），
比 2026-10-06 的 1103 次/步降了 8 倍（本节 §4 记的那次 FFN 合批已经完成）。
继续减少同步次数不会更快：**要再提速只能让设备算得更快**。

按当前分段，FFN 主栈（42.4%）已经是 Q8_0 tiled 的流式量级，attention（25.0%）
走的是 Z-Image 专有的 `attention_scores_tiled` + 交错 RoPE 链。第 5 节那份优先级
表里第 1、3、4 项都已在后续 commit 完成，第 5 项（FFN 主栈）仍不建议动。

---

## 8. VAE decode 的 CPU 段（2026-12-13）

> 本节接第 7 节。机器与配置相同（aarch64，NVIDIA 驱动 580.173.02，
> Vulkan 1.4.312，`release-fast`，512×512 / 8 步 / seed 42 / `--threads 8` / `--gpu`）。

### 8.1 端到端已经由 denoise 主导，第二根柱子是 VAE

第 7 节压掉 host 尾段之后，8 步 denoise 的 8-slot 分布是：

| slot | 8 步 | 占比 |
|---|---:|---:|
| ffn: main stack (gpu) | 15.49 s | 41.5% |
| attention (gpu) | 10.50 s | 28.1% |
| norm+adaln+qkv (gpu) | 6.85 s | 18.4% |
| out proj (gpu) | 2.61 s | 7.0% |
| ffn: refiner | 1.81 s | 4.9% |
| modulation (host) | 0.05 s | 0.1% |

端到端 `[stage-profile]`：denoise 39.2 s（86%）、vae_decode 5.4 s（12%）、
text_encode 0.7 s（2%）。

设备侧那两个大头查过了：FFN 走 `Q8_MATMUL_TRANSPOSED`（权重按 `[n_in][n_out]`
存放，64 条 lane 读连续地址，已经是合并访问），attention 走
`attention_scores_tiled.comp` + `attention_values.comp`。这两条路再提速等于重写
kernel，不是能保持逐位一致地做的。所以本轮的可做空间全在 VAE decode 的 CPU 段。

### 8.2 VAE decode 的构成（加临时分段计时测得）

| 段 | 耗时 | 占比 | 在哪跑 |
|---|---:|---:|---|
| mid 空间注意力 | 1543.8 ms | 28.6% | CPU（已按 query 行并行） |
| conv | 1179.7 ms | 21.9% | GPU |
| silu | 854.8 ms | 15.9% | CPU（**单线程**） |
| group_norm | 732.4 ms | 13.6% | CPU（**单线程**） |
| residual add | 214.6 ms | 4.0% | CPU（**单线程**） |
| resize | 190.0 ms | 3.5% | CPU（**单线程**） |
| 其它（host↔device 往返等） | ~676 ms | 12.5% | — |

两个发现：

1. **CPU 段的 elementwise 全是单线程。** `group_norm_32_into`、
   `silu_inplace_checked`、残差加、nearest upsample 都在调用线程上串行跑，而设备
   在两次卷积之间是闲的。decoder 的后段 stage 是 512 通道 @ 512×512，单次
   `group_norm` 要把特征图走五遍（均值、方差+中心化、×inverse_std、×weight、
   +bias）。
2. **mid 空间注意力的取数模式极差。** 4096 个位置 × 512 通道，score 要对每个
   (query, key) 对取一次 key 行：`k[channel * spatial + key_position]`，步长
   16 KiB。于是 gather 里的每个元素都是独立的 TLB entry，而 8 MiB 的 key 工作集
   装不进页表——这一段被 gather 吃了 1.5 s。

### 8.3 改了什么

两个 commit：

- `f7241e2d` —— 把 `group_norm` / `silu` / 残差加 / nearest upsample 放到
  `ComputePool` 上。GroupNorm 的 32 个 group 互不相干（各自归约自己的通道、写
  自己的输出片），upsample 的每个通道占一块输出平面，silu 与残差加是逐元素的，
  所以四者都能按索引区间切开。**group 内部的算术一个字没动**（同样的 f64 归约、
  同样的顺序、同样的值），结果逐位不变。
- `b35b09ca` —— 把 Q 和 K 转置成 `[position][channel]` 的连续行。`dot_f32` 看到的
  仍然是同样的值、同样的顺序（转置只改变值住在哪里，不改变它是什么、它在归约里
  的位置），结果逐位不变。

### 8.4 同会话交替 A/B

两个二进制逐轮交替，各五轮，其余参数完全一致：

| 指标 | base（中位） | 本节改动（中位） | 变化 |
|---|---:|---:|---:|
| vae_decode | 6.35 s | **2.75 s** | **−56.6%** |
| vae mid（注意力） | 2.56 s | **0.46 s** | **−82%** |
| vae up | 3.58 s | **2.24 s** | −37% |
| denoise | 39.70 s | 39.75 s | 不变（改动只碰 VAE） |
| **端到端** | **46.58 s** | **43.33 s** | **−7.0%** |

**输出逐字节一致**：十次运行的 PNG md5 全部相同
（`e00a8c9c644fd0b8d5ef3bf920a72291`）。

两次改动之间的分界（同样交替 A/B，各四轮）：

| 指标 | 并行 CPU 之前 | 并行 CPU 之后 | 再加转置注意力 |
|---|---:|---:|---:|
| vae_decode | 6.32 s | 3.94 s | **2.80 s** |
| vae mid | 1.66 s | 1.66 s | **0.51 s** |
| 端到端 | 46.47 s | 44.53 s | **43.39 s** |

单元测试：`cargo test --locked --profile release-fast --features vulkan,parity-trace --lib`
= **2390 passed / 9 failed / 375 ignored**，9 个失败与第 7 节记录的 aarch64 既有失败
集合完全一致，**零新增**。其中
`mid_attention_parallel_matches_scalar_query_partitioning` 直接断言并行路径与串行
路径逐位相同（多种通道数、空间尺寸、线程数），转置改动后仍然通过。

### 8.5 剩下的空间

VAE decode 从 6.35 s 降到 2.75 s 之后，它的构成变成：GPU conv ~1.18 s（42%）、
CPU elementwise ~0.3 s、mid 注意力 ~0.45 s、host↔device 往返与其它 ~0.7 s。

- **GPU conv**：走 `F16_MATMUL_TILED` 的卷积分支，权重按 `[out_channel][patch]`
  排（该分支没有转置版）。要转置就得预处理 F16 权重，属于新增的一条改动。
- **mid 注意力**：还可以做 query 分块（一次算多行 score，复用 key 行与 v 行），
  预计再省 0.2–0.3 s，但会动到 `dot_f32` 的调用形状，需要再论证一遍逐位一致。
- **host↔device 往返**：每次卷积后把 134 MiB 的特征图搬回主机再搬回去，
  是 CPU 段与 GPU 段之间的固有代价。

顺带确认 CPU 段已经不再是线程受限：把 `--threads` 从 8 提到 20，vae_decode 是
2618–2670 ms，而 `--threads 8` 是 2613–2731 ms——没有额外收益，剩下的时间在 GPU
conv 与 host↔device 往返上，不在线程数上。两种设置的 PNG md5 相同。

端到端剩下的 91% 在 denoise，而 denoise 的两个大头（FFN 主栈 41.5%、attention
28.1%）都在设备侧的 tiled kernel 里——那里再动就是重写 kernel 了。

---

## 9. Q8_0 权重的 transposed 布局（2026-12-13）

> 本节接第 7、8 节。机器与配置相同（aarch64，NVIDIA 驱动 580.173.02，
> Vulkan 1.4.312，`release-fast`，512×512 / 8 步 / seed 42 / `--threads 8` / `--gpu`）。

### 9.1 仓库里已经有这个布局，Z-Image 只是没接上

`src/vulkan/q8_layout.rs` 写得很清楚：ggml 把 Q8_0 矩阵按输出行存，每行是
`n_in / 32` 个 34 字节的块。设备 kernel 让每条 lane 走自己那一行的块，于是
**一个 warp 读的是 32 个相隔一整行的扇区**——32 块 32 字节，散在 78 KB 上，
而且每个 4 字节的 payload 读都跨在 34 字节的块边界上，要从两个字里拼出来。
该文件自己的实测：

| 布局 | one-row kernel | 说明 |
|---|---:|---|
| native | 55–59 GB/s | 32 个分散扇区 |
| transposed | 138–162 GB/s | 每 warp 一段连续 1 KB |
| 设备裸读带宽 | 171 GB/s | 同一批字节的顺序读 |

transposed 布局把「64 个输出行的块」分组，让 payload 落在 32 字节边界上、
scales 跟着同一个块的 payload 走。**它只搬字节、不做计算**：每块还是自己的
scale 和 32 个 payload 字节，kernel 的归约顺序不变，所以设备结果与 native
**逐位相同**（`vulkan_q8_reduction_modes_match_golden_bits` 用写死的
IEEE-754 位模式验过三种归约模式）。

仓库里配套的东西也都有：布局写入器 `transpose_q8_0_weight_into`、每个 tiled
kernel 的 transposed 孪生（由 `scripts/transposed-tiled-shader.py` 从同一份
源码生成）、以及按 `bindings.weight_layout` 选孪生 kernel 的分发逻辑。

**问题是 Z-Image 根本没走这条路。** `bind_weight_as` 直接把 GGUF 原始字节传
给 `bind_weight_buffers_mode`，而后者把布局写死成 `GpuWeightLayout::Native`。
于是共享开关 `RMI_GPU_Q8_TRANSPOSED=1` 对 DiT **完全没有效果**——它只影响
走通用 `ensure_weight` 的 LLM 主干。

### 9.2 改了什么

上传改成问共享的 `device_layout` 要布局：是 transposed 就把字节转置进设备
缓冲，然后按该布局绑定。分发侧不用动——`record_weight_matmul_tiled_rows` 本来
就按 `bindings.weight_layout` 在 transposed 孪生之间选。

开关仍留在仓库给它的位置：`RMI_GPU_Q8_TRANSPOSED=1`，**默认关闭**。理由也是
仓库自己写的——「transposed 的寻址一旦写错就会读过权重的末尾、把设备搞挂」，
所以在这个架构上跑通之前不许默认开。

### 9.3 同会话交替 A/B

**同一个二进制**，只切开关，逐轮交替，各五轮：

| 指标 | 关（中位） | 开（中位） | 变化 |
|---|---:|---:|---:|
| ffn: main stack | 15 597 ms | **11 797 ms** | **−24.4%** |
| norm+adaln+qkv | 6 912 ms | **5 234 ms** | **−24.3%** |
| out proj | 2 618 ms | 2 363 ms | −9.7% |
| attention (gpu) | 10 599 ms | 10 645 ms | 不变（不用 Q8_0 权重） |
| **denoise** | **39 640 ms** | **34 001 ms** | **−14.2%** |
| **端到端** | **43 043 ms** | **37 452 ms** | **−13.0%** |

**输出逐字节一致**：十次运行（开关开五次、关五次）的 PNG md5 全部相同
（`e00a8c9c644fd0b8d5ef3bf920a72291`）。

单元测试：`cargo test --locked --profile release-fast --features vulkan,parity-trace --lib`
在开关关时是 **2390 passed / 9 failed / 375 ignored**，**开关开时完全相同**——
9 个失败还是那批既有的 aarch64 逐位失败，说明 transposed 的 kernel 在这个
架构上跑得干净，没有设备故障。

### 9.4 本分支的累计效果

第 7 节（每 block 一次的 AdaLN gate）在前，本分支的两笔 VAE 改动和这一笔
transposed 布局在后：

| 口径 | `ac69987a` | 本分支 HEAD | 变化 |
|---|---:|---:|---:|
| vae_decode | 6.35 s | **2.75 s** | **−56.6%** |
| denoise | 39.40 s | **34.00 s** | **−13.7%** |
| **端到端** | **46.58 s** | **37.45 s** | **−19.6%** |

（denoise 与端到端的这一行是「本分支 HEAD 且开关打开」的口径；开关默认关闭，
所以不开开关时端到端是 43.04 s，即 −7.6%。）

### 9.5 剩下的空间

开开关之后的 denoise 8-slot 分布大致是：ffn 主栈 ~11.8 s、attention ~10.6 s、
QKV ~5.2 s、out proj ~2.4 s、refiner ~1.8 s。

- **attention (gpu) ~10.6 s** 现在是最大单项。它走
  `attention_scores_tiled.comp` + `attention_values.comp`，不读 Q8_0 权重，
  所以上一笔的 transposed 布局对它无效。第 10 节查清了它卡在哪。
- **ffn 主栈 ~11.8 s**：transposed 布局已经吃掉 24%，剩下的要么换更宽的
  token tile（会改寄存器压力），要么上 tensor core（会改归约顺序）。
- **VAE decode 2.75 s**：最大单项是 GPU conv ~1.18 s，其权重在
  `F16_MATMUL_TILED` 的卷积分支里是 `[out_channel][patch]` 排的，**该分支
  没有 transposed 版本**；要转置得给 F16 权重补一套同样的布局。

> 上面这三条里，第二条（换更宽的 token tile）后来被实测否掉了：token tile 的
> 扫描早就写在 `src/vulkan/ops.rs` 的注释里（8 → 64.4 ms、16 → 32.0 ms、
> **32 → 20.6 ms**、64 → 48.9 ms），64 个累加器超出了寄存器文件。第三条
> （给卷积补 transposed 布局）也被第 10 节否掉了。

---

## 10. 这一轮否掉了什么（2026-12-13）

> 本节是**否证记录**，不是加速。机器与配置同前（aarch64，
> `release-fast`，512×512 / 8 步 / seed 42 / `--threads 8` / `--gpu`）。

这一轮的题目是「给 VAE 的 GPU 卷积补一套 transposed F16 权重布局」。做完
之后要记下来的是：**这条路不存在**，以及真正的大鱼在哪。

### 10.1 卷积是 FMA 受限的，不是权重读取受限的

先给卷积的内部计时（`[conv-detail]`，临时加的）：

| 段 | 耗时 | 占比 |
|---|---:|---:|
| 上传输入 | 95.3 ms | 7% |
| **GPU kernel（含 wait）** | **1105.9 ms** | 86% |
| 下载输出 | 86.7 ms | 7% |
| （搬运总量） | 4877 MB | — |

host↔device 只占 14%，所以瓶颈在 kernel 内部。接着把 kernel 内部拆开：
按卷积的形状算两个候选成本——**gather 数**（im2col 的取数次数，∝
spatial×patch_len）和 **FMA 数**（∝ spatial×patch_len×out_ch）——再看实测：

| shape | gather | FMA | 耗时 |
|---|---:|---:|---:|
| 23 | 3.02e8 | 7.73e10 | 65.2 ms |
| 31 | **6.04e8（2×）** | 7.73e10（相同） | 62.5 ms |

**gather 翻倍、耗时不变** ⇒ 卷积是 **FMA 受限**的，im2col 的散射取数被完全
掩盖在计算后面。

### 10.2 为什么 F16 的权重布局没有可转置的收益

Q8_0 之所以吃 2.5–2.7× 的带宽，是因为**每个 34 字节的块不对齐**：payload
跨字，每 32 字节扇区只用到 4 字节。F16 的权重行是**连续的**，同一条 lane
顺序读完 8 次就把整个扇区用掉了，**没有扇区浪费**。所以「给卷积也补一份
transposed 布局」省不到东西——瓶颈根本不在权重怎么读。

### 10.3 token tile 已经是最优点

卷积的权重每个 token tile 重读一遍，流量 ∝ FMA/token_tile。实测扫：

| token tile | 8 | 16 | **32** | 64 |
|---|---:|---:|---:|---:|
| conv dispatch | 2757 ms | 1658 ms | **1103 ms** | 10334 ms |

64 直接崩掉：共享内存从 16 KiB 涨到 32 KiB，占用率塌了（denoise 也从
39.2 s 涨到 61.4 s）。**32 是最优点**，而且这不是新发现——`src/vulkan/ops.rs`
里早就记着 Q8_0 那边的同样扫描（8 → 64.4 ms、16 → 32.0 ms、**32 → 20.6 ms**、
64 → 48.9 ms，「64 个累加器超出了寄存器文件」）。

从 32→16 的 555 ms 差值可以分离出：权重重读约占卷积时间的 **50%**，其余是
算术。两者都已经到顶。

### 10.4 这台机器的内存特性（后面任何 kernel 工作都要用这个基线）

仓库自带的 `the_device_reads_at_what_rate` 探针（`src/vulkan/ops/bandwidth.rs`，
`#[ignore]`，要真设备）：

| 缓冲 | 读带宽 |
|---|---:|
| 16 MiB | **612 GB/s** |
| 20 MiB | 345 GB/s |
| 24 MiB | 360 GB/s |
| 32 MiB | 203 GB/s |
| 48 MiB–1 GiB | 230–249 GB/s |

所以：**DRAM 上限约 230 GB/s**（`src/vulkan/q8_layout.rs` 里记的 171 GB/s 是
更早的测量），**有效缓存约 24 MiB**，16 MiB 的缓冲能跑到 612 GB/s。

### 10.5 真正的大鱼：attention 的 score 矩阵

attention 10.6 s 里的 score 矩阵是 `[row][head][token]` 的 f32：
4096 × 30 × 4096 × 4 B = **2.01 GiB**。每个 block 写它一遍、softmax 读一遍
写一遍、values 再读一遍 = 8 GiB；240 个 block = **1.92 TiB**。除以 10.5 s =
**183 GB/s = DRAM 上限的 80%** ⇒ attention 几乎全部时间在搬这个矩阵，算术只占
约 1 s。

**分块让它留在缓存里？实现并实测了，结论是不行。**（三个 kernel 加一个
`row_base` push 槽，纯调度改动，PNG md5 十次全同 `e00a8c9c644f`——实现是
对的。）同一二进制切 `RMI_ATTENTION_CHUNK_BYTES`：

| chunk | attention |
|---|---:|
| 不分块 | 10 845 ms |
| 16 MiB | 12 605 ms |
| 4 MiB | 18 375 ms |
| 32 MiB | 11 675 ms |
| 128 MiB | 10 868 ms |

两个原因：(1) chunk 把并行度打塌了——16 MiB 时每次 dispatch 只剩
30 head × 4 个 query tile = **120 个 workgroup**（原本 15 360），GPU 大部分
时间在等；(2) K/V cache 的 63 MiB 流式读会把 score 块从缓存里冲掉，就算
放得下也留不住。**这条路实测否决，实现已回退。**

### 10.6 剩下唯一的大赢法要改数值契约

仓库里有一个**在线 softmax** 的融合 kernel（`shaders/glsl/attention_online.comp`），
它不物化 score 矩阵 ⇒ 能省掉那 1.92 TiB 的 DRAM 往返，attention 大概能从
10.6 s 掉到 2–3 s（**端到端 −19%**）。但它用 running max + rescale，
**归约顺序与两趟 softmax 不同，设备路径的输出会变**。这不是性能优化而是数值
契约变更（`AttentionMode::OnlineF32` 目前没有任何模型选用），要单独评估。

**结论：在保持设备路径逐位一致的前提下，剩下的空间已经基本榨干。** FFN 与
attention 都是 kernel 级的工作（改 tile 结构会改归约顺序，上 tensor core 一定
改），而布局级的三个候选（Q8_0 的 transposed 布局已用、F16 卷积的权重行本来就
连续、token tile 已是 32）全部排除或已由前人排除。

---

## 11. 在线 softmax 的 attention（2026-12-13，数值契约变更）

> 第 10.6 节说「剩下唯一的大赢法要改数值契约」，这一节是它的评估。
> **它不是性能优化，是数值契约变更**，所以按画质门限验收而不是按 md5 门限。

### 11.1 为什么是它

第 10.5 节量出来的：attention 的 score 矩阵是 `rows × heads × rows` 的 f32，
4096 token 时 2.01 GiB，每个 block 走四趟，240 个 block 合计 1.92 TiB，
跑在 183 GB/s = DRAM 上限的 80%，算术只占约 1 s。

仓库里**已经有**这个 kernel（`shaders/glsl/attention_online.comp`，
`AttentionMode::OnlineF32`），它一次 dispatch 里把「算分数 → softmax → 取 value」
做完，**不物化 score 矩阵** ⇒ 那 1.92 TiB 直接消失。它此前没有任何模型选用。

### 11.2 接线：三个契约差异

把它接到 DiT 上要改三处，每一处都是**契约**而不是调度：

1. **Q 的行步长**。在线 kernel 原先按 `(row * q_heads + head) * dim` 读 Q，
   而 DiT 的 Q 交错在 QKV 投影里（行步长 11520 = QKV_WIDTH）。加了 `q_stride`
   push 槽，与 DiT 已有的 tiled scores kernel 做法一致。
2. **F16 舍入**。两趟路径把 Q 与 K 舍入到 F16 再做点积（`round_f16_rte`），
   CPU 路径也是（`sum += round_f16(q[d]) * round_f16(k[d])`）。在线 kernel
   直接读 F32 ⇒ 加了可选的 `round_f16` 开关，DiT 这一路打开。
3. **K/V 缓存要先写**。两趟路径的 `record_diy_attention_scores` 顺带把 K/V
   从 QKV 投影写进缓存（`record_kv_write_rows`）。**在线分支一开始漏了这一步**，
   读的是垃圾缓存 ⇒ PSNR 只有 8.50 dB（整张图完全不一样）。把 KV 写抽成
   `record_dit_kv_write`，两条路径共用，问题消失。

另外把 `record_diy_attention_scores` 拆成 `record_dit_kv_write` +
`record_dit_scores`，这样在线路径失败时可以**回退**到两趟路径而不是让整步失败
（设备共享内存不足 27 KiB 时 `require_online_attention` 会拒绝）。

### 11.3 数值契约的完整对照

| | 两趟路径 | 在线 kernel |
|---|---|---|
| Q / K | 舍入到 F16 | 舍入到 F16（DiT 这一路打开 `round_f16`）|
| 分数 | F32 的点积 × scale | 同 |
| softmax | 先求最大值，再 `exp_accurate(score - max)`，补偿求和 | running max + rescale，GLSL 的 `exp`，朴素 f32 累加 |
| 概率 | 归一化后**舍入到 F16** 写回 | 保持 F32 |
| V | 舍入到 F16 | 保持 F32 |
| 归约顺序 | 树形 + 补偿求和 | running max 的 rescale |

四处差异（`exp` vs `exp_accurate`、概率与 V 的舍入、归约顺序）都是小量，
实测出来也就是下面那张表的量级。

### 11.4 画质门限与结果

门限沿用仓库既有的那条：**A↔D 没有比 A↔B 更差**（设备 attention 的偏差仍然
落在 GPU 路径本来就有偏差之内）。A = 纯 CPU 渲染，B = GPU 路径 + CPU attention，
C = GPU 路径 + 两趟 attention，D = GPU 路径 + 在线 attention。

| 对比 | mean\|Δ\| | PSNR |
|---|---:|---:|
| A↔B | 2.5546 | 33.89 dB |
| A↔C | 2.4666 | 34.47 dB |
| **A↔D** | **2.6455** | **34.21 dB** |
| C↔D | 3.2576 | 32.38 dB |
| B↔D | 2.5104 | 33.69 dB |

**A↔D（34.21 dB）> A↔B（33.89 dB）** ⇒ 门限通过。相对现状的 A↔C 低 0.26 dB。

### 11.5 速度

同一个二进制切开关、交替 A/B 各三轮（aarch64，512×512 / 8 步 / seed 42）：

| | attention | denoise | 端到端 |
|---|---:|---:|---:|
| 两趟（`RMI_ZIMAGE_ONLINE_ATTENTION=0`） | 10 577 / 10 586 / 10 578 ms | 39 586 / 39 606 / 39 861 ms | 43 261 / 43 088 / 43 529 ms |
| 在线（`=1`） | 7 093 / 7 039 / 7 045 ms | 36 199 / 36 251 / 36 206 ms | 39 797 / 39 718 / 39 729 ms |
| **差** | **−33.3%** | **−8.7%** | **−8.2%** |

PNG 的 md5：两趟与开关未设时都是 `e00a8c9c644f`（逐位不变），在线是
`7a810c48fc44`（三轮一致）。单测 2390 passed / 9 failed / 375 ignored，
9 个是既有的 aarch64 失败，零新增。

### 11.6 结论与代价

**收益**：attention −33.3%，端到端 −8.2%（在已有三笔提速的基线上再 −8.2%）。

**代价**：设备路径的输出变了。这是**数值契约变更**，不是性能开关，所以：

- **默认关**（`RMI_ZIMAGE_ONLINE_ATTENTION=0`）。仓库的规矩是「设备路径要 opt-in、
  默认关闭，验收走统计口径」。
- 设备不支持时**自动回退**到两趟路径。
- 需要与 CPU 输出逐位对拍时，用 `RUST_GPU_ATTENTION=0`（把 attention 放回 CPU），
  在线 kernel 不参与。

**没有达到第 10.6 节的乐观估计**（当时估 2–3 s，实测 7.1 s）。原因是在线 kernel
此时是**算术受限**的：它把 1.92 TiB 的搬运换成了 64.4 G FMA/block 的实打实计算
（4096 query × 4096 key × 128 dim × 30 head），这台机器上约 4.5 TFLOP/s。
要再往下走就得改 kernel 的分块结构（那是改归约顺序），或者改 tile 形状。

---

## 12. 在线 kernel 的分块结构（2026-12-13，纯性能改动）

> 第 11 节把在线 kernel 接上了，但速度只到 attention 7.1 s，而第 10.5 节算出
> 它应该是算术受限的、约 2–3 s。这一节找出差在哪，并把差距补上。
> **这一节是纯性能改动**：每个 query 的算术一个字没改，PNG 的 md5 不变。

### 12.1 先量：瓶颈不在算术

把 kernel 的四段分别掐掉重编（临时 `#ifdef`，测完撤掉），同一个二进制、同样
的提示词，只换 `.spv`：

| 变体 | attention | 差值 |
|---|---:|---:|
| 完整 | 7026 ms | — |
| 去掉 K 点积 | 6762 ms | 点积只占 **264 ms（3.8%）** |
| 再去掉 V 累加 | 6637 ms | V 累加 125 ms |
| 再去掉 K/V 装载 | **1044 ms** | **装载占 5459 ms（78%）** |

**94% 的时间不在点积里**，而在把 K/V 从 global 搬进 shared。

### 12.2 为什么装载这么贵

DiT 的 K/V 缓存是 `[token][head][dim]` 的 f32，一个 workgroup 的 16 个 query
共用一份 K/V。算总账：

- 每 block：7680 个 workgroup × 4 MiB（K 2 MiB + V 2 MiB）= **30 GiB**
- 整个 8 步的 240 个 block：**7.2 TiB**
- 5.46 s 搬完 ⇒ **1.32 TB/s**，就是这台机器的 L2 带宽

也就是说：**K/V 的复用率只有 16**。K/V 每个字节只服务 16 个 query，就只能这样。

### 12.3 办法：让一个 workgroup 的多个 warp 共用一份 staging

一个 warp 独占 16 个 query 时，它要把整份 K/V 历史读一遍。让一个 workgroup 里的
多个 warp **各自管 16 个 query、共用同一份 staged K/V**，K/V 的流量就按 warp 数
分摊，而**每个 warp 内部的算术一个字没改** ⇒ 每个 query 的结果逐位相同。

```
shaders/glsl/attention_online_base.glsl   主体（ONLINE_WARPS / ONLINE_QUERIES 是编译期常量）
shaders/glsl/attention_online.comp        入口：1 warp × 16 query（26.2 KiB 共享内存）
shaders/glsl/attention_online_multi.comp  入口：6 warp × 8 query（46.6 KiB 共享内存）
```

**每个 warp 的 16 个 query 变成 8 个**（`ONLINE_QUERIES`），是为了让 6 个 warp
的共享内存（query stage + scores）装进设备的 48 KiB 上限。

### 12.4 扫描：两个约束同时在起作用

同一个二进制切 `ONLINE_WARPS`/`ONLINE_QUERIES`（shader 重编 + Rust 常量同步）：

| warps | queries | query/workgroup | 共享内存 | attention |
|---|---:|---:|---:|---:|
| 1 | 16 | 16 | 26.2 KiB | 6992 ms |
| 2 | 16 | 32 | 36.4 KiB | 5166 ms |
| 4 | 8 | 32 | 36.4 KiB | **3013 ms** |
| 3 | 16 | 48 | 46.6 KiB | 2487 ms |
| 4 | 12 | 48 | 46.6 KiB | 2292 ms |
| 5 | 8 | 40 | 41.5 KiB | 2201 ms |
| **6** | **8** | **48** | **46.6 KiB** | **1979 ms** |
| 12 | 4 | 48 | 46.6 KiB | 1986 ms |
| 6 | 4 | 24 | 30.5 KiB | 2626 ms |
| 2 | 32 | 64 | 56.8 KiB | 超限 → 自动回退 |

两个约束同时在起作用：

1. **流量**随 query/workgroup 增大而下降（K/V 的复用率上升）。
2. **占用率**随 warp 数增大而上升——`4:8` 与 `2:16` 的流量完全相同（32 个
   query/workgroup），但 3013 ms vs 5166 ms，差的是同一份 staging 能不能被更多
   的 warp 同时等着。

最优在 `6 warp × 8 query`（48 个 query/workgroup，共享内存 46.6 KiB，正好卡在
设备的 48 KiB 上限内）。正式 A/B 各三轮交替：attention 1978 / 2003 / 1957 ms。

### 12.5 这一步是逐位的

**所有变体的 PNG md5 都是 `7a810c48fc44`**（单 warp 版本、多 warp 版本、回退到
两趟路径的版本都一样）。每个 warp 算自己那 16（或 8）个 query 的方式与从前完全
一致，K/V 的 staging 值也只取决于下标 ⇒ 结果逐位相同。

⇒ **画质门限的结论直接沿用第 11.4 节**：对 CPU 参考的 PSNR **34.21 dB**
（在线路径）、34.47 dB（两趟路径）、33.89 dB（CPU attention 参照），
门限「A↔D 不比 A↔B 更差」仍然通过。

### 12.6 可移植性：两个变体，按设备的共享内存选

多 warp 变体要 46.6 KiB 的共享内存，而 Vulkan 只保证 16 KiB，常见的是 32–48 KiB。
窄版 kernel 有三个**默认**调用方（tessera 的 denoiser 与 text、unlimited_svg 的
decoder），它们不需要更快，只需要不坏。

所以编译了**两个变体**，运行时按 `maxComputeSharedMemorySize` 选：

- ≥ 46.6 KiB → 多 warp 变体（快 3.6 倍）
- 否则 → 单 warp 变体（26.2 KiB，与从前一样）
- 都不够 → 报错，DiT 自动回退到两趟路径

实测（临时把门槛抬到设备给不出的高度）：单 warp 变体 attention 7006 ms、
**md5 仍是 `7a810c48fc44`** —— 两个变体数值上完全等价 ✓。

> **同一类账也会算错，而且错在「估多了」那一侧。** 2026-12-15 查出：在线注意力的
> **宽 kernel** 被按窄 kernel 的公式估算，多算了 16 KiB（窄 shader 有的
> `stage[1024]` vec4 数组，宽 shader 没有）⇒ 主机要 38112 字节而 shader 只用
> 21728 ⇒ 32 KiB 的设备（Lavapipe）被误拒，CI 的设备回归因此红灯。
> 修法是让估算等于 shader 的声明，并加一条测试把两者钉在一起
> （`the_online_kernels_shared_memory_matches_their_shaders`）——
> 见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §3.15。

### 12.7 收益

| | attention | denoise | 端到端 |
|---|---:|---:|---:|
| 两趟路径（默认） | 10 580 ms | 39 684 ms | 43 293 ms |
| 在线，单 warp | 6992 ms | 36 219 ms | 39 748 ms |
| **在线，6 warp** | **1951 ms** | **30 759 ms** | **34 267 ms** |
| | **−81.6%** | **−22.5%** | **−20.9%**（对两趟路径）|

相对上一笔（单 warp 的在线 kernel）：attention **−72.4%**、端到端 **−13.8%**。

### 12.8 剩下的

重新剖析 6 warp 版本：K 装载 714 ms（36%）、V 装载 150 ms（7%）、点积与累加
318 ms（16%）、**softmax 与 barrier 820 ms（41%）**。

再往下有两条路，都还没做：

- **K/V 缓存存 F16**：两趟路径本来就把 K 与 V 舍入到 F16 再用（CPU 路径也是
  `sum += round_f16(q[d]) * round_f16(k[d])`），所以存 F16 **与两趟路径逐位相同**，
  还能把装载字节数减半 ⇒ 预计再省 ~20%。要改的是 arena 布局、KV 写入 shader 与
  在线 kernel 的读法。
- **少一次 barrier**：现在每个 chunk 5 次 barrier，把「softmax」与「V 装载」合并
  可以省一次。

两者都会再动 kernel 的结构，属于下一层改动。

---

## 13. F16 的 K/V 缓存：不是「改成 F16」，是「按它本来的宽度存」（2026-12-13）

> 这一节的结论先说：**这一笔一个数字都没改**（两条路径的 PNG md5 都与改动前
> 逐位相同），但两趟路径的 attention 快了 18%，在线路径又快了 15%。

### 13.1 先把契约摆出来

Z-Image 的 CPU 路径（`src/models/diffusion/z_image/dit.rs` 的
`attention_head_block` + `src/ops/softmax.rs` + `src/ops/attention_value.rs`）
与设备路径在各个量上的处理并不一致：

| 量 | CPU 路径 | 设备两趟路径 | 设备在线路径（改动前） |
|---|---|---|---|
| Q, K | F16（投影输出即 F16） | 用时舍入 ✓ | 用时舍入 ✓ |
| V | F16（同上） | 用时舍入 ✓ | F32 ✗ |
| 分数 = dot×scale | F32 | F32 ✓ | F32 ✓ |
| softmax 分母 | F64 | F32+Kahan | F32 朴素 ✗ |
| 概率 | F32 | F16 ✗ | F32 ✓ |
| 输出累加 | F32 | F32 ✓ | F32 ✓ |

**CPU 路径本身就已经精确实现了「F32/16」契约**：只有投影边界上的激活是 F16，
其余全是 F32。设备路径是它的近似。

### 13.2 关键的一步：K/V 缓存里存的本来就是 F16 值

`shaders/glsl/kv_write.comp` 在**写入时**就舍入了：

```glsl
uint key = floatBitsToUint(round_f16_rte(key_f32));
```

所以 K/V 缓存里存的**就是 F16 值，只是用 F32 的容器装着**；后面 kernel 里再
`round_f16_rte` 一次是幂等的空操作。仓库自己的注释也这么写：
「The shared `record_kv_write_rows` stores F16, which is what llama.cpp's
default KV cache type does」。

⇒ **把缓存改成 F16 存储不是「改成 F16」，是把契约已经规定好的那个值按它本来的
宽度存** ⇒ 逐位等价。

### 13.3 做了什么

- **arena**：DiT 的 K/V 缓存从 `rows × HIDDEN × 4` 字节变成 `× 2`（每个 word 两个
  F16）⇒ 4096 行时省 63 MB。
- **`kv_write.comp`**：一个线程写一个 F16 对（两个线程抢半个 word 会竞争）⇒
  dispatch 的每组线程数从 64 变 128。
- **三个 reader**（`attention_scores_tiled.comp`、`attention_values.comp`、
  `attention_values_f32.comp`）与在线 kernel：各加一个 `kv_is_f16` push 槽，
  非零时按 F16 对读。
- **其它模型不受影响**：共享 shader 用标志而不是复制孪生，标志默认关 ⇒ FLUNG、
  dense、yue2、nemotron 的 KV 缓存仍是 F32 容器。

### 13.4 一个差点漏掉的坑

DiT 的两趟路径**不用** `attention_values.comp`，而是 `attention_values_f32.comp`
（pipeline 由 `push[12] == 0` 决定）。只改了前者 ⇒ 两趟路径读到垃圾 ⇒ 整张图
NaN。

定位靠三个探针（都在 `src/vulkan/zimage_probe.rs`，`RUST_ZIMAGE_VK_PROBE=1`）：
K 缓存逐位比对（0/368640 不符 ✓）、V 缓存逐位比对（✓）、scores 与 CPU 约定
比对（worst |Δ| = 8.3e-7 ✓）—— 三项都过，才把范围缩到 values kernel 的读取 ✓。

仓库里还有一个正好对照 CPU 参考的 ignored 测试
（`gpu_diy_attention_chain_matches_the_cpu_reference`）：改动前后都是
**max|Δ| = 7.646531e-5**（逐位相同）✓。

### 13.5 结果

| | attention | denoise | 端到端 | PNG md5 |
|---|---:|---:|---:|---|
| 两趟，改动前 | 10 525 ms | 39 868 ms | 43 245 ms | `e00a8c9c644f` |
| **两趟，packed** | **8 627 ms** | **37 543 ms** | **40 900 ms** | **`e00a8c9c644f`（不变）** |
| 在线，改动前 | 1 967 ms | 30 976 ms | 34 501 ms | `7a810c48fc44` |
| **在线，packed** | **1 662 ms** | **30 617 ms** | **34 125 ms** | **`7a810c48fc44`（不变）** |

（同一个二进制切开关、交替 A/B 各三轮，aarch64，512×512 / 8 步 / seed 42。）

**两条路径的输出一个字节都没变** ⇒ 第 11.4 节的画质门限结论原样成立：
对 CPU 参考的 PSNR 仍是 34.21 dB（在线）/ 34.47 dB（两趟）/ 33.89 dB（CPU
attention 参照）。

单测 2391 passed / 9 failed / 375 ignored（9 个是既有的 aarch64 失败，多出来的
1 个是这一节加的缓存探针）。

### 13.6 契约还剩什么没统一

| 量 | CPU 路径 | 两趟路径 | 在线路径 |
|---|---|---|---|
| softmax 分母 | F64 | F32+Kahan | F32 朴素 ✗ |
| 概率 | F32 | F16 ✗ | F32 ✓ |

两处都还差着：

- **在线路径的分母**可以用补偿求和（两趟路径已经这么做了）拉齐 ⇒ 更接近 CPU
  的 F64 分母。
- **两趟路径的概率**被舍入到 F16，CPU 路径没有 ⇒ 改它会动**默认路径**的输出
  （md5 `e00a8c9c644f`），那是另一个决定，不该顺手做。

---

## 14. 把在线路径的分母拉齐到 CPU 的写法（2026-12-13）

> 第 13.6 节列的两处，第一处做掉了：**在线路径的分母**。
> 这一笔**让在线路径比两趟路径更接近 CPU**（PSNR 34.67 dB vs 34.47 dB）。

### 14.1 先看现在的剖析（f16 缓存之后）

| 段 | 耗时 | 占比 |
|---|---:|---:|
| K 装载 | 414 ms | 25% |
| V 装载 | 160 ms | 10% |
| K 点积 + V 累加 | 296 ms | 18% |
| **softmax + barrier + 循环** | **806 ms** | **48%** |

⇒ 瓶颈已经从「搬数据」转到「softmax 与同步」✓。

### 14.2 两笔改动

**① 每个 chunk 少一次 barrier。** 原来是 5 次（K 装载后、分数后、softmax 后、
V 装载后、累加后）。V 装载写的是 staged 的 K/V，softmax 读写的是 scores，
**两者不碰同一块数据** ⇒ 可以并行，共用一个 barrier ⇒ 循环内 4 次。

这一笔是**纯调度**，逐位不变：单独编译「只合并 barrier、分母仍是朴素 F32」的
变体跑一遍，md5 仍是 `7a810c48fc44` ✓（与合并前完全相同 ✓）。

**② 分母用补偿求和，归一化用倒数相乘。** CPU 路径的分母是 F64
（`src/ops/softmax.rs`：`let mut sum = 0.0f64;`），归一化是
`scale = (1.0 / sum) as f32; value *= scale;`。在线路径原来是朴素的 F32 累加，
最后一步是**除法** `output_value / normalizer`。

现在改成：

- 分母用仓库里两趟 softmax 用的同一套 Neumaier 补偿对（`add_pair`）⇒ F32 里
  最接近 F64 的做法；新增一个 `correction[GROUP]` 的共享数组存低位部分
  （每次最大值变化时低位部分也跟着 rescale ✓）。
- 最后一步改成 `output_value * (1.0 / normalizer)` ⇒ 与 CPU 的写法一致 ✓。

### 14.3 结果：画质门限过了，而且更准

| 对比 | mean\|Δ\| | PSNR | 改前 |
|---|---:|---:|---:|
| A↔B（CPU vs GPU+CPU attention） | 2.5546 | 33.89 dB | 33.89 dB |
| A↔C（CPU vs GPU+**两趟** attention） | 2.4666 | 34.47 dB | 34.47 dB |
| **A↔D（CPU vs GPU+**在线** attention）** | **2.5090** | **34.67 dB** | 34.21 dB |
| C↔D（两趟 vs 在线） | 2.8144 | 33.16 dB | 32.38 dB |

**在线路径现在比两趟路径更接近 CPU**（34.67 > 34.47）✓ —— 因为它的分母与归一化
的写法跟 CPU 对齐了，而两趟路径的概率仍被舍入到 F16（CPU 没有这一步）。

PNG 的 md5：两趟仍是 `e00a8c9c644f`（**默认路径逐位不变** ✓），在线是
`d0e214a16754`（分母变了 ⇒ 变 ✓，三轮一致 ✓）。

速度（同一个二进制切开关、交替 A/B 各三轮）：

| | attention | denoise | 端到端 |
|---|---:|---:|---:|
| 两趟 | 8 637 ms | 37 863 ms | 41 497 ms |
| 在线 | 1 650 ms | 30 699 ms | 34 216 ms |

barrier 合并**没有带来可测的加速**（1 662 → 1 650 ms，在噪声内）⇒ 说明那 806 ms
里贵的是 softmax 自己的串行工作（QUERIES=8 时每 warp 只有 8 个 lane 在干活），
不是同步。真要再压，得把 softmax 改成跨 lane 的蝶形归约（32 个 key 分给 32 个
lane，每个 lane 算 8 个 query 的指数，再对 8 个 query 各做一次 5 步蝶形归约）——
那是下一层改动。

单测 2391 passed / 9 failed / 375 ignored ✓。

### 14.4 一个要记住的坑

`rsync -a` 保留 mtime ⇒ **只改了 `.spv` 时 cargo 不会重编**（include_bytes!
的内容变了但 mtime 没变）⇒ 测出来的还是旧二进制。同步之后要 `touch` 一下
`shaders/bin/*.spv`，否则会拿旧结果当新结果。

---

## 附：与本轮相关但属于其它模型的结论

- **YuE2 GPU**：AR session 已实现（`362d5fa`）但比 CPU 慢 20×，根因是 k-quant
  shader 只用 64 个 workgroup lane 中的 1 个（`a84635a` / `docs/usage/yue2.md` §5）
- **YuE2 VAE**：155 s 里的 5 条优化路径已全部否证（`bc5eae4` /
  `docs/usage/yue2-vae-profiling.md`）
- **Edge0**：35B MoE + 30/40 层 Mamba/SSM + 620 个 LoRA 张量；稠密:稀疏算力
  ≈ 6:1，最大单项是 LoRA 而非路由专家。GPU forward 未做
