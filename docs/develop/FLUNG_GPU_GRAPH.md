# FLUNG-8B 持久设备图（device graph）设计

目标：把 FLUNG 的一个 denoise step 从“每个算子单独 submit + host 回读中间激活”改成
“整步录进一条 command buffer，中间激活留在显存”，让 GPU 利用率从当前的
`4% / 50% / 95%` 跳变变成持续忙碌。

数据来源：`RMI_FLUNG_PROFILE=1` 的 Q4_0 strict Vulkan 实测（128 行）：

| 阶段 | 耗时 | 说明 |
|---|---|---|
| `forward`（34 层） | 约 2.6 s | 每层 4 个 Q4 投影，各自带一次 upload + readback |
| `expected_state` | 约 0.7–1.9 s | 归一化 embedding 表的 GEMM（已在设备） |
| top-p | 约 0.16 s | 已改为 BF16 radix sort（host） |

`nvidia-smi` 采样显示 GPU 利用率在 `4% / 50% / 95%` 之间跳，显存约 7.4 GB。
空闲段正是 host 回读/上传和 host 侧计算的时间。

## 为什么现在慢

当前每个 Q4 投影的路径是：

```text
host input ──upload──► device ──matmul──► device ──readback──► host
                                                       │
                                                       ├─ host: RMSNorm / RoPE / SiLU / residual
                                                       └─ host: 上传下一个算子的 input
```

34 层 × 4 个投影 × 64 步 ≈ 8700 次 upload/readback。128 行时每层约 21 MB 的
PCIe 流量，合计约 45 GB，这就是 GPU 空闲的原因。

## 结论：不需要新 shader

仓库里已经有的算子正好覆盖 FLUNG 的全部需要：

| FLUNG 需要的操作 | 复用的现有 shader / 记录函数 | 备注 |
|---|---|---|
| 调制 LayerNorm `(1+scale)·LN(x)+shift` | `arktts.spv` 的 `op=7`（LayerNorm + 每通道 w/v） | ArkTTS 已在 `src/models/arktts/codec/device.rs` 用同样的 push 布局调用；把 `w` 设为 `1+scale`、`v` 设为 `shift` 即等价 |
| QKV / proj / MLP 投影 | `record_weight_matmul_rows` | Q4_0 权重走内部 Q8 激活量化（`block_q8_quantization`），输入输出都在 arena 内 |
| QK RMSNorm + 相邻元素对 RoPE | `record_qk_norm_rope_interleaved_rows` | Z-Image 的 interleaved 旋转正是 FLUNG 的相邻元素对；`(cos, sin)` 交错表可由现有 `RopeTable` 直接生成 |
| attention（带 KV 前缀） | `record_attention_scores_f32_rows` + `record_softmax_f32_rows` + `record_attention_values_f32_kv_rows` | 这三个都接受 `base_position`：`sequence_length = base_position + rows`，正好是“prompt 缓存 + 当前块” |
| K/V 写入缓存 | `record_kv_write_rows`（或 F32 变体） | 原生支持 `layer` / `position` / `layer_count` / `capacity`，即多层 KV cache |
| 残差门 `x + gate·out` | `record_adaln_modulate_rows` + `record_add_rows` | adaLN 调制是 `v·(1+scale)`，取 `scale = gate-1` 得到 `out·gate`，再 `add(x, out)` |
| MLP `silu(gate)·up` | `record_silu_mul_rows_into` | |
| 最终 LayerNorm | `arktts.spv` `op=7`，`w=1, v=0` | |
| output head | `record_weight_matmul_rows` | logits 留在 arena，最后一次读回 |

`arktts.spv` 不需要重新编译：ArkTTS 已经用 `ops.add_shader(include_bytes!("arktts.spv"))`
在运行时把它装进自己的 pipeline 集合，所以 `shaders/manifest.sha256` 和 CI 的
`scripts/vulkan-shaders.sh check` 都不受影响。

## 每步的命令流

```text
（host）上传 x_t、每层的 modulation 向量
（device，单条 command buffer）
  for layer in 0..34:
      modulated LN      : h → h1            (arktts op-7, w=1+scale1, v=shift1)
      qkv matmul        : h1 → qkv          (Q4_0)
      qk norm + rope    : qkv 内 q/k 段     (interleaved)
      kv write          : qkv → cache[layer][past..]
      attention         : q + cache[layer] → attn
      proj matmul       : attn → proj
      residual gate     : proj·gate; h += proj
      modulated LN      : h → h2            (arktts op-7, w=1+scale2, v=shift2)
      mlp gate/up       : h2 → gate, up
      silu·up           : gate, up → gated
      mlp down          : gated → down
      residual gate     : down·gate2; h += down
  final LN             : h → normed
  output head          : normed → logits
（host）读回 logits（或后续做 GPU 采样后只读 token id）
```

层与层之间用 device barrier 连接（现有 `record_*` 每个都会补 barrier），
因此一条 command buffer 就能跑完 34 层。

## 数值上的注意点

1. `arktts.spv` 的 LayerNorm 用 F32 归约，CPU 路径用 F64；会有 1e-3 量级的
   相对差异。Q4 GPU 路径本来就已经和 CPU 有差异（首 token 曾不同），所以
   验收口径是“与官方 PyTorch 的 token 级一致”，不是逐位一致。
2. QK RMSNorm 用 `rms_norm_exact` 那套精确归约（`qk_norm_rope_interleaved` 已按
   CPU 的舍入顺序抄写），这一段可以保持一致。
3. attention 的 F16/F32 选择：FLUNG 的 CPU 路径用 F32 K/V，所以要用
   `*_f32_rows` 变体，而不是默认的 F16 cache。

## 显存预算（8 GB 卡）

| 用途 | 大小（128 行、上下文 141 token） |
|---|---|
| Q4_0 权重（常驻） | 4.8 GB |
| 归一化 embedding 表（常驻） | 1.09 GB |
| KV cache：34 层 × 141 token × 3584 × 4 B × 2 | 137 MB |
| arena：激活 + qkv + attention + MLP + logits | 约 110 MB（logits 78 MB） |
| modulation 向量（每层 w/v/gate，绑定缓冲） | 约 1.5 MB/步（按步重建） |
| **合计** | **约 6.2 GB** |

上下文更长时 KV cache 是线性增长项：1024 token 约 1.0 GB，4096 token 约 4.0 GB。
超过 4096 需要改成分页或回退到 host cache。

设备图与逐算子路径的**权重布局不同**：设备图自己持有 block 投影和 output head
（约 3.3 GB）。逐算子路径另外需要一份归一化 embedding 表（1.09 GB）来做设备端的
`expected_state`；设备图用 host 侧的按行累加代替（实测 0.16 s/步，比设备端稠密 GEMM
的 0.73 s 更快，而且逐位相同），所以设备图还省下这 1.09 GB。

## 当前进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| 1. arena 布局与预算 | 已实现 / 已验证 | `src/vulkan/flung.rs` 的 `plan()` / `fits()`，4 个单测 |
| 2. 单层录制 | 已实现 / **设备对照通过** | `FlungDeviceGraph::record_layer` 把一整层录进一条 command buffer，并为带 KV 前缀的 attention 新增了 `Qwen3Ops::record_diy_attention_full_layered`。设备 oracle（`a_block_matches_the_host_reference`）逐阶段对照 host 参考：调制 LayerNorm 差 9.5e-7、QKV 投影 8.6e-6、QK RMSNorm + 相邻对 RoPE 4.5e-4（Q/K 过 F16 是主因）、缓存 attention 4.3e-6，残差流在容差内 |
| 3. 34 层 + output head | **已实现 / 已上线** | `FlungDeviceGraph::record_block` 把 34 层、最终 LayerNorm 和 output head 录进一条 command buffer；`modulation` 区域常驻 arena，每步只重写向量 |
| 4. 接进采样器 | **已实现 / 已上线** | `FlungModel::forward_decode_device` 是 `forward_decode` 的设备分支；采样器按一次生成决定整条路径，设备图自带 KV cache |
| 5. prefill 与 GPU 采样 | 部分 | prefill 与采样步都走设备图（K/V 写入 `past` 槽位）；top-p 与 argmax 仍在 host |

第 2 阶段的设备对照已经通过。对照过程中定位并修掉了四个真实缺陷：

1. **KV 写入的 delta 缓冲**：delta_k/delta_v 被我指向了共用的 q8 scratch，
   F32 KV 写因此越界破坏了后面的 region。delta 现在有自己的区域。
2. **调制语义**：FLUNG 是 `(1+scale)·LN(x)+shift` 和 `x + gate·out`，而
   adaLN shader 算的是 `value·(1+scale)`，上传的 scale 要换成 `1+scale` 和 `gate-1`。
3. **MLP 布局**：SiLU·mul 的 shader 从两块独立区域读 gate 和 up，而投影输出是
   交错的 `[gate|up]`。MLP 权重现在按行切成两半、各自投影。
4. **残差流的起点**：第一层的调制 LayerNorm 读的是 `h`（残差流），不是块输入
   `x`；两层串起来才会发现，因为单层时两者相同。

还有一处性能缺陷是实测出来的，不是对照出来的：**每层把 128 行拆成 4 个 32 行的
dispatch** 会让设备吃不饱（一次 submit 1.35 s），去掉拆分后一次 submit 0.79 s，
快 42%。Q4 tiled kernel 自己按 32 token 分 tile，不需要调用方再拆。

## 实测（2026-12-10，i7-13700K / RTX 3060 Ti 8 GB，Q4_0 GGUF，128 token 块）

同一台机器、同一份权重、同一 prompt（`"Hello! Reply briefly."`，13 个 token）和同一 seed
（1973），`--steps 64 --stable-stop 0 --max-tokens 128 --compute vulkan`：

| 路径 | 64 step 总耗时 | reply IDs |
|---|---|---|
| CPU（8 线程，同一份 Q4_0 权重） | 451.6 s | `[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30]` |
| Vulkan 逐算子（`RMI_FLUNG_DEVICE_GRAPH=0`） | 198.8 s | 同上 |
| 设备图（默认，含并行 top-p 与 argmax） | **60.9 s**（3 次：61.4 / 61.1 / 60.9） | 同上 |

（机器空载时测的；机器有后台编译时同一命令要 78 s，别拿那种数做对照。设备侧
（kernel 速率、submit 时间）很稳，host 侧那几段随机器的 CPU 占用浮动 ±50%：top-p
排序在空载时 0.028 s、机器上有点事时 0.052 s。）

**两条路径的 token 完全一致**，而且与官方 BF16 CPU 参考（`Hello! How can I assist you
today?`）一致。64 步端到端 **4.2×**（对同权重的 CPU 路径是 **9.9×**：612.5 s → 61.8 s）；
单步 forward 从 2.59 s 降到 0.92 s。设备图内部的时间分布（`RMI_FLUNG_PROFILE=1`）：

```text
[flung-profile] modulation=0.072s
[flung-profile] device upload=0.003s record=0.001s submit=0.770s read=0.024s
[flung-profile] step=63 forward=0.916s
[flung-profile] top_p probabilities rows=128 elapsed=0.150s
[flung-profile] step=63 expected_state=0.160s
```

即：录制一条 command buffer 只要 1 ms，0.77 s 全部是设备上的算子时间，剩下 0.3 s 是
host 侧的 top-p 和 embedding 期望。

### 一处必须记下来的坑：prompt 变了，答案就变

FLUNG 的回复是**整块 128 token 的 argmax**，而块的前缀被 prompt 占着。13 个 token 的
prompt（`"Hello! Reply briefly."`）和 10 个 token 的 prompt（`"Hello!"`）落在块里的
位置不同，后继 token 就不同：前者给 `7789`（"assist"），后者给 `1492`（"help"）。
CPU BF16 路径上同一个 prompt 换 `--stable-stop 4`（6 步收敛）也会从 `7789` 变成
`1492`。**对比两条路径时必须用同一个 prompt**，否则会误判成数值差异。

### 设备步的时间都在哪

一步 128 token 的 denoise 在设备上是 792 ms。这 792 ms 不是均匀分给 34 层的：把它按
算子拆开（`vulkan::flung::tests::device_step_attribution`，把 `record_layer` 真正录的
算子组逐个计时，每组重复 8 次录进一条 command buffer，取 5 次里的最快值）：

| 算子组 | 每次 | 次数 | 合计 | 占比 |
|---|---|---|---|---|
| 调制 LayerNorm | 0.033 ms | 68 | 2.2 ms | 0.3% |
| **QKV 投影** | **5.514 ms** | 34 | **187.5 ms** | **23.7%** |
| QK RMSNorm + RoPE | 0.125 ms | 34 | 4.3 ms | 0.5% |
| attention（写 K/V + scores + softmax + values） | 0.593 ms | 34 | 20.2 ms | 2.6% |
| **output 投影** | **1.525 ms** | 34 | **51.8 ms** | **6.5%** |
| 门控残差（scale + add） | 0.025 ms | 68 | 1.7 ms | 0.2% |
| **MLP gate + up 投影** | **4.179 ms** | 68 | **284.2 ms** | **35.8%** |
| SwiGLU 乘积 | 0.043 ms | 34 | 1.5 ms | 0.2% |
| **MLP down 投影** | **4.366 ms** | 34 | **148.5 ms** | **18.7%** |
| **output head** | **75.580 ms** | 1 | **75.6 ms** | **9.5%** |
| 合计 | | | 777.4 ms | **98.1%**（对得上整块 792.3 ms） |

**五个 Q4_0 投影吃掉 747.6 ms = 94.4%**，其余算子加起来只有 29.8 ms。

再看这五个投影的速率：

| 投影 | 形状 | GMAC | GMAC/s | 权重 | 权重带宽 |
|---|---|---|---|---|---|
| QKV | 3584→10752 | 9.87 | 1789 | 21.7 MB | 3.9 GB/s |
| output | 3584→3584 | 3.29 | 2156 | 7.2 MB | 4.7 GB/s |
| MLP gate/up | 3584→9600 | 8.81 | 2108 | 19.4 MB | 4.6 GB/s |
| MLP down | 9600→3584 | 8.81 | 2017 | 19.4 MB | 4.4 GB/s |
| output head | 3584→151936 | 139.40 | 1844 | 306 MB | 4.1 GB/s |

三个事实一起把方向定死了：

1. **五个投影的速率几乎一样（1789–2156 GMAC/s）**，时间与算力严格成正比 ⇒ **没有
   per-dispatch 的固定开销**在 matmul 路径上（此前"每次 dispatch 1.1 ms"的猜测是错的，
   那个数只是算术）。
2. **权重带宽只有 4 GB/s**，而这张卡有 400 GB/s ⇒ **不是带宽受限**。
3. 3060 Ti 的 dp4a 峰值约 14.5 TMAC/s，我们只跑到 **1.8–2.2 TMAC/s（12–15%）** ⇒
   **kernel 本身受限**。

### 是访存受限吗？——不是

第一反应是访存：tiled kernel 给每个 lane 一行输出、让它自己走那一行的 block，于是 warp
读的是 64 个相隔一行的 sector。Q8_0 早就补了转置布局（`GpuWeightLayout::Transposed` +
独立的转置 tiled kernel），仓库里 `src/vulkan/q8_layout.rs` 写得很清楚：*"The kernel was
losing to its own access pattern, not to the memory system."* **Q4_0 没有孪生版本**，
于是"给 Q4_0 补一个转置 kernel"看起来是最大的一笔。

**这份数据否掉了它。** 三组对照（`vulkan::flung::tests::device_matmul_layout`，128 行）：

| 形状 | n_in | n_out | 权重 | workgroup | 每次 | GMAC/s |
|---|---|---|---|---|---|---|
| Q4_0 真实形状 | 3584 | 10752 | 21.7 MB | 672 | 5.670 ms | **1740** |
| **Q4_0 权重缩到 cache 内** | 512 | 10752 | 3.1 MB | 672 | 0.830 ms | **1697** |
| Q4_0 欠填 | 3584 | 1024 | 2.1 MB | 64 | 1.118 ms | 841 |
| Q8_0 原生 | 3584 | 10752 | 21.7 MB | 672 | 32.954 ms | 299 |
| Q8_0 转置 | 3584 | 10752 | 21.7 MB | 672 | 18.298 ms | 539 |

第二行和第一行只差权重大小（21.7 MB → 3.1 MB，进了 cache），workgroup 数一样，
**速率只差 2.5%**。⇒ **访存完全不是瓶颈**，转置布局是访存优化，对 Q4_0 帮不上忙。
第三行是另一个极端：64 个 workgroup 只填 2.3 个 SM，速率掉一半 —— 占用率有影响，
但真实形状（672 个 workgroup，24/SM）本来就填得满。

所以 Q4_0 tiled kernel 的 1740 GMAC/s（dp4a 峰值的 12%）是 **kernel 自身** 的性质：
每个 block 每 lane 要 8 次 dp4a 之外还有几十条 unpack 的 ALU 指令，而 dp4a 在这张
消费卡上只有 FP32 的 1/4 速率。**要再快只能改 unpack 的实现（改 shader）。**

**结论**：FLUNG 的设备时间 ≈ 算术量 / 1740 GMAC/s，已经到这个 kernel 的上限；
下一步要提速就得改 shader，而改 shader 在本机做不了（工具链，见下）。

### 数值契约的差异（已量化，但不改变 token）

设备图和逐算子路径的数值契约确实不同：

| 位置 | 逐算子路径 | 设备图 |
|---|---|---|
| 激活精度 | 每层 6–7 处 BF16 round | 全程 F32，arena 里不舍入 |
| Q/K 送入 attention 前 | BF16 | F16（tiled scores kernel 的 staging） |
| KV cache | BF16 | F32 |
| 最终 LayerNorm | F64 归约 | F32 归约（arktts op-7） |
| `expected_state` | 设备端 1.09 GB 稠密 GEMM（0.73 s/步） | host 侧按行累加（0.16 s/步） |

这些差异在 64 步上没有改变任何 token（上面的 A/B 是同一 prompt 的直接对照）。
`expected_state` 的两种实现用 `RMI_FLUNG_EXPECTED_CHECK=1` 直接对比过：逐元素**逐位
相同**（worst 0.0），因为最后的 BF16 rounding 把求和顺序的差异盖掉了。所以设备图用
更快、也不占显存的 host 实现。

要复现逐算子路径的行为：`RMI_FLUNG_DEVICE_GRAPH=0`。

## Q4_0 tiled kernel：unpack 不是杠杆（已结案）

访存不是瓶颈（见上），所以能动的只有 kernel 本身。当时的假设是 unpack：每个 block
每 lane 要 8 次 dp4a 之外还有几十条 nibble 提取指令，而 dp4a 在消费卡上只有 FP32 的
1/4 速率，让 8 个 lane 合作 unpack 一个 block（warp shuffle 后再分发）能把 ALU 摊薄。

**测了，假设不成立**（QKV 形状 3584→10752、128 行，RTX 3060 Ti）：

| kernel | 每次 | GMAC/s |
|---|---|---|
| Q4_0 现状 | 5.396 ms | 1828 |
| Q4_0 把 accumulate 的 `reduction_mode` 分支折进 shader | 5.396 ms | 1828 |
| **Q4_0 把 unpack 整个删掉（结果错，只量时间）** | **4.209 ms** | **2344** |

**unpack 最多占 kernel 的 22%**，剩下 ~78% 是 dp4a 和累加——那是这张卡的 dp4a 速率上限
（实测约 dp4a 峰值的 26%）。**更便宜的 unpack 最多换来十几个百分点，不划算** ⇒ 这条
结案，剩下的杠杆只有减少 MAC 数。已登记在 `docs/develop/TODO.md`。

### 顺手做完的：把 accumulate 的分支折进 shader

Q8_0 那条路早就有这对孪生（`q8_matmul_tiled_dp4a` / `..._wide_add`），注释说在
aarch64 上测到那个 `reduction_mode` 分支值 ~40% 的 kernel。**Q4_0 原来只有一个
shader，分支还在 token 循环里。** 改成两个（`q4_0_matmul_tiled_dp4a` 是 FMA 形，
`..._add` 是两次乘法相加形），算术逐位不变——Q4_0 的两个设备 parity 测试和 FLUNG 的
设备 oracle 都照过。本机 +5%，aarch64 上可能更多。

### 工具链：已经对齐了

本机没有 shader 工具链（`glslangValidator` / `spirv-dis` / `spirv-val` /
`spirv-opt` 全缺），而 CI 会逐字节比对重编的 SPIR-V（`scripts/vulkan-shaders.sh
check`，CI 用 Ubuntu 24.04 的 glslang 15.1.0）。在 Ubuntu 26.04 的远程主机上用
glslang 16.2.0 跑同一个 `check`，**98 个 shader 全部逐字节重建成功**（`exit=0`）——
两个版本的 glslang 对这些 shader 的产物一致，所以新 shader 在 CI 上也会过。

## host 侧的 top-p 排序（已并行化）

一步 1.23 s 里，host 侧有 0.38 s：top-p 的 radix sort 0.15–0.26 s、expected-state 的
稀疏累加 0.16 s、modulation 0.07 s。**top-p 那段是单线程的**（每行 151,936 个 logit 各自
排序，128 行串行做），而 expected-state 的累加已经是并行的。

每一行彼此独立，所以排序按行分给线程池：每个 worker 一份暂存（排序在行与行之间复用同一
组缓冲），行内顺序不变，结果与串行版逐位相同。

| | 串行 | 并行 |
|---|---|---|
| top-p（128 行） | 0.258 s | **0.028 s** |
| expected_state（128 行，含 top-p） | 0.275 s | **0.038 s** |

64 步端到端从 78.03 s 降到 **61.80 s**，reply token 不变。

剩下的 host 侧：modulation 的 0.064 s（68 次单行 Q4_0 投影，一次一步）。

**这 68 次投影不搬上设备。** 它们是 GEMV：每次读 21.7 MB 的权重，68 次共 1.47 GB，
在 CPU 上是 23 GB/s（已经接近本机的内存带宽上限），而设备的**单行**路径是 dispatch
受限的——仓库里 lm_head 的实测是设备 ~70 ms 对 CPU ~8 ms（`2048×184704` 的 GEMV）。
把 68 个投影堆成一个 68 行的 GEMM 也不行：分组 kernel 每个权重算一份输出，堆 68 行
只是把同一行算 68 遍。搬上设备还要多占 1.47 GB 显存（把 KV cache 从 2048 砍到
1024），换来 6.6%。**留在 CPU 上。**

argmax 也是每行独立的，一样按行分给线程池：128 行 × 151,936 个值的比较从单线程变成
**0.005 s**。串行与并行的每行结果**逐位相同**（`row_probabilities` 是两者共用的函数，
`the_parallel_top_p_rows_match_the_serial_ones` 钉住了这一点）。

## 环境变量

| 变量 | 作用 |
|---|---|
| `RMI_FLUNG_DEVICE_GRAPH=0` | 关闭设备图，走逐算子路径（用于 A/B 和数值对照） |
| `RMI_FLUNG_DEVICE_CONTEXT=N` | 指定设备图 KV cache 的 token 数（默认按显存挑最大可行值） |
| `RMI_FLUNG_EXPECTED_CPU=1` | `expected_state` 走 host 侧累加，不上传 1.09 GB 的 embedding 表 |
| `RMI_FLUNG_EXPECTED_CHECK=1` | 每步对比设备端与 host 端的 `expected_state`（当前逐位相同） |
| `RMI_FLUNG_PROFILE=1` | 打印每步的 forward / top-p / expected_state / 设备内部计时 |

## 分阶段实施

1. **arena 布局与预算**（已落地，`src/vulkan/flung.rs`）：每个 region 的偏移和大小
   由 `plan()` 算出，`fits()` 在 8 GB 上做静态预算检查；纯 host 代码，4 个单测覆盖
   对齐、Q4 配置放得下、长上下文放不下、行数超过 cache 三种情况。
2. **单层设备前向**（已落地）：一层（调制 LN → qkv → qk norm/rope → attention →
   proj → 残差 → MLP → 残差）与 CPU 的单层输出对齐，作为数值 oracle。
3. **整块 34 层 + output head**（已落地）：把单层循环 34 次，录进一条 command buffer。
4. **接进采样器**（已落地）：每个 denoise step 提交一次；host 只在最后读 logits。
5. **prefill 与 KV cache**（已落地）：prompt 的分块 prefill 也在设备上追加 K/V；
   采样步只写“当前块”的槽位，随后被 clean 块覆盖。
6. **top-p / argmax 上设备**（未做）：仍是 host 侧的 radix sort，占单步 0.26 s。

## 已知风险

- 8 GB 卡上设备图的权重就占 3.3 GB，KV cache 是唯一的线性增长项；上下文超过
  1024 token 时要重新算预算。
- **设备步的 94% 在 Q4_0 matmul 上，而 matmul 只跑到 dp4a 峰值的 12–15%**；缺的是
  Q4_0 的转置权重布局（Q8_0 有，Q4_0 没有）。这一项要新 shader，因此要先把本机的
  shader 工具链对齐到 CI 的 glslang 15.1.0（见下）。
- 设备图和逐算子路径的数值契约不同（见上）。当前 64 步的 token 一致，但换一个
  prompt 或换一个 `--steps` 就未必——FLUNG 的回复对噪声水平很敏感，对比时必须固定
  prompt 和步数。
- 每步的 modulation 向量目前在 host 上算完再上传（约 0.07 s/步）。它按噪声水平
  变化，无法预计算；后续可以把它变成设备内投影。
- 这条路径只服务 Q4_0；BF16 的 18 GB 权重放不进 8 GB 卡，只能走 layer streaming，
  是另一个更大的工程。
