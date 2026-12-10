# Qwen4 Vulkan：层内 hyper-connection 设备化

本文记录层内 HC 的设备路径：残差常驻设备 arena，mix 与 combine 在设备上完成，主干仍在 CPU。
[final HC → 词表投影](vulkan-hc.md) 与[显式 Auto 会话](vulkan-session.md)另列。

路径由 `RMI_QWEN4_VULKAN_HC_LAYERS=1` 打开。它是 opt-in：默认仍是 CPU 权威路径。

## 范围

- 设备持有 4 条 HC 残差流（`[rows, streams, width]`）。残差只在 forward 开始时用 token
  embedding 播种一次，之后不再回到 host。
- 每层三次提交：mix（注意力输入）、combine+mix（注意力输出折回残差并混合出 FFN 输入）、
  combine（MoE 输出折回残差）。折回与随后的混合合并为一次提交，因为统一内存的设备上
  每次提交要等一次 fence。
- PLE 层（layer 1）在 host 上读写残差，设备状态在该层前后同步一次。
- MTP 与本路径互斥：draft 需要 host 侧的残差，启用 MTP 时层内路径被关闭。

## 实测结果

硬件为 aarch64 + NVIDIA GB10 统一内存，权重为官方 FP8 → Q8_0 的 Qwen4-35B-A3B
（41 层，`hc=4`，`low_rank=256`），提示为 18 token，greedy 生成 32 token。

| 指标 | host | 设备层内 | 差 |
| --- | ---: | ---: | ---: |
| prefill（18 行） | 0.98 s | 1.19 s | +21% |
| decode（31 次） | 2.68 s | 3.50 s | +31% |
| 每 token | 86.4 ms | 113.0 ms | +31% |
| 生成速度 | 11.6 t/s | 8.8 t/s | −24% |
| greedy token ID | — | 32/32 与 host 相同 | — |

32 次 forward 共 3842 次提交（40 层 × 3 × 32 + 2）。每次提交 0.269 ms，其中
`queue_submit` 只有 0.009 ms，**fence 等待 0.252 ms**——但这 0.252 ms 里绝大部分是 GPU 在
执行，不是唤醒延迟：空 command buffer 的提交 + 等待只要 0.055 ms。统一内存的主机与设备共享
同一块物理内存，这条路径省不下搬运，却多付了每层三次 fence。

## 数值边界：偏差从哪来

层内路径与 host 的 logits 不逐位相同：18 token 提示下 32 步 greedy 的最大绝对差 6.85，
相对 RMSE 0.507。这不是设备算错了，而是模型在量化边界上不连续。

因果链，逐环都有实测：

1. 设备的 mix 是量化 GEMV，host 的 mix 是浮点 matmul，两者的块输入差约 1 ulp：
   layer 0 的混合行最大绝对差 **4.77e-07**。
2. MoE router 的权重是 Q8_0，激活因此按 Q8_0 量化（每 32 个元素一个 scale）。1 ulp 的输入
   差足以跨过一个 int8 桶，router 分数因此差 **0.033**（layer 0）。
3. top-8 的边界间距典型 0.05~0.36，0.033 的分数差在后面的层里足以把边界上的专家换掉：
   520 次路由决策里 **133 次选中的专家集合不同**，另有 133 次只是顺序不同。
4. 换一个专家，残差就差 **1.74e-03**（PLE 之前的残差，13 行里的最大值）。
5. 残差的差在层内继续放大：layer 1 的混合行差 0.0203，layer 2 差 0.197，layer 39 差 0.838，
   最终 logits 差 6.85。

决定性的对照：**只给 host 的块输入加同样量级的扰动**（`RMI_QWEN4_HC_PERTURB=1e-6`），
host 自己就会漂到同一个位置。

| 对照（prompt 18 token + 32 token greedy） | 设备 vs host | host+扰动 vs host |
| --- | ---: | ---: |
| layer 0 混合行最大差 | 4.77e-07 | 7.63e-06 |
| layer 1 混合行最大差 | 0.0203 | 0.0203 |
| layer 2 混合行最大差 | 0.197 | 0.196 |
| PLE 前残差最大差 | 1.74e-03 | 1.74e-03 |
| 路由集合不同 | 133 / 520 | 141 / 520 |
| logits 最大绝对差 | 6.85 | 6.28 |
| logits 相对 RMSE | 0.507 | 0.491 |

也就是说，设备路径与 host 的全部偏差，都等价于「块输入差一个 ulp」。HC 算子本身是对的：
合成夹具下设备端 mix+combine 与 host 参考在 1e-4 内一致，final mixer 走设备时全词表 logits
逐位相同（max_abs = 0，rel_rmse = 0）。

这落在[数值对齐边界](../../docs/develop/QWEN4.md)里已声明的有损项上：MoE top-k 边界不要求
逐位一致。

## 性能诊断：慢在哪里

瓶颈不是 fence，也不是 dispatch 数量，而是**一次 mix 的算术强度**：它要读 4.19 MB 的权重，
却只产出 256 个输出（`[8192 → 256]` 加 `[256 → 8192]` 加 `[8192 → 4]`）。一行撑不满设备，
权重只能跑到 6.4 GB/s。

合成夹具上量到的提交成本（1 行，40 层主干，每层 2 次 mix）：

| 项 | 耗时 | 占比 |
| --- | ---: | ---: |
| 空 command buffer 的提交 + fence 等待 | 0.055 ms | 8% |
| 一次 mix 的提交（含 GPU 工作） | 0.712 ms | 100% |
| 其中 GPU 执行 | 0.657 ms | 92% |

fence 的固定延迟只有 0.055 ms，**不是**手写调度的账。

**合成夹具的这些数字不能直接推端到端。** 夹具里每次 mix 都是一次独立的提交，付一次冷启动；
真实推理里 mix 和别的 dispatch 在同一条 command buffer 里连续记录，GPU 已经在流水。
真实的一次 mix 只要 **0.269 ms**（GPU-TRACE 的每次提交均值），只有夹具值的三分之一。

行数扫描，同一个 mixer（权重每行只读一次，所以带宽一栏是权重除以 GPU 时间）：

| rows | 每次 mix | 行吞吐 | 权重带宽 |
| ---: | ---: | ---: | ---: |
| 1 | 0.712 ms | 1,522 行/s | 6.4 GB/s |
| 4 | 1.710 ms | 9,360 行/s | 3.1 GB/s |
| 16 | 2.240 ms | 23,300 行/s | 2.4 GB/s |
| 64 | 2.778 ms | 23,500 行/s | 1.5 GB/s |

**批量把行吞吐提高了 15 倍，但权重带宽反而下降** —— 因为权重被 cache 复用了，算法的实际
搬运量是激活而不是权重。decode 只有一行，既吃不到批量，又只能让设备跑在 6.4 GB/s。

一次 mix 的 dispatch 序列（`RUST_GPU_DISPATCH_TRACE=2`）：

```
quantize_q8_0        grid=256x1x1   ← 低秩投影的激活量化
q8_matmul_cooperative grid=128x1x1   ← 低秩投影 [8192 → 256]
q8_matmul_cooperative grid=2x1x1     ← 注入投影 [8192 → 4]
quantize_q8_0        grid=8x1x1      ← 门控投影的激活量化
q8_matmul_grouped    grid=128x1x1   ← 门控投影 [256 → 8192]
```

外加 4 个 rms_norm、SiLU 和混合，一共 12 个 dispatch。

**dispatch 数量不是瓶颈**：把注入投影改成读低秩投影已经量化过的激活（省掉一个
`quantize_q8_0`），dispatch 从 12 降到 11，但一次 mix 的时间和整条栈的吞吐都没有可测量的
变化 —— 同一个 command buffer 里的 dispatch 会流水起来。把 4 个 rms_norm 合成 1 个这类
改动因此也不值得做。

### 时间到底花在哪

用 GPU-TRACE 的每次提交均值（0.269 ms）推一次 forward 的账（120 次提交），再和两边的
decode 时间对齐：

| | 每 token | 占 decode |
| --- | ---: | ---: |
| host 的注意力与 MoE | **80.7 ms** | **71%** |
| 设备 HC（40 层 × 2 次 mix × 0.269 ms） | 32.3 ms | 29% |
| host 路径下的 HC（86.5 − 80.7） | **5.8 ms** | **7%** |

**HC 在 host 上只占 decode 的 7%。** 这决定了整条路线的天花板：把 HC 搬上设备，设备端
要快 5.6 倍才能追平 host；而设备端受限于单行的算术强度（6.4 GB/s），拿不到这个倍数。
在 HC 上再怎么优化，端到端的收益都被稀释到几个百分点。

### 同一会话必须全程同后端

把短 chunk 留给 host、长 chunk 给设备的混合调度试过，结果是**生成文本发散**：设备与 host 的
HC 数值本就不等价（累加顺序不同，差约 1 ulp），这个差异足以让 MoE 的 top-k 边界换掉专家并
逐层放大。一次 prefill 走设备、后续 decode 走 host，等于让两条数值轨迹在同一条序列上相遇。

因此 `RMI_QWEN4_VULKAN_HC_LAYERS=1` 是**全栈**开关，不能按 chunk 切换。

## 门槛

- `--mode hc`（final mixer 走设备）：greedy ID 相同 + 全词表 max_abs ≤ 0.05 + rel_rmse ≤ 0.003。
- `--mode layers`（层内走设备）：greedy ID 相同 + logits 有限。数值只报告不设限——上面的
  对照表说明它衡量的是模型的敏感度，不是设备路径的正确性。

```bash
python3 tools/oracle/qwen4/compare_hc_layers.py --cli <bin> --model <gguf> \
  --mode layers --tokens 32 --sensitivity
```

`--sensitivity` 会额外跑一次带扰动的 host，把两组偏差并排报出。

## 复现入口

```bash
# 逐层混合行、PLE 门控、PLE 前后残差、MoE 路由与选块：
RMI_PARITY_TRACE=out.jsonl RMI_PARITY_FILTER=qwen4.hc_mixed,qwen4.ple_gates,\
qwen4.hc_res_ple_in,qwen4.hc_res_ple_out,ffn_moe_topk,ffn_moe_logits \
  <bin> --model <gguf> --prompt '你' --max-tokens 1 --compute auto
# 提交与 fence 的分解：
RUST_GPU_SUBMIT_TRACE=1 <bin> --model <gguf> --max-tokens 32 --compute auto
# 提交成本的拆解：空提交、一次 mix、行数扫描、mix 内部各 stage：
cargo test --locked --profile release-fast --lib --features vulkan \
  qwen4_hc_layer_submit_cost_breakdown -- --ignored --test-threads=1 --nocapture
```

trace 文件是追加写的，多轮对照前先删掉输出目录。第一个 forward 含 362 MB 的权重上传，
GPU-TRACE 的每次提交均值会被它拉低，稳态值要按多次 forward 看。

## split-K 试过了：更快，但和数值门禁冲突

低秩投影 `[8192 → 256]` 一行只有 128 个 workgroup，门控投影 `[256 → 8192]` 的每个 lane
只读 4 字节。写了一个把归约轴拆给 workgroup 内 lane 的 kernel：每个输出行由
`64 / rows_per_group` 个 lane 分担，每个 lane 走自己那段连续的权重 block，于是 warp 内
读的是连续 block 而不是相邻的输出行。

实测（合成夹具，1 行）：

| | 通用 kernel | split-K | 差 |
| --- | ---: | ---: | ---: |
| 一次 mix | 0.712 ms | **0.518 ms** | −27% |
| 权重带宽 | 6.4 GB/s | **9.2 GB/s** | +44% |
| 16 行时的行吞吐 | 23,300 行/s | 32,700 行/s | +40% |

端到端（同一时段，各跑三次，18 token 提示 + 32 token greedy）：

| | 通用 kernel | split-K | 差 |
| --- | ---: | ---: | ---: |
| decode | 3.582 / 3.538 / 3.501 s | 3.399 / 3.510 / 3.484 s | 均值 −2.2% |
| prefill | 1.221 / 1.208 / 1.236 s | 1.170 / 1.170 / 1.159 s | 均值 −4.6% |

**mix 层面 −27%，端到端只有 −2.2%。** 因为真实的一次 mix 只需 0.269 ms（不是夹具的
0.712 ms），HC 本身在 host 上只占 decode 的 7%，省下来的 2.4 ms/token 只是设备 HC 的 7.4%。

但端到端的偏差没过：

| 对照 | greedy token ID | 最大绝对差 | 相对 RMSE |
| --- | --- | ---: | ---: |
| 通用 kernel | 相同 | 6.85 | 0.507 |
| host 加 1e-6 扰动（已知的敏感度基线） | 相同 | 6.28 | 0.491 |
| split-K | **分叉** | **16.04** | **0.903** |

**这不是舍入级别的差别**，而是把归约顺序换掉之后，每一层的 f32 累加都从「按 block 顺序
串行」变成「分段累加再归约」，误差大到让 MoE 的 top-k 边界换专家并逐层放大。偏差是已知
敏感度基线的 2.3 倍，greedy ID 也分叉了。

**收益 2~5%，代价是门禁失败。**

这个 kernel 作为 **opt-in** 保留，默认关闭：

| | 环境变量 | 结果 |
| --- | --- | --- |
| 默认 | 无 | 归约保持按 block 顺序串行，**与 host 逐位相同**，greedy ID 相同 |
| 开启 | `RMI_QWEN4_VULKAN_HC_SPLIT_K=1` | decode 快 3.5%、prefill 快 3.7%，但 greedy ID 会分叉，偏差是敏感度基线的 2.3 倍 |

默认路径的验收仍是最强的那条：greedy token ID 必须与 host 相同。开启之后只能用统计口径
（中心化分数 RMSE 与 top-5 交集）看。

### 为什么这是两难

浮点加法不满足结合律。要让设备端的数字和现在**逐位相同**，f32 的累加就必须严格按
block 顺序串行进行；一旦把归约轴拆给多个线程，哪怕只拆到 workgroup 内，累加顺序就变了。
而跨 workgroup 拆分（再配一趟归约 kernel）只会让差别更大。

于是这条路径的数值门禁把并行度锁死了：想更快就得改归约顺序，改了就不逐位相同，不逐位
相同就可能翻转 MoE 路由，路由一翻，greedy ID 就分叉。

要往下走，得先做一个决定：层内设备路径的门禁是否接受「不逐位相同」——如果接受，split-K
（以及之后的跨 workgroup 版本）就有 2~5% 的端到端收益；如果不接受，那么这条路径的上限就是
现在的 6.4 GB/s，除非把 HC 的参考实现也改成同样的归约顺序（那会动到 CPU 的数值，不能由
GPU 的优化来决定）。

**不过 2~5% 这个上限本身说明这条路不值得再走。** HC 在 host 上只占 decode 的 7%，剩下的
71% 在 host 的注意力与 MoE 上。MoE 每次是 8 个专家 × 41 层的独立 GEMM，天然高并行，正是
GPU 该干的活；稀疏注意力的 KV 读取也是带宽密集的。要让设备真正有用，方向是
[VK-2/VK-3](mtp-plan.md)，不是继续磨 HC。

## 限制与待办

1. 统一内存的机器上，层内设备路径比 host 慢 28~31%。独立显存的机器上是否反过来，未验证。
2. 瓶颈是 GPU 侧的单行算术强度：一次 mix 读 4.19 MB 权重只产出 256 个输出，一行的权重
   带宽只有 6.4 GB/s，而同一 kernel 在 64 行时行吞吐高 15 倍。fence 固定延迟只有 0.055 ms，
   dispatch 数量也不是瓶颈（省掉一个 dispatch 后没有可测量的变化）。见上面的性能诊断。
3. **这条路线本身的上限是几个百分点**：HC 在 host 上只占 decode 的 7%（5.8 ms/token），
   71% 的时间在 host 的注意力与 MoE 上（80.7 ms/token）。层内 HC 的设备实现已经把这 7%
   变成了 29%（32.3 ms/token），要追平 host，设备端的 HC 还得快 5.6 倍。
4. 在 HC 上剩下的优化，以及它们的实测收益：
   - **低秩投影的 split-K**：mix −27%、权重带宽 +44%，端到端 decode −3.5%、prefill −3.7%。
     归约顺序变了，greedy ID 会分叉、偏差是敏感度基线的 2.3 倍，所以是 opt-in
     （`RMI_QWEN4_VULKAN_HC_SPLIT_K=1`），默认关闭。详见下一节。
   - **门控投影 `[256 → 8192]`** 每个 lane 只读 4 字节，合并访问很差；按输出列分 tile
     能改善，但要新 shader。
   - 把每层的三次提交合成两次：只值 40 × 0.055 = 2 ms/token。
   - **跨 workgroup 的 split-K**（partial buffer + 一趟归约 kernel）：线程数还能再翻几倍，
     代价是归约顺序差得更多。
5. 要让设备真正有用，得把天然高并行的 MoE（256 experts、top-8）和稀疏注意力的 KV 读取搬
   上去，见 [MTP 与 Vulkan 分层计划](mtp-plan.md) 的 VK-2/VK-3。
6. 设备路径一次接受不超过 256 行（`DEVICE_MAX_ROWS`）；更大的 prefill chunk 回退到 host 残差。
7. HC 权重必须是原生 Q8_0；`hc_attn_down_inject` / `hc_ffn_down_inject` 由合并张量切成
   down(low_rank) 与 inject(hc) 两半。
8. 与 MTP 互斥，见 [MTP 与 Vulkan 分层计划](mtp-plan.md)。
9. GDN、PLE、稀疏 QSA 与混合专家仍在 CPU，层内 HC 只是把 mix/combine 搬到设备。
10. 同一会话不能混用后端：设备与 host 的 HC 数值不等价（约 1 ulp），混用会让 MoE 的 top-k
    边界换专家并放大成文本发散。
11. 测量的一个坑：合成夹具里每次 mix 都是一次独立提交，付一次冷启动，量到的 0.712 ms
    是真实推理里那次 mix（0.269 ms）的三倍。**夹具的单次提交时间不能用来推端到端**，
    要用 GPU-TRACE 的每次提交均值。

