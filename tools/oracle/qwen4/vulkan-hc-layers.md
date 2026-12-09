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
| prefill（18 行） | 0.957 s | 1.225 s | +28% |
| decode（31 次） | 2.683 s | 3.513 s | +31% |
| 每 token | 86.5 ms | 113.3 ms | +31% |
| 生成速度 | 11.6 t/s | 8.8 t/s | −24% |
| greedy token ID | — | 32/32 与 host 相同 | — |

32 次 forward 共 3842 次提交（40 层 × 3 × 32 + 2）。每次提交 0.263 ms，其中
`queue_submit` 只有 0.008 ms，**fence 等待 0.252 ms**——设备路径 96% 的设备时间在等 GPU
执行完，而不是在排队。统一内存的主机与设备共享同一块物理内存，这条路径省不下搬运，
却多付了每层三次 fence。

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

瓶颈不在 fence，也不在提交次数，而在**单行 GEMV 撑不满设备**和**每次 mix 的 dispatch 数量**。

合成夹具上量到的提交成本（1 行，40 层主干，每层 2 次 mix）：

| 项 | 耗时 | 占比 |
| --- | ---: | ---: |
| 空 command buffer 的提交 + fence 等待 | 0.052 ms | 8% |
| 一次 mix 的提交（含 GPU 工作） | 0.687 ms | 100% |
| 其中 GPU 执行 | 0.634 ms | 92% |

fence 的固定延迟只有 0.052 ms，**不是**手写调度的账。

行数扫描，同一个 mixer：

| rows | 每次 mix | 每行 | 有效带宽 |
| ---: | ---: | ---: | ---: |
| 1 | 0.644 ms | 0.644 ms | 7.1 GB/s |
| 4 | 1.319 ms | 0.330 ms | 13.2 GB/s |
| 16 | 2.166 ms | 0.135 ms | 31.7 GB/s |
| 64 | 2.733 ms | 0.0427 ms | 100.1 GB/s |

**一行比六十四行慢 14 倍。** decode 每次只有一行，设备只跑到峰值带宽的 7%：低秩投影
`[8192 → 256]` 只有 4 个 workgroup，门控投影 `[256 → 8192]` 每个 lane 只读 4 字节。

一次 mix 内部（单独提交量得，1 行）：

| stage | 耗时 | 说明 |
| --- | ---: | --- |
| 4 个 rms_norm dispatch | 0.185 ms | 每个 dispatch 约 33 µs 的固定往返 |
| 低秩投影 `[8192 → 256]` | 0.375 ms | 4 个 workgroup |
| 门控投影 `[256 → 8192]` | 0.268 ms | 每个 lane 读 4 字节 |
| 注入投影 `[8192 → 4]` | 0.222 ms | **只有 1 个 workgroup**，读 32 KB 却要 0.17 ms |

一次 mix 实际有 **12 个 dispatch**（4 个归一化 + 下投影的量化和矩阵乘 + SiLU + 上投影的量化和
矩阵乘 + 混合 + 注入的量化和矩阵乘）。按每个 dispatch 约 30 µs 的固定往返，光启动开销就是
每次 mix 的 58%。

由总时间反推：HC 在 host 上约 **24.7 ms/token**（decode 的 29%），在设备上约 **51.5 ms/token**。
所以设备路径慢 26.8 ms/token，而 fence 只占 2 ms。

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

## 限制与待办

1. 统一内存的机器上，层内设备路径比 host 慢 28~31%。独立显存的机器上是否反过来，未验证。
2. 瓶颈是 GPU 侧的占用率和 dispatch 数量，不是 fence、不是排队、也不是搬运。已量的账：
   fence 固定延迟 0.052 ms/次，GPU 执行占 mix 的 92%；一次 mix 12 个 dispatch，每个约 30 µs
   的固定往返；一行时有效带宽只有峰值的 7%。见上面的性能诊断。
3. 可试的优化，按预期收益排序（都未实施）：
   - **减少 dispatch 数量**。把 4 个 rms_norm 合成 1 个（gamma 打包进一个 buffer），把 SiLU
     并进上投影，让下投影与注入投影共用一次激活量化。一次 mix 从 12 个 dispatch 降到 5~6 个，
     预期每次 mix 省 0.2 ms，整条栈每 token 省 10 ms 以上。数值上应保持等价，需要逐位复验。
   - **注入投影 `[8192 → 4]`** 只有 1 个 workgroup，读 32 KB 却要 0.17 ms。合成一个
     elementwise 点积（4 个输出、64 个 lane 分担 K）即可，预计每次 mix 省 0.15 ms。
   - **低秩投影的 split-K**。`[8192 → 256]` 只有 4 个 workgroup；按 K 维切成 8~16 份再归约，
     才能把一行也填满设备。跨 workgroup 归约要么用整型 atomic（Q8_0 的块内点积本来就在
     int32 里累加，但块间 scale 不同，整条 K 不能统一成整数），要么多跑一趟归约 kernel。
   - **把每层的三次提交合成两次**：把层 i 的 MoE 输出折回与层 i+1 的 mix 合并。收益只有
     40 × 0.052 = 2 ms/token，因为 fence 本身不是瓶颈。
4. HC 在 host 上已经只占 decode 的 29%，设备端要赢必须快 3~5 倍。即使上面几项都做了，
   这台机器上也只能追平 host。要让设备真正有用，得把天然高并行的 MoE（256 experts、top-8）
   和稀疏注意力的 KV 读取搬上去，见 [MTP 与 Vulkan 分层计划](mtp-plan.md) 的 VK-2/VK-3。
5. 设备路径一次接受不超过 256 行（`DEVICE_MAX_ROWS`）；更大的 prefill chunk 回退到 host 残差。
6. HC 权重必须是原生 Q8_0；`hc_attn_down_inject` / `hc_ffn_down_inject` 由合并张量切成
   down(low_rank) 与 inject(hc) 两半。
7. 与 MTP 互斥，见 [MTP 与 Vulkan 分层计划](mtp-plan.md)。
8. GDN、PLE、稀疏 QSA 与混合专家仍在 CPU，层内 HC 只是把 mix/combine 搬到设备。
9. 同一会话不能混用后端：设备与 host 的 HC 数值不等价（约 1 ulp），混用会让 MoE 的 top-k
   边界换专家并放大成文本发散。

