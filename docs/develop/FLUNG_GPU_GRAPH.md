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
| K/V 写入缓存 | `record_kv_write_rows`（或 F32 变体） | 原生支持 `layer` / `position` / `layer_count` / `capacity`，即多���层 KV cache |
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
      mlp gate/up       : h2 → gate_up
      silu·up           : gate_up → gated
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

## 当前进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| 1. arena 布局与预算 | 已实现 / 已验证 | `src/vulkan/flung.rs` 的 `plan()` / `fits()`，4 个单测 |
| 2. 单层录制 | 已实现 / **设备对照通过** | `FlungDeviceGraph::record_layer` 把一整层录进一条 command buffer，并为带 KV 前缀的 attention 新增了 `Qwen3Ops::record_diy_attention_full_layered`。设备 oracle（`one_layer_matches_the_host_reference`）逐阶段对照 host 参考：调制 LayerNorm 差 9.5e-7、QKV 投影 8.6e-6、QK RMSNorm + 相邻对 RoPE 4.5e-4（Q/K 过 F16 是主因）、缓存 attention 4.3e-6，残差流在容差内 |
| 3. 34 层 + output head | 未开始 | |
| 4. 接进采样器 | 未开始 | |
| 5. prefill 与 GPU 采样 | 未开始 | |

第 2 阶段的设备对照已经通过。对照过程中定位并修掉了三个真实缺陷：

1. **KV 写入的 delta 缓冲**：delta_k/delta_v 被我指向了共用的 q8 scratch，
   F32 KV 写因此越界破坏了后面的 region。delta 现在有自己的区域。
2. **调制语义**：FLUNG 是 `(1+scale)·LN(x)+shift` 和 `x + gate·out`，而
   adaLN shader 算的是 `value·(1+scale)`，上传的 scale 要换成 `1+scale` 和 `gate-1`。
3. **MLP 布局**：SiLU·mul 的 shader 从两块独立区域读 gate 和 up，而投影输出是
   交错的 `[gate|up]`。MLP 权重现在按行切成两半、各自投影。

运行时路径仍然没有变化：实测的 213.77 s 仍然来自逐算子 submit/wait 的路径，
因为这一层还没有接进采样器。

## 分阶段实施

1. **arena 布局与预算**（已落地，`src/vulkan/flung.rs`）：每个 region 的偏移和大小
   由 `plan()` 算出，`fits()` 在 8 GB 上做静态预算检查；纯 host 代码，4 个单测覆盖
   对齐、Q4 配置放得下、长上下文放不下、行数超过 cache 三种情况。
2. **单层设备前向**：只实现一层（调制 LN → qkv → qk norm/rope → attention →
   proj → 残差 → MLP → 残差），与 CPU 的单层输出对齐，作为数值 oracle。
3. **整块 34 层 + output head**：把单层循环 34 次，录进一条 command buffer，
   与 CPU 路径的 logits 对齐（max_abs / token 级）。
4. **接进采样器**：每个 denoise step 提交一次；host 只在最后读 logits，
   之后可以把 top-p/argmax 也搬到设备上（另开一个 shader 任务）。
5. **prefill 与 KV cache**：prompt 的分块 prefill 也在设备上追加 K/V；
   采样步只写“当前块”，不污染缓存。

## 已知风险

- 8 GB 卡上 Q4 权重 + embedding 表已经占 6 GB，长上下文的 KV cache 会顶到上限。
- `arktts.spv` 的 LayerNorm 与 CPU 的 F64 归约有差异，需要用 token 级验收。
- 每步的 modulation 向量目前要作为绑定缓冲重建（约 1.5 MB/步），后续可以改成
  设备内投影 + 设备内拷贝。
- 这条路径只服务 Q4_0；BF16 的 18 GB 权重放不进 8 GB 卡，只能走 layer streaming，
  是另一个更大的工程。
