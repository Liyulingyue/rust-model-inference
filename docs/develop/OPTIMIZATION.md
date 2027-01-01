# Rust LLM Inference Engine — 优化记录

> **文档用途：** 本文是项目的优化档案。包含：SIMD/数值正确性的工程教训、量化 kernel 矩阵、固定机器基线、已验证无效方向、未达成门禁与下一批目标。
>
> 文档分两类章节：
> - **经验性**（长期有效，不随代码迭代失效）：§1 浮点舍入与算子自检规模、§2 已验证无效方向、§3 paritty test 配方
> - **状态性**（随代码迭代需刷新）：§4 量化 kernel 矩阵、§5 固定机器基线、§6 多模型适配、§7 异构后端基线、§8 未达成门禁
>
> 最近一次刷新：2026-10-12（新增 §1.2 Vulkan SiLU 次正规数缺陷与「小 fixture 掩盖生产规模」的方法论）。下一次刷新门槛：任何量化 kernel 状态变更、任何 Vulkan/NEON 后端新模型支持、新一轮固定机器对比。

---

## 1. 经验教训：SIMD 浮点内核必须严格匹配 Scalar 的舍入顺序

**问题**：Q4_0 AVX2 实现曾在生产路径中产生 1 ULP 累积漂移，导致 softmax 后 top-1 token 在 temp 0.6 采样时被翻转（"巴黎" → "尼斯"）。Parity test 在合成数据上仅显示 1 ULP 差异，被误判为可接受。

**根因**：IEEE 754 f32 **加法不满足结合律**。`(a + b) + c` 与 `a + (b + c)` 在 f32 中可能产生不同结果（舍入方向取决于中间值的指数）。SIMD 内核的累加顺序与 scalar 不同时，即使每个操作都"正确"，最终结果可能差 1 ULP。

**两类高危操作**：

1. **`f32::mul_add` / `_mm256_fmadd_ps`（FMA）**：fuses `a*b + c` 为单次舍入。Scalar 的 `a*b + c` 是两次舍入（乘 1 次 + 加 1 次）。在 AVX2+FMA 目标上，`mul_add` 会编译成 FMA → 1 ULP drift。
2. **`hsum_ps`（树形 reduction）**：`_mm256_hadd_ps` / `hsum_ps` 等横向求和用树形 `((a+b)+(c+d)+...)`，而 scalar 是顺序累加 `sum = (sum + s0) + s1 + ...`。两种顺序的最终值可差 1 ULP。

**Q4_0 AVX2 实际修复路径**（`src/ops/kernel/q4_0/avx2.rs`）：

```rust
// ✗ 不匹配 scalar：加法不满足结合律
acc += prod0 + prod1;     // = acc + (prod0 + prod1)

// ✓ 匹配 scalar：顺序累加
acc += prod0;
acc += prod1;

// ✗ FMA：1 次舍入 vs scalar 的 2 次
let prod = dc.mul_add(d_b, 0.0).mul_add(si_b, 0.0);

// ✓ 显式 mul+add：2 次舍入
let prod = dc * d_b * si_b;
```

**Parity test 必须强制 bit-exact**：

```rust
let diff_bits = (avx2.to_bits() as i32).wrapping_sub(scalar.to_bits() as i32).unsigned_abs();
assert!(diff_bits == 0, "AVX2 diverged by {} ULP", diff_bits);
```

**不要**用 `rel < 1e-3` 这类容差测试，否则 1 ULP drift 会被掩盖。Q4_0 模型在合成数据 + 真实模型权重上跑了 9 个 parity case 全部 bit-exact 通过，然后才接入生产 dispatch。

### 1.1 K-quant/I-quant 的"末尾乘"差异

K-quant/I-quant 走 `0.25 * sum(d_i*b_i)`（C 末尾乘）vs `sum(0.25 * d_i*b_i)`（Rust 每 block 乘），f32 累加顺序不同。已用 f64 block accumulator 修复大部分情况（IQ3_XXS 完全恢复），IQ2_XXS 仍残留偏差——可能与 2-bit 量化精度边界有关，待查。

### 1.2 小 fixture 会掩盖生产规模的算子缺陷（2026-10-12，Vulkan SiLU）

**问题**：`record_silu_mul` 一直有 GPU 实现，但只在 `check_operator_chain` 里用
`N_FF = 96` 覆盖过。Z-Image 把它接进 FFN 合批后，整幅渲染产出全 `-inf`
（`nan=65536`），而同样的算子**分开提交时完全正确**。

**根因**：不是调度问题，是算术问题。`silu_mul.comp` 的 `exp_approx` 把 exp 输入
clamp 在 `±88.376`（exp 的 f32 溢出点），但 silu 用了补偿算法：

```glsl
res = fma(-den, act, gate);     // 两项几乎完全抵消，只剩舍入残差
act = fma(res, 1/den, act);     // 需要 1/den 是【正规数】
```

clamp=88.376 时 `1/den = 4.157e-39`，**低于 f32 正规数下限 1.175e-38**，落进
次正规数区间，修正项退化 → NaN。实测 FFN 真实规模（3840×9728 = 37 324 800 个激活）
下 **43% 非有限**。

**为什么小 fixture 抓不到**：

| | 小 fixture | 生产规模 |
|---|---|---|
| 元素数 | 96 | 37 324 800（**38.9 万倍**）|
| 输入范围 | 合成，集中在 [-3, 3] | 实测 amax 962、min -197 |
| `1/den` | 始终正规数 | 大量落入次正规数 |

三条独立的小 fixture 维度（规模、输入分布、dispatch 网格）**同时掩盖了同一个缺陷**。

**两条可迁移的结论**：

1. **算子自检必须跑生产形状**，至少覆盖三个维度：元素数量级、输入数值分布
   （含极值）、dispatch 是否跨设备上限（`dispatch_grid` 会把超大 grid 拆到 x/y，
   小 fixture 走不到那条路）。
2. **"合批/融合后才出错"是算子缺陷的典型信号，不是调度缺陷的信号**。分开提交
   正常、合批出错时，先怀疑被合批的那个算子的**数值边界**，而不是 barrier /
   descriptor set / 提交粒度。详见 [`TODO.md`](TODO.md) TODO-020/021 记录的
   完整排查路径——barrier access mask、提交粒度、暂存区别名、region 重叠、
   validation layer（零警告）全部排除后，根因才落在算术上。

**新增守护**：`silu_ffn_scale_probe`（`src/vulkan/ops.rs`）用 FFN 真实规模跑并断言
零非有限，已挂进 `run_qwen3_operator_check`。改任何 saturate/clamp 前必须先过它：

```bash
SILU_ONLY=1 ./target/release/examples/vk_ops_check
```

### 1.3 已知未完全修复

- **Q6_K AVX2** 仍有 1-2 ULP drift（commit `acb0a2b` 调查根因）：scalar `sumf += sums[l]` 是线性累加，AVX2 `hsum_ps` 是树形 reduction；f32 加法不满足结合律。尝试过多种缓解（FMA→mul+add 拆解、scalar 改 `mul_add`），均无改善——属于 IEEE 754 不可避免现象。生产验证：Q6_K / Q4_K_M / Q8_0 均输出 "The capital of France is **Paris**"（scalar 与 AVX2 一致）。
  - 2026-09-18 复现：`Q6_KKernel::forward_prepared` → `vec_dot_q6k_q8k_avx2` 与 `vec_dot_q6k_q8k_scalar` 在 `tests/quantized_inference.rs::q6_k_prepared_path_matches_existing_scalar_dot_bits` 差 1 ULP。**当前无生产影响**：Q6_K fused path 未接入任何模型，实际 Qwen3-0.6B-Q6_K 文本推理走 `forward_prequantized` → `matmul_q6_k_scalar_range` 全 scalar 路径（实测 55.3 t/s，产出 "Paris"）。`embedding_lookup_q6_k` 与 `dequantize_row_q6_k` bit-exact 一致。详见 [`TODO.md`](TODO.md) 的「AVX2 kernel 与 ggml 参考实现不逐位一致」条目。
- **Q8_0 AVX2 "diff=255"** 是测试 bug（scalar 函数调用时 `(n_in, n_out, 0)` 把 `n_out` 错位传到 `row_start`，导致 scalar 没跑任何行返回 0）。修复后实测 `max_diff=0.000366 rel=1.6e-7`，AVX2 算法 bit-exact 正确。

---

## 2. 已验证无效方向（防重蹈覆辙）

### 2.1 OnceLock 缓存 CPU Feature Detection
- **做法**：用 `std::sync::OnceLock` 替代 `AtomicBool::load()`。
- **结果**：反而变慢（9.6→6.7 tok/s）。
- **原因**：`swap()` 比 `load()` 重（带 lock 前缀），`get().map().unwrap_or()` 分支多。
- **结论**：atomic load 编译成单条 mov，已是 zero-overhead，无需缓存。

### 2.2 合并 FFN compute 调用 ⚠️ 已废弃
- **做法**：把 FFN gate/up/down 3 个 matmul 合并到 1 个 `compute()`。
- **结果**：输出乱码 + 变慢（9.6→6.6 tok/s）。
- **原因**：silu activation 需要在 gate/up matmul 完成后才能执行，合并改变了数据流。
- **结论**：需更仔细的依赖分析；当前 §Quant Kernel 补全的 `QTensorOwned::fuse_vstack` 是约束更窄的"vstack 合并"，结果正确。
- **2026-10-12 补充**：Vulkan 侧的同类操作（`DitGpuSession::record_ffn` 把 w1→w3→silu→w2 合进一个 command buffer）**是成功的**，denoise 52.7→42.5 s。区别在于它保留了 silu 作为设备侧的独立 dispatch、没有改变数据流顺序——即"合并提交"可行，"合并计算"不可行。参见 §1.2：合批后暴露出的 `-inf` 是 SiLU 算子自身的次正规数缺陷，与合批无关。

### 2.3 Persistent Workers 架构 ⚠️ 已废弃（2025-07-31）
- **做法**：重写 `ComputePool`，让 worker 线程永不退出，在 `worker_loop` 中遍历所有 ops。用 `work_ready` flag + exit_barrier + reenter_barrier 三阶段同步。
- **结果**：Qwen3 T4 从 31.1 → 23.3 tok/s（**更慢**），输出正确。
- **原因**：每步推理多了 `work_ready` spin-wait + 额外 barrier 开销。Fork-join 的 barrier 已经是 minimal overhead 了。
- **结论**：Persistent workers 需要完全重新设计（消除 epoch-based wakeup，改用 work-stealing queue），不能简单叠加在现有模型上。

### 2.4 `select_nth_unstable_by` 替代 O(n*k) 扫描
- **做法**：用 `Vec::select_nth_unstable_by` 替代手写增量扫描。
- **结果**：变慢（9.7→8.5 tok/s）。
- **原因**：需要分配 151936 元素的 `Vec<(usize,f32)>`，堆分配开销超过算法改进收益。
- **结论**：当前 `src/ops/sampling.rs::sample_top_k` 仍是手写 O(n*k) 增量维护。

---

## 3. Parity Test 配方

合成 + 真实模型双轨门禁：

| dtype | 合成 kernel parity | 真实模型 E2E | 工具 |
|---|---|---|---|
| Q4_0 | bit-exact，9 case | Qwen3-0.6B Q4_0 | `tests/quantized_inference.rs` |
| Q8_0 | max_diff=0.000366 rel=1.6e-7 | Qwen3-0.6B Q8_0 | 同上 |
| Q4_K | bit-exact | Qwen3-0.6B Q4_K_M | 同上 |
| Q6_K | 1-2 ULP drift（已知） | 输出与 scalar 一致 | 同上 |
| BF16 | bit-exact | Qwen3.5 BF16 | `tests/qwen35_reference.rs` |
| IQ4_NL / IQ4_XS | ≤ 1 ULP drift（已知） / bit-exact | 输出与 scalar 一致 | `tests/quantized_inference.rs`（IQ4_NL `iq4_nl_prepared_path_avx2_matches_scalar_dot_within_one_ulp`，IQ4_XS `b8d6b7c` 长期 bit-exact） |

`feature=parity-trace` 下的 `src/parity_trace.rs` 是 SIMD/GPU vs scalar 的运行时对照门禁。

---

## 4. 量化 Kernel 矩阵（2026-08-29 主验收，Windows x86_64 AVX2+FMA, `--threads 4 --temp 0`）

| 模型 | Size (MB) | tok/s (gen) | Status | 关键路径 |
|---|---:|---:|---|---|
| **Q4_1** | 390 | **82.3** | ✅ | Q4_1 × Q8_0 AVX2（`src/ops/kernel/q4_1/`） |
| **Q6_K** | 472 | **50.4** | ✅ | Q6K × Q8K AVX2（`src/ops/quant/avx2_k.rs`，1-2 ULP drift） |
| **Q4_K_M** | 378 | 45.0 | ✅ | Q4K × Q8K scalar（`src/ops/kernel/q4_k.rs`） |
| **Q8_0** | 610 | 40.2 | ✅ | Q8_0 × Q8_0 AVX2（`src/ops/kernel/q8_0/avx2.rs`） |
| **Q5_K_M** | 424 | 40.3 | ✅ | Q5K × Q8K scalar（`src/ops/kernel/q5_k.rs`，原 placeholder 已修复） |
| **Q5_K_S** | 416 | 36.9 | ✅ | Q5K × Q8K scalar（原 placeholder） |
| **Q4_K_S** | 366 | 41.1 | ✅ | Q4K × Q8K scalar（原 0 output） |
| **BF16** | 1143 | **27.5** | ✅ | BF16 × F32 AVX2+FMA（`src/ops/kernel/bf16/avx2.rs`，含 `avx2_q8.rs`） |
| Q3_K_M | 331 | **58.7** | ✅ | Q3K × Q8K AVX2 重写（`avx2_k.rs`，llama.cpp 结构：maddubs + scale-shuffle + i32 累积；2026-11-21） |
| Q3_K_S | 308 | **45.4** | ✅ | Q3K × Q8K AVX2 重写（同上；"Lyonne" 为该格式历史输出） |
| Q2_K | 283 | **64.7** | ✅ | Q2K × Q8K AVX2 重写（同上；2026-11-21，旧实现与 scalar 持平已修） |
| IQ4_XS | 351 | 4.8 | ✅ | IQ4_XS × Q8K AVX2（共享 `src/ops/quant/avx2_k.rs`，bit-exact，commit `b8d6b7c`） |
| **IQ4_NL** | 381 | **16.1** | ✅ | **IQ4_NL × Q8K AVX2 + NEON**（`vec_dot_iq4_nl_q8k_avx2` + `vec_dot_iq4_nl_q8k_neon` 共享 `avx2_k.rs` / 新增 `neon_k.rs`，≤ 1 ULP drift，2026-09-18） |
| IQ3_XXS (UD) | ~280 | 4.3 | ✅ | IQ3_XXS × Q8K scalar（f64 block acc；"The capital of France is Paris."）；aarch64 另走 NEON（2026-12-03，kernel 级 5.3×，逐位对齐 llama.cpp ARM kernel） |
| IQ2_XXS (UD) | ~210 | 4.4 | ⚠️ 输出偏 | IQ2_XXS × Q8K scalar（单 block bit-exact，输出与 IQ3_XXS 略不同）；aarch64 另走 NEON（2026-12-03，kernel 级 6.1×，逐位对齐 llama.cpp ARM kernel） |
| IQ1_M (UD) | ~170 | 4.3 | ⚠️ 输出乱 | IQ1_M × Q8K scalar（1.75 bpw 本就精度极低）；aarch64 另走 NEON（2026-12-03，kernel 级 4.4×，逐位对齐 llama.cpp ARM kernel） |
| IQ1_S (UD) | ~150 | 4.7 | ⚠️ 输出乱 | IQ1_S × Q8K scalar（1.5 bpw）；aarch64 另走 NEON（2026-12-03，kernel 级 4.0×，逐位对齐 llama.cpp ARM kernel） |

**关键加速对比**（与 2026-08-29 修复前）：

- Q4_1：scalar 11.6 → AVX2 54.5 → **AVX2+d 优化 82.3 t/s（7.1×）**
- BF16：scalar 7.4 → AVX2 27.5 t/s（**3.7×**）
- Q5_K：was 0 output → 40 t/s（修复 + dispatch 接入）
- IQ4_XS：was panic → AVX2 4.8 t/s（修复 + 打开 dispatch）
- **IQ4_NL**：scalar 8.6 t/s → AVX2 **16.1 t/s**（1.87×，`vec_dot_iq4_nl_q8k_avx2` 在 `src/ops/quant/avx2_k.rs`；同步新增 `vec_dot_iq4_nl_q8k_neon` 在 `src/ops/quant/neon_k.rs` 走 aarch64 路径；测试 `iq4_nl_prepared_path_avx2_matches_scalar_dot_within_one_ulp`；端到端 Qwen3-0.6B-IQ4_NL.gguf 5 批中位 16.1 t/s gen，产出 "Paris"）
- IQ3_XXS (UD)：was panic → scalar 4.3 t/s（修复 + f64 acc → 给出 "The capital of France is Paris."）
- Q2_K：was 乱码（scalar 4.9 t/s）→ AVX2 4.9 t/s（启用 dispatch，3 bugs 修复）→ **AVX2 重写 64.7 t/s**
- Q3_K / Q3_K_M / Q3_K_S：scalar 5-9 t/s → AVX2 4.7-7.3 t/s（重写：修 `scale_shuffles` + `hsum256ps` 双 shuffle imm；scalar 改用 `_mm_extract` + `_mm_add_epi16`）→ **AVX2 重写 Q3_K_M 58.7 t/s / Q3_K_S 45.4 t/s**
- **Q2_K / Q3_K AVX2 重写（2026-11-21）**：按 pinned llama.cpp `ggml_vec_dot_q2_K_q8_K` /
  `ggml_vec_dot_q3_K_q8_K` AVX2 分支重写 `avx2_k.rs`：全 SIMD 2-bit 解包 + `maddubs` +
  scale shuffle 内嵌 `madd` + 每 super-block 单 i32 累加器（消除旧实现 Q2_K 的标量解包循环
  与两者的每 16 元素窄水平归约）。kernel 级（`examples/bench_kquant_dot.rs`，512 行 × 4096 列）
  Q2_K **7.5×**、Q3_K **2.75×** vs scalar；端到端 5 批中位 Q2_K prefill 59→111 / gen 42→65 t/s，
  Q3_K_M prefill 74→103 / gen 50→59 t/s；输出与历史一致（Q2_K/Q2_K_L/Q3_K_M "Paris"、Q3_K_S "Lyonne"）。
  parity：随机 64 super-block scalar↔AVX2 相对差 ≤ 2.1e-6，新增 random-superblocks 测试。

**Kernel 路径索引**：

```
src/ops/kernel/
├── q4_0/{mod,avx2,scalar}.rs        # bit-exact parity（§1）
├── q4_1/{mod,avx2,scalar}.rs        # 7.1× 加速（2026-08-29）
├── q8_0/{mod,avx2,neon,dispatch,parallel,scalar}.rs   # AVX2 dispatch + NEON
├── bf16/{mod,avx2,neon,scalar,avx2_q8,neon_q8}.rs    # 3.7× 加速，含 Q8 prequant
├── f16/{mod,avx2,neon,scalar,avx2_q8,neon_q8}.rs
├── f32/{mod,avx2,neon,scalar}.rs
├── q2_k.rs q3_k.rs q4_k.rs q5_k.rs q6_k.rs           # scalar + 共享 avx2_k.rs
└── iq4_nl.rs iq4_xs.rs                                # IQ4_NL kernel 入口 / IQ4_XS AVX2

src/ops/quant/
├── avx2_k.rs            # 共享 K-quant / IQ4_XS / IQ4_NL / Q2_K / Q3_K AVX2 内核
├── neon_k.rs            # aarch64 NEON：IQ4_NL × Q8K、Q4_K/Q5_K/Q6_K × Q8K、
│                        #   以及七个 IQ 类型（逐位对齐 llama.cpp 的 ARM kernel）
├── fuse.rs              # FFN gate+up 融合
├── iq_tables.rs         # IQ 表查查表（LUT）
├── q8_0.rs              # Q8_0 量化
└── mod.rs               # BlockQ8K / QK_K 常量 + AVX2/NEON dispatch
```

### 4.1 已知未实现

- **IQ2_XXS / IQ2_XS / IQ3_XXS / IQ1_S / IQ3_S / IQ2_S / IQ1_M kernel**：✅ 2026-12-03 完成
  aarch64 侧。七个类型在 x86 走 `avx2_k.rs`（2026-11-21 移植），在 aarch64 走 `neon_k.rs`
  （2026-12-03 移植）。两侧各自与 llama.cpp **同架构** 的 kernel 逐位一致——x86 对齐它的
  AVX2 kernel，aarch64 对齐它的 ARM NEON kernel（两者浮点归约顺序本就不同，不能互相比较）。
- **Q2_K / Q3_K 全 SIMD 覆盖**：✅ 2026-11-21 完成。`avx2_k.rs` 的 Q2_K / Q3_K kernel 已按 llama.cpp
  结构重写（全 SIMD 解包 + maddubs + 单 i32 累加器），不再有标量循环与窄水平归约；NEON 路径仍为 scalar。

---

## 5. 固定机器基线

### 5.1 Apple Silicon NEON（2026-08-09，commit `4557ae3` 前后）

测试环境：

```text
$ uname -m
arm64

$ sysctl -n machdep.cpu.brand_string
Apple M3 Max

$ sw_vers
ProductName:		macOS
ProductVersion:		26.6.1
BuildVersion:		25G76

$ rustc -vV
rustc 1.97.0 (2d8144b78 2026-07-07)
LLVM version: 22.1.6
```

Q8_0 NEON 固定机器门禁（`1024 x 3072`，15 个样本取中位数，每个样本 20 次迭代）：

```text
architecture=aarch64 backend=NEON
gate=1024x3072 scalar_median=0.867ms auto_median=0.109ms speedup=7.980x auto=57.91GFLOPS/30.81GB/s threshold=1.10x
```

Qwen3-0.6B Q8_0，4 线程，32-token 确定性推理：

```text
Model: qwen3 | n_embd=1024 n_layer=28 n_head=16 n_head_kv=8 n_ff=3072 | loaded in 71ms
Prompt: 2 + 3 = (5 tokens)
Output:
 5, 5 + 4 = 9, 9 + 5 = 14, 14 + 6 = 20
PROFILE: norm=0.0% quant=0.0% qkv+attn=26.2% wo=9.5% ffn=41.6% logits=22.6%
PROFILE: norm=0.000s quant=0.000s qkv+attn=0.069s wo=0.025s ffn=0.110s logits=0.060s
[32 tokens in 268ms | 119.4 tok/s]
```

**注意**：该批次为单批（不像 §5.2 多批）；NEON 路径与 x86_64 不可直接对照。

### 5.2 Rust vs llama.cpp 固定机器对比（2026-08-10）

测试环境：macOS 26.6.1（Build 25G76），Apple M3 Max（12P+4E，16 核），Rust 1.97.0。Rust CLI 的 KV cache 默认为 **F16**（注：当前 `KvFormat::default() = F32`，见 ARCHITECTURE.md §5.2；早期 CLI 显式 F16 主验收批次保留此值）。llama.cpp 固定在 `7ba604f1cb61cd14898138e9abc0b4ff2601f180`，并显式使用 `-ctk f16 -ctv f16`。CMake 配置确认 ARM `dotprod` 和 `i8mm` 均可用。

Rust CPU T8 命令：

```bash
for run in 1 2 3 4 5; do
  ./target/release/rust-model-inference \
    --model models/Qwen3-0.6B-Q8_0.gguf \
    --prompt "2 + 3 =" \
    --max-tokens 32 \
    --temp 0 \
    --threads 8 \
    --kv-cache f16 \
    --bench \
    --profile 2>&1 | rg 'BENCH: tg|PROFILE:'
done
```

| Rust T8 批次 | KV 证据 | 五次原始值（eval/s） | 中位数 | 对 llama.cpp CPU 145.199 的差距 |
|---|---|---|---|---|
| 主验收批次 | 显式 `--kv-cache f16` | 157.6, 157.0, 158.5, 158.2, 148.7 | 157.6 | **-8.54%**（Rust 单批更快） |
| 初始批次 | CLI 默认 F16 | 113.2, 102.8, 112.4, 106.1, 72.8 | 106.1 | +26.93% |
| controller 复跑 | CLI 默认 F16 | 124.6, 119.4, 125.2, 131.0, 136.6 | 125.2 | +13.77% |

llama.cpp 复现（`$benchmark_checkout = mktemp -d /tmp/rmi-llama-bench.XXXXXX`；`git clone` 后 `git checkout 7ba604f1cb61cd14898138e9abc0b4ff2601f180`；CMake `-DGGML_METAL=ON`；`--target llama-bench`）：

```bash
"$benchmark_checkout/build/bin/llama-bench" \
  -m "$PWD/models/Qwen3-0.6B-Q8_0.gguf" \
  -p 0 -n 32 -t 8 -r 5 -ngl 0 -ctk f16 -ctv f16 -o json
```

CPU JSON 记录 `n_gpu_layers: 0`，`samples_ts` 为 `[126.287, 124.324, 145.199, 146.637, 148.763]`，中位数 `145.199 eval/s`。

| 后端 | 线程 | decode 中位数 | CPU 差距 |
|---|---|---|---|
| Rust CPU（显式 F16 KV 主批次） | T8 | 157.6 eval/s | **-8.54%（单批）** |
| llama.cpp CPU（`-ngl 0`，F16 KV） | T8 | 145.199 eval/s | 基准 |
| llama.cpp Metal（`-ngl 99`，F16 KV） | T8 | 273.576 eval/s | 信息记录，不参与门禁 |

**状态**：主批次的算术差距为 `(145.199 - 157.6) / 145.199 = -8.54%`，但三个 Rust 批次的中位数从 `106.1` 到 `157.6 eval/s`，结论互相冲突，因此**尚未证明稳定满足 10% CPU 门禁**。必须先进行测量环境与调度器 profiling，再考虑内核工作。本计划没有实现 DotProd/I8MM、权重重排或线程池重写。

### 5.3 llama.cpp 关键实现参考

> pinned commit 在 `references/llama.cpp/`（HEAD `fe12e422a` sync : ggml）；本仓库不再维护独立 `references/ggml/` 作为参考源（仅 2025 年历史快照保留）。

| 算法 | llama.cpp 文件 | 说明 |
|---|---|---|
| `mul_mat` 调度 | `references/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c` | `atomic_fetch_add(&current_chunk, 1)` + barrier；行号随 commit 变，引用 commit 即可 |
| Q8_0 AVX2 | `references/llama.cpp/ggml/src/ggml-quants.c`（`vec_dot_q8_0_q8_0`） | 优先 `_mm256_dpbssd_epi32`（VNNI），其次 `_mm256_sign + _mm256_maddubs_epi16` |
| K-quant AVX2 | `references/llama.cpp/ggml/src/ggml-quants.c`（`vec_dot_q4k_q8k_avx2` 系列） | 本仓库 `src/ops/quant/avx2_k.rs` 直接对照移植 |
| llama context | `references/llama.cpp/src/llama-context.cpp` | 线程模型与 KV cache 生命周期 |

---

## 6. 多模型适配优化（2026-08-29 → 2026-09-18）

### 6.1 接入新模型与 SIMD 路径

| PR / commit | 模型 / 路径 | 关键优化 |
|---|---|---|
| `#50` `6872575` | DreamX-Creator | GGUF 导出 + 原生 CPU 音视频管道 |
| `#47` `20a07f6` | VibeVoice ASR | GGUF 导出 + Rust 推理 |
| `#53` `d45340c` | dots TTS | Q8 SIMD 推理（LLM + mmproj） |
| `#59` `a8830a7` | Breeze TTS-2 | 原生 Rust 推理 |
| `#65` `a3d860c` | Qwen-Drive-1.0-4B | GGUF planning + perception |
| `#58` `86f29bc` | NeoHorse 9B/4B | BF16、NFC、逐位验证 |
| `#36` `d2b9e97` | Spark-X2.5 | 支持 |
| `#27` `bcb3e75` | Gemma 4 E2B | 多模态推理 |
| `#67` `ac84583` | Breeze | quantized inference kernels |
| `#71` `bb2ad81` | Breeze | 量化推理内核修复 |
| `#29` `0f0b002` | Qwen Omni | 多模态 |
| `#68` `1bc0990` | Qwen3 / Qwen3.5 / Gemma4 | chunked prefill batching |

### 6.2 量化与算子

| commit | 改动 |
|---|---|
| `#40` `43cbe51` | 去除 `.h` 依赖，把 IQ 表 inline 为 Rust const |
| `#72` `2d5495f` | 完整 AVX2 量化 + patch reduction paths |
| `4557ae3` | RoPE 函数全模型切到 inplace 变体 |

### 6.3 异构后端（§7）

---

## 7. 异构后端基线

### 7.1 Vulkan（2026-09-01..18，feature `--features vulkan --gpu`）

| 模型 | 量化 | 状态 | 入口 |
|---|---|---|---|
| Qwen3 dense | Q8_0 / Q4_0 / Q4_1 / Q4_K / Q6_K / F16 | ✅ 完整 token Vulkan 执行 | `src/vulkan/ops.rs` + `src/vulkan/qwen3.rs` |
| Qwen3.5 dense + recurrent + SSM | BF16 | ✅ | `src/vulkan/qwen35.rs` |

PR / commit：
- `#44` `621c622` — Vulkan Qwen3 + Qwen3.5 推理
- `#54` `e56cbfe` — MiniCPM 适配 + Qwen3.5 Vulkan 通路
- `#57` `fffb36d` — Qwen3.5 Vulkan Q4/Q8 支持
- `#60` `637da9e` — Vulkan F32 matmul 支持
- `#66` `e88b251` — Vulkan CI server 二进制修复

**架构特征**（与 llama.cpp 一致的硬件要求底线）：
- 不要求 `storageBuffer16BitAccess`；shader 从 `uint` storage buffer 解包权重并复现 ARM64 FP16 累加/归约顺序。
- 不要求 `shaderInt64` / 整数点积；可用时选 dp4a，否则 baseline pipeline。
- 每次 GPU 调用有可配置超时（`RUST_GPU_TIMEOUT_MS` 默认 5 s；fence 等待内层 60 s）。
- **回退策略**：Vulkan token 失败时从上一个已提交 KV 状态在 CPU 重算；不符合资格的模型直接 CPU，不静默混用。

**Q5_K 当前状态**：只完成合成 kernel parity，未纳入端到端模型支持矩阵。
**2026-12-01 更正**：Q5_K 的 kernel parity 现在是**逐位**的（不只是容差），而且
不再按架构分叉 —— CPU 侧的 AVX2 与 NEON 内核实现同一套「规范顺序」
（`src/ops/quant/kquant_i32_first.rs`），Vulkan shader 收敛成**一份**、与本机
CPU 逐位一致。详见 `src/ops/quant/kquant_i32_first.rs` 与 git history 里的 Q4_K 记录。

详见 [`VULKAN.md`](VULKAN.md)（含设计取舍与历史硬件矩阵；2026-09 的
`VULKAN_INFERENCE_{DESIGN,PLAN}.md` 已被其吸收并删除）。

### 7.2 wgpu（`--features wgpu`，实验性）

`src/wgpu.rs` 是 wgpu 后端根模块；当前覆盖率低于 Vulkan，主要作为未来 CUDA / Metal 移植的中间层。

### 7.3 OpenBLAS 条件编译（`f702c87`）

历史加入；当前 `Cargo.toml` 中 `features` 仍可启用。**注意**：与 HETEROGENEOUS_COMPUTE.md "标量为底" 原则存在张力——OpenBLAS 接入会绕过自研 SIMD 路径，必须逐 dtype parity test 才能放心接入。新模型接入不推荐默认打开。

---

## 8. 未达成门禁 / 下一批目标

### 8.1 显式门禁清单

| 门禁 | 当前状态 | 阻塞点 |
|---|---|---|
| **CPU 后端稳定 ≥ llama.cpp（10% 内）** | ❌ 未稳定（§5.2 多批差异 ±30%） | 测量环境波动；未做调度器 profiling |
| **Vulkan Q5_K 端到端** | ❌ 仅合成 parity | `src/ops/quant/avx2_k.rs` AVX2 实现已就绪。**2026-12-01 更正**：原写的「Vulkan shader 未对齐」已过时 —— Q5_K 的 shader 现在与 CPU 内核**逐位一致**（`vulkan::matmul_iq::gpu_cpu_parity::q5_k_tiled_gpu_matches_cpu_bitwise`），且 CPU 侧的 AVX2 与 NEON 两个内核实现同一套「规范顺序」（`src/ops/quant/kquant_i32_first.rs`），shader 只有一份。剩下的门禁是**端到端模型**验收（真模型 + 全部 shape 的 logits 比对），不是 kernel 对齐 |
| **Logits 输出投影优化**（V·151936，~23% decode 时间） | ❌ 未实现 | memory-bound；候选：分块、fuse to 采样 |
| **FFN 整体融合**（gate+up+silu+quant+down） | ⚠️ 部分（`fuse_vstack`） | 进一步融合需要 persistent workers（§2.3 已废弃） |
| **Q2_K / Q3_K 全 SIMD 加速**（4.9 t/s → 30+ t/s） | ✅ 2026-11-21 完成：AVX2 按 llama.cpp 结构重写，Q2_K gen 65 t/s、Q3_K_M 59 t/s（kernel 级 7.5× / 2.75× vs scalar） | 剩余：aarch64 NEON 路径仍 scalar |
| **chunked prefill 推广到所有 trunk** | ⚠️ Qwen3 / Qwen3.5 / Gemma4 已支持（`#68`） | llama / lfm2 / lfm25 / lfm2moe / spark / breeze / nemotron_h 未适配 |
| **dotprod/i8mm 内核**（ARM64） | ❌ 仅 NEON baseline | 需要 ASM 手写或 `std::arch::aarch64::*` 内建 |
| **权重重排**（whisper.cpp-style repack） | ❌ 未实现 | 对 Q4_K / Q6_K 大权重 matmul 提升明显 |

### 8.2 下一批目标（按预期收益排序）

1. **稳定 CPU 门禁**：先做测量环境 profiling（关闭 TurboBoost、统一 governor、5 批以上），得到稳定中位数后再启动内核工作。
2. **Logits 优化**：候选路径 (a) fuse logits matmul 到 sample 阶段（避免完整 151936 行写出），(b) `--top-k=1` 早出（greedy 不需完整排序）。
3. **Vulkan Q5_K 端到端**：shader 与 CPU 的**逐位**对齐已完成（2026-12-01），剩下的是端到端模型验收矩阵 —— 真模型、全部 shape、logits 逐位比对。
4. **ARM64 dotprod / i8mm 内核**：Q4_0/Q8_0/Q4_K 全部走 i8mm 路径，预期 NEON 性能再提升 30-50%。
5. **chunked prefill 跨模型推广**：先 lfm2（shortconv），再 llama / spark。
6. **dreamx CUDA oracle**：当前 DreamX-Creator 仅 CPU，已通过 `tools/oracle/dreamx/dreamx_oracle_trace.py` 拿到上游 trace（commit `215d4cd7fbed7e161ab508ae1f85a8fee0536f62`），需要 GPU parity。

### 8.3 不建议重做的方向

- §2 列出的 4 个已废弃方向（OnceLock、合并 compute、Persistent workers、select_nth_unstable_by）
- `vec_dot_q8_0_q8_0` VNNI 重新实现：当前 AVX2 + `_mm256_sign + _mm256_maddubs_epi16` 已达标

---

## 9. 工具与门禁

| 工具 | 路径 | 用途 |
|---|---|---|
| `cargo bench` / `cargo run --release --bin micro_bench` | `src/bin/micro_bench.rs` | 单算子 / 模型微基准 |
| `scripts/ci-suite.sh` | `scripts/ci-suite.sh` | 全量**单元**套件（lib + bin 目标）+ 逐测试重试（CI 的 `suite` job 与 Lavapipe 步骤） |
| `scripts/ci-integration-suite.sh` | `scripts/ci-integration-suite.sh` | 191 个**无权重可跑**的集成测试（CI 的 `integration` job） |
| `scripts/ci-python-suite.sh` | `scripts/ci-python-suite.sh` | **没被任何 job 跑过**的 `tools/` Python 测试：52 个 converter 文件 + 2 个相对导入的 oracle 目录（pytest）+ 26 个 oracle 目录（unittest discover）（CI 的 `python` job） |
| `scripts/ci-examples-suite.sh` | `scripts/ci-examples-suite.sh` | 4 个 example 里的 **15 条测试**（`cargo test` 不跑 example 的测试）+ 清单对树的自查（CI 的 `vulkan` job） |
| `scripts/ci-aarch64-suite.sh` | `scripts/ci-aarch64-suite.sh` | **只在 aarch64 上存在的测试**在 QEMU 下跑（11 个模块 / 44 条，其中 25 条原先一次没跑过）+ 清单对树的自查（CI 的 `aarch64` job） |
| `scripts/aarch64_only_tests.py` | `scripts/aarch64_only_tests.py` | 列出「只在 aarch64 上存在」的测试模块（上表的自查用） |
| `parity_trace` feature | `src/parity_trace.rs` | SIMD/GPU vs scalar 运行时对照 |
| `tests/quantized_inference.rs` | `tests/quantized_inference.rs` | 量化 dtype E2E 推理门禁 |
| `tests/{qwen35,gemma4,nemotron_h,z_image,qwen_drive_vlm,...}_reference.rs` | `tests/` | 跨模型 Oracle 对齐 |
| `tools/oracle/qwen_drive/` / `tools/converter/neohorse/` / `tools/oracle/dreamx/` | `tools/` | 各模型上游 Oracle trace 工具 |
| `cargo build --release --features vulkan` | — | Vulkan 后端编译 |
| `LD_LIBRARY_PATH=references/llama.cpp/build/bin/Release references/llama.cpp/build/bin/Release/llama-cli.exe` | Windows pinned | llama.cpp Oracle 验证 |

构建参数：`cargo build --release`（`opt-level=3`, `lto=fat`, `codegen-units=1`）。

### 9.1 全量回归的判定规则

`scripts/ci-suite.sh` 跑全量单元套件（CI 的 `suite` job 与 `vulkan` job 的
Lavapipe 步骤都用它）：套件是 **lib + bin** 两个目标——`src/main.rs` 自带的
CLI 分发单测（架构白名单、模式路由）只在 `--bins` 下才跑得到，
`cargo test --lib` 的门禁覆盖不到它。

**触发**：CI 不是无条件触发的。`on:` 上挂了 `paths-ignore: ['**.md',
'.agents/**', 'LICENSE']`（**没有任何 job 读**的文件），`concurrency` 按 PR 号
分组且 PR 的运行 `cancel-in-progress`（再推一次就把上一次作废）。一次全量跑
≈ **40 runner-minutes**（7 个 job），这三笔浪费的量与修法见
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) 的 §4.20。先跑一次，失败时把 libtest 的 `failures:` 名单逐个隔离
复跑——隔离跑过 = flaky（警告，不挡合并），连续两次都失败 = 报错并让 job 失败；
套件崩在 summary 之后（名单为空）直接判失败，不当 flaky。

**本地判定回归时同理**：单轮全量回归**不作为**结论，至少 3 轮、失败集合稳定
才可下判断。满负载下的偶发失败是真实存在的（见
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §4.25 —— 那条记的是 TODO-026 的根因：
**进程级的 GPU 请求**让邻居一开 GPU，CPU 逐位平价测试就被带到设备上；同一条也记着
**另一半至今没有解释**），一轮的结果既可能是回归，也可能是 flaky 抵消了回归——
两种情况在单轮里长得一模一样。

### 9.2 结论要写「需要谁复核」

**代码级工作照做，但凡结论依赖本机之外的环境（独显、aarch64 真机、上游仓库、
当年的机器、还没加上的 CI 配置），就必须把它标出来** —— 写法是一条可 grep 的
`**需要复核**` 块，写清三件事：

1. **哪条结论**（不是泛泛地说「待验证」，而是指出具体那句断言）；
2. **在什么环境 / 由谁复核**（哪台机器、哪块设备、哪个上游仓库、哪个 CI 配置）；
3. **怎么复核**（具体命令或动作）。

理由不是谦虚，是**本机测不到的东西容易被写成结论**：§4.25 的第一版就把「设备路径
可达」写成了「结果必然不等」，而随后的实测把它**否证**了 —— 那条 fixture 被刻意做成
可精确表示，设备与 CPU 逐位相同。⇒ **写「根因」之前，先把那条链的最后一环测出来**；
测不出来的，就写「测不出来」并标出**需要谁来测**。

范例（[`TODO.md`](TODO.md) 的 TODO-026 条目、§4.25、§4.26 各有一段）：

> **需要复核**：
> - **需要在有独显的机器上复核 `dots::vocoder::tests::q8_convolution_…` 那次失败** ——
>   本机（无独显）与 CI（lavapipe）都复现不出来；当年的环境是 48 核 + NVIDIA Ada Lovelace 架构机器。
>   复核方式：在那台机器上对未改动的提交连跑 ≥ 10 轮，逐轮记录失败集合。
> - **需要对照上游 `infer_auk.py` 复核那个 `-1.0`** —— 本机没有上游源码可对照。

### 9.3 守卫要满足的四条

仓库里已经有好几道守卫（`Default` 的编译期 doctest、`Default` 的基线漂移检查、
GPU 策略的线程作用域检查）。它们能真的拦人，靠的是四条：

1. **放在能真正失败的那一层** —— 守卫要挂在「错了会被看见」的地方。
   §4.26 的 `compile_fail` doctest：那条事实是**编译期**的，守卫也必须是编译期的。
2. **真被 CI 跑** —— doctest 是另一个 target，`cargo test --lib` 跑不到它；
   `scripts/default_audit.py --check` 挂在 `Rustfmt` job 上，而不是「谁想起来跑」。
3. **与 build profile 无关** —— `debug_assert!` 在 `debug-assertions` 关闭的构建里
   **不存在**。仓库跑真实权重用的 profile 是 `release-fast`（`debug-assertions = false`）
   ⇒ 写在 `debug_assert!` 里的守卫在**那一档**等于没有 ⇒ 能藏住静默错误的也正是
   那一档。要恒定编译，就用 `cfg(test)` / `cfg(feature = ...)` 这类**与 profile 无关**的
   条件，并把拒绝写成**函数调用 + `panic!`**，而不是断言宏。
4. **要有负对照** —— 「守卫会不会一直绿」要自己验一次：把违规改回去，看它是否真的红。
   §4.26 的负对照是塞一个假的 `Default`；§4.28 的负对照是把守卫降级回
   `debug_assert!`，在 `release-fast` 下看它是否真的不再拦人。

---

## 10. 关联文档

- [`ARCHITECTURE.md`](ARCHITECTURE.md) §2 法则三（静态 enum 派发）、§8 ComputePool + rayon 双池、§9 已落地/未完成
- [`SUPPORTED_MODELS.md`](SUPPORTED_MODELS.md) — 每个具体型号的"已验证格式 + Oracle + 限制"
- [`MODEL_ORGANIZATION.md`](MODEL_ORGANIZATION.md) — trunk + sibling 目录约定与依赖方向
- [`KV_CACHE_DESIGN.md`](KV_CACHE_DESIGN.md) — KV cache 共享条件 + 三种生命周期
- [`VULKAN.md`](VULKAN.md) — Vulkan 后端（含设计取舍；旧 DESIGN/PLAN 两文档已吸收删除）
- [`PARALLEL_MATMUL_SAFETY.md`](PARALLEL_MATMUL_SAFETY.md) — Issue 4（`compute_unchecked` 形式别名违规）
- [`HETEROGENEOUS_COMPUTE.md`](HETEROGENEOUS_COMPUTE.md) — "标量为底 + 后端注册表"
- [`LFM25_OPTIMIZATION.md`](LFM25_OPTIMIZATION.md) / [`LFM25_MOE_OPTIMIZATION.md`](LFM25_MOE_OPTIMIZATION.md) / [`ZIMAGE_OPTIMIZATION.md`](ZIMAGE_OPTIMIZATION.md) — 子模型/子方向专项
- [`TODO.md`](TODO.md) / [`ISSUE.md`](ISSUE.md) — 当前任务与开放问题
- [`REFACTOR_PLAN.md`](REFACTOR_PLAN.md) — 残余重构
