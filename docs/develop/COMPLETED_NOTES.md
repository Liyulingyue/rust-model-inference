# 已完成工作的沉淀（工程教训与决策记录）

> **本文档用途**：这里收的是**已经做完、结论不会再变**的东西——踩过的坑、定下来的
> 口径、验证过的配方。它们从 [`TODO.md`](TODO.md) 里移出来，是因为 TODO 只该留
> **还没做的事**；留在那里会让「待办」和「已归档的教训」混在一起，读者分不清
> 哪一条是要做的、哪一条是背景。
>
> **怎么用**：改代码前想知道「这条路的坑是什么」，来这里；想知道「还有什么没做」，
> 去 [`TODO.md`](TODO.md)。
>
> **完成时间**：2026-12-09（从 TODO.md 迁出）。迁出前的原文在 git history 里。

---

## 1. 浮点与量化口径

### 1.1 「逐位一致」指的是同一条舍入路径，不是同一台机器

两侧各走各的默认路径时，差异**不是**浮点精度问题，而是**舍入契约不同**：

| 环节 | 标量路径 | SIMD 路径 | 差 |
|---|---|---|---|
| `Q8_0` 激活量化 | `roundf`（tie 远离零） | nearest-even（tie 取偶） | 恰好落在 `.5` 的元素**差一个 quantum** |
| `Q4_K` / `Q6_K` 之类 K-quant | 顺序累加（两次舍入） | FMA + 树形归约（一次舍入） | ~1 ULP |

⇒ **逐位对齐必须两侧都走标量**：oracle 侧用全标量构建（见
[`REFERENCE_IMPLEMENTATIONS.md`](REFERENCE_IMPLEMENTATIONS.md) 的「本地 checkout 约定」，
**`GGML_NATIVE=OFF` 不是标量**），仓库侧带 `RMI_SCALAR=1`。

守卫测试
`ops::quant::q8_0::tests::q8_0_scalar_and_simd_differ_by_one_quantum_on_the_odd_ties`
把这个差钉住。**不要**把两侧统一成一种舍入——那会与 ggml 的 SIMD kernel 不再逐位
一致（ggml 自己就是两种：`quantize_row_q8_0_ref` 用 `roundf`，SIMD 版用 nearest 指令）。

AVX2 的 FMA 单次舍入与标量的两次舍入之差属于**性能与精度的取舍**，不在逐位契约内。
实测权衡：同一 prompt 下 AVX2 输出 `"2"`（25.1 t/s）、标量输出 `"2."`（2.0 t/s）——
两者都合理，AVX2 快 12.5×。要把 AVX2 拉到逐位一致就得拆掉 FMA 和树形归约，吞吐掉一个
数量级 ⇒ **不建议改**。

### 1.2 MoE 专家权重归一化必须像 `ggml_sum_rows` 那样在 f64 里累加

归一化用的 sum 若在 f32 里累加，专家权重会差 2 ULP，**近平局处直接换专家**。

| trunk | 我们的累加 | 参考实现 | 参考的累加 | 结论 |
|---|---|---|---|---|
| lfm2moe / qwen35(qwen35moe) / nemotron_h / mellum | f64 | ggml | f64 | ✓ |
| **gemma4** | ~~f32~~ → **f64** | **llama.cpp** | f64 | **偏差，已修** |
| qwen3moe / qwen3vlmoe | f32 | 官方 PyTorch | f32 | 与参考一致 |
| edge0 | f32 | 仓库自写的 C/Python 标量参考 | f32 | 与参考一致 |

依据：ggml 的 `ggml_vec_soft_max_f32`（`ggml_float sumf`）与 `ggml_sum_rows`
（`ggml_float sum`）都在 **f64** 里累加，末尾 `*s = (float)sum` 收窄成 f32，**没有
SIMD 分支**；llama.cpp 的通用 MoE 路径（`llama-graph.cpp`：`ggml_soft_max` →
`ggml_sum_rows`）就是这个口径，所以 gemma4 的 oracle 参考是 **f64**。

**并且 f64 本身也是更准的那个**：f32 累加会把小于运行和 ULP 的项直接丢掉。

gemma4 的修法：归一化抽成 `normalize_expert_weights`，按 `ggml_sum_rows` 的口径
（f64 累加 → 收窄 f32 → clamp 2^-14 → f32 除法），并加契约测试
`expert_weight_normalization_sums_in_f64`（用「小于运行和 ULP 的小项」构造两种口径
必然分歧的输入）。

**留下的缺口**：`tools/oracle/qwen3/pytorch_qwen3.py` 是稠密模型的脚本，**完全没覆盖
MoE 路径** ⇒ qwen3moe / qwen3vlmoe 的 router 归一化与专家选择**没有任何数值对照**。

### 1.3 Q8_K 激活量化器：两份实现必须共用一份 block 数学

`quantize_row_q8_k_scalar_into`（标量）与 `quantize_row_q8_k_ggml_into`（ggml 的
**有符号**契约，ERNIE 在用）是同一契约的两份实现，契约差异已修（2026-10-15），但
两份实现仍会各自漂移。

**收敛做法**（2026-12-08）：抽出 `quantize_q8_k_block_signed`（ggml 的有符号契约：
`iscale = -127 / max_signed`、ties-to-even、`d = 1 / iscale`）作为**唯一实现**——
两条入口都调它 ⇒ 重复的 block 数学删掉约 35 行，两份实现不可能再各自漂移。
**行为不变**：AVX2 那条 SIMD 路径仍是独立实现（它是性能路径），由
`avx2_quantizer_matches_scalar_bitwise` 守住逐位一致。

两条守卫：`aligned_and_tail_paths_agree_bitwise`（两条入口逐位相同）、
`the_partial_block_equals_the_explicitly_zero_padded_block`（尾部补零不变式——
以前补零逻辑写在两份 block 数学里，现在只归尾部路径所有）。

### 1.4 K-quant 的「规范顺序」：每个格式定一份，CPU 内核与 GPU shader 都对着它

Q2_K / Q3_K / Q6_K 各定一份「规范顺序」，CPU 内核与 GPU row shader 全部对齐，
Q6_K 的 `push[14]` 可移植模式删除（shader 只剩单一路径，网格从 8 行/WG 改
16 行/WG = 4 lane/行）：

| 格式 | 规范顺序（事实来源） | 平台无关参考 | x86 AVX2 内核 | GPU row shader |
|---|---|---|---|---|
| Q2_K | 标量内核 `vec_dot_q2k_q8k_scalar` | 标量即参考 | 重写为标量顺序（逐位 = 标量） | 重写为标量顺序 |
| Q3_K | 标量内核 `vec_dot_q3k_q8k_scalar` | 标量即参考 | 重写为标量顺序（逐位 = 标量） | 重写为标量顺序 |
| Q6_K | NEON dotprod 内核 `vec_dot_q6k_q8k_neon` | `kquant_i32_first::vec_dot_q6k_q8k_i32_first` | 重写为 i32-first 4-lane（逐位 = 参考） | 重写为 4-lane 单一路径 |

「标量顺序」的浮点尾部（差 1 ULP 的根源，整数部分本来就精确）：`d_total` 一次舍入乘；
8 次顺序**不融合**的 `total += d_total*float(aux32[l])`；Q2_K 的 min 修正
`total -= dmin*q8_scale*float(sumi)`（左结合两次乘，dmin 不预乘、不取负）。

**aarch64 由构造保证**：Q2_K/Q3_K 的 CPU 派发只有「AVX2（= 标量顺序）或标量」两条路，
没有 NEON 变体；Q6_K 的 dotprod NEON 内核就是规范顺序本身。

### 1.5 F32 权重的字节序防线必须是编译期分支

`src/ops/kernel/f32/mod.rs` 的 `from_le_bytes` 用 `cfg!(target_endian = "little")`
决定是否把 GGUF 字节重解释成 `&[f32]`；而 `bytemuck::try_cast_slice` **只校验长度和
对齐、不看字节序** ⇒ 那个 `cfg!` 是**唯一**的字节序防线，被重构误删后 BE 平台会
**静默**产出字节序颠倒的浮点数（不崩溃、只是数值全错，且只有 BE 机器能暴露）。

**修法**（2026-12-06）：拆成 `#[cfg(target_endian = "little")]`（借用）与
`#[cfg(target_endian = "big")]`（恒拷贝）两份实现，**BE 上删掉分支会编译失败**。
`load_weight_any` 拒绝未 4 字节对齐的 F32；`load_static_weight` 只在借用路径要求
对齐，非借用路径解码成 owned `QuantizedTensor::F32`，不再依赖 source 生命周期。

### 1.6 F32 内核应当「永远借字节」，与 F16/BF16 同构

`F32Kernel` 曾是全仓唯一带 `Cow` 的权重类型，而 `F16Weight` / `BF16Weight` /
`F16Kernel` / `BF16Kernel` 全都是 `weight: &'a [u8]`——**永远只借**。

**2026-12-06 完成（Cow 版）**：`F32Kernel` 改为 `Cow<'a, [u8]>`，f32 的 `Cow` 已删除；
`QuantizedTensor::from_bytes(F32)` 走新的 `F32Bytes` 借用变体，GGUF 路径零拷贝；
scalar/ggml/AVX2-Q8/NEON/NEON-Q8 全部改成 `&[u8]`，SIMD 只在 little-endian 编译，
BE 回落 scalar。`f32_slice` 在对齐 LE 上仍零拷贝，否则一次性解码到 `OnceLock`。

**踩过的坑**（bytes-only 那轮）：`load_static_weight` 的非借用 F32 路径也借了 source
字节（`transmute` 成 `&'static`），source drop 后仍在使用 ⇒ 被
`core::loader::tests::static_f32_weight_borrows_aligned_source_and_preserves_matmul`
抓到。现在非借用路径解码成 owned `QuantizedTensor::F32`，借用路径保留零拷贝与对齐检查。

**连带结案**（#309，`b22bf0a5`）：Vela3 的 F32 权重路径原先每次投影都整份拷贝 ——
`tensor.rs` 的 `linear()` / `linear_lora()` 走 `QuantizedTensor::from_bytes`，而 F32
变体当时会 `collect()` 成 `Vec<f32>`，`d3.rs` 的 `project()` 每层每投影调一次 ⇒ F32
诊断变体（`vela3-d3-lite-f32` 等）反复拷贝整份权重。`from_bytes` 改成返回借字节的
`F32Bytes` 之后，这条路径也一并没了。`F32 { data: Vec<f32> }` 只留给"运行时构造
矩阵"的调用方。

### 1.7 Breeze 的 Q8_0 没有 ground truth，只能接受 ≤ 1 ULP 的漂移

BF16 / F16 / F32 的 bit-exact 是硬约束；Q8_0 没有 ground truth（量化本身有损），
后续每次 SIMD 改动会再次漂移 —— **只要 ≤ 1 ULP 就接受，记录新 baseline**。
v3 baseline `b051f3c1...` / 29 frames 已选定，见
[`tools/converter/README.md`](../../tools/converter/README.md) 的「breeze 量化支持现状」。

Q4_0 则**不可用**（128 frames vs BF16 59 frames = 117% 偏差）⇒ 路线不是「再换一种
4-bit 格式」，而是 **per-tensor 混合精度**：embedding / lm_head / codebook 保留 BF16
或 Q8_0，hidden-attn / mlp 主矩阵走 Q4_0 或 Q4_K。

### 1.8 听感与数值精度的张力：BF16 比特等价但 F16 听感更「干净」

Breeze TTS 2 在 BF16 / F16 / F32 下比特级输出一致（BF16 ↔ F32 md5 `c19502ff...`），
但**听感上 F16 更合理**（F16 md5 `4dd19b6d...`）。

数学上 BF16 = F32（高 16 位），两者 bit-exact 等价是数学正确；F16 与它们差异是
mantissa 精度 + exponent bias 不同。这是**听感 vs 数值精度**的张力：Breeze 上游训练
/ 参考实现大概率用 BF16 模拟精度，F16 路径数学上不对但听感更「干净」—— 根因要在
BF16 / F32 路径上找。

### 1.9 「共享核」与「模型自己的核」逐位相同的前提是**舍入结构**相同

两个 kernel 想逐位相同，光看 GLSL 源码不够 —— 要看**编译出来的 SPIR-V**。
PiVo 的 `pivo_linear.comp` 写的是 `sum += value * weight`，编出来是
`OpFMul` + `OpFAdd`（两次舍入）；共享的 `float_matmul_tiled.comp` 写的是
`fma(w, x, acc)`，编出来是 `OpExtInst Fma`（一次舍入）；
`float_matmul_small.comp` 除了 FMA 还多一次 32 lane 的树形归约
（`OpFAdd` 逐层折半），求和的**顺序**也变了。

⇒ **换用共享核就不可能与原核逐位相同**，除非原核也恰好是 FMA 且同样顺序。
判断办法：`spirv-dis shaders/bin/<name>.spv | grep -E 'OpFMul|OpFAdd|Fma'`。
这决定了一条性能改动能不能保住「设备与宿主帧数一致」这种硬门禁：
PiVo 的帧时长舍入余量只有 0.0024 帧，换核就是把门禁架在 ULP 上。

### 1.10 `f32_at` 逐字节取值在 LE 上**没有**被折回一次 32 位读取

`f32_at` 逐元素走 `f32::from_le_bytes`；LE 上编译器**应该**把它降成 unaligned load，
但实测没有。microbench（`ops::kernel::f32::microbench`，2048×2048 权重、单行、
release-fast）：

| 路径 | 改前 | 改后 |
|---|---|---|
| 逐字节读 | 5.065 ms（3.3 GB/s） | 2.093 ms（8.0 GB/s） |
| scalar 端到端 | 7.673 ms | 2.759 ms |
| ggml 端到端 | 7.971 ms | 1.954 ms（比切片参考还快，因为它用 FMA） |
| `&[f32]` 切片参考 | 2.360 ms（7.1 GB/s） | 2.891 ms |

⇒ 改前 scalar/ggml 两条路径比切片参考**慢 2.7–2.8 倍**（正是没有 AVX2 的主机与
oracle 对拍要用的那两条）。

**修法**：`f32_at` 改成用 `u32::from_le_bytes` 取字再 `f32::from_bits` 重解释
（与 `f32::from_le_bytes` **逐位同值**，只是少四次边界检查与四次字节取指）。
**BE 上语义不变**（`u32::from_le_bytes` 在 BE 上做字节交换）。

### 1.11 与 llama.cpp 逐位一致不是免费的：得逐个算子对齐**舍入路径**，而且值不值得要单独算账

Jina v5 Omni 的音频塔（`qwen2.5o` 投影，32 层 transformer）在 2026-12-10 试过与
llama.cpp `b96806d` **逐位相同**（750 × 1024 = 768,000 个投影 F32 原始位全同）。
**过程中每一个「看起来无所谓」的舍入选择都会放大成 1e-3 的相对误差**，因为 32 层
会把 1 ULP 的层归一化差放大两个数量级。逐个算子的账：

| 算子 | 与 llama.cpp 一致的细节 | 差 1 ULP 的后果 | 这一条**是**行为修复还是对齐 |
|---|---|---|---|
| mel 取帧 | **Whisper 预处理器**：起点反射 `n_fft/2`，尾部补 **30 s 静音**，帧数 = `(N+480000)/160+1`，归一化用**整段**的最大值，按 3000 帧切块 | 尾块整段错（不是末位差） | **行为修复**：仓库原本用 qwen3a 那套，尾块是「复制最后一帧」，投影 5.53 vs 2.46，相关 0.46 |
| mel 前端（hann / 滤波器组） | `0.5*(1-cosf(2πi/400))` 的 f32 乘法、`m/lin_slope` 而不是 `m*(200/3)`、`mel_pts[i] = m_hi*(i/(n+1))` 的括号位置 | 滤波器权重差 1 ULP ⇒ 整条 mel 差 1e-7 | 对齐 |
| mel FFT | **不许用 FMA**（`mul_add` → 分离的乘加）、蝶形的加法顺序、`sin/cos` 表用同一个 `sinf/cosf` | FFT 差 1 ULP ⇒ mel 差 1e-7 | 对齐，而且**更慢**（融合乘加少一条指令） |
| mel 滤波器求和 | 4 个乘积先在 f32 里相加，再加到 f64 累加器 | 静音帧的 `-7.2247` 对不上 | 对齐 |
| 层归一化 | 均值 = **f32 化后的和**再在 **f32** 里除以 n；方差走 `ggml_vec_cvar_f32` 的 **f32 树形**归约 | 层归一化差 5e-7 ⇒ 32 层后投影差 1e-3 | 对齐，而且方差那条**更不准**（仓库的 f64 promote 才是更准的） |
| F16 投影 | 激活先舍入到 F16，乘积按 `ggml_vec_dot_f16` 的顺序累加 | Q/K/V 差 1.8e-6 ⇒ 注意力差 1.3e-4 | 对齐 |
| 注意力点积 | `ggml_vec_dot_f32` 的四累加器 AVX2 顺序 | 同上 | 对齐 |

**账算完之后结论是：不值得。** 全部纯对齐项一起上，投影与 llama.cpp 的关系是
**余弦 0.9999987、相对 L2 1.6e-3**；再把整条 e2e 管线跑完（`--embedding --audio`，
1024 维最终 embedding，拿「对齐版」当 llama.cpp 一侧），**余弦 0.999943、相对 L2
1.07e-2** —— LLM 把 soft token 的偏差放大了约 7 倍，但余弦 0.99994 在检索里仍然是
同一个向量。而对齐要付 mel 里少一次 FMA 融合（30 s 音频的 mel 146.55 ms 对 145.93 ms，
整条音频塔 88.55 s ⇒ **0.0007%**）加上一个更不准的方差归约。

**「真的裂变」长什么样**：修 mel 预处理器之前（尾块用「复制最后一帧」而不是静音）的
同一条 e2e 管线，余弦是 **0.511** —— 几乎是另一个方向的向量。0.99994 与 0.511 之间
的差距，就是「与参考对齐」与「与参考对错了」之间的差距。

按 [`GGML_PARITY_BOUNDARY.md`](GGML_PARITY_BOUNDARY.md) 的原则——**不对齐没有产生
问题就不该对齐，不管模型是否声明对齐 ggml**——音频塔保留仓库自己的算术，**逐位一致
不是它的判据**，判据改成误差预算（相对 L2 ≤ 5e-3、余弦 ≥ 0.9999，实测 1.6e-3 /
0.9999987）。

**留下的**：mel 取帧那一处行为修复，以及两个 opt-in 的 ggml 入口
（`ops::sum_sq_centered_f32_ggml`、`F16Kernel::forward_prepared_ggml`），后者留给
对拍与诊断用。

**顺带一条方法论**：位级一致**不是**「把公式抄对」就够了，而是**把每一步的中间精度
抄对**——但抄对了也只是**另一种**算术，要不要抄是另一个问题。

> **ISA 依赖**：llama.cpp 的归约顺序随编译目标变（AVX2 / SSE2 / NEON 各一套），
> 所以 oracle 必须与仓库的**运行时派发**用同一套 ISA——x86-64 上就是**别关
> `GGML_NATIVE`**。这与 BERT 家族那个**标量** oracle 的要求正好相反
> （见 [`tools/oracle/jina_bert_v2/README.md`](../../tools/oracle/jina_bert_v2/README.md)）。

### 1.12 Jina 音频塔：两条都不追，判据落在效果上

Jina v5 Omni 的音频塔这一轮，两条都**不去追**：

- **官方实现**（jina 的 HF `WhisperFeatureExtractor` + `WhisperEncoder`）没跑。按
  `GGML_PARITY_BOUNDARY.md` 的权威顺序它排第一，但本仓库对 Jina v5 Omni 声明的参考
  就是 `llama.cpp @ b96806d`（`docs/MODEL_LIST.md`），而且**效果已经对了**：e2e 最终
  embedding 与 llama.cpp 一侧余弦 0.99994（§1.11）。为了换一个更"权威"的数字去拉
  官方权重 + torch，投入与收益不成比例 —— 与 §2.4 撤销 Qwen3 那条计划是同一个判断。
- **llama.cpp 的逐位一致**也没追（§1.11 的账）：对齐要付 mel 少一次 FMA 融合与一个
  更不准的方差归约，行为收益是 0。

**判据落在效果上**：音频编码器相对 L2 ≤ 5e-3、余弦 ≥ 0.9999（实测 1.6e-3 /
0.9999987），e2e 最终 embedding 与 llama.cpp 一侧余弦 0.99994。

### 1.13 转写 ggml 的 `fma` 时，Rust 的 `mul_add` 和 ACLE 的 `fma` 参数顺序是**反的**

`ggml_v_expf` 的 ACLE 写法是 `fma(a, b, c)` = `a + b * c`，而 Rust 的
`a.mul_add(b, c)` = `a * b + c`。**照抄 ggml 的表达式而不换算参数顺序，整条多项式
就反了。**

`exp_ggml_scalar` 的第一版就是这么错的：`z = R * x + LOG2E`（应该是
`x * log2(e) + R`），四个多项式项也整体反了 ⇒ `silu_ggml` 在 x86 上**把激活整个
跳过**（conv/gate 的输出差 23% / 18%）。修法是每一处都写成 `b.mul_add(c, a)`，
并把这一条钉在函数注释里（PR #306，`d6a46996`）。

**为什么值得单列**：这个错**不会**表现为"精度差一点"，而是表现为"某一层算错了"——
在 x86 上（AVX2 路径与标量路径分叉）只有一部分机器受影响，很容易被当成数值噪声
放过。**教训**：从 C/ACLE 往 Rust 转写任何 `fma` 时，先把参数顺序换算成
`a + b*c` 的形式再写，并准备一个"激活有没有被跳过"这种**结构性**检查，而不是只看
误差大小。

### 1.14 FMA 把**两次舍入**并成了一次 ⇒ 逐位对齐前先数清舍入点

K-quant 的成对内核（pairs，把两个激活字节打包成 `x + 65536·y`、用一次 multiply-add
取两个整数点积）最初**不逐位**等于每 slot 那个 kernel：设备投影只能按数值容差验收。

**根因**：FMA 把两次舍入并成了一次。每 slot 那个 kernel 的顺序是

```text
factor         = q8_scale * q4_scale                        （舍入）
main_term      = factor * float(main_dot)                   （舍入）
minimum_term   = (-q4_min * q8_scale) * float(min_dot)      （两次舍入）
block_total    = block_total + minimum_term                 （舍入）
block_total    = block_total + main_term                    （舍入）
```

而 pairs 那条是 `fma(factors.x * scale, vec2(main_sum), total)` —— 因子与整数和的乘积
**和加上总额**合成了一次舍入 ⇒ 少一次 ⇒ 末位不同。

**修法**是把 FMA 拆回两次舍入，并且**用 `precise` 钉住**：

```glsl
precise vec2 minimum_factor = -factors.y * scale;
precise vec2 minimum_term = minimum_factor * vec2(minimum);
total = total + minimum_term;
precise vec2 factor = factors.x * scale;
precise vec2 main_term = factor * vec2(main_sum);
total = total + main_term;
```

`precise` 是关键：不加它，glslang 会把 `a + b * c` **又**收成一次 FMA
（仓库里 `attention_values_f32.comp` 的注释早就记着这一条）。

**实测**（RTX 3060 Ti，设备上的对拍，三个格式 × 17 专家 × 16 slot × 39 列）：
Q4_K 修之前 **707 / 1872** 个值不同（最大的差 7.8e-3）、Q5_K **27 / 1872**、
Q6_K 本来就逐位 ⇒ 修之后**三个格式全是 0**。

⇒ **教训**：**「逐位相同」的第一道关不是「公式抄对」，是「舍入点数目一致」**。
想与某条既有路径逐位对齐时，先把那条路径的**每一处舍入**列出来（哪一步是
`a*b`、哪一步是 `a*b+c`、哪一步是「乘完再单独加」），再照着列一遍自己的；
少一次舍入就是末位不同，而末位不同会被 §3.20 那条「反量化路径要和点积路径对拍」
这类放大成整层的差。⇒ 反过来，**新增一条共享路径时，规格要写「按什么顺序做」，
不只写「算什么」**。

**也钉住了**：pairs 的 F32 顺序进了 parity 模块的表（`PAIRS_STATEMENTS` 与
`PAIRS_MUTATIONS`），跟别的 kernel 一样：改动顺序会让那条 tie 变红。为此
`float_names` 认了向量类型（pairs 把两条 lane 放在一个 `vec2` 里，只认 `float`
的话根本看不见它的累加器）。

**关联**：`shaders/glsl/k_pairs.glsl`（F32 顺序）、
`src/vulkan/kquant_parity.rs`（`PAIRS_STATEMENTS`、`PAIRS_MUTATIONS`、`float_names`）。

### 1.15 Q8_0 的激活量化是**混沌敏感**的：1 ULP 就能翻一个 int8 字节

Q8_0 的音频塔上设备时，结论先写：**Q8_0 不能只靠「把误差压小」上设备**。

**机制**：Q8_0 的激活量化只有 **8 位有效位**，一个值只要动 **1 个 ULP**，就可能
跨过取整边界、把自己的字节改掉 1 ⇒ **改掉一个字节，它那一行的 896 个输出就
全都动 ~2e-4**，而下一层的量化再把它放大一轮。⇒ 「浮点权重那边 1e-6 的差无所谓」
这条推理在 int8 激活上**不成立**。

**逐层量出来的三处分叉**（把两边的中间量逐层对出来：残差流、q/k/v、attention
输出、投影、FFN 的 up/down）——每一处都要一份**逐字转写主机算法**的设备算子：

1. **LayerNorm**：主机的统计量是 **f64** 累加（`sum_f32` /
   `sum_sq_centered_f32`）再舍入到 f32，逆标准差是 `1.0 / (var + eps).sqrt()`；
   而 `layer_norm.comp` 用 **f32** 的 64 lane 树形归约加 `inversesqrt`（GLSL 允许
   它有 2 ULP 的误差）。差约 1e-6 相对误差 ⇒ **足以把一个字节翻过去**。修法：
   写一个逐字转写主机算法的 `layer_norm_exact.comp`（f64 累加 + 主机那个组序
   `((s0+s2)+(s1+s3)) + ((s4+s6)+(s5+s7))` + `1.0 / sqrt`，`precise` 挡住 FMA
   缩合），需要 `shaderFloat64`。
2. **GELU**：主机的 `gelu_erf` 用 libc 的 `erff`，设备的 `bias_gelu.comp` 用
   Abramowitz-Stegun 7.1.26 的近似 ⇒ 差约 5e-7，**足以在第 5 层把 `down` 那个
   投影的字节翻掉**（实测 13 行里翻了 1 行）。修法与 LayerNorm 不同：**不是**去
   转写 libc 的 `erff`（它**平台相关**：本机 Windows 的 UCRT 与 Linux 的 glibc
   有 **60%** 的输入差 1–4 ULP，转写就得一平台一份），而是**把主机那一侧也换成
   平台无关的**：`gelu_erf_exact` 用 23 项 Chebyshev 多项式在 f64 里算 `erf`
   （双精度误差 < 1e-12，舍入到 f32 就是**正确舍入**的值），设备的
   `bias_gelu_exact.comp` 逐字转写它（同样的 Clenshaw 递推、同样不缩合成 FMA）。
   ⇒ **顺带修掉一个跨平台隐患**：旧的主机 `erff` 平台相关 ⇒ **Q8_0 音频塔的嵌入
   在 Linux 与 Windows 之间本来就可能差几个百分点**（同样的 int8 字节翻转机制）。
3. **attention**：设备走 online softmax（边扫边改最大值与归一化因子），主机是
   物化后 softmax ⇒ 两套算法，差 2e-7~5e-7 ⇒ **足以翻 int8 字节**。修法是**把
   主机的注意力也变成平台无关、顺序无关的**，再逐字转写：
   * **分数的点积**：主机的 `dot_f32` 的归约顺序**跟着机器走**（x86-64 AVX2 是
     八路 FMA 累加器 + `hsum_ps` 的树，aarch64 NEON 是四个累加器，还有标量与
     ggml 的 f64 两种）⇒ 新的 `dot_f32_reference_order`（`src/ops/dot.rs`）把
     那个 AVX2 的树**写出来**，于是每一种架构都算出同一串 bit。
   * **softmax**：主机的 `softmax_inplace` 是 max → `(v-max).exp()` → f64 按 token
     顺序累加 → `1/sum` → 逐个乘；其中 `exp` 是 libc 的 `expf`，**同样平台相关**
     ⇒ 换成平台无关的 `exp_exact`（`src/ops/math/exp.rs`：f64 里的范围归约 +
     Taylor 多项式 + 一次舍入到 f32），设备的 `exp_exact.glsl` 逐字转写它。
   * **值的点积**：主机的 `dot_f32(column, scores, tokens)` 是**跨 token 的 AVX2
     树**（token 数可达 104，尾巴要按主机的顺序接在归约和之后）⇒ 另写了
     `attention_exact.comp`（一个 workgroup 负责一个 (head, query token)，分数行
     放在工作组内存里，softmax 的和按 token 顺序算，值再按同一个树跨 token 归约）。

**修完之后**（RTX 3060 Ti，104 个 token 的窗口）：

| 权重 | 设备与主机的音频嵌入（相对 L2） | 转写文本 |
| --- | --- | --- |
| **Q8_0**（0.6B 那族的 mmproj） | **0**（逐位相同）✓ | 逐字相同 ✓ |
| BF16（dots.scribe-mini 的 mmproj） | **7.8e-7** ✓ | 逐字相同 ✓ |

**`shaderFloat64` 是前提**：三份转写都要它。没有它的设备上，浮点权重退回快的
那一份（差约 1e-6，门过得去），而 **Q8_0 的塔留在主机上** —— 它的 int8 字节
正是 attention 的 softmax 决定的，online softmax 够翻一个字节 ⇒ 那条路没有契约
（`has_device_contract` 把 `exact` 也算进去）。

**剩下的那 7.8e-7**（浮点权重那边）是**权重本身**的归约顺序：F16/BF16 的乘积在
f32 里不精确，累加顺序看得出来。**Q8_0 反而是精确的那一个** —— int8 乘 int8 的
乘积与它们的和在 f32 里是精确的，设备的分块归约顺序看不出来。

⇒ **教训**：**「误差多大」与「误差会不会被放大」是两个问题**。判据取决于下游是
**浮点**还是**量化**的激活 ⇒ **量化激活的那条路，判据不是容差，是「会不会翻
字节」**，而翻字节的门槛比容差严得多。⇒ **推论**：设备端要复刻主机算法时，
**先把主机的算法本身变成平台无关、顺序无关的**（`gelu_erf_exact`、`exp_exact`、
`dot_f32_reference_order`），再逐字转写 —— 否则转写出来的是**某一个平台**的
算法，而主机的答案本身就在漂。

**关联**：`src/models/qwen3/asr/device.rs`（设备路径与它的格式门）、
`src/ops/activation/gelu.rs`、`src/ops/math/exp.rs`、`src/ops/dot.rs`、
`src/ops/audio/transformer.rs`、`shaders/glsl/layer_norm_exact.comp`、
`shaders/glsl/bias_gelu_exact.comp`、`shaders/glsl/attention_exact.comp`、
`shaders/glsl/exp_exact.glsl`、`docs/develop/QWEN3_ASR.md` §4.8。

### 1.16 `_ggml` 的账本要机器对账：文档里的数字自己会过期，而「同名不同义」是它的默认形态

（roadmap 里那条「`_ggml` 后缀函数的收口」结案）

**现象**：`docs/develop/GGML_PARITY_BOUNDARY.md` 有一张表，登记仓库里所有 `_ggml`
后缀的函数（复刻上游 ggml / llama.cpp **累加结构**的那些），表头写着它自己的规矩：

> **表里没有的 `_ggml` 函数一律视为未登记。**

这条规矩**是用手执行的** ⇒ 表和代码各走各的。2026-12-29 对账时量到四类漂移：

| 漂移 | 量到的 |
| --- | --- |
| 表里的数字过期 | 表写「**55 个** `_ggml` 函数、分布在 18 个文件」，代码里实际是 **41 个 / 17 个文件**（2026-12-11 复核过一次，之后代码又动过：falcon 那三份没有调用点的副本删了、两个函数改了名，**表没跟**） |
| 生产函数没登记 | `gelu_ggml_f16_approx_mul_inplace` 一族三份**从来没进过表**（它是 **opt-in**：gemma4 明确不用它 —— 它的 pinned oracle 是逐位的，那点 ~1e-7 的漂移会出现在 softmax 之前的 logits 里） |
| 表里的函数不存在 | `record_quantize_q8_k_ggml` 是 `src/vulkan/ops.rs` 里的**测试辅助函数**（`#[cfg(test)]`），按口径不进普查 |
| 同名不同义 | `dot_f32_ggml` 有两份（ops 层与 kernel/f32 层），`dot_f16_ggml` 有两份（ops 层与 falcon 层），**签名与算术都不同**；`forward_f32_rows_ggml` 也有两份（F16 kernel 的方法与 f32 模块的自由函数） |

⇒ 这四类漂移**编译器看不见、测试套件也看不见**：表是文档，代码是代码。

⇒ **顺带量到一件把「同名不同义」讲透的事**：清单里数的是「**不同的名字**」，不是
「实现」。`main` 上是 **41 个名字 / 48 处定义** —— 两对同名函数各占一行，被折叠成
了一个名字 ⇒ **清单里的数字从来就没能区分「41 个名字」和「41 个实现」**。
改完名之后同一份普查是 **43 个名字 / 48 处定义**（差的 2 个正是那两对）。
⇒ **一个按名字计数的清单，天然看不见「同名不同义」** —— 这就是那道「一个名字住在
几个文件时，表必须用一行把它们列在一起」的检查要单独立一条的原因。

**怎么修**：把表变成**机器对账**的。`scripts/ggml_audit.py --check` 做四件事 ——
① 生产代码里的 `_ggml` 函数（口径：排除 `#[cfg(test)]` 块与 `tests.rs` /
`*_tests.rs`，GLSL 那边的 `exp_ggml4` / `silu_ggml4` 也算进来，格式辅助名按名字排除）
必须**都在表里**；② 表里的名字必须**在代码里**；③ 一个名字住在几个文件时，表必须
**用一行**把它们列在一起（两行 = 读者只会读到其中一行）；④ 引言里那个「N 个 / M 个
文件」的数字必须与普查一致。CI 里多了一道 `ggml-audit`（与 `todo-audit` /
`default-audit` 同款）。

⇒ **顺带得到一条更值钱的规矩**：这张表原本还有一句「复核口径」和一条 `grep` 命令，
但**命令与口径都是手写的** ⇒ 口径一变，命令就过期。**把口径写进脚本**（而不是留在
文档里）才有一致性。

**roadmap 真正要的那件事：逐条评估能不能迁回默认入口**。结论分三类：

1. **nemotron 专属的那一组 ⇒ 保留**，理由是**具体的**（不是「为了对齐 ggml」）：
   - `silu_ggml` / `silu_ggml_inplace`：aarch64 上 nemotron 的 SSM 分支与 oracle
     **逐位**（52 层 × 6 步，`NEMOTRON3_NANO_30B_MOE.md` §B5）⇒ 不用它，那份记录
     就不再是同一个东西。
   - `softmax_ggml_inplace`：这是**行为**对齐 —— 被掩掉的列必须**恰好**贡献 0。
   - `src/ops/kernel/f32/ggml.rs` 那一组（stride / padded 的 `kqv`）：同一份 52×6
     的记录依赖它。
2. **「两份实现」⇒ 不是重复实现，是上游的**两条**路径**：
   - `matmul_q8_0_vs_q8_0_ggml` 复刻 ggml 的 **NEON** 分支（4 个 lane 累加器、两个
     block 交错），falcon 本地那份复刻 **AVX2** 分支（每个 block 一个 f32 累加器）
     ⇒ 上游本来就有两个实现，两份都要留。
   - falcon 的 `rms_norm_ggml`（标量 f64 平方和）与共享的 `rms_norm`（每 8 个一组
     树形归约）**不同** ⇒ 不能合并。
3. **没有调用点的那一支 ⇒ 保留 + 把契约钉住**：F16 kernel 的
   `forward_prepared_ggml` 与 `forward_f32_rows_ggml` 唯一的用户是 Jina v5 Omni
   音频塔，而那座塔实测对齐的行为收益是 **0**（余弦 0.9999987，代价是 mel 少一次
   FMA 融合与一个更不准的方差）⇒ 塔退回仓库自己的算术。

   ⇒ **但那条测量是「那座塔」的性质，不是「这份能力」的性质**：一个 pinned oracle
   是逐位的模型（gemma4 的就是 —— 它的注释写着那点 ~1e-7 的漂移会出现在 softmax
   之前的 logits 里）需要上游那个 F16 舍入 ⇒ **能力留着**，契约由一条新测试钉住
   （`the_f16_ggml_projection_rounds_the_activation_to_f16`：ggml 那条路把激活舍入到
   F16，默认那条路不）。

   ⇒ 这一条是**这一轮改出来的**（第一版把那支删了，理由写的是「没有调用点」），
   而同一族里 `sum_sq_centered_f32_ggml`（同样没有调用点）与
   `gelu_ggml_f16_approx_mul_inplace`（同样没有调用点）都被留着、也都**有测试钉住
   契约** ⇒ **「没有调用点」不是删除的理由，「没有测试钉住契约」才是。**
   仓库自己的「允许引入的四种情况」里就写着**精确数值测试**这一条：一个 `_ggml`
   函数只要有一条测试钉住它的位级契约，它就站得住（哪怕今天没有模型用它）。

**两个同名函数的差，必须**测**，不能靠记忆写**。表里原来那句「falcon 的
`dot_f16_ggml` 是 4 个 f32 累加器 + f64 尾巴；ops/ 层那支是单累加器 + f32 尾巴」
**是错的** —— 「单累加器 + f32 尾巴」说的是 `dot_f16_f16_bytes_avx2`（**非** ggml 的
那一支）；ggml 那支同样是 4 个累加器 + f64 尾巴。实测（本机 x86-64）：

| 对 | `n ≥ 32` | `n < 32` |
| --- | --- | --- |
| `ops::dot::dot_f16_ggml` vs falcon `dot_f16_ggml_scalar_tail` | **逐位相同** | 回落不同（ops 落回仓库自己的 8-wide AVX2 dot，falcon 落回标量 f64）⇒ 实测 `n = 31` 差 1 ULP |
| `ops::dot::dot_f32_ggml` vs kernel/f32 `dot_f32_ggml_neon_order` | 不同（x86 AVX2 的 4 个 256-bit 累加器 vs aarch64 的 4 个 4-lane 累加器）⇒ 实测 `n = 16 / 32 / 33` 差 1 ULP；aarch64 上两者等价 | |

⇒ 三条测试把这张表钉住（`the_two_f16_ggml_dots_agree_from_32_elements_on`、
`the_two_f16_ggml_dots_diverge_below_32_elements`、
`the_two_f32_ggml_dots_are_different_orders`）。

**⇒ 教训**：**「没有调用点」与「该删」不是同一件事** —— 该删的是**没有测试钉住
契约**的那种。能力（capability）与用户（user）是两回事：今天没有模型用它，不等于
明天没有模型需要它；而**一条钉住位级契约的测试**就是它站得住的理由（仓库的四种
允许情况里就有「精确数值测试」）。⇒ **删之前先问「它的契约有没有测试」**，而不是
问「它有没有调用点」。

**⇒ 教训**：**两个同名函数各自是什么算术，是可以测的，不该靠文档记住** —— 这一节
原来有两句错的描述（一句把 ggml 那支说成非 ggml 那支，一句把 4 个累加器说成单
累加器），而十个行的测试就能把它们抓住。⇒ **文档里凡是「A 与 B 不同」这种断言，
都要配一条钉住它的测试**；不然它就是一条会腐烂的散文。

⇒ **名字要自己说清是哪条路径**：两处同名函数都改了名 ——
`src/ops/kernel/f32/ggml.rs::dot_f32_ggml` ⇒ **`dot_f32_ggml_neon_order`**（复刻的是
上游 aarch64 那条），falcon 的 `dot_f16_ggml` ⇒ **`dot_f16_ggml_scalar_tail`**（复刻的是
AVX2 那条、回落是标量）。⇒ **同名不同义的代价由改名消掉，而不是由注释消掉**。

**关联**：`docs/develop/GGML_PARITY_BOUNDARY.md`（账本与口径）、
`scripts/ggml_audit.py`（机器对账）、`.github/workflows/ci.yml` 的 `ggml-audit`、
`src/ops/kernel/f32/ggml.rs`、`src/ops/kernel/f16/mod.rs`、`src/ops/kernel/trait_.rs`、
`src/models/falcon_h1/trunk/forward.rs`、`src/ops/matmul_tests.rs`。

---

## 2. 对拍方法论

### 2.1 对拍生成文本必须显式 `--temp 0`（默认是 0.6 采样）

CLI 的默认温度是 **0.6**（`src/app/cli/validate.rs`），所以**不带 `--temp 0` 的
「同 seed 两次对比」其实是在比较两次独立采样**。

产生的假象很有说服力：同一二进制、同一 prompt，CPU 连续两次结果不同，其中一次把
澳大利亚首都答成 Melbourne（错误答案），一次答成 Canberra；统计「与 CPU 参考的最长
公共前缀」也随之变成噪声。补上 `--temp 0` 之后 CPU 侧逐位可复现（同 1 和 8 线程都
一致），所有差异才变得可解释。

**第二个坑**：选测试对象时必须先静态确认它**真的走到被改的代码路径**。Qwen3-0.6B-BF16
看起来是最干净的受害者（197 个纯 BF16 二维权重），实际上它用 `with_bf16_input`
构造 kernel，mode 落在 `RoundedBf16`，根本不进新分支，于是「输出一致」只证明了
没变化。`dump_dispatch_log` 只在测试里调用，CLI 读不到，只能从
`rounds_bf16_input()` 的来源反推哪些模型会命中。

### 2.2 跨实现的逐层位对照仪器（诊断用）

**它是诊断工具，不是验收判据**（判据见
[`GGML_PARITY_BOUNDARY.md`](GGML_PARITY_BOUNDARY.md)）：验收看行为/误差界，诊断看
逐位。量化的本质是比特损失，位级结论既产不出也判不了分；逐位对拍的价值在**排 bug**
（定位第一个分叉点）。

**怎么用**（`tests/inference_parity.rs`，两个 `#[ignore]` 诊断测试）：

```sh
RMI_Q4_0_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
RMI_Q4_K_M_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf \
RMI_LLAMA_ORACLE=/path/to/llama-eval-callback \
RMI_QWEN3_TRACE_LAYERS=0,1,2 \
cargo test --locked --features parity-trace --test inference_parity -- \
    --ignored --test-threads=1 --nocapture
```

两侧跑**同一批 token ids**（oracle 侧用 `RMI_PARITY_TOKEN_IDS`），dump 两侧布局天然
一致的锚点（`attn_norm` / `attn_proj` / `ffn_out` ↔ llama.cpp 的 `ffn_down`），
按 **(name, layer) 建索引 + 逐层顺序**走 ⇒ 报告直接指认分歧所在的层**以及那一层的
哪一半**。比 `len`（元素数）而不是 `shape`（我们侧写 `[1, n_embd]`、oracle 写
`[n_embd]`，同一布局不同成帧）。

**为什么锚点只能是「布局天然一致」的那几个**：我们侧的 `Qcur` / `kqv_out` 家族是按头
交错，llama.cpp 的 `q_proj` 是扁平 `[n_embd]`，布局不同不能比值。

**实测结论**（Q4_0 / Q4_K_M，标量引擎 vs 标量 oracle）：第一个分叉点**都在 layer 0
的 `attn_proj`**；layer 0 的 `attn_norm` 逐位相同 ⇒ 分歧诞生在 layer 0 的**注意力**
路径里，不在 FFN（layer 0 的 `ffn_out` 也逐位相同）。后面的层只是把它带下去
（layer 1 `attn_norm` 2e-07、layer 2 `ffn_out` 1.7e-02 相对 L2）。

量级有两种，**都不是缺陷**：末位差异（`wo` 那个量化 matmul 的累加顺序不同，约
2e-07 相对），以及**一次激活量化边界翻转**（注意力输出的末位差异把一个值推过
Q8_0 的一档，那一行的点积跟着偏 3.6e-04）。测试**停在第一个分叉点**，断言的是
那个点的量级 ≤ `1e-2` 相对 L2——粗到容得下舍入与量化翻转，细到能抓住错的 norm、
错的 RoPE 或转置的 layout。

> **断言不是「逐位相同」**：比较仍逐位，但**停在第一个分叉点**，只断言量级。
> 引擎对自己（batch 1 vs 64）仍严格逐位。

### 2.3 `GGML_NATIVE=OFF` 不是标量 oracle

曾长期写进 TODO 的坑。`GGML_NATIVE=OFF` 只去掉 `-march=native`，**不改 ggml 自身的
默认值** ⇒ 得到的是一个「看起来能跑」的 **SIMD oracle**：同一 commit、同一模型、同一
prompt 下 99.3% 的 checkpoint 逐位不同，token 级结论存活，近平局处翻转。

完整口径、26 个构建脚本的四类审计、以及 `-U__SSE2__` 的坑，见
[`REFERENCE_IMPLEMENTATIONS.md`](REFERENCE_IMPLEMENTATIONS.md) 的「本地 checkout 约定」。

### 2.4 Qwen3 的权威参考是官方实现，不是 llama.cpp

`GGML_PARITY_BOUNDARY.md` 的权威顺序是「**官方实现** > pinned llama.cpp > 仓库自写
参考」，而 Qwen3 声明的参考是**官方实现**（仓库里就有
`tools/oracle/qwen3/pytorch_qwen3.py`）⇒ **拿 llama.cpp 当判据就是用错了参考**。

三方对照（官方 PyTorch / 仓库 / llama.cpp，三个 prompt 各 8 个生成 token）：
**24 个 token 一个没翻** ⇒ 那 3–7% 的 logit 差异是「两个合理实现之间的差异」，
**不是我们这侧的缺陷**（在**同一份 BF16 权重**上，仓库与 llama.cpp 离官方参考的
距离基本相同，0.6–1.7% 相对 rms，仓库在靠后的 position 略近）。

**不再开的**：原计划「让官方实现在同一份量化权重上跑以拿到位级结论」——**撤销**：
那正是 `GGML_PARITY_BOUNDARY.md` 说的「用诊断判据去卡验收判据」。

### 2.5 Occamy-1.0 的「逐位一致」只对**另一份权重**成立

TODO 里那句「occamy-1.0 在 `--temp 0` 下 GPU 与 CPU 逐位一致」测的是**含 110 个 F32
二维权重的那份**，对 `occamy-1.0-Q8_0.gguf`（sha256 `9bd6ecea…`，36,903,139,456
bytes）**不成立**：2026-11-05 在 aarch64 主机上复验，CPU 侧 greedy 是 `2 + 2 = 4`、
设备侧是 `2 + 2 equals **4**.`（`origin/main` 上同样复现，不是那次改动引入的）。

证据在 `tools/oracle/pr169/verification.json` 的
`occamy_reverification_2026_11_05.cpu_vs_device` 与 README 的同名小节。

### 2.6 对拍的第一步是「让 oracle 能 dump 中间量」

Jina 音频塔那次的教训：**没有中间量 dump，就只能猜**。旧 TODO 记的「dump 不可信」
（`ggml_set_input` 之后 buffer 被 allocator 复用，读到脏数据）其实**只对图里的张量
成立**——**mel 是 host 内存**（`mtmd_audio_mel::data` 是 `std::vector<float>`），
在预处理器内部 dump 是零难度的。

于是拆成两把刀：

| 刀 | 位置 | 拿到什么 |
|---|---|---|
| `mtmd-audio-mel-dump.patch` | `log_mel_spectrogram` 内（归一化前/后各一次）+ 预处理器入口 | mel 的**原始位**、hann 窗、滤波器组、输入 PCM |
| `mtmd-graph-dump.patch` | `clip_graph::cb()` 里 `ggml_set_output` + 图算完后逐节点 dump | `after_conv1d` / `Qcur` / `kqv_out` / `attn_out` / `layer_out` / `projected` 等命名张量 |

**逐层定位比端到端对照值钱得多**：端到端只给你「768,000 个值里 767,964 个不同」，
逐层给你「层 0 的层归一化输入差多少、层 0 的 Q 投影差 1.8e-6、层 0 的注意力输出
差 1.3e-4」⇒ 分歧点一眼可见。

**为什么两个 dump 都要**：mel dump 定位**前端**（取帧、归一化、滤波器），图 dump 定位
**塔内**（卷积、层归一化、注意力、投影）。只有图 dump 时，mel 只能靠「投影差多少」
反推；只有 mel dump 时，塔内的差异没法归因。

### 2.7 oracle 的**构建标志**也是契约的一部分

同一天、同一个 commit、同一份权重、同一段 WAV，两次 oracle 跑出来的投影**不一样**——
差别只有 cmake 的一个开关。

`ggml/src/ggml-cpu/ggml-cpu.c` 的 `ggml_compute_forward_mul_mat` 开头有：

```c
#if GGML_USE_LLAMAFILE
    if (llamafile_sgemm(params, ne01, ne11, ne00/ggml_blck_size(src0->type), ...))
        goto UseGgmlGemm1;
#endif
```

llamafile 的 sgemm **接管 F16 权重 × F32 激活的投影**，于是这一层走的是它自己的打包与
累加顺序，而不是 `ggml_vec_dot_f16`。开着它，oracle 量的就是**另一份算术**。

| oracle 构建 | 投影与仓库的关系（在仓库侧对齐到逐位的那版上测） |
|---|---|
| `GGML_LLAMAFILE=ON`（默认） | ✗ 767,959 / 768,000 不同，最大绝对差 1.11e-1（尺度 42.5） |
| `GGML_LLAMAFILE=OFF` | ✓ 768,000 / 768,000 全同 |

**排查这类"差一点点"时的顺序**：先确认 **oracle 侧**的构建与配方一致（这是最容易
漏的一环，因为它不报错、只是数不一样），再怀疑仓库侧。本次先回退仓库侧的全部改动
复跑（仍然失败）⇒ 一次就把范围缩到 oracle 构建；再逐个开关二分 ⇒ 锁定 LLAMAFILE。

同一个开关对 BERT 那个**标量** oracle 也重要（那边要 `-U__SSE2__` 关掉全部 ISA），
两条规则的方向**相反**：音频塔要**用**本机 ISA（`GGML_NATIVE` 保持默认 ON），BERT
要**不用**。写配方时把这一条和它**为什么**一起写下来，否则下一个人照着跑会得到
"几乎一样但就是不相同"的结果，然后怀疑仓库坏了。

> **注意**：现在音频塔不再与 llama.cpp 逐位对齐（见 §1.11 的账），但这个开关**照样
> 要关**——开着 llamafile 时 oracle 自己就会偏掉 1.11e-1，与整条塔的误差预算同阶，
> 会把预算测歪。

### 2.8 与上游对拍时**分两段验**：前端与塔，各验各的

仓库的 ASR 音频塔与上游逐点对不上时，**两处根因都在，而且一处一处的量法完全不同**：

| 量 | 修之前 | 修之后 |
| --- | --- | --- |
| 形状 | 94 × 2048（两边一致 ✓） | 94 × 2048 |
| 最大绝对偏差 | 2.5e-2 | **1.0e-4** |
| 相对 L2 | **6.6e-2** | **2.7e-4** ✓（门 ≤ 1e-3） |
| 偏差随行号的变化 | 前 8 行 ≤ 1.8e-3，最后 8 行 7.6e-4 → **2.5e-2**（**越靠后越大**） | 末尾 6 行 6.7e-5 ~ 5.9e-4 ✓ |

**根因 1（塔）**：上游的 `Qwen3ASREncoder.forward` 在进 Transformer **之前**把每块里
**无效**的卷积后位置从序列里**整个丢掉**（`valid_mask` + `index_select`，位置数由
`_post_cnn_length` 决定：三次 `(n - 1) // 2 + 1`）。仓库原来把窗口里每一个位置都
算进去——**包括补零那些** ⇒ 有效行会被后面的补零位置影响 ⇒ 偏差**随行号增大** ✓
与实测一致 ✓。修法：塔在加完位置嵌入之后、进 Transformer 之前，按上游的
`_post_cnn_length` 把每块的有效位置**挑出来**。位置数于是从 104 变成 **94**，与
上游逐个相同。

**根因 2（前端）**：上游的 `Qwen3ASRFeatureExtractor` 把波形补到三十秒再算 STFT ⇒
末尾几帧看到的是**零**；仓库的 `compute_log_mel` 在尾部做**反射** ⇒ 最后一帧差
**6.8e-3**。这一帧经卷积、投影进到**最后一块**，再经注意力影响**每一行** ——
所以它正好解释「越靠后越大」。

上游还有两处小差：一处是帧数（上游 `ceil(samples / hop)`，仓库
`samples / hop + 1`，样本数是 hop 的倍数时多一帧），一处是下限（上游
`clamp(min=1e-10)`，仓库 `5.96e-8`）。

**修法**：新写 `compute_log_mel_asr`（`src/ops/audio/frontend.rs`）把上游那三处
对齐；**共享代码** `log_mel_windows` 改用它 ⇒ Qwen3-ASR-0.6B 那条既有路线的前端
也一起变了。

⇒ **教训**：**「相对 L2 6.6e-2」这种数不要只当一个数看，要看它随什么变**。
这里的偏差**随行号增大** ⇒ 指向「序列尾部的那几行被前面的东西污染了」 ⇒ 于是去找
「上游有没有丢位置」与「尾部的帧长什么样」，而不是去逐层对算子。
⇒ **前端与塔要分开验**：修完之后，前端与上游的特征提取器在同一段 PCM 上对拍
**逐字节相同**（717 帧 × 128 条 mel，max abs 0.0）⇒ 剩下的 2.7e-4 **全在塔里**
（上游是 PyTorch 的 conv2d / matmul / attention，仓库是自己的实现，累加顺序与舍入
都不同）。⇒ **一层的差被上游的整条管线放大之前，先把「前端」这一段单独钉成逐位
相同**，否则你分不清差是前端的还是塔的。

**主机行为也要单独验**：前端与塔都改了，所以 0.6B 与 1.7B 两族的数字都动了 ⇒
单独验过（**三段录音**，PiVo TTS 合成）：Qwen3-ASR-0.6B 的转写文本**逐字相同** ✓；
dots.scribe-mini 的文本**逐字相同** ✓，但 `speaker_b` 的时间戳从 3.65 s 变成
**3.64 s** —— 补零位置不再进注意力之后，那一段的边界挪了一帧。**这正是这次要修
的东西**（引擎的边界以前被补零位置拖了一下）。

**设备路径**：塔的位置数变了，但设备那侧的算子不变（注意力的位置数是参数）⇒
Q8_0 的塔与主机仍然**逐位相同**（相对 L2 = 0），BF16 仍是 7.8e-7 ✓。

**契约**：`docs/develop/QWEN3_ASR.md` §4.7。

### 2.9 界限是**所有跑它的主机**的包络；「近似平局」不是失败，是这次测量**决定不了**

（roadmap 里那两条「oracle 的界限不可跨主机迁移」结案：PhysBrain 与 Intern-Decision）

**现象**：两条 fixture 在**非记录主机**上一直是红的 —— 记录写的是「main 与本分支
**同样不过**，属预存问题，不是回归」。两台 TODO 给的选项是：① 换一个 top-1 差距更大的
提示并重录 oracle；② 放宽界限并如实记录实际值；③ 除 argmax 外同时记录 top-k 命中率。

**先量根因，不要先改判据。** 量出来的**第一层**红，跟算术毫无关系：

- 本机 `models/` 里那四个 GGUF 的 `general.file_type` 写成了 **u64**，而钉住的
  llama.cpp 要求 **u32** ⇒ **参考实现连模型都加载不了**
  （`key general.file_type has wrong type u64 but expected type u32`）；
- 它们的 SHA-256 与 `verification.json` 记的**四个都不匹配**；
- 用仓库**当前**的转换器从 safetensors 重转（PhysBrain 4.3 GB、
  Intern-Decision 1.7 GB，均来自 ModelScope）⇒ **四个文件逐字节复现了记录里的
  SHA-256** ⇒ **转换器是可复现的，本机那份是旧的**。

⇒ 第一层红是**权重过期**，第二层才是界限太紧。顺序反了，就会用「放宽界限」把
「权重根本不对」盖住。

**第二层：界限是按一台主机定的。** 三台主机的逐步 relative L2（实测）：

| 模型 | Apple Silicon（记录） | aarch64 NEON | x86-64 AVX2（本机） | 记录里的界限 |
| --- | --- | --- | --- | --- |
| PhysBrain | 0.0128-0.0488 | 未记录逐步值（ids 在 step 0 翻转） | 0.0128-0.0438 | 0.05 |
| Intern-Decision | 0.0143-0.0295 | 0.0156-**0.0308** | 0.0156-**0.0421** | 0.03 |

⇒ 记录里的 0.05 / 0.03 是**那台主机**的实测值，而「界限」要覆盖**所有跑它的主机**
⇒ 在别的机器上越界是**必然**的，不是回归。

**第三层：「近似平局」机制的量。** PhysBrain step 0（参考侧）：

| 量 | 值 |
| --- | --- |
| 参考侧 top-1（token 17）与 runner-up（token 785）的差距 | **0.1518** logits |
| 引擎在**那个 runner-up** 上的**自身误差** | **0.1764** |

⇒ **测量的误差比两个候选的差距还大** ⇒ 那个顺序**这次测量决定不了** ⇒ 换一台主机
把它翻过来是**必然**的。（原记录写的是 0.075，本机实测 0.1518 ⇒ **连那个数字本身
也不可迁移**。）

⇒ **判据要换，而不是只把数字放宽**：

1. **界限取所有跑它的主机的包络**：PhysBrain 0.05 → **0.06**，
   Intern-Decision 0.03 → **0.05**；每台主机的**逐步值**如实记进
   `verification.json`（`relative_l2_by_host` / `max_abs_by_host`）。
2. **argmax 不再单独当判据**：要求参考侧 top-1 在引擎的 **top-5** 内；
   argmax 不同时，**只有「引擎挑了参考侧的 runner-up」**才原谅（那就是近似平局）；
   **「谁在前两名」都不一样的分歧仍然红**（那样是引擎把另一个 token 放到了前面）。
3. **每一步都记**：top-k 命中率、参考侧 top-1 的 gap、这一步是不是翻转 ⇒
   记录说的是「两个分布有多近」，而不只是「一个 bit 对不对」。

⇒ 改完之后本机两个 fixture 都**绿**，而旧界限**仍然红**（Intern-Decision 在 0.03 下
step 3 是 0.0421）—— 这正是诚实的样子：**放宽的是包络，不是判据**。

**顺带收了四份副本**：`compare_text.py` 原本是**四份逐字节相同**的文件
（`physbrain` / `intern_decision` / `pr169` / `zdt`）⇒ 收成
`tools/oracle/shared/compare_text.py` 一份（与仓库已有的 `tools/oracle/shared/`
约定一致），三份测试也收成一份。**四份副本 = 四个改检查器的地方**，而它们的周边
已经开始漂移（`pr169` 多了 `--teacher-forced`，`zdt` 没有测试）。

**⇒ 教训**：

- **「界限」是包络，不是「这台机器上的实测值」**。定界时要问「**还有谁会跑它**」，
  并把每台主机的值**如实记下来**（不是只记最松的那台）。
- **「近似平局」要按「这次测量的分辨率」判**：两个 logits 的差距**小于测量的误差**
  时，**顺序不是测量决定的** ⇒ 把这种情况判成失败，等于**把噪声当成回归**。
  ⇒ 判「这是噪声」要用**同一份数据里的两个量**（差距 vs 误差），不要拍一个常数。
- **先量根因，再改判据**：第一层红可能是**权重/构建不对**（u64 的
  `general.file_type` 让参考实现加载不了），第二层才是界限太紧。
  **顺序反了，新判据会把真问题盖住。**
- **判据改了要能说清「它还红吗」**：新的判据必须在**真分歧**上仍然红
  （测试里就有：引擎挑一个不在参考侧前两名的 token ⇒ 失败）。

**关联**：`tools/oracle/shared/compare_text.py`、`tools/oracle/shared/test_compare_text.py`、
`tools/oracle/physbrain/{README.md,verification.json}`、
`tools/oracle/intern_decision/{README.md,verification.json}`。

---

## 3. 引擎与后端的坑

### 3.1 共享层不能反向依赖模型侧的类型

`src/vulkan/dense.rs` 曾 `use crate::ops::nn::Linear;` 与
`use crate::compute::linear::LinearMode;`，为的是承载 `ResidentLinear`——一个
「权重常驻设备、按次记录 matmul」的原语。它的调用方只有两个，都是模型专属的设备
路径（Unlimited-SVG 的 decoder、Unlimited-OCR 的 vision）⇒ 共享的 Vulkan 层为了服务
一条模型专属的路径，反过来依赖模型面向的类型，与仓库「models 实现模型、shared 提供
能力」的分工相反。

**修法**（2026-12-08）：`ResidentLinear` 留在共享层，但**不再依赖模型面向的
`ops::nn::Linear`**，只收**权重与模式**：

| 之前 | 现在 |
|---|---|
| `ResidentLinear::upload(ops, buffers, linear: &Linear)` | `upload(ops, buffers, weight: &Weight, mode: LinearMode)` |
| `ResidentLinear::upload_experts(ops, buffers, linears: &[&Linear])` | `upload_experts(ops, buffers, linears: &[(&Weight, LinearMode)])` |
| `resident_weight(linear)` | `resident_weight(weight, mode)` |
| `use crate::ops::nn::Linear;`（`src/vulkan/dense.rs`） | 删除；改为 `use crate::ops::kernel::Weight;` |

`Weight`（`ops::kernel`）与 `LinearMode`（`compute::linear`）都是共享层的东西，
依赖方向因此变成**模型 → 共享**。

### 3.2 常量必须只有一处定义，其余从它派生

`src/models/unlimited_ocr/decoder.rs` 的 `routed_mlp` 被提升为 `pub(in crate::models)`
后，Unlimited-SVG 的解码器直接复用它，但它把拓扑写死了：**64 个专家、top-6**。
SVG 自己的 `EXPERTS = 64` 与 `routed_mlp` 里的 `64` 是两个各自独立的数字——今天数值
一致，**但没有交叉校验**：将来出一个专家数不同的 SVG 变体，`routed_mlp` 会**静默
算错路由**，而不是报错。

**修法**（2026-12-08）：拓扑**只有一处定义**
（`N_ROUTED_EXPERTS = 64` / `NUM_EXPERTS_PER_TOK = 6`），其余三处都从它派生：
OCR 与 SVG 的 config 校验从常量派生；SVG 的 `EXPERTS` / `USED_EXPERTS` 改成
`= N_ROUTED_EXPERTS` / `= NUM_EXPERTS_PER_TOK`。

**顺带修掉的两处同类耦合**（都是「两边数值相同但没有交叉校验」）：
- `Mlp::load` 之前把 **OCR 的** `HIDDEN` 写死成专家的输入宽度，SVG 复用时用的其实是
  OCR 的隐层宽度（今天两边都是 1280，所以看不出来）。现在 `Mlp::load` 显式收
  `hidden` 参数；`Mlp::forward` 与 `routed_mlp` 的行宽改成从权重本身读
  （`gate.n_in()`），不再依赖模块常量。
- `routed_mlp` 的 `scores.chunks_exact(64)` 在行宽不是 64 的整数倍时会**静默丢掉
  尾巴**，`experts.iter().zip(assignments)` 在专家数不等于 64 时会**静默截断**。
  现在这两种情况都返回 `Err`（`validate_routed_topology`）。

**教训**：**两边数值相同 ≠ 有交叉校验**。共享常量与模型常量只要不是同一处定义，
就会静默分叉。

### 3.3 shader 命名空间要反映「谁在用」

通用视觉设施既有 `attention_online.comp` / `attention_online_wide.comp` /
`cached_attention.comp`（qwen3-vl、minicpmv 等在用）。Unlimited-OCR 视觉路径另有两个
shader 却用了**通用视觉设施的命名**（`vision_attention_online.comp` /
`vision_relative_bias.comp`），但它们**只**被 Unlimited-OCR 的视觉设备路径使用 ⇒
读者会误以为 `vision_attention_online.comp` 是所有视觉模型共用的那条路径。

**修法**（2026-12-08）：改名成 `usvg_vision_attention.comp` /
`usvg_vision_relative_bias.comp`，`vision_*` 这一套命名整体消失；同步改
`scripts/vulkan-shaders.sh` 的 `shader_names`、`shaders/manifest.sha256`
（**哈希值不变**——shader 源码没动）、以及两处 `include_bytes!`。

### 3.4 GPU 测试共享 `VulkanContext` ⇒ 结果非确定（已隔离）

`get_vulkan_context()` 返回进程级单例，命令缓冲/fence/`CommandSubmission`、
`GPU_BROKEN`、`uncertain` 都跨测试可见 ⇒
`cargo test --locked --features vulkan --lib models::` 连跑两次**失败集合不同**
（`z_image::dit::gpu_interleaved_qk_norm_rope_…`、`yue2::tests::batched_matmul_…`、
`yue2::vae::tests::convolution_…` 交替出现）。

**修法**（2026-12-06），两层隔离：
1. **设备锁**：lib 测试构建里 `ops::float::enable_gpu()` 先取进程级 `GPU_TEST_LOCK`，
   guard 存进测试线程 TLS ⇒ 所有 GPU 测试被串行化。进入/退出时
   `reset_gpu_globals_for_test()` 清 `GPU_BROKEN`、共享 attention/conv3d/q4k/iq
   runtime，并对 `CommandSubmission::uncertain` 先 `device_wait_idle` 排空。
2. **线程级策略**：`GPU_ENABLED_TLS`（全局 flag 只留给 wgpu/集成测试这类裸读者）；
   `ComputePool` 在 `compute_dispatch` / `compute_with_chunks` 时把发起线程的请求
   快照给 worker ⇒ session 与 worker 看到的后端一致，CPU 测试不再被邻居带跑。

**残余限制**：① 集成测试（`tests/`）里的 `enable_gpu()` 走非 `cfg(test)` 路径，
不受设备锁保护；② `--test-threads=1` 时 libtest 复用主线程，TLS 策略会留到下一个
测试（下一个 `enable_gpu`/`gpu_test_guard` 会重置）。

### 3.5 设备测试夹具用 `Box::leak` ⇒ 进程退出时段错误

`cargo test --lib --features vulkan` 全量跑完、summary 打印
`2250 passed / 0 failed / 335 ignored` 之后，进程以 **SIGSEGV（exit 139）**收场，
概率约 50%。

**根因**：设备测试夹具用 `Box::leak(Box::new(VulkanContext::new()))` 拿
`&'static` 上下文（GPU runtime 按测试生命周期借用它），共 50 处。leak 意味着
`shutdown()` 永不执行——device/instance 常活到进程退出，驱动 worker 线程也就常活；
退出时驱动的 atexit handler 先跑（它们在第一次 `vkCreateInstance` 的 dlopen 期间
注册，早于我们任何注册），`dlclose` 与 worker 的 timed-wait 唤醒撞车 = 偶发段错误。

**修法**（2026-12-07）：`crate::vulkan::leaked_test_context()`
（`cfg(all(test, feature = "vulkan"))`）替换全部 50 处裸 `Box::leak`：仍然返回
`&'static`，但把指针登记进 `LEAKED_TEST_CONTEXTS`，并在第一个 leak 时用 `atexit`
注册 `shutdown_leaked_test_contexts`——**LIFO 保证它在驱动自己的 handler 之前执行**，
对每个登记的上下文调 `shutdown()`（销毁 device/instance，驱动 worker 随之收线；
loader entry 保持映射，驱动 finalizer 还要调它）。生产路径零改动。

**顺带核实**（结论：没有问题）：ash 0.37 **整个 crate 没有任何 `impl Drop`**，
所以字段的隐式析构**不会**二次销毁；此前担心的「双重销毁 + 顺序反了」并不存在。
真正与 `dlclose` 有关的是 `Drop` 里的 `ManuallyDrop::drop(&mut self.entry)`——
`ash::Entry` 内部持有 `Arc<libloading::Library>`，丢掉它就是 `dlclose(libvulkan)`。

### 3.6 没有 ISA 的主机上，AVX-512 / AVX2 测试会 SIGILL 并**杀掉整个测试进程**

三个 AVX-512 测试模块（`ops/kernel/{bf16,f16,f32}/avx512.rs`，共 12 个测试）
无条件调用 `#[target_feature(enable = "avx512f", ...)]` 的内核；本机（Core Ultra 5
125H，Meteor Lake）没有 AVX-512，**第一条 zmm 指令即 SIGILL，2025/2569 个测试处终止，
后面 544 个根本没跑**。

生产 dispatch 的 gate 是对的（`has_avx512_fma() && has_avx512_bw()`），**坏的只有
测试**。修法照 AVX-512：每个测试模块加一个 `avx512_available()` 早退。AVX2 侧
（`ops/kernel/{bf16,f16,f32}/avx2{,_q8}.rs`）是同一类问题，同样补了门禁。

**范围比原记录宽**：逐个文件查了「带 `target_feature(avx2)` 且测试体里没有门禁」的
组合，另找到三处 —— `ops/kernel/q4_1/avx2.rs`、`models/qwen35/vision` 的两个
`patch_embed_simd_*` 测试、`ops/dot.rs` 的 `bf16_dot_timing_split`——一并补上。

**触发面小但后果重**：触发时**杀掉整个测试进程**，后面的测试不会跑，失败清单不完整。

### 3.7 空闲 worker 在 GPU 模式下会烧核

设备模式下一次 token 才调一次 pool（间隔约 100 ms），worker 永远等不到
`PARK_AFTER = 250 ms` 的 yield 窗口，于是一路 `yield` 烧核。8 线程 Vulkan 运行的
`sys` 时间 2.01 s（1 线程对照 0.45 s），即每个 worker 约 0.21 s。

**修法**：把窗口降到 **2 ms** 后，同一个 8 线程运行的 `sys` 从 2.01 s 降到 **0.52 s**
（生成速度不变，3.1–3.3 t/s）。**CPU 模式不受影响**——那里的 dispatch 间隔是微秒级，
够不到 2 ms 的窗口（实测 8 线程 35 t/s 对 1 线程 18.8 t/s，池照常并行）。

### 3.8 显存里没有 GPU：设备投影静默回落 CPU 时不报错

`--compute vulkan` 的语义是「请求真的在设备上」。共享投影器在若干情况下静默回落
CPU 且**不**把设备标记为故障：输出元素数小于 `RUST_GPU_MIN_OUTPUTS`（默认 16K）时、
`RUST_GPU_MAX_ROWS` 限流时、形状检查失败时 ⇒ 一次 `--compute vulkan` 请求可能全在
CPU 上跑完仍返回 200。

「设备根本不存在」已由 `configure_cli()` 的前置检查挡住；还没覆盖的是「设备在，但
投影因形状或阈值回落」。

**这是语义决策而非 bug**：把回落升级成错误，等于承诺严格档的每次投影都在设备上，
而小投影留在 CPU 正是当前设计意图。

### 3.9 统一内存设备上，trace 读回的是**上一次提交**的值

统一内存设备（`VulkanContext::is_discrete()` 为假 → arena 是映射 host 内存、没有
staging buffer）上，`read_f32_region` 的「直接 host 拷贝」分支读到的是**上一次提交**
的值，而 per-visit 的 trace 读回前并没有提交 ⇒ 每个检查点显示的是**上一个 visit** 的
数值（56 个 visit 里 38 个精确等于参考的前一个 visit，visit 0/1 是脏数据、visit 4
全 0）。

后果：设备路径在统一内存主机上**没有可用的数值门禁**（570 个检查点里 569 个「失败」，
纯属比对错位的假象）。

**修法**：trace 读回前把已录制的命令提交掉（`submit_before_trace`，仅映射内存的
arena 需要），Dory 的 trace 同因同修。**修后**：56/56 个 visit 与自己的参考对上
（cosine ≈ 1.000000），逐检查点的数字与独显机器归档的产物**逐位相同**。

### 3.10 写 GLSL shader 的十个坑（Mamba-2 SSM 一轮踩全）

Mamba-2 SSM 的五个 shader（`shaders/glsl/nemotron_h_ssm_*.comp`）在阶段 2 一次性
踩到了这些，**每一个的失败方式都不是「报错了」，而是「继续跑出一个看起来合理的错
结果」**：

1. **GLSL 的数组输出参数默认是 `in`**。`void f(float x[4], float result[4])` 里的
   `result` 写回会被丢弃，于是 conv/gate 读到未初始化的值 → NaN。必须写
   `out float result[4]`。
2. **GLSL 的字面量**：hex float 没有 `f` 后缀（`0x1p23f` 非法）；double 常量要加
   `lf` 后缀，否则被舍入成 f32；`half` 是保留字。
3. **conv ring 的 tap 顺序**：CPU 的 `mamba2_conv_step` 是**先算后左移** history，
   所以计算时 `history[0]` 是**最老**的 tap（t-3）、`history[2]` 是最新的（t-1）。
   设备的三角环因此是「tap k 读槽 `(t + k) % 3`」，而不是 `(t - 1 - k) % 3`。
   写成后者时第 0 个 token 仍然正确（history 全 0），**第 2 个 token 起才发散**。
4. **group RMSNorm 必须用 F64 累加**：CPU 的 `sum_sq_f32` 在 aarch64 是 F64 NEON。
   共享的 `rms_norm.comp` 用 F32 补偿和，和 F64 和会差 1–2 ULP，而 `mean_sq` 正好
   落在这个粒度上，于是 `rstd` 差 1 ULP、输出差 2 ULP。新写的
   `nemotron_h_ssm_norm.comp` 用 `double` 累加（F32 平方、F64 求和、最后 narrow
   到 F32），`mean_sq` 就是两边正确舍入后的同一个值。**共享 shader 没有改动。**
5. **glibc 的 `logf` / `expf` 必须精确复刻**：CPU 的 softplus 用的是 `f32::exp` /
   `f32::ln`（glibc），不是 ggml。仓库的 `host_libm.glsl` 里的 `libm_log` 是
   **x87 80-bit** 版、`libm_exp` 是**正确舍入**版，两者都与 glibc 不同：
   `libm_log` 在 softplus 上差 1 ULP，`libm_exp` 大约每 100 个值差 1 ULP。
   新写的 `nemotron_h_ssm_libm.glsl` 逐条转写 glibc 的
   `sysdeps/ieee754/flt-32/e_logf.c` 与 `e_expf.c`（ARM optimized-routines 同源）。
6. **ggml 的 SiLU 用的是 `ggml_v_expf`**，仓库自带的 `exp_approx_neon.glsl`
   （求值顺序不同）和 `exp_accurate.glsl`（更高阶多项式）都不是它。
   新写的 `shaders/glsl/exp_ggml.glsl` 精确复刻，且复刻了 ggml ARM 路径的一个
   关键细节：**fast / overflow 路径是按 4 个 lane 一组选的**（`vaddvq_u32(c) == 0`），
   所以调用方每个 invocation 处理 4 个通道。
7. **设备端的 Mamba-2 状态跨 prefill 保留**，必须和 host 的 scratch 对齐。
   设备 session 记录 `committed_position`，与 scratch 的 `next_position` 不一致时
   （新的 scratch = 新的序列）清零 conv ring 与 scan state。否则第一个 token 就用
   上了上一条序列的 history。
8. **SSM 的中间量必须按行存放**。一开始 conv/dt/scan/gate 共用一个 scratch，
   于是 3 个 token 时最后一行覆盖了前两行；改成 per-row 后仍然错：scan 读的
   `dt` / `decay` 必须是**当前行**的槽位，误用整块区域的基址时，第 2 个 token 起
   用的是第 0 行的 dt —— **单 token 测不出来**，必须用 2~3 token 的 prefill 才能发现。
9. **`SsmShape` 的尺寸**：conv 宽度是 `d_inner + 2*n_group*d_state`（加法），
   in_proj 宽度是 `2*d_inner + 2*n_group*d_state + dt_rank`（也是加法）。
   写成乘法会让 session 创建直接失败。

**另有一条混合路径的教训**（阶段 1）：设备段和 CPU 段最初各自持有一份 hidden，
结果第 0 层（SSM 层）读到未初始化的全 0 ⇒ **混合路径必须指定唯一真相源，不能各持
一份**。误差归因用 `RMI_NH_CPU_ATTENTION` / `RMI_NH_CPU_FFN` 把某一条分支切回 CPU
才发现问题在 attention 上；逐层 dump CPU/GPU 的 hidden 才定位到第一个分叉层
（layer 12，第一个 attention 层）。

**F32 KV cache 是必需的**：llama.cpp 默认把 KV cache 存 F16，而本模型的参考 harness
用 F32。F16 的舍入在 attention 输出上留下 ~1e-5 的相对误差，会被随后的 Mamba-2
递归（`state = state·exp(dt·A) + B·x·dt`，`|A|` 约 10–30）放大约 4000 倍，最终在
logits 上变成 1% 的相对误差。为此新增了 `kv_write_f32` / `attention_scores_f32` /
`attention_values_f32_kv` / `softmax_f32` 四个 shader，**只给本模型用**，不改动
llama/qwen3/qwen35 共用的 F16 路径。

**单 token 不能简单切到 tiled DP4A kernel**（共用 kernel，影响所有模型）：
Q8_0 的单 token 路径走 `q8_matmul_grouped.comp`（**标量 int8 乘加**，没有用上 GPU 的
DP4A 单元），多行才走 `q8_matmul_tiled_dp4a_wide`。两次实测都说明不能简单切：
- 直接用 32 token 的 wide kernel：21.2 → **11.3 t/s**（token tile 固定 32，只有
  1 个 token 有效时 `accumulator[32]` 几乎全空，而它按运行时下标访问，于是落在
  local memory 里，每次访问都是一次内存往返）；
- 另写一个 4 token 的 twin（与 wide kernel 的**每 token 算术完全相同**，只是 tile
  更窄）：21.2 → **17.5 t/s**，仍然更慢。

⇒ 单 token 的瓶颈**不是** int8 乘加算力，而是权重读取（约 3.6 GB/token）。那个问题
后来查清了——是**访存模式**，解法（transposed layout）见
[TODO.md](TODO.md) 的 TODO-062。

### 3.11 设备投影能不能赢，取决于**权重量化格式**和**投影形状**两件事

ERNIE-Image 的 DiT 实测（256×256 / 8 步）：

| DiT 权重 | CPU denoise | 设备 denoise | 结果 |
|---|---|---|---|
| Q4_K_M | 251.8 s | 559.5 s | **慢 2.2 倍** |
| Q8_0 | 219.2 s | **78.4 s** | **快 2.8 倍** |

Q8_0 的结果：与 CPU 的 PNG 差异 PSNR **69.78 dB**（max_abs 1/255），同一 seed
连跑两次逐位相同。**两件事各占一半**：

**一、权重量化格式**。设备只有 Q8_0 有向量化 kernel（`Q8_MATMUL_GROUPED_DP4A` /
`Q8_MATMUL_TILED_DP4A` 吃设备 int8 dot-product）。K-quant 家族只有一个标量
kernel：它的**块缩放 int32 累加塞不进 int8 dot product**（Q8_0 的量化把乘积压在
int8 内），要吃 DP4A 得写一个「块缩放 + int32 提升」的 int8 dot kernel —— 那是
Q4_K/Q5_K/Q6_K DP4A 量过的完整 shader 项目。

⇒ **模型层按权重量化格式选后端**：Q8_0 的 DiT 走设备，K-quant 的 DiT 留在 CPU。

**二、投影形状**（这一半是踩出来的）。ERNIE 的 DiT 原本**逐 token** 调用投影
（`text_proj`、`final_linear`、qkv、mlp 都是一行一次）。一行一次在设备上是
「每行一次权重上传 + 一次 fence」，fence 的开销淹没计算：

| 路径 | Q8_0 DiT denoise |
|---|---|
| 单行投影允许上设备 | 624.6 s |
| 单行投影强制 CPU、整批上设备 | **78.4 s** |

⇒ ⇒ **单行投影强制 CPU**（`disable_gpu_matmul_for_scope`），**整批投影走设备**。

**两个坑**：

- **共享内核自带设备 dispatch，模型层拦不住**：`src/ops/kernel/q4_k.rs` 与
  `q8_0/parallel.rs` 在 `ops::gpu_matmul_active()` 为真时自己就走设备。模型层的
  门控只覆盖模型自己发起的投影 ⇒ **单行路径要显式关掉**。
- **64×64 / 1 步这类小规格测不出设备路径的真实表现**：20 个 token 时，权重上传和
  252 次 dispatch 的固定成本占主导，设备必然输 ⇒ **设备路径的测量要用真实尺寸**。

### 3.12 设备端没有 CPU 那份预缩放 ⇒ 图像 DiT 全 NaN

Z-Image 的 F16 档 DiT 在设备路径上**第二步全 NaN**（`len=4096, nan=4096`），
**不是分辨率相关，是步数相关**：`RUST_GPU_DIAG=1` 把分界点钉死在第 2 步
（`sigma=0.003`）。

**怎么找到的**（探针临时加在 `z_image/dit.rs` 上，测完已删）：

1. 第 1 步 CPU 与设备逐项**同量级**（残差流 43.483765 两边一样、qkv 368.420319 对
   368.420532、out_proj 112102.141 对 112102.156），**但 velocity 差 0.4%**。
2. 逐 block 对比 out_proj：refiner（block 0/1）完全一致（0.00%），**主栈第一层
   （block 2）就差 -7.35%** ⇒ 分叉在主栈。
3. `RUST_GPU_ATTENTION=0`（注意力回到 CPU）时 **qkv 与 out_proj 都一致** ⇒ 分叉在
   **设备的 attention**。
4. 第 2 步的逐层序列：layer 4（主栈第一层）入口 tokens 有限（726.5）、调制有限、
   attention 输出有限（131.9）、out_proj 有限（30730），**而 `ffn_w2` 是
   `max_abs=279398, inf=53760`** ⇒ **inf 产生在 FFN 的下投影**。

**根因**：CPU 的 FFN 下投影写的是 `linear_into_scaled(.., 1.0 / 128.0)` ——
激活**先缩小再舍入到 F16**，而**舍入是有范围的**；设备端 `record_ffn` 记 W2 时
**没有这份预缩放** ⇒ 激活按原样舍入 ⇒ 第 2 步的 FFN 中间量约 **3.6e6**，越过
F16 的 **65504** ⇒ **inf** ⇒ 下一层的 tokens 带着 inf ⇒ 再一步变成 NaN ⇒ flow 全
NaN。

⇒ **矩阵乘法是线性的**，缩放输入不改变结果、只改变舍入前的量级 —— 而量级正是要改
的东西。

**修法（本轮）**：主栈的 **W2 投影不绑设备**，落回 CPU 行路径（CPU 路径自带那份
1/128）；其余四个投影照常上设备 ⇒ F16 档 128×128 / 2 步 CPU 22.0 s → 设备
**7.4 s（快 3.0×）**，与 CPU 的 PNG 差 **58.33 dB**（max_abs 2），不再有 NaN。
Q8_0 档不受影响（128×128 / 2 步 denoise 1.85~1.87 s，三次一致）。

**顺带修的加载器缺口**：F32 档原先**加载不了** —— `validate_dit` 把张量的格式
**写死**了（bias/norm 一组要 F32、矩阵一组要 F16），于是加载时报
`Invalid tensor cap_embedder.1.weight: shape [2560, 3840] type F32; expected
[2560, 3840] F16`。⇒ **那是加载器缺口，不是设备缺口**：校验按张量自己声明的格式
来（`validate_dit` 的矩阵组接受 F16|F32、`require_matrix` 接受 F16|Q8_0|F32），
加载按 dtype 分派（`linear_into` 新增 F32 分支；scale 的约定与 F16/Q8_0 两支
一致：**先缩放输入、输出再除回来**）。

⇒ 但这个「F32 档」其实是**混合格**：453 个张量 = F32 271 + Q8_0 180 + F16 2 ——
180 个 Q8_0 是**主栈** 30 层 × 6 个矩阵，F32 的是 **refiner** 与两个 embedder，
2 个 F16 是 pad token ⇒ **没有哪一档的主栈是 F32** ⇒「F32 档的主栈上设备」这件事
压根不存在。

**方法论**：**设备路径的耗时波动很大** —— 同一规格、同一二进制，Q8_0 档
128×128 / 2 步的 denoise 量到过 **1.86 s / 3.37 s / 8.35 s** 三次 ⇒ **性能数字
必须多次测量**，单次读数不能写进文档。

### 3.13 三个 `exp` 实现的饱和边界各不相同，但**不该**把它们对齐

仓库里同时存在三个 `exp` 实现，饱和边界各不相同：

| | x86 CPU（`exp_approx_avx2`） | ARM NEON | Vulkan shader（SiLU 路径 mode 0） |
|---|---|---|---|
| 入参处理 | clamp ±88（`FAST_EXP_CLAMP`） | **不 clamp**，`\|n\| > 126` 走慢路径 | clamp ±80（补偿算法要 `1/den` 保持正规数） |
| 饱和后的值 | 一律 `1.6516363e38` | 跟随 `exp` 到最后一个有限 f32 | `5.5406225e34` |

实测：x86 与 Intel iGPU 两列在**本机**测，NEON 一列是 aarch64 上的既有记录。

**为什么不动它**：`exp_approx_avx2` 只有四个调用点、三个函数，且每个入参都被上游
夹住了 —— `softmax` 先减行最大值（入参恒 ≤ 0）、`tanh` 先 clamp 到 ±10（入参恒在
±20 内）、`silu` / `silu_mul` 的入参是 `-x`（无界，但只在 `x < −88` 处碰到 clamp，
结果从 `-0` 变成 `x · 6.0546e-39`，即门控值自身的 2^-127）。⇒ 两种差异在模型里
都看不见，**内核不动**。

**不选"把 x86 也收到 ±80"的理由**：那能让 x86 在 `gate < −80` 也与 shader 逐位一致，
但代价是 `(−88, −80)` 区间里 x86 SiLU lane 的相对误差从 −81 处的约 2 倍涨到 −88 处的
约 3000 倍；而换来的"一致"只发生在双方结果都不超过 `|x| · 1.8e-35` 的区间。
**不选"镜像 NEON 慢路径"的理由**：只是把那些 `x · 6e-39` 的 lane 变成标量尾部 lane
已经给出的 `-0`。

顺带在这轮里查出并修掉两件事：x86 上的守卫测试
`avx2_exp_stays_finite_above_the_clamp` 本身就是红的（它的后 4 个参数落在标量尾部、
走精确 `exp`，`exp(100) = inf` 触发它自己的断言）—— 该模块只在 x86_64 编译，CI 的
过滤串又没跑到它，所以一直没人看见；以及 CI 的过滤串没覆盖到该模块。

> 原始记录（含逐位测量的完整表格）见远端分支 `origin/docs/todo-083-kquant-hsum`
> 的 TODO.md 改动；那一条已从 `TODO.md` 结案移出。

---

### 3.14 设备路径的成本常常在**每次 dispatch**，不在算术

PiVo 的编码器在设备上比宿主快，但原因不是设备算得快，而是：
**边际成本**（每 token）设备 0.050 ms、宿主 0.113 ms；**固定成本**
（1 token、几乎无活）设备 1.56 ms —— 那是 67 次 dispatch，≈23 µs/次。

⇒ 优化设备路径前先量**固定成本**和**边际成本**两段，别只看总时间。
手段：让宿主与设备在**同一个循环里**交替计时（时钟/功耗变化同时影响两边），
取**最小值**而不是中位数 —— 核显上两次运行的差距能到 2×，中位数会把
「机器当时在干什么」一起测进去。

⇒ 每次 dispatch 后面那一次 `compute_barrier`（compute→compute 的全局屏障）
是固定成本的一半：临时去掉后 67 次 dispatch 从 1.56 ms 降到 0.98 ms，
而且**工作集越大省得越多**（21 token 省 1.20 ms，400 token 省 2.88 ms）。
屏障不能整体删（去掉后结果会错，端到端从 1.009× 变成 1.431×），只能按依赖收窄。

⇒ **这套数字必须标明 GPU 是共享内存还是独立显卡**（2026-12-10 补测）。
同一块 PiVo 在核显（MTL，共享内存）和独显（RTX 3060 Ti）上：
宿主的边际成本几乎不变（0.113 vs 0.108 ms/token，宿主本来就是 CPU），
而**设备的边际成本差 5.5 倍**（0.050 → 0.009 ms/token，设备便宜 12× 而不是 2.2×）、
固定成本差 2.3 倍（1.56 → 0.69 ms，每次 dispatch 23 µs → 10 µs）、
交叉点从 ~70 token 提前到 ~7 token。端到端反而几乎不变（1.009×/0.998× →
1.049×/0.991×），因为 encoder 只占一句话的 3–12%，大头是 vocoder 那条串行的
FARGAN 循环。
⇒ 推论：**「设备比宿主快/慢」这种结论不带硬件类别就没有意义** —— 共享内存的核显
和独显量到的是两件事；而端到端持平的结论在两种硬件上都成立，说明瓶颈在别处。

### 3.15 把投影合并进一次 dispatch **只改「进池子几次」，不改「算什么」**

Mellum 12B 的解码路径原来每层 28 次 `ComputePool::compute`（每 token 785 次）。
改成 4 次（q/k/v 一组、wo、16 个专家 up+gate 一组、8 个专家 down 一组）后，
**输出逐位相同** —— 因为分组沿用逐投影路径的每一件事：同一份激活量化
（`quantize_q8_0_into` / `quantize_row_q8_k_into`）、同一个 kernel、同一个
`(ith, nth)` 分区。

⇒ 四条可复用的结论：

1. **共享输入的组**是直接的；**各读各的输入的组**要另开一个入口
   （`quantize_and_matmul_group_per_input`）：专家的 down 投影各读各的 SwiGLU
   产品，形状相同但输入不同，共享输入的入口套不上。
2. **激活格式必须统一**：Q8_K 与 Q8_0 的舍入不同，混组就得把输入量化两次，
   那就不是「只改 dispatch 次数」了。所以混组要**拒绝**（让调用方退回逐投影），
   而不是「挑一个格式算」。
3. **分组会改执行顺序**：MoE 从「每个专家 up→gate→SwiGLU→down」变成
   「全部 up → 全部 gate → 全部 SwiGLU → 全部 down」。逐位不变的前提是
   专家之间没有依赖、折叠顺序不变、trace checkpoint 的内容不变 —— 这三样
   都要有测试守住（本仓库用合成夹具，不需要真权重）。
4. **两类拒绝要分清，顺序不能反**：*激活格式*不统一是算术细节，回退到逐投影算的是
   同一个东西；*形状*不符是调用方的 bug，回退**修不好** —— 组只有一份输入，
   宽度不同的成员没有别的可读。⇒ 先查形状再查格式；回退路径传缓冲区真实长度，
   不要传权重的声明宽度（后者会让 `project` 的断言拿共享输入的长度跟它比：
   debug 版 panic，release 版断言被编译掉、内核用错的宽度去读权重）。
   今天的调用方都按构造保证宽度一致，所以走不到；但共享算子的入口，下一个调用方
   可能走到。

⇒ **收益必须在本机量一次，而且要与记录里的数字分开看**：本机（Windows x86_64）一次
dispatch 的固定开销是 **8 线程 0.5 µs、16 线程 12 µs**。**分组的价值正比于这个数**，
所以它是分档的：本机 8 线程（默认上限）约 **0.8%**，本机 16 线程约 **18%**。
aarch64 那一档 2026-12-14 复测过：一次 dispatch **8 线程 0.82 µs**（不是记着的
26 µs），端到端 **32.08 → 30.82 ms/token（1.041×）**，线程扫描 8 线程 −4.5%、
20 线程 −8.2%。
**「分组省 dispatch」这条与硬件类别强相关**，引用任何一端数字前先在目标机器上
重测（工具：`examples/pool_dispatch_bench`）。

⇒ **「算出来的固定开销」要去现场量。** 本条曾记「一次 dispatch 26 µs，占 decode 的
48%」，那是用「实测的总时间 − 估出来的纯计算下界」减出来的，而那个下界用的是
**量级估计的带宽**。同一天的 oracle README 记的**实测**带宽已经把总时间解释完了
（2.35 GB/token ÷ 53 GB/s = 44.3 ms），**里面没有 dispatch 的份额可找**。
2026-12-14 在 aarch64 上直接量：0.82 µs × 785 = 0.64 ms/token = 总时间的 2%。
**差 32 倍**。
⇒ 同一把尺子在本机（Windows x86_64）也错过一次（走 F32 的 dequant 分支，
在 `pool.compute` 之前就 return 了）。**两次错法不同，但教训一样**：
**固定成本要直接量，减法出来的数会把别处的开销记到它头上。**

⇒ **量 dispatch 的时候，先确认那条路径真的会进池子。** 本仓库有一次量到
「一次 dispatch 0.1 µs」并据此判定「分组不值得做」——那把尺子走的是 F32 权重，
而 F32 走 `PreparedRows::matmul_group` 的 **dequant 分支**，那一支在 `pool.compute`
**之前**就 `return` 了（它按设计顺序算参考算术）。所以量到的 103 ns 是一个 32×8
**顺序 matmul** 的钱，里面一次 dispatch 都没有。
**教训**：测固定成本之前，先确认被测路径真的经过那个机制；否则量到的是别的开销。
（结论本身没错 —— x86 的 8 线程上分组确实不值 —— 但支撑它的数字是错的，而 aarch64
上恰恰是这个数字差 50 倍。）

⇒ **dispatch 的代价由线程数决定，不由投影形状决定** —— 这两件事容易混。同一台机器、
同一把尺子：8 线程 0.5 µs，16 线程 12 µs（20 倍）。于是「分组省 dispatch」这条
**恰好在池子超订时最值钱**，也就是线程曲线里 8→16 线程倒退的那一段。
**把性能结论和「池子怎么调度」放在一起看**，比单看一个吞吐数字有用。

⇒ **分组持有一份激活时，缓冲区的分块数要向上取整**。Q8_K 的量化器把宽度**向上**
取整到整个 super-block（`quantize_row_q8_k_into` 里的 `div_ceil`），所以每个投影
的槽位步长必须用 `div_ceil(QK_K)`，而不是 `QK_K` 的整除 —— 整除会少给一个 block，
调试版是 `debug_assert`，发布版就是越界写。共享层的 `PreparedRows::prepare` 早就
有「Q8_K 的宽度必须是 256 的倍数」这条检查，分组入口要跟它对齐（宽度不整除就
**拒绝**这一组，调用方退回逐投影）。

⇒ **分组给调用方加了一条新约束：scratch 的容量按「组」算，不按「投影」算。**
各读各的输入的组（`quantize_and_matmul_group_per_input`）在 scratch 里给**每个成员**
留一份激活（Q8_0 字节在 `index * n_in`、scale 在 `index * blocks`、Q8_K 块在
`index * q8k_blocks`），所以 scratch 要按「组长度 × 宽度」备 —— 比逐投影路径大
那么多倍，而**调用方沿用的是逐投影路径的那块 scratch**。
⇒ 入口**必须先查容量再索引**：不够就返回 `Err`（调用方退回逐投影），而不是越界
panic。**「拒绝」这个动作的价值就在于它能回退** —— panic 回退不了，形状不符和
格式不统一那两类拒绝也是同一个道理。
今天 Mellum 的 scratch 是**精确装满**的（8 个专家 × 896 = 7168 字节，正好），
所以这条检查走不到；但下一个接这个机制的模型（Qwen3.5 / Qwen4 的专家投影）只要
宽度或专家数变了就可能踩到 —— 而踩到的形态是**崩溃**，不是变慢。
⇒ 顺带暴露一件事：**逐投影路径自己也没有查容量**（`q8_buf[..n_in]` 直接索引），
见本文件 4.35。

### 3.16 主机侧对 kernel 工作组内存的**估算**要和 shader 的声明对齐

主机在派发一个 attention kernel 之前会看设备的 `maxComputeSharedMemorySize`：
装不下就**拒绝**（走 CPU 回退），装得下才派发。所以这个数是**能不能用设备**的开关，
不是性能参数。

⇒ **估多了：在有空间的设备上误拒。** 宽的 online attention kernel
（`attention_online.glsl`，head_dim > 128 用它）被按**窄 kernel 的公式**估算 ——
`online_shared_bytes(1, 8)` 里含着一个 `stage[1024]` vec4 数组（16 KiB），而宽
shader 里**根本没有**这个数组（它自己的 staged keys 是 `stage[32][129]`）。
⇒ shader 的实际用量 **21728** 字节，主机却要 **38112**。
差出来的 16384 字节正好把 32 KiB 的设备挡在外面：Lavapipe（CI 用的软件 Vulkan
设备）只有 32768，于是 idol 的设备注意力回归在 CI 上挂了
（`UnsupportedShape("online attention needs 38112 bytes of workgroup memory")`），
而**产品路径是好的** —— 它把 `UnsupportedShape` 当成「这台设备做不了」，退回 CPU。
⇒ **估少了：在设备上直接失败**（派发时驱动报 workgroup memory 不足）。
本次顺带补上窄 kernel 漏算的 `correction[GROUP]`（每个 group 4 字节）。

⇒ **修法不是把数调小，是把数变成 shader 的声明。** 新测试
`the_online_kernels_shared_memory_matches_their_shaders` 直接读
`shaders/glsl/attention_online_base.glsl` 与 `attention_online.glsl` 里的 `shared`
声明，把它们加起来，和主机侧的估算对比 ⇒ **shader 加了共享数组，估算就红**；
主机改了数而 shader 没改，也红。

⇒ **同样的账要对着 SPIR-V 核一遍**（`spirv-dis` 能看到 Workgroup 变量和它们的
数组类型）：GLSL 里的 `GROUP` 是编译期常量，读源码时得自己代进去。
本条的三个数字（21728 / 26880 / 47872）是从**编译产物**里读出来的，不是从 GLSL
算出来的 —— 两边一致，才算数。

⇒ **测试 panic 这次是对的**：它把估算的漂移暴露了出来。如果当时把「设备做不了」
当成 skip 放过，这个 bug 会在 CI 上静悄悄地留着（宽 kernel 在 32 KiB 设备上一直
不跑，没人知道）。⇒ **估算错的时候先怀疑估算，别给测试加 skip。**


### 3.17 算子层的 scratch 是**手写契约**：类型系统管不了，入口得自己查

算子层的三个临时缓冲（`q8k_buf` / `q8_buf` / `scale_buf`）是「调用方给一块缓冲，
入口往里写量化结果」的**手写契约**。切片的长度是运行时的值 ⇒ **编译器管不了**，
只有入口自己查。

⇒ **查的位置在索引之前，消息要指向原因。** 逐投影路径原来直接索引 `q8_buf[..n_in]`，
scratch 不够就是 **"index out of bounds"** —— 说的是症状，不是原因。现在入口先算
「需要多少」（按激活格式：Q8_0 要 `n_in` 字节 + `div_ceil(32)` 个 scale；
Q8_K 要 `div_ceil(QK_K)` 个 super-block；Direct 不需要 scratch），不够就 `assert!`
一条指向 scratch 本身的消息。
**签名保持 `()`**：改成 `Result` 要动**约 60 个调用点**（每个模型的 trunk 都有），
而这条路径**没有「拒绝之后还能算什么」的退路** —— scratch 不够就是算不出来。

⇒ **「拒绝」和「panic」是同一个洞的两种形态。** 分组入口的容量不够返回 `Err`
（调用方能退回逐投影），逐投影路径只能 `assert!`（没有退路）⇒ 所以分组入口查了容量
之后，它的**回退落点**也必须查，否则「拒绝」只是把 panic 换了个地方。

⇒ **kernel 按整块读权重时，非对齐的宽度要么拒绝、要么补齐，不能静默丢尾巴。**
K-quant kernel 按**整块**读权重的行（`row_bytes = n_in / QK_K * BLOCK_Q4K_SIZE`）
⇒ 宽度不是 256 的倍数时，**尾巴那 `n_in % 256` 项会被丢掉**，点积算出来是**错的数**，
不是报错。共享层（`PreparedRows::prepare`）与分组入口都拒绝这种宽度；逐投影路径原来
没有 —— 它在**量化器**里 panic（消息是 "buf too small"，指向缓冲区而不是宽度）。
⇒ **量化器的块数要向上取整**：它把宽度**向上**取整到整个 super-block，用整除的块数
就会少给一个 block（发布版越界写）。
⇒ 今天没有模型踩到（GLM-4 的 `n_ff=13696` 走的是 prepared 路径），但下一个走这条路的
K-quant 模型就会踩到 —— 而且踩到的是**错的数**。

### 3.18 共享内存的门槛要**按算子**列，而且**没门槛的也要有交代**

Vulkan 只保证 **16 KiB** 的 workgroup 内存（`maxComputeSharedMemorySize`），常见设备是
32–48 KiB。主机在派发前会看这个上限：装不下就**拒绝**，让调用方退回 CPU。

⇒ **门槛要按算子列，不能按家族估。** 仓库里 135 个 shader 模块，**12 个**超过 16 KiB：
在线注意力的四个变体（21728 / 26880 / 47872 / 21728）、外接 KV 那一支（26816）、
Qwen3.5 的 plain attention（16896）、Q8_0 tiled matmul 的六个变体（18432）。
⇒ **算子的 pipeline 是统一创建的**（`build_operator_pipelines` 一次性建全部），
设备装不下某个 shader ⇒ **创建失败** ⇒ **整个设备路径死掉**，而不是那个算子优雅退回。
⇒ **共享数组是「声明」的**：shader 的 `shared float scores[4096]` 不管这次派发用不用
那么多，**每次派发都要** ⇒ 门槛不能只看「这条路径用多少」。
⇒ **不在算子表里的 shader 也要有门槛**：外接 F32 KV 的注意力走的是
`attention_online_external.spv`，它是**按需加进 pipeline 表**的，不在
`OPERATOR_SHADERS` 里 ⇒ `operator_workgroup_bytes` 按下标查不到它。
它的门槛是 `online_external_shared_bytes`（`src/vulkan/ops.rs`），
检查点在**建 pipeline 之前**（`ExternalKv::new`）—— 装不下就在建会话时明确拒绝，
而不是让驱动的 pipeline 创建失败。

⇒ **没门槛的 shader 也要有交代**，否则「今天没踩到」会一直成立到有人踩到。
新脚本 `scripts/shader-workgroup-memory.py` 从 SPIR-V 量出全表
（`spirv-dis` 能看到 Workgroup 变量和它们的数组类型），
`scripts/vulkan-shaders.sh check` 对**每个** shader 核：超过 16 KiB 又不在门槛名单里的
⇒ **CI 失败**，并说明该给算子加门槛还是把 shader 改小。
⇒ **反向对照是必须的**：把 `qwen35_attention.spv` 从名单里去掉，检查立刻红。

⇒ **解析 SPIR-V 时小心 `OpTypeInt`**：`OpTypeInt 32 0` 的第一个数是**位宽**，第二个是
有符号标志 —— 取错了，整数共享数组会算成 **0 字节**（我第一次就取错了，
`q8_matmul_tiled_dp4a` 的 18432 被算成 2048）。
⇒ **交叉核对的两个来源**：GLSL 源码的 `shared` 声明（要能算常量表达式）与
SPIR-V（编译后的真相）—— 两条路给出的数必须一致。


### 3.19 标量尾部被**广播**进向量累加器 ⇒ 那一段被算 8 次

AVX2 的 Q8 内核（F32 / F16 / BF16 权重 × Q8_0 激活）逐列处理最后不足 8 列的
尾巴，而写法是：

```rust
acc = _mm256_fmadd_ps(_mm256_set1_ps(v), _mm256_set1_ps(1.0), acc);
```

`_mm256_set1_ps(v)` 把这一列的乘积**广播到 8 个 lane**，末尾的 `hsum256` 于是把它
数了 **8 遍**。19 列的回归上正确值 38、当时给出 80（差 42 = 尾部和 6 的 7 倍）。
修法是**先归约、再逐列加**：`let mut total = hsum256(acc);` 之后每个尾部列只加一次。

⇒ 触发要三件事同时成立：**浮点权重** + **Q8 激活** + **`n_in % 8 != 0`**。通用层
`quantize_and_matmul_with_scratch` 里 F32/F16/BF16 走的是「不用 Q8 激活」那一支
⇒ 只有 `matmul_prepared` 那条路（LFM2 / LFM2-MoE 的 trunk、qwen35 bonsai、
yue2/ar 的 AR 段）能碰到这三个内核。
⇒ **今天仓库里没有模型踩到**：能枚举的维度全是 8 的倍数（LFM2 n_embd 2048、
MiniCPM5 896/4864/1216、LongCat 1280、EG2 768…）。唯一「非 8 倍数」的真维度是
Omni 的 `ffn_down`（`n_in = 3420`），但那条走 **BF16 × F32** 的路（尾巴逐列处理，
本来就对）⇒ **两条路别混**。**无尾巴时逐位相同**（`hsum256` 的位置等价）⇒ 修它不影响
任何现有模型的数字。

⇒ **夹具的零值会把 bug 藏住** —— 这条比 bug 本身更值钱。旧夹具
`quantize_q8_0_into(input, n_in, …)` **只写完整的 32 元素块** ⇒ 尾巴那几列的码是 0、
scale 也是 0 ⇒ `0 × 8 = 0` ⇒ AVX2 与标量参考**相等**，测试一直是绿的。新的夹具
（`quantize_test_input`）先把输入补齐到 32 的倍数再量化，尾巴才拿到真码真 scale，
bug 才显形 ⇒ **写回归夹具时要想清楚「这条路径上被测的值是不是真的非零」**。

⇒ 同一条改动里还有一处 **UB**：`*(ptr as *const f32)` 在 2 字节偏移处是未对齐解
引用。走 GGUF 不可达（加载器强制 `tensor_alignment = alignment.max(32)`），但
`F32Kernel::from_le_bytes` 是公开 API，能喂任意偏移的切片 ⇒ 这一条是**去掉潜在
UB**（防御性），不是修一个用户可见的 bug ⇒ **两条的口径不一样，别混着说**。

⇒ AVX2 的这些测试只有 **x86** 能跑（aarch64 上那三个文件根本不编译）⇒ 靠 CI 的
"Full unit suite" 作业（ubuntu-latest = x86_64，跑整份 lib 套件）覆盖；x86 那个
作业自己跑的是**指定过滤器**（`ops::kernel::q8_0::` 等），**不含**
`ops::kernel::f32::` ⇒ 新测试是随整份套件跑的，不是随过滤器跑的。

### 3.20 反量化路径要和**点积路径**对拍；两个实现「一致地错」⇒ 对拍抓不到

Q3_K 的反量化 `dequantize_row_q3_k` 与点积 `vec_dot_q3k_q8k_scalar` 读的是同一份
字节，但布局的读法不同：每个字节装 4 个 2 位码（shift 0/2/4/6），反量化却**恒取
shift 0** ⇒ 4 个元素里错 3 个。点积路径一直是对的。

⇒ **权威在点积路径** —— 这不是新规矩，[§1](#1-浮点与量化口径) 的表里 Q3_K 一栏
写的就是「标量内核即参考」。反量化是**派生**的读法，派生实现必须与权威对拍：
用 one-hot 的 Q8_K 激活逐元素比对（`dot / 127` 就是那个元素自己的值），一个元素
一个元素地钉。main 上第 **33** 个元素就对不上（反量化说 0、点积说 1）。
⇒ 这类「同一份字节的两种读法」比的是**逐元素的对应关系**，不是聚合后的和 ——
聚合和可能碰巧对上（下面的第二种情况就是这样）。

⇒ **CPU 与设备的解码器「一致地错」⇒ 对拍抓不到**：仓库那条 weight-only 的
CPU↔设备对拍比的是同一个位平面，两边都恒取 shift 0 ⇒ **一致 ⇒ 绿**。修好 CPU
那一侧之后，两边仍然一致（仍然绿）⇒ 那条对拍对这个 bug 的**检测能力是零**，
改动前后都是。要抓它，只能引入**第三个**参照（点积路径 / 上游 llama.cpp）来钉 ——
对拍只保证「两边一样」，不保证「两边对」。

⇒ **「快路径」要按字节布局认领**：aarch64 的四行快路径用 `scalar_q4_0_bytes`
认领权重。Q5_0 误领了这个钩子 ⇒ **22 字节的 Q5_0 块被当 18 字节的 Q4_0 块读**
⇒ 步长错 ⇒ F16 scale 读成 **NaN** ⇒ 那一组输出**全是 NaN**，而且**静默**（不是
报错）。触发条件是 `rows >= 4`：decode 批量 1/2/3 行都正确，**prefill 批量 ≥ 4 行
就中招**。⇒ 认领一个钩子就是认领一份**字节布局契约**，块大小/字段顺序变了，钩子
就得跟着变。

⇒ **CI 的架构覆盖要对齐「bug 只在某架构存在」**：那个快路径是
`#[cfg(target_arch = "aarch64")]`，x86 上根本不编译 ⇒ x86 那份「整份 lib 套件」
**进不去那条分支** ⇒ 承载该夹具的测试在 x86 上永远绿。而 aarch64 的作业跑的是
`scripts/ci-aarch64-suite.sh` 的**显式过滤器名单**（不是整份套件）⇒ 新夹具所在的
测试名**不在名单里就等于没跑**。⇒ 这类只在一个架构上存在的缺陷，回归必须落在那个
架构的作业里，且要点名到具体的测试名。

⇒ **scratch 契约是手写的（§3.17），新增一种激活格式时要一并登记**：
`activation_format()` 少列了 Q5_0 / Q5_1 ⇒ `check_scratch_holds_the_activation`
对它们直接跳过（`None` = 「这个类型没有 prepared 路径」）⇒ scratch 给小时得到的是
`range end index 256 out of range for slice of length 16`（**症状**），而不是
「a 256-wide Q8_0 activation needs 256 bytes and 8 scales」（**原因**）。两处
错误路径的行为差别不在数字，在**能不能一眼看出是什么坏了**。

### 3.21 「导入文件页给 GPU」有两个**独立**的对齐条件；arena 里的 id 承载在**位模式**里

把 GGUF 映射里的整页直接导入成 Vulkan storage buffer（统一内存的机器上省掉一次
上传）时，**能不能导入一个张量**要同时满足两件事：

- 起点按 host pointer 对齐（导入的 host 指针必须对齐到
  `min_imported_host_pointer_alignment`）；
- **起点在该页内的余量**要能被设备的 `min_storage_buffer_offset_alignment` 整除
  （descriptor 的 offset 必须合法）。

⇒ 这两条**互相独立**：起点落在页中间的张量，只有当余量恰好是合法 offset 时才能
从页首导入。⇒ **哪些张量能被导入，取决于 GGUF 自己的对齐（通常是 32）和设备的
限制（16 / 64 / 256 …）** ⇒ 命中率**随设备而变**。
⇒ 推论：**「导入函数返回 Ok」不能当作「导入了」** —— 没被导入的张量只是**没有被
导入**，调用方要按「没导入 ⇒ 走老路上传」处理。写这条路径时要把这两个条件都写进
文档，并把「不符合条件的张量」当**正常情况**而不是错误。

⇒ **arena 里的专家 id 承载在位模式里**：路由 shader 用 `floatBitsToUint(id)` 写，
host 读回来是 `f32`，要靠 `to_bits()` 还原成整数。⇒ 一个「看起来是数字」的约定，
实际是**位模式** ⇒ 写成 `float(id)` 就会得到 `0x41100000` 这种巨大索引。
⇒ 跨 host/device 传整数有两条路：**位模式**（现在这条）或**u32 区域**；选哪条都
行，但**必须写下来** —— 这个约定在 shader 与 host 两边各有一份实现，没有注释时
两边很容易走岔。

⇒ **原地覆盖映射内存之前，先让设备读完**：`write_mapped_bytes` 的契约是「调用方
保证设备不再读这块区域」。让这条契约成立的是**同步的 fence 等待**（提交命令后等
fence，60 秒超时）⇒ 「提交并重开」不是「提交」，是「提交并等到完成」。
⇒ **「提交」与「提交并等待」在代码里必须看起来不一样**（方法名/文档/返回时机），
否则覆盖的时机就没人说得清了。

⇒ **fence 错误要分类，但「分了类」不等于「分得开」**：现在是 timeout / 分配失败
（host 与 device 两侧）/ 其它三类，而 **device loss 没有自己的变体**，它和普通的
fence 失败一起落在 `FenceWaitFailed(vk::Result)` 里。⇒ 处置上这两者完全不同
（device lost 之后整条设备路径都不可用），要判别就得再 match 一次 `vk::Result`。
⇒ 结论：**分类表要按「调用方会怎么处置」来分，而不是按「错误来自哪里」来分** ——
按来源分出来的两类，调用方还是得自己拆。

### 3.22 「慢」和「不能跑」是两件事：软件 ICD 该拒绝还是该放行，取决于**谁在要设备**

`ComputePolicy::context()` 过去把软件 Vulkan ICD（lavapipe / llvmpipe）当作
「不是加速器」直接报错 ⇒ **在只有软件 ICD 的机器上，`--compute vulkan` 连启动都
过不去**。但软件 ICD 是**把 shader 跑在宿主 CPU 上**：它比 AVX2/FMA 核慢，却
**跑得起来**。⇒ **慢与不能跑是两件事**，把「慢」写成「不能跑」，等于把一条能用的
路堵死。

⇒ 现口径（`src/compute/mod.rs`）：

| 策略 | 软件 ICD 上的行为 |
|---|---|
| `--compute vulkan`（严格） | **照用**软件设备，打一行 `compute requested=Vulkan backend=SoftwareIcd note=slower than the CPU kernels hint=use --compute auto for the CPU path`，然后继续跑 |
| `--compute auto`（自动） | **仍留 CPU**（那里设备不是用户要的那条路），只把 reason 改成「比 CPU 核慢」 |
| `--compute cpu` | 不碰设备 |

⇒ **自动策略不能跟着放行**：自动策略的整个意义是「挑更快的那条路」，而软件 ICD
**永远不是更快的那条** ⇒ 放行它等于把默认路径改成慢几十倍。⇒ **要设备的是用户，
所以放行与否也按「谁在要」分**。

⇒ **提示语要写「慢在哪、还有哪条路」**：只说「比 CPU 慢」不够 —— 用户在
`--compute vulkan` 下拿到的不是错误，而是**一台慢几十倍的设备**；提示语是这个
契约唯一的出口 ⇒ 一行里同时给出**事实**（SoftwareIcd）与**出路**
（`hint=use --compute auto for the CPU path`）。

⇒ **被跳过的探针不改数值，只改闸门**：三个要求 F16 **逐位相等**的探针
（`check_attention_scores_match_cpu_reduction` / `check_softmax_f16_rounding` /
`check_attention_value_reduction`）在软件 ICD 上跳过 —— llvmpipe **不融合乘加**，
F16 舍入本就不同 ⇒ 要求逐位相等就是在要求「两台机器的舍入结构相同」（§1.1）。
⇒ 但**闸门变松的后果要单独算**：qwen3/qwen35 的整机 Vulkan session 在软件 ICD 上
从「被拒 → 回落 CPU」变成「在软件设备上跑」⇒ **更慢、且舍入与 CPU 不同** ⇒
F32 容差探针（`check_qwen3_f32_kv_contract`）必须照跑，它是那道闸门剩下的部分。

⇒ **逐算子 offload 的闸门没动**：`gpu_matmul_active()` 在软件 ICD 上仍为 `false`
⇒ 整机 forward 在软件设备上、逐算子 matmul 仍留 CPU ⇒ **混合后端**。⇒ 「软件 ICD
能跑」这句话只对**显式策略**成立。

### 3.23 运行时自带的采样默认值：**声明 `top_k` 就是改既有端点的默认行为**

`RankedSampling.top_k` 从 `bool` 变成 `Option<usize>`（`src/ops/generation_runtime.rs`）：

| 值 | 含义 | 端点行为 |
|---|---|---|
| `None` | 这个 runtime 不声明自己的 `top_k` | 端点不下发 `top_k`，采样器取 `SamplingParams::default().top_k`（= 1） |
| `Some(n)` | 这个 runtime **自带**默认值 `n` | 端点在用户**没指定** `top_k` 时下发 `n` |

⇒ **`Some(0)` 与旧的 `bool = true` 等价**（旧的 `unwrap_or(0)`），所以既有唯一覆盖它
的 runtime（MiniCPM5）行为**逐位不变**；其余 runtime 的 `None` 与旧的 `false`
也等价。⇒ **今天没有回归，但契约变了**：从 `bool` 到 `Option<usize>` 的收益是
「模型可以声明自己的默认值」，代价是**「声明」这个动作本身会改既有端点的默认
采样**。

⇒ ⇒ **写新 runtime 时的规矩**：`Some(n)` 不是「我支持 top_k」，而是「**我的默认
top_k 是 n**」⇒ 一旦填 `Some(19)`，既有端点（CLI 与 HTTP）在用户没给 `--top-k`
时就会按 19 采样，而**用户没要求过这件事** ⇒ 这属于**改既有端点的默认行为**，
要在 PR 里点名，而不是当成「模型的能力声明」。

⇒ **对称的坑在 `top_p`**：`sampling_support` 的判定同样从布尔改成了按字段判定 ⇒
将来出现「声明了 `top_k` 但没声明 `top_p`」的 runtime 时，端点会下发 `top_k`
而旧代码不会 ⇒ **新增字段的默认值要按「老代码会怎么做」来定**，不是按「新代码
想怎么做」来定。

### 3.24 采样链的**顺序**是契约：nucleus 必须在加温**之前**算

设备采样的 `top_p` nucleus 与 CPU 侧口径不同。查下来**方向和当初记的相反**：不是
设备要改，是 **CPU 侧那个 sampler 写错了** —— 设备那一侧一直是对的。

* CPU 侧 `src/ops/sampling.rs` 的 `sample_llama_cpp`（llama.cpp 口径）**先**做
  `logits *= 1.0 / temperature`，第 4 步的 top_p nucleus 因此是对**已加温**的
  logits 做 softmax；
* 设备侧 `shaders/glsl/sample_pick.comp` 的 `locate(pc.top_p, 1.0, true)` 传的是
  **1.0** ⇒ nucleus 用的是**未加温**的分布。

**判据是上游的链顺序**：仓库钉住的那份 llama.cpp（`target/llamacpp-b96806d`）默认
sampler 列表是 `PENALTIES → DRY → TOP_N_SIGMA → TOP_K → TYPICAL_P → TOP_P → MIN_P
→ XTC → TEMPERATURE` ⇒ **top_p 在 temperature 之前** ⇒ nucleus 是**未加温**的
softmax。而 `llama_sampler_temp_impl` 只对**保留下来的候选**除温度。

⇒ CPU 侧错了两处：

1. **温度加得太早**：nucleus 之前就把 logits 除了温度 ⇒ top_p < 1 且 temperature ≠ 1
   时保留的 token 集合与上游不同（上游加得越早分布越尖，nucleus 越小）。
2. **nucleus 之后候选里存的是概率而不是 logits**：那段代码把 `candidates` 的第二项
   原地改写成 softmax 概率，紧接着又对**概率**做了一次 softmax ⇒ 最后抽样的分布是
   `softmax(softmax(logits))`，不是上游的 `softmax(logits)`。

**修法**（`src/ops/sampling.rs`）按上游的顺序重排：top-k（按 logit 降序）→ top-p
（对**未加温**的 logits 做 softmax，按 logit 降序累加概率，`cum >= p` 时截断，
**候选保留 logits**、概率另算一份只用来判 nucleus）→ 温度（只对留下来的候选除
温度）→ 最后对（已加温的）logits 做 softmax 并按累积概率抽。

**钉住**：新增 `the_nucleus_is_computed_before_the_temperature`（`logits = [10, 9.5, 9.4]`、
`temperature = 0.1`、`top_p = 0.8`：未加温的 nucleus 是**三个** token，已加温的是
**一个** ⇒ 只有未加温那一种口径才可能抽到第二个 token），外加一条「没有 nucleus 时
温度照样到达每个候选」的对照。

**影响面**：`sample_llama_cpp` 是共享的 CPU sampler（llama 一族、edgeinstant、dory、
falcon_h1、nemotron_h、lfm2moe/lfm3 等），而 llama 一族的默认 `top_k = 40` /
`top_p = 0.95` ⇒ **默认档就带 nucleus** ⇒ 只要 temperature ≠ 1，抽到的 token 就
可能变（MiniCPM5-1B Q8_0，5 段提示 × 5 档温度 = **25 组全部不同**）。

⇒ **教训**：**采样链的顺序是契约，不是实现细节**。要抄上游，就照着上游的
**链顺序**抄，别照着「数学上等价」的直觉抄 —— 「先加温再算 nucleus」在数学上
也说得通，但它换了一个分布。⇒ 尤其要注意**「先算出来的中间量被就地改写成另一种
量」**这种写法：`softmax` 的概率被写回候选槽，再被 `softmax` 一次 ⇒ 两次 softmax
叠在一起，而每次 softmax 都悄悄改了变量的含义。⇒ 写这类链时，**每个中间量的
类型与含义要写在代码里**，不是只在注释里。

⇒ **顺带一条方法论**：**夹具会把差异所在的那一维固定住**。设备采样的测试
（`device_sampling_handles_tail_tokens_and_repetition`）**所有 top_p 用例的
`temperature` 都是 1.0** ⇒ 两个口径在 temperature = 1 时**恰好等价** ⇒ 测试恰好
绕开了差异（与「夹具的零值把 bug 藏住」同族）。⇒ **对拍用例要挑那个让两条实现
分得最开的参数值**，不是挑一个「通过」的值。

### 3.25 「有没有门」与「跑哪个 kernel」是两件事，别塞进同一个 `if`

`Qwen3Ops::record_cached_attention` 是**共享算子**（main 上唯一的生产消费者是
Aion，MiniCPM5 是第二个）。它的两个可选区域是：

* `regions.gate` —— 每个 (row, head, dim) 一个 sigmoid 门；
* `regions.partials` —— 成对头的分区 kernel 用的暂存区。

main 上曾有一条校验「有 gate 就必须给 partials」，#359 在 `cbd75d49` 里**把它去掉**，
并把单测从「gate 与 partials 绑定」改成「两者解耦」。**为什么去掉是对的**：
`shaders/glsl/cached_attention.comp` 的普通 kernel 自己就会施加门 ⇒「有 gate、
没有 partials」走的是普通 kernel，**门照样被施加**，数值正确；而 main 那条校验会
**拒掉这个本来正确的用法**。

**真正的缺口**不在有没有那条校验，而在**合并后的契约只由单测守着**：函数签名、
文档注释、类型上**一个字都没说**「gate 与 partials 相互独立」⇒ 下一个调用者很可能
照着 main 那条校验的印象，以为「有 gate 就必须给 partials」。

**修法**（`src/vulkan/ops/cached_attention.rs`）：

1. **字段各自写明自己的角色**：`gate` 是「由跑着的那个 kernel 施加的门，因此与
   `partials` 相互独立」；`partials` 是「成对头分区 kernel 的暂存区，它决定跑哪个
   kernel，不是门的必要条件」。
2. **把「跑哪个 kernel」变成一个能问的问题**：`CachedAttentionShape::kernel(
   &regions) -> AttentionKernel`（`Ordinary` / `Paired`）—— `Paired` 的条件是
   「有 gate **且**有 partials **且** `paired_heads()`」⇒ dispatch 里那个分支改成
   问它。
3. **`paired_heads()` 写清楚它要什么**：分区 kernel 处理**成对**的查询头 ⇒ 头宽 128
   且每个 KV 头的查询头数是偶数。

**钉住**：`the_gate_and_the_partials_are_independent`（**不需要设备**）断言四种组合
各自的 kernel；设备那条
（`gated_cached_attention_handles_causal_tails_partitions_and_wrapped_kv`）里也加了
「有 gate、没有 partials ⇒ 走普通 kernel」的断言。

⇒ **教训**：**共享算子的可选参数之间的依赖关系，要么在类型/签名里表达，要么写进
文档注释**——只写在单测里等于没写，下一个调用者只会看见签名。⇒ 更进一步：
**把「选哪个实现」变成一个能问的函数**，而不是把判断条件塞进 dispatch 的 `if` 里
—— 后者会让「这一维决定什么」只存在于分支的形状里。⇒ 还有一条：**一条会拒掉
正确用法的校验，比没有校验更贵**（它把一个合法组合变成报错）。

### 3.26 device loss 要有自己的错误变体，且「退回 CPU」只在一个地方发生

#403 把 fence 等待的错误分了类：timeout ⇒ `Timeout`，host/device 两侧的分配失败 ⇒
`OutOfMemory`，其余 ⇒ `FenceWaitFailed(vk::Result)`。**缺口**：**device loss 落在
`FenceWaitFailed` 里**，与普通的 fence 失败混在一起。

**两者的处置完全不同**：device lost 之后**整条设备路径都不可用**（后续的每一次提交
都会失败），而「这次 fence 没等到」可能只是慢 ⇒ 调用方要判别得再 match 一次
`vk::Result`。

**修法**（`src/vulkan.rs`）：

* `VulkanError::DeviceLost` —— 新变体（`Display` 是「The Vulkan device was lost」）；
* `VulkanError::is_device_lost()` —— **一处**判断：`DeviceLost` 变体，或者
  `FenceWaitFailed(ERROR_DEVICE_LOST)`（旧代码可能已经把 device loss 塞进了
  `FenceWaitFailed`，那个形状也要认）；
* `fence_wait_error` 把 `ERROR_DEVICE_LOST` 映射到新变体；
* `submit_error` —— **提交**那条路也用同一套分类（以前 `queue_submit` 的失败一律是
  `InitFailed(error.to_string())`）⇒「设备没了」在哪儿被发现都是同一类；
* `device_lost()` —— 取到 device loss 时**顺手拉下进程级的闸门**（`mark_gpu_broken`）
  ⇒ `auto` 策略下一次拿设备时直接退回 CPU（`ComputePolicy::context` 读的就是这个
  闸门），而**不是**让每一次投影各自失败。

**钉住**：`a_device_loss_has_its_own_variant_and_trips_the_breaker` —— fence wait 与
submit 两条路都给出 `DeviceLost`，且**闸门被拉下**；对照：timeout、显存不足、
初始化失败**不是** device loss，也**不拉闸门**（它们可以重试）。

⇒ **教训**：**「资源已经死了」和「这次没成」必须分成两类错误** —— 前者的处置是
「换个地方接着做」，后者是「可以再试一次」。⇒ **当一个资源死后整条路径都不可用时，
「换地方接着做」这件事必须在**一个地方**发生一次**（闸门），而不是让每个调用点
各自判断一次、各自重试 ⇒ 否则每个调用点都会长出自己的一套启发式。

⇒ **顺带**：这次改动把 host 侧的 `ERROR_OUT_OF_HOST_MEMORY` 也归进了 `OutOfMemory`
（原来只有 device 侧）⇒ 两侧现在对称。

### 3.27 arena 的**总量**上限会把输出预算变成硬上限

设备的常驻解码器（`src/vulkan/dense.rs`）给 KV 缓存开**一段 arena**，而 arena 必须
≤ 卡的 `maxStorageBufferRange`。arena 随**容量**（提示词 + 输出预算）线性增长 ⇒
**输出预算**在设备上有了硬上限（RTX 3060 Ti，`maxStorageBufferRange` =
4 294 967 295）：

| 量 | 修之前 |
| --- | --- |
| arena 每 token 的开销 | ≈ 233 KB（**F32** 的 KV 缓存：28 层 × 1024 元素 × 4 B × 2 = 229 376 B，加上注意力分数） |
| arena 的固定部分 | ≈ 22 MB |
| 装得下的容量 | ≈ 18 300 token |
| 装得下的输出预算 | ≈ 17 600 token |

实测的边界：`--max-tokens` 2 048 / 4 096 / 8 192 / 16 384 / 17 600 **通**，17 800 /
19 000 / 22 000（默认）**不通**（`Vulkan arena exceeds max_storage_buffer_range`）。

**根因（第一半）**：arena 的 `kv_k` / `kv_v` / `kv_delta_*` 四个区域是 `f32_region`
—— **不管会话的 KV 格式是什么，都按 F32 分配**。而 CLI 的默认 KV 格式本来就是
**F16**（`--kv-cache` 缺省是 `f16`）⇒ 那 2 倍的字节**什么都没买到**。

**修法（第一半）**：让这四个区域按 **KV 自己的格式**分配，并让读写两侧认得这个
布局（`kv_write.comp` 本来就有 `kv_is_f16`；`attention_scores.comp` 多一个
`kv_is_f16`，开了之后 key 从打包的 F16 里取，不再对 F32 做 `round_f16_rte` ——
**F16 再舍到 F16 是恒等** ⇒ 两条路算出的数**一个不差**；KV 增量读回主机那一步
`read_f16` 按 F16 解包）。

**修法（第二半，2026-12-27）**：F16 的 KV 缓存按**层**分到 arena 之外的 buffer 里
（`ExternalKvCache`，`src/vulkan/ops/external_kv.rs`）：每层一个 buffer，先放该层的
key、再放该层的 value，**布局与 arena 里那份一模一样** ⇒ 注意力读到的是同一串数。
arena 里于是只剩**注意力的分数**与激活，**不再随容量增长**。

**修完之后**（同一张卡，dots.scribe-mini，`--compute vulkan`）：默认那一档的输出
预算上限 **≈ 35 000 token**（容量 ≈ 35 900），每 token 的开销从 ≈ 233 KB 降到
≈ 118 KB；`--max-tokens` 22 000（默认预算）/ 30 000 / 33 000 / 35 000 **通**，
35 500 仍不通。**行为没变**：三段录音 × 两个包在设备上的答案与主机**逐字相同**。

**`--kv-cache f32` 那一档**不变（它的缓存本来就是 F32，arena 没变，上限仍是
≈ 17 600 token）—— 那一档要的是「设备与 CPU 的 F32 缓存逐位一致」，不能改成 F16。

**逐位相同的证据**：一个设备上的对拍（`external_kv_cache_matches_the_arena_attention`）：
同一串 key/value 分别写进 arena 的缓存与外部的缓存，两条路的注意力输出、主机读回的
delta **逐位相同**（`to_bits()` 相等）。

⇒ **教训**：**arena 是一个「总量受限」的池子**（`maxStorageBufferRange`）⇒ 任何
**随容量线性增长**的东西放进它，都会变成**输出预算的硬上限** ⇒ 而「输出预算装不下」
这个错误看起来像「显存不够」，实际上卡的是**另一个上限** ⇒ 报错的措辞要能让人
分清是哪一条。⇒ 两条修法各有代价：**按格式分配**（省一半，但要求读写两侧都认得
那个布局）比**挪出 arena**（彻底解耦，但要求搬出去的那份**布局一模一样**，否则
注意力读到的是另一串数）便宜 ⇒ 先做前者。⇒ **挪出去的时候，「布局一模一样」不是
「语义一样」**：F16 装两个进一个 word、F32 不装，两边只要有一个对不上，注意力
读到的就是不同的数，而这种错**不会报错**，只会让输出变差。

**关联**：`src/vulkan/ops.rs`（`build_rows_with_attention`、`record_attention_rows`、
`read_f16`、`KvPlacement`）、`src/vulkan/ops/external_kv.rs`、
`src/vulkan/dense.rs`、`shaders/glsl/attention_scores.comp`、
`shaders/glsl/kv_write.comp`、`shaders/glsl/*_narrow.glsl` 与 `shaders/glsl/*_external.comp`、
`src/models/qwen3/trunk/session.rs`、`docs/develop/DOTS_SCRIBE.md` §4.2 与 §5.1。

### 3.28 「旋钮被接受但被忽略」是一类 bug：采样旋钮要一路送到采样器

（roadmap 里那条「部分文本解码器仍会忽略重复惩罚或温度大小」结案）

**现象**：CLI 接受 `--repetition-penalty` 与 `--temperature`，但有几条路径**收下就丢**：
参数写成 `_repetition_penalty`（Rust 里 `_` 前缀 = 故意不用，**编译器不报**），或者
签名里根本没有这个参数。用户以为旋钮在起作用，实际上什么都没发生。

**怎么找出来的**（这三条是可复用的办法）：

1. **按「参数名下划线前缀」搜一遍** —— `grep -rn "_repetition_penalty" src/`：
   Rust 的 `_name` 是「收下但不用」的唯一标记，编译器与 clippy 都不提醒；
2. **按「CLI 派发表」对一遍** —— `src/app/text/generation.rs` 里每个 arch 分支把哪些
   旋钮传了下去、哪些没传，那张表就是答案；
3. **按「共享实现有没有这个入口」对一遍** —— `ops::sampling::apply_repetition_penalty`
   是仓库里那一份实现；谁没调它，谁就是丢的那条路。

**这次收下的七处**：

| 入口 | 之前 | 现在 |
| --- | --- | --- |
| `lfm2::run_inference_stream`（lfm2 CLI 与 lfm2 vision 都走它） | `_repetition_penalty` ⇒ 丢 | 计数 + 施加 |
| `run_multimodal_with_video_ref`（图像/音频/视频那条链一路带着它走到这里） | `_repetition_penalty` ⇒ 丢 | 转发 |
| `tts_bridge::run_multimodal_with_video_capture_text` | `_repetition_penalty` ⇒ 丢 | 转发 |
| `run_shared_inference`（Qwen3-VL） | 签名里没有 | 收下并施加 |
| `spark::run_inference`（Spark 2.5 的 CLI 与 HTTP） | 签名里没有 | 收下并施加 |
| `run_multimodal_with_video_ref` 里的 **Qwen3.5 混合解码循环** | 参数转到了，**循环自己不用** | 计数 + 施加 |
| `app::text::runtime::HybridTextRuntime`（Qwen3.5 的 HTTP） | `sample_step` 不知道有惩罚 | 收下并施加 |

多模态与 TTS bridge 的共同下游 `run_qwen3_family_multimodal` 也没有这个参数 ——
它调 `Qwen3Model::generate`，而 `generate` 把惩罚**写死成 1.0**（= 不惩罚）⇒ 给
`Qwen3Model` 加了 `generate_with_repetition_penalty`（走同一条 `generate_with_asr_trace`），
多模态那条链改调它。

⇒ **「转发到某一层」不等于「那层会用它」**：`run_multimodal_with_video_ref` 这个函数里
有**两条**解码 —— 一条是 Qwen3-VL 家族的（走 `run_qwen3_family_multimodal`），另一条是
**Qwen3.5 的混合解码循环**（自己 `session.step()` + 自己抽样）。把参数转进函数、再转给
第一条，**第二条照样丢** —— 而 Qwen3.5 的 CLI **文本**路径走的正是第二条（它复用多模态
栈，只是没有图）。⇒ 一条链上有几个解码出口，就要接几个出口；**按「函数」查不够，要按
「抽样点」查**（`grep -n "sample_token\|argmax" src/`）。

⇒ **不支持的组合要显式拒绝，不要静默忽略**：Qwen3.5 的投机解码三条路（`--mtp-draft` /
`--dspark-model` / `--ngram-draft`）在 **session 内部**解码，session 里没有惩罚这一说 ⇒
带惩罚的请求现在**显式报错**（"--repetition-penalty is not supported with speculative
decoding"），而不是继续假装支持。仓库里已有同款门控（"--mtp-draft needs greedy decoding
(--temp 0)"、"speculative decoding requires a text-only prompt"），这是同一个约定。

⇒ **CLI 与 HTTP 是两条链，要各查一遍**：Qwen3.5 的 HTTP 适配器
（`app::text::runtime::HybridTextRuntime`）自己抽样（`sample_step`），**没有**走 CLI
那条循环 ⇒ CLI 修好了不代表 HTTP 也修好了。这条适配器的 `sample_step` 现在也收下惩罚
（签名多了 `repetition_penalty` + 计数），与 CLI 同一口径；仓库里其它 HTTP 适配器
（llama / qwen3 / lfm2moe / lfm3 / inkling2 / mellum / dory / nemotron_h / falcon_h1 /
edgeinstant / minicpm5 / spark）本来就都应用惩罚 —— 这一条是那批里**唯一**漏的。

**口径三条**（与仓库里已有的解码器一致）：

- 惩罚只算**已生成**的 token，**不算提示词**（dory / nemotron_h / falcon_h1 / qwen3 的
  session / `LlamaSampler` 都是这样）；
- 复用共享的那一份实现 `ops::sampling::apply_repetition_penalty`，不另写一份；
- Spark 的**预填步**会采样出随后被丢掉的 token ⇒ 计数由**调用方**持有（session 不持有），
  否则预填会污染计数。

**顺带一条：温度要真的缩放 logits。** Spark 的 `sample_token` 正温度下只切换到采样，
没有缩放 ⇒ `--temp 0.6` 与 `--temp 1.0` 抽的是**同一个分布**。修法是在 softmax
**之前**缩放（`l * (1/T)`）；softmax 自己减 max，所以 `softmax(l/T)` 与共享采样器那份
`((l - max)/T).exp()` 只差一个末位，而 Spark 用的是自己的近似 softmax，本来就不与仓库
那份逐位相同 ⇒ 这个差不在契约里。

⇒ **教训**：**「声明了旋钮」与「旋钮生效」是同一件事的两半** —— 声明在 CLI 那一侧，
生效在采样器那一侧，中间隔着好几层转发。**每加一个旋钮，要顺着派发表走一遍到底**，
而不是看最上面那层接住了没有。⇒ 这一类缺陷的通用形态就是**「中间某层把参数改名叫
`_x`」**，而 Rust 对此**完全沉默**。

⇒ **温度的默认不是 0**：文本 CLI 的默认温度是 **0.6**（`resolve_cli_generation_options`，
音频那条才是 0.0）⇒ 一条「温度没生效」的路径，**默认输出就是错的**（抽的是 T=1 的
分布），而且改它**会改默认输出** ⇒ 这种修复要单独一个提交，并把默认输出的变化写清楚。

⇒ **验收要挑能复现的模型**：Spark 的采样用 `rand::random()`（不按提示词播种）⇒ 输出不
逐次可复现 ⇒ 改温度没有可比的基线；lfm2 家族的采样按 token 历史播种 ⇒ 贪心档逐字
可复现 ⇒ 端到端对照用 lfm2，Spark 用**固定 logits** 的单元测试。

**端到端对照**（本机 Intel Core Ultra 5 125H）：

- lfm2（LFM2-350M-Q8_0，`--temp 0`）：改之前 `--repetition-penalty 2.0` 与默认输出
  **逐字节相同**；改之后不同。
- Qwen3.5（Qwen3.5-0.8B-Q8_0，`--temp 0`）：改之前 `--repetition-penalty 2.0` 与默认
  输出**逐字节相同**；改之后不同（`1. **Red** / 2. **Blue**` ⇒ `1. **Red** /
  2.**Blue***`）。

**关联**：`src/app/text/generation.rs`（CLI 派发表）、`src/app/text/multimodal.rs`、
`src/app/text/tts_bridge.rs`、`src/app/text/runtime.rs`（HTTP 适配器）、
`src/models/lfm2/trunk/forward.rs`、
`src/models/spark/trunk/forward.rs`、`src/models/spark/trunk/runtime.rs`、
`src/models/qwen3/trunk/forward.rs`、`src/ops/sampling.rs`、
`docs/usage/spark.md` §4、`docs/usage/qwen35.md`、`docs/usage/qwen3.md`。

---

## 4. 流程与工具

### 4.1 默认线程数上限 8 是**护栏**，不是调优常数

`DEFAULT_THREAD_CAP = 8`（`src/app/cli/helpers.rs`），`--threads` 不指定时取
`available.clamp(1, 8)`；**显式 `--threads` 不设上限**（`resolve_thread_count` 对显式值
原样返回）。

**为什么不自动猜**：在四台机器上实测过曲线（4 P 核 + 8 E 核 + 2 LP 的 Core Ultra 5
125H、16 核的 13700K、X925+A725 等），每台的峰值线程数不同（12、8、16），且每条
曲线**各有各的上限**，过了就倒退 ⇒ 没有一个常数能同时拟合，而从一台机器抄来的数字在
下一台上就是错的。8 这条线在每一台上都在**过订阅那一侧之前**。

⇒ **要换线程数用 `--threads`（显式值不设上限），要测新机器的曲线用
`scripts/thread-sweep.sh`。** 注释与两条测试（`explicit_threads_are_not_capped` /
`the_default_clamps_to_the_cap_and_to_the_host`）把这条口径钉在代码里。

### 4.2 `Default` 的零值不成立时才该用 `new()`

仓库的分工应是 `new(args)` = 真构造函数（可带参、可 `Result`），
`::default()` = derive-`Default` 类型的零值，两者不互换。

反例：`AukOptions` 的 derive `Default`（`sway_sampling_coef` derive 出 `None` ⇒ 均匀
网格，而上游默认是 `Some(-1.0)` ⇒ **另一条时间网格**；`steps` / `sample_rate` /
`duration_sec` derive 出 `0`）—— **「`Default` 的零值不成立」时才真该用 `new()` 或
干脆不给 `Default`**（那条的处理见 §4.26）。

> **2026-12-13 更正**：本节原来举的反例是 `KvFormat::default() = F32`（「与 CLI 实际
> 想要的 F16 相反」）。**那条前提已经过期** —— #374（`e8dc3a67`，2026-12-11）把默认
> 改成了 **F32 KV**（现在是「F32 KV（CLI 默认）」）⇒ `KvFormat::default()` 现在
> **与** CLI 的默认**一致**，不再是反例。而且 `KvFormat::default()` **一个调用点都没有**
> ⇒ 那个 derive 是**死的**，风险只是「下一个人写了 `..Default::default()`」。
> ⇒ 本节现在的反例换成了 `AukOptions`（§4.26），`KvFormat` 只作为「`#[default]` 的
> 变体要与 CLI 的默认一致」这一条的**正面例子**留下。

**但删 `new()` 之前要看字段可见性**：`DacState` 与 `Lfm2MoeSampler` 的字段都是私有的，
模块外**写不出**结构体字面量 ⇒ 删掉 derive 就等于把 `new()` 原样请回来。故保留
derive，只删 `new()`：零值仍然只有一个名字（`::default()`），而 `new(args)` 这个位置
空着留给以后真需要参数的构造器。

（这条判据后来被真的用上了：**字段是 `pub` 时，删掉 `Default` 不会把 `new()` 请回来**
——见 §4.26 的 `AukOptions`。）

### 4.3 `AukOptions` 的 derive `Default` **不是** pipeline 的默认值

`AukOptions` derive 了 `Default`，但 derive 出来的值不是任何一条合法 recipe：
- `sway_sampling_coef` derive 出 `None` ⇒ 均匀网格，而上游 `infer_auk.py` 的入口
  默认是 **`Some(-1.0)`**（`src/app/diffusion.rs` 与 `src/app/server/auk.rs` 都是
  `auk_sway.or(Some(-1.0))`）⇒ 谁写 `..Default::default()` 谁就悄悄换成**另一条时间
  网格**；
- `steps` / `sample_rate` / `duration_sec` derive 出 `0`。

⇒ 要么手写一个与 pipeline 一致的 `Default`，要么改成构造期必填的 builder，让漏填
**编译不过**而不是**跑出别的数值**。

### 4.4 arch 接入要在**三个**公共入口各报到一次，漏了不报错

`Falcon-H1` 适配 CLI 后用 `/v1/chat/completions` 失败（`Architecture "falcon-h1" is
not supported by the server text endpoints`）。排查发现一个 arch 要为**三个公共入口**
各报到一次，且漏了不报错：

| 入口 | 位置 |
|---|---|
| CLI | `src/app/text/generation.rs` `} else if arch ==` |
| HTTP runtime | `src/app/text/runtime.rs::build_text_runtime` |
| HTTP prompt | `src/app/server/api/tools.rs::is_qwen35` / `llama_family` |
| JEV | `src/app/jev/single.rs` `match &*arch` |

维护者的比喻：**公共层是「插口/门牌」，用户只面对任务（传文本/图片 → 拿结果），不关心
背后是谁**。而当前 registry 全是 `match arch`——按施工队组织，不按门牌组织。

**三层拆解**：`TextRuntime` / `JevScorer` trait 已存在且健康（不用动）；HTTP 的公共
API 本来就按任务分（已经对了）；**唯一真痛点是 3 个手写 `match arch` 的登记处**。

**为什么用户问「falcon 为什么 HTTP 不能用」，答案是「adapter 没写」（工作量问题），
不是「架构缺插口」**——接口在，只是没插。

**将来的落地设计**（设计已定稿，暂不实施）：
1. `src/core/loader.rs`：把 `model_config_from_source` 里的 `matches!(...)` 改成
   `pub const SUPPORTED_ARCHES: &[&str]` + `contains` ⇒ 新 arch 必须先加进 const；
2. `tests/arch_coverage.rs`：遍历 `SUPPORTED_ARCHES`，断言每个 arch 在 CLI / HTTP /
   JEV 三个 dispatch 都有**显式**答案（`Supported`，或在带原因注释的「故意不支持」
   白名单里）；
3. CI 加**独立 job**（不能并进 `cargo test --lib`——那 19 个 pre-existing failures 会
   把它染红）：
   ```yaml
   arch-coverage:
     steps:
       - run: cargo test --profile release-fast --lib arch_coverage
   ```

**触发条件**（满足任一才启动实施）：arch 数量 > 25，或新 arch 接入频率 > 每月 1 个
（「报到 3 次」成为真瓶颈），或 omni 模型落地（届时 I/O 抽象自然重塑 capability
定义，**那时做才是顺势而为**，今天钉死的 slot 只会碍事）。

### 4.5 JEV 候选超过 26 个只能**分组多趟**，不能换数字 label

打分器每个候选只读**一个** logit，而那个 logit 是 label **第一个 token** 的 logit ⇒
同一趟里的 label 必须**首 token 两两不同**。字母 `A..Z` 满足（26 个单 token），数字
**不满足**：Qwen3 的 tokenizer 里 `1..=255` 有 **246 个不是单 token**（只有 `1`..`9`
是），而且有 **9 组**共用同一个首 token（`1`/`10`..`19`/`100`..`199` 等）⇒ 改成数字
label 会让打分器把两个候选当成一个，**静默算错**。实测见 `tests/jev_label_tokens.rs`。

⇒ 候选多于 26 个时**分趟**：每 26 个一趟（同一 context、同一 question、候选的一段），
prompt 形状与 label 仍是 `A..Z`；各趟优胜者再互相打一趟，最后一趟定胜负。
详见 [`docs/usage/jev.md`](../usage/jev.md) §3.4。

### 4.6 补偿 exp 在 DiT 侧不值得（已回退）

试过给 `softmax.comp` 加 `exact_exp` push 位、让 Z-Image DiT 走单精度 Horner
（`exp_cheap`），结论是**回退**：
- **性能几乎没赚**：attention 相位只从 17.6 s 到 16.7–17.1 s（512，4 步）。同一个
  shader 里编进两套实现后，热循环里那个 select 把省下的算术吃掉了。
- **数值代价可测**：DiT GPU 输出与同分支 CPU 参考的 PSNR 从 37.66 dB 降到 31.62 dB
  （mean|Δ| 1.76 → 2.47，256×256 八步 seed 42）。

复现数据与完整推导见 [`ZIMAGE_OPTIMIZATION.md`](ZIMAGE_OPTIMIZATION.md)。

### 4.7 设备 Q8_0 kernel 超过 PyTorch CUDA 的 130 GB/s

在 aarch64 上，PyTorch CUDA bf16 跑到 130 GB/s（29.4 tok/s，33.9 ms/token），而
**同一个仓库的设备 Q8_0 kernel 达到 124 GB/s**（24.5 tok/s，40.8 ms/token）⇒ 设备
路径**已经比官方 CUDA 快**，差距只来自 F16↔Q8_0 的格式差异与 kernel 选择。

**这推翻了「设备路径慢是因为实现不好」的判断**——真正的瓶颈是**设备被别的租户占着**
（另一个租户占 82.7 GB 统一内存时，CUDA 路径根本跑不起来）。

### 4.8 `cargo build --all-targets` 曾在 main 上就失败

**已修**（PR #217）：`Cargo.toml` 给 6 个目标补上 `required-features`（5 个 example
要 `vulkan`，`nemotron3_nano_moe` 要 `parity-trace`）。`.github/workflows/ci.yml` 的
Vulkan job 加了两条 `cargo check --locked --all-targets`（默认特性 + 全特性各一条），
这类断裂从此当场变红。

**注意**：example 文件顶部虽有 `#![cfg(feature = "vulkan")]`，但那样整个 crate 会被
cfg 空、`main` 消失，反而报 E0601 ⇒ 必须用 `required-features` 而不是文件内 cfg。

### 4.9 llama trunk 的 per-token 循环审计：结论是「已经全是 SIMD」

逐个审计 `src/models/llama/trunk/forward.rs` 里 per-token × per-layer 的算子：
RMS norm grouped、Q8_0 / Q8_K 量化、BF16 × Q8 matmul、RoPE、KV 写入（F32 / F16）、
Attention（F16 / F32）、残差加、silu_mul **本来就走 SIMD**。两处例外已修：

- `embedding_scale` 的标量 `for v in x.iter_mut() { *v *= scale; }` → `vec_scale_f32`
  （每个 token 省约 1.3 µs @ n_embd=1536，对总推理时间 < 0.1%）；
- KV cache / scores 的缓冲尺寸从写死的 `512.min(cfg.n_ctx)` 改成
  `cfg.n_ctx.min(max_context)`，并加了 `--max-context` CLI 参数（默认 8192）。

**剩下的不是 SIMD 缺口**：autoregressive decode 时 per-row attention 是 sequential
（依赖前面 token 的 KV），SIMD 不能跨 token 加速 ⇒ 那是 **batched prefill** 的事。
同理，解码时 `n_out=1` 让所有 matmul kernel 的「按 n_out 切 rows」内并行失效
（线程利用率 12.5%，1/8）——**这才是 autoregressive decode 慢的真凶**，不是 SIMD 缺位；
llama.cpp 同样慢，别为了这个去换 kernel。

### 4.10 token 维寄存器分块：让一次权重载入服务多个 token

`BF16Kernel::forward_batched` / `F16Kernel::forward_batched` 原本是
`for token in 0..n_tokens { self.forward(...) }` ⇒ 每个 token 重新载入一遍权重，
权重流量是结果字节数的 n_tokens 倍。图像编辑的文本编码与去噪合计占端到端 ~95% 的
时间，而算力利用率只有峰值的 ~11%——**不是算不动，是权重搬不过来**。

三条路，只有一条可行：

1. **在 kernel 内加 token 分块入口**（采用）：新增
   `forward_batched_tiled(&self, input, output, n_in, n_out, ith, nth)`，对每个权重行
   一次载入后用 NR 组累加器算 NR 个 token；调用方从「按 token 分区」改成「按行分区」。
2. **调用方自建分块缓冲**：不改 kernel，把 NR 个 token 的输入打包成一行 ⇒ 权重布局
   不匹配，等于把权重复制 NR 份。**不可行**。
3. **转置权重为 token-major**：一次性重排权重，改动面大、加载变慢，且对 mmap 的 GGUF
   不友好。

**关键**：分块是纯粹的访存优化，不改权重精度、不改输入精度、不改累加顺序之外的任何
数学 ⇒ **不触碰任何逐位对齐契约**（与仓库「重结合可以、近似不行」的原则相容）。

**结果**（Apple M3 Max，kernel microbenchmark，32×2048×2048，10 次中位数）：aarch64 NEON
的 BF16 四 token 分块 **3.48×**、F32 的 2D blocking + 4-token 权重复用 **3.69×**，
两者输出**逐位相同**；F16 由通用 token-tiled 路径覆盖；x86 AVX2 侧同样已落地。

**注意**：调用方改成按行分区后 dispatch 次数会变多（QKV 从 1 次变 3 次），净收益要连着
dispatch 开销一起算。Q8_0 路径（`q8_0::dispatch`）已经按 NRC4 一次算 4 个**输出行**
——那是正交的另一个分块维度，缺的是复用同一权重的**多个输入行**。

**剩余**：AuK 的同类问题（`linear_into` 一调一次 token）仍在 TODO 的 Low Priority
清单里，两条应共用同一个 kernel 侧分块实现。

### 4.11 同名不同义的 `_ggml`：第一步是查调用点，不是比语义

仓库里有几处**同名但语义不同**的 `_ggml` 函数（ops/ 层一份、模型目录里一份），
[`GGML_PARITY_BOUNDARY.md`](GGML_PARITY_BOUNDARY.md) 的表把它们列成"值得评估合并"。
评估的第一步不是比语义，是**grep 调用点**：falcon_h1 那份里的 `silu_ggml` /
`softmax_ggml_inplace` / `v_expf_scalar` **一个调用点都没有** —— falcon 的三个激活
点（conv 后、z-gate、FFN swiglu）走的是 `crate::ops::silu`，注意力走自己的路径
⇒ 它们是**死代码**，
删掉零风险，也不用去纠结"哪份语义对"。顺带查出一件事实：那个 `v_expf_scalar` 与
ops/ 层的 `exp_ggml_scalar` **逐位相同**（3M 随机值 + 边界值实测 0 差异），
而文档上一度把它写成"falcon 的 `silu_ggml` 走 AVX2 的 `v_silu`" —— 那是错的。

还有一件更要紧的事：**falcon 现在用的 `crate::ops::silu`（libm `expf`）是对的**，
换成那份多项式反而会破坏一致性 —— falcon 的 oracle 是标量构建
（`build_llama_oracle.sh`：`-U__SSE2__` + AVX2/FMA/AVX512 全关），那个构建下
ggml 的 `ggml_vec_silu_f32` 整个落到 libm 尾巴。所以"更精确"的那份多项式在这里是
**对不上**的：它对的是 NEON/AVX2+FMA，不是 falcon 的 oracle。Mamba-2 的递归会放大
1 ULP，这条尤其不能动。

真正有调用点的是 `dot_f16_ggml`：falcon 那份是 4 个 f32 累加器（32 宽一组）加
`(acc0+acc2)+(acc1+acc3)` 归约、尾巴用 f64 累加，更接近 ggml 的 `ggml_vec_dot_f16`；
ops/ 层那支是单累加器 + f32 尾巴，**hy_simulmt 在用后者**。⇒ 这不是"两份重复实现"，
是**两个不同的数值契约**：统一它就等于改 hy_simulmt 的数值 ⇒ 要在能跑它 oracle 的
机器上做。

**教训**：看到"同名不同义"先 grep 调用点。死代码删掉就完了；活代码要先问"谁的契约是
对外承诺的那个"（谁被 oracle 钉住），再问"换契约要重跑谁的 oracle"。本次两条都留了
记录，没有在只有一台机器的情况下动数值。

### 4.12 验证"两份实现逐位相同"的程序，自己会掉进同一个坑

上面那个"逐位相同"的结论，最初是靠一个临时 Rust 程序比出来的。这个程序自己犯了
**被验证对象身上那个错**：把上游的融合乘加写成了未融合的 `a + b * c`
（上游是 `vfmaq_f32(a,b,c) = a + b*c`，Rust 里对应 `b.mul_add(c, a)`；写成
`a + b * c` 就多了一次舍入）。第一版程序因此报出"AVX2 与 NEON 的多项式 230 万 /
300 万 不是逐位相同"，据此差点把结论写成"x86 用的是不同的多项式"。

改对之后（3.19M lane 样本 + `|x| = 86..130` 边界扫描 + 整组溢出 + 单 lane 溢出）：
**AVX2 与 NEON 的系数与结合顺序其实完全一样**，仓库的标量版与两者**逐位相同**
（全部 0 差异）；真正的差别只有 SSE2 且无 FMA 那一支（上游 `MADD128` 未融合，
712 / 3.19M 个样本不同）与 AVX512（上游用 `scalef`，结构不同）。

**教训**：

- **验"逐位相同"的工具，本身要先被验一次**。写完比对程序，先拿**已知相同**的两份
  实现（比如同一份代码的两个副本）跑一遍，确认它报 0 差异；再拿**已知不同**的两份
  跑一遍，确认它报有差异。一个从没报过错的比对程序，和一个从没报过错的测试一样，
  不能作为证据。
- **"上游 x86 与 ARM 不同"这类说法，要指到具体哪一行**。上游 `vec.h` 里
  `ggml_v_expf` 的系数在 NEON / AVX2 / SSE2 / AVX512 四个分支里**是同一套**，
  差别在融合与否、组宽度、以及 AVX512 的 `scalef`。写"用不同的多项式"会把人引向
  错误的动作（去抄一份"x86 多项式"），而真正要对齐的是**某个具体构建**的行为。
- 顺带查实一件一直写着但没验过的事：上游的快路径 `k + j*k` 与溢出路径 `k + k*j`
  **是同一个数**（1.04M 样本 0 差异），所以"组语义"（整组一起决定走哪条路）**不改变
  任何一个 bit** —— 仓库的标量版按元素决定，与上游的按组决定结果一致。

### 4.13 「重构不改数值」的验证配方：同一份临时测试在改动前后各跑一次

三条并行的重构（BGE decoder embedding 的 hidden-state 契约、Visualized BGE 的
embedding 构造、9 份 `get_f32_tensor` 收敛）都要求**逐位不变**。验证配方是可复用的：

1. 写一份**只依赖公开 API** 的临时集成测试（`tests/tmp_*.rs`，不入库），把结果的
   **每个 f32 的 bit 位**打成一行十六进制打印出来；
2. 在**改动后**的代码上跑一次，存盘；
3. `git stash push -- src/`（**只 stash 改动目录**，未跟踪的临时测试文件会留下），
   在**改动前**的代码上再跑一次，存盘；
4. `diff` 两次的输出。**逐位相同**才算通过。

为什么值得这么较真：

- **「看起来等价」不是证据**。例如 dense 路径用的是 `ops::rms_norm`、单 token 路径
  用的是 `ops::rms_norm_grouped`；两者在 `groups == 1` 时是同一段代码（后者逐组调用
  前者），所以「改成 session 内部的 norm」在数值上应当等价——但这是**推出来的**，必须
  用真实权重实测。
- **要覆盖多条 forward 路径**。同一个模型走 dense recipe（llama arch）还是单 token
  路径（qwen2 / gemma2 arch）取决于 arch 与一堆配置条件，只测一条路径等于没测。
  本次覆盖了 llama arch（`Llama-3.2-1B-Instruct-Q8_0`）与 qwen2 arch
  （`dots-tts-base-Q8_0`）两条。
- **「省掉了计算」的重构尤其要逐位比对**：省掉 LM head 投影后，输出 norm 的**计算
  位置**变了（从 embedding 侧手算变成 session 内部算），如果两边用了不同的 norm
  函数或不同的 eps，结果会差。

**顺带的教训**：验证脚本本身也会掉进被验证对象的坑（见 §4.12）。这次的临时测试
刻意只调用**改动前后都存在的公开 API**（`decoder_embedding::compute_embedding`、
`bert_family::compute_embedding`、`qwen3::embedding::compute_embedding`），不改一行
就能在两个版本上跑同一份脚本——这是「同一份程序」的最低要求。

### 4.14 重复实现的差异多半是**策略**，合并时要把策略显式化

9 份 `get_f32_tensor` 看起来是「同一件事写了 9 遍」，实际差异有四类：

| 维度 | 差异 | 合并后的落点 |
|---|---|---|
| 接受的格式 | F32/BF16（qwen3）、F32/BF16/F16（gemma3 与两个 BitNet arch）、F32/F16（gemma_embedding）、F32/BF16/Q8_0/Q4K/Q6K（llama 系） | `F32Storage`（**数据**，不是代码分支） |
| 形状校验 | llama 系要求 `dims == [len]`；其余只看元素流 | 两条入口：`load_f32_tensor_or_panic`（查形状）/ `load_f32_tensor_as`（不查） |
| 长度严格性 | gemma_embedding 要求 payload 覆盖每个元素；其余是 `zip` 语义（短了就补 0） | 严格的那一处自己查长度，再交给共享解码器 |
| 错误文案 | 每个 trunk 一套自己的措辞 | 共享层报**类型化**的错误（`F32LoadError`），各站点自己拼文案 |

**教训**：

- **「统一成一个函数」是最容易做错的做法**。直接写一个「什么格式都收」的函数，会
  悄悄放宽 qwen3 的 F16 限制（那条限制是有意的：F16 归 BitNet 路径），也会悄悄
  放宽 gemma_embedding 的长度校验（短表会变成一排 0 而不是报错）。**差异要留在
  数据里，不要留在被删掉的分支里。**
- **错误文案也是契约**。仓库里已有测试断言过 panic/错误文本（`should_panic`、
  `error.contains(...)`），重构时把「缺 tensor」「缺 payload」「格式不支持」三段
  文案原样搬过去，并在共享层留一个 `label` 参数让每个站点继续用自己的措辞。
- **同一个布尔参数不要表达两件事**。`project_logits: bool` 同时表达了「要不要
  LM head 分布」和「要不要 `output_norm` 之后的 hidden state」，结果 embedding 路径
  只能靠**穿透读 `scratch`** + **重算一遍 norm** 来绕开它。改成
  `ForwardTail { Logits, Hidden, None }` 之后，两种需求各自有了名字，穿越模块边界的
  读和重复计算一起消失。

### 4.15 豁免名单只能放**验过**的 arch：把「明确的报错」换成「静默走错路」更贵

`--mmproj` 带投影但**没有媒体**时，Qwen3-VL 的多模态路径没有视觉塔可跑，请求本来
属于文本路。`qwen3vl` 早就被放进豁免名单（TODO-056），但 `qwen2vl` 与 `qwen3vlmoe`
还在报错：

```
Inference error: Only qwen35, qwen35moe, qwen3vl, and edge0 architectures are
supported for multimodal, got: qwen2vl
```

**这条不能靠读代码解**。`qwen2vl` 走 qwen3 trunk、`Qwen3Config::from_source` 支持该
arch、rope 走 `Qwen3Rope::Mrope` —— 理论可行，但「理论可行」不等于「文本路能用」。
没有真权重就放开豁免，等于把**明确的报错**换成**静默走错路**：后者要等到检索结果
变差才被发现，比报错贵得多。

⇒ **先把前提验掉再改代码**。本机有 `Qwen2.5-VL-3B-Instruct-Q8_0.gguf` +
`mmproj-F16.gguf`（arch = `qwen2vl`），2026-12-12 实测四条入口：

| 入口 | 结果 |
|---|---|
| `--mmproj` + `--prompt`（无媒体） | 走文本路，输出与**不加** `--mmproj` 逐字相同（`Red, Yellow, Blue`） |
| `--mmproj` + `--image` | 媒体路不变（`models/test.png` → 正常描述图像） |
| `--mmproj` + 无 `--prompt`（交互式 REPL） | 仍然报错「the interactive REPL has no image input」 |
| HTTP `/v1/chat/completions`（服务端带 `--mmproj`，纯文本请求） | 正常返回（`Paris`） |

**豁免条件里必须带上「有 prompt」**：交互式入口没有图可展开，投影器会被**静默丢掉**
——那正是 TODO-056 要修的事。所以豁免是「arch **且** 有 prompt」，而 `qwen3vl` 是
例外（它自己的 decoder validator 已经用点名架构的措辞拒了交互式入口）。

**`qwen3vlmoe` 仍然不在名单里**：它的 MoE 文本路从没验过。它若被放进去，形状相似的
qwen2vl 会让人以为「同族的都验过了」。

**教训**：豁免名单是一份**验证过的清单**，不是一张按相似度推的清单。每加一个 arch，
要验的是**三条入口**（纯文本 / 媒体 / 交互式），因为这三条走的是不同的分支。

### 4.16 「逐位」的声明要连**架构**一起写，否则会被当成跨平台成立

`ops` 层的 `silu_ggml` 是 ggml 的**多项式** `exp`。它与上游的 **ARM NEON** 与
**x86 AVX2+FMA** 主体逐位相同（3.19M lane 随机样本 + `|x| = 86..130` 边界扫描 +
整组/单 lane 溢出各一组，全部 0 差异）—— 上游这几个变体的系数与结合顺序其实一样，
先前文档里"x86 用的是不同的多项式"那句是**错的**。

但「逐位」**只在 aarch64 上成立**，而且这件事原先**没有被写下来**：

- `tools/oracle/nemotron3_nano/build_oracle.sh` 的注释写着 "On x86 the build is
  scalar-only ... so the reference matches this repository's scalar path bit for
  bit"。它只关了 `GGML_SSE42`（那是 SSE4.2），**SSE2 是 x86-64 基线、cmake 关不掉**
  ⇒ x86 上那个构建走的是上游的 **SSE2** 路径（`MADD128` 未融合），与仓库的融合
  多项式**本就不逐位**。
- 2026-12-12 已把那句注释改对，**脚本本身没动**：加 `-U__SSE2__` 也救不回来 ——
  那样整个向量落到 libm 的 `expf`，与多项式差 **26%** 的值。x86 上**不存在**一份能
  逐位对上仓库多项式的上游构建 ⇒ x86 侧的对拍**预期为红**，脚本的用途是"能把对拍
  跑起来"，不是"逐位"。
- `SUPPORTED_MODELS.md` 里 nemotron 30B 的逐位口径已限定为 **aarch64**（oracle 与
  仓库两侧都在 `-march=armv8.2-a+dotprod` 下编译）。4B 那条不受影响：它对的是**仓库
  的标量路径**（libm 的 `expf`）与上游的标量构建，不是多项式版。

**尾巴的规则**（原来只写了一句"尾巴 1–3 个元素不同"，现在写清楚了）：

> 上游的 `ggml_vec_silu_f32` 按组处理，最后 `n mod group` 个元素落到标量尾巴
> `y[i] = ggml_silu_f32(x[i])`（libm 的 `expf`）；仓库的 NEON 路径把尾巴也用多项式算。
> `group` 随构建而变（AVX512 16 / AVX2 8 / **NEON 与 SSE2 都是 4**）⇒ **长度不是组长
> 倍数时，最后那几个元素与上游不同**。

当初 nemotron 在 aarch64 上逐位过了，是因为那些检查点的长度**恰好都能被 4 整除**、
没有尾巴 —— **这是巧合，不是保证**，换个维度就会露出。量级（2026-12-12 本机实测，
N(0,3) 取 200 万样本）：多项式与 libm 的 silu **26.12% 的值不同**，最大相对差
**3.22e-7**。

**教训**：

- **"逐位"要连架构一起写**。一句"对 llama.cpp 逐位"会被读成跨平台成立，而这里
  x86 与 aarch64 是两种不同的参考构建。
- **注释里的"构建是什么"是要核对的**。那句 "scalar-only" 说的事情与脚本实际做的
  不符（SSE2 关不掉），而它是这条口径唯一的书面依据。
- **"逐位过了"可能是形状的巧合**。逐位结论要附带**为什么没有尾巴**（长度是组长
  的倍数），否则换个维度就翻。

### 4.17 「CI 跑测试」这句话要问清楚**跑的是哪个目标**

2026-12-12 的实测（把 `models/` 目录整体挪走 = CI 的真实环境，跑
`cargo test --locked --tests`）：

| 目标 | 文件数 | CI 里跑了几个 | 结论 |
|---|---|---|---|
| lib（`--lib`） | 1 | 1 | ✅ 2026-12-08 起 |
| **bin**（`--bins`） | 9 | **0** | ❌ `src/main.rs` 的 CLI 分发单测从来没在 CI 上跑过 |
| **集成**（`tests/*.rs`） | 192 | 9（且 `inference_parity` 只 `cargo check`） | ❌ 183 个从来没被编译过 |

**bin 目标的缺口最小，也最要命**：`src/main.rs` 里住着 CLI 的**分发**单测
（架构白名单、模式路由、每个模式的参数契约）。上一轮加的 qwen2vl 豁免名单
测试就在那儿 —— 也就是说它只在本机跑过，CI 一次都没跑过。

⇒ **`cargo test --lib` 不等于「CI 跑测试」**。判据是「这个目标里有单测吗」，
不是「CI 有没有跑 cargo test」。

（上表是 **2026-12-12 的发现**，不是现在的状态。补完的进度：bin 与集成目标见
§4.19，**examples** 与那个 feature 门禁的文件见 §4.23；**doctest 实测是 0 条**，
没有可漏的。）

### 4.18 从来没被跑过的测试，**第一批一定是红的**

192 个集成测试文件，CI 只点名了 9 个 ⇒ 剩下 183 个从来没被编译过。把它们
在「无权重」的环境里跑一遍（这是 CI 的真实环境），**191 个二进制里有 12 个是红的**。
分三类：

**第一类（10 个文件）：缺权重时应该 skip，却 panic 了。**
仓库的约定是 `eprintln!("skipping: ...")` + 提前返回（`tests/` 下 66 个文件
这么写），但这 10 个文件用的是 `assert!(path.exists(), "missing ...")` 或
`.expect("set RMI_...")`。结果就是：**在一台没有权重的机器上 checkout 一下，
测试就是红的。** 修法是改成仓库既有的 skip 约定（保留原有的提示文字）。

**第二类（1 个文件，5 条测试）：产品行为与测试契约不一致。**
`tests/decision_cli.rs` 编码的契约是「**先校验请求，再碰模型**」——
「请求里的 questions 不合法」应该先于「模型文件不存在」报出来。这条契约从
PR #213 落地起就没实现过：模型先打开，请求后校验。

> 这条能实现，但有一个真实的约束：**GGUF 的 arch 写在文件里**，所以在打开
> 之前不知道该用 THX-02 还是 d3-turbo 的校验器。解法是「**两个协议都拒绝**
> 的请求 ⇒ 无论哪个模型都不合法 ⇒ 立刻报」；只被一个协议拒绝的请求留给
> 打开模型之后的那次架构专属校验。图片解码同理：它不依赖模型，所以也挪到了
> 打开模型之前。

**第三类（1 个文件，1 条测试）：测试断言的是一条**已经被放弃**的契约。**
`tests/quantized_inference.rs` 的 `q6_k_prepared_path_matches_existing_scalar_dot_bits`
断言「prepared 路径与标量 kernel **逐位相同**」。它写于 PR #3，而 PR #293
引入了**共享 K-quant 顺序**之后，标量 kernel（llama.cpp 那个）与共享顺序
**按设计**差几个 ULP：

| | 仓库里的两个参考 | 谁是谁 |
|---|---|---|
| **共享顺序**（`ops::quant::kquant_i32_first`） | aarch64 生产 kernel、AVX2 kernel、Vulkan shader **逐位相同** | GPU 与 CPU 逐位一致的那一族 |
| **标量 kernel** | 8 个 F32 累加器 + 不融合的乘加 | 与 llama.cpp 一致的那一族 |

两者差 1–165 ULP（Q4_K 最多 165，Q6_K 最多 16，5 个种子实测）。**原测试
之所以是绿的，是它那份输入恰好撞上了** —— 用仓库自己的种子跑，同一个断言
在 5 个种子里有 4 个不成立。

⇒ 改法不是「把数字调回去」，而是把断言改成**当前**的契约：prepared 路径是
那个**被分派到的**点积（kernel 不自己做算术），且它与标量 kernel 的相对差
在 1e-5 以内。「AVX2 kernel 就是共享顺序」这条**逐位**契约留在 lib 里 ——
只有那里知道分派到了哪一个。

**教训**：

- **没跑过的测试要先跑一遍，再决定它说的是不是规矩**。12 个红文件里有 10 个
  是「写法不对」（该 skip 却 panic），1 个是「产品行为与契约不一致」，只有
  1 个是「断言本身过时」。三类的修法完全不同，凭印象改会改错。
- **一条断言如果是绿的，要问它为什么是绿的**。那个 Q4_K 的逐位断言是**侥幸**
  绿的 —— 换个输入就红。这种「靠巧合成立的契约」比红着的更危险。
- **两个参考并存时，测试要写清楚它对的是哪一个**。仓库里 K-quant 有两个参考
  （共享顺序 / llama.cpp 标量），差几个 ULP 是**设计**，不是 bug。

### 4.19 集成测试进 CI 的约束是**磁盘**，不是时间

把 191 个集成测试二进制放进 CI 的清单之前，先量了一个数：本仓库一个 debug
集成测试二进制**带调试信息是 ~400 MB**，191 个就是 **80 GB** —— 比 GitHub
runner 的磁盘还大。`CARGO_PROFILE_DEV_STRIP=debuginfo` 之后同一个二进制是
**6 MB**，全套 1.2 GB。

⇒ 「跑全量集成测试」这个决定，卡住的不是时间，是**产物的体积**。量一个二进制
再决定，比按感觉估准得多。

**PR #367 在 GitHub runner 上的实测**（2026-12-12，7 个 job 全绿）：

| job | 耗时 | 内容 |
|---|---|---|
| `Full unit suite` | 9.8 min | lib 2211 + bin 目标（`src/main.rs` 9 条等） |
| **`Weight-free integration tests`** | **3.5 min** | **191 个集成测试二进制，628 条断言** |
| `Vulkan compile and shaders` | 20.6 min | 带 `--features vulkan` 的全量套件（Lavapipe） |
| `x86 dispatch regressions` | 4.7 min | x86 SIMD 分支 |
| `aarch64 NEON kernels` | 4.3 min | aarch64 交叉编译 + QEMU |
| `big-endian compile gate` | 1.4 min | s390x 交叉编译 |
| `Rustfmt` | 0.2 min | 格式 |

集成测试那一栏是最便宜的（3.5 min，却覆盖了 191 个文件、628 条断言），
而它**之前根本不在 CI 里**。本机（18 核）跑同一个 job 是 15 分钟，按核数
折算到 runner 的 4 核正好是 3.3 分钟 —— 与实测的 3.5 分钟吻合。

### 4.20 「CI 默认触发」的浪费要分开数：三类，各有不同的修法

2026-12-12 查了仓库最近 18 个合并的 PR 与它们的 CI 运行，量出三笔不同的浪费。

**先量一次全量跑要多少**（PR #367 的 run，7 个 job）：fmt 0.3 + bigendian 1.8 +
aarch64 3.8 + x86 4.5 + suite 9.2 + integration 2.7 + vulkan 17.9 =
**40.2 runner-minutes** 一次。

**第一类：改动根本碰不到任何 job**（`paths-ignore` 修）。
18 个 PR 里有 **2 个**只改了「没有任何 job 读」的文件：#360 只改 markdown、
#368 只改 `.agents/`（技能文档 + 一个 CI 从不跑的 Python 助手）。它们各烧掉一次
40 分钟的全量。⇒ 加 `paths-ignore: ['**.md', '.agents/**', 'LICENSE']`。
**用排除式而不是包含式**：包含式（新目录默认不触发）会让新目录静默失去 CI，
而这正是 `tests/inference_parity.rs` 当年烂掉的方式（TODO-098）。

**第二类：被后来的提交作废的跑**（`concurrency` 修）。
PR 再推一次，上一次的结论就没用了 —— 它验的是一个已经不存在的提交，而两次都要
付 40 分钟。最近 12 次运行里有 **2 次**是这样作废的（都是 force-push 造成的），
≈ 17%。⇒ `concurrency` 按 PR 号分组、PR 的运行 `cancel-in-progress`；**推送到 main 的运行按提交（SHA）分组**，不然三个提交会互相排队，而 GitHub 会把排队中的那个取消掉 ⇒ 中间那个提交就永远没被检查过。

**第三类：合并到 main 之后又跑一遍**（**没有便宜的修法**）。
`on: push: branches: [main]` 让每个合并跑第二次全量。逐个 PR 比对「main 上
PR 自己那些文件的**内容**」与「PR 分支上的内容」：

| 情形 | 个数 | 说明 |
|---|---|---|
| CI 相关内容**逐字节相同** | **13 / 18（72%）** | main 那一跑是纯重复 |
| 只有无关文件不同 | 2 / 18 | #349 差的是 `tools/` 下的一个 .md；#367 差的是它自己删掉的一个脚本 |
| **真的有代码不同** | 5 / 18 | #338 #344 #347 #352 #365：PR 分支落后于 main，合并进去的是**没验过的组合** |

⇒ 72% 是浪费（约 29 runner-minutes / 合并），但剩下 28% **不是**：那 5 个 PR 的
分支落后于 main，main 上是「PR 代码 + 别人的代码」的组合，PR 那次运行从没见过它。
**这就是 main 那一跑的作用：它是唯一的集成关卡。** 本仓库没有 merge queue。

三个选项：
1. **保留**（现状）：28% 的合并靠它兜住，代价是 72% 的重复。
2. **删掉 `push: main`**：省下每次合并的 40 分钟，但**规则要跟着改** ——
   「分支落后 main 的 PR 先 rebase 再合」，否则合并进去的是没验过的组合。
3. **上 merge queue**：`merge_group` 事件跑一次合并后的树，既不重复也保证集成
   —— 代价是合并的手感变了（队列自动合）。

**教训**：
- **「触发浪费」不是一个数，是三个数**。改不碰 CI 的文件、被作废的跑、以及重复
  的跑，代价一样但修法完全不同；把三笔分开数，才知道该动哪一处。
- **重复的那次运行有时不是重复**。它验的是「合并后」的那棵树；只有当 PR 分支
  已经跟上 main 时，它才和 PR 那次跑等价。所以「删掉它」不是配置改动，是一条
  **流程规则**（先 rebase 再合）—— 两件事要一起改，只改一半就少了一道关卡。

### 4.21 「CI 跑测试」在 Python 侧也只对一半成立，而那一半里有红的

Rust 侧补完（§4.17），同一个问题在 Python 侧原样存在：`tools/` 下有 **106 个**
`test_*.py`，CI 只点名了 **10 个**（2026-12-12 逐条读 `ci.yml` 数出来的：六个点名的
模块 + 三个 `unittest discover` 目录里的 4 个文件）⇒ 另外 **96 个**从来没被跑过。
把它们逐个在本地跑一遍（`.venv`，仓库自己的环境）：**大部分是绿的，但有 11 处不是** ——
4 处在 converter 侧（下面①②③④），7 处在 oracle 侧（§4.22 的表）。
成因各不相同，**没有一个是「测试过时」**：

**① `tools/converter/timestral/test_convert_timestral.py` —— 转换器会静默忽略它不
实现的配置字段。** 测试要求：配置里出现 `use_asinh: false`、
`rope_partial_factor: 1.`、`split_context_horizon_attn: false` 或一个不认识的字段
`extra` 时，转换器必须报错（消息里带 "configuration"）。而实现只检查了「必需字段在
不在」和「d_model 能不能被 num_heads 整除」。

⇒ **这是真的产品缺口，不是过时的测试**：上游 Timestral 的 config 有 **22 个**字段，
转换器只读 **6 个**（形状），但它把**整个 config** 原样写进 GGUF 的
`timestral.config` 元数据，而运行时只读 5 个（`src/models/timestral/mod.rs`）。
其余 17 个字段**被静默忽略**——包括 `use_asinh`（运行时永远用 `asinh`，
`forecast.rs`）、`rope_theta`（运行时写死 10000）、`norm_eps`（写死 1e-6）、
`attn_bias` / `mlp_bias`（checkpoint 里根本没有这两个 bias）。

⇒ 也就是说：checkpoint 自带的 config 若写着 `use_asinh: false`，导出的模型**行为
与它的 config 不符，而且没有任何地方会报错**。这正是仓库原则里最贵的那一类
（「明确报错」换成「静默走错路」）。

修法：`validate_config` 把字段分成两类 —— **形状字段**（6 个，官方几个尺寸就是靠
它们不同，所以取值自由）与**语义字段**（16 个，运行时的实现是固定的，取值钉死；
每个钉死值的依据都写在代码注释里）。不认识的字段直接拒。
再加一条测试：仓库里 `src/models/timestral/config.json`（验证过的 checkpoint 的
config 副本）必须与这些钉值一致 —— 两个方向都不会漂。

**② `tools/converter/astronex_world/test_convert_astronex_world.py` —— 缺本地
checkout 就该 skip。** 它要 `references/astronex-world-contract/`（**不在 git 里**，
是本地 checkout），缺了就抛 `FileNotFoundError`。⇒ 改成 skip。

**③ `tools/converter/clm/test_convert_clm.py` —— 根本不是 unittest 风格。** 它是
一个 pytest 函数（还要 `tmp_path` 这个 fixture），用 `python -m unittest` 收集到
**0 条测试** —— 也就是说它「绿」得毫无意义。⇒ 换 pytest 跑。

**④ `tools/scripts/test_api.py` —— 它不是测试。** 那是「用官方 SDK 打本地服务器」
的验收脚本（README 里有），但文件名叫 `test_api.py`，于是**每个收集器都会收它**，
而它在**模块导入时**就 `raise SystemExit` ⇒ pytest 收集整个 `tools/` 时直接
**INTERNALERROR** 崩掉，一个文件废掉整次运行。⇒ 改名 `tools/scripts/acceptance_api.py`
（它从来就不是测试），README 同步。

**运行器也换了**：三个文件是 pytest 风格（`@pytest.mark.parametrize`、`tmp_path`），
在 unittest 下要么收集不到、要么只跑了一条。pytest 连 unittest 风格的类一起跑，
**442 条测试 vs unittest 的 371 条**。另外 `--import-mode=importlib` 是必须的：
好几个目录里都有一个 `test_convert.py`，默认的 import 模式同名模块冲突。

**`tools/oracle/` 下的 50 个（32 个目录）是另一套机制**：它们按**裸名** import 同目录
的兄弟（`import check`、`from verify import ...`），那需要目录在 `sys.path` 上 ——
正是 `unittest discover -s <dir>` 给的东西。它们按**目录**跑（不是按文件）。

⇒ 三个目录的导入方式又不一样，**runner 也就跟着分**：

| 导入方式 | 目录 | runner |
|---|---|---|
| 裸名（`import compare`） | 26 个 | `unittest discover -s <dir>` |
| 相对（`from .oracle import ...`） | `sophon_realtime`、`thx02` | **pytest** —— 相对导入需要包，pytest 把它导成 `tools.oracle.<dir>.<module>`（命名空间包），`unittest discover` 只会把它当顶层模块，于是报 "attempted relative import with no known parent package" |
| 包路径（`from tools.oracle.bge.compare import ...`） | 6 个 | 两个都行 |

⚠️ **统计错了两次**：第一遍按正则数 `discover -s tools/oracle/vela3` 时，正则把目录
截断成了 `tools/oracle`，于是 `tools/oracle/` 下的文件**全被当成已覆盖**（说好的
54 个其实是 25 个）；第二遍把 25 写进了文档，而逐条读 `ci.yml` 数出来的**真实值是
10**（6 个点名模块 + 3 个 `unittest discover` 目录里的 4 个文件）。教训有两条：
**统计「谁被覆盖」要从 `ci.yml` 的语义出发，不是从文本正则出发** —— 正则数的是
「字符串出现过」，要数的是「那个测试真的跑了」；而且**要用集合运算**
（点名集合 ∪ 清单集合）去重并核对全集，别把两边的数字相加。

**依赖是逐个真导入量出来的**，不是按名字猜的：第一版清单漏了 `onnx` 与
`tokenizers`（各一个文件要），真跑一遍立刻就暴露了。

**教训**：

- **「CI 跑测试」要问的是「哪个 runner、哪份清单」**。Python 侧连 runner 都选错
  （unittest 收集不到 pytest 风格的文件），而选错的表现是**绿**——比红更坏。
- **一个文件可以让整次收集崩掉**。`raise SystemExit` 在模块顶层 ⇒ pytest 的
  INTERNALERROR ⇒ 整棵树都不跑。名字带 `test_` 的东西必须真的是测试。
- **「缺依赖就 panic」在 Python 侧同样要改成 skip**：本地 checkout
  （`references/`）不是 git 的一部分，CI 上必然没有。

### 4.22 `tools/oracle/` 的 7 个红目录：成因各不相同，没有一个是「测试过时」

（§4.21 里的清单已经把它们全收进来了，这里逐条记成因与修法。）

| 目录 | 现象 | 成因 | 修法 |
|---|---|---|---|
| `astronex_world` | `missing official checkout: references/astronex-world`；另一条 `FileNotFoundError: 'clang'` | **本地 checkout 缺失**（`references/` 不在 git 里）+ 要 `clang` 现场编 `scalar.c` | 两条都改成 **skip**：`shutil.which("clang")` 与 `_guard_reference()` 的 `RuntimeError` |
| `laya` | `FileNotFoundError: 'clang'` | 同上 | skip |
| `nemotron_reuse` | `No module named 'pesq'` | `quality.py` 在**模块级** import `pesq` / `pystoi` / `soundfile`，而那个测试只是要用配对语音生成器 | 三个重依赖**改成在使用处 import**（它们只在 corpus sweep 与 `scores()` 里用）；测试本身只要 `scipy` + `einops` |
| `qwen35` | `Ran 0 tests / NO TESTS RAN` | `test_check_moe.py` **根本不是框架测试**：它自己有一个 `case` 注册表和 `main()`，用例函数全叫 `_` ⇒ unittest 收到 0 条（0 条还会返回非零，于是「红」），pytest 也收不到 | 加一个 `unittest.TestCase` 包装，用 `subTest` 逐条跑；原来的 `main()` 保留给手动跑 |
| `kandinsky-imagesr` | `cannot import name 'resolve_revision' from 'huggingface_hub'` | `kandinsky_image_sr` 是**参考实现的 wheel**（不在 PyPI、不在仓库里）；顺带发现 `diffusers` 0.43 要 `huggingface_hub>=1.32`，与 `transformers` 的要求互斥 | 用 `importlib.util.find_spec` 判断 wheel 在不在，把 `kandinsky_image_sr` / `diffusers` 的 import **挪进测试体**，缺了就 skip ⇒ CI **不必装 `diffusers`** |
| `sophon_realtime` | `attempted relative import with no known parent package` | **相对导入** ⇒ 需要包 | 改用 **pytest** 跑（它把目录导成命名空间包） |
| `thx02` | 同上 | 同上 | 同上 |

#### 版本考古：`sophon_realtime` 与 `thx02` 对 transformers 的要求是对立的

两个家族卡在同一个包的**两个不同的**要求上：

- `tools/oracle/sophon_realtime/oracle.py:216` 调
  `Qwen3VLModel.get_rope_index(vision, ids, **{key: vision.grid})` ⇒ **旧签名**
  （没有 `mm_token_type_ids`）⇒ 需要 **≤ 5.2.0**；
- `tools/oracle/thx02/test_oracle.py:360` 要 `transformers.models.qwen3_5` ⇒ 需要
  **≥ 5.2.0**；
- `mm_token_type_ids` 是 **5.3.0** 加进那个签名的。

⇒ **5.2.0 是唯一同时满足两者的版本**（把 4.57.6 / 5.1.0 / 5.2.0 / 5.3.0 / 5.5.4 /
5.27.1 的 wheel 逐个解开查了 `models/qwen3_vl`、`models/qwen3_5` 与签名）：
5.2.0 下 sophon **36 passed / 8 skipped**、thx02 **38 passed**；4.57.6 下 thx02 挂 1 条；
5.3.0 之后 sophon 的 `get_rope_index` 对不上。

⇒ 顺带一个发现：仓库里 `tools/oracle/wevisone_vl/backbone.py:32` 用的是**新签名**
（带 `mm_token_type_ids`）⇒ **仓库自己的两个脚本对 transformers 的要求本来就不一样**，
只是 wevisone 那个是手动跑的脚本、不在测试里，所以没人撞上。

⇒ **教训**：版本冲突不要靠「pin 一个新的」糊过去。先量出**哪两个约束在打架**，
再找**同时满足**的那个版本；找不到才分两个 venv。这里找到了 ⇒ 省下 1.2 GB
磁盘和一次安装。（分两个 venv 也是可行解：sophon 要 4.57.x、thx02 要 5.5.4+。）

#### 结果（2026-12-12 本机实测，venv 严格按 CI 的步骤重建）

- **pytest 部分**（52 个 converter 文件 + `sophon_realtime` + `thx02`）：
  **516 passed / 21 skipped / 1020 subtests / 15.5 s**
- **unittest discover 部分**（26 个目录）：**全部 OK**
- 退出码 0；venv 1.4 GB
- ⇒ **`tools/` 的 106 个 `test_*.py` 现在 100% 被 CI 覆盖**
  （本 job 97 个 + 别的 job 10 个 − 重叠 1 个）

**跳过的那几条都有理由**（不是「跑不动」）：sophon 的 8 条要「先拉官方源码」，
astronex/laya 要 `clang` 与本地 checkout，kandinsky 要参考实现的 wheel —— 三样都是
**验证机**的准备工作，CI 上本来就没有。

### 4.23 Rust 侧最后两个「从来没被跑过」的目标：examples 与一个 feature 门禁的文件

§4.19 把 191 个集成测试放进了 CI，但那只覆盖了 cargo **五种**目标里的一种。把
种类和 CI 实际跑的东西对着数一遍，还剩两处：

| 目标 | 有多少 | CI 跑了几个 | 状态 |
|---|---|---|---|
| lib（`--lib`） | 1 | 1 | ✅ |
| bin（`--bins`） | 9 | 9 | ✅ §4.19 补上 |
| 集成（`tests/*.rs`） | 192 | 192 | ✅ §4.19 补上（191 个在清单里 + 1 个 feature 门禁的，本节补上） |
| **examples**（`--examples`） | 36 个文件，其中 **4 个带测试** | **0** | ❌ 从来没被编译过 |
| **doctest**（`--doc`） | **0 条** | — | ✅ 没有可漏的（见下） |

**① examples 里的 15 条测试从来没跑过。** `cargo test` 会跑 lib、bins 和
`tests/`，但**不会跑 example 里的测试** —— example 是另一种目标类型。而 CI 的套件
job 跑的是 `--lib --bins`：

| 文件 | 条数 | 测的是什么 |
|---|---|---|
| `examples/vk_model_check.rs` | 6 | 自动门的判定（正确性 5 对 + 墙钟快 10%）、日志检查拒绝非有限值、逐层格式摘要 |
| `examples/prefill_bench.rs` | 5 | 参数解析、中位数、greedy 的并列与非法 logits、基准摘要的复现字段 |
| `examples/vk_check.rs` | 3 | 容差比较（绝对 + 相对）、超出容差被拒、非有限值被拒 |
| `examples/vk_ops_check.rs` | 1 | `rows` 选项传到算子检查的选项里 |

⇒ 这些是**检查工具自己的逻辑**：设备工作就是拿它们量的。它们的测试坏了，量出来
的东西就是错的，而仓库里没有别的东西会发现。

修法：新建 `scripts/ci-examples-suite.sh`，把 4 个目标冻结成清单，走
`scripts/ci-suite.sh`（⇒ 自动继承「失败就单独重跑一次、两次才算失败」的机制）。
放在 **Vulkan job** 里：那三个 Vulkan 检查器本来就 `required-features = ["vulkan"]`，
那个 job 已经用 `--features vulkan` 构建过 ⇒ 几乎不额外花时间。

**② `tests/nemotron3_nano_moe.rs` 从来没被跑过。** 它被 `parity-trace` feature 门控，
**没有那个 feature 时根本不产生测试二进制** ⇒ §4.19 的清单放不下它，而 CI 原来只
对它做 `cargo check`。实测带 feature 跑：**1 passed / 2 ignored**（两个 ignored 是
要真权重的 30B / 4B 轨迹）⇒ 它**不需要权重**就能跑那条契约检查。
⇒ 现在 suite job 单独跑它（`CI_SUITE_TARGETS="--test nemotron3_nano_moe"` +
`CI_SUITE_FEATURES=parity-trace`），同样走那套重跑机制。

**③ doctest：0 条，没得漏。** `src/` 的文档里有 **87 个「无语言标记」的代码块**
（另有 66 个 ```text、11 个 ```json、8 个 ```python，那些本来就不是 Rust）⇒
看着像有 87 条 doctest 值得捡。**实测 `cargo test --locked --doc` 是 0 条**：
那些代码块全在**私有模块**的文档里（`src/vulkan/q8_layout.rs` 之类），rustdoc
默认不收私有项的 doctest。⇒ 这条路是空的，不做。

> **教训**：先跑一遍再决定有没有活干。上一轮我在 Python 侧按**文本正则**统计覆盖率，
> 错了两次（§4.21）；这一轮差点按代码块数量去估 doctest 的规模。**按文本统计出来
> 的数字，只能当线索，不能当结论。**

**清单要能自己发现漂移。** 光把 4 个目标写死在脚本里，等于把「191 个集成测试
没人跑」那个坑重新埋了一遍 —— 下次有人给某个 example 加了测试，它照样没人跑。
⇒ `scripts/ci-examples-suite.sh` 每次先**对着树核对清单**，两个方向都查：

- 有 example 带测试却不在清单里 ⇒ 报错退出，并点名是哪个；
- 清单里的 example 不再带测试 ⇒ 报错退出（否则 cargo 跑 0 条测试，**静默地绿**）。

⚠️ 匹配必须是**行首的属性**，不能是「文件里出现过 `#[test]` 这串字符」：
第一版写成后者，被注释掉的 `// #[test]` 照样算数 —— 我拿「注释掉一个测试」做负对照
时它没报错，当场才发现。三个负对照都验过：

| 负对照 | 结果 |
|---|---|
| 新 example 带真测试、不在清单里 | 报错退出 1，并点名是哪个 |
| 清单里的 example 的测试被注释掉 | 报错退出 1，并点名该从清单里删掉 |
| 未列入清单的 example 里只有 `// #[test]` | **不误报**，15 条照跑 |

**教训**：

- **「CI 跑测试」要对着 cargo 的**目标种类**数一遍，不是对着测试文件的数量数一遍。**
  本仓库有 5 种目标（lib / bins / 集成 / examples / doctest）：§4.19 补了 3 种里的
  2 种，这一轮补上第 4 种，而第 5 种（doctest）实测是空的。
- **清单要能发现自己的漂移**，否则它只是把「没人跑」这件事推迟到下一次改动。
- **文本匹配会被注释骗过**：匹配测试属性要认行首，别认「出现过」。

### 4.24 只在 aarch64 上存在的测试，**在 aarch64 上也从来没跑过**

`#[cfg(target_arch = "aarch64")]` 的代码在 x86 runner 上**根本不存在** —— 不只是
测试没跑，是代码没被编译。仓库的 aarch64 作业（交叉编译 + QEMU）本来就是为了
关掉这个洞，但它的 QEMU 步骤里只有**几条**手写的过滤器：

| 只在 aarch64 上存在的测试模块 | 条数 | 在 QEMU 清单里？ |
|---|---|---|
| `ops::quant::neon_parity` | 10 | ✓ |
| `ops::kernel::f32::neon`（+ `::microbench`） | 4 + 1 | ✓ |
| `ops::kernel::f32::neon_q8` | 4 | ✓（见下面那条注释的错误） |
| **`ops::kernel::f16::neon`** | 2 | ✗ |
| **`ops::kernel::f16::neon_q8`** | 4 | ✗ |
| **`ops::kernel::bf16::neon`** | 4 | ✗ |
| **`ops::kernel::bf16::neon_q8`** | 4 | ✗ |
| **`ops::kernel::q1_0::neon`** | 1 | ✗ |
| **`ops::quant::neon_k`** | 9 | ✗ |
| **`ops::rope::neox`** | 1 | ✗ |

⇒ **25 条测试一次都没跑过**，而它们正好是 F16 / BF16 / Q1_0 / K-quant 这几个 NEON
kernel 的**唯一**测试 —— 也就是说「这些 kernel 在它们自己那个架构上没有被验证过」
这件事，一直没人知道。

**查法**：写一个解析器列出所有「被文件级或模块级的 `target_arch = "aarch64"`
关住、且里面有测试」的模块，再和 QEMU 步骤的过滤器对表
（`scripts/aarch64_only_tests.py`）。

⇒ ⚠️ 解析器自己错了两轮，都记在这里：

1. 第一版拿「文件前 400 个字符里有没有 `target_arch = "aarch64"`」当文件级门的
   判据 ⇒ **把 `src/ops/dot.rs` 判成了 aarch64 专属**（它第 5 行有一条**条目级**
   的 aarch64 cfg，测试模块本身不是）⇒ **条目级 cfg 与文件级 cfg 不是一回事**，
   前者只关住那一个条目。
2. 第二版把文件级门当成「第一个空行之前的内容」⇒ **`src/ops/kernel/f16/neon.rs`
   的门在文档注释之后，被漏掉** ⇒ 内联属性 `#![cfg(...)]` 可能**跨行**，要按
   括号配对取，不能按行切。

⇒ 修好之后的清单是 11 个模块、44 条测试，其中 **7 个模块（25 条）不在清单里**。

**改法**：`scripts/ci-aarch64-suite.sh` 接管 QEMU 那一步 —— 过滤器清单连同**对着树
的自查**都在脚本里：解析器列出 aarch64 专属的模块，脚本要求每一个都被某个过滤器
覆盖，否则作业失败 ⇒ 与前几轮同一套做法。

⚠️ **自查只能单向**：libtest 的过滤器是**子串**匹配，所以
`ops::kernel::f16::neon` **也匹配** `ops::kernel::f16::neon_q8` ⇒ 一个过滤器
覆盖两个模块 ⇒ 反过来「每个过滤器都得匹配上东西」这条做不到（清单里还有指着
单个测试的过滤器）⇒ 只查「每个 aarch64 专属模块都被覆盖」这一边。

⇒ 顺带发现 CI 里那条注释**是错的**：

> The F32 x Q8_0 NEON kernel has its own module, and it was the one F32 kernel
> the emulator job never ran: the `f32::neon` filter above does not match `f32::neon_q8`.

libtest 的过滤器是**子串**匹配（本机实测：`ops::kernel::q8_0` 会匹配
`ops::kernel::q8_0::dispatch::tests::*`）⇒ **`f32::neon` 一直匹配 `f32::neon_q8`**
⇒ 那个 kernel 在模拟器上**跑了两遍**（一次在 `f32::neon` 那条过滤器里，一次在
显式的 `f32::neon_q8` 那条里）⇒ 那条注释描述的是一个**不存在**的行为。

⇒ 反方向的坑同样要堵：libtest 对「过滤器匹配到 0 条」**不报错** ⇒ 一条过期的
过滤器会让作业**什么都没测却照样绿** ⇒ 脚本因此加了一条
「`0 passed; 0 failed; 0 ignored` ⇒ 报错」。

#### 第一次跑就红了两个：**一个 debug-only 溢出，一个 libm 绑定的逐位期望**

25 条测试第一次进模拟器，两个过滤器失败，而**两个成因完全不同的**：

**① `ops::quant::neon_k` 的 8 个测试：`attempt to multiply with overflow`。**
`src/ops/quant/neon_k.rs` 的 block fixture 用 `i as u8 * 5` / `* 7` 生成确定性字节。
`u8` 的乘法在 **debug 构建**里会做溢出检查 ⇒ `i > 51` 就 panic ⇒
**这个文件里的测试只在 release 模式下跑过**（CI 跑的是 debug）⇒ 8 个测试里挂了 8 个。
修法是 `wrapping_mul`：末尾的 `& 0xff` 本来就把乘积截到 8 位 ⇒
**release 下的字节逐个相同**，只有 debug 的 panic 消失 ⇒ 测试的语义零变化。

> **教训**：**「这个测试绿过」不等于「它在所有构建模式下都绿」**。这一批测试从来没进过
> CI ⇒ 从来没在 debug 下跑过 ⇒ 而 debug 比 release 多一道溢出检查 ⇒ 一个只写在测试
> 夹具里的 `u8` 乘法就足以让整组测试红掉。**数值改动要看的是「这个值在两种模式下
> 是不是同一个」**，不是「它现在是不是绿的」。

**② `ops::rope::neox` 的 1 个测试：`assertion left == right failed`。**
那个测试钉的是 llama.cpp 的 **ARM** 输出，而它的表来自 **libm**
（`mrope::sin_cos` → LLVM 的融合 `sin_cos` → glibc 的 `sincosf`）⇒
**超越函数的最后一位属于算它的那个 libm**。本机实测：同一个表达式在 x86 上算出来
与录制的位**完全相同**（位差 0），而模拟器的 ARM glibc 给的是邻居。

⇒ 修法：表值放宽到 **1 ULP**，旋转值放宽到 **4 ULP**（表的 1 ULP 经两次乘加传递），
并在测试里写清依据。**逐位的那份契约没有丢**：仓库的 x86 侧用 **SLEEF** 路径
（`src/ops/rope/sleef_math.rs` 是纯 Rust 移植 ⇒ 架构无关）钉同一类位值，
那部分在 CI 里一直是逐位的。

> **教训**：**「跨实现的逐位契约」要先分清哪一部分是算法、哪一部分是环境**。
> 算法那部分可以逐位；环境那部分（libm 的最后一位）只能给 ULP 窗口，
> 否则这条契约就只能在「录制的那个环境」上成立。

**顺带清掉四处过期前提**（仓库最近有了 aarch64 作业，这些前提都失效了）：

| 位置 | 原文 | 实际 |
|---|---|---|
| `src/ops/kernel/f32/neon.rs` 文件头 | 「once a CI target exposes aarch64, validate against the scalar reference」 | **已经做了** |
| `src/ops/kernel/f16/neon.rs` 文件头 | 同上 | 同上 |
| **TODO-005 第 2 条** | 「F16 / F32 的 NEON kernel 没有在 aarch64 上与 scalar 对拍过 —— 仓库没有 aarch64 CI runner」 | F32 早已在跑，F16 这次补上 ⇒ **本条闭合** |
| **TODO-028** | 「本仓库 CI 没有任何 aarch64 runner，所以这个 kernel 从未被验证过」 | 前提过期 ⇒ 本条剩下的**只是性能那一半**（没有向量累加器） |

**验证的边界**：本机**没有** `qemu-aarch64`，也没有 aarch64 交叉 gcc ⇒ 头一轮
**不动 Rust 代码**（只改 CI 的 YAML + 两个脚本 + 文档）⇒ 证据由 CI 的 aarch64
作业给出（它就是仓库自己的 aarch64 runner）。漂移检查本机验了两端：删掉
`ops::kernel::f16::neon` 一条 ⇒ 报错并**同时点名两个模块**
（`f16::neon` 与 `f16::neon_q8`）⇒ 正好证明「一个过滤器覆盖两个模块」这件事。

**最终结果**（PR #373，2026-12-13）：aarch64 作业 **4.7 min，全绿** ⇒
11 个 aarch64-only 测试模块（44 条）全部在模拟器上跑过，其中 **25 条是第一次**。
整个 run **8 个 job 全绿**（Vulkan 20.7 min / 单元套件 10.3 min / x86 5.0 min /
集成 3.5 min / aarch64 4.7 min / python 1.4 min / big-endian 1.2 min / fmt 0.3 min）。

⇒ 而它**第一次跑就抓到了两个真问题**（上面那两个）—— 这正是「把从来没跑过的东西
放进 CI」的价值：它们不是「跑起来才知道有没有问题」，是**已经有问题了**，只是
没人跑过所以没人知道。

**教训**：

- **「某个架构专属」的测试，比「普通测试没跑」更隐蔽**：它不在 x86 的清单里，
  也不在 aarch64 的清单里 —— 两边都没有，因为两边都以为对方在跑。
- **过滤器是子串匹配**。靠「这个过滤器会不会匹配到那个模块」做推理时，先把
  语义验了再下结论（本机一条 `cargo test -- --list` 就能验）。

### 4.25 进程级 GPU 请求 ⇒ 邻居开了 GPU，CPU 逐位平价测试就失败（解释了两个里的一个）

`TODO.md` 的 TODO-026 从 2026-10-13 起记了一个**从没定位过**的现象：同一个未改动的
提交，重复跑全量 `cargo test --lib --features vulkan`，**失败集合每轮都变**；记录在案的
两个是

- `models::dots::vocoder::tests::q8_convolution_matches_scalar_layout_bias_stride_dilation_and_batch_tail`
- `models::qwen3::trunk::tests::qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries`

两者**单独跑 13/13 全过**，只在全量并行时偶发。§3.4 记的是同一族问题的另一面
（GPU 测试共享 `VulkanContext` ⇒ 结果非确定），但那一条只说了「GPU 测试互相干扰」，
**没有解释「CPU 逐位平价测试为什么会失败」**。2026-12-13 补上了这一半 ——
**但只解释掉了两个里的一个**（另一个被实测证伪，见下）。

#### 根因：GPU 请求是**进程级**的

当时（`dbe8ba21`，2026-10-13）的代码就是两行：

```rust
// src/ops/float.rs
pub fn gpu_requested() -> bool {
    GPU_ENABLED.load(Ordering::Relaxed)
}

pub fn get_vulkan_context() -> Option<&'static VulkanContext> {
    if !GPU_ENABLED.load(Ordering::Relaxed) {
        return None;
    }
    // …
}
```

`GPU_ENABLED` 由 `enable_gpu()` 置位，而 `enable_gpu()` 是**任何一个** GPU 测试都会调的
公共入口 ⇒ **任何一个测试开了 GPU，同进程里所有并发跑的测试的 matmul 都改走设备路径**。
于是 **CPU 逐位平价测试拿设备数值去和 CPU 参考值比**。

#### 两个记录在案的测试：**一个被这个机制解释，另一个实测被证伪**

| 测试 | 结论 | 依据 |
|---|---|---|
| `qwen3_cpu_prefill_…` | **机制成立**（历史上） | 2026-10-13 当时的 prefill **没有 CPU 作用域** —— `self.compute_policy.cpu_scope()` 是 `9ddf79f1`（**2026-10-21**）才加的（`src/models/qwen3/trunk/prefill.rs:172`）；而 Q8_0 投影走 `qtensor_owned.rs` 的 `matmul_q8_0_quantized_parallel_rows`，那正是带设备分支的入口 ⇒ 邻居开了 GPU，prefill 就上了设备 ⇒ 「batch=1 与 batch=N 逐位相同」这条 **CPU** 契约不再成立 |
| `dots::vocoder::q8_convolution_…` | **机制被证伪** ❌ | 见下 |

**dots 那条的链确实通到设备 —— 但结果与 CPU 逐位相同。** 链要跨五层才看得到：

1. `Weight::from_quantized` 在 `--features vulkan` 下把内核包成 `VulkanKernel`
   （`src/ops/kernel/mod.rs:530-531`，2026-10-08 起）；
2. `VulkanKernel::forward_batched` 只是委派给内层 CPU kernel
   （`src/ops/kernel/vulkan.rs:1998-2000`）—— **看起来像不上设备**；
3. 但 Q8_0 内核**没有**自己的 `forward_batched` ⇒ 走 trait 默认实现
   （`src/ops/kernel/trait_.rs:255-280`），它调 `forward_prepared(…, 0, 1)`；
4. `forward_prepared` 的默认实现转调 `forward_prequantized`
   （`src/ops/kernel/trait_.rs:137-152`）；
5. Q8_0 的 `forward_prequantized` 委派给 `matmul_q8_0_quantized_parallel_rows`
   （`src/ops/kernel/q8_0/mod.rs:44-66`），而那个函数的**设备分支排在
   `nth <= 1` 早退之前**、只看 `ith == 0` ⇒ **默认实现传的 `ith=0` 正好命中**。

⇒ 那个只有 32×3 大小的卷积，在「邻居开了 GPU」时**确实被提交给了设备**
（实测：`RUST_GPU_TRACE=1` 打出 `[GPU] dispatch #N n_in=32 n_out=3`）。

**但这不足以让它失败。** 实测（2026-12-13，本机 Intel 核显，临时探针，跑完已撤）：
同一份 fixture，CPU 路径与设备路径的结果 **201 个元素里 0 个不同**（逐位相同）。
原因就在 fixture 的构造上：**激活是整数 {-127, 0, 127}、权重是小整数 × scale**
⇒ 每个乘积与部分和都**可精确表示** ⇒ **累加顺序不影响结果** ⇒ 设备与 CPU 必然一致。
（该 fixture 自 **2026-09-09** 起一字未改 ⇒ 2026-10-13 当时也是这个结论。）

⇒ **结论**：这个机制**不能**解释 `dots::vocoder::q8_convolution_…` 的那次失败。
**它的成因至今未知。** 本节最初写的是「必然不等」——那是**从代码推断**，被随后的
实测**否证**了。⇒ TODO-026 的第二步**只关掉了一半**：qwen3 那条有机制，
**dots 那条没有**。

**需要复核**（逐条列在 [`TODO.md`](TODO.md) 的 TODO-026 条目里，这里只列结论）：

- **对 qwen3 那条的结论来自 git 考古，没有在真机上复现过它的失败** ⇒ 需要一台
  **有独显**的机器，分别对 `11fa565d^`（#313 之前）与 `11fa565d`（#313 之后）复核。
- **对 dots 那条，「成因未知」这个结论本身也只覆盖本机（无独显）与 CI（lavapipe）**
  ⇒ 需要一台 **有独显**的机器复核；在此之前它只是「本机未复现」。
- **本节所有关于「设备与 CPU 差多少」的结论都只在本机（Intel 核显）测过** ⇒ 需要在
  别的设备上复核。

> **教训**：**「机制能解释这类现象」不等于「机制就是这一次的原因」。**
> 本节第一版把「设备路径可达」直接写成了「结果必然不等」，而**可达 ≠ 不等**。
> 同一个 fixture 上跑一遍 CPU 与设备两遍、比对位，是一条命令的事 —— 而它恰好否证了
> 自己。⇒ **写「根因」之前，先把那条链的最后一环测出来**（本例是「最后几位差多少」）。

#### 为什么「单独跑必过」「失败集合每轮都变」

- **单独跑必过**：隔离跑时没有邻居开 GPU，`GPU_ENABLED` 保持 false ⇒ 测试在
  CPU 上 ⇒ 通过。
- **失败集合每轮都变**：哪个邻居先开 GPU、哪些测试恰好与它重叠，**由调度决定**。

⇒ 这就是 TODO-026 里「同一提交，重复跑，失败集合会变」的机制。
顺带解释了 §3.4 那条为什么必须分两层修：**光有设备锁不够**——并发的 CPU 平价测试
仍然看得见别的 GPU 测试设的全局 flag（#313 当时的 TODO 条目里点名过
`qwen3_cpu_prefill_…` / `qwen35_dense_prefill_…` 「在两次全量跑里交替失败」）。

#### 修法（2026-12-06/07，`11fa565d` / #313）

两层隔离，缺一不可：

1. **设备锁** `GPU_TEST_LOCK`（`src/ops/float.rs:160`）：lib 测试构建里 `enable_gpu()`
   先取这把进程级锁，guard 存进**测试线程的 TLS** ⇒ 所有 GPU 测试被串行化；
   进入/退出时 `reset_gpu_globals_for_test()` 清 `GPU_BROKEN`、共享 runtime 与
   `CommandSubmission::uncertain`。
2. **线程级策略**：`cfg(test)` 下 `gpu_requested()` 读**线程级** `GPU_ENABLED_TLS`
   （`src/ops/float.rs:68-87`）；`ComputePool` 在每次派发时把发起线程的请求快照给
   worker（`src/core/thread_pool.rs:416-423`、`:642-645`）⇒ **邻居开 GPU 不再传染**，
   且 session 与 worker 看到的后端一致。

回归测试两条，就摆在 `src/ops/float.rs` 里：
`gpu_request_is_scoped_to_the_test_thread`（邻居线程必须看不到 GPU 请求）与
`compute_pool_copies_the_test_gpu_request_to_workers`（worker 与发起线程必须同后端）。

#### 验证（2026-12-13，本机 x86_64 / 18 核 / 无独显 / Intel 核显 + lavapipe）

`cargo test --locked --features vulkan --lib` **连跑 5 轮**，逐轮记录失败集合并两两比对：

| 轮次 | 用时 | 结果 | 失败集合 |
|---|---|---|---|
| 1 | 158.18 s | 2379 passed / 1 failed / 371 ignored | {`models::diffusion::z_image::dit::tests::gpu_interleaved_qk_norm_rope_matches_the_host_chain`} |
| 2 | 166.85 s | 同上 | 同上 |
| 3 | 164.68 s | 同上 | 同上 |
| 4 | 167.59 s | 同上 | 同上 |
| 5 | 167.11 s | 同上 | 同上 |

**失败集合逐轮相同**（01 对 02/03/04/05 全部 `IDENTICAL`）⇒ 满负载下的失败集合是
**稳定的**，这正是「机制已消失」的判据。TODO-026 记的那两个 flaky
（`models::dots::vocoder::tests::q8_convolution_…`、
`models::qwen3::trunk::tests::qwen3_cpu_prefill_…`）与两条回归测试
（`gpu_request_is_scoped_to_the_test_thread`、
`compute_pool_copies_the_test_gpu_request_to_workers`）**5/5 轮全绿**。

**那唯一的一条失败不是 flaky，是本轮顺带挖出来的新问题。** 本机默认的 Vulkan ICD 是
**Intel 核显**（不是软件 ICD），而这条测试只在 `is_software_icd()` 时跳过
（`src/models/diffusion/z_image/dit.rs:2808`）⇒ 它**真跑了**，并与 host 链出现
**1 ULP 级**发散（`rows=3840 heads=30 dim=128`，发散行
`[768, 771, 772, 773, 774, 775, 776, 778]`，got `-1.2289251` vs expected `-1.2289249`）。
A/B 实测：`VK_DRIVER_FILES=<lavapipe>` ⇒ 打印 `skipped: software ICD` 并**通过**；
不设 ⇒ **失败**。

⇒ 而 **CI 的 vulkan job 强制 lavapipe**（`.github/workflows/ci.yml:560-561`）⇒
**这条守卫在 CI 上从来没有真正执行过**；[`VULKAN.md`](VULKAN.md) 记的是
「在生产规模下与 host 逐位一致」。⇒ 另立一条 TODO 记这件事（见
[`TODO.md`](TODO.md) 的「Intel 核显上，Z-Image 的 interleaved Q/K norm+RoPE 守卫与
host 链差 1 ULP，而它在 CI 上从未被真正执行」）。

⇒ 与 2026-10-13 那次的对照：本机**没有独显**（只有 Intel 核显与软件 ICD），设备分支即使被
打开也走不到独显；但**闸门逻辑与真机完全相同**（`gpu_requested()` 决定闸门，不决定
设备），所以「邻居开 GPU ⇒ CPU 平价测试被带走」这条链在两台机器上是同一条。

#### 直接测量：这条链的最后一环差多少

「设备路径可达」不等于「结果会不同」。⇒ 临时探针（跑完已撤）在**同一个 fixture** 上
分别跑 CPU 与设备两遍、逐位比对：

| 形状 | 设备是否被走到 | 与 CPU 的差异 |
|---|---|---|
| `dots::vocoder` 的 Q8_0 卷积（`in_ch=16, out_ch=3, length=67, kernel=2`） | **走到了**（`[GPU] dispatch #N n_in=32 n_out=3`） | **0 / 201 个元素不同**（逐位相同） |
| `qwen3` 的 prefill fixture（`len=64`） | **没走到**（fixture 的形状太小） | 0 / 8 —— 但这条**不能**当证据：今天的 prefill 有 `cpu_scope()`，历史上没有 |

#### 残余限制

① **集成测试（`tests/`）里的 `enable_gpu()` 走非 `cfg(test)` 路径** ⇒ 仍是**全局 flag、
无设备锁**。同一二进制里 GPU 测试与 CPU 逐位测试并发时，后者可能被带到设备上。
当前 CI 的 `integration` job 不带 `--features vulkan`（`.github/workflows/ci.yml:108-130`），
所以**不触发**；但这是一个**同族**的隐患，记在 TODO.md 的开放条目里。

② `--test-threads=1` 时 libtest 复用主线程，TLS 策略会留到下一个测试（下一个
`enable_gpu`/`gpu_test_guard` 会重置）⇒ 串行模式仍建议只跑 GPU 过滤集。

> **教训**：
>
> - **「测试跑在 CPU 上」不是测试的属性，是**那一刻**的属性**。任何进程级的后端开关
>   （GPU、SIMD、精度模式）都会让 CPU 逐位平价测试**在有邻居时**失去可比性 ⇒
>   这类开关在测试构建里必须**线程级**。
> - **「设备分支在早退之后」和「在早退之前」是两种语义**。`nth <= 1` 的早退看着像
>   「单线程就不上设备」，但设备分支排在它前面时，`ith=0, nth=1` 的调用**照样上设备**。
>   判断「某个测试会不会用设备」，要顺着**委派链**看，不是看入口函数。
> - **flaky 的「根因」要落到「谁在什么时候被改掉了」**。本条的现象记录于 10-13，
>   机制却是在 12-06 才被另一条（GPU 测试互相干扰）顺带发现并修掉的 —— 两条 TODO
>   说的是同一个开关的两面。
> - **「机制能解释这类现象」不等于「机制就是这一次的原因」。** 本节第一版把
>   「设备路径可达」直接写成「结果必然不等」，**被随后的实测否证**：那个 fixture 被
>   刻意做成可精确表示 ⇒ 设备与 CPU 逐位相同。⇒ **写「根因」之前，先把那条链的
>   最后一环测出来**（本例是「最后几位差多少」），并且**要照实写「这一条没解释掉」**。
>   一个诚实的「解释了一半」比一个完整的错故事有用得多。

### 4.26 零值不成立的 `Default`：删掉它比改写它便宜

§4.2 说「`Default` 的零值不成立」时才该用 `new()` 或**干脆不给 `Default`**。这条
（TODO-050）就是那个「干脆不给」的实例，而且它比 §4.2 里的 `KvFormat` 更极端：
`KvFormat::default() = F32` 至少还是**一条合法的**取值，只是与 CLI 想要的相反；而
`AukOptions` 的 derive `Default` **不是任何一条合法 recipe**：

- `sway_sampling_coef` derive 出 `None` ⇒ **均匀网格**；上游 `infer_auk.py` 的入口默认
  是 **`Some(-1.0)`**（时间网格被扭一下）⇒ 谁写 `..Default::default()` 谁就悄悄换成
  **另一条时间网格**；
- `steps` / `sample_rate` / `duration_sec` derive 出 `0` ⇒ 不是任何一条合法 recipe。

#### 为什么不是「手写一个与 pipeline 一致的 `Default`」

因为**没有一条「与 pipeline 一致的默认值」存在**：pipeline 至少有两条 recipe
（AuK-Base 与 AuK-Flash），而 `Default` 只能代表其中一条 ⇒ 手写 `Default` 等于把
「`Default`」这个词绑死在一条 recipe 上，而**另一条 recipe 的调用者**照样会写
`..Default::default()` ⇒ 它从「跑出别的数值」变成「跑出**另一条 recipe**的数值」，
**还是静默的**。⇒ 既然两条都得显式写，那 `Default` 就没有存在价值。

#### 判据：先看字段可见性（§4.2 的那条）

删 `Default` 会不会把 `new()` 请回来？**只有字段私有时才会** —— 字段私有 ⇒ 模块外
写不出结构体字面量 ⇒ 只能走构造器。`AukOptions` 的字段是 **`pub`** ⇒ 外部本来就能写
字面量 ⇒ 删掉 derive **不会**多出 `new()`，而**漏填从此是编译错误**：Rust 的结构体
字面量必须写满所有字段，除非写 `..Default::default()`（没了）或 `..某个实例`（显式的）。

⇒ 于是「构造期必填」这件事，**没有引入任何新 API**：`Default` 一删，构造点就**必须**
把配方写全。仓库里 8 个构造点**本来就写全了**（没有一个用 `..Default::default()`）⇒
零改动。

#### 守卫要放在**编译期**，而且要**真跑**

「这个结构体不许有 `Default`」是**编译期**的事实 ⇒ 运行时测试测不到它。做法是结构体
文档里放一条 **`compile_fail` doctest**：

````rust
/// ```compile_fail
/// // There is no `Default`: a half-filled recipe must not compile.
/// let options = rust_model_inference::models::diffusion::auk::AukOptions::default();
/// ```
````

再配一条**正例** doctest（完整配方写一遍）—— 正例保证「失败的原因确实是 `Default`
不存在」，而不是路径写错或类型改了。

**但 doctest 是另一个 cargo target**：`cargo test --lib` **从不跑它**。本 crate 在加这条
守卫之前**一条 doctest 都没有**（`cargo test --doc` ⇒ `0 passed`）⇒ 不给 CI 加一步
`cargo test --locked --doc`（2.7 s），这条守卫就只是**文档**。加完之后：

- 正常：`2 passed`；
- **负对照**（把 `Default` 加回去）：那条 doctest 立刻以
  “Test compiled successfully, but it's marked `compile_fail`” 失败 ⇒ 守卫是真的。

#### 顺带清掉的三件事

1. **`-1.0` 写在了两个地方**（CLI 的 `src/app/diffusion.rs` 与 HTTP 的
   `src/app/server/auk.rs`）⇒ 收进 `AukOptions::UPSTREAM_SWAY_SAMPLING_COEF`。
   **「与 pipeline 默认一致」这件事需要有一个地址**，否则它只是两处巧合。
2. **一条钉住 bug 的测试**：`tests/auk_dsp_unit.rs` 的 `auK_options_default_is_instruct_none`
   断言 `steps == 0` / `sample_rate == 0` ⇒ 那是 derive 的副产品，也就是**这个 bug
   本身** ⇒ 不能留。
3. **一处说谎的文件头**：那个文件的文件头声称测了「Instruct TTS plumbing：模板插入
   `<instruct=…>\n`」，而它**从没测过模板** —— 模板建在
   `AukTextEncoder::encode_with_audio` 里，要真 tokenizer 与权重 ⇒ 没有脱权重的测法。
   ⇒ 文件头照实改了。替换上去的测试有内容：把两个公开的配方常量**互相对齐**钉住 ——
   **AuK-Flash 的钉死网格就是上游 sway 在 4 步上的扭曲**（`dit.rs` 本来就钉了这个
   关系，现在它也改用常量 ⇒ 两个事实由构造保证一致）。

> **教训**：
>
> - **「零值不成立的 `Default`」有两个修法，「改写成 pipeline 默认」与「删掉」不是等价
>   的**：只要 pipeline 有**多于一条** recipe，前者就必然把 `Default` 绑死在一条上，
>   另一条 recipe 的调用者照样会被静默地换配方 ⇒ **该删的是 `Default` 本身**。
> - **守卫要放在能真正失败的那一层**：「这个类型不许有 `Default`」是编译期事实 ⇒
>   守卫必须是**编译期**的（`compile_fail` doctest），而且**必须真的被 CI 跑**
>   （doctest 是另一个 target；`cargo test --lib` 不跑它）。
> - **负对照是守卫的一部分**：「守卫会不会一直绿」要自己验一次 —— 把违规改回去，
>   看它是否真的红。

**需要复核**：

- **需要对照上游 `infer_auk.py` 复核那个 `-1.0`** ——
  `AukOptions::UPSTREAM_SWAY_SAMPLING_COEF` 的值来自上游入口的默认（§4.3 记的
  `infer_auk.py` 默认 `sway_sampling_coef = -1.0`），**本机没有上游源码可对照**
  ⇒ 需要拿到上游 `infer_auk.py` 确认默认仍是 `-1.0`；上游若改了默认值，这一条得跟着改。
- **CI 上那条 `compile_fail` 守卫已复核（2026-12-13）** —— CI 的 `suite` job 里新增的
  `cargo test --locked --doc` 一步在 PR #375 的那次运行里**绿了**（8 个 job 全绿）⇒
  守卫确实在 CI 上跑，不再只是文档。**这条之后的常态**：CI 此前从没有跑过 doctest ⇒
  任何新增的 doctest 都要确认落进了那一步，否则它仍然只在本机跑。

### 4.27 全仓 `Default` 体检：只有一个 `AukOptions`

TODO-050（§4.26）修的是 `AukOptions`。**那一类到底还有没有别的？** ⇒ 2026-12-13
全仓扫了一遍，结论：**没有**。

**扫的是两类实现**（缺一不可）：

- `#[derive(… Default …)]` —— **94 个**；
- 手写的 `impl Default for X` —— **42 个**；
- 合计 **136 个**有 `Default` 的类型。

**判据不是「零值是不是 0」，是「零值是不是这个类型的合法取值」** —— 因为
`AukOptions` 的零值里 `steps` / `sample_rate` 确实是 0（一眼可疑），但真正致命的
是 `sway_sampling_coef: Option<f32>` 的 **`None` 不是「未设置」，而是「另一条时间
网格」**（均匀网格）。⇒ 于是第二遍只查**带 `Option<…>` 字段**的类型：
**28 个类型、197 个字段**，逐类确认 `None` 的含义：

| 一类 | 例子 | `None` 的含义 | 判定 |
|---|---|---|---|
| **CLI / HTTP 的开关** | `CliOptions.compute`、`AukKnobs.auk_sway`、`TranscribeOptions.context_info`、`*_path: Option<PathBuf>` | 「**没给**」⇒ 由**边界**（CLI 标志 / 服务端配置）解析成真正的默认 | ✓ 正确写法 |
| **设备 / 权重槽位** | `BitLinearSlot.attn_k`、`MiniCpmV47Scratch.device` | 「还没装 / 还没拿到」 | ✓ |
| **运行状态** | `Playback.played`、`VadEvents.end_ms`、`IoState.output` | 「还没发生」 | ✓ |
| **文件缺失** | `Normalizer.charsmap`、`Bias.values` | 「这个 GGUF 没有它」（有文档） | ✓ |
| **显式语义** | `SamplingParams.seed` | 「不固定种子 ⇒ 随机」 | ✓ |
| **serde DTO** | `ExtraSettings.*`、`Settings.voice` | 「没给」 | ✓ |

**值得单独记的一对**：

- `AukKnobs.auk_sway: Option<f32>` —— **同一个语义，正确写法**：HTTP 的
  `None` 在 `AukDefaults` 那里被解析成上游默认（`-1.0`），**没有藏进类型里** ⇒
  与 `AukOptions` 那个「`None` = 均匀网格」正好相反。
- `CliOptions.compute: Option<ComputePolicy>` —— `ComputePolicy::default()` 是
  **`Cpu`**，而 CLI 实际想要的是 **`Auto`** ⇒ **看着像同类**。但 `None` 的含义是
  「没指定」，由 `compute_policy()` 用 `gpu` 标志在边界上解析（`src/app/cli/types.rs:250`）
  ⇒ **derive 的默认从没被当成 CLI 的默认用** ⇒ 无害。

⇒ **没有第二个「`None` 藏着另一条配方」的类型。**

#### 把结论变成**可执行**的：一份基线 + 一个漂移检查

「扫过了」这种结论过两个月就没人信了。⇒ 做成仓库里已有的那个形状（清单 + 对树自查
漂移，同 `scripts/aarch64_only_tests.py` 与 `scripts/ci-examples-suite.sh` 的做法）：

- `scripts/default_audit.py` —— 列出所有有 `Default` 的类型及其 `Option` 字段；
  `--check` 模式把当前集合与**基线**比对，不一致就**报错并列出差集**。
- 基线在脚本里（**144 条**），CI 的 `Rustfmt` job 多跑一步
  `python3 scripts/default_audit.py --check` ⇒ **新增一个带 `Default` 的类型 ⇒ CI 红**
  ⇒ 下一个人必须先看一眼它的零值、再把判定写进基线。

**负对照**：往 `src/` 里塞一个假的 `#[derive(Debug, Clone, Default)]` 类型 ⇒ `--check`
立刻失败并点名它 ⇒ 检查是真的。

#### 它已经**真红过一次**（2026-12-13）

cohere-asr-v2 的接入（#385 / #386）带来了一个新的带 `Default` 的类型
（`src/models/cohere_asr_v2/alignment.rs::Alignment`）⇒ **那个 PR 的 `Rustfmt` job 红了**
⇒ #387（`45af6644`）把基线补上了。

⇒ **这正是它该有的行为**：新类型没登记 ⇒ CI 不放行 ⇒ 于是有人被迫看一眼它的零值。
**但补基线的那一步只加了名字，没写判定**（基线在脚本里只是一个名单，判定本该写在这里）⇒
「强制判定」这一环被绕过去了 ⇒ **这里补上**：

| 类型 | 零值 | 判定 |
|---|---|---|
| `cohere_asr_v2::alignment::Alignment` | `words: []`、`unaligned: []`、`error: None` | **合法** —— 一条**空的对齐结果**（「没有词、没有未对齐项、没有出错」）。`error: None` 的含义是「没出错」，不是「未设置」⇒ 与 `AukOptions` 那一类无关 ✓ |
| `ace_music::conditions::Condition` | `caption: ""`、`lyrics: ""`、`duration_seconds: 0.0`、四个 `Option` 都是 `None` | **零值本身不是合法的条件**（`format_condition` 拒绝空的 caption），但 `Default` 只用来填 `Condition::new` 的**可选**字段，零值里那两条非法的部分永远到不了格式化器 ⇒ 无害。四个 `None` 的含义是「**没给**」，由上游自己的 `_meta_text` 变成 `N/A`（那是**上游声明的**口径，不是藏起来的配方）⇒ 与 `AukOptions` 那一类无关 ✓ |
| `ace_music::plan::Plan` | 六个字段全是 `None` | **合法** —— 「**计划一个字段都没写**」。解析器从 `Plan::default()` 起手，把 YAML 里有的字段填进去 ⇒ 每个 `None` 的含义是「计划没写这个字段」，由上游自己的 `_meta_text` 变成 `N/A` ⇒ 不是「另一条配方」✓ |

⇒ **判定必须写在文档里，不能只写进基线** —— 基线只是名单，它证明不了「有人看过」。

#### Qwen3 的 decode 分段计时器（2026-12-31）

`src/models/qwen3/trunk/util.rs::DecodeProfile` —— **零值是「还没量过」**：
`nanos: [0; 7]`、`steps: 0`。**合法** —— 计时器的零值就是「这个进程还没记过任何
一段」⇒ `enabled: false` 时它连累加都不做 ⇒ 与 `AukOptions` 那一类无关 ✓
（`enabled` 由 `RMI_QWEN3_DECODE_PROFILE` 决定，是个**测量开关**，不是配方）。

#### MiniCPM5 的流式工具调用和采样

| 类型或字段 | 默认值 | 判定 |
|---|---|---|
| `minicpm5_moe::tool_xml::Parser` | `pending` 为空，`scanner` 为 `None` | 合法。工具声明经 `Parser::new` 校验后，解析器还没有收到任何输出。读到完整的调用起始标记才创建扫描器。 |
| `minicpm5_moe::tool_xml::Phase` | `Name` | 合法。解析器已消费 `<function name="`，接下来要读函数名。 |
| `minicpm5_moe::tool_xml::Scanner` | 阶段为 `Name`，游标和起点为 0，区间和参数列表为空，三个状态标记均为 `false` | 合法。每次调用都从函数名首字节开始，此时还没有参数、JSON 字符串或转义字符。 |
| `SamplingParams.top_p` | `None` | 合法。请求未指定核采样阈值时，MiniCPM5 使用模型的默认值。显式传入 `Some(1.0)` 才会覆盖默认值并关闭核采样。 |

#### 它又真红过一次（2026-12-15）：PaddleOCR-VL 的四个缓存类型

#357（`1682de31`，PaddleOCR-VL-1.8 的元素识别）带来了**四个**带 `Default` 的类型
⇒ **`main` 自己就把这个检查弄红了** ⇒ ⇒ **所有还开着的 PR 的 `Rustfmt` job 都跟着红**
（CI 跑的是 PR 与 main 的**合并结果**）⇒ ⇒ 那四个类型的判定：

| 类型 | 零值 | 判定 |
|---|---|---|
| `paddleocr_vl::decoder::Cache` | `k: []`、`v: []` | **合法** —— 一条**空的 KV 缓存**（「这一层还没写入任何 key/value」）⇒ 零值就是「还没有」 ✓ |
| `paddleocr_vl::decoder::DeviceCache` | `decoder: None` | **合法** —— 「**还没建设备端的解码器**」⇒ `None` 的含义是「没建」，不是「未设置」⇒ 与 `AukOptions` 那一类无关 ✓ |
| `paddleocr_vl::mod::RequestCache` | 两个设备缓存都空 | **合法** —— 「**这次请求还没占设备**」✓ |
| `paddleocr_vl::vision::DeviceCache` | `graph: None` | **合法** —— 「**还没建设备端的图**」✓ |

⇒ 四条都是「**还没建 / 还没有**」那一类 ⇒ 零值就是这一类的正确值 ✓
⇒ 基线从 137 条变成 **141 条**。

⇒ **顺带一条流程上的教训**：#357 合并时**它自己的 PR 是绿的**（CI 跑的是「PR 头 × 当时的
main」的合并结果，那时 main 还没有 paddleocr 的类型 ⇒ 检查看不到它们）⇒ **检查只看得见
「合并结果」** ⇒ **一个 PR 把新类型带进 main 的那一刻，检查才变红** ⇒ ⇒
**「CI 绿」不等于「检查过了」**：带着 `Default` 的新类型合进 main 之后，
**下一个 PR 会替它红** ⇒ 所以那一步必须自己先跑一遍
`python3 scripts/default_audit.py --check`。

> **这个脚本自己先出过一次错，值得记下来**：第一版用
> `attrs.split(",")` 判断 derive 里有没有 `Default`，而**逗号后面的空格也在切分结果里**
> ⇒ `" Default" != "Default"` ⇒ **所有写成 `#[derive(Debug, Default)]` 的类型都被漏掉**
> （`AukOptions` 正好是这种写法 ⇒ **它自己没出现在基线里**）。⇒ **没有负对照，
> 这个脚本会一直绿着骗人。** 修法只有一行：`part.strip()`。
> ⇒ 这也是为什么「先写负对照，再写基线」的顺序不能反。

**顺带清掉一处过期前提**：§4.2 原来拿 `KvFormat::default() = F32` 当反例
（「与 CLI 实际想要的 F16 相反」）。**那条前提在 #374（`e8dc3a67`，2026-12-11）之后
已过期** —— 默认现在是 **F32 KV** ⇒ `KvFormat::default()` 与 CLI 的默认**一致**，
而且它**一个调用点都没有**（那个 derive 是死的）。§4.2 已更正，并把反例换成
`AukOptions`。

#### Wan2.1 文生视频的默认值（2026-12-17）

| 类型 | 默认值 | 判定 |
| --- | --- | --- |
| `video_generation::Sampling` | 五个采样选项均为 `None` | 合法。省略覆盖项时，由模型使用自己的采样配置。 |
| `video_generation::Solver` | `UniPc` | 合法。Wan2.1 默认使用 UniPC。 |
| `wan21::Options` | 832×480、81 帧、16 fps、seed 0、50 步 UniPC、CFG 5、shift 5、负提示词 `None` | 合法。几何和采样参数都在允许范围内。`None` 采用官方默认负提示词。 |
| `wan21::vae::History` | `frames` 为空 | 合法。第一次因果卷积根据输入形状分配历史帧，并以零填充。 |

#### Drama 3 TTS 的默认值（2026-12-25）

| 类型 | 默认值 | 判定 |
| --- | --- | --- |
| `drama3::Options` | 手写 `Default`：`max_frames=256`、`temperature=0.7`、`top_k=30`、`top_p=0.7`、`seed=42` | **合法 recipe**。这些值通过 `Options::validate()`，CLI 和 HTTP 边界用它们补齐省略字段。若改成 derive 的全零值，`max_frames`、`top_k` 和 `top_p` 会被校验拒绝，`temperature=0` 还会把采样变成贪心；因此必须保留手写实现。 |
| `drama3::attention::Attention` | derive `Default`：`keys=[]`、`values=[]` | **合法**。每次请求在第一帧前都还没有 KV 历史，首个位置先向空缓存追加；这不是未设置的另一条采样配方。 |

**Wan2.1 去噪那一步的复用缓冲区（2026-12-28）**

| 类型 | 零值 | 判定 |
| --- | --- | --- |
| `wan21::dit::Buffers` | 十三个 `Vec<f32>` 全是空的 | 合法。零值是「**还没分配**」：每块缓冲区在用之前都被 `resize`/`truncate` 到这一趟需要的准确长度，投影直接写进去、下一趟复用同一块 ⇒ 空向量不是「另一条配方」，也没有 `Option` 字段藏着语义 ⇒ 与 `AukOptions` 那一类无关 ✓ |

（这一条是 Wan2.1 设备路径那一轮带来的：投影的输出不再每次新建一块向量，而是写进模型自己
持有的那批缓冲区 —— 理由与数字见 §4.75 与 TODO-151。）

**需要复核**：

- ~~**需要在 CI 上复核这个漂移检查真的在跑**~~ —— **已复核（2026-12-13）**：它不只跑通了，
  还在 cohere-asr-v2 的 PR 上**真红过一次**（见上）⇒ 它确实在 CI 上执行、确实会拦人。
- **需要在 `references/` 那份参考副本上确认它没有自己的 `Default` 清单** —— 本次扫描
  **跳过了 `references/`**（它是 gitignore 的参考 checkout，不是我们的代码）
  ⇒ 若将来把它并入主线，这个基线要跟着重算。

#### VoxCPM2 的初始状态（2026-12-16）

| 类型 | 初始值与判定 |
|---|---|
| `voxcpm2::codec::convolution::ConvContext` | 空历史表示第一段输入，因果卷积在左侧补零。 |
| `voxcpm2::codec::{EncodeStageState, EncoderState}` | 新的参考或续写片段没有旧卷积上下文，各阶段从空历史开始。 |
| `voxcpm2::codec::{DecodeStageState, DecodeState}` | 新音频流的卷积历史和转置卷积尾部均为空，后续分块沿用同一个状态。 |
| `voxcpm2::network::transformer::Kv` | 空的 K 和 V 表示该层尚未处理任何前缀。 |
| `voxcpm2::Sampling` | 手写默认值与 OpenBMB 的公开生成接口一致，10 步、CFG 2、最多 4,096 块，未传种子时随机选取。 |

`SpeechRequest` 必须包含非空目标文本，构造时要求调用方提供文本，不实现 `Default`。

### 4.28 「GPU 策略在 rayon worker 上被查询」这道门，在 release 构建里原本**不存在**

**症状**：测试构建里 GPU 请求是**线程级**的（`GPU_ENABLED_TLS`，`src/ops/float.rs:98`
起），只有测试线程和 `ComputePool` worker 继承；rayon worker 看不到 ⇒ 在那里查策略会
**静默**拿到 `false` ⇒ 调用方直接走 CPU 路径 ⇒ **一个设备平价测试可以在根本没碰过
设备的情况下通过**。

**为什么这是洞而不只是「不好看」**：仓库本来有一道门（`gpu_requested()` 里的
`debug_assert!`），但 **`debug_assert!` 在 `debug-assertions` 关闭的构建里不存在**
⇒ `release-fast`（**真实权重跑用的那一档**：`tools/oracle/*/README.md` 与 TODO-026
条目都写着 `cargo test --profile release-fast`，而 `Cargo.toml` 的 `release-fast`
继承 `release` ⇒ `debug-assertions = false`）里**这道门等于没有**
⇒ 静默回落照旧。

**修法**：门改成**恒定编译**的函数 + `panic!`：

- `cfg(test)` 与 `cfg(feature = "vulkan")` 都**与 build profile 无关** ⇒ 这道门在
  **每个** test+vulkan 构建里都在，包括 `release-fast`；
- 门是**函数调用**而不是断言宏 ⇒ 结构上没有「被 `debug_assert!` 化」的那条路。

**实测**（本机 x86_64 / 18 核 / Intel 核显 + lavapipe；`ops::float::tests::` 9 条）：

| 实验 | 构建 | 新测试 |
|---|---|---|
| 门 = `panic!`（修好后） | `release-fast`（`debug-assertions` 关） | **通过**（门在） |
| 门降级成 `debug_assert!` | 同上 | **失败**（门没了 ⇒ 静默回落） |
| 门整个删掉 | dev（`debug-assertions` 开） | **失败**（负对照） |

⇒ **第二行就是改动前的状态**：`release-fast` 下那道门等于没有。
⇒ 这三行也说明**一条测试能同时守住两种 profile**：负对照是「删掉门 ⇒ 红」，
而「降级成 `debug_assert!` ⇒ 在 `release-fast` 下红」只有**关掉 debug assertions**
的构建才看得出来 ⇒ **CI 跑的那一档（默认 `test` profile）看不出这个区别**。

**回归测试**：`ops::float::tests::gpu_policy_from_a_rayon_worker_fails_loudly`
（`src/ops/float.rs:913`）—— rayon worker 里查策略必须**炸**，且消息要指名 rayon。
已有的两条继续覆盖另外两面：`gpu_request_is_scoped_to_the_test_thread`（邻居线程
看不到 GPU 请求）与 `compute_pool_copies_the_test_gpu_request_to_workers`
（worker 与发起线程同后端）⇒ **三面合起来才是完整的不变量**。

**顺带**：`enable_gpu()` 里那两条 `debug_assert!` 也改成 `assert!`。它们挡的是
「在 ComputePool worker / rayon worker 上调用 `enable_gpu()`」——那会**持有设备锁
直到池销毁**，把整个套件**死锁**。死锁在 `release-fast` 里是**挂起**而不是失败 ⇒
比静默回落更难查。

**没有改的**：生产构建**不需要**这道门 —— 非 test 构建里 `gpu_requested()` 读的是
**进程级** flag（`src/ops/float.rs:98` 的 `not(all(test, feature = "vulkan"))` 分支），
rayon worker 与调用线程看到的是同一个值 ⇒ 没有「看不见请求」这回事。
⇒ **这道门只在 test+vulkan 构建里存在**，范围就是它该在的范围。

**全套套件（2026-12-14，本机 x86_64 / 18 核 / 无独显 / Intel 核显 + lavapipe）**：

| 套件 | 结果 |
|---|---|
| `cargo test --locked --features vulkan --lib` | 2391 passed / **1 failed** / 373 ignored，170.77 s |
| `cargo test --locked --lib`（不带 vulkan） | 2221 passed / 0 failed / 157 ignored，166.88 s |

唯一那条失败是 §4.25 记着的**已知**那条（Intel 核显上 z_image 的 1 ULP 分歧）
⇒ **没有新失败** ⇒ 这道门没有误伤任何现行路径（今天没有任何路径在 rayon worker
里查策略）。

**需要复核**：

- **需要在 CI 上用 `release-fast` 复核这道门** —— 本机跑过上面三行，但 **CI 没有任何
  job 用 `release-fast` 或任何关掉 `debug-assertions` 的 profile** ⇒「门在每个
  test+vulkan 构建里都在」这句结论目前**只由代码结构保证**（门是函数调用，不是断言），
  **没有被 CI 实测**。复核方式：给 `vulkan` job 加一步
  `cargo test --locked --profile release-fast --features vulkan --lib ops::float::tests::`
  （本机实测：该 profile 的 lib 构建 ≈ 1 min，测试二进制链接 ≈ 2.5 min；CI 冷构建更贵，
  所以这条**要不要加由人决定**）。
- **需要复核这次改动没有误伤现行路径** —— 全套 vulkan lib 套件在本机跑过，结果见上。

### 4.29 EG2 文本塔的注意力是串行 O(n²)：池化 + 窗口化后 2000 token 从 46.9 s 到 14.9 s

**症状**：EG2 的**文本塔**（`src/models/embeddinggemma2/text.rs`）的注意力是**串行**的
`for i in 0..n_tokens { for h in 0..n_head { … } }`，每个 (i, h) 还 `vec![0.0; n_tokens]`
**重新分配一次** ⇒ ⇒ 输入越长，**CPU 利用率越低**。

**实测**（本机 x86_64 / 18 核 / Intel 核显 + lavapipe，`--compute cpu`，
真实权重 `models/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf`）：

| token 数 | Embedding 耗时 | wall | **CPU%** |
|---|---|---|---|
| ~280 | 2.46 s | 2.84 s | **243%** |
| ~560 | 6.61 s | 7.00 s | 199% |
| ~1000 | 16.52 s | 16.91 s | 161% |
| ~2000 | **46.12 s** | 46.54 s | **139%** |

⇒ ⇒ **加线程几乎没用**：2000 token 时 threads 1 → 8 只从 53.9 s 买到 48.0 s（**11%**）⇒
**这段工作基本不可并行**。而媒体路径（280 个 soft token）反而是 **552% CPU** ⇒
**视觉塔的注意力本来就是并行的**（`src/models/embeddinggemma2/vision.rs:639` 的
`pool.compute`）⇒ ⇒ **真凶是文本塔**。

**修法**（`src/models/embeddinggemma2/text.rs` 的 Step e）：

1. **把 (token, head) 派发到 `ComputePool`** —— 每个 (i, h) 写自己的
   `attn_out[i * attn_dim + h * head_dim ..]` ⇒ **不重叠** ⇒ 可并行；
2. **滑窗层只算窗口内的 key**（原来虽然不点积窗口外的 key，但**仍然扫全部 j**，
   而且 V 加权求和**也遍历全部 j**）⇒ ⇒ 滑窗层从 O(n²) 降到 O(n · window)；
3. **每个 worker 一条 scores 行**（不再每个 (i, h) 重新分配）。

**为什么能逐位一致**（这一条是本条能成立的前提）：

- `softmax_inplace`（`src/ops/softmax.rs:64`）的求和是 **f64 顺序累加**
  ⇒ 窗口外的 `-inf` 项贡献的是**精确 0** ⇒ ⇒ **把满长度的 scores 行换成窗口长度的，
  结果一位都不变**（max 不受影响，sum 只多了几个精确 0）。
- V 加权求和同理：窗口外的项权重是 0，累加 `±0.0` 不改变累加器（累加器从 `+0.0`
  起且只会加上非负乘积 ⇒ 不会出现 `-0.0` 的符号翻转）。
- 并行不改变数值：每个 (i, h) 由**一个** worker 算完，归约顺序与串行版完全一致。

**三重验证**：

| 验证 | 做法 | 结果 |
|---|---|---|
| 单元 | 新增 `attention_is_bit_identical_across_pool_widths`（合成模型，池宽 1/2/8） | **逐位相同** ✓ |
| 真实权重 A/B | 改动前后的 release-fast 二进制跑同一提示，比 768 维输出的**位模式** | 短提示 / 2000 token / 媒体路径 **三处全部逐位相同** ✓ |
| HF 参考 | `tests/embeddinggemma_2{,_text_oracle,_multimodal_oracle,_smoke,_vision_smoke,_audio_smoke}` | **21 条全绿** ✓（文本/视觉/音频都对上仓库里已提交的 HF 参考） |

**改完的数字**（新旧二进制对照，同一台机器）：

| token | 线程 | 旧 | 新 | 加速 |
|---|---|---|---|---|
| 280 | 1 | 2926 ms | 2948 ms | 0.99×（无回归） |
| 280 | 8 | 2500 ms | 1635 ms | **1.53×** |
| 1000 | 8 | 16235 ms | 6364 ms | **2.55×** |
| 2000 | 1 | 56828 ms | 47885 ms | 1.19×（窗口化本身就有收益） |
| 2000 | 8 | 46947 ms | **14887 ms** | **3.15×** |

⇒ **2000 token：46.9 s → 14.9 s**；单线程也有 1.19× ⇒ 窗口化是**算法层面**的收益，
并行化是**常数因子**的收益。媒体路径**没变**（15.9 s → 16.4 s，在 ±15% 的run-to-run
波动内）⇒ ⇒ **媒体路径的成本在视觉塔**（见 TODO-059 的更正）。

**顺带一：本机那份 EG2 的 GGUF 是过期的，重转就好了。**

`models/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf` 是 **2026-10-12** 的产物，
比 #211（2026-11-06 落地）早 ⇒ 它的 **tokenizer 块**是旧 converter 写的
（`tokenizer.ggml.model = "gpt2"` / `pre = "gpt2"` / `bos_token_id = 1` /
`add_bos_token = False`）⇒ ⇒ 仓库的 tokenizer **直接拒绝这个文件**
（`Unsupported tokenizer.ggml.pre "gpt2"`）⇒ ⇒ **EG2 在本机一直跑不起来**。

用仓库自己的 converter（`tools/converter/embeddinggemma2/convert_embeddinggemma2.py`）
对着同一份 HF 权重重转 ⇒ **新旧两个 GGUF 的 1376 个张量逐字节相同**，
差别**只有** tokenizer 那 5 个键（+ epsilon 的字面量写法，同一个 f32）⇒
⇒ 「本机文件唯一的缺陷就是 tokenizer 块」这件事，是**逐张量比对**出来的，不是推断的。

⇒ ⇒ **仓库的契约（`tests/embeddinggemma_2.rs:50-62` 钉死
`model == "gemma4"` + `add_bos/add_eos == true`）是对的**，
**unsloth 那个 GGUF 也符合同一个 tokenizer 契约**（它只是 arch 名与张量布局不同，
喂不进本仓库的 EG2 路径 ⇒ 不是替代品）。

**顺带二：仓库的两个 venv 全是坏的，症状很像「依赖没装」。**

`.venv` 与 `models/.venv` 的 `pyvenv.cfg` 都写着 `version = 3.12.3`，
但 `bin/python` 是指向 `/usr/bin/python` 的软链 —— **系统的 `python` 从 3.12 升到 3.14
之后，这个软链被带跑了** ⇒ ⇒ venv 的解释器变成 3.14，site-packages 还是 3.12 的
⇒ ⇒ **numpy / safetensors / gguf / torch / transformers / modelscope 全部 import 失败**。

⇒ ⇒ **修法一行**：`ln -sf /usr/bin/python3.12 .venv/bin/python`（两个 venv 各一次）⇒
**不用重装、不用下载**，torch/transformers 立刻可用。
⇒ ⇒ **教训**：venv 的 `bin/python` 指向的是**系统的 `python`**而不是 `pyvenv.cfg` 里
记的那个版本 ⇒ **系统换 Python 大版本时，所有 venv 会在同一天全哑** ⇒
⇒ 症状是「依赖没装」，但根因是**软链漂移** ⇒ 先查 `pyvenv.cfg` 与
`readlink .venv/bin/python` 的差，别急着重装。

**需要复核**：

- **需要在 aarch64 真机上复核 TODO-059 那条原始记录**（媒体路径 50.8 s、
  `user ≈ real`）—— 本机（x86_64）测到的是 15.9 s / 552% CPU ⇒ **不成立** ⇒
  那台机器上到底发生了什么，需要复核。
- **需要复核「视觉塔」这条新结论在 aarch64 上是否也成立** —— 本机的成本拆分是
  视觉塔 ≈ 14.8 s / 文本塔 ≈ 1.6 s ⇒ 复核方式：在那台机器上跑
  `--embedding --image` 并对比 `--embedding --prompt`（同 token 数）。
- **需要复核 `--compute vulkan` 下 EG2 的设备路径**（TODO-059 的第三条）——
  本机只有 lavapipe ⇒ 「设备为什么没接活」判不了。

---

### 4.30 EG2 视觉塔的注意力：瓶颈是实现不是算子量 —— 分块 + 共享归约改序后 8.5 s → 4.5 s

**症状**：EG2 的媒体路径（768×768 图）在 CPU 上要 14.5 s，视觉塔占其中 14.8 s
（TODO-059 的更正三）。TODO-059 当时把原因记成「**O(n²) 的算子量本身**」——
16 层 × 2304² × 12 head × 64 dim ≈ **130 GFLOP**，在本机（18 核 / AVX2）不到 1 s
⇒ ⇒ **那个归因是错的**：慢的是**实现**。

**实测**（本机 x86_64 / Intel Core Ultra 5 125H / 18 线程 / `release-fast`）：

| 项 | 值 |
|---|---|
| `has_avx512_fma()` | **false**（这机器没有 AVX-512，AVX2 是最快的向量宽度） |
| L1d / L2 / L3 | 48 KiB / 2 MiB / 18 MiB |

**分相归因**（`ATTENTION_QUERY_BLOCK=16`，一次调用的墙钟；把某一相去掉再测差值）：

| 相 | 耗时 | 占比 |
|---|---|---|
| QK（11 亿次 64 宽 `dot_f32`） | 0.081 s | 39% |
| softmax | 0.028 s | 14% |
| **V 归约** | **0.097 s** | **47%** |

⇒ ⇒ 归因和「算子量」的猜测完全不同。

**病根（一）**：原 `cpu_attention` 每个 (patch, head) 任务**重新分配一条
`vec![0.0; n_patches]`**（每层 27648 次分配），并且 V 归约是**手写的标量循环**。

**病根（二）**：共享的 `attention_value_reduce`（`src/ops/attention_value.rs`）
的 AVX2/NEON 实现是**维度在外**的：先遍历每个维度块，再遍历每个 token ⇒
**每条 64 B 的 cache line 只用了 32 B**，而且**整张 value 矩阵每个维度块重流一遍**
⇒ 一个 64 宽的 head 被走了 8 遍。

**修法**：

1. **query 分块**（`src/models/embeddinggemma2/vision.rs`）：一次走 16 个 query，
   每个 K 向量对整块只读一次；scores 行来自**每个 worker 一条**缓冲，而不是每任务一次分配。
   ⇒ **每个 (query, head) 的分数行仍然按同样的顺序产生、仍然过同一个
   `softmax_inplace`** ⇒ 只有 V 归约的舍入不同。
2. **共享归约改成 token 在外**（`src/ops/attention_value.rs`）：每个 token 的 value
   向量连续读一次，score 对整个宽度只广播一次。
   ⇒ **每个元素的累加顺序没变**（固定维度上项仍按 token 顺序来）
   ⇒ ⇒ **结果与旧形式逐位相同** ⇒ 新测试
   `the_token_outer_form_matches_the_dimension_outer_one_bitwise`（十种形状）钉住这一点。

**为什么第 2 条要改共享算子**：那个循环顺序对**所有**调用方都是病态的
（Unlimited-OCR、Ming Image、SenseNova-U1、Z-Image 的 DiT 与文本塔、AuK、Aion、
Idol、YuE2 都调它）⇒ ⇒ 修共享算子比在 EG2 里另写一份好。
因为输出**逐位不变**，这些调用方的结果也逐位不变 ⇒ 回归证据是「全量 lib 绿 +
逐位测试」，不需要每个模型重跑一遍 oracle。

**改完的数字**（同一台机器）：

| 指标 | 改前 | 改后 |
|---|---|---|
| 视觉塔注意力，16 层合计 | **8.50 s** | **4.54 s**（1.87×） |
| 整图 CPU，端到端 | **18.5 s** | **14.5 s**（1.27×） |
| 注意力的一次调用（同进程内背靠背，旧 vs 新） | 0.376–0.452 s | **0.193–0.227 s** |

**数值验收**（判据取「声明过的误差界」，不是逐位）：

| 检查 | 结果 |
|---|---|
| 视觉塔 vs HF fixture | relative L2 **1.07e-5**（界 1e-4），cosine 1.00000000 |
| 视觉文本 vs HF fixture | relative L2 **9.3e-6** |
| 最终图像 embedding vs HF fixture | relative L2 **0.0164**（界 0.022） |
| 设备塔 vs CPU 塔 | relative L2 **6.31e-6**（改前同一次跑：6.22e-6） |
| `cargo test --profile release-fast --lib` | **2230 passed / 0 failed / 157 ignored** |

**误差界的来源**：唯一与旧实现不同的是 **V 归约的 FMA**（旧的 `out[d] += score * v[d]`
是「先乘后加」两次舍入，新的 `attention_value_reduce` 用 FMA 一次舍入）
⇒ 单元测试 `vision_attention_matches_the_reference_order` 把新实现与旧顺序的参考
实现对比，门限取仓库既有的那套（`1e-4 * scale * sqrt(keys/64)`，与设备注意力检查同源）。

**测量方法上的两个坑**（这台机器噪音很大，load average 常在 7–11）：

1. **位置偏差**：每轮固定先跑 A 再跑 B，会系统性地让第二个吃亏
   （同一二进制两遍相差 6.9%）⇒ 必须**每轮交替顺序**。
2. **内层计时污染**：在每个 query 上打 `Instant::now()`（每层 27 万次）会把
   「softmax 占 45%」这种结论整个带偏 ⇒ 归因要用「**去掉某一相再测差值**」，
   或者在**同一进程内**背靠背跑旧/新两种实现取最小值。

**顺带**：TODO-059 的「视觉塔里剩下的串行段（RMSN

**设备路径没动** ⇒ 自动策略仍把视觉塔注意力交给设备；变快的是 CPU 那条。

### 4.31 EG2 视觉塔的 FFN：「81 GFLOPS 已经到顶」是错的 —— 病根是**串行的激活**

**症状**：§4.30 之后，注意力不再是 CPU 侧最大头，剩下的是 FFN（每层 ~400 ms）。
TODO-108 当时按算子量反推：3 × 2304 × 768 × 3072 × 2 ≈ **32.6 GFLOP/层**，
在 ~400 ms 里跑完 ⇒ **81 GFLOPS** ⇒ 相对 8 线程 AVX2 FMA 的理论峰值
（8 lane × 2 flops × 8 核 × ~3 GHz ≈ 384 GFLOPS）只有 **21%** ⇒
「已经接近上限，要提速得换算法而不是调循环」。

**那个结论是错的**，而且它自己的第 1 条待办就写着「先测清楚那 21% 去哪了」
⇒ 测完就推翻了它。

**隔离测量**（同进程内背靠背，8 线程，`release-fast`，权重与形状取视觉塔的真实值：
BF16 权重、2304 token × 768 / 3072，走生产路径的 `Weight::forward_batched`）：

| 投影 | 耗时 | GFLOPS |
|---|---|---|
| gate [768 → 3072] | 93.8 ms | **115.9** |
| up [768 → 3072] | 93.8 ms | 115.9 |
| down [3072 → 768] | 108.0 ms | **100.7** |
| qk [768 → 768] | 25.0 ms | 104.4 |
| **fused gate+up [768 → 6144]** | 173.4 ms | 125.4 |

⇒ ⇒ **kernel 本身在 100–125 GFLOPS**，不是 81 ⇒ ⇒ **那 400 ms 里有 62 ms
根本不是 matmul**。

**病根**：`src/models/embeddinggemma2/vision.rs` 的 FFN 激活是一个**完全没上池的
串行标量循环**：

```rust
for j in 0..gate_buf.len() {              // 2304 × 3072 = 708 万个元素/层
    gate_buf[j] = crate::ops::activation::gelu(gate_buf[j]) * up_buf[j];
}
```

16 层 ⇒ **1.13 亿次 `gelu`**（tanh 形式，每次一次 libm `tanhf`）⇒
⇒ **7.4% 的整图时间花在 8 个核里的 1 个上**。

**三种形式**（同一份数据、同一个进程）：

| 形式 | 每层 | 16 层 |
|---|---|---|
| 串行标量（改前） | 62.1 ms | **993 ms** |
| 池并行 + 精确 `gelu`（**已落地**） | 14.3 ms | 229 ms |
| 池并行 + 共享 SIMD `gelu_mul_approx_inplace` | 3.4 ms | 54 ms |

**落地的是中间那行**：把激活搬到池上（`gelu_mul_inplace`，写进 `up` 缓冲，
down 投影改读 `up_buf` —— llama 的 Gemma-2 分支也是这个约定）⇒
**逐位不变**：`gelu(gate) * up` 与 `up *= gelu(gate)` 是同一个乘积，IEEE 乘法可交换
⇒ 新测试 `the_pooled_activation_matches_the_serial_one_bitwise`（池宽 1 / 2 / 8）钉住
⇒ HF fixture 的数字也**一位没变**（视觉塔 relative L2 1.07e-5、视觉文本 9.3e-6、
音频塔 1.7e-6、音频文本 1.6e-6，改前改后完全相同）。

**为什么不用最快的那行**：共享的 `gelu_mul_approx_inplace` 用**多项式近似的 tanh**
⇒ 数值会变（实测相对 ~1e-8，比声明的界小得多）⇒ 属于判据 2 的改动；而且它多出来
的那 10.9 ms/层**在这台机器上测不出来**（见下）⇒ ⇒ **不值得为它引入一个有损改动**。

**这台机器分辨不出这个效应（灵敏度标定）**：

| 做法 | 结果 |
|---|---|
| 隔离测量（同进程、同数据、背靠背） | 62.1 ms → 14.3 ms，**4.3×** ✓ |
| 就地分层计时（两种形式交替） | 每层少 ~30 ms ⇒ 整塔 ~0.5 s |
| 端到端（12 轮同二进制配对，取中位差） | **-0.10 s**（噪音内） |
| **标定：把激活整个去掉**（结果错，只为计时） | 端到端只差 **0.3–0.65 s** |

⇒ ⇒ 最后一行的意思是：**这台机器的分辨率就是 ~0.5 s**，而 run-to-run 的波动是
±0.7 s（load average 常在 7–11）⇒ ⇒ **「端到端没变化」不是「没收益」，是
「测不出来」** ⇒ ⇒ **任何小于 0.5 s 的效应在这台机器上都不能用端到端数字宣称**
⇒ 媒体路径的端到端数字（13.4–14.6 s）本身就带 ±12% 的不确定度。

**顺带的结论**：

- **融合 gate+up 不值得做**：两次 gate（187.6 ms）对比一次融合（173.4 ms）⇒
  省 ~14 ms/层，在噪声里，而它要改权重布局（GGUF 里 gate/up 是两个张量）⇒ **不做**。
- **剩下的 279.7 ms/层**（三个 matmul）在 100–125 GFLOPS，离 AVX2 理论峰值还有距离，
  但这台机器没有 AVX-512 ⇒ 要再快只能换 kernel ⇒ **低优先级**。
- **文本塔的激活也是串行的**（`text.rs`），但只有 280 token × 2048 ≈ 57 万元素/层
  ⇒ **不值得**。
- **音频塔的激活也是串行的**（`audio.rs`，**两处**：conformer FFN 的 SiLU 与
  lconv1d 后的 SiLU）⇒ **2026-12-15 实测**：2 s 单声道片段 ⇒ 32000 采样 ⇒ 199 个
  mel 帧 ⇒ 两层 stride-2 下采样 ⇒ **50 行** ⇒ conformer FFN 的 SiLU 是
  50 × 4096 × 12 = **246 万**个元素（**4.60 ms** 串行，**1.63 ms** 上池），
  lconv1d 的是 61 万个（≈ 1.2 ms）⇒ ⇒ **上池只省 ~4 ms**，而**整条音频路径本机
  1.28 s** ⇒ ⇒ **0.3%** ⇒ ⇒ **不做** ⇒ ⇒ **EG2 三个塔里只有视觉塔的 FFN 激活值得
  上池**（因为它的行数是 2304 而不是 50）。

**关联**：`src/models/embeddinggemma2/vision.rs`（Step h 的 GeGLU）、
`src/ops/activation/gelu.rs`（`gelu_mul_inplace` / `gelu_mul_approx_inplace`）、
[`TODO.md`](TODO.md) TODO-108（已更正）。

---

---

### 4.32 EG2 的媒体路径在 HTTP 上是断的：CLI 能嵌图/音频，服务端却只要 mmproj

**症状**：CLI 的 `--embedding --image/--audio` 走的是
`models::embeddinggemma2::compute_media_embedding`（EG2 的文本/视觉/音频三个塔
在**同一个 GGUF** 里，本来就不需要投影器）；而服务端的 `/v1/embeddings` 的媒体
分支只有两条路：BGE visual，或者 `run_omni_embedding`（**要 mmproj**）
⇒ ⇒ **EG2 的每一个媒体请求都被拒**：

```
HTTP 400 {"error":"Multimodal embedding requires --mmproj on server startup"}
```

**病根**：`src/app/server/mod.rs` 的 `embeddings` 处理函数按「有没有 mmproj」
分流，而 EG2 的分流条件根本不在那里 —— CLI 那边有
（`app::arch_of(source) == "gemma4-embedding"`），服务端漏了。

**顺带发现的第二个洞**：文本分支调的是 `compute_embedding(source, prompt, 0)`，
而 **`0` 不是「默认」**：EG2 的 `EmbeddingGemmaTextModel::from_source` 把它交给
`ComputePool::new(n.max(1))` ⇒ ⇒ **HTTP 上的 EG2 文本嵌入一直是单核跑的**
（别的模型自己会 `resolve_thread_count(0, available)`，EG2 不会）。

**修法**：

1. 服务端的媒体分支加上 EG2：`arch_of == "gemma4-embedding"` ⇒ 不要求 mmproj；
   视频按模型自己的话说「not implemented」（400）；图像/音频走
   `compute_media_embedding`。
2. 线程数在服务端启动时解析一次（`resolve_thread_count(options.threads, available)`），
   存进 `EmbeddingBackend`，每个请求都带上 ⇒ 不再传 `0`。

**实测**（本机 x86_64 / 768×768 图 / `--threads 8`）：

| 请求 | 改前 | 改后 |
|---|---|---|
| 文本 `/v1/embeddings` | 200（但单核） | 200 |
| 图像 `/v1/embeddings` | **400 "requires --mmproj"** | **200**，与 CLI 的相对 L2 **1.5e-8** |
| 音频 `/v1/embeddings` | **400** | **200**，与 CLI 的相对 L2 **2.1e-8** |
| 视频 `/v1/embeddings` | 400 | 400 "EmbeddingGemma video embedding is not implemented" |

⇒ 那 1e-8 是 CLI 打印时 9 位小数的舍入，不是模型的差。

**线程数确实起作用**（同一台机器，同一张图）：

| `--threads` | 图像请求 |
|---|---|
| 1 | 41.8 / 42.4 s |
| 8 | 11.6 / 12.3 s |

⇒ ⇒ **不修线程数的话，HTTP 上的媒体路径会比 CLI 慢 3.6×**。

**新测试**：`tests/embeddinggemma_2_http.rs`（真实权重；没有权重时跳过）：
文本 768 维、图像与 CLI 一致、视频按模型自己的话被拒。

**关联**：`src/app/server/mod.rs`（`embeddings`）、
`src/models/embeddinggemma2/mod.rs`（`compute_media_embedding`）、
`tests/embeddinggemma_2_http.rs`。

### 4.33 Cohere Transcribe 2 的 CPU 侧收尾：并行化、卷积重写、Auto 策略与三档量化

2026-12-15 收尾。契约（九档格式、张量名、复现命令、逐档数字）在
[`tools/oracle/cohere_transcribe/validation.md`](../../tools/oracle/cohere_transcribe/validation.md)
与 [`docs/usage/cohere-transcribe.md`](../../docs/usage/cohere-transcribe.md)；
下面是**踩过的坑与定下来的口径**。

**1. 逐行工作切给 `ComputePool` 是干净的，但别名要先想清楚。**
encoder 的逐行工作（FFN 的 bias+SiLU+乘 up、残差、q/k 的 RMS norm + RoPE、
attention 的 score/softmax/加权累加、conv 模块、subsampling 卷积）都能按行切开
（`RowBuffer` / `ConstRows` / `parallel_range`，`pool.is_dispatching_here()` 时串行回落）。
固定样本的 transcribe 快约 1.4×（2.0 档）与 1.8×（nano 档），文本与词级时间戳逐位不变。
⚠ **但「同一个 buffer 上写回更早的行」是别名，不是并行**：conv 模块的 gated 值写的是
**紧凑布局** `[time, channel]`（depthwise 卷积按 channel 步长读它），而它的源在同一个
buffer 的 `[time, 2*channel]` 里 ⇒ 原地写会盖掉更早行的源。第一版就踩了这个坑
（transcript 从 35 个 token 塌成 1 个）。修法是把 gated 值算进**另一个** buffer
（`gated[t*d]`），depthwise 卷积改读它 —— 数值与原来逐字相同，但别名没了。

**2. 共享 kernel 的加速要保持「每个输出的累加顺序」不变。**
token-tiled 的 BF16/F32 AVX-512 kernel 原来**每个 token 都重解一遍权重行**；
改成「权重行解包一次放进 scratch、四个 token 交错算」后单核快约 20%。
逐 (row, token) 的累加顺序不动（`acc0` 收偶数 16 块、`acc1` 收奇数 16 块，
再 `hsum(acc0)+hsum(acc1)+tail`）⇒ 结果与 per-token kernel **逐位相同**
（`avx512_tiled_matches_per_token_bits` 守着）。交错只是为了打散 FMA 的依赖链，
不是为了改归约。

**3. 「Auto = 有设备就用设备」不等于「Auto = 更快」。**
这一档的设备路径要在第一个 token 之前在主机上转置权重并拷过去，这笔 setup
**比整趟还贵**：设备 3.10–3.29 s 对 CPU 2.30–2.50 s（16 线程、固定样本）。
⇒ 规则要按**一次性 vs 常驻**分：一次性的 CLI 请求留在 CPU 并打印
`compute requested=Auto backend=Cpu reason=device_setup_costs_more_than_the_run`；
常驻 server 复用已上传的权重 ⇒ 稳态设备更快（2.29 s 对 3.48 s）。
规则落在共享层（`ComputePolicy::one_shot_device_path_pays_off` /
`resolve_for_one_shot`），默认只有明确列出的档才回落 ⇒ 别档照抄即可。
**推论**：`--compute vulkan` 该按仓库通用规则走（能卸多少卸多少 + `backend=partial`
提示），不该比别的 partial 档更严 —— 一旦某档开始拒绝严格 Vulkan，用户就没有
「强制走设备」的选项了。

**4. 量化漂移不按位宽排序；小而关键的权重别量化。**
q6_k 51/56、q4_1 48/56、q5_k 47/56 —— K-quant 的 scale 搜索有时比 legacy 4-bit
块落得更差。差的都是漂移（标点、一个假名、一个 near-tie），不是实现误差。
词级时间戳的头（`align.*`）只有几 KB 却决定词边界 ⇒ **保持浮点不量化**
（共享量化器默认会把 2 维矩阵都量化掉，转换器要用 `keep` 把它们摘出来）。

**5. CPU 再提速的下一个杠杆被工具链挡住了。**
encoder 现在约 88% 是共享 GEMM；该 kernel 单核 22.6 GFLOPS，机器的 FMA 峰值约
64 GFLOPS（约 35%）。再往上是 AMX（`amx_bf16` 可用），但 **stable Rust 1.99 的 AMX
intrinsics 与 `#[target_feature(enable = "amx-tile")]` 都还 unstable**
（rust#126622），inline asm 的整块汇编器也不认那些助记符 ⇒ 要么 nightly，
要么给纯 Rust 仓库加 clang 的 C shim；而 AMX 还要求权重按 tile 重排后常驻，
现在的 `Weight` 只持有一份借用字节 ⇒ 得改共享权重层。

**关联**：`src/models/cohere_asr_v2/encoder.rs`、
`src/ops/kernel/simd_avx512.rs`、`src/compute/mod.rs`、
`src/app/asr/cohere_asr_v2.rs`、`tools/converter/cohere_transcribe/convert.py`、
`src/models/cohere_asr_v2/linear.rs`。

### 4.34 F32 KV 的设备路径与 CPU 逐位一致：差的那 1 ulp 来自 value 归约

2026-12-14 结案（Qwen3）。契约见
[`docs/usage/qwen3.md`](../../docs/usage/qwen3.md) §9.1 与
[`tools/oracle/qwen3/validation.md`](../../tools/oracle/qwen3/validation.md)。

**1. 逐算子探针比「整体对齐差」更能定位。** 原判断写的是「F32 注意力只有 Kahan
一种归约，所以与 CPU 不逐位一致」—— **方向对、位置错**：逐算子对拍下来，F32 档
只有**一个**算子与 CPU 不同（value 归约，3.6e-7 ≈ 1 ulp）；score 归约、softmax、
融合的 QK norm + RoPE 都是**逐位相同**。

**2. 1 ulp 会被残差流放大。** 逐层对拍显示 layer 0/1/2 的 K/V 逐位相同、layer 3
起不同（最坏绝对差 0.4）：残差流里各层贡献相加时 RMS norm 的 `mean_sq` 可能发生
严重抵消，1 ulp 的输入差会让 `1/sqrt(mean_sq + eps)` 差出几个百分点。
⇒ **F16 档整条前向逐位一致**，正因为它的 value 归约逐位相同。

**3. 归约顺序是「模型的声明」，性质同 numeric 档位。**
设备要复刻 CPU 的 AVX2 8 通道树：`((L4+L0)+(L5+L1)) + ((L6+L2)+(L7+L3))`。
第一次写成直线顺序时，探针在抵消数据上差了 0.14 的绝对值 —— 归约顺序的细节就是
这个问题的全部。档位由模型在加入时声明、运行时按主机 CPU 能力解析一次；
主机对不上时设备用不到 score 档 8，CLI 打印一行说明。

**4. 留下的缺口**：aarch64 的 NEON `dot_f32_neon` 是 4 累加器 + `vaddvq_f32`，
与 AVX2 的 8 通道树不同 ⇒ aarch64 主机上 F32 路径差在末位（要逐位就再加一个
NEON 档）；`RMI_SCALAR=1` 的 F64 累加同理；F32 KV 的显存是 F16 的 2 倍。

**关联**：`src/vulkan/ops.rs`（`check_qwen3_f32_kv_contract`、
`enable_f32_kv_cpu_reductions`）、`shaders/glsl/attention_scores_f32.comp`、
`shaders/glsl/attention_values_f32_kv.comp`、
`src/models/qwen3/trunk/session.rs`。

### 4.35 两处设备 kernel 的门禁「做成机制」，而不是写进检查单

2026-12-15 结案（PR #393 / #394）。

**逐投影路径的 scratch 容量**（`Weight::quantize_and_matmul_with_scratch`）：
不够时 `assert!` 出一条**指向 scratch 本身**的消息（不是「形状非法」）；
顺带修掉 K-quant 分支的**块数整除**（量化器要向上取整的块数）与**非对齐宽度
丢尾巴**（kernel 按整块读权重的行）。

**共享内存门槛**：`scripts/shader-workgroup-memory.py` 从 SPIR-V **量出全表**
（132 个模块，11 个超过 16 KiB）；补上唯一缺门槛的 `qwen35_attention`（16896 字节，
两条路径都查）；`operator_workgroup_bytes` 把门槛与 shader 的声明钉在一起
（测试直接读 shader 源码）；`scripts/vulkan-shaders.sh check` 现在核**每个** shader
的共享内存 —— 没门槛又超 16 KiB 的 ⇒ **CI 失败**。

⇒ **教训**：一个「已核对过」的清单会过期；把它变成**每次 CI 都重算的机制**
（从 SPIR-V 量，而不是从清单读），缺口才不会回来。

**这一批已结案条目的结论在别处**（本文件不重复）：

- Qwen4 的稠密投影换 flat 布局（2.3~3.0×，native / transposed / flat 的判决实验）
  → [`tools/oracle/qwen4/vulkan-chain.md`](../../tools/oracle/qwen4/vulkan-chain.md)；
- PiVo 编码器的投影改用共享 F32 分块 GEMM —— **前提被实测否证**（设备的边际成本
  0.050 ms/token 对宿主 0.113 ms/token，设备反而快 2.2×；瓶颈是每次 dispatch 的
  固定开销）→ `src/models/pivo/tests.rs::device_encoder_cost`；
- Q4_0 tiled matmul 的 unpack 不是杠杆（FLUNG 设备步 94.4% 在 5 个 Q4_0 投影上，
  但三个测量把选项排清了）→ `docs/develop/FLUNG_GPU_GRAPH.md`；
- `AukOptions` 的 derive 出来的 `Default` 不是合法 recipe → 本文 4.26 / 4.27。

### 4.36 CI 红了先分清「代码红了」和「环境没装上」

x86 dispatch 作业红了，而日志里 `test result: FAILED` 出现 **0 次** —— 一个测试都
没跑红。作业死在装依赖那一步：

```
::group::Run sudo apt-get update && sudo apt-get install -y qemu-user
Err:6 https://packages.microsoft.com/ubuntu/24.04/prod noble InRelease
  403  Forbidden
E: The repository '...' is no longer signed.
...
qemu-x86_64: command not found
##[error]Process completed with exit code 127.
```

runner 预置了一个微软 apt 源，它**时不时 403**；`apt-get update` 只要有**一个**源
失败就返回非零 ⇒ `&&` 短路 ⇒ **`apt-get install` 根本没执行** ⇒ qemu 没装上 ⇒ 下一条
命令 `qemu-x86_64` 找不到 ⇒ 退出码 127。**整条链上没有任何一行是关于这个 PR 的代码的。**

⇒ **`update && install` 把「一个源不可达」放大成「包没装」**。装包这一步要**容忍
update 的部分失败**（`sudo apt-get update || true`），并且**装完立刻校验工具在不在**
（`qemu-x86_64 --version`）—— 这样失败点落在「装包这一步」，而不是后面某条命令的
127（那个 127 说的是「有个命令没找到」，读的人要去猜是哪个、为什么没装上）。

⇒ **同一个脆弱点会一次打掉所有作业**：仓库里有 **5 处**
`apt-get update && sudo apt-get install`（x86 两处、aarch64、s390x、Vulkan）⇒
同一个源能同时打掉 5 个作业 ⇒ 修法要**一次做完**，别只修红的那一个。

⇒ **CI 红了先数「有没有测试真的跑红」**：日志里 `test result: FAILED` 的出现次数是
**0** ⇒ 这次红与代码无关 ⇒ 该做的是**重跑**（抖动）或修基础设施，而不是改代码。
同一份代码的上一轮运行是**绿的**（`60953fd1` 那轮 x86 dispatch = success）⇒ 判据
是「同样的代码上一轮绿不绿」，不是「这次红不红」。
⇒ 同理，**看失败的那几行属于哪个 step**：装包、编译、跑测试，是三种不同的病，
药也不同（重跑 / 修依赖 / 改代码）。**先定位到 step，再决定改不改代码。**

---

### 4.37 EG2 的文本塔与音频塔接上设备：显式策略门换成按形状的判断，文本塔的注意力用新的「token 距离带」

**测的是哪块卡**：本机（x86_64 / 18 核）**没有独显**，但**有 Intel 核显**
（`Intel(R) Graphics (MTL)`，Meteor Lake）⇒ ⇒ 本节的数字全部测在**核显**上
（`lavapipe` 也装着，是 CI 用的那个 ICD；下面的数字**不是**它的）。
⇒ ⇒ **核显是真实硬件** ⇒ ⇒ 「设备比 CPU 慢」这个结论在这台机器上是**硬件结论**，
不是软件光栅化器的结论 ⇒ ⇒ 唯一的例外是：**每次 dispatch 的固定成本极高**
（实测 ≈22 ms，见下），这是核显与独显最大的差别。

**要解决的问题**（[TODO.md](TODO.md) TODO-107 第 2 条）：
文本塔与音频塔的投影在 `--compute auto` 下**留在主机**，不是因为「试了不行」，
而是因为代码里写着

```rust
// src/models/embeddinggemma2/text.rs:260（改前）
#[cfg(feature = "vulkan")]
if crate::compute::ComputePolicy::legacy() == crate::compute::ComputePolicy::Vulkan
    && self.weight.try_vulkan_rows(input, output, rows, Some(pool))
{
    return;
}
```

⇒ ⇒ **门是「策略」而不是「运行时判断」** ⇒ `--compute auto` 永远不会走设备
⇒ ⇒ 而 `--compute vulkan` 下它们**早就在设备上**（trace：218 次 `rows=260`），
只是**没人验过那条路的数值**。

**三处改动**（加上第四处：两种策略的语义）：

1. **门删掉，形状说了算**（`text.rs` / `audio.rs`）：
   `try_vulkan_rows` 里面本来就有一道共享门
   （`rows * n_out` 小于 `min_gpu_matmul_outputs()`（默认 16K）就不上设备，
   CPU 策略下也拒绝）⇒ ⇒ 把外层那道显式策略门删掉之后，
   **形状决定「上不上」，策略只决定「允不允许」** ⇒ ⇒ 与视觉塔同一套规则。
2. **文本塔的注意力上设备**（`text.rs`）：
   文本塔是**双向**注意力，滑动层只看 **±512 个 token** 以内的 key
   ⇒ 设备上现有的 online kernel 只有两种 mask：`causal`，
   以及 vit_merger 用的 **`window` × `window` 的二维 patch 网格块**
   ⇒ ⇒ **token 距离带不是那个形状** ⇒ ⇒ 新加一种 mask：
   push 常量第 16 个字 `band`（`0` = 没有带）。
   - 三个 kernel 都加了：`attention_online_base.glsl`（窄）、
     `attention_online.glsl`（宽）、`attention_online_narrow.glsl`（外部 KV）；
   - `band` 用**固定偏移 64 字节**放在 push block 里 ⇒ 因为宽 kernel 的
     push block 更短（没有 `q_stride` / `round_f16` / `kv_is_f16`），
     不固定偏移的话两个 kernel 读的不是同一个字；
   - **带还剪掉了 key 的范围**：一个 workgroup 覆盖 8（或 16）个连续 query，
     它们能看到的 key 的并集是 `[query_base - band, query_base + GROUP + band]`
     ⇒ ⇒ 设备上的算术量是 **O(n · band)**，与 CPU 的窗口化注意力同阶
     ⇒ ⇒ 不是 O(n²)。
3. **音频塔的 conformer 注意力留在 CPU** ⇒ 见下面「为什么它没上设备」。
4. **两种策略的语义分开**（`src/compute/mod.rs` 的
   `ComputePolicy::shape_pays_for_dispatch`、`src/ops/kernel/vulkan.rs` 的
   `try_matmul`、`text.rs` 的注意力门）：
   - `--compute vulkan`（强制）⇒ **接线的都走 GPU** ⇒ 尺寸门**不适用**
     （门是「自动策略的判断」，不是强制策略的）；
   - `--compute auto`（自动）⇒ **按经验一部分走 GPU 一部分走 CPU**
     ⇒ 尺寸门（`rows * n_out` ≥ `min_gpu_matmul_outputs()`）说了算。

   ⇒ ⇒ 改前这两者是**同一套规则**（尺寸门对谁都适用）⇒ ⇒ 现在
   **`--compute vulkan` 下 trace 里一次 `gate-rejected` 都没有**
   （短提示的文本塔：24 层的注意力全部在设备上），
   而 `--compute auto` 下短提示仍然留在主机 ⇒ ⇒ **这就是两种策略的区别**。

   ⇒ **还留着一道门，那道门两种策略都适用**：kernel 自己的
   `rows < 4`（一行是 GEMV，设备上那次提交比 CPU 贵一个量级 ——
   YuE2 的 lm_head 2048×184704 实测设备 ~70 ms vs CPU ~8 ms）
   ⇒ ⇒ 所以 3 个 token 的提示在强制模式下是**注意力在设备、投影在 CPU**
   （新测试 `the_forced_policy_takes_the_text_tower_even_when_it_is_small`
   数的就是那 24 次提交）⇒ ⇒ 这道门不是「赚不赚」的判断，是 kernel 的形状问题。

   ⇒ ⇒ **这条规则本身要重新讨论**：`auto` 的判据（现在按形状）与这次改动
   对**全仓库**「什么时候上设备」规则的影响，都记在
   [TODO.md](TODO.md) TODO-109 ⇒ **当前合进去的版本没有恶劣影响**
   （默认的 CPU 路径逐位不变），但那条规则每个模型都在吃，值得单独评估一次。

**为什么音频塔的注意力没上设备**（实测，不是拍脑袋）：
conformer 注意力每层 **1.1 ms**（12 层 ≈ 13 ms），而整条音频路径 ≈ 1.28 s
⇒ ⇒ **占 1%** ⇒ ⇒ 音频塔的算术量 **99% 在投影上**，而投影已经在设备上。
它要上设备得有一个**带相对位置偏置（`q · rel_k[distance]`）+ tanh 门
+ 每维 Q 缩放**的 kernel ⇒ 现有的 online kernel 一个都不支持这三样
⇒ ⇒ **那不是接线问题，是缺算子** ⇒ 记成 TODO-107 第 5 条。

**数值**（本机 **Intel 核显**，`tests/embeddinggemma_2_device_parity.rs`，4 项全过）：

| 塔 | 形状 | 相对 L2 | cosine |
|---|---|---|---|
| 视觉塔 | 2304 个 patch | **6.31e-6** | 1.00000000 |
| 文本塔 | 260 个 token（媒体路径） | **7.74e-3** | 0.99997002 |
| 文本塔 | 1108 个 token（跨过滑动窗口） | **9.03e-3** | 0.99995995 |
| 音频塔 | 2 s（50 行） | **1.53e-6** | 1.00000000 |

⇒ 音频塔那个数从 1.14e-6 变成 1.53e-6，是因为**强制模式现在连小投影也走设备**
（13 行 × 1024 的 `relative_k_proj` 以前被尺寸门挡住）⇒ ⇒ 那是「强制 = 都走设备」
这条语义的直接结果，不是新误差。

**那个带是真的在起作用**（把 `band` 临时置 0 再跑同一个测试）：
跨窗口的相对 L2 从 **9.03e-3 涨到 2.32e-1** ⇒ ⇒ 那个 9.03e-3 是在测 mask，
不是空跑。

**误差是从哪里来的**（同一个探针测的，本机）：视觉塔的 soft token 相对 L2
**5.87e-6** ⇒ 把这批 soft token 喂给**同一个在 CPU 上的**文本塔 ⇒ 最终 embedding
的相对 L2 **6.62e-3** ⇒ ⇒ **文本塔把输入的扰动放大了约 1100×**
⇒ ⇒ 再加上文本塔自己设备路径的舍入（7.74e-3）⇒ ⇒ 媒体路径最终落在
**1e-2 ~ 3e-2** ⇒ ⇒ **这不是设备路径的 bug，是这个塔的性质**
（24 层双向 + PLE + 均值池化）⇒ ⇒ 任何设备路径的舍入在最终向量上都是
**百分点级** ⇒ ⇒ 「最终媒体 embedding <2%」这个声明对高频图不成立
（3.2e-2），要改成「设备路径的最终 embedding 与 CPU 差**几个百分点**」。

**媒体路径整体**（CPU ↔ `--compute auto`，本机同一张图/同一段音频）：

| 输入 | 改动前 | 改动后 |
|---|---|---|
| 768×768 图（高频） | 3.12e-2 | **3.21e-2** |
| 768×768 图（早先那张平滑图） | 6.28e-3 | 6.89e-3 |
| 2 s 音频 | **0.0**（逐位相同） | **2.02e-2** |

⇒ ⇒ **改动没有引入新的误差**：图像那两行的误差**改动前就有**
（视觉塔早就在设备上，误差被文本塔放大了约 5000×——这件事本身还没查清，
记成 TODO-107 第 6 条），音频那一行是**改动前 `--compute vulkan` 就有的**
（2.02e-2，改动前 `--compute auto` 是逐位相同的 0.0）⇒ ⇒
**这次改动的效果是让 `auto` 吃到了设备路径本来的误差**。

**耗时**（本机 **Intel 核显** / 8 线程 / 换顺序取每档 3 次的最小值）：

| 路径 | CPU | `--compute auto` | `--compute vulkan` |
|---|---|---|---|
| 768×768 图 | **12.42 / 12.76 s** | 22.75 / 23.75 s | 23.36 / 23.68 s |
| 2 s 音频 | **1.53 / 1.53 s** | 3.94 / 3.94 s | 4.11 / 4.25 s |
| 文本塔单独（260 token） | **1.89 s** | 6.78 s | 6.69 s |

⇒ ⇒ **核显上设备路径比 CPU 慢 1.8×（媒体路径）/ 3.6×（文本塔单独）**
⇒ ⇒ 而且**不是启动成本**：常驻服务端（`--compute auto`）连续 4 个请求是
21.5 / 21.9 / 22.3 / 22.6 s（CPU 服务端是 12.0 / 12.0 / 12.2 s）
⇒ ⇒ **每次请求都付一遍**。

**为什么慢：每次 dispatch 的固定成本 ≈22 ms**。文本塔的 218 次小投影
（每次 260×512×512 ≈ 136 MFLOP）在核显上比 CPU 多花 4.9 s
⇒ ⇒ **4.9 s / 218 ≈ 22 ms 每次 dispatch**，而这 218 次的实际算术量
在 CPU 上只有 218 × 1.4 ms ≈ 0.3 s
⇒ ⇒ **核显上的设备路径是「每提交一次要 22 ms」的形状**
⇒ ⇒ 视觉塔那 113 次**大**投影（每次 2304×768×768 ≈ 2.7 GFLOP）就刚好打平
⇒ ⇒ ⇒ **门槛该按「每次 dispatch 的工作量」定，不该按「输出元素个数」定**：
核显上一次 dispatch 要覆盖 22 ms ⇒ 需要 **~2 GFLOP**；
独显上一次 dispatch 的提交成本约 20 µs ⇒ 需要 **~2 MFLOP**
⇒ ⇒ **同一条规则在两种卡上差 1000×** ⇒ 记成 TODO-107 第 7 条。

⇒ ⇒ 「上了设备之后赚不赚」这一条现在**在本机核显上有答案了：赚不到**
⇒ ⇒ **但那是核显的答案**：pr169 在**另一台真独显**上记录的是
「自动 6.3 s vs CPU 14.3 s」（设备快 2.3×，那时只有视觉塔在设备上）
⇒ ⇒ **独显上文本塔的设备路径仍然没测** ⇒ 留在 TODO-107 第 1 条。

**判据**（沿用仓库惯例）：

- 数值：**声明误差界**，不声称逐位相同 ⇒ 塔级 1e-6 ~ 9e-3，
  媒体路径整体**几个百分点**（随输入走）；
- 性能：**同一台机器**实测三档，**不得引用别机的数字**
  ⇒ 上面的 12.4 / 22.8 / 23.4 s 是**本机 Intel 核显**的数
  ⇒ **独显的数还没测**（pr169 在另一台真独显上记的是视觉塔那一半：6.3 s vs 14.3 s）；
- 差距要归因到具体算子 ⇒ 核显上慢 1.8× 的原因是**每次 dispatch ≈22 ms 的固定
  成本**（文本塔 218 次小投影），不是算子慢 ⇒ 音频塔的注意力留 CPU 的理由是
  **实测占 1%**，不是「没空写」。

**新测试**：`tests/embeddinggemma_2_device_parity.rs`
（视觉塔 / 文本塔 / 文本塔跨窗口 / 音频塔）、
`src/vulkan/ops.rs` 的 `video_gpu_banded_attention_matches_the_cpu_window`
（窄 kernel 与宽 kernel 各一组，参考实现是 CPU 的窗口本身）。

**关联**：`src/models/embeddinggemma2/{text,audio}.rs`、
`src/vulkan/ops.rs`（`AttentionRuntime::forward_banded`、
`record_online_attention_banded`）、`src/vulkan/ops/external_kv.rs`、
`shaders/glsl/attention_online{,_base,_narrow}.glsl`、`shaders/manifest.sha256`、
`tests/embeddinggemma_2_device_parity.rs`、
[TODO.md](TODO.md) TODO-107、
[oracle README](../../tools/oracle/pr169/README.md)。
### 4.38 Gemma4 的 GeGLU：SIMD 化不需要 Padé，对拍的关口是两次 F16 舍入

2026-12-16 结案（原 TODO-002）；当日补 NEON。

**口径先说清**：下文的 llama.cpp 只是**对拍参考**，不是要追求的「语义」——参考
换成 safetensors 原始权重同样成立。仓库对精度的要求只分两档：pinned Oracle 测试
要逐位；日常推理「跑通、结果差不多」即可，误差不逐位追。本条讲的两次 F16 舍入，
恰好就是「差多少」的分界线。

**先纠正一条过期的前提**：TODO-002 写的是「用 Padé [7/6] 近似 tanh」，理由是
「x86 没有 tanh 指令」。但仓库里早就有 `src/ops/math/tanh.rs::tanh_approx_avx2`，
它是 **Cephes 式 exp**（不是当年那个 Schraudolph 原型）——实测对 libm `tanhf`
的**最大绝对误差 1.8e-7**（|x| ≤ 10）。TODO 里「5-10% 误差 → 必分叉」那句针对的是
被回退的原型，不是现在这个 kernel。⇒ **Padé 这一层根本不需要写。**

**真正的坑是 F16 语义，不是精度**：llama.cpp 的 F16 GEGLU 之所以能被逐位复现，
靠的是两处**存储精度**而不是公式：
1. `ggml_vec_gelu_f32` 先把 gate **舍入到 F16** 再算激活；
2. 激活算完**先存回 F16**，再乘 `up`。

SIMD 版必须把这两步都带上（F16C 的 `_mm256_cvtps_ph` / `_mm256_cvtph_ps`），
否则误差是 5e-4 量级（f16 量化本身），而不是 2e-7。带上之后：
**元素级 2.49% 与精确档差 1 个 F16 ULP，最大绝对差 1.9e-6**——而且这些元素集中在
**激活本身可忽略的负尾**（gate ≈ -3.8 时激活塌到 ~1.8e-4，F16 间距只有 1.2e-7），
对 FFN 贡献是噪声量级。

⇒ **教训一：近似路径的「够不够准」，由张量 dtype 的粒度决定，不由近似式自己的误差
决定。** 这里 f16 的相对粒度 ~5e-4，所以 tanh 只要做到 ~1e-7 就够；做到 1e-3 就
完全白搭。同理，「逐位一致」的门槛也是 dtype 决定的：f16 的粒度决定了 1 ULP 的
抖动是常态。

⇒ **教训二：融合激活的逐位一致性来自「存成什么精度」，不是来自公式。** 同一个
公式，gate 是不是先过 F16、激活是不是先落 F16，决定了它跟 llama.cpp 是否逐位相同。
移植 SIMD 版时，公式对、但少了两次舍入，照样不逐位。

**落地形态**：只加**一个公共算子** —— `src/ops/activation/gelu.rs` 的
`gelu_ggml_f16_approx_mul_inplace`（x86_64：AVX2 + F16C；aarch64：NEON），
**不加分发开关、不接线**。
哪个模型用不用这条路径，是**那个模型自己的决定**：gemma4 现在**不接**（它的
pinned Oracle 是逐位对拍，近似档的 ~1e-7 漂移在 pre-softmax logits 上可见）✓；
只做打分、不做逐位对拍的路径将来更适合接 ✓。

**NEON 是当天补的**：第一版只写了 x86——测量（E2B 上精确/近似交替跑）和被回退的
原型史都在 x86 机器上，本地又没有 aarch64 硬件与交叉工具链，NEON 侧速度测不了、
正确性也没人跑过；公共算子留一个架构空洞不该发生。补上的 NEON 版复用
`tanh_approx_neon` / `exp_approx_neon`——仓库既有但一直没有调用者的代码（tanh.rs
里那条「待验证」从此有了第一个调用者），结构上与 AVX2 版同构：同一套 Cephes
多项式 + FMA。两个参考值测试改为双架构，CI 的 aarch64 QEMU 套件加过滤器
`ops::activation::gelu::tests::gelu_ggml_f16_approx` 跑它们；编译检查走既有的
`aarch64 NEON kernels` job。**aarch64 没有性能数字**——没有硬件，QEMU 吞吐不是
数字；精度由同一个「贴参考值」断言在 QEMU 下覆盖。

⇒ **教训三：算子的「严格 / 近似」是调用方的选择，但别急着给全局开关。** 仓库的
口径是「kernel 选哪条路由 runtime feature detection 决定，严格/近似是调用方挑」
（见 `.agents/skills/operator-internal-dispatch/SKILL.md`）；而「哪个模型要哪一档」
是模型自己的事 —— 先把算子和数字做出来，接线时再按模型决定，比先立一个全局
env var 更干净 ✓。

**实测**（E2B Q8_0，x86-64 AVX-512 主机 48 线程，`--temp 0 --max-tokens 128`，
精确/近似交替跑以抵消机器负载波动，load average ~8.8）：

| 指标 | 精确档 | 近似档 | 变化 |
|---|---|---|---|
| Prompt（prefill） | 33.1 t/s | 46.2 t/s | **+37%** |
| Generation（decode） | 14.8 t/s | 16.2 t/s | **+12%** |

TODO-002 估的是「decode +5-8% ETE」，实测 decode +12%、prefill +37%。

**token 级代价**（8 条提示 × 64 token，temp 0）：**5 条逐字一致，3 条分叉**。
这个「分叉」不是近似档独有的问题：同一批提示在 `RMI_SCALAR=1`（只改
`polynomial` 的 FMA 与否，误差 ~1e-7）下也有 2 条分叉 ⇒ **gemma4 的贪心解码在
1e-7 量级上本来就不稳**，近似档没有引入新的性质，只是多一个可选项。

⇒ 结论：**默认逐位不变**（gemma4 未接线 ✓）；近似档作为公共算子已经就位 ✓，
要不要用、用在哪条路径上，由各模型自己决定 ✓。

### 4.39 请求体的字节上限是内存护栏，不是策略上限

**结论**（2026-12-16 审阅 #406 时定下）：HTTP 请求体的大小限制**不该承担策略**。
策略上限是**模型的上下文**，而且仓库已经用 token 口径在做了：

```
"Prompt (N tokens) plus output budget (M) exceeds model context (C)"  →  400
```

所以字节上限只剩一件事：**内存护栏**。而它一旦被当成策略，就会出事故 ——
`text_backend_routes` 的模板档当时**没有**挂 `DefaultBodyLimit` ⇒ 落到 axum 的
默认 **2 MiB** ⇒ **1M token 的 prompt（≈ 3~5 MB）会在进 handler 之前就 413**，
客户端拿到的是通用的「payload too large」，而不是模型侧那句精确的
「exceeds model context」⇒ 排障方向被带偏。

**数字**（UTF-8）：1M token ≈ 3~5 MB —— 英文 ~4 字符/token ⇒ 4 MB；中文 ~3 字节/字
⇒ 3 MB；再加 JSON 转义与工具 schema 的 10~30%。⇒ **2 MiB 会咬**；8 MiB 只是
「1M 上下文贴边、2M 就炸」；32 MiB 对 1M 上下文还有 6~8 倍余量。

**决定**：模板档与旧文本路径**统一 32 MiB**。不抄图片那条路径的理由（那是为 base64
图片定的），也不按「纯文本应该更小」缩到 8 MiB ⇒ 统一常量最简单、运维也看得懂。
内存画像不变（仓库本来就能接 32 MB 的 body）。

**顺带两件事**：
① body 在拿到 generation permit **之前**就被 `Json` extractor 读完并驻留 ⇒
「干脆不要上限」是错的（无界内存）⇒ 护栏必须留着；
② 上限固定下来之后，它迟早会变成新的「策略上限」（上下文变大时它不跟着变）⇒
按 `context_length` 动态推算的事记在 TODO-127（llama.cpp 那样只留 token 口径的检查）。

### 4.40 全词表 logits 门禁分成两档：逐值 vs 分发等效

**结论**（2026-12-17 审阅 #359 时定下）：MiniCPM5 的 oracle 有两档门禁，
**它们量的是不同的东西**：

| 档 | 什么时候用 | 判据 |
|---|---|---|
| **strict**（逐值） | 两侧是**同一份权重**（F32/F16 权重 + F32 KV） | greedy ID 相同 ∧ `max\|Δ\| ≤ 0.001 + 0.0001×peak` ∧ `RMSE ≤ 0.00001 + 0.0001×rms` |
| **lossy**（分发等效） | 两侧走的**不是同一套算术**（打包/BF16 权重的激活舍入、F16 KV 的舍入、原生激活与 scale 算术 vs ggml 的 kernel） | 决策等价 ∧ 分布距离有界（余弦 ≥ 0.85） |

**为什么**：两侧**走的不是同一套算术**（同一个 GGUF，但打包/BF16 权重要舍入或量化激活、
F16 KV 要舍入缓存的键和值、原生路径用原生激活与 scale 算术而参考路径用 ggml 的 kernel）
⇒ 逐值差由**格式和两边的约定**主导 ⇒ 逐值门禁量的是格式，不是实现。之前用同一把尺子
量两种东西，结果是「28 个打包导出一个都没过」，而其中 26 个的**贪心序列与参考完全一致**。

**lossy 档的决策等价怎么算**：
- 贪心 token 必须相同（这正是仓库给别的模型打 `Verified` 用的口径，见
  `docs/develop/SUPPORTED_MODELS.md`）；**或者**
- 参考自己就没把前两名分开（它的 top-two margin ≤ 逐值容差的十倍）⇒ 这种翻转
  不算分歧（实测 Q5_K_M 的首步 margin 是 0.0035，而 IQ1_M 是 0.9867 ⇒ 两者分开）。

**strict 档需要共同并列规则**：stock llama.cpp 与本仓库打破专家并列的约定不同 ⇒
两者比出来的 4.4e-4 是**约定差异**，不是实现差异 ⇒ strict 档要对着
`check_reference_ties` 那一档比（残差 1.13e-5 / 5.13e-6）。

**改完之后**：记录下来的运行里，Q4_K_M 的五个对比、28 个打包导出里的 26 个、
24 个 CPU 扫过里的 23 个、F32 与 F16 稠密导出，全部满足分发等效；**只有 IQ1_M
和 IQ1_S 不过** ⇒ 记成 TODO-130。

⇒ **MiniCPM5-15B-A2.5B 的状态从 `Experimental`（部分适配）升到 `Verified`**：
`docs/develop/SUPPORTED_MODELS.md` 的「当前覆盖」列现在写明已验证的组合（官方 Q8_0 / Q4_K_M、
本地 F32/F16 稠密导出与 26 个本地打包导出，**不含 IQ1_M / IQ1_S**）——这正是那一句
「`Verified` 不等于所有量化格式都已验证；只保证『已验证格式』列出的组合」允许的做法；
`docs/MODEL_LIST.md` 的备注列相应改成 `√` 加运行时注意项（Auto 保留主机调度、
IQ1_M / IQ1_S 两个导出不要用）。

**顺带**：MiniCPM5 的 Python 测试（oracle 29 项 + 转换器 11 项）**原先不在 CI 的
名单里** ⇒ `scripts/ci-python-suite.sh` 自己写着「新测试文件必须加进这里，否则永远
不会被跑」⇒ 已把两个文件加进去。

### 4.41 TODO-005 结案：「三档共用 kernel」的共用早就发生——在宏那层

2026-12-16 结案（原 TODO-005，与 TODO-004/005 审阅、rope with_table NEON 同一 PR）。

TODO-005 原是「F32 / F16 / BF16 的 SIMD 收敛计划」，最后剩的一条是「三档精度共用
一个 kernel：收敛到单个 `matmul_f32_vs_f32_simd` 核心」。审阅现场后**以「宏即是
收敛点」闭合**，不开工：

- **三份 dtype 文件里真正不同的只有 unpack 函数**，各 3~5 行：f32 是 `loadu`、
  f16 是 `cvtph`、bf16 是 `slli` 位技巧。load/convert 指令本来就是 dtype 的本质
  差异（且 bf16 不吃 F16C 门禁、f16 吃，这个差异必须留在调用点）；FMA 累积循环、
  尾部处理、行迭代**只写了一份**，在 `avx2_matmul_packed!` 宏体里。
- **单点维护的收益已经兑现过**：2026-11-23 在共享宏里发现的两个尾部 bug，修一处
  三个 dtype + avx512 全部同时修好、回归测试同时锁住。
- 设想的「收敛到单核心」落地形态只能是泛型函数 + unpack trait（等价于把宏换成
  trait 单态化）：机器码相同、源码结构同构，纯换个拼法，零性能/精度收益，却要冒
  动 md5 基线的险（F32↔BF16 bit-exact 是 pinned 门禁）——「没有实测收益不动」，
  这笔账不成立。
- 真正剩下的 duplication 是两份宏骨架（avx2 的 8-lane 与 avx512 的 16-lane），
  合并要参数化 lane 宽度、codegen 不可控，仅在两骨架同改的场合才考虑，不单独立项。

⇒ **教训：「共用」不等于「单一入口」。** 宏单态化和 trait 单态化在机器码层面
等价，而维护收益来自「差异只有一份、其余共享」，这已经由宏达成；把宏换成泛型
只是把拼法统一，不是把共享程度提高。判断一个收敛计划还剩多少价值，先数
「真正不同的代码有几行」——这里答案是每个 dtype 3~5 行 unpack。

同 PR 附带：rope `with_table` 家族的 aarch64 NEON 落地（TODO-005 原 item 2）——
`rope_neox_inplace_with_table_neon`，bf16 舍入在整数 lane 里做（aarch64 无 bf16
转换指令时 RNE 是纯位运算：加 `0x7fff + lsb` 取高半），乘加序逐 lane 镜像
`with_table_avx2`/scalar 的 bf16-round 契约；对拍测试对 scalar **逐位**相等、
进 CI 的 aarch64 QEMU 套件；「检测到 NEON → 跑标量」的怪形状同 commit 清掉。
Breeze / Vela3 / Yue2 在 ARM 上的 rope 从此走 NEON。

#### 留档：AVX-512（zmm）接线记录

TODO-005 的条目本身按它自己的要求移出了 `TODO.md`（"条目暂留作 squash 记录，
下次清理时移出"），但它同时是**两份已完成工作的唯一记录**：AVX2 共享宏的落地，
以及 AVX-512（zmm）的接线。两处正文（`TODO.md` 的开头与 SIMD inventory 表）都
已经写着"见 §4.41 的 AVX-512 接线记录"，所以记录留在本节，不另起编号。

**AVX2 共享宏（2026-10）**：`src/ops/kernel/f32/avx2.rs` 实现完成，F32 / F16 的
NEON kernel 完成，AVX2 matmul macro 共享代码；BF16 / F16 / F32 三档精度的 matmul
共享 `avx2_matmul_packed!` 宏。实测：Breeze `--quant f32` scalar 234s → AVX2 54s
（**4.3×**），`--quant f16` 47s → 31s（**1.5×**）；F32 与 BF16 md5 bit-exact
（`a7c5e3f5...`），三档精度 md5 都已记录 baseline。

**AVX-512（zmm）接线（2026-11-23，x86-64 AVX-512 主机实测）**：新增
`src/ops/kernel/simd_avx512.rs`（`avx512_matmul_packed!` /
`avx512_matmul_packed_tiled!` 宏，与 AVX2 宏同构的 16-lane 骨架）+
`f32/avx512.rs`、`bf16/avx512.rs`（+tiled）、`f16/avx512.rs`（仅 per-token；
F16 tiled 的可移植 F16×F16 契约不变，见 TODO-019）。

- **Dispatch**：`n_in % 16 == 0 && has_avx512_fma()` 时优先 zmm，否则回落 AVX2
  （`n_in % 8`）；BF16 追加 `avx512bw`（`vpmovzxwd` zmm），F16 走 F16C ymm ×2 +
  `vinsertf64x4` 合并（不依赖 AVX512-FP16，Zen4 也可用）。门禁在
  `src/ops/float.rs`（`has_avx512_fma` / `has_avx512bw`，`RMI_SCALAR=1` 同样能压掉）。
- **测试**：每档 vs scalar 容差对拍（small/large/tail 3×40）、zmm tiled 与
  per-token 位级一致（n_in=192 跨 32 行/32 token tile 边界）。
- **顺带修的两个尾部 bug**（共享 AVX2 宏里发现的）：scalar 尾乘进 lane 累加器会被
  hsum 按 lane 数重复计数；4-wide 尾 `_mm256_loadu_ps` 超 4 元素越界读。两者都在
  `n_in % 8 != 0` 的直连调用才可达，而 dispatch 的 `n_in % 8 == 0` 门使**生产
  路径从未走过**——已加 n_in=42/44 回归测试锁住。
- **实测**（x86-64 AVX-512 主机，单线程，`--release` fat LTO，
  `avx512_vs_avx2_perf_probe`）：GEMV per-token **1.01×**（8MB 权重带宽 bound，
  符合预期）、tiled x64 1.11×、**L2 常驻 tiled x64 1.33×**（25.1 → 33.6 GFLOPS）；
  release-fast 下三者 0.99×/1.05×/1.01×（见 fast-profile-iteration 的 profile
  门槛说明）。
- **结论**：解码 GEMV 无收益，prefill/batched 有 1.1-1.33×；接线为 AVX-512 级
  机器（Granite Rapids / Zen 5）铺路，未测机器无回归（dispatch 按检测位回退）。

### 4.42 Breeze 的 Vulkan 接线：`linear()` 单点收口，以及「门禁必须在调用线程」这道契约的两次学费

2026-12-18 完成（Q8_0 档 auto 分发打通；按既定验收口径「Q8_0 档 auto 分发成功
即全部成功」）。

**接线面为什么是一处函数**：breeze 全部 matmul 都汇聚在
`src/models/breeze/transformer.rs` 的 `linear()`——Q/K/V/O、FFN gate/up/down，
以及 `mod.rs` 的 lm_head、depth_projection、text_encoder projection 全部经它。
所以接线是 EG2（embeddinggemma2/text.rs `Linear::forward_rows`）模式的复刻：

- `weight.try_vulkan_rows(input, &mut out, rows, None)`——共享门禁按形状决定
  （rows≥4、`shape_pays_for_dispatch`、进程级 policy；CPU policy 或无设备返回
  false）。pool 传 `None` 是 dit.rs 先例：breeze 的调用方不在 ComputePool 里。
- 门禁拒绝后**无条件** `disable_gpu_matmul_for_scope()` 再走 `forward_batched`：
  逐行 CPU kernel 若再一 token 一 token 地向设备塞量化工作，代价比整个 batch 还高。
- 策略传递：`from_source` 降级为 CPU 兼容别名，新增
  `from_source_with_compute`（先 `check_build` 再加载）；CLI 侧 `--gpu` 从
  「不支持」改为其本义 `--compute auto` 别名，`configure_cli()` 的 scope 全程持有。

**验证矩阵**（Ada Lovelace 架构机器、Q8_0、threads=16、seed 42、同一 prompt）：CPU / auto /
严格 vulkan / `--gpu` / `--compute cpu` 五路 wav **md5 全部一致**
（`adf73de9...`）——设备 F16 dot 没有改任何一位；auto 单跑 193 次设备分发，
权重常驻 ~1.8GB、峰值显存 3.7GB。计时：代表对 CPU 26.5s → auto 21.7s，但本机
vllm 常驻邻居把单次计时抹上 ±20% 噪声（auto 复跑 23.9s、CPU 复跑 22.7s）——
**计时不可作证，md5 与 trace 才是证据**。`--compute vulkan` 的
`backend=partial mode=tts` 警告如实：codec、norm、采样仍在 CPU，breeze 不进
`has_complete_device_path` 名单是诚实而非缺陷。

**第一笔学费：构建档与 feature 正交**。release-fast 默认**不开** vulkan feature，
第一枪 `--compute auto` 打着「成功」旗号走完了全程——stderr 里一行
`compute requested=Auto backend=Cpu reason=build_without_vulkan`。跑
`RMI_COMPUTE_TRACE=1`、数 `backend=Vulkan` 行数，才算设备真上过。「编译通过 +
退出码 0」对设备路径是假阳性。

**第二笔学费（本次返工的实质）**：首版接线把 GPU 门禁留在 `pool.install`
包住的 generate 里——production 能上设备（rayon worker 读进程级 flag，193 trace
实证），但 `BREEZE_GGUF=... cargo test --features vulkan -- --ignored` 的
parity replay 直接 panic：`GPU policy queried from a rayon worker`（
`src/ops/float.rs:91`，恒定编译进 test+vulkan 档的 refuse guard）。修法不是放松
guard，而是满足它声明的契约：

- `generate` 回调用线程执行，GPU 决策（linear 里的门禁）留在调用线程；
- transformer 自持模型池的 Arc，`forward` 把 `install` **收窄到 attention 的
  `par_chunks_mut` 一处**——纯 CPU 行并行仍用专用池，且 par 闭包里没有门禁
  查询；
- codec 的 rayon 消费本来就不在模型池之下（CLI 线程 ambient），不受影响。

重构后 vulkan 构建下 replay 全绿，CPU/auto/vulkan 三路 CLI md5 仍逐位一致。

⇒ **教训：EG2 先例只覆盖了门禁的「形状面」，没覆盖「线程面」。**「拒绝后无条件
CPU scope」防的是设备被小形状反复穿透；「决策必须发生在调用线程或 ComputePool」
（`core/thread_pool.rs` 的 refuse guard 只在 test 构建恒定编译）防的是决策发生
在看不见请求的线程上。后者在 production 永远静默成功（进程级 flag），只有
replay-with-vulkan 这类负路径才暴露。给新模型接设备前先问一句：**它的 forward
是不是被 `pool.install` 包住的？** 是的话先拆 install，再谈门禁。

### 4.43 TODO-013 P1：REPL multi-turn history——转发入口收薄，`conversation_tokens` 才是现成设施

2026-12-18 完成（P1 档：lfm2/lfm2moe 家族 history + `/clear` `/system` `/exit`
+ `--thinking` 全路径透传；streaming / KV 增量 / qwen35 history 留后续档）。

**侦察阶段最重要发现：multi-turn 设施早就存在，缺的只是 CLI 接线**。
`prompt/jinja.rs` 的 `conversation_tokens`（含 `--jinja` 模板渲染 + fallback）
与 `ChatMessage::text` 早已就位，`build_lfm2_chat_prompt_with_thinking` 本就接受
`&[Lfm2Message]`——HTTP 路径（PR #118）用的就是它们。所以模型侧的改法不是
「给 `run_inference` 加 history 参数」去动公共签名，而是**新增 turns 入口、原入口
降级为单条 user 的转发**：

- `lfm2::run_inference_turns(source, &[Lfm2Message], ...) -> Result<String, String>`：
  `conversation_tokens` 优先、`build_lfm2_chat_prompt_with_thinking` fallback
  （保持与 one-shot 相同的 precedence——`--jinja` 对 LFM2.5 不是装饰性的），
  生成的 ids 由 `run_inference_stream` 回传后 `decode(ids, false)` 返回。
- `lfm2moe::run_inference_with_batch_turns` 同构。
- 原 `run_inference` / `run_inference_with_batch` 转发单条 user + `.map(drop)`，
  **CLI/benchmark/oracle 调用点零改动**——`run_inference_stream` 返回值从 `()`
  变 `Vec<u32>` 是唯一的外溢，调用方（vision tail）补 `.map(drop)` 即可。

**REPL 侧的取舍**：`repl_action(line)` 解析器拆成无 source 依赖的纯函数才可单测
（`/exit` 全局；`/clear`/`/system` 仅 history arch 生效，其他 arch 打印提示而非
报错；**未识别 `/xxx` 当普通 Prompt 发给模型**——llama.cpp 行为）。history 判定
`matches!(arch, "lfm2" | "lfm2moe")`；每轮重渲染整个 transcript（KvFormat::F16 /
DEFAULT_MAX_CONTEXT / profile=false 沿用原 REPL 行为）——KV 增量是速度优化，
不是正确性需求，留给后续档。qwen35 REPL 只加 `/exit`：multimodal 路径的 prompt
入口是单 turn，history 硬接会牵动 vision prefill，超 P1 范围。

**真机验证**（LFM2.5-2.6B-Q4_0，ModelScope 新下）：第二轮 "What is my name?"
答 "Alice"；`/clear` 后答 "I don't have access to your personal information"
（遗忘生效）；`/system` 海盗人设后 "Arrr, me hearty!"。命令解析纯函数单测覆盖
六分支（含 `/system` 空文本清除、`/etc/passwd` 这类非命令 slash）。

⇒ **教训：先找现成设施再动签名。**「改公共入口签名以传 history」会触发全调用点
回归；「加 turns 入口 + 原入口转发」让没要 history 的调用方一行不动。判据是现成
的设施（`conversation_tokens`）已在哪个层面被谁消费——HTTP 在 prompt 层消费它，
CLI 缺的只是同一层的接线，那就只在那一层加。

### 4.44 TODO-004 结案（e2e 部分）：q4_mixed 救回一半偏差，但被 Q8_0 全轴压制

2026-12-18 完成（q4_mixed 端到端验证；转换实现本身是 #69）。

**测量设计**：同机同日同二进制四路对照（prompt "你好。"、seed 42、默认采样、
`--compute cpu` 排除 GPU 噪声），历史行全部降级为脚注——历史 128 vs 59 是 v1
基线时代（BF16 本身 59 frames），与 v3 不可比。可信度锚点：本次 Q8_0 的 wav
md5 `b051f3c1...` 与 README 记录的 v3 baseline **逐位一致**，证明测量设置可
复现历史基线。

| 档 | frames | 时长 | 结尾 300ms RMS | 尺寸 | 结论 |
|---|---|---|---|---|---|
| BF16 | 29 | 2.32s | 0.2（干净收尾） | 6.6G | ground truth |
| Q8_0 | 29 | 2.32s | 0.4 | 3.6G | 推荐档 |
| Q4_0 | 45 | 3.60s | **1207（截断不收尾）** | 2.1G | 退化仍在 |
| Q4_MIXED | 36 | 2.88s | 0.0（干净收尾） | 3.6G | 部分救回 |

**答案**：floor 层（embedding / lm_head / 低层 encoder 保 BF16）救回的是
**结构**（干净收尾、时长偏差从 +55% 减到 +24%），但救不回**尺寸**——
两张 embedding 表（`embed_text_tokens` 1 GiB + `text_encoder.embed_tokens`
0.56 GiB）就占 BF16 payload 2.38 GiB 的三分之二（全量 Q4_0 只有 2.1G）。
于是 q4_mixed 落在「Q8_0 的尺寸、Q4_0 级别的偏差」这个最差组合上：
**尺寸、速度、保真三个轴都被 Q8_0 压制**，不是部署档。

⇒ **教训：混合精度的 floor 策略要带着尺寸账本设计。**「哪些层必须保精度」
回答的是保真问题；「floor 层以什么 dtype 保」回答的是尺寸问题——floor=源
精度（BF16）时最大的张量决定文件大小。4-bit 档要有存在意义，floor 得是
Q8_0 而非 BF16（长期项，TODO-004 维持开放）。另一个教训：**frames 这个
指标要看尾部行为，不看总数**——Q4_0 的 45 frames 里有结尾不收尾的病征
（tail RMS 1207），总数相同也未必健康，总数不同也未必全坏。

### 4.45 原 TODO-133 结案：x86 上的「标量 oracle」要**在源码层**关 SSE2，而「SSE2 是差异来源」这个猜测是错的

2026-12-18 结案（Nanbeige4.3-3B 的 CPU 验证顺带做的）。**编号说明**：这条结案时占的编号
是 TODO-133；2026-12-21 起 TODO-133 是「Qwen-Drive 的设备路径」那条（见 `TODO.md`），
所以这里写「原」。

**问题**：`tools/oracle/shared/build_llama_oracle.sh` 用 `-U__SSE2__` 声称「把 SSE2 这层
关掉」，但 **x86-64 上 SSE2 关不掉** —— `ggml/src/ggml-cpu/vec.h` / `vec.cpp` include 的
`<emmintrin.h>` 等 intrinsics 头文件**自己 `#define __SSE2__`**，预处理阶段又定义回来 ⇒
`#elif defined(__SSE2__)` 的分支照旧编译 ⇒ 所谓标量 oracle 其实是 **SSE2 oracle**
（`ggml_v_silu` 走未融合的 `MADD128` 多项式 `exp`；`ggml_vec_cvar_f32` /
`ggml_vec_soft_max_f32` 的归约还在向量序里）。它与仓库 `RMI_SCALAR=1` 的标量路径
**不可逐位**：第一个 SwiLU 张量就有 26.5% 的元素差 1–4 ULP（实测最大相对差 3.07e-7）。

**做法**：

- `tools/oracle/nanbeige/build_oracle.sh` 早就在**源码层**切了
  （`defined(__SSE2__)` → `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))` +
  `-DGGML_RMI_NO_SSE2`）⇒ 切掉之后整个向量路径落到标量实现（libm `expf`、f64 归约），
  **正是仓库 `RMI_SCALAR=1` 做的事** ⇒ Nanbeige4.3-3B 的 1733 条记录逐位一致。
- 共享脚本现在也支持**可选**的真标量：`RMI_ORACLE_SCALAR=1`。**默认不变**（默认是
  SSE2）—— 共享脚本服务的模型当初就是拿「SSE2 oracle」测出数字的，换默认等于换掉
  它们已验证的基准。两种模式都验过：`ggml_vec_swiglu_f32` 里的 SSE2 指令数，
  默认 6、`RMI_ORACLE_SCALAR=1` 时 0。
- `tools/oracle/nemotron3_nano/build_oracle.sh` 的同类措辞核过了：它本来就没说
  「`-U__SSE2__` 关掉了 SSE2」，只补了一句「要关得在源码层关」。

**关键结论（与最初的猜测相反）**：**SSE2 不是差异的来源**。Qwen3-0.6B 的 Q4_0 档在
SSE2 参考与真标量参考下，**首个分叉的位置与数值完全相同** —— `attn_proj` layer 0
row 0 element 1，引擎 `0x3fcf130e` vs 参考 `0x3fcf130d`（1 ULP）；「a」这个 prompt 下
11397/13312 个元素不同、逐行相对 L2 最大 1.9e-7，另两个 prompt 上最大的逐行相对 L2
3.3e-4 / 8.1e-4（那是**激活量化档位翻转**的放大，不是算术错误）。两种参考只有「多少个
元素不同」略有差别（SSE2 参考的 SiLU 是多项式，会多移几个元素），**首个分叉点不动**
⇒ 差异在**引擎自己的量化 matmul 归约顺序**里，与 oracle 怎么构建无关 —— 这正是仓库
既有口径（`tests/inference_parity.rs`：量化 matmul 的累加顺序差是末位差，不该用逐位卡）。

⇒ **教训**：**「参考侧构建方式不同」与「引擎侧算术不同」是两个假设，先测量再下结论。**
当时的推理链是「SSE2 oracle 与标量 oracle 的 F16 结果逐位相同 ⇒ 与 SSE2 无关」，
结论对；但推广到「Qwen3 的 1 ULP 也是 SSE2 造成的」就错了 —— 同一个 SSE2 假设被
用在了第二个问题上。正确的做法是**先造出那个被怀疑的变量**（真标量参考），
拿它跑一遍同样的对拍，看差异动不动。

**口径**（写进 `docs/develop/GGML_PARITY_BOUNDARY.md`「x86 上把 SSE2 层关掉」与
「共享 oracle 的『真标量』是可选的」两节）：

- x86 上想拿**真标量**参考，必须在**源码层**关（`-U__SSE2__` 会被 intrinsics 头撤销）；
- 共享脚本的默认基准**不动**（它是其它模型已验证的数字），真标量是**排错时可选**的；
- 「x86 对拍预期为红」这类结论不要再基于「参考是 SSE2 参考」写。

### 4.46 TODO-135 结案：F16 KV 的注意力**在任何架构上都不可能与上游逐位** —— 因为上游把 query 与概率也舍入到了 F16

2026-12-18 结案（Nanbeige4.3-3B Q8_0 / F16 KV 对拍，x86-64，llama.cpp `b96806d`）。

**起点是一个错判**：最早的观察是「x86 上首个分叉在 layer 0 的 `attn_values`，6144 个
元素里 1333 个不同，最大绝对差 2.38e-7（= 1 ULP）」⇒ 判成「末位差，是 F16 点积的
归约顺序与上游不同，aarch64 上则一致」。**两处都错了**：

1. 只看了**首个**分叉。首个分叉确实只有 1 ULP，但那是 step 0 —— 当时只有一个缓存
   token，softmax 概率恒为 1，**还没进概率**。step ≥ 1 之后分叉长到
   `attn_values` 相对 L2 最大 **1.2e-2**、最终 logits 相对 L2 最大 **1.8e-3**。
2. 「aarch64 上逐位」是**过时**的结论，见下面的历史。

**真正的机制**（`ggml/src/ggml-cpu/ggml-cpu.c`）：

```c
[GGML_TYPE_F16] = { .from_float = ggml_cpu_fp32_to_fp16,
                     .vec_dot = ggml_vec_dot_f16,
                     .vec_dot_type = GGML_TYPE_F16, ... },
```

F16 KV cache 让上游把注意力算成 `kq = mul_mat(k_f16, q_f32)` 与
`kqv = mul_mat(v_f16, probs_f32)`；而 `ggml_compute_forward_mul_mat` 里
`if (src1->type != vec_dot_type) { from_float(...) }` ⇒ **query 与 softmax 概率都被
舍入到 F16**，两个点积都是 **F16 × F16**（累加器 `ggml_float` = f64）。这一段在 ggml 的
**通用**代码里 ⇒ **与架构无关**。

**本仓库的做法**（`attention_head_f16` + `dot_f16_f32` / `vec_mad_f16_f32`）：key 是 F16
（存储格式），**query 与概率保持 F32**，点积在 F32 里累加 ⇒ **本仓库这一侧更精确**。

**三层证据**（Nanbeige4.3-3B Q8_0）：

1. *ggml 层*：同一个 F32 激活、同一个 F16 权重，`mul_mat(F16, F32)` 与
   `mul_mat(F32, F32)` 的相对差 1.4e-6…1.7e-5（n = 64 / 128 / 3072）—— **只**因为激活
   被舍入成了 F16。
2. *模型层*：用 trace 里的 `q_rope` / `k_rope` / `v_proj` 重建 layer 0 的注意力输出，
   三种候选算术里只有一对能对上：
   - 「key F16 + query F16 + 概率 F16」对上**上游**的 F16 KV trace，相对 L2 **2.1e-8**；
   - 「key F16 + query F32 + 概率 F32」对上**本仓库**的 F16 KV trace，相对 L2 **6.1e-7**；
   - 其它组合都在 1e-4…1e-3，对不上任何一侧。
3. *差在哪一步*：step 0 两侧只差 1 ULP（还没进概率），step ≥ 1 才分叉 —— 与「上游把
   query 舍入成 F16 ⇒ 分数变了 ⇒ 概率变了」完全吻合。

**差距落在格式噪声地板以内**：把 KV 从 F32 换成 F16，上游侧 logits 位移 1.6e-3、本仓库
侧 1.7e-3 ⇒ 两侧的 F16 KV 互差（1.5e-3）**比格式自身的代价还小**。greedy token 两侧
相同（`[165999,165999]`）。

**历史（为什么文档里有过「aarch64 逐位」的说法）**：Nanbeige4.2 的 PR（`a2221fe4`）里
`attention_head_f16` **就是上游的算术**（`f32_slice_to_f16(q)` → `dot_f16` →
`f32_slice_to_f16(probabilities)` → `dot_f16`）⇒ aarch64/NEON 上 F16 KV 逐位一致
（4618 条记录）测的就是那一版。紧接着的 `29ac375e` 把它**改回仓库基线**
（`dot_f16_f32` + online softmax，**不**舍入 query 与概率），理由写在提交信息里：
「Restore the baseline exact math so no other model silently shifts」—— 因为那是
**所有 llama 族模型共用**的路径。⇒ 逐位性是在那次回退里丢掉的，**与架构无关**；文档里
「NEON/F16 逐位」的说法从此**失效**，但没人重测过，所以一直留着。

⇒ **口径**：

- F16 KV 的注意力**不声明与上游逐位一致**（任何架构都不声明）；
- 验收按**误差**（`tests/nanbeige.rs` 的 `F16_KV_ATTENTION_RELATIVE_L2` = 5e-2、
  `F16_KV_LOGITS_RELATIVE_L2` = 1e-2）加**行为等价**（greedy token 相同）；
- F32 KV 的注意力**仍然逐位**（本仓库这一侧与上游在 F32 上完全一致）；
- 要改回上游语义**不是**「修 bug」，是**把更精确的一侧换成更不精确的一侧** ⇒ 按共享
  算子的规矩逐个调用方取证。

⇒ **教训**：**「首个分叉的量级」不能代表整条路径的量级** —— 1 ULP 的首差常常出现在
「那个量还没参与计算」的步骤上（这里是 softmax 概率恒为 1 的 step 0）。要量差距就
**量到路径末尾**（最终 logits），并**按步骤分层看**（step 0 / step ≥ 1 分开看，差异
出现的位置就是机制的位置）。

### 4.47 TODO-134 的设备侧实现：循环架构在 Vulkan 上的三件新机制，以及「设备比 host 远多少」要有参照物

**做了什么**：nanbeige 的「22 组物理权重跑 44 个逻辑层」在设备侧实现了。仓库原来的
Vulkan dense 路径（`src/vulkan/dense.rs`）假设「一层一组权重」，
`DenseShape` 加了两个字段把它撑开：

- `n_physical_layer`：**物理**权重组数（nanbeige = 22）。描述符池按它算容量，权重
  **只上传一次**，两个 loop 复用同一份 `LayerBindings`。
- `loop_final_norm`：轮间要不要插 RMSNorm。设备在每个 loop 末尾（最后一个 loop 除外）
  对残差流做一次**原地** RMSNorm（用 `output_norm` 权重）。原地安全：
  `rms_norm.comp` 的第二阶段每个 lane 读一个元素、写同一个元素，跨 lane 无依赖。

KV 槽按**逻辑层**切（44 个），注意力读写用的 `layer_index` 是逻辑层号 ⇒ 第二轮不会
覆盖第一轮。CPU 侧的 dense 路径**不动**（它只认「一层一组权重」），所以 CPU 参考仍是
与上游逐位对上的那条通用路径；设备侧另开 `eligible_device()`。

**CPU 参考为什么还能逐位**：`eligible()` 拆成了两个 —— `eligible()`（CPU dense 路径，
仍然只收 `llama`）与 `eligible_device()`（多收 nanbeige 的循环形态）。nanbeige 在 CPU 上
继续走通用路径（44 个逻辑层），那条路径没被碰过：`tests/nanbeige.rs` 的
`nanbeige_matches_oracle_bit_for_bit`（F32 KV，1733 条记录，零差异）仍然通过。

**踩到的坑（合成 fixture）**：拿合成 fixture 跑循环架构时先出了 NaN。查下来**不是**循环
逻辑的问题，而是 fixture 的量纲：scale 0.003 时 K 的量级到 18，F16 KV 直接溢出/失真；
同样的 scale 下 llama fixture 也一样 NaN（它那个用 F32 KV 的老测试就没事）。⇒
**合成 fixture 的 scale 是个陷阱**：F16 KV 的量级上限比 F32 严得多，而 fixture 默认
scale（0.0005）是按 F32 选的。循环架构的 fixture 用默认 scale。

**「设备离 host 多远」要配参照物**：nanbeige 的设备 vs host 最差相对 L2 是 **8.2e-2**，
单看这个数不知道算不算错。**参照物是 host 自己**：同一 fixture 上，host 自己的 F32 KV
与 F16 KV 差 **5.2e-2** —— 设备离 host 的距离与 host 自己两种 KV 格式之间的距离同量级
（机制：`kv_write.comp` 会把 K/V 舍入到 F16 再存，所以设备 arena 里存的**值**与 host 的
F16 cache 一样；差的是注意力算术：host 用 F16 的 query/概率/点积，设备在 F32 里以不同的
归约顺序求和 ⇒ 设备站在**更精确**的一侧，44 个逻辑层把这点差别放大）。⇒ 门限定在 **12%**：既有实测的余量，又不让真回归溜过去。功能门限照旧是
**top-1 token 相同**（32 步 greedy 全同）。

**教训**：

1. **设备路径的验收要看「参照物」，不是看绝对数** —— 量化 + 不同累加顺序本来就有误差，
   「host 自己的两种格式差多少」才是判断设备是否算错的标尺。
2. **合成 fixture 要按「最严格的格式」选量纲**（F16 KV），否则你测的是 fixture 的溢出，
   不是被测代码。
3. **接线要配「有牙」的测试**：合成 fixture 的设备测试（`nanbeige_loop_device_matches_cpu`）
   经得起三种改坏 —— 去掉轮间 RMSNorm、让 KV 槽跟着物理层走、让所有逻辑层都读第一组
   权重，三种都被抓到。真模型测试（要 3B 的 GGUF）验的是数值，合成 fixture 验的是接线。

### 4.48 TODO-004 Q8_0-floor 变体（q8_mixed）：同层选择换 floor dtype，就不再被压制

2026-12-18 完成（§4.44 诊断的后续动作：q4_mixed 的病灶是「floor 层 BF16 化占回
全部尺寸优势」，处方是 floor 层改 Q8_0）。

**实施**：`convert_breeze.py` 加 `--quant q8_mixed`——与 q4_mixed 共享同一套
floor 层选择（`_mixed_floor_quant` 单一事实源），只有 floor 层的 payload 从
BF16 原始字节换成 Q8_0 块编码。顺带修了 `_source_ggml_type` 的一个潜在
不一致：mixed 模式现在统一返回保守 source dtype，由 `_build` 在知道 shape
（可量化性）处做 per-tensor 覆盖——非可量化张量恒为 source dtype ggml_type +
原始字节，q4_mixed 时代「非可量化 above-floor 张量 ggml_type=Q4_0 但 payload
是原始字节」的边缘错配不再可能。Rust 端零改动（floor 张量本来就在全量 q8_0
档里被量化，loader/kernel 已支持 embedding 为 Q8_0）。

**五路实测**（同机同日同二进制，prompt "你好。" seed 42，`--compute cpu`）：

| 档 | frames | 尾部 | 尺寸 | 定位 |
|---|---|---|---|---|
| BF16 | 29 | 干净收尾 | 6.6G | ground truth |
| Q8_0 | 29 | 干净收尾 | 3.6G | 推荐档 |
| Q4_0 | 45 | 截断不收尾 | 2.1G | 不可用 |
| Q4_MIXED | 36 | 干净收尾 | 3.6G | 被 Q8_0 压制 |
| Q8_MIXED | **35** | 干净收尾 | **2.6G** | 真实折中档 |

Q8_MIXED 文件构成：615×BF16（0.24 GiB，norm/codebook 等 must-keep）+
413×Q4_0（1.15 GiB，hidden 矩阵）+ 55×Q8_0（1.14 GiB，floor 层）+ 32×F32。

**结果**：偏差 +20%（五档里劣于 Q8_0 但好于 Q4_MIXED），尺寸 2.6G =
Q8_0 的 72%——**不再被任何档全轴压制**，落在 Q8_0 与 Q4_0 之间的真实
折中位。§4.44 的判断被验证：floor dtype 是那道尺寸闸门。

⇒ **教训：混合精度是一个二维设计空间，别只扫一维。** 层选择（哪些层是 floor）
与 floor dtype（BF16/Q8_0）是正交旋钮；q4_mixed 只扫了前者（floor=源精度
「免费保真」），把后者留死，结果尺寸轴全输。诊断出「病灶在哪个轴」之后，
下一个实验就该拧那个轴的旋钮——本条即 §4.44 教训的直接落地。


### 4.49 TODO-004 Q4_K-hidden 变体（qk_mixed）：帧数最近、音频最差——帧数不是充分指标

2026-12-18 完成（§4.48 之后的保真轴实验：q8_mixed 的 +20% 偏差来源是 Q4_0
hidden 矩阵，处方是把它们换成 Q4_K——同密度（144/256 vs 18/32 字节/元素，
都是 0.5625）、更精细的 per-block scale，「尺寸不变、保真应该单调不坏」）。

**实施**：`convert_breeze.py` 加 `--quant qk_mixed`——q8_mixed 的 above-floor
hidden 矩阵从 Q4_0 换 Q4_K（`kquants.quantize_q4_k`），行宽非 256 倍数
（super-block 对齐不满足）的张量回退 Q8_0。Rust 端零改动：Q4K kernel、
`QuantizedTensor::from_bytes` 的 Q4K 分发、Breeze transformer 的泛型 loader
全是现成设施——这正是当初把这些 loader 做成泛型的回报。转换耗时 ~24 分钟
（Q4_K 的 scale 搜索远慢于 Q4_0 的 make_q4x4）。

实施中两次被 GGUF 写入边界拦下 type/payload 错配（§4.48 教训的即时复验）：
① narrow 回退在 `_build`（ggml_type=Q4_0）与 `_quantized_payload`（Q8_0
payload）两处选择不一致，`add_tensor` 的 `_tensor_nbytes` 校验拦下
（136 != 72）；② `_source_ggml_type` 的 mixed 集合漏了 qk_mixed，非可量化
张量拿到 Q8_0 type + 原始字节，量化器的整除校验拦下。修复均为「单一选择、
两处镜像」——每个张量的最终 dtype 只在一处决定，另一处照抄。

**六路实测**（同机同日同二进制，prompt "你好。" seed 42，`--compute cpu`）：

| 档 | dur | frames | rms | tail300ms | 尺寸 |
|---|---|---|---|---|---|
| BF16 | 2.32s | 29 | 858 | 0 | 6.6G |
| Q8_0 | 2.32s | 29 | 1141 | 0 | 3.6G |
| Q4_0 | 3.60s | 45 | 1034 | 1208 | 2.1G |
| Q4_MIXED | 2.88s | 36 | 895 | 0 | 3.6G |
| Q8_MIXED | 2.80s | 35 | 764 | 0 | 2.6G |
| QK_MIXED | 2.08s | 26 | **3115** | **768** | 2.9G |

QK_MIXED 构成：615×BF16（0.24 GiB，must-keep）+ 298×Q4_K（0.94 GiB）+
170×Q8_0（1.54 GiB：55 floor 层 + ~115 narrow 回退层）+ 32×F32。narrow 层
回退到 Q8_0 而非 Q4_0，文件反而比 q8_mixed 大 ~0.3G——尺寸轴也小输。

**结果**：帧数最接近基线（26/29，-10%），但整体 RMS 是其他档的 3–4 倍、
尾部不归零、peak 逼近 int16 削顶——**六档里保真最差**。Q4_K 的精细 scale
没有兑现「同密度换保真」的预期：4-bit code 宽度下的残差噪声主导，
Breeze 的 RVQ 音频 token 路径对 hidden 矩阵噪声的敏感方式与帧数无关。

⇒ **教训一：TTS 的 e2e 指标必须带波形统计，帧数单独引用会被反读。**
26/29 帧可以读作「最接近」，也可以读作「说得太快/丢内容」；rms/tail/peak
才揭示削顶与脏收尾。帧数是必要指标、不是充分指标——表里三列一起看。

⇒ **教训二：「同密度换 dtype」不是白拿的实验。** 尺寸不变的 dtype 换血
看似零成本，实测给了反例：预期收益（保真单调不坏）必须在单变量实验里
验证后才能写进档位推荐。结论不变：Q8_0 仍是推荐档，q8_mixed 仍是折中档；
Q6_K 全替换 / 听感盲评留长期项。


### 4.50 TODO-004 Q6_K 全替换（q6_k）：6-bit 比 4-bit 还脏——排查结论是运行时无 bug，模型是混沌阈值

2026-12-21 完成（§4.49 之后的保真轴实验：qk_mixed 的 Q4_K hidden 换成 Q6_K，
6-bit 权重，210/256 = 0.82 字节/元素，比 Q4_0 的 0.5625 大、比 Q8_0 的 1.0625 小）。
**预期**：权重更精细 → 保真单调变好。

**实施**：`convert_breeze.py` 加 `--quant q6_k`——learned 2D 权重**全量替换**：行宽是
256 倍数的张量走 Q6_K（`kquants.quantize_q6_k`），其余（1152 宽的 text_encoder 矩阵、
2052/32816/262158 宽的非对齐张量）回退 Q8_0；norm/codebook 等 must-keep 张量仍保
源 dtype。Rust 端零改动（Q6K kernel / `from_bytes` 分发 / 泛型 loader 全是现成设施）。
转换耗时 ~15 分钟（Q6_K 的 scale 搜索比 Q4_K 略快）。

**e2e**（同机同日同二进制，prompt "你好。" seed 42，`--compute cpu`）：50 frames /
rms 1780 / 尾部 737 不归零 / 4.00s / 3.1G。文件构成：336×Q6_K（1.98 GiB）+
132×Q8_0（0.76 GiB）+ 615×BF16（0.24 GiB）+ 32×F32 = 2.97 GiB。

**结果违反单调性**：6-bit 的 Q6_K（rms 1780 / 50 frames）比 4-bit 的 Q4_0
（rms 1034 / 45 frames）更脏。位宽更高反而更差 = 必然有 bug 的信号，于是展开排查。

**排查结论：运行时没有 bug，转换器也没有。** 逐项排除：

| 怀疑 | 验证方式 | 结论 |
|---|---|---|
| 转换器 payload/type 错配 | 两档全部 1115 张量结构审计：dims 与 BF16 逐张量一致、payload 长度精确、解码有限且幅度与 BF16 相符 | 排除 |
| Rust 解码器布局错 | `kquant_roundtrip` 交叉验证：Python 编码器 ↔ Rust `dequantize_row`，q4_k 7.3% / q6_k 1.8%（与 README 表一致） | 排除 |
| `vec_dot` 公式错 | 新增 Rust 真值测试 `q6k/q4k_vec_dot_matches_dequantize_truth`（dot vs `dequantize_row` 真值，scalar + dispatched） | 排除 |
| 生产输入量化约定不匹配 | 测试补上生产 `quantize_row_q8_k`（ggml 有符号 scale：scale=-127/amax、d=1/scale，码与 bsums 同时翻号）——原先只测了测试 helper 的正约定 | 排除 |
| 某档宽度专属 | 11 个真实张量（Q4_K/Q6_K × in-width 6144/2048/1024）走生产 `QuantizedTensor::matmul` vs numpy：误差 0.62%–0.85% | 排除 |
| 真实激活分布下的偏差 | e2e 里 dump 前 400 次 `linear()` 的输入输出，离线对 numpy 真值：21 个 backbone linear 误差 0.17%–2.0%（激活 absmax 344 / std 0.02–2.2 的重尾也覆盖到） | 排除 |
| embedding lookup 路径 | `embedding_lookup_q6_k` / `embedding_lookup_q4_0` 与 numpy **逐位精确** | 排除 |
| GPU 路径误入 | `--compute cpu` 下 `RMI_GPU_TRACE_MATMUL` 计数为 0（`gpu_matmul_active` 还要看 context 与 thread-local 禁用位，两道门都关着） | 排除 |

**总账：k-quant 的每次 matmul 反而更准。** 用同一份真实激活做受控对比
（BF16 为真值，权重用各档真实 GGUF payload）：

| 路径 | 权重误差 | 激活误差 | **总误差** |
|---|---|---|---|
| Q6_K + Q8_K | 1.8% | 0.29%–2.36% | **1.7%** |
| Q4_0 + Q8_0 | **8.9%** | 0.04%–1.02% | **6.1%** |

两个可复用的结论：① **Q4_0 的权重误差是 8.9%**（不是常以为的 2%）——同精度换 dtype
的对比必须先量出各档真实误差；② **k-quant 的隐性代价在激活路径**：k-quant kernel 需要
Q8_K 激活（每 256 元素一个 scale），Q4_0/Q8_0 用 Q8_0（每 32 元素一个 scale）；重尾激活
把 scale 拉大，激活量化误差因此差 2–3 倍。k-quant 是拿激活精度换权重精度。

**那为什么更准的档更脏？** 因为 Breeze 的 AR token 选择是**混沌阈值系统**。dump 各档
lm_head（2048×2052）的逐步 logits：首步 token 各档一致（id 404），但 Q8_MIXED 第 1 步、
Q6_K 第 2 步、Q4_0 第 3 步就与 BF16 分叉——分叉之后 utterance 等于另一次抽样，
「帧数 / rms / 尾部」不再是保真的单调读数（§4.49 教训一的加强版：**跨档比较需要
token 一致率，而不是波形统计**）。失效形态随误差档位不同：

- Q6_K / Q4_0：语音正常，但**句末不停**——尾部多出一段更响的爆音（100ms 包络峰值
  188 vs 首段 119），tail300ms 不归零；
- QK_MIXED（body 误差 7.3%）：**全程无静音的连续噪声**（首段谱质心 3815Hz vs BF16
  2164Hz，rms 95），是最差形态。

⇒ **教训一：违反单调性时，先证明「更贵的那档确实更准」，再去找 bug。**
本案里 Q6_K 每次 matmul 比 Q4_0 准 3.5 倍，运行时又逐项验证无误——那「更脏」就只能
来自模型侧的混沌放大，不是数值 bug。位宽单调性只在线性、无采样的路径上成立。

⇒ **教训二：单 seed 的 e2e 指标不足以判定量化档。** 帧数/RMS 在 AR + flow-matching
的 TTS 上是混沌抽样；要判定保真，需要多 seed + token 一致率 + 感知指标（盲评）。
这两项长期项仍开放。

⇒ **教训三：k-quant 在 Breeze TTS 上没有部署价值。** Q6_K 3.1G、QK_MIXED 2.9G，
都比已验证干净的 Q8_MIXED（2.6G）又大又脏；Q6_K 相对 Q8_0 只省 14% 尺寸却换来
尾部爆音。Q6_K 转换器能力保留（通用、正确、有单测），但不列为 Breeze 推荐档；
Breeze 的可用档仍是 Q8_0 / Q8_MIXED / Q4_MIXED。

### 4.51 TODO-004 听感轴：首轮非正式试听——内容级保真通过，跨档顺序仍不可读

2026-12-21 完成（§4.50 结案后补上唯一缺失的一维：人耳）。7 档 e2e 产物
（`out/breeze/{BF16,Q8_0,Q8_MIXED,Q4_MIXED,Q4_0,Q6_K,QK_MIXED}.wav`，同机同日同
二进制，prompt "你好。" seed 42）交给人耳试听。

**试听反馈（原文口径）**：「基本都能听到你好几个字，音调、节奏各有不同，有的几乎没有
可用性，但是仍旧能听出是『你好』」⇒ 判**验收通过**。

**这条反馈与 §4.50 的波形结论完全自洽，而且补上了它缺的那一维**：

- 「仍旧能听出是『你好』」⇒ **AR token 序列分叉没有破坏语义内容**。分叉后模型重写的
  是同一句话的另一种实现（音高、节奏、时长不同），不是噪声——这正是「分叉后
  utterance 变成另一次抽样」这句话的人耳版本，也说明 §4.50 的「保真轴不是单调量」
  不是「量化把模型搞坏了」，而是「量化换了实现」。
- 「有的几乎没有可用性」⇒ 分布的**尾部**确实差到不可用（与波形对上：QK_MIXED 的
  全程连续噪声 rms 95 / 谱质心 3815Hz；Q6_K 与 Q4_0 的句末爆音）。
- 「音调、节奏各有不同」⇒ 差异主要落在**韵律实现**上，不是内容上。

⇒ **教训一：波形统计与听感必须成对交付。** §4.50 只用 rms / tail / 谱质心判断，
结论停在「劣化」；加上试听才看出「劣化的是实现、不是内容」。若当时只交波形，
很容易把 k-quant 判成「模型被量化搞坏了」而错杀一档。

⇒ **教训二：「验收通过」要写清它覆盖哪一维。** 本次通过覆盖的是**内容级保真**
（说得还是「你好」），**不覆盖**：① 跨档的优劣顺序（试听明确说音调节奏各异，不能
据此排出保真序）；② Q6_K / Q4_0 的**句末爆音**——那是真实缺陷（模型没停），即便
内容对，工程上仍是瑕疵；③ 韵律一致性（同 prompt 跨档应给出可比实现，实际不是）。

⇒ **后续（仍开放）**：正式盲评协议（多 prompt × 多 seed × A/B 随机化打分）+ 词错率
/ 韵律相似度等可自动化的指标。当前这一轮是**单 prompt、单 seed、非盲、非正式**，
只能作为方向性证据，不能写成「k-quant 听感达标」的结论——README 的档位推荐维持
不变：**Q8_0 / Q8_MIXED / Q4_MIXED** 为 Breeze 可用档，Q6_K / QK_MIXED 能力保留但
不作部署档。

⇒ **TODO-004 结案并移出 `TODO.md`**（本文档头部明写「本文档只保留未完成的条目」）：
q4_mixed（§4.44）、q8_mixed（§4.48）、qk_mixed（§4.49）、q6_k（§4.50）、首轮试听
（§4.51）全部落地，Breeze 的档位推荐定在 **Q8_0 / Q8_MIXED / Q4_MIXED**。原条目剩下的
方法论缺口（多 prompt × 多 seed × 盲评 + 可自动化指标）**不跟着消失**，转成新条目
**TODO-136「量化档验收协议」**——它是跨模型的，下一个量化格式会原样再踩这个坑。

### 4.52 TODO-136 的第一次实弹：用 ASR 回读把「量化档保真」变成可复现读数

2026-12-21（§4.51 之后紧接着做的一步）。§4.51 的人耳结论只能作方向性证据——
单 prompt、单 seed、非盲；而 §4.50 已经证明帧数与 RMS 在 AR + flow-matching 上是
**混沌读数**。既然仓库里就有 ASR（Cohere Transcribe 2 的 GGUF 本地齐备），那就把它
变成**机器可复现**的一维。

**做法**（工具已入库：`tools/oracle/breeze/asr_tier_check.py`）：每档 wav → 24k→16k
重采样 → ASR（`cohere-transcribe-2.0-bf16.gguf`，`--language zh --srt`）→ 词级时间戳
→ 两个读数：**CER**（相对参考文本的内容保真）与 **gap**（相邻识别词之间的最长静音，
即「句末不停」这类断裂缺陷的量化）。

**七档实测**（同机同日，prompt "你好。" seed 42，ASR 固定 BF16）：

| 档 | 识别词数 | CER | 词间最长静音 | 语音跨度 | 转写 |
|---|---|---|---|---|---|
| BF16 | 2 | 0.000 | 0.00s | 0.46s | 你好 |
| Q8_0 | 2 | 0.000 | 0.00s | 0.40s | 你好 |
| Q8_MIXED | 2 | 0.000 | 0.00s | 0.39s | 你好 |
| Q4_MIXED | 2 | 0.000 | 0.00s | 0.63s | 你好 |
| Q4_0 | 2 | 0.000 | 0.00s | 0.47s | 你好 |
| **Q6_K** | 2 | 0.000 | **2.88s** | **3.75s** | 你好 |
| **QK_MIXED** | 2 | 0.000 | 0.00s | **1.68s** | 你好 |

**这张表把 §4.50/§4.51 的结论全部落成机器读数**：

- **CER 全为 0** ⇒ 内容级保真**机器可复现地确认**（与 §4.51 人耳结论一致）：
  七档都说的是「你好」。这比人耳更强的地方在于——它对每一档给出**同一个数字**，
  可复跑、可回归、可当 CI 门。
- **Q6_K 的 gap = 2.88s** ⇒ 它的**断裂缺陷被自动抓到**：第一个字在 0.01–0.40s，
  第二个字在 3.28–3.76s（词级时间戳直接指出来）。人耳听出的是「尾部多一段爆音」，
  ASR 把它读成「两段之间隔了 2.9 秒」——**同一个缺陷的两种读法**。
- **QK_MIXED 的语音跨度 1.68s**（BF16 的 3.6 倍）⇒ 它的**连续噪声**被 ASR 当成一整段
  连续语音读出来——「几乎没有可用性」的机器对应物。
- Q4_0 的尾部爆音**没有**在 gap 上显形（ASR 把它并进了同一段）⇒ **单一指标不够**：
  gap 抓断裂、span 抓连续性、波形尾部能量抓爆音，三者互补。

⇒ **教训一：ASR 回读把「人耳判断」变成「可回归的门」。** §4.51 只能回答「听起来
对不对」，§4.52 能回答「这一档是不是比上一档差」——因为它给出的是**可复跑的标量**。
有 ASR 的仓库（本地权重齐备）就该把 TTS 量化验收挂到 ASR 上，而不是停在 RMS。

⇒ **教训二：把识别器当成测量仪器，就不能让它自己带噪。** ASR 权重必须 BF16：仓库里
同时有 `cohere-transcribe-2.0-{q4_1,q5_k,q6_k}.gguf`，用量化过的识别器去测量化档，
测到的是识别器自己的噪声。同仓库已有先例（YuE2：Q8_0/Q4_0 毁掉 NAR 音频流）。

⇒ **教训三：重采样系数错了，指标会静默变成「空」。** 24k→16k 是 **1.5 倍**（up 2 /
down 3）；按 3 抽取再标 16k ⇒ 音频快一倍（谱峰从 86Hz 挪到 170Hz）⇒ ASR 返回**空
转写**。第一版手写 FIR 就踩了这个坑（表现为「ASR 什么都没输出」，很容易被误判成
「模型输出不可用」）。用 `scipy.signal.resample_poly`（仓库已有先例：
`tools/oracle/vibevoice`、`tools/oracle/nemotron_reuse/quality.py`）。

⇒ **教训四：CER 的分辨率由参考文本长度决定。** 「你好」只有两个字——错一个字就是
CER 0.5，**没有分辨力**。单 prompt 的 CER 只能当「有没有说对内容」的粗门；要排序
档位必须把语料扩到多 prompt（TODO-136 的语料矩阵那条）。

⇒ **工具**：`tools/oracle/breeze/asr_tier_check.py`（numpy + scipy；用法与三个陷阱见
`tools/oracle/breeze/README.md`）。它同时是 TODO-136 的第一块实现——协议还缺的部分：
多 prompt × 多 seed 语料矩阵、盲评 A/B、以及 CER 的分辨力门槛。
### 4.53 JEV 多问题共用前缀 KV（qwen3 / hunyuan-dense）：「续算点对齐到 chunk 边界」让逐位相同成为构造出来的性质

2026-12-20 完成。走 `Qwen3Session` 的两个 JEV scorer（`Qwen3JevScorer` 与
`HunyuanJevScorer`）；其余 trunk 还没有，见 TODO 的 JEV 条目。

**问题**：`--jev-question × N` 的每个 pass（一个 question 一趟；候选超过 26 个时一组
一趟）都新建 session，从空 KV 把 context 重新 prefill 一遍。

**做法**：`src/app/jev/single/qwen3.rs` 的 `PassForwards` 记住上一个 pass 的 prompt 与
它留下的 `KvState`。下一个 prompt 的开头与它相同时，只把**整块**（`prefill_batch_size`
的整数倍）之前的行搬进新 session（`Qwen3Session::restore_kv_prefix`），前向其余部分。

**逐位相同是构造出来的，不是碰巧**：`prefill_chunks` 从 0 起按 `batch_size` 切块，CPU
路径每块以 `kv_state.seq_len` 为基址写 KV、按块推进。续算点落在块边界上 ⇒ 之后每个
chunk 的行，与「完整 prefill 同一个 prompt」时的 chunk 一模一样，注意力读到的缓存行
也一样 ⇒ 是**同一个计算**。不对齐在夹具模型上也能相等
（`qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries` 说明 F32/F16 权重下行的组成
不影响结果），但量化 kernel 的多行路径没有这层保证，所以对齐是必须的，代价只是每个
pass 多算不到一块。

**为什么不直接复用 session**：scorer 拥有 `Qwen3Model`，而 `Qwen3Session<'model>` 借用
它 —— 两者放进同一个 struct 就是自引用（TODO-129 那类 transmute）。所以 session 仍然
每 pass 新建，跨 pass 活下来的只有 `KvState`（纯数据）。新 session 的 KV 缓存按「到目前
为止最长的 prompt」分配，不按模型的整个上下文。

**验证**：

- 单测 `qwen3_continues_from_another_prompts_kv_like_a_whole_forward`：夹具模型、batch
  size 1 / 2 / 3 / 7 / 16 / 64，「新 session 续算」与「同一 session 截回」两条路径的
  logits 与 KV 快照都与整条 prefill 逐位相同。token 用非周期图案，拷错整周期的行不会
  碰巧对上。
- 真权重 `tests/jev_shared_prefix.rs`（`--ignored`，需要 `RMI_JEV_SHARED_KV_MODELS`）：
  5 个问题（含 30 个候选的分组打分与一个 Score 模式），共享开关两遍的概率、分数、
  置信度、熵、margin 按 bit 相同。
- 常驻设备 session：`a_resident_session_refuses_to_roll_its_prompt_back`（需要 Vulkan
  设备）。

**实测**（Q8_0，4 线程，release-fast，Core Ultra 5 125H，context 1031 token）：

| | 不共享 | 共享 |
| --- | ---: | ---: |
| Qwen3-0.6B 第 2 题 | 21.6 s | 3.1 s |
| Qwen3-0.6B 30 候选（3 趟） | 72.1 s | 20.7 s |
| Qwen3-0.6B 5 题合计 | 158 s | 74 s |
| Hy-MT2-1.8B 第 2 题 | 36.0 s | 4.0 s |
| Hy-MT2-1.8B 30 候选（3 趟） | 114 s | 15.5 s |
| Hy-MT2-1.8B 5 题合计 | 259 s | 97 s |

提速不到「context ÷ 尾部」的比值：尾部的 token 排在 context 之后，注意力要看的行数
是全程平均的两倍左右。

**边界**（都在 `shared_prefix` 的单测或 TODO 条目里）：

- 换 mode 就换 system prompt ⇒ prompt 从第一个 system token 起分叉 ⇒ 没有可共用的
  前缀（实测里 Score 模式那题两遍耗时相同：Qwen3-0.6B 是 21.1 s 对 23.5 s）。
- 新 prompt 比上一个短、且是它的前缀时，最后一行必须自己前向：缓存里只有 K/V，没有
  logits。
- 常驻设备 session 拒绝回退（`require_host_kv`）：它每块都校验 `position ==
  committed_len`。

**踩到的坑**：真权重测试的第一版对所有「第 2 题之后」的 pass 断言提速，被 Score 模式
那题打脸；单测的第一版让一个容量 70 行的 session 原地续算 95 个 token。

⇒ **教训**：

1. **「复用 KV」不必等于「复用 session」**：缓存是数据，可以搬；session 是借用，搬不了。
   把要跨调用保留的东西缩到最小（一个 `KvState`），所有权问题就自己消失了。
2. **共用的判据用 token 序列的公共前缀**，不要分别 tokenize「context」和「question」
   再拼。BPE 的边界不保证可加，拼出来的 token 不一定等于整条 prompt 的 token，逐位
   一致就没了。
3. **「有提速」和「结果相同」要分开断言**：结果相同对一个从不共用的 scorer 也成立，
   所以真权重测试另有一条计时断言（续算后不到整条 prefill 的一半）。


### 4.54 TODO-058 第 1 步：F16 的 CLIP 塔上设备 —— 「F16 是第二道闸」这个担心，前提是错的

**结论先说**：qwen35 的 CLIP 视觉塔（mmproj）把投影搬上设备后，**逐投影的差在 F32 的
舍入地板上（3.39e-7 相对 L2）**，塔自己的 12 层把它放大到 8.77e-3，文本塔再放大到
5.81e-2，而**行为门限（top-1 token）相同、margin 健康**（1.64 → 0.97）。⇒ **F16 不是
闸**；塔的成本结构（matmul 63% / 注意力 27%，768² 时注意力 56%）才是收益的问题。

**为什么「F16 是第二道闸」的前提是错的**：条目里写「文本路径明确把 F16 权重排除在设备
之外（`gpu_compatible`: Vulkan has no matching F16 activation/reduction contract）」，
于是推测 mmproj 的 F16 权重在设备上会有另一种语义。**但设备侧本来就有 F16 契约**：
`f16_matmul.comp` 与 `f16_matmul_tiled.comp` **在寄存器里把激活舍入到 F16**
（`f32_to_f16_rte`），而 CPU 的批量路径（`forward_batched` → `forward_batched_rows`）
**每个 token 舍入一次再跑 F16×F16 点积** —— 两边的激活是同一个东西，差的只是归约
顺序（CPU 的 AVX2 点积是 8 lane + hsum，设备的 tiled kernel 沿 n_in 串行累加）。
⇒ 「同权重 F32 激活 vs F16 激活的投影差 0.0268」那个参考数**不适用**：它量的是
「不把激活舍入到 F16」的错误做法，而设备没犯这个错。

**测量方法（值得复用）**：

1. 分支默认关闭（`RMI_VISION_DEVICE_MATMUL=1` 打开），CPU 路径一行未改 —— 参考仍然是
   与 llama.cpp 逐位的那条路径。
2. **逐层 trace 定位**：塔已经报 `omni.vision.*` 的 checkpoint（`parity-trace`），所以
   差异从哪一层开始是**测出来的**，不是猜的：`patch_conv/patch_sum/pos_emb` 逐位相同
   ⇒ 差异起于第 0 层的第一个投影（3.39e-7），此后逐层单调放大。
3. **行为门限**要在**文本塔**上做，而不是在塔的输出上做：把两组 embedding 分别喂给
   同一个（CPU 上的）文本塔，比 top-1 token 与 margin。只比 embedding 的相对 L2 会
   低估后果（8.8e-3 → logits 5.8e-2，放大 6.6 倍）。

**教训**：

1. **「某格式被设备排除」不等于「该格式在设备上没有契约」** —— 要去看**设备侧那份
   契约的实现**（这里是 shader 里的 `f32_to_f16_rte`），而不是从别处的排除条款外推。
   条目里的推断方向是反的。
2. **「设备比 host 差多少」要分层给**：逐投影（3.4e-7）、塔输出（8.8e-3）、文本 logits
   （5.8e-2）三个数各自对应不同的验收对象，混着报会让人误判。
3. **核显上的速度结论要照实说**：投影全上设备后，这台 iGPU 上塔从 9.9-11.2 s 变成
   15.0-16.1 s（**慢 45%**）—— 核显比 CPU 慢是仓库既有口径，而这座塔还有一半成本
   （注意力）留在 CPU。速度收益要等独显。

### 4.55 视觉塔的注意力上设备：核显上「持平」，投影上设备「亏」—— 两个机制要分开量

**做了什么**：qwen35 的 CLIP 塔（mmproj）的 ViT 注意力搬到共享的 `AttentionRuntime`
（`causal=false`），与投影一样**默认关闭**（`RMI_VISION_DEVICE_ATTENTION=1` /
`RMI_VISION_DEVICE_MATMUL=1`）。这座塔没有 `clip.vision.n_wa_pattern` ⇒ 全局双向注意力
⇒ 共享 runtime 能直接表达；**窗口层自动留在 CPU**（`n_wa_pattern == 8` 的塔有窗口 mask，
共享 runtime 只有 causal 开关）。

**同一台机器（Intel Meteor Lake 核显）、同一 fixture（Qwen3.5-0.8B + F16 mmproj，
768² ⇒ 2304 patch）**：

| 配置 | CPU 塔 | 设备塔 | 塔输出相对 L2 | 文本 logits | 行为门限 |
| --- | --- | --- | --- | --- | --- |
| 只搬投影 | 10.2-11.1 s | 13.3-14.1 s | 8.77e-3 | 5.81e-2 | top-1 同，margin 1.64→0.97 |
| 只搬注意力 | 10.4-11.4 s | **10.4-11.3 s** | 7.80e-3 | 4.51e-2 | top-1 同，margin 1.64→1.38 |
| 两者 | 10.3-11.5 s | 12.8-13.2 s | 7.25e-3 | 5.02e-2 | top-1 同，margin 1.64→1.09 |

**三条可复用的结论**：

1. **两个机制要分开量，它们在硬件上的性价比完全不同**。注意力在核显上**持平**（访存模式
   对 GPU 友好，且 iGPU 算力与 CPU 同量级）；投影**慢 25-38%**（每个权重建一个 runtime、
   195 MB 上传、F16 的 float 路径在 iGPU 上没有优势）。把它们合成一个「塔上设备」的说法，
   会把「持平」和「亏」混成一个数，看不出该等什么硬件。
2. **归因要看 diff 落在哪一层**。注意力模式的 trace 里 `query` 与 `rotated_query`
   **逐位相同**（投影还在 CPU）⇒ 差异确实起自注意力；而注意力的**首层差比投影大两个量级**
   （6.00e-5 vs 3.4e-7）—— 归约长度 2304 vs 768 ⇒ **归约越长，顺序差累积得越多**。
   这是个可预测的量：**估「设备路径会差多少」要先看归约长度**。
3. **两个机制的漂移会部分抵消**（投影 8.8e-3、注意力 7.8e-3、两者 7.3e-3，而不是
   √(8.8²+7.8²)=11.7e-3）⇒ 「单独测每个机制」比「测合起来」信息更多：合起来的数小，
   容易让人误以为「都搬上设备更准」。

**教训**：**「上设备」不是一个二元的开关，是一组各自独立的机制**，每个机制有自己的
硬件性价比、自己的数值特征、自己的门限。写条目时要按机制分开记，别写成「塔上设备」
一句话。

### 4.56 视觉塔上设备（续）：iGPU 的「持平 / 亏」在独显上翻转 —— 逐段归因

**做了什么**：在 NVIDIA 机器（aarch64 20 核、121 GiB 统一内存、驱动 580.173.02）上复核
§4.55 的两个机制（`RMI_VISION_DEVICE_ATTENTION` / `RMI_VISION_DEVICE_MATMUL`），fixture
换成 **Qwen-Drive 的 BF16 mmproj**（`Qwen-Drive-1.0-4B-mmproj-BF16.gguf`：768² ⇒
2304 patch、**24 层**、hidden 1024、FFN 4096、16 头）—— 顺带补上 §4.55 没覆盖的
**BF16 塔**（§4.55 量的是 F16 塔）。BF16 的塔第一次能上设备，是因为它的 CPU 契约
**不把激活舍入**（激活留在 F32），而设备的 BF16 路径同样是 F32 累加 ⇒ 两侧乘积相同、
只有归约顺序不同（与 F16 那条论证同形，理由不同）。

**塔级逐段归因**（塔自己的差异测试 `qwen35_vision_device_f16_difference`，同一进程内
CPU 参考 vs 设备；`PROFILE_VIT_LAYER=1` 的逐层 profile，取第 23 层的稳态，单位秒）：

| 段 | CPU | 只搬注意力 | 只搬投影 | 两者 | 这段在上设备吗 |
| --- | --- | --- | --- | --- | --- |
| ln1+qkv | 0.081 | 0.086 | **0.020** | **0.020** | 投影 |
| rope | 0.012 | 0.012 | 0.012 | 0.012 | 都不（CPU） |
| **attn** | 0.869 | **0.016（54×）** | 0.871 | **0.014（62×）** | 注意力 |
| attn_out | 0.029 | 0.029 | **0.009** | **0.012** | 投影 |
| ln2+ffn_up | 0.110 | 0.115 | **0.020** | **0.026** | 投影 |
| act | 0.113 | 0.112 | 0.112 | 0.112 | 都不（CPU 的 GELU） |
| ffn_down | 0.261 | 0.260 | **0.024** | **0.024** | 投影 |
| **层合计** | **1.476** | **0.629** | **1.068** | **0.220** | |

层成本的分摊（CPU 那列）：**注意力 59%**（0.869 s）/ **投影 33%**（0.481 s）/
其余 8%（rope 0.012 + act 0.113）⇒ **注意力是塔的主要成本项，投影是第二项**，
而两者的加速比与占比正好相反（注意力的单段加速比最大、投影的占比最大）。

**收益是可加的**（这是塔级最干净的一个读数）：CPU − 只搬注意力 = 0.847，
CPU − 只搬投影 = 0.408，两者之和 1.255，而 CPU − 两者 = **1.256** ⇒ **两个机制的
收益严格可加**（差 0.001 s）。

**塔级整塔**（同一 fixture；CPU 参考用 4 线程，是端到端跑测（20 线程）的**下界**）：

| 配置 | 塔（CPU） | 塔（设备） | 倍数 | 相对 L2 | scaled max_abs | 逐位相同 | 提交 | 权重上传 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 只搬投影 | 35.9 s | 26.3-26.5 s | 1.36× | 1.98e-3 | 5.92e-3 | 60/1474560 | 268 | 99 次 / 658 MB |
| 只搬注意力 | 35.9 s | 16-23 s | 2.2× | 1.55e-3 | 4.30e-3 | 60/1474560 | 25 | **1 次 / 1 KB** |
| 两者 | 34.5 s | **5.85-5.88 s** | **6.1×** | 1.73e-3 | 5.69e-3 | 68/1474560 | 292 | 99 次 / 658 MB |

塔级**墙钟随机器负载浮动**（注意力档在 15.8-27.7 s 之间，机器上有别的活时到 22-23 s），
**逐层 profile 稳定**（0.629 / 1.068 / 0.220 s）⇒ 归因看逐层，倍数看端到端阶段总账。

**数值的可重复性**：注意力档连跑 9 次、两者档连跑 3 次，相对 L2 **逐位相同**
（1.550408e-3 / 1.728701e-3）。**但有一次读数没能复现**：最早的批次第 3 次运行给出
`relative_l2 = 1.76e-2`（比稳态大 11 倍、逐位相同的元素从 60 掉到 8），
之后的 14 次运行（空闲 10 次 + 与另一次跑测并发 2 次 + 紧跟在投影档之后 2 次）**全部
回到稳态** ⇒ 记为**未复现的异常读数**，**在铺开前要盯住这一条**（怀疑在设备注意力的
同步/暂存缓冲那一侧，未定位）。

**端到端**（Qwen-Drive 官方 demo 单场景：三视角 × 四帧 = 18 帧，其中 12 小帧 624 patch、
6 大帧 2300 patch；20 线程；`--compute vulkan`）：

| 配置 | vision | prefill | planner | 墙钟 | 用户 CPU |
| --- | --- | --- | --- | --- | --- |
| 基线（塔在 CPU） | 81.20 s | 100.28 s | 6.78 s | 3:09.55 | 783.5 s |
| 只搬注意力 | 42.62 s（1.91×） | 100.10 s | 6.58 s | 2:30.57 | 358.4 s |
| 只搬投影 | 71.03 s（1.14×） | 101.36 s | 6.67 s | 3:00.51 | 487.8 s |
| 两者 | **26.92 s（3.02×）** | 100.08 s | 6.48 s | **2:14.89（1.38×）** | **45.2 s** |

逐帧（塔的总时间）：小帧 3.05 → 1.97（注意力）/ 2.80（投影）/ **1.28 s**（两者）；
大帧 17.6 → 8.11 / 14.9 / **4.67 s**（两者）⇒ **帧越大，注意力那部分赢得越多**
（O(n²) 的归约长度）。

**行为门限**：三种配置的规划轨迹**逐 token 相同、文本逐字相同**；轨迹最大差
**0.0403 m / 量程 6.4 m（0.63%）** —— 与 PR #428 记录的**文本塔自己的设备差**同值 ⇒
塔上设备没有额外贡献可见的漂移（塔级相对 L2 1.55e-3~1.98e-3，与 §4.54/§4.55 的量级
一致）。

**四条结论**：

1. **iGPU 的读数不外推到独显，但也不是简单反过来**：核显上「注意力持平、投影亏
   25-38%」；独显上「注意力单段 54-62×、投影单段 2.3-10.9×、整塔 6.1×」。
   **逐段看，注意力的加速比最大却只占层成本的 59%，投影的加速比小却占 33%** ⇒
   「塔上设备」的收益 = 每一段自己的收益之和，**不是一个开关**（§4.55 的教训在独显上
   同样成立，只是两个机制都从「不划算」变成「划算」）。
2. **塔级的收益严格可加，端到端却略超可加**（vision 阶段省下 54.3 s，而两段分别只省
   38.6 s 与 10.2 s，超出 11%）⇒ 端到端那多出来的部分**不是机制**，是 CPU 与 GPU 交替
   时的缓存/带宽效应（推测，未单独验证）⇒ **以塔级的可加性为准**，别把超加部分当结论。
3. **塔的 dtype 决定漂移的量级**：BF16 塔的投影漂移 1.98e-3，比 §4.54 的 F16 塔
   （8.77e-3）小 4.4 倍 —— BF16 塔的 CPU 契约**不把激活舍入**（激活留在 F32），两侧的
   乘积相同、只有归约顺序不同；而 F16 塔两侧都把激活舍入到 F16，误差在投影那一层就已经
   更大。**漂移的大小是契约的函数，不是硬件的函数** ⇒ 换硬件不会改变漂移量级
   （与 §4.54 一致）。
4. **设备侧的账决定「先上哪个」**：注意力**没有权重** ⇒ 1 次上传（1 KB）+ 25 次提交；
   投影要 **99 次上传 / 658 MB**（塔有 99 个 BF16 权重，每个权重建一个 runtime）⇒
   **注意力的设备化几乎不要准备成本，投影的要**。这正好解释了 §4.55 在核显上的读数：
   **在算力弱的设备上，准备成本与每次提交的固定成本占比更高，投影那部分就变成「亏」**
   ⇒ 「等独显」这个赌注兑现的方式不是「独显算得快」，而是「独显的固定成本占比低」。

**教训**：**「上不上设备」是逐机制的，机制的收益是可加的，而每个机制的准备成本差着两个
数量级（1 KB vs 658 MB）** ⇒ 写「塔上设备」的结论时，要同时写清「哪个机制值钱」与
「哪个机制要付准备成本」，否则换一台机器就会得出相反的读数。
### 4.57 TODO-116 结案：push constant 的两个 sentinel 有了唯一的定义，误设现在会报错

2026-12-21 完成。`src/vulkan/ops.rs` 与 `shaders/glsl/routed_weight_row.glsl`。

**问题**：那个 include 用两个保留值编码两种展平方式 —— `routed_all_slots()` 判
`pc.expert_slot >= 0xfffffffeu`，`routed_activation_row()` 判 `== 0xffffffffu`。
任何一条路径把 `expert_slot` 误设成保留值（例如把「无专家」的初值写成 -1），就会
**静默**走 all-slots 模式 ⇒ 索引与激活分组都变 ⇒ 结果不对但不报错。

**做法**：

1. Rust 侧定义这两个值（`EXPERT_SLOT_ALL_SLOTS` / `EXPERT_SLOT_ACTIVATION_ROW`），
   写 `push[25]` 的两处都改用它们 ⇒ 值只写一遍。
2. GLSL include 把两个值、**谁负责设它们**、以及两个谓词是「有序」而不是互斥写全
   （`routed_all_slots()` 用的是 `>=`，所以它对**两个**保留值都成立；activation-row
   那个才是精确测试）。
3. 普通的 per-slot 路径现在**显式**拒绝保留区间。以前它靠 `selection.slot <
   selection.used` 顺带排除（`used` 不可能大到 `u32::MAX`）⇒ 那是巧合，不是约束；
   现在写成一条显式的拒绝。
4. 新测试 `expert_slot_reserved_values_match_the_shader` 用 `include_str!` 读 GLSL，
   核对两边的**字面值**与**角色**（all-slots 是范围测试、activation-row 是精确测试）。

**验证**：把 Rust 常量改成 `0xffff_fffd` ⇒ 测试红（实测）。

**没做的**：没有换成两个独立的 `uint` 标志位（那要改 push constant 布局，牵动所有
include 这个文件的 shader ⇒ 按仓库规范属共享算子改动，要逐调用方举证）。现在两个
sentinel 的**含义**与**唯一来源**已经写死，风险从「静默算错」变成「有断言」。

### 4.58 TODO-118 结案：pipeline 编号与 shader 表的对应关系现在是机器检查的

2026-12-21 完成。`src/vulkan/ops.rs`。

**核对**：今天的表是 111 项，pipeline 常量是 111 个，值正好是 `0..110` ⇒ **没有撞号**
（条目里记的 107 个常量是合并时的旧数）。

**之前有什么**：`operator_indices_match_shader_modules` 逐条核对「常量指向的 shader
对不对」，外加一句「清单长度 == 表长度」。缺的正是条目要的那两条：没有两个常量同号、
编号没有空档。

**现在补上**：把清单里的下标排序后必须**正好等于** `0..OPERATOR_SHADERS.len()` ⇒
「同号」「空档」「覆盖全部槽位」一并变成断言。顺带修掉一处过期注释
（`Q4_0_MATMUL_TILED = 74` 的注释说它「跟在表的最后一项后面」，而表早就长到 111 项
了 ⇒ 那句话是假的），并在常量区顶部写清约定：**新算子追加到表尾**，29 / 50 / 74 是
历史上的插段。

**验证**：把 `SAMPLE_PICK` 改成 102（撞号）⇒ 测试红，并指出该槽位上其实是
`sample_merge`（实测）。

**没做的**：没有把编号与表绑成一个宏（条目的选项 1）—— 那是 111 项的大改，而两张表
现在已经被测试锁住。

### 4.59 TODO-110 结案：`bind_weight_ranges_mode` 不再能绑到「需要重排」的 mode

2026-12-21 完成。`src/vulkan/ops.rs`。

**问题**：这个入口只校验 format+mode 的组合，`allocate_bindings_ranges` 却**从不按
mode 重排数据** ⇒ 绑定进来的 buffer 是什么布局，取决于调用方的上传方。而
`GpuMatmulSpec::validate` 的白名单里有 `(Q4_0, FoldedQ8_0 | Q8KInput)` 这类**需要
重排**的组合 ⇒ 走这个入口绑定它们时，数据是未折叠的 ⇒ 设备按折叠布局读 ⇒ **静默算错**。

**做法**：折叠那两个 mode（`mode.folded_q4()`）现在**直接报错**（「the folded Q4_0 modes
need an explicit weight layout」）⇒ 需要那种布局的调用方走
`bind_weight_buffers_mode_layout`，它带显式的 layout。文档同时写明「布局由调用方
负责」，与 `bind_weight_ranges` 的实际语义一致。

**影响**：现有生产调用点（`qwen35/moe.rs`、`nemotron_h.rs`、`hy.rs`）传的都是已经按
设备布局备好的专家权重，mode 也不是折叠的 ⇒ 行为不变；该入口目前只有测试在用
（F32 + Dot）。这条把「静默算错」变成「绑定就报错」。

### 4.60 TODO-126 结案：`top_p` 的 `None` 是什么意思，写在一处

2026-12-21 完成。`src/ops/generation_runtime.rs`。

**核对**：HTTP 侧用 `default_top_p.is_some()` 决定收不收 `top_p`（`None` = **不收**），
CLI 侧直接透传（`None` = **交给 runtime 决定**）⇒ 同一个 `None` 的字面含义不同，这是
条目记的事实。

**但实际行为是一致的**：两侧的 `None` 最后都落到「runtime 没有 nucleus 默认 ⇒ 不做
nucleus 过滤」，而且**今天没有任何 runtime 读这个字段**（arktts / yue2 / tessera /
flung 的 `top_p` 是各自 sampler 的同名字段）⇒ 隐患是**潜在的**，不是活的。

**做法**：

1. `SamplingParams::top_p` 的文档写死：`None` = runtime 的默认；runtime 没有默认时
   就是**不做 nucleus 过滤**（与旧的 `1.0` 等价）；`Some(1.0)` 是同一件事的显式写法。
2. `TextRuntime::default_top_p()` 的文档写明它是**模型默认的唯一来源**：HTTP 侧用它
   决定收不收字段，sampler 用它当缺省 ⇒ 将来某个 runtime 若绕过它去读 GGUF 元数据，
   HTTP 的默认采样会静默改变而 CLI 不会 ⇒ 两条入口输出不同且没有任何断言会响。

**已有的断言**：`protocol.rs` 的 `top_p_is_optional_and_validated_only_for_supporting_backends`
已经钉住「Temperature 后端丢掉请求里的 `top_p`」。CLI 那一半没法用单测钉（映射在一个
大函数里），所以写进了文档。

### 4.61 TODO-129 结案：最后一处 `Weights` 的 lifetime transmute 没有了

2026-12-21 完成。`src/models/minicpm5_moe/weights.rs`。

**先核对条目**：它说的「另外 5 处同款写法」早就不存在了 —— `gemma4/trunk/weights.rs`、
`inkling2/runtime.rs`、`aion/runtime.rs`、`dory/forward.rs`、`dots/llm.rs` 都改成用
`src/core/loader.rs` 的 `load_static_weight`（它的安全契约写在函数文档里）⇒ 剩下只有
MiniCPM5 这一处。

**而那条「靠字段声明顺序兜底」的前提本身是错的**：字段析构顺序不承重 —— 权重只持有
`&[u8]`，析构是空操作；权重被读的时候模型还活着、`Arc` 还在，源不会提前掉 ⇒ 真正的
不变量只有「模型持有那个 `Arc`」，而那是**类型层面**的事实，不需要靠字段顺序。

**做法**：借用延长的位置收到两个小 helper（`static_bytes` / `static_weight`，各自写明
安全契约），`Weights` 由此直接产出 `Weight<'static>` ⇒ `Model::load` 里那行
`transmute::<Weights<'_>, Weights<'static>>` **删掉** ⇒ 模型结构体的字段顺序不再承重，
「不变量只有一份」这件事落在两个具名的 helper 上，而不是落在字段声明上。

**验证**：MiniCPM5 的 15 条单测全过（含 `projection_rejects_transposed_same_size_tensor`
与 `rejects_bitnet_storage_and_unsupported_attention_layouts_before_inference`）；数值
路径没动 —— 同一批字节、同一批 kernel，只是借用的延长点从「整个结构体」挪到了「读到
字节的那一行」。

### 4.62 TODO-132 结案：四个 `load_weight` 入口的结论落定，重复的那个接回了共享层

2026-12-21 完成。`src/models/gliner_boundary/tensor_util.rs`、
`src/models/breeze/transformer.rs`。

**核对四个入口**：共享层 `core::tensor::load_weight_any`；gliner_boundary 的
`load_weight`；qwen35 的 affine 版（`(source, name)` → `Option<Weight>`）；trellis 的
band 版（`(source, name, k, n)`）。

**结论**：后两个**签名差异各有实际理由** —— affine 张量是 I32、自己的布局，而且语义是
「缺了就 `None` + 警告」而不是报错；trellis 把一个逻辑矩阵拆到不同位宽的若干
vocabulary band 上 ⇒ **不合并**（合并要引入「可选参数」，不是消掉重复）。

**gliner_boundary 那个确实是重复，而且是更窄的那份**：它只查形状就直接构造权重，缺了
共享层的四道检查 —— 「没有 kernel 能持有这个格式」（`QuantizedTensor::from_bytes` 对
这种格式会 **panic**，而路径正是读用户的模型文件）、「行长对格式 block size 的整除」、
「字节长度对声明形状」、「F32 的 4 字节对齐」⇒ 现在它转调共享层（白名单传 `None`，
边界头没有自己的格式白名单）⇒ 顺带把那四道检查补上。

**顺带**：修掉 `src/models/breeze/transformer.rs` 文件头那句指向死文件的注释（它指向
「合并计划」，而那个计划在任何文件里都不存在 —— 条目记的就是这件事）⇒ 现在指向本
条目。

---

### 4.63 TODO-126 采样旋钮的契约收成一处：runtime 说了算，HTTP 与 CLI 问同一个答案

**接在 §4.60 之后**：#437（`Docs/todo 058 status`）已经把 `None` 的含义**写在一处**
（文档收口）⇒ 本条补上**结构收口**：写下来还不够，HTTP 与 CLI 得真的从同一个答案
推导，CLI 那一半也得**能被单测钉住**（§4.60 说它「没法用单测钉（映射在一个大函数里）」）。

**做了什么**：`TextRuntime::default_top_p() -> Option<f64>` 换成
`TextRuntime::ranked_sampling() -> RankedSampling`（`{ top_k: bool, top_p: Option<f64>,
seed: bool }`）。

2026-12-22 #420 补充：`RankedSampling.top_k` 扩展为 `Option<usize>`，将 runtime 的
top-k 默认值一并放入能力描述。`Some(0)` 表示支持覆盖且默认关闭 top-k 截断，`None`
表示运行时不接受该覆盖，入口沿用通用默认值。MiniCPM5 和 EdgeInstant 都声明 `Some(0)`。
已识别的 EdgeInstant 在 CLI 预校验中也使用同一能力值，以便 `--seed`、`--top-k` 和 `--top-p`
到达原生推理入口。

- **一个答案装两件事**：「收不收 per-request `top_p`」与「模型自己的默认 `top_p`」住在
  同一个值里（默认阈值属于它自己的能力）⇒ 这两件事没法各自漂移。
- **HTTP 侧**：`parse_request` 的档位判定原先有**两个代理** —— arch 代理
  `supports_ranked_sampling(&t.arch)`（命中就是 `Ranked` 档）与 `default_top_p.is_some()`
  （命中就是 `Nucleus` 档）⇒ 现在只问 runtime 的 `ranked_sampling()`。
  **之前的隐患是实的**：arch 代理排在前面 ⇒ 一个「接 per-request `top_p` 但不在模板档」
  的 runtime 会被 HTTP 静默丢掉 `top_p`（档位落到 `Temperature` ⇒ 只打一条 warn）。
- **CLI 侧**：模板档「哪些旋钮透传」从 arch 代理改成**加载后问 runtime**
  （`apply_ranked_sampling`）⇒ runtime 不接的旋钮**明确报错**（house style：无效组合
  明确报错，不是静默忽略）；arch 代理 `supports_ranked_sampling`（函数 + trait 方法 +
  MiniCPM5 的实现）整体退役 ⇒ **不再有第二份 allow-list**。
- **通用 CLI** 在 TODO-126 时仍会提前拒绝 `--top-k` 和 `--top-p`，并提示 Breeze TTS。
  后续 TODO-137 把文本生成的校验移到了选定解码器之后，见下文。
- **`None` 的含义钉死**：`SamplingParams.top_p` 的注释写明「`None` = runtime 自己的默认
  生效」，**两侧同义** ⇒ TODO 里担心的「将来某个 runtime 把 `None` 解释成别的 ⇒ HTTP 变、
  CLI 不变」不再可能：两侧都只看 runtime 的能力。
- **seed 不再静默丢弃**：HTTP 侧 `Temperature`/`Nucleus` 档收到 `seed` 时打 warn（原先
  悄悄丢掉）。

**为什么不是 TODO 给的另一个选项**（「把 `None` 定义成 1.0 / 不做 nucleus 过滤」）：
MiniCPM5 的默认阈值是 **0.25**（GGUF metadata），它的 `None` 分支就是「取自己的默认」
⇒ 把 `None` 定义成 1.0 会让它**失去** nucleus 过滤 ⇒ 选「收在一个来源」这条路。

**TODO-137 补充**（2026-12-28）：普通文本命令的 `--seed` 曾被 Z-Image 的预校验
提前拒绝，而 `run_chat_runtime` 等入口在构造请求时也没有传递种子。现在通用文本 CLI
把 `--seed`、`--top-k`、`--top-p` 留到选定解码器后校验。构造 `GenerationRequest`
时用 `apply_ranked_sampling` 读取运行时声明的能力与默认值。直接调用模型的旧入口和
交互模式使用 `RankedSampling::NONE`，在生成或读取 stdin 前报出不支持的参数和架构。

MiniCPM5-MoE 和 EdgeInstant 将非负种子交给每次请求的随机数生成器，0 也是有效种子。
省略时保留 `None`，由原采样器选择初始状态。HTTP 继续对不支持的种子记录警告并忽略。
验证种子要用正温度、多个候选及相同提示词模板，贪心解码只能用来检查默认行为。

**教训**：**「这个旋钮我接不接」与「我的默认值是多少」应该是同一个答案**，而不是两个各自
维护的 allow-list —— 前者是能力、后者是参数，分开放就必然漂移；而 HTTP 与 CLI 各问一次
就必然不一致 ⇒ **能力只问 runtime，入口只负责转达**。

### 4.64 TODO-127 body 上限从固定常量改成随 `context_length` 增长

**做了什么**：`src/app/server/api.rs` 的四处固定 **32 MiB**（`routes()`、
`text_backend_routes()` 的模板档分支、`audio_routes()`、`video_routes()`）换成
`body_limit_bytes(context_length)`：

```
32 MiB（媒体地板）+ context_length × 64 bytes
```

- **地板 32 MiB**：与原常量相同 ⇒ base64 图片（膨胀 ~33%）与媒体请求的行为**不变**。
- **每 token 64 bytes**：token 至少一个字符、UTF-8 最多 4 字节、JSON 转义最坏再翻倍
  （控制字符转成 `\u00XX`）⇒ 64 是「最大合法 prompt 的字节数」的安全余量；TODO 里的
  示例是 `context × 8 × 2`，这里取得更宽松，因为**宁可放过也不要把合法 prompt 挡在
  413**。
- **接线**：上下文长度在启动时已知（`TextBackend.context_length`，来自 GGUF metadata）
  ⇒ 文本路由挂载时按它算；音频/视频路由在 `state.model.text_backend()` 可得处按它算；
  没有文本上下文的 backend（`AudioChat` / `WeVisOne` / `UnlimitedOcr`）传
  `NO_TEXT_CONTEXT = 0` ⇒ 只剩地板 ⇒ **与改动前逐字节相同**。

**回归测试**（`tests/body_limit_context.rs`，登记进 `scripts/ci-integration-suite.sh`）：
起真实 `rust-model-server`，打 >2 MiB 的 body，断言拿到的是**模型侧的 400**
（`Prompt (N tokens) plus output budget (M) exceeds model context (C)`）而不是 413 ⇒
覆盖 TODO 点名的五个端点：`/v1/chat/completions`、`/v1/messages`、`/v1/responses`、
`/v1/jev/score`、`/v1/jev/grouped`。第二条（`#[ignore]`）打 **33 MiB**（超过旧的固定
32 MiB）⇒ 在旧代码下是 413、在新代码下是 400 ⇒ **把「上限随上下文长大」钉成可执行的事实**。

**为什么保留字节上限而不学 llama.cpp 完全不给**：body 在拿到 generation permit **之前**
就被 `Json` extractor 读完并驻留 ⇒ 「去掉上限」等于无界内存 ⇒ 保留一个**护栏**，但让它
**随上下文长大**，这样它不会变成第二个策略上限。

**教训**：**护栏与策略上限要分开** —— 策略上限用 token 口径（模型上下文），护栏用字节口径
（内存）；两者混在一个固定常量里，护栏迟早会变成策略上限 ⇒ **护栏要跟着策略上限的输入
一起长大**（上下文变 ⇒ 护栏变），否则就会出现「1M token 的 prompt 被 413 挡在 handler
之前」。


### 4.65 塔的激活还是单线程的：设备路径上最后一块 CPU 成本，并行化后**逐位不变**

**做了什么**：塔的 ViT 层里，CPU 侧的每一步都按行拆给了线程池，**只有激活是串行的**
（`gelu_ggml_f16_inplace` 是一条逐元素调 libm `tanhf` 的 for 循环）。把激活也按行拆开。

**为什么可以拆**：激活逐行独立（读自己的行、写自己的输出），拆行只改墙钟、不改一个
bit ⇒ 加了一条**有牙**的测试：并行的激活必须与串行的激活**逐位相同**（三种契约 ——
llama.cpp 的 F16 GELU、F32 GELU、GeGLU —— 各跑 1~16 线程）。

**逐段（设备路径，第 23 层，单位秒）**：

| 段 | 改前 | 改后 |
| --- | --- | --- |
| act | 0.112 | **0.028** |
| 层合计 | 0.220 | **0.123** |

**实测**（NVIDIA 机器，Qwen-Drive 的 BF16 mmproj，768² ⇒ 2304 patch、24 层、4 线程）：

| | 塔（CPU） | 塔（设备） |
| --- | --- | --- |
| 改前 | 35.5 s | 5.85 s |
| 改后 | 34.2 s | **3.84 s** |

端到端（Qwen-Drive 官方 demo 单场景，18 帧，20 线程，注意力与投影都在设备上）：
**vision 阶段 26.92 s → 14.18 s**，墙钟 2:14.89 → **2:02.22**；相对「塔在 CPU」的基线
（81.20 s）⇒ **5.73×**。**CPU 塔也顺带变快**（同一基线的 vision 阶段 81.20 → 71.49 s）。

**CPU 路径逐位未变**：改动后同一构建的 CPU 塔基线与改动前**逐字节相同**
（`max_abs_diff = 0`），塔自己的差异测试读数也完全一样（相对 L2 **1.728701e-3**、
逐位相同 **68/1474560**）⇒ 这是一条纯墙钟的改动。

**教训**：**「上设备」不是终点，每搬走一段就要重新量一遍剩下的**。塔的注意力与投影上
设备之后（§4.56），**CPU 侧的成本结构整个换了一遍**：激活从层成本的 4% 变成 **51%**
⇒ 拿「注意力/投影已经上设备」的结论去解释新的瓶颈会指错方向 —— 逐段 profile 要**重跑**，
不是复用。

### 4.66 塔的设备路径不可复现：**不是 kernel 的错，是 host 读得太早** —— fence 不等于 barrier

**症状**（TODO-138）：塔的设备路径（注意力 + 投影都上设备）**不是逐次可复现的**。同一个输入
连跑两遍，大帧的结果不同（1474521/1474560 个值不同，max|d| 3.5e-2 ~ 1.4），而 CPU 塔连跑 5 遍
**逐字节相同** ⇒ 问题在设备侧。

**缩小范围的过程**（每一步都有读数）：

| 试验 | 读数 | 说明 |
| --- | --- | --- |
| 只搬注意力 / 只搬投影 | 各自 12 帧全同 ✓ | 两个机制要同时开才坏 |
| 逐层 parity trace | 第 0 层注意力**之前**逐位相同 | 分歧起自注意力之后 |
| 探针读 arena 里的 q/k/v | 与 host 的副本**逐位相同** | 设备看到的输入是对的 |
| 同一输入连跑两遍 | **两次结果不同** | 设备对同一个输入给了两个答案 |
| 同一个输出区读两遍 | **两遍读数不同**（12496 个值，集中在头 50 KB） | 读回来的不是刚写进去的东西 |
| 加 2 ms 延迟 / 加 mfence / 窄 kernel / shader 里多加 barrier | 都不影响复现率 | 都不是根因 |

**根因**：**host 从映射内存里读设备写的输出，读得比写入落地还早**。Vulkan 的 fence 只保证
**执行顺序**；设备写出去的值要**对 host 可见**，需要一条 `SHADER_WRITE → HOST_READ` 的边。
这台机器上是统一内存，**设备的写还留在设备的缓存里**，于是 host 在第一次读时拿到的是
**上一次调用留在同一区域里的旧值**（头 50 KB 陈旧、其余新鲜 —— 正好对上「两遍读数只差一部分」）。

**仓库其实早就知道这条契约**：`Qwen3Ops::submit_read_f32` 里写着
「The fence orders execution, but shader writes must also become visible to the host before it
reads the mapped logits」，并且**带着那条 barrier**。**缺的是别处**：注意力的读回
（`AttentionRuntime::forward_tile`）与投影的读回（`BatchedLinearRuntime::matmul_rows` /
`matmul_rows_group`）都只有 `submit_and_wait` 就直接读映射内存 ⇒ **同一个坑，两处**。

**改法**：把那条边做成一个公用函数 `VulkanContext::host_read_barrier`，在**每个「提交完就把
结果读回 host」的提交**里补上（注意力、投影组、conv3d、F16 tiled matmul），`submit_read_f32`
改用它。

**实测**（NVIDIA 机器，Qwen-Drive 的 BF16 mmproj，12 帧交替尺寸）：

| | 改前 | 改后 |
| --- | --- | --- |
| device 模式（注意力 + 投影） | 6/6 复现 | **8/8 逐位相同** ✓ |
| attention / matmul / cpu 模式 | 复现 | 3/3 逐位相同 ✓ |
| 塔级 device-vs-CPU（相对 L2） | 1.728701e-3 | **1.728701e-3（不变）** ✓ |
| CPU 塔 | 逐字节基线 | **逐字节不变** ✓ |

⇒ **数值口径没有变**（设备与 CPU 的差还是那 1.73e-3，CPU 路径一行未改），变的只是
**同一张图两次算出来一样**。

**教训**：**「同一张图两次不一样」先别怀疑 kernel**。这次的每一步都指向 kernel（多 warp 变体
会坏、单 warp 变体不坏 ⇒ 像是共享内存的竞态），但那只是**时序**：换了 kernel 就换了速度，
竞态窗口跟着变了。真正的判据是**同一个输出区读两遍读数不同** —— 那是 host 侧的问题，
跟设备算得对不对无关。**fence 只管顺序，不管可见性**；host 要读设备写的映射内存，
提交里就得有那条 `SHADER_WRITE → HOST_READ` 的边。

**没有把别的路径带坏**（核对了同一批 44 个 Vulkan 测试的失败清单）：**串行跑**
（`--test-threads=1`）改动前后**失败集合完全一致**（各 13 个，都是这台机器上缺权重 /
device declined 的既有失败）⇒ 这条边只改了**可见性**，没改任何数值。**并行跑**时失败集合
会在两次相同的运行之间变化（21 个失败，成员每次不同）⇒ **那批测试并行跑本来就不稳**，
拿并行的失败清单做前后对比会得到假结论 —— 前后对比要**串行**跑。

**扫了一遍别的读回点**：这条边现在补在**所有「提交完就把映射内存读回 host」的地方**上
——塔的注意力与投影、Qwen4 的注意力/词表投影/专家/合流、Qwen3.5 的常驻图（捕获、MTP
输出、conv/ssm 状态、逐行 logits、KV delta）、dense 的 logits 与 KV delta、Dory 的
logits、MiniCPM5-MoE 的路由状态与 logits、ArkTTS、Audio8、Sophon、Z-Image、Tessera、
Unlimited-OCR、Hunyuan、Nemotron-H、Timestral、Yue2、Qwen4-HC、Expert-Window，
以及 `zimage_probe` 的五处读回，共 30 余处。

**做法**：边做成命令缓冲上的方法 `TokenCommands::host_reads_arena()` —— **调用方在提交前
说一句「我要读了」**，不必去摸命令缓冲，也不必知道这条边长什么样。Qwen4 的代码本来就在
注释里写着这条契约（「The caller has to put a barrier before anything that reads what this
projection writes」），只是没人放 ⇒ **契约写在注释里不等于契约成立**。

**扫描口径**（可以照着再查）：**写那个区域的提交里必须带着这条边**。脚本按这个口径扫完
`src/`，剩下的那一处是 `read_f32_region` 的映射分支 —— 它读的是**上一次**提交的结果，
那次提交自己带着边 ✓。

**⇒ 这条口径本身漏了一处，是被 Wan21 的分支撞出来的**：`record_group_matmul`（共享的
linear executor 用的分组投影）**在函数内部提交**、把输出区域**返回给调用方**去读 ⇒
提交与读回之间没有「同一次提交」可插边 ⇒ 边必须加在**那个内部提交**上。脚本按
「读回点前面 90 行里有 submit」来找 ⇒ 这种「提交藏在 helper 里」的写法它看不见 ⇒
⇒ **口径要写成「写那个区域的提交」**（按写入方找，不是按读回方找）⇒ 已修。

### 4.67 JEV 的设备 session 也要共用 prefix：把「回滚」从主机搬到设备

**做了什么**：JEV 多问题模式（`--jev-question × N`）的 prefix 共享原本只在 CPU 上生效
——`src/app/jev/single/qwen3.rs` 的 `PassForwards` 记住上一个 pass 的 KV，下一个 pass 只
前向尾部；但 `--compute vulkan` 时每个 pass 仍从空缓存重来，还打印
`[JEV] scoring every pass from an empty cache: Qwen3 cannot roll back a resident Vulkan
session`。原因是 `Qwen3Session::truncate_kv` / `restore_kv_prefix` 对设备 session 直接
报「不能回滚」。

这次把**回滚**本身做成了设备原语：

- `src/vulkan/dense.rs`：`DenseVulkanSession::truncate(len)` → `commit_state.truncate(len)`
  ——设备侧本来就有 `TokenCommitState`（位置寻址的 committed length），缺的只是一个
  「把 committed length 往回拨」的入口。
- `src/models/qwen3/trunk/session.rs`：`truncate_kv(len)` 先回退设备缓存再回退主机影子；
  `len` 超过已缓存行数时**截断到已缓存行数**（缓存不借出自己没有的行，回退也不造行）
  ——这条 clamp 语义是既有的，`src/models/qwen3/trunk/tests.rs` 的
  `qwen3_continues_from_another_prompts_kv_like_a_whole_forward` 一直在守它。
- `src/app/jev/single/qwen3.rs`（及 grouped / hunyuan 三处）：`PassForwards` 改成**常驻
  session**——一个 pass 结束后 session 留着它的行，下一个 pass 回到公共前缀、只前向尾部；
  session 需要扩容时保留旧 token 并记 `held = shared`（旧代码把 `HeldPrompt` 写成空，
  扩容后 prefix 就不见了）。

**为什么没做字面的「K 个 question 拼一次前向」**：TODO 里那条设想的收益前提被实测否掉
（Qwen3-0.6B-Q8_0，4 线程，context 10104 B / 3600 汉字）：

| 测量 | 数值 | 结论 |
| --- | --- | --- |
| K=1 总耗时 | 222,959 ms | 单题就要把 3600 字 context 整段 prefill |
| K=8 总耗时 | 282,477 ms | 第 1 题 216,924 ms，第 2..8 题各 ≈7.9 s |
| 每题随 context 缩放 | 900 字 1.9 s / 1800 字 4.8 s / 3600 字 7.7 s | 成本**随 prefix 线性** |
| chunk 16/32/64/128 | 每题 7.5–8.5 s | 与 chunk 对齐无关 ⇒ 不是余数问题 |

⇒ 「近 K×」的那笔收益本来就在**共享 prefix**里（K=8 时第 2..8 题只要 7.9 s），而剩下的
每题 ~7.9 s 是 **suffix 对长 prefix 的 attention**——把 K 个 suffix 拼成一次前向省的是
权重读取与 KV 拷贝，**摊薄不了那笔 attention**；要摊薄只能让 prefix 的 KV 更小（量化/
低秩）。另外 block-diagonal mask 要改 CPU 与 Vulkan 的 attention 内核，而 §1 的逐位口径
不允许 mask 改变归约顺序。⇒ 那条 TODO 降级为低优先级，并按实测改写了描述。

**数值**（Ada Lovelace 架构机器，Qwen3-0.6B-Q8_0，10 KiB context，4 题，题 1 吃整段 context）：

| | 改前 | 改后 |
| --- | --- | --- |
| 每题 | 9,714 / 9,734 / 9,756 / 9,755 ms | **9,638 / 252 / 252 / 252 ms** |
| 合计 | 38,959 ms | **10,394 ms** |
| 告警 | 每个 pass 都从空缓存重来 | 无 |

**契约**：

- **CPU 与 GPU 都逐位一致**：CPU 侧 `tests/jev_shared_prefix.rs`（真实权重按 bit 对拍）
  通过；设备侧新增 `models::qwen3::trunk::session::vulkan_tests`：
  `a_rewound_session_scores_the_same_bits_as_a_whole_prompt`（回退后继续前向，与整段
  前向的 logits 逐位相同）、`a_resident_session_rewinds_its_prompt`（常驻 session 能回滚；
  而 `restore_kv_prefix` 仍限主机，因为设备行只有设备前向写得动）。
- **`RMI_JEV_SHARED_KV=0`** 仍是关共享的开关。

**已知边界**：session 扩容（后一题比前一题长出整块）时**搬不动设备行**——
`restore_kv_prefix` 是主机操作，设备行只能由设备前向写 ⇒ 那一 pass 回退整段 prefill
（正确但慢），之后的 pass 继续共享。`KvState` 没有 in-place grow，设备侧只有
`reserve_rows` ⇒ 要根治得加一条 device→device 的行迁移，或按最长 prompt 预留容量。

**教训**：**「缓存回退」被当成「主机操作」，是因为早期只有主机这一条路**——但
`TokenCommitState` 早就记着 committed length，缺的只是一个往回拨的入口；设备缓存不是
「不能回滚」，只是**没人给它一个能回滚的口子**。同理，**TODO 里的收益估算要用测量校准**：
「拼一次前向近 K×」听起来成立，可 prefix 共享一做，那笔收益就没了，剩下的每题成本是
attention 而不是权重读取 ⇒ 照着估算去改内核，会改错地方。

### 4.68 Wan2.1 分支的四个问题：pipeline 号回到表下标、shader 的 `precise`、读回的那条边

审阅 `gouzil-bot:codex/wan21-t2v-1-3b`（Wan2.1-T2V-1.3B 端到端，11 个提交 / 79 个文件 /
+9120 行）时发现的四个问题，都在这个分支上修掉了。

**F1：读回缺边 —— 会动数字，必须在合并前处理。** Wan 的投影走共享的 `LinearExecutor` ⇒
`record_group_matmul` ⇒ 这个函数**在函数内部提交**、把输出区域**返回给调用方**去读 ⇒
`SHADER_WRITE → HOST_READ` 那条边**没有地方可插**（提交与读回之间没有「同一次提交」）⇒
Wan 的那组数字（1440/1448 分块投影组、RMSE 表）是在一条「可能读到上次调用旧值」的路径上
量的 ⇒ **修好之后数字可能变**（正是视觉塔那个 1.76e-2 的形状）⇒ **这条边落地后要重量
一遍报告**。
⇒ 已修：`fix(vulkan): the grouped projection needs the edge too`（`961924c9`，基于 main），
cherry-pick 进本分支为 `f56fc936`。**这处也是我那轮扫描的漏网**：扫描口径写的是「读回点
前面有 submit」，而这个提交藏在 helper 里 ⇒ 口径改成「**写那个区域的提交**」（§4.66 末段）。

**F2：log-only 的 pipeline ID 违了 #437 的约定。** 分支给这个 shader 留了一个
`Q4_K_TILED_TRACE_ID = OPERATOR_SHADERS.len()`（表之外一个「只给日志用」的编号），外加
第二张名字表 `dispatch_log_name` ⇒ 而 main 的约定是「**pipeline 号就是表下标，新 pipeline
追加到表尾**」（TODO-118 / §4.58）⇒ ⇒ **shader 进静态表**：`Q4_K_WEIGHT_ONLY_TILED =
Q6_K_PAIRS + 1`（表尾），名字进 `OPERATOR_SHADER_NAMES`，`Q4_K_TILED_TRACE_ID` 与
`dispatch_log_name` **删掉** ⇒ 有序 trace 里它有自己的名字，不必再靠第二张表。

**F3：新 shader 没把关键算术标 `precise`。** 仓库既有的 `q4_k_matmul.comp` 对 scale/min
的解码与归约都标了（`precise float q4_scale = ...`）⇒ 不标的话编译器可以收缩/重结合 ⇒
**与 CPU 的漂移会比阈值的余量更大**，而阈值是在 MoltenVK 上量的 ⇒ 按现有 kernel 的写法
补标（F16 解码、scale 乘积、累加器），重编译 SPIR-V 并更新 manifest。

**F4：用 `add_shader` 而不是 `shared_shader`。** `add_shader` 每个 arena 编一次，
`shared_shader` 每个设备一次 ⇒ 进静态表后**每个设备编一次、所有 arena 共用** ⇒ 比
`shared_shader` 还多一层共享。**兜底也保住了**：这个 kernel 是可选的快路径，设备编不出来
时仍跑普通投影 —— 表里给它留了占位符（`ATTENTION_SCORES_SHADER`，与别的可选算子同一条
路），再加一个**设备级标记**（`VulkanContext::tiled_q4_k_compiled`），arena 据此决定用不用
分块路径。

**F5：host 侧两个守卫要说明为什么查。** `push[17]`（块里的元素数）与 `push[22]`（路由
专家数）现在有注释：前者把「按 Q4_K 读的 shader」挡在别的布局之外（IQ3_S 与 Q3_K 同为
110 字节、Q1_0 与 Q4_0 同为 18 字节 ⇒ 要看元素数才分得开），后者为零才说明**不是路由
专家的提交**（那种提交把一个矩阵的所有专家放在一个 buffer 里，分块解码器不读它）。

**验证**（本分支）：

| 项目 | 结果 |
| --- | --- |
| Wan 单测 | 15 passed / 2 ignored ✓ |
| 转换器 `tools/converter/wan21/test_convert.py` | 7 passed ✓ |
| oracle 报告校验 `tools/oracle/wan21` | 2 tests OK ✓ |
| `scripts/vulkan-shaders.sh check` | 通过 ✓（manifest 已更新） |
| `scripts/todo_audit.py --check` | no drift ✓ |
| `cargo fmt --check` | 通过 ✓ |
| 44 个 Vulkan 测试（**串行**） | 失败集合与 main 基线**完全一致**（各 13 个既有失败）✓ |
| 分块 Q4_K 的设备对 host | `batched_linear_device_review_tiled_weight_only_q4_k` 通过 ✓ |

**在这台机器上重量了（NVIDIA 机器，aarch64）**：官方权重（ModelScope pinned revision
`020b9e59…`，8 个文件的 size + SHA256 全部对上契约）⇒ 转换出的 **q8_0 与 q4_k 两个 GGUF
与报告里记录的 bundle 逐字节一致**（size + SHA256）⇒ **量的是同一份权重**。参考用报告同款
环境（torch 2.8.0+cpu / transformers 4.53.3 / diffusers 0.35.2 + 官方代码 `9737cba9`）。

| 检查（tiny：16×16、5 帧、4 步、seed 42） | q8_0 | q4_k |
| --- | --- | --- |
| 与同权参考的实现一致性（45 个检查点） | **45/45 过**，最大相对 RMSE **8.90e-6**，最小 cosine 0.999999999961 | **45/45 过**，最大相对 RMSE **7.71e-6**，最小 cosine 0.999999999970 |
| 阈值 | 相对 RMSE ≤ 3e-3、cosine ≥ 0.9999 | 同左 |
| 与报告里记录的数字（Apple M4 / MoltenVK） | 逐个检查点同量级（text.positive 3.7284e-06 → **3.7320e-06**；latent.3 4.9701e-06 → **4.7696e-06**） | 同量级（text.positive 3.6747e-06 → **3.6900e-06**） |
| 设备路径对 CPU 路径 | 最大相对 RMSE **7.99e-6** ✓ | ✓ |
| **改前 / 改后（那条边）** | **逐位相同**（44 个检查点、3 遍，RMSE 0.000e+00；MP4 的 SHA256 也相同） | 同左 |

⇒ **F1 那条边在这台机器、这个画布上没有动数字**（读早了没发生）⇒ **报告里 q8_0 / q4_k 的
数字不需要因为 F1 重量**。**真正让记录失效的是 F3**：`q4_k_tiled.json` 里记的
`shader_sha256` 是 **28d8affc…**（分支尖的 .spv），标 `precise` 后是 **8268d16d…** ⇒
**分块 Q4_K 那一档要重量**（含它的时间与 `mp4_rmse_over_255_vs_cpu`）⇒ **已重量，见本节末**。

**分块 Q4_K 那一档（96×64、9 帧、4 步 —— 唯一会启用分块 kernel 的画布，288 个 token ≥ 16）**
也重量了：设备路径（分块 kernel）**与同权参考 45/45 过**（最大相对 RMSE 2.16e-4，
`decoded_mp4` 的 normalized_rmse 0.017797 ≤ 0.03）⇒ **标了 `precise` 之后数字仍在阈值内**；
设备对 CPU 的 `mp4_rmse_over_255` = **0.015583**（报告里 vulkan 对 cpu 是 0.016538737，
阈值 0.03）⇒ **量级一致**。**改前 / 改后（那条边）依旧逐位相同**（MP4 的 SHA256 相同）。

⇒ **结论收紧**：**F1（那条边）与 F3（`precise`）都没有让报告里的数字失效** —— q8_0 / q4_k 的
tiny 画布与 q4_k 的分块画布，45/45 全过，数字与报告逐个检查点同量级。**要更新的是记录
本身**：`q4_k_tiled.json` 里记的 `shader_sha256`（28d8affc… → **8268d16d…**）已经不是
这份 kernel 了 ⇒ **已就地更新**：哈希改成新的，另加一段 `remeasured`（这台机器上的正确性：
45/45 过、最大相对 RMSE 2.16e-4、`decoded_rmse_over_2` 6.83e-5、`mp4_rmse_over_255_vs_cpu`
**0.015583**、**分块 dispatch 1448 次、四个网格与 M4 那次逐项相同**），并写明**时间**仍是
Apple M4 上量的**旧 kernel**（`precise` 会挡住收缩与重结合 ⇒ kernel 可能变慢）。

**时间也重量了**（2026-12-23，同一台 NVIDIA 机器，与报告同口径：CLI 墙钟，含启动、加载、
生成、编码；每档一遍预热 + 三遍计时、三轮轮换后端顺序；12 步那档一遍）⇒ 写回
`q4_k_tiled.json` 的新段 `measurements_nvidia`：

| 96×64、9 帧、8 线程 | 普通投影（`RUST_GPU_TILED=0`） | 分块 kernel | 设备对 CPU 的像素 RMSE |
| --- | --- | --- | --- |
| 4 步 · cpu | 74.38 s | 75.99 s（分块不用于 CPU ✓） | — |
| 4 步 · auto | 16.06 s | **8.03 s**（1440 次分块） | 0.017065 → **0.016424** |
| 4 步 · vulkan | 87.99 s | 87.92 s（1448 次分块） | 0.017065 → **0.015583** |
| 12 步 · cpu | 95.39 s | 96.23 s | — |
| 12 步 · auto | 46.23 s | **16.86 s**（4320 次分块） | 0.023040 → 0.023472 |
| 12 步 · vulkan | 120.57 s | **96.55 s**（4344 次分块） | 0.023040 → **0.023224** |

⇒ **分块 kernel 在 auto 档快 2×**（那档 VAE 也在设备上），**在 vulkan 档 12 步快 20%**；4 步的
vulkan 档两者持平（墙钟的大半在 CPU 侧的 VAE）。**CPU 路径 before 与 after 逐位相同**
（像素 RMSE 0.000000000、max_abs 0）⇒ 分块 kernel 不碰 CPU 路径。⚠️ 测量时机器上有别人的
作业 ⇒ **墙钟是上界**（负载平均 3.0）。

**跑一次要多少资源**（实测）：源权重 16.34 GiB，GGUF 按格式 4.01（q4_k）… 26.74 GiB（f32），
九种全留 84.10 GiB；宿主内存峰值 **原生 Vulkan 5.35 GiB / 原生 CPU 4.39 GiB**（官方 PyTorch
参考三段 1.46 / 5.69 / 0.53 GiB）；设备侧 arena 常驻 **722 MiB**、静态权重上传 3.31 GB；
共享内存 10 KiB（分块 kernel）/ 16 KiB（基线）。

**产物**（视频、逐次计时、正确性证据、复现命令）在仓库的 `out/wan21/`（gitignore 覆盖，
不入库）。

### 4.69 严格 Vulkan 档把设备的收益吃光了：核对、抽样、CPU 卷积核三处

**症状**：Wan2.1 在严格 Vulkan 档下**比 CPU 档还慢**（87.92 s vs 75.99 s，4 步、96×64、
9 帧、8 线程、Q4_K），而信任设备的 Auto 档只要 8.03 s ⇒ **设备一点收益都没拿到**。

**根因**：`conv_cpu_check_enabled()` 里写着 `|| ComputePolicy::legacy() == Vulkan` ⇒
**严格档强制开着「设备卷积与 CPU 核对」**，而代码注释自己写着「**核对的代价和它核对的那次
卷积相当**」⇒ Wan 的 VAE 解码器有 **230 次卷积** ⇒ 一次生成要核对 230 次（实测 230 次，
每次最多 65 536 个元素 ≈ 一千五百万次 CPU 元素求值）⇒ **墙钟的大半是核对**。这个开关是
#257（Yue2 的 PR）**故意**加的，目标是「a wrong result cannot reach the rollout」。

**第一处改动：核对每种卷积只做一次**（`748efa52`）。设备若卷积算错，每次都会错 ⇒ 按卷积的
身份（输入形状 + 权重形状 + 输出形状 + groups/stride/padding/dilation）记住结论：与 CPU
核一致的**从此信任**，设备一直算错的**从此走 CPU**（原逻辑只回退当前那一次调用）。一次生成
里的核对从 **230 次降到 50 次** ⇒ 严格档 4 步 87.92 s → **21.63 s**，12 步 96.55 s →
**27.70 s**。**解码像素逐位不变**（MP4 的 SHA-256 改前改后相同）。

**第二处改动：抽样规模有界**（`059fd5d3`）。一次核对里每个被抽样的元素都要跑一遍完整卷积
（按输入通道数放大）⇒ 65 536 个样本在千通道的层上就是二十亿次乘加，**比它要核对的那次卷积
还贵** ⇒ 上限改成 **4 096**（装得下的输出仍然逐个穷举）⇒ 4 步 21.63 s → **13.38 s**，
12 步 27.70 s → **18.50 s**。抽多少只决定「散落的错」能被抓到多少；「布局错、步长错、
归约顺序错」这类**系统性的错每个元素都有** ⇒ 一个样本就抓得到，而散落的错本来就不是这个
核对要抓的东西。

**第三处改动：CPU 卷积核内联短 tap 求和**（`b65dcdf7`）。通用卷积核把每个 tap 行都交给
`dot_f32`，而 Wan 解码器的行只有三个元素宽 ⇒ 调用、特性分派和边界检查比那三次乘加还贵。
比向量宽度短的行在 `dot_f32` 的每个实现里都是**顺序求和**（x86 要 8 个、NEON 要 16 个才进
向量路径）⇒ 7 个元素以内改成内联求和 ⇒ **位元相同**（单测 `the_inline_tap_sum_matches_dot_f32_bit_for_bit`
逐位比对）⇒ CPU 档 4 步 **74.1 s → 65.8 s**（同一台机器上两个可执行文件交替跑三轮）。

**合起来的数字**（NVIDIA 机器，96×64、9 帧、4 步 / 12 步、8 线程、Q4_K，两个可执行文件在每轮里
交替 ⇒ 机器负载对两边一样）：

| 档位 | 4 步 · 改前 | 4 步 · 改后 | 12 步 · 改前 | 12 步 · 改后 |
| --- | --- | --- | --- | --- |
| 严格 Vulkan | 85.95 s | **8.75 s**（9.8×） | 91.32 s | **21.15 s**（4.3×） |
| Auto | 7.79 s | 7.81 s（没有核对，不受影响） | 17.44 s | 16.77 s |
| CPU | 77.08 s | **66.41 s**（1.16×） | 98.42 s | **86.78 s**（1.13×） |

**六对 MP4 的 SHA-256 改前改后全部逐位相同** ⇒ 三处改动都不动数字。**严格档现在比 CPU 档
快 7.6 倍**（4 步：8.75 s vs 66.41 s；改前是 0.90 倍，即比 CPU 还慢）。

**门禁**：**全量 lib 测试**（2 515 passed / 19 个既有失败）+ 44 个 Vulkan 测试（**串行**）
在 **main 与本分支之间**跑了两遍 ⇒ **失败集合逐项一致**（那 19 个是既有的失败，两边相同）；
卷积相关单测 69 passed / 7 ignored；`cargo fmt --check`、`scripts/todo_audit.py --check`、
报告自检 `tools/oracle/wan21/test_reports.py` 都通过。（第一遍「改前」被 OOM SIGKILL 杀掉 ⇒
机器空了以后重跑了一遍才作数。）

**承诺的范围（要说清楚）**：核对原本的承诺是 #290 的 Iris PR 写的「**a wrong result cannot
reach the rollout**」（每次调用都核对）⇒ 现在是「**每种卷积都被核对过一次**」：设备若在某个
形状上算错（布局、寻址、规约顺序这类**与数据无关**的错）⇒ 第一次遇到就抓住 ⇒ 错的结果到不了
产出 ✓；设备若**只对某些数据**错 ⇒ 第一次那个形状可能没抓到 ⇒ 这条承诺变弱了。想要「每次
调用都核对」的话用 `--compute auto`（信任设备，无核对）。

**记录**：`q4_k_tiled.json` 新增一段 `gpu_efficiency`（改前/改后的逐次秒数、核对次数 230 → 50、
抽样上限 65 536 → 4 096、阶段剖析：CPU 档的 VAE 64.37 s 里卷积核占 41.42 s，而设备上 VAE 只要
0.96 s ⇒ 差 67 倍）＋ 报告自检里一条新测试。**分支**：`perf/wan21-gpu-efficiency`。

### 4.70 默认档（832×480 / 81 帧 / 50 步）跑得通，但 50 步要 10.6 小时

之前 §4.68 那一轮的所有 Wan 数字都在 96×64 / 9 帧那档 ⇒ **默认档从来没有端到端的证据**。
这一节把默认档在 NVIDIA 机器上探了一遍。

**它跑得通**：设备注意力分块、投影在设备上，**峰值 RSS 13.1 GiB**，不 OOM；成片
832×480 / 16 fps / 81 帧正常（ffmpeg 解码无错）。实测（832×480、Q4_K、CFG 5、**1 步**）：

| 画布 | latent 帧 | token | 文本编码 | DiT | VAE | 墙钟 | 峰值 RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 帧 | 3 | 4 680 | 9.41 s | 68.56 s | 54.01 s | 132.84 s | 12.7 GiB |
| 21 帧 | 7 | 10 920 | 1.92 s | 146.31 s | 120.07 s | 269.31 s | 12.8 GiB |
| **81 帧（默认）** | 21 | **32 760** | 1.84 s | **755.83 s** | 464.34 s | **1 223.46 s** | 13.1 GiB |

⇒ **50 步约 10.6 小时**（50 × 755.83 s 的 DiT + 464.34 s 的 VAE 解码）。⚠️ 这是**外推**：
DiT 的每步耗时**比 token 数增长得更快**（4 680 → 10 920 → 32 760 个 token 对应
68.56 → 146.31 → 755.83 s，指数约 1.38）⇒ 实际可能更长。

**线程数无关**（8 / 16 / 20 线程差 <2%）⇒ 投影与注意力都在设备上，CPU 只剩归一化、采样器和
布局；**strict Vulkan 比 auto 慢 2%**（274.86 s vs 269.31 s，21 帧那档）。

**最大的杠杆是采样器**：cond 分支与 uncond 分支**串行跑成两次完整前向**（每步两个 30 层的
前向，`src/models/diffusion/wan21/dit.rs` 的 `Run::predict`）⇒ 批成一次（batch 维）能接近
**2×** ⇒ 默认档从 10.6 小时降到 6 小时上下。**TODO-141** 记了这一条（含共享层能不能吃
batch 维、门禁怎么走）。

**那一次 50 步跑完了**（2026-12-23 15:32 → 2026-12-24 02:07）：墙钟 **10:35:41**、峰值
RSS **13.1 GiB**、成片 832×480 / 16 fps / 81 帧（ffmpeg 解码无错）⇒ **外推误差 0.22%**
（外推算法没改，事后核对上了）。九个抽样帧的亮度均值 120.5～122.9、标准差 45.0～49.3
（不是平场）、相邻抽样帧的平均绝对差 10.0～14.3（动作连续）⇒ **数值健康**。

**但默认档与同权参考的逐检查点比对在 CPU 上不可行**：参考是官方 Wan 的 PyTorch CPU 路径，
32 760 个 token 的注意力是 O(n²) ⇒ 那个规模下参考要按周计 ⇒ 默认档只能做**数值健康检查**
（已做）+ 小画布上的逐检查点比对（报告里已有）⇒ **TODO-142 的口径因此改了**（见那里）。

**记录**：`q4_k_tiled.json` 新段 `default_canvas`（六次运行的逐段秒数、外推与它的算法、
注意事项）＋ 报告自检里一条新测试（外推必须由实测那一步推出来）；`docs/develop/WAN21.md`
一节；产物 `out/wan21/default-res/`（两次成片 + `timings.json`）。

### 4.71 默认档的正确性证据：参考改跑 GPU，45/45 个检查点过

§4.70 那一节把默认档（832×480 / 81 帧 / 50 步）**跑通**了（10:35:41、13.1 GiB 成片正常），
剩下的缺口是**与同权参考的逐检查点比对**。这一节把它补上。

**先说清楚为什么原来做不了**：默认档的 token 是 **32 760**（96×64 那档是 72）⇒ 注意力是
O(n²) ⇒ 官方 Wan 的 PyTorch **CPU** 参考在那个规模下要按周计 ⇒ 当时打算把空间降到
96×64（504 个 token）再比。

**但参考不必跑在 CPU 上** ⇒ `tools/oracle/wan21/reference.py` 加了 **`--device cuda`**
（默认仍是 cpu ⇒ 报告契约不动）：同一个官方类、同一个 pinned 提交，只是放到 GPU 上；噪声
仍在 CPU 上用同一个种子生成 ⇒ 两个设备从**同一个 latent** 出发。**CPU 路径零影响**：用改
过的脚本重跑 16×16 那份 fixture，**40 个检查点文件逐位相同**。

⇒ 默认档的参考在 GPU 上只花 **8 分钟**（4 步 DiT）+ 8 分钟（81 帧 VAE 解码）⇒ **不用换画布**。

**口径**：参考用**同一份 Q4_K GGUF**（`--gguf`，与报告里的小画布同口径：text 段在 CPU 上跑、
DiT 与 VAE 在 GPU 上跑）⇒ 候选侧是本仓库的 CLI（`--features parity-trace`），**噪声用参考写的
那个文件**（`--noise`）⇒ 两边逐位相同。

**结果（832×480、81 帧、4 步、CFG 5、UniPC、seed 42）**：**45/45 个检查点过**，
`first_outside_threshold` 为空。

| 检查点 | 相对 RMSE | cosine |
| --- | --- | --- |
| `noise` | **逐位相同** | — |
| `patch`（第 1 步） | **0.0（逐位）** | 1.0 |
| `text.positive` | 3.69e-6 | 0.99999999999 |
| `block0` | 8.20e-6 | 0.99999999997 |
| `flow.3` | 5.46e-4 | 0.99999987 |
| `latent.3` | 7.27e-4 | 0.99999980 |
| `decoded` | 8.48e-4 | 0.99999974（`normalized_rmse` 1.85e-4） |
| 成片 | 8.20e-3 | 0.99996644（`normalized_rmse` 5.42e-3，阈值 0.03） |

⇒ `text.positive` 的 **3.69e-6** 与报告里 96×64 那档记的 **3.6900e-06 完全一致** ⇒ 同一套
数值路径。阈值：相对 RMSE ≤ 3e-3、cosine ≥ 0.9999（成片按 `normalized_rmse` ≤ 0.03）。

**第一次比对为什么差得多**：那次参考用的是官方 **BF16** 权重而候选用 **Q4_K** ⇒
`text.positive` 就差 **15.5%**（范数几乎相同、方向不同）⇒ 那是**量化差**不是缺陷：那一遍
`noise`、`patch`、`sigmas`、`timesteps` 都**逐位相同** ⇒ 形状、权重布局、采样器都对。
异权重的成片相对 RMSE 0.0738、cosine 0.9973 ⇒ **画面是同一个**：同一只红风筝、同一片蓝天、
同一根细线拉到右下，只是轮廓柔化程度不同（逐帧相对 RMSE 中位 0.0706）。

**候选侧的代价**：4 步 4287.22 s、峰值 RSS 13.2 GiB；50 步那一次是 10:35:41（§4.70）。

**记录**：`q4_k_tiled.json` 新段 `default_canvas_validation`（45/45 的逐项数字、异权重那一遍
的数字与归因、口径说明）＋ 报告自检里一条新测试（阈值按 `compare.py` 的实际口径：解码像素
用 normalized、逐检查点用相对 RMSE、成片用 0.03）。**TODO-142 结案**（这条从路线图移出）。

### 4.72 TODO-124 在 Lavapipe 上验证 Aion 的设备 KV 缓存

#405 把注意力调度提取到 `Qwen3Ops::record_cached_attention`。已有的 gated 测试直接录制
命令，用普通 kernel 的输出作对照。Aion 通过 `CachedAttention::forward` 管理持久缓存和
同位置重试，`gate` 和 `partials` 都为 `None`，需要独立的数值参考。

[基线 b8f0d40f 的 Vulkan 作业](https://github.com/Liyulingyue/rust-model-inference/actions/runs/52111221982/job/161134452754)
中，忽略原因含 `requires a Vulkan device` 的测试有 183 条（另有 1 条仅在 aarch64 编译）。
按完整测试名对照全量套件的 ignored 清单和各步实际运行记录，31 条已执行，152 条未执行。
其中忽略原因恰好等于这句话的 130 条里，25 条已执行，105 条未执行。

`Aion and KV cache regressions on Lavapipe` 串行点名四条无需外部权重的测试，并核对通过数，防止
改名后筛选落空。除 Aion 外还检查 Qwen3 在 prefill 和 decode 之间保持 F32 KV 精度、
外置 KV 的分层末槽写入和重置、分块注意力在录制前拒绝越界。需要真实权重、硬件特性、
Auto 选中 GPU 或测量性能的用例保留手动运行。

Aion 用例覆盖 2:1 和模型实际的 3:1 分组。前 28 行分块写入，在位置 10 重放同一批次，
再连续解码 8 次。窗口为 3 时，7 个槽在位置 28 和 35 回绕。全注意力在第 33 行跨过
着色器的 32 键分块边界。每次正式写入都检查 Vulkan 提交数增加。参考值按 F16 或 F32
存储精度取 K/V，用 F64 计算注意力，逐行、逐头检查全部 128 维，绝对误差须小于 `2e-5`。

在有 Vulkan 设备的机器上可单独运行 Aion 用例。

```sh
cargo test --locked --features vulkan --lib -- --ignored --exact --test-threads=1 \
  models::aion::model::tests::device_cache_preserves_causality_and_grouped_heads_across_wraps
```

### 4.73 Dory 的提示要按完整 token 序列核对（TODO-054）

`What color is the sky?` 的旧 CLI 提示有 15 个 token，旧 HTTP 提示有 19 个。
官方 Q5_K_M 模板保留空 system 轮，默认开启 thinking。开启和关闭均为 22 个 token，
最后两个 ID 分别为 `[12, 1010]` 和 `[12, 13]`。旧 HTTP 关闭思考时，前 8 个贪心
token 恰好与参考相同，但首步 logits 的相对 L2 误差为 0.5051。仅检查长度或输出文本
都会漏掉偏差。

CLI 和 HTTP 现在共用模型模板，省略的开关交给模板决定。Dory 本身不提供 JEV，这里的
JEV 判定是本仓库的兼容改造；JEV 保留其标签评分前缀，
设备路径提示等到确定评分器和架构后再发。判断实际执行后端用 `RMI_COMPUTE_TRACE=1`。
详见[逐层对拍和复现步骤](../../tools/oracle/dory/chat-validation.md)与[用法](../usage/dory.md)。

### 4.74 去噪一步的时间分布：注意力慢 2.5 倍是因为每批只提交了 36 个 workgroup

**背景**：TODO-151 记着默认档比官方 PyTorch CUDA 慢一个量级（16.2×），但**没有拆解** ⇒
这一节先把一步拆开，再把拆出来的两处（都能**逐位不变**地改）改掉。

**拆解**（`RMI_WAN_STEP_TIME=1`，新增的开关；默认档 832×480 / 81 帧 / 60 个 block 的一步）：

| 去噪一步 | 时间 | 占一步 |
| --- | ---: | ---: |
| 自注意力 | 375.06 s | 50% |
| 投影 | 335.00 s | 44% |
| 交叉注意力 | 18.64 s | 2.5% |
| 主机侧（归一化、RoPE、采样器、布局） | 2.60 s | 0.4% |

（合计 731.3 s，与实测的 DiT 755.83 s 对得上。）

**第一处：注意力的提交粒度**。Wan 的注意力按 **128 个 query token 一批**提交
（`AttentionRuntime` 的 arena 容量就是 `tokens.min(128) * DIM`）⇒ 一批只有
**36 个 workgroup**（`ceil(128/48) = 3` 个 query 组 × 12 个头）⇒ 设备有 48 个多处理器，
只用上 36 个，而且每个多处理器只有 1 个 block（kernel 的 workgroup 是 6 个 warp，共
47 872 B 共享内存 ⇒ 装不下第二个 block）⇒ **12.5% 的占用**。
`src/vulkan/wan_bench.rs`（新增的 bench）把这条量了出来：默认档那套形状（32 760 query ×
12 头 × 128 维）的一次注意力，**128 token 一批要 6.03 s，256 → 3.17 s，512 → 3.08 s，
1 024 → 2.27 s，4 096 → 2.16 s** ⇒ **不是 kernel 慢，是提交得太碎**。
把批次改成 **4 224 个 token**（88 个 query 组 × 12 个头 = **1 056 个 workgroup**，
而设备一次跑 96 个 ⇒ 十一整波）⇒ 21 帧 / 1 步的自注意力 **36.74 s → 13.09 s（2.8×）**。
这是**提交粒度**，每个 query 的计算没有变 ⇒ **成片逐位不变**（96×64 / 9 帧 / 4 步严格
Vulkan 档仍是 `cb8134e4f8ec7170`，21 帧 / 1 步仍是 `da3f9fe54d7100c1`）。
（批次的大小是量出来的，不是猜的：bench 量到 128 token 6.04 s、256 3.16 s、512 3.07 s、
1 024 2.26 s、1 056 2.23 s、2 112 2.29 s、**4 224 2.13 s**、8 448 2.15 s。）

**第二处：FFN 的 GELU 在主机侧单线程跑**。把投影再拆一层（临时插桩，已回滚）发现：
**GELU 44.12 s**，而整条投影链的设备时间只有 46 s ⇒ **主机侧比设备还多**。原因是
`gelu_inplace` 的 AVX2 路径把 `tanh` 逐元素交给 libm（`value.tanh()`），默认档上
FFN 的中间量是 **50 亿个元素**（32 760 token × 8 960）⇒ 单线程 8.8 ns/元素。
改成按线程池切分（每个元素仍然走同一个 `gelu_inplace` ⇒ **同一条 tanh、同一个顺序、
同样的位元**）⇒ **44.12 s → 12.35 s**（8 线程），投影整体 **95.66 s → 55.37 s**。

**合起来的数**（默认档 832×480 / 81 帧 / 1 步）：

| 去噪一步 | 改前 | 改后 | 加速 |
| --- | ---: | ---: | ---: |
| 自注意力 | 375.08 s | **137.90 s** | **2.72×** |
| 投影 | 331.93 s | **200.57 s** | 1.66× |
| 交叉注意力 | 18.36 s | **6.81 s** | 2.7× |
| 主机侧 | 2.65 s | 2.48 s | — |
| **一步合计** | **728.02 s** | **347.76 s** | **2.09×** |

（默认档这一对是**两个可执行文件各跑一遍**：改前的墙钟 1 218.13 s，改后 835.02 s ⇒
**墙钟 1.46×**；墙钟里还有 VAE 解码与编码，那部分没动。两个成片的 SHA-256 都是
**`35a27e528802f9a6`** ⇒ **同一个文件**。投影那一项在机器有别的作业时会在 190-200 s
之间动，别的三项不动。）

（21 帧 / 1 步，三轮交替取中位数，六个成片的 SHA-256 全是 `da3f9fe54d7100c1`）：

| | 墙钟 | 自注意力 | 投影 |
| --- | ---: | ---: | ---: |
| 改前 | 268.11 s | 36.74 s | 95.66 s |
| 改后 | **208.23 s** | **13.09 s** | **56.07 s** |

⇒ 按 50 步端到端外推：**10 h 36 min → 约 5.2 h**。

**顺带查到的一件事：投影的行批次大小会改数字**。把 executor 的行批次从 128 改成
1 024，投影从 33.61 s 降到 25.87 s（-23%），**但成片的 SHA-256 变了**
（`da3f9fe54d7100c1` → `66770b624b1b597c`）。逐层对拍（对每一层投影的输出做校验和）
定位到：**F32 的两个投影（patch embedding 与 head）按「这一批有多少行」选 kernel**
—— ≤ 32 行走 `float_matmul_small`（把输入维**按树归约**），更多行走
`float_matmul_tiled`（**按顺序累加**）⇒ 两个 kernel 的最后几位不同 ⇒ 128 行那批的
**尾巴 16 行**走了树归约，1 024 行那批的**尾巴 144 行**走了顺序累加 ⇒ 数字不同。
⇒ **先不改**：改了要重建成片哈希基线，收益只有 5% 左右。⚠️ 但这是共享层的一个真问题
（同一个投影换个批次大小就换答案），已单独立 TODO。

**记录**：新增 `src/vulkan/wan_bench.rs`（三个 bench：注意力按批次的耗时、投影按形状与
批次的耗时、以及「投影的批次大小不改数字」的对拍）；`docs/usage/wan21.md` 记
`RMI_WAN_STEP_TIME=1`；报告 `tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas`
段更新 `step_split`；TODO-151 记这一轮的结论与剩下的路线。
### 4.75 默认档的墙钟从 1 218 s 到 572 s：三处主机侧拷贝与一处卷积 kernel

**背景**：§4.74 把去噪一步拆开，发现两处能**逐位不变**地改的地方（注意力的提交粒度、
FFN 的 GELU 在主机侧单线程跑）。这一轮接着那条线往下走：把剩下的时间拆到**每一遍
内存拷贝**与**每一个 kernel**，找出还有哪些是「同一份数据被搬了好几遍」或
「一个 kernel 自己跟自己过不去」。

**结论先说**：默认档（832×480 / 81 帧 / 1 步）的墙钟 **1 218.13 s → 572.49 s
（2.13×）**，成片的 SHA-256 **一直是 `35a27e528802f9a6`** ⇒ **同一个文件**。
按 50 步端到端外推：**10 h 36 min → 约 3.8 h**（相对官方 PyTorch CUDA 的 43 min：
从慢 ~15× 到慢 ~5×）。

| 去噪一步 | 分支起点 | 分支终点 |
| --- | ---: | ---: |
| 自注意力 | 375.06 s | **137.84 s** |
| 投影 | 335.00 s | **119.09 s** |
| 交叉注意力 | 18.64 s | **6.80 s** |
| 主机侧 | 2.60 s | **1.93 s** |
| **一步合计** | **728.02 s** | **265.66 s** |
| VAE 解码 81 帧 | 490 s 上下 | **289.76 s** |
| **墙钟** | **1 218.13 s** | **572.49 s** |

---

**第一处：解码器的主机侧在单线程上跑。** VAE 解码器把归一化、快捷连接的拷贝、
残差相加、两次上采样的搬移都放在一个线程上：归一化要对每个像素的 16 个通道求平方和，
而 FFN 中间量那样的大张量有上亿个元素。**求和的顺序是通道序** ⇒ 线程取**像素**而不是
通道 ⇒ 每个像素的和不变、每一位不变。归一化改成**写进一个新张量**（于是快捷连接的输入与
残差的加数**就是输入本身**，两边都不需要它的拷贝）。⇒ **21 帧口径的解码 120.67 s → 101.14 s**。

**第二处：投影的输出过了三遍内存。** 设备算出来的数先落在 executor 的 staging 缓冲里，
再落在那一批自己的向量里，最后落在模型的累加器里 ⇒ 一步 310 GB 的拷贝；而且**每次调用
都把这些向量丢掉** ⇒ 超过 32 MiB 的向量还给系统（glibc 的 mmap 阈值上限就是 32 MiB）⇒
下一个同样的向量又要**一页一页地重新缺页**。⇒ executor 改成**直接把设备的结果写进调用方的
缓冲区**，模型那侧改成**一直用同一批缓冲区**（Wan 的 DiT 加了一个 `Buffers`，投影写进去、
归一化写进去、注意力写进去）。共享层为此多了两个入口：`Linear::forward_group_into`
（写进调用方的缓冲区）与 `LinearExecutor::run_group_into`（**按引用**收缓冲区）。
**旧的那个入口一个字没改**：`LinearExecutor::run_group` 的签名与改动前逐字相同，
那十五个直接调用它的模型文件也一行没动 —— 按引用的那个只有 Wan 用得上（它要留住
缓冲区），别的模型要的是「把缓冲区交给你，写完我不用了」，那正是旧入口的语义。
另外，投影每次都要检查输入与输出有没有 NaN 与无穷大，那是**一个元素一个元素**比的 ⇒
改成**硬件的比较**（一个值的模小于无穷大就是有限的，与标量那条路同一个答案）⇒ 四个值一次。
⇒ **21 帧口径的投影 51.25 s → 35.75 s**，默认档 **175.23 s → 118.81 s**。

**第三处：解码器的卷积 kernel 自己跟自己过不去。** 原来每个 lane 拿一个输出通道与 32 个
输出 token，输入是**一个元素一个元素地聚**出来的 ⇒ 每个元素的地址要**四次整数除法**，
而下一批的每个元素又要把这四次除法再付一遍。⇒ 改成**每个 lane 拿 4 个输出通道与 8 个
输出 token**（于是它读的激活被用 4 次、读的权重被用 8 次 ⇒ **每次乘加的共享内存流量降到
四分之一**）；tile 改成**token 挨在一起**（lane 用两次向量读读完 8 个 token，而不是 32 次
标量读）；输入改成**按顺序读**（lane 取同一个元素的连续 token ⇒ 读的就是输入的顺序）；
聚的除法改成**每个 chunk 付一次**（lane 的 token 不变，kernel 的偏移带着走）。
⇒ 解码器最大的那个卷积的**每秒乘加从 0.84 tera 到 1.97 tera**，
**21 帧口径的解码 105.85 s → 76.04 s**，默认档的 VAE 解码 **390.91 s → 289.76 s**。

**第四条路（走不通，记下来）**：把卷积的**权重也提进寄存器**，或者把 tile 再加一层
（每个 lane 8 个通道），都试过：8 个通道要 64 个累加器 ⇒ 寄存器压力把占用打下来 ⇒
**反而慢 1.5 倍**。共享内存的用量也卡着：双缓冲（把下一批的取数与这一批的乘法叠起来）
要多 4.4 KiB，占用从 11 个 block 掉到 7 个 ⇒ **更慢**。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`src/vulkan/wan_bench.rs` 新增的 `wan_vae_convolutions` bench 量的是每个卷积的
形状与每秒乘加；共享层**多了** `LinearExecutor::run_group_into`（按引用收缓冲区）
与 `Linear::forward_group_into`，而**旧的那两个入口的签名一个字没改** ⇒
直接调用 `run_group` 的那十五个模型文件一行没动（**行为不变**：缓冲区的内容与之前一样）。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/usage/wan21.md` 记
`RMI_WAN_STEP_TIME=1` 的分段（现在还多一行 GELU）；报告
`tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas` 段更新 `step_split`
（每一段改动的数都在 `stages` 里）。

### 4.76 默认档的墙钟从 572 s 到 419 s：注意力的取数、设备的扫描、激活的 tanh 与解码器的拼接

**背景**：§4.75 把默认档（832×480 / 81 帧 / 1 步）的墙钟从 1 218.13 s 降到 572.49 s，
留下四块大的：**自注意力 137.84 s、投影 119.09 s、VAE 解码 289.76 s、GELU 44.42 s**。
这一节是紧接着的一轮，四处改动，**成片逐位不变**。

**结论先说**：默认档的墙钟 **572.49 s → 396.73 s（1.44×）**，VAE 解码
**289.76 s → 175.30 s**，GELU **44.42 s → 23.61 s**，自注意力 **137.84 s → 97.17 s**。
成片的 SHA-256 **一直是 `35a27e528802f9a6`** ⇒ **同一个文件**。

| 去噪一步 / 整步 | §4.75 之后 | 这一轮之后 |
| --- | ---: | ---: |
| 自注意力 | 137.84 s | **97.17 s** |
| 投影 | 119.09 s | 99.02 s |
| 交叉注意力 | 6.80 s | 6.47 s |
| 主机侧 | 1.93 s | 1.95 s |
| GELU | 44.42 s | **23.61 s** |
| **一步合计** | **265.66 s** | **228.22 s** |
| VAE 解码 81 帧 | 289.76 s | **175.30 s** |
| **墙钟** | **572.49 s** | **396.73 s** |

（按 50 步端到端外推：**约 3.8 h → 约 3.2 h**；相对官方 PyTorch CUDA 的 43 min，
从慢 ~5× 到慢 ~4.5×。）

---

**第一处：注意力的 key 是**一个元素一个元素**取进共享内存的。** kernel 原来让一个线程取
一个 key 的四个连续维度，但**那四个维度是分四次读的**，而且那个循环的形状编译器展不开。
⇒ 改成**和 value 一样**：一个线程取一个 key 的四个连续维度 ⇒ lane 顺着内存的次序走完
一个 key 的那一行，循环的形状与取 value 的那个一样；共享内存里的 key **每 128 维留一个
空位**，于是写的时候摊到不同的 bank 上而不是挤在一个；**query 也按向量放**、**score 在乘
value 的时候按向量读** ⇒ 内层循环一次读四个。
⇒ 默认档的自注意力 **137.84 s → 97.17 s**，21 帧口径 **13.22 s → 9.78 s**，
bench 上 4 224 token 的那一档 **2.133 s → 1.454 s**。
⚠️ **归约顺序没动**（还是按维度序累加），所以是逐位不变的。

**第二处：设备的结果是一个元素一个元素扫的。** 每个注意力与卷积的结果在用之前都要查
有没有非有限值，而那个查是逐元素比的 ⇒ 默认档上解码器要查几十亿个数。
⇒ 改用**硬件的比较**（一个值的模小于无穷大就是有限的，与标量那条路同一个答案），
四个值一次。**解码器中间块的注意力**原来每次调用都跟**整个** CPU 注意力对拍，而那个
参考本身就是一次对全部 key 的注意力 ⇒ 六千个 token 上它比设备的半秒还贵 ⇒ **过了
一百万次乘加以后只查三行**（和 DiT 查自己的注意力一个办法：设备要么整块 token 错、
要么整块头错，所以任何一行都能看出来）。
⇒ 默认档的 VAE 解码 **289.76 s → 235.92 s**。

**第三处：激活的 tanh 是逐元素调库的。** FFN 的 GELU 是去噪一步里唯一留在主机侧的部分，
而它是**每个元素一次 `tanhf` 调用**：默认档上 FFN 的中间量是**一百七十亿个元素**，
那些调用比整条投影链的设备时间还多。**调用不是算术，是调用本身和它旁边的分支。**
⇒ 改成**四个值一次**跑平台自己的 tanh kernel：kernel 就是库的那个（同样的归约、同样的
多项式、同样的乘加合并，顺序与平台编译器产出的一致），归约与收尾的分支变成**掩码**，
每个 lane 走自己的参数要的那条路；**向量路不走的那些 lane**（非有限的、太小的、
需要 23 以上二进制幂的）走标量路，数字一样。
⇒ **每一位都是库返回的那一位**：kernel 是平台的，乘加也是平台的，而 x86 上那个库
**没有**这些乘加、最后几位不同 ⇒ 所以 x86 那条路仍然用库自己的调用。
⇒ 默认档的 GELU **44.42 s → 23.61 s**，21 帧口径 **11.00 s → 7.13 s**。

**第四处：解码器拼出来的张量每次都重新要一块新内存。** 卷积把「它要回头看的那些帧」与
「它要看的那一帧」放在**一个**张量里，而它每个卷积都拼一次 ⇒ 21 帧口径下拼了 232 次。
那个张量是解码器最大的一个（最宽的卷积要九百兆字节），而它每次都被重新要一遍 ⇒
**缓冲还给系统，下一个又要一页一页地重新缺页**。
⇒ 解码器**整趟解码共用一块缓冲**（§4.75 已经把主机侧的线程化做过一遍，这次是缓冲）。
**字节还是那些字节、还在那些位置**：历史占卷积回头看的那几帧、当前帧占剩下的，
历史照旧变成拼好张量的尾巴。
⇒ 21 帧口径的解码 **58.87 s → 48.46 s**，默认档 **235.92 s → 175.30 s**。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`src/ops/math/tanh_exact.rs` 新增两个测试（kernel 与库逐位相同、向量与标量逐位相同，
样本二十六万个值，含库 kernel 分段的每一个边界）。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/usage/wan21.md` 记
`RMI_WAN_STEP_TIME=1` 的分段；报告 `tools/oracle/wan21/q4_k_tiled.json` 的
`default_canvas` 段更新 `step_split`。

### 4.77 默认档的墙钟从 397 s 到 363 s：投影的批次与主机与设备之间的拷贝

**背景**：§4.76 之后默认档（832×480 / 81 帧 / 1 步）的墙钟是 396.73 s，去噪一步
228.22 s。这一节是两处**不是算术**的等待。

**结论先说**：默认档的墙钟 **396.73 s → 363.06 s**，去噪一步 **228.22 s → 210.95 s**，
VAE 解码 **175.30 s → 156.73 s**，投影 **91.16 s → 84.03 s**。成片的 SHA-256
**一直是 `35a27e528802f9a6`** ⇒ **同一个文件**。

| 去噪一步 / 整步 | §4.76 之后 | 这一轮之后 |
| --- | ---: | ---: |
| 自注意力 | 97.17 s | 97.29 s |
| 投影 | 99.02 s | **84.03 s** |
| 交叉注意力 | 6.47 s | 5.91 s |
| 主机侧 | 1.95 s | 2.07 s |
| GELU | 23.61 s | **21.65 s** |
| **一步合计** | **228.22 s** | **210.95 s** |
| VAE 解码 81 帧 | 175.30 s | **156.73 s** |
| **墙钟** | **396.73 s** | **363.06 s** |

---

**第一处：打包投影只带一千零二十四行。** bench 量的是 Wan 那些形状的 Q4_K 投影：
一千零二十四行时 **1.5 tera MAC/s**，四千行时 **1.8**，而每一趟的来回也随行数变少。
⇒ 打包投影的行批次改成 **4 096**：默认档的投影 **99.02 s → 91.16 s**。
**打包 kernel 对任何批次给同样的数**（bench 逐位对拍过）⇒ 这一处**只改时间不改成片**。

**第二处：主机与设备之间的拷贝跑在一个线程上。** arena 在统一内存的设备上是主机可见的，
所以设备算出来的每个数都是主机拷过去的，而拷贝就是一次内存搬：一个线程每秒搬约
**4 GB**，十六个线程搬约 **20 GB**。解码器的卷积在默认档上产出几十亿个数，
那些拷贝占了解码的一成多。⇒ **拷贝用主机的线程做**（`src/vulkan/ops.rs` 的
`copy_bytes` / `copy_f32_into`）：**字节还是那些字节、还在那些位置**，线程只是把活分开。
⇒ 21 帧口径的解码 **48.48 s → 42.48 s**（读回 **7.68 s → 1.57 s**，
写进设备 **2.80 s → 1.25 s**），默认档 **175.30 s → 156.73 s**。

**第三处（很小）：投影 kernel 把权重复用得少了。** 一个 lane 在归约的一步上读的权重
对它手里的每个 token 都一样 ⇒ 读一次、留在寄存器里，而不是每个 token 读一次。
**归约顺序不动** ⇒ 逐位相同。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`cargo test --features vulkan --lib` **2 660 过 / 6 失败**，失败集合与改动前**逐项一致**
（z_image ×2、gemma4 asr、yue2 nar noise、attention_value、nemotron_h ssm_scan）。

**另外记下的一件事（不是改动，是用法）**：默认档上**主机侧的那几段是设备闲着的**，
所以给模型的线程数比语言模型解码那一档**多**更好：本机（20 核）上 `--threads 16` 比
`--threads 8` 让 21 帧口径的一步从 **42.9 s 降到 38.4 s**（GELU **6.68 s → 3.47 s**、
投影里的归一化与 RoPE 也快了一截），默认档的墙钟 **363.06 s → 355.01 s**，成片不变。
CLI 的 `--threads` 默认值是 8（`DEFAULT_THREAD_CAP`，那是按语言模型解码的曲线定的），
要吃满这台机器得自己传 `--threads`。**这是用法，不是改动**：线程策略是仓库里
一条单独的规矩（`docs/develop/TODO.md` 记着它该怎么定），视频路径要不要另定一个
线程数，是**另一个决定**。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/usage/wan21.md` 记
`RMI_WAN_STEP_TIME=1` 的分段与线程数；报告 `tools/oracle/wan21/q4_k_tiled.json` 的
`default_canvas` 段更新 `step_split`。

### 4.78 默认档的墙钟从 363 s 到 337 s：解码器的指数与它缺的那几十 GB 页

**背景**：§4.77 之后默认档（832×480 / 81 帧 / 1 步）的墙钟是 **363.06 s**，
VAE 解码 **156.73 s**。这一节是解码器**主机侧**的两处开销。

**结论先说**：默认档的墙钟 **363.06 s → 347.46 s**（指数）→ **336.89 s**（缓冲池），
VAE 解码 **156.73 s → 140.25 s → 129.66 s**。成片的 SHA-256 **一直是
`35a27e528802f9a6`** ⇒ **同一个文件**。

| 默认档 / 81 帧 / 1 步 | §4.77 之后 | 指数之后 | 缓冲池之后 |
| --- | ---: | ---: | ---: |
| VAE 解码 | 156.73 s | **140.25 s** | **129.66 s** |
| **墙钟** | **363.06 s** | **347.46 s** | **336.89 s** |

---

**第一处：归一化里的指数逐元素调库。** 解码器的归一化要算 `silu` 与 `exp`，那是
**几十亿个元素**，逐元素调 libm 的 `expf` 比整条卷积链还贵 ⇒ 改成**四个值一次**跑
**平台自己的** `expf` kernel（`src/ops/math/exp_exact.rs`：同样的归约、同样的多项式、
同样的乘加合并，分支变成掩码）⇒ **每一位都是库返回的那一位** ⇒ 21 帧口径的归一化
**2.25 s → 1.70 s**、解码 **38.93 s → 37.87 s**，默认档的 VAE 解码
**156.73 s → 140.25 s**。**逐位相同**。

**第二处：解码器的张量每次都要重新缺页。** 探针量出 21 帧口径的解码**分配了 54.7 GB**
的缓冲 ⇒ 分配器把大于 32 MiB 的块还给系统 ⇒ 下一次用同一块缓冲时**一页一页重新缺页**
⇒ 缺页的速度约 **3.1 GB/s**（`/tmp` 下量到的填充速度）⇒ 五十多 GB 的页就是**十几秒**，
比卷积本身还贵。
⇒ **先用零改动的办法验证**：只给 glibc 调阈值（`MALLOC_MMAP_THRESHOLD_=1G`），
21 帧口径的解码 **37.87 s → 34.91 s**，**成片不变** ⇒ 确认是页的成本。
⇒ **再用仓库里的办法做掉**：解码器的张量**走一个缓冲池**（`take_buffer` / `give_buffer`，
预算取 4 GiB 与机器内存的八分之一里小的那个，FIFO 淘汰），卷积改成写进调用方自己的
缓冲（`conv3d_with_options_into`）⇒ 分配量 **54.7 GB → 0** ⇒ 21 帧口径的解码
**37.87 s → 35.01 s**，默认档的 VAE 解码 **140.25 s → 129.66 s**、墙钟
**347.46 s → 336.89 s**。**每个值在读之前都被写满** ⇒ **逐位相同**。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`cargo test --features vulkan --lib` **2 661 过 / 6 失败**，失败集合与改动前**逐项一致**
（z_image ×2、gemma4 asr、yue2 nar noise、attention_value、nemotron_h ssm_scan）。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/develop/WAN21.md` 记解码器这一段；
报告 `tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas` 段更新 `step_split`。

### 4.79 默认档的墙钟从 337 s 到 305 s：FFN 的中间量留在设备上

**背景**：§4.78 之后默认档（832×480 / 81 帧 / 1 步）的墙钟是 **336.89 s**，去噪一步
**190.08 s**，其中**投影 84.66 s**、**主机侧的 GELU 22.30 s**。这一节是 FFN 那条链。

**结论先说**：默认档的墙钟 **336.89 s → 305.06 s**，去噪一步 **190.08 s → 158.75 s**，
投影 **84.66 s → 53.54 s**，**主机侧的 GELU 22.30 s → 0**。成片的 SHA-256 **一直是
`35a27e528802f9a6`** ⇒ **同一个文件**。

| 默认档 / 81 帧 / 1 步 | §4.78 之后 | 这一轮之后 |
| --- | ---: | ---: |
| 自注意力 | 97.29 s | 97.01 s |
| 投影 | 84.66 s | **53.54 s** |
| 交叉注意力 | 6.04 s | 6.07 s |
| 主机侧 | 2.09 s | 2.13 s |
| GELU（主机侧） | 22.30 s | **0** |
| **一步合计** | **212.38 s**（含重复计时的 22.30 s） | **158.75 s** |
| VAE 解码 81 帧 | 129.66 s | 128.40 s |
| **墙钟** | **336.89 s** | **305.06 s** |

---

**FFN 的中间量是这一步里最宽的张量。** 每个 token 有 **8 960** 个值，默认档一步有
**18 720** 个 token ⇒ 一层要 **1.68 亿**个值（**671 MB**），三十层两个分支就是
**40 GB**。而它**在主机与设备之间过了三遍**：投影 up 把它写回主机、主机上的 GELU
改写它、投影 down 再把它送回设备 ⇒ 加上两头的投影，一步要搬**一百多 GB**。
主机侧那个 GELU 还要跑**一百七十亿个元素**。

⇒ **让中间量留在设备上**（`BatchedLinearRuntime::feed_forward`）：一条命令缓冲里，
投影 up 把中间量写进 arena、激活在 arena 里就地改写它、投影 down 从 arena 里读它，
**只有结果回到主机** ⇒ 主机那份最宽的张量**没有了**，一百多 GB 的往返也没有了。

**激活必须是主机的那个激活。** 主机是 `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`，
它的 `tanh` 是**平台自己的** `tanhf` ⇒ 设备的 kernel 逐位照抄（`shaders/glsl/tanh_exact.glsl`
与 `wan_gelu_exact.glsl`）：

- 主机**四个值一次**跑那个 kernel，所以主机上的数来自**向量那条路** ⇒ 文件里两种写法
  都留着，向量那条路不管的 lane（超出范围、非有限、幂次太大）走标量那条；
- **GLSL 的 `fma(x, y, z)` 是 `x * y + z`**，与主机的 `mul_add`（`a + b * c`）相反 ⇒
  主机那两处「加数在前」的表达式在 GLSL 里要写成「乘积在前」；
- **设备的 f32 除法不保证正确舍入**（实测约 1.5% 偏 1 ulp，`precise` 也没有用），
  而主机的除法是正确舍入的 ⇒ 设备改用**双精度**的除法（双精度正确舍入，再舍入到
  单精度时答案不动）；
- **NaN 保留载荷、无穷按主机算完的样子写出去**（负无穷乘零留下安静 NaN）。

对拍：`wan_gelu_exact_matches_the_host_bit_for_bit` 拿**一百万个值**加上每个分支边界
上的值逐位比 ⇒ **0 处不同**；`wan_ffn_act_matches_the_host_bit_for_bit` 拿八万两千个值
比「加 bias 再 GELU」⇒ **0 处不同**。

**设备快得多**：同一个 kernel，设备 **4.85 G 值/秒**、主机单线程 **0.12 G 值/秒**
（`wan_gelu_exact_speed`）⇒ 主机侧那 22.30 s 变成设备侧约 **2.3 s**。

**bias 也要跟过去**：主机是把投影的 bias 加到输出上再做 GELU ⇒ 设备的激活 kernel
按同样的顺序做（`wan_ffn_act.comp`），两个 bias 放在 arena 的两个槽里
（`BatchedLinearLayout` 的 `bias` 区域）。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`cargo test --features vulkan --lib` **2 661 过 / 6 失败**，失败集合与改动前**逐项一致**
（z_image ×2、gemma4 asr、yue2 nar noise、attention_value、nemotron_h ssm_scan）。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/develop/WAN21.md` 与
`docs/usage/wan21.md` 记分段；报告 `tools/oracle/wan21/q4_k_tiled.json` 的
`default_canvas` 段更新 `step_split`。

### 4.80 默认档的墙钟从 305 s 到 299 s：解码器的卷积 kernel 换 tile、输出不过共享内存

**背景**：§4.79 之后默认档（832×480 / 81 帧 / 1 步）的墙钟是 **305.06 s**，其中
**VAE 解码 128.40 s**。解码器里最大的一块是**设备上的卷积**：21 帧口径下
`[CONV-PROFILE]` 量到 **submit+wait 21.61 s**，占整个解码的 61%。

**结论先说**：21 帧口径的解码 **34.91 s → 31.77 s**，设备上的卷积
**21.61 s → 18.53 s**（**-14%**）；默认档的墙钟 **305.06 s → 298.99 s**、VAE 解码
**128.40 s → 118.57 s**。三个成片的
SHA-256 **全程不变** ⇒ **同一个文件**。

**先量清楚这个 kernel 在解码器真正的形状上有多快。** 之前那个 bench 用的是自己编的
形状（输出比输入大四倍，多出来的四分之三的 token 取到的是零），量出来的数
（2.1-2.6 T MAC/s）**不代表解码器**。新增 `wan_vae_decoder_convolutions`，用解码器
自己的形状（输入比输出深、画布每级翻倍）：

| 解码器的卷积（形状 = 输入通道→输出通道，kernel，canvas） | 改前 | 改后 |
| --- | ---: | ---: |
| stage0 384→384 3×3×3（60×104，深 3） | 1.11 T MAC/s | **1.47 T MAC/s** |
| stage1 384→384 3×3×3（120×208，深 4） | 1.49 | **1.76** |
| stage2 192→192 3×3×3（240×416，深 6） | 1.61 | **1.82** |
| stage3 96→96 3×3×3（480×832，深 6） | 1.65 | **1.88** |

⇒ **天花板离得远**：设备实测 DRAM 约 200-250 GB/s、L2 只有约 26 MB，而这几个卷积
的**有效带宽只有 2-9 GB/s** ⇒ 它们既不是带宽受限，也不是访存受限 ⇒ **是 kernel
本身的问题**（每次乘加的指令太多、共享内存的占用太多）。

**kernel 的结构**（`shaders/glsl/conv3d_tiled.comp`）：一个 workgroup 拿
**CHANNELS = 64** 个输出通道与 **TOKENS** 个输出 token；每个 lane 拿 **TM = 4** 个
通道与 **TN** 个 token；输入按 **CHUNK = 16** 个输入通道一块暂存到共享内存。

**三处改动**：

1. **tile 从 32 个 token 改成 64 个**（每个 lane 从 8 个 token 改成 16 个）⇒
   **一个 workgroup 的权重读次数减半**（权重的 L2 流量 ∝ 1/TOKENS，而权重是这块
   kernel 最大的一笔流量：它每个 workgroup 都要整份读一遍）⇒ 同时每个 lane 的
   16 个 token 一次读 4 个向量，**每次乘加的共享内存流量不变**。
2. **输出不过共享内存**：原来结果先写进共享内存、再由 lane 按顺序写出去（这样写出去
   的访存是合并的）⇒ 现在 **lane 直接从自己的寄存器写自己的 token** ⇒ 共享内存从
   64 token 的 tile 本来要用的 **16 640 B** 降到 **8 448 B** ⇒ 每个多处理器上多放
   一倍的 workgroup（这才是那 14% 的来源：单独把 tile 改成 64 个 token、而输出仍走
   共享内存时，**一点收益都没有**）。
3. **四个 token 组交错取块**：一个 warp 里的四组读四块**互不撞 bank** 的共享内存
   （16 个 token 一组的起点相隔 16 个字 ⇒ 模 32 之后只有两个不同的 bank 组）。

**两个坑**（都真的把数改错了，值得写下来）：

- **`floatBitsToFloat` 的向量版本返回的是向量**：`floatBitsToUint(vec4)` 返回
  **uvec4**，把它写进一个 uint 元素**只写进去四个值里的第一个** ⇒ 输出里四分之三的
  值是零 ⇒ 现在是**四个标量写**。
- **主机与 shader 的 tile 必须一致**：主机按 `CONV3D_TOKENS` 算 z 维的 workgroup 数、
  shader 按 `TOKENS` 算 token 的起点 ⇒ 两者不一致时设备**只算前一半**，后半是零，
  看起来像「最后几个 tile 丢了」（这一条花的时间最多：现象是「token 96 之后全是零」，
  而 96 恰好是 `spatial / 2`）。

**验收**：三个成片的 SHA-256 全程不变（默认档 `35a27e528802f9a6`、21 帧
`da3f9fe54d7100c1`、96×64 / 9 帧 / 4 步严格 Vulkan `cb8134e4f8ec7170`）；
`cargo test --profile release-fast --features vulkan --lib` **2 661 过 / 6 失败**，
失败集合与改动前**逐项一致**（z_image ×2、gemma4 asr、yue2 nar noise、attention_value、
nemotron_h ssm_scan）；`video_gpu_conv3d_matches_cpu_padding_stride_and_partial_tiles`
（设备卷积对拍 CPU，含 padding、stride、dilation 与不满的 tile）**过**。

**记录**：TODO-151 记这一轮的结论与剩下的路线；`docs/develop/WAN21.md` 记分支上改掉的
第十五处；`tools/oracle/wan21/q4_k_tiled.json` 的 `default_canvas` 段更新
`step_split`。
### 4.81 碰进程级全局量的测试要在**子进程**里跑

`a_device_loss_has_its_own_variant_and_trips_the_breaker`（§3.26）一开始**在这个
进程里**跑 ⇒ 它把**进程级**的 GPU 闸门拉下了 ⇒ 别的测试会**并发地**读那个闸门 ⇒
排在它后面的设备测试（`models::sensenova_loop` 的 GPU 用例）看到闸门是拉下的 ⇒ 退回
CPU ⇒ 断言失败。本机跑三个来回，**两次中招**。

修法用仓库**既有的**办法：**子进程** ——
`prebroken_legacy_q8_uses_every_cpu_worker_partition` 就是这么写的（它的注释写着
「The breaker is process-wide and other tests read it concurrently」）：拉闸门的那部分
在**子进程**里跑，父进程检查子进程的结果，并断言**自己这个进程的闸门没被动过**。
`fence_wait_distinguishes_device_loss_from_timeout` 里的 device lost 那一格也一并挪进
子进程。

⇒ **教训**：**凡是会改动进程级全局量（全局闸门、全局缓存、全局单例、线程池状态）
的测试，都不能在共享进程里直接改** —— 它影响的是同进程里**并发**跑的别的测试。
这不是「测试不稳定」，是**测试之间互相污染**；而且它的表现是**偶发**的（取决于
谁先谁后），所以排查时很容易误判成 flaky 而放过。⇒ 判据很简单：**这条测试会不会
让同进程里别的测试看到不同的全局状态？** 会 ⇒ 就放子进程。

⇒ 与 §4.25 那条（进程级 GPU 请求 ⇒ 邻居开了 GPU，CPU 逐位平价测试就失败）是**同一族**
问题，方向相反：那条是**外部进程**改了全局状态，这条是**测试自己**改了全局状态。
⇒ 两条合起来说明：**进程级全局量是共享资源**，谁碰它谁负责隔离。

### 4.82 AVX-512 上的两条 TODO：Q8_0 zmm VNNI 接线，以及 VoxCPM2 有序归约重做 SIMD（TODO-148 结案）

主机：x86-64 AVX-512 主机，CPUID 有 `avx512f` / `avx512bw` /
`avx512vl` / `avx512dq` / `avx512_vnni` / `avx512_bf16` / `avx512_fp16` 与 `avx_vnni`，
**没有 `avxvnniint8`**；rustc 1.99.1，`release-fast`，单线程。此前文档写「dev box 无
AVX-512」指的是 Core Ultra 5 125H，这台服务器 CPU 有，所以两条 AVX-512 待办现在可以落地。

#### Q8_0 AVX-512 VNNI（zmm `vpdpbusd`）

新增 [`src/ops/kernel/q8_0/avx512vnni.rs`](../../src/ops/kernel/q8_0/avx512vnni.rs)，由
[`dispatch.rs`](../../src/ops/kernel/q8_0/dispatch.rs) 在
`has_avx512_vnni && has_avx512_fma && has_avx512bw && has_avx2_fma && has_f16c` 时优先于
AVX2 调用。

- **结构**：8 行一组（四个 zmm 累加器，每个 zmm 装两行：低 256 位 = 一行 8 个 int32 lane，
  高 256 位 = 下一行），一次 `_mm512_dpbusd_epi32` 同时算两行的每 block int32 点积；
  四个独立累加链掩盖 `dpbusd → cvtepi32_ps → fmadd` 延迟。`qy` 用
  `_mm512_inserti64x4` 复制到两个 256 位半区；8 个 f16 权重 scale 一次
  `_mm256_cvtph_ps` 转换后拆成四对 256 位广播。尾行（最多 7 行）交给 AVX2 处理同一行区间。
- **符号修正**：`vpdpbusd` 是 unsigned×signed，原来的 `sign_epi8` 修正必须保留。
  Rust stdarch 没有 `_mm512_sign_epi8`（只有 ymm `_mm256_sign_epi8`），改成
  `_mm512_abs_epi8` + `_mm512_cmpgt_epi8_mask(0, a)` + `_mm512_mask_mov_epi8(q, mask, -q)`；
  Q8_0 契约是 ±127，`abs` 不会碰到 -128 饱和边角。
- **逐位一致**：每 block 的 int32 点积精确，每条 lane 的 f32 FMA 链与 AVX2 相同（按 block
  顺序、8 lane 分别累加后 `hsum_ps`），测试断言 AVX2 与 AVX-512 VNNI **bit-for-bit 相等**：
  uniform、±127 极端值、非对齐行区间/尾行，以及 `Qwen3-0.6B-GGUF` 的
  `blk.0.attn_q.weight` 真实权重；另与标量参考相对误差 < 1e-3。
- **性能**（`avx512vnni_vs_avx2_perf_probe`，`release-fast`，单线程 50 次均值，ms；ymm 列
  是既有的 `avxvnni.rs` 参考核）：

  | Q8_0 形状 | AVX2 | ymm AVX-VNNI | zmm AVX-512 VNNI | zmm / AVX2 |
  | --- | ---: | ---: | ---: | ---: |
  | 512×512 | 0.014 | 0.013 | 0.014 | 1.02× |
  | 1024×512 | 0.027 | 0.023 | 0.026 | 1.05× |
  | 1024×2048 | 0.130 | 0.105 | 0.114 | 1.13× |
  | 2048×1024 | 0.116 | 0.102 | 0.110 | 1.05× |
  | 3072×1024 | 0.180 | 0.163 | 0.183 | 0.98× |

  ⇒ **zmm VNNI 与 AVX2 基本持平（0.98-1.13×，平均约 1.05×）**，不是 TODO 原来预期的
  1.3-1.5×：每 block 的 8 个权重 scale 仍是跨行 strided 的 8 次 u16 标量读 + 拼 xmm，
  zmm 运算端口/频率也不占便宜；真正剩下的结构化收益要等 `avxvnniint8`（去掉符号修正）
  或去重排 scale。**ymm AVX-VNNI 在这台 x86-64 AVX-512 主机上反而比 AVX2 快 1.08-1.24×**，
  与 Meteor Lake 的 0.42-0.47× 方向相反 ⇒ plain AVX-VNNI 的 A/B 依机型而变，仍不全局接线。
  本次只把已实测无回退且逐位一致的 zmm AVX-512 VNNI 接入 dispatch。`avxvnniint8` 仍未做
  （本机无该 CPUID，不能盲接）。

#### TODO-148：有序归约的 AVX-512 版本（结案）

[`src/ops/kernel/ordered.rs`](../../src/ops/kernel/ordered.rs) 新增
`ordered_batch_bf16` / `ordered_batch_f16` 包装：x86-64 上分别要求
`has_avx512_fma && has_avx512bw`、`has_avx512_fma` 时走 zmm 核，否则回退原来的标量
`ordered_batch`；`bf16/mod.rs` 与 `f16/mod.rs` 的 `OrderedF32` 调用点改调包装。

- **结构**：16 个 token 占一个 zmm 的 16 个 f32 lane，每次展开 6 个输出列（6 个 zmm
  累加器）。输入先在入口转置一次成 `packed[k][token]`（按 16 对齐并用 0 补齐尾 lane，
  尾部 lane 照算但不写回）；按输出列块把 6 行权重**一次性**解码到复用的 f32 缓冲
  （列尾重复最后一行占位，只写回有效列）；内层对每个 `k`：载入 16 个 token 的 zmm，
  对 6 列 `_mm512_set1_ps(weight)` + `_mm512_fmadd_ps`，保持每 token 一条按输入顺序
  的 FMA 链。解码用 16 lane 向量：BF16 是 `_mm256_loadu_si256` +
  `_mm512_cvtepu16_epi32` + `_mm512_slli_epi32(…, 16)`，F16 是 `_mm512_cvtph_ps`；
  `n_in % 16` 的尾巴用标量解码。
- **逐位一致**：与标量有序核比较 `to_bits()` 完全相等（`mul_add` 在两条路径都是单次舍入，
  链内顺序相同）；测试覆盖 `tokens = 1/2/16/17/31`、`n_in % 16 != 0`、部分列区间、
  BF16 与 F16 两种解码。同时修正了 TODO 里指向不存在的
  `src/ops/kernel/bf16/ordered.rs` 的链接（实际一直在 `src/ops/kernel/ordered.rs`）。
- **性能**（`ordered_avx512_perf_probe`，`release-fast`，单线程，VoxCPM2 配置的合成形状；
  「默认分块」是 `bf16::avx512::matmul_bf16_vs_f32_avx512_tiled`，ms）：

  | 形状（n_in×n_out × tokens） | 有序标量 | 有序 AVX-512 | 默认 AVX-512 分块 | 有序 SIMD / 分块 |
  | --- | ---: | ---: | ---: | ---: |
  | 2048×6144 × 64（LM） | 79.23 | 29.57 | 73.26 | 0.40× |
  | 1024×4096 × 64（local stack） | 26.93 | 9.54 | 24.38 | 0.39× |
  | 1024×4096 × 16 | 9.00 | 2.42 | 6.12 | 0.39× |

  有序 AVX-512 比有序标量快 **2.7-3.7×**，也比默认 AVX-512 分块快 **约 2.5×**；
  有序 SIMD 与分块核的最大绝对差约 1.2e-4 ~ 1.9e-4（归约顺序不同，预期内）。
  ⇒ **保留有序路径没有性能代价**（反而更快），决定保留。

- **未测项（诚实记录）**：本机 `models/` 没有 VoxCPM2 权重，无法跑端到端 trace，因此
  「多 token 投影在预填里的占比」没有墙钟拆分数字。按架构算术核对：LM 每层每 token 的
  投影是 QKV/O 9.44M + gate/up/down 37.75M = **47.2M MAC/层** × 28 层 ≈
  **1.32B MAC/token**，短句预填里注意力分数远小于它，
  投影是预填算术的绝对主体（DiT/local stack 的 1024×4096 投影同理）。`performance.json`
  没有改动，也没有伪造端到端数字。

**验证命令**：`cargo fmt --all -- --check`、`cargo test --profile release-fast --lib`
的 `q8_0` / `ordered` / `bf16` / `f16` 相关用例（含新增测试），
`python3 scripts/todo_audit.py --check`、`python3 scripts/default_audit.py --check`。

### 4.83 Q4_K/Q5_K × Q8_K 的 AVX-512 zmm VNNI 探针：逐位一致，但比 AVX2 慢 0.81×（不接线）

主机仍是 §4.82 的 x86-64 AVX-512 主机（有 `avx512_vnni` / `avx512bw`
/ `avx_vnni`），rustc 1.99.1，`release-fast`，单线程，带 `target-cpu=native`。

按 §4.82 之后的计划，先只给 Q4_K/Q5_K 写 zmm VNNI 点积探针，量 1 token 与 8 token
（prefill 模拟）的收益，再决定是否铺开到 Q6_K/Q2_K/Q3_K。结论是**不铺开，也不接线**。

#### 内核与逐位一致

新增实验模块 [`src/ops/quant/avx512_k.rs`](../../src/ops/quant/avx512_k.rs)（现在只在
`cfg(all(test, target_arch = "x86_64"))` 下编译）：

- Q4_K / Q5_K 权重是无符号 4/5-bit，Q8_K 激活是有符号 8-bit，直接用
  `_mm512_dpbusd_epi32`；每个 32 字节权重 chunk 的低/高 nibble（Q5_K 再加 `qh` 高位）
  分别放进一个 zmm 的低/高 256 位半区，正好对应 `q8[64j..64j+64]`。
- 每 32 值组的 scale 用 `scale_pair` 建成低 8 个 i32 lane 为 `s0`、高 8 个为 `s1` 的
  zmm，`_mm512_mullo_epi32` 后累加到整数 zmm；水平求和后的浮点尾段（Q4_K 的
  `dmin`/`d` 两项，Q5_K 的四个 class FMA 和 `correction` 与两两配对）照抄 AVX2 共享
  顺序，因此与 `vec_dot_q4k/q5k_q8k_avx2_direct` **逐位一致**。
- 逐位测试覆盖 4 个 block 的随机合成权重（5 个 seed）和末尾截断 block；全部
  `to_bits()` 相等。探针还在计时前对全部行断言 AVX2 与 AVX-512 输出逐位相同。
- 一开始 `unpack_scales_mins` 是跨模块普通函数，没内联，每 block 一次 `call` +
  `vzeroupper` 把探针拖到 0.64×；给它加 `#[inline(always)]` 后回到 0.81×，但仍慢。
  这条不改变生产路径语义（`kquant_i32_first` 也用它），保留该内联。

#### 性能（`kquant_avx512_perf_probe`，合成随机权重，单线程，ms）

形状按 `qwen3-0.6b` 1024×3072、`qwen3-4b` 2560×9728、`lm-up` 2048×6144；
`tok=1` / `tok=8` 是逐 token 调用的行数（与现有 `PreparedRows` 的 K-quant 路径一致）。
大形状重复 2 次、小形状 5 次；每次都是先跑 AVX2 再跑 AVX-512。

| 格式 / 形状 / tokens | AVX2 (ms) | AVX-512 VNNI (ms) | AVX-512 / AVX2 |
| --- | ---: | ---: | ---: |
| Q4_K 1024×3072 tok=1 | 0.24 | 0.29 | 0.82× |
| Q4_K 1024×3072 tok=8 | 1.93 | 2.35 | 0.82× |
| Q5_K 1024×3072 tok=1 | 0.26 | 0.32 | 0.81× |
| Q5_K 1024×3072 tok=8 | 2.10 | 2.59 | 0.81× |
| Q4_K 2560×9728 tok=1 | 1.87 | 2.32 | 0.81× |
| Q4_K 2560×9728 tok=8 | 14.99 | 18.57 | 0.81× |
| Q5_K 2560×9728 tok=1 | 2.07 | 2.53 | 0.82× |
| Q5_K 2560×9728 tok=8 | 16.51 | 20.28 | 0.81× |
| Q4_K 2048×6144 tok=1 | 0.95 | 1.17 | 0.81× |
| Q4_K 2048×6144 tok=8 | 7.57 | 9.38 | 0.81× |
| Q5_K 2048×6144 tok=1 | 1.05 | 1.28 | 0.82× |
| Q5_K 2048×6144 tok=8 | 8.35 | 10.25 | 0.82× |

⇒ **所有形状、两种格式、单 token 与 8 token 都是 0.81-0.82×（没有收益）**。
8 token 相对 1 token 是线性放大（约 8×），因为现有 `PreparedRows` 对 K-quant 是逐
token 重读权重，没有多 token 批量；AVX-512 宽度的收益在这里并没有抵消频率/端口和
per-block scale 构造的开销。AVX2 基线在 `target-cpu=native` 下已被 LLVM 用 AVX-VNNI /
VBMI 优化，进一步压缩了 zmm 的空间；继续给 Q6_K/Q2_K/Q3_K 铺同样内核没有依据。

**决定**：
- 不把 Q4_K/Q5_K 的 AVX-512 VNNI 接进 `vec_dot_q4k_q8k` / `vec_dot_q5k_q8k` 的
  dispatch；`avx512_k` 模块降为 test-only，保留逐位测试与 ignored 探针供以后换硬件
  复测（例如没有 AVX-VNNI、只有 AVX-512 的机器）。
- 不继续给 Q6_K/Q2_K/Q3_K 写 zmm VNNI 内核。
- 真正剩下的 K-quant CPU 优化方向是 **multi-row tile**（多行共享 q8 激活载入、隐藏
  延迟，对 AVX2 同样有效），以及 `Q4_KKernel::forward_prequantized` / Q6_K 标量
  prequantized 路径的 SIMD 化；这些与 zmm 宽度无关。

**验证命令**：`cargo test --profile release-fast --lib ops::quant::avx512_k`（3 个逐位
测试通过；ignored 探针用 `-- --ignored --nocapture` 跑）、`cargo fmt --all -- --check`、
`python3 scripts/todo_audit.py --check`、`python3 scripts/default_audit.py --check`。

### 4.84 同一份名单抄了三遍，三遍都不对：架构注册表要机器对账，而且**只留一份**

**现象**：引擎认哪些 `general.architecture`，仓库里有**三份**手抄的名单，
2026-12-29 逐条与代码核对，**三份没有一份跟代码对得上**：

| 名单 | 文档说 | 代码事实 | 差在哪 |
|---|---|---|---|
| `docs/develop/ARCHITECTURE.md` §4 | **17** 个 | `src/core/loader.rs` 的 allowlist **46** 个 | 漏 32 个；另有 3 个（`gemma4` / `spark2_5` / `dreamx`）**根本不在 allowlist 里** |
| `docs/develop/SUPPORTED_MODELS.md`「架构注册表」 | **34** 个 | 同上 46 个 | 漏 21 个；另 9 个不在 allowlist 里 |
| `docs/develop/VULKAN.md`「有视觉路径」 | **9** 个 | `ComputePolicy::supports_vision` **11** 个 | 漏 `edgeinstant` 与 `qwen4exp` —— 文档说这两个架构带图会被拒，而代码是**放行**的 |

两份注册表**彼此**还差 17 个。

⇒ 这些漂移**编译器看不见、测试套件也看不见**：文档是文档，代码是代码。

**根因不是「忘了更新」，是「抄了不止一份」** —— 一份名单要改三处，
三处都改对的概率随时间指数下降。而**没有任何东西会提醒**。

**怎么修**（三步，缺一不可）：

1. **只留一份**：`ARCHITECTURE.md` §4 成为唯一的注册表，分**三桶** ——
   ① **loader 桶**（通用加载器接受的主模型 arch，46 个，事实来源是
   `src/core/loader.rs` 的 allowlist）；② **专用桶**（走专用加载路径的主模型 arch，
   9 个）；③ **组件桶**（`clip` / `funasr-sensevoice-encoder` 这类 mmproj 组件，
   不是可独立生成的主模型）。
   `SUPPORTED_MODELS.md` **不再抄一份**，改成指向 §4，只留名单表放不下的细节
   （`qwen3moe` / `minimind2moe` 的 MoE 约定、`mellum` 与 qwen3moe 的三处不一致、
   `shieldstral` 的子串匹配……）。
2. **机器对账**：`scripts/arch_audit.py --check` 做四件事 ——
   ① loader 桶与 allowlist **双向**相等（多一个少一个都报错）；
   ② 专用桶的每个 arch 都要在 `src/` 里**真的出现过**（防拼错：一个拼错的 arch
   就是一个**加载不了**的模型）；③ 专用桶与 loader 桶**不许重叠**；
   ④ `SUPPORTED_MODELS.md` **不许再有名单**（它必须指向 §4）。
   顺带把 `VULKAN.md` 的视觉名单与 `supports_vision` 双向对账。
   CI 多一道 `arch-audit`（与 `default-audit` / `todo-audit` / `ggml-audit` 同款）。
3. **口径写进脚本**：allowlist 怎么抽、表格怎么解析，都在脚本里；
   文档里**不写**那条 `grep` 命令（上一版的教训，见 §1.16：命令与口径都是手写的，
   口径一变命令就过期）。

⇒ **第 ② 步里「不许再有名单」那条检查是关键**：如果只检查「两份名单相等」，
那么两份都得改 ⇒ 仍然是两处 ⇒ 仍然会漂。**要检查的是「只有一份」。**

⇒ **教训**：**「名单」类文档的正确形态是「一份 + 机器对账」，不是「N 份 + 手工同步」。**
凡是仓库里出现第二份同样的名单，第一反应应该是**把第二份删掉、换成指向第一份**，
而不是给两份加一道「它们要相等」的检查。

⇒ **教训**：**文档里「某能力不存在/会被拒绝」这种断言，是会误导使用者的**
（`VULKAN.md` 说 `edgeinstant` / `qwen4exp` 带图会被拒，而代码放行）⇒
**「拒绝」类的断言尤其要机器对账**：它比「有」更容易让人做出错误决策。

**同一次复查里量到、但**不在**这条 PR 里的其它漂移**（已记进 `TODO.md`）：
各文档的**行数表**（`REFACTOR_PLAN.md` 的 GPU 文件表 11/12 行全错、
`MODEL_ORGANIZATION.md` 的尺寸警戒表 10/10 全错）、**`path:line` 定位**（多处指向
注释或已拆掉的文件）、**`max_n_in` 硬约束**（文档说「所有 forward 的局部
`max_n_in` 必须与规范式同步」，实测 15 处里 10 处不同 —— 逐处量过，**全是更小**的
写法，**不会**越界，所以现在没有堆损坏，但那条规则一旦被反向违反就是文档说的
Windows `STATUS_HEAP_CORRUPTION`）、**oracle 构建脚本的分类**（文档说「~26 个」，
实测编 llama.cpp 的 **21** 个，而「委托 qwen35 脚本」那一类 11 个里**只有 2 个**
真的委托）、**markdown 表格的列数**（10 行的列数与表头不一致，其中两行把
`<|im_start|>` 里的 `|` 没转义，把整行炸开了）。

**关联**：`scripts/arch_audit.py`、`docs/develop/ARCHITECTURE.md` §4、
`docs/develop/SUPPORTED_MODELS.md`、`docs/develop/VULKAN.md`、
`.github/workflows/ci.yml` 的 `arch-audit`。

### 4.85 「逐位相同」这句话，先要问 oracle 是不是**真的**标量：命令行的 `-U__SSE2__` 是空的

**现象**：`tools/oracle/jina_bert_v2/` 的旧记录写着「在 x86 上复跑并全绿
（456 checkpoint / 7 056 384 个 F32 值逐位相同）」，记录主机
`Linux-7.0.0-44-generic-x86_64`、oracle 二进制 sha `feb7cba0…`。2026-12-29 在同一台
机器上按同一个 `build.sh` 重跑，**对照在第一个 LayerNorm 就分叉**：9 行里 4 行差
1–8 ULP（`bert.embedding_norm` 的第 3072 个值，oracle `0x3e0ff735` / rust `0x3e0ff736`）。
⇒ 那条「全绿」的记录**当时就没有成立过**，而且它的二进制 sha 也复现不出来。

**根因不在仓库侧，在 oracle 侧**：x86-64 的 SSE2 是基线，`-U__SSE2__` 这个命令行开关
**只对没有包含 intrinsics 头文件的翻译单元有效** —— ggml 自己的
`ggml/src/ggml-cpu/ggml-cpu-impl.h` 包含了 `<immintrin.h>`，那个头文件会自己定义
`__SSE2__`，于是命令行上的 `-U` 被抵消。**预处理后的 TU 里 `ggml_vec_cvar_f32` 仍然是
`_mm_shuffle_ps` 那条分支**（`ggml_vec_soft_max_f32` 同理）：SSE2 路径在 f32 里做向量
归约（LayerNorm 的方差、softmax 的分母），而标量回退在 f64 里顺序归约。仓库侧走的是
f64 顺序归约（`src/ops/norm.rs` 的 parity 臂：sum 在 f64、方差在 f64），所以两边**必然**
差一个 ULP —— 位级对照在 x86 上**根本不可能过**。

**怎么修**（源码里关，不在命令行里关）：

1. `build.sh` 把 `ggml/src/ggml-cpu/vec.{h,cpp}` 里的 `defined(__SSE2__)` 改写成
   `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))`，并加 `-DGGML_RMI_NO_SSE2`
   —— 这正是 `tools/oracle/shared/build_llama_oracle.sh` 的 `RMI_ORACLE_SCALAR=1` 那一层
   （`nanbeige` / `nemotron3_nano` 已经是这么做的）。
2. **诊断手段比结论更值钱**：把参考实现的算术在 Python 里按位复刻一遍，再拿它同时去比
   oracle 的字节和仓库侧的字节 —— 一比就分清「谁偏了」。本例里复刻结果与仓库侧
   **9 行全对（768/768）**、与 SSE2 oracle 只对 5 行 ⇒ 是 oracle 偏了，而不是仓库偏了。
   反推也能定位到具体量：从 oracle 的输出反解出它的 `mean` 与 `scale`，得到它的方差与
   f64 顺序归约差 1–2 ULP、却与 f32 顺序归约也差 1–7 ULP ⇒ 既不是仓库的口径，也不是
   顺序 f32 累加，只能是**第三种归约顺序**（SSE2 的组内 f32 树形归约）。
3. 顺带查清一个假线索：旧 TODO 里写着「`bert` 的最后一层在图里只有 CLS 行，所以
   `result_embd` 抓不到」。**这是误判** —— `bert.cpp` 里那段 `inp_out_ids` 截断在这里
   是**空操作**（`llama_encode` 把每个 token 都标成 output，`split_simple` 于是给出恒等
   行选择，最后一层仍是整段 token 的 hidden；`RMI_PARITY_TRACE_NODES=1` 打出的形状是
   `[768,4]`）。图里看不到 `result_embd` 的真因是 **pooling 类型为 `none`**：
   `build_pooling` 直接复用 encoder 的输出张量，池化节点与 `result_embd` 是同一个张量，
   只有最后那个名字活下来 ⇒ 报的是 `missing checkpoint: result_embd`。
   ⇒ **两侧的 pooling 必须钉死**：仓库侧从 GGUF 读 `<arch>.pooling_type`（缺键退回 mean），
   llama.cpp 自己对缺键的 `bert` 检查点默认 `none`，而 `none` 还会把池化节点变成整段
   hidden。oracle 侧用 `RMI_PARITY_POOLING` 传（`--pooling` 在 eval-callback 这个
   example 里没注册，传了会报 `invalid argument`）。

**结果**：`tools/oracle/jina_bert_v2/` 现在覆盖三个检查点、两个 arch ——
`jina-embeddings-v2-base-en-q8_0`（`jina-bert-v2`，mean）、`bert-base-uncased-q8_0`
与 `bge-small-en-v1.5-q8_0`（`bert`，mean / cls），每个 6 组 fixture × 76 个 checkpoint，
合计 **1,368 checkpoint / 17,640,960 个 F32 值逐位相同**，token IDs 也逐个相同
（记录在 `tools/oracle/jina_bert_v2/verification.json`）。**仓库侧一个数字都没改** ——
`bert` 变体的位置表取行、两种池化、QKV 拆分、LayerNorm 舍入本来就同口径，
缺的只是工具侧（oracle 的 checkpoint 名字、pooling 的传递、`verify.py` 支持多模型）。

⇒ **教训**：**位级结论的第一问不是「仓库算得对不对」，而是「oracle 真的是标量构建吗」。**
命令行上的 ISA 开关**不算数**：x86-64 的 SSE2 关不掉（头文件自己定义宏），必须回源码里
改守卫；判断依据是**预处理后的 TU 里还有没有那些 intrinsics**，不是脚本里写了什么标志。
⇒ 推论：**「复现不了」的记录比「全绿」的记录更可信** —— 一条记录如果换台机器就复现不出
来，那它在当初也可能是没成立的；反过来，一份能当场复跑出来的记录（本例：三个检查点
逐位过）才值得引用。
⇒ 归因的顺序也重要：**先按位复刻参考实现的算术，再去比两边**，比「看节点名猜」快得多，
也不会被「`result_embd` 不在图里」这种假线索带跑。

**关联**：`tools/oracle/jina_bert_v2/{build.sh,oracle.cpp,verify.py,verification.json,README.md}`、
`src/ops/norm.rs`、`src/models/bert_family/compute.rs`、
`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、`docs/develop/SUPPORTED_MODELS.md`、
`docs/develop/TODO.md`（TODO-017）。

### 4.86 位级 oracle 对上以后，两个「语义都过了」的 arch 露出两个**逐元素**的错：tokenizer 少两个特殊 token，dense 头多一次 GELU

**现象**：`tools/oracle/jina_bert_v2/` 补上 `gemma-embedding` 那一档时，先撞上
token IDs 不一致（oracle 9 个、仓库 7 个），改完再撞上 dense 头的输出不一致。
两次都不是 ULP 级别：**每一个元素都错**。

**错一：`<bos>`/`<eos>` 没进 encoder。** 仓库的注释写着「EmbeddingGemma ships
`add_bos_token = false`, so no BOS is injected」，于是 `compute_embedding` 用
`EncodeOptions { add_special: false }` 编码。**两份权威来源都说不这样**：

- GGUF 的 metadata：`tokenizer.ggml.add_bos_token = 1`、`add_eos_token = 1`；
- 上游 `google/embeddinggemma-300m` 的 `tokenizer_config.json`：
  `add_bos_token = true`、`add_eos_token = true`；ST 的 `1_Pooling` 之后还有
  `4_Normalize`，也就是整条流水线本来就带特殊 token。

⇒ 仓库少喂了 `<bos>`/`<eos>` 两个 token，encoder 看到的输入根本不是同一个。

**错二：dense 头里多了一次 GELU。** 仓库的 `project_pooled` 写的是
「Mean-pool → `dense_2` → GELU → `dense_3`」。但上游 `2_Dense` / `3_Dense` 的
`config.json` 里 `activation_function` 都是 `torch.nn.modules.linear.Identity`，
llama.cpp 的 `build_dense_out` 也**不加任何激活**（只有 `dense_2` → `dense_3`）。
⇒ 仓库在两个线性层之间插了一次本不该有的非线性。

这两处都**不是**「精度差一点」：它们改的是向量里的每一个元素，而语义类断言
（相似度排序、向量范数 ≈ 1）照样过 —— 所以仓库自己的测试全绿，HF 的数值也
没人核。

**顺带拆掉的四处「代数等价但不是逐位等价」的省法**（`gemma_embedding` 路径）：

| 省法 | 参考实现的做法 | 差别 |
|---|---|---|
| RMS norm 的平方 | `sum2 += (ggml_float)(x[i00] * x[i00])` —— 乘积先落回 f32 | 仓库在 f64 里平方，平方和与均值都不同 |
| 注意力缩放 | RoPE 之后单独一次 `ggml_scale` | 仓库折进 score（`dot * kq_scale`），舍入点不同 |
| 注意力输出的累加 | `ggml_mul_mat` → `ggml_vec_dot_f32`（f64 累加） | 仓库在 f32 里顺序累加 |
| mean pooling | 每个 token 先乘 `1/n_tokens`，再在 f64 里累加 | 仓库先在 f32 里求和再缩放 |

每处都只差一个 ULP，**四处叠起来就不是「差一个 ULP」**。

**结果**：`tools/oracle/jina_bert_v2/` 现在覆盖四个检查点、三个 arch ——
`jina-embeddings-v2-base-en`（`jina-bert-v2`）、`bert-base-uncased` 与
`bge-small-en-v1.5`（`bert`）、`embeddinggemma-300M`（`gemma-embedding`），
每个 6 组 fixture，合计 **3,270 checkpoint / 45,642,240 个 F32 值逐位相同**，
token IDs 也逐个相同（记录在 `tools/oracle/jina_bert_v2/verification.json`）。

⇒ **教训**：**「语义验证通过」不等于「数值对」** —— 位级对照一次就抓到两个
逐元素的错，而这两类错恰好是语义断言看不见的那一类（范数、排序、相似度都照过）。
⇒ 断言「模型是怎么配置的」要查**两份**权威来源：**GGUF 的 metadata** 与
**上游的模型配置**（ST/HF 的 `config.json`）。仓库源码里的注释是第三份，它会漂移
—— 本例里那句「`add_bos_token = false`」就与另外两份都矛盾。
⇒ **roadmap 里写的 arch 与权重可能对不上**：`embeddinggemma-2` 的
`general.architecture` 是 `gemma4-embedding`（三塔、另有 oracle 线），
**不是** `gemma-embedding`；写条目时按权重文件名归类，会把两个 arch 混成一个。
⇒ 「代数等价」的省法在位级口径下要**逐个拆开数**：折进 score 的缩放、f32 的
累加、先求和再缩放、f64 的平方 —— 每处单独看都无害，叠起来就不然。

**关联**：`tools/oracle/jina_bert_v2/{build.sh,oracle.cpp,verify.py,verification.json,README.md}`、
`src/models/gemma_embedding/compute.rs`、`tests/embeddinggemma_300m.rs`、
`docs/develop/SUPPORTED_MODELS.md`、`docs/develop/TODO.md`（TODO-017，已结案）。

### 4.87 「标量模式」这个开关本身是空的：五个 builder 各自抄了一份口径，其中一份还是复制粘贴

**现象**：`tools/oracle/{physbrain,intern_decision,zdt,pr169,holo4}/build.sh` 里
的 `RMI_ORACLE_SCALAR=1` 分支写着「把 ISA 都关掉」，标志是
`-U__ARM_NEON -U__ARM_NEON__ -U__SSE2__ -ffp-contract=off` 加上整组
`-DGGML_AVX=OFF` 之类。而 §4.85 已经查明：**命令行上的 `-U__SSE2__` 是空的** ——
ggml 自己的 `ggml-cpu-impl.h` 包含 `<immintrin.h>`，那个头文件会自己定义
`__SSE2__`，于是 `#elif defined(__SSE2__)` 的分支照旧编译。
⇒ 那五个脚本的「标量模式」在 x86-64 上**仍然是 SSE2 oracle**：
`ggml_vec_cvar_f32`（LayerNorm 的方差）与 `ggml_vec_soft_max_f32`（softmax 的分母）
走的是 SSE2 的 f32 向量归约，而仓库侧是 f64 顺序归约 ⇒ 差一个 ULP。

**更糟的是它抄了四份**：源码级开关（`GGML_RMI_NO_SSE2`）的实现散在
`shared/build_llama_oracle.sh`、`nanbeige/build_oracle.sh`、
`jina_bert_v2/build.sh` 三份内联 python 里，标志集又散在五份几乎逐字相同的
shell 片段里。§4.84 的教训（「同一份名单抄了三遍，三遍都不对」）在这里重演：
**N 份副本就是 N 个会漂的地方**，而且漂了没人知道。

**做法**：把「怎么编一个真的标量 oracle」收成**一处** ——
`tools/oracle/shared/scalar_oracle.sh`（配 `tools/oracle/shared/scalar_sse2.py`）：

- `scalar_sse2.py` 负责**在源码里**改守卫
  （`defined(__SSE2__)` → `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))`），
  两个方向都幂等 ⇒ 同一个 checkout 可以反复构建；
- `scalar_oracle.sh` 负责把那层开关 + 整组 ISA 标志 + 按 `$CC` 选的自动向量化
  开关一起吐出来（`scalar` 模式打补丁并吐标志，`default` 模式把补丁还原），
  **标志集也只此一份**。

⇒ 改用它的 builder：`shared/build_llama_oracle.sh`、`nanbeige`、
`jina_bert_v2`、`holo4`、`intern_decision`、`physbrain`、`pr169`、`zdt`、
`qwen35`、`sage_a15`（后两个本轮新接）。
**默认档不动**：那些记录是在 SSE2 oracle 上取的，换默认等于换掉它们已验证的
基准 ⇒ 标量模式仍是**可选的调试参照**。但 `default` 模式现在会把源码层的开关
**还原**，这样「先编过标量、再编默认」的复跑不会悄悄换掉基准。

**实测**（2026-12-29，x86-64 / gcc，pin `749f688f`）：拿构建目录里
`flags.make` 的**真实编译标志**去预处理 `ggml/src/ggml-cpu/vec.cpp`，数函数体里
的 SIMD 调用：

| 函数 | 标量模式（`-DGGML_RMI_NO_SSE2`） | 去掉这个宏 |
| --- | --- | --- |
| `ggml_vec_cvar_f32` | **0** | 10 |
| `ggml_vec_soft_max_f32` | **0** | 9 |

⇒ 标量模式真的是标量。**判据是预处理后的 TU，不是脚本里写了什么标志** ——
脚本里可以写一百个 `-U__SSE2__`。

**顺带修掉的一个同类谎言**：`nanbeige` 的 `RMI_ORACLE_SIMD=1` 模式号称「SIMD」，
但源码级的开关是**无条件**打上的 ⇒ 那个「SIMD」构建其实仍然是标量回退。
现在 `SIMD` 模式会先还原那层开关。

**机器对账**：`scripts/oracle_scalar_audit.py`（CI 里跑，job `oracle-scalar-audit`）
—— 规则就两条：编 ggml 的 builder 要么用共享开关，要么进脚本里那份**冻结**的
`EXCEPTIONS` 名单（每条写清楚「它的记录是在 aarch64 上取的，x86 上编的是 SSE2
oracle」）；`tools/oracle/shared/` 之外不许再出现第二份内联开关。
⇒ 名单现在有 17 条（`dory` / `ernie_image` / `gemma4`×2 / `holo4/27b` /
`iq_types` / `lfm2moe` / `longcat` / `mellum` / `minicpm5_moe` / `minicpmv` /
`nemotron3_nano` / `ovisocr3` / `qwen3_tts` / `qwen_drive` /
`qwen_image_2_1` / `z_image`）。其中 `ernie_image` / `z_image` /
`qwen_image_2_1` 编的是 stable-diffusion.cpp 的 **ggml 子模块** ⇒ 源码级开关要
打在子模块那棵树上，尚未接线。

⇒ **教训**：
1. **一个会被头文件抵消的标志，不是开关，是注释** —— 判据只有一个：预处理后的
   TU 里还有没有那些 intrinsics。
2. **「可选模式」最容易变成谎言**：默认档要保住已记录的基准（所以标量模式仍是
   可选），但可选模式本身必须**真的**是它自称的那个东西。
3. **口径要有一份，且要有机器盯着**：五份逐字相同的 shell 片段不是「一致」，
   是「暂时一致」；本轮把它们收成一份，再用一道 CI 门禁挡住第二份。

**关联**：`tools/oracle/shared/{scalar_oracle.sh,scalar_sse2.py,build_llama_oracle.sh}`、
`tools/oracle/{nanbeige,jina_bert_v2,holo4,intern_decision,physbrain,pr169,zdt,qwen35,sage_a15}/`、
`scripts/oracle_scalar_audit.py`、`.github/workflows/ci.yml`、
`docs/develop/REFERENCE_IMPLEMENTATIONS.md`。
### 4.88 F16 投影的「激活保持 F32」这条策略，原来没人盯：加一条**穷尽**的回归测试

**这件事为什么重要**：Sophon Talker 的贪心语音 ID 依赖激活的舍入方式 ⇒ 它是仓库里
唯一一个调用 `Qwen3Model::use_f32_f16_activations()` 的地方 ⇒ 那条策略一旦漏掉某个
投影，Talker 的输出就会变，而**没有任何测试会红**。

**策略本身是全的**（`src/models/qwen3/trunk/weights.rs`）：注意力
（`wq/wk/wv/wo`）、FFN（`w_gate/w_up/w_down`）、MoE 专家
（`moe_gate/moe_up/moe_down`）、输出投影（`output`）与分类头（`cls_score`）
都调了 `kernel.use_f32_activation()` ⇒ F16 kernel 从 `PreparedF16` 变成
`F32WhenUnbatched` ⇒ `keeps_f32_activation()` 为真。

**缺的是测试**：那条策略是一个**手写的字段清单**，而 `Qwen3LayerWeights` 是会长的
（新增一个投影字段 ⇒ 清单不会自动跟着长 ⇒ 新字段默默落在策略之外 ⇒ 它的激活被舍入到
F16 ⇒ Talker 的语音 ID 变 ⇒ 没人知道）。

**做法**（`src/models/qwen3/trunk/tests.rs`）：

1. `f16_weight(n_in, n_out, seed)` —— 与既有的 `f32_weight` 并列的 F16 fixture
   （`crate::ops::f32_to_f16` 转出来的小端字节 ⇒ `QuantizedTensor::from_bytes`
   的 F16 分支 ⇒ `F16Kernel` ✓）。
2. `f16_model()` —— 一份**穷尽**的 `Qwen3LayerWeights` 字面量：注意力、FFN、
   一个 MoE 专家（`moe_gate/moe_up/moe_down` 都有）、输出投影与 `cls_score`
   全是 F16。**穷尽在这里是编译期检查**：`Qwen3LayerWeights` 新增字段 ⇒ 这个字面量
   编译不过 ⇒ 新字段不可能悄悄绕过策略（要绕过就得改这个 fixture，而改动的
   地方写着「新增字段会在这里断」）。
3. `f16_projections_keep_f32_activations` —— 先断言策略**之前**每个 F16 投影的
   `keeps_f32_activation()` 为假（否则这条测试会在「策略本来就是空的」时也绿），
   调 `use_f32_f16_activations()` 之后**逐项**断言为真。

**验证过它抓得住**：把策略里的 `cls_score` 与 `moe_up` 两段删掉 ⇒ 测试立刻红在
`moe_up[0] must keep the F32 activation` ⇒ 还原后绿 ✓。

**放哪儿**：qwen3 trunk 的 `tests.rs`（策略的家 ✓，`f32_weight` 等 fixture 也在那儿 ✓），
而不是 Sophon 那个模块 —— 那边的 fixture 要重建一遍才有同等覆盖 ✗。
Talker 那一行调用点加了注释，指回这条测试 ✓。

⇒ **教训**：**「一份手写的字段清单」就是一条没有护栏的策略**。它的正确性不该靠
「写的时候记得全」，而该靠**新增字段编译不过**——枚举本身要是穷尽的，
这样「漏了一个」与「多了一个」都会在编译期说话。

**关联**：`src/models/qwen3/trunk/tests.rs`、`src/models/qwen3/trunk/weights.rs`、
`src/models/sophon_realtime/talker.rs`、`src/ops/kernel/f16/mod.rs`、

### 4.89 三个 Qwen3-VL 开关在四个地方各读一遍：「什么算开」这条规则也要只有一份

**问题**：`qwen3vl.weight_only_projections` / `qwen3vl.vulkan_f32_kv` /
`qwen3vl.compensated_rms_norm` 这三个开关是 GGUF metadata，它们在**四个**地方被读到
—— 权重路径（`uses_weight_only_projections`）、session 的设备分发、Vulkan 的
`dense_shape`，以及 Sophon Talker 的 metadata 包装器。每个地方都自己写了一遍
「只有布尔 `true` 才算开」：

```rust
matches!(source.metadata("qwen3vl.weight_only_projections"), Some(MetaValue::Bool(true)))
```

⇒ **规则有四份**。改一次规则要改四个地方；漏一个地方，那个地方的语义就与其他三个
不同 —— 而这类差异**不会报错**，只会在某个模型上表现为「开关像是没生效」。

**做法**：`Qwen3VlSwitches`（`src/models/qwen3/trunk/config.rs`）—— 一个类型化的
配置，在**模型加载时解析一次**（`Qwen3Model::from_source` ✓），之后各处读的是
`model.switches.*` ✓。规则（只有布尔 `true`）住在 `enabled()` 这一个函数里 ✓。

⇒ 顺带得到一个**编译期**的性质：`Qwen3Model` 多了一个字段 ⇒ 任何手工构造
`Qwen3Model` 的地方（测试 fixture ✓、Sophon Talker ✓）都必须显式给出这组开关 ⇒
「忘了」从运行期的一条错误路径变成编译期的一条错误 ✓。

**注意**：Sophon Talker 的包装器（`src/models/sophon_realtime/mod.rs`）是**提供**这些
metadata 的一方（它按架构决定要不要回 `ENABLED` ✓），不是读的一方 ⇒ 它保持原样 ✓；
Talker 那一侧从包装器解析 ✓（`talker.rs` ✓）。

**测试**：`qwen3vl_switches_only_accept_the_boolean_true` —— 布尔 `true` 开 ✓；
`Bool(false)` / `Uint32(1)` / `String("true")` / 缺键 全是关 ✓。

**默认值判断**（`scripts/default_audit.py` 的 baseline ✓，`Qwen3VlSwitches` 记在
那里 ✓）：零值 = 三个开关全关 ✓ —— 这正是「metadata 里没有这些键」时的含义 ✓
⇒ 零值是**合法**的 ⇒ 派生的 `Default` 可以留 ✓（对比 `AukOptions` 那个
`sway_sampling_coef` 派生成 `None` 而入口要 `Some(-1.0)` 的反例 ✓）。

⇒ **教训**：**「什么算开」也是一份口径**，和「开关有哪些」一样。四处各写一遍
`matches!(..., Some(Bool(true)))` 看着无害，等价于把规则抄了四遍 —— 与 §4.84
（同一份名单抄三遍，三遍都不对）、§4.87（标量开关抄三份）是同一条规律：
**N 份副本就是 N 个会漂的地方**。
⇒ 差别只在于**漂了会不会被发现**：名单漂了会被对账门禁抓到 ✓，而「什么算开」漂了
只会在某个模型上表现为「开关像是没生效」⇒ 这一类更要收到一处 ✓。

**关联**：`src/models/qwen3/trunk/{config.rs,weights.rs,session.rs,tests.rs}`、
`src/vulkan/qwen3.rs`、`src/models/sophon_realtime/talker.rs`、
`docs/develop/TODO.md`（该条已结案并移出）。

### 4.90 第二批 builder 接上共享的标量开关：名单从 17 降到 12

§4.87 把「怎么编一个真的标量 oracle」收成一处（`tools/oracle/shared/scalar_oracle.sh`），
并把五个自带 `RMI_ORACLE_SCALAR` 的脚本接了过去 ✓。这一批把**另外五个**也接上：
`gemma4`（文本 + 音频两个脚本）、`mellum`、`qwen_drive`、`nemotron3_nano`。

⇒ `scripts/oracle_scalar_audit.py` 的 `EXCEPTIONS` 名单从 17 条降到 **12** 条 ✓：
`dory` / `ernie_image` / `holo4/27b` / `iq_types` / `lfm2moe` / `longcat` /
`minicpm5_moe` / `minicpmv` / `ovisocr3` / `qwen3_tts` / `qwen_image_2_1` /
`z_image`。

**每个脚本的改法都一样**（这也是它值得写下来的原因 ✓）：

```sh
scalar_cflags=
if [ "${RMI_ORACLE_SCALAR:-0}" = 1 ]; then
    scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "<checkout>" scalar)
    scalar_cflags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
else
    sh "$script_dir/../shared/scalar_oracle.sh" "<checkout>" default
fi
```

⇒ **默认档不动**（那些记录是在 SSE2 oracle 上取的，换默认等于换掉基准 ✓），
但默认档会把源码层的开关**还原** ⇒ 「先编标量、再编默认」的复跑不会悄悄换基准 ✓。

**两个脚本各自有个坑**：

- `nemotron3_nano` 的源码树是**解包出来的 tarball**（不是 git 检出 ✓）⇒ 开关打在
  `$work_dir/source` 那棵树上 ✓；它的脚本注释本来就写着「x86 这个构建只是为了能跑
  这次对照，不是为了逐位」✓ —— 现在它多了一个**真标量**的档 ✓。
- `gemma4` 的脚本是**克隆**到临时目录再编 ✓ ⇒ 开关要打在克隆出来的那棵树上 ✓
  （打在外面的检出上没用 ✓ —— 编的不是那棵树 ✓）。

**顺带发现：`-U__SSE2__` 这个标志现在是纯粹的伤害 ✓。** 源码级开关出现之前，
它多少能盖住几个 TU ✓；现在 ggml 那层由 `GGML_RMI_NO_SSE2` 管 ✓，而 llama.cpp
**自己的代码里根本没有 `__SSE2__` 那一档** ✓（整棵树里用这个宏的只有 vendored
的库 ✓）⇒ 这个标志对数值**没有任何影响** ✓ ⇒ 唯一的实际后果是 **vendored
miniaudio 编不过** ✓（它按架构而不是按宏决定 MP3 的 SIMD 路径 ✓ ⇒ 自己的检查
失败 ✓：`MA_DR_MP3_ONLY_SIMD used, but SSE/NEON not enabled` ✓）。
⇒ 共享 helper 里的 `-U__SSE2__` 去掉了 ✓；**顺带**那五个脚本的标量模式现在
**也能编 mtmd 工具** ✓（它们当初跳过去就是因为这个标志 ✓）⇒ 标量模式不只服务
文本路径 ✓。

⇒ **教训**：**一个曾经有用的标志，在它的问题被真正解决之后就成了纯负债** ✓ ——
没人再去问「它现在还有用吗」✓，于是它继续挡着别人的编译 ✓。判据是**它的效果**，
不是它的来历 ✓。

**留在名单里的两类**（理由也写在 `EXCEPTIONS` 里 ✓）：

- `ernie_image` / `z_image` / `qwen_image_2_1` 编的是 stable-diffusion.cpp 的
  **ggml 子模块** ⇒ 源码级开关要打在子模块那棵树上 ✓ —— 不是照抄能解决的 ✓；
- `iq_types` 是**故意**按主机 ISA 构建的（比的就是同 ISA 的 kernel ✓）⇒ 不改 ✓。

⇒ **教训**：「接共享开关」这件事的成本不在改代码 ✓，而在**每个脚本的构建树
在哪里** ✓ —— 同一个改法在五个脚本上要指向五个不同的路径 ✓（检出 ✓ / 克隆 ✓ /
解包 ✓）⇒ 所以这一批的 diff 看着像复制粘贴 ✓，实际上每个脚本都先确认了
「我要编的是哪棵树」✓ —— **开关打错树 = 什么都没发生，而且不报错** ✓。

**关联**：`tools/oracle/{gemma4,mellum,qwen_drive,nemotron3_nano}/`、
`scripts/oracle_scalar_audit.py`、`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、
`docs/develop/TODO.md`（名单由 17 改成 12 ✓）。

### 4.91 第三批 builder 接上共享的标量开关：名单从 12 降到 6

这一批接上六个：`dory` / `holo4/27b` / `minicpm5_moe` / `minicpmv` / `ovisocr3` /
`qwen3_tts` ⇒ `scripts/oracle_scalar_audit.py` 的 `EXCEPTIONS` 名单从 12 条降到
**6** 条 ⇒ **27 个 builder 里有 21 个在用同一份口径** ✓。

**这批的 checkout 又是四种不同的形态**（§4.90 说过「要指向的那棵树」才是成本 ✓）：

| 脚本 | 要编的是哪棵树 |
| --- | --- |
| `dory` | 解包/克隆出来的 `$work_dir/source` |
| `holo4/27b` | `$work_dir/llama.cpp` |
| `minicpm5_moe` / `minicpmv` | 解包出来的 tarball（`$src`） |
| `ovisocr3` | 克隆出来的 `$clone_dir` |
| `qwen3_tts` | 克隆出来的 `$build_dir` |

⇒ 每个脚本都先确认了「我要编的是哪棵树」✓ —— **开关打错树 = 什么都没发生，
而且不报错** ✓（§4.90 的教训在这一批又用上一次 ✓）。

**剩下六个，各有各的理由**（都写在 `EXCEPTIONS` 里 ✓）：

- `ernie_image` / `longcat` / `z_image` 编的是 stable-diffusion.cpp 的
  **ggml 子模块** ⇒ 源码级开关要打在**子模块**那棵树上 ✓ —— 不是照抄能解决的 ✓；
- `qwen_image_2_1` 编的也是 stable-diffusion.cpp 的 ggml（但不是子模块 ✓），
  它那条记录声称「scalar bitwise parity」✓ ⇒ 在 x86 上**这个声称不成立** ✓
  （SSE2 层还在 ✓）⇒ 已写进名单 ✓；
- `iq_types` 是**故意**按主机 ISA 构建的（比的就是同 ISA 的 kernel ✓）⇒ 不改 ✓；
- `lfm2moe` 的标志是 **MSVC 那一套**（`-DCMAKE_C_FLAGS_RELEASE="/fp:precise"` ✓）
  ⇒ 共享 helper 的 **GCC 风格**标志（`-U__ARM_NEON` / `-fno-tree-vectorize` ✓）
  套不上 ✓ ⇒ 要么给 helper 再加一套 MSVC 拼法 ✓，要么它单列 ✓ —— 现在单列 ✓。

**这一批当场抓到自己的一个 bug ✓**：`printf '\n' "$scalar_flags"`（我写模板时少了个
`%s` ✓）**打印的是字面的反斜杠 n** ✓ ⇒ 取出来的标志是**空的** ✓ ⇒ 标量构建照样编得出
来 ✓ ⇒ **但 SSE2 层还在** ✓ ⇒ 一切照常，**没有任何报错** ✓。

⇒ 是**量出来的**，不是看出来的 ✓：预处理后的 TU 里 `ggml_vec_cvar_f32` /
`ggml_vec_soft_max_f32` 的 SIMD 调用数是 **13 / 12** ✓（标量应当是 0 / 0 ✓）⇒
一查 `CMakeCache.txt`：`CMAKE_C_FLAGS:STRING=' '` ✓ ⇒ 一个空格 ✓ ⇒ 标志没进去 ✓。

⇒ 同一个错在**十个脚本**里 ✓（第二批 + 第三批各五个 ✓ —— 手写的那几个是对的 ✓，
模板生成的才有这个错 ✓）⇒ 全改了 ✓。

⇒ **教训**：
1. **「静默地什么都没发生」是这类工具最危险的失败模式** ✓ —— 开关打错树、
   标志取空、模式没进 ⇒ 三个都能编出一个**看起来正常**的二进制 ✓ ⇒ 只有**量**
   才能发现 ✓ ⇒ 所以「预处理后的 TU 里还有没有那些 intrinsics」这条判据
   （§4.85 起就在用 ✓）不是多此一举 ✓，它是**唯一**能发现这类错的手段 ✓；
2. **模板也会复制错误** ✓ —— 「抄一份会漂」不只发生在人抄的代码上 ✓，
   发生在**我写的模板**里也一样 ✓ ⇒ 所以模板产出的东西**也要量** ✓。

⇒ 于是审计脚本多了一条规则 ✓：**用了共享开关的 builder 不许用 `printf '\n'` 取
标志** ✓（要用 `printf '%s\n'` ✓）—— 这正是那条「用 helper 却仍然编出 SSE2
oracle」的路 ✓ ⇒ 机器挡住 ✓。

⇒ **教训**：**「接共享开关」这件事的清单是可以机器算出来的 ✓**（审计脚本 ✓），
但**接上去的难度取决于每个脚本的构建树形态 ✓** —— 五个脚本就有五种形态 ✓，
而每一种都要人看一眼「我指的是哪棵树」✓ ⇒ 这部分**没法自动化** ✓ ⇒ 只能靠
审计脚本把名单**显式化** ✓，让「还剩谁没接」随时可查 ✓。

**关联**：`tools/oracle/{dory,holo4/27b,minicpm5_moe,minicpmv,ovisocr3,qwen3_tts}/`、
`scripts/oracle_scalar_audit.py`、`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、
`docs/develop/TODO.md`（名单由 12 改成 6 ✓）。

### 4.92 「接上共享开关」不等于「接上共享口径」：helper 有三行标志，接了的人只取了两行

§4.91 把六个 builder 接上共享开关之后，**量**了一下 qwen3_tts 的标量构建 ⇒
预处理后的 TU 里 `ggml_vec_cvar_f32` / `ggml_vec_soft_max_f32` 的 SIMD 调用数是
**13 / 12** ✓（标量应当是 0 / 0 ✓）⇒ 而源码层的开关**确实打上了**
（`ggml/src/ggml-cpu/vec.h` 里有 `GGML_RMI_NO_SSE2` ✓）⇒ 那 SIMD 是**哪来的**？

⇒ 查 `CMakeCache.txt` ⇒ `CMAKE_C_FLAGS:STRING=' '` ✓ ⇒ 一个空格 ✓ ⇒ 标志没进去 ✓
⇒ 顺着查下去，发现**两个**问题 ✓：

**一、`printf '\n'`（少个 `%s`）⇒ 取出来的标志是空的 ✓。**
`scalar_flags=$(...)` 的内容对，但 `printf '\n' "$scalar_flags"` 打印的是**字面的
反斜杠 n** ✓ ⇒ 管道里没有内容 ⇒ `sed` 取不到东西 ⇒ `scalar_cflags` 是**空串** ✓。
⇒ 于是**一个空格**进了 `CMAKE_C_FLAGS` ✓ ⇒ 编译**照常成功** ✓ ⇒ 二进制**照常产出**
✓ ⇒ **SSE2 层还在** ✓ ⇒ **没有任何报错** ✓。

⇒ 同一个错在**十个脚本**里 ✓（第二批 + 第三批各五个 ✓ —— 手写的那几个是对的 ✓，
**我写的模板**才有这个错 ✓）⇒ 全改了 ✓。

**二、更要命的：helper 的标志有**三行**，而这十个脚本只取了两行 ✓。**

| 行 | 内容 | 少了会怎样 |
| --- | --- | --- |
| 1 | `-DGGML_RMI_NO_SSE2 -ffp-contract=off` 等 | 源码层开关不生效 |
| 2 | `-fno-tree-vectorize` | 编译器自动向量化 |
| **3** | **`-DGGML_NATIVE=OFF -DGGML_AVX2=OFF …`（ggml 的 ISA 开关）** | **AVX2 层还在 ⇒ 不是标量 oracle** |

⇒ 第 3 行才是**关掉 ggml 自己的向量后端**的那一行 ✓ —— `GGML_NATIVE=OFF` 少了它，
cmake 照样传 `-march=native` ⇒ **基准 TU 里的 `#if defined(__AVX2__)` 分支照编** ✓
⇒ 那 13 / 12 个 SIMD 调用就是这么来的 ✓。

⇒ 而 helper **从来没说过要取第 3 行** ✓ —— 它的注释只写了「line 1 / line 2 /
line 3」✓，**没说 caller 必须取** ✓ ⇒ 抄的人自然只抄了「标志」那两行 ✓
⇒ **这就是 §4.87 的老问题又长了一只手**：不是「抄了一份口径」，是「**抄了口径的一半**」✓。

⇒ ⇒ **全仓库 21 个用 helper 的脚本，只有一个（`shared/build_llama_oracle.sh`）
真的取了第 3 行** ✓ —— 其余 20 个分成两类 ✓：

- **13 个自己抄了一份 ISA 列表**（`dory` / `gemma4`×2 / `mellum` / `nemotron3_nano` /
  `ovisocr3` / `qwen35` / `qwen_drive` / `holo4/27b` / `minicpm5_moe` /
  `minicpmv` / `qwen3_tts` / `sage_a15`）⇒ 抄的那份**还各不相同**
  （`nemotron3_nano` 的少了 `AMX` / `AVX512_VBMI` / `AVX512_VNNI` / `AVX_VNNI`
  / `CPU_ALL_VARIANTS` ✓ —— 也就是说**它的标量构建其实一直不是标量的** ✓）；
- **8 个（`holo4` / `intern_decision` / `jina_bert_v2` / `nanbeige` / `physbrain` /
  `pr169` / `sage_a15` / `zdt`）取了第 3 行** ✓ —— 这才是对的写法 ✓。

⇒ **修法**：helper 的第 3 行是**基线** ✓，各 builder 自己那份**留着** ✓ ——
因为它们那份全是 `=OFF` ✓ ⇒ 两份取**并集** ⇒ **只可能更严，不可能更松** ✓
⇒ 一个 builder 少抄一个开关，**不会**让它的标量构建比别人的松 ✓ ⇒ 这才是
「一份口径」该有的形状 ✓（不是「不许有第二份」，是「**第二份只能更严**」✓）。

⇒ 同时给 helper 的第 3 行**补上 `-DGGML_NATIVE=OFF`** ✓ —— 之前它不在里面，
是因为 8 个用对的 builder **自己**都写了这一行 ✓ ⇒ 现在 helper **自足** ✓
（新接的 builder 不用再自己知道这件事 ✓ ⇒ §4.91 那张表里「五种树形态」的
成本**又降了一点** ✓）。

⇒ **审计脚本因此多两条规则** ✓（都在 `scripts/oracle_scalar_audit.py` ✓）：
1. **不许用 `printf '\n'` 取标志** ✓ —— 那条「用了 helper 却仍然编出 SSE2 oracle」
   的路 ✓；
2. **用了 helper 就必须取第 3 行** ✓ —— 那条「用了 helper 却仍然编出 AVX2 oracle」
   的路 ✓。

⇒ ⇒ **教训**：**「开关打上了」不等于「开关生效了」✓** —— 源码层改了、命令行的
标志没进去、ISA 的开关没取 ⇒ 三个都能编出一个**看起来正常**的二进制 ✓。
⇒ 唯一的判据是**量**：预处理后的 TU 里**还有没有那些 intrinsics** ✓。
⇒ 而**判据要能自动化** ⇒ 所以那两条规则才写进审计脚本 ✓ —— 不然下一批
「照着模板抄一遍」的时候，又会抄漏一行 ✓。

**关联**：`tools/oracle/shared/scalar_oracle.sh`、`scripts/oracle_scalar_audit.py`、
`tools/oracle/{dory,gemma4,mellum,nemotron3_nano,ovisocr3,qwen35,qwen_drive}/`、
`tools/oracle/{holo4/27b,minicpm5_moe,minicpmv,qwen3_tts,sage_a15}/`、
`docs/develop/REFERENCE_IMPLEMENTATIONS.md`。

### 4.93 「ggml 是子模块」这个障碍，是一句**没有验证过的话**——查一下，路径根本不变

`EXCEPTIONS` 里那三条理由一直这么写着：**「编的是 stable-diffusion.cpp 的 ggml
*子模块* ⇒ 源码级开关要打在子模块那棵树上，尚未接线」** ⇒ 读起来像是个**结构性的
困难** ⇒ 于是谁也没去接 ⇒ 它在名单上待了三个批次。

⇒ **查一下，五分钟**：

- 开关脚本找的是 `<root>/ggml/src/ggml-cpu/vec.h` ⇒（`scalar_sse2.py` 的 `GUARDS`）；
- stable-diffusion.cpp 的 ggml 子模块**正好在** `<sd.cpp>/ggml` ⇒ ⇒
  **同一个相对路径** ⇒ ⇒ ⇒ **helper 一行都不用改** ✓；
- 守卫的形状也一样 ⇒：`git ls-tree <sd.cpp pin> ggml` 拿到子模块的 commit ⇒
  `git show <commit>:src/ggml-cpu/vec.h | grep -c 'defined(__SSE2__)'`
  ⇒ 三个 pin（`89c4413f` / `8e800cef` / `4bf5f600`）**全是 vec.h 里 1 处、
  vec.cpp 里 4 处** ⇒ ⇒ ⇒ 补丁脚本那句 `replace("defined(__SSE2__)", MARKED)`
  直接适用 ✓。

⇒ ⇒ **`ernie_image` / `longcat` / `qwen_image_2_1` / `z_image` 四个都接上了** ✓
⇒ `EXCEPTIONS` 从 6 条降到 **2** 条 ⇒ **27 个 builder 里 25 个在用同一份口径** ✓
（只剩 `iq_types` —— **故意**按主机 ISA 构建 —— 和 `lfm2moe` —— 标志是 MSVC 那一套）。

⇒ **这四个里 `z_image` 最糟** ⇒ 它的 cmake 里**一份 ISA 列表都没有** ⇒ ⇒
它的「标量构建」**带着 AVX2** ⇒ ⇒ ⇒ 它那条记录里的位级结论**只对 aarch64 那次
取数成立** ✓（这一条原来写对了，但理由写错了 ⇒ 真正的理由是「它连 ISA 都没关」，
不是「子模块没法接」✓ ⇒ 理由写错 ⇒ 修法也会错 ⇒ ⇒ ⇒ **理由得是查过的**）。

⇒ **实测**（2026-12-30，x86-64 / gcc，sd.cpp `97d29908` + ggml `8e800cef`）：
`z_image` 的标量构建 ⇒ 缓存里 `CMAKE_C_FLAGS` 有 `-DGGML_RMI_NO_SSE2` ✓、
`GGML_NATIVE` / `GGML_AVX2` / `GGML_FMA` / `GGML_AMX` / `GGML_SSE42` /
`GGML_CPU_ALL_VARIANTS` 全是 `OFF` ✓ ⇒ 预处理后的 TU 里
`ggml_vec_cvar_f32` / `ggml_vec_soft_max_f32` 的 SIMD 调用数 **0 / 0** ✓
⇒ **真的是标量** ✓。默认档（记录取数用的那一档）一个字节没动 ✓。

⇒ ⇒ **教训**：**「尚未接线」这种话，如果不标成「待验证的假设」，它就会变成
「谁都不用去看」的理由** ✓ —— §4.87 说的是「N 份副本就是 N 个会漂的地方」✓，
这里得补一句：**「N 个说不清的地方，就是 N 个没人去的地方」** ✓ ⇒ ⇒ ⇒
所以 `EXCEPTIONS` 里的每一条理由都该是**查过之后**写下来的 ✓，
而不是「大概是这么回事」✓ —— 否则它会挡住真正该做的事 ✓。

**关联**：`tools/oracle/{ernie_image,longcat,qwen_image_2_1,z_image}/`、
`scripts/oracle_scalar_audit.py`、`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、
`docs/develop/TODO.md`（名单由 6 改成 2 ✓）。
### 4.94 Wan2.1 默认档又排除了三条路：注意力的共享内存、投影的提交、CFG 的批处理

这一轮先在新 main 上把默认档（832×480 / 81 帧 / 1 步）重新量了一遍
（`RMI_WAN_STEP_TIME=1`）：去噪一步 **157.67 s**（自注意力 **96.41 s**、投影 **53.62 s**、
交叉注意力 5.52 s、主机侧 2.12 s）＋ VAE 解码 **116.67 s** ＋ 前置约 15 s ⇒ 墙钟
**291 s**，成片 SHA-256 仍是 `35a27e528802f9a6`。50 步时去噪占 97%，所以只有去噪的
大头有账可算。三条看起来最有希望的路都量了，**都是负的**，而且成片逐位不变。

**① 注意力：把 `query_stage` 从共享内存去掉、query 直接从 arena 读。**
multi 变体（6 warp × 8 query，GROUP=48）的共享内存是 48 000 B，设备上限 49 152 B ⇒
**每个 SM 只放得下 1 个 workgroup**。`query_stage`（GROUP × 512 B = 24 576 B）是最大
的一块 ⇒ 去掉它之后共享内存 23 424 B ⇒ 每 SM 2 个（occupancy 2×）。⇒ **但自注意力
9.58 s → 20.73 s（慢 2.16×）**：去掉之后每轮（32 个 key）每 lane 要读 `QUERIES/4 × 4`
= 8 个 float 的 query ⇒ 每 warp 每轮 32 KB，与 K/V 的 32 KB/轮 同量级 ⇒ L1 命中也
扛不住。⇒ **query 必须住在共享内存里**；而保留它时 GROUP 的上限就是
(49 152 − 16 384) / 656 = **49 ⇒ 48 已经顶满** ⇒ 共享内存是硬约束，不是可调参数。

**② 投影：打包投影的行批次 4 096 → 8 192。** 每步的提交次数减半（默认档 8 块 → 4 块）
⇒ 投影 **52.38 s → 51.08 s（-2.5%）**、21 帧口径 15.43 → 14.97 s ⇒ 哈希不变（打包
kernel 与行数无关），但收益太小而 arena 的 input 区域翻倍（+168 MB）⇒ 不保留。
⇒ 顺带量出**每次提交约 1.4 ms**（不是以为的 20 ms）：投影的 52 s 是设备计算本身
（1536×1536 的 qkv 三投影约 **1.03 T MAC/s**，bench 是 1.5）。

**③ CFG 批处理：两个分支的自注意力合成一次 dispatch。** 给在线注意力 kernel 加了
batch 维（`z` 维 = heads × batch，push constant 加 4 个 batch 步长，batch=1 时逐位不变），
单元测试验过「batch=2 与两次 batch=1 逐位相同」⇒ **自注意力 9.58 s → 10.29 s（慢 7%）**。
⇒ **注意力本来就是带宽受限的**：两个分支同时读两倍的 K/V，同一个 head 的 L2 复用被破坏
⇒ 填进来的「空闲」被多出来的带宽吃掉。

**GPU 利用率的时间线**（0.4 s 采样 + 日志时间戳对齐）把空闲定位了：去噪一步**中位 86%**
（均值 69%）、**VAE 解码中位只有 66%**（均值 59%）⇒ 设备空转的 34%（约 40 s）**全在 VAE
解码的主机侧**（`normalize` 两次 6.99 + 7.13 s、上采样搬移 9.17 + 1.75 s、加 1.38 s 与
卷积的读写）。这些**已经多线程 + NEON**，剩下的成本是逐元素的 `expf` 必须与平台 libm
逐位一致 ⇒ 逐位契约下不可动。VAE 的「拼接」也量了：`[CONV-SHAPE]` 的 join 合计
**2.09 s**（21 帧口径）⇒ 比之前估的小一个量级 ⇒ 「拼接 + 写进设备合成一处」不值得做。

⇒ **结论**：在「成片逐位不变」的契约下，默认档剩下的空间在**投影 kernel 的算术效率**
（1.03 vs 1.8 T MAC/s）与**注意力的 kernel 效率**（2.05 T MAC/s）——两者都要动 kernel 的
算术，不能动调度。要放开逐位契约的话，TODO-152（F32 投影的批次 ⇒ 23%）与注意力的分块
（flash 式，GROUP 可放大）才是大头的入口。数字都记在 TODO-151 里。

### 4.95 注意力的 query 暂存成 F16：分组从 48 个到 80 个，自注意力快了 21%

§4.94 那三条路都是负的，第四条不是：**注意力的 query 不必以 F32 住在共享内存里**。

**问题**：multi 变体（6 warp × 8 query，GROUP=48）的共享内存是 48 000 B，设备上限
49 152 B ⇒ **每个 SM 只放得下 1 个 workgroup**。`query_stage`（GROUP × 512 B =
24 576 B）是最大的一块 ⇒ 它决定了一个 workgroup 能拥有多少 query ⇒ 而**注意力是带宽
受限的**：每个 workgroup 读整个 K/V（默认档 33.5 MB），683 个 workgroup × 12 个头
⇒ 每次调用 275 GB ⇒ 分享这份读取的 query 越多越好。⇒ GROUP 的上限是
(49 152 − 16 384) / 656 = **49** ⇒ 48 已经顶满 ⇒ 共享内存是硬约束。

**做法**：query 暂存成 **F16**（每 query 256 B）⇒ 共享内存 42 112 B（GROUP 64）、
48 512 B（GROUP 80，10 warp）⇒ **每个 SM 仍然是 1 个 workgroup，但那个 workgroup
拥有 80 个 query 而不是 48 个** ⇒ K/V 的读取降到 48/80 = **0.6 倍**。

**新 pipeline**：F16 的 query 是**舍入过的** ⇒ 它是**自己的 pipeline**
（`attention_online_multi_f16`），不是共享 kernel 的改动 ⇒ **别的模型一个字没动**
（它们的 query 仍是 F32，守卫与数字都不变）⇒ 只有 Wan 用它。

**数字**（默认档 832×480 / 81 帧 / 1 步）：

| 段 | 之前 | 之后 |
| --- | ---: | ---: |
| 自注意力 | 96.02 s | **75.69 s（-21.2%）** |
| 投影 | 52.38 s | 52.75 s |
| 交叉注意力 | 5.48 s | 5.40 s |
| VAE 解码 | 117.87 s | 117.92 s |
| **墙钟** | **290.06 s** | **271.14 s（-6.5%）** |

21 帧 / 1 步：自注意力 9.58 → **8.50 s**，墙钟 65.65 → 65.85 s（小画布上注意力占比小，
所以墙钟几乎不动；大画布上注意力是 33% ⇒ 才有那 6.5%）。

**数值契约变了**（这一轮是**故意**变的）：

- 设备快路径把 query 舍入到 F16 ⇒ 成片**不再逐位相同** ⇒ 新的三个基线：
  默认档 **`017e9f1f8f31616f`**、21 帧 **`e2162cc621b1005d`**、96×64 / 9 帧 / 4 步的
  严格 Vulkan 档 **`2a7a93ee7e6feaf2`**。
- **对齐路径仍在**：CPU 路径一个字没动，它给出的就是逐位对齐的结果 ⇒ 要逐位对齐就
  走 CPU。
- 设备路径的守卫放宽 **8 倍**（`attention_matches_cpu_sampled_with_limit`）：F16 的
  query 让设备与主机的差到 1e-4 of the scale，而普通的守卫是 1e-5 ⇒ 8 倍之后离
  「坏实现」（1e-2）还有 26 倍。

**不劣化的证据**：

- 成片：新旧两个 21 帧成片的 **normalized_rmse 0.0054**（仓库的门槛是 0.03 ⇒ 余量
  5.5 倍）、**cosine 0.99995**、**41.6% 的像素完全相同**。
- 严格 Vulkan 档（96×64 / 9 帧 / 4 步）**跑通了**（守卫过）。
- 全量单测：**2806 过 / 6 失败** ⇒ 失败集合与改动前**逐项一致** ⇒ 别的模型没被牵连。

### 4.96 投影的 tile 从 16 个 token 加到 32 个，检查走线程池

这一轮接着 §4.95 的注意力，再拿两处。

**① 投影的 tile 从 16 个 token 加到 32 个**（`shaders/glsl/q4_k_weight_only_tiled.comp`）：
每个 workgroup 处理 16 个 token 与 64 列 ⇒ 每个 workgroup 要把整列的权重读一遍
（`n_in` 个权重）⇒ **token 越多，这份读取被摊薄得越薄** ⇒ 32 个 token 时每个权重服务
32 行而不是 16 行 ⇒ 投影 **52.75 s → 44.08 s（-16.5%）**（默认档 81 帧 / 1 步）。
共享内存从 10 240 B 涨到 12 288 B（激活那一半翻倍），仍在设备的余量里。
⚠️ **数字不变**：每行的归约顺序没动（k 的顺序），成片的三个 SHA-256 与 §4.95 之后的
那三个一样 ⇒ 别模型的对拍测试也一个没多失败。

**② 投影的「值是不是有限」检查走线程池**（`src/ops/float.rs` 的
`all_finite_parallel`）：一次投影要扫输入和三个输出，四千多行乘一千五百三十六列
⇒ 一次调用四千五百万个值 ⇒ 一次去噪一步一千一百多次调用 ⇒ **单线程扫它们是投影
时间的四分之一** ⇒ 改成八个线程各扫一段 ⇒ 21 帧口径的 `CHECK-PROFILE` 的 input 桶
**1019 ms → 238 ms**、group 桶 **16 820 ms → 6 822 ms**（两个数字来自同一台机器上
带 profile 的两轮）。⚠️ 这个检查是纯检查 ⇒ **一个数都没变**。

**合起来的数字**（默认档 832×480 / 81 帧 / 1 步）：

| 段 | 起点 | 现在 |
| --- | ---: | ---: |
| 自注意力 | 96.02 s | **76.21 s**（§4.95 的 F16 query） |
| 投影 | 52.38 s | **44.08 s** |
| 交叉注意力 | 5.48 s | 5.68 s |
| 主机侧 | 2.10 s | 2.13 s |
| VAE 解码 | 117.87 s | 118.04 s |
| **墙钟** | **290.06 s** | **265.41 s（-8.5%）** |

50 步端到端外推：**2.17 h → 1.82 h**。三个成片的 SHA-256 是 §4.95 之后的那三个
（默认档 `017e9f1f8f31616f`、21 帧 `e2162cc621b1005d`、严格 Vulkan 档
`2a7a93ee7e6feaf2`）⇒ 这一轮的两个改动**一个数都没动**。
全量单测：**2806 过 / 6 失败**，失败集合与改动前逐项一致。

### 4.97 主机侧的工作全部走线程池：默认档一步省下 25.7 s

§4.95 / §4.96 拿的是设备侧的两个大头。这一轮先把**主机侧**的账量出来：默认档（832×480 /
81 帧 / 1 步）的一步里，设备算完之后**主机还要做的事**有这些（`RMI_WAN_STEP_TIME=1` 的
`[HOST-PROFILE]`，同一台机器、同一份权重）：

| 主机侧的工作 | 一步 | 是什么 |
| --- | ---: | --- |
| 调制（layer_norm + 调制本身） | **9.40 s** | 每个 block 两次，每次 32 760 × 1 536 个元素 |
| 交叉注意力的 layer_norm | 2.61 s | 同上 |
| 两个 rms_norm | 1.97 s | 每个 block 三次 |
| RoPE | 1.51 s | 每个 block 两次 |
| gated_add（残差） | 0.72 s | 每个 block 两次 |
| **合计** | **16.21 s** | 一步 128 s 的 **12.6%** |

⇒ 这些全是**逐行**（或逐元素）的工作：行与行之间互不相干 ⇒ 线程池的线程一人一行 ⇒
**每一个元素拿到的数与单线程那次一样**（行内的顺序没动）。

**① 注意力的校验与扫描走线程池**（`src/ops/nn.rs` 的
`attention_row_on_cpu_with_pool` 与 `attention_matches_cpu_sampled_with_limit_and_pool`、
`src/ops/float.rs` 的 `all_finite_parallel`）：设备算完之后，**主机**要算三行完整的 CPU
参考注意力（一次调用就是一次对整个 key 历史的注意力 × 12 个头）并扫一遍输出的五千七百万
个值 ⇒ 这两件事都是**设备在等**的时候干的 ⇒ 按头分给线程池 ⇒ **自注意力
76.21 s → 70.31 s**（21 帧口径：8.61 s → 7.00 s）。

**② 投影的偏置加法走线程池**（`src/ops/nn.rs` 的 `add_bias_to_rows`）：偏置是一行宽的向量，
输出的每一行都要加上它 ⇒ 一次投影四千多万个元素 ⇒ **投影 44.08 s → 37.57 s**
（21 帧口径：13.15 s → 11.13 s）。

**③ Wan 的逐元素工作走线程池**（`src/models/diffusion/wan21/dit.rs`）：调制、layer_norm、
rms_norm、RoPE、残差加法都改成按行分给线程池 ⇒ **16.21 s → 4.01 s**。另外**调制不再
每次分配并清零一个 200 MB 的张量**（`modulated` 原来每次 `vec![0.0; …]`）⇒ 改成写进调用方
的缓冲（`Buffers` 里多三个缓冲）⇒ 分配量归零。

**合起来的数字**（默认档 832×480 / 81 帧 / 1 步）：

| 段 | §4.96 之后 | 现在 |
| --- | ---: | ---: |
| 自注意力 | 76.21 s | **70.31 s** |
| 交叉注意力 | 5.68 s | 4.86 s |
| 投影 | 44.08 s | **37.57 s** |
| 主机侧（残差那个桶） | 2.13 s | 0.77 s |
| 逐元素的主机工作 | 16.21 s | **4.01 s** |
| VAE 解码 | 118.04 s | 117.54 s |
| **墙钟** | **265.41 s** | **239.73 s（-9.7%）** |

50 步端到端外推（口径与前几轮一样：50 × 各段之和 + VAE）：**1.82 h → 1.61 h**；
按墙钟算（把逐元素的主机工作也算进去）是 **1.73 h**。

⚠️ **数字一个都没变**：并行的是**同一批行**（行内的顺序没动）⇒ 三个成片的 SHA-256 与
§4.95 之后的那三个一样（默认档 `017e9f1f8f31616f`、21 帧 `e2162cc621b1005d`、严格 Vulkan 档
`2a7a93ee7e6feaf2`）⇒ 严格 Vulkan 档（96×64 / 9 帧 / 4 步）**跑通了** ⇒ 全量单测
**2809 过 / 6 失败**，失败集合与改动前**逐项一致**（多了三个新单测：并行的两个 norm 与并行
的注意力参考都要与单线程那次**逐位相同**）。

### 4.98 投影的 tile 从 32 个 token 加到 64 个

§4.96 把投影的 tile 从 16 个 token 加到 32 个，这一轮再加到 64 个
（`shaders/glsl/q4_k_weight_only_tiled.comp` 与 `Q4_K_TILE_TOKENS`）：每个 workgroup 处理
64 个 token 与 64 列 ⇒ 每个权重服务的行数从 32 加到 64 ⇒ 每列权重的读取次数减半 ⇒
**投影 37.57 s → 35.07 s（-6.7%）**（21 帧口径：11.13 s → 10.47 s）。共享内存从
12 288 B 涨到 16 384 B（激活那一半翻倍），仍在设备的余量里。

⚠️ **数字不变**：每个输出元素的归约顺序（输入维度的顺序）没动 ⇒ 三个成片的 SHA-256 与
§4.97 之后的那三个一样 ⇒ 严格 Vulkan 档跑通（哈希不变）⇒ 全量单测 **2809 过 / 6 失败**，
失败集合与改动前逐项一致（一个登记共享内存大小的断言跟着改了）。

**默认档（832×480 / 81 帧 / 1 步）的累计**：

| 段 | 本轮开始（§4.95 之前） | 现在 |
| --- | ---: | ---: |
| 自注意力 | 96.02 s | **70.52 s** |
| 交叉注意力 | 5.48 s | 4.80 s |
| 投影 | 52.38 s | **35.07 s** |
| 主机侧（逐元素的工作另算） | 2.10 s | 0.77 s |
| VAE 解码 | 117.87 s | 117.00 s |
| **墙钟** | **290.06 s** | **236.72 s（-18.4%）** |

50 步端到端外推（口径与前几轮一样：50 × 各段之和 + VAE）：**2.17 h → 1.58 h**。

### 4.99 投影的 tile 加宽到 128 列：激活的读取次数减半

§4.98 把 tile 的行加到 64 个，这一轮把**列**加到 128 个
（`shaders/glsl/q4_k_weight_only_tiled.comp` 与 `Q4_K_TILE_COLS`）：workgroup 从 64 个线程
变成 128 个 ⇒ 每个 workgroup 处理 64 个 token 与 **128 列** ⇒ **激活的读取次数减半**
（激活是每个列块都要读一遍的那一份 ⇒ 列块少一半 ⇒ 读少一半）⇒ **投影
35.07 s → 32.01 s（-8.7%）**（21 帧口径：10.47 s → 9.56 s）。共享内存从 16 384 B 涨到
24 576 B，仍在设备的余量里。

**为什么是激活**：投影的每个 workgroup 要把整列的权重读一遍（`n_in` 个权重）并把整行 tile
的激活读一遍 ⇒ 每做一次 MAC 的字节数 = `0.5625 / TOKENS + 4 / COLS` ⇒ 行加到 64 时是
0.071 B/MAC，列加到 128 时是 **0.040 B/MAC** ⇒ 每一次 MAC 要搬的字节少了四成四。

⚠️ **列加到 256 反而更慢**（投影 9.56 s → 10.12 s，+5.9%）：共享内存到 40 960 B 之后每个
多处理器只放得下两个 workgroup ⇒ 占用率掉下来的损失大于省下的读取 ⇒ **128 列是甜点**。

⚠️ **数字不变**：每个输出元素的归约顺序没动 ⇒ 三个成片的 SHA-256 与 §4.98 之后的那三个一样
⇒ 严格 Vulkan 档跑通（哈希不变）⇒ 全量单测 **2809 过 / 6 失败**，失败集合逐项一致。

**默认档（832×480 / 81 帧 / 1 步）的累计**：

| 段 | 本轮开始（§4.95 之前） | 现在 |
| --- | ---: | ---: |
| 自注意力 | 96.02 s | **70.79 s** |
| 交叉注意力 | 5.48 s | 5.08 s |
| 投影 | 52.38 s | **32.01 s** |
| 主机侧（逐元素的工作另算） | 2.10 s | 0.77 s |
| VAE 解码 | 117.87 s | 116.84 s |
| **墙钟** | **290.06 s** | **234.50 s（-19.2%）** |

50 步端到端外推（口径与前几轮一样：50 × 各段之和 + VAE）：**2.17 h → 1.54 h**。

### 4.100 合并 main（#492..#511）之后：三个成片的哈希逐位不变，多格式的 tiled kernel 上重放 64×128 的 tile

这一轮结束前把 base 的 19 个提交合了进来（`1ab7e79a` → `6ca90702`）。base 恰好把
`tiled` 的权重投影 kernel **大改**成多格式（Q8_0 / Q5_K / Q6_K / Q4_K 共用一份
`word_at` 的取数），所以冲突解法是：**base 的新 kernel 一个字不动，我们的 64 token ×
128 列的 tile 重新落到它上面**（`TOKENS=64`、`COLS=128`、`local_size_x=128`、每 lane
16 token × 4 列 ⇒ 共享内存断言 24 KB、`manifest.sha256` 重生成）；操作符表里 base 新加的
`q8_matmul_cooperative_prefetch` 排在前面，我们的 `attention_online_multi_f16` 仍是最后
一个；COMPLETED_NOTES 的六节顺延成 §4.94–§4.99（base 原文在前，我们的节接在它之后，
下次再撞三方合并能自己对齐）。

**复核的结果**（合并之后重跑）：

- **三个成片的 SHA-256 逐位不变**：默认档 81 帧 `017e9f1f8f31616f`、21 帧
  `e2162cc621b1005d`、严格 Vulkan 档 `2a7a93ee7e6feaf2`——§4.95 之后的三个基线原样。
- 分段计时与合并前一致：自注意力 **70.18 s**、交叉注意力 4.73 s、投影 **32.48 s**、
  主机侧 0.75 s、VAE 解码 **115.87 s** ⇒ 墙钟约 235 s。
- **对齐路径（CPU）另跑了一遍**：96×64 / 9 帧 / 4 步的 CPU 成片
  `3f3933d038568d6c…`，与 oracle 库 `tools/oracle/wan21/q4_k_tiled.json` 记录的 CPU
  基线前缀一致 ⇒ CPU 路径从头到尾没被碰过。
- 全量单测 **2863 过 / 7 失败**：6 个是已知的失败集合（z_image ×2、gemma4 asr、yue2
  nar noise、attention_value、nemotron_h ssm_scan）；第 7 个
  `ops::matmul::neon_tests::the_two_f32_ggml_dots_are_different_orders` 是 **base 自己
  带进来的**——在 `origin/main`（`6ca90702`）的干净 worktree 里同样失败（aarch64 的
  NEON 归约与该测试的期望不符），与本分支的改动无关。
- PR 开出之后 main 又进了一个提交（`944118f4`，#499：集成测试的设备隔离，碰了
  `src/ops/float.rs` 与 `src/core/thread_pool.rs`）⇒ 又合了一次并复核：三个成片的
  SHA-256 **仍逐位不变**、分段计时一致（自注意力 70.62 s、投影 32.59 s、VAE
  116.10 s），全量单测 **2863 过 / 7 失败**（同样的 7 个）。

⚠️ **两个门禁**：tile 加到 64 个 token × 128 列之后，workgroup 是 **128 个线程**、共享
内存 **24 KiB** ⇒ 仓库的 shader 门禁（`scripts/vulkan-shaders.sh`）会为「workgroup 超过
64 线程」与「共享内存超过 Vulkan 保证的 16 KiB」报警 ⇒ 两个检查都加了
`q4_k_weight_only_tiled.spv` 这个名字，而**主机侧补上了设备门**
（`q4_k_tiled_workgroup_supported`：invocation 数与 workgroup 尺寸都要 ≥ 128）⇒ 跑不
了这个 workgroup 的设备拿到占位 shader、走普通投影（与共享内存那道门一样的降级），
不会在创建 pipeline 时炸掉整个设备路径。
⇒ 同一个 token 数的抬高还带来一个连带后果：**启用 tiled 的门槛跟着涨**
（`rows >= Q4_K_TILE_TOKENS`）⇒ 那个设备测试的行数从 33 改成 **65**（两个 tile 块 +
一行尾巴，与旧参数下「2×16+1」的覆盖意图一样）。

### 4.101 名单上最后那条「标志是 MSVC 那一套」是**症状**不是原因：那个脚本在别的编译器上**根本编不出来**

`EXCEPTIONS` 里最后一条非故意的例外是 `lfm2moe`，理由写的是「它的标志是 MSVC
那一套 ⇒ 共享 helper 的 GCC 风格标志套不上」⇒ 读起来像**环境差异** ⇒ 于是它
一直单列 ⇒ 名单就永远停在这儿。

⇒ **把那条理由当真的，去读那个脚本**：

```sh
-DCMAKE_C_FLAGS_RELEASE="/fp:precise" \
-DCMAKE_CXX_FLAGS_RELEASE="/fp:precise" \
```

⇒ `/fp:precise` 是 **MSVC 的拼法** ⇒ gcc 不认 ⇒ **gcc 直接拒绝这个 flag**
⇒ ⇒ ⇒ **这个脚本在非 MSVC 的机器上根本编不出来** ⇒ ⇒ ⇒ 什么「共享 helper 的
GCC 风格标志套不上」——**它自己的 GCC 风格拼法也没有** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒

⇒ 而它的 README 早就写清楚了：**真正承重的标志是 ggml 的 ISA 开关**
（`GGML_AVX2=OFF` / `GGML_FMA=OFF` / `GGML_F16C=OFF` + `GGML_NATIVE=OFF` ✓），
`/fp:precise` 只是「不许把 `a*b+c` 合成 FMA」这条契约的 **MSVC 拼法** ✓ ⇒
gcc/clang 的同一契约叫 **`-ffp-contract=off`** ✓ ⇒ ⇒ **而共享 helper 已经带了它** ✓.

⇒ ⇒ **所以真正缺的不是「MSVC 那一份标志」，是「helper 自己只会一种拼法」**
⇒ ⇒ 这是本轮主题（N 份口径 ⇒ N 个会漂的地方）的最后一处残留 ✓：
**helper 少了 MSVC 这一份** ✓ ⇒ ⇒ ⇒

⇒ **改法**：helper 按编译器给三套拼法 ✓：

| 编译器 | 第 1 行（源码层开关要的定义 + 不许合成 FMA） | 第 2 行（关自动向量化） |
| --- | --- | --- |
| MSVC (`cl.exe`) | `/U__ARM_NEON /U__ARM_NEON__ /DGGML_RMI_NO_SSE2 /fp:precise` | `/Qvec-` |
| clang（含 clang-cl） | `-U__ARM_NEON -U__ARM_NEON__ -DGGML_RMI_NO_SSE2 -ffp-contract=off` | `-fno-vectorize -fno-slp-vectorize` |
| gcc | 同上 | `-fno-tree-vectorize` |

⇒ **clang-cl 归 clang 那一档** ✓ —— 它的横幅里写着 `Target: ...-msvc` ✓，但它
**认 gcc 风格的 flag** ✓ ⇒ ⇒ 用 MSVC 那套反而会坏 ✓ ⇒ ⇒ 所以判据是「横幅里有没有
`Microsoft`」✓（`cl.exe --version` 仍然先打自己的横幅 ✓）。

⇒ `lfm2moe` 那边：`/fp:precise` 改成**按编译器选** ✓，并接上共享开关 ✓。

⇒ ⇒ **复现检查**：**gcc 上 helper 的输出与改前逐字相同** ✓ ⇒ ⇒ ⇒ 现在在共享
开关上的 27 个 builder 的构建**一个字节都不受影响** ✓ ⇒ ⇒ （MSVC 那一档是新
加的分支 ⇒ 不影响任何现有路径 ✓）。

⇒ ⇒ **还有一件要说清楚的事**：`CMAKE_C_FLAGS_RELEASE` 是**设置**而不是**追加** ⇒
⇒ 它会**替换掉** cmake 默认的 release 标志（gcc 的 `-O3 -DNDEBUG` / MSVC 的
`/O2 /Ob2 /Oi`）⇒ ⇒ ⇒ **记录用的那次构建是「无优化」编出来的** ✓ ⇒ ⇒ ⇒ ⇒
⇒ 所以移植到 gcc 时**必须保持同一个优化级别**（`-O0` ⇒ 等价）✓ ⇒ ⇒ ⇒ 不然
「同一份记录」就不是同一份了 ✓ ⇒ ⇒ ⇒（这一条写进了脚本的注释 ✓）。

⇒ ⇒ **实测**（2026-12-30，x86-64 / gcc，pin `749f688f`）：`lfm2moe` 的标量构建
⇒ 缓存里 `CMAKE_C_FLAGS` 有 `-DGGML_RMI_NO_SSE2` ✓、`GGML_NATIVE` / `GGML_AVX2` /
`GGML_FMA` / `GGML_AMX` / `GGML_SSE42` / `GGML_CPU_ALL_VARIANTS` 全 `OFF` ✓ ⇒
预处理后的 TU 里 `ggml_vec_cvar_f32` / `ggml_vec_soft_max_f32` 的 SIMD 调用数
**0 / 0** ✓ ⇒ **真的是标量** ✓ ⇒ ⇒ （这脚本之前在本机**连编都编不出来** ✓）。

⇒ ⇒ **顺带修掉名单上唯一剩下的那条理由**：`iq_types` 那条写的是「recorded on
aarch64, an SSE2 oracle on x86-64」⇒ ⇒ ⇒ 而它的 README 说得很清楚：它**故意**
用 `GGML_NATIVE=ON` 比**同 ISA** 的 kernel ⇒ ⇒ ⇒ **x86 上比的是 x86 AVX2** ⇒ ⇒ ⇒
⇒ ⇒ **「SSE2 oracle」这个说法是抄错的** ⇒ ⇒ ⇒ 改成查过的说法 ✓ ⇒ ⇒ census 的
措辞也从「SSE2 oracle」改成「不在共享开关上」✓（例外项未必是 SSE2 的 ✓）。

⇒ ⇒ **名单**：28 个 oracle builder，**27 个**在共享开关上 ⇒ 剩 1 条例外
（`iq_types`，**故意**的 ✓）⇒ ⇒ ⇒

⇒ ⇒ **教训**：**「在这个环境上编不出来」本身就是一个 bug** ⇒ ⇒ 它却被记成
「环境不一样」的例外 ⇒ ⇒ ⇒ 而 §4.93 已经说过：**例外一旦写成「大概是这样」，
它就会变成「谁都不用去看」的理由** ⇒ ⇒ ⇒ 两个教训叠在一起就是这一条 ⇒ ⇒ ⇒
⇒ ⇒ ⇒ **所以每条例外的理由都该是「查过之后」写下来的，而且要能回答
「那它为什么不接？」** ⇒ ⇒ ⇒ —— `lfm2moe` 的答案不是「不接」，是「**接不了**」
⇒ ⇒ ⇒ 而「接不了」是可以修的 ✓ ⇒ ⇒ ⇒

**关联**：`tools/oracle/shared/scalar_oracle.sh`、
`tools/oracle/lfm2moe/build_lfm2moe_oracle.sh`、`scripts/oracle_scalar_audit.py`、
`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、`docs/develop/TODO.md`
（名单由 2 改成 1 ✓）。

### 4.102 那把逐位对照的尺子**一直是坏的**：oracle 少了一句 `ggml_cpu_init()`，于是每一次比较都是「参考说 0」

TODO-130 说 IQ1_M / IQ1_S 的贪心序列与参考不同 ⇒ 要查 ⇒ 而仓库里**已经有**一把
逐位对照的尺子：`tools/oracle/iq_types/iq_types_oracle.c`（它链 llama.cpp 的
kernel，把同一批 super-block 分别推过参考与本仓库的 AVX2/NEON 端口，要求 f32
的位相同）⇒ ⇒ ⇒ 拿它来查就行了 ⇒ ⇒ ⇒

⇒ **它对任何输入都回答 0** ⇒ ⇒ ⇒ 而仓库那一侧给出 113.89209 ⇒ ⇒ ⇒

⇒ **根因**：x86 上 ggml 把 f16 转 f32 走**查表**（`ggml_table_f32_f16`，256 KB），
那张表是 `ggml_cpu_init()` 填的 ⇒ ⇒ **没调它 ⇒ 每个 f16 都读成 0** ⇒ ⇒ 而这七个
IQ 类型**每一个**都用 f16 的块 scale ⇒ ⇒ ⇒ **整条点积被乘成 0** ⇒ ⇒ ⇒

⇒ 而且它失败的样子是**冤枉人**的：

```text
assertion `left == right` failed: iq2_xxs: AVX2 must match llama.cpp oracle bit-for-bit
  left: 1122224320
 right: 0
```

⇒ 读起来像「仓库的 kernel 错了」⇒ 而错的是**尺子** ⇒ ⇒ ⇒ 而且这条测试是
`#[ignore]` 的 ⇒ **CI 从来没跑过它** ⇒ ⇒ ⇒ ⇒ 「我们和 llama.cpp 逐位一致」这句话
**从来没有被验证过** ⇒ ⇒ ⇒

⇒ **修好之后**（补一句 `ggml_cpu_init()`）：七个类型**全部**逐位一致 ✓
（iq2_xxs `42e3c8c0`、iq1_s `4405d34e`、iq1_m `c5fa6dd8` …）⇒ ⇒ ⇒

⇒ ⇒ **顺带补上一件没人比过的事**：**dequant 之前根本没有对过** ⇒ ⇒ llama.cpp 的
`dequantize_row_iq1_s` / `_iq1_m`（住在 ggml-quants.c，也就是 base 库里）⇒ ⇒
新增 `iq_dequant_oracle` ⇒ ⇒ ⇒ **16384 个元素逐位一致**（iq1_s 与 iq1_m 各）✓ ⇒ ⇒ ⇒
⇒ 这两个类型的 scale 是**藏在块里的**（IQ1_M 由四个 nibble 拼出来，IQ1_S 是 3 位
加一个符号位）⇒ ⇒ ⇒ 读错 scale 是**系统性**错误，不是舍入差 ⇒ ⇒ ⇒

⇒ ⇒ ⇒ **端到端的本地复现**：本机就有 Qwen3-0.6B 的 UD-IQ1_M / UD-IQ1_S 导出 ⇒ ⇒
三条腿（官方 PyTorch / 本仓库 / llama.cpp）⇒ ⇒ ⇒ **Q4_0 对照组三条腿全同** ✓ ⇒ ⇒ ⇒
⇒ **1 bit 的两档：llama.cpp 自己也不复现官方实现**（`17 + 25 =` 的第一个 token：
官方 `16`、本仓库 `3253`、llama.cpp `8294`）⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **不是本仓库的 kernel 错** ⇒ ⇒ ⇒
⇒ ⇒ ⇒ ⇒ 而且**仓库的 GPU 路径也已经排除**：Vulkan 的 IQ1 matmul 与 CPU 逐位一致
（`src/vulkan/matmul_iq.rs` 的真权重测试，本来就覆盖 iq1_s / iq1_m）⇒ ⇒ ⇒ ⇒ ⇒
⇒ ⇒ ⇒ ⇒ ⇒ **2 bit 的对照组（UD-IQ2_XXS）把同一件事提前一档说清楚了**：两条腿
**前几个 token 相同**、随后才漂开（`你好` 都是 `60765 692 99357 271`，后面各自走
不同的路），而 llama.cpp 的答案是**官方答案前面插了两个垃圾 token**
（`60765 25 220` 之后才是 `16 22 488 220 17`）⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **两个实现算的是
差不多同一个东西，是前两名的差距小到由噪声决定** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ ⇒ **教训一**：**一把没被用过的尺子不能算尺子；一把坏掉的尺子更坏 ——
它给出的是一个看起来像结论的数**（0）⇒ ⇒ ⇒ ⇒ ⇒ 「参考说 0」这件事本身就该触发
「尺子是不是坏了」的怀疑 ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **判据**：**oracle 的输出必须随输入变化**；
恒定的 oracle 只能说明**它**坏了，不能说明被测的东西坏了 ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ ⇒ **教训二**：**「逐位一致」这种话，得说清楚是谁跟谁逐位一致、在哪台
机器上、用哪个 pin** ⇒ ⇒ ⇒ 仓库里那条测试是 `#[ignore]` 的 ⇒ ⇒ ⇒ **没人跑过** ⇒ ⇒ ⇒
⇒ ⇒ **「逐位一致」就只是一句愿望** ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ ⇒ **教训三**：**门禁的判据要跟被测的性质相称** ⇒ ⇒ ⇒ 贪心序列在 1 bit
这一档**不是权重的稳定函数** ⇒ ⇒ ⇒ 用它当判据，分不出「有缺陷」和「这一档就是
这么粗」⇒ ⇒ ⇒ ⇒ （1 bit 的两档因此不能算「可用」，文档里已经写明。）

**关联**：`tools/oracle/iq_types/`（README 写了 `ggml_cpu_init()` 的必要性、
两个 oracle 的分工）、`tools/oracle/qwen3/validation.md`（1 bit 的三条腿对照）、
`src/ops/quant/mod.rs`（新增 dequant 的逐位对照）、
`docs/develop/TODO.md`（TODO-130 改写成「kernel 已排除之后，问题是什么」）。

### 4.103 文档里那些「手抄的名单 / 手抄的数字」：**一次量完不算数**，得让机器替你对账

roadmap 上那条说「架构注册表那条已经收掉（`scripts/arch_audit.py`），同一次复查里
量到、但**还没收**的还有五类」⇒ ⇒ 五类是同一件事：**文档对代码的断言** ⇒ ⇒ ⇒

⇒ ⇒ **实测（2026-12-30）**：

① **行数表**：`REFACTOR_PLAN.md` §1 的 GPU 文件表 **11/12 行全错**（`src/vulkan/ops.rs`
写 15059、实测 **28254**；`src/vulkan.rs` 写 2760、实测 **4319**）；`MODEL_ORGANIZATION.md`
§9.4 的「尺寸警戒」表 **10/10 全错**（`qwen35/vision/mod.rs` 写 2926、实测 **4807**）；
`ARCHITECTURE.md` 的二进制表（`src/main.rs` 写 470 行、实测 **2306**；`src/bin/server.rs`
写 992 行、实测 **3** —— 它已经是个转发壳了）；`REFACTOR_PLAN.md` §4 的 `src/prompt/`
那一行**漏了一个文件**（`tool.rs`）⇒ ⇒ ⇒ **而条目自己记的数（一周前量的）已经又不对了**
⇒ ⇒ ⇒ **一天就漂了 832 行** ⇒ ⇒ ⇒

② **`path:line` 定位**：`src/app/cli.rs` 与 `src/app/text.rs` **已经拆成目录** ⇒
`ARCHITECTURE.md` 4 处、`PREFILL_ABSTRACTION.md` 3 处、`GGUFRS.md` 1 处全是死指针 ⇒
⇒ 而 `main.rs:106` 指的是**注释**（真正的调用在 `src/app/text/template_cli.rs:151`）⇒

③ **`max_n_in` 硬约束**：19 处里只有 **5 处**是规范式本身 ⇒ ⇒ 其余 14 处**全都更小**
（或是那个模型特有的宽度）⇒ ⇒ ⇒ 逐处量过，没有越界 ⇒ ⇒ ⇒ **但反过来写就是堆损坏**
⇒ ⇒ ⇒ 判据只能是「每一项都不比规范式宽」，而「这个少一项安不安全」**机器判不了** ⇒ ⇒ ⇒

④ **oracle 构建脚本**：文档写「~26 个」、「委托 `qwen35/build_qwen35_oracle.sh` 那一类
点了 11 个」⇒ ⇒ 实测 **22 个**、委托的只有 **2 个**（`holo4/27b`、`sage_a15`）⇒ ⇒ ⇒
⇒ ⇒ **文档里那条「委托 ⇒ 复用同一个 build 目录 ⇒ ISA 开关跟着走」的推理链不成立** ⇒

⑤ **markdown 表格的列数**：**31 行**与表头不一致 ⇒ ⇒ 其中 `SUPPORTED_MODELS.md` 的 4 行
**根本是放错了表**（模型行掉在 3 列的「明确不支持」表后面 ⇒ 在 GitHub 上渲染成乱码）⇒ ⇒ ⇒

⇒ ⇒ ⇒ **改法**：一个脚本 `scripts/doc_claim_audit.py`，五道检查，各自一份 baseline；
CI 一个作业（`doc-claim-audit`）⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **顺带结掉一条早就过期的 roadmap 条目**：「`tools/` 下还有 13 个测试文件从来没被
CI 跑过」⇒ ⇒ ⇒ **那 13 个文件现在通过目录清单全覆盖了**（`tools_test_audit.py` 报
127/127）⇒ ⇒ ⇒ ⇒ ⇒ **又是一个「量了一次就没人再看」的数字** ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **教训一**：**一次量完不算数** ⇒ ⇒ 「量一次、写下来」这个做法**本身不够** ⇒ ⇒
⇒ ⇒ ⇒ **要的是「每次都量」** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **教训二**：**文档里的断言分两种，一种机器判得了，一种判不了** ⇒ ⇒ ⇒
「行数」「文件在不在」「符号还在不在」「表格几列」「构建脚本几个」**都能判** ⇒ ⇒ ⇒
⇒ ⇒ 「这个 `max_n_in` 少一项安不安全」**判不了** ⇒ ⇒ ⇒ ⇒ ⇒ **后者只能逐条写下判断**
（baseline 里 15 条，每条带理由）⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **这跟 `default_audit.py` 一个形态**：
机器判得了的判，判不了的写下来 ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **教训三**：**检查脚本第一次跑就红几十条是正常的** ⇒ ⇒ 那不是它坏了，
是它在报**既有的**漂移 ⇒ ⇒ ⇒ ⇒ ⇒ **先把文档改对，再让脚本绿** ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **还有一条**：CI 的 `paths-ignore` 把 `**.md` 排掉了 ⇒ ⇒ ⇒ 所以
**「只改文档里的数字」的 PR，CI 不会跑这道门** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **本地要自己跑**
`scripts/doc_claim_audit.py --check` ⇒ ⇒ ⇒ ⇒ ⇒

⇒ ⇒ ⇒ ⇒ **教训四**：**不是所有断言都能用「精确相等」判** ⇒ ⇒ ⇒ **行数是易变的**
⇒ ⇒ ⇒ 这个 PR 开着的时候，另一个 PR 落地了，给 `src/vulkan/ops.rs` 加了 **294 行**
⇒ ⇒ ⇒ ⇒ ⇒ 精确相等会把**与文档毫无关系的 PR** 也变成红的 ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒
⇒ ⇒ ⇒ ⇒ ⇒ **判据要按「这个数是用来干什么的」定** ⇒ ⇒ ⇒ ⇒ ⇒ 这些数是用来比
1500 行警戒线的 ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **所以容差取 5%（至少 20 行）** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒
⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ **谎报（差上万行）照样被抓** ✓ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒
⇒ ⇒ ⇒ ⇒ ⇒ **而「该不该顺手把数字改精确」仍然是人的判断** ⇒ ⇒ ⇒ ⇒ ⇒ ⇒ ⇒

**关联**：`scripts/doc_claim_audit.py`、`.github/workflows/ci.yml`（`doc-claim-audit` 作业）、
`docs/develop/REFACTOR_PLAN.md`、`docs/develop/MODEL_ORGANIZATION.md`、
`docs/develop/ARCHITECTURE.md`、`docs/develop/PREFILL_ABSTRACTION.md`、
`docs/develop/REFERENCE_IMPLEMENTATIONS.md`、`docs/develop/SUPPORTED_MODELS.md`。

### 4.104 合并只看文本，所以「丢架构 / 丢测试 / 测试丢了属性」都得让机器对账；Search-ASR 的设备测试从 `#[ignore]` 改成「没有设备就跳过」

两条一起结掉：TODO-120（架构表 / 白名单的漂移在旧分支合并时抓不到）与
TODO-123（Search-ASR 的设备路径只有一个 `#[ignore]` 的测试 ⇒ CI 永远不跑它）。

**TODO-120 ⇒ `scripts/merge_drift_audit.py` + CI 作业 `merge-drift-audit`**

合并 `codex/search-asr` 时三类损失都出现过，而且**都不是冲突**：

- **架构表少一行**：架构名是分散在 `src/main.rs` 的 `dispatch_audio_arch`、
  `src/app/server/mod.rs` 的后端选择、`docs/develop/SUPPORTED_MODELS.md` 的架构列里的
  字符串；main 只改一处，旧分支的其它表不会自己长。
- **同名测试只留一边**：两边落在同一个冲突块里。
- **测试丢了属性**：冲突块共同前缀里的 `#[test]` 只能给一侧 ⇒ 另一侧的函数
  **编译照过、一次都不跑**，没有任何信号。

脚本对 base ref（本仓库默认 `origin/main`）对账两件事：base 在那几张表里提到过的每个
架构名，这里仍然要提到；base 标了 `#[test]` 的每个函数，这里仍然要**带测试属性**地
存在。故意丢弃的写进 `ALLOWED_DROPS` 并带理由（其它审计的 baseline 形态），baseline
里已经不再发生的条目会被报成 stale。

**门是真门（三种漂移各模拟一次）**：删掉 `src/app/server/mod.rs` 里 `"qwen3vl"` 的全部
出现 ⇒ 报 `architecture 'qwen3vl' is in origin/main but not here`；摘掉一个测试的
`#[test]` ⇒ 报 `is no longer marked as a test`；整段删掉一个测试函数 ⇒ 报
`the test ... is gone`。本分支在合并后的干净状态是 0 架构丢弃、0 测试丢弃。

**TODO-123 ⇒ 设备测试进 CI**

`search_asr_moe_prefill_and_decode_use_device` 原来是
`#[ignore = "requires Vulkan hardware"]`，而 CI 其实有 lavapipe ⇒ 这条路径可以静默
烂掉。改成仓库里已有的写法（`operator_pipelines_are_shared`）：`enable_gpu()` 之后
没有 Vulkan context 就 `eprintln!("no vulkan context; skip"); return;`，并给 vulkan job
加一步在 lavapipe 上跑它——libtest 在过滤器匹配不到任何测试时也会成功，所以那一步用
`test result: ok. 1 passed;` 断言它**真的跑了**。

实测三种情形：Intel 核显（`prompt=14 decode=12 tokens=[4, 7, 7]`）、lavapipe（同上）、
无设备（打印 `no vulkan context; skip`）——前两种通过、第三种跳过。TODO-123 的第 ③ 问
（仓库里其它 `requires Vulkan hardware` 的 ignored 测试）现在只剩这一条，已改掉；
`grep -rn "requires Vulkan hardware" src/` 为空。

**教训一**：**git 合并的是文本，不是语义**。同名测试 + 共同前缀里的 `#[test]`
会产出一个「能编译、永远不跑」的测试——这比丢掉测试更坏，因为它看起来还在。

**教训二**：**属性归属是纯语义的事，文本上看不出来** ⇒ 只能机器对账：拿 base 的
`#[test]` 集合去比这里的属性块，而不是比函数名在不在。

**教训三**：**一条 `#[ignore]` 的设备测试等于零覆盖**，而 CI 往往已经有软件 ICD；
「没有设备就 skip」比 `ignore` 好，因为它把「跑不跑」交给环境而不是交给人。

**关联**：`scripts/merge_drift_audit.py`、`.github/workflows/ci.yml`
（`merge-drift-audit` 作业与 vulkan job 的 Search-ASR 步骤）、
`src/models/qwen3/trunk/tests.rs`（`search_asr_moe_prefill_and_decode_use_device`）。

### 4.118 前端是**协议**的属性，不是运行时的属性：共享入口会把两个上游的语义混成一个

审阅 `codex/search-asr` 时查到：`AsrRuntime::transcribe_wav` 是仓库里**唯一**的
mel 入口，`AsrProtocol::detect` 把 `"qwen3vl"`（Qwen3-ASR-0.6B）判成
`Qwen3Asr`，而那个协议分支只换 prompt 构造与输出解析、**不换前端** ⇒ 0.6B 与
Search-ASR 共用了 trimmed 那一版前端。

而两个上游的前端**根本不是同一件事**：

| | 上游 | 尾部 | 帧数 |
|---|---|---|---|
| Qwen3-ASR | `Qwen3ASRFeatureExtractor` | 波形补到 30 s，末尾几帧看到**零** | `ceil(n / hop)` |
| Qwen3-Omni / Search-ASR | Transformers `WhisperFeatureExtractor` | **反射**尾部 | `n / hop + 1` 再**丢掉最后一帧** |

实测同一段 16 kHz PCM 上两者的差：

| 样本数 | asr 有效帧 | trimmed 有效帧 | 末帧 max-abs 差 |
|---:|---:|---:|---:|
| 16000 | 100 | 100 | 3.73e-1 |
| 16160 | 101 | 101 | 7.56e-1 |
| 16500 | 104 | **103** | 1.41 |

差在**末帧**，而 §4.7 已经量过末帧为何**影响每一行**（它经卷积与投影进到
最后一块，再经注意力）。更要紧的是**帧数**：样本数不是 hop 整数倍的长度里，
约 1/17 会让**音频 token 数**不同 ⇒ `<|audio_pad|>` 的个数不同 ⇒ **prompt
长度**都变了。

**教训一**：**「模型契约」不只是一份权重，还有它上游的那个特征提取器。**
两个模型共用一段代码时，共用的不只是「算法」，还有**语义**；语义属于模型，
不属于代码路径。

**教训二**：**协议枚举必须带着它的语义一起分派**，不能只分派「输出怎么解析」。
前端、prompt 形状、输出解析是同一个契约的三半。

**教训三**：**共享路径的改动要按调用方逐个量**，不能只看新模型。
这里新模型（Search-ASR）自己的前端是对的，错的是**它顺手改掉了别人家的**。

**顺带查到的第二件事**：分支自带的对拍流程**已经不能跑**——
`tools/oracle/search_asr/README.md` 让复现者跑的
`search_asr_audio_tower_trace` 在 2ce85a2c（合并 main、换掉 `mel_encoder.rs`）
里连同三个 `RMI_SEARCH_ASR_*` 环境变量一起丢了。libtest 对「过滤器没匹配到」
也返回 ok ⇒ 那条命令**静默成功**，`validation.md` 里三张实测表无法复现。

**第三件事**：`asr.after_transformer` 这个检查点**报错了量**——它报
`scratch.normed`，而 `audio_projector` 已经把那个缓冲改写成 **post_ln** 的
输出了 ⇒ 名字叫「Transformer 之后」，值却是「投影器的输入」；而参考实现取的是
Transformer 之后、post_ln 之前。

**教训四**：**检查点的名字不会自动保证它的内容对**。改共享代码时，
被改掉的那个缓冲可能早已换了主人。

三处一起修完之后的实测（真实 BF16 mmproj + torch 参考，CPU）：

| WAV | `asr.after_transformer` 相对 RMSE | `asr.projected` 相对 RMSE | 门禁 |
|---|---:|---:|---|
| 1.00 s | 1.758e-4 | 2.373e-4 | 7/7 通过 |
| 1.01 s | 2.883e-4 | 3.457e-4 | 8/8 通过 |
| 1.50 s | 1.902e-4 | 2.624e-4 | 8/8 通过 |

改之前那一版的 `asr.after_transformer` 相对 RMSE 是 **0.976**、cosine 0.55
⇒ 门禁会**失败**；这说明「检查点报错了量」不是纸面问题，是门禁真的抓得到。

30B Q8_0（32.5 GB）的端到端：CLI 与 HTTP 两个入口
（`/v1/audio/transcriptions`、`/v1/audio/transcriptions_json`）输出逐字相同；
`--compute vulkan` 下音频塔的 Transformer 走设备（1.199 s → 0.043 s），
答案与 CPU 逐字相同。

**关联**：`src/models/qwen3/asr/model.rs`（`AsrProtocol::mel_windows`）、
`src/models/qwen3/asr/mel_encoder.rs`（`search_asr_audio_tower_trace` 与
`asr.after_transformer` 检查点）、
`tools/oracle/search_asr/{README.md,validation.md}`。

### 4.105 HTTP 与 CLI 的上限要分开写：Kandinsky ImageSR 的输出上限、单边尺寸、tile 数与请求超时

TODO-091 说的是一件具体的事：`--image-upscale` 的 **HTTP** 端点只有输入侧的
16 MiB 上限，输出侧却和 CLI 共用 64 Mi 像素；而 `Blend` 为整幅输出分配约 1 GiB，
一次渲染独占唯一的 generation slot，`spawn_blocking` 没有 timeout ⇒ **一个请求可以
占着它跑几个小时**，客户端断开后任务还继续。

**改法**：

* **上限分开**（`OutputLimits`）：CLI 保留历史口径（64 Mi 像素），HTTP 端点用
  **16 Mi 像素 + 单边 8192 + 1024 个 tile**。像素数只约束面积，**约束不了长宽比**
  ⇒ 64 Mi 像素摊在一条边上就是 65 536 个 tile，所以单边与 tile 数要单独限。
  超限的请求在 **进入 VAE / DiT 之前** 就被 400 掉（`decode` 之后、`upscale` 之前）。
* **请求超时**：HTTP 端点给渲染 600 s（`RMI_UPSCALE_TIMEOUT_SECS` 可改），超时答
  **504**。渲染跑在 blocking 线程上**杀不掉**，所以超时是「请它停」而不是「杀掉它」。
* **取消**：tile 之间检查一个取消标志（`Model::upscale` 的 `cancelled` 参数）。标志由
  handler 的 `CancelOnDrop` 守卫设置 ⇒ **handler 返回**（正常结束）与 **handler 被
  丢弃**（客户端断开）都会设它 ⇒ 仍在跑的渲染在下一个 tile 边界停下，把 generation
  slot 还回来，而不是占着它几个小时。slot 的 permit 仍在渲染闭包里（超时**不**提前
  释放 permit：那会让两个渲染并发，显存会爆）。

**教训一**：**HTTP 与 CLI 共用一个上限，等于把「本地用户自己承担」的风险转给了陌生
人**。同一个模型、同一段代码，两条入口的预算可以不同——但**必须写在文档里**，
否则「64 Mi」这句话会被两边都当真。

**教训二**：**面积上限约束不了长宽比**。1 048 576 × 1 的输出只有 1 Mi 像素，却要
65 536 个 tile ⇒ 上限要按**工作量**（tile 数）和**单边尺寸**各写一条。

**教训三**：**blocking 线程杀不掉，只能请它停** ⇒ 超时与客户端断开都要落成一个
「取消标志 + 协作检查」，而不是指望 `abort`；而**取消标志的设置点要覆盖两种结束**
（正常返回与 future 被丢弃），只覆盖一种就会漏掉客户端断开那条。

**关联**：`src/models/diffusion/kandinsky_imagesr/mod.rs`（`OutputLimits`、
`dimensions_within`、`tile_count`、`upscale` 的取消检查）、
`src/app/image_upscale.rs`（CLI 走 `OutputLimits::CLI`）、
`src/app/server/image_upscale.rs`（HTTP 上限、超时、`CancelOnDrop`）、
`docs/usage/kandinsky-imagesr.md`。

### 4.106 roadmap 只留未完成的条目：词表投影换 transposed 布局、集成测试的 GPU 隔离，以及两条「不要再试」

这一节是 roadmap 的一次清理：把**已经做完**的条目从 `docs/develop/TODO.md` 里移出去
（那份文件的规则是「只保留未完成的条目」），教训写在这里。

**① Qwen3.5 的词表投影：native 布局的评估 → 换 transposed 布局**

Qwen3.5 的设备路径**已经在设备上做词表投影**（arena 里三个区都在：`logits`、
`logits_rows`（投机验证逐行投影）、`mtp_logits`（草稿头自己的）），但权重按 **native
布局**上传 ⇒ 这条路吃的是 native 的速率。评估（2026-12-17）⇒ 值得做：词表投影是
decode 的四成（带词表投影那次提交 17.2 ms，整个 decode ~40 ms/token）。

做法（2026-12-30）：**先按共享的规则选布局 → 按那个布局上传 → 用
`bind_weight_buffers_mode_layout` 显式绑布局**，让布局跟着权重走。顺带修掉一个更根上
的东西：`upload_filled` 用的是 `upload_static_filled` ⇒ **host 可见** ⇒ 在独显上是
系统内存、核要过 PCIe 读权重 ⇒ 改成 `upload_device_static_filled`（设备内存）。
⇒ **这才是「native 与 transposed 差 26×」的真因**（16 GB/s vs 423 GB/s）⇒ 之前
Qwen4 那条夹具量的是 **PCIe 上的数**，不是布局的数。

选布局的规则是**按设备 + 形状**（`default_transposed_columns`）：3060 Ti 上 8192 列起
transposed 更快（161 vs 114 GB/s），4096 列上 native 更快（110 vs 83）⇒ **没量过的
设备保留原来的规则**（4096 列）⇒ 规则由纯 CPU 的测试钉住。

门禁：**输出逐字节相同**（端到端 624 字符，两档一致；探针在 248320 个值上逐位比，
worst_max_abs = 0.0）。端到端收益（Qwen3.5-0.8B Q8_0，RTX 3060 Ti，贪心 128 token，
两档**交替**跑、各 9–15 遍取中位数）：**比值 1.46× / 1.32× / 1.22×** ⇒ 这台机器的
时钟会跳 ⇒ **取比值的区间（1.2–1.5×），不取某一遍的绝对数**。

**还差**：host 侧重排 270 MB 的墙钟**没有单独量**（端到端的 `session_init` 没变 ⇒
落在启动时间的散布之内）。

**教训**：**「哪个布局快」这个问题问错了对象**——同一个布局在 PCIe 上与在设备内存上
差 26×，所以先问「权重在哪」再问「布局怎么摆」。另一个教训：**这台机器的时钟会跳**，
所以性能结论只能给区间，不能给某一遍的数。

**② 集成测试里的 `enable_gpu()` 没有设备锁（2026-12-29 修掉）**

lib 测试构建里的 GPU 请求是**线程级**的（`GPU_ENABLED_TLS`），但**集成测试链接的是
不带 `cfg(test)` 的 lib** ⇒ `enable_gpu()` 走的是 `GPU_ENABLED.store(true, ...)` ⇒
**进程级全局 flag，且没有设备锁** ⇒ 同一二进制里 GPU 测试与 CPU 逐位测试并发时，
后者可能被带到设备上 ⇒ 逐位平价失败，且「单独跑必过」（与 §4.25 同一族）。

修法是给集成测试一条与 lib 侧**等价**的隔离，不是分进程：
`src/ops/float.rs` 新增 `enable_gpu_for_this_thread()`（请求只留在**调用线程**以及它
dispatch 的 `ComputePool` worker，并**持有设备锁** `GPU_TEST_LOCK`；返回的 guard 在
drop 时结束请求）；`src/core/thread_pool.rs` 的 worker 继承从
`cfg(all(test, feature = "vulkan"))` 放宽到 `cfg(feature = "vulkan")`；`tests/` 下
**13 个文件、23 处调用**换成 `let _device = enable_gpu_for_this_thread();`（guard 必须
被持有）；新增 `tests/gpu_request_scope.rs`（**不需要设备，也不需要权重**）三条断言。
**两半都验过会红**：把夹具换成旧的进程级 `enable_gpu()` ⇒ 「另一个线程看不到请求」
与「请求随 guard 结束」两条都红 ⇒ 这道门是真的。

**仍然是「先别在集成 job 上加 `--features vulkan`」**：隔离是给**同一进程内的并发测试**
用的，而集成 job 一次要跑**几十个二进制**、每个都要真权重 ⇒ 那一步的门槛是别的
（权重、显存、机器时间）。

**教训**：`cfg(test)` 里的隔离**不会**自动覆盖集成测试——集成测试链接的是**没有**
`cfg(test)` 的 lib ⇒ 「lib 侧已经隔离了」这句话在集成侧是**假的**，得单独看一遍。
### 4.107 自注意力下一个天花板在哪：两条约束量出来了，四条路排除了

F16 query 的注意力 kernel（`attention_online_multi_f16`）在默认档上占 **70.8 s**
（81 帧 / 1 步）⇒ 是去噪一步最大的一块。这一轮问的是「它还能不能更快」，
办法是**每次只动一个变量**（21 帧口径的自注意力时间，基准 **7.11 s**）。

**先算清楚它有多"空"**（21 帧：keys = 9360、12 头、每个 workgroup 80 个 query）：

- 算力：9360² × 128 维 × 2（QK 与 PV）× 2 ≈ **4.5e9 MAC / 7.11 s = 0.63 T MAC/s**
  （设备峰值的一两个百分点）；
- 全局内存：每个 workgroup 把整个 K/V 读一遍（9360 × 128 × 2 × 4 B ≈ 9.6 MB）
  ⇒ 1 404 个 workgroup ⇒ **13.5 GB / 7.11 s = 1.9 GB/s**。

⇒ 既不是算力受限，也不是带宽受限 ⇒ 是**发射与延迟**受限 ⇒ 于是每个实验都问同一个
问题：省下来的到底是哪一份。

**测出来的三条约束**：

| 配置 | 每 lane 的工作量 | K/V 全局读 | 共享内存读 | 自注意力 |
| --- | --- | --- | --- | ---: |
| 10 warp × 8 query（GROUP 80，基准） | 基准 | 基准 | 基准 | **7.11 s** |
| 20 warp × 4 query（GROUP 80） | 不变 | 不变 | **×2** | 8.94 s（+26%） |
| 10 warp × 4 query（GROUP 40） | **÷2** | **×2** | 不变 | 8.85 s（+25%） |
| 每轮 16 key + GROUP 120 | 不变 | **−33%** | 不变 | 9.63 s（+35%） |

1. **共享内存读总量 ∝ warp 数**：每个 warp 都要把 K 的 staging 读一遍，而 8 个 key 组
   各有 4 个 lane 在读同一份数据 ⇒ warp 越多，重复读越多 ⇒ 加 warp 不划算。
2. **K/V 的全局读总量 ∝ 1 / GROUP**：workgroup 数 = queries / GROUP ⇒ GROUP 减半 ⇒
   全局读翻倍 ⇒ 即使每 lane 的工作量同时减半也换不回来。
3. **每轮的固定开销很大**：每轮从 32 个 key 改成 16 个 ⇒ 轮数翻倍 ⇒ 即使 GROUP 加大
   50%、全局读少三分之一，仍然慢 35% ⇒ **每轮 32 个 key 是甜点**。

**这三个量被同一块预算绑在一起**：workgroup 的共享内存 49 152 B（设备上限）。
每个 query 的占用 = query stage 256 B（F16 的 128 维）+ scores 128 B（32 个 F32
分数）+ 四个标量 16 B = **400 B** ⇒ GROUP 80 正好 48 512 B ⇒ **顶满**。
⇒ 想加大 GROUP 就得从别处省 ⇒ 省 scores ⇒ 每轮 key 减半（见上，拖慢）⇒ 省 query
stage ⇒ 已经是 F16 ⇒ **再省就是改数值契约**（分数也存 F16 ⇒ GROUP 96 ⇒ 全局读只少
17%，而分数的舍入会把 normalized_rmse 从 0.0054 推到 0.01 上下 ⇒ 门槛 0.03 的余量
从 5.6× 降到 3×）⇒ **代价与收益不成比例**。

**另外两条也排除了**：

- **query stage 的布局改成 uvec2**（每 4 个维度一个 uvec2 ⇒ 每次读 8 B 而不是 16 B）
  ⇒ 慢 30%。**反汇编给出了原因**：旧布局里编译器已经把读取优化成 `OpLoad %v2uint`
  （只取需要的那 8 B），而新布局多出 5 条地址计算（`query_first + q` 没被提到循环
  外）⇒ **"字节可省"这个前提本来就不成立**。
- **每轮 16 key + GROUP 120**（见上表）⇒ 慢 35%，而且**数值变了**：online softmax 的
  rescale 次数变了 ⇒ 成片哈希从 `e2162cc6` 变成 `6ea0ee32` ⇒ 连契约都要动，不划算。

⇒ ⇒ **结论**：在 49 KB 的共享内存预算下，这个 kernel 到了一个**局部最优**
（10 warp × 8 query、每轮 32 个 key）。再快只有两条路，都不便宜：突破共享内存预算
（要把分数也存 F16，或换一种 staging 机制），或者改 kernel 的分工（让一个 lane 算更多
query、少读共享内存 —— 但那样要么 fma 的 SIMD 效率掉下来，要么 K 的 4 倍冗余读换不来）。

**顺带两件事**：

- 这个 kernel 的 **shared memory 此前没有断言**（F32 的那几个 kernel 有）⇒ 补了一条
  （`the_gated_operators_shared_memory_matches_their_shaders` 现在也钉住 F16 版）——
  本轮改公式时是它先发现的类型错位。
- **ncu 抓不到这个 kernel**（Vulkan 的路径上只回一句 "No kernels were profiled"）⇒
  于是改用「每次只动一个变量 + 21 帧口径」的办法；这台机器的 GPU 是共享的 ⇒ 每个配置
  跑两次 ⇒ 重复性 ±0.5%（7.11 / 7.11 s，8.94 / 8.98 s，8.88 / 8.83 s）。

### 4.108 解码器的卷积：tile 加宽到 128 个 token 是**负路**，而且路上埋着一个「看起来对」的坑

自注意力那条线到顶之后（§4.107），默认档剩下的最大一块是 **VAE 解码**（81 帧口径
**116.8 s**，比自注意力还多）。它的构成（21 帧口径，解码 31.4 s）：两个大卷积
**21.7 s（69%）**、上采样 2.5 s、两次归一化与 shortcut 3.4 s、中间块的注意力 0.6 s
⇒ **先看那两个卷积**。

**先量清楚它有多"空"**（仓库的 bench，形状取解码器自己的）：

| 卷积 | 耗时 | 每秒乘加 | 带宽 |
| --- | ---: | ---: | ---: |
| stage0 384×384×3×3×3 | 0.017 s | 1.478 T MAC/s | 2.3 GB/s |
| stage1 384×384×3×3×3 | 0.112 s | 1.771 T | 2.1 GB/s |
| stage2 192×192×3×3×3 | 0.218 s | 1.822 T | 3.5 GB/s |
| stage3 96×96×3×3×3 | 0.211 s | 1.888 T | 7.3 GB/s |

⇒ 带宽只有 **2–7 GB/s**（远未饱和）⇒ 也不是带宽受限；每条 `vec4 fma` 做 4 个乘加
⇒ 1.9 T MAC/s 只是 FP32 峰值的 13% ⇒ 也不是发射打满 ⇒ **又是延迟与占用率受限**
⇒ 于是沿用上一节的办法：**一次只动一个变量**。

**第一条（负路）**：把 tile 从 64 个 token 加到 **128 个**（workgroup 从 64 线程变成
128 线程：16 个通道组 × 8 个 token 组，共享内存 8 448 B → 12 544 B，仍在 Vulkan 保证
的 16 KiB 之内 ⇒ 不需要设备门）。

⚠️ **第一次量出来是「快 2.7%」（conv1 10.67 → 10.39 s）⇒ 那是假的**：那一版的成片与
基线的 normalized_rmse 是 **0.163**（门槛 0.03）⇒ 而 `video_gpu_conv3d_matches_cpu_
padding_stride_and_partial_tiles` 在 **1×1×1** 这种最简卷积上就错（max_abs 2.45）⇒
**它少算了一半的 token** ⇒ 「快」是因为少干了活。

**坑在这里**：kernel 用 `4 * (tg + 4 * q)` 选一个 lane 的 token（读的时候取它的 word，
写的时候写它的输出）⇒ 这个式子**只有在 token 组 ≤ 4 时才是一一对应** ⇒ 旧的四个组
恰好成立；一旦加到八个组，`tg + 4q` 就出现重复（tg=0,q=1 与 tg=4,q=0 同值）⇒
**一半的 token 被两个 lane 算两遍、一半没人算** ⇒ 而两遍的值还不同（不同的 lane 读的
列不同）⇒ 数字就错了。改成通用的 `4 * (tg * (TN / 4) + q)`（读与写两处）之后
**在旧参数下逐位等价**（成片哈希 `e2162cc6` 不变）⇒ 这也是这次能分辨「真快」与
「少算活」的关键。

**改对之后再量，是负的**：conv1 **10.68 → 12.21 s（+14%）**、conv2 11.03 → 12.60 s
⇒ **tile 128 不保留**。原因也清楚：tile 加宽让每个 workgroup 占的共享内存从 8.4 KB
涨到 12.5 KB ⇒ **每个多处理器放得下的 workgroup 从五个掉到三个** ⇒ 这个 kernel 靠
「每 SM 多几个 workgroup」来掩盖延迟，占用率的损失压过了并行度翻倍的收益。

⇒ ⇒ **记下一条给将来的人**：这个 kernel 的 tile 的 token 数**不能超过四个 token 组**
（`4 * (tg + 4 * q)` 的一一对应）；要加宽就得连 shader 的读与写一起改成
`4 * (tg * (TN / 4) + q)`，而那条路**量过是慢的** ⇒ 不用再试。
⇒ 顺便在 `CONV3D_TOKENS` 旁边写了这条约束的注释。

### 4.109 卷积的第三轮：每轮吃少一点是负路，而 tensor core 的账算清了——**数值关通过，工具链关不通过**

接着 §4.108 再动一个变量：**每轮吃多少个输入元素**（`CHUNK` 16 → 8）⇒ 共享内存
8 448 B → 4 352 B（每个多处理器放得下的 workgroup 从五个涨到十一个）⇒ 归约顺序不动
⇒ 成片逐位不变（`e2162cc6`）⇒ 但 **conv1 10.68 → 11.22 s、conv2 11.03 → 11.61 s
（慢 5%）** ⇒ **轮数翻倍带来的同步与延迟暴露，比多出来的 workgroup 更贵** ⇒ 不保留。

⇒ ⇒ 到这里，卷积的分工（tile 宽、tile 窄、每轮多少元素）三条都量过了 ⇒ 只能往
「换一种算术」上想 ⇒ 于是算了一笔 **tensor core 的账**（它是唯一还能带来 2 倍量级的路）：

**① 数值关：通过，而且余量很大。** 临时把卷积的权重改成 F16 舍入（`round_f16_rte`），
其余一律不动 ⇒ 跑成片 ⇒ **normalized_rmse = 0.0054**（门槛 0.03，**余量 5.6×**）⇒
与「F16 的 query」那笔（也是 0.0054）叠加也只到 ~0.008 ⇒ 仍有 4 倍余量。
（用真实的 VAE 权重（`Wan2.2_VAE.pth`）在主机上量的单层相对 RMS 误差：**只舍入权重
2.1e-4，权重与激活都舍入 3.0e-4** ⇒ 与成片上的数对得上。）

**② 工具链关：不通过。** 本机的能力（仓库自带的诊断
`print_subgroup_and_f16_capabilities` 的实测输出）：

```
shared_memory: 49152 bytes  workgroup_invocations: 1024
shaderFloat16: true
subgroup ops: BASIC, VOTE, ARITHMETIC, BALLOT, SHUFFLE, SHUFFLE_RELATIVE, CLUSTERED, QUAD
VK_NV_cooperative_matrix: true      VK_KHR_cooperative_matrix: true
VK_EXT_shader_subgroup_matrix_multiply: false
```

⇒ 设备的 **cooperative matrix 有**（NV 与 KHR 两个都在）⇒ 但**核心 subgroup 算子到
ARITHMETIC 为止、没有 DOT** ⇒ 官方的 `VK_EXT_shader_subgroup_matrix_multiply` **没有** ⇒
而**仓库的 shader 是 GLSL 过 glslang 16.0.0，glslang 不实现
`GL_KHR_cooperative_matrix`** ⇒ ⇒ **从 GLSL 里发不出矩阵指令** ⇒ 这条路在本仓库走不通
（除非放弃 glslang、手写 SPIR-V）。
⇒ 而**退回 int8 的 DP4A**（仓库已经在 Q8_0 的 kernel 里用它，每条指令 4–8 个 MAC）也
不行：8 位尾数的相对误差是 4e-3 量级，串联几十层远超门槛 0.03。

⇒ ⇒ **结论**：tensor core 的**数值**是可行的（账已算清、留给将来），**工具链**是拦路虎
⇒ 这一轮不必再试。顺带记下这台设备的两个硬限制（前面的结论都靠它们）：
**共享内存 49 152 B**（自注意力那个 kernel 的 GROUP 80 顶满的就是它）、
**每个 workgroup 1024 个 invocation**。

### 4.110 手写 SPIR-V 打通矩阵指令之后，拦路虎换成了**驱动**：它只肯跑五轮矩阵操作

§4.109 的结论是「工具链关不通过」：仓库的 shader 过 glslang，而 glslang 不实现
`GL_KHR_cooperative_matrix` ⇒ 从 GLSL 里发不出矩阵指令。那条结论的后半句（「除非放弃
glslang、手写 SPIR-V」）这一轮试了，**工具链关确实过了** ⇒ 于是拦路的换成了驱动。

**① 工具链关：过了。** 放弃 glslang，矩阵 kernel 改写成 SPIR-V 汇编，用 `spirv-as`
（SPIRV-Tools v2025.4）汇编、`spirv-val` 校验（vulkan1.1）：

* 最小尖刺 `shaders/spirv/coop_gemm_f16.spvasm`：16×16 的 F16 矩阵乘 16×16 的 F16
  矩阵、累加到 F16→F32 的 16×16 矩阵（`OpCooperativeMatrixMulAddKHR`）⇒ 设备上跑通，
  与主机**逐位一致**（max_abs = 0）⇒ 矩阵指令本身是对的、形状也是设备认的。
* 设备报的形状（仓库自带诊断 `print_cooperative_matrix_shapes` 的实测输出）：**11 个**，
  含 `16x16x16 a=f16 b=f16 c=f32 result=f32 scope=subgroup` ⇒ 16×16×16 正是卷积要的形状。

**② 数值关：仍然是过的**（§4.109 已量：权重走 F16 舍入 ⇒ 成片 normalized_rmse 0.0054，
门槛 0.03，余量 5.6×）⇒ 数值从来不是拦路虎。

**③ 卷积怎么映射到矩阵指令（这一段是设计，值得留档）。** 卷积是
Σ_{输入通道} Σ_{27 个 tap} W[出][入][tap] · X[入][位置+tap] ⇒ 拆成
「27 个 tap 外层 × 输入通道 16 一组内层」的 1×1 GEMM：A = 权重 tile（16 出通道 × 16 入通道）、
B = 激活（16 入通道 × 16 个 token）、累加器 = 16×16 的 F32 cooperative matrix。
矩阵 load 要求一矩阵的 16 个元素**连续**，而权重与激活都不是这个布局 ⇒ 两个 GLSL kernel
先把它们变成要的形状：权重切成 16×16 的 tile（`[tap][出通道组][入通道组][16 c][16 ic]`）、
激活做成带低侧填充的 F16 副本（`[channel][z][y][x]`，补零在低侧 ⇒ 一个 tap 的位移就是一个
plain offset）。

⚠️ **写这条 kernel 时踩到的三个坑，都是「看起来对」的坑**（都记在这里，因为下一个碰它的人
会再踩一遍）：

1. 生成器里链式算式（`chain()`）返回的是**最后一步**的 id，而调用处一律用的是**第一步**的
   id ⇒ 所有多步索引算式都只保留了第一项 ⇒ 输出被写到 word 0 去了（正好盖住输入区，
   现象是「输出全 0 + 输入区被写坏」）。**症状**：输出区全零、输入区出现 f16 垃圾。
2. 权重 tile 的**切法顺序**在两边不一致：kernel 端按 `[tap][出通道组][入通道组]`，GLSL 端
   按 `[出通道组][入通道组][tap]` ⇒ 读到的是别的 tile 的权重。
3. 一行 16 个输入通道的**最后一个**（第 16 列）跨行：两个半字里第二个应取下一行的第 0 列，
   代码却按「第 16 列 + 1」取 ⇒ 每 16 个元素错 1 个。

**④ 真正的拦路虎：驱动只肯跑五轮矩阵操作。** 尖刺（一轮矩阵操作）怎么摆都正常 ⇒ 于是把
卷积 kernel 摆上去，逐个变量地扫，量到一条**悬崖**：

| 内核形态 | 轮次 | 结果 |
| --- | ---: | --- |
| 尖刺：单轮矩阵乘 | 1 | 正常（max_abs = 0） |
| 卷积 kernel，tap 循环 | 1 / 2 / 4 / 5 轮 | 正常（0.3–1.2 ms） |
| 卷积 kernel，tap 循环 | **6 轮** | **挂死**（fence 60 s 超时，GPU 占用 96%） |
| 同上但循环体清空（只留计数器自增） | 27 轮 | 正常（0.33 ms） |
| 同上但去掉全部矩阵操作（只留寻址） | 27 轮 | 正常（0.86 ms） |
| tap 序号取自 push 常量（运行期） | 5 轮 | **挂死** |
| tap 序号取自编译期常量 | 5 轮 | 正常（0.70 ms） |

⇒ ⇒ **规律**：驱动对 cooperative matrix 的这条路径有一个约五轮的上限，超过就**死等**
（不是慢，是不返回）；而且它只认「被特化过」的代码形态（tap 序号必须是编译期常量）。
把外层 tap 循环**展开成直线代码**也一样卡（5 块正常、6 块挂死）⇒ 上限按**编译后的矩阵操作
组数**算，不按源码结构算。

⚠️ 这条规律在不同实验之间**不自洽**（同一形态下 5 组正常、6 组挂死，可另一些形态下 120 组
正常），所以它不是一个干净的「阈值」，更像驱动实现里的一处死等 ⇒ **绕不过去**。

**⑤ 就算绕过去也不划算（这一笔是本节最该记住的账）。** 卷积真实形状需要的轮次：
27 个 tap ÷ 输入通道组（384/16 = 24、192/16 = 12、96/16 = 6）⇒ 每层至少
`ceil(27/5) × ceil(steps/5)` 次 dispatch ⇒ stage3（96→96、6×480×832）要 **30 次**，
每次把累加器在全局内存里读回写下一遍 ⇒ 累加器往返 = **30 × 2 × 输出大小** = 614 MB × 60
≈ **37 GB**（stage3 的输出本身 614 MB）⇒ 光这一项就 ~370 ms，而标量 kernel 整层只要 209 ms。
⇒ 即使驱动不卡，这条路在本机也是**负路**。

**⑥ 顺带量到的两件事（给后来人省时间）。**

* **矩阵操作本身不慢**：尖刺把同一次矩阵乘在一个 command buffer 里重复 5 000 次，总时间
  与 1 次相同（提交与 fence 的固定开销 ~1 ms）⇒ 一次 16×16×16 的矩阵乘 ≤ 0.2 µs ⇒
  设备上是**真正的 tensor core**（不是软件模拟）⇒ 如果驱动不卡，这条路的上限很高。
* **标量卷积 kernel 的现状**（仓库 bench，21 帧口径）：stage0 0.017 s（1.47 T MAC/s）、
  stage1 0.113 s（1.76 T）、stage2 0.215 s（1.85 T）、stage3 0.209 s（1.90 T）、head 0.100 s
  ⇒ 1.9 T MAC/s 已经是 FP32 峰值的一小部分，**带宽只有 2–7 GB/s** ⇒ 卷积这条线真正的
 瓶颈仍是延迟与占用率，不是带宽，也不是发射。

⇒ ⇒ **结论**：tensor core 在这台设备上是**有**的（能力探针 + 逐位一致的尖刺都留在树里），
但**驱动这条路径在真实形状上不可用**（五轮上限 + 死等）⇒ 本轮不产生加速，
§4.109 那笔「数值可行、工具链可行、驱动不可用」的账**结清**。

**留在树里的东西**（可复现的证据，不是死代码）：

* `src/vulkan/cooperative.rs` + `src/vulkan.rs` 里的设备能力探测
  （`VK_KHR_cooperative_matrix` 扩展、`cooperativeMatrix` 特征、Vulkan 内存模型与它的
  device scope 的特性链）与诊断测试 `print_cooperative_matrix_shapes`。
* `shaders/spirv/coop_gemm_f16.spvasm` 与对拍测试 `cooperative_matrix_gemm_matches_the_host`
  （逐位一致 ⇒ 矩阵指令与形状都没问题）。

**没留在树里的**：卷积的协同 kernel 与两个 F16 副本 kernel（`gen_coop_conv3d.py`、
`conv3d_f16_*.comp`）⇒ 按本仓库的惯例（负路不留代码，结论留文档）撤掉；上面 §④ 的表与
§⑤ 的账就是它的完整记录。

**⑦ 合并进 main 之后查出来的四个生产干扰（这一节最该记住的四条）。** 这个 PR 的结论是
「没有加速、只有证据」，那就更该问一句：**它对生产路径有没有干扰**。答案是**本来有四个，
都修掉了** ⇒ 四条都是「诊断用的东西把生产路径带上了」这一类：

1. **尖刺的 pipeline 会把整个设备路径带崩。** 算子的 pipeline 是「**每个设备开箱就建**」的
   那一批，而尖刺的模块带 `OpCooperativeMatrixMulAddKHR` ⇒ **不支持该扩展的设备**上模块
   创建失败 ⇒ 而那个失败原本从 pipeline builder 直接往上抛（只有 Q4_K 那一个 slot 有兜底）
   ⇒ ⇒ **整个 Vulkan 设备路径挂掉，所有模型都失去 GPU**。本机测不出来：这台设备支持该扩展
   ⇒ ⇒ **这种「只有别人的设备上才会犯」的错，正是合并前必须自己查一遍的东西**。
   **修法**：尖刺与其它可选 kernel（Q4_K 的 tiled 核、那几个 FP64 核）一样拿占位 ⇒ 设备没有
   扩展 ⇒ 占位；驱动拒绝模块 ⇒ 占位而不是报错；尖刺自己的测试**跳过**而不是失败。
   **验证**：把「设备支不支持」那个标志临时打成 `false` 模拟 ⇒ 设备照常工作、尖刺干净跳过。
2. **尖刺需要的两个特性是设备级的，而它只服务一个诊断。** 尖刺的 SPIR-V 声明
   `OpMemoryModel Logical Vulkan` ⇒ 需要**启用 Vulkan 内存模型** ⇒ 而内存模型**改变驱动对
   每一个 shader 的编译** ⇒ ⇒ 「为了一个诊断，把所有模型的 kernel 的编译方式改了」是不该有的
   ⇒ 同理还有协同矩阵那个特性。**修法**：**模型跑的那个设备不启用它们**（探针仍然**查询**它们
   能不能用 —— 查询是只读的 ⇒ 设备能力报告照旧），尖刺的槽位在那个设备上拿占位；**尖刺的测试
   自己建一个设备**（`VulkanContext::new_with_diagnostics(true)`）⇒ 只有它开着那两个特性。

3. **第三个最重：设备创建的 `pNext` 链指着一块**已经释放**的栈。** 启用特性要往
   `vkCreateDevice` 的 `pNext` 链里塞结构体，而 Vulkan 1.2 那个结构体（它带着 16 位浮点与
   内存模型）当时是**写在 `if` 分支里面**的 ⇒ 它的地址进了链，**分支一结束那块栈就没了**
   ⇒ 而驱动是在 `vkCreateDevice` 里才顺着链走的 ⇒ ⇒ **驱动读到的是已释放的栈 ⇒ 直接在加载器
   里段错误**。**症状**：全量单测**随机**崩在「第一个建设备的那个测试」上（这一轮崩在
   `matmul_iq4_xs`，上一轮崩在 `drama3_...`，两次都不是同一个）⇒ 单独跑那个测试**是通过的**
   ⇒ ⇒ **单跑一个测试通过**这件事，在这种 bug 面前**什么都不能证明**。
   **为什么危险**：**生产路径也走同一段代码** ⇒ 模型那个设备创建也会读同一块已释放的栈 ⇒
   只是**碰巧**那条路径上那块栈没被覆盖 ⇒ 能跑 ⇒ ⇒ **「能跑」不代表「对」**。
   **修法**：那个结构体挪到与链同寿命的地方；**加一条测试**：生产设备与诊断设备各建一次，
   断言前者**没有**开那两个特性（这条测试一开始是红的 —— 见下一段）。
4. **顺带查出来：文档里那句「生产设备不启用内存模型」，一开始是**假的**。** 1.2 那条路径上
   内存模型是**无条件**写进结构体的（只有 1.2 以下的扩展路径按 `diagnostics` 门控了）⇒ ⇒
   **文档说没开、代码说开了** ⇒ 而内存模型会改变驱动对**每一个 shader** 的编译 ⇒ ⇒
   **这条「干扰」其实没修掉**。**修法**：两个路径都按 `diagnostics` 门控，协同矩阵那个扩展名
   也一样；**那条新测试就是拿来钉住这件事的** ⇒ 「文档里的一句话」变成「一条会红的测试」。

⇒ ⇒ **四条的共同教训**：往树里加「诊断用的东西」时，要问三遍：① 它会不会在**别的设备**上
失败？② 它会不会改变**生产路径**的行为（特性、编译方式、pipeline 的建法）？③ 它的失败会不会
**牵连别人**（一个 pipeline 建不出来就把整个设备带崩）？
⇒ ⇒ **再加两条从第三件事里长出来的**：④ **「单跑通过」不等于「没问题」** ⇒ 随机崩的 bug
要用**整套跑**才抓得到；⑤ **文档里的断言要有一条测试钉着**，否则它会悄悄变成假的
（第四条就是这样变假的）。
### 4.111 卷积的第四轮：tile 的**通道数**是唯一的杠杆 —— 最后一层卷积的 21 倍白算

接着 §4.108 / §4.109 把卷积 kernel 的分解扫完。**这一轮有加速**（一处），其余全是负路，
负路也留在这里（免得下一个人再扫一遍）。

**① 先把 §4.108 没扫完的变量扫完**（仓库 bench，21 帧口径的形状，一次只动一个变量）：

| 变量 | 改前 | 改后 | 结论 |
| --- | ---: | ---: | --- |
| `CHUNK` 16 → 24 | stage1 0.111 s | 0.111 s | **持平** ⇒ 不是 barrier 受限 |
| `CHUNK` 16 → 32 | stage1 0.111 s | 0.112 s | **持平** |
| `(TM,TN)` 4/16 → 8/8 | stage1 0.111 s | 0.113 s | **持平** ⇒ 不是共享流量受限 |
| `CHANNELS` 64 → 32（`TM` 2） | stage0 0.017 / stage1 0.111 / stage2 0.215 s | 0.020 / 0.116 / 0.222 s | **略慢** ⇒ 不是占用率受限 |
| `TOKENS` 128 + `CHANNELS` 32 | stage1 0.111 s | 0.110 s | **持平** ⇒ 权重流量减半也没有收益 ⇒ 不是权重带宽受限 |

⇒ ⇒ tile 的**形状**（token 数、通道数、每 lane 的分配、每轮吃多少）**全都不是杠杆**：
kernel 的浪费不在 tile 的形状上。

**② 真正的杠杆是「tile 覆盖的通道数比输出的多」**。bench 的 head 行是
`3x96x[3, 3, 3]: 0.099 s (0.126 T MAC/s)` ⇒ **只有别的层的十五分之一**。原因一眼可见：
head 是解码器的最后一层（96 → **3** 个输出通道），而 kernel 的 tile 固定覆盖 **64** 个输出
通道 ⇒ **61 个通道算完就丢** ⇒ **21 倍的乘加是白算**；权重流量也跟着放大 21 倍
（4.1 GB 而不是 194 MB）⇒ 这一层**每个 token 的工作量是别的层的 21 倍**。

⇒ 顺带量到一件事：**96 通道的卷积（stage3）也有 33% 的浪费**（两个 tile：64 + 64，其中
第二个 tile 只有 32 个通道是真的）⇒ 但把它换成 32 通道的 tile **没有收益**（stage3
0.209 → 0.209 s，持平）⇒ **那 33% 的浪费是藏着的**（它和别的 workgroup 的活重叠在一起）；
只有 head 那种「整个 tile 都是白算」的情况才暴露出来。

**③ 修法：同一份源码，编译两个 tile**（不是两份 kernel）：

* `shaders/glsl/conv3d_tiled.comp` 的 tile 参数化（`CONV3D_CHANNELS` / `CONV3D_TM` /
  `CONV3D_TN` 三个宏，`TOKENS` 固定 64 ⇒ 它就是 workgroup 的线程数，每个 lane 暂存一个
  token）；lane 的映射改成一般式（`cg = lane / (TOKENS / TN)`、`tg = lane % (TOKENS / TN)`），
  token 的取法改成 `4 * (tg * (TN / 4) + q)`（读与写两处）⇒ **旧参数下逐位等价**。
  约束：**通道组数 × token 组数 = 线程数**（`CHANNELS / TM * TOKENS / TN = 64`）。
* `scripts/vulkan-shaders.sh` 加了**变体机制**：`shader_variants=("conv3d_tiled_small
  conv3d_tiled -DCONV3D_CHANNELS=4u -DCONV3D_TM=1u -DCONV3D_TN=4u")` ⇒ 编译、校验、
  清单三处都接上了 ⇒ 窄 tile 是**同一份源码的另一个编译产物**，不是复制品。
* 主机侧（`src/vulkan/ops.rs`）：输出通道 ≤ 4 的卷积走窄 tile 的 pipeline
  （`conv3d_tiled_small`，**自己的 pipeline** ⇒ 别的模型一个字没动）⇒ 宽 tile 的那些
  卷积（384/192/96 通道）**一个字节都没变**。
* 窄 tile 的共享内存 **8 448 → 4 368 B** ⇒ 每个多处理器的 workgroup 从 5 个到 11 个。

**④ 数字**（仓库 bench，`wan_vae_decoder_convolutions`）：

| 卷积 | 改前 | 改后 |
| --- | ---: | ---: |
| **head 3×96×3×3×3** | **0.101 s**（0.125 T MAC/s） | **0.048 s**（0.259 T MAC/s，**-52%**） |
| stage0 384×384×3×3×3 | 0.017 s | 0.017 s |
| stage1 384×384×3×3×3 | 0.111 s | 0.116 s |
| stage2 192×192×3×3×3 | 0.215 s | 0.223 s |
| stage3 96×96×3×3×3 | 0.209 s | 0.213 s |

head 的**设备部分**（扣掉主机侧的写与读）**84 → 32 ms**。**为什么不是 21 倍**：剩下的是
**把输入搬进共享内存**的时间（每个 workgroup 要暂存 `n_in × TOKENS` 个值），那部分
和 tile 的宽窄无关 ⇒ 账是这样：宽 tile 84 ms = 搬输入 28.5 + 计算 55.5；窄 tile =
28.5 + 3.5 ≈ **32 ms** ✓ 与实测一致；同一笔账也解释了 stage3（两个 tile）
≈ 2 × 84 = 168 ms ≈ 实测 188 ms。

**⑤ 契约**：

* **对拍**：`video_gpu_conv3d_matches_cpu_padding_stride_and_partial_tiles` 扩到两种输出
  通道数（65 ⇒ 宽 tile、3 ⇒ 窄 tile）× 两种 kernel × 两种 stride/dilation ⇒ 八组都与
  CPU 一致（max_abs ≤ 1.6e-6）⇒ **窄 tile 不是「少算活」**。
* **成片**：21 帧 / 1 步 / 832×480 / Q4_K / `--compute auto` ⇒ **SHA-256
  `e2162cc621b1005d`**，与 §4.95 之后的文档基线**逐位相同** ⇒ 窄 tile 的数值与宽 tile
  **逐位一致**（每个输出元素的累加次序没变，只是换了哪个 lane 算它）。
* **全量单测**：`cargo test --locked --profile release-fast --features vulkan --lib`
  ⇒ **2 904 过 / 6 失败**（与已知失败集合逐项一致：z_image×2、gemma4 asr、yue2、
  neon_tests、nemotron_h ssm_scan）。
* `bash scripts/vulkan-shaders.sh check` 通过；`cargo fmt --check` 干净。

**⑥ 端到端**：21 帧口径的 VAE 解码 32.37 → 32.46 s（**噪声内**：head 每次省 53 ms，
六次共 0.3 s ≈ 解码的 1%）⇒ **这一轮在成片上是零成本、零风险，收益约百分之一**。

**⑧ 合并进 main 之后查出来的两个生产干扰（这一节最该记住的两条）。** 窄 tile 是**加进生产
路径**的东西 ⇒ 于是要多问两句：**它建不出来怎么办**、**什么时候才知道能不能建**。两条都出在
这里：

1. **窄 tile 的 pipeline 建不出来 ⇒ 整个设备路径带崩。** 算子的 pipeline 是「**每个设备开箱
   就建**」的那一批 ⇒ 而窄 tile 的创建失败原本直接往上抛（只有 Q4_K 与尖刺两个 slot 有兜底）
   ⇒ ⇒ **整个 Vulkan 设备路径挂掉，所有模型都失去 GPU**。而窄 tile **只服务输出通道 ≤ 4
   的卷积** ⇒ 绝大多数模型根本用不到 ⇒ ⇒ **为了少数场景，让所有模型承担「设备路径挂掉」的风险，
   比例上是坏的**。⚠️ **这与 §4.110 的 ⑦ 第 1 条是同一类坑，而那条教训正是在 #527 上学到的**
   ⇒ ⇒ **同一个坑在一个新分支上又踩了一次** ⇒ ⇒ **教训要写成规则**：凡是往「开箱就建的那一批」
   里加 slot，先问「失败怎么办」。**修法**：窄 tile 与尖刺一样**拿占位**；**运行时的选择逻辑要
   会退** —— 窄 tile 不可用 ⇒ 用宽 tile（宽 tile 算的是同样的数字，只是多算了几十个通道扔掉）
   ⇒ ⇒ **数值不变，只是慢**（21 倍白算回来，但设备路径活着）。**验证**：新测试
   `the_narrow_convolution_tile_is_optional` 把那个标志关掉 ⇒ 回退后的输出与窄 tile
   **逐位相同** ⇒ 回退是安全的。
2. **「第一次用宽 tile」：pipeline 是 dispatch 时才建的，而选择逻辑读的是「设备建出来没有」。**
   算子的 pipeline 是**第一次 dispatch 时**才构建的（之后走缓存）⇒ 而窄 tile 的选择要读
   「设备建出它了没有」⇒ ⇒ 第一次卷积时那个标志**还是 false** ⇒ ⇒ **第一次的卷积走宽 tile**
   （21 倍白算）。**修法**：在 `Conv3dRuntime::new` 里就把 pipeline 建好（构造期一次，之后
   是缓存的 clone）⇒ 第一次就用对。**验证**：新测试断言「设备建出了窄 tile」在第一次运行之后
   成立。

⇒ ⇒ **两条的共同教训**：往树里加东西时，**「失败怎么办」与「什么时候才知道答案」是两个
问题**，两个都要问；而且**上一轮学到的教训要写成规则，不是记在心里**（否则同一条会在下一个
分支上再踩一次）。

**⑦ 还剩什么（下一个人从这里开始）**：解码器里**残差块的两个卷积占 26.33 s / 32.46 s
（81%）** ⇒ 真正的目标还是 kernel 自己的效率（1.9 T MAC/s，FP32 峰值的一小部分）。
这一轮排掉了「tile 的形状」这一整类变量，剩下的三个候选（都还没有证据）：

1. **累加器在内存里**：SPIR-V 里 `acc[m][q]` 是 `Function` 存储类 ⇒ 每次 `vec4 fma`
   前后各一次 load/store（内层循环大约三倍的指令）⇒ 若能让它留在寄存器里，内层循环能
   瘦一大截。⚠️ `spirv-opt --loop-unroll` 在本机的 SPIRV-Tools v2025.4 上**对这些循环
   不生效**（最小样例也不展开）⇒ 要么在源码里把累加器写成具名变量，要么靠驱动自己展开
   （它大概已经展开了 ⇒ 所以这条要先量，不能先信）。
2. **staging 的延迟链**：两个 staging 循环在 SPIR-V 里**没有展开** ⇒ 每个元素的全局
   加载延迟被串行暴露（每 workgroup 每 chunk 32 次）⇒ 展开应该能掩盖它，**但实测全慢
   16–41%**（展开的寄存器代价更大）⇒ 方向对、手法要更小心（例如只展开权重那一段，或
   手动预取四个元素再写共享内存）。
3. **每个多处理器的并发度**：共享内存 8 448 B ⇒ 若每 SM 的共享内存是 49 152 B，只有
   5 个 workgroup（10 warp）；本机报的 `maxComputeSharedMemorySize` 是 49 152 B，
   **每 SM 的总量 Vulkan 不报** ⇒ 要量就得靠实验（workgroup 尺寸 64 → 128 ⇒
   `TOKENS` 与线程数绑在一起 ⇒ 得先把 staging 的映射重写成一般的形式）。

⚠️ **本轮踩到的坑（给下一个人）**：`ncu` 抓不到本仓库的 Vulkan kernel ⇒ 只能
「单变量 + 每配置跑两次 + 跑前等 GPU 空闲」；而 bench 报的 GB/s **只算输入与输出**，
**权重流量没算**（stage1 的真实流量约 12.4 GB ⇒ ≈112 GB/s）⇒ 「带宽没饱和」这句话
在权重那条流上不成立，别拿它下结论。

**关联**：`shaders/glsl/conv3d_tiled.comp`、`scripts/vulkan-shaders.sh`、
`src/vulkan/ops.rs`（`Conv3dRuntime::forward` 与算子表）、
`docs/develop/TODO.md` 的 TODO-151。

### 4.112 FP32 峰值量出来了：**13.31 T MAC/s** —— 卷积的 1.9 T 是它的 **14%**，还剩 7 倍

§4.111 的 ⑦ 说「先量峰值」：文档里「1.9 T MAC/s 是 FP32 峰值的一小部分」那个分母
（13%）一直是从 **48 SM × 128 核 × 2.4 GHz** 估出来的，**没在机器上量过**。这一节把它量了。

**怎么量**：`shaders/glsl/fma_probe.comp` —— 每个 lane 四条**独立的** FMA 链（一条链量的是
延迟，不是吞吐），没有访存，只有循环；`src/vulkan/ops/fma_peak.rs` 的
`the_device_does_fma_at_what_rate` 扫 workgroup 数（每个 64 线程），取多次运行里最好的
一次（时钟是唯一会被「冷启动」影响的东西）。

| 并发（workgroup × 64 线程） | 时间 | 吞吐 | 占峰值 |
| ---: | ---: | ---: | ---: |
| 48 | 0.79 ms | 4.06 T MAC/s | 30% |
| 96 | 0.72 ms | 8.89 T MAC/s | 67% |
| 192 | 1.08 ms | 11.93 T MAC/s | 90% |
| 384 | 2.02 ms | 12.77 T MAC/s | 96% |
| 768 | 3.91 ms | 13.19 T MAC/s | 99% |
| 1536 | 7.77 ms | 13.27 T MAC/s | 99.7% |
| 3072 | 15.49 ms | **13.31 T MAC/s**（26.62 TFLOP/s） | 100% |

**读数**：

* **峰值 13.31 T MAC/s** ⇒ 那个估值 14.7 T（48 SM × 128 × 2.4 GHz）高了 10% ⇒
  **「13%」那句话碰巧是对的**（1.9 / 13.31 = **14.3%**）⇒ **卷积 kernel 还剩 7 倍空间**。
* **饱和点**：要到 90% 峰值需要 192 个 workgroup（12288 线程 = 256 线程/SM，若 48 SM）；
  99% 要 ~768（1024 线程/SM = 32 warp/SM）⇒ ⇒ **「占用率」这一条可以初步排掉**
  （卷积的共享内存 8448 B/workgroup ⇒ 若每 SM 有 49 152 B ⇒ 5 workgroup/SM = 10 warp/SM =
  320 线程/SM ⇒ 按这条曲线，FP32 管道本身**已经能到 ~90%**）⇒ ⇒ 剩下的 6 倍不在占用率上。
* ⇒ 下一个要量的是**内层循环本身**：SPIR-V 里 `acc` 是 `Function` 存储类、用循环变量做
  动态索引 ⇒ 每次 `fma` 前后各一次 `OpLoad`/`OpStore`（`[[unroll]]` 在 GLSL 里 glslang
  **不展开** ⇒ 要等驱动自己展开）⇒ 若驱动没展开，内层循环就是「一次 FMA + 一次 load + 一次
  store」⇒ ⇒ **下一个实验：把累加器写成具名变量（在源码里手工展开）**，量它是不是那个 6 倍。

**关联**：`shaders/glsl/fma_probe.comp`、`src/vulkan/ops/fma_peak.rs`、
`shaders/glsl/conv3d_tiled.comp`、§4.111 的 ⑦、TODO-151。

### 4.113 两条负路，加一条算错的账：**带宽不是 2–7 GB/s，是 216 GB/s**

接着 §4.112 的峰值往下：卷积的 1.9 T MAC/s 是峰值的 14%，那 6 倍去哪了。这一节排掉两个
候选，并在算账的时候发现**之前那条「带宽远未饱和」是错的**。

**① 累加器写成具名变量：没变（负路）。** 把内层循环那三个 `[[unroll]]` 循环（`m`/`q` 与
`wreg`）在源码里手工展开、把 `acc[m][q]` 换成 16 个具名 `vec4`（SPIR-V 的 `OpLoopMerge`
从 12 个降到 7 个、`acc` 的 `OpLoad`/`OpStore` 没了）⇒ **数字没变**：stage1 1.732 → 1.724 T、
stage3 1.868 → 1.853 T（噪声内）⇒ ⇒ **驱动本来就把那些循环展开了**（所以 SPIR-V 里看着像
「每次 FMA 一次 load/store」，SASS 里并不是）⇒ 这条**从候选里划掉**。代码已撤。

**② staging 的 4 路预取：没变（负路）。** X 的 staging 循环改成「先发四个 load、再写四个
共享内存」（顺带把 `idx/TOKENS`、`idx%TOKENS` 的索引算术删了）⇒ **数字没变**：stage1 1.732 →
1.735 T、stage3 1.868 → 1.883 T ⇒ 这条也**划掉**。代码已撤。

**③ 于是回去算账 —— 算出来一条之前的笔记写错了。** 之前说「带宽只有 2–7 GB/s ⇒ 远未饱和」
是**只算了最小的流量**（输入 + 输出的大小）。kernel 实际发出的读请求是：

* 每个 workgroup 每 chunk 读 **X**（`16 × 64` 个 float）+ **W**（`64 × 16` 个 float）= 8 KB；
  chunk 数 = `in_c × 27 / 16`；workgroup 数 = `ceil(out_c/64) × ceil(spatial/64)`。
* 于是实际读流量 = 每个 workgroup 5.3 MB × workgroup 数 ⇒ 用 bench 的时间除：

| 卷积 | workgroup | 实际读流量 | 实际带宽 | 时间 |
| --- | ---: | ---: | ---: | ---: |
| stage0 384×384×3×3×3 | 588 | 3.1 GB | **184 GB/s** | 0.017 s |
| stage1 384×384×3×3×3 | 4 680 | 24.8 GB | **216 GB/s** | 0.115 s |
| stage2 192×192×3×3×3 | 18 720 | 49.7 GB | **222 GB/s** | 0.224 s |
| stage3 96×96×3×3×3 | 49 920 | 66.2 GB | **311 GB/s** | 0.213 s |
| head 3×96×3×3×3（窄 tile） | 24 960 | 17.6 GB | **352 GB/s** | 0.050 s |

**设备的读带宽是这一节量的**（`the_device_reads_at_what_rate`，`bandwidth_probe`）：
**DRAM ~240 GB/s**（32–128 MB）、**L2 ~460–600 GB/s**（16–20 MB）⇒ 交越在 20–28 MB ⇒
**L2 ≈ 24–32 MB**。

⇒ ⇒ 那么 stage1/stage2 的 **216–222 GB/s 就是 DRAM 带宽的 90% 左右**（它们的输入 153–460 MB
放不进 L2），而 stage3/head 的 311–352 GB/s 之所以**超过** 240，是因为它们一半的流量是
**权重**（stage3 的权重只有 1 MB ⇒ 全在 L2）。⇒ ⇒ **「带宽远未饱和」这句话是错的**：把
最小流量当成流量，就会得到 2–7 GB/s；真正的流量是它的 **几十倍**（重读：每个输出 token 读
27 个 tap × 全部输入通道，每个权重被每个 token 组重读）⇒ **这个 kernel 很可能就是被内存
系统卡住的**（至少是其中之一）。

**下一步该量什么**：既然杠杆变成了「**减少重读**」⇒ 两个方向：① **增大 token 组**（每个
workgroup 覆盖更多 token ⇒ 权重被重读的次数减少 ⇒ 上一轮 `TOKENS 128 + CHANNELS 32` 的
「持平」要在**这个**模型下重看）；② **增大通道组**（`CHANNELS 64 → 128` ⇒ X 被重读的次数
减半，共享内存从 8 448 B 涨到 16 896 B，正好卡在 16 KiB 线附近 ⇒ 需要设备门）。⚠️ 注意
`stage3` 与 `head` 说明**权重那条流在 L2 里**，所以「减少权重重读」的收益可能主要落在
「L2 带宽」而不是「DRAM 带宽」上 ⇒ **两个方向的收益要分开量**。

**关联**：`shaders/glsl/fma_probe.comp`、`src/vulkan/ops/fma_peak.rs`、
`shaders/glsl/conv3d_tiled.comp`、`src/vulkan/ops/bandwidth.rs`、§4.111 的 ⑦、§4.112。

### 4.114 时间去哪了：**staging 占 70%，FMA 内层循环只占 30%**（+ `CHANNELS 128` 是负路）

§4.113 把账改成「可能是内存系统」之后，还得知道**哪一段**在烧时间。这一节用**拆掉一段量一次**
的办法把 stage1 的 0.116 s 拆开了（诊断版不产出正确数字，只看时间；代码已撤）。

| 版本 | stage1 时间 | 吞吐 | 说明 |
| --- | ---: | ---: | --- |
| 完整 kernel | 0.116 s | 1.71 T MAC/s | 基线 |
| 去掉 **X** 的 staging（留 W） | 0.071 s | 2.80 T | ⇒ X staging ≈ **0.045 s（39%）** |
| 两个 staging 都去掉（只留 FMA 循环） | **0.035 s** | **5.67 T MAC/s** | ⇒ FMA 循环 **0.035 s（30%）**，是峰值的 **43%** |
| ⇒ W staging（由 0.071 − 0.035 得出） | — | — | ≈ **0.036 s（31%）** |

其它形状同样的结论：stage0 0.017→0.006（只留 FMA）、stage2 0.224→0.074、
stage3 0.213→0.107、head（窄 tile）0.049→0.022。

**读数**：

* **内层循环本身在 5.67 T MAC/s = 峰值的 43%** ⇒ 它也不是满的（指令构成：每 `i` 16 个
  `vec4 fma` + 4 次 `wreg` 读 + 4 次 `x` 读（`LDS.128`）+ 循环；`acc` 的 load/store 已在
  §4.113 排掉）⇒ 剩下的是「每 64 个 MAC 要搬 80 字节共享内存」这件事（`x` 是 4 次
  `LDS.128` = 64 B + `wreg` 16 B）⇒ 共享内存带宽的粗账是 `1.25 B/MAC`（见 §4.113 的
  同一段算法）⇒ 若每 SM 的共享内存带宽是 128 B/周期，那这条流在 5.67 T MAC/s 时是
  **7.1 TB/s**（48 SM × 128 B × 2.17 GHz = 13.3 TB/s）⇒ 还有余量，**但它已经不是 0**。
* **staging 是 70%** ⇒ X 那条流 ≈ 12.4 GB / 0.045 s = **275 GB/s** ≈ DRAM 的 240 GB/s
  （§4.113 量的）；W 那条流 ≈ 12.4 GB / 0.036 s = **344 GB/s** ≈ L2 的 460–600 GB/s
  （权重 15.9 MB 放得进 L2）⇒ ⇒ **两条 staging 都是带宽受限**，这和 §4.113 的账对得上。
* ⇒ ⇒ **速度往哪去**：要快就先**减少 staging 的流量**，不是改内层循环。
  * **`CHANNELS 64 → 128`**（X 重读减半）：**负路** —— stage0 0.017→0.026、stage1
    0.115→0.168、stage2 0.224→0.261、stage3 0.213→0.359（head 不变）⇒ 全线慢 15–70%。
    原因大概是寄存器：累加器从 64 个 float 变 128 个 float（32 个 `vec4`）⇒ 占用率掉了
    （共享内存也从 8 448 B 涨到 12 800 B ⇒ 每 SM 的 workgroup 数减半）。⇒ **「减流量」这条
    方向对，但「加宽 tile」这个手法不行**（和 §4.111 的 tile 形状那轮一致）。
  * 剩下的合法手段是**让同一条数据被更多 workgroup 共享在 L2 里**：例如把 workgroup 的
    调度顺序改成让**同一 token 块的 6 个通道组**同时在场（`gl_WorkGroupID` 的映射已经
    是 `x + y * NumWorkGroups.x`，要看 `row_dispatch` 把哪个维度放在 x 上）⇒ 这是下一轮
    的第一个候选；第二个是 **`CHUNK`**（staging 的粒度：CHUNK 16→32 让每轮读更多元素，
    每元素的分摊不变，但**barrier 次数减半**）。

**关联**：`shaders/glsl/conv3d_tiled.comp`、`src/vulkan/ops.rs`（`Conv3dRuntime::forward`、
`row_dispatch`、`CONV3D_CHANNELS`）、`docs/develop/COMPLETED_NOTES.md` §4.113、§4.112。

### 4.115 扫完剩下的旋钮：**grid 顺序、barrier、占用率都不是杠杆**（唯一剩下的路是结构改写）

§4.114 把 staging 定到 70% 之后，这一轮把剩下的便宜旋钮都试了一遍，**全是负路或持平**
（代码都已撤）：

* **grid 顺序（候选 ①）—— 已经是好的那个。** `row_dispatch(通道组, token 组)` 把通道组放在
  x/y、token 组放在 z（`gl_WorkGroupID.z`），所以**同一个 token 块的 6 个通道组在 x 上最快
  变化、同时在场** ⇒ 它们读的是同一段 X（L2 里共享）。⇒ 不用动。
* **staging 是带宽还是延迟 —— 诊断被搅了。** 把 `fetch` 的地址掩到 1024 个 word（指令数不变、
  访问全落 L1）⇒ **反而慢**（stage1 0.116 → 0.138 s）⇒ 说明不了问题（L1 冲突把它搅了）。
* **`CHUNK` 的扫描（候选 ②）—— 16 是甜点**：

  | CHUNK | 共享内存 | stage1 | stage3 |
  | ---: | ---: | ---: | ---: |
  | 8 | 4 352 B | 0.122 s | 0.233 s |
  | **16（现状）** | 8 448 B | **0.115–0.117 s** | **0.212 s** |
  | 24 | 12 544 B | 0.119 s | 0.216 s |

  ⇒ `CHUNK` 小了 barrier 多（慢 5–10%），大了也不赚 ⇒ **barrier 的代价不是瓶颈**，
  且 `CHUNK 8` 把共享内存砍一半也**没有**换来更多并发（占用率也不是杠杆）。
* **`CHANNELS 128`（§4.114）已经把「加宽 tile 省 X」这条路堵死了**（寄存器翻倍 ⇒ 慢 15–70%）。

**读数与下一步**：便宜的旋钮（tile 形状 / CHUNK / grid 顺序 / 累加器存储 / 预取 / barrier）
**全都扫完了**，结论一致：这个 kernel 在 **1.9 T MAC/s** 上是被它自己的**流量**卡住的
（§4.113/§4.114：X 275 GB/s ≈ DRAM 240、W 344 GB/s ≈ L2 460–600）。⇒ 再要快只能**改流量
本身**，剩下两条路都要动结构、不是调参数：

1. **X 的 tap 重读**：一个 workgroup 的 64 个连续 token 读 27 个 tap，而相邻 token 的 3 个
   `kw` tap **高度重叠**（64+2 = 66 个不同位置对 192 次读）⇒ **把输入 slab 带 halo 地
   stage 进共享内存、按 tap 偏移索引**，X 流量能降到 `1/2.9`（仅 `kw` 方向）甚至更低。
   代价：共享内存要放「通道 × 位置」的 slab，且 `fetch` 的边界条件要按 slab 重写。
   **这是下一个值得做的东西**。
2. **W 的 token 组重读**：增大 token 组能减半 W 流量，但累加器随之翻倍（寄存器墙，§4.114
   的 `CHANNELS 128` 是同一堵墙）⇒ 除非**把累加器放到共享内存**（每 SM 只有 ~100 KB）或者
   把 token 维度拆成「一次算一半」⇒ 都是大改。

**关联**：`shaders/glsl/conv3d_tiled.comp`、`src/vulkan/ops.rs`（`row_dispatch`、
`Conv3dRuntime::forward`）、§4.113、§4.114。

### 4.116 乒乓缓冲（staging 与 FMA 重叠）：**负路** —— 寄存器把收益吃掉了

§4.114 拆出「staging 0.081 s 与 FMA 0.035 s 是串行的」，最自然的想法是**让它们重叠**：
两个共享内存缓冲（`CHUNK` 的 X+W 各一份），下一 chunk 的 staging 写在当前 chunk 的 FMA
循环**之前**，末尾一次 `barrier()` 同时发布两者（每 chunk 的 barrier 从两次变一次）。

**量出来是负的**（都撤了）：

| 版本 | stage0 | stage1 | stage2 | stage3 | head |
| --- | ---: | ---: | ---: | ---: | ---: |
| 现状（单缓冲，`CHUNK=16`） | 0.017 | **0.116** | 0.224 | 0.216 | 0.049 |
| 双缓冲 `CHUNK=8`（8 704 B） | 0.021 | 0.136 | 0.285 | 0.254 | 0.086 |
| 双缓冲 `CHUNK=16`（16 896 B） | 0.025 | 0.146 | 0.272 | 0.266 | 0.056 |

⇒ 双缓冲**比单缓冲慢 15–25%**。原因和 §4.108（TOKENS 128）同型：**把 staging 的状态
（`place`、`offset`、`next_count`、两个缓冲的索引）和累加器（64 个 float）同时留在寄存器里**
⇒ 寄存器压力涨、每 SM 的 workgroup 掉 ⇒ 掩盖延迟的能力下降，**重叠省下的那点时间抵不过它**。
⚠️ 注意 `CHUNK=8` 单缓冲本来就慢 5%（§4.115），所以「`CHUNK=8` 双缓冲」的 0.136 里有一部分
是 `CHUNK` 本身的代价；但 `CHUNK=16` 双缓冲的 0.146 是干净的对照 ⇒ 结论不依赖 `CHUNK`。

⇒ ⇒ **这个 kernel 的旋钮已经扫完**（tile 形状 / CHUNK / grid 顺序 / 累加器 / 预取 /
barrier / 占用率 / 双缓冲 / 加宽 tile）⇒ 剩下的唯一方向是**改流量本身**：
**halo staging**（把相邻 token 的 `kw` tap 重叠的那 2.9× 重读省掉，§4.115 的第 1 条）——
那是结构改写，不是调参。

**关联**：`shaders/glsl/conv3d_tiled.comp`、§4.114、§4.115。

### 4.117 先量了 halo 的前提：**流量只占 staging 的 1/3** ⇒ halo 的天花板 ~8%

§4.115 把「halo staging」记成下一个值得做的东西，前提是「X staging 的 0.045 s 是被它的
12.4 GB 读流量卡住的」。这一节先量了那个前提 —— **它不成立**。

**判据**：把 X 的全局读**减半**（`i < count/2` 才调 `fetch`，后一半直接写 0；循环、`next_of`、
共享写都不动）⇒ 只省 6–11%：

| | 基线 | X 全局读减半 | 省 |
| --- | ---: | ---: | ---: |
| stage0 | 0.017 s | 0.016 s | 6% |
| stage1 | 0.116 s | 0.109 s | 6% |
| stage2 | 0.224 s | 0.211 s | 6% |
| stage3 | 0.213 s | 0.190 s | 11% |
| head（窄 tile） | 0.049 s | 0.042 s | 14% |

⇒ 把 X staging 的 0.045 s 拆开：**随读次数变的部分只有 ~0.014 s**（减半省 0.007），剩下的
**~0.031 s 是 `fetch` 的地址算术与边界检查、`next_of` 的链、共享写、以及延迟** ⇒ ⇒
**halo 能把读减到 1/2.9 ⇒ 上限 ≈ 0.009 s（stage1 的 8%）**，还没算它自己加的成本：
slab 的索引、逐 token 的边界掩码（`x_in` 越界与 `y/z` 越界不是同一个 slab 位置的属性）、
以及 `kw≠0` 时非对齐的 `x` 读（现在是 4 次 `LDS.128`，halo 下变 16 次标量 `LDS`）⇒
⇒ **净收益大约为 0** ⇒ **没做 halo**，把判据留在这里。

**顺带**：这个判据也说明 §4.113 的「带宽受限」那句话**只对 X staging 的 1/3 成立** ——
当时是用「流量 / 总时间」算的，把指令与延迟的时间也算进了带宽里。W staging（0.036 s）没做
同样的减半判据，但同一套算术很可能一样。

**⇒ 结论**：这个 kernel 的时间主要是**每元素的指令与延迟**（`fetch` 的地址算术、`next_of`
的链、共享读写），不是流量 ⇒ 下一步要动的不是「少读」，而是**少算**（例如把 `next_of` 的
分支链换成算术、把 `fetch` 的边界检查提到循环外、或换一种 staging 的映射）。

**关联**：`shaders/glsl/conv3d_tiled.comp`、§4.113、§4.114、§4.115。

### 4.119 Intel 核显上 Z-Image 的 interleaved Q/K norm+RoPE 差 1 ULP：进位空间不是尺子，CI 上那条守卫从来没跑过

roadmap 上那条（2026-12-13 记）说：`z_image::dit` 的
`gpu_interleaved_qk_norm_rope_matches_the_host_chain` 在 Intel 核显上真跑了并差 1 ULP，
而它在 CI 上**每次都走「跳过」分支**（`context.is_software_icd()`，CI 的 vulkan job
强制 lavapipe），所以既没定位过来源，也没在 CI 上真正执行过；`VULKAN.md` 里「生产规模下
与 host 逐位一致」那句也只在作者的 NVIDIA Ada Lovelace 架构机器上成立过。

⇒ ⇒ **根因**：**设备的 `sqrt` 不保证正确舍入** —— SPIR-V / Vulkan 不要求它，Intel 驱动上
它比正确舍入低 1–2 ULP；host 侧用的是硬件正确舍入的 `sqrt`。`f32_norm.glsl` 的
`sqrt_f32` 用一次 Newton 修正（`fma(residual, 0.5 / root, root)`），但 SPIR-V 也不保证
`fma` 与除法的舍入（除法允许约 2.5 ULP），修正项本身会带进偏差。实测倒数 RMS
`scale` 比 host 大 1 ULP，乘进归一化值后再经旋转的 `a*cos - b*sin` 相消，小的绝对误差
在小输出上变成「好几个 ULP」。
⇒ ⇒ **这不是 Intel 核显一家的事**（2026-01-01 在 NVIDIA 共享内存机器上复核，见 §4.120）：
**NVIDIA 的 `sqrt` 同样不是正确舍入的**，而 llvmpipe（lavapipe）的**是** ⇒ ⇒ 于是
「加一次 Newton 修正 + 精确除法」在 NVIDIA 上恰好复现 host 的
`1.0f32 / (mean_sq + eps).sqrt()`，在 lavapipe 上反而偏离（`worst = 3.354` 步）。
⇒ ⇒ **「逐位一致」跨设备不可达**（至多在特定设备/驱动/实现上成立），守卫的契约必须按
「有依据的容差」定，而不是把某台机器的位数当契约。

⇒ ⇒ **另外修正了度量本身**：最初把守卫改成按「表示步数（bit 空间 ULP）」比较，结果
旋转后接近 0 的元素一个小绝对误差就折算成 7–8 ULP ⇒ ⇒ 指标失效，看起来像 shader
回退。正确基准是**成对幅值**：RMS norm 的尺差是相对误差，`a*cos - b*sin` 用掉一整个
正交对，旋转保持成对范数 `pair_norm = hypot(a, b)` ⇒ ⇒ 允许误差写成
`16 × f32::EPSILON × pair_norm`；实测 Intel 核显最坏 **3.354** 步（生产 3840 行与
缩小 256 行同值），留出约 4.8× 余量。V 区（shader 根本收不到第三段）仍保持**逐位**
比较——K 基址算错只会在这里显形。

⇒ ⇒ **shader 归一并进守卫**：两个 kernel 的 norm 体复制了同一段序列 Kahan
reduction，本 PR 把共享部分提到 `shaders/glsl/qk_norm_common.glsl`，两个 `.comp` 都
`#include` 它（`qk_norm_rope_interleaved.comp` 原先自己内联了倒数 Newton），
`qk_norm_rope.comp` 路径仍逐位一致。`.spv` 与 `manifest.sha256` 由
`scripts/vulkan-shaders.sh update` 重生成，`check` 绿。

⇒ ⇒ **CI 上真会执行的位置**：保留生产形状测试（真加速器，软件 ICD 跳过），新增同样
夹具的缩小形状测试 `gpu_interleaved_qk_norm_rope_matches_the_host_chain_at_reduced_shape`
（256 行，arena 装得下 lavapipe 的 `maxStorageBufferRange`，不走跳过分支），并在
`.github/workflows/ci.yml` 的 vulkan job 里显式加一步用 lavapipe 跑它。**2026-01-01
复核**：lavapipe 上**不是**逐位，而是 `435146` 个值有差异、最坏 **3.354** 步（在 16 步
窗口内 ⇒ 断言仍然成立，门仍然是真门）；原先记的「lavapipe 上 0 位差」是错的，已改。
见 §4.120。

**教训一**：**「逐位一致」前面要写清哪台设备、哪个驱动**；SPIR-V 的浮点精度只到
「若干 ULP」，把位相等当跨设备契约迟早会红，且红在别人机器上时很难复现。

**教训二**：**度量选错了，看到的「回退」可能是尺子的错**。近零值的 bit-space ULP 会把
相消放大到失真；先问「误差的自然尺度是什么」（这里是对向量幅值），再定容差。

**教训三**：**守卫在 CI 上必须能走到断言**。`if software_icd { return }` 让这一步在
CI 上永远是绿的，等于没有门；缩小形状的等价夹具才是让 CI 真跑的办法。

**关联**：`shaders/glsl/qk_norm_common.glsl`、`shaders/glsl/qk_norm_rope.comp`、
`shaders/glsl/qk_norm_rope_interleaved.comp`、`src/models/diffusion/z_image/dit.rs`
（`QK_NORM_EPSILON_STEPS` 与两条守卫）、`.github/workflows/ci.yml`（vulkan job）、
`docs/develop/VULKAN.md`。 复核与更正见 §4.120。

### 4.120 在 NVIDIA 共享内存机器上复核 Z-Image 的 Q/K norm：守卫逐位、整链 40.7 s，而共享实现的「精确除法」是纯代价

§4.119 那条 TODO（「Q/K norm 着色器统一后需要在大算力机器上跑一遍 Z-Image」）在
2026-01-01 于 NVIDIA 共享内存机器（aarch64）上复核完，三项待办都做了，另外**查出 §4.119 自己
记错了两处**。

**设备**：NVIDIA 共享内存机器（驱动侧 `sqrt` 不正确舍入）+ lavapipe（LLVM 20.1.2，`sqrt` 正确
舍入）；权重 `models/z-image-gguf/`（`z-image-turbo-q8_0.gguf` 7.2 GB、
`qwen3_4b_f32-q8_0.gguf` 4.3 GB、`pig_flux_vae_fp32-f16.gguf` 168 MB）。

**① 守卫在独显上逐位**：生产形状 3840 行与缩小 256 行都是
`bit differences: 0 values, worst 0.000 epsilon steps` ⇒ **逐位一致**（这正是那条
TODO 里「别的设备」那一项没量过的）。

**② 真权重下整链跑通，并与 CPU 参考比成片**：

| | 耗时 | 分段 |
| --- | ---: | --- |
| GPU（`--gpu`） | **40.7 s** | denoise 37.35 s / vae 2.53 s / text 0.67 s |
| CPU（16 线程） | 658 s | denoise 642.5 s / vae 14.7 s / text 0.67 s |

GPU 的块画像：ffn main 43.6%、attention 24.6%、norm+adaln+qkv 19.5%、out proj 7.0%。
成片逐像素比对（512×512）：**PSNR 30.87 dB**、RMSE 7.30（相对 255 的 2.86%）、
max abs 148、luma 相关 **0.9885**、逐像素相等的像素 2.55%、差 ≤ 4 的 66.6% ⇒ ⇒
与 `docs/usage/z-image.md` 里别的主机记的 33.34 / 32.08 dB **同量级** ⇒ GPU 路径
「从来就不是逐位精确的」这件事在独显上同样成立，且幅度相当。

**③ 吞吐 A/B —— 那条 TODO 猜错了方向**。TODO 猜「共享实现里 `divide_finite_normal`
的 23 次整数移位循环……每个 workgroup 只有 lane 0 跑这段，**推断可忽略**」。实测
**不**可忽略：在生产形状（3840 行 × 30 heads）上直接量那个 kernel（临时探针，30 次
取 min，交错多轮）：

| 倒数链 | 每次 dispatch | |
| --- | ---: | --- |
| 共享实现 + `divide_finite_normal`（正确舍入的除法） | **3.060 ms** | 分支原状态 |
| 共享实现 + 硬件除法 + Newton | **2.504 ms** | 归一化前内联的旧链 |
| 旧版（内联硬件除法 + Newton） | 2.621 ms | 父提交 `73e8c9e0` |

⇒ 精确除法让这个 kernel **慢 21%**（23 次整数移位循环跑在 lane 0 上，整个 workgroup
在 `barrier()` 上等它）。端到端则**量不出来**：交错 A/B（每轮 8 步取最小值，避开机器
噪声）变体 4454.3 / 4461.9 / 4417.1 ms 每步，旧版 4468.8 / 4475.1 / 4406.8 ms 每步 ⇒
差异 < 0.3%（每步 30 次 dispatch × 0.56 ms ⇒ 理论上限也只有 0.35%）。

**④ 「精确除法」在这里的精度收益是零**。把倒数链换成四种写法，同一夹具、同一守卫：

| 倒数链 | NVIDIA 共享内存机器 | lavapipe |
| --- | --- | --- |
| `sqrt` + Newton + 精确除法（分支原状态） | **逐位** | 3.354 步 |
| `sqrt` + Newton + 硬件除法 | **逐位** | 3.354 步 |
| 裸 `sqrt` + 硬件除法（= host 的公式逐字） | 3.354 步 | **逐位** |
| 裸 `sqrt` + 精确除法 | 3.354 步 | **逐位** |

⇒ ⇒ **交叉验证出真正的根因**：**NVIDIA 的 `sqrt` 不是正确舍入的**（所以「加一次 Newton
修正」在它上面恰好把根拉对，于是精确除法复现了 host 的
`1.0f32 / (mean_sq + eps).sqrt()`），而 **llvmpipe 的 `sqrt` 是正确舍入的**（所以同一
条链在它上面把本来对的根又推偏了 3.354 步）。⇒ ⇒ **没有任何一条倒数链能在所有设备
上逐位**：host 链依赖正确舍入的 `sqrt`，而设备不保证 ⇒ ⇒ §4.119 的 16 步窗口
**是必需的，不是权宜**（而 §4.119 把它归给了 Intel 一家，并且记成「lavapipe 上 0 位
差」—— 两处都已改）。

**⑤ 决定：interleaved 的倒数换回硬件除法 + Newton**（= 归一化前内联的旧链）：

- **精度不变**：NVIDIA 上仍**逐位**（`worst 0.000`），lavapipe 上仍是 **3.354** 步
  （窗口内）⇒ 与分支原状态**等价**，没有为速度牺牲任何东西；
- **kernel 快 21%**（3.060 ms → 2.504 ms），端到端因此与归一化前**逐字节相同**：
  整链成片的 **md5 相同**（4/4 轮，`e5a3e0d9f7052b55c870b26075639f2a`）⇒ 这次改动
  在成片层面**行为零变化**，只保留「一份拷贝」的结构收益；
- ⇒ ⇒ **精确除法在这个 kernel 上是纯代价**（零精度收益 + 21% 耗时）⇒ 换掉。

**⑥ 但只限 interleaved —— NeoX 那条链不能动**。归一化把两个 kernel 合成一份时，
main 上这两个 kernel 用的**本来就不是同一条链**：NeoX 用 `inverse_sqrt_f32`
（正确舍入的除法 + Newton 修正的根），interleaved 用内联的硬件除法 + Newton ⇒
⇒ 合成一份就意味着要挑一条，而 ⑤ 的结论只对 interleaved 成立（它的用户是 Z-Image
DiT 与 flung，守卫的容差窗口够宽）。

**NeoX 的用户是 hy、nemotron_h、yue2、paddleocr_vl** ⇒ 挑硬件除法会让它们的 GPU
输出动 1 ULP 级 ⇒ ⇒ **共享文件里保留两条链**（`rmi_qk_rms_norm` 多一个
`exact_reciprocal` 参数：NeoX 走 `inverse_sqrt_f32`，interleaved 走硬件除法 +
Newton），各自等于归一化前那一条 ⇒ ⇒ **共享的是累加与归一化循环（结构收益），
倒数链各自保持**。

**验证（零变化，逐位）**：临时探针跑 NeoX 的 device 输出（256 行 × 30 heads ×
128 维，Q 与 K 各 65 万个 f32），在 main 与本分支上各跑一次并 dump ⇒ ⇒
**两个 dump 逐字节相同**（7 864 320 字节，`cmp` 无差异）⇒ ⇒ **NeoX 路径一个 bit
都没变**。⇒ ⇒ 「把 shader 归一」这件事对其它模型可以做到**零干扰**，只要归一时
**不动各自的数值链**，只动重复的那部分（累加与归一化循环）。

**教训四**：**「更精确的实现」要先证明它更精确**。正确舍入的除法听起来该更好，但
「更精确的除法」作用在一个**已经被 Newton 修正改偏了的根**上时，只会更忠实地把偏差
放大 —— 而 host 用的是没被修正的根 ⇒ ⇒ 正确舍入的除法 + 修正过的根 ≠ host 的
正确舍入的除法 + 没修正的根。

**教训五**：**「设备 X 上逐位」不是「设备 Y 上也逐位」**，而**「某个设备上逐位」甚至
不保证「另一个设备上逐位」** —— 这里连**同一个 kernel 的两条倒数链**都能在 NVIDIA 与
lavapipe 上给出**相反**的匹配 ⇒ ⇒ 守卫的容差要按「误差的自然尺度」定（§4.119 的教训
二），别按某台机器的位数定。

**关联**：`shaders/glsl/qk_norm_common.glsl`（两条倒数链）、`src/models/diffusion/z_image/dit.rs`
（两条守卫、`QK_NORM_EPSILON_STEPS`）、§4.119、`docs/usage/z-image.md`（GPU 与 CPU 的
PSNR 基线）、`docs/develop/VULKAN.md`。

### 4.121 Kandinsky ImageSR 的两条旧 TODO 结案：投影复核不做全量 CPU 对照，v1.2 真实权重矩阵补齐

**TODO-092（设备投影 stale 检查）结案：不启用全量 CPU 投影复核。** ImageSR 每个 tile
约 12k 次设备投影，共享的 `enable_device_check()` 会把全部 BF16 投影在 CPU 上重算
一遍，代价翻倍；该 helper 也不覆盖 Q8_0/Q4_K 等量化权重，开了它也保护不到量化档。
strict Vulkan 的投影正确性改由同权重验证矩阵（真实权重阶段指标 + 最终 PNG 门限）
背书，attention 仍保留 sampled CPU 检查。理由写在 `Model::upscale` 构造 executor 的
注释里。

**TODO-093（ComputePool chunk helper 测试面不足）结案。** `for_each_chunk_mut` 已有
pool 宽度、partial chunk、顺序的单元测试；`Norm` / `Conv` / `upsample` 有 1/3/8 线程
逐位一致测试。真实权重 v1.2.0 矩阵在 Apple M4 上补齐：released BF16 的 ×2
CPU/Auto/strict Vulkan 与 Q8_0 的 ×2 Auto/strict Vulkan 均含 CLI/HTTP，BF16 Auto 另含
×1 与 ×4 双 tile；CLI/HTTP 解码 RGB 一致。证据与诊断限制在
`tools/oracle/kandinsky-imagesr/validation.md`。

**同一次 review 定下的共享算子口径**：

* `src/ops/kernel/bf16/neon.rs` 的 4×4 微内核只改 token 间复用与寄存器布局，每行
  仍保持原来的向量累加顺序 ⇒ 对 LongCat 等直调调用方位级不变；
* `shaders/glsl/float_matmul_tiled.glsl` 的 64-token × 64-column tile 只改 staging
  与 barrier，归约轴没变 ⇒ z-image / tessera / ERNIE-Image 的结果不变；该 tile 的
  16 KiB 共享内存正好是 Vulkan 1.1 的下限，因此把 `FLOAT_MATMUL_TILED` 纳入
  `operator_workgroup_bytes`，报告更小共享内存的设备拿占位管线、记录器返回
  `UnsupportedShape` 走 CPU 回退；
* `src/vulkan/weight_transpose.rs` 的 typed 转置只改写回粒度（8 字节打包），输出
  字节与旧实现一致；
* 本 PR 不再新增单独的 Q8_0 tiled kernel：main 的 64×128 `q4_k_weight_only_tiled`
  已同时解码 Q4_K/Q5_K/Q6_K/Q8_0，ImageSR 改为调用 `enable_tiled_q8_and_k`；
  `OPERATOR_SHADERS` 里只追加 `attention_online_compact`（仅 ImageSR 全注意力在
  32 KiB 设备上启用，其它模型不受影响）；
* VAE GroupNorm 的并行 + BF16 舍入变体移进共享 `ops::nn::group_norm_ncthw_parallel`，
  模型层不再复制 GroupNorm 数学。

**教训**：共享算子「逐位不变」不能只靠读码断言——要么有等价的直接测试，要么在
`validation.md` 写出调用方与对照证据；多模型共用的 tile 大小变化要连带检查包含
同一 `.glsl` 的其它 shader（这里 `f16_weight_only_tiled` 也被同一 include 改到）。
### 4.122 aarch64 的半精度门被编译期开关短路了：`is_aarch64_feature_detected!` 在 `+fp16` 下恒为 `true`

**现象**（#548，华为 P10 / Kirin 970 / Android 9 报告）：`KvFormat::F16` 一发消息就
SIGILL（`ILL_ILLOPC`），`KvFormat::F32` 正常输出 ⇒ ⇒ 崩的不是模型也不是 prompt，是
**KV cache 的精度**。

⇒ ⇒ **根因**：`ops::dot` 里那两条手写汇编（`fmla .8h` 与 `fmlal`）**必须**靠编译期
特性才编得出来（LLVM 的 `fullfp16` / `fp16fml`），而守它们的那道门用的是
`std::arch::is_aarch64_feature_detected!` —— 那个宏在特性于编译期已启用时**展开成
`true`**（std 文档原话：「When the feature is known to be enabled at compile time
(e.g. via `-Ctarget-feature`) the macro expands to `true`」）。

⇒ ⇒ 于是这条链闭合了：**消费者为了让 crate 编得出来而加 `-C target-feature=+fp16`
⇒ 探测被短路成恒真 ⇒ 没有任何 CPU 特征检查能拦住它 ⇒ 在没有半精度算术的 CPU 上
（Kirin 970 的 A53/A72）第一条 `fmla` 就是 SIGILL**。⇒ ⇒ **「不支持就退回标量」那道
保护，恰好在需要它的那种构建下形同虚设。**

**实测确认**（本机交叉编译到 aarch64，看生成码）：`+fp16` 下 `is_aarch64_feature_detected!("fp16")`
编译出来就是常量 `1`；`+fhm` 下 `"fhm"` 同理；而 `+dotprod` 没有这个毛病（编译期没开
它，宏仍是运行期检查）⇒ ⇒ **这不是「探测写错了」，是「探测和它要守的东西被同一个开关
绑在一起」**。

⇒ ⇒ **修法分两层，第二层是第一层的前提**：

① **探测不再依赖编译期** —— 新模块 `src/ops/capability.rs` 直接读 `AT_HWCAP`（内核给的
答案，任何编译期开关都改不了它）：`fphp`（FEAT_FP16）、`asimdhp`（FEAT_ASIMDHP）、
`asimdfhm`（FEAT_ASIMDFHM）；`getauxval` 拿不到时退回读 `/proc/cpuinfo` 的 `Features`
行，再拿不到就回答「没有」（走标量）。Apple silicon 全都有这三样（ARMv8.5-A），直接答
「有」；FreeBSD / OpenBSD / Windows 保留 std 的探测，但**只在编译期开关没开的时候**（开了
那个宏就是常量，不能当证据）。

② **汇编不再要求整包开开关** —— 两条汇编各自带 `#[target_feature(enable = "fp16")]` /
`#[target_feature(enable = "fhm")]` ⇒ ⇒ **这个 crate 在 aarch64 上不需要任何 FP16 编译
开关就能编出来**（改之前 `cargo build --target aarch64-unknown-linux-gnu --lib` 直接报
`instruction requires: fp16fml`；改之后同一个命令通过，`+fp16`、CI 的
`target-cpu=neoverse-n1 +fhm`、以及报告者那套 `+fp16` 三种配置都通过）。⇒ ⇒ 这一步让
「没人被迫加 `+fp16`」成为可能，① 那道门才重新变成**运行期**的门。

⇒ ⇒ **顺带更正一条**：issue 里那张「波及面」表把 `vcvt`（f16 ↔ f32 转换）也算成需要
FEAT_ASIMDHP —— **不对**。A64 的浮点转换集（`fcvt` / `fcvtl`）**基线就含半精度**，标准库
自己的 aarch64 `vcvt_f32_f16` 也只标了 `neon`（实测：不带任何 FP16 开关就能编出
`fcvtl v0.4s, v0.4h`）⇒ ⇒ 真正要守的只有那两条**半精度算术**汇编，`ops::float` /
`ops::activation::gelu` / `ops::kernel::f16` 那几条转换路径**不需要**这道门。

⇒ ⇒ **门禁**：① `src/ops/capability.rs` 的单测把 `AT_HWCAP` 的位、`/proc/cpuinfo` 的
解析、以及「`dot.rs` 里不许再出现 `is_aarch64_feature_detected!("fp16" / "fhm")`」钉住；
② aarch64 CI 多两步 —— 一步用 `-C target-feature=-dotprod,-fp16,-fhm` 编译（那几个探测
因此仍是运行期的，跟 `-dotprod` 一个道理），一步**不带任何 FP16 开关真去 build**（必须
是 build 而不是 check —— `check` 不跑汇编器，看不见「目标没有这条指令」）。

**教训一**：**「运行期探测」和「编译期开关」绑在一起时，运行期那一半就不成立** —— 不是
宏写错了，是宏的语义（编译期已知 ⇒ 恒为 `true`）和它的用途（守一条编译期才编得出来的
汇编）天生冲突。⇒ ⇒ 凡是「为了编过所以要开某个开关」的代码，开关就会把守着它的探测
一起废掉 ⇒ ⇒ **这类探测只能问硬件**（`AT_HWCAP`、`/proc/cpuinfo`），不能问编译器。

**教训二**：**「编译期需要」和「运行期需要」是两条不同的轴** —— 汇编要 `fullfp16` /
`fp16fml` 才编得出来，跑它要 FEAT_ASIMDHP / FEAT_ASIMDFHM 才行。把前者搬到函数级
`#[target_feature]` 上，两条轴就分开了：**crate 不再要求消费者开那个开关**，而消费者
**万一**还是开了（比如别的原因），运行期的门依然是真的。

**教训三**：**issue 里的「波及面」要逐条复核，不要照单全收** —— 那张表把 `vcvt` 也列进去
了，而它其实是基线指令；照单全收会让这次修复多出三处不必要的门（多一道门就是多一处
「门自己出错」的机会）。⇒ ⇒ 判据是**那条指令在目标架构的基线里吗**，不是「它跟半精度
有关吗」。

**关联**：`src/ops/capability.rs`（新的探测模块）、`src/ops/dot.rs`（两条汇编的
`#[target_feature]` 与两处守门）、`scripts/ci-aarch64-suite.sh`（新增
`ops::capability::arm_tests` 过滤器）、`.github/workflows/ci.yml`（aarch64 job 的两个
FP16 开关与新增的 build 步骤）、`Cargo.toml`（`ggml-f16-dot-parity` 的说明）、
`README.md`（ARM64 一节）。

### 4.123 同一类 SIGILL 还有两处：一处在 aarch64 的 TTS 路径（#548 没覆盖到），一处在 x86 的 F16 转换

§4.121 修的是 `ops/dot.rs` 的两道门。**顺着「守卫必须覆盖被调函数声明的扩展」这条
不变式把整个仓库扫了一遍，才知道同一类 SIGILL 一共三处**，而且 #548 那个报告只碰到了
其中一处。

**① aarch64 的 TTS 路径（同一台 Kirin 970，同一个 SIGILL，#548 没覆盖到）** ——
`src/models/qwen3/tts/talker.rs` 的 `scale_f16_inplace` / `mad_f16_inplace` 用
`vmulq_f16` / `vfmaq_f16`（**FEAT_ASIMDHP**），而它们的分派是
`#[cfg(target_arch = "aarch64")]` ⇒ ⇒ **架构不是特性**：ARMv8.0 有 NEON、没有半精度
算术 ⇒ ⇒ 在 Kirin 970 上走 TTS 路径就是同一个 SIGILL。修法：改成**运行期**问硬件
（`ops::capability::has_fp16_simd()`），没有就退回标量版（标量版本来就是 x86 用的那份，
⇒ 数值也顺带与 x86 对齐了）。

**② x86 的 F16 转换（同一个形状，另一边）** —— `ops/float.rs` 的
`f16_slice_to_f32_avx2` 声明 `avx2 + f16c`，门却只查 `has_f16c()` ⇒ ⇒ 编译器被允许
在里面用 AVX2，而它**真的用了**：生成码里有 `vbroadcastss .LCPI4_0(%rip), %ymm0`
（AVX2-only）⇒ ⇒ **有 F16C 没有 AVX2 的 CPU**（Intel 那档关了 AVX2 的 Pentium）跑 F16
KV 时（写 K/V 走的正是 `f32_slice_to_f16`）⇒ **SIGILL**。修法：声明收成它真正需要的
`avx + f16c`（`vcvtph2ps` 是 VEX 编码，转换本身不需要 AVX2），门同步成
`has_avx() && has_f16c()`，并**新增 `has_avx()` 探针**（F16C 的指令是 VEX 编码 ⇒ 需要
AVX；而 AVX2 不需要 ⇒ 那批 Pentium 保住快路径）。

⇒ ⇒ **不变式**（这次写下来了）：

> **一个带 `#[target_feature]` 的函数，运行它之前的那道门，必须证明它声明的每一个
> 扩展都在；而且门必须是运行期的** —— `#[cfg(target_arch = ...)]` 只证明**架构**，而
> 架构不蕴含扩展（ARMv8-A 有 NEON 没有半精度算术；x86-64 有 SSE2 没有 AVX2/F16C）。

⇒ ⇒ **机器对账**：`scripts/simd_guard_audit.py --check`（CI 的 `simd-guard-audit` 一档）
把这条不变式变成门：

* **R1 运行期门**：调用点前面那道门证明的扩展，必须覆盖被调函数声明的每一个 ⇒ 现在
  **137 个调用点**逐个核过；
* **R2 编译期分派**：只靠 `#[cfg(target_arch = ...)]` 就到的调用点，被调函数只能用
  **架构保证**的扩展（aarch64 的 NEON、x86_64 的 SSE2）⇒ ⇒ 这一条当场逮住 ①；
* **R3 普查**：门在**上一层**（"薄包装"形状：包装函数自己没门，门在它的调用点）的
  **117 个调用点**脚本看不见（要跟调用图），⇒ 只计数、不判失败，但**数字印出来**，
  让这个盲区保持可见 ⇒ ⇒ 记进 roadmap。

⇒ ⇒ 脚本本身也有边界，写在它的 docstring 里：它读源码文本，不建调用图；门可以是直接
探针、**持有探针的局部变量**（`let use_avx2 = has_avx2_fma();`）、或 `HELPERS` 里
写明契约的辅助函数。

**教训一**：**修一类 bug 之前，先把这一类找齐** —— §4.121 修完 `ops/dot.rs` 就收工，
会以为「这一类」只有两行代码；实际同一形状散在三个地方，而其中两个（aarch64 的 TTS、
x86 的 F16 转换）**根本不在 issue 的描述里** ⇒ ⇒ 「守卫覆盖声明」是**仓库级**的
不变式，不是某个文件的事 ⇒ ⇒ 它的检查也必须是仓库级的（脚本 + CI 一档门）。

**教训二**：**`#[cfg(target_arch)]` 不是运行期门** —— 它证明的是「这台机器的架构」，
不是「这台机器的扩展」；而**架构不蕴含扩展**（ARMv8-A 有 NEON 没半精度，x86-64 有
SSE2 没 AVX2）⇒ ⇒ 凡是**编译期**分派到的东西，只能用**架构基线**的那部分扩展。

**教训三**：**`#[target_feature]` 声明的扩展是许可，不是事实** —— 声明了 `avx2` 的
函数里，编译器**就会**用 AVX2（哪怕源码里一句 AVX2 都没有：那个 `vbroadcastss ymm`
是编译器自己加的）⇒ ⇒ 声明必须**正好等于代码真正需要的**，多写一个就多一份「守卫没
承诺过」的义务。

**关联**：`scripts/simd_guard_audit.py`（新的审计）、`.github/workflows/ci.yml`
（`simd-guard-audit` 一档）、`src/ops/float.rs`（`has_avx()` 探针、两条 F16 转换的
声明与门）、`src/models/qwen3/tts/talker.rs`（TTS 的 F16 累加分派）、§4.121
（`ops::capability` 提供的运行期探测）、#548。

### 4.124 发 0.1.1 时顺手量出来的真下限：声明的 MSRV 是个没人验过的数字

发 0.1.1 之前想改一处打包元数据：`Cargo.toml` 里 `rust-version = "1.85"`，而代码
明显用了更新的东西（`is_multiple_of` 的整数版是 Rust 1.87）。改之前想先把真下限量出来，
结果量出来的东西比预想的难看，也比预想的更有意思。

**量出来的三个下限，取最高的那个：**

* **1.87** —— crate 自己的代码：`is_multiple_of`（整数版），在 `src/compute/linear.rs`
  与 `src/vulkan/dense.rs` 的热路径上。
* **1.88** —— 依赖集：`icu_* 2.3`（`idna` → `url` → `reqwest`）在 1.87 上直接拒绝编译，
  而这正是消费者默认解析到的那套。
* **1.89** —— **真正卡住的那个**：AVX-512 与 AMX 的内建函数（`std::arch::x86_64` 里的
  `stdarch_x86_avx512` / `x86_amx_intrinsics`）在 1.89 之前还是 unstable，而本 crate
  **无条件**用到它们。在 1.88 上编，238 个 `error[E0658]: use of unstable library
  feature`。

**1.89 上 `cargo check --locked --all-targets` 通过（exit 0，43 秒）**，所以下限是 1.89。

**为什么这个下限跟 CPU 无关**：内建函数必须**通过类型检查**，哪怕这台机器永远不会执行
它。所以哪怕一个下游用户永远不跑 AVX-512 的路径，crate 也得在 1.89 上才能编出来。
这条不是「我们的代码用了新特性」，是「stdarch 的某批内建函数在某个版本才稳定」。

**旧值 1.85 意味着什么**：cargo 不拦，1.85/1.86 的消费者一路编到 crate 自己的代码，
撞上一堆 `unstable feature`、`is_multiple_of` 不存在、依赖也要更高版本之类的错误，
而这些错误里没有一句在说「这个 crate 需要更新的工具链」。**crates.io 上的 0.1.0 写的
就是 1.85**，所以这不是纸面上的问题。

**这次把它钉住了**：CI 新增一档 `MSRV build`，用 `rustup toolchain install 1.89.0`
装出**声明的那一版**编译器，然后 `cargo +1.89.0 check --locked --all-targets`。版本号在
CI 里是写出来的字符串（不是从 action 的 tag 推出来的），就是为了能跟 `Cargo.toml`
对着看。**规矩：改 `rust-version` 必须同时改那一档 CI。**

**教训一**：**一个没人验过的声明等于没有声明**。`rust-version` 在这个仓库里躺了很久，
写的是 1.85，而实际下限是 1.89 —— 中间差了四个版本，**期间没有任何一处会红**。
⇒ ⇒ 声明型元数据的价值全在于「有人验」；没有验的那行字只是看着像约束的注释。

**教训二**：**下限是整张图的下限，不是某个文件的下限**。这个 crate 的下限有三个来源
（自己的代码、依赖集、stdarch 的稳定性），而最高的那个来自**第三方**（stdarch 的
AVX-512 内建函数何时稳定）。只看自己的代码会漏掉依赖，只看依赖会漏掉 stdarch。

**教训三**：**先量再改**。这次差点把一个没量过的数（1.88，只看了依赖的错误就下结论）
合进发布 PR —— 那个数比 1.85 好一点，但仍然是错的。改声明性数字之前，先把工具链装上，
真编一遍。

**关联**：`Cargo.toml`（`rust-version = "1.89"` 与它的注释）、`.github/workflows/ci.yml`
（`MSRV build` 一档）、§4.122（#550）、§4.123（#551）、#552（0.1.1 的版本号）。
