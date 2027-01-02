# `_ggml` 函数的使用边界

> 记录于 2026-11-06。这份文档回答一个具体问题：**仓库什么时候应该复刻 ggml 的算术，什么时候不应该。**

## 原则

仓库里有一批 `_ggml` 后缀的函数（`dot_f32_ggml`、`silu_ggml`、`softmax_ggml_inplace`、
`forward_prepared_ggml`、`ops/kernel/{f32,q8_0}/ggml.rs` 等）。它们复刻上游
llama.cpp / ggml 的**具体累加结构** —— 几个累加器、什么顺序 reduce、用哪个 `exp`
—— 目的是让结果与 ggml **逐位一致**。

**默认不新开这种函数。** 仓库的原则是：

> 实现并采用 `dot_f32` 这样的函数，尽量不采用 `dot_f32_ggml` 这样的函数，
> 仅当无法绕开时才使用。

### 为什么

1. **浮点加法不满足结合律。** 换一种累加顺序只是换了一种舍入，不是更正确。
   `(a+b)+c` 与 `a+(b+c)` 在 F32 下可以差 1 ULP，没有哪一边「更对」。
2. **ggml 的结构既不是精度最优，也不是速度最优。** 它是 ggml 在特定硬件、
   特定编译器、特定历史时期的选择。从精度和速度两个方向都很难证明它最优，
   因此没有理由让仓库默认遵循它。
3. **维护成本。** 每多一条 `_ggml` 路径，就多一份要维护、要测试、要和上游
   同步的算术。上游一改，这条路径就悄悄失效了。

## 验收与诊断是两种判据

仓库里有两个地方会问「这两个实现一样吗」，但两处的答案标准**不同**，
不要混：

| | 验收（判定这条路径能不能用） | 诊断（定位第一个分叉点） |
| --- | --- | --- |
| 判据 | **误差界 + 功能等价** | **逐位一致** |
| 适用对象 | 设备路径、投影 offload、任何「另一条实现」 | 与参考实现（llama.cpp / 官方 Python）比对的 host 路径 |
| 回答的问题 | 行为变了吗 | 算术变了吗 |

**设备路径不需要逐位**，理由是量化本身有损：同一份权重的两种读取方式
（host 的 NEON kernel 与设备的 shader）只差累加顺序，换顺序不等于更错；
反过来，逐位一致也不能说明精度更高 —— Q5_0 和 Q8_0 谁更准是量化档的问题，
与累加顺序无关。仓库对设备路径的验收门限一直是误差界加功能等价
（见 [VULKAN.md](VULKAN.md) 与 [UNIFIED_COMPUTE_VALIDATION.md](UNIFIED_COMPUTE_VALIDATION.md)）。

**逐位对拍真正的价值在诊断**：模型输出乱码时，需要能把两个实现一路二分，
定位到**第一个**分叉的层与张量，才谈得上「是哪个算子错了」。仓库里的
`RMI_PARITY_TRACE`（`src/models/nemotron_h/trunk/trace.rs`）与
`tools/oracle/nemotron3_nano/` 就是干这个的：它们是断点工具，不是验收工具。

一句话：**验收看误差界，诊断看逐位。** 两者都要，但不要用后者的标准去卡前者。

**量化模型的 host 路径同理，验收判据是行为级而不是逐位**：引擎读的是量化过的
GGUF，参考实现读的是原始权重，两边的 logits 本来就不可能逐位相同（权重量化误差
比任何累加顺序差异都大）。所以验收问的是**行为是否合理** —— 贪心 token 序列与
官方实现一致、输出在容差内（[tools/oracle/qwen3/validation.md](../tools/oracle/qwen3/validation.md)
是一次完整的记录：官方 PyTorch、仓库、llama.cpp 三方逐 token 全同）。**不要**为了
拿一个逐位数字，去把量化权重反量化进官方实现里重跑一遍：那个数字判不了分，只会让
「一致」看起来比实际更权威。逐位对拍该出现的地方是**出问题时**：用标量 oracle 与
trace 对照把两个实现二分到第一个分叉的张量。

### 何时停：对齐的分级（LFM3 审阅确立）

2026-10 的 LFM3-1.7B 适配审阅把上面的判据落成了一条可执行原则（记录原文）：

> **近似会带来精度损失，并不意味着 llama.cpp 的近似是最好的。我们永远对齐架构、
> 对齐计算逻辑，但没必要吹毛求疵追求完全比特对齐 —— 因为量化本身就是比特损失的事。**

| 该做 | 不该做 |
| --- | --- |
| 对齐架构：层数、注意力形态、归一化位置、门控语义、RoPE 的角度公式 | 对齐近似的实现细节：ggml 的 NEON 向量 exp 近似、四路 F32 横向求和 |
| 对齐计算逻辑：算子的数学定义、累加顺序、量化发生在哪一步 | 为了位级一致而关闭默认 SIMD、替换共享算子或加特例分支 |
| 记录残差落在哪个量级、是否可接受 | 把残差拆成逐算子的误差预算并追求归零 |

配套的两条方法论约束（同次审阅确立，写进了机器可读证据）：

- **scalar 控制不是加性分解**：`RMI_SCALAR` 同时改变 SIMD 归约与激活量化，
  `control_scope` 声明「controls are not an additive decomposition」——
  不能把 scalar 对照当作单个算子（如 dot）的归因。
- **经验阈值是回归报警线，不是证明**：`acceptance.scope` 声明
  「empirical regression alarms for these Q8_0 fixtures; not a proven
  graph-wide bound」——阈值防止数值变差，不宣称图级误差上界。

按这条分级，「把精确 exp 换成 Oracle 风格近似以求一致」是**反方向**动作：
Rust 的精确 exp 不劣于 ggml 的向量近似，近似换不来一致性，只会损失精度。
真正值得做的是去掉**与参考无关的舍入差异源**（如独立 sin/cos 的精确实现）
和测量**数值裕度**（哪里的输入差异容易被量化放大），那是对齐与鲁棒性，
不是对齐债。

## 参考实现的权威顺序

「跟谁对齐」有顺序：**官方实现 > pinned llama.cpp > 仓库自写参考**。

1. **官方实现**（上游官方仓库 / 官方 Python 包）定义「对」是什么。仓库手里有官方实现时，
   验收就该用它 —— Qwen3 的官方 PyTorch 参考在 `tools/oracle/qwen3/pytorch_qwen3.py`，
   三方 token 级对照记录在 `tools/oracle/qwen3/validation.md`。
2. **pinned llama.cpp** 是一个**独立实现**，不是标准。它的长处是「同一份权重下逐层可比」
   ⇒ 它是**诊断**（二分第一个分叉点）的天然对手；短处是它自己也会错，而它的算术结构是
   历史选择而不是最优（见本文开头）。**拿 llama.cpp 质疑仓库的实现，等于选错了参考** ——
   除非该模型声明的参考就是它（Gemma 4 的声明参考是 pin `3173a564`，
   `tests/gemma4_reference.rs` 与它比 raw-bit）。
3. **仓库自写参考**（`tools/oracle/*` 里的 numpy / torch replay）成本最低、覆盖面最广，
   但它是**我们自己写的**：只有当它照着上游的算法复现、并且与上游实现本身对过账时，它才能
   当参考；它不能反过来给仓库的实现判分。

配套的三条纪律：

- **逐位一致只对「该模型声明的参考」成立**，而且只在两侧读**同一份权重**时才有意义；
  跨量化档位的逐位对照没有意义 —— 量化本身有损，权重量化误差比任何累加顺序差异都大。
- **量化模型的验收是行为级**：贪心 token 序列与官方实现一致 + 输出在容差内
  （`tools/oracle/qwen3/validation.md` 是一次完整记录）。
- **`docs/MODEL_LIST.md` 的「参考实现」列写的是该模型声明的参考**，不是「与它逐位相同的
  承诺」；逐位结论的范围以 `docs/develop/REFERENCE_IMPLEMENTATIONS.md` 与各模型的验证
  文档为准。

## 允许引入的四种情况

| 情况 | 例子 |
| --- | --- |
| **无法绕开的精度问题** | 上游用某结构算出的值与仓库结构差异过大，导致量化档位翻转、输出崩掉 |
| **行为对齐问题** | 参考实现的**行为**（不是数值）依赖该结构，例如 softmax 掩码列必须恰好贡献 0 |
| **行为对齐测试** | 需要逐位复现参考实现才能定位第一个分叉点 |
| **精确数值测试** | 断言两个实现在特定位模式上完全一致 |

### 引入时必须同时满足

1. **注释写明为什么绕不开** —— 具体到「不用它会怎样」，而不是「为了对齐 ggml」。
   如果注释只写「对齐 ggml」，那它就不该存在。
2. **不改变默认路径的契约** —— 既有调用方继续走 `dot_f32` 等默认入口，`_ggml`
   是 opt-in 的并行入口（trait method 或独立函数）。
3. **命名与文档可发现** —— 新函数名带 `_ggml`，并在本文档登记它为什么存在。

### 一条对齐的代价账：Jina v5 Omni 音频塔（2026-12-10）

本文档说「默认不新开 `_ggml` 函数」，但没说**对齐了要付多少**。Jina v5 Omni 音频塔
是仓库里唯一一个**声明参考就是 llama.cpp** 的模型（`docs/MODEL_LIST.md`：
`llama.cpp @ b96806d`），所以这条账值得逐项记下来：**它最后决定了音频塔不与
llama.cpp 对齐**，而只保留行为上真正需要的那一处。

| 对齐项 | 非对齐版更快？ | 非对齐版更准？ | 不对齐的实测代价 |
|---|---|---|---|
| mel 预处理器（qwen3a → Whisper） | — | — | **尾块整段错**：0.2 s 音频的投影 5.53 vs 2.46，相关 0.46 —— 这是**用错了算法**，不是舍入差异 ⇒ **要改** |
| mel FFT 不许 FMA | **是**：+0.4% 的 mel = **+0.0007% 的音频塔** | 否 | 计入总偏差 |
| 层归一化方差（f32 树 vs f64 promote） | 略 | **是**（f64 promote 更准） | 计入总偏差 |
| 层归一化均值（和的 f32 舍入 + f32 除法） | 是（`sum_f32` 的 AVX2 比顺序 f64 累加快） | 否 | 计入总偏差 |
| F16 投影（`ggml_vec_dot_f16` 的累加顺序） | 否 | 否 —— 两边都把激活舍入到 F16（11 位尾数），只是累加顺序不同 | 计入总偏差 |
| 注意力点积（`ggml_vec_dot_f32` 的顺序） | 否 | 否 | 计入总偏差 |

测法：mel 取 `compute_log_mel_whisper` 在 480,000 样本（30 s）上跑 9 次取中位数；
音频塔取 `encode_audio` 处理一个 chunk 的墙钟；投影的偏差取仓库与
`tools/oracle/jina_audio/` 的 oracle 比对（见该目录的 README）。

**全部纯对齐项一起退回（保留 mel 预处理器修正）之后的实测**：

| 指标 | 值 |
|---|---|
| 音频编码器输出（soft token）的相对 L2 | **1.6e-3** |
| 音频编码器输出的余弦 | **0.9999987** |
| 最大的绝对差 | 1.93e-1（尺度 42.5） |
| 逐位相同的值 | 48 / 768,000 |
| **最终 embedding（1024 维，e2e）的余弦** | **0.999943** |
| **最终 embedding 的相对 L2** | **1.07e-2** |

e2e 那一行是拿**对齐版**（它的 soft token 与 llama.cpp 逐位相同）当 llama.cpp 一侧、
拿仓库自己的算术当另一侧，跑完整的 `--embedding --audio` 管线比出来的。LLM 把
soft token 的 1.6e-3 放大了约 7 倍到最终 embedding 的 1.07e-2 ⇒ **放大是有的，但余弦
0.99994 在检索里仍然是同一个向量**。

对照一下「真的裂变」长什么样：**修 mel 预处理器之前**（尾块用「复制最后一帧」而不是
静音）的同一个 e2e 管线，余弦是 **0.511** —— 那是另一个方向的向量。0.99994 与 0.511
之间的差距，就是「对齐」与「对齐错了」之间的差距。

**结论：ggml 的算术对这条音频塔的行为没有干扰**（e2e 余弦 0.99994），而对齐要付的
代价是 mel 里少一次 FMA 融合（0.0007%）加上一个更不准的方差归约。按本文档的原则
——**不对齐没有产生问题就不该对齐，不管模型是否声明对齐 ggml** ——音频塔走仓库自己的
算术，逐位一致**不是**它的判据。

**判据随之改成误差预算**：`jina_audio_projection_stays_within_the_llama_cpp_error_budget`
断言相对 L2 ≤ 5e-3 且余弦 ≥ 0.9999（实测 1.6e-3 / 0.9999987，约 3 倍余量）。这是
**回归报警线，不是证明**（见本文档「何时停」一节）。

**保留的 ggml 入口**（生产路径一个都不用，留给对拍与诊断）：
`ops::sum_sq_centered_f32_ggml`（`ggml_vec_cvar_f32` 的归约顺序）、
`ops::kernel::F16Kernel::forward_prepared_ggml`（`ggml_vec_dot_f16` 的累加顺序）。

**全有或全无**：单独对齐任意一项都拿不到逐位性（768,000 个投影值里会有
767,944～767,970 个不同），只会造出一个「既不是仓库默认口径、也不是 ggml 口径」的
混合体。要逐位一致就得五项一起上，代价是上面那张表。

## 现状：已有的 `_ggml` 函数

以下是**历史既有**，不是本次新增。它们的存在理由各不相同，收口方向也不同。

**清单于 2026-12-08 与代码逐个对账，2026-12-11 复核数字，2026-12-29 改成机器对账**
（`scripts/ggml_audit.py`，见下面的「对账命令」）。
此前这张表只登记了 10 个函数名；2026-12-08 那轮把数字补到了 **55 个**（当时分布在
18 个文件），漏掉的包括 GELU 一族、F16 dot 一族、Q8_K 的**有符号**量化器
（CPU + 设备各一份）、falcon_h1 的本地副本、gemma4 的 RoPE、Z-Image 的 linear 等。
**表里没有的 `_ggml` 函数一律视为未登记**；新增 `_ggml` 函数时按本文档的规矩同步补
这张表。

当前：生产代码里有 **43 个** `_ggml` 函数，分布在 17 个文件（2026-12-29 的普查）。
**43 个是「不同的名字」，48 是「定义处」** —— 两者不等，差的那几处就是**同名**的
函数（同一个名字住在两个文件里 ⇒ 算术不同）。这一点本身就是「同名不同义」会藏住
的证据：`main` 上按名字数只有 **41 个**（48 处定义），两对同名函数各占一行，被折叠
成了一个名字 ⇒ 清单里的数字从来就没能区分「41 个名字」和「41 个实现」。

**2026-12-29 的那轮把「55 个 / 18 个文件」这个数字本身改掉了**：代码在 2026-12-11
之后又动过（falcon 那份没有调用点的 `silu_ggml` / `softmax_ggml_inplace` / `v_expf_scalar`
删掉了、两个同名函数改了名），而那张表没有跟着改 ⇒
**文档自己写的数字与代码对不上，而且没有任何东西会发现**。

复核口径：**排除 `#[cfg(test)]` 块与 `tests.rs` / `matmul_tests.rs` / `*_tests.rs`**，
只数生产代码里的定义；`fn <name>_ggml…` 一律计入（包括 `pub(crate) fn`、
`unsafe fn` 这类前缀），格式辅助名（`from_ggml` / `from_ggml_type` /
`quantized_tensor_ggml_type_discriminator`）是**格式转换**而不是算子，按名字排除。
GLSL 那边的 `exp_ggml4` / `silu_ggml4` 也算进来（它们在 `shaders/glsl/exp_ggml.glsl`）。

对账命令（改了 `_ggml` 函数后重跑；**这条命令现在是 CI 的一道门**）：

```sh
scripts/ggml_audit.py --check
```

它做四件事：① 表里没有的生产 `_ggml` 函数（**未登记**）；② 表里有、代码里没有的
（**表过期**）；③ 一个名字住在几个文件、而表没有**一行**把它们列在一起
（**同名不同义**的坑）；④ 引言里那个「N 个 / M 个文件」的数字与普查对不上。
另有一条「每行都要写清存在理由与收口方向」的检查——理由与方向都写在表里，
脚本只检查它们**不是空的**。

| 函数 | 位置 | 存在理由 | 收口方向 |
| --- | --- | --- | --- |
| `dot_f32_ggml` / `dot_f32_ggml_avx2` | `src/ops/dot.rs` | x86 上复刻 ggml 的 4 个 256-bit 累加器归约；aarch64 上转发到 `dot_f32_neon`（与默认等价，也与 ggml 的 NEON 顺序等价） | **生产**：hy_simulmt 的 MoE 与注意力、inkling2 的 MoE router 在用 ⇒ 保留。**评测结论（2026-12-29）：不迁回默认入口** —— 迁回去等于换一份归约顺序，会改 hy_simulmt 的数值，而它的 oracle 只能在别的机器上重跑（口径见 `COMPLETED_NOTES.md` §4.45）。另一个同名函数已改名，见「同名不同义」一节 |
| `sum_sq_centered_f32_ggml` / `sum_sq_centered_f32_ggml_avx2` / `sum_sq_centered_f32_ggml_neon` | `src/ops/dot.rs` | 复刻 `ggml_vec_cvar_f32`：每 8（AVX2）/ 4（NEON）个平方先在 f32 lane 内归约，**只有每组的结果**才进入 f64 累加器；默认的 `sum_sq_centered_f32` 则把每个平方直接提升到 f64，更准但差一次舍入 | **不作默认**：Jina v5 Omni 音频塔曾用它与声明参考逐位对齐，实测那份对齐的行为收益是 0（余弦 0.9999987），代价是 mel 少一次 FMA 融合与一个更不准的方差 ⇒ 音频塔退回仓库自己的算术。**保留**为对拍/诊断用的 opt-in 入口（见上文「一条对齐的代价账」） |
| `dot_f16_ggml` / `dot_f16_f16_bytes_ggml` / `dot_f16_f16_bytes_ggml_avx2` | `src/ops/dot.rs` | ggml 的 F16 4 累加器 AVX2 归约（**尾巴用 f64 累加**） | **生产**：`dot_f16_f16_bytes_ggml` 那支被 qwen3 / qwen35 视觉塔、gemma4 ASR、qwen_image_2_1 VAE 在用；`dot_f16_ggml` 那支只有 hy_simulmt 在用。falcon_h1 用的是**它自己那份**（`dot_f16_ggml_scalar_tail`，见下面 falcon 那一组）⇒ 保留。**评测结论（2026-12-29）**：两者在 `n ≥ 32` 上**逐位相同**（新测试 `the_two_f16_ggml_dots_agree_from_32_elements_on` 钉住），`n < 32` 的回落不同（实测 `n = 31` 差 1 ULP）⇒ **不是同一份实现，也不能互相替换** |
| `gelu_ggml_f32` / `gelu_ggml_f16` / `gelu_ggml_f16_inplace` | `src/ops/activation/gelu.rs` | ggml 的 tanh GELU，保持乘法顺序且不用 FMA | **生产**：minicpmv / qwen35 / zdt 视觉塔、longcat / ernie_image / qwen_image_2_1 DiT、gemma4 trunk 在用 ⇒ 保留 |
| `gelu_ggml_f16_approx_mul_inplace` / `gelu_ggml_f16_approx_mul_inplace_avx2` / `gelu_ggml_f16_approx_mul_inplace_neon` | `src/ops/activation/gelu.rs` | 上一行那份的**向量化**变体：F16 gate 的舍入与 F16 结果的舍入都保留，只把 libm 的 `tanhf` 换成 Cephes 的 `tanh_approx`（对 libm 的最大绝对误差 1.8e-7）⇒ 与位级参照差在最后那一步 F16 存储的舍入 | **opt-in，当前没有生产调用点**（2026-12-29 核过调用点）：gemma4 明确**不用**它 —— 它的 pinned oracle 是逐位的，那点漂移（约 1e-7）会出现在 softmax 之前的 logits 里（`src/models/gemma4/trunk/forward.rs` 的注释写明「用不用是那个模型自己的决定」）。**保留**为可选入口。**2026-12-29 补登记**：这一族三份函数此前**没有登记**，而机器对账把它们抓了出来 |
| `silu_ggml` / `silu_ggml_inplace` | `src/ops/activation/silu.rs` | ggml 的多项式 `exp`，影响 softmax 掩码列是否恰好为 0 | **保留**（nemotron 专属）：aarch64 上 nemotron 的 SSM 分支与 oracle **逐位**（52 层 × 6 步，`NEMOTRON3_NANO_30B_MOE.md` §B5），那份记录就是这条路径测出来的 ⇒ 不用它，那份记录就不再是同一个东西。**评测结论（2026-12-29）：不迁回默认入口** |
| `exp_ggml_scalar` / `silu_ggml_inplace_neon` | `src/ops/activation/silu.rs` | 上面两个的内部实现（标量 exp / NEON 变体） | 随 `silu_ggml` |
| `softmax_ggml_inplace` | `src/ops/softmax.rs` | 同上 | **保留**（nemotron 专属）：这是**行为**对齐而不是数值对齐 —— 被掩掉的列必须恰好贡献 0（上游那里是 `exp(-inf)`），换成仓库自己的 softmax 就未必是 0 ⇒ 不用它会改 nemotron 的注意力输出 |
| `softmax_ggml_neon` | `src/ops/softmax.rs` | `softmax_ggml_inplace` 的 NEON 实现 | 随 `softmax_ggml_inplace` |
| `quantize_row_q8_k_ggml_into` | `src/ops/quant/mod.rs` | ggml 的**有符号** Q8_K 激活 scale 与 ties-to-even 舍入；2026-12-08 起它与标量路径**共用** `quantize_q8_k_block_signed`，是这份契约的唯一实现 | **生产**：ernie_image 在用 ⇒ 保留；两份实现已收敛。设备端同一份契约由 `src/vulkan/ops.rs` 里的 `record_quantize_q8_k_ggml` 记录 —— 那是**测试里的**辅助函数（`#[cfg(test)]`），按口径不进普查，所以它不再单独占一行 |
| `dot_f32_ggml_neon_order` / `dot_f32_ggml_stride` / `dot_f32_ggml_stride_padded` | `src/ops/kernel/f32/ggml.rs` | nemotron trunk 的 attention 需要 stride/padding 语义；这一组是 ggml 的 **aarch64** 归约顺序（4 个 4-lane 累加器 + 树形归约），x86 上是它的标量转写 | **保留**（nemotron 专属）：aarch64 上 nemotron 与 oracle 逐位的那 52 层 × 6 步记录依赖它。**2026-12-29 改名**：它原来也叫 `dot_f32_ggml`，与 ops/ 层那支同名不同义（见「同名不同义」一节）⇒ 名字里现在带 `_neon_order`，说清它复刻的是哪条上游路径 |
| `forward_f32_rows_ggml` / `matmul_f32_vs_f32_ggml` / `dot_f32_ggml_bytes` | `src/ops/kernel/f32/ggml.rs`（同名的那份在 `src/ops/kernel/f16/mod.rs`：F16 kernel 的**方法**，走 ggml 的 F16 dot，不是 NEON 顺序） | `forward_prepared_ggml` 的默认实现：按 ggml 的 NEON 归约顺序出行 | 随 nemotron 评估 ⇒ **保留**（同上，那 52 层 × 6 步的记录依赖它）。F16 kernel 那份是 **opt-in 能力**（见下一行的 F16 那一支） |
| `matmul_q8_0_vs_q8_0_ggml` | `src/ops/kernel/q8_0/ggml.rs` | 挂在 `forward_prepared_ggml` 默认 trait 方法上 | **保留**（nemotron 专属）：它复刻的是 ggml 的 **NEON** 分支（4 个 lane 累加器、两个 block 交错）⇒ 与 falcon 本地那份（**AVX2** 分支）是**上游的两条不同路径**，不是两份重复实现 ⇒ 两份都要留 |
| `forward_prepared_ggml` | `src/ops/kernel/trait_.rs`（实现在 `src/ops/kernel/f32/mod.rs`、`src/ops/kernel/f16/mod.rs`、`src/ops/kernel/q8_0/mod.rs`、`src/ops/kernel/vulkan.rs`） | nemotron trunk 的 matmul 入口 | **生产**（nemotron 专属）⇒ 保留。**F16 那一支是 opt-in 能力**：它唯一的用户是 Jina v5 Omni 音频塔，而那座塔实测对齐的行为收益是 0（余弦 0.9999987）⇒ 塔退回仓库自己的算术。**但那是那座塔的性质，不是这份能力的性质** —— 一个 pinned oracle 是逐位的模型（gemma4 的就是）需要上游那个 F16 舍入 ⇒ 能力留着，契约由 `the_f16_ggml_projection_rounds_the_activation_to_f16` 钉住（与 `sum_sq_centered_f32_ggml` 同一类） |
| `apply_rope_ggml` | `src/models/gemma4/trunk/forward.rs` | Gemma 4 的 RoPE 要与 ggml 的 `ggml_rope_cache_init` + 融合旋转一致 | **生产**：gemma4 trunk ⇒ 保留 |
| `precompute_ggml_f16` | `src/models/qwen3/vision/mod.rs` | 保留 GGML 的 F16 权重，并在每个 linear 边界对激活舍入 | **生产**：diffusion 入口 ⇒ 保留 |
| `linear_into_ggml` / `matmul_q8_0_ggml` | `src/models/diffusion/z_image/mod.rs` | Z-Image 的 linear 路径要与 ggml 的乘法顺序和量化一致 | **生产**：Z-Image DiT ⇒ 保留 |
| `run_matmul_ggml` / `q8_matmul_ggml` / `vec_dot_q8_0_q8_0_row_ggml` | `src/models/falcon_h1/trunk/forward.rs` | Falcon 本地的 Q8_0 × Q8_0 matmul，用 ggml 的 **AVX2** 归约顺序（每个 block 一个 f32 累加器） | **opt-in 诊断路径，不是生产路径**（2026-12-29 更正）：默认走仓库自己的 `run_matmul`，这一支要 `RMI_FALCON_GGML=1` 或 `with_ggml_kernel` 才开 —— 表里原来写「生产」是错的。**保留**：它复刻的是 ggml 的 **AVX2** 分支，ops/ 层那支复刻的是 **NEON** 分支 ⇒ 上游的两条路径，两份都要留（**评测结论：不是重复实现**） |
| `dot_f16_ggml_scalar_tail` / `dot_f16_ggml_scalar_tail_avx2` / `ssm_scan_row_ggml` / `ssm_scan_row_ggml_avx2` / `rms_norm_ggml` | `src/models/falcon_h1/trunk/forward.rs` | Falcon 本地副本：`ssm_scan_row_ggml` 是 Mamba-2 的 scan，要与 `ggml_compute_forward_ssm_scan_f32` 逐步一致（递归会放大 1 ULP）；`dot_f16_ggml_scalar_tail` 是 ggml 的 F16 AVX2 顺序 + **标量 f64 尾巴**；`rms_norm_ggml` 是 ggml 的 rms_norm（标量 f64 平方和） | **生产**（falcon 的注意力与 norm 走它们）⇒ 保留。**2026-12-29 改名 + 更正**：① 原来也叫 `dot_f16_ggml`，与 ops/ 层那支同名 —— 实测两支在 `n ≥ 32` 上**逐位相同**、`n < 32` 的回落不同（差 1 ULP），**不是**文档原来写的「ops 那支是单累加器 + f32 尾巴」（那是 `dot_f16_f16_bytes_avx2`，不是 ggml 那支）⇒ 名字改成 `_scalar_tail`，说清它的回落是什么；② `rms_norm_ggml` 与共享的 `rms_norm` **不同**（共享那份额 8 个一组树形归约，这份额是标量 f64 累加）⇒ 不能合并。本地副本原来的 `silu_ggml` / `softmax_ggml_inplace` / `v_expf_scalar` **没有任何调用点** ⇒ 已删 |
| `q5_0::neon::*` / `q5_1::neon::*` | `src/ops/kernel/q5_{0,1}/neon.rs` | **生产 kernel 本身**，被重写成 ggml 结构 | 见下方「注意」 |
| `exp_ggml4` / `silu_ggml4` | `shaders/glsl/exp_ggml.glsl` | ggml 的 `ggml_v_expf`，Mamba-2 的 conv/gate 的 SiLU 必须与 CPU 的 `silu_ggml_inplace` 同一位，否则 1 ULP 会被 Mamba-2 递归放大。仓库自带的 `exp_approx_neon.glsl`（求值顺序不同）与 `exp_accurate.glsl`（更高阶多项式）都不是 ggml 的那一个 | **保留**（nemotron 专属）：与 CPU 那份 `silu_ggml_inplace` 是同一个契约的两端 |

### 注意：Q5_0/Q5_1 的 NEON kernel 是生产代码

这两个**不是**「为对齐而存在的副本」，而是 Q5_0/Q5_1 在 aarch64 上的**唯一**
NEON 实现（默认 dispatch 就走它）。它们之所以长成 ggml 的样子，是因为对齐
过程中发现仓库原有的累加结构与 ggml 不同，会导致 30B 的输出分叉，于是把
**生产 kernel 本身**改成了 ggml 结构。

这意味着**其他模型也在用这份 kernel**。若其他模型原本有自己的数值基线，
这次重写可能改变了它们的结果。收口方向：

- 确认其他模型的既有 oracle 是否仍成立（跑一遍它们的 reference 测试）；
- 若某个模型因此分叉，评估是它该跟着变，还是该给它保留旧结构。

## 同名不同义：两对 ggml 的 dot，以及它们现在的名字

仓库里其实有**两组**同名不同义的函数。2026-12-29 两处都改了名 —— 名字自己说清
复刻的是上游哪条路径，读代码的人不必再靠记忆区分：

| 位置 | 现在的名字 | 签名 | 复刻的是上游哪条路径 |
| --- | --- | --- | --- |
| `src/ops/dot.rs` | `dot_f32_ggml` | `(a: &[f32], b: &[f32], n: usize) -> f32` | **x86 AVX2**：4 个 256-bit 累加器 + pairwise reduce；aarch64 上转发到 `dot_f32_neon`（默认那一份，与 ggml 的 NEON 顺序等价） |
| `src/ops/kernel/f32/ggml.rs` | `dot_f32_ggml_neon_order` | `(x: &[f32], y: &[f32]) -> f32` | **aarch64 NEON**：4 个 4-lane 累加器 + 树形归约；x86 上是它的标量转写；另有 `_stride` / `_stride_padded` 变体 |
| `src/ops/dot.rs` | `dot_f16_ggml` | `(a: &[u16], b: &[u16], n: usize) -> f32` | ggml 的 **F16 4 累加器 AVX2** 归约，尾巴用 f64 累加；`n < 32` 时回落到仓库自己的 8-wide AVX2 dot，aarch64 上回落到 NEON |
| `src/models/falcon_h1/trunk/forward.rs` | `dot_f16_ggml_scalar_tail` | `(a: &[u16], b: &[u16], n: usize) -> f32` | **同一份 AVX2 归约**，但回落是标量 f64 累加（`n < 32` 与所有非 x86 目标） |

**F32 那组**：**aarch64 上两者等价**（都走 4 个 4-lane 累加器 + 树形归约的结构）；
**x86 上不等价**（前者 4 个 256-bit 累加器，后者是 4 个 4-lane 累加器的标量转写）
—— 实测在 `n = 16 / 32 / 33` 上差 1 ULP
（`the_two_f32_ggml_dots_are_different_orders`）。
⚠️ 这一节原来写后者是「单累加器」，**那是错的**：它的标量转写同样是 4 个 4-lane
累加器 + 树形归约。

**F16 那组**（这一节原来没有，因为它被当成了 falcon 的一段）：两支在 `n ≥ 32` 上
**逐位相同**（`the_two_f16_ggml_dots_agree_from_32_elements_on`），`n < 32` 的回落
不同 ⇒ 实测 `n = 31` 差 1 ULP
（`the_two_f16_ggml_dots_diverge_below_32_elements`）。
⚠️ 文档原来写「ops/ 层那支是单累加器 + f32 尾巴」，**那是错的**：那是
`dot_f16_f16_bytes_avx2`（**非** ggml 的那一支）；ggml 那支同样是 4 个累加器 +
f64 尾巴。
⇒ 两支**不是**同一份实现，**也不能互相替换**：换过去会改 hy_simulmt 或 falcon 的
数值，而它们的 oracle 只能在别的机器上重跑 ⇒ 保留两份，名字改成能看出回落的那一个。

**falcon_h1 还带着 `rms_norm_ggml` / `ssm_scan_row_ggml`**（`src/models/falcon_h1/trunk/forward.rs`）：
`rms_norm_ggml` 是 ggml 的 rms_norm（**标量 f64 平方和** + f32 的 mean/scale），
与共享的 `rms_norm`（每 8 个一组树形归约）**不同** ⇒ 不能合并；
`ssm_scan_row_ggml` 是 Mamba-2 的 scan，要与
`ggml_compute_forward_ssm_scan_f32` 逐步一致（Mamba-2 的递归会放大 1 ULP），
共享层没有对应的一份 ⇒ 留在 falcon。

它原来还带着 `silu_ggml` / `softmax_ggml_inplace` 两个同名函数 —— **这两个从来没有
调用点**（falcon 的激活走 `crate::ops::silu`，注意力走自己的路径），而文档上一度把
它们写成"falcon 的 `silu_ggml` 走 AVX2 的 `v_silu`（n ≥ 8）加标量 libm 尾巴" ——
那句是**错的**：它其实走的是 ggml 的多项式 `exp`（`x / (1 + v_expf_scalar(-x))`），
与 ops/ 层同族，而且那个 `v_expf_scalar` 与 ops/ 层的 `exp_ggml_scalar`
**逐位相同**（3M 随机值 + 边界值实测 0 差异）。⇒ 一并删掉了，见上方表里的那一行。

### falcon 的 SiLU 现在用的是 libm，这是**对的**，别改成多项式

falcon 的三个 SiLU 调用点（`forward.rs` 的 conv 后、z-gate、FFN swiglu）走的是
`crate::ops::silu`，即 `x / (1 + libm expf(-x))`。**这与 falcon 的 oracle 一致**，
因为 falcon 的 oracle 用
[`tools/oracle/shared/build_llama_oracle.sh`](../../tools/oracle/shared/build_llama_oracle.sh)
建（`REFERENCE_IMPLEMENTATIONS.md` 里那一行）：`-U__SSE2__` + AVX2 / FMA / AVX512
全关 + `-ffp-contract=off`。在这个构建下 ggml 的 `ggml_vec_silu_f32` **整个落到标量
尾巴**，走 `ggml_silu_f32(x) = x/(1.0f + expf(-x))` —— **libm**。

⇒ falcon 在 SiLU 这一步与它的 oracle 走的是同一条路。（falcon 整体还不是逐位对齐：
`REFERENCE_IMPLEMENTATIONS.md` 那行记着"张量级 Q8 matmul 与 `hsum_float_8` 归约顺序
仍存在 ulp 级差异"。但那是 matmul 的账，不是 SiLU 的。）

⇒ 换成 ops/ 层那份多项式 `silu_ggml` 反而会**让 falcon 的 SiLU 对不上它的 oracle**。
Mamba-2 的递归会放大 1 ULP，所以这条尤其不能动。

将来若要给 falcon 换 SiLU，先确认换的是哪一份：**换 libm → 多项式会破坏当前的
一致**；而 ops/ 层已经有的 `silu_ggml` 正是那份多项式（见下节），不需要在 falcon
里再放一份。

## 口径：`_ggml` 的 SiLU 只在 aarch64 上是「逐位」的，x86 上没有这个说法

ops/ 层的 `silu_ggml`（`src/ops/activation/silu.rs`）是 ggml 的**多项式** `exp`。
实测它与上游的 **ARM NEON** 和 **x86 AVX2+FMA** 路径**逐位相同**（3.19M lane
随机样本 + `|x| = 86..130` 边界扫描 + 整组/单 lane 溢出各一组，全部 0 差异）——
上游这几个变体的系数与结合顺序其实是一样的，先前文档里"x86 用的是不同的多项式"
那句是**错的**，已改。

但"逐位"这句话**只在 aarch64 上成立**。逐个上游构建看：

| 上游构建 | 上游的 SiLU | 与仓库 `silu_ggml` 的差异 |
| --- | --- | --- |
| aarch64（NEON） | NEON 4-lane 组 + libm 尾巴 | **主体逐位相同**；尾巴那 1–3 个元素用 libm，仓库用多项式 |
| x86 AVX2 + FMA | AVX2 8-lane 组 + libm 尾巴 | 主体逐位相同；尾巴同理 |
| x86 SSE2（**无** FMA） | SSE2 4-lane 组，`MADD128` 未融合 | **不同**：真实激活分布上 **0.46%** 的元素差 1 ULP |
| x86 纯标量（`-U__SSE2__`） | 整个落到 libm `expf` | **不同**：真实激活分布上 **26.6%** 的元素不同，最大相对差 3.3e-7 |
| x86 AVX512 | `_mm512_scalef_ps` | 结构不同，仓库无对应实现 |

（差异率是在 N(0,3) 分布上取 200 万样本实测的 silu **值**的逐位不同比例。）

⇒ **所以"x86 上还没有一份逐位 ggml SiLU"这个说法本身是错的**：x86 上根本没有一个
"逐位 ggml SiLU"可对 —— 上游在 x86 上有四种互不相同的实现，而仓库对的是其中两种
（NEON 与 AVX2+FMA）的**主体**。真正的问题不是"少写一个 x86 版"，而是：

- **aarch64 上已经逐位的部分**：nemotron 的 SSM 分支（`mamba2_xbc` = conv1d 输出
  经 SiLU 之后，是 oracle 抓的检查点之一）**在 aarch64 上是逐位一致的**，见
  [`NEMOTRON3_NANO_30B_MOE.md`](NEMOTRON3_NANO_30B_MOE.md) §B5（52 层 × 6 步）。
  那条记录要求 oracle 与 Rust 两侧都在 `-march=armv8.2-a+dotprod` 下编译 ——
  **是 aarch64**。4B 的口径写的是"Q8_0 标量路径"。
- **x86 上没有任何逐位声明**：nemotron 的 oracle 构建
  ([`tools/oracle/nemotron3_nano/build_oracle.sh`](../../tools/oracle/nemotron3_nano/build_oracle.sh))
  只关 `GGML_SSE42`（那是 SSE4.2），**SSE2 是 x86-64 基线，关不掉** ⇒ 那个构建在 x86 上
  走的是上游的 **SSE2** 路径，而仓库走融合多项式 ⇒ **x86 上这两侧本就不逐位**。
  这不是 bug（x86 上没人声明过逐位），但**它意味着 x86 上跑 nemotron 的对拍会红**。
  那份脚本的注释原先写着"On x86 the build is scalar-only ... so the reference matches
  this repository's scalar path bit for bit" —— **那句话对 x86 是错的**（SSE2 没被
  关掉），2026-12-12 已改（见下）。

**因此这条不是"写代码"，是"把口径写清楚"**（2026-12-12 已做完）：

1. **`build_oracle.sh` 那句注释已改对**（`tools/oracle/nemotron3_nano/build_oracle.sh`）。
   脚本本身**没动** —— 加 `-U__SSE2__` 也救不回来：那样整个向量都落到 libm 的
   `expf`，与仓库的多项式差 **26%** 的值（见下面的「尾巴」一节）。x86 上**不存在**
   一份能逐位对上仓库多项式的上游构建，所以 x86 侧的对拍**预期为红**，脚本的用途
   是"能把对拍跑起来"，不是"逐位"。
2. **`SUPPORTED_MODELS.md` 里 nemotron 的逐位口径已限定为 aarch64**（30B 那条的
   `Verified` 单元格与「数值」段落都写了"是 aarch64"，并指向本节）。4B 那条不受影响：
   它对的是**仓库的标量路径**（libm 的 `expf`）与上游的标量构建，不是多项式版。
3. **尾巴的规则与量级已记下来**（下一节）。

### 尾巴：上游用 libm，仓库用多项式，长度不是组长的倍数就会露

上游的 `ggml_vec_silu_f32`（`ggml/src/ggml-cpu/vec.cpp:380-415`）按组处理，最后
剩下 `n mod group` 个元素**落到标量尾巴**：

```cpp
    for (; i < n; ++i) {
        y[i] = ggml_silu_f32(x[i]);   // x/(1.0f + expf(-x))，libm 的 expf
    }
```

`group` 随构建而变：AVX512 是 16，AVX2+FMA 是 8，**ARM NEON 与 x86 SSE2 都是 4**。
仓库的 NEON 路径（`src/ops/activation/silu.rs`）把尾巴也用多项式算，所以：

> **上游的尾巴 = libm，仓库的尾巴 = 多项式 ⇒ 长度不是组长倍数时，最后那几个元素
> 与上游不同。**

当初 nemotron 在 aarch64 上逐位过了，是因为那些检查点的长度**恰好都能被 4 整除**，
没有尾巴 —— **这是巧合，不是保证**，换个维度就会露出。

量级（2026-12-12 本机实测，x86-64 / Rust，N(0,3) 取 200 万样本，比较仓库的
`silu_ggml` 与 libm 的 `x/(1+expf(-x))`）：**26.12% 的值不同，最大相对差 3.22e-7**。
也就是说尾巴里大约四分之一的元素会差 1 ULP 上下 —— 对 Q8_K 激活量化来说
1 ULP 足以翻一个量化档（这正是 SSM 分支要多项式而不是默认 silu 的原因）。

**这条口径属于 ops/ 层**（`silu_ggml_inplace` 已经在那里），**不属于任何模型目录**。
放在模型目录里会有两个后果：ops 那份改了它不跟着改；第二个模型再需要同样的对齐时
又得抄一份。它**不是** falcon 那份本地副本能顶的 —— falcon 那份从来没有调用点，
而且它抄的是多项式版，对的是 NEON/AVX2+FMA，对不上 falcon 自己的标量 oracle
（falcon 的 oracle 用 shared 脚本，那里有 `-U__SSE2__`，上游整个落到 libm）。

### x86 上把 SSE2 层关掉：`-U__SSE2__` 救不回来，得在源码层关（2026-12-18）

上面那张表里「x86 纯标量（`-U__SSE2__`）」那一行的前提，是 `-U__SSE2__` **真的**关掉了
SSE2。**它没有。** 原因在 intrinsics 头文件：

```cpp
/* <emmintrin.h> 等 Intel 头文件自己会 #define __SSE2__ */
```

`ggml/src/ggml-cpu/vec.h` 与 `vec.cpp` include 了这些头 ⇒ `__SSE2__` 在**预处理阶段**又被
定义回来 ⇒ `#elif defined(__SSE2__)` 的分支照旧编译进去 ⇒ 所谓「标量 oracle」在 x86 上
其实是 **SSE2 oracle**：

- `ggml_v_silu` 走 SSE2 的多项式 `exp`（`MADD128` 未融合），而仓库的标量路径走 libm
  `expf` ⇒ **第一个 SwiLU 张量就有 26.5% 的元素差 1–4 ULP**（最大相对差 3.07e-7，
  2026-12-18 实测，Nanbeige4.3-3B Q8_0 的对拍）——这与本节「尾巴」一节量到的
  「libm vs 多项式 = 26.6% / 3.3e-7」是同一个签名；
- `ggml_vec_cvar_f32` 与 `ggml_vec_soft_max_f32` 的归约也还在向量顺序里（f32 向量序，
  而标量回落是 f64 序）。

⇒ **关得掉**，只是要在**源码层**关。`tools/oracle/nanbeige/build_oracle.sh` 现在把
`defined(__SSE2__)` 换成 `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))`
（`vec.h` 1 处、`vec.cpp` 4 处），并加 `-DGGML_RMI_NO_SSE2`。关掉之后整个向量路径落到
标量实现（libm `expf`、f64 归约）——**正是仓库 `RMI_SCALAR=1` 构建做的事** ⇒ 两侧逐位
对上：1733 条记录（embedding、44 层各 13 个检查点、轮间归一化、每步 166144 个 F32
logits）零差异。

⇒ 这条改动只在 oracle 的**参考侧**，不动引擎的任何算子；ARM 不受影响（NEON 分支是单独
guard 的）。共享脚本 `tools/oracle/shared/build_llama_oracle.sh` **没有**跟着改：它服务
的其他模型在 x86 上的对拍基准就是「SSE2 oracle」那份记录，换基准等于换掉它们已验证的
数字，要换得逐个模型重跑（见 `COMPLETED_NOTES.md` §4.45）。

### 共享 oracle 的「真标量」是**可选**的，不是默认（2026-12-18）

`tools/oracle/shared/build_llama_oracle.sh` 现在支持 `RMI_ORACLE_SCALAR=1`：它在**源码层**
把 `defined(__SSE2__)` 换成 `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))` 并加
`-DGGML_RMI_NO_SSE2`，与 `tools/oracle/nanbeige/build_oracle.sh` 同一手法。两种模式都验过：

| 模式 | `ggml_vec_swiglu_f32` 里的 SSE2 指令数 | 用途 |
| --- | --- | --- |
| 默认（`RMI_ORACLE_SCALAR=0`） | 6（**SSE2 oracle**） | 其它模型在 x86 上已验证的基准数字 |
| `RMI_ORACLE_SCALAR=1` | 0（**真标量**） | 排错：与仓库 `RMI_SCALAR=1` 构建同口径 |

**为什么不是默认**：共享脚本服务的模型（Qwen3 等）当初就是拿「SSE2 oracle」测出它们
的数字的；换默认等于换掉那些已验证的基准，要**逐个模型重跑**。

**但「SSE2 是差异的来源」这个猜测是错的**（2026-12-18 实测）：Qwen3-0.6B 的 Q4_0 档在
**两种参考下，首个分叉的位置与数值完全相同** —— `attn_proj` layer 0 row 0 element 1，
引擎 `0x3fcf130e` vs 参考 `0x3fcf130d`（1 ULP）；「a」这个 prompt 下 11397/13312 个
元素不同、逐行相对 L2 最大 1.9e-7（另两个 prompt 上最大的逐行相对 L2 3.3e-4 / 8.1e-4，
那是被**激活量化档位翻转**放大的，不是算术错误）。两种参考只有「多少个元素不同」略有
差别（SSE2 参考的 SiLU 是多项式，会多移几个元素），**首个分叉点不动** ⇒ 差异在
**引擎自己的量化 matmul 归约顺序**里，与 oracle 怎么构建无关。这也正是仓库既有的口径
（`tests/inference_parity.rs`：量化 matmul 的累加顺序差是末位差，不该用逐位卡）。

### F16 KV 的注意力：上游把 query 与概率也**舍入到 F16**（2026-12-18）

F16 KV 的注意力**在任何架构上都不可能与上游逐位一致** —— 这不是归约顺序问题，是
**算子的精度等级**不同。

**机制**（`ggml/src/ggml-cpu/ggml-cpu.c`）：

```c
[GGML_TYPE_F16] = {
    .from_float   = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
    .vec_dot      = (ggml_vec_dot_t) ggml_vec_dot_f16,
    .vec_dot_type = GGML_TYPE_F16,   // <== src0 是 F16 ⇒ src1 也要变成 F16
    .nrows        = 1,
},
```

F16 KV cache 让上游把注意力算成两个 `ggml_mul_mat`：`kq = mul_mat(k_f16, q_f32)` 与
`kqv = mul_mat(v_f16, probs_f32)`。而 `ggml_compute_forward_mul_mat` 里有

```c
if (src1->type != vec_dot_type) { ... from_float(...) }   // F32 的 src1 被舍入成 F16
```

⇒ **query 与 softmax 概率都被舍入到 F16**，两个点积都是 **F16 × F16**（累加器是
`ggml_float`，即 f64）。这一段在 ggml 的**通用**代码里，与架构无关。

**本仓库的做法**（`src/models/llama/trunk/forward.rs::attention_head_f16` +
`src/ops/dot.rs::dot_f16_f32` / `vec_mad_f16_f32`）：**key 是 F16（存储格式），query 与
概率保持 F32**，点积在 F32 里累加。⇒ **本仓库这一侧更精确**。

**实测（三层证据，Nanbeige4.3-3B Q8_0，x86-64，llama.cpp `b96806d`）**：

1. *ggml 层*：同一个 F32 激活、同一个 F16 权重，`mul_mat(F16, F32)` 与
   `mul_mat(F32, F32)` 的相对差 1.4e-6…1.7e-5（n = 64 / 128 / 3072）——**只**因为
   激活被舍入成了 F16。
2. *模型层*：拿 trace 里的 `q_rope` / `k_rope` / `v_proj` 重建 layer 0 的注意力输出，
   三种候选算术里只有一种能对上：
   - 「key F16 + query F16 + 概率 F16」对上**上游**的 F16 KV trace，相对 L2 **2.1e-8**；
   - 「key F16 + query F32 + 概率 F32」对上**本仓库**的 F16 KV trace，相对 L2 **6.1e-7**；
   - 其它组合都在 1e-4…1e-3 量级，对不上任何一侧。
3. *差在哪一步*：step 0（只有一个缓存 token，softmax 概率恒为 1）两侧只差 **1 ULP**
   —— 那时还没进概率；step ≥ 1（概率不再是 1）才分叉，机制与「上游把 query 舍入成
   F16 ⇒ 分数变了 ⇒ 概率变了」完全吻合。

**差距有多大**：F16 KV 下引擎与上游的 `attn_values` 相对 L2 最大 **1.2e-2**（layer/step
最坏值），最终 logits 相对 L2 最大 **1.8e-3**；**两侧的 greedy token 相同**
（`[165999,165999]`）。而且这**小于 F16 格式自身的代价**：把 KV 从 F32 换成 F16，
上游侧 logits 位移 1.6e-3、本仓库侧 1.7e-3 ⇒ 两侧的 F16 KV 互差（1.5e-3）落在
**格式噪声地板以内**。

**它是怎么变成现在这样的**（git 历史）：Nanbeige4.2 的 PR（`a2221fe4`）里
`attention_head_f16` **就是上游的算术**（`f32_slice_to_f16(q)` → `dot_f16` →
`f32_slice_to_f16(probabilities)` → `dot_f16`）⇒ aarch64/NEON 上 F16 KV 逐位一致
（4618 条记录）测的就是那一版。紧接着的 `29ac375e` 把它**改回仓库基线**
（`dot_f16_f32` + online softmax，**不**舍入 query 与概率），理由写在提交信息里：
「Restore the baseline exact math so no other model silently shifts」—— 因为那是
**所有 llama 族模型共用**的路径。⇒ 逐位性是在那次回退里丢掉的，**与架构无关**。

⇒ **口径**：

- F16 KV 的注意力**不声明与上游逐位一致**（任何架构都不声明）；
- 验收按**误差**（`tests/nanbeige.rs` 的 `F16_KV_ATTENTION_RELATIVE_L2` /
  `F16_KV_LOGITS_RELATIVE_L2`）加**行为等价**（greedy token 相同）；
- F32 KV 的注意力**仍然逐位**（本仓库这一侧与上游在 F32 上完全一致，见同节第一条）；
- 要改回上游语义**不是**「修 bug」，是**把更精确的一侧换成更不精确的一侧** —— 需要
  按共享算子的规矩逐个调用方取证。

## GDN 归一化：两代 llama.cpp 的两个公式

这不是 `_ggml` 函数，但属于同一类问题：**上游改了结构，仓库必须选一个**，
所以登记在这里。

llama.cpp 的 GDN q/k 归一化换过公式：

| llama.cpp | 结构 | 公式 |
| --- | --- | --- |
| `11fe0215` 及更早 | `build_gdn_l2_norm` = `ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))` | `x / sqrt(sum(x²) + eps)` |
| `b96806d` 起 | `ggml_l2_norm` | `x / max(sqrt(sum(x²)), eps)` |

差在 epsilon 的位置：旧公式把 `eps` 加进平方和里，新公式让它当下限。
`eps = 1e-5`、GDN q/k 范数约 0.14 时，两者相差 `eps / (2 * sum) ≈ 2.4e-6`
相对——正好是 Qwen3.8 对拍在 `q_conv_predelta-0` 上分叉的位置。

**默认取新公式**（`src/models/qwen35/trunk/util.rs` 的 `l2_norm`）：

- 仓库所有模型的**转换**都 pin 在 `b96806d`；
- `b96806d` 是较新的上游，新公式是上游当前行为，也是模型语义本身
  （HF 参考实现用新公式，旧的 llama.cpp 是近似）；
- `4a2ac0b`（Holo4 合并）曾把公式换成旧的，导致与 `b96806d` 对齐的
  Qwen3.8 / Holo4 / Sage-A1.5 / NeoHorse / MiniCPM-V 35B 全部失去对齐。
- 换回新公式后的复测（2026-11-12）：OvisOCR3 的 `state_predelta-0` 回到
  `1.1e-7`（旧公式 `4.7e-5`）；NeoHorse-1-4B 的 **BF16 档与 llama.cpp 逐位
  一致**，量化档的 GDN checkpoint `8.9e-8`…`5.4e-7`（旧公式 `8.6e-5`）；
  Sage-A1.5（`qwen35moe`）的全量对拍 **1,100 个检查点逐位一致**（最大相对 L2
  与最大绝对误差都是 0）；MiniCPM-V 4.7 35B-A3B（同一 `qwen35moe` 架构）的
  路由与 logits **437 个检查点逐位一致**。

**旧公式保留为开关，默认关闭**：`RMI_QWEN35_GDN_LEGACY_NORM=1`
（`src/models/qwen35/trunk/util.rs` 的 `legacy_gdn_norm`）。它是**诊断工具**，
不是逐模型代码路径：

- 对拍是**排 bug** 的手段，不是逐模型对齐的目标——误差合理就算过，所以默认
  走上游的新公式；
- 要在 CPU 上量一量两个公式差多少时再打开：只换这一处，OvisOCR3 的
  `state_predelta-0` 就从 `1.1e-7` 变成 `4.7e-5`（`q_conv_predelta-0` 从
  `7.8e-8` 变成 `1.18e-5`），是这类公式差最干净的观测点；
- 仓库里已经没有 Oracle 需要它了：OvisOCR3 的运行时 Oracle 也已
  重新 pin 到 `b96806d`，与它的转换 pin 一致，所以默认路径不再带
  `eps / (2 * sum)` 的**公式版本差**。

Vulkan 侧的 `shaders/glsl/qwen35_recurrent_conv.comp` 始终用上游的新公式；
开关只作用于 CPU 路径。

## 未来改动的收口方向

- **新增代码不得再引入 `_ggml` 函数**，除非命中上表四种情况之一。
- **对既有 `_ggml` 函数**，若其存在理由已消失（例如对拍已完成、模型已验证），
  评估把调用点迁回默认入口，让 `_ggml` 路径自然消亡。
  ⚠️ **「存在理由已消失」不是「今天没有调用点」** —— 2026-12-29 那轮量到：
  F16 kernel 的 ggml 分支、`sum_sq_centered_f32_ggml`、
  `gelu_ggml_f16_approx_mul_inplace` **都没有生产调用点**，但它们的**契约都有
  精确数值测试钉住** ⇒ 一律**保留**（一个 pinned oracle 是逐位的模型随时需要它们）。
  **该删的是「既没有调用点、又没有任何测试钉住契约」的那种**（那种才是死代码）。
  ⇒ 删之前先问「它的契约有没有测试」，而不是问「它有没有调用点」。
- **无法迁移的**（例如上游行为确实依赖该结构），在上表补一行「为什么绕不开」，
  避免下一个人重新纠结。
- **新增 `_ggml` 函数时**，同步更新上表 —— 现在这一步**由机器拦**：
  `scripts/ggml_audit.py --check` 会报出「未登记」「表过期」「同名不同义」
  「数字过期」，CI 的 `ggml-audit` 一道门跑它。

## 相关文档

- `.agents/skills/operator-internal-dispatch/SKILL.md` 的「`_ggml` 后缀函数的使用边界」
  —— 实现时的硬约束与检查清单
- `.agents/skills/adapting-new-models/SKILL.md` 第 5 步 —— 适配新模型时不要默认照搬 ggml
- `.agents/skills/reviewing-model-changes/SKILL.md` 的「数值验收标准」—— 审阅时怎么问「为什么绕不开」
- `docs/develop/REFERENCE_IMPLEMENTATIONS.md` —— Oracle 清单与固定版本
