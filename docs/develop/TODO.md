# TODO — RustModelInference Roadmap

This document merges the legacy `docs/TODO.md` (deep-dive format with
TODO-001…TODO-018) and the roadmap-style `docs/develop/TODO.md`
(checklist of upcoming work). The bottom half carries the detailed
investigation notes; the top half carries the at-a-glance priority list.

CPU SIMD capability assumed throughout: see [SIMD extension inventory](#simd-extension-inventory)
at the bottom of this file (AVX2 + FMA + F16C + AVX-VNNI on Intel Core Ultra 5 125H;
NEON on aarch64; dev box 无 AVX-512，但 F32/BF16/F16 的 zmm matmul 已按运行时 gate
接线并在 Xeon Silver 4410Y（Sapphire Rapids）实测——见 TODO-005 2026-11-23 补充).

---

## High Priority

- [ ] **Idol 设备路径的投影 CPU 复核把校验成本全压在 CPU 上** —
      2026-11-27 实测：一步 / 32768 高斯 / seed 42，设备路径比无复核的旧 head
      **慢 47%**（148.8 s → 218.5 s），全部落在 conditioning（73.6 s → 138.4 s）。
      复核的算术量只有设备 matmul 的 **6.44%**，却发起了 **5.10 亿次 `dot_f32`
      调用**（每次投影 17,247 次）—— 开销在调用次数，不在算术。覆盖也是反的：
      **97%** 的投影次数花在 conditioning 的卷积上（`n_out ≤ 64` 时整个卷积在
      设备上算两遍），决定最终高斯的大投影只查 0.03–2%；而复核在 GB10 14 次 +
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
- [ ] **aarch64 的 Q2_K / Q3_K / Q6_K 仍与本机 CPU 内核不逐位一致** —
      2026-12-01 实测：Q2_K 380/512 不同（1 ULP）、Q3_K 400/512（1 ULP）、
      Q6_K 354/512（18 ULP）。Q2_K/Q3_K 的本机 CPU 内核是**标量**版而 GPU
      shader 转录的是 AVX2 结构；Q6_K 的本机 CPU 内核是 **NEON** 版而 GPU 走
      可移植结构。⇒ 「Q4_K/Q5_K 之外的 K-quant 在 GPU 上与 CPU 逐位一致」
      现在**不成立**。
      详见 [TODO-081](#todo-081-aarch64-的-q2_kq3_kq6_k-仍与本机-cpu-内核不逐位一致)。
- [ ] **AVX-VNNI int8 dot 加速**（前提已修正：真正的目标是 **AVX-VNNI-INT8 的
      `_mm256_dpbssd_epi32`**，待做）— 详见 [TODO-AVX-VNNI](#todo-avx-vnni-int8-dot-加速)。
      原条目的两处前提错误已查证并实测（2026-11-21，Meteor Lake dev box）：
      ① `_mm256_dpbssd_epi32` 不是 AVX-VNNI，是 **AVX-VNNI-INT8**（CPUID `avxvnniint8`），
      本机只有 plain AVX-VNNI，按原计划实现直接 SIGILL（gdb 定位到 `vpdpbssd`）；
      ② plain AVX-VNNI 只有 `vpdpbusd`（unsigned×signed），去不掉 sign fixup，实测比
      AVX2 kernel 慢 2.2-2.4× → **`vpdpbusd` 这一层不做**（参考实现保留在
      `src/ops/kernel/q8_0/avxvnni.rs` 作测量记录 + bit-exact 测试基线，dispatch 未接线）。
      **待做**：`avxvnniint8` 路径（`vpdpbssd`，signed×signed 直接点积，去 2 条 sign fixup、
      horizontal add 缩 1 条、无 -128 边角）。目标机型：Arrow Lake / Lunar Lake（消费端、
      无 AVX-512，它是那里唯一可用的单指令 int8 dot）、Granite Rapids / Zen 5（那里更优的
      是 zmm 版 `_mm512_dpbssd_epi32`）。前置：需要一台 `avxvnniint8` 机器实跑 parity
      测试（复用 `avxvnni.rs` 的 3 测试模板），本机无法验证，不能盲接 dispatch。
- [x] **IQ2/IQ3/IQ1 × Q8_K 的 NEON kernel（aarch64）** — 2026-12-03 完成。
      七个类型（iq2_xxs / iq2_xs / iq2_s / iq3_xxs / iq3_s / iq1_s / iq1_m）全部按
      pinned llama.cpp `b96806d9` 的 `ggml-cpu/arch/arm/quants.c` 的 **ARM** 版结构移植到
      `src/ops/quant/neon_k.rs`，并接入 dispatch（`#[cfg(target_arch = "aarch64")]` +
      `has_neon()` + `is_aarch64_feature_detected!("dotprod")`）。
      **对齐目标是 llama.cpp 的 ARM kernel，不是 x86 AVX2 版**——两者浮点归约顺序本就不同，
      各架构只与同架构的 llama.cpp kernel 逐位一致。
      逐位对拍：新测试 `iq_neon_matches_llama_cpp_oracle_bitwise` 用 ARM 版 oracle harness
      （`tools/oracle/iq_types/`，`RMI_LLAMA_ORACLE`）跑随机 super-block，七个类型全部
      bit-exact；另有 `iq_*_neon_matches_scalar_random_superblocks`（无需外部依赖）与
      `iq_dispatch_reaches_the_neon_kernels`（确认 dispatch 真的走到 NEON 而不是落到标量）。
      **踩到的坑**（都写进了 kernel 的注释）：① C 编译器默认把 `a += b*c` 收缩成 FMA，
      Rust 不会——必须用 `mul_add`，否则差一个舍入、逐位对不上；② llama.cpp 的 sign 表是
      「每条 8 字节 ±1」，仓库原表是「每条 1 字节 bitmask」，二者是 LSB-first 等价，新增
      `KEVEN_SIGNS_Q2XS` 并用 `the_expanded_sign_table_matches_the_bitmask` 锁住关系。
      **CI 门禁**（前置项，已补）：新增 `aarch64` 作业——交叉编译
      `cargo check --target aarch64-unknown-linux-gnu`，再用 qemu-user 跑
      `ops::quant::neon_parity`。`-C target-feature=-dotprod` 让 dotprod 保持运行时探测，
      `RMI_REQUIRE_DOTPROD=1` 让「模拟器跑不了这些 kernel」变成作业失败而不是静默跳过。
      **实测**（kernel 级，`examples/bench_kquant_dot`，本机 aarch64）：scalar → NEON
      3.9×–6.1×（iq2_xxs 6.1× / iq2_xs 5.4× / iq2_s 5.4× / iq3_xxs 5.3× / iq3_s 3.9× /
      iq1_s 4.0× / iq1_m 4.4×）。
      **更正本条目原话**：「本机是 x86」已过时——开发机现在是 aarch64（20 核，gcc 13.3，
      `asimddp` 可用），七个 kernel 都在真机上跑过并与 llama.cpp 逐位对齐；「仓库当前无
      aarch64 CI 作业」也已过时，本次新增了 `aarch64` 作业（qemu 跑测试，不是原生 runner）。
      **未覆盖**：端到端真实权重（`models/Qwen3-0.6B-GGUF/*.gguf`）的 aarch64 吞吐没测——
      本机没有这些 IQ 权重；x86 的 AVX2 kernel 未动（仍与 llama.cpp 的 x86 kernel 对齐）。
- [x] **BF16 / F32 的 NEON token-tiled batched（TODO-019 的 aarch64 侧）** —
      BF16 的 aarch64 NEON tiled 路径已接入并完成逐位回归；F32 的 NEON tiled
      kernel 已补齐（2026-12-03）。token 分块的 x86 AVX2 版已落地（见
      TODO-019），aarch64 的 BF16 / F32 现已复用同一
      `supports_token_tiled_batching` / `forward_batched_rows` 入口。F16 不缺：其
      tiled 实现是可移植的标量嵌套循环（`dot_f16_f16_bytes` 自带 NEON dispatch），
      在 aarch64 上已生效。
      F32 的实现（`src/ops/kernel/f32/neon.rs::matmul_f32_vs_f32_neon_tiled`）：
      2D blocking（row tile × token tile，各 32），token tile 内每 4 个 token
      复用一次权重向量（`vld1q_f32`），逐行的算术与逐 token kernel 完全一致
      （4 路的乘积按 lane 顺序加进**标量**累加器）——F32 的 NEON 路径必须保持
      标量左到右累加契约（向量累加器会改变求和次序、越过自回归深度解码器的
      BF16 边界），所以 tiled 版也只能逐块重排加载、不重排加法。
      **位级回归**：`tiled_batched_matches_per_token_loop_bits` 的 F32 分支在
      aarch64 上真的走到了新 kernel（把 kernel 的输出加 `1e-7` 就会让该测试
      失败），逐位一致；另有
      `ops::kernel::f32::neon::tests::neon_tiled_matches_per_token_loop_bits`
      （跨 32-row / 32-token / 4-token 分组边界与 4 路尾巴）与
      `neon_tiled_writes_only_its_row_range`（行分区契约）。CI 的 aarch64
      作业（QEMU）也加上了 `ops::kernel::f32::neon` 这一组测试。
      **吞吐**：本机（20 核 aarch64，release-fast）kernel microbenchmark
      （32 token × 2048 × 2048，10 次中位数）：逐 token 0.0660 s、tiled
      0.0179 s，**3.69×**（BF16 NEON 在 M3 Max 上是 3.48×）。
      复现：`cargo test --lib ops::kernel::f32::neon::microbench -- --ignored
      --nocapture`。
      **注意**：带 `vulkan` feature 构建时，`Weight::from_quantized` 会把
      F32/BF16/F16 的 kernel 包进 `VulkanKernel`，而该包装**没有转发**
      `supports_token_tiled_batching` / `forward_batched_rows`（走 trait 默认的
      `false`），所以 token-tiled 路径在 vulkan 构建里是**关闭**的——上面的
      回归与吞吐数字都来自默认（无 vulkan）构建。这条包装要不要转发，等
      GPU 与 CPU 路径的取舍定下来再改。
      **仍待做**：评估 Q4_0 NEON kernel（`q4_0/neon.rs`，逐 block 标量点积 +
      逐行累加、无行分块）是否按 TODO-001 的 x86 重写思路同步改造。
- [x] **AVX2 的 `exp_approx` clamp 与 shader 的 ±80、与上游的无 clamp 结构三者不一致** —
      2026-12-05 在 x86 上实测定案：**选项 ③，不改内核**。
      三方原本就是三种结构：x86 CPU 路径用 clamp（`src/ops/math/exp.rs` 的 `FAST_EXP_CLAMP`，
      现为 ±88.0），ARM NEON 路径用的是上游 llama.cpp 的结构（`|n| > 126` 走慢路径，
      **没有 clamp**），Vulkan shader 的 SiLU 路径 mode 0 用 ±80（补偿算法需要 `1/den` 保持
      正规数，见 [TODO-020](#todo-020-vulkan-silu-的-f32-次正规数缺陷---已修复但饱和边界不可回退)；
      该路径的 mode 1 就是上面的 NEON 结构、mode 2 是精确 `exp`，不足一个整向量的 lane 一律走
      mode 2。shader 侧另一个函数 `exp_accurate` 是 softmax / attention 路径用的高精度 exp，
      不在这套比较里）。
      实测的饱和边界（x86 与核显两列是本机 AVX2 / Intel iGPU 实测；NEON 一列是 aarch64 上的
      既有记录，本次没有重测）：

      | | x86 `exp_approx_avx2` | ARM NEON | Vulkan shader |
      |---|---|---|---|
      | 入参 | clamp ±88 | 不 clamp | clamp ±80 |
      | 88.0 及以上的任何入参 | 一律 `1.6516363e38` | 跟随 `exp` 到最后一个有限 f32 | `5.5406225e34`（80.0 起） |
      | `exp(88.2)`，真值 2.017e38 | `1.6516363e38` | 接近真值 | `5.5406225e34` |
      | −87.68312 及以下 | 一律 `0` | 跟随 `exp` 到 −103.97 | `1.8048513e-35`（−80.0 起） |

      **为什么 clamp 可以不动**：`exp_approx_avx2` 只有四个调用点、三个函数。
      `softmax` 先减行最大值，入参恒 ≤ 0；`tanh` 先 clamp 到 ±10 再乘 2，入参恒在 ±20 内；
      `silu` / `silu_mul` 的入参是 `−x`，无界，但只在 `x < −88` 处碰到 clamp，结果从 `-0`
      （或离 `-0` 不超过 3.3e-37 的值）变成 `x · 6.0546e-39`（`x = −100` 时 6.05e-37，
      `x = −1e30` 时 6.05e-9），即门控值自身的 2^-127——这是 x86 clamp 全部的可见代价。
      另：x86 的下限 −88 实际碰不到，内核在
      −87.68312 就把 scale flush 成 0 了；NaN 入参在 x86 上会被 clamp 成 `exp(88)`；
      不足 8 个的尾部 lane 走精确 `exp`，所以同一次调用里 `exp(89)` 在向量 lane 是 `1.65e38`、
      在尾部 lane 是 `inf`。
      原条目说的「x = 88.2 时 31% 偏差」对应的是最后一个可表示点 88.376（真值 2.406e38）；
      88.2 处的真值是 2.017e38，偏差 18%。
      **不选 ①② 的理由**：② 把 x86 也收到 ±80，大概率能让 x86 在 `gate < −80` 也与 shader
      逐位一致（`|gate| < 80` 时本来就一致：核显与 Lavapipe 上各 32 个 lane 与 x86 内核逐位
      相同），但代价是 (−88, −80) 里 x86 SiLU lane 的相对误差从 −81 处的约 2 倍涨到 −88 处的
      约 3000 倍；而它换来的「一致」只发生在双方结果都不超过 `|x| · 1.8e-35` 的区间。
      ① 镜像 NEON 慢路径，只是把那些 `x · 6e-39` 的 lane 变成标量尾部 lane 已经给出的 `-0`。
      两种差异在模型里都看不见，所以内核不动。
      **顺带查出、已修的两件事**：
      ① 原守卫 `avx2_exp_stays_finite_above_the_clamp` 在 x86 上是红的（本次在未改动的代码上
      观察到）：它的 12 个参数里后 4 个落在标量尾部、走精确 `exp`，`exp(100) = inf` 触发
      它自己的断言。这个模块只在 x86_64 编译，CI 的过滤串又没跑到它（下一条），所以一直
      没被发现。列表补到 16 个后转绿。
      ② CI 在 x86 上只跑 `ops::math::exp::tests::`，匹配不到 `avx2_tests` 和 `clamp_tests`，
      所以原条目里「`FAST_EXP_CLAMP * log2(e) <= 127` 这个不变式由
      `fast_exp_clamp_keeps_the_exponent_inside_the_f32_exponent_field` 守住」这句，在 CI 里
      原本是空的。过滤串已放宽到 `ops::math::exp::`。
      **新增的守卫**（都在 `src/ops/math/exp.rs`，除非另注）：
      `the_fast_exp_has_no_caller_beyond_the_audited_ones` 扫源码树，出现第五个调用点、
      或有人在模块外调用 `exp_approx_inplace` 就失败；
      `softmax_never_hands_the_fast_exp_a_positive_argument`、
      `tanh_stays_exact_at_inputs_far_past_the_clamp`、
      `silu_reaches_the_clamp_only_where_the_result_is_negligible` 钉住三个调用点的入参范围；
      `avx2_exp_saturates_at_the_clamp_for_everything_above_it`、
      `avx2_exp_flushes_to_zero_before_the_lower_clamp_is_reached`、
      `avx2_tail_lanes_take_the_exact_exponential` 钉住 x86 一列的数值；
      `vulkan::ops::tests::silu_approximate_saturates_at_exp_of_80_on_the_device`（需设备，
      CI 在 Lavapipe 上跑）钉住 shader 一列。
      三方边界的表以 `src/ops/math/exp.rs` 的模块文档为准；`silu_exp.glsl` 里
      「CPU SiLU 不 clamp」的 PARITY NOTE 已更正为 x86 / aarch64 两条路径。
      **没有验证的**：NEON 一列没有重测，新增的三个调用点范围测试在 aarch64 上也没有跑过
      （本机是 x86，没有模拟器）——它们只调用公开算子，按代码推断在 NEON 上同样成立。
      在 aarch64 机器上跑 `cargo test --lib ops::math::exp::` 即可补上。
- [x] **两份 F16 shader 改动缺 aarch64 / 真实权重验证（Timestral F16 路径 + NEON 回退）** —
      合并 `e0d01a7` 的解算对 `shaders/glsl/f16_matmul_tiled.comp` 加了
      `transposed = (group_count != CONV_GROUP) && (q8_stride == 2)` 分派（同时保住
      Timestral 的转置权重与 Z-Image conv / 行主序 F16 的行主序权重），并把
      `f16_matmul.comp` 的 NEON「连续 64 元素块」加载**回退**成 stride-16。
      两条路径都已实测（2026-12-03，aarch64 主机 + NVIDIA GB10，驱动 580.173.02）：
      - **Timestral F16（真权重 + 官方 oracle）**：`models/Timestral-209M-f16.gguf`
        走 `--compute vulkan`，`src/vulkan/timestral.rs:226` 的
        `record_transposed_float_matmul_rows`（F16 置 `q8_stride=2`）确实命中转置分支。
        `tools/oracle/timestral/parity.py`（oracle = 上游 `a534bdbd`，PyTorch 2.15）
        10 个用例 × Vulkan/SIMD，两个后端各 **3,394 个检查点**全部通过 F16 容差带
        （atol `4e-2` / rtol `1e-1` / rms_rtol `6e-2`），每个 Transformer 块实际记录
        **252 个投影/Timestral dispatch**（CPU 回退不算通过）。最差最终 NRMSE
        `7.04e-3`（多变量用例），同一用例 CPU（SIMD）`4.80e-3`——同量级，差异来自
        F16 权重本身而非 GPU/CPU 分歧。证据：[gpu_f16_verification.json](../../tools/oracle/timestral/gpu_f16_verification.json)。
        **附带结论**：此前"F16 没有设备 kernel"的说法不成立——F16 权重以半精度转置
        上传、`f16_matmul_tiled.comp` 的转置分支读它，仓库里 `gpu_supports()` 对 F16
        的拒绝与 harness 的 `NO_DEVICE_KERNEL` 一并改掉。
      - **`f16_matmul.comp` 的 NEON 回退（模式 2）**：仓库里已有逐位对拍的设备测试
        `vulkan::ops::tests::vulkan_f16_neon_prepared_matches_cpu_bits`（aarch64 专用、
        `#[ignore]` 需要设备），它把 GPU 的 F16 prepared matmul 与 CPU 的
        `dot_f16_f16_bytes` 逐位比对；本机（aarch64 + fhm，`attention_dot_mode()`
        选模式 2）**逐位通过**（`max_abs=0.000e0 max_rel=0.000e0`），即 stride-16
        加载回退后的行为与 CPU 的 NEON 累加顺序一致。复现：
        `cargo test --features vulkan --lib vulkan_f16_neon_prepared_matches_cpu_bits -- --ignored --nocapture`。
      - **CI（选项①）**：aarch64 作业新增 `cargo check --features vulkan --target
        aarch64-unknown-linux-gnu --lib`——设备路径的 aarch64 分支（`attention_dot_mode()`
        的模式 2/4 选择）此前从未在 CI 编译过。顺带修好该作业的第一步：交叉工具链原本
        装在**下一步**，而 `reqwest -> rustls -> ring` 的 build script 要为目标编译
        C/汇编 → `cargo check --target` 以 101 退出 → QEMU 那步从来没跑过，aarch64
        kernel 在 CI 上零覆盖。
      - **选项③已过期**：转置分派来自 #189、conv 修复来自 #198，两者都已在 main；
        缺的只是验证，本次补齐。
      已实证的部分保持不变：conv 侧 main 偏差 **9.01** → 本分支 **~1e-6**
      （`RUST_GPU_MIN_OUTPUTS=0` 下 `vulkan_vae_convolution_matches_cpu_across_tiles` 通过）；
      行主序 F16 tiled 由 `batched_linear_device_f16_tiled_preserves_storage_layouts` 覆盖。
      **未覆盖**：CI 的 QEMU 步骤至今没有真正执行过（本次修好顺序后它才第一次会跑），
      IQ NEON 的两个 QEMU 过滤器与新增的 F32 NEON 过滤器是否在模拟器下通过仍待观察；
      QEMU 下没有 Vulkan 设备，模式 2 的逐位测试无法进 CI。
- [x] **parity-trace 路径在 GPU 上自死锁（`RMI_PARITY_TRACE` 一开就永久挂起）** —
      2026-12-05 结案：**按推荐项 ② 改了结构，并把挂起变成明确报错**。
      **先更正前提**：这条写于 2026-11-09、复核于 11-21，而 11-28 的 `cc484bad`
      （SenseNova Loop 9B 那次）已经给每个 trace 点加了「先 `submit_and_wait()` 释放
      guard」的绕行，所以**症状当时已经不复现**——现在挂不起来靠的是逐点约定，不是
      结构。约定就是脆弱：新增 trace 点忘了释放就死锁，而且每个 trace 点强制一次
      submit+fence，把 chunk 边界打断。
      **根因（复核无误）**：`TokenCommands` 持有 `context.mutex` 的 guard；`flush()` 保留
      guard，而 `Qwen3Ops::read_f32_into()` 在有 staging buffer 时会
      `TokenCommands::begin()` 再抢同一把 **`std::sync::Mutex`（不可重入）** → 同线程
      自死锁。**只在独显上触发**：staging buffer 只在 `is_discrete()` 时存在
      （`allocate_operator_arena`），统一内存的核显走映射内存的旁路，不碰这把锁。
      这解释了为什么证据都在 L20 上。
      **改法**（即原条目的推荐项 ②，形态照办）：读回做成 `TokenCommands` 自身的方法
      `read_f32_region` / `read_f32_region_staged`——把 `record_buffer_copy` 记进**当前**
      命令缓冲，复用 `flush()` 的 submit+wait+重开语义，guard 全程持有，读回只是多一个
      chunk 边界。`qwen35.rs` / `timestral.rs` / `dory.rs` 三处 trace 路径都改成走它，
      「释放 → 读 → 重拿」那套绕行删掉。**不是**平行的自由函数：只有一份实现，
      差别只在于谁持有 guard。
      **顺带加了安全网**：`TokenCommands::begin` 现在数本线程持有的 guard，同线程再开
      一个命令缓冲**直接报错**（「would wait on the submission lock that thread already
      holds」）而不是等下去——这把「静默挂起」变成可诊断的失败，也让将来误用不会挂死
      CI。
      **守卫**（设备测试，CI 在 Lavapipe 上跑）：
      `a_host_read_works_while_the_submission_guard_is_held`（自己造 staging buffer，
      所以映射内存的设备也走 staged 那条路径——原来会死锁的就是它）；
      `a_second_command_buffer_on_one_thread_is_refused`（安全网本身）。
      **变异验证**：把 staged 读回改回「自己开命令缓冲」，测试立刻失败并给出上面那句
      错误，而不是挂起。
      **③ 顺手一行也做了**：`parity_trace` 的 `var_os().is_some()` 改成 `var()` + 非空
      判断（空字符串过去也算启用，trace 文件名由这个路径拼出来）。
      **仍然没做**：端到端的 sensenova Loop 9B parity 对拍需要那套权重，本机没有；
      下一条（GPU 与 CPU 的 greedy 输出不一致）依旧等权重。
      **影响面**：所有 `qwen35` / sensenova GPU 会话的 parity 比对——工具本身现在可用。
- [ ] **sensenova GPU 与 CPU 的 greedy 输出不一致** — 2026-11-09，SenseNova Loop 9B Q4_0
      （同一批 oracle fixture）：case0 GPU `[9419,0,2500,628,353,1438,488,3242]` vs CPU
      `[9419,0,2500,513,488,3604,3242,30]`；case1 一致 `[109430]`；case2 GPU `40` vs CPU `34`。
      GPU 侧激活走 Q8_0 int8，误差经 mHC 路由放大后 argmax 翻转。**需要 parity trace 逐层
      定位，但当前被上一条死锁阻塞**；先修死锁，再复跑逐层比对。
- [ ] **F32 权重的字节序防线要从运行时 cfg 变成编译期分支** — `src/ops/kernel/f32/mod.rs` 的
      `from_le_bytes` 用 `cfg!(target_endian = "little")` 决定是否把 GGUF 字节重解释成 `&[f32]`；
      而 `bytemuck::try_cast_slice` **只校验长度和对齐、不看字节序**，所以那个 `cfg!` 是**唯一**的
      字节序防线 —— 被重构误删后，BE 平台会**静默**产出字节序颠倒的浮点数（不崩溃、只是数值全错，
      且只有 BE 机器能暴露）。建议拆成 `#[cfg(target_endian = "little")]`（借用）与
      `#[cfg(target_endian = "big")]`（恒拷贝）两份实现，让守卫无法被误删。
      顺带：目前对齐失败是**静默**落回 `Cow::Owned`（整份 F32 权重进 RAM）。GGUF 规范
      `general.alignment` 默认 32、我们的写器也保证了，但第三方 GGUF 不保证 → 建议加载期校验张量
      偏移的 4 字节对齐，不满足就报错（至少告警一次），别偷偷吃掉 35 GB。
      **数值一致性现状已 OK**：BE 走 owned 时用 `f32::from_le_bytes`，与 LE 位级相同；
      `borrowed_f32_preserves_owned_kernel_bits_without_copying` 已断言 borrowed 与 owned 的输出
      逐位相同，且已覆盖未对齐回退分支。
- [ ] **F32 内核改成"永远借字节"，与 F16/BF16 同构，删掉 `Cow`** — `F32Kernel<'a>` 是全仓唯一
      带 `Cow` 的权重类型（`Cow<'a, [f32]>`，因为要同时支持"借 GGUF 字节"和"拥有拷贝"），而
      `F16Weight<'a>`/`BF16Weight<'a>`/`F16Kernel<'a>`/`BF16Kernel<'a>` 全都是 `weight: &'a [u8]`
      —— **永远只借**。目标：改成 `pub struct F32Kernel<'a> { pub weight: &'a [u8] }`，转换挪进
      kernel（LE 用 unaligned load reinterpret，AVX2/NEON 原生支持 → 对齐约束一并消失；
      BE 上 byteswap）。
      收益：① **内存画像跨平台完全一致**（永远零拷贝，35 GB 级 F32 权重不再有平台差异）；
      ② `Weight`/`QuantizedTensor` 抽象下 F32 与其它格式同构；③ 没有平台分支泄漏到调用方；
      ④ `Cow` 可整个删掉。代价：AVX2/NEON 的 F32 matmul 签名要从 `&[f32]` 改成 `&[u8]`
      （`avx2_q8::matmul_f32_vs_q8_avx2` 等），BE 热循环多一次 byteswap（BE 平台罕见）。
      **建议先做上一条作为止血，B 单独成 PR**（要动 SIMD kernel 签名，值得独立评审）。
      另注：main 目前**还没有** `Weight::from_f32_bytes`（F32 仍是 `QuantizedTensor::F32 { data:
      Vec<f32> }` 的整份拷贝语义），35 GB 级 F32 模型在 main 上会 OOM → 建议把这条零拷贝线
      （无论最终是 `Cow` 版还是 bytes-only 版）单独拆一个 PR 回 main。
      另注：**跨平台一致性 ≠ 跨架构一致性** —— AVX2 / NEON / scalar 的浮点累加顺序差异是另一个
      话题（见上面「两份 F16 shader 改动缺 aarch64 验证」那条）。
- [ ] **`_ggml` 后缀函数的收口** — 仓库原则是「实现并采用 `dot_f32` 这样的函数，
      尽量不采用 `dot_f32_ggml` 这样的函数，仅当无法绕开时才使用」（浮点加法不满足
      结合律，ggml 的累加结构既不是精度最优也不是速度最优）。当前仓库里已有一批
      `_ggml` 函数，是历次对拍留下的，需要逐条评估能否迁回默认入口。
      **注意**：`q5_0::neon` / `q5_1::neon` 的 NEON kernel **不是**对齐副本，而是
      这两个格式在 aarch64 上的唯一生产实现（被重写成 ggml 结构），所以其他模型也在用；
      收口前必须确认其他模型的既有 oracle 是否仍成立。
      清单、存在理由与收口方向见
      [GGML_PARITY_BOUNDARY.md](GGML_PARITY_BOUNDARY.md)。
- [ ] **复核 10 个同类 oracle 脚本的既有「逐位对齐」结论是否真的跑在标量路径上** —
      `GGML_NATIVE=OFF` 只去掉 `-march=native`，**不改 ggml 自身的默认值**：该 pin 下
      `GGML_CPU_ALL_VARIANTS` 仍为 ON（为每个 kernel 额外编译一份 AVX2 / AVX512 / FMA
      副本并运行时分发），`GGML_AVX2` / `GGML_FMA` / `GGML_F16C` 也仍为 ON —— 得到的
      是一个「看起来能跑」的 SIMD oracle：同一 commit、同一模型、同一 prompt 下 99.3%
      的 checkpoint 逐位不同，token 级结论存活，近平局处翻转。共享脚本
      `tools/oracle/shared/build_llama_oracle.sh` 已补齐全部 ISA 开关并实测定量（见
      [REFERENCE_IMPLEMENTATIONS.md](REFERENCE_IMPLEMENTATIONS.md) 的「本地 checkout
      约定」），但同类脚本仍有 10 个只带 `GGML_NATIVE=OFF`：`mellum` / `qwen35` /
      `qwen_drive` / `gemma4`（两个）/ `ernie_image` / `nanbeige` / `longcat` /
      `jina_bert_v2` / `qwen_image_2_1`。部分结论在 ARM 上取得（CMAKE_C_FLAGS 已带
      `-U__ARM_NEON`，x86 的陷阱不适用），其余应逐个 arch 确认其结论是否依赖浮点位级
      一致性，再决定是否重建 oracle。`tests/inference_parity.rs` 的两个 `#[ignore]`
      位比较测试（`q4_0` / `q4_k_m` `…_matches_pinned_scalar_oracle_bit_for_bit`）若用
      补开关之前构建的 `RMI_LLAMA_ORACLE` 二进制，需重跑。
- [ ] **Q8_K 激活量化器：两份实现要收敛成一份** — `quantize_row_q8_k_scalar_into`（标量）与
      `quantize_row_q8_k_ggml_into`（ggml 的带符号契约，ERNIE 在用）是同一契约的两份实现；
      契约差异已修（2026-10-15，守卫
      `ops::quant::q8k_padding_tests::scalar_quantizer_matches_the_signed_ggml_contract`），
      但两份实现仍会漂移。**待办**：让 `quantize_row_q8_k_into` 的标量分支直接走 ggml 版本，
      删掉重复代码；否则下次改动仍可能只改一处。
- [ ] **其余 MoE trunk 的权重归一化累加精度待查** — 归一化用的 sum 必须像 `ggml_sum_rows`
      一样在 **f64** 中累加然后转 f32 再做 f32 除法；f32 累加会让专家权重差 2 ULP，
      在近平局处直接换专家。`src/models/lfm2moe/trunk/forward.rs` 已修（2026-10-15）；
      **待查** `mellum`、`qwen3vlmoe` 等其它 MoE trunk 是否也用 f32 累加。

- [ ] **AVX2 kernel 与 ggml 参考实现不逐位一致（已定位到入口，未定位到具体 kernel）** —
      测量：15 个稠密 LFM2 GGUF，Rust 不设 `RMI_SCALAR`（走 AVX2）vs 标量 oracle，**12/15 greedy 一致**；
      `RMI_SCALAR=1` 下是 **15/15**。失配三个的 top-2 间距为 **6.6e-3 ~ 9.6e-3 相对**（比 f32 epsilon 高三四个量级），
      属真实算术差异而非近平局；其中 `LFM2.5-2.6B-Q4_K_M` **第 0 个生成 token 就分歧**。
      **入口已确认**：逐层 trace 显示 `LFM2.5-2.6B-Q4_K_M` step 0 下，`RMI_SCALAR=1` 时
      **396 个 checkpoint 全部零失配**，AVX2 时第一个失配就是 `conv_in_proj`（layer 0，Q4_K × Q8_K 矩阵乘，
      max|delta| 2.5e-07），之后沿层级放大。`attn_norm` 仍然匹配，说明 RMS norm 未受影响。
      **性质**：2.5e-07 是求和顺序不同的 ULP 级差异，不是算法不同。
      **注意**：仓库自带的 `ops::quant::avx2_parity` 单元测试（q4k/q6k AVX2 vs scalar）**全部通过**，
      但那些只用合成的小 block，覆盖不了真实多行 / 真实权重的累加顺序。
      **未办**：尚未定位到具体 kernel。下一步是用真实 GGUF 权重构一个
      针对 `conv_in_proj` 矩阵乘的 scalar/AVX2 对照测试（而不是合成 block），该测试应能直接拍住求和顺序。
      **机制已看懂，但未定位到具体 kernel**：`vec_dot_q4k_q8k_avx2` 每个 block 用
      `_mm256_fmadd_ps(vd, sumi, acc)` 累加（**FMA，单次舍入**），最后走 `hsum_ps` 树形归约；
      标量路径是逐 block `sumf += d * sumi`（**两次舍入**）。两者算的是同一个和，
      但添加顺序不同 —— 与 2.5e-07 的偏差尺度一致。
      **这是性能与精度的取舍，不是 bug**：`LFM2.5-2.6B-Q4_K_M` 同一 prompt 下
      AVX2 输出 `"2"`（25.1 t/s）、scalar 输出 `"2."`（2.0 t/s）——两者都合理，
      但**AVX2 快 12.5 倍**。要让 AVX2 与标量 oracle 逐位一致，就要拉掉 FMA 和树形归约，
      代价是吞吐掉一个数量级。**不建议改**；应该把「逐位对齐」明确限定在
      `RMI_SCALAR=1`，并在文档里写清“默认 AVX2 路径不在逐位契约内”。
      **影响范围**：当前所有逐位结论都只在标量下成立。真实用户在有 AVX2 的机器上跑的是
      这条路径，**与 oracle 存在 ULP 级差异**，并会在近平局处翻转为 token 级分歧。

### JEV 决策评分 follow-ups

`--jev` 已在 `src/app/jev/single.rs::run_jev_decision` 中按 `general.architecture`
自动路由到 10 个 per-arch scorer（Qwen3 / Qwen3.5 / Llama 家族 / Gemma4 /
LFM2 / LFM2.5 / Spark / Nemotron-H / Hunyuan / LFM2-MoE），每个 scorer 实现
`JevScorer` trait。Grouped 模式（MultiSelect + BlockChoice）在
`src/app/jev/grouped.rs::run_jev_grouped_decision` 通过 `JevGroupedScorer` trait。
通用协议与 per-arch chat template 见 [`docs/usage/qwen3.md` §10](../usage/qwen3.md) 与
[`docs/usage/jev.md`](../usage/jev.md) §14（源码索引）+ §15（trait 重构）。

- [ ] **JEV Multi-question KV 共享** — 当前多 question 模式（`--jev-question × N`）
      每个 question 都会新建 session 重新 prefill 一遍 context + question 文本，
      耗时 N × prefill_time。KV 共享方案：让 session 支持 `reset_kv(seq_len)`
      把 KV cache 截到 context 之后的长度，对每个 question 只 prefill
      `{"question": ..., "candidates": ...}` 部分复用同一份 context KV。
      预期 N 个 question 总耗时从 `N × t` 降到 `t + (N-1) × t'`，其中 `t'`
      是 question-only 部分。
      适用 trunk：qwen3 / qwen35 / gemma4 / spark（有 Session API）；
      llama / lfm2 / lfm25 / nemotron_h / hunyuan 需要先把 monolith
      拆出 session API。
- [ ] **JEV Shared prefix batching** — 多个 `--jev-question` 不仅共享 prefix，
      还可以把 K 个不同 question 的最后 token batch 成一次前向（拼接
      成 `[prefix; q1_suffix; q2_suffix; ...; qK_suffix]`，attention 阶段
      mask 让 K 个问题互不干扰）。当 K 个 question 文本相似度高时（典型
      客服路由、FAQ 分类场景），可以把 prefill 提速近 K×。
      需要先解决：不同 question 的 last-token 位置索引；padding 到统一
      长度；attention mask 的构造。当前架构（每 question 一个独立 session）
      完全不支持此模式，需要结构化改造。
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
- [ ] **JEV Cardinality 扩展（26 → 255）** — 当前 label 固定 A-Z（最多 26 候选）。
      TypeSafe Jev 官方支持最高 255 cardinality。扩展路径：
      1. 候选 ≤ 26 时继续用 A-Z label（现有逻辑不变）
      2. 候选 > 26 时自动切换到数字 label（1, 2, 3, ...），验证每个数字 token
         在 tokenizer 中是单 token（0-9 在所有 BPE tokenizer 中都是单 token；
         10-99 大部分也是；100-255 需要逐个验证）
      3. 更高基数时参考 TypeSafe 的 2-stage 方案：先 score 所有候选（并行），
         再 top-K choose（第二次 forward pass）
      注意：当前 `verify_label_tokens_single` 只校验 A-Z；扩展后需要校验
      实际使用的 label set（数字或字母）。
- [ ] **35B 视觉塔未与 oracle 做数值对照** — 1B 的 `pos_embed` 逐位比过，35B 完全没有。
      projector 代码零改动（两个尺寸共用同一 `minicpmv4_7` 实现，仅 `projection_dim`
      1024 → 2048），但 2048 维输出、`attn_post_norm` 全层 checkpoint 都没验证过。
- [ ] **`qwen35moe` 的 Vulkan 整模数值验收未完成** — 共享路径已接入 GPU expert 投影与
      host 路由/归约。Holo4 在 M3 Max / RADV NAVI31 的 MoE 分层和 batch/reset 检查通过，
      整模 logits 的 0.02 CPU/GPU 门槛仍失败；此 MiniCPM 权重尚未验证 GPU。
      见 [Holo4 验证](../../tools/oracle/holo4/README.md)。
- [ ] **decode 每个投影一次 pool dispatch，784 次里 26 次的开销大于活** — Mellum 12B Q8_0
      在 aarch64 上 44 ms/token 里约 21 ms（48%）是 dispatch 固定开销（每次 ~26 µs：唤醒 7 个
      worker + 同步 + 尾部效应），而每个投影每 worker 的活只有 12–98 µs。线程曲线印证：
      1→8 线程只有 3.17× 加速，16/20 线程直接倒退。把一层里能并行的投影合并进一次
      dispatch（每层 4 次而不是 28 次）→ 44 → 26.5 ms/token（1.66×）。不需要新的 pool
      原语，现有 `compute` 就够（closure 里顺序做多个投影，各自按 `ith/nth` 切分）。
      风险是位序和 DRAM 局部性；收益的绝对值与机器无关，相对值随 CPU 带宽上升。
      详见 [TODO-052](#todo-052-decode-每个投影一次-pool-dispatch784-次里-26-次的开销大于活)。
- [~] **Nemotron-3-Nano 30B-A3B（`nemotron_h_moe`）已可用，剩按类型家族抽样复验** —
      B1–B7 全部完成：Q5_1 dequant kernel、arch/config、MoE 层、共享专家、oracle 对拍
      （全 52 层 × 6 步逐位一致，最终 logits 逐位一致，greedy 输出一致）、CLI / HTTP /
      JEV 三个入口（2026-11-09）与 Vulkan 设备路径（2026-11-10，52 层全部在设备上；
      Q8_0 档设备实测逐位，2026-11-11）。契约从 GGUF 头部读出（不必下完 24 GB），详见
      [TODO-053](#todo-053-nemotron-3-nano-30b-a3bnemotron_h_moe-已支持剩按类型家族抽样复验)
      与 [NEMOTRON3_NANO_30B_MOE.md](NEMOTRON3_NANO_30B_MOE.md)。
      剩余（低优先）：按类型家族抽样 3 档真实权重复验（`Q6_K` / `Q4_0` / `IQ4_XS`）；
      10 个 i-quant / Q2_K / Q3_K 档没有设备 kernel，设备 session 建不起来。
- [ ] **Dory 的默认提示在 CLI / HTTP / 模型自带模板之间三分** —
      CLI 15 token（无 think 标记）、HTTP 19 token（空 think 块）、模型自带模板 22 token
      （多一个空 system 轮），三者贪心输出不同，CLI↔HTTP 分叉且 `cli_http_agreement`
      未覆盖 dory。
      另外 `--compute vulkan --jev` 明明整条前向都在设备上（4.2× 于 CPU、概率一致）却打出
      「no complete device path for this mode」。详见
      [TODO-054](#todo-054-dory-的默认提示在-cli--http--模型自带模板之间三分jev-的backendpartial提示对-dory-是假的)。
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

- [ ] **复用 Unlimited-SVG 服务的视觉位置表** — 启动时的 `Model::load` 会完整校验
      `Vision` 和 `Decoder`，请求处理时会重新构建两者。2048px 路径每次重新插值 SAM 和
      CLIP 的绝对位置表，原始 SAM F32 表和两张放大表合计约 64 MiB 的分配，另有插值临时缓冲。
      让模型持有已计算的位置表并保留启动校验。用连续请求分别测位置表构建和 Vulkan 权重上传。
- [ ] **PhysBrain 文本 logits oracle 的界限不可跨主机迁移** — `tools/oracle/physbrain` 的
      文本对照用固定提示 `What is 2+2?`、8 步 greedy、relative L2 ≤ 0.05 的界限。
      step 0 是**近似平局**（token 17 与 785 相差 0.075 logits），而记录的 0.0488
      已经是界限的 97.7%，所以换一台主机或换一个参考构建就会翻转：实测
      aarch64 + scalar llama.cpp 参考得到 relative L2 0.0677、首个 greedy token 就不同。
      llama.cpp 侧能**精确复现**记录的 ids（`[17,488,220,17,284,220,19,271]`），
      所以参考实现没有问题，是 fixture 的包络太紧。
      现状：main 与本分支**同样不过**，属预存问题，不是回归。
      选项：① 换一个 top-1 差距更大的提示并重录 oracle；② 放宽界限（例如 0.1）并
      如实记录实际值；③ 除 argmax 外同时记录 top-k 命中率，让近似平局不再翻转判定。
- [ ] **Intern-Decision 文本 logits oracle 的界限同样不可跨主机迁移** —
      `tools/oracle/intern_decision` 的文本对照用固定提示 `What is 2+2?`、8 步 greedy、
      relative L2 ≤ 0.03 的界限。记录主机（Apple Silicon）每步 0.0143–0.0295，
      在 aarch64 + NEON 上复测为 0.0156–0.0308：**step 6 恰好越过 0.03**（0.0308），
      其余七步都在界内，8 步 greedy ids 与 llama.cpp 参考**逐 token 相同**。
      与 PhysBrain 那条不同，这里不是近似平局翻转，而是包络本身太贴边。
      选项：① 把界限放宽到 0.035 并如实记录两台主机的实测值；② 换 top-1 差距更大的
      提示重录；③ 记录 top-k 命中率作为辅助判据。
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
      都要重建一次管线，实测 **213ms/次 × 131 个权重 = 27.9s**（≈100%）；fence 只有
      2.5ms × 229 = 0.57s，host↔device 传输 2.7GB ≈ 30ms，都不是瓶颈。
      塔的权重只有约 6 种形状 → 把缓存键改成 `(format, n_in, n_out, tile_rows)` 共享，
      创建次数从 131 降到个位数，预期 27.6s → ~2s。详见 **TODO-049**。之后才轮到 fence 批处理
      （`BatchedLinearRuntime::with_output_slots` + `run_group_gpu` 已支持一层的多个 matmul
      进一个 command buffer）与激活常驻。另外本机 GPU 对 9B 文本塔反而慢 2 倍
      （dispatch 开销占比高），批量/长上下文才是 GPU 的强项。
- [ ] **讨论：MemoryArena 与 BlockAllocator 组合**
- [ ] **讨论：GPU 后端架构设计** — Vulkan / wgpu / CUDA 等多后端抽象
- [ ] **讨论：SIMD 扩展路线** — 当前 AVX2+FMA、NEON。后续可考虑 AVX-512 (高端 CPU)、ARM SVE、AVX-VNNI (int8 dot)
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
- [ ] **ComputePool 的空闲 worker 在 GPU 模式下空转，抢占驱动线程** —
      `src/core/thread_pool.rs` 的 `worker_loop` 空闲分支是「自旋 `WAIT_SPINS` 次 →
      `yield_now()`」。`yield_now()` 只让出调度，线程仍是 runnable，会被立刻重新调度，
      所以持有 ComputePool 的模型在 GPU 模式下会持续烧掉 N-1 个核。
      2026-10-25 在 Timestral 上量化过：Vulkan 跑 4096-token 长上下文，
      `--threads 4` 时 driver 侧 `wait_for_fences` 每次提交要 18.5 ms，
      同一份 GPU 命令流（dispatch 序列、push constants、descriptor 绑定逐条比对全同）
      在不持有 ComputePool 时只要 14.5 ms（快 30%）；`--threads 1` 时两者完全一致
      （14.73 vs 14.78 ms），说明差异与并发线程数成正比而非 GPU 工作量。
      CPU 侧同步观察到 `user` 时间 0.63 s → 5.24 s、占用率 64% → 353%。
      修法有两个方向：(a) GPU 活跃时让 idle worker 真正 park（`Condvar` 或
      `park_timeout`）而不是 yield —— 但这会改变 LLM 热路径的唤醒延迟，
      需要按模型分别评估；(b) 不在 GPU 场景持有 ComputePool。
      Timestral 目前走 (b)：CPU 投影与 attention 继续用 rayon global pool
      （`app::init_rayon_global_pool` 已按 `--threads N` 对齐，语义等价），
      transformer 图本身则由 `src/models/timestral/ops.rs` 的 op 列表统一描述，
      CPU / Vulkan 两个执行器消费同一份列表。
- [x] **`src/models/diffusion/auk/mod.rs` 的单测泄漏 `RMI_PARITY_TRACE=1`** —
      2026-12-05 结案。**原描述有一处不准**：那个测试**有** `remove_var`（在
      `linear_into(...).unwrap()` 之后），只是那条路径不 panic 时才走到。真正的问题是
      **trace 路径本身**：`set_var("RMI_PARITY_TRACE", "1")` 把路径设成相对名 "1"，
      而 `parity_trace::full_f32` 用 `format!("{trace}.{name}.f32")` 拼文件名 →
      `1.timestral.*.f32` 落在**当前工作目录**（仓库根目录），与有没有 remove 无关。
      修法：trace 路径改用 `std::env::temp_dir()` 下的绝对路径（仓库里
      `parity_trace` 自己的测试就是这个写法），测试结束删掉该文件。
      附带：同批把 `parity_trace` 的空字符串判定改成「空即关闭」，见上一条。
- [ ] **Q8_0 与 Q8_K 量化路径按需量化（消除冗余计算，保留两份 buffer）** — dispatch 按 layer 权重格式，省一次量化 pass
- [ ] **Qwen3.5：借用权重与 FFN gate/up 输入量化复用的取舍** — 中期重构，不阻塞局部 FFN 优化
- [ ] **删掉三个纯转发的无参 `new()`** — `CollectSink`（`src/ops/generation_runtime.rs:158`）、
      `DacState`（`src/models/qwen3/tts/codec/dac.rs:115`）、
      `Lfm2MoeSampler`（`src/ops/sampling.rs:376`）都是
      `pub fn new() -> Self { Self::default() }`，而类型本身 `#[derive(Default)]`。
      同一个零值因此有两个名字，调用点又只用其中一个（`new()` 1/3/2 处，
      `default()` 0 处），`Default` derive 只是为了给 `new()` 转发而留。
      `Lfm2MoeSampler` 的动机可见：同族 `LlamaSampler::new(40, 0.95)` 必须带参，
      于是给无参版本也补了个 `new()` 让两行看起来一致 —— 代价是多一个名字。
      仓库分工应是 `new(args)` = 真构造函数（可带参、可 `Result`，如 `VulkanContext::new()`），
      `::default()` = derive-`Default` 类型的零值（`CliOptions` 17 处、
      `ExportOptions` 16 处均如此），两者不互换。已核实：三者均无
      `Default::default()` / `..Default::default()` 残留，也没有任何外层结构体
      依赖它们的 `Default`，故清理是每处 3 行（删 `new()` + 删 derive 里的
      `Default`）。
      反向教训见 `docs/develop/OPTIMIZATION.md:215` 记的 `KvFormat::default() = F32`
      （与 CLI 实际想要的 F16 相反）：**`Default` 的零值不成立时才真该用 `new()`**
      或干脆不给 `Default`。

- [x] **K-quant 的 CPU 侧 parity 模拟只覆盖 tiled shader，默认 row 与 cooperative 两条路径没有对照** —
      2026-12-05 完成。两层，互补。`src/vulkan/kquant_parity.rs` 转写全部六份 K-quant
      shader（Q4_K/Q5_K × {row, cooperative, tiled}），每份都与 `kquant_i32_first.rs` 的规范
      顺序逐位对拍，并且每份的 F32 语句序列都与 shader 源码绑定——改一条语句测试就红，
      它管的是**舍入顺序**。新的设备测试 `k_quant_gpu_matches_cpu_bitwise_on_synthetic_weights`
      让真 shader 跑合成权重，CI 的 `vulkan` job 在 Lavapipe 上跑它两遍（默认、tiled）——
      它管的是绑定看不见的**整数部分**（取错 nibble、用错 scale、`qh` 的位、尾块寻址）。
      在 shader 里注入整数错误试过：绑定全绿，设备测试变红。注意 Lavapipe 把 `fma` 编成
      先乘后加，所以那里 Q5_K 只验到容差，Q4_K 逐位。原条目里「× {NEON 模式, 可移植模式}」
      一维已过时（规范顺序统一后 shader 不分模式）。
      详见 [TODO-082](#todo-082-k-quant-的-cpu-侧-parity-模拟只覆盖-tiled-shader默认-row-与-cooperative-两条路径没有对照---已完成2026-12-05)。

### K-quant multi-row tile（vec_dot_q4k_q8k_avx2 / vec_dot_q6k_q8k_avx2）

目标：Q4_K_M 从 ~76 t/s → 120-150 t/s。详见 TODO-001 关联。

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


- [ ] **Vela3 的 F32 权重路径每次投影都整份拷贝** — `models/vela3/tensor.rs` 的
      `linear()` 用 `QuantizedTensor::from_bytes` 交权重：F16/BF16 借用 mmap 字节切片，
      **F32 会把整份权重 `collect()` 成 `Vec<f32>`**（`ops/kernel/quantized_tensor.rs`）。
      而 `linear()` 在 `d3.rs` 的 `project()` 里每层每投影调一次 → F32 诊断变体
      （`vela3-d3-lite-f32` 等）反复拷贝整份权重。发布的 Vela3 权重是 BF16，走零拷贝，
      **生产默认不受影响**，只有 F32 变体慢。
      方向：让 `QuantizedTensor::F32` 也借用字节切片（共享算子改动），或在 Vela3 侧
      加载期转一次并复用。详见
      [TODO-065](#todo-065-vela3-的-f32-权重路径每次投影都整份拷贝)。
- [x] **`silu_ggml` 在 x86 上根本没做 SiLU（`exp_ggml_scalar` 的 `mul_add` 参数顺序反了）** —
      2026-12-05 修。`exp_ggml_scalar` 把 ACLE 的 `fma(a, b, c)`（= `a + b*c`）直接照抄成
      了 Rust 的 `a.mul_add(b, c)`（= `a*b + c`），**6 处全反**：
      `R.mul_add(x, LOG2E)` 算的是 `R*x + log2(e)` 而不是 `x*log2(e) + R`，指数直接冲进
      溢出分支、`exp` 返回 0，于是 `silu(x) = x/(1+0) = x`——**激活被整个跳过**；多项式
      的 4 项（`t1..t4`）和溢出分支的 `s2` 是同一个错误。
      **影响面**：`silu_ggml` / `silu_ggml_inplace` 的生产调用点只有 Nemotron-H 的 CPU
      路径（`src/models/nemotron_h/trunk/forward.rs:876,1043`），所以 **x86 上的
      Nemotron-H CPU 推理从 #205（2026-10）起一直在跑没有 SiLU 的前向**。aarch64 走
      `silu_ggml_inplace_neon`，不受影响。
      **为什么一直没被发现**：`silu_ggml` 没有任何单测（`silu_inplace` 有，但那是另一个
      函数），唯一会暴露它的 `vulkan::nemotron_h::tests::ssm_*_matches_cpu_bits` 又被
      AVX-512 的 SIGILL 挡在套件之外、从没跑过（见下一条）。
      **怎么发现的**：修完 AVX-512 gate 后这三条第一次执行，GPU 与 CPU 差 23%；探针打出
      `silu_ggml(1.1819) == 1.1819`，再用精确 FMA 模拟确认 CPU 侧偏离了它自己的算法。
      **修法与守卫**：6 处 `mul_add` 换回正确顺序；新增单测
      `silu_ggml_applies_the_activation_on_both_sides_of_the_overflow_boundary`
      （变异验证：把 `z` 那一行改回错误写法，单测立刻在 `x = -88` 失败）。
      修完后三条 SSM 测试的 GPU/CPU 差异从 23% / 18% 降到 1–3 ulp。
      **端到端验证**（本机 `models/NVIDIA-Nemotron-3-Nano-4B-GGUF/…-Q4_0.gguf`，
      同一 prompt、greedy、8 token、`--compute cpu`）：修复前输出
      `luel seh platforms Lorraine™.`，修复后 `The capital of France is Paris. (`——
      这个 bug 不是只存在于测试里，它一直在破坏真实的 CPU 推理输出。
- [ ] **x86 上跑全量 lib 测试套件还有 13 个失败（origin/main 上同样失败）** —
      2026-12-05 实测。`cargo test --locked --features vulkan --lib`（不加任何过滤）在
      **origin/main 上同样**失败——把改动 stash 掉在 main 上跑，清单逐个相同，所以与
      最近的改动无关，是长期存在的状态。**CI 看不见它们**：CI 从不跑无过滤的全量
      lib 套件，只跑各个模块的过滤串。
      **SIGILL 已修（2026-12-05）**：套件过去在 `ops::kernel::bf16::avx512` 的测试上被
      signal 4 杀掉，**2025/2569 个测试处就终止，后面 544 个根本没跑**。根因是三个
      AVX-512 测试模块（`ops/kernel/{bf16,f16,f32}/avx512.rs`，共 12 个测试）**无条件**
      调用 `#[target_feature(enable = "avx512f", ...)]` 的内核；本机（Core Ultra 5 125H，
      Meteor Lake）没有 AVX-512，第一条 zmm 指令即 SIGILL。生产 dispatch 的 gate 是
      正确的（`has_avx512_fma() && has_avx512bw()`），坏的只有测试。修法是每个测试模块
      加一个 `avx512_available()` 早退（照 AVX2 测试的惯例）。修完后套件**跑完全部
      2571 个测试**，没有 SIGILL。
      **修完暴露出的 6 个此前不可见的失败**（它们都在那 544 个里），其中 3 个已修：
      - `vulkan::nemotron_h::tests::{ssm_conv,ssm_gate,ssm_scan}_matches_cpu_bits`——
        **已修**，根因是上面那条 `silu_ggml` 的 bug（conv/gate 差 23% / 18%），加上
        scan 的参照选错了：shader 转录的是 ggml 的 **NEON** 结构（16 lane、4 累加器、
        `vaddvq_f32` 的成对归约），而 `ssm_scan_row` 在本机分派到 AVX2（4×8 累加器 +
        另一套归约树），比的是宿主的 ISA 而不是转录。现在 scan 改用
        `ssm_scan_row_scalar`，`assert_bits_match` 在 aarch64 上仍要求逐位相等、其它架构
        按 1e-3 相对容差（修完 silu 后残差只剩 1–3 ulp / scan 约 7e-4，都是归约顺序与
        驱动 `fma` 是否融合造成的；结构错误仍是 O(1)，容差抓得住）。
      - `ops::kernel::bf16::tests::bf16_kernel_batched_rows_respects_row_range`——
        断言 "kernel must opt in to the tiled path"，疑似测试自己没让 kernel 选择
        tiled 路径。未修。
      - `ops::matmul::neon_tests::rope_neox_inplace_matches_pinned_ggml_...`（差 1 ULP）
        与 `ops::rope::tests::vision_rope_matches_ggml_libc_trig_bits`——和下面第一类
        同源：把 aarch64 的逐位期望钉在了 x86 上。未修。
      **第一类：4 个把 aarch64 的逐位期望钉死在本机 x86 上，差 1 ULP**：
      `ops::dot::tests::dot_bf16_f32_is_bitwise_stable_against_ascending_reference`
      （期望按 **NEON** 的 4 累加器 + `(l0+l1)+(l2+l3)` 归约算参考值，而本机走 AVX2，
      归约顺序不同；断言消息里也仍写着 "NEON dot drifted"，是跨架构复制时留下的）、
      `models::gemma4::trunk::tests::softcap_matches_pinned_reciprocal_scale_bits`
      （钉的是 llama.cpp `3173a56471c` 在 aarch64 上的位模式 `0x4167_507f`，x86 算出
      `0x4167_507e`）、
      `core::rng::tests::torch_mt19937_recomputes_the_final_sixteen_values`、
      `format::ggufrs::tests::open_does_not_map_sparse_segment_region`。
      **第二类：6 个单跑通过、同模块一起跑就失败**——`models::gemma4::trunk::` 的
      另两个、`models::dots::vocoder`、`models::qwen_drive`、`models::yue2`、
      `models::diffusion::z_image::dit`、
      `models::qwen35::trunk::tests::later_gpu_failure_...`；`--test-threads=1` 串行
      **不**能消除，所以不是并行干扰，而是同模块内某个兄弟测试改变了全局状态
      （嫌疑：`ScalarDispatchScope` 是 thread-local 的，而 `ComputePool` 的 worker
      线程共享；机制未定位）。
      **顺带发现（未改）**：`ops/kernel/{bf16,f16,f32}/avx2*.rs` 的测试同样没有
      `has_avx2_fma()` 早退。AVX2 在 x86_64 上几乎普及，所以本机与 CI 都不会触发；
      在没有 AVX2 的 x86 上它们会以同样的方式 SIGILL。
      **为什么要记**：这批失败会让「本地跑全量套件」失去参考价值——看不出新增的失败是
      新引入的还是本来就在。剩下要做的：① 逐位钉死的期望按架构分别给（x86 与 aarch64
      各一份，或把期望改成「与本架构的参考实现一致」而不是钉某个位模式）；
      ② 定位第二类的全局状态来源；③ 修 `bf16_kernel_batched_rows_respects_row_range`
      与两条 rope 的逐位期望。
      **注意**：本条只覆盖 lib 套件；integration test 另算。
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

- [ ] **PiVo 编码器的投影换用共享的 F32 分块 GEMM** — 手写的 `pivo_linear` 是
      「一 lane 一输出列」的朴素版，边际成本 0.126 ms/token，比宿主的 0.071 ms/token
      还贵 1.8×；共享层已有 `float_matmul_tiled`（分块 + 合并读 + FMA，三组权重
      一次 dispatch），换过去**不需要新 shader**。**不要做块级融合**：融合只砍固定
      开销、边际成本不变，仍慢于宿主，而 92% 的时间在声码器（上不了设备）。详见
      [TODO-067](#todo-067-pivo-编码器的投影换用共享的-f32-分块-gemm不是融合)。
- [ ] **BitNet I2_S 的 GPU 路径（W1.58A8 契约）** — I2_S 是量化格式，但走 BitNet
      自己的 per-token absmax BitLinear 前向，不是共享的 Q8_0/Q8_K prepared 契约；
      通用 I2_S kernel 是 noop，BitNet trunk 目前 CPU-only、没有 `ComputePolicy`/
      Vulkan 上下文。要做得补 shader + `BitLinearGpu` + 入口透传，端到端还缺真实
      BitNet 权重。Trellis 不在此列：`record_trellis` 已经是 F32 输入的专用设备
      路径。详见 [TODO-089](#todo-089-bitnet-i2_s-的-gpu-路径w158a8-契约--未做)。

## Low Priority

- [ ] **集中解析 Qwen3-VL 推理开关**。模型加载时将
      `qwen3vl.weight_only_projections`、`qwen3vl.vulkan_f32_kv` 和
      `qwen3vl.compensated_rms_norm` 一次解析到类型化配置，供 prefill、session
      和 Vulkan 的 `dense_shape`、权重及投影路径使用。保留仅布尔值 true 启用的语义。

- [ ] **补齐 Sophon Talker 的 F16 投影回归测试**。构造覆盖注意力、FFN、可选 MoE
      专家、输出投影和 `cls_score` 的 F16 测试数据，调用
      `Qwen3Model::use_f32_f16_activations()` 后逐项断言 `keeps_f32_activation()`。
      穷尽解构 `Qwen3LayerWeights`，让新增字段触发编译期检查。

- [ ] **Ming Image 的 BF16 MoE 并列顺序**。Rust 用较小的专家索引打破分数并列。
      官方 PyTorch 对照固定了 router logits 与扩散噪声，只改变并列顺序。
      256 个图像行中有 232 行的专家集合发生变化，PNG MAE 为 11.36。
      上游固定并列规则后再复核独立端到端对齐。 [验证记录](../../tools/oracle/ming_image/validation.md#independent-end-to-end-limits)

- [ ] 更多量化格式支持（Q4_K, Q5_K 等）
- [ ] 完善 GGUfRS 导出功能
- [ ] GGUF 导出支持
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

- [x] **K-quant 的整数水平求和还是写回内存再读，可以换成 shuffle 链** — 2026-12-05 结案，
      **无需改代码**。那两处 store + reload 在机器码里本来就是寄存器内的 shuffle 链，
      没有内存往返可省。手写链试过：结果逐位相同，但在 `release-fast` 与 `release` 的
      LTO 设置下都没有收益（旧代码已经是打包形式），所以没有保留；只修正了 helper 上
      「shuffle 链更快」的注释。
      详见 [TODO-083](#todo-083-k-quant-的整数水平求和还是写回内存再读可以换成-shuffle-链---已结案2026-12-05)。

---

## Detailed TODOs (merged from legacy docs/TODO.md)


### TODO-002: SIMD GeGLU `tanh_approx` 未启用

#### 现状

`src/models/gemma4/trunk/forward.rs` 的 `ggml_geglu_fp16_inplace` 仍然走 scalar 路径。
AVX2+F16C SIMD 版本原型写过又回退了，注释详细记录在函数体内。

#### 影响

- **性能**：scalar GELU 算 10240 元素 × 2 个 GELU/层（FFN + per-layer）× 35 层 = ~717k scalar ops/token。
  scalar ~12ns/element = **~8.6 ms/token**（当前 E2B ~80ms/token 的 ~10%）。
- **正确性**：scalar 版本 bit-exact 同 llama.cpp。所有 gemma4 测试通过。

#### 选项

1. **接受 ±1-2 ULP drift 启用 SIMD**（推荐）：Padé [7/6] tanh 近似（~0.04% max error in |x| ≤ 4.5）；
   加 `#[cfg(feature = "experimental-geglu-simd")]` 默认关；
   用 `cargo run --features experimental-geglu-simd` 启用。
   预期：+5-8% ETE。风险：gemma4_reference.rs 中 token Oracle 偶尔 ±1 分叉。
2. **Schraudolph fast exp + tanh = (exp(2x)-1)/(exp(2x)+1)**：5-10% tanh error on |x|>2 → 必分叉。不推荐。
3. **保持 scalar**：零风险，零加速。

#### 推荐

短期：选项 3。中期：跑 gemma4_reference.rs Oracle 确认 Padé [7/6] 漂移可控后，切到选项 1。

#### 关联文件

- `src/models/gemma4/trunk/forward.rs:858` — 当前 scalar + 详细 doc-comment

---

### TODO-003: 统一 5 个 `load_weight` / `load_weight_any` 到单一 `core::load_weight_any` — ✅ 已完成（2026-11-22）

**做完了**：五个 loader 全部改为调用 `core::tensor::load_weight_any`，各模型的
**公开签名不变**（调用方一处没动）。

#### 当时的五份实现

| 实现 | 签名 | 接受类型 | dims 校验 | 错误返回 |
|---|---|---|---|---|
| `dots/weights.rs::load_weight` | `(source, name, dims)` | F32/F16/BF16/Q8_0 | 严格 | `Result<_, String>` |
| `qwen35/trunk/weights.rs::load_weight` | `(source, name)` | 8 种 | 不校 | `Option<Weight>` |
| `qwen35/trunk/weights.rs::load_weight_f32` | `(source, name) → Vec<f32>` | F32/F16/BF16 | n_elements | `Option<Vec<f32>>` |
| `gemma4/trunk/weights.rs::load_weight` | `(source, name, dims, ggml_type)` | 单一类型 | 严格 dims+type | `Result<_, String>` |
| `gemma4/trunk/weights.rs::load_weight_any` | `(source, name, dims, &[GGMLType])` | 白名单 | 严格 dims+白名单 | `Result<_, String>` |

`qwen3` 干脆没有 `load_weight` —— 直接展开
`Weight::from_quantized(QuantizedTensor::from_bytes(...))`，天然支持全部 20+ 类型。

#### 现在的形态

`core::tensor::load_weight_any(source, name, n_in, n_out, allowed)` —— 一个入口负责
**格式来自头部**、**白名单**、**字节长度校验**、**F32 零拷贝**、**矩阵形状写回**；
`allowed = None` 表示「`QuantizedTensor` 能装的都收」。五个 loader 变成薄包装：
形状怎么拆、dims 怎么校、各自的特殊情况，都留在模型侧。

**签名和条目里提议的不一样，是有原因的**：条目设想的是
`(source, name, dims: &[u64], allowed)`，即由 core 统一拆 dims。实际做不到 ——
仓库里**两套 dims 约定都是对的**：

- **GGUF 自己的**：第一个维度是行长度（块量化的块轴就在这里），其余维度的乘积是行数。
  qwen35 / gemma4 用这套。
- **dots 声码器的**：**除了最后一个维度，其余全是输入宽度**。它的卷积权重按
  `[kernel, in_ch, out_ch]` 存（`[5, 128, 1536]` → 一个 640×1536 的矩阵），按 GGUF
  那套拆会得到 n_in=5、n_out=128×1536 ✗。

强行统一成一套，就是把 dots 的卷积权重悄悄reshape错。所以**形状由调用方给出**
（`n_in` / `n_out` 两个数），core 只管「把这份字节变成一个 Weight」。真正被统一的
是那份**到处复制的核心**：格式判定、字节长度算术、F32 的零拷贝路径、以及
「F32 变体不携带矩阵形状」导致的那次 `n_in`/`n_out` 补写。

#### 顺带修好的三件事

1. **F32 权重不再整份拷贝**。原来的 F32 路径走
   `QuantizedTensor::from_bytes` → `collect()` 成一份 `Vec<f32>`（而且丢掉矩阵形状，
   所以每个 loader 都要补写 `n_in`/`n_out`）。统一入口对 F32 走
   `Weight::from_f32_bytes`，**借字节、不拷贝、形状还在**。这与 roadmap 里
   「F32 内核改成永远借字节」那条同向。
2. **qwen35 的 norm / bias 读取不再把短向量补零**。原来的 `load_weight_f32` 在数据
   不足时**默默补 0.0**（一个坏文件被当成好文件）。现在走
   `core::tensor::optional_f32_values`：长度不符就是一条 WARNING。
3. **`qwen35::trunk::util` 里的 `f16_at` / `f16_bits_to_f32` 变成死代码**（只有旧的
   `load_weight_f32` 用），随本次改动删除。

#### 两处行为变化（不是修复，是口径变了）

1. **qwen35 的 `n_out` 从 `dims[1]` 变成 `dims[1..]` 的乘积**。二维张量完全一样；
   三维及以上的**矩阵**张量形状会变。旧口径把三维张量读成 `dims[0] × dims[1]`，
   **丢掉了剩下的行** —— 那是错的，不是另一种约定，所以统一入口按 GGUF 的口径
   （第一维是行长，其余维度的乘积是行数）读。
   现在的 qwen35 家族没有受影响的张量：本仓库所有 `arch=qwen35` 的模型
   （OvisOCR3 / Intern-Decision-0.8B / LensVLM-9B / MiniCPM-V-4.7-1B /
   ZDTaichu5.0-9B）矩阵都是二维的；`arch=qwen35moe`（Occamy-1.0 /
   MiniCPM-V-4.7-35B-A3B）确实有三维张量，但那是 MoE 专家权重，走的是另一个函数
   `load_moe_weights`（读原始字节，不经过 `load_weight`）。
2. **qwen35 新增了字节长度校验**。旧的 `load_weight` 不看载荷长度，一个截断或
   格式不符的 GGUF 张量以前能加载（然后在内核里读越界），现在被拒（WARNING +
   `None`）。这是修复，但确实改变了「哪些文件能加载」。

#### 保留在模型侧的东西（各自有理由）

- **qwen35 的 BF16 激活契约**：qwen35 要 llama.cpp 的 BF16 输入与累加契约
  （`BF16Kernel::with_bf16_input`），默认 kernel 不是 —— 统一入口不碰它，qwen35
  在拿到 Weight 之后自己换 kernel。
- **qwen35 的 I32 分支**：仿射张量不是矩阵，走 `load_affine` 自己的布局。
- **gemma4 的 `'static` 生命周期**：它的 model 持有 source 的 Arc，所以权重是
  `'static` 的；统一入口返回借用生命周期的 Weight，gemma4 在包装层做原来那个
  transmute（ SAFETY 注释照旧）。
- **各模型的 dims 校验严格度**：dots 允许 Q8_0 的行被摊平（`[.., n_in, n_out]`），
  gemma4 要求 dims 完全一致，qwen35 不校 —— 这些差异是模型自己的契约。

#### 验证

- **core 单测**（8 条，`cargo test --locked --lib core::tensor::tests::` 在 CI 里跑）：
  `load_weight_any` 按声明格式解码（BF16 不会被当 F16）、**F32 权重确实借的是
  原始字节**（指针相等）、白名单外的格式被拒、字节长度不符被拒、块对齐的行被拒、
  **没有内核的格式被拒而不是 panic**（I8/I16/I32/I64/F64/Q8_1/Q8K）、
  **`QuantizedTensor::supports` 与内核构造器的可接受集合逐条一致**（防止两个
  列表脱节后又走回 panic）。
- **差分测试** `tests/todo003_loader_diff.rs` 分两层：
  - **合成层**（不需要任何权重，**CI 里跑**）：五个 loader 各自的旧实现被逐行
    抄在测试文件里（抄自 `fd6f1b7d`），在一个测试自己造的 `TensorSource` 上
    逐张量对比 —— 格式、形状、内核看到的字节、算出来的数。覆盖 qwen35 的九种
    格式、dots 的 `[.., n_in, n_out]` 形状约定、gemma4 的单类型与白名单两个入口、
    以及 norm/bias 的 F32/F16/BF16 读取。F16 解码器换了实现，所以**全部 65536 个
    F16 位型逐个比过**（真实数字 0 差异，只有 NaN 载荷不同）。
  - **真实权重层**（`#[ignore]`，用 `--ignored` 跑）：`OvisOCR3.Q8_0.gguf` 与
    `OvisOCR3-BF16.gguf`（qwen35 家族，**187 个矩阵张量 / 187 次 matmul**）、
    `dots-tts-base`（**946 个矩阵张量 / 925 次 matmul**，含 631 个三维与 12 个
    四维张量）、`gemma-4-12b-it-Q8_0.gguf`（**329 个矩阵张量 / 273 次 matmul**）。
    三档都是**逐字节相同**。
- **真实模型**：`OvisOCR3.Q8_0.gguf`（qwen35 家族，Q8_0）与
  `OvisOCR3-BF16.gguf`（BF16）各跑一次贪心生成，**输出与改动前逐字相同**
  （"The ocean is a vast and mysterious place that holds the secrets of the
  world."）—— 覆盖了 qwen35 loader 的 Q8_0 与 BF16 两条路径。
- `cargo test --profile release-fast --lib` 失败集合与改动前逐条相同（本机预存失败
  39 条），新增测试全过。

**关联**：`src/core/tensor.rs`（`load_weight_any`）、
`src/ops/kernel/quantized_tensor.rs`（`QuantizedTensor::supports`）、
`src/models/dots/weights.rs`、`src/models/qwen35/trunk/weights.rs`、
`src/models/gemma4/trunk/weights.rs`、`src/models/qwen35/trunk/util.rs`、
`tests/todo003_loader_diff.rs`。

---

### TODO-004: Breeze Q4_0 不可用 — 走 per-tensor 混合精度路径

#### TL;DR

**Q4_0 单层全量化对 Breeze 不可用**（128 frames vs BF16 59 frames = 117% 偏差）。
短期路线不是"再换一种 4-bit 格式"，而是 **per-tensor 混合精度**：embedding / lm_head / codebook 保留 BF16 或 Q8_0，
hidden-attn / mlp 主矩阵走 Q4_0 或 Q4_K。长期再评估 Q4_K / Q6_K 全替换。

#### 现状

实测推理结果：

| 精度 | 帧数（prompt "你好。"，seed 42） | 文件大小 | 备注 |
|---|---|---|---|
| BF16 | 29 | 6.6 GB | 与原字节等价 |
| F16 | 35 | 6.6 GB | 同源 |
| F32 | 29 | 13 GB | md5 与 BF16 bit-exact |
| Q8_0 | 37 | 3.6 GB | **3.6× 加速，推荐部署** |
| **Q4_0** | **128** | 2.1 GB | **输出退化** |

#### 关联文件

- `tools/converter/breeze/convert_breeze.py` — `_must_keep_source` / `_source_ggml_type`
- `src/ops/kernel/quantized_tensor.rs:275-...` — `QuantizedTensor::from_bytes`
- `models/Breeze-TTS-2-gguf/breeze-tts-2-Q4_0.wav` — 当前 Q4_0 输出（退化证据）

详见原 `docs/TODO.md` §TODO-004 完整分析（256 行），含 per-tensor 风险表、推荐方案、实施步骤。

---

### TODO-005: F32 / F16 / BF16 的 SIMD 收敛计划

**状态**：x86_64 部分 ✅ 已完成；下面三条仍开放（代码里有 7 处指向这里）。

**已完成**（2026-10）：`src/ops/kernel/f32/avx2.rs` 实现完成，F32 / F16 的 NEON
kernel 完成，AVX2 matmul macro 共享代码；BF16 / F16 / F32 三档精度的 matmul 共享
`avx2_matmul_packed!` 宏。实测：Breeze `--quant f32` scalar 234s → AVX2 54s（4.3×），
`--quant f16` 47s → 31s（1.5×）；F32 与 BF16 md5 bit-exact（a7c5e3f5...），三档精度
md5 都已记录 baseline。

**仍开放的三条**：

1. **三档精度共用一个 kernel**。BF16 / F16 / F32 各自的 matmul 仍是一份宏实例化，
   计划收敛到单个 `matmul_f32_vs_f32_simd` 核心（`ops/kernel/simd_avx2.rs`、
   `f16/mod.rs`、`f32/mod.rs`）。
2. **aarch64 的标量参考校验**。F16 / F32 的 NEON kernel 没有在 aarch64 上与
   `super::scalar` 对拍过 —— 仓库没有 aarch64 CI runner；见 **TODO-028**。
3. **rope 的 aarch64 NEON 变体**。`ops/rope/neox.rs` 的 aarch64 分支仍回落到标量。

**2026-11-23 补充：AVX-512（zmm）接线（Sapphire Rapids 实测）**。新增
`src/ops/kernel/simd_avx512.rs`（`avx512_matmul_packed!` / `avx512_matmul_packed_tiled!`
宏，与 AVX2 宏同构的 16-lane 骨架）+ `f32/avx512.rs`、`bf16/avx512.rs`（+tiled）、
`f16/avx512.rs`（仅 per-token；F16 tiled 的可移植 F16×F16 契约不变，见 TODO-019）。
Dispatch：`n_in % 16 == 0 && has_avx512_fma()` 时优先 zmm，否则回落 AVX2（`n_in % 8`）；
BF16 追加 `avx512bw`（`vpmovzxwd` zmm），F16 走 F16C ymm ×2 + `vinsertf64x4` 合并
（不依赖 AVX512-FP16，Zen4 也可用）。门禁在 `src/ops/float.rs`（`has_avx512_fma` /
`has_avx512bw`，`RMI_SCALAR=1` 同样能压掉）。
测试：每档 vs scalar 容差对拍（small/large/tail 3x40）、zmm tiled 与 per-token
位级一致（n_in=192 跨 32 行/32 token tile 边界）；顺带修复了共享 AVX2 宏的
**潜在尾部 bug**（scalar 尾乘进 lane 累加器会被 hsum 按 lane 数重复计数；
4-wide 尾 `_mm256_loadu_ps` 超 4 元素越界读——两者都在 `n_in % 8 != 0` 的直连调用才可达，
dispatch 的 `n_in % 8 == 0` 门使生产路径从未走过，已加 n_in=42/44 回归测试锁住）。
实测（Xeon Silver 4410Y，单线程，`--release` fat LTO，`avx512_vs_avx2_perf_probe`）：
GEMV per-token **1.01×**（8MB 权重带宽 bound，符合预期）、tiled x64 1.11×、
**L2 常驻 tiled x64 1.33×**（25.1 → 33.6 GFLOPS）；release-fast 下三者
0.99×/1.05×/1.01×（见 fast-profile-iteration 的 profile 门槛说明）。
结论：解码 GEMV 无收益，prefill/batched 有 1.1-1.33×；接线为 AVX-512 级机器
（Granite Rapids / Zen 5）铺路，未测机器无回归（dispatch 按检测位回退）。

---

### TODO-006: Q8_0 Breeze output drifts ~1 ULP under SIMD activation/matmul

**v3 baseline `b051f3c1...` / 29 frames 已选定**。BF16 / F16 / F32 bit-exact 是硬约束；
Q8_0 没有 ground truth（量化本身有损），后续每次 SIMD 改动会再次漂移——只要 ≤ 1 ULP 就接受，记录新 baseline。

详见 `tools/converter/README.md:40` Q8_0 行。

---

### TODO-008: Breeze F16 合成听感更合理 / F32-BF16 需对齐

人工听审发现：Breeze TTS 2 在 BF16 / F16 / F32 下比特级输出一致（BF16 ↔ F32 md5 `c19502ff...`），
但听感上 F16 更合理（F16 md5 `4dd19b6d...`）。

数学上 BF16 = F32（高 16 位），两者 bit-exact 等价是数学正确；F16 与它们差异是 mantissa 精度 + exponent bias 不同。
这是**听感 vs 数值精度**的张力：Breeze 上游训练 / 参考实现大概率用 BF16 模拟精度，
F16 路径数学上不对但听感更"干净"——需要在 BF16 / F32 路径上找到听感偏差的根因。

详见 `models/Breeze-TTS-2-gguf/README.md` Alignment 段落。

---

### TODO-010: Prefill runtime 通用化，避免每个模型重复实现 chunk 调度

#### 现状

`src/core/prefill.rs` 目前只提供 `prefill_chunks()` 和 batch size 校验。
Qwen3、Qwen3.5、Gemma4 仍分别维护自己的 chunk loop、CPU/Vulkan fallback、KV/state snapshot、commit/rollback 和 logits 输出处理。

#### 目标

参考 llama.cpp 的 `llama_batch_allocr`、`llama_memory_context_i` 和 `process_ubatch` 分层：

- 公共 `PrefillRunner` 负责输入校验、chunk 切分、`base_position`、输出顺序、失败重试、backend fallback 和 chunk 级事务；
- 公共 `PrefillContext` / `ChunkTxn` 统一 row shape、状态快照、commit/rollback；
- 模型只实现 `PrefillKernel::forward_chunk`，保留各自的 attention、SSM/conv、MoE 和多模态 position 语义；
- 不支持多行 batch 的模型声明 singleton fallback，不阻塞模型接入。

#### 实施顺序

1. 抽 `PrefillRunner` 包裹现有 Qwen3/Qwen3.5/Gemma4 loop，不改变数值行为。
2. 抽 `PrefillContext` / `ChunkTxn`，统一 KV/state commit、rollback 和 CPU/GPU fallback。
3. 模型接口收敛为 `PrefillKernel` + capability；无 batch 能力时自动走 batch=1。
4. 复用 shape 兼容的 scratch/graph，补充 batch=1、跨 chunk、失败回滚和真实 GGUF parity/benchmark。

#### 关联文件

- llama.cpp：`src/llama-batch.h`、`src/llama-memory.h`、`src/llama-context.cpp`、`src/llama-graph.h`
- 当前 Rust：`src/core/prefill.rs`、`src/ops/kernel/mod.rs::PreparedRows`、`src/models/qwen3/trunk/prefill.rs`、`src/models/qwen35/trunk/session.rs`、`src/models/gemma4/trunk/forward.rs`

---

### TODO-013: CLI interactive mode — multi-turn history + slash commands

#### 现状

CLI interactive mode **已存在**（`src/app/text/generation.rs:218` 的
`run_interactive` 和 `:267` 的 `run_interactive_qwen35`），触发条件是
`options.prompt.is_empty()`（`src/main.rs:495` 的 else 分支）。REPL
loop 完整，从 stdin 读行、Ctrl+C / EOF 退出。

但**核心功能缺失**：

| 功能 | 状态 |
|---|---|
| REPL loop（stdin → stdout） | ✅ |
| Ctrl+C / EOF 退出 | ✅ |
| 每次 input 独立生成 reply | ✅ |
| **multi-turn history** | ❌ 每行独立，模型看不到前文 |
| **system turn（CLI 配置）** | ❌ 无 CLI 接口；模型不知道角色 |
| **`/clear` / `/system "..."` / `/exit` 命令** | ❌ |
| **streaming token-by-token 输出** | ❌ 整段生成完才 print |
| **`--thinking` / `--no-thinking` 生效** | ❌ `run_inference` 在 interactive 路径 hardcode `thinking=false` |
| **KV cache 增量（不重 prefill）** | ❌ 每轮从 0 开始 |

**最大痛点**：
```bash
> Hi, I'm Alice.
Hello Alice!

> What is my name?
I don't know your name.  # ← 不记得 "Alice"
```

根因：`lfm2::run_inference` 和 `lfm25::run_inference` 都签名是
`(..., prompt: &str, ...)`，内部 `build_lfm2_chat_prompt_with_thinking`
的 `&[Lfm2Message]` 被 hardcode 为 `[Lfm2Message { role: "user",
content: prompt }]`，没有 history / system 概念。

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
- `src/models/lfm25/trunk/forward.rs` — 同上
- `src/app/text/generation.rs` — `run_interactive` 重写 + 加 streaming 接口
- `src/app/cli/parse.rs` — 加 `--system` CLI flag
- `src/main.rs` — interactive dispatch 把 `options.thinking` 透传
- `tests/cli_history.rs`（新）— 多轮 history 一致性测试

---

### TODO-015: arch 接入的"公共层报到"问题 — 设计记录，暂不实施

#### 起因

`Falcon-H1` 适配 CLI 后用 `/v1/chat/completions` 失败：

```
Architecture "falcon-h1" is not supported by the server text endpoints
```

排查发现一个 arch 要为**三个公共入口各报到一次**，且漏了不报错：

| 入口 | 位置 | falcon 状态 |
|---|---|---|
| CLI | `src/app/text/generation.rs` `} else if arch ==` | ✅ 已接 |
| HTTP runtime | `src/app/text/runtime.rs::build_text_runtime` | ❌ 无 adapter |
| HTTP prompt | `src/app/server/api/tools.rs::is_qwen35` / `llama_family` | ❌ 无分支 |
| JEV | `src/app/jev/single.rs` `match &*arch` | ❌ 落进 `other => Err` |

维护者的比喻：**公共层是"插口/门牌"，用户只面对任务（传文本/图片 → 拿结果），不关心里面是谁**。而当前 registry 全是 `match arch`——**按施工队组织，不按门牌组织**，导致：

1. 新 arch 不知道该去哪几处报到（falcon 漏了 2 处，且静默）；
2. 不支持某能力的 arch（如 TTS）要"证明自己不该在 JEV 里"，需要维护
   "故意不支持"白名单；
3. 同一个能力在三个入口重复出现。

#### 三层拆解（讨论结论）

| 层 | 现状 | 是否要动 |
|---|---|---|
| **执行接口** | `TextRuntime` / `JevScorer` trait 已存在且健康（JEV 9/9 trunks 统一走 trait） | 不用动 |
| **公共 API** | HTTP 的 `/v1/chat/completions` / `/v1/audio/speech` 本来就是按任务分、不关心背后 arch | 已经对了 |
| **登记处** | 3 个手写 `match arch`，新 arch 报到 3 次、漏了不报错 | **唯一真痛点** |

关键认知：用户问"falcon 为什么 HTTP 不能用"，答案是 **adapter 没写**（工作量问题），
不是"架构缺插口"——接口在，只是没插。

#### 评估过的方案

**A. distributed slice（`inventory` crate）+ capability 门牌**

```rust
pub mod capability {
    #[distributed_slice] pub static TEXT_GENERATE: [CapabilityFactory];
    #[distributed_slice] pub static JEV: [CapabilityFactory];
    #[distributed_slice] pub static TTS: [CapabilityFactory];
    // ...
}
// trunk 内自己挂门；不写就是不支持 → TTS 天然不进 JEV，无需白名单
// 公共层写完永久冻结
```

- 语义最干净："不声明 = 不支持"，新 arch 零公共层改动。
- **否决（现在）**：为"省 30 行 registry"引入 linker-magic 依赖不值；且
  I/O 组合仍在快速扩张（chat: 纯文本 → +图 → +音频/视频；omni 会把
  chat/score/embed 的边界糊掉），**预定义 capability slot 是在流沙上钉钉子**——
  真到 omni 那天，是 I/O 抽象重塑 capability，不是反过来。

**B. Plugin trait + 单注册表（~500 LOC 重构）**
- 否决：公共层仍要每 arch 加一行；且 TTS 不支持 JEV 要靠 `default fn` 或按
  capability 拆 4 个 trait，比 A 更脏。

**C. loader arch 列表提成 `SUPPORTED_ARCHES` const + coverage 测试（~80 LOC）**
- **设计已定稿，暂不实施**。见下。

#### TODO-015 的落地设计（将来启用时直接用）

1. `src/core/loader.rs`：把 `model_config_from_source` 里的 `matches!(...)`
   改成 `pub const SUPPORTED_ARCHES: &[&str]` + `contains`。新 arch 必须先加进
   const → 测试自动覆盖它。
2. `tests/arch_coverage.rs`（或 lib test `arch_coverage`）：遍历 `SUPPORTED_ARCHES`，
   断言每个 arch 在 CLI / HTTP / JEV 三个 dispatch 都有**显式**答案
   （`Supported` 或在带原因注释的"故意不支持"白名单里）。
3. CI 加**独立 job**（不能并进 `cargo test --lib`——那 19 个 pre-existing
   failures 会把它染红）：
   ```yaml
   arch-coverage:
     steps:
       - run: cargo test --profile release-fast --lib arch_coverage
   ```

效果：falcon 这类"静默漏注册"以后 CI 立刻红；本地
`cargo test --lib arch_coverage` 秒级回报。零新依赖、零架构改动。

#### 触发条件（满足任一才启动实施）

- arch 数量 > 25，或
- 新 arch 接入频率 > 每月 1 个（"报到 3 次"成为真瓶颈），或
- omni 模型（原生统一多模态 I/O）落地——届时 I/O 抽象自然重塑 capability 定义，
  **那时做 A 才是顺势而为**，今天钉死的 slot 只会碍事。

在触发前，处理方式是：**新 arch 接入时手工检查三处 dispatch + 补实现**
（正如本次给 falcon 补 HTTP/JEV）。

---

### TODO-016: Jina v5 Omni audio encoder — oracle 验证待补

本仓库 `encode_audio()` 已按 jina-ai `feat-v5-omni` llama.cpp fork 设计切 30 s Whisper 块（见 commit `9717d17`），但**未跑过 llama.cpp 端的逐位对照**：

1. **per-chunk byte-equal 对齐 llama.cpp `b96806d`**
   - 现存 `tests/jina_audio_projection_matches_llama_cpp_bits`（#[ignore]）已经覆盖单 30 s 块的 750 × 1024 投影 F32 对照，但每次跑需要：
     - `LLAMA_DIR` 是固定 commit `b96806d96061049a5b574269b049bf6241d63d46` 的独立副本
     - 应用 `tools/oracle/jina_audio/mtmd-audio-projection.patch` + `tools/oracle/qwen35/qwen35-scalar-softmax.patch`
     - `cmake -B build-rmi-jina-audio -DGGML_ACCELERATE=OFF -DGGML_METAL=OFF -DCMAKE_CXX_FLAGS=-DRMI_QWEN35_SCALAR_SOFTMAX`
     - 跑 `llama-mtmd-cli` dump oracle F32，再跑 `cargo test ... -- --ignored`
   - macOS ARM CPU / 单线程 / 标量 softmax / 关 Flash Attention 的严格 CPU 路径
   - 触发条件：新增 jina v5 audio encoder 任何改动时必跑

2. **跨块拼接 oracle 对齐**
   - 上一步只覆盖单个 30 s 块。我们的 `encode_audio()` 把多个 30 s 块的 post-conv tokens 拼给 LLM，让 LLM cross-attend 跨块融合
   - 上游 `feat-v5-omni` fork 也是同样设计（mtmd split 30s + LLM cross-attend），所以两边的最终 LLM embedding 应等价
   - 当前只在仓库端跑过 30s / 60s / 90s 端到端语义验证（cos 关系正确），**未跟 llama.cpp 跨块拼接对比**
   - 验证方法：取 jina-omni + llama.cpp fork + 一段 >30s 音频（e.g. 60s），分别跑两端的最终 embedding，断言 cos ≥ 0.99 + max abs diff 在量化噪声内（Q8_0 文本 + F16 mmproj 路径下应该是 ~1e-3）
   - 触发条件：commit `9717d17` 之后任何 jina v5 改动、Q4_K / Q5_K / Q6_K 等不同量化、新 mmproj 版本

**2026-10-01 per-chunk oracle 实跑结果**（commit `fe4b99c` 之前 / 之后）：
- **mel extraction**：✅ 与 llama.cpp bitwise-aligned（max abs diff 0.378 主要来自帧 2999 末尾 40 个 reflect-vs-zero 反射差异，符合预期）
- **位置嵌入**：❌→✅ commit `1201166` 修了 `token % self.config.window` bug，固定到 `token`（1500 个唯一 pos）。见 commit message
- **conv1d 输出**：✅ **Rust 端正确**——numpy 参考实现和 Rust `conv2_only` 在 ULP 级吻合（max abs 3.4e-3，AVX2 vs scalar 重排差），意味着 Rust 的 `conv1d_same_f16` patch 构造 + `dot_f16_f16_bytes` 实现都没问题
- **oracle dump 不可信**：之前以为是 Rust conv1d 有大 bug（cos=0.18 with oracle），但 2026-10-01 bisect 时发现 llama.cpp 的 `inp_raw` dump 两次值不一样（v0[0]=4.92, v1[0]=1.35），且 dump 出的值和我们 mel 也对不上——说明 ggml 的 input tensor 在 `ggml_set_input` 之后 buffer 被 allocator 复用了，`ggml_backend_tensor_get` 读到的是被覆盖的脏数据。同理 `after_conv1d` dump 也不可信
- **结论**：当前 oracle 对比无法作为 ground truth。Rust 端的 correctness 由 numpy 参考独立验证了。TODO-016 暂时挂起，等 oracle dump 机制修好后重新跑

**当前不做**：
- 触发条件没到：jina v5 audio encoder 改动少（一次 30s 切块重构 + 一次位置嵌入修复），且端到端语义验证已经覆盖了跨块拼接的功能正确性
- 仓库的 cargo test 已经能在没有 llama.cpp 副本的 CI 上跑出 934/19/67 baseline，oracle 失败不会阻塞
- **触发再做**：
  1. llama.cpp dump 机制修了之后（用 `ggml_backend_tensor_get_and_copy` 或者 `ggml_set_input` 后立即读），重新跑 per-chunk 对齐
  2. 用户加新的 jina-omni 量化、或者上游 llama.cpp fork 有新 audio 相关改动需要重新对齐

调试现场保留在 `/tmp/audio-fix-test/`（`our-trace-conv1.jsonl.*`、numpy 参考脚本 `conv2_only=0.054`/`-0.008` 验算过程）和 `/tmp/rmi-jina-audio-*-oracle*.f32`。
下次继续走：先修 oracle dump（直接读 `t->data` 改用 `ggml_backend_tensor_copy` 或者改在 `set_input_f32` 之后立刻 dump），再用可信的 oracle 验证 Rust 端对齐。

**实施步骤**（任一触发条件满足时）：
1. `cd $LLAMA_DIR && git checkout b96806d` 起固定 commit
2. apply 现有两个 patch
3. cmake + build（macOS ARM / Linux x86_64 各一次）
4. 跑现有 `jina_audio_projection_matches_llama_cpp_bits` 对 30s 单块
5. 新增 `jina_audio_projection_matches_llama_cpp_bits_concat`（#[ignore]）跑 60s 跨块拼接
6. 把对照数据 commit 到 `tools/oracle/jina_audio/`（或外置 datum）

### TODO-017: BERT 家族 + EmbeddingGemma encoder — llama.cpp 位级 oracle 未做

`src/models/bert_family/`（bert / jina-bert-v2 / jina-bert-v3 / nomic-bert / nomic-bert-moe）
与 `src/models/gemma_embedding/` 共 7 个 arch，全部**只做了语义验证，没做 llama.cpp 位级 oracle**。

每个测试文件自己都写明了这一点，例如 `tests/jina_v2_base_en.rs`：

> Oracle: local read-only `references/llama.cpp/src/models/bert.cpp`.
> bit-level parity with llama.cpp requires the oracle binary and is tracked separately.

而 `tools/oracle/` 下**没有** `bert/` 也没有 `gemma_embedding/` 目录——对比 gliner2 / clm / laya /
jina_audio / qwen3_tts 都有完整的 `dump_*.py` + `fixtures/` + `compare.py`。

| arch | 上游源文件（本地 `references/llama.cpp` 存在） | 现有验证 |
|---|---|---|
| `bert` | `src/models/bert.cpp` | 语义 + 元数据 + 张量清单 |
| `jina-bert-v2` | `src/models/bert.cpp` + `jina-bert-v2.cpp` | 同上 + WPM pinned ids + 语义排序 |
| `nomic-bert` | `src/models/bert.cpp` | 同上 |
| `nomic-bert-moe` | `src/models/bert.cpp` + `nomic-bert-moe.cpp` | 同上 + MoE 张量清单 |
| `bge-m3` | `src/models/bert.cpp` | 同上 |
| `gemma-embedding` | `src/models/gemma-embedding.cpp` | 同上 + 语义排序 |

已验证的部分（2026-09-30 对 `jina-embeddings-v2-base-en` 复核）：4/4 集成测试通过、CLI 与 HTTP
输出 768/768 元素 `%.9f` 文本完全一致、线程数 1/4/8/0 输出确定、L2 范数 1.000000、语义排序正确。
**这些都不等价于"与 llama.cpp 逐位一致"。**

#### 为什么值得做

这个区域已经出过两个只有 oracle 能早发现的真 bug，都是 port 完成后靠别暴露的：

1. **`attn_proj` 从未加回 `hidden`**（PR #125 记）：每层对 `inpL` 都是恒等映射，attention stack
   整体空转。jina-bert-v2 / nomic-bert / bert 三个变体全中，只是前两个 ERSS 相似度够高掩盖了；
   bge-small 因 CLS pooling 直接输出退化（相似度全 ~1.0）才暴露。修复后 rel→unrel 差距
   jina 0.170→0.417、nomic 0.258→0.443。
2. **MoE `per_expert_bytes` 算成 44 应为 34**（nomic-embed-text-v2-moe）：每个 expert 多读
   0.73 MB，第二个 expert 之后产出 NaN。

共同点：都能被一个位级 oracle 在 port 当天抓住，而不是等用户撞上。

#### 需要的产出

1. `tools/oracle/bert/` 与 `tools/oracle/gemma_embedding/`：`dump_golden.py`（从 llama.cpp
   `llama-embedding` dump 向量 + token ids）、`fixtures/*.json`（覆盖每个变体的开关组合：
   ALiBi vs pos_embd、GELU vs geglu vs SwiGLU、mean vs CLS vs last pooling、fused vs split QKV、
   MoE 偶奇层）、`compare.py`（严格查 token ids / 形状 / F32 原始位，报告首个分叉）。
2. 复用 `tools/oracle/shared/` 的 llama.cpp 构建 recipe（标量、单线程、关 Accelerate/
   Flash Attention），与 gliner2 的 `scalar.c` 模式一致。
3. 每个 arch 至少一条 `#[ignore]` 的 `matches_llama_cpp_bits` 测试，`RMI_*` 环境变量 gating。

#### 触发条件（满足任一才启动）

- 改动 `src/models/bert_family/` 或 `src/models/gemma_embedding/` 的任何数值路径；
- 换量化档（目前 7 个 arch 只有 Q8_0 验证过）；
- 用户报告 embedding 与官方实现不一致；
- 新接 BERT 家族变体（如 `jina-bert-v3`，源文件已在但没接）。

在触发前，`docs/MODEL_LIST.md` 对应行的口径保持"语义验证 + CLI/HTTP bit 一致"，**不写**
"逐位对齐 llama.cpp"。

### TODO-018: server 的两池超售（audio/diffusion 仍走 rayon；vision 已完成 2026-12-06）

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

**仍开放的部分**：rayon 还服务 audio/diffusion，例如
`src/models/qwen3/asr/mel_encoder.rs`（mel chunks + F16 projection）、
`src/models/qwen3/tts/codec/conv.rs`、`src/models/funasr/vad.rs`、
`src/models/idol/*`、`src/models/breeze/*`。这些路径没有一起迁，所以
`rayon` 依赖暂时不能从 `Cargo.toml` 移除；本条从“vision/audio 两池”收窄为
“audio/diffusion 两池”，vision 部分关闭。

注意：**这一条不修第 2 条**（vision 输出已证逐位相同）。

### TODO-019: token 维寄存器分块，消除 per-token 权重重读

**状态（2026-12-03）**：**选项 1 已落地（x86 AVX2）**，**aarch64 侧也补齐了**。
F16 的 tiled 为可移植标量实现（`dot_f16_f16_bytes` 自带 NEON dispatch），aarch64
上已生效；BF16 / F32 的 NEON tiled kernel 已实现并通过逐位回归（见清单一节
"BF16 / F32 的 NEON token-tiled batched"条目——与 IQ NEON kernel 移植是两件不同
的 kernel 工作）。

**目标**：让一次权重载入服务多个 token，把权重流量除以分块宽度 NR。图像编辑的文本
编码与去噪合计占端到端 ~95% 的时间，而算力利用率只有峰值的 ~11%——不是算不动，是
权重搬不过来。

#### 现状

`BF16Kernel::forward_batched`（`src/ops/kernel/bf16/mod.rs`）与
`F16Kernel::forward_batched`（`src/ops/kernel/f16/mod.rs`）都是：

```rust
for token in 0..n_tokens {
    self.forward(&input[token * n_in..], &mut output[token * n_out..], ...);
}
```

每个 token 独立做一次 matmul，**整个权重矩阵每个 token 从 DRAM 重读一遍**。
`qwen3::trunk::text_encode_forward` 的 `project_tokens`（本分支新加，按 token 分区到
`ComputePool`）虽然把并行度做上去了，但每个 token 内部仍是
`forward_prepared(..., 0, 1)` 的单行调用，权重流量一分没省。
`longcat::dit::Layer::forward` 是同样的 `chunks_exact` 逐 token 结构。
`qwen35::vision::matmul_weight_batch_pooled` 同理——分区解决并行度，不解决流量。

以 LongCat 文本编码（Qwen2.5-VL-7B，512 token）估算：每层 7 个投影、单投影权重
3584×3584×2 B ≈ 25.7 MB，512 token × 7 × 25.7 MB ≈ **2.6 TB** 权重流量。

#### 影响

本机（20 核 aarch64，`target-cpu=native`，release-fast）Turbo 32×32 / seed 42 / 20 线程：

| 阶段 | 耗时 |
|---|---|
| 文本编码（512 tok） | 158 s |
| 去噪 | 291 s/步 |
| vision | 22.6 s |
| VAE | 0.10 s |

文本编码 158 s 跑约 7.3 TFLOP ≈ **46 GFLOP/s**，相对 20 核 NEON 峰值（~400 GFLOP/s）
只有 **~11%**。分块宽度 NR=4 理论上把权重流量除以 4。

#### 何时触发

任何 prefill / 多 token 场景（图像编辑的文本编码与去噪、embedding、batched prefill）。
**autoregressive 单 token decode 不受影响**（n_tokens=1，没有可复用的维度），
所以这条不影响生成速度，只影响 prefill。

#### 选项

1. **在 kernel 内加 token 分块入口**（推荐）。新增
   `forward_batched_tiled(&self, input, output, n_in, n_out, ith, nth)`：对每个权重行，
   一次载入后用 NR 组累加器算 NR 个 token，然后 `ith/nth` 按**输出行**分区。
   调用方把现有的"按 token 分区"改成"按行分区 + kernel 内部分块"。
2. **调用方自建分块缓冲**。不改 kernel，在模型层把 NR 个 token 的输入打包成一个
   `n_in*NR` 的行——但这会改变 matmul 的数学形状（N 那维变成假的），权重布局不匹配，
   实际等于把权重复制 NR 份。**不可行**。
3. **转置权重为 token-major**。一次性重排权重让 token 维连续。改动面大、加载变慢，
   且对 mmap 的 GGUF 不友好。

#### 推荐

选项 1。理由：分块是纯粹的访存优化，不改权重精度、不改输入精度、不改累加顺序之外的
任何数学，因此**不触碰任何逐位对齐契约**——与本分支已建立的"重结合可以、近似不行"
原则相容。

**阶段性实现（2026-11-22 / 2026-12-03）**：aarch64 NEON 的 BF16 `forward_batched` 已接入四
token 分块，单行算术顺序保持不变，并增加了 batched 与逐行路径的逐位回归。F16 已
由通用 token-tiled 路径覆盖。Apple M3 Max 上直接 kernel microbenchmark
（32×2048×2048，10 次中位数）测得 BF16 **3.48×**，输出逐位相同。F32 的 NEON
tiled kernel 于 2026-12-03 补齐（2D blocking + 4-token 权重复用），本机
（20 核 aarch64）同形状 microbenchmark 测得 **3.69×**，输出逐位相同。

实施注意：
- `project_tokens` 当前按 token 分区，改成按行分区后 dispatch 次数会变多
  （QKV 从 1 次变 3 次）。需要权衡 dispatch 开销与流量节省，NR=4 时预计净收益为正。
- Q8_0 路径（`q8_0::dispatch`）已经按 NRC4 一次算 4 个**输出行**，思路相同；
  缺的是复用同一权重的**多个输入行**，两者是正交的分块维度。
- 与 [TODO-018](#todo-018-server-的两池超售visionaudio-仍走-rayron) 第 3 条
  （vision 迁到 ComputePool）相关但**不同**：那条解决线程池归属，这条解决权重流量。
  建议先做这条——它不依赖线程池迁移。
- AuK 那边已记了同类问题（"Per-token matmul batching（`linear_into` 一调一次 token，
  瓶颈）"），两条应共用同一个 kernel 侧分块实现。


## Archived / completed work

### ERNIE-Image / Turbo (8B, single-stream DiT) — CPU 实验支持 (2026-10-05)

本次真实文件为 `unsloth/ERNIE-Image-GGUF/ernie-image-Q4_K_M.gguf`，
5,019,124,416 bytes，SHA256 `ed43d36ab45df0ef24e55d88e72bea241d0d54e4006ce0442386aba071b04c2a`。
该 GGUF 错标 `general.architecture=wan`，入口根据完整 ERNIE 张量签名识别。
参考固定在 stable-diffusion.cpp `3f8527a46c54ecf4cb4ed6003da8e8982283c73c`，
ggml `89c4413f5da6fb20cc796f16033d37f129be81fd`。

- DiT：36 层，hidden=4096，32×128 heads，FFN=12288，`GELU(gate) * up`。
  共享 6 路 AdaLN、RMSNorm、image-first/text-last 联合注意力、3D RoPE [32,48,48] / theta=256。
- 文本：Ministral-3-3B-Instruct-2512 Q4_K_M，26 层 / 3072 hidden，Tekken，原始 prompt + BOS；取 hidden_states[-2]，只执行前 25 blocks。
  参考图使用普通 full-width NeoX RoPE / base=1e6、causal attention，输出倒数第二层且不执行 final RMSNorm。
- VAE：`Comfy-Org/ERNIE-Image/vae/flux2-vae.safetensors`，转换入口
  `python -m tools.converter.ernie_image.convert_vae INPUT OUTPUT`。
  Conv 权重 F16，Attention 的四个 Linear 与向量保持 F32。
  128 packed channels 反归一化 → pixel shuffle → 32 channels → post_quant_conv → 共享 Flux decoder。
  latent 边长为输出分辨率 / 16；1024×1024 对应 4096 个 image tokens。
- 采样：discrete flow schedule / shift=4，Euler 积分 velocity；普通模型默认 32 steps / CFG 5，Turbo 默认 8 / CFG 1。
- 已有主 CLI 入口、真实组件契约测试、RoPE/调度/残差/Flux2 unpack/CFG 检查。
  64×64、1 步、CFG 1、seed 42、单线程的完整生成链路 93 个检查点 / 6,440,960 个 F32 原始位一致，
  包含文本编码、噪声、36 层 DiT、Euler latent 和完整 VAE RGB F32。
- 2 步 / CFG 5 的条件/空提示词两路、完整 DiT、采样和 VAE：261 个检查点 / 16,132,096 个 F32 原始位一致。
- 远端 256×256 / 32 步 / CFG 5 / seed 42 / 16 线程运行成功，1027.489 s；样图有桌面和窗景但漏猫，质量验证未通过。
- 可复现工具：`tools/oracle/ernie_image/`，固定版本、隔离插桩、禁用 SIMD/FMA/融合、严格 u32 比较。
- 待完成：Turbo 独立权重、SIMD/FMA 数值对齐及 512/1024 生成质量验证。
  CPU 路径；尚无 ERNIE Vulkan/GPU 支持验证，不能继承 Z-Image 的加速结论。

### AuK-Base (1.5B, Flux2Edit 音频 DiT) 适配 — 🚧 进行中 (2026-10)

`general.architecture = auk`（audio.cpp 的 community model；GGUF 通过 `transformer.transformer_blocks.0.img_attn.qkv.weight` 这类 tensor 命名探测，参考 `references/audio.cpp/src/community_models/auk/{flow,conditioning,vae,audio_conditioning,session}.cpp` 116 KB 参考实现；HuggingFace 镜像源 `audio-cpp/AuK-Base-and-Flash-GGUF`）

核心架构（`audio.cpp/docs/community_models/auk.md` + `config/auk-base.yaml`）：
- Backbone = **Flux2Edit**（Flux 风格双流 DiT，跟 `pig` (Z-Image) 同一家族）
- `dim=1536, heads=24, head_dim=64`，`ff_mult=2 → ffn=3072`
- 10 个 double blocks（并行 img/txt 注意力 + MLP）+ 20 个 single blocks（仅 img 注意力）
- `text_hidden_dim=2048`（Qwen2.5-Omni-3B n_embd）
- VAE = `BigVGANFlowVAE`，64-dim latent，480× 下采样，24 kHz 输出
- CFMEdit = flow-matching 编辑变体，logistic_normal schedule（P_mean=-0.8, P_std=0.8）
- AuK-Base：32 Euler 步 + guidance 2.0
- AuK-Flash：固定 4 步 + guidance 0（蒸馏版；本轮暂不 port）

GGUF 重量（从 `audio-cpp/AuK-Base-and-Flash-GGUF`）：
- `auk-base-f16.gguf` 2.9 GB（F16 DiT，本轮首选）
- `auk-base-q8_0.gguf` 1.5 GB（Q8_0 量化）
- `auk-vae-f32.gguf` 608 MB
- `qwen2.5-omni-3b-q8_0.gguf` 4.0 GB（**本地已有** `models/Qwen2.5-Omni-3B-GGUF/Qwen2.5-Omni-3B-Q8_0.gguf`）

进度：
1. ✅ MODEL_LIST.md 加行 + TODO.md 占位
2. ✅ 下 AuK GGUF + inspect tensor 命名（vs audio.cpp 期望），自校
3. ✅ `src/models/diffusion/auk/{mod,dit,vae,text}.rs` scaffold（参照 pig 的 Flux 双流 + AuK 专有 CFMEdit 逻辑）
4. ✅ CLI dispatch + arch detection + 测试钉 contract（6/6 auk_di_t_q4_k_m 通过）
5. ✅ 端到端冒烟：`--model auk-base-f16.gguf --text-encoder Qwen2.5-Omni-3B-Q8_0.gguf --vae auk-vae-f32.gguf --prompt "..." --out speech.wav`（4 步 ~8.5 min，生成 0.13s 24 kHz mono WAV）

实现要点（commit `899602c..dfd74b9` on `Auk` branch，共 12 commits ~3600 LoC）：
- DiT：Flux2Edit 10 double + 10 single blocks，6-way AdaLN modulation，joint img+text attention，per-head RMS QK-norm + RoPE，packed gate+up SwiGLU FF
- Text encoder：Qwen2.5-Omni-3B（直接复用 `qwen3::trunk::Qwen3Model`）
- Diffusion：linear sigma schedule，Euler step `x_next = x + v * dt`，velocity clipping (band-aid)，CFG with zero-text unconditional pass
- VAE：BigVGANFlow decoder — conv_pre (64→1536) + 6× upsample stages + 18 resblocks (3/stage) + conv_post (24→1)；weight-norm decomposition；SnakeBeta with GGUF-stored alpha/beta
- WAV：16-bit PCM mono writer

待优化（follow-up，no rush）：
- [ ] **Vulkan 路径的渲染不是逐位可复现的**（2026-11-04 定位）— 同一进程内同一份 prompt + seed 连着渲染：CPU 路径 8/8 逐位相同，Vulkan 路径约 6 次里有 1 次不同（latent rms 1.315 vs 1.162，更差时 rms 2.33）。用 `RMI_AUK_DIT_DUMP` 逐张量比对定位到：`text_conditioning.f32`、`latent_in_0/1.f32`、`velocity_0/1.f32` 都逐位相同，**差异从第 3 个 Euler 步（`velocity_2.f32`）开始**，`velocity_cond_2.f32` 同样分叉 —— 采样参数、随机数、文本条件都是确定的，不稳定性在 DiT 的设备路径内部（嫌疑：tiled F16 kernel 的尾块 / scratch 处理，或共享 arena 的复用）。CLI 每次进程只渲染一次，用户拿到的是"抽签"结果；HTTP 服务连续渲染时更容易撞见。回归哨兵 `tests/auk_pipeline_repeat.rs`（`#[ignore]`，CPU 过 / Vulkan 偶发失败）。**与 HTTP 接入无关**，是 GPU 路径的既有问题。
- [ ] 数值校准 oracle-diff vs `references/audio.cpp/src/community_models/auk/flow.cpp` — block forward magnitudes drift without the velocity clip
- [ ] Per-token matmul batching（`linear_into` 一调一次 token，瓶颈；需新增 batched Q8_0 matmul helper 或 thread-local Q8Scratch per rayon worker）
- [ ] VAE resblocks 的 causal padding（当前用 symmetric，lossy 一点；low impact 因 upsample 已用 linear interp）
- [ ] VAE SnakeBeta 的 FIR up/down filters（audio.cpp 用 `build_activation`，我们 skip；lossy 一点，minor impact）

性能现状（4 steps + CFG=2.0 + 4 threads + Intel MTL + `--gpu`，**release 模式**）：
- text_encode: 1.6s（CPU；Qwen2.5-Omni qwen2vl arch 还没 Vulkan）
- denoise: 40s（F16→Q8_0 pre-quant + Vulkan Q8 GPU matmul；4.1x vs 168s CPU F16）
- vae_decode: 50s（ComputePool par_chunks over resblocks，已 2.86x vs 166s serial）
- total: 93s（5.5x vs 515s baseline）

vs 起点（515s/0.13s）：5.5x end-to-end 加速。

注：audio.cpp 的 C++ 代码是 **参考** 而非金标准 — tensor 命名、参数化约定可能跟实际 GGUF 有微小差异（参考 ERNIE-Image 跟 unsloth GGUF 的踩坑先例），以 **GGUF 实际 tensor 名 + shape** 为准。

### Spark-X2.5-1.7B / 4B-GGUF 适配 — ✅ 已完成（功能）+ ⚠️ 性能待优化

`arch=spark2_5`，Xunfei Spark 2.5 讯飞星火。适配点：
- **Fused QKV**：`attn_qkv [n_embd, n_embd_qkv]` 单一投影 → split 为 Q/K/V。
- **Per-layer heterogeneous RoPE**：full-attn `n_rot=64, freq_base=5M`；SWA `n_rot=256, freq_base=10K`。新增 `rope_neox_partial`。
- **Sliding window mask**：SWA 层只看最后 `sliding_window=512` 个位置。
- **Per-head gating**：`attn_gate` pre-attention norm → sigmoid → 逐 head 乘 attention output。
- **GeGLU FFN**：`gelu(gate(x)) * up(x)` 后 down。
- **Tied embeddings**：GGUF 无 `output.weight` → 复用 `token_embd.weight`。
- **Tokenizer pre=`spark2_5`**：与 qwen2 正则不同，新增 `PreTokenizer::Spark2_5`。

冒烟通过。1.7B ≈ 1.1 tok/s, 4B ≈ 0.4 tok/s（4 线程；生产路径未优化）。

待优化：
- [ ] Per-token prefill O(N²) 注意力 → batched prefill
- [ ] 每次 `decode_step` 全量 `Vec::new` → ExecutionScratchpad
- [ ] Generate 阶段没有 KV cache 预热
- [ ] FFN gate 输入源（pre-attention norm vs post-attention hidden）
- [ ] GeGLU 用 `0.5 * x * (1 + tanh(...))` 近似 vs llama.cpp 默认精确 GELU
- [ ] chat template 整段手写，未走 `tokenizer.chat_template` 的 Jinja 引擎
- [ ] 精度对齐 XFllama.cpp oracle
- [ ] `get_f32_tensor` 重复 6 处（暂不抽，等待 `RequiredTensor` trait 落地）

---

## SIMD extension inventory

This project targets the following SIMD instruction sets:

| Architecture | Extensions used | Detection | Files |
|---|---|---|---|
| **x86_64** (Intel Core Ultra 5 125H, AMD Zen 4, etc.) | SSE2 / SSE4.2 / AVX / **AVX2** / **FMA** / **F16C** / **BMI2** | `is_x86_feature_detected!` | `src/ops/simd_avx2.rs`, `src/ops/kernel/*/avx2*.rs` |
| x86_64 (Skylake-X, Ice Lake, Sapphire Rapids, Zen 5) | + **AVX-512F** / **AVX-512BW** / **AVX-512VNNI** | runtime gate | `src/ops/kernel/simd_avx512.rs`（F32/BF16/F16 zmm matmul 已接线，见 TODO-005 2026-11-23 补充；VNNI 仍开放） |
| x86_64 (Intel Alder Lake+, Zen 5) | + **AVX-VNNI** (`vpdpbusd`/`vpdpwssd`) | CPUID `avx_vnni` | `src/ops/kernel/q8_0/avxvnni.rs`（仅参考实现，实测更慢，dispatch 未接线——见 TODO-AVX-VNNI） |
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

**AVX-512 VNNI** (`vpdpbusd` with 64-lane / 32-int32 ops on zmm registers) is the server-class
extension of the same idea: 2× the throughput per instruction and the only way to reach
> 50 tok/s on Qwen3-0.6B decode. Sapphire Rapids, Zen 5, and Zen 6 (Medusa Ridge) support it;
our dev CPU does not.

### TODO-AVX-VNNI: int8 dot 加速

> 状态：**开放项**。原条目前提已修正——`_mm256_dpbssd_epi32` 属 AVX-VNNI-INT8（非
> AVX-VNNI），plain AVX-VNNI（`vpdpbusd`）本机实测更慢已否证；真正的目标是
> `avxvnniint8` 的 `vpdpbssd`（见下方"待做"）。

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

**待做（开放项，非否决）**：`avxvnniint8` 路径（`_mm256_dpbssd_epi32`，signed×signed
直接点积）——去掉 2 条 sign fixup、horizontal add 缩 1 条、无 -128 边角，结构上就是
原条目想要的收益。按机型分两档：

| 机型 | CPUID | 应做的 kernel |
|---|---|---|
| **Arrow Lake / Lunar Lake**（消费端，无 AVX-512） | `avxvnniint8` | ymm `_mm256_dpbssd_epi32` —— 那里**唯一可用的单指令 int8 dot**，原条目的预期收益在这档成立 |
| Granite Rapids / Zen 5 | `avxvnniint8` + AVX-512 | zmm `_mm512_dpbssd_epi32`（2× lane 宽），优于 ymm 版；即上方 SIMD 表中 AVX-512VNNI 未接线行的延伸 |

前置条件：本机（Meteor Lake）无法验证 `avxvnniint8`，需要一台目标机型实跑 parity
测试（复用 `avxvnni.rs` 的 3 测试模板：uniform / ±127 极端值 / 真实权重）通过后才能接
dispatch——`vpdpbssd` 在有该 CPUID 的机器上语义更简单（无 sign fixup），但**没实测过的
kernel 不接线**的纪律不变。

### TODO-LLAMA-PER-TOKEN-SIMD化

**目标**：扫描 `src/models/llama/trunk/forward.rs` 仍为 scalar 的 per-token 小循环，
逐个替换为 SIMD 版本。AVX2/FMA/NEON 已覆盖 `vec_scale_f32` / `vec_add_into` / `vec_mad_f32` 等基础算子。

**已审计的热点**（per token × per layer）：

| 操作 | 当前 | 行号 | 优化 |
|---|---|---|---|
| RMS norm grouped | ✅ SIMD via `rms_norm_grouped` → `scale_mul_avx2` | 462, 750 | - |
| Q8_0 quantize | ✅ SIMD via `quantize_q8_0_into_avx2` | 464, 766 | - |
| Q8_K quantize | ✅ SIMD via `quantize_row_q8_k_avx2` | 472, 772 | - |
| BF16 × Q8 matmul | ✅ AVX2 (`matmul_bf16_vs_q8_avx2`) | 484, 702, 804 | - |
| **Embedding scale** | ❌ scalar `for v in x.iter_mut() { *v *= scale; }` | 419-422 | ✅ **已替换为 `vec_scale_f32`**（commit 见 K2check 分支） |
| RoPE (k2-horizon neox) | ✅ SIMD `rope_neox_inplace_avx2` | 528-544 | - |
| KV cache write (F32) | ✅ `copy_from_slice` (memcpy → SIMD 路径) | 577-583 | - |
| KV cache write (F16) | ✅ `f32_slice_to_f16_avx2` (F16C) | 559-568 | - |
| Attention (F16) | ✅ SIMD `dot_f16_f32`, `vec_mad_f16_f32`, `vec_scale_f32` | 609-630 | - |
| Attention (F32) | ✅ SIMD `dot_f32`, `vec_mad_f32` | 636+ | - |
| Residual add | ✅ `vec_add_into`, `vec_mad_f32` | 720-724, 910-914 | - |
| silu_mul | ✅ SIMD `silu_mul_approx_inplace` | 831, 840 | - |
| **KV cache / scores buffer size** | ❌ hardcoded `512.min(cfg.n_ctx)` + `[0.0f32; 512]` | 117, 941 | ✅ **已替换为 `cfg.n_ctx.min(max_context)` + `vec![0.0f32; max_ctx]`**（`--max-context` CLI 参数，默认 8192，见 [`docs/usage/hunyuan.md`](../usage/hunyuan.md)） |

**结论**：除 `embedding_scale` 外 llama trunk 已是 SIMD 化。`embedding_scale` 修复已落地 K2check 分支
（每个 token 节省约 1.3 µs @ n_embd=1536，对总推理时间影响 < 0.1%）。

剩余 per-row attention 在 autoregressive decode 时是 sequential（依赖前面 token 的 KV），
SIMD 不能跨 token 加速——这部分要看 [TODO-010](#todo-010-prefill-runtime-通用化避免每个模型重复实现-chunk-调度) batched prefill。

### LLama trunk matmul 真实瓶颈（per-token）

解码时 n_out=1，所有 matmul kernel 的内并行（按 n_out 切 rows）失效——线程利用率 12.5%（1/8）。
**这是 autoregressive decode 慢的真凶**，不是 SIMD 缺位。

修复路径见 TODO-010（batched prefill）+ 自动接受单 token decode 慢的现实（llama.cpp 同样慢）。

### Standard gemma3 trunk (`src/models/gemma3/trunk/forward.rs`) — DONE for 270M-it

`src/models/gemma3/` 现在服务 **BitNet 270M** (file_type=40) **和**
**standard gemma3-270m-it** (file_type=15, Q4_K_M mixed) — 两条 forward
path 共享同一个 `text_encode` 函数体，`cfg.is_bitnet` 在 7 个投影
（attn_q/k/v/output + ffn_gate/up/down）处分发：

- `is_bitnet=true`  → `bitlinear_projection(...)` (BitNet path，SIMD hot path)
- `is_bitnet=false` → `standard_projection(...)` (Q4_K/Q5_0/Q6K/Q8_0 matmul，
  Q8_0-quantized 激活 × mixed-quant 权重，跟 qwen3 trunk 同款)

新增 `Gemma3Config.sliding_window: usize` 字段（默认 0 = full causal），
`causal_self_attention` 在 mask `j ∈ [0, i + 1 - sliding_window)`。
Standard gemma3-270m-it 声明 `sliding_window=512`（hybrid local/global attn）。

`Gemma3LayerWeights` 同时存 `bitlinear: BitLinearSlot` 和
`wq/wk/.../w_down: Option<StdProjection>`（owned `Vec<u8>` + ggml type + shape）。
Forward 路径在调用 `standard_projection` 时按需构造 `Weight` kernel
（cheap; kernel 只是 byte buffer 的 view + 维度）。

`static_weight` (`src/models/gemma3/trunk/weights.rs`) 现支持 F16 (BitNet 270M)
和 Q8_0 (standard gemma3-270m-it，mixed-quant conversion) 两种 token
embedding。Q8_0 dequant 用 34 bytes / 32-element block layout
(2-byte F16 scale + 32 signed int8)。

`build_config` (`src/models/gemma3/embedding.rs`) 改：
- vocab 从 `tokenizer.ggml.tokens` array length 读（standard GGUF 没有
  `gemma3.vocab_size`；BitNet 仍用 `gemma3.vocab_size` fallback）。
- `gemma3.context_length` 改 unwrap_or(0)（standard GGUF 总是有，BitNet 也总有；fallback
  仅为防御）。
- `gemma3.pooling_type` 改 unwrap_or(1)（standard GGUF 不设，BitNet 设 1）。
- `gemma3.attention.sliding_window` 新字段。

`app/mod.rs::compute_embedding` / `run_embedding` dispatch 加 `"gemma3"` case
→ `crate::models::gemma3::compute_embedding` / `run_embedding`（之前默认
fall through 到 qwen3，不识别 arch）。`models::gemma3` 现在 pub mod。

`models::gemma3::trunk::BitLinearWeights` 引用从 `crate::ops::bitlinear` 改到
`crate::ops::bitnet`（旧的 `bitlinear/` 模块已不再 pub；commit e011536
之后一直未更新 gemma3 trunk 的 import，这是 e011536 的 holdout）。

**e2e** (`tests/gemma3_270m_it_e2e_embed.rs`) 5/5：
shape=640、finite、value range `[-300, 300]`、L2 norm `∈ (0.1, 1000)`、
byte-deterministic、longer prompt 32 tokens 仍 finite、cooking vs
software cosine sim < 0.99（IT 模型 + last-token pooling discrimination
较弱；0.99 threshold 是宽口径，只 catch 完全相同 embedding）。

**性能**：standard gemma3-270m-it Q4_K_M 单 token 4 线程 ~1.0 s；BitNet-270M
packed SIMD 路径 ~480 ms。两者 forward 时间在同一数量级 — Q4_K matmul
是 AVX2 + Q8_0-quantized activation，跟 SIMD int8 × int8 dot 在内存带宽上
类似。

**未做**（4B/12B/27B standard gemma3 的前置）：

1. KV cache + decode loop（生成模式；当前只有 embedding extraction = last-token）。
2. IT chat template（`tokenizer.chat_template` 已在 contract test 里锁定含
   `<start_of_turn>{role}
...<end_of_turn>
`，但 `run_shared_inference` 仍
   返回 error）。
3. **Bit-exact 对照 oracle**：本机没有 cmake/PyTorch/bitnet.cpp build；任何
   "对得上 llama.cpp b96806d --temp 0 --top-k 1 golden log" 的工作需 cmake
   工具链，目前不可达。Forward 通过有限 golden test 验证（shape / finite /
   range / determinism / discrimination）— 跟 BitNet-270M 的 e2e 套件同级别。

针对 gemma-3-270m-it 的 contract test (`tests/gemma3_270m_it_q4_k_m.rs`)
已 8/8：metadata (arch, file_type=15, dims)、sliding_window=512、
SPM tokenizer (`model=llama`, no merges, EOS=106)、mixed-quant tensor
inventory (109 F32 + 81 Q5_0 + 27 Q4K + 9 Q6K + 10 Q8_0 = 236 张量, no I2_S, no norm_in)。

历史：

1. `causal_self_attention` 加 sliding window mask（`gemma3.attention.sliding_window=512`，
   屏蔽 `|i - j| > sliding_window` 的 K/V）。
2. 在 `gemma3/trunk/weights.rs` 加非 BitLinear 路径：`attn_q/k/v/output` +
   `ffn_gate/up/down` 用 `Weight::from_quantized`（Q4_K/Q5_0/Q6K/Q8_0 混合，按张量名匹配），
   走 `matmul_q8_0_quantized_parallel_rows`（现有的 standard matmul，已在 qwen3 trunk 用过）。
3. `Gemma3Config::is_bitnet` field 保留作 dispatcher，但加一个
   `pub fn new_from_source(&self) -> ...` 的 standard gemma3 入口（`text_encode_v2` 或
   重命名）；`embedding.rs::compute_embedding` 走 `cfg.is_bitnet` 分发两个 path。
4. IT tokenizer：`tokenizer.chat_template`（含 `<start_of_turn>{role}\n…<end_of_turn>\n`）
   + EOS=106（不是 BitNet 的 EOS=1）已经在 contract test 锁定；`BPETokenizer` 已经能处理
   SPM `tokens + scores + token_type`（这是 BitNet-270M 复用过的），IT 模型跟 base 模型
   tokenizer layout 完全一致，理论上零增量工作量。
5. KV cache + decode loop（用于 IT generation 而非仅 embedding extraction）。

rough scope: ~400-500 LOC（取决于要不要 KV cache / generation），
与 `tests/gemma3_270m_it_q4_k_m.rs` 的 8 条 contract test + 端到端 forward parity test 配对
（参 llama.cpp `--temp 0 --top-k 1` greedy 输出做 32→1 字符串对齐；oracle 见 llama.cpp `b96806d`
在 `unsloth/gemma-3-270m-it-GGUF` 上的 golden log `main-0319c65`）。

---

### TODO-020: Vulkan SiLU 的 f32 次正规数缺陷 — ✅ 已修复，但饱和边界不可回退

#### 现象

`record_silu_mul` 一旦被写进同一 command buffer 的 dispatch 链（Z-Image DiT 的 FFN
合批），整幅渲染产出全 `-inf`：

```
Inference error: Non-finite Z-Image predicted flow: len=65536, nan=65536, -inf=65536
```

而同样的算子在**分开提交**时完全正确。历史上这个失败被归因为「descriptor set 与
pipeline 布局在跨 dispatch 复用时的状态」，并标注「根因未定位」——**那个归因是错的**。

#### 根因

`shaders/glsl/silu_mul.comp` 的 `exp_approx` 把 exp 输入 clamp 在 `±88.376`
（exp 的溢出点）。但 silu 的补偿算法需要 `1/denominator` 落在 f32 **正规数**范围：

```glsl
den = 1 + exp(-gate);
act = gate / den;
res = fma(-den, act, gate);     // 灾难性抵消，res 是残差
act = fma(res, 1/den, act);     // 用 1/den 修正
```

| clamp | `den` | `1/den` | 状态 |
|---|---|---|---|
| 88.376 | 2.406e38 | **4.157e-39** | **低于正规数下限 1.175e-38** → 修正项退化 |
| 80 | 5.541e34 | 1.805e-35 | 正规数 → 精确 |

`gate ≤ -88` 时修正项产生 NaN。Z-Image FFN 的 gate 实测 amax 到 962、
min 到 -197，所以必然踩中。

**为什么藏了这么久**：自检 `check_operator_chain` 用 `N_FF = 96` 覆盖这个 shader，
而真实 FFN 是 `3840 × 9728 = 37 324 800`——**38.9 万倍**，且小 fixture 的输入从未
接近边界。**这个算子在生产规模下从未被验证过**，任何模型在 GPU 上调用它都会中招
（`record_silu_mul` 是共享算子，不只 Z-Image 用）。

#### 修复

clamp 从 `±88.376` 改为 `±80`，让 `1/den` 保持正规数。新增
`silu_ffn_scale_probe`（`src/vulkan/ops.rs`）用 FFN 真实规模跑，断言零非有限，
并挂进 `run_qwen3_operator_check` 作为常规门禁。

修复前 `16 009 509 / 37 324 800` 非有限（43% 损坏），修复后为 0。

```bash
SILU_ONLY=1 ./target/release/examples/vk_ops_check   # 只跑这一项
```

#### ⚠️ 风险 1：与 CPU SiLU 不再逐位一致（已发生）

分两个区间，不是统一说法：

| 区间 | CPU | GPU（clamp=80）| 一致性 |
|---|---|---|---|
| `\|gate\| < 80`（绝大多数激活）| `x/(1+exp(-x))` | 同式，无 clamp | **逐位一致**，相对差 0 |
| `gate ≤ -88`（极少数）| `1+exp(103)` 溢出 f32 → `x/inf` = **-0** | 饱和在 `exp(80)` → **≈ -1.9e-33** | **绝对差 ~1e-33，相对差不成立** |

**CPU 在这个区间自己也是错的**（数学上 `silu(gate) → 0`，`-0` 是"意外对"），两边只是以
不同方式失效。1e-33 在 f32 里是噪声底，不会污染下游 matmul，但**任何拿 GPU 与 CPU
比对这个区间的测试必须用绝对容差**，用相对容差会误报。

> **2026-12-05 更正**：上表「CPU」一列写的是 aarch64（NEON）和各平台标量尾部 lane 的行为。
> x86 的 AVX2 向量 lane 把 exp clamp 在 ±88，`gate ≤ -88` 时落在 `gate · 6.05e-39`
> （`gate = -103` 时约 `-6.2e-37`），不是 `-0`。第一行在 x86 上也成立：Intel iGPU 与
> Lavapipe 上各 32 个 `|gate| < 80` 的 lane 与 x86 内核逐位相同。三方的饱和边界见顶部清单的
> 「AVX2 的 `exp_approx` clamp 与 shader 的 ±80 …」条目和 `src/ops/math/exp.rs` 的模块文档。

实测代价（全部来自边界区间）：Z-Image 512×512 与 CPU 路径的 PSNR 从
**33.34 dB 降到 31.52 dB**（mean|Δ| 2.81 → 3.61）。人眼核查差异不可见。

**若要两边数学同解**：对 `gate < -80` 直接返回 0（真值就是 0），`|gate| < 80` 的
精确路径不动，这样边界区变成逐位的 `-0`。**未做**——当前状态已足够，
且这是额外改动而非修 bug。

#### ⚠️ 风险 2：clamp 值不可随手调高

看到「88.376 是 exp 溢出点，调回去更精确」是很自然的直觉——**那正是这个 bug**。
`1/den` 必须是正规数，这是硬约束，不是保守取值。

#### ⚠️ 风险 3：任何模型在 GPU 上用 SiLU 都继承这个饱和

`record_silu_mul` 是共享算子。新增模型或新路径调用它时，**不能假设它与 CPU SiLU
等价**。代码注释（`silu_mul.comp` 的 PARITY NOTE）已写明。

#### 关联文件

- `shaders/glsl/silu_mul.comp` — `exp_approx` 的 clamp + SATURATION BOUNDARY 注释
- `src/vulkan/ops.rs` — `silu_ffn_scale_probe`（生产规模门禁）
- `src/models/diffusion/z_image/dit_gpu.rs` — `record_ffn`（FFN 合批，依赖本修复）
- `docs/usage/z-image.md` — 「FFN 合批的 `-inf`：已定位」记录排查全过程

---

### TODO-025: `dot_f16` 在 aarch64 上用 f16 累加 — ✅ 已改，`ggml-f16-dot-parity` 保留旧行为

新增 Cargo feature `ggml-f16-dot-parity`（默认关闭）：

| | 累加 | 指令 | 吞吐(n=4096) | 相对误差 |
|---|---|---|---|---|
| 默认 | **f32** | `FMLAL` | 31 GFLOP/s | **8.5e-08** |
| `--features ggml-f16-dot-parity` | f16 | `fmla .8h` | **122 GFLOP/s** | 2.3e-03 ~ 3.4e-03 |

**吞吐代价实测约 4 倍**，这台机器的 FP16 单元确实比 f32 宽。所以这不是免费的
正确性提升，而是一个需要按调用点分别权衡的取舍——feature 就是为此留的：
校验/参考路径用默认档，吞吐敏感的推理路径可以显式打开旧行为。

（测量用的是逐点测试，n=4096、2 万次迭代；FMLAL 档每 32 元素用 8 次 `.4h`
装载而非 4 次 `.8h`，装载指令是 2 倍，因此其中一部分差距可能来自装载而非
FMLAL 本身吞吐。）

#### 「保留 16 精度」不等于「保留 16 位累加」

现状把两件事捆在一起了，但它们可以分开：

- **f16 存储**：模型格式与 ggml 对齐的要求，**任何配置下都不变**，带宽与显存
  收益完全保留。
- **f16 累加**：实现细节，**不是对齐要求**。决定性证据是 x86 路径
  （`_mm256_cvtph_ps` + `_mm256_fmadd_ps`）**从来不**做 f16 累加。同一份 ggml
  语义，两个架构行为不一致，说明这从来不是「对齐 ggml」，而是各自挑了个实现，
  再被一个逐位测试冻住。把 `fmla .8h` 当作对齐的代价保留下来，等于主动接受一个
  和 x86、和 GPU shader 都不一致的数值行为，只因为它先被写下来了。

`FMLAL` 是 Armv8.2 里「f16 乘、f32 累加」的正规指令，与 `fmla .8h` 同属 FEAT_FP16，
**不引入新的架构要求**。

#### 顺带修好的：自检参考不再依赖 build flag

原先 `cpu_attention_scores` / `cpu_attention_values` / `check_attention_scores_match_cpu_reduction`
拿 `dot_f16` 当 oracle——也就是拿一个「快速实现」当标准答案。累加器宽度一旦变成
构建选项，**打开 flag 就会让检查自动变弱**，而且它问的本来就不是「shader 对不对」，
而是「两个有损实现会不会碰巧对上」。

现在统一改用 `reference_dot_f16`（f64 精确求和）。结果：

| 检查 | 改前 | 改后 |
|---|---|---|
| attention_score_reduction | 容差被迫放大到 2e-3（现收回 3e-5）| **max_rel 0.000e0** |
| attention_scores | 容差 3e-5，实测 6.6e-3 失败 | **max_rel 3.4e-07** |
| attention_values | — | **max_rel 0.000e0** |
| quantize_tie_even | 自 621c622 起一直红 | exact=true |

`vk_ops_check` 现在 **exit 0、25 个算子全过**（连跑多次稳定）。

#### 被推翻的 pinned 测试

以下测试原本钉死 ggml 的 f16 累加结果，现改为按 feature 钉两套值，并补上
**对 f64 参考的精度断言**（只钉 bit 只能证明可复现，证明不了正确）：

- `neon_f16_attention_dot_matches_ggml_four_accumulator_reduction`
  → 仅在 `ggml-f16-dot-parity` 下编译；新增
  `neon_f16_attention_dot_accumulates_in_f32`（默认档，对 f64 参考 rel < 1e-6）
- `f16_dot_dispatch_matches_platform_reduction_contract` → 两套值 + f64 精度断言
- `f16_kernel_matches_ggml_scaled_input_contract`、
  `f16_kernel_scaled_path_matches_ggml_f16_input_and_native_accumulation`
  → 两套值 + 新增 `assert_f32_accumulated` helper
- `z_image::vae::conv_f16_matches_pinned_ggml_im2col_dot_and_post_bias`
  → 两套值（该测试**只**钉了值未补 f64 断言；精度由上一层的 dot 级测试保证）

#### 回归

`cargo test --lib`：默认与 `ggml-f16-dot-parity` 两个配置均为
**1137 passed / 29 failed**，与父提交**完全一致**，零新增失败。

#### 端到端代价（512×512 8 步，Z-Image）

| 阶段 | 改动前 | 改动后 |
|---|---|---|
| CPU vae_decode | 11.6 s | **15.2 / 15.9 s（+34%）** |
| CPU denoise | 波动极大 | 无关（本就不走 `dot_f16`）|
| GPU 端到端 | 48.99 s | 48.59 s（不变）|

**VAE 的 +34% 是真实回退**，两次复测都稳定复现：VAE 的 f16 conv 走
`F16Kernel::forward_scaled` → `dot_f16`，正好落在 FMLAL 慢 4 倍的那一档。
GPU 端到端不受影响，因为 DiT 走 Q8_0 matmul。

同时 **GPU/CPU 一致性改善**：PSNR 32.21 → **33.50 dB**，mean|Δ| 3.01 → **2.87**。
CPU 侧少了一个 f16 累加的误差源，自然更靠近 GPU。

所以这一档的取舍是明确的：**CPU VAE 多花 34% 时间，换 CPU/GPU 差 1.3 dB**。
两次 CPU 渲染逐字节一致，结果可复现。

#### 尚未验证

- ASR（gemma4 / qwen3 mel encoder）与 MLX LoRA 的端到端数值未跑（缺模型）。
  这些是 `dot_f16` 的真实调用方，其中 ASR 的 mel encoder 可能落在算力敏感区，
  4 倍差距是否可接受需要实测决定。
- FMLAL 档的装载指令数是否为瓶颈（见上）。

### TODO-026: 测试套件在满负载下有 flaky，且 CI 根本不跑测试

#### 现象

同一个未改动的提交，重复跑全量 `cargo test --lib --features vulkan`，失败集合会变。
2026-10-13 在 `ZImage3`（`8297e19`）上实测三次：

| 轮次 | 相对首次基线多出的失败 |
|---|---|
| 1 | 无 |
| 2 | `models::dots::vocoder::q8_convolution_matches_scalar_layout_bias_stride_dilation_and_batch_tail` |
| 3 | `models::qwen3::trunk::qwen3_cpu_prefill_matches_batch_one_at_chunk_boundaries` |

两个测试**单独跑时 13/13 全过**（改动前后各 8 次与 5 次），只有全量并行时才偶发。
已确认至少这两个，**完整 flaky 集合尚未枚举**。

#### 为什么这条比看起来严重

全量回归目前只能给出「与基线比对」这种相对结论，而这个基线本身在漂。于是：

- 任何一次单轮全量回归的结论都不可靠 —— 改坏了分不清是真回归还是 flaky，没坏也可能是 flaky 抵消了真回归
- 已经在实践中造成误判：本次差点把 `--features vulkan` 的结果（1220 passed / 39 failed）
  去比**不带** vulkan 的基线（1137 / 29），把 10 个正常差异当成回归；之后又差点把
  `qwen3_cpu_prefill` 的偶发失败归到自己的改动上，实际它在基线上同样会飘
- 新增测试的通过率也不可信：`silu_probe_uses_the_production_ffn_width` 这类断言，
  理论上「一次通过」不构成证据

#### 为什么一直没被发现

`.github/workflows/ci.yml` 只有两个 job：`fmt`（`cargo fmt --check`）和
`vulkan`（shader 校验 + `cargo check` 若干 target）。**没有任何 job 跑测试。**
所以这类问题只能靠本地人工回归撞上，而人工回归恰恰是最容易漏判的场景。

#### 推测成因（未验证）

两者都涉及线程池与分块边界：一个是 `ComputePool` 下的分块量化卷积，一个是
chunk 边界的 prefill。满负载时线程调度/分块顺序变化可能触发只在特定顺序下
才成立的假设。需要看代码确认，暂不下结论。

#### 待办

1. **枚举 flaky 集合**：对全量套件连续跑 N 轮（如 10），统计每个测试的失败频次，
   产出「偶发失败」名单
2. **定位根因**：逐个看名单上的测试是否依赖线程调度/分块顺序；能修则修
3. **暂时隔离**：修不了的先用 `#[ignore]` 或加显式注释说明已知偶发，
   并在名字/注释里写清触发条件，避免下一个人当回归查
4. **CI 补测试 job**：`cargo test --lib`（带/不带 `--features vulkan` 各一），
   失败重跑一次再判定——先把「有测试」这件事建立起来，重试策略随后再加
5. **方法论固化**：在 `docs/develop/OPTIMIZATION.md` 或本文档里写明
   **禁止用单轮全量回归做回归判定**，需要至少 3 轮且失败集合稳定才可下结论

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
没有继续猜下去——按前面 TODO-025 的教训，猜测式修复在这里已经失败过一次。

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

`f32/neon.rs` 自己写着：

> `TODO-005: once a CI target exposes aarch64, validate against the scalar reference`

而本仓库 CI（见 TODO-026）**没有任何 aarch64 runner**，所以这个 kernel 从未被验证过。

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

### TODO-029: BGE decoder embedding 路径的 logits 投影是死代码，且穿透读取内部 scratch

审 `codex/bge-embedding-gguf` 的 `bafc23c` 时发现。该提交把
`LlamaSession::forward_one_token` 的函数体抽成 `forward_input`，加了三个入口：

```rust
forward_one_token        → forward_input(token_id, None, None, /*project_logits*/ true)
forward_embedding        → forward_input(0, Some(emb), None, false)
forward_embedding_mrope  → forward_input(0, Some(emb), Some(mrope), false)
```

重构本身是对的（参数化优于复制三份），`mrope` 的 section 之和必须等于
`n_embd_head_k / 2` 这个校验也写对了。以下两点是「可以更好」，都不影响正确性。

#### 问题 1：`project_logits=false` 对 embedding 路径是死代码

`decoder_embedding.rs` 走的是 `session.prefill(&tokens, 1)`，而 `prefill` 是：

```rust
last_logits = self.forward_chunk(input, rows, base, is_last)?;
```

**不是** `forward_one_token`。`project_logits` 的实参是 `is_last`，即**最后一个 token
仍然会投影出完整 logits**（vocab 通常 32K–150K 宽），而 `decoder_embedding` 只要
`session.scratch.x`，这批 logits 算完直接丢弃。

新加的 `if project_logits { ... }` 包裹只对 `forward_one_token` 有意义，而那条路恒传
`true`。所以 embedding 场景省不下任何东西。

**要真正省掉**：需要让 `prefill` 的最后一个 chunk 也能传 `project_logits=false`，
即 `prefill` 增加一个「只要 hidden state」的入口。当前 API 表达不了这个意图。

**收益可量化**：每次 embedding 请求省一次 `n_embd × vocab` 的投影。0.6B 级模型
vocab 约 150K、n_embd 1024，即 1.5 亿次乘加，而 embedding 的实际计算量只有几层 decoder。

#### 问题 2：`decoder_embedding` 穿透读取 `session.scratch.x`

```rust
rms_norm_grouped(
    &session.scratch.x[..n_embd],   // 跨模块读 impl 的内部字段
    &session.weights.output_norm,
    ...
);
```

两处问题：

1. **封装**：`scratch` 是 `LlamaSession` 的内部状态，从 `decoder_embedding.rs` 直接
   穿透访问，读的是「forward 恰好停在某个中间态」的隐含约定。
2. **重复计算**：`forward_input` 内部已经算过 `rms_norm_grouped`（结果在 `normed`），
   embedding 侧又从 `scratch.x` 重算一遍同样的 norm。

**更干净的做法**：session 暴露一个 `last_hidden(&self) -> &[f32]`，
或者在 `forward_input` 尾部把 pooled 后的结果落到一个专门的字段。
既不用穿透 `scratch`，也不用重算 norm。

#### 与 TODO-028 的关系

`TODO-028` 记录了 f32 在 aarch64 上拿不到 SIMD 加速。
本条的「省掉 logits 投影」和它是同一个方向的两端：一个是**别做多余的计算**，
一个是**把要做的算快**。对 BGE 这类 embedding 负载，前者的收益可能更直接——
vocab 投影通常比 decoder 层本身更贵。

### TODO-030: Visualized BGE 的 embedding 构造复制了 `populate_embeddings`，且 CLS 位置是隐含假设

`bafc23c` 给 `bert_family` 加了视觉分支（`run_embedding_tokens_with_image`）。
核心重构是**对的**：`ec62356` 把 embedding LayerNorm 从 `populate_embeddings`
搬到 `forward_bert_layers` 开头，因为视觉路径要自己构造 `hidden`，而 LayerNorm 是
两条路共用的。搬完之后 text 与 visual 共享同一份 LayerNorm，并保留了
`bert.cpp:92` 的溯源。同一个提交里 `n_ctx_train` 的长度检查从 `token_ids.len()`
改成含图像行的 `n_tokens`，也是必要修正 —— 原来只查文本 token 数，加了图像会漏检。

以下两点是维护隐患，不影响当前正确性。

#### 问题 1：embedding 构造有两份实现

`populate_embeddings`（text）与 visual 分支的内联代码，各自实现了一遍
「token embedding + segment + position」：

```rust
// visual 分支内联手写
embedding_lookup(weights.token_embd, *id, h, weights.token_embd_ggml_type, row);
for j in 0..h {
    row[j] += segment.as_ref().map(|s| s[j]).unwrap_or(0.0);
    row[j] += position[t * h + j];
}
```

风险不在于现在会算错，而在于**改了一处另一处不会跟着变，而且不会有编译错误**。
不同 BGE 变体的 position/segment 规则未必相同（图像 token 是否加 segment、
segment 是否只加给文本），这类差异正是最容易只改一边的。

**建议**：抽出一个共用 helper，visual 只额外传「哪些行是图像」：

```rust
fn populate_embeddings_with_overrides(
    cfg: &BertConfig,
    weights: &BertWeights<'_>,
    token_ids: &[u32],
    image: Option<&[f32]>,
    image_rows: usize,
    hidden: &mut [f32],
) -> Result<(), String>
```

#### 问题 2：token 位置映射依赖未被断言的 CLS 假设

```rust
for (i, id) in token_ids.iter().enumerate() {
    let t = if i == 0 { 0 } else { i + image_rows };
    ...
}
```

`i == 0` 的特殊处理隐含假设 **token 0 永远是 CLS**，但代码里没有任何地方检查。
布局本身自洽（图像占 `1..=image_rows`，文本从 `image_rows + 1` 起），可一旦某个
tokenizer 不加 CLS、或加了别的 prefix token，映射就会静默错位 —— 不报错，
embedding 全错，且这类错误通常要到检索结果变差时才被发现。

**建议**：显式校验 token 数与图像行数的对应关系，并把「token 0 是 CLS」写成
一条可读的断言或注释约定，而不是只靠 `if i == 0` 这个分支表达。

#### 一个正面观察

`position` 表的校验写得很严，值得保留：

```rust
if info.dims.len() != 2 || info.dims[0] != h as u64 || info.dims[1] < n_tokens as u64 {
    return Err("invalid Visualized BGE position table".into());
}
```

dims 数量、宽度、以及**行数是否覆盖 `n_tokens`** 三者都查了 —— 这正是
「不查就会静默越界」的地方。

### TODO-031: Qwen3 resident Vulkan decode 在 aarch64 上打不过 CPU，且默认根本不启用

排查「Qwen3 为什么没有 GPU 加速」时挖出三层问题，从表面到根因。

#### 1. 默认配置下 `--gpu` 是静默空操作（已修，a66705f）

Qwen3 唯一的 GPU 路径是常驻 Vulkan 解码器 `Qwen3VulkanSession`
（`src/vulkan/qwen3.rs`），它**要求 F16 KV**。而 CLI 默认是 F32
（`src/app/text/runtime.rs:50` 的 `defaults::KV_FORMAT = KvFormat::F32`），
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

#### 2. 即使显式 `--kv-cache f16`，GPU 也赢不了

在 aarch64 Vulkan 主机（int8 dot product: supported）上实测，
同一台机器、同一 prompt（220 词）、`--threads 8`、等待 load<3、
多次重复取中位数：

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
- **8B-Q8_0 的 GPU 运行峰值 RSS 约 18.7 GB**，超过 15 GiB 预算；
  一次性 CLI 同时持有 mmap 权重和显存副本是原因之一。

### TODO-032: Q4_K/Q5_K/Q6_K 在 GPU 上没有 DP4A kernel，8B Q4_K_M 比 CPU 慢 17.6 倍 — ✅ 已完成（2026-11-23）

接着 TODO-031 往下挖，发现 Q4_K 家族在 dense Vulkan 路径上缺少向量化 kernel，
这是 Q4_K_M 特别慢的**结构性**原因。

在 `src/vulkan/ops.rs` 的 operator 表里：

- **Q8_0** 有两个 kernel：
  - `Q8_MATMUL_GROUPED`，其 index 会被 `Q8_MATMUL_GROUPED_DP4A` 顶替
    （`force_dp4a && context.supports_integer_dot_product()`，约 1423 行）；
  - 外加 `Q8_MATMUL_TILED_DP4A`（`rows > 1` 时 `record_weight_matmul_rows`
    自动切到 `record_weight_matmul_tiled_rows`，约 1960 行）。
  两者都吃设备 int8 dot-product，8B Q8_0 生成能持平 CPU。

- **Q4_K / Q5_K / Q6_K** 只有**一个**标量 kernel（`q4_k_matmul.comp` 等，
  表项见约 392 行），既没有 dp4a 变体，也没有 tiled 变体。
  8B Q4_K_M 实测 prefill 0.4 t/s、生成 1.3 t/s，wall 45.8s，
  同机 CPU 2.6s —— **慢 17.6 倍**，是所有测过的组合里最差的。

`q4_k_matmul.comp` 主循环（每 block）：

```glsl
int value = int((group & 1u) == 0u ? packed & 15u : packed >> 4u);  // 解 4-bit nibble
int activation = q8(block * 256u + local);
partial[(local & 31u) >> 2u] += int(scale(slot, offset, group)) * activation * value;
```

单块累加值量级 = `scale(≤63) * activation(≤127) * value(≤15)`，
再在 8 个 lane 上求和，落到 int32。这种**块缩放的 int32 乘加不能直接套
Q8_0 的 dp4a 路径**（Q8_0 的量化把乘积压在 int8 内）。所以 Q4_K 想吃
DP4A，得写一个自己的「块缩放 + int32 提升」的 int8 dot kernel，或者
把激活缩放到能进 int8 的范围 —— 这是一个完整的 shader 项目，不适合随手做。

结论与 TODO-031 合并看：**GPU dense 路径目前只有 Q8_0 勉强可用（持平 CPU），
Q4_K 家族完全不能用（慢 17.6 倍）。** 在补出 Q4_K 的向量化 kernel 之前，
Q4_K 模型应该明确走 CPU，而不是靠一条经验阈值去猜。

**完成记录（2026-11-23）**：五个 shader（`q4_k_matmul.comp`、
`q4_k_matmul_cooperative.comp`、`q5_k_matmul.comp`、
`q5_k_matmul_cooperative.comp`、`q6_k_matmul.comp`）的权重读取全部重写为
u32 word 级向量化（寄存器内 nibble/字节提取，没有用 buffer 声明，SSBO
对齐风险为零），q5_k row 从每块 512 次字节载降到 44 个 word。AVX2
oracle 位级公式逐 lane 派生并保留（含 Q6_K 的 correction 错位复刻、
`hsum_ps` 树、浮点表达式顺序）。验证：`matmul_iq` 12-case 位级一致
（真实权重，含 151936 行 token_embd）、`q4_k_cooperative_matches_row_kernel`
两种 reduction 位级一致、`vk_ops_check --formats q4_k,q5_k,q6_k`
`max_abs=0`、全量 lib 测试与基线一致（1814/25 预存）。E2E（0.6B
UD-Q3_K_XL）：GPU 常驻生成 54.8 t/s vs CPU 62.3 t/s（17.6x 病理消除）；
`qwen3.rs` eligibility 黑名单删除，UD-Q3_K_XL / UD-Q2_K_XL（5×Q4K
attn_v）首次全常驻。已知边界：长 prompt（Q3_K_XL 约 >380 token）+ f16
KV 时 admission contract 会保守回退 CPU——这是预存的 GPU f16-KV
attention 数值发散（UD-IQ1_S 在 1400 token 同样触发，与本次 kernel 无关），
f32 KV 或短 prompt 全通过。

### TODO-033: Q4_K split-K GEMV 试过，行度不够；真正的瓶颈是单字节权重访问效率 — ✅ 已完成（2026-11-23，并入 TODO-032）

接着 TODO-032，真的去写了一个 rows==1 的 split-K GEMV（`q4_k_matmul.comp`
里新增分支：rows==1 时不让 64 个 lane 各领一个输出行，而是让 64 个 lane
合作同一个输出行，按 32 元素一个 scale/min 小组切 K，最后树形归约）。
256 元素的 Q4_K block 正好切成 8 个 32 元素组共享一个 scale 和一个 minimum，
所以 lane 之间不需要交换 scale，每个 lane 内部就能把该组的 dot 算完。

结果：

- **数值**：对真实权重（Qwen3-8B-Q4_K_M 的 blk.0.ffn_gate），
  GEMV 输出与已提交（对 CPU 位精确）的 batched 路径 **逐字节一致**。
- **性能**：rows=1 只从 2.33ms 降到 2.11ms（~10%），LFM2.5 MoE 端到端
  1.1 t/s → 1.2 t/s，**基本没动**。因此这个分支没有保留（回退了）。

**为什么并行度不是瓶颈。** 8B prefill 每次提交 GPU 等 188ms（vs 驱动
35µs），整趟 forward 对 8GB 权重只跑出 ~1.2 GB/s；而同卡 LM head
（rows=1、n_out 很大）能到 22 GB/s。差异在于**单次权重字节的访问效率**，
不是 lane 数：

```
Q4_K rows=1:  2.06 MB 权重，实测 2.11 ms  →  0.98 GB/s
理论下限:     若能到 25 GB/s，只需 0.08 ms   →  差 25 倍
```

根源在 shader 的 `weight_byte()` / `q8()`：一次取一个字节
（`w.data[index>>2] >> ((index&3)*8)` 再掩码），nibble 再逐个拆
（`packed & 15` / `packed >> 4`）。加多少 lane 都还是在做字节级提取。

**真正要做的**：把权重读取向量化——用 `uint4`/`int4` 一次搬 16 字节，
在寄存器里用位运算拆 nibble 和 scale，让一次内存事务服务 16 个元素。
这是重写 Q4_K 读取路径的量级，和 TODO-032 是同一个大工程，建议合并做。
在那之前：
- batched（rows>1）的 Q4_K 已经被 `7747f07` 的 shared-memory staging +
  scale 提取外提提速 2.3~2.6 倍（位精确）；
- rows=1 的 Q4_K（MoE decode、单 token）仍然只有 0.98 GB/s，
  继续走 `7750eeb` 的 CPU 门控。

**完成记录（2026-11-23）**：按本条诊断的方向（weight 读取向量化）与
TODO-032 合并实施——所有 Q4_K/Q5_K/Q6_K kernel 的 `weight_byte()`
逐字节提取已消灭，改为 u32 word 载 + 寄存器级提取（Q6_K 用两词滑窗
处理 210B 块的 mod4 错位）。单发 matvec 的 wall 现在被提交延迟主导
（~0.35ms），不再是 2.11ms 的字节级访问病理；0.98 GB/s 指标对应的
kernel 已不存在。位级对齐见 TODO-032 的完成记录。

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

### TODO-035: 补偿 exp 的价值只在 decoder 侧，DiT 侧已确认不值得

试过给 `softmax.comp` 加 `exact_exp` push 位、让 Z-Image DiT 走单精度 Horner
（`exp_cheap`），结论是**回退**：

- 性能几乎没赚：attention 相位只从 17.6 s 到 16.7–17.1 s（512，4 步）。同一个
  shader 里编进两套实现后，热循环里那个 select 把省下的算术吃掉了。
- 数值代价可测：DiT GPU 输出与同分支 CPU 参考的 PSNR 从 37.66 dB 降到 31.62 dB
  （mean|Δ| 1.76 → 2.47，256×256 八步 seed 42）。

所以 DiT 保留补偿版。剩下的开放问题是 decoder 侧：`exp_accurate` 的注释说
「1 ULP 的 exp 误差可能翻转 F16 概率平局」，而 `attention_values` 在两种模式下都会把
概率 `round_f16_rte` 之后才累加——补偿把 exp 做到 F32 最后一位，紧接着就被 F16
舍入吃掉了。要回答的是：**decoder 路径真正需要的是 exp 的精度，还是「舍入到 F16
之后不再变」这个性质**。如果只需要后者，把 exp 的误差压到远小于 F16 间隔（例如
1e-4 相对）就够了，补偿项可以砍掉一半。

复现数据与完整推导见 `docs/develop/ZIMAGE_OPTIMIZATION.md`。

### TODO-036: Qwen3-4B Q8_0 过不了 model contract，而 0.6B 与 8B 能过

**状态：已修复并验证**（2026-11-23 softmax 的 glibc expf 逐位转录 +
2026-11-27 rms_norm 的 CPU f64 求和顺序转录，4B/0.6B 全部合同通过）。

`test-unified3`（unified-compute）上用 `--gpu --kv-cache f16` 跑 Qwen3 的三个
Q8_0 尺寸，model contract（`src/models/qwen3/trunk/session.rs`，
abs 2e-3 + rel 2e-3）的结果**按尺寸分裂**：

| 模型 | contract | 实测（Generation t/s，同会话） |
|---|---|---|
| Qwen3-0.6B Q8_0 | 通过 | 25.6 / 25.7 / 26.6 |
| Qwen3-4B Q8_0 | **失败**：`model logit mismatch at 0: gpu=9.235686 cpu=9.315228 rel=0.008538938` | 走 CPU，10.6 / 11.6 t/s |
| Qwen3-8B Q8_0 | 通过 | 4.7 / 5.0 / 5.1 / 5.3 / 5.5 |

4B 的相对偏差 8.5e-3 是容差的 4.3 倍，于是整条 GPU 路径被拒并回退 CPU。
**同一个模型家族、同一种量化，只换尺寸就翻脸**，说明这不是「Q8 路径整体不精确」，
而是某个尺寸触发了特定形状的偏差（4B 的 hidden 2560 / 36 层与 8B 的 4096 / 36 层
在 n_in 上不整除某些 chunk 边界，是第一个该查的方向）。

补充两点，避免重复劳动：

- 这个失败**与 push constant 特化无关**：修复前后的 contract 数值逐位相同
  （gpu=9.235686 cpu=9.315228），greedy 输出也逐字相同。
- `main` 没有这道 contract 门，4B 直接跑 GPU，但只有 1.4 t/s generation，
  比 CPU 回退的 10.6 t/s 慢 7 倍——**门是合理的**，问题在于 4B 的 GPU 数值
  偏差太大而不是 GPU 太慢。

同时记录：unified 分支的 decoder 路径比 `main` 快 6 倍以上
（8B Q8_0 generation 5.1 t/s vs 0.8 t/s），这是该分支的目标，回归要盯住这条线。

**2026-11-23 新证据（来自 TODO-032 收尾时的 E2E）**：长 prompt + f16 KV 的
admission contract 失败是**可稳定复现、与权重量化格式无关**的——0.6B 上
三档量化（UD-IQ1_S / UD-Q2_K_XL / UD-Q3_K_XL）在长 prompt 下全部触发
`model logit mismatch`，误差随 prompt 长度近似线性增长：

| 模型（0.6B） | prompt 长度 | KV | contract | rel |
|---|---|---|---|---|
| UD-Q3_K_XL | ~700 tok | f16 | 失败 | 2.4e-2 |
| UD-Q3_K_XL | ~380 tok | f16 | 失败 | 1.2e-2 |
| UD-Q3_K_XL | ~120 tok | f16 | 通过 | - |
| UD-Q3_K_XL | ~700 tok | **f32** | **通过** | - |
| UD-Q2_K_XL | ~1400 tok | f16 | 失败 | 2.5e-2 |
| UD-IQ1_S（不含 Q4/5/6_K dense） | ~1400 tok | f16 | 失败 | 3.9e-3 |

UD-IQ1_S 在改动前就是全常驻合格模型，其 dense 投影不含 Q4_K/Q5_K/Q6_K，
**说明发散源不在 k-quant matmul，而在 GPU 的 f16-KV attention 计算路径**。
疑点落点：GPU 恒走 `AttentionMode::PreparedF16`（`src/vulkan/qwen3.rs:199`），
CPU 参考会话硬编码 `KvFormat::F16`（`src/models/qwen3/trunk/prefill.rs:367`），
`attention_dot_mode`（`src/vulkan/ops.rs:8044`）在 x86+AVX2+F16C 走模式 8，
另有 `ggml-f16-dot-parity` feature 分支——f16 dot 归约的舍入差随序列长度
复利，是第一假设。TODO-036 的 4B（hidden 2560/36 层）大概率是同一根因
在另一个形状上的放大。诊断工具已就绪：f32/f16-KV 对照、prompt 长度二分、
`vk_ops_check` 算子级对拍。

**2026-11-23 根因定位并修复（softmax 的 exp 精度差，不是 f16 dot）**：逐层
trace + 算子重放（`check_attention_replay_dumped`，`src/vulkan/ops.rs`，
`RMI_ATTENTION_REPLAY_DIR` 触发）把发散收敛到**单个 softmax 概率位翻转**：

- 层 22、chunk base=128、row 28、head 15、token 41：score−max 后的
  e^x（Decimal 80 位真值）落在 f32 中点下方 7.7e-5 ULP——正确舍入值是
  `0x3990aee9`（GPU `exp_accurate` 算的就是它），而 CPU 参考用的 glibc
  `expf` 有 0.502 ULP 误差、返回 `0x3990aeea`。两者差 1 ULP。
- 该概率 `exp × scale` 的 f32 积恰好落在 **F16 舍入中点**（`0x39348000`），
  RTE 下 GPU 翻到 `09a4`、CPU 翻到 `09a5`。这个 1-ULP 概率翻转经后续层
  复利成全部 123 处 attention 输出差异，直至 logit mismatch。
- 即：**GPU 的 `exp_accurate` 数学上是对的，但 contract 要求它逐位复现
  CPU 的 glibc `expf`**。上文「f16 dot 归约舍入差复利」的假设被证伪
  （scores 阶段 0 差异；f16 dot 逐位一致）。

修复：`shaders/glsl/glibc_expf.glsl`（从 `nemotron_h_ssm_libm.glsl` 提取的
glibc `e_expf` 精确转录，真 GLSL `double`，Python 对拍 glibc 0/200000 差异），
`softmax.comp` / `softmax_f32.comp` 的 `exp_accurate` 全部换成 `glibc_expf`；
`nemotron_h_ssm_libm.glsl` 改为 include 共享同一份转录（SPIR-V 指令流验证
逐位等价）。两个 softmax record 管线随之需要 `shaderFloat64`，按 Nemotron
SSM 的既有模式加了 pipeline 占位 + recorder 拒绝（不支持 f64 的设备会走
contract 失败 → CPU 回退，而不是 pipeline 创建整体失败）。

验证：重放四级全部 0 差异；381-token UD-Q3_K_XL 与 UD-Q2_K_XL 端到端
contract 通过（`[contract] KV bit-exact across all layers`）；lib 套件
1815 pass / 25 pre-existing fail（与基线同名集合）。

**2026-11-27 4B 剩余偏差收口（rms_norm 的 f32 归约 vs CPU 的 f64 累加）**：
softmax 修复后 4B Q8_0 仍失败（rel 0.0058），首发散收敛到 layer 0、row 2 的
q（qkv 链），行 0-1 逐位一致。两级证据把根因钉死：

- **q8 量化与 matmul 双双无罪**：新增 Q8_0 replay harness
  （`src/vulkan/matmul_iq.rs`，
  `q8_0_projection_replays_dumped_activations_bitwise`，
  `RMI_Q8_REPLAY_DIR`/`RMI_Q8_REPLAY_LAYER` 指向 t4b 的 CPU normed dump，
  真实 4B `blk.0.attn_q.weight` 权重）：GPU（片上量化 + grouped dp4a mode 8）
  与 CPU（`quantize_q8_0_into` + AVX2 kernel）在全部 381 行 × 4096 输出
  **逐位一致**。顺带证伪了 chunk 嫌疑：80 块 = 64+16 分块只是 staging，
  `acc[8]` 跨 chunk 顺序累加无重结合；avxvnni kernel 本就不在生产链
  （dispatch 文档：比 AVX2 慢 2.2-2.4×，故意的）。
- **根因在 rms_norm**：GPU 侧补了 `RmsNorm(Attn)` 后的 normed 快照
  （`dense.rs` + `TokenCommands::flush_in_place`；FFN norm 会覆盖同一 arena
  区域，attention-normed 只有两次 norm 之间可观测）：layer 0 normed 有 24% 值
  差 1 ULP——**GPU 的 64-lane f32 Kahan 树与 CPU `sum_sq_f32_avx2` 的
  f64 顺序累加是不同的求和**。多数 ULP 差被 q8 量化吸收（所以行 0-1 的 q
  仍逐位一致），row 2 越过一个量化 tie、翻转一个字节 → 整数点积变化 →
  rel 6e-4 随 36 层复利成 KV/logit mismatch。宽度 1024（0.6B）时两种求和
  恰好一致，所以 0.6B 全过——「4B 特有」的真相是宽度 2560 才暴露。

修复：`rms_norm.comp` 归约改为 lane 0 串行复刻 CPU AVX2 kernel 的精确顺序
（f32 平方 widen 到 double、每 8 元组 `((s0+s2)+(s1+s3))+((s4+s6)+(s5+s7))`、
组贡献顺序累加进单一 double acc、f64 除法后一次舍入到 f32、再加 eps）；
`shaderFloat64` gate（pipeline 占位 + recorder 拒绝）与 softmax 同模式；
`check_rms_norm_exact` 扩到 1024/2560 双宽度（4B 形状此前无覆盖）。

验证：4B Q8_0 `[contract] KV bit-exact across all layers` 且 logits 通过
（修复前 rel 0.0058）；layer 0 normed/q/x dump 全部 0 差异；0.6B
Q8_0 / UD-Q3_K_XL / UD-Q2_K_XL 合同保持通过；lib 套件 1829 pass /
21 pre-existing fail（新增 harness 无 env 时跳过）；`cargo fmt` 干净。
perf 代价：归约回到 lane 0 串行（64-lane 树曾是 perf 优化但破坏位对齐），
每行约 320 个 double 加法，相对层内 matmul 可忽略。

遗留更新：原「`q8_matvec` 5.96e-8 真实 kernel 差异」一项被 harness 证伪为
grouped-vs-scalar-oracle 的重结合差（生产 GPU mode 8 与生产 CPU AVX2 逐位
一致），从清单移除；另记 lib 测试进程**退出时**段错误（驱动 teardown 竞态，
约 1/5~2/8 概率）在基线与修复版同样出现（gdb 显示崩溃在驱动内部线程），
预存问题、与本次无关。其余遗留（attention_values/timestral 的 exp_accurate、
silu 尾部 exp_reference）不变。

TODO-036 收口前的两条待办（2026-11-27 记）：

1. **aarch64 GPU 盒未验证，且有结构性风险**：`rms_norm.comp` 转录的是
   x86 AVX2 kernel 的 f64 求和顺序；aarch64 的 CPU 生产归约是
   `sum_sq_f32_neon`（16 元素批的 f64 FMA 累加，注释声称与标量顺序
   逐位一致）。若 NEON 顺序 ≠ AVX2 顺序，两架构的 CPU 参考本身就是
   不同的求和——同宽 2560 的 ULP 漂移会在那台机器（test-unified3，
   原报告 4B 失败的盒子）重现。需要在其上跑一次 4B Q8_0 合同确认；
   若失败，修法是把两侧 CPU 归约统一成同一种顺序（或 shader 按
   架构特化，前者更可取）。
2. **perf 未复测**：归约换回 lane 0 串行（64-lane 树曾是 perf 优化，
   但破坏位对齐）。每行约 320 个 double 加法，理论相对层内 matmul
   可忽略，但 4B 的 generation t/s 前后对比没有实测。顺带可复核
   0.6B 的数字没回退。

### TODO-036 的 aarch64 结论（2026-11-30 在 aarch64 实测）

上面两条待办都已收口，结论与作者的预期**不完全一致**，逐条更正。

**（1）合同在 aarch64 上确实会失败，转录确实修好了它** —— main（`5214caef`）
在本机跑 Qwen3-4B Q8_0（`--gpu --kv-cache f16`）时**两条合同都失败**：

- `model logit mismatch at 0: gpu=8.6251 cpu=8.500559 abs=0.12454128
  rel=0.014650952`（容差 abs 2e-3 + rel 2e-3）
- `model KV mismatch at layer 0 K index 2049: gpu=16737 cpu=16736`

转录后的分支两条都过，输出 `The capital of France is **Paris**`。所以作者
担心的「ULP 漂移会在那台机器重现」**成立**，而这个修法有效。

**但「两侧 CPU 归约是同一个求和」在 aarch64 上原本并不成立**：
`sum_sq_f32_neon`（16 元素批 → 8 条 f64 lane 累加 → 末尾横向归约）与
shader 转录的 AVX2 顺序（每 8 元组一棵树 → 组贡献顺序累进单一 acc）不是
同一个求和。实测（每宽度 20 000 行 × 三种数据分布）：

| 宽度 | f64 和不同的行 | 最大 f64 ULP | f32 `mean_sq` 翻转 | normed 输出不同的元素 |
|---|---|---|---|---|
| 1024（0.6B） | 661（3.31%） | 2 | **0** | **0** |
| 2560（4B） | 3 077（15.38%） | 3 | **0** | **0** |
| 4096（8B） | 5 117（25.59%） | 3 | **0** | **0** |

用 massive activation 形状（少数维度大很多，LLM 里真实存在）时更极端：
67% / 82% / 90% 的行不同，最大 17 ULP。

**这个差不会传导**：唯一的耦合点是 `mean_sq = (sum/n) as f32` 的 f32 舍入，
6 万行（三种分布 × 三个宽度 × 20 000 行）实测**零翻转**，最终 normed 输出
逐元素相同 —— 这正是转录后 ARM 合同能过的原因。但那是概率（f64 相对差
~3e-16 vs f32 粒度 6e-8 ⇒ 每行 ~5e-9），不是保证。

**已修（把统计成立变成结构成立）**：`sum_sq_f32` 现在在 AVX2 / NEON / 标量
fallback 三条路径上是**同一个顺序**（`sum_sq_f32_reference_order`，
`src/ops/dot.rs`），NEON 内核照抄 shader 的每 8 元组树。于是 GPU 与 CPU 的
`mean_sq` 是**同一个 f64**，位对齐不再依赖 f32 舍入吸收。附带收益：NEON 的
累加链从 n/4 缩到 n/8，微基准（宽度 1024 / 2560 / 4096）**快 34% / 40% /
41%**（77.2 vs 117.7、189.1 vs 315.4、301.4 vs 514.9 ns/行）。

**顺带发现一处「验证空测」并修掉**：`check_rms_norm_exact` 原来的输入幅度
只有 [0.5, 1.5)，f64 的和可精确表示 ⇒ 任何归约顺序都给出同一个结果，那条
「GPU 与 CPU 逐位一致」**根本没测顺序**（aarch64 上通过与顺序无关）。已换成
跨 ~21 个 binade 的幅度分布（116/129 与 121/129 行的 f64 和对顺序敏感）并
加敏感度自检。**但要注意这条 GPU 探针在原理上仍不是顺序守卫**：可观测量
是 normed 输出，f64 的顺序差在 `mean_sq` 的 f32 舍入处被吸收。顺序的守卫
放在 CPU 侧：`ops::matmul_tests::sum_sq_f32_matches_the_shared_reduction_order`
（把旧 NEON 顺序换回去它会失败，已实测）。

**（2）perf 不是「可忽略」，是 20–25%** —— aarch64，`--gpu --kv-cache
f16`，greedy 64 token，generation t/s 中位数：

| 变体 | rms_norm | softmax | 0.6B Q8_0 | 4B Q8_0 |
|---|---|---|---|---|
| main `5214caef` | 64-lane Kahan 树 | main | **78.9** | **20.3** |
| 分支（lane 0 串行） | 分支 | 分支 | **59.3** | **16.2** |
| 变体 A | **main** | 分支 | **78.2** | — |
| 变体 B | 分支 | **main** | **58.8** | — |

（main 的 4B 需要一个**只用于测量**的构建关掉合同检查才能留在 GPU 路径上；
它本身两条合同都失败，跑的是 CPU 回退路径，数字不可直接比。）

⇒ 代价 **100% 来自 `rms_norm.comp` 的 lane 0 串行归约**：变体 A 换回 main
的 rms_norm 就回到 78.2 t/s，变体 B 换回 main 的 softmax 仍是 58.8 t/s。
softmax 的 glibc expf 转录只占 0.9%（78.2 vs 78.9）。作者的「每行约 320 个
double 加法，理论相对层内 matmul 可忽略」判断**不成立**：代价不是加法次数，
而是**整行归约被压到单个 lane**（64 个 lane 里 63 个空转，行读不合并）。

**已修（两阶段，顺序不变）**：phase 1 让 64 个 lane 并行算各组的树（读合并，
表达式与串行版逐字相同）并把 f64 的组值放进 shared memory；phase 2 只让
lane 0 按 CPU 的顺序把组值累进单一 acc —— 唯一必须串行的是每 8 元素一次
的加法。结果与串行版**逐位相同**（`operator=rms_norm exact_bits=true`，在
顺序敏感数据上），而 0.6B 回到 **76.7 t/s**、4B 回到 **19.9 t/s**
（分别收回 95% / 97%）。宽度超过 `MAX_GROUPS * 8`（>4096 元素）的行退回
串行路径。

**（3）顺带发现 main 上一个与架构无关的真 bug（已修）**：`#281` 往
`OPERATOR_SHADERS` 里插了两个 DP4A shader（索引 85 / 86），但没把
`WEIGHT_ONLY_MATMUL`（85）与 `CACHED_ATTENTION`（86）后移 ⇒ **weight-only
linear 路径与 cached-attention 路径在任何设备上都会拿错 SPIR-V**（跑的是
Q4_K / Q5_K tiled DP4A 的 kernel）。守卫测试
`vulkan::ops::tests::operator_indices_match_shader_modules` 能抓到，但它
需要 Vulkan 设备，CI 无 GPU 时不跑 ⇒ #281 的 CI 是绿的。已修（常量改 87 /
88，守卫测试表补上两个新 shader）。

### TODO-036 的合同模型改写与双档位（2026-11-30，分几个小 PR 合入）

上面三条结论是**数值**层面的（谁和谁逐位一致、快多少）。这一节改的是**制度**
层面：合同原来拿「是否逐位一致」当可用性门，把「舍入漂移」翻译成「GPU 整条
路径作废」；而对齐档与快速档的关系也从来不是二选一 —— 两条路都该支持，档位
该在加模型时就定下来，不该由运行时评估。

对应的改动分在几个小 PR 里（CPU 归约顺序统一 / 对齐档 shader 与档位机制 /
Qwen3 声明对齐档 / 合同模型改写），本节是它们的记录。

#### （4）不对齐不会崩溃，是静默漂移 —— 所以合同不该是可用性门

main 的 f32 归约树（x86 的 64-lane Kahan 树）在 Qwen3-4B Q8_0 上的实测形态：

| 量 | 值 |
|---|---|
| logits relative L2 | **2.608e-2** |
| logits max_abs | 0.629 |
| 超出逐元素容差（abs 2e-3 + rel 2e-3）的元素 | **139651 / 151936（92%）** |
| KV（layer 0 K） | 差 1 个 f16 单位 |
| 输出 | `The capital of France is **Paris**` —— 正确，没有崩溃、没有乱码、没有 NaN |

⇒ 失败形态是「**数值不同**」，不是崩溃。后果是 greedy token 在某些输入/某些
步上可能与 CPU 参考分叉（本次 16 步 decode 探针里没有分叉）。

而旧合同的判据是「逐元素 abs 2e-3 + rel 2e-3」+「KV 逐位」+「greedy token 逐
token 相同」：前两条量的是「有没有逐位一致」，不是「算得对不对」。把它当可用
性门，等于把 2.6e-2 的 L2 翻译成「整条 GPU 路径作废」—— 这正是 TODO-036 之
前 4B 在 x86 上丢掉设备路径的原因。

**改法：两层，各管各的。**

| 层 | 判据 | 作用 | 在哪跑 |
|---|---|---|---|
| **对齐层** | 逐元素 abs 2e-3 + rel 2e-3 | **只报告、不拦**（`report_alignment`）：偏离多少、相对 L2 多少 | 合同里（opt-in） |
| **质量门** | logits 与 KV 的 **relative L2 ≤ 0.05** + greedy token 逐 token 相同（16 步） | 拦「算错了」，放行「舍入漂移」 | 合同里（opt-in） |

0.05 这个量纲不是新发明的：仓库的 oracle 对照早就在用「greedy token 逐 token
相同 + relative L2 ≤ 0.03（`tools/oracle/intern_decision`）/ ≤ 0.05
（`tools/oracle/physbrain`）」。⇒ 合同从「另一套、更严的判据」收敛回**仓库既有
的惯例**。

余量（本机实测，Qwen3 Q8_0，151 936 个 logits）：

| 状态 | logits relative L2 | KV relative L2 | 逐元素超容差 |
|---|---|---|---|
| 对齐档（f64 转录，CPU 与 GPU 同一顺序） | **0**（逐位一致） | **0** | 0 |
| 快速档（f32 树），**0.6B**（宽 1024） | **0**（逐位一致） | **0** | 0 |
| 快速档（f32 树），**4B**（宽 2560） | 1.33e-2 ~ **2.61e-2** | 8.97e-3 ~ **1.30e-2** | 139651/151936（92%） |
| 算错了（kernel 绑错、数值垃圾） | **1.206e+00**（见下） | O(1) | ~100% |

「算错了」那一档的实测口径：同一个模型、同一段代码，两个**不同提示**的 CPU
参考 logits 之间的 relative L2 —— 那是「两边算的根本不是一回事」的量级
（两个结果各自都对，但毫不相干）：实测 **1.206e+00**。0.05 落在「已知的次优
实现」之上约 2× 余量、在「算错了」之下留 **24×** 的余量。

**运行时代价为零**：合同要跑一次完整的 CPU 参考 prefill（外加 16 步 CPU
decode），代价是首次 prefill 慢一个数量级 —— 4B Q8_0 实测 prompt **7.6 t/s
vs 191.3 t/s**（25×），0.6B 是 25.0 vs 638.3 t/s。所以合同改成 **opt-in**
（`RMI_MODEL_CONTRACT=1` 才跑），默认一次都不跑。对齐由 CI 的算子探针
（`vulkan::ops::tests::rms_norm_agrees_with_the_cpu_on_the_device`）与 CPU 侧
的顺序守卫（`ops::matmul_tests::sum_sq_f32_matches_the_shared_reduction_order`）
守住，不靠运行时。

**合同失败时的处理也改了**：auto 模式下失败回退 CPU（挡住一条没验证过的设备路
径），显式 `--compute vulkan` 下**只告警、继续用 GPU** —— 用户明确要了 GPU，
合同失败不该把它变成硬错误。

#### （5）双档位：对齐档（f64）+ 快速档（f32），档位静态确定

两条档位都实现、都能跑：

| 档位 | shader | 需要 `shaderFloat64` | 与 CPU 参考 |
|---|---|---|---|
| **对齐档 `Exact`** | `rms_norm.comp` / `softmax.comp` / `softmax_f32.comp`（转录 CPU 的 F64 顺序） | 是 | 逐位一致 |
| **快速档 `Fast`** | `rms_norm_fast.comp` / `softmax_fast.comp` / `softmax_f32_fast.comp`（main 的 F32 树 + 近似 `exp_accurate`） | 否 | 末位不同（见上表） |

档位**静态**确定，不在运行时评估：

1. **模型声明**：加模型时就写死（Qwen3 声明 `Exact` ——
   `QWEN3_GPU_PRECISION`，`src/models/qwen3/trunk/session.rs`）。CPU 参考用
   F64 累加器（`sum_sq_f32_reference_order`），对齐档转录的正是这个顺序。
2. **设备能力**：`GpuPrecision::resolve(declared, shader_float64)` 一次解析 ——
   设备支持 `shaderFloat64` 就用声明的档位，不支持就回落到快速档。这是**能力
   检查**，不是测量。
3. **不评估**：运行时不会为了「哪个快」改主意。要换档位就改声明（或用下面的
   显式覆盖）。

`RMI_GPU_PRECISION=exact|fast` 可以把档位钉死（诊断与 A/B 测量用），性质与
仓库已有的 `RUST_GPU_DP4A=0` 一样：**显式配置，不是运行时评估**。

性能代价（本机 aarch64，`--gpu --kv-cache f16`，greedy 64 token，两档**交错**
测量取 generation t/s 中位数 —— 顺序式测量会被页缓存与频率漂移污染）：

| 模型 | 对齐档 | 快速档 | 快速/对齐 |
|---|---|---|---|
| Qwen3-0.6B Q8_0 | **76.7** | 77.4 | 1.009 |
| Qwen3-4B Q8_0 | **19.9** | 20.2 | 1.013 |

⇒ 在这台设备上，对齐档只比快速档慢约 **1%**（作者最初那版 lane 0 串行归约是
-25%，两阶段归约收回 95%/97% 后就是这个数）。设备上没有硬件 F64 时差距会拉
大，那时快速档就是那条能跑的路。

#### （6）auto 模式屏蔽未验证的档位，显式 `--compute vulkan` 才走

「支持了 CPU 和 GPU」不等于「auto 模式必须把所有 GPU 路径都打开」。本分支按
这个原则处理**快速档**：

* **auto**（默认）：设备没有 `shaderFloat64` ⇒ 对齐档跑不了，快速档对 Qwen3
  **没有被验证过**（上表 4B 的 2.61e-2）⇒ GPU 路径不启用，留在 CPU。
* **显式 `--compute vulkan`**：用户明确要 GPU ⇒ 启用快速档，并把偏差说清楚
  （`[GPU] Qwen3 Vulkan: ... using the fast (F32) tier instead`）。

这与合同失败时的处理是同一条原则：**auto 挡未验证的路径，显式模式不挡。**

**本机（CPU 很快的 aarch64）上「回退 CPU」不是损失**：

| 模型 | GPU 路径（对齐档） | CPU 路径 |
|---|---|---|
| Qwen3-0.6B Q8_0 | 76.8 t/s | **126.9 t/s**（快 1.65×） |
| Qwen3-4B Q8_0 | 19.8 t/s | 21.3 t/s（略快） |

⇒ 合同门与 auto 屏蔽在**这台机器**上都不是可用性损失（0.6B 的 CPU 路径反而
快 1.66×）；在桌面独显机上同一个门就是 5–10× 的损失，所以「显式模式不挡」
这一条是必要的。

### TODO-037: `--threads` 等于核数时 CPU 吞吐塌 29 倍

Qwen3-0.6B Q8_0，20 核 aarch64，greedy，64 token：

| `--threads` | prefill t/s | generation t/s |
|---|---|---|
| 12 | 280–335 | 82.8–88.4 |
| 16 | 303–347 | 67.5–97.2 |
| 17 | 281 | 52.2 |
| 18 | 295 | 69.3 |
| 19 | 312 | 69.0 |
| **20** | **46–48** | **2.4** |

悬崖正好落在 `threads == nproc`，可复现 3/3，且不是偶发：20 线程的 prefill 也只有
1/6。默认线程数是 8，所以平时碰不到，只有显式 `--threads $(nproc)` 才会踩到。

机制（`src/core/thread_pool.rs`）：`ComputePool::new(n)` 起 `n - 1` 个 worker，
调用线程也参与，总参与者 = n。worker 在空闲时是 `spin_loop()` 忙等（CPU 模式，
GPU 模式才 yield），而 `compute()` 的收尾是「自旋等 `n_complete == n_threads`」。
在 20 核机器上再叠一个别的租户进程占着核，参与者一多，barrier 就开始等调度器，
一个 token 被放大到 0.4 s。

**已修**（`src/core/thread_pool.rs`）：等待循环与空闲 worker 都不再硬自旋。

1. 新增 `wait_while`：先自旋 `WAIT_SPINS` 次（覆盖一次 hand-off 的微秒级窗口），
   之后改成 `yield_now()`。原来的 `spin_loop()` 无限自旋会让每个参与者一直处于
   runnable 状态。
2. 空闲 worker 同样改成「有界自旋 + `yield_now()`」。这条更关键：
   `compute_with_chunks` 每次调用都新起 `n_threads - 1` 个线程，20 线程时进程里
   同时有 42 个线程挤在 20 核上，而常驻 worker 的热自旋正好在抢这些线程要用的核。
3. `cargo test --lib core::thread_pool` 的两个用例覆盖了 Drop 与 chunk 语义
   （`single_thread_pool_drops_without_spinning`、`chunks_begin_at_zero_and_execute_exactly_once`）。

修完的效果（Qwen3-0.6B Q8_0，`--threads 20`，同会话交替）：

| | generation t/s |
|---|---|
| 修复前 | 2.5 / 2.4 / 2.9 |
| 修复后 | 65.1 / 53.8 / 41.4 |

**20×**。顺带：`--threads 8` 的 CPU 生成从 41–56 t/s 到 83 t/s，
Z-Image 的 **CPU** 路径 denoise 从 139.7 s 降到 126.4 s（−9.5%），GPU 路径不变
（block profile 20.0 s vs 19.5 s，输出逐字节相同）。

没做的：把 worker 数夹到 `min(requested, nproc - 1)`。修完等待逻辑后
`--threads 20` 已经不再塌，这条就没有必要了——但默认线程数仍是 8，
因为 12–20 线程在 0.6B 上没有稳定收益。

顺带记一条同源结论：**Qwen3 的 GPU 常驻解码在这台机器上全面输给 CPU**
（0.6B：CPU 67–97 t/s vs GPU 26 t/s；8B：CPU 12.6–13.5 t/s vs GPU 5.1 t/s），
原因与 TODO-031 一致，只是这次把尺寸补全了。GPU 真正赢的是高算术强度的大矩阵
（Z-Image DiT 权重 1.3 GB/层、rows 数百），而 decode 是 rows=1 的 GEMV——正是
`docs/usage/z-image.md` 里点名会误导的那类形状。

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
   可以用首 token 的实测延迟对比 CPU 基线，落后就回退——现在只有「logit 逐位一致」
   的 contract 门，没有「谁更快」的门。
2. **把 setup 成本算进去**。host→device 上传实测只有 5–9 GB/s（PCIe 路径在这台
   统一内存机器上不快），8B 的 7.5 GB 权重上传就要 1 s 起步；一次性的 CLI 短跑
   永远摊不平，serving 才能。策略需要知道预期 token 数。
3. **contract 门先修**。4B 现在直接被拒（TODO-036），在数值对齐修好之前，
   任何尺寸相关的策略表都是空谈。

顺带记一条实测的坑：这台机器上任何「GPU 更快/更慢」的结论都必须附带
**当次测量的 GPU 利用率**，否则数据没有可比性——TODO-036/037/038 里的数字都受此影响。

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
不是 bug 的证据；要判对错得用同权重的 llama.cpp 参照（TODO-036 的 4B contract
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

### TODO-043: 对拍生成文本必须显式 `--temp 0`（默认是 0.6 采样）

排查 BF16/F32 Prepared 新路径的干扰面时（2026-10-22），前两批实验全部作废，
原因就是这个：CLI 的默认温度是 **0.6**（`src/app/cli/validate.rs:321`），
所以不带 `--temp 0` 的「同 seed 两次对比」其实是在比较两次独立采样。

它产生的假象很有说服力：同一二进制、同一 prompt，CPU 连续两次结果不同，
其中一次把澳大利亚首都答成 Melbourne（错误答案），一次答成 Canberra；
统计「与 CPU 参考的最长公共前缀」也随之变成噪声。补上 `--temp 0` 之后
CPU 侧逐位可复现（同 1 和 8 线程都一致），所有差异才变得可解释。

顺带记第二个坑：选测试对象时必须先静态确认它**真的走到被改的代码路径**。
Qwen3-0.6B-BF16 看起来是最干净的受害者（197 个纯 BF16 二维权重），实际上它
用 `with_bf16_input` 构造 kernel，mode 落在 `RoundedBf16`，根本不进新分支，
于是「输出一致」只证明了没变化。`dump_dispatch_log` 只在测试里调用，CLI 读不到，
只能从 `rounds_bf16_input()` 的来源反推哪些模型会命中。

排查结论：主力文本模型（Qwen3 / Qwen3.5 / Edge0 / ERNIE）全部不命中，
Z-Image 代码零改动且 3/3 逐位复现基线 md5，含 110 个 F32 二维权重的
occamy-1.0 在 `--temp 0` 下 GPU 与 CPU 逐位一致。尚未实测的是少数多模态
projector（LongCat）与几个 MoE gate。ZDTaichu5 mmproj 已在本分支按 CPU 数值
对齐（见上面的 ZDT 条目），但 GPU 路径仍在其覆盖范围内。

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

对照：同一台机器上 ERNIE-Image 的设备路径（[TODO-073](#todo-073-ernie-image-的设备路径k-quant-慢q8_0-快-28-倍)）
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

**现状**：`src/models/lfm3/trunk/session.rs:102-127` 把每层的 `w_gate/w_up/w_down`、
`wq/wk/wv/wo/attn_gate`（attention 层）或 `shortconv_in/shortconv_out`（shortconv 层）
加上最后的 `model.output` 注册成 `LinearBinding`，这就是 GPU 上的全部负载。诊断行
`LFM3 projections: requested=Auto backend=Vulkan; attention/shortconv/KV=Cpu` 描述得准确：
**GPU 只做线性投影，attention / shortconv / KV cache 全在 host。**

仍在 CPU 上的算子与仓库现成 shader 的对应关系：

| 算子 | 次数 | 仓库里有没有现成 shader |
| --- | --- | --- |
| RMSNorm（attn/q/k/ffn/post_*/out_norm） | ~5/层 | ✅ `shaders/glsl/rms_norm.comp` |
| q_norm+k_norm+RoPE（双 freq_base 1e6 / 1e4） | 1/层 | ✅ `shaders/glsl/qk_norm_rope.comp`（freq_base 走系数缓冲，`fill_rope_neox` 已有） |
| SwiGLU（silu*up） | 1/层 | ✅ `shaders/glsl/silu_mul.comp` |
| 残差加 | 2/层 | ✅ `shaders/glsl/add.comp` |
| softmax | 1/层 | ✅ `shaders/glsl/softmax.comp` |
| KV 写入 + F32/F16 转换 | 1/层 | ✅ `shaders/glsl/kv_write.comp` |
| attention（full + **SWA**） | 1/层 | ⚠️ 有 `attention_online/scores/values`，但**整个 `shaders/glsl/` 里没有任何支持滑窗的 shader**；LFM3 有 5 个 SWA 层（layer 4/8/12/16/20） |
| head gate（sigmoid） | 1/层 | ❌ **没有 sigmoid shader**；`silu_mul.comp` 有 `exp_mode` 字段可改 |
| shortconv（`l_cache=7` + b/c 三路门控） | 1/层 | ❌ LFM3 特有结构；`qwen35_recurrent_conv.comp` 的布局不同 |

**但"算子没上 GPU"不是主要矛盾。** LFM3 每 token 的投影工作量与本机实测：

- 配置：24 层，d=2048，16 head × 128，n_ff=7680，vocab=128000，11 个 attention 层 +
  13 个 shortconv 层，5 个 SWA 层，`lfm3.attention.head_count_kv` 为 0 的层即 shortconv 层。
- 每 token 投影 **1.728 G MAC = 3.46 GFLOP**（含 lm_head 2048×128000）。
- 本机 Q8_0 GEMM 实测 **80 GFLOPS**（`target/release-fast/micro-bench`，AVX2/FMA）→
  投影理论 **43.2 ms/token**。
- 实测 CPU 解码 **52.6 ms/token**（`--profile`：947.02 ms / 18 token）。

→ **投影占 CPU 解码约 82%，其余所有算子加起来约 18%。**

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

**下一步（建议顺序，仅当有独显可测时）**：

1. **滑窗 attention** —— 给 `attention_online.comp` 加 window 参数。影响 5/11 个
   attention 层，且 SWA 层是最吃 attention 的；这是唯一一处"必须新写"的 attention 逻辑。
2. **q/k norm + RoPE 合并** —— `qk_norm_rope.comp` 现成，push constant 已有
   `q_heads/k_heads/head_dim/norm_flags/eps`，只需喂两组 freq_base 的系数缓冲
   （`fill_rope_coefficients` / `fill_rope_neox` 已在 `src/vulkan/ops.rs`）。
3. **RMSNorm 融合进投影后处理** —— 照抄 `silu_mul.comp` 的 `exp_mode` 模式。
4. **head gate 的 sigmoid** —— 每层只有 16 个标量，最便宜，放哪儿都行。
5. **shortconv** —— 13 层 × 6144 × 7 tap，FLOPs 最小但结构最 bespoke，最后做。

**尚未验证**：以上任何一项都没有实机数据；本机只有集显，而集显上 GPU 路径本就不该
作为加速路径。需要一台有独立显存的机器重测，否则做了也证明不了收益。

**关联**：[TODO-038](#todo-038-cpugpu-自动分发应该按实测选后端而不是按模型大小)、
`docs/develop/SUPPORTED_MODELS.md` 的 LFM3 行（状态 `Verified`（CPU/Q8_0 运行）；
`Experimental`（Vulkan 投影））、`tools/oracle/lfm3/README.md` 的
「同一台机器上的 Auto/Vulkan 投影路径」一节。

---

### TODO-046: qwen3 的 CPU 与 Vulkan 输出差一个 token（arch 白名单里的模型也不对齐） — ✅ 已完成（2026-12-06，shaderFloat64 设备）

**现状**：`qwen3` 在 `ComputePolicy::has_complete_device_path()` 的 arch 白名单里
（`llama|qwen3|qwen35|qwen35moe|dory`），所以 `--compute vulkan` 一直放行，走的是
`Qwen3VulkanSession` 那条「整个解码驻留设备」的路径。

但同一条 prompt 下，**CPU 与 Vulkan 的 greedy 输出不一致**。本机（Qwen3-0.6B-Q8_0，
Intel 集显，`--kv-cache f16`）：

| 路径 | 输出 |
| --- | --- |
| CPU | `Hello! How can I assist you today? 😊`（11 token） |
| Vulkan | `Hello! How can I assist you today?`（9 token） |

差的是末尾那个 emoji token —— **典型的数值边界翻转**：两条路径的 logits 排序在
某一个 token 上几乎持平，谁赢取决于累加顺序与舍入。

**这不是「去掉白名单」那次改动引入的**：把改动 stash 掉、退回改动前的 HEAD 重编译，
同样的命令输出**完全相同**（同样少一个 emoji）。而且在 `--prompt hello` 这种单
token prompt 下差异更大（CPU 出英文、Vulkan 出韩文），说明**偏离不止在最后一步**。

**仓库里其实已经记过一次同样的事**：`docs/develop/UNIFIED_COMPUTE_VALIDATION.md`
写的是远程 AMD RADV NAVI31 上 `Qwen3-0.6B-Q8_0.gguf` 的**模型准入门禁在 token 0
就失败**（GPU `4.476106`、CPU `4.4538846`、abs `0.022221565`，门槛
`MODEL_LOGIT_ABS_TOLERANCE = 2e-3`）→ `--compute vulkan` 以此 exit 1。
**本机（Intel 集显）过得了 token 0 的门禁，却在后面对齐时翻了一个 token** ——
同一类数值偏离，两台机器上表现不同。

**JEV 也踩到同一件事**：qwen3 的 JEV 在 Vulkan 下被模型自己的契约门禁拦下
（`model logit mismatch at 0: gpu=5.6980243 cpu=3.4995377 abs=2.1984866`）→ HTTP 500；
而 llama-1B 的 JEV 在 Vulkan 下与 CPU **逐位相同**。**同一个 Vulkan 策略下，两个
白名单里的 arch 一个能过门禁、一个过不了** —— 又一次说明白名单不是能力证明。

**一个可能相关的实现细节**：`src/models/qwen3/trunk/prefill.rs:195` 的
`validate_gpu_contract` 要求 `need_logits` 为真，而常规 prompt prefill
（`need_logits = false`）**不会**跑那个 16 步 decode 契约探针
（`MODEL_CONTRACT_DECODE_STEPS = 16`）。所以**真实生成路径上的 token 偏离没有被
任何门禁看着**。这条线索没验证，只是探针的触发条件摆在那里。

**为什么值得单列一条**：

1. **白名单的含义被高估了。** `has_complete_device_path()` 现在只用来决定「要不要
   打印警告」，但名字读起来像「这些架构的设备路径是对的」。实际上 `qwen3` 的设备
   路径与 CPU 不对齐 —— 白名单里至少有一个成员不满足它字面上的意思。
2. **LFM3 与 OCR 的同项对比是干净的**（Auto/Vulkan 与 CPU 逐字节相同），所以这不是
   「设备算错了」，而是 **qwen3 这条驻留式 Vulkan 解码路径自己的累加顺序**与 CPU
   kernel 不同。

**待查（原始问题，结论见下）**：

1. `src/models/qwen3/trunk/session.rs` 的 `Qwen3VulkanSession` 与 CPU kernel 在
   **RMSNorm / softmax / silu** 上的归约顺序是否一致（设备端若用并行归约，累加顺序
   就和 CPU 的顺序归约不同）。
2. 差异是**只在边界处翻转**，还是会在长输出里放大？本机只看了 24 token 的短输出。
3. `src/models/llama/trunk/session.rs` 有同构的 `dense Vulkan currently requires F16 KV`
   守卫，llama 也在白名单里 —— **llama 是否也有同样的 token 差异**，本轮没测
   （没有在本机跑 llama 的 CPU/Vulkan 对比）。

**结论（2026-12-06）**：根因（设备归约顺序与 CPU 的 F64 顺序不同）已由 #286 的
aligned tier 修掉。`QWEN3_GPU_PRECISION = GpuPrecision::Exact` 把 Qwen3 的设备
归约转录成 CPU 的 `sum_sq_f32_reference_order`：设备支持 `shaderFloat64` 且 CPU
内核走同一参考顺序时两边逐位一致；不支持时 `resolve_gpu_precision` 只在显式
`--compute vulkan` 下回落到 Fast，并打印「与 CPU 的最后几位不同」的警告。

本机验证（RTX 3060 Ti，Vulkan 1.4，Qwen3-0.6B-Q8_0，`--kv-cache f16 --temp 0`，
debug + `--features vulkan`）：

- 启动日志：`[GPU] Qwen3 Vulkan: aligned (F64) tier.`
- `--prompt hello --max-tokens 24`：CPU 与 Vulkan 的 `Output:` 行逐字节相同，
  都是 `Hello! How can I assist you today?`（9 token）。
- 另外 4 条 prompt（`What is 2+2?`、`The capital of France is`、
  `Write a haiku about winter.`、`你好`，32 token）也逐字节相同。
- `RMI_MODEL_CONTRACT=1 --prompt hello`：16 步 decode 探针通过，没有
  `model decode token mismatch`；logits 的 `report_alignment` 没有打印
  （`worst == 0`，即逐位一致）；KV 与 replay 同样通过。探针把首次 prefill
  从 75.8 t/s 拖到 1.1 t/s，所以默认仍是 opt-in（`RMI_MODEL_CONTRACT`）。

**仍成立的部分**：没有 `shaderFloat64` 的设备（原文的 Intel 集显、部分移动端）
只能跑 Fast (F32) tier，和 CPU 的 F64 归约不逐位一致 —— 这是设备能力回落，
不是 qwen3 路径的 bug。`Auto` 不启用未验证的 Fast；只有显式 `--compute vulkan`
才启用并打印警告。原文「白名单含义被高估」仍然对：`has_complete_device_path()`
只表示「有完整的设备路径」，不表示「与 CPU 逐位一致」；逐位一致由 tier 声明 +
设备 fp64 能力决定。跨 ISA 的逐位一致性还取决于 CPU 内核的归约顺序
（[TODO-081](#todo-081-aarch64-的-q2_kq3_kq6_k-仍与本机-cpu-内核不逐位一致)
记录了 aarch64 的 Q2_K/Q3_K/Q6_K 与 GPU 不逐位一致）；本轮只验证了
x86_64 + Q8_0。

**未覆盖**：llama 的 CPU/Vulkan 对比本轮没跑（原「待查」第 3 条），仍没有本机
证据。它和 qwen3 共用 dense Vulkan 基础设施，但 tier 声明不同；要回答需单独测
llama 的 `--kv-cache f16` CPU vs Vulkan。

**关联**：[TODO-038](#todo-038-cpugpu-自动分发应该按实测选后端而不是按模型大小)、
[TODO-045](#todo-045-lfm3-的-gpu-路径只搬了-matmul剩余算子占-cpu-时间-18集显上-auto-比-cpu-慢-84925)、
`docs/develop/UNIFIED_COMPUTE_VALIDATION.md`（远程 AMD 上 qwen3 token 0 门禁失败）、
`docs/develop/UNLIMITED_OCR_2_REVIEW.md` §7.5。

### TODO-048: `--mmproj` + 纯文本仍会把 qwen2vl / qwen3vlmoe 送进 hybrid 分支报错

**现状**：`src/main.rs` 的多模态分支条件原本是「有没有 `--mmproj`」，而 qwen3vl 的
多模态路径**要求同时有 image/video/audio**。只有 `--mmproj`、没有媒体的请求因此
掉进通用分支里的 `HybridTextModel::from_source`，而它只认
`qwen35 | qwen35moe | edge0` → 报
`Failed to parse hybrid text model: Unsupported hybrid architecture: Some("qwen3vl")`。

WeVisOne 适配这条分支时已把 **`qwen3vl`** 修好：条件改成

```rust
image.is_some() || video.is_some() || audio.is_some()
    || (explicit_mmproj.is_some() && arch != "qwen3vl")
```

无媒体时 qwen3vl 走文本路（`run_shared_inference` / `run_qwen3_inference`），
实测 Qwen3-VL-4B-Instruct 纯文本从报错变成正常生成。

**还没修的**：`qwen2vl` 与 `qwen3vlmoe` 同样带 `--mmproj` + 纯文本时，仍会掉进
hybrid 分支报同一个错。**这是改动前的既有行为，不是回归**，但与已修好的 qwen3vl
不一致。

**为什么不顺手放开**：把条件扩成
`!matches!(arch.as_str(), "qwen2vl" | "qwen3vl" | "qwen3vlmoe")` 需要先确认这两个
arch 的**文本路**真的可用：

- `qwen2vl` 走 qwen3 trunk（`Qwen3Config::from_source` 支持该 arch，rope 走
  `Qwen3Rope::Mrope` 分支），理论可行，**未实测**；
- `qwen3vlmoe` 是 MoE（`config.moe`），`run_qwen3_inference` 是否正确处理共享专家
  **未实测**。

在没有这两个 arch 的权重时放开，会把「明确的报错」变成「静默走错路」——后者更难
排查。

**待办**：

1. 找一个 `qwen2vl` GGUF（+ mmproj），跑 `--mmproj` + 纯文本，确认文本路可用后再
   把 `qwen2vl` 加进豁免名单；
2. 同样验证 `qwen3vlmoe` 的 MoE 文本路；
3. 两者的媒体路（`--image` / `--video` / `--audio`）保持不变，不在豁免范围内。

**关联**：WeVisOne 适配分支（`codex/wevisone-vl-4b`）的 `src/main.rs` 改动与
`docs/usage/qwen3.md` §3 的 M-RoPE 记录。

---

### TODO-049: `GpuLinear` 的 runtime 缓存按**权重指针**分桶，多权重模型按权重数付管线创建费

> **2026-11-06 补充（EmbeddingGemma-2）**：同一根因在 EG2 上更明显。EG2 的文本塔
> 有 24 层 × 约 6 个权重 = 约 145 个投影，每个都重建一次 `BatchedLinearRuntime`，
> 于是**文本塔上设备一律是亏的**：媒体路径（260 token）慢约 0.7 s（6.97 s vs
> 6.26 s），短提示（7 token）慢得多（0.49 s vs 0.08 s）—— 固定开销摊不开。
> EG2 的自动策略因此把文本塔与音频塔的投影都留在主机 ✓
> （`src/models/embeddinggemma2/text.rs` ✓、`audio.rs` ✓），只让视觉塔上设备 ✓
> （它的投影与注意力都是净赚 ✓）。修好这个 TODO（runtime 按形状共享 ✓）后，
> 文本塔与音频塔就能一起上设备 ✓。


**现象**：ZDTaichu5.0 的视觉塔上设备后，投影只快 25%（CPU 36.93s → 设备 27.62s）。
一开始以为是激活往返，逐项量下来不是：

| 项 | 实测 | 占比 |
| --- | --- | --- |
| runtime 创建 | **213ms × 131 个权重 = 27.9s** | ~100% |
| fence 延迟 | 2.5ms × 229 次 submission = 0.57s | 2% |
| host↔device 传输 | 写 1.21GB + 读 1.55GB ≈ 30ms | 0.1% |
| 权重上传 | 1.64GB ≈ 1.3ms | ~0% |

`BatchedLinearRuntime::new` → `Qwen3Ops::new_with_size` 每次都要建管线/描述符，
**实测 213ms/次**（`BatchedLinearRuntime::new(ctx, 1034, 1280, 3840, 2)` 连建 10 次 = 2.13s）。

**根因**：`src/ops/kernel/vulkan.rs` 的 `GpuLinear` 持有
`state: Mutex<Option<LinearState>>`，而 `LinearState.weight` 是**权重指针**：

```rust
if state.as_ref().is_none_or(|cached| {
    cached.weight != key || cached.spec != spec || cached.shape != shape
})
```

每个 `Weight` 的 `VulkanKernel` 各有一个 `GpuLinear` → 每个权重一份缓存 → 第一次用这个
权重就重建一次管线。视觉塔 131 个权重**每个只用一次** → 131 次全价创建。
而塔的权重只有约 6 种形状（每层 4 种 × 32 + head 2 种）→ 同一形状被重复建了几十次。

**影响面**：任何**权重多、每个权重用得少**的模型都中招（视觉塔、DiT、多投影塔）。
权重少但复用多的模型（LLM 的每层权重被很多 token 复用）看不出来，因为第一次创建后
命中缓存了。

**待办**：

1. 把 runtime 缓存的键从权重指针改成 `(format, n_in, n_out, tile_rows)`，进程级共享
   （管线与权重无关，权重是 dispatch 时绑定的 buffer）。预计 ZDT 视觉投影
   27.6s → **~2s**，创建次数 131 → 个位数。
2. 缓存要挂在比 `GpuLinear` 更外层的地方（`GpuLinear` 是 per-weight 的），且要考虑
   `descriptor_capacity` / `output_slots` 也进键。
3. 改完要复核：共享 runtime 的并发安全性（多个 `Weight` 同时用同一 runtime）、显存
   里权重 buffer 的生命周期、以及现有 GPU 路径的数值不变。
4. 之后再看 fence 批处理（229 次 × 2.5ms = 0.57s）：`BatchedLinearRuntime::with_output_slots`
   + `run_group_gpu` 已支持把一层的多个 matmul 记进同一个 command buffer。

**不做**：激活常驻。当前传输只有 ~30ms，**不是瓶颈**；等 1、4 做完再谈。

**关联**：`src/ops/kernel/vulkan.rs`（`GpuLinear::state` / `LinearState`）、
`src/vulkan/ops.rs`（`BatchedLinearRuntime::new` → `Qwen3Ops::new_with_size`）、
`tools/oracle/zdt/README.md` 的 device path 一节。

---

### TODO-050: `cargo build --all-targets` 在 main 上就失败，`cargo test`（不带 `--lib`）跑不起来

**原现象**（已修）：

```
error[E0063]: missing fields `sway_sampling_coef` and `time_grid` in initializer of `AukOptions`
error: could not compile `rust-model-inference` (test "auk_flash_smoke") due to 1 previous error
```

`cargo build --all-targets` 退出码 101 → **不带 `--lib` 的 `cargo test` 会先在编译期
失败**，整套集成测试（`tests/*.rs`）跑不到。

**已修（AukOptions 那条）**：`tests/auk_*` 的构造补回了 recipe（AuK-Base 用
`sway_sampling_coef: Some(-1.0)`，AuK-Flash 用 `time_grid: Some(FLASH_TIME_GRID)`）。

**复发**（2026-11-09，PR #217 修）：AukOptions 修好后，`--all-targets` 又被**新落地的目标**打断 ——
5 个 example 与 1 个集成测试用了 feature-gated 的 API，却没声明 `required-features`：

```
error[E0433]: cannot find `parity_trace` in `rust_model_inference`          (test "nemotron3_nano_moe")
error[E0601]: `main` function not found in crate `astronex_text_determinism`
error[E0432]: unresolved import `rust_model_inference::ops::get_vulkan_context`  (example "vk_mem_info")
```

**已修（PR #217）**：`Cargo.toml` 给这 6 个目标补上 `required-features`
（5 个 example 要 `vulkan` —— 其中 4 个文件顶部虽有 `#![cfg(feature = "vulkan")]`，
但那样整个 crate 会被 cfg 空、`main` 消失，反而报 E0601；`nemotron3_nano_moe`
要 `parity-trace`，它在不带 cfg 门的地方调 `parity_trace::token_ids`）。
`.github/workflows/ci.yml` 的 Vulkan job 加了两条
`cargo check --locked --all-targets`（默认特性 + 全特性各一条），这类断裂从此当场变红。

**仍待办**：`AukOptions` 的 recipe 字段没有默认值，容易漏填 —— 考虑给
`sway_sampling_coef` / `time_grid` 一个与 pipeline 默认一致的 `Default`，
或改成构造期必填的 builder。

**关联**：`tests/auk_flash_smoke.rs`、`src/models/auk*` 的 `AukOptions`、
`Cargo.toml` 的 `[[example]]`/`[[test]]`、`.github/workflows/ci.yml`。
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
   1426–1711 ms vs 1006–1119 ms）。TODO-037 已经改过一次等待逻辑（自旋 → yield），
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

→ 每层 **4 次** dispatch（现在 28 次）→ 112 次/token（现在 785）→ 开销
20.4 → 2.9 ms/token → **44 → 26.5 ms/token（1.66×，22.7 → 39 tok/s）**。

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

#### 顺带

这条对**所有模型**都成立（任何走 `pool.compute` 做逐投影 dispatch 的 trunk），不只 Mellum。
改的时候顺带把接口设计成能同时喂给 CPU 和设备（照 `record_group_matmul` 的形状：一层一次、
多个权重共用一个 command buffer），以后接设备就只是换个 backend，而不是再改一遍 trunk。

### TODO-053: Nemotron-3-Nano 30B-A3B（`nemotron_h_moe`）—— 已支持，剩按类型家族抽样复验

**状态**：✅ B1–B7 已全部完成——Q5_1 dequant kernel（B1）、arch 与 config 前缀（B2）、
MoE 层分支（B3）、共享专家与平方 ReLU（B4）、oracle 对拍全 52 层 × 6 步逐位一致（B5）、
CLI / HTTP / JEV 入口（B6，2026-11-09）、Vulkan 设备路径（B7，2026-11-10 阶段 3；Q8_0
档设备路径实测逐位，2026-11-11）。完整契约、量化档对照表与逐项记录都在
[NEMOTRON3_NANO_30B_MOE.md](NEMOTRON3_NANO_30B_MOE.md)。

**剩余（低优先）**：按类型家族抽样 3 档做真实权重复验——`Q6_K`（k-quant 家族，设备
可跑）、`Q4_0`（无 k-quant 的 4-bit 家族）、`IQ4_XS`（i-quant 家族，CPU-only 路径）。
其余维持「类型层面的契约」：上游 22 个量化档的 CPU 路径类型全部支持（`Q4_K_M` 与
`Q8_0` 已下载验证），但未下载权重；10 个 i-quant / Q2_K / Q3_K 档没有设备 kernel，
设备 session 建不起来（`auto` 回退 CPU，`--compute vulkan` 严格报错），给它们做
「设备 vs CPU」评估没有意义。

### TODO-054: Dory 的默认提示在 CLI / HTTP / 模型自带模板之间三分；JEV 的「backend=partial」提示对 Dory 是假的

两条都是**文档/提示与实测不符**，实现在数值上没错。
（原标题里的「pixtral 缺强制 BOS」已改为 **F2 强制 BOS 的优先级写反**，
且那条已修；见下面的 F2。）

#### F1：CLI 与 HTTP 给 Dory 的默认提示不一致，三条路径三个形态

`src/models/dory/forward.rs:773` 走 `prompt::legacy::format_chat("dory", …)`，
`src/app/server/api/tools.rs:554` 走 `prompt::build_qwen_chat_prompt(…)`，
两者都把 `dory` 映射到 `ChatTemplate::ChatML`，但渲染结果不同。
用仓库自己的 tokenizer 把 token id 打出来（`What color is the sky?`）：

| 路径 | 结尾形态 | token 数 |
|---|---|---|
| CLI 内置 | `<\|im_start\|>user\n{q}<\|im_end\|>\n<\|im_start\|>assistant\n` | **15** |
| HTTP 内置 | 同上，再补 `<think>\n</think>\n` | **19** |
| 模型自带模板（thinking=false） | 多一个空 system 轮，结尾 `<think></think>` | 22 |
| 模型自带模板（thinking=true） | 同上，结尾 `<think>\n` | 22 |

- CLI 一个 think 标记都没有（模型直接开答）；
- HTTP 补一个**空** think 块（`append_qwen_assistant_prefix(…, enable_thinking=false)`）；
- 模型自带模板多一个**空 system 轮**（`{%- set system_message = "" %}` 让
  `{%- if system_message is defined %}` 成立）并且 think 块**开着**。

贪心解码下三条路径给出不同文本（CLI `The sky appears blue during the day due to
Rayleigh scattering` / HTTP `The sky is most commonly perceived as blue during the
day because the Earth's atmosphere scatteres sunlight (`）。

`tests/cli_http_agreement.rs` 只覆盖 llama / qwen3 / qwen35，**没有 dory**，
所以这条分叉落在覆盖矩阵的盲区里。

修法：让 dory 的两条入口都走模型自带模板，并把 dory 加进
`tests/cli_http_agreement.rs` 锁住两条入口逐 token 一致。

#### F2：强制 BOS 的**优先级**与 llama.cpp 相反 ✅ 已修

> **更正（2026-11-05，做 30B 适配时重新核对）**：本条原先写「pixtral 的强制 BOS
> 没有实现 → Dory 的提示少了 `<s>`」，**结论是错的**。Dory 的 GGUF 明写
> `add_bos_token = false`，参考实现因此**不加** BOS，仓库也没加 —— 两边一致。
> 真正错的是**优先级**。

`src/core/tokenizer/mod.rs` 的注释写着 llama.cpp 对 llama3 预分词家族
（含 **pixtral**）强制 `add_bos = true`，但实现里 `force_add_bos = true` **只给了
falcon-h1**，而且取值写成 `bool_meta(add_bos_token)? || forced_add_bos` ——
**强制值赢过 GGUF**。

llama.cpp 的真实语义（上游 master 与 NVIDIA 的 Dory fork `98a74c97`
**完全一致**，`src/llama-vocab.cpp`）是两步：

1. pre 分词器分支给**默认值**（pixtral / tekken → `add_bos = true`）；
2. GGUF 的 key **覆盖**默认值，连 `false` 都赢：
   ```c
   bool temp = true;
   if (ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, temp, false)) { add_bos = temp; }
   ```

所以应该是「**key 存在则用 key，key 缺失则用 pre 默认值**」。

| GGUF | `pre` | `add_bos_token` | llama.cpp | 修正前仓库 |
|---|---|---|---|---|
| Dory 1.0 4B | `pixtral` | 有，`false` | `false` | `false` ✅ |
| Nemotron-3-Nano 30B | `pixtral` | **无** | `true` | `false` ❌ |
| Nemotron-3-Nano 4B | — | `true` | `true` | `true` ✅ |

**缺 BOS 的是 key 缺失的情况**，30B 正是这一类。顺带修正前对 **falcon-h1**
也是错的（仓库无条件强制 BOS，参考实现里 GGUF 的 `false` 会盖掉它）。

修法（已实施）：`add_bos` 改成「key 存在则用 key，否则用 `forced_add_bos`」；
`forced_add_bos` 补齐 llama.cpp 的表（本仓库支持的 pre 里是 `llama-bpe` /
`pixtral` / `tekken` / `lfm2` / `falcon-h1`；`exaone` / `exaone4` /
`exaone-moe` **不在**表里）。回归测试 `core::tokenizer::tests` 三条：
`pixtral_defaults_to_adding_bos` / `gguf_add_bos_token_overrides_the_pretokenizer_default` /
`gguf_add_bos_token_true_adds_bos_without_a_default`。

Dory 的 oracle 对拍是**喂 token id** 的，验的是前向不是提示构造，所以这条一直
没被抓到；30B 这边同样的道理，提示构造要单独对 token id。

#### F3：`--compute vulkan --jev` 对 Dory 打出的「没有完整设备路径」提示是错的

`src/app/cli/types.rs:240` 的 `vulkan_partial_mode()` 只看**模式**不看 **arch**，
而 `ComputePolicy::has_complete_device_path()` 里 `dory` 是在列的。实测 Dory 的 JEV
前向**整条在设备上**：

| 路径 | prefill | 概率 |
|---|---|---|
| Vulkan（aarch64） | 5886 ms | A 0.9309 / B 0.0166 / C 0.0505 |
| CPU | 24646 ms | A 0.9309 / B 0.0166 / C 0.0505 |

4.2× 的差距 + 完全一致的概率说明整条前向走了设备。服务端
`src/app/server/mod.rs:1911` 打的是同一句，而且注释描述的是 qwen3 那种部分 offload
的模型（「the projections move to the device, the rest stays on the host」），
对 Dory 也不成立。

修法：打印前先问 `has_complete_device_path(arch)`。
---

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

1. Occamy 的逐步界限改成**两台主机都如实记录**的形式（像 Intern-Decision 那条：把
   界限放宽到能容纳两台主机的实测值，并保留逐 step 数值），不要让界限只对一台主机成立。
2. 现象二要么定位到具体算子（MoE 路由在设备上的专家选择、还是 Q8_0 量化路径），
   要么把 TODO-043 里那句「逐位一致」限定清楚（哪份权重、哪个 host、哪个 arch）。
   设备侧 MoE 路由目前没有逐层专家 id 的对拍手段 —— `src/models/qwen35/trunk/moe.rs`
   有 `ffn_moe_topk` 的 trace，但 llama.cpp 参考侧没有对应 dump。

**关联**：`tools/oracle/pr169/{README.md,verification.json}`（`occamy_reverification_2026_11_05`）、
`src/models/qwen35/trunk/moe.rs`、`src/ops/kernel/qtensor_owned.rs`（设备 Q8_0 路径）。

---

### TODO-056: `--mmproj` + `--interactive` 会静默丢掉交互 REPL，按空提示跑一次 — ✅ 已完成（2026-12-06）

**现象**：

```sh
printf 'What is 2+2?\n' | rust-model-inference --model occamy-Q8_0.gguf \
    --mmproj mmproj-occamy-F16.gguf --interactive
```

不报错、不进 REPL，直接按**空的** `--prompt` 生成一次。模型回
`Hello! How can I help you today?` —— 因为它根本没看到问题。
同样的命令去掉 `--mmproj` 就正常（进 REPL、提示 19 token、答 `2 + 2 = 4`）。

**根因**：`src/main.rs` 的分支顺序。带 `--mmproj`（且 arch 不是 `qwen3vl`）时，
`else if !options.jev && (image.is_some() || … || (explicit_mmproj.is_some() && arch != "qwen3vl"))`
先命中 → 走 `run_multimodal_with_video(..., prompt = options.prompt, ...)`，
而 `--prompt` 为空 → 空提示跑一次就结束。交互分支在后面的 `else` 里，
永远轮不到。`run_interactive_qwen35` 里也把 `mmproj_path` 写死成 `None`，
所以即使进了 REPL 也用不上 mmproj。

**归属**：main 既有（该分支与 Occamy 工作无关），影响所有带 mmproj 的
qwen35 / qwen35moe / edge0 / qwen3vlmoe 家族。ZDTaichu5.0、Intern-Decision、
PhysBrain 的入口矩阵都没有覆盖"交互 + mmproj"这一格，所以没被发现。

**修复（2026-12-06）**：选择了「明确报错」而不是把 mmproj 塞进 REPL ——
REPL 只读文本行，没有逐轮附加图片的输入方式，传进去也只能闲置。现在
`src/main.rs::validate_interactive_mmproj` 在通用多模态分支入口检查
`--mmproj` + 空 prompt + 无媒体，命中时在加载 mmproj 之前退出：

```
Inference error: --mmproj requires --prompt or media input; the interactive REPL
has no image input, so the projector would be ignored (omit --mmproj for text chat)
```

（exit 1；`--prompt`、`--image`、`--video`、`--audio` 任一存在时行为不变。）
`qwen3vl` 仍走它自己的 interactive 拒绝消息，不被这条覆盖。入口矩阵的回归
测试是 `src/main.rs::tests::interactive_entry_rejects_mmproj_instead_of_dropping_it`，
覆盖 prompt / 媒体 / mmproj / arch 的组合。

本机验证（Qwen3-0.6B-Q8_0）：带 `--mmproj` + `--interactive` 现在 exit 1 并打印
上面的错误；去掉 `--mmproj` 后同一份 stdin 仍正常进 REPL（19 token prompt，
答 `2 + 2 = 4.`）。

**关联**：`src/main.rs`（`validate_interactive_mmproj` + 多模态分支入口）、
`src/app/text/generation.rs::run_interactive_qwen35`（mmproj 仍写死 None；本轮
不扩展 REPL 的媒体输入）。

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

### TODO-058: qwen35 的 CLIP 视觉塔（mmproj）没有设备路径

**现状**：文本塔在设备上，视觉塔不在。

- 文本塔（`qwen35moe` / Occamy-1.0）：**完整在设备上** —— trace 显示
  `scope=resident_hybrid_decoder backend=Vulkan`（prefill rows=19、decode rows=1），
  733 个权重张量一次性上传 36.35 GB，之后每 token 41 次 submission；但比 CPU 慢 4 倍
  （3.8 vs 15.2 t/s）→ 见 TODO-055。
- 视觉塔（mmproj）：**不上设备** —— `src/models/qwen35/vision/mod.rs` 的
  `matmul_weight_batch` 直接调 `weight.kernel.forward_batched(...)`，而
  `VulkanKernel::forward_batched` 只是转发给内部的 **CPU** kernel。视觉编码两个后端
  耗时完全一样（CPU 0.539 s vs Vulkan 0.540 s），CLI 因此如实报
  `backend=partial mode=mmproj`。
- ZDTaichu5.0 的 RADIO 塔**已经**接上设备（`src/models/zdt/vision/mod.rs:115` 先试
  `weight.try_vulkan_rows(...)`）→ 同一仓库里两种做法并存。

**影响面**：qwen35 的 CLIP 塔是多模型共用的底座（Qwen3.5-0.8B/2B、Qwen3.8-27B、
OvisOCR3、Sage-A1.5、Holo4-27B、LensVLM-9B、Occamy-1.0、Intern-Decision-0.8B、
PhysBrain1.5-2B、Qwen-Drive、LongCat 图像、Omni、BGE-VL-Screenshot，≥12 个），
改它会改掉所有这些模型的图像输出 → **先测量再决定，不要顺手改**。

**F16 是第二道闸**：文本路径明确把 F16 权重排除在设备之外（`gpu_compatible`：
"Vulkan has no matching F16 activation/reduction contract"），而 mmproj 正是 F16 →
要先量出 F16 的设备/CPU 数值差（Occamy 的 oracle 显示同权重 F32 激活 vs F16 激活
的投影差 0.0268）。

**待办**：

1. 先测量：给塔加 `try_vulkan_rows` 分支（不动默认路径），用现成的 llama.cpp dump
   量 F16 的差并定界。
2. 差在界内 → 再谈铺开到各模型（每个模型跑各自的 oracle）；不可接受 → 写下
   "F16 的 CLIP 塔留在 CPU"并关掉本条。
3. 顺带评估收益上限：塔的 attention/softmax/norm 仍在 CPU，只搬 matmul 未必有墙钟收益。

**关联**：`src/models/qwen35/vision/mod.rs`、`src/models/zdt/vision/mod.rs`、
`src/ops/kernel/vulkan.rs`、`src/compute/linear.rs`、TODO-055。

---

### TODO-059: EmbeddingGemma-2 的文本塔 forward 不走线程池 —— 媒体 embedding 比文本慢 50 倍

**实测**（aarch64，8 线程可用，`--embedding`，同一个 1.29 GB GGUF）：

| 路径 | token 数 | 耗时 | user/real |
| --- | --- | --- | --- |
| 文本 | ~5 | **1.0 s** | 0.88 / 1.00 |
| 图像（媒体路径） | ~300（280 个视觉 soft token + 提示） | **50.8 s** | 50.75 / 50.97 |

`user ≈ real` → **只用了一个核** ✗。视觉塔本身不慢
（`tests/embeddinggemma_2_vision_smoke` 48×48 输入 0.76 s ✓）。

**根因**：`src/models/embeddinggemma2/text.rs` 的 `EmbeddingGemmaTextModel` 持有
`pool: Arc<ComputePool>`（第 295 行 ✓、构造于第 306 行 ✓），但 `forward_inputs`
**从不通过它分发** ✓ —— 全文只有字段、构造和一句 "mean pool" 注释引用 `pool` ✓：

- Step 2 的 `per_layer_model_proj`（768 → 24×per_layer_width）**逐 token** 直接调
  `Weight::forward` ✓
- Step 3 的 24 层 transformer ✓
- Step 4 的 `text_embproj` 也是**逐 token** ✓

其它模型（qwen35 / llama / gemma4 …）都在这些循环里用 `ComputePool` ✓。

**待办**：

1. 把 `forward_inputs` 的逐 token 循环按 token 分块交给 `ComputePool::compute` ✓
   （每线程一个输出切片 ✓，照 `src/models/qwen35/trunk/weights.rs` 的
   `matmul_weight_batch_pooled` 写法 ✓）。
2. Step 2 的 `per_layer_model_proj` 是逐 token 独立的 ✓，可以**一次算完整批**
   （`PreparedRows::matmul_group` 或批量 kernel ✓）。
3. 改完复测：媒体路径应从 50 s 降到个位数秒 ✓，并用
   `tests/embeddinggemma_2_multimodal_oracle`（2 passed ✓）确认数值不变 ✓。

**同一处的第三个后果：`--compute vulkan` 下 EG2 一个算子都不上设备。**

实测（`--embedding --prompt 'The sky is blue'`，同一份 GGUF）：

| 后端 | 耗时 | trace |
| --- | --- | --- |
| CPU | 779 ms | — |
| Vulkan | 762 ms | **没有任何 `scope=` 行** ✓ |

CLI 接受 `--compute vulkan` 并如实报 `backend=partial mode=embedding` ✓，但耗时与 CPU 一样 ✓ →
塔的 matmul 直接调 `Weight::forward` ✗，没有 `try_vulkan_rows` 分支 ✗（与 TODO-056 的
qwen35 CLIP 塔同一类缺口 ✓）。权重是 Q8_0/BF16/F32 ✓，设备侧格式都支持 ✓ → 补分支即可 ✓。

**收益预估**：文本路径本来就快（0.8 s ✓ → 收益小 ✓）；媒体路径 50.8 s ✗ → 收益大 ✓，
但要先做上面的批量化 ✓（否则单线程 + 设备提交开销会互相拖累 ✓）。

**关联**：`src/models/embeddinggemma2/text.rs`、`src/models/embeddinggemma2/mod.rs`
（`compute_media_embedding`）、`tests/embeddinggemma_2_vision_smoke.rs`、TODO-056。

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
这与 TODO-056 的 F16 契约缺口同类 ✓ —— 设备侧的 Q8_0/BF16 归约（shader 的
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
TODO-056 的 F16 契约缺口一致 ✓。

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
（设备注意力 ✓）、`tests/embeddinggemma_2_device_parity.rs` ✓、TODO-056。
---

### TODO-061: Nemotron-3 Nano 4B 的 Mamba-2 SSM 层还没上设备

**状态：阶段 2 已完成（2026-11-09）** —— 42 层全部在设备上，`nemotron_h` 已列入
`ComputePolicy::has_complete_device_path`。下面是这一阶段的记录与踩坑清单；
30B-A3B（`nemotron_h_moe`）仍是另一条 TODO（TODO-053）。

**阶段 1（2026-11-06）**：GPU 跑 17 个 FFN 层 + 4 个 attention 层；CPU 跑 21 个 SSM 层。
  两者以 `scratch.hidden` 为唯一真相源：设备段读它、写它，CPU 段原地读写它。
  42 层按「连续的非 SSM 层段」切分，段与段之间没有多余的同步。

**阶段 2（2026-11-09）**：21 个 Mamba-2 SSM 层也搬上设备，hidden state 不再往返 host。
  SSM 分支在 token 维必须串行（conv history 与 scan state 都是递归的），所以
  一层里的顺序是：先对所有行做一次 RMS norm → in_proj matmul（所有行一起）
  → 逐 token 串行跑 conv/dt/scan/gate/norm → out_proj matmul（所有行一起）
  → 残差加。

- **新增的 5 个 shader**（`shaders/glsl/nemotron_h_ssm_*.comp`）：
  `conv`（depthwise causal conv1d + SiLU）、`dt`（softplus + decay）、
  `scan`（选择性 scan + D skip）、`gate`（`silu(z)*y`）、`norm`（group RMSNorm）。
  语义与 qwen35 的 SSM **不同**（qwen35 是 recurrent 的 beta/alpha + `state_key` 点积），
  没有复用它的 shader。
- **数值**：GPU↔CPU **逐位一致**（`relative_l2` 与 `scaled_max_abs` 全为 0），
  1 / 2 / 3 token 都过。双 1% 门限只是保守下限，实际达到了逐位一致。
- **F32 KV cache 是必需的**（阶段 1 的结论仍然成立）：llama.cpp 默认把 KV cache 存 F16，
  而本模型的参考 harness 用 F32。F16 的舍入在 attention 输出上留下 ~1e-5 的相对误差，
  会被随后的 Mamba-2 递归（`state = state·exp(dt·A) + B·x·dt`，`|A|` 约 10–30）
  放大约 4000 倍，最终在 logits 上变成 1% 的相对误差。为此新增了
  `kv_write_f32` / `attention_scores_f32` / `attention_values_f32_kv` / `softmax_f32`
  四个 shader，只给本模型用，不改动 llama/qwen3/qwen35 共用的 F16 路径。

**踩过的坑（阶段 1）**：

- 阶段 1 最初让设备段和 CPU 段各自持有一份 hidden，结果第 0 层（SSM 层）读到
  未初始化的全 0 —— 设备输出在第一次 `forward_layers` 之前就没人写。
  **教训**：混合路径必须指定唯一真相源，不能各持一份。
- 误差归因用环境变量 `RMI_NH_CPU_ATTENTION` / `RMI_NH_CPU_FFN` 把某一条分支切回 CPU
  才发现问题在 attention 上；逐层 dump CPU/GPU 的 hidden 才定位到第一个分叉层
  （layer 12，第一个 attention 层）。

**踩过的坑（阶段 2）**：

1. **GLSL 的数组输出参数默认是 `in`**。`void f(float x[4], float result[4])` 里的
   `result` 写回会被丢弃，于是 conv/gate 读到未初始化的值 → NaN。必须写
   `out float result[4]`。
2. **GLSL 的字面量**：hex float 没有 `f` 后缀（`0x1p23f` 非法）；double 常量要加
   `lf` 后缀，否则被舍入成 f32；`half` 是保留字。
3. **conv ring 的 tap 顺序**：CPU 的 `mamba2_conv_step` 是**先算后左移** history，
   所以计算时 `history[0]` 是**最老**的 tap（t-3）、`history[2]` 是最新的（t-1）。
   设备的三角环因此是「tap k 读槽 `(t + k) % 3`」，而不是 `(t - 1 - k) % 3`。
   写成后者时第 0 个 token 仍然正确（history 全 0），第 2 个 token 起才发散。
4. **group RMSNorm 必须用 F64 累加**：CPU 的 `sum_sq_f32` 在 aarch64 是 F64 NEON。
   共享的 `rms_norm.comp` 用 F32 补偿和，和 F64 和会差 1–2 ULP，而 `mean_sq` 正好
   落在这个粒度上，于是 `rstd` 差 1 ULP、输出差 2 ULP。新写的
   `nemotron_h_ssm_norm.comp` 用 `double` 累加（F32 平方、F64 求和、最后 narrow
   到 F32），`mean_sq` 就是两边正确舍入后的同一个值。共享 shader 没有改动。
5. **glibc 的 `logf` / `expf` 必须精确复刻**：CPU 的 softplus 用的是 `f32::exp` /
   `f32::ln`（glibc），不是 ggml。仓库的 `host_libm.glsl` 里的 `libm_log` 是
   **x87 80-bit** 版、`libm_exp` 是**正确舍入**版，两者都与 glibc 不同：
   `libm_log` 在 softplus 上差 1 ULP，`libm_exp` 大约每 100 个值差 1 ULP。
   新写的 `nemotron_h_ssm_libm.glsl` 逐条转写 glibc 的
   `sysdeps/ieee754/flt-32/e_logf.c` 与 `e_expf.c`（ARM optimized-routines 同源）。
6. **ggml 的 SiLU 用的是 `ggml_v_expf`**，仓库自带的 `exp_approx_neon.glsl`
   （求值顺序不同）和 `exp_accurate.glsl`（更高阶多项式）都不是它。
   新写的 `shaders/glsl/exp_ggml.glsl` 精确复刻，且复刻了 ggml ARM 路径的一个
   关键细节：**fast / overflow 路径是按 4 个 lane 一组选的**
   （`vaddvq_u32(c) == 0`），所以调用方每个 invocation 处理 4 个通道。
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

**性能（aarch64，8 线程，`Hello` + 32 token）**：设备路径 prefill 97 t/s、生成 21.4 t/s、
端到端 **17.8 tok/s**；纯 CPU prefill 31 t/s、生成 26 t/s、端到端 14.7 tok/s。
阶段 1 的端到端是 5.7 tok/s，所以阶段 2 是 **3.1×**。

- prefill 快 3.1×：多行 matmul 让权重读一次、11 行复用。
- **逐 token 生成仍略慢于 CPU**（21.4 vs 26 t/s）。原因不在本模型的 SSM 路径，
  而在共用的 Q8_0 matmul kernel：单 token 走 `q8_matmul_grouped.comp`，它是
  **标量 int8 乘加**，没有用上 GPU 的 DP4A 单元；多行路径才走
  `q8_matmul_tiled_dp4a_wide`（`dotPacked4x8EXT`）。**两次实测都说明不能简单
  地把单 token 切到 tiled kernel**：
  - 直接用 32 token 的 wide kernel：21.2 → **11.3 t/s**（token tile 固定 32，
    只有 1 个 token 有效时 `accumulator[32]` 几乎全空，而它按运行时下标访问，
    于是落在 local memory 里，每次访问都是一次内存往返）。
  - 另写一个 4 token 的 twin（与 wide kernel 的**每 token 算术完全相同**，
    只是 tile 更窄）：21.2 → **17.5 t/s**，仍然更慢。

  也就是说单 token 的瓶颈**不是** int8 乘加算力，而是权重读取（约 3.6 GB/token：
  SSM 的 in/out 投影 1.66 GB、FFN 1.34 GB、attention 0.15 GB、输出投影 0.41 GB）。
  按 21.4 t/s 折算只有约 80 GB/s，离 aarch64 的峰值还远，**但换 kernel 并不能
  提高它**。要继续优化得先弄清是访存模式（每个 lane 读一行权重，64 条并发
  流）还是别的什么，这是共用 kernel 的问题，影响面覆盖所有模型，本次没有做。

  **后续**：那个问题后来查清了 —— 是**访存模式**，而且解法（transposed
  layout）已经实现，见 [TODO-062](#todo-062-q8_0-权重的-transposed-layout共用-kernel影响所有模型)。
  单 token 生成 21.4 → 28.7 t/s，端到端 17.8 → 24.8 tok/s，逐位一致。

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

---

### TODO-062: Q8_0 权重的 transposed layout（共用 kernel，影响所有模型）

**状态**：⚠️ 已实现（`RMI_GPU_Q8_TRANSPOSED=1` 开启），默认关闭；逐位一致已验证。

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

**待办**：

1. 转置 layout 还没有覆盖 `q8_matmul_cooperative_dp4a`（窄投影的单行路径会
   退回 transposed 的 one-row kernel，实测没有变慢，但少了一个并行度来源）。
2. `RUST_GPU_DISPATCH_TRACE` 的日志里还没有区分 native / transposed 的
   一行 matmul，只能靠 shader 名看。
3. 在 AVX2 与标量主机上还没有硬件验收（tiled kernel 的三个变体都补了，
   但只在本机 NEON 路径上跑过）。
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

### TODO-065: Vela3 的 F32 权重路径每次投影都整份拷贝

**状态**：⚠️ 已知缺口，未排期。

**现象**：`src/models/vela3/tensor.rs` 的 `linear()` 用
`QuantizedTensor::from_bytes` 把权重交给共享投影器。F16 与 BF16 走
`QuantizedTensor::F16`/`BF16` 变体，只借用 mmap 的字节切片；**F32 走
`QuantizedTensor::F32` 变体，会把整份权重 `collect()` 成一份
`Vec<f32>`**（`src/ops/kernel/quantized_tensor.rs` 的 `from_bytes`）。

`linear()` 在 `models/vela3/d3.rs` 的 `project()` 里被调用，而
`project()` 每层每投影调一次（q/k/v/o、MLP gate/up、LoRA 的 A/B 各一次），
于是 F32 变体（`vela3-d3-lite-f32`、`vela3-d3-turbo-f32` 等诊断
产物）会反复拷贝整份权重。

**为什么现在不严重**：发布的 Vela3 权重是 BF16（README 的
`--stream-f32-weights` 一节写明「先检查每个源张量都是 BF16」），走的是
零拷贝路径，所以**生产默认不受影响**；只有 F32 诊断变体会慢。

**方向**（未定）：

1. 让 `QuantizedTensor::F32` 也借用字节切片，kernel 侧按需解释
   little-endian F32；这是共享算子的改动，影响所有用 F32 的模型。
2. 或者在 Vela3 侧把 F32 权重在加载期就转成一次性的 `Vec<f32>` 并
   复用，而不是每次 `linear()` 重新构造。
3. 验收：F32 变体在固定请求上的墙钟不随投影次数线性增长。

**关联**：`src/models/vela3/tensor.rs`、
`src/ops/kernel/quantized_tensor.rs`、`tools/oracle/vela3/README.md`。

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

### TODO-067: PiVo 编码器的投影换用共享的 F32 分块 GEMM（不是融合）

**状态**：📌 待办，未开工。设备路径已经接线且数值等价（帧数与宿主完全相同，
波形在 oracle 门限内），本条只处理它的性能，**不阻塞任何交付**。

**问题**：`shaders/glsl/pivo_linear.comp` 是手写的朴素投影——每个 lane 负责一个
输出列，权重按列跨步读，既不合并读也不分块。结果是**边际成本比宿主还贵**：

| 量 | 设备 | 宿主 |
| --- | --- | --- |
| 编码器边际成本 | 0.126 ms/token | 0.071 ms/token |
| 编码器固定开销（≈70 次 dispatch × ≈50 µs） | ≈3.7 ms | — |
| 编码器，34 token | 8.01 ms | 2.63 ms |
| 编码器，100 token | 14.54 ms | 8.54 ms |
| 编码器，200 token | 17.10 ms | 14.37 ms |
| 端到端 HTTP 请求，短（21 token） | 78.3 ms | 75.8 ms |
| 端到端 HTTP 请求，长（≈130 token） | 630.7 ms | 561.7 ms |

（Intel Core Ultra 5 125H + Intel(R) Graphics (MTL) 核显，`release-fast`，
HTTP 请求中位数。）

**做法**：直接复用共享层已有的 F32 分块路径，**不写新 shader**：

- `src/vulkan/ops.rs` 的 `record_transposed_float_matmul_rows` 走
  `shaders/glsl/float_matmul_tiled.comp`（64 lane、32 token 暂存、权重 vec4
  合并读、FMA），小形状走 `float_matmul_small`。
- **权重布局**：该 kernel 按 `[in][out]` 取权重，PiVo 的 GGUF 是 `[out][in]` →
  用 `src/vulkan/dense.rs` 已有的 `upload_f32_transposed` /
  `transpose_f32_weights` 在加载时转置一次（编码器权重约 1.6 MB，一次性）。
- **权重来源**：该 kernel 从 binding（w0/w1/w2）读权重，不走 arena → PiVo 运行时
  改成「权重常驻独立 buffer」，而不是现在的「常驻 arena」。
- **一次 dispatch 三组权重**：q/k/v（以及 gate/up）合并成一次，kernel 支持 3 个
  slot，每个 attention block 因此少 2 次 dispatch。
- **激活值布局**：输入 `[token][in]`、输出 `[token][out]` 行主序 = PiVo 原生布局，
  不需要转置。
- **没有 bias**：PiVo 编码器的 43 个张量里没有 bias，与该 kernel 一致（它不支持
  bias）。
- `n_in % 2 == 0` 的要求对 PiVo 成立（96 / 192 / 24）。

**不要做的**：**不要做块级融合**（把整个 attention block 融成一个 shader）。
收益分析：融合只砍固定开销（≈70 → ≈7 次 dispatch，省 ≈3.3 ms），边际成本不变，
融合后 34 token 约 4.7 ms、200 token 约 25 ms，**仍慢于宿主**。而融合会让三件事
变复杂：barrier 纪律（barrier 前不得有 lane 相关退出——本条实现时已经踩过一次
死锁）、寄存器与共享内存压力（分数暂存 512 float + Kahan 归约 128 float）、
以及校验结构（要从算子级改成块级）。仓库里融合真正划算的先例是 Z-Image 的 VAE
（1477 次提交 → 39 次，GPU 时间 −56%），PiVo 的 ≈70 次不在那个量级；而且 92% 的
时间在声码器（FARGAN 严格顺序递归，上不了设备），编码器最多占 3–12%，融合最多
换来 2–8%。

**校验要求**：

1. **帧数必须与宿主完全相同**（否则音频长度会变）。现在的余量：编码器相对误差
   4.61e-7、对数时长误差 4.77e-7，最短 oracle 用例的帧数舍入余量是 0.0024 帧
   （约 650× 余量）。
2. `src/vulkan/ops.rs` 里现有的算子级测试要覆盖新核（对 PiVo 的形状做宿主参照）；
   `src/models/pivo/tests.rs` 的帧数对比继续作为端到端门禁。
3. 若换核后 `pivo_linear.comp` 退役，先把它降级为**设备侧参照实现**，用「新核 ==
   旧核，逐位相同」验收，而不是只对宿主。

**待办**：

1. 换核后实测编码器的边际成本与 dispatch 次数，再决定要不要块级融合。
2. 权重常驻位置从 arena 改到独立 buffer 后，`PivoRuntime` 的权重指纹、容量核算
   与 `upload_weight` 要跟着改。
3. 在 AVX2 与标量主机、以及独显上各验收一次（本机只有核显）。
4. 若将来 PiVo 支持批量合成，固定开销与边际成本会被摊薄，届时 GPU 才可能真正
   赢过宿主——比融合更值得等。

**关联**：`shaders/glsl/float_matmul_tiled.comp`、`shaders/glsl/float_matmul_small.comp`、
`src/vulkan/ops.rs`（`record_transposed_float_matmul_rows`、`FLOAT_MATMUL_TILED`、
`PivoRuntime::linear`）、`src/vulkan/dense.rs`（`upload_f32_transposed`、
`transpose_f32_weights`）、`src/models/pivo/gpu.rs`、`shaders/glsl/pivo_linear.comp`、
[PiVo validation](../../tools/oracle/pivo/validation.md)。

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
  设备路径显式报错，temp>0 / 带图请求在请求时显式报错。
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
- **设备路径的 DSpark 仍不可用**：Vulkan forward 无 per-layer 捕获
  （`dspark_gpu_guard` 显式拒绝），是 TODO-072 之外的下一个设备侧活。

**关联**：[SPECULATIVE_DECODING.md](SPECULATIVE_DECODING.md)、
[tools/oracle/dspark/README.md](../../tools/oracle/dspark/README.md)、
`src/models/dflash/`、`src/models/qwen35/trunk/session.rs`、
`src/app/text/runtime.rs`、TODO-072。

### TODO-070: Qwen3.8-27B 的 Vulkan 路径在 Q8_0 档下不可用（FFN 太宽）

**状态**：✅ 已修（#238）。

**现象**：`--compute vulkan` 跑 `Qwen3.8-27B-Q8_0.gguf` 直接报

```
Inference error: Unsupported shape: invalid Vulkan matmul input width/stride
```

**原因**：Vulkan 的 Q8_0 matmul 有 `n_in > 16_384` 的上限
（`src/vulkan/ops.rs` 的 `matmul_rows_push` 与 `src/vulkan.rs` 的
`matmul_q8_0`）。Qwen3.8-27B 的 MLP down 投影是 `blk.N.ffn_down.weight` =
17408×5120 的 Q8_0，即 `n_in = 17408`，超限。Holo4-27B 同样的 FFN 宽度没问题，
因为它是 Q4_K/Q6_K，那个上限只针对 Q8_0。

**根因是过期的守卫**：16384 来自旧 kernel —— 它把整行输入一次性放进 shared
memory（`shared uint s_input[4096]`，512 个 block）。#166 起 Q8_0 的 kernel
都按 64 个 block 分块暂存，shared memory 不再是约束，但 host 侧两处守卫没删。
所以不需要改 shader，删掉守卫即可。

**结果**（#238，本机 aarch64）：设备 Q8_0 kernel 对 CPU 归约（宽度 17408）逐位
一致；16 步 greedy 的 15 个 token（含 EOS）CPU 与设备逐个相同；logits
（248320 维）逐位一致（relative L2 = 0）。详见
[UNIFIED_COMPUTE_VALIDATION.md](UNIFIED_COMPUTE_VALIDATION.md) 的
「Q8_0 宽投影与 Qwen3.8-27B 的设备路径」一节。

**仍未覆盖**：batch=64 的长行预填、图像路径（视觉塔仍在 CPU）、长上下文、
AMD/Apple 驱动，以及 27B 以外的 Q8_0 宽投影模型。

**关联**：#238、`src/vulkan/ops.rs`、`src/vulkan.rs`、
`docs/develop/SUPPORTED_MODELS.md` 的 Qwen3.8 行。

### TODO-071: qwen35 家族的量化档与 llama.cpp 差约 1 ULP（默认 Q8_0 kernel 的累加顺序）

**状态**：⚠️ 已定位，按误差界接受，未改默认 kernel。

**现象**：量化档（Q8_0 / Q4_K_M）与 pinned llama.cpp 不再逐位一致。以
NeoHorse-1-4B 为例：GDN checkpoint 的相对 L2 是 `8.9e-8`…`5.4e-7`（门槛
`1e-5`），greedy token 逐个相同，但深层栈的漂移到 `layer_output-31`
`5.7e-2`…`1.1e-1`；Qwen3.8 的 Q8_0 档是同一形状（GDN `2.2e-7`…`3.5e-7`、
第 63 层 `7.4e-2`、logits `5.4e-2`）。

**根因**：仓库默认的 Q8_0 kernel（`dotprod_nrc4` / `neon_nrc1`）把每个 block
的整数点积先归约成标量再进 F32 乘加；llama.cpp 的
`ggml_vec_dot_q8_0_q8_0` 对每对 block 保留 4 路累加器、最后才归约。
per-lane 的分组方式会改变最后一位。`src/ops/kernel/q8_0/ggml.rs` 记着这件事，
并提供了复刻 llama.cpp 算术的入口（`forward_prepared_ggml`），Nemotron 主干在
用它。

**为什么不改**：qwen35 家族保持默认契约（那个 ggml-exact 入口比默认 kernel
慢，而 Q8_0 档的验收已经是「GDN checkpoint ≤ 1e-5 + greedy token 逐个相同 +
漂移报告」）。这是**全局**取舍，不是逐模型的：若要恢复量化档的逐位一致，
应当给 qwen35 家族一个统一开关（例如 `RMI_QWEN35_Q8_GGML_EXACT=1`），
并重新测性能与各模型的数值。

**顺带**：MoE 路径（`qwen35moe`）默认走参考归约，所以它与标量 Oracle 逐位
一致（Sage-A1.5 的 1,100 个检查点、MiniCPM-V 的 437 个检查点都是 0 误差）；
受影响的只有用默认 Q8_0 SIMD kernel 的稠密路径。

**关联**：`src/ops/kernel/q8_0/ggml.rs`、`src/ops/kernel/q8_0/dispatch.rs`、
`tools/converter/neohorse/README.md`、`docs/develop/SUPPORTED_MODELS.md`。

### TODO-072: Qwen3.8-27B 的 MTP 起草头已与 llama.cpp 对平，CPU 与设备路径上的投机解码都比 greedy 快

**状态**：✅ 起草头 + 验证/接受回路已实现，与 pinned llama.cpp **逐轮同草稿**；
接受率 0.54 vs 0.53。✅ CPU 上也有收益了：批量 Q8_0 kernel（`sdot`）+ 不用重算
投影的回滚 + 按批做词表投影之后，2 个草稿的投机解码比 greedy 快约 27%
（4.28 s vs 5.86 s，只算解码段是 2.81 s vs 4.39 s，1.56 倍）。✅ **设备路径也能
跑投机解码了**：目标前向在 Vulkan 上，设备把每一行的 hidden 与词表投影一次性交
回来（设备一次读一遍词表矩阵，而不是每行一遍）。✅ **起草头也搬上设备了**：它
是主栈之后的一个稠密块，设备侧有它自己的权重、自己的 KV cache 槽位、自己的
norm 与 FFN，catch-up 是一批行。真模型上投机解码产出的 token 与 greedy **逐个
相同**（Q8_0 档接受率 0.54，与 CPU 一致）。设备回滚也改成了「只重放状态更新」
（chunk 捕获每个循环层的投影，回滚时用它重放 conv + SSM scan），代价从一次完整
前向降到一次状态更新重放（Q4_0 档实测 1.54 s → 0.02 s；设备上的 137 ms →
20～26 ms）。⚠ **Q8_0 与 Q4_0 档上设备的投机解码都比 greedy 快约 1.55 倍**
（2 个草稿；Q8_0 的 decode 段 8.1 s vs 12.6 s，Q4_0 是 7.8 s vs 12.1 s）。⚠ 前提
是**多行前向在设备上足够便宜**：Q8_0 与 Q4_0 都有 tiled kernel（权重跨行共享），
所以验证那一遍的 3 行 ≈ 1 行；其余权重档位（Q4_1 / Q5_0 / Q4_K / Q6_K …）还没有，
那些档位的多行前向要付 N 倍权重流量，投机解码在设备上没有收益。

**做了什么**：

- `src/models/qwen35/trunk/mtp.rs`：装载并执行 GGUF 自带的 MTP 头（`blk.64.*`）。
  图与 llama.cpp `b96806d` 的 `graph_mtp` 一致：
  `concat(RMSNorm(embed(t_p), nextn.enorm), RMSNorm(h_{p-1}, nextn.hnorm))`
  `→ nextn.eh_proj → 一个注意力块（自己的权重、自己的 KV cache）→ FFN`
  `→ shared_head_norm → shared_head_head`。
  `nextn.embed_tokens` / `shared_head_head` / `shared_head_norm` 缺省时回落到主
  模型的 embedding / 输出权重 / 输出 norm（与上游相同）。
- 配对规则：MTP 块在位置 `p` 上吃 `(embed(t_p), h_{p-1})`，预测 `t_{p+1}`；`h`
  必须是**输出 norm 之后**的 hidden state（llama.cpp 的 `h_nextn`）。这条规则踩
  过三个坑，三个都定位到了：
  1. `last_hidden_state()` 原来返回的是最后一个 chunk 的**第一**行而不是最后一行
     → 预填之后的第一轮起草全是噪声（接受率 0.36）；
  2. 起草上下文的 catch-up 必须把 hidden 整体**右移一位**（位置 `p` 的 token 配
     `h_{p-1}`），llama.cpp 用 `pending_h` 跨 batch 携带最后一行；配错时起草头的
     KV 内容整体错一位；
  3. **起草块自己的注意力前面少了一次 norm**：`graph_mtp` 把 `eh_proj` 的输出
     同时当作残差（`inpSA`）和注意力的输入，但注意力的输入是它**用
     `nextn.attn_norm` 归一化过的副本**。本仓库的 dense-attention 辅助函数按
     约定只吃「已经归一化」的输入（主栈就是这么调的），起草头直接把 `eh_proj`
     的输出喂了进去 → Q/K/V 全错 → 注意力读的不是 llama.cpp 那个键空间。
     定位方式：把 llama.cpp 的 `graph_mtp` 每个节点的数值 dump 出来（给它的
     scheduler 装一个 eval callback），与本仓库逐节点对拍——`eh_proj` 之前
     **逐位相同**，`attn_norm` 之后开始分叉。补上这次 norm 之后，`attn_norm` /
     `Qcur` / `Kcur` / `Vcur` / 门控后的注意力输出 / FFN / 头 norm **逐节点都对
     上了**（只差最后几位浮点），接受率从 0.18 回到 0.54。
- 验证/接受回路：一次目标前向跑 `[bonus, draft_0..draft_{n-1}]`，用每一行的
  logits 与草稿逐个比对，取最长匹配前缀。被拒的草稿必须回滚：
  - KV：把被拒位置的 key 行清零（本仓库的自由槽位靠「第一行全零」扫描出来）；
  - 循环状态：GDN / shortconv 的状态逐 token 携带，只回滚 KV 不够 → 快照 +
    重放已接受的 token。llama.cpp 用 context checkpoint + replay，语义一致。
    重放只做**状态更新**：前向捕获状态更新要吃的那几行（投影后的 q/k/v 与过了
    激活函数的 beta/alpha），回滚不重算投影，也不算这一层的输出。
- CLI：`--mtp-draft N`（N=每轮起草的 token 数，0=关闭）。只支持 greedy
  （`--temp 0`）、只支持纯文本 prompt（视觉路径的 prompt 行是投影后的 embedding，
  拿不到 token id）。HTTP（`--serve --mtp-draft N`）走同一条路：温度为 0 的请求
  走投机解码，其余请求照旧逐 token 解码。

**设备路径上的投机解码**（PR #250）：

- 设备一次前向只交回**最后一行**的 hidden 与 logits，投机解码需要的是**每一行**
  的：验证要知道目标在每个草稿位置会产出什么（每一行的词表投影），起草头要把
  草稿接在上一行的 hidden 后面（每一行的 hidden），catch-up 要用每个已提交位置
  的 hidden 填起草头的 KV cache。于是设备侧加了两条采集路径：
  - `normed` 区（本来就是 `rows × n_embd`）：整块归一化并把每一行读回来；
  - `logits_rows` 区（`rows × vocab`，只在**有 MTP 头**的 checkpoint 上分配）：
    整批行一次词表投影。投影的输入按 `n_embd` 跨步、输出按 `vocab` 跨步，现有
    的批量 kernel（`q8_matmul_tiled_dp4a.comp` 与 `q8_matmul_transposed.comp`）
    已经是这个写法，所以**不用改 shader**。
  - 两条采集是分开的：catch-up 只要 hidden（预填时不需要为一整批 prompt 行去读
    1.3 GB 的词表矩阵），验证才要 logits。
- **起草头现在也跑在设备上**：起草头是主栈之后的一个稠密块，有自己的注意力、
  自己的 FFN、自己的 norm 和**自己的 KV cache**。设备侧现在也录它：
  - 它的 KV cache 是设备 arena 里主栈之后的那一层槽位（`kv_k` / `kv_v` 多一
    层），起草头的注意力读写的是自己的槽位，不是目标的 key。
  - 它的 `eh_proj` 吃的是「归一化后的 embedding ‖ 归一化后的 hidden state」。
    设备没有 concat shader，所以**两个 norm 各写进同一个 buffer 的两半**，
    投影再按 `2 × n_embd` 的行宽读这一块——不用新增 shader，也不用把权重拆成
    两份上传。
  - 起草头的词表投影复用设备上**已有的** `output.weight`（checkpoint 没有给
    起草头自己的 `shared_head_head` 时，upstream 也是这么做的），所以不用再传
    一份 1.3 GB。
  - **catch-up 是一批行**：验证那一批已提交的位置在设备上是一遍起草头（多行的
    起草头注意力按行做因果遮罩），不是每行一遍。
  - 起草头的权重如果设备放不下（不支持的格式），起草头**留在 CPU 上**，目标仍然
    跑在设备上。
- **设备上的回滚只重放状态更新**：CPU 路径回滚时只重放循环状态（捕获投影后重放
  状态更新，见 PR #248）。设备侧现在也走这条路：chunk 在跑的时候把**每个循环层
  的投影**（投影后的 q/k/v、gate、beta/alpha）留在设备上的一份 capture 区里，回滚
  时把保存的循环状态上传回去，再用捕获的投影**只重放 conv + SSM scan**。
  - 捕获的是**投影**而不是层的输入：投影要读循环层的权重（48 层 × 65 MB ≈ 3.1 GB），
    是状态更新里贵的那一半。捕获输入的话，回滚得把投影重算一遍——实测那一半就占
    回滚的 122 ms（总共 137 ms）。捕获投影之后，回滚只跑状态更新本身。
  - 循环层的状态更新只吃它自己的投影，所以重放它就够了，不必重跑整个模型（更不必
    重跑 FFN 和输出投影）。代价从「一次完整前向」降到「一次状态更新重放」：Q4_0 档
    实测 **1.54 s → 0.02 s**（设备上的 137 ms → **20～26 ms**）。
  - capture 区只给**有 MTP 头**的 checkpoint 分配（每个循环层四个投影各一行槽位），
    Qwen3.8-27B 是 48 × 64 × (10240 + 6144 + 48 + 48) × 4 B ≈ 198 MB。
- **真模型验证**（Qwen3.8-27B Q4_0，`unsloth/Qwen3.8-27B-GGUF`，设备路径）：
  投机解码产出的 token 与 greedy **逐个相同**（16 个生成 token），接受率 0.50。
  同一模型在 CPU 上也逐个相同，接受率 0.60（Q4_0 的设备 kernel 与 CPU kernel
  舍入不同，所以两条路径的 greedy token 之间可能有一两个不同，这是量化档的
  既有现象，与投机解码无关）。
- **tiny 模型的单测**（`qwen35_mtp_speculative_matches_greedy_on_the_cpu` /
  `..._on_the_device`）：一个带 MTP 头、带循环层的极小模型，目标在 CPU 与设备
  两条路径上跑，投机解码的 token 必须与 greedy 逐个相同。fixture 的起草头被
  故意做成「提出一个目标永远不会选的 token」，于是**每一轮都被拒**，回滚与重放
  的分支必然被执行到。

**实测**（Qwen3.8-27B Q8_0，19 token 的 chat prompt，16 个生成 token，
`--mtp-draft 4`）：

- 起草头与 llama.cpp **逐轮同草稿**：每一轮的 4 个草稿都与 pinned llama.cpp
  `b96806d` 的 `llama-server --spec-type draft-mtp --spec-draft-n-max 4` 记的
  候选完全相同（第一轮 `[119721, 103722, 97889, 102768]`，接受计数 4/0/1/2/3
  也逐轮相同）。
- 接受率：本仓库 13/24 = 0.54，llama.cpp 10/19 = 0.53（同一个模型、同一个
  prompt、同一个 n_max）。
- 投机解码产出的 token 与 greedy **逐个相同**——这是回滚做对了的判据。

**CPU 上的性能：比 greedy 快 1.3 倍，还没有倍数收益**。这里有五条独立的账：

1. **批量前向曾经不比逐 token 前向便宜**：Q8_0 的 per-row kernel 每个激活行都要
   把权重矩阵重读一遍，而权重就是流量的主体，于是 `R` 行的批量前向要付 `R` 倍
   的权重流量。新的批量 kernel（`src/ops/kernel/q8_0/neon.rs`）把权重行留在
   寄存器里同时服务一组激活行，**逐位**复刻 per-row kernel 的算术（496/496 个
   投影逐位相同，最大差 0），预填从 5.23 s 降到 2.16 s，整段 greedy 生成从
   10.28 s 降到 6.59 s。两行以上的批次都走这条路径——三行（两个草稿的验证）原来
   因为一个 `n_rows >= 4` 的门槛掉回 per-row 路径，白白多付了一遍权重流量。
2. **批量 kernel 自己曾经是算力瓶颈**：它的整数点积走的是 widening 累加
   （`vmull_s8` + 成对加法，每条指令 4 个 int8 MAC），而 per-row 的 dispatch 在
   这台机器上选的是 `sdot`（每条指令 16 个 MAC）。也就是说，批量路径跑在它替换掉
   的那条路径的 1/4 指令速率上。改用同一个 `sdot` 之后（整数点积精确，分组方式
   不影响结果，批量路径仍然与 per-row 路径逐位相同），预填 2.16 s → 1.47 s。
   ⚠ 这里的判据是**运行时探测**：`is_aarch64_feature_detected!("dotprod")` 在这台
   机器上是 true，尽管 `/proc/cpuinfo` 里没有 `dotprod`（内核不列 ARMv9 隐含的
   扩展），所以不能照抄 cpuinfo 那一行。
3. **前向是访存瓶颈**：这个 checkpoint 的 Q8_0 权重一共 29 GB，一遍前向要把它们
   全读一遍；greedy 每个 token 一遍前向（≈290 ms/token，≈100 GB/s 的有效带宽），
   这已经是这台机器的内存带宽上限。所以批量前向再快也快不过「把权重读一遍」，
   投机解码的收益只能来自**少跑几遍前向**。
4. **回滚曾经把 5.6 GB 权重又读了一遍**：被拒绝的草稿会推进循环状态，回滚要把
   状态退回已接受的位置。原来的回滚拿捕获的层输入重跑整个循环层——包括投影
   （每层 86 MB）和输出投影（每层 31 MB），而后者的结果根本没人用。现在前向
   捕获**状态更新真正要吃的**那几行（投影后的 q/k/v，以及过了激活函数的
   beta/alpha），回滚只重放状态更新本身：一轮的回滚从 89 ms 降到 23 ms。
5. **一轮的固定开销**：起草头的 `N` 次前向（每次都带一次 1.3 GB 的词表投影：
   `output.weight` 是 248320 × 5120）、catch-up 的头前向、验证那一遍的词表行。
   现在只读用得到的词表行（catch-up 的行没人采样，验证在第一个不匹配处就停），
   一轮从 1.35 s 降到 0.85 s，回滚再降 0.07 s/轮。
6. **验证侧的词表投影曾经一行一次**：验证要知道目标在每个草稿位置会产出什么，
   所以要读那一批行的 logits，而每一行的投影都要把 1.3 GB 的 `output.weight`
   重读一遍。现在目标前向按批投影那一批行（批量 kernel 与 per-row kernel 逐位
   相同），一遍只读一次词表矩阵；catch-up 也不再跑草稿头的 FFN（它只写 KV
   cache，FFN 到不了 cache）。一轮省 0.03 s，整段生成省 5%。

合起来的实测（19 token chat prompt，生成 16 token，8 线程；这组数字叠在批量
Q8_0 kernel、`sdot`、便宜回滚与按批词表投影之上）。这台机器的负载会漂，所以对比
一律用**交替跑**的两个二进制，取中位数：

| 路径 | 整段生成 |
| --- | --- |
| greedy | 5.86 s（prefill 1.47 s + decode 4.39 s） |
| 投机，2 个草稿 | **4.28 s**（中位数；采样 4.24–4.29 s；接受率 0.83） |
| 投机，2 个草稿（没有按批词表投影） | 4.53 s（中位数；采样 4.50–4.57 s） |
| 投机，2 个草稿（连便宜回滚都没有） | 5.45 s（中位数；采样 5.38–6.35 s） |
| 投机，3 个草稿 | 4.96 s / 5.01 s（接受率 0.72） |
| 投机，4 个草稿 | 5.39 s / 5.51 s（接受率 0.54） |

即：**2 个草稿时比 greedy 快约 27%**（只算解码段是 2.81 s vs 4.39 s，1.56 倍）；
便宜回滚省掉 14%（5.45 s → 4.67 s），按批词表投影再省 5%（4.53 s → 4.28 s）。
草稿再多反而更慢（一轮的行数是线性涨的，收益是对数涨的，而且每个草稿都要
付一次 1.3 GB 的词表投影）。
llama.cpp 在同一台机器上没有这个收益（它的 MTP decode 262 ms/token，就是单
token decode 的量级）——差别在于它没有把 Q8_0 的权重读取在批次内共享。
一轮 34 GB 的流量里，目标前向占 29 GB（跑不掉），草稿头占 3.4 GB，catch-up
占 0.5 GB，词表投影占 3.9 GB（目标侧那遍已经按批做，一遍只读一次 1.3 GB 的
`output.weight`；草稿头的每个草稿仍要单独读一遍）。还能省的有一处：草稿头的
词表投影（每个草稿一遍 1.3 GB，而草稿之间是串行的——下一个草稿要用上一个草稿的
token，所以没法合并）。

**设备路径上的实测**（18 token 的 chat prompt，32 个生成 token，
`--compute vulkan`，8 线程；交替跑取中位数。这台机器的负载会漂，所以对比
一律交替跑）：

Qwen3.8-27B **Q8_0**（29 GB 权重）：

| 草稿数 | 轮数 | 接受率 | 目标前向次数 | prefill | decode | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| 0（greedy） | 31 | – | 31 | 0.7 s | 12.6 s | 13.3 s |
| 2 | 14 | 64.3% | 14 | 0.7 s | **8.1 s** | **8.8 s** |

Qwen3.8-27B **Q4_0**（16 GB 权重）：

| 草稿数 | 轮数 | 接受率 | 目标前向次数 | prefill | decode | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| 0（greedy） | 31 | – | 31 | 1.8 s | 12.1 s | 13.9 s |
| 2 | 13 | 73.1% | 13 | 1.8 s | **7.8 s** | **9.6 s** |
| 4 | 12 | 41.7% | 12 | 1.8 s | 9.3 s | 11.2 s |

即：两个权重档上，**2 个草稿的设备投机解码都比 greedy 快约 1.55 倍**
（decode 段）。4 个草稿接受率掉到 41.7%，多出来的轮次把收益吃掉一些。

（这台机器的背景负载会漂，所以上表的绝对值随时间变；对比一律交替跑，
取同一轮里的相对值。同一台机器上，起草头搬上设备之前是 12.3 s vs 9.1 s
（1.35 倍），起草头搬上设备之后是 12.3 s vs 8.4 s（1.45 倍）——起草头每步的
24 ms 词表投影是那 0.7 s 差的主要来源；再把回滚从 137 ms 降到 20 ms 之后是
12.1 s vs 7.8 s（1.55 倍）。）

**一轮里各部分的实测**（Q4_0 档，2 个草稿，13 轮，decode 7.8 s = 600 ms/轮）：

| 部分 | 每轮 | 占比 |
| --- | --- | --- |
| 目标前向（3 行） | 530 ms | 88% |
| 起草头 2 步（设备上） | 30 ms | 5% |
| catch-up（3 行） | 3 ms | 0.5% |
| 回滚（9/13 轮有拒绝） | 20～26 ms | 3.5%（按摊薄算） |

所以现在**目标前向本身是瓶颈**：它读 17 GB 权重却只跑出 32 GB/s，而起草头那次
词表投影读 1 GB 能跑出 100 GB/s——前向不是带宽瓶颈，是每层十来个 dispatch 的
串行开销（64 层 × ~0.8 ms/层）。要再往上得动 dispatch 的粒度（把 norm 融进
matmul 的 prologue、把残差 add 融进下一个 matmul……），那是个大重构。

另外，起草头在 CPU 上并不便宜：实测每步 24 ms、catch-up 每行 1.5 ms（Q4_0 档，
8 线程）——每一步都是一遍 1.3 GB 的词表投影。**起草头搬上设备之后**这一步几乎
不要钱了：Q4_0 档的设备投机解码从 9.1 s 降到 8.4 s（decode 段）。

**多行前向在设备上有多贵，取决于权重格式**——这条决定了投机解码在设备上有没有
收益：

- **Q8_0**：多行 matmul 走 tiled kernel（`q8_matmul_tiled_dp4a.comp`），**权重在
  行之间共享**，多一行几乎不花钱。验证那一遍是 3 行 ≈ 1 行的代价，于是「少跑几遍
  前向」的收益完整保留。
- **Q4_0**：原来只有逐行 GEMV（`q4_0_matmul.comp`：每个 `(输出行, token 行)`
  组合自己把权重行重读一遍，而且 32 个 MAC 全是标量），于是多行前向要付 N 倍权重
  流量，投机解码在设备上**没有收益**（打平）。
  现在补上了 Q4_0 的 tiled kernel（`q4_0_matmul_tiled_dp4a.comp`）：权重按
  `(输出列, k-block)` 读一次、在 tile 的多行之间共享，4-bit 解包后用打包点积。
  算术与逐行 kernel **逐位相同**（整数和精确，浮点部分保持 `(和 × 权重 scale) ×
  激活 scale`、逐块相加的顺序），新测试用同一份权重比 1～5 行逐位对拍。
  实测设备前向：1 行 0.39 s（保持逐行 kernel，tile 的 staging 在单行时是纯开销）、
  3 行 0.81 s → **0.51 s**、8 行 2.07 s → **0.82 s**。于是 Q4_0 上的设备投机
  解码从「打平」变成 **1.35 倍**。

**已知边界**：

- 起草头的**词表投影每个草稿仍要单独读一遍词表矩阵**（Q4_0 档的 `output.weight`
  是 Q6_K，约 1.04 GB；Q8_0 档是 1.27 GB）：草稿之间是串行的（下一个草稿要用上一个
  草稿的 token），没法合并成一批。这是 MTP 的算法本身如此，不是实现的取舍；它在
  设备上只占一轮的 5%，不值得动。
- 设备的**多行前向**对 Q8_0 与 Q4_0 都便宜了（两者都有 tiled kernel，权重跨行
  共享）；但 Q4_1 / Q5_0 / Q5_1 / Q4_K / Q5_K / Q6_K 档还没有，那些档位的多行
  前向仍然要付 N 倍权重流量，投机解码在设备上没有收益。
- 设备的**单行 decode 比 CPU 慢**：Q4_0 档实测 404 ms/token vs CPU 的 187 ms
  （8 线程，17 GB 权重），Q8_0 档 406 ms vs 274 ms。设备的优势在**多行**（3 行
  175 ms/行、8 行 103 ms/行，都比 CPU 快，tiled kernel 让多行共享一次权重读取），
  所以设备路径的价值在批量（预填、投机解码的验证），不在单行解码。
- 剩下的三块都是**大活**，按性价比排在后面：
  1. **per-row GEMV 的访存效率**：设备单行只跑到 44 GB/s（Q4_0）/ 74 GB/s
     （Q8_0），而 CPU 是 91 / 106 GB/s，设备自己的大词表投影能跑 104 GB/s——
     模型的 matmul 只跑到了设备自身能力的三四成。现在的 per-row kernel 是
     「一个 lane 负责一个输出列」，于是 64 个 lane 各读不同的权重行，访存不合并；
     tiled kernel 用共享内存 staging 解决了它，但只在多行时启用。要让单行也快，
     得换个读法，同时**保住每列的累加顺序**（否则破坏与 CPU 的逐位一致）。
  2. **算子融合**：把 norm 融进 matmul 的 prologue、把残差 add 融进下一个
     norm。前向里每层十来个 dispatch，64 层就是六百多个；但融合要么改归约顺序
     （norm 的 Kahan 修正树形归约是这个仓库与 CPU 逐位一致的基础），要么只融
     不改数值的那部分（add+norm），收益减半。风险与收益不对称，放最后。
  3. **其它权重档位的 tiled kernel**（Q4_1 / Q5_0 / Q5_1 / Q4_K / Q5_K /
     Q6_K）：纯覆盖面，加速不了手上的 checkpoint。
- CPU 上前向是访存瓶颈，投机解码的收益只有 1.4 倍（见上面的实测）；要多草稿
  才有倍数收益的话，得先让每个草稿的词表投影不再单独读一遍 1.3 GB。
- 设备路径的投机解码要求整批草稿（`1 + N` 行）装进一个 chunk（默认 64 行），
  否则报错：每一行的 hidden 与 logits 都得留在前向之后。
- 只有稠密 `qwen35` 装载 MTP 头；`qwen35moe` 的 nextn 走专家，是另一张图。
- TODO-069（MTP / DSpark 契约）在 PR #235 的分支上，
  `docs/develop/SPECULATIVE_DECODING.md` 由那个 PR 拥有，本条不重复它的内容。

**复现**：

```sh
# 本仓库：接受率 + 与 greedy 逐 token 相同
RMI_QWEN35_MODEL=<Qwen3.8-27B-Q8_0.gguf> \
RMI_QWEN35_PROMPT_TOKENS=248045,846,198,95826,110827,98419,108829,113672,119721,1710,248046,198,248045,74455,198,248068,271,248069,271 \
RMI_QWEN35_MTP_STEPS=16 RMI_QWEN35_MTP_DRAFTS=4 \
cargo test --locked --profile release-fast --features parity-trace --lib qwen35_mtp -- --ignored --nocapture

# 同一件事跑在设备上：加 --features vulkan 与 RMI_QWEN35_MTP_DEVICE=1
RMI_QWEN35_MODEL=<Qwen3.8-27B-Q4_0.gguf> \
RMI_QWEN35_PROMPT_TOKENS=248045,846,198,95826,110827,98419,108829,113672,119721,1710,248046,198,248045,74455,198,248068,271,248069,271 \
RMI_QWEN35_MTP_STEPS=16 RMI_QWEN35_MTP_DRAFTS=4 RMI_QWEN35_MTP_DEVICE=1 \
cargo test --locked --profile release-fast --features "parity-trace,vulkan" \
  --lib qwen35_mtp_speculative -- --ignored --nocapture

# 设备上的性能：交替跑 greedy 与 MTP，看 [pipeline-timing] 与 [mtp] 两行
target/release-fast/rust-model-inference --model <gguf> --prompt "..." \
  --max-tokens 32 --temp 0 --compute vulkan --threads 8 --mtp-draft 0
target/release-fast/rust-model-inference --model <gguf> --prompt "..." \
  --max-tokens 32 --temp 0 --compute vulkan --threads 8 --mtp-draft 2

# llama.cpp 参照：同一模型、同一 prompt、同一 n_max
llama-server -m <gguf> -md <gguf> --spec-type draft-mtp --spec-draft-n-max 4 -lv 5
# 然后用同样的 token 数组打 /completion，日志里的 "draft candidate" 就是草稿
```

**关联**：`src/models/qwen35/trunk/mtp.rs`、`src/models/qwen35/trunk/session.rs`、
`src/models/qwen35/trunk/forward.rs`、`src/models/qwen35/trunk/weights.rs`、
`src/models/qwen35/trunk/scratch.rs`、`src/ops/kernel/q8_0/neon.rs`、
`src/vulkan/qwen35.rs`、`src/compute/state.rs`、
`docs/develop/SUPPORTED_MODELS.md`。

### TODO-073: ERNIE-Image 的设备路径：K-quant 慢，Q8_0 快 2.8 倍

**状态**：✅ 已解决（2026-11-12）。K-quant 仍是已知缺口。

**结论**：ERNIE-Image 的设备投影**能不能赢，取决于权重量化格式和投影形状两件事**，
不是取决于模型。

| DiT 权重 | 规格 | CPU denoise | 设备 denoise | 结果 |
|---|---|---|---|---|
| Q4_K_M | 256×256 / 8 步 | 251.8 s | 559.5 s | **慢 2.2 倍** |
| Q8_0 | 256×256 / 8 步 | 219.2 s | **78.4 s** | **快 2.8 倍** |

Q8_0 的结果：与 CPU 的 PNG 差异 PSNR **69.78 dB**（max_abs 1/255），同一 seed
连跑两次逐位相同。

**两件事各占一半**：

**一、权重量化格式**。设备只有 Q8_0 有向量化 kernel —— `Q8_MATMUL_GROUPED_DP4A`
与 `Q8_MATMUL_TILED_DP4A` 吃设备 int8 dot-product ✓✓。K-quant 家族只有一个标量
kernel：它的**块缩放 int32 累加塞不进 int8 dot product** ✓✓（Q8_0 的量化把乘积
压在 int8 内 ✓✓），要吃 DP4A 得写一个「块缩放 + int32 提升」的 int8 dot
kernel —— 那是 TODO-032 量过的完整 shader 项目 ✓✓。

⇒ **模型层按权重量化格式选后端** ✓✓：Q8_0 的 DiT 走设备 ✓✓，K-quant 的 DiT 留在
CPU 范围 ✓✓。

**二、投影形状**（这一半是本条自己踩出来的）。ERNIE 的 DiT 原本**逐 token** 调用
投影 —— `text_proj`、`final_linear`、qkv、mlp 都是一行一次 ✓✓。一行一次在设备上
是「每行一次权重上传 + 一次 fence」✗✗，fence 的开销淹没计算 ✗✗：

| 路径 | Q8_0 DiT denoise |
|---|---|
| 单行投影允许上设备 | 624.6 s |
| 单行投影强制 CPU、整批上设备 | **78.4 s** |

⇒ ⇒ **单行投影强制 CPU** ✓✓（`disable_gpu_matmul_for_scope` ✓✓，底下的多线程
CPU kernel 不变 ✓✓），**整批投影走设备** ✓✓ ✓✓。

**仍然剩下的缺口**：K-quant 的 DiT 在设备上没有优势 ✓✓ ⇒ 要么给 K-quant 写设备
kernel（TODO-032 ✓✓），要么这类模型就该留在 CPU ✓✓。

**踩过的两个坑，记下来**：

- **共享内核自带设备 dispatch，模型层拦不住** ✗✗：`src/ops/kernel/q4_k.rs` 与
  `q8_0/parallel.rs` 在 `ops::gpu_matmul_active()` 为真时自己就走设备 ✗✗。
  模型层的门控只覆盖模型自己发起的投影 ✗✗。⇒ **单行路径要显式关掉** ✓✓。
- **64×64 / 1 步这类小规格测不出设备路径的真实表现** ✗✗：20 个 token 时，
  权重上传和 252 次 dispatch 的固定成本占主导 ✗✗，设备必然输 ✗✗。⇒ 设备路径的
  测量要用真实尺寸（256×256 / 8 步 ✓✓）✓✓。

**关联**：`src/models/diffusion/ernie_image/{gpu.rs,dit.rs,mod.rs}`、
`src/models/diffusion/ernie_image/text.rs`（文本编码器留在 CPU ✓✓）、
`src/ops/kernel/q4_k.rs`、`src/ops/kernel/q8_0/parallel.rs`、
[TODO-032](#todo-032-q4_kq5_kq6_k-在-gpu-上没有-dp4a-kernel8b-q4_k_m-比-cpu-慢-176-倍---已完成2026-11-23)。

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
[TODO-073](#todo-073-ernie-image-的设备路径k-quant-慢q8_0-快-28-倍)（同一套「按权重量化
格式选后端」的结论 ✓✓）。

### TODO-076: Z-Image 的 F16 DiT 档在设备路径上第二步全 NaN —— 根因是设备端没有 CPU 那份 1/128 的预缩放

**状态**：✅ **本轮的缺口已修**（2026-11-18）。F16 档的 DiT 现在能上设备；
**共享算子还差一份支持**（设备端要能对 FFN 中间量做缩放）。

**现象**（`models/z-image-gguf-mine/z-image-turbo-f16.gguf` ✓✓，128×128 / seed 42 ✓✓）：

| 规格 | CPU | 设备（`--gpu`） |
|---|---|---|
| 128×128 / 1 步 | 13.0 s，出图 ✓✓ | 3.9 s，出图，与 CPU 差 **58.29 dB** ✓✓ |
| 128×128 / 2 步 | 22.0 s，出图 ✓✓ | ✗✗ `Non-finite Z-Image predicted flow: len=4096, nan=4096` |
| 64×64 / 1 步 | ✓✓ | ✓✓ |
| 64×64 / 2 步 | ✓✓ | ✗✗ `len=1024, nan=1024` |

⇒ **不是分辨率相关，是步数相关** ✓✓：`RUST_GPU_DIAG=1` 把分界点钉死了 ✓✓ ——
第 1 步 `sigma=1.000` 正常，第 2 步 `sigma=0.003` 全 NaN ✓✓。

**怎么找到的** ✓✓（探针临时加在 `z_image/dit.rs` 上，测完已删 ✓✓）：

1. 第 1 步 CPU 与设备逐项**同量级** ✓✓：残差流 43.483765 两边一样 ✓✓、
   qkv 368.420319 对 368.420532 ✓✓、out_proj 112102.141 对 112102.156 ✓✓；
   **但 velocity 差 0.4%** ✓✓（4.892777 对 4.872861 ✓✓）。
2. 逐 block 对比 out_proj：**refiner（block 0/1）完全一致（0.00%）** ✓✓，
   **主栈第一层（block 2）就差 -7.35%** ✓✓ ⇒ 分叉在主栈 ✓✓。
3. `RUST_GPU_ATTENTION=0`（注意力回到 CPU）时 **qkv 与 out_proj 都一致** ✓✓
   ⇒ 分叉在**设备的 attention** ✓✓；attention 输出逐 block 对比：refiner 差 0.02% ✓✓，
   主栈第一层差 **-1.13%** ✓✓。
4. 第 2 步的逐层序列：**layer 4（主栈第一层）入口 tokens 有限（726.5）** ✓✓，
   调制有限 ✓✓、attention 输出有限（131.9）✓✓、out_proj 有限（30730）✓✓，
   **而 `ffn_w2` 是 `max_abs=279398, inf=53760`** ✗✗ ⇒ **inf 产生在 FFN 的下投影** ✓✓。

**根因** ✓✓：CPU 的 FFN 下投影写的是 `linear_into_scaled(.., 1.0 / 128.0)` ✓✓ ——
激活**先缩小再舍入到 F16** ✓✓，而**舍入是有范围的** ✓✓；
设备端 `record_ffn` 记 W2 时**没有这份预缩放** ✓✓ ⇒ 激活按原样舍入 ⇒
第 2 步的 FFN 中间量约 **3.6e6** ✓✓，越过 F16 的 **65504** ✓✓ ⇒ **inf** ✓✓ ⇒
下一层的 tokens 带着 inf ✓✓ ⇒ 再一步变成 NaN ✓✓ ⇒ flow 全 NaN ✓✓。

⇒ **矩阵乘法是线性的** ✓✓，缩放输入不改变结果、只改变舍入前的量级 ✓✓ ——
而量级正是要改的东西 ✓✓。

**本轮改了什么** ✓✓：主栈的 **W2 投影不绑设备** ✓✓，落回 CPU 行路径
（CPU 路径自带那份 1/128 ✓✓）；其余四个投影照常上设备 ✓✓。
⇒ **F16 档现在 128×128 / 2 步 CPU 22.0 s → 设备 7.4 s（快 3.0×）** ✓✓，
与 CPU 的 PNG 差 **58.33 dB**（max_abs 2 ✓✓），不再有 NaN ✓✓；
严格 `--compute vulkan` 档同样出图 ✓✓（`backend=partial mode=vae` ✓✓）。
⇒ Q8_0 档不受影响 ✓✓（128×128 / 2 步 denoise **1.85~1.87 s** ✓✓，三次一致 ✓✓）。

**还差什么** ✓✓：

1. **共享算子**：设备的浮点 matmul 要能接住「带预缩放的中间量」✓✓ ⇒
   具体缺口是**设备端没有缩放激活的入口** ✓✓（`record_ffn` 记 W2 时只能原样上传 ✓✓），
   补上以后 FFN 的下投影也能留在设备上 ✓✓。
2. **F32 档的加载缺口已修** ✓✓：`z-image-turbo-f32.gguf` 也在 `models/z-image-gguf-mine/` ✓✓，
   但它原先**加载不了** —— `validate_dit` 把张量的格式**写死**了 ✓✓（bias/norm 一组要 F32 ✓✓、
   矩阵一组要 F16 ✓✓），于是加载时就报错：`Invalid tensor cap_embedder.1.weight:
   shape [2560, 3840] type F32; expected [2560, 3840] F16` ✓✓。
   ⇒ **那是加载器缺口，不是设备缺口** ✓✓，与 Qwen-Image-2.1 那个「格式该由张量自己声明」
   是同一类问题 ✓✓（[TODO-075](#todo-075-qwen-image-21-的基础版设备路径--现在能跑了但与-cpu-的差异和那个偶发的首轮差异都还没定位) ✓✓）。
   ⇒ **已修** ✓✓：校验按张量自己声明的格式来 ✓✓（`validate_dit` 的矩阵组接受 F16|F32 ✓✓、
   `require_matrix` 接受 F16|Q8_0|F32 ✓✓），加载按 dtype 分派 ✓✓
   （`linear_into` 新增 F32 分支，走 `F32Kernel` + `forward_f32_rows_dispatch` ✓✓，
   scale 的约定与 F16/Q8_0 两支一致：先缩放输入、输出再除回来 ✓✓；
   `force_f32_linear_into` 也按 dtype 读，F32 直接按 f32 读而不是从 F16 放宽 ✓✓）。
   ⇒ **但这个「F32 档」其实是混合格** ✓✓：453 个张量 = **F32 271 + Q8_0 180 + F16 2** ✓✓ ——
   180 个 Q8_0 是**主栈** 30 层 × 6 个矩阵（qkv/out/w1/w2/w3/adaLN_modulation.0 ✓✓），
   F32 的是 **refiner**（`context_refiner.*` ✓✓）与两个 embedder（`cap_embedder.1` / `x_embedder` ✓✓），
   2 个 F16 是 `cap_pad_token` / `x_pad_token` ✓✓
   ⇒ **没有哪一档的主栈是 F32** ✓✓ ⇒ 「F32 档的主栈上设备」这件事压根不存在 ✓✓
   （Q8_0 档与 F32 档的主栈是同一份 Q8_0 ✓✓，F32 档只把 refiner 与 embedder 换成了 F32 ✓✓）。
   ⇒ 实测（128×128 / 2 步 / seed 42 ✓✓）：CPU denoise **13.4~15.4 s** ✓✓，
   设备（`--gpu`）denoise **5.18~5.37 s** ✓✓，严格 `--compute vulkan` 同样出图 ✓✓
   （`backend=partial mode=vae` ✓✓）；CPU 与设备的 PNG 差 **33.10 dB** ✓✓，
   与 Q8_0 档 CPU 的差 **29.17 dB** ✓✓（两份文件只差 refiner/embedder 的精度 ✓✓）。
   ⇒ **设备端还差 F32 的绑定** ✓✓（`bind_block_weights` 的 `_ => continue` ✓✓）：
   它的主栈是 Q8_0 所以照常上设备 ✓✓（`RUST_GPU_DIAG=1` 量到 `projections=150` ✓✓），
   但 refiner 的 F32 矩阵留在 CPU ✓✓；设备其实有 BF16/F32 的转置浮点 matmul ✓✓，
   要用它需要主机侧把 F32 权重转置后再传 ✓✓（共享算子的布局约定 ✓✓）。
3. **设备 attention 与 CPU 差 ~1%** ✓✓：这是**与 F16 无关**的差异 ✓✓ ——
   Q8_0 档的设备路径同样有它（PSNR 49.7 dB ≈ 1% 相对误差 ✓✓），
   根因在共享的 attention kernel ✓✓，本轮没有动它 ✓✓。

**顺带记一条方法论** ✓✓：**设备路径的耗时波动很大** ✓✓ —— 同一规格、同一二进制，
Q8_0 档 128×128 / 2 步的 denoise 量到过 **1.86 s / 3.37 s / 8.35 s** ✓✓ 三次 ⇒
⇒ **性能数字必须多次测量** ✓✓，单次读数不能写进文档 ✓✓
（本轮所有引用的数字都重测过三次 ✓✓）。

**验收**：Z-Image 的 F16 档在 `--gpu` 下出图且与 CPU 的 PSNR ≥ 40 dB ✓✓（58.33 dB ✓✓）；
F16 主栈的四个投影在设备上跑完一步且结果有限 ✓✓；FFN 的下投影留在 CPU ✓✓；
F32 档能加载并出图 ✓✓（CPU 13.4~15.4 s ✓✓ / 设备 5.2~5.4 s ✓✓，
与 Q8_0 档 CPU 的差 29.17 dB ✓✓ —— 只差 refiner/embedder 的精度 ✓✓）。

**关联**：`src/models/diffusion/z_image/dit.rs`（`bind_block_weights` ✓✓、
`f16_projections_enabled` ✓✓）、`src/models/diffusion/z_image/dit_gpu.rs`
（`record_ffn` ✓✓、缺预缩放的地方 ✓✓）、
[TODO-073](#todo-073-ernie-image-的设备路径k-quant-慢q8_0-快-28-倍)（同一套「按权重量化格式选后端」的结论 ✓✓）。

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
[TODO-076](#todo-076-z-image-的-f16-dit-档在设备路径上第二步全-nan--根因是设备端没有-cpu-那份-1128-的预缩放)（同一套设备路径的其它缺口 ✓✓）。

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

**实测代价**（NVIDIA GB10，aarch64；一步 / 32768 高斯 / seed 42 / avocado 样图；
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

**它一次都没判定过**：GB10 上 14 次设备运行、AMD RADV 上 1,273 次提交，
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

### TODO-080: aarch64 的 Q4_K 有两套互不相同的实现，GPU 落在中间 — ✅ 已完成（2026-12-01）

**状态：Q4_K / Q5_K 已修复并验证**（2026-12-01，aarch64 实测 + x86 交叉编译执行
验证）。Q4_K 与 Q5_K 的 GPU 路径现在与**本机**的 CPU 内核逐位一致 —— 普通路径、
cooperative 路径、tiled DP4A 路径三条都一致；而且**不再按架构分叉**：CPU 侧的
AVX2 与 NEON 两个内核现在实现同一套「规范顺序」，GPU 只有一份 shader。

Q2_K / Q3_K / Q6_K 仍未一致，另立 [TODO-081](#todo-081-aarch64-的-q2_kq3_kq6_k-仍与本机-cpu-内核不逐位一致)。

#### 原条目的记录（2026-11-30）

2026-11-30 在 aarch64 上跑全量 lib 套件时发现，与 #281 的
Q4_K/Q5_K tiled DP4A 路径相关。**这是 main 上已存在的问题，不是 TODO-036
引入的**：在 `5214caef` 上单独跑同一个测试，失败数字完全一样。

**现象**：合成权重（Q4_K，n_in=1024，rows=4）下，GPU 输出与 CPU 的
`vec_dot_q4k_q8k` **872/2048 不同**，最大差 **416 ULP**（绝对差 1.14e-5）——
不是舍入差，是算法不同。

**三方的关系**（同一批数据）：

| 比较 | 不同数 | 最大 ULP |
|---|---|---|
| GPU vs aarch64 的 NEON 参考 | 872/2048 | 416 |
| GPU vs 标量参考 | 1566/2048 | 4096 |
| **aarch64 的 NEON 内核 vs 标量参考** | **1586/2048** | **3680** |

⇒ 根因是 **aarch64 上有两套互不相同的 Q4_K 实现**：
`vec_dot_q4k_q8k` 在 aarch64 上派发到 `neon_k::vec_dot_q4k_q8k_neon`
（`src/ops/quant/mod.rs`），而标量/AVX2 版本是另一套归约；基线里
`ops::quant::neon_k::tests::q4k_neon_matches_scalar_multi_block` /
`_single_block` 两条失败说的就是这件事。GPU 的 Q4_K 路径用
`push[14] = 1`（`src/vulkan/ops.rs` 的 aarch64 分支）切到「每块先整数归约」
模式，本来是为了跟 NEON 内核对齐，但两边的**结构**仍不同。

**为什么它现在才炸**：`#281` 的 `q4_k_matmul_tiled_dp4a.comp` 注释里明写
「must match `vec_dot_q4k_q8k_avx2` bit for bit」，即它转录的是 **x86 AVX2**
的 CPU 内核（8 lane f32 fma + `hsum_ps` 宽对树）。在 aarch64 上 CPU 内核是
NEON 版 ⇒ 新的 tiled 路径与 CPU **结构上**就不可能一致。该路径默认关闭
（`RMI_GPU_KQUANT_TILED=1` 才开），但 `ops.rs` 里那句注释「the shaders are
bit-exact against the CPU AVX2 kernels either way」在 aarch64 上是错的
（对的是 AVX2 内核，不是本机内核）。

#### 三处更正（2026-12-01 实测）

1. **归因错了**：失败的不是 `#281` 的 tiled DP4A 路径，而是**默认的普通路径**
   （`q4_k_matmul.comp`）。`src/vulkan/matmul_iq.rs` 的
   `q4_k_tiled_tail_chunk_bitwise` 走的是普通路径（`RMI_GPU_KQUANT_TILED`
   默认关闭），实测失败 872/2048 —— tiled 路径当时根本没被这个测试碰到。
   把 `RMI_GPU_KQUANT_TILED=1` 打开后，失败数字变成 0/2048（新的 NEON 转录
   之前是同样的 872/2048，说明它也是错的）。
2. **「每块先整数归约」模式确实存在，缺的是项的顺序**：普通路径的 NEON 模式
   （`push[14] = 1`）把 main 项与 min 项**先相加**再累加，而 CPU 的 NEON 内核
   是**先减 min 项、再加 main 项**（两次独立的舍入）⇒ 差 1 ULP。整数部分
   （`main_sum`、`min_sum`）两边完全一致，差的只有这两步浮点运算的**次序**。
3. **rows=1 走的是另一个 kernel**：`token_rows == 1` 时 `record_linear_dispatch`
   换成 cooperative kernel（`q4_k_matmul_cooperative.comp`），它的 NEON 模式有
   **同样的项顺序问题**，而且 **Q5_K 的 cooperative kernel 根本没有 NEON 模式**
   （只有 x86 结构）⇒ rows=1 的 Q5_K 与 CPU 差得更多。这一条只有把 rows=1
   单独测才看得出来：rows≥2 全对、rows=1 全错，而两者用的是不同的 shader。

#### 第二阶段：统一到一份「规范顺序」（2026-12-01）

第一阶段（`#293` 的前三个提交）是**按架构分叉**修的：aarch64 用一份转写、
x86 用另一份，shader 按 `cfg!(target_arch)` 在编译期选 slot。这能修好「GPU 与
**本机** CPU 不一致」，但留下了两个问题：

* GPU 侧要维护**两份** K-quant shader（`*_neon.comp` 与原文件），改动要同步两
  遍，而两遍的差别只是 F32 运算的**次序** —— 这种差别肉眼 review 看不出来，
  只有逐位比较能查。
* CPU 侧仍是**两套**内核（AVX2 8-lane 宽对树 vs NEON 单累加器），它们彼此**不
  逐位一致**。于是「GPU 对上谁」这个问题没有答案：x86 上 GPU 对 AVX2，
  aarch64 上 GPU 对 NEON。

第二阶段的做法是**反过来定规范**：先在 CPU 侧定一份两边都实现的「规范顺序」，
GPU 再去转录它，于是**只有一份 shader**、**没有架构分支**。

**规范顺序 = i32-first**（`src/ops/quant/kquant_i32_first.rs`，与平台无关）：

* 每 super-block 先在**整数**里把 8 个 group 的 scaled 乘积精确求和
  （整数和与 SIMD 宽度无关 ⇒ 任何宽度算出同一批 bit），再乘 scale、逐块累加；
* **min 修正先减**、**main 项后加**，各自独立舍入（不融合）；
* Q5_K 另有 4 个 position class 的 f32 累加器（用 fused multiply-add）+ 一个
  独立的 correction 累加器，收尾用成对树 `((s0+s1)+(s2+s3))`。

这份参考实现的**可执行定义**是：它与**现有** aarch64 NEON 内核**逐位一致**
（本机实测），所以它不是新发明，而是把已有内核用普通 Rust 写出来。

**CPU 侧的改动**：

| 内核 | 改动 |
|---|---|
| aarch64 NEON | 不动（本来就是规范顺序；它是这份规范的事实来源） |
| x86 AVX2（Q4_K） | 改成规范顺序：单累加器 + 每块先整数求和 + min 先减 main 后加 |
| x86 AVX2（Q5_K） | 改成规范顺序：4 个 class 累加器（fma）+ 独立 correction |
| 标量 | 不动（它是 llama.cpp 对齐的参考；oracle 全跑 `RMI_SCALAR=1`） |

AVX2 改写后**浮点工作量变少**：8-lane 向量 fma + 末尾宽对树 ⇒ 1 次标量 fma，
末尾树消失。

**x86 的 CPU 数值会变，aarch64 的不会**：AVX2 改写成规范顺序后，x86 上 CPU 的
结果不再与 `main` 逐位相同（aarch64 上 CPU 一个字节都没动，因为 NEON 内核本来
就是规范顺序的事实来源）。长文本的 greedy 解码因此可能在某个 token 上分叉：
2026-12-03 在 x86_64 上实测，同一个 prompt（96 token）下 `main` 的 CPU 输出与
本分支的 CPU 输出在第一句之后就分叉——两边都是通顺的文本，只是选词不同。

**x86_64 + NVIDIA L20 的复核**（2026-12-03，真权重 `Qwen3-0.6B-Q4_K_M.gguf` /
`Qwen3-0.6B-Q5_K_M.gguf`，取自 ModelScope `unsloth/Qwen3-0.6B-GGUF`）：

| 检查 | 结果 |
|---|---|
| `vulkan::matmul_iq::gpu_cpu_parity` | 9 passed / 0 failed；Q2_K / Q3_K / Q4_K / Q5_K / Q6_K 的投影 GPU↔CPU **逐位一致**（q6_k 151936 行） |
| `q4_k_tiled_all_shapes_bitwise` | 四种形状 × rows=1/4 全部 0/N differ |
| `q4_k_tiled_tail_chunk_bitwise` | n_in=3072 尾块：Q4_K / Q5_K 各 0/16192 differ（rows=253） |
| `q5_k_tiled_gpu_matches_cpu_bitwise` | 607744 个值逐位一致 |
| E2E `Qwen3-0.6B-Q4_K_M --compute vulkan --kv-cache f16` | 与同次运行的 CPU 输出逐 token 相同；`vk_ops_check` 的 K-quant 算子 `max_abs=0.000e0` |

**GPU 侧的改动**：

* 普通路径（`q4_k_matmul.comp` / `q5_k_matmul.comp`）：删掉 `push[14]` 的模式
  分支，只留规范顺序那一支。
* cooperative 路径（`q4_k_matmul_cooperative.comp` /
  `q5_k_matmul_cooperative.comp`）：同样删掉模式分支。
* tiled DP4A 路径：`*_neon.comp` 的内容**取代**原文件（那份本来就是规范顺序
  的转录），`_neon` 文件删除 ⇒ 算子表从 94 回到 **92**，`cfg!(target_arch)` 选
  slot 的分支删除。
* `src/vulkan/kquant_neon_parity.rs` → `src/vulkan/kquant_parity.rs`：对照的
  对象从「本机 NEON 内核」改成**规范顺序参考实现**，且去掉
  `target_arch = "aarch64"` 限制 ⇒ x86 CI 也能跑这条转录检查。

#### 第三处更正：#293 的 cooperative 路径把 barrier 放在非统一控制流里

第二阶段开工时先跑了一遍 `vk_ops_check --formats q5_k --rows 4`，**失败**：
`rows=4 slot=0 index=32 batched=0xc2645c5c single=0xc490d7f8` —— 两条 GPU
路径（普通路径与 cooperative 路径）差了 20 倍，不是舍入差。

**这不是第二阶段引入的**：`git stash` 掉第二阶段的全部改动，回到 #293 的
提交 `cfdf85b1`，同一条命令同样失败；而 main（`2599e25e`）通过 ⇒ **#293 的
第一个提交 `1750fdb5` 引入了这个回归**。

**根因**：#293 给 **Q5_K 的 cooperative** kernel 新增的「NEON 模式」把
`barrier()` 放在了 `if (valid_row)` **里面**：

```glsl
if (valid_row) {
    ...
    if (pc.input_sum_word == 1u) {
        main_parts[invocation] = partial;
        barrier();                       // <- 非统一控制流里的 barrier
```

`valid_row` 因 invocation 而异（一个 workgroup 的 64 个 invocation 覆盖 8 行，
行数不够时后面的行没有行可算）⇒ **部分 invocation 执行 barrier、部分不执行** ⇒
同步错乱，`main_parts` 里读到的是别的 super-block 残留的值。Q4_K 的
cooperative kernel 里 barrier 恰好在 `valid_row` 之外，所以 Q4_K 没炸 ——
**Q4_K 的正确是巧合，不是设计**。

**修法**：把 shared memory 的写入与 barrier 一起移出 `valid_row`，并让没有
自己那一行的 invocation 写 0：

```glsl
main_parts[invocation] = valid_row ? partial : 0;
barrier();                               // <- 统一控制流
```

两个 cooperative kernel 现在都是这个写法。

**这个回归为什么 CI 没抓到**：`vk_ops_check` 是 example，CI 只编译它、不运行
（需要 Vulkan 设备）；而 #293 的验证只查了「Q5_K rows=1」（走 cooperative 路径
的**成功**用例），没查 rows=4（普通路径与 cooperative 路径的**一致性**）——
两者不一致时，只有把两条路径放在一起比才会露出来。

#### 修完的实测

aarch64（本机，真 GPU 设备）：

| 检查 | 修前 | 修后 |
|---|---|---|
| Q4_K 合成权重 rows=4（普通路径） | 872/2048 不同 | **0/2048** |
| Q4_K 真实权重 rows=1 / rows=4（cooperative 路径） | 898/2048 不同 | **0/2048、0/8192** |
| Q5_K 合成权重 rows=1（cooperative 路径） | 与 CPU 不一致 | **0/512** |
| Q4_K / Q5_K tiled DP4A（`RMI_GPU_KQUANT_TILED=1`） | 与 CPU 不一致 | **0/2048、0/16192** |
| 全量 lib | 23 failed | **22 failed**（零新增，且 `q4_k_tiled_tail_chunk_bitwise` 由失败转为通过） |

第二阶段（统一到规范顺序）之后的实测：

| 检查 | 结果 |
|---|---|
| `vk_ops_check --all-formats --rows 4`（普通路径 vs cooperative 路径） | 全格式通过；Q4_K 与 Q5_K 的 `max_abs=0`（逐位一致） |
| `vulkan::matmul_iq::gpu_cpu_parity`（真模型权重，真 GPU） | **9 passed / 0 failed**；Q4_K/Q5_K 的 rows=1/rows=4/尾块全部 `0/N differ` |
| 全量 lib | **1993 passed / 22 failed**，与基线失败集**零新增** |
| 真模型端到端（Qwen3-0.6B-Q4_K_M，CPU vs Vulkan） | CPU 侧输出与基线**逐 token 相同**（数值未变）；GPU↔CPU 的 logits 相对 L2 从 **1.427194e-1** 降到 **6.678198e-2**（缩小 2.14 倍），仍超合同门限 5e-2 |

**关于最后一行**：K-quant 的**投影**现在逐位一致了，剩余的 GPU↔CPU 差异来自
K-quant 之外的算子（attention 的归约顺序、softmax 等，见
[TODO-036](#todo-036-的-close-out-2026-11-30)）。合同门限（5e-2）超得不多，
但**本条目不负责把它压下去** —— 那是 TODO-036 的范围。

CPU↔GPU 的**文本**输出在两个分支上都会分叉（例如 "Water boils at" 这条
prompt，CPU 与 Vulkan 在第 8 个 token 后就不同），这在 main 上**同样**存在
（基线的 Vulkan 输出是 "...at standard atmospheric pressure."，本分支是
"...at standard atmospheric pressure. At higher pressures..."）⇒ 不是本条目
引入的，而是 greedy 解码在浮点尾数上的分叉。

x86_64（交叉编译后用 qemu 执行，AVX2/FMA 可用）：

| 检查 | 结果 |
|---|---|
| `q4k_avx2_matches_the_i32_first_order`（AVX2 vs 规范顺序，逐位） | **通过** |
| `q5k_avx2_matches_the_i32_first_order`（AVX2 vs 规范顺序，逐位） | **通过** |
| `q4_k_shader_arithmetic_matches_the_shared_order`（转录 vs 规范顺序，逐位） | **通过** |
| `q5_k_shader_arithmetic_matches_the_shared_order`（转录 vs 规范顺序，逐位） | **通过** |
| `q4k_shared_order_is_close_to_the_scalar_kernel`（规范顺序 vs 标量，容差 1e-3） | **通过** |
| `q5k_shared_order_is_close_to_the_scalar_kernel`（规范顺序 vs 标量，容差 1e-3） | **通过** |
| 全量 lib（排除 qemu 的 TCG 不支持的 AVX512 模块） | 1929 passed / 24 failed，与 main 的**失败集完全相同**（零新增、零减少） |

⇒ x86 的 AVX2 内核与 aarch64 的 NEON 内核现在**逐位一致**（都等于规范顺序），
GPU 也等于它们。这是本条目第一次有跨架构的结论。

**规范顺序 vs 标量内核**：标量内核是 llama.cpp 对齐的那个，它与规范顺序**不逐位
一致**（标量每组一个 f32 累加器、最后才把八个加起来；规范顺序先在整数里求和、
每块舍入一次），差的正是最后几位。但两者必须**数值接近** —— 这条检查是「计算
正确性」的独立证据：一条只与 NEON 内核对齐的参考实现，只能证明「参考与实现互相
一致」，证明不了顺序本身对（一个错的 scale 或错的分组同样自洽）。

**权重数据**：这些测试用的 f16 权重必须落在**可用范围**里 —— 原始字节流不行：
65536 个 f16 位型里有一半是 inf/NaN，剩下的跨 2^-24 到 2^15，拿来当权重会让点积
溢出成 NaN，而 NaN 说明不了任何归约顺序的事。

**与 TODO-036 的关系**：无。本条目属 K-quant 的 GPU↔CPU 位对齐，与
rms_norm / softmax 的归约顺序无关；TODO-036 的结论不依赖它。

### TODO-081: aarch64 的 Q2_K/Q3_K/Q6_K 仍与本机 CPU 内核不逐位一致

2026-12-01 在 aarch64 上实测（合成权重，n_in=1024、rows=4、n_out=128，
Q4_K/Q5_K 之外的三个 K-quant 格式）：

| 格式 | 本机 CPU 内核 | GPU shader 转录的是 | 不同数 | 最大 ULP |
|---|---|---|---|---|
| Q2_K | 标量内核（aarch64 上没有 NEON 变体） | AVX2 结构 | 380/512 | 1 |
| Q3_K | 标量内核（同上） | AVX2 结构 | 400/512 | 1 |
| Q6_K | **NEON 内核**（`vec_dot_q6k_q8k_neon`） | 可移植结构（`push[14] = !has_avx2_fma()`） | 354/512 | 18 |

⇒ 三个格式都**不是**逐位一致（Q2_K/Q3_K 差 1 ULP，Q6_K 差 18 ULP）。

**为什么还留着**：

* **Q2_K / Q3_K**：本机 CPU 用的是**标量**内核（`vec_dot_q2k_q8k_scalar` /
  `vec_dot_q3k_q8k_scalar`，aarch64 上没有 NEON 变体），而 GPU 的 shader
  转录的是 **AVX2** 内核的结构。要对齐，得给这两个格式写一份「标量结构」的
  转录，或让 aarch64 的 CPU 内核与标量逐位一致（基线里那两条
  `q4k_neon_matches_scalar_*` 说的就是同一类问题）。
* **Q6_K**：本机 CPU 用 **NEON** 内核，而 GPU 走的是**可移植**模式
  （`push[14] = u32::from(!has_avx2_fma())`，为的是配合「模八整数流 + 不融合
  加法」的可移植内核）。要对齐，得给 Q6_K 再写一份 NEON 结构的转录。

**影响面**：Q2_K/Q3_K/Q6_K 的 GPU 路径在这台机器上**不是逐位一致**的；输出
本身是正确的（差 1–18 ULP，不崩溃、不出乱码），但「Q4_K/Q5_K 之外的 K-quant
在 GPU 上与 CPU 逐位一致」这句话现在**不成立**，不要那样写。

**与 TODO-080 的关系**：TODO-080 收的是 Q4_K / Q5_K（两个格式、三条 GPU 路径
——普通路径、cooperative 路径与 tiled DP4A 路径）；本条目是剩下三个格式。

TODO-080 第二阶段确立的「规范顺序」（i32-first，见
`src/ops/quant/kquant_i32_first.rs`）给了这三个格式一条可复制的路子：把本机
CPU 内核的结构（Q2_K/Q3_K 是标量结构、Q6_K 是 NEON 结构）写成一份**与平台
无关**的参考实现，再让 CPU 内核与 GPU shader 都对着它对齐。但这三个格式的
CPU 内核各自只有一种实现（标量 / NEON），没有「两个架构各一种」的矛盾要
消，所以做法与 TODO-080 不同：不是统一两份，而是**把现有那一份**定成规范。
本条目还没做。


### TODO-082: K-quant 的 CPU 侧 parity 模拟只覆盖 tiled shader，默认 row 与 cooperative 两条路径没有对照 — ✅ 已完成（2026-12-05）

**状态：已完成**（2026-12-05）。两层，互补：

* `src/vulkan/kquant_parity.rs` 的模拟矩阵是 Q4_K/Q5_K × {row, cooperative, tiled} 六份
  shader，每份逐位等于 `kquant_i32_first.rs` 的规范顺序，并且每份的 F32 语句序列都与
  shader 源码绑定——改一条语句测试就红。它管的是**舍入顺序**。
* 设备测试 `k_quant_gpu_matches_cpu_bitwise_on_synthetic_weights` 让真 shader 跑合成权重，
  不依赖模型文件、不跳过软件 Vulkan。CI 的 `vulkan` job 在 Lavapipe 上跑它两遍（默认一遍、
  `RMI_GPU_KQUANT_TILED=1` 一遍），六份 shader 都到。它管的是源码绑定看不见的**整数部分**：
  取错 nibble、用错 scale、`qh` 的位对应错、尾块寻址错。

#### 完成记录（2026-12-05）

动了三处：`src/vulkan/kquant_parity.rs`（转写、绑定、测试向量）、`src/vulkan/matmul_iq.rs`
（新测试，外加两处注释更正）、`.github/workflows/ci.yml`（一步），以及 `src/vulkan.rs` 里
模块声明的一行（见下面「只给测试用」）。shader、SPIR-V、非测试代码的逻辑都没改。

**做了什么**：

- **转写**：row 两份（`q4_k_matmul.comp` / `q5_k_matmul.comp`）的整数部分按 shader 的 lane
  布局重放——每个 lane 持有每个 32 值组里的 4 个位置；Q4_K 的一个 word 同时装着一对组的
  低 / 高 nibble，Q5_K 的第 5 位来自 `qh`——F32 语句逐条照抄。cooperative 两份等于 row 的
  转写：八个 lane 交换的是同样的整数，之后执行的是同样的语句，所以写成带说明的薄包装。
  tiled 两份只改名（`q4_k_tiled_shader_dot` / `q5_k_tiled_shader_dot`），函数体没动。
- **源码绑定**：`float_statements` 按顺序取出每份 shader 里所有涉及 F32 的行，测试断言它与
  转写时固定的语句序列完全相同（六份分别是 12 / 14 / 15 / 22 / 20 / 24 条）。失败消息指出
  是第几条、现在读作什么。
- **变异测试**：对每份 shader 施加会改变累加顺序的改动——交换两条加法、把乘法融进加法、
  先把 lane 转成浮点再求和、重新结合两个乘积——共 22 处，绑定都必须变红。
- **被固定的语句确实决定位值**：每种被打乱的顺序都要在至少一个测试向量上与规范顺序逐位
  不同，否则绑定固定的就是一句摆设。为了做到这一点踩了三个坑，都记在测试的注释里：
  - 差异会在中途出现、又在结尾前「愈合」。只比较整条向量的最终值时，「主项融合」在
    seed 1–5 上都与规范顺序相同；逐个前缀（1 到 16 个 super-block）比较，6 个 seed 里
    才有 13 处不同。所以测试比较每一个前缀。
  - 「每条 lane 先转 F32 再求和」在随机数据上看不出来：每条 lane 的部分和与浮点累加都
    小于 2^24 时两种做法都是精确的。要一个饱和向量（nibble 全 15、scale 全 63、激活全
    127，再压低两个 nibble）才差出 1 ulp。
  - 余量最薄的是「两个乘积重新结合」：约 1% 的 super-block 上才改变舍入。
- **NaN 不能逐位比**：原始随机字节流里 1/32 的 f16 是 inf 或 NaN。seed 4 的 `dmin` 是个
  sNaN 时，参考实现得到 `-NaN`、转写得到 `+NaN`。两段源码的语句相同，但 LLVM 把转写里的
  「加上取负后的项」编成了 `vsubss`（减去未取负的项），而参考实现里取负是独立的一步；
  x86 的减法不翻 NaN 的符号位，IEEE 754 也不规定运算产生的 NaN 的符号。所以原始字节流
  那一族按「相同，或两边都是 NaN」比，有限 scale 那一族严格逐位（并断言结果有限）。
- **设备测试**：`matmul_iq.rs` 的 `k_quant_gpu_matches_cpu_bitwise_on_synthetic_weights`。
  权重来自 `kquant_parity::vectors`（测试专用的合成权重，f16 scale 都是有限值）。rows=1
  走 cooperative，rows=4 走 row；设了 `RMI_GPU_KQUANT_TILED=1` 之后两遍都走 tiled。三种
  行宽——256（单个 super-block）、2048（刚好一个满块）、3072（8 + 4，带尾块）——列数 250
  （不是 8 的倍数，最后一个 workgroup 不完整）。
- **Lavapipe 上 Q5_K 不逐位**：Q4_K 在 llvmpipe 上条条路径逐位；Q5_K 在 `n_in=2048` 上有
  119/250（cooperative）、416/1000（row）个值与 CPU 不同，差 1–16 ulp（`n_in=256` 时逐位：
  只有一块时 `fma(a, b, 0)` 与先乘后加相同）。llvmpipe 把 `fma(a, b, c)` 编成先乘后加：
  它的输出与 CPU 的「不融合」算法逐位比，256/256、1024/1024 全等；相对「各项绝对值之和」
  的偏差最大 1.1e-7。所以软件设备上只有 Q5_K 给容差——各项绝对值之和的 2^-20，比实测高
  约 8 倍——其余一律逐位。「shader 里保留 fma」归源码绑定管。
- **`kquant_parity` 模块改成只给测试用**（`#[cfg(all(test, feature = "vulkan"))]`）：它的
  函数在非测试构建里本来就没被调用，`cargo check --features vulkan --lib` 为它报 14 条
  "never used"，改后 0 条。
- **clippy**（`cargo clippy --features vulkan --profile test --lib`；CI 不跑它）：整个 crate
  约 2400 条警告、20 个 error，都在别的文件里，原来就有。新代码上只有风格提示；转写里
  `block_total = block_total + minimum_term;` 这种写法是有意的——逐行对应 shader 的语句，
  不写成 `+=`——加了带理由的 `#[allow(clippy::assign_op_pattern)]`。

**验收**：

- CI 等价的过滤串 `vulkan::kquant_parity::tests::`：4/4 通过
  （`cargo test --profile release-fast --features vulkan --lib`）。
- 在真实文件上对调 `q4_k_matmul.comp` 的两条累加语句、重新编译：
  `every_shader_s_float_statements_are_the_transcribed_ones` 变红，消息是
  「statement 8 reads `block_total = block_total + main_term;`, not
  `block_total = block_total + minimum_term;`」。已还原。
- 真机（Intel Graphics (MTL)，`Qwen3-0.6B-UD-Q3_K_XL.gguf`）：
  `vulkan::matmul_iq::gpu_cpu_parity::iq_and_k_quant_gpu_matches_cpu_bitwise_on_real_weights`
  通过，Q4_K / Q5_K 的 rows=1（cooperative）与 rows=2（row kernel）都与 CPU 逐位相同。
  这是改动前就有的基线，转写与它一致。
- 合成权重的设备测试，四种组合都通过（`--profile release-fast`）：核显默认 / 核显
  `RMI_GPU_KQUANT_TILED=1` 三种行宽全部逐位；Lavapipe 默认 / Lavapipe tiled 上 Q4_K 逐位、
  Q5_K 在容差内。
- **注入整数错误**：在 `q5_k_matmul.comp` 的整数行里把 `qh` 的位移错一位，在
  `q4_k_matmul_tiled_dp4a.comp` 里把低 nibble 掩码 `0x0f` 改成 `0x07`，重新生成 SPIR-V 后
  编译（本机 `glslangValidator` 重建的 SPIR-V 与仓库里的逐字节相同）。源码绑定 4/4 仍然
  全绿——它只看浮点行；设备测试在核显和 Lavapipe 上都变红：默认那遍
  `q5_k rows=4: GPU vs CPU 1024/1024 values differ`，tiled 那遍在 `q4_k rows=1` 就红
  （做这一步时测试还只有一种行宽）。已还原，`bash scripts/vulkan-shaders.sh check` 通过。
- CI 的原样命令（dev profile、`--locked`、`--ignored`）在本机 Lavapipe 上两遍都跑通，每遍
  约 3.7 秒；同一个 dev profile 二进制在核显上两遍也通过。

**对原条目的更正**：

- 「× {NEON 模式, 可移植模式}」这一维已过时：规范顺序（TODO-080）统一之后 shader 不再
  分模式。现在的矩阵是 2 个格式 × 3 条路径。
- 第 3 点（cooperative 的 per-block barrier）落到转写上，就是「整数在 barrier 之后才乘
  block scale」——也就是 cooperative 转写等于 row 转写这件事本身，不需要单独的顺序。
- 第 2 项「给 CI 加一个软件 Vulkan runner」也过时了：CI 的 `vulkan` job 早就装了 Lavapipe
  （`mesa-vulkan-drivers`），并在上面跑别的算子的设备测试（`batched_linear_device_review_`、
  idol 的 device attention、RMS norm 的两条）。缺的只是把 K-quant 的一条放进去。
- 「rows=1 走 cooperative」只在没有设 `RMI_GPU_KQUANT_TILED` 时成立。设了之后 tiled kernel
  不等第二行，单行也走它——cooperative 的切换发生在普通路径里，开了 tiled 根本不进普通
  路径；注入实验里 tiled 那遍在 `q4_k rows=1` 就红，是直接证据。`matmul_iq.rs` 里原来两个
  tiled 测试的注释写的是「tiled 只在多于一行时才走」，已改正。

**没做的 / 仍然缺的**：

- **Lavapipe 上 Q5_K 只能验到容差。**llvmpipe 不做真正的融合乘加，所以「把 `fma` 拆成乘加」
  这种改动在 CI 的设备测试上看不出来（只差 1–2 ulp）——那归源码绑定管。硬件设备上仍是逐位。
- `iq_and_k_quant_gpu_matches_cpu_bitwise_on_real_weights` 没动：它仍然跳过软件 ICD 并报
  `ok`，依赖本地模型文件，只在有 GPU 的机器上有意义。CI 上跑的是合成权重，不是真实张量。
- 源码绑定只读 GLSL 文本的 F32 层。整数部分现在由 CI 上的设备测试查；它查不到的仍有
  两类：真实模型特有的形状（合成测试覆盖的是 256 / 2048 / 3072 三种行宽），以及只在
  硬件设备上才出现的驱动行为。

#### 原条目的记录（2026-12-02）

**现状**（2026-12-02 review `#293` 时查证）：`src/vulkan/kquant_parity.rs` 只对两份
tiled DP4A shader（`q4_k_matmul_tiled_dp4a.comp` / `q5_k_matmul_tiled_dp4a.comp`）
做了 CPU 侧算术模拟——把 GLSL 里的整数/浮点序列用 Rust 重放，再与 CPU 内核逐位比对。
这份模拟的价值在于：**CI 的 x86 runner 上没有 GPU**，真机 shader 的位级一致性没法在
CI 里验；能在 CPU 上重放的 shader，至少能挡住「改了 shader 里的项顺序」这类回归。

**缺口**：另外两条 K-quant GPU 路径**没有**任何 CPU 侧对照：

| 路径 | shader | 谁在用 | CPU 侧模拟 |
|---|---|---|---|
| row（默认） | `q4_k_matmul.comp` / `q5_k_matmul.comp` | rows ≥ 2 的投影 | **没有** |
| cooperative | `q4_k_matmul_cooperative.comp` / `q5_k_matmul_cooperative.comp` | rows = 1（`forward_token` 每步只提交 1 个 token ⇒ resident decode 的常态） | **没有** |
| tiled DP4A | `*_matmul_tiled_dp4a.comp` | `RMI_GPU_KQUANT_TILED=1`（默认关） | 有 |

也就是说，**默认路径**与**resident decode 实际走的那条路径**都没有回归网；而
TODO-080 那次翻车（默认 row 路径错、rows=1 走的是另一个 kernel）恰恰是「只测了
tiled 就以为全绿」的直接后果。

**待做**：

1. 在 `src/vulkan/kquant_parity.rs` 里把模拟扩到 row 与 cooperative 两份 shader，
   矩阵为 Q4_K/Q5_K × {row, cooperative, tiled} × {NEON 模式, 可移植模式}，每格都要
   逐位等于 `src/ops/quant/kquant_i32_first.rs` 的规范顺序。
2. 或者（更彻底）给 CI 加一个软件 Vulkan runner（lavapipe / SwiftShader）跑真机
   shader，让 `vk_ops_check` 的算术对拍也能进 CI。
3. 扩模拟时注意 cooperative shader 的 **per-block barrier**：`q*_matmul_cooperative.comp`
   在同一 super-block 内必须等齐 8 个 lane 的整数部分才能乘 block scale，这是
   「共享顺序」的必然代价（见 TODO-080），不是实现疏忽——模拟要按这个顺序重放。

**验收**：模拟矩阵全绿，且新加的用例在故意打乱一项 shader 累加顺序时必须变红
（否则说明模拟没有真的约束住顺序）。

### TODO-083: K-quant 的整数水平求和还是写回内存再读，可以换成 shuffle 链 — ✅ 已结案（2026-12-05）

**状态：无需改代码**（2026-12-05，x86 实测）。原条目的前提不成立——那两处 store + reload
在机器码里本来就是寄存器内的 shuffle 链，没有内存往返可省。手写 shuffle 链试过：结果
逐位相同，但在仓库的两种构建配置下都没有收益，所以**没有保留**；只把
`hsum_epi32_128` / `hsum_epi32_256` 上「shuffle 链更快」的注释改成了实际情况。

#### 结案记录（2026-12-05）

**前提不成立**：改动之前就反汇编看过——in-crate（rustc 1.100，`release-fast`）与独立程序
（rustc 1.75）里，`hsum_epi32_128` / `hsum_epi32_256` 的 store + reload 都被编译成寄存器内的
`vpshufd` + `vpaddd` 链，收尾一条 `vcvtdq2ps`；两个内核的循环里只有加载、没有存储。
「写回内存再读」是读源码得出的印象。

**手写链试过，in-crate 没有收益。** 两个 helper 换成 `avx2_k.rs` 的 `hsum_i32` 那种写法，
调用点不动，逐位对拍全过。调用面核实过：两个 helper 是模块私有的，只有 Q4_K / Q5_K
两个 AVX2 内核里的 3 处调用，没有别的算子在用。用同一个 rustc 1.100 对比改动前后的
二进制：

| 构建 | Q4_K 点积循环尾部 | Q5_K |
|---|---|---|
| `release-fast`（thin LTO，16 CGU） | 机器码相同：循环体各 177 条指令，指令的多重集合一致 | 相同 |
| `release` 的 LTO 设置（fat LTO，CGU=1） | 旧代码**本来就是打包形式**；手写链只是把收尾的 `vpunpckldq` + `vpaddd` 换成一条 `vphaddd`，所在函数 657 → 654 条指令 | 指令流逐条相同（396 条） |

第二行是在 `release-fast` profile 上给主 CLI 二进制加 `-C lto=fat -C codegen-units=1`
链接得到的——`--lib` 配 fat LTO 时 rlib 里只有 bitcode，拿不到机器码——与 `release`
profile 的 LTO / CGU 设置相同；没有单独跑完整的 `--release` 构建。

「打包形式」指编译器已经把每个超块里 `d` / `dmin` 的解码并成一条 `vcvtph2ps`、两个
scale 乘积并成一条 `vmulps`、两个整数和的转换并成一条 `vcvtdq2ps`。也就是说，在
`release` 的 LTO 设置下旧代码就是紧凑的，手写链没有可省的东西。

**一个要记住的坑：独立程序不能代表 in-crate 的代码生成。** 中途把内核逐字提取到独立
程序里（同样的 `opt-level` / LTO / CGU 参数）做交错计时，手写链比现状快 5–6%（权重
常驻缓存时，20 轮里 19–20 轮更快）。但同样在 `release-fast` 参数下，独立程序里的手写
链是打包的而 in-crate 里不是；反过来，in-crate 的 release LTO 构建里旧代码是打包的而
独立程序里不是。那 5–6% 来自「旧代码在独立程序里拿到了较差的编译结果」，在仓库里不存在。
**内核级的性能结论要以 in-crate 的反汇编或计时为准。**

同一个道理还有一处：`release-fast` 的 Q4_K 循环里有 16 次各带边界检查的逐字节读取，
`release` 的 LTO 设置下是 3 次 32 位加载、没有边界检查。那也只是 `release-fast` 的
产物，不是可优化项。

**另外两条更正**：

- 只有 x86 一侧。aarch64 的 NEON 内核本来就用 `vaddvq_s32`，没有对应的改动（原条目
  写的是「x86 与 aarch64 两侧各一份」）。
- 原条目还提了 `_mm256_hadd_epi32`，没有采用：手写链在 in-crate 里生成的 `vphaddd`
  并不比编译器自己给旧代码的 `vpunpckldq` + `vpaddd` 更省。

**验证**：手写链版本上 `ops::quant::kquant_i32_first::tests::` 的逐位基线 4/4 通过
（`q4k_avx2_matches_the_i32_first_order`、`q5k_avx2_matches_the_i32_first_order`），
`ops::quant::` 54 通过 / 0 失败 / 1 忽略，逐项判定与改动前一致。最终保留的 diff 只有
注释，没有改任何代码。

#### 原条目的记录（2026-12-04）

**现状**：`src/ops/quant/mod.rs` 里 `hsum_epi32_128` / `hsum_epi32_256` 把 4/8 个
i32 lane **写回内存**再读出来求和（store + reload），是 AVX2 Q4_K/Q5_K 内核里
少数几处明显的内存往返。

**为什么可以换**：这里求的是**整数**和。整数加法精确、可结合 ⇒ 水平求和的**结果与
求和顺序无关** ⇒ 换成 `_mm256_hadd_epi32`（AVX2）或 shuffle + add 链，**结果逐位
相同**，不存在「换了就漂移」的风险。（对比：浮点的归约顺序会改舍入结果，那才不能随便换；
TODO-080 那类「项顺序」问题正是浮点侧的。）

**为什么现在不做**：这是**纯性能**项，不影响正确性，而这条 PR 的正确性改动已经够多，
混进来会让 diff 难 review。等这条 PR 合了之后单独做更干净。

**待做**：

1. 把 `hsum_epi32_128` / `hsum_epi32_256` 换成 shuffle / hadd 链（x86 与 aarch64 两侧
   各自一份，保持 `cfg` 分派结构不变）。
2. 用 `ops::quant::kquant_i32_first::tests::` 的逐位基线守住「换前后逐位相同」。
3. 注意**不要**顺手把整数路径改成浮点等价物（整数精确性正是这里的关键）；也注意
   `hsum_epi32_*` 可能被其它算子共用，改前先确认调用面。

### TODO-084: `ops::nn::Linear` 的 weight-only 路径没有类型白名单，装不下的格式会 panic — ✅ 已完成（2026-12-06）

**状态：已完成**（2026-12-06，分支 `fix/todo-084-weight-only-format-gate`）。

**做法**：把「能不能做 weight-only」从类型列表改成**内核自己的能力**，单一事实源：

- `Kernel::supports_embedding_lookup()`（默认 `false`）：每个实现了
  `embedding_lookup` 的内核在方法旁边声明 `true`；`VulkanKernel` 转发给内层。
  `Weight::supports_embedding_lookup()` 是给调用方的入口。
- `Linear::with_weight_only()` 改成 `Result<Self, String>`：块量化类型
  （`type_traits().0 > 1`）在**加载期**先问这个能力，不支持就返回
  `weight-only projection does not support <type>`，不再等到第一次 forward。
- 防御层：`Linear::forward_impl` 与 `Linear::embedding_lookup` 再查一次并返回
  `Err`；`Weight::matmul_weight_only` 也返回 `Result`，入口处检查能力，所有直接
  调用方（`compute::linear`、`qwen3::prefill`、`ming_image`、`sophon_realtime`
  两处）都改成传播错误。
- `Weight::embedding_lookup` 在调用内核前加了一条断言，把原来的
  「embedding_lookup not implemented」深水 panic 变成带格式名的清楚信息。

**与条目原建议的差异**（原建议第 1/3 条不能直接用）：

- `QuantizedTensor::supports` **不能**当白名单：它包含 Q2_K/Q3_K，正是会 panic 的
  两个格式。
- 执行器那份白名单又**太窄**：Q5_0 / IQ4_NL / Q1_0 以及 IQ2_XXS / IQ2_S /
  IQ3_XXS / IQ3_S / IQ1_S / IQ1_M 实际实现了 `embedding_lookup`，但不在执行器
  列表里。
- 原条目对「哪些类型有实现」的列举也不准：Q5_1 在 `main` 里是
  `unimplemented!()`；IQ4_XS 与 IQ2_XS 的独立 `impl Kernel` 根本没有
  `embedding_lookup`（只有宏生成的那六个 IQ 类型有）。**这五个格式本轮一并补上了**
  （Q2_K / Q3_K / Q5_1 / IQ2_XS / IQ4_XS），各自转发到已有的
  `dequantize_row_*`，并按行偏移取 `token_id` 指向的那一行。现在 24 个
  `QuantizedTensor` 可构造格式里只剩 **I2_S** 是 `false`（BitNet 走原始字节，
  noop kernel，by design）。
- 所以最终没有复制任何一份列表，而是让内核自己声明能力。执行器的静态列表保留为
  「CPU + 设备都能服务的子集」，并在 `src/compute/linear.rs` 写明它与模型侧门禁的
  关系（模型侧更宽，`Linear::forward` 能走，执行器暂时不接）。

**测试**（`src/ops/nn.rs`，6 条）：

- `weight_only_rejects_formats_without_embedding_lookup`：I2_S 经 `catch_unwind`
  断言不 panic、返回 `Err`；
- `weight_only_accepts_formats_with_embedding_lookup`：Q4_K 接受，且
  `embedding_lookup` 真能解出一行（全零块 → 全零）；
- `direct_weight_only_matmul_returns_an_error_for_unsupported_formats`：直接调
  `Weight::matmul_weight_only` 对 I2_S 返回 `Err`；
- `weight_only_forward_returns_an_error_for_unsupported_formats`：绕过加载门禁、
  把 mode 直接设成 `WeightOnly` 时，`forward` 对 I2_S 仍返回 `Err`；
- `embedding_lookup_capabilities_match_the_implemented_formats`：对 24 个
  `QuantizedTensor` 可构造格式逐条钉住能力矩阵（只有 I2_S 为 `false`），防止内核
  以后新增或丢失 `embedding_lookup` 时静默漂移；
- `row_dequantization_uses_the_requested_row`：对新补的五个格式，用两行权重
  （第一行全零、第二行非零）断言 `embedding_lookup(1, ..)` 解的是第二行，并与
  `dequantize_row_*` 逐位一致。

**验证**（Windows x86_64，i7-13700K）：

- `cargo test --locked --lib ops::nn::tests::` → 22 passed；
- `cargo test --locked --lib ops::kernel:: -- --skip avx512 --skip
  bf16_kernel_batched_rows_respects_row_range` → 121 passed / 1 ignored；
- `cargo test --locked --lib compute::linear` → 6 passed / 1 ignored；
- `models::unlimited_ocr::` 13 passed / 2 ignored，`models::unlimited_svg::` 4 passed；
- `cargo check --locked --lib --features vulkan` 通过（`VulkanKernel` 的能力转发编译）；
- `cargo fmt --check` 通过。

两个 `--skip` 是这台 x86 机器上的既有平台问题，与本次改动无关：
`avx512::*` 在无 AVX-512 的 CPU 上直接 SIGILL；`bf16_kernel_batched_rows_*`
用 `n_in=13` 断言 tiled 路径必须被接受，而 x86 的 gate 要求 `n_in % 8 == 0`
（该测试在 aarch64 NEON 上才成立）。

**没有覆盖**：真实 Unlimited-SVG/OCR 权重不在本机，`with_weight_only` 的真实
加载路径只用合成块验证。

**后续（同一分支的 GPU 提交）**：设备侧 weight-only 已补到 22 个 GGUF 格式 +
MLX4/8，prepared 补了 Q1_0/NVFP4/IQ4_NL，并修了多 token 的 scale stride；
I2_S 仍是唯一没有设备路径的量化格式，见 [TODO-089](#todo-089-bitnet-i2_s-的-gpu-路径w158a8-契约--未做)。

#### 原条目的记录（2026-12-04）

**现状**（2026-12-04 review Unlimited-SVG 时查证）：`src/ops/nn.rs` 的 `Linear` 有两条
加载路径。`from_source` 有一条自己的允许列表（`src/ops/nn.rs` 的
`GGMLType::F32 | F16 | BF16 | Q8_0 | Q6K | Q2K | Q3K | IQ4_NL | IQ2_XXS | IQ2_S |
IQ2_XS | IQ3_XXS | IQ3_S | IQ4_XS | IQ1_M | IQ1_S | Q4_0 | Q4_1 | Q4K | Q5K`），
它比 `core::tensor::load_weight_any` 的白名单宽——后者（#268 引入的
`QuantizedTensor::supports`）只收内核构造器真能装的格式。

`with_weight_only()` 把任何块量化类型（`type_traits().0 > 1`）标成
`LinearMode::WeightOnly`，CPU 侧于是走 `Weight::matmul_weight_only` →
`self.embedding_lookup(col, &mut unpacked)`。而 `embedding_lookup` 只有一部分类型
实现了：Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q4_K / Q5_K / Q6_K / IQ4_NL / IQ4_XS。
**Q2_K 与 Q3_K 没有实现**，落到 `src/ops/kernel/trait_.rs` 的基类默认版本，
那里是 `panic!("embedding_lookup not implemented for this kernel type")`。

也就是说：**执行器路径**（`src/compute/linear.rs` 里
`unsupported packed weight-only projection` 那道门）把 Q2_K / Q3_K / Q5_0 / Q5_1 挡在
外面并返回 `Err`，**模型侧的 CPU 路径没有对应的一道门**，撞上去是 panic 而不是错误。

**为什么现在不做**：今天触发不到。Unlimited-SVG 与 Unlimited-OCR 的转换器只导出
Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K 六种，全部有 `embedding_lookup` 实现；
`with_weight_only()` 只有 Unlimited-SVG 的解码器投影和 2048px 视觉塔在调。所以这是
一个**潜伏**问题：给转换器加一个 `--type q2_k`，或者让别的模型用上
`with_weight_only()`，就会在**加载用户模型文件**的路径上 panic，而仓库的 loader
约定是「不支持的类型 ⇒ 报错/警告」。

**待做**：

1. 把 `src/compute/linear.rs` 里那份 weight-only 类型白名单复制到
   `ops::nn::Linear::with_weight_only()`（或 CPU weight-only 入口）上，不支持的类型
   返回 `Err` 而不是让 `embedding_lookup` 去 panic。
2. 更彻底的做法：让 `ops::nn::Linear::from_source` 改走
   `core::tensor::load_weight_any`，这样两个入口共用一份白名单，不会再分叉。
3. 用 `QuantizedTensor::supports`（#268 已加，`src/ops/kernel/quantized_tensor.rs`）
   作为唯一事实源，不要再手写第二份类型列表。
4. 加一条单测：拿一个没有 `embedding_lookup` 的类型（Q2_K）构造 `Linear`，断言得到
   `Err` 而不是 panic（用 `catch_unwind` 断言没有 unwind）。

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

1. 先把 `src/vulkan/hy.rs` 的那句注释改准——要么删掉「Mirrors the gate in ...」，
   要么改成「比共享门禁更窄，见 TODO-085」。
2. 决定 hy / nemotron_h 是否跟随共享门禁放宽。若跟随，需要先在真机上验证 F16/BF16
   expert 的 GPU 与 CPU 一致（相对 RMSE + cosine），再改门禁。
3. 如果不跟随，在共享层写明「模型层可以有更窄的门禁」，避免下一个模型再照着注释
   以为两者是同一份。

### TODO-086: 共享的 Vulkan dense 层反向依赖了模型侧的 `ops::nn::Linear`

**现状**（2026-12-04 review Unlimited-SVG 时查证）：`src/vulkan/dense.rs` 现在
`use crate::ops::nn::Linear;` 与 `use crate::compute::linear::LinearMode;`，为的是
承载 `ResidentLinear`——一个「权重常驻设备、按次记录 matmul」的原语，可带
`ExpertSelection`。

`ResidentLinear` 的调用方只有两个，都是模型专属的设备路径：
`src/models/unlimited_ocr/vision/device.rs` 与
`src/models/unlimited_svg/decoder/device.rs`。`src/vulkan/dense.rs` 里既有的
`DenseWeights` / `DenseShape` / `run_dense_layer` 路径一行未动。

问题是**依赖方向**：共享的 Vulkan 层为了服务一条模型专属的设备路径，反过来依赖了
模型面向的 `ops::nn::Linear` 类型（`resident_weight` 用
`linear.binding().mode` 决定 `GpuMatmulSpec`）。这与仓库「models 实现模型、
shared 提供能力」的分工相反。

**为什么现在不做**：搬迁会动 `src/vulkan/dense.rs`、`src/models/unlimited_ocr/vision/device.rs`
与 `src/models/unlimited_svg/decoder/device.rs` 三个文件，且共享层要跟着改——纯搬迁
混进这条模型适配的 PR 会让 diff 难 review。

**待做**：

1. 把 `ResidentLinear` 移到模型侧（两个模型共用的话，提到 `src/models/` 下的一个
   共享模块），或独立成 `src/vulkan/resident_linear.rs` 并在文件头写明它服务哪条
   路径。
2. 若留在 `src/vulkan/dense.rs`，让它不依赖 `ops::nn::Linear`：把
   `resident_weight` 的入参改成 `(GpuMatmulSpec, DenseWeight)`，由调用方自己做
   `LinearMode` → `GpuMatmulSpec` 的映射（模型侧本来就知道自己的权重格式）。
3. 搬迁后跑一遍 Unlimited-SVG 的设备路径数值对照，确认 `ResidentLinear` 的
   `Prepared` 与 `WeightOnly` 两种模式都逐位不变。

### TODO-087: 共享的 `routed_mlp` 硬编码了 64 个专家 / top-6，SVG 的常量没跟它交叉校验

**现状**（2026-12-04 review Unlimited-SVG 时查证）：
`src/models/unlimited_ocr/decoder.rs` 的 `routed_mlp` 被提升为
`pub(in crate::models)` 后，Unlimited-SVG 的解码器直接复用了它。但它把拓扑写死了：

```rust
let mut assignments: Vec<Vec<(usize, f32)>> = (0..64).map(|_| Vec::new()).collect();
for (row, logits) in scores.chunks_exact(64).enumerate() {
    ...
    for expert in ranked.into_iter().take(6) {
```

64 个专家、top-6。Unlimited-SVG 的 config 恰好断言 `n_routed_experts: 64` 与
`num_experts_per_tok: 6`（`src/models/unlimited_svg/mod.rs`），所以今天数值一致，
**但两边没有交叉校验**：SVG 自己的 `EXPERTS = 64` 常量（`src/models/unlimited_svg/decoder.rs`）
和 `routed_mlp` 里的 `64` 是两个各自独立的数字。

将来出一个专家数不同的 SVG 变体，`routed_mlp` 会**静默算错路由**（按 64 切分
logits、按 top-6 选专家），而不是报错。

**为什么现在不做**：今天不是缺陷，且改成参数会动到 Unlimited-OCR 的调用点——两个模型
的专家数现在相同，参数化暂时没有收益。

**待做**：

1. 给 `routed_mlp` 加上专家数与 top-k 参数（`experts.len()` 与 `scores.len() / rows`），
   或者至少在函数入口断言 `scores` 的每行长度等于专家数、`experts.len()` 与之相等，
   不等就返回 `Err`。
2. 在 Unlimited-SVG 的解码器加载处断言 `EXPERTS == EXPERT_WIDTH` 之类的既有契约，
   并把 `routed_mlp` 的拓扑与 `config` 的 `n_routed_experts` / `num_experts_per_tok`
   放在一起校验。
3. 设备路径的 `usvg_moe_route.comp` 有同样的问题：它按 `USED_EXPERTS = 6` 与
   `EXPERTS = 64` 常量走，CPU 与设备两侧的常量要一起改，否则会一边选 6 个专家、
   另一边按 64 切 logits。

### TODO-088: `vision_*` 与 `usvg_*` 两套 shader 命名并存，前者其实只服务 Unlimited-SVG/OCR

**现状**（2026-12-04 review Unlimited-SVG 时查证）：本分支新增了六个 shader：

| shader | 命名空间 | 谁在用 |
|---|---|---|
| `usvg_moe_route.comp` / `usvg_argmax.comp` | `usvg_*` | Unlimited-SVG 解码器设备路径 |
| `usvg_vision_layout.comp` / `usvg_vision_norm.comp` | `usvg_*` | Unlimited-OCR 视觉设备路径 |
| `vision_attention_online.comp` / `vision_relative_bias.comp` | `vision_*` | Unlimited-OCR 视觉设备路径 |

后两个用的是**通用视觉设施的命名**，但它们**只**被
`src/models/unlimited_ocr/vision/device/attention.rs` 使用。其它视觉模型
（qwen3-vl、minicpmv 等）用的是本分支**未改动**的既有
`attention_online.comp` / `attention_online_wide.comp` / `cached_attention.comp`。

命名分两套、且通用名字那套其实只服务一个模型家族，读者会误以为
`vision_attention_online.comp` 是所有视觉模型共用的那条路径。

**为什么现在不做**：改名要动 `shaders/manifest.sha256`（222 条）、`scripts/vulkan-shaders.sh`
的构建列表、以及 `include_bytes!` 的路径，是纯 churn，混进这条模型适配的 PR 只会让
diff 更难 review。

**待做**：

1. 把 `vision_attention_online.comp` / `vision_relative_bias.comp` 改名成
   `usvg_vision_attention.comp` / `usvg_vision_relative_bias.comp`，与同批的
   `usvg_*` 对齐。
2. 同步更新 `shaders/manifest.sha256`（含 `.comp` 与 `.spv` 两份哈希）、
   `scripts/vulkan-shaders.sh` 的 `shader_names`，以及
   `src/models/unlimited_ocr/vision/device/attention.rs` 里的 `include_bytes!`。
3. 改名后跑一遍 CI 的 shader 步骤（重建 + `cmp` + SPIR-V 校验），确认 manifest 与
   提交的 `.spv` 一致。
4. 如果这两个 shader 之后会被别的模型共用，改为通用命名并在文件头写明「哪些模型
   走这条路径」；否则保持 `usvg_*` 前缀。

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
