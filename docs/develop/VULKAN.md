# Vulkan GPU 后端（实验性）

状态：**实验性**。以 `--features vulkan` 编译。默认 CPU；
`--compute cpu|auto|vulkan` 在 CLI/server 共用，`--gpu` 是 Auto 别名，二者不能同时给出。
无 Vulkan feature 或可用设备时 Auto 可回 CPU，强制 Vulkan 报错。

本轮实现与证据见 [统一计算验证记录](UNIFIED_COMPUTE_VALIDATION.md)。
本文 2026-09-04 的硬件/模型表为历史记录，不代表当前分支复测结果。
新增 Llama 的 Auto 尚未开放，没有通用的“检测到 GPU 就加速”规则。

```bash
cargo run --release --features vulkan -- --model model.gguf --prompt 'Hello' --compute vulkan --kv-cache f16
# HTTP 使用同一策略；不支持的构造会在启动时报错。
cargo run --release --features vulkan --bin rust-model-server -- --model model.gguf --compute cpu
# 可选的实际执行范围与设备累计计数：
RMI_COMPUTE_TRACE=1 cargo run --release --features vulkan -- --model model.gguf --prompt 'Hello' --compute auto
```

强制模型 Vulkan 当前声明范围为 plain-text decoder：标准 Llama、Qwen3、
受支持的 Qwen3.5。embedding lookup、tokenizer 和采样仍在主机。
Qwen3 的设备路径支持 F16 与 F32 两种 KV（默认 F32 直接可跑；F32 档用 CPU 的归约
顺序，x86 + AVX2/FMA 主机上与 CPU 逐位一致，见 `docs/usage/qwen3.md`），Llama 仍需 F16 KV；两者都
不静默更改默认 KV 格式。Gemma4/AuK 局部 projection
不满足强制完整 decoder；多模态、JEV、embedding、交互 CLI 等未迁移模式明确拒绝。
强制模式的任何设备失败都返回错误，Auto 才能重算并回 CPU。

macOS 会自动查找系统 Loader，以及 Homebrew 的 `/opt/homebrew/lib/libvulkan.dylib` 和
`/usr/local/lib/libvulkan.dylib`。`VK_ICD_FILENAMES`、`VK_DRIVER_FILES` 和
`DYLD_LIBRARY_PATH` 只用于排障，不是正常启动的必需配置。

## 支持范围

### 2026-10-07 适配与实机验证范围

| 路径 | 新接入的 Vulkan 部分 | 保留在 CPU 的部分 |
|---|---|---|
| Z-Image | 已有 DiT 路径之外，VAE 的 F16 1×1 / 3×3 卷积，包括 shortcut 与 upsample 后卷积 | VAE 归一化、激活、空间 attention、最近邻上采样 |
| YuE2 | AR/NAR 投影；分组 q/k/v 用 CPU 的 BF16 dot 归约并在 bias 后回舍入为 BF16；VAE 普通卷积；`--yue2 --gpu` 可进入加载入口 | attention、状态更新、VAE 转置卷积；NAR F16 的 Q8 activation 合约暂留 CPU |
| Edge0 | MLX affine 4/8-bit（group=64，BF16 scale/bias）投影与 MoE 专家投影；普通 GGUF 矩阵复用已有 shader | LoRA 的低秩修正、recurrent/attention 状态与 MoE 路由合并 |
| LFM2 / LFM2.5 / LFM2MoE | Q/K/V、输出、FFN、专家、shortconv 输入/输出投影及 LM head | shortconv 状态与卷积、attention、归一化、激活、采样 |
| Embedding | 通过共享 `Weight` / `PreparedRows` 的 BERT、EmbeddingGemma、Qwen 文本编码投影 | embedding lookup、归一化、pooling，以及未接入该入口的多模态编码器 |
| AuK Base / Flash | DiT F16 / Q8_0 投影；F16 activation 舍入后匹配 CPU AVX2/F16C 点积归约；配套 Qwen2.5-Omni Q8_0 文本投影 | DiT attention、归一化、Euler/CFG、BigVGANFlow F32 VAE，以及参考音频 tower |

共享投影支持 F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q4_K、Q5_K、Q6_K、Q2_K、Q3_K；其余格式回退 CPU。
**K-quant 家族内部的快慢不均匀**（Q2_K / Q3_K 没有快核），见下面的「设备路径的格式覆盖」。

**（2026-12-30：Q8_0 的大投影按「输出宽不宽」换权重布局。）** 权重有两种摆法：
**native**（ggml 自己的，一行接一行）与 **transposed**（把 64 行一组排在一起，
一个 warp 读一条连续的流）⇒ **transposed 保留 host 的归约次序 ⇒ 结果逐位相同**。
**规则按设备 + 形状**（`dense_projection_layout`）：**RTX 3060 Ti 上 8192 个输出列
起 transposed 更快**（161 GB/s vs 114；词表那个形状 423 GB/s vs 16 ⇒ **26×**），
**4096 列上 native 更快**（110 vs 83）⇒ **没量过的设备保留原来的规则**（4096 列）。
**这一条对词表投影最要紧**：它是 token 的最大一次读（Qwen3.5-0.8B 的词表矩阵占
801 MB 里的 270 MB）⇒ 换布局后 **Qwen3.5-0.8B 的 decode 快 1.3–1.46×，输出逐字节
相同**。⇒ **另外，权重必须上传到设备内存**：host 可见的那份在独显上是系统内存，
核要过 PCIe 读 ⇒ **那才是「native 只有 16 GB/s」的原因**（Qwen4 那条夹具之前测的
就是 PCIe 上的数）。
这些是投影级 offload，Edge0 的整图 Vulkan 资格仍为 false。共享投影按格式和 host 输入/输出预算
分块，各投影持有自己的上传缓存和 arena；Z-Image VAE 的 F16 卷积独立共享 CHW arena。
全图融合仍需测量。真实 RADV 模型、算子、成品和计时记录见
[2026-10-07 实机验证](VULKAN_RADV_VALIDATIONS.md)；其他设备和未列出的格式仍需验证。

YuE2 正常会话使用投影 offload。旧整图 AR 执行器存在 BF16 数值合约和长前缀执行问题，
已停用；隔离生命周期测试不能证明整图可用。
BF16 dot 投影现已打包独立输出行，四帧共享权重读取，并保留原 FMA/归约顺序。
RADV 的 256 帧 NAR 重复调用从 33.60 降到 12.42 秒；AR 耗时基本不变，
详见 [YuE2 优化记录](VULKAN_RADV_VALIDATIONS.md)。
2026-11-19 用真实权重确认：AR + NAR 在 CPU 与 `--gpu` 下逐位一致
（`yue2.nar.latents` 16384 个 F32 无差异），整链只余 VAE 设备卷积的 ≤1 个 PCM16
档位（0.566% 采样）。分组 q/k/v 必须同时启用 `with_cpu_dot_contract()` 与 BF16
回舍入，缺任一项都会让 98% 以上采样分叉；详见 [YuE2 用法 §3.3](../usage/yue2.md)。
Z-Image VAE 的 F16 卷积复用 register-tiled F16 shader，每组覆盖 32 个像素、64 个输出通道。
GPU 直接读取 CHW 的 1×1 / 3×3 输入并零填边界，融合 bias 后按 CHW 写回，省去 CPU im2col
和输出转置。整个 VAE 共享可增长的 arena 与最多 64 份不可变权重缓存；常规设备每层只提交一次。
超出 storage buffer、dispatch 或权重缓存上限时保留原分块 GPU 后备，最多 4096 行，
以 16 MiB host 输入/输出为预算；真实 GPU 故障则在 CPU 重算完整输出。
直接卷积保留原 GPU 的 F16 输入舍入、FP32 FMA 顺序和奇数 packed 权重寻址；`F16 + Dot` 的归约合约不变。
Apple M3 Max / MoltenVK 上，真实 F16 VAE、seed 42 的 16×64×64 latent → 512×512，
8 线程 release 的三次 warm 中位数为 CPU 12.569687 s、Vulkan 7.605713 s，GPU 耗时少约 39.5%。
同机已测的分块 GPU 路径为 17.282959 s、1447 次提交；新路径为 39 次提交，耗时下降约 56.0%。
CPU 对照在启用 GPU 前独立预热；CPU 使用现有 ARM FP16 累加，GPU 使用 FP32 累加。
RGB 最大字节误差 2、MAE 0.045631、PSNR 61.536 dB，与分块 GPU 的已测指标一致。
这些是 VAE-only 实测；远程文生图、其他设备与 PyTorch 对比尚未复测。
BF16/F32 VAE 分支、归一化、激活、空间 attention 和上采样保留原有计算。
AuK 的 F16 点积模式要求 CPU AVX2/F16C/FMA，其他 CPU 后端保持原计算；没有 F16→Q8_0
重编码。DiT 上传缓存随每次 denoise 的 scratch 释放，重复生成需要重新上传 DiT 权重。
实机结果与现有音频模型质量边界见 [AuK 验证记录](VULKAN_RADV_VALIDATIONS.md)。

投影在调用线程上同步完成，之后才执行 SiLU、bias 或 residual。GPU 失败或拒绝 shape 时，
CPU 重算该投影的全部输出；不混用已经成功的前几个 tile。`RMI_SCALAR=1`、
`RMI_PARITY_TRACE` 或显式 CPU scope 会禁止真实投影 offload。

新增的实机检查必须显式运行；无 Vulkan 设备或实际 offload 被拒绝都会失败：

```bash
cargo run --profile release-fast --locked --features vulkan --example vk_ops_check -- \
  --formats mlx4,mlx8,bf16,f16 --rows 3
cargo test --profile release-fast --locked --features vulkan --lib \
  vulkan_mlx_affine_rows_include_lora_and_tile_tails -- --ignored --nocapture
cargo test --profile release-fast --locked --features vulkan --lib \
  vulkan_vae_convolution_matches_cpu_across_tiles -- --ignored --nocapture --test-threads=1
Z_IMAGE_VAE=models/z-image-gguf/pig_flux_vae_fp32-f16.gguf \
RUST_GPU_SUBMIT_TRACE=1 RUST_GPU_DISPATCH_TRACE=1 \
cargo test --release --locked --features vulkan --lib \
  vulkan_vae_real_weights_decode_matches_cpu -- --ignored --nocapture --test-threads=1
cargo test --profile release-fast --locked --features vulkan --lib \
  vulkan_yue2_bf16_rounds_after_bias_across_tiles -- --ignored --nocapture
cargo test --profile release-fast --locked --features vulkan --lib \
  vulkan_auk_projections_preserve_cpu_contract_and_cache_lifetime \
  -- --ignored --nocapture --test-threads=1
```

以同一 GGUF、prompt/lyrics、seed、batch、context、精度与线程数分别跑 CPU / `--gpu`，
记录设备和驱动、权重 SHA-256、实际 GPU dispatch、逐层数值、greedy token / embedding 排序、
歌曲和图像质量。用 `RUST_GPU_DISPATCH_TRACE=1` 核对使用的 shader，冷启动上传与预热计时分开记录。
YuE2 的验收口径：AR + NAR 逐位一致（BF16 回舍入 + 分组投影的 CPU dot 契约），
VAE 设备卷积 ≤1 个 PCM16 档位。

实机修复了 MLX padding 校验、Q8 分组求和顺序和 YuE2 BF16 投影归约。
三个修改的 shader 通过 validator 与重编译字节比对，完整 manifest hash 校验通过。
全量 shader checker 仍在未修改的 `softmax.spv` 重编译字节差异处失败。
旧单行 F32 零误差检查与 CPU VAE SiLU 逐位断言均在隔离 `50fd20e` 基线上复现；
没有放宽门槛，也不声明全量测试通过。

本次 Z-Image 直接卷积的 release 设备测试覆盖共享 arena 扩容与权重复用、奇数宽度和尾块，
输出与分块 GPU 逐位一致。共享 runtime 的九种权重格式与故障恢复检查通过。
完整 Vulkan lib suite 为 1156 passed / 36 failed / 120 ignored；隔离未修改的 `930ae19`
复现同一失败名单与断言内容，本次没有新增失败，也没有放宽精度门槛。

### 设备路径的格式覆盖（2026-12-29）

设备路径对**它认得的每种权重格式都是完整的**（整条 decode 都在设备上），但**快慢按格式
差一个量级**：decode（单行）路径按格式选核，而 K-quant 家族的核**不均匀**。

| 权重格式 | decode 用的核 | 权重怎么取 | 实测 GB/s（逐形状的范围） |
|---|---|---|---|
| Q4_K | **cooperative 核**（列数上限**按设备**，见下），否则 row 核 | 32 位字，寄存器里拆码 | pairs 6–38、coop 5–23、row 3–28 |
| Q5_K | **cooperative 核**（上限同上） | 32 位字，寄存器里拆码 | pairs 8–43、coop 7–28、row 5–29 |
| Q6_K | row 核 | 32 位字，寄存器里拆码 | row 7–87 |
| **Q2_K** | **只有 row 核** | **一个字节一个字节**（scales） | **row 1–11** |
| **Q3_K** | **只有 row 核** | **一个字节一个字节**（scales、hmask、codes） | **row 0–3** |

> **（2026-12-30 更正「decode 用的核」那一列。）** 原来写的是「pairs 核（宽投影）」，
> 那是照着探针里一个写死的标签说的，标签本身错了：**pairs 核在
> `enable_paired_k_quants()` 后面，而只有 minicpm5_moe 调它** ⇒ **稠密模型
> （Qwen3 / Qwen3.5 等）的 decode 投影走不到 pairs 核，无论多宽**。上表的
> 「cooperative 核」才是稠密 decode 路径上的核。表里的 pairs 字节率仍然有用 ——
> 它是**另两个核**（MoE 模型的专家路径、以及将来可能开的开关）的实测值。
>
> 选择规则现在写在一处：`src/vulkan/ops.rs` 的 `kquant_decode_kernel`，
> **路由器自己调它**，探针的「production picks」标签也调它 ⇒ 标签不会再和代码
> 走偏。表由 `the_dense_decode_kernel_choice_is_the_table` 钉住（纯 CPU），
> `the_dense_decode_path_selects_the_cooperative_or_row_kernel` 在设备上核对
> 路由器选的核是不是那一个。
>
> **（2026-12-30：那个列数上限是按设备的。）** cooperative 核把一个块的归约分给
> 八个 lane，窄投影因此不再一个 warp 占一个 SM；它到多少列为止**看设备，不看
> 形状**：**RTX 3060 Ti 上到 2048 列为止**（再往上 row 核快 1.1–1.3×），
> **Intel 核显（MTL）上到 512 列为止**（再往上 row 核快 1.3–1.5×）⇒
> **同一个形状两台机器给出相反的答案**，一条通用阈值 serve 不了两台 ⇒
> 表在 `default_kquant_cooperative_columns`（**设备名 + 格式**两把键写死），
> **没量过的设备或格式保留原来的通用规则**（Q4_K ≤ 4096、Q5_K 任意宽度）⇒
> 既不赚也不亏。（3060 Ti 的 Q4_K 与 Q5_K 都量了、同一处交叉；核显只量了
> Q4_K，它的 Q5_K 仍走通用规则。）
> `RMI_GPU_KQUANT_COOPERATIVE=0|1` 可覆盖。**（2026-01-01：稠密 pairs 的表接上
> 之后，两个开关有固定优先级 —— `RMI_GPU_KQUANT_DENSE_PAIRS`（0|1）最大：0 ⇒ 走
> 共享规则，1 ⇒ 处处走 pairs；它没设而 `RMI_GPU_KQUANT_COOPERATIVE` 设了 ⇒
> 稠密 pairs 的表让位，共享规则按那个开关走（row / cooperative）；两个都没设 ⇒
> 表本身。）**

2026-12-28 在 Intel Core Ultra 5 125H 的 Intel 核显（Vulkan，MTL 驱动）实测，
探针 `vulkan_kquant_projection_kernels_on_the_decode_shapes`（逐形状的表见
[TODO-150](TODO.md)）。

⇒ **Q2_K 与 Q3_K 既没有 pairs 核也没有 cooperative 核**：它们的 row 核按字节取权重
（Q3_K 的块是 110 字节，hmask 与 codes 都按字节读），而 Q4_K/Q5_K/Q6_K 的 row 核
按 32 位字取。⇒ **按那张表逐形状算：Q3_K 的 row 核比 Q4_K 的 row 核慢 6.6–12.5×，
Q2_K 慢 1.5–2.6×**；跟 Q4_K 的 **cooperative 核**（稠密 decode 路径上真正跑的那个）
比则是 **5.3–15.0×** 与 **1.2–2.6×**，跟 pairs 核比是 8.7–23.9× 与 1.9–4.4×。
（TODO-150 里那个「5–9×」是**宽投影上跟 cooperative 核**比出来的 5.3–9.2×，
几个比法都在那儿，对不上的是把它们混着用；上面这行给的是全部形状的区间。）

⇒ **（2026-12-31 更正：3060 Ti 那两段比值的**绝对数**是错的 —— 探针的权重在系统
内存里，核是过 PCIe 读的；换成设备内存后是 1.54–4.69× 与 1.95–3.22×，区间略宽、
结论不变。**并且 3060 Ti 的 pairs 核在每个形状上都最快**（Q4_K 比 cooperative 快
1.16–2.56×）⇒ 见 TODO 里「让稠密模型的 decode 走得到 pairs 核」。）**

**探针必须说得出自己量的是哪种内存**（2026-12-31）：设备上传在**显存堆满**时会
退回 host 可见内存（`alloc_device_buffer` 返回 `OutOfMemory` ⇒ 直接拿 staging
buffer 当设备 buffer，**不报错也不打印**）⇒ 探针会静默量回 PCIe 上的数。现在
退回被计数（`ComputeStats::device_upload_fallbacks`），进程里第一次会打一行
（`[GPU] Device memory is full: ...`），**每个探针上传后也标出自己量的是哪种内存**
（`[GPU] probe weight: device memory` / `host memory (upload_static)` /
`HOST memory (the device heap was full, ...)`）⇒ 「量错了」和「量对了」不再长得
一样。模型那条路走同一个函数，所以一个显存装不下权重的模型也会说。

**计时探针的权重必须在设备内存里**（2026-12-31 起的规矩）：`upload_static` 要的是
`HOST_VISIBLE | HOST_COHERENT`（优先 `HOST_CACHED`）的内存类型，在独显上那落在
**系统内存堆**里 ⇒ 核每读一次权重都过 PCIe。**模型的权重走
`UploadedBuffers::upload` → `upload_device_static`（显存）** ⇒ 探针用
`upload_static` 量的就不是模型跑的那条路：同一个核、同一份权重，1024×1024 上
host 可见 11.8 µs / 设备内存 9.1 µs（1.30×，小权重被 L2 缓存住），1024×4096 上
395.7 µs / 27.5 µs（**14.4×**）。⇒ **探针一律用 `upload_device_static`**；
`the_weight_memory_basis_of_a_probe`（需设备）把这个对照留在仓库里。
⇒ **（2026-12-31：最后两个还在 PCIe 上的探针也搬上去了。）**
`q8_decode_shapes_layouts_and_kernels`（native / transposed）与
`q8_decode_shapes_chunked_dispatch`（拆成多次 dispatch）现在也用
`upload_device_static`，并且**设备堆满了退回 host 内存会直接 `assert` 失败**
（而不是安静地量出总线的数）⇒ **在设备内存上重测 ⇒ 结论有两处要改**：
**转置布局对 row 核快 19–31%**（PCIe 上看不出来），**但 decode 用的
cooperative 核仍然最快** ⇒ 事实五的结论不变、理由要改；**「拆成多次 dispatch」
在宽形状上是小赢**（1024×4096：58.5 → 51.9 µs）⇒ 事实六那条「定不了」变成
「小赢」。详见 TODO-149 的事实五与事实六。

⇒ **（2026-12-31：稠密 decode 现在走得到 pairs 核了，在实测过的设备上。）**
`enable_dense_paired_k_quants()`（`src/vulkan/dense.rs` 与 `src/vulkan/qwen35.rs`
各接一处）⇒ 单 token 行的 K-quant 投影按 `dense_kquant_decode_kernel` 选核：
**RTX 3060 Ti 的 Q4_K / Q5_K 从 256 列起走 pairs**（实测每个形状都最快），
**多行仍走共享规则**，**没量过的设备或格式一律不变**。
（**3060 Ti 的 Q6_K 那一格暂时删掉了**：旧的探针给 Q6_K 的 row 核用了
`outputs/64` 的网格，而它每 4 个 lane 才算 1 列 ⇒ 那一臂只干了 1/4 的活 ⇒
那个读数不能用，等在修正后的探针上补测。）
`RMI_GPU_KQUANT_DENSE_PAIRS=0|1` 覆盖（只认 0/1，且不绕过格式白名单）。
**端到端**（Qwen3-0.6B，128 token，两个档交替跑各 7 遍取中位数）：
**Q4_K_M 73.1 → 101.4 t/s（1.39×）、Q5_K_M 80.8 → 103.0（1.27×）**，
**输出逐字节相同**；Q8_0 对照 1.05×（噪声底）。
三道门：`the_dense_pairs_rule_is_the_table`（纯 CPU）、
`the_dense_opt_in_selects_the_pairs_kernel`（需设备 + dispatch trace）、
`the_dense_pairs_kernel_matches_the_shared_kernel_bit_for_bit`（需设备）。

⇒ **（2026-01-01：NVIDIA 共享内存（统一内存）也测了，阈值按格式分开。）**
**先把探针修对**：旧探针给所有格式都用 `row_dispatch(outputs/64)` 的网格，
而 **Q6_K 的 row 核每 4 个 lane 才算 1 列**（生产网格是 `outputs/16`）⇒
**那一臂只干了 1/4 的活**。现在探针直接用 `matmul_rows_push()` 返回的
**生产网格**，并在计时前检查**每个核的网格覆盖了每一列输出**（输出先填 NaN，
再看有没有 NaN 剩下或全零）⇒ **量出来的每个数都是「整份工作」的数**。
修正后在这台机器上（12 个形状）：Q4_K 的 pairs 赢 11 个（1.01–1.67×
cooperative，唯一的例外 `1024×3072` 是 0.98× 的打平）⇒ 从 **256** 列起；
Q5_K 在 **≥2048 列的每一个形状都赢**（1.16–1.73×），1024 列那一档是混合的
（`1024×1024` 0.96×、`1024×512` 0.96×、`1024×256` 打平）、`3072×512` 0.95×
⇒ 从 **2048** 列起；Q6_K 的 pairs 赢 11 个（1.07–1.51× row，唯一的例外
`1024×3072` 是 0.93×）⇒ 从 **512** 列起。
端到端（**三个档交替跑**、各 7 遍取中位数、`--kv-cache f16 --threads 4
--temp 0`、输出逐字节相同）：**off** = 共享规则（`RMI_GPU_KQUANT_DENSE_PAIRS=0`）、
**default** = 表本身、**on** = 处处 pairs（`=1`）——

| 权重 | off | default（表） | on | default 比 off | on 比 off |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 76.8 t/s | **82.5** | 82.2 | **1.074×** | 1.070× |
| Qwen3-0.6B Q5_K_M | 75.6 | **79.2** | 79.2 | **1.048×** | 1.048× |
| Qwen3-0.6B Q6_K | 67.4 | **73.1** | **74.5** | **1.085×** | **1.105×** |
| Qwen3.5-0.8B Q4_K_M | 42.8 | **44.9** | 44.6 | **1.049×** | 1.042× |
| Qwen3.5-0.8B Q5_K_M | 42.0 | 41.5 | 41.3 | 0.988× | 0.983× |
| Qwen3.5-0.8B Q6_K | 39.3 | **42.1** | 41.7 | **1.071×** | 1.061× |

⇒ **default 不总是赢**（表按形状挑，比「处处开」保守）⇒ 这就是**表存在的
理由**：它只在量过的形状上开。探针的 `production picks` 标签现在也读
`dense_kquant_decode_kernel`，不再打印过期规则。
⇒ **（2026-12-31：decode 的瓶颈是**读冷权重**的速率，不是 dispatch 的个数。）**
Qwen3-0.6B-Q4_K_M 在 RTX 3060 Ti 上**每个 decode token 有 310 个 dispatch**
（28 层 × 11 + 2），**141 个是 `quantize_q8_k`** —— 其中 56 个是重复的（Q、K、V
读同一个激活却各自量化了一遍）。**GPU 执行约 7.4 ms/token**（**这是整个 step 的墙钟；设备等是其中 6.0 ms
—— 81%** ⇒ GPU 是瓶颈，host 不是）
⇒ 而**核读冷矩阵只有 37–44 GB/s**（`the_kernel_rate_over_a_cold_weight`：8 个矩阵
轮着读）⇒ **模型已经跑在核的冷读速率上** ⇒ **瓶颈是访存模式**（每个 workgroup
读 16 个相距很远的输出列 ⇒ DRAM 行命中率低），不是字节总量，也不是 dispatch 的
个数（**去掉 9% 的 dispatch 量了：端到端 0.6%，在散布之内**）。
⇒ **（2026-12-31 更正一个数：权重流量是 390.8 MB/token，不是 263 MB** ——
**263 MB 只是 28 层**（28 × 9.40 MB），**lm_head 还有 127.6 MB**
（151936 × 1024 的 Q6_K）⇒ 按 7.4 ms 算是 **53 GB/s**，不是 35 GB/s。
**结论不变**：**28 层那 263 MB 落在核的冷读速率上**（⇒ 6.6 ms），
**lm_head 的 grid 大（9496 个 workgroup）、读得更快**（⇒ ~1.3 ms）⇒
两者相加 ≈ 7.9 ms ≈ 量到的 7.4 ms。）
⇒ 见 TODO-149 事实十六（含当天的更正）与两条新待办。

⇒ **（2026-12-31：同格式的投影现在合进一个 dispatch 了。）**
稠密路径的投影分组规则从「全同格式才 grouped」改成**按格式切成连续的 run**
（`format_runs`，`src/vulkan/dense.rs`）⇒ **Q 与 K（都是 Q4_K）一个 dispatch**
（`grid=128x1x2`）、V（Q6_K）一个 ⇒ **Qwen3-0.6B-Q4_K_M 每 token 310 → 282 个
dispatch（−9%）**。**输出逐字节相同**。
**为什么值得合**：不是「少一次 dispatch」（上面的事实：dispatch 的固定开销不是
瓶颈）⇒ 而是 **grid 变大** ⇒ 并发读更多 ⇒ 冷矩阵读得更快（64 个 workgroup 时
37 GB/s，512 个时 128 GB/s）。
**端到端**（RTX 3060 Ti，200 token 的长输出，两个档**交替**跑取中位数）：
**Q4_K_M 90.30 → 93.90 t/s（+3.9%，配对 17/21 胜）、Q5_K_M 93.60 → 97.10 t/s
（+3.7%，配对 12/15 胜）** ⇒ **默认开**，`RMI_VULKAN_DENSE_GROUP_PROJECTIONS=0`
关掉（那是复现测量用的）。
**还差一点**：pairs 核的 grid 按**最宽的槽**算（`columns = max(rows0, rows1,
rows2)`）⇒ **K 只有 Q 的一半宽** ⇒ **一半的 workgroup 是白做的**（`valid =
column < rows` 为假的那些仍要走完整个 block 循环 —— barrier 不许它们提前退）。

**（2026-01-01 在 NVIDIA 共享内存机器上复核：只赚 +1.7~1.9%，两处缺口。）**
同一台机器（统一内存、aarch64）上交替 9 遍取中位数
（`RMI_VULKAN_DENSE_GROUP_PROJECTIONS=0` 关 / `=1` 开，`--kv-cache f16
--threads 4 --temp 0`，贪心 128 token）：

| 模型 | 关 | 开（默认） | 比值 | 每 token 的 dispatch | 输出 |
|---|---:|---:|---:|---:|---|
| Qwen3-0.6B Q4_K_M | 78.9 t/s | **80.2** | **1.017×** | 310 → **282** | 逐字节相同 |
| Qwen3-0.6B Q5_K_M | 79.4 | **80.9** | **1.019×** | 310 → **282** | 逐字节相同 |
| Qwen3.5-0.8B Q4_K_M | 47.0 | 46.5 | 0.989×（噪声内） | 40706 → 40706（**没变**） | 逐字节相同 |

⇒ **赢，但赢得少一半**（3060 Ti 是 +3.7~3.9%）⇒ 这台机器的冷读速率就是瓶颈
⇒ 省下来的 dispatch 固定开销在带宽受限下不值钱 ⇒ **默认开的决定两台都成立**。
⇒ **缺口一（覆盖）**：分组只在 `src/vulkan/dense.rs`（Qwen3 / Llama 那条路），
**Qwen3.5 自己建 ops**（`src/vulkan/qwen35.rs`）没有这层 ⇒ 两档 dispatch 数一样。
而 Qwen3.5 的形状更偏（**Q=4096、K=512**）⇒ 照搬过去会浪费 78% ⇒ 现在不接是对的。
⇒ **缺口二（浪费）**：这台机器上 Qwen3-0.6B 的 [Q,K] 那个 dispatch 做了
4096 列单位的活、有用的只有 3072 ⇒ **33% 白做**（烧算力与 L2，不烧 DRAM）。
⇒ 两个缺口都要先有「pairs 核的 grid 按槽算」⇒ 见 TODO 里那条待办。

⇒ **（2026-12-31：同一组里的两个投影也可以不插屏障。）**
`record_shared_input_projections`（`src/vulkan/ops.rs`）在**下一个投影读同一份
量化字节**时，会**去掉上一个投影后面的那道屏障** ⇒ 两个投影的权重读同时在飞里。
**那道屏障是承重的**：不共享量化、要重新量化的投影会**覆盖上一个投影还在读的
scratch** ⇒ 所以「去掉的是投影之间的屏障，不是量化与投影之间的屏障」。
**默认关**（`RMI_VULKAN_DENSE_DEFER_GROUP_BARRIER=1` 才开，用户可主动开）：实测每 token
只省 14 次屏障（设备等 −2.3%），端到端 Q4_K_M +0.8%（13 对里赢 11）、Q5_K_M +3.2%
（13 对全赢）⇒ **赢，但很小**（每 token 只省 14 次屏障 ⇒ 上限本来就只有 ~3%）⇒
不值得为它改默认路径。**只在 Qwen3-0.6B 上验证过**：MiniCPM5-MoE 的设备路径走的是
同一个函数，没量过。数字见 TODO 里「同一个组里的两个投影能不能不插屏障」那条。

**量时间在哪的三个开关**：

| 开关 | 给什么 |
|---|---|
| `RUST_GPU_DISPATCH_TRACE=1` | 每个核的 dispatch 计数 |
| `RUST_GPU_DISPATCH_TRACE=2` | **有序的** dispatch 序列（`[GPU-DLOG]`，Qwen3 文本路也会 dump） |
| `RUST_GPU_SUBMIT_TRACE=1` | 提交 / fence 等 / 录制的拆分（**fence 等与 idle 等分两个桶**：设备等可能在其中任一个里） |
| `RMI_QWEN3_DECODE_PROFILE=1` | **主机侧三段**：设备前向 / KV delta 提交 / logits 拷贝 |

⇒ **（2026-12-30 补一句：上面的比法是 125H 核显的，**慢多少是设备的事**。）**
在 **RTX 3060 Ti** 上量同一个探针（`vulkan_kquant_projection_kernels_on_the_decode_shapes`）：
**Q3_K 的 row 核比 Q4_K 的 row 核慢 1.9–2.4×、比「Q4_K 模型真正跑的那个
cooperative 核」慢 1.5–4.1×**；**而 Q2_K 的 row 核并不慢**（与 Q4_K 的 cooperative
核大体相当，多数形状上**还更快**）⇒ **慢的是 Q3_K，不是 Q2_K** ⇒ **拿 Q2_K 的
权重跑设备路径这件事，在这台机器上不必担心；要担心的是 Q3_K** ⇒ 而 Q3_K 慢的
原因**量到了**：它的 row 核**每块 96 次按字节读**权重（块 110 字节、起点只对齐到
半字）⇒ 能不能按字读，见 TODO 里「Q2_K / Q3_K 的 row 核按字读权重」那条。

⇒ **门禁现在看格式了**：设备路径绑定这两档权重时会打一行
（`[GPU] Vulkan weight format Q3_K has no fast decode kernel; ...`），
每进程每种格式一次。**路径仍然完整，跑得动，只是每条投影都按最慢的核跑** ⇒
要快就把权重换到 Q4_K / Q5_K / Q6_K。

### 已有整图执行器

以下是代码可执行范围，**不代表真实模型数值验收通过**。本轮三个 Qwen 权重均复现了基线 logits 偏差，见验证记录。

- dense、Neox RoPE、无 QKV bias 的 Qwen3 Q8_0、Q4_0、Q4_1、Q4_K、Q6_K 和 F16 模型可走完整 token Vulkan 执行。
- 标准 Llama session 复用同一 dense recipe 和驻留 runtime；当前只有合成数值/状态验证，Auto 留在 CPU。
- Qwen3.5 BF16 文本模型使用独立 executor，覆盖 dense attention、recurrent convolution/SSM、
  mRoPE、FFN 和 logits；BF16 matmul 权重与 F32 辅助张量均在 Vulkan 路径执行。
- `qwen35moe` 复用混合 executor，新增 GPU softmax/top-k、专家 ID 寻址、prepared K-quant/Q8_0/F32
  routed experts（含 Q4_K/Q6_K all-slots 投影）、shared expert 与 residual reduction；
  Sage-A1.5 的真权重与精度范围见 [`sage_a15/README.md`](../../tools/oracle/sage_a15/README.md)。
- Apple 统一内存上的 Qwen3.5/Qwen35moe 会把符合条件的只读 GGUF 权重页通过
  `FileWeights` 直接导入设备，避免把整份 21 GB 权重再复制一遍；不满足页对齐或
  布局要求的张量仍走普通上传。Q4_K/Q5_K 的 cooperative direct kernel 默认开启，
  `RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=0` 可切回 staged 版本做对照。
- 权重、F32 activation 和 GPU KV cache 常驻设备；共享 Qwen3/Llama dense runtime 每个 chunk 录制一次主计算提交。
  Qwen3.5 保留按 dispatch 数分段 flush 来规避长 command buffer 的驱动正确性问题；Apple Silicon
  的 streaming/设备常驻会话使用 512-dispatch 上限，不能承诺所有平台每 chunk 只提交一次。
  初始化、扩容及独显 staging 的 transfer 提交单独计数。embedding lookup 和 greedy sampling 仍在 CPU；提交成功后，Qwen3 同步 F16
  shadow KV，Qwen3.5 同步 F32 shadow KV 与 recurrent state。
- **同步模型**：每个 dispatch 之后都跟一次 compute→compute 的内存屏障
  （`src/vulkan.rs::compute_barrier`），这是共享层的策略，每个走 Vulkan 的模型都
  按自己的 dispatch 数付这笔钱。实测（RTX 3060 Ti，Qwen3-0.6B F32 KV）：
  屏障的**宿主侧**只有 0.21 µs，**设备侧约 4.5～25 µs**（占 decode 的 GPU 时间
  15～30%）；把它换成只覆盖 arena 地址范围的 `vk::BufferMemoryBarrier`
  （`BY_REGION`、dst=SHADER_READ）**没有变快**（11.2 vs 11.5 µs/dispatch，噪声），
  因为计算着色器只写 arena，收窄后覆盖的写集合与全局屏障相同，驱动的代价是
  **排空**而不是内存范围。`RMI_VULKAN_BARRIER=arena|global` 可复现这个对比，
  计数器随 `RUST_GPU_DISPATCH_TRACE=1` 打印（`[GPU-BARRIER]`）。
- hidden-row/text_encode 路径当前使用 CPU scratch；强制 Vulkan 拒绝该模式。
- Auto 的失败 chunk 从已提交 KV/shadow 前缀重算；CPU 重试也失败时保留两个错误来源。
  强制 Vulkan 失败后丢弃不安全的 GPU session，保留前缀并返回错误。
- Q5_K 的 **kernel** 证据现在是**逐位**的（真模型权重上的 GPU↔CPU 逐位比较，见
  `vulkan::matmul_iq::gpu_cpu_parity`），但**端到端模型**验收矩阵里还没有 Q5_K
  这一项；同一组 gate/up 权重格式不一致，
  或 Qwen3.5 存在未录制算子时，Auto 整体回退 CPU，强制 Vulkan 报错。

## 图像与 `--compute`：谁能在 Vulkan 上带图

规则只有一条（`src/app/text/runtime.rs::vulkan_allows_images`，实现是
`ComputePolicy::supports_vision`）：

| 架构 | `--compute vulkan` + 图像 | 原因 |
|---|---|---|
| **有视觉路径**（`qwen3` / `qwen3vl` / `qwen2vl` / `qwen3vlmoe` / `mage_vl` / `edgeinstant` / `qwen35` / `qwen35moe` / `qwen4exp` / `edge0` / `sensenova_loop`） | **放行** | 视觉塔在 CPU 编码，设备只跑它能跑的部分；完整路径架构走常驻解码器 + CPU 视觉 |
| **没有视觉路径**（llama 家族、`lfm2moe`、`lfm3`、`falcon-h1`、`mellum`、`spark2_5`、`dory`、`gemma4`…） | **拒绝**，报 "<arch> has no vision path; --mmproj/--image are not supported" | 这些 runtime 没有图像分支，放进去会静默丢掉媒体、只回答纯文本 prompt |

放行**不再**以 `has_complete_device_path` 为界。原因是那条界限保护不了新东西：
设备侧的量化 kernel 本来就不与 CPU 逐位一致（Q8_0 设备 kernel 与 CPU 的差异见
TODO-046），而这套漂移在完整路径架构的**纯文本**上早已被接受，于是"图像一律拒绝"
并没有挡住任何文本路径没有的数值风险。

**验证状态**（2026-11-10 实测，见 [统一计算验收](UNIFIED_COMPUTE_VALIDATION.md)）：
Qwen3.5-0.8B Q8_0 + Qwen3.5-0.8B-mmproj-F16 + 448×448 图像，CPU 与 Vulkan 都能出
连贯描述，视觉 embedding 两档逐位相同；文本差异与同模型 CPU F16↔F32 KV 的差异同量级。
`qwen3vl` 家族（上游 #224）与 `mage_vl`（本分支）另有实机证据。

已知不一致（**未改**）：CPU 策略对没有视觉路径的架构仍然静默忽略图像，只有 Vulkan
会明确报错。要统一需要给每个 runtime 加能力声明，属于独立的改动。

## 架构

- **dense chunk 提交**：每层的 RMSNorm、动态 activation 准备、Q/K/V、RoPE、KV 写入、
  attention、FFN 和 residual add 依次录入同一 command buffer，最终 logits 后统一提交；Qwen3.5 的分段规则见上。
- **F16 权重**：activation 先按 CPU contract 舍入为 F16，shader 从 `uint` storage buffer
  解包权重并分别保留 ARM64 FP16 和 AVX2/F16C 的累加/归约顺序，不要求 `storageBuffer16BitAccess`。
- **BF16 权重**：shader 从 `uint` storage buffer 解包 16-bit lane，并按
  `uintBitsToFloat(bits << 16)` 还原 BF16，不要求 16-bit storage feature。
- **Qwen3.5 token 事务**：dense KV delta、recurrent convolution state 和 SSM state 只在
  GPU token 成功后一起提交到 CPU shadow；失败 token 从上一个完整提交点在 CPU 重算。
- **常驻资源**：模型权重只上传一次；session arena、activation、完整 GPU KV 和 token delta
  在 session 创建时分配，算子之间不回传 activation。
- **设备优选**：先按 shader 的 workgroup / shared-memory 要求过滤，再按
  discrete > integrated > virtual > CPU 排序；候选初始化失败时继续尝试下一设备。
  baseline 不要求 Vulkan 1.3、`shaderInt64` 或整数点积，整数点积可用时选用 dp4a，
  否则使用 baseline pipeline。
- **预热**：上下文创建后立即跑一次 32×32 dummy matmul，吸收驱动首次 dispatch 的 JIT。
- **恢复**：只有设备/队列不安全才触发共享熔断；局部格式、配置、分配或 session 错误
  不等于设备损坏。idle 未确认的资源不能释放。legacy matvec 保留原看门狗；
  新会话按 Cpu/Auto/Vulkan 分别执行 CPU、事务回退、显式报错。

### 设计取舍（2026-09-04 立项时的决策；原 `VULKAN_INFERENCE_DESIGN.md` 已删除，内容吸收至此）

Vulkan 路径按「增量式 Vulkan 专用执行器」落地：设备 buffer、pipeline、命令录制和
GPU KV 状态归 Vulkan session 所有，CPU 模型始终是回退路径与正确性 oracle。当时
否决过的两个替代方案，结论至今仍然成立：

- 只扩展逐 matmul 的 offload 路径——消不掉提交、fence 和 CPU 往返的主导开销；
- 在跑通一条完整 Vulkan 路径之前先引入通用 graph / backend 抽象——会在没有验证
  抽象的情况下改动所有模型。

非目标（同样沿用）：不做 CUDA / 原生 Metal / ROCm / wgpu / 通用 backend 抽象
（wgpu 是独立的实验 feature）；不改模型文件；不宣称「所有模型都有 GPU 支持」，
支持范围按架构 × 张量格式矩阵逐格报告。

## 跨厂商统一验收流程

MoltenVK、Intel ANV、AMD RADV 和 NVIDIA 使用同一套命令，不为某个驱动放宽误差门限或删减
case。先把下面五个变量指向与模型清单 SHA-256 一致的本地文件；驱动选择只通过运行环境完成，
不修改命令本身。

```bash
VULKAN_Q8_0_MODEL=/path/to/Qwen3-0.6B-Q8_0.gguf
VULKAN_Q4_0_MODEL=/path/to/Qwen3-0.6B-Q4_0.gguf
VULKAN_Q4_K_M_MODEL=/path/to/Qwen3-0.6B-Q4_K_M.gguf
VULKAN_F16_EMBED_MODEL=/path/to/Qwen3-Embedding-0.6B-f16.gguf
VULKAN_QWEN35_BF16_MODEL=/path/to/Qwen3.5-0.8B-BF16.gguf

vulkaninfo --summary
bash scripts/vulkan-shaders.sh check
cargo fmt --check
cargo check --locked --features vulkan --lib
cargo check --locked --features vulkan --bin rust-model-inference
cargo check --locked --features vulkan --bin rust-model-server
cargo check --locked --features vulkan --examples

cargo run --release --locked --features vulkan --example vk_check
cargo run --release --locked --features vulkan --example vk_ops_check -- \
  --formats q4_0,q4_1,q4_k,q5_k,q6_k,f16,bf16

cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 --model "$VULKAN_Q8_0_MODEL"
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 --model "$VULKAN_Q4_0_MODEL"
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 --model "$VULKAN_Q4_K_M_MODEL"
cargo run --release --locked --features vulkan --example vk_model_check -- \
  embedding --model "$VULKAN_F16_EMBED_MODEL"
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen35 --model "$VULKAN_QWEN35_BF16_MODEL"

cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 --model "$VULKAN_Q8_0_MODEL" --benchmark
```

`vk_check` 必须完成五种 shape，完整 `vk_ops_check` 必须覆盖上面列出的全部权重格式；Q5_K
在这里仍只代表合成 kernel parity。五个 `vk_model_check` 都成功且 benchmark 输出五轮交替样本
及中位数后，才可把对应硬件行标成“已验证”。仓库级
`cargo test --all-targets --locked --features vulkan` 也要运行，但其与硬件验收分开记账，避免既有
集成测试编译失败掩盖或冒充 Vulkan 结果。

验收模型清单：

| 模型 | bytes | SHA-256 |
|---|---:|---|
| Qwen3-0.6B-Q8_0.gguf | 639,446,688 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| Qwen3-0.6B-Q4_0.gguf | 382,156,480 | `33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb` |
| Qwen3-0.6B-Q4_K_M.gguf | 396,705,472 | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Qwen3-Embedding-0.6B-f16.gguf | 1,197,629,632 | `421a27e58d165478cc7acb984a688c2aa41404968b0203e7cd743ece44c54340` |
| Qwen3.5-0.8B-BF16.gguf | 1,516,744,736 | `cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5` |

## 历史硬件矩阵（2026-09-04）

| Vulkan 栈 | GPU | shader / 五 shape | 完整算子 | 五模型 | 交替基准中位数（CPU → GPU，prompt/decode） | 状态 |
|---|---|---|---|---|---|---|
| MoltenVK 1.4.2，driver 0.2.2210 | Apple M3 Max | 通过 / 5/5 | 全部通过；Q5_K 仅合成 | 5/5 | 20.704/20.401 → 6.048/6.031 tok/s | **已验证** |
| Intel ANV | 未采集 | 未运行 | 未运行 | 未运行 | 未运行 | 未验证 |
| AMD RADV | 未采集 | 未运行 | 未运行 | 未运行 | 未运行 | 未验证 |
| NVIDIA Vulkan | 未采集 | 未运行 | 未运行 | 未运行 | 未运行 | 未验证 |

### Intel ANV 核显实测（2026-12-19）：Nanbeige4.3-3B 的设备路径

设备：Intel Core Ultra 5 125H（Meteor Lake-P 核显，ANV 驱动，Mesa 26.2.4，
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`）。设备侧报告
`int8 dot product: supported, shader f16: supported`。

模型：`models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q8_0.gguf`（4,434,786,912 bytes，
SHA-256 `ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097`），
F16 KV，context 512。

| 项 | 结果 |
| --- | --- |
| 设备路径 | 完整（`compute scope=resident_decoder backend=Vulkan`，69 submissions / 37 token） |
| 数值（相对 L2） | prefill 5.1e-2；32 步 greedy 最差 **8.2e-2**，scaled max 同量级 |
| 参照：host 自己的 F32 vs F16 KV | 同一 fixture **5.2e-2** |
| 功能门限（top-1 token） | 32/32 相同 |
| KV cache 对照 | 3.4e-2 |
| 交替基准中位数（CPU → 设备，prompt/decode） | 5.360/4.918 → **2.931/2.739** tok/s（wall 13.39 s → 24.28 s，**-81%**） |
| 设备缓冲峰值 | 4.08 GB（3.3 GB 权重 + arena） |

⇒ **核显上设备路径跑不过 CPU**，与仓库既有口径一致（见「设备路径比 CPU 慢」那条），
所以这一行只验了「跑得对」，**没有**验「跑得快」；独显上的复测仍未做
（TODO-134）。同一台机器上 **Qwen3 的设备路径建不起来**（aligned F64 档的 softmax 与
CPU 不符：`long softmax F16 mismatch at 20`），这是该设备与该模型的问题，与本次改动
无关（基线同样失败）。

Apple 行的 `vulkaninfo --summary` 为 Vulkan API 1.4.357、integrated GPU、driver ID
`DRIVER_ID_MOLTENVK`。当时五模型结果为：Q8_0、Q4_0、Q4_K_M 的 prefill 最大绝对误差均为
0，且各自 32/32 greedy token 相同（submission 分别为 37、36、36）；F16 embedding 的三个
向量最大绝对误差为 `4.267e-4`、`4.156e-4`、`6.245e-4`，排序一致且共 26 submissions；
Qwen3.5 BF16 prefill 最大绝对误差为 `2.956e-5`，32/32 token 相同，共 36 submissions。

## Qwen3 Q8_0 实机门禁（2026-09-04）

设备：Apple M3 Max；Vulkan Loader/API 1.4.357；MoltenVK 1.4.2，driver 0.2.2210。

模型：`/Users/gouzi/Documents/git/rust-model-inference/models/Qwen3-0.6B-Q8_0/Qwen3-0.6B-Q8_0.gguf`
（639,446,688 bytes，SHA-256
`9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`）。

```bash
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/Qwen3-0.6B-Q8_0/Qwen3-0.6B-Q8_0.gguf
```

固定 prompt `法国的首都是`（5 tokens）、F16 shadow KV、4 CPU threads、temperature 0：
完整 prefill logits 在 `abs <= 2e-3 + 2e-3 * abs(cpu)` 门限内，实测最大绝对/相对误差均为
0；32/32 greedy token ID 相同；5 个 prompt token 加 32 个 decode token 共 37 次 Vulkan
submission。

## Qwen3 F16 embedding 实机门禁（2026-09-04）

模型：`/Users/gouzi/Documents/git/rust-model-inference/models/qwen-embedding/Qwen3-Embedding-0.6B-f16.gguf`。

```bash
cargo run --release --locked --features vulkan --example vk_model_check -- \
  embedding \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/qwen-embedding/Qwen3-Embedding-0.6B-f16.gguf
```

三个固定文本先在 CPU 计算完整 hidden rows，再启用 Vulkan 通过同一 `text_encode` API 计算；
均取最后一行并按相同 F32/F64 contract 做 L2 归一化。全向量满足
`abs <= 2e-3 + 2e-3 * abs(cpu)`，查询对两个文档的 cosine 排序相同；26 个输入 token
对应 26 次 Vulkan submission。

## Qwen3.5 BF16 实机门禁（2026-09-04）

设备：Apple M3 Max（MoltenVK）。

模型：`/Users/gouzi/Documents/git/rust-model-inference/models/qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf`
（1,516,744,736 bytes，SHA-256
`cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5`）。

```bash
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen35 \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/qwen3.5-0.8B/Qwen3.5-0.8B-BF16.gguf
```

固定 prompt 为 4 tokens；prefill logits 满足
`abs <= 2e-3 + 2e-3 * abs(cpu)`，实测最大绝对误差 `2.956e-5`、最大相对误差
`1.830e0`（相对误差峰值对应接近零的参考值）；32/32 greedy token ID 相同；4 个
prompt token 加 32 个 decode token 共 36 次 Vulkan submission。输出格式摘要为
`matmul={BF16};auxiliary={F32};backend=vulkan`。

## 历史交替基准（2026-09-04）

```bash
cargo run --release --locked --features vulkan --example vk_model_check -- \
  qwen3 \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/Qwen3-0.6B-Q8_0/Qwen3-0.6B-Q8_0.gguf \
  --benchmark
```

一次 CPU/GPU warmup 后，按 CPU→GPU 交替采五轮；单位均为 tokens/s：

| 样本 | CPU prompt | CPU decode | Vulkan prompt | Vulkan decode |
|---:|---:|---:|---:|---:|
| 1 | 20.742 | 20.535 | 6.057 | 6.031 |
| 2 | 20.686 | 21.217 | 5.970 | 6.032 |
| 3 | 20.979 | 17.800 | 6.060 | 5.791 |
| 4 | 17.683 | 20.251 | 6.048 | 6.046 |
| 5 | 20.704 | 20.401 | 6.042 | 6.023 |
| **中位数** | **20.704** | **20.401** | **6.048** | **6.031** |

prompt speedup 0.292×，decode speedup 0.296×，`acceleration=false`。当前 M3 Max 上的
MoltenVK 路径是正确性后端，不宣称比 4-thread CPU 更快。

## 仓库测试边界（2026-09-04）

`cargo test --all-targets --locked --features vulkan` 在运行测试前以 101 退出，原因是四个既有
集成测试没有跟上当前公开接口：

- `tests/gemma4_reference.rs` 导入不存在的 `app::run_gemma4` 和 `Gemma4Request`；
- `tests/parity_trace.rs` 未启用 `parity-trace` feature，却直接引用受该 feature 保护的模块；
- `tests/q8_0_parallel_matmul.rs` 导入已不存在的 `ops::matmul_q8_0_quantized`。
- `tests/quantized_inference.rs` 仍使用已移除的 `Q4_KWeight`、旧版单参数 kernel 构造器和
  缺少 Q8_K 输入参数的 `forward_prepared` 调用，共产生 10 个编译错误。

因此不宣称全仓测试通过；该结果与本页明确列出的 shader、build、合成算子和五个实模门禁
分开报告。

## 已知问题与调试开关

- **ANV/Meteor Lake 偶发 wedge**：层 matmul dispatch 间歇性阻塞在驱动内部
  （`vkWaitForFences` 超时不生效）。看门狗超时后放弃该调用并 CPU 重算，进程不再挂死；
  被放弃的线程可能在驱动内持续自旋（占用 1 核直到进程退出）。
- **保活与 fence 自旋等待（这台驱动，别再试）**：保活（`RMI_QWEN4_KEEPALIVE_ROUNDS`，
  默认 0）让设备每层快 50–90 µs，但保活排队与等待的开销正好抵消 ⇒ **墙钟不动**；
  `get_fence_status` 轮询与零超时 `wait_for_fences` 轮询**都会把暖机搞坏**（读到脏
  数据，期望 32 差 32），暖机一坏整个 Vulkan 设备被禁用、进程静默退回 CPU ⇒ 这两条
  路**不要再试**。设备空着会掉频（轮间空转 1 ms 后从 220 GB/s 掉到 16.9 GB/s），但
  **填满设备本身要花时间** ⇒ 「让设备别闲下来」不是解法，**颗粒度**才是。详见
  [`QWEN4.md`](QWEN4.md)。
- **共享 GEMV 入口缺少行数下界**：`matmul_q8_0_quantized_parallel_rows` 只有
  `n_in` 上界，`rows = 1` 的调用也会上设备并各自 fence 一次。当某个模型的
  forward 是逐 token / 逐像素的细粒度循环时，这会比 CPU 慢一个数量级——
  Z-Image 文本编码器（16 token × 35 层 × 7 投影 = 3920 次单行提交，
  GPU 5.42 s vs CPU 0.65 s）就是因此加了临时 gate；VAE 卷积曾以 76× 倒挂
  出现在 `#161`，由 `#164` 修复。**新增 offload 前应先确认 `rows` 足够大**，
  否则会在共享算子里给别的模型（如 DiT，8.8× 收益）埋下同类问题。
  临时解法是调用侧加作用域守卫（`ComputePool::disable_gpu_matmul_for_scope`），
  不要在共享算子里按模型加分支。
- **行跨度与行内 span 是两个数（Z-Image Q/K norm + interleaved RoPE 上设备的教训）**：
  DiT 的 QKV 是逐行交错 `[Q|K|V]`（`QKV_WIDTH`），Qwen3 是分块 `[整块 Q|整块 K]`。
  照搬分块语义把 `q_heads*head_dim` 当行跨度传入，着色器按 `q_stride=3840` 寻址而真实
  间距是 `QKV_WIDTH=11520` —— 只有第 0 行落在正确位置，其余行整体错位；行跨度整除
  缓冲长度时**不会越界报错**，只会静默写坏 K 与 V。行内 Q→K 同属一个 region、仅靠
  `k_word` 无法区分，K 每行基址还缺 `HIDDEN` 偏移。修复是 record 函数显式传
  `q_row_stride` / `k_row_stride`，push constant 加 `k_base`；两个 bug 都是自检抓到的，
  不是渲染对比发现的。守卫 `gpu_interleaved_qk_norm_rope_matches_the_host_chain` 断言
  **V 与输入逐位相同**（V 未被触碰是 K 基址算错的唯一可观测信号）。Q/K 与 host 链的
  比对**不是逐位**：设备的 `sqrt` 不保证正确舍入（host 是），倒数 RMS 差 1 ULP，
  经旋转的减法相消后逐值差异被放大；守卫因此用
  `16 × f32::EPSILON × 成对幅值` 作线（实测最坏 3.354，NVIDIA 与 lavapipe 同值），
  缩小形状的同一守卫在 lavapipe 上跑进 CI。见 `COMPLETED_NOTES.md` §4.119 与 §4.120。
- **GPU 与 CPU 的「数学等价」写法差 1 ulp 也会破坏位对齐（Q8_0 量化倒数）**：CPU
  `quantize_q8_0_into` 用 `1.0 / scale`，shader 曾用 `divide(127.0, amax)` —— 数学等价
  但差 1 ulp，恰好把乘积从 tie（-20.5）挪成非 tie，round-to-even 分叉到 -21。修复：
  inverse 从已算出的 `scale` 出发 `divide_finite_normal(1.0, scale)`（精确舍入，与 CPU
  硬件除法一致），代价为零。同一条教训：**新增管线的索引必须追加在 `OPERATOR_SHADERS`
  数组末尾**——每个位置都是硬编码常量，插在中间会静默改绑别人的 SPIR-V；以及扩散
  多步会把微小差异放大成完全不同的轨迹，**不能用「与上一版 GPU 比」判断好坏，只能对
  CPU 参考比**。
- `RUST_GPU_TEXT=1`：恢复 Z-Image Qwen3 文本编码器的 GPU 投影（默认关，
  见 `docs/usage/z-image.md` 的 gate 说明）。
- `RUST_GPU_TRACE=1`：打印每次 dispatch 的序号/形状/耗时。
- `RUST_GPU_MAX_ROWS=<n>`：超过 n 行的 matmul 回退 CPU（0 = 全 CPU）。
- `RUST_GPU_TIMEOUT_MS=<n>`：单次 GPU 调用看门狗超时（默认 5000）。
- 正确性基准：`cargo run --release --features vulkan --example vk_check`。它逐行比较
  GPU 与 CPU 标量参考，覆盖 `(1024,1024)`、`(1024,3072)`、`(3072,1024)`、
  `(1024,151936)` 和 `(16384,32)`，判定条件为
  `abs(gpu - cpu) <= 1e-4 + 1e-4 * abs(cpu)`；Vulkan 错误、非有限输出或越界都会以
  非零状态退出。`vk_bench` 是独立吞吐基准。
- shader 唯一源码位于 `shaders/glsl/`；运行 `bash scripts/vulkan-shaders.sh update`
  重新生成，运行 `bash scripts/vulkan-shaders.sh check` 校验源码、SPIR-V 和 manifest。
- wgpu 后端（`--features wgpu`）当前未接入新分发路径，保持 CPU。

### 共享 dense 表达与数值模式

Qwen3 和标准 Llama 的会话共用 `compute::dense::run_dense_layer`：表达式携带
张量输入/输出与权重角色，CPU 共用 `DenseCpu`，Vulkan 记录同样的算子连接。
新增受支持算子的组合可以复用后端实现；新增算子仍需各后端实现自己的 kernel。
GPU 提交与状态回退仍在 chunk 边界。

权重存储由 `GpuWeightFormat` 表示，数值契约由独立的 `GpuMatmulMode` 表示。
F16 storage + RoundedInputF32 保留 VAE 和 Z-Image refiner 的输入 F16 舍入、F32 累加；F16/BF16 storage
+ Dot 保留对应 CPU dot 的归约契约及设备资格。不会仅凭权重 dtype 替换计算精度。
本次复用没有开放新的 Auto workload，当前验证与限制见
[共享算子验收](UNIFIED_COMPUTE_VALIDATION.md#共享算子表达验收2026-10-09)。
