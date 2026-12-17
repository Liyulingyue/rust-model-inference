# Wan2.1-T2V-1.3B 验证记录

2026-12-17 在 Apple M4（16 GiB）、macOS 27.2.1、Vulkan Loader 1.4.363、MoltenVK 1.4.2 上实测。Rust 使用 `release-fast` 和 8 个线程。官方 PyTorch 2.8 CPU 参考使用 4 个线程。[复现命令](README.md) · [逐项指标、状态和 GGUF SHA-256](matrix.json) · [同机耗时](../../../docs/develop/WAN21.md)

## 模型契约与阈值

权重来自 ModelScope `020b9e59db399efa534e408fb295b14a75700daf`，参考代码固定在 Wan2.1 `9737cba9c1c3c4d04b33fcad41c111989865d315`。单个 `wan21` GGUF 包含 24 层 umT5-XXL、30 层 DiT、因果 VAE 解码器及 tokenizer。张量清单包含源 shape、源 dtype 及 patch 投影的 GGUF 存储 shape。[契约清单](../../../src/models/diffusion/wan21/contract.json)

主样例为 `A red kite in the wind.` 和 `blur`，16×16 像素、5 帧、16 fps、4 步 UniPC、CFG 5、shift 5、seed 42。CLI 注入官方的固定 CTHW 噪声，HTTP 从 seed 生成噪声。两边的正负 token ID 分别是 `[320, 4062, 273, 11744, 301, 312, 15854, 274, 1]` 和 `[273, 218798, 1]`，时间步为 `[999, 937, 833, 624]`。

| 验证项 | 验收标准 | 主矩阵实测 |
| --- | --- | --- |
| Token IDs、shape、时间步、固定输入噪声 | 精确相等 | 全部一致 |
| 文本上下文、sigma、DiT、CFG、各步 latent | 相对 RMSE ≤ 0.003，cosine ≥ 0.9999 | 最大相对 RMSE `1.7383e-5`，最小 cosine `0.9999999998512245` |
| VAE 解码 RGB，范围 [−1, 1] | RMSE / 2 ≤ 0.015 | 最大 `1.0667e-6` |
| MP4 解码结果 | 帧数、长宽、帧率一致，RGB24 的 RMSE / 255 ≤ 0.03 | 最大 `0.0016072` |

F32 以原始 checkpoint 的 CPU 输出为参考。其余格式由独立 NumPy 解码器读取同一个 GGUF，交给官方模块按 F32 计算。原生路径使用共享 SIMD、量化权重投影及设备 kernel，激活和累加为 F32。VAE、相对位置表、非矩阵张量及块大小未对齐的矩阵以 F32 存储。DiT 跨注意力使用 F32 K/V。模型的生成单位是视频，JEV 评分、文本自回归 KV 缓存及流式视频接口不适用。

## 端到端矩阵

每格分别运行 CLI 和真实 HTTP 请求。全部 54 次生成通过同权重对齐，每个格式和后端内的 CLI 与 HTTP MP4 字节一致。Auto 和严格 Vulkan 的 36 次生成也分别与对应的 CPU 入口对齐，浮点 checkpoint 的最大相对 RMSE 为 `1.6593e-5`。

[matrix.json](matrix.json) 的 62 个 `evidence` 路径相对于该文件，指向仓库中的 [31 份配对报告](reports/)。报告涵盖 54 次主样例、6 次补充生成及 2 次预期拒绝。每份分列 CLI 和 HTTP 的状态、耗时和成片 SHA-256。两个入口逐项结果相同，报告共用一组 `same_weight` 指标。有 CPU 对照时另列 `vs_cpu`。[Q4_K Auto 示例](reports/tiny/q4_k-auto.json) · [无设备拒绝示例](reports/tiny/q4_0-vulkan-no-device.json)

| GGUF | CPU（CLI / HTTP） | Auto（CLI / HTTP） | 严格 Vulkan（CLI / HTTP） |
| --- | --- | --- | --- |
| F32 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| F16 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| BF16 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q8_0 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q4_0 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q4_1 | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q4_K | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q5_K | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |
| Q6_K | 通过 / 通过 | 通过 / 通过 | 通过 / 通过 |

| 请求后端 | CPU / Vulkan 线性投影 | CPU / Vulkan DiT 注意力 | 截至最后一个 DiT 记录点的 Vulkan 提交 |
| --- | --- | --- | --- |
| CPU | 1864 / 0 | 480 / 0 | 0 |
| Auto | 1408 / 456 | 0 / 480 | 937 |
| 严格 Vulkan | 0 / 1864 | 0 / 480 | 2345 |

Auto 将部分小矩阵交给 CPU。umT5 相对位置偏置注意力、RoPE、归一化和采样器在 CPU 执行。VAE 使用共享 Conv3D 和注意力分发。严格 Vulkan 的 CLI 与 HTTP 服务启动时打印一次 `backend=partial arch=wan21`。

额外验证包括 F32 CPU DPM++（同主样例尺寸）和 F32 CPU 96×64、9 帧 UniPC，两种入口均通过。较大样例的 MP4 解码 RMSE / 255 为 `0.0173062`。隐藏 Vulkan loader 和 ICD 后，Q4_0 Auto 在两种入口均回退 CPU，严格 Vulkan CLI 和服务启动均报错。在最终构建上，9 种格式全部通过 HTTP 健康检查，F32 CPU CLI 复测通过 45 项比较，Q4_0 CPU 的 CLI 和 HTTP 文档示例也各通过 45 项比较。

HTTP 实测覆盖 400（几何、未知模型）、404（路由）、413（过大 JSON）、422（字段或 solver 非法）、429（并发请求）。两个最大长度且完全转义的提示词可到达参数校验。CLI 实测覆盖非法几何、无关模型参数、非法 solver 和无效噪声。

## Q4_K 分块去噪投影

2026-12-17 在同一台 M4 上，用 96×64、9 帧、16 fps、UniPC、CFG 5、shift 5、seed 42 单独验证分块内核。提示词和负面提示词沿用主样例。下表各项与官方 PyTorch 模块读取独立解码的同一份 Q4_K 权重比较，阈值与主样例相同。CLI 读入固定噪声，HTTP 根据种子生成的噪声完全一致。计时使用单独的 release 构建，见[分阶段性能](../../../docs/develop/WAN21.md)。

| 步数和入口 | 通过项 | 分块投影组 | 浮点检查点最大相对 RMSE | 最终 latent 相对 RMSE | VAE RMSE / 2 | MP4 RMSE / 255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 步 Auto CLI | 45/45 | 1440 | 0.000189 | 0.000142 | 0.0000491 | 0.01682 |
| 4 步 Auto HTTP | 45/45 | 1440 | 0.000189 | 0.000142 | 0.0000491 | 0.01682 |
| 4 步严格 Vulkan CLI | 45/45 | 1448 | 0.000209 | 0.000157 | 0.0000559 | 0.01655 |
| 4 步严格 Vulkan HTTP | 45/45 | 1448 | 0.000209 | 0.000157 | 0.0000559 | 0.01655 |
| 12 步 Auto CLI | 117/117 | 4320 | 0.000183 | 0.000105 | 0.0000506 | 0.01586 |
| 12 步 Auto HTTP | 117/117 | 4320 | 0.000183 | 0.000105 | 0.0000506 | 0.01586 |

评审修订后复跑了表中全部六项。相同步数和后端的 CLI 与 HTTP 成片逐字节一致。[分块对照数据](q4_k_tiled.json) 中的 `validation` 按步数、后端和入口分别记录成片 SHA-256 和分块调度次数。每条 `compute shader=q4_k_weight_only_tiled` 日志算一次，按网格尺寸分组后求和。严格 Vulkan 在 4 步时还将 8 组输出投影交给设备。

4 步 Auto 与严格 Vulkan 的 CLI 成片分别解码为 9 帧 RGB24。`auto_vs_strict_vulkan_4_steps` 记录每帧的通道差平方和。总和除以 165,888 个通道值后开方，再除以 255，得到两种模式之间的归一化 RMSE **0.01633**。表中最后一列各自以官方 CPU 为参考。

16×16 的 Q4_K Auto CLI 仅有两个 patch token，未启用分块。`tiny_4_steps_auto` 列出优化前后 41 个 F32 张量文件和 MP4 的 SHA-256，逐个相同。45 项检查包括这 41 个张量、正负提示词各一组 token ID、时间步序列和解码后的视频。

另用 16×16、5 帧、1 步的 Auto CLI 检查开关生效位置。正负提示词均为 55 个 token，各保留一个补零行。两个分支的文本 MLP 和 30 层交叉注意力 K/V 共执行 64 组 56 行的设备投影。尽管文本超过 16 行的分块门槛，分块调度次数仍为零。提示词和计数见 `text_cache_scope`。

分块优化阶段，开启 Vulkan 的 release-fast 库测试在基线 `054428e` 上有 2461 项通过、7 项失败、398 项忽略，优化后有 2462 项通过、7 项失败、399 项忽略。失败名单不变，涉及 Z-Image 两项、Gemma4 一项、attention value 一项及 Nemotron SSM 三项。单独运行的 9 项 Vulkan 设备测试全部通过，覆盖 Q4_K 分块、宽范围 F32 输入、分组尾块和原有通用解码器。全量 SPIR-V 复编与校验通过。

## 相对源权重的输出变化

用官方 CPU 路径比较原始 checkpoint 与各格式独立解码的权重。Q8_0 的最终 latent 相对 RMSE 为 0.00664，Q4_K 为 0.06492，Q4_0 为 0.09749。八种非 F32 格式的短片解码 RMSE / 255 为 0.00167–0.01857，完整数值记录在 `source_to_format_drift`。[格式对照数据](matrix.json)

## 自审与回归

- 修正 Wan UniPC 二阶校正的求解系数，增加独立数值断言。trace 名包含步索引，重复整数时间步也能分别定位。
- 修正 HTTP 双提示词的 JSON 长度上限，启动时检查 GGUF 的张量 payload 及入口参数。单测覆盖缺失张量、shape、dtype、长度以及两条提示词的转义边界。
- 通用 CLI 和 HTTP 文生视频入口与 FastFrames 共用。FastFrames 的真实 tokenizer fixture 通过。Wan 复用 DreamX 的 umT5 block，通过参数提供权重前缀和投影执行器。DreamX 的完整模型推理缺少本地 bundle。
- Wan 与 Astronex 共用 UniPC 主流程，Astronex 构造器采用原校正系数。用基线源码对比 shift 5、10 各 8 步，时间步与 latent 逐位一致。FastFrames、DreamX、Astronex 和 Iris 的完整旧模型推理待有权重后复测。
- 初次适配时，`cargo test --locked --lib` 在基线 `661dc91` 上为 2,263 通过、1 失败、157 忽略，在适配分支为 2,277 通过、1 失败、159 忽略。两边同一失败 `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise`。另行运行的 Wan 真实 tokenizer、VAE fixture 通过。VAE fixture 的相对 RMSE 为 `1.1341e-6`。
- 评审修订后，7 个转换器测试与 2 个报告测试通过。对 9 个已有 GGUF 分别读回 1,175 个张量，名称、存储维度、类型和模型元数据均匹配。转换时在改名发布之前执行相同校验。
- 同步 `be934fde` 后，84 项相关 Rust 测试通过，含真实 tokenizer、VAE、设备线性投影和有序调度追踪。分块测试分别在普通模式与 `RUST_GPU_DISPATCH_TRACE=2` 下运行，计为一项。重编的 Q4_K SPIR-V 与优化版逐字节一致。
- 复测 CLI 六种非法输入，以及 CPU、Auto 和严格 Vulkan 各七种 HTTP 异常请求。状态码均符合预期。严格模式重复请求只在服务启动时打印一次混合执行提示，CPU、Auto 均无此提示。
- `cargo fmt --check`、`git diff --check` 以及带 `parity-trace,vulkan` 的 release-fast 构建通过。Cargo metadata 对照确认仍为同样 9 个二进制目标。

验证范围为上述短片。默认 832×480、81 帧、50 步的完整推理及其他 GPU 或驱动组合待验证，模型清单标为 Experimental。
