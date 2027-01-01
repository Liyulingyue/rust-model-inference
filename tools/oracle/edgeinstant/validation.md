# EdgeIn-Omni-2B Thinker 验证

## 范围和方法

本次覆盖 `EdgeInstantForConditionalGeneration` 的文本输出与候选评分。语音输出与双工会话另见[语音验证](voice.md)。权重、参考运行及两端复测命令见[复现说明](README.md)。所有测试都在同一台 Apple M4（16 GiB）上完成。使用四个 CPU 线程，最大上下文 512，batch 1，预填充块 64，温度 0，关闭思考。

- 官方参考为 [ModelScope](https://modelscope.ai/models/EdgeInstant/EdgeIn-Omni-2B) 版本 `927510e582bdaf975425fb592f0262249a60af41` 的代码及原始 safetensors，使用 PyTorch 2.15.0、Transformers 5.12.1、CPU、`dtype="auto"`。用官方处理器渲染问题和媒体，用官方 `generate` 逐步贪心解码。
- BF16 与 F32 的 187 个矩阵读回后和 BF16 原始值一致。F16 读回的最大绝对误差为 2.98e-8。浮点格式以发布权重运行的模型为对照。视觉塔使用 F16 矩阵，音频塔为 F32。
- 每种块量化格式使用 gguf-py 0.19.0 独立解码该文件的 187 个矩阵并注入官方模型，保留权重绑定、官方浮点参数与音视频处理路径。注入时转回官方模型的 BF16 存储。该路径与 Rust 低精度内核的激活量化及归约次序不同。量化对原模型的偏移和 Rust 对各自参考的偏移分开记录。
- 固定样例要求输入 token 一致，最多三步贪心 token 一致（含 EOS），HTTP 普通和流式响应拼接出的文本等于去掉 EOS 的官方结果。音频投影接受余弦相似度 ≥ 0.999。同一后端 CLI 与 HTTP 的 JEV 选项概率差上限为 1e-4。浮点 logits 和投影都不作逐位判定。
- JEV 是仓库的候选评分协议。测试使用 `The sky is blue.`、`Is the sky blue?` 与 `Yes/No`，包含附带相同媒体的请求。检验范围为两端的分布、选项和路由一致性。该协议没有官方准确率基准。

## 固定输入

[fixtures.json](fixtures.json) 记录输入 ID、官方输出、逐步最高 logit。控制标记、Unicode 归一化、汉字、组合重音、制表符、数字和天城文的额外分词探针见 [tests/edgeinstant.rs](../../../tests/edgeinstant.rs)。

| 输入 | 提问 | 展开后长度 | 官方贪心 token ID |
|---|---|---:|---|
| 文本 | What is the capital of France? | 19 | 760, 6511, 314 |
| 256 × 256 红色 PNG | What color is the image? | 85 | 760, 2099, 369 |
| 0.32 秒 440 Hz 正弦波 | Is there a sound? | 24 | 2665, 248046 |
| 两秒 2 fps 红色视频 | What color is the video? | 43 | 760, 2678, 369 |

官方模型对短正弦波返回 `No` 并结束生成。这只证明实现的行为可对照，不能用它推断声音检测是否准确。

在 Q8_0 CPU 上将上限扩到 12 步。下表记录官方参考与 Rust 的实际 token，248046 是 EOS。

| 输入 | 官方 | Rust |
|---|---|---|
| text | 760, 6511, 314, 9338, 369, 2972, 57590, 159034, 248046 | 760, 6511, 314, 9338, 369, 2972, 57590, 159034, 248046 |
| image | 760, 2099, 369, 2972, 1114, 159034, 271, 2064, 369, 264, 6235, 11 | 760, 2099, 369, 2972, 1114, 159034, 271, 2064, 369, 264, 6235, 11 |
| audio | 2665, 248046 | 2665, 248046 |
| video | 760, 2678, 369, 2438, 13, 248046 | 760, 2678, 369, 2438, 13, 248046 |

额外使用 macOS Samantha 合成的英文数数语音测试转写。输入为 54061 个 16 kHz 单声道采样，WAV 文件 SHA-256 为 `452bb92e675abb78f270383297c1911b5856ea2310dbe328d0faa3ae64d91a0f`。问题是 `Transcribe this audio.`。官方和 Rust 的 Q8_0 CPU 输入都是 64 个 token，其中 44 个音频位置。两端生成序列都是 `3833, 11, 1330, 11, 2250, 11, 2943, 11, 4097, 13, 248046`。CLI、HTTP JSON 和 SSE 均输出 `One, two, three, four, five.`。这三项独立于下表。

## 覆盖矩阵

每格依次代表文本、图片、音频、视频。`Y` 表示真实权重通过，`-` 表示未验证，`X` 表示失败。共 600 项通过。计算设备列记录混合解码器的实际后端。CPU 路径使用仓库共享 SIMD 和线程池。Auto 以实测分发为准。Vulkan 需要真实设备，视觉、音频和 JEV 仍包含 CPU 阶段。此表记录初版 F32 KV。F16 KV 矩阵和语音入口的额外验证见[后续验证](voice.md)。未导出 IQ 格式。

| 权重 | 请求 | 实际 | CLI 生成 | HTTP JSON | HTTP SSE | CLI JEV | HTTP JEV |
|---|---|---|---|---|---|---|---|
| bf16 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| bf16 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| bf16 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f16 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f16 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f16 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f32 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f32 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| f32 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q8_0 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q8_0 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q8_0 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_0 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_0 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_0 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_1 | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_1 | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_1 | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q5_k | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q5_k | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q5_k | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q6_k | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q6_k | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q6_k | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k_m | cpu | Cpu | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k_m | auto | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |
| q4_k_m | vulkan | Vulkan | `YYYY` | `YYYY` | `YYYY` | `YYYY` | `YYYY` |

附加的 Q8_0 CPU 分组 JEV 验证了四种输入的 CLI 和 HTTP。两端第一组选项 A 的概率依次为 0.99999702、0.99079609、0.99997723、0.78500324。

## 数值和设备证据

“源一致”表示该格式的参考输出与原始发布权重相同的样例数。“最小间隔”是四例所有参考步骤中第一与第二名的最小 logit 差。“步数”和“最大偏差”来自实际完成的 CLI 生成，比较相同前缀下第一名的 logit。JEV 列是已测 CLI 与 HTTP 的最大概率差。提交数来自 `RMI_COMPUTE_TRACE=1` 的设备累计计数，按上表各行实际完成的 CLI 生成顺序列出，冷启动单进程。开启 parity trace 会使设备按单 token 预填充，提交数不能直接代替吞吐量。

| 权重 | 请求 | 源一致 | 最小间隔 | 步数 | 最大偏差 | JEV | Vulkan 提交数 |
|---|---|---:|---:|---:|---:|---:|---|
| bf16 | cpu | 4/4 | 0.875 | 11 | 0.1002 | 0 | 0, 0, 0, 0 |
| bf16 | auto | 4/4 | 0.875 | 11 | 0.1044 | 0 | 160, 622, 216, 328 |
| bf16 | vulkan | 4/4 | 0.875 | 11 | 0.1044 | 0 | 160, 622, 340, 328 |
| f16 | cpu | 4/4 | 0.875 | 11 | 0.1030 | 0 | 0, 0, 0, 0 |
| f16 | auto | 4/4 | 0.875 | 11 | 0.1008 | 0 | 160, 622, 216, 328 |
| f16 | vulkan | 4/4 | 0.875 | 11 | 0.1008 | 0 | 160, 622, 340, 328 |
| f32 | cpu | 4/4 | 0.875 | 11 | 0.1010 | 0 | 0, 0, 0, 0 |
| f32 | auto | 4/4 | 0.875 | 11 | 0.1010 | 0 | 160, 622, 216, 328 |
| f32 | vulkan | 4/4 | 0.875 | 11 | 0.1010 | 0 | 160, 622, 340, 328 |
| q8_0 | cpu | 4/4 | 0.875 | 11 | 0.3441 | 0 | 0, 0, 0, 0 |
| q8_0 | auto | 4/4 | 0.875 | 11 | 0.2824 | 0 | 287, 1145, 367, 599 |
| q8_0 | vulkan | 4/4 | 0.875 | 11 | 0.2824 | 0 | 287, 1145, 491, 599 |
| q4_0 | cpu | 4/4 | 0.500 | 11 | 0.1999 | 0 | 0, 0, 0, 0 |
| q4_0 | auto | 4/4 | 0.500 | 11 | 0.1798 | 0 | 287, 1145, 367, 599 |
| q4_0 | vulkan | 4/4 | 0.500 | 11 | 0.1798 | 0 | 287, 1145, 491, 599 |
| q4_1 | cpu | 4/4 | 0.625 | 11 | 0.1807 | 0 | 0, 0, 0, 0 |
| q4_1 | auto | 4/4 | 0.625 | 11 | 0.2937 | 0 | 287, 1145, 367, 599 |
| q4_1 | vulkan | 4/4 | 0.625 | 11 | 0.1948 | 0 | 287, 1145, 491, 599 |
| q4_k | cpu | 4/4 | 0.625 | 11 | 0.4549 | 0 | 0, 0, 0, 0 |
| q4_k | auto | 4/4 | 0.625 | 11 | 0.2902 | 0 | 287, 1145, 367, 599 |
| q4_k | vulkan | 4/4 | 0.625 | 11 | 0.4000 | 0 | 287, 1145, 491, 599 |
| q5_k | cpu | 4/4 | 0.625 | 11 | 0.2436 | 0 | 0, 0, 0, 0 |
| q5_k | auto | 4/4 | 0.625 | 11 | 0.5277 | 0 | 287, 1145, 367, 599 |
| q5_k | vulkan | 4/4 | 0.625 | 11 | 0.2439 | 0 | 287, 1145, 491, 599 |
| q6_k | cpu | 4/4 | 0.875 | 11 | 0.3034 | 0 | 0, 0, 0, 0 |
| q6_k | auto | 4/4 | 0.875 | 11 | 0.3038 | 0 | 287, 1145, 367, 599 |
| q6_k | vulkan | 4/4 | 0.875 | 11 | 0.3560 | 0 | 287, 1145, 491, 599 |
| q4_k_m | cpu | 4/4 | 0.750 | 11 | 0.3303 | 0 | 0, 0, 0, 0 |
| q4_k_m | auto | 4/4 | 0.750 | 11 | 0.3650 | 0 | 287, 1145, 367, 599 |
| q4_k_m | vulkan | 4/4 | 0.750 | 11 | 0.2617 | 0 | 287, 1145, 491, 599 |

独立检查音频投影器输出，在转为 Thinker 输入精度之前比较完整 FP32 缓冲区。长样例跨过一秒卷积分块和运行峰值边界。

| 输入 | 输出形状 | 余弦相似度 | 相对 L2 |
|---|---:|---:|---:|
| 440 Hz，0.32 秒 | 4 × 2048 | 0.999999999996 | 3.234e-6 |
| 754 Hz，1.13 秒 | 15 × 2048 | 0.999999999889 | 1.520e-5 |

[运行时间](performance.json)采用未打开 parity trace 的 Q8_0 本地 HTTP 请求，官方计时从调用 `generate` 开始。两者的计时边界和并行负载见[性能说明](../../../docs/develop/EDGEINSTANT.md#运行时间)。本记录未覆盖离散 GPU、长上下文、嘈杂语音或真实场景视频。

## JEV 与官方推理数值的对照

用官方处理器独立构造仓库的候选问题，四种输入的 token ID 与 Rust 一致，长度依次为 73、140、80、98。对官方最后一步的 A 和 B 两个 logits 单独做 softmax。下表首列数值为官方实现中选项 A 的概率，按文本、图片、音频、视频排列。量化偏差比较同格式参考与原始权重。CPU、Auto 和 Vulkan 三列分别是 Rust 与同格式参考的最大绝对概率差，设备偏差取 Auto 或 Vulkan 相对 CPU 的最大值。此处不使用同后端 CLI 与 HTTP 的 1e-4 一致性阈值。

| 格式 | 参考 P(A) | 量化偏差 | CPU | Auto | Vulkan | 设备偏差 | 选项一致 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | 0.999995, 0.998968, 0.999965, 0.995390 | 0.000000 | 0.000959 | 0.000974 | 0.000974 | 0.000015 | 12/12 |
| f16 | 0.999995, 0.998968, 0.999965, 0.995390 | 0.000000 | 0.001158 | 0.001172 | 0.001172 | 0.000013 | 12/12 |
| f32 | 0.999995, 0.998968, 0.999965, 0.995390 | 0.000000 | 0.001151 | 0.001151 | 0.001151 | 0.000000 | 12/12 |
| q8_0 | 0.999996, 0.998675, 0.999969, 0.994089 | 0.001301 | 0.001616 | 0.001530 | 0.001530 | 0.000582 | 12/12 |
| q4_0 | 0.999965, 0.998675, 0.999942, 0.997199 | 0.001809 | 0.000563 | 0.000321 | 0.000321 | 0.000312 | 12/12 |
| q4_1 | 0.999969, 0.998968, 0.999965, 0.994089 | 0.001301 | 0.001670 | 0.000863 | 0.000863 | 0.000807 | 12/12 |
| q4_k | 0.999992, 0.952574, 0.999915, 0.939913 | 0.055477 | 0.070778 | 0.032803 | 0.032803 | 0.069904 | 12/12 |
| q5_k | 0.999989, 0.997199, 0.999972, 0.985936 | 0.009454 | 0.001112 | 0.008241 | 0.008241 | 0.009353 | 12/12 |
| q6_k | 0.999995, 0.999089, 0.999969, 0.995390 | 0.000121 | 0.000412 | 0.000631 | 0.000631 | 0.001019 | 12/12 |
| q4_k_m | 0.999994, 0.974043, 0.999976, 0.946597 | 0.048794 | 0.037446 | 0.023300 | 0.023300 | 0.014146 | 12/12 |

Q4_K 视频题是设备间偏差最大的样例。原始权重、Q4_K 同格式官方参考、Rust CPU、Rust Auto 和严格 Vulkan 的 P(A) 分别为 0.995390、0.939913、0.869135、0.939039 和 0.939039。官方参考用 BF16 存储解量化的矩阵，Rust 共享的 Q4_K CPU 内核将激活按 Q8_K 分块量化。数据不能单独归因到某个算子。需要使用概率阈值时，应在对应格式和后端上用目标任务另行校准。

## 文件和加载约束

所有 `edgeinstant-<format>.gguf` 的架构是 `edgeinstant`。固定 24 层，词嵌入 `token_embd.weight` 的 GGUF 维度为 `[2048,248320]`，线性注意力 `blk.0.attn_qkv.weight` 为 `[2048,6144]`，全注意力 `blk.3.attn_q.weight` 为 `[2048,4096]`，无独立输出矩阵。投影器架构为 `clip`，视觉类型 `qwen3vl_merger`，音频类型 `edgeinstant`。两个时间切片分别为 `v.patch_embd.weight` 和 `v.patch_embd.weight.1`，维度均为 `[16,16,3,1024]`。`align.proj.weight` 为 `[2048,16384]`。两组件必须提供同一个固定版本标记。原始数据 SHA-256 见[转换器](../../converter/edgeinstant/convert.py)。

| GGUF | 字节数 | 张量类型和数量 | SHA-256 |
|---|---:|---|---|
| `edgeinstant-bf16.gguf` | 3775709088 | BF16 × 187, F32 × 133 | `d3c1e643377d00bdc2abd1d03c88cc9c887a501935988b56babcca3450477f3e` |
| `edgeinstant-f16.gguf` | 3775709088 | F16 × 187, F32 × 133 | `c15166168d892ca681ba0b1185fecb9f0cc2bdab816e651b819539b434623a2e` |
| `edgeinstant-f32.gguf` | 7538261920 | F32 × 320 | `d217ddb831a19f72ac9a1563fef377398e92240c7483cf6820c5964924dedde1` |
| `edgeinstant-mmproj.gguf` | 2206717376 | F32 × 603, F16 × 100 | `e8b39729b38e040221850d8302b2cc57b656d14b7c0d121392bc38c069e9d25b` |
| `edgeinstant-voice.gguf` | 1608329984 | F32 × 526 | `cf51f6dbcae7bfb1a3b990252779ca4ecd8f480b2a5e6e0bbc6c057734013a50` |
| `edgeinstant-q4_0.gguf` | 1071374240 | Q4_0 × 187, F32 × 133 | `2b1b47891900765260a001c8011547835a2e526b38b4686805205dc607046620` |
| `edgeinstant-q4_1.gguf` | 1188954016 | Q4_1 × 187, F32 × 133 | `1ecc8ca337fc82e1cb007d06f6237bfb00873806426ad4a7635421f93387827e` |
| `edgeinstant-q4_k.gguf` | 1071374240 | Q4_K × 187, F32 × 133 | `cfa0b3b0ae887821e31f4cafbb86c349f4b29d55705ee47b5d0616b2e0bfc242` |
| `edgeinstant-q4_k_m.gguf` | 1281965984 | Q6_K × 31, F32 × 133, Q4_K × 156 | `d19457004191beb7e58f0858c213cbaf59eafc24383ef6706d2ec6c6b10b0e15` |
| `edgeinstant-q5_k.gguf` | 1306533792 | Q5_K × 187, F32 × 133 | `59af0d8d3fb0b03759c8dd0e14f4237c9d4f63645cab0c362295089dbafe40af` |
| `edgeinstant-q6_k.gguf` | 1556390816 | Q6_K × 187, F32 × 133 | `c2077f297448d677aef52d001470df2f11eaeb8785e1f230d8c0a65d2a4317ae` |
| `edgeinstant-q8_0.gguf` | 2012012448 | Q8_0 × 187, F32 × 133 | `6db924b918ac24a6e0da129a4924208adbe9cd0750a11feb78cf39313ab9ea80` |

## 回归和已知限制

语音设备缓存、BF16 流式投影、Apple M 系列双工调度和麦克风窗口的后续验证见[分段实测](streaming.md)。下列早期数据对应各自注明的执行路径。

- `boundaries.py` 检查裸模型请求图片/音频、误传主权重作投影器或语音组件、超出上下文及缺少语音组件的参数均被拒绝。缺少媒体的占位符请求和超出上下文请求在 SSE 开始前返回 HTTP 400。
- 在 `e1d564d9` 基线和本分支用同一输入 `2+2=` 生成三步。Qwen3-0.6B-Q8_0 的 CPU、Auto、Vulkan CLI 输出与 HTTP choices 均未改变。Qwen2.5-0.5B-Instruct-Q4_0 的 CPU、Auto CLI 输出不变，HTTP 文本接口与严格 Vulkan 的原有限制仍在。没有对所有共用调用方宣称真实权重回归。
- 默认库测试基线为 2262 通过、157 忽略、2 失败。接入后为 2265 通过、157 忽略、2 失败。同样的两个既有逐位断言分别是 `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise` 和 `ops::rope::tests::mrope_matches_ggml_sincos_bits`。没有修改其判定标准。编译目标仍为原来的 9 个二进制。
- `cargo clippy --locked --features vulkan,parity-trace --no-deps --lib --bin rust-model-inference --bin rust-model-server` 在基线归档和当前分支均报 11 个错误。逐项比较错误内容、文件和行号一致，涉及其他模型的编码器、扩散模型、Yue2 和 torch28 数学常量。EdgeInstant 模块无剩余 Clippy 诊断。

## PR 420 共享跟踪路径复验（2026-12-21）

在 Apple M4（16 GiB）上下载了 [Qwen4-35B-A3B-GGUF](https://modelscope.ai/models/unsloth/Qwen4-35B-A3B-GGUF) 的 `UD-Q4_K_S` 两个分片及 `mmproj-F16.gguf`，共 35,075,050,016 字节。文件字节数和 SHA-256 与发布清单一致。

| 文件 | SHA-256 |
|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf` | `abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080` |
| `Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-F16.gguf` | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

按 [Qwen4 oracle](../qwen4/README.md) 重新构建固定参考 llama.cpp `230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d`。参考为 CPU 构建，禁用 Metal、Accelerate、BLAS，本机 CMake 未找到 OpenMP。Rust 提交 `41ecc7443b93255854d1dbdee0e6a3937ffd7cd0` 使用 F32 KV、四线程、128 上下文和 64 预填充块。通过 `compare_text.py --threads 4` 的两个固定提示进行贪心对拍。

| 提示 | 输入 ID 数 | 贪心 ID 相同（含 EOS） | 中心化 top-10 交集 RMSE | 平均 top-5 交集 | 结果 |
|---|---:|---:|---:|---:|---|
| Hello | 13 | 10/10 | 0.960566 | 4.40000 | 通过 |
| 你好，请介绍一下你自己。 | 18 | 32/32 | 0.945236 | 4.21875 | 通过 |

沿用 Qwen4 量化测试门槛，要求输入和贪心 ID 精确一致、中心化 RMSE ≤ 1.6、平均 top-5 交集 ≥ 4。修订提交 `59f4d234e893af0903336e92d82b65178beed0c4` 和 `41ecc744` 又在同一配置、关闭 parity 跟踪的情况下分别重跑了完整 42 步。全部输入和输出 ID、`RUST_QWEN35_DEBUG_LOGITS=1` 输出的每一步 top-10 ID 与分数文本相同。

为复现 F2，分别构建 PR 基线 `bca047a29ae90dd368a333278e3d3ca7a67b2563` 和修订提交 `59f4d234`。使用 `cargo build --locked --profile release-fast --features vulkan,parity-trace --bin rust-model-inference`，在每个构建上对英文、中文分别执行 CPU 和 Auto，F32 KV、六步解码。Auto 启用实验性的最终 HC 混合器，预填充和主体 trunk 保持在 CPU。

```sh
RMI_COMPUTE_TRACE=1 RMI_QWEN4_VULKAN_HC=1 \
RMI_PARITY_TRACE="$TRACE" \
RMI_PARITY_FILTER=qwen4.hc_mixed,qwen4.ple_gates,qwen4.output_logits,qwen35.greedy_token_ids \
  "$B/rust-model-inference" --model "$MODEL" --prompt "$PROMPT" \
  --compute auto --kv-cache f32 --max-context 64 --prefill-batch-size 32 \
  --threads 4 --max-tokens 6 --temp 0
```

`MODEL` 为首个 GGUF 分片。CPU 重复命令时移除 HC 环境变量并改为 `--compute cpu`。按 `(name, layer, step, shape, occurrence)` 匹配记录，检查 `binary_path` 中全部 F32 字节和 `token_ids`。

| 提示 | 请求后端 | 记录数（基线 / 修订） | F32 元素数 | 基线与修订 | 实际 Vulkan HC 行数 |
|---|---|---:|---:|---|---:|
| 英文 | CPU | 745 / 745 | 2,964,552 | 逐位一致 | 0 |
| 英文 | Auto | 745 / 745 | 2,964,552 | 逐位一致 | 6 |
| 中文 | CPU | 950 / 950 | 3,374,172 | 逐位一致 | 0 |
| 中文 | Auto | 950 / 950 | 3,374,172 | 逐位一致 | 6 |

每个 Auto 请求的六行均有 `scope=qwen4.output_hc backend=Vulkan rows=1` 的实际分发证据。修订版 CPU 与 Auto 的 12 行 248,320 词 logits 最大绝对误差为 1.90735e-6，最大相对 RMSE 为 6.87416e-8，全部 greedy ID 相同，通过现有 0.05 / 0.003 门槛。Qwen4 的其他权重格式、图像推理及实验性的逐层设备链未纳入此次复验。

共享 trunk 默认保留原有 token-major 与 `trace_all` 行为。EdgeInstant 同步推理入口仅在 `RMI_PARITY_FILTER` 中每个显式检查点名称均以 `edgeinstant.` 开头时采用作用域内的批处理跟踪，退出及错误返回恢复原策略。62 个相关单测通过，22 个需要额外设备或权重的单测保持忽略；普通配置 `cargo check --locked --lib`、Vulkan 加 parity-trace 配置的 CLI 与 server 编译、格式检查和默认值审计均通过。

同一修订版用已有 EdgeInstant Q8_0 Thinker 和投影器复测自身入口。以 `fixtures.json` 为参考运行 `validate.py --compute cpu auto vulkan --kinds text image --routes cli-chat cli-jev cli-grouped http-chat http-jev http-grouped`，分别使用 F32、F16 KV，再在 F16 KV 下对音频运行相同六条入口并补测 `http-stream`。各 KV 使用独立测量目录。输入为文本、256 × 256 红色 PNG、0.32 秒 440 Hz 单声道 WAV。复用 `check.py` 的 ID、文本和 JEV 门槛。

| KV | CPU | Auto（实际 Vulkan） | 严格 Vulkan |
|---|---:|---:|---:|
| F32 | 12/12 | 12/12 | 12/12 |
| F16 | 19/19 | 19/19 | 19/19 |

93 次真实权重请求全部通过，30 组常规或分组 JEV 的 CLI/HTTP 选项概率最大绝对差均为 0。另在严格 Vulkan 的两个 KV 格式下分别关闭过滤跟踪，文本解码批次均为 `[19, 1, 1]`、图片均为 `[64, 21, 1, 1]`，与 `edgeinstant.input,edgeinstant.logits,edgeinstant.audio` 过滤跟踪的批次和生成文本一致。

Q8_0、F16 KV、严格 Vulkan 另运行 `check_voice.py "$B" "$G/edgeinstant-q8_0.gguf" "$W/voice" --compute vulkan --kv-cache f16 --trace`，检查语音专属路由和带过滤跟踪的双工入口。CLI 朗读与 HTTP WAV 的 15,360 个 PCM 样本相同，HTTP WAV 与流式 PCM 同样相同（两项相对 L2 均为 0）。WebSocket 完成录音、非法 ACK 校验、边听边放标记、取消、再次回答及 12 帧播放确认。持续麦克风与播放时钟的验收仍见 [TODO-135](../../../docs/develop/TODO.md#todo-135-edgein-omni-2b-在-m4-上持续实时全双工)。

## PR 420 第二轮审阅与 main 合并复验（2026-12-22）

将上游 `9911e95e2491038e18c096e669e4d21b60fd0814` 合入原 PR 头 `2d2a6950`，合并提交为 `96330f4f`，后续 CLI 预校验修正为 `6d22395ba6fee2b55d594dba3571304139e45baa`。TODO 文档以 main 为底稿保留完整内容，补回 EdgeInstant 的优先清单和 TODO-135，共增加 35 行。main 的其他 TODO 编号未碰撞。

共享采样契约收敛到 `TextRuntime::ranked_sampling()`。其中 `top_k: Option<usize>` 同时表示运行时是否接受覆盖和自身默认值。EdgeInstant 采用 `Some(0)` 与 `top_p=Some(1.0)`，MiniCPM5 保留默认 `Some(0)` 和 GGUF 的 nucleus 默认值。其他不接收覆盖的运行时沿用通用采样参数。以 Q8_0 真权重检查原分支时，CLI 的全局预校验报 `--seed requires Z-Image components, --tts or --tts-model`。修订版将已识别的 Thinker 采样能力传入相同的通用校验，CLI 和 HTTP 使用同一能力值。独立的文字 TTS 及双工任务继续使用各自的参数契约。

本机 Apple M4、4 线程、最大上下文 512、预填充 64、Q8_0 权重、固定 seed 42、温度 0.8、生成上限 6。CPU/F32 KV 使用裸 Thinker 和提示 `Tell me a short story about a fox.`，严格 Vulkan/F16 KV 使用 256×256 红色 PNG 和提示 `Describe this in a creative short phrase.`。CLI 与 `/v1/chat/completions` 在以下八个组合的输出文本全部相同。

| 采样设置 | CPU 文本 | Vulkan 图片 |
|---|---|---|
| 省略 top-k / top-p | `In the misty glen` | `A bold canvas of red,` |
| top-k 0 / top-p 1.0 | `In the misty glen` | `A bold canvas of red,` |
| top-k 7 / top-p 0.8 | `In the quiet, misty` | `A vivid canvas of crimson,` |
| top-k 1 / top-p 1.0 | `In the heart of the Whisper` | `A canvas of pure, vibrant` |

> **2026-12-28 起本表里的采样文本是旧口径的**（docs/develop/COMPLETED_NOTES.md §3.24）：CPU 侧的
> `sample_llama_cpp` 原先把温度加在 top_p 的 nucleus **之前**，而上游 llama.cpp
> 的默认链是 `TOP_P → TEMPERATURE` ⇒ nucleus 用的是**未加温**的 softmax。
> 改后（PR #477）与上游一致 ⇒ **带 nucleus 且温度 ≠ 1 的那几行文本会变**
> （本机的温度是 0.8）。表里「CLI 与 HTTP 的输出相同」这个结论不变
> （两侧走同一个 sampler）。

复测 CLI 命令为 `--temp 0.8 --seed 42 --max-tokens 6 --threads 4 --max-context 512 --prefill-batch-size 64`，对显式设置附加 `--top-k`、`--top-p`。HTTP 对应字段为 `temperature`、`seed`、`max_tokens`、`top_k`、`top_p`。同一 CPU 样例的 `/v1/responses` 默认和限制设置也与 CLI 文本相同，返回的采样值分别为 0 / 1.0 和 7 / 0.8。两个配置的贪心 CLI 与合并前的二进制生成相同文本。严格 Vulkan 的服务器日志有实际 `decoder backend=Vulkan` 分发。

裸 Thinker 的文本普通与分组 JEV 通过 CLI/HTTP 对拍，P(A) 分别为 0.9999957085 和 0.9999970198，选项均为 A。用同一服务分别请求 `/v1/jev/image` 与 `/v1/jev/image_grouped`，两次均返回 HTTP 400，错误为 `EdgeInstant media requires --mmproj`。投影器具备独立的 `ProjectorFamily::EdgeInstant`，其模型专用标记也用于拒绝与通用 Qwen 投影器的错配。

使用真实 Q8_0 主权重及配套投影器运行 `EDGEINSTANT_GGUF="$G/edgeinstant-q8_0.gguf" cargo test --locked --profile release-fast --features vulkan,parity-trace --test edgeinstant -- --include-ignored`，三项测试全过，包含固定 tokenizer、三个媒体类型的原生 projector family 及错误配对拒绝。

`cargo test --locked --profile release-fast --lib` 在原 PR 和最终代码上分别为 2287 / 2328 通过、161 忽略、1 失败。失败名单与数值相同，均为 `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise`，在 tokens=5、width=12、stride=16、offset=4 时对应 F32 bit pattern 为 3236000121 与 3236000120。该文件的 Git 内容与原分支一致。新增的采样默认值、CLI 预校验、专属投影器及无投影器 JEV 单测通过。

`cargo check --locked --profile release-fast --lib` 和 `cargo check --locked --profile release-fast --features vulkan,parity-trace --lib --bins` 通过。上游 MiniCPM5 接入实际使用了 `new_with_prepared_lowbit_device`、`TextTurn` 和 `ToolOutput`，共享的 Qwen35 `processed_tokens` 访问器及其纯测试快照辅助函数已限定在测试编译。三类点名的 dead-code 诊断均消失。main 和合并后的二进制目标均为 9 个，默认值审计匹配 150 个类型，346 个 shader manifest 哈希完整。

将 main 的 Git 归档独立构建为相同的 `release-fast`、`vulkan,parity-trace` CLI/server，复测共享调用方。

- Qwen4-35B-A3B UD-Q4_K_S 使用上一轮的两个提示、F32 KV、四线程、六步解码及相同的四项过滤检查点。英文 CPU/Auto 各 745 条，中文 CPU/Auto 各 950 条。总计 3390 条记录和 12,677,448 个 F32 元素，与独立 main 和上轮修订版的记录均逐位相同。Auto 的 12 次最终 HC 混合实际走 Vulkan。CPU/Auto 的全词表 logits 最大绝对误差 1.90735e-6、最大相对 RMSE 6.87416e-8，greedy IDs 全部相同。
- MiniCPM5-15B-A2.5B Q4_K_M 使用 CPU、F32 KV、四线程、上下文 128，提示 `Write a short creative sentence about a fox.`，温度 0.8、seed 42、上限 5。三个设置（默认、显式 top-k 0、top-k 7 / top-p 0.8）的 CLI、HTTP chat、HTTP responses 在 main 与修订版的文本均为 `The fox slipped through the`。前两个设置返回 top-k 0、top-p 0.949999988079071，第三个返回 7、0.8。保留了 GGUF 的 nucleus 默认值。
  > **同一口径提醒**（docs/develop/COMPLETED_NOTES.md §3.24，2026-12-28）：这条记录的文本 `The fox slipped through the` 来自旧的 nucleus 顺序（温度在前），改后与上游一致 ⇒ 文本会变；「三个设置的 CLI / HTTP chat / HTTP responses 一致」这个结论不变。
- Qwen3-0.6B Q8_0 作为通用采样能力的调用方，CPU/F32 KV、温度 0、提示 `The capital of France is`、上限 4。main 与修订版的 CLI 生成文本和 HTTP chat 文本均为 `The capital of France`。

继续使用 `validate.py` 和原 `fixtures.json` 回归 EdgeInstant Q8_0，F32 KV 测文本、图片的 CLI/HTTP 生成，F16 KV 测文本、图片、音频的 CLI/HTTP 生成以及普通和分组 JEV，音频另测 HTTP SSE。

| KV | CPU | Auto（实际 Vulkan） | 严格 Vulkan |
|---|---:|---:|---:|
| F32 | 4/4 | 4/4 | 4/4 |
| F16 | 19/19 | 19/19 | 19/19 |

共 69 次真实权重请求通过，18 组 JEV 的 CLI/HTTP 概率均相同。对照上一轮同权重、后端、KV 和输入的 15 次 CLI 生成，60 个检查点中 10,454,016 个 F32 元素及全部输入 ID 逐位一致，18 组 JEV 的跨提交概率最大绝对差为 0。两种 KV 的严格 Vulkan 文本和图像预填充批次分别为 `[19, 1, 1]`、`[64, 21, 1, 1]`，开关 EdgeInstant 过滤跟踪的批次及生成内容一致。

BF16/F16 KV 另在 CPU、严格 Vulkan 上各运行 8 次文本和图片 CLI/HTTP 生成及普通 JEV。CLI 输入 ID、六步 greedy ID 与 `fixtures.json` 的官方参考一致，CLI/HTTP 文本及同后端候选概率完全相同。CPU/Vulkan 六行全词表 logits 最大绝对误差为 0.085976，最大相对 RMSE 为 0.0066084，跨设备 JEV 概率最大绝对差为 3.97563e-5。沿用原有 ID 与概率验收标准，浮点归约差异以误差记录。

Q8_0、F16 KV、严格 Vulkan 的 `check_voice.py --trace` 复测通过。CLI 朗读、HTTP WAV 与流式 PCM 的 15,360 个样本完全相同，两项相对 L2 均为 0。WebSocket 处理非法 ACK、打断、重新回答并确认 12 帧。持续实时性能仍见 TODO-135。

## PR 420 第三轮审阅（F12 / F9，2026-12-22）

合入上游 `main@4a10a4a0193079bdaaf740fbdd483300a787aa95`，合并提交 `75c8b990`。共享 Qwen3.5 CPU 注意力的 V 缓存按原有行布局读取。F16 的连续行使用现有 `f16_slice_to_f32` SIMD 转换，选定行按索引转换，均复用 `attention_value_buf` 的 256 对齐零填充和同一 `dot_f32` 归约。K 的 mixed dot 固定为 head dimension，F16 缓存中的 K/V 舍入仍保留。所有使用共享 trunk 常规构造器的既有模型仍按 F32 KV 运行，本次 F16 的生产入口为 EdgeInstant 的常驻 Thinker、语音特征及状态窗口。F32 分支仍复制同一列或按同一选行索引载入。

### 可自动运行的数值门禁

- `qwen35_half_kv_uses_the_same_padded_value_reduction_for_dense_and_selected_rows` 采用可以用 F16 精确表示的、彼此抵消的 V 和一致的 K。检查 1–257 个可见位置、257/513 两种物理容量、密集/全选/稀疏行。新增单测在修复前于容量 257 的第 16 个输出失败（bits 3183476734 / 3183476736），修复后逐位通过。
- `qwen35_half_kv_logits_match_f32_on_cpu` 和 `qwen35_half_kv_logits_match_cpu_and_f32_on_device` 使用两层、GQA、奇数容量 263，以 64 行预填充块跨越 256 边界，再单 token 解码。对比每次调用返回的完整 8 词 logits，要求 greedy ID 一致、参考第一二名间距大于 0.002、最大绝对差 ≤ 0.002。CPU F32/F16、严格 Vulkan F32/F16 及同格式 CPU/Vulkan 均通过。
- 长序列的既有 `qwen35_online_attention_respects_cache_layer_causal_rows_and_gate` 扩展到 F32/F16 两种存储，覆盖两个缓存层的偏移、GQA、4096–4098 个可见位置及门控，与 F64 解析值的绝对误差小于 2e-4。两种存储在 Apple M4 MoltenVK 实测通过。
- 首轮远端 CI 在创建严格 Vulkan session 时被生产策略拒绝软件 ICD（`software Vulkan device is not an accelerator`）。CI 现通过 `qwen35_half_kv_attention_matches_padded_cpu_on_device` 直接绑定软件或物理 Vulkan 设备，驱动实际 dense-prepare 与 attention shader。覆盖第二个缓存层、奇数容量 263、255/256/257 可见位置的因果注意力，逐位检查 packed K/V 写入，并与 CPU 的 256 对齐归约结果比较（绝对误差 < 2e-4），F16/F32 设备结果绝对差 < 1e-3。Lavapipe CI 运行此算子门禁和在线注意力门禁，完整 session 的严格 Vulkan 门禁由物理 GPU 运行。 修订后的五条 CPU/设备相关门禁在 M4 MoltenVK 上重新执行，5/5 通过。
- 计算策略不再以“不是加速器”为由拒绝软件 ICD：慢与不能跑是两件事，严格策略（`--compute vulkan`）照用软件设备并打印 `compute requested=Vulkan backend=SoftwareIcd note=slower than the CPU kernels hint=use --compute auto for the CPU path`；自动策略仍留 CPU，因为那里设备不是更快的那条路。要求 F16 逐位相等的三个探针（注意力打分归约、F16 softmax 舍入、注意力值归约）在软件 ICD 上按仓库既有约定跳过——llvmpipe 不融合乘加，F16 舍入本就不同——F32 容差探针照跑。因此完整 session 的严格 Vulkan 门禁（`qwen35_half_kv_logits_match_cpu_and_f32_on_device`）现在能在 Lavapipe CI 里执行，物理 GPU 上仍逐位执行 F16 探针。
- 当次基线 `3bb4aa96` 的 `cargo test --locked --profile release-fast --lib` 实测 2329 通过、1 失败、161 忽略。合并与修复后实测 2331 通过、1 失败、161 忽略。两次失败均是同一未改动的 `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise`，在同一位置的 bit pattern 为 3236000121 / 3236000120。

### 真实权重对拍

复用上一轮的 Apple M4、四线程、同一 Thinker GGUF 和固定媒体。构建使用 `--profile release-fast --features vulkan,parity-trace`。通过 `validate.py --kv-cache f32|f16 --compute cpu vulkan` 分目录执行 Q8_0 文本、图片和声音的 CLI/HTTP 生成，以及 F16 KV 的 CLI/HTTP 普通 JEV。BF16 和 Q4_K 运行两个 KV 格式、两个后端的 CLI 文本。共 44 次请求通过 `check.py`，六组 JEV 的 CLI/HTTP 概率差均为 0，输入 IDs、贪心 IDs 与同一官方固定样例一致。

再用 Q8_0 裸 Thinker 对同一个长提示执行 CPU 和严格 Vulkan 的 F32/F16 KV，输入 391 个 token，均贪心生成 `Paris` 和 EOS。F16 分别用 `--max-context 512 --max-tokens 3` 和 `--max-context 768 --max-tokens 130`，实际 CPU 物理容量 394/521，Vulkan 物理容量 512/768。其它参数为四线程、64 行预填充块和 `--temp 0`。六次请求通过，两种容量下的四行完整 logits 共 993,280 个 F32 元素逐位一致。长提示为 `Please answer the final question in one word.\n`，随后重复 24 次 `The sky is blue, grass is green, and snow is white.\n`，最后为 `Question: What is the capital of France?`。

`compare_kv.py` 逐步读取 248,320 项完整 logits，要求相同输入、完全一致的 top-1 token、所列绝对差和相对 RMSE 门槛。下面的阈值用于所列固定样例。BF16 与各低比特格式的误差分别记录，低比特激活量化可放大 KV 舍入和浮点归约差异。

| 权重 / 样例 | 比较 | max abs 门槛 | 相对 RMSE 门槛 | 实测 max abs | 实测最大相对 RMSE |
|---|---|---:|---:|---:|---:|
| Q8_0 文本 / 图片 / 391 token 文本 | 同后端 F16/F32、同 KV CPU/Vulkan | 0.5 | 0.04 | 0.407925 | 0.026013 |
| Q8_0 音频 | 同后端 F16/F32 | 0.65 | 0.04 | 0.551507 | 0.033704 |
| Q8_0 音频 | F32 KV CPU/Vulkan | 0.65 | 0.05 | 0.525345 | 0.041197 |
| Q8_0 音频 | F16 KV CPU/Vulkan | 0.5 | 0.04 | 0.372793 | 0.028365 |
| BF16 文本 | 同后端 F16/F32、同 KV CPU/Vulkan | 0.15 | 0.015 | 0.077198 | 0.006677 |
| Q4_K 文本 | 同后端 F16/F32、同 KV CPU/Vulkan | 0.85 | 0.06 | 0.756288 | 0.052835 |

比较的 64 行完整 logits 均满足这组门槛及 top-1 token 一致。使用改动前的独立 `3bb4aa96` 构建补齐 Q8_0 音频和 Q4_K 文本的 F32/F16、CPU/Vulkan 基线（8 次请求）。Q8_0 音频 CPU 的 F16/F32 最大绝对差从 0.588549 降到 0.551507，F32 KV 的 CPU/Vulkan 差值 0.525345 与旧构建相同。Q4_K 文本的同后端 F16/F32 最大绝对差在 CPU 上从 0.650510 变至 0.756288，相对 RMSE 从 0.046217 降至 0.043693；严格 Vulkan 的 0.660287 / 0.045851 保持一致。Q4_K 的 F16 KV CPU/Vulkan 最大绝对差由 0.546122 变至 0.642872，相对 RMSE 由 0.041415 变至 0.052835。greedy ID 均一致。该低比特档已有较大的基线误差，按上表的独立容差记录。这些全词表差值与前文「最大偏差」列的各档参考 top-1 分数差具有不同的比较范围。

Q8_0 长提示的 CPU F16/F32 最大绝对差从 0.287810 降至 0.275905，严格 Vulkan 保持 0.312825。同一后端的旧/新 F32 KV 对照（Q8_0 文本、图片、音频、长提示与 Q4_K 文本）共 10 组、6,472,704 个 F32 比较元素逐位一致；6 组严格 Vulkan F16 KV 旧/新对照的 3,981,312 个 F32 比较元素也逐位一致。Q8_0 CPU F16 KV 的 JEV 旧/新最大概率差 8.85e-5，Vulkan 概率保持一致。CPU 与 Vulkan 下分别使用 Q8_0 F16 KV 运行 `check_voice.py`，CLI/HTTP WAV 与流式 PCM 分别在 13,440 和 15,360 个采样上相对 L2 为 0，WebSocket 打断后重答各确认 12 帧。

共享 trunk 的 Qwen4-35B-A3B UD-Q4_K_S 按上一轮同样的英文/中文、CPU/Auto、F32 KV、六步 decode 命令重跑。与 `3bb4aa96` 及独立 `main@9911e95e` 的四组轨迹 3,390 条检查点、12,677,448 个 F32 元素和 token IDs 逐位一致。Auto 的 12 行最终 HC 均实际执行 Vulkan，CPU/Auto 完整 logits 最大绝对差 1.90735e-6、相对 RMSE 6.87416e-8。其它使用共享 trunk 的既有模型仍通过 F32 的原构造器，相关单测已覆盖，缺少其余真实权重，未逐个复跑真权重推理。
