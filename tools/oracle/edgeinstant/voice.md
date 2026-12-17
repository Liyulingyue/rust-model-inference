# EdgeIn-Omni-2B 语音与缓存验证

以下结果来自一台 Apple M4，16 GiB 统一内存，四个 CPU 线程，MoltenVK，单条输入。权重版本、命令和输入生成方式见[复现步骤](README.md)，入口和消息格式见[使用说明](../../../docs/develop/EDGEINSTANT.md)。官方 Python 仓库固定在 [ce60d86f](https://github.com/EdgeInstant/EdgeIn-Omni-2B/tree/ce60d86f8f25127a1659fc9dfb05f5825c7750f4)。Python 只负责生成参考和驱动测试。

## 语音组件

`edgeinstant-voice.gguf` 使用架构 `edgeinstant_voice`，含 526 个 F32 张量。SHA-256 与长度见[文件清单](validation.md)。转换器校验 `model-duplex.safetensors`、`decision.safetensors` 和配置文件，检查共享码本的绑定，再把 BF16 无损扩展为 F32。卷积按时间和通道重新排列，转置卷积将当前步与上一输入步拼接，单步生成整个步幅。下表为 GGUF 维度顺序。

| 张量 | 形状 | 用途 |
|---|---|---|
| `talker.prefix` | 1024 × 9 × 1 | 语音前缀 |
| `talker.text_embedding.proj.weight` | 6144 × 1024 | 将三行 Thinker 隐藏状态映射到 Talker |
| `talker.codec_history_embeddings.0.weight` | 1024 × 2048 | 起始码本，与残差预测器共享 |
| `codec.upsample.0.0.conv.weight` | 1024 × 2048 | 声码器上采样 |
| `codec.decoder.1.block.1.conv.weight` | 3072 × 6144 | 波形解码器转置卷积 |
| `state_head.pos` | 256 × 49 | 48 个音频位置及一个汇聚位置 |
| `decision.temperature` | 2 | 播放和非播放时的决策温度 |

### 固定条件下的语音输出与双工判断

`voice_reference.py` 用 PyTorch CPU、种子 42 和官方模块生成参考。在离散码比较中关闭读头采样，码本按最高分选择。Rust 测试另行从 GGUF 读取参数。向量以参考范数为分母计算相对 L2，另检查余弦相似度大于 0.999。概率用最大绝对误差。有损计算没有逐位约束。

| 测试 | 误差上限 | 观测值 |
|---|---:|---:|
| 第一帧的 2,050 个 logits | 相对 L2 0.005 | 0.00000084 |
| 四帧码本解码的 7,680 个样本对官方整段解码 | 相对 L2 0.02 | 0.00000441 |
| 同一波形对官方流式解码 | 相对 L2 0.02 | 0.00000383 |
| 固定 48 行隐藏状态的八个声学分数，播放与非播放 | 绝对 0.002 | ≤ 0.000000179 |
| 固定九个位置和层的决策概率，两种播放状态 | 绝对 0.002 | < 0.000000001 |
| 3.84 秒真实录音窗口的音频塔输出 | 相对 L2 0.005 | 0.00001691 |

第一帧的 16 个贪心码本编号一致。在固定官方条件下，完整朗读的 7 帧码本、已读完的文本位置 `[0, 1, 2, 2, 2, 2, 2]` 和 EOS 均一致。13,440 个样本对官方整段波形的相对 L2 为 0.00000215。流式波形按每帧 1,920 个 24 kHz 单声道样本拼接。

### 端到端朗读

`Hello.` 通过发布版的语音问答前缀、一秒静音和两个强制文本 token 产生条件。比较每个 token 的输入嵌入、层 16 的输入残差、最终归一化三组 2,048 维向量。在 F16 KV 下有以下观测。参考为原始权重扩展到 FP32 的 PyTorch 模型。WAV 读回时将有符号 PCM16 除以 32,767。

| Thinker | 条件相对 L2 | 输出帧数 | 波形对照 |
|---|---:|---:|---|
| BF16 CPU | 0.002640 | 7 | 对完整官方参考相对 L2 0.0001813 |
| Q8_0 CPU | 0.017823 | 7 | 对完整官方参考相对 L2 0.0001813 |
| Q8_0 Vulkan | 0.016307 | 8 | 对相同 Vulkan 条件的官方流式参考相对 L2 0.0001617 |

**长度差异**。原始权重的参考有 7 帧，Q8_0 Vulkan 有 8 帧，不能把两者按样本直接相减。把 Vulkan 的 12,288 个条件值原样交给官方 `SpeechStream`，同样生成了 8 帧。比较两次官方回放，首帧的 16 个码本相同，第二帧的第三个码本首次不同，第四帧的首码从 1348 变为 1468。条件的余弦相似度仍为 0.999867。相同条件回放通过不代表量化前后的语音相同。

另用中文“你好，欢迎使用语音助手。”测试默认采样。Q8_0 CPU、F16 KV、种子 42 下，CLI 与 HTTP 均生成 28 帧，共 53,760 个样本、2.24 秒，PCM 相对 L2 为 0。把该 WAV 送回同一个 Thinker，温度 0，提示 `Transcribe this audio.`，转写得到相同句子和标点。此项只覆盖一次采样和回转写。

同一程序再分别回放两种 KV 的 Q8_0 条件。CLI 输出与使用完全相同条件的官方流式波形对照，长度均匹配。验收要求相对 L2 ≤ 0.02、余弦相似度 > 0.999。

| Thinker 后端 | KV | 条件相对 L2 | 官方与 Rust 帧数 | WAV 相对 L2 |
|---|---|---:|---:|---:|
| CPU | F16 | 0.017823 | 7 | 0.0001812 |
| CPU | F32 | 0.017188 | 8 | 0.0001639 |
| Vulkan | F16 | 0.016307 | 8 | 0.0001617 |
| Vulkan | F32 | 0.017283 | 7 | 0.0001812 |

### 真实录音与会话

`live_reference.py` 使用与[转写测试](README.md#speech-transcription)相同的 3.38 秒英文录音。左补零至 24 帧，用 48 帧梅尔谱块、48 个音频位置和前 8 层 Thinker 计算状态。决策测试对末尾提示、最后和第一个音频 token 分别读取 8、10、12 层输入，非播放，停顿计数 3，距离播放 50 帧。官方三个概率为 0.143339、0.800718、0.055943。状态和动作的最大绝对误差各须小于 0.02，动作须为继续听。

| BF16 Thinker | KV | 状态误差 | 动作误差 | 动作 |
|---|---|---:|---:|---|
| CPU | F16 | 0.000974 | 0.000390 | listen |
| CPU | F32 | 0.001714 | 0.000062 | listen |
| Auto | F16 | 0.000233 | 0.000871 | listen |
| Auto | F32 | 0.002511 | 0.000499 | listen |
| Vulkan | F16 | 0.000233 | 0.000871 | listen |
| Vulkan | F32 | 0.002511 | 0.000499 | listen |

`check_voice.py` 分开检查 CLI WAV、HTTP WAV、流式 PCM、语音回答和双工协议。同一组参数要求 24 kHz PCM 的形状一致且相对 L2 ≤ 0.002。Q8_0 CPU 配 F16 KV 的音频问答输出 11,520 个样本，视频问答输出 19,200 个样本，两者的批量与 SSE 波形误差均为 0。WebSocket 回放在第一段语音后确认第一帧，播放中追加麦克风数据并取消，拒绝越界和过期确认，验证新回答没有旧响应片段。JSONL 回放检查麦克风状态、起止边界和自动决策。

逐帧等待与实际采集时钟是两种不同的测试。Q8_0 严格 Vulkan、F16 KV 下，逐帧等待的 30 帧中位耗时为 0.787 秒。另一次在预热和清空后按 160 毫秒间隔发送相同的 30 帧，队列没有拒收，6 次观测覆盖全部输入。开始和结束分别报告第 1 和第 23 帧。最后两帧补充静音用于等待停顿判定。两种方式的动作均为 `listen`。这验证了事件和积压处理，不能证明对任意短话轮都能可靠打断。耗时见[模型说明](../../../docs/develop/EDGEINSTANT.md#语音耗时)。

### 语音入口覆盖

以下是 Q8_0 Thinker、共享 F32 语音组件的 `check_voice.py` 记录。CLI 运行直接朗读和语音回答，HTTP 运行 `/v1/audio/speech` 的整段 WAV 和流式 PCM，WebSocket 运行 `/v1/realtime` 的手动提交、打断、确认和后继回答。在每个组合内，朗读 CLI 与 HTTP、HTTP 整段与流式的相对 L2 均为 0。每次会话后继回答均收到了 12 帧的最终播放确认。

| 请求 | 实测 Thinker | KV | CLI 朗读帧数 | CLI 回答 | HTTP 两种输出 | WebSocket |
|---|---|---|---:|---|---|---|
| CPU | CPU | F16 | 7 | 通过 | 通过 | 通过 |
| Auto | Vulkan | F16 | 8 | 通过 | 通过 | 通过 |
| Vulkan | Vulkan | F16 | 8 | 通过 | 通过 | 通过 |
| CPU | CPU | F32 | 8 | 通过 | 通过 | 通过 |
| Auto | Vulkan | F32 | 7 | 通过 | 通过 | 通过 |
| Vulkan | Vulkan | F32 | 7 | 通过 | 通过 | 通过 |

BF16 CPU 配 F16 KV 也通过了这三类入口测试。音频与视频语音问答的 HTTP JSON 和 SSE 均在 Q8_0、F16 KV 的 CPU 与 Vulkan 复测。自动麦克风 JSONL 录音回放使用 Q8_0、F16 KV、Vulkan。其他存储格式共用相同接口，未逐一运行语音对话测试。JEV 评分只输出选项与概率，不使用语音生成器。

## F16 KV

`--kv-cache f16` 将每个稠密 K/V 元素从 4 字节改为 2 字节。CPU 的键按位置、值按维度存储，Vulkan 每个 32 位字打包两个半精度值。递归卷积和 SSM 状态仍用 F32。测试覆盖有符号半精度值、奇数容量、连续写入、快照转置和提交前的溢出检查。运行时内存还包括模型、计算缓冲区、递归状态和 GPU 的 CPU 副本，不能据此推算整个进程的内存减半。

F16 KV 的 600 项全部通过，覆盖 10 种 Thinker 存储格式、3 种后端、4 种模态和 5 条入口。与初版 F32 KV 合计 1,200 项。输入 ID、最多三步的贪心 token、HTTP 输出、JEV 选择均通过对应的参考检查。每个后端的 CLI 与 HTTP 选项概率相差不超过 1e-4。此处的 600 项不含语音输出。

### 检查范围与数值偏移

`validate.py --kv-cache f16` 沿用[初版的输入、入口与判据](validation.md)。每个存储格式分别跑 CPU、Auto、严格 Vulkan。每个后端含 4 种输入 × 5 个入口，分别为 CLI 问答、HTTP 普通和 SSE 问答、CLI JEV、HTTP JEV。Auto 的实际解码后端为 Vulkan。量化格式对照相同 GGUF 独立解量化后注入官方模型的结果。F16 KV 会舍入缓存中的键和值，同一后端的浮点分数与概率不要求与 F32 KV 相同。

下表用 `kv_stats.py` 比较缓存格式。每格依次列出各步最高分 token 的 logit 最大绝对差、四道 JEV 选择题的 P(A) 最大绝对差。它们记录两次运行看到的偏移，包含激活量化、预填充批量、设备归约和构建差异。表中 F32 KV 采用初版记录，F16 KV 在本次实现及复核期间运行。上游路由合并后，在同一构建上额外复测 Q8_0 的全部 120 个组合，三列的两个指标与表中一致。

| Thinker 存储 | CPU | Auto | Vulkan |
|---|---:|---:|---:|
| bf16 | 0.03290 / 0.000047 | 0.02819 / 0.000051 | 0.03805 / 0.000051 |
| f16 | 0.00596 / 0.000016 | 0.00557 / 0.000007 | 0.00651 / 0.000007 |
| f32 | 0.00234 / 0.000004 | 0.00226 / 0.000003 | 0.00247 / 0.000003 |
| q8_0 | 0.25514 / 0.000392 | 0.20543 / 0.000181 | 0.15059 / 0.000181 |
| q4_0 | 0.12891 / 0.000308 | 0.22565 / 0.000294 | 0.13811 / 0.000294 |
| q4_1 | 0.13575 / 0.000092 | 0.11349 / 0.000772 | 0.09114 / 0.000772 |
| q4_k | 0.21615 / 0.077506 | 0.28212 / 0.026687 | 0.23313 / 0.026687 |
| q5_k | 0.46462 / 0.004167 | 0.44139 / 0.002081 | 0.16830 / 0.002081 |
| q6_k | 0.27742 / 0.001690 | 0.37346 / 0.001434 | 0.52072 / 0.001434 |
| q4_k_m | 0.34345 / 0.017595 | 0.45371 / 0.025474 | 0.72254 / 0.025474 |

最大概率偏移出现在 CPU 的 Q4_K 视频选择题。P(A) 从 0.869135 变为 0.946641，选项仍为 A。以概率触发外部操作时，应使用实际部署格式和后端校准阈值。

以下每格四位依次为文本、图片、音频和视频。全部入口均已实现。`Y` 表示实测通过，`X` 表示未通过，`-` 表示未运行。CLI 和服务端命令见[复现说明](README.md#half-precision-kv)。

| 存储 | 请求 | 实测 | CLI 生成 | HTTP JSON | HTTP SSE | CLI JEV | HTTP JEV |
|---|---|---|---|---|---|---|---|
| bf16 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| bf16 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| bf16 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| f16 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| f16 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| f16 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| f32 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| f32 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| f32 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q8_0 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q8_0 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q8_0 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_0 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_0 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_0 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_1 | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_1 | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_1 | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q5_k | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q5_k | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q5_k | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q6_k | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q6_k | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q6_k | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k_m | cpu | Cpu | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k_m | auto | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |
| q4_k_m | vulkan | Vulkan | YYYY | YYYY | YYYY | YYYY | YYYY |

## 回归范围

- `cargo test --locked --profile release-fast --features vulkan,parity-trace --lib -- --test-threads 1` 在本机有 2,477 项通过、411 项忽略。与语音适配前的 `265440a1` 相比，9 个失败的名称相同，涉及 Z-Image 两项、Gemma4 两项、Qwen3 追踪、attention_value 和 Nemotron-H 三项。默认配置曾有 2,272 项通过、161 项忽略，失败的是初版记录中相同的两项浮点断言。单独运行的 4 个语音实权重测试均通过。
- 在固定工具版本下，`bash scripts/vulkan-shaders.sh check` 通过。转换器 5 项测试、带真实分词器的 Rust 集成测试、格式和默认值审计均通过。Clippy 的 11 个报错与初版的文件、行号和描述一致。
- 语音特征和决策需要 Thinker 中间层，现有会话只为草稿模型保留这类数据。复用混合主干的捕获逻辑，新增只取特征的会话。该模式在 CPU 和 Vulkan 都可省略词表投影，监听使用 8 层，决策只保留到最后一个捕获点所在层。普通生成仍走完整主干。仅采集外层事件时，追踪沿用生产的预填充批量。
- 语音专用的 F32 投影和卷积允许不同的浮点归约次序，macOS 上通过共享算子调用 Accelerate。其他平台及显式标量模式使用已有算子。语音组件不要求 GPU，严格 Vulkan 检查的是主干分发。
- 在初版 PR 提交 `265440a1` 和合并上游路由后的分支分别检查 Qwen3-0.6B-Q8_0、Qwen2.5-0.5B-Instruct-Q4_0 的 CLI 及 HTTP。与[初版记录](validation.md#回归和已知限制)相同，旧模型的输出与原有限制没有变化。二进制仍为 9 个。
- 验证设备只有 Apple M4。整段自然对话的延迟、外接音频设备、回声消除、主观音质、音色克隆、超长上下文和离散 GPU 均未得到验证。随机采样路径不要求不同框架的随机序列一致。
