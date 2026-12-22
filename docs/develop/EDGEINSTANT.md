# EdgeIn-Omni-2B

支持 [EdgeInstant/EdgeIn-Omni-2B](https://modelscope.ai/models/EdgeInstant/EdgeIn-Omni-2B) 的多模态问答、候选评分、朗读、语音回答和全双工对话。原始权重使用 CC BY-NC-SA 4.0，仓库中不分发权重。

## 转换

下载 ModelScope 版本 `927510e582bdaf975425fb592f0262249a60af41` 的完整模型目录。转换器只读取数据，检查配置、模板、分词器及对应 safetensors 的 SHA-256，无须运行模型仓库的 Python 代码。以下命令在仓库根目录执行，Python 环境需安装 NumPy。

```sh
SOURCE=/path/to/EdgeIn-Omni-2B
OUT=/path/to/EdgeIn-Omni-2B-GGUF
python -m tools.converter.edgeinstant.convert "$SOURCE" "$OUT" --format q8_0 q4_k_m
python -m tools.converter.edgeinstant.voice "$SOURCE" "$OUT/edgeinstant-voice.gguf"
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
```

可选存储格式为 `bf16 f16 f32 q8_0 q4_0 q4_1 q4_k q5_k q6_k q4_k_m`。新增格式时传 `--no-mmproj` 跳过已经生成的投影器。转换器拒绝覆盖已有文件。纯文本部署也可在首次转换时跳过投影器。

- `edgeinstant-<format>.gguf` 含 320 个张量。187 个矩阵采用目标格式，133 个归一化、卷积和递归参数采用 F32。混合 Q4_K_M 的词嵌入、每层 FFN 下投影和全注意力 V 投影共 31 个矩阵采用 Q6_K，其余 156 个采用 Q4_K。
- `edgeinstant-mmproj.gguf` 含 703 个张量。视觉塔和合并器使用 100 个 F16 张量和 198 个 F32 张量。音频塔、投影器和音频边界嵌入共 405 个 F32 张量。图片、视频和音频共用这一份文件。请使用本转换器导出的组合，官方 llama.cpp 导出采用不同的架构和组件布局。

- 可选的 `edgeinstant-voice.gguf` 含 526 个 F32 张量，由 `model-duplex.safetensors` 和 `decision.safetensors` 合并而来。Talker、残差预测器和 codec 中的 BF16 值无损扩展到 F32，转置卷积按时间顺序重排。所有 Thinker 存储格式共用同一语音文件。

## 使用

```sh
MODEL="$OUT/edgeinstant-q8_0.gguf"
MEDIA="$OUT/edgeinstant-mmproj.gguf"
CLI=target/release/rust-model-inference
"$CLI" --model "$MODEL" --prompt 'What is the capital of France?' --temp 0 --max-tokens 32
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --image red.png --prompt 'What color is the image?' --temp 0 --max-tokens 16 --compute auto
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --audio tone.wav --prompt 'Is there a sound?' --temp 0 --max-tokens 16
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --video red.mp4 --prompt 'What color is the video?' --temp 0 --max-tokens 16
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --image red.png --jev --jev-context 'Choose the dominant color.' --jev-question 'Which color?' --jev-option Red --jev-option Green --jev-output json
target/release/rust-model-server --model "$MODEL" --mmproj "$MEDIA" --host 127.0.0.1 --port 8080 --compute auto
```

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"stream":true}'
```

| HTTP 入口 | 请求内容 |
|---|---|
| `/v1/chat/completions` | 文本用 `messages`。最后一条用户消息的 `content` 也可以是按顺序排列的 `image_url` 和 `text` 数组。对应 CLI 的单图问题在文本前加一个换行。支持 `top_k`、`top_p`、`seed`。 |
| `/v1/audio/chat`、`/v1/video/chat` | `prompt` 加 `audio` 或 `video`，附件值为文件原始字节的 Base64。生成接口均支持 `stream`、`temperature` 和 `max_tokens`。 |
| `/v1/jev/score`、`/v1/jev/image`、`/v1/jev/audio`、`/v1/jev/video` | `context` 和 `questions`，每题提供 `text` 与 `options`。有附件时分别用 `image_url`、`audio` 或 `video`。分组路由见[复现说明](../../tools/oracle/edgeinstant/README.md)。 |

## 推理契约

- 语言模型为 24 层、宽度 2048 的 Qwen3.5 混合解码器，每四层有一层全注意力，其余为 Gated DeltaNet。16 个线性注意力键头对应 16 个值头，输出与词嵌入绑定，无 MTP。转换器只借用现有 dense Qwen3.5 的名称和形状表，单独处理本模型的归一化偏移、负指数衰减与时间维切片。
- 使用内嵌模板和 BPE，默认关闭思考。纯文本与音频沿普通位置递增，图像和视频帧对使用空间 M-RoPE。位置维度分配为 `[11, 11, 10, 0]`。先展开占位符再检查输出余量。上限为配置的上下文与 262144 二者中的较小值。每个请求最多 2048 个视觉 token。
- Thinker 的采样默认 `top_k=0`、`top_p=1.0`，CLI 用 `--top-k`、`--top-p`、`--seed` 覆盖，通用 HTTP 文本和图像生成接受对应 JSON 字段。音频和视频专用聊天入口使用模型默认采样参数和请求的 `temperature`。文本及文本 JEV 可以只加载 Thinker，带媒体的 JEV 需要 `--mmproj`。缺少投影器的图片评分请求返回 HTTP 400 并指出所缺参数。
- 视听组件在共享分发中使用独立的 EdgeInstant family。GGUF 内的 `qwen3vl_merger` 值描述视觉布局，音频及组件配对由本模型校验。
- 视频需 PATH 上的 FFmpeg 和 FFprobe。按实际显示时间戳每秒采样两帧，等距时选较早帧。时间戳按帧对取均值，末尾单帧复制。每帧目标像素上限为 65536，应用侧最多采样 768 帧。视频仅提供画面，不自动提取音轨。
- 使用 16 kHz 单声道音频，最长 600 秒，还受上下文预算约束。Whisper 对数梅尔谱逐秒更新累计峰值，三次步幅为 2 的卷积每 100 帧重新分块，双向注意力每 104 行独立计算，随后投影到 2048 维。音频特征替换填充行，起止标记叠加学习到的嵌入。
- `--compute cpu|auto|vulkan` 复用混合解码器和共享算子的分发。严格 Vulkan 需要硬件设备和 Vulkan 构建。解码器在设备上执行，采样、媒体解码和梅尔谱等保留在 CPU，音频 Linear 可卸载。同一个服务实例可复用匹配的设备会话。首次请求、缓存未命中或并发占用时仍有权重上传开销。用 `--kv-cache f16|f32` 选择 Thinker 全注意力层的 KV 存储。CPU 按半精度存储键和转置值，Vulkan 每个 32 位字打包两个半精度值。递归状态、Talker 和 codec 缓存仍为 F32。macOS 上的 CPU 语音投影使用仓库线程池，Apple Silicon 另有 NEON 分块计算。
- 在严格 Vulkan 语音路径上，音频塔的三层卷积、注意力和对齐器、监听主干、声学状态头、决策投影、Talker、残差预测和流式波形解码在设备上执行。梅尔谱、位置表生成、码本行查询与累加、部分小向量处理、采样和双工策略仍在 CPU 上。普通文本及仅返回文字的媒体问答沿用原计算路径。
- 用 `RMI_COMPUTE_TRACE=1` 查看 `audio_tower`、`feature_window`、`state_head`、`talker.backbone`、`talker.residual_predictor.backbone` 和 `codec_waveform` 的实际后端。监听和回答复用同一套音频塔权重。不同语音流有独立的因果缓存，下一次朗读从空历史开始。
- [实测结果](../../tools/oracle/edgeinstant/validation.md)分开列出输入、生成、JEV、后端与性能。定长样例不能证明识别率、长上下文稳定性或综合问答质量。

## 语音输出

`--edgeinstant-voice` 指向本模型的语音 GGUF。直接朗读需要 `--tts` 和 `--mmproj`。用 `--temp 0` 贪心生成，省略温度或用 `--temp 0.9` 启用发布版采样。朗读使用发布版的一秒静音、系统提示和语音问答前缀。文本首尾空白会去掉，最多 896 个 token，不能包含保留标记。省略 `--tts` 时生成回答并读出，支持原有的图片、音频和视频输入。生成时采集当前回答每个 token 的输入嵌入、第 16 层残差和第 24 层最终归一化结果，分别做 RMS 归一化后送入 Talker。

```sh
VOICE="$OUT/edgeinstant-voice.gguf"
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --edgeinstant-voice "$VOICE" --tts \
  --prompt '你好，欢迎使用语音助手。' --temp 0 --kv-cache f16 --out read.wav
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --edgeinstant-voice "$VOICE" \
  --audio question.wav --prompt '请简短回答。' --max-tokens 64 --temp 0 --out answer.wav

target/release/rust-model-server --model "$MODEL" --mmproj "$MEDIA" \
  --edgeinstant-voice "$VOICE" --kv-cache f16 --host 127.0.0.1 --port 8080
curl --fail http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello.","voice":"default","temperature":0,"response_format":"wav"}' -o speech.wav
```

- `/v1/audio/speech` 接受 `input`、可选的 `seed`、`temperature` 和 `response_format`。支持默认音色。温度 0 选择贪心读写与码本，0.9 使用发布配置的采样方式。HTTP 默认采样种子为 42。选择 `"stream":true` 时使用 `"response_format":"pcm"`，响应体为 24 kHz 单声道有符号小端 PCM16。客户端应按字节流读取，网络分块不保证和语音帧一一对应。
- 在 `/v1/audio/chat` 或 `/v1/video/chat` 的请求中加 `"output_audio":true`，批量响应在 `audio.data` 中返回 Base64 WAV。流式 SSE 通过 `delta` 事件发送文字，`audio` 事件发送 Base64 PCM16，最后用 `done` 给出样本总数。
- 每个语音帧含 16 个码本编号，对应 1,920 个样本，时长 80 毫秒。Talker 按读头的结果取下一行或填充，输入结束后继续生成到 EOS，最多 1,536 帧。流式解码保留卷积尾部和最近 72 帧的注意力缓存。语音会话不与 JEV、推理思考模式或 Sophon 的语音组件混用。

## 全双工

在 Apple Silicon 上使用 `--compute auto` 且成功初始化 Apple M 系列 Vulkan 设备时，双工回答把 Talker、残差预测器和波形解码放到单独的 CPU 工作线程。监听和 Thinker 可继续提交设备任务。队列最多等待一行文本特征，播放确认按实际消费的文本位置处理。普通朗读和非双工语音回答仍优先使用设备。使用 `--compute vulkan` 可单独验证全套设备语音路径。

设备权重缓存以模型实例、输出用途、上下文容量、批大小、层数、设备策略和 KV 类型为界。每个缓存只保留一个空闲设备会话，超过 2048 个位置的请求不保留。普通回答从空状态开始。仅朗读固定的 1 秒静音输入时可以复用相同 token 的前缀，恢复循环状态并回退 KV 写指针。切换到真实对话不会沿用该前缀。用 `RMI_COMPUTE_TRACE=1` 可观察 `decoder_reused`、`prefix_reused` 和设备累计上传字节数。

连接上述服务的 `ws://127.0.0.1:8080/v1/realtime`。也可直接运行以下命令，在标准输入和标准输出间逐行交换相同的 JSON 消息。客户端负责音频设备、回声消除和实际播放。关闭连接或标准输入会停止会话。

```sh
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --edgeinstant-voice "$VOICE" --duplex --kv-cache f16
```

| 客户端消息的 type | 其余字段与行为 |
| --- | --- |
| `session.update` | 可选 `auto_response` 默认 true，`max_tokens` 为 1 到 320。设为 false 后仍分析麦克风音频，手动提交触发回答。 |
| `input_audio_buffer.append` | `audio` 为单个 160 毫秒麦克风帧的 Base64，每帧 2,560 个 16 kHz 单声道 PCM16LE 样本。可传 `playing` 表示采集时是否能听见助手。省略时使用上次输入后的播放确认。 |
| `input_audio_buffer.commit` 或 `response.create` | 立即用未提交音频生成回答。已存在回答时，先完成播放确认或取消。 |
| `input_audio_buffer.clear` | 清空未提交输入，下一帧从空声学窗口开始。 |
| `response.audio.ack` | 传 `response_id` 和已播完的连续帧末尾 `seq`，序号从 1 开始，必须递增且不能超过已发出的帧。 |
| `response.cancel` | 传 `response_id`，立即停止本地播放并丢弃未播放的缓冲。 |

收到 `session.created` 即可发送麦克风帧。监听和回答在不同的推理会话中运行。监听使用最近 24 帧、音频塔和前 8 层 Thinker，返回 `input_audio_buffer.state`。前六个概率对应静音、说话、结束、附和、打断、噪声或回声，后两项是附和概率和英文概率。自动模式在静音期间保留三帧起音余量。负载过高时会将排队的音频全部滚入窗口，合并中间状态检查。`covered_frames` 给出本次覆盖的采集帧数。手动模式每帧单独检查。输入队列最多 32 帧，未提交音频最多 96 帧。队列已满时客户端应等待状态事件后重试被拒绝的帧。

说话边界用 `input_audio_buffer.speech_started` 和 `input_audio_buffer.speech_stopped` 表示。连续两次达到停顿阈值或播放期间出现打断信号时，决策头读取当前对话中第 8、10、12 层的三个位置，发出 `input_audio_buffer.decision`。可选动作是回答、继续听、忽略，播放中则是让出话轮、继续播放、忽略。附和语音通过 `response.backchannel` 的 `audio` 字段发送。

`response.created` 分配 `response_id`。按顺序播放 `response.audio.delta` 的 Base64 `delta` 字段，文字在 `response.text.delta` 中。收到 `response.done` 仅代表生成结束，最后一次 ACK 后才收到 `response.played`。打断时收到 `response.cancelled`，客户端须清空旧帧。历史只保留最近两轮用户录音及已确认听到的回答前缀。新建会话会重置历史。

输入速度高于推理速度时，每次状态事件只描述该批最后一次观测。较短的话轮可能落在两次观测之间。需要每帧结果时，用手动模式并按状态回执控制输入速度。数值门槛和已测延迟见[语音与缓存验证](../../tools/oracle/edgeinstant/voice.md)。

当前双工协议仅处理麦克风和助手语音。相机直播、工具调用、音色克隆、网络断线恢复以及发布版的完整文字规范化均未接入。支持全双工事件和打断，不保证在任意硬件上达到 160 毫秒的状态刷新周期或连续无缓冲播放。长音频、实拍变帧率视频、语音主观质量和长对话未做系统评估。

## 运行时间

Apple M4，16 GiB，四线程，单请求，Q8_0，贪心生成最多三步。单位为秒。Rust 从本机 HTTP 请求发起计到 JSON 返回，含预处理和本次会话初始化，不含服务启动。官方 PyTorch CPU 在预处理和权重替换完成后计时。Auto 在此机选择 Vulkan。每项取一次实测，期间有其他验证任务并行，结果仅作复现参考。GPU 会话需要上传权重，音频投影频繁同步，短输入的运行时间较易受设备和缓存状态影响。

| 输入 | 输入 token 数 | 解码步数 | CPU | Auto | Vulkan | 官方 CPU |
|---|---:|---:|---:|---:|---:|---:|
| text | 19 | 3 | 5.3639 | 6.3939 | 1.7909 | 6.2649 |
| image | 85 | 3 | 8.2247 | 10.4621 | 5.8922 | 9.6907 |
| audio | 24 | 2 | 5.1945 | 7.4303 | 3.6985 | 9.4416 |
| video | 43 | 3 | 1.4866 | 4.3996 | 2.505 | 5.889 |

### 语音耗时

[当前版本的分段计时与并发录放验证](../../tools/oracle/edgeinstant/streaming.md)列出了 M4 的实际效果和限制。单独监听的每窗预算是 160 毫秒，播放端每帧预算是 80 毫秒。朗读缓存命中的首帧延迟不包含新对话的预填充。

#### 先前版本的计时（截至 `748f972b`）

测试使用 16 GiB Apple M4、MoltenVK、Q8_0 权重、F16 KV 和 4 个线程。**能在播放时继续监听，仍达不到持续实时全双工。** 每 160 毫秒送入 2,560 个采样点，手动模式逐帧等待状态。相同 `release-fast` 设置下，Vulkan 预热中位耗时从 885.8 毫秒降到 271.5 毫秒，约为原速度的 3.26 倍。完整 `release` 两轮实测为 269.1 和 282.5 毫秒。

逐帧计时从 JSONL 发送到收到状态。Vulkan 和 Auto 各取 9 帧，配对测试的 CPU 取 11 帧，首帧单列，包含首次使用时的初始化开销。关闭追踪，构建和其他验证已停止，系统后台负载未固定。单位为毫秒。

| 配置 | CPU 首帧 / 预热中位数 | Vulkan 首帧 / 预热中位数 | Auto 首帧 / 预热中位数 |
|---|---:|---:|---:|
| 优化前 `8cd991c3` release-fast | 519.2 / 428.5 | 4286.3 / 885.8 | 未测 |
| 优化后 release-fast | 521.5 / 431.9 | 783.5 / 271.5 | 未测 |
| 优化后 release | 527.5 / 438.1 | 2953.2 / 269.1 | 1395.8 / 284.7 |

另开一次计算追踪，按相邻事件的主机时间分段。各阶段分别取中位数。每个 3.84 秒滑窗的 JSONL 往返、前处理与音频塔约 130.6 毫秒，构建输入与 8 层 Thinker 约 139.7 毫秒，状态头约 6.7 毫秒。每窗 GPU 提交由 12 次降至 6 次，回读量由 35,323,908 降至 819,232 字节。每次都要重算双向注意力和 52 个位置的主干。时间包含等待和主机操作，不能当成单个 shader 的运行时间。

在第一帧 PCM 到达时启动连续录音，每播放满 80 毫秒再确认一帧。第一轮输出 0.96 秒音频，采集 18 帧，待积压处理完后共返回 18 个状态。首帧语音等待 10.85 秒，帧间最大间隔 564.7 毫秒，无预缓冲时累计停顿 1.84 秒。复测时 21 帧输入全部收到状态，首帧等待 11.88 秒，累计停顿 2.19 秒。限制为 6 帧录音的另一轮，状态返回中位耗时为 1.424 秒，累计播放停顿 1.83 秒。首帧等待从手动提交算起，包含回答的 Thinker 初始化和语音权重首次上传。自动模式按采集时钟送入 30 帧，17 次状态读取在 5.196 秒后覆盖所有输入，从开始采集到收到 `listen` 共 7.087 秒。合帧会降低短时打断的检测频率。

对 `Hello.` 的两行固定输入，跳过 Thinker，贪心生成至 EOS 并流式解码出 7 帧、0.56 秒波形。Rust 使用 release-fast，第一次和缓存复用后的两次均计时。官方 PyTorch CPU 已先加载权重。单独生成语音的耗时不能代表监听和播放并发时的速度。

| 后端 | 首次生成（秒） | 复用后两次（秒） |
|---|---:|---:|
| Rust CPU | 0.598 | 0.494 / 0.488 |
| Rust Vulkan | 1.229 | 0.684 / 0.732 |
| 官方 PyTorch CPU | 0.809 | 未测 |

每帧语音需要多次相互依赖的码本采样，和监听共用 GPU 队列。这个短样本的 CPU 预热耗时更低。更多数据见[分阶段耗时](../../tools/oracle/edgeinstant/performance.json)和[语音对齐](../../tools/oracle/edgeinstant/voice.md)。
