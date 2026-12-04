# Sophon-Realtime-32B-Tag

当前为 **Experimental，部分适配**。文本、图像、视频和音频理解、候选评分与标签语音合成已接入原有 CLI 和 HTTP。实时语音通过 WebSocket 提供，已实测相机加语音、播放打断、短附和续答与断线恢复。各档数值对齐、实际设备路径及待验收项见 [验证记录](../../tools/oracle/sophon_realtime/validation.md) 和 [覆盖矩阵](../../tools/oracle/sophon_realtime/coverage.json)。

## 模型存储与准备

源模型固定为 ModelScope `AdventistsAI/Sophon-Realtime-32B-Tag` revision `990d6a74bbf15c1765a6f7736fa839f423fd5b59`。直接在推理机下载，按 [manifest](../../tools/oracle/sophon_realtime/modelscope-files.json) 校验 size/SHA256。固定 manifest 包含 68 个文件、44,614,289,807 bytes；历史首轮下载其中 64 个文件。检查 `models/` 实际所在文件系统的空间，F32 thinker 导出本身约 131 GB。

36206 的验证机直接从 ModelScope 下载了所需的 57 个源文件，逐一校验大小和 SHA256，并在远端生成 GGUF。只有本机能访问下载源时，可用 SSH 管道转发并在远端校验。2026-11-19 的 M3 Max 验证使用了当时指定的本机 `models/` 目录。各次验证按主机和构建分别留证。

转换使用 [现有转换器](../../tools/converter/sophon_realtime/README.md)，支持 F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K。原始 thinker 是带 channel scale 的 FP8 权重与动态 FP8 激活；GGUF 是 weight-only 路径，不能把它称为原生 FP8 加速。HiFT 权重在九种格式中均保存为 F32。音高预测按发布版在 CPU 上以 F64 计算，输出转回 F32。其余 HiFT 算子按计算策略分发。[HiFT 验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-released-hift-pitch-precision)

## 模型与组件

| 文件 | 内容 | 使用 |
| --- | --- | --- |
| thinker-*.gguf | 显式 sophon_realtime 契约，复用 Qwen3-VL decoder | 文本、视觉/音频理解及 JEV |
| mmproj-F32.gguf；本轮新资产另存 vision-lossless-mmproj-F32.gguf | Qwen3-VL 视觉塔、merger、DeepStack；纯 F32 计算由 metadata 显式 opt-in | thinker --image 或 --video |
| audio-*.gguf | 18 层 Qwen3-ASR encoder + stack-2 Ultravox projector | thinker --audio |
| talker-*.gguf | 带标签的 CosyVoice3 Qwen2 speech decoder | --tts 或 --tts-model |
| code2wav-*.gguf | Flow + F32 HiFT + 六个固定 voice prompt | --mmproj 或 --tts-mmproj |
| silero-vad-f32.gguf | 16 kHz Silero 语音活动检测 | --realtime-vad |

单模态输入使用 `--mmproj` 加载对应组件。图像或视频与音频一起输入时，`--mmproj` 加载视觉组件，`--audio-mmproj` 加载音频组件。图像和视频保留 M-RoPE 与 DeepStack，音频行使用文本位置。组件版本、architecture、tensor shape/type 和 voice inventory 均校验。

视觉转换器现写入布尔 `clip.vision.preserve_f32=true`，复用共享 encoder 已有的 lossless 路径，保留 F32 线性权重与激活。历史 `mmproj-F32.gguf` 只有 F32 存储语义，实际对齐的线性层会预打包 Q8 权重并动态量化输入，4304 宽的 FFN-down 输入走 F32 fallback；缺省/false metadata 的行为保留。新资产 `vision-lossless-mmproj-F32.gguf`（SHA256 `38c73644…`）与历史资产（`75a9be7a…`）的 352 个 tensor payload 相同，只新增 opt-in metadata；没有覆盖历史文件。

将 Flow、HiFT 和 voices 打包：

```sh
.venv/bin/python -m tools.converter.sophon_realtime.bundle \
  models/Sophon-Realtime-32B-Tag \
  models/Sophon-Realtime-32B-Tag-GGUF/flow-F32.gguf \
  models/Sophon-Realtime-32B-Tag-GGUF/hift-F32.gguf \
  models/Sophon-Realtime-32B-Tag-GGUF/code2wav-F32.gguf
```

## CLI

使用仓库原有 `rust-model-inference`。将 `MODELS` 指向推理机上的模型目录。F32 thinker 需要充足内存或 mmap 文件缓存，否则分页会很慢。

```sh
BIN=target/release-fast/rust-model-inference
MODELS=models/Sophon-Realtime-32B-Tag-GGUF
$BIN --model "$MODELS/thinker-F32.gguf" --compute cpu --kv-cache f32 \
  --prompt '你好，请简短介绍自己。' --temperature 0 --max-tokens 8 --threads 4
$BIN --model "$MODELS/thinker-F32.gguf" --mmproj "$MODELS/audio-F32.gguf" \
  --audio input.wav --prompt '请描述听到的内容。' --compute cpu --temperature 0 --threads 4
$BIN --model "$MODELS/thinker-Q4_0.gguf" --mmproj "$MODELS/vision-lossless-mmproj-F32.gguf" \
  --audio-mmproj "$MODELS/audio-Q4_0.gguf" --image photo.png --audio input.wav \
  --prompt '结合图片和录音回答。' --compute vulkan --kv-cache f16 --temperature 0 --threads 4
$BIN --model "$MODELS/thinker-Q4_0.gguf" --mmproj "$MODELS/vision-lossless-mmproj-F32.gguf" \
  --video clip.mp4 --prompt '视频中发生了什么？' --compute vulkan --kv-cache f16 --temperature 0
$BIN --tts --model "$MODELS/talker-F32.gguf" --mmproj "$MODELS/code2wav-F32.gguf" \
  --voice brand_zh --prompt '你好，欢迎使用语音助手。[breath]' \
  --out output.wav --compute cpu --temperature 0 --max-tokens 128 --threads 4
$BIN --model "$MODELS/thinker-F32.gguf" --mmproj "$MODELS/audio-F32.gguf" \
  --audio input.wav --prompt '请简短回答。' --tts-model "$MODELS/talker-F32.gguf" \
  --tts-mmproj "$MODELS/code2wav-F32.gguf" --voice brand_zh --out answer.wav \
  --compute cpu --temperature 0 --max-tokens 32 --threads 4
$BIN --model "$MODELS/thinker-F32.gguf" --mmproj "$MODELS/audio-F32.gguf" \
  --audio input.wav --jev --jev-context '判断音频。' --jev-question '是否有人讲话？' \
  --jev-option 是 --jev-option 否 --jev-output json --compute cpu --threads 4
```

Sophon 默认启用其固定 Jinja 模板。文本、图像、音频和视频 CLI JEV 都支持 `--jev-multi` / `--jev-block`，并复用已配置的 resident runtime、KV 和上下文限制。视频使用 PATH 上的 `ffmpeg` 和 `ffprobe` 读取至少两帧的 MP4/MOV、Matroska/WebM 或 AVI。音轨通过 `--audio` 单独提供。

`--tts-model` 与 `--tts-mmproj` 必须成对。语音理解输入为 16 kHz 单声道，输出为 24 kHz 单声道 WAV/PCM。CLI 与批量音频对话先生成文本，再合成语音。流式 TTS 每十个 speech token 推进，固定已提交的 mel，结束时释放尾部。HiFT 在窗口间延续激励相位，最多保留 72 帧 mel。M3 Max 的严格 Vulkan SSE 实测输出 92,160 个样本，分块边界和 PCM 与改动前一致。 [流式对照](../../tools/oracle/sophon_realtime/validation.md#2026-12-03-bounded-hift-streaming)

在同一段中文短音频上，Q4_0 音频编码器改变了首个预测 token。组合 Q4_0 Thinker、Q8_0 音频编码和语音合成组件后，CPU 和 Auto 的 CLI、HTTP WAV 与 SSE 都转写为 `嗯嗯`，PCM 与同策略的全 Q8_0 运行一致。复现时，CLI 和服务端启动都设 `--max-tokens 3`，让两边采用相同的语音合成上限。[复现记录](../../tools/oracle/sophon_realtime/validation.md#2026-12-02-serial-speech-with-f32-thinker-kv)

## HTTP

原有 `rust-model-server` 使用相同加载参数。thinker 可带 `--tts-model` 和 `--tts-mmproj` 挂接语音输出；独立 talker 使用 `--tts --model talker-*.gguf --mmproj code2wav-*.gguf`。路由与 payload：

| 路由 | 输入 | 输出 |
| --- | --- | --- |
| /v1/chat/completions、/v1/messages、/v1/responses | 现有文本/图像协议 | 文本 JSON 或 SSE |
| /v1/audio/chat、/v1/video/chat | {audio?: raw-base64-audio, video?: raw-base64-video, images?: [raw-base64-image], prompt, max_tokens, temperature, stream, output_audio} | 文本/token_ids；output_audio 时 batch 带 base64 WAV，stream 增加 audio 事件 |
| /v1/jev/score、/v1/jev/image | 现有 JEV 协议 | 候选概率 |
| /v1/jev/grouped、/v1/jev/image_grouped | 现有 groups 协议；图像加 image_url | 每组独立归一化的候选概率 |
| /v1/jev/audio、/v1/jev/video | {audio?, video?, images?, context, questions:[{text,options}], positive?} | 与 CLI 相同的单模式候选概率 |
| /v1/jev/audio_grouped、/v1/jev/video_grouped | {audio?, video?, images?, context, questions:[{text,groups:[{label,options}]}], mode?: multi_select/block_choice} | 每组独立归一化的候选概率；mode 默认为 multi_select |
| /v1/audio/speech | {input, voice?, response_format: wav/pcm, stream?} | WAV/raw PCM；stream 为 PCM16 base64 SSE |

加载 Sophon thinker 和匹配的 audio projector 后，服务提供 `/v1/audio/chat`、`/v1/jev/audio` 和 `/v1/jev/audio_grouped`。`output_audio: true` 需要同时配置 `--tts-model` 和 `--tts-mmproj`。单个 `/v1/jev/audio`、`/v1/jev/audio_grouped` 请求最多 64 个问题。音频不接受 URL 或本机文件路径。先检查模型音频能力和问题/上下文预算，再取得并发许可并按上下文和十分钟绝对上限限制解码后的样本；无 ffmpeg 时仅接受 16 kHz mono PCM16 WAV，同样先检查预算。输入错误在开始 SSE 前返回 400；音频对话/JEV 的运行失败返回 500，独立 speech batch 延用 422，已开始流的失败使用 error 事件。batch 与 stream 断连均停止 text sink，随后每个 speech token、Flow block/Euler step 和 HiFT stage/resblock 检查取消；音频 encoder/prefill 内部尚未新增逐层取消。

服务端使用与 CLI 相同的两个 projector 参数。有视觉 projector 时挂载视频路由。这些对话和评分路由要求至少提供 `audio` 或 `video`，媒体字段是原始 base64，HTTP 请求体上限为 32 MiB。图像按 `images` 数组顺序读取，默认放在用户文本之前。提示词可以用 `<|image_pad|>`、`<|video_pad|>` 和 `<|audio|>` 指定各媒体的位置。视频根据原始帧率均匀抽帧，以视频像素预算缩放，再为每对帧加上时间戳。上下文预算包含展开后的媒体和输出 token。

RADV 36206 的 Q4_0 thinker/audio 加 F32 视觉组件和 F16 KV，通过 CPU、Auto 和严格 Vulkan 上的组合输入 CLI、HTTP 批量、SSE、单项及分组 JEV。独立参考的 93 个 prompt ID 和三步 greedy ID 全部一致，最差 logits rRMSE 为 `1.151e-3`，门槛为 `0.03`。[组合输入验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-radv-image-and-audio-in-one-thinker-request)

同一图像和录音配合 Q8_0 Talker 及 code2wav，可通过 `--tts-model`、`--tts-mmproj` 和 `--out` 输出语音。三种计算策略的 CLI 和 HTTP 批量、SSE 都回答 `red`，输出 12,480 个 24 kHz 采样点。设备相对 CPU 的最大波形 rRMSE 为 `3.23e-5`，门槛为 `0.01`。[语音输出记录](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/entrypoint-results.json)

M3 Max 的 Q4_0 Thinker 和音频组件配 F32 视觉组件与 F32 KV，在 CPU 和 Auto 上均通过图像与音频联合输入的独立对齐。99 个 prompt ID、两步 greedy ID 完全一致，logits 最大 rRMSE 为 `1.59e-5`。两种策略的 CLI、HTTP 批量和 SSE 均返回 `red` 和 token `1151`，单项和分组 JEV 的 CLI/HTTP 概率分别一致。这次默认 Auto 回放把音频投影交给 Vulkan，Thinker 使用 CPU。 [F32 KV 联合输入验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-02-q4_0-image-and-audio-with-f32-kv)

Grouped JEV 的 `描述:分值` 语法要求分值有限；CLI 与 HTTP 都在推理前拒绝 NaN、正负无穷和溢出值。音频单模式协议继续使用 `/v1/jev/audio`。

替换机 31344 的 Q6_K thinker + F32 audio、CPU/F32 KV 实测通过单模式、block_choice 和默认 multi_select 的 CLI/HTTP 对照，三项概率最大差均为 0；七类无效请求返回 400。输入为 250ms 合成音，仅证明入口协议和概率一致性，不代表语音理解质量、全 Q6 组件或 GPU 数值验收。具体二进制与输入身份见 [入口记录](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/entrypoint-results.json)。

## 实时语音 WebSocket

准备固定版本的 Silero VAD 后，在现有服务上启用实时路由。[VAD 转换](../../tools/converter/sophon_realtime/README.md#silero-vad)

```sh
target/release-fast/rust-model-server --host 127.0.0.1 --port 8080 \
  --model "$MODELS/thinker-Q4_K.gguf" --mmproj "$MODELS/audio-Q4_K.gguf" \
  --tts-model "$MODELS/talker-F32.gguf" --tts-mmproj "$MODELS/code2wav-F32.gguf" \
  --realtime-vad "$MODELS/silero-vad-f32.gguf" --jinja --voice brand_zh \
  --compute vulkan --kv-cache f16 --threads 4
```

`/v1/realtime` 和 `/v1/duplex` 接收 WebSocket JSON 文本帧。`input_audio_buffer.append` 发送 base64 封装的 16 kHz 单声道 PCM16 或 F32。每帧最多一秒，客户端可按 100 ms 发送。`input_audio_buffer.commit` 可直接结束输入并触发回复。使用 `turn_detection: {"type":"server_vad"}` 时，Silero 检测语音边界，Thinker 根据静音长度进行回合评分。设置 `turn_detection: null` 可使用手动提交。

Thinker 的文本前缀送入可续写的 Talker。服务通过 `response.output_audio.delta` 发送 24 kHz PCM16，可在播放时继续接收输入。使用 `playback.ack` 提交绑定回复和条目 ID 的播放位置。配置 `playback_commit_policy: "ack_only"` 时，历史按客户端确认的提交位置构造。

使用相机时，将 `--mmproj` 指向视觉组件，并用 `--audio-mmproj` 加载音频组件。在 `input_audio_buffer.append` 的 `video_frames` 数组中发送裸 base64 PNG 或 JPEG。每条追加使用第一张非空帧，之后的追加可更新画面。自动提交取 3 秒内保存的画面，并取消使用了过期画面的草稿。 [相机输入验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-02-stacked-realtime-camera-frames)

播放被打断后，短于 1.5 秒的输入在 P(backchannel) ≥ 0.5 且高于 P(finished) 时，可以从已播放的文本前缀续答。服务按已确认的播放时长估算前缀，合成未结束时按中文每秒 6 字或英文每秒 12 字符限制长度。已确认播放但还没有完整字符时，从原用户输入重新生成回复。服务可以在旧任务收尾时开始评分，续答在旧任务退出后发送。新回复的 `response.created.response.metadata.continued_response_id` 指向打断的回复。评分提交须落在打断后 4 秒内，可用服务端环境变量 `SOPHON_BC_WINDOW` 调整。

开启语音打断时，用户在自动回复提交后的 2 秒内继续说话，服务会撤回仍在排队、生成或播放的回复，并把前一段语音接到新回合开头。已确认的播放前缀仍可用于附和续答。环境变量 `SOPHON_MERGE_WINDOW` 以秒为单位，设为 `0` 可关闭合并。[回归验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-02-speech-resumption-after-an-automatic-reply)

断线后，会话在当前服务进程中保留 30 秒，正在推理的回复继续写入事件日志。客户端保存 `session.created` 或 `session.resumed` 返回的 `resume_token` 和最后收到的 `server_event_seq`，再连接 `/v1/realtime?autostart=0` 或 `/v1/duplex?autostart=0`。第一帧提交恢复请求。

```json
{"type":"session.resume","session_id":"<会话 ID>","resume_token":"<当前凭证>","last_received_server_event_seq":42}
```

服务先发 `session.resumed` 和新凭证，再按原序号补发后续事件。使用 `session.event_ack` 提交已处理的序号。日志最多保留 120 秒、4,096 条或 8 MiB，过旧游标会收到 `session.resync_required`。单进程最多同时保留 16 个已断线的会话。主动发送 `session.close` 会结束会话。

开启自动回复时，抢先生成的语音和停顿阈值默认为 300 ms 和 50 ms，按 20 ms 音频帧检查。草稿使用停顿时的输入，共用 Thinker 权重，评分和草稿各自持有缓存。草稿占用现有生成名额，文本和音频等回合提交后才发送。用户继续说话时，旧草稿及其缓冲输出会丢弃。服务端环境变量 `SOPHON_SPEC_MIN_SPEECH` 和 `SOPHON_SPEC_AT` 以秒为单位，`SOPHON_SPEC_AT=0` 可关闭抢先生成。

31664 上的 CPU、Auto 和严格 Vulkan 都通过真实权重的抢先生成与撤销回放。每条回复输出 11,520 个 PCM16 采样点，播放确认成功。与关闭抢先生成的严格 Vulkan 对照相比，CPU 波形相对 RMSE 为 `2.72e-5`，两条设备路径为 `0`，门槛为 `0.01`。[验证记录](../../tools/oracle/sophon_realtime/validation.md#2026-12-02-speculative-realtime-replies)

实时端点仍为实验功能。仓库内的 WebSocket 回放覆盖手动提交、自动判定、抢先生成、打断、断线恢复和新连接。M3 Max 的严格 Vulkan 回放也验证了附和续答途中断线后重放 PCM、确认播放和继续下一轮。[回放](../../tools/oracle/sophon_realtime/README.md#realtime-voice-replay)

## 对齐、后端与限制

Tokenizer、shape、控制 token、版本和 stream ordering 精确检查。F32/SIMD/F16/BF16/量化以事先固定的 rRMSE、cosine、max_abs 等指标比较，不要求有损路径逐位相同。原始 FP8 激活损失、导出精度损失和同文件实现误差分别报告。

早期 CPU/F32-KV 对照中，F32/F16/BF16 通过，六档块量化结果超出原数值门槛。31664 上使用当前 F32 激活路径复测 Q4_K，15 个 prompt token 和 8 步 greedy ID 全部一致，logits 最大相对 RMSE 为 `3.14e-6`，门槛为 `0.03`。CPU 与 Auto 回退的文本 CLI、HTTP 批量/SSE 和两种 JEV 均通过，两种策略的 JEV 概率一致。匹配 Q4_K 音频组件的 F32 KV 转写、批量/SSE 和两种音频 JEV 在 CPU 与 Auto 上均通过。Auto 的音频投影使用 Vulkan，Thinker 使用 CPU。两种策略的音频 JEV 概率差超过历史门槛，选项一致。31344 的历史 Q6_K 对照有 7/8 行超差，最大 rRMSE `0.1524552110`、最低 cosine `0.9883425540`，同文件 greedy 8/8 一致。33367 的最后一项 Q6 对照结果仍未取回。 [逐项记录](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/thinker-results.json)

CPU 走仓库线程池与 SIMD/量化算子。Auto 复用现有分发，须按真实 backend/submission 证据判断；回退 CPU 不代表 GPU 通过。Sophon 的 Qwen3-VL 常驻解码器支持 interleaved M-RoPE、DeepStack 和 F16/F32 KV。设备需支持相应权重格式。M3 Max 的 Q4_0、Q4_1、Q4_K、Q5_K、Q6_K 和 Q8_0 在严格 Vulkan/F32 KV 下通过文本 CLI、HTTP 批量、SSE 和单项 JEV。 [F32 KV 设备验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-03-resident-vulkan-with-f32-kv)早期 Q8_0 文本调试有 714 次设备提交且未过当时的数值门槛。后续 35709 实测的 F16 KV 短文本通过独立参考与设备入口检查。2026-11-19 已补音频 block attention/frontend、causal convolution 与 HiFT STFT/iSTFT 的模型局部混合 Vulkan 路径，取代先前的统一拒绝。布局、归一化、pointwise、采样仍在 CPU；Talker 投影在 GPU，带 bias 的 Qwen2 attention/RoPE/F32 KV 与输出 head 保留 CPU。严格设备错误返回，Auto 丢弃失败结果并重算 CPU。完整模型的设备数值失败仍保留。

F16 和 BF16 Thinker 在 M3 Max 上使用 CPU 和 F32 KV。CLI、HTTP 批量和 SSE 各通过 8 步独立 logits 与 greedy ID 对齐。F16 和 BF16 的最大 logits rRMSE 分别为 `1.79e-3` 和 `2.15e-5`，门槛为 `0.005`。单项 JEV 的 CLI/HTTP 概率差均为零。 [逐档验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-04-sequential-local-weight-validation)

Q8_0 thinker 配 F16 KV 的 CPU 文本、图像及单/分组 JEV 已跑通，CLI/HTTP 概率差为 0；图像记录使用历史 F32 存储、内部 Q8 预打包视觉路径，不能冒充纯 F32 数值对齐。量化音频/Flow 存在未过原门槛的结果；F16 talker 旧 prepared 输入舍入路径有极小 margin 的 step 51 greedy 分歧，现已对 talker opt-in F32 prepared activation，并以 F32-activation Oracle 全 81 步通过（rRMSE `4.45308760e-6`、cosine `0.99999999999235`，step 51 两端均为 640）；部分 K talker 在 128-token 边界未 EOS。长样例在全 F32 F0 参考中有一个 HiFT 中间检查点超差，按官方发布版的 F64 F0 路径复核时，CPU、Auto 和严格 Vulkan 各通过 15/15 检查。没有广泛听感、任务准确率或真实 full-duplex 质量结论。 [长语音对齐记录](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-extended-f32-flow-and-hift-replay)

M3 Max 的匹配 Q4_0 audio 和 thinker（F16 KV）通过 CPU、默认 Auto 和严格 Vulkan 的 CLI 音频理解、HTTP 批量与 SSE、单项与分组 JEV。两行 logits 的最大 rRMSE 为 `3.29616e-4`（门槛 `0.03`），生成与停止 token 一致。默认 Auto 执行 Vulkan 音频投影和 CPU thinker。音频 JEV 在每种策略内的 CLI/HTTP 概率差为零，策略间的最大概率差 `1.84507e-6` 高于历史门槛 `1e-7`，选项保持一致。 [音频对齐记录](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-same-gguf-q4_0-audio-to-thinker-reference)

新 lossless F32 vision 已用官方 Transformers 4.57.6 `Qwen3VLVisionModel`、相同导出权重、CPU 四线程独立验证，不加载 thinker。固定 32×32 红图按源配置放大到 256×256，得到 64 行、每行 5120 维；1152 宽、27 层视觉塔的 input、27 个 block、三层 DeepStack（8/16/24）及最终投影共 **32/32 通过**，最差 rRMSE `1.26997018e-5`、最低 cosine `0.9999999999195905`，无首分叉；原门槛仍为 `0.001 / 0.999999`。历史默认资产的投影与三层 DeepStack 位哈希也在改动前后完全一致。证据见 [vision-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/vision-results.json)；其他模型的真实 vision 资产缺失，未声称其真实回归通过。新 lossless 图像组件已配合 Q8_0 thinker/F16 KV，在最新构建通过 CLI/HTTP 的 9 项检查：图像 chat、单/分组 JEV、batch/SSE 与上下文预检；两项 CLI/HTTP 概率差均为 0。M3 Max 严格 Vulkan 后续通过 32 个视觉检查点，Q8_0 Thinker 的单图 CLI/HTTP 均返回相同文本，单项和两种分组 JEV 的对应概率一致。 [Vulkan 单图对照](../../tools/oracle/sophon_realtime/validation.md#2026-12-03-q8_0-still-image-alignment-and-http-usage)

M3 Max 上，匹配 Q8_0 Thinker 和音频组件、F16 KV 的固定图音样例通过 CPU、Auto 和严格 Vulkan 的独立参考。99 个输入 token、输出 token 及 EOS 一致，三种策略的 CLI、HTTP 批量和 SSE 均返回 `red`。Auto 的音频投影使用 Vulkan，Thinker 使用 CPU。两种 JEV 在每种策略内的 CLI/HTTP 概率一致。分组 JEV 相对 CPU 的最大概率差为 `1.19e-7`，略高于历史 `1e-7` 门槛，选项一致。 [图音联合对照](../../tools/oracle/sophon_realtime/validation.md#2026-12-03-q8_0-image-and-audio-with-f16-kv)

[performance.json](../../tools/oracle/sophon_realtime/performance.json) 保留同机实测。F32 thinker 八步曾耗时 802 秒，发生分页和资源竞争，不能用作常规吞吐或容量。初始独立 TTS 77 speech tokens / 73,920 samples 用时约 78 秒；release-fast 数字不代表 release 部署性能。严格 Q8_0/F16-KV 设备检查耗时 54.55 秒后因数值门槛失败，含上传与 CPU 校验开销，不能作为吞吐；同 KV 参考性能对比仍待完成。


## 2026-11-19 Vulkan 补充

M3 Max / 64 GiB / MoltenVK，`release-fast`、四线程。当前分支已合入主线 `28788d19a`。九种导出精度 × CPU/Auto/Vulkan × audio、Talker、Flow/HiFT，共 **81 个组件组合实际执行**，29 个通过：F32/F16/BF16 的 27 个组合全部通过，另外 Q4_K Talker 的 CPU/严格 Vulkan 两项通过，其 Auto 仍失败。浮点/量化按原容差，Tokenizer/control IDs 精确比较。[vulkan-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/vulkan-results.json) 记录首个失败、误差、实际设备调用与各构建 SHA256。

F16 Flow 显式保留 F32 激活/累加，修复了先前最后一步 velocity rRMSE `0.001005 > 0.001` 的失败；现有 Oracle 使用对应的 `--activation f32`，没有放宽门槛。其他模型默认 F16 prepared 行为保留。

2026-11-20 在 M3 Max / MoltenVK 上复测连接后的完整语音链路。F32、F16、BF16 严格 Vulkan 的非流式波形 rRMSE 分别为 `4.6249149e-5`、`4.8784055e-5`、`5.6769100e-3`，均通过 `0.01 / 0.9999 / 0.01` 门槛。CLI、HTTP WAV/PCM 和 SSE 均通过功能检查。27 个 F32/F16/BF16 组件组合与 54 个优化后 Vulkan/Auto 回放都有独立记录。EPYC / RADV 复测按构建记录在 [验证记录](../../tools/oracle/sophon_realtime/validation.md#2026-11-30-epyc--radv-cross-validation)。

2026-11-30 的 Flow 改用现有块量化权重和 F32 激活投影。M3 Max 上九档权重各跑 CPU、Auto、严格 Vulkan，共 27 个短组件组合通过，即每组 15 个检查点。Flow 最差 rRMSE 为 `5.66952e-4`，原门槛为 `0.001`。每次 Auto 和严格 Vulkan 组件执行记录 639 次设备投影。[精度、后端和耗时记录](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/flow-activation-results.json)

共享 `rms_norm.comp` 的补偿除法影响所有使用该 F32 shader 的设备模型。F16 的 F32 激活模式由组件显式启用，Qwen3 session 通过显式构造器启用投影 offload。缺少 shaderFloat64 的设备跳过 PiVo 的可选 FP64 pipeline，并在 PiVo 请求时返回能力错误。完整测试的历史失败、共享模型回归和同机组件性能见 [验证记录](../../tools/oracle/sophon_realtime/validation.md)。

新 Q4_0 thinker / F32 audio / F16 KV 在 CPU、Auto 下完成音频 CLI、HTTP batch/SSE 和单模式 JEV。各后端 CLI/HTTP 的概率差均为 0；CPU 与 Auto 的概率差为 `0.00033009495`，仍未过 `1e-7` 比较，不能据入口一致性声称后端数值通过。自审还修复了共享 Vulkan 启动诊断污染 CLI JSON 的问题；最终二进制的真实 Auto 音频 JEV 直接输出可解析 JSON，诊断走 stderr，概率保持不变。图像与 grouped JEV 没有在本轮新 Q4 资产上重新验证。

二次自审还加入抵消输入的卷积测试，修复跨通道连续求和丢掉小量的问题；Auto 的卷积 fallback 显式进入 CPU scope，避免重新进入 legacy 设备分发。最后 31 项 Sophon 小测试、Qwen2 bias/F32 KV prefill+decode 和真实 HiFT 同输入重放均通过。新 Q4_0 thinker（18,448,424,064 bytes）CPU 文本可执行，严格 Vulkan 在上传 707 个权重、8 次提交后未过原 logits 门槛（首项相对差 `0.009025858`）；这不是完整模型设备验收通过。新视觉 GGUF SHA256 与已通过 32/32 官方 encoder 检查的 lossless 资产完全相同。

M3 Max 上，Q4_0 thinker 保留打包权重并使用 F32 激活，CPU、Auto 和严格 Vulkan 的 F16 KV 文本测试各通过 8 步独立参考。K 格式与 Q4_1 Talker 的打包投影也保留 F32 激活，九种语音权重在三种计算策略下通过短样例的 CPU／设备波形比较。K 格式与 Q4_1 通过 CLI 和 HTTP WAV、PCM、SSE。Q4_1 在三种策略下各通过独立参考的 19 步 logits 和 greedy ID，设备波形 rRMSE 为 `0.000418`，低于 `0.01` 门槛。[Q4_1 复测](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-q4_1-talker-and-connected-waveform-retest)

RADV 32519 上，Q8_0 短语音的 Auto 与两次严格 Vulkan 输出同一 WAV，和 CPU 对比的 rRMSE 为 `0.006428`，低于 `0.01` 门槛。CPU WAV 与旧机完全相同，旧设备记录的 rRMSE 为 `0.010422`。合入上游后的 F32 构建设备波形超差，修正后的构建在 RADV 35709 上复测通过。F32 和 Q8_0 的 CLI 与 HTTP 批量波形 rRMSE 分别为 `5.25e-5` 和 `3.58e-5`，SSE 分别为 `6.14e-5` 和 `4.37e-5`，原门槛为 `0.01`。两档 Talker 在 CPU、Auto 和严格 Vulkan 上各通过独立参考的 19 步 logits 和 greedy ID。[RADV 实机记录](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-corrected-radv-speech-on-port-35709)

RADV 35709 的打包 weight-only Thinker 每 8 层提交一次。Q8_0 的 F16 KV 短文本在 CPU、Auto 和严格 Vulkan 各通过 8 步独立 logits 和 greedy token 检查，最差 rRMSE 为 `9.47e-4`，低于 `0.03`。三种策略均通过 CLI、HTTP 批量与 SSE，以及单项和分组 JEV。Q4_K、Q5_K 和 Q6_K 的 F16 KV 短文本在三种策略上通过独立 logits、CLI、HTTP 批量、SSE 和两类 JEV，最差 rRMSE 分别为 `0.002041`、`0.000995606` 和 `0.00133014`。Auto 和严格 Vulkan 的 HTTP 各记录 16 次聊天解码和 4 次 JEV 解码。Q5_K 的首次严格 Vulkan 分组 JEV CLI 在第二段 prefill 报设备丢失。两次同参数独立重试的概率均与 HTTP 完全一致。Q4_0 固定红图的 CPU、Auto 和严格 Vulkan 都通过 CLI、HTTP 批量、SSE 与单项和分组 JEV。Auto 和严格 Vulkan 的 HTTP 记录各有 14 次 resident decoder 调用。[RADV Thinker 验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-radv-packed-thinker-submissions)

RADV 36206 复测通过 F32 和 Q8_0 短语音的 CLI、HTTP WAV、PCM、SSE 与独立 Talker 对齐。Q4_1 thinker 配 F16 KV 在 CPU、Auto 和严格 Vulkan 上均通过八行独立 logits、CLI、HTTP 批量和 SSE，以及单项和分组 JEV。Q4_0 固定红图也通过该机的严格 Vulkan 入口，HTTP 记录 14 次设备解码。[36206 实机验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-native-radv-verification-on-port-36206)

RADV 36206 上，Q4_0 和 Q8_0 音频配同档 Thinker 和 F16 KV，通过三种策略的独立 logits 对齐、CLI、HTTP 批量和 SSE。Q8_0 音频保留首层 `fc2.weight` 的源 BF16，导出后最差张量抽样 rRMSE 为 `0.00974449`，低于 `0.01`。两档单项、分组 JEV 的选项均一致，各策略内的 CLI/HTTP 概率差为零。CPU 与设备策略的最大概率差为 `1.192e-6`，高于原 `1e-7` 比较门槛。[音频对齐与入口验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-radv-audio-understanding-with-matching-thinker-weights)

音频编码器和 projector 的 F16 与打包投影保留 F32 激活。在同一短音频输入上，九档 GGUF 各跑 CPU、Auto 和严格 Vulkan，共 27 组通过 mel、encoder 和 projector 的原数值门槛。Auto 和严格 Vulkan 每组执行 246 次设备投影。[音频验证](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/audio-results.json)

Q4_0 thinker 配 F16 KV 和 lossless F32 视觉组件的图像聊天已通过 CPU、Auto 和严格 Vulkan 验证。CLI、HTTP 非流式和 SSE 输出一致，各策略内的单项与分组 JEV 概率也一致。CPU 下两条入口的 82 个 prompt token ID 与 Transformers 参考完全一致。[图像入口验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-image-chat-template-and-http-preflight)

图像 CLI 与 HTTP 共用推理时的 KV 和上下文限制。Q4_0 图像请求使用 F32 KV 时，CPU 和 Auto 均走 CPU 解码，三步 logits 与独立参考的最大 rRMSE 为 `2.56e-5`。该图像回放使用接入常驻 F32 KV 之前的构建。[F32 KV 图像验证](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-q4_0-image-cli-context-and-f32-kv)

串行语音转语音可用 `--tts-model`、`--tts-mmproj` 和 `--voice` 指定组件与声音。M3 Max 上的 Q4_0 组件配 F16 Thinker KV，通过 CPU、Auto 和严格 Vulkan 的 CLI、HTTP WAV 和 SSE 短样例。Auto 和严格 Vulkan 对 CPU 的波形 rRMSE 分别为批量 `5.22e-5`、流式 `0.00380`。该构建使用 Q8 激活，4 步 Talker logits 超出同文件容差，15 步 greedy ID 一致。[串行语音转语音实测](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-q4_0-serial-speech-entrypoints)

Q4_0 Talker 现在使用 F32 激活。Flow 的打包 Vulkan 投影保留累加残差。在 M3 Max 上，Q4_0 串行样例通过三种策略的 CLI、HTTP WAV 和 SSE，返回 10,560 个采样点。CPU Talker 通过 13 步独立参考，设备对 CPU 的 PCM16 rRMSE 为批量 `4.43e-5`、流式 `3.14e-5`，低于原 `0.01` 门槛。[投影修复和语音复测](../../tools/oracle/sophon_realtime/validation.md#2026-12-01-packed-vulkan-flow-projections)
