# MiniCPM-o 4.5 多模态对话、语音输出与双工

原始模型与 GGUF 均来自 OpenBMB。语言塔沿用 GGUF 的 `qwen3`，根据 36 层、4096 隐藏维度、151748 词表与 MiniCPM 媒体特殊 token 识别。图像编码使用版本 100045 的独立视觉投影，音频编码使用同一发布版的 Whisper 投影。不要混用 MiniCPM-V 4.7 的投影文件。

[原始模型](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5) · [GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-GGUF) · [实测矩阵](../../tools/oracle/minicpmo/validation.md)

本适配使用官方 GGUF。实测语言权重为 Q4_K_M 和 Q8_0，未实现直接加载整套原始 safetensors。语音和双工功能处于实验阶段，首次使用建议先在 CPU 上运行下文的示例。

## CLI

把 `M` 换成存放三个组件的目录。以下示例使用同一组语言权重。纯文本只需要主 GGUF。语音输入使用仓库已有的 `--audio-mmproj`，只做离线理解时需要同时指定 `--mmproj`。加载下文的语音组件时可以单独使用音频投影。

```sh
M=models/MiniCPM-o-4_5-GGUF
L="$M/MiniCPM-o-4_5-Q4_K_M.gguf"
V="$M/vision/MiniCPM-o-4_5-vision-F16.gguf"
A="$M/audio/MiniCPM-o-4_5-audio-F16.gguf"
cargo build --locked --release --bin rust-model-inference --bin rust-model-server
CLI=target/release/rust-model-inference

"$CLI" --model "$L" --prompt '写出前五个质数。' --temp 0 --max-tokens 32
"$CLI" --model "$L" --mmproj "$V" --image photo.png --prompt '描述这张图片。'
"$CLI" --model "$L" --mmproj "$V" --audio-mmproj "$A" --audio speech.wav --prompt '逐字转录。'
"$CLI" --model "$L" --mmproj "$V" --video example.mp4 --prompt '画面中发生了什么？'

target/release/rust-model-server --model "$L" --mmproj "$V" --audio-mmproj "$A" --port 8080
```

## HTTP

文本和图像通过 `POST /v1/chat/completions` 调用。使用内嵌 data URL，图片按内容数组的顺序插入对应用户消息。支持 JSON 与 SSE。默认关闭思考，可用 `enable_thinking` 显式设置。

```python
import base64
import json
import urllib.request


def data(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def post(route, **kwargs):
    request = urllib.request.Request(
        "http://127.0.0.1:8080/v1/" + route,
        json.dumps(dict(max_tokens=64, temperature=0, **kwargs)).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data("photo.png")}}
turn = {"role": "user", "content": [image, {"type": "text", "text": "描述这张图片。"}]}
print(post("chat/completions", model="MiniCPM-o-4_5-Q4_K_M", messages=[turn]))
print(post("audio/chat", prompt="逐字转录。", audio=data("speech.wav")))
print(post("video/chat", prompt="描述视频。", video=data("example.mp4")))
```

音视频端点的 `audio`、`video` 和 `images` 数组元素均为原始文件的 Base64。视频解码依赖已有 FFmpeg 和 ffprobe。短视频按每秒约一帧采样，较长视频沿全片均匀取最多八帧，每帧使用一个 64 token 总览。分析视频中的声音时须另外提供音频。一个请求可以组合音频和图像或音频和视频。帧序列与静态图片互斥。

语音特征按 16 kHz 单声道计算。每段长度 0.1–30 秒，默认在提示词后插入音频，也可在提示词里指定 `<|audio|>`。默认输出文本。

## 朗读、语音回答与音色复刻

在已有语言模型旁下载 OpenBMB 发布的 TTS 和 Token2Wav。转换参考音组件前，设置 `LLAMA` 指向本地 llama.cpp 源码目录。TTS GGUF 自带语义投影，另一个 projector 文件无需加载。只用默认音色朗读时，以下第一条下载命令已提供全部额外权重。

```sh
S=models/MiniCPM-o-4_5
T="$M/tts/MiniCPM-o-4_5-tts-F16.gguf"
W="$M/token2wav-gguf"
modelscope download --model OpenBMB/MiniCPM-o-4_5-GGUF \
  tts/MiniCPM-o-4_5-tts-F16.gguf token2wav-gguf/encoder.gguf \
  token2wav-gguf/flow_extra.gguf token2wav-gguf/flow_matching.gguf \
  token2wav-gguf/hifigan2.gguf token2wav-gguf/prompt_cache.gguf --local_dir "$M"

"$CLI" --model "$L" --tts-model "$T" --tts-mmproj "$W" --tts \
  --prompt 'The little red train arrived at the station.' --seed 17 --out read.wav

modelscope download --model OpenBMB/MiniCPM-o-4_5 tokenizer_config.json \
  assets/token2wav/campplus.onnx assets/token2wav/speech_tokenizer_v2_25hz.onnx --local_dir "$S"
cp "$S/tokenizer_config.json" "$W/"
export PYTHONPATH="$LLAMA/gguf-py:$PYTHONPATH"
python3 tools/converter/minicpmo/reference.py "$S/assets/token2wav" "$W/reference.gguf"

"$CLI" --model "$L" --audio-mmproj "$A" --tts-model "$T" --tts-mmproj "$W" \
  --tts --ref-audio reference.wav --prompt 'The little red train arrived at the station.' \
  --seed 17 --out clone.wav

"$CLI" --model "$L" --audio-mmproj "$A" --tts-model "$T" --tts-mmproj "$W" \
  --audio speech.wav --prompt '逐字转录。' --temp 0 --out reply.wav

target/release/rust-model-server --model "$L" --mmproj "$V" --audio-mmproj "$A" \
  --tts-model "$T" --tts-mmproj "$W" --compute cpu --threads 8 --port 8080
```

- `--tts` 朗读指定文本，输入上限为 16,384 字节和 2,046 个文本词元。加上系统提示及参考音后须满足上下文限制。`--max-tokens` 限制语音码数量（1–2048，约 25 码/秒）。默认温度为 0.8。为减少短句末尾多读的内容，前 `min(文本词元数 × 5, 50)` 个语音码禁用结束符，仍受总码数上限约束。朗读和语音回答都输出 24 kHz 单声道 WAV。
- 省略 `--tts` 时先生成回答再朗读，`--max-tokens`（1–2046）限制回答文本。CLI 的 `--temp` 和 HTTP 聊天请求的 `temperature` 同时控制文本与语音码采样。短回答建议设为 0，使两个阶段都采用贪心解码，减少额外音节。
- 复刻需要 `--audio-mmproj` 和转换得到的 `reference.gguf`。只使用自己或已获授权的单人录音，使用 0.5–10 秒、最多 2 MiB 的 PCM16 WAV。支持单声道和双声道，采样率为 8–96 kHz 内的 25 Hz 整数倍。推荐干净的 16 kHz 单声道录音。参考音同时经过 Whisper、CAM++ 和 S3，参与语言条件和声学前缀。省略参考音时使用官方默认音色缓存。
- 转换工具使用 Python 3.11+、llama.cpp 的 `gguf-py`、NumPy、ONNX、librosa 和 torchaudio。它会核验两个 ONNX 的 SHA-256，默认保存 F32。可选 `--outtype f16|bf16|q8_0|q4_k|q5_k|q6_k` 仅压缩 S3 的 36 个线性层。Rust 推理不调用 Python 或 ONNX。
- `tokenizer_config.json` 提供双工解码所需的 6965 个禁用词元。缺少这个文件仍可朗读和生成语音回答。

### HTTP 示例

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

reference = base64.b64encode(Path("reference.wav").read_bytes()).decode()
body = {"input": "The little red train arrived at the station.",
        "reference_audio": reference, "seed": 17}
req = Request("http://127.0.0.1:8080/v1/audio/speech",
              json.dumps(body).encode(), {"Content-Type": "application/json"})
with urlopen(req) as reply:
    Path("clone.wav").write_bytes(reply.read())
```

`POST /v1/audio/speech` 默认返回 WAV。指定 `"stream":true` 时返回原始小端 PCM16 字节流，格式为 24 kHz 单声道。`POST /v1/audio/chat` 和 `/v1/video/chat` 加上 `"output_audio":true` 时同时返回 `text`、`token_ids`、`audio.data`（Base64 WAV）、`samples` 和 `speech_tokens`。这两个端点用 `"stream":true` 接收 SSE，`delta` 是文本，`audio` 含 Base64 PCM16，`done` 给出汇总。参考音仅在本次请求或双工连接内生效，HTTP 接收文件内容的原始 Base64，不接受服务端路径。

需要模型先回答再朗读时，可给 `/v1/audio/chat` 传文本、图片或音频。例如下面的请求只需语言模型和语音组件。带图片时还需 `--mmproj`，带语音输入或复刻音色时还需 `--audio-mmproj`。

```json
{"prompt":"Say hello in English.","output_audio":true,"temperature":0,"seed":17,"max_tokens":24}
```

## 实时双工协议

同一套 JSON 事件可经 WebSocket `/v1/realtime`、`/v1/duplex` 或 CLI 标准输入输出传输。使用 `--duplex` 时每行一个 JSON 对象。服务端按连接占用一次生成槽，正在合成时仍会接收麦克风数据和取消命令。WebSocket 单条消息包括 Base64 数据和 JSON 字段在内最多 3 MiB。模型每接收一秒音频做一次决策，实际速度取决于硬件和负载。语言上下文满时按完整单元保留最近历史并重新计算位置。每轮连续发言的语音解码器使用 4096 个位置，轮次结束后重置。

```sh
"$CLI" --model "$L" --audio-mmproj "$A" --tts-model "$T" --tts-mmproj "$W" \
  --compute cpu --threads 8 --duplex < microphone.jsonl > events.jsonl
```

**长连接要边发边收。** 以每包 20 毫秒为例，每包包含 320 个样本，即编码前的 640 字节。累计送入 50 包对应一次决策。客户端可用已送出的完整秒数减去收到的决策数估计积压。实测积压达到 12 秒时暂停送音，等下一条决策再继续，可以给尾包和网络延迟留出余量。若收到 `Microphone queue full`，该包未入队，请保留并按顺序重发。暂停送音时仍需接收事件，打断命令可立即发送。

| 客户端事件 | 字段和行为 |
|---|---|
| `session.update` | 在第一个完整输入单元前发送。可设 `seed`、`temperature`（默认 0.7）、`tts_temperature`（默认 0.8）、`reference_audio`。 |
| `input_audio_buffer.append` | `audio` 是 1–16000 个 16 kHz 单声道、无 WAV 头的小端 PCM16 样本的 Base64。小包累计至 1 秒自动处理。配置 `--mmproj` 后可随一个单元发送一张 Base64 `image`。 |
| `input_audio_buffer.clear` / `input_audio_buffer.commit` | 丢弃未满一秒的输入，或将它补零提交。 |
| `response.cancel` | 指定正在播放的 `response_id`。收到 `response.cancelled` 后丢弃本地尚未播放的该轮音频，可继续送入下一轮语音。 |
| `session.finish` | 结束输入，补齐尾包并排空已生成语音。CLI 的 EOF 也结束输入。 |

服务端先发 `session.created`，随后逐秒发送 `input_audio_buffer.decision`，其中 `action` 是 `listen` 或 `speak`。回复按 `response_id` 分组，由 `response.created`、`response.text.delta`、`response.audio.delta`、`response.done` 组成。音频 `delta` 是按 `seq` 排序的 Base64 PCM16（24 kHz 单声道）。半途停止送音时 `incomplete:true` 表示这轮尚未遇到模型的轮次结束标记。`session.closed` 表示已排空。模型正在说话时沿用官方显式模式的轮次约束，用户打断请主动发 `response.cancel`。客户端还需处理 `error` 和网络断线。可运行的分包、打断和回放示例见 [duplex.py](../../tools/oracle/minicpmo/duplex.py)。

## 对齐与性能

同机、同一份 Q4_K_M、八线程、26 个输入 token、14 个贪心输出 token 的参考数据及视觉与音频误差见[验证记录](../../tools/oracle/minicpmo/validation.md)。设备路径由共享 Qwen3 解码器和线性算子提供，媒体注意力、归一化、预处理及池化在 CPU 上执行。Vulkan 构建加入 `--features vulkan`，运行时使用 `--compute vulkan`。Auto 的实际执行位置以日志为准。

Apple M3 Max 上单次命令总耗时（含模型加载和设备初始化），依次为 Rust CPU、强制 Vulkan、llama.cpp CPU。Q4_K_M 分别为 1.648 / 11.928 / 3.666 秒，Q8_0 分别为 1.989 / 4.507 / 5.1 秒。短请求包含权重上传开销。[原始记录](../../tools/oracle/minicpmo/performance.json)

### 语音链路

下表为同机八线程、批量 1、各运行三次的中位秒数，计时不含模型加载。语言参考使用 llama.cpp，语音参考使用原始 Torch 模块和 Step-Audio2。各阶段独立测量，不能相加推算整段对话的延迟。

| 阶段 | CPU 参考 | Rust CPU | Rust Auto | Rust Vulkan |
|---|---:|---:|---:|---:|
| Q4_K_M，28 个语言词元 | 1.412 | 1.412 | 21.298 | 31.535 |
| Q8_0，28 个语言词元 | 3.250 | 1.447 | 5.812 | 12.142 |
| Q4_K_M，16 个语音码 | 0.411 | 0.114 | 0.116 | 0.108 |
| Q8_0，16 个语音码 | 0.366 | 0.103 | 0.100 | 0.104 |
| Flow，5 步 | 0.502 | 1.309 | 2.748 | 2.750 |
| HiFT，24,000 个样本 | 0.102 | 0.405 | 0.326 | 0.321 |

语音解码需要语言塔的隐藏状态。当前常驻 Vulkan 路径只返回 logits，因此语音路径在主机上保留 KV，将可用的线性投影交给设备。设备提交和数据传输开销较大。TTS 解码器、说话人编码器和声码器仍在 CPU 上执行。实测差异和每次运行的数据见[逐阶段记录](../../tools/oracle/minicpmo/validation.md#performance-and-device-use)。

### 如何理解对齐结果

- 42 组配置覆盖两档语言权重、三种计算策略和七档参考音组件。逐个比较同配置下 CLI、HTTP、SSE 和 WebSocket 的对应输出，163 对音频的相对 L2 均为 0。使用相同随机输入，对照独立参考实现的连续 83,520 个音频样本，最大相对 L2 为 0.001206。详见[入口矩阵](../../tools/oracle/minicpmo/entrypoints.md)。
- 对相同的语言隐藏状态，两档 TTS 都选对 16/16 个贪心语音码。完整链路仍有差异。Q4_K_M 的原始隐藏状态相对 L2 为 0.09219，超出 0.05 目标，语义投影后为 0.0465。Q8_0 的首个语音码在 770 和 1490 间换位。
- 纯麦克风回放的两档语言权重分别对齐 24/24、21/21 个词元。加图片或参考音后，八组样例的听说决策各对上 8–9/10 次，完整词元序列都有差异。[分歧定位](../../tools/oracle/minicpmo/validation.md#first-different-decisions)

### 双工延迟

在这台共享的 M3 Max 上用 CPU 预热后，按每包 20 毫秒发送十秒录音。20 次回放中，从 `response.created` 到首个音频包的中位数为 1.25 秒，范围为 0.628–3.355 秒。从打开连接计时，首个音频包的中位数为 7.56 秒，其中包含模型等待用户说完的时间。

另用 32.02 秒录音回放三轮对话，第二轮收到首个音频包时打断。预热后的 10 次测试均收齐 33 个决策并完成第三轮，本机取消确认的中位数为 0.36 毫秒。整段处理耗时 35.52–68.93 秒。输入与合成可以并行，但高负载下会积压，不能保证一倍实时速度或无间断播放。详见[逐次计时与流量控制](../../tools/oracle/minicpmo/validation.md#paced-microphone-and-interruptions)。
