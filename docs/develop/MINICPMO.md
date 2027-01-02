# MiniCPM-o 4.5 / 5.5 多模态对话、语音输出与双工

本页覆盖 MiniCPM-o 4.5 与 5.5。两代模型都来自 OpenBMB，但语言塔、视觉投影、音频分块、TTS 头和 vocoder 不同，不能混用组件。5.5 使用 `qwen35moe`（40 层、2048 宽、256 experts top-8 + shared expert、248168 词表）和 `clip.projector_type=minicpmo5`；4.5 使用 `qwen3` 和 `resampler` 100045。不要混用 MiniCPM-V 4.7 的投影文件。

[4.5 原始模型](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5) · [4.5 GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-GGUF) · [5.5 原始模型](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-5_5) · [5.5 GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-GGUF) · [实测矩阵](../../tools/oracle/minicpmo/validation.md)

## MiniCPM-o 5.5

5.5 的官方 GGUF 目录包含主语言塔、视觉投影、音频投影、TTS 和 Token2Wav。TTS 使用 `causal_hift.gguf`，不是 4.5 的 `hifigan2.gguf`；语义投影在 `MiniCPM-o-5_5-tts-F16.gguf` 内，另附的 `projector-F16.gguf` 无需加载。5.5 不提供 `reference.gguf`，不支持声学音色克隆；双工 `--ref-audio` 只作为语言上下文，不能当作声学克隆。

```sh
M=models/MiniCPM-o-5_5-GGUF
L="$M/MiniCPM-o-5_5-Q4_K_M.gguf"
V="$M/vision/MiniCPM-o-5_5-vision-F16.gguf"
A="$M/audio/MiniCPM-o-5_5-audio-F16.gguf"
T="$M/tts/MiniCPM-o-5_5-tts-F16.gguf"
W="$M/token2wav-gguf"
CLI=target/release/rust-model-inference

"$CLI" --model "$L" --prompt '写出前五个质数。' --temp 0 --max-tokens 32
"$CLI" --model "$L" --mmproj "$V" --image photo.png --prompt '描述这张图片。'
"$CLI" --model "$L" --mmproj "$V" --audio-mmproj "$A" --audio speech.wav --prompt '逐字转录。' --temp 0
"$CLI" --model "$L" --mmproj "$V" --video example.mp4 --prompt '画面中发生了什么？'
"$CLI" --model "$L" --tts-model "$T" --tts-mmproj "$W" --tts \
  --prompt 'The little red train arrived at the station.' --seed 17 --out read.wav
"$CLI" --model "$L" --audio-mmproj "$A" --tts-model "$T" --tts-mmproj "$W" \
  --compute auto --threads 8 --max-context 512 --duplex < input.jsonl > events.jsonl
```

`--tts-mmproj` 目录必须含 `encoder.gguf`、`flow_extra.gguf`、`flow_matching.gguf`、`prompt_cache.gguf` 和 `causal_hift.gguf`。5.5 只验证了 Q4_K_M；Q8_0、F16、BF16 语言权重未下载、未验证。离线视频最多八帧，每帧只使用 overview，不做切片；JEV 只接入文本和图像，音频/视频 JEV 尚未接线。

5.5 的离线音频按官方 `audio_chunk_length=1.0` 使用 50 帧分块注意力，流式麦克风路径使用全注意力。音频投影当前在 CPU 执行；不要把离线音频结果表述为与 llama.cpp-omni 逐值一致，后者音频路径使用全注意力。双工流式 T2W 采用 llama.cpp-omni 的 O5 边界：首块 force-flush 阈值为 10（其余为 28），不添加 3×4218 静音前缀、`short_turn_pad` 和 seam notch；官方 HF `cap_duplex.py` 的默认策略不同。

5.5 双工握手会为后续单元预留 256 个 token；`--max-context 256` 会因提示预算不足而失败，实测 320 可启动并完成历史裁剪。GPU 路径是混合执行：严格 `vulkan` 下图像/音频请求会打印 `backend=partial`，语言塔在设备上，音频投影和部分媒体计算仍在 CPU。GPU 文本/双工相对 CPU 可出现 1 个 token 的数值差异，TTS 波形也属有损路径；这些差异不作为逐位验收门槛。详见 [5.5 验证记录](../../tools/oracle/minicpmo/validation.md#minicpm-o-55)。

同机同负载性能（Apple M3 Max，8 threads，Q4_K_M，F16 KV，26-token prompt，3 轮，桌面负载下 1 分钟 load average 约 20–55）中，Rust CPU 的 prefill/decode 中位数为 0.721/0.530 s（24.5 tok/s），快于 llama.cpp CPU 的 1.771/0.830 s（15.7 tok/s）；llama.cpp Metal 为 0.118/0.216 s（60.2 tok/s）。Rust Vulkan 为 2.262/2.283 s（5.69 tok/s），仍比 Metal 慢约 19×/10.6×，在本机也慢于 CPU。进程墙钟中位数：Rust CPU 1.60 s、Rust Vulkan 5.41 s、llama.cpp Metal 2.66 s；llama.cpp CPU 的约 30 s 墙钟主要耗在退出与解映射，不能当作推理耗时。Auto 在页缓存已热时与 Vulkan 同速；首次导入 21 GB 文件页会受磁盘和页缓存影响，最慢一次约 11 s。

这轮修复包括：MiniCPM-o 5.5 显式启用 Qwen3.5 原生 SIMD/Vulkan 算术（Sage A15 仍保留逐位参考默认，`RMI_SCALAR=1` 仍可强制标量）；CPU MoE 按 token 批处理，并把多个 projection 合并到一次线程池调度；Vulkan Q4_K cooperative direct kernel 默认开启；Apple 统一内存上把符合条件的只读 GGUF 权重页直接导入 Vulkan（`static_upload_bytes` 从 20.87 GB / 735 次降到 96.78 MB / 464 次，warm-up session init 从约 14.7 s 降到 0.44 s），并继续通过 `DecoderCache` 复用 resident session。Vulkan 不是算子缺失（`backend=Vulkan`、`device_upload_fallbacks=0`），剩余差距主要是 Q4_K/Q6_K MoE all-slots kernel 在 MoltenVK 上比 Metal 慢。完整测量与归因见 [validation.md](../../tools/oracle/minicpmo/validation.md#same-load-cpu-vulkan-and-reference-comparison)。

以下 4.5 说明保留原有组件、语音复刻和 Live 配置。4.5 实测语言权重为 Q4_K_M 和 Q8_0，未实现直接加载整套原始 safetensors。语音和双工功能处于实验阶段。下文的默认构建适用于 CPU。在 Apple Silicon 上跑 Live 可在构建时加上 `--features vulkan`，运行时使用 `--compute auto` 或 `--compute vulkan`，详见[实测延迟](#live-实测延迟)。

## CLI

以下命令以 4.5 为例，把 `M` 换成官方 GGUF 目录。纯文本只需主 GGUF，图片和视频帧使用视觉投影 `--mmproj`。读取音频输入需要 `--audio-mmproj`。未配语音输出时，CLI 和服务端都要求音频投影与视觉投影一起提供。配齐 `--tts-model` 和 `--tts-mmproj` 后，纯音频场景可省略视觉投影。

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

服务端根据已加载的组件挂载路由。下面的参数在启动时传入，未挂载的路由返回 404。

| 接口 | 语言模型之外还需提供的组件 |
|---|---|
| `POST /v1/chat/completions` | 文本无需其他组件。图片需要 `--mmproj` |
| `POST /v1/video/chat` | `--mmproj`，视频音轨需单独作为音频传入 |
| `POST /v1/audio/chat` | 输入录音需 `--audio-mmproj`。加载语音输出组件后也可用纯文本或图片请求语音回答 |
| `POST /v1/audio/speech` | `--tts-model` 和 `--tts-mmproj` |
| WebSocket `/v1/realtime`、`/v1/duplex` | 两个语音输出组件和 `--audio-mmproj`。握手还会检查原版 `tokenizer_config.json` |

加载器从语言模型元数据识别 MiniCPM-o。指定语音输出后，`--tts-mmproj` 目录必须包含 `encoder.gguf`、`flow_extra.gguf`、`flow_matching.gguf`、`hifigan2.gguf` 和 `prompt_cache.gguf`。缺少文件时错误会列出文件名。复刻音色另需 `reference.gguf` 和音频投影。双工使用同一发布版的屏蔽词表，要求 `bad_token_ids` 去重后有 6,965 项，每项小于 151,643。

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
  --compute auto --threads 8 --max-context 512 --duplex < microphone.jsonl > events.jsonl
```

**长连接要边发边收。** 以每包 20 毫秒为例，每包包含 320 个样本，即编码前的 640 字节。累计送入 50 包对应一次决策。客户端可用已送出的完整秒数减去收到的决策数估计积压。实测积压达到 12 秒时暂停送音，等下一条决策再继续，可以给尾包和网络延迟留出余量。若收到 `Microphone queue full`，该包未入队，请保留并按顺序重发。暂停送音时仍需接收事件，打断命令可立即发送。

| 客户端事件 | 字段和行为 |
|---|---|
| `session.update` | 在第一个完整输入单元前发送。可设 `seed`、`temperature`（默认 0.7）、`tts_temperature`（默认 0.8）、`reference_audio`。 |
| `input_audio_buffer.append` | `audio` 是 1–16000 个 16 kHz 单声道、无 WAV 头的小端 PCM16 样本的 Base64。小包累计至 1 秒自动处理。配置 `--mmproj` 后可随一个单元发送一张 Base64 `image`。 |
| `input_audio_buffer.clear` / `input_audio_buffer.commit` | 丢弃未满一秒的输入，或将它补零提交。 |
| `response.cancel` | 指定最早一条尚未结束的 `response_id`。收到 `response.cancelled` 后丢弃本地尚未播放的该轮音频，可继续送入下一轮语音。 |
| `session.finish` | 结束输入，补齐尾包并排空已生成语音。CLI 的 EOF 也结束输入。 |

服务端先发 `session.created`，随后逐秒发送 `input_audio_buffer.decision`，其中 `action` 是 `listen` 或 `speak`。回复按 `response_id` 分组，由 `response.created`、`response.text.delta`、`response.audio.delta`、`response.done` 组成。音频 `delta` 是按 `seq` 排序的 Base64 PCM16（24 kHz 单声道）。半途停止送音时 `incomplete:true` 表示这轮尚未遇到模型的轮次结束标记。`session.closed` 表示已排空。模型正在说话时沿用官方显式模式的轮次约束，用户打断请主动发 `response.cancel`。客户端还需处理 `error` 和网络断线。可运行的分包、打断和回放示例见 [duplex.py](../../tools/oracle/minicpmo/duplex.py)。

语音合成积压时，下一轮的 `response.created` 和文字可能早于上一轮的 `response.done` 到达。客户端应按创建顺序维护回复队列，收到对应的 `response.done` 或 `response.cancelled` 再移除这一轮。服务端只接受队首的取消请求。若播放设备还在播放已经收到 `response.done` 的语音，需要在本地停止播放。

## 对齐与性能

### 按设备的差异：命令缓冲长度与权重导入

Apple M3 Max 之外，设备路径在**两处**与上文不同，这两处都按设备判定，不按操作系统判定。

**一、命令缓冲的分段长度。** Qwen3.5 的解码每个 token 记录约 880 个 dispatch（40 层，每层约 22 个）。16-dispatch 的分段上限（为了绕开 Meteor Lake 驱动丢掉长命令缓冲尾巴的历史问题）会把一个 token 切成 41 次提交，每次提交之间都有一次 fence 等待，流水线被反复排空。在 NVIDIA 共享内存机器（aarch64 集成 GPU、统一内存）上实测：同一段 88-token 生成，16 段上限 0.1052 s/token（9.5 tok/s），512 段上限 0.0822–0.0866 s/token（11.5–12.2 tok/s），**两次输出逐位相同**；提交次数从 999 降到 159（48 token）。因此长缓冲上限现在对驱动能吃下长缓冲的设备生效（Apple M\* 与 NVIDIA），其余设备保持 16。

**二、权重页导入。** Apple 统一内存上符合条件只读 GGUF 页直接导入 Vulkan（`static_upload_bytes` 20.87 GB → 96.78 MB，warm-up session init 约 14.7 s → 0.44 s）。NVIDIA 驱动虽然暴露 `VK_EXT_external_memory_host`，但导入这些页会失败并报 `Out of GPU memory`，所以该路径仍然只对 Apple 生效；这台机器上保留上传，代价是启动到首个 token 约 5.4 s（CPU 约 1.5 s）。

完整数字见 [5.5 验证记录](../../tools/oracle/minicpmo/validation.md#re-run-on-an-nvidia-shared-memory-machine-2027-01-02)与 [performance.json](../../tools/oracle/minicpmo/performance.json)。

### 在 GPU 上跑 Live

Auto 只在支持的 Apple 集成 GPU 上为流式会话自动选择 F32 常驻快速路径。其他设备按常规 Qwen3 精度和硬件能力选择后端。强制 Vulkan 仍受设备能力限制。下列性能数据仅来自 Apple M3 Max。

下面是实测使用的 Apple Silicon 和 Homebrew 环境。已安装 Vulkan Loader 和 MoltenVK，模型路径沿用上文的 `L`、`A`、`T`、`W`。如果系统已经能找到 Vulkan 驱动，可省略两个环境变量。

```sh
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/lib}" \
VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json \
target/release/rust-model-server --host 127.0.0.1 --port 8080 \
  --model "$L" --audio-mmproj "$A" --tts-model "$T" --tts-mmproj "$W" \
  --compute vulkan --threads 8 --max-context 512 --kv-cache f32
```

连接 `ws://127.0.0.1:8080/v1/realtime`，按[双工协议](#实时双工协议)发送音频。带图像时启动服务还要加 `--mmproj "$V"`。CLI 和服务端都接受 `--compute cpu`、`--compute auto` 和 `--compute vulkan`。在支持的 Apple 集成 GPU 上，Auto 为 MiniCPM-o 会话启用常驻语言解码。需要确认实际执行位置时，在启动命令前加 `RMI_COMPUTE_TRACE=1`，查看 `resident_decoder`、`minicpmo_microphone`、`minicpmo_conformer`、`minicpmo_dit` 和 `minicpmo_hift` 的后端。正式计时关闭跟踪。

语言塔在 GPU 上保留 KV，并返回合成所需的隐藏状态。每秒麦克风输入的卷积、24 层 Whisper 和投影合并提交一次。语音合成按块提交 Conformer、五步 Flow 和 HiFT 残差卷积。TTS 语言解码、说话人编码、音频预处理、激励和波形重建仍有 CPU 工作。复刻时一次处理最长 10 秒的参考音声学前缀。S3 的 36 个投影矩阵都使用 F16 或 F32 时，卷积、6 层编码和输出投影一次提交，可在跟踪中查找 `minicpmo_s3`。混有 BF16 或量化矩阵时沿用逐投影路径。Auto 在设备路径不可用时可以回退。

### Live 实测延迟

在 Apple M3 Max（40 核 GPU、64 GiB）上用 `9f6b8284` 的正式构建回放同一段 10 秒录音。八线程、F32 KV、512 上下文、种子 17。不限速回放时，预热后，Vulkan 的处理速度在 Q4_K_M 上是 CPU 的 **2.24 倍**，在 Q8_0 上是 **1.77 倍**。这组测试期间没有检测到其他 Rust 推理和编译进程，启动前 GPU 使用率为 0%–87%。

下表为三次中位数，单位为秒。CLI 包含启动和排空语音。WebSocket 服务先预热，每次新建连接。不限速时尽快发完录音，实时送包时每 20 毫秒发 320 个采样点。

| 语言权重 | 计算策略 | CLI 整段 | WebSocket 不限速整段 | 实时送包整段 | 连接到首包 | 决定开口到首包 |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 12.78 | 9.41 | 12.33 | 6.85 | 1.01 |
| Q4_K_M | Vulkan | 5.56 | 4.20 | 10.24 | 5.85 | 0.43 |
| Q8_0 | CPU | 9.00 | 7.36 | 10.74 | 6.52 | 0.65 |
| Q8_0 | Vulkan | 4.73 | 4.17 | 10.22 | 5.88 | 0.45 |

最后两列使用实时送包，分别从打开连接和收到 `response.created` 起算。首包指第一个 `response.audio.delta`，包含可能的静音填充。整段结束时间以 `session.closed` 为准。Q4 的 CPU 和 GPU 分别生成 4.08 和 3.88 秒语音，Q8 均生成 3.28 秒。设备繁忙时会积压。实测为本机回放，未包含实体麦克风、扬声器和回声消除的延迟。[复测方法](../../tools/oracle/minicpmo/README.md#duplex-replay) · [逐次计时](../../tools/oracle/minicpmo/performance.json)

在同一批实时送包测试中，收到前 72,000 个输出采样点（3 秒）的中位时间，Q4_K_M 从 CPU 的 11.06 秒降至 Vulkan 的 7.89 秒，Q8_0 从 10.10 秒降至 7.81 秒。此时 Vulkan 还需要约 30 毫秒和 110 毫秒的播放缓冲，个别回放需要更多。

建议先用八线程测本机负载。GPU 被其他任务占用时，曾测得 Q4_K_M 和 Q8_0 的 Vulkan 不限速回放分别要 23.51 秒和 27.39 秒，比同一轮 CPU 慢。[不同线程数和并发负载](../../tools/oracle/minicpmo/validation.md#final-release-timing) · [分包和缓冲估算](../../tools/oracle/minicpmo/validation.md#same-amount-of-audio) · [重新构建后的复测](../../tools/oracle/minicpmo/validation.md#repeat-after-rebuilding)

另用同一条英文问句和 6.016 秒参考音，对比 [OpenBMB 的 Live 服务](../../tools/oracle/minicpmo/validation.md#first-audio-from-the-live-servers)。两边都用 F16 KV、4,096 上下文、文本温度 0.01 和语音温度 0.8。计入开头静音及等包时间后，从问句结束到估计开口，Q4_K_M 的 Rust Vulkan 为 3.26 秒，上游 Metal 为 2.30 秒。Q8_0 分别为 2.86 秒和 3.20 秒。两边回答长短及分包方式不同，24 次测试中 11 次有其他推理或编译任务并发。

### 离线理解

普通文本、离线理解、语音和 JEV 按同一套模型特征选择语言解码路径。Apple 集成 GPU 可把每张图像切片的 27 层 SigLIP 和 64 个查询的重采样合并提交一次，也可一次提交整段音频的 Whisper 编码和投影。图像预处理、音频特征提取和池化仍在 CPU 上执行。可用跟踪中的 `minicpmo_vision` 和 `minicpmo_clip` 核对实际执行位置。

[离线理解对齐记录](../../tools/oracle/minicpmo/validation.md#initial-offline-verification)和[旧版语音分阶段计时](../../tools/oracle/minicpmo/validation.md#performance-and-device-use)保留了常驻解码优化前的数据。各阶段使用独立输入，不能直接相加得到 Live 延迟。

### 如何理解对齐结果

- 42 组配置覆盖两档语言权重、三种计算策略和七档参考音组件。相同配置下比较各入口的词元、片段顺序、音频长度和相对 L2。使用相同随机输入，对照独立参考实现的连续 83,520 个音频样本，CPU、Auto 和 Vulkan 的波形相对 L2 分别为 0.001206、0.000813 和 0.001862，限值为 0.10。详见[入口矩阵](../../tools/oracle/minicpmo/entrypoints.md)。
- 对相同的语言隐藏状态，两档 TTS 都选对 16/16 个贪心语音码。从文本开始的完整链路上，Q4_K_M 的原始隐藏状态相对 L2 为 0.09219（CPU）和 0.08736（Auto、Vulkan），均超出 0.05 目标。语义投影后分别为 0.04650 和 0.04125。Q8_0 在 CPU 上的首个语音码为 770，参考为 1490。两种设备策略在本机都匹配 16/16。详见[原始指标](../../tools/oracle/minicpmo/validation.md#alignment-after-the-change)。
- 十秒录音的 Q4_K_M 和 Q8_0 回放分别对齐 24/24、21/21 个词元。另测英文和中文提问，两档权重在三种策略下都逐帧对齐 21/21、24/24 个词元。这里使用正式构建，[快速构建曾出现中文分帧差异](../../tools/oracle/minicpmo/validation.md#mandarin-frame-boundary)。
- 在十秒录音中同时加入图片和参考音，Q8_0 的 Auto 和 Vulkan 对齐了 10/10 次听说决策和全部 27 个词元，CPU 对齐 9/10 次。Q4_K_M 单独或同时加入图片和参考音时对齐 8–9/10 次，三种策略的首次分歧位置相同。详见[逐项测量](../../tools/oracle/minicpmo/entrypoints.md#duplex-replay-and-kv-format)。
- 两种参考音的 57 段合成语音在 CAM++ 比较中都更接近指定音色。54 段固定朗读都能转写出目标句子。短词可能有同音拼写差异，中文个别回答的末字偏短。[回听与转写](../../tools/oracle/minicpmo/entrypoints.md#checking-the-words-in-the-generated-wavs) · [末包波形对照](../../tools/oracle/minicpmo/validation.md#last-speech-packet)

### 三轮对话和打断

用 32.02 秒录音模拟三轮对话，收到第二轮首个音频包时打断。两档权重、三种策略、128 和 512 两档上下文共 12 组，都收到 33 个决策，第一和第三轮收到结束事件，第二轮收到取消确认。版本 `ea99af22` 的四组 Vulkan 回放从会话配置完成到排空耗时 32.37–32.41 秒，本机确认取消的中位数为 0.16 毫秒。这里测到的是协议往返时间，客户端仍要清空本地播放队列。

设备繁忙时会积压，不能保证始终跟上实时输入或无间断播放。详见[三轮回放记录](../../tools/oracle/minicpmo/entrypoints.md#three-turns-with-an-interruption)和[长连接流量控制](../../tools/oracle/minicpmo/validation.md#paced-microphone-and-interruptions)。
