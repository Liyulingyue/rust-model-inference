# MiniCPM-o 4.5 输入理解与文本回复

原始模型与 GGUF 均来自 OpenBMB。语言塔沿用 GGUF 的 `qwen3`，根据 36 层、4096 隐藏维度、151748 词表与 MiniCPM 媒体特殊 token 识别。图像编码使用版本 100045 的独立视觉投影，音频编码使用同一发布版的 Whisper 投影。不要混用 MiniCPM-V 4.7 的投影文件。

[原始模型](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5) · [GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-GGUF) · [实测矩阵](../../tools/oracle/minicpmo/validation.md)

## CLI

把 `M` 换成存放三个组件的目录。以下示例使用同一组语言权重。纯文本只需要主 GGUF。语音输入使用仓库已有的 `--audio-mmproj`，该选项需要同时指定 `--mmproj`。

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

语音特征按 16 kHz 单声道计算。每段长度 0.1–30 秒，默认在提示词后插入音频，也可在提示词里指定 `<|audio|>`。输出为文本。实时双工、原模型的语音输出与复刻音色仍待实现。

## 对齐与性能

同机、同一份 Q4_K_M、八线程、26 个输入 token、14 个贪心输出 token 的参考数据及视觉与音频误差见[验证记录](../../tools/oracle/minicpmo/validation.md)。设备路径由共享 Qwen3 解码器和线性算子提供，媒体注意力、归一化、预处理及池化在 CPU 上执行。Vulkan 构建加入 `--features vulkan`，运行时使用 `--compute vulkan`。Auto 的实际执行位置以日志为准。

Apple M3 Max 上单次命令总耗时（含模型加载和设备初始化），依次为 Rust CPU、强制 Vulkan、llama.cpp CPU。Q4_K_M 分别为 1.648 / 11.928 / 3.666 秒，Q8_0 分别为 1.989 / 4.507 / 5.1 秒。短请求包含权重上传开销。[原始记录](../../tools/oracle/minicpmo/performance.json)
