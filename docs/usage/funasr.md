# Fun-ASR-Nano 用法

Fun-ASR-Nano 系列是 SenseVoice 编码器 + Qwen3-0.6B LLM 的语音识别模型，MLT-Nano-2512 支持 31 语种。
本仓库通过 SAN-M encoder + Qwen3 LLM trunk 实现零 Python 推理。

## Fun-ASR-MLT-Nano-2512

从 [handy-computer/Fun-ASR-MLT-Nano-2512-gguf](https://huggingface.co/handy-computer/Fun-ASR-MLT-Nano-2512-gguf)
下载 `general.architecture=funasr_nano` 的单文件 GGUF，其中包含音频编码器、adaptor、Qwen3 权重和 tokenizer。

```bash
./target/release/rust-model-inference \
  --model models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf \
  --audio audio.wav \
  --language ko \
  --threads 8
```

无需 `--mmproj`。使用 `--language auto` 或省略该参数由模型自行判断语言。
`--language ko`、`Korean` 和 `韩文` 都使用官方提示 `语音转写成韩文：`。
支持模型公开的 31 种语言代码，ITN 默认开启。该 checkpoint 保留全部 LFR 帧作为音频 token。
支持 BF16、F16、Q8_0、Q6_K、Q5_K_M、Q4_K_M 六档单文件 GGUF。
CPU、Auto、严格 Vulkan 均支持 CLI 和 HTTP。
严格 Vulkan 执行完整 SAN-M encoder、adaptor 和 Qwen3 常驻解码器，编码阶段的
LayerNorm、FSMN、QKV 拆分、bias/ReLU、attention 和残差都在设备工作区内计算。
模型复用设备权重及工作区，连续 HTTP 请求和 CLI 分段共享权重，解码 KV 在每次请求时重置。
Auto 在所有投影达到设备阈值时使用同一常驻编码路径，否则保留逐算子混合分发。
Fbank、位置输入准备和采样仍在主机侧。MoltenVK 上 Auto 按 Qwen3 精度策略保留 CPU 解码；
NVIDIA 设备具备 `shaderFloat64`，Auto 与严格 Vulkan 一样全程走设备。

```bash
cargo build --release --features vulkan --bin rust-model-inference --bin rust-model-server
./target/release/rust-model-inference \
  --model models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf \
  --audio audio.wav --language ko --threads 8 --compute vulkan
```

M3 Max/MoltenVK 上，公共 Vulkan 算子会为至少 32 行的 Q4_K 投影选择 tiled DP4A，
单 token 解码及 Q5_K 使用 row kernel。4.644 秒韩语样音的三次 CLI 交替测试，
Q4_K_M 中位推理耗时由 3.554 秒降到 1.043 秒。`RMI_GPU_KQUANT_TILED=0|1`
可显式选择 row 或 tiled 内核，CLI 和 HTTP 均适用；详见[设备计算性能测试](../../tools/oracle/funasr_mlt/validation.md#device-timestamp-profile)。

在 M3 Max 上，共享 Vulkan 分发也会为适用的多行 F16 与 Q8_0 投影启用 tiled 内核，
并为 head dim 128、可见序列不超过 1024 的 prepared F16 attention 选择融合算子。
同机交替设备时间戳测试中，F16 设备执行总耗时由 1453 ms 降到 679 ms，Q8_0 由
937 ms 降到 635 ms。启用自动选择后，六档真实权重的常规和混合分发对齐测试全部通过。
详见[算子优化与六档结果](../../tools/oracle/funasr_mlt/validation.md#f16-tiling-prepared-attention-fusion-and-q8_0-compact-tiling)。

Qwen3 常驻 Vulkan 解码器默认在 64 行上限内均分 prefill，保持最少分块数。
例如 143 行分成 48、48、47 行，让三块都达到 Q4_K tiled 内核的 32 行门槛。
显式设置低于 64 的 `--prefill-batch-size` 时按指定大小分块。
详见[两段样音的对齐和测速](../../tools/oracle/funasr_mlt/validation.md#balanced-vulkan-prefill)。

### HTTP 转写

```bash
./target/release/rust-model-server \
  --model models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf \
  --host 127.0.0.1 --port 8080 --threads 8 --compute vulkan

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F 'file=@audio.wav' -F 'language=ko'
```

也可向 `POST /v1/audio/transcriptions_json` 发送
`{"input":"<base64 PCM16 WAV>","language":"auto","max_tokens":128}`。
两条路由返回 `{"text":"..."}`，可省略 `language`，服务默认使用启动参数或自动识别。
服务端支持单次最长 30 秒的音频段、JSON 文本输出、贪心解码，超过时请分段提交；
token 级时间戳、热词自定义 prompt 尚未接入。VAD、chunk 与 SRT 分段仍可使用 CLI。
详见[验证记录](../../tools/oracle/funasr_mlt/validation.md)。

### 与官方上游对齐

转写结果以官方上游 FunASR（`QwenAudio/Fun-ASR` 的 `model.py`）为基准核对：
Linux + NVIDIA Ada Lovelace 架构机器上六档权重、三种后端、CLI 与 HTTP 共 72/72 组通过，
prompt IDs、生成 IDs 与转写文本逐项一致。复现步骤与记录见
[验证记录](../../tools/oracle/funasr_mlt/validation.md#official-upstream-reference-on-linux-and-nvidia)。

## 模型文件

从 HuggingFace 下载 GGUF：

```
models/Fun-ASR-Nano-GGUF/
├── funasr-encoder-f16.gguf   # SenseVoice SAN-M 编码器 + adaptor (F16, ~469 MB)
└── qwen3-0.6b-q8_0.gguf      # Qwen3-0.6B LLM (Q8_0, ~805 MB)
```

## 快速开始

```bash
cargo build --release --bin rust-model-inference

./target/release/rust-model-inference \
  --model models/Fun-ASR-Nano-GGUF/qwen3-0.6b-q8_0.gguf \
  --mmproj models/Fun-ASR-Nano-GGUF/funasr-encoder-f16.gguf \
  --audio audio.wav \
  --threads 8
```

输出：
```
我想问我在滨海新区有房
```

## 参数

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--model` | Qwen3 LLM GGUF 路径 | 必填 |
| `--mmproj` | FunASR encoder GGUF 路径 | 必填 |
| `--audio` | WAV 音频文件路径（16 kHz mono 最佳） | 必填 |
| `--language` | 语言代码或语言名称，用于转写提示 | 自动 |
| `--threads N` | 推理线程数 | 自动检测 |
| `--max-tokens N` | 最大生成 token 数 | 512 |
| `--chunk SECONDS` | 分块窗口大小（秒），长音频分段推理 | 不分块 |
| `--vad PATH` | FSMN-VAD GGUF 路径，自动检测语音段 | 不启用 |
| `--vad-maxseg MS` | VAD 单段最大时长（毫秒） | 30000 |
| `--srt` | 输出 SRT 字幕格式（带时间戳） | 关闭 |
| `--repetition-penalty α` | 重复抑制（>1 抑制，1.0 禁用） | 1.0 |

## 长音频分块

长音频一次性推理可能触发 LLM 重复输出（OOD 问题）。使用 `--chunk` 分段：

```bash
./target/release/rust-model-inference \
  --model models/Fun-ASR-Nano-GGUF/qwen3-0.6b-q8_0.gguf \
  --mmproj models/Fun-ASR-Nano-GGUF/funasr-encoder-f16.gguf \
  --audio long_audio.wav \
  --threads 8 \
  --chunk 15
```

每个 chunk 独立编码 + 独立 KV cache，输出按顺序拼接。

## 音频格式

- 期望 16 kHz mono PCM16 WAV
- 其他采样率会自动线性重采样到 16 kHz（精度有限，建议预处理）
- 多声道会自动混缩为 mono

## 推理流程

```
WAV (16kHz) → kaldi 80-mel fbank + LFR(7/6) → [T, 560]
  → pre-scale sqrt(512) + sinusoidal position encoding
  → SAN-M encoder (50+20 layers, FSMN attention)
  → adaptor (512→2048→1024 + 2 transformer layers)
  → LFR truncation (~T/8 audio tokens)
  → [prefix tokens | audio embeds | suffix tokens]
  → Qwen3-0.6B LLM (greedy)
  → transcription text
```

## 参考实现

- [FunASR llama.cpp runtime](https://github.com/modelscope/FunASR/tree/main/runtime/llama.cpp) (v0.2.6)
- GGUF 架构名：`funasr-sensevoice-encoder`
- LLM 架构名：`qwen3`（标准 Qwen3 GGUF）

## VAD 语音分段

使用 `--vad` 自动检测语音段，跳过静音：

```bash
./target/release/rust-model-inference \
  --model models/Fun-ASR-Nano-GGUF/qwen3-0.6b-q8_0.gguf \
  --mmproj models/Fun-ASR-Nano-GGUF/funasr-encoder-f16.gguf \
  --audio long_audio.wav \
  --threads 8 \
  --vad models/Fun-ASR-Nano-GGUF/fsmn-vad.gguf \
  --srt
```

VAD 段时间戳与 FunASR 参考实现一致（sample.wav → `770ms–5980ms`）。

## SRT 字幕输出

使用 `--srt` 输出带时间戳的字幕格式（需配合 `--chunk`）：

```bash
./target/release/rust-model-inference \
  --model models/Fun-ASR-Nano-GGUF/qwen3-0.6b-q8_0.gguf \
  --mmproj models/Fun-ASR-Nano-GGUF/funasr-encoder-f16.gguf \
  --audio long_audio.wav \
  --threads 8 \
  --chunk 15 \
  --srt
```

输出：
```
1
00:00:00,000 --> 00:00:15,000
第一段文字

2
00:00:15,000 --> 00:00:30,000
第二段文字
```

## 重复惩罚

长音频推理可能出现 LLM 重复输出。使用 `--repetition-penalty` 抑制：

```bash
./target/release/rust-model-inference \
  --model models/Fun-ASR-Nano-GGUF/qwen3-0.6b-q8_0.gguf \
  --mmproj models/Fun-ASR-Nano-GGUF/funasr-encoder-f16.gguf \
  --audio long_audio.wav \
  --threads 8 \
  --chunk 15 \
  --repetition-penalty 1.2
```

## 已知限制

- 无（VAD、SRT、chunk、rep-penalty 均已实现）
