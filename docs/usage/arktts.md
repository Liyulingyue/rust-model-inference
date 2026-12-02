# Audio8-TTS-Realistic-Air 用法

[Audio8-TTS-Realistic-Air](https://modelscope.cn/models/Edge0/Audio8-TTS-Realistic-Air)
是 ArkTTS DualAR TTS：配对的主模型 GGUF（`arktts`，slow/fast 双 Transformer）
与 codec GGUF（`arktts_codec`，encoder、codebook、因果卷积与 decoder）。
输出单声道 44.1 kHz WAV 或裸 PCM16。实现细节与精度策略见
[ArkTTS 开发说明](../develop/ARKTTS.md)，数值/入口矩阵见
[Oracle 验证](../../tools/oracle/arktts/validation.md)。

> 共用前置：`cargo build --release --bin rust-model-inference`。

## 1. 准备 GGUF

转换器 `tools/converter/arktts/convert_arktts.py` 是 torch-free 之外的最小依赖导出器，
输入官方 `config.json`、`tokenizer.json`、`model.safetensors` 与 `codec.pth`：

```bash
.venv/bin/python -m tools.converter.arktts.convert_arktts "$MODEL_DIR"
```

`--format` / `--codec-format` 支持 `f32`、`f16`、`bf16`、`q8_0`、`q4_0`、`q4_1`、
`q4_k`、`q5_k`、`q6_k`，默认 BF16 主模型 + F32 codec：

```bash
.venv/bin/python -m tools.converter.arktts.convert_arktts "$MODEL_DIR" \
  --out-dir "$MODEL_DIR/multiq/q4_k" --format q4_k --codec-format q4_k
```

主模型 226 个张量、codec 455 个张量；每对文件写入相同的 `arktts.bundle_id`，
两组件必须来自同一次导出，混搭会在加载前报错。

## 2. 普通合成（CLI）

```bash
cargo run --release --bin rust-model-inference -- \
  --model "$MODEL_DIR/Audio8-TTS-Realistic-Air-BF16.gguf" \
  --mmproj "$MODEL_DIR/Audio8-TTS-Realistic-Air-codec-F32.gguf" \
  --tts --prompt "你好，这是一个语音合成测试。" \
  --out plain.wav
```

`--max-tokens` 对 Audio8 是**帧预算**（1..2048，默认 128）；每帧 2048 个采样
（约 46 ms），因此 128 帧约 5.9 秒。`--temperature` 默认 `0.8`，`0` 为 greedy；
`--seed` 默认 `42`。`--compute` 可选 `cpu` / `auto` / `vulkan`。

## 3. 声音克隆（CLI）

```bash
cargo run --release --bin rust-model-inference -- \
  --model "$MODEL_DIR/Audio8-TTS-Realistic-Air-BF16.gguf" \
  --mmproj "$MODEL_DIR/Audio8-TTS-Realistic-Air-codec-F32.gguf" \
  --tts --prompt "再见。" \
  --ref-audio plain.wav --ref-text "你好，这是一个语音合成测试。" \
  --out clone.wav
```

参考 WAV 自动 mix-down 到单声道并重采样到 44.1 kHz；`--ref-audio` 必须与
非空 `--ref-text` 同时给出。

## 4. HTTP `/v1/audio/speech`

启动服务时 `--tts` 的模型/codec 对即为该端点后端：

```bash
{ "model": "Audio8-TTS-Realistic-Air",
  "input": "你好。",
  "response_format": "wav",
  "voice": "file:///data/ref.wav",
  "reference_text": "参考音频的转写",
  "speed": 1.0 }
```

- `response_format`：`wav`（默认）或 `pcm`。
- `voice` 与 `reference_text` 必须同时给出才是克隆；`voice` 接受
  `file://path`（≤16 MiB 的常规文件）或 `data:audio/wav;base64,...`。
- `speed` 只支持 `1.0`。同一时刻只允许一个生成请求（忙时返回 429）。

## 5. 作为多模态后处理（Omni → TTS）

带媒体的多模态请求可以额外指定 TTS 模型，把回复文本再合成为 WAV：

```bash
cargo run --release --bin rust-model-inference -- \
  --model omni.gguf --mmproj omni-mmproj.gguf --image frame.png \
  --prompt "描述这张图" --out reply.wav \
  --tts-model "$MODEL_DIR/Audio8-TTS-Realistic-Air-BF16.gguf" \
  --tts-mmproj "$MODEL_DIR/Audio8-TTS-Realistic-Air-codec-F32.gguf"
```

该路径要求 `--tts-model`/`--tts-mmproj` 成对出现，且请求本身带
`--image`/`--video`/`--audio` 或 `--mmproj`；未显式给 `--temperature` 时
Omni 回复走 greedy，TTS 阶段保留音频模型的默认温度。

## 6. 选项速查

| 选项 | 用途 | 默认 |
|---|---|---|
| `--prompt` | 合成文本 | 必填 |
| `--out` | 输出 WAV 路径（已存在则报错） | 必填 |
| `--mmproj` | codec GGUF（`arktts_codec`） | 必填 |
| `--ref-audio` / `--ref-text` | 参考音色 + 转写（声音克隆） | 成对出现 |
| `--max-tokens` | 帧预算，1..2048 | `128` |
| `--temperature` | 采样温度，`0` = greedy | `0.8` |
| `--top-k` / `--top-p` | top-k / nucleus | `50` / `0.95` |
| `--seed` | 随机数种子 | `42` |
| `--threads` | 线程数 | 物理核数 |
| `--compute` | `cpu` / `auto` / `vulkan` | `cpu` |

## 7. 已确认的限制 / 边界

| 范围 | 行为 |
|---|---|
| 主模型/codec 架构不匹配或 `bundle_id` 不同 | 加载前报错 |
| `--max-tokens` > 2048 | 加载前报错 |
| `--voice` / `--speed` / `--pronunciations` | 加载前报错（PiVo 专属） |
| `--rerank` / `--clm-head` / `--laya-request` / `--tts-model` 与 `--tts` 同用 | 加载前报错（会被静默丢弃） |
| `--edit` / `--language` 以外的 Qwen3-TTS 专属项 | 加载前报错 |
| `--compute vulkan` 但设备缺少所需扩展/内存 | 严格模式显式失败；`auto` 回退 CPU |
| 自由 greedy 码流 | 精度/后端可能分叉；固定历史对照通过不代表主观音质证明 |

## 8. 相关源码索引

- `src/models/arktts/` — 主模型、codec、设备图与契约
- `src/app/tts/mod.rs` — `--tts` 分派、`arktts_sampling`、CLI 入口
- `src/app/server/audio_speech.rs` — `/v1/audio/speech` 后端
- `src/app/text/tts_bridge.rs` — Omni → TTS 后处理
- `tools/converter/arktts/` — 转换器与自检
- `tools/oracle/arktts/` — 对照脚本、shader 与验证记录

## 9. 验证与实测记录

### Verification

On 2026-11-11, both an Apple M3 Max (ARM64) and an AMD EPYC 9334 / RADV NAVI31 host
(Linux x86_64) ran all nine formats across CPU, Auto and strict Vulkan with four inference threads.
The held-out suite compared 1053 fixed-history checkpoints against independent gguf-py
dequantization and the unmodified official Python model. Every format/backend passed its frozen
precision profile; Auto and strict Vulkan recorded resident generation, encode and decode graphs,
non-linear device operators and actual submissions with zero host-linear fallback. The real-entry suite
also passed CLI plain/clone and HTTP WAV/PCM plain/clone for all 27 combinations, with HTTP bytes
equal to the corresponding CLI output.

The numerical gates are tolerance based. F32/BF16 use relative RMSE `1e-4`, normalized max error
`5e-5`, logits max error `2e-3`, waveform max error `2e-4` and waveform RMSE `2e-5`. F16 uses
`0.01 / 0.01 / 0.25 / 0.001 / 0.0001`; block quantized formats use `0.2 / 0.15 / 5 / 0.006 /
0.001`. Lossy floating point and quantized paths are not expected to be bitwise equal.

Run the focused checks from the repository root:

```sh
MODEL_DIR=/Users/gouzi/Documents/git/rust-model-inference/models/Audio8-TTS-Realistic-Air
cargo test --locked --profile release-fast --features vulkan,parity-trace --lib arktts
.venv/bin/python -m unittest tools.oracle.arktts.test_same_weight \
  tools.oracle.arktts.test_compare tools.converter.arktts.test_convert_arktts
```

The [complete matrix commands](../../tools/oracle/arktts/README.md#完整矩阵复现) include conversion,
the same-weight Oracle, fixed-history traces, free-running greedy, projections, and CLI/HTTP.
Current evidence is kept outside Git under `MODEL_DIR/device-20261111-final-macos/`,
`MODEL_DIR/entries-device-final-macos/` and the corresponding Linux archive in
`MODEL_DIR/device-20261111-remote/`. The corrected Q4_0 pair uses `MODEL_DIR/multiq-device/q4_0/`;
Q4_1 uses `MODEL_DIR/multiq-reviewed/q4_1/`. Weights are intentionally not in Git.
`tools/oracle/arktts/performance.json` separates request-level observations from phase timings
that exclude loading and trace I/O. All timings use `release-fast`, four threads and four frames.
A release throughput benchmark remains separate work.

### Resident-graph same-host observations

Same GGUF and prompts, three four-frame generation cases, three fixed decode frames and 6145 encode samples. No parity trace I/O; Rust phases include graph setup and static uploads. CPU code is unchanged by the final GPU submission bound and retains this round's previous CPU evidence. Same-host Oracle CPU timings reuse the explicitly matched no-trace phase observations from earlier on the same date, except fresh Q4_0/Q4_1 fixtures where available. Resources were shared; these are observations, not release-throughput benchmarks.

#### Apple M3 Max

Generation seconds (median of three texts, each four frames):

| Format | CPU | Auto | Vulkan | Same-weight Oracle CPU |
| --- | ---: | ---: | ---: | ---: |
| F32 | 3.178 | 2.861 | 1.477 | 0.427 |
| BF16 | 1.064 | 1.037 | 1.001 | 0.623 |
| F16 | 0.419 | 0.967 | 1.418 | 1.004 |
| Q8_0 | 0.216 | 0.752 | 0.901 | 1.192 |
| Q4_0 | 0.843 | 0.658 | 0.728 | 0.586 |
| Q4_1 | 0.224 | 0.657 | 0.700 | 0.549 |
| Q4_K | 0.833 | 0.750 | 0.772 | 0.457 |
| Q5_K | 0.831 | 0.761 | 0.762 | 0.456 |
| Q6_K | 0.847 | 0.831 | 0.962 | 0.453 |

Codec phase times are recorded in `performance.json`. Projection setup/uploads and short sequences
can dominate GPU time; attention, convolution and other numerical operators no longer fall back to CPU.
The reference here is the official CPU implementation with independent same-weight dequantization/QDQ.

#### AMD EPYC 9334 / RADV NAVI31

Generation seconds (median of three texts, each four frames):

| Format | CPU | Auto | Vulkan | Same-weight Oracle CPU |
| --- | ---: | ---: | ---: | ---: |
| F32 | 0.638 | 2.475 | 2.504 | 7.077 |
| BF16 | 0.426 | 1.683 | 1.753 | 7.145 |
| F16 | 0.544 | 2.458 | 2.450 | 7.007 |
| Q8_0 | 0.338 | 1.305 | 1.367 | 7.227 |
| Q4_0 | 0.432 | 1.362 | 1.368 | 6.936 |
| Q4_1 | 0.367 | 1.370 | 1.378 | 7.201 |
| Q4_K | 0.374 | 1.645 | 1.725 | 6.885 |
| Q5_K | 0.359 | 1.714 | 1.752 | 7.324 |
| Q6_K | 0.322 | 1.877 | 1.869 | 7.034 |

Codec phase times are recorded in `performance.json`. Projection setup/uploads and short sequences
can dominate GPU time; attention, convolution and other numerical operators no longer fall back to CPU.
The reference here is the official CPU implementation with independent same-weight dequantization/QDQ.


### Historical projection-only observations

The following tables preserve the `c4b07899e` implementation and do not describe the current graph.

Apple M3 Max generation phase (seconds, median over the three four-frame texts):

| Format | CPU | Auto | Vulkan | Same-weight Oracle CPU |
| --- | ---: | ---: | ---: | ---: |
| F32 | 2.861 | 3.490 | 3.256 | 0.427 |
| BF16 | 1.403 | 1.943 | 2.830 | 0.623 |
| F16 | 0.428 | 0.545 | 0.911 | 1.004 |
| Q8_0 | 0.179 | 0.421 | 0.792 | 1.192 |
| Q4_0 | 0.808 | 0.453 | 0.743 | 0.504 |
| Q4_1 | 0.174 | 0.283 | 0.729 | 0.549 |
| Q4_K | 0.999 | 1.543 | 2.093 | 0.457 |
| Q5_K | 1.023 | 1.547 | 2.091 | 0.456 |
| Q6_K | 1.087 | 1.547 | 2.102 | 0.453 |

These are single-pass observations, not isolated throughput trials. Generation excludes model loading
and trace I/O but includes Rust executor setup/device uploads. The Oracle uses the same GGUF
weights and activation-QDQ contract on CPU; its F16 reduction accumulates more widely.
The JSON also records matched fixed-code decode and reference encode phases. Per-projection
synchronization and host attention/codec work can make this hybrid Vulkan path slower than CPU.
Resources were not isolated; some Oracle timing overlapped compilation.

#### Historical Linux same-host observations

AMD EPYC 9334, Linux 6.8.0-79-generic x86_64, AMD Radeon Graphics (RADV NAVI31),
four inference threads, container CPU quota 16 and memory limit 55 GiB. The host was shared
with other jobs; these are single observations during validation, not an isolated benchmark.
The phase boundaries, GGUF weights and inputs match the CPU/Auto/Vulkan/Oracle runs on this host.

| Format | CPU | Auto | Vulkan | Same-weight Oracle CPU |
| --- | ---: | ---: | ---: | ---: |
| F32 | 0.531 | 3.612 | 4.555 | 7.077 |
| BF16 | 0.482 | 3.118 | 4.822 | 7.145 |
| F16 | 0.611 | 3.920 | 4.807 | 7.007 |
| Q8_0 | 0.375 | 1.597 | 2.566 | 7.227 |
| Q4_0 | 0.571 | 2.160 | 2.277 | 7.290 |
| Q4_1 | 0.329 | 2.128 | 2.444 | 7.201 |
| Q4_K | 0.329 | 4.684 | 3.170 | 6.885 |
| Q5_K | 0.327 | 2.404 | 3.391 | 7.324 |
| Q6_K | 0.301 | 2.891 | 3.364 | 7.034 |

Times are seconds for the median of three four-frame generation cases. `performance.json`
also records three-frame codec decode and 6145-sample codec encode for every format/backend.
Rust generation includes executor setup and weight uploads; the same-weight CPU Oracle
uses independent dequantization and activation QDQ. The observed GPU path is slower on these
short cases: dense calls synchronize through host buffers and attention, convolution,
norm/RoPE, codebooks and sampling remain on CPU. No speedup or full-release claim is made.
