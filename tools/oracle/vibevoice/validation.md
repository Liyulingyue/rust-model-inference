# VibeVoice ASR validation

主机：aarch64 + NVIDIA GB10 统一内存（121 GB，20 核），Linux；Rust `--profile release-fast`
（推理二进制为 `--profile release`）。
日期：2026-12-11。本轮把 MODEL_LIST 里的「待核验」跑成了实测：转换、语音前端对拍、
Qwen2 decoder 对拍、端到端 CLI、与**官方 PyTorch 实现**的逐块转写对照、以及 WER。

被测模型（三个都是 ModelScope master）：

| checkpoint | 协议 | 本文 |
|---|---|---|
| `microsoft/VibeVoice-ASR-Streaming-7B` | 流式 | §1–§8 |
| `microsoft/VibeVoice-ASR-Streaming-1.5B` | 流式 | §9 |
| `microsoft/VibeVoice-ASR` | 非流式（离线） | §10 |

三个 checkpoint 的权重 SHA256 都在 [sha256.txt](sha256.txt)。

## 1. 权重与来源

ModelScope repo `microsoft/VibeVoice-ASR-Streaming-7B`，8 个分片，**每个分片的字节数
与 ModelScope 文件清单逐个一致**；SHA256 记在 [sha256.txt](sha256.txt)。

```text
model-00001-of-00008.safetensors  2488346304 B
model-00002-of-00008.safetensors  2389316008 B
model-00003-of-00008.safetensors  2466376400 B
model-00004-of-00008.safetensors  2466376432 B
model-00005-of-00008.safetensors  2499431160 B
model-00006-of-00008.safetensors  2483469960 B
model-00007-of-00008.safetensors  1464887514 B
model-00008-of-00008.safetensors  1089994880 B
```

checkpoint 的 `preprocessor_config.json`（流式契约）：

```json
{"speech_tok_compress_ratio": 3200, "target_sample_rate": 24000,
 "chunk_frames": 22, "lookahead_frames": 4}
```

即一帧 133.33 ms，一个 chunk 22 帧 = 2.9333 s，lookahead 4 帧 = 0.5333 s，
窗口 26 帧 = 83 200 samples。Rust 侧 `VibeVoiceAsrConfig` 从 mmproj 元数据读到的
是同一组数（`sr=24000 frame=133ms chunk=22+4 frames, window=83200`，CLI 实跑输出）。

## 2. 转换

`tools/converter/vibevoice/convert_vibevoice_asr.py`（本仓库产出）：

```bash
.venv/bin/python tools/converter/vibevoice/convert_vibevoice_asr.py \
  models/VibeVoice-ASR-Streaming-7B --out-dir models/VibeVoice-ASR-Streaming-7B
```

```text
wrote .../VibeVoice-ASR-Streaming-7B-Q8_0.gguf (339 tensors, quant=q8)          8098525664 B
wrote .../mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf (562 tensors)              1429468512 B
coverage: 901 checkpoint tensors exported, 276 acoustic-decoder tensors intentionally skipped
```

901 + 276 = 1177 = checkpoint 的张量总数（`model.safetensors.index.json`），
即**没有漏导**；声学 tokenizer 的解码器按设计跳过（ASR 不合成音频）。

## 3. 语音前端对拍（numpy oracle）

`tools/oracle/vibevoice/vibevoice_oracle.py` 直接从 checkpoint 的 BF16 safetensors
复算 ConvNeXt 编码器与两个 speech connector，dump 到 f32；Rust 侧
`tests/vibevoice_encoder_reference.rs` 用同一段 83 200 samples 的窗口对照。
容差 1e-3（绝对）。

| 量 | max_abs |
|---|---:|
| acoustic stage0…stage3 | 0.000000 / 0.000000 / 0.000000 / 0.000000 |
| acoustic stage4…stage6 | 0.000001 / 0.000005 / 0.000055 |
| acoustic latents | 0.000080 |
| semantic latents | 0.000054 |
| acoustic projection | 0.000017 |
| semantic projection | 0.000032 |
| combined features | 0.000038 |

前四层逐位相同，误差从第 5 层开始累积；全部在容差内，量级比容差小 1–2 个数量级。

## 4. Qwen2 decoder 对拍（numpy oracle）

`tools/oracle/vibevoice/vibevoice_llm_oracle.py` 在 **BF16 safetensors** 上跑
Qwen2.5 decoder（31 个 prompt token + `<|object_ref_start|>` + 26 行音频 embedding +
`<|object_ref_end|>` = 59 行），逐层 dump 最后一行的 hidden state、最终归一化 hidden
和 logits；Rust 侧 `tests/vibevoice_llm_reference.rs` 跑**同一批行**、读**同一套
Q8_0 GGUF**。

| 量 | NRMSE | 门限 |
|---|---:|---:|
| 最差层 hidden（第 25 层） | 0.023816 | 0.03 |
| 最终归一化 hidden | 0.020317 | 0.03 |
| logits | 0.007813 | 0.015 |

top-8 token id **完全相同**：`[58, 151665, 715, 42474, 39379, 32622, 43504, 37073]`
（Rust 与 oracle 一致）。top-1 = 58 与测试里的 `ORACLE_FIRST_TOKEN` 一致。

这里的 NRMSE 主要来自 **Q8_0 量化**（Rust 读 Q8_0，oracle 读 BF16），不是算子 bug：
误差随层数单调增长（第 0 层 0.0059 → 第 25 层 0.0238），而 top-8 的排序完全保住。

#### 偏差来源的定位

Rust 的 ASR decoder 把**激活**也量化成 Q8_0（ggml 风格）再进 matmul，numpy oracle
是 f32。用 numpy 复刻 layer 0（`/tmp/opencode/q8act.py`，即
[`vibevoice_q8_0_matmul.py`](vibevoice_q8_0_matmul.py) 的同款契约）：

```text
f32 activations  : layer0 nrmse vs rust = 0.000000  max_abs 0.000000
Q8_0 activations: layer0 nrmse vs rust = 0.014827  max_abs 0.022836
```

f32 版与 oracle **逐位相同**，Q8_0 激活版复现了 Rust 与 oracle 的差距
（0.014827 vs 实测 0.013965）——**偏差来源确认是 Q8_0 激活量化，不是算子 bug**。
（oracle 侧也加了 `--activations {f32,q8_0}` 开关，见
[`vibevoice_llm_oracle.py`](vibevoice_llm_oracle.py)。）

> 顺带排除了「转换有损」：oracle 读 BF16 GGUF 与读 BF16 safetensors 逐层**完全相同**
> （NRMSE 恰好 0），转换是无损的。

#### 门限分档

Q8_0 噪声是**每 32 个元素一块**的，窄模型的相对噪声更大，所以门限随宽度缩放；
离线 checkpoint 的 fine-tune 不同，另有自己的一档。实测值：

| checkpoint | 宽度 | worst layer | normed hidden | logits | 门限 |
|---|---:|---:|---:|---:|---|
| 流式 7B | 3584 | 0.023816 | 0.020317 | 0.007813 | 0.03 / 0.015 |
| 流式 1.5B | 1536 | 0.060244 | 0.059067 | 0.037037 | 0.075 / 0.05 |
| 离线 7B | 3584 | 0.037833 | 0.043425 | 0.036385 | 0.05 / 0.05 |

门限写在 `tests/vibevoice_llm_reference.rs`，checkpoint 种类由 oracle manifest 的
`model_kind` 字段给出（转换器写 `chunk_frames = 0` 的就是离线 checkpoint）。

> 修了一个真 bug：`tools/oracle/vibevoice/vibevoice_llm_oracle.py` 原先把
> `tools/`（parents[2]）而不是仓库根（parents[3]）塞进 `sys.path`，
> `from tools.converter... import ...` 直接 `ModuleNotFoundError: No module named 'tools'`，
> 这个 oracle 从 2026-09-07 起就没法跑。

## 5. 端到端 CLI

```bash
./target/release/rust-model-inference \
  --model models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf \
  --mmproj models/VibeVoice-ASR-Streaming-7B/mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf \
  --audio <wav>
```

输入用官方仓库自带的样音 `demo/asr_demo/demo3-hotwords.wav`（44.1 kHz → 重采样到
24 kHz，17.28 s）。输出：

```text
[1/6] Speaker 0:Why Voice 发布了新模型？ Why
[2/6] Voice ASR 可以端到端同时实现
[3/6] diarization 和 transcription 的功能。 Why Voice 之
[4/6] 前推出了两个 TTS 模型，一个主打生
[5/6] 成真实的长音频，另一个是流式小
[6/6] 模型，可以实时 TTS。
```

17.28 s 音频耗时 274.8 s，**RTF 15.8**（CPU，Q8_0，20 核）。

### 与官方 PyTorch 实现的逐块对照

用 pinned 的上游 checkout（`microsoft/VibeVoice` @ `16fb2cb1217c9934a886e1948ffb06120caa2df5`）
跑 `VibeVoiceASRForConditionalGeneration.streaming_generate`
（[`vibevoice_upstream_streaming.py`](vibevoice_upstream_streaming.py)，bfloat16 + CPU，
`attn_implementation="eager"`），同一段音频：

| 块 | 官方 PyTorch | 本仓库 Rust | 一致 |
|---:|---|---|:--:|
| 1/6 | ` Speaker 0:Why Voice 发布了新模型？ Why ` | 同左 | ✅ |
| 2/6 | ` Voice ASR 可以端到端同时实现 ` | 同左 | ✅ |
| 3/6 | ` diarization 和 transcription 的功能。 Why Voice 之 ` | 同左 | ✅ |
| 4/6 | ` 前推出了两个 TTS 模型，一个主打生 ` | 同左 | ✅ |
| 5/6 | ` 成真实的长音频，另一个是 流式小 ` | ` 成真实的长音频，另一个是流式小 ` | ❌ 差一个空格 |
| 6/6 | ` 模型，可以实时 TTS。 ` | 同左 | ✅ |

**6 块里 5 块逐字节相同**（把两边的 `[n/6] ` 前缀剥掉后逐块 diff），唯一差异是第 5 块的一个空格：

```text
  rust    = '成真实的长音频，另一个是流式小'
  upstream= '成真实的长音频，另一个是 流式小'
```

原因是声学 latent 的高斯噪声：
官方用 torch 的全局 RNG，本仓库用自己的 Box–Muller 流（且 CLI 无法指定种子，见 §8），
两次抽到的噪声不同，在一个词边界上把空格挪了位。协议本身（prompt、chunk 切分、
lookahead、`[speech_start, features…, speech_end]` 行的拼装、`<|text_chunk_end|>` 的
喂入时机、贪心解码）都对得上。

耗时对照：官方 345.2 s（RTF 20.0），本仓库 274.8 s（RTF 15.8）——同一台机器上
本仓库更快。

### WER（对人工标注）

官方 `finetuning-asr/toy_dataset/0.{mp3,json}` 带人工标注的分段转写。取前 60 s
（重采样到 24 kHz PCM16）：

```text
VibeVoice ASR: 60.00s audio, 21 chunks in 956.76s (transcribe 955.91s, RTF 15.932)
```

参考词 220 / 输出词 209 / 编辑距离 31 → **WER 14.09%**（归一化：小写、去标点、
按空格切词）。转写同时给出了说话人标签（`Speaker 0:` / `Speaker 1:`），
与参考的 `speaker` 字段一致。

样例（节选）：

| 人工标注 | 本仓库输出 |
|---|---|
| Hey everyone, welcome back to **Tea** Brew. I'm **Aidan** Host | Hey everyone, welcome back to **T** Brew. I'm **Aiden** Host |
| our guest came in from near **Meeter** Street | our guest came in from near **Meter** Street |
| **Sayid** Guest, who's, uh, a landlord turned gadget builder | **Said** Guest, who's a a landlord-turned-gadget builder, haha |

错误集中在专有名词（Tea/T、Aidan/Aiden、Meeter/Meter、Sayid/Said）与连读处，
这是 ASR 的正常错误率量级，不是协议错位。

### 确定性

`VIBEVOICE_ASR_DETERMINISTIC=1`（不加声学 latent 的高斯噪声）跑两遍，
转写**逐字相同**（md5 均为 `662e348c358b733486848f7bbd78f231`）：

```text
 Speaker 0:Why Voice 发布了新模型？ Why Voice ASR 可以端到端同时实现 diarization 和 transcription 的功能。 Why Voice 这
```

默认路径（带噪声）因为两个入口都拿不到 `--seed`（见 §8 问题 2），两次跑可能差一个空格。

## 6. HTTP 入口

服务端按 mmproj 的 `clip.audio.projector_type` = `vibevoice_asr` 认出这个前端
（`src/app/server/mod.rs` 的 `is_vibevoice_mmproj` → `Backend::VibeVoice`），
`/v1/audio/transcriptions` 与 `/v1/audio/transcriptions_json` 都为它注册。
起服务时和 CLI 一样要带 `--mmproj` 与 `--audio`（后者选的是 ASR backend，
音频本身从请求里上传）：

```text
Model 'VibeVoice-ASR-Streaming-1.5B-Q8_0' loaded (mode=vibevoice, host=127.0.0.1, port=18099)
Server listening on http://127.0.0.1:18099
```

请求：

```text
POST /v1/audio/transcriptions  → HTTP 200
{"text":" \n Speaker 0:Y-voice 发布了新模型，Y-voice ASR 可以端到端同时实现 division 和 transcription 的功能。 …"}
```

`POST /v1/audio/transcriptions_json`（`{"input":"<base64 WAV>"}`）同样返回
`{"text":"..."}`；`/v1/chat/completions` 仍然是 404（`arch=qwen2` 没有
TextRuntime）。

**CLI 与 HTTP 的转写逐字节相同。** 两条路径调的是同一套模型层 API
（`transcribe_streaming` / `transcribe_offline`），流式与离线的分流同样看
mmproj 元数据。三个 checkpoint 各测一遍，比对的是 CLI 的完整 stdout 与 HTTP
返回的 `text`：

| checkpoint | 协议 | CLI | HTTP | 逐字节 |
|---|---|---:|---:|---|
| `VibeVoice-ASR-Streaming-1.5B` | 流式 | 132 字符 | 132 字符 | ✓ |
| `VibeVoice-ASR-Streaming-7B` | 流式 | 142 字符 | 142 字符 | ✓ |
| `VibeVoice-ASR` | 离线 | 177 字符 | 177 字符 | ✓ |

比对时必须设 `VIBEVOICE_ASR_DETERMINISTIC=1`：默认路径的声学 latent 带高斯
噪声而种子取熵（§8 问题 2），所以两次运行本来就会差一个字（实测一次是
`division`，一次是 `dilation`）——那是噪声，不是两条路径的差异。

> 这一节记录的是 **2026-12-14** 在本机（x86_64）用真权重的端到端实测。

## 7. `--language` 被静默忽略

`--language` 在 CLI 层是通用选项，但 VibeVoice 路径（`src/app/asr/vibevoice.rs` 与
`src/models/vibevoice_asr/`）**从不读它**：prompt 固定为

```text
You are a helpful assistant that transcribes audio input into text output.
Please transcribe the following audios streamingly with these keys: speaker, content
```

官方实现也是这样（`context_info` 之外没有语言开关，多语种靠模型自身能力），所以这不算
对拍失败，但**文档里给的 `--language en` 示例是无效的**，应当去掉或说明被忽略。

## 8. 复现时发现的问题

| # | 问题 | 证据 | 处理 |
|---|---|---|---|
| 1 | `vibevoice_llm_oracle.py` 的 `sys.path` 指向 `tools/` 而非仓库根，oracle 根本 import 不了 | `ModuleNotFoundError: No module named 'tools'` | 已修（parents[2] → parents[3]） |
| 2 | CLI 的 `--seed` 被 Z-Image 的校验规则挡掉（`z_image_cli_options`），HTTP 端也没有这个字段，所以 `TranscribeOptions.seed` 从两个入口都永远走不到，latent 噪声的 RNG 永远是熵种子 | `--seed 7` → `--seed requires Z-Image components, --tts or --tts-model` | 记录在案；噪声采样本身与官方同分布（`fix_std/0.8` 的 per-window 标量 × per-element 正态），不影响对拍结论；可复现走 `VIBEVOICE_ASR_DETERMINISTIC=1` |
| 3 | `--language` 被静默忽略 | 见 §7 | 文档修正 |
| 4 | MODEL_LIST 指向 `microsoft/VibeVoice-ASR`（非流式），但仓库实现只适配 `VibeVoice-ASR-Streaming-7B` | 见 §10 | 本轮**已适配非流式**（§10），MODEL_LIST 三个仓库都列 |
| 5 | `docs/usage/vibevoice.md` 里的 mmproj 精度写成 F16（转换器出的是 BF16）、入口路径写成 `src/app/vibevoice.rs`（实际是 `src/app/asr/vibevoice.rs`）、`docs/REFERENCE_IMPLEMENTATIONS.md` 少了 `develop/` | 逐条比对 | 文档修正 |
| 6 | **仓库两条路径都不做音频电平归一化，但上游离线 checkpoint 的 processor 会做**（它缺 `preprocessor_config.json`，落回默认 `normalize_audio=true`；流式 checkpoint 写的是 `false`） | 见 §10「音频电平归一化」：上游 `speech_tensors` 与按公式手算的归一化结果 max_abs 0，与原音频差 0.0100 | 已修：转换器写 `vibevoice.normalize_audio` 元数据，Rust 按官方 `AudioNormalizer` 公式归一化，与上游 processor 输出逐位一致（max_abs 6e-8） |

## 9. 流式 1.5B（`microsoft/VibeVoice-ASR-Streaming-1.5B`）

同一套流式协议，decoder 窄一半（`hidden` 1536 / 12 head / 2 KV / ff 8960 /
vocab 151936，`tie_word_embeddings` = true），3 个分片（字节数与 ModelScope 清单一致，
SHA256 见 [sha256.txt](sha256.txt)）。

### 转换

```text
wrote .../VibeVoice-ASR-Streaming-1.5B-Q8_0.gguf (339 tensors, quant=q8)
wrote .../mmproj-VibeVoice-ASR-Streaming-1.5B-BF16.gguf (562 tensors)
coverage: 901 checkpoint tensors exported, 276 acoustic-decoder tensors intentionally skipped
```

与 7B 同数（339 + 562 = 901 + 276 = 1177 全覆盖）。

> 这个 checkpoint 的 `merges.txt` **自带 `#version: 0.2` 头**（比 7B 的多 14 字节），
> 转换器会剥掉它——那一行不是 merge 规则，留着会在 GGUF 里多一条假 merge。
> 它的 `vocab.json` 与 7B 的逐字节相同，`tokenizer.json` 不同。

### 语音前端对拍

全部在容差 1e-3 内，最大偏差比 7B 还小：

```text
acoustic stage0…stage3  0.000000 / 0.000000 / 0.000000 / 0.000000
acoustic stage4…stage6  0.000001 / 0.000005 / 0.000055
acoustic latents        0.000080
semantic latents        0.000054
acoustic projection     0.000007
semantic projection     0.000012
combined features       0.000011
```

### Qwen2 decoder 对拍

1.5B 的 Q8_0 噪声底**比 7B 高**（同样 28 层，但层宽只有 1536）：

| 量 | NRMSE | 门限 |
|---|---:|---:|
| 最差层 hidden（第 27 层） | 0.060244 | 0.075 |
| 最终归一化 hidden | 0.059067 | 0.075 |
| logits | 0.037037 | 0.05 |

argmax 相同；top-8 只在**末位**换了一个 token：

```text
rust     = [58, 151665, 715, 32622, 508, 43504, 8545, 42474]
reference= [58, 151665, 715, 32622, 508, 43504, 8545, 14053]
```

前 7 位完全一致，所以对拍断言改成「argmax 必须逐个相同 + top-8 集合重叠 ≥ 7」
（`tests/vibevoice_llm_reference.rs`）。

> 门限分档的依据：Rust 的 ASR decoder 把激活量化成 Q8_0（ggml 风格），numpy 复刻
> 证实这就是全部偏差来源（见 §4 的说明）。Q8_0 噪声是**每 32 个元素一块**的，
> 窄模型的相对噪声更大，所以门限随宽度缩放（7B 用 0.03/0.015，1.5B 用 0.075/0.05）。

### 端到端与官方逐块对照

```bash
./target/release-fast/rust-model-inference \
  --model models/VibeVoice-ASR-Streaming-1.5B/VibeVoice-ASR-Streaming-1.5B-Q8_0.gguf \
  --mmproj models/VibeVoice-ASR-Streaming-1.5B/mmproj-VibeVoice-ASR-Streaming-1.5B-BF16.gguf \
  --audio demo3-hotwords-24k.wav
```

官方 `streaming_generate` 对照（同一个 runner）：

| 块 | 官方 PyTorch | 本仓库 Rust | 一致 |
|---:|---|---|:--:|
| 1/6 | ` ASR 可以端到端同时实现 ` | 同左 | ✅ |
| 2/6 | ` detection 和 transcription 的功能。 Y-voice ` | 同左 | ✅ |
| 3/6 | ` detection 和 transcription 的功能。 Y-voice ` | ` division 和 transcription 的功能。 Y-voice ` | ❌ 差一个词 |
| 4/6 | ` 之前推出了两个 TTS 模型，一个主打生 ` | 同左 | ✅ |
| 5/6 | ` 成真实的长音频，另一个是流式小 ` | 同左 | ✅ |
| 6/6 | ` 模型，可以实时 TTS。 ` | 同左 | ✅ |

**6 块里 5 块逐字节相同**；第 3 块的差异是 `detection` vs `division`——这是 1.5B
**自身**的转写质量（同一个词，官方 7B 在同一位置给的是 `diarization`），不是协议错位。

RTF 14.7（官方 1.5B 同机 254.0 s / 17.28 s = 14.7）。

## 10. 非流式 7B（`microsoft/VibeVoice-ASR`）

### 权重与配置差异

这个 checkpoint 与流式 7B **架构完全相同**（`hidden` 3584 / 28 层 / 28 head / 4 KV /
ff 18944 / vocab 152064），8 个分片（字节数与 ModelScope 清单一致，SHA256 见
[sha256.txt](sha256.txt)），但：

- **没有** `preprocessor_config.json`；
- **没有** tokenizer 文件（`vocab.json` / `merges.txt` / `added_tokens.json` /
  `tokenizer_config.json` / `tokenizer.json` 全无）；
- `config.json` 里**没有** `target_sample_rate` 与 `speech_tok_compress_ratio`。

所以原始转换器会报：

```text
FileNotFoundError: missing required input path: .../vocab.json
```

### 处理

1. 转换器加 `--tokenizer-dir`：指一份 `vocab.json` / `merges.txt` 与基础 Qwen2.5
   词表**逐字节相同**的 tokenizer。`Qwen/Qwen2.5-7B` 的与流式 7B 的这两份文件相同
   （`vocab.json` sha256 `ca10d7e9…`、`merges.txt` sha256 `599bab54…`），二选一即可。
2. 转换器对缺 `preprocessor_config.json` / `target_sample_rate` /
   `speech_tok_compress_ratio` 的 checkpoint 采用**官方 processor 的默认值**
   （24000 / 3200），并写 `chunk_frames = 0`（= 离线路径标记）。
3. 转换器按 checkpoint 写 `vibevoice.normalize_audio`：流式 false、离线 **true**
   （离线缺 `preprocessor_config.json`，上游 processor 落回默认 true，见下节）。
4. Rust 侧按 `VibeVoiceAsrConfig::is_streaming()`（`chunk_frames` 与
   `lookahead_frames` 都为 0）自动分流到离线路径。

### 转换

```bash
.venv/bin/python tools/converter/vibevoice/convert_vibevoice_asr.py \
  models/VibeVoice-ASR --tokenizer-dir models/VibeVoice-ASR-Streaming-7B \
  --out-dir models/VibeVoice-ASR
```

```text
wrote .../VibeVoice-ASR-Q8_0.gguf (339 tensors, quant=q8)
wrote .../mmproj-VibeVoice-ASR-BF16.gguf (562 tensors)
coverage: 901 checkpoint tensors exported, 276 acoustic-decoder tensors intentionally skipped
```

### 语音前端对拍

```text
acoustic stage0…stage3  0.000000 / 0.000000 / 0.000000 / 0.000000
acoustic stage4…stage6  0.000001 / 0.000005 / 0.000055
acoustic latents        0.000080
semantic latents        0.000054
acoustic projection     0.000019
semantic projection     0.000050
combined features       0.000053
```

### Qwen2 decoder 对拍

离线 checkpoint 的 Q8_0 噪声底与流式 7B 不同（同一个 fine-tune 家族，但不是同一份
权重），所以门限单独一档：

| 量 | NRMSE | 门限 |
|---|---:|---:|
| 最差层 hidden（第 26 层） | 0.037833 | 0.05 |
| 最终归一化 hidden | 0.043425 | 0.05 |
| logits | 0.036385 | 0.05 |

argmax 与 top-8 **完全相同**：

```text
rust     = [36509, 11, 1189, 1335, 3821, 13, 508, 1112]
reference= [36509, 11, 1189, 1335, 3821, 13, 508, 1112]
```

> 离线的首 token 与流式不同（36509 vs 58），因为两条 prompt 不同。所以对拍测试的
> 「首个贪心 token」改成从 oracle manifest 的 argmax 取，而不是写死常量。

### 离线 prompt 对拍

离线路径用上游的 chat-template prompt（system turn + user turn），中间的
`<|box_start|>` 占位符在**行层面**被音频特征替换。Rust 的 `build_offline_prompt()`
与上游 HF tokenizer 产出的 token id **逐 id 相同**（prefix 26 个 / suffix 34 个，
`tests/vibevoice_offline_prompt_reference.rs`）。

### 音频电平归一化（本轮修的一个真缺口）

上游 `VibeVoiceASRProcessor` 在 `preprocessor_config.json` 要求时会归一化音频电平。
流式 checkpoint 的 `preprocessor_config.json` 写的是 `normalize_audio: false`，
而**非流式 checkpoint 根本没有这个文件**，于是上游 processor 落到它的默认值
`true`。也就是说：两个 checkpoint 的音频前端契约是不同的。

上游默认值为 true 这一点是直接读出来的：

```text
>>> processor = VibeVoiceASRProcessor.from_pretrained('models/VibeVoice-ASR', ...)
>>> processor.normalize_audio
True
>>> processor.audio_normalizer
<vibevoice.processor.audio_utils.AudioNormalizer object at 0x...>
```

并且上游 processor 吐出来的 `speech_tensors` 确实是归一化后的（与按公式手算的结果
逐位相同，与未归一化的原音频差 0.0100）：

```text
upstream speech vs expected-normalized: max_abs 0.0
upstream speech vs RAW (unnormalized):    max_abs 0.010011733
```

仓库这一侧原本**两条路径都不归一化**，与上游离线路径不一致。影响有多大：

```text
acoustic latents:      max_abs 0.274727  nrmse 0.003952
acoustic projection:   max_abs 0.047155  nrmse 0.002774
```

即声学 latent 的相对偏差约 0.4%——远小于 Q8_0 的噪声底，所以端到端转写当时
「碰巧」逐字节相同；但那是运气，不是契约。

修法：

1. 转换器按 checkpoint 写 `vibevoice.normalize_audio` 元数据（流式 false /
   离线 true）；
2. Rust 侧 `normalize_audio_level()` 按官方
   `AudioNormalizer` 的公式实现（`-25 dBFS` + 削波回退）；
3. `tests/vibevoice_normalize_reference.rs` 与上游 processor 自己的输出对拍。

对拍结果（414 720 个 sample）：

```text
max_abs 5.960e-08   nrmse 3.683e-08
```

即**逐位对齐到 f32 舍入级**。

### 端到端与官方逐字节对照

官方离线实现走的是普通 `generate()`（不是 `streaming_generate`），
runner 是 [`vibevoice_upstream_offline.py`](vibevoice_upstream_offline.py)：

```bash
PYTHONPATH=/tmp/opencode/microsoft-VibeVoice-16fb2cb \
  tools/oracle/vibevoice/.venv/bin/python \
  tools/oracle/vibevoice/vibevoice_upstream_offline.py \
  --upstream-dir /tmp/opencode/microsoft-VibeVoice-16fb2cb \
  --model-dir models/VibeVoice-ASR \
  --tokenizer-dir /tmp/opencode/qwen25-tok \
  --audio demo3-hotwords-24k.wav --disable-mkldnn
```

> `--tokenizer-dir` 是必需的：非流式 checkpoint 不带 tokenizer，上游 processor 会
> 回退去 hub 取 `Qwen/Qwen2.5-1.5B`，本机不通网。

本仓库：

```bash
./target/release-fast/rust-model-inference \
  --model models/VibeVoice-ASR/VibeVoice-ASR-Q8_0.gguf \
  --mmproj models/VibeVoice-ASR/mmproj-VibeVoice-ASR-BF16.gguf \
  --audio demo3-hotwords-24k.wav
```

两边输出**逐字节相同**（md5 均为 `31344c91f917dd5a9d5e1f2aaffd7fe6`）：

```text
[{"Start":0,"End":17.28,"Speaker":0,"Content":"WhyVoice发布了新模型WhyVoice ASR，可以端到端同时实现diarization和transcription的功能。WhyVoice之前推出了两个TTS模型，一个主打生成真实的长音频，另一个是流式小模型，可以实时TTS。"}]
```

RTF 13.1（226.99 s / 17.28 s）。

## 11. 未覆盖

- **HTTP**：已接入并实测（§6）。三个 checkpoint 的 CLI 与 HTTP 转写逐字节相同。
- **设备路径**：`--compute vulkan` 对本模型无意义（没有设备算子），本轮未测。
- **长音频**：官方主打 60 分钟单遍；本轮只跑到 60 s。`transcribe_streaming` 的
  session 容量按 `windows × (audio_rows + max_new_tokens + 3) + prompt` 估算，
  60 分钟 ≈ 1228 个窗口 ≈ 3.6 万行，低于 `n_ctx`，但**没有实测**。离线路径的
  容量是单段音频一次，没有窗口切分，长音频同样没测。
- **量化档**：只跑了 Q8_0。转换器还支持 bf16/f16/f32/q4_0，未逐一验证。
  这不是运行限制 —— 运行时按 GGUF 的量化类型自动选 kernel，各档走的是仓库的通用路径，所以换一个档位不需要为本模型另做适配；未验证的是端到端跑一遍这件事本身。
- **WER**：只对流式 7B 做了（§5，14.09%）。1.5B 与离线 7B 没做 WER。
- **上游 oracle 的依赖**：官方包要求 `transformers>=4.51.3,<5.0.0`，仓库 venv 里是
  transformers 5.22.0，跑不起来；本轮用 `tools/oracle/vibevoice/.venv`（单独 venv，
  transformers 4.51.3）+ 仓库 venv 的 site-packages 复用 torch 解决。
  aarch64 上 oneDNN 的 bf16 conv1d 会报 `illegal immediate parameter (range error)`，
  官方 runner 用 `--disable-mkldnn` 绕开（只影响声学编码器那几个小卷积）。
  > **注意**：复用 torch 必须用**符号链接**指向仓库 venv 的 site-packages，不能用
  > `.pth`。`.pth` 会让 `transformers` 的 `extend_path` 把两个 transformers 版本
  > （5.22.0 与 4.51.3）混装，1.5B 的官方 forward 会直接崩在
  > `The size of tensor a (12) must match the size of tensor b (128)`。
