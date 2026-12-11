# VibeVoice ASR validation

主机：aarch64 + NVIDIA GB10 统一内存（121 GB，20 核），Linux；Rust `--profile release-fast`
（推理二进制为 `--profile release`）。
日期：2026-12-11。本轮把 MODEL_LIST 里的「待核验」跑成了实测：转换、语音前端对拍、
Qwen2 decoder 对拍、端到端 CLI、与**官方 PyTorch 实现**的逐块转写对照、以及 WER。

被测模型：`microsoft/VibeVoice-ASR-Streaming-7B`（ModelScope，master）。
仓库实现只适配**流式** checkpoint；非流式的 `microsoft/VibeVoice-ASR` 见文末「未覆盖」。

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

默认路径（带噪声）因为 CLI 拿不到 `--seed`（见 §8 问题 2），两次跑可能差一个空格。

## 6. HTTP 入口：**未接入**

HTTP 服务端的 `Backend` 枚举里没有 VibeVoice；`/v1/audio/transcriptions` 只对
`Backend::Asr | Audio8 | HySimulMt` 注册（`src/app/server/mod.rs` 的路由分支）。
用同一对权重起服务端：

```text
text runtime unavailable: No TextRuntime adapter for architecture qwen2
Model 'VibeVoice-ASR-Streaming-7B-Q8_0' loaded (mode=text, host=0.0.0.0, port=18099)
```

```text
POST /v1/audio/transcriptions  → HTTP 404（路由未注册）
POST /v1/chat/completions      → HTTP 404（arch=qwen2 没有 TextRuntime）
```

即：**VibeVoice ASR 只有 CLI 入口**，HTTP 侧未实现（`do_transcribe` 的兜底分支会回
`Server is not running an ASR model`，但那条路由对这个后端根本不会注册）。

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
| 2 | CLI 的 `--seed` 被 Z-Image 的校验规则挡掉（`z_image_cli_options`），所以 `TranscribeOptions.seed` 从 CLI 永远走不到，latent 噪声的 RNG 永远是熵种子 | `--seed 7` → `--seed requires Z-Image components, --tts or --tts-model` | 记录在案；噪声采样本身与官方同分布（`fix_std/0.8` 的 per-window 标量 × per-element 正态），不影响对拍结论；可复现走 `VIBEVOICE_ASR_DETERMINISTIC=1` |
| 3 | `--language` 被静默忽略 | 见 §7 | 文档修正 |
| 4 | MODEL_LIST 指向 `microsoft/VibeVoice-ASR`（非流式），但仓库实现只适配 `VibeVoice-ASR-Streaming-7B` | 见 §9 | MODEL_LIST 改指流式仓库 |
| 5 | `docs/usage/vibevoice.md` 里的 mmproj 精度写成 F16（转换器出的是 BF16）、入口路径写成 `src/app/vibevoice.rs`（实际是 `src/app/asr/vibevoice.rs`）、`docs/REFERENCE_IMPLEMENTATIONS.md` 少了 `develop/` | 逐条比对 | 文档修正 |

## 9. 未覆盖

- **非流式 `microsoft/VibeVoice-ASR`**：仓库的转换器只支持流式 checkpoint。
  非流式仓库里**没有** `preprocessor_config.json`、没有 tokenizer 文件
  （`vocab.json` / `merges.txt` / `added_tokens.json` / `tokenizer_config.json`），
  `config.json` 里也**没有** `target_sample_rate` 和 `speech_tok_compress_ratio`。
  实跑转换器：

  ```text
  FileNotFoundError: missing required input path: /tmp/.../vocab.json
  ```

  两边权重张量名一致（各 1177 个，含 276 个声学解码器张量），所以**适配非流式是可行的**
  （补齐 tokenizer 与三个 config 键即可），但本轮没做。MODEL_LIST 已改为指向流式仓库。
- **HTTP**：见 §6。
- **设备路径**：`--compute vulkan` 对本模型无意义（没有设备算子），本轮未测。
- **长音频**：官方主打 60 分钟单遍；本轮只跑到 60 s。`transcribe_streaming` 的
  session 容量按 `windows × (audio_rows + max_new_tokens + 3) + prompt` 估算，
  60 分钟 ≈ 1228 个窗口 ≈ 3.6 万行，低于 `n_ctx`，但**没有实测**。
- **量化档**：只跑了 Q8_0。转换器还支持 bf16/f16/f32/q4_0，未逐一验证。
- **上游 oracle 的依赖**：官方包要求 `transformers>=4.51.3,<5.0.0`，仓库 venv 里是
  transformers 5.22.0，跑不起来；本轮用 `tools/oracle/vibevoice/.venv`（单独 venv，
  transformers 4.51.3）+ 仓库 venv 的 site-packages 复用 torch 解决。
  aarch64 上 oneDNN 的 bf16 conv1d 会报 `illegal immediate parameter (range error)`，
  官方 runner 用 `--disable-mkldnn` 绕开（只影响声学编码器那几个小卷积）。
