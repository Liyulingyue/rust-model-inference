# VibeVoice ASR 用法

VibeVoice ASR 是一族 `arch=qwen2` LLM + `vibevoice_asr` mmproj 的 ASR 配对。代码侧入口
`src/app/asr/vibevoice.rs::run_vibevoice_asr_cli`。

本仓库支持三个 ModelScope checkpoint：

| checkpoint | 路径 | 协议 |
|---|---|---|
| `microsoft/VibeVoice-ASR-Streaming-7B` | 流式：逐 chunk 吐字 | `chunk_frames` = 22 / `lookahead_frames` = 4 |
| `microsoft/VibeVoice-ASR-Streaming-1.5B` | 流式：逐 chunk 吐字 | 同上（`hidden` 1536，`tie_word_embeddings` = true） |
| `microsoft/VibeVoice-ASR` | 非流式：一段音频一次生成 JSON | `chunk_frames` = 0 / `lookahead_frames` = 0 |

两条协议**由 mmproj 元数据自动分流**（`VibeVoiceAsrConfig::is_streaming()`，
见 `src/models/vibevoice_asr/config.rs`），不需要额外的开关：

- `vibevoice.chunk_frames` 与 `vibevoice.lookahead_frames` **都**为 0 → 离线路径；
- 否则 → 流式路径。

> 共用前置：构建 `cargo build --release --bin rust-model-inference`。
> 必须**同时**传 `--mmproj`（含 `vibevoice_asr` projector 元数据）和
> `--audio`（WAV）。
>
> CLI 与 HTTP 两个入口都接了：HTTP 端服务端按 mmproj 的
> `clip.audio.projector_type` 认出 VibeVoice 前端，起服务时同样要带
> `--audio`（它选的是 ASR backend，音频本身从请求里上传）。

## 1. 从 checkpoint 导出

### 流式 checkpoint

```bash
python3 tools/converter/vibevoice/convert_vibevoice_asr.py \
  models/VibeVoice-ASR-Streaming-7B --out-dir models/VibeVoice-ASR-Streaming-7B
```

### 非流式 checkpoint

`microsoft/VibeVoice-ASR` **不带 tokenizer 文件**，转换器要显式指一个：

```bash
python3 tools/converter/vibevoice/convert_vibevoice_asr.py \
  models/VibeVoice-ASR \
  --tokenizer-dir models/VibeVoice-ASR-Streaming-7B \
  --out-dir models/VibeVoice-ASR
```

`--tokenizer-dir` 指的目录要有 `vocab.json` / `merges.txt` / `tokenizer_config.json` /
`added_tokens.json`。`vocab.json` 与 `merges.txt` 必须与基础 Qwen2.5 词表逐字节相同
（`Qwen/Qwen2.5-7B` 与流式 7B 的这两份文件相同，二选一即可）。

> 转换器会剥掉 `merges.txt` 的 `#version: 0.2` 头（1.5B 自带这个头）。那一行不是
> merge 规则，留着会在 GGUF 里多一条假 merge。

产物（**mmproj 是 BF16，不是 F16**）：

```text
models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf
models/VibeVoice-ASR-Streaming-7B/mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf
models/VibeVoice-ASR-Streaming-1.5B/VibeVoice-ASR-Streaming-1.5B-Q8_0.gguf
models/VibeVoice-ASR-Streaming-1.5B/mmproj-VibeVoice-ASR-Streaming-1.5B-BF16.gguf
models/VibeVoice-ASR/VibeVoice-ASR-Q8_0.gguf
models/VibeVoice-ASR/mmproj-VibeVoice-ASR-BF16.gguf
```

## 2. 推理

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf \
  --mmproj models/VibeVoice-ASR-Streaming-7B/mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf \
  --audio models/sample.wav
```

CLI 路由（`src/app/asr/mod.rs:64-73`）：

```rust
let probe = open_or_exit(mmproj_path, ComponentRole::Mmproj);
let is_vibevoice = crate::models::vibevoice_asr::is_vibevoice_asr_mmproj(probe.as_ref());
if is_vibevoice {
    return vibevoice::run_vibevoice_asr_cli(options);
}
```

VibeVoice ASR 的 mmproj 通过 `general.architecture` = `clip` +
`clip.has_audio_encoder` = true + `clip.has_gen_audio_encoder` = false +
`clip.audio.projector_type` = `vibevoice_asr` 来识别
（`src/models/vibevoice_asr/config.rs:47-68`）。

> `--language` 对本模型**无效**：VibeVoice 路径从不读它，prompt 是固定的
> （见 §4）。官方实现也没有语言开关，多语种靠模型自身能力。
>
> `--seed` 也用不上：CLI 的 `--seed` 被 Z-Image 的校验规则挡掉
> （`src/app/cli/options.rs:665`），HTTP 端没有这个字段，所以**两个入口都拿不到
> seed**，声学 latent 的高斯噪声永远取熵种子，同一段音频两次跑可能差一个空格。
> 要可复现请设 `VIBEVOICE_ASR_DETERMINISTIC=1`（不加噪声）。

### HTTP

服务端按 mmproj 的 `clip.audio.projector_type` = `vibevoice_asr` 认出这个前端
（`src/app/server/mod.rs` 的 `is_vibevoice_mmproj`），所以起服务时带
`--mmproj` 与 `--audio`（后者选的是 ASR backend，音频本身从请求里上传）：

```sh
target/release/rust-model-inference --serve \
  --model models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf \
  --mmproj models/VibeVoice-ASR-Streaming-7B/mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf \
  --audio speech.wav --host 127.0.0.1 --port 8080

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav
```

`POST /v1/audio/transcriptions_json` 也接（`{"input":"<base64 WAV>"}`），
两个路由都返回 `{"text":"..."}`。

服务端与 CLI 用的是同一套模型层 API（`transcribe_streaming` /
`transcribe_offline`），流式/离线的分流同样看 mmproj 元数据，不需要额外开关。
请求的 `prompt` 字段是 hotwords 行，对应 CLI 的 `--prompt`（`context_info`）；
`language` 字段对这个模型无效（见上面那段说明）。

解码上限按 checkpoint 分档，与 CLI 一致：流式 256 token/chunk、离线 512 token
（`--max-tokens` 可覆盖）。

三个 checkpoint 都实测过（真权重，x86_64，2026-12-14）：CLI 的完整 stdout 与
HTTP 返回的 `text` **逐字节相同**（流式 1.5B 132 字符、流式 7B 142 字符、
离线 7B 177 字符）。

> 比对时要设 `VIBEVOICE_ASR_DETERMINISTIC=1`：默认路径的声学 latent 带高斯
> 噪声而种子取熵，两次运行本来就会差一个字，那是噪声而不是两条路径的差异。

## 3. mmproj 元数据约定

`vibevoice_asr` mmproj 期望的关键 metadata（节选自
`src/models/vibevoice_asr/config.rs:109-205`）：

| 键 | 说明 |
|---|---|
| `vibevoice.sample_rate` | 24 kHz |
| `vibevoice.compress_ratio` | 3200（一帧 133.33 ms） |
| `vibevoice.chunk_frames` | 22（一个 chunk 2.9333 s）；**0 = 离线路径** |
| `vibevoice.lookahead_frames` | 4（0.5333 s）；**0 = 离线路径** |
| `vibevoice.normalize_audio` | 音频电平是否归一化（流式 false / 离线 true，见 §5） |
| `vibevoice.llm_hidden_size` | 3584（7B）/ 1536（1.5B） |
| `vibevoice.acoustic.vae_dim` / `vibevoice.semantic.vae_dim` | 双 VAE latent 维度（64 / 128） |
| `vibevoice.encoder.n_filters` | conv stem 输出通道（32） |
| `vibevoice.encoder.ratios` / `vibevoice.encoder.depths` | 下采样比 + 每段 block 数（depths 长度 = ratios 长度 + 1） |
| `vibevoice.encoder.kernel_size` / `last_kernel_size` | conv kernel（7） |
| `vibevoice.encoder.ffn_expansion` | FFN 扩展比（4） |
| `vibevoice.encoder.layernorm_eps` / `vibevoice.connector.eps` | LayerNorm eps（1e-5 / 1e-6） |
| `vibevoice.acoustic.fix_std` / `vibevoice.acoustic.std_dist_type` | 声学 latent 标准化参数（0.5 / `gaussian`） |
| `vibevoice.encoder.pad_mode` | 仅支持 `constant` |
| `vibevoice.encoder.mixer_layer` | 仅支持已知 mixer（`depthwise_conv`） |

非法配置（kernel_size / pad_mode / mixer_layer / std_dist_type / 维度不匹配）
在 config-load 阶段拒绝（见 `config.rs:181-205`）。

`chunk_frames` 与 `lookahead_frames` 必须**同时**为 0 或同时非 0，只有一个为 0
会在加载时被拒。

## 4. 两条 prompt

### 流式（7B 与 1.5B）

prompt 文本写死在 `src/models/vibevoice_asr/generate.rs:190-196`：

```text
You are a helpful assistant that transcribes audio input into text output.
Please transcribe the following audios streamingly with these keys: speaker, content
```

`--prompt`（context_info）会追加 `and extra info: {info}`，对应官方的
`--context_info`（热词）。

### 非流式（`microsoft/VibeVoice-ASR`）

离线路径用上游的 chat-template prompt（`build_offline_prompt()`，
`src/models/vibevoice_asr/generate.rs:401`），渲染后长这样：

```text
<|im_start|>system
You are a helpful assistant that transcribes audio input into text output in JSON format.<|im_end|>
<|im_start|>user
<|object_ref_start|><|box_start|>…（每 latent 帧一个）…<|object_ref_end|>
This is a 17.28 seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content<|im_end|>
```

- `<|object_ref_start|>` = 151646（speech_start）、`<|object_ref_end|>` = 151647
  （speech_end）、`<|box_start|>` = 151648（speech_pad）；
- 中间那一串 `<|box_start|>` 占位符在**行层面**被音频特征替换（每帧一行
  embedding），不是拼进 token 序列；
- `--prompt`（context_info）会插进 `with extra info: {info}`；
- 官方 tokenizer 类覆写了 chat template（无默认 system prompt），本仓库的
  prompt 与它逐 id 相同（`tests/vibevoice_offline_prompt_reference.rs`）。

离线的输出是**一段 JSON**（官方要求 `Start time` / `End time` / `Speaker ID` /
`Content` 四个键），流式的输出是逐块纯文本。

## 5. 音频电平归一化

上游 `VibeVoiceASRProcessor` 在 `preprocessor_config.json` 要求时归一化音频电平。
**两个 checkpoint 的契约不同**：

| checkpoint | `preprocessor_config.json` | `normalize_audio` |
|---|---|---|
| 流式 7B / 1.5B | 有，写 `normalize_audio: false` | false（不归一化） |
| 非流式 7B | **没有这个文件** | true（上游 processor 落回默认） |

本仓库照此实现：转换器把该决定写进 mmproj 元数据 `vibevoice.normalize_audio`，
Rust 侧按官方 `AudioNormalizer` 的公式（`-25 dBFS` + 削波回退）归一化，与上游
processor 的输出逐位一致（f32 舍入级）。详见
[验证文档 §10](../../tools/oracle/vibevoice/validation.md)。

## 6. 已知约束

| 范围 | 行为 |
|---|---|
| 缺 `--mmproj` | 推理前报错：`VibeVoice ASR requires --mmproj` |
| 缺 `--audio` | 推理前报错：`VibeVoice ASR requires --audio` |
| `--audio` 格式 | 只支持 RIFF/WAVE（PCM16）；MP3 需先转 WAV |
| `--language` | 被静默忽略（见 §2） |
| `--seed` | CLI 被校验挡掉、HTTP 没有该字段，两个入口都拿不到（见 §2） |
| HTTP | 已接入 `/v1/audio/transcriptions[_json]`（见 §2 的 HTTP 段） |
| 非流式 checkpoint | **已支持**（本轮新加，见 §4、§5） |
| 流式 | `transcribe_streaming` 是流式；chunk window + lookahead 由 metadata 决定 |
| 离线上限 | 默认 512 个新 token（`--max-tokens` 可调），流式是每 chunk 256 |
| `pad_mode != constant` | 加载拒绝：`Unsupported metadata: vibevoice.encoder.pad_mode {pad_mode:?}; only constant is supported` |

## 7. 与官方实现 / Oracle 的对齐

- 官方实现：<https://github.com/microsoft/VibeVoice> @ `16fb2cb1`（pinned）。
  仓库自带的 runner 有三个：
  [`vibevoice_upstream_streaming.py`](../../tools/oracle/vibevoice/vibevoice_upstream_streaming.py)（官方
  `streaming_generate`）、
  [`vibevoice_upstream_offline.py`](../../tools/oracle/vibevoice/vibevoice_upstream_offline.py)（官方
  `generate()`）、
  [`vibevoice_upstream_hidden.py`](../../tools/oracle/vibevoice/vibevoice_upstream_hidden.py)（官方逐层 hidden）。
- 仓库自写 numpy oracle：
  [`vibevoice_oracle.py`](../../tools/oracle/vibevoice/vibevoice_oracle.py)（语音前端）、
  [`vibevoice_llm_oracle.py`](../../tools/oracle/vibevoice/vibevoice_llm_oracle.py)（Qwen2 decoder）、
  [`vibevoice_offline_prompt_oracle.py`](../../tools/oracle/vibevoice/vibevoice_offline_prompt_oracle.py)（离线 prompt）。
- 对拍测试：`tests/vibevoice_encoder_reference.rs`、`tests/vibevoice_llm_reference.rs`、
  `tests/vibevoice_offline_prompt_reference.rs`（无权重时自动跳过）。
- 逐条数据（偏差、NRMSE、WER、与官方实现的逐块对照、已知缺口）见
  [`tools/oracle/vibevoice/validation.md`](../../tools/oracle/vibevoice/validation.md)；
  清单口径见
  [`docs/develop/REFERENCE_IMPLEMENTATIONS.md`](../develop/REFERENCE_IMPLEMENTATIONS.md)。

## 8. 相关源码索引

- `src/app/asr/mod.rs` — ASR dispatcher（先探 mmproj，再决定走 vibevoice 还是 qwen3-asr）
- `src/app/asr/vibevoice.rs` — CLI 入口（按 `config.is_streaming()` 分流两条协议）
- `src/models/vibevoice_asr/` — 完整 Rust 实现：encoder、connector、LLM、generate
- `src/models/vibevoice_asr/config.rs` — 元数据校验与 `is_streaming()`
- `src/models/vibevoice_asr/generate.rs` — 两条 prompt 与两条推理路径
- `tools/converter/vibevoice/` — 转换器（Q8_0 LLM + BF16 mmproj）
- `tools/oracle/vibevoice/` — oracle 与验证记录
