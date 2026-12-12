# VibeVoice ASR 用法

VibeVoice ASR（`microsoft/VibeVoice-ASR-Streaming-7B`）是 `arch=qwen2` LLM +
`vibevoice_asr` mmproj 的流式 ASR 配对。代码侧入口
`src/app/asr/vibevoice.rs::run_vibevoice_asr_cli`。

> 共用前置：构建 `cargo build --release --bin rust-model-inference`。
> 必须**同时**传 `--mmproj`（含 `vibevoice_asr` projector 元数据）和
> `--audio`（WAV）。
>
> **只有 CLI 入口**：HTTP 服务端的 `Backend` 枚举里没有 VibeVoice，
> `/v1/audio/transcriptions` 只对 `Asr | Audio8 | HySimulMt` 注册，所以用这对权重
> 起服务端会得到 404（详见[验证文档 §6](../../tools/oracle/vibevoice/validation.md)）。

从原始 checkpoint 导出时使用：

```bash
python3 tools/converter/vibevoice/convert_vibevoice_asr.py \
  models/VibeVoice-ASR-Streaming-7B --out-dir models/VibeVoice-ASR-Streaming-7B
```

产物（**mmproj 是 BF16，不是 F16**）：

```text
models/VibeVoice-ASR-Streaming-7B/VibeVoice-ASR-Streaming-7B-Q8_0.gguf
models/VibeVoice-ASR-Streaming-7B/mmproj-VibeVoice-ASR-Streaming-7B-BF16.gguf
```

## 1. 推理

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
> （见 §3）。官方实现也没有语言开关，多语种靠模型自身能力。
>
> `--seed` 也用不上：CLI 的 `--seed` 被 Z-Image 的校验规则挡掉
> （`src/app/cli/options.rs:656-668`），所以声学 latent 的高斯噪声永远取熵种子，
> 同一段音频两次跑可能差一个空格。要可复现请设 `VIBEVOICE_ASR_DETERMINISTIC=1`
> （不加噪声）。

## 2. mmproj 元数据约定

`vibevoice_asr` mmproj 期望的关键 metadata（节选自
`src/models/vibevoice_asr/config.rs:123-205`）：

| 键 | 说明 |
|---|---|
| `vibevoice.sample_rate` | 24 kHz |
| `vibevoice.compress_ratio` | 3200（一帧 133.33 ms） |
| `vibevoice.chunk_frames` | 22（一个 chunk 2.9333 s） |
| `vibevoice.lookahead_frames` | 4（0.5333 s） |
| `vibevoice.llm_hidden_size` | 3584（与 Qwen2.5-7B decoder 对齐） |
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

## 3. 固定 prompt

prompt 文本写死在 `src/models/vibevoice_asr/generate.rs:165-181`：

```text
You are a helpful assistant that transcribes audio input into text output.
Please transcribe the following audios streamingly with these keys: speaker, content
```

`--prompt`（context_info）会追加 `and extra info: {info}`，对应官方的
`--context_info`（热词）。

## 4. 已知约束

| 范围 | 行为 |
|---|---|
| 缺 `--mmproj` | 推理前报错：`VibeVoice ASR requires --mmproj` |
| 缺 `--audio` | 推理前报错：`VibeVoice ASR requires --audio` |
| `--audio` 格式 | 只支持 RIFF/WAVE（PCM16）；MP3 需先转 WAV |
| `--language` | 被静默忽略（见 §1） |
| `--seed` | 被 CLI 校验挡掉（见 §1） |
| HTTP | 未接入（见页首） |
| 非流式 checkpoint | 不支持（见[验证文档 §9](../../tools/oracle/vibevoice/validation.md)） |
| 流式 | `transcribe_streaming` 是流式；chunk window + lookahead 由 metadata 决定 |
| `pad_mode != constant` | 加载拒绝：`Unsupported metadata: vibevoice.encoder.pad_mode {pad_mode:?}; only constant is supported` |

## 5. 与官方实现 / Oracle 的对齐

- 官方实现：<https://github.com/microsoft/VibeVoice> @ `16fb2cb1`（pinned）。
  仓库自带的 runner 是
  [`tools/oracle/vibevoice/vibevoice_upstream_streaming.py`](../../tools/oracle/vibevoice/vibevoice_upstream_streaming.py)。
- 仓库自写 numpy oracle：
  [`tools/oracle/vibevoice/vibevoice_oracle.py`](../../tools/oracle/vibevoice/vibevoice_oracle.py)（语音前端）、
  [`tools/oracle/vibevoice/vibevoice_llm_oracle.py`](../../tools/oracle/vibevoice/vibevoice_llm_oracle.py)（Qwen2 decoder）。
- 对拍测试：`tests/vibevoice_encoder_reference.rs`、`tests/vibevoice_llm_reference.rs`
  （无权重时自动跳过）。
- 逐条数据（偏差、NRMSE、WER、与官方实现的逐块对照、已知缺口）见
  [`tools/oracle/vibevoice/validation.md`](../../tools/oracle/vibevoice/validation.md)；
  清单口径见
  [`docs/develop/REFERENCE_IMPLEMENTATIONS.md`](../develop/REFERENCE_IMPLEMENTATIONS.md)。

## 6. 相关源码索引

- `src/app/asr/mod.rs` — ASR dispatcher（先探 mmproj，再决定走 vibevoice 还是 qwen3-asr）
- `src/app/asr/vibevoice.rs` — CLI 入口
- `src/models/vibevoice_asr/` — 完整 Rust 实现：encoder、connector、LLM、generate
- `src/models/vibevoice_asr/config.rs` — 元数据校验
- `tools/converter/vibevoice/` — 转换器（Q8_0 LLM + BF16 mmproj）
- `tools/oracle/vibevoice/` — oracle 与验证记录
