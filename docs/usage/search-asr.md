# Search-ASR 用法

Search-ASR（`FunAudioLLM/Search-ASR`）是在 Qwen3-Omni-30B-A3B-Instruct 上微调的
语音识别模型：`qwen3vlmoe` 文本 thinker + `qwen3a` 音频塔。本仓库把它接到现有
ASR 入口，提供**纯转写**能力。

> 搜索工具循环未实现。Search-ASR 的网页搜索/验证逻辑在配套部署代码里，权重本身
> 不包含搜索工具；本仓库不会伪造搜索结果，也不会声称已对齐该循环。

## 1. 准备权重

原始权重是 13 个 BF16 safetensors 分片，约 63 GB。转换器流式读取，不需要把
整个模型放进内存：

```bash
models/.venv/bin/modelscope download --model FunAudioLLM/Search-ASR \
  --revision 3e5dacce2b568c67572f8b51d2de889a7d71dcbd \
  --local_dir /Volumes/ROG银-2T/llm_models/Search-ASR
```

只做音频塔对齐或只导出 mmproj 时，只需第一个分片和元数据：

```bash
models/.venv/bin/modelscope download --model FunAudioLLM/Search-ASR \
  --revision 3e5dacce2b568c67572f8b51d2de889a7d71dcbd \
  model-00001-of-00013.safetensors model.safetensors.index.json config.json \
  tokenizer.json tokenizer_config.json chat_template.jinja \
  --local_dir /Volumes/ROG银-2T/llm_models/Search-ASR
```

## 2. 转换

```bash
# 主模型 + 音频 mmproj，默认 Q8_0
./.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  /Volumes/ROG银-2T/llm_models/Search-ASR \
  --out-dir /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF

# 只导出音频塔
./.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  /Volumes/ROG银-2T/llm_models/Search-ASR \
  --out-dir /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF \
  --only mmproj --quant bf16
```

输出：

- `Search-ASR-<quant>.gguf`：`general.architecture=qwen3vlmoe` 文本 thinker；
- `mmproj-Search-ASR-<quant>.gguf`：`clip` / `qwen3a` 音频塔（`clip.has_vision_encoder=false`）。

`--quant` 支持 `bf16`、`f16`、`q8_0`。转换器细节见
[`tools/converter/search_asr/README.md`](../../tools/converter/search_asr/README.md)。

## 3. CLI 转写

```bash
cargo run --release --bin rust-model-inference -- \
  --model /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF/Search-ASR-Q8_0.gguf \
  --mmproj /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF/mmproj-Search-ASR-Q8_0.gguf \
  --audio input.wav \
  --language English
```

`--audio` 必须是 16 kHz、单声道、16-bit PCM WAV。转写文本写到 stdout，耗时统计
写到 stderr。

| 选项 | 行为 |
|---|---|
| `--language` | 可选；给定时把官方语种名写进默认指令（`Chinese` 用中文指令，其余用 `Transcribe the <language> audio into text.`），并作为结果元数据返回 |
| `--prompt` | **覆盖用户指令**，不是热词列表；需要热词时请把热词写进这句话 |
| `--max-tokens` | 输出 token 上限，默认 256 |
| `--temp` | 必须为 `0`；Search-ASR 只支持 greedy |
| `--max-context` | KV cache 容量上限，默认 8192 |

## 4. HTTP 转写

服务端用 `--audio <任意占位 WAV 路径>` 选择 ASR 后端；请求里的文件才是实际音频：

```bash
cargo run --release --bin rust-model-server -- \
  --model /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF/Search-ASR-Q8_0.gguf \
  --mmproj /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF/mmproj-Search-ASR-Q8_0.gguf \
  --audio placeholder.wav \
  --host 127.0.0.1 --port 8080

curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@input.wav \
  -F language=English \
  -F prompt='Transcribe the English audio into text.'
```

JSON 入口 `/v1/audio/transcriptions_json` 接受 base64 WAV 的 `input` 字段，语义相同。

## 5. 对齐与限制

CLI 和 HTTP 使用相同的计算策略。编译时启用 `--features vulkan`，在上述
命令的 `--` 后加入 `--compute vulkan` 或 `--compute auto`。例如：

```bash
cargo run --profile release-fast --features vulkan --bin rust-model-inference -- \
  --model "$MODEL" --mmproj "$MMPROJ" --audio input.wav --compute vulkan
```

将 `MODEL` 和 `MMPROJ` 分别设为主模型和音频塔 GGUF 的路径。
`cpu` 为默认值。`auto` 在设备不可用时回退 CPU，解码器按矩阵大小选择
投影后端，单 token 专家计算保留在 CPU。`vulkan` 要求可用的设备，
将三层音频卷积、音频注意力、音频线性层、解码器 Q/K/V/O 和选中专家的
矩阵乘法放到 GPU。音频归一化、GELU、残差、解码器路由、KV、注意力和
输出头仍在 CPU 上。用 `RMI_COMPUTE_TRACE=1` 可查看实际投影后端及提交次数。
解码器按层上传选中专家，短请求可能受传输开销限制。

上面的 Q8_0 示例用于转写。复现数值对齐时请使用 BF16 音频塔，Q8_0 在
Transformer 和最终投影处会超出 BF16 的相对 RMSE 阈值 `1e-3`。

- **音频塔**：mel 使用 Transformers Whisper 前端的 trimmed 版本（丢掉最后一个
  STFT 帧、`1e-10` floor）；卷积/Transformer 按官方 `n_window=50`、
  `n_window_infer=800` 切窗；尾部不足 1 秒的 chunk 只保留官方
  `_get_feat_extract_output_lengths` 算出的有效行。
- **提示词**：官方 Qwen3-Omni ChatML，无 system turn，音频在前、指令在后；
  assistant 前缀为 `assistant\n`（不额外插入空 `<think>` 块）。
- **输出**：会剥离一个已闭合的 `<think>…</think>` 块；未闭合的 think 块会报错。
  出现 `<tool_call>` / `<tool_response>` 时明确返回“搜索工具循环未实现”，不会把
  工具标记当转写文本。
- **精度**：卷积权重 F16，音频 linear 按 `--quant`，bias/norm 固定 F32；
  FFT、GELU、卷积、Q8_0 matmul 和正弦位置表不做逐位对齐，只做容差对齐。
- **未验证**：完整的 63 GB 主模型转换、30B 端到端生成和网页搜索循环尚未在本仓库
  跑通；当前状态是 `Experimental`。音频塔有真实权重 trace 证据，见
  [`tools/oracle/search_asr/validation.md`](../../tools/oracle/search_asr/validation.md)。

## 6. 相关文档

- [Qwen3-ASR 用法](qwen3-asr.md) — 同一条 ASR 入口的 Qwen3-ASR 协议
- [QWEN3_ASR 实现笔记](../develop/QWEN3_ASR.md) — mel、卷积布局和尾部 token 规则
- [SUPPORTED_MODELS](../develop/SUPPORTED_MODELS.md) — 覆盖状态
