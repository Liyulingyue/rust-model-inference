# Search-ASR converter

将 ModelScope `FunAudioLLM/Search-ASR` 的 BF16 safetensors 导出为：

- `Search-ASR-<quant>.gguf`：`qwen3vlmoe` 文本 thinker（48 层、128 routed experts）；
- `mmproj-Search-ASR-<quant>.gguf`：`clip` / `qwen3a` 音频塔。

固定 revision：`3e5dacce2b568c67572f8b51d2de889a7d71dcbd`。

Search-ASR 是音频输入、文本输出模型。这里不导出视觉塔，也不实现网页搜索工具
循环；它只提供与 Qwen3-Omni 音频塔一致、可被本仓库 ASR 入口加载的模型组件。

## 下载

完整主模型需要 13 个权重分片、`config.json`、索引和 tokenizer 文件：

```bash
models/.venv/bin/modelscope download --model FunAudioLLM/Search-ASR \
  --revision 3e5dacce2b568c67572f8b51d2de889a7d71dcbd \
  --local_dir /Volumes/ROG银-2T/llm_models/Search-ASR
```

只做音频塔对齐时可只下载第一个分片和元数据：

```bash
models/.venv/bin/modelscope download --model FunAudioLLM/Search-ASR \
  --revision 3e5dacce2b568c67572f8b51d2de889a7d71dcbd \
  model-00001-of-00013.safetensors model.safetensors.index.json config.json \
  --local_dir /Volumes/ROG银-2T/llm_models/Search-ASR
```

## 转换

```bash
# 主模型 + 音频 mmproj，默认 Q8_0
./.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  /Volumes/ROG银-2T/llm_models/Search-ASR \
  --out-dir /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF

# 只导出音频塔；不读取 30B 文本分片
./.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  /Volumes/ROG银-2T/llm_models/Search-ASR \
  --out-dir /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF \
  --only mmproj --quant bf16

# 只导出主模型
./.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  /Volumes/ROG银-2T/llm_models/Search-ASR \
  --out-dir /Volumes/ROG银-2T/llm_models/Search-ASR-GGUF \
  --only main --quant q8_0
```

`--quant` 支持 `bf16`、`f16`、`q8_0`。`--mmproj-only` 和 `--audio-only`
是 `--only mmproj` 的别名，`--main-only` 是 `--only main` 的别名。

## 精度与映射

- 文本 embedding、输出头、attention、routed experts 使用所选精度；
- `ffn_gate_inp`、RMSNorm、Q/K norm 始终写 F32，匹配 llama.cpp 的 router/norm
  精度；
- 128 个 expert 的 `gate_proj` / `up_proj` / `down_proj` 按 expert 索引顺序
  堆叠为 `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`；
- 音频卷积权重固定 F16，音频 linear 使用所选精度，bias/norm 固定 F32；
- `a.position_embd.weight` 由 1500 长度、1280 通道的正弦位置表生成，F32 存储；
- Tokenizer 写为 GPT-2 BPE / Qwen2 pre：151,643 个正常词表项、33 个 added
  token、388 个 `[PAD<id>]` unused 槽位，BOS/EOS 均为 151645，不自动添加 BOS；
- Chat template 从 `chat_template.jinja` 原样写入。

浮点舍入、Q8_0 量化和正弦表不做逐位对齐；结构、dtype、shape、tokenizer
离散契约由测试固定。真实权重数值对齐需要另跑音频塔 trace。

K-quant 目前不由本转换器直接生成。共享 `utils/quantize_gguf.py` 只量化二维
矩阵，会把三维 expert 堆叠留在 BF16，不能冒充完整的 Q4_K_M 主模型。

## 对齐证据

- 只读检查 `FunAudioLLM/Search-ASR` 上述 revision 的 13 个 safetensors
  header：19,743 个源张量中，本转换器映射的 19,392 个（主模型 18,867 +
  音频塔 525）全部为 BF16，名称、shape 与 `config.json` 推导值一致。
- 主模型架构 metadata、张量名、dtype、shape 与官方
  `ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF` 的 BF16/Q8_0 文件逐项对照；
  Q8_0 输出同样保留 241 个 F32 norm/router 张量和 338 个 Q8_0 矩阵。
- Tokenizer 与官方 Qwen3-Omni GGUF 一致：152,064 项、151,387 条 merge，
  token type 计数为 151,643 NORMAL / 27 CONTROL / 6 USER_DEFINED /
  388 UNUSED，BOS=EOS=151645，不自动加 BOS。
- 生成的 `a.position_embd.weight` 与官方 mmproj 的 F32 表 shape 相同；
  正弦/余弦实现存在浮点舍入差异，实测 max_abs `1.2207e-4`，不做逐位对齐。
- 真实 BF16 mmproj 导出成功：1,304,643,872 字节、526 个张量，SHA256
  `ddf66bd8e39e38c84ae3bc5ef7bc139e17d8785c427fe919a71ecb874cc36506`；
  第一个源分片中的 525 个音频张量全部映射成功。
- BF16 音频塔 trace 已与 Transformers 5.6.2 参考做容差对齐，覆盖完整
  chunk 与 1/50 帧尾部 chunk；FFT、GELU、卷积、Q8_0 matmul 和正弦表不做逐位
  对齐。Q8_0 的 Transformer 和投影输出超出 BF16 阈值。详见
  [`tools/oracle/search_asr/validation.md`](../../oracle/search_asr/validation.md)。

尚未运行完整 63 GB 主模型转换、30B 端到端 ASR 生成或 Search 工具循环；
本目录交付转换器、无权重测试和真实 mmproj 导出。

## 测试

```bash
./.venv/bin/python -m unittest \
  tools.converter.search_asr.test_convert_search_asr -v
```

测试使用合成 safetensors，不依赖真实 63 GB 权重。
