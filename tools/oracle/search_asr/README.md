# Search-ASR 音频塔 Oracle

对比本仓库的 Qwen3A 音频塔与官方 Transformers 5.6.2
`Qwen3OmniMoeAudioEncoder`。参考实现只读 `FunAudioLLM/Search-ASR` 的 BF16
safetensors 第一个分片，不加载 30B 文本 thinker，也不依赖 Search-ASR 配套部署
代码。

## 固定输入

- ModelScope revision：`3e5dacce2b568c67572f8b51d2de889a7d71dcbd`
- 官方源码：`transformers-5.6.2` wheel 中的
  `transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py`

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `model-00001-of-00013.safetensors` | 4,997,903,800 | `d5517c7f60661bb302a5372f4eb8135345d1691e4c3827be1b9b997529819e9f` |
| `mmproj-Search-ASR-BF16.gguf` | 1,304,643,872 | `ddf66bd8e39e38c84ae3bc5ef7bc139e17d8785c427fe919a71ecb874cc36506` |

第一个分片包含全部 525 个音频张量。导出的 BF16 mmproj 有 526 个张量：多出的
一个是转换器生成的 `a.position_embd.weight`（1500 × 1280，F32）。

## 环境与资产

依赖装在仓库内的 `.venv`，不污染系统 Python：

```bash
python3 -m venv .venv
.venv/bin/pip install modelscope numpy torch==2.5.1

.venv/bin/modelscope download --model FunAudioLLM/Search-ASR \
  --revision 3e5dacce2b568c67572f8b51d2de889a7d71dcbd \
  model-00001-of-00013.safetensors model.safetensors.index.json config.json \
  --local_dir models/Search-ASR

.venv/bin/python -m tools.converter.search_asr.convert_search_asr \
  models/Search-ASR --out-dir models/Search-ASR-GGUF \
  --only mmproj --quant bf16

.venv/bin/python tools/oracle/search_asr/make_wav.py --out-dir models/Search-ASR
```

`make_wav.py` 生成三个固定 fixture：1.00 s（100 mel 帧）、1.01 s（101 帧，
第二个 chunk 只有 1 个有效帧）和 1.50 s（150 帧，第二个 chunk 有 50 个有效帧）。
它们覆盖完整 chunk 与两种尾部 chunk。

## 参考实现语义

- Mel：`torch.stft(center=True, pad_mode="reflect")`，Hann 窗 400 / hop 160，
  丢掉最后一帧，`log10` 后 floor `1e-10`，再取 `max(x, max-8)`，最后
  `(x + 4) / 4`；
- 每 100 个 mel 帧一个 chunk，三次 stride-2 卷积 + GELU；
- 卷积权重与卷积输入按 F16 舍入，和 GGUF/Rust 的 F16 路径一致；
- 每个完整 chunk 13 个位置；尾部 chunk 按
  `ceil(ceil(ceil(valid_frames / 2) / 2) / 2)` 截断；
- 32 层、hidden 1280、20 heads、FFN 5120，LN eps `1e-5`；
- 投影 `1280 → 1280 → 2048`；
- 音频 linear / attention / FFN 权重保持 BF16（F32 可精确表示）；
- `a.position_embd.weight` 使用转换器的 F32 正弦表，与官方 torch 公式的
  实测 max-abs 为 `1.2207e-4`，不做逐位对齐。

参考实现刻意在 CPU 上用 F32 运行。它不是 Rust F16 卷积和累加顺序的逐位
oracle；比较脚本报告 max-abs、RMSE、相对 RMSE 和 cosine。

## 运行

先生成官方参考：

```bash
for name in 1s 1.01s 1.5s; do
  .venv/bin/python tools/oracle/search_asr/audio_oracle.py \
    --model-dir models/Search-ASR \
    --wav models/Search-ASR/parity-$name.wav \
    --out /tmp/search-asr-oracle-$name.npz
done
```

再跑 Rust trace（真实 mmproj，单线程，debug 构建即可）：

```bash
for name in 1s 1.01s 1.5s; do
  RMI_PARITY_TRACE=/tmp/search-asr-trace-$name.jsonl \
  RMI_SEARCH_ASR_MMPROJ=models/Search-ASR-GGUF/mmproj-Search-ASR-BF16.gguf \
  RMI_SEARCH_ASR_WAV=models/Search-ASR/parity-$name.wav \
  RMI_SEARCH_ASR_COMPUTE=cpu \
  cargo test --locked --features parity-trace --lib \
    models::qwen3::asr::mel_encoder::tests::search_asr_audio_tower_trace \
    -- --ignored --nocapture
done
```

> **那个测试是 `#[ignore]` 的**：libtest 对「过滤器没匹配到」也返回 ok ⇒
> 如果这个测试不在树里，上面这条命令会**静默成功**、什么也不产出。
> 确认它真的跑了：`grep -q "test result: ok. 1 passed" ` 或看输出里的
> `search-asr audio trace: ...` 那一行。三个环境变量
> （`RMI_SEARCH_ASR_MMPROJ` / `RMI_SEARCH_ASR_WAV` / `RMI_SEARCH_ASR_COMPUTE`）
> 缺一个都会 panic，所以变量还在不在，一跑就知道。

验证 GPU 时，在上面的 Rust 命令前设置 `RMI_SEARCH_ASR_COMPUTE=vulkan`，
将编译参数改为 `--profile release-fast --features parity-trace,vulkan`。
测试读取设备计数器，严格模式会检查提交次数。用 `cpu` 和 `auto`
复测时，给每一组指定独立的 trace 路径。缩小版解码器测试可独立运行：

```bash
cargo test --locked --features vulkan --lib search_asr_moe_prefill_and_decode_use_device \
  -- --ignored --nocapture
```

最后比较并启用门禁：

```bash
for name in 1s 1.01s 1.5s; do
  .venv/bin/python tools/oracle/search_asr/compare_trace.py \
    --trace /tmp/search-asr-trace-$name.jsonl \
    --oracle /tmp/search-asr-oracle-$name.npz \
    --json-out /tmp/search-asr-compare-$name.json --check
done
```

## BF16 参考门槛

`--check` 使用下表的固定阈值。失败时 stdout 和 stderr 都列出失败数量、
检查点名称和从 0 开始的序号，进程退出码为 1。未指定 `--check` 时只报告差异。

复测其他精度时，将转换命令的 `--quant` 改为 `f16` 或 `q8_0`，并将
`RMI_SEARCH_ASR_MMPROJ` 指向对应的 `-F16.gguf` 或 `-Q8_0.gguf`。
沿用 BF16 oracle 可测量量化后相对原模型的偏差。Q8_0 权重和激活的量化
误差会随层累积，不能直接用 BF16 阈值判定 Q8_0 内核是否正确。
验证内核需要使用相同量化权重和激活规则的独立参考实现。

| 检查点 | max-abs | 相对 RMSE | 最小 cosine | 说明 |
|---|---:|---:|---:|---|
| `audio.pcm` | 0 | 0 | 1 | 两边解码同一个 WAV，必须逐位相同 |
| `audio.raw_log_mel` | 不设 | `1e-4` | `0.99999999` | clamp 前的诊断值；低能量 bin 的绝对误差不参与模型输入 |
| `audio.normalized_mel` | `1e-3` | `1e-4` | `0.99999999` | 同上 |
| `audio.padded_mel` | `1e-3` | `1e-4` | `0.99999999` | 同上 |
| `asr.after_conv_blocks` | `1e-3` | `1e-3` | `0.999999` | F16 卷积与 F32 参考的舍入 |
| `asr.after_transformer` | 不设 | `1e-3` | `0.999999` | 深层激活幅度大，只看相对误差 |
| `asr.projected` | 不设 | `1e-3` | `0.999999` | 同上 |

FFT、GELU、卷积、Q8_0 matmul 和正弦表都是有损/不同累加顺序的路径，因此不做
逐位对齐。PCM 是唯一要求 bit-exact 的检查点。

## 限制

- 只验证音频塔，不覆盖 30B decoder、tokenizer 生成结果或 Search 工具循环；
- Vulkan 路径使用 CPU 归一化、激活、残差和解码器 KV，详见[运行分工](../../../docs/usage/search-asr.md)；
- Q8_0 尚无独立的同精度验收阈值；
- 没有完整 63 GB 主模型转换或 CLI/HTTP 端到端转写。

实测结果与覆盖矩阵见 [`validation.md`](validation.md)。
