# Search-ASR 对齐验证

日期：2026-12-10。固定 revision
`3e5dacce2b568c67572f8b51d2de889a7d71dcbd`。

## 结论

真实 BF16 mmproj 的 Qwen3A 音频塔已在 CPU 上与官方 Transformers 5.6.2
`Qwen3OmniMoeAudioEncoder` 做过容差对齐。三个 fixture（1.00 s / 1.01 s /
1.50 s）覆盖完整 chunk、1 帧尾部 chunk 和 50 帧尾部 chunk；所有检查点通过
[`compare_trace.py`](compare_trace.py) 的 `--check` 门禁。

这不等同于 30B 主模型端到端转写：完整 63 GB 转换、CLI/HTTP 生成、F16/Q8_0
mmproj 运行时、GPU 和 Search 工具循环都未验证。

## 固定资产

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `model-00001-of-00013.safetensors` | 4,997,903,800 | `d5517c7f60661bb302a5372f4eb8135345d1691e4c3827be1b9b997529819e9f` |
| `mmproj-Search-ASR-BF16.gguf` | 1,304,643,872 | `ddf66bd8e39e38c84ae3bc5ef7bc139e17d8785c427fe919a71ecb874cc36506` |
| `parity-1s.wav` | 32,044 | `4019be72ba68f31330a562a4bf280c3effc067f58504d053d2c2bec8f8fbefa3` |
| `parity-1.01s.wav` | 32,364 | `4baf31d16adbf0bbb4358fd5938ec3ed47be3a7a15ab931c042fdba9d831f2e0` |
| `parity-1.5s.wav` | 48,044 | `a000a1ec9aa2a5bb4eb9e0020366d6970b1954d748af3cfa1825fc1968acfea0` |

WAV 由 [`make_wav.py`](make_wav.py) 确定性生成，不入库。参考实现使用
Python 3.9 `.venv` 中的 torch 2.5.1，CPU 单线程、F32；官方语义固定自
`transformers-5.6.2` wheel 的
`transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py`。

## 结构契约

- 13 个源分片共 19,743 个张量；转换器映射 19,392 个（主模型 18,867 +
  音频塔 525），全部为 BF16，名称/shape 0 错误。
- 第一个分片包含全部 525 个音频张量；BF16 mmproj 导出 526 个张量，多出的
  是 1500 × 1280 F32 `a.position_embd.weight`。
- 主模型 579 个、音频 mmproj 526 个张量的名称/dims/type 与官方
  `ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF` 对照一致；Q8_0 输出保留
  241 个 F32 norm/router 张量和 338 个 Q8_0 矩阵。
- Tokenizer：152,064 项、151,387 条 merge；151,643 NORMAL / 27 CONTROL /
  6 USER_DEFINED / 388 UNUSED；BOS=EOS=151645，`add_bos=false`；chat
  template 与源文件逐字节一致。
- 正弦位置表与官方 torch 公式的 max-abs 为 `1.2207e-4`，按有损浮点路径
  不做逐位对齐。

## 音频塔结果

门禁定义见 [`README.md`](README.md#门槛)。`rel_rmse` 为相对 RMSE，
`cos` 为 cosine。`after_conv_blocks` 的 `occ` 是 chunk 序号。

### 1.00 s（100 mel 帧，1 个完整 chunk）

| 检查点 | occ | shape | max_abs | rel_rmse | cos |
|---|---:|---|---:|---:|---:|
| `audio.pcm` | 0 | 16000 | 0 | 0 | 1.000000000000 |
| `audio.raw_log_mel` | 0 | 128×100 | 1.99986e-3 | 1.39272e-5 | 0.999999999903 |
| `audio.normalized_mel` | 0 | 128×100 | 1.65939e-4 | 1.37551e-5 | 0.999999999905 |
| `audio.padded_mel` | 0 | 128×100 | 1.65939e-4 | 1.37551e-5 | 0.999999999905 |
| `asr.after_conv_blocks` | 0 | 1×480×16×13 | 8.3828e-4 | 1.56763e-4 | 0.999999987719 |
| `asr.after_transformer` | 0 | 13×1280 | 7.87888e-2 | 1.63379e-4 | 0.999999986916 |
| `asr.projected` | 0 | 13×2048 | 3.27826e-5 | 2.30693e-4 | 0.999999973638 |

### 1.01 s（101 mel 帧，第二个 chunk 只有 1 个有效帧）

| 检查点 | occ | shape | max_abs | rel_rmse | cos |
|---|---:|---|---:|---:|---:|
| `audio.pcm` | 0 | 16160 | 0 | 0 | 1.000000000000 |
| `audio.raw_log_mel` | 0 | 128×101 | 1.99986e-3 | 1.39935e-5 | 0.999999999902 |
| `audio.normalized_mel` | 0 | 128×101 | 1.65939e-4 | 1.37637e-5 | 0.999999999905 |
| `audio.padded_mel` | 0 | 128×200 | 1.65939e-4 | 1.37637e-5 | 0.999999999905 |
| `asr.after_conv_blocks` | 0 | 1×480×16×13 | 8.3828e-4 | 1.57336e-4 | 0.999999987623 |
| `asr.after_conv_blocks` | 1 | 1×480×16×13 | 5.20229e-4 | 1.73966e-4 | 0.999999984881 |
| `asr.after_transformer` | 0 | 14×1280 | 1.07395e-1 | 2.35941e-4 | 0.999999972586 |
| `asr.projected` | 0 | 14×2048 | 1.01805e-4 | 2.97602e-4 | 0.999999955746 |

### 1.50 s（150 mel 帧，第二个 chunk 有 50 个有效帧）

| 检查点 | occ | shape | max_abs | rel_rmse | cos |
|---|---:|---|---:|---:|---:|
| `audio.pcm` | 0 | 24000 | 0 | 0 | 1.000000000000 |
| `audio.raw_log_mel` | 0 | 128×150 | 3.74317e-3 | 1.8003e-5 | 0.999999999838 |
| `audio.normalized_mel` | 0 | 128×150 | 1.65939e-4 | 1.35226e-5 | 0.999999999909 |
| `audio.padded_mel` | 0 | 128×200 | 1.65939e-4 | 1.35226e-5 | 0.999999999909 |
| `asr.after_conv_blocks` | 0 | 1×480×16×13 | 8.3828e-4 | 1.56809e-4 | 0.999999987708 |
| `asr.after_conv_blocks` | 1 | 1×480×16×13 | 5.93662e-4 | 1.59082e-4 | 0.999999987347 |
| `asr.after_transformer` | 0 | 20×1280 | 1.20712e-1 | 1.99692e-4 | 0.999999980749 |
| `asr.projected` | 0 | 20×2048 | 1.36338e-4 | 2.71609e-4 | 0.999999963164 |

`after_transformer` 的参考 RMS 为 7.0–7.3，max_abs 约 0.08–0.12 是深层
激活的幅度效应；相对 RMSE 均在 `2.4e-4` 以内，所以不设固定 max-abs 门禁。
`projected` 的参考 RMS 约 0.026，绝对误差在 `1.4e-4` 以内。

`audio.raw_log_mel` 是 clamp 前的诊断值。fixture 的淡入/淡出会产生低于
`max-8` 的 bin，Rust 与 torch 在这些 bin 上的绝对差可到 `3.7e-3`，但模型
实际消费的 normalized/padded 张量在 clamp 后 max-abs 只有 `1.66e-4`。

## 覆盖矩阵

| 项目 | 状态 |
|---|---|
| BF16 mmproj + 真实音频塔，CPU | **通过**（3 个 fixture） |
| 完整 chunk / 1 帧尾部 / 50 帧尾部 | **通过** |
| 真实 525 个音频张量映射 | **通过** |
| 主模型 579 张量结构对照 | **通过**（未加载 30B 权重） |
| Tokenizer / chat template 契约 | **通过** |
| F16 mmproj 运行时音频塔 | 未跑 |
| Q8_0 mmproj 运行时音频塔 | 未跑 |
| GPU 音频塔 | 未跑 |
| 完整 63 GB 主模型转换 | 未跑 |
| 30B CLI/HTTP 端到端转写 | 未跑 |
| Search 工具循环 | **未实现**（出现工具标记时明确报错） |

## 单元与回归

```bash
cargo test --locked --lib models::qwen3::asr -j 4
cargo test --locked --lib app::server::server_mode_tests -j 4
cargo check --locked --bin rust-model-inference
./.venv/bin/python -m unittest \
  tools.converter.search_asr.test_convert_search_asr -v
```

覆盖 prompt 的 audio placeholder 数量、无 system turn、assistant 前缀、
sequential `[i,i,i,0]` 位置、think 块剥离、工具标记拒绝、尾部 token 计数、
Omni 1280/5120/32/20/2048 维度，以及 `qwen3vlmoe` 的音频路由：
audio-only qwen3a 走 ASR，带 vision 的完整 Omni 留在 multimodal。
