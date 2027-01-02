# Search-ASR 对齐验证

日期：2026-12-10。固定 revision
`3e5dacce2b568c67572f8b51d2de889a7d71dcbd`。

## 结论

真实 BF16 mmproj 的 Qwen3A 音频塔已在 CPU 上与官方 Transformers 5.6.2
`Qwen3OmniMoeAudioEncoder` 做过容差对齐。三个 fixture（1.00 s / 1.01 s /
1.50 s）覆盖完整 chunk、1 帧尾部 chunk 和 50 帧尾部 chunk；所有检查点通过
[`compare_trace.py`](compare_trace.py) 的 `--check` 门禁。

音频塔支持 CPU 和 Vulkan 混合执行。解码器的 GPU 验证使用缩小版 MoE。
**完整 63 GB 转换和 30B CLI/HTTP 生成已验证**（2027-01-01，见下文
「30B 端到端」一节），Search 工具循环未实现。

> **2027-01-01 复测**：这套流程此前在分支上**不可复现**——
> `search_asr_audio_tower_trace` 与三个 `RMI_SEARCH_ASR_*` 环境变量在
> 2ce85a2c（合并 main、换掉 `mel_encoder.rs`）里被一起丢掉，而 libtest 对
> 「过滤器没匹配到」也返回 ok ⇒ 那条命令**静默成功**。测试与三个环境变量
> 已加回来。
>
> 同一轮还查出一件事：`asr.after_transformer` 检查点报的是 `scratch.normed`，
> 而 `audio_projector` 已经把那个缓冲改写成 **post_ln** 的输出了 ⇒ 名字叫
> 「Transformer 之后」、值却是「投影器的输入」，与参考实现取的量
> （Transformer 之后、post_ln 之前）对不上。改成报 `hidden.values` 之后
> 门禁才真的过：改之前那一版的相对 RMSE 是 **0.976**、cosine 0.55
> （**失败**），改之后是 **1.76e-4** / 0.99999998（**通过**）。

## 固定资产

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `model-00001-of-00013.safetensors` | 4,997,903,800 | `d5517c7f60661bb302a5372f4eb8135345d1691e4c3827be1b9b997529819e9f` |
| `mmproj-Search-ASR-BF16.gguf` | 1,304,643,872 | `ddf66bd8e39e38c84ae3bc5ef7bc139e17d8785c427fe919a71ecb874cc36506` |
| `mmproj-Search-ASR-F16.gguf` | 1,304,643,872 | `fe6000373a7c8c8aceb5326ddf19012e1e7bc4d2050cba984012285f3ca2b14a` |
| `mmproj-Search-ASR-Q8_0.gguf` | 710,826,272 | `9aed9998fca4e5129c97e59cab9d40f89e64c460e4373bb10a67d91dc177bde7` |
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

门禁定义见 [`README.md`](README.md#bf16-参考门槛)。`rel_rmse` 为相对 RMSE，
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

## F16、Q8_0 与 BF16 参考的差异

2026-12-16 在 macOS arm64 CPU 上复测，使用相同的三个 WAV 和 BF16
参考输出。F16 三组全部通过，Transformer 和投影的最大相对 RMSE
分别为 `2.37418e-4` 和 `2.98910e-4`。

下表为 Q8_0 相对 RMSE。每组只有这两个检查点超出 BF16 的
`1e-3` 阈值，PCM、mel 和卷积均通过。三次 `--check` 都返回 1，
stdout 末行和 stderr 均列出相同的两个失败项。

| WAV | `asr.after_transformer` | `asr.projected` |
|---|---:|---:|
| 1.00 s | 0.00900664 | 0.0196408 |
| 1.01 s | 0.033215 | 0.0366893 |
| 1.50 s | 0.0101937 | 0.0199843 |

这些值包含 Q8_0 量化损失。BF16 阈值不能直接用于验收 Q8_0，
还需同精度参考来分离实现误差。此处保留原阈值，不按这三组结果反推门槛。

## Vulkan 复测（2026-12-16）

Apple M4，MoltenVK，单线程。用上述同一套权重和 WAV，按
[复现步骤](README.md) 设置 `RMI_SEARCH_ASR_COMPUTE`。1 秒样例在
`cpu`、`auto`、`vulkan` 三种模式分别运行。Auto 和 Vulkan 各提交 230 次，
包括 3 次卷积、32 次注意力和 195 次投影。两个尾部样例在 Vulkan 下各提交
233 次。[耗时记录](performance.json) 仅统计音频塔。

| 音频塔 | Vulkan 投影相对 RMSE，按 1.00 / 1.01 / 1.50 s 与 BF16 参考比较 | 1.00 s Vulkan 与同精度 CPU 的投影相对 RMSE |
|---|---|---:|
| BF16 | 0.0002541 / 0.0003547 / 0.0002602 | 0.00003487 |
| F16 | 0.0002549 / 0.0003555 / 0.0002606 | 0.00003663 |
| Q8_0 | 0.02134 / 0.04399 / 0.01961 | 0.01810 |

BF16、F16 三组均通过原有门槛。Q8_0 三组均在 Transformer 和投影处
超出 BF16 门槛。同精度 Q8_0 也有偏差，尚未验证真实语音的字错率。

解码器测试 `search_asr_moe_prefill_and_decode_use_device` 用合成输入和
两名专家，CPU 和 Vulkan 均生成 token `[4, 7, 7]`，Vulkan 预填充提交
14 次，后续解码提交 12 次。

另用真实 Q8_0 音频塔和缩小的 Q8_0 decoder 验证进程入口。保留首分片的
第一层及前两个专家，使用合成词表、词嵌入、最终归一化和输出头。
CLI 传入 `--audio parity-1s.wav --prompt abc --max-tokens 256`，
HTTP 向 `/v1/audio/transcriptions` 上传同一 WAV 和 `prompt=abc`。
三种计算策略各跑两个入口，均输出相同的 256 个字符（重复的 `ab`）。
这只验证入口和生成流程，不能用于判断转写质量。

用无效的 `VK_ICD_FILENAMES` 模拟驱动不可用时，CLI 的 `--compute auto`
记录 CPU 回退并完成 3 token 生成，`--compute vulkan` 在加载模型前报告
缺少可用设备。

## 30B 端到端（2027-01-01）

在 aarch64 / NVIDIA 共享内存机器（121 GiB，20 核）上按 [`README.md`](README.md) 的流程实跑
**不改源码**。

### 完整 63 GB 转换

| 产物 | 大小 | 说明 |
|---|---:|---|
| `Search-ASR-Q8_0.gguf` | 32,484,494,112 B（30.25 GiB） | 579 张量，Q8_0 |
| `mmproj-Search-ASR-Q8_0.gguf` | 710,826,272 B | 526 张量，Q8_0 |
| `mmproj-Search-ASR-BF16.gguf` | 1,304,643,872 B | 526 张量，BF16（对拍用） |

转换器流式读取 13 个 BF16 分片（59.08 GiB），不需要把整个模型放进内存。

### CPU 端到端

| 入口 | 命令 | 结果 |
|---|---|---|
| CLI | `--model Search-ASR-Q8_0.gguf --mmproj mmproj-Search-ASR-Q8_0.gguf --audio parity-1.5s.wav --temp 0` | `A.`（37 prompt tokens / 20 audio tokens / 2 output tokens，37.6 s） |
| HTTP | `POST /v1/audio/transcriptions`（multipart） | `{"text":"A."}` —— 与 CLI **逐字相同** |
| HTTP | `POST /v1/audio/transcriptions_json`（base64 `input`） | `{"text":"A."}` —— 与 CLI **逐字相同** |

（fixture 是四音合成信号，不是语音，输出 `A.` 是模型对它的转写。）

### Vulkan 端到端

`--compute vulkan` 下音频塔的 Transformer 与 projector 走设备
（卷积栈按设计留在 CPU）：

| 阶段 | CPU | Vulkan |
|---|---:|---:|
| 音频塔（1.5 s） | 1.373 s | **0.206 s**（Transformer 部分 1.199 s → 0.043 s） |
| 解码器（prefill + decode） | 35.906 s | 9.363 s |
| 合计 | 37.594 s | 10.031 s |

答案与 CPU **逐字相同**（`A.`）。

> 解码器这一档是 **partial** 模式：日志里写着
> `backend=partial arch=qwen3vlmoe note=no complete device path for this
> architecture`，即 MoE 解码器没有整条设备路径，能卸载的部分卸载。
> 严格 Vulkan 下**逐 token 相同**的证据仍然只有那个缩小版 MoE 的
> `search_asr_moe_prefill_and_decode_use_device`。

## 覆盖矩阵

| 项目 | 状态 |
|---|---|
| BF16 mmproj + 真实音频塔，CPU | **通过**（3 个 fixture） |
| 完整 chunk / 1 帧尾部 / 50 帧尾部 | **通过** |
| 真实 525 个音频张量映射 | **通过** |
| 主模型 579 张量结构对照 | **通过**（已加载 30B 权重） |
| Tokenizer / chat template 契约 | **通过** |
| F16 mmproj 运行时音频塔 | CPU 通过（3 个 fixture） |
| Q8_0 mmproj 运行时音频塔 | CPU 运行成功，3 组均超出 BF16 阈值，同精度对齐待验证 |
| Vulkan 音频塔 | Apple M4，三种精度均有提交，Q8_0 超出 BF16 阈值 |
| 完整 63 GB 主模型转换 | **通过**（Q8_0 主模型 32.5 GB + 音频 mmproj） |
| 30B CLI 端到端转写 | **通过**（CPU；`--compute vulkan` 同样通过） |
| 30B HTTP 端到端转写 | **通过**（`/v1/audio/transcriptions` 与 `/v1/audio/transcriptions_json`，与 CLI 逐字相同） |
| Search 工具循环 | **未实现**（出现工具标记时明确报错） |

## 单元与回归

```bash
cargo test --locked --lib models::qwen3::asr -j 4
cargo test --locked --lib app::server::server_mode_tests -j 4
cargo check --locked --bin rust-model-inference
./.venv/bin/python -m unittest \
  tools.converter.search_asr.test_convert_search_asr tools.oracle.search_asr.test_compare_trace -v
```

覆盖 prompt 的 audio placeholder 数量、无 system turn、assistant 前缀、
sequential `[i,i,i,0]` 位置、think 块剥离、工具标记拒绝、尾部 token 计数、
Omni 1280/5120/32/20/2048 维度，以及 `qwen3vlmoe` 的音频路由：
audio-only qwen3a 走 ASR，带 vision 的完整 Omni 留在 multimodal。
