# tools/converter

所有 GGUF 转换器、转换器测试和转换必需的数据都集中在这里。
模型专用的 Oracle、trace、README 和构建脚本仍留在 `tools/<model>/`。

## 目录结构

```
converter/
├── arktts/       ← Audio8-TTS-Realistic-Air BF16 主模型 / F32 codec 转换器
├── breeze/       ← 原版与扩展精度转换器
├── bge/          ← BAAI BGE 文本和视觉 embedding 转换器
├── clm/          ← Contrastive-LM 投影头转换器和测试
├── dots/         ← dots writer、转换器和测试
├── dreamx/       ← DreamX 转换器和测试
├── edge0/        ← Edge0-35B MLX-affine 转换器、反量化与测试
├── flung/        ← FLUNG-8B 官方 safetensors → BF16/Q4 GGUF 转换器和测试
├── gliner/       ← GLiNER 转换器和测试
├── minimax_h3/  ← MiniMax-H3 FL2VA、Ref2VA 分片 GGUF 转换器和测试
├── minimind/     ← MiniMind-3 safetensors → `qwen3`/`qwen3moe`、MiniMind2-MoE `.pth` → `minimind2moe` 转换器和测试
├── neohorse/     ← NeoHorse 转换器和测试
├── ovisocr3/     ← OvisOCR3 Qwen3.5 主模型/mmproj 转换器和测试
├── qwen4exp/     ← Qwen4-35B-A3B-FP8 → `qwen4exp`（HC/QSA/PLE/MTP、九种格式、mmproj）
├── qwen_drive/    ← Qwen-Drive 转换器、测试和 source-tensors.json
├── search_asr/    ← Search-ASR `qwen3vlmoe` 主模型与 `qwen3a` 音频 mmproj 转换器和测试
├── sensenova_u1/  ← SenseNova-U1.6-8B-MoT BF16 safetensors → F16 GGUF 转换器和测试
├── unimerge/     ← inclusionAI UniMerge-Qwen3.5 的 6 套主模型和视觉投影器，见 docs/develop/UNIMERGE.md
├── vibevoice/     ← 原版与扩展精度转换器
├── yue2/         ← YuE2 主模型与 decoder-only VAE 转换器
└── utils/        ← 共享 GGUF reader/writer、dtype 和量化工具
```

## 实现边界

| 路径 | 备注 |
|---|---|
| `arktts/convert_arktts.py` | [Audio8-TTS-Realistic-Air](arktts/README.md)：保留主模型 BF16 payload，展开 codec weight norm，导出共享 bundle ID 的配套 GGUF |
| `breeze/convert_breeze_plain.py` | 原版未量化导出 |
| `breeze/convert_breeze.py` | 支持 `--quant bf16/f16/f32/q8_0/q4_0/q4_mixed/q8_mixed/qk_mixed/q6_k` 和 `--codec-quant f32/q8_0` |
| `bge/convert_bge.py` | BAAI `bge-*` 的 BERT/XLM-R、Mistral、Qwen2/Qwen3、Gemma2 权重转换；支持单文件/分片 safetensors 与 PyTorch ZIP `.bin`，输出 `F32` 或 `Q8_0` |
| `bge/convert_bge_visual.py` | Visualized BGE `.pth`、BGE-VL CLIP、LLaVA-NeXT、Screenshot 转换；文本、视觉、projector 和 tokenizer 合入一个 GGUF，输出 `F32` 或 `Q8_0` |
| `clm/convert_clm.py` | CLM 投影头 F32 导出 |
| `dots/convert_dots_tts.py` | dots 专用 writer 与 BF16/Q8_0 导出 |
| `dreamx/convert_dreamx_creator.py` | DreamX 主模型/mmproj 配对导出 |
| `edge0/convert_edge0.py` | Edge0-35B MLX-affine；支持 `--quant lossless/f32/f16/q8_0/q4_0` |
| `edge0/mlx_affine.py` | MLX-affine 反量化（与 `MlxAffineKernel::decode_row` 对齐） |
| `flung/convert.py` | [FLUNG-8B](flung/README.md)：官方 287 张量 BF16 safetensors → 自包含 GGUF；`--type bf16/q4_0/q4_k/q4_k_mixed`，嵌入 config/tokenizer，按张量流式写入 |
| `kreflux_reward/convert.py` | [Kreflux-Reward-9B](../oracle/kreflux_reward/README.md)：427 张量 Qwen3.5 标量 reward 检查点 → BF16/F16/F32/Q8_0/Q4_K/Q5_K/Q6_K GGUF；显式关闭无张量的 MTP，保留 NFC 与 scalar-reward 路由元数据 |
| `minimax_h3/convert.py` | [MiniMax-H3](minimax_h3/README.md) 按 `--variant fl2va` 或 `--variant ref2va` 选择分区。支持 9 种 `--format`，每个分区导出 27 片，相同精度可共享第 14 至 27 片。 |
| `minimind/convert_minimind3.py` | [MiniMind-3 dense/MoE](minimind/README.md)：官方 safetensors → `qwen3`/`qwen3moe`；支持 `--quant f16/f32/bf16/q8_0/q4_0`，校验 Q/K norm、routed expert、tied `lm_head`、tokenizer 和全部形状；K-quant 因 2432 行宽不支持 |
| `minimind/convert_minimind2moe.py` | [MiniMind2-MoE](minimind/README.md)：`.pth` → `minimind2moe`；支持 `--quant f16/f32/bf16/q8_0/q4_0`，校验 routed/shared expert、tied `lm_head` 和 tokenizer；K-quant 因 640/1728 行宽不支持 |
| `neohorse/convert_neohorse.py` | 使用固定 llama.cpp 版本导出 |
| `ovisocr3/convert_ovisocr3.py` | 校验 ModelScope OvisOCR3 的 473 个 BF16 张量，并用固定 llama.cpp `b96806d96061049a5b574269b049bf6241d63d46` 导出 `qwen35` 主模型和 `qwen3vl` mmproj |
| `qwen4exp/convert.py` | Qwen4 FP8 → `qwen4exp`：FP8 block 反量化、HC 合并/拆分、GDN/indexer 合并、PLE shard、MTP、mmproj；九种格式 |
| `qwen_drive/convert_qwen_drive.py` | `inspect`、`export`、`verify` |
| `search_asr/convert_search_asr.py` | [Search-ASR](search_asr/README.md)：流式导出 `qwen3vlmoe` 文本 thinker 与 audio-only `qwen3a` mmproj；支持 `bf16/f16/q8_0` 和 `--only main/mmproj` |
| `sensenova_u1/convert_sensenova_u1.py` | [SenseNova-U1.6-8B-MoT](sensenova_u1/README.md)：原始 BF16 分片 safetensors → 单文件 GGUF，`--quant f16/f32`（默认 `f16`，589 个线性槽位 BF16→F16 lossless；`f32` 全 F32 走参考算术快路径）；527 个 F32 槽位（norm/视觉塔/embedder/ConvDecoder/embed_tokens）精确升 F32；校验 1116 张量契约、`source_config_sha256`、分片 payload 连续性与 F16 值域，支持与已发布 GGUF 对拍 |
| `vibevoice/convert_vibevoice_asr_original.py` | 原版导出 |
| `vibevoice/convert_vibevoice_asr.py` | 扩展精度导出 |
| `yue2/convert_yue2.py` | 导出 `yue2` 主模型和 `yue2_vae` F32 decoder；`--quant bf16/f32/q8_0/q4_0/q4_k_m/q6_k`（默认 `bf16` 零拷贝）；固定协议/tokenizer metadata，原子写入并读回校验 |

## 共享量化工具

`utils/quantize_gguf.py` 把任意 GGUF 转成更小的格式，读取 F32 或 BF16 源，
`--format` 支持 `q8_0` / `q4_k` / `q5_k` / `q6_k` / `f16` / `bf16`，
`--keep NAME` 让指定张量留在源类型（运行时按浮点向量读取的张量需要它）。

K-quant 的编码器在 `utils/kquants.py`：`q4_k` / `q6_k` 是 ggml 参考实现的
向量化移植，`q5_k` 是新增的，同样按 `quantize_row_q5_K_ref` 的结构实现
（16 个候选 scale、`get_scale_min_k4` 的 12 字节子 scale/min 表、
第五位单独存 32 字节）。布局与运行时自己的解码器一致，可以用
`cargo run --example kquant_roundtrip -- <fmt> <values.f32> <payload.bin>`
交叉验证：把 Python 编码的 payload 交给 Rust 解码器，看还原误差。

| 格式 | 每 256 值字节数 | 相对 RMS 误差（高斯样本） |
|---|---|---|
| `q4_k` | 144 | 7.2 % |
| `q5_k` | 176 | 3.6 % |
| `q6_k` | 210 | 1.8 % |
## OvisOCR3

先按文件下载 ModelScope `ATH-MaaS/OvisOCR3`，并准备固定的 llama.cpp
`b96806d96061049a5b574269b049bf6241d63d46` checkout：

```bash
.venv/bin/python -m tools.converter.ovisocr3.convert_ovisocr3 \
  models/OvisOCR3 \
  --llama-cpp /path/to/llama.cpp \
  --outfile models/OvisOCR3-BF16.gguf \
  --mmproj-outfile models/mmproj-OvisOCR3-BF16.gguf
```

The adapter validates the architecture, all 473 BF16 source tensors,
tokenizer and image processor before conversion. It also exports the source
pixel budget (`65536` to `16777216`) into the mmproj metadata. Without these
keys, the runtime falls back to another model's defaults: a 32x32 input yields
9 image tokens instead of the source configuration's 64 tokens at 256x256.
The official README's `448²` to `2880²` values are explicit vLLM overrides,
not the checkpoint's saved defaults; this exporter preserves the saved values.

The validated ModelScope source has `model.safetensors` SHA-256
`aa2311c6b22b07cf3afe9aac6e8bcb02a2b19dd8671b2a91d0b144071577e600` and is
1,706,030,528 bytes. Runtime validation uses a separate fixed llama.cpp
`11fe0215` reference, whose GDN epsilon formula matches the existing runtime.
The older converter pin uses a different normalization formula, so its failing
strict recurrent comparison is not a rounding-only difference or a passing
alignment result. Exact checks cover tokenizer/structure/embedding/initial
zero state; accumulated arithmetic uses independently calibrated numerical
bounds. See [the validation report](../oracle/ovisocr3/README.md) for pins,
hashes, commands, results and coverage limits.


## BGE 转换与推理

先从 ModelScope 下载某个 `BAAI/bge-*` 原始仓库到 `models/`，再在仓库根目录运行：

```bash
.venv/bin/python -m tools.converter.bge.convert_bge \
  models/BAAI-bge-small-en-v1-5 models/bge-small-en-v1.5-Q8_0.gguf \
  --quant Q8_0

./target/release-fast/rust-model-inference \
  --model models/bge-small-en-v1.5-Q8_0.gguf \
  --prompt "hello world" --embedding --embedding-output raw
```

2026-10-13 核对 ModelScope `BAAI` 组织后的纯文本 embedding 清单，共 20 个：

| 家族 | 模型 | 向量维度 |
|---|---|---|
| 英文 BERT | `bge-small-en`、`bge-small-en-v1.5` | 384 |
| 中文 BERT | `bge-small-zh`、`bge-small-zh-v1.5` | 512 |
| BERT base | `bge-base-en`、`bge-base-en-v1.5`、`bge-base-zh`、`bge-base-zh-v1.5` | 768 |
| BERT large | `bge-large-en`、`bge-large-en-v1.5`、`bge-large-zh`、`bge-large-zh-v1.5`、`bge-large-zh-noinstruct` | 1024 |
| XLM-R | `bge-m3`、`bge-m3-retromae`、`bge-m3-unsupervised` | 1024 |
| Mistral | `bge-en-icl` | 4096 |
| Qwen2 | `bge-code-v1` | 1536 |
| Gemma2 | `bge-multilingual-gemma2` | 3584 |
| Qwen3 | `bge-reasoner-embed-qwen3-8b-0923` | 4096 |

转换器覆盖上述 BERT
（中英文 small/base/large、v1.5 和 `bge-large-zh-noinstruct`）、XLM-R
（`bge-m3`、`bge-m3-retromae`、`bge-m3-unsupervised`），以及 decoder-only
（`bge-en-icl`、`bge-code-v1`、`bge-multilingual-gemma2`、
`bge-reasoner-embed-qwen3-8b-0923`）。BERT/XLM-R GGUF 使用 `bert` 架构；
Mistral 使用标准 GGUF `llama` 架构和 Q/K RoPE 排列；其余 decoder 使用
`qwen2`、`qwen3` 或 `gemma2` 架构。BERT/XLM-R 取 CLS 向量，decoder 取
最后一个有效 token 的 hidden state，然后做 L2 归一化。

`F32` 将源浮点权重导出为 F32；`Q8_0` 量化 token embedding 和线性层，norm、bias、
位置表和 token-type 表保留 F32。转换前会检查 tokenizer 词表、必需张量、shape
和未处理的额外张量，避免静默丢权重。

BGE-M3 输出 dense 向量；sparse/ColBERT 输出和 reranker 不在本次范围内。
Decoder query 的任务指令或 ICL 示例由调用方按模型卡拼入 prompt。

另有 8 个视觉仓库，合计覆盖 28 个 BGE embedding 仓库。
`bge-visualized` 仓库的两个 checkpoint 分别转换：

| 家族 | ModelScope BAAI 仓库 / checkpoint | 向量维度 | GGUF 架构与标记 |
|---|---|---|---|
| EVA02 + BERT | `bge-visualized/Visualized_base_en_v1.5.pth` | 768 | `bert` + `bge.visualized` |
| EVA02 + XLM-R | `bge-visualized/Visualized_m3.pth` | 1024 | `bert` + `bge.visualized` |
| CLIP | `BGE-VL-base`、`BGE-VL-large` | 512 / 768 | `bge-vl-clip` |
| LLaVA-NeXT + Mistral | `BGE-VL-v1.5-zs`、`BGE-VL-v1.5-mmeb`、`BGE-VL-MLLM-S1`、`BGE-VL-MLLM-S2` | 4096 | `llama` + `bge.llava_next` |
| Qwen2.5-VL | `BGE-VL-Screenshot` | 2048 | `qwen2vl` + `bge.screenshot` |

```bash
# 下载时明确列出所需文件；分片模型必须下载全部权重分片。
models/.venv/bin/modelscope download --model BAAI/BGE-VL-base \
  model.safetensors config.json tokenizer.json preprocessor_config.json \
  --local_dir models/BAAI-BGE-VL-base

.venv/bin/python -m tools.converter.bge.convert_bge_visual \
  models/BAAI-BGE-VL-base models/BGE-VL-base-Q8_0.gguf --quant Q8_0

# Visualized checkpoint 使用对应原始文本仓库的 config/tokenizer。
.venv/bin/python -m tools.converter.bge.convert_bge_visual \
  models/BAAI-bge-visualized/Visualized_base_en_v1.5.pth \
  models/Visualized-base-Q8_0.gguf --quant Q8_0 \
  --text-model models/BAAI-bge-base-en-v1-5

./target/release-fast/rust-model-inference \
  --model models/BGE-VL-base-Q8_0.gguf --embedding --embedding-output raw \
  --image picture.png --prompt "a red car"

./target/release-fast/rust-model-server \
  --model models/BGE-VL-base-Q8_0.gguf --embedding --port 8080
```

视觉 BGE 支持纯文本、单图和图文融合，均只需一个 GGUF，无需 `--mmproj`。
HTTP `/v1/embeddings` 接受 `{"image":"<base64 image>","prompt":"a red car"}`；
纯文本仍用 `input`，音频/视频返回 400。
CLIP 的文本与图像 projection 相加后归一化；Visualized 的视觉 tokens 与文本一起
经过 BERT/XLM-R；LLaVA/Screenshot 取最后 hidden state 后归一化。
LLaVA 默认使用官方 candidate `[INST]` 模板，支持直传完整 `[INST]` query 模板。
Screenshot 自动选择 text/image/query 模板，也支持直传完整 ChatML 模板，最长 3072 tokens。
Q8_0 只量化行宽为 32 倍数的二维矩阵，其余视觉权重保留 F32。
视觉 decoder 使用 F32 KV；LLaVA 目前逐 token 处理约 2,900 个视觉 tokens，
CPU 图像推理较慢，尚未做批量 prefill 的吞吐优化。

验证：真实 BGE-small-en-v1.5、两版 small-zh、M3 原始权重转换和 CLI 已运行，
四种文本 decoder 的真实分片索引共 1,490 个张量已核对。
文本与四种视觉家族的 F32/Q8_0 合成 CLI fixtures、无 mmproj 的视觉 HTTP 路径通过。
真实 CLIP base/large、Visualized base/M3 的 F32/Q8_0，及 Screenshot、LLaVA-v1.5-zs 的 Q8_0 已完成三种输入检查；完整覆盖及哈希见 [验证记录](../oracle/bge/verification.json)。
按本次要求，量化、F16/BF16 舍入、GELU 查表和其它有损算子全部跳过数值对齐；
7 类无损标量算子的 44 组输入、208,828 个 F32 位模式与固定 GGML Oracle 一致。
Tokenizer 独立比较 IDs；这些检查不建立完整模型、SIMD 或 Q8_0 的逐位结论。
见 [Oracle 复现与边界](../oracle/bge/README.md)。

```bash
BGE_RUST_BIN=target/release-fast/rust-model-inference \
  BGE_SERVER_BIN=target/release-fast/rust-model-server \
  .venv/bin/python -m unittest tools.converter.bge.test_convert_bge \
  tools.converter.bge.test_convert_bge_visual tools.oracle.bge.test_compare -v
```

## yue2 量化支持现状

VAE 恒为 F32，仅主模型可量化。只有 338 个 transformer 投影 + 2 个
`time_embedder` 矩阵参与量化；1-D norm、两个 184704 宽的词表矩阵以及
position / bridge 查表保持 BF16（loader 走 `load_f32_tensor`，且对量化误差最敏感）。

| `--quant` | 体积 | 张量 | 转换耗时 | Rust 端加载 | 验证 |
|---|---|---|---|---|---|
| `bf16` (default) | 7.26 GB | 628 × BF16 | 零拷贝 | ✅ | 10.24 s 音频，peak 0.86 |
| `f32` | 12.91 GB | 394 F32 + 234 BF16 | 快速 | ✅ | 用于排查量化误差 |
| `q8_0` | 4.61 GB | 394 Q8_0 + 234 BF16 | 25 s | ✅ 加载 | ⚠ **NAR 崩坏**，见下 |
| `q4_0` | 3.20 GB | 394 Q4_0 + 234 BF16 | ~50 s | ✅ | 类型往返校验通过 |
| `ar_q8_0` | 5.94 GB | 196 Q8_0 + 198 BF16 | ~100 s | ✅ | AR -21%、端到端 -13%；**另一首曲子** |
| `q4_k_m` | ~3.2 GB | 混合 Q4_K / Q6_K | Q6_K 已加速，完整导出待重测 | ✅ | 见下 |
| `q6_k` | 3.93 GB | 394 Q6_K + 234 BF16 | 已批量化，完整导出待重测 | ✅ | 见下 |

体积为按张量精确计算值（量化目标 394 个 / 2.82 B 参数，其余 0.81 B 保持 BF16）；
`q8_0` 的 4.61 GB 与实测导出 4.62 GB 一致。

`q4_k_m` 对 `v_proj` / `down_proj` 用 6-bit block，其余 4-bit，与 Edge0 的策略一致。

> ⚠ **Q8_0 / Q4_0 会毁掉 YuE2 的 NAR 声学流。** 量化本身正常（逐张量反量化
> SNR 约 45 dB），但 NAR 是 flow-matching 扩散求解，误差随步数放大：实测 1 步可听、
> 4 步和 32 步都是一团浆糊，而同样配置下 BF16 完全正常。用
> `RMI_YUE2_LEGACY_ATTN=1` 切回原始注意力后 Q8_0 一样崩坏，故与注意力实现无关。
> **出成品音频必须用默认的 `bf16`**；量化模式仅供测速与 AR 阶段单点验证。
> 详见 `docs/usage/yue2.md` §2.1。

Q6_K 量化已改为 NumPy 分块向量化：保留 19 个候选及原有 F64 顺序累加、F32/F16
舍入和编码布局，每批最多 1024 个 256 元素块，不新增依赖。与 `e7f0cc8` 的标量
实现对照，M3 Max / Python 3.12 / NumPy 2.5.3 上，真实 YuE2
`model.layers.0.mlp.down_proj.weight` 的前 1,048,576 个权重，三次中位数从
7.886 s 降到 0.129 s（约 61 倍）；同一完整 2048×6144 矩阵单次对照从
108.516 s 降到 1.504 s（约 72 倍），两组输出均逐字节一致。这是 Q6_K 编码耗时，
**不是完整模型导出的提速倍数**；Q4_K 搜索及 NAR 的量化限制不变。

批大小现在由 `K_SEARCH_MAX_BLOCKS = 256` 显式封顶，而不是从字节预算推出来：
Q4_K 每个 super-block 的瞬时 F64 中间量约 40 KiB，5 GiB 预算会要 32k 块，
中间量全部冲出缓存，峰值 RSS 达 5.5 GiB。单线程 NumPy、8.4M 值实测，Q4_K
从 2.22 M values/s、5.5 GiB 变为 3.35 M values/s、150 MiB；搜索按
super-block 独立，各批大小输出逐字节一致，定值摘要不变。

回归检查：

```bash
python -m pytest -q tools/converter/utils/test_kquants.py \
  tools/converter/edge0/test_convert_edge0.py tools/converter/yue2/test_convert_yue2.py
```

本机样例音频见 `models/YuE2-gguf/samples/`（`/models/` 已被 `.gitignore` 忽略，不随仓库分发）。

## breeze 量化支持现状

| `--quant` | 输出文件 | 用途 | Rust 端加载 | 验证 |
|---|---|---|---|---|
| `bf16` (default) | `breeze-tts-2-BF16.gguf` | 与原始 checkpoint 字节一致 | ✅ | 与原 `plain.wav` md5 一致 |
| `f16` | `breeze-tts-2-F16.gguf` | BF16 → F16 重编码 | ✅ | 59 frames / 222K wav |
| `f32` | `breeze-tts-2-F32.gguf` | BF16 → F32 重编码 | ✅ | 44 frames / 166K wav |
| `q8_0` | `breeze-tts-2-Q8_0.gguf` | learned 2D weight 矩阵量化到 Q8_0 | ✅ | 29 frames / 17s **3.6× speedup**（v3 baseline；md5 `b051f3c1...`） |
| `q4_0` | `breeze-tts-2-Q4_0.gguf` | learned 2D weight 矩阵量化到 Q4_0 | ⚠️ | 45 frames / 173K wav — **输出退化**（结尾 300ms RMS 1207，无干净收尾）；v1 基线时代测得 128 frames，见 §1.7 |
| `q4_mixed` | `breeze-tts-2-Q4_MIXED.gguf` | floor 层（embedding / lm_head / 低层 encoder）BF16 + 其余 learned 2D Q4_0 | ✅ | 36 frames / 138K wav — 偏差 +24%（Q4_0 的一半），干净收尾；但 3.6G 与 Q8_0 同尺寸、同速度，**无部署优势，Q8_0 仍为推荐档** |
| `q8_mixed` | `breeze-tts-2-Q8_MIXED.gguf` | 与 q4_mixed 同样的 floor 层选择，但 floor 层量化到 Q8_0（而非保 BF16）+ 其余 learned 2D Q4_0 | ✅ | 35 frames / 134K wav — 偏差 +20%，干净收尾；**2.6G（Q8_0 的 72%）**，尺寸/保真落在 Q8_0 与 Q4_0 之间的真实折中档 |
| `qk_mixed` | `breeze-tts-2-QK_MIXED.gguf` | q8_mixed + above-floor hidden 矩阵用 Q4_K（行宽非 256 倍数的回退 Q8_0） | ⚠️ | 26 frames（-10%）但 **rms 3115 / 尾部 768——帧数对了，音频特性劣化**（音量结构失真）；保真轴没有白拿 |
| `q6_k` | `breeze-tts-2-Q6_K.gguf` | learned 2D 权重**全量替换**：行宽 256 倍数的用 Q6_K，其余回退 Q8_0 | ⚠️ | 50 frames / 192K wav — **尾部 737 不归零 + rms 1780**（语音正常但句末多出一段爆音）；3.1G 只比 Q8_0 的 3.6G 小 14%。运行时 k-quant 链路已逐项验证正确，劣化来自 AR token 发散（见下） |

2026-12-18 端到端实测（同机同日同二进制，prompt "你好。" seed 42，`--compute cpu`）：
BF16 29 / Q8_0 29 / Q4_0 45 / Q4_MIXED 36 / Q8_MIXED 35 / QK_MIXED 26 frames；Q8_0 wav md5 与
v3 baseline 逐位一致（`b051f3c1...`）。Q4_MIXED 文件构成为 1340×BF16（2.38 GiB）+
826×Q4_0（1.15 GiB）+ 64×F32 张量；Q8_MIXED 为 615×BF16（0.24 GiB，norm/codebook 等
must-keep 张量）+ 413×Q4_0（1.15 GiB，hidden 矩阵）+ 55×Q8_0（1.14 GiB，floor 层
含两张 embedding 表）+ 32×F32；QK_MIXED 为 615×BF16 + 298×Q4_K（0.94 GiB）+
170×Q8_0（1.54 GiB，floor 层 + 行宽非 256 倍数的回退层）+ 32×F32。floor 层用 BF16 是
保精度的下限——代价是 embedding/lm_head 占回全部尺寸优势；q8_mixed 把 floor 降为 Q8_0
后文件落到 2.6G，保真还略好于 q4_mixed（+20% vs +24%），不再被 Q8_0 全轴压制。
qk_mixed（Q4_K hidden）帧数最近（26 vs 29）但音频 RMS 劣化（整体 RMS 3115，其他档
764–1141；尾部 768 不归零）——**帧数不是充分指标**，见 COMPLETED_NOTES §4.49。
2026-12-21 追加 Q6_K 全替换：50 frames / 192K wav，文件为 336×Q6_K（1.98 GiB）+
132×Q8_0（0.76 GiB，行宽非 256 倍数的回退层与两张 embedding 表）+ 615×BF16 + 32×F32
= 2.97 GiB。

### k-quant（Q4_K / Q6_K）在 Breeze TTS 上的结论（2026-12-21）

Q6_K 全替换跑完后，QK_MIXED 与 Q6_K 的 e2e 劣化触发了完整排查。结论是**运行时没有 bug**，
劣化来自模型本身的敏感性；下面是可复核的证据链：

**运行时链路逐项验证正确**

- 11 个真实张量（Q4_K / Q6_K，in-width 6144 / 2048 / 1024）走生产
  `QuantizedTensor::matmul`，与 numpy 反量化真值对比误差 0.62%–0.85%（量化噪声量级）；
- e2e 真实激活下 21 个 backbone linear 的输出与 numpy 真值误差 0.17%–2.0%
  （激活 absmax 达 344、std 仅 0.02–2.2 的重尾分布也覆盖到了）；
- `embedding_lookup_q6_k` / `embedding_lookup_q4_0` 与 numpy **逐位精确**；
- 两档 GGUF 全部 1115 张量结构审计通过：dims 与 BF16 逐张量一致、payload 长度精确、
  解码有限且幅度与 BF16 相符；
- e2e 跑在 `--compute cpu` 下**无任何 GPU dispatch**（`RMI_GPU_TRACE_MATMUL` 计数为 0）。

**k-quant 的隐性代价是激活量化路径**：k-quant kernel 需要 Q8_K 激活（每 256 元素一个
scale），Q4_0/Q8_0 用 Q8_0（每 32 元素一个 scale）。重尾激活把 scale 拉大 → 激活量化误差
0.29%–2.36%（Q8_K）vs 0.04%–1.02%（Q8_0）。不过总账上 k-quant 仍然更准：
**Q6_K + Q8_K = 1.7% vs Q4_0 + Q8_0 = 6.1%**（Q4_0 的权重误差其实高达 8.9%，不是常以为的 2%）。

**为什么更准的档反而更脏**：Breeze 的 AR token 选择是混沌阈值系统。首步 token 各档一致
（id 404），但 Q8_MIXED 第 1 步、Q6_K 第 2 步、Q4_0 第 3 步就与 BF16 分叉；分叉之后
utterance 等于另一次抽样，「帧数 / rms / 尾部」不再单调反映保真——所以 Q6_K（更准）
比 Q4_0（更糙）更脏并不矛盾。失效形态也随误差档位不同：Q6_K / Q4_0 是**语音正常但句末
不停**（尾部多出一段更响的爆音，100ms 包络峰值 188 vs 首段 119）；QK_MIXED（body 误差
7.3%）则是**全程无静音的连续噪声**（首段谱质心 3815Hz）。

**部署结论**：Breeze TTS 上 k-quant 没有部署价值（Q6_K 3.1G 且更脏，QK_MIXED 2.9G 最脏，
两者都比已验证干净的 Q8_MIXED 2.6G 差）。Q6_K 转换器能力保留（通用且已验证正确），
但不列为 Breeze 推荐档；Breeze 的可用档仍是 Q8_0 / Q8_MIXED / Q4_MIXED。

### 试听（2026-12-21，人耳，单 prompt 单 seed）

7 档 wav（`out/breeze/*.wav`）经试听：**基本都能听到「你好」几个字，音调、节奏各有
不同，个别档几乎没有可用性，但仍旧能听出是「你好」** ⇒ 内容级保真通过。

这条反馈与上面的波形结论自洽：AR token 分叉改写的是同一句话的**另一种实现**（韵律、
时长不同），不是把模型搞坏——「量化换了实现」而非「量化毁了内容」。但它**不覆盖**：
跨档优劣顺序（试听明确说音调节奏各异，排不出保真序）、Q6_K / Q4_0 的**句末爆音**
（模型没停，工程上是真实缺陷）、以及韵律一致性。

⇒ 档位推荐维持不变：**Q8_0 / Q8_MIXED / Q4_MIXED** 为 Breeze 可用档。正式的
「多 prompt × 多 seed × 盲评 A/B + 词错率/韵律相似度」协议仍开放，见
COMPLETED_NOTES §4.51。

### ASR 回读读数（2026-12-21，机器可复现）

`tools/oracle/breeze/asr_tier_check.py` 用 Cohere Transcribe 2（BF16）把每档 wav 回读
成文本 + 词级时间戳，给出两个可回归的标量：**CER**（内容保真）与 **gap**（相邻识别词
之间的最长静音，断裂缺陷的量化）：

| 档 | CER | gap | 语音跨度 | 转写 |
|---|---|---|---|---|
| BF16 | 0.000 | 0.00s | 0.46s | 你好 |
| Q8_0 | 0.000 | 0.00s | 0.40s | 你好 |
| Q8_MIXED | 0.000 | 0.00s | 0.39s | 你好 |
| Q4_MIXED | 0.000 | 0.00s | 0.63s | 你好 |
| Q4_0 | 0.000 | 0.00s | 0.47s | 你好 |
| **Q6_K** | 0.000 | **2.88s** | 3.75s | 你好 |
| **QK_MIXED** | 0.000 | 0.00s | **1.68s** | 你好 |

**CER 全 0** ⇒ 内容级保真机器可复现地确认（与试听一致）；**Q6_K 的 gap 2.88s** 把它的
句末爆音自动抓出来（两字相隔 2.9 秒）；**QK_MIXED 的 span 1.68s**（BF16 的 3.6 倍）
对应它的连续噪声。注意单一指标不够：Q4_0 的爆音在 gap 上不显形，需要波形尾部能量
那一维补上。用法与三个陷阱（重采样系数、识别器别量化、单 prompt 的 CER 没有分辨力）
见 `tools/oracle/breeze/README.md`；完整协议见 TODO-136 / COMPLETED_NOTES §4.52。

`--codec-quant` 默认 `f32`；可设 `q8_0` 把 Mimi codec 的 learned 2D weight 也量化。

**保持源精度的张量**（不受 `--quant` 影响）：
- `codec_model.*` — Mimi codec 快照（BF16 conv 权重、F32 codebook 标志）
- `depth_decoder.codebooks_head.weight`、`text_encoder.embed_tokens.eoi_embedding`
- 全部 norm weight（`*.norm.weight`、`*.layers.{i}.{input_layernorm,...}.weight`）

这些张量走 `core::tensor::load_f32_tensor`（仅 F32/BF16）。量化它们会破坏
loader；除非 `load_f32_tensor` 也扩到接受 Q 类型，否则永远保留源 dtype。

## edge0 量化支持现状

Edge0-35B 的源 checkpoint **已经是 MLX 4-bit affine 量化**（`group_size=64`，
router 为 8-bit），不是原始 BF16。所以这里的 `--quant` 语义与 breeze 相反：
除 `lossless` 外都是**第二次**有重量化。

| `--quant` | 输出张量类型 | payload | 用途 | Rust 端加载 |
|---|---|---|---|---|
| `lossless` (default) | packed U32 → GGUF I32 | 19.0 GB | 架构对齐，oracle 逐位验证 | ✅ `MlxAffineKernel` |
| `f32` | 全部矩阵 → F32 | 129 GiB | affine 展开的最高保真参考 | ✅ 但内存不足时不可用 |
| `f16` | 全部矩阵 → F16 | 64.6 GiB | 通用 GGML 消费者 | ✅ |
| `q8_0` | 全部矩阵 → Q8_0 | 34.3 GiB | 通用 GGML 消费者 | ✅ |
| `q4_0` | 全部矩阵 → Q4_0 | 18.2 GiB | 通用 GGML 消费者 | ✅ |

`lossless` 保持字节完全一致，因此是唯一能跑 scalar oracle 的格式。其他模式把
affine group 展开成 F32 后重新编码，`scales`/`biases` 随之合并进矩阵、不再单独
输出；norm、SSM 参数和 LoRA 仍保留源精度。metadata 记录 `edge0.quant.mode`，
`edge0.quant.group_size` 只在 `lossless` 下出现。

`load_affine` 按张量类型分派：I32 走 `load_packed`（`MlxAffineKernel`），F32/F16/
Q8_0/Q4_0 走 `load_expanded`（通用量化 kernel，按 expert 步长切片）。所以除
`lossless` 外的所有模式都能被 Rust 加载推理。

**历史实测（lossless 仍使用逐元素标量点积的版本；`Hello`，greedy，官方参考 `[9419, 0, 2500, 628]`）：**

| 模式 | 文件大小 | 生成速度（8 线程） | token IDs |
|---|---|---|---|
| `lossless` | 19 GB | 0.1 t/s | ✅ 逐位一致 |
| `q4_0` | 18.2 GB | **22.9 t/s** | ✅ 逐位一致 |
| `q8_0` | 34.3 GB | 16.8 t/s | ✅ 逐位一致 |
| `f16` | 64.6 GB | 8.7 t/s | ✅ 逐位一致 |

当时 `q4_0` 因复用通用量化 kernel，实测比 `lossless` 快 **229×**，是推荐的生产格式。
当前 lossless 已改用按行解码和共享 SIMD 点积，MoE 也接入了线程池；上表不是当前版本的性能测量。
`f32` 需要 129 GiB，原测试机器内存不足。

反量化公式（`mlx_affine.py` 与 `src/ops/kernel/mlx_affine.rs` 必须一致）：

```
value(row, col) = bf16(scales[group]) * q + bf16(biases[group])
group           = row * (n_in // 64) + col // 64
```

## utils 现状（`converter/utils/gguf.py`）

公开符号：

```python
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0, GGML_I64, GGML_BF16
GGUF_ALIGNMENT (= 32)
Q8_0_BLOCK, Q8_0_BLOCK_BYTES
Tensor, Safetensors, open_safetensors, validated_dir
bf16_to_f32, f16_to_f32, bf16_to_f16, f32_to_bf16, f32_to_f16, f32_values
quantize_q8_0, quantize_q4_0, bf16_bytes_to_q8_0
GgufWriter, TensorPayload, gguf_dims, emit_tensor
read_gguf_directory, read_gguf_tensor_bytes
load_latent_stats
```

`utils` 的 writer 与 dots writer 在原子写入、覆盖及读回校验上行为不同，
不可直接互换；dots 的 Q8 量化也使用不同的缩放计算方式，故未合并。

## 跑测试

```bash
PYTHONPATH=. python3 -m unittest \
  tools.converter.breeze.test_convert_breeze_plain \
  tools.converter.breeze.test_convert_breeze \
  tools.converter.dots.test_convert_dots_tts \
  tools.converter.dreamx.test_convert_dreamx_creator \
  tools.converter.flung.test_convert \
  tools.converter.neohorse.test_convert_neohorse \
  tools.converter.qwen_drive.test_convert_qwen_drive \
  tools.converter.vibevoice.test_convert_vibevoice_asr_original \
  tools.converter.vibevoice.test_convert_vibevoice_asr \
  tools.converter.yue2.test_convert_yue2

# edge0 的反量化测试是 pytest 风格（用 parametrize），单独跑
PYTHONPATH=. python3 -m pytest tools/converter/edge0/test_convert_edge0.py
```

## 不变原则

- 转换代码只放在 `tools/converter/<model>/`，旧路径不保留包装或软链接。
- Oracle、trace 和构建脚本继续放在 `tools/<model>/`。
- 更改已使用的 utils API 时，保持现有输出的字节兼容。
