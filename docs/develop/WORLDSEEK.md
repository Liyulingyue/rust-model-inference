# WorldSeek-Embedding-Mini 适配记录

模型：https://modelscope.cn/models/WorldSeek-AI/WorldSeek-Embedding-Mini
仓库：`rust-model-inference`，分支 `codex/worldseek-embedding-mini`（2026-12-22，基于 `origin/main` `e7d98052`）。

## 是什么

WorldSeek-Embedding-Mini 是 EmbeddingGemma-2 的蒸馏版，输出 **768 维 L2 归一化**嵌入：

- 文本塔 = EmbeddingGemma-2 骨干（`gemma-embedding2`）：24 层、hidden 512、4 query 头、
  层级 KV 头 1/2、head_dim 512/256、滑动窗口 1024、RoPE NeoX、每层 5-norm 三明治
  （`attn_norm` / `post_attention_norm` / `ffn_norm` / `post_ffw_norm` / `post_norm`）、
  PLE 块（`inp_gate → GELU → ×per_layer_input → proj → post_norm`）。
- 图像塔 = llama.cpp `clip` mmproj，`projector_type = gemma4v`（16 层 ViT，head_dim 64、
  12 头、axial RoPE、merge 3），pooling 后 ×√768、RMS norm unit、`mm.input_projection` 768→512。
- 最终：`output_norm` → `output.weight`（512→768）→ mean pool → L2 normalize。
- 无音频塔。

模型卡要求 query 文本加 `task: ... | query: ...` 前缀；纯图像输入不加前缀，视觉 token 上限 280。

## 资产与哈希

`/Volumes/ROG银-2T/llm_models/WorldSeek-Embedding-Mini/WorldSeek-Embedding-Mini-GGUF/`

- `WorldSeek-Embedding-Mini-mixed34.gguf`（文本，`arch=gemma-embedding2`）
  SHA-256 `32111cd9a42699f278ea245f5c510a44896abf8e40abb1fdb4459c444a469731`，173,860,064 B。
- `mmproj-WorldSeek-Embedding-Mini-mixed34.gguf`（`arch=clip`, `projector_type=gemma4v`）
  SHA-256 `a2a544620f8c35f82b6e85a4a691847dd4d269275f24f3d798b2ba4a9c750419`，109,176,448 B。

混合 Q3_K/Q4_K 为**有损**重量化：对齐契约是归一化向量上的余弦 ≥0.999 + max-abs，**不做逐位声称**。

## 运行

文本：
```sh
rust-model-inference --model WorldSeek-Embedding-Mini-mixed34.gguf \
  --embedding --embedding-output raw \
  --prompt "task: search result | query: a cat lying on a keyboard" --threads 8
```

图像（必须给 mmproj）：
```sh
rust-model-inference --model WorldSeek-Embedding-Mini-mixed34.gguf \
  --mmproj mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
  --embedding --embedding-output raw --image img.png --prompt "" --threads 8
```

HTTP `/v1/embeddings` 支持文本/图像/图+文（`gemma-embedding2` arch 且带 `--mmproj` 时媒体走 mmproj 路径）。
`--embedding` 下传 video/audio 会被拒绝（模型无音频塔）。

## 对齐验证

Oracle：llama.cpp `llama-server`，pin `4fbc76dec`（gemma-embedding2 支持提交 #30054），
实测在 trunk `3d945ca…` 上跑；`--embedding --pooling mean --image-max-tokens 280 -ngl 0`。

```sh
python3 tools/oracle/worldseek/compare_embedding.py \
  --model <text.gguf> --mmproj <mmproj.gguf> --image /tmp/ws_test.png \
  --cli target/release-fast/rust-model-inference --threads 8
```

2026-12-22（Apple M4 / CPU / 8 线程）结果见
[`tools/oracle/worldseek/validation.md`](../../tools/oracle/worldseek/validation.md)：

| Case | cosine | max-abs |
|---|---|---|
| 文本 ×4（含中文） | 0.99938–0.99961 | ≤0.0047 |
| 图像（768×512 → 768×528，176 soft tokens） | 0.999895 | 0.00152 |
| 图+文 | 0.999718 | 0.00311 |

契约测试 `tests/worldseek.rs`（8 项）：
```sh
RMI_WORLDSEEK=<text.gguf> RMI_WORLDSEEK_MMPROJ=<mmproj.gguf> \
  cargo test --profile release-fast --test worldseek
```

## Vulkan / GPU 实测（2026-12-22）

用 `--features vulkan` 构建，在 Apple M4 + MoltenVK 上实跑（真实设备，非软件 ICD），
文本塔与视觉塔的 linear / attention 均走设备（`RMI_COMPUTE_TRACE=1` 下
`compute scope=linear backend=Vulkan` 与 `compute scope=attention backend=Vulkan`）：

| 输入 | CPU total | Vulkan total | 设备 cosine vs CPU | max-abs |
|---|---|---|---|---|
| 文本（15 tokens） | 0.76 s | 0.86 s | 0.99960 | 0.0037 |
| 图像（768×512 → 176 soft tokens） | 12.5 s | 6.0 s | 0.99990 | 0.0014 |

文本短序列在设备上无收益（每 dispatch 固定成本、短输入不值得上设备）；图像/大输入
才有明确加速（本机约 2×）。embedding 模式是**部分 offload**（
`note=no complete device path for this mode`）：linear 投影与 attention 在设备上，
最终 pooling / normalize 留在主机。运行需要 Vulkan 构建：

```sh
cargo build --profile release-fast --features vulkan
rust-model-inference --model <text.gguf> --mmproj <mmproj.gguf> \
  --embedding --embedding-output raw --image img.png --prompt "" \
  --compute vulkan --threads 8
```

`--compute auto` 会在形状合适时自动上设备，`--compute vulkan` 强制；纯 CPU 构建用
默认 `--compute cpu` 即可。设备路径与 CPU 输出在 L2 归一化向量上 cosine ≥0.9999
（有损量化 + 设备精度差异，不做逐位对齐）。

## 实现要点与边界

- 文本塔复用 `embeddinggemma2`，新增 `TextGgufFlavor::LlamaCpp` 按 `gemma-embedding2.` 前缀解析
  metadata；Q3_K `token_embd.weight` 用共享 `embedding_lookup`（borrow 零拷贝）；GGUF 层名
  是 `blk.{i}.post_attention_norm.weight` / `post_ffw_norm.weight`（llama.cpp `llama-arch.cpp`
  583/603 行），不是 Google 单文件风格的 `attn_post_norm` / `ffn_post_norm`。
- 视觉塔走 `clip` mmproj：F16 `v.patch_embd.weight`（conv 16×16×3×768）重排为 owned F32 linear、
  F16 `v.position_embd.weight`；层投影（Q/K/V/out/gate/up/down）F16/F32/BF16 走零拷贝 kernel，
  Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 **一次性 dequant 到 owned F32** 复用共享 SIMD `dot_f32` ——
  仓库 K-quant 在 arm64 只有标量回退（~20× 慢），去量化后视觉塔从 ~38 s 降到 ~12 s（768×512）；
  数值契约不变（dequant 精确 code×scale）。
- 图像 resize 走 llama.cpp mtmd `calc_size_preserved_ratio`（48 对齐、70/280 soft tokens、
  `round` 半进），**不是** Google 单文件风味里 HF 预算式 `image_size()`。
- 媒体 token 序列 = `[BOS, boi(255999), <image|>(258880)×n, eoi(258882), …text]`，与
  llama-server 的插入位置一致（图+文 oracle 对照通过）。
- 与 Google `gemma4-embedding` 单文件路径并存：后者仍走 `from_metadata` / 三塔单 GGUF，
  不受影响；`--embedding` HTTP 媒体分支只在 `gemma-embedding2` arch 且存在 mmproj 时启用。

## 未验证 / 限制

- 真实 768×768+ 大图、双精度离散 GPU 未验（本机 M4 + MoltenVK 已验路径，见上）。
- 官方资产只有 `mixed34`（Q3_K/Q4_K 混合）。按共享 dispatch 设计，一次 oracle 对齐后其他精度
  走同一条路径即可（文本塔全精度；视觉塔 F16/BF16 零拷贝、Q2_K/Q5_K/Q6_K/Q8_0 复用同一
  dequant-once），无需每个精度重跑对齐；对齐数值以官方 `mixed34` 为准，不做逐位声称。
- 模型卡提到的「视觉 token 上限 280」已作为 `--image-max-tokens 280` 对齐；更大的图会按 mtmd
  缩小到预算内。
