# WorldSeek-Embedding-Mini 适配记录

模型：https://modelscope.cn/models/WorldSeek-AI/WorldSeek-Embedding-Mini
仓库：`rust-model-inference`，分支 `codex/worldseek-embedding-mini`（2026-12-22 基于 `origin/main` `e7d98052`；2026-12-28 合并 `origin/main` `b8f0d40f`）。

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

2026-12-23（Apple M4 / CPU / 8 线程，优化后构建）结果见
[`tools/oracle/worldseek/validation.md`](../../tools/oracle/worldseek/validation.md)：

| Case | cosine | max-abs |
|---|---|---|
| 文本 ×4（含中文，oracle 为 pin `4fbc76dec`） | 0.99943–0.99959 | ≤0.0046 |
| 图像（768×512 → 768×528，176 soft tokens） | 0.999788 | 0.002839 |
| 图+文 | 0.999651 | 0.003547 |

图像/图+文的 oracle 是 llama.cpp master `a1798caa4`（trunk `3d945ca`）；
旧 pin `4fbc76dec` 的 gemma4v 图像路径与 master 自身相差 cosine 0.9888，不能作为图像 oracle。
CPU 与 Vulkan 均通过 cosine ≥0.999 契约（Vulkan vs master oracle：文本 0.999501、
图像 0.999730、图+文 0.999583）。

Q3_K 的 aarch64 默认走与 scalar 逐位一致的 NEON 内核；只有设置
`RMI_Q3K_NEON_DOTPROD=1` 时才启用 llama.cpp ARM 同款的 16 元素 span 分组快路径。
该快路径与 scalar 顺序只差浮点尾部（≤1 ULP），启用时按上述有损契约验收；AVX2、
Vulkan shader 和默认 aarch64 路径保持 scalar 顺序。其余 K-quant
（Q2_K/Q4_K/Q5_K/Q6_K）的 GPU↔CPU 逐位 parity 测试仍通过。

契约测试 `tests/worldseek.rs`（8 项）：
```sh
RMI_WORLDSEEK=<text.gguf> RMI_WORLDSEEK_MMPROJ=<mmproj.gguf> \
  cargo test --profile release-fast --test worldseek
```

## 性能（2026-12-23，Apple M4 10 核 / 16GB）

`/v1/embeddings` 稳态中位（warmup + 5 次，含 HTTP；模型已加载，`release-fast`）。
本仓库服务用 8 线程；原生 llama.cpp master `a1798caa4` 用 4 线程（P 核；8 线程在
本机 P/E 核调度下波动极大，不作为对照）。

下表测量时 aarch64 默认启用 Q3_K dotprod 快路径；现在默认是逐位一致的 NEON 内核，
复现下表请设置 `RMI_Q3K_NEON_DOTPROD=1`（启用后 Q3_K 走 llama.cpp ARM 分组、≤1 ULP
的有损快路径；默认逐位路径没有单独记录干净的基准数字）。

| 输入 | 我们 CPU | 我们 Vulkan（强制） | 我们 auto | llama.cpp CPU | llama.cpp Metal |
|---|---:|---:|---:|---:|---:|
| 文本（15 tokens） | 32.9 ms | 258.0 ms | 105.5 ms | 28.3 ms | 10.8 ms |
| 图像（768×512 → 176 soft tokens） | 2652.8 ms | 2807.1 ms | 3102.6 ms | 518.7 ms | 411.4 ms |
| 图+文 | 2726.8 ms | 2863.8 ms | 3.6–7.6 s（抖动） | 519.2 ms | 405.4 ms |

优化前（同机 8 线程、旧构建）为文本 497 ms、图像 11863 ms、图+文 13088 ms：
CPU 图像约 **4.5×** 加速，文本约 **15×** 加速，图+文约 **4.8×** 加速。优化后本机
**CPU 已快于 Vulkan/auto**：

- 大 batch 的量化投影（`rows >= 64`）与视觉大 batch attention 回退 CPU，避免 GPU
  K-quant shader 逐 token 重读权重与逐层提交开销；
- 短文本强制 `--compute vulkan` 仍要付每次 dispatch 的固定成本（~258 ms vs CPU 33 ms）。

因此 Apple Silicon 上建议用默认 `--compute cpu`；GPU 的剩余差距主要是 K-quant
shader 没有 tiled/cooperative 大批量内核（`RMI_GPU_KQUANT_TILED=1` 实测仍慢），
以及原生 Metal 的融合 attention。embedding 模式仍是部分 offload
（`note=no complete device path for this mode`），最终 pooling / normalize 留在主机。
运行 Vulkan 需要：

```sh
cargo build --profile release-fast --features vulkan
rust-model-inference --model <text.gguf> --mmproj <mmproj.gguf> \
  --embedding --embedding-output raw --image img.png --prompt "" \
  --compute vulkan --threads 8
```

`--compute auto` 会在形状合适时自动上设备，`--compute vulkan` 强制；纯 CPU 构建用
默认 `--compute cpu` 即可。设备路径与 CPU 输出在 L2 归一化向量上 cosine ≥0.9995
（有损量化 + 设备精度差异，不做逐位对齐）。

## 实现要点与边界

- 文本塔复用 `embeddinggemma2`，新增 `TextGgufFlavor::LlamaCpp` 按 `gemma-embedding2.` 前缀解析
  metadata；Q3_K `token_embd.weight` 用共享 `embedding_lookup`（borrow 零拷贝）；GGUF 层名
  是 `blk.{i}.post_attention_norm.weight` / `post_ffw_norm.weight`（llama.cpp `llama-arch.cpp`
  583/603 行），不是 Google 单文件风格的 `attn_post_norm` / `ffn_post_norm`。
- 视觉塔走 `clip` mmproj：F16 `v.patch_embd.weight`（conv 16×16×3×768）重排为 owned F32 linear、
  F16 `v.position_embd.weight`；层投影（Q/K/V/out/gate/up/down）的 F16/F32/BF16 与
  Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 **全部零拷贝借用**，量化权重走共享 K-quant 内核。
- aarch64 新增 Q3_K NEON 内核：默认走逐位一致的 NEON；`RMI_Q3K_NEON_DOTPROD=1`
  时显式启用 llama.cpp ARM 同款按 16 元素 span 整数分组的 dotprod 快路径。Q4_K NEON
  改为向量累加器并简化 scale/min 解包。`Q3_KKernel` / `Q4_KKernel` 新增 `forward_batched`：
  每个 token 只量化一次 Q8_K，权重行在 token 间复用；`ops::kernel::dot_batched_rows`
  按 64 输出行 × 64 token 分块，降低激活矩阵重复读取。
- CPU attention：文本塔 QK 与 V 加权改用共享 SIMD `dot_f32` / `attention_value_reduce`；
  视觉塔把 Q/K/V 转成 head-major 连续内存，QK 一次算 4 个 query，V 加权走 NEON 64 维
  寄存器累加；大 batch 视觉 attention（`rows >= 64`）自动回退 CPU。
- HTTP 服务启动时缓存 EmbeddingGemma-2 BPE tokenizer 与 WorldSeek mmproj，避免每个请求
  重建词表 / 重新打开 mmproj。
- mmproj 在 CLI / server 加载时校验 `general.architecture = clip` 与
  `clip.vision.projector_type = gemma4v`；错配组件直接报错，不会跑出噪声。
- 大 batch 的量化投影（`rows >= 64`）跳过 Vulkan，走 CPU NEON；Vulkan 设备 attention
  在 `rows >= 64` 时也回退 CPU（768×512 图像实测设备 attention 慢 ~0.8 s）。
- 图像 resize 走 llama.cpp mtmd `calc_size_preserved_ratio`（48 对齐、70/280 soft tokens、
  `round` 半进），**不是** Google 单文件风味里 HF 预算式 `image_size()`。
- 媒体 token 序列 = `[BOS, boi(255999), <image|>(258880)×n, eoi(258882), …text]`，与
  llama-server 的插入位置一致（图+文 oracle 对照通过）。
- 与 Google `gemma4-embedding` 单文件路径并存：后者仍走 `from_metadata` / 三塔单 GGUF；
  共享视觉 attention 的 head-major 改写与旧 strided 布局有逐位回归测试
  （`head_major_attention_matches_pre_optimization_bits`），`--embedding` HTTP 媒体分支
  只在 `gemma-embedding2` arch 且存在 mmproj 时启用。

## 未验证 / 限制

- 真实 768×768+ 大图、双精度离散 GPU 未验（本机 M4 + MoltenVK 已验路径，见上）。
- Vulkan K-quant 仍缺大批量 tiled/cooperative 内核，本机 M4 上 GPU 路径暂未超过 CPU；
  原生 llama.cpp Metal 仍有约 7× 优势（见上表）。
- 官方资产只有 `mixed34`（Q3_K/Q4_K 混合）。按共享 dispatch 设计，一次 oracle 对齐后其他精度
  走同一条路径即可（文本塔全精度；视觉塔 F16/BF16 与 Q2_K–Q8_0 均零拷贝复用同一批
  内核），无需每个精度重跑对齐；对齐数值以官方 `mixed34` 为准，不做逐位声称。
- 模型卡提到的「视觉 token 上限 280」在 Rust 侧固定为 `CLIP_MAX_SOFT_TOKENS = 280`，
  对齐 llama-server 的 `--image-max-tokens 280`；更大的图会按 mtmd 缩小到预算内。
