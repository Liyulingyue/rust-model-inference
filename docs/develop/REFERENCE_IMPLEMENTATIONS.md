# 参考实现与 Oracle 清单

> 更新于 2026-12-11。这里记录本项目实际参考过的外部实现，以及用于回归对齐的固定 Oracle。

“参考源码”只表示实现时对照过其格式、算子或模型逻辑；“Pinned Oracle”则表示仓库提交已固定，并有构建脚本、补丁或回归测试。二者不能混用：没有 pin 和可执行测试的仓库，不能作为当前结果已经对齐的证据。

> **复刻 ggml 算术的边界**：仓库默认用自己的算子（`dot_f32` 等），`_ggml` 后缀的函数
> 只在「无法绕开的精度问题 / 行为对齐问题 / 行为对齐测试 / 精确数值测试」四种情况下引入。
> 已有 `_ggml` 函数的清单、存在理由与收口方向见
> [`GGML_PARITY_BOUNDARY.md`](GGML_PARITY_BOUNDARY.md)。
>
> **权威顺序**：官方实现 > pinned llama.cpp > 仓库自写参考，口径与理由见
> [`GGML_PARITY_BOUNDARY.md`](GGML_PARITY_BOUNDARY.md) 的「参考实现的权威顺序」。
> 本文件是**清单**（谁被 pin 了、在哪、能不能跑），**口径**在那份文档里：一张
> `Pinned Oracle` 的牌子说明「有这个可执行的对拍」，不说明「与它逐位相同」。

## 状态分级

| 状态 | 含义 |
|---|---|
| `Reference only` | 实现时翻阅过源码/文档但未固定 commit，无可执行回归 |
| `Pinned Oracle` | 上游 commit 固定，有构建脚本 + trace patch + `tests/*_reference.rs`，可端到端跑通并 bit-exact 对照 |
| `Pinned numpy oracle` | 不依赖 C++ fork，由 `numpy` / `gguf` / `torch` 直接 replay GGUF，按 byte / f32 bits 对比（如 Breeze TTS、MiniCPM5、LFM2-MoE）。构建成本远低于 C++ Oracle，但覆盖不到 CPU 算子 bug；与 C++ Oracle 共存时视为补充 |
| `Pending pin` | 已选型（fork 已知或代码路径已确定），但尚未固定 commit 或尚无构建脚本 |
| `Pinned reference; Oracle unrun` | 上游 commit 已固定 + trace patch 已就位 + `tests/*_reference.rs` 已存在，但当前验证机没有跑过端到端 trace 收集（缺少 CUDA / 模型文件等） |

`Pinned Oracle` / `Pinned numpy oracle` 不等于「全部量化格式都已对齐」；只保证「已验证格式」列出的组合。

## 仓库清单

| 仓库 | 对应范围 | 用途 | 固定提交 | 本地入口 / 证据 | 状态 |
|---|---|---|---|---|---|
| [netease-youdao/Confucius4-T3PO](https://github.com/netease-youdao/Confucius4-T3PO) | 中英双向文本同传 | 提示词、等待策略、OpenAI 客户端事件 | `0ac9d0c806f8f139ebaa83d394ffbd5057ff3ae3` | [复现](../../tools/oracle/confucius4_t3po/README.md) | 固定提交，按事件与 token 核对 |
| [ggml-org/ggml](https://github.com/ggml-org/ggml) | 通用 GGUF、量化和 CPU kernel | 对照量化格式、NEON/AVX kernel、RoPE 和 reduction 顺序 | 未固定 | [`docs/develop/OPTIMIZATION.md`](OPTIMIZATION.md) | `Reference only` |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 文本、Embedding、Jina Embeddings v5 Omni、Qwen3.5/Qwen3.8、Gemma 4、Qwen3-TTS、Qwen-Drive、Nemotron-3 Nano 4B 和性能基准 | 生成 token、checkpoint、logits、Embedding、音频及性能对照 | 按用途固定，见 §「llama.cpp 固定版本」 | `tools/oracle/shared/`、`tools/oracle/gemma4/`、`tools/oracle/qwen3_tts/`、`tools/oracle/qwen_drive/` 和对应 `tests/*_reference.rs` | `Pinned Oracle` |
| [hqu-little-boy/asr.cpp](https://github.com/hqu-little-boy/asr.cpp) | Qwen3-ASR | C++/GGML 行为参考 | 未固定 | 当前没有 checkout、builder 或外部 Oracle 测试；现有回归见 [`src/format/ggufrs.rs`](../../src/format/ggufrs.rs) | `Reference only` |
| [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | Z-Image Turbo | 文生图 checkpoint 与最终图像 Oracle | `97d2990807fe6d558e395f8764198d7c7e7b411c` | [`tools/oracle/z_image/build_stable_diffusion_oracle.sh`](../../tools/oracle/z_image/build_stable_diffusion_oracle.sh)、[`tools/oracle/z_image/stable-diffusion-z-image-trace.patch`](../../tools/oracle/z_image/stable-diffusion-z-image-trace.patch)、[`tests/z_image_reference.rs`](../../tests/z_image_reference.rs) | `Pinned Oracle` |
| [XHToken/llama.cpp](https://github.com/XHToken/llama.cpp) | Spark-X2.5 | Spark2.5 模型实现参考（仓库历史沿用名 `XFllama.cpp`，对应上游即 XHToken fork） | 未固定 | [`src/models/spark/trunk/config.rs`](../../src/models/spark/trunk/config.rs)、[`docs/develop/TODO.md`](TODO.md)（Archived 区适配记录）；尚无可执行 Oracle | `Pending pin` |
| [studio-dots-ai/dots.tts](https://github.com/studio-dots-ai/dots.tts) | dots.tts-base、dots.tts.edit | 官方 Python 推理链路与逐 checkpoint/PCM Oracle；LLM 部分由 `arch=qwen2` GGUF 驱动，mmproj 由 `arch=dotstts` 驱动 | `32407a55228630475c48ecdb2c4e2c0f9c09e030` | [`tools/oracle/dots/build_dots_tts_oracle.sh`](../../tools/oracle/dots/build_dots_tts_oracle.sh)、[`tools/oracle/dots/run_dots_tts_oracle.py`](../../tools/oracle/dots/run_dots_tts_oracle.py)、[`tools/oracle/dots/dots-tts-oracle-trace.patch`](../../tools/oracle/dots/dots-tts-oracle-trace.patch)、[`tests/dots_tts_reference.rs`](../../tests/dots_tts_reference.rs) | `Pinned Oracle` |
| [AMAP-ML/DreamX-Creator](https://github.com/AMAP-ML/DreamX-Creator) / [ModelScope weights](https://modelscope.cn/models/GD-ML/DreamX-Creator) | DreamX-Creator base audio-video pipeline、2K refiner | 导出映射、Creator/UMT5/VAE/DAC/SR-DiT/upsampler/LightVAE 行为参考及 CUDA trace 入口 | `215d4cd7fbed7e161ab508ae1f85a8fee0536f62` | [`tools/oracle/dreamx/dreamx_oracle_trace.py`](../../tools/oracle/dreamx/dreamx_oracle_trace.py)、[`tests/dreamx_reference.rs`](../../tests/dreamx_reference.rs) | `Pinned reference; Oracle unrun` |
| Qwen-Drive-1.0-4B 原始权重（仓库闭源，按 `tools/oracle/qwen_drive/README.md` 表里的 SHA256 + size 锁定；VLM 部分仍是 `arch=qwen2vl/qwen3vl`，planner 是独立 head） | Qwen-Drive-1.0-4B VLM + planner-SFT + planner-RL + perception | VLM（mtmd qwen2vl/qwen3vl mtmd-debug）+ 规划器（PyTorch oracle） | `b96806d96061049a5b574269b049bf6241d63d46`（VLM 同 Qwen3.5） | [`tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh`](../../tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh)、[`tools/oracle/qwen_drive/qwen_drive_vlm_trace.patch`](../../tools/oracle/qwen_drive/qwen_drive_vlm_trace.patch)、[`tools/oracle/qwen_drive/qwen_drive_oracle.py`](../../tools/oracle/qwen_drive/qwen_drive_oracle.py)、[`tools/oracle/qwen_drive/README.md`](../../tools/oracle/qwen_drive/README.md)、[`tests/qwen_drive_vlm_reference.rs`](../../tests/qwen_drive_vlm_reference.rs)、[`tests/qwen_drive_planner_reference.rs`](../../tests/qwen_drive_planner_reference.rs) | `Pinned Oracle` |
| [microsoft/VibeVoice-ASR-Streaming-7B](https://www.modelscope.cn/models/microsoft/VibeVoice-ASR-Streaming-7B) / [microsoft/VibeVoice-ASR-Streaming-1.5B](https://www.modelscope.cn/models/microsoft/VibeVoice-ASR-Streaming-1.5B) / [microsoft/VibeVoice-ASR](https://www.modelscope.cn/models/microsoft/VibeVoice-ASR) 原始 BF16 safetensors（按 [`tools/oracle/vibevoice/sha256.txt`](../../tools/oracle/vibevoice/sha256.txt) 锁定每个分片） | VibeVoice ASR（arch=`qwen2` LLM + `clip` mmproj + `vibevoice_asr` projector）；流式 7B / 流式 1.5B / 非流式 7B 三条协议 | 语音前端（ConvNeXt + speech connector）+ Qwen2.5 decoder；官方 PyTorch 实现（流式 `streaming_generate` / 离线 `generate()`）的逐块与逐字节转写对照 | 上游 `microsoft/VibeVoice` @ `16fb2cb1217c9934a886e1948ffb06120caa2df5`（2026-10-08）；原始权重按 SHA 锁定 | [`tools/oracle/vibevoice/vibevoice_oracle.py`](../../tools/oracle/vibevoice/vibevoice_oracle.py)（speech-frontend，numpy）、[`tools/oracle/vibevoice/vibevoice_llm_oracle.py`](../../tools/oracle/vibevoice/vibevoice_llm_oracle.py)（Qwen2.5 decoder，numpy）、[`tools/oracle/vibevoice/vibevoice_upstream_streaming.py`](../../tools/oracle/vibevoice/vibevoice_upstream_streaming.py)（官方 `streaming_generate` runner）、[`tools/oracle/vibevoice/vibevoice_upstream_offline.py`](../../tools/oracle/vibevoice/vibevoice_upstream_offline.py)（官方离线 `generate()` runner）、[`tools/oracle/vibevoice/vibevoice_upstream_hidden.py`](../../tools/oracle/vibevoice/vibevoice_upstream_hidden.py)（官方逐层 hidden）、[`tools/oracle/vibevoice/vibevoice_offline_prompt_oracle.py`](../../tools/oracle/vibevoice/vibevoice_offline_prompt_oracle.py)（离线 prompt token id）、[`tools/oracle/vibevoice/vibevoice_q8_0_matmul.py`](../../tools/oracle/vibevoice/vibevoice_q8_0_matmul.py)（Q8_0×Q8_0 整数契约复刻）、[`tools/oracle/vibevoice/validation.md`](../../tools/oracle/vibevoice/validation.md)、[`tests/vibevoice_encoder_reference.rs`](../../tests/vibevoice_encoder_reference.rs)、[`tests/vibevoice_llm_reference.rs`](../../tests/vibevoice_llm_reference.rs)、[`tests/vibevoice_offline_prompt_reference.rs`](../../tests/vibevoice_offline_prompt_reference.rs) | `Pinned numpy oracle`（2026-12-11 端到端跑通：三个 checkpoint 的前端最大绝对偏差均 8e-5；decoder 的 argmax 全一致、top-8 重叠 7–8/8；流式 7B/1.5B 与官方实现 6 块中 5 块逐字相同，非流式与官方输出逐字节相同） |
| LFM2-8B-A1B Q8_0 GGUF + llama.cpp layer dump | LFM2-MoE 8B-A1B | 与 llama.cpp 前 6 token 对齐（MoE 平局处分叉） | 跟随 llama.cpp 通用 pin `749f688...02`（layer dump） | [`tools/oracle/shared/lfm2moe_reference.py`](../../tools/oracle/shared/lfm2moe_reference.py)（numpy step-by-step F64 ground truth）、[`tools/oracle/shared/lfm2moe_layer_cmp.py`](../../tools/oracle/shared/lfm2moe_layer_cmp.py)（与 llama.cpp layer dump 对比） | `Pinned numpy oracle` |
| MiniCPM5-1B Q8_0 GGUF（arch=`llama`）+ llama.cpp replay | MiniCPM5-1B | 8/8 greedy token 与 llama.cpp 一致（见 `SUPPORTED_MODELS.md`） | `749f688fcaa4c472ec034b08cb8a907c45cfaa02`（同通用 scalar pin，via `dump_tokens_oracle`） | [`tools/oracle/shared/minicpm5_reference.py`](../../tools/oracle/shared/minicpm5_reference.py)（numpy）、[`tools/oracle/shared/dump_tokens_oracle.cpp`](../../tools/oracle/shared/dump_tokens_oracle.cpp)（llama.cpp replay） | `Pinned numpy oracle` |
| Breeze-TTS-2 原始 BF16 checkpoint（仓库闭源，按 `tools/oracle/breeze/README.md` SHA + size 锁定） | Breeze-TTS-2（`breeze` + `breeze_audio`） | 基于原 checkpoint 的逐层 F32 bit-level 对比 | 未固定 commit；按 SHA 锁定原始 checkpoint | [`tools/oracle/breeze/compare_breeze_trace.py`](../../tools/oracle/breeze/compare_breeze_trace.py)（逐层 little-endian F32 bits 对比）、[`tools/oracle/breeze/README.md`](../../tools/oracle/breeze/README.md) | `Pinned numpy oracle` |
| NeoHorse-1-4B / 1-9B 原始 BF16 safetensors（仓库闭源，按 `tools/converter/neohorse/README.md` 锁定；架构 `Qwen3_5ForCausalLM`，复用 qwen35 入口） | NeoHorse | 转换 + qwen35 文本推理；LLM 部分走 Qwen3.5 pin，无独立 Oracle | 跟随 qwen35 pin `b96806d...46`（converter） | [`tools/converter/neohorse/convert_neohorse.py`](../../tools/converter/neohorse/convert_neohorse.py)、[`tools/converter/neohorse/README.md`](../../tools/converter/neohorse/README.md) | `Reference only`（依赖 Qwen3.5 oracle） |

> 注：「XFllama.cpp」是仓库历史沿用的本地目录名（与 Spark-X2.5 实现参考的 fork 路径相关），对应上游即 `XHToken/llama.cpp`，仅在 XHToken 行备注里出现一次；本项目主 Oracle 全部走 `ggml-org/llama.cpp` 固定 commit，不使用 XHToken 的 binary。

## llama.cpp 固定版本

`llama.cpp` 没有一个适用于所有回归的统一版本。每个 Oracle 构建脚本中的 pin 才是对应测试的权威版本：

| 用途 | 固定提交 | 构建 / 测试入口 |
|---|---|---|
| Confucius4-T3PO 同权重多步 logits | `5202104b59ada9005db079eea43882a2b7bf5802` | [数值对齐](../../tools/oracle/confucius4_t3po/README.md) |
| 通用 scalar 位级回归（Q4_0、Q4_K_M 等基础回归） | `749f688fcaa4c472ec034b08cb8a907c45cfaa02` | [`tools/oracle/shared/build_llama_oracle.sh`](../../tools/oracle/shared/build_llama_oracle.sh)、[`tests/inference_parity.rs`](../../tests/inference_parity.rs)；亦供 MiniCPM5 `dump_tokens_oracle`、LFM2-MoE layer dump 使用 |
| Qwen3.5 / Qwen3.8-27B | `b96806d96061049a5b574269b049bf6241d63d46` | [`tools/oracle/qwen35/build_qwen35_oracle.sh`](../../tools/oracle/qwen35/build_qwen35_oracle.sh)、[`tests/qwen35_reference.rs`](../../tests/qwen35_reference.rs) |
| Qwen-Drive-1.0-4B VLM（qwen2vl/qwen3vl mtmd-debug） | `b96806d96061049a5b574269b049bf6241d63d46`（同 Qwen3.5） | [`tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh`](../../tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh)（复用 Qwen3.5 pin，patch 替换为 `qwen_drive_vlm_trace.patch`，target `mtmd-debug`）、[`tests/qwen_drive_vlm_reference.rs`](../../tests/qwen_drive_vlm_reference.rs) |
| Jina Embeddings v5 Omni Small Retrieval（Q8_0 text + F16 vision） | `b96806d96061049a5b574269b049bf6241d63d46` | [`tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh`](../../tools/oracle/qwen_drive/build_qwen_drive_vlm_oracle.sh) 构建固定 `llama-debug` / vision Oracle；[`tests/embedding_parity.rs`](../../tests/embedding_parity.rs) 对照 token IDs 与 pooled/final F32 bits，[`tests/qwen_drive_vlm_reference.rs`](../../tests/qwen_drive_vlm_reference.rs) 对照 vision checkpoints |
| Gemma 4 E2B / 12B 文本 | `3173a56471c1753650cd806694145ffd6dcace67` | [`tools/oracle/gemma4/build_oracle.sh`](../../tools/oracle/gemma4/build_oracle.sh)、[`tests/gemma4_reference.rs`](../../tests/gemma4_reference.rs) |
| Gemma 4 12B `gemma4ua` 音频 | `b96806d96061049a5b574269b049bf6241d63d46` | [`tools/oracle/gemma4/build_audio_oracle.sh`](../../tools/oracle/gemma4/build_audio_oracle.sh)、[`tools/oracle/gemma4/gemma4ua-trace.patch`](../../tools/oracle/gemma4/gemma4ua-trace.patch)、[`tests/gemma4_reference.rs`](../../tests/gemma4_reference.rs)（AVX2+FMA+F16C x86_64 CPU RMSNorm + F16 projector raw-bit parity） |
| WorldSeek-Embedding-Mini（`gemma-embedding2` 文本 + `clip`/`gemma4v` 图像） | `4fbc76dec51d0add466f0210855c0596589b60d4`（gemma-embedding2 支持提交 #30054；文本 oracle 用它；图像/图+文 oracle 用 llama.cpp master `a1798caa4`，旧 pin 的 gemma4v 图像路径与 master 自身差 cosine 0.9888） | [`tools/oracle/worldseek/build_oracle.sh`](../../tools/oracle/worldseek/build_oracle.sh)（可选 commit，构建 `llama-server` + `--embedding --pooling mean`）；[`tools/oracle/worldseek/compare_embedding.py`](../../tools/oracle/worldseek/compare_embedding.py)、[`tests/worldseek.rs`](../../tests/worldseek.rs)、[`tests/worldseek_http.rs`](../../tests/worldseek_http.rs)。混合 Q3_K/Q4_K 有损权重 ⇒ 契约是归一化向量上的余弦 / max-abs，不是逐位；CPU 与 Vulkan 均通过该契约。 |
| Qwen3-TTS Base | `201e50cc2076a20adc460c41598593c7cd7b0813` | [`tools/oracle/qwen3_tts/build_qwen3_tts_oracle.sh`](../../tools/oracle/qwen3_tts/build_qwen3_tts_oracle.sh)、[`tests/qwen3_tts_reference.rs`](../../tests/qwen3_tts_reference.rs) |
| Apple Silicon 性能基准（一次性快照 2026-08-10） | `7ba604f1cb61cd14898138e9abc0b4ff2601f180` | [`docs/develop/OPTIMIZATION.md`](OPTIMIZATION.md#52-rust-vs-llamacpp-固定机器对比2026-08-10)；这是性能基准 pin，**不是通用正确性 Oracle**，不随新回归自动刷新 |
| Nemotron-3 Nano 4B Mamba2 | `96013c511b8e2dc5b6a5dbcf6bf4ad9c10d2bf77`（2026-09-11） | 本地 `references/llama.cpp/build-release/bin/llama-cli`（version 10120），或重新 build；对应 [`tests/nemotron_h_parity.rs`](../../tests/nemotron_h_parity.rs)。**fixture 状态**：`tests/nemotron_h_parity.rs` 期望 `docs/parity_fixtures/nemotron_h_4b/`（含 `README.md`）提供 oracle 文本/token dump — 该目录**当前未随仓库提交**，需手动 drop oracle trace 后再跑，详见 `SUPPORTED_MODELS.md` 对 nemotron_h 的「Experimental」备注与该测试文件头注释 |
| Falcon-H1 1.5B / 3B Instruct | `171e8846b4af9766c354064cb776cb34a50f053f`（本地 checkout 当前 HEAD） | 本地 `references/llama.cpp/build-rmi-falconh1/bin/{llama-cli,llama-tokenize,llama-completion}`（scalar-no-OpenMP 构建，遵循 [`tools/oracle/shared/build_llama_oracle.sh`](shared/build_llama_oracle.sh) 标志，额外 `-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON` 以触发 llama-cli 构建）；对应 [`tests/falcon_h1_q8.rs`](../../tests/falcon_h1_q8.rs)。**状态**：Q8_0 仅在 `RMI_FALCON_H1_Q8_MODEL`（1.5B）或 `RMI_FALCON_H1_3B_Q8_MODEL`（3B）指向本地 `models/Falcon-H1-*-Instruct-GGUF/Falcon-H1-*-Instruct-Q8_0.gguf` 时运行；1.5B/3B **架构同型**（仅 n_embd/n_layer/n_head/n_ff/ssm_inner_size/ssm_dt_rank 不同）—— 同 trunk、零代码改动；分词器逐位对齐 oracle；张量级 Q8 matmul 与 `hsum_float_8` 归约顺序仍存在 ulp 级差异（受全局 `hsum_ps` 复用约束，后续可提本地 matmul） |
| Mellum 2.1-12B-A2.5B-Thinking（`mellum`） | `8e2d31e0eb658d0382d3106a61369dff81f0c080`（2026-10-09） | [`tools/oracle/mellum/build_mellum_oracle.sh`](../../tools/oracle/mellum/build_mellum_oracle.sh)（替换 `examples/eval-callback`、不改模型源码）、[`tools/oracle/mellum/check_scalar.py`](../../tools/oracle/mellum/check_scalar.py)、[`tests/mellum_reference.rs`](../../tests/mellum_reference.rs)。该 commit 的 `src/llama-graph.cpp` 与只读 `references/llama.cpp` 的 blob 一致（`1514b8ae…`），构建脚本用 4 个关键文件的 blob hash 校验 pin。Q8_0 GGUF SHA-256 `69e0ac02a16586c2c9e991f1e3b8a1eb403882e7ab9e69ea01eb23dbbbc6841f`；标量下 token IDs、7425 个检查点及 1024 滑动窗口边界两侧逐位一致。 |
| Qwen3-Reranker 0.6B Instruct | `171e8846b4af9766c354064cb776cb34a50f053f`（同 qwen3 oracle） | 复用 `src/models/qwen3/trunk` + `cls.output.weight` 头；ChatML prompt（system + `<Instruct>/<Query>/<Document>`）由 [`src/models/qwen3/trunk/rerank.rs`](../../src/models/qwen3/trunk/rerank.rs) 内置；主 binary 通过 `rust-model-inference --rerank --rerank-query ... --rerank-doc ...` 入口触发，对应 [`tests/qwen3_rerank.rs`](../../tests/qwen3_rerank.rs)。**状态**：Q8_0 仅在 `RMI_QWEN3_RERANK_Q8_MODEL` 指向 `models/Qwen3-Reranker-0.6B-QGUF/qwen3-reranker-0.6b-q8_0.gguf`（来自 `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF`）时运行；做的是（query, doc）对的二分类头打分（yes/no），不调 lm_head，token 序列与 lm_head logits 与 oracle 不可直接对照；位置（yes logit）相对语义正确性用 `Paris vs Photosynthesis` 距离作 smoke test |

**HTTP API**：自动检测 `pooling_type=4` 切到 `/v1/rerank` 路由（[src/app/server/rerank.rs](../../src/app/server/rerank.rs)）。Request/response schema 对标 Cohere v1：`POST /v1/rerank {"query","documents","top_n","max_tokens_per_doc","return_documents"}`，响应 `{"id","model","results":[{"index","relevance_score"}]}`。Per-request 新建 `Qwen3Session`（每 doc 串行 prefill + head matmul），对前 `[tests/qwen3_rerank_http.rs](../../tests/qwen3_rerank_http.rs) 集成测试通过（起 axum server → curl POST → 验证 schema + Paris vs Photosynthesis 排序）。文档**未做批量 prefill**——多 doc 同 batch 共享 query 段 attention 的优化属于后续（低优先，预计 ~30+ docs 才值得做） | 
## 本地 checkout 约定

构建脚本接收外部 checkout 路径，并在运行前校验提交；除通用 scalar 脚本外，脚本会复制到临时目录后再打 trace patch，避免修改输入 checkout。

`references/` 只是可选的本地便利目录，不是完整依赖清单，也不应据此判断某个 Oracle 是否存在。当前仓库不会自动下载这些上游；需要执行回归时，应按上表准备对应仓库和固定提交。

**`GGML_NATIVE=OFF` 不是标量 oracle**（曾长期写进 TODO 的坑，2026-10 实测定量）：它只去掉
`-march=native`，**不改 ggml 自身的默认值**——该 pin 下 `GGML_CPU_ALL_VARIANTS` 仍为 ON
（为每个 kernel 额外编译一份 AVX2 / AVX512 / FMA 副本并运行时分发），`GGML_AVX2` /
`GGML_FMA` / `GGML_F16C` / `GGML_AVX512*` 也仍为 ON，于是得到一个「看起来能跑」的 SIMD
oracle。逐位对齐必须显式关掉这组 ISA 开关。实测（同一 commit、同一模型、同一 prompt，
仅差这组开关，`LFM2.5-230M-Q4_K_M` 单线程）：3 468 个 checkpoint 中 3 445 个逐位不同
（99.3%）；`result_output` 每步 65 536 个 logits 中 65 535 个不同，max|delta| 0.218（约
1.2%）；**token ids 相同**（11 prompt + 6 greedy 全一致）——即**逐位结论失效，token 级
结论通常存活**，但近平局处会翻转。共享脚本
[`tools/oracle/shared/build_llama_oracle.sh`](../../tools/oracle/shared/build_llama_oracle.sh)
已补齐 `GGML_AVX/AVX2/FMA/F16C/AVX512*/AVX_VNNI/AMX=OFF` 与 `GGML_CPU_ALL_VARIANTS=OFF`。
复验时须知：

- `tests/inference_parity.rs` 的 `q4_0` / `q4_k_m`
  `…_first_divergence_against_the_pinned_scalar_oracle_stays_small`（均 `#[ignore]`，
  比较用 `f32::from_bits` 原始位，但**断言的是第一个分叉点的量级**而不是逐位相同 ——
  见 [COMPLETED_NOTES.md](COMPLETED_NOTES.md) §2.2）若其 `RMI_LLAMA_ORACLE` 二进制是在补开关之前构建的，结论需重跑；
  MiniCPM5 `dump_tokens_oracle` 与 Falcon-H1 的「遵循共享脚本标志」构建同理。
- **仓库里编 llama.cpp 的 oracle 构建脚本有 22 个**（不是 10 个；2026-12-30 实测，
  由 `scripts/doc_claim_audit.py` 对账），按「ISA 开关从哪来」
  分四类（2026-12-08 全树复查；**四类互不排斥**，一个脚本可能同时落在两类里）：
  1. **委托 `qwen35/build_qwen35_oracle.sh`**：`holo4/27b` / `sage_a15`（两个）。
     **委托关系是关键**：`qwen35` 的脚本把 build 目录
     留在 `$work/build`，后续脚本复用同一个目录 ⇒ `-DGGML_AVX2=OFF` 这些留在
     `CMakeCache.txt` 里跟着走。
  2. **共享脚本** `shared/build_llama_oracle.sh`：自带全套。
  3. **自带 `RMI_ORACLE_SCALAR` 开关**：`holo4` / `intern_decision` / `physbrain` /
     `pr169` / `zdt`。原先只有 `-U__ARM_NEON`（在 ARM 上够用，在 x86 上不够），
     2026-12-08 补上了整组 x86 ISA 开关 + `-U__SSE2__` + 按 `$CC` 选的自动向量化
     开关 ⇒ 但那个 `-U__SSE2__` **是空的**（见下），2026-12-29 起这五个脚本改成调用
     共享的 `shared/scalar_oracle.sh` ⇒ 标量模式在 x86 上才是真的标量。
  4. **故意按主机 ISA 构建**：`iq_types`（比的就是同 ISA 的 kernel），不改。
- **每个脚本里现在都写了为什么**，别再删。原先只有 `qwen35` 合规，其余只带
  `GGML_NATIVE=OFF`——在 x86 上那意味着 `INS_ENB=ON`，`GGML_SSE42/AVX/AVX2/FMA/
  F16C` 默认 ON，编出来的是 SIMD oracle。
- **x86 上还要关掉 SSE2，而且命令行的 `-U__SSE2__` 做不到**：SSE2 是 x86-64 的基线，
  `ggml_vec_cvar_f32` 的 SSE2 路径在 f32 里做向量归约（LayerNorm 的方差），
  `ggml_vec_soft_max_f32` 的分母同理，而标量回退（ARM 上 `-U__ARM_NEON` 走的就是它）
  在 f64 里顺序归约 —— 两边差 1 ULP。但 `-U__SSE2__` **只对没有包含 intrinsics 头文件的
  翻译单元有效**：ggml 自己的 `ggml-cpu-impl.h` 包含了 `<immintrin.h>`，那个头文件会自己
  定义 `__SSE2__`，于是命令行上的 `-U` 被抵消（预处理后的 TU 里 `ggml_vec_cvar_f32`
  仍然是 `_mm_shuffle_ps` 那条分支）。**要在源码里关**：
  `(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))` + `-DGGML_RMI_NO_SSE2`。
  已经是这个做法（源码级开关）的**全部实现现在只有一处**：
  `tools/oracle/shared/scalar_oracle.sh`（配 `tools/oracle/shared/scalar_sse2.py`）——
  开关、标志集、口径都在那里，`shared/build_llama_oracle.sh`、`nanbeige`、
  `nemotron3_nano`、`jina_bert_v2`、`holo4`、`intern_decision`、`physbrain`、
  `pr169`、`zdt`、`qwen35`、`sage_a15`、`gemma4`（文本 + 音频）、`mellum`、
  `qwen_drive`、`dory`、`holo4/27b`、`minicpm5_moe`、`minicpmv`、`ovisocr3`、
  `qwen3_tts`、`ernie_image`、`longcat`、`qwen_image_2_1`、`z_image`、
  `lfm2moe` 都从它取标志 ⇒ 再抄一份就会漂。
  **helper 的标志拼法有三种**（MSVC / clang / gcc ✓）：MSVC 那一套是
  `/U__ARM_NEON /DGGML_RMI_NO_SSE2 /fp:precise` + `/Qvec-` ✓，
  gcc/clang 那一套是 `-U__ARM_NEON -DGGML_RMI_NO_SSE2 -ffp-contract=off` +
  `-fno-tree-vectorize` / `-fno-vectorize -fno-slp-vectorize` ✓。
  **实测**（2026-12-29，x86-64 / gcc，pin `749f688f`）：预处理后的 TU 里
  `ggml_vec_cvar_f32` 与 `ggml_vec_soft_max_f32` 的 SIMD 调用数
  **标量模式 0 / 0，SSE2 模式 10 / 9** ⇒ 标量模式真的是标量。
  **helper 的标志有三行，三行都要取** ✓：第 1 行是源码层开关要的定义
  （`-DGGML_RMI_NO_SSE2`）与 `-ffp-contract=off`，第 2 行是关自动向量化的
  （`-fno-tree-vectorize`），**第 3 行是关 ggml 自己向量后端的 ISA 开关**
  （`-DGGML_NATIVE=OFF -DGGML_AVX2=OFF …`）✓ —— 少了第 3 行，cmake 照样传
  `-march=native` ⇒ 基准 TU 里的 `#if defined(__AVX2__)` 分支照编 ⇒
  **编出来的是 AVX2 oracle，不是标量 oracle**，而且**不报错** ✓。
  builder 自己那份 ISA 列表可以留着（全是 `=OFF` ⇒ 取并集 ⇒ 只可能更严 ✓）。
  **还有哪些脚本在 x86 上编的是 SSE2 oracle**：`scripts/oracle_scalar_audit.py`
  现在是这件事的机器对账（CI 里跑）。名单与理由写在脚本的 `EXCEPTIONS` 里：
  `iq_types`。
  `iq_types` 是**故意**按主机 ISA 构建的（`GGML_NATIVE=ON` ⇒ 比的就是同 ISA 的
  kernel ✓），不改。
  这些脚本的记录多半是在 aarch64 上取的（那里没有 SSE2 层）⇒ 记录本身不因此失效，
  但**在 x86 上复跑它们得不到同样的位级结论**。
  **注意**：`-U__SSE2__` 会让 **vendored miniaudio 编不过**（`MA_DR_MP3_ONLY_SIMD used,
  but SSE/NEON not enabled` —— miniaudio 按架构而不是按宏决定 MP3 的 SIMD 路径），
  所以要编 mtmd 工具的脚本只能编 text path 的目标。
- **各脚本记录的结论仍是主机相关的**：位级结论（mellum / qwen35 / ernie_image /
  longcat / jina_bert_v2 / qwen_image_2_1）里，mellum / qwen_drive / longcat /
  jina_bert_v2 / ernie_image 是在 ARM 上取得的（那里 `-U__ARM_NEON` 让 oracle 真的是
  标量），而 gemma4 / nanbeige / qwen_image_2_1 **连记录主机都没写** —— 逐个 arch
  确认结论是否依赖浮点位级一致性，仍待做。`jina_bert_v2` 的 x86 记录在 2026-12-29 重做
  （见下），旧记录（`Linux-7.0.0-44-generic-x86_64`、oracle sha `feb7cba0…`）**复现不了**：
  当时的脚本编出来的是 SSE2 oracle，位级对照在第一个 LayerNorm 处就会差 1 ULP，
  「逐位相同」这结论本身当时就没有成立过。
- 复现方法：用只带 `GGML_NATIVE=OFF` 的标志构建一份 oracle，与全标量那份对同一模型跑
  同一 prompt，再用 [`tools/oracle/lfm2moe/check_scalar.py`](../../tools/oracle/lfm2moe/check_scalar.py)
  对比两份 manifest。
- **「逐位」的口径是同一条舍入路径，不是同一台机器**：oracle 侧必须是全标量构建（上文），
  仓库侧必须带 `RMI_SCALAR=1`（见
  [`HETEROGENEOUS_COMPUTE.md` §3.7](HETEROGENEOUS_COMPUTE.md)）。两侧各走各的默认路径时，
  差异**不是**浮点精度问题，而是舍入契约不同：`Q8_0` 激活量化在标量路径用 `roundf`
  （tie 远离零），在 AVX2 / NEON 路径用 nearest-even（tie 取偶），两者在恰好落在
  `.5` 的元素上**差一个 quantum**。守卫测试
  `ops::quant::q8_0::tests::q8_0_scalar_and_simd_differ_by_one_quantum_on_the_odd_ties`
  把这个差钉住（它是已知行为，**不要**把两侧统一成一种舍入——那会与 ggml 的 SIMD
  kernel 不再逐位一致）。同理，AVX2 的 FMA 单次舍入与标量的两次舍入之差属于
  「性能与精度的取舍」，不在逐位契约内，见 TODO 里「AVX2 kernel 与 ggml 参考实现不
  逐位一致」一条。

## DreamX-Creator trace

`tools/oracle/dreamx/dreamx_oracle_trace.py` 直接包装固定上游的两个官方入口，不修改 checkout。`creator` 子命令记录 tokenizer IDs、text contexts、first-frame latent、joint layers 0/15/29、最终 video/audio latents 和两个 decoder 输出；`refiner` 子命令记录首尾 SR-DiT blocks、最终 SR latent 和 decoder 输入/输出。每个 tensor 转为 little-endian F32 原始数组，token IDs/attention mask 保存为 little-endian I64，shape 和原始 dtype 写入 `manifest.json`。

```bash
python3 tools/oracle/dreamx/dreamx_oracle_trace.py creator \
  --upstream-root /path/to/DreamX-Creator --out-dir /tmp/dreamx-creator-trace -- \
  <audio_video_generation/inference.py arguments>

python3 tools/oracle/dreamx/dreamx_oracle_trace.py refiner \
  --upstream-root /path/to/DreamX-Creator --out-dir /tmp/dreamx-refiner-trace -- \
  <video_refiner/inference_sr.py arguments>
```

两个官方入口都要求 CUDA。当前 Apple Silicon 验证机只执行了脚本的帮助、静态编译和无 CUDA 明确退出，没有生成 trace 或与 Rust checkpoint 比较，因此 DreamX-Creator 目前不是 `Pinned Oracle` 数值对齐状态。
