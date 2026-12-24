# Muse Glimmer 1.5 验证

## 模型契约

- Meta BF16 safetensors revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`。[原始权重](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)
- ggml-org GGUF revision `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`，同一 LFS 内容的 ModelScope revision 为 `ae070a5e4fd16029504a0860657ca962561bfe6e`。[GGUF 文件](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF/tree/4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa)
- Meta QAT INT4 GGUF revision `916bf4e6737f6e99751310a7d4c569f21da516aa`，同一 LFS 内容的 ModelScope revision 为 `0bbb15e57d04ab2901f50abc9e98e920c99ce9e7`。[官方 INT4 GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)

| GGUF 文件 | 字节 | 发布 SHA-256 |
| --- | ---: | --- |
| Muse-Glimmer-1.5-30B-Q4_K_M.gguf | 19246235712 | `46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a` |
| Muse-Glimmer-1.5-30B-Q8_0.gguf | 29612982336 | `96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5` |
| Muse-Glimmer-1.5-30B-BF16.gguf | 55725521120 | `651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb` |
| mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf | 2055298080 | `c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48` |
| mmproj-Muse-Glimmer-1.5-30B-BF16.gguf | 3852786720 | `96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057` |
| Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf | 15686273440 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| mmproj-Muse-Glimmer-1.5-30B-INT4.gguf | 1664293760 | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

文本 GGUF 含 731 个张量。52 个 block 各含 14 个张量。每层张量如下，维度按 GGUF 行宽在前的顺序。

| 张量 | 维度 |
| --- | --- |
| `token_embd.weight`、`output.weight` | 6656 × 202048 |
| `attn_q.weight`、`attn_gate.weight` | 6656 × 4096 |
| `attn_k.weight`、`attn_v.weight` | 6656 × 256 |
| `attn_output.weight` | 4096 × 6656 |
| `attn_q_norm.weight`、`attn_k_norm.weight` | 128 |
| `ffn_up.weight`、`ffn_gate.weight` | 6656 × 19968 |
| `ffn_down.weight` | 19968 × 6656 |
| `output_norm.weight`、`attn_norm.weight`、`post_attention_norm.weight`、`ffn_norm.weight`、`post_ffw_norm.weight` | 6656 |

每第四层用全局注意力。其余 39 层使用 2048-token 滑窗和 interleaved RoPE，基频 500000。Q/K RMSNorm 权重已纳入 QK 缩放，block 四组 gain 已折叠 `+1`。post-norm epsilon 为 `1e-8`，其余 RMSNorm 为 `1e-5`。最终投影缩放为 `0.1961161345`，softcap 为 20。BOS、EOS、EOT 分别是 200000、200001、200008。ggml-org 使用 `llama4` 预切分，Meta QAT 使用 `inkling2` 预切分和相应的 ignore-merges 行为。

Q4_K_M 文本含 313 个 F32、262 个 Q8_0 和 156 个 Q4_K 张量。Meta QAT 文本含 313 个 F32 和 418 个 Q4_K 张量。两个文件的 `context_length` 均为 1,048,576。运行时根据请求分配全局 KV，并为滑窗层限制 KV 容量。文本的 KV 类型可选 F32 或 F16，累加和 logits 使用 F32。

1.5 Q8_0 mmproj 含 810 个张量，507 个 F32 和 303 个 Q8_0。50 层视觉编码器宽度为 1536，头数为 16，FFN 宽度为 8960。两个 `v.patch_embd.weight*` 为 F32 的 14 × 14 × 3 × 1536 卷积片。位置表为 F32 的 1536 × 1024。投影依次为 6144 → 4096 → 4096 → 6656。RGB 用 Lanczos 缩放和 0.5 均值、0.5 标准差。视频双帧共用一组位置，先 2 × 2 平均池化再 2 × 2 pixel shuffle。

Meta INT4 mmproj 含 507 个 F32、200 个 Q4_1、100 个 Q8_0 和 3 个 BF16 张量。通过 SHA-256 校验了两份量化文本 GGUF 及各自的 mmproj。

## 门槛

固定同一 GGUF、原始提示、KV 格式、8 个线程、64-token prefill chunk 和 greedy。离散检查比较完整 tokenizer 序列、模板标记和 greedy token ID。F32 logits 比较相同历史下的相对 L2 ≤ 2%、KL ≤ 0.01，并记录最大绝对误差。权重量化、F16 KV、浮点归约及图像重采样采用容差。

## 实测

2026-12-24 在 Apple M3 Max（64 GiB，macOS arm64，Vulkan 使用 MoltenVK）运行。[参考版本与 CLI 复现命令](README.md)

两套词表在以下输入上都与参考完全一致，含 BOS 共 25 个 ID。

```text
\tLes cafés naïfs — 中文 👩🏽‍💻\n GPT4o12345  \n
200000 197 11557 33463 1526 1181 14323 7049 2290 14351 2903 45843 115 73601 134 12817 68733 132 13266 81061 32 91 7235 2127 3322
```

文本短提示为 `The capital of France is`。图片是 56 × 56 的纯红 RGB (236, 25, 21) PNG，问题为 `What color is the image? Answer in one word.`。视频使用 56 × 56、4 FPS 的 8 帧红色视频，实际取帧索引为 0、2、4、7，使用同一问题。图片使用 low 推理强度，视频分别使用 low 和默认 xhigh。参考与 Rust 的完整输入 ID 一致，图片 169 个，视频 182 个。

| 权重和用例 | KV | 请求后端 | greedy 一致 | 相同历史比较步数 | 通过两项门槛 | 最大相对 L2 | 最大 KL | 最大绝对误差 | 验证 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q4_K_M 文本 | F32 | CPU | 8/8 | 8 | 3/8 | 3.68% | 0.00248 | 0.562 | 失败 |
| Q4_K_M 文本 | F32 | Auto | 8/8 | 8 | 3/8 | 3.68% | 0.00248 | 0.562 | 失败 |
| Q4_K_M 文本 | F32 | Vulkan | 8/8 | 8 | 3/8 | 3.68% | 0.00248 | 0.562 | 失败 |
| Q4_K_M 文本 | F16 | CPU | 8/8 | 8 | 2/8 | 3.75% | 0.00232 | 0.578 | 失败 |
| Q4_K_M 跨滑窗边界 | F32 | CPU | 4/4 | 4 | 0/4 | 3.76% | 0.00472 | 0.796 | 失败 |
| QAT INT4 文本 | F32 | CPU | 6/8 | 6 | 1/6 | 4.37% | 0.00283 | 0.630 | 失败 |
| QAT INT4 文本 | F32 | Auto | 6/8 | 6 | 1/6 | 4.37% | 0.00283 | 0.630 | 失败 |
| QAT INT4 文本 | F32 | Vulkan | 6/8 | 6 | 1/6 | 4.37% | 0.00283 | 0.630 | 失败 |
| QAT INT4 文本 | F16 | CPU | 6/8 | 6 | 1/6 | 4.29% | 0.00236 | 0.621 | 失败 |
| Q4_K_M + Q8_0 图片 | F32 | CPU | 16/16 | 16 | 16/16 | 1.70% | 0.00203 | 1.016 | 通过 |
| Q4_K_M + Q8_0 视频 low | F32 | CPU | 21/32 | 22 | 20/22 | 2.63% | 0.00378 | 2.433 | 失败 |
| Q4_K_M + Q8_0 视频 low | F32 | Auto | 21/32 | 22 | 22/22 | 1.60% | 0.00537 | 1.274 | 失败 |
| Q4_K_M + Q8_0 视频 low | F32 | Vulkan | 21/32 | 22 | 22/22 | 1.60% | 0.00537 | 1.274 | 失败 |
| Q4_K_M + Q8_0 视频 xhigh | F32 | CPU | 24/24 | 24 | 24/24 | 1.62% | 0.00197 | 1.133 | 通过 |
| Q4_K_M + Q8_0 图片 | F32 | Auto | 16/16 | 16 | 15/16 | 2.71% | 0.00405 | 2.700 | 失败 |
| Q4_K_M + Q8_0 图片 | F32 | Vulkan | 16/16 | 16 | 15/16 | 2.71% | 0.00405 | 2.700 | 失败 |
| QAT INT4 + 混合 mmproj 图片 | F32 | CPU | 16/16 | 16 | 16/16 | 1.58% | 0.00322 | 0.824 | 通过 |
| QAT INT4 + 混合 mmproj 视频 low | F32 | CPU | 16/16 | 16 | 16/16 | 1.91% | 0.00422 | 1.032 | 通过 |
| QAT INT4 + 混合 mmproj 图片 | F32 | Auto | 16/16 | 16 | 16/16 | 1.67% | 0.00374 | 0.987 | 通过 |
| QAT INT4 + 混合 mmproj 图片 | F32 | Vulkan | 16/16 | 16 | 16/16 | 1.67% | 0.00374 | 0.987 | 通过 |

### 文本与视频分叉复测

这轮复测沿用上面的输入、默认 llama.cpp CPU 参考和模型哈希。生成步从 1 开始计数。跨日期重放时，模板的 `current_date` 固定为原提示的日期，展开后逐项核对 ID。注意力在输出投影前先计算 sigmoid，再乘到各通道上。最终 logits 先乘模型的 `logit_scale`，再除以 softcap 并应用 tanh。复用仓库默认算子。对有损路径沿用原来的数值门槛，保留首次分叉所在步，分叉后停止比较 logits。

- Q4_K_M 短文本 F32 KV 通过步数从 1/8 升至 3/8，F16 KV 的峰值相对 L2 从 5.26% 降到 3.75%。跨窗提示由 2,180 次 ` marker` 和 `\nThe capital of France is` 组成，共 2,187 个输入 token，Rust 使用 `--max-context 2400 --prefill-batch-size 64`。跨越 2,048-token 边界后，峰值 KL 从 0.01057 降至 0.00472，仍有 4 步相对 L2 超限。
- 短提示的逐层 trace 开启参考默认重排。Q4_K_M 第 0 层的 Q 投影与参考一致，注意力输出、门控后输出的相对 L2 分别为 5.7e-8、5.2e-8，第 2 层残差的相对 L2 为 6.85e-4。QAT INT4 第 0 层注意力归一化后的向量一致，Q 投影已相差 1.81e-7。首层残差为 4.66e-5。第 6 步 F32 的参考选 11698，Rust 选 26049，两个 token 的分差分别为 0.0330、0.0225。F16 的参考选 26049，Rust 选 11698，分差分别为 0.000391、0.03138。F16 修改前 greedy 为 8/8，本轮降至 6/8。
- 对照实验只切换同一版 llama.cpp 的 CPU 权重重排。Q4_K_M 两次参考之间的峰值相对 L2 为 3.76%，QAT 前六步的峰值为 4.16%，第 6 步也从 11698 变为 26049。这说明同一量化模型在不同矩阵内核上的舍入会被后续激活量化放大。这一实验只用于定位，表中验收保留默认重排。
- Q4_K_M 视频的两组帧对分别是 (0, 2) 和 (4, 7)。两组的相对 L2 在位置嵌入后均为 7.3e-8，在视觉第 0 层为 9.0e-8，在第 49 层为 15.67%，池化与像素重排后为 6.68%，最终投影为 3.75%。QAT 的两组最终投影均为 4.60%。这些中间量与 logits 单独统计。
- 对低预算视频，重跑带 trace 的默认参考得到了原始的 32 个 ID 和相同 logits。仅在本地诊断构建中把两组 Rust 投影送入参考解码器，其余输入与参数相同。参考在第 22 步从 2262 改选 2991，和 Rust 的首个分歧一致。该步两个候选在原参考、替换投影后的参考、Rust 中的有符号间距（2262 减 2991）分别为 +0.05757、−0.06619、−0.13923。只替换投影已经能触发分叉，前 22 步最大相对 L2 为 1.63%、KL 为 0.01154。完整 Rust 链路在第 3、12 步的相对 L2 仍超过 2%。另以 128 个 token 的预算复查 low，CLI 仍回答 `Red`。xhigh 从 23/24 步达标变为 24/24。
- 回归对照：Q4_K_M 图片在 Auto、严格 Vulkan 的 16 个 ID 全部一致，但第 11 步相对 L2 超过 2%，修改前两项均为 16/16 步通过。图片的 CPU 和 Auto 投影相对 L2 分别为 11.27%、53.39%。临时替换投影的诊断、关闭重排的对照均不计入验收。
- Q4_K_M low 视频的 CPU、Auto、严格 Vulkan 输入各有 182 个 ID，与参考逐项一致。Auto、严格 Vulkan 分别提交 2,673、7,515 次。二者均在第 22 步选同一错误候选，KL 和相对 L2 均未超过门槛。

### 入口与后端

表中的 CLI 数值结果来自本轮复测。HTTP、JEV 和后文概率记录来自首次接入时的回归测试。

| 权重 | 能力 | CLI | HTTP | 设备与验证状态 |
| --- | --- | --- | --- | --- |
| Q4_K_M | 文本，F32 KV | `--bench`、聊天和 `--jev` | `/v1/chat/completions` JSON、SSE，`/v1/jev/score` | 已实现。CPU 请求已运行。CLI 的 CPU、Auto、严格 Vulkan 同序列，参考数值门槛有失败。设备 HTTP 未运行 |
| Q4_K_M | 文本，F16 KV | `--bench --kv-cache f16` | 使用相同 runtime | 已实现。CPU CLI 实测数值门槛有失败；Auto、Vulkan、HTTP 未运行 |
| Q4_K_M + Q8_0 | 图片，F32 KV | `--image`、图片 `--jev` | `/v1/chat/completions` JSON、SSE，`/v1/jev/image` | 已实现。CPU 参考对齐及 HTTP、JEV 已运行，Auto 和严格 Vulkan 的 CLI 数值见上表 |
| Q4_K_M + Q8_0 | 视频，F32 KV | `--video`、视频 `--jev` | `/v1/video/chat` JSON、SSE，`/v1/jev/video` | 已实现。CPU、Auto、严格 Vulkan 的 CLI low 实测见上表。CPU HTTP、JEV 已运行。设备 HTTP 未复测。 |
| QAT INT4 | 文本，F32 KV | `--bench` | 使用相同 runtime | 已实现。CPU、Auto、严格 Vulkan 的 CLI 参考对齐均有 greedy 和数值差异。F32 KV 的 HTTP 未运行 |
| QAT INT4 + 混合 mmproj | 图片和视频 | `--image`、`--video` | 与 Q4_K_M 使用同一路由 | 已实现。CPU 图片、视频各 16 步通过两项容差。Auto 和严格 Vulkan 的图片 CLI 数值见上表。设备视频、HTTP 媒体未运行 |
| QAT INT4 | 文本，F16 KV | `--bench`、聊天、`--jev` | Chat Completions JSON、SSE，`/v1/jev/score` | 已实现。CPU CLI 的第 6 步出现 greedy 差异，数值见上表。CPU 的 HTTP 和 JEV 记录来自首轮。Auto、Vulkan 未运行。 |
| Q4_K_M、Q8_0 mmproj | 分组 JEV，F16 KV | `--jev-block first` | `/v1/jev/grouped`、`/v1/jev/image_grouped`、`/v1/jev/video_grouped` | 已实现。CPU 文本、图像和视频均通过。Auto、Vulkan 未运行 |
| 上述量化组合 | 其余媒体生成和 JEV，F16 KV | `--kv-cache f16` | 使用相同 runtime | 已实现。CPU、Auto、Vulkan 未运行 |
| GGUF F32、F16、BF16、Q8_0、Q5_K_M、Q6_K | 文本和适用的视觉投影 | 已接线 | 已接线 | 已实现。转换和 loader 按权重 dtype 分发。完整权重推理在 CPU、Auto、Vulkan 均未运行 |
| 其余共享 loader 支持的 K/IQ GGUF | 文本和兼容量化投影 | 已接线 | 已接线 | 已实现。CPU、Auto、Vulkan 完整权重未运行，设备取决于实际张量格式 |
| 原生 NVFP4 checkpoint、DFlash-2 | 原生加载、投机解码 | 未实现 | 未实现 | 需要额外的原生权重加载和 drafter 运行时 |
| 全流程设备执行 | 文本和视觉 | 未实现 | 未实现 | 当前 Vulkan 执行线性投影。完整执行依赖共享的注意力、KV、归一化和视觉图调度 |

Q4_K_M 和 QAT INT4 的文本测试在 Auto 和严格 Vulkan 分别观察到 581 和 1,673 次提交。两种图片组合在 Auto 和严格 Vulkan 分别观察到 1,626 和 3,966 次提交，`muse-glimmer.vision.linear` 和 `muse-glimmer.linear` 都出现 `backend=Vulkan`。指定无效 `VK_DRIVER_FILES` 后，严格 Vulkan 返回设备初始化错误，Auto trace 显示 `backend=Cpu` 并生成。缺 mmproj 和把文本权重误作 mmproj 的 CLI 测试按预期拒绝。设备路径的耗时、首次上传和计时口径见[同机记录](performance.json)。

真实请求使用 `temperature=0`，文本问题为 `What is 2 + 2? Answer with just the number.`。Q4_K_M + F32 KV 与 QAT INT4 + F16 KV 在 CPU 的文本 CLI、Chat Completions JSON 与 SSE 都返回 `4`。媒体复测使用 128 个生成 token 的预算与 `low`，CLI、HTTP JSON 和拼接后的 SSE 对图片和视频都回答 `Red`。视频默认 `xhigh` 在 96-token 预算内仍处于推理频道。CLI 使用 `--no-thinking`，视频 HTTP 传 `enable_thinking: false` 控制同一设置。

CPU CLI 和 HTTP 的 JEV 概率用绝对误差 1e-6、相对误差 1e-5 比较，选项比较离散标签。文本问题为 `Which is the capital of France?`，候选 `Paris` / `Tokyo`。图片和视频问题为 `What color is shown?`，候选 `red` / `blue`。三者共用 context `Choose the correct option.`。

| 权重、KV 和评分方式 | 文本 A | 图片 A | 视频 A | CLI 与 HTTP |
| --- | ---: | ---: | ---: | --- |
| Q4_K_M F32 单题 | 0.9999193 | 0.9998790 | 0.9996883 | 通过 |
| Q4_K_M F16 分组单选 | 0.9999164 | 0.9998977 | 0.9996265 | 通过 |
| QAT INT4 F16 单题 | 0.9998415 | 未运行 | 未运行 | 文本通过 |

### 自审与回归

本次复测的 `cargo fmt --all -- --check`、`cargo check --locked --bins --features vulkan,parity-trace`、`cargo test --locked --doc` 通过。CPU 与两组视频投影的实测 trace 验证了比较器可定位分叉及拒绝丢失帧对的清单。

- 模型目录负责配置、权重、KV、视觉和 ATEM。既有入口通过模板适配器注册。共享改动扩展了媒体消息、候选前缀和 `llama4` 预切分，`inkling2` 的 Muse 行为由架构标识启用。
- 修复了 Unicode 预切分、JEV 最终回答前缀、视觉卷积的输入精度、视觉 GELU、CLI 和视频 HTTP 响应的模板标记，以及旧音频 JEV 的状态码回归。补齐视频 HTTP 的推理强度参数。视频帧索引有独立的 `muse-glimmer.video.frame_indices` trace。转换器先完成两个输出再发布。使用模拟转换器测试了失败清理、重试和拒绝覆盖，原始 BF16 只完成上游转换器的 dry run。
- `cargo check --locked --bins --features vulkan,parity-trace`、release-fast 两个入口、`cargo fmt --all -- --check`、`git diff --check`、TODO 和 Default 审计通过。Cargo 的 9 个 bin target 名称和路径与基础提交相同。
- `cargo test --locked --lib` 在基础提交 `99b7f383` 上有 2 项浮点逐位测试失败，分别是 `the_token_outer_form_matches_the_dimension_outer_one_bitwise` 和 `mrope_matches_ggml_sincos_bits`。只排除这两项后，最终库测试有 2,465 通过、193 忽略。`cargo test --locked --doc` 两项通过。共享分支有现有模型的库测试覆盖，旧模型完整权重回归未运行。工具调用做了跨片段解析用例，真实工具选择链路未实测。

### 后续验证

先补齐真实权重的 F32、F16、BF16、Q8_0、其余导出档和较长上下文，并继续排查 QAT 第 6 步对激活量化的敏感性和视觉后段的投影误差。然后在共享设备 attention/KV 和视觉图调度可用时扩展设备路径。DFlash-2 需要单独接入并对齐。原始 BF16 权重与量化权重间的任务质量损失尚无成对结果。
