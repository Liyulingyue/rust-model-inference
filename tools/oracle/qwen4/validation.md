# Qwen4 validation

主机：MacBook Pro M3 Max，16 核，64 GB，macOS；Rust `--profile release-fast`；
llama.cpp `230c2d5d6` CPU 构建（`GGML_METAL=OFF`）。
日期：2026-12-08。

## 权重

```text
models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf  22,655,508,576 B
models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf  11,520,258,240 B
models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf                                            899,283,200 B
```

SHA256 见 [sha256.txt](sha256.txt)。

另外，官方 FP8 来源的 33 个分片（60,165,780,266 B）下载至 `models/Qwen4-35B-A3B-FP8/`，
逐片与 Hugging Face `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` 的 [LFS SHA256](official-fp8.sha256) 匹配。
根 config、索引、预处理、基础 tokenizer 配置、以及 `tokenizer-compat/tokenizer.json` 与官方文件一致；
`tokenizer-compat` 下的配置与模板仅 CRLF/LF 不同。

## Tokenizer

Prompt 文本（含 ChatML 与空 thinking 块）：

```text
<|im_start|>user
你好，请介绍一下你自己。<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- Rust：`[248045, 846, 198, 109266, 3709, 96220, 113552, 111522, 1710, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]`
- llama.cpp `/tokenize`：完全相同的 18 个 ID。

## Greedy 对齐

| prompt | Rust | llama.cpp | 结果 |
| --- | --- | --- | --- |
| `Hello` | `Hello! How can I help you today?` | 同左 | 10/10 token 一致（含结束 ID 248046；上限 16） |
| `你好，请介绍一下你自己。` | `你好！我是千问，由阿里巴巴集团自主研发的大语言模型。\n\n我可以帮你做很多事情，比如：\n\n- **回答问题**：从日常知识到` | 同左 | 32/32 token 一致 |

命令：

```bash
./target/release-fast/rust-model-inference --model <shard1> --prompt '你好，请介绍一下你自己。' \
  --max-tokens 32 --temp 0 --compute cpu --max-context 128 --threads 16

# llama.cpp
curl -s -X POST http://127.0.0.1:18080/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","n_predict":32,"temperature":0,"top_k":1,"top_p":1,"min_p":0,"cache_prompt":false,"stream":false}'
```

## 入口

- CLI 文本：通过（见上）。
- CLI 图像：`--mmproj mmproj-F16.gguf --image /tmp/qwen4_test.png`（768×768，
  红底蓝方块，576 vision tokens），输出
  `The image contains two colors: red and blue.`；vision 编码 25.8 s，prefill 92.1 s，
  decode 3.7 tok/s（16 线程）。
- HTTP 文本：`POST /v1/chat/completions`（model ID 为首片文件名 stem），
  `usage={prompt_tokens:18, completion_tokens:32}`，内容与 CLI 中文 32-token 输出一致。
- HTTP 图像：同一张 256×256 红底蓝方块，Rust 回答 “The image contains two colors: red and blue.”，
  llama.cpp 回答 “red, blue”。这是语义冒烟测试；服务端模板不同，不做 token 或耗时对比。
  生成预算超限的文本和图像请求，无论 stream 开关均在生成前返回 400。
- JEV 文本：`--jev --jev-context '今天天气很好，适合出门。' --jev-question '天气如何？'
  --jev-option '好' --jev-option '坏'` → choice A，A=0.9938 / B=0.0062；HTTP `/v1/jev/score`
  同样选 A（0.9937559）；`/v1/jev/image` 选 red and blue（0.9997543）。
- 分组文本 JEV：同一“天气”二选一，CLI BlockChoice 与 HTTP `/v1/jev/grouped` 均选 A；
  HTTP A=0.99996984。分组图像未实测。
- `--compute auto`：无 Vulkan 构建时回退 CPU；严格 `--compute vulkan` 由
  `HybridSession` 报“不支持完整设备路径”。

## 数值边界

双方同一 GGUF，Rust F32 KV。UD-Q4_K_S 对照原始 llama.cpp 默认 KV；Q8_0 使用 llama.cpp
`--no-repack --flash-attn off -ctk f32 -ctv f32`。分数减去各自 top-1 再对齐，
消除 log-softmax 的加性常数；只统计双方 top-10 都出现的条目。不是全词表 logits 数值对齐。

| 样本 | 相交分数数目 | 中心化分数 RMSE | 最大绝对误差 | 平均 top-5 交集 |
| --- | ---: | ---: | ---: | ---: |
| 英文，UD-Q4_K_S | 84 | 0.961 | 3.440 | 4.40 / 5 |
| 中文，UD-Q4_K_S | 273 | 0.945 | 4.597 | 4.22 / 5 |
| 中文，官方 FP8 → Q8_0 | 136 | 0.869 | 3.395 | 4.25 / 5 |

短提示冒烟门槛是 RMSE ≤ 1.6、平均 top-5 交集 ≥ 4、greedy ID 一致。排序与分数有差异，
不要求逐位相同。图像只比了答案含义，未对拍图像 logits。

同机单次中文实测：Rust prefill 5.57 s、decode 3.70 token/s，llama.cpp prefill 0.98 s、
decode 4.03 token/s。Rust 预填充较慢；当前 HC 投影仍有逐行工作，但这些总计时没有分解
各算子耗时，不能把差距全部归因到 HC。不是稳态性能基准。

## 官方 FP8 → Q8_0 独立复验

- 完整源通过固定修订逐片 SHA256 检验。转换器输出 Q8_0 主模型 **59,979,779,872 B / 912 张量**，
  配套 F16 mmproj **899,282,848 B / 334 张量**。两份文件均完成 CPU 推理：中文自介 CLI 与 HTTP
  的 16-token 输出相同；HTTP 256×256 测试图回答 red and blue。
- 旧实现误用了 Qwen3.5 的 GDN epsilon-floor L2，且强制标量，导致实际 Q8_0 在无 repack
  Oracle 的第 3 个 token 分岔。Qwen4 现在用 pinned 图的 RMSNorm(eps / width) 后乘 1/sqrt(width)，
  默认走共享算子的 CPU SIMD 分发。修正后，同一 Q8_0 GGUF、同一 18 个输入 token、F32 KV、
  无 repack Oracle 上 **16/16 greedy ID 一致**，通过本页数值门槛。默认 repack 的 Oracle 使用另一组
  CPU 内核，首个 greedy ID 仍不同，未声称与该配置对齐。

## QSA：实际稀疏选择

- 标准 Q4_K_S，`top_k=2048`、块大小 4。提示用 `'alpha beta gamma delta ' * 515`
  加 `'Continue the pattern with exactly one word.'`，ChatML 后两端 **2080 行**。Rust CLI
  `--max-context 2304 --prefill-batch-size 64 --temp 0 --max-tokens 1` 与固定 llama.cpp
  （F32 KV，flash off）都选 **19639 / `delta`**。首步共同 top-10 8 个分数，中心化 RMSE
  **0.624**，top-5 交集 **4/5**。这一个提示超过原始裁剪点，并不验证百万 token 容量。
- 另用同一真实 Q4 权重的 COW 副本，仅把 `top_k` 改成 8，使两条短文在首步都走稀疏。
  Oracle 默认 repack、F32 KV、flash off：英语 **10/10**（含结束）和中文 **16/16** ID 一致；
  中心化 RMSE **1.141 / 1.400**，平均 top-5 交集 **4.10 / 4.13**。
- 缩预算的中文夹具，CLI 3 行和 64 行 prefill chunk 的 16 个 ID 和调试 top-10 行一致；
  HTTP JSON 与 SSE（3 行 chunk）也返回一致文本，JSON 记 18/16 token，SSE 正常 `[DONE]`。
- 单测直接断言进入稀疏时的原 KV 行号、部分尾块、等分确定性、跨 chunk 和失败后的覆盖重试。

## Apple M3 Max：实验性 Auto 混合 Vulkan

主干和 F32 KV 留在 CPU；只有最终词表投影在设备上。Apple M3 Max / MoltenVK 1.4.2，16 CPU 线程。
固定中文提示、相同 18 个输入 IDs，每档 6 个 greedy IDs；每个位置比较全部 **248,320** 个 logits。
验收预设相对 RMSE ≤ 0.003、最大绝对误差 ≤ 0.05、greedy ID 相同，不要求逐位一致。实测两档
均 **6/6**，六行最大相对 RMSE 和绝对误差均为 **0**；不是承诺跨设备逐位一致。

| 真实权重 | 实际 Vulkan head | 首次投影 CPU / Auto | 后续投影中位数 CPU / Auto |
| --- | --- | ---: | ---: |
| UD-Q4_K_S | Q6_K（417 MB 上传一次） | 30.0 / 105.5 ms | 11.8 / 4.8 ms |
| 官方 FP8 → Q8_0 | Q8_0（540 MB 上传一次） | 13.0 / 117.1 ms | 5.1 / 6.4 ms |

两档真实 CLI 各 6 次接受的设备输出，CPU 均 0 次。一次上传后每行新增一个 Vulkan submission；
HTTP JSON 与 SSE 各生成 6 个 token，内容一致，两档各有 12 次接受的设备输出。Q4 CLI JEV 在 CPU
和混合 Auto 都选 A（0.9725，4 位小数相同）；混合的 2 个 prefill chunk 各有设备投影。
无 Vulkan ICD 时 Auto 回到 CPU（`Hello` 头两个 ID 9419、0），严格 Vulkan 明确拒绝整模。
硬件测试多次复用同一权重；注入命令超时后禁用 head 且不替换原 logits。

这些是 release-fast、带诊断的单次投影读数，不代表端到端加速。首次上传增加约 75–104 ms，Q8_0
这个样本的后续投影也更慢；因此混合模式**默认关闭**。相同权重的 llama.cpp CPU 对齐见上；
它没有对应的 CPU 主干 / Vulkan 词表混合可比设定。复现见 [Oracle README](README.md)。

## 未验证

- 本仓库转换器输出的 F32/F16/BF16/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K 真实主模型推理（只有合成夹具）。
- 分组图像 JEV、整模 Vulkan、混合图像与分组 JEV、MTP、百万 token 的实际容量与长上下文数字。
