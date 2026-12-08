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

双方同一 GGUF，Rust F32 KV，llama.cpp 默认 KV。分数减去各自 top-1 再对齐，
消除 log-softmax 的加性常数；只统计双方 top-10 都出现的条目。不是全词表 logits 数值对齐。

| 样本 | 相交分数数目 | 中心化分数 RMSE | 最大绝对误差 | 平均 top-5 交集 |
| --- | ---: | ---: | ---: | ---: |
| 英文 | 88 | 1.415 | 3.782 | 4.30 / 5 |
| 中文 | 275 | 1.057 | 4.481 | 4.34 / 5 |

短提示冒烟门槛是 RMSE ≤ 1.6、平均 top-5 交集 ≥ 4、greedy ID 一致。排序与分数有差异，
不要求逐位相同。图像只比了答案含义，未对拍图像 logits。

同机单次中文实测：Rust prefill 5.57 s、decode 3.70 token/s，llama.cpp prefill 0.98 s、
decode 4.03 token/s。Rust 预填充较慢；当前 HC 投影仍有逐行工作，但这些总计时没有分解
各算子耗时，不能把差距全部归因到 HC。不是稳态性能基准。

## 官方 FP8 → Q8_0 独立复验

- 完整源通过固定修订逐片 SHA256 检验。转换器输出 Q8_0 主模型 **59,979,779,872 B / 912 张量**，
  配套 F16 mmproj **899,282,848 B / 334 张量**。两份文件均完成 CPU 推理：中文自介 CLI 与 HTTP
  的 16-token 输出相同；HTTP 256×256 测试图回答 red and blue。
- 同一 Q8_0 GGUF、同一 ChatML 18 个输入 ID、greedy、两端 F32 KV。llama.cpp 默认 CPU repack
  首步选 40，Rust 选 760；关闭 llama.cpp repack 后前两步一致，第 3 步分岔（Rust 4439，
  llama.cpp 369）。该步两候选的分差分别约 0.0030 和 0.0373（各自首选高于第二名），
  后续输出不能再直接比较。
- 仅在共同前缀下量化数值差异：无 repack 时 3 步共 20 个 top-10 相交分数；中心化 RMSE **1.001**，
  最大绝对误差 **1.934**，平均 top-5 交集 **2.67 / 5**。因此 Q8_0 **未通过**本文的 greedy/top-5
  对齐门槛；它的真实转换和推理冒烟通过，但不能与 UD-Q4_K_S 的对齐结果混用。

## 未验证

- 本仓库转换器输出的 F32/F16/BF16/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K 真实主模型推理（只有合成夹具）。
- 分组图像 JEV、独立 Vulkan 后端、MTP、>2048 token QSA。
