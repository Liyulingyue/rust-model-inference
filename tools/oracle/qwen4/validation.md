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

SHA256 见 `sha256.txt`（生成后补入）。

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
| `Hello` | `Hello! How can I help you today?` | 同左 | 16/16 token 一致 |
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
- HTTP：`POST /v1/chat/completions`（model id 为文件名 stem），
  `usage={prompt_tokens:18, completion_tokens:32}`，内容与 CLI 32-token 输出完全一致。
- JEV 文本：`--jev --jev-context '今天天气很好，适合出门。' --jev-question '天气如何？'
  --jev-option '好' --jev-option '坏'` → choice A，A=0.9938 / B=0.0062。
- 分组 JEV：代码已接入，未跑真实请求。
- `--compute auto`：无 Vulkan 构建时回退 CPU；严格 `--compute vulkan` 由
  `HybridSession` 报“不支持完整设备路径”。

## 数值边界

- greedy token 序列按“结果正确”验收；FP8/Q4 反量化、RMSNorm、softmax、RoPE、
  GDN scan、MoE top-k 不做逐位对齐。
- llama.cpp server 的 `n_probs` 与 Rust 原始 logits 尺度不同（server 返回的是
  采样后 logprob），只用于 top-k 排序对照：Hello 的 top-5 token 排序一致
  （9419, 12675, 18103, 760, 40），第 6 名起受量化/采样视图影响。
- 图像路径未与 llama.cpp 做 logits 对拍。

## 未验证

- 本仓库转换器输出的 F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K 真实权重
  （FP8 源 60 GB 未下载；只跑了合成夹具）。
- 分组 JEV、HTTP 图像、Vulkan、MTP、>2048 token QSA。
