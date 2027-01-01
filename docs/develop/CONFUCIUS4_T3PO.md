# Confucius4-T3PO 中英文本同传

[有道发布的模型](https://huggingface.co/netease-youdao/Confucius4-T3PO)接收文字片段。每次推理可以等待更多原文，也可以提交一段译文。输入可以是上游 ASR 已经确认的增量文字。语音识别、改写上一段输入、术语表和朗读不在这个解码器的范围内。

当前状态为 **Experimental**。优先使用[官方 Q5_K_M](https://huggingface.co/netease-youdao/Confucius4-T3PO-GGUF) 和 `--kv-cache f32`。各精度的运行记录和误差分析见[验证记录](../../tools/oracle/confucius4_t3po/validation.md)；命令、请求体与错误码见[用法](../usage/confucius4-t3po.md)。

这组数值门槛（相对 L2 ≤ 0.05、余弦 ≥ 0.998、KL ≤ 0.01）与推荐配置都是**在 Apple M3 Max（aarch64）上量的**。让 K 量化投影按块求整数和的那条路径只在带 dotprod 的 ARM64 上启用（见下文「模型和计算」）；x86 走原有归约，行为相对改动前不变，但**这组门槛没有在 x86 上量过**。

## 快速运行

从 GGUF 仓库取单个文件即可。下文假设 `MODEL` 指向这个文件。构建 CPU 版可以去掉 `--features vulkan`，并将 `--compute` 设为 `cpu`。

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
BIN=target/release-fast
MODEL=/path/to/Confucius4-T3PO-Q5_K_M.gguf

"$BIN/rust-model-inference" --model "$MODEL" --compute auto --kv-cache f32 \
  --translate zh2en --prompt '你好，世界！'
printf '%s\n' 'Good morning.' | "$BIN/rust-model-inference" --model "$MODEL" \
  --compute cpu --kv-cache f32 --translate en2zh --latency-mode low
```

使用 `--prompt` 会提交一个片段，省略它时逐行读取标准输入。每行只传**新增部分**。要翻译以 `--` 开头的文字，请用标准输入，避免和命令行选项混淆。输出是 JSON Lines。等待时保留原文，提交译文时清空待译内容。文件结尾会强制翻译剩余内容。以下为 `--translate zh2en --latency-mode high --prompt 我` 的示例。

```json
{"type":"wait","source_units":1}
{"type":"translation","source":"我","text":"I","source_units":1}
```

中文按字符计数，连续 ASCII 单词按一个单位处理，空白保留且不计数。中文输入以半个英文单词结尾时可以暂时没有事件。英文按空白分词。达到 20 个单位会强制提交，未完的拉丁单词可延后至 200 个单位。单次生成上限默认为 128 个 token，使用 `--max-tokens` 调整。达到上限时，官方策略会把已经生成的非空文本作为这一段的译文，过小的上限可能截断译文。

## HTTP

```sh
"$BIN/rust-model-server" --model "$MODEL" --compute auto --kv-cache f32 \
  --host 127.0.0.1 --port 8080
```

`POST /v1/translations` 只在加载本模型时注册。请求体提供方向 `zh2en` 或 `en2zh`、最多 64 段新增文字和可选状态。每个请求的最后默认强制翻译，连续请求请显式传 `"flush":false`，并将响应中的 `pending` 和 `history` 一起传回。历史保留最近 30 对。不同用户之间无需共享会话标识。

中译英时，若重新拼接会改变词边界，响应还会带有 `pending_breaks`。例如先收到 `high-`、再收到 `speed`，直接拼接后会把原来两个单位算成一个。请把该字段与 `pending` 一起原样传回。它记录字符串内严格递增的 UTF-8 字节偏移，译文提交后自动清空。

```sh
curl -sS http://127.0.0.1:8080/v1/translations -H 'Content-Type: application/json' \
  -d '{"direction":"zh2en","latency_mode":"high","chunks":["我"],"flush":false}'
# {"events":[{"type":"wait","source_units":1}],"pending":"我","history":[]}

curl -N http://127.0.0.1:8080/v1/translations -H 'Content-Type: application/json' \
  -d '{"direction":"zh2en","latency_mode":"high","pending":"我","history":[],"chunks":[],"stream":true}'
```

SSE 逐段发送 `wait` 或 `translation`。最后的 `done` 事件带上新的 `pending`、`history` 和可能存在的 `pending_breaks`。参数错误返回 400，生成槽被占用时返回 429，推理失败返回 500。流开始后发生的错误通过 `error` 事件返回。只有收到成功响应或 `done` 才应保存新状态。

| `latency_mode` | 等待参数 τ | 行为 |
|---|---:|---|
| `low` | 0.9375009536743164 | 倾向较早提交 |
| `native` | 0 | 默认，由模型决定 |
| `high` | −0.39 | 倾向继续等待 |

同传采用贪心解码。对两个停止 ID 151643 和 151645 分别加上 −τ 和 −1.05τ，然后对提示词和已生成文本中出现过的每个 ID 施加一次 1.05 的重复惩罚。强制翻译时取消偏置并在第一步屏蔽两个停止 ID。历史分隔符 `¦` 和 `§` 在写入历史前分别替换成全角竖线和中文分号。

## 直接调用解码器

不传 `--translate` 时，`--prompt` 接收普通用户消息，使用权重内的 Jinja 模板。直接调用 `/v1/chat/completions` 时由请求方构造提示词，可接有道的 `OpenAICompatibleGenerator`。支持 JSON 和 SSE，支持 `temperature`、`top_k`、`top_p`、`seed`、`min_tokens`、`logit_bias` 和 `repetition_penalty`。默认温度 0.7、top-k 20、top-p 0.8、重复惩罚 1.05。用 `temperature=0` 复现贪心结果。无工具、思考或媒体输入。单项和分组 JEV 使用共享 `--jev`、`/v1/jev/score` 和 `/v1/jev/grouped` 入口，评分仅表示候选标签的条件概率。

## 模型和计算

官方 GGUF 使用 `qwen2`，实际名称为 `Confucius4-SimulTrans`。转换器写入 `Confucius4-T3PO`。入口只接受这两个名称与架构的组合，继续校验元数据、控制 token、579 个必需张量的 shape、存储类型和字节数。其他 Qwen2 权重沿用原来的分发。**不要改写 GGUF 内部的 `general.name`**：改名后它会按普通 Qwen2 加载，同传入口、模板与上面的校验全部静默失效（磁盘上的文件名可以改）。

| 组件 | 契约 |
|---|---|
| 解码器 | 48 层，宽 5120，SwiGLU 中间层 13824，RMSNorm ε=1e−6，独立词嵌入和输出矩阵 |
| 注意力 | 40 个 Q 头、8 个 KV 头、头宽 128，全因果注意力，Q/K/V 各自带偏置，NeoX RoPE 基数 1e6，上下文最多 32768 |
| Tokenizer | Qwen2 BPE，152064 槽，151387 条合并规则，ChatML，不自动添加 BOS |
| 权重 | [转换器](../../tools/converter/confucius4_t3po/convert.py)按分片读取 BF16，向量保留 F32，矩阵类型见[覆盖矩阵](../../tools/oracle/confucius4_t3po/matrix.csv) |
| CPU | 共享 SIMD、线程池和量化内核，KV 可选 F16 或 F32 |
| Vulkan | 在每层提交 Q/K/V、注意力输出、gate、up、down 七个投影。偏置、RoPE、归一化、注意力、KV、残差、LM head 和采样留在 CPU。Auto 按批量选择，单行解码可能回到 CPU |

共享 Qwen3 会话的整图设备实现缺少本模型需要的 QKV 偏置，因此使用保留主机计算的投影接口。按 token ID 复用最长公共前缀，重新分词会改变末尾合并边界。重复提交同一段待译文字时，只有 KV 长度也一致才复用采样前的 logits。

在支持 dotprod 的 ARM64 主机上，T3PO 的 Q4_K、Q5_K、Q6_K 投影将每个量化块的整数点积相加后再缩放；Vulkan 使用对应的行内核。F16 KV 使用原生半精度向量点积时，若结果溢出会用 F32 重算。CPU、Auto、严格 Vulkan 的数值门槛相同。其他架构沿用原有内核。

## 性能

下表记录相对 L2 修复前的性能。K 量化的投影调度已更改，修复后的速度需要单独测量。同机测量方法和原始时间见 [performance.json](../../tools/oracle/confucius4_t3po/performance.json)。每个设备投影都要跨主机和设备传递输入、输出，单 token 解码时提交成本占比更高。

Apple M3 Max、8 线程、批量 1、F32 KV。每格为 **236 个 token 的预填充 / 随后 4 步解码** 的秒数，各取 3 次独立进程的中位数。预热文件缓存，不计加载。Q5_K_M 使用本分支早期构建，Q4_0 使用批量投影优化后的构建。测试机还有其他计算负载，换页会显著影响时间，请结合原始三轮读数判断。

| 权重 | llama.cpp CPU | Rust CPU | Rust Auto | Rust Vulkan |
|---|---:|---:|---:|---:|
| Q5_K_M | 43.33 / 1.95 | 52.42 / 33.79 | 12.60 / 43.77 | 11.74 / 2.44 |
| Q4_0 | 17.46 / 3.55 | 33.10 / 6.09 | 18.18 / 22.58 | 19.18 / 2.78 |

在 ARM 上，Q4_0 的批量路径让四行输入共用一次解包。单线程测首层 K 投影的 32 行合成输入，原标量循环约 26.7 ms，逐行 NEON 约 7.8 ms，四行 dotprod 约 3.5 ms。这是局部算子计时。整模还要处理权重读取、量化、注意力、KV 和采样。
