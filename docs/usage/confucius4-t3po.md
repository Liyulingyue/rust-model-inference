# Confucius4-T3PO 中英文本同传

[有道 Confucius4-T3PO](https://huggingface.co/netease-youdao/Confucius4-T3PO) 是一个 14B 的中英双向**文本**同传模型：它接收一段段文字，每一步可以「等待更多原文」，也可以「提交一段译文」。输入通常是上游 ASR 已经确认的增量文字。语音识别、改写上一段输入、术语表与朗读不在这个解码器的范围内。

当前状态是 **Experimental（部分适配）**。推荐从[官方 GGUF 仓库](https://huggingface.co/netease-youdao/Confucius4-T3PO-GGUF)取 **Q5_K_M**，并用 `--kv-cache f32`。各精度的运行记录、误差分析和复现命令见[验证记录](../../tools/oracle/confucius4_t3po/validation.md)；实现与限制见[开发说明](../develop/CONFUCIUS4_T3PO.md)。

## 准备

一个 GGUF 文件就够了（内含 Qwen2 BPE 与 ChatML 模板），不需要 `--mmproj`。自己转换见[转换器说明](../../tools/converter/confucius4_t3po/README.md)。

> **不要改 GGUF 内部的模型名。** 入口按 `general.architecture == qwen2` **加** `general.name`（`Confucius4-SimulTrans` 或 `Confucius4-T3PO`）识别这个模型；改写 `general.name` 会让它按**普通 Qwen2** 加载——同传入口、模板与元数据校验全部失效，而且不会报错。磁盘上的文件名可以随便改。

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
BIN=target/release-fast
MODEL=/path/to/Confucius4-T3PO-Q5_K_M.gguf

# 中译英，一次提交一段
"$BIN/rust-model-inference" --model "$MODEL" --compute auto --kv-cache f32 \
  --translate zh2en --prompt '你好，世界！'

# 英译中，逐行读标准输入；每行只传「新增部分」
printf '%s\n' 'Good morning.' | "$BIN/rust-model-inference" --model "$MODEL" \
  --compute cpu --kv-cache f32 --translate en2zh --latency-mode low
```

- `--translate zh2en|en2zh`：方向。不传时 `--prompt` 就是一条普通用户消息（走权重里的 Jinja 模板），可以用 `--jev`、`--serve` 等既有入口。
- `--latency-mode low|native|high`：等待参数 τ 分别是 0.9375 / 0 / −0.39；`low` 倾向早提交，`high` 倾向多等。默认 `native`。
- `--prompt` 提交一个片段；省略时逐行读标准输入。要翻译以 `--` 开头的文字请用标准输入，避免被当成选项。
- `--max-tokens`：单次生成上限，默认 128。达到上限时按官方策略把已生成的非空文本当作这一段的译文，过小会截断。
- `--kv-cache f32|f16`：推荐 `f32`；F16 的数值记录见验证记录。
- 只做 CPU 时去掉 `--features vulkan` 并用 `--compute cpu`。

输出是 JSON Lines：`{"type":"wait",...}` 表示还在等原文，`{"type":"translation",...}` 表示提交了一段译文。中文按字符计数，连续的 ASCII 单词算一个单位，空白保留但不计数；累计到 20 个单位会强制提交，未写完的拉丁单词最多延后到 200 个单位。文件结尾会强制翻译剩余内容。

## HTTP

```sh
"$BIN/rust-model-server" --model "$MODEL" --compute auto --kv-cache f32 \
  --host 127.0.0.1 --port 8080
```

`POST /v1/translations` 只在加载本模型时注册，支持 JSON 与 SSE：

```sh
curl -sS http://127.0.0.1:8080/v1/translations -H 'Content-Type: application/json' \
  -d '{"direction":"zh2en","latency_mode":"high","chunks":["我"],"flush":false}'
# {"events":[{"type":"wait","source_units":1}],"pending":"我","history":[]}

curl -N http://127.0.0.1:8080/v1/translations -H 'Content-Type: application/json' \
  -d '{"direction":"zh2en","latency_mode":"high","pending":"我","history":[],"chunks":[],"stream":true}'
```

- 请求体：`direction`、`latency_mode`、`chunks`（最多 64 段新增文字）、`pending` / `history` / `pending_breaks`（上一次响应里的状态，原样传回）、`max_tokens`、`flush`（默认 `true`；连续请求请显式传 `false`）、`stream`。
- 每个请求自带状态，不同用户之间不需要共享会话标识；历史保留最近 30 对。
- 中译英时，若重新拼接会改变词边界（例如先 `high-` 再 `speed`），响应会带 `pending_breaks`（字符串内严格递增的 UTF-8 字节偏移），请与 `pending` 一起原样传回；译文提交后自动清空。
- SSE 逐段发 `wait` / `translation`，最后的 `done` 事件带新的 `pending`、`history` 与可能存在的 `pending_breaks`。**只有收到成功响应或 `done` 才保存新状态。**
- 错误：参数错误 400，生成槽被占用 429，推理失败 500；流开始后的错误通过 `error` 事件返回。同一时间只跑一个生成。

不传 `--translate` 时，`/v1/chat/completions` 由请求方自己构造提示词（可接有道的 `OpenAICompatibleGenerator`），支持 `temperature`、`top_k`、`top_p`、`seed`、`min_tokens`、`logit_bias`、`repetition_penalty`，以及单项和分组 JEV（`/v1/jev/score`、`/v1/jev/grouped`）。同传本身用贪心解码：对两个停止 ID 加 −τ 与 −1.05τ 的偏置，再对提示词与已生成文本中出现过的每个 ID 施加一次 1.05 的重复惩罚；强制翻译时取消偏置并在第一步屏蔽停止 ID。

## 计算与数值

- **CPU**：共享的 SIMD、线程池与量化内核。
- **Vulkan（部分）**：每层把 Q/K/V、注意力输出、gate、up、down 七个投影提交到设备；偏置、RoPE、归一化、注意力、KV、残差、LM head 与采样留在主机。`--compute auto` 按批量选择，单行解码可能回到 CPU；`--compute vulkan` 下这七个投影一定在设备上。
- **对齐门槛是在 Apple M3 Max（aarch64）上量的**：相对 L2 ≤ 0.05、余弦 ≥ 0.998、KL ≤ 0.01，并逐位置核对原始首选与施加重复惩罚后的贪心 ID。让 Q4_K / Q5_K / Q6_K 投影「先按块求整数和再缩放」的那条路径**只在带 dotprod 的 ARM64 上启用**；x86 走原有归约——行为相对旧版本不变，但**没有在 x86 上量过这组门槛**。

## 还没做的

- 只验了 Q5_K_M、Q4_K、Q6_K（以及合并前的 Q4_0）的整模回放；Q8_0、Q4_1、BF16 等其它整模格式未验。
- 没有常驻设备的整图执行：注意力与 KV 仍在主机。
- 语音识别、媒体输入与工具调用不在范围内；有道原版的搜索/工具循环没有实现。
- 覆盖限于固定用例与 M3 Max；其它输入和硬件仍可能出现译文或等待时机的差异。
