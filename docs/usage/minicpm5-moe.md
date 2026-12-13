# MiniCPM5-15B-A2.5B

使用 `general.architecture = minicpm5_moe` 的 [OpenBMB GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF)。运行时处于 `Experimental` 状态。官方权重的固定样例已核对分词和生成序列，部分全词表 logits 的误差超过预定容差。[验证记录](../../tools/oracle/minicpm5_moe/validation.md)

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
    --bin rust-model-inference --bin rust-model-server
MODEL=models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
target/release-fast/rust-model-inference --model "$MODEL" --compute cpu \
    --kv-cache f32 --max-context 2048 --temp 0 --max-tokens 64 \
    --prompt '请用两句话介绍一下深度学习。'
```

CLI 和 HTTP 默认使用 GGUF 自带的 Jinja 模板并直接回答。`--thinking`（HTTP `enable_thinking: true`）使用思考模板。`--chat-template-file` 可以替换模板。`--bench` 对原始 `--prompt` 编码，可搭配 `--temp 0 --seed 42` 复现实验。温度采样默认使用模型的 top-p 设置。

```sh
target/release-fast/rust-model-inference --model "$MODEL" --compute cpu \
    --jev --jev-context '苹果是红色的。' --jev-question '苹果是什么颜色？' \
    --jev-option '红色' --jev-option '蓝色' --jev-output json
```

## HTTP

```sh
target/release-fast/rust-model-server --model "$MODEL" --compute auto \
    --kv-cache f32 --max-context 2048 --host 127.0.0.1 --port 8080

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"请用两句话介绍一下深度学习。"}],"temperature":0,"max_tokens":64}'

curl -fsS http://127.0.0.1:8080/v1/jev/score \
    -H 'Content-Type: application/json' \
    -d '{"context":"苹果是红色的。","questions":[{"text":"苹果是什么颜色？","options":["红色","蓝色"]}]}'
```

聊天请求可加 `"stream": true` 启用 SSE。分组评分使用 `POST /v1/jev/grouped`，对应 CLI 的 `--jev-multi` 或 `--jev-block`。媒体输入和推测解码会被拒绝。

Chat Completions、Anthropic Messages 和 Responses 的 `top_p` 接受 `(0, 1]` 内的数字。`1.0` 禁用核采样过滤，省略或传 `null` 使用 GGUF 的 `general.sampling.top_p`（缺省为 `0.95`）。`temperature: 0` 时始终使用贪心解码。省略 `--threads` 或传 `--threads 0` 时使用可用线程数（最多 8 个），正整数按指定值执行。

F32 和 F16 KV 都可选。`--compute auto` 按矩阵形状和设备能力决定是否卸载投影。`--compute vulkan` 要求设备和兼容投影。默认调度可在 Vulkan 上执行常规投影以及选定专家的 gate/up/down，CPU 保留 attention/KV、专家路由、纠偏和 tie-break、权重归一化、rank-order 归约及输出头。CPU 专用构建可省略 `--features vulkan`。

`RMI_MINICPM5_DEVICE_GRAPH=1` 可临时启用实验性的 Vulkan 常驻调度。它需要设备同时容纳整套计算权重和会话缓冲区。在 16 GiB M4 上，Q4_K_M 最新三轮 64-token 请求的中位用时为常驻 Vulkan 14.39 秒、主机调度 Vulkan 19.85 秒、CPU 4.63 秒。CPU 用时随负载波动较大。Q4_K_M 全词表误差超限，IQ2_XXS 在第二个 token 出现分叉。转换命令、耗时和数值结果见 [Oracle](../../tools/oracle/minicpm5_moe/README.md)。

## HTTP 工具调用

`POST /v1/chat/completions` 接受 OpenAI 格式的 `tools`。服务端使用模型的 Jinja 模板渲染工具定义，把生成的 XML 转成 `tool_calls`，并检查函数名、声明的参数类型及必填参数。函数由客户端执行。

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Call catalog_lookup with item apple. After the tool replies, write only its exact value."}],
         "tools":[{"type":"function","function":{"name":"catalog_lookup",
         "description":"Look up one fruit in the local toy catalog.",
         "parameters":{"type":"object","properties":{"item":{"type":"string"}},"required":["item"]}}}],
         "temperature":0,"max_tokens":96}'
```

工具调用正常结束时，`finish_reason` 为 `tool_calls`。JSON 返回中，`function.arguments` 是 JSON 字符串。SSE 在 `choices[0].delta.tool_calls` 中按 `index` 发送调用和参数片段。继续对话时，保留原消息和助手的 `tool_calls`，再追加 `role` 为 `tool` 的消息，填入对应的 `tool_call_id` 和结果 `content`。

- `tool_choice` 可设为 `auto`，由模型决定是否调用工具。
- `required` 要求至少一个调用。指定 `{"type":"function","function":{"name":"catalog_lookup"}}` 时只向模型提供该函数。两种模式均通过提示引导模型，服务端拒绝不符合选择的输出。
- `none` 禁用当前回复的工具调用。已提交的调用和结果仍保留在历史中。

以下命令使用 CPU 和 F32 KV 验证 JSON、SSE 及工具结果回传，并保存 HTTP 请求和响应。

```sh
python3 tools/oracle/minicpm5_moe/verify_tools.py "$MODEL" target/minicpm5-tool-check \
    --server target/release-fast/rust-model-server
```
