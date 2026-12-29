# MiniCPM5-15B-A2.5B

使用 `general.architecture = minicpm5_moe` 的 [OpenBMB GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF)。运行时状态见 [`SUPPORTED_MODELS.md`](../develop/SUPPORTED_MODELS.md)：官方 Q8_0 / Q4_K_M 与除 IQ1_M、IQ1_S 外的本地导出为 `Verified`。官方权重的固定样例已核对分词和生成序列；逐值 logits 的误差超过预定容差，但两侧走的不是同一套算术，按[门禁口径](../../tools/oracle/minicpm5_moe/validation.md#gate-policy)除 IQ1_M、IQ1_S 外满足分发等效。[验证记录](../../tools/oracle/minicpm5_moe/validation.md)

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
    --bin rust-model-inference --bin rust-model-server
MODEL=models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
target/release-fast/rust-model-inference --model "$MODEL" --compute cpu \
    --kv-cache f32 --max-context 2048 --temp 0 --max-tokens 64 \
    --prompt '请用两句话介绍一下深度学习。'
```

CLI 和 HTTP 默认使用 GGUF 自带的 Jinja 模板并直接回答。`--thinking`（HTTP `enable_thinking: true`）使用思考模板。`--chat-template-file` 可以替换模板。`--bench` 对原始 `--prompt` 编码。贪心解码用 `--temp 0`，结果与种子无关。温度采样默认使用模型的 top-p 设置，可以加上 `--temp 0.7 --top-k 32 --top-p 0.9 --seed 42` 限制候选词并固定随机种子。省略 `--seed` 时每次请求随机初始化，`--seed 0` 则固定使用 0。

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

Chat Completions、Anthropic Messages 和 Responses 都支持 `top_k`、`top_p` 和非负整数 `seed`。先按 `top_k` 保留候选词，再按累计概率应用 `top_p`，最后应用温度。`top_k` 省略、为 `null` 或为 0 时不限制候选数量。`top_p` 接受 `(0, 1]` 内的数字，1 禁用核采样过滤，省略或为 `null` 时使用 GGUF 的 `general.sampling.top_p`（缺省为 `0.95`）。温度为 0 或 `top_k` 为 1 时使用贪心解码。

## 选择计算路径

F32 和 F16 KV 都可选。省略 `--threads` 或传 `--threads 0` 时使用可用线程数（最多 8 个），正整数按指定值执行。CPU 专用构建可省略 `--features vulkan`。

| 参数 | 执行方式 |
| --- | --- |
| `--compute cpu` | 全程使用 CPU。 |
| `--compute auto` | 默认由主机调度，按矩阵形状和设备能力卸载投影和专家计算。 |
| `--compute vulkan` | 优先把权重、KV、注意力、路由、专家、输出头和采样保留在设备上。设备不支持所需形状或预估显存不足时，打印提示并尝试由主机调度 Vulkan 投影。 |

常驻图为每次请求单独建立 KV。HTTP 服务复用模型权重，首次推理对权重分页和上传做额外同步。后续请求直接使用已就绪的权重。常规采样每步只回读状态和一个 token ID。JEV、显式 logits 跟踪和接近概率边界的高精度复算需要回读 logits。

在 16 GiB 的 Apple M4 上，官方 Q4_K_M 的[同一段 32 token 回复](../../tools/oracle/minicpm5_moe/validation.md#native-activation-timings)实测 CPU 为 17.39 token/s，常驻 Vulkan 为 17.49 token/s。生成 64 token 时，两者的回复在后段出现差异。Vulkan 更早返回首段文字（0.306 秒，CPU 为 0.581 秒），CPU 后续解码较快（23.09 token/s，Vulkan 为 20.39 token/s）。运行时负载和文件缓存会影响结果。

在 NVIDIA 机器（aarch64）上结论反过来，常驻图更快：64 token 稳态解码 37.0 token/s（CPU 28.7），1281 token 预填充 5.40 秒（CPU 31.6 秒）。同一 prompt 下 CPU 与常驻 Vulkan 的回复在第 50 个字符处分叉，CPU 与 `--compute auto` 的回复完全一致。该平台上常驻 Vulkan 的 8 个 logit 行与 llama.cpp 参考逐 token 一致，而 CPU 路径在 raw 的第三个 token 上与参考分叉（两个候选只差 0.07 logit）⇒ 这是已知的平台差异，同一条 prompt 在 CPU 与设备路径上可能给出不同的后半句（TODO-131）。该平台的完整口径见[实测记录](../../tools/oracle/minicpm5_moe/validation.md#nvidia-machine-on-aarch64)。

预填充时，多个 token 选中同一专家，可以成对计算并复用权重。逐 token 解码时，每层选出的 16 个专家互不相同。按官方 Q4_K_M 的张量大小计算，每生成一个 token 约需读取 1.57 GB 权重，实际内存流量取决于缓存。因此即使每步只提交一次，短请求的 GPU 吞吐也可能低于 CPU。比较后端时建议使用[同一套 HTTP 测速命令](../../tools/oracle/minicpm5_moe/README.md#performance-reproduction)，分别看首次请求、后续请求和解码速度。

在 Apple 集成 GPU 上，若权重和会话缓冲的估算总量超过设备堆的 60%，首次加载会打印 `expert_window=true`。此时注意力、KV、路由和专家计算都在 GPU 上。每个 MoE 层需要读回所选专家 ID，主机将去重后的专家权重复制到可复用的单层缓冲区。这会增加提交和传输次数，避免一次常驻过多权重。

在支持 `VK_EXT_external_memory_host` 的 Apple 集成 GPU 上，常驻图会直接读取单文件 GGUF 中满足对齐条件的大张量。小张量和不支持映射的权重沿用复制路径。设置 `RMI_MINICPM5_MAPPED_WEIGHTS=0` 可关闭直接映射。跟踪日志中的 `mapped_bytes` 表示导入的文件映射大小，`static_upload_bytes` 只统计复制量。首次访问文件页仍会产生读盘开销，比较首请求延迟时应包含整个请求。

可用 `RMI_MINICPM5_DEVICE_GRAPH=1` 强制 `--compute vulkan` 使用常驻图，初始化失败会报错。设为 `0` 可对照主机调度的 Vulkan 路径。设 `RMI_COMPUTE_TRACE=1` 可查看权重复用、各阶段后端、提交次数和传输字节数。性能与首请求延迟见[实测记录](../../tools/oracle/minicpm5_moe/validation.md#current-server-performance)。

量化激活、F16 KV 和浮点归约按[数值容差](../../tools/oracle/minicpm5_moe/README.md#what-the-checks-measure)验收。Vulkan 使用设备原生运算。专家分数接近时，舍入误差可能改变入选专家和后续生成。排查差异时可在单独进程设置 `RUST_GPU_TILED=0`，这会同时影响分块投影和路由。请对照[相同输入历史的逐步结果](../../tools/oracle/minicpm5_moe/validation.md#native-activation-checks)。

验收分两档：两侧走**同一套算术**时（同一个文件、同一种 KV、同一条激活路径）逐值比；
走的不是同一套算术时（打包或 BF16 权重会舍入/量化激活，F16 KV 会舍入缓存的
键和值，原生路径用原生激活与 scale 算术而参考路径用 ggml 的 kernel）比**分发等效**
——决策相同、两个分布的距离有界。逐值门禁在第二种情形下没有意义：它量的是格式
和两边的约定，不是实现。[门禁口径](../../tools/oracle/minicpm5_moe/validation.md#gate-policy)
记了两档的判据和按新口径复算的结果；目前只有 IQ1_M 和 IQ1_S 两个导出未过（TODO-130）。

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

以下命令使用 CPU 和 F32 KV 验证 JSON、SSE 及工具结果回传，并保存 HTTP 请求和响应。添加 `--compute vulkan --kv f16` 可验证 Vulkan 和 F16 KV。

```sh
python3 tools/oracle/minicpm5_moe/verify_tools.py "$MODEL" target/minicpm5-tool-check \
    --server target/release-fast/rust-model-server
```
