# LuceLoop 26B Fast（`inkling2_loop` / `inkling2`）用法

Inkling 2 的 loop 架构（6 层前导 + 12 层核心 × 3 轮 + 6 层收尾，共 48 个
visit）。文本生成、HTTP/SSE、HTTP 工具调用、JEV 单项与分组都已接入；DSpark
投机解码用发布的 sidecar。

> 权重：[ModelScope](https://modelscope.cn/models/Lucebox/Inkling-2-Mini-Fast-GGUF)
> 的 `IQ4_NL`、`IQ4_NL-16GB`、`UD-Q8_K_XL`（BF16/NVFP4 混合）。
>
> 数值证据与已知缺口见 [对齐与实测](../../tools/oracle/inkling2/validation.md)；
> 模型清单见 [MODEL_LIST](../MODEL_LIST.md)。

## 1. CLI

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --prompt "The capital of France is" --max-tokens 64 --temp 0
```

| 选项 | 含义 |
|---|---|
| `--prompt` | 走提示模式；不传则进交互模式 |
| `--max-tokens N` | 生成上限 |
| `--temp` | 采样温度；`0` 是 greedy（默认按模型取 `1.0`） |
| `--thinking` / `--no-thinking` | 是否开思考段；默认开 |
| `--kv-cache f16\|f32` | KV 精度，默认 F16 |
| `--compute cpu\|auto\|vulkan` | 设备路径，默认 CPU |
| `--threads N` | 线程数，默认 `min(available_parallelism, 8)` |

**Vulkan 只加速输出投影**（LM head），48 个 visit 的注意力、短卷积和专家投影
仍在 CPU 上跑——`inkling2_loop` 的执行设备记录见
[对齐与实测](../../tools/oracle/inkling2/validation.md)。

## 2. HTTP

```bash
cargo run --release --bin rust-model-server -- \
  --model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --host 127.0.0.1 --port 8080
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"LuceLoop-26B-Fast-IQ4_NL",
       "messages":[{"role":"user","content":"The capital of France is"}],
       "max_tokens":64,"temperature":0}'
```

`/v1/chat/completions` 支持 `stream: true`（SSE）与 OpenAI 风格的 `tools`。

## 3. 工具调用

GGUF 内嵌的 chat template 就是官方模板（逐字节等于 Thinking Machines 发布的
`chat_template.jinja`），模板本身已经声明工具、并把助手的调用写成
`<|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>`。
运行时的语法扫描器在 token 层识别它（控制 token 解码器不渲染），再转成协议的
`tool_calls` 事件。

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"LuceLoop-26B-Fast-IQ4_NL",
       "messages":[{"role":"user","content":"北京今天天气怎么样？"}],
       "tools":[{"type":"function","function":{"name":"get_weather",
         "description":"查询天气",
         "parameters":{"type":"object","properties":{"city":{"type":"string"}},
                       "required":["city"]}}}],
       "max_tokens":160,"temperature":0}'
```

返回 `tool_calls`（`get_weather` / `{"city":"北京"}`）与
`finish_reason: "tool_calls"`；把工具结果作为 `role: "tool"` 的消息发回去即可
继续对话。SSE 下调用以 `tool_calls` 分片到达。

> **注意**：`max_tokens` 用尽时，如果模型正处在一段工具调用中间，请求会以
> 「tool call was truncated」报错而不是返回半个调用——调大 `max_tokens` 即可。

## 4. DSpark 投机解码

发布的 `mtp.safetensors` 是这个目标的 DSpark 草稿。仓库的转换器把它导出成
上游 llama.cpp 同布局的 `dflash` GGUF（仓库的 loader 与
`llama-server --spec-type draft-dspark` 读同一个文件）：

```bash
python3 tools/converter/inkling2_dspark/convert_inkling2_dspark.py \
  --mtp models/Inkling-2-Mini-Fast-GGUF/mtp.safetensors \
  --target models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --config /path/to/config.json \
  --out models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-DSpark.gguf
```

`--config` 是原始 checkpoint 的 `config.json`，转换器只读它的 `mtp_config`
块。导出细节见 [转换器说明](../../tools/converter/inkling2_dspark/README.md)。

然后：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --dspark-model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-DSpark.gguf \
  --prompt "The capital of France is" --max-tokens 64 --temp 0
```

服务端同一条路：`--serve --dspark-model <sidecar.gguf>`。

| 约束 | 说明 |
|---|---|
| 只支持 greedy | `--temp` 必须为 0，否则请求时报错 |
| 纯文本 prompt | 带图请求报错（图像行的 prompt 是投影后的 embedding） |
| 每轮草稿数 | 由 sidecar 的 `block_size` 决定（8 → 每轮 7 个草稿），不是 `--mtp-draft` |
| 设备路径 | 允许：inkling2 的 visit 始终在 CPU 上，只有 LM head 走设备 |

> **注意**：inkling2 的前向目前**逐 token 执行**（loop 的短卷积状态与 per-visit
> 缓存是顺序依赖的），所以投机批次**没有吞吐收益**——它省的是目标的前向次数，
> 不是墙钟时间。批量前向（把一整批 token 放进一张图）是另一件事。

被接受的草稿逐 token 与目标一致，被拒的草稿按 visit 回滚 KV 与短卷积状态。
CPU 上使用 `IQ4_NL` 和转换后的 sidecar 实测，投机解码的 greedy token ID
与普通解码一致。见 [DSpark 回归记录](../../tools/oracle/inkling2/validation.md#rejection-across-a-wrapped-kv-cache)。

投机解码的整体说明（MTP / DSpark / n-gram 三条轴）见
[投机解码用法](spec-decoding.md)。

## 5. 已知缺口

* **CPU 固定回放仍有超差。** Apple M3 Max 默认路径的短回放有 69/108 步通过相对 L2 ≤ 2%
  和 KL ≤ 0.01 的门槛，106/108 个 greedy ID 一致。1,281-token 滑窗回放 0/2 步通过数值
  门槛，1/2 个 greedy ID 一致。[对齐与实测](../../tools/oracle/inkling2/validation.md#projection-and-attention-follow-up)
* **Vulkan 输出投影。** 设备执行 LM head，48 个 visit 在 CPU 上运行。
* **DSpark 无吞吐收益**：见 §4。
