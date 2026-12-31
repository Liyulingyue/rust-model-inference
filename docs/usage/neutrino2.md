# Neutrino-2（`inkling2_loop`）用法

[Fermion Research Neutrino-2](https://modelscope.cn/models/FermionResearch/Neutrino-2)
是基于 Thinking Machines Inkling-2-Mini 的 26.4B 文本模型。官方发布的是
4.84 GB 的 `FV51MAC1` 压缩容器（`neutrino-2-mac.weights`），本仓库的
`tools/converter/neutrino2` 把它解码成标准 `inkling2_loop` GGUF，复用已有的
Inkling 2 加载器、CPU/Vulkan 输出投影、CLI、HTTP/SSE、工具调用和 JEV。

> 权重：[ModelScope](https://modelscope.cn/models/FermionResearch/Neutrino-2)
> revision `86a875cbd340c91098e2fe1875b0719be78b7fbc`。许可证为
> **Fermion Community License 1.1**：个人非商业、研究教育，以及收入与融资均低于
> 100 万美元的组织可免费使用；其他商业使用需要 Fermion 授权。完整条款见发布目录的
> `LICENSE.md`。
>
> 数值证据、覆盖矩阵与未验证项见
> [对齐与实测](../../tools/oracle/neutrino2/validation.md)；模型清单见
> [MODEL_LIST](../MODEL_LIST.md)。

## 1. 转换

模型目录需要包含 `neutrino-2-mac.weights`、`tokenizer.json`、`chat_template.jinja`
和 `config.json`：

```bash
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-F16.gguf --format f16
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q8_0.gguf --format q8_0
python -m tools.converter.neutrino2.convert \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q4_K.gguf --format q4_k
python -m tools.converter.neutrino2.verify \
  /path/to/Neutrino-2 /path/to/Neutrino-2-Q8_0.gguf
```

支持 `f32`、`f16`、`bf16`、`q8_0`、`q4_k`。`q4_k` 对宽度不是 256 倍数的
1,152 宽专家 down 投影回退 Q8_0，并把 `ffn_gate_inp` 路由矩阵保持 Q8_0；小向量、
bias、clip、相对位置表和 loop 控制器始终是 F32。转换器流式写入临时文件并在完成后
原子改名，校验器会重新读取原始容器，逐项核对 704 个张量与全部 metadata。

## 2. CLI

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Neutrino-2/Neutrino-2-Q8_0.gguf \
  --prompt "The capital of France is" --max-tokens 64 --temp 0
```

| 选项 | 含义 |
|---|---|
| `--prompt` | 走提示模式；不传则进交互模式 |
| `--max-tokens N` | 生成上限 |
| `--temp` | 采样温度；`0` 是 greedy（CLI 默认 0.6） |
| `--thinking` / `--no-thinking` | 是否开思考段；默认开，Neutrino 模板的默认 effort 是 `medium`（0.45） |
| `--kv-cache f16\|f32` | KV 精度；默认 F16 |
| `--compute cpu\|auto\|vulkan` | 设备路径，默认 CPU |
| `--threads N` | 线程数，默认 `min(available_parallelism, 8)` |
| `--max-context N` | 上下文容量上限，默认 8192；模型上限 131,072 |

**Vulkan 只加速输出投影（LM head）**：48 个 visit 的注意力、短卷积和专家投影
仍在 CPU 上执行；`--compute vulkan` 会打印 `backend=partial` 提示。设备路径与
数值证据见[对齐与实测](../../tools/oracle/neutrino2/validation.md)。

## 3. HTTP 与 SSE

```bash
cargo run --release --bin rust-model-server -- \
  --model models/Neutrino-2/Neutrino-2-Q8_0.gguf \
  --host 127.0.0.1 --port 8080
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Neutrino-2-Q8_0",
       "messages":[{"role":"user","content":"The capital of France is"}],
       "max_tokens":64,"temperature":0,"enable_thinking":false}'
```

`/v1/chat/completions` 支持 `stream: true`（SSE）、`tools` 与
`tool_choice`。超过 `--max-context` 的请求返回 HTTP 400。

## 4. 工具调用

GGUF 内嵌的 chat template 与官方 `chat_template.jinja` 逐字节一致。模板声明
工具，并把助手的调用渲染成
`<|message_model|>{name}<|content_invoke_tool_json|>{json}<|end_message|>`；
运行时的语法扫描器把控制 token 转成 OpenAI 风格的 `tool_calls`，支持 JSON、
SSE 以及工具结果回传。关闭思考并带工具时，prompt 会停在
`<|message_model|>`，允许模型先选择调用工具，这与官方 `NeutrinoTokenizer`
的行为一致。

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Neutrino-2-Q8_0",
       "messages":[{"role":"user","content":"北京今天天气怎么样？"}],
       "tools":[{"type":"function","function":{"name":"get_weather",
         "description":"查询天气",
         "parameters":{"type":"object","properties":{"city":{"type":"string"}},
                       "required":["city"]}}}],
       "tool_choice":"required",
       "max_tokens":160,"temperature":0,"enable_thinking":false}'
```

## 5. JEV

Neutrino-2 是纯文本生成模型，JEV 单项与分组都复用 Inkling 2 的 scorer：

```bash
rust-model-inference --model models/Neutrino-2/Neutrino-2-Q8_0.gguf \
  --jev --jev-context "The sky is blue." \
  --jev-question "What color is the sky?" \
  --jev-option Blue --jev-option Red --jev-output json
```

HTTP 对应 `POST /v1/jev/score` 与 `POST /v1/jev/grouped`，CLI 与 HTTP 使用同一套
prompt 与 logits 计算。

## 6. 已知缺口

* **Vulkan 只覆盖输出投影。** 其余模型层仍在 CPU；严格 Vulkan 允许这条部分设备
  路径并给出提示。
* **F32/BF16 未在本机实测。** F32 需要约 104.28 GB 张量数据、BF16/F16 需要约
  52.20 GB，而 16 GiB 内存的验证机放不下 F32；转换器支持这些导出，详见验证记录。
* **长上下文未验证。** 固定对齐样例是 5-token prompt 加 6 步 greedy；131,072
  上下文的实际质量与性能未测。
* **投机解码 head 不在范围内。** 官方单独的 `Neutrino-2-Draft` 没有适配。
* **EOS。** `config.json` 的 EOS 是 200006
  （`<|content_model_end_sampling|>`）；官方 Python 还列了 200011，但该 revision
  的 `tokenizer.json` 中它是 `<|unused_200011|>`，GGUF 只存 200006。
