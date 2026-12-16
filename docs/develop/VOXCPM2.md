# VoxCPM2 语音合成

[OpenBMB/VoxCPM2](https://www.modelscope.cn/models/OpenBMB/VoxCPM2) 的 `voxcpm2` GGUF 同时包含文本分词器、两个因果语言模型、局部音频编码器、流匹配模型和 AudioVAE。Rust 运行时只需这一份 GGUF。语音输出是 48 kHz 单声道 PCM16。模型没有供 JEV、文本生成、转写或说话人打分使用的输出头。

## 准备权重

按 [sources.json](../../tools/oracle/voxcpm2/sources.json) 将同一版本的六个文件放在 `models/VoxCPM2/`。使用 Python、NumPy 和 PyTorch 转换一次。默认选 BF16，它保留发布权重的全部有效位。可用 `--type q4_k` 等格式减小体积，详见[转换说明](../../tools/converter/voxcpm2/README.md)。

```sh
m=models/VoxCPM2
python -m tools.converter.voxcpm2.convert "$m" "$m/VoxCPM2-BF16.gguf" --type bf16
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
```

仅使用 CPU 时可省略 `--features vulkan`。`--compute cpu` 使用 CPU 线程池，`auto` 按投影形状选择计算设备，无可用设备时回退到 CPU。`vulkan` 要求设备可用，所有线性投影都交给 Vulkan。词嵌入查询、注意力、KV、归一化、流积分和 AudioVAE 在 CPU 上执行。激活与 KV 使用 F32，权重存储格式不会改变这一点。

## 命令行

```sh
cli=target/release/rust-model-inference
model=models/VoxCPM2/VoxCPM2-BF16.gguf
"$cli" --tts --model "$model" --compute cpu --threads 4 \
  --prompt '你好。' --seed 123 --out hello.wav

"$cli" --tts --model "$model" --compute auto --prompt '明天见。' \
  --instruction '语调轻快' --reference speaker.wav --out greeting.wav

printf '%s' '欢迎回来。' | "$cli" --tts --model "$model" --input - \
  --ref-audio prefix.wav --ref-text '早上好，' --out continuation.wav
```

- `--prompt` 和 `--input` 二选一。`--input` 接受 UTF-8 文本文件或 `-` 表示标准输入。目标文本与提示转写各限 16,384 字节。已有输出文件需要显式指定 `--overwrite`。
- `--reference` 是独立的音色参考，单独提供 `--ref-audio` 也具有此含义。`--ref-audio` 与 `--ref-text` 成对提供时是续写前缀，可以额外传入独立参考 `--reference`。转写和目标文本直接拼接，请保留所需的空格或标点。输出只包含新生成的部分。
- `--instruction` 会以半角括号包裹后置于目标文本前。允许与独立参考一起使用。续写时不要提供此参数。
- 每段输入音频最长 30 秒，使用单声道或双声道 PCM16 WAV。优先用 16 kHz。支持的其他采样率为 8、11.025、22.05、24、32、44.1、48、88.2、96、176.4、192 kHz。双声道取平均，再用仓库的 Kaiser 重采样器转至 16 kHz。官方使用的重采样滤波器不同，端到端数值验收使用 16 kHz 输入。
- `--seed` 接受无符号 32 位整数，省略时随机选取。`--steps` 为 1 至 100，默认 10。首个 Euler 步按 CFG-Zero* 跳过网络计算，合成时应保留足够的步数。`--cfg-scale` 为 0.1 至 10，默认 2。`--threads` 可设为 1 至 256。
- `--max-tokens` 以**音频块**计数，范围 1 至 4096，默认 4096。每块包含 4 个 64 维潜变量帧，解码出 7,680 个采样点，时长 160 ms。实际预算还受目标 token 数量的 6 倍加 10 限制，前缀和生成过程必须能放入 8,192 个位置。第 4 块起可以由停止头结束。非流式生成达到目标 token 数的 6 倍时会递增种子重试，最多尝试 3 次，CLI 打印最终种子。

## HTTP

```sh
target/release/rust-model-server --model models/VoxCPM2/VoxCPM2-BF16.gguf \
  --tts --compute auto --threads 4 --host 127.0.0.1 --port 8080
```

在另一个终端发请求。

```sh
url=http://127.0.0.1:8080/v1/audio/speech
curl --fail-with-body -sS "$url" -H 'Content-Type: application/json' \
  -d '{"input":"你好。","seed":123,"response_format":"wav"}' -o hello-http.wav

curl --fail-with-body -sSN "$url" -H 'Content-Type: application/json' \
  -d '{"input":"你好。","instruction":"轻声","seed":123,"stream":true}' -o hello.pcm
```

`input` 必填。`model` 如提供应与 `/v1/models` 返回的名称一致。`seed`、`steps`、`cfg_scale` 和 `max_tokens` 覆盖启动时的默认值。`instruction` 和 CLI 的约束相同。`reference_audio_base64` 传独立参考 WAV，`prompt_audio_base64` 和 `prompt_text` 成对传续写音频和转写。音频字段是完整 WAV 文件的标准 Base64，整个 JSON 请求体上限 64 MiB。

默认返回 `audio/wav`，也可用 `response_format: "pcm"` 获取裸 S16LE。`stream: true` 省略格式或指定 `pcm`，按音频块输出，无 WAV 头或 SSE 封装。响应头 `x-audio-sample-rate` 为 `48000`，`x-audio-channels` 为 `1`。和官方实现一样，流式解码从空状态开始且不重试。非流式续写使用最多三块历史音频预热解码器，裁去历史部分。因此续写的两种输出开头可能不同。

参数错误返回 400，超出请求体限制返回 413。生成期间服务一次接受一个请求，忙时返回 429。首块生成失败返回 500，之后的流式错误会中断响应。客户端断开后工作线程在下一次取消检查时释放生成槽。

## 验证与性能

同一随机种子可以复现初始噪声。后续生成会把上一块音频作为输入，舍入差异可能改变离散量化值，并在后续音频块中放大。在额外的 16 块中文样例中，停止位置一致，波形误差在阈值内，独立生成的潜变量与停止分数超过短样例的误差上限。逐块提供相同历史时，两个指标均通过。详见[逐块对照](../../tools/oracle/voxcpm2/validation.md#default-parameter-greeting)。

[复现命令](../../tools/oracle/voxcpm2/README.md) · [数值结果](../../tools/oracle/voxcpm2/validation.md) · [同机计时](../../tools/oracle/voxcpm2/performance.json)

在 Apple M4、16 GiB、4 线程下，使用 BF16、种子 123、10 步扩散和输入「你好。」测得以下单次墙钟时间，单位为秒。所有模式都在第 4 块自然停止，输出时长 0.64 秒。

| 路径 | CLI（含加载） | HTTP WAV | HTTP 裸 PCM | HTTP 流式 PCM |
| --- | ---: | ---: | ---: | ---: |
| CPU | 12.792 | 5.431 | 5.248 | 5.392 |
| Auto | 8.015 | 7.278 | 6.933 | 6.886 |
| Vulkan | 11.966 | 24.078 | 25.133 | 22.342 |

同机官方 PyTorch 使用原始 BF16 权重和 F32 计算，模型加载后非流式与流式分别耗时 11.869 秒和 12.589 秒。Rust 的 HTTP 测量从发送请求到读完响应。CLI 含启动、加载、写文件与跟踪。缓存状态和系统负载会影响这些单次观测。

这个短句的严格 Vulkan 路径执行了 2,630 组线性运算，CLI 记录 2,631 次设备提交，静态上传 4,278,723,648 字节，读回 518,912,160 字节。每个请求独立构建设备执行器，投影之间的注意力、归一化等操作和 AudioVAE 留在 CPU 上。这些传输与调度开销会影响短句延迟。该主机上可优先使用 CPU 提供短句服务。
