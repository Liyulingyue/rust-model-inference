# VoxCPM2 语音合成

[OpenBMB/VoxCPM2](https://www.modelscope.cn/models/OpenBMB/VoxCPM2) 的 `voxcpm2` GGUF 同时包含文本分词器、两个因果语言模型、局部音频编码器、流匹配模型和 AudioVAE。Rust 运行时只需这一份 GGUF。语音输出是 48 kHz 单声道 PCM16。模型没有供 JEV、文本生成、转写或说话人打分使用的输出头。

## 准备权重

按 [sources.json](../../tools/oracle/voxcpm2/sources.json) 将同一版本的六个文件放在 `models/VoxCPM2/`。使用 Python、NumPy 和 PyTorch 转换一次。默认选 BF16，它保留发布权重的全部有效位。可用 `--type q4_k` 等格式减小体积，详见[转换说明](../../tools/converter/voxcpm2/README.md)。

```sh
m=models/VoxCPM2
python -m tools.converter.voxcpm2.convert "$m" "$m/VoxCPM2-BF16.gguf" --type bf16
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
```

仅使用 CPU 时可省略 `--features vulkan`。`--compute cpu` 使用 CPU 线程池。`auto` 在设备可用时优先让两个语言模型、局部编码器、DiT 和各投影层常驻 Vulkan。设备不可用时使用 CPU。`vulkan` 要求设备可用且线性投影在设备上执行。若设备无法容纳完整计算图，程序会输出提示并尝试逐组执行投影。

常驻模式下，同一服务的后续请求复用权重和工作区。每个请求独立计算 KV 有效长度，旧请求的 KV 不参与新请求的注意力。注意力、F32 KV、归一化、RoPE 和前馈层都在设备上计算。分词、词嵌入查表、离散量化、流积分与 AudioVAE 仍在 CPU 上执行。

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

## 长句与数值对齐

同一随机种子可以复现初始噪声。每一步都会把生成的音频块送回语言模型，微小的浮点差异可能改变有限标量量化（FSQ）的取值，影响后续音频和停止位置。

- 「你好，欢迎使用语音合成。」在三种后端都生成 16 块（2.56 秒）。CPU 通过全部误差检查。Auto 和 Vulkan 的音频误差在限值内，潜变量相对误差 3.13% 和停止分数最大绝对误差 0.185 仍超限。
- 「清晨，我们沿着河边的小路慢慢走，远处的山和桥都笼罩在薄雾中。」的官方输出为 48 块（7.68 秒）。CPU 生成 47 块，Auto 和 Vulkan 生成 49 块。独立生成的时长不一致，因此没有裁剪音频计算整句误差。
- 逐步输入官方历史音频时，CPU 和 Vulkan 对上述两句的每一步停止判定都与官方一致。最长样例的单块潜变量相对误差均小于 0.003%。此项检查用于定位误差，独立生成的结果仍按原限值报告。

[复现命令](../../tools/oracle/voxcpm2/README.md) · [逐块对照](../../tools/oracle/voxcpm2/validation.md#longer-speech) · [计时与传输数据](../../tools/oracle/voxcpm2/performance.json)

## 性能与部署

在 Apple M4、16 GiB、4 线程下，使用 BF16、种子 123、10 步扩散和输入「你好。」测得以下墙钟时间，单位为秒。所有模式都在第 4 块自然停止，输出时长 0.64 秒。旧版本为 `31c7fb5`。

| 版本与设备 | CLI（含加载） | 服务启动 | 首次 HTTP WAV | 后续 WAV 均值 | 后续流式 PCM 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧版 CPU | 6.226 | 0.533 | 4.747 | 4.415 | 4.572 |
| 当前 CPU | 6.517 | 0.940 | 4.141 | 4.096 | 4.193 |
| 旧版 Auto | 5.893 | 0.315 | 5.536 | 5.127 | 5.118 |
| 当前 Auto | 6.754 | 1.049 | 7.789 | 3.067 | 3.110 |
| 旧版 Vulkan | 7.946 | 1.149 | 8.774 | 7.252 | 7.166 |
| 当前 Vulkan | 9.852 | 6.125 | 4.086 | 3.080 | 3.187 |

每个版本、每种设备分别运行一次 CLI 和一个独立服务，测量时关闭跟踪。服务启动耗时计至健康检查成功，首次 WAV 从发送请求开始计时。随后重复两次 WAV、两次流式 PCM，均计至读完响应。缓存状态和系统负载会影响结果。流式一栏是完整响应耗时。

持续提供语音服务时，Vulkan 可复用常驻权重，短句 WAV 平均耗时较旧版降低约 58%。严格 Vulkan 启动时检查设备并加载计算图，Auto 在首次生成时准备设备。启动开销增加，偶尔生成一句话时，这台机器上的 CPU 路径仍较快。

另开跟踪测量时，严格 Vulkan 的 4 块短句从 2,631 次提交降至 176 次，读回量从 519 MB 降至 4.48 MB。16 块样例从 10,671 次降至 656 次，读回量从 2.08 GB 降至 17.78 MB。BF16 服务首次上传约 4.28 GB 的静态数据，随后 8 个请求没有追加静态上传。含 KV 在内，设备分配量约 4.89 GB，F32 约 9.17 GB。以上使用十进制单位，未计入主机端映射、编解码器和驱动的其他开销。
