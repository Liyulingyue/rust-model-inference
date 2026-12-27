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

`input` 必填。`model` 如提供应与 `/v1/models` 返回的名称一致。`seed`、`steps`、`cfg_scale` 和 `max_tokens` 可覆盖启动参数 `--seed`、`--steps`、`--cfg-scale` 和 `--max-tokens` 设置的采样默认值。服务启动时也可以带 `--instruction STYLE`，它成为每个请求的默认风格指令；请求里的 `instruction` 会替换它。每次 HTTP 请求单独提供风格指令、音色参考或续写参数。`--reference`、`--ref-audio` 和 `--ref-text` 只用于单次 CLI 合成（服务端的对应字段是 `reference_audio_base64` 与成对的 `prompt_audio_base64`/`prompt_text`）。`reference_audio_base64` 传独立参考 WAV，`prompt_audio_base64` 和 `prompt_text` 成对传续写音频和转写。音频字段是完整 WAV 文件的标准 Base64，整个 JSON 请求体上限 64 MiB。

默认返回 `audio/wav`，也可用 `response_format: "pcm"` 获取裸 S16LE。`stream: true` 省略格式或指定 `pcm`，按音频块输出，无 WAV 头或 SSE 封装。响应头 `x-audio-sample-rate` 为 `48000`，`x-audio-channels` 为 `1`。非流式 WAV 和 PCM 还返回 `x-audio-seed`，值为生成该音频的种子，包含内部重试时递增过的种子。和官方实现一样，流式解码从空状态开始且不重试。非流式续写使用最多三块历史音频预热解码器，裁去历史部分。因此续写的两种输出开头可能不同。

参数错误返回 400，超出请求体限制返回 413（请求体上限 64 MiB；服务端在收到超限的请求体时回 413 并断开连接，客户端要在上传途中同时读响应才能拿到状态码，直接推超大请求体的库可能先看到连接重置）。服务完成音频解码和请求校验后再占用生成槽。已有请求在生成时，有效的新请求返回 429。首块生成失败返回 500，之后的流式错误会中断响应。客户端断开后工作线程在下一次取消检查时释放生成槽。

## 已知限制

建议使用 BF16。块量化可能明显改变波形。16 块样例在 CPU 上通过数值验收，Auto 和 Vulkan 的潜变量与停止分数超限。48 块样例在三种后端的停点均与官方相差一块。长句的停点随主机与 ISA 变化（Apple M4 与 x86-64 的翻转点不同），换机后要重测，不要照搬别处的块数。F16 导出会把投影矩阵舍入到 F16，但运行时仍用 F32 激活与 F32 KV，CPU 与设备都不再把激活舍入到 F16；CPU 走输入顺序的归约，设备走自己的归约顺序，实测差异（4.44e-05）与 BF16 的 7.35e-05 同量级，都远低于 0.1 的限值。详见[对齐与性能记录](../develop/VOXCPM2.md)。
