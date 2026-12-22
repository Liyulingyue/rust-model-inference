# VoxLock 语音隔离

VoxLock 是 16 kHz 单声道目标说话人隔离模型：用 3 秒声纹样本锁定 caller，移除同一段音频中的其他说话人。仓库直接支持官方 F32 `model.safetensors` 和 ONNX v2 的 fp32、fp16、int8、int8-full 四档权重。

> 状态：`Experimental` / 部分适配。只有 CPU 路径；`--compute auto` 实际使用 CPU，严格 `--compute vulkan` 会明确拒绝。

## CLI

```sh
target/release-fast/rust-model-inference --enhance \
  --model /path/to/VoxLock \
  --audio input-16k-mono.wav \
  --out isolated.wav \
  --threads 4 --compute cpu
```

`--model` 可以是：

- 含 `model.safetensors` 的模型目录，或直接指向 `model.safetensors`；
- 官方 `onnx/v2` 目录（默认选择 fp32 `enroll.onnx` + `chunk.onnx`）；
- 任意一个官方 ONNX 文件。直接传 `chunk_fp16.onnx` 会自动配对 `enroll_fp16.onnx`；传 `chunk_int8.onnx` / `chunk_int8_full.onnx` 会配对 `enroll.onnx`。

也可以创建只含 `enroll.onnx`、`chunk.onnx` 两个符号链接的目录来选择特定档位。

输入必须是 16 kHz 单声道 PCM16 WAV。自动声纹取前 15 秒内最响的 3 秒；不足 3 秒的输入原样返回。该入口不做重采样或立体声下混，非 16 kHz / 非单声道输入会报错。

## HTTP

```sh
target/release-fast/rust-model-server --enhance \
  --model /path/to/VoxLock/onnx/v2/chunk_int8.onnx \
  --host 127.0.0.1 --port 8080 --threads 4 --compute auto

curl --fail -H 'Content-Type: audio/wav' \
  --data-binary @input-16k-mono.wav \
  http://127.0.0.1:8080/v1/audio/enhancements \
  --output isolated.wav
```

路由为 `POST /v1/audio/enhancements`，返回二进制 `audio/wav`。无效媒体或 WAV 返回 400，忙时返回 429，请求体上限 64 MiB。路由不提供流式上传协议。

## 限制

- 没有 VoxLock Vulkan kernel；不能把 `--compute auto` 当作 GPU 加速。
- 仅支持 16 kHz 单声道 PCM16；上游 Python 便利接口的重采样和双声道平均未移植。
- 公共 Rust `Stream` API 支持预注册声纹后的分块推理；自动检测声纹的 `LiveStream` 和实时 HTTP 协议未实现。
- JEV、文本生成、embedding 和 tokenizer 路由不适用。

数值门槛、固定 fixture 和复现命令见 [Oracle 说明](../../tools/oracle/voxlock/README.md) 与 [验证记录](../../tools/oracle/voxlock/validation.md)。
