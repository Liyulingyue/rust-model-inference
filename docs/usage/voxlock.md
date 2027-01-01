# VoxLock 语音隔离

VoxLock 是 16 kHz 单声道目标说话人隔离模型：用 3 秒声纹样本锁定 caller，移除同一段音频中的其他说话人。仓库直接支持官方 F32 `model.safetensors` 和 ONNX v2 的 fp32、fp16、int8、int8-full 四档权重。

> 状态：`Experimental` / 部分适配。支持 CPU 和混合 Vulkan 执行：Vulkan 负责 cross-attention、separator（6 层 band LSTM / band-comm LSTM、投影、归一化、残差）和 masker，CPU 负责 enrollment、STFT/TFMap、band 输入投影、最终 mask 应用和 ISTFT。使用 `--features vulkan` 构建时，`--compute auto` 会自动选择 Vulkan；设备不满足要求时回退 CPU 并打印原因，严格 `--compute vulkan` 在构建或设备不可用时明确报错。

## 构建

CPU-only 构建（默认，无 Vulkan 依赖）：

```sh
cargo build --locked --profile release-fast \
  --bin rust-model-inference --bin rust-model-server
```

启用 Vulkan 路径：

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
```

默认构建不包含 Vulkan 代码；此时严格 `--compute vulkan` 会返回 “requires a build with --features vulkan”，`--compute auto` 使用 CPU。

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

整段调用最多接受 10 分钟（600 秒）音频，超出会报 `VoxLock input must be at most 600 s`。CPU 路径慢于实时，长音频会长时间占住服务器的 enhancement 槽位；更长的音频请使用公共 Rust `Stream` API 分块推理（该接口没有时长上限）。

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

路由为 `POST /v1/audio/enhancements`，返回二进制 `audio/wav`。无效媒体或 WAV、超过 10 分钟的输入返回 400，忙时返回 429，请求体上限 64 MiB。模型或运行时故障（例如权重损坏导致输出非有限值）返回 500，不再算作客户端错误。路由不提供流式上传协议。

## 限制

- Vulkan 是混合路径：enrollment、STFT/TFMap、band 输入投影、mask 应用和 ISTFT 仍在 CPU。GPU LSTM 权重以 FP16 存储、FP32 累加，精度门槛按有损计算校验，不要求逐位一致。
- 默认构建没有 Vulkan 路径；需要 GPU 加速时必须加 `--features vulkan`。Vulkan 初始化要求设备支持至少 256 个工作组调用，宽 tile 需要至少 20 KiB workgroup shared memory。
- 仅支持 16 kHz 单声道 PCM16；上游 Python 便利接口的重采样和双声道平均未移植。
- 整段调用上限 10 分钟（600 秒）；公共 Rust `Stream` API 支持预注册声纹后的分块推理，没有时长上限。自动检测声纹的 `LiveStream` 和实时 HTTP 协议未实现。
- CPU 路径在 aarch64 上有 NEON 打包 GEMM，在 x86_64 上只有标量实现，吞吐差距约 6×；x86 上线程数超过 8 反而变慢（并行效率下降）。x86 服务器请用 `--threads 8` 或直接用 Vulkan 后端。
- JEV、文本生成、embedding 和 tokenizer 路由不适用。

## 性能

同机 Apple M4（10 逻辑 CPU），HTTP 热请求中位数，不含模型加载；Rust 数字包含 HTTP 请求与 WAV 编解码，PyTorch 为官方 wrapper 的 `extract_speech_from_pcm`，不含模型加载。单位为秒：

| 路径 | 3 秒 | 9 秒 |
|---|---:|---:|
| PyTorch CPU4（原版） | `0.595` | `1.640` |
| PyTorch CPU8（原版） | `0.707` | `1.843` |
| PyTorch MPS（原版） | `0.213` | `0.601` |
| Rust CPU4 | `0.545` | `1.614` |
| Rust CPU8 | `0.448` | `1.321` |
| Rust Vulkan | `0.153` | `0.447` |

相对原版：Rust CPU4 对 PyTorch CPU4 为 `1.09×` / `1.02×`；Rust CPU8 对 PyTorch CPU8 为 `1.58×` / `1.40×`；Rust Vulkan 对 PyTorch MPS 为 `1.39×` / `1.35×`。冷请求（切换输入）中位数为 CPU4 `0.571 / 1.639 s`、CPU8 `0.468 / 1.336 s`、Vulkan `0.179 / 0.467 s`。完整原始数据见 `tools/oracle/voxlock/performance.json`。

上表是 aarch64（M4）数据。x86_64（AVX-512 主机，48 逻辑 CPU）实测，模型预载后的 HTTP 热请求：CPU 3 秒音频约 `17.6–18.5 s`，Vulkan 约 `0.16–0.25 s`；10 秒音频 CPU 约 `60.9–61.6 s`，Vulkan 约 `0.51–0.60 s`。即 CPU 路径在 x86 上比 M4 慢约 6×（标量 GEMM，且 8 线程以上扩展性下降），而 Vulkan 路径与主机无关（3 秒音频 M4 `0.153 s`、本机 Ada Lovelace 架构机器 `0.16 s`）。x86 复现记录见 [验证记录](../../tools/oracle/voxlock/validation.md)。

数值门槛、固定 fixture 和复现命令见 [Oracle 说明](../../tools/oracle/voxlock/README.md) 与 [验证记录](../../tools/oracle/voxlock/validation.md)。
