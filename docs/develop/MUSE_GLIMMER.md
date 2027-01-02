# Muse Glimmer 1.5 30B

使用 `general.architecture=muse-glimmer` 的文本 GGUF。图像和视频还需要配套的 `clip.vision.projector_type=muse-glimmer-1.5` 投影器。架构、权重来源和实测范围见[验证记录](../../tools/oracle/muse_glimmer/validation.md)。

当前为实验性支持。Q4_K_M 可用 ggml-org 的 Q8_0 mmproj。Meta INT4-Q4_K 选同一发布目录的 INT4 mmproj。两种版本的量化 logits 与参考的差异都超出门槛，但差异落在参考自身的重排敏感度之内：逐层喂同一输入时最终 logits 的相对 L2 是 1e-8 量级，逐层口径见验证记录。原始 BF16 safetensors 的转换入口是 [convert.sh](../../tools/converter/muse_glimmer/convert.sh)。

```sh
model=models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-Q4_K_M.gguf
mmproj=models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf

rust-model-inference --model "$model" --compute cpu --temp 0 --no-thinking \
  --prompt 'What is 84 * 3 / 2?' --max-tokens 128
rust-model-inference --model "$model" --mmproj "$mmproj" --image photo.png \
  --prompt 'Describe the image.' --temp 0 --no-thinking --max-tokens 128
rust-model-inference --model "$model" --mmproj "$mmproj" --video clip.mp4 \
  --prompt 'Describe the video.' --temp 0 --no-thinking --max-tokens 128
rust-model-server --model "$model" --mmproj "$mmproj" --compute cpu \
  --host 127.0.0.1 --port 8080
```

- HTTP 文本和图像使用 `/v1/chat/completions`，图像以 `image_url` 数据 URI 随消息发送。设置 `stream: true` 可接收 SSE。
- 视频使用 `/v1/video/chat` 的 `video` 字段，传入本地视频的 Base64。CLI 和 HTTP 使用 FFmpeg 解码至 RGB，模型按 2 FPS 上限采帧、两帧一组。视频 JSON 和 SSE 均接受 `enable_thinking: false` 来选择 `low`。
- 文本候选评分使用 `--jev` 或 `/v1/jev/score`。附图使用 `--image` 或 `/v1/jev/image`，附视频使用 `--video` 或 `/v1/jev/video`。分组请求分别走 `/v1/jev/grouped`、`/v1/jev/image_grouped`、`/v1/jev/video_grouped`。
- `--thinking` 使用模型的 `xhigh` 推理强度，`--no-thinking` 映射为 `low`。省略时使用模型模板的默认值。
- 推理和最终回答共用生成预算。短预算可能只生成自述推理，CLI 和 HTTP 的可见回答为空。HTTP 可检查 `finish_reason` 和 `completion_tokens`。
- `--kv-cache f32` 和 `f16` 均可选。Vulkan 使用设备矩阵投影，注意力、归一化和 KV 状态在主机执行。Auto 根据投影和设备能力选择后端。
- 本适配使用主模型的逐 token 解码。DFlash-2 是独立权重，主模型运行无需该组件。

在同一台 Apple M3 Max 上用 Q4_K_M、8 线程、6 个输入 token 和 8 个输出 token 测得的单次耗时为 llama.cpp CPU 4.35 秒、Rust CPU 14.11 秒、Auto 26.92 秒、严格 Vulkan 38.51 秒。Rust 的设备路径包含首次上传约 17.8 GB 权重和逐层主机往返。详见[同机记录](../../tools/oracle/muse_glimmer/performance.json)。
