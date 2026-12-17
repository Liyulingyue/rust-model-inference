# EdgeIn-Omni-2B

当前为分层交付的第一层，支持 [EdgeInstant/EdgeIn-Omni-2B](https://modelscope.ai/models/EdgeInstant/EdgeIn-Omni-2B) 的 Thinker。输入可以是文本、图片、视频或音频，输出是文本或 JEV 候选分数。原始权重使用 CC BY-NC-SA 4.0，仓库中不分发权重。

## 转换

下载 ModelScope 版本 `927510e582bdaf975425fb592f0262249a60af41` 的完整模型目录。转换器只读取数据，检查配置、模板、分词器及两个 safetensors 的 SHA-256，无须运行模型仓库的 Python 代码。以下命令在仓库根目录执行，Python 环境需安装 NumPy。

```sh
SOURCE=/path/to/EdgeIn-Omni-2B
OUT=/path/to/EdgeIn-Omni-2B-GGUF
python -m tools.converter.edgeinstant.convert "$SOURCE" "$OUT" --format q8_0 q4_k_m
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
```

可选存储格式为 `bf16 f16 f32 q8_0 q4_0 q4_1 q4_k q5_k q6_k q4_k_m`。新增格式时传 `--no-mmproj` 跳过已经生成的投影器。转换器拒绝覆盖已有文件。纯文本部署也可在首次转换时跳过投影器。

- `edgeinstant-<format>.gguf` 含 320 个张量。187 个矩阵采用目标格式，133 个归一化、卷积和递归参数采用 F32。混合 Q4_K_M 的词嵌入、每层 FFN 下投影和全注意力 V 投影共 31 个矩阵采用 Q6_K，其余 156 个采用 Q4_K。
- `edgeinstant-mmproj.gguf` 含 703 个张量。视觉塔和合并器使用 100 个 F16 张量和 198 个 F32 张量。音频塔、投影器和音频边界嵌入共 405 个 F32 张量。图片、视频和音频共用这一份文件。请使用本转换器导出的组合，官方 llama.cpp 导出采用不同的架构和组件布局。

## 使用

```sh
MODEL="$OUT/edgeinstant-q8_0.gguf"
MEDIA="$OUT/edgeinstant-mmproj.gguf"
CLI=target/release/rust-model-inference
"$CLI" --model "$MODEL" --prompt 'What is the capital of France?' --temp 0 --max-tokens 32
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --image red.png --prompt 'What color is the image?' --temp 0 --max-tokens 16 --compute auto
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --audio tone.wav --prompt 'Is there a sound?' --temp 0 --max-tokens 16
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --video red.mp4 --prompt 'What color is the video?' --temp 0 --max-tokens 16
"$CLI" --model "$MODEL" --mmproj "$MEDIA" --image red.png --jev --jev-context 'Choose the dominant color.' --jev-question 'Which color?' --jev-option Red --jev-option Green --jev-output json
target/release/rust-model-server --model "$MODEL" --mmproj "$MEDIA" --host 127.0.0.1 --port 8080 --compute auto
```

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"stream":true}'
```

| HTTP 入口 | 请求内容 |
|---|---|
| `/v1/chat/completions` | 文本用 `messages`。最后一条用户消息的 `content` 也可以是按顺序排列的 `image_url` 和 `text` 数组。对应 CLI 的单图问题在文本前加一个换行。 |
| `/v1/audio/chat`、`/v1/video/chat` | `prompt` 加 `audio` 或 `video`，附件值为文件原始字节的 Base64。生成接口均支持 `stream`、`temperature` 和 `max_tokens`。 |
| `/v1/jev/score`、`/v1/jev/image`、`/v1/jev/audio`、`/v1/jev/video` | `context` 和 `questions`，每题提供 `text` 与 `options`。有附件时分别用 `image_url`、`audio` 或 `video`。分组路由见[复现说明](../../tools/oracle/edgeinstant/README.md)。 |

## 推理契约

- 语言模型为 24 层、宽度 2048 的 Qwen3.5 混合解码器，每四层有一层全注意力，其余为 Gated DeltaNet。16 个线性注意力键头对应 16 个值头，输出与词嵌入绑定，无 MTP。转换器只借用现有 dense Qwen3.5 的名称和形状表，单独处理本模型的归一化偏移、负指数衰减与时间维切片。
- 使用内嵌模板和 BPE，默认关闭思考。纯文本与音频沿普通位置递增，图像和视频帧对使用空间 M-RoPE。位置维度分配为 `[11, 11, 10, 0]`。先展开占位符再检查输出余量。上限为配置的上下文与 262144 二者中的较小值。每个请求最多 2048 个视觉 token。
- 视频需 PATH 上的 FFmpeg 和 FFprobe。按实际显示时间戳每秒采样两帧，等距时选较早帧。时间戳按帧对取均值，末尾单帧复制。每帧目标像素上限为 65536，应用侧最多采样 768 帧。视频仅提供画面，不自动提取音轨。
- 使用 16 kHz 单声道音频，最长 600 秒，还受上下文预算约束。Whisper 对数梅尔谱逐秒更新累计峰值，三次步幅为 2 的卷积每 100 帧重新分块，双向注意力每 104 行独立计算，随后投影到 2048 维。音频特征替换填充行，起止标记叠加学习到的嵌入。
- `--compute cpu|auto|vulkan` 复用混合解码器和共享算子的分发。严格 Vulkan 需要硬件设备和 Vulkan 构建。解码器在设备上执行，采样、媒体解码和梅尔谱等保留在 CPU，音频 Linear 可卸载。新请求会重建混合会话，设备权重上传和回读开销可观。只支持 F32 KV，存储格式不代表激活、累加或 KV 精度。
- [实测结果](../../tools/oracle/edgeinstant/validation.md)分开列出输入、生成、JEV、后端与性能。定长样例不能证明识别率、长上下文稳定性或综合问答质量。

## 后续层次

第一层只接入官方 `EdgeInstantForConditionalGeneration` 接口。第一层的定长验证覆盖十种格式、三种计算模式、四种输入和五个入口，共 600 项。长音频及变帧率实拍视频仍待验证。F16 KV 需要共享 HybridSession 支持相应缓存布局并验证跨步误差。

第二层需要扩展混合会话，向语音端提供指定层的回复隐藏行，并接入 `model-duplex.safetensors` 的 Talker、残差码本预测、流式 codec 和波形输出。第三层依赖第二层，接入实时声学状态、`decision.safetensors` 的决策头、打断与续播策略。后两层须分别补齐权重转换、CPU 与设备路径、CLI 和服务入口及官方运行时对齐。当前不支持语音输出、实时双工或 F16 KV。

## 运行时间

Apple M4，16 GiB，四线程，单请求，Q8_0，贪心生成最多三步。单位为秒。Rust 从本机 HTTP 请求发起计到 JSON 返回，含预处理和本次会话初始化，不含服务启动。官方 PyTorch CPU 在预处理和权重替换完成后计时。Auto 在此机选择 Vulkan。每项取一次实测，期间有其他验证任务并行，结果仅作复现参考。GPU 会话需要上传权重，音频投影频繁同步，短输入的运行时间较易受设备和缓存状态影响。

| 输入 | 输入 token 数 | 解码步数 | CPU | Auto | Vulkan | 官方 CPU |
|---|---:|---:|---:|---:|---:|---:|
| text | 19 | 3 | 5.3639 | 6.3939 | 1.7909 | 6.2649 |
| image | 85 | 3 | 8.2247 | 10.4621 | 5.8922 | 9.6907 |
| audio | 24 | 2 | 5.1945 | 7.4303 | 3.6985 | 9.4416 |
| video | 43 | 3 | 1.4866 | 4.3996 | 2.505 | 5.889 |
