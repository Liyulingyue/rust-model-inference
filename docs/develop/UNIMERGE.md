# UniMerge-Qwen3.5

[inclusionAI 的 Uni-merge 集合](https://modelscope.cn/collections/inclusionAI/Uni-merge)包含六个独立检查点。每个检查点包含 Qwen3.5 文本主干、一个 MTP 层和一个视觉编码器。转换器将主干与视觉权重分别导出为 `qwen35` 和 `clip` GGUF。

| 型号 | 文本宽度 | 主干层数 | 视觉层数 × 宽度 | 默认思考 |
| --- | ---: | ---: | ---: | --- |
| [2B DomainMix](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-2B-DomainMix-16in1) / [2B General](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-2B-General-10in1) | 2048 | 24 | 24 × 1024 | 关 |
| [4B DomainMix](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-4B-DomainMix-16in1) / [4B General](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-4B-General-10in1) | 2560 | 32 | 24 × 1024 | 开 |
| [9B DomainMix](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-9B-DomainMix-16in1) / [9B General](https://modelscope.cn/models/inclusionAI/UniMerge-Qwen3.5-9B-General-10in1) | 4096 | 32 | 27 × 1152 | 开 |

运行时用 `general.architecture=qwen35` 和上表六个检查点的完整 `general.name` 识别 UniMerge。请保留转换器写入的元数据，解码器与视觉投影器的 `general.name` 必须相同。可以重命名磁盘文件。改写 GGUF 内部的模型名会使解码器按普通 Qwen3.5 加载，失去 UniMerge 的思考默认值、视频支持和配对校验。投影器只支持最终投影，启用 DeepStack 中间层输出的配置会在加载前报错。

## 从官方权重转换

先按 [Oracle 构建说明](../../tools/oracle/unimerge/README.md) 准备固定版本的 llama.cpp 和 Python 依赖。在仓库根目录执行以下命令。将 `ROOT` 设置为本地模型目录。

```sh
ROOT=/path/to/models
NAME=UniMerge-Qwen3.5-2B-DomainMix-16in1
SRC="$ROOT/$NAME"
FMT=q8_0
OUT="$SRC/gguf/$FMT"
.venv/bin/python -m tools.converter.unimerge.convert "$SRC" \
  --llama-cpp target/uni-llama --format "$FMT" --out-dir "$OUT"
```

[清单](../../tools/converter/unimerge/sources.json)固定了每个源仓库的 revision、配置、模板、词表和分片 SHA-256。转换器按文件内容识别版本，拒绝缺片、混片、配置覆盖以及已存在的输出目录。为复现验证表中的 GGUF 哈希，请保留官方 `README.md`，llama.cpp 会从中读取许可证和基座信息。

| `--format` | 主模型 | 视觉投影器 |
| --- | --- | --- |
| `bf16`、`f16`、`f32`、`q8_0` | 对应的 llama.cpp 导出类型 | 同档导出 |
| `q4_0`、`q4_1`、`q2_k`、`q3_k_m`、`q4_k_m`、`q5_k_m`、`q6_k`、`iq4_nl`、`iq4_xs` | 从 BF16 量化 | BF16 |

文件中的张量可混用多种存储类型。2B 的 Q4_0 将 18 个 `attn_qkv` 矩阵保留为 Q5_K。2B 的 Q4_1 将这 18 个矩阵提升为 Q6_K，将 `ssm_out`、`ffn_up` 和 `ffn_down` 提升为 Q5_K。Q2_K 的注意力和状态空间投影保留 Q4_K，FFN 门控投影用 Q2_K，2B 和 4B 的上投影用 Q3_K。量化时需同时容纳临时 BF16 主模型和量化产物。跨版本混用投影器会改变视觉结果，即使模型大小相同也会拒绝加载。

9B 还有独立的输出头。下表列出两个 9B 版本相对上述规则的额外设置，未列出的张量由固定版本的 llama.cpp 选择类型。各档实际字节数和类型分布见[权重清单](../../tools/oracle/unimerge/weights.tsv)。

| 主模型档位 | 输入嵌入 | 另行指定的投影 |
| --- | --- | --- |
| Q2_K | Q6_K | 注意力、状态空间和 FFN 上下投影用 Q4_K，门控投影保留 Q2_K |
| Q3_K_M | Q8_0 | `attn_` 和 `ssm_` 用 Q5_K |
| Q4_K_M | Q8_0 | `attn_qkv` 和可量化的 `ssm_` 投影用 Q5_K |
| Q5_K_M | Q8_0 | 无 |
| Q6_K | Q8_0 | `attn_qkv` 和 `ssm_` 用 Q8_0 |
| IQ4_XS | Q6_K | 无 |

9B 的 Q8_0 投影器中，27 个 `v.blk.*.ffn_down.weight` 的行长为 4304，不能整分为 32 元素的 Q8_0 块，转换器将它们保留为 F16。BF16 主干在 CPU 上先将激活舍入到 BF16，再用现有内核执行 F32 点积。具体 SIMD 指令由内核按硬件选择。这个选择不影响共享的视觉塔和 MTP 草稿头。

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
BIN=target/release-fast
MODEL="$OUT/$NAME-$FMT.gguf"
MM=$(find "$OUT" -name "mmproj-$NAME-*.gguf" -type f)
"$BIN/rust-model-inference" --model "$MODEL" --compute cpu \
  --prompt 'Count from one to five in English.' --no-thinking --temp 0 --max-tokens 32
"$BIN/rust-model-inference" --model "$MODEL" --mmproj "$MM" --compute auto \
  --image red.png --prompt 'What color is the image?' --no-thinking --temp 0
"$BIN/rust-model-inference" --model "$MODEL" --mmproj "$MM" --compute vulkan \
  --video clip.mp4 --prompt 'What color appears last?' --no-thinking --temp 0
"$BIN/rust-model-inference" --model "$MODEL" --mmproj "$MM" --video clip.mp4 \
  --jev --jev-context 'Watch the clip.' --jev-question 'What color appears last?' \
  --jev-option Red --jev-option Blue --jev-positive A --jev-output json
```

默认使用权重自带的 Jinja 模板，`--thinking` 和 `--no-thinking` 可以覆盖生成时的默认值。模板缺失或为空时，CLI 和服务端启动均要求显式传入 `--chat-template-file`。普通文本可省略 `--mmproj`。当前混合主干使用 F32 KV。支持 CPU、Auto 和严格 Vulkan，纯 CPU 构建可去掉 `--features vulkan`。Auto 在设备不可用时回退到 CPU。视觉处理包含 CPU 步骤。

纯文本贪心生成可加 `--mtp-draft 2 --temp 0` 使用自带的草稿头。MTP 和 n-gram 解码需在提示和输出之外预留一轮草稿与一个验证 token。示例中若输入占 20 个 token，上下文上限为 64，则最多可请求 41 个新 token。服务端在开始流式输出前检查长度、纯文本输入和 `"temperature": 0`。服务端评分只做预填充，CLI 评分时省略所有投机解码参数。

模型提供生成和 JEV 评分。嵌入、重排、音频、内置 `--chat-template` 预设和 `--bench`、`--profile`、`--dump-logits` 均不支持。自定义 Jinja 模板可用 `--chat-template-file`，需为每项媒体保留一个视觉占位符。

## HTTP

```sh
"$BIN/rust-model-server" --model "$MODEL" --mmproj "$MM" --compute auto \
  --host 127.0.0.1 --port 8080 --kv-cache f32
```

| 输入 | 生成 | JEV |
| --- | --- | --- |
| 文本 | `POST /v1/chat/completions` | `/v1/jev/score` |
| 图像 | 同一接口的 `image_url` 内容项 | `/v1/jev/image` |
| 单段视频 | `POST /v1/video/chat` | `/v1/jev/video`、`/v1/jev/video_grouped` |

文本和图像请求可以传 `"enable_thinking": false`，图像只放在最后一条用户消息。视频接口默认关闭思考，接收原始 base64 字符串。三种生成入口都支持 `stream`。完整的 JSON、SSE 与评分请求见 [verify.py](../../tools/oracle/unimerge/verify.py)。

```sh
.venv/bin/python - <<'PY' | curl -sS -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:8080/v1/video/chat
from pathlib import Path
import base64, json
print(json.dumps(dict(video=base64.b64encode(Path("clip.mp4").read_bytes()).decode(),
                      prompt="What color appears last?", temperature=0, max_tokens=16)))
PY
```

视频依赖 `ffmpeg` 和 `ffprobe`，至少两帧。单次只传一段视频，不能混合音频、图像或投机解码。上传上限为 32,000,000 字节。视频按约 2 fps 采样，每两个样本共享一个时间戳，奇数帧时重复最后一帧。视频最多 2048 个视觉 token，展开后的提示和生成预算还须符合上下文上限。图像和视频共用该检查点的视觉投影器。

## 验证与性能

### Apple Silicon 上的 Q8_0

UniMerge 的文本解码器沿用 Qwen3.5 的驻留式 Vulkan 路径。M 系列 Mac 使用 NEON 的累加顺序且设备支持分块整数点积时，UniMerge 至少 8 行的原生 Q8_0 投影可调用 `stream_q8`。调度需要满足设备的 X 和 Z 工作组上限。其他 Qwen3.5 检查点沿用原有投影选择。每个工作组处理 32 行输入和 32 列输出，每条线程算 4 行和 4 列。投影可以复用输入和权重。单词解码沿用单行内核，CPU 对循环状态的有限值检查改为批量处理，仍会在写入缓存前拒绝 NaN 和无穷大。

[改动前后的计时与回归](../../tools/oracle/unimerge/validation.md#vulkan-预填充和解码复测)使用相同的 Q8_0 文件，分别列出提示处理耗时和连续解码速度。

### 初版基线

[验证记录](../../tools/oracle/unimerge/validation.md)列出按检查点、格式、后端和输入类型区分的实测结果，包括首个分叉和量化损失。[同机计时](../../tools/oracle/unimerge/performance.json)分别记录 llama.cpp CPU、Rust CPU、Auto 和 Vulkan 的预填充与逐步解码耗时。

计时使用 Apple M3 Max、64 GiB 统一内存、8 线程、F32 KV。文本用固定的 20 个提示 token 预填充，随后逐个回放 3 个参考 token。每个数值都是毫秒，解码耗时为 3 步之和。计时不含加载模型。矩阵内是每档一次的观测，llama.cpp 的计时还包括写入 logits 和选择下一词，Rust 在写文件前停表。

另对 DomainMix Q8_0 做了[独立计时](../../tools/oracle/unimerge/README.md#独立计时)。每个实现先预热一次，随后按三种实现的全部六种排列交错运行。参考端也在取得 logits 后、写文件前停表。下表给出六轮中位数，每格依次为预填充和解码耗时，单位为毫秒。

| 规模 | llama.cpp CPU | Rust CPU | Rust Vulkan |
| --- | ---: | ---: | ---: |
| 2B | 78.69 / 59.52 | 134.46 / 60.68 | 296.45 / 108.75 |
| 4B | 199.98 / 129.13 | 320.70 / 133.97 | 598.00 / 200.19 |
| 9B | 449.52 / 227.36 | 503.61 / 258.26 | 846.91 / 272.66 |

本次复测暂停了其他模型实验。9B 的 Rust CPU 预填充为 501.42–506.17 毫秒，Vulkan 为 843.03–853.29 毫秒。之前在系统频繁交换内存时，同一 9B 的 Rust CPU 预填充为 2163.56–11950.87 毫秒。启用上述优化前，六轮中三种规模的 Vulkan 在这个短提示上都慢于 CPU。每次 Vulkan 文本推理分别提交 52、68、68 次。这些计时没有分离设备提交、数据传输和各个算子的开销，也不能推断长上下文的吞吐。

CPU 走共享线程池和按张量类型分派的内核。Vulkan 使用驻留的混合解码器，仍有主机侧工作。视频解码、采样与缩放在 CPU 完成。共享视觉塔默认未开启 F16/BF16 的设备矩阵乘法和设备注意力。Q8_0 投影器会产生大量小提交，例如 2B DomainMix 的同一组 Vulkan CLI 测试中，文本提交 66 次，图片 24757 次，视频 6988 次。图片视觉塔耗时 16.408 秒，其中 15.959 秒在 ViT 层。该机上的其他任务也在使用 CPU、GPU 和统一内存，耗时不能用于推断独占设备的吞吐。
