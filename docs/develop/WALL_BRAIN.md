# Wall-Brain-9B-0930

[官方模型卡](https://modelscope.cn/models/X-Square-Robot/wall-brain-9B-0930)给出的接口是视觉语言问答。可以输入同一任务的多张图片或一段视频，输出文本。定位、分段、任务进度判断都用提示词表达，模型没有单独的动作或语音输出头。

## 下载和转换

优先考虑数值精度时，建议用 BF16 语言权重配 BF16 视觉塔，合计约 18.84 GB。下面的 Q8_0 配 F16 示例占约 10.45 GB，适合磁盘空间有限的环境。原始权重另占约 18.82 GB。Q8_0 配 F16 在 42 步视频分段与 128 步文本计数中均与原始模型选择了相同的 token。仍需对模型输出做结构校验，该样例的原始回答含有多余的 JSON 结束符。Q4_K、Q4_K_M 和 Q6_K 的分段输出与原始 BF16 有差异。Q4_0 和 Q4_1 在一个短文本样例中提前结束。各格式的实测结果见[对齐记录](../../tools/oracle/wall_brain/validation.md#各格式结果)。

下例让下载缓存、原始文件与转换产物位于同一目录。转换器先校验配置、词表、模板和权重的 SHA-256，再核对 760 个 BF16 张量。输出文件已存在时会报错。

```sh
export M=/path/to/models/wall-brain-9B-0930
export MODELSCOPE_CACHE="$M/.cache" HF_HOME="$M/.hf"
modelscope download --model X-Square-Robot/wall-brain-9B-0930 \
  --revision a43ed80d4ca82e06f4c5109aa5e6630b2e52991b --local_dir "$M"
python -m tools.converter.wall_brain.convert "$M" "$M/gguf" --format q8_0 --mmproj f16
export LLM="$M/gguf/Wall-Brain-9B-0930-Q8_0.gguf"
export VISION="$M/gguf/mmproj-Wall-Brain-9B-0930-F16.gguf"
```

如需 BF16，将转换参数改为 `--format bf16 --mmproj bf16`，同时将上面两个导出文件名的精度后缀改为 `-BF16.gguf`。

语言权重可选 `f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q6_k q4_k_m`，视觉权重可选 `f32 f16 bf16 q8_0`。只转换语言时传空的 `--mmproj`，只转换视觉时传空的 `--format`。视觉卷积核和无法按 32 元素分块的视觉矩阵在 Q8_0 中保留 F32。Q4_K_M 的 V 投影、FFN 下投影和输出头用 Q6_K，其他可量化矩阵用 Q4_K。转换为 F32 不会增加原始 BF16 权重的有效数字。

## 推理

```sh
cargo build --locked --release --features vulkan --bin rust-model-inference --bin rust-model-server
target/release/rust-model-inference --model "$LLM" --mmproj "$VISION" \
  --image start.png --image current.png --prompt '比较初始和当前画面。机器人把物体放进盒子了吗？请说明依据。' \
  --temp 0 --no-thinking --max-tokens 128 --compute cpu
target/release/rust-model-inference --model "$LLM" --mmproj "$VISION" \
  --video demo.mp4 --prompt '按时间顺序列出机器人执行的动作。' --temp 0 --no-thinking --max-tokens 128
target/release/rust-model-server --model "$LLM" --mmproj "$VISION" --host 127.0.0.1 --port 8080
```

纯文本可省略 `--mmproj`。重复的 `--image` 按输入顺序保留。视频需要 PATH 中的 `ffmpeg` 和 `ffprobe`。同一请求可用多张图或一个视频，暂不支持图像和视频混输、工具调用、音频或推测解码。CLI 默认使用权重内置的模板，也可以用 `--chat-template-file` 覆盖。不支持额外的重复惩罚。HTTP 显式系统消息会替换默认的 Wall-Brain 身份。内置模板在省略思考开关时开启思考。复现模型卡的贪心输出时，CLI 使用 `--temp 0 --no-thinking`，聊天接口设置 `temperature=0` 和 `chat_template_kwargs.enable_thinking=false`。

OpenAI 兼容接口接受最后一个用户回合中的多个 `image_url` 或单个 `video_url`。如指定 `model`，请使用服务加载的文件名去掉 `.gguf` 的部分，可通过 `/v1/models` 查询。将 `stream` 设为 `true` 可接收 SSE。

```python
import base64
import requests
from pathlib import Path

data = base64.b64encode(Path("demo.mp4").read_bytes()).decode()
response = requests.post("http://127.0.0.1:8080/v1/chat/completions", json={
    "messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + data}},
        {"type": "text", "text": "按出现顺序分解动作，并标注每段的起止时间。"}
    ]}],
    "temperature": 0, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False}
}, timeout=600)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

视频数据 URL 受服务请求体上限和 32,000,000 字节解码前文件上限约束。HTTP(S) 视频只在显式启用 `--allow-remote-images` 时接受，拒绝内网地址和重定向。原生 `/v1/video/chat` 的 `video` 字段直接传裸 Base64。候选打分使用 `--jev` 或 `/v1/jev/score`、`/v1/jev/image`、`/v1/jev/video`，分组分别使用 `grouped`、`image_grouped`、`video_grouped`。

分段和定位都是自由文本生成。即使在提示词里指定 JSON，仍需校验结构和实际内容。以[分段测试](../../tools/oracle/wall_brain/validation.md#视频分段)为例，原始模型和 Rust 都生成了多余的闭合符号，还描述了画面中不存在的机械臂。较长回答中也有部分步骤的 logits 误差超出阈值。

## 与通用 Qwen3.5 的关系

语言 GGUF 使用 `qwen35`，视觉侧使用 `clip` 和 `qwen3vl_merger`。两者必须带有相同的 `wall_brain.source_revision`。这个标记显式选择专用加载校验、交错 M-RoPE、模板、媒体处理与候选打分。普通 Qwen3.5 保留原入口。32 层中每四层有一层全注意力，Gated DeltaNet 的 16 个 K 头与 32 个 V 头由转换器调整顺序。保留独立的 `output.weight`。发布权重不含 MTP 层。

Q8_0 和 K 量化的语言矩阵保留 GGUF 压缩存储，投影直接读取 F32 激活。CPU 每个工作线程按行解码权重，用 SIMD 点积复用同一行。Vulkan 上传压缩权重，在设备上解码。预填充达到 16 行且设备支持分块内核时，Q8_0、Q4_K、Q5_K 和 Q6_K 可让多个 token 共用解码后的权重。未达到条件的投影仍在设备上保留 F32 激活。这样可以避免重复量化激活引入的误差，仍会保留权重本身的量化损失。

视觉塔为 27 层，采用两帧、16×16 像素的 patch 和 2×2 空间合并。图片复制一次组成帧对。视频按 2 fps 从原始帧数中均匀取样，目标数限制在 4 到 768 帧并受原片帧数限制。相邻两帧共享时间标记，奇数帧时末帧重复。图像按 1,024 至 1,048,576 像素缩放，视频按 4,096 至 25,165,824 总像素缩放。每次请求还需满足展开后的上下文和 12,288 个视觉 token 的上限。

严格 Vulkan 启动时会预先检查设备。CPU 之外的路径可以复用容量不超过 2,048 的解码器。超过 2,048 的请求按实际长度分配，不保留在闲置缓存中。上下文限制由 `--max-context` 单独控制，默认 8,192。模型卡的视频示例预留了 32,768 个输出 token，超过默认上下文。请像上例一样调小 `max_tokens`，或确保上下文能容纳展开后的媒体、提示词和输出预算。

## 同机耗时

### 2026-12-29：CPU、Vulkan 与官方原版

在 Apple M3 Max、64 GiB 内存、macOS 27.3 上测量，代码提交为 `6fdf0f36`。保持 8 个 CPU 线程、F32 KV、预填充块 256、上下文 1,024、贪心解码并关闭 thinking。先用文本预热一次，再测三轮；下表为墙钟总耗时的中位数，单位为秒，不含模型加载和预热。Rust 计时从构造本机 HTTP/SSE 请求开始，官方实现从预处理开始，均到完整回答结束。

| 实现与权重 | 设备 | 文本 4 token | 单图 2 token | 视频 42 token | 长回答 128 token | 长回答 tok/s |
|---|---|---:|---:|---:|---:|---:|
| 官方 Transformers BF16 | Apple MPS | 1.12 | 0.91 | 8.17 | 22.86 | 5.74 |
| Rust Q8_0 + F16 | Vulkan 解码器 | 2.21 | 2.26 | 12.38 | 31.82 | 4.20 |
| Rust Q8_0 + F16 | CPU | 10.86 | 10.95 | 20.13 | 48.27 | 3.79 |
| Rust BF16 + F16 | Vulkan 解码器 | 15.21 | 14.22 | 32.38 | 47.07 | 3.41 |
| Rust BF16 + F16 | CPU | 11.54 | 11.30 | 24.97 | 46.68 | 3.67 |
| 官方 Transformers BF16 | CPU（补充） | 44.56–57.00 | 29.01–137.30 | 380.87–528.43 | 1348.14 † | ≈0.095 † |

官方实现始终使用原始 BF16 权重。MPS 路径禁用 CPU fallback，全部模型参数在 MPS 上。Rust Vulkan 的语言解码器在设备上逐 token 执行，视觉塔 `mmproj` 仍是部分 offload。正式轮次的贪心 token 都与原始 BF16 参考一致。MPS 的首次正式图片请求包含冷视觉路径，耗时 6.10 秒，后两轮约 0.90 秒，因此中位数为 0.91 秒。

官方 CPU 行为补充观测。两次端到端尝试都在长回答完成前因共享机争用而中止，前三列因此给出两次观测的范围。† 的 1348.14 秒来自此前同机 oracle 的 `generate` 记录，不含预处理和解码，与端到端耗时使用不同边界。共享机同时运行其他编译和推理任务，轮次波动明显，这些绝对值只用于复现实测环境，不代表独占硬件成绩。三轮原始数据和完整限制见[2026-12-29 性能记录](../../tools/oracle/wall_brain/performance-2026-12-29.json)。

### 历史优化对照

2026-12-26 在 Apple M3 Max、64 GiB、macOS 27.3 上测量。第一组在加入设备权重复用前测量，语言和视觉权重均为 BF16。每次请求一条序列，8 线程，关闭 thinking，贪心生成至多 4 个 token。先用文本预热一次，再按文本、单图的顺序测两轮。表格为两次墙钟耗时的中位数，单位为秒。

| 输入 | Transformers 5.6.2 CPU | Rust CPU | Rust Vulkan 混合执行 |
|---|---:|---:|---:|
| 文本，162 个输入 token，生成 4 步 | 228.92 | 19.33 | 71.96 |
| 红图，160 个输入 token，生成 2 步 | 138.70 | 24.59 | 73.90 |

Transformers 使用原始 BF16 模型，计时从已处理的输入调用 `generate` 开始。Rust 测量已启动服务的本机非流式 HTTP 往返，含模板、媒体处理和序列化。使用上下文 1,024、预填充块 64、F32 KV。模型映射在共享外盘，其他进程同时使用磁盘、内存与 CPU，缺页和缓存状态随轮次变化。数据仅用于复现此环境，不能据此推算独占硬件下的加速比。

CPU 采样显示 BF16 预填充进入 `matmul_bf16_vs_f32_neon_batched`。本机 Vulkan 没有 F16 着色器，解码器沿用 Qwen3.5 的混合执行路径，设备提交和主机同步都有成本。示例中的 F16 视觉塔默认在 CPU 上执行。换成 Q8_0 视觉塔后，Auto 和严格 Vulkan 的视觉阶段均出现设备提交。部分卸载和显式启用视觉算子的实测见下方对齐记录。

另用 Q8_0 语言权重配 F16 视觉塔，对比开启解码器复用前后的 Vulkan 服务。同样先预热一次，再测两轮文本和单图。额外开启 `RMI_COMPUTE_TRACE=1`。从启动到第 5 次请求结束，累计静态上传由 50,615,072,832 字节降至 8,435,847,232 字节。文本中位数由 17.92 秒变为 17.06 秒，单图由 17.69 秒变为 28.84 秒。这次测试确认了减少重复上传，未观察到稳定的端到端加速。原始计数和每次耗时见性能记录。

### 量化投影的精度与耗时

在同一台机器上用同一对 GGUF 对比 `c5e67c92` 和 `5b37bf0d`，每次先顺序读取权重，计时从启动 CLI 到进程退出，包含加载、模板、媒体处理、生成和跟踪。保持 8 线程、F32 KV、预填充块 256、上下文 1,024、贪心生成，关闭 thinking。三轮分别按旧版优先、新版优先、旧版优先的顺序运行。下表记录三次墙钟耗时的中位数，单位为秒，箭头左侧为修复前。参考列为 Transformers 在 CPU 上调用一次 `generate` 的耗时，逐步从压缩数据还原权重，与 CLI 的计时范围不同。

| 语言 + F16 视觉 | 输入 / 输出步数 | Transformers | Rust CPU | Rust Vulkan |
|---|---:|---:|---:|---:|
| Q4_K 文本 | 162 / 4 | 99.23 | 5.57 → 12.61 | 7.94 → 4.95 |
| Q8_0 视频分段 | 208 / 42 | 749.88 | 9.10 → 30.48 | 13.73 → 16.70 |

CPU 保留 F32 激活，需要逐行解码权重并对浮点数做点积，因此失去了直接计算量化整数点积的速度优势。Vulkan 的分块内核在预填充时复用解码后的权重，逐 token 解码仍要展开权重。单独比较两版都保留 F32 激活的 Vulkan 实现，扩展分块前后，Q8_0 文本中位数为 25.48 → 6.31 秒，视频分段为 44.51 → 22.48 秒。Q4_K_M 文本为 10.61 → 6.38 秒，分段为 43.53 → 45.47 秒。后者没有提速。单次数据与调度计数见[性能记录](../../tools/oracle/wall_brain/performance.json)。

单独比较保留 F32 激活的两种 CPU 实现。在 Q8_0 语言权重配 F16 视觉塔的三轮对照中，按整块解码后，文本耗时中位数从 12.18 秒降至 11.19 秒，42 步分段从 32.25 秒降至 19.69 秒。两版首选 token 相同。

表格中的三轮对照在 CPU 整块解码优化前完成。另用完成整块解码优化的版本 `d9af6e44` 和 `c5e67c92` 各测一次。Q4_K 文本的 CPU、Vulkan 耗时分别为 6.72 → 14.08 秒、7.86 → 4.84 秒，Q8_0 分段 CPU 为 9.00 → 20.05 秒。额外的 Vulkan 分段计时因外盘断开而中断，未计入。此前完整的数值测试已完成。

[复现命令](../../tools/oracle/wall_brain/README.md) · [对齐记录](../../tools/oracle/wall_brain/validation.md) · [长回答](../../tools/oracle/wall_brain/long_decode.csv) · [2026-12-29 性能记录](../../tools/oracle/wall_brain/performance-2026-12-29.json) · [历史优化记录](../../tools/oracle/wall_brain/performance.json)
