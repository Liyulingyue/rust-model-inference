# MiniMax-H3 音视频生成

[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的两个公开基础模型共用同一套图文编码器和音视频 VAE，各有一套 DiT。按输入选择权重。

| 分区 | 输入 | 生成内容 |
|---|---|---|
| `fl2va` | 提示词，可带首帧、尾帧或首尾两帧 | 文生音视频、首尾帧控制 |
| `ref2va` | 提示词和有序图片、视频、音频，至少一个视觉参考 | 多模态参考生成 |

版本状态和实测范围见[验证记录](../../tools/oracle/minimax_h3/validation.md)。这是本地基础模型推理。提示词按原文编码，可传入自行准备的结构化描述。此入口不会请求云端改写提示词。托管的 Context IR 和 Regenerate 2K 不在此权重包内。

## 准备

按[转换说明](../../tools/converter/minimax_h3/README.md)准备同一目录中的 27 个 GGUF 分片。`--model` 指向第一片。每个分区的前 13 片包含专用的 DiT 权重。使用同一精度时，可以硬链接共享第 14 到 27 片。

优先保留源参数精度时建议用 BF16。想先验证安装、输入和后端时可以用 Q8_0。空间更紧张时可试用较小的 K 量化或 4 位格式。调整精度可能明显改变输出，建议用自己的提示词和参考媒体复测。

下表列出两个分区都完成端到端验证的格式。磁盘用量只统计 GGUF 文件，双分区按共享 14 片计算。最后两列是更换存储格式对完整视频潜变量的影响。固定 PyTorch CPU 实现、输入和种子，以原始参数为基准，在 32×32、22 帧下执行一次去噪。FL2VA 使用纯文本，Ref2VA 使用单图。这是两个诊断样例的相对 RMSE，不能据此推断成片质量。

| 格式 | 单分区 | 双分区 | FL2VA 相对 RMSE | Ref2VA 相对 RMSE |
|---|---:|---:|---:|---:|
| F32 | 229.60 GiB | 353.00 GiB | 0 | 0 |
| BF16 | 115.14 GiB | 176.88 GiB | 0 | 0 |
| F16 | 115.14 GiB | 176.88 GiB | 5.729e-05 | 0.0004903 |
| Q8_0 | 62.00 GiB | 94.84 GiB | 0.37 | 0.1282 |
| Q6_K | 51.21 GiB | 79.53 GiB | 0.5207 | 0.5738 |
| Q5_K | 45.30 GiB | 71.13 GiB | 0.646 | 0.2704 |
| Q4_K | 39.73 GiB | 63.23 GiB | 0.6907 | 0.3559 |
| Q4_1 | 37.20 GiB | 56.56 GiB | 0.6122 | 0.4852 |
| Q4_0 | 33.66 GiB | 51.09 GiB | 0.8625 | 0.348 |

六种量化格式均保留原始 BF16 视觉投影。BF16 格式的图文编码器和 DiT 保留原参数精度，视频 VAE 的部分 F32 矩阵仍会舍入，所以表中测得 0 也不保证最终像素相同。参考图和生成部分的差异、同一权重下 Rust 与 PyTorch 的对照见[验证记录](../../tools/oracle/minimax_h3/validation.md)。

运行时还需为激活、工作区、设备上传和媒体缓冲预留内存。长视频的注意力计算量增长很快，建议先用下方的小尺寸检查输入与后端。

输出需要 `ffmpeg`，视频或音频参考另需 `ffprobe`。两个工具都应支持 `fd:` 读入，FFmpeg 应支持 H.264 和 AAC 编码。可用 `ffmpeg -protocols` 检查。下面的命令从仓库根目录运行。

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
BIN=target/release-fast
H3=models/MiniMax-H3/gguf
FL="$H3/minimax-h3-fl2va-q8_0-00001-of-00027.gguf"
REF="$H3/minimax-h3-ref2va-q8_0-00001-of-00027.gguf"
```

仅 CPU 构建可去掉 `--features vulkan` 并选 `--compute cpu`。`auto` 使用仓库设备策略，`vulkan` 要求可用的 Vulkan 计算路径。启用 `RMI_COMPUTE_TRACE=1` 查看实际投影后端。媒体处理、拼接和部分逐元素计算在主机上执行。

## 提示词

本地模型直接读取 `prompt`。简短文本可用于检查接口。准备成片时，建议按官方[纯文本和关键帧指南](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)分别写清镜头内发生的事、环境音和配乐。例如，以下内容整体作为一个多行字符串传入。

```sh
PROMPT=$(cat <<'TEXT'
integrated_multimodal_description: [Shot 1] Locked-off close-up at eye level. A ginger tabby cat rests on a dark blue cushion by a window. Soft sunlight catches its striped fur and white whiskers. The cat slowly blinks its green eyes. A low purr is audible.

overall_soundscape: A quiet room with a soft continuous purr in the foreground and faint wind outside.

non_diegetic_music: No background music.
TEXT
)
```

```sh
"$BIN/rust-model-inference" --model "$FL" --prompt "$PROMPT" \
  --video-frames 124 --steps 30 --compute auto --seed 42 --out cat.mp4
```

以上命令使用默认画布，开销很大。在较小的 384×256 画布上，用相同提示词、Q8_0 和严格 Vulkan 生成 124 帧，单次约需 13 小时。该样例能看到橘猫闭眼，后半段有蓝绿色光斑。逐帧画面和两声道误差在容差内，最后两次更新的视频潜变量仍有[累计偏差](../../tools/oracle/minimax_h3/validation.md#默认调度的长视频复查)。

下方命令复现一个已与 PyTorch 逐步对照的短样例。用上述提示词和 Q8_0 权重时，首帧能看到窗边的橘猫，随后猫慢慢闭上眼睛。视频不足一秒，音轨很轻，两声道的有效值约为 −63 dBFS。这个样例适合检查画面和解码，不能据此确认声音是否符合描述。

```sh
"$BIN/rust-model-inference" --model "$FL" --prompt "$PROMPT" \
  --width 384 --height 256 --video-frames 22 --allow-short-video --steps 30 \
  --compute cpu --threads 8 --seed 42 --out cat-short.mp4
```

需要关键帧时，先在文本中说明图片、镜头和时刻的对应关系。尾帧时刻使用对齐后的帧数除以 24，保留两位小数。例如请求 120 帧会对齐到 124 帧，尾帧时刻为 5.17 秒。Ref2VA 另有[多模态参考指南](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)，需要在描述中明确哪些主体、场景和声音来自哪份输入。下方短提示词只演示参数和参考顺序。

## CLI

先验证最小的完整去噪和解码路径。此例只执行一次网络求值，生成 22 帧，适合检查安装和对齐。画面和音质不代表正式生成的效果。用同样的短提示词在 128×64 画布上跑满 30 个调度点，Rust 和 PyTorch 的抽帧均为色块，未呈现可辨认的猫。

```sh
"$BIN/rust-model-inference" --model "$FL" --prompt 'A cat' \
  --width 32 --height 32 --video-frames 22 --allow-short-video --steps 2 --seed 42 \
  --compute cpu --threads 8 --out probe.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames,sample_rate,channels probe.mp4
```

FL2VA 可省略任意一端。`--image` 提供首帧，单独传 `--reference` 即尾帧。两端都给时，第一张确定默认画布，第二张等比放大后居中裁剪。Ref2VA 的这两个标志都表示图片参考，`--reference` 可重复。已有文件需显式指定 `--overwrite`。

```sh
"$BIN/rust-model-inference" --model "$FL" \
  --prompt 'A cat stretches on a windowsill. A bird calls outside.' \
  --image start.png --reference end.png --video-frames 124 \
  --steps 30 --compute auto --seed 42 --out keyframes.mp4
```

有顺序要求的多模态输入用 `--video-request` 指定 JSON 文件或 `-` 从标准输入读取。将生成参数放入同一请求，避免与命令行参数重复。路径相对于当前工作目录。

```sh
"$BIN/rust-model-inference" --model "$REF" --video-request - \
  --compute auto --out reference.mp4 <<'JSON'
{
  "prompt": "The subject from <Picture 1> walks into the scene from <Video 1>.",
  "frames": 124,
  "steps": 30,
  "seed": 42,
  "references": [
    {"kind": "image", "path": "subject.png"},
    {"kind": "video", "path": "scene.mp4"},
    {"kind": "audio", "path": "sound.wav"}
  ]
}
JSON
```

## HTTP

```sh
"$BIN/rust-model-server" --model "$FL" --host 127.0.0.1 --port 8080 \
  --compute cpu --threads 8
```

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cat","width":32,"height":32,"frames":22,"allow_short_video":true,"steps":2,"seed":42}' \
  -o response.mp4
```

返回单个 `video/mp4`，含 24 fps 视频和 32 kHz 双声道音频。服务器一次接受一个生成任务，占用时返回 429。HTTP 参考文件必须使用标准 Base64 编码的 `data`，不接受本地路径、远程 URL 或 `data:` 前缀。CLI 也能使用相同的请求。以下示例给 FL2VA 提供尾帧。

```sh
python3 - <<'PY' >last.json
import base64, json
from pathlib import Path
data = base64.b64encode(Path("end.png").read_bytes()).decode()
print(json.dumps({"prompt": "A cat settles down.", "references": [{"kind": "last", "data": data}]}))
PY
curl --fail-with-body http://127.0.0.1:8080/v1/videos/generations \
  -H 'Content-Type: application/json' --data-binary @last.json -o last.mp4
```

## 请求约束

| JSON 参数 | 行为 |
|---|---|
| `prompt` | 必填，非空，至多 65536 个 UTF-8 字节。请勿手填图像或视频占位 token |
| `width`、`height` | 同时提供，均为 32 的正倍数，面积不超过 2048²，宽高比在 1:4 到 4:1 之间。默认按首个关键帧或 16:9 计算 |
| `frames`、`fps` | 默认 124 帧，固定 24 fps。向上对齐到 `17n + 5` 后须为 124 至 345 帧。例如请求 108 帧会对齐到 124 帧 |
| `allow_short_video` | 默认关闭。诊断时可在 CLI 加 `--allow-short-video`，或在 CLI JSON 和 HTTP 请求中设置 `"allow_short_video": true`，允许对齐后为 22 至 107 帧的短序列 |
| `steps` | 2 至 1000，默认 30。含终点的 sigma 数量，网络求值次数为 `steps - 1` |
| `seed` | 非负，默认 42。固定种子可复现实验输入，不保证跨硬件逐位相同 |
| `flow_shift`、`audio_flow_shift` | 视频和音频调度的正数偏移，默认 12 和 3。可分别指定小数，两个 FP32 调度网格都须严格递减 |
| `canvas_short_edge`、`reference_image_short_edge` | 默认 768 和 2048。范围为 32 至 2048 的 32 倍数。前者用于自动画布和参考视频，按 768 × 1344 的面积上限缩放后取整。后者独立控制 Ref2VA 图片 |
| `references` | FL2VA 接受 `first`、`last` 各至多一个，按此顺序。Ref2VA 按数组顺序接受至多 9 张 `image`、3 个 `video` 和 3 个 `audio`，总计至多 12 项。单项只能给 `path` 或 `data` 之一 |

参考图片支持 PNG、JPEG、WebP。参考视频统一到 24 fps，至少需 13 个有效帧才能构成一对 2 fps 视觉采样。参考音频支持单声道或双声道，按原采样率截取后，用 Hann 窗 sinc 重采样为 32 kHz 双声道。视频自带的声音先于该视频进入序列。参考媒体按目标时长截断。请遵守[模型卡的输入范围](https://huggingface.co/MiniMaxAI/MiniMax-H3)，参考视频和独立音频每段建议 2 至 15 秒。程序分别检查按目标时长截取后的视频和独立音频总长，每种合计至多 15 秒。内嵌音轨按视频处理。解码单次读取的时限为 5 分钟。请求 JSON 上限 96 MiB，解码 Base64 后的媒体文件合计上限 64 MiB，服务器返回的 MP4 上限 128 MiB。

不支持 `stream`、聊天采样参数、KV 缓存、JEV 或逐 token 输出。底层推理流程见[开发说明](../develop/MINIMAX_H3.md)。
