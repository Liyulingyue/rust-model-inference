# MiniMax-H3 对齐

[验证记录](validation.md) · [权重契约](../../../docs/develop/MINIMAX_H3.md) · [用户说明](../../../docs/usage/minimax-h3.md)

## 固定参考

- [MiniMaxAI/MiniMax-H3 12253298](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc)，转换所需原文件哈希见 [pins.json](../../converter/minimax_h3/pins.json)。
- [MiniMax-AI/MiniMax-H3 199b7d0](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/requirements.txt) 指定 [Diffusers f53d5520](https://github.com/huggingface/diffusers/tree/f53d552036a0d1bd5570782a39cd40cfabf112bc)。需要该源码树内的 `scripts/convert_minimax_h3_to_diffusers.py`。参考脚本不修改上游文件。
- Transformers 4.57.3 的 Qwen3-VL、Qwen2TokenizerFast 和图像/视频处理器。使用 PyTorch CPU，8 线程，FP32 运算。加载 `source` 时将原始 BF16 权重提升到 FP32，保持源参数的舍入值。GGUF 测试用独立的 Python `gguf` 包解量化，再调用同一参考模块。音频卷积直接交给官方实现归一化，Rust 侧在转换时折叠。
- 参考使用单样本、原始提示词 `A cat`、seed 42。为了控制内存，逐层载入 Qwen 解码器和 DiT 参数，分别执行 Transformers 层和 Diffusers 完整 forward。`--prefix` 专用于定位前两层 DiT，给视频和音频不同的时间 0.25、0.75，文本取三层输出。完整任务使用第 50 层、正常双调度和两路真实解码器。

固定版本的[参考噪声实现](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/schedulers/scheduling_minimax_h3.py#L216-L221)先将时间步转成样本精度，再计算 `1 - t`。本套 FP32 参考在 `t = 0.999` 时使用约 `0.0009999871`。[新版调度器](https://github.com/huggingface/diffusers/blob/v0.43.0/src/diffusers/schedulers/scheduling_minimax_h3.py#L269-L272)对 Python 标量先做双精度减法。升级时需要同步更新 Rust 和参考输入。

完整请求的参考解码调用固定 Diffusers 版本中的[三个后处理步骤](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/decoders.py)。`MiniMaxH3AfterDenoiseStep` 移除参考行、还原视频补丁和左右声道。`MiniMaxH3VideoDecodeStep` 和 `MiniMaxH3AudioDecodeStep` 依次加载对应 VAE 进行解码。用已有的最后一次更新结果复查时，把 `latents.video.N.f32` 和 `latents.audio.N.f32` 复制到新目录，运行 `components --component decode`，传入原来的帧数、尺寸、精度和调度点数。`N` 等于调度点数减二。

## 环境

从仓库根目录运行。使用项目虚拟环境。将下方 `DIFF` 指向固定 commit 的独立 Diffusers 源码树。权重目录需保留原配置、索引、分词器、`processor`、音频原始权重和[转换后的分片](../../converter/minimax_h3/README.md)。原始参数对照还需对应 safetensors。

```sh
PY=.venv/bin/python
ROOT=models/MiniMax-H3
DIFF=/path/to/diffusers
test "$(git -C "$DIFF" rev-parse HEAD)" = f53d552036a0d1bd5570782a39cd40cfabf112bc
uv pip install --python "$PY" torch==2.15.0 torchvision==0.29.2 \
  transformers==4.57.3 huggingface_hub==0.36.2 numpy==2.5.5 \
  safetensors==0.8.0 gguf==0.19.0 accelerate==1.16.0 pillow==13.0.0 "$DIFF"
# 非 32 kHz 的独立重采样对照额外使用 torchaudio 的纯 Torch Resample。
uv pip install --python "$PY" --no-deps torchaudio==2.11.1
export PYTHONPATH="$DIFF/src:$DIFF:$PWD"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
OUT=$(mktemp -d)
FMT=q8_0
G="$ROOT/gguf/minimax-h3-fl2va-$FMT"
export H3_TOKENIZER="$ROOT/FL2VA/tokenizer/tokenizer.json"
export H3_DIT="$G-00001-of-00027.gguf" H3_TEXT="$G-00014-of-00027.gguf"
export H3_VISION="$G-00025-of-00027.gguf" H3_VIDEO="$G-00026-of-00027.gguf"
export H3_AUDIO="$G-00027-of-00027.gguf"
export H3_FIXTURES="$OUT/probes"
```

先运行转换、对比和 CLI 分片错误测试。最后一项需要上面构建的程序，测试数据无需下载权重。

```sh
H3_BIN=target/release-fast "$PY" -m unittest tools.converter.minimax_h3.test_convert \
  tools.oracle.minimax_h3.test_compare tools.oracle.minimax_h3.test_cli
```

## 独立组件

分别检查两个调度器的默认偏移（音频 3、视频 12）和一组自定义偏移（视频 4.3、音频 1.7）。下面无需模型权重，覆盖 2 至 1000 个调度点的全部 1,998,000 个输入时间。按调度器返回的顺序拼接，不包含终止点。对时间 `t = 1 - sigma` 使用 `|Δt| ≤ max(1e-8, 1e-6 × |t|)`，同时检查每组 sigma 严格递减。

```sh
"$PY" - <<'PY'
import os
from pathlib import Path
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

root = Path(os.environ["H3_FIXTURES"])
root.mkdir(exist_ok=True, parents=True)
with (root / "clocks.f32").open("wb") as f:
    for shift in (3.0, 12.0, 4.3, 1.7):
        scheduler = MiniMaxH3Scheduler(shift=shift)
        for n in range(2, 1001):
            scheduler.set_timesteps(n)
            scheduler.timesteps.numpy().astype("<f4").tofile(f)
PY
cargo test --locked --lib dual_clocks_match_diffusers_over_all_grid_sizes -- --ignored --nocapture
```

```sh
ref() {
  stage=$1
  shift
  "$PY" -m "tools.oracle.minimax_h3.$stage" --model-dir "$ROOT" --format "$FMT" "$@"
}
ref conditioning --out "$H3_FIXTURES" --component resize
ref conditioning --out "$H3_FIXTURES" --component vision
ref conditioning --out "$H3_FIXTURES" --component text --stop 3
ref joint --out "$H3_FIXTURES" --prefix
ref components --out "$H3_FIXTURES" --component video
ref components --out "$H3_FIXTURES" --component audio
probe() {
  H3_COMPUTE="$1" RMI_COMPUTE_TRACE=1 cargo test --locked --profile release-fast \
    --features vulkan,parity-trace --lib "$2" -- --ignored --nocapture
}
probe cpu raw_prompt_matches_official_qwen2_fast_with_h3_specials
probe cpu nonuniform_rgb_resizing_matches_image_processors
for backend in cpu auto vulkan; do
  for test in vision_matches_transformers text_prefix_matches_transformers \
    dit_prefix_matches_diffusers audio_vae_matches_diffusers video_vae_matches_diffusers; do
    probe "$backend" "$test" || exit 1
  done
done
```

更换 `FMT` 时重新设置各分片路径，单独生成同精度参考。长序列诊断把 `--component text --stop 3` 的提示词设为 `--prompt "$("$PY" -c "print('A' + ' cat' * 262)")"`，之后重跑 `--prefix` 和对应两项 Rust 测试。此输入跨越 256 行分块边界。

`joint --prefix` 将本次画布、帧数和种子写入 `prefix.json`，Rust 用它重建噪声和位置。更新后需要为旧样例重跑该命令。要单独验证长视频前两个 DiT 块，使用[结构化提示词](../../../docs/usage/minimax-h3.md#提示词)中的 `PROMPT`。这组 Q8_0 输入含 93 个文本 token、3,552 个视频位置和 414 个音频位置，共 4,059 行。

```sh
test -n "$PROMPT" || exit 1
export H3_FIXTURES="$OUT/long-canvas"
ref conditioning --out "$H3_FIXTURES" --component text --stop 3 --prompt "$PROMPT"
ref joint --out "$H3_FIXTURES" --prefix --width 384 --height 256 --frames 124 --seed 42
for backend in cpu auto vulkan; do
  probe "$backend" dit_prefix_matches_diffusers || exit 1
done
```

```sh
for mode in with-image mixed; do
  export H3_FIXTURES="$OUT/$mode"
  ref conditioning --out "$H3_FIXTURES" --component vision "--$mode"
  ref conditioning --out "$H3_FIXTURES" --component text "--$mode" --stop 3
  if [ "$mode" = mixed ]; then
    test=mixed_conditioner_matches_transformers
    "$PY" -m tools.oracle.minimax_h3.media --out "$H3_FIXTURES" --resampling
    probe cpu mixed_reference_files_match_processor_inputs
    probe cpu native_rate_audio_matches_diffusers
    probe cpu native_frame_rates_match_diffusers
  else
    test=image_conditioner_matches_transformers
  fi
  for backend in cpu auto vulkan; do probe "$backend" "$test" || exit 1; done
done
```

### 全长文本栈和空间分块

分片 14 到 24 包含所需的 50 个文本层。下面的组件测试可在 DiT 下载结束前运行。也可用同一方式测试单图和混合参考，先在各自目录生成相应的 50 层参考，再切换到 `image_conditioner_matches_transformers` 或 `mixed_conditioner_matches_transformers`。

```sh
(
  export H3_FIXTURES="$OUT/full-text"
  export H3_TEXT=$("$PY" -c 'import os,sys; print(os.pathsep.join(f"{sys.argv[1]}-{i:05}-of-00027.gguf" for i in range(14,25)))' "$G")
  ref conditioning --out "$H3_FIXTURES" --component text
  for backend in cpu auto vulkan; do probe "$backend" text_prefix_matches_transformers || exit 1; done
)
(
  export H3_FIXTURES="$OUT/tiles"
  ref components --out "$H3_FIXTURES" --component tiles
  for backend in cpu auto vulkan; do probe "$backend" spatial_tiles_match_diffusers || exit 1; done
)
```

对 Ref2VA 的前两个 DiT 块单独诊断时，设置 `H3_DIT="$ROOT/gguf/minimax-h3-ref2va-$FMT-00001-of-00027.gguf"`，用 `ref joint --prefix --variant ref2va --out "$H3_FIXTURES"` 生成参考。该诊断使用同样的文本输入，没有参考图，仅用于分离权重差异。真实 Ref2VA 请求需要视觉参考。

## 完整请求

每个样例独立使用一个目录。`exercise` 默认给 CLI 进程或 HTTP 套接字 5400 秒的超时。大画布或长调度可用 `--timeout 21600` 调整验证工具的等待时间，单位为秒。纯文本不需要视觉预处理。若分批加载原始参数，可先 `--stop 3`，随后在同目录依次 `--start 3 --stop 8`、`--start 8 --stop 13`，每次读取相邻分片，末次 `--start 48 --stop 50`。用 `FMT=source` 和单独目录再生成一次，即可报告权重量化带来的差异。

```sh
CASE="$OUT/t2va-$FMT"
ref joint --out "$CASE" --steps 2 --end-to-end
for backend in cpu auto vulkan; do
  for entry in cli http; do
    "$PY" -m tools.oracle.minimax_h3.exercise \
      --model "$H3_DIT" --oracle "$CASE" --entry "$entry" --compute "$backend" \
      --threads 8 --out "$OUT/t2va-$FMT-$backend-$entry" || exit 1
  done
done
```

`exercise` 读取 `joint --end-to-end` 产生的 `case.json`，将其中的分区和精度与首片 GGUF 元数据核对，并检查架构、分片序号与总数。然后运行真实 CLI 或只监听本机的临时 HTTP 服务器。每次使用新目录，写入 `out.log`、`trace.jsonl`、各检查点、`clip.mp4` 和 `result.json`。HTTP 每次先验证模型名、尺寸、流式请求和本地路径四项错误，再只发送一次有效请求。混合参考需先运行 `"$PY" -m tools.oracle.minimax_h3.media --out "$CASE"` 补齐无损媒体。两个入口都可以用 `--source 目录` 另报源权重相对 GGUF 的误差。

`--compute auto` 默认允许无设备回退。要验收 Auto 的设备路径，添加 `--require-device`。它要求实际的 Vulkan 线性投影和非零提交次数。严格 Vulkan 始终执行这项检查，并拒绝走 CPU 的线性投影。

将 `FMT` 改为目标格式后需要同步更新模型首片和对照目录。默认调度对照将 `--steps 2` 改为 `--steps 30`，执行 29 次联合 DiT。Ref2VA 的单图对照可独立运行以下命令。

```sh
CASE="$OUT/image-$FMT"
REF_MODEL="$ROOT/gguf/minimax-h3-ref2va-$FMT-00001-of-00027.gguf"
ref joint --variant ref2va --reference image --out "$CASE" --steps 2 --end-to-end
for backend in cpu auto vulkan; do
  for entry in cli http; do
    "$PY" -m tools.oracle.minimax_h3.exercise \
      --model "$REF_MODEL" --oracle "$CASE" --entry "$entry" --compute "$backend" \
      --threads 8 --out "$OUT/image-$FMT-$backend-$entry" || exit 1
  done
done
```

验证单请求限制时，在一个 FL2VA 请求已进入计算阶段后访问 `GET /health` 和 `GET /v1/models`，再向同一个 `/v1/videos/generations` 提交 `{"prompt":"A cat","references":[{"kind":"first","data":"!!"}]}`。前两项应为 200，重复生成应为 429。故意使用无效的图片数据便于检测请求是否绕过并发限制，空闲时应在解码阶段返回 400。

如需手动运行或复查已有的追踪，设置 `RMI_PARITY_TRACE` 为新的文件路径，`RMI_COMPUTE_TRACE=1`，`RMI_PARITY_FILTER=h3.ids,h3.text,h3.initial.video,h3.initial.audio,h3.positions,h3.tags,h3.refined,h3.latents.video,h3.latents.audio,h3.video.rgb,h3.audio.pcm`。执行 `"$PY" -m tools.oracle.minimax_h3.compare --trace "$TRACE" --oracle "$CASE" --mp4 "$MP4" --steps 2`，按样例设置 `--frames`、`--height` 和 `--width`。工具检查 MP4 两条流的帧数、尺寸、帧率、声道、采样率及音视频时长差，并解码 MP4 单列编解码损失。

| 样例 | conditioning | joint | 输入与目标 |
|---|---|---|---|
| 文本 | `--component text` | `--variant fl2va` | 32×32，22 帧 |
| 首或尾帧 | `--component vision --with-image` 后 `--component text --with-image` | `--variant fl2va --reference first` 或 `last` | 生成的 `reference.png` |
| 首尾帧 | 上述两次均改为 `--pair` | `--variant fl2va --reference both` | 分别使用 `reference.png`、`last.png` 两张不同的图片 |
| 参考图 | 与单帧相同 | `--variant ref2va --reference image` | `image`，`reference_image_short_edge=32` |
| 混合参考 | 两次均用 `--mixed`，再运行 `media` | `--variant ref2va --reference mixed --frames 39 --height 64 --width 32` | 依次为 `audio.wav`、带声 `clip.mkv` 和 `reference.png`。两个 short edge 均设为 32 |

可按表分阶段运行，或在相应 `joint` 参数后加 `--end-to-end`，自动完成图文编码和两路解码并生成 `timing.json`。分阶段运行时最后均执行 `components --component decode`，传入和 `joint` 相同的 `--steps`、`--frames`、`--width` 和 `--height`。Ref2VA 入口使用该分区的第一片。`--steps 3` 可检查一次非终点更新和一次终点更新。

单独检查首帧缩放时，给 `joint` 加上 `--end-to-end --reference first --resize-test`，使用默认的 32×32 目标画布。生成的 `source.png` 是 83×47 的渐变和棋盘格图，两个方向均需非整数缩放。参考实现用 Pillow Lanczos 得到 `reference.png`，再运行视觉处理器和视频 VAE。`exercise` 在 CLI 和 HTTP 上均传入原图，能同时检查缩放与后续生成。该用例应使用独立目录。

复查 Ref2VA 的非方形参考图时，改用 `--end-to-end --variant ref2va --reference image --resize-test`。`exercise` 将 `reference_image_short_edge` 设为 32。同一张 83×47 原图会对齐为 64×32，目标视频保持 32×32。参考处理器给出 12×24 的视觉网格，合并后为 72 个视觉 token。文本位置和视觉占位符均使用处理器给出的网格。请为此用例另选目录，避免混用 FL2VA 的方形参考图。

可将该用例的 `joint` 输出目录设为 `H3_FIXTURES`，沿用上文的 `H3_VISION`、`H3_TEXT` 和 `H3_TOKENIZER`，执行 `probe cpu image_conditioner_matches_transformers`。此测试读取已缩放的 `reference.png` 和 `tokens.json` 中的原始提示词，逐项核对视觉占位符、标签和 M-RoPE 三轴整数位置，再按容差核对文本隐藏状态。仅载入第 14 片时检查前三层，载入第 14 至 24 片时检查全部 50 层。

### 自定义调度参数

用非整数偏移和非默认种子复查两路时间。`joint` 把显式指定的偏移写入 `case.json`。`exercise` 通过 CLI 的 `--video-request -` 和 HTTP 请求体传递同一份 JSON。`replay` 从样例配置恢复偏移。未指定的偏移沿用模型默认值，已有对照目录仍可使用。

```sh
CASE="$OUT/decimal12-q8"
"$PY" -m tools.oracle.minimax_h3.joint --model-dir "$ROOT" --format q8_0 \
  --out "$CASE" --end-to-end --prompt '窗边的橘猫慢慢闭上眼睛。 A soft purr.' \
  --width 32 --height 32 --frames 22 --steps 12 --seed 123 \
  --flow-shift 4.3 --audio-flow-shift 1.7
for pair in cpu-cli auto-http vulkan-cli; do
  flag=
  if [ "$pair" != cpu-cli ]; then flag=--require-device; fi
  "$PY" -m tools.oracle.minimax_h3.exercise \
    --model "$ROOT/gguf/minimax-h3-fl2va-q8_0-00001-of-00027.gguf" \
    --oracle "$CASE" --entry "${pair#*-}" --compute "${pair%-*}" $flag \
    --threads 8 --timeout 18000 --out "$OUT/decimal12-$pair" || exit 1
done
```

### 自定义纯文本输入

`joint --end-to-end` 的默认提示词是 `A cat`。`--prompt` 接受多行字符串，保存在 `tokens.json` 中。`exercise` 从同一文件读取原文。以下命令采用[使用文档中的多行变量](../../../docs/usage/minimax-h3.md#提示词)和缩小的诊断画布，需先定义 `PROMPT`。长调度的参考和运行时推理都可能耗时数小时。

```sh
: "${PROMPT:?set PROMPT from the usage guide}"
CASE="$OUT/guided30-q8"
"$PY" -m tools.oracle.minimax_h3.joint --model-dir "$ROOT" --format q8_0 \
  --out "$CASE" --prompt "$PROMPT" --end-to-end --width 384 --height 256 \
  --frames 22 --steps 30 --seed 42
"$PY" -m tools.oracle.minimax_h3.exercise \
  --model "$ROOT/gguf/minimax-h3-fl2va-q8_0-00001-of-00027.gguf" \
  --oracle "$CASE" --entry cli --compute cpu --threads 8 --timeout 40500 \
  --out "$OUT/guided30-cpu-cli"
```

复现同一提示词的 124 帧检查时，给 `joint` 传 `--frames 124`，将 `CASE` 和输出目录换成新路径。给 `exercise` 设置 `--compute vulkan --timeout 72000`，并在命令前加 `RMI_ATTENTION_CHECK_TRACE=1`。这组输入每次去噪有 4,059 行，29 次去噪共 1,450 个联合注意力块。

### 用实际图片检查首尾帧

在 FL2VA 的 `joint --end-to-end` 后指定 `--reference first` 或 `last`，再用 `--keyframe` 提供一张与目标画布同尺寸的图片。`--reference both` 需要按首、尾顺序重复传入 `--keyframe`。每个样例使用一个新的空目录。以下命令用上一节 22 帧 CPU 样片的第一帧做 124 帧测试。

```sh
ffmpeg -nostdin -v error -i "$OUT/guided30-cpu-cli/clip.mp4" \
  -an -frames:v 1 "$OUT/start.png"
KEY_PROMPT="For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

$PROMPT"
CASE="$OUT/anchor124-q8"
"$PY" -m tools.oracle.minimax_h3.joint --model-dir "$ROOT" --format q8_0 \
  --out "$CASE" --prompt "$KEY_PROMPT" --end-to-end --reference first \
  --keyframe "$OUT/start.png" --width 384 --height 256 --frames 124 --steps 30 --seed 42
RMI_ATTENTION_CHECK_TRACE=1 "$PY" -m tools.oracle.minimax_h3.exercise \
  --model "$ROOT/gguf/minimax-h3-fl2va-q8_0-00001-of-00027.gguf" \
  --oracle "$CASE" --entry cli --compute vulkan --threads 8 --timeout 72000 \
  --out "$OUT/anchor124-vulkan-cli"
```

参考脚本将图片转成 RGB 并保存为 PNG，按顺序把这些输入文件的 SHA256 记入 `case.json` 的 `keyframe_sha256`。运行前，`exercise` 和 `replay` 都会检查对应文件，避免对照时把图片替换或调换顺序。压缩解码得到的像素可能因 FFmpeg 版本而不同，跨机器对照应使用同一组保存的 PNG。生成结果仍按下文的数值门槛检查。

### 长序列的单步检查

以下用较小的 160×128 画布触发长序列路径，文本、视频和双声道音频分别占 2、740 和 414 行。CPU 使用线程池并行处理注意力头。设备端在每次非因果联合注意力之后复查 9 个位置。开启 `RMI_ATTENTION_CHECK_TRACE` 可在 `out.log` 中查看 `keys=1156` 的复核结果。完整输出仍逐项与相同权重的 PyTorch 参考比较。

```sh
CASE="$OUT/pooled-q8"
"$PY" -m tools.oracle.minimax_h3.joint --model-dir "$ROOT" --format q8_0 \
  --out "$CASE" --prompt 'A cat' --end-to-end --width 160 --height 128 \
  --frames 124 --steps 2 --seed 42
for backend in cpu auto vulkan; do
  entry=cli
  if [ "$backend" = auto ]; then entry=http; fi
  RMI_ATTENTION_CHECK_TRACE=1 "$PY" -m tools.oracle.minimax_h3.exercise \
    --model "$ROOT/gguf/minimax-h3-fl2va-q8_0-00001-of-00027.gguf" \
    --oracle "$CASE" --entry "$entry" --compute "$backend" --threads 8 \
    --timeout 15200 --out "$OUT/pooled-$backend-$entry" || exit 1
done
```

## 直接对照原始权重

在同一组输入上可以分三次比较。第一次让 `exercise` 读取所选精度的 GGUF 参考，测量 Rust 实现误差。第二次把两份 PyTorch 结果互比，通过 `--source` 单列更换存储精度产生的误差。第三次将同一份 Rust 追踪直接对照原始权重的 PyTorch 输出，测量包含存储和计算影响的实际差异。第三种差异无法通过前两种误差简单相加得到。

例如，先按上文在 `FMT=bf16` 下完成一次纯文本 CPU CLI 请求。以下命令需要原始权重。使用子 shell 隔离参考格式设置。最后一条命令按相同数值门槛报告这次请求是否接近原始输出。低位量化可能显著改变生成结果，判断实现是否正确仍需使用相同权重的参考。

```sh
TRACE="$OUT/t2va-bf16-cpu-cli/trace.jsonl"
SRC="$OUT/t2va-source"
(FMT=source; ref joint --out "$SRC" --steps 2 --end-to-end)
"$PY" -m tools.oracle.minimax_h3.compare \
  --trace "$TRACE" --oracle "$OUT/t2va-bf16" --source "$SRC"
"$PY" -m tools.oracle.minimax_h3.compare --trace "$TRACE" --oracle "$SRC"
```

## 比较两个运行入口或后端

同一套权重、输入、种子和调度参数分别通过 PyTorch 对照后，还可以直接比较两份 Rust 追踪。以下命令复用上面的纯文本输出，第一组只切换入口，第二组只切换计算策略。相对误差以 `--peer-trace` 为基准。两个文件分别检查顺序、形状、时间窗口和有限性。较长的请求应提供对应的 `--steps`、`--frames`、`--width` 和 `--height`。

```sh
BASE="$OUT/t2va-$FMT-cpu-cli/trace.jsonl"
for peer in cpu-http vulkan-cli; do
  "$PY" -m tools.oracle.minimax_h3.compare \
    --trace "$OUT/t2va-$FMT-$peer/trace.jsonl" --peer-trace "$BASE" || exit 1
done
```

两次执行可能共享同一个实现错误，因此跨入口和跨后端比较只作为补充。测量存储精度的影响时，使用 `--oracle` 和 `--source` 分别指定两份独立计算的参考。

## 固定每一步的输入

长调度里，上一步的数值差异会进入下一步。可以用 `replay` 区分一次更新的偏差和多步累计偏差。`--oracle` 指向原始 `joint --end-to-end` 输出，`--run` 指向对应 `exercise` 的完整目录。下面以纯文本请求为例，多步时同时换成对应的两个目录。

```sh
"$PY" -m tools.oracle.minimax_h3.replay --model-dir "$ROOT" \
  --oracle "$OUT/t2va-$FMT" --run "$OUT/t2va-$FMT-cpu-cli" \
  --report "$OUT/t2va-$FMT-replay.json"
```

工具先检查分区、精度、输入和追踪布局，重新计算整段对照 `trajectory`。在 `fixed_input` 中，Diffusers 使用 Rust 输出的第 50 层文本特征、位置和本次更新前的音视频潜变量，重新计算文本细化、全部 50 个联合块及双调度器更新。两个解码器单独接收 Rust 的最终潜变量。每步使用副本，回放结果不会写回原始追踪或参考目录。两组误差使用相同判据，任一超限都会在写出诊断报告后返回非零状态。回放不计入整模通过次数。

### 只替换第一次更新的结果

在纯文本请求上，`--carry-first` 可以检查第一次更新的差异传播到了哪些后续步骤。将 `CASE` 和 `RUN` 指向同一请求的独立参考和 Rust 运行目录，至少使用三个调度点。

```sh
"$PY" -m tools.oracle.minimax_h3.replay --model-dir "$ROOT" \
  --oracle "$CASE" --run "$RUN" --carry-first --report "$OUT/first-update.json"
```

这个控制实验只在第二次更新前注入 Rust 的两组潜变量。文本、位置、调度及其后各步和解码均由 PyTorch 计算。`carry_first` 中的第 1 步记录注入值本身的误差。报告仍保留独立运行的 `trajectory`，两者中有任何一项超限都会返回非零状态。控制实验不计入整模验收。

## 判据

`compare.py` 要求检查点完整、有序、元素数一致、数值有限。还会根据输入 token 数、各模态的行宽以及视频尺寸、帧数独立复算文本特征、联合位置、各次更新和 PCM 的长度，检查生成区域按双声道音频、视频的顺序排列。拼接 RGB 前根据请求的尺寸和帧数校验每个解码窗口，前面的窗口各输出 17 帧，最后一个窗口输出 22 帧。离散 token、标签、索引、形状、分片哈希按精确值检查。浮点和有损路径报告最大绝对差、RMSE、相对 RMSE 和余弦相似度。相对 RMSE 为差值 L2 范数除以参考 L2 范数，分母下限 `1e-12`。

| 检查点 | 同存储精度参考下的门槛 |
|---|---|
| 联合位置 | 最大绝对差 ≤ 2×10⁻⁴ |
| 文本、refiner、初始噪声与逐步潜变量 | 相对 RMSE ≤ 0.005，余弦 ≥ 0.9999 |
| 视频压缩前的 RGB 浮点值 | 值域 [0,1]，整段和每一帧的 RMSE 均 ≤ 0.02 |
| AAC 编码前的立体声 | 整段、左声道和右声道的相对 RMSE 均 ≤ 0.03 |

`pixels.worst_frame` 为误差最大的帧索引，从 0 开始。`pixels.max_frame_rmse` 给出该帧误差。`pcm.channel_rel_rmse` 按左右声道排列。这些检查在 H.264 和 AAC 压缩之前执行，`storage_delta` 和 `codec_delta` 仅描述存储和编解码的影响。

检查 MP4 时，`ffprobe` 给出的音视频起点差、时长差、终点差以及视频时长与帧数除以 24 的差值都必须在一帧（1/24 秒）内。解码为原始样本会丢弃时间戳，因此在解码前单独检查两条轨道的时间轴。

有参考条件时，音视频潜变量在各自流的开头保留冻结的参考行。`measurements` 按输出时长和尺寸推算生成行数。对含参考行的流，完整张量、前段参考行（`conditioning`）和后段生成行（`generated`）都须通过同一组门槛，避免较长的一段掩盖另一段的偏差。读取追踪时还会逐步对照本次请求的初始参考行，按同一浮点容差检查这些行是否保持不变。

`--source <原始参数参考目录>` 单列存储精度造成的差异。两组参考的 token ID 和模态标签须相同。位置与生成部分的初始噪声须满足上表误差限。冻结的参考行可以包含不同精度 VAE 的编码结果。`storage_delta` 也分区记录参考权重与源参数的差异。浮点存储误差不参与同权重实现误差判定。RGB8、H.264、AAC、FP16 后验和量化均有舍入或损失。不要求文件、浮点量或媒体逐位相等。

### 视觉编码的舍入敏感性

用同一份权重和参考媒体，把视觉编码器及其输入改用 FP64，视觉输出回到 FP32 后继续运行原来的文本编码、联合去噪和两个 VAE。分别写入独立目录。`exercise` 会拒绝把 `--vision-fp64` 的结果用作正常验收基准。

```sh
for precision in fp32 fp64; do
  set -- --variant ref2va --reference mixed --frames 39 --height 64 --width 32
  if [ "$precision" = fp64 ]; then set -- "$@" --vision-fp64; fi
  ref joint "$@" --steps 3 --end-to-end --out "$OUT/mixed-$precision"
done
"$PY" - "$OUT" <<'PY'
from pathlib import Path
import sys
from tools.oracle.minimax_h3.compare import measurements, reference

root = Path(sys.argv[1])
keys = ["vision.merged", "text.50", "refined", "latents.video.0", "latents.video.1", "latents.audio.1"]
control = {key: reference(root / "mixed-fp64", key) for key in keys}
for key, scores in measurements(control, root / "mixed-fp32", frames=39, height=64).items():
    print(key, scores.get("generated", scores)["rel_rmse"])
PY
```
