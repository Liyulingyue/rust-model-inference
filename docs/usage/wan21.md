# Wan2.1-T2V-1.3B（Experimental）

文生视频模型。一个 GGUF 包含 umT5-XXL、tokenizer、1.3B DiT 和因果 VAE 解码器。现有 CLI 和 HTTP 服务都输出 H.264 MP4。需要 PATH 上有带 `libx264` 的 ffmpeg。

**默认的 832×480、81 帧、16 fps、50 步尚未完成端到端验证。** 九种格式均验证过 16×16、5 帧。96×64、9 帧的官方参考对照覆盖 F32 CPU 和 Q4_K Auto、严格 Vulkan。块量化会改变生成结果。[验证范围和同机耗时](../../tools/oracle/wan21/validation.md)

## 准备权重

从固定的 ModelScope 快照转换成 GGUF。可选 F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q4_K、Q5_K 和 Q6_K。下方示例使用 Q4_K，按[下载和转换](../../tools/converter/wan21/README.md)操作时设置 `WAN_FORMAT=q4_k`。

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

MODEL=models/Wan2.1-T2V-1.3B/gguf/Wan2.1-T2V-1.3B-q4_k.gguf
target/release-fast/rust-model-inference --model "$MODEL" \
  --prompt 'A red kite in the wind.' --negative-prompt blur \
  --width 96 --height 64 --video-frames 9 --fps 16 \
  --steps 4 --cfg 5 --video-solver unipc --video-shift 5 --seed 42 \
  --compute auto --threads 8 --out kite.mp4
```

宽高必须是 16 的倍数，单边最多 832 像素，总面积最多 399,360 像素。帧数为 1–81 内的 `4n+1`。长片的自注意力覆盖整段视频，耗时和内存随着画布及帧数增长。

| 参数 | 默认和范围 |
|---|---|
| `--video-solver` | 默认 `unipc`。`dpm++` 仅验证过 [F32 权重、CPU 推理的 CLI 和 HTTP](../../tools/oracle/wan21/reports/dpm/f32-cpu.json) |
| `--video-shift` | 5，范围 0.01–100 |
| `--cfg` | 5，有限非负数 |
| `--steps` / `--fps` | 50 / 16，范围 1–100 / 1–60 |
| `--seed` | 0，CLI 范围 0–2⁶³−1 |
| `--negative-prompt` | 省略或传空串时用官方负面提示词。正负提示词各限 64 KiB UTF-8，tokenizer 截断到 512 tokens |
| `--noise` | 可选小端 F32 文件，布局为 `[16, (frames−1)/4+1, height/8, width/8]`，适用于复现固定输入 |
| `--overwrite` | 允许替换已有的 MP4 |

`--compute cpu` 使用原生 Rust SIMD 和线程池。`auto` 在有设备时混合执行，也可回退 CPU。`vulkan` 要求可用的物理设备，并要求 DiT 注意力和线性投影走设备。

严格 Vulkan 模式下，CLI 和 HTTP 服务在加载模型时会打印一次 `backend=partial arch=wan21`。umT5 相对位置偏置注意力、RoPE、归一化、采样器和张量布局在 CPU 上执行。VAE 卷积和注意力由共享分发选择后端，严格模式还会在 CPU 上核对设备卷积：**每种形状只核对一次**（设备若卷积算错，每次都会错，核对一次就够；Wan 的 VAE 解码器有 230 次卷积，逐次核对会把设备的收益吃光），抽样规模也压到 4 096 个元素（装得下的输出仍然逐个穷举）。`RMI_COMPUTE_TRACE=1` 记录投影、DiT 注意力和 Vulkan 提交计数。`RMI_WAN_STEP_TIME=1` 把去噪的每一步拆开：自注意力、交叉注意力、投影与主机侧各占多少，投影里还单列出 GELU 多少（FFN 的中间量留在设备上之后，**默认档上主机侧的 GELU 是 0 s**，那 22 s 现在在设备的投影里；VAE 解码器里主机与设备之间来回搬的数是另一块，两处见 `docs/develop/TODO.md` TODO-151）。同一个开关还打印解码器里的分段：`[WAN-VAE-PROFILE]`（解码器各段）、`[CONV-PROFILE]`（卷积的写进设备、提交与等待、读回）、`[CHECK-PROFILE]`（投影的输入检查、主机加 bias、整组提交）与 `[PROJECT]`（每种形状的投影各占多少）。

⚠️ **线程数**：默认档上主机侧的那几段是**设备闲着的**，所以给模型的线程数比语言模型
解码那一档多更好：本机（20 核）上 `--threads 16` 比 `--threads 8` 让 21 帧口径的一步从
42.9 s 降到 38.4 s、默认档（81 帧）的墙钟从 363.06 s 降到 355.01 s，成片不变。CLI
的默认是 8（`DEFAULT_THREAD_CAP`，按语言模型解码的曲线定的），要吃满一台大机器得
自己传 `--threads`。
⚠️ **FFN 的中间量留在设备上之后**（§4.77），去噪那段的线程数影响变小了（主机侧的
激活没有了），线程数主要还影响解码器那一段。

## HTTP

```sh
target/release-fast/rust-model-server --model "$MODEL" \
  --compute auto --threads 8 --host 127.0.0.1 --port 8080

curl --fail-with-body http://127.0.0.1:8080/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A red kite in the wind.","negative_prompt":"blur","width":96,"height":64,"frames":9,"fps":16,"steps":4,"guidance":5,"shift":5,"seed":42,"solver":"unipc"}' \
  -o kite.mp4
```

成功返回 `200` 和 `Content-Type: video/mp4`。服务可用同名 CLI 选项配置生成默认值，JSON 字段可覆盖默认值。 `model` 可省略，提供时使用 `GET /v1/models` 列出的 ID。 `seed` 可取 0–2⁶⁴−1。几何、提示词或采样参数不合法时返回 400，JSON 字段类型或枚举值异常时返回 422。每进程同时生成一个视频，忙时返回 429。

该 checkpoint 的能力为文生视频。视频文件一次返回，协议无流式帧，模型也无供 JEV 使用的候选评分输出。
