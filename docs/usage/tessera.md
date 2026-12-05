# Tessera-small 用法

16×16 RGBA 像素画生成与局部重绘。单文件 GGUF 同时打包 CLIP ViT-B/32 文本塔、512 色调色板与 2+8+2 双向去噪 Transformer；不需要单独的 `--text-encoder` 或 `--vae`。CLI 与 `POST /v1/images/generations` 都能用，逐步预览走 CLI 的 `--preview-dir` 或 HTTP 的 SSE。模型实现见 `src/models/tessera`，权重准备与逐项复现见[复现说明](../../tools/oracle/tessera/README.md)。

## 1. 权重

| 组件 | 来源 | 校验 |
|---|---|---|
| Tessera-small EMA、配置、调色板 | ModelScope `thejagstudio/tessera-small@f8663fba85fa71952b7727f373141df7d21fc9d7` | `tessera-small-fp16.pt` 95,254,426 字节，SHA256 `772a289de232950bc411bbfeaa4d60c320450b04cf5b7d8280c9c0b36880fec3` |
| OpenAI CLIP ViT-B/32 | ModelScope `openai-mirror/clip-vit-base-patch32@5587187bcb3a57301519ced320b42d3c4827897d` | `pytorch_model.bin` SHA256 `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` |

单文件 GGUF 由 `tools/converter/tessera/convert.py` 产出，支持 **F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K** 九档。模型与作者参考实现是 CC BY-NC 4.0，CLIP 是 OpenAI MIT。

## 2. CLI

```sh
target/release-fast/rust-model-inference \
  --model "$ASSETS/tessera-small-f16.gguf" \
  --prompt 'golden crown with blue gems' --seed 17 \
  --out sprite.png
```

| 选项 | 说明 |
|---|---|
| `--steps N` | 解码步数，默认 16，范围 1–256 |
| `--cfg N` / `--guidance N` | 引导强度，同一个含义，只给其一 |
| `--temperature F` | 采样温度 |
| `--input pixel-options.json` | 局部重绘画布与采样开关（见下） |
| `--num-samples N` | 同一提示词生成 N 张，共享一条随机数流 |
| `--preview-dir DIR` | 每个采样步写一张 RGBA 预览 |
| `--overwrite` | 覆盖已存在的输出与预览 |

### 预览与终图不是一回事

预览画的是该步每个像素的**最高概率颜色**；最终图保留**按置信度逐步提交的采样颜色**，两者不一定相同。预览文件名由 `--out` 的文件名决定（`<名字>-step-<步号>-<序号>.png`），所以同一预览目录不能重复写入同名文件：输出与预览默认都不覆盖既有文件，重名时报 `Output already exists`，加 `--overwrite` 才覆盖。

### 局部重绘

`--input` 接受一个 pixel-options JSON，其 `canvas` 是 256 项行优先数组：`null` 标出要重绘的像素，0–511 的调色板 ID 或 `[r,g,b,a]` 保留像素。ID 0 表示透明；RGBA 里 alpha 小于 128 的像素映射为透明，其他颜色取 OKLab 距离最近的不透明调色板项。

## 3. HTTP

```sh
curl -sS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"golden crown with blue gems","size":"16x16","seed":0}'
```

`prompt` 可以是字符串或字符串数组；`n` 是每个提示词的图数（单次请求最多 16 张），`data` 按提示词顺序排列。批次共享同一条随机数流，每一步先为整批抽颜色、再为整批抽位置。`stream=true` 走 SSE，`image.preview` 事件带 `step` / `total_steps` / `phase` / 图像序号 `index` 与 base64 PNG。局部重绘用 `pixel_options` 传与 CLI 相同的对象。

## 4. 精度档的已知差异（重要）

| 精度 | 与作者同档 PyTorch 参考的差异 |
|---|---|
| F32 / F16 / BF16 | **逐像素相同**（256/256），RGB RMSE 0.0000、alpha IoU 1.0000 —— 跨机器、跨后端都一样 |
| 量化档（Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K） | 会改变部分像素，**同一 seed 下 CPU 与设备输出也可能不同**，而且偏差幅度**随宿主 ISA 变化** |

量化档的偏差随宿主变化有具体原因：`main` 的 #256 给 Q4_0 加了一条 **x86 主机快路径**（`src/vulkan/ops.rs`：`format == GpuWeightFormat::Q4_0 && has_avx2_fma()`，把激活缩放前置到 FMA 之前），**ARM 上不触发**。实测（Intel x86 + AVX2/FMA，seed 0、16 步，对照作者同档 PyTorch 参考）：

| 精度 | 后端 | 相同像素 | RGB RMSE | alpha IoU |
|---|---|---:|---:|---:|
| F16 | cpu / vulkan | 256/256 | 0.0000 | 1.000000 |
| Q8_0 | vulkan | 243/256 | 12.1122 | 1.000000 |
| **Q4_0** | **vulkan** | **148/256** | **53.6854** | **0.819767** |
| Q4_K | vulkan | 195/256 | 20.7598 | 1.000000 |
| Q6_K | vulkan | 245/256 | 18.3033 | 0.993789 |

同一个 Q4_0 设备档在作者的 M3 Max（ARM64）上是 198/256、alpha IoU 0.9647。**IoU 0.82 意味着透明区域本身都对不上**（Q4_0 设备档透明像素 113 vs 参考 86），对 16×16 sprite 是结构级差异，不是「颜色偏一点」。

实用影响：量化档照样出合理可用的 sprite，且**同一台机器上同 seed 完全确定**（同机连跑两次 256/256 逐像素相同）；受影响的只有两件事 —— **跨机器复现**（同一权重同 seed，ARM 机与 x86 机出不同的图）与**按参考核对**。九档的逐档数据见[设备矩阵](../../tools/oracle/tessera/device.md)与[默认 16 步矩阵](../../tools/oracle/tessera/full_steps.md)，作者 M3 Max 上的原始数字见[验证矩阵](../../tools/oracle/tessera/validation.md)。

## 5. 设备分工

`--compute cpu` 走 SIMD 投影与 CPU attention；`--compute auto` 与 `--compute vulkan` 把 CLIP 与去噪器的投影提交到设备（本机 F16 16 步实测 `cpu=0 vulkan=1840`），两者输出逐像素相同。`auto` 在没有可用设备时明确回退到 CPU 并给出与正常 CPU 路径逐像素相同的结果；`--compute vulkan` 在没有设备时明确报错而不是静默退回。

## 6. 相关文档

- [复现说明与固定资产](../../tools/oracle/tessera/README.md) —— 权重校验、转换步骤、oracle 脚本
- [验证矩阵](../../tools/oracle/tessera/validation.md) —— 九档 × 三策略的 CLIP 与 logits 门槛
- [设备矩阵](../../tools/oracle/tessera/device.md) —— 各精度的设备投影与误差
- [默认 16 步矩阵](../../tools/oracle/tessera/full_steps.md) —— 与作者 PyTorch 的逐档采样对照
- [开发总览](../develop/SUPPORTED_MODELS.md) —— 模型清单与分层口径
