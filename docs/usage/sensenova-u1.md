# SenseNova-U1.6-8B-MoT 用法

[SenseNova-U1.6-8B-MoT](https://www.modelscope.cn/models/SenseNova/SenseNova-U1.6-8B-MoT-GGUF)
是像素空间 flow-matching 文生图模型：单一 GGUF 内含 Qwen3-8B 双分支主干
（und / mot_gen）、两套视觉 embedding 塔与 ConvDecoder 像素头，**不需要单独的
VAE 或文本编码器**。图像编辑（`--image` / `--reference`）与 think 模式尚未接入。

实现契约（结构、张量清单、采样时间表）见
[SENSENOVA_U1](../develop/SENSENOVA_U1.md)，参考实现与逐项实测见
[Oracle 验证](../../tools/oracle/sensenova_u1/validation.md)。

> 共用前置：`cargo build --release --bin rust-model-inference`。

## 1. 准备权重

官方 GGUF 直读（Q4_0 / Q6_K / Q8_0）；F16 / F32 由本仓库转换器产出。

| 档位 | 大小 | 说明 |
|---|---:|---|
| Q8_0 | 20.7 GB | sha256 `097ca40a…4806`；**只有 1116 个张量中的 589 个被量化**，其余 527 个（embedding、norm、conv、timestep MLP）保持全精度，权重本身就要约 21 GB RSS |
| Q6_K | 16.6 GB | 未实跑 |
| Q4_0 | 12.3 GB | 未实跑 |

**tokenizer 必须和 `--model` 同目录**（`vocab.json` + `merges.txt`，BPE，基础词表
151643 + 293 追加词）；引擎从 `--model` 所在目录读取，不接受单独的 tokenizer 参数。

## 2. CLI 生成

```bash
cargo run --release --bin rust-model-inference -- \
  --model "$MODEL_DIR/SenseNova-U1.6-8B-MoT-Q8_0.gguf" \
  --prompt "A studio photograph of a red apple on a white table, soft daylight." \
  --width 512 --height 512 --steps 4 --cfg 4.0 --seed 42 \
  --out apple.png
```

PNG 原子写出；`--out` 已存在且未给 `--overwrite` 时报错。进度信息打到 stderr：

```
[sensenova_u1] 512x512 steps=4 cfg=4 seed=42 -> apple.png in 110.6s
```

## 3. 选项速查

| 选项 | 用途 | 默认 |
|---|---|---|
| `--model` | 统一 GGUF（目录内还需 `vocab.json` + `merges.txt`） | 必填 |
| `--prompt` | 文生图提示词 | 必填（非空） |
| `--out` | 输出 PNG 路径 | 必填 |
| `--width` / `--height` | 输出尺寸 | `1024` / `1024` |
| `--steps` | 采样步数，`1..=1000` | `50` |
| `--cfg` | CFG 尺度，有限且 `>= 1` | `4.0` |
| `--seed` | 随机种子（非负） | `42` |
| `--compute` | `cpu` / `auto` / `vulkan` | `cpu` |
| `--overwrite` | 允许覆盖已存在的输出 | 关 |

`--compute auto` / `vulkan` 只把线性投影放到设备，其余算子仍在 CPU（混合执行，
不是常驻设备实现）。

## 4. 已确认的限制

| 范围 | 行为 |
|---|---|
| `--image` / `--reference` | 加载前报错：图像编辑未实现，目前只接文生图 |
| `--negative-prompt` | 加载前报错：CFG 用固定空串负分支 |
| `--vae` / `--text-encoder` / `--mmproj` | 加载前报错：单 GGUF 模型，视觉塔与解码头都在 GGUF 内 |
| `--embedding` / `--rerank` / `--jev` / `--tts` / `--yue2` / `--dreamx` / `--astronex` | 加载前报错 |
| `--audio` / `--video` / `--ref-audio` / `--ref-text` | 加载前报错 |
| `--max-tokens` / `--temp` / `--top-k` / `--top-p` / `--thinking` / `--language` / `--lyrics` / `--dump-logits` / `--bench` | 加载前报错 |
| `--components` | 加载前报错（该参数属于 LongCat 判别器） |
| HTTP `POST /v1/images/generations` | 本模型未接入 |
| Q4_0 / Q6_K | 仅转换就绪，未做实跑验证 |

## 5. 覆盖矩阵与性能对标

固定官方 GGUF（Q8_0）与官方 oracle `d2d9bd1`。

### 5.1 覆盖矩阵

实测记录见 [validation.md](../../tools/oracle/sensenova_u1/validation.md)。维度：权重格式 × CPU / Auto / Vulkan × CLI / HTTP。

| 权重 | Load | CPU | GPU auto | GPU vulkan | CLI | HTTP |
| --- | --- | --- | --- | --- | --- | --- |
| `Q8_0`（官方发布） | 通过 | **通过 43.83 dB** | **通过 42.31 dB** | **通过 42.31 dB** | 已验证 | 未接线¹ |
| `Q6_K` | 通过 | 未运行 | 未运行 | 未运行 | 未运行 | 未接线¹ |
| `Q4_0` | 通过 | 未运行 | 未运行 | 未运行 | 未运行 | 未接线¹ |
| `F16`（自建转换器） | 通过 | **通过 50.86 dB** | 未运行 | 未运行 | 已验证 | 未接线¹ |
| `F32`（自建转换器） | 通过 | 通过（latent rel 2.2e-5） | 未运行 | 未运行 | 已验证 | 未接线¹ |

¹ HTTP 未接线：server 的图像后端按权重挑选，本模型未注册到
`POST /v1/images/generations`（P-JiT / Z-Image / ERNIE-Image 已接）。

**Vulkan 是混合 offload**：只有线性投影上设备（`Weight::from_quantized` 给每个
linear 包一层 `VulkanKernel`），attention / RoPE / norm / ConvDecoder / 采样留主机。
本架构没有完整设备路径。

### 5.2 性能对标

512×512, 4 步, cfg 4, seed 42, Q8_0, 48 核 + 2×Ada Lovelace 架构的机器：

| 实现 | 墙钟 | vs oracle |
| --- | --- | --- |
| Oracle（torch CPU, f32） | 123.9 s | — |
| Rust CPU（Q8_0 快路径） | 110.6 s | 43.83 dB |
| Rust CPU（F16 GGUF） | 397.5 s | 50.86 dB |
| Rust GPU `--compute auto` | 188.8 s | 42.31 dB |
| Rust GPU `--compute vulkan` | 273.0 s | 42.31 dB |

GPU 在这台核多的机器上更慢：每次运行约 5000 次**小** GEMM（4 步 × 2 CFG 分支 ×
42 层 × ~7 个线性 + 两个视觉塔 + ConvDecoder），每次都要付一次 host↔device
往返，在 48 核主机上比 GEMM 本身还贵。GPU 路径的价值在**核少**的机器。

### 5.3 精度细节

512×512 / 4 步 / cfg 4 / seed 42 的对拍：同权重（F32 GGUF，双方同源）逐步 latent
相对误差 `4.2e-7 → 2.2e-5`，最终 latent 相对误差 `2.2e-5`。张量契约 1115/1115
一致（唯一未读的是 `lm_head`，T2I 不产生 logits）。

> 早期「图像对不上」的结论是误判：根因是移植侧的**布局 bug**（pixel→patch
> 重排用了 `PATCH_SIZE` 而非 `TOKEN_SIDE`，PNG 写出把通道优先图像当成交错
> RGB 读），不是激活量化问题。定位过程与被推翻的假设见
> [validation.md](../../tools/oracle/sensenova_u1/validation.md)。

## 6. 相关文档

- [SENSENOVA_U1](../develop/SENSENOVA_U1.md) — 适配契约（结构、张量、采样）
- [Oracle README](../../tools/oracle/sensenova_u1/README.md) — 官方参考实现与复现命令
- [validation.md](../../tools/oracle/sensenova_u1/validation.md) — 逐项实测与根因
