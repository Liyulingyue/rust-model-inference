# ACE-Music-V1-Flash 转换器

把官方发布的五个 safetensors 组件转成一个 `general.architecture = "ace_music"`
的 GGUF 包。契约、pin 与验收门在
[tools/oracle/ace_music](../../oracle/ace_music/README.md)。

## 用法

```bash
python tools/converter/ace_music/convert_ace_music.py \
  --root models/ACE-Music-V1-Flash \
  --out models/ACE-Music-V1-Flash/ACE-Music-V1-Flash-bf16.gguf \
  --quant bf16
```

`--quant` 只作用于 **LM 与草稿器**的矩阵（`f32` / `f16` / `bf16` / `q8_0` /
`q4_k` / `q6_k`）。DiT 恒为 BF16、解码器恒为 F32，理由见下。

转换器**拒绝覆盖**已存在的输出文件，也会先写 `.gguf.partial` 再改名。

## 输入

| 组件 | 文件 | 张量数 |
| --- | --- | --- |
| `lm` | `lm/model.safetensors` | 320 |
| `loop` | `lm/loop/weights.safetensors` | 3 |
| `dit` | `dit/weights.safetensors` | 1003 |
| `decoder` | `decoder/weights.safetensors` | 76 |
| `drafter` | `drafter/model.safetensors` | 64 |

外加六份 config 与 LM 的 tokenizer / chat template。**张量清单必须逐条对上**：
多一个、少一个、形状或 dtype 不符，转换直接失败（不会静默少一个权重）。

## 输出的命名

一个文件、五个命名空间：

| 命名空间 | 内容 |
| --- | --- |
| `lm.` | Qwen3.5 主干：`lm.blk.{i}.attn_qkv.weight` / `ssm_alpha` / `ffn_gate` …，`lm.token_embd.weight`，`lm.output_norm.weight` |
| `loop.` | `loop.projection.weight`、`loop.log_a`、`loop.dt_bias` |
| `dit.` | `dit.model.blk.{i}.…`（主塔）、`dit.prompt_encoder.blk.{i}.…`、`dit.lyrics_encoder.blk.{i}.…`，以及主塔自己的嵌入与投影（`dit.model.flow_head.weight` 等） |
| `decoder.` | `decoder.decoder_stream.{i}.conv1.weight` 等 |
| `drafter.` | `drafter.blk.{i}.attn_q.weight` 等（Qwen3 命名，无输出门） |

LM 与两座文本塔用 **Qwen3.5 主干命名**，引擎可以直接用现成的
`models::qwen35` 主干加载（配一个前缀视图，见 `models::diffusion::dreamx::text`）。
草稿器是普通 Qwen3 栈，用 Qwen3 命名。

LM 的输出头与词嵌入 **不复制**：`tie_word_embeddings` 为真，引擎回落到
`lm.token_embd.weight` 即可，省下 1.15 GB。

## 两条约定

* **GGUF 的维度是反的。** torch 的 `[n_out, n_in]` 线性在 GGUF 里声明为
  `[n_in, n_out]`，字节保持 torch 顺序 —— 在 ggml 的 `ne[0]` 连续布局下正好
  等于转置。所以转换器 **不转置任何矩阵**，只反转声明的维度。
* **只有一处数值变换。** `linear_attn.A_log` 写成 `ssm_a = -exp(A_log)`：
  主干算的是 `softplus(dt) · ssm_a`，于是衰减为 `exp(-softplus(dt)·exp(A_log))`。

其余 1-D 规范张量（norm、bias、`ssm_dt.bias`、`ssm_a`、深度卷积）统一 F32 ——
主干就是通过 F32 路径读它们的。

## 量化策略

| 组件 | 策略 | 理由 |
| --- | --- | --- |
| `lm` / `drafter` | 跟随 `--quant` | 普通 LM 阶段 |
| `dit` | 恒 BF16 | 流匹配采样器每一步都放大权重噪声；`tools/converter/yue2` 的 NAR 流也是这么留的 |
| `decoder` | 恒 F32 | 卷积栈是频谱路径的数值瓶颈 |

## 测试

```bash
python -m pytest tools/converter/ace_music/test_convert_ace_music.py -q
```

测试用一份**缩小过 config 的合成 checkpoint**跑完整条链路，再把 GGUF 读回来
核对命名空间、类型与 `ssm_a` 的符号；另有一条测试拿 pin 的 release config
核对真实发布版的张量数（320 / 3 / 1003 / 76 / 64）。
