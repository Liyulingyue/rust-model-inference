# Unlimited-OCR-2 用法

Unlimited-OCR-2 是单页 / 多页 OCR 模型：MoE 64 expert top-6 + shared expert，
hidden 1280，24 层（11 attention / 13 shortconv，5 个 SWA 层），1024 base，
greedy 解码。

> 共用前置：`cargo build --release --bin rust-model-inference`。
> 审阅报告（Oracle 对拍、CPU/GPU 分发、多精度转换）见
> [UNLIMITED_OCR_2_REVIEW](../develop/UNLIMITED_OCR_2_REVIEW.md)。

## 1. 准备权重

官方权重来自 ModelScope `PaddlePaddle/Unlimited-OCR-2`，revision
`7eadb7cd7afe660602040524eab37c8a9b91fe53`：

```sh
models/.venv/bin/modelscope download --model PaddlePaddle/Unlimited-OCR-2 \
  --revision 7eadb7cd7afe660602040524eab37c8a9b91fe53 \
  --local_dir models/Unlimited-OCR-2
```

| 文件 | 大小 |
|---|---:|
| `model-00001-of-00002.safetensors` | 4,998,430,312 B |
| `model-00002-of-00002.safetensors` | 1,689,875,264 B |

`--model` 可以直接给这个官方 safetensors 目录，也可以给本仓库转换出的
`unlimited-ocr` GGUF。转换器
`tools/converter/unlimited_ocr/convert.py` 支持 `bf16 / f16 / f32 / q8_0 /
q4_k / q6_k` 六种格式。

## 2. 单页 OCR

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Unlimited-OCR-2 \
  --image page1.png \
  --out result.txt --overwrite
```

文本写到 `--out`（stdout 亦可）。`--out` 已存在时不加 `--overwrite` 会报
`Publish output to …: File exists (os error 17)`。

## 3. 多页 OCR

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Unlimited-OCR-2 \
  --image page1.png --reference page2.png \
  --out result.txt --overwrite
```

页数上限 1..=128；每页 token 上限 20000，超出时强制结束该页。第二页输出形如
`<PAGE><BLOCK>title<LEVEL2>…<FORK>PAGE TWO`。

## 4. 选项

| 选项 | 用途 | 默认 |
|---|---|---|
| `--model` | 官方 safetensors 目录或 `unlimited-ocr` GGUF | 必填 |
| `--image` | 首页图片 | 必填 |
| `--reference` | 后续页（可重复） | 无 |
| `--prompt` | 附加提示 | 无 |
| `--max-tokens` | 输出 token 上限 | 模型自带 |
| `--max-context` | KV cache 容量上限 | 8192 |
| `--out` / `--overwrite` | 输出路径 / 允许覆盖 | 关 |
| `--compute` | `cpu` / `auto` / `vulkan` | `cpu` |

## 5. HTTP

作者自带的 `check_http.py` 本机跑 **11 项全 PASS**：

| 用例 | 状态 |
|---|---|
| `temperature` / `top_p` / `enable_thinking` / `max_tokens` / `no_image` | 400，消息逐条正确 |
| `concurrent` | 429，`Another generation is running; retry after it completes` |
| `chat` / `anthropic` / `chat_sse` / `responses` | 200 |
| `count_tokens` | 200，`input_tokens: 279`（与作者记录的 `prompt_tokens = 279` 一致） |

服务端 JEV 路由对 OCR 后端返回 unsupported-backend。

## 6. 已确认的数值与精度

| 范围 | 结果 |
|---|---|
| Oracle 对拍 | 本机 3040 个单页检查点全部通过（最大 peak-relative `0.00009388`，门槛 `0.002`） |
| 官方实现 | 12 个 `.py`/`.json` 的 SHA + 2 个权重 SHA 全部匹配 `tools/oracle/unlimited_ocr/verify.py` 里 pin 的值；oracle 从不改官方实现，只用运行时 hooks |
| 单页 128 token | 与作者记录的 110 个 token ID **逐字节相同**（含全部页面坐标） |
| 多页 256 token | 与作者记录的 212 个 token ID **逐字节相同**（注：对作者 commit 里那张已删除的 PNG 跑的；换成生成的页面后文字相同、坐标位移 1–3 px） |
| 精度档 | bf16 / f16 / f32 / q8_0 / q4_k 都已实测；f16 与 bf16 **逐字节相同**（BF16 的 8 位尾数落在 F16 的 10 位尾数里且不溢出）；q8_0 / q4_k 文字相同、1 个框位移 1 px |
| 量化范围 | 量化只作用于对齐的 2-D `.weight` 矩阵，convolution / position / 向量保持源类型——导出是**混合精度**（q8_0 里 416 个张量仍是 BF16，共 24 MB） |

## 7. 已确认的限制

| 范围 | 行为 |
|---|---|
| 状态词 | `Experimental` |
| 原始端到端 prefill | 保留 MoE 临界路由峰值误差越界（双页用例在 `uocr.attention` decoder layer 2 越界，`0.010240 > 0.002`，同一签名、同一量级；单页用例全过）——**「按 fixture 对齐」不能当成「按架构对齐」** |
| 整图全 Vulkan | 未实现；`--compute vulkan` 只把线性投影放上设备，其余算子仍在 CPU（与 CPU 输出逐字节相同）；单行 decode 的投影根本没上设备 |
| F32 档 | 常驻 22 GB（F32 投影在构造请求视图时拷贝映射值） |
| 动态切片 / PDF / 恒定内存无限流 | 未实现 |

## 8. 相关文档

- [UNLIMITED_OCR_2_REVIEW](../develop/UNLIMITED_OCR_2_REVIEW.md) — 审阅报告
- [Oracle README](../../tools/oracle/unlimited_ocr/README.md) — 运行命令、证据与限制
