# PaddleOCR-VL-1.8

`paddleocr_vl` 接受一张文档元素图片，例如裁出的一段文字、一张表格或一个印章。整页解析和阅读顺序需要另行使用官方 PaddleOCR 流水线的 PP-DocLayoutV4。模型来源和下载校验见 [Oracle 复现说明](../../tools/oracle/paddleocr_vl/README.md)。

`--model` 指向官方 safetensors 目录或 `tools.converter.paddleocr_vl.convert` 导出的单文件 GGUF。视觉编码器、投影器、解码器和 tokenizer 在同一检查点内。`--mmproj` 会报错。

## CLI

```bash
cargo build --locked --profile release-fast --bin rust-model-inference --bin rust-model-server

target/release-fast/rust-model-inference --model models/PaddleOCR-VL-1.8 \
  --image crop.png --prompt 'OCR:' --max-tokens 256 --threads 4 --compute cpu
```

`--image -` 从 stdin 读取图片字节。文本默认写到 stdout，`--out result.txt` 写到文件，替换已有文件需要 `--overwrite`。生成使用 greedy 和 F32 KV。默认 `--max-tokens 512`，默认 `--max-context 8192`，两者共同限制图像及文本输入与生成的总长度。

| 任务 | HTTP `task` | CLI `--prompt` |
| --- | --- | --- |
| OCR（默认） | `ocr` | `OCR:` |
| 表格 | `table` | `Table Recognition:` |
| 公式 | `formula` | `Formula Recognition:` |
| 图表 | `chart` | `Chart Recognition:` |
| 印章 | `seal` | `Seal Recognition:` |
| 文字定位 | `spotting` | `Spotting:` |

返回模型原始文本。表格里的 OTSL 标记和定位里的 `<|LOC_…|>` token 会保留。

## HTTP

```bash
target/release-fast/rust-model-server --model models/PaddleOCR-VL-1.8 \
  --host 127.0.0.1 --port 8080 --threads 4 --compute cpu
```

主 CLI 的 `--serve` 也可启动服务。使用另一终端发送图片。

```bash
python3 - crop.png <<'PY' | curl -fsS http://127.0.0.1:8080/v1/ocr/elements \
    -H 'Content-Type: application/json' --data-binary @-
import base64
import json
from pathlib import Path
import sys

image = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode('ascii')
print(json.dumps({'image': 'data:image/png;base64,' + image, 'task': 'ocr', 'max_tokens': 256}))
PY
```

`image` 接受裸 base64 或 base64 data URL，最大 16 MiB、16,777,216 像素，宽高比最大 200:1。服务仅接收内联图片。`task` 和自定义 `prompt` 二选一，两者省略时使用 OCR。JSON 响应包括 `text`、`token_ids` 和 `finish_reason`。`token_ids` 省略终止 EOS。`stream: true` 开启 SSE，`delta` 事件提供文本片段，`done` 事件提供与非流式响应相同的对象，推理中发生错误时返回 `error` 事件。服务每次执行一个请求，繁忙时返回 429。

JEV 使用 `/v1/jev/score` 或 `/v1/jev/image`。这两个路由接收 `context` 和 `questions`，图像路由另需 `image_url`，格式同上。每题支持 2 到 26 个候选项，模型对候选字母打分。CLI 用法如下，省略 `--image` 时只提供文本。

```bash
target/release-fast/rust-model-inference --model models/PaddleOCR-VL-1.8 \
  --jev --image crop.png --jev-context '' --jev-question 'What amount is printed?' \
  --jev-option '$42.50' --jev-option '$24.05' --jev-output json
```

## 后端和权重

启用 `--features vulkan` 构建后可使用 `--compute auto` 或 `--compute vulkan`。GPU 分批执行视觉编码器和投影器，读回投影结果以组装解码器输入。18 层解码器和词表投影在 GPU 上执行，层间激活和 F32 KV 留在设备缓冲区。预填充每块最多 128 个输入 token。贪心解码每次只回读 4 字节的 token ID。JEV 和显式启用的 logits 诊断读取完整 logits。图像预处理、词嵌入、RoPE 系数生成和流式输出在 CPU 上处理。

服务端复用视觉权重和工作缓冲区。解码器的设备分配按请求长度和生成预算增长，容量足够时继续复用。每个请求从空的逻辑 KV 开始。如果总 KV 超过单个设备缓冲区的上限，Vulkan 将每层的 K 和 V 分开分配。接近 `--max-context 131072` 的请求需要约 4.5 GiB 的 KV 空间，服务会保留该分配以供复用。Auto 可以在 CPU 上重跑视觉编码或重建解码器状态。严格 Vulkan 要求硬件驱动、在线注意力和足够的设备内存，设备执行失败会报错。

转换器提供 F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q4_K、Q5_K 和 Q6_K。块量化可能改变输出的换行和分词。各格式的同权重对齐、平台和性能见 [验证记录](../../tools/oracle/paddleocr_vl/validation.md)。
