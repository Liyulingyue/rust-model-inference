# MiniMax-H3 转换

输入为 [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) 的原始目录。转换器按 [pins.json](pins.json) 检查 SHA256 和权重索引，使用仓库 GGUF writer 与量化器。需要 Python 3.11+ 和 NumPy。以下示例使用项目的虚拟环境。

### 取回原始分片

已备好源文件可跳至[转换](#转换)。下面用安装了 `huggingface_hub` 的下载环境，仅取所需文件。默认两分区合计约 200.55 GB，单分区约 134.27 GB，另需转换空间。仅需一个分区时将 `variants` 改为 `{"FL2VA"}` 或 `{"Ref2VA"}`。两者都复用 FL2VA 的图文编码器、分词器和 VAE。

```sh
models/.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

pins = json.loads(Path("tools/converter/minimax_h3/pins.json").read_text())
revision = pins.pop("revision")
variants = {"FL2VA", "Ref2VA"}
files = [
    name for name in pins
    if name.split("/")[0] in variants
    or ("/transformer/" not in name and not name.endswith("/model_index.json"))
]
snapshot_download(
    repo_id="MiniMaxAI/MiniMax-H3",
    revision=revision,
    local_dir="models/MiniMax-H3",
    allow_patterns=files + ["FL2VA/processor/*"],
)
PYTHON
```

### 转换

```sh
ROOT=models/MiniMax-H3
PY=.venv/bin/python
"$PY" -m tools.converter.minimax_h3.convert \
  --model-dir "$ROOT" --output-dir "$ROOT/gguf" --variant fl2va --format q8_0
"$PY" -m tools.converter.minimax_h3.convert \
  --model-dir "$ROOT" --output-dir "$ROOT/gguf" --variant ref2va --format q8_0
```

保留原始目录大小写 `FL2VA/`、`Ref2VA/`，不要先用 Diffusers 的转换脚本重排。下载所需分区的 `model_index.json`、`transformer/`，及共享的 `text_encoder/`、`tokenizer/`、`video_vae/`、`audio_vae/`，包含相应配置和索引。运行参考代码还需要 `processor/`。只取 `text_encoder` 的第 1 至 11 和第 14 片即可。未读取第 12、13 片、LM head、最终归一化或第 50 层之后的参数。Ref2VA 目录缺少共享文件时，可回用 FL2VA 目录下相同哈希的文件。

| 输出片号 | 原始文件 | 说明 |
|---|---|---|
| 1 至 13 | `transformer/model-*-of-00013.safetensors` | 按分区独立转换。第一片还写入架构、分区、revision、精度、分词器 |
| 14 至 24 | `text_encoder/model-00001…00011-of-00014.safetensors` | 词嵌入及 Qwen3-VL 前 50 层 |
| 25 | `text_encoder/model-00014-of-00014.safetensors` | 视觉编码器 |
| 26 | `video_vae/source/model.safetensors` | 视频 VAE 编码器、解码器及潜变量统计量 |
| 27 | `audio_vae/model.safetensors` | 音频 VAE 和潜变量统计量，卷积已合并权重归一化 |

使用 `--shard N` 可单独转换一片。所有分片写完才可推理。同一路径重复转换会替换对应分片，单片写入通过临时文件和原子重命名完成。转换器不删除源文件。

### 减少重复存储

两个分区使用相同精度时，只需转换 FL2VA 全部和 Ref2VA 的前 13 片。下面示例在同一文件系统上硬链接共享部分，已有目标时 `ln` 会报错。

```sh
for i in $(seq 1 13); do
  "$PY" -m tools.converter.minimax_h3.convert --model-dir "$ROOT" \
    --output-dir "$ROOT/gguf" --variant ref2va --format q8_0 --shard "$i" || exit 1
done
for i in $(seq 14 27); do
  suffix=$(printf '%05d-of-00027.gguf' "$i")
  ln "$ROOT/gguf/minimax-h3-fl2va-q8_0-$suffix" \
     "$ROOT/gguf/minimax-h3-ref2va-q8_0-$suffix" || exit 1
done
```

### 精度和空间

`--format` 取值和单分区张量总量如下，单位为十进制 GB，不含 GGUF 头、分词器、对齐和转换时的临时空间。

| f32 | f16 | bf16 | q8_0 | q4_0 | q4_1 | q4_k | q5_k | q6_k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 246.52 | 123.62 | 123.62 | 66.56 | 36.13 | 39.94 | 42.65 | 48.63 | 54.98 |

向量、音频 VAE 和视觉位置表保留 F32。两个分区都遵循[官方混合精度规则](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/scripts/convert_minimax_h3_to_diffusers.py#L96-L102)，音视频输入投影、时间嵌入的两层投影及两个输出头保留 F32。它们位于分片 1 和 13。最后一层的 AdaLN 投影仍按下方规则量化。

六种量化格式都将第 25 片的视觉投影保留为原始 BF16，包括输入宽度为 4304 的矩阵。相较于将视觉编码器按 Q8_0 分块量化，整套模型只增加约 162 MB，两个分区可共用这一片。这样可以减少三组 DeepStack 特征带入文本编码器的量化误差，见[验证记录](../../oracle/minimax_h3/validation.md)。

其他 K 系矩阵每行须整除 256，否则可整除 32 的行回退到 Q8_0，例如 2688 列的调制投影。无法分块的矩阵保持 F32。F32 导出保留源精度中已有的舍入。不同分区的 DiT 和不同精度的分片不能混用。

[运行示例](../../../docs/usage/minimax-h3.md) · [对齐和实测范围](../../oracle/minimax_h3/validation.md)
