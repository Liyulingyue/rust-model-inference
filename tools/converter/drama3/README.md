# Drama 3 GGUF 转换

**Built with Fish Audio**

从仓库根目录运行。需要 NumPy 和已下载的完整 `fishaudio/drama-3` 目录。下列第一条命令只检查 safetensors 分片头、索引、张量清单、维度、类型和 FP8 缩放表，估算数据区大小，不读取大矩阵的内容。选好精度和磁盘后再执行第二条，输出目录必须是新路径。

```sh
.venv/bin/python -m tools.converter.drama3.convert models/drama-3 models/drama-3-q4 --type q4_k --dry-run
.venv/bin/python -m tools.converter.drama3.convert models/drama-3 models/drama-3-q4 --type q4_k
```

导出目录包含 `model.gguf`、去掉 `quantization_config` 的 `config.json` 和原始 `tokenizer.json`。GGUF 的 `general.architecture` 为 `drama3`，`drama3.config_sha256` 和 `drama3.tokenizer_sha256` 对应这两份 JSON 的原始字节。向推理入口传入**目录**。如果已有转换好的 Fish DAC，可复用同一文件，例如

```sh
ln -s ../drama-3/codec.safetensors models/drama-3-q4/codec.safetensors
```

如果只有 `codec.pth`，可单独执行下列命令。两种方式择一，详见 [DAC 转换工具](../../oracle/drama3/convert_codec.py)。

```sh
.venv/bin/python -m tools.oracle.drama3.convert_codec models/drama-3 --out-dir models/drama-3-q4
```

## 精度与内存

转换器顺序读取行块，FP8 E4M3FN 专家矩阵按每 128×128 元素乘对应的 F32 `weight_scale_inv` 后编码。GGUF 保留原张量名，缩放表已合并。无需存放全精度中间模型。以下大小按官方 15 个分片头计算，单位为十进制 GB，不含 GGUF 文件头、分词器和编解码器。

| `--type` | 预计权重数据量 | 处理方式 | 码本（固定两帧样例） |
| --- | ---: | --- | --- |
| `f32` | 143.60 | 全部转 F32 | 与原始权重一致 |
| `bf16`（默认）、`f16` | 71.80 | 全部转目标浮点精度，F16 溢出时报错 | 一致 |
| `q8_0` | 38.81 | 每行 32 元素对齐 | 帧 0 分歧 |
| `q4_0`、`q4_1` | 21.22、23.41 | 每行 32 元素对齐 | 帧 0 分歧 |
| `q4_k`、`q5_k` | 21.22、25.61 | 每行 256 元素对齐 | 帧 0 分歧 |
| `q6_k` | 30.29 | 每行 256 元素对齐 | 帧 1 分歧 |

量化只适用于对齐的二维线性矩阵。嵌入表、归一化、卷积和其他不满足对齐的浮点张量保留原精度，未对齐的 FP8 专家反量化为 BF16。官方权重对应 31,198 个量化矩阵与 327 个 BF16 张量。K 系列编码会搜索块尺度，整套转换可能耗时较长。数据量估算不代表真权重已完成转换或音频对齐。

码本列来自[验收记录](../../oracle/drama3/validation.md)中的合成小模型固定 `你好。` 贪心两帧样例。真实权重没有导出其他量化副本；该列不能替代实际听感或其它输入的验收。

```sh
.venv/bin/python -m unittest -v tools.converter.drama3.test_convert
```

合成测试覆盖跨分片 FP8 权重与缩放表、分块边界、格式选择、GGUF 读回、文件摘要和错误处理。推理验证见 [Drama 3 记录](../../oracle/drama3/validation.md)。转换模型仍受 [Fish Audio Community License](https://www.modelscope.cn/models/fishaudio/drama-3/resolve/master/LICENSE) 约束。请保留模型目录内的许可和署名文件。
