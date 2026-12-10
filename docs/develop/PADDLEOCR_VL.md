# PaddleOCR-VL-1.8 实现与性能

检查点由 27 层 SigLIP 视觉塔、按 2×2 合并的投影器和 18 层 Ernie 解码器组成。视觉塔使用 14×14 patch 和二维旋转位置编码，解码器将视觉特征写入占位 token，对文本及视觉位置使用三轴 RoPE。模型加载器验证实际推理用到的 608 个张量，转换器额外校验并保留官方检查点中未参与此推理图的 12 个张量。配置、张量和特殊 token 的固定契约见 [验证记录](../../tools/oracle/paddleocr_vl/validation.md)。

Vulkan 将 18 层解码器和词表投影放在设备上执行，激活和 F32 KV 留在设备缓冲区。预填充每块最多 128 个 token。CPU 提供词嵌入和三轴 RoPE 系数，并从 logits 选出下一个 token。视觉编码器和投影器继续逐算子提交，图像预处理在 CPU 上执行。

在 Apple M4 16 GB、macOS 27.2.1 上使用四线程和 `release-fast`，以同一张 448×252 图和原始 BF16 权重做配对测试。CLI 计时包含进程启动和加载。SSE 数据取同一服务进程首次请求之后三次请求的中位数，解码器权重与缓冲区可复用。

| 后端 | CLI 中位数，改前 → 改后 | 后续 SSE 请求中位数，改前 → 改后 |
| --- | ---: | ---: |
| CPU | 13.73 → 12.50 s | 13.77 → 7.89 s |
| Auto | 14.17 → 13.58 s | 20.12 → 12.49 s |
| 严格 Vulkan | 15.00 → 13.10 s | 18.37 → 10.87 s |
| Transformers 5.25.0 CPU | 10.71 s | — |

原始 BF16 权重的严格 Vulkan 解码从每步 91 次提交降为 1 次，单次 CLI 请求从 2,287 次降为 596 次。此轮短样例的 CPU 请求仍最快。测试期间后台负载和内存交换量有波动，首次 Vulkan 请求也承担权重上传成本。首轮逐算子基线和完整配对数据见 [performance.json](../../tools/oracle/paddleocr_vl/performance.json) · [复现说明](../../tools/oracle/paddleocr_vl/README.md)。
