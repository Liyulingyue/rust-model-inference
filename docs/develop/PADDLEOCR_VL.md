# PaddleOCR-VL-1.8 实现与性能

检查点由 27 层 SigLIP 视觉塔、按 2×2 合并的投影器和 18 层 Ernie 解码器组成。视觉塔使用 14×14 patch 和二维旋转位置编码，解码器将视觉特征写入占位 token，对文本及视觉位置使用三轴 RoPE。模型加载器验证实际推理用到的 608 个张量，转换器额外校验并保留官方检查点中未参与此推理图的 12 个张量。配置、张量和特殊 token 的固定契约见 [验证记录](../../tools/oracle/paddleocr_vl/validation.md)。

在 Apple M4 16 GB、macOS 27.2.1 上以四线程运行同一张 448×252 图和原始 BF16 权重。激活、累加和 KV 为 F32，batch 为 1。每个入口三次进程级计时，含加载、预处理与 18 次 greedy token 决策（含 EOS）。

| 执行方式 | 中位墙钟时间 |
| --- | ---: |
| Rust CPU | 7.07 s |
| Rust Auto | 5.09 s |
| Rust 严格 Vulkan | 5.82 s |
| Transformers 5.25.0 / PyTorch 2.15.0 CPU | 3.48 s |

在此样例中，Auto 将较大的投影和注意力送往设备，小投影走 CPU。严格 Vulkan 的投影与注意力均提交至设备，CPU 仍执行预处理、归一化、RoPE、KV 管理和生成控制。两种设备模式都在各算子之间交换主机和设备数据。提交计数显示严格 Vulkan 比 Auto 多发起约 1,200 次提交，额外的短投影调度开销是差距的可能来源。未单独测量加载、传输和各算子的耗时。原始数据和命令见 [performance.json](../../tools/oracle/paddleocr_vl/performance.json) · [复现说明](../../tools/oracle/paddleocr_vl/README.md)。
