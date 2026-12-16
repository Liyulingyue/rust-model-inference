# Wan2.1-T2V-1.3B 运行与性能

适配使用官方 30 层 DiT、24 层 umT5-XXL 和因果 VAE 解码器。[用法](../usage/wan21.md) · [验证矩阵](../../tools/oracle/wan21/validation.md)

## 同机测量

2026-12-17，Apple M4，16 GiB 统一内存，macOS 27.2.1，Vulkan Loader 1.4.363 与 MoltenVK 1.4.2。测量使用 F32、16×16、5 帧、4 步 UniPC、CFG 5、shift 5、seed 42、batch 1。墙钟包含启动、加载、推理和 MP4 编码。每项为单次诊断测量，期间有其他验证任务。[原始时长和计数](../../tools/oracle/wan21/performance.json)

| 路径 | 线程 | 墙钟耗时 |
| --- | ---: | ---: |
| Rust CLI CPU | 8 | 90.084 s |
| Rust CLI Auto | 8 | 183.115 s |
| Rust CLI 严格 Vulkan | 8 | 206.436 s |
| 官方 PyTorch CPU（分阶段） | 4 | 98.38 s |

小张量的 Vulkan 路径有静态权重上传，以及每次投影和注意力的提交与主机读回。Auto 把部分小矩阵留在 CPU。umT5 相对位置偏置注意力也在 CPU。DiT 的设备注意力采样核对少量 query 行。VAE 走共享 Conv3D 和注意力分发，严格模式保留既有的 CPU 数值核对开销。

完整 480p 视频包含约 3.3 万个 DiT patch tokens。全局自注意力的计算量随 token 数平方增长。短片测量仅覆盖小尺寸，默认分辨率与 81 帧配置的吞吐需独立测量。
