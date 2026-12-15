# PaddleOCR-VL-1.8 实现与性能

检查点由 27 层 SigLIP 视觉塔、按 2×2 合并的投影器和 18 层 Ernie 解码器组成。视觉塔使用 14×14 patch 和二维旋转位置编码，解码器将视觉特征写入占位 token，对文本及视觉位置使用三轴 RoPE。模型加载器验证实际推理用到的 608 个张量，转换器额外校验并保留官方检查点中未参与此推理图的 12 个张量。配置、张量和特殊 token 的固定契约见 [验证记录](../../tools/oracle/paddleocr_vl/validation.md)。

Vulkan 按网格大小将视觉塔分为每批一到三层，投影器在最后一批执行。576 patch 的输入每批三层，4,920 patch 的输入每批一层。CPU 完成预处理和 RoPE 系数计算，并用投影结果拼接词嵌入。18 层解码器、词表投影和贪心选词留在 GPU 上，普通生成每次回读一个 4 字节的 token ID。JEV 和 logits 诊断读取全词表。预填充每块最多 128 个 token。

## Apple M4 配对实测

2026-12-11 使用 Apple M4 16 GiB、MoltenVK 1.4.2、四线程 `release-fast`、原始 BF16 权重和 448×252 发票样例。CLI 计时包含启动和加载，每档取三次中位数。SSE 在 `/health` 就绪后计时，表中取同一进程首次请求之后三次请求的中位数。复测期间交换内存用量约为 480 MiB，1 分钟系统负载从 2.98 升到 19.37。

| 后端 | CLI 中位数，改前 → 改后 | 后续 SSE 请求中位数，改前 → 改后 |
| --- | ---: | ---: |
| CPU | 6.94 → 6.98 s | 6.97 → 6.96 s |
| Auto | 4.77 → 3.36 s | 6.21 → 2.66 s |
| 严格 Vulkan | 4.72 → 3.24 s | 6.42 → 2.65 s |
| Transformers 5.25.0 CPU/F32 | 4.71 s | — |

预热后的严格 Vulkan 首段文本耗时从 5.14 秒降到 1.50 秒，首段之后到请求结束从 1.28 秒降到 1.15 秒。新版 CPU 对应耗时为 6.57 秒和 0.40 秒。更早的一轮配对测试与其他编译和推理任务并发，交换内存用量为 6–7 GiB。各轮运行条件和样本见 [performance.json](../../tools/oracle/paddleocr_vl/performance.json)。

原始 BF16 发票的严格 Vulkan 提交次数按版本从 2,287 次降至 596 次，再降至 29 次。最新路径包含视觉 9 次、解码器 19 次和设备初始化 1 次。首次请求还要准备设备权重。GPU 每步完成词表投影后与 CPU 同步。大网格增加非因果视觉注意力的计算量，F16 和块量化权重的投影性能由对应的设备内核决定。[复现说明](../../tools/oracle/paddleocr_vl/README.md)

## 上下文容量

当 F32 KV 超出单个缓冲区的范围时，解码器将每层 K、V 分开分配。131,072 槽位的理论空间为 36 个 128 MiB 缓冲区，共 4.5 GiB，另需模型权重和工作空间。原始 BF16 实测分配了 131,071 个槽位并在短样例执行 174 行。另一个长输入实测了 2,079 token 预填充和 5 个后续解码步。实机范围为 Apple M4，接近满长度的实际推理和独立显卡仍待验证。[容量和对齐记录](../../tools/oracle/paddleocr_vl/validation.md#resident-vision-compact-readback-and-layer-local-kv-2026-12-11)

外接 KV 走的是单独的注意力 kernel（`attention_online_external.spv`），它的工作组共享内存是 **26,816 字节**（窄 kernel 的 `stage[1024]` 加每查询三个标量）—— Vulkan 只保证 16 KiB，设备给不出这个数时装不下它的 pipeline，会话在建立时明确拒绝而不是让驱动失败。门槛在 `online_external_shared_bytes`（`src/vulkan/ops.rs`），检查点在建 pipeline 之前。
