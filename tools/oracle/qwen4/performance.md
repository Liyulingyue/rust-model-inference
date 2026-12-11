# Qwen4 CPU 与实验性 Vulkan 输出阶段测速

本机 Apple M3 Max（16 核 CPU / 40 核 GPU，64 GiB），macOS 26B131，MoltenVK 1.4.2，
UD-Q4_K_S 首分片（22.66 GB），F32 KV，8 线程，greedy 解码。

测速期间机器上还有其它常驻负载（OrbStack VM、浏览器、编辑器），load average 在 28–38 之间波动，
因此**绝对值只能作参考，重复之间相差 ±10%**；下面用多次重复的中位数，并单独列出更稳定的阶段耗时。

三种模式：

| 模式 | 说明 |
| --- | --- |
| cpu | 全部在 CPU |
| head | RMI_QWEN4_VULKAN_HEAD=1 + --compute auto：只有最后一行的词表投影在 GPU |
| hc | RMI_QWEN4_VULKAN_HC=1 + --compute auto：最后一行 final HC + 词表投影在 GPU |

## 端到端

生成 64 个 token、共 63 次 decode，每种模式跑 3 次取中位数：

| 模式 | decode 中位数 | 吞吐 | prefill |
| --- | ---: | ---: | ---: |
| cpu | 74.9 ms/token | 13.4 t/s | 173 行 8.2 s（21 t/s） |
| head | 69.7 ms/token | 14.3 t/s | 13 行 1.15–1.33 s |
| hc | 73.2 ms/token | 13.7 t/s | 173 行 7.6–8.0 s（21–22 t/s） |

三者的差距在重复波动范围内（cpu 三次为 120.9 / 67.5 / 74.9 ms），**没有可复现的加速**。
短序列（13 行 prompt、9 个 token）上 GPU 反而更慢：head 0.880 s、hc 0.996 s、CPU 0.840 s，
因为每次运行都要付一次权重上传。

## 阶段耗时（更稳定）

RMI_COMPUTE_TRACE=1 会打印输出阶段自身的耗时，每种模式 45 次暖态调用的中位数：

| 阶段 | 冷启动（首次） | 暖态中位数 |
| --- | ---: | ---: |
| CPU 词表投影（8 线程） | 9.5 ms | **4.0 ms** |
| GPU 词表投影（head） | 76 ms | **7.0 ms** |
| GPU final HC + 词表（hc） | 199 ms | **9.0 ms** |

冷启动是一次性上传：Q6_K 词表 417 MB、Q8_0 词表 540 MB。暖态下 GPU 比 CPU **慢 1.8–2.2 倍**。
一次提交里真正计算只有 1.0 GFLOP（248320×2048），GPU 不到 1 ms；7–9 ms 主要是提交、fence 等待
和把 993 KB logits 读回主机。8 线程 CPU 做同一件事只要 4 ms。

## 时间花在哪里

在 8 线程下给 40 层逐段计时（RMI_QWEN4_SECTION_TIME，单次运行，58.8 ms/token）：

| 段 | 每 token | 占比 |
| --- | ---: | ---: |
| MoE（256 专家 top-8 + 共享专家） | 23.4 ms | 39.7% |
| 注意力 / GDN | 23.1 ms | 39.3% |
| HC mixer（每层 2 个，共 80 次） | 8.4 ms | 14.3% |
| 输出阶段（final HC + 词表） | 3.9 ms | 6.6% |

对照 1 线程：MoE 75 ms、注意力 47 ms、mixer 13 ms、输出 18 ms，合计 154 ms。
1→8 线程只有 **2.6×** 加速（mixer 1.5×、注意力 2.0×、MoE 3.2×、输出 4.6×）。
按活跃权重约 3.5 GB/token、75 ms 计，有效带宽约 46 GB/s，远低于本机内存带宽，
说明瓶颈是每层多次小算子提交和线程同步，而不是内存带宽或浮点算力。

## 结论

1. 当前 GPU 路径只覆盖 token 的 **6.6%**，Amdahl 上限就是 6–7%，实测落在噪声内。
2. 即便这 6.6%，GPU 也比 8 线程 CPU 慢，因为单次 GEMV 太小，提交/同步/回读的固定开销占主导。
3. hc 模式还会重复计算：CPU 为了保留全部隐藏行仍要算 final HC，设备再算一次最后一行。
4. 要让 GPU 真正有意义，需要把 MoE 和注意力（合计 79%）搬上设备，并让一次提交覆盖多层；
   在那之前继续调 CPU 的线程同步收益更大。

## 复现

    CLI=./target/release-fast/rust-model-inference   # --features vulkan,parity-trace
    M=/path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
    P='List the numbers from one to one hundred, separated by commas.'
    RMI_COMPUTE_TRACE=1 "$CLI" --model "$M" --compute cpu  --threads 8 --kv-cache f32 --prompt "$P" --max-tokens 64 --temp 0
    RMI_QWEN4_VULKAN_HEAD=1 RMI_COMPUTE_TRACE=1 "$CLI" --model "$M" --compute auto --threads 8 --kv-cache f32 --prompt "$P" --max-tokens 64 --temp 0
    RMI_QWEN4_VULKAN_HC=1   RMI_COMPUTE_TRACE=1 "$CLI" --model "$M" --compute auto --threads 8 --kv-cache f32 --prompt "$P" --max-tokens 64 --temp 0

每行 qwen4.output backend=Cpu elapsed_us=… 或 qwen4.output_hc elapsed_us=… 就是上表的阶段耗时。
分段计时是临时插桩（未提交）：在 forward_qwen4_block 的 mixer / 注意力 / MoE 边界取 Instant，
用环境变量开启，测完已还原源码。
