# Motubrain2.0-Base 验证

## 权重与契约

固定 ModelScope 快照 `GensPI/Motubrain2.0-Base@1ba260c7f8cf68327731e12194e19a5566320668`。
同权重参考为干净检出的 `shengshu-ai/Motubrain-2.0@4480684c46293bd875de448d42e8efa349e16699`，使用
`WorldActionModel` 和 `sample`。本机核对发布的 `model.safetensors` 共 39,048,431,550 字节，SHA256
为 `822b455ee6d9341fad7a5bc04bf81c7624d1e106fda72a3bfbe5d68459d8cc21`。文件头含 619 个 BF16 张量。
`tools/converter/motubrain2/convert.py::shapes` 列出每个张量名及形状，导出前逐项核对发布文件头的类型、形状和范围。

`general.architecture=motubrain2`，`motubrain2.config` 和 `motubrain2.sampling` 记录原始配置。
主干有 24 层，宽 4096，32 × 128 attention heads，FFN 宽 10880。视频、动作、文本输入分别为
48、55、3584 维，动作输入附加 55 个有效位。视频按三轴 `[32,48,48]` 旋转，动作 RoPE 宽 32。
0-based 第 6–23 层中，动作可读取视频与指令，视觉与指令不可读取动作。第 9、11、13、15、17、19、21、23 层
的动作注意力可读取 1024 维几何特征。采样为 Euler 30 步，视频 shift 6，动作 shift 1。

| GGUF | 字节 | SHA256 |
| --- | ---: | --- |
| BF16 | 39,048,409,376 | `4a19156eb8ad472ecaa765ac985012583a4f7260187b3d474e4224f7b6a7f113` |
| F32 | 78,096,771,552 | `be6e7404cd083d3ba19abaa0640c69f82e94b59b20b06dbe1a97b6a49b44f6b8` |
| F16 | 39,048,409,376 | `5abc45e0438393335c30fc6ea246760f54179e25ee5f395e5da695a905494d07` |
| Q8_0 | 20,760,029,216 | `e7d9ff4d1bb5013b87133fb60fa46bc15457335ab52932997d201a20d8f92743` |
| Q4_0 | 11,006,226,464 | `58f65d9be8fc5194ea50ad975623f1be7b091bded94a9cadf96ee90fe1ce44e5` |
| Q4_1 | 12,225,451,808 | `35d1fc717a746fe0964424b3ff2dbe6e0e6507969ba218526f5236fd2360feb9` |
| Q4_K | 15,554,588,704 | `5addc7e5c8011bfd7961fc104010baca4104e9cba60bd101096c4c0e6b1b8f8b` |
| Q5_K | 17,597,529,632 | `43a122021404bd93f1a68f5acd46059777ee2890e3cdc725e5f353237d048dc1` |
| Q6_K | 19,768,154,368 | `52aeef38a2b35ae57d43a96bbbe9b0f01eb266d7a7265a7017c5a016289bb49f` |

## 数值门槛

Apple M4 16 GB，macOS，MoltenVK 1.4.2，PyTorch 2.9.1，`gguf-py` 0.19.0，`release-fast`。
2026-12-10 至 12-11 的 Base 观测使用 4 线程、显式噪声、NumPy seed 42 和两步采样。请求含 6 个视频、
4 个动作、3 个文本及每层 3 个几何 token，其中 3 个视频 token 已观测，1 个文本及 1 个几何 token 被 mask。
请求 SHA256 是 `539b0ae54e2752990b81853e5b3804f135d2f87f229a62c8d81e5d3905b1278f`。
[README](README.md) 有权重下载、请求生成、官方参考以及双入口复现命令。

形状、观察位和被 mask 的动作分量须精确匹配。生成位和有效动作位使用相对 RMSE、最大绝对误差和余弦。
预设门槛在下表。量化参考用 `gguf-py` 解码同一文件，官方 F32 图逐次读取投影，另外与同模型的 F32 参考计算存储误差。

| 对照 | 相对 RMSE 上限 | 最大绝对误差上限 |
| --- | ---: | ---: |
| F32、F16 同文件参考 | 0.0005 | 0.003 |
| BF16 同权重参考 | 0.03 | 0.15 |
| 块量化同文件参考 | 0.05 | 0.15 |
| 同策略 CLI ↔ HTTP | 0.0001 | 0.0001 |

## 真实 Base 双入口矩阵

每行都用 WAM 主干和 Euler。CLI 为 `--world-action-request base-request.json`，HTTP 用相同文件向
`POST /v1/world/actions` 提交 JSON。使用 `smoke.py --compute cpu|auto|vulkan` 复现。

BF16 激活在图指定边界舍入，点积、归一化与 Euler 更新使用 F32 算术或共享核的高精度归约。F16 用于权重存储，
图激活为 F32。块量化投影按需解码权重，并保留 F32 激活与输出。块量化文件中的未量化投影保留 BF16 权重。Q/K/V
仅用于本次 attention，没有持久 KV cache。严格 Vulkan 使用设备投影和在线注意力，主机负责 RoPE、归一化、门控和采样。

| 存储 | 请求策略 | CLI 真权重 | HTTP 真权重 | 实现 | 验证 |
| --- | --- | --- | --- | --- | --- |
| BF16 safetensors | CPU | 通过 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| BF16 safetensors | Auto | 通过，Vulkan 混合执行 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| BF16 safetensors | Vulkan | 完成推理，视频相对 RMSE 3.179% | 200，视频相对 RMSE 3.179% | 已实现 | 数值超门槛 |
| BF16 GGUF | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| BF16 GGUF | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| BF16 GGUF | Vulkan | 完成推理，视频相对 RMSE 3.179% | 200，视频相对 RMSE 3.179% | 已实现 | 数值超门槛 |
| F32 | CPU | 通过 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| F32 | Auto | 内置 SSD 复测通过，Vulkan 混合执行 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| F32 | Vulkan | 内置 SSD 复测通过，设备投影与注意力 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| F16 | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| F16 | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| F16 | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |
| Q8_0 | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| Q8_0 | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| Q8_0 | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |
| Q4_0 | CPU | 通过 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| Q4_0 | Auto | 通过，Vulkan 混合执行 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| Q4_0 | Vulkan | 通过，设备投影与注意力 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| Q4_1 | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| Q4_1 | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| Q4_1 | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |
| Q4_K | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| Q4_K | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| Q4_K | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |
| Q5_K | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| Q5_K | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| Q5_K | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |
| Q6_K | CPU | 通过 | 200，通过 | 已实现 | 通过 |
| Q6_K | Auto | 通过，Vulkan 混合执行 | 200，通过 | 已实现 | 通过 |
| Q6_K | Vulkan | 通过，设备投影与注意力 | 200，通过 | 已实现 | 通过 |

| 参考对照 | 视频相对 RMSE / max abs | 动作相对 RMSE / max abs |
| --- | --- | --- |
| BF16 safetensors、GGUF CPU CLI、HTTP | `0.027184 / 0.093874` | `0.012662 / 0.046875` |
| BF16 safetensors Auto CLI（CPU 回退） | `0.029551 / 0.118042` | `0.018241 / 0.074219` |
| BF16 safetensors、GGUF Auto CLI、HTTP | `0.024660 / 0.092258` | `0.015474 / 0.058105` |
| BF16 safetensors、GGUF Vulkan CLI、HTTP | `0.031788 / 0.108719` | `0.014406 / 0.066406` |
| F32 CPU CLI、HTTP | `2.0034e-5 / 1.0345e-4` | `6.1802e-6 / 3.1488e-5` |
| F32 Auto CLI、HTTP | `2.3790e-5 / 1.0513e-4` | `4.6702e-6 / 2.1188e-5` |
| F32 Vulkan CLI、HTTP | `1.8278e-5 / 7.5350e-5` | `7.1875e-6 / 3.7488e-5` |
| F16 CPU CLI、HTTP | `1.3455e-5 / 5.2450e-5` | `7.1188e-6 / 3.5267e-5` |
| F16 Auto、Vulkan CLI、HTTP | `1.2696e-5 / 5.1140e-5` | `6.7788e-6 / 3.4367e-5` |
| Q8_0 CPU CLI、HTTP | `9.7931e-6 / 4.1834e-5` | `6.1266e-6 / 2.6656e-5` |
| Q8_0 Auto、Vulkan CLI、HTTP | `9.6233e-6 / 4.3362e-5` | `6.2534e-6 / 2.7956e-5` |
| Q4_0 CPU CLI、HTTP | `6.8008e-6 / 3.0761e-5` | `4.0123e-6 / 2.1579e-5` |
| Q4_0 Auto、Vulkan CLI、HTTP | `6.8600e-6 / 3.0561e-5` | `4.0393e-6 / 1.8579e-5` |
| Q4_1 CPU CLI、HTTP | `7.1480e-6 / 2.9317e-5` | `5.4997e-6 / 2.3868e-5` |
| Q4_1 Auto、Vulkan CLI、HTTP | `7.1441e-6 / 3.1717e-5` | `5.2150e-6 / 2.4468e-5` |
| Q4_K CPU CLI、HTTP | `6.7059e-6 / 2.3910e-5` | `6.2568e-6 / 2.6271e-5` |
| Q4_K Auto CLI、HTTP | `7.5625e-6 / 2.6510e-5` | `6.0793e-6 / 2.3321e-5` |
| Q4_K Vulkan CLI、HTTP | `9.7866e-6 / 3.1695e-5` | `4.3567e-6 / 1.7946e-5` |
| Q5_K CPU CLI、HTTP | `1.9733e-5 / 6.7731e-5` | `7.1678e-6 / 4.5291e-5` |
| Q5_K Auto CLI、HTTP | `1.8686e-5 / 6.4162e-5` | `7.2282e-6 / 4.6691e-5` |
| Q5_K Vulkan CLI、HTTP | `1.9411e-5 / 6.6881e-5` | `5.3508e-6 / 3.1691e-5` |
| Q6_K CPU CLI、HTTP | `7.9516e-6 / 2.8594e-5` | `3.9889e-6 / 1.4484e-5` |
| Q6_K Auto CLI、HTTP | `9.8212e-6 / 3.9109e-5` | `4.3623e-6 / 1.6251e-5` |
| Q6_K Vulkan CLI、HTTP | `1.1004e-5 / 4.7925e-5` | `5.6049e-6 / 2.5484e-5` |

CPU 双入口的设备计数为 `0/0`。十种存储的 Auto 和严格 Vulkan 双入口都执行了设备投影和注意力，每入口分别为
`642/96` 和 `764/96` 次。60 个真权重组合均返回输出，56 个通过门槛。四个越界组合均为严格 Vulkan 的 BF16 视频输出。
六种块量化的 36 个组合中，同策略 CLI 与 HTTP 的输出一致。对照各自的 Rust CPU 输出，设备策略最大绝对误差为
视频 `2.73e-5`、动作 `1.79e-5`。和同文件官方参考比较，六种块量化的视频及动作余弦均高于 `0.9999999998`。
同机短请求计时见 [performance.json](performance.json)。
外接盘上的 F32 严格档曾在 FFN down 投影遇到 Vulkan fence timeout，Auto HTTP 曾达到测试客户端的 1800 s 超时。
首次运行有同机并发负载。将 78.1 GB 的同一文件暂存到内置 SSD 串行复测后，CPU、Auto、严格 Vulkan 的双入口都通过原有容差。
短请求对照 Rust CPU 时，Auto 的视频和动作 max abs 为 `3.53e-5`、`1.307e-5`，严格 Vulkan 为 `3.46e-5`、`1.606e-5`。
严格 Vulkan 每入口提交 861 次，累计上传静态权重 156.1 GB。

BF16 层输出在第一个 block 已有小差异，视频相对 RMSE 为 CPU `0.001044` 和 Vulkan `0.000873`，
第二步末层为 `0.02511` 和 `0.03660`。核对发现 PyTorch CPU FlashAttention 在 512-key 块中将移位指数舍入到
BF16 再乘 V。共享 Rust/Vulkan 在线注意力保留 F32 指数项。仅用于诊断，将官方图的 attention 切到 math SDPA，
同一份 Vulkan 输出对照的视频相对 RMSE 为 `0.02691`。CPU 与 Vulkan 两份 Rust BF16 输出之间仍有 `0.03013`
视频相对 RMSE。测试过共享 `with_cpu_dot_contract()`，两个 Vulkan 入口输出一致，视频相对 RMSE 升至 `0.04832`，
最大绝对误差 `0.16718`，已撤回该尝试。正式门槛继续使用原始 PyTorch 默认后端。RMS、RoPE、SiLU/SwiGLU 与 bias 位置的小探针符合发布计算图。

Q4_0 原先将每次投影的激活额外舍入为 Q8_0。CPU 双入口的视频相对 RMSE 为 `0.035044`，最大绝对误差 `0.153311`
超过 `0.15` 门槛。复审改为共享 weight-only 投影后，使用相同 GGUF、请求和门槛重跑，得到上表结果。
F16 的 CPU 批量投影曾把激活额外舍入到 F16，双入口的视频 max abs 为 `0.004186`，Auto 为 `0.005313`。
F16 改走相同的 weight-only 路径后，三种策略均通过原有门槛。小夹具的同权重回归也通过。
严格 Vulkan 首测已保留 F32 激活，视频 max abs 为 `4.6966e-5`，首测计时保留在 [performance.json](performance.json)。

### 存储转换的影响

以下为官方 F32 计算图读取各档 GGUF 与读取 F32 GGUF 的输出差异，使用固定合成输入。同文件 Rust 实现误差见上表。
F32 权重从原始 BF16 精确扩宽。官方原生 BF16 图相对 F32 的视频和动作相对 RMSE 分别为 `0.04643` 和 `0.04070`，
包含激活和注意力舍入。

| 存储 | 视频相对 RMSE / max abs / cosine | 动作相对 RMSE / max abs / cosine |
| --- | --- | --- |
| F16 | `6.5679e-6 / 2.5749e-5 / 1.000000000` | `2.8575e-6 / 1.0967e-5 / 1.000000000` |
| Q8_0 | `0.03488 / 0.15467 / 0.999402164` | `0.01265 / 0.04854 / 0.999922209` |
| Q4_0 | `0.14483 / 0.54320 / 0.989832604` | `0.11795 / 0.56301 / 0.993556451` |
| Q4_1 | `0.11884 / 0.41033 / 0.992941997` | `0.08372 / 0.40082 / 0.996740515` |
| Q4_K | `0.12066 / 0.51993 / 0.992941961` | `0.10963 / 0.45275 / 0.994218308` |
| Q5_K | `0.09655 / 0.40725 / 0.995568158` | `0.07175 / 0.25769 / 0.997479245` |
| Q6_K | `0.04787 / 0.17994 / 0.998871387` | `0.03514 / 0.12137 / 0.999389510` |

## 小夹具双入口

3 层、3 步、2 线程，含跨相机交错 token、padding 和层级几何特征。每格为两入口的同文件对照，各档在
CPU、Auto、Vulkan 共 60 项通过。CPU 的设备计数为 `0/0`，Auto 为 `0/18`（投影在 CPU），严格档为
`165/18`（设备投影/注意力），两入口计数一致。无 Vulkan 库时，Auto 两入口回退 CPU，计数为 `0/0`。
下表指标为三策略与两入口的最差值。机内缓存清理后，按 README 可再生成请求、Oracle 与 smoke 报告。
另用 `seed=42` 和空文本复测 F32 CPU，确认两入口的随机噪声、null text 和输出约束对齐，视频和动作的相对 RMSE
分别为 `2.019e-7` 和 `1.745e-7`。

| 存储 | CPU CLI/HTTP | Auto CLI/HTTP | 严格 Vulkan CLI/HTTP | 视频相对 RMSE / max abs | 动作相对 RMSE / max abs |
| --- | --- | --- | --- | --- | --- |
| BF16 safetensors | 通过 | 通过 | 通过 | `.001949 / .006470` | `.001558 / .007813` |
| BF16 GGUF | 通过 | 通过 | 通过 | `.001949 / .006470` | `.001558 / .007813` |
| F32 | 通过 | 通过 | 通过 | `2.12e-7 / 1.17e-6` | `1.66e-7 / 7.21e-7` |
| F16 | 通过 | 通过 | 通过 | `1.93e-7 / 8.71e-7` | `1.68e-7 / 7.60e-7` |
| Q8_0 | 通过 | 通过 | 通过 | `1.90e-7 / 5.99e-7` | `1.63e-7 / 7.60e-7` |
| Q4_0 | 通过 | 通过 | 通过 | `1.94e-7 / 7.48e-7` | `1.50e-7 / 5.23e-7` |
| Q4_1 | 通过 | 通过 | 通过 | `2.10e-7 / 1.09e-6` | `1.62e-7 / 6.76e-7` |
| Q4_K | 通过 | 通过 | 通过 | `1.90e-7 / 9.18e-7` | `1.59e-7 / 5.96e-7` |
| Q5_K | 通过 | 通过 | 通过 | `2.16e-7 / 9.46e-7` | `1.58e-7 / 6.76e-7` |
| Q6_K | 通过 | 通过 | 通过 | `2.03e-7 / 7.28e-7` | `1.66e-7 / 5.83e-7` |

## 发布版编码器与三摄像头回放

在同一台 Apple M4 上运行了发布版 Wan2.2 VAE、T5Gemma 和 DA3，三个编码器使用 CPU F32，各重复两次，
各自的张量与掩码一致。T5Gemma 使用官方 eager attention 和 FP32 计算，验证时逐模块从四个 BF16 encoder 分片读取参数，
以适应 16 GiB 内存。仓库的 `observation.py encode` 调用官方 eager loader，需要足够内存。
编码器的 ModelScope 文件、revision 与 SHA256 见 [README](README.md#offline-astribot-s1-bridge)。

| 组件 | 发布权重与计算 | CPU 回放验证 | Vulkan |
| --- | --- | --- | --- |
| Wan2.2 观测 VAE | 48 通道，CPU F32 | `2664×48` latent，666 行已观测。相机 ID、位置、观察位通过精确检查 | Rust 编码未实现 |
| T5Gemma encoder 和 tokenizer | BF16 分片，CPU F32 | 原模板指令 `拧开瓶盖，倒水。`，154 个有效 token。Token IDs 以紧凑 JSON 序列化后 SHA256 为 `6cac30f117a6a4b652fa4412a29415d42d754824a52a73057141f3db86aa6707` | Rust 编码未实现 |
| DA3-LARGE-1.1 | 发布 safetensors，CPU F32 | `8×2160×1024` 几何特征，2160 个 token 均有效 | Rust 编码未实现 |
| Astribot S1 后处理 | 发布 profile/stats，CPU F32 | CLI、HTTP 的 `24×25` 解码 JSON 一致，600 个分量的有效位与官方一致 | 当前由离线 CPU codec 执行 |

同一合成观测使用 [make_observation.py](make_observation.py) 生成，`observation.json` SHA256 为
`4270b592892a3753a239a75798ccac9c05be466e618374cbdd5411e952a5a03a`。官方噪声 seed 42，显式噪声，一步 Euler。
完整请求共 228,723,138 字节，SHA256 为 `7fa1b80fe0d8d228b4e700dc89a6020fe3789076826ddd3803242d7b1ac11fab`。
Q4_0 Base 的 CPU CLI 与 HTTP 200 均通过同文件官方图的量化门槛。视频相对 RMSE `2.7909e-6`、max abs `2.6914e-5`，
动作相对 RMSE `4.0806e-6`、max abs `9.4815e-6`。观察位及被屏蔽动作值精确匹配。解码后对照官方图的最大位移分量误差
为 `5.96e-7`，最大姿态误差 `2.41e-6` 弧度，最大夹爪误差 `4.65e-4`（profile 单位）。此次回放使用
weight-only 修复后的构建。最终版二进制另完成了上文的短请求矩阵和 Vulkan 容量检查。本机回放证据位于
`target/motubrain2-contract/released-encoders/outputs/q4_0-comparisons.json` 和 `q4_0-http-report.json`。

发布 profile SHA256 为 `4228c183d236e46f9edca93349843d0c8416966c29e085ab1183fc9a86da72a8`，
stats SHA256 为 `0ab46c47d47eb36340ddd1bb3f6cbc63392b97147f2e65e18d981698c60fdc22`。
在 8×2160×1024 几何和 4096×3584 文本的合成输入上，逐行 F32 序列化得到 395,301,915 字节，符合两入口的 384 MiB 限制。

## 后续适配

当前是**部分适配**。L1 交付预编码 WAM 双入口和离线观测桥接。发布权重的三摄像头回放使用一步采样，
完整 30 步和真实录制序列待验。Base 主干输出连续张量，JEV、文本生成和流式文本协议不适用。

| 层 | 能力 | 实现 | 验证及后续工作 |
| --- | --- | --- | --- |
| L1 | 真权重设备数值 | Vulkan 投影、注意力与主机更新组成混合路径 | WAM 与 Vulkan 维护者验证 BF16 attention 精度策略，按现有容差复测真权重 |
| L2 | 原生观测和动作 codec | Rust 原始观测入口未实现，已有 Python 离线桥接 | WAM 维护者接入 Wan VAE、T5Gemma、DA3 和动作 codec，再校验 CPU 与 GPU 的端到端输出 |
| L2 | 视频像素解码 | 未实现，固定官方 sampler 返回 latent | WAM 维护者用发布 VAE 固定解码逆映射，验证像素输出 |
| L3 | 完整设备驻留 | 未实现，当前按块上传权重 | WAM 与 Vulkan 维护者复用共享设备图、权重分片及缓冲区调度，验证全尺寸设备请求 |
| L3 | WAM MXFP8 | 未实现，ModelScope 快照未提供 MXFP8，仓库缺少对应投影 | Vulkan 维护者补共享算子并用同权重 Oracle 验证 |

## 复审与回归

复审修复了 F16 与块量化的激活精度，补齐零行几何特征校验、互斥选项和 `--threads` 格式检查。原生目录与 GGUF
均拒绝 `--image-upscale`，文件和 stdin 的输出一致。严格 Vulkan 启动时校验最大投影容量，推理前校验请求所需
的注意力缓冲区。Vulkan 回归测试构造超过设备容量的请求，验证所需和可用字节数的错误提示。HTTP 实测上传未完成时
并发请求收到 429，停滞上传在 120 s 时收到 408，之后的预测成功。请求 Content-Type 不符时返回 415。

改动集中在 `src/models/motubrain2`、必要的 CLI/HTTP 注册接线、转换器和 Oracle。用 `rg` 追踪分派和算子调用。
`LinearExecutor`、`ComputePool`、RMS、SiLU、在线注意力与 RNG 使用已有共享实现。Cargo metadata 比较的九个 bin
目标名称与路径一致。
双二进制 `release-fast` Vulkan 构建、默认特性的 `cargo check`、格式检查以及 Motubrain 的 25 项 Python 测试通过。
重建时默认 debug lib suite 跑过 Motubrain 的 4 项测试，随后在 Vela3 D3 的 NEON 未对齐指针断言中止。
同一测试在干净的 `5653eda` 基线上重现。独立 Cargo target 下重跑 `release-fast` lib suite，开启
`vulkan,parity-trace`，记录 2343 通过（含 4 项 Motubrain）、11 失败、357 忽略。基线同配置为 2339 通过、
11 失败、356 忽略。失败名单逐项一致，涉及 Z-Image NEON、Gemma4/Qwen3 诊断检查和需要 Vulkan ICD 的算子测试。
新增的 Vulkan 容量测试在 MoltenVK 单独通过。
