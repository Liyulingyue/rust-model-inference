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

每行都是 WAM 主干和 Euler。CLI 为 `--world-action-request base-request.json`，HTTP 为以相同文件向
`POST /v1/world/actions` 提交 JSON。对应 `smoke.py` 的 `--compute cpu|auto|vulkan`。小夹具、真实权重和失败记录分别如下。

BF16 激活在图指定边界舍入，点积、归一化与 Euler 更新使用 F32 算术或共享核的高精度归约。F16 用于权重存储，
图激活为 F32。量化投影走共享 Q8_0 或 Q8_K 激活准备和 F32 输出，未量化投影保留 BF16 权重。Q/K/V 仅用于本次
attention，没有持久 KV cache。严格 Vulkan 使用设备投影和在线注意力，主机负责 RoPE、归一化、门控和采样。

| 存储 | 请求策略 | CLI 真权重 | HTTP 真权重 | 实现 | 验证 |
| --- | --- | --- | --- | --- | --- |
| BF16 safetensors | CPU | 通过 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| BF16 safetensors | Auto | 无设备回退 CPU，通过 | 未运行 | 已实现 | 未完成 |
| BF16 safetensors | Vulkan | 失败，视频相对 RMSE 3.179% | 未运行 | 已实现 | 失败 |
| BF16 GGUF | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| BF16 GGUF | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| BF16 GGUF | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| F32 | CPU | 通过 | 200，通过，与 CLI 数值一致 | 已实现 | 通过 |
| F32 | Auto | 通过，投影与 attention 使用 Vulkan，也有小投影在 CPU | 请求超时 | 已实现 | 失败 |
| F32 | Vulkan | 失败，设备投影超时 | 500，设备投影超时 | 已实现 | 失败 |
| F16 | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| F16 | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| F16 | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q8_0 | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| Q8_0 | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| Q8_0 | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_0 | CPU | 失败，视频 max abs 0.1533 | 200，与 CLI 数值一致，同一门槛失败 | 已实现 | 失败 |
| Q4_0 | Auto | 未完成 | 未运行 | 已实现 | 未完成 |
| Q4_0 | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_1 | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_1 | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_1 | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_K | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_K | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| Q4_K | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q5_K | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| Q5_K | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| Q5_K | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |
| Q6_K | CPU | 未运行 | 未运行 | 已实现 | 未运行 |
| Q6_K | Auto | 未运行 | 未运行 | 已实现 | 未运行 |
| Q6_K | Vulkan | 未运行 | 未运行 | 已实现 | 未运行 |

| 参考对照 | 视频相对 RMSE / max abs | 动作相对 RMSE / max abs |
| --- | --- | --- |
| BF16 CPU CLI、HTTP | `0.027184 / 0.093874` | `0.012662 / 0.046875` |
| BF16 Auto CLI（CPU 回退） | `0.029551 / 0.118042` | `0.018241 / 0.074219` |
| BF16 严格 Vulkan CLI | `0.031788 / 0.108719` | `0.014406 / 0.066406` |
| F32 CPU CLI、HTTP | `2.0034e-5 / 1.0345e-4` | `6.1802e-6 / 3.1488e-5` |
| F32 Auto CLI | `2.3790e-5 / 1.0513e-4` | `4.6702e-6 / 2.1188e-5` |
| Q4_0 CPU CLI、HTTP | `0.035044 / 0.153311` | `0.019688 / 0.101603` |

BF16 严格 Vulkan CLI 提交 764 次设备投影及 96 次设备注意力。F32 Auto CLI 有 642 次设备投影及 96 次设备注意力。
同机短请求计时见 [performance.json](performance.json)。F32 严格档在 FFN down 投影遇到 Vulkan fence timeout。
F32 Auto HTTP 达到测试客户端的 1800 s 超时。这组运行有同机并发工作负载。

BF16 层输出在第一个 block 已有小差异，视频相对 RMSE 为 CPU `0.001044` 和 Vulkan `0.000873`，
第二步末层为 `0.02511` 和 `0.03660`。核对发现 PyTorch CPU FlashAttention 在 512-key 块中将移位指数舍入到
BF16 再乘 V。共享 Rust/Vulkan 在线注意力保留 F32 指数项。仅用于诊断，将官方图的 attention 切到 math SDPA，
同一份 Vulkan 输出对照的视频相对 RMSE 为 `0.02691`。CPU 与 Vulkan 两份 Rust BF16 输出之间仍有 `0.03013`
视频相对 RMSE。正式门槛继续使用原始 PyTorch 默认后端。RMS、RoPE、SiLU/SwiGLU 与 bias 位置的小探针符合发布计算图。

Q4_0 存储损失单独由两份官方参考得到。相对 F32，视频/动作相对 RMSE `0.14483 / 0.11795`，
max abs `0.54320 / 0.56301`，余弦 `0.98983 / 0.99356`。这是固定合成输入的张量误差。

## 小夹具双入口

3 层、3 步、含跨相机交错 token、padding 和层级几何特征。每格为两入口的同文件对照，各档在
CPU、Auto、Vulkan 共 60 项通过。CPU 的设备计数为 `0/0`，Auto 为 `0/18`（投影在 CPU），严格档为
`165/18`（设备投影/注意力），两入口计数一致。无 Vulkan 库时，Auto 两入口回退 CPU，计数为 `0/0`。
下表指标为三策略与两入口的最差值。机内缓存清理后，按 README 可再生成请求、Oracle 与 smoke 报告。

| 存储 | CPU CLI/HTTP | Auto CLI/HTTP | 严格 Vulkan CLI/HTTP | 视频相对 RMSE / max abs | 动作相对 RMSE / max abs |
| --- | --- | --- | --- | --- | --- |
| BF16 safetensors | 通过 | 通过 | 通过 | `.001949 / .006470` | `.001558 / .007813` |
| BF16 GGUF | 通过 | 通过 | 通过 | `.001949 / .006470` | `.001558 / .007813` |
| F32 | 通过 | 通过 | 通过 | `2.12e-7 / 1.17e-6` | `1.66e-7 / 7.21e-7` |
| F16 | 通过 | 通过 | 通过 | `.000109 / .000344` | `.000081 / .000314` |
| Q8_0 | 通过 | 通过 | 通过 | `.002247 / .008403` | `.001943 / .006714` |
| Q4_0 | 通过 | 通过 | 通过 | `.002236 / .008501` | `.001911 / .005507` |
| Q4_1 | 通过 | 通过 | 通过 | `.002386 / .006902` | `.001922 / .007700` |
| Q4_K | 通过 | 通过 | 通过 | `.003107 / .010807` | `.002463 / .008255` |
| Q5_K | 通过 | 通过 | 通过 | `.003257 / .009290` | `.002990 / .012926` |
| Q6_K | 通过 | 通过 | 通过 | `.003470 / .011820` | `.002500 / .008303` |

## 组件与后续层

当前是**部分适配**。L1 包含 WAM 主干的预编码输入和双入口，矩阵中的真权重缺项仍需执行。L2 是原始观测链路。
L3 是完整设备驻留和可选 MXFP8。Base 主干输出连续张量，因此 JEV、文本生成和流式文本协议不适用。

| 组件 | 权重 / 计算 | 接入及证据 | 验证 | 剩余工作 |
| --- | --- | --- | --- | --- |
| Wan2.2 观测 VAE | 官方 48ch，预处理 F32、encoder 精度由官方组件确定 | Python 离线已实现。小 Wan 编码后送入 CPU CLI 与 HTTP，输出一致 | 小夹具通过，发布权重未运行 | L2 获取匹配权重并复现三摄像头输入，补原生和设备路径 |
| T5Gemma 文本与 tokenizer | `google/t5gemma-9b-9b-prefixlm-it`，BF16 | Python 离线已实现。小模型实测双入口。公开 tokenizer 对发布样例的模板输出 154 个有效 token | tokenizer 已运行，发布 encoder 未运行 | L2 需要获准访问权重，补真实 token 与 encoder 输出对照 |
| DA3 几何 | DA3-LARGE-1.1，官方计算 | Python 离线接入官方 extractor。Rust 主干已消费夹具的八层几何输入 | 发布 encoder 未运行 | L2 获取匹配权重，验证官方特征 mask、投影输入与完整观测回放 |
| Astribot S1 后处理 | 发布 profile 与 stats JSON，F32 | Python 离线已实现。对合成 24×55 回放，发布 codec 输出 24×25 且与参考一致 | 通过离线回放 | L2 验证真实观测数据的同权重输出 |
| 视频像素解码 | Wan2.2 VAE | 未实现。固定官方版本返回 latent | 未运行 | L2 固定逆映射并用发布 VAE 验证 |
| 设备驻留 | 共享 Vulkan | 线性投影和注意力已接，主干逐块上传 | 混合路径见上 | L3 由 WAM 与 Vulkan 维护者用共享设备图和权重分片支持验证全尺寸 |
| WAM MXFP8 | 可选官方 CUDA Blackwell | 未实现。该 ModelScope revision 未提供 MXFP8 文件，仓库缺少 MXFP8 投影 | 未运行 | L3 由 Vulkan 维护者补共享算子和同权重 Oracle |

离线桥接委托固定官方代码。`sampling.json` pin 的发布 profile SHA256 是
`4228c183d236e46f9edca93349843d0c8416966c29e085ab1183fc9a86da72a8`，stats 是
`0ab46c47d47eb36340ddd1bb3f6cbc63392b97147f2e65e18d981698c60fdc22`。
发布模板样例指令为 `拧开瓶盖，倒水。`。在 8×2160×1024 几何和 4096×3584 文本的合成输入上，
流式 F32 十进制序列化得到 395,301,915 字节，在 CLI/HTTP 的 384 MiB 限制内。该测试验证序列化容量。

## 复审与回归

复审后新增了零行几何特征校验和回归测试。小 BF16 请求通过 CLI 和 HTTP，输出相同，官方对照相对 RMSE
为 `0.001949 / 0.001574`。目录与 GGUF 现在都经过 world/action 参数校验，实测同样拒绝 `--image-upscale`，
文件与 stdin 的输出一致。严格 Vulkan 在模型启动检查最大投影缓冲区需求。HTTP 实测上传未完成时并发请求收到 429，
停滞上传在 120 s 时收到 408，之后的预测成功。请求 Content-Type 不符时返回 415。

改动集中在 `src/models/motubrain2`、必要的 CLI/HTTP 注册接线、转换器和 Oracle。用 `rg` 追踪分派和算子调用；
复用 `LinearExecutor`、`ComputePool`、RMS、SiLU、在线注意力与 RNG。Cargo metadata 比较的九个 bin 目标名称与路径一致。
本机改前 `cargo test --locked --profile release-fast --lib` 记录 2171 通过、0 失败、155 忽略。
双二进制 `release-fast` 构建、格式检查、带 `vulkan,parity-trace` 的 `cargo check` 以及 Motubrain 的 17 项 Python 测试通过。
重建时默认 debug lib suite 跑过 Motubrain 的 4 项测试，随后在 Vela3 D3 的 NEON 未对齐指针断言中止。
同一测试在干净的 `5653eda` 基线上重现。`release-fast` 优化 lib suite 开启 `vulkan,parity-trace` 时记录 2343 通过、
11 失败、356 忽略。失败项属于 Z-Image NEON、Gemma4/Qwen3 诊断检查和需要 Vulkan ICD 的既有算子测试。
