# Confucius4-T3PO 实测记录

**状态为部分适配，Experimental。** [使用方式](../../../docs/develop/CONFUCIUS4_T3PO.md) · [复现命令](README.md) · [逐组合覆盖](matrix.csv) · [逐步 logits 指标](metrics.csv) · [同机计时](performance.json)

## 参考与输入

2026-12-26，Apple M3 Max，64 GiB，macOS 27.3，MoltenVK，Rust 1.99.1。Rust 用 `release-fast` 和 `vulkan`，同一个二进制选择 CPU、Auto 或严格 Vulkan。固定 8 线程、单序列、预填充分块 128、上下文 1024。未计模型加载时间。

- [有道原始 checkpoint](https://huggingface.co/netease-youdao/Confucius4-T3PO/tree/070c30dfbca9944f9bef52e0968334090e55e2b5) 与 [ModelScope](https://modelscope.cn/models/netease-youdao/Confucius4-T3PO/files?Revision=13f003f3634b7681a6071bcbb170e1a2c998e4d2) 的八片 BF16 源文件大小和 SHA-256 一一匹配。按分片校验了实际字节。测试盘容量有限，读取已下载部分后，余下部分按 Range 读入内存。可用完整本地分片复现。Transformers 4.51.3 / PyTorch 2.9.1 的参考逐层扩展到 F32，使用 6 线程、因果掩码、eager 注意力，不复用 KV。
- [官方 GGUF](https://huggingface.co/netease-youdao/Confucius4-T3PO-GGUF/tree/86d1098305f8acf2f025d6c4359640fb657ec491) 与 [ModelScope](https://modelscope.cn/models/netease-youdao/Confucius4-T3PO-GGUF/files?Revision=7b0ddc439d8e26a3774d0698ac92931378fce4fa) 的发布清单对应。用发布方指定的 [llama.cpp 5202104b](https://github.com/ggml-org/llama.cpp/tree/5202104b59ada9005db079eea43882a2b7bf5802) 读取与 Rust 相同的 GGUF。CPU 参考关闭 Flash Attention、BLAS、Accelerate、Metal 和 OpenMP。
- [有道 Python 实现 0ac9d0c8](https://github.com/netease-youdao/Confucius4-T3PO/tree/0ac9d0c806f8f139ebaa83d394ffbd5057ff3ae3) 提供提示词、等待策略和官方 OpenAI 客户端。客户端和 HTTP 原生接口都连接本机服务，二者的比较检验协议。独立数值参考来自前两项。

| 权重 | 文件字节数 | SHA-256 |
|---|---:|---|
| `Confucius4-T3PO-Q5_K_M.gguf` | 10508871200 | `019b162a8fdff3edb1e2469445043fc2ebb0de0fbda9ca6454bc86b5898fac35` |
| `Confucius4-T3PO-BF16-Q4_0.gguf` | 8316999168 | `d6b167162cc4b91857ea15e9351b72394887682300f74c69ff5cdcbf7c6d485b` |

官方 Q5_K_M 和本地 Q4_0 的 152064 个词表项、词元类型、151387 条合并规则和 621 字符的模板逐项相同。各个整模文件与对应导出规则中的 579 个张量名、shape 和类型一致。Q5_K_M 含 289 个 Q5_K、49 个 Q6_K 和 241 个 F32 张量。Q4_0 的 338 个矩阵全是 Q4_0，向量为 F32。

## 对齐方法与结果

[用例生成器](fixtures.py) 从 HF tokenizer 和官方模板产生完整输入序列。Rust 对比全部 prompt ID。llama.cpp 对前三条独立分词。下表为固定前缀下的目标延续，包含停止 ID。

| 用例 | 输入 token 数 | 目标延续 |
|---|---:|---|
| `hello`，你好，世界！ | 236 | `9707 11 1879 0 151645` |
| `morning`，Good morning. | 235 | `105083 52801 1773 151645` |
| `wait`，我 | 233 | 先等待，强制重试 `40 151645` |
| `mixed`，含中文、英文、温度、表情与历史 | 257 | 仅分词 |
| `english`，含连续空格、缩写与历史 | 249 | 仅分词 |

每一步保留相同输入历史，直接核对未处理的 argmax，再核对施加一次 1.05 重复惩罚后的贪心 ID。`wait` 首步保留原始停止结果，同时再屏蔽两个停止 ID 计算强制重试。数值检查使用全部 152064 个原始 logits。阈值在运行前确定，沿用仓库 Qwen3 的相对 L2 上限 0.05，另要求余弦 ≥ 0.998，KL(参考 ‖ 实现) ≤ 0.01。任一项或任一 ID 不符，该步即失败。量化、SIMD、注意力和采样概率按误差评估。

### 相同 GGUF 的 Rust 与 llama.cpp

每行是 CPU、Auto、Vulkan 三次独立回放中最差的指标。步数按每种策略各自计算。首步对应预填充，后续为单 token 解码。`verify.py` 在数值门槛未通过时返回非零。

| 权重 | KV | 原始 / 贪心 ID | 全指标通过 | 最大相对 L2 | 最小余弦 | 最大 KL |
|---|---|---|---:|---:|---:|---:|
| Q5_K_M | F32 | 11/11 · 11/11 | 10/11 | 0.0519421 | 0.998651 | 0.00109894 |
| Q5_K_M | F16 | 11/11 · 11/11 | 7/11 | 0.0608582 | 0.998249 | 0.000284134 |
| Q4_0 | F32 | 11/11 · 11/11 | 11/11 | 0.0240371 | 0.999748 | 0.00011183 |
| Q4_0 | F16 | 11/11 · 11/11 | 11/11 | 0.0224219 | 0.999765 | 3.34202e-05 |

Q5_K_M 的偏差只超出相对 L2 门槛。F32 KV 出现在 `wait` 的最后一个停止位置。F16 KV 出现在 `hello[0]`、`morning[1]`、`wait[0]`、`wait[1]`。三条路径都保留原阈值和失败记录。另对这些超限位置的原始 logits 做 softmax，首选 ID 与次选 ID 的最小 logit 差在 llama.cpp 和 Rust 中分别为 2.387 和 2.317。首选概率的最大绝对差约为 0.00503，发生于 F16 KV 的 `wait[0]`。这解释了这些样例的选择为何稳定，其他输入仍可能出现译文或等待时机分歧。

### 不同权重精度的漂移

以未量化的 Transformers 结果为参考，对比 llama.cpp 和 Rust 的同一组固定前缀。Rust 取三种策略中最差的指标。这里混合了权重存储、激活量化、KV 和执行实现的差异，单独记录，不用作判断 Rust 实现是否正确的门槛。

| 权重 | KV | 推理实现 | 贪心 ID | 最大相对 L2 | 最小余弦 | 最大 KL |
|---|---|---|---:|---:|---:|---:|
| Q5_K_M | F32 | llama.cpp | 11/11 | 0.127553 | 0.992698 | 0.000692668 |
| Q5_K_M | F32 | Rust | 11/11 | 0.120168 | 0.993446 | 0.00245588 |
| Q5_K_M | F16 | llama.cpp | 11/11 | 0.128957 | 0.992029 | 0.000494326 |
| Q5_K_M | F16 | Rust | 11/11 | 0.106574 | 0.994911 | 0.000340674 |
| Q4_0 | F32 | llama.cpp | 11/11 | 0.208391 | 0.978062 | 0.00896142 |
| Q4_0 | F32 | Rust | 11/11 | 0.21403 | 0.976848 | 0.0108436 |
| Q4_0 | F16 | llama.cpp | 11/11 | 0.208415 | 0.97805 | 0.0103186 |
| Q4_0 | F16 | Rust | 11/11 | 0.214672 | 0.976718 | 0.00952803 |

### Q5_K_M 误差定位

另取 ChatML 的 11-token system 前缀，以 `parity-trace` 和同版本 llama.cpp 的图回调核对第 0 层。归一化输出相对 L2 为 0，旋转后 Q、K 分别约为 8.94e−8 和 4.14e−8。以下数值为相对 L2。

| KV 与参考构建 | 注意力值归约后 | FFN 输出 |
|---|---:|---:|
| F32 | 3.84e−7 | 6.04e−5 |
| F16，原生 ARM | 1.47e−3 | 1.03e−2 |
| F16，参考额外关闭 FP16 向量算术 | 1.45e−4 | 6.24e−3 |

这台 ARM 上的 F16 点积累加精度不同。Rust 的半精度向量路径使用加宽累加，参考原生构建可使用 FP16 向量累加。仅为诊断，用 `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+nofp16` 重新编译临时参考副本。首层差距缩小。进入 Q8_K 激活重新量化后，小偏差可以跨舍入边界，后续层继续放大。该实验能解释部分差异，不能把全部残差归因于一个算子。正式结果保留原生参考和正常 SIMD。

用同一份 GGML 的 `quantize_row_q8_K_ref` 和 `dequantize_row_q8_K` 单独处理两边捕获的每层注意力归一化输出，每次 11 × 5120 个数。第 0 层两边的相对 L2 都为 0。第 1 层在 F32 KV 下，量化前的相对 L2 为 2.86e−5，有 4 个块各 1 个值跨过舍入边界，反量化后为 1.46e−3。F16 KV 下为 6.62e−3 和 1.18e−2，198 个块有变化。此处计数用于检查激活误差怎样传播，不要求两次量化的字节相同。

## 实际入口与设备

本轮 Q4_0 完成了下列全部入口检查。Q5_K_M 的 `pilot_pass` 和计时来自本分支早期构建，覆盖三条单段译文、官方客户端、普通聊天、JSON、SSE 和 JEV。包含多段历史和固定种子的扩展入口及计时正在复测。两份权重的 11 步数值回放均已在投影优化后的构建上完成。

CLI 和 HTTP 的逐组结果见[矩阵](matrix.csv)。`cli_text` 核对 CLI 的三个单段译文与普通贪心输出。`http_protocol` 核对 HTTP 响应、客户端事件、SSE 和跨请求状态是否与 CLI 一致。`all_entries` 要求两者都通过。三条预期分别为 `Hello, world!`、等待后强制提交 `I`、`早上好。`。

- CLI 和 HTTP 以 `native`、`low`、`high` 运行双向翻译与等待，检查 `flush=false` 后带回 `pending` 的续译。多段输入为 `["你好，世界！","我","喜欢 Ru","st。"]`。同时对照 JSON、SSE、官方客户端事件及历史提交。普通 chat 使用贪心和固定种子 42 两组参数。JEV 检查单项、分组的标签及每项概率，绝对误差上限 1e−5。
- 真实 CLI 错误用例覆盖架构不匹配、`--prompt` 后紧接另一个参数、方向、延迟模式、与同传冲突的采样选项、零输出预算、超出上下文、非数字温度、思考模式及服务模式参数冲突。HTTP 拒绝非法方向、片段数、未知参数、越界 token ID 和输出预算。单测另外验证占用中的生成槽返回 429。
- 主机负责 BPE、嵌入、RMSNorm、QKV 偏置、RoPE、注意力、KV、残差、激活、LM head 与采样。Vulkan 执行 48 层中的 Q/K/V、注意力输出、gate、up、down 投影。CPU 直接走主机解码器，显式投影计数可以为零。Auto 与 Vulkan 以 `scope=host_linear` 和设备提交数为准。
- 同一份 GGUF、同一 KV 在 11 步回放中，CPU 走主机解码，Auto 记录 1536 次主机投影、1152 次设备投影和 1153 次提交，严格 Vulkan 记录 0 次主机投影、2688 次设备投影和 2689 次提交。`vs_cpu_steps` 按同一误差门槛单独检查 Auto 和严格 Vulkan 相对 CPU 的差异。`cli_projections`、`http_projections` 汇总实际入口的投影位置。
- 对测试子进程隐藏 ICD 时，严格 Vulkan 报错退出，Auto 走 CPU，未检测到设备提交。不会更改系统驱动配置。

## 覆盖与回归

- [矩阵](matrix.csv)中 `k_probe_*` 与 `k_prefill_*` 分别表示第 0 层完整 K 矩阵与同格式 GGML 参考的单行和 128 行投影。23 种存储各测 CPU、Auto、严格 Vulkan。每组报告最差一行。单行的 Auto 全部选择 CPU，128 行的 Auto 全部选择 Vulkan。严格 Vulkan 在两种行数下都提交到设备。单行最大相对 L2 为 0.005580，最低余弦为 0.999984，128 行分别为 0.013050 和 0.999915。最差结果都来自 IQ4_NL。混合配方 Q5_K_M 的组成类型分别列出。`not_run` 保留未完成的整模项，矩阵中的 KV 列只用于整模。`repo` 表示仓库直接导出，`ggml` 为仅验证打包算子的外部格式。
- [明细](metrics.csv)逐步记录固定前缀的观察。`hf_to_llama` 和 `hf_to_cpu` 分别记录 llama.cpp 和 Rust CPU 的跨精度漂移，`llama_to_*` 是对同一 GGUF、同一 KV 的实现检查。三条策略独立运行，若一组每步的所有指标和 ID 均相同，则合并为 `llama_to_cpu+auto+vulkan`。数字保存到 8 位有效数字，验收时在原始值上比较。
- ARM Q4_0 优化只改变 `PreparedRows` 已选中四行批量路径时每个块的整数点积。唯一直接调用来自 `src/ops/kernel/mod.rs`，要求至少四行、待算投影都暴露 `scalar_q4_0_bytes`。自定义 kernel、混合组、行尾、非 ARM、无 dotprod 和强制标量保留回退。测试覆盖全部 256 种打包字节、有符号极值、跨行步长、输出尾部和混合组。共享会话原构造入口仍用批量 32 和默认低位设备策略。
- 对比基线 `a1f9f3a2` 的 Qwen3-0.6B Q4_0 和 Q8_0，CPU、Auto 和严格 Vulkan 共六组 CLI 和 HTTP 结果相同。每组提示词 29 个 token，输出 `Hello, world!` 共 4 个 token，HTTP 正常停止，同传入口返回 404。另对 269 个输入 token 的 Q4_0 测 128 和 3 两种预填充分块。`cli_http_agreement` 的真实 Q8_0 贪心和温度用例通过。
- `cargo test --locked --lib -- --test-threads=3` 在基线上 2504 通过、202 忽略，在本分支上 2514 通过、203 忽略。两次都有相同的 3 个失败，分别是 `models::qwen3::asr::mel_encoder::tests::full_attention_reduces_values_like_ggml_f32_dot`、`ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise`、`ops::rope::tests::mrope_matches_ggml_sincos_bits`。保留原断言。
- `release-fast + vulkan` 的定向测试在默认和 `RMI_SCALAR=1` 下各 21 项通过。另跑 3 项显式设备测试，覆盖 QKV 偏置、扩大批量和低位权重。Sophon Talker 6 项通过、2 项忽略。两个正式程序的单测合计 9 项通过，文档测试 2 项通过。`cargo check --locked --all-targets`、`parity-trace` 的 `inference_parity` 编译检查、格式及默认值审计通过。可执行目标与基线一致。未跑全部集成测试。

- `scripts/ci-python-suite.sh` 使用 CI 的隔离依赖。工作树在 APFS 上有 556 项 pytest 和 133 项 unittest 通过、56 项跳过，另有 1050 个子用例通过。基线为 549 项 pytest 和 133 项 unittest 通过。将测试临时目录放在 exFAT 上，两边都出现 119 项失败，涉及不支持硬链接和额外目录项等。新转换器与参考脚本的 7 项测试在这两种文件系统上均通过。实际模型均位于 exFAT 卷。
### 分层计划

1. 本层包含权重校验、转换、同传与普通文本运行时、CLI、HTTP、JEV、共享投影分发和对照工具。整模证据限于上表权重，未通过的数值步保留在明细里。
2. 模型适配维护者继续按矩阵补齐 `repo` 中未跑的整模项和 Q5_K_M 的数值排查。当前磁盘无法同时保留完整原始分片和额外的 15.7 GB Q8_0、29.6 GB 半精度或 59.1 GB F32 单文件。首层投影和合成小张量测试都不能替代这些结果。
3. 模型适配维护者补充外部打包配方的逐文件验证，IQ 格式需要记录实际校准集和配方。若要做常驻设备整图，需由通用解码器和 Vulkan 维护者先为 QKV 投影补上偏置，随后验证注意力、KV、输出层和回退。当前严格 Vulkan 指七个投影的设备路径。
