# Qwen4 validation

主机：MacBook Pro M3 Max，16 核，64 GB，macOS；Rust `--profile release-fast`；
llama.cpp `230c2d5d6` CPU 构建（`GGML_METAL=OFF`）。
日期：2026-12-08。以下是原固定版本的历史测量；新对照及 MTP 修正记录在 [新版参考复验](upstream-recheck.md)，
不同版本的数值和接受率不混用。

## 权重

```text
models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf  22,655,508,576 B
models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf  11,520,258,240 B
models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf                                            899,283,200 B
```

SHA256 见 [sha256.txt](sha256.txt)。

另外，官方 FP8 来源的 33 个分片（60,165,780,266 B）下载至 `models/Qwen4-35B-A3B-FP8/`，
逐片与 Hugging Face `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` 的 [LFS SHA256](official-fp8.sha256) 匹配。
根 config、索引、预处理、基础 tokenizer 配置、以及 `tokenizer-compat/tokenizer.json` 与官方文件一致；
`tokenizer-compat` 下的配置与模板仅 CRLF/LF 不同。

## Tokenizer

Prompt 文本（含 ChatML 与空 thinking 块）：

```text
<|im_start|>user
你好，请介绍一下你自己。<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- Rust：`[248045, 846, 198, 109266, 3709, 96220, 113552, 111522, 1710, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]`
- llama.cpp `/tokenize`：完全相同的 18 个 ID。

## Greedy 对齐

| prompt | Rust | llama.cpp | 结果 |
| --- | --- | --- | --- |
| `Hello` | `Hello! How can I help you today?` | 同左 | 10/10 token 一致（含结束 ID 248046；上限 16） |
| `你好，请介绍一下你自己。` | `你好！我是千问，由阿里巴巴集团自主研发的大语言模型。\n\n我可以帮你做很多事情，比如：\n\n- **回答问题**：从日常知识到` | 同左 | 32/32 token 一致 |

命令：

```bash
./target/release-fast/rust-model-inference --model <shard1> --prompt '你好，请介绍一下你自己。' \
  --max-tokens 32 --temp 0 --compute cpu --max-context 128 --threads 16

# llama.cpp
curl -s -X POST http://127.0.0.1:18080/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"<|im_start|>user\n你好，请介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","n_predict":32,"temperature":0,"top_k":1,"top_p":1,"min_p":0,"cache_prompt":false,"stream":false}'
```

## 入口

- CLI 文本：通过（见上）。
- CLI 图像：`--mmproj mmproj-F16.gguf --image /tmp/qwen4_test.png`（768×768，
  红底蓝方块，576 vision tokens），输出
  `The image contains two colors: red and blue.`；vision 编码 25.8 s，prefill 92.1 s，
  decode 3.7 tok/s（16 线程）。
- HTTP 文本：`POST /v1/chat/completions`（model ID 为首片文件名 stem），
  `usage={prompt_tokens:18, completion_tokens:32}`，内容与 CLI 中文 32-token 输出一致。
- HTTP 图像：同一张 256×256 红底蓝方块，Rust 回答 “The image contains two colors: red and blue.”，
  llama.cpp 回答 “red, blue”。这是语义冒烟测试；服务端模板不同，不做 token 或耗时对比。
  生成预算超限的文本和图像请求，无论 stream 开关均在生成前返回 400。
- JEV 文本：`--jev --jev-context '今天天气很好，适合出门。' --jev-question '天气如何？'
  --jev-option '好' --jev-option '坏'` → choice A，A=0.9938 / B=0.0062；HTTP `/v1/jev/score`
  同样选 A（0.9937559）；`/v1/jev/image` 选 red and blue（0.9997543）。
- 分组文本 JEV：同一“天气”二选一，CLI BlockChoice 与 HTTP `/v1/jev/grouped` 均选 A；
  HTTP A=0.99996984。后续的 [分组图像验证](vision.md) 单独记录。
- `--compute auto`：无 Vulkan 构建时回退 CPU；严格 `--compute vulkan` 由
  `HybridSession` 报“不支持完整设备路径”。

## 数值边界

双方同一 GGUF，Rust F32 KV。UD-Q4_K_S 对照原始 llama.cpp 默认 KV；Q8_0 使用 llama.cpp
`--no-repack --flash-attn off -ctk f32 -ctv f32`。分数减去各自 top-1 再对齐，
消除 log-softmax 的加性常数；只统计双方 top-10 都出现的条目。不是全词表 logits 数值对齐。

| 样本 | 相交分数数目 | 中心化分数 RMSE | 最大绝对误差 | 平均 top-5 交集 |
| --- | ---: | ---: | ---: | ---: |
| 英文，UD-Q4_K_S | 84 | 0.961 | 3.440 | 4.40 / 5 |
| 中文，UD-Q4_K_S | 273 | 0.945 | 4.597 | 4.22 / 5 |
| 中文，官方 FP8 → Q8_0 | 136 | 0.869 | 3.395 | 4.25 / 5 |

短提示冒烟门槛是 RMSE ≤ 1.6、平均 top-5 交集 ≥ 4、greedy ID 一致。排序与分数有差异，
不要求逐位相同。图像只比了答案含义，未对拍图像 logits。

同机单次中文实测：Rust prefill 5.57 s、decode 3.70 token/s，llama.cpp prefill 0.98 s、
decode 4.03 token/s。Rust 预填充较慢；当前 HC 投影仍有逐行工作，但这些总计时没有分解
各算子耗时，不能把差距全部归因到 HC。不是稳态性能基准。

## 官方 FP8 → Q8_0 独立复验

- 完整源通过固定修订逐片 SHA256 检验。转换器输出 Q8_0 主模型 **59,979,779,872 B / 912 张量**，
  配套 F16 mmproj **899,282,848 B / 334 张量**。两份文件均完成 CPU 推理：中文自介 CLI 与 HTTP
  的 16-token 输出相同；HTTP 256×256 测试图回答 red and blue。
- 旧实现误用了 Qwen3.5 的 GDN epsilon-floor L2，且强制标量，导致实际 Q8_0 在无 repack
  Oracle 的第 3 个 token 分岔。Qwen4 现在用 pinned 图的 RMSNorm(eps / width) 后乘 1/sqrt(width)，
  默认走共享算子的 CPU SIMD 分发。修正后，同一 Q8_0 GGUF、同一 18 个输入 token、F32 KV、
  无 repack Oracle 上 **16/16 greedy ID 一致**，通过本页数值门槛。默认 repack 的 Oracle 使用另一组
  CPU 内核，首个 greedy ID 仍不同，未声称与该配置对齐。

## QSA：实际稀疏选择

- 标准 Q4_K_S，`top_k=2048`、块大小 4。提示用 `'alpha beta gamma delta ' * 515`
  加 `'Continue the pattern with exactly one word.'`，ChatML 后两端 **2080 行**。Rust CLI
  `--max-context 2304 --prefill-batch-size 64 --temp 0 --max-tokens 1` 与固定 llama.cpp
  （F32 KV，flash off）都选 **19639 / `delta`**。首步共同 top-10 8 个分数，中心化 RMSE
  **0.624**，top-5 交集 **4/5**。这一个提示超过原始裁剪点，并不验证百万 token 容量。
- 另用同一真实 Q4 权重的 COW 副本，仅把 `top_k` 改成 8，使两条短文在首步都走稀疏。
  Oracle 默认 repack、F32 KV、flash off：英语 **10/10**（含结束）和中文 **16/16** ID 一致；
  中心化 RMSE **1.141 / 1.400**，平均 top-5 交集 **4.10 / 4.13**。
- 缩预算的中文夹具，CLI 3 行和 64 行 prefill chunk 的 16 个 ID 和调试 top-10 行一致；
  HTTP JSON 与 SSE（3 行 chunk）也返回一致文本，JSON 记 18/16 token，SSE 正常 `[DONE]`。
- 单测直接断言进入稀疏时的原 KV 行号、部分尾块、等分确定性、跨 chunk 和失败后的覆盖重试。

## Apple M3 Max：实验性 Auto 混合 Vulkan

单行 final HC + 词表投影的新可选路径，以及实际 CLI、JSON/SSE、无 ICD 和 JEV 对照，见[会话验证](vulkan-session.md)。下列历史数据仅针对原来的词表卸载路径。

主干和 F32 KV 留在 CPU；只有最终词表投影在设备上。Apple M3 Max / MoltenVK 1.4.2，16 CPU 线程。
固定中文提示、相同 18 个输入 IDs，每档 6 个 greedy IDs；每个位置比较全部 **248,320** 个 logits。
验收预设相对 RMSE ≤ 0.003、最大绝对误差 ≤ 0.05、greedy ID 相同，不要求逐位一致。实测两档
均 **6/6**，六行最大相对 RMSE 和绝对误差均为 **0**；不是承诺跨设备逐位一致。

| 真实权重 | 实际 Vulkan head | 首次投影 CPU / Auto | 后续投影中位数 CPU / Auto |
| --- | --- | ---: | ---: |
| UD-Q4_K_S | Q6_K（417 MB 上传一次） | 30.0 / 105.5 ms | 11.8 / 4.8 ms |
| 官方 FP8 → Q8_0 | Q8_0（540 MB 上传一次） | 13.0 / 117.1 ms | 5.1 / 6.4 ms |

两档真实 CLI 各 6 次接受的设备输出，CPU 均 0 次。一次上传后每行新增一个 Vulkan submission；
HTTP JSON 与 SSE 各生成 6 个 token，内容一致，两档各有 12 次接受的设备输出。Q4 CLI JEV 在 CPU
和混合 Auto 都选 A（0.9725，4 位小数相同）；混合的 2 个 prefill chunk 各有设备投影。
无 Vulkan ICD 时 Auto 回到 CPU（`Hello` 头两个 ID 9419、0），严格 Vulkan 明确拒绝整模。
硬件测试多次复用同一权重；注入命令超时后禁用 head 且不替换原 logits。

这些是 release-fast、带诊断的单次投影读数，不代表端到端加速。首次上传增加约 75–104 ms，Q8_0
这个样本的后续投影也更慢；因此混合模式**默认关闭**。相同权重的 llama.cpp CPU 对齐见上；
它没有对应的 CPU 主干 / Vulkan 词表混合可比设定。复现见 [Oracle README](README.md)。

## CPU MTP：独立 draft cache 与回放

两档同样的 18 个 ChatML ID，生成 10 个 token，greedy / F32 target + draft KV。
Rust 普通 CLI、MTP CLI（`--mtp-draft 3`，32 行 chunk）及 3 行 chunk 的 MTP 对照都给出相同
10 个 ID，也与固定 llama.cpp 的 raw `/completion` MTP 对照一致。

| 权重 | Rust 轮数、实际接受/提案 | llama.cpp raw 实际接受/提案 | target 匹配位置中心化 top-5 交集 RMSE / 平均交集 |
| --- | ---: | ---: | ---: |
| UD-Q4_K_S | 4 轮，6/10 | 4/11 | 0.902 / 4.40 |
| 官方 FP8 → Q8_0 | 3 轮，7/7 | 6/6 | 0.864 / 4.30 |

同一 Rust checkpoint 的 MTP verifier 与普通解码在这两组匹配前缀上实测全部 248,320 logits 最大误差 0；
无需逐位相同才通过。不同实现的 proposal 数与接受率不同，不宣称 draft logits 对齐。LLM 参考的
Q8_0 templated chat（另一个 29-token prompt）启用/关闭 MTP 在第 3 个 ID 分歧（103724/116577），
关闭 prompt checkpoints 后仍复现，不能将该配置混作 18-token raw 样本。首个分歧发生于 verifier
而非 rollback 之后；未覆盖所有接近决策边界的前缀。

两档 Rust HTTP JSON/SSE 各生成相同的 10-token 文本；开启/关闭 MTP 内容一致，SSE 正常 `[DONE]`。
同一服务上，JSON/SSE 的非零温度请求均在生成前返回 HTTP 400。CLI 非零温度同样拒绝，Auto 在无
新的 HC 路径进入 MTP 时禁用；同时显式开启旧词表投影时保留旧 HEAD，两套真实权重均通过此对照（见[会话验证](vulkan-session.md)）。
缩预算的真实 UD-Q4_K_S（`top_k=8`）同时在目标与 draft 执行 QSA 裁剪；5 轮中接受 5/11，
10 个输出 ID 与同权重的普通稀疏解码完全一致。
合成夹具覆盖首个拒绝、部分接受、全部接受、投机越过 QSA 完整池后写回不同 token、失败重试、
reset 和容量上限。10-token 冒烟的独立进程时间受缓存和编译负载影响，不用它宣称端到端加速。

## 其他官方 FP8 转换精度：BF16、Q4_0、Q4_1

同一官方源、完整 41 blocks（含 MTP 权重）、各 912 tensors。每档独立对照同一 GGUF，
固定 llama.cpp，CPU 8 线程，F32 KV，flash off / no repack，Rust batch 32。英文 `Hello`
及中文自介各生成 8 个 token，用同一组 ChatML IDs；分歧后不再比较分数。
使用既有量化短提示门槛 RMSE ≤ 1.6、平均 top-5 交集 ≥ 4 和 greedy ID 一致，不改门槛。
项目中的 CLI 项只表示这两条固定样本。HTTP JSON/SSE 在中文样本上均运行成功且文本相同（18/8 tokens）。

| 导出格式 | 文件字节 | 英文 greedy / RMSE / top-5 | 中文 greedy / RMSE / top-5 | 小结 |
| --- | ---: | --- | --- | --- |
| BF16 | 112,811,052,832 | 8/8，0.122，4.75 | 8/8，0.256，4.88 | 通过；专家沿用 BF16 输入舍入，SIMD 累加不要求逐位相同 |
| Q4_0 | 31,803,100,960 | 8/8，0.797，4.38 | 第 8 步分歧，1.578，4.00（8 步） | 中文未过；Rust 3709 比 9616 高 0.032，Oracle 9616 比 3709 高 2.243 |
| Q4_1 | 35,325,185,824 | 8/8，0.588，4.50 | 首步分歧，1.313，5.00（1 步） | 中文未过；Rust 109266，Oracle 101600 |

BF16 自审在同一文件上比较旧/新实现：路由专家过去把 BF16 权重与 F32 激活相乘，其他 BF16 投影则
有输入舍入。改为与参考 `MUL_MAT_ID` 一致的 BF16 激活舍入后，英文 RMSE 0.252→0.122、中文
0.574→0.256；未改 Qwen3.5/Edge0 的 expert 语义。Q4_0 启用 Oracle repack 仍同一步分歧，且两个
样本 top-5 交集下降（3.88 / 3.75）；不混用该配置。Q4_1 的 offset 项已有 Q8_1 输入和的 F16 舍入；
不把真实 logits 分歧归因于缺少该舍入，也未把量化格式宣称为完全数值对齐。

## 图像数值检查：未通过首 token

同 PNG、权重、ChatML 和 F32 KV：84 个有效 ID / 四维位置完全相同，F16 mmproj 输出 RMSE
**0.000200**。视觉 prefill 的 248,320 词 logits RMSE **0.480**，Rust 首选 760、Oracle 首选 5844。
Oracle 32+32 image ubatch 下存在两行 PLE hash 差异；单一 64 行 image ubatch 消除 hash 差异
并使 logits RMSE 降到 **0.353**，但首 token 仍分歧。见[复现和逐阶段数据](vision.md)。

## aarch64 + NVIDIA：层内 HC 设备路径

残差常驻设备 arena，mix/combine 在设备做，主干仍在 CPU；由 `RMI_QWEN4_VULKAN_HC_LAYERS=1` 打开。
官方 FP8 → Q8_0 的 Qwen4-35B-A3B（41 层，`hc=4`，`low_rank=256`），18 token 提示 + 32 token greedy。
数据与复现见[层内 HC 设备化](vulkan-hc-layers.md)。

- greedy 32/32 与 host 逐 token 相同；prefill 0.957 → 1.225 s，decode 2.683 → 3.513 s，
  生成 11.6 → 8.8 t/s（统一内存，设备路径更慢）。32 次 forward 共 3842 次提交，
  每次 0.263 ms，其中 fence 等待 0.252 ms。
- 数值不逐位相同：32 步 logits 最大绝对差 6.85、相对 RMSE 0.507。逐环定位为
  「块输入差 1 ulp → MoE router 的 Q8_0 激活量化跨桶（分数差 0.033）→ top-8 边界换专家
  （520 次里 133 次集合不同）→ 残差差 1.74e-03 → 逐层放大」。
- 决定性对照：只给 host 的块输入加 1e-6 相对扰动，host 自己漂到同一位置（layer 1 混合行
  0.0203、PLE 前残差 1.74e-03、logits 最大绝对差 6.28 / 相对 RMSE 0.491）。所以这是模型在
  量化边界的敏感度，不是设备路径的缺陷。
- 设备端 mix+combine 与 host 参考在合成夹具下 1e-4 内一致；final mixer 走设备时全词表
  logits 逐位相同（max_abs = 0）。
- 提交成本拆解（合成夹具，1 行）：空 command buffer 的提交加 fence 等待 0.055 ms，一次 mix
  0.712 ms，其中 GPU 执行 0.657 ms。fence 不是瓶颈。同一 kernel 的行吞吐：1 / 4 / 16 / 64 行
  分别是 1522 / 9360 / 23300 / 23500 行/s；一行的权重带宽只有 6.4 GB/s，因为一次 mix 要读
  4.19 MB 权重却只产出 256 个输出。
- 一次 mix 的 dispatch 序列（dispatch trace）：`quantize_q8_0` 256、低秩投影 128 workgroup、
  注入投影 2 workgroup、`quantize_q8_0` 8、门控投影 128 workgroup，外加 4 个 rms_norm、
  SiLU 和混合，共 12 个。**dispatch 数量不是瓶颈**：让注入投影复用低秩投影已经量化过的激活
  （省掉一个 `quantize_q8_0`）后，dispatch 降到 11 个，但 mix 时间和栈吞吐都没有可测量的变化，
  而且逐层 logits 与改动前逐位相同（worst_max_abs 6.850376129150391 未变）。
- 混合调度（prefill 上设备、decode 留 host）会让生成文本发散：设备与 host 的 HC 数值不等价，
  约 1 ulp 的差异足以让 MoE 的 top-k 边界换专家。所以 `RMI_QWEN4_VULKAN_HC_LAYERS=1` 是全栈开关。
- split-K（把归约轴拆给 workgroup 内的 lane，每个 lane 走一段连续的权重 block）实测更快：
  一次 mix 0.712 → 0.518 ms，权重带宽 6.4 → 9.2 GB/s，16 行的行吞吐 +40%；端到端 decode
  −3.5%（3.559 → 3.433 s）、prefill −3.7%。因为真实的一次 mix 只要 0.269 ms（夹具的每次
  独立提交付了冷启动），而 HC 在 host 上只占 decode 的 7%。偏差没过：greedy token ID 分叉，
  最大绝对差 6.85 → 16.04、相对 RMSE 0.507 → 0.903，是已知敏感度基线（host 加 1e-6
  扰动：6.28 / 0.491）的 2.3 倍。浮点加法不满足结合律，要逐位相同就得让 f32 累加严格按
  block 顺序串行，于是数值门禁把并行度锁死。这个 kernel 作为 opt-in 保留
  （`RMI_QWEN4_VULKAN_HC_SPLIT_K=1`），默认关闭；默认路径的验收仍是 greedy ID 相同。
- **阶段计时（实测）**：host 侧加了 `RMI_QWEN4_STAGE_TRACE=1`，每次 forward 打印一行
  `[qwen4 stage]`。host 路径每 token：MoE 29.08 ms（39.2%）、注意力 25.26 ms（34.1%）、
  HC mix 12.33 ms（16.6%）、词表投影 6.68 ms（9.0%）、其它 0.77 ms，forward 合计
  74.13 ms。设备路径每 token：MoE 30.45 ms、注意力 30.79 ms、设备 HC 30.85 ms、
  词表投影 6.68 ms、其它 0.93 ms，forward 合计 99.69 ms。**之前用 GPU-TRACE 的提交均值
  推算的「注意力与 MoE 80.7 ms、HC 5.8 ms」是错的**，实测两者几乎持平，HC 是 12.3 ms。
- **层内 HC 设备化在统一内存上是净亏损**：设备 HC 30.85 ms vs host HC 12.33 ms，
  差额 18.5 ms/token 正好是端到端的差额（3.499 s vs 2.691 s，31 token：808 ms）。
  差距在权重带宽：每层 HC 权重 8.38 MB，host 的浮点 matmul 跑 27.2 GB/s（0.308 ms/层），
  设备的单行量化 GEMV 只有 10.9 GB/s（0.771 ms/层）。设备每层 3 次提交，0.771/3 = 0.257
  ms/次，与实测的 0.269 ms/提交吻合 —— 设备不是在等栅栏，是权重读得慢。
- **forward 之外每 token 还有 11.2 ms 的纯开销**（`RMI_STATE_SNAPSHOT_TRACE=1`）：pipeline 报
  86.9 ms/token，forward 只有 74.13 ms。差的 12.65 ms 里，recurrent 状态快照 clone 占
  3.87 ms（85.3 MB：conv 5 + ssm 80 + ple 0.28），紧接着对同样 85.3 MB 的 `is_finite()`
  扫描占 7.30 ms（11 GB/s），其余约 1.5 ms。快照是为了「GPU chunk 失败后回退 CPU 重算」，
  CPU 路径上是纯开销；合计占 decode 的 13%。快照的耗时是稳态值：前两步是 26.6 / 37.4 ms，
  因为 85 MB 的 scratch 刚分配，clone 的目标页第一次被写入。
- 注意力在设备路径上还慢 5.5 ms（25.26 → 30.79 ms），**未验证**：怀疑是设备等待期间计算
  线程池的 worker 睡着了，每层都要重新唤醒。
- 测量的一个坑：两个推理进程同时跑会把数字抬高 38%（forward wall 74.1 → 102.8 ms），
  计时必须串行。

## aarch64 + NVIDIA：设备路由专家、设备注意力与设备 recurrent 层（2026-12-11）

同一台机器（aarch64 20 核，NVIDIA GB10 统一内存，91.3 GB 单一 heap，compute family 16 条
queue），Qwen4-35B-A3B 官方 FP8 → Q8_0（41 层，10 层稠密注意力 + 31 层 GDN）。

### 设备路由专家（`RMI_QWEN4_VULKAN_MOE=1`）

- 专家表整表常驻设备（每层 855 MB，41 层 34.2 GB），router 与 top-8 全在设备上，
  host 看不到一个 token 选了哪些专家；shared expert 由 host 算，**用 host 路径同一段代码**
  （`add_shared_expert`），两边是同一个数。
- **路径曾经是错的，两处**：归约只算了第 0 行（prefill 17 行读脏数据 → 同 build 同提示两次
  跑出的文本不同）；以及少了 shared expert（第一层后残差差 0.47 → 文本从第一个 token 分叉）。
  修好后同 build 同提示两次跑的文本确定相同。
- 数值：设备与 host 的 MoE 输出最大绝对差 **2.6e-06**（int8 dot 的归约顺序，不是逐位相同）；
  760 步里 311 步 top-8 完全相同。文本与 host 前十余 token 相同、之后分叉（残差经 PLE 的
  符号门放大）→ 这条路径只能走统计口径的门禁，不能要求整段文本逐字相同。
- 性能（16 token，串行跑）：MoE 段 30.1 → **22.9 ms/token**（−24%），但 host 的注意力慢了
  4.9 ms、hyper-connection 慢了 4.1 ms，**端到端持平或更慢**。原因不是抢带宽（host 线程
  狂读内存只让设备掉 13%），而是**缓存**：设备每 token 读 1.09 GB 专家权重，把 host 的权重
  挤出缓存。**在统一内存的机器上，只搬一部分是亏的。**

### 设备注意力投影（`RMI_QWEN4_VULKAN_ATTN=1`）

- 只搬 Q/K/V 的投影；归一化、RoPE、KV cache 与 cache 上的归约留在 host。
- **合成夹具里设备的 q/k/v 与 host 逐位相同**（worst_max_abs = 0.0，rows = 1 与 2）。
- 真模型（min 值）：设备注意力档 **70.4 ms/token**，CPU 档 71.5 ms/token。原因不是算子，
  是每层一次设备往返（452 µs）比 host 侧同样的投影（340 µs）贵。

### 设备 recurrent 层（GDN）

- 41 层里 31 层是 GDN。设备跑投影、卷积、delta rule 与输出投影，状态留在设备
  （状态 85 MB/token，来回搬比层本身还贵）。
- Qwen4 的 GDN 与 Qwen3.5 的差两处：输出门是 **sigmoid**（Qwen3.5 是 silu，kernel 加了门
  模式作为 push constant）、query/key 用 **legacy L2 归一化**（`x / sqrt(sum(x^2) + eps)`，
  等于 kernel 的第二相位）。输出归一化、delta rule、beta 的 sigmoid、alpha 的 softplus 相同。
- **合成夹具里与 host 逐位相同**（worst_max_abs = 0.0）。**但还没有接进 forward**：单独接
  进去只是多一次往返，它要与专家合并到同一次提交才有收益。

### 试过但没有走通的路

- **自旋等 fence**：`get_fence_status` 轮询与零超时 `wait_for_fences` 轮询**都会把暖机
  搞坏**（读到脏数据，期望 32 差 32），而暖机一坏整个 Vulkan 设备被禁用、进程静默退回
  CPU。这个驱动上 fence 的状态查询不可信，改动已回退。
- **保活**（设备 16 条 queue，保活用自己的 queue 与真实工作并行）：夹具上重复读从
  39.7 涨到 41.0 GB/s，真模型上设备每层快 50–90 µs 但**墙钟不动** → 默认关闭
  （`RMI_QWEN4_KEEPALIVE_ROUNDS=0`）。它证明设备空着会掉频，但填满设备本身要花时间。
- **颗粒度**：一次提交读 855 MB 能跑 365 GB/s，每轮一次提交 220 GB/s，空转 1 ms 后
  16.9 GB/s。真模型每层只读 26.7 MB → 49 GB/s，每层 0.54 ms 里只有 0.11 ms 是真的读，
  **0.43 ms 是唤醒与调度**。所以下一步是「一次提交覆盖多层」。

### 回归

- 全量单测：改动前后 **2273 passed / 7 failed**，失败名单**逐条一致**（那 7 项是 rope 的
  1 ulp、nemotron 的 SSM 差 6144 ulp，与 Qwen4 无关；基线 038157fb 上同样失败）。
- **host 路径逐位无回归**：共享代码里的 shared expert 被提取成函数后，用基线与当前的
  二进制跑同提示同 seed 的 24 token greedy，**文本完全相同**。
- **三条入口**：CLI 的 host 路径与基线逐位相同（24 token greedy）；**默认 `--compute auto`
  （不设任何 opt-in）与 `--compute cpu` 逐位相同**；HTTP（`rust-model-server --serve`）对同一
  提示的回答与 CLI 相同；JEV 单题 **A = 0.9755**，基线与当前相同（唯一差异是 prefill 计时）。
- **Qwen3.5 不受 Qwen4 的钩子影响**：钩子的触发条件是 `scratch.qwen4` 里有设备适配器，
  而 `Qwen4Scratch` 只在 `config.qwen4` 存在时创建（`src/models/qwen35/trunk/scratch.rs`）。
  Qwen3.5 的 recurrent SSM 走同一个 kernel，门模式传 0（silu），行为不变。

## 未验证

- 本仓库转换器输出的 F32/F16/Q4_K/Q5_K/Q6_K 真实主模型推理（目前只有合成夹具）；
  BF16/Q4_0/Q4_1 还没有真实图像、MTP 或 Vulkan 覆盖。
- 整模 Vulkan、多图分组 JEV、MTP 长上下文跨参考的 draft 张量、百万 token 的实际容量与性能。两档匹配历史的短 draft 张量、
  原始 QSA 预算的 Rust 长提示 MTP 开/关，见 [新版参考复验](upstream-recheck.md)。
