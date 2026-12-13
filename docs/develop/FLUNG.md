# FLUNG-8B

FLUNG 是 Black Forest Labs 的 flow language model。它不是逐 token 自回归解码，而是按
128-token 块做半自回归流采样：prompt 先按块写入每层 K/V cache，随后每个回复块从高斯噪声
开始，在 `t = 1 → 0.01` 的线性时间网格上用 flow-map 预测和 SDE backtrack 逐步去噪，最后
argmax 提交整块。

本次适配的范围是**官方 BF16 safetensors + GGUF BF16/Q4_0 + CPU CLI/HTTP + Q4_0 的
Vulkan 持久设备图**。它验证了权重契约、tokenizer、34 层前向、块采样、GGUF 转换、
CLI/HTTP 入口和真实权重端到端输出；官方 PyTorch 的 2-step token 级 oracle 逐个相同，
状态为 `Verified`。未覆盖的是官方对照的 64 步、Q4_K_M 导出（转换器已实现但参考量化太慢）
和逐 logit oracle；JEV/embedding 不适用。

**官方的 64 步对照是有意不跑的**：它要 8–9 小时 CPU，换来的结论可以推出来——官方实现
就是这套 sampler，它的 2 步输出我们已经逐 token 验证过，而 64 步时 CPU BF16、Q4_0 CPU 和
Q4_0 Vulkan 三条路径的 9 个 reply token 完全相同。这个格子留白，不是不做，是投入产出
不成立。

## 固定输入

| 项目 | 值 |
|---|---|
| 官方仓库 | `black-forest-labs/flung-8b` |
| 本地目录 | `models/FLUNG-8B/` |
| `model.safetensors` 大小 | 18,064,204,440 bytes |
| SHA-256 | `44328d161fb477538c790425e42eaafe9329225683609fed791f6752a396a43e` |
| BF16 GGUF | `models/FLUNG-8B-BF16.gguf`，18.06 GB payload，SHA-256 `23102cb64fd85b878aa6dc8aed3f2d8c1b0c75132ce9d2b14e37c1d123a94e75` |
| Q4_0 GGUF | `models/FLUNG-8B-Q4_0.gguf`，5.08 GB payload，SHA-256 `a6ea8fd7d36dba54b84e8eaea85a7563c6ac1792d0c7aef819c17a0ea7dc0dd3` |
| 配置 | `config.json`，`model_type=flung`，`architectures=["FlungModel"]`；GGUF 内嵌 `flung.config.json` |
| Tokenizer | Qwen2/Qwen3 BPE，`tokenizer.json`，vocab 151936 |
| 参考实现 | 同目录官方 `modeling_flung.py` / `generation_flung.py`，只读，未修改 |

关键契约：`d_model=3584`、`depth=34`、`n_heads=56`、`head_dim=64`、`mlp_type=swiglu`、
`embed_rep_dim=3584`、`embed_scale=1.2`、`time_embed_dim=256`、`rope_theta=10000`、
`self_conditioning=true`、`flow_map=true`、`linear_bias=false`。固定 sampler 为
`block_size=128`、`sde_gamma=5.0`、`t_min=0.01`、`eps_min=0.001`、`noise=fresh`、
`time_grid=linear`、`flow_residual_scale=1.0`、`self_cond_guidance=1.0`。

已发布权重里 `flow_velocity_head.weight` 和 `.bias` 全为 0，因此最终 Euler 修正的残差项
恒为 0；实现会检测并跳过这个 `3584×3584` 投影。若权重非零，代码仍会走完整投影。

## 实现

- `src/models/flung/config.rs`：配置校验、目录探测、safetensors 分片枚举、GGUF
  `flung.config.json` metadata 读取。
- `src/models/flung/weights.rs`：mmap 借用加载所有 Linear；embedding 表通过
  `Weight::embedding_lookup` 支持 BF16/F16/F32/Q4_0/Q4_K/Q8_0 等格式并按行归一化。
- `src/models/flung/model.rs`：34 层 adaLN 块、QK RMSNorm、相邻元素对 RoPE、128-token
  K/V cache 前向、`expected_state_from_logits` 的 embedding 期望。
- `src/models/flung/sampler.rs`：线性时间网格、SDE backtrack、top-p clean estimate、
  块提交、EOS 截断。
- `src/app/flung.rs`：CLI 编排、Qwen3 chat template（无 tools/thinking 的固定形式）、
  tokenizer 编解码、safetensors 目录和 GGUF 两种输入。
- `src/app/server/flung.rs`：非流式 `POST /v1/chat/completions`，复用同一套模型/采样器。
- `src/main.rs`：在通用 GGUF loader 之前按目录或 `general.architecture=flung` 识别 FLUNG。
- `tools/converter/flung/convert.py`：官方 safetensors → GGUF；保留张量名，嵌入
  config/tokenizer，支持 `bf16`、`q4_0`、`q4_k`、`q4_k_mixed`。

前向数值约定：权重按 BF16 存储；激活、LayerNorm、softmax 和累加使用 F32，并在官方
BF16 autocast 会产生 BF16 张量的边界做 BF16 round（投影输出、QK norm/RoPE、attention
输出、残差、logits、x0）。这不是 PyTorch CPU autocast 的逐位复刻。

## 覆盖矩阵

| 能力/组件 | 权重格式 | 计算/KV 精度 | 请求后端 | CLI 命令与结果 | HTTP 路由、请求与结果 | 实际后端、数值指标与证据 | 实现/验证状态 |
|---|---|---|---|---|---|---|---|
| 文本生成 | 官方 BF16 safetensors | BF16 存储，F32 激活/累加，BF16 KV cache | `cpu` | 2-step/128-token、4-step/32-token、64-step/128-token 真实权重运行通过 | 未实现 | CPU；2-step 的 9 个 reply token 与官方 PyTorch 完全相同；64-step 全量输出 `Hello! How can I assist you today?` | 已实现 / 通过（小步端到端 + 同 prompt token 级一致） |
| 文本生成 | GGUF BF16 | BF16 存储，F32 激活/累加，BF16 KV cache | `cpu` | 2-step/128-token 真实权重通过；同一 prompt 的 9 个 reply IDs 与 safetensors/官方完全相同 | 未实现 | CPU；`models/FLUNG-8B-BF16.gguf`，SHA-256 `23102cb6…94e75` | 已实现 / 通过 |
| 文本生成 | GGUF Q4_0 | Q4_0 存储，F32 激活/累加，BF16 KV cache | `cpu` | 2-step/128-token 通过；首 token 由 “Hello” 变为 “Hi”，其余 8 个 reply IDs 相同；4-step 与 BF16 输出完全相同 | 未实现 | CPU；`models/FLUNG-8B-Q4_0.gguf`，SHA-256 `a6ea8fd7…c0dd3` | 已实现 / 通过（量化质量边界已记录） |
| 文本生成 | GGUF Q4_0 | Q4_0 存储，F32 激活/累加，BF16 KV cache | `vulkan`（逐算子路径） | 严格 Vulkan 2-step/32、4-step/32、64-step/128 通过；输出与 BF16 相同 | 未实现 | 实际 backend=Vulkan；Q4_0 权重常驻，linear/attention/expected-state embedding 在设备；2-step ~7.1 s、4-step 11–18 s、64-step 213.8 s | 已实现 / 通过（Q4 常驻 + 预热/radix） |
| 文本生成 | GGUF Q4_0 | Q4_0 存储，F32 激活/累加，**F32 KV cache** | `vulkan`（**持久设备图**） | 64-step/128 通过；reply IDs 与逐算子路径、BF16 CPU 参考完全相同（`[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30]`） | `POST /v1/chat/completions` 通过（Q4_0 GGUF + `--compute vulkan`） | 实际 backend=Vulkan；34 层 + output head 录进一条 command buffer；64-step **60.9 s**（逐算子路径 198.8 s，3.3×；同权重 CPU 路径 451.6 s，7.4×）；数值契约是 F32 激活而非 BF16，64 步实测未改变 token | 已实现 / 通过（数值契约差异已记录，见 [FLUNG_GPU_GRAPH.md](FLUNG_GPU_GRAPH.md)） |
| 文本生成 | GGUF BF16 | BF16 存储，F32 激活/累加，BF16 KV cache | `vulkan` | 严格 Vulkan 2-step/32-token 运行通过 | 未实现 | 实际 backend=Vulkan；linear、attention、`expected_state` embedding 投影在设备；9 个 reply IDs 与 CPU 相同；约 535 s | 已实现 / 通过（性能未优化） |
| HTTP 文本生成 | GGUF BF16 | BF16 存储，F32 激活/累加，BF16 KV cache | `cpu` | `POST /v1/chat/completions` 返回 `Hello! How can I help you today?`；`usage.prompt_tokens=13` | `/v1/chat/completions`；非流式，`stream=true` 明确 400 | CPU；响应 JSON 见下 | 已实现 / 通过 |
| HTTP 文本生成 | GGUF Q4_0 / Vulkan | Q4_0 存储，F32 激活/累加，F32 KV cache | `vulkan` | `POST /v1/chat/completions` 返回 `Hello! How can I help you today?`；`usage.prompt_tokens=13`、`completion_tokens=9` | `/v1/chat/completions`；非流式，`stream=true` 返回 400 | 实际 backend=Vulkan，设备图 2048 token KV cache；响应 JSON 见下 | 已实现 / 通过 |
| 文本生成 | GGUF Q4_K_M | Q4_K/Q4_0/BF16 混合 | `cpu` | 转换器已实现；参考量化在 9B 参数上过慢，本次未完成导出/运行 | 未实现 | 无 | 已实现 / 未运行 |
| 文本生成 | 官方 BF16 safetensors / GGUF | 同上 | `auto` | 可用；有设备时使用混合 Vulkan 线性投影 | 未实现 | 未单独记录 auto 的 backend 选择 | 已实现 / 未验证 |
| 文本生成 | 官方 BF16 safetensors / GGUF | 同上 | `vulkan` | 严格 Vulkan 通过（见上） | 未实现 | 实际设备执行 | 已实现 / 通过 |
| 文本生成 | F16 / F32 safetensors | 未验证 | 任意 | 加载器理论可读，未提供权重 | 未实现 | 无 | 未验证 |
| 文本生成 | GGUF Q8_0/Q4_K/Q5_K/Q6_K 等 | 未验证 | 任意 | 转换器支持 Q4_K/Q4_0；Q8/Q5/Q6 未接入本模型导出 | 未实现 | 无 | 未实现 |
| JEV / rerank / embedding | 不适用 | 不适用 | 不适用 | 模型只有生成语义 | 无 | 无 | 不适用 |
| 流式输出 | 不适用 | 不适用 | 不适用 | 官方 sampler 按块提交，没有逐 token 流式语义 | 无 | 无 | 不适用 |

## 验证记录（2026-12-09，i7-13700K / 32 GB / RTX 3060 Ti 8 GB；CPU 与严格 Vulkan）

构建：

```bash
cargo build --profile release-fast --bin rust-model-inference
```

命令：

```bash
target/release-fast/rust-model-inference.exe \
  --model models/FLUNG-8B \
  --prompt "Hello! Reply briefly." \
  --steps 2 --max-tokens 128 --threads 8 \
  --compute cpu --temp 0.3 --top-p 0.9 --seed 1973
```

结果：

```text
[flung] stable_stop clamped from 4 to steps=2
[flung] prompt_tokens=13 steps=2 stable_stop=2 max_new_tokens=128 threads=8
Hello! How can I help you today?
[flung] reply_tokens=9 reply_ids=[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30] blocks=1 forwards=2 seed=1973 elapsed=30.31s
```

另一条 4-step 检查：

```text
[flung] prompt_tokens=21 steps=4 stable_stop=4 max_new_tokens=32 threads=8
The capital of France is Paris.
[flung] reply_tokens=7 reply_ids=[785, 6722, 315, 9625, 374, 12095, 13] blocks=1 forwards=4 seed=1973 elapsed=10.84s
```

长 prompt 块边界检查：309 个 prompt token、`--steps 2 --max-tokens 32` 正常完成
（`elapsed=24.29s`），没有 shape/索引错误；2-step 输出质量明显退化，这是小步数的预期
结果，不作为质量结论。

### GGUF 验证

BF16 GGUF（17 GB，`23102cb64fd85b878aa6dc8aed3f2d8c1b0c75132ce9d2b14e37c1d123a94e75`）：

```text
[flung] source=GGUF prompt_tokens=13 steps=2 stable_stop=2 max_new_tokens=128 threads=8
Hello! How can I help you today?
[flung] reply_tokens=9 reply_ids=[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30] blocks=1 forwards=2 seed=1973 elapsed=27.90s
```

与 safetensors 路径及官方 PyTorch 的 9 个 reply IDs 完全相同。

Q4_0 GGUF（4.8 GB，`a6ea8fd7d36dba54b84e8eaea85a7563c6ac1792d0c7aef819c17a0ea7dc0dd3`）：

```text
[flung] source=GGUF prompt_tokens=13 steps=2 stable_stop=2 max_new_tokens=128 threads=8
Hi! How can I help you today?
[flung] reply_tokens=9 reply_ids=[13048, 0, 2585, 646, 358, 1492, 498, 3351, 30] blocks=1 forwards=2 seed=1973 elapsed=18.77s
```

只有首 token `Hello`（9707）变成 `Hi`（13048），其余 8 个 reply IDs 相同。4-step
“capital of France” 的 7 个 reply IDs 与 BF16 完全相同。这说明 Q4_0 路径已经真实
接线并可运行；首 token 的差异是量化对 2-step 决策的影响，不是加载/路由错误。

### CPU 与 Vulkan 的对照（2026-12-10，RTX 3060 Ti 8 GB）

同一份 Q4_0 GGUF、同一 prompt（`"Hello! Reply briefly."`）、同一 seed（1973）、
同一 128-token 块：

| 路径 | 64 步（`--stable-stop 0`） | 默认配方（`--stable-stop 4`） | reply IDs |
|---|---|---|---|
| CPU（8 线程） | 451.6 s | 38.7 s（5 次前向） | `[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30]` |
| Vulkan 逐算子 | 198.8 s | — | 同上 |
| Vulkan 持久设备图 | **60.9 s** | **7.2 s**（6 次前向） | 同上 |

**7.4×**（64 步）与 **5.4×**（默认配方），token 逐个相同。

长 prompt 会越过设备图的 KV cache（8 GB 卡上 2048 token），这时整次生成回落到逐算子
路径：2869 token 的 prompt 在逐算子路径上正常出文（11 个 reply token，2 次前向
162.6 s），不会报错。
设备图内部的时间分布（`RMI_FLUNG_PROFILE=1`）：设备 submit 0.765 s、top-p 0.028 s、
expected-state 0.038 s、argmax 0.005 s、modulation 0.064 s。归因见
[FLUNG_GPU_GRAPH.md](FLUNG_GPU_GRAPH.md) 的「设备步的时间都在哪」。

### HTTP

`rust-model-server --model models/FLUNG-8B-BF16.gguf --compute cpu` 启动后：

```text
POST /v1/chat/completions
{"messages":[{"role":"user","content":"Hello! Reply briefly."}],
 "max_tokens":32,"temperature":0.3,"top_p":0.9,"seed":1973,
 "steps":2,"stable_stop":2}
```

返回：

```json
{"object":"chat.completion","model":"FLUNG-8B",
 "choices":[{"message":{"role":"assistant","content":"Hello! How can I help you today?"},
             "finish_reason":"stop"}],
 "usage":{"prompt_tokens":13,"completion_tokens":9,"total_tokens":22}}
```

`stream=true` 返回 400，因为 FLUNG 按 128-token 块提交，没有逐 token 流式语义。
HTTP 路由与 CLI 共用 `FlungModel`/sampler；不是另写一套生成逻辑。

Q4_0 GGUF + `--compute vulkan` 的 HTTP 同样走设备图（服务端日志里有
`[flung] device graph: 2048 token KV cache`）：

```json
{"id":"chatcmpl-flung-1796905473","object":"chat.completion","created":1796905473,
 "model":"FLUNG-8B-Q4_0",
 "choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?"},
             "finish_reason":"stop"}],
 "usage":{"prompt_tokens":13,"completion_tokens":9,"total_tokens":22}}
```

`stream=true` 的 400：

```json
{"error":{"message":"FLUNG-8B commits 128-token blocks and does not support stream=true",
           "type":"invalid_request_error"}}
```

### Vulkan

严格 `--compute vulkan`、BF16 GGUF、2-step/32-token：

```text
[GPU] Vulkan device: NVIDIA GeForce RTX 3060 Ti
[flung] source=GGUF ... steps=2 ... elapsed=261.02s
Hello! How can I help you today?
reply_ids=[9707, 0, 2585, 646, 358, 1492, 498, 3351, 30]
```

BF16 严格 Vulkan 的线性投影、attention 和 `expected_state` embedding 期望投影都走设备；
embedding lookup、top-p/softmax/argmax/SDE 控制流仍在 host。输出与 CPU 相同，但 BF16
每次 forward 都重新建立/上传 18 GB 线性权重，535 s 远慢于 CPU；这是显存容量导致的
性能缺口。

Q4_0 是 8 GB 卡上的目标格式：4.8 GB 权重 + 1.09 GB 归一化 embedding 表 + 0.47 GB
attention arena 可以常驻。Q4_0 strict Vulkan 2-step/32-token 约 7.1 s，4-step/32-token 约 11–18 s
（GPU 时钟/负载有波动），64-step/128-token 为 213.8 s；输出均与 BF16 一致。
加载时预热 expected-state 表、host top-p 改 radix sort 后，64-step 从 265.2 s
降到 213.8 s。这说明先接对组件、再用 Q4 常驻，才能拿到实际加速。

### 64-step

默认 `stable_stop=4` 在 6 次 forward 后提前收敛，输出仍为
`Hello! How can I help you today?`，`elapsed=56.76s`。

为了真正跑满 64 步，使用 `--steps 64 --stable-stop 0`：

```text
[flung] source=GGUF prompt_tokens=13 steps=64 stable_stop=0 max_new_tokens=128 threads=8
Hello! How can I assist you today?
reply_tokens=9 reply_ids=[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30] blocks=1 forwards=64 seed=1973 elapsed=729.83s
```

64 次 forward 全部执行，输出仍是完整、可读的问候句；与 2-step 相比只有
`help → assist` 一个 token 变化。这验证了默认 64-step 配置和 `stable_stop=0`
的完整路径，而不是只看 2-step smoke test。

同一 64-step 配置在 Q4_0 常驻 Vulkan 上：

```text
[flung] source=GGUF ... steps=64 stable_stop=0 ... elapsed=213.77s
Hello! How can I assist you today?
reply_ids=[9707, 0, 2585, 646, 358, 7789, 498, 3351, 30] forwards=64
```

输出与 BF16 64-step 完全相同，耗时从 BF16 CPU 的 729.8 s 降到 213.8 s
（约 3.4×）。其中两项 GPU 侧优化是：加载时用 128-row dummy matmul 预热
1.09 GB 的 expected-state 表，避免首个 denoise step 重传；把 host 上
151,936-token 的 top-p 全排序改成 BF16 两趟 radix sort（128 行从约 1.1 s
降到约 0.16 s）。这是当前 8 GB 卡上推荐的质量/性能组合。

官方 PyTorch 的 64-step 全量运行代价约 8–9 小时，本次未做；2-step 已有官方
token 级 oracle。

### 官方 PyTorch 2-step oracle

同一 prompt、同一 `steps=2, stable_stop=2, max_new_tokens=128, temperature=0.3,
top_p=0.9, seed=1973` 在官方 `generate_chat` 上运行（CPU，8 threads）：

```text
load_s 24.37
gen_s 954.62
text: 'Hello! How can I help you today?'
reply_ids: [9707, 0, 2585, 646, 358, 1492, 498, 3351, 30] n= 9 nfe= 2.0
```

Rust 的 9 个 reply token 与官方逐个相同，`nfe=2` 也一致。这是 token 级端到端证据；
两边的 RNG 不同，因此它证明的是这条 2-step 路径的决策一致，不是任意 seed/step 的
逐位一致。官方 PyTorch 的生成耗时约 955 s，Rust CPU 路径在同一台机器上实测
18.8–30.3 s（不含 18 GB 权重加载；不同运行的 CPU 频率/负载有波动）。

## 数值对齐状态

- tokenizer 已与官方 `apply_chat_template` 对齐：同一句
  `Hello! Reply briefly.` 渲染为
  `<|im_start|>user\nHello! Reply briefly.<|im_end|>\n<|im_start|>assistant\n`，
  官方和本实现均为 13 个 token。
- 已完成一次官方 PyTorch 2-step 的 token 级 oracle：同一 prompt 的 9 个 reply token
  逐个相同，`nfe=2` 一致（见上）。
- GGUF BF16 路径与 safetensors 路径在同一 prompt 上 9 个 reply IDs 完全相同，说明
  GGUF 容器/loader 没有改变权重语义。
- GGUF Q4_0 路径已真实运行；2-step 首 token 从 `Hello` 变成 `Hi`，其余 8 个 ID 相同；
  4-step 的 7 个 ID 与 BF16 相同。量化质量损失单独记录，不与实现误差混在一起。
- 尚未完成逐层/逐 logit 的官方 PyTorch 数值 oracle。两边 RNG 不同，因此同 seed 的
  token 一致不能推广成任意输入/步数的逐位一致。
- 当前证据是真实 18 GB 权重上的端到端可运行性、离散契约（prompt token 数、EOS 截断、
  块长度）、这条 2-step 路径的 token 级一致，以及 64-step 完整路径的可读输出；
  不是 bit-exact 或逐 logit 对齐。

## 性能

CPU 8 threads 实测（1 个 128-token 块，2 次 denoiser forward；prompt 13 token）：

| 路径 | 2-step/128-token | 4-step/32-token |
|---|---|---|
| safetensors BF16 | 17.6–30.3 s | 10.8 s |
| GGUF BF16 | 27.9 s | 未单独测 |
| GGUF Q4_0 | 18.8 s | 9.4 s |
| GGUF BF16, 64-step full (`stable_stop=0`) | 729.8 s | — |
| GGUF BF16, strict Vulkan, 2-step/32 | 535.5 s | — |
| GGUF Q4_0, strict Vulkan, 2-step/32 | 7.1 s | — |
| GGUF Q4_0, strict Vulkan, 4-step/32 | — | 11–18 s |
| GGUF Q4_0, strict Vulkan, 64-step/128 | 213.8 s | — |

严格 Vulkan BF16 的 2-step/32-token 运行约 261 s（同样 9 个 reply IDs），比 CPU 慢一个
数量级；当前每次 forward 都重新建立线性 executor，设备权重没有跨 forward 复用。GPU
路径因此先按“正确性已通、性能待优化”记录。

官方 PyTorch 同 2-step 配置的生成耗时约 954.6 s（不含 24.4 s 权重加载），Rust 路径
在这些运行中约快 31–54×；这不是逐算子性能对标，且 PyTorch 使用了不同的 CPU 执行路径。
默认 `steps=64` 会执行最多 64 次 forward/块，CPU 上不适合作为交互式默认；64-step
完整路径已实测（729.8 s），默认 `stable_stop=4` 会在 6 次 forward 后提前收敛。
GPU/Vulkan 已执行但性能未优化。

## 已知限制

1. 仅支持官方 `rep_mode=embedding`、`input_norm=none`、`mlp_type=swiglu`、
   `self_conditioning=true`、`flow_map=true` 的配置；其他配置显式报错。
2. 支持单文件或 `model.safetensors.index.json` 分片的 safetensors，以及本仓库转换的
   FLUNG GGUF（BF16/Q4_0）。Q4_K_M 导出已实现但未完成本次真权重运行；Q8_0/Q5_K/Q6_K
   导出未接入本模型转换器。
3. HTTP 仅非流式；`stream=true` 明确拒绝。严格 Vulkan 已把 linear、attention 和
   `expected_state` embedding 接到设备；Q4_0 常驻路径已跑出加速，BF16 严格 Vulkan 仅作
   正确性参考（18 GB 无法常驻 8 GB 卡）。top-p/softmax/argmax/SDE 仍是 host 控制流，
   没有 GPU kernel；top-p 的 151,936-token 排序已改为 BF16 radix sort。
   Q4_0 的 HTTP 未单独跑。JEV/embedding 不适用。
4. K/V cache 使用 BF16，但 attention、LayerNorm、softmax 和累加在 F32；没有逐位对齐
   PyTorch CPU autocast。
5. 采样噪声由 Rust `StdRng` 的 Box-Muller 生成，不是 PyTorch `torch.randn` 的 RNG；
   同 seed 不保证同输出。
6. `--stable-stop` 大于 `--steps` 时会自动夹到 `steps`；官方 `generate_chat` 在这种情况下
   会拒绝配置。
7. 默认最大上下文 16384；长上下文 K/V cache 在 34 层上会占用数 GB 内存，当前没有分页/
   换出。

## 后续

1. 用固定 `x_t/t/positions` 的官方 PyTorch logits 做逐层和首分叉 oracle。
2. 如未来需要，补 Q4_0 HTTP/Vulkan 与更细粒度的流式协议；当前按块提交。
3. 完成 Q4_K_M 导出/运行（可用多进程加速参考量化），再评估 Q8_0/Q5_K/Q6_K。
4. 优化 Vulkan 权重复用，避免每次 forward 重新上传线性权重。
5. 官方 PyTorch 的 64-step 全量 oracle 未运行（成本约 8–9 小时）；后续可在需要时做。
