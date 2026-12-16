# Timestral 多尺寸 CPU / Vulkan

原生 Rust 预测，不依赖 Python 推理或外部加速库。显式 `general.architecture=timestral`，运行时从 GGUF metadata `timestral.config` 读取模型配置（d_model、num_heads、mlp_hidden_dim、num_layers），支持 5M / 28M / 123M / 209M 四个官方尺寸。权重可以是 F32，也可以是 block 量化的（Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K）或半精度的（F16 / BF16），逐张量读取 `general.file_type` 决定分派。

固定输入（以 209M 为基准，其余尺寸配置见下表）：

| 尺寸 | d_model | num_heads | mlp_hidden_dim | num_layers | 参数量 |
|---|---|---|---|---|---|
| 5M | 192 | 3 | 512 | 8 | ~5M |
| 28M | 384 | 6 | 1024 | 12 | ~28M |
| 123M | 640 | 10 | 1712 | 20 | ~123M |
| 209M | 768 | 12 | 2048 | 24 | ~209M |

- HF `mistralai/Timestral-209M` revision `9874d252ab0aae16f7f7c999f98f98d6ad7d8365`。
- 209M `model.safetensors`：837,271,648 bytes，SHA-256 `1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa`。
- 203 个 F32 张量、209,312,256 个参数；24 层，d=768，12 heads，head_dim=64，FFN=2048，patch_size=32。每四层有一次变量 attention。
- GGUF：837,265,632 bytes，SHA-256 `7628bcbfe43c8fec82bfbeace0ebbeb7dcd49facec6a785a51f430995d704e10`。名称、shape、全部 F32 payload 与官方权重精确一致；不重排 QKV、不量化。
- Oracle：[mistralai/timestral](https://github.com/mistralai/timestral/tree/a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff)，commit `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`；PyTorch 2.9.1，NumPy 2.5.3，safetensors 0.8.0，CPU 单线程/F32。只使用运行时 hooks，源代码保持干净。

## 转换与运行

所有权重统一保存在主仓库的 models 下。本地需要配置和权重两个文件，不需要 tokenizer、chat template 或 mmproj。

```sh
# 下载并转换任意尺寸（以 209M 为例）
MODEL_DIR=models/Timestral-209M
# config.json 和 model.safetensors 下载到 MODEL_DIR
.venv/bin/python -m tools.converter.timestral.convert_timestral \
  "$MODEL_DIR" "$MODEL_DIR/Timestral-209M-F32.gguf"
cargo build --profile release-fast --bin rust-model-inference
./target/release-fast/rust-model-inference \
  --model "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --timestral-request series.json --threads 4
```

转换脚本从 `config.json` 读取模型配置，`general.name` 使用目录名，不再硬编码 209M 参数。

配置分两类：**形状字段**（`d_model` / `num_heads` / `mlp_hidden_dim` /
`block_schedule` / `patch_size` / `quantile_knots`）取值自由——官方四个尺寸就是靠它们
不同；**语义字段**（`use_asinh` / `rope_theta` / `norm_eps` / `attn_bias` /
`mlp_bias` / `block_size` / `context_length` 等 16 个）取值被**钉死**：运行时只读形状
字段（`src/models/timestral/mod.rs`），其余字段被原样写进 GGUF 的 `timestral.config`
却没人看。checkpoint 自带的 config 若与实现不一致（例如 `use_asinh: false`，而运行时
永远用 `asinh`），导出的模型**行为会与它的 config 不符而且不报错** ⇒ 转换器直接
拒绝，报错里带 "configuration"。不认识的字段同样拒绝。

`series.json`：

```json
{"context":[1,2,null,4,5,6,7,8],"prediction_length":96}
```

`null` 表示缺失值。`context` 支持 `[time]` 或 `[variate][time]`；二维输入表示同一个序列的多变量联合预测。输出 JSON 为 `quantile_levels`（21 个分位点）和 `quantiles[variate][horizon][quantile]`，中位数在索引 10。

### 量化权重

F32 权重可以再量化成更小的 GGUF。逐张量决定：行宽（`dims[0]`，即 `n_in`）不是块大小整数倍的保持 F32，1-D 张量（norm、bias）也保持 F32。

```sh
.venv/bin/python -m tools.converter.utils.quantize_gguf \
  "$MODEL_DIR/Timestral-209M-F32.gguf" \
  "$MODEL_DIR/Timestral-209M-q8_0.gguf" --format q8_0
```

| 格式 | 块 | 文件 | 内存 | CPU 耗时 | 设备路径 | forecast p95 中位相对误差 |
|---|---|---|---|---|---|---|
| F32 | — | 799 MB | 827 MB | 0.31 s | 有（转置浮点 matmul） | — |
| BF16 | — | 400 MB | 419 MB | 0.21 s | 有（半精度转置上传） | 0.2% |
| F16 | — | 400 MB | 419 MB | 0.26 s | 有（半精度转置上传） | 0.1% |
| Q8_0 | 32 | 213 MB | 227 MB | **0.14 s** | 有（Q8_0 激活 + 权重 matmul） | 0.6% |
| Q6_K | 256 | 165 MB | 179 MB | 0.23 s | 无（无向量化设备 kernel） | 1.4% |
| Q4_K | 256 | 114 MB | 126 MB | 0.14 s | 无 | 3.5% |

（CPU 数字是 `feedback_window` 用例、4 线程的进程峰值内存与墙钟时间。量化在 CPU 上更快，因为要读的数据少了几倍；K-quant 的反量化成本让 Q6_K 慢于 Q4_K。）

`representation.patch_proj` 的两个矩阵行宽只有 64，因此保持 F32（Q8_0 之外的格式都需要 256 对齐）。K-quant 没有向量化设备 kernel，设备路径会明确拒绝，`--compute auto` 回退 CPU。

量化检查点的容差按 `general.file_type` 分档，`tools/oracle/timestral/parity.py` 自动读取。

可选字段：

- `observation_mask`：`[target variate][context time]` 布尔矩阵。
- `past_covariates`：`[covariate][context time]` 数值矩阵。
- `known_covariates`：`[covariate][context time + prediction_length]` 数值矩阵；均允许 `null`。
- `symmetric_averaging` / `clip_nonnegative`：默认 `true`，与官方一致。
- `max_context`：默认 32768，范围 1..32768，只保留最近的历史并向左补齐 patch；非负裁剪的资格仍基于完整输入历史。
- `per_shot_horizon_patches`：默认 32，范围 1..32。超过一个 block 时使用中位数反馈，已知未来协变量使用真实值，past-only 协变量使用缺失值。每个 block 都应用 advancing refine frame。

不接受未知 JSON 字段。暂不提供 categorical target encoding 或批次 API；categorical 协变量不会被静默当作数值协变量处理。支持 5M / 28M / 123M / 209M 四个官方尺寸，均通过 CPU 和 GPU 推理验证。

HTTP：`rust-model-server --model <Timestral GGUF>` 会按 `general.architecture` 探测到 timestral 后端，只挂 `POST /v1/forecast`，请求体与 `--timestral-request` 文件相同，响应为 `{"quantile_levels": [...], "quantiles": [[target][horizon][quantile]]}`。该后端不挂 `/v1/chat/completions` 等其它路由。

## GPU 运行

```sh
cargo build --profile release-fast --features vulkan --bin rust-model-inference
./target/release-fast/rust-model-inference \
  --model "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --timestral-request series.json --compute vulkan --threads 4
```

`--compute vulkan` 要求真实硬件 Vulkan；缺少编译 feature、设备初始化或执行失败时返回错误。`--gpu` / `--compute auto` 优先使用 Vulkan，无法使用时明确记录 CPU 回退；`--compute cpu` 强制 CPU。

24 层 Transformer 的全部 F32 投影、RMSNorm、partial RoPE、时间/变量 attention、sigmoid gate、SwiGLU 和残差在 GPU 执行。复用仓库 Vulkan F32 matmul/RMSNorm/add；Timestral shader 处理 QKV head 布局、双轴 mask 和在线 softmax，不构造平方大小的 attention 分数矩阵。独显的投影权重和中间激活驻留显存，仅在 Transformer 边界上传输入和读回输出；UMA 沿用映射内存。权重按模型缓存；块变大时重建 arena 并重新上传。输入缩放、patch/head 投影、分位数变换和预测反馈仍在 CPU；这是 CPU/GPU 混合预测入口。

GPU 与同一个官方 CPU/F32 Oracle 比较，沿用下面的误差界，不要求浮点逐位一致。复现时在下节 parity 命令追加 `--mode vulkan`；可同时添加 `--mode simd --mode auto`。GPU 验收还检查每个块实际报告 Vulkan 后端和不少于 252 个投影/Timestral dispatch，CPU 回退不算通过。`RMI_COMPUTE_TRACE=1` 可输出后端、dispatch 和设备累计计数。普通运行不读取中间激活；parity trace 为比较而增加同步和读回。

GPU 对齐构建和命令：

```sh
cargo build --profile release-fast --features vulkan,parity-trace --bin rust-model-inference
cp target/release-fast/rust-model-inference target/timestral-gpu-cli
.venv/bin/python -m tools.oracle.timestral.parity \
  --oracle reference/timestral --model-dir "$MODEL_DIR" \
  --gguf "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --binary target/timestral-gpu-cli --output-dir target/timestral-gpu-parity \
  --mode simd --mode vulkan --mode auto
```

Shader 二进制使用与 CI 相同的 glslang 15.1.0 生成；16.6.0 的输出字节不同。`scripts/vulkan-shaders.sh check` 的本地复现需要把 15.1.0 的 `glslangValidator` 放在当前命令的 PATH 前端，无需修改全局环境。

## 对齐复现

在仓库 `.venv` 安装 Oracle 所需依赖，依赖不进入 Rust 运行时：

```sh
uv --cache-dir target/uv-cache pip install --python .venv/bin/python \
  torch==2.9.1 numpy==2.5.3 safetensors==0.8.0 huggingface_hub

git clone https://github.com/mistralai/timestral.git reference/timestral
git -C reference/timestral checkout a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff
cargo build --profile release-fast --features parity-trace --bin rust-model-inference
cp target/release-fast/rust-model-inference target/timestral-cli
.venv/bin/python -m tools.oracle.timestral.parity \
  --oracle reference/timestral --model-dir "$MODEL_DIR" \
  --gguf "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --binary target/timestral-cli --output-dir target/timestral-parity
```

脚本先验证 Oracle commit/干净状态、官方权重哈希、GGUF 张量集合、shape/type 和每个 payload 的原始字节，再运行真实 CLI 的 `RMI_SCALAR=1` 单线程及默认 SIMD 四线程路径。

逐项检查 checkpoint 顺序、shape、次数、输入缺失通道、时间/变量 mask、位置；后者精确比较 F32 位模式。没有 tokenizer，故不做 token ID/greedy 文本对齐。连续值预测以完整 21 分位数数组为最终结果。

浮点归约顺序、SIMD/FMA、RMSNorm、SiLU/softmax、asinh/sinh 和 attention 与 PyTorch 不保证逐位一致。每个中间张量和最终输出同时要求：

- `max_abs_error <= 3e-5 + 3e-4 * max_abs(reference)`；
- `RMSE <= 3e-5 + 5e-5 * RMS(reference)`。

绝对阈值同时用于最大误差和 RMS，避免接近零的张量仅因相对误差变大而误报；原始 NRMSE 仍记录为 `RMSE / max(RMS(reference), 1e-6)`。比较器自身覆盖错误顺序/shape、位模式、数值和缺失 checkpoint 的拒绝，以及近零数值的验收测试。`report.json` 记录每个 case/执行模式的 checkpoint 数、最差归一化误差和最终误差。全缺失输入可能有极大的中间 quantile tails，需结合相对误差和官方 cap 后的最终输出评估。

用例覆盖缺失值/非整 patch、联合多变量、全缺失变量、numeric past/known covariates（含 0/1 指示变量）、常量/全缺失历史、显式观测掩码、窗口裁剪、分块反馈、1025 步 horizon，以及负值历史被裁剪后的非负裁剪资格。

验证命令：

```sh
cargo fmt --all -- --check
cargo test --profile release-fast --lib timestral
cargo test --profile release-fast --test timestral_cli
.venv/bin/python -m unittest tools.converter.timestral.test_convert_timestral tools.oracle.timestral.test_parity
```

上述 CPU Oracle 验证使用 ARM64/F32。后续补测的 32768 点最大上下文性能及 CPU/GPU 最终输出比较见 [PERFORMANCE.md](PERFORMANCE.md)；没有运行官方数据集质量 benchmark，不据合成数据对齐结果声称达到官方数据集指标。

实测摘要见 [verification.json](verification.json)：10 个用例、20 次真实权重 CLI 执行、6,788 个检查点。最终预测最差 NRMSE `7.50e-6`；最大绝对误差 `0.0962` 出现在长 horizon 的大幅值尾部分位数。近零用例的中间 NRMSE 可达 `7.01e-5`，对应绝对偏差仅 `8.1e-8`，满足上述混合误差界。权重和结构检查精确一致。

工程验证：8 个模型单测、2 个 CLI 测试、2 个 Python 检查通过；最新优化 CLI 再验数值协变量及近零裁剪用例。默认全量 `cargo test` 在未修改的 `vk_mem_info` 示例编译失败；排除示例后的库测试为 1224 passed / 23 failed / 79 ignored，全部失败名称保存在验证记录中，未继续宣称其余集成测试通过。失败位于本次未修改的模型/算子路径；不据此声明全库通过。


优化前 GPU 实测见 [gpu_verification.json](gpu_verification.json)：M3 Max / MoltenVK 1.4.2，最终 glslang 15.1.0 shader；10 个用例在 SIMD / 严格 Vulkan / Auto 下执行 30 次，比较 10,182 个检查点。其中 20 次 GPU 执行、6,788 个检查点全部通过同一误差界，每个 Transformer 块实际记录 252 个投影/Timestral dispatch。GPU 最差最终 NRMSE 为 `5.84e-6`；最大最终绝对误差 `0.0703125` 出现在长 horizon 的大幅值尾部分位数，中间尾部分位数绝对误差可达 `4736`，不能据此声称所有绝对误差都很小。Vulkan 与 Auto 的最终预测逐位一致，但它们与 Oracle 的浮点计算按数值界验收。

另有 4 次普通 GPU CLI（严格 Vulkan / `--gpu`、关闭 parity trace）与插桩 GPU 的预测精确一致；设备不可用时 CPU/Auto 输出精确一致，严格 Vulkan 返回错误。8 个模型单测、3 个 CLI 测试、3 个 Python 检查、CPU-only 库编译、Vulkan 构建和完整 shader 检查通过。GPU 扩展后未重复全量测试，原有失败见上文记录。

上述 GPU Oracle 检查实测 M3 Max/MoltenVK；优化前 NAVI31/RADV 的性能和最终输出验证见 [PERFORMANCE.md](PERFORMANCE.md)，最新结果见 [GPU_OPTIMIZATION.md](GPU_OPTIMIZATION.md)。多尺寸（5M/28M/123M/209M）GPU 实测 aarch64 Vulkan 主机/Vulkan，四尺寸 CPU 和 GPU 均验证通过。数据集预测指标仍未验证。构建工具和依赖均保留在仓库 .venv / target，模型文件始终从上述 models 目录读取。

上一版 F32 分块投影路径另见 [gpu_optimization_verification.json](gpu_optimization_verification.json)：M3 Max 上 10 个用例 × Vulkan/Auto，共 20 次 GPU 执行、6,788 个检查点，沿用原误差界全部通过；最差最终 NRMSE 为 `2.9871e-6`。两次关闭运行时 trace 的普通 CLI 输出与插桩结果精确一致。

当前显存驻留与小批次 F32 协作归约路径见 [gpu_small_input_verification.json](gpu_small_input_verification.json)：M3 Max 上 10 个用例 × Vulkan/Auto、6,788 个检查点全部通过原有误差界，最差最终 NRMSE 为 `3.1853e-6`。Vulkan/Auto 的预测精确一致；两次关闭运行时 trace 的普通入口也与对应插桩结果一致。权重仍按位模式检查，浮点归约允许上述误差。3 个 GPU/打包检查覆盖部分分块、padding、19/32/33 行边界及大幅值 F32/BF16 投影；8 个未改动的模型单测和 5 个 Python 检查通过。独显的最终预测和性能单独在 NAVI31 上验证。

**F16 的设备路径**见 [gpu_f16_verification.json](gpu_f16_verification.json)：aarch64 主机（NVIDIA，驱动 580.173.02）上 10 个用例 × Vulkan/SIMD，两个后端各 3,394 个检查点（共 6,788），全部通过 F16 容差带（atol `4e-2` / rtol `1e-1` / rms_rtol `6e-2`），每个 Transformer 块实际记录 252 个投影/Timestral dispatch。F16 的权重以半精度**转置**上传，设备侧由 `f16_matmul_tiled.comp` 的转置分支读取（`q8_stride == 2`），因此这条路径同时验证了那次转置分派改动。最差最终 NRMSE `7.04e-3`（多变量用例），同一用例的 CPU（SIMD）为 `4.80e-3`，两者同量级——差异来自 F16 权重本身，不是 GPU 与 CPU 的分歧。此前"F16 没有设备 kernel"的说法在本次实测后不再成立：仓库里 `gpu_supports()` 对 F16 的拒绝与 harness 的 `NO_DEVICE_KERNEL` 一并改掉。

## 性能复现

最新 GPU 优化与同机 A/B 见 [GPU_OPTIMIZATION.md](GPU_OPTIMIZATION.md)。优化前的线程扩展、最大上下文和验证边界保留在 [PERFORMANCE.md](PERFORMANCE.md)，原始采样见 [performance.json](performance.json)。

```sh
cargo build --release --features vulkan --bin rust-model-inference --example timestral_bench
.venv/bin/python -m tools.oracle.timestral.benchmark \
  --model "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --output-dir target/timestral-performance --wait-idle
```

默认比较 CPU/Vulkan、4 个 CPU 线程。每个输入启动独立进程：一次首次预测后，在同一个模型上计时 5 次重复预测；另外运行 3 次完整 CLI，计入进程启动、模型验证、预测、JSON 输出和退出。全部用例串行执行，保留系统文件缓存，不代表清空磁盘缓存后的启动。每次重复预测必须产生完全相同的本后端结果；CLI 必须与相同后端的常驻模型结果一致。CPU/GPU 之间沿用上文的数值误差界。

默认七个用例包含 96/512/4096 点上下文、8 个联合变量、数值协变量、1025 步预测，以及关闭对称平均的对照；其余用例保留官方默认行为。可用 `--case` / `--mode` 选择用例/后端，`--threads` 测线程扩展，`--warm-repeats` / `--cli-repeats` 调整采样数。`--mode auto` 也必须实际使用 GPU，回退不计作 GPU 性能。

32768 点最大上下文耗时较长，单独执行；下面每个后端只采一次常驻重复预测和一次完整 CLI，用于容量与延迟边界检查：

```sh
.venv/bin/python -m tools.oracle.timestral.benchmark \
  --model "$MODEL_DIR/Timestral-209M-F32.gguf" \
  --output-dir target/timestral-max-context --case max_context \
  --warm-repeats 1 --cli-repeats 1 --timeout 900 --wait-idle
```

`report.json` 保存每次耗时、模型/二进制哈希、峰值 RSS、实际后端、GPU 累计提交/上传/分配计数及最终输出比较。`warm_median_ms` 是同一个模型的完整预测耗时（含 CPU 前后处理，GPU 完成并读回后才停表）；`first_forecast_ms` 额外包含惰性 GPU 初始化/首次权重上传。模型文件打开和全部 F32 张量的验证另计，JSON 序列化也另计。RSS 是进程峰值，GPU 分配另从设备计数读取。

脚本在 macOS/Linux 通过 `wait4` 读取子进程峰值 RSS，完整 CLI 的计时覆盖子进程生命周期，排除 Python 测量进程的启动。`--wait-idle` 在每次测量前等待连续三秒无 Rust 编译/链接进程，并在测量期间每两秒采样一次；`observed_compilers` 非空的测量需剔除或重测，脚本不会自动重试。检测范围不代表整台主机完全空闲。比较器和后端检查可用 `.venv/bin/python -m unittest tools.oracle.timestral.test_benchmark` 自检。
