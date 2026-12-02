# Vulkan GPU 后端用法

Vulkan 后端是**实验性**的：以 `--features vulkan` 编译，默认走 CPU。

> 实现细节、跨厂商验收流程与硬件矩阵见
> [VULKAN](../develop/VULKAN.md)；统一计算验证记录见
> [UNIFIED_COMPUTE_VALIDATION](../develop/UNIFIED_COMPUTE_VALIDATION.md)；
> RADV 实机记录见
> [VULKAN_RADV_VALIDATIONS](../develop/VULKAN_RADV_VALIDATIONS.md)。

## 1. 编译与运行

```bash
cargo build --release --features vulkan

# 强制 Vulkan（plain-text decoder）
cargo run --release --features vulkan -- \
  --model model.gguf --prompt 'Hello' --compute vulkan --kv-cache f16

# Auto：能用设备就用，不能就回 CPU
cargo run --release --features vulkan -- \
  --model model.gguf --prompt 'Hello' --compute auto

# HTTP 服务用同一策略
cargo run --release --features vulkan --bin rust-model-server -- \
  --model model.gguf --compute cpu
```

| 选项 | 说明 |
|---|---|
| `--compute cpu\|auto\|vulkan` | CLI 与 server 共用 |
| `--gpu` | **Auto 的别名**；与 `--compute` 不能同时给 |
| `--kv-cache f16\|f32` | Qwen3 / Llama 的 Vulkan 路径需要 F16 KV，**不静默改默认 F32** |

没有 Vulkan feature 或没有可用设备时：Auto 可回落到 CPU，**强制 Vulkan 报错**。
不支持的构造在启动时报错。

## 2. 强制 Vulkan 的当前声明范围

plain-text decoder：标准 Llama、Qwen3、受支持的 Qwen3.5。**embedding lookup、
tokenizer 与采样仍在主机**。多模态、JEV、embedding、交互 CLI 等未迁移模式明确
拒绝。强制模式下任何设备失败都返回错误（只有 Auto 才会重算并回 CPU）。

## 3. 投影级 offload 的覆盖

共享投影支持 F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K，其余格式
回退 CPU。各路径接入情况：

| 路径 | 在设备上 | 留在 CPU |
|---|---|---|
| Z-Image | DiT 路径 + VAE 的 F16 1×1 / 3×3 卷积（含 shortcut 与 upsample 后卷积） | VAE 归一化、激活、空间 attention、最近邻上采样 |
| YuE2 | AR/NAR 投影、VAE 普通卷积（`--yue2 --gpu`） | attention、状态更新、VAE 转置卷积；NAR F16 的 Q8 activation 合约暂留 CPU |
| Edge0 | MLX affine 4/8-bit（group=64）投影与 MoE 专家投影 | LoRA 低秩修正、recurrent/attention 状态与 MoE 路由合并 |
| LFM2 / LFM2.5 / LFM2MoE | Q/K/V、输出、FFN、专家、shortconv 输入/输出投影及 LM head | shortconv 状态与卷积、attention、归一化、激活、采样 |
| Embedding | BERT / EmbeddingGemma / Qwen 文本编码投影 | embedding lookup、归一化、pooling |
| AuK Base / Flash | DiT F16 / Q8_0 投影；F16 activation 舍入后匹配 CPU AVX2/F16C 点积归约；配套 Qwen2.5-Omni Q8_0 文本投影 | DiT attention、归一化、Euler/CFG、BigVGANFlow F32 VAE、参考音频 tower |

这些是**投影级 offload**：Edge0 的整图 Vulkan 资格仍为 false，全图融合仍需测量。

## 4. 带图与 `--compute`

规则只有一条——**runtime 有没有视觉路径**（`ComputePolicy::supports_vision`）：

| 架构 | `--compute vulkan` + 图像 |
|---|---|
| 有视觉路径：`qwen3` / `qwen3vl` / `qwen2vl` / `qwen3vlmoe` / `mage_vl` / `qwen35` / `qwen35moe` / `edge0` / `sensenova_loop` | **放行**：视觉塔在 CPU 编码，设备只跑它能跑的部分 |
| 没有视觉路径：llama 家族 / `lfm2moe` / `lfm3` / `falcon-h1` / `mellum` / `spark2_5` / `dory` / `gemma4` … | **拒绝**：`<arch> has no vision path; --mmproj/--image are not supported` |

放行**不再**以「有完整设备路径」为界：设备侧的量化 kernel 本来就不与 CPU 逐位
一致，而这套漂移在完整路径架构的**纯文本**上早已被接受，「图像一律拒绝」并没有
挡住任何文本路径没有的数值风险。

已知不一致（未改）：CPU 策略对没有视觉路径的架构仍然静默忽略图像，只有 Vulkan
会明确报错。

## 5. 调试开关

| 环境变量 | 作用 |
|---|---|
| `RMI_COMPUTE_TRACE=1` | 打印实际执行范围与设备累计计数 |
| `RUST_GPU_TEXT=1` | 恢复 Z-Image Qwen3 文本编码器的 GPU 投影（默认关） |
| `RUST_GPU_TRACE=1` | 打印每次 dispatch 的序号 / 形状 / 耗时 |
| `RUST_GPU_MAX_ROWS=<n>` | 超过 n 行的 matmul 回退 CPU（`0` = 全 CPU） |
| `RUST_GPU_TIMEOUT_MS=<n>` | 单次 GPU 调用看门狗超时（默认 5000） |

正确性基准：

```bash
cargo run --release --features vulkan --example vk_check
```

逐行比较 GPU 与 CPU 标量参考，覆盖 `(1024,1024)`、`(1024,3072)`、`(3072,1024)`、
`(1024,151936)`、`(16384,32)`，判定条件 `abs(gpu - cpu) <= 1e-4 + 1e-4 * abs(cpu)`；
Vulkan 错误、非有限输出或越界都会以非零状态退出。`vk_bench` 是独立吞吐基准。

shader 唯一源码在 `shaders/glsl/`：`bash scripts/vulkan-shaders.sh update` 重新
生成，`bash scripts/vulkan-shaders.sh check` 校验源码、SPIR-V 与 manifest。

## 6. 排障要点

- **ANV / Meteor Lake 偶发 wedge**：层 matmul dispatch 间歇性阻塞在驱动内部
  （`vkWaitForFences` 超时不生效）。看门狗超时后放弃该调用并 CPU 重算，进程不再
  挂死；但被放弃的线程可能在驱动内持续自旋（占用 1 核直到进程退出）。
- **共享 GEMV 入口缺少行数下界**：逐 token / 逐像素的细粒度循环会因每次单独
  fence 而比 CPU 慢一个数量级（Z-Image 文本编码器曾 GPU 5.42 s vs CPU 0.65 s）。
  **新增 offload 前先确认 `rows` 足够大**；临时解法是调用侧加作用域守卫
  （`ComputePool::disable_gpu_matmul_for_scope`），不要在共享算子里按模型加分支。
- **macOS**：自动查找系统 Loader 以及 Homebrew 的
  `/opt/homebrew/lib/libvulkan.dylib`、`/usr/local/lib/libvulkan.dylib`。
  `VK_ICD_FILENAMES`、`VK_DRIVER_FILES`、`DYLD_LIBRARY_PATH` 只用于排障。

## 7. 相关文档

- [VULKAN](../develop/VULKAN.md) — 架构、历史硬件矩阵与已知问题
- [UNIFIED_COMPUTE_VALIDATION](../develop/UNIFIED_COMPUTE_VALIDATION.md) — 统一计算验收
- [VULKAN_RADV_VALIDATIONS](../develop/VULKAN_RADV_VALIDATIONS.md) — RADV 实机记录
