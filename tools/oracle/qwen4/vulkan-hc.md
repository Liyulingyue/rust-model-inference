# Qwen4 Vulkan：设备内 final HC → 词表投影（内部试验）

本文记录接入会话之前的独立算子验证。显式 Auto 模式的 [CLI/HTTP 会话验证](vulkan-session.md) 另列。
模型的 CPU mixed hidden 和完整行缓冲继续供 JEV 与 MTP 验证器读取；本试验不迁移 PLE、GDN、QSA、KV
或任何计数器，不宣称严格 Vulkan 或整模并行已实现。

内部试验使用同一个映射 arena 和一条命令：按 stream 独立归一化并乘各自 gamma → down projection →
SiLU(down / streams) → up projection → 对每个坐标做 sigmoid gate，再把加权后的 streams 求平均 → 词表。
在 [试验代码](../../../src/vulkan/ops/qwen4_hc.rs) 中，归一化使用带 stream 步幅的独立 gamma descriptors，
[点运算](../../../shaders/glsl/qwen4_hc_elementwise.comp) 和量化投影共享 arena。真实下/上投影都保留
原生 Q8_0 权重和 compatible prepared activation，不用 F32 反量化替代。词表使用官方转换 Q8_0 或
UD-Q4_K_S 自带 Q6_K。结果只在完成提交且通过 finite 检查后交给调用者。

## 实测结果

Apple M3 Max，MoltenVK 1.4.2；两套模型各用三条不同幅度/相位的合成残差，以及从同一权重实际推理
捕获的一条 8192 元素 final HC 前残差。每条都比对 **248,320** 个 logits。

| 原生权重 | greedy ID | 4 条中最大绝对误差 | 4 条中最大相对 RMSE | 捕获行 ID（CPU / GPU） |
| --- | ---: | ---: | ---: | --- |
| 官方 FP8 → Q8_0（HC Q8_0、head Q8_0） | 4/4 | 0（观测） | 0（观测） | 760 / 760 |
| UD-Q4_K_S（HC Q8_0、head Q6_K） | 4/4 | 9.54e-7 | 约 7e-8 | 109266 / 109266 |

每条暖态调用：**1 次 compute submit**，无 transfer submit、无权重重新上传，主机写入 32,768 B 残差，
仅读出 993,280 B logits。两种捕获行都观察到零 logits 差异；这不是浮点逐位承诺，也不是吞吐结论。
三行非对称 F32 fixture 对比了 RMS、SiLU、gate、mix 与 logits（含近 ε 的 stream 和零行）；三行原生 Q8_0
fixture 使用不同 block scales、非对称输入和零行，两次暖态复用均通过。实际提交后注入 fence error，调用方
logits 保持不变且出错的试验 runtime 不再提交。

## 复现入口

同一 Apple M3 Max / MoltenVK，直接映射 arena，分别串行运行并明确指定一个本地权重。
只 mmap 首分片的四个相关张量；不运行完整模型，不计冷启动上传为暖态性能。

```bash
unset RMI_SCALAR RMI_F32_ACTIVATIONS
# 合成多行阶段检查和故障注入：
cargo test --locked --profile release-fast --lib --features vulkan \
  qwen4_final_hc_asymmetric_stages_and_atomic_failure -- --ignored --test-threads=1 --nocapture
# 合成量化多行试验：
cargo test --locked --profile release-fast --lib --features vulkan \
  qwen4_final_hc_native_q8_multirow -- --ignored --test-threads=1 --nocapture
# 每种实权重分别重复这一条。CAPTURE 为同权重 replay 生成的 prefix/in18.h.f32。
RMI_QWEN4_HC_GGUF="$MODEL" RMI_QWEN4_HC_CAPTURED_INPUT="$CAPTURE" \
  cargo test --locked --profile release-fast --lib --features vulkan \
  qwen4_final_hc_real_weights_one_resident_submission -- --ignored --test-threads=1 --nocapture
```

继续沿用全词表门槛：最大绝对误差 ≤ 0.05，相对 RMSE ≤ 0.003，greedy ID 一致；
不要求丢精度步骤逐位对齐。F32 合成夹具逐阶段比较，用 1e-4 级别门槛。

捕获残差的步骤见 [同历史 MTP replay](upstream-recheck.md)：每次用自己的 GGUF 生成 32,768 B capture；
不要把不同模型的隐藏态当成该权重推理结果。若不设 `RMI_QWEN4_HC_CAPTURED_INPUT`，仅验三条合成残差。
新 shader 的 manifest、Vulkan 1.1 SPIR-V 校验及本机重编译一致性通过；本机全仓 shader check 停在
未改动的 `nemotron_moe_route.spv`（glslang 16.6.0 重编译差异，修改前亦可复现）。
