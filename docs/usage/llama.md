# llama / Granite / Nanbeige / MiniCPM5 用法

`general.architecture` 为 `llama` / `granite` / `nanbeige` 的 GGUF 全部走
`src/models/llama/` trunk。CLI 路由条件：

```rust
} else if arch == "llama" || arch == "granite" || arch == "nanbeige" {
    crate::models::llama::run_inference(...)
```

arch 区分 chat template、`add_special`、RoPE 公式等行为差异；**forward 实现共用**。

> 共用前置：构建 `cargo build --release --bin rust-model-inference`。
> KV cache 默认 F16；与 llama.cpp 位级对比时显式传 `--kv-cache f16`。
> 
> 常用生成参数（适用于所有 llama 家族）：
> 
> - `--max-context N`：KV cache 容量上限，默认 8192。
> - `--repetition-penalty α`：logit 级重复抑制，默认 1.0（禁用）；α > 1 抑制
>   重复。

## 1. 通用 Llama / MiniCPM5

`MiniCPM5-1B` 与通用 Llama 都使用 Qwen2 风格 chat template：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/MiniCPM5-1B-Q8_0.gguf \
  --prompt "法国的首都是" --max-tokens 30
```

对应 chat template（`src/models/llama/trunk/forward.rs:199`）：

```
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n
```

## 2. Granite

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/granite-XXXX-Q8_0.gguf \
  --prompt "Explain quantum entanglement briefly."
```

Granite 用 Granite 原生 chat template（`forward.rs:192-195`）：

```
<|start_of_role|>user<|end_of_role|>{prompt}<|end_of_text|>\n
<|start_of_role|>assistant<|end_of_role|>
```

附加处理（见 `src/app/text.rs:99-110` 注释）：

- `granite.attention.scale` metadata 若存在会覆盖默认的 `1/sqrt(n_embd_head)`
- 已确认 `src/models/llama/trunk/forward.rs` 在 Granite 路径下使用这个 scale
- 文档 [OPTIMIZATION.md](../develop/OPTIMIZATION.md) 中 Apple Silicon 性能基准
  使用 `Qwen3-0.6B`，不覆盖 Granite

## 3. Nanbeige4.2-3B

```bash
cargo run --profile release-fast --bin rust-model-inference -- \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/Nanbeige4.2-3B-GGUF/Nanbeige4.2-3B-Q8_0.gguf \
  --prompt "请只回答：北京是哪个国家的首都？" \
  --max-tokens 32 --temp 0 --threads 4 --max-context 256
```

- GGUF architecture 为 `nanbeige`，SPM tokenizer；22 层物理权重循环两次，44 个逻辑层各自保存 KV，第一轮末尾应用 `output_norm`。
- Q/K/V head dimension 为 128，不能从 `3072 / 48` 推导；Q/output attention width 为 6144，KV width 为 1024。
- 提供的聊天模型使用内嵌 ChatML 默认 system turn。默认关闭 thinking；`--thinking` 使用 `<think>\n` 后缀。没有聊天模板的旧 base GGUF 保留原始 prompt 输入。
- 验证文件：`Nanbeige4.2-3B-Q8_0.gguf`，4,434,787,248 bytes，SHA-256 `76627e550979d8ea5746cb11922ad10352d91546aa540c0e8292522f8dd9c2b5`；201 tensors（156 Q8_0、45 F32）。
- Oracle：llama.cpp `b96806d96061049a5b574269b049bf6241d63d46`，CPU、1 thread、flash attention 关闭；分别验证标量/F32 KV、ARM64 NEON/F32 KV 和默认 NEON/F16 KV。`Hello` 的 IDs 为 `[166100,23877]`，两步 greedy 为 `[152518,324]`；每种模式比较 1733 条记录，含 embedding、44 层各 13 个检查点、轮间归一化和每步 166144 个 F32 logits 的原始位模式，CLI 计算和 Session 输出均逐位一致。
- **F16 KV 的口径已更正（2026-12-18）**：4.2 当时记的「NEON/F16 中文四步的 4618 条记录也逐位一致」测的是 **PR 合并前的那版** `attention_head_f16` —— 那一版刻意复刻上游的 F16 算术（把 query 与 softmax 概率也舍入到 F16）。紧接着的 `29ac375e` 把它**改回仓库基线**（`dot_f16_f32` + online softmax，不舍入 query 与概率），因为那是**所有 llama 族模型共用**的路径、不能为 nanbeige 一家改共享算术。⇒ 逐位性是在那次回退里丢掉的，**与架构无关**：上游的 F16 KV 注意力本来就是 F16×F16 的算术，本仓库保留 F32。详见 [`GGML_PARITY_BOUNDARY.md`](../develop/GGML_PARITY_BOUNDARY.md#f16-kv-的注意力上游把-query-与概率也舍入到-f162026-12-18) 与 `COMPLETED_NOTES.md` §4.46。**现在 F16 KV 按误差 + 行为等价验收**（`tests/nanbeige.rs` 的两个 `F16_KV_*` 门限）。
- F32/F16 KV 下，Rust 单线程单 token 与 4 线程 batch=2 中文 prefill 的完整最终 logits，在标量和 NEON 两种模式分别逐位一致。普通 NEON/F16 CLI 中文聊天通过；其他量化、型号、CPU 架构、JEV 和 server 未纳入本次验证。共享 Q8_0 dispatch 改用现有 ggml NRC1 累加顺序；性能影响未测量。
- 中文、Unicode、空白、特殊 token 和空输入的六组 Tokenizer IDs 固定在 `tests/nanbeige.rs`。

标量回归（Oracle 构建只操作临时副本）：

```bash
MODEL=/Users/gouzi/Documents/git/rust-model-inference/models/Nanbeige4.2-3B-GGUF/Nanbeige4.2-3B-Q8_0.gguf
ORACLE=$(sh tools/oracle/nanbeige/build_oracle.sh /Users/gouzi/Documents/git/llama.cpp | tail -n 1)
RMI_PARITY_TRACE=/tmp/nanbeige-oracle.jsonl "$ORACLE" -m "$MODEL" -p Hello -n 2
RMI_NANBEIGE_MODEL="$MODEL" RMI_NANBEIGE_ORACLE_TRACE=/tmp/nanbeige-oracle.jsonl RMI_SCALAR=1 \
  cargo test --profile release-fast --features parity-trace --test nanbeige -- --include-ignored --test-threads=1
```

F16 KV 回归（**按误差验收**；逐位的那个测试现在只接 F32 KV）：

```bash
ORACLE=$(RMI_ORACLE_SIMD=1 sh tools/oracle/nanbeige/build_oracle.sh /Users/gouzi/Documents/git/llama.cpp | tail -n 1)
RMI_NANBEIGE_F16=1 RMI_PARITY_TRACE=/tmp/nanbeige-f16.jsonl "$ORACLE" -m "$MODEL" -p '你好，世界！' -n 4
RMI_NANBEIGE_PROMPT='你好，世界！' \
  RMI_NANBEIGE_MODEL="$MODEL" RMI_NANBEIGE_ORACLE_TRACE_F16=/tmp/nanbeige-f16.jsonl \
  cargo test --profile release-fast --features parity-trace --test nanbeige \
    nanbeige_f16_kv_matches_the_oracle_within_the_declared_tolerance -- --ignored
```

`RMI_SCALAR` 仅在 `parity-trace` 构建生效；普通构建继续使用现有 SIMD。检查保留首个分叉的 trace 文件，全部通过后清理 Rust trace。

### 3.1 Nanbeige4.3-3B

```bash
cargo run --profile release-fast --bin rust-model-inference -- \
  --model models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q8_0.gguf \
  --prompt "请只回答：北京是哪个国家的首都？" \
  --max-tokens 32 --temp 0 --threads 4 --max-context 256
```

- **代码零改动**：架构与 4.2 相同（GGUF `nanbeige`、SPM tokenizer、22 层物理权重循环两次、44 个逻辑层各自保存 KV、第一轮末尾应用 `output_norm`），`src/models/llama/trunk/weights.rs` 的 `layer_loop_config` 直接吃这份 metadata。
- 与 4.2 的差别只有两个 metadata 值：`rope.freq_base` 70M → **120M**、`context_length` 262144 → **524288**。`num_loops=2`、`skip_loop_final_norm=false`、head_dim 128、48/8 heads、ffn 10752、vocab 166144、`layer_norm_rms_epsilon=1e-5` 全部相同。
- 验证文件：`Nanbeige4.3-3B-Q8_0.gguf`，4,434,786,912 bytes，SHA-256 `ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097`；201 tensors（156 Q8_0、45 F32），与 4.2 的张量结构逐项相同（字节数差 336，差在 metadata）。来源：`nanbeige/Nanbeige4.3-3B-GGUF`（ModelScope）。
- Tokenizer 与 4.2 **完全相同**：`Hello` 的 IDs 仍是 `[166100,23877]`，`tests/nanbeige.rs` 里那六组固定 IDs 直接沿用。权重不同 ⇒ greedy 输出不同：4.3 的两步 greedy 是 `[165999,165999]`（4.2 是 `[152518,324]`）。
- Oracle：llama.cpp `b96806d96061049a5b574269b049bf6241d63d46`，CPU、1 thread、flash attention 关闭。**x86 上的标量 oracle 必须在源码层关掉 SSE2**（见 [`GGML_PARITY_BOUNDARY.md`](../develop/GGML_PARITY_BOUNDARY.md#x86-上把-sse2-层关掉-u__sse2__-救不回来得在源码层关2026-12-18)），关掉之后 1733 条记录（embedding、44 层各 13 个检查点、轮间归一化、每步 166144 个 F32 logits）逐位一致。
- 聊天模板：GGUF 自带 `tokenizer.chat_template`（含 tool calls 与 thinking），用 `--jinja` 渲染；不指定时走仓库内置的 4.2 ChatML（system turn 是 4.2 那句「你是南北阁……」）。两条路都实测答对「北京是中国的首都。」，`--jinja` 的输出多一个前导换行。
- 上下文与 KV：KV 成本 352 KiB/token（F32）或 176 KiB/token（F16）—— 44 逻辑层 × 2 × 8 kv heads × 128 dim。32k 上下文 F32 约 11.0 GiB、F16 约 5.5 GiB；模型标称的 512k 在本机（22 GiB 内存）放不下。
- **KV 精度口径**：F32 KV（CLI 默认）在 x86 标量口径下与 oracle **逐位一致**；**F16 KV 在任何架构上都不与上游逐位** —— 上游的 F16 KV 注意力是 **F16×F16** 的算术（ggml 的 F16 `vec_dot_type` 会把 F32 的 query 与 softmax 概率也舍入到 F16），本仓库保留 F32（更精确的一侧）。实测（Nanbeige4.3-3B Q8_0 / F16 KV，`Hello` 两步）：`attn_values` 相对 L2 最大 1.2e-2、最终 logits 相对 L2 最大 1.8e-3，**两侧的 greedy token 相同**（`[165999,165999]`），且这个互差**小于 F16 格式自身的代价**（上游侧 1.6e-3、本仓库侧 1.7e-3）。F16 KV 按**误差 + 行为等价**验收（`tests/nanbeige.rs` 的 `F16_KV_ATTENTION_RELATIVE_L2` / `F16_KV_LOGITS_RELATIVE_L2`）。机制与证据见 [`GGML_PARITY_BOUNDARY.md`](../develop/GGML_PARITY_BOUNDARY.md#f16-kv-的注意力上游把-query-与概率也舍入到-f162026-12-18) 与 `COMPLETED_NOTES.md` §4.46。
- 性能：本机（Intel Core Ultra 5 125H，18 线程，AVX2 无 AVX-512）Q8_0、4 线程，生成约 4.8 tok/s。权重每个 token 读两遍（两轮循环），约为同尺寸普通 3B 的一半。
- **设备端路径（Vulkan）**：已接线。nanbeige 的「22 组物理权重跑 44 个逻辑层」在设备侧实现了 —— 权重只上传一次、两个 loop 复用同一份绑定；KV 槽按**逻辑层**切（44 个槽）；轮间 RMSNorm 在设备上原地做（`rms_norm.comp` 的第二阶段每个 lane 读写同一个元素，跨 lane 无依赖，落地安全）。CPU 的 dense 路径不动（它只认「一层一组权重」），所以 CPU 参考仍是与上游逐位对上的那条通用路径。
  - 验收按仓库的设备路径口径（**误差 + 行为等价**，不按逐位）：`tests/nanbeige_device.rs` + `examples/vk_model_check nanbeige`。Intel Meteor Lake **核显**上，37 token prompt + 32 步 greedy：最差相对 L2 **8.2e-2**、scaled max 同量级、**top-1 token 全部相同**、KV cache 差 3.4e-2；门限 **12%**。
  - 参照量：同一 fixture 上 **host 自己的 F32 KV vs F16 KV 差 5.2e-2** —— 设备离 host 的距离与 host 自己两种 KV 格式之间的距离同量级，所以这不是设备算错。机制上：host 的 F16 KV 把 K/V 舍入到 F16 并用 F16 做注意力，设备的 arena 存的是同样 F16 舍入过的 K/V，但注意力在 F32 里以不同的归约顺序求和 ⇒ 设备站在**更精确**的那一侧，44 个逻辑层把这点差别放大。
  - 性能：核显上**跑不过 CPU**（batch=1，prompt 2.93 vs 5.36 tok/s、decode 2.74 vs 4.92 tok/s、wall 24.3 s vs 13.4 s，-81%），与仓库既有口径一致；**独显上的性能复测仍未做**（TODO-134）。
  - 不依赖真模型的回归：`src/models/llama/trunk/compute_tests.rs` 的 `nanbeige_loop_device_matches_cpu` 用合成的 2 物理层 × 2 loop fixture 比 CPU 与设备（prefill + 8 步 greedy），测的是接线本身 —— 去掉轮间 RMSNorm、让 KV 槽跟着物理层走、让所有逻辑层都读第一组权重，三种改坏都会被抓到。
- 未验证：其他量化档；JEV；server 端点；独显上的设备性能。

标量回归（Oracle 构建只操作临时副本）：

```bash
MODEL=models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q8_0.gguf
ORACLE=$(sh tools/oracle/nanbeige/build_oracle.sh /path/to/llama.cpp | tail -n 1)
RMI_PARITY_TRACE=/tmp/nanbeige-oracle.jsonl "$ORACLE" -m "$MODEL" -p Hello -n 2
RMI_NANBEIGE_MODEL="$MODEL" RMI_NANBEIGE_ORACLE_TRACE=/tmp/nanbeige-oracle.jsonl RMI_SCALAR=1 \
  cargo test --profile release-fast --features parity-trace --test nanbeige -- --include-ignored --test-threads=1
```

F16 KV 的对拍（**按误差验收**，不是逐位）：

```bash
MODEL=models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q8_0.gguf
ORACLE=$(sh tools/oracle/nanbeige/build_oracle.sh /path/to/llama.cpp | tail -n 1)
RMI_NANBEIGE_F16=1 RMI_PARITY_TRACE=/tmp/nanbeige-f16.jsonl "$ORACLE" -m "$MODEL" -p Hello -n 2
RMI_NANBEIGE_MODEL="$MODEL" RMI_NANBEIGE_ORACLE_TRACE_F16=/tmp/nanbeige-f16.jsonl RMI_SCALAR=1 \
  cargo test --profile release-fast --features parity-trace --test nanbeige \
    nanbeige_f16_kv_matches_the_oracle_within_the_declared_tolerance -- --ignored --nocapture
```

另外还有一条**不需要 oracle** 的回归：F32 KV 与 F16 KV 的 logits 相对 L2 必须落在
F16 格式自身的地板以内，且 greedy token 相同 ——
`cargo test --profile release-fast --features parity-trace --test nanbeige nanbeige_f16_kv_stays_inside_the_f16_rounding_floor -- --ignored --nocapture`。

## 4. CLI 路由速查

| GGUF `general.architecture` | chat template | BOS | 状态 |
|---|---|---|---|
| `llama`（含 MiniCPM5、Granite 之外的 Llama 家族） | Qwen2 风格 | 视 `add_bos_token` | `Verified`（MiniCPM5）/ 默认 |
| `granite` | Granite 风格 | 视 `add_bos_token` | `Supported` |
| `nanbeige` | Nanbeige4.2 ChatML；无模板时 raw prompt | GGUF add_bos_token | `Verified`（Q8_0 标量/F32 KV；F16 KV 按误差验收） |

## 5. 与 llama.cpp 的对齐

`docs/REFERENCE_IMPLEMENTATIONS.md` 中**通用 scalar 逐层对照**（诊断用，不是验收门）使用
`llama.cpp @ 749f688fcaa4c472ec034b08cb8a907c45cfaa02`：

```bash
tools/oracle/shared/build_llama_oracle.sh
RMI_Q4_0_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
RMI_LLAMA_ORACLE=/path/to/llama-eval-callback \
cargo test --locked --features parity-trace --test inference_parity -- \
    --ignored --test-threads=1 --nocapture
```

两条测试都是 `#[ignore]` 的（要模型 + 标量 oracle）；它报告**第一个**与 oracle 不逐位相同
的检查点，并断言那个分叉点的量级在舍入范围内（见
[`docs/develop/COMPLETED_NOTES.md`](../develop/COMPLETED_NOTES.md) §2.2）。

Nanbeige4.2 使用第 3 节中的独立固定版本和 Oracle 构建脚本。
Granite 尚无专属固定版本与构建脚本。

## 6. 服务端模式

```bash
cargo run --release --bin server -- \
  --model models/MiniCPM5-1B-Q8_0.gguf \
  --host 0.0.0.0 --port 8080 --threads 4
```

`gemma4 / hunyuan / lfm2 / llama` 等文本架构都按 CLI 选项暴露（`--host` /
`--port` 是 server 端唯一额外参数）。

## 7. 已确认的限制 / 边界

| 范围 | 行为 |
|---|---|
| Granite 非 greedy 解码 | 未限制；但只保证 `add_special` 与模板正确 |
| Nanbeige4.2-3B Q8_0 | 标量/F32、NEON/F32/F16 KV 逐位验证；其他量化、CPU 架构、JEV 和 server 未验证 |
| Granite `attention.scale` 缺失 | 回退到 `1/sqrt(n_embd_head)` |

## 8. 相关源码索引

- `src/models/llama/trunk/forward.rs` — forward + chat template 分派
- `src/models/llama/trunk/config.rs` — 配置加载
- `src/app/text.rs:99-110` — `llama` / `granite` / `nanbeige` CLI 路由
- `src/prompt.rs` — Hunyuan 与其他 chat template 构造（Granite 由 forward.rs 内联）
- `docs/REFERENCE_IMPLEMENTATIONS.md` — 通用 scalar pinned commit
- `docs/SUPPORTED_MODELS.md` — 验证状态

## 9. JEV 决策评分

`--jev` 是 OpenJEV 风格的 single-forward-pass 决策评分模式：跳过自回归
生成，直接读最后一层 logits 对候选 label tokens (A/B/C/…) 做 softmax。
通用协议、3 种 mode、JSON 输出、已知限制见
[`docs/usage/jev.md`](jev.md) 和
[`docs/usage/qwen3.md` §10](qwen3.md)。

### 9.1 Arch 路由

| Arch | JEV 路径 |
|---|---|
| `llama` / `qwen2_2` / `minicpm` | `app/jev/single/llama.rs::run_jev_decision_llama` → `llama::run_forward_logits_llama` |
| `granite` / `k2-horizon` | 同上（chat template 不同） |
| `nanbeige` | 保留历史路由；本次 SPM 聊天 GGUF 的 JEV 未验证 |

### 9.2 Chat template 差异（per-arch）

| Arch | Prompt 模板 |
|---|---|
| `llama` / `qwen2_2` | `system\n{sys}\nuser\n{payload}\nassistant\n` |
| `granite` | `<\|start_of_role\|>system<\|end_of_role\|>{sys}<\|end_of_text\|>\n<\|start_of_role\|>user<\|end_of_role\|>{payload}<\|end_of_text\|>\n<\|start_of_role\|>assistant<\|end_of_role\|>` |
| `k2-horizon` | 同 granite |
| `nanbeige` | 历史 JEV 模板为 `{sys}\n\n{payload}\n\nAnswer:`；不等同于新版 ChatML |

### 9.3 示例

```bash
# MiniCPM5-1B Q8_0 — Choice mode
rust-model-inference --model models/MiniCPM5-1B-Q8_0.gguf \
  --jev --jev-context "用户问的是航空公司的行李规定" \
  --jev-question "这是哪个业务领域？" \
  --jev-option "退款" --jev-option "行李" --jev-option "里程" \
  --threads 4

# Granite — Binary mode
rust-model-inference --model models/granite-Q8_0.gguf \
  --jev --jev-context "天空乌云密布，能听到远处雷声" \
  --jev-question "现在在下雨吗？" \
  --jev-option "是的" --jev-option "没有" --jev-positive A \
  --threads 4

```

> Nanbeige4.2 的 SPM 聊天模型尚未接入 JEV 的 BPE scorer，本次支持范围是文本 CLI 和 LlamaSession。
