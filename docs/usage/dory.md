# Dory 1.0 用法

Dory 1.0（`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B`，架构 `dory`）是 4B 文本推理
模型，带 JEV 单次/分组判定与独立 Vulkan 常驻图。

> 共用前置：`cargo build --release --bin rust-model-inference`。
> 审阅记录（发现清单、前向语义对拍、未验收范围）见
> [DORY_REVIEW](../develop/DORY_REVIEW.md)。

## 1. 准备权重

ModelScope 上没有这个 repo，走 HF 镜像：

```sh
HF_ENDPOINT=https://hf-mirror.com models/.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
                "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
                local_dir="models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF")
PY
sha256sum models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/*.gguf
# 期望 96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0
```

`NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf`，3,673,288,864 bytes，SHA-256
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`。
模型：72 物理 / 192 虚拟层、16 输入 / 40 循环 / 16 输出、4 次 loop、
SWA / full attention、GPT-2 `pixtral` tokenizer。

## 2. CLI 文本

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
  --prompt "Hello" --max-tokens 16 --compute vulkan
```

`--compute cpu` 与 `--compute vulkan` 输出相同：`Hello! How can I help you today?`
（设备 prefill 12.0 t/s）。

## 3. JEV 判定

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
  --jev --jev-context "A blue ball on grass" \
  --jev-question "What color is the ball?" \
  --jev-option Blue --jev-option Green --jev-option Red \
  --compute vulkan
```

设备与 CPU 的概率**完全相同**（Blue 0.9309 / Green 0.0166 / Red 0.0505），
prefill 5886 ms（设备）vs 24646 ms（CPU）——设备快 4.2×。

## 4. HTTP

| 端点 | 实测 |
|---|---|
| `/v1/chat/completions` | 200，`finish_reason=length`，24 completion tokens |
| `/v1/messages` | 200，Anthropic 形状的回复 |
| `/v1/messages/count_tokens` | 200，`input_tokens=19` |
| `/v1/jev/score` | 200，`Blue` 0.9461，`confidence=0.9461` |

服务端与 JEV 的数值和 [SUPPORTED_MODELS](../develop/SUPPORTED_MODELS.md) 里记的 0.9157 不同——那是**不同的提示
格式**（文档那条走 CLI 的 `--jev-context` + 选项路径，HTTP 走 `context` +
`questions` 字段），不是回归。

## 5. 已确认的状态

| 范围 | 结论 |
|---|---|
| CPU 契约 | 结构 / token / embedding 精确检查通过 |
| 前向语义 | 与参考实现（200 行 `dory.cpp`）逐项对拍一致，未发现正确性缺陷 |
| Vulkan 设备路径 | aarch64 上 5 个硬件测试全过，GPU↔CPU **逐位一致** |
| 性能 | 设备路径比 CPU 快 **2.7×** |
| 设备覆盖 | 两个厂商（aarch64 集成 GPU + AMD RADV NAVI31），驱动 580.173.02、Vulkan API 1.4.312 |
| 状态词 | `Experimental`（逐层 `l_out` 等更细检查点与部分档位仍未验收） |

## 6. 复现

```sh
# 硬件测试
RMI_DORY_Q5_MODEL="$PWD/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf" \
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  cargo test --locked --profile release-fast --features vulkan \
  --test dory_q5_k_m -- --ignored --nocapture --test-threads=1
```

## 7. 相关文档

- [DORY_REVIEW](../develop/DORY_REVIEW.md) — 审阅记录与发现清单
- [Oracle README](../../tools/oracle/dory/README.md) — 参考实现与证据
