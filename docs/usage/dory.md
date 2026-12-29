# Dory 1.0 用法

Dory 1.0（`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B`，架构 `dory`）是 4B 文本推理
模型，带独立 Vulkan 常驻图。Dory 本身不提供 JEV；本仓库为它提供了 JEV 兼容改造
（复用 Dory 前向做单次/分组标签打分）。

> [模板与数值对拍](../../tools/oracle/dory/chat-validation.md) 记录了参考提交、完整提示和测试方法。
> 历史硬件结果见 [DORY_REVIEW](../develop/DORY_REVIEW.md)。

## 1. 准备权重

用项目的模型下载环境获取官方 Q5_K_M 文件。

```sh
models/.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
                "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf",
                revision="0963c8000791e77b2b1b49aa387d92a6da9988d6",
                local_dir="models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF")
PY
shasum -a 256 models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/*.gguf
# 期望 96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0
```

`NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf`，3,673,288,864 bytes，SHA-256
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`。
模型：72 物理 / 192 虚拟层、16 输入 / 40 循环 / 16 输出、4 次 loop、
SWA / full attention、GPT-2 `pixtral` tokenizer。

## 2. CLI 文本

```sh
export RMI_DORY_Q5_MODEL="$PWD/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"
cargo build --locked --profile release-fast --bin rust-model-inference --bin rust-model-server
target/release-fast/rust-model-inference --model "$RMI_DORY_Q5_MODEL" \
  --prompt 'What color is the sky?' --temp 0 --max-tokens 8 --compute cpu --kv-cache f32
```

CLI 和 HTTP 默认使用 GGUF 的 `tokenizer.chat_template`。未传 thinking 参数时，由模板
决定默认行为。此版本默认开启思考。要直接回答，加 `--no-thinking`。
`--prompt` 对应一条 user 消息。多轮和 system 消息通过 HTTP 的 `messages` 数组传入。

| CLI | HTTP 的 `enable_thinking` | 本例的生成前缀末尾 | 输入 token 数 |
|---|---|---|---|
| 省略或 `--thinking` | 省略或 `true` | `<think>\n` | 22 |
| `--no-thinking` | `false` | `<think></think>` | 22 |

即使没有提供 system 消息，模板也会渲染空 system 轮。历史 assistant 的思考内容按
模板规则截去，保留答案。该 GGUF 明确关闭自动 BOS，首个 token 是 `<|im_start|>`。

`--chat-template-file FILE` 优先于 GGUF。`--jinja` 可显式使用内嵌模板。
CLI 单轮仍可用 `--chat-template chatml` 选择原来的内置格式，或用 `--chat-template none`
传入原始文本。缺少有效的内嵌模板时，请指定模板文件或显式选择 CLI 格式。

## 3. JEV 判定（本仓库的兼容改造）

Dory 本身不提供 JEV，下面的判定是本仓库在 Dory 前向上做的兼容改造，不是模型自带能力。

```sh
target/release-fast/rust-model-inference --model "$RMI_DORY_Q5_MODEL" \
  --jev --jev-context "A blue ball on grass" \
  --jev-question "What color is the ball?" \
  --jev-option Blue --jev-option Green --jev-option Red \
  --compute cpu --jev-output json
```

此例在官方 Q5_K_M 上的 CPU 实测结果为 A（Blue）0.914685、B（Green）0.063758、
C（Red）0.021557。完整的评分提示和参考 logits 见[对拍记录](../../tools/oracle/dory/chat-validation.md#jev-and-device-selection)。

单次和分组 JEV 保留自己的标签评分前缀。显式传 `--jinja` 或 `--chat-template-file`
时，JEV 关闭 thinking 再渲染，评分位置可能随模板变化。比较概率时要固定问题、候选、
上下文和模板设置。

如需设备路径，编译时加 `--features vulkan`，运行时设 `RMI_COMPUTE_TRACE=1` 查看
`scope=dory` 的实际后端。Dory 支持完整 Vulkan 前向。`--compute vulkan` 要求设备支持
`shaderFloat64`，不满足时返回错误。`--compute auto` 可在初始化失败时回退 CPU。
`backend=partial mode=jev` 仅用于没有完整设备路径的评分器。

## 4. HTTP

```sh
target/release-fast/rust-model-server --model "$RMI_DORY_Q5_MODEL" \
  --host 127.0.0.1 --port 8080 --compute cpu --kv-cache f32
```

另开一个终端发送请求。

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M",
       "messages":[{"role":"user","content":"What color is the sky?"}],
       "temperature":0,"max_tokens":8,"enable_thinking":false}'
```

也接受 `chat_template_kwargs.enable_thinking`，顶层字段优先。`/v1/messages`、
`/v1/messages/count_tokens`、`/v1/responses` 和流式请求使用同一套聊天提示。
Dory 只接收纯文本对话，工具与图像输入会报错。JEV 使用 `/v1/jev/score` 或
`/v1/jev/grouped`。

## 5. 已确认的状态

以下设备和性能数据来自[历史硬件测试](../develop/DORY_REVIEW.md)。
当时的 CLI 用内置 ChatML，复跑该基线时可加 `--chat-template chatml`。

| 范围 | 结论 |
|---|---|
| CPU 契约 | 结构 / token / embedding 精确检查通过 |
| 前向语义 | 与参考实现（200 行 `dory.cpp`）逐项对拍一致，未发现正确性缺陷 |
| Vulkan 设备路径 | aarch64 上 5 个硬件测试全过，GPU↔CPU **逐位一致** |
| 性能 | 设备路径比 CPU 快 **2.7×** |
| 设备覆盖 | 两个厂商（aarch64 集成 GPU + AMD RADV NAVI31），驱动 580.173.02、Vulkan API 1.4.312 |
| 状态词 | `Experimental`（完整 262144 上下文与其他设备、精度组合仍未全部验证） |

## 6. 复现

设置上文的 `RMI_DORY_Q5_MODEL` 后，运行真实权重测试。

```sh
RMI_AGREEMENT_MODEL="$RMI_DORY_Q5_MODEL" \
  cargo test --locked --profile release-fast --test cli_http_agreement \
  --test dory_q5_k_m -- --test-threads=1
```

## 7. 相关文档

- [DORY_REVIEW](../develop/DORY_REVIEW.md) — 审阅记录与发现清单
- [Oracle README](../../tools/oracle/dory/README.md) — 参考实现与证据
