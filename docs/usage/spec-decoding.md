# 投机解码用法（MTP / DSpark / n-gram）

投机解码是「先起草、再验证」：起草器提出若干候选 token，目标模型一次前向把它们
全部验证，命中就批量前进，未命中就回滚。**它只改变前向次数，不改变输出 token**
——三种路径的输出都恒等于 greedy。

> 实现与上游契约见
> [SPECULATIVE_DECODING](../develop/SPECULATIVE_DECODING.md)；Qwen3.5 侧的入口
> 说明见 [qwen35](qwen35.md)。
>
> **MTP 与 n-gram 仅 `qwen35` 目标支持**；**DSpark 另支持 `inkling2_loop` /
> `inkling2`**（Inkling 2 loop 目标的专用 sidecar，见 [inkling2](inkling2.md)）。
> 其他架构会在启动时显式报错。

## 1. 三条轴

| 轴 | 额外权重 | CLI | HTTP | 目标 |
|---|---|---|---|---|
| MTP | 无（draft head 在主 GGUF 里） | `--mtp-draft N` | `--serve --mtp-draft N` | `qwen35` 族 |
| DSpark | 需要 sidecar GGUF（`dflash` 架构） | `--dspark-model <sidecar.gguf>` | `--serve --dspark-model <sidecar.gguf>` | `qwen35` 族、`inkling2_loop` / `inkling2` |
| n-gram | 无（用已提交 token 历史） | `--ngram-draft N` [--ngram-lookup N]` | `--serve --ngram-draft N` | `qwen35` 族 |

## 2. MTP

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --prompt "Hello" --max-tokens 64 --temp 0 --mtp-draft 4
```

`N` 是每轮起草的 token 数，`0` = 关闭。**只支持 greedy（`--temp 0`）**，**只支持
纯文本 prompt**——图像路径的 prompt 行是投影后的 embedding，拿不到 token id。

HTTP 侧 `--serve --mtp-draft N` 走同一条路：温度为 0 的请求走投机解码，其余请求
照旧逐 token 解码。

设备路径（Vulkan）也支持：起草头跑在设备上，目标侧新增两条采集路径——`normed`
区（整块归一化后读回每一行的 hidden，供起草头接续草稿）与 `logits_rows` 区
（`rows × vocab`，只在有 MTP 头的 checkpoint 上分配，供验证比对）。两条采集是
分开的：catch-up 只需要 hidden，验证才需要 logits。

## 3. DSpark

sidecar 是独立的 `dflash` 架构 GGUF（例如 `Qwen3.5-2B-DSpark`）：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --dspark-model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf \
  --prompt "Hello" --max-tokens 64 --temp 0
```

`--mtp-draft N` 可选，用来指定每轮草稿数（默认 8）。上游对应
`llama-server --spec-draft-model <sidecar> --spec-type draft-dspark
--spec-draft-n-max 8`（上游 `--spec-draft-n-max` 默认 3）。

**目标路径**（CPU 或设备都行）：非 `qwen35` target 在**启动时报错**；temp > 0 或
带图请求在**请求时**报错。flag 不会静默降级。设备路径上 sidecar 的编码器读到的是
设备捕获的每层输入残差流，与 CPU 路径同一批数值。

### Inkling 2 loop 目标

`inkling2_loop` / `inkling2` 用发布方给的 `mtp.safetensors`，经
`tools/converter/inkling2_dspark` 导出成同一个 `dflash` 布局：

```bash
python3 tools/converter/inkling2_dspark/convert_inkling2_dspark.py \
  --mtp models/Inkling-2-Mini-Fast-GGUF/mtp.safetensors \
  --target models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --config /path/to/config.json \
  --out models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-DSpark.gguf

cargo run --release --bin rust-model-inference -- \
  --model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --dspark-model models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-DSpark.gguf \
  --prompt "The capital of France is" --max-tokens 64 --temp 0
```

每轮草稿数由 sidecar 的 `block_size` 决定（8 → 每轮 7 个），不看 `--mtp-draft`。
设备路径**允许**：inkling2 的 visit 始终在 CPU 上跑，只有 LM head 走设备。
但 inkling2 的前向逐 token 执行，投机批次**没有吞吐收益**。详见
[inkling2](inkling2.md)。

## 4. n-gram

不需要任何第二份权重，用已提交的 token 历史做回溯：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --prompt "..." --max-tokens 64 --temp 0 \
  --ngram-draft 8 --ngram-lookup 4
```

| 选项 | 含义 |
|---|---|
| `--ngram-draft N` | 每轮草稿长（上游 `size_m`） |
| `--ngram-lookup N` | 查找的 n-gram 长（上游 `size_n`），缺省 12 |

**要求 draft ≥ lookup**——上游在该区间永不起草（会显式报错，不静默）。移植
`src/core/ngram.rs` 是上游 `common_ngram_simple_draft` 的逐行移植，边界保持一致：
位置 0 是 not-found 哨兵，回溯搜索跳过本轮所在的 occurrence，`copy_max < size_n`
与 `cur_len <= n + m + 1` 时不起草。

无匹配的轮退化为普通单 token 步，输出恒等于 greedy。

## 5. 门控矩阵

| 条件 | 结果 |
|---|---|
| 非 `qwen35` 架构 | `--mtp-draft` / `--ngram-draft` 启动时报错；`--dspark-model` 只对 `inkling2_loop` / `inkling2` 放行 |
| 设备路径 | MTP 支持（见 §2）；DSpark 的 `qwen35` 目标支持（设备与 CPU 都可跑，见 §6）；n-gram 启动时报错；DSpark 的 `inkling2` 目标允许 |
| temp > 0 | 请求时报错 |
| 带图请求 | 请求时报错 |
| 与 `--mtp-draft` / `--dspark-model` 叠加 | 显式报错 |
| n-gram 预算 < lookup | 显式报错 |
| 交互模式（无 `--prompt` / `--serve`） | 报错：投机解码在交互模式不可用，请用 `--prompt` 或 `--serve` |

## 6. 已实测

| 路径 | 结果 |
|---|---|
| DSpark（Qwen3.5-2B Q8_0 + sidecar Q8_0） | 起草 token 与 pinned llama.cpp `b96806d` 的 `--spec-type draft-dspark` **逐 token 相同**；投机输出与 plain greedy **逐 token 相同**；记录的 CLI run 提交 5 轮、14/40 个草稿被接受 |
| DSpark CLI vs HTTP | 同一 prompt 下输出**逐字节相同**，且都等于 plain greedy（哨兵 `cli_and_http_agree_on_dspark_speculative_decode` 断言） |
| DSpark 设备路径（Qwen3.5-2B Q8_0 + sidecar Q8_0，`--compute vulkan`） | 投机 token 与**设备自己的** greedy 逐 token 相同（两个后端求和顺序不同，跨后端不要求逐 token 相同）；设备与 CPU 同为 6/80 草稿接受（10 轮）；CLI 与 HTTP 都答 `Hello! 👋 How can I help you today?`，同为 `[dspark] 11 rounds, 13/88 drafts accepted (14.8%)` |
| n-gram（Qwen3.5-2B，重复 prompt） | `--ngram-draft 8 --ngram-lookup 4`：48 个 token 跑 47 轮，1/8 草稿被接受。接受率本质上是负载相关的——重复文本才容易命中 n-gram |
| DSpark（LuceLoop 26B Fast IQ4_NL + 导出的 sidecar） | 投机输出与 plain greedy **逐字节相同**（16 / 64 / 160-token 的 prompt，CLI 与 HTTP）；16 token 接受率 `1.00000`（14/14），与上游 llama.cpp master 相同。⚠ 逐 token 前向，无吞吐收益 |

## 7. 未实现

EAGLE3 与独立 draft 模型（standalone draft）仍未实现。

## 8. 相关文档

- [SPECULATIVE_DECODING](../develop/SPECULATIVE_DECODING.md) — 上游契约、阶段划分与实现细节
- [qwen35](qwen35.md) — Qwen3.5 型号的入口说明
- [inkling2](inkling2.md) — Inkling 2 loop 型号的入口说明（含 sidecar 导出）
- [DSpark oracle](../../tools/oracle/dspark/README.md) — 对拍记录与权重 pin
- [Inkling 2 oracle](../../tools/oracle/inkling2/validation.md) — 数值证据与已知缺口
