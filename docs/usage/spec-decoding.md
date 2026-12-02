# 投机解码用法（MTP / DSpark / n-gram）

投机解码是「先起草、再验证」：起草器提出若干候选 token，目标模型一次前向把它们
全部验证，命中就批量前进，未命中就回滚。**它只改变前向次数，不改变输出 token**
——三种路径的输出都恒等于 greedy。

> 实现与上游契约见
> [SPECULATIVE_DECODING](../develop/SPECULATIVE_DECODING.md)；Qwen3.5 侧的入口
> 说明见 [qwen35](qwen35.md)。
>
> **仅 `qwen35` 目标支持**（MTP / DSpark / n-gram 三条轴都是）。其他架构会在启动时
> 显式报错。

## 1. 三条轴

| 轴 | 额外权重 | CLI | HTTP |
|---|---|---|---|
| MTP | 无（draft head 在主 GGUF 里） | `--mtp-draft N` | `--serve --mtp-draft N` |
| DSpark | 需要 sidecar GGUF（`dflash` 架构） | `--dspark-model <sidecar.gguf>` | `--serve --dspark-model <sidecar.gguf>` |
| n-gram | 无（用已提交 token 历史） | `--ngram-draft N` [--ngram-lookup N]` | `--serve --ngram-draft N` |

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

**目标必须走 CPU 路径**：非 `qwen35` target、设备路径在**启动时报错**；temp > 0 或
带图请求在**请求时**报错。flag 不会静默降级。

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
| 非 `qwen35` 架构 | 启动时报错（`--mtp-draft` / `--dspark-model` / `--ngram-draft` 各自的提示） |
| 设备路径 | DSpark / n-gram 启动时报错；MTP 支持（见 §2） |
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
| n-gram（Qwen3.5-2B，重复 prompt） | `--ngram-draft 8 --ngram-lookup 4`：48 个 token 跑 47 轮，1/8 草稿被接受。接受率本质上是负载相关的——重复文本才容易命中 n-gram |

## 7. 未实现

EAGLE3 与独立 draft 模型（standalone draft）仍未实现。

## 8. 相关文档

- [SPECULATIVE_DECODING](../develop/SPECULATIVE_DECODING.md) — 上游契约、阶段划分与实现细节
- [qwen35](qwen35.md) — Qwen3.5 型号的入口说明
- [DSpark oracle](../../tools/oracle/dspark/README.md) — 对拍记录与权重 pin
