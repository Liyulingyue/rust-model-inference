# JEV 决策评分

> **Status (2026-09-21)**：`--jev` CLI 是 OpenJEV 风格的 single-forward-pass
> 决策评分模式。9 个 model trunk 全支持（qwen3 / qwen3.5 / llama 家族 /
> gemma4 / lfm2 / lfm25 / spark2_5 / nemotron_h / hunyuan-dense）。
> 新增 Grouped 模式（MultiSelect + BlockChoice），支持多选与块级单选，
> 使用 per-group softmax 避免跨组概率污染。

## 1. 设计动机

标准的 LLM 生成模式（`--prompt "..."`）是自回归循环：prefill →
sample token 1 → 把 token 1 喂回去 → sample token 2 → …。这种模式
不适合两类场景：

1. **约束决策**：候选答案在调用前已确定（如客服路由的 3 个队列），模型
   只需要为每个候选打分，不该自由生成文本。
2. **结构化评分**：需要的是概率分布（或加权分），不是生成的字符串。

`--jev` 跳过自回归循环，**只做一次 prefill，读最后一层 logits**，然后
对候选 label tokens (A/B/C/…) 做 softmax 得到概率分布。

## 2. 协议

每条 `--jev-option` 是一个候选描述，会自动映射成 A/B/C/…，并以如下
system + JSON user 喂给模型：

```
<|im_start|>system
Answer the question using the supplied context and candidate answers.
Select the single best answer. Reply with only its letter label.<|im_end|>
<|im_start|>user
{"context": "...", "question": "...", "candidates": {"A": "...", "B": "...", ...}}<|im_end|>
<|im_start|>assistant
```

模型在最后一个 token 位置输出 A/B/C/... 中某个，我们读 logits 做
softmax 得到候选分布。

## 3. 三种 mode（自动检测）

模式按 `--jev-option` 形态自动判定，无需显式声明：

### 3.1 Choice（默认，K≥2）

```bash
rust-model-inference --model qwen3.gguf --jev \
  --jev-context "明天下午2点要去机场接人" \
  --jev-question "明天的天气怎么样？" \
  --jev-option "晴天" --jev-option "阴天" --jev-option "雨天"
```

输出：

```
choice: A
probabilities:
  A: 0.8248
  B: 0.1546
  C: 0.0206
```

### 3.2 Binary（K=2 + `--jev-positive`）

K=2 且指定 `--jev-positive` 时进入 binary 模式。`--jev-positive` 缺省为 A，
与 OpenJEV Web UI 行为一致（"first option as positive"）。

```bash
rust-model-inference --model qwen3.gguf --jev \
  --jev-context "天空乌云密布，能听到远处雷声" \
  --jev-question "现在在下雨吗？" \
  --jev-option "是的" --jev-option "没有" \
  --jev-positive A
```

输出：

```
choice: B
probability (A): 0.3679
```

### 3.3 Score（`description:value` 语法）

任意 `--jev-option` 含 `:` 自动进入 score 模式。每个选项关联一个数值，
最终输出 `Σ p_i × value_i`（期望分数）。

```bash
rust-model-inference --model qwen3.gguf --jev \
  --jev-context "今天股市整体上涨，科技板块表现强劲" \
  --jev-question "市场情绪如何？" \
  --jev-option "极度乐观:5" --jev-option "乐观:4" \
  --jev-option "中性:3" --jev-option "悲观:2" --jev-option "极度悲观:1"
```

输出：

```
score: 4.7372
breakdown:
  A: 0.8117 × 5 = 4.0586
  B: 0.1516 × 4 = 0.6065
  C: 0.0171 × 3 = 0.0513
  D: 0.0013 × 2 = 0.0025
  E: 0.0183 × 1 = 0.0183
```

### 3.4 候选超过 26 个（分组多趟打分）

打分器每个候选只读**一个** logit，而那个 logit 属于 label **第一个 token**
的 logit ⇒ 同一趟里的 label 必须**首 token 两两不同**。字母 `A..Z` 满足这条
（26 个单 token），而数字不满足：Qwen3 的 tokenizer 里 `1..=255` 有 **246 个
不是单 token**（只有 `1`..`9` 是），而且有 **9 组**共用同一个首 token
（`1`/`10`..`19`/`100`..`199` 等）⇒ 改成数字 label 会让打分器把两个候选当成
一个，**静默算错**。实测见 `tests/jev_label_tokens.rs`。

所以候选多于 26 个时**不是换 label，而是分趟**：每 26 个候选一趟（同一 context、
同一 question、候选的一段），prompt 形状与 label 仍是 `A..Z`；各趟优胜者再
互相打一趟，最后一趟定胜负。

- 候选上限 **255**（TypeSafe JEV 的 cardinality）；`Score` 模式仍是 26，因为它的
  结果是**对每个候选**的加权和，两趟的形式复现不出来；
- 报告的概率是**两趟的乘积形式**：候选 i 的概率 = 它那一趟的权重 × 它在本趟里的
  概率。两趟是独立前向 ⇒ 这是**近似**，不是精确后验（最后一趟只看见了各趟优胜者，
  不知道落败组里的亚军有多强）；
- 候选多于 26 个时，输出里的 `labels` 是**候选的位置**（`"1"`, `"2"`, …），不是模型
  产出的东西 —— 模型在每一趟里回答的仍然是字母；
- 代价：候选 N 的一次问题要 `ceil(N/26) + 1` 次前向（≤ 26 个仍是 1 次）。

## 4. 多 question（顺序 forward pass）

`--jev-question` 可重复，每次开启新问题；选项累积直到下一个
`--jev-question` 或结束。N 个问题 = N 次顺序 forward，每次只读最后一个位置的
logits。

**共用的前缀只算一次**（2026-12-20）。走 `Qwen3Session` 的 scorer——Qwen3 一族
（`qwen2` / `qwen3` / `qwen3moe` / `minimind2moe` / `qwen3vl` / `qwen3vlmoe` /
`mage_vl` 的文本路径）与 `hunyuan-dense`——会记住上一个 pass 留下的 KV：下一个
pass 的 prompt 开头与它相同时，只前向从整块边界起的尾部，开头的 KV 沿用上一个
pass 的。context 因此只 prefill 一次，N 个问题的前向量从
`N × (context + question_i)` 降到 `context + Σ question_i`。候选超过 26 个时的分组
打分（§3.4）与 grouped 模式走同一个 scorer，同样受益。

- **分数逐位不变**：续算点落在 `--prefill-batch-size` 的块边界上，后面每个 chunk
  的行与「完整 prefill 同一个 prompt」时一模一样，所以是同一个计算，不只是数值
  相等。`tests/jev_shared_prefix.rs` 在真实权重上按 bit 对拍。
- **`prefill_ms` 的含义随之变了**：第一个问题含 context 的 prefill，之后的只含
  自己的尾部，所以 JSON 输出里后面问题的 `prefill_ms` 会小得多。
- **关掉**：`RMI_JEV_SHARED_KV=0` 让每个 pass 都从空 KV 完整 prefill（对拍、排查
  用）。
- **设备 session 不共用**：`--compute vulkan` / `auto` 建起常驻设备 session 时，每个
  pass 仍完整 prefill（stderr 提示一次），见 TODO 的 JEV 条目。
- **其余 trunk 不共用**：llama / lfm2 / lfm25 / qwen35 / gemma4 / spark /
  nemotron_h 仍是每 pass 一次完整 prefill。

```bash
rust-model-inference --model qwen3.gguf --jev \
  --jev-context "天空乌云密布，能听到远处雷声" \
  --jev-question "现在在下雨吗？" --jev-option "yes" --jev-option "no" \
  --jev-question "需要带伞吗？" --jev-option "需要" --jev-option "不需要"
```

## 5. JSON 输出

`--jev-output json` 输出 newline-delimited JSON，每行一个 question：

```bash
rust-model-inference --model qwen3.gguf --jev \
  --jev-context "..." \
  --jev-question "..." \
  --jev-option "晴天:5" --jev-option "阴天:3" --jev-option "雨天:1" \
  --jev-output json
```

```json
{"mode":"score","question":"...","labels":["A","B","C"],"descriptions":["晴天","阴天","雨天"],"values":[5.0,3.0,1.0],"probabilities":{"A":0.81,"B":0.15,"C":0.04},"score":4.74,"prefill_ms":6470}
```

## 6. 架构原理

```
prefill ──► logits [batch, seq_len, vocab]
                      └── 只取 [0, -1] 最后一个 token 的 logits
                           │
                           ├── logits["A"] → softmax → P(A)
                           ├── logits["B"] → softmax → P(B)
                           └── argmax → 选概率最大的选项

没有自回归，没有第二次 forward，没有 embedding lookup
```

和"生成第一个 token"几乎完全一样，只是后半段不做循环 decode。

## 7. 跨 trunk 实现现状

| 架构 | 状态 | 实现方式 |
|---|---|---|
| Qwen3 / Qwen3-VL / Qwen3-MoE / MiniMind2-MoE（含 Qwen3-0.6B-Instruct / IQ4_NL / IQ4_XS / Q2_K…） | ✅ | `Qwen3Session::forward_logits`；`qwen3moe` / `minimind2moe` 复用同一文本路径 |
| Qwen3.5 / Qwen3.5-2B 等 dense + hybrid | ✅ | `Qwen35Session::forward_logits` |
| Llama trunk（llama / k2-horizon / granite / nanbeige / qwen2_2） | ✅ | `llama::run_forward_logits_llama`（copy-paste prefill） |
| Gemma4 | ✅ | `Gemma4Session::forward_logits`（thin wrapper over `forward_rows`） |
| LFM2（Liquid Foundation Model 2，attention + shortconv hybrid） | ✅ | `lfm2::run_forward_logits_lfm2`（copy-paste prefill） |
| LFM2.5（1.2B 等） | ✅ | `lfm25::run_forward_logits_lfm25`（copy-paste prefill） |
| Spark 2.5（1.7B / 4B） | ✅ | `SparkSession::forward_logits`（拆 `decode_step` 抽出 `forward_step_logits`） |
| Nemotron-H | ✅ | `nemotron_h::run_forward_logits_nemotron_h`（wrap `NemotronModel::prefill`） |
| Hunyuan-dense（Hy-MT2 1.8B / 7B） | ✅ | 复用 `Qwen3Session::forward_logits` + Hunyuan chat prompt |
| LFM2-MoE | ❌ | 待办（MoE 独立 trunk） |

> 模式分两类：
> 1. **Session API（薄包装）**：当 trunk 已经有 Session/forward_rows/prefill
>    这类结构化入口时，加一个 `forward_logits` 方法即可（qwen3 / qwen35 /
>    gemma4 / nemotron / spark）。
> 2. **Copy-paste prefill**：当 trunk 是 monolith（run_inference 一个
>    函数包揽全部），按当前 `run_inference` 的 setup + prefill 部分
>    拷贝一份独立函数（llama / lfm2 / lfm25）。

Dispatcher 在 `src/app/jev/single.rs::run_jev_decision` 中按 `general.architecture`
自动路由到对应 trunk 实现。

## 8. Per-arch chat template 差异

JEV 按 `general.architecture` 自动选 chat template：

| Arch | Chat template |
|---|---|
| qwen3 / qwen3moe / minimind2moe / qwen3vl | `<\|im_start\|>system\n...\n<\|im_end\|>\n<\|im_start\|>user\n...\n<\|im_end\|>\n<\|im_start\|>assistant\n` |
| qwen35 | 同 qwen3，但 positions 用 mrope `[t, t, t, 0]` |
| llama / qwen2_2 / minicpm | `system\n{...}\nuser\n{...}\nassistant\n` |
| k2-horizon | `<\|start_of_role\|>system<\|end_of_role\|>...<\|end_of_text\|>\n...<\|start_of_role\|>assistant<\|end_of_role\|>` |
| granite | 同 k2-horizon 格式 |
| nanbeige | base model，无 chat template，直接 `{system}\n\n{payload}\n\nAnswer:` |
| gemma4 | `{system}\n\n{payload}\n\n<turn\|>\n<\|turn>model\n` |
| lfm2 / lfm25 | `{role}\n{content}\n` + `assistant\n`（用 `tokenizer.bos_id()` 前缀） |
| spark2_5 | `<｜start▁of▁sentence｜><\|System\|>\n...\n<｜end▁of▁sentence｜><｜start▁of▁sentence｜><\|User\|>...\n<｜end▁of▁sentence｜><｜start▁of▁sentence｜><\|Bot\|></think>` |
| nemotron_h | base model，没有 chat template，直接 `{system}\n\n{payload}\n\nAnswer:` |
| hunyuan-dense (1.8B) | `<\|hy_User\|>{msg}<\|hy_Assistant\|>`（v1 模板） |
| hunyuan-dense (7B+) | raw 文本，无 chat header（`build_hunyuan_chat_prompt` 自动判别） |

## 9. 性能

`models/qwen3-0.6b-gguf/Qwen3-0.6B-IQ4_NL.gguf`，Intel Core Ultra 5 125H，4 threads：

| Mode | Prefill |
|---|---|
| Choice / Binary / Score（单 question） | ~5.7s (cold) |
| Multi-question × N | 第 1 题同上；之后的题只 prefill 自己的尾部（§4） |

注意：cold-start 包含模型加载 + tokenizer 初始化；连续运行时每次 prefill
只算真正的前向传播时间（~200ms 量级）。

**多 question 共用前缀的实测**（2026-12-20，Q8_0，4 线程，`release-fast`，context
1031 token，`tests/jev_shared_prefix.rs` 的那组问题）：

| | 每题单独 prefill | 共用前缀 |
|---|---:|---:|
| Qwen3-0.6B 第 2 题 | 21.6 s | 3.1 s |
| Qwen3-0.6B 30 个候选（3 趟） | 72.1 s | 20.7 s |
| Qwen3-0.6B 5 题合计 | 158 s | 74 s |
| Hy-MT2-1.8B 第 2 题 | 36.0 s | 4.0 s |
| Hy-MT2-1.8B 5 题合计 | 259 s | 97 s |

合计里有一题是 Score 模式：它的 system prompt 与其它题不同，没有可共用的前缀。

## 10. 端到端使用

```bash
cargo build --release --bin rust-model-inference

# Choice mode（默认）
./target/release/rust-model-inference \
  --model "models/qwen3-0.6b-gguf/Qwen3-0.6B-IQ4_NL.gguf" \
  --jev --jev-context "..." --jev-question "..." \
  --jev-option "晴天" --jev-option "阴天" --jev-option "雨天"

# Binary mode
./target/release/rust-model-inference \
  --model "models/..." \
  --jev --jev-question "..." --jev-option "yes" --jev-option "no" \
  --jev-positive A

# Score mode（description:value）
./target/release/rust-model-inference \
  --model "..." \
  --jev --jev-question "..." \
  --jev-option "极度乐观:5" --jev-option "乐观:4" --jev-option "中性:3"

# Multi-question（同一 context，N 次顺序 forward）
./target/release/rust-model-inference \
  --model "..." --jev --jev-context "..." \
  --jev-question "Q1" --jev-option "a" --jev-option "b" \
  --jev-question "Q2" --jev-option "x" --jev-option "y"

# JSON 输出（newline-delimited，每行一个 question）
./target/release/rust-model-inference \
  --model "..." --jev --jev-output json --jev-context "..." \
  --jev-question "..." --jev-option "晴天:5" --jev-option "阴天:3"
```

## 10a. Grouped 模式：MultiSelect + BlockChoice

> **实验性功能，与 Choice/Binary/Score 完全隔离。** Grouped 路径使用独立的
> `run_jev_grouped_decision` / `compute_grouped_jev_result` /
> `build_grouped_payload` 函数族，不调用、不影响原有 Choice/Binary/Score
> 的任何代码。详见 §13「隔离边界」。

### 动机

Choice / Binary / Score 使用**全局 softmax**：所有候选共享一个分母，互斥归一化。
当候选之间**不互斥**时（多选、块级独立选择），全局 softmax 会造成**跨组概率污染**——
一个组里的高分候选会压制其它组的概率，即使两组在语义上无关。

Grouped 模式改用 **per-group softmax**：每个组内独立归一化，组间概率互不影响。

### MultiSelect（成对二选一）

`--jev-multi` 标志激活。每 2 个 `--jev-option` 自动组成一组（正/反 binary pair），
每组独立 softmax，输出每个项目的独立判别结果。

```bash
./target/release/rust-model-inference \
  --model "models/..." --jev --jev-multi \
  --jev-context "元音字母判断" \
  --jev-question "以下哪些是元音？" \
  --jev-option "A是元音" --jev-option "A不是元音" \
  --jev-option "E是元音" --jev-option "E不是元音" \
  --jev-option "R是元音" --jev-option "R不是元音"
```

输出：
```
--- JEV decision (MultiSelect) ---
  [pair_1] choice: A
    A: 0.9933 — A是元音
    B: 0.0067 — A不是元音
    confidence: 0.9933 | entropy: 0.0393 | margin: 0.9866
  [pair_2] choice: C
    C: 0.9989 — E是元音
    D: 0.0011 — E不是元音
    ...
  [pair_3] choice: F
    E: 0.6225 — R是元音
    F: 0.3775 — R不是元音
    ...
```

### BlockChoice（显式分块，每块内单选）

`--jev-block "label"` 标记块边界，后续 `--jev-option` 归入当前块。每块独立 softmax，
块间互不影响。

```bash
./target/release/rust-model-inference \
  --model "models/..." --jev \
  --jev-context "用户偏好素食，买了一荤一素" \
  --jev-question "选一荤一素" \
  --jev-block "素菜" --jev-option "豆腐" --jev-option "青菜" --jev-option "西兰花" \
  --jev-block "荤菜" --jev-option "牛肉" --jev-option "猪肉" --jev-option "鸡肉"
```

### Batch Score（分组打分）

BlockChoice + `:value` 后缀 = 每块独立打分。每组内 softmax 后计算
`score = Σ p_i × value_i`，输出多个独立分数。

```bash
./target/release/rust-model-inference \
  --model "models/..." --jev \
  --jev-context "用户评价三道菜" \
  --jev-question "对每道菜打分（1-5）" \
  --jev-block "鱼香肉丝" --jev-option "1分:1" --jev-option "2分:2" --jev-option "3分:3" --jev-option "4分:4" --jev-option "5分:5" \
  --jev-block "宫保鸡丁" --jev-option "1分:1" --jev-option "2分:2" --jev-option "3分:3" --jev-option "4分:4" --jev-option "5分:5" \
  --jev-block "麻婆豆腐" --jev-option "1分:1" --jev-option "2分:2" --jev-option "3分:3" --jev-option "4分:4" --jev-option "5分:5"
```

输出：
```
--- JEV decision (BlockChoice) ---
  [鱼香肉丝] score: 4.2100
    A: 0.7100 × 1 = 0.7100 — 1分
    B: 0.1800 × 2 = 0.3600 — 2分
    C: 0.0800 × 3 = 0.2400 — 3分
    D: 0.0200 × 4 = 0.0800 — 4分
    E: 0.0100 × 5 = 0.0500 — 5分
    confidence: 0.7100 | entropy: 0.8900 | margin: 0.5300
  [宫保鸡丁] score: 3.4500
    ...
  [麻婆豆腐] score: 4.8200
    ...
```

### CLI 标志

| 标志 | 作用 | 与原有标志的关系 |
|---|---|---|
| `--jev-multi` | 激活 MultiSelect 模式（2 个 option 一组） | 与 `--jev-block` 互斥 |
| `--jev-block "label"` | 开始一个新块，后续 `--jev-option` 归入此块 | 可重复，每个 block = 一组 |
| `--jev-option` | 在 `--jev-block` 之后归入当前块；否则走原 Choice 路径 | 完全向后兼容 |

### 分组 softmax vs 全局 softmax

```
全局 softmax（Choice / Binary / Score）：
  p_i = exp(z_i) / Σ_all exp(z_j)
  → 所有候选互斥，一个高分候选压低所有其它概率

per-group softmax（MultiSelect / BlockChoice）：
  p_i = exp(z_i) / Σ_group exp(z_j)
  → 组内互斥归一化，组间概率独立
  → 一个组的高分候选不影响其它组的概率
```

### 字母标签分配

跨组连续分配 A-Z。例如 3 个组，每组 2 项：
- 组 1: A, B
- 组 2: C, D
- 组 3: E, F

上限 26 个（A-Z），跨所有组的选项总数 ≤ 26。

## 11. 与 OpenJEV 的差异

> 另有 [`openjev-nli.md`](../develop/openjev-nli.md)：`openjev/` **模型**（Qwen3.5 + NLI
> 分类头，`tools/converter/openjev/` 转换器 + qwen35 score head 接线）的适配
> 记录，与本节的 OpenJEV **协议/工具**对照是两回事。

| 维度 | 本实现 | OpenJEV |
|---|---|---|
| Model | 任何本地 GGUF（trunk-specific） | 锁定 Qwen3-4B-Instruct-2507 |
| Multi-question KV 复用 | ❌（每个 question 重新 prefill） | ❌（planned） |
| Shared prefix batching | ❌（TODO） | 计划中 |
| Score schema (`positive_id`) | ✅ | ✅ |
| Bilingual UI / i18n | ❌ | ✅ |
| HTTP API / JSON export | ❌（CLI 模式） | ✅ |
| 候选 label 单 token 校验 | ✅（硬约束） | ✅（硬约束） |
| MultiSelect（成对二选一） | ✅（实验性，per-group softmax） | ❌ |
| BlockChoice（块级单选） | ✅（实验性，per-group softmax） | ❌ |
| Batch Score（分组独立打分） | ✅（实验性，per-group `Σ p×value`） | ❌ |

### 11a. 与 RLCD（harshatheg/Qwen-2.5-1B-RLCD）的差异

RLCD 在 MLX 上的 [Parallel Constrained Decoding](https://www.modelscope.cn/models/harshatheg/Qwen-2.5-1B-RLCD)
走的是 **value-token sub-vocabulary logit slicing**：prefill 一次后把 KV cache
复制 M 份（每个 schema field 一份），单次 batched forward 评估所有 field 的
suffix，每个 field 的 logits 只在**候选 value token id 子集**上做 softmax。

JEV 与之的差异在 *scoring target*：

- **RLCD**：打分 `P(P0_CRITICAL | ctx)`、`P(P1_HIGH | ctx)` …… 直接在 value token 上
- **JEV（本仓库）**：打分 `P(A | ctx)`、`P(B | ctx)` …… 字母 token，再用
  `--jev-option` 把字母映射回 value

两种 path **都不在模型上加额外的 classification head**，只复用 LM head 的
next-token 分布；区别只在于 mask 哪一组 vocab。

**为什么 JEV 选字母投票**：

1. **多 token value 是反优势**。`P0_CRITICAL` 是 3 个 token（`P0` / `_` /
   `CRITICAL`），RLCD 要做 `pick(P0 vs P1) → continue(_ vs _HIGH) →
   continue(CRITICAL vs HIGH)`，3 次 forward + cache slice + tree
   disambiguation。字母投票里每个 option 是一个字母 → 永远 1 个 token
   → 1 次 forward。
2. **vocab edge case 不存在**。`A`/`B`/.../`Z` 在所有现代 BPE tokenizer
   里都是单 token，且 100% 在 vocab。Value-token 切片需要 value 的
   第一个 token 在 vocab 且可枚举，碰到 `<` `/` 等首字符或罕见词会失败。
3. **letter-following 是 instruction tuning 的标准训练目标**。Qwen /
   Llama / Mistral 全族 instruction GGUF 都学过高准确率字母对应，
   实测 Qwen2.5-1.5B-Instruct 在 yes/no 与 positive/negative/neutral
   上都是 ≥99% 置信度（`tests/qwen2_5_1_5b_jev.rs`，2026-10-03 验证）。
4. **confidence 数学等价**。字母路径是 `softmax({logits[A], logits[B], ...})`
   的 K 元分布；RLCD 是 `softmax({logits[tid_1], logits[tid_2], ...})`
   的 K 元分布。两者都是"vocab softmax over K tokens"，argmax + 概率
   解释完全等价。
5. **不影响 batched 路径**。当未来架构补上 batched LLM 时，字母投票
   直接复用：把 K 路字母 logits 改成 batched forward 的 K 行输出，剩下
   完全一样。Value-token 切片则要为每 field 维护一个候选 token 列表，
   多 token 还要写 tree，是额外的实现债。

**何时回过来切 value token**：

- 模型无 instruction tuning（旧 base LLaMA / Qwen-1 / Qwen-1.5 base
  不严格遵循字母指令）→ RLCD 路径更稳
- 用户要"原始 value probability" 而不是 "letter probability" → 必须切
- 多 token value 的概率分布本身有意义（不是只看 argmax）→ 必须切

JEV 当前落在 instruction-tuned GGUF 这条路，不需要切。`harshatheg/Qwen-2.5-1B-RLCD`
仓库的 README 里用的也是 `mlx-community/Qwen2.5-1.5B-Instruct-4bit`（instruct GGUF），
他们的切片只在 Apple Silicon + 5-7× latency reduction 那个具体场景里有优势
（KV broadcast 单 forward 评估 M fields）；在 trunk 复用、跨 arch、
无 MLX 的仓库里，字母投票是工程权衡上更便宜的等价物。

## 12. 已知限制

1. **Base model 准确率低**：Qwen3-0.6B 是 base model（不是 Instruct）。
   OpenJEV README 报告 base model 在 development challenge 上准确率仅
   65.7%。要让 JEV 输出真正"对的"答案，需要 instruct GGUF。机制本身
   在 base model 上能跑，只是选出的 label 不一定准确。
2. **label letters 必须单 token**：Qwen3 tokenizer 对 A/B/C/…/Z 是单
   token，其他现代 BPE tokenizer 一般也满足。校验在
   `verify_label_tokens_single` 中。**不能改成数字 label**：打分器读的是 label
   **第一个 token** 的 logit，Qwen3 tokenizer 里 `1..=255` 有 246 个不是单 token、
   且有 9 组共用首 token（`1`/`10`/`100`…）⇒ 会把两个候选当成一个（静默算错）。
   候选多于 26 个时改用**分趟**（见 §3.4），label 仍是字母。
3. **量化 KV drift**：Q4_NL 等量化会引入 ≤1 ULP drift，对单 forward pass
   影响比生成更大（生成可自我纠正，single-shot 选择不会）。可接受
   "次于 FP16 baseline 的概率分布但 argmax 偶尔分叉"的容忍度。
4. **per-arch chat template 硬编码**：每个 trunk 的 prompt format 是
   写死在 `run_jev_decision_*` 函数里的。如果上游 tokenizer chat
   template 变化，需要同步更新。
5. **Grouped 模式实验性**：MultiSelect / BlockChoice 使用单次前向 + 分组
   softmax，模型在前向时仍看到全部候选的 prompt。组内相对排序通常足够
   准确，但概率值本身的校准尚未验证。如需精确独立的 per-group 概率，
   可考虑 per-group 独立前向（当前未实现，开销 ×N）。

## 13. 隔离边界

Choice / Binary / Score 与 MultiSelect / BlockChoice 的代码路径**完全隔离**：

| 原有路径（Choice/Binary/Score） | 分组路径（MultiSelect/BlockChoice） |
|---|---|
| `run_jev_decision` | `run_jev_grouped_decision` |
| `prepare_jev_questions` | `prepare_jev_grouped_questions` |
| `build_jev_prompt` | `build_grouped_payload` + `build_grouped_system` |
| `compute_jev_result`（全局 softmax） | `compute_grouped_jev_result`（per-group softmax） |
| `run_jev_decision_{trunk}` × 9 | `run_jev_grouped_{trunk}` × 9 |
| `JevResult` | `JevGroupedResult` + `JevGroupResult` |
| `Serialize for JevResult` | `Serialize for JevGroupedResult` |

两条路径**共享的唯一代码**是 `verify_label_tokens_single`（校验 A-Z 单 token，
未改动）。原有 Choice/Binary/Score 的 prompt 构造、前向调用、softmax 后处理、
输出格式均未修改——`JevMode` 枚举新增 `MultiSelect` / `BlockChoice` 两个变体
仅导致原有 match arm 加了 `=> return Err(...)` 兜底，正常 Choice 调用不会触发。

## 14. 源码索引

> **Status (2026-09-22)**：JEV 评分已重构。`src/app/text.rs` 从 4597 行
> 降至 1748 行，所有 JEV 代码迁出至 `src/app/jev/` 子模块，下设三组目录：
> `types.rs`（数据）、`single.rs` + `single/<arch>.rs`（单 question 评分）、
> `grouped.rs` + `grouped/<arch>.rs`（分组评分）。两个评分 trait
> `JevScorer` / `JevGroupedScorer` 把原来 ~80% 的 per-arch 复制粘贴
> 收敛到 9-10 个 arch 各一个小 struct + 一个 dispatch 表项。
>
> **Status (2026-09-29)**：新增 `adapters/`。`JevScorer` 的打分本质是
> `logits[label_token_id]` softmax（见 `compute_jev_result`），要求「因果
> decoder + chat template + 单 token 的 A..Z label」三者同时成立。违背任一
> 前提的后端（CLM 是投影空间 cosine，GLiNER2 是 DeBERTa 编码器 + marker
> 位置过 MLP）套不进去，落到 `adapters/`。它不叫 scorer 因为它不实现
> trait——只是把结果包成统一的 `Vec<JevResult>`。

| 路径 | 角色 |
|---|---|
| `src/app/cli.rs` | `--jev*` CLI 解析（含 `--jev-multi` / `--jev-block`） |
| `src/app/jev/mod.rs` | 模块声明 + `pub use` 重导出 |
| `src/app/jev/types.rs` | `JevMode` / `JevQuestionInput` / `JevResult` / `JevGroupInput` / `JevGroupedQuestionInput` / `JevGroupResult` / `JevGroupedResult` / `PreparedQuestion` / `PreparedGroup` / `PreparedGroupedQuestion` + `impl Serialize for JevResult` / `JevGroupedResult` |
| `src/app/jev/single.rs` | `run_jev_decision` 入口 + 10 个 arch 的 dispatch 表 + `JevScorer` trait + `run_jev_decision_core` + 6 个共享 helper（`prepare_jev_questions` / `verify_label_tokens_single` / `jev_system_prompt` / `jev_labels` / `jev_payload_json` / `build_jev_prompt` / `print_jev_question` / `compute_jev_result`） |
| `src/app/jev/single/qwen3.rs` (114 行) | Qwen3 single-mode scorer + `run_jev_decision_qwen3`；`PassForwards` 让相邻 pass 共用前缀的 KV（§4），`Qwen3JevScorer` 与 Hunyuan 的 scorer 共用 |
| `src/app/jev/single/qwen35.rs` (130 行) | Qwen3.5 single-mode scorer + `run_jev_decision_qwen35`（走 `JevScorer` trait，通过 `run_forward_logits_qwen35_with_batch` free function） |
| `src/app/jev/single/llama.rs` (141 行) | Llama 家族 single-mode scorer（覆盖 llama / k2-horizon / granite / nanbeige / qwen2_2 / minicpm）+ `run_jev_decision_llama` |
| `src/app/jev/single/gemma4.rs` (117 行) | Gemma4 single-mode scorer + `run_jev_decision_gemma4` |
| `src/app/jev/single/lfm2.rs` (134 行) | LFM2 single-mode scorer；同时作为 `lfm25` / `lfm2moe` 的 inner |
| `src/app/jev/single/spark.rs` (118 行) | Spark2.5 single-mode scorer + `run_jev_decision_spark` |
| `src/app/jev/single/lfm25.rs` (89 行) | LFM2.5 包装 `Lfm2JevScorer` 的 single-mode scorer |
| `src/app/jev/single/lfm2moe.rs` (90 行) | LFM2 MoE 包装 `Lfm2JevScorer` 的 single-mode scorer |
| `src/app/jev/single/nemotron_h.rs` (90 行) | Nemotron-H single-mode scorer |
| `src/app/jev/single/hunyuan.rs` (129 行) | Hunyuan-Dense single-mode scorer（自持 `Qwen3Model`，forward 走 `PassForwards`） |
| `src/app/jev/grouped.rs` | `run_jev_grouped_decision` 入口 + 9 个 arch 的 dispatch 表 + `JevGroupedScorer` trait + `run_jev_grouped_core` + 7 个共享 helper（`prepare_jev_grouped_questions` / `build_grouped_system` / `build_grouped_payload` / `allocate_group_labels` / `build_jev_token_ids_for_arch` / `compute_grouped_jev_result` / `print_grouped_result_text`） |
| `src/app/jev/grouped/qwen3.rs` (92 行) | Qwen3 grouped scorer（包 `Qwen3JevScorer`） |
| `src/app/jev/grouped/qwen35.rs` (117 行) | Qwen3.5 grouped scorer + `run_jev_grouped_qwen35`（走 `JevGroupedScorer` trait，同上通过 free function） |
| `src/app/jev/grouped/llama.rs` (91 行) | Llama 家族 grouped scorer |
| `src/app/jev/grouped/gemma4.rs` (92 行) | Gemma4 grouped scorer |
| `src/app/jev/grouped/lfm2.rs` (93 行) | LFM2 grouped scorer |
| `src/app/jev/grouped/spark.rs` (85 行) | Spark2.5 grouped scorer |
| `src/app/jev/grouped/lfm25.rs` (91 行) | LFM2.5 grouped scorer |
| `src/app/jev/grouped/nemotron_h.rs` (79 行) | Nemotron-H grouped scorer |
| `src/app/jev/grouped/hunyuan.rs` (95 行) | Hunyuan-Dense grouped scorer |
| `src/app/jev/adapters/mod.rs` | 说明为什么会有这一层：`JevScorer` 表达不了的后端（不同架构 / 不同打分规则）在这里落地，只负责产出统一形状的 `Vec<JevResult>` |
| `src/app/jev/adapters/gliner2.rs` | GLiNER2.5-Decide adapter：`gliner2_schema` / `schema_from_questions` / `schema_from_label_sets`（构造任务集）、`run_gliner2_scoring` / `run_gliner2_decision`、`load_gliner2_source` |
| `src/app/jev/clm.rs` | CLM adapter（同类里更早的一个，未迁入 `adapters/`：已合并验证过，搬迁只会产生无收益 churn） |
| `src/models/*/trunk/forward.rs` 或 `session.rs` | 各 trunk 的 `forward_logits` 实现 |
| `tests/quantized_inference.rs` | 已有 IQ4_NL parity 测试 |

## 15. JevScorer trait 重构

> **2026-09-22**：随着 trunk 数量增长，每个 `run_jev_decision_<arch>`
> 内部 ~95 行的复制粘贴（chat template、tokenizer 交互、prefill
> 调用、logits 读取、softmax、结果包装）成为维护负担。本次重构把
> per-arch 差异收敛到一个 trait + 一个小 struct。

```rust
pub(crate) trait JevScorer {
    fn scorer_label(&self) -> &'static str;
    fn build_prompt(
        &self,
        context: &str,
        q: &PreparedQuestion,
    ) -> Result<Vec<u32>, String>;
    fn forward_logits(
        &mut self,
        token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String>;
    fn tokenizer(&self) -> &BPETokenizer;
}

fn run_jev_decision_core<S: JevScorer>(
    _source: Arc<dyn TensorSource>,
    context: &str,
    per_question: &[PreparedQuestion],
    output_json: bool,
    scorer: &mut S,
) -> Result<Vec<JevResult>, String> {
    for q in per_question {
        let labels = jev_labels(q);
        let token_ids = scorer.build_prompt(context, q)?;
        if !output_json {
            print_jev_question(q, &labels);
        }
        let (logits, prefill_dur) = scorer.forward_logits(token_ids)?;
        results.push(compute_jev_result(
            q, scorer.tokenizer(), &labels, &logits, prefill_dur.as_millis(),
        ));
    }
    Ok(results)
}
```

每个 arch 只需要 ~30-100 行：

```rust
pub(crate) struct Qwen3JevScorer {
    pub(crate) model: Qwen3Model<'a>,
    pub(crate) tokenizer: Arc<BPETokenizer>,
    pub(crate) pool: Arc<ComputePool>,
}

impl JevScorer for Qwen3JevScorer {
    fn scorer_label(&self) -> &'static str { "Qwen3" }
    fn build_prompt(&self, context: &str, q: &PreparedQuestion)
        -> Result<Vec<u32>, String> { /* qwen3 chat template */ }
    fn forward_logits(&mut self, token_ids: Vec<u32>)
        -> Result<(Vec<f32>, Duration), String> {
        /* run_forward_logits_qwen3_with_batch */
    }
    fn tokenizer(&self) -> &BPETokenizer { &self.tokenizer }
}

pub(crate) fn run_jev_decision_qwen3(
    source, context, per_question, n_threads_arg, prefill_batch_size, output_json,
) -> Result<Vec<JevResult>, String> {
    let scorer = Qwen3JevScorer::new(source, n_threads, prefill_batch_size)?;
    run_jev_decision_core(source, context, per_question, output_json, &mut scorer)
}
```

**Dispatch 表**从一个 ~95 行的 match 缩成一个紧凑 map：

```rust
let results = match &*arch {
    "qwen3" | "qwen3vl" => qwen3::run_jev_decision_qwen3(...)?,
    "qwen35" => qwen35::run_jev_decision_qwen35(...)?,  // trait, via free fn
    "llama" | "k2-horizon" | ... => llama::run_jev_decision_llama(...)?,
    ...
    other => return Err(format!("unsupported arch {:?}", other)),
};
```

### 两条 trait 兼容路径（修订 2026-09-22）

**事实**：所有 9 个 trunk 都是 zero-copy mmap（数据没有 copy 到 Vec）。
区别在于把零拷贝表达成什么类型 — 也是为什么 `JevScorer` trait 兼容
9 个 trunk 的关键：

- **owned + transmute `'a → 'static`**（Qwen3 / Gemma4 / Hunyuan）：
  `Qwen3Model::from_source` 在 `src/models/qwen3/trunk/weights.rs:522-523`
  用 `unsafe { std::mem::transmute(&[u8] → &'static [u8]) }` 把 mmap 字节
  假装成 `'static`。前提是 model **自身持有** `Arc<dyn TensorSource>`
  （`weights.rs:26`），所以 mmap 区域生命周期 ≥ self。`JevScorer` 持有
  owned `'static` 化 model，干净。
- **free function 借 source**（Llama / LFM2 / LFM2.5 / LFM2-MoE / Spark /
  Nemotron-H / **Qwen3.5**）：trunk 暴露
  `run_forward_logits_*_with_batch(source: &dyn TensorSource, ...)`
  free function。`JevScorer` 不持有 model，每次 `forward_logits` 把
  `self.source.as_ref()` 借给 free function（后者自己内部 `from_source`
  + session 生命 + `forward_logits`，管完就丢）。`LlamaSession<'a>` /
  `Qwen35Model<'a>` 等内部类型也带 `'a`，但 JEV 走 free function 路径绕开。

**Qwen3.5 走 trait**（2026-09-22，commit `53581f3`）：trunk 加了
`run_forward_logits_qwen35_with_batch` free function（内部
`Qwen35Model::from_source` + `Qwen35Session::new_with_prefill_batch_size` +
`build_qwen35_positions` + `session.forward_logits`），`single/qwen35.rs` /
`grouped/qwen35.rs` 改成 Llama 风格 `JevScorer` / `JevGroupedScorer` impl。
`Qwen35Model<'a>` 不动，zero-copy 完全保留。
Qwen3.5-0.8B Q8_0 真实模型上 JEV 单 + group smoke test 跑通（Paris = 0.9141、
pair_1 = A 0.7158）；图片推理路径（`--image` + mmproj，apple.png）确认不受
影响。

**结论**：9 个 trunk 完全对称 — 2 条路径（owned + transmute / free function）
覆盖全部情况。JEV dispatch 表 9 行 match，每行结构相同，不再有"特殊" inline
循环。Follow-up 已完成（`docs/develop/TODO.md` JEV section 标 ✅ 2026-09-22）。
`JevScorer` / `JevGroupedScorer` impl。`Qwen35Model<'a>` 不动，zero-copy
保留。

### Grouped trait：`JevGroupedScorer`

`JevGroupedScorer` 是 `JevScorer` 的"per-group softmax"对应版本：

```rust
pub(crate) trait JevGroupedScorer {
    fn scorer_label(&self) -> &'static str;
    fn build_grouped_prompt(
        &self, context: &str, q: &PreparedGroupedQuestion,
    ) -> Result<(Vec<Vec<char>>, Vec<u32>), String>;
    fn forward_logits(
        &mut self, token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String>;
    fn tokenizer(&self) -> &BPETokenizer;
}
```

每个 grouped scorer 是一个**薄包装**持有对应的 single-mode scorer：

```rust
struct Qwen3JevGroupedScorer {
    inner: Qwen3JevScorer,
}

impl JevGroupedScorer for Qwen3JevGroupedScorer {
    fn build_grouped_prompt(&self, context, q)
        -> Result<(Vec<Vec<char>>, Vec<u32>), String> {
        // 用 self.inner.model.tokenizer() 复用同一份 chat template
        let group_labels = allocate_group_labels(q);
        let token_ids = build_jev_token_ids_for_arch(
            "qwen3", self.inner.model.tokenizer(),
            build_grouped_system(), &build_grouped_payload(context, q)?,
        )?;
        Ok((group_labels, token_ids))
    }
    fn forward_logits(&mut self, token_ids)
        -> Result<(Vec<f32>, Duration), String> {
        self.inner.forward_logits(token_ids)
    }
    fn tokenizer(&self) -> &BPETokenizer { self.inner.tokenizer() }
}
```

这样 `run_jev_grouped_<arch>` 的 wrapper 与 single 一对一映射，新增
trunk 的代价：single 一个 struct + grouped 一个 struct + 两个 dispatch
表项。

### 重构收益（实测）

| 阶段 | text.rs 行数 | `jev/` 行数 | 总行数 |
|---|---|---|---|
| 重构前 | 4597 | — | 4597 |
| 重构后 + 抽出 `jev/mod.rs` | 1748 | 2876 | 4624 |
| 重构后 + 三层目录拆分（types/single/grouped） | 1748 | 3197 (types 190 + single 608 + single/* 1101 + grouped 496 + grouped/* 775) | 4945 |

每行平均职责更清晰，但行数总量略增（多出的 ~200 行是每个文件顶部
`//! doc comment` 和 `use ...`）。**关键收益是消除复制粘贴**：新加一个
trunk 现在是 ~70 行（JevScorer impl）+ ~30 行（JevGroupedScorer 包装）
+ 2 行 dispatch，原来的 ~190 行重复。

### 测试

- `cargo test --release --lib`: 775 passed / 14 failed / 58 ignored
- 14 个失败全部是**预存在**（bf16 / f16 / matmul neon parity / rope vision /
  qwen35 projector），与本次重构无关
- JEV 单 question 模式（Choice）：Qwen3-0.6B Paris = 1.0000 ✓
- JEV grouped 模式（MultiSelect）：`pair_1` choice = B ✓
- JEV grouped 模式（BlockChoice）：City→Paris, Country→France ✓

### Prefill 收益

Grouped JEV 在 Qwen3-0.6B 上 prefill 受益：

- B=1 → 2182 ms（per-token 循环）
- B=64 → 1631 ms（chunked prefill）
- **1.34× speedup**

Single JEV（300 token context）：

- B=1 → 3008 ms
- B=64 → 793 ms
- **3.8× speedup**

> Reference：上游协议来源 `references/openjev/decisionmaking/prompts.py`
> 的 system prompt + 候选排序 + 单 token label 协议。