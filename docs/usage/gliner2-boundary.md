# GLiNER2.5 Boundary 家族用法

GLiNER2.5 的 **Boundary** 家族是结构化预测模型：不是分类，而是从文本里**抽出
span**（可选带关系、记录、计数）。走 `--jev --gliner2-boundary` 这条 CLI 路径，
HTTP 侧是 `POST /v1/jev/boundary`。

> Decide（分类）家族另有页面：[gliner2-decide](gliner2-decide.md)。
> 家族总览与融合评估见 [GLINER_FAMILY](../develop/GLINER_FAMILY.md)。

## 1. 家族成员

| checkpoint | encoder | 备注 |
|---|---|---|
| `gliner2.5-base-v1` | DeBERTa-v3-base（768 / 12 层 / 12 头） | 基准实现，4 个 head 全部可用 |
| `gliner2.5-multi-v1` | mDeBERTa-v3-base（768 / 12 / 12 / 3072，词表 250112） | 多语；转换器尺寸表按 `model_name` 查表，**零新代码** |
| `GLiNER2.5-multi-Decide` | 同上 | 与 multi-v1 同架构同尺寸 |
| `gliner2.5-small-v1` | DeBERTa-v3-**xsmall**（384 宽 / 6 头 / 1536 FF；**不是 small**） | `head_dim` 仍为 64，注意力形状看不出宽度变化，只有 embedding 与 FF 投影暴露它 |

转换器：`tools/converter/gliner/convert_boundary.py`，产出 `gliner2` F32 GGUF
（base-v1 为 747 MB，bundled heads 132 个 = boundary_head 102 + relation_scorer 12
+ record_decoder 18）。`config.json` 的 `boundary_head` setting 整块转写进
`gliner2.boundary.*` metadata。

> ⚠ **breaking**：`gliner2.boundary.relation_biaffine_content` 已列入 required
> metadata，旧的 GGUF 需重跑转换器。

## 2. CLI

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gliner2.5-base-v1/gliner2.5-base-v1-f32.gguf \
  --jev --gliner2-boundary \
  --jev-context "Alice lives in Paris. Bob works at Acme Corp." \
  --gliner2-schema '{"entities":["person","location","organization"]}'
```

输出是每个 field 的 `(start, end)` **词级** span；`--jev-output json` 给机器可读
格式。

`--gliner2-schema` 的形状（参考实现自己的 schema）：

```json
{
  "entities": ["person", "location"],
  "entity_descriptions": { "person": "a human being" }
}
```

`{"entities":{"person":[...]}}` 的 dict 写法也接受。另有两类 group：

- `relations`（关系头，head/tail 角色槽）
- `classifications`（分类头，形如 `[{"task":"topic","labels":["a","b"]}]`）
- `json_structures`（record 头，anchor/field 槽）

**group 的顺序就是契约**：它同时决定每个 field 落在哪个 marker index 上，也决定
extractive query id——关系头按 head/tail 角色槽读它，record 头按 anchor/field 槽
读它。参考实现的处理顺序是 `json_structures` → `entities` → `relations` →
`classifications`；先解析 relations 会把关系角色 id 抢成 0 和 1。

`--gliner2-boundary` 缺 `--gliner2-schema` 时 CLI 直接报错并给出示例。

## 3. HTTP

`POST /v1/jev/boundary`：

| 字段 | 说明 |
|---|---|
| `context` | 待抽取的文本（缺句号时参考实现会补一个 `.`，本路径同样补） |
| `schema` | 同 CLI 的 schema |
| `threshold` | span 分数门槛，缺省用 checkpoint 的 `pair_threshold` |
| `chunk_size` | 长文档路径的词窗口大小；**不给 = 一次抽取**，给了就按重叠窗口扫描再合并 |
| `chunk_overlap` | 相邻窗口重叠词数，必须小于 `chunk_size` |
| `include_confidence` / `include_spans` | 合并后的 payload 是否保留 `confidence` / `start`+`end`（长文档路径默认保留） |

`chunk_size` **默认关闭**而不是默认用参考实现的 384：这个端点既有的契约是单次
抽取 + per-span 诊断，静默切成分块扫描会改变所有现有调用方的响应形状。

## 4. 已确认的数值状态

逐阶段 byte-exact oracle 全过（22 个测试文件 / 68 个测试，**0 ignored**，含 HTTP）：

| 阶段 | 最大 delta |
|---|---:|
| BoundaryEncoder | 1.907e-6 |
| BoundaryQueryHead | 3.338e-6 / 1.431e-6 / 2.861e-6 |
| `score_explicit_pairs` | 2.384e-7 |
| 完整 feature `score_spans` | 5.722e-6 |
| 主线 `DocumentCandidatePool` | 2.622e-6 |
| shared pool scorer | 1.526e-5 |
| extract spans 端到端 | 2.813e-5（`input_ids` 精确一致） |
| relations / records / structures 端到端 | 2.0e-4 |
| record head | 1.0e-3 |
| overlap resolution / assignment / record specs | 精确一致（纯函数） |

`multi-v1` 的 structures 端到端 7 case 与 reference 逐位一致；`small-v1` 同样 7 case
逐位一致。

## 5. 已确认的行为差异

- `GLiNER2.5-multi-Decide` 在 threshold 0.5 下，reference 对英文文本**不输出任何
  structure**（仅 0.02 case 有）——这是模型行为差异，本仓库与 reference 一致。

## 6. 相关文档

- [GLINER_FAMILY](../develop/GLINER_FAMILY.md) — 12 个 checkpoint 的融合点评估
- [gliner2-decide](gliner2-decide.md) — Decide（分类）家族
- [Boundary oracle](../../tools/oracle/gliner_boundary/README.md) — 逐阶段 fixture 与对拍命令
