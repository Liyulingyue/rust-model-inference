# 服务端后端选择与路由

`rust-model-inference --serve` 启动的进程**只承载一个后端**，在启动时定死。
后端决定两件事：**能加载哪些权重**，以及**挂哪些路由**。

> 选择顺序、探测函数规矩与新增后端的决策树见
> [SERVER_BACKEND_SELECTION](../develop/SERVER_BACKEND_SELECTION.md)。

## 1. flag → 后端

| flag | 后端 | 备注 |
|---|---|---|
| （无） | `Text` | 兜底：生成模型 |
| `--embedding` | `Embedding` | 同一个 qwen3 GGUF 既能聊天也能 embedding |
| `--tts` | `Tts` | |
| `--audio <wav>` | `Asr` | Qwen3-ASR；Fun-ASR / VibeVoice 由 mmproj 探测（VibeVoice 有自己的 backend，`/v1/audio/transcriptions` 已注册） |
| `--audio <wav>` + `hy_v3` 架构 | `HySimulMt` | 内置音频塔，**拒绝额外 `--mmproj`** |
| `--clm-head <gguf>` | `Clm` | 头在第二个 GGUF 里 |
| `--gliner2-decide` | `Gliner2` | 分类模式 |
| `--gliner2-boundary` | `Gliner2Boundary` | 结构化抽取；权重里 `gliner2.variant` 必须是 `boundary` |
| `--decision-request` | `Decision` | THX-02（`general.architecture=thx02` 自动识别） |
| `fastframes_l` 架构 | `Video` | 单 GGUF 包，判别信息全在权重里 |
| （无需 flag） | `Rerank` | **元数据探测**：reranker 与普通 qwen3 的 arch 都是 `qwen3` |
| （无需 flag） | `Timestral` | arch 是 `timestral`，预测模式的请求体与聊天完全不同 |

`--gliner2-decide` 与 `--gliner2-boundary` 指向**同一个 arch**，靠权重里的
`gliner2.variant` 区分（`classification` vs `boundary`）。flag 决定跑哪个 head、
挂哪条路由；权重确认变体；两者不匹配时**报错而不是回退**——分类头在 boundary
GGUF 里根本不存在，回退会得到「加载成功、输出全空」的静默错误。

## 2. rerank 探测命中的冲突

rerank 靠元数据探测（`arch == "qwen3"` 且 `pooling_type == 4` 且存在
`cls.output.weight`），因为同 arch 两种语义无法从命令行区分。探测命中时，如果同时
给了别的后端 flag，服务端**显式 400**（而不是静默丢掉 flag）：

| 同时给的 flag | 行为 |
|---|---|
| `--clm-head h.gguf` | 400：`--clm-head` 选 CLM，但 model 是 reranker，`h.gguf` 会被丢 |
| `--gliner2-decide` | 400：同上，且 GLiNER2 需要 DeBERTa GGUF 而非 Qwen3 reranker |
| `--gliner2-boundary` | 400：同上，且 boundary 变体必须是 boundary-variant DeBERTa |
| `--mmproj m.gguf` | 400：`--mmproj` 意味多模态聊天，reranker 上它会被丢 |
| 无其它 backend flag | 正常进 Rerank |

`--tts` / `--audio` / `--embedding` 排在探测**之前**并各自提前 return，所以它们
天然优先。

## 3. 路由白名单

| 路由 | Text | Embedding | Asr | Tts | Rerank | Clm | Gliner2 | Timestral | Decision | HySimulMt | Video |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `/v1/chat/completions` 等 | ✓ | | | | | | | | | | |
| `/v1/embeddings` | | ✓ | | | | | | | | | |
| `/v1/audio/*` | | | ✓ | | | | | | | | |
| `/v1/audio/speech` | | | | ✓ | | | | | | | |
| `/v1/rerank` | | | | | ✓ | | | | | | |
| `/v1/jev/score` | ✓ | | | | | ✓ | ✓ | | ✓ | | |
| `/v1/jev/grouped` | ✓ | | | | | | | | ✓ | | |
| `/v1/jev/image*` | ✓（需 `--mmproj`） | | | | | | | | ✓ | | |
| `/v1/forecast` | | | | | | | | ✓ | | | |
| `/v1/decide`、`/v1/decide/batch` | | | | | | | | | ✓ | | |
| `/v1/jev/boundary` | | | | | | | ✓ | | | | |
| `/v1/audio/transcriptions[_json]` | | | | | | | | | | ✓ | |
| `/v1/videos/generations` | | | | | | | | | | | ✓ |

未列出的路由由 axum 直接 404。**这是模型能力边界，不是接口缺功能**——例如
`/v1/jev/grouped` 对 Clm / Gliner2 返回 404，因为 per-group softmax 在 cosine
打分和「每头独立归一化」里没有对应物。

`/v1/jev/boundary` 刻意**不** alias 到 `/v1/jev/score`：JEV 形状的 body 在那里会
因为缺 `schema` 字段而报反序列化错误，读起来像「请求写错了」，而不是「这个
server 不提供这个路由」。404 才是诚实的答案。

## 4. 各后端的额外约束

| 后端 | 约束 |
|---|---|
| `Decision`（THX-02） | 只挂 `/v1/decide`、`/v1/decide/batch` 与 JEV 系列；`--decision-thinker` 只用于同一 revision 的 merged thinker checkpoint；**服务器拒绝 `--decision-request`**（那是 CLI 文件/stdin 输入） |
| `HySimulMt` | 内置音频塔，拒绝 `--mmproj`；转写请求复用一个模型线程池，整个推理持有同一个 generation permit——并发转写返回 **429**，客户端取消也要等 blocking worker 结束才释放许可 |
| `Video`（FastFrames-L） | CLI 侧的 `--prompt/--out/--noise/--overwrite` 是输入接口而非服务器参数，服务端启动时用同一套校验并拒绝它们；几何与 seed 由请求体提供；同一进程一次只跑一个生成任务（忙时 **429**），客户端断开后计算结束前仍占用任务槽；返回 `video/mp4` |

## 5. 相关文档

- [SERVER_BACKEND_SELECTION](../develop/SERVER_BACKEND_SELECTION.md) — 选择顺序、探测函数规矩与决策树
- [jev](jev.md) — JEV 路由族
- [thx02](thx02.md) — THX-02 决策后端
- [hy-simulmt](hy-simulmt.md) — Hy-SimulMT 后端
- [fastframes-l](fastframes-l.md) — FastFrames-L 视频后端
- [gliner2-boundary](gliner2-boundary.md) — GLiNER2 boundary 后端
