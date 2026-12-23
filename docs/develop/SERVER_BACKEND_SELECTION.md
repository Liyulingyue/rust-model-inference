# Server backend 选择：flag 驱动 vs 元数据探测

一个 `rust-model-server` 进程 = 一个 `Backend` 变体，启动时定死。选择发生在
`src/app/server/mod.rs::build_backend()`，实际顺序（以源码为准）：

```rust
fn build_backend(options: &CliOptions) -> Result<Arc<Backend>, String> {
    if arch == "thx02"             { return ... Backend::Decision ...; }
    if options.tts                  { return Ok(Arc::new(Backend::Tts(build_tts(options)?))); }
    if options.audio.is_some()      { return Ok(Arc::new(Backend::Asr(build_asr(options)?))); }
    if options.embedding            { ... Backend::Embedding ... }
    if is_rerank_gguf(&options.model) { ... Backend::Rerank ... }   // ← 唯一的元数据探测
    if options.clm_head.is_some()   { return ... Backend::Clm ... }
    if options.gliner2_decide       { return ... Backend::Gliner2 ... }
    Ok(Arc::new(Backend::Text(build_text(options)?)))                // 兜底
}
```

`Backend` 决定两件事：**能加载哪些权重**，以及**挂哪些路由**。所以选错不是
"功能少一点"，而是启动就用错误的方式开文件、或者把请求路由到一个不可能成功的
handler。

## 选择依据只有两个来源

| 来源 | 含义 | 适用条件 |
|---|---|---|
| **flag** | 判别信息在命令行上 | 命令行能唯一确定后端 |
| **元数据探测** | 判别信息只在 GGUF 里 | **同一个 `general.architecture` 对应两种语义不同的模型**，命令行分不出 |

## 各后端用的是哪种，以及为什么

| 后端 | 依据 | 理由 |
|---|---|---|
| `Text` | 兜底 | 生成模型的默认形态 |
| `Embedding` | `--embedding` | 判别信息在 flag：同一个 qwen3 GGUF 既能当聊天模型也能当 embedding |
| `Asr` | `--mmproj`（+ arch） | 同上，投影仪是第二个文件，命令行携带语义 |
| `Tts` | `--tts` | 同上 |
| `Clm` | `--clm-head` | **头在第二个 GGUF 里**，`--model` 只是个普通 qwen3，判别信息不可能来自权重 |
| `Rerank` | **元数据探测** `is_rerank_gguf()` | reranker 和普通 qwen3 聊天的 `general.architecture` **都是 `"qwen3"`**，命令行无从区分 |
| `Gliner2` | `--gliner2-decide` | arch 是 `gliner2`，`--model` 本身就唯一；用 flag 是为了和 CLM 对齐、避免再造一个探测函数 |
| `Gliner2Boundary` | `--gliner2-boundary` | 同上，**且** `gliner2.variant = "boundary"`；flag 选模式，权重确认变体 |
| `Timestral` | **元数据探测** `is_timestral_gguf()` | arch 是 `timestral`，`--model` 本身就唯一。预测模式与聊天模式的请求体完全不同，命令行无从区分，所以按 arch 探测 |
| `Decision` | 显式 `general.architecture=thx02` | THX-02 自带决策 head 和视觉组件，必须进入 joint decision pipeline；启动时拒绝生成和其它任务 flags，不能落入 causal text backend |

### 为什么 rerank 必须探测而 gliner2 不必

这是唯一一处不对称，值得写清楚，因为看起来像疏漏：

```rust
// is_rerank_gguf：三个条件同时成立
arch != "qwen3"                          → false   // 且 chat 模型也过这关
loader.metadata("qwen3.pooling_type") != 4 → false // 4 = llama.cpp 的 rank pooling
!loader.tensor_info("cls.output.weight")   → false // 真正打分的分类头
```

rerank 的困境是**同一个 arch 名下有两种模型**。GLiNER 的 GGUF 里
`general.architecture = gliner2`，和任何其他 arch 都不冲突，`--model` 一次性说清，
所以不需要第二个机制。

## 探测函数自身的要求

`is_rerank_gguf` 是仓库里唯一的探测实现，它立下的规矩：

1. **只读 metadata 和 tensor 目录，不加载权重。** `GGUFLoader::from_file` 在函数
   结束时 drop，文件句柄随即关闭。它排在完整 `build_text` 之前，早退能避免白加载
   几个 GB。
2. **读失败返回 `false`**，不是 panic。文件打不开应该由后续真正的加载给出有意义的
   报错，而不是在探测阶段吐一个无关的错误。
3. **多重条件互相印证。** `pooling_type` 是 llama.cpp 侧的约定，`cls.output.weight`
   是权重侧的事实；只有一方可能是转换器的疏漏，两边都在才下结论。

## 已知隐患（已修）：探测排在 flag 之前

```rust
if is_rerank_gguf(&options.model) { ... }   // 先跑
if options.clm_head.is_some() { ... }       // 后跑
```

顺序难倒置（探测必须早于 `build_text`，否则白加载几个 GB），所以探测命中时
**显式报错**而不是让 flag 被静默丢掉：

| 同时给的 flag | 行为 |
|---|---|
| `--clm-head h.gguf` | 400：`--clm-head` 选 CLM，但 model 是 reranker，`h.gguf` 会被丢 |
| `--gliner2-decide` | 400：同上，且 GLiNER2 需要 DeBERTa GGUF 而非 Qwen3 reranker |
| `--gliner2-boundary` | 400：同上，且 boundary 变体必须是 boundary-variant DeBERTa |
| `--mmproj m.gguf` | 400：`--mmproj` 意味多模态聊天，reranker 上它会被丢 |
| 无其它 backend flag | 正常进 Rerank（探测的本职） |

`--tts` / `--audio` / `--embedding` 排在探测**之前**且各自提前 return，所以它们
天然优先，不存在"丢掉"的问题——用户显式选了那个后端。

## GLiNER2 boundary 后端：flag 选模式，权重定变体

`--gliner2-decide` 和 `--gliner2-boundary` 指向**同一个 arch**，权重里靠
`gliner2.variant` 区分（`classification` vs `boundary`）。所以：

- flag 决定**跑哪个 head**，因此决定挂哪条路由；
- `is_boundary_gguf()` 确认**权重确实是 boundary 变体**，启动时校验一次；
- 两者不匹配时报错而不是回退。`--gliner2-decide` 吃到 boundary GGUF 时，
  分类头根本不存在，回退会得到"加载成功、输出全空"的静默错误。

模型不缓存：mapping 留在后端里，**每个请求**从 `&dyn TensorSource` 现建一个
`BoundaryModel`（零拷贝视图 + 一次 settings 解析），和 Decide 后端每请求重建
tokenizer 的做法一致，因此不需要 `'static` 泄漏。

### 为什么 boundary 不挂在 `/v1/jev/score` 上

`JevResult` 装不下 span：它只有 per-question 的分类概率，没有 word offset、没有
重叠消解后的顺序、也没有多组 classification。所以 boundary 走自己的
`POST /v1/jev/boundary`，body 直接吃 **reference 自己的 schema 形状**
（`{"entities": [...], "entity_descriptions": {...}, "classifications": [...]}`）。

刻意**不**把 `/v1/jev/score` alias 到它：JEV 形状的 body 在那里会因为缺 `schema`
字段而报反序列化错误，读起来像"请求写错了"，而不是"这个 server 不提供这个路由"。
404 才是诚实的答案。

## 新增后端时的决策树

按顺序问自己：

1. **`--model` 的 arch 能唯一确定这个后端吗？** 不能（同 arch 多语义）→ 写探测
   函数，规矩见上一节。能 → 继续。
2. **判别信息是否只有在第二个文件里？** 是（像 CLM 的头、ASR 的 mmproj）→ 用 flag。
3. **否则用 flag。** 别为了"和某个后端对称"去改既有后端的驱动方式——rerank 的
   全 flag 化是 breaking change（`rust-model-server --model Qwen3-Reranker.gguf`
   今天不写 flag 就能跑），和任何新后端都是独立决策。

## 路由约束

后端定了，路由就是一张白名单表。当前：

| 路由 | Text | Embedding | Asr | Tts | Rerank | Clm | Gliner2 | Timestral |
|---|---|---|---|---|---|---|---|---|
| `/v1/chat/completions` 等 | ✓ | | | | | | | |
| `/v1/embeddings` | | ✓ | | | | | | |
| `/v1/audio/*` | | | ✓ | | | | | |
| `/v1/audio/speech` | | | | ✓ | | | | |
| `/v1/rerank` | | | | | ✓ | | | |
| `/v1/jev/score` | ✓ | | | | | ✓ | ✓ | |
| `/v1/jev/grouped` | ✓ | | | | | | | |
| `/v1/jev/image*` | ✓（需 `--mmproj`） | | | | | | | |
| `/v1/forecast` | | | | | | | | ✓ |

未列出的路由由 axum 直接 404。**这是模型能力边界，不是接口缺功能**——例如
`/v1/jev/grouped` 对 Clm/Gliner2 返回 404，因为 per-group softmax 在 cosine 打分
和"每头独立归一化"里没有对应物。

## Hy-SimulMT bundled speech backend

`--serve --audio sample.wav --model Hy-SimulMT-*.gguf` 先探测
`general.architecture=hy_v3`，进入独立 `HySimulMt` 后端；未命中才继续
Audio8/Qwen ASR 的既有选择。内置音频塔，因此拒绝额外 `--mmproj`。

它挂载 `/v1/audio/transcriptions` 和 `/v1/audio/transcriptions_json`，
不提供聊天、JEV 或 TTS 路由。
转写请求复用一个模型线程池，因此整个推理持有同一个 generation permit；
并发转写返回 429，客户端取消也会等 blocking worker 结束才释放许可。
用法和精度范围见 [Hy-SimulMT](../usage/hy-simulmt.md)。

## THX-02 decision backend

`general.architecture=thx02` 先于其它 backend 分支选择 `Decision`，并验证
CLI flags 与实际任务一致。`--decision-thinker` 只用于同一 revision 的 merged
thinker checkpoint；缺失或不匹配组件由模型构造器拒绝。原有模型的 flag 优先级
不变。`--decision-request` 是 CLI 文件/stdin 输入，服务器通过请求体接收输入，
因此服务器拒绝该 flag。

该 backend 只挂载 `/v1/decide`、`/v1/decide/batch`，以及适用的
`/v1/jev/score`、`/v1/jev/grouped`、`/v1/jev/image`、`/v1/jev/image_grouped`。
JEV 把既有 typed question/options 映射到同一个 `models::thx02::Engine`，
不经过 causal generation；全部问题/readout 在一次 native 请求内联合编码。
HTTP 图片先经过既有解码和远程访问校验，再以 data URL 交给模型；本地文件
只允许 CLI 访问。用法及验证范围见 [THX-02](../usage/thx02.md)。

## Motubrain2.0-Base world-action backend

`general.architecture=motubrain2`（GGUF）或原生 Base 目录（`config.json` 同时带
`video_dim`/`action_dim`/`video_rope`/`bridge_start`）选择 `WorldAction`。判别
信息全在模型里，不需要 flag；`--world-action-components <manifest.json>` 只是
可选的原生观测组件清单。该判定在 `run_server()` 的文本兜底之前完成，两个服务端
入口（`rust-model-server` 与 `--serve`）走同一条路径。

服务端只接受该模型自己的 flag（`--model`/`--threads`/`--compute`/`--gpu`/
`--world-action-components`），所以 `--max-tokens` 之类的生成 flag 在启动时就被
拒绝，而不是被静默丢掉；`--world-action-request` 是 CLI 输入文件，服务器改用
请求体，因此同样被拒绝。

该 backend 只挂载 `POST /v1/world/actions`：请求体上限 384 MiB（与 CLI 请求文件
同上限），上传停滞 120 秒返回 408，并发请求返回 429，格式错误与超出设备
attention 容量返回 400，content type 不支持返回 415，body 超限返回 413。同一
进程一次只跑一个 world-action 请求。推理在 `src/models/motubrain2/` 内闭环，
路由层只做请求校验与分发。用法与验证范围见 [MOTUBRAIN2](MOTUBRAIN2.md)。

## FastFrames-L video backend

`general.architecture=fastframes_l`（显式 arch，附带 contract/tokenizer 哈希
校验）在 `build_backend()` 的 pjit/diffusion 探测之前选择 `Video`。CLI 侧的
`--prompt/--out/--noise/--overwrite` 是输入接口而非服务器参数，服务端启动时
用同一套 `options(&cli, server=true)` 校验并拒绝它们；几何与 seed 由请求体
提供。`--model` 是单 GGUF 包（umT5 + DiT + KV refiner + pixel decoder），
判别信息全在权重里，不需要 flag。

该 backend 只挂载 `/v1/videos/generations`，返回 `video/mp4`；同一进程一次
只跑一个生成任务（忙时 429），客户端断开后计算结束前仍占用任务槽。推理在
`models/diffusion/fastframes_l/` 内闭环，路由层只做请求校验与编码。验证范围
（54 transport、F16/量化失败保留）见
[FASTFRAMES_L](../usage/fastframes-l.md) 与
[oracle 记录](../../tools/oracle/fastframes_l/validation.md)。

