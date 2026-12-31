# dots.scribe-mini — 实现笔记

`dots-studio/dots.scribe-mini` 是 `Qwen/Qwen3-ASR-1.7B` 的微调版，做的是
**带说话人分离的转写**：答案不是一段文字，而是一个 JSON 对象——

```json
{"speaker_count":2,"segments":[
  {"speaker":"speaker_0","start_s":0.0,"end_s":3.12,"text":"Good morning. ..."},
  {"speaker":"speaker_1","start_s":3.52,"end_s":7.14,"text":"Yes, I can hear you ..."}]}
```

上游只发布了 BF16 权重（没有 GGUF），所以这一条路线包含**转换器**、
**运行时层**和**一条新的协议**三部分。

---

## 1. 它与仓库里既有的 Qwen3-ASR 是什么关系

dots.scribe-mini **就是**一个 Qwen3-ASR-1.7B：音频塔 + 文本塔，架构与
0.6B 那个同族。仓库里已经有的部分：

| 复用的东西 | 在哪 |
| --- | --- |
| 音频塔（log-Mel → 3×conv2d → Transformer → projector） | `src/models/qwen3/asr/mel_encoder.rs` |
| 文本塔（Qwen3 trunk，M-RoPE 的 `qwen3vl` 架构） | `src/models/qwen3/trunk/` |
| GGUF 的 `clip` / `qwen3a` mmproj 约定 | `docs/develop/QWEN3_ASR.md` |

**没有**复用的部分，就是 dots.scribe 自己的协议（`src/models/dots_scribe/`）：

* `prompt.rs` —— 上游的中文系统提示词与用户提示词（逐字节照抄），以及
  **TM2S 时间标记**；
* `schema.rs` —— 答案的 schema 与它的「修复」规则；
* `runtime.rs` —— 把上面两样接到既有的音频塔与文本塔上。

### 1.1 音频塔的形状是**读出来的**，不是写死的

0.6B 的塔是 `d_model 896 / 18 层 / 14 头 / ffn 3584 / projection 1024`；
1.7B 的塔是 `d_model 1024 / 24 层 / 16 头 / ffn 4096 / projection 2048`。
原来的 `validate_qwen3a_source()` 把这些数字**逐个写死**，所以 1.7B 的
mmproj 根本进不来。现在这些宽度全部从 mmproj 自己的 metadata 读：

```
clip.audio.embedding_length      -> hidden
clip.audio.feed_forward_length   -> ffn
clip.audio.block_count           -> layers
clip.audio.attention.head_count  -> heads
clip.audio.projection_dim        -> projection
```

0.6B 的行为因此**一字未变**（同样的 metadata，同样的数字），而 1.7B 走的是同
一条路径。唯一仍然是常量的是卷积宽度 480 与位置表长度 1500——两个族的成员
都一样，而且 mmproj 的 metadata 里没有对应的键。

### 1.2 位置表**不是参数**

上游的 `SinusoidsPositionEmbedding` 是一个 `persistent=False` 的 buffer，
**不在 checkpoint 里**。它按

```
inv = exp(-log(10000) / (channels // 2 - 1) * arange(channels // 2))
table = cat([sin(t * inv), cos(t * inv)])
```

算出来，再加到卷积输出上。转换器照这个公式算一张 **float32** 的表，写进
`a.position_embd.weight`（llama.cpp 也算同一张表，但它在写盘前把值收窄到
float16，误差 1.2e-4；这里的值是上游自己加到激活上的那些）。

对照实验：仓库里 0.6B 的 mmproj 那张表与公式的最大偏差是 **1.22e-4**
（float16 的舍入），公式本身是对的。

### 1.3 「音频槽」数：塔现在与上游**一样**了

上游的音频槽数是

```
seconds, tail = divmod(frames, 100)
slots = 13 * seconds + (tail + 7) // 8
```

即**最后那一块只算它自己的有效位置**（`_post_cnn_length`：三次 stride-2
向上取整）。仓库的音频塔**原来**是每一块都算满 13 个位置——最后那块多出来的
位置上游用 mask 掉了（上游是把它们从序列里**整个丢掉**，不是加 mask）。

**2026-12-26 起，塔与上游一样了**（见 [`QWEN3_ASR.md`](QWEN3_ASR.md) §4.7）：塔在进 Transformer 之前按
上游的 `_post_cnn_length` 把每块的有效位置**挑出来**，所以位置数就是上游的
那个数（7.17 s 的录音：94 个，不是 104 个）。dots.scribe 这一层的
`AudioEmbeddings::truncated` 于是变成了一次**空操作**（它保留着，因为它是
一道断言：槽数与嵌入数对不上就报错）。0.6B 的 ASR 路线**同样**受益——它的
提示词里的音频 token 数是按嵌入数建的，所以那一处也对上了上游。

---

## 2. TM2S 时间标记

上游每**两秒**在音频槽之间插一个整数的秒数，模型据此摆时间戳：

```
0<|audio_pad|>×13 2<|audio_pad|>×13 4<|audio_pad|>×13 ...
```

标记落在第几个槽，是 `ceil(second * 100 * slots / frames)`。上游用
`Decimal` 除法算这个商（28 位精度），本仓库用**整数**算——两者在
`frames = 1..200000` 上**逐个相同**（已逐个对拍，见
`tools/oracle/dots_scribe/`）。

槽数与标记位置的例子（上游自己的算术）：

| frames | slots | 标记落在第几个字符 |
| --- | --- | --- |
| 100 | 13 | 0 |
| 800 | 104 | 0, 339, 678, 1017 |
| 1000 | 130 | 0, 339, 678, 1017, 1356 |
| 1600 | 208 | 0, 339, …, 2035, 2375 |

---

## 3. 答案的 schema

上游的 `parse_scribe_json` 做两件事：**校验**与**修复**。本仓库的
`schema.rs` 是同一套规则：

* 顶层只能有 `speaker_count` 和 `segments`；
* 每个片段只能有 `speaker` / `start_s` / `end_s` / `text`；
* `speaker` 必须是 `speaker_N`；
* `0 <= start_s < end_s`，时间戳四舍五入到两位；
* `text` 非空；
* 片段按时间排序；
* `speaker_count` 等于不同说话人的个数。

**能修的就修，修不了的丢掉**：围栏（```）、多余的前后缀、乱序的片段、
错的 `speaker_count`——修完置 `strict_json_ok = false`。时间戳的舍入用
**十进制格式化**而不是 `f64::round`，因为 Python 的 `round` 是「四舍六入
五成双」。

---

## 4. 已知缺口

上游在**解码**上有两件约束，现在**两件都补上了**：

1. **XGrammar 的 JSON 约束**（`mini_decoding.py`）：上游把 schema 编译成
   XGrammar 语法并用它遮蔽 logits。引擎这一侧把它做成**字节级 DFA**
   （`grammar.rs`）——**已移植**，这一路默认开着（§4.4）。
2. **防复读**（同一文件里的 `TextGuard`）：一个 logits processor，压低
   `text` 值里重复后缀的下一次出现概率，以及「第三个一模一样的片段」
   的下一个 token——**已移植**，这一路默认开着（§4.3）。

对拍（`tools/oracle/dots_scribe/`）是**两侧都关着**这两条跑的（参考脚本里也是），
所以对拍比的是模型的行为，而不是两个解码器的差别。引擎这一侧现在两条都开着，
答案**一定**是合法 JSON（`strict_json_ok` 只会是 `true`）。

### 4.1 对拍时上游那条路径本身是**坏的**——原因查到了

对拍用的参考脚本跑的是 Transformers 5.22 自带的 Qwen3-ASR 类（上游自己的
`qwen-asr` 包钉死 transformers 4.57，在 5.22 上**跑不起来**）。而 5.22 的
**rope 工具没有实现 interleaved M-RoPE**——checkpoint 的 text config 要的
是 `interleaved = true` / `mrope_interleaved = true`，仓库的主干实现了
（`rope_mrope_interleaved`），Transformers 的 `modeling_rope_utils.py`
只认 `mrope_section`，那两个标志只出现在配置类的「rope 校验时忽略」名单里
⇒ **参考侧的位置是错的** ⇒ 它读 TM2S 标记的时间基准是错的 ⇒ 时间戳一路
漂到录音之外（7.17 秒的录音，它报到 49 秒），随后答案开始复读。

⇒ 所以对拍只能比**文字**（比得上：两边的词一模一样），比不了时间戳与分段；
引擎那一侧的时间戳是**准的**（0.00-3.12 与 3.52-7.14，正好是那两个 TTS
片段）。逐条的数字在 `tools/oracle/dots_scribe/validation.md`。

### 4.2 设备路径的一个限制（已还）：arena 装不下很长的输出预算

设备的常驻解码器曾把**整个 KV 缓存放进一个 arena**，arena 随容量（提示词 +
输出预算）增长，而 arena 必须 ≤ 卡的 `maxStorageBufferRange` ⇒ **输出预算
在设备上是硬上限**。

2026-12-26 之前这个上限是 ≈ 17 600 token（RTX 3060 Ti），**默认预算 22 000
装不下**——根因是 arena 里的 KV 缓存不管会话的格式一律按 F32 分配，而 CLI 的
默认格式本来就是 F16（那 2 倍的字节什么都没买到）。按 KV 自己的格式分配
之后，上限是 **≈ 35 000 token**，默认预算装得下（见 §5.1）。

2026-12-27 又还了第二半：**F16 那一档的 KV 缓存按层挪出 arena**（每层一个
buffer，布局与 arena 里那份一模一样），arena 于是只剩注意力的分数与激活，
**不再随容量增长** ⇒ **输出预算在设备上不再是硬上限**，剩下的上限是**显存**
（`--max-tokens` 60 000 通，70 000 报 `Out of GPU memory`）。`--kv-cache f32`
那一档仍在 arena 里，上限没变（≈ 17 600）。这一条的教训记在
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §3.27。

### 4.3 防复读：上游的 `TextGuard`，已移植（默认开着）

上游的 `TextGuard`（`dots_scribe/mini_decoding.py`）是贪心解码**每一步**都跑
的 logits processor。它只看解码器**已经选出的** token（提示词不算答案），认出
答案在 JSON 里的位置，然后把「会让复读继续下去」的那个 token 的 logit **减**
25 或 50——是减，不是遮蔽，领先得足够多的 token 照样赢。两条规则：

* **`text` 值卡住了**（`loop_penalties`）。值从 `"text":"` 之后那个 token 算起，
  到第一个没被转义的 `"` 为止；只看这个值**最近 48 个** token。
  * 最近 32 个 token 里出现 ≥ 12 次的 token 罚 25（只看最后 3 个 token 里
    出现过的那些）；
  * 长度为 p 的后缀在末尾重复 4 次（p = 1）或 3 次（2 ≤ p ≤ 16）⇒ 罚这个
    模式的**下一个** token 50。
* **第三个一模一样的片段**。片段从 `speaker` 键算起。前两个片段逐 token 相同、
  等长；正在写的第三个至少写了 10 个 token、还比第二个短、并且与第二个逐
  token 相同 ⇒ 罚「第二个片段在这个位置的下一个 token」50。写到和第二个一样
  长就不再罚。

JSON 里每个片段都会出现的东西（引号、逗号、时间戳）不受循环规则的影响：它
只在 `text` 值**里面**生效。

实现是 `src/models/dots_scribe/guard.rs`（逐条移植），接在共享解码循环的一个
**可选** logits 钩子上（`Qwen3Session::generate_with_asr_trace_and_processor`；
其它调用方全传 `None`，数字不变）。dots.scribe 这一路默认开着，
`--no-text-guard` 关掉（HTTP 服务同一个启动参数）。`RMI_DOTS_SCRIBE_GUARD_LOG`
指向一个文件时，每次触发记一行：步数、不加 guard 时贪心会选的 token、加了之后
选的 token、被罚的 token、罚值。

**实测**（CPU，BF16，逐条数字在 `tools/oracle/dots_scribe/validation.md`）：

| 输入 | guard 关 | guard 开 |
| --- | --- | --- |
| 三段正常录音（speaker_a / speaker_b / meeting）、60 秒会议（10 个片段） | 合法答案 | **逐字节相同**，一次没触发 |
| 静音、白噪声、扫频、合成音乐（30–40 秒） | 一句「嗯。」 | 逐字节相同，一次没触发 |
| 40 遍「buffalo」的口吃录音（19.96 秒） | **停不下来**：3000 token 预算跑满，553 秒，答案没闭合（`strict_json=false`，0 个片段） | **47 秒**出一份合法转写；触发 16 次，其中 6 次改掉了贪心原本的选择 |

设备路径（`--compute vulkan`，RTX 3060 Ti）上，`meeting` 与口吃录音这两段的
答案和 guard 日志都与 CPU **逐字节相同**（guard 作用在采样器看到的 logits 上，
而设备的 logits 就是主机的）。

「口吃」那一行是代价的另一面：音频里真的在重复时，guard 会**提前收尾**——40 遍
buffalo 的转写只留了 25 遍（每隔几个换成一个句号）。这是上游的设计取舍，
引擎与它一致。

### 4.4 JSON 语法约束：上游的 XGrammar 语法，做成字节级 DFA

上游把答案的 schema 编译成 XGrammar 语法（`compile_json_schema(schema,
any_whitespace=False, separators=(",", ":"))`），每一步用它遮蔽 logits。引擎
这一侧不做通用语法引擎，只做**这一份 schema**——但做的是同一件事：

`src/models/dots_scribe/grammar.rs` 把那份 schema 写成一个**字节级**的自动机
（Thompson 构造 ⇒ NFA ⇒ 子集构造 ⇒ DFA），然后：

* 每一步查一张转移表（状态 × 字节 ⇒ 状态），得到当前状态**允许的 token 掩码**；
* 掩码**按状态缓存**——一份答案走过的状态只有二十几个，每个状态扫一遍词表
  （15 万个 token）只做一次：**1.6 ms**；缓存命中 **0.015 ms**；
* 建自动机与读每个 token 的字节：**39 ms**（每次转写一次）。

实测的代价：**0**（同一段录音，开着语法与关掉语法都是 41 秒）。

**语义**（上游 `xgrammar==0.1.33` 的实测，`tools/oracle/dots_scribe/validation.md`
逐条记着）：一个紧凑的对象，键的顺序就是 schema 的顺序，没有别的键，没有空白；
`speaker_count` 是 `0` 或 `-?[1-9][0-9]*`（`-0`、前导零都拒）；`start_s` /
`end_s` 是标准 JSON 数字；`speaker` 是 `speaker_` 加一两位数字（无前导零）；
`text` 是 JSON 字符串，**按字节**看——ASCII 从空格到 DEL（不含 `"` 与 `\`）、
一个 UTF-8 形状的字符（首字节 `C0`..`F7`，后续字节 `80`..`BF`；不过长编码、
不排代理区）、或者一个转义（`" \ / b f n r t`，`u` 加四个十六进制位）。token
的文本里如果有 NUL，**在 NUL 处截断**（上游也这么截）。

**上游的工具当对照**：上游钉的是 `xgrammar==0.1.33`，它在 Windows 上有轮子，
装进 `models/.venv` 就能用（`tools/oracle/dots_scribe/requirements.txt`）。于是
期望值不用另写第二份实现——直接问上游：

* 521 条整串，逐字节对（上游接受前几个字节、整串是不是完整答案）；
* 193 条**合成**用例：真实词表里没有的 token（半个多字节字符、过长编码、含
  NUL 的 token、转义后的各种字节），问上游允不允许；
* 125 次随机游走、7 859 步，每一步上游的掩码与引擎的**逐位相同**（掩码的
  SHA-256）。

引擎的掩码与上游的逐位相同 ⇒ 两条约束的语义是同一套，不只是「差不多」。

其余的缺口见 `docs/develop/TODO.md`。

---

## 5. 用法

```sh
# 转换（BF16 保真；q8_0 省一半）
python -m tools.converter.dots_scribe.convert_dots_scribe models/dots.scribe-mini --quant bf16
python -m tools.converter.dots_scribe.convert_dots_scribe models/dots.scribe-mini --quant q8_0

# CLI
rust-model-inference \
  --model models/dots.scribe-mini/gguf/dots.scribe-mini-BF16.gguf \
  --mmproj models/dots.scribe-mini/gguf/dots.scribe-mini-mmproj-BF16.gguf \
  --audio meeting.wav --threads 8

# HTTP
rust-model-inference --serve --model ...gguf --mmproj ...mmproj.gguf
curl -F file=@meeting.wav http://127.0.0.1:8080/v1/audio/transcriptions

# 防复读 guard 默认开着（§4.3），JSON 语法约束也默认开着（§4.4）；
# --no-text-guard / --no-json-grammar 让贪心解码裸跑，--serve 也认；
# --max-tokens N 是输出预算
```

CLI 在 stdout 打印那个 JSON 对象；HTTP 的 `text` 字段里装的是**同一个
JSON 对象的字符串**（OpenAI 的转写接口只有一个 `text` 字段，而这一路
的答案不是纯文本）。

**Q8_0 那一档量过了**（2026-12-26，三段录音，空载，RTX 3060 Ti）：文本塔
4.07 GB → **2.17 GB**，音频塔 642 MB → **356 MB**；主机的答案与 BF16 档
**逐字节相同**，设备上的答案与主机**逐字节相同**（音频塔也走设备）；CPU 上
反而**更快**（7.17 s 的录音 15.8 s，BF16 是 25.2 s）。音频嵌入与 BF16 档差
**1.5%**（相对 L2）——那是量化本身（权重就是另一串数），文字、说话人与
时间戳在这三段上没变。逐条的数字在 `tools/oracle/dots_scribe/validation.md`。

### 5.1 设备路径

**文本塔**走仓库既有的 `qwen3vl` 设备会话（0.6B 那族用的同一个）。

**音频塔**也有一半在设备上：**Transformer 与 projector** 走设备
（`src/models/qwen3/asr/device.rs`），**卷积栈**仍在 CPU 上——三次
stride-2 卷积的输入只有 128 条 mel，输出每个 token 一行 7 680 个数，
搬上设备反而比留在 CPU 慢（卷积占整座塔的 0.5 s，Transformer 占 3.9 s）。

实测（RTX 3060 Ti，104 个 token 的窗口）：

| | CPU | 设备 |
| --- | --- | --- |
| 卷积栈 | 0.49 s | 0.49 s（CPU） |
| Transformer + projector | **3.86 s** | **0.31 s**（12×） |
| 音频嵌入与对方的相对 L2 | — | **7.8e-7**（最大绝对偏差 7.8e-8） |
| 端到端的答案 | — | **逐字相同** |

三处算子用的是**逐字转写主机算法**的那一份：

| 算子 | 转写 | 差在哪 |
| --- | --- | --- |
| LayerNorm | `layer_norm_exact.comp` | 主机是 f64 累加再舍入到 f32、逆标准差是 `1.0 / (var + eps).sqrt()`，快的那一份用 f32 树形归约加 `inversesqrt`（差约 1e-6 相对误差） |
| GELU | `bias_gelu_exact.comp` | 主机的 `gelu_erf_exact` 是 f64 的 23 项 Chebyshev 多项式（libc 的 `erff` **平台相关**：Windows 的 UCRT 与 Linux 的 glibc 有 60% 的输入差 1–4 ULP） |
| attention | `attention_exact.comp` + `exp_exact.glsl` | 设备原本走 **online softmax**，主机是物化后 softmax（差 2e-7~5e-7）。现在分数的点积用 `dot_f32_reference_order`（**唯一**的归约顺序，每种架构同一串 bit），softmax 用平台无关的 `exp_exact`（f64 里算、一次舍入到 f32） |

三份逐字转写都需要 `shaderFloat64`。**没有它的设备**：浮点权重退回快的那一份
（差约 1e-6，门过得去，行为与改动前一样）；而 **Q8_0 的塔留在主机上**——它的
int8 字节正是 attention 的 softmax 决定的，online softmax 与物化 softmax 那点
差就够翻一个字节，所以那条路没有契约，设备会话建不起来。

设备那侧剩下的算术顺序与 CPU 不同（**权重本身**的归约顺序：F16/BF16 的乘积
在 f32 里不精确），所以两边**不逐位相同**，但差的是舍入的量级：音频嵌入相对
L2 **7.8e-7**，答案逐字相同。门在
`src/models/qwen3/asr/device_tests.rs`（相对 L2 ≤ 1e-5）。

设备的算子有五个是这条路线**新写**的（`shaders/glsl/`）：

| shader | 做什么 |
| --- | --- |
| `layer_norm_exact.comp` | 逐行 LayerNorm，**逐字转写主机算法**（f64 累加、主机的组序、`1.0 / sqrt`）；需 `shaderFloat64` |
| `layer_norm.comp` | 快的那个 LayerNorm（f32 树形归约 + `inversesqrt`），没有 f64 的设备用 |
| `add_bias.comp` | 把一个 bias 加到区域的每一行（投影核不带 bias） |
| `bias_gelu.comp` | 上游的 `erf` GELU（仓库里已有，这条路线复用） |
| `bias_gelu_exact.comp` | 主机 GELU 的逐字转写（`gelu_erf_exact`，f64 的 Chebyshev 多项式） |
| `attention_exact.comp` + `exp_exact.glsl` | 主机注意力的逐字转写（物化 softmax、唯一归约顺序、平台无关的 `exp`）；需 `shaderFloat64` |

权重**原样**上设备：GGUF 的投影是行主序 `[n_out][n_in]`，而共享的 matmul
kernel 读的就是这个布局 ⇒ 主机上不用重排（省掉 600 MB 的转置）。

**0.6B 那族（Q8_0 的 mmproj）现在也走设备了**。Q8_0 的激活量化是**混沌敏感**
的——int8 只有 8 位有效位，一个值动一个 ULP 就可能跨过取整边界、换个字节；
换个字节，那一行就动约 2e-4，下一层再放大一轮。在上面那三份转写补齐之前，
第 5 层翻了一个字节，整座塔的嵌入就差 **3.7%**（转写文本仍然逐字相同，但嵌入
已经不是同一个模型了）⇒ 那时 Q8_0 的塔只能留在 CPU 上。补齐之后，两边的激活
量化出**同样的 int8 字节**，后面的事就都是精确的：int8 乘 int8 的乘积与它们
的和在 f32 里是精确的，设备的分块归约顺序看不出来 ⇒ 两边的嵌入**逐位相同**
（相对 L2 = **0**）。**转写文本也逐字相同**（CPU 与设备各跑一遍，逐字比对）。

设备上有一个**容量上限**：常驻解码器把**整个 KV 缓存放在同一个 arena**
里，arena 随**容量**（提示词 + 输出预算）增长，而 arena 必须 ≤ 卡的
`maxStorageBufferRange`（RTX 3060 Ti 上是 4 294 967 295 B）。

**arena 里的 KV 缓存按 KV 自己的格式分配**（2026-12-26 起；教训见
[`COMPLETED_NOTES.md`](COMPLETED_NOTES.md) §3.27）。CLI 的
默认 KV 格式是 F16，所以默认那一档每个 token 只花 F16 的钱：

| `--kv-cache` | arena 每 token 的开销 | 装得下的输出预算 |
| --- | --- | --- |
| `f16`（默认） | ≈ 118 KB（28 层 × 1024 元素 × 2 B × 2，加注意力分数） | **≈ 35 000 token**（提示词 675） |
| `f32` | ≈ 233 KB（28 层 × 1024 元素 × 4 B × 2） | ≈ 17 600 token |

实测的边界（默认那一档，`--compute vulkan`）：`--max-tokens` 22 000（默认）/
30 000 / 33 000 / 35 000 **通**，35 500 **不通**（`Vulkan arena exceeds
max_storageBufferRange`）。⇒ 默认预算在这张卡上**装得下**，不用再调
`--max-tokens`；超过上限时 `--compute vulkan` 直接报错（错误里写明 token 数与
该动的旋钮），`--compute auto` 则退回 CPU——**三种情况的答案逐字相同**。

F16 那一档设备与主机算的是同一串数：缓存里存的就是主机那个 F16 的值，而
attention 的 kernel 以前对 F32 的缓存做 `round_f16_rte`，现在直接从打包的
F16 里取——**F16 再舍到 F16 是恒等**。`--kv-cache f32` 那一档要的是「设备与
CPU 的 F32 缓存逐位一致」，所以它的 arena 没动。

**KV 缓存挪出 arena**（2026-12-27 起，§3.27 的第二半）。F16 那一档的 KV 缓
存按**层**分到 arena 之外的 buffer 里（每层一个：先该层的 key，再该层的 value，
布局与 arena 里那份一模一样），arena 于是只剩**注意力的分数**与激活——**不再随
容量增长**。三个 kernel 各有一个外部版（`kv_write_external.comp`、
`attention_scores_external.comp`、`attention_values_external.comp`），原来的三个
改成共用一份 body，arena 那条路的 **SPIR-V 一个字节都没变**。

于是输出预算在设备上**不再是硬上限**（同一张卡，dots.scribe-mini 的 BF16，
`--compute vulkan`）：

| `--max-tokens` | 挪之前 | 挪之后 |
| --- | --- | --- |
| 35 000 | ✓ | ✓ |
| **35 500** | ✗（arena 超了） | **✓** |
| 40 000 / 50 000 / 60 000 | ✗ | ✓ |
| 70 000 / 81 245（模型的上下文上限） | ✗ | ✗（**Out of GPU memory**） |

⇒ 剩下的上限是**显存**（外加模型自己的上下文 81 920），不再是 arena。每一档的
答案都与 CPU **逐字相同**。逐位相同的证据是一个设备上的对拍：同一串 key/value 分
别写进 arena 的缓存与外部的缓存，两条路的注意力输出与主机读回的 delta **逐位相
同**。`--kv-cache f32` 那一档**仍在 arena 里**（它有自己的一套 kernel），所以那一
档的上限还是 ≈ 17 600 token。

---

## 6. 复现与证据

`tools/oracle/dots_scribe/README.md`（怎么跑）与
`tools/oracle/dots_scribe/validation.md`（跑了什么、结果是什么、哪些没跑）。
