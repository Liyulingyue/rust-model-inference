# Gemma 4 用法

Gemma 4 是本仓库唯一同时原生支持**文本 + 视觉 + 音频**的模型架构，通过同一
mmproj 提供视觉和音频两个 projector。代码侧入口是
`src/models/gemma4/app.rs::run_gemma4(Gemma4Request)`。

> 共用前置：构建 `cargo build --release --bin rust-model-inference`。
> KV cache 默认 F16。
> Gemma 4 当前**仅支持 greedy 解码**（`src/app/text.rs:29`），传 `--temp > 0`
> 会被 CLI 拒绝。

## 1. 模型 / mmproj 约定

- 主模型：`models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf`（GGUF `general.architecture = gemma4`）
- mmproj：`models/gemma-4-e2b/mmproj-F16.gguf`（F16 精度；提供视觉 + 音频双 projector）
  - `clip.vision.projector_type = gemma4v`（`src/models/gemma4/vision/config.rs:22`）
  - `clip.audio.projector_type = gemma4a`（`src/models/gemma4/asr/config.rs:20`）
- 12B：`models/gemma-4-12b-it-GGUF/` 中的 Q8_0 主模型与 `mmproj-F16.gguf`
  - `clip.vision.projector_type = gemma4uv`
  - `clip.audio.projector_type = gemma4ua`，将 16 kHz 单声道 PCM16 WAV 每 640
    个采样切成一行，尾行补零，再投影到 3840 维

任一媒体输入都必须**同时传入 mmproj**；文本模式不需要 mmproj。

## 2. 文本

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --prompt "Explain the result." --max-tokens 32 --temp 0
```

## 3. 图像 + 文本

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj models/gemma-4-e2b/mmproj-F16.gguf \
  --image path/to/image.png \
  --prompt "Describe this image." --max-tokens 32 --temp 0
```

## 4. 音频 + 文本

E2B：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj models/gemma-4-e2b/mmproj-F16.gguf \
  --audio path/to/audio.wav \
  --prompt "Transcribe the audio." --max-tokens 32 --temp 0
```

12B（`gemma4ua` 仅接受 16 kHz、单声道、PCM16 WAV）：

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gemma-4-12b-it-GGUF/gemma-4-12b-it-Q8_0.gguf \
  --mmproj models/gemma-4-12b-it-GGUF/mmproj-F16.gguf \
  --audio path/to/audio.wav \
  --prompt "Describe the audio." --max-tokens 32 --temp 0 \
  --kv-cache f32 --threads 1
```

## 5. 图像 + 音频 + 文本

```bash
cargo run --release --bin rust-model-inference -- \
  --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj models/gemma-4-e2b/mmproj-F16.gguf \
  --image path/to/image.png \
  --audio path/to/audio.wav \
  --prompt "Describe the image and audio." --max-tokens 32 --temp 0
```

约束（来自 `gemma4/app.rs::build_turn_rows` + `README.md`）：

- 每轮一种媒体最多一份
- 同时提供时，输入顺序固定为**图像 → 音频 → 提示词**
- 音频必须是 16 kHz PCM16 WAV
- 当前仅支持**一个用户轮次**

## 6. CLI 路由速查

| 输入组合 | CLI 分派 | 入口 |
|---|---|---|
| `--model ... --prompt ...`（无媒体） | `run_gemma4` 文本路径 | `src/models/gemma4/app.rs` |
| `--image` / `--audio` 任一 + `--mmproj` | `run_gemma4` 多模态路径 | 同上 |
| `--audio` 但 `arch != gemma4` | 拒绝 | `Only gemma4 architecture is supported for multimodal audio, got: ...`（`src/app/text/multimodal.rs:1575`） |

## 7. 与 llama.cpp 的对齐

Pinned Oracle：

- E2B 与 12B 文本：`llama.cpp @ 3173a56471c1753650cd806694145ffd6dcace67`
- 12B `gemma4ua` 音频：`llama.cpp @ b96806d96`（x86_64 CPU）

构建 / 测试入口：

- `tools/oracle/gemma4/build_oracle.sh`
- `tests/gemma4_reference.rs`

E2B 媒体门禁覆盖 attention softmax 前的 token IDs，以及
`gemma4.vision.preprocessed` / `gemma4.audio.mel` 的原始 F32 `u32` 位。
12B 文本门禁覆盖逐层 checkpoint、最终 logits 和 3 步 greedy token 的原始位；
`gemma4ua` 另外覆盖 640 采样 RMSNorm 与 3840 维 F16 投影的原始 F32 位。
`--gpu` 可以运行，但当前不提供 GPU 位级对比保证。

### 7.1 F16 GeGLU 的 SIMD 近似算子（已具备，gemma4 未接线）

共享激活层里有一条 SIMD 的 F16 GeGLU：`crate::ops::gelu_ggml_f16_approx_mul_inplace`
（x86_64：AVX2 + F16C；aarch64：NEON）。它保持两次 F16 舍入不变（gate 先过 F16、
激活先落 F16），只把 libm 的 `tanhf` 换成仓库里的 Cephes 式 `tanh_approx`（对
libm 的最大绝对误差 1.8e-7，|x| ≤ 10）。

**gemma4 目前不接这条路径**：它的 pinned Oracle 是逐位对拍，而近似档会带来 ~1e-7
的漂移（pre-softmax logits 可见）。**哪个模型用不用这条算子，由那个模型自己决定**
—— 只做打分、不做逐位对拍的路径通常更适合。

实测（E2B Q8_0，`--temp 0 --max-tokens 128`，精确/近似交替跑抵消机器负载波动）：

| 指标 | 精确档 | 近似档 | 变化 |
|---|---|---|---|
| Prompt（prefill） | 33.1 t/s | 46.2 t/s | +37% |
| Generation（decode） | 14.8 t/s | 16.2 t/s | +12% |

代价：元素级 2.5% 与精确档差 1 个 F16 ULP（集中在激活值可忽略的负尾，最大绝对差
1.9e-6）；token 级 8 条测试提示里 5 条逐字一致、3 条分叉。同一个 1e-7 量级的扰动
（`RMI_SCALAR=1` 只改 `polynomial` 的 FMA 与否）也会让其中 2 条分叉 ⇒ gemma4 的
贪心解码在 1e-7 上本来就不稳。以上数字为 x86_64 实测；aarch64 的 NEON kernel 与
AVX2 版同构，精度由同一组参考值测试在 CI 的 aarch64 QEMU 套件里覆盖，性能暂无
实测（无硬件）。

细节与教训见 [`COMPLETED_NOTES.md` §4.38](../develop/COMPLETED_NOTES.md)。

## 8. 服务端模式

Gemma 4 通过同一 server 入口暴露；`--image` 在 server 启动时固定传入：

```bash
cargo run --release --bin server -- \
  --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj models/gemma-4-e2b/mmproj-F16.gguf \
  --image path/to/image.png \
  --host 0.0.0.0 --port 8080 --threads 4
```

## 9. 已确认的限制 / 边界

| 范围 | 行为 |
|---|---|
| `--temp > 0` | 拒绝（Gemma 4 强制 greedy） |
| `--video` | 拒绝（Gemma 4 不支持视频） |
| 缺 `--mmproj` 但传入 `--image` 或 `--audio` | 推理前拒绝 |
| `--audio` 与非 gemma4 arch | 拒绝（仅 gemma4 支持音频模态） |

## 10. 相关源码索引

- `src/models/gemma4/app.rs` — `run_gemma4` 主入口
- `src/models/gemma4/trunk/` — Gemma 4 LLM trunk
- `src/models/gemma4/vision/` — 视觉 encoder + projector（`gemma4v`）
- `src/models/gemma4/asr/` — 音频 encoder + projector（`gemma4a`）
- `src/models/gemma4/asr/` — 12B encoder-free 音频 projector（`gemma4ua`）
- `src/app/text.rs:29, 765-803` — Gemma 4 CLI 路由
- `tests/gemma4_reference.rs` — pinned llama.cpp 对齐
- `docs/REFERENCE_IMPLEMENTATIONS.md` — Oracle pin 与构建脚本

## 11. JEV 决策评分

`--jev` 是 OpenJEV 风格的 single-forward-pass 决策评分模式。通用协议、
3 种 mode、JSON 输出、已知限制见 [`docs/usage/jev.md`](jev.md)
和 [`docs/usage/qwen3.md` §10](qwen3.md)。

### 11.1 Arch 路由

| Arch | JEV 路径 |
|---|---|
| `gemma4` | `app/jev/single/gemma4.rs::run_jev_decision_gemma4` → `gemma4::Gemma4Session::forward_logits` |

Gemma 4 的 chat template 用 `<turn|>` / `<|turn>` turn marker：

```
{system}

{payload}

<turn|>
<|turn>model
```

### 11.2 示例

```bash
# Gemma 4 E2B — Choice mode（gemma-4-it 是 instruct-tuned，JEV 准确率更高）
rust-model-inference --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --jev --jev-context "用户咨询公司差旅政策" \
  --jev-question "应该归到哪个 FAQ 类别？" \
  --jev-option "退款政策" --jev-option "报销流程" --jev-option "机票预订" \
  --threads 4

# Binary mode
rust-model-inference --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --jev --jev-context "这是关于退款政策的询问" \
  --jev-question "属于高频问题吗？" \
  --jev-option "是" --jev-option "否" --jev-positive A \
  --threads 4

# Score mode
rust-model-inference --model models/gemma-4-e2b/gemma-4-E2B-it-Q8_0.gguf \
  --jev --jev-context "客服对话内容" \
  --jev-question "客户满意度？" \
  --jev-option "非常满意:5" --jev-option "满意:4" --jev-option "一般:3" \
  --jev-option "不满意:2" --jev-option "非常不满意:1" \
  --threads 4
```

> Gemma 4 与 Qwen3 的显著差异：Gemma 4 **不支持** `<|im_start|>` /
> `<|im_end|>`，chat template 是 `<turn|>` / `<|turn>` 系列。JEV 实现
> 在 `run_jev_decision_gemma4` 中用对应格式拼 prompt，无需用户感知。
