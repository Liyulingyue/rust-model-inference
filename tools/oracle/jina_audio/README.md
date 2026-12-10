# Jina v5 Omni Small Retrieval audio 对照

固定 llama.cpp `b96806d96061049a5b574269b049bf6241d63d46`，在独立副本中应用本目录的三个
patch。参考仓库保持原样。

- `mtmd-audio-projection.patch` — 把每个音频 chunk 的投影写进一个文件（追加模式）。
- `mtmd-audio-mel-dump.patch` — 把 mel 前端的中间量（原始 log-mel、归一化后的 mel、
  hann 窗、滤波器组、输入 PCM）写成二进制。
- `mtmd-graph-dump.patch` — 把音频图里命名过的张量（`after_conv1d` / `Qcur` /
  `kqv_out` / `attn_out` / `layer_out` / `projected` …）写成二进制。

后两个 patch 是**诊断用**的插桩：对拍必须能 dump 中间量，否则只能猜分歧在哪。
dump 格式统一为 `int64 rows, int64 cols, 然后 rows*cols 个 float32`（图 dump 多一个
`int32 ggml_type` 头）。

## 这个对照是什么、不是什么

**不是逐位对拍。** 仓库的音频塔**故意不与 llama.cpp 逐位一致**：mel 的 FFT 保留融合
乘加、层归一化的方差在 f64 里归约、F16 投影保留 f32 激活。两边读同一份 F16 mmproj，
所以差别只是几个算子的舍入顺序。

**是误差预算 + 诊断。** 判据是
`jina_audio_projection_stays_within_the_llama_cpp_error_budget`：投影的相对 L2 与余弦
落在预算内（见下）。逐层的 dump 用来定位分歧从哪一段开始。

为什么不对齐：实测那份对齐的行为收益是 0（余弦 0.9999987），而对齐要付 mel 里少一次
FMA 融合（0.0007% 的音频塔）加上一个更不准的方差归约。完整的账在
[`docs/develop/GGML_PARITY_BOUNDARY.md`](../../docs/develop/GGML_PARITY_BOUNDARY.md)
的「一条对齐的代价账」。

## 结果（2026-12-10，Intel Core Ultra 5 125H / Linux x86-64）

0.2 s 440 Hz WAV（Jina v5 Omni small retrieval）：

| 指标 | 值 | 判据 |
|---|---|---|
| 投影的相对 L2 | **1.6e-3** | ≤ 5e-3 |
| 投影的余弦 | **0.9999987** | ≥ 0.9999 |
| 最大的绝对差 | 1.93e-1（尺度 42.5） | — |
| 逐位相同的值 | 48 / 768,000 | — |
| **最终 embedding（1024 维，e2e）的余弦** | **0.999943** | — |
| **最终 embedding 的相对 L2** | **1.07e-2** | — |

e2e 那一行是跑完整管线（`--embedding --audio`）比出来的：拿**对齐版**当 llama.cpp 一侧
（它的 soft token 与 llama.cpp 逐位相同），拿仓库自己的算术当另一侧。LLM 把 soft token
的 1.6e-3 放大了约 7 倍到 1.07e-2，但余弦 0.99994 在检索里仍然是同一个向量。

**对照「真的裂变」**：修 mel 预处理器之前（尾块用「复制最后一帧」而不是静音）的同一条
管线，余弦是 **0.511**。0.99994 与 0.511 之间的差距，就是「与参考对齐」与「与参考对
错了」之间的差距。

**这一轮修掉的东西只有一处，而且是行为修复不是对齐**：mel 取帧用错了预处理器。仓库
用的是 Qwen3-Omni（`qwen3a`）那套：两端各反射 `n_fft/2`、帧数 = `N/160+1`、**每个
30 s 块各自归一化**、尾块用「复制最后一帧」补满。llama.cpp 对 `qwen2.5o` 投影走的是
**Whisper 预处理器**：起点反射 `n_fft/2`、尾部补 **30 s 静音**、帧数 =
`(N+480000)/160+1`、**整段录音一起归一化**、按 3000 帧切块。

⇒ 0.2 s 音频的尾 2979 帧在仓库侧原本是「最后一帧的复制」，在 llama.cpp 侧是静音衰减
⇒ 投影 5.53 vs 2.46，相关只有 0.46。修成 Whisper 预处理器之后，两边只差几个算子的
舍入顺序（相对 L2 1.6e-3，余弦 0.9999987）。

仓库侧现在**不**保留按层的 checkpoint：每层 1.9 M 个 f32，32 层加起来一次 dump 就是
~1 GB，诊断价值远低于成本；末端两段（`after_transformer` 与 `projected`）已经覆盖了
它们。

## 构建配方

```sh
git clone --shared --no-checkout "$RMI_REPO/references/llama.cpp" "$LLAMA_DIR"
git -C "$LLAMA_DIR" checkout --detach b96806d96061049a5b574269b049bf6241d63d46
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/jina_audio/mtmd-audio-projection.patch"
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/jina_audio/mtmd-audio-mel-dump.patch"
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/jina_audio/mtmd-graph-dump.patch"
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/qwen35/qwen35-scalar-softmax.patch"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-rmi-jina-audio" -DCMAKE_BUILD_TYPE=Release \
      -DGGML_ACCELERATE=OFF -DGGML_METAL=OFF -DGGML_LLAMAFILE=OFF \
      -DCMAKE_CXX_FLAGS=-DRMI_QWEN35_SCALAR_SOFTMAX
cmake --build "$LLAMA_DIR/build-rmi-jina-audio" --target llama-mtmd-cli -j 8
```

**`-DGGML_LLAMAFILE=OFF` 是必需的，漏了它测的就不是同一份算术。**
`ggml/src/ggml-cpu/ggml-cpu.c` 里 `ggml_compute_forward_mul_mat` 的开头有

```c
#if GGML_USE_LLAMAFILE
    if (llamafile_sgemm(params, ne01, ne11, ne00/ggml_blck_size(src0->type), ...))
        goto UseGgmlGemm1;
#endif
```

llamafile 的 sgemm **接管了 F16 权重 × F32 激活的投影**，于是这一层走的是它自己的
打包与累加顺序，而不是 `ggml_vec_dot_f16`。开着它，oracle 量的就是另一份算术。

实测（2026-12-10，同一模型 / 同一 WAV，只有这一个标志不同）：

| oracle 构建 | 投影与仓库的关系 |
|---|---|
| `GGML_LLAMAFILE=ON`（默认） | 逐位不同 767,959 / 768,000，最大绝对差 1.11e-1（尺度 42.5）—— 这个量级与整条塔的误差预算同阶，会把预算测歪 |
| `GGML_LLAMAFILE=OFF` | 逐位相同 768,000 / 768,000 |

`GGML_OPENMP` 与 `GGML_BLAS` 与此无关：开/关 OpenMP 产出的投影文件**逐字节相同**
（`-t 1` 下 ggml 只用一个线程，行内归约不受调度影响），而 `b96806d` 的 CPU 后端
**一次都没有引用** `GGML_USE_BLAS`。

同一个标志在 [`../jina_bert_v2/build.sh`](../jina_bert_v2/build.sh) 里已经有了
（那边的理由不同：它要的是**标量** oracle，把 llamafile、OpenMP、BLAS 和全部 ISA
一起关掉）。两边都要关 llamafile，理由是同一个：**llamafile 会换掉算术本身**。

**别关 `GGML_NATIVE`**（默认就是开的）。llama.cpp 的归约顺序随 ISA 变（AVX2 / SSE2 /
NEON 各一套），所以 oracle 与仓库必须落在同一套 ISA 上。这一条与 BERT 家族那个
**标量** oracle 的要求正好相反（那边要 `-U__SSE2__` 关掉全部 ISA，见
[`../jina_bert_v2/README.md`](../jina_bert_v2/README.md)）。

`-DRMI_QWEN35_SCALAR_SOFTMAX` 让 ggml 的 softmax 走标量 `expf` 路径：仓库侧的
`softmax_inplace` 用的就是精确 `expf`，而 ggml 的向量路径是 `ggml_v_expf` 近似。

## 复现

`LLAMA_DIR` 是固定 commit 的独立 llama.cpp 副本，`RMI_REPO` 是此仓库路径。测试输入是
16 kHz、单声道、PCM16 的 0.2 秒 440 Hz WAV，可用标准库生成：

```sh
python3 - <<'PY'
import math, struct, wave
with wave.open('/tmp/rmi-jina-440hz.wav', 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b''.join(struct.pack('<h', round(0.2 * 32767 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(3200)))
PY
```

WAV SHA256：`9540eac6175bf067b2091b4ac02b861def9559044f5da2693e02aedbd2aa4641`。Q8_0 LLM SHA256：`8fd3a363dd158a67bd19708f86b4f678908ef320cb8302fcae102ba7ed7f7d9f`；F16 audio mmproj SHA256：`ff2833fcd945aa8c6e19034d94db469c2560d081142fb41d8cc1b56cc303ae56`。

```sh
RMI_JINA_AUDIO_EMBD=/tmp/rmi-jina-audio-oracle.f32 "$LLAMA_DIR/build-rmi-jina-audio/bin/llama-mtmd-cli" \
  -m "$JINA_MODEL" --mmproj "$JINA_AUDIO_MMPROJ" --audio /tmp/rmi-jina-440hz.wav \
  -p 'Represent this audio for retrieval.' -t 1 -ngl 0 -fa off -n 1

# 诊断用：把 mel 前端与音频图的中间量 dump 出来
RMI_JINA_AUDIO_MEL_DIR=/tmp/rmi-jina-audio-dump "$LLAMA_DIR/build-rmi-jina-audio/bin/llama-mtmd-cli" \
  -m "$JINA_MODEL" --mmproj "$JINA_AUDIO_MMPROJ" --audio /tmp/rmi-jina-440hz.wav \
  -p 'Represent this audio for retrieval.' -t 1 -ngl 0 -fa off -n 1

RMI_JINA_AUDIO_MMPROJ="$JINA_AUDIO_MMPROJ" \
RMI_JINA_AUDIO_WAV=/tmp/rmi-jina-440hz.wav \
RMI_JINA_AUDIO_ORACLE_PROJECTED=/tmp/rmi-jina-audio-oracle.f32 \
  cargo test --release --lib jina_audio_projection_stays_within_the_llama_cpp_error_budget -- --ignored
```

**逐段对照**（定位分歧时用）：仓库侧用 `parity-trace` 把自己的中间量写成 sidecar，
oracle 侧用 `RMI_JINA_AUDIO_MEL_DIR` 把同一批张量 dump 出来，再逐位比：

```sh
cargo build --profile release-fast --features parity-trace --lib

RMI_PARITY_TRACE=/tmp/rmi-trace/trace.jsonl \
RMI_JINA_AUDIO_MMPROJ="$JINA_AUDIO_MMPROJ" \
RMI_JINA_AUDIO_WAV=/tmp/rmi-jina-440hz.wav \
RMI_JINA_AUDIO_ORACLE_PROJECTED=/tmp/rmi-jina-audio-oracle.f32 \
  cargo test --profile release-fast --features parity-trace --lib \
    jina_audio_projection_stays_within_the_llama_cpp_error_budget -- --ignored

python3 tools/oracle/jina_audio/compare.py \
  --trace /tmp/rmi-trace/trace.jsonl --oracle /tmp/rmi-jina-audio-dump
```

两边格式不同（仓库侧是**裸 f32 无头**，oracle 侧带 `int64 rows, int64 cols` 或
`int32 ggml_type + int64 ne[4]` 头），`compare.py` 负责拆头并按**原始位**比对。
逐位比对在这里是**诊断手段**（看分歧从哪一段开始），不是验收判据。

对照覆盖全部 `750 × 1024` 个投影 F32（单个 30 s Whisper chunk）。长音频按 30 s
切块，per-chunk 的投影对照 llama.cpp 的 `feat-v5-omni` fork mtmd split；LLM
cross-attend 跨块由 llama.cpp 后续处理，本仓库的 `encode_audio` 只负责 audio
encoder 自身。整体的对齐应延伸到跨块拼接的 LLM 段，本目录目前只标定 audio
encoder 的逐块输出。

## 这一轮修掉的东西

**仓库侧的 Jina 音频塔此前与 llama.cpp 不是同一份计算**（不是末位差，是尾块整段错）：

1. **mel 取帧用错了预处理器**。仓库用的是 Qwen3-Omni（`qwen3a`）那套：两端各反射
   `n_fft/2`、帧数 = `N/160+1`、**每个 30 s 块各自归一化**、尾块用「复制最后一帧」
   补满。llama.cpp 对 `qwen2.5o` 投影走的是 **Whisper 预处理器**：起点反射
   `n_fft/2`、尾部补 **30 s 静音**、帧数 = `(N+480000)/160+1`、**整段录音一起归一化**、
   按 3000 帧切块。⇒ 0.2 s 音频的尾 2979 帧在仓库侧是「最后一帧的复制」，在
   llama.cpp 侧是静音衰减 ⇒ 相关系数只有 0.46，投影 5.53 vs 2.46。

**这一条是行为修复，其余四项是舍入顺序，已经退回仓库自己的算术**：

2. 层归一化的均值：llama.cpp 是「`ggml_vec_sum_f32` 把 f64 累加器舍入成 f32，再在
   f32 里除以 n」，仓库是「f64 累加器直接除」。
3. 层归一化的方差：llama.cpp 的 `ggml_vec_cvar_f32` 在 f32 里做树形归约，仓库把每个
   平方 promote 到 f64 累加（**更准**）。
4. F16 投影的点积累加顺序：llama.cpp 用 `ggml_vec_dot_f16`，仓库用自己的 AVX2 打包
   内核。
5. mel 前端的表格与 FFT：hann 窗、Slaney 滤波器组的表达式顺序、FFT 的 FMA、滤波器
   求和的分组方式。

**为什么退回**：2～5 全是舍入顺序，与声明参考对齐后**行为收益是 0**（实测余弦
0.9999987、相对 L2 1.6e-3），而对齐要付 mel 里少一次 FMA 融合（0.0007% 的音频塔）
和一个更不准的方差归约。按
[`docs/develop/GGML_PARITY_BOUNDARY.md`](../../docs/develop/GGML_PARITY_BOUNDARY.md)
的原则——不对齐没产生问题就不该对齐，不管模型是否声明对齐 ggml——音频塔保留仓库
自己的算术，逐位一致不是它的判据。

细节与推导见 [`docs/develop/COMPLETED_NOTES.md`](../../docs/develop/COMPLETED_NOTES.md)
§1.10 与 §2.6。
