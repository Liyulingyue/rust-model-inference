# Qwen4：更新 llama.cpp 后的复验（CPU）

- 本轮参考为从官方 master 单独克隆、重新构建的 [99cb213525c26d45af20d7706aa5ccd144365145](https://github.com/ggml-org/llama.cpp/commit/99cb213525c26d45af20d7706aa5ccd144365145)（2026-12-08）。它比[历史参考](README.md)新 94 个提交。克隆之后 master 又前进到 [7b9a6d7e](https://github.com/ggml-org/llama.cpp/commit/7b9a6d7ec0d29416186e768d3e8c3800f7f06821)，这一个提交只改 CUDA fusion；本页不把它当作实际运行版本。
- macOS arm64 / Apple M3 Max，源码原地构建 Release，Metal/BLAS/Accelerate 关闭。原 llama.cpp checkout 和历史二进制都保留。
- 两个 Qwen4 MTP 上游变更：[合并多个 stream 的 eh_proj](https://github.com/ggml-org/llama.cpp/commit/a105b1924) 与[对整个 HC 隐藏向量归一化](https://github.com/ggml-org/llama.cpp/commit/0a069810e605f3d5486bfea489164dba46647614)。Rust 同步改为先对完整隐藏向量做一次 RMSNorm、再按流拼接与投影。目标普通解码和 grouped HC mixer 不变；既有 GGUF 不需重新转换。单测验证不同幅度的流仍保留幅度比，而不是被各自归一掉。

## 官方 Q4_0 / Q4_1 的中文短提示

同一 GGUF、固定 18 个 ChatML IDs、8 线程、32 行 prefill batch、greedy、生成 8 个 token。
Oracle `--no-repack --flash-attn off -ctk f32 -ctv f32`。只比较共同前缀及首次分歧所在行；
继续使用既有阈值，不因换参考而放宽。

| 格式 | 历史参考首个分歧 | 新参考首个分歧（Rust / llama.cpp） | 中心化 top-10 交集 RMSE | 平均 top-5 交集 |
| --- | ---: | --- | ---: | ---: |
| Q4_0 | 8 | 1（109266 / 71093） | 1.586（3 个共同分数） | 2.00 / 5 |
| Q4_1 | 1 | 3（116577 / 103724） | 0.857（22 个共同分数） | 4.00 / 5 |

**两档仍未通过**。更新参考后，两档的参考输出自身都发生变化。因此旧版的“第几步分歧”不能套用到新版；
这些实测不据以归因于任何单个 ggml 提交。运行入口与命令见 [文本比较脚本](compare_text.py)。

## Q4 参考变化的单提交消融（Apple ARM）

只在独立实验构建中撤回 llama.cpp [`65c9b1582`](https://github.com/ggml-org/llama.cpp/commit/65c9b1582)
对 `ggml_compute_forward_mul_mat` 的两行 chunk 上取整（`dr0/dr1` 从 `GGML_PAD` 恢复原表达式）；
保留 `99cb213` 的 server、model graph 和其他库。重建的 `libggml-cpu.1.dylib` 经
`DYLD_LIBRARY_PATH` 仅用于该进程，`DYLD_PRINT_LIBRARIES` 验证实际加载。模型、18 个输入 ID、线程、
F32 KV、flash off、no repack 全不变。两档撤回后都**恢复旧参考的 8 个 greedy IDs 和每步 10 个 top-logprob 的原值**，
故这个已控制的调度差异足以解释本机上**参考版本自身**的 Q4 变化，不等于 Rust 对齐已修好。
Rust 与撤回版仍分别在 Q4_0 第 8 步、Q4_1 第 1 步分歧；正式门槛仍用未改过的新版 reference，
不以消融版代替，也不为匹配某个 chunk 路径固定 SIMD 累加顺序。

另用 [prefill callback probe](q4_prefill_oracle.cpp) 比较 Q4_0 原版/撤回版的最后输入行。
每版各做一次开/关回调对照，**各自**全词表 logits 完全相同（回调未改变该计算结果）。
仅切换调度时，两边初始 HC residual 相同，但后续残差的误差放大：

| Q4_0 比较点 | 原版 vs 撤回版 RMSE |
| --- | ---: |
| layer 0 GDN 输出 | 7.26e-8 |
| layer 0 HC residual | 3.77e-9 |
| layer 1 GDN 输出 | 7.15e-4 |
| layer 19 HC residual | 0.0387 |
| layer 39 HC residual | 1.420 |
| prefill 全词表 logits | 1.823 |

在当前 Apple arm64 构建，Q4_0/Q4_1 的 `MUL_MAT` 可走 i8mm 两行 dot，路由专家
`MUL_MAT_ID` 仍是单行 dot；这里记录调度 A/B 的因果，不把全模型误差归为某一个具体激活的舍入。
Q4_1 的实际 float/Prepared 路径已使用 Q8_1 offset sum。用 offset-only 回归区分该路径与公开的原始 Q8_0
预量化接口，不改其现有数值契约。

复现时先在 `99cb213` 的第二份干净源码构建临时 CPU 库，将源文件两行设为
`const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;` 和 `const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;`。
采用同样 CMake 参数，只需构建 `ggml-cpu` target；将重建的实库复制为单独目录内的
`libggml-cpu.1.dylib`，仅对该次执行设置 `DYLD_LIBRARY_PATH`。回调 probe 使用与[视觉诊断](vision.md)
同样的链接方式，仅需 llama/ggml/ggml-base，无需 mtmd；参数为 `MODEL OUT capture(0|1)`。

## 同图像复验

重跑同一固定 UD-Q4_K_S、F16 mmproj、256×256 图像、CPU 6 线程、F32 KV、flash off 的
`32+32` 和 `64` 两种 image ubatch；与原 Rust trace（归一化改动只在 MTP draft）比较。
新版 Oracle 对应两组的 RGB/像素、projector、三行全词表 logits 和 PLE dumps 与各自历史 capture
完全相同。84 个 ID（64 个图像行）和四维位置仍匹配；projector RMSE **0.000200**。
`32+32` 两行 PLE 索引差异仍在，`64` 无；prefill 全词表 RMSE 分别 **0.480 / 0.353**，
首个 greedy ID 仍为 Rust **760**、llama.cpp **5844**。新版**没有解决视觉首 token 分歧**。
两个后续位置采用强制相同前缀，不拿发散后的自由解码对比。复现见 [视觉诊断](vision.md)。

## MTP 修正后的短文本验证

纯文本 greedy，固定中文 18 输入 IDs，生成 10 个 token。Rust 普通解码、新 MTP 和新版 llama.cpp
`/completion` 普通/MTP **四条路径在两档上均 10/10 个 ID 相同**。对照的目标和 draft KV 都是 F32，
flash off；UD-Q4_K_S 使用 repack，官方 Q8_0 使用 no repack。Rust 为 `--mtp-draft 3`，
参考追加 `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 1 --spec-draft-p-min 0
--spec-draft-sampling greedy -ctkd f32 -ctvd f32`。

| 权重 | Rust（修正前 → 修正后）接受/提案 | 新 llama.cpp 接受/提案 | Rust vs 新 llama.cpp 目标中心化交集 RMSE / 平均 top-5 交集 |
| --- | --- | ---: | ---: |
| UD-Q4_K_S | 6/10 → 6/9 | 5/9 | 1.163 / 4.40 |
| 官方 FP8 → Q8_0 | 7/7 → 7/7 | 6/6 | 0.682 / 4.20 |

同一 Rust 权重上 MTP 开关的匹配前缀对照，逐步比较全部 248,320 个**目标** logits，两个样本的
观测最大绝对误差均为 0；这不是浮点逐位契约。两档 Rust HTTP JSON/SSE 均返回同样的 10-token
结果（18/10 usage，SSE 正常终止）。旧版 Rust 的同一短提示也能匹配目标 ID；新根据上游修正的是
**draft 算术**，验证通过的目标输出不代表 proposal 序列或 draft 隐藏/分数逐张量相同。
未对比两个实现同隐藏输入的全量 draft 张量，也未据此宣称 MTP 普遍提速。

本地 `release-fast` 库回归 **2,173 passed / 0 failed / 154 ignored**；
`cargo check --locked --all-targets --features parity-trace,vulkan` 通过。

## 复验命令

新参考单独构建，不覆盖原 checkout。固定同一模型文件，8 线程、F32 KV、32 行 prefill batch，
同一 18 个输入 ID。文本比较使用以下参数（MTP 用法见 [Oracle README](README.md)）：

```bash
O=$(mktemp -d /tmp/llama-qwen4-recheck.XXXXXXXX)
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$O"
git -C "$O" checkout --detach 99cb213525c26d45af20d7706aa5ccd144365145
cmake -S "$O" -B "$O/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=ON
cmake --build "$O/build" --target llama-server llama-cli -j 10
# 终端 A
"$O/build/bin/llama-server" -m "$MODEL" -c 64 -ngl 0 -np 1 -t 8 -tb 8 -b 32 -ub 32 -fit off \
  --no-warmup --no-repack --flash-attn off -ctk f32 -ctv f32 --host 127.0.0.1 --port 18129
# 终端 B
python3 tools/oracle/qwen4/compare_text.py "$MODEL" --oracle http://127.0.0.1:18129 \
  --case zh --max-tokens 8 --threads 8 --prefill-batch-size 32
```
