# Qwen4 oracle（`qwen4exp`）

固定参考实现：llama.cpp `origin/master` = `230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d`
（本机 checkout 较旧，用 `git archive origin/master` 导出到 `/tmp/llama-qwen4` 编译）。

## 参考文件

| 文件 | 用途 |
| --- | --- |
| `src/models/qwen4exp.cpp` | 加载器 + 完整计算图（HC、QSA、GDN、MoE、PLE、MTP） |
| `conversion/qwen4exp.py` | GGUF 写入、FP8 反量化、合并/切分、PLE shard、MTP |
| `gguf-py/gguf/constants.py` | 张量名/KV key |
| `src/models/delta-net-base.cpp` | 共享 GDN 图 |
| `src/llama-vocab.cpp` | `tokenizer.ggml.pre=qwen4` → QWEN35 + `ignore_merges` |

完整 porting spec（含 file:line）在 `/tmp/qwen4oracle/SPEC.md`（本机临时文件，不随仓库提交）。

## 构建与运行

```bash
git -C /Users/gouzi/Documents/git/llama.cpp archive origin/master | tar -x -C /tmp/llama-qwen4
cmake -S /tmp/llama-qwen4 -B /tmp/llama-qwen4/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_METAL=OFF \
  -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=ON
cmake --build /tmp/llama-qwen4/build --target llama-server -j 12
/tmp/llama-qwen4/build/bin/llama-server -m <first-shard.gguf> -c 64 -ngl 0 \
  --host 127.0.0.1 --port 18080 -b 32 -ub 32 --no-warmup
```

## 真实模型

`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-Q4_K_S`（22.66 GB + 11.52 GB 两片）+
`mmproj-F16.gguf`（0.90 GB），下载到
`models/Qwen4-35B-A3B-GGUF/`。Q8_0/BF16 未下载（磁盘不足）。

## 对齐方法

1. tokenizer：llama.cpp `POST /tokenize` vs Rust CLI `[RUST_TOKENS]`。
2. greedy：llama.cpp `POST /completion`（raw ChatML + `<think>\n\n</think>\n\n`，
   `temperature=0, top_k=1, min_p=0`）vs Rust CLI `--temp 0`；逐文本比较，
   相同文本即相同 token 序列（同一 tokenizer）。
3. logits：llama.cpp `n_probs=10` vs Rust `RUST_QWEN35_DEBUG_LOGITS=1`；
   top-5 排序一致，logprob 尺度不可直接比（server 的 `n_probs` 不是原始
   logits），因此以 greedy token 为准。
4. 有损算子（FP8/Q4、RMSNorm、softmax、RoPE、GDN scan、MoE top-k）不做逐位
   对齐；只要求 greedy token 与 top-k 排序一致。

## 结果

见 [validation.md](validation.md)。
