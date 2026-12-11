# Qwen4 oracle（`qwen4exp`）

历史固定参考：llama.cpp 提交 `230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d`（从 Git
导出到 `/tmp/llama-qwen4` 编译，未更改本机主 checkout）。另见
[更新到 99cb213 后的复验](upstream-recheck.md)；MTP 隐藏归一化与批投影已按新版修正。

## 参考文件

| 文件 | 用途 |
| --- | --- |
| `src/models/qwen4exp.cpp` | 加载器 + 完整计算图（HC、QSA、GDN、MoE、PLE、MTP） |
| `conversion/qwen4exp.py` | GGUF 写入、FP8 反量化、合并/切分、PLE shard、MTP |
| `gguf-py/gguf/constants.py` | 张量名/KV key |
| `src/models/delta-net-base.cpp` | 共享 GDN 图 |
| `src/llama-vocab.cpp` | `tokenizer.ggml.pre=qwen4` → QWEN35 + `ignore_merges` |

## 构建与运行

```bash
mkdir -p /tmp/llama-qwen4
git -C /path/to/llama.cpp archive 230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d | tar -x -C /tmp/llama-qwen4
cmake -S /tmp/llama-qwen4 -B /tmp/llama-qwen4/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_METAL=OFF \
  -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF -DGGML_OPENMP=ON
cmake --build /tmp/llama-qwen4/build --target llama-server -j 12
/tmp/llama-qwen4/build/bin/llama-server -m <first-shard.gguf> -c 64 -ngl 0 -np 1 -t 16 -tb 16 \
  --host 127.0.0.1 --port 18080 -b 32 -ub 32 --no-warmup
```

## 真实模型

`unsloth/Qwen4-35B-A3B-GGUF` 的 `UD-Q4_K_S`（22.66 GB + 11.52 GB 两片）+
`mmproj-F16.gguf`（0.90 GB），下载到
`models/Qwen4-35B-A3B-GGUF/`；其他量化格式没有用真实权重验证。

## 对齐方法

使用同一 GGUF，比较预填充 token ID 和每一步 greedy ID（包含终止 token）。llama.cpp
请求设置 `return_tokens=true` 与 `post_sampling_probs=false`。双方 top-10 相交 ID 的分数
先减去各自首选 token 的分数，再计算 RMSE。短提示冒烟门槛：ID 完全一致、中心化分数
RMSE ≤ 1.6、平均 top-5 交集 ≥ 4。不要求逐位对齐，也不代表全词表 logits 对齐。

```sh
python3 tools/oracle/qwen4/compare_text.py /path/to/first-shard.gguf
```

## CPU / 实验性 Auto Vulkan 词表投影复验

`cargo build --locked --profile release-fast --features vulkan,parity-trace --bin rust-model-inference`
后，对 Q4 分片首片和官方 Q8_0 GGUF 分别运行
`python3 tools/oracle/qwen4/compare_device.py <gguf> --tokens 6 --threads 16`。
脚本在临时目录读取完整 F32 logits，校验逐 token 的候选、全词表误差以及实际接受的设备行数；
加 `--artifacts <new-dir>` 保留调试文件。HTTP 使用同一环境开关与 `--compute auto`；
只有日志中 `scope=qwen4.output backend=Vulkan` 代表投影被设备计算，并不代表主干运行在 GPU。

## Qwen4 MTP 对照设置

Rust：`--mtp-draft 3 --compute cpu --kv-cache f32 --prefill-batch-size 32 --temp 0 --max-tokens 10`；
同一提示再去掉 `--mtp-draft` 作为 Rust 对照。`parity-trace` 构建可在 `RMI_PARITY_FILTER`
选择 `qwen35.greedy_token_ids`、`qwen4.mtp_logits`、`qwen4.mtp_verify_logits`、
`qwen4.mtp_eh_proj` 或 `qwen4.mtp_h_nextn`，用不同 `RMI_PARITY_TRACE` 文件保留数据。

固定 llama.cpp 服务在同一 GGUF 上运行：

```bash
LLAMA_TRACE=1 /tmp/llama-qwen4/build/bin/llama-server \
  -m "$MODEL" -c 64 -ngl 0 -np 1 -t 6 -tb 6 -b 32 -ub 32 -fit off --no-warmup \
  --flash-attn off -ctk f32 -ctv f32 --reasoning off -lv 4 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 1 \
  --spec-draft-p-min 0 --spec-draft-sampling greedy -ctkd f32 -ctvd f32 \
  --host 127.0.0.1 --port 18143
```

UD Q4 启用默认 repack，官方 Q8_0 另加 `--no-repack`。使用 `/completion` 发送包含明确
ChatML（或词表 ID 数组）、`n_predict=10`、`temperature=0`、`top_k=1`、`top_p=1`、
`min_p=0`、`cache_prompt=false` 与 `return_tokens=true` 的请求。再使用 `--spec-type none`
重启验证 baseline。同为 ChatML 的预填充不一定具有相同分块，尤其不能把 llama.cpp CLI 模板
文本和 raw `/completion` 直接作精确 ID 对照。`LLAMA_TRACE=1 -lv 4` 能观察实际接受/拒绝轮次；
不能用合成接受率参数替代真实对照。

## QSA 阈值夹具

为了快速验证确实走稀疏选择，可用同一套 Q4 分片的可写 COW 副本（绝不能改原始权重），
只把首片 GGUF 的 UINT32 `qwen4exp.attention.indexer.top_k` 从 2048 改为 8。
不改张量或量化。R=4，因此第 12 行已经稀疏；同一副本分别给 Rust 和固定 llama.cpp。
Q4 稀疏对照使用默认 repack 和 `--flash-attn off -ctk f32 -ctv f32`；Q8_0 短文本另加
`--no-repack`。对未改的权重，原始阈值用
长于 2051 个 token 的提示单独测试，不能用缩小预算的用例代替上下文/容量验收。

## 官方源权重身份

Hugging Face 修订 `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` 的 33 个 LFS 权重
共 60,165,780,266 字节；[官方 SHA256 清单](official-fp8.sha256) 用于验证 ModelScope 同名
模型的传输结果。从官方权重目录运行 `shasum -a 256 -c /path/to/official-fp8.sha256`。

## 结果

见 [验证记录](validation.md)、[自审](review.md) 和 [同机性能样本](performance.json)。
设备侧路径另见 [final HC 内部算子](vulkan-hc.md)、[显式 Auto 会话](vulkan-session.md)、
[层内 HC 设备化](vulkan-hc-layers.md) 和[设备链（一次提交覆盖一层）](vulkan-chain.md)。
