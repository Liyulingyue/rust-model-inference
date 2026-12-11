# Qwen4 同图像数值诊断（CPU）

使用[固定 llama.cpp 修订](README.md)、已校验的 UD-Q4_K_S 和配套 F16 mmproj。
同一张 256×256 图像，同一个 ChatML 提示（“Name the two colors only.”），CPU 6 线程、F32 KV、
flash off。两边同样 84 个物理行（64 个 image patch），所有有效 token ID 和四维位置逐项一致。
解码后的 RGB SHA256 为 `275eab8598a112b5a946e64951ea81b00be8e8a05f453a4ad585293f067d3b1d`，RGB 与 CHW→HWC 对齐后的 F32 像素逐项一致；
本图无需 resize，结果不推广到其他分辨率。投影器 131,072 个元素 RMSE **0.0001997**、
max abs **0.0051233**、cosine **0.99999749**。

在更新到 llama.cpp `99cb213` 后重复此实验，详见[新版参考复验](upstream-recheck.md)。

## 目标 logits 的残余差异

| Oracle 图像分块 | 相对 Rust 的 PLE index 差异 | 248,320 词 logits RMSE（prefill / 强制同前缀两步） | 首 token |
| --- | --- | --- | --- |
| 32 + 32 | 零基 36 / 37 行的 16 / 8 个 hash heads 不同 | 0.4802 / 0.6633 / 0.5738 | Rust **760**，llama.cpp **5844** |
| 同一 64 行 ubatch | 零差异 | 0.3527 / 0.5664 / 0.3220 | 仍不同（760 / 5844） |

前缀从 Rust 的 ID 760、1330 喂给对照，不把分岔后的自由生成拿来算逐步误差。两种分块下
强制前缀后的 argmax 都同为 1330、7736。原 32+32 的 top-5 交集为 5 / 4 / 4；不提高门槛
来掩盖首 token 分歧，也不把之前的文本语义冒烟判为视觉数值对齐通过。

固定 llama.cpp 在第二个图像 ubatch 开头，按重复的 temporal position（4）找前文，因此实际 PLE
索引与窗口 `[248056,248053,198]`、`[248056,248056,248053]` 一致；Rust 用物理行历史，此处两行都为
`[248056,248056,248056]`。去掉重复 temporal 的跨块边界就没有这个离散差异，但不足以解释首 token 的全部差异。
不改 Rust 逻辑来复现 Oracle 的分块依赖。还需固定两侧实际 trunk batch 和输入向量，逐层定位剩余误差。

## 分组图像 JEV：CLI / HTTP

同一 PNG、UD-Q4_K_S、F16 mmproj、CPU 8 线程、F32 KV，context 512、prefill batch 64。
BlockChoice 问题为 “Which color covers most of the image?”，上下文 “Use the attached image only.”，
选项 `Red:1` / `Blue:0`。CLI、HTTP 都选择 **A / Red**，`p(A)=0.9999886751`、
`p(B)=0.0000113240`；confidence、entropy、margin 和权重期望 `score=0.9999886751`
与 CLI 一致（绝对容差 1e-6）。此前 HTTP 只漏序列化加权组的 score；补齐后同时验证无权重组
`Red` / `Blue` 仍不返回该字段。这里只验证同模型两入口，不将分类一致当作生成对齐。

- CLI：用下方的同一模型和图像命令，改为 `--max-context 512 --prefill-batch-size 64 --threads 8` 并传
  `--jev --jev-output json --jev-context 'Use the attached image only.' --jev-question 'Which color covers most of the image?' --jev-block color --jev-option Red:1 --jev-option Blue:0`。
- HTTP：以相同模型/投影器/CPU 参数启动 server，POST `/v1/jev/image_grouped`。负载包含同一 `context`、
  `image_url`（PNG data URI）、`mode: "block_choice"`、`questions` 数组（`text` 与
  `groups: [{"label":"color","options":["Red:1","Blue:0"]}]`）。

## 投影器交叉注入：首 token 与分数差异分开看

在 llama.cpp `99cb213525c26d45af20d7706aa5ccd144365145` 上固定 64 行图像 ubatch、F32 KV、
flash off、提示、物理行、位置与解码参数。把 Rust 的 64×2048 F32 投影器输出逐字节送给同一个
llama.cpp 解码器；对照组也走相同的注入代码，但送回 llama.cpp 自己的投影器输出。
自注入例的 3 行全词表 logits 和原始 llama.cpp 运行逐字节相同。两个真实输入版本均无 PLE hash 差异。

| llama.cpp 解码器实际输入 | 首 token（Rust：760） | 相对 Rust 的全词表 RMSE（prefill / 教师强制两步） |
| --- | ---: | --- |
| 自己的投影器输出（原始与自注入） | 5844 | 0.35265 / 0.56643 / 0.32202 |
| 与 Rust 字节完全一致的投影器输出 | 760 | 0.43296 / 0.95225 / 0.50064 |

只替换图像向量就足以让该提示的 llama.cpp top-1 翻转；但整体 logits 差异没有消失，反而变大。
因此这证明该样例的离散选择对投影向量敏感，不证明“只修投影器即可完成对齐”。标准端到端用例
仍未过；同一输入下的下游差异还需固定解码分块并抓取逐层边界。

复现：取下节生成的 Rust `qwen35.embedding` sidecar，确认有效 ID 248056 连续覆盖零基 [4,68)；
从该张量取这 64 行、每行 2048 个 F32，保存无头二进制 `rust.projector.f32`。用新 oracle 编译
时链接新版 llama.cpp，然后运行（在工作区根目录）：

```bash
mkdir "$D/control" "$D/crossover"
"$D/oracle" "$MODEL" "$M/mmproj-F16.gguf" "$D/image.png" "$D/control" 64 "$D/64/llama.projector.f32" \
  > "$D/control/oracle.stdout" 2> "$D/control/oracle.stderr"
"$D/oracle" "$MODEL" "$M/mmproj-F16.gguf" "$D/image.png" "$D/crossover" 64 "$D/rust.projector.f32" \
  > "$D/crossover/oracle.stdout" 2> "$D/crossover/oracle.stderr"
for step in 0 1 2; do cmp "$D/64/llama.logits.$step.f32" "$D/control/llama.logits.$step.f32"; done
cmp "$D/rust.projector.f32" "$D/crossover/llama.decoder_image.f32"
python3 tools/oracle/qwen4/compare_vision.py "$D" "$D/crossover"
python3 tools/oracle/qwen4/compare_vision_ple.py "$MODEL" "$D" "$D/crossover"
```

## 复现

以下为 Mac 上使用已构建的 pinned llama.cpp 本地库；不新增本仓库可执行产物。先生成与上述
图像**像素相同**的 PNG（容器编码无关）。

```bash
D=$(mktemp -d /tmp/qwen4-visual.XXXXXXXX)
P=/tmp/llama-qwen4
M=/Users/gouzi/Documents/git/rust-model-inference/models/Qwen4-35B-A3B-GGUF
MODEL="$M/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
mkdir "$D/32" "$D/64"
python3 - "$D/image.png" <<'PY'
import hashlib, struct, sys, zlib
from pathlib import Path
rows = [b''.join(bytes((20, 20, 220) if 67 <= x <= 189 and 67 <= y <= 189 else (220, 20, 20))
                 for x in range(256)) for y in range(256)]
assert hashlib.sha256(b''.join(rows)).hexdigest() == '275eab8598a112b5a946e64951ea81b00be8e8a05f453a4ad585293f067d3b1d'
def chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
Path(sys.argv[1]).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB',256,256,8,2,0,0,0)) +
                             chunk(b'IDAT', zlib.compress(b''.join(b'\x00' + row for row in rows))) + chunk(b'IEND', b''))
PY
cargo build --locked --profile release-fast --features parity-trace --bin rust-model-inference
RMI_PARITY_TRACE="$D/rust.jsonl" \
RMI_PARITY_FILTER=qwen35.prompt_ids,qwen35.mrope_positions,qwen35.embedding,qwen35.greedy_token_ids,qwen4.output_logits,qwen4.ple_rows \
 target/release-fast/rust-model-inference --model "$MODEL" --mmproj "$M/mmproj-F16.gguf" --image "$D/image.png" \
 --prompt 'Name the two colors only.' --compute cpu --kv-cache f32 --threads 6 --max-context 192 \
 --prefill-batch-size 32 --temp 0 --max-tokens 3 > "$D/rust.log" 2>&1
c++ -std=c++17 -O2 -I"$P/include" -I"$P/tools/mtmd" -I"$P/ggml/include" tools/oracle/qwen4/vision_oracle.cpp \
 -Wl,-rpath,"$P/build/bin" "$P/build/bin/libmtmd.dylib" "$P/build/bin/libllama.dylib" \
 "$P/build/bin/libggml.dylib" "$P/build/bin/libggml-base.dylib" -o "$D/oracle"
for B in 32 64; do
 "$D/oracle" "$MODEL" "$M/mmproj-F16.gguf" "$D/image.png" "$D/$B" "$B" > "$D/$B/oracle.stdout" 2> "$D/$B/oracle.stderr"
 python3 tools/oracle/qwen4/compare_vision.py "$D" "$D/$B"
 python3 tools/oracle/qwen4/compare_vision_ple.py "$MODEL" "$D" "$D/$B"
done
```
