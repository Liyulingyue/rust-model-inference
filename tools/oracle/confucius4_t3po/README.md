# Confucius4-T3PO 对照实验

[使用方法](../../../docs/develop/CONFUCIUS4_T3PO.md) · [实测数据](validation.md) · [覆盖矩阵](matrix.csv)

从仓库根目录执行。`HF` 指向[原始仓库](https://huggingface.co/netease-youdao/Confucius4-T3PO/tree/070c30dfbca9944f9bef52e0968334090e55e2b5)的本地副本，`MODEL` 指向[官方 GGUF](https://huggingface.co/netease-youdao/Confucius4-T3PO-GGUF/tree/86d1098305f8acf2f025d6c4359640fb657ec491)或从原始分片转换的单文件。每份权重使用独立的 `OUT` 目录，避免混用参考数据。脚本只在本机读取权重，HTTP 只访问回环地址。

当前记录覆盖官方 Q5_K_M、转换的 Q4_K，以及验证后清理的 Q4_0、Q6_K。Q6_K 在临时内存盘中完成整模与入口验证，随后销毁；逐位置指标已保留在[明细](metrics.csv)，[实测记录](validation.md)说明范围。

## 准备

使用 Python 3.12、Transformers 4.51.3、PyTorch 2.9.1、safetensors、numpy、httpx、jinja2。有道仓库和 llama.cpp 分别固定到[上游同传实现](https://github.com/netease-youdao/Confucius4-T3PO/tree/0ac9d0c806f8f139ebaa83d394ffbd5057ff3ae3)和官方 GGUF 的[转换版本](https://github.com/ggml-org/llama.cpp/tree/5202104b59ada9005db079eea43882a2b7bf5802)。以下命令在临时目录编译只读参考副本，沿用仓库中已有的 llama.cpp 通用 logits 探针。

```sh
O=tools/oracle/confucius4_t3po
T="$PWD/target/t3po-check"
mkdir -p "$T/provider" "$T/llama"
git -C "$YOUDAO_REPO" archive 0ac9d0c806f8f139ebaa83d394ffbd5057ff3ae3 | tar -x -C "$T/provider"
git -C "$LLAMA_REPO" archive 5202104b59ada9005db079eea43882a2b7bf5802 | tar -x -C "$T/llama"
export PYTHONPATH="$T/provider:$PWD"
L="$T/llama"
cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$L/build" --target llama llama-quantize -j 4
c++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -L"$L/build/bin" \
  -Wl,-rpath,"$L/build/bin" tools/oracle/inkling2/llama_logits.cpp \
  -lllama -lggml -lggml-base -o "$T/llama_logits"
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
cargo test --locked --profile release-fast --features vulkan --lib --no-run
# REPLAY 指向上一行打印的 Executable unittests src/lib.rs 的可执行文件。
```

## 从原始权重转换

```sh
python -m tools.converter.confucius4_t3po.convert "$HF" "$GGUF_DIR/Confucius4-T3PO-BF16-Q4_0.gguf" --format q4_0
python -m unittest tools.converter.confucius4_t3po.test_convert
```

支持 `f32 f16 bf16 q8_0 q4_0 q4_1 q4_k q5_k q5_k_m q6_k`。按索引检查 579 个张量、分片名、BF16、shape、连续区间和文件长度。一次读取至多 8 MiB，所有一维权重精确扩展为 F32。`q5_k_m` 选择 Q6_K 输出头和 24 对 V/down 投影，其余矩阵为 Q5_K。共享量化器直接读 BF16，官方量化以 F16 为输入。对齐时始终把**同一个文件**交给 Rust 和 llama.cpp。

其他打包格式可由固定版 `llama-quantize` 从 F16 GGUF 导出，例如 `"$L/build/bin/llama-quantize" "$F16_GGUF" "$GGUF_DIR/t3po-q3-k-m.gguf" Q3_K_M`。部分 IQ 配方需要与该模型匹配的 imatrix。具体可用参数以该版本的帮助信息为准。矩阵按存储类型标注运行状态，混合量化配方不能替代对每种文件的整模测试。

将 `FORMAT` 设置为所核对的配方，如官方的 `q5_k_m` 或本地的 `q4_0`，可直接验证词表、模板和每个矩阵的存储类型。

```sh
python - "$HF" "$MODEL" "$FORMAT" <<'PY'
from pathlib import Path
import sys
from tools.converter.confucius4_t3po.convert import mapping, metadata, target
from tools.converter.utils.gguf import _read_gguf

_, hf, model, fmt = sys.argv
expected = metadata(Path(hf), fmt)
actual, tensors = _read_gguf(Path(model))
for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template"):
    assert actual[key] == expected[key], key
assert {n: t[:2] for n, t in tensors.items()} == {
    name: (target(name, dims, fmt), dims) for name, dims in mapping().values()
}
PY
```

## 固定历史与真实入口

```sh
python "$O/fixtures.py" "$HF" "$T/cases"
python "$O/hf_reference.py" "$HF" "$T/cases" "$T/hf"
OUT="$T/$(basename "$MODEL")"
for kv in f16 f32; do
  python "$O/verify.py" "$MODEL" "$T/cases" "$OUT" --kv "$kv" \
    --reference "$T/llama_logits" --hf "$T/hf"
  for policy in cpu auto vulkan; do
    python "$O/verify.py" "$MODEL" "$T/cases" "$OUT" --kv "$kv" \
      --compute "$policy" --rust "$REPLAY" --hf "$T/hf"
    python "$O/entries.py" "$MODEL" "$OUT" --kv "$kv" --compute "$policy"
  done
done
```

- `fixtures.py` 调用官方提示词和 Hugging Face tokenizer。Rust 回放测试对五种输入逐个核对完整 ID 序列，含空白、非 ASCII、历史分隔符和中英混排。三个生成用例还由 llama.cpp 再次独立分词。
- `hf_reference.py` 逐层调用 Transformers 的 Qwen2DecoderLayer。BF16 原权重扩展为 FP32，用因果掩码一次算出指定位置的 logits，不使用量化或 KV 缓存。成功后写入 `hf-cases.json`，用于核对输入。以此为参考的 `quality.json` 在 KV 目录下表示 llama.cpp 的漂移，在策略目录下表示 Rust 的漂移。数值同时反映存储精度、激活、KV 和实现的差别。
- `verify.py` 在固定前缀上比较同权重、同 KV 的 152064 维原始 logits。另算一次提示词和已生成 ID 的重复惩罚，单字等待用例再核对强制重试。每步以相对 L2、余弦、KL 和选择的 ID 验收。输出 `metrics.json`、`dispatch.json`，超阈值返回非零。`llama/inputs.json` 绑定 GGUF 和用例的 SHA-256 与 KV 类型。更换输入后要重新生成参考。
- 外接 exFAT 上曾出现 mmap 的 `SIGBUS`。临时参考副本可将 `llama_model_params.load_mode` 设为 `LLAMA_LOAD_MODE_NONE` 顺序读取；这只改变参考程序的加载方式，不改动模型、算法或误差门槛。Rust 仍通过正式加载路径读取同一文件。
- `entries.py` 在本机启动真实 CLI 和 HTTP 服务，核对中译英、英译中、等待和续译、三档延迟、多轮历史、固定种子采样、普通 chat、JSON、SSE、官方 Python 客户端、错误请求以及单项和分组 JEV。对照固定短句和分段状态，输出 `entries/entries.json`。协议一致性与指定短句的译文匹配分别记录。官方客户端调用同一 Rust 后端，只独立验证协议。数值参考来自前两项。
- 先运行 CPU 回放，再运行 Auto 和严格 Vulkan。探针发现当前目录下有 CPU 结果时，另按上述阈值直接比较设备与 CPU 的 logits 和 token，写入 `vs_cpu.json`。
- `replay.log` 和入口的各个 `*.log` 保存运算分发。`scope=decoder backend=Cpu` 描述主机解码循环，投影实际位置查 `scope=host_linear` 及 `device_cumulative`。无驱动测试可仅对测试子进程设置 `VK_DRIVER_FILES` 和 `VK_ICD_FILENAMES` 指向不存在的 ICD 清单。

### 双段续译

下面单独回放官方 Q5_K_M、F32 KV 的两组双段输入。中文第二段带上已提交的历史，英文第一段的预期是 EOS 等待，第二段补齐原文。四个提示词包含 34 个输出位置。使用独立目录，保留上面的五条用例。

```sh
python "$O/fixtures.py" "$HF" "$T/streaming" --streaming
python "$O/verify.py" "$MODEL" "$T/streaming" "$OUT/streaming" --kv f32 \
  --reference "$T/llama_logits"
for policy in cpu auto vulkan; do
  python "$O/verify.py" "$MODEL" "$T/streaming" "$OUT/streaming" --kv f32 \
    --compute "$policy" --rust "$REPLAY"
done
```

也可将下列两组输入分别送入 CLI 的 stdin 或 HTTP 的 `chunks`，设 `max_tokens=32` 和 `latency_mode=native`。分次请求时，第一次传 `flush=false`，第二次传回上次的 `pending` 与 `history`。

- `zh2en` 用 `["这个方法的核心思想是","把一个大问题分成几个小问题。"]`。
- `en2zh` 用 `["The train to Shanghai","leaves at 8:30 tomorrow morning."]`。

## 计时

只选 `hello`，每个进程使用空 KV。先顺序读取整个文件预热页缓存。每个 `hello.json` 中第一项是 236 个 token 的预填充秒数，其后四项是逐 token 解码秒数。分别取预填充和四步总耗时的中位数。数值门槛失败时先留存 `metrics.json`，勿将本轮计时当作验收通过。

```sh
mkdir -p "$T/single"
cp "$T/cases/hello.txt" "$T/cases/hello.ids" "$T/single/"
python - "$T" <<'PY'
import json, sys
from pathlib import Path
t = Path(sys.argv[1])
cases = json.loads((t / "cases/cases.json").read_text())
(t / "single/cases.json").write_text(json.dumps([c for c in cases if c["name"] == "hello"]))
PY
for run in 1 2 3; do
  dest="$OUT/timing/$run"
  cat "$MODEL" > /dev/null
  python "$O/verify.py" "$MODEL" "$T/single" "$dest" --kv f32 --reference "$T/llama_logits"
  for policy in cpu auto vulkan; do
    cat "$MODEL" > /dev/null
    python "$O/verify.py" "$MODEL" "$T/single" "$dest" --kv f32 --compute "$policy" --rust "$REPLAY"
  done
done
```

## 单独核对投影格式

资源不足以同时存储所有 14B GGUF 时，可独立复现第 0 层 K 投影的计算，用原始分片中完整的 1024 × 5120 矩阵和 `hello` 的前 1 个或前 128 个 token 的归一化隐状态。参考和 Rust 共用 GGML 打包后的矩阵。需要 imatrix 的格式使用全 1 重要性，只核算子，不评价压缩质量。逐行计算相对 L2 和余弦，按最差一行验收，阈值与 logits 相同。此测试不覆盖解码器其他层、KV 或入口。

```sh
export HF T GGUF_DIR
python - <<'PY'
import json, os
from pathlib import Path
from safetensors import safe_open
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
cases = json.loads((Path(os.environ["T"]) / "cases/cases.json").read_text())
ids = next(c["ids"] for c in cases if c["name"] == "hello")[:128]
assert len(ids) == 128 and ids[0] == 151644
with safe_open(Path(os.environ["HF"]) / "model-00001-of-00008.safetensors", framework="pt") as f:
    x = f.get_tensor("model.embed_tokens.weight")[ids].float()
    norm = Qwen2RMSNorm(5120, eps=1e-6)
    norm.load_state_dict({"weight": f.get_tensor("model.layers.0.input_layernorm.weight")})
    for batch in [1, 128]:
        out = Path(os.environ["GGUF_DIR"]) / f".t3po-k-probe-{batch}"
        out.mkdir(exist_ok=True)
        norm(x[:batch]).detach().numpy().tofile(out / "x.f32")
        f.get_tensor("model.layers.0.self_attn.k_proj.weight").float().numpy().tofile(out / "k.f32")
PY
c++ -std=c++17 -O2 -I"$L/ggml/include" -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" \
  "$O/projection.cpp" -lggml-cpu -lggml-base -o "$T/projection"
for batch in 1 128; do
  export T3PO_PROJECTION_DIR="$GGUF_DIR/.t3po-k-probe-$batch"
  for id in 0 1 2 3 6 7 8 10 11 12 13 14 16 17 18 19 20 21 22 23 29 30 41; do
    "$T/projection" "$T3PO_PROJECTION_DIR" "$id" || exit 1
  done
  RMI_COMPUTE_TRACE=1 "$REPLAY" --ignored --exact --nocapture \
    models::confucius4_t3po::tests::projection_formats || exit 1
done
```
