# Wall-Brain-9B-0930 对齐

从仓库根目录运行。[下载和转换](../../../docs/develop/WALL_BRAIN.md)使用 ModelScope 的 `X-Square-Robot/wall-brain-9B-0930`，revision 为 `a43ed80d4ca82e06f4c5109aa5e6630b2e52991b`。`M` 指向下载目录，`LLM` 和 `VISION` 指向待测的一对 GGUF。请给每次运行分配新的输出目录，避免混用旧的 trace。

## 参考实现

使用原始的 `AutoProcessor` 和 `Qwen3_5ForConditionalGeneration`。固定 Python 3.12、Transformers 5.6.2、tokenizers 0.22.2、torch 2.9.1、torchvision 0.24.1、NumPy 2.5.3、Pillow 13.0.0、PyAV 16.0.1，测试机使用带 libx264rgb 的 FFmpeg 9.1。参考环境未安装 torchcodec，Transformers 使用 torchvision 解码视频。线性注意力使用 PyTorch 实现。生成固定 8 个 CPU 线程、batch 1、seed 0、greedy、关闭 thinking。默认四个样例各生成至多 4 个 token。可单独选择视频分段（上限 64）和纯文本计数（上限 128）。

```sh
export W=target/wall-oracle
export HF_HOME="$M/.hf" HF_HUB_OFFLINE=1
python -m tools.oracle.wall_brain.reference "$M" "$W/source" --dtype bfloat16
python -m tools.oracle.wall_brain.reference "$M" "$W/f32" --dtype float32
```

原始 BF16 是质量基准。为了单独测实现差异，另用 llama.cpp `7d7f0287530bc8981690f361d8c1627dbae1c99a` 的 `gguf-py` 读取实际 GGUF 的数值，复用 [THX-02 的逆变换](../thx02/oracle.py)，恢复 16:32 头顺序、卷积布局、两帧 patch、RMSNorm 和 `A_log`，装入相同的 Transformers 模型，用 F32 推理。该过程只用 gguf-py 解码权重。它不会调用 llama.cpp 推理。装入展开后的 9B 权重需要约 38 GB 内存，另需运行时工作空间。

```sh
# LLAMA_CPP 指向以上提交的干净 checkout
export PYTHONPATH="$LLAMA_CPP/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
python -m tools.oracle.wall_brain.reference "$M" "$W/restored" \
    --gguf "$LLM" "$VISION" --stream-weights
```

`--stream-weights` 按需恢复当前 token 的嵌入行和每个 Linear 的权重，前向结束后释放。生成多步时会反复读盘，计时包含权重恢复。内存充足时可以去掉该参数。

Q8_0、Q4_K、Q4_K_M、Q5_K 和 Q6_K 的语言层保留 F32 激活。按上面的命令直接使用还原权重的参考，浮点格式也使用这条命令。Q8_0 视觉塔的对照同样仅还原权重，其激活舍入会计入实现误差。

仅在测 Q4_0、Q4_1 语言权重或复现修复前的激活误差时加 `--activation-qdq`，并另存输出。这个选项在量化 Linear 前模拟 Q8_0 或 Q8_K 激活的量化与反量化，保留官方 attention、Gated DeltaNet 和生成循环。Q4_1 的偏移项分块和还会有一次 F16 舍入，参考未模拟这一步。用 `--inputs-only` 可以只核对 tokenizer 和网格。

## 真实入口

```sh
cargo build --locked --profile release-fast --features vulkan,parity-trace \
    --bin rust-model-inference --bin rust-model-server
for backend in cpu auto vulkan; do
    python -m tools.oracle.wall_brain.run "$LLM" "$W/$backend" \
        --mmproj "$VISION" --compute "$backend" --kv f32
    python -m tools.oracle.wall_brain.compare "$W/$backend" "$W/restored" "$W/source" \
        --compute "$backend" --cpu "$W/cpu" > "$W/$backend.json"
done
python -m pytest -q tools/converter/wall_brain tools/oracle/wall_brain
```

每次 `run` 启动两个现有二进制，CLI 每个样例一次，HTTP 使用同一个本地服务和空闲端口。固定 8 线程、上下文 1,024、F32 KV，改用 F16 KV 时传 `--kv f16`。以上命令使用每块 64 token 的默认预填充配置。按[矩阵](coverage.csv)的 `prefill` 列复现其他组合时，给 `run` 传 `--prefill-batch-size 256`，以减少从外盘反复读取权重。每次请求仍然只有一条序列。

`results.json` 保存结果、墙钟时间，以及从 `RMI_COMPUTE_TRACE=1` 获取的解码器复用和设备实际执行行数。JSONL 保存提交计数、预填充上限、token IDs、位置和 CLI 的 logits 二进制文件路径。比较前请保留原来的 trace 目录。HTTP 流式和非流式输出都要对照 CLI。

| 样例 | CLI 输入 | HTTP 请求 |
|---|---|---|
| text / image / pair / video | `--prompt`，可附一张图、两次 `--image` 或一次 `--video` | `POST /v1/chat/completions`，JSON 及 SSE |
| video | 同一视频和提示词 | 另测 `POST /v1/video/chat`，JSON 及 SSE |
| JEV 文本 / 图片 / 视频 | `--jev`，单选和 `--jev-multi` | `/v1/jev/{score,grouped,image,image_grouped,video,video_grouped}` |

样例及完整请求分别见 [fixtures.py](fixtures.py) 和 [run.py](run.py)。补充的正反顺序任务使用 `--kinds placed removed`，参考和 Rust 都传相同参数，Rust 另传 `--modes chat`。仅测文本时可省略视觉 GGUF，给 Rust 传 `--kinds text`。

比较器分别报告 Rust 对同权重参考的 `implementation`、同权重参考对原始 BF16 的 `conversion`、Rust 对原始 BF16 的 `quality` 和设备对 CPU 的 `cpu`。遇到首个贪心分歧，比较包括分歧步在内的共同输入前缀，记录从零开始的步号、两个候选 ID 和参考分差。详细结果见[验证记录](validation.md)、[常规矩阵](coverage.csv)、[长回答](long_decode.csv)和[性能记录](performance.json)。

## 视频分段

选用 `--kinds segment`，用同一段移动方块视频和模型卡的分段提示词验证连续解码。参考和 Rust 的输出预算都为 64。给每组权重分配独立的输出目录，并指定对应的 `LLM` 与 `VISION`。比较器在误差超限时先写报告，再以非零状态退出。按[分段实测](validation.md#视频分段)分别检查实现误差、权重量化造成的答案差异和 JSON 结构。

```sh
S="$W/segment"
python -m tools.oracle.wall_brain.reference "$M" "$S/source" --kinds segment --dtype bfloat16
python -m tools.oracle.wall_brain.reference "$M" "$S/restored" --kinds segment \
    --gguf "$LLM" "$VISION" --stream-weights
for backend in cpu auto vulkan; do
    python -m tools.oracle.wall_brain.run "$LLM" "$S/$backend" --mmproj "$VISION" \
        --compute "$backend" --kv f32 --prefill-batch-size 256 --kinds segment --modes chat native
done
for backend in cpu auto vulkan; do
    python -m tools.oracle.wall_brain.compare "$S/$backend" "$S/restored" "$S/source" \
        --compute "$backend" --cpu "$S/cpu" > "$S/$backend.json"
done
```

## 纯文本长回答

用 Q8_0 语言权重和 F16 视觉塔复现。将上面分段命令中的输出目录改为 `S="$W/count"`，两处参考和 Rust 都传 `--kinds count`。Rust 只传 `--modes chat`，改用 `--prefill-batch-size 64`。比较命令不变。

该样例要求模型用逗号和空格分隔 1 到 64，输入不含媒体，以便单独检查连续解码。达到 128 个 token 就停止，逐步比较生成前缀和 logits，不要求在预算内列完所有数字。

## 复现量化修复前后的差异

用相同的构建命令分别在 `c5e67c92` 和 `d9af6e44` 编译两个二进制。保留当前版本的 Python 工具，给 `run` 传 `--bin <对应版本的二进制目录>`，两版分开存放结果。每版的 `compare --cpu` 都指向本版的 CPU 输出。旧版超限时比较器会返回非零退出码，报告仍会写入重定向的 JSON 文件。

固定同一对 GGUF 和同一份 `--stream-weights` 参考，两版都省略 `--activation-qdq`。K 量化的常规和分段样例均配 F16 视觉塔，预填充块为 256。Q8_0 配 F16 的分段用 256，计数用 64。比较每个生成样例的 `implementation.max_rl2` 和首次 token 分歧，结果见[同一参考下的对照](validation.md#同一参考下的修复前后对照)。

## 模板默认值与长输入

用 Q8_0 语言权重单独测试。下列三个短请求只改变 thinking 选项。将各自 JSONL 中的 `wall_brain.prompt_ids` 与 `AutoProcessor.apply_chat_template` 的 `input_ids` 逐项比较。处理器传入一个 user 文本块，设置 `tokenize=True, add_generation_prompt=True`，依次省略 `enable_thinking`、设为 `True`、设为 `False`。聊天接口对同一条消息分别省略开关、传 `"enable_thinking": true`、传 `"chat_template_kwargs": {"enable_thinking": false}`，同时核对 `usage.prompt_tokens`。

```sh
BIN=target/release-fast/rust-model-inference
PROMPT="$(python -c 'from tools.oracle.wall_brain.fixtures import PROMPTS; print(PROMPTS["text"], end="")')"
export RMI_PARITY_FILTER=wall_brain.prompt_ids,wall_brain.greedy_token_ids
for flag in "" --thinking --no-thinking; do
    RMI_PARITY_TRACE="$W/template${flag}.jsonl" "$BIN" --model "$LLM" --compute cpu \
        --threads 8 --max-context 512 --prefill-batch-size 256 --temp 0 --max-tokens 1 \
        --prompt "$PROMPT" $flag
done
LONG="$(python -c 'print("red " * 2016 + "What is the repeated color?")')"
RMI_COMPUTE_TRACE=1 RMI_PARITY_TRACE="$W/long.jsonl" "$BIN" --model "$LLM" --compute vulkan \
    --threads 8 --no-thinking --prefill-batch-size 256 --temp 0 --max-tokens 1 --prompt "$LONG"
```

长输入保留默认上下文。在 `scope=resident_hybrid_decoder backend=Vulkan` 日志中核对每次的 `rows`，总和应等于模板展开后的 2,164 个 token。

## 量化误差定位

以 Q4_K 语言、F16 视觉的文本预填充为例。`$W/restored` 必须来自未加 `--activation-qdq` 的参考。下面的额外跟踪会记录 32 层的输出，不能替代上面常规批量的生成验证。`$W/cpu` 和 `$W/restored` 必须对应这一组文件，CPU 的预填充块为 256。

```sh
export PROMPT="$(python -c 'from tools.oracle.wall_brain.fixtures import PROMPTS; print(PROMPTS["text"], end="")')"
export FILTER="$(python -c 'print(",".join(f"l_out-{i}" for i in range(32)))')"
RMI_PARITY_FILTER="$FILTER,wall_brain.prompt_ids,wall_brain.logits" \
RMI_PARITY_TRACE="$W/layers.jsonl" \
target/release-fast/rust-model-inference --model "$LLM" --mmproj "$VISION" \
    --compute cpu --threads 8 --kv-cache f32 --max-context 1024 --prefill-batch-size 256 \
    --no-thinking --temp 0 --max-tokens 1 --prompt "$PROMPT"
python -m tools.oracle.wall_brain.activation_drift "$M" "$W/restored" "$W/cpu" \
    "$W/layers.jsonl" "$W/drift.json" --gguf "$LLM" "$VISION"
```

先检查跟踪时的首步 logits 能否复现常规批量测量，再用未做激活量化的参考比较连续运行与每层重置输入两种情况。重置时，先记录当前层的误差，然后把该层的 Rust 输出送入下一层 Transformers。最后仅在 Transformers 里把每个输入嵌入分量改为向正无穷方向相邻的 F32 值，分别开启和关闭激活量化。两组对照都保留同一套反量化权重。

## 合并后的 Vulkan 检查

下列测试用合成权重，不需要下载模型。开启编译跟踪可区分设备初始化失败和分块内核未调度。

```sh
RMI_VK_TRACE_COMPILE=1 RMI_COMPUTE_TRACE=1 RUST_GPU_DISPATCH_TRACE=2 \
cargo test --locked --lib --features vulkan,parity-trace -- \
  batched_linear_device_review_tiled_weight_only_q4_k \
  weight_only_projections_remain_available_without_fused_gelu \
  wan_ffn_act_matches_the_host wan_gelu_exact_matches_the_host \
  --ignored --test-threads=1 --nocapture
```

确认 `q4_k_weight_only_tiled` 的调度日志同时出现 `format=Q4_K`、`Q5_K`、`Q6_K` 和 `Q8_0`。如果驱动未构建该内核，测试会报告跳过，不能把这种情况计为分块计算通过。后两个测试只在 AArch64 构建。在不支持 `shaderFloat64` 的设备上，它们检查记录命令时返回的能力错误。另一个测试验证普通投影仍能在 Vulkan 上执行。
