# UniMerge 对齐复现

[模型与入口](../../../docs/develop/UNIMERGE.md) · [固定输入哈希](../../converter/unimerge/sources.json) · [结果](validation.md)

## CI 集成测试

`cargo test --locked --test unimerge` 用合成元数据检查模型识别、模板要求和解码器加载校验。按[转换说明](../../../docs/develop/UNIMERGE.md#从官方权重转换)导出 2B DomainMix 的 Q8_0 主模型和投影器后，运行以下命令复测 [matrix.tsv](matrix.tsv) 中的 CPU 红图 JEV。选项 A 的概率与参考值的绝对误差上限为 0.0001。

```sh
UNIMERGE_Q8_DIR="$OUT" cargo test --locked --test unimerge -- --nocapture
```

默认从仓库下的 `models/UniMerge-Qwen3.5-2B-DomainMix-16in1/gguf/q8_0` 读取。默认目录中两份权重都缺失时跳过图像测试。显式指定目录或只找到一份权重时，缺件会使测试失败。

## 固定环境

从仓库根目录执行。参考实现为 [llama.cpp b96806d](https://github.com/ggml-org/llama.cpp/tree/b96806d96061049a5b574269b049bf6241d63d46)，使用其 `conversion.qwen`、`conversion.qwen3vl`、`llama-quantize` 和 CPU 推理。转换器要求该 checkout 干净。另需 CMake、C++17、Rust、FFmpeg 和 ffprobe。

```sh
L=target/uni-llama
git clone https://github.com/ggml-org/llama.cpp.git "$L"
git -C "$L" checkout --detach b96806d96061049a5b574269b049bf6241d63d46
cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build "$L/build" --target llama-quantize mtmd -j 8
```

测试使用仓库虚拟环境中的 Python 3.12、torch 2.9.1、torchvision 0.24.1、transformers 5.19.0、tokenizers 0.23.3、numpy 2.5.3、Pillow 13.0.0、safetensors 0.8.0、Jinja2 3.1.6。GGUF 读写直接使用固定 checkout 内的 `gguf-py`。按[转换命令](../../../docs/develop/UNIMERGE.md)生成一对 GGUF。将 `SRC`、`MODEL`、`MM`、`NAME` 和 `FMT` 保留在当前 shell。

## 构建探针

文本参考复用仓库的 [llama_logits.cpp](../inkling2/llama_logits.cpp)。图像和视频参考通过 [mtmd](media.cpp) 合并视觉块。Rust 探针链接常规 Vulkan 构建的库，避免 `parity-trace` 改变批量计算顺序。所有探针只写入 `target`。

```sh
cargo build --locked --profile release-fast --features vulkan --lib \
  --bin rust-model-inference --bin rust-model-server
D=target/release-fast
rustc --edition=2021 -C opt-level=3 -C lto=thin -C embed-bitcode=yes \
  -L dependency="$D/deps" --extern rust_model_inference="$D/librust_model_inference.rlib" \
  --extern serde_json="$(ls -t "$D"/deps/libserde_json-*.rlib | head -n 1)" \
  tools/oracle/unimerge/probe.rs -o target/uni-probe-full

compile_reference() {
  c++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
    "$1" -L"$L/build/bin" -Wl,-rpath,"$PWD/$L/build/bin" \
    -lmtmd -lllama -lggml -lggml-base -o "$2"
}
compile_reference tools/oracle/inkling2/llama_logits.cpp target/uni-text
compile_reference tools/oracle/unimerge/media.cpp target/uni-media
```

## 对照流程

先按[转换说明](../../../docs/develop/UNIMERGE.md#从官方权重转换)设置 `NAME`、`SRC`、`FMT` 和 `OUT` 并导出模型。每次换格式时同步更新 `OUT`。

```sh
MODEL="$OUT/$NAME-$FMT.gguf"
case "$FMT" in
  bf16|f16|f32|q8_0) VISION="$FMT" ;;
  *) VISION=bf16 ;;
esac
MM="$OUT/mmproj-$NAME-$VISION.gguf"
WORK="target/uni-runs/$NAME/$FMT"
.venv/bin/python tools/oracle/unimerge/verify.py "$SRC" "$MODEL" "$MM" "$WORK"
```

- 先检查 GGUF 的架构、层数、嵌入宽度、MTP、词表、像素预算和投影形状。记录整文件哈希以及按名称排序的 `[name, shape, type]` 清单哈希。词表有 248320 项，EOS 为 248046，PAD 为 248044。2B、4B 复用输入嵌入，9B 有独立输出头。
- 用官方 tokenizer 覆盖空串、空白、非 ASCII、组合字符和视觉标记。文本经 20 个提示 token 后进行四次全词表比较，后三步喂入参考前缀。CLI 和服务端则各自自由生成最多四个 token。另对每个检查点、格式和后端自由生成最多 32 个 token，记录计数任务的完整回答。验证与汇总均检查完整顺序，允许数字、英文单词或两者组成的编号列表，忽略大小写、空白和标点。
- 64 × 64 红色图像按最小像素数 65536 放大到 256 × 256。视频由既有 [fixtures.py](../nariq/fixtures.py) 生成，四帧 96 × 96，前红后蓝。两个时间片分别有九个占位符。比较两种输入的首步全词表 logits。
- 每种策略分别调用 CLI、普通 HTTP、SSE 和两端的 A/B JEV。验证实际 decoder 后端和设备提交。每个目录的 `report.json` 包含哈希、token、输出、分数、计时和后端。参考 logits 保存在 `text.*.f32`、`image.f32`、`video.f32`。CPU 和 Auto 副本分别保存在 `cpu.*.f32`、`auto.*.f32`，`actual.*.f32` 最后由严格 Vulkan 写入。
- 文本探针使用 8 线程、batch 128、上下文 1024。视觉参考和 logits 探针使用 batch 64、上下文 128。CLI 和 HTTP 使用 8 线程、batch 64、上下文 512，均为 F32 KV、温度 0、关闭思考。图片、视频输入与 JEV 的实际参数和请求体可在 [entries](verify.py) 查到。

`verify.py` 还会用同一份 GGUF 和 llama.cpp 复算视频 JEV，记录在 `weights.tsv` 的 `video_jev_A`。`video-jev.json` 保存经官方 tokenizer 逐项核对的 106 个 token，包括系统提示、时间戳、帧对和选项 JSON。A 为红色，B 为蓝色。

探针的 `video-jev` 模式通过生产代码构造评分提示，核对所有 token，再保存 `{cpu,auto,vulkan}.video-jev.f32`。先从 A、B 的两个 logit 计算 softmax，核对 CLI 与 HTTP 的概率。再将 248320 个 logit 分别与 `video-jev.f32` 和 CPU 输出比较。逐项结果在 `video-scores.json`，汇总见 [video_scores.tsv](video_scores.tsv)。`numeric` 检查相对 L2、KL 和入口概率误差。实际选项是否正确、两种实现是否选到同一项另外统计。

## 官方处理器

模型配置来自 Transformers 4.57 系列。转换用的 5.19.0 在这个视频模板上会额外包一对视觉标记。处理器校验另用 4.57.6，将解码后的 RGB 和原始帧率交给 Qwen3VLProcessor，由其独立采样。对每个检查点的 Q8_0 执行一次，复用上一步的 `report.json`。

```sh
PY=.venv/bin/python
PROCESSOR=target/uni-processor457
UV_CACHE_DIR=target/uni-uv-cache uv pip install --python "$PY" --target "$PROCESSOR" \
  --no-deps transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.0
UV_CACHE_DIR=target/uni-uv-cache uv pip install --python "$PY" --target "$PROCESSOR" requests
PYTHONPATH="$PROCESSOR:." HF_HUB_OFFLINE=1 "$PY" tools/oracle/unimerge/templates.py \
  "$SRC" "$MODEL" "$WORK"
```

此步骤在默认、`--thinking`、`--no-thinking` 三种设置下对比官方处理器与 CLI 的文本和图像 token ID，验证 HTTP 提示长度和首次输出。图片的 `usage.prompt_tokens` 在视觉展开前计数，64 个视觉 token 共用一个位置。另将纯文本工具、带图工具、工具调用和结果历史、只传历史不再声明工具四种请求交给 HTTP 的 `Protocol::Chat` 和 `build_prompt`，逐项比较 12 组提示 ID。对固定视频还比对完整提示和网格。另用 1 fps、4 fps 的两段五帧视频检查采样时间戳和奇数帧尾部，需 FFmpeg 带 libx264 编码器。

## 量化配方校准

在两个 2B 版本上用同一个 `llama-perplexity` 进程配置分别评估 BF16 和候选 Q2_K。生成 BF16 logits 后在同一检查点内复用。下例中 `BF` 和 `Q` 只指主模型文件，用新目录存储中间结果。

```sh
cmake --build "$L/build" --target llama-perplexity -j 3
BF="$SRC/gguf/bf16/$NAME-bf16.gguf"
Q="$SRC/gguf/q2_k/$NAME-q2_k.gguf"
KLD="target/$NAME-base.kld"
score_model() {
  "$L/build/bin/llama-perplexity" --file tools/oracle/unimerge/calibration.txt \
    --kl-divergence-base "$KLD" -t 2 -tb 2 --poll 0 --poll-batch 0 \
    -b 128 -ub 128 -c 128 --chunks 4 -np 1 -ngl 0 -fa off -ctk f32 -ctv f32 --no-repack "$@"
}
score_model --model "$BF"
score_model --model "$Q" --kl-divergence
```

对照组由 `llama-quantize --tensor-type '(attn_|ssm_)=q4_k' "$BF" "$CANDIDATE" Q2_K 8` 生成。其他候选分别增加一个 `--tensor-type`，取值为 `ffn_down=q4_k`、`ffn_gate=q3_k` 或 `ffn_up=q3_k`。

9B 也使用同一段校准文本。Q2_K 对照组设置 `(attn_|ssm_)=q4_k` 和 `ffn_up=q3_k`，其他档位的对照组使用 llama.cpp 默认值。对比组按[转换器](../../converter/unimerge/convert.py)的 `quantize_args` 增加 `--token-embedding-type` 或 `--tensor-type`。所有对比均使用同一检查点的 BF16 权重作为基准。问答与校准用的段落互不重复，按上面的无思考模板传给 `target/uni-text`，贪心生成最多八步并比较首步全词表 KL。四个问答如下。

| 提示 | 预期答案 |
| --- | --- |
| What is 7 + 5? Answer only with the number. | 12 |
| 中国的首都是哪个城市？只回答城市名。 | 北京 |
| Which day follows Tuesday? Answer with one word. | Wednesday |
| Return only the lowercase form of the word HELLO. | hello |

复查 9B Q2_K 和 Q4_K_M 时，先在 General 上筛选。Q2_K 首版在对照组上增加 `--token-embedding-type q5_k`，最终改为 `q6_k`，并将 FFN 规则替换为 `(ffn_up|ffn_down)=q4_k`。Q4_K_M 首版只设 `--token-embedding-type q8_0`，新配置再加 `--tensor-type '(attn_qkv|ssm_)=q5_k'`。先检查视频 JEV 的全词表分布，通过后对照文本四步、图像及视频首步。选定的设置还需在 DomainMix 上重复验证。四道问答使用 3 个 CPU 线程，生成与视频 JEV 对齐使用 8 个。

对比 2B 的 Q4_0 和 Q4_1 时，复用同一个 BF16 基准文件、校准段落和四道问答。候选用 `llama-quantize --tensor-type "$RULE" "$BF" "$CANDIDATE" Q4_1 8` 导出。Q4_0 改用对应格式。若有两条规则，分别传入两个 `--tensor-type`。默认组省略此参数。每个候选还按计数提示自由生成最多 32 个 token，检查顺序和遗漏。

选定 2B 的 Q4_1 设置后，用下面的提示比较 BF16、默认 Q4_1 和最终 Q4_1。每种提示使用上面的模板，关闭思考，温度 0，最多生成 8 个 token。参考端和 Rust CLI 都用 3 个 CPU 线程。正确数按去掉首尾空白、末尾句号并忽略大小写后与预期完全一致的回答统计，两个实现间另比原文。

| 提示 | 预期答案 |
| --- | --- |
| What is 17 minus 9? Reply with the digit only. | 8 |
| What number comes next in 2, 4, 6, 8? Answer with only the number. | 10 |
| 把 15 和 6 相加，只写阿拉伯数字。 | 21 |
| 一年有几个月？只写阿拉伯数字。 | 12 |
| Which planet is known as the Red Planet? One word only. | Mars |
| Answer with the last word only: the sea is calm | calm |
| 将汉字“水”翻译为英语，只输出一个小写单词。 | water |
| 选择正确答案，只回答字母。太阳从哪边升起？A 西边 B 东边 | B |

## 入口回归

将 `MODEL`、`MM` 指向同一检查点的两个文件。下面的测试复用 [cli_http_agreement](../../../tests/cli_http_agreement.rs)，分别覆盖贪心与采样、图像、带图工具声明和 n-gram 投机解码。未设置这两个变量时，用例可能直接跳过。

```sh
RMI_AGREEMENT_MODEL="$MODEL" RMI_AGREEMENT_MMPROJ="$MM" \
  cargo test --locked --profile release-fast --features vulkan --test cli_http_agreement -- \
  cli_and_http_agree_on_greedy_and_temperature cli_and_http_agree_on_image_input \
  http_image_and_tools_keep_the_image_in_the_run cli_and_http_agree_on_ngram_speculative_decode \
  --test-threads=1 --nocapture
```

检查 MTP 时在常规 CLI 计数命令和服务端启动命令中增加 `--mtp-draft 2`。固定同一条计数提示，关闭思考，温度 0，生成上限 4。比较 CLI、HTTP 和 SSE 与普通贪心解码。检查标准错误日志的 `[mtp]` 和 `MTP speculative decode` 中的轮数、接受数与总草稿数。非零温度、带图或视频的生成请求应在流开始前失败。视频 JEV 只用预填充，仍应返回与普通服务端相同的概率。

## 独立计时

[开发说明中的计时表](../../../docs/develop/UNIMERGE.md#验证与性能)只使用三套 DomainMix Q8_0。为排除写文件和视觉计算的影响，使用两份临时探针源码。把 `llama_logits.cpp` 中计算 `seconds` 的语句移到取出 logits 并检查指针之后、创建输出文件之前。Rust 探针在打印 `text` 计时并退出文本会话后结束，省略图像和视频循环。编译选项沿用上文。

参考端用 `INKLING_LLAMA_BATCH=1 target/uni-text "$MODEL" "$WORK/prompt" "$WORK/repeat" 4 8 f32`。Rust 端用 `RMI_COMPUTE_TRACE=1 target/uni-probe-full "$MODEL" "$MM" "$WORK" "$POLICY"`，策略依次取 `cpu` 和 `vulkan`。请在单独的工作副本运行，避免覆盖原始对照文件。固定原始文本和后续三个参考 token，核对每步首选 ID、全词表相对 L2 和 KL，并检查后端及提交计数。三个实现各预热一次，随后每轮各执行一次，六轮覆盖三者的所有排列。统计预填充时间和三步解码合计时间的中位数。

### Vulkan 投影复测

沿用独立计时的模型、提示、线程数和 KV 类型。Rust 在每轮开始时重置会话，llama.cpp 用 `llama_memory_clear(llama_get_memory(ctx), true)` 清除上轮状态。每组各跑七轮，丢弃预热轮。做三组，合并后分别取 18 轮的预填充耗时中位数和 31 步解码耗时中位数。解码速度为 31 除以解码耗时（秒）。每步从输入当前 token 开始计时，取得 logits 后停表。模型加载、写文件和选词在计时区间外。

使用 `divergence.json` 中的 `reference` 加一个空格，以原始 tokenizer 关闭特殊 token 添加后编码。循环重复这组 ID，截取前 32 个。Rust 探针把它们写入原来 `text.txt` 的 step 行，llama.cpp 的探针通过 `INKLING_LLAMA_REPLAY_IDS` 指向对应的空格分隔 ID 文件。预填充产生第一份 logits，再逐个输入前 31 个 ID，核对共 32 份全词表输出。

对照使用相同 llama.cpp 提交。Metal 单独构建，改用 `-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON`，探针设置 `mp.n_gpu_layers = 99` 并检查全部层卸载到设备的日志。Rust 的前后对照取 `82ee63b3` 和 `61a8d40a`，检查严格 Vulkan 实际提交次数。详见[实测记录](validation.md#vulkan-预填充和解码复测)。

## 汇总

全部检查点和格式完成后，用任一已校验的模型目录提供共用的 `tokenizer.json`。汇总使用每种权重的独立目录。缺失报告、后端未命中或张量不匹配时应先检查对应日志。

```sh
.venv/bin/python tools/oracle/unimerge/summarize.py target/uni-runs "$SRC" target/uni-summary
```

汇总时再次核对分词器哈希、两种合并版本的同档张量布局、实际存储类型，以及各低比特版本复用的 BF16 投影器哈希。每个组合都要有完整的后端、服务端和视频评分记录。请保留原始 logits，汇总时会重算视频评分的全词表误差和入口概率差，再与原报告的判定核对。`verify.py` 遇到贪心分叉时会在写完报告后以非零状态退出。汇总保留这些差异，不会把运行中断或缺少数据算作完成。

`matrix.tsv` 逐项区分推理实现与验证结果。`weights.tsv` 包含哈希、类型分布和相对 BF16 的损失。`tokens.json` 保存共用的提示 ID。`differences.json` 列出未通过的检查项、首次分叉及可用的延长续写。`continuations.tsv` 保存延长到 32 个 token 的参考与三种 Rust 输出，换行记成 `\n`。`performance.json` 保存各档同机计时。
