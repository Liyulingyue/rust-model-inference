# Muse Glimmer 1.5 Oracle

使用 [llama.cpp d5805a310531](https://github.com/ggml-org/llama.cpp/tree/d5805a310531ead22814f7be4c148252bb0bcb4b)。这一版本同时支持 `muse-glimmer` 文本和 [1.5 投影器](https://github.com/ggml-org/llama.cpp/pull/35153)。主权重及投影器的 revision、SHA-256 和覆盖矩阵见[验证记录](validation.md)。

在该版本的 llama.cpp 构建完成后，用仓库根目录下的命令编译对照程序。构建参数使用 `-DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF`。

```sh
llama_dir=/path/to/llama.cpp
c++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$llama_dir/include" -I"$llama_dir/ggml/include" -I"$llama_dir/tools/mtmd" \
  -L"$llama_dir/build/bin" -Wl,-rpath,"$llama_dir/build/bin" \
  tools/oracle/muse_glimmer/logits.cpp -lmtmd -lllama -lggml -lggml-base -o /tmp/muse-oracle

cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server

printf 'The capital of France is' > /tmp/muse-prompt.txt
/tmp/muse-oracle "$model" /tmp/muse-prompt.txt 8 8 64 f32 /tmp/muse-reference.f32 \
  > /tmp/muse-reference.ids
RMI_PARITY_TRACE=/tmp/muse-rust.jsonl RMI_COMPUTE_TRACE=1 \
  target/release-fast/rust-model-inference --model "$model" --threads 8 --compute cpu \
  --max-context 512 --kv-cache f32 --prefill-batch-size 64 --temp 0 --max-tokens 8 --bench \
  --prompt "$(cat /tmp/muse-prompt.txt)"
python3 tools/oracle/muse_glimmer/compare.py \
  /tmp/muse-reference.ids /tmp/muse-reference.f32 /tmp/muse-rust.jsonl
```

`logits.cpp` 的末尾可追加 `MMPROJ MEDIA` 来运行 llama.cpp 的视觉通路。参考提示使用模型模板渲染的文本和一个图像 `<|patch|>` 或视频 `<|video|>` 标记。`compare.py --media` 核对展开后的 token IDs 与长度。新一轮写入 trace 时使用新路径。双方使用同一日期，图片用例和低预算视频用例设 `--no-thinking`，高预算视频设 `--thinking`。配套的原始 CLI 提问、像素及 token 数见[实测输入](validation.md#实测)。

图片和视频可额外检查投影向量。先创建一个空目录作为 `MUSE_ORACLE_TRACE_DIR`，将它传给 C++ 进程。Rust 的 `RMI_PARITY_FILTER` 中保留 `muse-glimmer.vision`。给 `compare.py` 追加 `--media --projection "$MUSE_ORACLE_TRACE_DIR/projected.f32"`。视频按帧对顺序传入所有投影文件，首个文件为 `projected.f32`，后续依次为 `projected.1.f32`、`projected.2.f32` 等。单个向量用 `projection`，多组用 `projections`，分别报告相对 L2 与最大绝对误差，`shared_history` 给出每一步 logits 的相对 L2、最大绝对误差和 KL。

`compare.py` 在输入 ID、生成 ID 或 logits 数值门槛未通过时返回 1。首次 greedy 分歧仍使用相同的历史，`first_divergence` 报告从 1 开始的步号、两侧选出的 ID，以及各自所选 token 相对另一候选的 logits 差值。分叉后只记录 ID。

### 逐层误差定位

先用空目录设置 `MUSE_ORACLE_TRACE_DIR`，按上文导出参考和 Rust trace。向同一次 `compare.py` 命令追加 `--layers "$MUSE_ORACLE_TRACE_DIR"`，在 `layers` 里读取各检查点的相对 L2 与最大绝对误差。诊断默认保留参考的 CPU 重排。`--layers` 不改变通过条件。找不到匹配的层时会报错。

- 短文本使用同一 prefill 批次。设置 `RMI_PARITY_FILTER=muse-glimmer.prompt_ids,muse-glimmer.generated_id,muse-glimmer.logits,muse-glimmer.embd_norm,muse-glimmer.attn_norm,muse-glimmer.Qcur,muse-glimmer.attn_out,muse-glimmer.attn_gated,muse-glimmer.ffn_norm,muse-glimmer.ffn_gate,muse-glimmer.ffn_swiglu,muse-glimmer.l_out`。前 5 层可分别看 FFN 归一化、门投影与下投影前的激活。残差覆盖所有层，最后一层只比较参考选择的末行。
- 视频使用 `--media`，将 `--layers` 放在投影文件列表之后。过滤器中保留 `muse-glimmer.after_posemb`、`muse-glimmer.layer_out`、`muse-glimmer.encoder_out`、`muse-glimmer.vision` 以及原有的输入、生成和 logits。查看第 0、1、48、49 个视觉块及像素重排和最终投影。帧对按文件后缀区分，例如第二组的最终投影的报告键为 `projected.1`。两端混合预填充的切块边界不同，媒体模式的逐层比较限于视觉路径。

[使用说明](../../../docs/develop/MUSE_GLIMMER.md)包含 CLI 与 HTTP 启动命令。转换原始 BF16 safetensors 可用 [convert.sh](../../converter/muse_glimmer/convert.sh)，它使用同一版 llama.cpp 的转换器完成 Q/K 排列、RMSNorm 折叠和双帧卷积权重导出。
