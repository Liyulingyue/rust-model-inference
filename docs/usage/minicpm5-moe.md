# MiniCPM5-15B-A2.5B

使用 `general.architecture = minicpm5_moe` 的 [OpenBMB GGUF](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF)。运行时处于 `Experimental` 状态。官方权重的固定样例已核对分词和生成序列，部分全词表 logits 的误差超过预定容差。[验证记录](../../tools/oracle/minicpm5_moe/validation.md)

## CLI

```sh
cargo build --locked --profile release-fast --features vulkan \
    --bin rust-model-inference --bin rust-model-server
MODEL=models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
target/release-fast/rust-model-inference --model "$MODEL" --compute cpu \
    --kv-cache f32 --max-context 2048 --temp 0 --max-tokens 64 \
    --prompt '请用两句话介绍一下深度学习。'
```

CLI 和 HTTP 默认使用 GGUF 自带的 Jinja 模板并直接回答。`--thinking`（HTTP `enable_thinking: true`）使用思考模板。`--chat-template-file` 可以替换模板。`--bench` 对原始 `--prompt` 编码，可搭配 `--temp 0 --seed 42` 复现实验。温度采样默认使用模型的 top-p 设置。

```sh
target/release-fast/rust-model-inference --model "$MODEL" --compute cpu \
    --jev --jev-context '苹果是红色的。' --jev-question '苹果是什么颜色？' \
    --jev-option '红色' --jev-option '蓝色' --jev-output json
```

## HTTP

```sh
target/release-fast/rust-model-server --model "$MODEL" --compute auto \
    --kv-cache f32 --max-context 2048 --host 127.0.0.1 --port 8080

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"请用两句话介绍一下深度学习。"}],"temperature":0,"max_tokens":64}'

curl -fsS http://127.0.0.1:8080/v1/jev/score \
    -H 'Content-Type: application/json' \
    -d '{"context":"苹果是红色的。","questions":[{"text":"苹果是什么颜色？","options":["红色","蓝色"]}]}'
```

聊天请求可加 `"stream": true` 启用 SSE。分组评分使用 `POST /v1/jev/grouped`，对应 CLI 的 `--jev-multi` 或 `--jev-block`。媒体输入、结构化工具调用和推测解码会被拒绝。

F32 和 F16 KV 都可选。`--compute auto` 按矩阵形状和设备能力决定是否卸载投影。`--compute vulkan` 要求设备和兼容投影。两种模式下 attention/KV、路由专家和输出头均在 CPU 执行。CPU 专用构建可省略 `--features vulkan`。转换命令、耗时和数值对齐复现见 [Oracle](../../tools/oracle/minicpm5_moe/README.md)。
