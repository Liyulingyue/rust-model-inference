# Fish Audio Drama 3

**Built with Fish Audio**

此目录记录 Fish Audio [Drama 3](https://www.modelscope.cn/models/fishaudio/drama-3/files) 的本地 TTS 推理和数值对拍。模型采用 [Fish Audio Community License v1.0](https://www.modelscope.cn/models/fishaudio/drama-3/resolve/master/LICENSE)，请阅读随模型提供的 LICENSE，使用有权使用的参考音频。第三方托管服务及部分商业用途另需授权。分发模型、衍生权重或包含它们的产品前，请按许可处理协议副本、Notice、修改说明和署名。此仓库不包含模型权重或语音录音。

## 运行

把 ModelScope 的 `fishaudio/drama-3` 放在 `models/drama-3`。固定的版本、文件清单和 SHA-256 见 [sources.json](sources.json)。已有合适的本地副本时可以链接到该目录。主权重分片总计 39,603,551,368 字节（张量数据 39,594,895,616 字节），另需 codec.pth、索引、分词器、配置和许可证。Rust 将原始 safetensors 作为只读映射，推理期间请保持文件不变。映射允许按需读入专家，不保证小内存机器的吞吐。

Python 只用于离线转换和验证。以下命令在仓库根运行，`.venv` 使用 Python 3.12、torch 2.8.0、numpy、safetensors、tokenizers、loguru、tqdm。下载工具单独放在 `models/.venv`。如果目录中已有转换后的 codec，跳过转换。

```sh
.venv/bin/python -B tools/oracle/drama3/verify.py
.venv/bin/python -B -m tools.oracle.drama3.convert_codec models/drama-3
cargo build --locked --profile release-fast -j 1 --bin rust-model-inference --bin rust-model-server
target/release-fast/rust-model-inference --model models/drama-3 --tts \
  --prompt '你好。' --out target/drama3/speech.wav --temp 0.7 --seed 42 \
  --max-tokens 48 --threads 1 --compute cpu
```

`--max-tokens` 计数单位为音频帧，范围 1–2048，默认 256；每帧 2048 个采样点，单声道 44100 Hz。遇到 EOS 提前结束。输入支持 `<|speaker:0|>` 到 `<|speaker:15|>`。参考音频使用 `--ref-audio tone.wav --ref-text 'tone'`，两者成对出现，支持单个 PCM16 WAV。请优先用 44.1 kHz，其他采样率通过仓库现有重采样器，未与 torchaudio 逐点对齐。包含参考在内的提示最多 8192 行。

```sh
target/release-fast/rust-model-server --model models/drama-3 --tts \
  --threads 1 --host 127.0.0.1 --port 18083 --compute auto
```

在另一终端运行

```sh
curl --fail-with-body -H 'Content-Type: application/json' \
  -d '{"input":"你好。","max_tokens":48,"temperature":0.7,"seed":42,"response_format":"wav"}' \
  http://127.0.0.1:18083/v1/audio/speech -o target/drama3/http.wav
```

HTTP 仅提供非流式 WAV 或裸 PCM16。参考音频使用 `voice` 的内联 `data:audio/wav;base64,...` 与 `reference_text`，不读取服务器文件或远程 URL。模型专用服务默认只监听回环地址。两入口共用 `models::drama3::Model`。可选 [GGUF 转换](../../converter/drama3/README.md) 仍向入口传入包含配置、分词器、model.gguf 和 codec 的**目录**。不能混用两套主权重或两个 codec。

## 本机验证结果

在 M4、16 GiB 统一内存的单线程验证构建中，采样示例在 26 帧后遇到 EOS，产生 1.207 秒音频。CLI 和 HTTP 的 WAV 逐字节相同。合成需要约 7 分钟，适用于离线测试。详见[实现和性能](../../../docs/develop/DRAMA3.md)。

## 计算与对齐边界

- 文本主干为三层 Gated DeltaNet 加一层 gated GQA 的十次重复。每层 256 选 8，加门控共享专家。每个 FP8 E4M3FN 专家按 128×128 块乘 F32 `weight_scale_inv`，块内 SIMD F32 累加。未模拟 GPU 原生 W8A8 动态激活量化。主干、MTP、KV 和递归状态使用 F32。
- 主干部分 RoPE 为半分，音频塔为交错。音频塔始终执行零中心 Q/K 归一化。MTP 逐位置保留四个共享层和九个残差层的缓存。位置 p 以 p+1 的码为标签。主干混合 q1，首个共享层另接收当前帧 q2–q9。
- `--temp 0` 对应官方参考采样模式 `argmax`、top_k=1、epsilon_cutoff=0。主头只比较 EOS 和 4096 个语义候选，残差头只允许 0–1023。带温度使用本地 StdRng，默认 temperature=0.7、top_k=30、top_p=0.7、seed=42。最近 16 行语义重复会按 1.0/30/0.95 重抽；top_k=1 或温度为零时保持贪心。随机数流和默认上游采样策略有差异。
- CPU 是基线。构建 `--features vulkan` 后，Auto 和严格 Vulkan 只把 DAC 编解码图交给现有设备后端，FP8、GDN、GQA、MoE、MTP 仍在 CPU。无可用设备的严格请求会失败。未实现长文本自动切段、流式音频、编辑历史、多参考或多 GPU 调度。纯 TTS 无 JEV 评分入口。

## 固定官方对照

只读参考为 [fish-speech 0f8a12e8](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1)，放在 `target/drama3/fish-speech`。下列命令要求已生成 `codec.safetensors`。DAC 对照额外使用 `descript-audio-codec==1.0.0` 和 `einops==0.8.2`，可由 `.venv/bin/python -m pip install --no-deps --target .venv/dac-extra descript-audio-codec==1.0.0 einops==0.8.2` 安装。

```sh
.venv/bin/python -B tools/oracle/drama3/fixture.py
ln -s ../../../models/drama-3/codec.safetensors target/drama3/tiny/codec.safetensors
.venv/bin/python -B tools/oracle/drama3/stream_oracle.py --trace --output target/drama3/tiny/streamed.json
.venv/bin/python -B tools/oracle/drama3/stream_oracle.py models/drama-3 --layers 2 --output target/drama3/prefix.json
PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
  models/drama-3 --fish-speech target/drama3/fish-speech --oracle target/drama3/dac.json
PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
  models/drama-3 --fish-speech target/drama3/fish-speech --decode-codes target/drama3/tiny/expected.json \
  --oracle target/drama3/tiny-pcm.json
RAYON_NUM_THREADS=1 RMI_DRAMA3_DIR=models/drama-3 RMI_DRAMA3_CODEC_ORACLE=target/drama3/dac.json \
  cargo test --locked --profile release-fast -j 1 --lib models::drama3:: -- \
  --ignored --test-threads=1 --nocapture --skip real_two_frames --skip real_routing --skip short_speech --skip converted_tiny --skip same_weight_gguf_projections
.venv/bin/python -B tools/oracle/drama3/entrypoints.py target/drama3/tiny \
  --out target/drama3/check --oracle target/drama3/tiny-pcm.json --repeat
```

`entrypoints.py` 默认检验无 Vulkan 构建的严格错误，CLI 使用 CPU，HTTP 使用 Auto。设备构建在可用硬件上加 `--hybrid` 检查严格 CLI、Auto HTTP 和实际 DAC 设备计数。追加 `--swap` 会交换 CLI 和 HTTP 的计算策略，`--baseline cpu.wav` 可与相同输入和权重的 CPU 结果比较。`--reference` 只生成合成正弦测试音，此时请省略不带参考的 `--oracle`。

真实完整检查须在全部 15 个分片就绪后运行。逐层装载器仅改变官方的参数驻留、选定专家的读取和候选输出行，保留官方计算、缓存、路由与贪心采样。脚本会对小模型执行与完整官方路径的交叉核对。

```sh
.venv/bin/python -B tools/oracle/drama3/stream_oracle.py models/drama-3 --trace --output target/drama3/real.json
RAYON_NUM_THREADS=1 cargo test --locked --profile release-fast -j 1 --lib models::drama3::tests::real_ -- --ignored --nocapture --test-threads=1
PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
  models/drama-3 --fish-speech target/drama3/fish-speech --decode-codes target/drama3/real.json \
  --oracle target/drama3/real-pcm.json
.venv/bin/python -B tools/oracle/drama3/entrypoints.py models/drama-3 \
  --out target/drama3/real-entry --oracle target/drama3/real-pcm.json
```

**这个输入在贪心对照中会产生近静音。** 官方模型在该提示下从第 3 帧开始连续选择语义码 1939，直到达到 48 帧上限。试听应使用上面的采样命令。以下贪心回归使用 48 帧上限，并逐位置核对实际停止原因、隐藏状态、主与残差 logits、码本和 F32 波形。最后一条命令单独用温度 0.7 验证 CLI 和 HTTP 一致性，使用无 Vulkan 的 CPU 构建，不与贪心的波形比较。官方参考输出使用新文件名，旧结果需保留时请另选路径。

```sh
.venv/bin/python -B tools/oracle/drama3/stream_oracle.py models/drama-3 --frames 48 --output target/drama3/speech.json
RAYON_NUM_THREADS=1 cargo test --locked --profile release-fast -j 1 --lib models::drama3::tests::short_speech -- --ignored --nocapture
PYTHONPATH=.venv/dac-extra .venv/bin/python -B -m tools.oracle.drama3.convert_codec \
  models/drama-3 --fish-speech target/drama3/fish-speech --decode-codes target/drama3/speech.json \
  --oracle target/drama3/speech-pcm.json
RMI_DRAMA3_DIR=models/drama-3 RMI_DRAMA3_CODEC_ORACLE=target/drama3/speech-pcm.json \
  RAYON_NUM_THREADS=1 cargo test --locked --profile release-fast -j 1 --lib fish_dac_parity -- --ignored --nocapture
.venv/bin/python -B tools/oracle/drama3/entrypoints.py models/drama-3 --frames 48 \
  --temperature 0.7 --seed 42 --out target/drama3/sample
```

精度指标、实测组合与未完成项见 [validation.md](validation.md)。
