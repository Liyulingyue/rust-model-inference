# Drama 3 核验记录

2026-12-13，Mac mini Apple M4，16 GiB，基线 `436435674d228995abd3593a05aed19efe254018`。独立分支 `codex/fishaudio-drama3`。原始模型 [ModelScope fishaudio/drama-3](https://www.modelscope.cn/models/fishaudio/drama-3/files) 固定 `586587e3e0fced3c9ab9a3c64453b1535b3591ec`，文件哈希见 [sources.json](sources.json)。参考为 [fish-speech 0f8a12e8](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1)。只读使用上游源码，未修改其 checkout。可复现命令见 [README](README.md)。

## 验收口径

固定 `你好。`，seed 42，CPU 单线程，Rust temp=0，对照使用 torch 2.8.0 CPU F32、reference_sampling=argmax、top_k=1、epsilon_cutoff=0。上游常规入口限定 CUDA，CPU 对照直接调用官方模型类。输入 token、专家次序、码本、采样率和样本数精确比较。浮点门槛在对拍前固定。

| 检查 | 门槛 | 结果 |
|---|---|---|
| 官方小模型的 hidden、主 logits、残差 logits | 各向量 max_abs ≤ 5e−4，RMSE ≤ 5e−5 | 最大绝对误差分别 1.61e−6、1.08e−6、5.97e−7，最大 RMSE 5.68e−7 |
| 真实权重第 0、1 层 | 同上，路由精确 | 每层 24×2048，max_abs 3.815e−5 / 1.984e−4，RMSE 3.67e−7 / 1.42e−6。两层共 384 个专家索引相同，嵌入完全相同 |
| 完整 40 层两步 | 各向量相对 L2 ≤ 1e−3，20 个码本 ID 精确 | 20/20 精确，hidden、主 logits 和残差 logits 最大相对 L2 分别 1.177e−6、5.303e−7、2.124e−6 |
| 真实 DAC 合成双音 | 编码精确，浮点 PCM max_abs < 2e−4，RMSE < 2e−5 | 5000 点 440+660 Hz，3×10 ID 完全相同，6144 点，max_abs 4.992e−7，RMSE 9.549e−8 |
| 小模型码本 → 真实 DAC → PCM16 | 样本数精确，归一化 max_abs < 2e−4，RMSE < 2e−5 | 4096 点，max_abs 3.052e−5，RMSE 2.287e−6 |

同一双音输入在严格 Vulkan 上也精确匹配全部 30 个码本 ID。6144 个解码采样点与官方浮点波形的 max_abs 为 6.156e−7，RMSE 1.157e−7。设备计数为编码 287、解码 230 个图算子，累计提交 66 次。

### 完整真实权重

- 下载阶段对 15 个原始权重分片和 codec.pth 逐个计算 SHA-256，在本地逐一核对日志和其他 8 个文件的校验值，共 24 个文件。分片文件总计 39,603,551,368 字节，其中有效张量数据 39,594,895,616 字节。完整检查本地分片头和索引。Q4_K 仅 dry-run，预估数据区 21,215,501,568 字节。
- 固定 24 个输入 ID，40 层提示及一次反馈，共 25×40×8 个专家选择与排序全部相同。各层末位隐藏向量与官方参考最大相对 L2 为 7.859e−7。两帧的 18 次残差头均按 1024 个合法 logits 检查。码本为 `2048 69 149 225 808 115 427 402 469 838` 和 `2048 740 987 1014 571 742 511 972 823 898`。
- 以上真实码本交给原始 Fish DAC 对照，CPU 浮点 4096 点 max_abs 9.083e−8，RMSE 2.422e−8。实际 CLI CPU、严格 Vulkan 与两种构建的 HTTP Auto 四份有效 PCM 一致，归一化 PCM16 相对官方 max_abs 3.052e−5，RMSE 4.769e−7，4096 点中一个采样点相差 1。CLI 的 WAV SHA-256 为 `04a15231ac09d36fb5784bca47f892dd1e3c2879c5093a73ea4453eff507aa25`。两种服务均拒绝了六类无效请求。
- 真权重分层对照最大 RSS 为 1,046,544,384 字节，两个 Rust 主模型对照串行运行的最大 RSS 为 4,270,178,304 字节。对照和两帧入口期间系统 swap 使用量从 2399 MiB 降至 2383 MiB。映射文件可按需回收，RSS 不含全部模型文件的磁盘占用。见[实测计时及局限](../../../docs/develop/DRAMA3.md)。

### 真实权重连续 48 帧

官方 CPU F32 逐层参考和 Rust 都在 48 帧预算处结束，未命中 EOS。24 个提示 ID、全部 480 个码本 ID 和停止原因一致。48 组隐藏向量、48 组主 logits、432 组残差 logits 的最大相对 L2 依次为 1.177e−6、6.901e−7、4.204e−6，全部低于预设 1e−3。以相同的码本单独检查 F32 DAC，98,304 点浮点波形与官方参考的最大绝对误差 1.105e−7，RMSE 2.433e−8。

此例暴露了贪心采样的局限。语义码从第 3 帧起连续 46 帧均为 1939，参考输出峰值 8.13e−5，RMS 1.46e−5，约 −97 dBFS。该样例只证明数值对齐，听感接近静音。官方逐层主模型进程耗时 752.21 秒，Rust 主模型测试耗时 737.67 秒。与两帧的实际接口测试分开记录。

### 可听短句与可重复性

原始真权重目录，F32 DAC，CLI CPU 和无 Vulkan 构建的服务 Auto，输入 `你好。`，seed 42，temperature 0.7，top_k 30，top_p 0.7。两次独立请求均在 48 帧上限前遇到 EOS，输出 26 帧，即 53,248 点、1.207 秒。听检可辨识“你好”。PCM16 峰值 0.9582，RMS −13.62 dBFS，无削波。两个 106,540 字节的 WAV 文件逐字节一致，SHA-256 为 `24295e74c1cf3e0ff65a57c942ff423423f2b9da8c03673368e107e7934c1694`。本地输出为 `target/drama3/sample/cli.wav` 和 `target/drama3/sample/http.wav`，未提交音频。

CLI 用时 446.303 秒，HTTP 首个有效请求 440.541 秒。脚本及子进程最大 RSS 4,191,518,720 字节。此项只验证固定种子、两入口的一致性和短句可听性。未对齐跨框架随机数流，也未开展主观质量、多角色一致性或长文本评测。命令见 [README](README.md)。

## 输入和权重

- 配置与张量头共 15 片、62,245 个张量，30,720 个 F8_E4M3 矩阵、30,720 个 F32 缩放表、805 个 BF16 张量。维度、类型、索引和分片范围按名字检查。F32 点积累计，F32 KV，非原生 FP8 GEMM。
- 小模型以相同 tokenizer、词表、10 码本、128×128 分块和两种注意力运行，隐藏维 128，2 层，3 选 2，1 个共享塔层。合成权重共 218 个张量，164,712,768 字节。小模型与逐层驻留对照的主、残差 logits 和 hidden 在此样例完全一致。另测带前导空白的 speaker:2 和两帧参考标签，全部提示行精确相同。
- 输入 ID 为 `248045 8678 198 13761 279 3766 1414 310 8540 248046 198 248045 846 198 248083 220 109266 1710 248046 198 248045 74455 198 248081`。
- 合成权重的贪心输出为 `3217 133 784 949 100 220 652 17 22 809` 和 `1142 233 971 525 814 316 171 691 112 480`，与官方完全相同。小模型使用随机生成的权重，只作数值测试，不评估语音质量。
- DAC 从明确的 SHA-256 校验通过的 codec.pth 离线转换。455 个 F32 张量和 4 个 I64 摘要字，文件 1,565,647,556 字节。官方对照用原始权重、Fish 和 Descript 的计算类，替代未参与计算的音频文件基类，用 meta 构造与短 mask 控制内存。

## 覆盖范围

| 主干与 MTP，配 F32 DAC | 首步 logits 相对官方 FP8 小模型的相对 L2 | 首次码本分歧，帧和码本从 0 起 |
|---|---:|---|
| 原始 FP8 + BF16 | 见上表 | 无 |
| GGUF F32 | 5.899e−7 | 无 |
| GGUF F16 | 2.872e−4 | 无 |
| GGUF BF16 | 2.128e−3 | 无 |
| GGUF Q8_0 | 0.02882 | 帧 0，q0 |
| GGUF Q4_0 | 0.3090 | 帧 0，q1 |
| GGUF Q4_1 | 0.2310 | 帧 0，q0 |
| GGUF Q4_K | 0.06929 | 帧 0，q0 |
| GGUF Q5_K | 0.03440 | 帧 0，q1 |
| GGUF Q6_K | 0.02229 | 帧 1，q0 |

这些是转换相对原始模型的差异，不能作为同一量化文件的实现误差。六种量化均改变此样例的码本，未验证实际听感，不能据此推荐模型精度。无 CUDA、未测多 GPU 或流式输出。没有导出真实模型的其他精度副本。DAC 额外格式见下文。无适用的文本 JEV 评分任务。

### 同一文件的计算对照

`compare_gguf.py` 用 NumPy 独立解块，取一个路由专家矩阵和两个残差塔矩阵，逐个核对 Rust 投影。K 系列的最后一个矩阵宽度 128，保留 BF16，覆盖混合精度分发。每种格式各 3 次。浮点门槛为 max_abs、相对 L2 均 ≤ 2e−5，量化分别 ≤ 0.025、0.015。权重损失使用脚本的 LOSS 限值，独立于内核门槛。

| 精度 | 权重相对 F32 的最大相对 L2 | 投影相对同一文件的最大绝对误差 | 投影最大相对 L2 |
|---|---:|---:|---:|
| F32 | 0 | 1.19e−7 | 8.68e−8 |
| F16 | 2.11e−4 | 1.79e−7 | 1.53e−7 |
| BF16 | 0.00207 | 1.79e−7 | 1.47e−7 |
| Q8_0 | 0.00547 | 0.00456 | 0.00406 |
| Q4_0 | 0.08693 | 0.00473 | 0.00403 |
| Q4_1 | 0.07883 | 0.00453 | 0.00413 |
| Q4_K | 0.07184 | 0.00434 | 0.00445 |
| Q5_K | 0.03608 | 0.00436 | 0.00442 |
| Q6_K | 0.01745 | 0.00431 | 0.00439 |

### 实际入口

每组均从目录经 CLI `--tts` 和 loopback HTTP `POST /v1/audio/speech` 运行，固定两帧，WAV 为 44.1 kHz 单声道 PCM16 共 4096 点。每次服务还检查空输入、错误角色号、零帧、文件 URL、MP3、流式输出 6 种无效请求，均返回 400。CPU 构建的严格 Vulkan 请求在两个入口都明确失败。CPU 的 Auto 回退单列，设备路径核对 `RMI_COMPUTE_TRACE=1` 下的非零 graph_ops 和提交计数。

| 权重及输入 | 构建 | CLI 请求 / 服务请求 | 后端及结果 |
|---|---|---|---|
| 原始小模型及上表 9 种 GGUF，F32 DAC | 默认 | CPU / Auto，Auto / CPU | CPU，组内 PCM 逐字节相同 |
| 同上 | vulkan | Vulkan / Auto，Auto / Vulkan | CPU 主干和 MTP，M4 DAC 解码 230 个图算子，组内 PCM 逐字节相同 |
| 原始小模型，440 Hz 合成单参考，5000 点 | 两种 | 同上 | CPU、M4 DAC 分别在两个入口一致，设备编码 287、解码 230 个图算子 |

同一主干精度下，CPU 对混合执行的归一化 PCM16 最大绝对误差 ≤ 3.052e−5，RMSE ≤ 1.908e−6。原始小模型的混合输出相对官方小模型加真实 DAC，最大绝对误差 3.052e−5，RMSE 2.478e−6。原始和浮点 GGUF 增测了同一服务重复请求，裸 PCM 与 WAV 的有效负载精确相同。

### 真实 DAC 调整精度

保持原始小模型两帧码本不变，仅临时将真实 DAC 转为 GGUF。CLI CPU / HTTP Auto 和 CLI Vulkan / HTTP Auto 均通过，两入口在相同后端下的输出逐字节一致。每次只保留当次转换的文件。表内均为归一化 PCM16 的 max_abs / RMSE。第一列比较 CPU 上不同权重的影响，用于观察损失。第二列使用相同文件，采用共享 ArkTTS 的波形门槛，F32 为 2e−4 / 2e−5，F16 和 BF16 为 1e−3 / 1e−4，量化为 6e−3 / 1e−3。

| DAC GGUF | CPU 与 F32 的差异 | 混合与同精度 CPU 的差异 |
|---|---:|---:|
| F32 | 0 / 0 | 3.052e−5 / 1.652e−6 |
| F16 | 1.526e−4 / 3.015e−5 | 9.156e−5 / 1.940e−5 |
| BF16 | 1.709e−3 / 2.734e−4 | 3.052e−5 / 1.719e−6 |
| Q8_0 | 4.944e−3 / 9.244e−4 | 1.770e−3 / 2.039e−4 |
| Q4_0、Q4_1 | 0 / 0 | 3.052e−5 / 1.652e−6 |
| Q4_K | 0.08423 / 0.01258 | 3.052e−5 / 1.582e−6 |
| Q5_K | 0.05042 / 0.006416 | 3.052e−5 / 1.652e−6 |
| Q6_K | 0.05139 / 0.006608 | 3.052e−5 / 1.784e−6 |

沿用共享转换器的保留规则。卷积、码本和重采样保持原有精度，Q4_0、Q4_1 额外保留 post_module，故此无参考样例解码相同。未对所有量化格式验证参考编码或任意主干与 DAC 精度的笛卡尔积。推荐默认使用 F32 DAC。

## 复测

为降低与同机其他模型的争用，统一使用以下环境。优化等级为 1，时延数据只用于本次试验，不能外推 release 吞吐。

```sh
export CARGO_PROFILE_RELEASE_FAST_LTO=false CARGO_PROFILE_RELEASE_FAST_DEBUG=0
export CARGO_PROFILE_RELEASE_FAST_OPT_LEVEL=1 CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1
cargo test --locked --offline --profile release-fast --lib
.venv/bin/python -B -m unittest -v tools.converter.drama3.test_convert
for type in f32 bf16 f16 q8_0 q4_0 q4_1 q4_k q5_k q6_k
do
  dir="target/drama3/tiny-$type"
  .venv/bin/python -B -m tools.converter.drama3.convert target/drama3/tiny "$dir" --type "$type"
  ln -s ../../../models/drama-3/codec.safetensors "$dir/codec.safetensors"
done
.venv/bin/python -B -m tools.oracle.drama3.compare_gguf
RMI_DRAMA3_DIR=models/drama-3 RMI_DRAMA3_CODEC_ORACLE=target/drama3/dac.json \
  cargo test --locked --offline --profile release-fast --lib models::drama3:: -- \
  --ignored --nocapture --skip real_two_frames --skip real_routing --skip short_speech
mkdir -p target/drama3/cpu target/drama3/vk
cargo build --locked --offline --profile release-fast --bin rust-model-inference --bin rust-model-server
cp target/release-fast/rust-model-inference target/release-fast/rust-model-server target/drama3/cpu/
cargo build --locked --offline --profile release-fast --features vulkan --bin rust-model-inference --bin rust-model-server
cp target/release-fast/rust-model-inference target/release-fast/rust-model-server target/drama3/vk/
export RMI_COMPUTE_TRACE=1 OMP_NUM_THREADS=1
RMI_DRAMA3_DIR=models/drama-3 RMI_DRAMA3_CODEC_ORACLE=target/drama3/dac.json \
  cargo test --locked --offline --profile release-fast --lib --features vulkan fish_dac_vulkan_parity -- --ignored --nocapture
.venv/bin/python -B -m tools.oracle.drama3.matrix --vulkan-bin target/drama3/vk --out target/drama3/check
.venv/bin/python -B -m tools.oracle.drama3.matrix --vulkan-bin target/drama3/vk --swap --out target/drama3/check-swap
.venv/bin/python -B -m tools.oracle.drama3.matrix --vulkan-bin target/drama3/vk --codec --out target/drama3/check-codec
```

上述命令在 [README](README.md) 的小模型及官方前两层对照生成后执行。Mac 的测试进程使用 Vulkan Loader 1.4.363.0 和 MoltenVK 1.4.2，令 DYLD_LIBRARY_PATH 指向含 libvulkan.dylib 的目录，VK_DRIVER_FILES 指向 MoltenVK_icd.json。只测 CPU 可省略设备构建与 `--vulkan-bin`。

基线使用从 HEAD 提取的只读源码快照测试，2171 通过、0 失败、155 忽略。自审后完整回归 2187 通过、0 失败、165 忽略。另跑 7 个带资产的忽略用例全部通过，完整权重三项另计。Python 转换器测试 4/4，合成跨分片 2×2 块的 E4M3FN 解码精确，Q8_0 与 Q4_K 重建相对 L2 分别 0.00158、0.00717，门槛 0.015、0.10。

## 自审与边界

- 模型、校验、状态和采样放在 `src/models/drama3`。CLI 和 HTTP 只读请求、验证组合、处理音频容器与输出。分支用 `model_type=fish_omni` 显式识别，然后核验架构及配置。
- 通用 safetensors 读取器不能表示 E4M3FN/scale 对，因此在模型内处理。共享算子和其他主干不改。复用 ArkTTS 已有 44.1 kHz DAC 的原因是编码器、前置模块、RVQ 和解码器算子一致，原有构造函数把后置 KV 头和 FFN 固定为 8/1216。将装配入口参数化，ArkTTS 继续传入原值并校验原有配置和 bundle，Drama 3 传入 16/3072，先核对独立的组件身份。CodeGraph 在该 Mac 不可用，以 rg 查找调用者。原 ArkTTS 真权重未取得，未作真权重回归。
- 自审发现并修正 GGUF sidecar 哈希临时借用、GDN 元素与字节上限、总 KV 大小、特殊 token ID、参考 prompt 对比。避免主干和 MTP 的 CPU 日志被误读为 DAC 执行后端。主干和 MTP 的全 Vulkan 仍缺少该 FP8 分块专家及与两种缓存布局配套的设备调度，后续先补 FP8 核与 GPU 数值对拍，再接主干与 MTP 的设备驻留。
