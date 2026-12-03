# Tessera-small（gouzil/codex/tessera-small）审阅结论

- 被审分支：`gouzil/codex/tessera-small` @ `111039bc`（落后 `origin/main` 5 个提交：`5214caef`/`8f065ed6`/`cc484bad`/`1ac477a1`/`0bdbc064`）
- 审阅机：Intel NUC，Intel(R) Graphics (MTL) 集显，18 核，Vulkan 可用
- 复审日期：2026-12-02
- 结论：**可以合**（前提：作者把 `origin/main` 合进来；合并后本 PR 引入的回归 = 0）

## 一、分层与改动边界

| 检查项 | 结果 |
| --- | --- |
| `src/models/tessera/` 内是否出现 app 层编排（`CliOptions` / `use crate::app`） | 无 ✓ |
| `src/app/` 是否出现模型计算循环 | 无；`src/app/diffusion.rs` 只做参数→`models::tessera` 的编排 ✓ |
| server 路由命名 | `src/app/server/diffusion.rs` 按能力命名（`/v1/images/generations`），未泄漏模型名 ✓ |
| `src/models/mod.rs` 注册 | `pub mod tessera;` ✓ |
| 目录名 / `general.architecture` / 转换器目录 | 三者一致为 `tessera` ✓ |
| 是否新增 `src/bin/` 或 `[[bin]]` | 无（`Cargo.toml` 与 main 仅差 main 侧的 `jiff` 依赖）✓ |
| 是否引入外部加速库 | 无 ✓ |
| `src/app/diffusion.rs` 已聚合 10 个模型专属 `run_*_cli`（2004 行） | 本 PR 未新增 app 文件、未加 `if arch ==` 分支 → 未加剧既有形态；但抽象信号已成立（见发现 5） |

## 二、五条必查覆盖矩阵

### ① CLI / HTTP / JEV

| 入口 | 证据 |
| --- | --- |
| CLI | F16 / cpu / 16 步 / seed 0 → 16×16 RGBA（96 透明像素，29 种不透明色），`Tessera denoiser projections: cpu=1840 vulkan=0`，13.26 s ✓；批量 `--num-samples 2 --preview-dir` ✓；`--input pixel-options.json`（canvas）✓ |
| HTTP | 真实 server（`tools/oracle/tessera/batch.py` 起进程）：单提示词 / 提示词数组 / `n` / `stream` / `pixel_options` 全覆盖 ✓；SSE 事件序列逐项核对（`image.preview` 的 `step`/`total_steps`/`phase`(decode\|polish)/`index` 顺序 = `[0..STEPS]×2` 后 `image.completed`）✓；非流式 `data` 与流式最终结果一致 ✓；重复提示词时 SSE 终图与 CLI 文件**逐字节相同** ✓ |
| HTTP 错误语义 | `n=0` → 400 ✓；并发请求 → 429 ✓；断开 SSE 后生成槽释放（下一请求 200）✓；`guidance=3.4028234e38` → 只发一个 `error` 事件、不发布 PNG ✓ |
| JEV | **不适用**：JEV 是文本/CLM/几何评分的概率与评分入口（`src/app/geometry.rs`、`src/app/text/`），图像生成不产生概率或评分语义 |

像素级对齐（作者 Space 的 PyTorch 实现为参考，F32 GGUF）：

| 用例 | 策略 | 10 张逐步预览 | 2 张最终图 |
| --- | --- | --- | --- |
| repeat（同提示词 ×2） | cpu / auto / vulkan | 各 256/256 | 各 256/256 |
| mixed（两提示词 ×2） | cpu / auto / vulkan | 各 256/256 | 各 256/256 |

### ② CPU SIMD

- 线性层走 `crate::ops::nn::Linear`（共享 SIMD），softmax 走 `crate::ops::softmax_inplace`；无手写标量回退路径（`crate::ops::scalar_mode()` 仅为诊断开关）✓
- 量化档与 F32 的像素差属量化误差，按误差指标报告；`MODEL_LIST.md` 备注已写明「量化会改变部分颜色」✓

### ③ 多权重分发

- 单 GGUF 含 CLIP ViT-B/32 文本塔 + 双向去噪器 + 512 色调色板 + tokenizer；组件缺失报错指名道姓：
  - `expected a Tessera-small GGUF with the CLIP ViT-B/32 text tower`
  - `Tessera-small requires {name}`（逐张量指名）
  - `Tessera batch size must be 1..=16`、`prompt exceeds 32768 bytes`
- 九档权重齐备并在本机实跑：F32 / F16 / BF16 / Q8_0 / Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K ✓
- 转换器 `tools/converter/tessera/convert.py` 校验 EMA / CLIP 权重与配置 SHA256 ✓

### ④ CPU ↔GPU 自动分发

| 策略 | denoiser 投影 | 输出 vs 作者参考 | 墙钟（F32 / 4 步 + 1 polish / 2 张 / 8 线程） |
| --- | --- | --- | --- |
| cpu | cpu=1148 vulkan=0 | 256/256 | 7.77 s |
| auto | cpu=0 **vulkan=1148** | 256/256 | 4.01 s |
| vulkan | cpu=0 **vulkan=1148** | 256/256 | 3.96 s（**1.96×** vs CPU） |

- 设备：`Intel(R) Graphics (MTL)`（`int8 dot product: supported, shader f16: supported`）
- 白名单 ≠ 能力：auto/vulkan 确有设备投影计数，且三档输出与参考一致 ✓
- 作者侧同项数字来自 M3 Max（F16 / 16 步 / 1 张：CPU 4.475 s、Auto 3.065 s、Vulkan 3.085 s，1.46×）—— 机器与规格不同，仅作方向对照

### ⑤ 共享算子 / 共享配置影响面

`src/vulkan/ops.rs` 三处改动：

1. `require_online_attention` 由私有改 `pub(crate)`（供 tessera 设备路径调用）
2. `build_operator_pipelines`：在**无 `shaderFloat64`** 的设备上，把 `PIVO_ATTENTION` 与 Nemotron SSM / MoE 一样降级为占位 shader
   → **修掉一个真 bug**：改动前，PiVo 的 F64 attention shader 会让**整个共享 Vulkan 初始化**在无 F64 设备上失败（连带其它模型的设备路径全废）；现在只有 PiVo 自己被拒
3. `PivoRuntime::new` 增加 F64 运行时门禁（明确报 `PiVo attention requires shaderFloat64`）；`AttentionRuntime` 的 online-attention 录制下沉到 `Qwen3Ops` 并新增张量长度校验

影响面证据：

- 5 个既有 `AttentionRuntime` 调用方（`audio8` / `embeddinggemma2` / `idol` / `minicpmv` / `qwen3-vision`）与 `src/app/text/` 的 diff **为空** ✓
- PiVo F32 三档 WAV 指纹在 `origin/main` 与「合并后分支」上**逐位相同**：
  cpu/auto `6d0d590d51b5bc64deb6977186555441679547344c5b48793247c545aadab09d`，vulkan `5efe87a86564f2a52755b43d33bbaab5c7c532e050410f1dbfb4d06205e155ee` ✓
- 本机支持 `shaderFloat64`（PiVo `--compute vulkan` 正常出图）→ 新门禁在本机惰性；行为变化仅发生在无 F64 设备上，且是「共享初始化失败 → 仅 PiVo 明确拒绝」的**改善**

## 三、局部重绘与调色板专项（评审中断处）

### 调色板语义核对（`src/models/tessera/palette.rs`）

| 检查 | 结果 |
| --- | --- |
| Rust 现算 OKLab(f64→f32) vs GGUF 存的 `palette_lab` | 最大绝对差 **0.000e+00**（完全相同）✓ |
| 最近邻规则（Rust / 作者 `nearest_index` / 两套 lab）×4000 随机 RGB | **0 处分歧** ✓ |
| alpha 127 → 透明(0)；alpha 128 → 不透明黑(1) | 与作者 `quantize_rgba` 一致 ✓ |
| 显式 id 是否原样保留 | 是（`Pixel::Id(id) => id`）；`id 15` 的 RGB `[21,17,28]` 反查仍得 15 ✓ |
| id 0（透明）与 id 1（纯黑）并存 | 与作者「透明项不参与最近邻」一致 ✓ |

→ 评审中断时怀疑的「保留像素与指定 ID 对不上」**不成立**：id 路径原样保留；只有 RGBA 路径走最近邻，而调色板里有近似同色项（如 id 1 `[0,0,0]` 与 id 2 `[0,0,2]`），RGBA 反查存在歧义（作者实现同样如此）。

### 局部重绘端到端（`tools/oracle/tessera/inpaint.py`）

画布含 alpha 127/128 边界、不透明黑与任意 sRGB，5 步 + 2 步 polish，seed 73：

```
kept=156  kept_match_input_palette=156  generated=100  generated_match_reference=100  total_match_reference=256
```

→ 156 个保留像素全部匹配输入的调色板量化结果，100 个重绘像素全部与作者 `TesseraPipeline.inpaint` 一致，**总计 256/256** ✓（脚本退出码 0）

### 批量生成与逐步预览（`tools/oracle/tessera/batch.py`）

三档策略 × 两用例，全部预览与终图 256/256 一致（见 ①表）；SSE 顺序、阶段、索引、结束事件、非流式一致性、重复提示词的 CLI 文件逐字节一致均已核对 ✓

## 四、文档同步

| 文件 | 状态 |
| --- | --- |
| `docs/MODEL_LIST.md` | 新增一行；备注列用 `√；支持 RGBA 透明像素，量化会改变部分颜色。模型许可证 CC BY-NC 4.0。` —— 符合仓库 `√；` 约定 ✓ |
| `docs/develop/SUPPORTED_MODELS.md` | 新增一行 ✓ |
| `tools/oracle/tessera/{README,validation,device,full_steps}.md` | 新增 ✓；`shaders/manifest.sha256` 同步更新，`bash scripts/vulkan-shaders.sh check` 通过 ✓ |

**缺口**：validation.md / device.md / full_steps.md 的实测数字全部来自作者的 M3 Max，本机复测（设备分工、耗时、调色板/inpaint/batch 结论）未进文档 → 见发现 2。

## 五、回归

本机全量 `cargo test --locked --profile release-fast --features vulkan --lib` 会 **SIGILL**（#269 引入的 AVX-512 BF16 测试无运行时门禁，与本 PR 无关）→ 需 `--skip ops::kernel::{bf16,f16,f32}::avx512` 才能跑完。

| 状态 | passed | failed | ignored |
| --- | ---: | ---: | ---: |
| 分支（未合 main） | 1819 | 27 | 265 |
| `origin/main` 基线 | 1881 | 23 | 273 |
| **分支 + 合并 main** | **1890** | **22** | 276 |

- 未合并时分支多出的 6 条失败全在 `breeze`/`clm`/`media` —— 本 PR **完全没碰**这些模块，是 main 的 `0bdbc064`（#265）修好了它们 → 属「落后 main」而非本 PR 引入
- 合并后与 main **逐名对比：本 PR 引入的回归 = 0** ✓
- `q8_downsample_preserves_channel_tap_order_and_streaming_carry` 在 main 上单跑通过 → 已知并行 flake（TODO-062 记录过）
- 合并冲突 2 处（`src/main.rs` 的 USAGE 文本、`src/vulkan/ops.rs` 的注释），与作者 11/29 记录的完全相同；已按「两边都保留 / 取更准确的一侧」解决

## 五点五、量化档误差的宿主 ISA 依赖（本次评审的核心发现）

作者的全部量化档数字都来自 **Apple M3 Max（ARM64/NEON）**。本机是 **Intel x86 + AVX2/FMA**。
同样用「作者同档 PyTorch 参考」（由作者 Space 的实现 + gguf-py 独立反量化生成）对照：

| 格式 | 后端 | 本机 x86：相同像素 / RMSE / alpha IoU | 作者 M3 Max：同格 |
| --- | --- | --- | --- |
| F16 | cpu / auto | 256/256 · 0.000 · 1.0000 | 256 · 0.000 · 1.0000 |
| Q8_0 | cpu | 246/256 · 14.937 · 1.0000 | 244 · 13.570 · 1.0000 |
| Q8_0 | auto | 243/256 · 12.112 · 1.0000 | 254 · **0.629** · 0.9938 |
| Q4_0 | cpu | 207/256 · 31.763 · 0.9765 | 203 · 23.408 · 0.9647 |
| **Q4_0** | **auto** | **148/256 · 53.685 · 0.8198** | **198 · 27.950 · 0.9647** |
| Q4_K | cpu | 186/256 · 57.425 · 0.9851 | 233 · 24.215 · 1.0000 |
| Q4_K | auto | 195/256 · 20.760 · 1.0000 | 214 · 18.777 · 0.9848 |
| Q6_K | cpu | 194/256 · 28.710 · 0.9503 | 134 · 57.521 · 0.8452 |
| Q6_K | auto | 245/256 · 18.303 · 0.9938 | 235 · 16.293 · 0.9815 |

同一台 x86 机器上，**把 main 的新提交合进来前后**的 Q4_0 设备档：

| 状态 | 相同像素 | RGB RMSE | alpha IoU |
| --- | ---: | ---: | ---: |
| PR 头 `111039bc` | **219/256** | 21.776 | 0.9709 |
| PR 头 + 最新 main | **148/256** | 53.685 | **0.8198** |

**根因**（在 main 侧，不在本 PR）：`cc484bad`（#256 SenseNova）改了 Q4_0 的两处实现 ——

- `src/ops/kernel/q4_0/avx2.rs`：累加从 `cvtepi8_epi16` + `madd_epi16` 换成 `maddubs_epi16` + `madd_epi16`（CPU 侧舍入变化）
- `src/vulkan/ops.rs`：新增 **x86 主机快路径** `if format == GpuWeightFormat::Q4_0 && crate::ops::has_avx2_fma()`（激活缩放前置到 FMA 之前）

该快路径在 ARM 上不触发 ⇒ **作者在 M3 Max 上重测也发现不了这个差异**；CI 的 `x86 dispatch regressions` 只跑过滤后的测试集合、不跑需要真实权重的 tessera oracle ⇒ 也盖不住。

后果：文档里「九档 × 三策略全过」的结论**不具备普适性** —— 量化档的误差逐档位 × 逐设备都不同（Q8_0 auto：作者 RMSE 0.63 vs 本机 12.11；Q4_K cpu：作者 233/256 vs 本机 186/256；Q6_K cpu：作者 134/256 vs 本机 194/256）；且合并 main 后 Q4_0 设备档的 alpha IoU 掉到 0.82（透明区域本身都对不上，对 16×16 sprite 是结构级差异）。

F16 档在任何设备上都是 256/256 零误差 ⇒ **设备路径本身没问题，问题只在量化档 × 宿主的组合**。

## 六点五、本次评审已直接修掉的问题（本地提交，未推送）

审阅过程中又查出三处与 `--preview-dir` 相关的问题，已在本地改掉：

| # | 级别 | 位置 | 问题 | 修法 |
| --- | --- | --- | --- | --- |
| A | 建议（UX） | `src/app/diffusion.rs` 的 tessera 预览回调、`src/models/tessera/mod.rs` | 预览文件没有存在性预检：预览名由 `--out` 决定，同一预览目录重跑时在**采样第 0 步**的回调里才失败，且报底层 errno（`Publish output to …: File exists (os error 17)`）；而最终输出是**跑模型之前**预检、报 `Output already exists: …` | ① 写出前做同样的存在性检查、同样措辞，`--overwrite` 时跳过；② 在加载模型**之前**预检「采样器必定会写」的那几步（首个解码步 + 全部 polish 步），让重跑在 **7 ms** 内失败而不是等模型加载完 |
| B | 建议（文档） | `src/main.rs` 的 `USAGE`、`tools/oracle/tessera/README.md`、`docs/develop/SUPPORTED_MODELS.md` | `--preview-dir` 的语义没写进用户可见文档：**预览是每步每像素的最高概率颜色（argmax），终图是按置信度逐步提交的采样颜色**，两者不一定相同；且 `--overwrite` 没被记录 | usage 行补语义与 `--overwrite`；README 补「预览名由 `--out` 决定 / 默认不覆盖 / `--overwrite` 才覆盖」；SUPPORTED_MODELS 行补预览语义 |
| C | 建议（仓库层面，不在本 PR 修） | `src/app/cli/options.rs::dreamx_cli_options` | **`--overwrite` 的可用性按模型分派路径而异**：tessera 的分派在 `src/main.rs` 早于 `dreamx_cli_options()` 的校验 → tessera 接受 `--overwrite`；而 PiVo 走那条路径 → 报 `--overwrite requires --dreamx`。也就是说「DreamX 专属」的约束只对经过该函数校验的模型生效 | 记为仓库层面的问题，不在本 PR 夹带；建议后续把该校验移到 `validate_cli_options` 或按模型统一 |

### A 的实现要点（为什么不能简单地「检查所有候选路径」）

采样器会在**所有像素都提交之后跳过该解码步**（`src/models/tessera/sampler.rs:372`），因此实际写出的预览数可能少于
`steps + polish_steps`。实测：4 步 + 1 polish + 一个含 2 个待生成像素的画布 → 只写出 3 张预览。
所以「把 `steps × count` 个候选路径全查一遍」会**误报**（用户根本没打算覆盖那些文件）。

现在的做法是只预检**采样器必定会写**的步：

- 首个解码步（当画布仍有待生成像素时必定会写；画布全已知时解码步被跳过 → 不查）
- 全部 polish 步（始终会写）

为此在模型层加了一个小的公开判定 `tessera::has_masked_pixels`（`src/models/tessera/mod.rs`），
并配了单测 `models::tessera::tests::masked_pixels_follow_the_initial_canvas`。

实测行为：

| 场景 | 结果 |
| --- | --- |
| 干净目录首次跑 | 正常，8 张预览（4 步 × 2 张） |
| 同一目录重跑 | **7 ms** 失败：`Output already exists: …/prev/sprite-step-000-000.png`（模型未加载） |
| 删掉最终输出、保留预览目录再跑 | 同样 7 ms 失败，措辞与最终输出一致 |
| 加 `--overwrite` | 正常覆盖 |
| 全已知画布（解码步跳过）+ 目录里有旧 `step-000` 文件 | **不误报**（那一步本来就不会写）；polish 步的冲突则正确报出 |
| 含 `null` 的画布 | 正常跑，3 张预览（解码步按提交进度跳过） |

## 七、发现清单（按严重度）

| # | 级别 | 位置 | 问题 | 建议 |
| --- | --- | --- | --- | --- |
| 0 | **必须做（合入前）** | 分支与 main 的关系 | GitHub 判定 `mergeable_state=dirty`：**与 main 有冲突**，不能直接合 | 合 `origin/main`；冲突点只有两处：`src/main.rs` 的 USAGE 文本（双方各加一段 → 两边都保留）、`src/vulkan/ops.rs` 第 3917 行附近注释（取「recorders and runtimes」两边都准确）。合后实测 **1890 passed / 22 failed**，与 main 逐名对比**本 PR 引入的回归 = 0** ✓ |
| 1 | **必须改（文档/结论）** | `tools/oracle/tessera/validation.md`、`device.md`、`full_steps.md`、`docs/MODEL_LIST.md` | **量化档的误差依赖宿主 ISA，而文档只有 ARM 一台机器**：Q4_0 设备档在作者 M3 Max 上是 198/256（IoU 0.96），在本机 x86 上合并 main 后只有 **148/256（IoU 0.82）**；Q8_0/Q4_K/Q6_K 的误差在两台机器上也各差各的。作者在 M3 Max 上重测**看不到**这个差异，CI 也盖不住 | ① 在 x86 上重测九档并把 ISA 相关性写进文档；② `MODEL_LIST.md` 备注不能只写「量化会改变部分颜色」，要写明**量化档 CPU 与设备输出不同、且随宿主 ISA 变化**；③ 量化档不宜给无条件 `√` |
| 2 | 必须改 / 需上游确认 | `tools/oracle/tessera/reference.py::load_packed` | 对 transformers 版本硬依赖：脚本把 GGUF 的 `text_model.*` 前缀剥掉后喂 `CLIPTextModel`；作者 pin 的 5.22.2 里键**无前缀**，4.52.1 的键**带前缀** → `strict=True` 直接抛 `Missing key(s) ... text_model.embeddings...` → `reference.py` / `batch.py --reference` / `endpoints.py --reference` 在 4.52.1 下全跑不了。报错信息完全看不出是版本问题 | 脚本按两种前缀兼容（推荐），或在报错里点明版本要求 |
| 3 | 建议 | `tools/oracle/tessera/validation.md`、`device.md`、`full_steps.md` | 其余实测数字也只有 M3 Max 一台机器；本机（Intel MTL）复测的设备分工（cpu=0/vulkan=1148）、耗时（CPU 7.77 s → Vulkan 3.96 s，1.96×）、调色板 0 分歧、inpaint 256/256、batch 三档 256/256 都未进文档 | 补一段「2026-12-02 Intel NUC 复测」小节 |
| 4 | 建议（非本 PR 引入） | `src/vulkan/ops.rs` / `shaders/manifest.sha256` | `origin/main` 上 `vulkan::ops::tests::operator_indices_match_shader_modules` **失败**（#281 引入的算子/着色器索引与清单不一致），合并本 PR 后仍失败 | 单独修 #281 的索引或清单 |
| 5 | 建议（环境） | `src/ops/kernel/{bf16,f16,f32}/avx512.rs` | 本机全量库测试 SIGILL（AVX-512 无运行时门禁），任何人在这台机器跑全量 `--lib` 都会被中断；CI 只跑过滤集合所以显示全绿 | 给这批测试加 `has_avx512bw()` 门禁（或标 `ignored`） |
| 6 | 建议（后续抽象） | `src/app/diffusion.rs` | 已聚合 10 个模型专属 `run_*_cli`（2004 行），本 PR 新增第 10 个；未新增 app 文件、未加 arch 分支（未加剧），但抽象信号已成立 | 后续统一抽象，勿在本 PR 内夹带 |
| 7 | 信息 | 分支状态 | 落后 `origin/main` 5 个提交；不合并时分支自身有 6 条测试失败（`breeze`/`clm`/`media`，已被 main 的 #265 修掉） | 作者合 main 后再推 |

## 复现命令（本机）

```sh
# 构建（分支已合 main 的本地 worktree）
CARGO_TARGET_DIR=<repo>/target cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server

# 调色板语义（对照作者的 Palette / quantize_rgba）
PY=<repo>/models/tessera-small/.venv/bin/python   # transformers==5.22.2（作者的 pin）
# 局部重绘：kept 156/156、generated 100/100、total 256/256
$PY tools/oracle/tessera/inpaint.py <ASSETS> <repo>/target/release-fast/rust-model-inference <ASSETS>/parity/inpaint
# 批量 + SSE（三档各 256/256）
$PY tools/oracle/tessera/batch.py <ASSETS> <ASSETS>/parity/batch --reference --fmt f32
for pol in cpu auto vulkan; do
  $PY tools/oracle/tessera/batch.py <ASSETS> <ASSETS>/parity/batch --fmt f32 \
    --bin-dir <repo>/target/release-fast --policy $pol
done
# 回归（本机需跳过 AVX-512 内核模块）
cargo test --locked --profile release-fast --features vulkan --lib -- \
  --skip ops::kernel::bf16::avx512 --skip ops::kernel::f16::avx512 --skip ops::kernel::f32::avx512
```
