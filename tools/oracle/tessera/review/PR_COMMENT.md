# 复制这段贴到 PR #273 的评论框

---

## 先给解法：与 main 的冲突我已经解好了（可 fast-forward）

main 已经前进 21 个提交，PR 与 main 冲突 **16 个文件**。我把合并做完并逐个解决了冲突，
提交在 `Liyulingyue/rust-model-inference` 的 `codex/tessera-merge-main`（`7ca316a9`），
它的第一父提交就是你的分支头 `acecd592`，所以你可以直接快进：

```sh
git fetch https://github.com/Liyulingyue/rust-model-inference codex/tessera-merge-main
git merge --ff-only FETCH_HEAD
```

解法：

- 与 tessera 无关的 7 个文件直接取 main（`ci.yml`、`develop/TODO.md`、`text/multimodal.rs`、
  `qwen35/trunk/weights.rs`、`ops/kernel/mod.rs`、`vulkan/matmul_iq.rs`、`oracle/idol/README.md`）
- tessera 碰过的 9 个文件在 main 之上重放 tessera 的改动；`src/app/diffusion.rs` 保留两边
  （main 的 `run_sensenova_u1_cli` + PR 的 `validate_rgb` / `encode_png` / `write_output_atomically`，
  PNG 写入签名不变）；`src/main.rs` 取 main 的 USAGE 段落并追加 tessera 段；
  `src/vulkan/ops.rs` 取 main 的着色器索引表（tessera 没动过那张表）
- 合并自动产生的重复：`server/api/tools.rs` 里同一个 aion 测试出现两次，删一份；
  `docs/develop/AION.md`、`docs/develop/SENSENOVA_LOOP.md` 是 main 的 #296-#298 文档重组后
  遗留的旧位置副本，删掉（内容与 main 的新位置逐字相同）

验证：`cargo check --all-targets` 零错误；`cargo fmt --check` 通过；库测试 **2035 passed / 17 failed**
（main 基线 22 条 → 合并后**修好 7 条**，含 `vulkan::ops::tests::operator_indices_match_shader_modules`；
**未引入任何新失败**，唯一差异的那条 gemma4 测试在纯 `origin/main` 上同样失败）；
合并前后 tessera 的输出**逐位相同**（全档 256/256，F16 零误差）。

---

先说结论：**代码和数值层面我没找到硬缺陷**。F32 三策略逐像素对齐你的参考、inpaint 156/156 保留 + 100/100 重绘、调色板与作者 `Palette`/`quantize_rgba` 零分歧、Auto ≡ Vulkan 逐位相同、合并 main 后**本 PR 引入的回归 = 0**。共享改动还顺手修掉了 PiVo 的一个真 bug（无 F64 的设备上整个共享 Vulkan 初始化被 PiVo shader 拖死）。

下面是必须处理的三项，外加一个我已经写好的修复。

## P0 必做：与 main 冲突，现在合不进去

GitHub 判定 `mergeable_state=dirty`。冲突只有两处，我的解法（已编译通过、1891 passed / 22 failed）：

| 位置 | 冲突 | 解法 |
|---|---|---|
| `src/main.rs` 的 USAGE | 双方各加一段 | 两边都保留（Idol + Tessera） |
| `src/vulkan/ops.rs` 3917 行附近注释 | 双方各改一句 | 取「recorders and runtimes」，两边都准确 |

合完实测与 `origin/main` 逐名对比：**本 PR 引入的回归 = 0** ✓

## P1 必改：量化档的误差依赖宿主 ISA，而文档只有 M3 Max 一台机器

我用「作者同档 PyTorch 参考」在你的 M3 Max（ARM64）和本机（Intel x86 + AVX2/FMA）上对照：

| 格式 | 本机 x86：相同像素 / RMSE / alpha IoU | 你的 M3 Max：同格 |
| --- | --- | --- |
| F16 | 256/256 · 0.000 · 1.0000 | 256 · 0.000 · 1.0000 ✓ |
| Q8_0 cpu | 246/256 · 14.937 · 1.0000 | 244 · 13.570 · 1.0000 |
| Q8_0 auto | 243/256 · 12.112 · 1.0000 | 254 · **0.629** · 0.9938 |
| Q4_0 cpu | 207/256 · 31.763 · 0.9765 | 203 · 23.408 · 0.9647 |
| **Q4_0 auto** | **148/256 · 53.685 · 0.8198** | **198 · 27.950 · 0.9647** |
| Q4_K cpu | 186/256 · 57.425 · 0.9851 | 233 · 24.215 · 1.0000 |
| Q4_K auto | 195/256 · 20.760 · 1.0000 | 214 · 18.777 · 0.9848 |
| Q6_K cpu | 194/256 · 28.710 · 0.9503 | 134 · 57.521 · 0.8452 |
| Q6_K auto | 245/256 · 18.303 · 0.9938 | 235 · 16.293 · 0.9815 |

同一台 x86 机器上，**合并 main 前后**的 Q4_0 设备档：

| 状态 | 相同像素 | RGB RMSE | alpha IoU |
| --- | ---: | ---: | ---: |
| PR 头 `111039bc` | **219/256** | 21.776 | 0.9709 |
| PR 头 + 最新 main | **148/256** | 53.685 | **0.8198** |

**根因在 main 侧**（不是这个 PR）：`cc484bad`（#256）改了 Q4_0 的两处实现 ——

- `src/ops/kernel/q4_0/avx2.rs`：累加从 `cvtepi8_epi16` + `madd_epi16` 换成 `maddubs_epi16` + `madd_epi16`
- `src/vulkan/ops.rs`：新增 **x86 主机快路径** `if format == GpuWeightFormat::Q4_0 && crate::ops::has_avx2_fma()`（激活缩放前置到 FMA 之前）

该快路径在 ARM 上不触发 ⇒ **你在 M3 Max 上重测也发现不了这个差异**；CI 的 `x86 dispatch regressions` 只跑过滤后的测试集、不跑需要真实权重的 tessera oracle ⇒ 也盖不住。

`IoU 0.82` 意味着**透明区域本身都对不上**（Q4_0 设备档的透明像素 113 vs CPU 档 90），对 16×16 sprite 是结构级差异。

F16 档在任何设备上都是 256/256 零误差 ⇒ **设备路径本身没问题，问题只在「量化档 × 宿主 ISA」的组合**。

**请求**：

1. 在 x86 上重测九档，并把 ISA 相关性写进 `validation.md` / `device.md` / `full_steps.md`
2. `docs/MODEL_LIST.md` 的备注不能只写「量化会改变部分颜色」，要写明**量化档 CPU 与设备输出不同、且随宿主 ISA 变化**
3. 量化档不宜给无条件 `√`

## P2 必改：oracle 对 transformers 版本硬依赖，且报错误导

`tools/oracle/tessera/reference.py::load_packed` 把 GGUF 的 `text_model.*` 前缀剥掉后喂 `CLIPTextModel`。你 pin 的 5.22.2 里键**无前缀**，4.52.1 的键**带前缀** → `strict=True` 直接抛：

```
Missing key(s) in state_dict: text_model.embeddings.position_embedding.weight, ...
```

报错完全看不出是版本问题 → `reference.py` / `batch.py --reference` / `endpoints.py --reference` 在 4.52.1 下全跑不了。

**请求**：脚本按两种前缀兼容（推荐），或在报错里点明版本要求。

## P3 顺带发现（不是这个 PR 的锅，但 review 得报）

- `origin/main` 上 `vulkan::ops::tests::operator_indices_match_shader_modules` **失败**（#281 引入的算子/着色器索引与清单不一致），合并本 PR 后仍失败
- 本机全量 `cargo test --lib --features vulkan` 会 **SIGILL**（AVX-512 BF16 测试无运行时门禁）；CI 显示全绿只是因为它只跑过滤集合
- `src/app/diffusion.rs` 已聚合 10 个模型专属 `run_*_cli`（2004 行），本 PR 新增第 10 个 —— 抽象信号成立，但本 PR 未加剧（没加 app 文件、没加 arch 分支）

## 我已经写好的修复（可直接取用）

审阅 `--preview-dir` 时查出三处问题，已写成一个提交：

1. **预览文件没有存在性预检**：预览名由 `--out` 决定，同一预览目录重跑时在采样第 0 步的回调里才失败，还报底层 errno `Publish output to …: File exists (os error 17)`；而最终输出是**加载模型之前**预检、报 `Output already exists`。现在写出前做同样的检查、同样措辞，并在加载模型之前预检「采样器必定会写」的那几步 → 重跑从「加载模型 + 采样一步后失败」变成 **7 ms 内失败**。
   （不能简单地检查所有候选路径：采样器会在所有像素提交后跳过该解码步，实测 4 步 + 1 polish + 含 2 个待生成像素的画布只写出 3 张预览，全查会误报。为此在模型层加了 `has_masked_pixels` 判定。）
2. **`--preview-dir` 语义没写进用户可见文档**：预览是每步每像素的 argmax 颜色，终图是按置信度逐步提交的采样颜色，两者不一定相同；`--overwrite` 也没被记录。usage / oracle README / SUPPORTED_MODELS 三处补齐。
3. `--overwrite` 的可用性按模型分派路径而异（tessera 接受、PiVo 报 `requires --dreamx`）—— 仓库层面问题，我没夹带进这个 PR。

取用方式（在**合完 main** 之后）：

```sh
git fetch gouzil codex/tessera-preview-fix
git cherry-pick a4756e73
```

或者直接在 GitHub 上开 PR：base `codex/tessera-small` ← head `codex/tessera-preview-fix`（diff 只有 5 个文件）。

验证：1891 passed / 22 failed，失败名单与 `origin/main` 逐名一致（**本次改动引入的回归 = 0**）；F16 设备档仍与你的参考 256/256 逐像素相同。

## 我这边实测通过的部分（供你判断可信度）

| 项 | 结果 |
| --- | --- |
| F32 三策略 × 两用例的预览与终图 | 全部 **256/256** 对你的参考 |
| inpaint | kept **156/156**、generated **100/100**、total **256/256** |
| 调色板 | 现算 OKLab vs 你的 `palette_lab` 差 **0.000e+00**；4000 随机 RGB **零分歧**；alpha 127→0 / 128→1；显式 id 原样保留 |
| 设备分工 | auto/vulkan 均 **cpu=0 / vulkan=1148**（F16 1840/0）；**Auto ≡ Vulkan 逐像素相同**（所有档位） |
| 无驱动时 | Auto 明确回退（与正常 CPU **256/256 逐像素相同**）、严格 `--compute vulkan` 明确报错 |
| 性能（F32 / 4 步 + 1 polish / 2 张 / 8 线程） | CPU **7.77 s** → Auto 4.01 s → Vulkan **3.96 s**（1.96×） |
| batch / SSE | cpu·auto·vulkan × repeat·mixed 各 10 预览 + 2 终图 → 全 **256/256** |
| 共享改动对 PiVo 的影响 | main 与本分支三档 WAV **逐位相同** ✓ |

## 复现命令

```sh
# 设备矩阵（本机 Intel MTL）
for fmt in f16 q8_0 q4_0 q4_k q6_k; do
  for pol in cpu auto vulkan; do
    target/release-fast/rust-model-inference \
      --model models/tessera-small/tessera-small-$fmt.gguf --compute $pol --threads 8 \
      --prompt 'golden crown with blue gems' --seed 0 --steps 16 \
      --out out/$fmt-$pol.png
  done
done

# 作者同档参考（需 transformers 5.22.2）
models/tessera-small/.venv/bin/python tools/oracle/tessera/reference.py \
  models/tessera-small models/tessera-small/parity/$fmt --default-sample
```

## 关于 `MODEL_LIST.md` 备注列

按仓库惯例用半角 `√` / `√；<补充>`：

```
√；量化档会改变部分颜色，同 seed 下 CPU 与设备输出不同，且误差随宿主 ISA 变化（本机 x86 Q4_0 设备档 148/256、alpha IoU 0.82；作者 M3 Max 198/256、0.96）。
```

---
