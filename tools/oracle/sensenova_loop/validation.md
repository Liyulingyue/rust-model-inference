# SenseNova Loop Preview historical validation

This records the earlier Preview runs. Current release/precision coverage is in
[release-validation.md](release-validation.md); unsupported-format statements below
describe the implementation at the recorded date.

The release work corrected SenseNova's GDN normalization to add epsilon inside
the squared norm on both CPU and Vulkan. That correction also applies to
Preview; the historical full-model Preview runs below predate it and have not
been repeated. Release evidence does not certify the updated Preview checkpoint.

Validation date: 2026-11-03 (Asia/Shanghai). Base: `afed6d48b`.
The original adaptation at `5937066` was an experimental F32 CPU
implementation: CPU and Auto deliberately used the same CPU kernels, and
strict Vulkan was rejected. The GPU extension below supersedes that routing
behavior; the original numerical records remain CPU evidence.

## Source and environment

- ModelScope `SenseNova/SenseNova-Loop-9B-Preview`, revision
  `4945891aba37ed2acfdb0119f5e0db224d04e20d`.
- Every downloaded source file was checked against the sizes and SHA256 in
  [source-manifest.json](source-manifest.json), including the MTP shard needed
  by the official loader. MTP is not exported or executed.
- Config SHA256:
  `3069b497e0a9ba70b1f74561831cbab0df0ccc4247f3ae106054c1632360ef51`.
- Official modeling source SHA256:
  `26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b`.
- AMD EPYC 9334, x86_64 Linux 6.8.0-147-generic, 16 inference threads.
  The shared container has a 16 CPU quota and 59,055,800,320-byte memory limit;
  the host's advertised 503 GiB is not the usable memory allowance.
- Rust 1.99.1, PyTorch `2.9.1+gitff65f5b`, transformers 5.12.0,
  numpy 2.5.4, safetensors 0.8.0, Pillow 13.0.0.
- Rust tools/dependencies and Python environment live under the remote
  repository's `target/` and `.venv/`. No system package or shell-rc change.
- Source and GGUF weights stayed on the SSH host. Initial downloads used a
  streaming SSH pipe; later downloads went directly from ModelScope to the
  host. No weight file was written on the Mac.

The actual source matrices are F32 despite the config's BF16 declaration.
The converter preserves that precision and produces an F32 text GGUF and F32
projector. Text quantization/BF16 export is intentionally unsupported.

## Numerical method

The reference is the pinned, unmodified official remote-code model, evaluated
with F32, eager CPU attention and KV caching. The fixture runner captures all
56 layer visits independently. The native implementation shares the 32
physical weight sets but allocates independent attention, convolution and SSM
state for every visit.

Tokenizer IDs (plain and rendered prompts) and greedy token IDs must match
exactly. Floating-point states and logits must be finite, have the expected
shape/count, and pass both predeclared gates:

```text
max_abs <= 1e-3 + 1e-4 * max(abs(reference))
RMSE    <= 1e-5 + 1e-4 * RMS(reference)
```

No bitwise PyTorch claim is made for SIMD reductions, exp/sigmoid, Sinkhorn,
normalization or other floating-point arithmetic. The owned-versus-borrowed
F32 storage regression does check exact bits because it runs identical native
arithmetic over identical values.

Text fixtures cover an eight-token English decode, a Chinese prompt and
Unicode combining characters, whitespace and an explicit special token.
The image fixture is a 256 × 256 solid-blue PNG, followed by three greedy
tokens; its visual projection is compared separately. This image needs no
resize, so it does not establish PIL/native interpolation equivalence for
arbitrary image sizes.

| Run | Floating-point checks | Failed | Tokenizer/greedy |
| --- | ---: | ---: | --- |
| Text, CPU | 570 | 0 | Exact |
| Text, Auto | 570 | 0 | Exact |
| Single image, CPU | 172 | 0 | Exact |
| Single image, Auto | 172 | 0 | Exact |

Both policies produced `[9419, 0, 2500, 513, 488, 3604, 3242, 30]`
(`Hello! How are you doing today?`), `[109430]` (`您好`) and `[34]` (`C`).
All 3,258 text CPU/Auto binary trace records are identical to each other. This
does not imply bitwise equivalence to the official PyTorch implementation.

For both policies the largest logits max-absolute error is
`4.3392181396484375e-5`. The checkpoint with largest relative RMSE is English
step 0 logits: RMSE `7.859274640026298e-6`, relative RMSE
`3.756516677552462e-6`, cosine `0.9999999999929948`. Across text layer states
the largest absolute error is `4.6539306640625e-4`; every checkpoint passes
both scale-aware gates.

Measured CPU/Auto peak RSS was 31,447,020 / 31,445,312 KiB (about 30 GiB).
The measurement uses Python `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss`.
These are fixture-run observations, not general memory limits or benchmarks.

Exported artifacts (remote only):

| File | Bytes | SHA256 |
| --- | ---: | --- |
| `SenseNova-Loop-F32.gguf` | 35,838,774,368 | `593418b76e009467ff6fac197fe034a05c0fdfbeb4fcd98ea1f78d33d9d6904e` |
| `mmproj-SenseNova-Loop-F32.gguf` | 1,824,061,376 | `0e80bc1260d84e8b8821bdea983d85495c018c93f61ff90f9108ef25c1820856` |

The image run generated `[1919, 2099, 369]` (`The image is`) on both sides.
Its vision projection has max-absolute error `2.17437744140625e-4`, RMSE
`1.6856149465683227e-6`, and relative RMSE `1.0483531997574643e-5`.
Across its 56 visits and three generation steps, the largest state error is
`0.019773483276367188`; the largest relative RMSE is
`7.608416791464315e-5` at visit 54 during prefill. These large-magnitude mHC
states pass the same predeclared scale-aware gates. Final logits max-absolute
error is at most `5.030632019042969e-5`. All 5,023 image CPU/Auto native binary
trace records match each other. Image fixture peak RSS was 31,551,200 /
31,553,768 KiB for CPU/Auto.

## Interface checks

The CLI/server commands in README were run with 16 threads and a 512-token
context limit. HTTP used `127.0.0.1:18081`, non-streaming JSON, temperature 0
and `enable_thinking:false`. The image chat included a system turn
`Answer concisely.` before the image-bearing user turn.

| Entry | Observed result |
| --- | --- |
| CLI text, `Hello!`, 8 tokens | `Hello! How are you doing today?` |
| CLI single image, 3 tokens | Successful generation |
| Strict `--compute vulkan` | Nonzero exit with the SenseNova CPU-only reason |
| HTTP text chat, 8 tokens | HTTP 200; same text as CLI |
| HTTP image chat, 3-token cap | HTTP 200; `Blue.`, then EOS after 2 tokens |
| CLI/HTTP ordinary text JEV | Both pass; maximum probability difference 0 |
| CLI/HTTP grouped text JEV | Both pass; maximum probability difference 0 |
| CLI/HTTP single-image JEV | Both pass; maximum probability difference 0 |
| HTTP grouped-image JEV | HTTP 200; finite normalized probabilities, blue selected |
| CLI grouped-image JEV | Existing explicit single-question-only rejection |

All JEV requests used context `The image is blue.`, question `What color?`,
and options `blue`, `red`. CLI grouped text used `--jev --jev-multi`.
HTTP ordinary requests used
`{"context":"The image is blue.","questions":[{"text":"What color?","options":["blue","red"]}]}`;
grouped requests used `mode:"multi_select"` and one group labeled `pair_1`
with the same options. Image requests added the PNG as an `image_url` data URL.
The tested endpoints were `/v1/jev/score`, `/v1/jev/grouped`, `/v1/jev/image`
and `/v1/jev/image_grouped`. The grouped-image probability for blue was
`0.9999896287918091`; this is an interface smoke result, not a quality score.

## Regression checks

The default release-fast library suite was run before and after the change:

| Revision | Passed | Failed | Ignored |
| --- | ---: | ---: | ---: |
| Unmodified base | 1311 | 16 | 88 |
| Reviewed implementation | 1322 | 16 | 88 |

The failure-name sets are identical. The existing failures are:

```text
models::breeze::tests::main_matrices_require_original_dtype_exact_shape_and_length
models::breeze::tests::main_source_preserves_original_bf16_and_legacy_codec_f32
models::breeze::tests::main_source_rejects_non_bf16_heads_eoi_and_norms
models::clm::tests::matches_reference_golden_vectors
models::clm::tests::rejects_wrong_embedding_width
models::dots::vocoder::tests::q8_lstm_matches_independent_gate_order_bias_and_recurrent_state
models::gemma4::trunk::tests::failed_later_gemma4_chunk_preserves_successful_prefix
models::gemma4::trunk::tests::per_layer_bf16_projection_matches_pinned_scalar_dot_bits
models::gemma4::trunk::tests::per_layer_projection_rejects_non_bf16_weight
models::gemma4::trunk::tests::per_layer_projection_rejects_wrong_bf16_storage_length
models::qwen_drive::tests::planner_scalar_fixture_matches_every_f32_word
models::yue2::tests::nar_noise_matches_torch_2_10_cpu_bits_across_tail_boundaries
ops::argmax::tests::large_random
ops::dot::tests::dot_bf16_f32_is_bitwise_stable_against_ascending_reference
ops::matmul::neon_tests::rope_neox_inplace_matches_pinned_ggml_recurrence_and_fused_rotation
ops::rope::tests::vision_rope_matches_ggml_libc_trig_bits
```

The converter/comparator Python suite has eight passing tests. These exercise
the pinned execution contract, tensor naming, invalid config,
floating-point rejection and chunked-prefill logits
selection. Rust regressions cover shared-weight/independent-cache visits,
Sinkhorn/merge, tensor shape/storage validation, projector identity, strict
Vulkan policy, context limits and borrowed F32 storage.

The CLI, server and fixture example build with
`--features parity-trace,vulkan` passed. The same feature combination's
`--lib sensenova` tests passed 8/8 (including media and vision regressions).
The shared `--lib qwen35::` regressions passed 104 tests, with 19 ignored, and
the borrowed-F32 storage regression passed. Commands and numerical reproduction
are in [README.md](README.md).
All examples also pass `cargo check --locked --profile release-fast
--features parity-trace,vulkan --examples` after completing the remote source
copy; the first attempt lacked an existing tracked example, `vk_ops_check.rs`.

`cargo +1.98.1 fmt --check` still reports formatting drift in nine existing
files (server/WeVisOne, Audio8, NEON quantization and Vulkan code). Formatting
each corresponding unmodified-base source reproduces the drift. New files and
the changed implementation hunks are formatted; unrelated base formatting was
left unchanged. `git diff --check` passes.

## Review and fixes

A self-review and a separate read-only review were completed before the final
validation. The fixes include:

- Preserve the official HF GDN `repeat_interleave` key/value-head pairing;
  existing GGUF Qwen3.5 keeps its prior modulo pairing. The first incorrect
  mapping failed all 570 text checkpoints; the corrected mapping passed them.
- Separate physical weight indices from visit cache indices.
- Check matching projector identity and fail unsupported model loading at
  startup, rather than deferring it to an unsupported HTTP runtime.
- Use the actual user turn for HTTP image insertion and the M-RoPE text
  continuation position for decoding.
- Select the existing interleaved T/H/W M-RoPE operator for SenseNova's
  attention. The previous contiguous layout first diverged at physical
  attention layer 3 for images; equal text axes had hidden this difference.
- Honor CLI Jinja templates and configured context limits.
- Borrow aligned little-endian F32 mmap weights, with checked owned fallback,
  instead of copying the entire model for each runtime/JEV view.
- Preserve F32 patch weights and GELU in the vision encoder for SenseNova.
  The shared legacy F16 GELU path initially failed the image projection gate
  (max absolute error `0.144288`, RMSE `8.495799e-4`). The fix leaves the
  existing GGML model arithmetic unchanged. A separate official vision-only
  run reproduced the original full-image reference projection bit for bit.
- Pack patch weights and pixels in source C/T/H/W order and contract both
  frames in one existing F32 dot kernel, reducing the roundoff propagated
  through the repeated language layers.
- Compare the final prompt logits at the cumulative row boundary, ignoring
  intermediate logits emitted by chunked prefill; attach each chunk's logits
  to its last row when flushing token-major traces.

The independent reviewer reported no remaining critical/important findings;
the reviewer did not independently rerun the remote numerical checks.

## Limits

Only the pinned Preview checkpoint, source F32 text and exported F32 projector
are covered. Both temporal patch matrices must stay F32; manually encoded
dtypes for other projector matrices may be accepted by the shared loader but
are unverified. Physical GPU calibration/performance, other text quantizations,
video/audio, multiple images, MTP, long-context quality, broad image/task
quality, other platforms and performance targets have not been validated.
Resource contention from unrelated remote jobs makes these runs unsuitable as
performance benchmarks.
HTTP `usage.prompt_tokens` follows the existing server's text-token count
before native image-placeholder expansion, rather than the effective image
context length. Actual-weight regressions for other architectures were not run.


## Vulkan extension and review fixes (2026-11-03)

The decoder now records the physical execution plan on Vulkan, uploading each
physical weight once and giving every visit independent dense KV, convolution
and SSM state. mHC expansion/routing/log-Sinkhorn/merge/reduction run on device;
router weights remain F32. SenseNova uses the HF repeat-interleave GDN head
mapping and interleaved T/H/W coefficients. Existing Qwen3.5 keeps its default
head mapping and contiguous coefficients. Vision encoding remains on CPU;
Auto image requests can use the GPU decoder. The HTTP strict Vulkan runtime
retains its existing text-only contract.

The assigned container exposes only `/dev/dri/renderD130`, RADV NAVI31,
48 GiB VRAM. Strict native fixture runs failed before the first checkpoint
with `device lost / hard recovery`. An isolated source archive of the
**unmodified `5937066`** reproduced the same error with `vk_ops_check` on
ordinary Q8 operators. An existing small F32 device test also failed.
This is not a successful physical GPU run: full-size GPU parity, throughput,
VRAM residency and GPU failure/reset replay remain unverified. No GPU reset,
host reboot or another tenant's GPU/device mapping was changed.

The independent mHC test covers streams 2/4, three rows, identity and
nonidentity routing, all four modes and a separate f64 Sinkhorn reference.
The GDN test compares both default and repeat-interleave layouts against an
independent f64 scan. Both passed under llvmpipe (LLVM 20.1.2); these are
software shader correctness checks, not acceleration measurements.
A direct full-graph llvmpipe test also passed: a tiny dense+GDN model with
nonidentity mHC, shared physical layers, four independent visits, unequal
position axes, 3+2-row prefill, one-row decode and reset/replay. It compares
logits and the complete committed KV/conv/SSM shadow against CPU using
`abs_error <= 2e-4 + 2e-4 * abs(CPU)` for this small synthetic test. This is
separate from, and does not widen, the real-model oracle gates above.
Loop no longer runs the unrelated Qwen3 F16 attention-chain calibration:
its recorded dense attention is the separate Qwen3.5 F32 shader. Existing
Qwen3.5 routing retains its old gate, and activation contracts remain checked
according to weight format. Physical-visit validation, arena disjointness and
CPU-equivalent interleaved coefficient tests also passed. The final shared
Qwen3.5 regressions passed 107 tests with 19 ignored under the same software
ICD.

Auto's real-weight text fixture run encountered the queue failure, logged
`backend=Cpu`, and passed 570/570 unchanged oracle gates with exact greedy
IDs. The real-weight single-image Auto fallback passed 172/172 checks,
including the visual projection, and generated `[1919, 2099, 369]` exactly.
Text largest logits error remained `4.3392181396484375e-5`. This proves CPU
fallback parity and does not establish GPU parity. No tolerances were widened.

The three follow-up review findings are fixed:

- HTTP hybrid image input is accepted only in the final user message;
  historical images now fail explicitly instead of moving to another turn.
  System and history text are retained.
- SenseNova video generation fails before media/projector loading.
- Runtime preflight checks image count, projector presence, visual budget and
  expanded context before SSE headers and before vision encoder execution.
  Streaming and non-streaming invalid requests both return HTTP 400.

The real server was also started with Auto, the matching F32 projector and a
128-token context. Both streaming modes returned JSON HTTP 400 for an image
request requiring 181 expanded tokens and for a historical image (four
requests total); the test server was stopped afterwards. A real CLI strict
Vulkan request exited 1 with the device-loss error rather than falling back.

The related HTTP suite passed 77 tests. Dedicated expanded-context and early
video rejection tests passed. The default library baseline was 1322 passed /
16 failed / 88 ignored; after the fixes it is 1326 / 16 / 88, with exactly the
same failure-name set and no added or removed failures. The Python
converter/comparator suite passed 8 tests. Physical GPU completion remains a
required pre-merge check for this Draft PR.
The CLI, server and fixture example built with `parity-trace,vulkan`, and all
examples passed `cargo check` with the same features. Independent read-only
review found no further blocking issue; it did not independently run the
numerical checks and is not physical GPU evidence.

Existing CI maintenance was also verified: the four unchanged q4_k/q5_k/q6_k/
f16 shader binaries reproduce byte-for-byte with glslang 15.1.0, and their
stale manifest entries were refreshed without changing those binaries.
The shader `check` command passes with the CI-matching glslang 15.1.0 toolchain
on the remote host, and repository formatting passes. Mac glslang 16.6.0
accepts every manifest hash but produces different bytes for the unchanged
`softmax` shader; existing calibrated binaries were not regenerated with it.

## A second host: aarch64 with a unified-memory NVIDIA device (2026-12-08)

A review of the TODO entry that claimed the device and the CPU produce
different greedy ids repeated the fixture on an aarch64 host whose NVIDIA
device shares the host memory. The claim does not reproduce, and the run
found a different defect: the device parity trace read the arena before the
recorded commands had been submitted.

### The greedy ids agree

The Q8_0 fixture that the entry refers to is still on this host
(`target/loop-oracle-q80`, its case2 reference is `34`). Running the fixture
example on the CPU, on strict Vulkan and against the independent oracle
reference gives the same greedy ids on all three:

| Backend | Case 0 | Case 1 | Case 2 |
| --- | --- | --- | --- |
| CPU | `[9419,0,2500,628,353,7543,488,3242]` | `[109430]` | `[34]` |
| strict Vulkan | `[9419,0,2500,628,353,7543,488,3242]` | `[109430]` | `[34]` |
| independent oracle | `[9419,0,2500,628,353,7543,488,3242]` | `[109430]` | `[34]` |

The entry's recorded device sequence differs from the reference in one token
only (position 5, `1438` against the reference's `7543`). The device path
produces `7543` here.

### The trace read the previous visit

`VulkanContext::is_discrete()` is false on a device that shares the host
memory, so the operator arena is mapped host memory and there is no staging
buffer. `read_f32_region` then reads the mapping with a plain host copy,
which returns the values of the last submission. The production readbacks
submit before they read, but the per-visit trace did not, so every
checkpoint of the device trace showed the previous visit:

- 38 of the 56 visits matched the *previous* visit's reference exactly, and
  8 of those matched bit for bit;
- visit 0 and visit 1 held stale data (cosine 0.06 against every reference
  visit), and visit 4 held zeros;
- the comparison therefore reported 569 of 570 checkpoints as failures, all
  of them an artifact of the offset.

The trace now submits the recorded dispatches before it reads, and only when
the arena is mapped host memory (`submit_before_trace`); the Dory trace had
the same defect and the same fix. After the fix every visit matches its own
reference (cosine 1.000000), and the per-checkpoint numbers are the same as
the ones a discrete GPU archived on the earlier host: visit 48 reports a
maximum absolute difference of `1.130941390991211` on both.

| Case | Backend | Checks | Failed | Gate |
| --- | --- | ---: | ---: | --- |
| Q4_0 | CPU | 570 | 142 | strict |
| Q4_0 | strict Vulkan | 570 | 109 | lossy |
| Q8_0 | CPU | 570 | 108 | lossy |
| Q8_0 | strict Vulkan | 570 | 113 | lossy |

The Q4_0 device numbers are the ones the earlier discrete-GPU host recorded,
so the unified-memory device now behaves like the discrete one.

What remains is not the format's own drift: the fixture's
`precision-reference.json` records the reference as the official F32 forward
with gguf-py independent dequantization and the Q8_0 activation quantization,
so the failures below are the Rust path's deviation from that reference. They
sit in the mHC region from visit 47 on, on both backends (104 of the failures
are common to both), and the two backends agree with each other: the median
difference of the relative RMSE over the same checkpoint is 6.4e-4, which is
the size of the device-side Q8_0 activation difference. The greedy ids agree
with the reference everywhere. The F32 weights do not fit in this device's
memory (35.8 GB), so that format was not repeated here.

## Q8_0 偏差的来源（2026-12-08，逐层定位）

上一节把偏差描述为「集中在 mHC 区（visit 47 之后）」。逐层复核后这个描述是错的：
**visit 47 不是偏差的起点，偏差从 visit 0 就存在并逐层单调累积**；失败从 visit 47 起显形，
是因为 lossy 门槛此时才被越过，而不是那一层出现了新问题。

### 偏差从 visit 0 就在累积

把 Q8_0 的 Rust 运行与 Q8_0 参考按 visit 对齐（本机重生成的夹具
`target/loop-oracle-q80-local`，case 0 step 0；左列是整张张量的相对 RMS，
右列是最差的一行）：

| visit | 0 | 3 | 12 | 24 | 27 | 40 | 47 | 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 相对 RMS（整张） | 7.3e-04 | 3.8e-03 | 8.8e-03 | 2.1e-02 | 2.9e-02 | 2.4e-02 | 2.6e-02 | 4.8e-02 |
| 相对 RMS（行 13） | 1.1e-03 | 9.6e-03 | 2.3e-02 | 5.2e-02 | 4.3e-02 | 5.0e-02 | 6.2e-02 | 1.0e-01 |

失败检查点的分布也印证这一点：lossy 门槛下 CPU 的 127 条失败里，最早的失败在
**visit 23**（case 0 step 2），不是 visit 47；按检查点顺序的第一个失败是 `loop.visit.48`。
（这些数字随机器与夹具漂移，见下面的「限制与待办」：同一份代码在 x86_64 主机上是 108 条。）

### 不是 Rust 实现的问题

* CPU 与严格 Vulkan 的 Q8_0 输出**逐位相同**（visit 0 的 max_abs 为 `0.0`），偏差不在
  Rust 实现内部。（**这条逐位只在块量化档 + x86_64 的物理设备上成立**；CI 的
  Lavapipe 与浮点档都不成立，理由见下面的「后端门禁：判据与可达性」。）
* 同样的 Q8_0 夹具下，F32 档走严格门禁 **570/570 全过**（最差 relative_rmse 1.47e-05
  在 logits 上），说明 Rust 的数学本身与官方 F32 前向一致。
* 把 host 的激活量化逆 scale 临时换成夹具生成主机（x86_64）的 `127 / max` 形式重跑，
  偏差**没有改善**（visit 0 行 0 仍是 2.364e-04），所以也不是跨架构的公式差异。

### 偏差只出现在「激活被块量化」的档位

同一批夹具、同一口径（case 0 行 0，visit 0）：

| 档位 | 激活表示 | Rust vs 官方参考 |
| --- | --- | ---: |
| F32 | F32 | 2.7e-07 |
| BF16 | F32（权重 BF16） | 7.4e-07 |
| F16 | F16 | 6.1e-05 |
| Q4_0 | Q8_0 块 | 4.7e-04 |
| Q4_1 | Q8_0 块 | 1.1e-05 |
| Q4_K | Q8_K 块（F32 scale） | 3.6e-05 |
| Q8_0 | Q8_0 块 | 2.4e-04 |

激活保持 F32 的档位只有 1e-07 量级；一旦激活进入块量化，偏差跳到 1e-04 量级。
Q4_K 的块 scale 存 F32（没有台阶）所以偏差最小，与「偏差来自块量化台阶」的判断一致。

### 放大链（真实权重实测）

参考侧把激活 QDQ 成 F32 再做 F32 matmul；host 侧把激活量化成 Q8_0 块后做**精确 i32 点积**。
两者只在舍入上有别，而这个 1e-07 量级的差在**下一次激活量化**处被放大：

1. 同一输入下，host 与参考的 Q8_0 码几乎全同（实测 4096 个元素里差 0～2 个）；
2. 但投影输出已经差了 5e-07（相对）—— F32 累加与精确 i32 累加之差；
3. 这个差进入 FFN 中间激活（`silu(gate) * up`）后，再量化时**翻掉 313 个码和 239 个块 scale**
   （实测第 13 行，12288 个元素）；
4. 经 down 投影后，相对差放大到 **1.0e-02**。

关键量级：**1 个激活码翻转 ≈ 2.5e-04 的相对差**（实测第 12 行的 attn_qkv 投影），
与 visit 0 的整体相对 RMS（行 0 2.4e-04、行 13 1.1e-03）同量级。
块 scale 存 F16，F16 的相对 ULP 是 4.88e-04 —— 一次 scale 翻转就是 ~4.9e-04 的跳变，
同样落在观测区间内。

### 逐层归属

Loop 执行计划是 `range(0,4) + range(4,28)*2 + range(28,32)`，56 个 visit 覆盖物理层
0..3 一遍、4..27 两遍、28..31 一遍。按区域分组（case 0，行 0..13 的几何平均）：

| 区域 | visit 数 | 每 visit 相对增长 |
| --- | ---: | ---: |
| 物理层 0..3（非 mHC，第 1 遍） | 4 | 1.89× |
| 物理层 4..27（mHC，第 1 遍） | 24 | 1.051× |
| 物理层 4..27（mHC，第 2 遍） | 24 | 1.017× |
| 物理层 28..31（非 mHC） | 4 | 1.055× |

mHC 区不是偏差的源头，也不是增长最快的地方：稳态下每个 visit 的相对增长约 1.05×，
而非 mHC 的前 4 层因为从 visit 0 的极小起点（2.4e-04）起步、只有 4 个 visit，
几何平均看起来最大（1.89×/visit）。**visit 3 → 4**（物理层 4，宽度 4096 → 8192，
进入 mHC）时相对偏差的中位数只涨了 1.25 倍（14 行范围 1.03～1.32；行 0 是 1.05 倍），
没有出现跳变。

同一物理层被 Loop 访问两次时，第二次的偏差比第一次高（物理层 4：6.1e-03 → 2.1e-02，
物理层 27：2.2e-02 → 3.7e-02），增量与稳态增长一致 —— 这正是「每 visit 累积一次」
的预期表现，而不是 mHC 特有的放大。

### 一次块量化就把 1e-07 放大成 1e-04

拿 F32 档的两条轨迹（Rust `target/loop-native-cpu` vs 官方参考 `target/loop-oracle`）
逐 visit 做「先 F32、后 Q8_0」的对照：先量 F32 档的差，再把同一对张量各自过一遍
host 的块 QDQ（`src/ops/quant/q8_0.rs` 的语义：F32 scale → inv → rint → clip ±127，
scale 存 F16），看差被放大多少。

| visit | F32 差（相对 RMS） | 翻掉的码 | 翻掉的块 scale | 过 QDQ 之后 | 放大 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2.6e-07 | 2 | 0 | 5.0e-05 | 190× |
| 1 | 4.2e-07 | 1 | 0 | 1.3e-05 | 32× |
| 2 | 4.9e-07 | 3 | 3 | 3.3e-05 | 66× |
| 3 | 6.8e-07 | 6 | 1 | 6.3e-05 | 92× |
| 12 | 1.5e-06 | 14 | 8 | 8.6e-05 | 59× |
| 24 | 3.4e-06 | 23 | 9 | 1.5e-04 | 45× |
| 40 | 4.1e-06 | 24 | 11 | 1.6e-04 | 40× |
| 55 | 8.1e-06 | 12 | 7 | 2.2e-04 | 27× |

F32 档的实现噪声底是 1e-07 量级；过**一次**块 QDQ 就变成 1e-04～1e-05 量级。
56 个 visit 合计翻掉 1135 个码、455 个块 scale。端到端实测的 Q8_0 偏差
（visit 0 整张张量 7.3e-04、行 13 为 1.1e-03）与这个放大后的量级一致 ——
偏差不需要「某一层出错」来解释，一次块量化就够。

### 决定性证据：同一份参考自己在两个架构上就分叉

参考侧的激活量化**按架构分支**（`tools/oracle/shared/q8_0_activation.py`）：
x86_64 用 `127 / max`，其它架构用 `1 / (max / 127)`。两者只差 1 个 F32 ULP，
各自匹配自己那台 host 的实现。于是同一份参考代码在两台机器上给出的夹具
**不是同一份数据**：本机（aarch64）重生成的 `target/loop-oracle-q80-local`
与归档的 x86_64 夹具 `target/loop-oracle-q80`：

* case 0 的 visit 0..16 **逐位相同**；
* **visit 17 首次分叉**，只有行 7 不同（max_abs `5.211e-03`）；
* 到 visit 55 增长到 max_abs `1.247`、相对 RMS `2.40e-02`。

把这条曲线和 Rust vs 参考的曲线并排（case 0 step 0，整张张量的相对 RMS）：

| visit | Rust vs 参考 | 参考(x86_64) vs 参考(aarch64) | 比值 |
| ---: | ---: | ---: | ---: |
| 0 | 7.3e-04 | 0（逐位相同） | — |
| 12 | 8.8e-03 | 0（逐位相同） | — |
| 16 | 1.3e-02 | 0（逐位相同） | — |
| 17 | 1.3e-02 | 2.3e-04 | 0.02 |
| 18 | 1.3e-02 | 1.3e-03 | 0.10 |
| 24 | 2.1e-02 | 7.8e-03 | 0.37 |
| 40 | 2.4e-02 | 1.1e-02 | 0.47 |
| 55 | 4.8e-02 | 2.4e-02 | 0.50 |

**同一份参考、只差一个 ULP 的倒数写法，到 visit 55 就分叉到 Rust vs 参考偏差的一半，
形状也一模一样。** 这条证据不涉及 Rust：它说明块量化路径对 ULP 级差异是混沌放大的，
任何两份独立实现都不可能逐位对上，除非整条前向逐位相同。

1 ULP 的倒数写法到底翻掉多少：在参考自己的 2339 万个元素上实测，翻掉 **14 个码、
0 个块 scale**（每元素 6.0e-07）。频率极低，但每一次都值 ~2.5e-04 的相对差。

### 参考侧复刻 host 的整数点积也救不了这条门禁

用真实权重（`blk.0.attn_qkv.weight`，4096→8192 的 Q8_0）实测同一输入上两种投影写法的差：

| 写法 | 与 host 整数点积写法的差（相对） |
| --- | ---: |
| host：精确 i32 点积 + 逐块 FMA | 0（基准） |
| 参考：反量化后一次 F32 GEMM | 2.1e-07 |

也就是说，参考的 F32 累加写法与 host 的整数点积写法只差 **2.1e-07**
（放大链一节在另一组张量上量到 5e-07，同一量级），
和 F32 档的实现噪声底（2.7e-07）同量级 —— 都远小于「一次块量化」的台阶。
所以把参考改成复刻 host 的整数路径，**最多**把一个 2e-07 量级的贡献消掉，
消不掉那次已经跨过取整边界的码翻转：visit 0 的 2.364e-04 产生在**第一次**量化点，
而那一点的输入差在换写法之前就已经是 1e-07 了（过完 QDQ 就是 1e-04 量级，见上表）。
结论：这类档位的门禁只能是 lossy 口径，逐位相等不可能达成；
「参考侧复刻 host 整数算法」不是通往 1e-07 门禁的路径。

### 结论

偏差的来源是**块激活量化的离散台阶**，而不是某一层的后端分歧或实现缺陷：
两侧实现的舍入差（~1e-07）在下一次块量化处跨过取整边界，把一整 LSB 的误差注入状态；
Loop 把同一批物理层跑两遍，偏差随之累积。官方参考的 `precision-reference.json`
声明它是「官方 F32 前向 + 独立反量化 + 激活 QDQ」，**按定义就不与整数点积的 host 逐位一致**，
所以这类档位的门禁只能用 lossy 口径，不能用逐位相等来要求。

偏差量级也不需要「实现有错」来解释：一次块 QDQ 就把 1e-07 放大成 1e-04，
同一份参考在两个架构上只差一个 ULP 就能分叉出同量级的偏差。

### 限制与待办

* **夹具不可跨架构移植**：参考的激活量化按架构分支（`127 / max` vs `1 / (max / 127)`），
  所以必须在**被测的那台机器上**重生成 Q8_0 夹具，否则 visit 17 之后比的是两条
  不相干的轨迹。本机的重生成产物在 `target/loop-oracle-q80-local`，
  归档的 x86_64 夹具在 `target/loop-oracle-q80`。
* 本机（aarch64）重生成 Q8_0 夹具后：greedy 与归档夹具完全一致
  （`[[9419,0,2500,628,353,7543,488,3242],[109430],[34]]`）；
  lossy 门槛下 CPU **127/570** 失败（归档夹具在同一次构建下是 148/570，
  归档那次在 x86_64 主机上是 108/570），首个失败仍是 `loop.visit.48`；
  严格门槛 570/570 失败。失败条数本身就随机器与夹具漂移 —— 与上面的混沌放大一致。
* 未验证：把 host 的激活量化改成与参考一致的 F32 matmul 语义（而不是整数点积）后，
  偏差的具体数值会落在哪一档。上面的推论是「不会回到 1e-07」，因为 visit 0 的偏差
  产生在第一次量化点，与投影写法无关；但没有实跑这一路径。

## 门禁口径（2026-12-09 定案）

前面的结论把「块量化档相对官方量化参考的偏差」定性为**格式与参考之间的固有差异**，
而不是实现缺陷。这个定性要落到可执行的门禁上，否则条目没法结案。口径如下：

| 门禁 | 适用对象 | 判据 | 可达性 |
| --- | --- | --- | --- |
| **后端门禁** | 同一夹具下的 CPU 与设备路径 | 同一夹具下两个后端**选同一个 token**（贪心），数值在模型合同的容差内；位级差异**记录**而不是要求 | 可达（CI 已有门：`the_device_path_agrees_with_the_cpu_on_every_loop_visit`，合成夹具，Lavapipe 上跑；见下节「后端门禁：判据与可达性」） |
| **格式门禁** | 块量化档 vs 官方量化参考 | token 序列一致；argmax 可能是近似平局，所以判据是「参考的选择仍在 native 的 top-5 内」，并报告 top-1 命中率、最差 rank、最小 logit 间距 | 可达 |
| **逐 visit 数值对照** | 块量化档 vs 官方量化参考 | 相对 RMSE / max_abs | **不可达**，只作记录：偏差是块量化台阶的固有放大（一次 QDQ 把 1e-07 放大成 1e-04），visit 55 达 1e-01 量级，任何阈值要么松到没有意义、要么不可达 |
| **严格逐 visit 门禁** | 浮点档（F32 / BF16 / F16，激活不块量化） | 现有严格门槛 | 可达（F32 档 570/570 全过） |
| **夹具来源** | 全部 | 必须在**被测机器上**重生成 | 参考的激活 QDQ 按架构分支（差 1 个 ULP），跨架构的夹具在 visit 17 之后是两条不相干的轨迹 |

### 后端门禁：判据与可达性

原来这一行写的是「逐 visit 输出**逐位相同**」，可达性写「可达」。**判据要改，
可达性要分档说**：逐位相同在**一个平台组合**上成立，不在所有地方成立。

**为什么两个后端不是逐位相同**（都在代码里）：

* **设备路径跑的是 Fast 档**。`Qwen35VulkanSession` 用 `Qwen3Ops::new_with_size`，
  也就是 `GpuPrecision::Fast`（F32 64-lane 树），而 host 的 `dot_f32` 是 AVX2 的
  8-lane 树 ⇒ **同一个和式的加法顺序不同** ⇒ 差 1–2 ULP。仓库里逐位的那一档是
  `GpuPrecision::Exact`（F64 转写），**不是这条路径用的档**；
* **CI 的 Lavapipe 是软件 ICD**。软件设备的超越函数与 host 差 1 ulp（仓库自己的
  记录：`src/vulkan/ops.rs` 里 `rms_norm` 那条探针写明「A software Vulkan device is
  not bit-exact with the CPU -- its inverse square root differs by an ulp」），
  ⇒ **CI 上不可能逐位**；
* **Loop 把每个物理层跑两遍** ⇒ 两个后端的偏差在同一个状态里相遇。

**分档的结论**：

| 档位 / 平台 | CPU ↔ 设备是否逐位相同 | 依据 |
| --- | --- | --- |
| 块量化档 + x86_64 物理设备 | **是** | 上文「CPU 与严格 Vulkan 的 Q8_0 输出逐位相同（visit 0 的 max_abs 为 `0.0`）」；Q8_0 投影是**整数点积**，与顺序无关，F32 的 attention 在 x86 上也按 host 的 8-lane 树归约 |
| 块量化档 + CI 的 Lavapipe | **否** | 软件 ICD 的超越函数差 1 ulp |
| 浮点档（F32 / BF16 / F16） | **否** | Fast 档的 F32 树 vs host 的 SIMD 树，差 1–2 ULP |

⇒ **CI 能钉的门是可达的那一条**：同一夹具下两个后端**选同一个 token**，数值在模型
合同的容差内，位级差异**记录**而不是要求。

**这道门已经在 CI 里**（2026-12-29 加）：

* 夹具：`src/models/sensenova_loop/tests.rs` 的
  `the_device_path_agrees_with_the_cpu_on_every_loop_visit` —— **合成权重**，
  不需要 9B 的真权重；每步跑完整的 plan（物理层 0/1 各访问两遍 ⇒ mHC 路由、
  GDN 递归态、KV cache 都在里面），CPU 选出的 token 回灌给两个后端，四步贪心；
* 判据：**同一个 token**、胜出间距**大于**后端差值十倍且大于 1e-3（⇒ 不是近似平局
  蒙混过关）、数值在合同容差内；位级差异打印出来（⇒ 漂移看得见）；
* CI：`.github/workflows/ci.yml` 的 Vulkan 作业在 **Lavapipe** 上跑它。

**本机实测**（RTX 3060 Ti，合成夹具，F32 档）：

| 量 | 值 |
| --- | ---: |
| max logit 差 | 8.94e-08（约 1–2 ULP） |
| max 状态差（KV + conv + SSM） | 3.58e-07 |
| 1824 个被比数值里位不同的 | 25 |
| 四步的贪心 token | **全部相同** |
| 最小胜出间距 | 9.72e-02（比差值大六个数量级） |

⇒ 「逐位」这条在本机就被否掉了（25 个值的位不同），而「同一个答案」这条站得住。

top-k 判据由 `tools/oracle/sensenova_loop/compare.py` 计算（`token_topk`）：参考的
argmax 在 native 自己排序里的名次，以及 native 的 top-2 logit 间距。两份块量化夹具的实测：

| 夹具 | 步数 | top-1 命中 | top-5 命中 | 最差名次 | 最小 logit 间距 | 逐 visit 失败（lossy） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0（本机重生成） | 10 | 10/10 | 10/10 | 0 | 0.382 | 127/570 |
| Q4_0（归档） | 10 | 10/10 | 10/10 | 0 | 0.155 | 142/570 |

token 判据在这两份夹具上都是「全中且名次为 0」，最小间距 0.155 也远大于这些档位的
logits 漂移（末期 visit 的 max_abs 约 1.0），所以**近似平局在这批夹具上并没有发生**；
top-k 是给「会翻转」的情况留的判据，不是用来放宽现状的。

严格门槛下的 token 判据不变（要求逐 token 相同）；lossy 门槛才允许「参考的选择在
top-5 内」代替逐 token 相同。
