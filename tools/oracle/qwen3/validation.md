# Qwen3 validation

Acceptance is set before the run. The reference for this model is the
**official implementation**, not llama.cpp: `docs/develop/GGML_PARITY_BOUNDARY.md`
puts the declared reference first in the authority order (upstream
implementation > pinned llama.cpp > this repository's own reference), and the
declared reference for Qwen3 is the upstream one — the repository already
carries `pytorch_qwen3.py` for it. llama.cpp is only the third leg here.

Because the engine reads a **quantized** GGUF while the official reference
runs on the original safetensors weights, the logits cannot be compared bit
for bit. The criterion is therefore the greedy token sequence, at the level
where a difference is visible to a user:

* both sides must see the **same prompt token ids** (the engine applies the
  ChatML template itself; the reference renders the same template with the
  tokenizer's own `apply_chat_template`), and
* the greedy token ids must be equal. The reference reports the trailing
  end-of-text token; the engine stops before emitting it, so that token is
  not counted as a disagreement.

Reproduce with:

```sh
RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
    cargo build --profile release-fast --features parity-trace --bin rust-model-inference
./.venv/bin/python tools/oracle/qwen3/compare_pytorch.py \
    --model models/Qwen3-0.6B \
    --gguf models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
    --max-tokens 8
```

The official weights are not in the repository; fetch them with the
repository's own downloader (`models/.venv`, ModelScope):

```sh
models/.venv/bin/python -c "from modelscope import snapshot_download; \
    snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"
```

## Runs on 2026-12-08

Commit `2210b902`, x86_64 (Intel Core Ultra 5 125H), one thread, F32 KV,
greedy (`--temp 0`). The engine ran both paths: `RMI_SCALAR=1` and the
default AVX2 path produce the same token ids. The llama.cpp leg is the
scalar oracle built by `tools/oracle/shared/build_llama_oracle.sh` at its
pinned commit `749f688f` (F32 KV, flash attention off, one token per
batch, one thread).

| Prompt | prompt tokens | official PyTorch | this repository | llama.cpp |
|---|---:|---|---|---|
| `17 + 25 =` | 19 | `16 22 488 220 17 20 284 220` | same | same |
| `The capital of France is` | 17 | `785 6722 315 9625 374 3070 59604 334` | same | same |
| `你好` | 13 | `108386 6313 104139 111728 103929 101037 11319 151645` | same except the trailing EOS | same |

All three implementations agree on every generated token. The engine
reports 7 tokens for `你好` where the reference reports 8: it stops before
the end-of-text token instead of emitting it.

## The logit distance to llama.cpp, and why it is not a defect

With the **same** Q4_0 weights on both sides, the engine's logits and
llama.cpp's agree to 1.4e-06 absolute at the first prompt position (ULP
level) and diverge by 3-7% relative rms at the later positions. That
difference is a difference between two implementations, not between one
implementation and the truth:

* against the official reference on the **same BF16 weights**
  (`Qwen3-0.6B-BF16.gguf` against the safetensors), the engine and
  llama.cpp are equally far away — 0.6-1.7% relative rms at every position,
  with the engine slightly closer at the later ones;
* the divergence flips **no** token: 24 generated tokens across the three
  prompts, all three implementations identical.

A bit-level claim against the official implementation is **not** wanted
here. `docs/develop/GGML_PARITY_BOUNDARY.md` is explicit that bit-exact
parity is a *diagnostic* instrument — a way to bisect two implementations
down to the first diverging tensor — and not an acceptance criterion, and
that quantization is itself a bit-level loss, so chasing a bitwise result
across it produces a number nobody can judge. What Qwen3 needs is the
token-level comparison above, plus the scalar oracle and the trace
comparison kept around as the instrument that localizes a divergence when
one shows up.

## Where the two implementations first differ (2026-12-08)

`tests/inference_parity.rs` is the diagnostic half of the criterion: it runs the
engine and the scalar oracle on the **same token ids**, dumps the anchors both
sides lay out identically (`attn_norm`, `attn_proj`, and `ffn_out` against
llama.cpp's `ffn_down`), and reports the **first** checkpoint that is not
bit-identical. Both sides are scalar (`RMI_SCALAR=1`; the oracle is the build
from `tools/oracle/shared/build_llama_oracle.sh` at pin `749f688f`), one thread,
F32 KV.

| model | first divergence | values differing | largest per-row relative L2 |
|---|---|---:|---:|
| Q4_0 | layer 0 `attn_proj`, row 0 element 1 (`0x3fcf130e` vs `0x3fcf130d`) | 11397 / 13312 | 1.9e-07 (one row at 3.6e-04) |
| Q4_K_M | layer 0 `attn_proj`, row 1 element 0 (`0xbf64b491` vs `0xbf64b495`) | 10108 / 13312 | 5.6e-07 |

Layer 0's `attn_norm` is bit-identical in both models -- the walk is in order, so
reaching `attn_proj` already means `attn_norm` matched -- and in the Q4_0 run
that also traced layers 0-2, layer 0's `ffn_out` was bit-identical too, which is
what puts the difference inside layer 0's **attention** path rather than its FFN.
The later layers only carry it: in that same run layer 1's `attn_norm` reaches
2e-07 and layer 2's `ffn_out` 1.7e-02 relative L2, because a difference
accumulates as it passes through 28 layers. The test stops at the first
divergence, so `ffn_out` is not re-checked on every run; the propagation numbers
come from one retained trace (Q4_0, prompt `a`, 13 rows).

Two magnitudes show up, and neither is a defect:

* **last-bit**, about 2e-07 relative: a different accumulation order in the
  quantized `wo` matmul;
* **one row at 3.6e-04**, about 4.5e-04 absolute: an activation-quantization
  boundary flip -- a last-bit difference in the attention output moves one
  value across a Q8_0 step, and that row's dot products shift with it.

That is the shape `docs/develop/GGML_PARITY_BOUNDARY.md` predicts ("换一种累加
顺序只是换了一种舍入，不是更正确"), and it flips no token: the three-way
comparison above is unchanged. The test therefore stops at the first divergence
and asserts only that its magnitude stays below `1e-2` relative -- coarse enough
for rounding and for a quantization flip, tight enough to catch a wrong norm, a
wrong RoPE or a transposed layout. Fixing a divergence by changing a shared
operator or by disabling the default SIMD path to reach bit-equality would be
the wrong direction.

Reproduce with:

```sh
RMI_Q4_0_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
RMI_Q4_K_M_MODEL=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf \
RMI_LLAMA_ORACLE=/path/to/llama-eval-callback \
RMI_QWEN3_TRACE_LAYERS=0,1,2 \
cargo test --locked --features parity-trace --test inference_parity -- \
    --ignored --test-threads=1 --nocapture
```

## The resident Vulkan decoder under the default KV format (2026-12-13, revised 2026-12-14)

The resident decoder used to require an F16 KV cache, so the CLI default
(`--kv-cache` is F32) could not reach it at all: `--compute vulkan` failed with
`Qwen3 Vulkan currently requires F16 KV` and `--compute auto` fell back to the
CPU. The device already implements the F32 KV contract
(`kv_write_f32` + `attention_scores_f32` + `attention_values_f32_kv`), so both
tiers now take it: `--compute vulkan` and `--compute auto` both run the F32
cache on the device.

On 2026-12-13 the two paths still differed by a rounding difference -- float
addition is not associative, so the device's compensated F32 attention and the
CPU's AVX2/NEON FMA accumulation differed in the last bits -- which the
acceptance criterion (the declared error metric: the model contract's relative
L2 <= 0.05 plus the 16-step greedy probe) accepted. On 2026-12-14 the F32
attention gained the CPU's own reduction orders (the AVX2 FMA tree for the
scores, the sequential sum for the values), so on an x86 host with AVX2 + FMA
the device path is now **bitwise identical** to the CPU.

Host: Windows, i7-13700K, **NVIDIA GeForce RTX 3060 Ti** (driver 32.0.16.1088).
Model: `models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf`. Greedy (`--temp 0`),
`--threads 8`, prompt *"Explain in a few sentences why the sky is blue."*,
`--max-tokens 128`.

| Path | Generation | End to end | Text vs the CPU |
|---|---|---|---|
| CPU, F32 KV (the default) | 39.4 t/s | 36.1 tok/s | reference |
| CPU, F16 KV | 38.4 t/s | 35.1 tok/s | same text |
| Vulkan, F16 KV | 51.8 t/s | 46.3 tok/s | same text, **bitwise** |
| Vulkan, F32 KV | **57.6 t/s** | **50.9 tok/s** | same text, **bitwise** (all 128 tokens) |

The contract probe (`RMI_MODEL_CONTRACT=1`) prints **no alignment line** for the
F32 KV path: `report_alignment` only reports when something is off, so the
logits and the KV cache are bitwise equal to the CPU's, and the 16-step greedy
probe keeps the same tokens.

### The F32 operators, measured against the CPU

The F32 path has operator probes (`check_qwen3_f32_kv_contract`), and they say
where the difference is **not**. Each probe runs twice: once with the
device's own reduction order, once with the CPU's.

| probe | criterion | device order | CPU order |
|---|---|---|---|
| `kv_write_f32` | exact (the write is a copy) | `exact=true` | `exact=true` |
| `attention_score_reduction_f32` | vs the CPU's `dot_f32`, 1e-5 / 1e-4 | `max_abs=1.5e-8` | `max_abs=0` over 128 terms |
| `attention_value_reduction_f32` | same | `max_abs=3.6e-7`, `max_rel=3.9e-7` | `max_abs=0` |
| `softmax_f32`, `softmax_f32_exact` | vs the CPU's `softmax_inplace` | `max_abs=0` in both tiers | `max_abs=0` |
| `qk_norm_rope_q`, `qk_norm_rope_k` | vs the CPU's `rms_norm_inplace` + `rope_neox_inplace` | `max_abs=0` | `max_abs=0` |

The numbers are the same on the RTX 3060 Ti and on lavapipe (llvmpipe) on a
different host (Intel Core Ultra 5 125H, AVX2 + FMA), so the CPU-order modes
reproduce the host's `dot_f32` bit for bit on a software Vulkan too.

So the two reductions were the whole difference: the device summed the value
products with a compensated pair while the CPU adds them in order, and the
device's score reduction was a plain sum while the CPU's is an AVX2 FMA tree.
One ulp in the value reduction was enough to move the residual stream (a
per-layer probe put the divergence at layer 3 -- layers 0, 1 and 2 had bitwise
equal K/V -- because the RMS norm's `mean_sq` can cancel badly).

The fix is two new reduction modes, one per shader:
`attention_scores_f32.comp` mode 8 is the CPU's eight-lane AVX2 FMA tree with
`hsum_ps`'s exact fold order
(`((L4+L0) + (L5+L1)) + ((L6+L2) + (L7+L3))`), and
`attention_values_f32_kv.comp` mode 1 is the CPU's sequential sum. The old
modes are kept: the two shaders are shared with Nemotron-H, HY and
Unlimited-SVG, which stay on the compensated sum. The mode is a model's
declaration, resolved once from the host CPU's capabilities, and the CLI says
so when the host's CPU reduces differently (aarch64's four-accumulator NEON
tree, or the scalar mode's F64 accumulation).

`docs/develop/COMPLETED_NOTES.md` 4.34 records the whole thing.

### What the per-dispatch barrier costs (2026-12-14)

The shared layer ends every Vulkan dispatch with a compute-to-compute memory
barrier. This is what it costs on this host, measured with the barrier
counters (`[GPU-BARRIER]`, printed with `RUST_GPU_DISPATCH_TRACE=1`) and the
`vulkan_barrier_forms_cost_per_dispatch` probe:

| | per barrier | per token (507 barriers) |
|---|---|---|
| host side (the driver's `cmd_pipeline_barrier` call) | 0.21 us | 0.107 ms |
| device side (the difference) | 4.5 - 25 us | 1.8 - 4.6 ms |

The dispatch trace counts only the *linear* dispatches, so it understates the
count: Qwen3-0.6B's decode pays **507 barriers per token** (113 Q8_0
quantizations, 112 projections, 280 non-linear ops, 2 head).

Narrowing the barrier does not help. Replacing the global
`vk::MemoryBarrier` with a `vk::BufferMemoryBarrier` over the arena's address
range (`BY_REGION`, `dst=SHADER_READ`) measures the same per dispatch
(11.2 us against 11.5 us -- noise), and the end-to-end generation rate is the
same too (global 54.5/55.0/55.0 t/s, arena 55.7/55.3/54.5 t/s). The reason is
structural: the compute shaders write nothing but the arena, so a barrier
scoped to the arena covers exactly the same writes as the global one, and what
the driver charges for is the **drain**, not the memory scope.

The scoped form is nevertheless *correct*: with `RMI_VULKAN_BARRIER=arena`,
`RMI_MODEL_CONTRACT=1` runs 20 times and every run stays bitwise identical to
the CPU (0/20 diverged), which also proves the "the shaders only write the
arena" premise.

What the same measurement found is bigger than the barrier: the device decode
reads 468 MB of Q8_0 weights per token in 15.1 ms of GPU time -- **31 GB/s**,
about a tenth of what this card sustains on a plain read. The Q8_0 projection
kernel's bandwidth collapses as the output gets wider (1024x1024: 92 GB/s;
1024x4096: 12 GB/s), and the QKV projection alone is 68% of the GPU time. That
is `docs/develop/TODO.md` TODO-149.

What the collapse *is* was measured on 2026-12-16, and it is not the kernel
alone and not the barrier alone -- it is the two halves of one thing:

* the row kernels read the weight continuously and reach **96 GB/s** (the
  transposed layout, 45.7 us for 1024x4096) **but only when nothing drains
  the memory pipeline between dispatches**; the barrier that the dependency
  chain needs drains it, and the same dispatch then costs 365 us;
* the cooperative kernel the decoder uses is unaffected by the barrier
  (313 us with, 309 us without) because **one dispatch of it cannot fill the
  DRAM on its own**.

So the fix needs both halves at once: a weight layout the cooperative kernel
can read continuously, and a way for adjacent dispatches to keep the pipe
full. Eight candidate mechanisms for the collapse were measured and none of
them is the cause (the L1's sector waste, the shared memory's bank
conflicts, the number of concurrent weight streams, splitting the dispatch
into independent chunks, the split weight layout, the chunk size, the
transposed layout the repo already has, and a weight prefetch -- the last one
is blocked by the L2 being smaller than the projections).
`RMI_GPU_Q8_TRANSPOSED=1` (the layout the repo already has) changes the
end-to-end speed by nothing: 54.7 t/s against the native 54.0 t/s, because
the transposed layout is tiled by 64 rows and the cooperative kernel reads
one row at a time.

What did pay was one thing the kernel did before it read the weight: it
staged the activation in shared memory and waited for it, so every workgroup
paid a memory round trip before touching the weight. The unstaged kernel
`q8_matmul_cooperative_direct` reads the activation where it is used instead.
The arithmetic is the same, so the result is bit for bit the staged kernel's
(the golden-bits test runs both). On an isolated projection it is 11-21%
faster; end to end it is about 1-2% (256 greedy tokens: 5433 ms against
5488 ms over four alternating runs each; a 49-token run: 60.1 t/s against
59.0 t/s), because the model's arena also holds the KV cache and the
residuals, and the unstaged kernel's activation reads are scattered.

It is **off by default** -- `RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1` turns it on.
The trade (scattered activation reads instead of a coalesced one) depends on
how busy the arena is, so the switch stays off until every architecture has
been measured. Four have been (RTX 3060 Ti, Q8_0, medians over alternating
runs): Qwen3-0.6B (qwen3) 5488 ms -> 5433 ms, Qwen3-ASR-0.6B (qwen3vl) 2220 ms
-> 2164 ms, MiniCPM5-1B (llama) 3830 ms -> 3691 ms, OvisOCR3 (qwen35) 5.612 s
-> 5.555 s. Every one of them got faster and every one of them produced
byte-identical text, and the dispatch count that moves between the kernels
does not change (784 for Qwen3-0.6B, 672 for OvisOCR3, 936 for MiniCPM5-1B).
Nemotron-H, HY, Flung, Qwen4 and the bigger Qwen3 sizes are still
unmeasured. With the switch off the decode path runs the staged kernel, i.e.
exactly the behaviour before this kernel existed.

Reproduce the projections with:

```sh
cargo test --profile release-fast --features vulkan --lib   q8_decode_shapes_layouts_and_kernels -- --ignored --nocapture
cargo test --profile release-fast --features vulkan --lib   q8_decode_shapes_chunked_dispatch -- --ignored --nocapture
```

Beware the spread: the same probe over two runs differs by 1.5-2x (the GPU's
clock ramp and the number of dispatches per submission both move it), so
compare a variant against the current kernel *within one run* and repeat.

Reproduce with:

```sh
cargo build --profile release-fast --features vulkan --bin rust-model-inference
for kv in f32 f16; do
  for compute in cpu vulkan; do
    ./target/release-fast/rust-model-inference.exe \
      --model models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
      --prompt "Explain in a few sentences why the sky is blue." \
      --max-tokens 128 --temp 0 --threads 8 --compute "$compute" --kv-cache "$kv"
  done
done
RMI_MODEL_CONTRACT=1 ./target/release-fast/rust-model-inference.exe \
  --model models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf \
  --prompt "Explain in a few sentences why the sky is blue." \
  --max-tokens 128 --temp 0 --threads 8 --compute vulkan --kv-cache f32
cargo test --profile release-fast --features vulkan --lib qwen3_f32_kv_contract \
  -- --ignored --nocapture
```

## The unstaged Q8_0 kernel on the NVIDIA discrete GPU machine (2026-12-28)

`RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1` swaps the Q8_0 decode projection for the
unstaged variant (the activation is read where it is used instead of being
copied into shared memory first). The arithmetic is unchanged, so the output
has to stay bitwise identical.

Measured on the NVIDIA discrete GPU machine (48 GB of VRAM, driver 575.64.03) with the branch
merged against `main` (`d830c174`). Isolated numbers
(`q8_cooperative_activation_staging_variants`, staged vs unstaged within one
run):

| shape | staged | unstaged | delta |
|---|---|---|---|
| 1024 x 1024 | 7.3 us (153 GB/s) | 6.5 us (171 GB/s) | 11% faster |
| 1024 x 3072 | 16.0 us (209 GB/s) | 11.0 us (305 GB/s) | 31% faster |
| 3072 x 1024 | 13.7 us (243 GB/s) | 11.4 us (294 GB/s) | 17% faster |
| 1024 x 4096 | 19.3 us (231 GB/s) | 12.7 us (351 GB/s) | 34% faster |

The working-set cliff that the RTX 3060 Ti shows (2.2 MB fast, 3.3 MB slow)
does not reproduce here: the staged kernel already reaches 153-243 GB/s on the
same shapes, so the cliff is a property of that card's L2 size, not of the
kernel.

End to end, 5 alternating rounds, median, only the environment variable
changes:

| model | arch | wall clock | decode segment | output |
|---|---|---|---|---|
| Qwen3-0.6B | qwen3 | 2.8% faster | 664 -> 618 ms (-6.9%) | bitwise identical |
| Qwen3-4B | qwen3 | 0.3% faster | 2435 -> 2316 ms (-4.9%) | bitwise identical |
| gemma-4-E2B-It | gemma4 | 3.2% faster | - | bitwise identical |
| Aion-2.3B | aion_instruct | 2.6% slower | - | bitwise identical |
| Fun-ASR-MLT-Nano-2512 | qwen3vl | 2.6% faster | 1106 -> 1037 ms (-6.2%) | bitwise identical |
| Breeze-TTS-2 | breeze | 2.3% faster | - | waveform sha256 identical |

Reproduce with:

```sh
cargo build --profile release-fast --features vulkan --bin rust-model-inference
python3 tools/oracle/vulkan_q8_direct/bench_direct_kernel.py --rounds 5
cargo test --profile release-fast --features vulkan --lib \
  q8_cooperative_activation_staging_variants -- --ignored --nocapture
```

The switch stays off by default: the end-to-end gain is 2-3%, one of the six
architectures lost 2.6%, and the models that are not on this machine
(Qwen4, Nemotron-H, HY, Flung) are still unmeasured.

## The two lowest i-quant tiers (2026-12-30)

The same three legs, run on the local 1-bit exports. The official reference
is the upstream PyTorch implementation on the original safetensors weights;
the llama.cpp leg is the scalar oracle at pin `749f688f` (F32 KV, one
thread, greedy), the same one the 2026-12-08 run used; the engine is the
`release-fast` build with `parity-trace`.

```sh
RUSTFLAGS='-C no-vectorize-loops -C no-vectorize-slp' \
    cargo build --profile release-fast --features parity-trace --bin rust-model-inference
for export in Q4_0 UD-IQ2_XXS UD-IQ1_M UD-IQ1_S; do
  ./.venv/bin/python tools/oracle/qwen3/compare_pytorch.py \
      --model models/Qwen3-0.6B \
      --gguf models/Qwen3-0.6B-GGUF/Qwen3-0.6B-$export.gguf \
      --max-tokens 8 \
      --oracle /tmp/llama-oracle/build-rmi-parity/bin/llama-eval-callback
done
```

| export | prompt | official PyTorch | this repository | llama.cpp |
|---|---|---|---|---|
| `Q4_0` (control) | `17 + 25 =` | `16 22 488 220 17 20 284 220` | same | same |
| `Q4_0` (control) | `The capital of France is` | `785 6722 315 9625 374 3070 59604 334` | same | same |
| `Q4_0` (control) | `你好` | `108386 6313 104139 111728 103929 101037 11319 151645` | same | same |
| `UD-IQ2_XXS` | `17 + 25 =` | `16 22 488 220 17 20 284 220` | `108599 107605 3837 112934 46944 82587 1773 99817` | `60765 25 220 16 22 488 220 17` |
| `UD-IQ2_XXS` | `The capital of France is` | `785 6722 315 9625 374 3070 59604 334` | `136015 271 2303 18611 2303 18611 2303 5872` | **same** |
| `UD-IQ2_XXS` | `你好` | `108386 6313 104139 111728 103929 101037 11319 151645` | `60765 692 99357 271 142797 271 4710 4710` | `60765 692 99357 271 99357 271 99357 271` |
| `UD-IQ1_M` | `17 + 25 =` | `16 22 488 220 17 20 284 220` | `3253 198 19 198 17 198 198 198` | `8294 198 38264 198 3253 198 17 198` |
| `UD-IQ1_M` | `The capital of France is` | `785 6722 315 9625 374 3070 59604 334` | `6493 198 2652 198 2652 198 2652 198` | `198 785 4226 374 25 576 4226 374` |
| `UD-IQ1_M` | `你好` | `108386 6313 104139 111728 103929 101037 11319 151645` | `72572 5059 13935 198 1 19 1 198` | `145076 12982 84 271 16 13 330 7771` |
| `UD-IQ1_S` | `17 + 25 =` | `16 22 488 220 17 20 284 220` | `6801 311 198 576 2701 315 198 220` | `6801 311 220 16 13 220 16 13` |
| `UD-IQ1_S` | `The capital of France is` | `785 6722 315 9625 374 3070 59604 334` | `6207 271 198 11536 25 220 438 71` | `724 82 7417 78 374 279 825 315` |
| `UD-IQ1_S` | `你好` | `108386 6313 104139 111728 103929 101037 11319 151645` | `104973 108355 48934 57306 11 17714 0 698` | `121941 1055 198 65150 773 264 3738 198` |

(The engine stops before the end-of-text token; the reference reports it.
That is the only difference on the `Q4_0` rows.)

**The control says the setup is sound**: at `Q4_0` all three legs agree,
token for token, on every prompt.

**At one bit, the reference implementation itself does not reproduce the
official one.** On `UD-IQ1_M` and `UD-IQ1_S`, llama.cpp's greedy sequence is
as far from the official implementation's as this repository's is, and the
two do not agree with each other either. The first token of
`17 + 25 =` is `16` in the official implementation, `3253` here and `8294`
in llama.cpp.

So the question "which of the two is wrong?" has no answer at this tier:
the greedy sequence is not a stable function of the weights any more. That
is what a 1-bit tier does -- the logits move by more than the margin
between the top candidates, so a difference in the last bit of an
accumulator is enough to move the argmax.

**The 2-bit row says the same thing one tier earlier.** On `UD-IQ2_XXS` the
two implementations produce the *same* first tokens and then drift apart
(`60765 692 99357 271` on `你好`, then different continuations), and
llama.cpp's answer contains the official continuation with two junk tokens
in front of it (`60765 25 220` then `16 22 488 220 17`). The two
implementations are computing nearly the same thing; the top two candidates
are so close that the order is decided by noise.

**That is also why the greedy sequence is the wrong gate at this tier.**
The MiniCPM5 export matrix (`tools/oracle/minicpm5_moe/validation.md`)
compares greedy sequences and records IQ1_M and IQ1_S as the only two
exports that fail it; this measurement says the same criterion, applied to
a model where all three implementations are available, cannot tell a
defect from the tier.

**What this does *not* say**: that the IQ1 kernels are correct. That is a
separate claim, and it is checked separately -- bit for bit, against
llama.cpp's own kernels, in `tools/oracle/iq_types/` (see
`docs/develop/COMPLETED_NOTES.md` 4.102).

**And what it does not say either**: that the two implementations are
equally good. They agree on the early tokens, which says they compute
nearly the same logits; where they differ, the margin was thin. The
MiniCPM5 matrix records a much larger distance there (RMSE 0.925 on
IQ1_M), and that distance is still unexplained -- the kernels are ruled
out, so it is either the accumulation order or the path (which device
computed which tensor of a mixed export). TODO-130 carries that.

## Limits

* Only `Qwen3-0.6B` is covered; the other Qwen3 sizes do not inherit this
  result (`docs/develop/SUPPORTED_MODELS.md` says so explicitly).
* Only the CPU path, greedy decoding, one thread.
* The official reference runs in float32 on CPU; it is slow (about 8 s per
  generated token), which is why the comparison is a handful of prompts
  rather than a sweep.
* The prompt set is small and hand-picked; a near-tie flip would need a
  larger sweep to surface.
* The per-layer trace comparison covers layers 0-2 of the engine side
  (`RMI_QWEN3_TRACE_LAYERS=0,1,2`); the first divergence is in layer 0, so the
  later numbers are propagation, not new divergences.
* The Vulkan numbers cover the 0.6B Q8_0 on one RTX 3060 Ti. They are not a
  property of the model: on the aarch64 host in `docs/develop/TODO.md`
  TODO-031 the resident decoder loses to the CPU, so the speedup is a
  device-and-host fact. **That aarch64 reading is itself under review**
  (TODO-031's table was measured on 2026-10-21, on a device another tenant
  held at 79-92%, and the operator set has changed since -- 33 shaders then,
  111 now), so treat it as *not yet established* rather than as a property
  of that host; TODO-031 carries the re-measurement checklist.
* The F32 KV device path is inside the model contract but not bitwise equal
  to the CPU, so a long greedy generation can diverge from the CPU answer
  (measured: after ~90 tokens). The F16 KV path is bitwise equal and is the
  one to use when the answer has to match the CPU exactly.
