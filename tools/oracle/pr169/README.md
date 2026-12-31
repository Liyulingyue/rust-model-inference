# PR #169 real-weight verification

This directory pins the independent CPU reference and the acceptance boundaries for
EmbeddingGemma-2, PhysBrain1.5-2B and Occamy-1.0.

**Scope on this branch**: only the Occamy-1.0 work is here. The EmbeddingGemma-2 and
PhysBrain1.5-2B sections are kept because the Occamy verification shared this record
(one oracle run, one set of hashes); their model code lives on other branches, so
their commands do not run here.
`verification.json` records the exact GGUF hashes, formats and measured errors.
Lossless loading/layout/token IDs are checked exactly. Quantized matmul, activation
rounding and approximate nonlinear operators use numerical checks, as requested;
none of the following results is a claim of whole-model bitwise parity.

## Inputs and reference

On the validation machine `models` points to
`/Users/gouzi/Documents/git/rust-model-inference/models`. All downloads and local
conversions remain there; no weights or temporary reference checkout are committed.
Dependencies use the repository `.venv`, and Cargo uses a repository `target`.

The reference is ggml-org/llama.cpp commit
`11fe02151f79c41d0d4af7da708755d73b9c0da6`. Use a **temporary checkout**:

```sh
git clone https://github.com/ggml-org/llama.cpp target/pr169/llama.cpp
git -C target/pr169/llama.cpp checkout 11fe02151f79c41d0d4af7da708755d73b9c0da6
tools/oracle/pr169/build.sh target/pr169/llama.cpp target/pr169/oracle-build
RMI_ORACLE_SCALAR=1 tools/oracle/pr169/build.sh target/pr169/llama.cpp target/pr169/oracle-scalar-build
```

The build disables Accelerate, BLAS, GPU backends and KleidiAI. The optional scalar
build also disables NEON and llamafile and turns off FP contraction, and it now
disables ggml's own x86 ISA defaults (`GGML_SSE42/AVX/AVX2/FMA/F16C/AVX512*/AVX_VNNI/AMX`) plus the SSE2 layer itself, so the "scalar" build is scalar on x86 too and
not only on ARM. `GGML_NATIVE=OFF` alone does not do that: it only drops
`-march=native`, while ggml's own defaults stay on. The SSE2 layer cannot be
switched off from the command line at all -- ggml's own `<immintrin.h>` defines
`__SSE2__` again, so `-U__SSE2__` is empty and the SSE2 branches (the
vector-order LayerNorm and softmax reductions) still compile in. The switch
therefore happens in the source (`GGML_RMI_NO_SSE2`); the switch and the flag
set come from `tools/oracle/shared/scalar_oracle.sh`, the one place that knows
how to build a scalar oracle. The scalar build skips the
mtmd tools, because the vendored miniaudio refuses to compile without SSE2;
the scalar mode is for the text path. The patch only
adds checkpoint dumps and greedy token reporting, without changing model math.
Dumps are contiguous native little-endian F32 on the tested Apple Silicon machine;
`index.tsv` includes names and full shapes. Create a fresh, empty dump directory
before every run: the index and Rust traces append to existing files.

## Tokenizer and contracts

```sh
cargo test --profile release-fast --features parity-trace --test pr169_tokenizer_oracle -- --ignored --test-threads=1
cargo test --profile release-fast --test embeddinggemma_2 --test physbrain_1_5_2b
```

Tokenizer cases include empty input, English, Unicode, whitespace, ChatML and
ordinary tool/thinking added tokens. EmbeddingGemma token IDs are checked against
HF fixtures in its text Oracle. PhysBrain converter preserves CONTROL vs
USER_DEFINED token types and write llama.cpp-compatible 32-bit metadata.
PhysBrain RoPE spans the full 128-dimension head.

To reproduce the local conversions from downloaded safetensors:

```sh
./.venv/bin/python -m tools.converter.physbrain.convert_physbrain --hf-dir models/PhysBrain1.5-2B --out-dir models/PhysBrain1.5-2B-GGUF
./.venv/bin/python -m tools.converter.embeddinggemma2.convert_embeddinggemma2 --help
```

Never replace a GGUF while a process maps it. The historical EmbeddingGemma
filename ends in `F16`, but its actual tensor types are Q8_0/BF16/F32.

## Text logits and generation

Example for PhysBrain (Bash/Zsh; preserve the trailing newlines with `-p`):

```sh
prompt=$<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
<think>

</think>

'
mkdir -p target/pr169/text-reference
RMI_ORACLE_DUMP=target/pr169/text-reference RMI_ORACLE_FILTER='^result_output$' \
  target/pr169/oracle-build/bin/llama-eval-callback -m "$RMI_PHYSBRAIN_1_5_2B_TEXT" \
  -p "$prompt" -n 8 -c 512 -ngl 0 -t 8 -fa off -ctk f16 -ctv f16 > target/pr169/text-reference.log 2>&1
cargo build --profile release-fast --features parity-trace --bin rust-model-inference
RMI_PARITY_TRACE=target/pr169/text-rust.jsonl RMI_PARITY_FILTER='qwen35.prompt_ids,prompt_ids,result_output' \
  target/release-fast/rust-model-inference --model "$RMI_PHYSBRAIN_1_5_2B_TEXT" \
  --prompt 'What is 2+2?' --max-tokens 8 --max-context 512 --threads 8 --kv-cache f16 > target/pr169/text-rust.log 2>&1
./.venv/bin/python -m tools.oracle.shared.compare_text target/pr169/text-rust.jsonl target/pr169/text-reference target/pr169/text-reference.log --relative-l2 0.05
```

Use the other model's text path for the other rows in `verification.json`.
PhysBrain requires `--kv-cache f16` in Rust and `-ctk f16 -ctv f16` in llama.cpp.
Bounds are regression envelopes for these fixtures: PhysBrain 0.05 and
Occamy 0.10. They are not accuracy guarantees for arbitrary prompts.
The comparator rejects missing prompt IDs, steps, shapes, payloads and nonfinite
values, and checks every vocabulary logit at the final prefill row and each decode.
It requires exact greedy IDs when both runs follow their own generated history.

Occamy's scalar comparison uses `RMI_SCALAR=1` on Rust and
`oracle-scalar-build/bin/llama-eval-callback` above. Its eight greedy IDs match.
The normal SIMD reference chooses a different token at step 4 (zero based), with
only a 0.00937 top-two logit margin. To compare default approximate kernels fairly,
replay that reference's tokens rather than comparing logits on different histories:

```sh
RMI_TEXT_MODEL="$RMI_OCCAMY_TEXT" RMI_LLAMA_REFERENCE_LOG=target/pr169/text-reference.log \
  RMI_PARITY_TRACE=target/pr169/teacher.jsonl RMI_PARITY_FILTER='prompt_ids,teacher_forced_ids,result_output' \
  cargo test --profile release-fast --features parity-trace --test pr169_teacher_forcing -- --ignored
./.venv/bin/python -m tools.oracle.shared.compare_text target/pr169/teacher.jsonl target/pr169/text-reference target/pr169/text-reference.log --relative-l2 0.10 --teacher-forced
```

For that command first regenerate `text-reference` with the Occamy model. Replay
verifies the exact complete history and reports both argmax sequences; it does not
claim that different greedy sequences agree.

## Vision projections and DeepStack

`llama-mtmd-debug -p encode --image blue -n 512` supplies already normalized RGB
floats `[0,0,1]` directly. It does **not** preprocess a blue PNG. The Rust tests use
that identical input and compare all projected values, including all three
PhysBrain DeepStack outputs in the reference's token/feature order.

Occamy enters `models::qwen35::vision` through the actual hybrid CLI. Its
normal F16 kernel uses F32 activations on the tested SIMD host.
PhysBrain enters `models::qwen3::vision`, including DeepStack, and widens weights
while keeping activations in F32. Use `widen_projector.py` for each reference
projector to widen the same weight values exactly and separate architecture/layout
errors from the reference's extra F16 activation rounding. Rust still loads the
original F16 projector in all three tests.

For Occamy, create an exactly widened F32 reference projector and set
`RMI_OCCAMY_VISION_REFERENCE`. For PhysBrain, create a local F32 reference
projector, then substitute that projector and its text model in the reference command above:

```sh
PYTHONPATH=target/pr169/llama.cpp/gguf-py ./.venv/bin/python tools/oracle/pr169/widen_projector.py "$RMI_PHYSBRAIN_1_5_2B_MMPROJ" models/PhysBrain1.5-2B-GGUF/mmproj-physbrain-1.5-2b-oracle-F32.gguf
```

Set `RMI_PHYSBRAIN_VISION_REFERENCE` to that dump and run `physbrain_vision`. Both
tests require relative L2 < 0.01. The widener asserts that every dequantized
weight is exactly preserved. The actual Occamy/PhysBrain projection relative
L2 is 0.3362% / 0.4601% against F32 activations. The original F16
execution differs by 2.68% / about 4.42%, respectively. This is numerical
validation,
not equality with the original F16 execution or a bitwise parity claim.

Loader payload/layout tests also compare lossless operations exactly. Qwen3-VL now
uses the existing vision RoPE operator; production precompute preserves supplied
weights instead of silently requantizing them to Q8. Keeping F32 caches increases memory
use and may affect throughput; no performance improvement is claimed.

## Real CLI smoke

The final Occamy run identifies a solid RGB `[0,0,255]` 64x64 PNG as
`Blue` / `blue`. Each CLI resizes it to 96x96 (nine vision tokens). Use a matching
PNG with the corresponding text/mmproj paths:

```sh
target/release-fast/rust-model-inference --model "$RMI_OCCAMY_TEXT" --mmproj "$RMI_OCCAMY_MMPROJ" --image path/to/blue-64.png --prompt 'Reply with one word: what color is this image?' --max-tokens 8 --max-context 256 --threads 8 --temperature 0
```

The original F16 llama.cpp multimodal CLI also answers `blue` with
`--image-min-tokens 9 --image-max-tokens 9`. This is a semantic smoke check; its
generation template is not asserted identical to Rust. PhysBrain also
identifies the blue-image fixture correctly. Its numerical acceptance remains the
separate tokenizer, text-logit and full projection tests above.

## EmbeddingGemma-2 and regression checks

```sh
cargo test --profile release-fast --test embeddinggemma_2_text_oracle --test embeddinggemma_2_multimodal_oracle --test embeddinggemma_2_smoke --test embeddinggemma_2_vision_smoke --test embeddinggemma_2_audio_smoke -- --nocapture
cargo test --profile release-fast --features vulkan --test embeddinggemma_2_device_parity -- --nocapture
./.venv/bin/python -m unittest tools.converter.utils.test_model_metadata tools.oracle.shared.test_compare_text
cargo fmt --all -- --check
cargo check --profile release-fast --features vulkan,parity-trace --lib --bin rust-model-inference
```

HF `transformers` 5.19.0 fixtures cover five text inputs including 552 tokens across
the sliding-window boundary, vision/audio tower outputs, projected soft tokens,
and final 768-dimensional embeddings. Text uses cosine >0.999 and relative L2
<0.03; tower/projection relative L2 <1e-4; final media embedding relative L2 <0.02.
Fixture generators are in `tests/oracle/run_embeddinggemma2_*_oracle.py`.
CLI supports `--embedding --image ...` or `--embedding --audio ...` with the single
GGUF; simultaneous image/audio and video are explicitly rejected.

### The embedding endpoint over HTTP (2026-12-15)

The CLI could embed a text, an image and an audio clip out of the single GGUF,
but the server refused every media request with `Multimodal embedding requires
--mmproj on server startup`: the endpoint routed by "is there an mmproj", and
EmbeddingGemma-2 -- whose three towers live in one file -- was not in that
routing. The endpoint now takes the model's own branch, and the thread count
is resolved once at startup instead of being passed as `0` (which
`ComputePool::new(n.max(1))` turned into a single thread).

| request | before | after |
| --- | --- | --- |
| text `/v1/embeddings` | 200 (single-threaded) | 200 |
| image `/v1/embeddings` | **400 "requires --mmproj"** | **200**, relative L2 **1.5e-8** against the CLI |
| audio `/v1/embeddings` | **400** | **200**, relative L2 **2.1e-8** against the CLI |
| video `/v1/embeddings` | 400 | 400 "EmbeddingGemma video embedding is not implemented" |

The 1e-8 is the CLI's nine-decimal print, not a difference in the model. The
thread count is what the media path runs on: one 768x768 image over HTTP takes
41.8 s with `--threads 1` and 11.6 s with `--threads 8`.

`tests/embeddinggemma_2_http.rs` pins this (real weights; it skips without
them). It needs the server binary:

```sh
cargo build --profile release-fast --bin rust-model-server
RMI_EMBEDDINGGEMMA_2=/path/to/embeddinggemma-2-F16.gguf \
  cargo test --profile release-fast --test embeddinggemma_2_http
```

### The vision tower's device attention (2026-11-06)

The vision tower's attention runs on the device. Gemma4's vision tower attends
in both directions over every patch, which the decoder-shaped device attention
cannot express: the score shader applies a causal limit and scales by
`1/sqrt(head_dim)`, while Gemma4 uses no mask and a unit scale. The tower
therefore uses the fused bidirectional kernel (`AttentionRuntime` in
`src/vulkan/ops.rs`, `shaders/glsl/attention_online.comp`), which is F32 and
takes both the mask and the scale as arguments.

`tests/embeddinggemma_2_device_parity.rs` pins the device tower to the CPU one
on a 768x768 image (2304 patches, the tower's default output length): relative
L2 **0.00000858**, cosine **1.00000000**.

One 768x768 image takes **14.3 s** on the CPU, **6.3 s** with the automatic
policy and **6.8 s** with `--compute vulkan`. A short text prompt (0.08 s CPU)
and a 2 s mono clip (1.24 s CPU) stay on the host under the automatic policy,
where they are faster; `--compute vulkan` offloads them as asked.

### The vision tower's CPU attention (2026-12-15)

The CPU attention was the tower's largest single cost, and not because of its
arithmetic: 16 layers of 2304x2304x12 heads x 64 dims is ~130 GFLOP, a
fraction of a second on this box. The implementation paid for it three times
over -- one `vec![0.0; n_patches]` allocation per (patch, head) task, 11
billion `dot_f32` calls of 64 elements each, and a hand-written scalar value
reduction.

Two changes, both measured on an x86_64 Core Ultra 5 125H (8 threads,
`release-fast`, 768x768 image):

| | before | after |
| --- | --- | --- |
| the tower's attention, 16 layers | **8.50 s** | **4.54 s** (1.87x) |
| the whole image, CPU, end to end | **18.5 s** | **14.5 s** (1.27x) |

1. **The query block** (`src/models/embeddinggemma2/vision.rs`). The tower now
   walks 16 queries at a time, so each K vector is read once for the block
   instead of once per query, and the score rows come from one per-worker
   buffer instead of one allocation per task. The score row of a (query, head)
   pair is still produced in the same order and goes through the same
   `softmax_inplace`, so only the value reduction's rounding differs.
2. **The shared value reduction** (`src/ops/attention_value.rs`). Its AVX2 and
   NEON forms were dimension-outer: for each dimension block they walked every
   token, which read 32 of every 64-byte line and streamed the whole value
   matrix once per block -- a 64-wide head was walked eight times. The forms
   are now token-outer, so each token's value vector is read once and the
   score is broadcast once for the whole width. **The accumulation order per
   element is unchanged**, so the result is bit-for-bit the one the old form
   produced; `the_token_outer_form_matches_the_dimension_outer_one_bitwise`
   pins that over ten shapes.

The second change is a shared-operator fix, so it touches every caller of
`attention_value_reduce` (Unlimited-OCR, Ming Image, SenseNova-U1, Z-Image's
DiT and text tower, AuK, Aion, Idol and YuE2). Because the output is
bit-identical, their results are bit-identical too.

Numbers:

| check | result |
| --- | --- |
| vision tower vs the HF fixture | relative L2 **1.07e-5** (bound 1e-4), cosine **1.00000000** |
| vision text vs the HF fixture | relative L2 **9.3e-6** |
| final image embedding vs the HF fixture | relative L2 **0.0164** (bound 0.022) |
| device tower vs the CPU tower | relative L2 **6.31e-6** (the same run before the change: 6.22e-6) |
| `cargo test --profile release-fast --lib` | 2230 passed, 0 failed, 157 ignored |

The device path is unchanged, so the automatic policy still takes the vision
tower's attention to the device; the CPU path is the one that got faster.

### The vision tower's CPU FFN activation (2026-12-15)

The FFN was the tower's largest cost after the attention, and the first
attribution of it was wrong. The arithmetic is 3 x 2304 x 768 x 3072 x 2 =
32.6 GFLOP per layer, which ran in ~400 ms, so it was recorded as 81 GFLOPS --
21% of this box's AVX2 peak -- and filed as "the kernel is already near the
limit, speed it up by changing the algorithm". Measured in isolation, in one
process, back to back, over the tower's real shapes and BF16 weights:

| projection | time | GFLOPS |
| --- | --- | --- |
| gate [768 -> 3072] | 93.8 ms | **115.9** |
| down [3072 -> 768] | 108.0 ms | **100.7** |
| fused gate+up [768 -> 6144] | 173.4 ms | 125.4 |

The kernels are at 100-125 GFLOPS; 62 ms of the 400 ms was not a matmul at all.
It was the activation, which was a serial scalar loop over 2304 x 3072 =
7.1 million elements per layer (1.13e8 `gelu` calls over the 16 layers) that
never went to the pool -- so 7.4% of the whole image ran on one of the eight
cores.

The activation now runs over the pool, through the shared `gelu_mul_inplace`,
which writes the product into the `up` buffer, so the down projection reads
`up_buf` instead of `gate_buf` -- the convention llama's Gemma-2 branch uses.
The values are bit-for-bit the ones the serial loop produced (`gelu(gate) * up`
and `up *= gelu(gate)` are the same product, and IEEE multiplication is
commutative), and `the_pooled_activation_matches_the_serial_one_bitwise` pins
that over pool widths 1, 2 and 8.

| form | per layer | 16 layers |
| --- | --- | --- |
| serial scalar (before) | 62.1 ms | **993 ms** |
| over the pool, exact `gelu` (shipped) | 14.3 ms | 229 ms |
| over the pool, shared SIMD `gelu_mul_approx_inplace` | 3.4 ms | 54 ms |

The SIMD form is faster still, but its tanh is a polynomial approximation, so
it would make the tower's output differ from the reference (about 1e-8
relative here) -- and the extra 10.9 ms per layer cannot be measured on this
host at all: removing the activation outright moves the end-to-end time by
0.3-0.65 s, while the run-to-run swing is +-0.7 s. So the exact form ships.

The fixture numbers are unchanged, bit for bit:

| check | result |
| --- | --- |
| vision tower vs the HF fixture | relative L2 **1.07e-5** (bound 1e-4), cosine **1.00000000** |
| vision text vs the HF fixture | relative L2 **9.3e-6** |
| audio tower / audio text vs the HF fixture | relative L2 **1.7e-6** / **1.6e-6** |
| `cargo test --profile release-fast --lib` | 2231 passed, 0 failed, 157 ignored |

The device path needs a re-measurement on a host with a real GPU, because the
CPU path is the one that got faster here and every device number recorded so
far comes from either lavapipe or another machine. `device_recheck.sh` does
that in one command:

```
tools/oracle/pr169/device_recheck.sh <embeddinggemma-2 GGUF> [IMAGE] [ROUNDS]
```

It builds `release-fast` + `vulkan`, times one 768x768 image under
`--compute cpu / auto / vulkan` (the order rotates every round, and it reports
the minimum and the median), prints the final media embedding's CPU-vs-device
relative L2 for each device mode, and runs the device parity test for every
tower's CPU-vs-device relative L2 -- the attention's reduction contract delta,
the shader's compensated `add_pair` sum against the CPU's F32 FMA
accumulation. On this repository's box (lavapipe) it reports 12.4 / 18.6 /
34.6 s for the three modes, 0.00628 and 0.00686 for the media embedding, and
6.31e-6 for the tower; the timings are the software rasteriser, not a GPU.

The text tower's and the audio tower's projections now take the device under
the automatic policy as well (2026-12-16): the explicit policy gate is gone,
and the shared shape rule inside `try_vulkan_rows` decides -- the shape has to
be big enough to pay for the dispatch, and the policy only says whether the
device is allowed at all.

That last sentence is now the difference between the two policies
(`ComputePolicy::shape_pays_for_dispatch`): `--compute vulkan` is the forced
one, and it has **no** size threshold -- everything that is wired goes to the
device, so the trace shows no `gate-rejected` at all. `--compute auto` is the
judgement one: the shape decides, and a short prompt stays on the host. The text tower's attention takes the device too, with
a new token-distance band mask (the sliding layers see the keys within 512
tokens of the query, in both directions); the audio tower's conformer attention
stays on the host, because it measures 1% of the audio path's arithmetic
(1.1 ms per layer over 12 layers) and the kernel it would need -- a relative
position bias with a tanh gate -- does not exist.

The towers' measured CPU-vs-device relative L2 (this host's **Intel iGPU** --
the box has no discrete GPU, and `lavapipe` is the ICD the CI uses): the
vision tower 6.31e-6, the text tower 7.74e-3 over 260 tokens and 9.03e-3 over
1108, the audio tower 1.53e-6. The text tower's number is the device's F16
matmul rounding the activations (TODO-060); the band's own contribution is
checked by turning the band off, which sends the 1108-token case to 2.32e-1.

The device and the CPU still differ on the media path as a whole. The
remainder is not in the attention: the device's F16 matmul rounds the
activations to F16 (ggml parity) while the CPU's F16 kernel converts only the
weights and keeps the activations in F32, so the CPU path is the more precise
of the two. See TODO-060. The final media embedding's relative L2 is
*input dependent*: 6.28e-3 over a smooth image, 3.12e-2 over a high-frequency
one, so the figure is not a bound.

On this host's iGPU the device path is **slower** than the CPU -- the image
path 22.8 s against 12.4 s, the text tower alone 6.78 s against 1.89 s -- and
it is not a startup cost (a resident server pays it on every request). The
reason is measured: one dispatch costs about 22 ms on the iGPU, and the text
tower's 218 small projections are 136 MFLOP each. A discrete GPU's submission
costs about 20 us, so the same shape rule means something 1000x different
there; that gap is TODO-107's open item, and the discrete GPU's numbers are
still unmeasured.

The focused Qwen3.5 run excludes the previously failing
`qwen35_config_rejects_invalid_tensor_dimensions`. The NEON LayerNorm stride bug
that skipped four of every eight values is repaired; both its new lane/tail
regression and the previously failing grouped-variance test are included. The
prefill trace regression is also fixed and included. No full-suite pass, GPU
numerical alignment, robot-action execution or performance benchmark is claimed.

## Occamy-1.0 re-verification on the aarch64 box (2026-11-05)

The `Occamy-1.0` branch (from `main`) was re-verified with the real weights on
an aarch64 host (aarch64 box, 8 inference threads, `release-fast`). Both
files match the hashes in `verification.json`: `occamy-1.0-Q8_0.gguf`
(`9bd6ecea…`, 36,903,139,456 bytes) and `mmproj-occamy-1.0-F16.gguf`
(`8f827a1e…`, 899,282,944 bytes).

| check | result |
| --- | --- |
| greedy ids vs llama.cpp | **8/8 identical**, and identical to the recorded default row |
| vision projection relative L2 | **0.00070317** (bound 0.01; the Apple Silicon run measured 0.00336136) |
| tokenizer vs the pinned llama.cpp tokenizer | exact on every fixture |
| CLI smoke | the 64x64 blue PNG answers `blue`, 9 vision tokens, CPU and Vulkan alike |

The per-step logits envelope does not transfer across hosts. This host measures

```
0.08729171 0.04906173 0.02428209 0.02397511 0.03363240 0.06843563 0.11983501 0.08049776
```

against the recorded Apple Silicon run

```
0.08481082 0.07745719 0.03895792 0.04257759 0.04971924 0.07071221 0.06171023 0.05796181
```

so step 6 lands at 0.11984, above the recorded bound of 0.1, while the recorded
run's own maximum was 0.08481 — the envelope was already close to its edge. The
argmax agrees with llama.cpp at every step on both hosts. The fragile step is
step 4, where llama.cpp's top-two margin is 0.247 but the Rust's is 0.039: a
host difference can flip that token, which is what the recorded run saw.

The CPU and the device path also choose different greedy tokens for this
checkpoint — CPU `2 + 2 = 4`, device `2 + 2 equals **4**.` — and that reproduces
identically on `origin/main` without any of the Occamy work, so it is not
caused by it. The earlier roadmap note that occamy-1.0 matches bit for bit
between GPU and CPU at `--temp 0` was measured with a different weight set.

Commands are in `verification.json` under `occamy_reverification_2026_11_05`.

## The upstream PyTorch reference (2026-11-06)

The GGUF is a conversion of `Accio-Lab/occamy-1.0`, and llama.cpp is another
port of the same architecture. The upstream weights (13 safetensors shards plus
`model-visual`, 65.40 GiB) were fetched from ModelScope, together with the
tokenizer files the Hugging Face mirror's file list omits.

`pytorch_reference.py` runs them through transformers' own
`Qwen3_5MoeForConditionalGeneration` (5.19.0, bfloat16, CPU) on the engine's
exact 19-token prompt, and `compare_pytorch.py` compares the dumps.

The greedy output agrees token for token with both other implementations:

| implementation | greedy ids |
| --- | --- |
| upstream PyTorch (BF16) | 17 478 220 17 283 220 19 248046 |
| llama.cpp (pinned `11fe0215`) | 17 478 220 17 283 220 19 248046 |
| this engine (Q8_0 GGUF) | 17 478 220 17 283 220 19 248046 |

The final prefill row, relative L2 over all 248,320 logits:

| pair | relative L2 |
| --- | --- |
| engine vs llama.cpp | 0.08729171 |
| engine vs upstream PyTorch | 0.12501672 |
| llama.cpp vs upstream PyTorch | 0.10422619 |

The two independent implementations differ from each other by more than the
engine differs from llama.cpp, so the row-level spread is the port difference of
a 37B sparse hybrid MoE rather than an engine defect: the engine implements the
GGUF contract, and the GGUF is llama.cpp's. This is the same shape as the
ZDTaichu5.0 result, where the upstream PyTorch path and llama.cpp differ by
4.54 and the engine follows the GGUF.

Speed, same prompt, same machine:

| | load | prefill (19 tokens) | decode |
| --- | --- | --- | --- |
| upstream PyTorch, CPU, BF16 | 46.3 s | 11.59 s | 0.90 tok/s |
| upstream PyTorch, aarch64 box, BF16 | 388.4 s | 2.75 s | 4.71 tok/s |
| this engine, CPU, Q8_0, 8 threads | ~40 s (mmap) | 1.09 s | **15.2 tok/s** |
| this engine, Vulkan, Q8_0 | ~40 s (mmap) | **0.63 s** | 3.8 tok/s |

The engine's CPU decode is 17x the upstream CPU decode: it reads only the eight
active experts per layer in Q8_0 and uses the NEON kernels, while the reference
runs transformers' fallback kernels without `causal_conv1d` or
`flash-linear-attention`. Those PyTorch numbers are therefore a floor, not an
optimized reference. On the GPU the reference is slightly ahead of the engine's
device path (4.71 against 3.8 tok/s) while the engine wins the prefill by 4.4x
(0.63 against 2.75 s).

The vision side is **not** compared, and the numbers say why. The upstream
tower is a Qwen3-VL style merger with its own position embedding interpolation
and preprocessing, while the mmproj here is llama.cpp's CLIP tower, so the
two are not the same function. For information only: the upstream features
differ from the llama.cpp dump by relative L2 **0.74595491**, while this
engine differs from that same dump by **0.00070317**. The engine follows the
GGUF contract, which is llama.cpp's, and the GGUF was converted from the same
safetensors the upstream weights come from.

`pytorch_reference.py` can still produce the upstream vision dump; the vision
tower wants the patchified sequence in the `(-1, C, temporal_patch, patch,
patch)` layout, which is 1024 rows of 1536 values for a 512x512 input.
