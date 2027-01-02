# ACE-Music-V1-Flash

A three-stage music generator: a looped Qwen3.5-2B language model writes
music tokens, a flow-matching DiT turns them into audio latents, and a
spectrogram decoder renders the waveform.

> **The ledger for this model is
> [#432](https://github.com/Liyulingyue/rust-model-inference/issues/432).**
> Every ACE-Music step lands there: the issue's body is the current state
> and what is still owed, and one comment per landing records the step and
> its gate. This document is the engineering view; the issue is the
> chronological one.

Current status: **the contract, the converter, the loop's arithmetic, the loop
session and the stage vocabulary are landed, and the language model's parity
gate against the upstream reference is closed** — sixteen greedy steps agree
and the logits agree to 2 × 10⁻⁵. The **diffusion transformer is landed as
well**: its two text towers run on the shared trunk and agree with the
upstream to 7.8 × 10⁻⁵, its main tower (the bidirectional attention, the
alternating reversed gated-delta-net scan and the refiner band) agrees to
8.6 × 10⁻⁶, the flow model's velocity agrees to 1.2 × 10⁻⁴, and its seeded
noise and flow samplers match the upstream bit for bit. The **spectrogram
decoder** agrees with the upstream to 2.8 × 10⁻⁶ on the waveform (eight
frames) and to 3.8 × 10⁻⁶ on two frames. The **pipeline that joins the
stages is landed too**: the language model writes the plan and the music
tokens, the plan becomes the diffusion transformer's two conditions (the
upstream's own texts, byte for byte), and the transformer and the decoder
turn the tokens into audio — the latents agree with the upstream to
1.4 × 10⁻⁴ and the waveform to 1.0 × 10⁻⁴. The **upstream's streaming
recipe is landed as well**: the song is cut into windows of 768 frames with a
256-frame overlap, every window is denoised on its own and the windows' audio
is blended where they overlap — the waveform agrees with the upstream to
5.9 × 10⁻⁵, the **two-window** case's latents to 8.0 × 10⁻⁵, and the
timeline's own arithmetic (the window schedule, the cross-fade, the
published boundary) to the upstream **bit for bit**. The **CLI** (`--song`) and the
**HTTP** route (`POST /v1/audio/song`) both render a song, and the CLI's
`--prompt` and the HTTP's chat route still build the upstream's own prompt
and reproduce its greedy output, in BF16 and in Q8_0. What is still missing
is the upstream's *drafter* (the DSpark draft model). The pinned reference is
[tools/oracle/ace_music](../../tools/oracle/ace_music/README.md), the
converter is `tools/converter/ace_music/`, the engine's contract, execution
plan and boundary operation are in `src/models/ace_music/`, and the acceptance
gates are in [validation.md](../../tools/oracle/ace_music/validation.md).

The converted package reads back with the repo's own reader: the language
model's dimensions, the 32-visit plan, the injection's epsilon and the music
token block all come out of the GGUF exactly as the contract says
(`RMI_ACE_MUSIC_MODEL=... cargo test --profile release-fast --lib ace_music
-- --ignored`).

## Why this is new work

The release is not one model. It is a pipeline of five safetensors
components, and the pipeline crosses three different compute shapes:

| stage | what it computes | shape |
| --- | --- | --- |
| `lm` (+ `loop`) | 24 physical layers run as 32 logical visits; every visit keeps its own KV and recurrent state | an autoregressive LM |
| `dit` | a flow-matching transformer over a packed window of prompt / lyric / vocal reference / t-token / audio | a diffusion model |
| `decoder` | SnakeBeta convolutions over a spectrogram | a convolutional decoder |

The `drafter` is a fifth component: a DSpark draft model for the LM stage.

None of these three stages exists in the repo. What exists is the *building
blocks*, and most of the work is wiring them into the pipeline semantics the
upstream defines.

## The model contract

### Components

| component | file | tensors | size (as shipped) |
| --- | --- | --- | --- |
| `lm` | `lm/model.safetensors` | 320 | 3.7 GB (BF16) |
| `loop` | `lm/loop/weights.safetensors` | 3 | 8 MB |
| `dit` | `dit/weights.safetensors` | 1003 | 5.5 GB (BF16) |
| `decoder` | `decoder/weights.safetensors` | 76 | 691 MB (F32) |
| `drafter` | `drafter/model.safetensors` | 64 | 2.9 GB (BF16) |

1466 tensors in one package (`general.architecture = "ace_music"`), each
component under its own namespace.

### The language model

A plain **Qwen3.5-2B text stack**, and the repo already knows that shape:

| key | value |
| --- | --- |
| `hidden_size` / `intermediate_size` | 2048 / 6144 |
| `num_hidden_layers` | 24 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 8 / 2 / 256 |
| `vocab_size` | 280845 |
| `linear_num_key_heads` × `linear_key_head_dim` | 16 × 128 (key dim 2048) |
| `linear_num_value_heads` × `linear_value_head_dim` | 16 × 128 (value dim 2048) |
| `linear_conv_kernel_dim` | 4 |
| `rope.dimension_count` / `dimension_sections` | 64 / `[11, 11, 10, 0]` |
| `rope.freq_base` | 1e7 |
| `full_attention_interval` | 4 (full attention at layers 3, 7, 11, 15, 19, 23) |
| `attn_output_gate` | true (the gate is fused into `q_proj`: `[2 × q_width, hidden]`) |
| `tie_word_embeddings` | true (no separate output head is shipped) |

The dimensions satisfy the Qwen3.5 parser's own formulas exactly:
`conv_dim = 2 × key_dim + value_dim = 6144`, `value_dim = state_size ×
time_step_rank = 2048`, `head_v_dim = inner_size / time_step_rank = 128`.

### The loop

The loop is **not a new architecture**: it is a layer-list expansion of the
physical stack.

```
physical 24 layers  →  logical 0..8 + (8..16) × depth + 16..24
```

The release ships `depth = 2` (the upstream default, overridable through
`ACEMUSIC_LOOP_DEPTH ∈ {1, 2, 3}`), so one generation runs **32 logical visits
over 24 physical layers**, with the layers 8..15 executed twice.

| key | value |
| --- | --- |
| `loop.depth` | 2 |
| `loop.prelude` / `core` / `coda` | 8 / 8 / 8 |
| `loop.core_start` / `core_end` | 8 / 16 |
| `loop.injection` | `orthoinj` |
| `loop.ortho_eps` | 1e-6 |
| `loop.state_seed` | 42 |

The injection itself (upstream `loop_boundary.py`):

```python
retained = state * decay
value, anchor = retained.float(), write.float()
coefficient = (value * anchor).sum(-1, keepdim=True) / (anchor.square().sum(-1, keepdim=True) + eps)
retained = (value - coefficient * anchor).to(retained.dtype)
state = retained + write
```

with `scale = softplus(dt_bias)` and `decay = exp(-softplus(dt_bias) · exp(log_a))`
from `lm/loop/weights.safetensors`.

**Where the injection happens** (upstream `lm_loop_native.py`, the pre-hooks
the native backbone runs at the start of each core visit):

* the **first** core visit throws the prelude's hidden state away and starts
  from the position table:
  `state = initial_state[token_positions]`, and the write it keeps is
  `write = linear(hidden + residual, projection) · scale`;
* every **later** core visit decays the previous visit's output and adds
  *the same* write: `state = inject(hidden, decay, write, eps)`.

Two consequences the engine has to honour: the write is computed **once**, in
the first core visit, and the first core visit's state comes from a table
indexed by the **absolute token position**.

### The initial state table

The table is not in the checkpoint: the upstream generates it at run time.

```python
generator = torch.Generator().manual_seed(42)
initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
```

`context` is 24576 and `width` is 2048, so the table is 50 million values.
Reproducing it needs torch's random stream exactly, which means four
transcribed pieces of torch 2.15:

| piece | what it decides |
| --- | --- |
| `MT19937RNGEngine.h` | the engine's 32-bit draw; `random64` puts the **first** word in the high half |
| `DistributionsHelper.h` | `uniform_real`: the low 24 bits of a draw, scaled by `1 / 2^24` |
| `DistributionTemplates.h` | `normal_fill`: **one uniform per element first**, then the Box-Muller transform over blocks of sixteen |
| the same header | a table whose length is not a multiple of sixteen recomputes its **last sixteen** values from a fresh block of uniforms |

The transform itself is `radius = sqrt(-2 · log(1 - u1))`,
`theta = 2π · u2`, the cosines in the first half of the block and the sines in
the second.

**The upstream's table is hardware-path dependent.** torch has two
implementations of the transform: the portable scalar one and an AVX2 one
whose `log`, `sin` and `cos` are polynomial approximations (`avx_mathfun.h`).
They differ by about one float32 step of the transcendental, which the
upstream never notices because it casts the table to bfloat16 right after.
The engine implements the portable path (`ATEN_CPU_CAPABILITY=default`) and
keeps the table in float32, because its arithmetic is float32 throughout;
the pinned constants and the measured AVX2 deviation are in
`tools/oracle/ace_music/`.

### The music vocabulary

The 280845-token vocabulary decomposes as:

| ids | count | what |
| --- | --- | --- |
| 0..248043 | 248044 | the base BPE vocabulary |
| 248044..248076 | 33 | the Qwen3.5 specials (`<\|endoftext\|>`, `<\|im_start\|>`, …) |
| 248077..280844 | 32768 | the music tokens `<\|00000\|>`..`<\|32767\|>` |

The upstream's stage protocol makes the block a hard boundary: the `plan`
stage may emit **any token but a music token**, the `abc` stage is limited to
the text vocabulary, and the `music` stage emits **nothing but** music tokens.
The engine's copy of that protocol — the three stages, their vocabulary masks
and their prompt shapes — is `src/models/ace_music/stages.rs`.

### The diffusion transformer

| key | value |
| --- | --- |
| main tower | 24 layers, hidden 2048, intermediate 6144, the same 3:1 GDN/attention mix as the LM |
| text towers | `prompt_encoder` and `lyrics_encoder`, 24 layers each, hidden 1024, vocab 248320 |
| refiner band | layers 18..23 carry `refiner_key` / `refiner_value` / `refiner_scale` |
| timestep embedding | `t_embed.mlp` — a 256-wide sinusoidal input into a 2-layer MLP |
| music embedding | `embeddings.ace_music_token_embed` (32768 × 512) projected to the tower width |
| flow head | `flow_head` predicts the 128-channel latent velocity |
| projections | `lyric_proj`, `prompt_proj`, `src_proj`, `target_proj`, `proj_in`, `proj_out` |
| sampler | 50 steps, `cfg_scale` 1.0, `guidance_mode` `apg`, `shift` 1.0 |

### The decoder

| key | value |
| --- | --- |
| latent width / channels | 128 / 128 |
| `n_fft` / `hop` | 4096 / 480 |
| samples per latent | 1920 (48 kHz) |
| chunk frames / overlap | 128 / 32 |
| sample rate | 48000 |

The decoder is a SnakeBeta convolutional stack: a 1-D bottleneck (128 →
8192), a pre-split block, seven frequency/time upsampling stages, and a 7×7
output convolution to two channels. Its convolutions are upstream
`weight_norm` layers, but the release stores the **already-normalised**
weight (there is no `weight_g`/`weight_v`, and the per-output-channel norms
are not 1) ⇒ the engine must not re-apply the normalisation.

Two more things about the bundle are invisible in the shapes, and the engine
undoes both when it loads the weights (`src/models/ace_music/decoder.rs`):

* the **SnakeBeta** activations are stored *folded* -- the exponential of
  `alpha` and `1 / (beta + eps)` -- so the activation only multiplies;
* the convolution weights are stored **permuted** as `(out, h, w, in)`,
  which torch wants as `(out, in, h, w)` for a convolution and as
  `(in, out, h, w)` for a transposed one. The transposed convolutions are
  square, so the shapes cannot catch a mistake here.

The decoder's waveform agrees with the upstream's to **2.8 × 10⁻⁶** over eight
frames (30 720 stereo samples) and to 3.8 × 10⁻⁶ over two frames. The
upstream runs the decoder on the device in float16.

#### The two convolution forms

The shared kernel (`conv3d_generic_cpu`) walks every output element on its
own: it contracts the kernel axis with one small dot per (input channel,
kernel row) and pays the address arithmetic for every element. At the
decoder's shapes that is **1–3 GFLOP/s**, and the seven stages cost about
80 gigamultiplies for eight frames.

The repo already knew the other form is better: `conv3d_pointwise` (the 1×1
path) walks "the whole pixel plane once per (out_ch, in_ch) pair so it
vectorises over the contiguous plane". The decoder's layout is
`[channels, time, freq]` with **freq contiguous** — the plane-wise form's
best case. Two new functions in `src/ops/nn.rs` use it:

* **`conv2d_plane`** — the plane-wise 2-D convolution. For every (output
  channel, input channel, kernel row) it contracts the kernel's columns into
  a row of the destination and adds that row, so the vectorised loop is the
  whole contiguous axis.
* **`conv_transpose2d_phases`** — the transposed convolution as its
  `st × sf` phases. The output row `oh` only sees the kernel rows `kh` with
  `kh ≡ (oh + pt) (mod st)`, and the phase's kernel reads the source
  **behind** the output (`ih = q_h − j`), because the transposed
  convolution gathers backwards. The phase's weights are packed once, at
  load time, next to the bundle's own layout conversion.

Both are the shared kernels' arithmetic, tap for tap, so **the numbers do
not move**: the 3×3 convolution's kernel columns are summed in the same
order and the groups are added to the running sum in the same order (the
shared kernel contracts the kernel axis with one dot), and the phase's taps
are added one by one, in the order the shared transposed kernel visits
them. The unit tests assert **bit-identity**
(`conv2d_plane_matches_conv2d`,
`conv_transpose2d_phases_match_conv_transpose3d` over a matrix of stride,
kernel and padding), and the decoder's waveform is unchanged at 2.75 × 10⁻⁶
from the upstream.

| shape | the shared kernel | the plane-wise form | |
| --- | --- | --- | --- |
| the 3×3 convolution, 256×32×1024 → 256 | 38.6 s (1.0 GFLOP/s) | **0.40 s** (95.8 GFLOP/s) | 96× |
| the 3×3 convolution, 128×32×2048 → 2 (the head) | 0.29 s | **0.007 s** (246 GFLOP/s) | 44× |
| the transposed convolution, 256×32×512 → 256 | 19.4 s (1.3 GFLOP/s) | **0.22 s** (117.7 GFLOP/s) | 89× |
| the transposed convolution, 512×32×64, kernel 4×8, stride 2×4 | 74.1 s | **0.65 s** (52.7 GFLOP/s) | 114× |

`RMI_ACE_DECODER_PROFILE=1` prints where the time goes. Measured over
eight frames on four threads (two branches, so the numbers are per branch):

| stage | the 3×3 convolution | the transposed convolution | the rest |
| --- | --- | --- | --- |
| 0 | 0.088 s (was 0.53 s) | 0.290 s (was 1.69 s) | ~0 |
| 1 | 0.094 s (was 0.26 s) | 0.210 s (was 1.49 s) | ~0 |
| 2 | 0.102 s (was 1.24 s) | 0.306 s (was 3.41 s) | ~0 |
| 3 | 0.130 s (was 3.43 s) | 0.381 s (was 7.75 s) | ~0 |
| 4 | 0.090 s (was 3.54 s) | 0.276 s (was 10.64 s) | ~0 |
| 5 | 0.137 s (was 7.32 s) | 0.395 s (was 19.17 s) | ~0 |
| 6 | 0.219 s (was 6.3 s) | 0.342 s (was 23.1 s) | ~0 |

So the **eight-frame decode goes from 181 s to 5.7 s** (31×), and the
transposed convolution is still the largest piece (it is the upsampler, so
it does the most work) but it is no longer the bottleneck by an order of
magnitude. The activations, the nearest upsample and the residual add stay
free.

The decoder's 2-D convolutions also have a device path (the shared
`conv3d_tiled`), so `--gpu` can put the 3×3 convolution on the device.
The device's waveform is **2.68 × 10⁻⁶** from the upstream against the
CPU's 2.75 × 10⁻⁶, which is the expected direction, since the upstream
itself runs the decoder on the device in float16. The transposed
convolution still has no device kernel, but on the CPU it is no longer
what decides the song's time.

### The drafter

A five-layer Qwen3-style stack with a confidence head and a markov head
(`markov_rank` 256, `block_size` 8, `num_anchors` 512). Its `fc` reads the
LM's hidden states at the five tapped layers.

The upstream does not load the shipped draft as it is:
`acemusic/backend/pytorch/lm_reduce_drafter.py` reduces it first — the head
and the Markov projection keep the rows from the text limit (the target's
end-of-text id, **248044**) up, the draft's own embedding is dropped because
vLLM shares the target's, and a `d2t` table maps a draft row to a token id.
The reduced draft proposes control and music ids only, so the plan and ABC
stages reject every proposal and decode at the plain speed; the music stage
is the one that benefits.

The engine applies the same reduction at load time
(`src/models/ace_music/drafter.rs`) and presents the package's draft as a
DFlash sidecar, so the shared DSpark machinery
(`src/models/dflash/`) is reused unchanged. The reduction is **byte-identical**
to the upstream's own script, in BF16 and in Q8_0 — see
`tools/oracle/ace_music/drafter_reduce.py` and the gate in
`tools/oracle/ace_music/validation.md`.

Two conventions differ and both matter: vLLM reads `d2t` as an *offset*
while the DSpark loader here maps a row to its token id, so the table holds
`248044 + i`; and the upstream reduces the checkpoint before it is
quantised while the engine reduces the quantised rows, which is the same
bytes because a quantised row does not depend on its neighbours.

The draft's *forward* lives in vLLM, so there is no upstream oracle for its
numbers. What the engine can prove is the contract (the reduction, the
taps, the vocabulary map) and the effect (the speculation must not change
the song).

## What the repo already has

| need | existing code | how close it is |
| --- | --- | --- |
| the Qwen3.5 layer stack (GDN + attention + FFN) | `src/models/qwen35/trunk/` | exact for the LM and the two text towers |
| the loop's layer-list expansion | `src/models/sensenova_loop/mod.rs:115` (`parse_contract` builds `0..start + (start..end)×count + end..n`) | the plan layout is the same; the injection is not |
| per-visit KV slots and per-visit recurrent state | `src/models/sensenova_loop/mod.rs:552` (the trunk is called with `il = physical`, `cache_slot = visit`) | exact |
| reading one component out of a multi-component GGUF | `src/models/diffusion/dreamx/text.rs:47` (`TextPrefixSource`) | exact |
| one GGUF holding several components | `src/models/yue2/` (AR + NAR + VAE under one arch) | exact |
| the DSpark drafter | `src/models/dflash/` + `tools/converter/inkling2_dspark/` | **landed** for the contract: this draft has `fc` / `confidence_head` where the Inkling one has `joint_proj` / `ctx_mix`, and `src/models/ace_music/drafter.rs` presents the package's draft as a DFlash sidecar (the shared loader is unchanged) |
| the iSTFT | `src/models/nemotron_reuse/signal.rs:57` | magnitude/phase input; ACE needs a complex input with `center = true` |
| the loop's plan and its boundary operation | `src/models/ace_music/` (`LoopPlan`, `inject`) | **landed**: the plan is transcribed from the upstream's expansion, the boundary operation from `loop_boundary.inject` |

The `sensenova_loop` work is the important one: that model already runs
`0..4 + (4..28) × 2 + 28..32` over 56 visits with independent state per
visit, which is exactly ACE's loop shape.

## What is genuinely new

| # | gap | why it is new |
| --- | --- | --- |
| 1 | the loop's session | **landed**: `src/models/ace_music/session.rs` calls the trunk per visit, computes the write once, injects at the first visit of every core block and sizes the KV cache for 32 slots |
| 2 | the `initial_state` table | **landed**: `src/models/ace_music/state.rs` reproduces torch's stream bit for bit on the portable path |
| 3 | the main tower's "with query" GDN and attention | **landed**: the tower's GDN and attention both take a query from the other stream; the trunk's versions do not, so the tower recovers it from the trunk's scratch buffers (`src/models/ace_music/dit_tower.rs`). The tower's output agrees with the upstream to **8.6 × 10⁻⁶** |
| 4 | the refiner band | **landed**: layers 18..23 read the refiner — the mixer's query at the audio rows attends to sixteen learned rows per head, and the update is added to the mixer's output. The trunk has no bidirectional layer, so the tower runs the band itself |
| 5 | the packed window | **landed**: prompt, lyric, vocal reference, t-token and audio are packed into one sequence (`src/models/ace_music/dit_flow.rs`); the trunk's packed attention exists but not this packing. The window's parts agree with the upstream to **2 × 10⁻⁵** and the velocity to **1.2 × 10⁻⁴** |
| 6 | the flow samplers | **landed**: `src/models/ace_music/sampler.rs` — Euler, Adams-Bashforth-3 and the midpoint variant, bit for bit against the upstream, with the seeded noise (`src/models/ace_music/noise.rs`, MLX's Threefry2x32 counter) next to it. The APG guidance is not part of the release's recipe: the config's `cfg_scale` is one and the PyTorch backend refuses any other scale |
| 7 | the spectrogram decoder | **landed**: the SnakeBeta convolutions, the frequency/time upsampling and the complex iSTFT (`src/models/ace_music/decoder.rs`) — the waveform agrees with the upstream to **2.8 × 10⁻⁶** (eight frames) and to 3.8 × 10⁻⁶ (two frames), and the streaming window schedule is the upstream's `iter_pcm` |
| 8 | the stage vocabulary | **landed**: `src/models/ace_music/stages.rs` — the plan / abc / music stages, their vocabulary rules and their prompt shapes |
| 9 | the DSpark variant | **the contract and the capture landed**: `src/models/ace_music/drafter.rs` reduces the package's draft the way the upstream does (byte-identical, in BF16 and in Q8_0) and loads it as a DFlash sidecar; the engine captures the draft's taps at the top of the matching visits (worst relative 3.4 × 10⁻⁷ against the reference). The speculation itself — the speculative music stage — is not in the engine yet |

## Coverage matrix

The five dimensions every model adaptation has to cover, plus the two that
this model makes special.

| dimension | what it means here | status |
| --- | --- | --- |
| CLI | `--model <ace.gguf>` must reach the pipeline, not just the LM stage | ✅ **both** entries are reachable: `--prompt` reaches the **LM stage** (`src/main.rs` routes `ace_music` to the hybrid path) and renders the upstream's ChatML with the reference's 16 greedy tokens, and `--song --caption ... --out song.wav` reaches the **whole pipeline** and writes the waveform |
| HTTP | the server must expose the same pipeline, with streaming | ✅ **both** entries are reachable: `POST /v1/chat/completions` returns the reference's text with `prompt_tokens: 43`, and `POST /v1/audio/song` renders a song (the caption and the lyric in, a 48 kHz WAV out). The song route renders the song **window by window**, the upstream's streaming recipe, unless the request asks for `"streaming": false` |
| JEV | the harness must be able to drive a single stage for the numerical work | ⬜ **not applicable**: the upstream's protocol is generative (it writes music tokens), it defines no choice/score/probability semantics, and none is claimed. The numerical work is done by the reference runtime in `tools/oracle/ace_music/` instead |
| CPU SIMD | the LM stage reuses the Qwen3.5 kernels; the DiT and the decoder are new kernels | ✅ the LM stage reuses the trunk's kernels as they are, and its logits agree with the upstream to 8 × 10⁻⁵. The **DiT reuses them too**: its three towers are Qwen3.5 stacks, so they run on the shared trunk — the main tower's output agrees with the upstream to 8.6 × 10⁻⁶ and the flow's velocity to 1.2 × 10⁻⁴. The **decoder** uses the shared FFT and two **new** convolution kernels (`conv2d_plane`, `conv_transpose2d_phases`): they are the shared kernels' arithmetic, bit for bit, but they walk the map's contiguous axis instead of one output element at a time — the eight-frame decode goes from 181 s to 5.7 s and the waveform still agrees with the upstream to 2.8 × 10⁻⁶ |
| multi-weight dispatch | **five weight sets in one file**: the LM, the loop, the DiT (three towers), the decoder and the drafter have to be dispatched independently, and the LM's tied output head must not be duplicated | ✅ the converter resolves it (namespaces + the tied head stays aliased); the package reads back with 1466 tensors and the expected names |
| CPU↔GPU auto dispatch | the LM stage can go to the GPU, the DiT is a diffusion graph, the decoder is a convolution stack | 🟡 **the LM stage's device path is built but not on by default**: the loop's 32 visits are the device session's plan and the injection at each core block's start is a host cut, so the loop runs on the device — **55.7 ms/token against the CPU loop's 150.2 ms** (RTX 3060 Ti, Q8_0), with the **greedy token agreeing at every one of 33 steps**. What is not there yet is the repository's **bit-for-bit** tolerance: the shared trunk's recurrent layer is documented as **2e-6** on the device (its state is exact, its output is not), and the 32 visits amplify that into a logit difference of up to 0.4 — a 2e-6 perturbation at the loop's two cuts alone moves the logits by that much. So `--compute auto` still finds the device and runs the stage on the CPU (same output), and `--compute vulkan` is refused with a clear message (`This hybrid model does not support full-model Vulkan`), like the other hybrid architectures without a device path. `RMI_ACE_LM_DEVICE=1` turns the device path on for the experiment and for the gate in `src/models/ace_music/device_tests.rs`; [TODO-143](TODO.md#todo-143-ace-music-的循环语言模型上不了设备--整条歌曲路线剩下最大的一块) carries the gap and what it needs |
| shared-operator impact | the Qwen3.5 trunk is shared with `qwen35`, `qwen35moe`, `qwen4exp`, `edge0` and `sensenova_loop` — **the trunk must not change behaviour for them** | ✅ the trunk is used as it is: `src/models/qwen35/` has no diff on this branch. The model overrides the *contract* it asks for (float32 activations instead of llama.cpp's BF16 narrowing) instead of changing the trunk |

### Weight precision × backend × entry point

Every cell is a real run against the converted package, not a plan.

| precision | backend | CLI | HTTP |
| --- | --- | --- | --- |
| BF16 (13.6 GB, 1466 tensors) | CPU | ✅ 43 prompt tokens, the reference's 16 greedy tokens; `--song` renders a 48 kHz WAV | ✅ `prompt_tokens: 43`, the reference's text; `POST /v1/audio/song` returns a 48 kHz WAV |
| Q8_0 (10.3 GB, the LM and the drafter) | CPU | ✅ 43 prompt tokens, the reference's 16 greedy tokens | ✅ `prompt_tokens: 43`, the reference's text |
| Q8_0, the pipeline | CPU | ✅ the same latents (1.4 × 10⁻⁴) and the same waveform (1.0 × 10⁻⁴) as BF16 — the DiT and the decoder are not quantized | — |
| BF16 | auto (Vulkan present) | ✅ the device is found and the stage runs on the CPU with the same output | — |
| BF16 | strict Vulkan | ✅ refused with a clear message (`This hybrid model does not support full-model Vulkan`); no silent fallback | — |
| Q8_0 | the LM stage on the device (`RMI_ACE_LM_DEVICE=1`) | 🟡 **the loop runs on the device** — 55.7 ms/token against the CPU loop's 150.2 ms (RTX 3060 Ti), and the greedy token agrees at every one of the 33 steps of the gate — but the logits are **not** bit-for-bit (up to 0.4 apart): the shared trunk's recurrent layer is 2e-6 on the device by its own contract, and the loop amplifies that. Not the default yet; see [TODO-143](TODO.md#todo-143-ace-music-的循环语言模型上不了设备--整条歌曲路线剩下最大的一块) | — |
| Q4_K_M | — | ⬜ **not run**, and the recipe is written down: see [the Q4_K_M quality validation](#the-q4_k_m-quality-validation) below | ⬜ |

### The Q4_K_M quality validation

The Q4_K_M cell is empty on purpose, and this is what it would take to fill
it. The recipe is here so the claim can be checked later without re-deriving
it; **nothing in it was run**.

**What the upstream's own quality run is.** The upstream's quality tables
([`docs/RESULTS.md`](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/RESULTS.md))
come from the **WildSongBench** and **ACE Song Bench** benchmarks with the
*public* scorers (SongBench, SongEval, MuLan, AllMusicCaps, Q3O, AudioBox
Aesthetics' PQ, and the phoneme error rate): 192 WildSongBench prompts × 2
songs (the lower-PER one is scored) plus the upstream's own 200 ASB
prompts. That is an **external quality benchmark**, not a parity gate — the
engine cannot claim parity with it, and the numbers are only comparable
against the upstream's own run of the same prompts and seeds.

The upstream's **recipes** are the second thing worth writing down, because
the earlier version of this document claimed a "64-step" quality run and
that was wrong — the upstream has no such recipe:

| the upstream's sampler alias | steps | model evaluations |
| --- | --- | --- |
| `midpoint` (the default) | 16 | 32 |
| `euler` | 16 | 16 |
| `euler16` | 16 | 16 |
| `ab3` | 15 | 16 |
| `euler50` | 50 | 50 |

(`acemusic/solver.py`: `evaluations()` counts the forwards — a midpoint
interval uses two. The DiT config's `sampler.num_steps` is 50, which is what
`euler50` runs.) The engine's own default is the upstream's default:
`midpoint` with 16 steps, 32 evaluations ✓.

**The three gaps the Q4_K_M cell has to close, in order.**

1. **The converter cannot emit the mixed Q4_K_M.** `--quant q4_k` writes the
   *plain* Q4_K (`GGML_Q4K`); Q4_K_M is the *mixed* type (a per-row choice
   among Q4_K, Q6_K and Q8_0 for the attention and feed-forward weights),
   which the shared quantizer (`tools/converter/utils/quantize_gguf.py`)
   does not do for this model. Until it does, the package does not exist.
2. **The engine's own gates have to be run on that package**: the LM stage's
   prompt tokens (43 ids) and the 16 greedy tokens against the reference,
   the pipeline's latents (≤ 1.4 × 10⁻⁴) and waveform (≤ 1 × 10⁻⁴), and
   the streaming recipe's latents (≤ 4.5 × 10⁻⁵). The DiT and the decoder
   are F32/BF16 in every mode, so only the LM and the drafter move.
3. **The quality comparison itself**: the same prompts and seeds as the
   upstream's run (WildSongBench: seeds `831001 + i` and `831019 + i`;
   ASB: the upstream's 200 prompts, one song each), rendered with the
   upstream's recipe, then scored with the public scorers. The comparison is
   a **mean over the set**, not a per-song gate — the upstream says the same
   seed gives a different song on different runtimes, and that the SongBench
   mean has a standard deviation of about 0.03 over prompt resamples.

**What the cell would say when it is filled**: the parity gates from (2)
are hard gates; the quality number from (3) is a comparison against the
upstream's published mean, and a difference of the order of 0.03 on the
SongBench mean is *level* (the upstream's own resampling noise), not a
regression.

**Why it is not done here**: the quality benchmark needs the public scorers
(`audiobox-aesthetics`, MuLan, Q3O, the phonemizer) and the upstream's own
run to compare against, and the converter's mixed Q4_K_M is a separate piece
of work. The claim in the coverage matrix stays empty until all three are
run — "implemented" is not "verified".

The prompt is part of the contract, so the entry points are measured on the
**token ids**, not on the output text: both the CLI and the HTTP entry render
the upstream's 43 ids
`[248045, 8678, 198, 2, 28103, …, 60, 198, 248046, 198, 248045, 74455, 198]`
for the reference's caption and lyric. Getting that right needed two fixes
that a "the output looks plausible" check would have missed — see
[validation.md](../../tools/oracle/ace_music/validation.md).

## The entry points

The upstream's language model stage is driven by
`contract.build_chat_prompt(prepare_user_prompt(caption, lyric))`, and both
front-ends render exactly that:

```
<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n<|im_end|>\n<|im_start|>assistant\n
```

* **CLI**: `--prompt` is the **user** prompt (the text `prepare_user_prompt`
  builds out of a caption and a lyric), and the CLI adds the system turn and
  the assistant opener (`src/app/text/multimodal.rs`).
* **HTTP**: the request's system turn and user turn are the same two texts.
  The server's Qwen3.5 renderer trims a turn's whitespace; for this model the
  user turn is inserted **verbatim**, because the upstream's prepared prompt
  ends with a newline and trimming it made the prompt one token shorter than
  the reference's (`src/app/server/api/tools.rs`).

Neither front-end emits the tokenizer's empty `<think>` block: the upstream's
stage protocol starts the assistant turn on `<think>` itself, so an injected
empty block would be a prompt the model was never trained on. Tools and
images are refused — the model has no tool-call grammar and no vision path.

### The song route

The **song route** is the whole pipeline: the language model writes the plan
and the music tokens, the plan becomes the diffusion transformer's two
conditions, and the transformer and the decoder turn the tokens into audio.

```bash
# CLI: the caption and the lyric in, a 48 kHz stereo WAV out.
./target/release-fast/rust-model-inference.exe --song \
  --model <ace.gguf> --caption "a warm acoustic guitar" \
  --lyrics "[Instrumental]" --duration 2 --out song.wav --seed 42 --threads 8

# HTTP: the same fields, the same WAV.
curl -s -X POST http://127.0.0.1:8080/v1/audio/song \
  -H 'Content-Type: application/json' \
  -d '{"caption":"a warm acoustic guitar","lyrics":"[Instrumental]","duration_seconds":2,"seed":42}' \
  -o song.wav
```

| flag | meaning |
| --- | --- |
| `--caption` | the song's description (the upstream's `--caption`) |
| `--lyrics` | the song's words; an empty lyric is an instrumental |
| `--duration` | the song's length in seconds; without it the plan decides (at least 30 s) |
| `--bpm`, `--keyscale`, `--timesignature`, `--language` | the plan's fields, given instead of written |
| `--seed` | the seed of the flow's noise (the default 42) |
| `--steps` | the flow sampler's intervals (the default 16, so 32 forwards for the midpoint) |
| `--sampler` | `midpoint` (the default), `euler` or `ab3` |
| `--no-streaming` | render the song in one pass instead of window by window |

The route is the upstream's **streaming** recipe, which is the upstream's
default: the song is cut into windows of 768 frames with a 256-frame
overlap, every window is denoised on its own (the frames it shares with the
window before are locked, and the last 16 of them are written again), and
the windows' audio is blended where they overlap so the published sound
never moves. `--no-streaming` (and the HTTP request's `"streaming": false`)
asks for the upstream's **whole-song** recipe instead: one diffusion pass
over every frame of the song and one decode.

The decoder's 2-D convolutions have a device path (the shared
`conv3d_tiled`), so `--gpu` can put the 3×3 convolution on the device. Its
**transposed** convolution does not, but the plane-wise phases (see the
decoder section) make the CPU path 31× faster, so a song no longer takes
**minutes**: the eight-frame decode is 5.7 s on four threads, against 181 s
before the phases.

#### The language line

The plan's language becomes the DiT's language line, and the upstream's rule
has three steps: an instrumental (a lyric with no words outside its
`[section]` tags) is `zxx`; otherwise the plan's first language code wins;
otherwise the lyrics' own language is classified by `py3langid`.

**The third step cannot run in the pinned release.** `py3langid==0.4.0`'s
model has no `nb` class (it has `no` and `nn`), and `set_languages` refuses
a code the model does not know, so the upstream raises

```text
ValueError: Unknown language code(s): {'nb'}
```

before it classifies anything. A song whose plan carries no language
therefore fails on the upstream too — with an unhandled `ValueError` rather
than a language. The engine refuses the same way and says why, instead of
guessing a language the upstream would not have produced: give it with
`--language` (the CLI) or `"vocal_language"` (the HTTP request). The gate
is case by case against the upstream's own rule, with the real `py3langid`
in the reference (`tools/oracle/ace_music/reference_language.py`), and the
three cases where the upstream raises are cases where the engine refuses
too.

Running the rule *the upstream meant* (with `nb` dropped) is possible
without Python — the classifier's n-gram features and its tables are
portable, and the port was measured and validated against the reference —
but it is **more than the upstream does**, so it is written down in the
validation ledger rather than shipped.

## Change boundary

The intended blast radius, smallest first:

| file | change |
| --- | --- |
| `src/models/ace_music/` | **new**: the contract, the plan, the injection, the state table, the loop session and the stage vocabulary are landed, and so are the DiT's three towers (`dit.rs`, `dit_tower.rs`), the flow wrapper (`dit_flow.rs`), the seeded noise, the samplers and the spectrogram decoder (`decoder.rs`); the pipeline that joins the stages is landed too (`conditions.rs`, `plan.rs`, `pipeline.rs`), and so is the upstream's streaming recipe (`timeline.rs`); the draft's contract, capture and speculative stage are landed too (`drafter.rs`, `speculative.rs`) |
| `src/core/loader.rs` | **done**: `ace_music` is in the architecture allowlist and reads the LM's dimensions at the architecture prefix |
| `src/models/hybrid.rs`, `src/models/mod.rs` | **done**: the architecture's dispatch and the capacity hook |
| `src/models/qwen35/trunk/` | **done**: the layer forward and the tower config now carry what the DiT's towers need — a `bidirectional` flag on the config (false for every other architecture) and the GDN's q/k normalization as a parameter of the layer forward. **No behaviour change for the existing architectures** |
| `src/app/text/multimodal.rs` | **done** for the LM stage: the CLI renders the upstream's ChatML (`stages::build_chat_prompt`) instead of a bare user turn |
| `src/app/server/api/tools.rs` | **done** for the LM stage: the architecture rides the Qwen3.5 renderer with the user turn kept verbatim, the think block omitted, and tools and images refused |
| `src/app/server/mod.rs`, `src/main.rs` | **done**: the architecture is in the strict-failure list and routed to the hybrid path |
| `docs/MODEL_LIST.md`, `docs/develop/SUPPORTED_MODELS.md` | the documentation trio |

No new SPIR-V shader is planned: the trunk's packed attention and the GDN
kernels already exist. If the DiT's packing needs a new kernel, it goes
through `scripts/vulkan-shaders.sh update` and `shaders/manifest.sha256`
like every other shader in the repo.

## Precision policy

* The **DiT stays BF16** and the **decoder stays F32** in every mode. A
  flow-matching sampler amplifies weight noise at every step; the same
  reasoning keeps YuE2's NAR stream in BF16.
* The **LM and the drafter** follow the requested mode.
* The norms, the biases, the depthwise convolution and the SSM scalars stay
  F32 in every mode: the trunk reads them through the F32 path.
* The `ssm_a` tensor carries `-exp(A_log)`: the trunk multiplies
  `softplus(dt) · ssm_a`, so the decay is `exp(-softplus(dt) · exp(A_log))`.
* **The zero-centred norms.** Qwen3.5's `Qwen3_5RMSNorm` stores the scale
  *minus one* — the upstream applies `1 + weight` — while the repo's trunk
  multiplies by the weight it is given. The converter folds the one in, the
  way llama.cpp's converter does (`conversion/qwen.py`). The GDN's
  `linear_attn.norm` is a `Qwen3_5RMSNormGated` and keeps a plain weight.
  This applies to the language model, the three DiT towers and the drafter:
  the upstream implements all three with the same zero-centred norm.
* **The declared reference decides the arithmetic.** The gated delta net's
  q/k normalization follows the upstream here: the upstream's Transformers
  runtime *adds* the epsilon to the sum of squares
  (`x · rsqrt(Σx² + eps)`), while the trunk's default follows llama.cpp's
  `ggml_l2_norm`, whose epsilon *floors* the norm
  (`1 / max(√Σ, eps)`). The two differ by `eps / (2·Σ)` relative — 2.4 × 10⁻⁶
  for the language model and twenty times that for the diffusion
  transformer's text towers. Measured: the language model's largest logit
  difference fell from 8 × 10⁻⁵ to 2 × 10⁻⁵ and the text tower's hidden
  states from 5.4 × 10⁻³ to 7.8 × 10⁻⁵. The formula is a parameter of the
  layer forward, so **the shared trunk is unchanged** and every other
  architecture keeps the one it had.
* The trunk gives every
  BF16 matrix llama.cpp's activation contract — the activations are narrowed
  to BF16 before the projection — which is right while llama.cpp is the
  reference. This model's reference is the upstream implementation, so the
  session loads the same bytes through the float32-activation kernel
  (`session::load_upstream_weight`), as `sensenova_loop` does. Measured:
  the per-visit error of the residual stream falls from 10⁻³ to 2 × 10⁻⁶,
  and the largest logit difference over sixteen steps from 4.8 to 8 × 10⁻⁵.
  ggml's fast exponential was measured too and left alone: with float32
  activations it moves a layer's output by 10⁻⁷ to 10⁻⁶. **Nothing in the
  shared trunk changes.**

## Memory

| package | BF16 | Q8_0 (LM + drafter only) |
| --- | --- | --- |
| `lm` + `loop` | 3.7 GB | ~2.1 GB |
| `dit` | 5.5 GB | 5.5 GB |
| `decoder` | 0.7 GB | 0.7 GB |
| `drafter` | 2.9 GB | ~1.5 GB |
| **total** | **~13 GB** | **~10 GB** |

The Qwen3.5-2B stage is the small one; the DiT is the memory wall, and the
decision to keep it in BF16 is what makes it that wall.

## Phases

| phase | delivers | gate |
| --- | --- | --- |
| 0 — **done** | the pinned contract, the converter, the oracle | the tensor inventory is asserted exactly; the conversion round-trips |
| 1 — **done** | the LM stage: the loop, the injection, the stage vocabulary | the logits and the greedy ids match the upstream |
| 2 — **done** | the DiT: the towers, the packing, the samplers | the towers and the flow's velocity match the upstream (8.6 × 10⁻⁶ and 1.2 × 10⁻⁴); the samplers are bit for bit |
| 3 — **done** | the decoder and the streaming windows | the waveform matches the upstream (2.8 × 10⁻⁶ over eight frames); the window schedule is the upstream's |
| 4 — **done** (the drafter is not) | the CLI (`--song`), the HTTP entry (`POST /v1/audio/song`), the conditions and the plan | the whole pipeline matches the upstream: the latents to 1.4 × 10⁻⁴ and the waveform to 1.0 × 10⁻⁴ |
| 5 — **done** | the upstream's streaming recipe: the timeline, the windowed denoising and the overlap blend | the streamed waveform matches the upstream to 5.9 × 10⁻⁵ (eight frames) and the latents to 4.5 × 10⁻⁵; the **two-window** case's latents to 8.0 × 10⁻⁵ (300 frames), and the timeline's own arithmetic to the upstream **bit for bit** |
| 6a — **done** | the draft's contract: the package declares the draft's shape, the engine reduces it the way the upstream does and loads it as a DSpark sidecar | the reduction is **byte-identical** to `lm_reduce_drafter.py`, in BF16 and in Q8_0 |
| 6b — **done** | the capture: the tapped visits' hidden states and the target's logits for every row of a batch | the capture agrees with the reference's tapped layers to **3.4 × 10⁻⁷** (relative); the batched projection gives the per-row values |
| 6c — **done** | the speculative music stage: the draft block, the verification, the greedy acceptance and the loop's rollback | the greedy music stage writes the plain run's tokens **token for token**; the rejection sampling draws the target's distribution (60 000 draws, 0.5/0.3/0.2); the stage is measured for speed: **1.7× slower** on the CPU, so the draft is off by default |
| 7 — **done** | the decoder's two convolutions in the plane-wise form: `conv2d_plane` and the transposed convolution's phase decomposition | both are the shared kernels' arithmetic **bit for bit** (the unit tests assert it); 42–114× faster; the eight-frame decode **181 s → 5.7 s** and the waveform is unchanged at **2.75 × 10⁻⁶** |
| 8 — **done** | the language rule, compared against the upstream's own rule (with the real `py3langid`) | the engine's rule is the upstream's, case by case: **8/8**, including the three cases where the upstream's own `py3langid` fallback raises |

Phase 1 is the one that unblocks the rest: it is the smallest piece that
produces a checkable output (music tokens), and it reuses the trunk as-is.
Phase 4's two front-ends are reachable for the LM stage and for the whole
pipeline; Phase 5 gave the song route the upstream's default recipe;
Phase 6 landed the draft; Phase 7 took the decoder's cost off the table.

**What is still owed** is in the roadmap
([`docs/develop/TODO.md`](TODO.md) 的「ACE-Music-V1-Flash」那一节):
the language model's device path
(the loop drives the trunk layer by layer, so the resident executor cannot
take it over — and the speculation is only worth switching on once it is
there), the mixed Q4_K_M and its quality validation, the transposed
convolution's own device kernel, and the upstream's `py3langid` rule run the
way the upstream *meant* it (the pinned release cannot run it at all).
