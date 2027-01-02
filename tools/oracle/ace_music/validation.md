# ACE-Music-V1-Flash acceptance gates

Every gate below is a **hard** gate: the adaptation is not "supported" until
each of them passes. The status column is the truth today, not an intention.

> The ledger for this model is
> [#432](https://github.com/Liyulingyue/rust-model-inference/issues/432):
> every ACE-Music step lands there, with its gate and its numbers.

## Phase 0 — contract (done)

| gate | status |
| --- | --- |
| the release's six configs are pinned with their hashes | ✅ `source-manifest.json` |
| the tensor inventory is derived from the configs and asserted exactly | ✅ `tools/converter/ace_music/convert_ace_music.py` |
| the derived inventory matches the shipped files (320 / 3 / 1003 / 76 / 64) | ✅ the converter's test reads the pinned release config |
| the conversion round-trips: names, dims and types are read back | ✅ `tools/converter/ace_music/test_convert_ace_music.py` |
| the GGUF is rejected if a tensor is missing, renamed or has the wrong shape | ✅ |
| the whole release converts (13.6 GB in, 13.6 GB out, 1466 tensors) | ✅ |
| the repo's own reader opens the converted package and reads the contract | ✅ `RMI_ACE_MUSIC_MODEL=... cargo test --profile release-fast --lib ace_music -- --ignored` |
| the loop's execution plan matches the upstream's expansion | ✅ `src/models/ace_music/` (`LoopPlan`) |
| the boundary operation matches `loop_boundary.inject` | ✅ `src/models/ace_music/` (`inject`) |

## Phase 1 — the language model stage

| gate | status |
| --- | --- |
| the 24 physical layers run as `0..8 + (8..16)×2 + 16..24` (32 visits) | ✅ `src/models/ace_music/session.rs` |
| every logical visit keeps its own KV slots and recurrent state | ✅ the trunk is called with `il = physical`, `cache_slot = visit` |
| the orthogonal injection reproduces the upstream `inject()` | ✅ `src/models/ace_music/mod.rs` (`inject`), unit-tested |
| the LM logits match the upstream reference | ✅ at most **8 × 10⁻⁵** over 16 steps and the whole vocabulary |
| the greedy token ids match the upstream reference | ✅ all 16 steps (`compare_logits.py` also reports the margin of each step) |
| the `plan` / `abc` / `music` stages respect their vocabulary rules | ✅ `src/models/ace_music/stages.rs` (`StageVocabulary`), unit-tested |
| the `initial_state` table matches the upstream `manual_seed(42)` draw | ✅ bit for bit on the portable path (`src/models/ace_music/state.rs`) |
| the CLI's prompt is the upstream's prompt | ✅ 43 ids, identical to the reference's |
| the HTTP entry's prompt is the upstream's prompt | ✅ 43 ids, `prompt_tokens: 43` |
| the CLI's and the HTTP entry's greedy tokens are the reference's | ✅ all 16 steps, in BF16 and in Q8_0 |

### The entry points on 2026-12-20

The prompt is part of the contract, so the front-ends are measured on the
**token ids** and not on the output text: a prompt that is one token short
produces a plausible answer and would never be caught by comparing texts.

The reference's prompt for `a warm acoustic guitar` / `[Instrumental]` is 43
tokens:

```
[248045, 8678, 198, 2, 28103, 198, 30097, 7455, 40355, 10885, 3018, 383,
 279, 2574, 4530, 25, 248046, 198, 248045, 846, 198, 2, 36356, 198, 64,
 7948, 42606, 16488, 271, 2, 15482, 2147, 198, 58, 54431, 278, 60, 198,
 248046, 198, 248045, 74455, 198]
```

| run | prompt tokens | output |
| --- | ---: | --- |
| CLI, BF16 | 43 | `<think>\nbpm: 100\ncaption: A bright and uplifting` |
| CLI, Q8_0 | 43 | same |
| CLI, BF16, `--compute auto` (an RTX 3060 Ti is present) | 43 | same — the device is found, the stage has no device path and runs on the CPU |
| CLI, BF16, `--compute vulkan` | 43 | refused: `This hybrid model does not support full-model Vulkan` (exit 1) |
| HTTP, BF16 | 43 | `bpm: 100\ncaption: A bright and uplifting` |
| HTTP, Q8_0 | 43 | same |

The reference's decoded text for the same prompt is
`<think>\nbpm: 100\ncaption: A bright and uplifting`, so both front-ends
reproduce it.

Two defects were found here, and both are of the kind a text comparison
misses:

1. **The HTTP entry trimmed the user turn.** The Qwen3.5 renderer trims a
   turn's whitespace, but the upstream inserts the prepared user prompt
   verbatim — and that prompt ends with a newline. Trimming it dropped one
   token: the server reported `prompt_tokens: 42` against the reference's 43.
   The user turn is now kept verbatim for this architecture, and the system
   turn is rstripped the way the upstream's `SYSTEM_PROMPT.rstrip()` does.
2. **The CLI built the wrong prompt shape.** It wrapped `--prompt` in a bare
   `user` turn, with no system turn at all, so it could never be the
   upstream's prompt. The CLI now renders the upstream's ChatML
   (`stages::build_chat_prompt`), and `--prompt` is the *user* prompt — the
   text `prepare_user_prompt` builds out of a caption and a lyric.

Neither front-end emits the tokenizer's empty `<think>` block: the upstream's
stage protocol starts the assistant turn on `<think>` itself, so an injected
empty block would be a prompt the model was never trained on.

### Runs on 2026-12-19

The reference is the upstream's own portable runtime, transcribed into
`tools/oracle/ace_music/reference_lm.py`: the same weight loading, the same
loop boundary, the same prompt (`acemusic/backend/pytorch/lm_transformers.py`,
`acemusic/lm/flash_loop.py`, `acemusic/lm/contract.py`).

```sh
models/.venv/Scripts/python.exe tools/oracle/ace_music/reference_lm.py \
  --checkpoint models/ACE-Music-V1-Flash --max-tokens 16 \
  --dtype float32 --dump-logits /tmp/reference_logits.bin
```

The engine runs the converted package (13.6 GB, 1466 tensors, BF16), teacher
forced on the reference's tokens so that one step's disagreement is reported
on its own:

```sh
RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_LOGITS_DUMP=/tmp/engine_logits.bin \
  cargo test --profile release-fast --lib ace_music -- --ignored --nocapture
models/.venv/Scripts/python.exe tools/oracle/ace_music/compare_logits.py \
  --reference /tmp/reference_logits.bin --engine /tmp/engine_logits.bin
```

| prompt | tokens | reference | this repository |
| --- | ---: | --- | --- |
| `a warm acoustic guitar` / `[Instrumental]` | 43 | `248068 198 65 5022 25 220 16 15 15 198 22622 25 357 9613 321 91243` | same |

The largest difference over all sixteen steps and all 280845 ids is
**0.00008**; the smallest margin between the reference's top two is 0.29, so
every step is separated from a flip by more than three thousand times the
error.

### What the parity work found

Six engine defects and one in the reference script, each of which a "the
output looks plausible" check would have missed:

1. **The boundary ran on the coda.** The upstream wraps the layers whose
   *physical* index is the core's first one, so the injection happens at the
   first visit of every core block and nowhere else. The plan's layout gives
   the coda the same stride, so the visit test has to be bounded by the
   depth: `visit < prelude + core × depth`.
2. **The zero-centred norms.** Qwen3.5's `Qwen3_5RMSNorm` stores the scale
   *minus one* — the upstream applies `1 + weight` — while the repo's trunk
   multiplies by the weight it is given. The converter now folds the one in,
   the way llama.cpp's converter does (`conversion/qwen.py`). The GDN's
   `linear_attn.norm` is a `Qwen3_5RMSNormGated` and keeps a plain weight.
3. **The value-head layout.** The package keeps the native HF layout, so the
   trunk has to read it with `repeat_interleave` off, like the other
   architectures do.
4. **The BF16 activation contract.** The trunk's loader gives every BF16
   matrix llama.cpp's contract — the activations are narrowed to BF16 before
   the projection. That is right while llama.cpp is the reference; against
   the upstream's float32 it leaves about a thousandth of the residual
   stream's norm at every visit, which is a logit error of whole units at
   the steps that score a large-output token. `ace_music` loads the same
   bytes through the float32-activation kernel
   (`session::load_upstream_weight`), as `sensenova_loop` does, and the
   per-visit error falls from 10⁻³ to 2 × 10⁻⁶.
5. **The reference fed the whole sequence at every step.** The script passed
   the prompt *and* the generated tokens with a cache that already held the
   prompt, so every step after the first appended the sequence a second
   time. It still produced plausible tokens — and agreed with the engine for
   thirteen steps — which is why it survived until the per-step logits were
   compared. The upstream's `sample` feeds one token per step; so does the
   script now.

6. **The gated delta net's q/k normalization.** The trunk follows
   llama.cpp's `ggml_l2_norm`, whose epsilon **floors** the norm
   (`1 / max(sqrt(sum), eps)`). The upstream runs the Qwen3.5 layers through
   Transformers, whose `l2norm` **adds** the epsilon to the sum of squares
   (`x * rsqrt(sum(x^2) + eps)`). The two differ by `eps / (2 * sum)`
   relative: 2.4 × 10⁻⁶ for the language model's q/k norms, but the
   diffusion transformer's text towers have an order of magnitude smaller
   norms, and the difference there was **2.5 × 10⁻⁶** on the gated delta
   net's output and **2 × 10⁻⁵** on the layer's branch. This architecture's
   declared reference is the upstream implementation, so the model asks for
   the upstream's formula (`ace_music::upstream_l2_norm`) instead of the
   trunk's default. Measured: the language model's largest logit difference
   fell from 8 × 10⁻⁵ to **2 × 10⁻⁵**, and the text tower's hidden states
   from 5.4 × 10⁻³ to **7.8 × 10⁻⁵**. The shared trunk is untouched: the
   formula is a parameter of the layer forward, and every other architecture
   keeps the one it had.

Two things were measured and **not** changed:

* **ggml's fast exponential.** With float32 activations the SiLU
  approximation moves a layer's output by 10⁻⁷ to 10⁻⁶, so the shared trunk
  keeps its arithmetic and `ace_music` does not ask for the exact one.
* **The AVX2 state table.** The portable path is bit-exact; the AVX2 path
  torch takes by default differs by about one float32 step of the
  transcendental, which is why the constants are pinned to
  `ATEN_CPU_CAPABILITY=default`.

## Phase 2 — the diffusion transformer

| gate | status |
| --- | --- |
| the two text towers encode prompt and lyrics | ✅ the hidden states agree with the upstream to **7.8 × 10⁻⁵** |
| the packed window (prompt, lyric, vocal reference, t-token, audio) matches | ✅ the window's parts agree to **2 × 10⁻⁵**, the velocity to **1.2 × 10⁻⁴** |
| the main tower's "with query" GDN and attention match | ✅ the tower's output agrees to **8.6 × 10⁻⁶** |
| the refiner layers (18..23) match | ✅ included in the tower's gate: the six refiner layers carry the update and the states still agree to 10⁻⁶ |
| the seeded noise matches the upstream | ✅ bit for bit (at most one float32 step of the last place) |
| the Euler and AB3 samplers match | ✅ bit for bit, with the midpoint variant |
| the guidance | ✅ **not applicable at the release's setting**: the config's `cfg_scale` is one and the PyTorch backend refuses any other scale ("The evaluated Flash DiT recipe uses guidance scale one"), so the guidance term is not part of the parity target |

### The text towers (2026-12-21)

The two text towers are ordinary Qwen3.5 stacks (hidden 1024, the same 3:1
gated-delta-net/attention mix as the language model), so the engine runs them
on the **shared** trunk with the tower's own namespace, width, feed-forward
and vocabulary.

```sh
python tools/oracle/ace_music/reference_dit.py \
  --checkpoint models/ACE-Music-V1-Flash --tower prompt \
  --token-ids 248045,8678,198,2,28103 --dtype float32 --dump /tmp/prompt.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DIT_DUMP=/tmp/engine_prompt.bin \
  cargo test --profile release-fast --lib ace_music::dit_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py \
  --reference /tmp/prompt.bin --engine /tmp/engine_prompt.bin
```

| piece | result |
| --- | --- |
| the prompt tower's hidden states (5 tokens × 1024) | the largest difference **7.8 × 10⁻⁵** against the float32 reference |
| the same against the release's bfloat16 arithmetic | the difference is the reference's own bfloat16 rounding (1.1 on the same rows) |

The float32 reference is the parity target, the way it is for the language
model: the engine's arithmetic is float32 throughout, and the release's own
runtime runs the towers in bfloat16.

### The main tower and the flow model (2026-12-21)

The main tower is the diffusion transformer's backbone: the same Qwen3.5
stack as the language model (hidden 2048, the same 3:1 mix) with three
differences -- the attention is **bidirectional**, the **odd** gated-delta-net
layers scan the sequence **backwards**, and the last six layers (18..23) read
the **refiner**: the mixer's query at the audio rows attends to sixteen
learned rows per head, and the result is added to the mixer's output.

The flow model is the wrapper around it: the window is packed as
`[prompt | lyric | vocal reference | timestep | audio]`, the audio rows carry
four features side by side (the target latents, the source latents, the mask
token and the time mark), and the output goes back to the latent width
through the output projection and the flow head.

```sh
python tools/oracle/ace_music/reference_dit.py --checkpoint models/ACE-Music-V1-Flash --main --rows 8 --dtype float32 --dump /tmp/main_input.bin --layer-dump /tmp/main_layers.bin --output-dump /tmp/main_output.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DIT_INPUT=/tmp/main_input.bin RMI_ACE_DIT_LAYER_DUMP=/tmp/engine_main_layers.bin RMI_ACE_DIT_DUMP=/tmp/engine_main_output.bin \
  cargo test --profile release-fast --lib ace_music::dit_tests::the_main_tower_matches_the_reference -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py --reference /tmp/main_output.bin --engine /tmp/engine_main_output.bin
```

```sh
python tools/oracle/ace_music/reference_dit.py --checkpoint models/ACE-Music-V1-Flash --flow --rows 8 --dtype float32 --flow-input /tmp/flow_input.bin --dump /tmp/flow_velocity.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_FLOW_INPUT=/tmp/flow_input.bin RMI_ACE_DIT_DUMP=/tmp/engine_flow_velocity.bin \
  cargo test --profile release-fast --lib ace_music::dit_tests::the_flow_model_matches_the_reference -- --ignored --nocapture
```

| piece | result |
| --- | --- |
| the main tower's output (8 rows × 2048) | the largest difference **8.6 × 10⁻⁶** against the float32 reference |
| the tower's per-layer states (72 blocks) | the error grows from 5 × 10⁻⁷ to 9 × 10⁻⁴ over the 24 layers and stays three orders of magnitude below the values themselves |
| the flow window's parts (prefix, timestep, audio) | the largest difference **2 × 10⁻⁵** |
| the flow's velocity (8 rows × 128) | the largest difference **1.2 × 10⁻⁴** |

Two **converter** defects had to be found to get there, and neither is
visible in the engine's code -- they are in how the release's tensors are
written into the package:

* **The main tower's final norm is a float32 tensor.** The upstream folds
  its one into the scale (`1 + weight`) and multiplies in float32, so the
  folded scale has to be stored in float32: a bfloat16 payload rounds
  `1 + weight` to the nearest bfloat16 and moves the tower's output by a
  third of a percent -- a thousand times the tolerance.
* **The output projection is a *transposed* convolution.** Its weight is
  `(in, out)`, the opposite of every other matrix in the package, so the
  payload has to be transposed into the GGUF's `(n_in, n_out)` order. The
  projection is square, so the shape check cannot see it: the velocity
  comes out five times too small and uncorrelated.

### The noise and the samplers (2026-12-20)

Both are pure functions, so they are compared against the upstream's own
transcriptions (`tools/oracle/ace_music/reference_sampler.py`, which
transcribes `dit_noise.py` and `dit_sampling.py`).

| piece | result |
| --- | --- |
| the seeded noise (`seeded_noise(1, 42)`) | every value within **one float32 step** of the reference |
| the Euler time grid (50 steps at shift one, 8 steps at shift 2.5) | bit for bit |
| the `ab3` sampler's grid (7 steps) | bit for bit |
| the Euler, `ab3` and midpoint samplers (8 steps on a fixed velocity) | bit for bit |

Three things had to be got right, and each of them is invisible in the
output:

* **The grid is torch's `linspace`, not `1 - i / steps`.** torch counts the
  lower half of the grid forwards from the start and the upper half
  backwards from the end, so the grid is *not* uniform: the `ab3` sampler
  integrates over the step between two nodes, and a uniform grid changes
  both the weights and the result.
* **The scalars are doubles.** The upstream's times are Python floats, so
  `1 - time` and the Adams-Bashforth weights are computed in double
  precision and rounded when they meet a float32 tensor.
* **The noise's normal transform is the inverse error function.** The
  upstream runs torch's float32 `erfinv`; the engine computes it in double
  precision and rounds, which is within one float32 step of the last place
  over the whole table.

## Phase 3 — the decoder

| gate | status |
| --- | --- |
| the spectrogram decoder matches | ✅ the waveform agrees with the upstream to **2.8 × 10⁻⁶** (eight frames, 30 720 stereo samples) and to 3.8 × 10⁻⁶ (two frames) |
| the iSTFT (centre = true, n_fft 4096, hop 480, 48 kHz) matches | ✅ inside the decoder's gate: the complex spectrum agrees to 2 × 10⁻³ (the network's own arithmetic) and the waveform to 2.8 × 10⁻⁶ |
| the streaming window scheduler matches | ✅ the window schedule is the upstream's `iter_pcm`: unit-tested against it, frame for frame |

## Phase 4 — the pipeline

| gate | status |
| --- | --- |
| the condition texts match the upstream | ✅ the two texts the diffusion transformer reads are the upstream's, case for case: six cases, every byte the same |
| the plan's YAML is read like the upstream's | ✅ the six fields, the folded caption and the placeholder values (`plan.rs`) |
| the language model's stages follow the upstream's rules | ✅ the plan may not write a music token, the music stage writes nothing else, and the plan is drawn again with another seed when it was not closed (`pipeline.rs`) |
| the whole pipeline matches the upstream | ✅ the latents agree to **1.4 × 10⁻⁴** and the waveform to **1.0 × 10⁻⁴** (eight frames, 15 360 stereo samples) |
| the CLI renders a song | ✅ `--song --caption ... --out song.wav`: the plan, the music tokens and the waveform |
| the HTTP route renders a song | ✅ `POST /v1/audio/song`: the caption and the lyric in, a 48 kHz WAV out |

### The pipeline (2026-12-22)

The reference is the upstream's own chain, transcribed into
`tools/oracle/ace_music/reference_pipeline.py`: the conditions
(`acemusic/lm/conditions.py`), the two text towers and the flow model
(`acemusic/backend/pytorch/dit_tower.py` and `dit_model.py`), the seeded
noise and the samplers (`dit_noise.py` and `dit_sampling.py`) and the
spectrogram decoder (`audio_decoder_model.py`).

```sh
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input tools/oracle/ace_music/song_case.json \
  --dump /tmp/waveform.bin --latent-dump /tmp/latents.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py --reference /tmp/waveform.bin --engine /tmp/engine_waveform.bin
```

| piece | result |
| --- | --- |
| the audio latents (8 frames × 128) | the largest difference **1.4 × 10⁻⁴** |
| the waveform (8 frames, 15 360 stereo samples) | the largest difference **1.0 × 10⁻⁴** |

The two numbers are the sampler's own accumulation: sixteen velocity
evaluations amplify the tower's 10⁻⁶ into 10⁻⁴, and the decoder's 10⁻⁶
into the same.

### The conditions (2026-12-22)

The two texts the diffusion transformer reads are the upstream's
(`acemusic/lm/conditions.py`), transcribed into
`tools/oracle/ace_music/reference_conditions.py`:

```sh
python tools/oracle/ace_music/reference_conditions.py \
  --cases tools/oracle/ace_music/condition_cases.json --dump /tmp/conditions.bin

RMI_ACE_CONDITION_CASES=tools/oracle/ace_music/condition_cases.json \
RMI_ACE_CONDITION_DUMP=/tmp/conditions.bin \
  cargo test --profile release-fast --lib ace_music::conditions_tests -- --ignored --nocapture
```

| piece | result |
| --- | --- |
| the caption text and the lyric text of six cases | every byte the same |

Two rules of the upstream are worth writing down, because they are easy to
get wrong:

* the **instrumental rule comes first**: a lyric without words outside its
  section tags is `zxx`, whatever the plan says about the language;
* the plan's language is only used when it is a code: `unknown`, `und`,
  `zxx`, `None`, `none`, `null` and `N/A` all fall through to the
  upstream's `py3langid` classifier, which the engine does not ship -- it
  reports the gap instead of guessing a language.

## Phase 5 — the streaming recipe

| gate | status |
| --- | --- |
| the window schedule is the upstream's | ✅ `src/models/ace_music/timeline.rs` — the windows, the 256-frame overlap, the 16-frame redo and the published boundary, unit-tested against the upstream's `src/tests/test_timeline.py` |
| the blend is the upstream's, bit for bit | ✅ [timeline_crosscheck.py](timeline_crosscheck.py) — the upstream's `Timeline` and the engine's transcription side by side over twelve song lengths: **0.0** difference in the published audio and in the agreed latents, every time |
| the streamed pipeline matches the upstream | ✅ the waveform agrees to **5.9 × 10⁻⁵** and the latents to **4.5 × 10⁻⁵** (eight frames, 15 360 stereo samples) |
| the **two-window** case matches the upstream | ✅ the latents agree to **8.0 × 10⁻⁵** (300 frames, two windows) — the second window's locked rows, the redo blend and the silence source all land on the upstream's |
| the song route renders window by window | ✅ the CLI's `--song` and the HTTP route use the upstream's default recipe; `--no-streaming` (and the request's `"streaming": false`) ask for the whole-song one instead |

### The streaming recipe (2026-12-22)

The upstream's default is **not** the whole-song pass: the song is cut into
windows of 768 frames with a 256-frame overlap, every window is denoised on
its own, and the windows' audio is blended where they overlap so the
published sound never moves. `acemusic/timeline.py` is the schedule and
`acemusic/backend/pytorch/dit.py` is the windowed denoising.

```sh
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input tools/oracle/ace_music/song_case.json \
  --streaming --dump /tmp/waveform.bin --latent-dump /tmp/latents.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
RMI_ACE_PIPELINE_STREAMING=1 \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py --reference /tmp/waveform.bin --engine /tmp/engine_waveform.bin
```

| piece | result |
| --- | --- |
| the audio latents (8 frames × 128) | the largest difference **4.5 × 10⁻⁵** |
| the waveform (8 frames, 15 360 stereo samples) | the largest difference **5.9 × 10⁻⁵** |

### The two-window case (2026-12-23)

The eight-frame case above is a **single** window, so it never touches the
overlap: the second window is where the recipe's rules live. The song
[song_case_stream.json](song_case_stream.json) is 300 frames, which the
upstream's schedule cuts into two windows (0..256 and 256..300, with a
256-frame overlap and a 16-frame redo).

The upstream's audio and its DiT are separate workers, so the engine has the
same split: `denoise_streaming` does both, `denoise_streaming_latents` does
the DiT half alone. The latents are what the streaming recipe *decides* —
the windows, the locked rows, the redo and the overlap's reference — and the
decoder's convolution is a scalar loop, so a long song's **audio** takes
hours on the CPU while its **latents** take seconds.

```sh
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input tools/oracle/ace_music/song_case_stream.json \
  --streaming --dump /tmp/waveform.bin --latent-dump /tmp/latents.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case_stream.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
RMI_ACE_PIPELINE_STREAMING=1 RMI_ACE_PIPELINE_LATENTS_ONLY=1 \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture
```

| piece | result |
| --- | --- |
| the audio latents (300 frames × 128) | the largest difference **8.0 × 10⁻⁵**, the mean **7.2 × 10⁻⁶** |

Broken down by where the difference sits:

| region | what it is | the largest difference |
| --- | --- | --- |
| the locked rows (0..240) | window 1's latents, carried into window 2 | 4.7 × 10⁻⁵ |
| the redo rows (240..256) | the `torch.lerp` blend of the reference and the window | 4.7 × 10⁻⁵ |
| the new rows (256..300) | the frames only the second window denoises | 8.0 × 10⁻⁵ |

Every region is at the same order as the whole-song gate (1.4 × 10⁻⁴), and
the overlap region is *not* worse than the rest — which is the point: the
rules that only the second window exercises are the upstream's.

The **audio** of this case was not measured end to end: the decoder's
convolution is a scalar loop, and the 556 frames of this song took the
engine eight hours before the OS killed it. The audio half of the recipe —
the cross-fade and the published boundary — is covered instead by
[timeline_crosscheck.py](timeline_crosscheck.py), which agrees with the
upstream **bit for bit**.

Three things about the recipe are easy to get wrong, and each of them shows
up as a mismatch in the overlap region only:

* **The window's clean latents are the silence table from its first row.**
  The upstream repeats the table (`self.silence.repeat(...)[:padded]`) for
  every window, so the second window's source is *not* the silence table
  shifted by the window's start.
* **The redo is a blend, not a copy.** The upstream's `torch.lerp` mixes the
  reference's rows into the window's last 16 overlapping rows with the
  weights `linspace(0, 1, 16)`, so the first of them is the reference and
  the last is the window's own value.
* **The published boundary moves by the context, not by the hop.** The
  upstream publishes `end - CONTEXT` frames of a window that is not the
  last one, and keeps the rest as the *pending* audio; the next window's
  audio is cross-faded into it over the overlap.

### The timeline's own gate (2026-12-22)

The end-to-end gate above costs hours on the CPU (the decoder's convolution
is a scalar loop), so the timeline itself gets a gate of its own that runs in
a second: [timeline_crosscheck.py](timeline_crosscheck.py) writes a second,
independent transcription of the upstream's `Timeline` in numpy and drives
it and the engine's transcription with the same windows and the same audio.

```sh
python tools/oracle/ace_music/timeline_crosscheck.py
```

| song | published samples | the audio | the latents |
| --- | --- | --- | --- |
| 1 frame | 1 920 | **0.0** | **0.0** |
| 199 frames | 382 080 | **0.0** | **0.0** |
| 256 frames | 491 520 | **0.0** | **0.0** |
| 300 frames (two windows) | 576 000 | **0.0** | **0.0** |
| 768 frames (three windows) | 1 474 560 | **0.0** | **0.0** |
| 1301 frames (fixed windows) | 2 457 600 | **0.0** | **0.0** |

The difference is **0.0**, not "small": the two sides agree bit for bit,
including the cross-fade's weights. That last part is worth spelling out,
because the upstream's fade is `np.linspace(0, 1, samples, dtype=np.float32)`
— numpy computes it in float64 and casts, while the engine's own arithmetic
is float32 throughout, so the two only agree if the float32 division lands
on the same values. It does (the Rust pins numpy's own bits in
`timeline.rs`'s `the_fade_weights_are_numpy_s_linspace`), but that is a
property worth *testing* rather than assuming.

## Phase 6 — the DSpark draft model

The draft is the fifth component of the package. The upstream reduces it
before it runs (`acemusic/backend/pytorch/lm_reduce_drafter.py`): the head
and the Markov projection keep the rows from the text limit up, the draft's
own embedding is dropped (the target's is shared) and a `d2t` table maps a
draft row to a token id. The draft's *forward* lives in vLLM, so there is
no upstream oracle for its numbers — the gateable parts are the contract
(the reduction, the taps, the vocabulary map) and the effect.

### Phase 6a — the contract (2026-12-23)

| gate | status |
| --- | --- |
| the package declares the draft's shape (`ace_music.drafter.*`) and the mask token | ✅ the converter writes them and both packages were re-converted |
| the reduction is the upstream's, bit for bit | ✅ **byte-identical** to `lm_reduce_drafter.py`, in BF16 and in Q8_0 |
| the taps are the upstream's logical visits | ✅ `[1, 6, 23, 26, 29]` for depth 2, checked against the loop's 32 visits |
| the draft row → token id map | ✅ `d2t[i] = 248044 + i`, 32 801 rows |
| the package's draft loads as a DSpark sidecar | ✅ `src/models/ace_music/drafter.rs` presents it as one; the shared loader is unchanged |
| the draft's own embedding is dropped | ✅ the DSpark session embeds with the target's table |

The reduction's gate compares bytes, not numbers:

```sh
python tools/oracle/ace_music/drafter_reduce.py \
  --checkpoint models/ACE-Music-V1-Flash --quant bf16 --dump /tmp/drafter_ref.bin
RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DRAFTER_DUMP=/tmp/drafter_engine.bin \
  cargo test --profile release-fast --lib ace_music::drafter_tests -- --ignored --nocapture
cmp /tmp/drafter_ref.bin /tmp/drafter_engine.bin
```

| package | the head | the Markov projection | the dump |
| --- | --- | --- | --- |
| BF16 | 134 352 896 B (32 801 rows × 2048) | 16 794 112 B | **identical** |
| Q8_0 | 71 374 976 B | 8 921 872 B | **identical** |

Two conventions differ between the upstream and this repository, and both
are load-bearing:

* vLLM reads `d2t` as an **offset** (`token = draft_id + d2t[draft_id]`) and
  the upstream writes a constant; the DSpark loader here maps a row to its
  token id, so the table holds `248044 + i`.
* the upstream reduces the checkpoint **before** it is quantised and the
  engine reduces the **quantised** rows. A quantised row does not depend on
  its neighbours, so the two are the same bytes — which is what the Q8_0
  row of the table above measures.

One more trap: the package's `ace_music.drafter.markov_context` means "the
confidence head reads the Markov context" (the release's
`confidence_head_with_markov`), while the DSpark loader's
`has_markov_context` means the *recurrent* Markov head of the Inkling 2
variant, which is mutually exclusive with the confidence head. The same
word, two meanings: this draft is the plain one.

### Phase 6b — the capture (2026-12-23)

The draft reads the target's hidden state at a few **logical visits** of the
loop. The engine captures them at the top of the visit — the layer's input,
before the core block's injection — and the reference captures the same
states at the same logical layers.

| gate | status |
| --- | --- |
| the capture matches the reference's tapped layers | ✅ worst relative **3.4 × 10⁻⁷**, worst absolute 9.2 × 10⁻⁵ over 4 steps × 5 taps |
| a batch's rows all get their logits | ✅ the batched projection gives the per-row projection's values |

```sh
python tools/oracle/ace_music/reference_lm.py \
  --checkpoint models/ACE-Music-V1-Flash --max-tokens 4 --dtype float32 \
  --dump-taps /tmp/taps_ref.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_TAPS_DUMP=/tmp/taps_engine.bin \
  cargo test --profile release-fast --lib ace_music::capture_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_capture.py \
  --reference /tmp/taps_ref.bin --engine /tmp/taps_engine.bin
```

| step | tap 1 | tap 6 | tap 23 | tap 26 | tap 29 |
| --- | --- | --- | --- | --- | --- |
| 0 (the prefill) | 6.0e-07 | 7.6e-06 | 3.1e-05 | 4.6e-05 | 9.5e-06 |
| 1 | 3.8e-06 | 1.6e-06 | 3.1e-05 | 1.5e-05 | 1.7e-05 |
| 2 | 3.9e-07 | 2.4e-06 | 1.5e-05 | 3.1e-05 | 9.2e-05 |
| 3 | 1.1e-06 | 7.6e-06 | 7.6e-06 | 1.5e-05 | 3.1e-05 |

The numbers are the largest absolute difference of a hidden state; the
residual stream's magnitude is a few hundred, so the relative difference is
three orders of magnitude smaller. This gate is what says the engine's
*visit* `i` is the reference's *logical layer* `i` — the taps have to point
at the same places the upstream's draft would read.

The second gate is the batched projection: the verification needs the
target's logits for every row of a batch, and the vocabulary matrix is
1.1 GB in Q8_0, so the rows are projected in one pass instead of one pass
per row. The values have to be the per-row kernel's.

### Phase 6c — the speculative music stage (2026-12-23)

The DSpark draft proposes tokens, the target verifies them in **one**
forward pass over `[anchor, draft_0, ...]`, and the accepted ones are
committed. Two things make the ACE-Music target different from the Qwen3.5
one the shared DSpark path was written for:

* the draft reads the loop's **logical visits** (phase 6b ✓);
* the target's recurrent state cannot be put back by replaying the
  recurrent layers alone — their inputs are the loop's hidden states — so
  the rollback runs the whole loop over the accepted rows.

| gate | status |
| --- | --- |
| the greedy music stage writes the plain run's tokens | ✅ **50/50 identical**, token for token |
| the speculation's speed on the CPU | ⚠️ **slower**: 70.1 s against 40.8 s for the same 50 tokens |

The gate runs the language model's three stages twice — once plain and
once with the draft — and compares the music stage's tokens:

```sh
RMI_ACE_MUSIC_MODEL=<package>.gguf   cargo test --profile release-fast --lib ace_music::pipeline_tests::the_speculative -- --ignored --nocapture
```

The speed number is the reason the draft is **off by default**
(`--song-drafter` and `"drafter": true` turn it on). A speculative round
runs the target over the whole draft block — nine rows for a block of
eight — and the CPU gains nothing from the wider batch, because a matrix
multiply over nine rows costs nine times a multiply over one. The win of
speculative decoding is the device's batching, and ACE-Music has no device
path for its language model yet.

### The rejection sampling (2026-12-23)

The greedy acceptance compares the draft's token with the token the target
would write, and a sampled target has no single answer. The exact
rejection sampling is what makes the draft usable at the default
temperature: the draft's proposal is a **draw from its own distribution**
`q`, it is accepted with the probability `min(1, p(x) / q(x))`, and a
rejected proposal is replaced by a draw from `norm((p - q)+)`. The result
is a draw from the target's distribution `p`.

| gate | status |
| --- | --- |
| the rejection sampling draws the target's distribution | ✅ 60 000 draws: 0.5 / 0.3 / 0.2 against the target's 0.5 / 0.3 / 0.2 |
| the target's distribution follows the sampler's chain | ✅ the greedy chain, the top-k and the nucleus |
| the music stage runs with the rejection sampling | ✅ 50 music tokens, all inside the music block |

The proposal has to be a *draw* from `q`: taking the largest logit breaks
the theorem, which is why the draft draws when the rejection sampling is
on and keeps llama.cpp's greedy pick otherwise. The shared DSpark session
gained the two things that needs — a flag that turns the greedy pick into
a draw, and the distribution itself — and its own paths are untouched (the
buffers grow only when the flag is on).

## Phase 7 — the decoder's speed

The decoder is the song route's bottleneck: the seven stream stages cost
about 80 gigamultiplies for eight frames, and the shared
transposed-convolution kernel is a scalar gather loop. Two seconds of
music took **1229 s** on eight threads.

`RMI_ACE_DECODER_PROFILE=1` prints where the time goes. Measured over
eight frames on four threads (the numbers are per branch):

| stage | the 3×3 convolution | the transposed convolution | the rest |
| --- | --- | --- | --- |
| 0 | 0.53 s | 1.69 s | ~0 |
| 1 | 0.26 s | 1.49 s | ~0 |
| 2 | 1.24 s | 3.41 s | ~0 |
| 3 | 3.43 s | 7.75 s | ~0 |
| 4 | 3.54 s | 10.64 s | ~0 |
| 5 | 7.32 s | 19.17 s | ~0 |
| 6 | 6.3 s | 23.1 s | ~0 |

**Three quarters of the decoder's time is the transposed convolution**
(the upsampler) and a quarter is the 3×3 convolution; the SnakeBeta
activations, the nearest upsample and the residual add are free.

The 3×3 convolution already has a device path (the shared
`conv3d_tiled`), so `--gpu` puts that quarter on the device:

| path | the eight-frame decode | against the upstream |
| --- | --- | --- |
| the CPU | 181 s | **2.75 × 10⁻⁶** |
| the device (the 3×3 convolutions only) | 134 s | **2.68 × 10⁻⁶** |

The device's numbers are *closer* to the upstream than the CPU's, which is
the expected direction: the upstream itself runs the decoder on the device
in float16. `RMI_ACE_DECODER_DEVICE=1` asks the decoder's gate for the
device path.

The transposed convolution has no device kernel. That is the remaining
three quarters.

### 7a — the profiler and the fix (2026-12-23)

The profile is the measurement above; the Vulkan **test** build on this
branch was broken (a `Qwen35Config` initializer missing the `bidirectional`
field the ACE-Music work added) and is fixed.

### 7b — the plane-wise 3×3 convolution (2026-12-23)

The shared kernel walks every output element on its own: it contracts the
kernel axis with one small dot per (input channel, kernel row) and pays the
address arithmetic for every element. The repo already knew the other form
is better — `conv3d_pointwise` (the 1×1 path) walks "the whole pixel plane
once per (out_ch, in_ch) pair so it vectorises over the contiguous plane" —
and the decoder's layout (`[channels, time, freq]`, freq contiguous) is
that form's best case.

`conv2d_plane` (`src/ops/nn.rs`) is that form: for every (output channel,
input channel, kernel row) it contracts the kernel's columns into a row of
the destination and adds that row. It is **additive** — `conv3d_generic_cpu`
and `conv_transpose3d` are untouched, so no other model's numbers move.

The arithmetic is the shared kernel's, tap for tap: the kernel's columns
are summed in the same order and the groups are added to the running sum in
the same order (the shared kernel contracts the kernel axis with one dot),
so the two produce the **same bits**. `conv2d_plane_matches_conv2d` asserts
that, bit for bit, over a matrix of shapes, groups and paddings.

| shape | the shared kernel | the plane-wise form | |
| --- | --- | --- | --- |
| 256×32×1024 → 256, 3×3 | 38.6 s (1.0 GFLOP/s) | **0.40 s** (95.8 GFLOP/s) | 96× |
| 512×32×128 → 512, 3×3 | 6.9 s (2.8 GFLOP/s) | **0.16 s** (118.2 GFLOP/s) | 42× |
| 128×32×2048 → 2, 7×7 (the head) | 0.29 s | **0.007 s** (246.3 GFLOP/s) | 44× |

### 7c — the transposed convolution's phases (2026-12-23)

A transposed convolution with the stride `(st, sf)` is `st × sf` regular
correlations, one per phase `(ph, qw)`: the output row `oh` only sees the
kernel rows `kh` with `kh ≡ (oh + pt) (mod st)`, and the phase's kernel
reads the source **behind** the output (`ih = q_h − j`), because the
transposed convolution gathers backwards. The phase's weights are packed
once, at load time, next to the bundle's own layout conversion.

`conv_transpose2d_phases` is the plane-wise form of a phase: the phase's
taps are added one by one, in the order the shared kernel visits them, so
the result is **bit-identical** to `conv_transpose3d`.
`conv_transpose2d_phases_match_conv_transpose3d` asserts that, bit for bit,
over a matrix of strides, kernels and paddings.

| shape | the shared kernel | the phase form | |
| --- | --- | --- | --- |
| 256×32×512 → 256, kernel 3×4, stride 1×2 | 19.4 s (1.3 GFLOP/s) | **0.22 s** (117.7 GFLOP/s) | 89× |
| 256×32×256 → 256, kernel 3×4, stride 1×2 | 8.4 s | **0.12 s** (105.7 GFLOP/s) | 69× |
| 512×32×64 → 512, kernel 4×8, stride 2×4 | 74.1 s (0.5 GFLOP/s) | **0.65 s** (52.7 GFLOP/s) | 114× |

### 7d — the result (2026-12-23)

The eight-frame decode, measured over four threads:

| path | the eight-frame decode | against the upstream |
| --- | --- | --- |
| before (the shared kernels) | 181 s | 2.75 × 10⁻⁶ |
| **the plane-wise forms** | **5.7 s** (31×) | **2.75 × 10⁻⁶** |
| the device (the 3×3 convolutions only, before) | 134 s | 2.68 × 10⁻⁶ |

The waveform is **unchanged**: the kernels are bit-identical, so the
largest difference from the upstream is the same 2.75 × 10⁻⁶ it was before
the change. The per-stage profile (four threads, per branch):

| stage | the 3×3 convolution | the transposed convolution |
| --- | --- | --- |
| 0 | 0.088 s (was 0.53 s) | 0.290 s (was 1.69 s) |
| 1 | 0.094 s (was 0.26 s) | 0.210 s (was 1.49 s) |
| 2 | 0.102 s (was 1.24 s) | 0.306 s (was 3.41 s) |
| 3 | 0.130 s (was 3.43 s) | 0.381 s (was 7.75 s) |
| 4 | 0.090 s (was 3.54 s) | 0.276 s (was 10.64 s) |
| 5 | 0.137 s (was 7.32 s) | 0.395 s (was 19.17 s) |
| 6 | 0.219 s (was 6.3 s) | 0.342 s (was 23.1 s) |

The device path is still there and still good (2.68 × 10⁻⁶, closer to the
upstream than the CPU's), but it is no longer what decides the song's
time: the CPU's plane-wise forms are. A device kernel for the transposed
convolution would need a new shader, and the shader gate needs the
**reproducible toolchain** (CI rebuilds every SPIR-V byte for byte with
glslang 15.1.0), so it stays deferred.

## Phase 8 — the language rule

The upstream's `acemusic/lm/conditions.py` decides the DiT's language line
with three rules: an instrumental is `zxx`; otherwise the plan's first
language code wins; otherwise the lyrics' own language is classified by
`py3langid`, restricted to the upstream's `TRAINING_LANGUAGES`.

The third rule is the one the engine cannot do — and it turns out the
**upstream cannot do it either**. `py3langid==0.4.0`'s model has no `nb`
class (it has `no` and `nn`), and `set_languages` refuses a code the model
does not know:

```text
ValueError: Unknown language code(s): {'nb'}
```

So a song whose plan carries no language fails on the upstream too, with an
unhandled `ValueError` instead of a language. The engine refuses the same
way and says why, instead of guessing a language the upstream would not
have produced.

`tools/oracle/ace_music/reference_language.py` transcribes the upstream's
rule **with** the real `py3langid` (the package lives in the repository's
`models/.venv`), and the engine's gate compares the two case by case:

| 门 | 结果 |
| --- | --- |
| 上游的规则逐条跑出来 | ✅ `reference_language.py`：8 个用例，3 个 `zxx`、2 个计划里的语言、3 个上游自己抛 `ValueError` |
| 引擎与上游逐条相同 | ✅ `the_language_rule_matches_the_reference`：8/8（含上游抛错的三条，引擎同样拒绝） |
| 引擎不猜语言 | ✅ 计划没有语言且歌词有词时，引擎明确报错并让调用方给出语言（CLI 的 `--language`、HTTP 的 `vocal_language`） |

复现：

```sh
models/.venv/Scripts/python.exe -m pip install py3langid==0.4.0

models/.venv/Scripts/python.exe tools/oracle/ace_music/reference_language.py \
  --cases tools/oracle/ace_music/language_cases.json --dump /tmp/languages.txt

RMI_ACE_LANGUAGE_CASES=tools/oracle/ace_music/language_cases.json \
RMI_ACE_LANGUAGE_DUMP=/tmp/languages.txt \
  cargo test --profile release-fast --lib ace_music::language_tests -- --ignored --nocapture
```

**如果以后要跑上游「本来想要」的那条规则**（把 `nb` 去掉，模型里的 `no` 与
`nn` 顶上），配方已经量过、也验过：

* py3langid 的特征是**字节 n-gram**（长度 2–6），模型的 DFA 把它压成一张
  9.8 M 项的转移表（39 MB）。**DFA 不用带**：它的行为等价于「每个位置取
  **最长**的、在特征词表里的后缀」——在上游自己的 160 条歌词上**逐个特征
  的计数完全相同**，在 3000 条随机字节串上也完全相同；
* 特征词表是 101 381 条字符串（合计约 400 KB），朴素贝叶斯的表是
  100 053 × 49 个 float16（约 10 MB）；
* 算术照抄：`log1p(count) · ptc + pc`，再取 argmax（softmax 只影响置信度，
  上游只取语言码）。

也就是说这条规则**可以**不依赖 Python 跑，只是那 10 MB 的表得进包（GGUF
的张量），而这已经不是「与上游对齐」，是**比上游多走一步**——所以先记在
这里，不擅自做。

## The looped LM on the device — two hosts

The device path for the looped language model is off by default
(`RMI_ACE_LM_DEVICE=1` turns it on). It has been measured on two hosts; the
numbers differ in a way that changes the conclusion, so they are recorded
separately.

### RTX 3060 Ti (Windows, the branch's own numbers)

| | |
| --- | ---: |
| CPU loop decode (32 visits) | 150.2 ms/token |
| Device loop decode | 55.7 ms/token |
| Greedy tokens | 33/33 steps equal |
| Largest logit difference | 0.4 |

### NVIDIA shared-memory machine (Linux aarch64, 2027-01-03)

Model: the repository's own conversion of the five published components into
`ACE-Music-V1-Flash-q8_0.gguf` (10,342,381,696 bytes, 1466 tensors), source
ModelScope `acemusic/ACE-Music-V1-Flash`. Eight threads, Q8_0.

| | |
| --- | ---: |
| CPU loop decode (32 visits) | **31.4 ms/token** |
| Device, 24 physical layers, one pass | 31.0 ms/token (13 submissions) |
| One submission (begin + submit + fence) | 51 µs |
| One injection round trip (8 KB) | 2 µs on the device-local arena, 2 µs on a mapped arena |
| Per token, projected: whole graph / cut at the two core-block starts / one submission per visit | 41.4 / 41.5 / 43.0 ms |
| 43-row prefill: CPU loop / device | 249.3 / 115.8 ms |

**The device is slower than the CPU here** (41.4 against 31.4 ms/token), where
the RTX 3060 Ti was 2.7× faster. The loop on the device is not worth it on this
host.

**The numerical gate fails here.** `the_loop_on_the_device_matches_the_cpu_step_by_step`
runs 32 steps: the greedy tokens agree at every step it reached (0–24), and the
largest logit difference per step was 0.079–0.335, inside the gate's
`0.35 + 0.35·|logit|`. At step 25 one pair of logits differs by 0.468 (device
−0.165204 against CPU 0.30270517, allowed 0.4559), so the gate fails. On the
RTX 3060 Ti all 33 steps pass. The device path is therefore neither
bit-for-bit nor inside the written tolerance on this host.

**Where the two backends part company** (`where_the_two_backends_part_company`):
row 17 of the 43-row chunk, after physical layer 4, with a largest difference of
4.730e-4 (the RTX: row 15, physical layer 5, 2.964e-4) — independent of the
chunking.

**Node level** (`the_shared_trunks_nodes_against_the_cpu`): the first ten
physical layers are bit-for-bit equal in `q_conv_predelta`, `k_conv_predelta`,
`attn_residual` and `attn_post_norm` (0), and `final_output` stays in
1.8e-7…3.8e-6 — the same band as the RTX's 2.4e-7…9.5e-6. From physical layer
10/11 the difference starts to grow: 1.1e-3 at layer 11, 1.0e-2 at layer 15,
3.5e-2 at layer 23.

**The amplification is the device's-independent part**
(`how_much_a_small_perturbation_moves_the_logits`): a 2e-6 relative
perturbation at the two cuts moves the logits by 0.090–0.318 (the RTX:
0.09–0.33). What differs between the hosts is the size of the difference the
loop starts from, not the factor it multiplies it by.

### The softplus logarithm, measured on the CPU

The branch's handoff asked whether the shipped `libm_log` agrees with the
host's `logf` bit for bit. Both GLSL implementations were ported to Rust as
they are written — `host_libm.glsl`'s f32 double-double arithmetic and
`nemotron_h_ssm_libm.glsl`'s f64 transcription — and compared with this host's
glibc `logf` (`f32::ln`).

| Implementation | The 602,021 arguments of a softplus | 41,943,040 raw arguments in [0.5, 2^24) |
| --- | ---: | ---: |
| `host_libm.glsl`'s `libm_log` (f32) | **0 differ** | **1 differs** (x = 4.320346355, one ulp) |
| `nemotron_h_ssm_libm.glsl`'s `glibc_logf` (f64) | **0 differ** | **0 differ** |

The comparison is reproducible with `tools/oracle/ace_music/libm_log_cmp.rs`,
which ports both GLSL implementations to Rust as they are written and compares
them with the host's `logf`:

```bash
rustc -O -o /tmp/libm_log_cmp tools/oracle/ace_music/libm_log_cmp.rs
/tmp/libm_log_cmp shaders/glsl/host_libm.glsl shaders/glsl/nemotron_h_ssm_libm.glsl
```

So the f32 `libm_log` already agrees with glibc's `logf` over the range the
softplus sees — the Nemotron-H comment's "one ulp apart on the softplus" does
not reproduce on this host — and the device can match the host's `logf` without
double precision. The f64 transcription is bit-for-bit equal to glibc's `logf`
everywhere, and is what a device needs if it wants to be exact outside the
softplus's range. The UCRT half of the question cannot be answered here.

## Coverage matrix

Every cell is a real run against the converted package. A cell that was not
run says so — "implemented" is not "verified".

| dimension | BF16 | Q8_0 | note |
| --- | --- | --- | --- |
| CLI (CPU) | ✅ 43 ids, 16/16 tokens | ✅ 43 ids, 16/16 tokens | the reference's greedy tokens |
| HTTP (CPU) | ✅ `prompt_tokens: 43` | ✅ `prompt_tokens: 43` | the reference's text |
| CLI (auto) | ✅ the device is found, the stage runs on the CPU | — | no device path for the loop |
| CLI (strict Vulkan) | ✅ refused with a clear message | — | no silent fallback |
| JEV | ⬜ not applicable | ⬜ | the upstream's protocol is generative; it defines no choice/score semantics and none is claimed |
| Q4_K_M | ⬜ not run | ⬜ | the recipe is written down in `docs/develop/ACE_MUSIC.md` (the upstream's quality run is the WildSongBench/ASB benchmark with the public scorers; its own recipes are 16/15/50 steps, **not** a 64-step run — the earlier claim in this file was wrong) |
| the DiT and the decoder | ✅ the towers, the flow model and the decoder all match the upstream | ✅ the same (the DiT is BF16 and the decoder F32 in every mode) | phase 2 and phase 3 |
| the pipeline | ✅ the latents to 1.4 × 10⁻⁴ and the waveform to 1.0 × 10⁻⁴ | ✅ the same numbers (the DiT and the decoder are not quantized) | phase 4 |
| the streaming recipe | ✅ the waveform to 5.9 × 10⁻⁵ and the latents to 4.5 × 10⁻⁵ (one window); the two-window case's latents to 8.0 × 10⁻⁵ | ✅ the same numbers (the DiT and the decoder are not quantized) | phase 5 |
| the draft's contract | ✅ the reduction is byte-identical to the upstream's | ✅ the same (the reduction cuts the quantised rows) | phase 6a |
| the draft's capture | ✅ worst relative 3.4 × 10⁻⁷ against the reference's tapped layers | ✅ the same | phase 6b |
| the draft's speculation | ✅ the greedy music stage writes the plain run's 50 tokens; ⚠️ **1.7× slower** on the CPU | ✅ the same | phase 6c |
| the decoder's device path | ✅ the 3×3 convolutions run on the device: 181 s → 134 s, and **2.68 × 10⁻⁶** against the upstream (closer than the CPU's 2.75 × 10⁻⁶) | ✅ the same | phase 7a |
| the decoder's plane-wise forms | ✅ the 3×3 convolution and the transposed convolution are **bit-identical** to the shared kernels and 42–114× faster: the eight-frame decode 181 s → **5.7 s**, and the waveform is unchanged at **2.75 × 10⁻⁶** | ✅ the same (the decoder is F32 in every mode) | phase 7b, 7c |
| the decoder's transposed convolution on the device | ⬜ not on the device: the CPU's phase form is fast enough, and a new shader needs the reproducible glslang 15.1.0 toolchain | ⬜ | phase 7d (deferred) |
| the language rule | ✅ the engine's rule is the upstream's, case by case: 8/8, including the three cases where the upstream's own `py3langid` fallback raises (`Unknown language code(s): {'nb'}`) — the engine refuses there too, and says why | ✅ the same | phase 8 |

### The decoder (2026-12-22)

The decoder is the EAR_VAE2 spectral decoder: a one-dimensional bottleneck
over the latents, a split into eight frequency bands, seven residual
upsampling stages, a 7x7 head that predicts the two channels' complex
spectra and a centered inverse STFT.

```sh
python tools/oracle/ace_music/reference_decoder.py \
  --checkpoint models/ACE-Music-V1-Flash --frames 2 --dtype float32 \
  --input-dump /tmp/decoder_input.bin --dump /tmp/waveform.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DECODER_INPUT=/tmp/decoder_input.bin \
  RMI_ACE_DECODER_DUMP=/tmp/engine_waveform.bin \
  cargo test --profile release-fast --lib ace_music::decoder_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py --reference /tmp/waveform.bin --engine /tmp/engine_waveform.bin
```

| piece | result |
| --- | --- |
| the waveform (8 frames, 30 720 stereo samples) | the largest difference **2.8 × 10⁻⁶** |
| the waveform (2 frames, 7 680 stereo samples) | the largest difference 3.8 × 10⁻⁶ |
| the complex spectrum before the inverse STFT | the largest difference 2 × 10⁻³, the mean 3.4 × 10⁻⁵ |

Two things about the release's bundle are invisible in the shapes and both
have to be undone when the weights are loaded:

* the **SnakeBeta** activations are stored *folded* -- the exponential of
  `alpha` and `1 / (beta + eps)` -- so the activation only multiplies;
* the convolution weights are stored **permuted** as `(out, h, w, in)`,
  which torch wants as `(out, in, h, w)` for a convolution and as
  `(in, out, h, w)` for a transposed one. The transposed convolutions are
  square, so the shapes cannot catch a mistake here.

**The decoder's CPU path is slow.** The shared convolution kernel is a
scalar loop, and the decoder's seven stages cost about 80 gigamultiplies
for eight frames -- 32 seconds on four threads. The upstream runs the
decoder on the device in float16; the engine has no device path for it yet,
so a song is a matter of minutes rather than seconds.

## Precision policy

* The **DiT stays BF16** and the **decoder stays F32** in every quantisation
  mode. A flow-matching sampler amplifies weight noise at every step; the
  same reasoning keeps YuE2's NAR stream in BF16.
* The **LM and the drafter** follow the requested mode. Block formats have
  to clear the full-model gates before they are called supported.
* The norms, the biases, the depthwise convolution and the SSM scalars stay
  F32 in every mode: the trunk reads them through the F32 path.

## Numerical policy

The engine's CPU path is the reference; the Vulkan path is compared against
it. Where the upstream reference is available, the comparison is against the
upstream, not against ourselves. A gate that cannot be measured is not a
gate that can be passed.

The engine's arithmetic is float32 throughout, while the upstream's runtimes
use the model's bfloat16. The state table is therefore kept in float32 as
well, where the upstream casts it to bfloat16 before use: one bfloat16
rounding (0.4 %) per entry, well inside the 8 × 10⁻⁵ the logits carry
against the float32 reference.

**The declared reference decides the arithmetic.** The repo's trunk follows
llama.cpp where llama.cpp is the reference — a BF16 matrix narrows its
activations to BF16 before the projection, and the SiLU uses ggml's fast
exponential. Where the declared reference is the upstream implementation
instead, the model says so and the trunk's contracts are switched off: this
model loads its matrices with float32 activations
(`docs/develop/GGML_PARITY_BOUNDARY.md` puts the upstream implementation
first in the authority order). Nothing in the shared trunk changes for the
architectures that keep llama.cpp as their reference.
