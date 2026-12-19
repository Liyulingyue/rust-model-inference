# ACE-Music-V1-Flash acceptance gates

Every gate below is a **hard** gate: the adaptation is not "supported" until
each of them passes. The status column is the truth today, not an intention.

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

Four engine defects and one in the reference script, each of which a "the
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
| the two text towers encode prompt and lyrics | ⬜ |
| the packed window (prompt, lyric, vocal reference, t-token, audio) matches | ⬜ |
| the main tower's "with query" GDN and attention match | ⬜ |
| the refiner layers (18..23) match | ⬜ |
| the Euler and AB3 samplers match | ⬜ |
| the APG guidance matches | ⬜ |

## Phase 3 — the decoder

| gate | status |
| --- | --- |
| the spectrogram decoder matches | ⬜ |
| the iSTFT (centre = true, n_fft 4096, hop 480, 48 kHz) matches | ⬜ |
| the streaming window scheduler matches | ⬜ |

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
