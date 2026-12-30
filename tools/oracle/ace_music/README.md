# ACE-Music-V1-Flash

The pinned reference for the `ace_music` adaptation.

> The ledger for this model is
> [#432](https://github.com/Liyulingyue/rust-model-inference/issues/432):
> every ACE-Music step lands there, with its gate and its numbers.

## What is pinned

| item | value |
| --- | --- |
| model | `acemusic/ACE-Music-V1-Flash` (ModelScope) |
| upstream code | <https://github.com/ACE-Music/ACE-Music-V1-Flash> |
| upstream commit | `9ceb015365da1b90dbeaab9e64f8e75ca6db1e83` |
| release configs | [release-config.json](release-config.json) (the six shipped `config.json` files, verbatim) |
| config hashes | [source-manifest.json](source-manifest.json) |
| acceptance gates | [validation.md](validation.md) |

The upstream commit is the reference implementation, **not** the source of the
weights: the release ships safetensors, and the upstream repository ships the
runnable pipeline (vLLM/MLX adapters) that consumes them.

## The five components

| component | file | tensors | what it is |
| --- | --- | --- | --- |
| `lm` | `lm/model.safetensors` | 320 | Qwen3.5-2B text stack, 24 physical layers, vocab 280845 |
| `loop` | `lm/loop/weights.safetensors` | 3 | the injection parameters of the looped LM |
| `dit` | `dit/weights.safetensors` | 1003 | the flow-matching DiT: one main tower, two text towers |
| `decoder` | `decoder/weights.safetensors` | 76 | the spectrogram decoder (SnakeBeta convolutions) |
| `drafter` | `drafter/model.safetensors` | 64 | the DSpark draft model (5 layers, confidence + markov heads) |

1466 tensors in total. The converter asserts the inventory exactly: a renamed
or missing tensor fails the conversion instead of loading as a silent gap.

## The upstream files that matter

Fetched from the pinned commit into `F:/tmp/ace/upstream/` (not committed;
they carry the reference semantics):

| file | what it pins |
| --- | --- |
| `lm_loop.py` | the physical-to-logical layer map and the loop's own state |
| `lm_loop_native.py` | **where the injection happens**: the first core visit starts from the position table and keeps one write; the later visits decay the previous output and add the same write |
| `loop_config.py` | the loop depth, the injection kind and the orthogonal epsilon |
| `loop_boundary.py` | the orthogonal injection itself |
| `lm.py` | the stage protocol (plan / abc / music), the vocabulary rules |
| `lm_vocab_split.py`, `lm_vocab_limit.py`, `lm_window_penalty.py` | the stage vocabulary rules |
| `lm_reduce_drafter.py` | the draft checkpoints the drafter taps |
| `dit_model.py` | the timestep embedding, the packed window layout |
| `dit_tower.py` | the tower layers, the GDN/attention "with query" variants, the refiner |
| `dit_sampling.py` | the Euler and AB3 flow samplers |
| `dit_noise.py` | the noise schedule |
| `audio_decoder_model.py` | the spectrogram decoder and the iSTFT |

## Facts established while pinning

* **The loop is a layer-list expansion, not a new architecture.** The physical
  24-layer Qwen3.5 stack is visited as
  `0..8 + (8..16) × depth + 16..24`; the release ships `depth = 2`, so one
  generation runs 32 logical visits over 24 physical layers. Every logical
  visit keeps its own KV slots and its own recurrent state.
* **The injection is orthogonal.** Between two core visits the hidden state is
  decayed and the write is projected orthogonal to the retained state:
  `retained = state * decay; retained -= <retained, write> / (<write, write> + eps) * write; state = retained + write`.
* **The write is computed once.** The first core visit keeps
  `write = linear(hidden + residual, projection) · scale`; every later core
  visit reuses it. The first core visit starts from `initial_state[position]`,
  not from the prelude's hidden state.
* **The loop's weights are three tensors.** `projection` (2048 × 2048),
  `log_a` and `dt_bias` (2048 each), from which
  `scale = softplus(dt_bias)` and `decay = exp(-softplus(dt_bias) · exp(log_a))`.
* **The music vocabulary is one contiguous block.** The LM's 280845-token
  vocabulary is 248044 base tokens, 33 Qwen3.5 specials and 32768 music
  tokens `<|00000|>`..`<|32767|>` at ids 248077..280844. The `plan` stage may
  not emit a music token; the `music` stage emits nothing else.
* **The recurrent state's initial value is generated, not stored.** The
  upstream builds `initial_state` at run time from `torch.randn` with
  `manual_seed(42)`, so a bit-exact port needs the same RNG stream.
* **The decoder's convolutions are already weight-normalised.** The release
  stores `conv1.weight` with no `weight_g`/`weight_v`, and the per-output
  channel norms are not 1, so the checkpoint holds the effective weight: the
  engine must not re-apply the normalisation.
* **The main tower repeats the text towers' 3:1 linear/full attention mix**,
  and its last six layers (18..23) carry the bidirectional refiner weights.

## Reproducing the conversion

```bash
python tools/converter/ace_music/convert_ace_music.py \
  --root models/ACE-Music-V1-Flash \
  --out models/ACE-Music-V1-Flash/ACE-Music-V1-Flash-bf16.gguf \
  --quant bf16
```

## The reference run

The upstream's vLLM adapter needs Linux, a GPU and a pinned vLLM. Its own
portable runtime (`acemusic/backend/pytorch/lm_transformers.py`) needs only
torch and transformers, and that is what the engine is compared against;
[reference_lm.py](reference_lm.py) transcribes it so the numbers can be
reproduced from a checkout of this repository alone.

```bash
python tools/oracle/ace_music/reference_lm.py \
  --checkpoint models/ACE-Music-V1-Flash --max-tokens 16 --dtype float32 \
  --dump-logits /tmp/reference_logits.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_LOGITS_DUMP=/tmp/engine_logits.bin \
  cargo test --profile release-fast --lib ace_music -- --ignored --nocapture

python tools/oracle/ace_music/compare_logits.py \
  --reference /tmp/reference_logits.bin --engine /tmp/engine_logits.bin
```

[compare_logits.py](compare_logits.py) prints the largest and mean logit
difference of every step next to the margin between the reference's top two,
so a flipped pick can never be waved through as noise without the numbers
that would justify it.

## The entry points

Both front-ends render the upstream's own prompt
(`contract.build_chat_prompt(prepare_user_prompt(caption, lyric))`), so the
prompt can be compared **token by token** against the reference's 43 ids:

```bash
# CLI: --prompt is the *user* prompt (the prepared caption + lyric).
./target/release-fast/rust-model-inference.exe \
  --model <package>.gguf \
  --prompt "$(printf '# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n')" \
  --max-tokens 16 --temp 0 --threads 8

# HTTP: the system turn and the user turn are the request's two messages.
curl -s -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ace_music-bf16","messages":[ \
        {"role":"system","content":"# Instruction\nGenerate audio semantic tokens based on the given conditions:"}, \
        {"role":"user","content":"# Caption\na warm acoustic guitar\n\n# Lyric\n[Instrumental]\n"}], \
       "max_tokens":16,"temperature":0}' \
```

## The diffusion transformer

[reference_dit.py](reference_dit.py) transcribes the upstream's `Tower` and
`FlowText2Music` and runs them, so the engine's three towers and its flow
wrapper can be compared against the reference's hidden states:

```bash
# The main tower over a deterministic window.
python tools/oracle/ace_music/reference_dit.py \
  --checkpoint models/ACE-Music-V1-Flash --main --rows 8 --dtype float32 \
  --dump /tmp/main_input.bin --layer-dump /tmp/main_layers.bin --output-dump /tmp/main_output.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DIT_INPUT=/tmp/main_input.bin \
  cargo test --profile release-fast --lib ace_music::dit_tests::the_main_tower_matches_the_reference -- --ignored --nocapture

# The flow model's forward over the same kind of window.
python tools/oracle/ace_music/reference_dit.py \
  --checkpoint models/ACE-Music-V1-Flash --flow --rows 8 --dtype float32 \
  --flow-input /tmp/flow_input.bin --dump /tmp/flow_velocity.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_FLOW_INPUT=/tmp/flow_input.bin \
  cargo test --profile release-fast --lib ace_music::dit_tests::the_flow_model_matches_the_reference -- --ignored --nocapture

python tools/oracle/ace_music/compare_dit.py \
  --reference /tmp/main_output.bin --engine /tmp/engine_main_output.bin
```

[compare_dit.py](compare_dit.py) compares the two dumps and, with `--block`,
the per-layer dumps block by block — which says the first layer the two
disagree at.

## The spectrogram decoder

[reference_decoder.py](reference_decoder.py) transcribes the upstream's
EAR_VAE2 spectral decoder and its centered inverse STFT, so the engine's
waveform can be compared against the reference's:

```bash
python tools/oracle/ace_music/reference_decoder.py \
  --checkpoint models/ACE-Music-V1-Flash --frames 2 --dtype float32 \
  --input-dump /tmp/decoder_input.bin --dump /tmp/waveform.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DECODER_INPUT=/tmp/decoder_input.bin \
  cargo test --profile release-fast --lib ace_music::decoder_tests -- --ignored --nocapture
```

## The pipeline

[reference_pipeline.py](reference_pipeline.py) runs the upstream's whole
chain -- the conditions, the two text towers, the flow model, the seeded
noise, the sampler and the spectrogram decoder -- so the engine's pipeline
can be compared against it:

```bash
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input tools/oracle/ace_music/song_case.json \
  --dump /tmp/waveform.bin --latent-dump /tmp/latents.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture
```

`--streaming` switches the reference to the upstream's **streaming recipe**
(the song cut into windows, each denoised on its own), and
`RMI_ACE_PIPELINE_STREAMING=1` switches the engine to the same one:

```bash
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input tools/oracle/ace_music/song_case.json \
  --streaming --dump /tmp/waveform.bin --latent-dump /tmp/latents.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
RMI_ACE_PIPELINE_STREAMING=1 \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture
```

`RMI_ACE_PIPELINE_LATENTS_ONLY=1` asks the engine for the **latents** alone.
The upstream's DiT and its decoder are separate workers, so the engine has
the same split (`denoise_streaming` does both, `denoise_streaming_latents`
does the DiT half). The latents are what the streaming recipe decides, and
they are cheap next to the audio: the decoder's eight frames take 5.7 s on
four threads (181 s before the plane-wise kernels):

```bash
RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_PIPELINE_INPUT=tools/oracle/ace_music/song_case_stream.json \
RMI_ACE_PIPELINE_DUMP=/tmp/engine_waveform.bin RMI_ACE_PIPELINE_LATENT_DUMP=/tmp/engine_latents.bin \
RMI_ACE_PIPELINE_STREAMING=1 RMI_ACE_PIPELINE_LATENTS_ONLY=1 \
  cargo test --profile release-fast --lib ace_music::pipeline_tests -- --ignored --nocapture
```

[reference_conditions.py](reference_conditions.py) transcribes the upstream's
`acemusic/lm/conditions.py` -- the two texts the diffusion transformer reads
-- and writes them for every case of
[condition_cases.json](condition_cases.json):

```bash
python tools/oracle/ace_music/reference_conditions.py \
  --cases tools/oracle/ace_music/condition_cases.json --dump /tmp/conditions.bin

RMI_ACE_CONDITION_CASES=tools/oracle/ace_music/condition_cases.json \
RMI_ACE_CONDITION_DUMP=/tmp/conditions.bin \
  cargo test --profile release-fast --lib ace_music::conditions_tests -- --ignored --nocapture
```

## The language rule

The upstream's `acemusic/lm/conditions.py` decides the DiT's language line
with three rules: an instrumental is `zxx`; otherwise the plan's first
language code wins; otherwise the lyrics' own language is classified by
`py3langid`, restricted to the upstream's `TRAINING_LANGUAGES`.

[reference_language.py](reference_language.py) transcribes that rule
**including** the `py3langid` fallback (the real package, `py3langid==0.4.0`)
and writes what every case of [language_cases.json](language_cases.json)
produces — a language code, or the exception the upstream's own rule raises:

```bash
python tools/oracle/ace_music/reference_language.py \
  --cases tools/oracle/ace_music/language_cases.json --dump /tmp/languages.txt

RMI_ACE_LANGUAGE_CASES=tools/oracle/ace_music/language_cases.json \
RMI_ACE_LANGUAGE_DUMP=/tmp/languages.txt \
  cargo test --profile release-fast --lib ace_music::language_tests -- --ignored --nocapture
```

**The third rule raises in the pinned release.** `py3langid`'s model has no
`nb` class (it has `no` and `nn`), and `set_languages` refuses a code the
model does not know:

```text
ValueError: Unknown language code(s): {'nb'}
```

So a song whose plan carries no language fails on the upstream too, with an
unhandled `ValueError` instead of a language. The engine refuses the same
way and says why: the language has to be given explicitly (`--language` on
the CLI, `"vocal_language"` in the HTTP request). The engine does **not**
guess a language the upstream would not have produced.

`py3langid` is a dependency of the reference only; it lives in the
repository's `models/.venv`:

```bash
models/.venv/Scripts/python.exe -m pip install py3langid==0.4.0
```

## The streaming timeline

[timeline_crosscheck.py](timeline_crosscheck.py) is the timeline's own gate.
It writes a second, independent transcription of the upstream's
`acemusic/timeline.py` in numpy and drives it and the engine's
`src/models/ace_music/timeline.rs` with the same windows and the same audio.
It needs no model and no torch -- only numpy -- and it runs in a second:

```bash
python tools/oracle/ace_music/timeline_crosscheck.py
```

The two sides agree **bit for bit** (0.0, not "small") over twelve song
lengths, including the ones with several windows and the fixed-window
variant. The cross-fade's weights are part of that: the upstream's fade is
`np.linspace(0, 1, samples, dtype=np.float32)`, which numpy computes in
float64 and casts, while the engine's arithmetic is float32 throughout.

## The draft model

The package's fifth component is a DSpark draft. The upstream does not load
it as it ships: `acemusic/backend/pytorch/lm_reduce_drafter.py` reduces it
first — the head and the Markov projection keep the rows from the text limit
(248044) up, the draft's own embedding is dropped because vLLM shares the
target's, and a `d2t` table maps a draft row to a token id.

[drafter_reduce.py](drafter_reduce.py) transcribes that script and writes
the reduced draft out; the engine reduces the *converted* package at load
time and writes the same bytes:

```bash
python tools/oracle/ace_music/drafter_reduce.py \
  --checkpoint models/ACE-Music-V1-Flash --quant bf16 --dump /tmp/drafter_ref.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_DRAFTER_DUMP=/tmp/drafter_engine.bin \
  cargo test --profile release-fast --lib ace_music::drafter_tests -- --ignored --nocapture

cmp /tmp/drafter_ref.bin /tmp/drafter_engine.bin
```

The two files are **identical**, in BF16 and in Q8_0. The draft's taps are
the loop's logical visits (`[1, 6, 23, 26, 29]` for depth 2), and the
engine's own loader presents the package's draft as a DFlash sidecar, so the
shared DSpark machinery is reused unchanged.

## The capture

The draft reads the target's hidden state at a few logical visits of the
loop. The engine captures them at the top of the visit — the layer's input,
before the core block's injection — and the reference captures the same
states at the same logical layers:

```bash
python tools/oracle/ace_music/reference_lm.py \
  --checkpoint models/ACE-Music-V1-Flash --max-tokens 4 --dtype float32 \
  --dump-taps /tmp/taps_ref.bin

RMI_ACE_MUSIC_MODEL=<package>.gguf RMI_ACE_TAPS_DUMP=/tmp/taps_engine.bin \
  cargo test --profile release-fast --lib ace_music::capture_tests -- --ignored --nocapture

python tools/oracle/ace_music/compare_capture.py \
  --reference /tmp/taps_ref.bin --engine /tmp/taps_engine.bin
```

The worst relative difference is **3.4 × 10⁻⁷** over four steps and five
taps. That gate is what says the engine's *visit* `i` is the reference's
*logical layer* `i` — the taps have to point at the same places the
upstream's draft would read.

## The speculative music stage

The DSpark draft proposes tokens and the target verifies them in one
forward pass. The engine's implementation is in
`src/models/ace_music/speculative.rs`:

```bash
RMI_ACE_MUSIC_MODEL=<package>.gguf   cargo test --profile release-fast --lib ace_music::pipeline_tests::the_speculative -- --ignored --nocapture
```

The gate compares the music stage's tokens with the plain run's: under the
greedy acceptance they are **identical**, token for token.

The draft is **off by default** (`--song-drafter`, or `"drafter": true` on
the HTTP route). The measurement says why: the same 50 music tokens take
**70.1 s** with the draft and **40.8 s** without it. A speculative round
runs the target over the whole draft block, and the CPU gains nothing from
the wider batch — the win of speculative decoding is the device's batching,
and ACE-Music's language model has no device path yet.

The stage runs with the **rejection sampling** at the default temperature
and with the greedy acceptance at temperature 0. The rejection sampling is
vLLM's form: the draft's proposal is a draw from its own distribution
`q`, it is accepted with the probability `min(1, p(x) / q(x))`, and a
rejected proposal is replaced by a draw from `norm((p - q)+)`. The result
is a draw from the target's distribution `p` — the unit test in
`src/models/ace_music/speculative.rs` measures exactly that.

## The song route

The CLI renders a song with `--song`:

```bash
./target/release-fast/rust-model-inference.exe --song \
  --model <package>.gguf --caption "a warm acoustic guitar" \
  --lyrics "[Instrumental]" --duration 2 --out song.wav --seed 42 --threads 8
```

The song is rendered **window by window** — the upstream's streaming recipe,
its default. `--no-streaming` asks for the whole-song recipe instead (one
diffusion pass over every frame, one decode).

The server serves the same route at `POST /v1/audio/song`:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/audio/song \
  -H 'Content-Type: application/json' \
  -d '{"caption":"a warm acoustic guitar","lyrics":"[Instrumental]","duration_seconds":2,"seed":42}' \
  -o song.wav
```

The request's `"streaming": false` asks for the whole-song recipe there too.

## Status

The contract, the converter, the looped language model and the stage
vocabulary are in place; the language model matches the reference on all
sixteen steps, and both front-ends reproduce the reference's prompt and its
greedy output in BF16 and in Q8_0. The **diffusion transformer is in place
too**: its text towers agree with the reference to 7.8 × 10⁻⁵, its main
tower to 8.6 × 10⁻⁶ and its flow velocity to 1.2 × 10⁻⁴, while the seeded
noise and the samplers are bit for bit. The **spectrogram decoder** agrees
to 2.8 × 10⁻⁶ on the waveform (eight frames) and to 3.8 × 10⁻⁶ on two
frames. The **pipeline** that joins the stages is in place as well: the
conditions are the upstream's texts (byte for byte), and the whole chain
agrees with the upstream to 1.4 × 10⁻⁴ on the latents and 1.0 × 10⁻⁴ on the
waveform. The **streaming recipe** — the upstream's default — is in place
too: the waveform agrees to 5.9 × 10⁻⁵, the two-window case's latents to
8.0 × 10⁻⁵, and the timeline's own arithmetic (the window schedule, the
cross-fade, the published boundary) agrees with the upstream **bit for bit**.
See [validation.md](validation.md) for the gates — what is still missing is
the drafter.
