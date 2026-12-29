# dots.scribe-mini — the validation record

What was measured, how, and what was **not** measured.  The procedure is in
[`README.md`](README.md).

## The checkpoint

| | |
| --- | --- |
| model | `dots-studio/dots.scribe-mini` (ModelScope) / `dots-studio/dots.scribe-mini` (Hugging Face) |
| architecture | `Qwen3ASRForConditionalGeneration` -- a `Qwen/Qwen3-ASR-1.7B` fine-tune |
| parameters | 2.349 B (with the audio tower) |
| weights | BF16, 4 698 521 568 B, Apache-2.0 |
| upstream code | `studio-dots-ai/dots.scribe` @ `14662d7b29cb054a21ddf4670c5f8f367acf6ec6` |
| upstream GGUF | **none** -- the model card says so explicitly |
| tokenizer | the Qwen3 BPE, 151 643 base tokens + 62 added ones |

## The two GGUFs this repository produces

| file | architecture | size | contents |
| --- | --- | --- | --- |
| `dots.scribe-mini-BF16.gguf` | `qwen3vl` | 4 069 676 032 B | the text tower: 28 layers, 2048 wide, 16/8 heads, ffn 6144, head dim 128, M-RoPE sections `[24, 20, 20, 0]`, rope base 1e6, context 81 920 |
| `dots.scribe-mini-mmproj-BF16.gguf` | `clip` / `qwen3a` | 641 774 048 B | the audio tower: 24 layers, 1024 wide, 16 heads, ffn 4096, conv width 480, projection 2048, the sinusoid position table (float32) |

Both are **BF16**, i.e. the checkpoint's own numbers: the audio tower's
weights are BF16 (exactly the checkpoint's), the convolutions are float16
(a BF16 -> F16 conversion is exact -- float16 has the wider exponent range
and the narrower mantissa), and the norms, the biases and the position
table are float32.

`--quant q8_0` writes a second pair, `dots.scribe-mini-Q8_0.gguf`
(2 165 036 032 B, 53% of the BF16 one) and `dots.scribe-mini-mmproj-Q8_0.gguf`
(355 709 376 B, 55%).  There the linears are Q8_0; the convolutions stay
float16 and the norms, the biases and the position table stay float32.

## The conversion

`tools/converter/dots_scribe/convert_dots_scribe.py` reads the checkpoint's
`model.safetensors` directly (no torch) and writes the two GGUFs.

| check | result |
| --- | --- |
| the tensor inventory | 708 tensors in the checkpoint, 708 mapped |
| the text tower's tensors | 329 in the GGUF (28 x 11 + `token_embd` + `output` + `output_norm`) |
| the audio tower's tensors | 398 in the GGUF (24 x 16 + 14) |
| the metadata types | llama.cpp's types (`UINT32`, `FLOAT32`, `BOOL`, `STRING`, arrays) -- not the writer's default `UINT64`/`FLOAT64`, which the engine's reader rejects |
| the position table | the upstream's own sinusoid formula, in float32; the 0.6B package's table (llama.cpp's, float16-rounded) differs from it by at most **1.22e-4** |
| the converter's own tests | 8/8 (`tools/converter/dots_scribe/test_convert_dots_scribe.py`) |

## The protocol

| piece | where | how it was checked |
| --- | --- | --- |
| the Chinese prompts | `src/models/dots_scribe/prompt.rs` | byte for byte from the upstream's `prompts/*.txt` at `14662d7b` |
| the TM2S markers | `src/models/dots_scribe/prompt.rs::audio_span` | the upstream's own arithmetic, recomputed in Python for `frames = 1..200000`: **0 differences**; the slot counts and the marker offsets are pinned in the unit tests |
| the answer's schema | `src/models/dots_scribe/schema.rs` | the upstream's `parse_scribe_json` rule for rule; the repair cases and the rounding are pinned in the unit tests |
| the anti-repetition guard | `src/models/dots_scribe/guard.rs` | the upstream's `TextGuard`, rule for rule -- the section "The anti-repetition guard" below |
| the engine's own tests | `cargo test --profile release-fast --lib dots_scribe` | 26/26 (13 of them the guard's, below) |

## The end-to-end comparison

The recording: two PiVo clips (the voices `Pi` and `Vo`), a 400 ms gap,
7.17 s in total -- `tools/oracle/dots_scribe/make_meeting.py`.  The truth:
the first clip runs 0.00-3.11 s, the second 3.51-7.17 s.

| side | what it is |
| --- | --- |
| the reference | the upstream's protocol on Transformers 5.22 (`Qwen3ASRForConditionalGeneration`), float32, greedy, the checkpoint's tensors renamed into the Transformers 5 layout (`tools/oracle/dots_scribe/reference_mini.py`) |
| the engine | this repository's CLI, the two GGUFs above, greedy |

### What agrees

| check | result |
| --- | --- |
| the **prompt's token ids** | **675 vs 675, byte identical** (`RMI_DOTS_SCRIBE_PROMPT_DUMP` on both sides) -- the prompts, the TM2S markers and the tokenization are the same |
| the **audio slots** | 94 on both sides (`slots = 13 * 7 + (17 + 7) // 8`) |
| the **audio embeddings** | 94 x 2048 on both sides; the mean per-row cosine is **1.0** (the smallest is 0.9999993) and the best alignment is at shift 0 (no time shift); the relative L2 is **2.7e-4** |
| the **words** | the reference's first five segments' texts, joined, are **exactly** the engine's two segments' texts, joined: *"Good morning. This is the first speaker in the meeting."* + *"Yes, I can hear you clearly. Let us begin the discussion."* |

### What does not agree

| | reference | engine |
| --- | --- | --- |
| the segments | 5 useful ones, then the answer **repeats** until the token budget runs out (32 segments in total) | 2 |
| the timestamps | 0.05-1.77 / 2.49-3.77 / 4.49-5.77 / 6.05-7.65 / 8.65-9.65 -- they drift past the end of the recording (7.17 s) | 0.00-3.12 and 3.52-7.14 -- **exactly** the two clips |
| the speaker labels | `speaker_1`, `speaker_2` | `speaker_0`, `speaker_1` |
| `strict_json_ok` | false (the answer was truncated) | true |

### The audio tower against the upstream

The reference can dump the upstream's own audio embeddings
(`RMI_DOTS_SCRIBE_AUDIO_DUMP`), and the engine can dump its own
(`RMI_DOTS_SCRIBE_AUDIO_DUMP` in the dots.scribe runtime).  Point by point
on the same recording:

| | before | after |
| --- | --- | --- |
| the relative L2 of the embeddings | 6.6e-2 | **2.7e-4** |
| the largest absolute difference | 2.5e-2 | **1.0e-4** |
| the mean per-row cosine | 0.998 | **1.0** |

The "after" column is the audio tower keeping only the **valid**
post-convolution positions -- the upstream drops the padded ones from the
sequence before the Transformer runs -- and the front end padding the tail
with silence instead of reflecting it (docs/develop/COMPLETED_NOTES.md §2.8).

### Why the reference degenerates

Two reasons, both measured rather than assumed:

1. **The reference cannot reproduce the checkpoint's rotary embedding.**
   The checkpoint's text configuration asks for the **interleaved** M-RoPE
   (`rope_parameters.interleaved = true`, `mrope_interleaved = true`), and
   the engine's trunk implements it (`src/ops/rope/mrope.rs::rope_mrope_interleaved`,
   used at `src/models/qwen3/trunk/forward.rs:561`).  **Transformers 5.22
   does not**: its `modeling_rope_utils.py` knows `mrope_section` and
   nothing else -- `mrope_interleaved` appears only in the configuration
   classes' "ignore at rope validation" lists, i.e. it is *not* honoured.
   The upstream's own package (`qwen-asr` 0.0.6) does implement it, but it
   pins `transformers` 4.57 and its `check_model_inputs` decorator does
   not exist in 5.22, so it cannot run in this environment.
   ⇒ The reference's positions are wrong, so it reads the TM2S markers
   with the wrong time base -- which is exactly what the drifting
   timestamps show.
2. **The upstream's decoding guards are off.**  The upstream constrains the
   decoding with an XGrammar JSON grammar (not installed here) and damps
   repetitions with `TextGuard`.  The reference was run with `TextGuard`
   **on** (the upstream's own code, copied into the script) and it did not
   help: the repetition is *across* segments with *different* timestamps,
   and the guard only catches a repeated suffix inside one `text` value or
   a third segment that is identical **including its timestamps**.

⇒ The comparison is therefore a **text-level** one: the words agree ✓, the
segmentation and the timestamps do not ✗, and the reason is a limitation of
the reference harness (and of the upstream's own transformers path, which
needs its guards), not a defect of the engine -- the engine's timestamps
land exactly on the two clips.

## The anti-repetition guard

The upstream's `TextGuard` (`dots_scribe/mini_decoding.py`) is ported
(`src/models/dots_scribe/guard.rs`) and runs by default on this route;
`--no-text-guard` turns it off.  It is a logits processor on the greedy
decode: inside a `text` value it damps the next token of a repeating
suffix, and it damps the continuation of a third identical segment.  What
was checked, and against what:

| what | how | result |
| --- | --- | --- |
| `loop_penalties`, rule for rule | 13 input lists; the expected maps are the upstream's own function's | equal, 13/13 |
| the state machine (`text_start`, `starts`, `escaped`, the penalties) | the upstream's state after each of 22 tokens of one answer, pinned | equal at every step |
| the rules' boundaries, by hand | 12 / 23 / 24 / 40 copies of one token; an alternating value; a third identical segment 9, 10 and 11 tokens in, and one that has grown as long as the second; patterns of 15, 16 and 17 tokens; 0-40 tokens before the pattern | the upstream's number in every case |
| **400 random answers** | `tools/oracle/dots_scribe/guard_cases.py` draws them with a fixed seed from a 13-token vocabulary and a loose JSON shape and runs the **upstream's own** `TextGuard` at every step; the file is `guard_cases.txt` -- 35 629 tokens, 7 693 penalties (5 114 repeating patterns, of which 262 need the 14-16-token ones; 648 stuck tokens; 1 931 third segments) | the port's penalties equal the upstream's after **every** token of **every** case |
| can the tests fail? | a **mutation check**: 19 deliberate breakages of the port (thresholds, penalties, window sizes, escaping, the segment rule's bounds, the first-step skip), each run against the tests | 17 caught; the 2 survivors are equivalent mutants -- a change with no observable behaviour |

Then with the model (CPU, BF16, `--threads 8`, one binary, the guard on
and off):

| recording | guard off | guard on |
| --- | --- | --- |
| `speaker_a.wav`, `speaker_b.wav`, `meeting.wav` | the answers above | **byte identical**, 0 firings |
| a 60 s meeting (the two clips ten times over) -- 10 segments, 2 speakers | a valid answer | **byte identical**, 0 firings |
| 30 s of silence, 10 s and 30 s of white noise, a 30 s chirp, 40 s of a synthesized melody | one segment, "嗯。" | **byte identical**, 0 firings |
| **40 x "buffalo"** (PiVo TTS, 19.96 s), `--max-tokens 3000` | **the decode does not stop**: the budget runs out after **553.5 s** and the answer never closes -- `{"speaker_count":0,"segments":[]}`, `strict_json_ok = false` | **47.5 s**, one well-formed answer (one segment, 0.00-19.93 s, `strict_json_ok = true`); 16 firings, 6 of which changed the greedy pick |

The same binary on the device (`--compute vulkan`, RTX 3060 Ti,
`--max-tokens 3000`): `meeting.wav` and the stuttering recording give
**byte-identical** answers and byte-identical guard logs (0 and 16
firings) -- the guard acts on the logits the sampler sees, and the
device's logits are the host's.

The stuttering row is the guard's purpose and its price at once.  The recording
really says "buffalo" forty times; the answer keeps 25 of them, because
where the pattern repeats the guard damps the next repetition and the
decoder moves on.  That is the upstream's trade-off, made the same way.

`RMI_DOTS_SCRIBE_GUARD_LOG=<file>` writes one line per firing: the step,
the greedy pick without the guard, the pick with it, the token damped, the
penalty, the token's text.

**Not measured**: a recording that makes the engine loop the *segment* way
(none of the inputs above did -- only the text-value rule fired), speech
that repeats in Chinese, and the stuttering recording without the guard
on the device (9 minutes on the host; the point is the runaway, not where
it runs).

## The JSON grammar constraint

The upstream compiles the answer's schema into an XGrammar grammar and masks
the logits with it (`mini_decoding.py`).  The engine's side is a **byte-level
DFA** over the same schema (`src/models/dots_scribe/grammar.rs`), on by
default; `--no-json-grammar` turns it off.

The upstream pins `xgrammar==0.1.33`, which has a Windows wheel, so it can be
installed into `models/.venv` (`tools/oracle/dots_scribe/requirements.txt`) and
used as the **oracle**: the expectations below are XGrammar's own answers, not
a second implementation.

| what | how | result |
| --- | --- | --- |
| the schema's semantics | `tools/oracle/dots_scribe/grammar_cases.py` asks XGrammar, with the upstream's schema and the dots.scribe tokenizer, what it accepts: 521 whole strings (the hand-written ones plus mutants), each split at the byte where it leaves the language | the engine's `alive_prefix` and `accepts` agree **byte for byte** on all 521 (362 of them leave the language) |
| the bytes no real vocabulary holds | 193 **synthetic** tokens: half a character, an overlong encoding, a NUL inside a token, every byte after a backslash | XGrammar's answer for each is in the fixture (`T`/`E` lines) and the engine's DFA agrees on all 193 |
| the mask, step by step | 125 random walks through the grammar, 7 859 steps; at each step the fixture holds the number of allowed tokens and the SHA-256 of the packed bitmask | the engine's mask is **bit-identical** to XGrammar's at every step of every walk |
| can the tests fail? | a **mutation check**: 19 deliberate breakages of the port (the count's number rule, the number's leading zero, the speaker's pattern, the key order, the control bytes, the quote, the backslash, the lead and continuation byte ranges, the escape set, the hex digits, the NUL cut, the empty token, the stop tokens, the padded rows) | 18 caught by the unit tests; the 19th (the tokenizer's padded rows) is caught by the walk replay above |
| the cost | the mask is built once per state: 1.6 ms for a state over the whole vocabulary, 0.015 ms for a cached one; the automaton and every token's bytes: 39 ms, once per transcription | the same recording takes **41 s with the grammar and 41 s without** |
| the answers | the three recordings, the 60 s meeting, the noise and the silence | **byte-identical** with and without the grammar, and the grammar never fired once (the model's answers were already valid JSON) |

The semantics, as measured:

* one compact object, its keys in the schema's order, no other keys, no
  whitespace anywhere;
* `speaker_count` is `0` or `-?[1-9][0-9]*` -- `-0` and a leading zero are
  refused;
* `start_s` and `end_s` are JSON numbers (`-0`, `0.5`, `1e5`, `1E+05` are
  allowed; `00`, `+1`, `1.`, `.5` are not);
* `speaker` is `speaker_` plus one or two digits, no leading zero
  (`speaker_0` and `speaker_55` are allowed, `speaker_00` and `speaker_100`
  are not);
* `text` is a JSON string, **by bytes**: ASCII from a space to DEL (except
  `"` and `\`), a character in the UTF-8 *shape* (a lead byte `C0`..`F7` and
  one to three continuation bytes `80`..`BF` -- XGrammar does not refuse an
  overlong encoding or a surrogate), or an escape (`" \ / b f n r t`, and `u`
  with four hex digits).  `F8`..`FF` are refused;
* a token whose text holds a NUL is **cut there**, the way XGrammar cuts it;
* the two stop tokens are allowed once the answer is complete -- and then they
  are the only tokens that are.

**Not measured**: a recording whose answer the grammar would have to change --
on every recording here the model's greedy pick was already valid JSON, so the
mask never fired.  Whether the grammar helps on an input where the model
*would* leave the schema is not measured.

## The coverage matrix

| format | CPU | Auto | Vulkan | CLI | HTTP | JEV |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 (the checkpoint's own) | ✓ | ✓ (the device when its arena holds the KV cache, otherwise the host -- the answer is the same either way) | ✓ (the **text tower** on the device, the **audio tower** on the host; the output budget has to fit the card's arena) | ✓ | ✓ | — (not a scoring model) |
| Q8_0 | ✓ (byte identical to BF16 on the three recordings) | not run | ✓ (both towers on the device, byte identical to the host) | ✓ | not run | — |
| Q4_K_M | not run (the converter has no k-quants) | | | | | |

* **CLI** -- `--model ... --mmproj ... --audio meeting.wav`: the JSON object
  on stdout, 2 segments, 2 speakers, `strict_json_ok = true`, 22.9 s on
  eight threads (the audio tower 1.8 s, the rest the text tower).
* **HTTP** -- `POST /v1/audio/transcriptions` with the same file: the same
  JSON object, byte identical to the CLI's.
* **Auto** -- the text tower goes to the device when the card's arena holds
  the KV cache; with the default output budget the session does not fit, the
  dispatcher says so ("[GPU] Qwen3 Vulkan session unavailable: ... Falling
  back to CPU.") and leaves the route on the host.  The answer is **byte
  identical** either way: the device's F32 attention reduces in the CPU's
  order, so the device's logits are the CPU's bit for bit.

## The device

The card: **NVIDIA GeForce RTX 3060 Ti**.  Its `maxStorageBufferRange` is
**4 294 967 295** (4 GiB − 1, the driver's value for this device).

### The audio tower

The tower's **Transformer and projector** run on the device
(`src/models/qwen3/asr/device.rs`); its convolution stack stays on the
host.  Measured over the 104-token window:

| | CPU | device |
| --- | --- | --- |
| the convolution stack | 0.49 s | 0.49 s (the host) |
| the Transformer and the projector | **3.86 s** | **0.31 s** (12x) |
| the audio embeddings' relative L2 against the host's | -- | **7.8e-7** (the largest absolute difference is 7.8e-8) |
| the answer | -- | **byte identical** |

Three of the tower's operators are **transcriptions of the host's
arithmetic**:

| operator | the device's | what it reproduces |
| --- | --- | --- |
| LayerNorm | `layer_norm_exact.comp` | the f64 accumulation, the CPU's group order and `1.0 / sqrt(variance + eps)` instead of the fast shader's f32 tree and `inversesqrt` (which agree with the host to about 1e-6) |
| GELU | `bias_gelu_exact.comp` | the host's `gelu_erf_exact` -- a 23-term Chebyshev polynomial for `erf` in f64 (whose f32 rounding is the correctly rounded value) |
| attention | `attention_exact.comp` (+ `exp_exact.glsl`) | the host's **materialized** attention: the score dot, the softmax and the value dot, all in the one reduction order every architecture computes |

The transcriptions need `shaderFloat64`.  A device without it keeps the fast
shaders, which the float weights still pass the gate with; the **Q8_0** tower
stays on the host there, because the int8 bytes are the attention's softmax to
decide and the online softmax is enough to flip one.

For the GELU and for the attention's exponential the **host** moved first:
libc's `erff` and libc's `expf` are both **platform dependent** (on this
Windows host the UCRT and the Linux glibc differ by 1 to 4 ULP on 60% of
the `erf` inputs), so a transcription of either would have needed one
shader per platform.  The host now uses `gelu_erf_exact` and `exp_exact`,
both computed in f64 and rounded once, and the shaders transcribe those.
The two sides are therefore bit for bit equal on **every** platform, and the
host is no longer platform dependent either.

The host's own numbers moved with those changes, so the transcripts were
re-measured: three recordings (synthesized with the repository's PiVo TTS)
transcribe **byte identically** before and after, on this checkpoint and on
the 0.6B Q8_0 one.

The two sides are still not bit for bit equal on this checkpoint, but the
difference is now the **weights'** own reduction order: an F16/BF16 product
is not exact in f32, so the order of the accumulation shows.  The relative
L2 of the embeddings is 7.8e-7 and the answer is byte identical.  The gate
is in `src/models/qwen3/asr/device_tests.rs` (relative L2 <= 1e-5), and it
runs against this checkpoint with `RMI_QWEN3A_MMPROJ` set.

Six shaders are new for this path (`shaders/glsl/`): `layer_norm_exact.comp`
(the host's LayerNorm, transcribed), `layer_norm.comp` (the fast LayerNorm
for devices without `shaderFloat64`), `add_bias.comp` (the bias of a
projection, which the projection kernels do not carry), `bias_gelu_exact.comp`
(the host's GELU, transcribed), `attention_exact.comp` with `exp_exact.glsl`
(the host's attention, transcribed), and the repository's `bias_gelu.comp`
(the upstream's `erf` GELU, reused).

The weights go to the device **as they are**: the GGUF stores a projection
row-major `[n_out][n_in]`, and that is the layout the shared matmul kernels
read, so the host does not repack 600 MB.

**The 0.6B member of the family now runs its audio tower on the device
too**: its mmproj is Q8_0.  The Q8_0 activation quantization is chaotically
sensitive -- an int8 byte carries 8 bits, so a value that moves by one ULP
can cross a rounding boundary and flip its byte; one flipped byte moves its
row by about 2e-4 and the next layer amplifies it.  Before the three
transcriptions above, that was enough to move the tower's embeddings by
**3.7%** -- a different model's -- even though the transcript came out the
same.  With them, the two sides quantize their activations to the **same
int8 bytes**, and from there everything is exact: the products of int8 bytes
and their sums are exact in f32, so the device's tiled reduction cannot
show.  The measured relative L2 of the two sides' embeddings is **0** --
bit for bit -- over both the 13-token and the 104-token windows, and the
transcripts are byte identical on the CPU and on the device alike.

### The text tower

The device's resident decoder keeps the **whole KV cache in one arena**, so
the arena grows with the *capacity* -- the prompt plus the output budget,
and the arena has to stay within the card's `maxStorageBufferRange`
(4 294 967 295 B on this one).

**The arena's KV cache is allocated in the KV's own format** (since
2026-12-26; docs/develop/COMPLETED_NOTES.md §3.27).  The CLI's default KV format is F16, and before that
change the arena stored it as F32 regardless -- twice the bytes for nothing,
since the attention rounded the values back to F16 on read.

| `--kv-cache` | the arena's cost per token | the output budget that fits |
| --- | --- | --- |
| `f16` (the default) | **≈ 118 KB** (28 layers x 1024 elements x 2 B x 2, plus the attention scores) | **≈ 35 000 tokens** (the prompt is 675) |
| `f32` | ≈ 233 KB (28 layers x 1024 elements x 4 B x 2) | ≈ 17 600 tokens |

Measured on this card (`--compute vulkan`, the default KV format, the same
recording):

| `--max-tokens` | the device |
| --- | --- |
| 17 800 | ✓ (before the change: ✗, the arena was 4 336 422 400 B) |
| **22 000 (the default)** | **✓ -- the answer is byte identical to the host's** (before: ✗, 4 616 588 800 B at 19 000) |
| 30 000, 33 000, 35 000 | ✓ |
| 35 500 | ✗ `Vulkan arena exceeds max_storage_buffer_range` |

So the default budget fits on this card now, and `--compute vulkan` needs no
`--max-tokens` for it.  Past the limit the route's error names the token
count and the knob (`--max-tokens`) instead of passing the shared layer's
byte message on unchanged
(`src/models/dots_scribe/runtime.rs::explain_decode_error`), and
`--compute auto` falls back to the host and answers the same thing.

The F16 path computes the same numbers as before the change: the cache holds
the host's F16 values, and the attention used to round an F32 cache to F16
on read -- rounding an F16 value to F16 is the identity.  Three recordings
on each package (the 0.6B Q8_0 one and this BF16 one) answer byte
identically on the device and on the host, and this checkpoint's device
answer is byte identical to the one the F32 arena gave.

The **audio tower**'s Transformer and projector run on the device too (the
section above); its convolution stack stays on the host.  The text tower's
device session is the shared `qwen3vl` one, and it is the **same** one the
0.6B member of the family uses.

### The Q8_0 tier

`python -m tools.converter.dots_scribe.convert_dots_scribe models/dots.scribe-mini --quant q8_0`
was run for the first time on 2026-12-26 (the converter had the path, but
no package had been produced).  Measured on the same card, eight threads,
an idle machine, on top of #461 (the device columns need its arena change
for the default output budget):

| | BF16 | Q8_0 |
| --- | --- | --- |
| the text tower / the audio tower | 4 069 676 032 B / 641 774 016 B | **2 165 036 032 B / 355 709 376 B** |
| the answer, host, against BF16's | -- | **byte identical** on the three recordings |
| the answer, device, against its own host's | byte identical | **byte identical** on the three recordings |
| the audio embeddings against BF16's (relative L2 / the mean per-row cosine) | -- | **1.48e-2 / 0.99989** |
| the meeting (7.17 s), host | 25.2 s | **15.8 s** |
| the meeting, device | 26.1 s | 15.0 s |
| `speaker_a` / `speaker_b`, host | 17.9 s / 16.8 s | **10.6 s / 9.6 s** |
| `speaker_a` / `speaker_b`, device | -- | 12.3 s / 11.6 s |

The audio tower's Transformer runs on the device for the Q8_0 mmproj too
(the log says so), and the default output budget fits.

Two things these numbers do and do not say.  The audio embeddings are
**1.5% apart** from the BF16 package's -- that is the quantization itself
(the weights are different numbers), not a device or a tower defect -- and
the text tower still transcribes the same words, speakers and timestamps
on these three recordings.  Q8_0 is **faster** than BF16 on this host
(15.8 s against 25.2 s), and a timing taken while the machine is busy says
the opposite: a first measurement taken during a build read 52.8 s for
Q8_0 against 43.0 s for BF16, and was discarded.

Not measured for this tier: HTTP, `--compute auto`, Chinese, long
recordings, and Q4_K_M (the converter has no k-quants).

## What was **not** measured

* **The XGrammar JSON constraint** -- not part of this environment, and the
  engine has no grammar-constrained sampler at all.
* **Q4_K_M** -- the converter has no k-quants.  (Q8_0 is measured above.)
* **Long recordings** -- the recording is 7.17 s.  The upstream's context
  is 81 920 tokens and its output budget 22 000; a longer meeting needs a
  bigger `--max-tokens`, and on the device that is capped at ≈ 35 000 tokens
  on this card.
* **Chinese** -- the recording is English (the PiVo voices).  The prompts
  are Chinese, and the upstream's own card quotes Chinese and English
  meetings; the engine's prompt handling is byte-identical either way, but
  a Chinese recording was not run.
* **A device without `shaderFloat64`** -- this card has it.  Without it the
  audio tower's exact shaders are not built: the float weights fall back to
  the fast ones and the Q8_0 tower stays on the host.  That branch was not
  run on hardware.
* **A card with a bigger `maxStorageBufferRange`** -- the measurements
  above are this card's; the budget that fits is a property of the card,
  not of the model.
* **A token-level comparison** -- the reference's rotary embedding cannot
  be reproduced in this environment (see above), so the two sides' logits
  cannot be compared token by token.

