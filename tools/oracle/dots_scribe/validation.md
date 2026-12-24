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
| the engine's own tests | `cargo test --profile release-fast --lib dots_scribe` | 11/11 |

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
| the **audio embeddings** | 94 x 2048 on both sides; the mean per-row cosine is **0.998** and the best alignment is at shift 0 (no time shift) |
| the **words** | the reference's first five segments' texts, joined, are **exactly** the engine's two segments' texts, joined: *"Good morning. This is the first speaker in the meeting."* + *"Yes, I can hear you clearly. Let us begin the discussion."* |

### What does not agree

| | reference | engine |
| --- | --- | --- |
| the segments | 5 useful ones, then the answer **repeats** until the token budget runs out (32 segments in total) | 2 |
| the timestamps | 0.05-1.77 / 2.49-3.77 / 4.49-5.77 / 6.05-7.65 / 8.65-9.65 -- they drift past the end of the recording (7.17 s) | 0.00-3.12 and 3.52-7.14 -- **exactly** the two clips |
| the speaker labels | `speaker_1`, `speaker_2` | `speaker_0`, `speaker_1` |
| `strict_json_ok` | false (the answer was truncated) | true |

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

## The coverage matrix

| format | CPU | Auto | Vulkan | CLI | HTTP | JEV |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 (the checkpoint's own) | ✓ | ✓ (same as CPU) | — (the Qwen3-ASR family has no device path) | ✓ | ✓ | — (not a scoring model) |
| Q8_0 | not run | | | | | |
| Q4_K_M | not run (the converter has no k-quants) | | | | | |

* **CLI** -- `--model ... --mmproj ... --audio meeting.wav`: the JSON object
  on stdout, 2 segments, 2 speakers, `strict_json_ok = true`, 22.9 s on
  eight threads (the audio tower 1.8 s, the rest the text tower).
* **HTTP** -- `POST /v1/audio/transcriptions` with the same file: the same
  JSON object, byte identical to the CLI's.
* **Auto** -- the same as CPU: the model has no device path, so the
  dispatcher leaves the whole route on the host.

## What was **not** measured

* **The XGrammar JSON constraint** -- not part of this environment, and the
  engine has no grammar-constrained sampler at all.
* **Q8_0 and Q4_K_M** -- the converter can write Q8_0 (`--quant q8_0`), but
  no quality run was made.
* **Long recordings** -- the recording is 7.17 s.  The upstream's context
  is 81 920 tokens and its output budget 22 000; the engine's CLI needs
  an explicit `--max-tokens` for a long meeting.
* **Chinese** -- the recording is English (the PiVo voices).  The prompts
  are Chinese, and the upstream's own card quotes Chinese and English
  meetings; the engine's prompt handling is byte-identical either way, but
  a Chinese recording was not run.
* **The device** -- the audio tower and the text tower are CPU only, as
  they are for the 0.6B member of the family.
* **A token-level comparison** -- the reference's rotary embedding cannot be
  reproduced in this environment (see above), so the two sides' logits
  cannot be compared token by token.
