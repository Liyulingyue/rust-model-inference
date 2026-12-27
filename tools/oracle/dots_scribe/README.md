# dots.scribe-mini — the oracle

The reference for the engine's `dots.scribe-mini` route: the **upstream's
own** code path, run on the same checkpoint, so that the engine's answer can
be compared against it.

## What the upstream is

`dots-studio/dots.scribe-mini` is a `Qwen/Qwen3-ASR-1.7B` fine-tune for
speaker-attributed transcription.  Its protocol lives in the upstream's
repository (`studio-dots-ai/dots.scribe` @ `14662d7b29cb054a21ddf4670c5f8f367acf6ec6`):

| file | what it holds |
| --- | --- |
| `src/dots_scribe/prompts.py` | the Chinese system and user prompts |
| `src/dots_scribe/time_markers.py` | the TM2S time markers |
| `src/dots_scribe/mini.py` | `audio_span()`, the chat prompt, the greedy run |
| `src/dots_scribe/schema.py` | the answer's schema and its repair rules |
| `src/dots_scribe/mini_decoding.py` | the XGrammar JSON constraint and the anti-repetition guard |

The prompts are copied into this directory verbatim (`system_prompt.txt`,
`user_prompt.txt`) — they are part of the model's contract, and the
upstream keeps them outside the checkpoint.

## The reference run

```sh
# 1. the recording: two clips, a gap, one file
rust-model-inference --tts --model models/PiVo-1.4M/pivo-F32.gguf \
    --prompt "Good morning. This is the first speaker in the meeting." \
    --voice Pi --out target/scribe_audio/speaker_a.wav
rust-model-inference --tts --model models/PiVo-1.4M/pivo-F32.gguf \
    --prompt "Yes, I can hear you clearly. Let us begin the discussion." \
    --voice Vo --out target/scribe_audio/speaker_b.wav
python tools/oracle/dots_scribe/make_meeting.py \
    target/scribe_audio/speaker_a.wav target/scribe_audio/speaker_b.wav \
    --out target/scribe_audio/meeting.wav --gap-ms 400

# 2. the upstream's answer (Transformers, float32, greedy)
python tools/oracle/dots_scribe/reference_mini.py \
    --model models/dots.scribe-mini --audio target/scribe_audio/meeting.wav \
    --dump target/scribe_audio/reference.json

# 3. the engine's answer
target/release-fast/rust-model-inference.exe \
    --model models/dots.scribe-mini/gguf/dots.scribe-mini-BF16.gguf \
    --mmproj models/dots.scribe-mini/gguf/dots.scribe-mini-mmproj-BF16.gguf \
    --audio target/scribe_audio/meeting.wav --threads 8

# 4. the comparison
python tools/oracle/dots_scribe/compare.py \
    --reference target/scribe_audio/reference.json \
    --engine target/scribe_audio/engine.json
```

## The reference's own limitation

The upstream's package (`qwen-asr` 0.0.6) pins `transformers` 4.57 and
cannot run under the Transformers 5 in this environment, so the reference
uses Transformers 5's own `Qwen3ASRForConditionalGeneration` with the
checkpoint's tensors renamed into its layout.

**That class cannot reproduce the checkpoint's rotary embedding**: the
checkpoint asks for the *interleaved* M-RoPE, Transformers 5.22's
`modeling_rope_utils.py` does not implement it (`mrope_interleaved` appears
only in the configuration classes' "ignore at rope validation" lists).  The
reference's positions are therefore wrong, its timestamps drift past the
end of the recording, and its answer degenerates into a repetition.  The
engine's trunk *does* implement it
(`src/ops/rope/mrope.rs::rope_mrope_interleaved`).

⇒ The comparison is a **text-level** one.  The numbers are in
[`validation.md`](validation.md).

## The deliberate difference, and the one that is closed

The upstream constrains the **decoding** in two ways.  The engine has one
of them now:

* **XGrammar.** The upstream compiles its JSON schema into an XGrammar
  grammar and masks the logits with it (`mini_decoding.py`).  XGrammar is
  not part of this repository's environment, and the engine has no
  grammar-constrained sampler at all, so *both* sides of the comparison run
  without it.
* **The anti-repetition guard.** The upstream's `TextGuard` is a logits
  processor that damps a repeating suffix inside a `text` value and the
  continuation of a third identical segment.  It is **ported**
  (`src/models/dots_scribe/guard.rs`, on by default; `--no-text-guard`
  turns it off) and checked against the upstream's own code: `guard_cases.py`
  runs that code over 400 random answers and writes `guard_cases.txt`,
  which the Rust tests replay step by step -- see `validation.md`, "The
  anti-repetition guard".  The comparison below was recorded with *both*
  sides running without it; on that recording the guard does not fire.
* **The JSON grammar.** The upstream's XGrammar grammar masks the logits
  with the answer's schema.  It is **ported** as a byte-level DFA
  (`src/models/dots_scribe/grammar.rs`, on by default; `--no-json-grammar`
  turns it off).  The upstream pins `xgrammar==0.1.33`, which has a Windows
  wheel: install it into `models/.venv` (`requirements.txt` here) and
  `grammar_cases.py` asks *it* what it accepts -- whole strings, the bytes
  no real vocabulary holds, and the mask at every step of 125 random walks.
  The Rust tests replay the answers; see `validation.md`, "The JSON grammar
  constraint".

That is why the comparison is a **text** comparison and not a token
comparison: two greedy decoders that differ only in the prompt's
tokenization can still pick the same tokens, but a single flipped token
early in a JSON answer changes everything after it.

The upstream's own numbers for the model (cpWER 15.01 %, DER 6.17 %) are
the model's, not the engine's; this directory records the engine's
agreement with the upstream *on the same recording*.

## The files

| file | what it is |
| --- | --- |
| `reference_mini.py` | the upstream's protocol on Transformers |
| `make_meeting.py` | the two-speaker fixture builder |
| `compare.py` | the reference/engine comparison |
| `system_prompt.txt`, `user_prompt.txt` | the upstream's prompts, verbatim |
| `guard_cases.py` | draws 400 random answers and runs the upstream's `TextGuard` on them |
| `guard_cases.txt` | what it answered, step by step -- the Rust port's test fixture |
| `grammar_cases.py` | asks the upstream's own XGrammar what its schema accepts, and writes the answers down |
| `grammar_cases.txt` | the same answers -- the Rust port's test fixture |
| `requirements.txt` | the oracle's Python packages (`xgrammar` is the upstream's own) |
| `validation.md` | what was measured, and what was not |
