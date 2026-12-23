# Breeze TTS 2

Convert the complete original checkpoint, preserving BF16/F32 bytes and tensor names:

```sh
MODEL_DIR=/path/to/Breeze-TTS-2
uv run --with numpy python tools/converter/breeze/convert_breeze_plain.py "$MODEL_DIR"
uv run --with numpy python tools/converter/breeze/test_convert_breeze_plain.py
cargo build --release --bin rust-model-inference
BIN=target/release/rust-model-inference
MODEL="$MODEL_DIR/breeze-tts-2-BF16.gguf"
CODEC="$MODEL_DIR/breeze-tts-2-mmproj-F32.gguf"
```

Plain text, instruction, and reference voice modes (choose new output paths):

```sh
"$BIN" --tts --model "$MODEL" --mmproj "$CODEC" --prompt '你好。' --out plain.wav --seed 42
"$BIN" --tts --model "$MODEL" --mmproj "$CODEC" --prompt '你好。' --instruction '温柔地说。' --cfg-scale 3 --out instruction.wav --seed 42
"$BIN" --tts --model "$MODEL" --mmproj "$CODEC" --prompt '再见。' --ref-audio plain.wav --ref-text '你好。' --out clone.wav --seed 42
```

Reference input is PCM16 WAV, mixed to mono and resampled to 24 kHz. Sampling defaults are `--temperature 0.9 --top-k 50 --top-p 1 --seed 42`; `--temperature 0` selects greedy decoding. Repetition penalty is 1.0. A fixed seed reproduces the Rust sampler. CFG defaults to 3 for a nonempty instruction and 1 otherwise.

Compare exact F32 checkpoint bits between native revisions when debugging a calculation change:

```sh
TRACE_DIR=$(mktemp -d)
cargo build --release --features parity-trace --bin rust-model-inference
RMI_PARITY_TRACE="$TRACE_DIR/candidate.jsonl" "$BIN" --tts --model "$MODEL" --mmproj "$CODEC" --prompt '你好。' --temperature 0 --max-tokens 2 --threads 4 --out "$TRACE_DIR/candidate.wav"
python3 tools/oracle/breeze/compare_breeze_trace.py /path/to/reference.jsonl "$TRACE_DIR/candidate.jsonl"
```

The comparator fails at the first differing F32 bit pattern. Trace a failure through tensor layout, masks, normalization, and matrix dimensions. Use 24 kHz mono reference WAVs when checking the codec.

## Read a quantisation tier back with ASR

Frame counts and RMS cannot rank Breeze quantisation tiers: the model answers
quantisation noise with a *different* utterance, so those numbers are a chaotic
read (COMPLETED_NOTES 4.50). `asr_tier_check.py` asks a reproducible question
instead -- what did the model actually say -- and reports two machine-checkable
numbers per tier:

- **CER** against the reference text (content fidelity);
- **gap**, the longest silence between two consecutive recognised words (a TTS
  run-on defect surfaces here: the tail of the sentence arrives seconds after
  its head).

```sh
uv run --with numpy --with scipy python tools/oracle/breeze/asr_tier_check.py \
    --dir out/breeze --reference '你好。' \
    --engine target/release-fast/rust-model-inference \
    --asr-model models/cohere-transcribe-2.0-bf16.gguf \
    --json /tmp/tiers.json --max-cer 0.5 --max-gap 1.0
```

The ASR is Cohere Transcribe 2 (16 kHz mono PCM16); Breeze speaks at 24 kHz, so
the tool resamples first. Three traps the tool closes:

1. **24 kHz -> 16 kHz is a factor of 1.5** (up 2 / down 3). Decimating by 3 and
   labelling the result 16 kHz plays the audio twice as fast -- the pitch
   doubles and the recogniser returns *nothing at all*. Use `resample_poly`.
2. **Keep the recogniser unquantised** (BF16). The repository also ships
   `cohere-transcribe-2.0-{q4_1,q5_k,q6_k}.gguf`; a quantised recogniser would
   measure its own noise instead of the tier's.
3. **One short prompt makes CER coarse.** A two-character reference turns a
   single substitution into CER 0.5; the protocol needs several prompts before
   CER says anything finer (see TODO-136).

Measured on the seven Breeze tiers (prompt "你好。", seed 42): every tier
transcribes to "你好" with CER 0, while the readouts still separate them --
Q6_K shows a 2.88 s gap between the two words (its run-on tail) and QK_MIXED
spans 1.68 s of continuous speech against BF16's 0.46 s.
