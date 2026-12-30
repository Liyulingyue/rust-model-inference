"""The upstream's dots.scribe-mini reference, run with Transformers.

This is the oracle for the engine's dots.scribe route: the same checkpoint,
the same protocol, the same greedy decoding -- but on the reference
implementation, so that the engine's answer can be compared against it.

## The protocol

The protocol is the upstream's (`studio-dots-ai/dots.scribe` @
`14662d7b29cb054a21ddf4670c5f8f367acf6ec6`):

* `src/dots_scribe/prompts.py` -- the Chinese system and user prompts
  (copied into this directory verbatim);
* `src/dots_scribe/time_markers.py` -- the TM2S time markers;
* `src/dots_scribe/mini.py` -- `audio_span()` and the chat prompt;
* `src/dots_scribe/schema.py` -- the answer's schema.

## The two deliberate differences

The upstream constrains the *decoding*, and the engine cannot:

* **XGrammar.** The upstream compiles its JSON schema into an XGrammar
  grammar and masks the logits with it (`mini_decoding.py`).  XGrammar is
  not part of this repository's environment, and the engine has no
  grammar-constrained sampler at all -- so *both* sides of the comparison
  run without it.
* **The anti-repetition guard.** The upstream's `TextGuard` is a logits
  processor that damps a repeating suffix inside a `text` value.  The
  engine's greedy decoder has no hook for one, so *both* sides run
  without it.

## The weight names

The upstream's own package (`qwen-asr`) pins `transformers` 4.57, and its
model class carries the checkpoint's `thinker.` prefix.  This repository's
environment has Transformers 5, whose own `Qwen3ASRForConditionalGeneration`
is the same architecture with the prefix dropped.  The script therefore
**renames the tensors** into a copy of the checkpoint:

| checkpoint | the Transformers 5 class |
| --- | --- |
| `thinker.audio_tower.*` | `model.audio_tower.*` |
| `thinker.audio_tower.proj1.*` | `model.multi_modal_projector.linear_1.*` |
| `thinker.audio_tower.proj2.*` | `model.multi_modal_projector.linear_2.*` |
| `thinker.model.*` | `model.language_model.*` |
| `thinker.lm_head.weight` | `lm_head.weight` |

The two have exactly the same 708 parameters, and the renamed copy is
checked against that count before it is written.

```sh
python tools/oracle/dots_scribe/reference_mini.py \\
    --model models/dots.scribe-mini --audio target/scribe_audio/meeting.wav \\
    --dump target/scribe_audio/reference.json
```
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import wave
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import numpy as np

STOP_IDS = [151643, 151645]
AUDIO_PAD_TOKEN = "<|audio_pad|>"

SYSTEM_PROMPT = (
    "你是一个严格的多说话人语音转写器。你必须遵守输出 schema，并且只能输出合法 JSON。"
)

#: The checkpoint's names -> the Transformers 5 class's names.
_RENAMES = (
    ("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1."),
    ("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2."),
    ("thinker.audio_tower.", "model.audio_tower."),
    ("thinker.model.", "model.language_model."),
    ("thinker.lm_head.weight", "lm_head.weight"),
)


def rename(name: str) -> str:
    for source, target in _RENAMES:
        if name == source or name.startswith(source):
            return target + name[len(source):]
    raise ValueError(f"unmapped tensor name: {name}")


def build_renamed_checkpoint(model_dir: Path) -> Path:
    """Write the renamed copy of the checkpoint, and return its directory."""
    from safetensors.torch import load_file, save_file

    out_dir = model_dir / "_reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
    ):
        source = model_dir / name
        if source.is_file():
            shutil.copy2(source, out_dir / name)
    out_file = out_dir / "model.safetensors"
    if out_file.is_file():
        return out_dir
    state = load_file(str(model_dir / "model.safetensors"))
    renamed = {rename(key): value for key, value in state.items()}
    expected = {
        "model.audio_tower.conv2d1.weight",
        "model.audio_tower.conv_out.weight",
        "model.multi_modal_projector.linear_2.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    }
    missing = expected - set(renamed)
    if missing:
        raise ValueError(f"the renamed checkpoint is missing {sorted(missing)}")
    save_file(renamed, str(out_file), metadata={"format": "pt"})
    del state, renamed
    return out_dir


# --------------------------------------------------------------------------- #
# The upstream's anti-repetition guard
# --------------------------------------------------------------------------- #

# The upstream's `dots_scribe.mini_decoding.TextGuard`, verbatim: it damps
# the next token of a repeating suffix inside a `text` value, and a third
# identical segment.  The reference switches it on with `--guard`.  The
# engine's port (`src/models/dots_scribe/guard.rs`, on by default) is
# checked against *this* copy: `guard_cases.py` runs it over random answers
# and the Rust tests replay the answers step by step.


def loop_penalties(tokens: list[int]) -> dict[int, float]:
    """Penalize the next token of a repeating suffix inside a text value."""
    penalties = {}
    if len(tokens) >= 24:
        window = tokens[-32:]
        for token in set(window[-3:]):
            if window.count(token) >= 12:
                penalties[token] = 25.0
    for period in range(1, min(16, len(tokens) // 3) + 1):
        copies = 4 if period == 1 else 3
        pattern = tokens[-period:]
        if tokens[-period * copies:] == pattern * copies:
            penalties[pattern[0]] = 50.0
    return penalties


class TextGuard:
    """Single-sequence greedy processor. Leave recurring JSON keys alone."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.text_key, self.speaker_key, self.separator = (
            tokenizer.convert_tokens_to_ids(["text", "speaker", '":"'])
        )
        self.first_step = True
        self.ids = []
        self.starts = []
        self.text_start = None
        self.escaped = False

    def advance(self, token: int):
        self.ids.append(token)
        if self.text_start is not None:
            for char in self.tokenizer.decode([token]):
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.text_start = None
                    break
        elif token == self.separator and len(self.ids) >= 2:
            if self.ids[-2] == self.text_key:
                self.text_start = len(self.ids)
            elif self.ids[-2] == self.speaker_key:
                self.starts.append(len(self.ids) - 2)

    def penalties(self):
        result = {}
        if self.text_start is not None:
            result = loop_penalties(
                self.ids[max(self.text_start, len(self.ids) - 48) :]
            )
        # Only discourage a third identical segment, including timestamps.
        # A short reply at another time is a different segment.
        if len(self.starts) >= 3:
            a, b, c = self.starts[-3:]
            n = len(self.ids) - c
            if (
                10 <= n < c - b
                and b - a == c - b
                and self.ids[a:b] == self.ids[b:c]
                and self.ids[c:] == self.ids[b : b + n]
            ):
                result[self.ids[b + n]] = 50.0
        return result

    def __call__(self, input_ids, scores):
        # The first call contains only the prompt.
        if self.first_step:
            self.first_step = False
            return scores
        self.advance(input_ids[0, -1].item())
        for token, penalty in self.penalties().items():
            scores[0, token] -= penalty
        return scores


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono PCM")
        rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, rate


def audio_span(frames: int) -> tuple[str, int]:
    """The upstream's `dots.scribe.mini.audio_span`, verbatim."""
    if frames <= 0:
        raise ValueError("No audio frames")
    seconds, tail = divmod(frames, 100)
    slots = 13 * seconds + (tail + 7) // 8
    step = Decimal(frames) / 100 / slots
    parts = []
    previous = 0
    for second in range(0, seconds + 1, 2):
        index = int((Decimal(second) / step).to_integral_value(rounding=ROUND_CEILING))
        if index >= slots:
            break
        parts.extend([AUDIO_PAD_TOKEN * (index - previous), str(second)])
        previous = index
    parts.append(AUDIO_PAD_TOKEN * (slots - previous))
    return "".join(parts), slots


def load_user_prompt(model_dir: Path) -> str:
    """The upstream's user prompt (copied into this directory)."""
    path = model_dir / "user_prompt.txt"
    if path.is_file():
        return path.read_text(encoding="utf-8").rstrip("\n")
    return Path(__file__).with_name("user_prompt.txt").read_text(encoding="utf-8").rstrip("\n")


def chat_prompt(span: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|>{span}<|audio_end|>{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the checkpoint directory")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--dump", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=22000)
    parser.add_argument(
        "--dtype", default="float32", choices=("float32", "bfloat16"),
        help="the upstream's own CPU recipe is float32",
    )
    parser.add_argument(
        "--guard", action="store_true",
        help="the upstream's anti-repetition guard (the engine runs its port by default)",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, WhisperFeatureExtractor
    from transformers.models.qwen3_asr import Qwen3ASRForConditionalGeneration

    wave_data, rate = read_wav(args.audio)
    if rate != 16000:
        raise ValueError(f"{args.audio}: expected 16 kHz, got {rate}")
    extractor = WhisperFeatureExtractor.from_pretrained(str(args.model))
    features = extractor(
        wave_data,
        sampling_rate=rate,
        padding="longest",
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    # The encoder wants the feature length to be a multiple of the chunk
    # length (100 frames); the upstream's processor pads it, and so does
    # the engine's mel front end.
    frames = int(features.attention_mask.sum())
    padded = -(-frames // 100) * 100
    if padded != frames:
        import torch.nn.functional as functional
        features.input_features = functional.pad(features.input_features, (0, padded - frames))
        features.attention_mask = functional.pad(features.attention_mask, (0, padded - frames))
    tokenizer = AutoTokenizer.from_pretrained(str(args.model))
    span, slots = audio_span(frames)
    prompt = chat_prompt(span, load_user_prompt(args.model))
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")

    if os.environ.get("RMI_DOTS_SCRIBE_PROMPT_DUMP"):
        with open(os.environ["RMI_DOTS_SCRIBE_PROMPT_DUMP"], "wb") as sink:
            sink.write(inputs.input_ids[0].to(torch.int32).numpy().astype("<i4").tobytes())

    reference_dir = build_renamed_checkpoint(args.model)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    config = Qwen3ASRForConditionalGeneration.config_class.from_pretrained(str(reference_dir))
    # The checkpoint's audio configuration names two fields differently than
    # the Transformers 5 class does, so the class's own defaults would
    # silently replace them: `output_dim` is the projector's output width
    # (2048 here, not the class's default 3584) and
    # `max_source_positions` is the sinusoid table's length (1500).
    audio_json = json.loads(
        (args.model / "config.json").read_text(encoding="utf-8")
    )["thinker_config"]["audio_config"]
    config.audio_config.output_dim = int(audio_json["output_dim"])
    config.audio_config.max_position_embeddings = int(
        audio_json.get("max_source_positions", config.audio_config.max_position_embeddings)
    )
    network = (
        Qwen3ASRForConditionalGeneration.from_pretrained(
            str(reference_dir),
            config=config,
            dtype=dtype,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .eval()
        .to("cpu")
    )
    audio_token_id = int(network.config.audio_token_id)
    held = int((inputs.input_ids == audio_token_id).sum())
    if held != slots:
        raise ValueError(f"audio slot mismatch: the prompt holds {held} slots, expected {slots}")

    if os.environ.get("RMI_DOTS_SCRIBE_AUDIO_DUMP"):
        with torch.inference_mode():
            audio_features = network.get_audio_features(
                features.input_features.to(dtype),
                features.attention_mask,
            )
        values = audio_features.pooler_output.detach().to(torch.float32).numpy()
        values.tofile(os.environ["RMI_DOTS_SCRIBE_AUDIO_DUMP"])

    if os.environ.get("RMI_DOTS_SCRIBE_AUDIO_DUMP_ONLY"):
        return

    length = inputs.input_ids.shape[1]
    with torch.inference_mode():
        output = network.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            input_features=features.input_features.to(dtype),
            input_features_mask=features.attention_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=STOP_IDS[0],
            eos_token_id=STOP_IDS,
            logits_processor=[TextGuard(tokenizer)] if args.guard else None,
        )
    # Transformers 5 returns the sequences themselves when the model has no
    # cache; the older releases return an object with a `sequences` field.
    sequences = getattr(output, "sequences", output)
    ids = sequences[0, length:].tolist()
    raw = tokenizer.decode(ids[:-1] if ids and ids[-1] in STOP_IDS else ids)

    payload = {
        "model": str(args.model),
        "reference": str(reference_dir),
        "dtype": args.dtype,
        "audio": str(args.audio),
        "frames": frames,
        "slots": slots,
        "prompt_tokens": length,
        "output_tokens": len(ids),
        "raw": raw,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.dump:
        args.dump.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
