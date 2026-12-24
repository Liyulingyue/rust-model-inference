"""The upstream's whole pipeline: conditions, diffusion transformer, sampler
and spectrogram decoder.

This is the reference the engine's pipeline is compared against.  It runs
the upstream's own pieces, transcribed into this directory:

* ``reference_conditions.py`` -- the two texts the diffusion transformer
  reads (``acemusic/lm/conditions.py``);
* ``reference_dit.py`` -- the two text towers and the flow model's wrapper
  (``acemusic/backend/pytorch/dit_tower.py`` and ``dit_model.py``);
* ``reference_sampler.py`` -- the seeded noise and the flow samplers
  (``acemusic/backend/pytorch/dit_noise.py`` and ``dit_sampling.py``);
* ``reference_decoder.py`` -- the spectrogram decoder and the centered
  inverse STFT (``acemusic/backend/pytorch/audio_decoder_model.py``).

The pipeline is the upstream's *whole song* recipe: one diffusion pass over
every frame of the song and one decode.

```bash
python tools/oracle/ace_music/reference_pipeline.py \
  --checkpoint models/ACE-Music-V1-Flash --input /tmp/song.json \
  --dump /tmp/waveform.bin
```

The input is the song: the music tokens as codes (the vocabulary id minus
the block's first id), the condition the upstream's ``Condition`` carries,
the seed, the number of steps and the sampler.

```json
{"tokens": [1, 2, 3], "caption": "a warm guitar", "lyrics": "[Instrumental]",
 "duration_seconds": 30.0, "bpm": "100", "timesignature": "4/4",
 "keyscale": "C major", "vocal_language": "en", "seed": 42,
 "steps": 16, "sampler": "midpoint"}
```

The dump is the waveform: interleaved stereo, float32.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import reference_conditions
import reference_decoder
import reference_dit
import reference_sampler


#: The upstream's `acemusic/timeline.py`: the frames of context a window
#: keeps, the frames a window advances by, and the samples one frame
#: carries.
CONTEXT = 256
HOP = 512
WINDOW_FRAMES = CONTEXT + HOP
SAMPLES_PER_FRAME = 1920
LATENT_DIM = 128


class Window:
    """One window of the song."""

    def __init__(self, start, end, overlap, redo, final):
        self.start = start
        self.end = end
        self.overlap = overlap
        self.redo = redo
        self.final = final

    @property
    def locked(self):
        return self.overlap - self.redo

    @property
    def stable_pcm_end(self):
        frames = self.end if self.final else max(0, self.end - CONTEXT)
        return frames * SAMPLES_PER_FRAME


class Timeline:
    """The upstream's timeline, transcribed."""

    def __init__(self, redo=16, fixed_window=False):
        self.redo = redo
        self.fixed_window = fixed_window
        self.latent = np.empty((0, LATENT_DIM), np.float32)
        self.committed = 0
        self.pending = np.empty((0, 2), np.float32)

    def next_window(self, available, closed):
        """The next window, if there is one."""
        previous = len(self.latent)
        if available <= previous:
            return None
        overlap = min(previous, CONTEXT)
        if self.fixed_window:
            target = previous - overlap + WINDOW_FRAMES
        else:
            target = previous + HOP if previous else CONTEXT
        if not closed and available < target:
            return None
        end = min(available, target)
        redo = min(overlap, self.redo) if not self.retake else 0
        return Window(previous - overlap, end, overlap, redo, closed and end == available)

    @property
    def retake(self):
        return False

    def reference(self, window):
        """The latents the window before left behind."""
        return self.latent[window.start : window.start + window.overlap].copy()

    def accept(self, window, latent, pcm):
        """Take a window's latents and audio into the timeline."""
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale DiT window")
        length = window.end - window.start
        expected = length * SAMPLES_PER_FRAME
        if latent.shape != (length, LATENT_DIM) or pcm.shape != (expected, 2):
            raise ValueError("invalid latent or decoded sample range")
        offset = self.committed - window.start * SAMPLES_PER_FRAME
        continuation = pcm[offset:].astype(np.float32, copy=True)
        fade = min(len(self.pending), len(continuation))
        if fade:
            weight = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            continuation[:fade] = (1 - weight) * self.pending[:fade] + weight * continuation[:fade]
        count = min(len(continuation), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        self.latent = np.concatenate((self.latent[: window.start], latent.astype(np.float32, copy=False)))
        return begin, continuation[:count]

    def finish(self):
        """The audio that is still waiting, released at the end of the song."""
        begin, pcm = self.committed, self.pending
        self.committed += len(pcm)
        self.pending = np.empty((0, 2), np.float32)
        return begin, pcm


def evaluations(sampler: str, steps: int) -> int:
    """The upstream's `solver.evaluations`.

    A midpoint interval uses two model calls, and AB3 only doubles the
    first.
    """
    return 2 * steps if sampler == "midpoint" else steps + int(sampler == "ab3")


def build_model(checkpoint: Path, dtype: torch.dtype):
    """The main tower and the flow model's wrapper, with the release's weights."""
    config = json.loads((checkpoint / "dit" / "config.json").read_text(encoding="utf-8"))
    tower_spec = config["tower"]
    text_spec = config["text_tower"]
    tower_state = {}
    wrapper_state = {}
    norm = None
    with safe_open(
        str(checkpoint / "dit" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        for key in archive.keys():
            if key.startswith("model.transformer."):
                tower_state[key.removeprefix("model.transformer.")] = archive.get_tensor(key)
            elif key == "model.final_norm.weight":
                norm = archive.get_tensor(key)
            elif key.startswith("model."):
                wrapper_state[key.removeprefix("model.")] = archive.get_tensor(key)
    tower = reference_dit.Tower(tower_spec, tower_state, norm, "cpu", bidirectional=True).to(dtype)
    with torch.device("meta"):
        model = reference_dit.FlowText2Music(
            tower_spec["hidden_size"], text_spec["hidden_size"], wrapper_state
        )
    model.load_state_dict(wrapper_state, strict=True, assign=True)
    model.transformer = tower
    model = model.to(dtype).eval().requires_grad_(False)
    return model, config


def silence_latents(checkpoint: Path, dtype: torch.dtype) -> torch.Tensor:
    """The upstream's ``silence_latents``: the clean latents of a silent song."""
    with safe_open(
        str(checkpoint / "dit" / "weights.safetensors"), framework="pt", device="cpu"
    ) as archive:
        value = archive.get_tensor("silence_latents")
    # The upstream reads ``silence_latents[0]``: the shape is (1, frames, 128).
    return value[0].to(dtype)


def decode_window(decoder, window_tensor, latents, chunk, overlap, per_frame):
    """The upstream's decoder over one window's latents: its own chunk schedule."""
    frames = len(latents)
    pieces = []
    last = max(0, frames - chunk)
    starts = list(range(0, last, chunk - overlap)) + [last]
    position = 0
    for start in starts:
        end = min(frames, start + chunk)
        stable_end = end if start == last else end - overlap // 2
        if stable_end * per_frame <= position:
            continue
        features = torch.from_numpy(np.asarray(latents[start:end], dtype=np.float32)).T.unsqueeze(0)
        with torch.no_grad():
            left, right = decoder.forward(features)
        stereo = torch.cat((left, right), dim=0).float()
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spectrum = torch.nn.functional.pad(spectrum, (0, 0, 0, 1))
        audio = reference_decoder.istft_center_true(
            spectrum, 4096, 480, 4096, window_tensor, (end - start) * per_frame
        )
        pieces.append(
            audio.transpose(0, 1)[position - start * per_frame : (stable_end - start) * per_frame]
        )
        position = stable_end * per_frame
    return torch.cat(pieces) if pieces else torch.empty((0, 2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--latent-dump", type=Path)
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="the upstream's streaming recipe: the song is cut into windows",
    )
    args = parser.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    song = json.loads(args.input.read_text(encoding="utf-8"))
    tokens = [int(value) for value in song["tokens"]]
    frames = len(tokens)
    if frames == 0:
        raise ValueError("the song has no music tokens")

    condition = {
        "caption": song["caption"],
        "lyrics": song["lyrics"],
        "duration_seconds": float(song["duration_seconds"]),
        "bpm": song.get("bpm"),
        "timesignature": song.get("timesignature"),
        "keyscale": song.get("keyscale"),
        "vocal_language": song.get("vocal_language"),
    }
    caption_text, lyric_text = reference_conditions.format_condition(condition)

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint / "dit" / "tokenizer", local_files_only=True
    )
    caption_ids = tokenizer(
        caption_text, add_special_tokens=False, truncation=True, max_length=512
    ).input_ids
    lyric_ids = tokenizer(
        lyric_text, add_special_tokens=False, truncation=True, max_length=2048
    ).input_ids

    model, config = build_model(args.checkpoint, dtype)
    prompt = reference_dit.text_tower(args.checkpoint, "prompt", caption_ids, dtype=dtype)
    lyric = reference_dit.text_tower(args.checkpoint, "lyrics", lyric_ids, dtype=dtype)

    # The whole-song recipe: one padded row for an odd number of frames.
    padded = frames + frames % 2
    silence = silence_latents(args.checkpoint, dtype)
    source = silence.repeat(math.ceil(padded / len(silence)), 1)[:padded]
    codes = torch.cat(
        (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor([tokens[-1]] * (padded - frames), dtype=torch.long),
        )
    )
    chunk_mask = (torch.arange(padded) < frames).long()
    noise = reference_sampler.seeded_noise(frames, int(song.get("seed", 42))).to(dtype)
    initial = torch.cat((noise, source[frames:]))
    mask = torch.arange(padded) < frames

    sampler = song.get("sampler", "midpoint")
    steps = int(song.get("steps", 16))
    shift = config["sampler"]["shift"]
    nfe = evaluations(sampler, steps)

    # The decoder: the upstream's own chunk schedule.
    decoder, decoder_config = reference_decoder.load_decoder(args.checkpoint)
    window_tensor = torch.hann_window(decoder_config.get("fft_size", 4096))
    chunk = decoder_config.get("chunk_frames", 128)
    overlap = decoder_config.get("chunk_overlap", 32)
    per_frame = decoder_config.get("samples_per_latent", 1920)

    if args.streaming:
        # The upstream's streaming recipe: the song is cut into windows and
        # every window is denoised on its own.
        timeline = Timeline(redo=16)
        published = []
        # The language model has written the whole song, so every window can
        # be cut at once -- the upstream reaches the same schedule as its
        # tokens arrive.
        closed = True
        noise = reference_sampler.seeded_noise(WINDOW_FRAMES, int(song.get("seed", 42))).to(dtype)
        while True:
            window = timeline.next_window(frames, closed)
            if window is None:
                break
            window_frames = window.end - window.start
            window_source = silence.repeat(
                math.ceil(window_frames / len(silence)), 1
            )[:window_frames]
            window_codes = torch.tensor(tokens[window.start : window.end], dtype=torch.long)
            window_mask = torch.ones(window_frames, dtype=torch.long)
            window_noise = noise[:window_frames]
            reference = torch.from_numpy(
                timeline.reference(window)
            ).to(dtype)
            locked = len(reference) - window.redo
            with torch.no_grad():
                prepared = model.prepare_window(
                    window_source, window_mask, window_codes, prompt, lyric
                )

                def velocity(x0, eps, raw_t, prepared=prepared, window_source=window_source,
                             window_mask=window_mask, window_codes=window_codes,
                             reference=reference, locked=locked, window_noise=window_noise):
                    """The upstream's velocity callback, streaming edition."""
                    state = (1 - raw_t) * x0 + raw_t * eps
                    if locked:
                        state[:locked] = (1 - raw_t) * reference[:locked] + raw_t * window_noise[:locked]
                    value = torch.where(
                        window_mask[:, None].bool(), state, window_source
                    )
                    time = torch.tensor([raw_t], device=window_source.device)
                    return model.forward(
                        value,
                        window_source,
                        window_mask,
                        window_codes,
                        time,
                        prompt,
                        lyric,
                        prepared=prepared,
                    ).float()

                initial_window = torch.cat(
                    (window_noise, window_source[window_frames:])
                )
                window_latents = reference_sampler.flow_sample(
                    sampler, velocity, initial_window, nfe, shift
                )[:window_frames]
            # The reference's rows are kept; the rows that are redone are
            # blended back in.
            if locked:
                window_latents[:locked] = reference[:locked]
            if window.redo:
                blend = torch.linspace(0, 1, window.redo, device=window_latents.device)[:, None]
                window_latents[locked : len(reference)] = torch.lerp(
                    reference[locked:], window_latents[locked : len(reference)], blend
                )
            pcm = decode_window(decoder, window_tensor, window_latents, chunk, overlap, per_frame)
            _, audio = timeline.accept(window, window_latents.numpy(), pcm.numpy())
            published.append(audio)
            if window.final:
                closed = True
        _, tail = timeline.finish()
        published.append(tail)
        waveform = np.concatenate(published) if published else np.empty((0, 2), np.float32)
        latents = timeline.latent
    else:
        with torch.no_grad():
            window = model.prepare_window(source, chunk_mask, codes, prompt, lyric)

            def velocity(x0, eps, raw_t):
                """The upstream's velocity callback, whole-song edition."""
                state = (1 - raw_t) * x0 + raw_t * eps
                value = torch.where(mask[:, None], state, source)
                time = torch.tensor([raw_t], device=source.device)
                return model.forward(
                    value, source, chunk_mask, codes, time, prompt, lyric, prepared=window
                ).float()

            latents = reference_sampler.flow_sample(
                sampler, velocity, initial, nfe, shift
            )[:frames]

    if args.latent_dump:
        args.latent_dump.write_bytes(
            np.ascontiguousarray(np.asarray(latents, dtype=np.float32)).tobytes()
        )

    if not args.streaming:
        waveform = decode_window(decoder, window_tensor, latents, chunk, overlap, per_frame)

    args.dump.write_bytes(np.ascontiguousarray(np.asarray(waveform, dtype=np.float32)).tobytes())
    print(
        f"[ace-music] {frames} frames, {steps} steps, "
        f"{waveform.shape[0]} stereo samples written to {args.dump}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
