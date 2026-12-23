"""Cross-check the engine's streaming timeline against the upstream's.

The engine's `src/models/ace_music/timeline.rs` is transcribed from the
upstream's `acemusic/timeline.py`.  This script writes a second, independent
transcription of the upstream's own arithmetic in numpy and drives both with
the same random windows and audio, then compares the published audio and the
agreed latents sample by sample.

It needs no model and no torch: only numpy.

```sh
python tools/oracle/ace_music/timeline_crosscheck.py
```
"""

from __future__ import annotations

import numpy as np

#: The upstream's `acemusic/timeline.py`.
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


class UpstreamTimeline:
    """The upstream's own `Timeline`, transcribed line by line."""

    def __init__(self, redo=16, *, fixed_window=False):
        self.redo = redo
        self.fixed_window = fixed_window
        self.latent = np.empty((0, LATENT_DIM), np.float32)
        self.committed = 0
        self.pending = np.empty((0, 2), np.float32)

    def next_window(self, available, closed):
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
        redo = min(overlap, self.redo)
        return Window(previous - overlap, end, overlap, redo, closed and end == available)

    def reference(self, window):
        return self.latent[window.start : window.start + window.overlap].copy()

    def fade_weights(self, samples):
        return np.linspace(0, 1, samples, dtype=np.float32)[:, None]

    def accept(self, window, latent, pcm):
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale DiT window")
        length = window.end - window.start
        offset = self.committed - window.start * SAMPLES_PER_FRAME
        continuation = pcm[offset:].astype(np.float32, copy=True)
        fade = min(len(self.pending), len(continuation))
        if fade:
            weight = self.fade_weights(fade)
            continuation[:fade] = (1 - weight) * self.pending[:fade] + weight * continuation[:fade]
        count = min(len(continuation), max(0, window.stable_pcm_end - self.committed))
        begin = self.committed
        self.committed += count
        self.pending = continuation[count:]
        self.latent = np.concatenate((self.latent[: window.start], latent.astype(np.float32, copy=False)))
        return begin, continuation[:count]

    def finish(self):
        begin, pcm = self.committed, self.pending
        self.committed += len(pcm)
        self.pending = np.empty((0, 2), np.float32)
        return begin, pcm


class EngineTimeline:
    """The engine's `timeline.rs`, transcribed line by line.

    The engine keeps the audio interleaved (two values per sample), so the
    pending buffer is a flat array here too.
    """

    def __init__(self, redo=16, *, fixed_window=False):
        self.redo = redo
        self.fixed_window = fixed_window
        self.latent = np.empty((0, LATENT_DIM), np.float32)
        self.committed = 0
        self.pending = np.empty(0, np.float32)

    def next_window(self, available, closed):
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
        redo = min(overlap, self.redo)
        return Window(previous - overlap, end, overlap, redo, closed and end == available)

    def reference(self, window):
        return self.latent[window.start : window.start + window.overlap].copy()

    def accept(self, window, latent, pcm_interleaved):
        if len(self.latent) != window.start + window.overlap:
            raise ValueError("stale DiT window")
        length = window.end - window.start
        if latent.shape != (length, LATENT_DIM):
            raise ValueError("the window's latents do not match its frame count")
        if pcm_interleaved.shape != (length * SAMPLES_PER_FRAME * 2,):
            raise ValueError("the window's audio does not match its frame count")
        skip = max(0, self.committed - window.start * SAMPLES_PER_FRAME) * 2
        continuation = pcm_interleaved[skip:].copy()
        fade = min(len(self.pending), len(continuation))
        if fade:
            samples = fade // 2
            # The engine's arithmetic is float32 throughout, and so is the
            # upstream's: `np.linspace(..., dtype=np.float32)` and a float32
            # array's own arithmetic.
            for index in range(samples):
                weight = (
                    np.float32(index) / np.float32(samples - 1)
                    if samples > 1
                    else np.float32(0.0)
                )
                for channel in range(2):
                    old = self.pending[index * 2 + channel]
                    new = continuation[index * 2 + channel]
                    continuation[index * 2 + channel] = (
                        (np.float32(1.0) - weight) * old + weight * new
                    )
        published = min(
            max(0, window.stable_pcm_end - self.committed),
            len(continuation) // 2,
        )
        count = published * 2
        begin = self.committed
        self.committed += count // 2
        self.pending = continuation[count:].copy()
        self.latent = np.concatenate((self.latent[: window.start], latent.astype(np.float32, copy=False)))
        return begin, continuation[:count].copy()

    def finish(self):
        begin = self.committed
        tail = self.pending.copy()
        self.committed += len(tail) // 2
        self.pending = np.empty(0, np.float32)
        return begin, tail


def run_case(frames, redo, fixed_window, seed):
    """Drive both timelines with the same windows and audio."""
    rng = np.random.default_rng(seed)
    upstream = UpstreamTimeline(redo=redo, fixed_window=fixed_window)
    engine = EngineTimeline(redo=redo, fixed_window=fixed_window)
    published_upstream = []
    published_engine = []
    available = 0
    closed = False
    while True:
        # The upstream reaches the schedule as its tokens arrive; the engine
        # cuts the whole song at once.  Feed both the same prefix.
        available = min(frames, available + 97)
        closed = available >= frames
        window_upstream = upstream.next_window(available, closed)
        window_engine = engine.next_window(available, closed)
        if window_upstream is None and window_engine is None:
            if closed:
                break
            # The window is not ready yet: the upstream waits for more tokens.
            continue
        if window_upstream is None or window_engine is None:
            raise SystemExit(f"the two schedules disagree at {available} frames")
        if (window_upstream.start, window_upstream.end) != (window_engine.start, window_engine.end):
            raise SystemExit(
                f"the two window tables disagree: "
                f"{(window_upstream.start, window_upstream.end)} against "
                f"{(window_engine.start, window_engine.end)}"
            )
        length = window_upstream.end - window_upstream.start
        latent = rng.standard_normal((length, LATENT_DIM), dtype=np.float32)
        audio = rng.standard_normal((length * SAMPLES_PER_FRAME, 2), dtype=np.float32)
        _, chunk_upstream = upstream.accept(window_upstream, latent, audio)
        _, chunk_engine = engine.accept(window_engine, latent, audio.reshape(-1))
        published_upstream.append(chunk_upstream)
        published_engine.append(chunk_engine.reshape(-1, 2))
        if closed:
            break
    _, tail_upstream = upstream.finish()
    _, tail_engine = engine.finish()
    published_upstream.append(tail_upstream)
    published_engine.append(tail_engine.reshape(-1, 2))
    return (
        np.concatenate(published_upstream) if published_upstream else np.empty((0, 2), np.float32),
        np.concatenate(published_engine) if published_engine else np.empty((0, 2), np.float32),
        upstream.latent,
        engine.latent,
        upstream.committed,
        engine.committed,
    )


def main() -> int:
    cases = [
        # frames, redo, fixed_window
        (1, 16, False),
        (199, 16, False),
        (255, 16, False),
        (256, 16, False),
        (257, 16, False),
        (300, 16, False),
        (512, 16, False),
        (768, 16, False),
        (769, 12, False),
        (1301, 32, False),
        (768, 16, True),
        (1301, 16, True),
    ]
    worst_audio = 0.0
    worst_latent = 0.0
    for frames, redo, fixed in cases:
        audio_upstream, audio_engine, latent_upstream, latent_engine, committed_upstream, committed_engine = run_case(
            frames, redo, fixed, seed=frames * 7 + redo
        )
        if audio_upstream.shape != audio_engine.shape:
            raise SystemExit(
                f"{frames} frames: the published audio has different shapes:"
                f" {audio_upstream.shape} against {audio_engine.shape}"
            )
        audio_difference = float(np.abs(audio_upstream - audio_engine).max()) if audio_upstream.size else 0.0
        latent_difference = (
            float(np.abs(latent_upstream - latent_engine).max()) if latent_upstream.size else 0.0
        )
        if committed_upstream != committed_engine:
            raise SystemExit(
                f"{frames} frames: the committed cursors differ:"
                f" {committed_upstream} against {committed_engine}"
            )
        worst_audio = max(worst_audio, audio_difference)
        worst_latent = max(worst_latent, latent_difference)
        print(
            f"{frames:5d} frames, redo {redo:2d}, fixed {int(fixed)}:"
            f" {audio_upstream.shape[0]:8d} samples, audio {audio_difference:.3e},"
            f" latents {latent_difference:.3e}, committed {committed_upstream}"
        )
    print(f"the largest audio difference: {worst_audio:.3e}")
    print(f"the largest latent difference: {worst_latent:.3e}")
    if worst_audio > 1e-6 or worst_latent > 1e-6:
        raise SystemExit("the engine's timeline differs from the upstream's")
    print("the engine's timeline agrees with the upstream's")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
