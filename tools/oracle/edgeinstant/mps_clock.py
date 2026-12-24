"""Time the pinned EdgeInstant runtime on Apple MPS with the F32 probe inputs."""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


def now():
    torch.mps.synchronize()
    return time.perf_counter()


def synchronized(fn):
    def call(*args, **kwargs):
        torch.mps.synchronize()
        value = fn(*args, **kwargs)
        torch.mps.synchronize()
        return value

    return call


def measure(label, run, count):
    run(0)
    samples = [run(i) for i in range(1, count + 1)]
    for key in samples[0]:
        print(label, key, np.median([row[key] for row in samples]), flush=True)
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("repository", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage-sync", action="store_true",
                        help="also synchronize internal stages like the per-stage profile")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(args.repository.resolve()))
    from edgeinstant.runtime import components, speech
    from edgeinstant.runtime.decision import position_features
    from edgeinstant.runtime.hf import HFBackend, embed_media, load_release, run_layers
    from edgeinstant.runtime.loader import Runtime, RuntimeSettings, Timing

    ref = args.reference
    turn = np.fromfile(ref / "turn.f32", "<f4")
    assert len(turn) >= 9 * 2560
    model, processor, engine = load_release(args.model, device="mps", dtype=torch.bfloat16)
    comp = components.load_components(args.model, model, processor, engine)
    cfg = model.config.duplex_config
    clock = SimpleNamespace(sample_rate=16000)

    def sync_method(obj, name):
        if not args.stage_sync:
            return nullcontext()
        return patch.object(obj, name, synchronized(getattr(obj, name)))

    def microphone(i):
        x = np.zeros(24 * 2560, dtype="<f4")
        n = (i + 1) * 2560
        x[-n:] = turn[:n]
        start = now()
        mel = comp.heads.state_features(x, clock)
        if args.stage_sync:
            spectrum = now()
        comp.heads.states([(mel, False, [0] * 24, 0)])
        row = dict(rolling_ms=1000 * (now() - start))
        if args.stage_sync:
            row["mel_ms"] = 1000 * (spectrum - start)
        return row

    with sync_method(components, "run_layers"):
        results = dict(stage_sync=args.stage_sync, rolling=measure("mic", microphone, 8))

    inputs = processor.apply_chat_template([
        {"role": "system", "content": cfg["reply_prompt"]},
        {"role": "user", "content": [
            {"type": "audio", "audio": turn, "sampling_rate": 16000},
            {"type": "text", "text": processor.media_question(model.config.qa_prompt)},
        ]},
    ])
    ids = inputs["input_ids"]
    assert ids[0].tolist() == json.loads((ref / "turn_ids.json").read_text())
    inputs["input_ids"] = ids.to("mps")
    audio = (ids[0] == model.config.audio_pad_id).nonzero().flatten()

    def candidate(_):
        start = now()
        emb, _, _ = embed_media(model, inputs)
        if args.stage_sync:
            torch.mps.synchronize()
        pos = torch.arange(emb.shape[1], device="mps")[None]
        layers = [8, 10, 12]
        _, hidden = run_layers(model.thinker.model.language_model, emb, pos,
                               pos.expand(3, 1, -1), None, requested=layers, depth=13)
        locations = [-1, int(audio[-1]), int(audio[0])]
        taps = torch.stack([hidden[j][:, locations] for j in layers], dim=2)
        if args.stage_sync:
            torch.mps.synchronize()
        head = comp.decision.head
        obs = np.fromfile(ref / "microphone.f32", "<f4").tolist()
        aux = torch.tensor([head.architecture.auxiliary(obs, 3, 50)], device="mps")
        head.probabilities(position_features(taps), aux, torch.tensor([0], device="mps")).tolist()
        return dict(turn_ms=1000 * (now() - start))

    results["decision"] = measure("turn", candidate, 3)
    comp.talker.read_sample = False
    comp.talker.residual_predictor.temperatures = None
    cond = np.fromfile(ref / "conditioning.f32", "<f4").reshape(-1, 6144)

    def utterance(_):
        stream = speech.SpeechStream(comp, seed=42)
        for row in cond:
            stream.push(torch.from_numpy(row[None]))
        stream.end_input()
        frames = 0
        with sync_method(stream, "_residual"):
            start = now()
            while stream.can_advance:
                frame = stream.advance_talker()
                if frame is not None:
                    if args.stage_sync:
                        frame.codes[0].tolist()
                        torch.mps.synchronize()
                    stream.advance_codec(frame)
                    if args.stage_sync:
                        torch.mps.synchronize()
                    frames += 1
            return dict(conditioned_wave_ms=1000 * (now() - start), frames=frames)

    with ExitStack() as stack:
        stack.enter_context(patch.object(speech, "_sample", lambda x, *args: x.argmax(-1)))
        results["speech"] = measure("speech", utterance, 4)
        runtime = Runtime(model, processor, lambda: HFBackend(model, engine), comp,
                          Timing(**cfg["timing"]), RuntimeSettings(**cfg["runtime"]),
                          cfg["limits"]["context_tokens"])
        # Match synchronization points in the original per-stage measurements.
        for cls, names in [(HFBackend, ("prepare", "prefill", "decode_step")),
                           (speech.SpeechStream, ("advance_talker", "advance_codec"))]:
            for name in names:
                stack.enter_context(sync_method(cls, name))

        def read(_):
            start = now()
            frames = iter(runtime.speak("Hello.", seed=42))
            next(frames)
            first = now()
            count = 1 + sum(1 for _ in frames)
            return dict(read_ms=1000 * (now() - start), first_pcm_ms=1000 * (first - start),
                        frames=count)

        results["read"] = measure("read", read, 3)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
