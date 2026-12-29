"""Speech and duplex probes using the release modules and the installed CPU runtime."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import wave
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


def modules(root):
    name = "_pinned_edgeinstant"
    package = ModuleType(name)
    package.__path__ = [str(root.resolve())]
    sys.modules[name] = package
    return [importlib.import_module(f"{name}.{part}") for part in (
        "talker_edgeinstant", "modeling_edgeinstant_duplex", "codec_stream")]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("repository", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--conditioning", type=Path, help="Hello. features from live_reference.py")
    p.add_argument("--wav", type=Path, help="Compare a greedy 24 kHz CLI WAV on the same features")
    p.add_argument("--codec-frames", type=int, default=4,
                   help="Use more than 72 frames to exercise the streaming codec's KV ring")
    args = p.parse_args()
    if args.codec_frames < 1:
        p.error("--codec-frames must be positive")
    if args.wav and not args.conditioning:
        p.error("--wav requires --conditioning")
    root, out = args.model, args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    sys.path.insert(0, str(args.repository.resolve()))
    from edgeinstant.runtime.decision import DecisionArchitecture, DecisionHead, position_features
    speech, duplex, stream = modules(root)
    cfg = json.loads((root / "config.json").read_text())
    heads = nn.Module()
    heads.talker = speech.Talker(cfg["talker_config"])
    heads.codec = duplex.EdgeInstantCodecDecoder(cfg["codec_config"])
    heads.state_head = duplex.StateHead(classes=8, since_stop=True, since_bc=True)
    heads.load_state_dict(load_file(root / "model-duplex.safetensors"), strict=True)
    heads.eval()
    t = heads.talker
    arch = DecisionArchitecture(**cfg["duplex_config"]["decision"]["architecture"])
    d = DecisionHead(4096, arch, 8).eval()
    d.load_state_dict(load_file(root / "decision.safetensors"))

    def save(name, x):
        x.float().contiguous().numpy().astype("<f4").tofile(out / (name + ".f32"))

    feature = torch.randn(1, 6144)
    save("text", feature)
    x = torch.cat([t.prefix, t.codec_bos.view(1, 1, -1) + t.text_embedding.proj(feature)[:, None]], 1)
    h = t.backbone(inputs_embeds=x, use_cache=True).last_hidden_state[:, -1]
    logit = torch.cat([t.q0_head(h), t.codec_eos_head(h), t.read_head(h)], dim=-1)
    save("talker", logit)
    t.residual_predictor.temperatures = None
    codes = t.residual_predictor.generate(h, logit[:, :-2].argmax(-1))
    print("codes", codes.tolist(), flush=True)
    (out / "codes.json").write_text(json.dumps(codes[0].tolist()))
    frames = torch.randint(0, 2048, (1, args.codec_frames, 16))
    (out / "frames.json").write_text(json.dumps(frames[0].tolist()))
    pcm = heads.codec(frames)
    save("pcm", pcm)
    coder = stream.CodecStream(heads.codec)
    parts = torch.cat([coder._step(f) for f in frames.split(1, dim=1)])
    save("pcm_stream", parts)
    print("waveform", pcm.shape, (torch.linalg.norm(pcm - parts) / torch.linalg.norm(pcm)).item())
    feats = torch.randn(1, 48, 2048)
    pos = torch.randn(1, 3, 3, 2048)
    save("state_input", feats)
    save("decision_input", pos)
    for i in (0, 1):
        flag = torch.tensor([i])
        since = torch.tensor([51 if i else 4])
        scores = heads.state_head(feats, flag, since=since, since_bc=torch.zeros_like(flag))
        probs = torch.cat((scores[:, :6].softmax(-1), scores[:, 6:].sigmoid()), dim=-1)
        aux = torch.tensor([arch.auxiliary(probs[0].tolist(), 3, 4)])
        actions = d.probabilities(position_features(pos), aux, flag)
        save(f"state{i}", probs)
        save(f"decision{i}", actions)
        print(i, probs.tolist(), actions.tolist())

    if args.conditioning:
        # Pin the discrete sampling policy on both implementations. Keep the
        # official stream's read, pad, stop, repetition and history handling.
        from unittest.mock import patch
        from edgeinstant.runtime import speech as runtime
        t.read_sample = False
        sampling = SimpleNamespace(**cfg["talker_config"])
        components = SimpleNamespace(
            talker=t, sampling=sampling, codec_frames=SimpleNamespace(new_state=lambda: None),
            residual_frames=lambda hidden, q0, _: t.residual_predictor.generate(hidden, q0))
        voice = runtime.SpeechStream(components, seed=42)
        for row in np.fromfile(args.conditioning, dtype="<f4").reshape(-1, 6144):
            voice.push(torch.from_numpy(row[None]))
        voice.end_input()
        result = []
        decoder = stream.CodecStream(heads.codec)
        blocks = []
        started = time.perf_counter()
        with patch.object(runtime, "_sample", lambda logits, *_: logits.argmax(-1)):
            while voice.can_advance:
                frame = voice.advance_talker()
                if frame is not None:
                    result.append([frame.codes[0].tolist(), frame.completed_tokens])
                    blocks.append(decoder._step(frame.codes.reshape(1, 1, 16)))
        print("stream_seconds", time.perf_counter() - started)
        streamed = torch.cat(blocks).flatten()
        save("utterance_stream", streamed)
        (out / "utterance.json").write_text(json.dumps(result))
        save("utterance", heads.codec(torch.tensor([[frame[0] for frame in result]])))
        print("utterance", len(result), "frames, completed", [x[1] for x in result])
        if args.wav:
            with wave.open(str(args.wav)) as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
                pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f") / 32767
            target = streamed.numpy()
            assert pcm.shape == target.shape, (pcm.shape, target.shape)
            error = np.linalg.norm(pcm - target) / np.linalg.norm(target)
            cosine = np.dot(pcm, target) / np.linalg.norm(pcm) / np.linalg.norm(target)
            print("WAV relative L2", error, "cosine", cosine)
            assert error <= 0.02 and cosine > 0.999


if __name__ == "__main__":
    main()
