"""Pin the complete microphone state and standalone forced-text conditioning."""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModel, AutoProcessor

from tools.oracle.edgeinstant.voice_reference import modules


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("repository", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root, out = args.model, args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.repository.resolve()))
    from edgeinstant.runtime.components import ReleaseHeads
    from edgeinstant.runtime.hf import run_layers, embed_media
    from edgeinstant.runtime.speech_text import rms_normalize
    from edgeinstant.runtime.decision import DecisionHead, DecisionArchitecture, position_features
    opts = dict(trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(root, **opts)
    print("state prefix", processor.state_prefix_ids, flush=True)
    m = AutoModel.from_pretrained(root, dtype=torch.float32, **opts).eval()
    cfg = m.config.duplex_config
    heads = nn.Module()
    heads.state_head = modules(root)[1].StateHead(classes=8, since_stop=True, since_bc=True)
    heads.load_state_dict({k: v for k, v in load_file(root / "model-duplex.safetensors").items()
                           if k.startswith("state_head.")})
    release = ReleaseHeads(m, processor, heads.eval())
    lm = m.thinker.model.language_model
    with wave.open(str(args.audio)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 16000, 2)
        audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
    audio.tofile(out / "turn.f32")
    window = np.zeros(24 * 2560, dtype="f")
    window[-min(len(audio),len(window)):] = audio[-len(window):]
    window.tofile(out / "window.f32")
    started = time.perf_counter()
    mel = release.state_features(window, type("Timing", (), {"sample_rate": 16000}))
    vectors = release._encode_state_audio(mel.half().float())
    vectors.numpy().tofile(out / "state_audio.f32")
    embeds, _, _ = embed_media(m, {"input_ids":release.state_ids}, media={"audio":vectors})
    scores = release._classify_state(embeds, torch.zeros(1,26,dtype=torch.long))
    print("state_seconds", time.perf_counter() - started)
    print("state", scores.tolist(), flush=True)
    scores.numpy().tofile(out / "microphone.f32")
    for name, samples in [("tts", np.zeros(16000,dtype="f")),("turn",audio)]:
        inputs = processor.apply_chat_template([
            {"role":"system","content":cfg["reply_prompt"]},
            {"role":"user","content":[{"type":"audio","audio":samples,"sampling_rate":16000},
                    {"type":"text","text":processor.media_question(m.config.qa_prompt)}]}])
        ids = inputs["input_ids"]
        print(name, ids.shape, ids[0,-25:].tolist(), flush=True)
        (out / (name + "_ids.json")).write_text(json.dumps(ids[0].tolist()))
        embeds, _, _ = embed_media(m, inputs)
        if name == "tts":
            text_ids = processor.text_ids("Hello.")
            embeds = torch.cat((embeds, m.get_input_embeddings()(torch.tensor([text_ids]))), 1)
        pos = torch.arange(embeds.shape[1])[None]
        _, h = run_layers(lm, embeds, pos, pos.expand(3,1,-1), None, requested=[0,8,10,12,16,24])
        if name == "tts":
            rows = torch.stack([h[i][:,-len(text_ids):] for i in (0,16,24)], dim=-2)
            rms_normalize(rows).numpy().tofile(out / "conditioning.f32")
        else:
            audio_pos = (ids[0] == m.config.audio_pad_id).nonzero().flatten()
            rows = torch.stack([h[i][:, [-1, int(audio_pos[-1]), int(audio_pos[0])]] for i in (8,10,12)], dim=2)
            rows.numpy().tofile(out / "candidate.f32")
            arch = DecisionArchitecture(**cfg["decision"]["architecture"])
            d = DecisionHead(4096, arch, 8).eval()
            d.load_state_dict(load_file(root / "decision.safetensors"))
            aux = torch.tensor([arch.auxiliary(scores[0].tolist(), 3, 50)])
            probs = d.probabilities(position_features(rows), aux, torch.tensor([0]))
            print("turn", probs.tolist())
            probs.numpy().tofile(out / "action.f32")


if __name__ == "__main__":
    main()
