"""Capture the unrounded output of the official audio aligner before BF16 insertion."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pairs", type=Path, nargs="+", help="Pairs of WAV and edgeinstant.audio trace files")
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error("pass a trace for each WAV")
    torch.set_num_threads(4)
    opts = dict(trust_remote_code=True, local_files_only=True)
    proc = AutoProcessor.from_pretrained(args.model, **opts)
    model = AutoModel.from_pretrained(args.model, dtype="auto", **opts).eval()
    outputs = []
    hook = model.align.register_forward_hook(lambda _m, _x, y: outputs.append(y.float().numpy()))
    try:
        for wav, trace in zip(args.pairs[::2], args.pairs[1::2]):
            x = proc(text="Is there a sound?", audio=str(wav), return_tensors="pt")
            model._audio_embeddings(x.input_ids, x.input_features, x.feature_attention_mask)
            ref = outputs.pop().ravel().astype(np.float64)
            actual = np.fromfile(trace, dtype="<f4").astype(np.float64)
            if actual.shape != ref.shape:
                raise ValueError(f"{wav.name} shape {actual.shape} expected {ref.shape}")
            cosine = actual @ ref / (np.linalg.norm(ref) * np.linalg.norm(actual))
            error = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
            print(wav.name, trace.name, ref.size, "cosine", cosine, "relative L2", error)
            if not cosine >= .999:
                raise ValueError("Audio alignment failed")
    finally:
        hook.remove()


if __name__ == "__main__":
    main()
