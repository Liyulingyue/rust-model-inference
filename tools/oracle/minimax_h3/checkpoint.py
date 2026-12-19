"""Read one tensor at a time, independently of the Rust loader and converter."""

import json
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, root: Path, fmt: str, variant: str = "fl2va"):
        self.root, self.fmt, self.variant = root, fmt, variant
        partition = root / {"fl2va": "FL2VA", "ref2va": "Ref2VA"}[variant]
        self.files = {}
        self.packed = {}
        for component, prefix in (("text_encoder", root / "FL2VA"), ("transformer", partition)):
            folder = prefix / component
            index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
            for k, part in index.items():
                if component == "text_encoder":
                    key = k.replace("model.language_model.", "text.").replace("model.visual.", "vision.")
                else:
                    key = variant + "." + k
                self.files[key] = folder / part, k
        if fmt != "source":
            for shard in sorted((root / "gguf").glob(f"minimax-h3-{variant}-{fmt}-*.gguf")):
                for tensor in gguf.GGUFReader(shard).tensors:
                    if tensor.name in self.packed:
                        raise ValueError(f"duplicate tensor {tensor.name}")
                    self.packed[tensor.name] = tensor

    def get(self, key, rows=None):
        if self.fmt == "source":
            path, name = self.files[key]
            with safe_open(path, framework="pt") as f:
                if rows is not None:
                    return torch.stack([f.get_slice(name)[i] for i in rows]).float()
                return f.get_tensor(name).float()
        t = self.packed[key]
        values = t.data if rows is None else t.data[rows]
        return torch.from_numpy(gguf.quants.dequantize(values, t.tensor_type).copy()).float()

    def load_video(self):
        folder = self.root / "FL2VA/video_vae"
        if self.fmt == "source":
            from safetensors.torch import load_file

            return load_file(folder / "source/model.safetensors")
        result = {}
        for name in self.packed:
            if not name.startswith("video.") or name.startswith("video.latents_"):
                continue
            x = self.get(name)
            key = name.removeprefix("video.")
            if key == "decoder.register_tokens":
                x = x.view(1, 4, -1)
            if x.ndim == 2 and not key.startswith("decoder."):
                k = 1 if ("nin_shortcut" in key or "quant_conv" in key) else 3
                x = x.view(x.shape[0], -1, k, k, k)
            result[key] = x
        return result


def write(root, name, x):
    values = x.detach().float().contiguous().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {name}")
    values.astype("<f4").tofile(root / (name + ".f32"))
    print(name, list(values.shape), values.min(), values.max(), flush=True)


def read(root, name):
    return torch.from_numpy(np.fromfile(root / (name + ".f32"), dtype="<f4"))
