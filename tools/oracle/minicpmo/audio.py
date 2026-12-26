"""Independent evaluation of MiniCPM-o audio features on the same F16 GGUF."""

import sys
import wave

import gguf
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(8)
if len(sys.argv) != 4:
    raise SystemExit("usage: audio.py audio.gguf mono-16k.wav projected.f32")
a = gguf.GGUFReader(sys.argv[1])
w = {x.name: torch.from_numpy(x.data.copy()).float() for x in a.tensors}
f = wave.open(sys.argv[2])
assert f.getnchannels() == 1 and f.getframerate() == 16000 and f.getsampwidth() == 2
assert 1600 <= f.getnframes() <= 480000
x = (
    torch.from_numpy(
        np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("float32")
    )
    / 32768
)
f.close()
n = (len(x) + 159) // 160
p = (
    torch.stft(
        F.pad(x, (0, 480000 - len(x))),
        400,
        160,
        window=torch.hann_window(400),
        return_complex=True,
    )
    .abs()
    .square()[:, :-1]
)
filters = torch.tensor(a.fields["filters"].contents()).view(80, 201)
z = (filters @ p).clamp_min(1e-10).log10()
z = (z.clip(min=z.max() - 8) + 4) / 4


def linear(x, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def norm(x, name):
    return F.layer_norm(x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"])


x = z[:, :n]
for idx in (1, 2):
    name = f"encoder.conv{idx}"
    x = F.gelu(
        F.conv1d(
            x, w[name + ".weight"], w[name + ".bias"].flatten(), stride=idx, padding=1
        )
    )
x = x.T + w["encoder.positional_embedding"][: x.size(-1)]
mask = torch.arange(len(x))[None, :] // 50 <= torch.arange(len(x))[:, None] // 50
for i in range(24):
    name = f"encoder.blocks.{i}."
    a = norm(x, name + "attn_ln")
    q, k, v = [
        linear(a, name + "attn." + suffix).view(-1, 16, 64).transpose(0, 1)
        for suffix in ("query", "key", "value")
    ]
    att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + linear(att.transpose(0, 1).reshape(-1, 1024), name + "attn.out")
    x = x + linear(
        F.gelu(linear(norm(x, name + "mlp_ln"), name + "mlp.0")), name + "mlp.2"
    )
y = linear(
    linear(norm(x, "encoder.ln_post"), "audio_projector.linear1").relu(),
    "audio_projector.linear2",
)
y = F.avg_pool1d(y.T, 5).T
print(y.shape)
y.contiguous().numpy().tofile(sys.argv[3])
