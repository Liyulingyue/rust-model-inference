"""Independent evaluation of MiniCPM-o audio features on the same F16 GGUF."""

import sys
import wave

import gguf
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(8)
streaming = sys.argv[4:] in (["--streaming"], ["--duplex"])
if not streaming and len(sys.argv) != 4:
    raise SystemExit(
        "usage: audio.py audio.gguf mono-16k.wav projected.f32 [--streaming|--duplex]"
    )
a = gguf.GGUFReader(sys.argv[1])
w = {x.name: torch.from_numpy(x.data.copy()).float() for x in a.tensors}
with wave.open(sys.argv[2]) as f:
    assert f.getnchannels() == 1 and f.getframerate() == 16000 and f.getsampwidth() == 2
    assert 1600 <= f.getnframes() <= (960000 if streaming else 480000)
    x = (
        torch.from_numpy(
            np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("float32")
        )
        / 32768
    )
filters = torch.tensor(a.fields["filters"].contents()).view(80, 201)


def features(waveform, dynamic):
    p = (
        torch.stft(
            waveform, 400, 160, window=torch.hann_window(400), return_complex=True
        )
        .abs()
        .square()[:, :-1]
    )
    z = (filters @ p).clamp_min(1e-10).log10()
    return (z.clip(min=z.max() - 8 if dynamic else -10) + 4) / 4


def linear(x, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def norm(x, name):
    return F.layer_norm(x, x.shape[-1:], w[name + ".weight"], w[name + ".bias"])


def conv(x):
    for idx in (1, 2):
        name = f"encoder.conv{idx}"
        x = F.gelu(
            F.conv1d(
                x,
                w[name + ".weight"],
                w[name + ".bias"].flatten(),
                stride=idx,
                padding=1,
            )
        )
    return x


if streaming:
    units = len(x) // 16000 if sys.argv[4] == "--duplex" else 2
    assert units and units * 16000 <= len(x)
    x = F.pad(x[: units * 16000 - 80], (560, 0))
    rows = []
    start = 0
    for i in range(units):
        stop = 16480 + 16000 * i
        if stop - start >= 480000:
            start += 160000
        prefix = features(x[start:stop], stop - start >= 80000)
        if i:
            rows.append(conv(prefix[:, -105:-1])[:, 1:-1])
        else:
            rows.append(conv(prefix[:, :102])[:, :-1])
    x = torch.cat(rows, dim=-1)
else:
    n = (len(x) + 159) // 160
    x = conv(features(F.pad(x, (0, 480000 - len(x))), True)[:, :n])
positions = torch.arange(x.size(-1))
chunks = positions // 50
mask = chunks[None, :] <= chunks[:, None]
if streaming:
    # The convolution needs 52 positions. OpenBMB resets before unit 30.
    groups = chunks // 29
    mask &= groups[None, :] == groups[:, None]
    positions %= 29 * 50
x = x.T + w["encoder.positional_embedding"][positions]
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
