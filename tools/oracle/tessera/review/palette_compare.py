#!/usr/bin/env python3
"""把 Rust 的 RGBA→调色板 id 规则与作者实现逐条对照。

作者参考：Palette(colors=GGUF 的 palette_rgb).nearest_index(rgb)
Rust 参考：palette.rs 的 oklab() + 在 palette[1..512] 上取平方距离最小
"""
import sys
import numpy as np
import gguf

sys.path.insert(0, "/home/liyulingyue/Codes/rust-model-inference/models/tessera-small/oracle")
from tessera.palette import Palette, srgb_to_oklab  # noqa: E402

GGUF = "/home/liyulingyue/Codes/rust-model-inference/models/tessera-small/tessera-small-f16.gguf"
reader = gguf.GGUFReader(GGUF, "r")
for cand in reader.tensors:
    if cand.name == "palette_rgb":
        ne = [int(x) for x in cand.shape]
        rgb = np.array(cand.data, dtype=np.float32).reshape([ne[1], ne[0]])
        break
rgb = np.clip(rgb, 0, 255).astype(np.uint8)
print("palette_rgb:", rgb.shape, " id0(透明)=", rgb[0])

pal = Palette(rgb, name="gguf")
print("作者 Palette: size", pal.size, " colors[0]", pal.colors[0], " lab[0]", pal.lab[0])


def rust_oklab(rgb255):
    c = np.asarray(rgb255, dtype=np.float64) / 255.0
    s = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s_,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s_,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s_,
    ], axis=-1).astype(np.float32)


calc = rust_oklab(rgb)                      # [512,3] f32（Rust 口径）
stored = pal.lab.astype(np.float32)         # 作者口径（f32）

print()
print("① 现算 OKLab(f64→f32) vs 作者 lab(f32)")
d = np.abs(calc - stored)
print(f"   最大差 {d.max():.3e}  平均 {d.mean():.3e}")


def rust_nearest(points_rgb):
    pts = rust_oklab(points_rgb).astype(np.float64)
    table = calc[1:512].astype(np.float64)
    dd = ((table[None, :, :] - pts[:, None, :]) ** 2).sum(axis=2)
    return np.argmin(dd, axis=1) + 1


def author_nearest(points_rgb, table):
    pts = srgb_to_oklab(points_rgb).astype(np.float64)
    dd = ((table[None, :, :] - pts[:, None, :]) ** 2).sum(axis=2)
    return np.argmin(dd, axis=1) + 1


rng = np.random.default_rng(0)
probes = rng.integers(0, 256, size=(4000, 3)).astype(np.uint8)

r_calc = rust_nearest(probes)
a_stored = author_nearest(probes, stored[1:512].astype(np.float64))
a_calc = author_nearest(probes, calc[1:512].astype(np.float64))
pa = pal.nearest_index(probes)          # 作者自己的实现（torch）

print()
print("② 最近邻规则一致性（4000 个随机 RGB）")
print(f"   Rust 现算          vs 作者 stored lab : 分歧 {int((r_calc != a_stored).sum())}")
print(f"   Rust 现算          vs 作者 现算 lab : 分歧 {int((r_calc != a_calc).sum())}")
print(f"   作者 nearest_index vs 作者 stored lab : 分歧 {int((pa != a_stored).sum())}")
print(f"   Rust 现算          vs 作者 nearest_index: 分歧 {int((r_calc != pa).sum())}")

print()
print("③ 纯白 / 亮色：调色板里到底有没有白")
white = np.array([[255, 255, 255]], dtype=np.uint8)
labw = srgb_to_oklab(white)[0]
dists = ((stored[1:512].astype(np.float64) - labw[None]) ** 2).sum(axis=1)
order = np.argsort(dists)[:5]
print(f"   白在 OKLab 的最近 5 项（作者口径）:")
for i in order:
    print(f"      id {i+1:3d}  rgb {pal.colors[i+1]}  距离² {dists[i]:.5f}")
L = stored[:, 0]
print(f"   调色板最大 L = {L.max():.4f}（id {int(np.argmax(L))}）  白 L = {labw[0]:.4f}")
print(f"   → 调色板是否含近白色（L>0.9）: {int((L > 0.9).sum())} 项")

print()
print("④ quantize_rgba 与 Rust 规则（含 alpha 阈值）")
rgba = np.concatenate([
    np.array([[255, 255, 255, 255], [0, 0, 0, 255], [0, 0, 0, 127], [0, 0, 0, 128],
              [21, 17, 28, 255], [255, 0, 255, 255]], dtype=np.uint8),
], axis=0)
q = pal.quantize_rgba(rgba, alpha_threshold=128)
for row, qi in zip(rgba, q):
    print(f"   RGBA{list(row)} → 作者 id {qi:3d}   Rust 规则 id "
          f"{rust_nearest(row[None,:3])[0] if row[3] >= 128 else 0}")
