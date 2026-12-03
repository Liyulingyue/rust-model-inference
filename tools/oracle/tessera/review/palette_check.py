#!/usr/bin/env python3
"""核对 Tessera 调色板语义（评审中断的那一项）。

GGUF 里 ne = [3, 512]，ne0(=3) 最快变化 → 第 i 项 = data[3i..3i+3]（Rust 侧 chunks_exact(3) 同理）。
这里按 [512, 3] 读。

三件事：
1. 存的 palette_lab 是否等于对 palette_rgb 现算的 OKLab
   （Rust 的 initial_canvas 用「现算」，作者参考用 palette.lab）；
2. 「现算最近邻」与「用存的 lab 最近邻」是否给出同一个 id；
3. 边界：alpha 127/128、不透明黑、以及「指定 id 是否原样保留」。
"""
import sys
import numpy as np
import gguf

GGUF = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/liyulingyue/Codes/rust-model-inference/models/tessera-small/tessera-small-f16.gguf"

reader = gguf.GGUFReader(GGUF, "r")


def tensor(name):
    for cand in reader.tensors:
        if cand.name == name:
            ne = [int(x) for x in cand.shape]
            return np.array(cand.data, dtype=np.float32).reshape([ne[1], ne[0]])
    raise KeyError(name)


def rust_oklab(rgb255):
    """照抄 src/models/tessera/palette.rs 的 oklab()：f64 算，最后 cast f32。"""
    c = np.asarray(rgb255, dtype=np.float64) / 255.0
    s = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = s[..., 0], s[..., 1], s[..., 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    out = np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s_,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s_,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s_,
    ], axis=-1)
    return out.astype(np.float32)


rgb = tensor("palette_rgb")      # [512, 3]
lab = tensor("palette_lab")      # [512, 3]
print(f"palette_rgb {rgb.shape}   palette_lab {lab.shape}")
print(f"透明项 id0 = {rgb[0]}    id1 = {rgb[1]}    id15 = {rgb[15]}")

# ── ① 存的 lab vs 现算 ──
calc = rust_oklab(rgb)
diff = np.abs(calc - lab)
print()
print("① 存的 palette_lab vs 对 palette_rgb 现算的 OKLab")
print(f"   最大绝对差 {diff.max():.3e}   平均 {diff.mean():.3e}   "
      f"→ {'一致' if diff.max() < 1e-4 else '不一致'}")

# ── ② 两套最近邻 ──
opaque_calc = calc[1:512].astype(np.float64)
opaque_stored = lab[1:512].astype(np.float64)


def nearest(point, table):
    d = ((table - point) ** 2).sum(axis=1)
    return int(np.argmin(d)) + 1


def nearest_calc(rgba):
    return nearest(rust_oklab(np.array(rgba, dtype=np.float64))[0].astype(np.float64), opaque_calc)


def nearest_stored(rgba):
    return nearest(rust_oklab(np.array(rgba, dtype=np.float64))[0].astype(np.float64), opaque_stored)


rng = np.random.default_rng(0)
probes = rng.integers(0, 256, size=(4000, 3))
ids_calc = np.array([nearest_calc(c) for c in probes])
ids_stored = np.array([nearest_stored(c) for c in probes])
dis = np.nonzero(ids_calc != ids_stored)[0]
print()
print("② 「现算 OKLab 最近邻」vs 「用存的 lab 最近邻」")
print(f"   随机 4000 个 RGB：分歧 {len(dis)} 个")
for i in dis[:8]:
    c = tuple(int(x) for x in probes[i])
    print(f"      RGB{c} → 现算 id {ids_calc[i]} (rgb {rgb[ids_calc[i]]}) / "
          f"存lab id {ids_stored[i]} (rgb {rgb[ids_stored[i]]})")

# ── ③ 边界 ──
print()
print("③ 边界语义")
print(f"   不透明黑 (0,0,0)   → 现算 id {nearest_calc((0,0,0))}  rgb {rgb[nearest_calc((0,0,0))]}")
print(f"   纯白 (255,255,255) → 现算 id {nearest_calc((255,255,255))}  rgb {rgb[nearest_calc((255,255,255))]}")
black_ids = [i for i in range(512) if tuple(rgb[i]) == (0, 0, 0)]
print(f"   调色板里纯黑所在的 id: {black_ids}（id 0 是透明占位）")
print(f"   id 15 = {rgb[15]}  → 用它的 rgb 反查得 id {nearest_calc(tuple(int(x) for x in rgb[15]))}"
      f"（应等于 15 才说明「按 RGB 反查」自洽）")
for i in range(1, 512):
    if nearest_calc(tuple(int(x) for x in rgb[i])) != i:
        print(f"   ⚠ id {i} 的 rgb {rgb[i]} 反查得到 {nearest_calc(tuple(int(x) for x in rgb[i]))}")
        break
else:
    print("   id 1..511 的 rgb 全部自洽（反查即自身）")
print(f"   id 1..511 颜色是否唯一: {len(set(map(tuple, rgb[1:512].astype(int))))} / 511")

# ── ④ 与作者 srgb_to_oklab 对照 ──
print()
print("④ 与作者 srgb_to_oklab 的对照")
try:
    sys.path.insert(0, "/home/liyulingyue/Codes/rust-model-inference/models/tessera-small/oracle")
    from tessera.palette import srgb_to_oklab
    auth = srgb_to_oklab(probes.astype(np.float64)).astype(np.float64)
    id_auth_calc = np.argmin(((opaque_calc[None] - auth[:, None]) ** 2).sum(axis=2), axis=1) + 1
    id_auth_stored = np.argmin(((opaque_stored[None] - auth[:, None]) ** 2).sum(axis=2), axis=1) + 1
    print(f"   作者 oklab + 现算 lab  vs Rust 规则：分歧 {int((id_auth_calc != ids_calc).sum())} / 4000")
    print(f"   作者 oklab + 存的 lab  vs Rust 规则：分歧 {int((id_auth_stored != ids_calc).sum())} / 4000")
    print(f"   作者 oklab + 存的 lab  vs 用存lab最近邻：分歧 {int((id_auth_stored != ids_stored).sum())} / 4000")
except Exception as e:
    print(f"   跳过（作者模块导入失败）：{type(e).__name__}: {e}")
