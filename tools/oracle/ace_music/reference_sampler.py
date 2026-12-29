"""The pinned reference for the DiT's noise and its flow samplers.

Two upstream files are transcribed here, verbatim in their arithmetic:

* ``acemusic/backend/pytorch/dit_noise.py`` -- the seeded noise. The upstream
  itself transcribes MLX v0.32.5's Threefry2x32-20 counter
  (``mlx/random.cpp`` and ``mlx/backend/cpu/threefry.cpp``), and this script
  transcribes that transcription.
* ``acemusic/backend/pytorch/dit_sampling.py`` -- the flow samplers: the time
  grid, Euler, Adams-Bashforth-3 and the midpoint variant.

Both are pure functions of their arguments, so the engine's ports can be
compared against this script without the DiT itself: the noise is a table of
float32 values, the samplers are an ODE integration over a caller-supplied
velocity.

```sh
python tools/oracle/ace_music/reference_sampler.py --emit
python tools/oracle/ace_music/reference_sampler.py --dump-noise /tmp/noise.bin --frames 4 --seed 42
```
"""

from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Callable

import numpy as np
import torch


# --- the seeded noise -----------------------------------------------------


def seeded_noise(frames: int, seed: int) -> torch.Tensor:
    """The upstream's ``dit_noise.seeded_noise``: Threefry2x32, then normal.

    The counter is MLX's split one: two halves of ``frames * 128 / 2`` words,
    each advanced by the same twenty rounds, then the halves are concatenated
    and turned into normals through the inverse error function.
    """
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)

    # These rounded endpoints match mlx.random.normal with a float32 output.
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0**-32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2**0.5)
    return normal.reshape(frames, 128)


# --- the flow samplers ----------------------------------------------------


def euler_times(steps: int, shift: float) -> torch.Tensor:
    """Euler node times fp32 ``[steps + 1]`` from t = 1 down to t = 0."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def euler_sample(
    predict: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    noise: torch.Tensor,
    times: torch.Tensor,
) -> torch.Tensor:
    """Integrate the flow ODE from ``times[0]`` (= 1) to ``times[-1]`` (= 0)."""
    x0 = torch.zeros_like(noise)
    eps = noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1 - time) * velocity
    return x0


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Weights ``w_j`` of the polynomial extrapolation over ``[end, start]``."""
    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


def ab3_sample(
    predict: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    noise: torch.Tensor,
    times: torch.Tensor,
) -> torch.Tensor:
    """Integrate the flow ODE from ``times[0]`` to ``times[-1]`` with AB3."""
    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    x0 = torch.zeros_like(noise)
    eps = noise
    history: list[tuple[float, torch.Tensor]] = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).to(torch.float32)
        history = [(time, velocity), *history[:2]]
        if index == 0:
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).to(torch.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(
                weight * value for weight, (_, value) in zip(weights, history, strict=True)
            )
        x0 = state - time * increment
        eps = state + (1 - time) * increment
    return x0


def flow_sample(
    sampler: str,
    predict: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    noise: torch.Tensor,
    steps: int,
    shift: float,
) -> torch.Tensor:
    """Sample one chunk's flow ODE with exactly ``steps`` network forwards."""
    if sampler not in ("euler", "ab3", "midpoint"):
        raise ValueError(f"unknown flow sampler {sampler!r}")
    if sampler == "ab3" and steps < 2:
        raise ValueError(f"the {sampler} sampler needs steps >= 2, got {steps}")
    if sampler == "midpoint":
        if steps % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        times = euler_times(steps // 2, shift).tolist()
        x0, eps = torch.zeros_like(noise), noise
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            middle = predict(
                state - start * first, state + (1 - start) * first, (start + end) / 2
            ).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, noise, euler_times(steps, shift))
    return ab3_sample(predict, noise, euler_times(steps - 1, shift))


# --- the fixed velocity the sampler's constants are pinned against --------


def linear_velocity(x0: torch.Tensor, eps: torch.Tensor, time: float) -> torch.Tensor:
    """A velocity that only depends on the state and the time, elementwise.

    The sampler's arithmetic (the weighted sums, the step sizes, the order the
    history is kept in) is what the constants pin, so the velocity has to be
    exactly reproducible and free of any model: ``0.5 * x0 - 0.25 * eps + t``.
    """
    return 0.5 * x0 - 0.25 * eps + time


def f32_bits(values: list[float]) -> list[int]:
    """The float32 bit pattern of every value, as an unsigned integer."""
    return [struct.unpack("<I", struct.pack("<f", value))[0] & 0xFFFF_FFFF for value in values]


def rust_array(name: str, values: list[float]) -> str:
    """A Rust ``[u32; N]`` constant holding the float32 bits of ``values``."""
    body = ", ".join("0x%08x" % bits for bits in f32_bits(values))
    lines = []
    current = "       "
    for piece in body.split(", "):
        if len(current) + len(piece) + 2 > 96:
            lines.append(current.rstrip())
            current = "       "
        current += piece + ", "
    lines.append(current.rstrip().rstrip(","))
    return f"    const {name}: [u32; {len(values)}] = [\n" + "\n".join(lines) + "\n    ];\n"


def emit() -> None:
    """Print the Rust constants the engine's tests are pinned against."""
    print("/// The upstream's seeded noise for one frame and seed 42.")
    print(rust_array("NOISE_F32", seeded_noise(1, 42).flatten().tolist()))

    print("/// The Euler time grid for fifty steps at the release's shift of one.")
    print(rust_array("TIMES_50", euler_times(50, 1.0).tolist()))

    print("/// The Euler time grid for eight steps at a shift of 2.5.")
    print(rust_array("TIMES_8_SHIFT", euler_times(8, 2.5).tolist()))

    noise = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3) / 8.0 - 0.25
    for sampler, steps in (("euler", 8), ("ab3", 8), ("midpoint", 8)):
        result = flow_sample(sampler, linear_velocity, noise, steps, 1.0)
        print(f"/// The {sampler} sampler's state after {steps} steps on the fixed velocity.")
        print(rust_array(f"SAMPLE_{sampler.upper()}", result.flatten().tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="print the Rust constants")
    parser.add_argument("--dump-noise", help="write the float32 noise rows to this path")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.emit:
        emit()
    if args.dump_noise:
        noise = seeded_noise(args.frames, args.seed)
        noise.numpy().astype("<f4").tofile(args.dump_noise)
        print(f"wrote {args.frames} x 128 float32 values to {args.dump_noise}")


if __name__ == "__main__":
    main()
