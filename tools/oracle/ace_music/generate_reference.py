"""Generate the pinned torch reference vectors for the ACE-Music engine.

The upstream's ``initial_state`` table is generated at run time, so the
engine has to reproduce torch's random stream.  This script produces the
reference values the Rust tests compare against.

```bash
python tools/oracle/ace_music/generate_reference.py
```

It rewrites the ``RANDN_F32`` / ``STATE_F32`` / ``STATE17_F32`` /
``STATE_F32_AVX2`` constants in ``src/models/ace_music/state.rs`` and prints
the torch version it ran against.

torch has two implementations of the Box-Muller transform it uses for
``randn``: the portable scalar one and an AVX2 one whose ``log`` and
``sin``/``cos`` are polynomial approximations.  The upstream's table is
therefore hardware-path dependent, so the script pins the portable path with
``ATEN_CPU_CAPABILITY=default`` and writes the AVX2 table next to it as the
measured deviation.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path

# The portable transform has to be selected before torch picks its kernel.
os.environ["ATEN_CPU_CAPABILITY"] = "default"

import torch  # noqa: E402  (the environment has to be set first)

ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / "src" / "models" / "ace_music" / "state.rs"


def f32_bits(tensor: torch.Tensor) -> list[int]:
    """The float32 bit patterns of a tensor, row by row."""
    flat = tensor.reshape(-1).contiguous()
    # `view(torch.int32)` is signed; the Rust side wants the unsigned pattern.
    return [int(value) & 0xFFFF_FFFF for value in flat.view(torch.int32)]


def rust_array(name: str, values: list[int]) -> str:
    lines = [f"    const {name}: [u32; {len(values)}] = ["]
    for start in range(0, len(values), 8):
        chunk = values[start : start + 8]
        lines.append("        " + " ".join(f"0x{value:08x}," for value in chunk))
    lines.append("    ];")
    return "\n".join(lines)


def portable_tables() -> dict[str, list[int]]:
    """The tables the portable transform produces."""
    generator = torch.Generator().manual_seed(42)
    randn = torch.randn(64, dtype=torch.float32, generator=generator)

    generator = torch.Generator().manual_seed(42)
    state = torch.randn(32, 8, dtype=torch.float32, generator=generator) / math.sqrt(8)

    generator = torch.Generator().manual_seed(42)
    tail = torch.randn(17, 8, dtype=torch.float32, generator=generator) / math.sqrt(8)

    return {
        "RANDN_F32": f32_bits(randn),
        "STATE_F32": f32_bits(state),
        "STATE17_F32": f32_bits(tail),
    }


def avx2_table() -> list[int]:
    """The same table the AVX2 transform produces, in a child process."""
    environment = dict(os.environ)
    environment.pop("ATEN_CPU_CAPABILITY", None)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--avx2"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("AVX2 "):
            return [int(value, 16) for value in line.split()[1:]]
    raise SystemExit(f"the child process printed no AVX2 table:\n{result.stdout}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--avx2":
        generator = torch.Generator().manual_seed(42)
        state = torch.randn(32, 8, dtype=torch.float32, generator=generator) / math.sqrt(8)
        print("AVX2 " + " ".join(f"{value:08x}" for value in f32_bits(state)))
        return

    print(f"torch {torch.__version__} (ATEN_CPU_CAPABILITY=default)")

    tables = portable_tables()
    tables["STATE_F32_AVX2"] = avx2_table()

    source = TARGET.read_text(encoding="utf-8")
    for name, values in tables.items():
        pattern = re.compile(rf"    const {name}: \[u32; \d+\] = \[.*?\n    \];", re.S)
        if not pattern.search(source):
            raise SystemExit(f"{name} not found in {TARGET}")
        source = pattern.sub(lambda _: rust_array(name, values), source, count=1)
    TARGET.write_text(source, encoding="utf-8")
    print(f"rewrote {TARGET}")


if __name__ == "__main__":
    main()
