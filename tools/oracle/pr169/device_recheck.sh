#!/usr/bin/env bash
# Re-check the EmbeddingGemma-2 device path on a host with a real GPU.
#
# TODO-107 asks for exactly this: the CPU path got faster (the vision tower's
# attention 8.50 s -> 4.54 s, the FFN activation onto the pool), so the
# device path's advantage has to be re-measured on a host with a real GPU.
# Every device number recorded so far comes from either lavapipe (this
# repository's own box, where `--compute vulkan` is *slower* than the CPU) or
# from a different machine, and a number from another machine may not be quoted
# as this machine's number.
#
# The script reports, on this host only:
#   1. the wall time of one 768x768 image under --compute cpu / auto / vulkan
#   2. the final media embedding's CPU-vs-device relative L2 (both against the
#      automatic policy and against the strict device mode)
#   3. every tower's CPU-vs-device relative L2 (the attention's reduction
#      contract delta: the shader's compensated `add_pair` sum against the
#      CPU's F32 FMA accumulation; the text tower's numbers also carry the
#      device's F16 matmul rounding the activations)
#
# usage: device_recheck.sh MODEL_GGUF [IMAGE] [ROUNDS]
#
#   MODEL_GGUF  the EmbeddingGemma-2 GGUF (a single file, no mmproj)
#   IMAGE       a 768x768 PNG; if omitted, one is synthesised
#   ROUNDS      timing rounds per mode (default 3)
#
# The numbers to compare against are in docs/develop/TODO.md (TODO-107) and
# tools/oracle/pr169/README.md.
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../../.." && pwd)
cd "$repo_root"

model=${1:-}
image=${2:-}
rounds=${3:-3}

if [ -z "$model" ]; then
    echo "usage: $0 MODEL_GGUF [IMAGE] [ROUNDS]" >&2
    exit 2
fi
if [ ! -f "$model" ]; then
    echo "the model file does not exist: $model" >&2
    exit 2
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ -z "$image" ]; then
    image=$work/eg2_768.png
    python3 - "$image" <<'PY'
"""Write a deterministic 768x768 PNG without any third-party module."""
import struct
import sys
import zlib

width = height = 768
rows = bytearray()
for y in range(height):
    rows.append(0)  # filter type 0
    for x in range(width):
        rows.extend(((x * 37 + y * 17) % 256, (x * 11) % 256, (y * 29) % 256))


def chunk(kind, payload):
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(bytes(rows), 6))
png += chunk(b"IEND", b"")
with open(sys.argv[1], "wb") as handle:
    handle.write(png)
PY
fi

echo "== building (release-fast, vulkan) =="
cargo build --profile release-fast --features vulkan --bin rust-model-inference
bin=target/release-fast/rust-model-inference

threads=${RMI_THREADS:-8}

# The wall time on a busy box swings by more than 10%, so every round runs the
# three modes in a different order and the report keeps the minimum and the
# median. A single run in a fixed order is not a measurement.
modes="cpu auto vulkan"
declare -A samples
for mode in $modes; do samples[$mode]=""; done

run_mode() {
    "$bin" --model "$model" --embedding --image "$image" \
        --embedding-output summary --threads "$threads" --compute "$1" 2>/dev/null |
        grep -oE '[0-9]+ms' | tail -1 | grep -oE '[0-9]+'
}

echo "== timing $rounds round(s) per mode =="
for round in $(seq 1 "$rounds"); do
    if [ $((round % 2)) -eq 1 ]; then
        order=$modes
    else
        order="vulkan auto cpu"
    fi
    for mode in $order; do
        ms=$(run_mode "$mode")
        if [ -z "$ms" ]; then
            echo "  $mode produced no timing line" >&2
            exit 1
        fi
        samples[$mode]="${samples[$mode]} $ms"
        echo "  round $round: $mode ${ms}ms"
    done
done

echo
echo "== wall time (minimum / median over $rounds rounds) =="
for mode in $modes; do
    echo "$mode ${samples[$mode]}" | python3 -c '
import statistics
import sys
mode, values = sys.stdin.read().split()
numbers = [int(v) for v in values.split()]
print(f"{mode:8} min {min(numbers) / 1000:6.2f} s   median {statistics.median(numbers) / 1000:6.2f} s")
'
done

echo
echo "== the final media embedding under each mode =="
for mode in $modes; do
    "$bin" --model "$model" --embedding --image "$image" \
        --embedding-output raw --threads "$threads" --compute "$mode" 2>/dev/null |
        sed -n 's/^embedding_raw: //p' >"$work/$mode.txt"
    if [ ! -s "$work/$mode.txt" ]; then
        echo "  $mode produced no embedding" >&2
        exit 1
    fi
done

python3 - "$work" <<'PY'
"""Relative L2 between the media embeddings of the three modes."""
import pathlib
import sys

work = pathlib.Path(sys.argv[1])


def load(name):
    values = [float(v) for v in (work / f"{name}.txt").read_text().split()]
    if not values:
        raise SystemExit(f"{name}: no values")
    return values


def relative_l2(actual, expected):
    difference = sum((a - b) ** 2 for a, b in zip(actual, expected))
    norm = sum(b * b for b in expected)
    return (difference / norm) ** 0.5 if norm else 0.0


cpu = load("cpu")
for mode in ("auto", "vulkan"):
    other = load(mode)
    if len(other) != len(cpu):
        raise SystemExit(f"{mode}: {len(other)} dims against {len(cpu)}")
    print(f"cpu vs {mode:7}: relative L2 {relative_l2(other, cpu):.8f}")
PY

echo
echo "== the towers' CPU-vs-device relative L2 =="
echo "(the attention's reduction contract: the shader's compensated add_pair"
echo " sum against the CPU's F32 FMA accumulation; the text tower's numbers"
echo " also carry the device's F16 matmul rounding the activations, TODO-060)"
RMI_EMBEDDINGGEMMA_2="$model" cargo test --profile release-fast --features vulkan \
    --test embeddinggemma_2_device_parity -- --nocapture 2>&1 |
    grep -E "tower device vs cpu|text tower across the window|test result"

cat <<'EOF'

== what to compare this against ==
  docs/develop/TODO.md (TODO-107) and tools/oracle/pr169/README.md hold the
  recorded numbers; they were measured on a *different* host, so they are not
  this host's numbers. What this host's numbers have to reproduce is the
  *ordering* and the *ratios*:

    - the device path is still the media path's main ground (the CPU vision
      tower's attention is now 4.54 s over 16 layers, so the device's relative
      advantage grew, it did not shrink);
    - the tower's CPU-vs-device relative L2 stays in the 1e-5 range (the
      lavapipe measurement is 6.31e-6, the recorded real-GPU one 8.58e-6);
    - the text tower's stays in the 1e-2 range (7.74e-3 over 260 tokens,
      9.03e-3 over 1108) and the audio tower's in the 1e-6 range (1.53e-6 over
      a 2 s clip; it was 1.14e-6 before the strict device mode also took the
      small projections, so the mode matters for this number);
    - the media embedding's CPU-vs-device relative L2 stays around 1e-2 (it is
      dominated by the device's F16 matmul rounding the activations, TODO-060,
      not by the attention). It is *input dependent*: 6.3e-3 over a smooth
      image, 3.2e-2 over a high-frequency one, so a single number is not a
      bound;
    - the *ordering* of the three modes depends on the device, and that is the
      point of running this on a real GPU: on this box's Intel iGPU the
      device modes are slower than the CPU (the image path 22.8 s against
      12.4 s) because one dispatch costs about 22 ms there, while a discrete
      GPU's submission costs about 20 us. On a discrete GPU the device mode
      should be the fastest.

  If any of the three does not hold, the difference has to be attributed to a
  specific kernel before it is recorded.

  On a host whose only device is an integrated GPU (or lavapipe, which
  emulates the GPU on the CPU), the device modes can be slower than the CPU by
  construction -- one dispatch costs about 22 ms on this box's iGPU -- so the
  ordering check only applies to a host with a discrete GPU; the relative L2
  numbers are meaningful on any of them.
EOF
