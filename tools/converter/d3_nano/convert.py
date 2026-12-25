"""Stream the single-file d3.1-nano checkpoint to a standalone GGUF.

python -m tools.converter.d3_nano.convert models/d3.1-nano models/d3.1-nano-q8_0.gguf --type q8_0
"""
import argparse
from pathlib import Path

from tools.converter.d3_turbo.convert import FORMATS, convert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FORMATS, default="bf16")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="bounded parallel K-quant conversion",
    )
    args = parser.parse_args()
    convert(args.model, args.output, args.type, args.workers, architecture="d3_nano")


if __name__ == "__main__":
    main()
