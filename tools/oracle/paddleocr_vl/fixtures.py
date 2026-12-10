"""Make release-independent OCR fixtures using a supplied TrueType font."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("font", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    samples = (
        ("ocr", (448, 252), ("INVOICE 2026", "Total: $42.50")),
        ("resize", (441, 251), ("INVOICE 2026", "Total: $42.50")),
        ("formula", (448, 252), ("E = mc²",)),
        ("seal", (448, 252), ("APPROVED",)),
        ("spotting", (224, 126), ("HELLO", "WORLD")),
        ("table", (448, 252), ("Item       Qty", "Apple       2", "Pear        5")),
        ("chart", (448, 252), ("Counts", "A: 2     B: 4")),
    )
    for name, size, lines in samples:
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(args.font, min(42, size[0] // 8))
        for row, text in enumerate(lines):
            draw.text((size[0] // 16, size[1] // 8 + row * (font.size + 10)), text, "black", font=font)
        if name == "table":
            for y in range(28, 186, 52):
                draw.line((20, y, 420, y), fill="black", width=2)
        if name == "chart":
            draw.rectangle((48, 150, 106, 220), fill="#274e75")
            draw.rectangle((160, 104, 218, 220), fill="#9c341a")
        image.save(args.output / f"{name}.png")


if __name__ == "__main__":
    main()
