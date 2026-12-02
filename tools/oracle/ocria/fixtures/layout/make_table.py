"""Render the ruled-table page for the layer-2 end-to-end test.

The page is synthetic and fully deterministic (integer coordinates, no
randomness): a 4-row x 3-column ruled table with a header row, drawn on a
700x500 white canvas. The only machine-dependent input is the font file, taken
from the same candidate list `make_pages.py` uses, so the page regenerates
byte-identically on a box that has the same first candidate (DejaVu on Linux).

The target this page is recorded against is `table.reference.md` next to it:
the pinned LiteParse engine's own Markdown for this page. With a different
font the glyphs change and so can the recognizer's answers (the reference's
`Qty` cell for `Coffee` is a misread `2`), which is why the e2e test asserts
the table structure and the unambiguous words rather than the exact text.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]

#: The page: 700x500, rules 2 px wide.
SIZE = (700, 500)
RULE_W = 2
#: Vertical rules at these x (3 columns), horizontal at these y (4 rows).
RULES_X = (60, 240, 420, 600)
RULES_Y = (80, 124, 168, 212, 256)
#: Cell text, row-major; row 0 is the header.
CELLS = (
    ("Item", "Qty", "Price"),
    ("Coffee", "2", "12.50"),
    ("Bread", "1", "4.20"),
    ("Oil", "1", "8.90"),
)
#: Text offset from the cell's top-left corner, and the font size.
PAD = (14, 12)
FONT_SIZE = 21


def first_existing(paths):
    for path in paths:
        if Path(path).is_file():
            return path
    raise SystemExit(f"no font found in {paths}; pass --font")


def table(font_path: str) -> Image.Image:
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    for x in RULES_X:
        draw.rectangle((x, RULES_Y[0], x + RULE_W - 1, RULES_Y[-1]), fill="black")
    for y in RULES_Y:
        draw.rectangle((RULES_X[0], y, RULES_X[-1], y + RULE_W - 1), fill="black")
    font = ImageFont.truetype(font_path, FONT_SIZE)
    for r, row in enumerate(CELLS):
        for c, text in enumerate(row):
            x = RULES_X[c] + PAD[0]
            y = RULES_Y[r] + RULE_W + PAD[1]
            draw.text((x, y), text, fill="black", font=font)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?",
                        default="tools/oracle/ocria/fixtures/layout/table.png")
    parser.add_argument("--font", help="font file to use")
    args = parser.parse_args()
    font = first_existing([args.font] if args.font else FONT_CANDIDATES)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    image = table(font)
    image.save(out, optimize=True)
    print(f"font: {font}\n{out} {image.size}")


if __name__ == "__main__":
    main()
