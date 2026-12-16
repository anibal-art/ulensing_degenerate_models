#!/usr/bin/env python3

from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

OUT = Path(
    "decision_tests/results/sedighe_validation"
)

paths = sorted(
    OUT.glob("LC*/comparison_peak.png"),
    key=lambda p: int(p.parent.name[2:]),
)

width = 1200
height = 780
columns = 2
rows = 4
per_page = columns * rows

for start in range(0, len(paths), per_page):

    batch = paths[start:start+per_page]

    canvas = Image.new(
        "RGB",
        (columns*width, rows*height),
        "white",
    )

    for i, path in enumerate(batch):

        img = Image.open(path).convert("RGB")

        img = ImageOps.contain(
            img,
            (width, height),
        )

        x = (i % columns)*width
        y = (i // columns)*height

        canvas.paste(
            img,
            (
                x+(width-img.width)//2,
                y+(height-img.height)//2,
            ),
        )

    filename = OUT / (
        f"mosaic_peak_{start//per_page+1:02d}.jpg"
    )

    canvas.save(filename, quality=95)

    print(filename)

print("Events:", len(paths))
