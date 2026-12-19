"""A labelled close-up that shows where to click on the kidney image (names read off by Claude).

  python kidney_guide_v1.py   -> results/other_organs/how_to_draw.png
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "other_organs"
SRC = ROOT / "data/other_organs/wellcome_B0008764/B0008764_mouse_glomerulus.jpg"
PX = 14500 / 2200
BOX, K = (1000, 940, 1700, 1440), 2


def label(draw, at, text, to, font):
    """White box with black text at `at`, red arrow line to the point `to`; no formula."""
    draw.line([at, to], fill=(220, 30, 30), width=4)
    draw.ellipse([to[0] - 8, to[1] - 8, to[0] + 8, to[1] + 8], fill=(220, 30, 30))
    l, t, r, b = draw.multiline_textbbox(at, text, font=font, spacing=4)
    draw.rectangle([l - 8, t - 8, r + 8, b + 8], fill="white", outline=(220, 30, 30), width=3)
    draw.multiline_text(at, text, fill="black", font=font, spacing=4)


def main():
    """Crop BOX at 2x; yellow dots every 160 screen px on the draft line; 500 nm bar = 500/PX*K px."""
    print(f"{datetime.now():%H:%M:%S} start crop={BOX}")
    img = Image.open(SRC).convert("RGB").crop(BOX)
    img = img.resize((img.width * K, img.height * K), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    line = np.array(json.loads((RES / "kidney_lines_by_claude.json").read_text())[1])
    xy = (line - BOX[:2]) * K
    inside = [(x, y) for x, y in xy if 0 < x < img.width and 0 < y < img.height]
    d.line(inside, fill=(255, 212, 0), width=4)
    for x, y in inside[::5]:
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(255, 212, 0), outline="black", width=2)
    font = ImageFont.load_default(size=30)
    mid = inside[len(inside) // 4]
    label(d, (40, 560), "THE MEMBRANE: the dark ribbon.\nClick along its middle,\nlike the yellow dots.",
          mid, font)
    label(d, (760, 40), "little 'teeth': feet of the\nneighbouring cell (not the membrane)",
          (900, 250), font)
    label(d, (700, 820), "inside of the next cell:\nsmooth grain (not the membrane)", (560, 640), font)
    bar = 500 / PX * K
    d.rectangle([img.width - bar - 70, img.height - 90, img.width - 20, img.height - 20], fill="white")
    d.rectangle([img.width - bar - 45, img.height - 42, img.width - 45, img.height - 30], fill="black")
    d.text((img.width - 45 - bar / 2, img.height - 52), "500 nm (half a thousandth of a mm)"
           if bar > 500 else "500 nm", fill="black", anchor="ms", font=ImageFont.load_default(size=26))
    img.save(RES / "how_to_draw.png")
    print(f"{datetime.now():%H:%M:%S} end -> how_to_draw.png")


if __name__ == "__main__":
    main()
