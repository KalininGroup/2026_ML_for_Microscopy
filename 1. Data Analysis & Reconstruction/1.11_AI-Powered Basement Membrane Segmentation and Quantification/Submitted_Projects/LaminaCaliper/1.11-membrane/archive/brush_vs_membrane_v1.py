"""Picture for one question: does the painted band's width follow the membrane?

One crop per TRAIN image, all at the same scale (1 um), centred on the longest painted stroke
(chosen by the mask alone). The band is drawn as its OUTLINE, so the tissue stays visible.
  python brush_vs_membrane_v1.py  -> results/prototypes/brush_vs_membrane.png, .csv
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import app_logic as logic  # noqa: E402
import core  # noqa: E402
import prototypes as P  # noqa: E402

# results/brush/report_brush_and_third_line.md: width across the stroke, px
BRUSH_PX = {"11": 14, "17": 14, "26": 27.3, "28": 27.3, "38": 14}
ORDER = ("17", "26", "38", "11", "28")          # by pixel size, small and large brush next to each other
SIZE, FOV_NM = 520, 1000.0


def panel(number):
    """Crop of side 1000 nm around the middle of the longest stroke; outline = mask minus its
    erosion by one screen pixel. Returns (picture, brush nm = brush px * p, median SEPARATION,
    median light zone, px), along the middle of the marking.  Light zone = the space between the
    inner edges of the two dark lines: s - (F_L + F_R) / 2, F = full width at half depth."""
    path = next(p for p in logic.list_marked() if f"_{number}_" in p.name)
    img, px, _, mask, _ = logic.load_marked(path.name, path.read_bytes(), str(path.parent))
    lines = logic.skeleton_lines(mask)
    longest = max(lines, key=lambda l: core.arc_length(l)[-1])
    cx, cy = longest[len(longest) // 2]
    side = int(round(FOV_NM / px))
    r0 = int(np.clip(cy - side / 2, 0, img.shape[0] - side))
    c0 = int(np.clip(cx - side / 2, 0, img.shape[1] - side))
    grey = Image.fromarray(logic.to_8bit(img)[r0:r0 + side, c0:c0 + side]).resize((SIZE, SIZE), Image.BICUBIC)
    band = np.array(Image.fromarray(mask[r0:r0 + side, c0:c0 + side].astype(np.uint8) * 255)
                    .resize((SIZE, SIZE), Image.BILINEAR)) > 127
    out = np.repeat(np.array(grey)[:, :, None], 3, axis=2)
    out[band & ~ndi.binary_erosion(band, iterations=2)] = (0, 230, 90)
    r = core.measure_lines(img, px, lines)
    u, f = r["used"], r["fit"]
    inner = float(np.median(r["sep_nm"][u] - (f["fwhm_left"][u] + f["fwhm_right"][u]) / 2))
    return Image.fromarray(out), BRUSH_PX[number] * px, r["median_sep_nm"], inner, px


def main():
    """Five panels in a row of 3 + 2, each with its two numbers; a 200 nm bar on every panel."""
    print(f"{datetime.now():%H:%M:%S} start images={ORDER} fov={FOV_NM} nm")
    font, big = ImageFont.load_default(size=19), ImageFont.load_default(size=24)
    W, H, head = SIZE, SIZE + 80, 70
    sheet = Image.new("RGB", (3 * W + 40, head + 2 * H + 20), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 14), "Green outline: the doctor's painted band. All five crops show the same "
           "1000 x 1000 nm.", fill="black", font=big)
    rows = []
    for k, number in enumerate(ORDER):
        pic, brush, sep_nm, inner, px = panel(number)
        x, y = 10 + (k % 3) * (W + 10), head + (k // 3) * (H + 10)
        d.text((x, y), f"TEM {number}  ({px:.2f} nm per pixel)", fill="black", font=big)
        d.text((x, y + 30), f"brush {brush:.0f} nm  |  light zone {inner:.0f} nm  |  line to line {sep_nm:.0f} nm",
               fill="black", font=font)
        sheet.paste(pic, (x, y + 62))
        bar = 200 / FOV_NM * SIZE
        d.rectangle([x + SIZE - bar - 24, y + 62 + SIZE - 40, x + SIZE - 8, y + 62 + SIZE - 8], fill="white")
        d.rectangle([x + SIZE - bar - 16, y + 62 + SIZE - 20, x + SIZE - 16, y + 62 + SIZE - 13], fill="black")
        d.text((x + SIZE - 16 - bar / 2, y + 62 + SIZE - 23), "200 nm", fill="black", anchor="ms",
               font=ImageFont.load_default(size=15))
        rows.append(dict(image=f"TEM {number}", px_nm=round(px, 4), brush_px=BRUSH_PX[number],
                         brush_nm=round(brush, 1), median_separation_nm=round(sep_nm, 1),
                         median_light_zone_nm=round(inner, 1), brush_over_light_zone=round(brush / inner, 2)))
    sheet.save(P.OUT / "brush_vs_membrane.png")
    with open(P.OUT / "brush_vs_membrane.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"{datetime.now():%H:%M:%S} end -> brush_vs_membrane.png, .csv")


if __name__ == "__main__":
    main()
