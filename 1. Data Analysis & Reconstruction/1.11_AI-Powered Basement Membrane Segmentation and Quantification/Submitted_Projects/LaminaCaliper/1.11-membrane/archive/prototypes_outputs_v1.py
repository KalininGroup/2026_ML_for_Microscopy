"""Writes the example outputs of the four prototypes on TEM 38 into results/prototypes/.

Line: the automatic one (detector trained without TEM 38). No training, no random numbers.
  python prototypes_outputs_v1.py
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import find_membrane  # noqa: E402  (imports sklearn before torch)
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import app_logic as logic
import core
import prototypes as P

IMAGE = "38"


def log(msg):
    """time + message -> stdout and results/prototypes/outputs.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line)
    with open(P.OUT / "outputs.log", "a") as f:
        f.write(line + "\n")


def captioned(left, right):
    """Two equal pictures side by side under their captions, plus the one-sentence statement."""
    w, h = left.size
    out = Image.new("RGB", (2 * w + 20, h + 80), "white")
    out.paste(left, (0, 40))
    out.paste(right, (w + 20, 40))
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=20)
    d.text((0, 8), "Doctor's painted band (one width: the brush)", fill="black", font=font)
    d.text((w + 20, 8), "Measured mask (width read from the image)", fill="black", font=font)
    d.text((0, h + 48), "The first width is a tool setting; the second is a measurement.",
           fill="black", font=font)
    return out


def main():
    """mask PNG + side-by-side, continuity CSV + bars, two-map picture, fingerprint PNG + PDF."""
    log(f"start {logic.APP_VERSION} {core.VERSION} image=TEM {IMAGE}")
    path = next(p for p in logic.list_marked() if f"_{IMAGE}_" in p.name)
    img, px, note, mask, _ = logic.load_marked(path.name, path.read_bytes(), str(path.parent))
    lines, _ = find_membrane.propose(img, px, IMAGE)

    m = P.mask_report(img, px, lines, mask)
    (P.OUT / "measured_mask_TEM38.png").write_bytes(P.mask_png(m["mask"]))
    captioned(*P.side_by_side(img, m["mask"], mask, px)).save(P.OUT / "mask_side_by_side_TEM38.png")
    numbers = {k: v for k, v in m.items() if k not in ("mask", "result")}

    r = core.measure_lines(img, px, lines, logic.HALF_WIDTH_NM, logic.STEP_NM)
    c = P.continuity(r)
    with open(P.OUT / "continuity_TEM38.csv", "w") as f:
        f.write("line,first_position_index,positions,start_um_from_first_line_start,length_nm\n")
        for t in c["runs"]:
            f.write(f"{t['line']},{t['first']},{t['count']},{t['start_um']:.4f},{t['length_nm']:.0f}\n")
    u = P.unusual(r)
    P.map_picture(img, r, lines).save(P.OUT / "two_maps_TEM38.png")
    fig = P.fingerprint_figure(img, r, f"file: {path.name}",
                               f"automatic (detector trained without TEM {IMAGE}), not edited", note)
    (P.OUT / "fingerprint_TEM38.png").write_bytes(P.figure_bytes(fig, "png"))
    (P.OUT / "fingerprint_TEM38.pdf").write_bytes(P.figure_bytes(fig, "pdf"))
    f = P.fingerprint(img, r)
    numbers.update(continuity={k: v for k, v in c.items() if k != "runs"},
                   unusual=dict(p5=u["p5"], p95=u["p95"], low=int(u["low"].sum()),
                                high=int(u["high"].sum()), unreadable=int(r["n_rejected"])),
                   fingerprint={k: v for k, v in f.items() if k not in ("curve", "cont")},
                   lines=len(lines), px_nm=px)
    (P.OUT / "numbers_TEM38.json").write_text(json.dumps(numbers, indent=1))
    log(json.dumps(numbers))
    log("end -> measured_mask_TEM38.png, mask_side_by_side_TEM38.png, continuity_TEM38.csv, "
        "two_maps_TEM38.png, fingerprint_TEM38.png/.pdf, numbers_TEM38.json")


if __name__ == "__main__":
    main()
