"""One outside test: the ruler and the fingerprint on a mouse KIDNEY image (not lung).

Image: Wellcome Collection B0008764, "Mouse renal glomerulus", Lauren Holden, CC BY 4.0.
Scale: the author's "image is 14.5 micrometers in length" over 2200 px -> 6.59 nm per pixel.
The lines were placed BY CLAUDE (an AI, not an expert) along the dark band and then snapped to
the darkest point within +/- 12 px of each. They are a draft to be checked by eye.

  python kidney_try_v1.py   -> results/other_organs/
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import find_membrane  # noqa: E402  (imports sklearn before torch)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

import app_logic as logic  # noqa: E402
import core  # noqa: E402
import prototypes as P  # noqa: E402
from profile_check import OUT  # noqa: E402

SRC = OUT.parent / "data/other_organs/wellcome_B0008764/B0008764_mouse_glomerulus.jpg"
RES = OUT / "other_organs"
PX = 14500 / 2200
# clicked on two close-ups drawn at 1.2x, origins (200, 250) and (900, 950)
TOP = [(135, 122), (200, 110), (290, 95), (380, 100), (480, 103), (580, 97), (680, 108), (780, 118),
       (880, 118), (950, 140), (1000, 185), (1030, 240), (1045, 310), (1050, 390), (1075, 460),
       (1110, 520), (1160, 565), (1220, 590)]
BOTTOM = [(40, 490), (110, 420), (170, 370), (195, 300), (210, 240), (260, 195), (330, 160),
          (420, 135), (500, 150), (580, 180), (650, 225), (720, 270), (780, 330), (840, 400),
          (900, 480), (950, 560), (990, 640)]
RIGHT = [(975, 60), (955, 150), (965, 250), (990, 340), (1040, 420), (1100, 500)]


def snap(img, pts, step=12, reach=12):
    """Draft line: the clicked polyline resampled every `step` px; each point q with unit normal n
    moves to q + t* n,  t* = argmin over |t| <= reach of G3(img)(q + t n)  (G3: Gaussian, 3 px),
    then t* is median-filtered over 5 neighbours."""
    pts = np.asarray(pts, float)
    s = core.arc_length(pts)
    fine = np.r_[np.arange(0, s[-1], step), s[-1]]
    q = np.c_[np.interp(fine, s, pts[:, 0]), np.interp(fine, s, pts[:, 1])]
    d = np.gradient(q, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.hypot(*d.T)[:, None]
    smooth = ndi.gaussian_filter(img, 3)
    t = np.arange(-reach, reach + 1)
    best = []
    for p, nv in zip(q, n):
        xy = p + t[:, None] * nv
        best.append(t[np.argmin(ndi.map_coordinates(smooth, [xy[:, 1], xy[:, 0]], order=1))])
    best = ndi.median_filter(np.array(best, float), 5, mode="nearest")
    return q + best[:, None] * n


def log(msg):
    """time + message -> stdout and results/other_organs/kidney_try.log; no formula."""
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(RES / "kidney_try.log", "a") as f:
        f.write(line + "\n")


def main():
    """Draft lines, overlay, ruler, mean profile, fingerprint, and what the detector does here."""
    RES.mkdir(exist_ok=True)
    log(f"start {SRC.name} px={PX:.3f} nm {logic.APP_VERSION} {core.VERSION}")
    img = np.asarray(Image.open(SRC).convert("L"), float)
    lines = [snap(img, np.array(pts) / 1.2 + origin) for pts, origin in
             ((TOP, (200, 250)), (BOTTOM, (900, 950)), (RIGHT, (900, 950)))]
    (RES / "kidney_lines_by_claude.json").write_text(json.dumps([l.round(1).tolist() for l in lines]))
    pic = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(pic)
    for l in lines:
        d.line([tuple(p) for p in l], fill=(255, 212, 0), width=3)
    pic.save(RES / "kidney_lines.png")
    r = core.measure_lines(img, PX, lines)
    used = r["used"]
    mean = r["strip"].mean(axis=1)
    x = r["x_nm"]
    log(f"ruler: {r['n_used']} of {len(used)} read; median {r['median_sep_nm']:.0f} nm; "
        f"IQR {r['iqr_nm']:.0f} nm")
    log(f"mean profile over ALL positions: darkest at {x[np.argmin(mean)]:.0f} nm from the line")

    fig = Figure(figsize=(11, 6.5), layout="constrained")
    a, b = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1])
    a.imshow(r["strip"].T, cmap="gray", aspect="auto", extent=[x[0], x[-1], len(used), 0])
    a.set_ylabel("position along the line")
    a.set_title("The membrane straightened out: one row per place", loc="left")
    b.plot(x, mean, color=logic.BLUE, lw=2, label="average brightness across the membrane")
    lo, hi = float(np.median(r["t_left_nm"][used])), float(np.median(r["t_right_nm"][used]))
    for v, label in ((lo, "where the ruler put its two 'lines' (median)"), (hi, None)):
        b.axvline(v, color=logic.ORANGE, lw=2, ls="--", label=label)
    b.set_xlabel("distance across the membrane (nm); 0 = the drawn line")
    b.set_ylabel("brightness (low = dark)")
    b.legend(frameon=False, fontsize=9)
    logic._plain(b)
    fig.savefig(RES / "kidney_profile.png", dpi=130)

    note = "author's statement: image is 14.5 µm long"
    page = P.fingerprint_figure(img, r, "file: Wellcome B0008764, mouse KIDNEY (L. Holden, CC BY 4.0)",
                                "placed by Claude (AI), not by an expert", note)
    page.text(0.06, 0.012, "OUTSIDE TEST, DO NOT QUOTE THE NUMBERS: this membrane is one dark band, "
              "not two lines; see report_kidney.md.", fontsize=8, color="#a63b0c")
    (RES / "fingerprint_kidney.png").write_bytes(P.figure_bytes(page))

    import other_membranes as O
    centred = [O.centre_on_band(img, PX, l) for l in lines]
    rb = core.measure_lines(img, PX, centred)
    b = O.band_width(img, rb)
    (RES / "band_page_kidney.png").write_bytes(P.figure_bytes(P.band_page(
        img, rb, b, "file: Wellcome B0008764, mouse KIDNEY (L. Holden, CC BY 4.0)",
        "placed by Claude (AI), not by an expert; centred on the dark band", note)))
    pic3 = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(pic3)
    for g in P.band_groups(rb, b, centred):
        for seg in g["lines"]:
            d.line([tuple(p) for p in seg], fill=g["colour"], width=3)
    pic3.crop((1000, 940, 1700, 1440)).resize((1400, 1000), Image.LANCZOS).save(RES / "kidney_band_edges.png")
    log(f"band width: median {np.median(b['width'][b['used']]):.0f} nm, read {b['used'].mean():.2f}")

    found, sec = find_membrane.propose(img, PX, "11")
    pic2 = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(pic2)
    for l in found:
        d.line([tuple(p) for p in l], fill=(178, 102, 255), width=4)
    pic2.save(RES / "kidney_detector.png")
    total = sum(core.arc_length(l)[-1] for l in found) * PX / 1000 if found else 0.0
    log(f"lung-trained detector: {len(found)} pieces, {total:.1f} um in {sec:.1f} s")
    log("end -> kidney_lines.png, kidney_profile.png, fingerprint_kidney.png, kidney_detector.png")


if __name__ == "__main__":
    main()
