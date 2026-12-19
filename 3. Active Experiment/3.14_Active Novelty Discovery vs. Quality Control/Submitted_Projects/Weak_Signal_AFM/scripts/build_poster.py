# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab>=4.2", "fonttools>=4.50", "Brotli", "pypdf>=5"]
# ///
"""Typeset the landscape poster from the same files that power the demo.

    uv run scripts/build_poster.py

Requires pdftoppm (Poppler) on PATH. Output is one vector page plus a
3200 x 1800 PNG. Original measurements are read from the embedded replay.
"""

import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

from fontTools.ttLib import TTFont as VariableFont
from fontTools.varLib.instancer import instantiateVariableFont
from pypdf import PdfReader
from reportlab.graphics.barcode.qrencoder import QRCode, QRErrorCorrectLevel
from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parents[1]
OUT = root / "docs"
web = "https://tip-or-sample.amineaitelamiri.dev/"
video = "https://youtu.be/5uEEfLgv1oU"
demo = (root / "demo/index.html").read_text()
data = json.JSONDecoder().raw_decode(demo.split("const data = ", 1)[1])[0]
case = data["runs"]["32400"]
tip = case["tip"]
trace = tip["curves"][10]
keys = ("one-off", "patch", "tip")
assert len(trace) == 128 and all(
    case[k]["curves"][:11] == tip["curves"][:11]
    and case[k]["sites"][:11] == tip["sites"][:11]
    for k in keys
)
assert len(data["overview"]) == 2500 and video in demo
curr = [case[k]["traces"]["adaptive"]["currents"] for k in keys]
assert all(p[10] == 2.464 for p in curr)
assert abs(sum(trace[-26:]) / 26 - curr[0][10]) < 0.001
with (root / "experiments/same_reading.csv").open() as f:
    runs = list(csv.DictReader(f))


def group(cause, method="adaptive"):
    samples = [r for r in runs if r["cause"] == cause and r["method"] == method]
    assert len(samples) == 200 and max(int(r["calls"]) for r in samples) <= 50
    return samples


def labels(cause, decision, method="adaptive"):
    return {
        (r["seed"], r["strategy"])
        for r in group(cause, method)
        if r["final_decision"] == decision
    }


before = len(labels("tip", "novelty", "local"))
after = len(labels("tip", "novelty"))
patch = labels("patch", "novelty")
bad = len(labels("one-off", "artifact"))
stops = sum(r["action"] == "stop" for r in group("tip"))
assert patch == labels("patch", "novelty", "local")
assert (before, after, len(patch), bad, stops) == (169, 0, 169, 167, 200)
W, H = 1600, 900
SCALE = 1.44  # 32 x 18 inches, 100 pixels/inch in the PNG
ink, blue, lime, muted, line, bg, white = (
    "#172035",
    "#2449ed",
    "#d6f77a",
    "#5b6375",
    "#dfe3ed",
    "#f5f6f9",
    "#ffffff",
)
assert all(v in demo for v in (blue, ink, lime, muted, line, bg))


def fonts(tmp):
    for wt in (430, 510, 560, 600, 650):
        source = VariableFont(root / "scripts/assets/Inter.woff2")
        f = instantiateVariableFont(
            source, {"wght": wt}, inplace=True, updateFontNames=False
        )
        f.flavor = None
        f.recalcTimestamp = (
            False  # Keep the source font date for reproducible PDF output.
        )
        for idx, name in [
            (1, "Inter"),
            (2, str(wt)),
            (4, "Inter " + str(wt)),
            (6, "Inter-" + str(wt)),
        ]:
            f["name"].setName(name, idx, 3, 1, 1033)
        target = tmp / ("Inter-" + str(wt) + ".ttf")
        f.save(target)
        registerFont(TTFont("I" + str(wt), str(target)))


def box(x, y, w, h, fill, r=0, stroke=None, lw=1):
    c.setFillColor(HexColor(fill))
    if stroke:
        c.setStrokeColor(HexColor(stroke))
    c.setLineWidth(lw)
    c.roundRect(x, H - y - h, w, h, r, stroke=int(bool(stroke)), fill=1)


def text(x, y, s, sz, weight=430, color=ink, track=-0.015, align="left", maxw=None):
    font = "I" + str(weight)
    width = stringWidth(s, font, sz) + sz * track * (len(s) - 1)
    if maxw is not None:
        assert width <= maxw, (s, width, maxw)
    x -= {"left": 0, "center": 0.5, "right": 1}[align] * width
    t = c.beginText(x, H - y)
    t.setFont(font, sz)
    t.setFillColor(HexColor(color))
    t.setCharSpace(track * sz)
    t.textOut(s)
    t.setCharSpace(0)
    c.drawText(t)
    return width


def linepath(points, color=ink, weight=1, fill=False):
    p = c.beginPath()
    p.moveTo(points[0][0], H - points[0][1])
    for x, y in points[1:]:
        p.lineTo(x, H - y)
    c.setLineJoin(1)
    c.setLineCap(1)
    c.setLineWidth(weight)
    if fill:
        p.close()
        c.setFillColor(HexColor(color))
    else:
        c.setStrokeColor(HexColor(color))
    c.drawPath(p, stroke=int(not fill), fill=int(fill))


def disc(x, y, r, color, stroke=None, w=1):
    if stroke:
        c.setStrokeColor(HexColor(stroke))
    if color:
        c.setFillColor(HexColor(color))
    c.setLineWidth(w)
    c.circle(x, H - y, r, stroke=int(bool(stroke)), fill=int(bool(color)))


def rotate(cx, cy, degrees):
    c.saveState()
    c.translate(cx, H - cy)
    c.rotate(-degrees)
    c.translate(-cx, cy - H)


def shadow(x, y, w, h, r, depth=11):
    c.saveState()
    for i in range(16, 0, -1):
        s = i * 1.22
        c.setFillColor(Color(0.004, 0.05, 0.27, alpha=0.014))
        c.roundRect(
            x - s, H - y - h - depth - s, w + 2 * s, h + 2 * s, r + s, stroke=0, fill=1
        )
    c.restoreState()


def arrow(x, y, w=20, col=blue, lw=2):
    d = w * 0.39
    linepath([(x, y), (x + w, y)], col, lw)
    linepath([(x + w - d, y - d), (x + w, y), (x + w - d, y + d)], col, lw)


def link(url, x, y, w, h):
    c.linkURL(url, (x, H - y - h, x + w, H - y), relative=1, thickness=0)


def brand(x, y, size):
    box(x, y, size, size, blue, size / 4)

    def logo(points):
        return [(x + i * size / 36, y + j * size / 36) for i, j in points]

    linepath(
        logo([(7, 8), (29, 8), (29, 13), (22, 13), (18, 22), (14, 13), (7, 13)]),
        white,
        fill=True,
    )
    linepath(logo([(7, 27), (13, 27), (18, 24.5), (23, 27), (29, 27)]), lime, size / 12)
    text(x + size + 14, y + 21, "Tip or sample?", 26, 650, ink, -0.045)
    text(x + size + 14, y + 41, "MICROSCOPY HACKATHON · 3.14", 11.7, 600, muted, 0.102)
    link(web, x, y, 295, size)


def scan_map(x, y, size):
    # Same 50 x 50 data, interpolation and focus marker as the home view.
    spec = ["231741", "244578", "128b91", "68c697", "ffe278"]
    rgb = [bytes.fromhex(s) for s in spec]
    c.saveState()
    clip = c.beginPath()
    clip.roundRect(x, H - y - size, size, size, 10)
    c.clipPath(clip, stroke=0)
    box(x, y, size, size, "#244578")
    delta = size / 50
    for i, value in enumerate(data["overview"]):
        t = min(3.999, max(0, 4 * value / 255))
        j = int(t)
        c.setFillColorRGB(
            *(
                math.floor(a + (b - a) * (t - j) + 0.5) / 255
                for a, b in zip(rgb[j], rgb[j + 1])
            )
        )
        c.rect(
            x + i % 50 * delta,
            H - y - (i // 50 + 1) * delta,
            delta + 1.2,
            delta + 1.2,
            stroke=0,
            fill=1,
        )
    for i, (row, col) in enumerate(tip["sites"][:11]):
        u = x + (col + 0.5) * delta
        v = y + (row + 0.5) * delta
        f = size / 400
        disc(
            u,
            v,
            (6 if i == 10 else 4.6) * f,
            "#ff8644" if i == 10 else white,
            "#09232f",
            1.7 * f,
        )
        if i == 10:
            disc(u, v, 15 * f, None, white, 2.5 * f)
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                linepath(
                    [(u + a * q * f, v + b * q * f) for q in [11, 22]], white, 1.9 * f
                )
    c.restoreState()


def visual(x, y, w, h):
    c.saveState()
    clip = c.beginPath()
    clip.roundRect(x, H - y - h, w, h, 28)
    c.clipPath(clip, stroke=0)
    box(x, y, w, h, blue)
    for dx in range(36, w - 12, 36):
        linepath([(x + dx, y), (x + dx, y + h)], "#3053ee", 1)
    for dy in range(36, h - 12, 36):
        linepath([(x, y + dy), (x + w, y + dy)], "#3053ee", 1)
    a, b = x + 68, y + 32
    rotate(a + 141, b + 158, -5)
    shadow(a, b, 282, 314, 17)
    box(a, b, 282, 314, white, 17)
    text(a + 16, b + 29, "Conductive AFM", 15.6, 600, ink, -0.033)
    text(a + 266, b + 29, "Simulated scan", 13.4, 430, muted, -0.01, "right")
    scan_map(a + 16, b + 48, 250)
    c.restoreState()
    a, b = x + 323, y + 103
    rotate(a + 171, b + 113, 5)
    shadow(a, b, 343, 226, 18)
    box(a, b, 343, 226, lime, 18)
    text(a + 23, b + 33, "Reading 11", 17, 560, ink, -0.026)
    text(a + 23, b + 78, f"{curr[0][10]:.2f} pA", 41, 600, ink, -0.055)
    text(a + 318, b + 76, "Mean from 1 to 1.25 V", 14.1, 510, ink, -0.013, "right")
    ox, oy = a + 51, b + 186
    wid, high = 263, 84
    box(ox + wid * 0.8, oy - high, wid * 0.2, high, "#bfeb62", 3)
    for ref in [0, 2, 4]:
        yy = oy - ref * high / 4
        linepath([(ox, yy), (ox + wid, yy)], "#aece5e", 0.9)
        text(
            ox - 9,
            yy + 4.5,
            str(ref) + (" pA" if ref == 4 else ""),
            12.5,
            510,
            ink,
            -0.02,
            "right",
        )
    pts = [(ox + i * wid / 127, oy - v * high / 4) for i, v in enumerate(trace)]
    linepath(pts, ink, 2.65)
    disc(*pts[-1], 3.9, blue)
    for t, s, align in [
        (0, "0 V", "left"),
        (0.4, "0.5", "center"),
        (0.8, "1.0", "center"),
        (1, "1.25 V", "right"),
    ]:
        text(
            ox + t * wid + (6 if t == 1 else 0),
            oy + 22,
            s,
            12.7,
            510,
            ink,
            -0.012,
            align,
        )
    c.restoreState()
    c.restoreState()


def evidence():
    # The two normal neighbors lead to a repeat. When both are low, compare
    # with a reference. These individual currents are from seed 32400.
    x0 = 59
    top = 492
    box(x0, top, 1482, 238, white, 21, line, 1.3)
    cols = (86, 405, 759, 1162)
    for col, title in zip(
        cols, ["Possible cause", "Two neighbors", "Next check", "Final decision"]
    ):
        text(col, top + 32, title, 17, 560, muted, -0.015)
    p, q, r = curr
    cases = [
        (
            "One bad reading",
            "Both read normally",
            "Repeat at the same site",
            f"{p[13]:.2f} pA on repeat",
            "Reject the reading",
            f"{bad} of 200 one-offs rejected",
        ),
        (
            "Insulating patch",
            "Both stay low",
            "Revisit a known site",
            f"{q[13]:.2f} pA, up from {q[9]:.2f} pA",
            "Flag the patch",
            f"{len(patch)} of 200 patches flagged",
        ),
        (
            "Weak tip",
            "Both stay low",
            "Revisit two known sites",
            f"{r[13]:.2f} and {r[14]:.2f} pA, about 90% lower",
            "Stop and refit",
            f"{stops} of 200 severe failures stopped",
        ),
    ]
    for i, (cause, near, step, obs, decision, total) in enumerate(cases):
        y = top + 47 + i * 63
        linepath([(x0 + 25, y), (1541 - 25, y)], line, 1)
        box(cols[0], y + 15, 33, 33, "#edf0ff", 9)
        text(cols[0] + 16.5, y + 38, "ABC"[i], 17.5, 600, blue, -0.03, "center")
        text(cols[0] + 46, y + 39, cause, 22.7, 560, ink, -0.041, maxw=252)
        for a in [696, 1103]:
            arrow(a, y + 32, 19, blue, 1.95)
        for col, title, sub, limit in [
            (cols[1], near, f"{curr[i][11]:.2f} and {curr[i][12]:.2f} pA", 275),
            (cols[2], step, obs, 332),
            (cols[3], decision, total, 354),
        ]:
            text(
                col,
                y + 26,
                title,
                20.5,
                560,
                blue if col == cols[3] else ink,
                -0.028,
                maxw=limit,
            )
            text(col, y + 49, sub, 16.9, 430, muted, -0.014, maxw=limit)


def qr_code(x, y, side):
    q = QRCode(None, QRErrorCorrectLevel.M)
    q.addData(video)
    q.make()
    n = q.getModuleCount()
    d = side / (n + 8)
    box(x, y, side, side, white, 12, line, 1)
    c.setFillColor(HexColor(ink))
    for i in range(n):
        for j in range(n):
            if q.isDark(i, j):
                c.rect(
                    x + (j + 4) * d,
                    H - y - (i + 5) * d,
                    d + 0.13,
                    d + 0.13,
                    stroke=0,
                    fill=1,
                )
    link(video, x, y, side, side)


def draw():
    box(0, 0, W, H, bg)
    brand(60, 29, 44)
    text(1540, 57, "University of Cincinnati", 18, 430, muted, -0.02, "right")
    disc(1325, 51, 2.6, muted)
    text(1307, 57, "En-Shuo Zhang & Amine Ait Elamiri", 18, 560, ink, -0.026, "right")
    text(56, 183, "Why did the", 94, 560, ink, -0.060)
    rotate(304, 272, -1)
    box(60, 262, 490, 18, lime, 2)
    c.restoreState()
    text(56, 278, "signal drop?", 94, 560, ink, -0.060)
    text(
        61,
        330,
        "At reading 11, three simulated scans produced the same",
        23.5,
        430,
        muted,
        -0.016,
        maxw=702,
    )
    text(
        61,
        363,
        "128-point current curve. What would you measure next?",
        23.5,
        430,
        muted,
        -0.016,
        maxw=702,
    )
    box(60, 400, 247, 57, blue, 14)
    text(83, 435, "Try the experiment", 19, 560, white, -0.026)
    arrow(260, 429, 19, white, 2)
    text(331, 435, web.split("/")[2], 18.7, 510, blue, -0.025)
    link(web, 60, 400, 623, 57)
    visual(811, 95, 730, 376)
    evidence()
    text(60, 821, str(before), 72, 560, ink, -0.065)
    arrow(200, 795, 54, blue, 4)
    text(274, 821, str(after), 72, 560, blue, -0.06)
    text(356, 788, "False discoveries after 90% tip signal loss", 29, 560, ink, -0.044)
    text(
        356,
        821,
        f"Revisits cleared all {before} false labels for reading 11 and kept the same {len(patch)} patch detections.",
        20,
        430,
        muted,
        -0.021,
        maxw=853,
    )
    text(
        61,
        866,
        "One cAFM recording   ·   200 matched starts per case   ·   Up to 50 measurements per scan   ·   Example from seed 32400",
        16.4,
        430,
        muted,
        -0.01,
        maxw=1190,
    )
    qr_code(1418, 754, 122)
    text(1396, 808, "Watch the video", 18.7, 560, ink, -0.03, "right")
    text(1396, 835, "2 min 07 sec", 16, 430, muted, -0.014, "right")
    link(video, 1244, 780, 158, 70)


def build(tmp):
    global c
    fonts(tmp)
    fname = "Challenge-3.14-poster"
    pdf = tmp / (fname + ".pdf")
    c = Canvas(
        str(pdf), pagesize=(W * SCALE, H * SCALE), invariant=1, pageCompression=1
    )
    c.setCreator("Tip or sample? | Microscopy Hackathon 3.14")
    c.setTitle("Tip or sample? | Why did the signal drop?")
    c.setAuthor("En-Shuo Zhang and Amine Ait Elamiri")
    c.setSubject("Conductive AFM | Microscopy Hackathon, Challenge 3.14")
    c.scale(SCALE, SCALE)
    draw()
    c.showPage()
    c.save()
    check = PdfReader(pdf)
    assert len(check.pages) == 1
    page = check.pages[0]
    links = {obj.get_object()["/A"]["/URI"] for obj in page["/Annots"]}
    assert links == {web, video}
    content = page.extract_text()
    assert all(
        t in content
        for t in (
            "Tip or sample?",
            "signal drop?",
            "169 of 200 patches",
            "En-Shuo Zhang",
            "Amine Ait Elamiri",
        )
    )
    subprocess.run(
        [
            "pdftoppm",
            "-singlefile",
            "-scale-to",
            "3200",
            "-png",
            str(pdf),
            str(tmp / fname),
        ],
        check=True,
    )
    for suffix in (".png", ".pdf"):
        (tmp / (fname + suffix)).replace(OUT / (fname + suffix))
    print(
        "Verified the linked one-page PDF, three outcomes and matched starting curves."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        build(Path(td))
