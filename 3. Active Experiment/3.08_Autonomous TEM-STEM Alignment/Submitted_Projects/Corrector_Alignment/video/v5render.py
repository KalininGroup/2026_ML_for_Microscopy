# Motion renderer for the v5 cut: full-bleed dark frames drawn with Pillow, animation keyed to the narration
# markers in work/<VID>/tts/timings.json, streamed to ffmpeg with the concatenated narration.
#   cd video; $env:VID = "v5"; uv run python tts.py; uv run python v5render.py [out.mp4] [scene names...]
import base64
import importlib
import io
import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
ROOT = HERE.parent
VID = os.environ.get("VID", "v5")
W, H, FPS = 1920, 1080, 24
BG = (9, 13, 28)
INK = (236, 239, 246)
MUTED = (132, 141, 166)
AMBER = (247, 168, 51)
BLUE = (64, 150, 255)
RED = (235, 87, 87)
TEAL = (0, 196, 160)
FONT = "C:/Windows/Fonts/bahnschrift.ttf"
_fonts = {}


def F(size, weight="Bold"):
    k = (size, weight)
    if k not in _fonts:
        f = ImageFont.truetype(FONT, size)
        f.set_variation_by_name(weight)
        _fonts[k] = f
    return _fonts[k]


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return 1 - (1 - p) ** 3


def smooth(p):
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


def mix(c, a, bg=BG):
    return tuple(int(bg[i] + (c[i] - bg[i]) * a) for i in range(3))


def text(d, xy, s, size, color=INK, a=1.0, weight="Bold", anchor="la", rise=0):
    """Text that slides up by `rise` px while fading in with a (0..1)."""
    if a <= 0:
        return
    x, y = xy
    d.text((x, y + rise * (1 - a)), s, font=F(size, weight), fill=mix(color, a), anchor=anchor)


# ---- assets ---------------------------------------------------------------------------------------------------
FR = json.load(open(ROOT / "demo" / "frames.json"))


def b64img(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1])))


SRC = [f["src"] for f in FR]
SPEC = [np.asarray(b64img(f["spec"]).convert("L").resize((560, 560), Image.BICUBIC), float) for f in FR]
PAIR = [b64img(f["pair"]).convert("RGB").resize((560, 560), Image.BICUBIC) for f in FR]
RONCH = b64img(FR[0]["ronch"]).convert("L").crop((70, 70, 186, 186))  # inside the disc edge
EP = json.load(open(ROOT / "align" / "results" / "eval06.json"))["episodes"]
COR = [e["score"] for e in sorted(EP, key=lambda e: e["seed"]) if e["task"] == "corrector-ronch"]


def backdrop():
    """Full-bleed Ronchigram texture, dark, for slow drift behind every scene."""
    r = np.asarray(RONCH.resize((1400, 1400), Image.BICUBIC), float) / 255
    out = np.zeros((1400, 1400, 3))
    for i in range(3):
        out[..., i] = BG[i] + r * (BLUE[i] - BG[i]) * 0.10
    return Image.fromarray(out.astype(np.uint8))


BACK = backdrop()


def base(t):
    z = 1.0 + 0.04 * t / 20
    w, h = int(1400 / z), int(1400 / z * H / W)
    x0, y0 = (1400 - w) // 2 + int(20 * math.sin(t / 7)), (1400 - h) // 2
    return BACK.crop((x0, y0, x0 + w, y0 + h)).resize((W, H), Image.BILINEAR)


def interp(arrs, s):
    """Image at source size s, blended between the demo's precomputed sizes."""
    i = int(np.clip(np.searchsorted(SRC, s) - 1, 0, len(SRC) - 2))
    f = np.clip((s - SRC[i]) / (SRC[i + 1] - SRC[i]), 0, 1)
    if isinstance(arrs[0], Image.Image):
        return Image.blend(arrs[i], arrs[i + 1], float(f))
    return arrs[i] * (1 - f) + arrs[i + 1] * f


def tag(d, s, a):
    """Source line, bottom left: where the number comes from."""
    text(d, (80, H - 70), s, 26, MUTED, a, "Regular")


# ---- scenes: fn(img, d, t, m, dur), m = marker times ----------------------------------------------------------
def s_open(im, d, t, m, dur):
    a = ease((t - m["o1"]) / 0.5)
    v = 100 * ease((t - m["o1"]) / 1.6)
    text(d, (120, 60), "Microscopy Hackathon 3 · Challenge 3.8 · Corrector alignment that survives a real electron gun",
         28, MUTED, ease(t / 0.4), "SemiBold")
    text(d, (120, 100), "Vadim Pascua (UW Chemistry, Raftery Lab) · Batool Mutawe (UW Applied Mathematics)", 30, INK,
         ease(t / 0.4), "SemiBold")
    text(d, (120, 170), "CORRECTOR, EVERY SEED", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (110, 210), f"{v:.0f}", 300, INK, a, rise=40)
    b = (t - m["o2"])
    for k, (lab, val, col) in enumerate((("With the joint fit", 100.0, AMBER), ("Standard fits", 96.3, MUTED),
                                         ("Baseline", 0.0, MUTED))):
        y = 600 + k * 90
        p = ease((b - 0.25 * k) / 0.9)
        if p <= 0:
            continue
        d.rectangle((120, y, 120 + max(4, int(520 * val / 100 * p)), y + 56), fill=mix(col, p))
        text(d, (120 + int(520 * val / 100 * p) + 20, y + 28), f"{lab}  {val * p:.1f}", 38, mix(col, 1), p,
             "SemiBold", anchor="lm")
    tag(d, "Organizers' evaluate.py, stock twin: seeds 1-10 and held-out 1001-1100, all 100 (110/110)", ease(b / 0.6))
    c = t - m["o3"]
    if c > 0:
        x0, y0, s, g = 1150, 260, 40, 10
        text(d, (x0, 160), "IMAGES PER ALIGNMENT", 34, MUTED, ease(c / 0.5), "SemiBold")
        used = round(38 * ease((c - 0.4) / 2.0))
        for i in range(150):
            r, q = divmod(i, 15)
            pa = ease((c - i * 0.006) / 0.4)
            col = (AMBER if i < 28 else TEAL) if i < used else (44, 52, 80)
            x, y = x0 + q * (s + g), y0 + r * (s + g)
            d.rounded_rectangle((x, y, x + s, y + s), 6, fill=mix(col, pa))
        text(d, (x0, y0 + 10 * (s + g) + 30), f"{used}", 120, AMBER, ease((c - 0.4) / 0.4))
        text(d, (x0 + 170, y0 + 10 * (s + g) + 40), "last 10: the joint fit", 34, TEAL, ease((c - 1.6) / 0.5),
             "SemiBold")
        text(d, (x0 + 170, y0 + 10 * (s + g) + 92), "of 150 allowed", 36, INK,
             ease((c - 1.2) / 0.5), "Regular")


def s_joint(im, d, t, m, dur):
    a = ease((t - m["j1"]) / 0.6)
    text(d, (120, 110), "FIT THE SPECIMEN TOO", 40, TEAL, a, "SemiBold", rise=20)
    text(d, (120, 160), "Standard fits treat the film as noise; its texture biases every fit", 44, INK, a, "Regular",
         rise=20)
    b = ease((t - m["j2"]) / 0.6)
    text(d, (120, 300), "one film phase map  +  ten aberration coefficients", 52, INK, b, "SemiBold")
    text(d, (120, 370), "gradient descent through the Ronchigram model, ten images at ±40-120 nm defocus", 36, MUTED,
         b, "Regular")
    c = t - m["j3"]
    p = ease(c / 0.6)
    text(d, (120, 500), "MEDIAN ERROR, 36 RANDOM FILMS", 34, MUTED, p, "SemiBold")
    e = 1.65 - (1.65 - 0.23) * ease((c - 0.6) / 1.8)
    for k, (lab, v, col) in enumerate((("where standard fits stop", 1.65, MUTED), ("after the joint fit", e, TEAL))):
        y = 560 + k * 110
        q = ease((c - 0.3 * k) / 0.6)
        # fade in at full length, then shrink: growing it while its value fell read as a jump up and down
        d.rectangle((120, y, 120 + int(700 * v / 1.8), y + 70), fill=mix(col, q))
        text(d, (140 + int(700 * v / 1.8), y + 35), f"{v:.2f}  {lab}", 42, INK, q, "SemiBold", anchor="lm")
    text(d, (1480, 580), "36/36", 120, INK, ease((c - 1.6) / 0.5))
    text(d, (1480, 720), "films improved", 40, MUTED, ease((c - 1.6) / 0.5), "SemiBold")
    text(d, (120, 860), "The film starts blank in every episode: nothing carries between seeds", 40, TEAL,
         ease((t - m["j4"]) / 0.5), "SemiBold")
    tag(d, "E: phase error in units of pi/4 at 30 mrad; exp48, align/joint_polish.py", a)


def panel(im, img, xy, a):
    if a <= 0:
        return
    x, y = xy
    if img.mode == "L":
        img = img.convert("RGB")
    bgp = Image.new("RGB", img.size, BG)
    im.paste(Image.blend(bgp, img, a), (x, y))


def spec_img(s):
    a = interp(SPEC, s)
    a = np.clip(a / 255, 0, 1) ** 0.9
    rgb = np.stack([BG[i] / 255 + a * (AMBER[i] - BG[i]) / 255 for i in range(3)], -1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def gauge(d, x, y, s, a):
    text(d, (x, y), "SOURCE SIZE", 30, MUTED, a, "SemiBold")
    text(d, (x, y + 50), f"{s:.1f} Å", 90, INK, a)
    d.rectangle((x, y + 150, x + 420, y + 156), fill=mix((44, 52, 80), a))
    d.rectangle((x, y + 150, x + int(420 * s / 3), y + 156), fill=mix(AMBER, a))


def sweep(t, t0, t1):
    return 3.0 * smooth((t - t0) / max(t1 - t0, 0.1))


def ringmeter(d, s, c, a):
    """Measured ring match per source size (exp24, one 400 nm pair, 5 counts/px), against its noise floor.
    Each bar appears when the sweep reaches its size; 5 A shows once the sweep ends."""
    if a <= 0:
        return
    x0, y0, h = 1460, 300, 190
    text(d, (x0, y0 - 40), "RING MATCH, MEASURED", 26, MUTED, a, "SemiBold", anchor="ld")
    ys = lambda q: y0 + h - q / 0.15 * h
    for k, (sz, q) in enumerate(((0, 0.135), (2, 0.062), (5, 0.053))):
        p = ease(((s - sz) / 0.3) if sz < 3 else c / 0.5) * a
        if p <= 0:
            continue
        x = x0 + k * 120
        d.rectangle((x, ys(q * p), x + 70, y0 + h), fill=mix(AMBER, p))
        text(d, (x + 35, ys(q * p) - 8), f"{q:.3f}", 26, INK, p, "SemiBold", anchor="mb")
        text(d, (x + 35, y0 + h + 10), f"{sz} Å", 26, MUTED, p, "SemiBold", anchor="ma")
    yn = ys(0.05)
    for x in range(x0 - 10, x0 + 330, 22):
        d.line((x, yn, x + 12, yn), fill=mix(RED, a), width=3)
    text(d, (x0 + 340, yn), "noise", 24, RED, a, "SemiBold", anchor="lm")


def s_limit(im, d, t, m, dur):
    a = ease((t - m["l1"]) / 0.6)
    s = sweep(t, m["l2"], m["l3"] - 0.3)
    text(d, (120, 110), "THON RINGS IN A RONCHIGRAM", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Simulators assume a point source. A real gun has a size.", 44, INK, a, "Regular", rise=20)
    panel(im, spec_img(s), (120, 300), a)
    gauge(d, 740, 320, s, a)
    ringmeter(d, s, t - m["l3"], a)
    # aligned of 12, per source size
    c = t - m["l3"]
    rows = ((0, 12), (0.5, 10), (1, 1), (2, 0))
    if c > 0:
        text(d, (740, 560), "FILMS ALIGNED, OF 12", 30, MUTED, ease(c / 0.4), "SemiBold")
        for k, (sz, n) in enumerate(rows):
            p = ease((c - 0.35 * k) / 0.5)
            y = 610 + k * 70
            text(d, (740, y + 18), f"{sz:g} Å", 38, INK, p, "SemiBold", anchor="lm")
            for j in range(12):
                x = 880 + j * 52
                col = AMBER if j < n else (120, 130, 165)
                if j < n:
                    d.ellipse((x, y, x + 36, y + 36), fill=mix(col, p))
                else:
                    d.ellipse((x, y, x + 36, y + 36), outline=mix(col, p), width=3)
            text(d, (880 + 12 * 52 + 20, y + 18), f"{n}", 44, AMBER if n else RED, p, anchor="lm")
    tag(d, "Our simulator, 5 counts/px: full loop, 12 random films per size (exp26); ring match from one 400 nm pair (exp24)", ease(c / 0.5))
    e = t - m["l4"]
    if e > 0:
        p = ease(e / 0.5)
        d.rounded_rectangle((120, 900, 680, 970), 12, fill=mix((40, 20, 30), p), outline=mix(RED, p), width=3)
        text(d, (400, 935), "Real Themis frames: no rings", 40, INK, p, "SemiBold", anchor="mm")


def pix(s):
    """One detector pixel's bright-field image (green channel of the demo pair) at source size s, gray."""
    g = np.asarray(interp(PAIR, s))[..., 1].astype(float)
    g = (g - g.min()) / (np.ptp(g) + 1e-9)
    return Image.fromarray((g * 255).astype(np.uint8)).resize((420, 420), Image.BICUBIC)


def cross(d, x, y, a):
    c = mix((255, 255, 255), a)
    d.line((x - 30, y, x + 30, y), fill=c, width=3)
    d.line((x, y - 30, x, y + 30), fill=c, width=3)


def cliff(d, c, x0, y0, w, h):
    """Aligned films vs source size, drawn as it is narrated (exp26, exp39-40), lines labeled at their ends."""
    if c <= 0:
        return
    xs = {0: 0, 0.5: 1, 1: 2, 2: 3, 5: 4, 10: 5}
    X = lambda v: x0 + xs[v] * w / 5
    Y = lambda n: y0 + h - n / 12 * h
    p = ease(c / 0.4)
    d.line((x0, y0 + h, x0 + w, y0 + h), fill=mix(MUTED, p), width=2)
    for v in xs:
        text(d, (X(v), y0 + h + 14), f"{v:g}", 28, MUTED, p, "Regular", anchor="ma")
    text(d, (x0 + w / 2, y0 + h + 52), "source size, sd (Å) · films aligned of 12", 26, MUTED, p, "Regular",
         anchor="ma")
    for pts, col, t0, lab, at in (([(0, 12), (0.5, 10), (1, 1), (2, 0), (5, 0)], AMBER, 0.2, "Ronchigram loop", (1, 3)),
                                  ([(1, 12), (2, 12), (5, 11), (10, 0)], BLUE, 1.0, "4D scan", (2, 12))):
        q = ease((c - t0) / 1.0) * (len(pts) - 1)
        P = [(X(v), Y(n)) for v, n in pts]
        k = int(q)
        seg = P[:k + 1] + ([tuple(np.add(P[k], np.subtract(P[k + 1], P[k]) * (q - k)))] if k < len(P) - 1 else [])
        if len(seg) > 1:
            d.line(seg, fill=col, width=7, joint="curve")
        # dots only once the line is drawing: a bare first dot sat at 12/12 for a second before its line
        for pt in (P[:k + 1] if q > 0 else []):
            d.ellipse((pt[0] - 9, pt[1] - 9, pt[0] + 9, pt[1] + 9), fill=col)
        text(d, (X(at[0]) + 14, Y(at[1]) - 22), lab, 32, col, ease((c - t0 - 0.5) / 0.5), "SemiBold", anchor="lb")


def s_fix(im, d, t, m, dur):
    a = ease((t - m["f1"]) / 0.6)
    s = sweep(t, m["f2"], m["f4"])
    text(d, (120, 110), "READ THE WHOLE 4D SCAN", 40, BLUE, a, "SemiBold", rise=20)
    text(d, (120, 160), "Each detector pixel's image shifts with the aberration gradient", 44, INK, a, "Regular",
         rise=20)
    for k, (img, lab) in enumerate(((pix(0), "0 Å"), (pix(s), f"{s:.1f} Å"))):
        x = 120 + k * 470
        panel(im, img, (x, 300), a)
        for cx, cy in ((x + 140, 450), (x + 300, 600)):
            cross(d, cx, cy, a)
        text(d, (x, 740), lab, 44, INK, a, "SemiBold")
    text(d, (120, 810), "One pixel's image: blurred, not moved", 38, BLUE, ease((t - m["f3"]) / 0.5), "SemiBold")
    gauge(d, 1150, 260, s, a)
    cliff(d, t - m["f3"], 1150, 560, 650, 300)
    text(d, (1150, 440), "limit ~1 Å  to  5-10 Å", 52, INK, ease((t - m["f4"]) / 0.5))
    tag(d, "Simulation from raw random draws, 5 counts/px (exp26, exp39-40); frames from demo/", a)


# from align/fig_headline.py (fork, corrected source blur): (mean score, aligned, runs)
TW = {"ring": {0.7: (80.1, 35, 50), 1.0: (71.1, 23, 50), 2.0: (9.3, 0, 50)},
      "polish": {0.7: (100.0, 20, 20), 1.0: (99.1, 40, 40), 2.0: (37.8, 3, 20)},
      "scan": {0.7: (100.0, 10, 10), 1.0: (100.0, 31, 31), 2.0: (100.0, 30, 30), 3.0: (100.0, 10, 10)}}
SS = [0.7, 1.0, 2.0, 3.0]
ARMS = ("ring", "polish", "scan")


def bars(d, c, x0, y0, w, h, cols, appear):
    """Grouped bars (twin score per source size) growing in; appear[arm] = time offset."""
    gw = w / len(SS)
    for i, s in enumerate(SS):
        text(d, (x0 + gw * (i + 0.5), y0 + h + 16), f"{s:g} Å", 34, MUTED, ease(c / 0.4), "SemiBold", anchor="ma")
        for k, arm in enumerate(ARMS):
            if s not in TW[arm]:
                continue
            p = ease((c - appear[arm] - 0.12 * i) / 0.8)
            if p <= 0:
                continue
            v, a, n = TW[arm][s]
            x = x0 + gw * i + gw * (0.08 + 0.29 * k)
            bh = max(v, 1.2) / 100 * h * p
            d.rectangle((x, y0 + h - bh, x + gw * 0.26, y0 + h), fill=mix(cols[arm], p))
            text(d, (x + gw * 0.13, y0 + h - bh - 12), f"{a}/{n}", 30, INK if a else RED, p, "SemiBold", anchor="mb")
    d.line((x0, y0 + h, x0 + w, y0 + h), fill=MUTED, width=2)


def ghost(d, c, x0, y0, w, h):
    """Empty bar slots, so the axes are there before the data."""
    p = ease(c / 0.6) * 0.6
    if p <= 0:
        return
    gw = w / len(SS)
    for i, s in enumerate(SS):
        text(d, (x0 + gw * (i + 0.5), y0 + h + 16), f"{s:g} Å", 34, MUTED, p / 0.6, "SemiBold", anchor="ma")
        for k in range(3):
            x = x0 + gw * i + gw * (0.08 + 0.29 * k)
            d.rectangle((x, y0, x + gw * 0.26, y0 + h), outline=mix((70, 80, 115), p), width=2)
    d.line((x0, y0 + h, x0 + w, y0 + h), fill=mix(MUTED, p), width=2)


def s_twin(im, d, t, m, dur):
    a = ease((t - m["t1"]) / 0.6)
    text(d, (120, 110), "THE ORGANIZERS' OWN TWIN, WITH A REAL SOURCE SIZE", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Its own STEM source size applied to the Ronchigram, plus a 4D scan mode", 44, INK, a,
         "Regular", rise=20)
    # until the narration reaches the numbers: what the fork changes, a Ronchigram's Thon-ring spectrum from a
    # point source and from a 1 A source (frames from demo/); fades out as the bars start
    q = ease((t - m["t1"] - 0.8) / 0.6) * (1 - ease((t - m["t2"] + 0.4) / 0.4))
    if q > 0:
        for k, (sz, lab) in enumerate(((0.0, "point source: the stock twin"), (1.0, "1 Å source: our fork"))):
            x = 260 + k * 760
            panel(im, spec_img(sz).resize((460, 460), Image.BICUBIC), (x, 290), q)
            text(d, (x + 230, 780), lab, 38, INK, q, "SemiBold", anchor="ma")
    bars(d, t - m["t2"], 160, 360, 1600, 480, {"ring": AMBER, "polish": TEAL, "scan": BLUE},
         {"ring": 0.0, "polish": m["t3"] - m["t2"], "scan": m["t4"] - m["t2"]})
    text(d, (160, 250), "Standard fits", 36, AMBER, ease((t - m["t2"]) / 0.5), "SemiBold")
    text(d, (620, 250), "+ joint fit", 36, TEAL, ease((t - m["t3"]) / 0.5), "SemiBold")
    text(d, (960, 250), "4D scan tuner", 36, BLUE, ease((t - m["t4"]) / 0.5), "SemiBold")
    tag(d, "Twin fork (source blur + scan mode), corrector-ronch, twin's own score, 5 counts/px; mean score, seeds aligned shown",
        a)


def _agent_rows():
    """(label, [(used rings, aligned)]) per source size, from the agent v4 logs."""
    import glob, re
    rows = []
    for src in ("1.0", "2.0"):
        eps = []
        for f in sorted(glob.glob(str(ROOT / "align" / "results" / "fixed" / f"agent_v4_src{src[0]}_*.txt"))):
            for line in open(f, encoding="utf-8", errors="ignore"):
                mm = re.search(r"seed (\d+): score\s+\d+ success (\w+).*rounds (\S+)", line)
                if mm:
                    # "r" alone is an applied ring round; "rs" is a ring check discarded before a scan
                    eps.append((int(mm.group(1)), "r" in mm.group(3).split("+"), mm.group(2) == "True"))
        rows.append((f"{float(src):g} Å", [e[1:] for e in sorted(eps)]))
    return rows


AGENT = _agent_rows()


def s_agent(im, d, t, m, dur):
    a = ease((t - m["g1"]) / 0.6)
    text(d, (120, 110), "AN AGENT THAT PICKS THE METHOD", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Claude, not told the source size: rings where they hold, the scan where they don't", 44,
         INK, a, "Regular", rise=20)
    c = t - m["g1"] - 0.8
    for r, (lab, eps) in enumerate(AGENT):
        y = 330 + r * 230
        text(d, (120, y + 40), lab, 44, INK, ease((c - 0.3 * r) / 0.4), "SemiBold", anchor="lm")
        for j, (ring, ok) in enumerate(eps):
            p = ease((c - 0.3 * r - 0.04 * j) / 0.4)
            col = AMBER if ring else BLUE
            x, yy = 300 + (j % 10) * 100, y + (j // 10) * 95
            d.rounded_rectangle((x, yy, x + 82, yy + 82), 12, fill=mix(col, p))
            q = ease((t - m["g3"] - 0.03 * (r * 20 + j)) / 0.3)
            if q > 0 and ok:
                d.line((x + 20, yy + 42, x + 36, yy + 60, x + 64, yy + 24), fill=mix(BG, q, col), width=8)
    text(d, (1400, 330), "rings, then a scan check", 36, AMBER, ease(c / 0.5), "SemiBold")
    text(d, (1400, 385), "scan", 36, BLUE, ease(c / 0.5), "SemiBold")
    text(d, (1400, 500), "31/31", 110, INK, ease((t - m["g3"]) / 0.5))
    text(d, (1400, 640), "15/15 on held-out seeds", 40, INK, ease((t - m["g4"]) / 0.5), "SemiBold")
    tag(d, "Twin fork, agent v4, seeds 3-20; ring threshold measured on seeds 1-2; about $0.10-0.30 per alignment", a)


WZ = Image.open(ROOT / "align" / "results" / "fig_wz_parallax.png").convert("L")
PLAIN = WZ.crop((31, 45, 581, 595)).resize((640, 640), Image.BICUBIC).convert("RGB")
CORR = WZ.crop((699, 45, 1251, 597)).resize((640, 640), Image.BICUBIC).convert("RGB")


def s_real(im, d, t, m, dur):
    a = ease((t - m["r1"]) / 0.6)
    text(d, (120, 110), "A REAL MICROSCOPE", 40, BLUE, a, "SemiBold", rise=20)
    text(d, (120, 160), "Weizmann Themis 4D-STEM, 5 counts/px, no Thon rings", 44, INK, a, "Regular", rise=20)
    w = ease((t - m["r2"]) / 2.5)
    x0, y0 = 120, 270
    frame = PLAIN.copy()
    cut = int(640 * w)
    if cut > 0:
        frame.paste(CORR.crop((0, 0, cut, 640)), (0, 0))
    panel(im, frame, (x0, y0), a)
    if 0 < cut < 640:
        d.line((x0 + cut, y0, x0 + cut, y0 + 640), fill=BLUE, width=5)
    text(d, (x0 + 640, y0 + 660), "plain bright field", 30, MUTED, a * (1 - w), "SemiBold", anchor="ra")
    text(d, (x0, y0 + 660), "parallax-corrected", 30, BLUE, w, "SemiBold")
    c = t - m["r2"]
    for k, (lab, v, u) in enumerate((("C1 defocus", 66.0, "nm"), ("A1 astigmatism", 0.6, "nm"),
                                     ("B2 coma", 0.7, "nm"), ("A2 three-fold", 0.6, "nm"))):
        p = ease((c - 0.4 * k) / 0.6)
        y = 300 + k * 130
        text(d, (900, y), lab, 34, MUTED, p, "SemiBold")
        text(d, (900, y + 40), f"{v * p:.1f} {u}", 72, INK, p)
    text(d, (900, 830), "joint fit, 10 blocks, 2 recordings: C1 65.5-66.7 nm", 36, BLUE, ease((t - m["r3"]) / 0.5), "SemiBold")
    tag(d, "Open Weizmann 4D-STEM record; full-field parallax fit (exp37)", a)


def s_honest(im, d, t, m, dur):
    a = ease((t - m["h1"]) / 0.6)
    text(d, (120, 110), "BUILT FOR A REAL COLUMN", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Scan tuner in the twin fork, 2 Å source, 5 Å drift per scan", 44, INK, a, "Regular", rise=20)
    p = ease((t - m["h1"] - 1.0) / 0.9)
    text(d, (120, 300), "+ one scan at a known defocus step", 34, INK, p, "SemiBold")
    d.rectangle((120, 345, 120 + int(1000 * p), 405), fill=mix(BLUE, p))
    text(d, (140 + int(1000 * p), 375), "10/10 aligned", 44, INK, p, "SemiBold", anchor="lm")
    c = t - m["h2"]
    p = ease(c / 0.6)
    d.rounded_rectangle((120, 560, 1800, 880), 16, outline=mix(AMBER, p), width=3)
    text(d, (160, 590), "THE TWIN'S ONE FIXED FILM", 34, AMBER, p, "SemiBold")
    text(d, (160, 640), "It leaves the same offset on every seed. Learning it across seeds: never.", 44, INK, p,
         "Regular")
    text(d, (160, 700), "The joint fit starts blank every episode, from that episode's images only,", 44, INK,
         ease((c - 1.5) / 0.6), "Regular")
    text(d, (160, 760), "and gives the same gain on 36 random films.", 44, INK, ease((c - 1.5) / 0.6), "Regular")
    tag(d, "audit finding 1; every setting chosen on random films", a)


def s_end(im, d, t, m, dur):
    a = ease((t - m["e1"]) / 0.6)
    text(d, (W / 2, 300), "100", 260, INK, a, anchor="mm")
    text(d, (W / 2, 450), "corrector, every seed · 38 images · organizers' evaluator", 44, AMBER, a, "SemiBold", anchor="mm")
    b = ease((t - m["e1"] - 1.2) / 0.6)
    text(d, (W / 2, 600), "With a real source size: joint fit 40/40 at 1 Å; 4D scan tuner", 40, INK, b, "Regular",
         anchor="mm")
    text(d, (W / 2, 670), "10/10 at 0.7 Å · 31/31 at 1 Å · 30/30 at 2 Å · 10/10 at 3 Å", 52, BLUE, b, anchor="mm")
    text(d, (W / 2, 880), "github.com/pascuavg/mic-hackathon-3", 40, MUTED, ease((t - m["e1"] - 2.4) / 0.6),
         "Regular", anchor="mm")


DRAW = {"open": s_open, "joint": s_joint, "limit": s_limit, "fix": s_fix, "twin": s_twin, "agent": s_agent, "real": s_real,
        "honest": s_honest, "end": s_end}


def main():
    mod = importlib.import_module(VID)
    tim = json.loads((HERE / "work" / VID / "tts" / "timings.json").read_text())
    out = sys.argv[1] if len(sys.argv) > 1 else f"{VID}.mp4"
    only = set(sys.argv[2:])
    idx = [i for i, s in enumerate(mod.SCENES) if not only or s["name"] in only]
    pcm = []
    for i in idx:
        with wave.open(tim[i]["wav"]) as w:
            pcm.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))
    wav = HERE / "work" / VID / "narration.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(np.concatenate(pcm).tobytes())
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "medium",
                          "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
                          str(HERE / out)], stdin=subprocess.PIPE)
    T = 0.0
    for i in idx:
        sc, tm = mod.SCENES[i], tim[i]
        for f in range(tm["frames"]):
            t = f / FPS
            im = base(T + t)
            d = ImageDraw.Draw(im)
            DRAW[sc["name"]](im, d, t, tm["markers"], tm["dur"])
            fade = min(1, t / 0.25, (tm["dur"] - t) / 0.25)
            if fade < 1:
                im = Image.blend(Image.new("RGB", (W, H), BG), im, max(fade, 0))
            p.stdin.write(im.tobytes())
        T += tm["dur"]
    p.stdin.close(); p.wait()
    print(f"wrote {out}: {T:.1f} s")


if __name__ == "__main__":
    main()
