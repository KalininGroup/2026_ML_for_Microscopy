# Renderer for the v6 cut: v5's scenes plus motion.py cards, so figures move and plots grow into place,
# and scene changes crossfade instead of dipping to black.
#   cd video; $env:VID = "v6"; uv run python tts.py; uv run python v6render.py [out.mp4] [scene names...]
import importlib
import json
import os
import subprocess
import sys
import wave

os.environ.setdefault("VID", "v6")
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import v5render as v5
from motion import CARD, card, crossfade, drift, place, rect_at, wipe
from v5render import (AMBER, BLUE, FPS, FR, H, HERE, INK, MUTED, RED, W, b64img, base, bars, cliff, cross, ease,
                      ghost, interp, mix, pix, smooth, tag, text)

VID = os.environ["VID"]
# scan arm at ~0 A, align/results/twinfork_scan0.txt: 100 on all ten seeds
v5.TW["scan"][0.05] = (100.0, 10)

# Ronchigram before/after from the dry run (video/assets/fig_ronch.png): the two discs cropped off the axes.
_RF = Image.open(HERE / "assets" / "fig_ronch.png").convert("RGB")
R_START = _RF.crop((140, 103, 600, 563))
R_FLAT = _RF.crop((703, 103, 1163, 563))
# Twin-scale Ronchigrams at the demo's source sizes, for the twin scene's left card.
RONCHS = [b64img(f["ronch"]).convert("RGB").resize((420, 420), Image.BICUBIC) for f in FR]


def s_loop(im, d, t, m, dur):
    a = ease((t - m["k1"]) / 0.6)
    text(d, (120, 110), "HOW THE LOOP ALIGNS", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Flatten the Ronchigram's center, one image at a time", 44, INK, a, "Regular", rise=20)
    # The disc goes from scrambled to flat across k2..k4 while the camera pushes in.
    p = smooth((t - m["k2"]) / max(m["k4"] - m["k2"], 0.5))
    span = (t - m["k1"]) / max(dur - m["k1"], 1)
    img = Image.blend(drift(R_START, span, 1.0, 1.08), drift(R_FLAT, span, 1.0, 1.08), p)
    place(im, img, (120, 260, 620, 620), a)
    # flat-center radius growing with p, drawn over the disc
    r = 40 + 220 * p
    cx, cy = 430, 570
    if t > m["k2"]:
        q = ease((t - m["k2"]) / 0.5)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=mix(BLUE, q), width=5)
        text(d, (cx, cy + r + 14), "flat center", 28, BLUE, q * (1 - p * 0.6), "SemiBold", anchor="ma")
    # the three steps, each lit in turn, cycling while the loop runs
    steps = ("Read a Ronchigram", "Measure the flat center", "Nudge the corrector")
    run = t - m["k2"]
    for k, s in enumerate(steps):
        y = 330 + k * 120
        pa = ease((t - m["k1"] - 0.25 * k) / 0.5)
        on = run > 0 and int(run / 0.55) % 3 == k and t < m["k4"]
        col = AMBER if on else MUTED
        d.rounded_rectangle((860, y, 1420, y + 90), 14, outline=mix(col, pa), width=3,
                            fill=mix((40, 34, 24), pa) if on else None)
        text(d, (890, y + 45), f"{k + 1}  {s}", 40, INK if on else MUTED, pa, "SemiBold", anchor="lm")
    if run > 0:
        d.arc((1440, 330, 1640, 690), -80, 80, fill=mix(MUTED, ease(run / 0.5)), width=4)
        text(d, (1660, 510), "repeat", 34, MUTED, ease(run / 0.5), "SemiBold", anchor="lm")
    e = t - m["k4"]
    if e > 0:
        q = ease(e / 0.5)
        d.rounded_rectangle((860, 760, 1640, 850), 12, fill=mix((40, 20, 30), q), outline=mix(RED, q), width=3)
        text(d, (1250, 805), "needs visible Thon rings", 40, INK, q, "SemiBold", anchor="mm")
    tag(d, "Illustration: one dry-run alignment in the TEM-view twin, start and after the search", a)


def twin_plot(img, d, c_ghost, c_bars, scan_at):
    """The head-to-head bars on a 1680x620 card: empty slots first, then each arm's bars."""
    ghost(d, c_ghost, 80, 150, 1520, 380)
    bars(d, c_bars, 80, 150, 1520, 380, {"ring": AMBER, "scan": BLUE}, {"ring": 0.0, "scan": scan_at})
    text(d, (80, 30), "Ronchigram entry (28 images)", 36, AMBER, ease(c_ghost / 0.5), "SemiBold")
    text(d, (700, 30), "4D scan tuner, 60 s; equal dose: 10/10 at 1 Å, 7/10 at 2 Å", 36, BLUE, ease(c_ghost / 0.5), "SemiBold")


SMALL, BIG = (1080, 300, 760, 280), (120, 250, 1680, 620)


def s_twin(im, d, t, m, dur):
    a = ease((t - m["t1"]) / 0.6)
    text(d, (120, 110), "THE ORGANIZERS' OWN TWIN", 40, AMBER, a, "SemiBold", rise=20)
    text(d, (120, 160), "Its own STEM source size applied to the Ronchigram, plus a 4D scan mode", 44, INK, a,
         "Regular", rise=20)
    # Phase A (t1..t3): what was changed, shown as figures; the plot waits small at the right.
    grow = (t - m["t3"]) / 0.9
    out = smooth(grow)
    s = 3.0 * smooth((t - m["t1"]) / max(m["t3"] - m["t1"], 0.5))
    if out < 1:
        fa = a * (1 - out)
        dx = -200 * out
        place(im, interp(RONCHS, s), (120 + dx, 300, 420, 420), fa)
        text(d, (120 + dx, 740), f"twin Ronchigram, source {s:.1f} Å", 30, MUTED, fa, "SemiBold")
        b = ease((t - m["t2"]) / 0.6) * (1 - out)
        place(im, pix(s).convert("RGB"), (590 + dx, 300, 420, 420), b)
        for cx, cy in ((590 + dx + 140, 450), (590 + dx + 300, 600)):
            cross(d, cx, cy, b)
        text(d, (590 + dx, 740), "added: 4D scan, one pixel's image", 30, BLUE, b, "SemiBold")
    # The plot card: small and empty while the figures are introduced, then grown to full width and filled.
    pc = ease((t - m["t1"] - 0.8) / 0.6)
    plot = card(twin_plot, (1680, 620), t - m["t1"] - 0.8, t - m["t4"], m["t5"] - m["t4"])
    place(im, plot, rect_at(SMALL, BIG, grow), pc)
    if out < 1:
        text(d, (SMALL[0], SMALL[1] + SMALL[3] + 14), "next: score per source size, 10 seeds each", 28, MUTED,
             pc * max(1 - 4 * out, 0), "SemiBold")
    text(d, (120, 900), "So which method should run?", 44, INK, ease((t - m["t7"]) / 0.5), "SemiBold")
    tag(d, "TEM-view corrector-ronch seeds 1-10, twin's own score, 5 counts/px; fork matches our sim to r = 1.00000; "
           "seeds aligned shown", a)


def cliff_axes(d, c, x0, y0, w, h):
    """Aligned films vs source size with a y axis; line labels sit inside the plot, clear of the data."""
    if c <= 0:
        return
    xs = {0: 0, 0.5: 1, 1: 2, 2: 3, 5: 4, 10: 5}
    X = lambda v: x0 + xs[v] * w / 5
    Y = lambda n: y0 + h - n / 12 * h
    p = ease(c / 0.4)
    d.line((x0, y0 + h, x0 + w, y0 + h), fill=mix(MUTED, p), width=2)
    d.line((x0, y0, x0, y0 + h), fill=mix(MUTED, p), width=2)
    for n in (0, 6, 12):
        d.line((x0 - 10, Y(n), x0, Y(n)), fill=mix(MUTED, p), width=2)
        text(d, (x0 - 18, Y(n)), f"{n}", 26, MUTED, p, "Regular", anchor="rm")
    text(d, (x0 - 60, y0 - 24), "films aligned, of 12", 26, MUTED, p, "Regular", anchor="lb")
    for v in xs:
        text(d, (X(v), y0 + h + 14), f"{v:g}", 26, MUTED, p, "Regular", anchor="ma")
    text(d, (x0 + w / 2, y0 + h + 50), "source size, sd (Å)", 26, MUTED, p, "Regular", anchor="ma")
    for pts, col, t0, lab, at in (([(0, 12), (0.5, 10), (1, 1), (2, 0), (5, 0)], AMBER, 0.2, "Ronchigram loop",
                                   (X(1) + 16, Y(5))),
                                  ([(1, 12), (2, 12), (5, 11), (10, 0)], BLUE, 1.0, "4D scan", (X(2) + 16, Y(8.5)))):
        q = ease((c - t0) / 1.0) * (len(pts) - 1)
        P = [(X(v), Y(n)) for v, n in pts]
        k = int(q)
        seg = P[:k + 1] + ([tuple(np.add(P[k], np.subtract(P[k + 1], P[k]) * (q - k)))] if k < len(P) - 1 else [])
        if len(seg) > 1:
            d.line(seg, fill=col, width=7, joint="curve")
        for pt in P[:k + 1]:
            d.ellipse((pt[0] - 9, pt[1] - 9, pt[0] + 9, pt[1] + 9), fill=col)
        text(d, at, lab, 30, col, ease((c - t0 - 0.5) / 0.5), "SemiBold", anchor="lm")


def s_fix(im, d, t, m, dur):
    a = ease((t - m["f1"]) / 0.6)
    s = v5.sweep(t, m["f2"], m["f4"])
    text(d, (120, 110), "READ THE WHOLE 4D SCAN", 40, BLUE, a, "SemiBold", rise=20)
    text(d, (120, 160), "Each detector pixel's image shifts with the aberration gradient", 44, INK, a, "Regular",
         rise=20)
    for k, (img, lab) in enumerate(((pix(0), "0 Å"), (pix(s), f"{s:.1f} Å"))):
        x = 120 + k * 470
        v5.panel(im, img, (x, 300), a)
        for cx, cy in ((x + 140, 450), (x + 300, 600)):
            cross(d, cx, cy, a)
        text(d, (x, 740), lab, 44, INK, a, "SemiBold")
    text(d, (120, 810), "One pixel's image: blurred, not moved", 38, BLUE, ease((t - m["f3"]) / 0.5), "SemiBold")
    v5.gauge(d, 1150, 230, s, a)
    text(d, (1150, 420), "limit ~1 Å  to  5-10 Å", 48, INK, ease((t - m["f4"]) / 0.5))
    cliff_axes(d, t - m["f3"], 1230, 560, 600, 270)
    text(d, (W / 2, 950), "Next: the organizers' twin", 38, MUTED, ease((t - m["f5"]) / 0.5), "SemiBold",
         anchor="mm")
    tag(d, "Simulation from raw random draws, 5 counts/px (exp26, exp39-40); frames from demo/", a)


def s_real(im, d, t, m, dur):
    v5.s_real(im, d, t, m, dur)
    text(d, (900, 900), "Real scans drift, though", 36, AMBER, ease((t - m["r4"]) / 0.5), "SemiBold")


def s_agent(im, d, t, m, dur):
    v5.s_agent(im, d, t, m, dur)
    text(d, (1560, 640), "unseen 11-20: 30/30", 30, MUTED, ease((t - m["g3"] - 1.5) / 0.5), "SemiBold")
    text(d, (1560, 680), "Next: real data", 36, BLUE, ease((t - m["g5"]) / 0.5), "SemiBold")


def s_end(im, d, t, m, dur):
    a = ease((t - m["e1"]) / 0.6)
    text(d, (W / 2, 300), "96.7", 260, INK, a, anchor="mm")
    text(d, (W / 2, 450), "leaderboard · 28 images · every seed aligned", 44, AMBER, a, "SemiBold", anchor="mm")
    b = ease((t - m["e1"] - 1.2) / 0.6)
    text(d, (W / 2, 600), "4D scan tuner in the organizers' twin with a real source size", 40, INK, b, "Regular",
         anchor="mm")
    text(d, (W / 2, 670), "10/10 at ~0, 1 and 2 Å · 5-9/10 at 3 Å · 0/10 at 5 Å", 52, BLUE, b, anchor="mm")
    text(d, (W / 2, 880), "github.com/pascuavg/mic-hackathon-3", 40, MUTED, ease((t - m["e1"] - 2.4) / 0.6),
         "Regular", anchor="mm")


def s_open(im, d, t, m, dur):
    v5.s_open(im, d, t, m, dur)
    text(d, (80, H - 120), "Vadim Pascua - UW Chemistry, Raftery Lab   ·   Batool Mutawe - UW Applied Mathematics",
         28, MUTED, ease(t / 0.4), "SemiBold")


DRAW = dict(v5.DRAW, open=s_open, end=s_end, loop=s_loop, twin=s_twin, fix=s_fix, real=s_real, agent=s_agent)


# A still backdrop: v5 panned and zoomed it, which read as jitter behind static figures.
BACK = base(0)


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
    T, prev = 0.0, None
    for i in idx:
        sc, tm = mod.SCENES[i], tim[i]
        last = None
        for f in range(tm["frames"]):
            t = f / FPS
            im = BACK.copy()
            DRAW[sc["name"]](im, ImageDraw.Draw(im), t, tm["markers"], tm["dur"])
            last = im
            im = crossfade(prev, im, t)
            if i == idx[-1] and tm["dur"] - t < 0.6:
                im = Image.blend(Image.new("RGB", (W, H), v5.BG), im, max((tm["dur"] - t) / 0.6, 0))
            p.stdin.write(im.tobytes())
        prev = last
        T += tm["dur"]
    p.stdin.close(); p.wait()
    print(f"wrote {out}: {T:.1f} s")


if __name__ == "__main__":
    main()
