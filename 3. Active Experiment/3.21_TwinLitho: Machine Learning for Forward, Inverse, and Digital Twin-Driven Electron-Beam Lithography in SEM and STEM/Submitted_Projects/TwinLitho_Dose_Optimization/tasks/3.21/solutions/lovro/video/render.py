"""Render a ~2 min captioned explainer for challenge 3.21 (TwinLitho). Frames piped to ffmpeg."""
import subprocess, sys, os, math, functools, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

W, H, FPS, DUR = 1920, 1080, 30, 120.0
OUT = sys.argv[1] if len(sys.argv) > 1 else "out.mp4"
ONLY = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None   # preview times
D = dict(np.load("/private/tmp/claude-501/s/665997255717/scratchpad/vid/data.npz"))

BG = (12, 14, 20, 255); FG = (236, 239, 245); DIM = (140, 148, 165); TEAL = (45, 212, 191); ORANGE = (251, 146, 60)
RED = (244, 63, 94); BLUE = (96, 165, 250); AMBER = (250, 204, 21); PANEL_BG = (22, 26, 36)
AV = "/System/Library/Fonts/Avenir Next.ttc"; MENLO = "/System/Library/Fonts/Menlo.ttc"
FONTS = {"bold": (AV, 0), "demi": (AV, 2), "med": (AV, 5), "reg": (AV, 7), "heavy": (AV, 8), "mono": (MENLO, 0), "monob": (MENLO, 1)}


@functools.lru_cache(None)
def font(kind, size):
    f, i = FONTS[kind]; return ImageFont.truetype(f, size, index=i)


FONTS["sym"] = ("/System/Library/Fonts/LucidaGrande.ttc", 0)


@functools.lru_cache(4096)
def text_img(s, kind, size, color=FG):
    fill = color + (255,) if len(color) == 3 else color
    f = font(kind, size)
    segs = re.split("(→)", s) if (kind not in ("mono", "monob") and "→" in s) else [s]
    widths = [(font("sym", size) if g == "→" else f).getlength(g) for g in segs]
    im = Image.new("RGBA", (int(sum(widths)) + 6, int(size * 1.45) + 8), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    x = 0
    for g, w_ in zip(segs, widths):
        if g == "→":
            dr.text((x, int(size * 0.08)), g, font=font("sym", size), fill=fill)
        else:
            dr.text((x, 0), g, font=f, fill=fill)
        x += w_
    return im


def ease(x):
    x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)


def fade(t, t0, t1, d=0.5):
    if t < t0 or t > t1: return 0.0
    return ease((t - t0) / d) * ease((t1 - t) / d)


def put(canvas, im, xy, a=1.0, anchor="lt"):
    if a <= 0.003: return
    x, y = xy; w, h = im.size
    if anchor[0] == "m": x -= w // 2
    elif anchor[0] == "r": x -= w
    if anchor[1] == "m": y -= h // 2
    if a < 0.999:
        im = im.copy(); im.putalpha(im.getchannel("A").point(lambda v: int(v * a)))
    canvas.alpha_composite(im, (int(x), int(y)))


def txt(canvas, s, xy, kind="reg", size=36, color=FG, a=1.0, anchor="lt"):
    put(canvas, text_img(s, kind, size, color), xy, a, anchor)


def rrect(size, fill, r=18, outline=None, width=2):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], r, fill=fill, outline=outline, width=width)
    return im


# ---------- map images ----------
_cache = {}


def cmap_img(arr, cmap, vmin, vmax, px, key):
    k = (key, px)
    if k not in _cache:
        x = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
        rgb = (colormaps[cmap](x)[..., :3] * 255).astype(np.uint8)
        im = Image.fromarray(rgb).convert("RGBA").resize((px, px), Image.NEAREST)
        _cache[k] = framed(im)
    return _cache[k]


def compare_img(developed, target, px, key):
    """teal = correct inside, orange = missing, red = extra."""
    k = (key, px)
    if k not in _cache:
        d = developed.astype(bool); t = target.astype(bool)
        rgb = np.zeros(t.shape + (3,), np.uint8); rgb[:] = PANEL_BG
        rgb[d & t] = TEAL; rgb[t & ~d] = ORANGE; rgb[d & ~t] = RED
        _cache[k] = framed(Image.fromarray(rgb).convert("RGBA").resize((px, px), Image.NEAREST))
    return _cache[k]


def target_img(t, px, key):
    k = (key, px)
    if k not in _cache:
        rgb = np.zeros(t.shape + (3,), np.uint8); rgb[:] = PANEL_BG; rgb[t.astype(bool)] = (225, 230, 240)
        _cache[k] = framed(Image.fromarray(rgb).convert("RGBA").resize((px, px), Image.NEAREST))
    return _cache[k]


def framed(im):
    out = Image.new("RGBA", (im.size[0] + 4, im.size[1] + 4), (70, 78, 96, 255)); out.paste(im, (2, 2)); return out


def iou(dev, t):
    d = dev.astype(bool); t = t.astype(bool); return (d & t).sum() / max((d | t).sum(), 1)


def legend(canvas, x, y, a):
    for i, (c, s) in enumerate([(TEAL, "printed, correct"), (ORANGE, "missing"), (RED, "extra")]):
        put(canvas, rrect((22, 22), c + (255,), 5), (x, y + 4), a)
        txt(canvas, s, (x + 32, y), "reg", 24, DIM, a)
        x += 60 + text_img(s, "reg", 24, DIM).size[0]


def arrow(canvas, x0, y0, x1, y1, a=1.0, color=DIM, w=4):
    if a <= 0: return
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(layer)
    col = color + (int(255 * a),)
    dr.line([(x0, y0), (x1, y1)], fill=col, width=w)
    ang = math.atan2(y1 - y0, x1 - x0); L = 16
    pts = [(x1, y1), (x1 - L * math.cos(ang - 0.45), y1 - L * math.sin(ang - 0.45)), (x1 - L * math.cos(ang + 0.45), y1 - L * math.sin(ang + 0.45))]
    dr.polygon(pts, fill=col)
    canvas.alpha_composite(layer)


def badge(canvas, s, xy, color, a, size=40, anchor="mm"):
    im = text_img(s, "monob", size, (12, 14, 20)); im = im.crop(im.getbbox())
    b = rrect((im.size[0] + 40, im.size[1] + 28), color + (255,), 14)
    b.alpha_composite(im, (20, 14))
    put(canvas, b, xy, a, anchor)


# ---------- captions ----------
CAPS = [
    (8.5, 13.2, "Goal: choose an electron dose for every pixel so the resist develops into the target pattern."),
    (13.2, 18.2, "The beam's energy spreads out (proximity halo). Only pixels whose exposure reaches 1 develop."),
    (18.2, 23.0, "Uniform dose: the small dots never reach the threshold. IoU 0.00 on this layout."),
    (23.3, 28.2, "The baseline (Physics-35) fits the exposure to 1.4 inside and 0 outside, using squared error."),
    (28.2, 33.0, "But the score only asks which side of the threshold each pixel lands on, so that effort goes to the wrong pixels."),
    (33.0, 37.0, "Baseline: mean IoU 0.32 on the held-out layouts (0.43 on this one)."),
    (37.5, 44.0, "Our approach: skip the proxy and minimise a logistic loss on the developed (thresholded) pattern itself."),
    (44.0, 51.0, "The contrast c starts soft and ends at the hard threshold, so the optimiser does not get stuck early."),
    (51.0, 60.0, "Same layout: IoU 0.43 → 0.97, in 265 ms per layout on average. Mean over the held-out layouts: 0.993."),
    (60.3, 65.6, "Baseline (top) vs ours (bottom). In both rows the planner only knows the nominal process."),
    (65.6, 71.0, "Unseen bowties: mean IoU 1.000 (baseline 0.795), 7 of 8 pixel-perfect. Lines are perfect too."),
    (71.3, 77.0, "We also trained a small U-Net with no dose labels. Its loss runs through a differentiable copy of the twin."),
    (77.0, 83.0, "One pass: 0.968 IoU in 8 ms. It never saw a bowtie during training and scores 0.996 on them."),
    (83.3, 88.0, "The third split shifts the process: 13 % less gain, a wider beam core, and 2 px of extra drift."),
    (88.0, 92.3, "A plan that is near-perfect on the nominal twin drops to 0.22 mean IoU. Robust optimisation only reaches 0.33."),
    (92.3, 97.0, "So we measure the shift: one 5×5 calibration exposure, then we fit gain, core and drift from its developed mask."),
    (97.0, 101.0, "Then we re-plan on the fitted twin: 0.959 mean IoU (baseline 0.082)."),
    (101.3, 107.0, "Results on all three official splits: mean IoU, higher is better."),
    (107.0, 113.0, "Held-out 0.32 → 0.993  ·  Unseen bowties 0.795 → 1.000  ·  Process shift 0.082 → 0.959"),
]


def wrap(s, kind, size, maxw):
    words, lines, cur = s.split(" "), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if font(kind, size).getlength(trial) > maxw and cur:
            lines.append(cur); cur = w_
        else:
            cur = trial
    return lines + [cur]


@functools.lru_cache(64)
def caption_img(s):
    lines = wrap(s, "med", 34, 1560)
    ims = [text_img(l, "med", 34) for l in lines]
    w = max(i.size[0] for i in ims) + 64; h = 48 * len(lines) + 30
    box = rrect((w, h), (0, 0, 0, 170), 16)
    for k, im in enumerate(ims):
        box.alpha_composite(im, ((w - im.size[0]) // 2, 14 + 48 * k))
    return box


def captions(canvas, t):
    for t0, t1, s in CAPS:
        a = fade(t, t0, t1, 0.35)
        if a > 0:
            im = caption_img(s); put(canvas, im, (W // 2, H - 36 - im.size[1]), a, "mt")


def header(canvas, t, t0, t1, s, sub=None):
    a = fade(t, t0, t1, 0.5)
    txt(canvas, s, (110, 40), "demi", 50, FG, a)
    if sub: txt(canvas, sub, (112, 108), "reg", 28, DIM, a)


# ---------- scenes ----------
def s_title(c, t):
    a = fade(t, 0.2, 8.0, 0.8)
    txt(c, "Inverse dose planning", (W // 2, 300), "bold", 104, FG, a, "mt")
    txt(c, "Challenge 3.21  ·  TwinLitho: an e-beam lithography digital twin", (W // 2, 445), "med", 42, TEAL, a, "mt")
    txt(c, "ML for Microscopy Hackathon 3  ·  our approach and results", (W // 2, 515), "reg", 32, DIM, a, "mt")
    keys = ["dots101", "lines101", "rings101", "bowtie203"]
    for i, k in enumerate(keys):
        ai = a * ease((t - 1.2 - 0.25 * i) / 0.8)
        put(c, compare_img(DEVF[k], D[k + "_t"], 160, "tt" + k), (W // 2 - 2 * 200 + 20 + i * 200, 640), ai * 0.85)


def four_panels(c, t, t0, items, y=280, px=320):
    gap = 120; x0 = (W - (4 * px + 3 * gap)) // 2
    for i, (im, label, sub) in enumerate(items):
        a = ease((t - (t0 + 1.6 * i)) / 0.6)
        x = x0 + i * (px + gap)
        put(c, im, (x, y), a)
        txt(c, label, (x + px // 2, y + px + 22), "demi", 28, FG, a, "mt")
        if sub: txt(c, sub, (x + px // 2, y + px + 60), "reg", 24, DIM, a, "mt")
        if i: arrow(c, x - gap + 26, y + px // 2, x - 22, y + px // 2, a)
    return x0, gap


def s_problem(c, t):
    S0, S1 = 8.0, 23.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "The task", "Dose map in, developed resist pattern out. Scored by IoU against the target.")
    k = "dots101"; T = D[k + "_t"]; e = D[k + "_uni_e"]
    items = [(target_img(T, 320, "p_t"), "Target pattern", "what we want printed"),
             (cmap_img(D[k + "_uni_d"], "magma", 0, 4, 320, "p_d"), "Dose map", "naive: uniform 1.6 inside"),
             (cmap_img(e, "inferno", 0, 2, 320, "p_e"), "Exposure", "beam spread + halo"),
             (compare_img(e >= 1, T, 320, "p_dev"), "Developed", "pixels with exposure ≥ 1")]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    four_panels(layer, t, S0 + 0.4, items)
    put(c, layer, (0, 0), g)
    legend(c, 1235, 765, g * ease((t - 15) / 0.6))
    if t > 18.3: badge(c, "IoU 0.00", (1540, 300), RED, g * ease((t - 18.3) / 0.4))


def s_baseline(c, t):
    S0, S1 = 23.0, 37.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "The baseline: Physics-35", "Least-squares fit of the exposure. A proxy for what is scored.")
    k = "dots101"; T = D[k + "_t"]; e = D[k + "_p35_e"]
    items = [(target_img(T, 320, "p_t"), "Target pattern", "same layout (dots/101)"),
             (cmap_img(D[k + "_p35_d"], "magma", 0, 4, 320, "b_d"), "Baseline dose", "fit e ≈ 1.4 in / 0 out"),
             (cmap_img(e, "inferno", 0, 2, 320, "b_e"), "Exposure", ""),
             (compare_img(e >= 1, T, 320, "b_dev"), "Developed", "")]
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    four_panels(layer, t, S0 + 0.4, items)
    put(c, layer, (0, 0), g)
    legend(c, 1235, 765, g * ease((t - 29) / 0.6))
    if t > 33: badge(c, "IoU %.2f" % iou(e >= 1, T), (1540, 300), ORANGE, g * ease((t - 33) / 0.4))


def s_ours(c, t):
    S0, S1 = 37.0, 60.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "Our approach: optimise what is scored", "solver.py  ·  Ours-L")
    bullets = [("Loss on the developed pattern", "σ(c·(e − 1)), class-balanced logistic"),
               ("Exact gradients", "through the twin's adjoint operator"),
               ("L-BFGS-B", "dose cap [0, 4] as box constraints"),
               ("Continuation in contrast", "c = 4 → 8 → 16 → 32 → 64")]
    for i, (b, s) in enumerate(bullets):
        a = g * ease((t - (37.6 + 1.8 * i)) / 0.6)
        y = 250 + i * 135
        put(c, rrect((10, 86), TEAL + (255,), 4), (110, y), a)
        txt(c, b, (145, y - 4), "demi", 38, FG, a)
        txt(c, s, (145, y + 48), "reg", 28, DIM, a)
    k = "dots101"; T = D[k + "_t"]; its = D[k + "_its"]; cs = D[k + "_cs"]; ious = D[k + "_its_iou"]
    A0, A1 = 44.0, 56.5
    n = len(its); j = int(round((n - 1) * min(max((t - A0) / (A1 - A0), 0), 1)))
    tw_ = None
    ap = g * ease((t - 42.5) / 0.8)
    px = 400; xa, xb, y = 930, 1400, 200
    dose_im = cmap_img(its[j], "magma", 0, 4, px, "it_d%d" % j)
    # developed for iterate j: recompute from stored IoU path? need the exposure: use cached per-iterate developed
    dev = DEV[j]
    put(c, dose_im, (xa, y), ap); put(c, compare_img(dev, T, px, "it_c%d" % j), (xb, y), ap)
    txt(c, "dose map", (xa + px // 2, y + px + 14), "demi", 28, FG, ap, "mt")
    txt(c, "developed vs target", (xb + px // 2, y + px + 14), "demi", 28, FG, ap, "mt")
    # counters
    txt(c, "iteration %3d   c = %-2d" % (j, cs[j]), (xa, 132), "mono", 30, DIM, ap)
    col = ORANGE if ious[j] < 0.9 else TEAL
    badge(c, "IoU %.2f" % ious[j], (xb + px, 150), col, ap, 34, "rm")
    # IoU curve
    gx, gy, gw, gh = 930, 690, 874, 150
    if ap > 0:
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
        dr.rectangle([gx, gy, gx + gw, gy + gh], outline=(60, 66, 82, 255), width=2)
        yb = gy + gh - 0.43 * gh
        for xx in range(gx, gx + gw, 18): dr.line([(xx, yb), (xx + 9, yb)], fill=ORANGE + (200,), width=2)
        pts = [(gx + gw * i / (n - 1), gy + gh - ious[i] * gh) for i in range(j + 1)]
        if len(pts) > 1: dr.line(pts, fill=TEAL + (255,), width=4)
        # contrast stage boundaries
        for i in range(1, j + 1):
            if cs[i] != cs[i - 1]:
                xx = gx + gw * i / (n - 1); dr.line([(xx, gy), (xx, gy + gh)], fill=(90, 98, 120, 255), width=1)
        put(c, lay, (0, 0), ap)
        txt(c, "IoU per iteration", (gx, gy + gh + 8), "reg", 22, DIM, ap)
        txt(c, "- - baseline 0.43", (gx + gw, gy + gh + 8), "reg", 22, ORANGE, ap, "rt")


def s_gallery(c, t):
    S0, S1 = 60.0, 71.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "Every layout family", "lines · dots · rings on held-out seeds; bowties never seen while tuning")
    keys = [("dots101", "dots"), ("lines101", "lines"), ("rings101", "rings"), ("bowtie203", "bowtie (unseen)")]
    px = 240; gap = 110; x0 = 400; rows = [(205, "Physics-35", "_p35_e"), (545, "Ours-L", None)]
    for ri, (y, name, ek) in enumerate(rows):
        a = g * ease((t - (60.4 + 1.4 * ri)) / 0.6)
        txt(c, name, (x0 - 50, y + px // 2), "demi", 36, ORANGE if ri == 0 else TEAL, a, "rm")
        for i, (k, lab) in enumerate(keys):
            T = D[k + "_t"]
            dev = (D[k + ek] >= 1) if ek else DEVF[k]
            x = x0 + i * (px + gap)
            put(c, compare_img(dev, T, px, "g%s%d" % (k, ri)), (x, y), a)
            txt(c, "IoU %.3f" % iou(dev, T), (x + px // 2, y + px + 10), "mono", 26, FG, a, "mt")
            if ri == 0: txt(c, lab, (x + px // 2, 160), "demi", 28, DIM, a, "mt")


def box(c, s, xy, wh, a, color=FG, fill=(28, 33, 46, 255), outline=(80, 90, 112, 255)):
    b = rrect(wh, fill, 14, outline, 2)
    lines = s.split("\n")
    for i, l in enumerate(lines):
        im = text_img(l, "demi", 26, color)
        b.alpha_composite(im, ((wh[0] - im.size[0]) // 2, (wh[1] - 36 * len(lines)) // 2 + 36 * i - 2))
    put(c, b, xy, a)


def s_ml(c, t):
    S0, S1 = 71.0, 83.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "A physics-trained U-Net, no labels", "mlmodel.py  ·  Ours-ML")
    names = ["target\nlayout", "U-Net", "dose map", "differentiable\ntwin (torch)", "developed\npattern", "same loss\nas Ours-L"]
    bw, bh, gap, y = 230, 100, 52, 400; x0 = (W - (6 * bw + 5 * gap)) // 2
    k = "dots101"
    thumbs = {0: target_img(D[k + "_t"], 160, "m_t"), 2: cmap_img(D[k + "_unet_d"], "magma", 0, 4, 160, "m_d"),
              4: compare_img(_tw.forward(D[k + "_unet_d"]) >= 1, D[k + "_t"], 160, "m_c")}
    for i, nm in enumerate(names):
        a = g * ease((t - (71.4 + 0.45 * i)) / 0.5)
        x = x0 + i * (bw + gap)
        hl = i in (1, 3)
        box(c, nm, (x, y), (bw, bh), a, TEAL if hl else FG, outline=(TEAL + (255,)) if hl else (80, 90, 112, 255))
        if i in thumbs: put(c, thumbs[i], (x + bw // 2, y - 200), a, "mt")
        if i: arrow(c, x - gap + 6, y + bh // 2, x - 8, y + bh // 2, a)
    a = g * ease((t - 74.5) / 0.6)
    if a > 0:
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
        xl = x0 + 5 * (bw + gap) + bw // 2; xu = x0 + bw + gap + bw // 2; yb = y + bh + 55
        col = AMBER + (255,)
        dr.line([(xl, y + bh + 4), (xl, yb), (xu, yb)], fill=col, width=4)
        put(c, lay, (0, 0), a)
        arrow(c, xu, yb, xu, y + bh + 10, a, AMBER)
        txt(c, "backprop: trained on generic shapes, never on dose labels", ((xl + xu) // 2, yb + 10), "med", 26, AMBER, a, "mt")
    stats = [("0.968", "IoU, one forward pass", "8 ms per layout"), ("0.996", "on bowties", "a shape it never saw"),
             ("0.992", "U-Net + short refine", "98 ms per layout")]
    cw, ch = 560, 150; cx0 = (W - (3 * cw + 2 * 40)) // 2
    for i, (big, l1, l2) in enumerate(stats):
        a = g * ease((t - (77.2 + 0.6 * i)) / 0.5)
        x = cx0 + i * (cw + 40); yy = 650
        put(c, rrect((cw, ch), (22, 30, 40, 255), 16, (45, 80, 90, 255)), (x, yy), a)
        txt(c, big, (x + 28, yy + 30), "bold", 64, TEAL, a)
        txt(c, l1, (x + 258, yy + 36), "demi", 28, FG, a)
        txt(c, l2, (x + 258, yy + 80), "reg", 26, DIM, a)


def s_shift(c, t):
    S0, S1 = 83.0, 101.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "Process shift: measure it, then plan", "calib.py  ·  Ours closed-loop")
    T = D["sh_t"]; px = 320; gap = 90; x0 = 150
    r1 = [(target_img(T, px, "s_t"), "target (rings/101)"),
          (cmap_img(D["sh_dnom"], "magma", 0, 4, px, "s_dn"), "plan on nominal twin"),
          (compare_img(D["sh_rnom"] >= 1, T, px, "s_rn"), "developed, shifted process")]
    r2 = [(cmap_img(D["sh_cal"], "magma", 0, 4, px, "s_cal"), "1 calibration exposure"),
          (target_img(D["sh_obs"], px, "s_obs"), "observed developed mask"),
          (compare_img(D["sh_rcl"] >= 1, T, px, "s_rc"), "re-planned, shifted process")]
    for ri, (row, y, ts) in enumerate([(r1, 150, 83.5), (r2, 560, 92.3)]):
        for i, (im, lab) in enumerate(row):
            a = g * ease((t - (ts + 0.9 * i)) / 0.5)
            x = x0 + i * (px + gap)
            put(c, im, (x, y), a)
            txt(c, lab, (x + px // 2, y + px + 12), "demi", 26, FG, a, "mt")
            if i: arrow(c, x - gap + 18, y + px // 2, x - 14, y + px // 2, a)
    xb = x0 + 2 * (px + gap)
    badge(c, "IoU %.2f" % iou(D["sh_rnom"] >= 1, T), (xb + px - 10, 150 + 30), RED, g * ease((t - 86.2) / 0.4), 30, "rm")
    badge(c, "IoU %.2f" % iou(D["sh_rcl"] >= 1, T), (xb + px - 10, 560 + 30), TEAL, g * ease((t - 97.0) / 0.4), 30, "rm")
    # right column: process numbers
    xr = 1370
    a = g * ease((t - 83.8) / 0.6)
    put(c, rrect((420, 300), (26, 22, 30, 255), 16, (110, 60, 75, 255)), (xr, 150), a)
    txt(c, "hidden process change", (xr + 28, 170), "demi", 28, RED, a)
    for i, (k_, v) in enumerate([("gain", "1.00 → 0.87"), ("beam core", "1.10 → 1.35"), ("drift", "(2,−1) → (4,0)")]):
        txt(c, k_, (xr + 28, 230 + 60 * i), "reg", 28, DIM, a); txt(c, v, (xr + 392, 230 + 60 * i), "mono", 28, FG, a, "rt")
    a = g * ease((t - 94.0) / 0.6)
    gf, cf, dx, dy = D["sh_fit"]
    put(c, rrect((420, 300), (20, 32, 34, 255), 16, (45, 120, 110, 255)), (xr, 560), a)
    txt(c, "fitted from the mask", (xr + 28, 580), "demi", 28, TEAL, a)
    for i, (k_, v) in enumerate([("gain", "%.3f" % gf), ("beam core", "%.3f" % cf), ("drift", "(%d,%d)" % (dx, dy))]):
        txt(c, k_, (xr + 28, 640 + 60 * i), "reg", 28, DIM, a); txt(c, v, (xr + 392, 640 + 60 * i), "mono", 28, FG, a, "rt")


SUMMARY = {  # results/summary.json (official splits, notebook metrics)
    "Held-out layouts": {"Uniform": 0.129, "Physics-35": 0.320, "Ours-L": 0.993, "Ours-ML": 0.968, "Ours closed-loop": 0.989},
    "Unseen bowties": {"Uniform": 0.652, "Physics-35": 0.795, "Ours-L": 1.000, "Ours-ML": 0.996, "Ours closed-loop": 1.000},
    "Process shift": {"Uniform": 0.003, "Physics-35": 0.082, "Ours-L": 0.220, "Ours-ML": 0.212, "Ours closed-loop": 0.959},
}
MCOL = {"Uniform": (90, 96, 112), "Physics-35": ORANGE, "Ours-L": TEAL, "Ours-ML": BLUE, "Ours closed-loop": AMBER}


def s_results(c, t):
    S0, S1 = 101.0, 113.0; g = fade(t, S0, S1, 0.5)
    header(c, t, S0, S1, "Results", "official TwinLitho splits, notebook metrics, mean IoU  (results/summary.json)")
    gx, gy, gw, gh = 230, 255, 1500, 520
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        yy = gy + gh - v * gh
        dr.line([(gx, yy), (gx + gw, yy)], fill=(48, 54, 68, 255), width=1)
    put(c, lay, (0, 0), g)
    for v in (0, 0.5, 1.0):
        txt(c, "%.1f" % v, (gx - 20, gy + gh - v * gh), "mono", 22, DIM, g, "rm")
    gw_ = gw / 3; bw = 76; bg = 14
    for gi, (sp, vals) in enumerate(SUMMARY.items()):
        cx = gx + gw_ * gi + gw_ / 2; n = len(vals); x0 = cx - (n * bw + (n - 1) * bg) / 2
        txt(c, sp, (int(cx), gy + gh + 18), "demi", 30, FG, g, "mt")
        for mi, (m, v) in enumerate(vals.items()):
            grow = ease((t - (101.6 + 0.25 * gi + 0.12 * mi)) / 1.6)
            hh = max(v * gh * grow, 2)
            x = x0 + mi * (bw + bg)
            put(c, rrect((bw, int(hh) + 6), MCOL[m] + (255,), 6), (int(x), int(gy + gh - hh)), g)
            if grow > 0.95:
                txt(c, "%.3f" % v, (int(x + bw / 2), int(gy + gh - hh - 34)), "mono", 22, FG, g * ease((grow - 0.95) / 0.05), "mt")
    # legend
    lx = 330
    for m, col in MCOL.items():
        put(c, rrect((24, 24), col + (255,), 5), (lx, 168), g)
        txt(c, m, (lx + 34, 163), "reg", 26, FG, g)
        lx += 70 + text_img(m, "reg", 26).size[0]


def s_end(c, t):
    S0, S1 = 113.0, 120.0; g = fade(t, S0, S1 + 0.6, 0.6)
    txt(c, "Takeaways", (W // 2, 200), "bold", 72, FG, g, "mt")
    pts = ["Optimise the quantity that is scored, not a proxy.",
           "Physics can stand in for labels: the twin trains the network.",
           "Drift must be measured, and one calibration exposure is enough."]
    for i, p in enumerate(pts):
        a = g * ease((t - (113.6 + 0.9 * i)) / 0.6)
        txt(c, "%d" % (i + 1), (370, 365 + 110 * i), "bold", 56, TEAL, a, "lt")
        txt(c, p, (440, 375 + 110 * i), "med", 42, FG, a)
    a = g * ease((t - 116.5) / 0.6)
    txt(c, "Tuned only on validation seeds 300–303, never on test, bowtie or shifted-process cases  ·  Apple M5, CPU only",
        (W // 2, 780), "reg", 26, DIM, a, "mt")
    txt(c, "Challenge 3.21 · TwinLitho  ·  ML for Microscopy Hackathon 3", (W // 2, 830), "demi", 30, TEAL, a, "mt")


SCENES = [(0, 8.0, s_title), (8.0, 23.0, s_problem), (23.0, 37.0, s_baseline), (37.0, 60.0, s_ours), (60.0, 71.0, s_gallery),
          (71.0, 83.0, s_ml), (83.0, 101.0, s_shift), (101.0, 113.0, s_results), (113.0, 120.0, s_end)]
CHAPTERS = ["Intro", "Task", "Baseline", "Our method", "Layouts", "U-Net", "Process shift", "Results", "Takeaways"]

# developed patterns of the optimiser iterates (for the animation and gallery)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bench import PROCESS, TwinLitho  # noqa: E402
_tw = TwinLitho(PROCESS)
DEV = [_tw.forward(d) >= 1 for d in D["dots101_its"]]
DEVF = {k: _tw.forward(D[k + "_its"][-1]) >= 1 for k in ("dots101", "lines101", "rings101", "bowtie203")}
assert abs(iou(DEV[-1], D["dots101_t"]) - D["dots101_its_iou"][-1]) < 2e-3, (iou(DEV[-1], D["dots101_t"]), D["dots101_its_iou"][-1])


def frame(t):
    c = Image.new("RGBA", (W, H), BG)
    for i, (a, b, fn) in enumerate(SCENES):
        if a - 0.6 <= t <= b + 0.6:
            fn(c, t)
    if 8.0 <= t < 113.0:
        ci = max(i for i, (a, b, _) in enumerate(SCENES) if t >= a)
        txt(c, "3.21 TwinLitho  ·  %s" % CHAPTERS[ci], (W - 60, 50), "med", 24, DIM, fade(t, 8.0, 113.0, 0.6), "rt")
    captions(c, t)
    # progress bar
    dr = ImageDraw.Draw(c); dr.rectangle([0, H - 5, int(W * t / DUR), H], fill=TEAL + (255,))
    # global fade in/out
    gl = ease(t / 0.6) * ease((DUR - t) / 0.8)
    if gl < 1:
        c = Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 255)), c, gl)
    return c.convert("RGB")


if __name__ == "__main__":
    if ONLY:
        for tt in ONLY:
            frame(tt).save(OUT.replace(".mp4", "_%05.1f.png" % tt))
        sys.exit()
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT],
                         stdin=subprocess.PIPE)
    N = int(DUR * FPS)
    for f in range(N):
        p.stdin.write(frame(f / FPS).tobytes())
        if f % 300 == 0: print("frame", f, "/", N, flush=True)
    p.stdin.close(); p.wait()
    print("done", OUT)
