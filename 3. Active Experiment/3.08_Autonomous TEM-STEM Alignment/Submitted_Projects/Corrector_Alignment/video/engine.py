"""Animated-lesson renderer.

A scene is a static background plus timed elements (bullets, equations, figures,
matplotlib animations) and timed overlays (highlight, underline, box, strike).
Frames are composited with PIL and piped to ffmpeg as raw RGB.
"""
import io
import math
import os
import re
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from fontTools.ttLib import TTFont

import anims

matplotlib.rcParams["savefig.transparent"] = True

W, H, FPS = 1920, 1080, 24
INK = (27, 31, 59)
AMBER = (233, 162, 59)
TEAL = (31, 138, 132)
RED = (200, 85, 61)
MUTED = (107, 112, 128)
CARD = (242, 244, 248)
TIPBG = (255, 243, 220)
WHITE = (255, 255, 255)
NAVY2 = (38, 43, 82)
SOFT = (216, 220, 235)
HLY = (255, 214, 64)
CHECKBG = (227, 242, 241)
DKORANGE = (150, 50, 0)

FD = r"C:\Windows\Fonts"
F_BODY = (os.path.join(FD, "calibri.ttf"), 0)
F_BOLD = (os.path.join(FD, "calibrib.ttf"), 0)
F_HEAD = (os.path.join(FD, "cambriab.ttf"), 0)
FALLBACK = [(os.path.join(FD, "cambria.ttc"), 1), (os.path.join(FD, "seguisym.ttf"), 0),
            (os.path.join(FD, "arial.ttf"), 0)]

FADE, RISE = 0.35, 14


def hexc(c):
    return "#%02x%02x%02x" % c


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return 1 - (1 - p) ** 3


# ------------------------------------------------------------------ fonts & text
@lru_cache(maxsize=None)
def font(spec, size):
    return ImageFont.truetype(spec[0], size, index=spec[1])


@lru_cache(maxsize=None)
def coverage(spec):
    tt = TTFont(spec[0], fontNumber=spec[1], lazy=True)
    cm = set(tt.getBestCmap().keys())
    tt.close()
    return frozenset(cm)


def split_fonts(text, primary):
    chain = [primary] + FALLBACK
    out = []
    for ch in text:
        spec = primary if ch.isspace() else next((s for s in chain if ord(ch) in coverage(s)), primary)
        if out and out[-1][0] == spec:
            out[-1][1] += ch
        else:
            out.append([spec, ch])
    return out


def text_width(text, primary, size):
    return sum(font(s, size).getlength(t) for s, t in split_fonts(text, primary))


def draw_text(draw, x, y_base, text, primary, size, fill):
    for s, t in split_fonts(text, primary):
        f = font(s, size)
        draw.text((x, y_base), t, font=f, fill=fill, anchor="ls")
        x += f.getlength(t)
    return x


FUNC_GAP = re.compile(r"(?<=[A-Za-z0-9}\)])\\(cos|sin|exp|ln|det)\b")


@lru_cache(maxsize=None)
def math_img(tex, px, color=INK, family="stixsans"):
    tex = FUNC_GAP.sub(r"\\,\\\1", tex)          # "9\cos" -> "9 cos" (mathtext adds no space)
    prop = FontProperties(family="DejaVu Sans", size=px, math_fontfamily=family)
    buf = io.BytesIO()
    depth = mathtext.math_to_image(tex, buf, prop=prop, dpi=72, format="png", color=hexc(color))
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    im.load()
    return im, float(depth)


RICH_RE = re.compile(r"(\$[^$]+\$|\*\*)")


def rich_words(s):
    words, cur, bold = [], [], False
    for tok in RICH_RE.split(s):
        if not tok:
            continue
        if tok == "**":
            bold = not bold
            continue
        if len(tok) > 1 and tok.startswith("$") and tok.endswith("$"):
            cur.append(("math", tok, bold))
            continue
        for k, p in enumerate(tok.split(" ")):
            if k > 0 and cur:
                words.append(cur)
                cur = []
            if p:
                cur.append(("text", p, bold))
    if cur:
        words.append(cur)
    return words


def norm_word(s):
    return re.sub(r"[^0-9a-z]", "", s.lower())


def render_rich(text, px, max_w, color=INK, indent=0, line_gap=0.22, bold_color=None):
    """Lay out rich text (**bold**, $math$) -> (RGBA image, word boxes, first baseline)."""
    words = rich_words(text)
    asc0, desc0 = font(F_BODY, px).getmetrics()
    sp = text_width(" ", F_BODY, px)
    meas = []
    for w in words:
        items, ww = [], 0.0
        for kind, txt, bold in w:
            if kind == "text":
                wid = text_width(txt, F_BOLD if bold else F_BODY, px)
                items.append((kind, txt, bold, wid, None))
            else:
                im, dep = math_img(txt, px, color, "stix")
                wid = im.width
                items.append((kind, txt, bold, wid, (im, dep)))
            ww += wid
        meas.append((w, items, ww))
    lines, cur, cw = [], [], 0.0
    avail = max_w - indent
    for m in meas:
        add = m[2] + (sp if cur else 0)
        if cur and cw + add > avail:
            lines.append(cur)
            cur, cw, add = [], 0.0, m[2]
        cur.append(m)
        cw += add
    if cur:
        lines.append(cur)
    lm = []
    for ln in lines:
        a, d = asc0, desc0
        for _, items, _ in ln:
            for kind, txt, bold, wid, mi in items:
                if mi:
                    im, dep = mi
                    a, d = max(a, im.height - dep), max(d, dep)
        lm.append((a, d))
    gap = int(px * line_gap)
    height = int(sum(a + d for a, d in lm) + gap * (len(lines) - 1)) + 2
    width = int(indent + max(sum(m[2] for m in ln) + sp * (len(ln) - 1) for ln in lines)) + 4
    mask = Image.new("L", (width, height), 0)
    bmask = Image.new("L", (width, height), 0)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dm, db = ImageDraw.Draw(mask), ImageDraw.Draw(bmask)
    boxes, y, first_base = [], 0.0, None
    for ln, (a, d) in zip(lines, lm):
        base = y + a
        if first_base is None:
            first_base = base
        x = float(indent)
        for w, items, ww in ln:
            x0 = x
            for kind, txt, bold, wid, mi in items:
                if kind == "text":
                    draw_text(db if (bold and bold_color) else dm, x, base, txt, F_BOLD if bold else F_BODY, px, 255)
                else:
                    im, dep = mi
                    layer.alpha_composite(im, (int(round(x)), int(round(base - (im.height - dep)))))
                x += wid
            boxes.append((norm_word("".join(p[1] for p in w)), x0, y, x, y + a + d))
            x += sp
        y += a + d + gap
    out = Image.new("RGBA", (width, height), color + (0,))
    out.putalpha(mask)
    if bold_color:
        bl = Image.new("RGBA", (width, height), bold_color + (0,))
        bl.putalpha(bmask)
        out.alpha_composite(bl)
    out.alpha_composite(layer)
    return out, boxes, first_base


@lru_cache(maxsize=None)
def dot_img(r, color):
    s = 4
    big = Image.new("RGBA", (2 * r * s + 4, 2 * r * s + 4), (0, 0, 0, 0))
    ImageDraw.Draw(big).ellipse((2, 2, 2 + 2 * r * s, 2 + 2 * r * s), fill=color + (255,))
    return big.resize((big.width // s, big.height // s), Image.LANCZOS)


def bullet_img(text, px, max_w, color=INK, mark="dot", mark_color=AMBER):
    indent = int(px * 0.95) if mark else 0
    img, boxes, base = render_rich(text, px, max_w, color=color, indent=indent)
    if mark == "dot":
        r = max(4, int(px * 0.15))
        d = dot_img(r, mark_color)
        img.alpha_composite(d, (int(px * 0.12), int(base - px * 0.33 - d.height / 2)))
    elif mark == "check":
        mk = Image.new("L", img.size, 0)
        draw_text(ImageDraw.Draw(mk), 0, base, "✓", F_BOLD, px, 255)
        col = Image.new("RGBA", img.size, mark_color + (0,))
        col.putalpha(mk)
        img.alpha_composite(col)
    return img, boxes


@lru_cache(maxsize=None)
def matrix_img(label, rows, right, px, color=INK):
    ent = [[math_img("$%s$" % c, int(px * 0.9), color, "stix")[0] for c in r] for r in rows]
    n_r, n_c = len(rows), len(rows[0])
    cw = max(e.width for r in ent for e in r) + px * 0.9
    rh = max(e.height for r in ent for e in r) + px * 0.32
    lab = math_img(label, px, color, "stix")[0] if label else None
    rt = math_img(right, px, color, "stix")[0] if right else None
    br = px * 0.22
    wm = n_c * cw + 2 * br + 8
    hm = n_r * rh + 8
    width = (lab.width + 10 if lab else 0) + wm + (rt.width + 10 if rt else 0)
    height = max(hm, lab.height if lab else 0, rt.height if rt else 0)
    img = Image.new("RGBA", (int(width) + 4, int(height) + 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x, cy = 0.0, height / 2 + 2
    if lab:
        img.alpha_composite(lab, (0, int(cy - lab.height / 2)))
        x = lab.width + 10
    top, bot = cy - hm / 2, cy + hm / 2
    lw = max(2, int(px * 0.06))
    d.line([(x + br, top), (x, top), (x, bot), (x + br, bot)], fill=color + (255,), width=lw)
    for i, r in enumerate(ent):
        for j, e in enumerate(r):
            ex = x + br + 4 + j * cw + (cw - e.width) / 2
            ey = top + 4 + i * rh + (rh - e.height) / 2
            img.alpha_composite(e, (int(ex), int(ey)))
    xr = x + 2 * br + 8 + n_c * cw
    d.line([(xr - br, top), (xr, top), (xr, bot), (xr - br, bot)], fill=color + (255,), width=lw)
    if rt:
        img.alpha_composite(rt, (int(xr + 10), int(cy - rt.height / 2)))
    return img


def eq_render(parts, px, color=INK):
    """parts: [(spec, t_on)] -> [(img, x, y, t_on)], width, height (baseline-aligned)."""
    rend = []
    for spec, ton in parts:
        if isinstance(spec, tuple) and spec[0] == "matrix":
            im = matrix_img(spec[1], spec[2], spec[3], px, color)
            dep = im.height / 2 - px * 0.25
        else:
            # display equations: full-size fractions read better on video
            im, dep = math_img(spec.replace(r"\frac", r"\dfrac"), px, color, "stix")
        rend.append((im, dep, ton))
    asc = max(im.height - dep for im, dep, _ in rend)
    desc = max(dep for im, dep, _ in rend)
    x, out = 0, []
    for im, dep, ton in rend:
        out.append((im, x, asc - (im.height - dep), ton))
        x += im.width
    return out, x, asc + desc


def rounded(size, radius, fill, ss=3):
    w, h = size
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius * ss, fill=fill)
    return big.resize((w, h), Image.LANCZOS)


def rounded_outline(size, radius, color, width, ss=3):
    w, h = size
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle((width * ss // 2, width * ss // 2, w * ss - 1 - width * ss // 2,
                                           h * ss - 1 - width * ss // 2), radius * ss, outline=color + (255,),
                                          width=width * ss)
    return big.resize((w, h), Image.LANCZOS)


def with_alpha(im, a):
    if a >= 0.999:
        return im
    im = im.copy()
    im.putalpha(im.getchannel("A").point(lambda v: int(v * a)))
    return im


# ------------------------------------------------------------------ scene objects
class Piece:
    def __init__(self, img, x, y, t_on):
        self.img, self.x, self.y, self.t_on = img, x, y, t_on
        self.dims = []          # (t, target_factor)
        self.rise = RISE

    def factor(self, t):
        f = 1.0
        for td, target in self.dims:
            if t >= td:
                f = 1 + (target - 1) * ease((t - td) / 0.4)
        return f

    def state(self, t):
        if t < self.t_on:
            return (0.0, 0)
        p = ease((t - self.t_on) / FADE)
        return (round(p * self.factor(t), 2), int(round((1 - p) * self.rise)))

    def draw(self, im, t):
        a, rise = self.state(t)
        if a <= 0:
            return
        im.alpha_composite(with_alpha(self.img, a), (int(self.x), int(self.y + rise)))

    @property
    def rect(self):
        return (self.x, self.y, self.x + self.img.width, self.y + self.img.height)


class Element:
    def __init__(self, eid, pieces, boxes=None, origin=(0, 0)):
        self.id, self.pieces, self.boxes, self.origin = eid, pieces, boxes or [], origin

    @property
    def rect(self):
        rs = [p.rect for p in self.pieces]
        return (min(r[0] for r in rs), min(r[1] for r in rs), max(r[2] for r in rs), max(r[3] for r in rs))

    def draw(self, im, t):
        for p in self.pieces:
            p.draw(im, t)

    def key(self, t):
        return tuple(p.state(t) for p in self.pieces)


class Overlay:
    under = False
    dur = 0.5

    def __init__(self, t0):
        self.t0 = t0
        self._cache = None

    def prog(self, t):
        return 0.0 if t < self.t0 else ease((t - self.t0) / self.dur)

    def key(self, t):
        return round(self.prog(t), 3)


class Highlight(Overlay):
    under, dur = True, 0.55

    def __init__(self, t0, rects):
        super().__init__(t0)
        self.rects = [(int(x0 - 8), int(y0 - 2), int(x1 + 8), int(y1 + 2)) for x0, y0, x1, y1 in rects]
        self.layers = [rounded((r[2] - r[0], r[3] - r[1]), 8, HLY + (125,)) for r in self.rects]
        self.total = sum(r[2] - r[0] for r in self.rects)

    def draw(self, im, t):
        p = self.prog(t)
        if p <= 0:
            return
        left = p * self.total
        for r, lay in zip(self.rects, self.layers):
            w = r[2] - r[0]
            show = int(min(w, left))
            if show > 2:
                im.alpha_composite(lay.crop((0, 0, show, lay.height)), (r[0], r[1]))
            left -= w
            if left <= 0:
                break


class Underline(Overlay):
    dur = 0.45

    def __init__(self, t0, rects, color=AMBER):
        super().__init__(t0)
        self.rects, self.color = rects, color
        self.total = sum(r[2] - r[0] for r in rects)

    def draw(self, im, t):
        p = self.prog(t)
        if p <= 0:
            return
        d = ImageDraw.Draw(im)
        left = p * self.total
        for x0, y0, x1, y1 in self.rects:
            w = x1 - x0
            show = min(w, left)
            if show > 1:
                d.rectangle((x0, y1 + 3, x0 + show, y1 + 9), fill=self.color + (255,))
            left -= w
            if left <= 0:
                break


class Box(Overlay):
    dur = 0.4

    def __init__(self, t0, rect, color=RED):
        super().__init__(t0)
        x0, y0, x1, y1 = rect
        self.r = (int(x0 - 12), int(y0 - 8), int(x1 + 12), int(y1 + 8))
        self.layer = rounded_outline((self.r[2] - self.r[0], self.r[3] - self.r[1]), 14, color, 5)

    def draw(self, im, t):
        p = self.prog(t)
        if p <= 0:
            return
        s = 1 + 0.18 * (1 - p)
        lay = self.layer
        if s > 1.001:
            lay = lay.resize((int(lay.width * s), int(lay.height * s)), Image.BILINEAR)
        lay = with_alpha(lay, p)
        cx, cy = (self.r[0] + self.r[2]) / 2, (self.r[1] + self.r[3]) / 2
        x, y = int(cx - lay.width / 2), int(cy - lay.height / 2)
        if x >= 0 and y >= 0 and x + lay.width <= W and y + lay.height <= H:
            im.alpha_composite(lay, (x, y))


class Strike(Overlay):
    dur = 0.35

    def __init__(self, t0, rect, color=RED):
        super().__init__(t0)
        self.rect, self.color = rect, color

    def draw(self, im, t):
        p = self.prog(t)
        if p <= 0:
            return
        x0, y0, x1, y1 = self.rect
        ym = (y0 + y1) / 2
        d = ImageDraw.Draw(im)
        d.line((x0 + 3, ym + 6, x0 + 3 + (x1 - x0) * p, ym + 6 - 12 * p), fill=self.color + (255,), width=5)


def tint(im, color):
    out = Image.new("RGBA", im.size, color + (0,))
    out.putalpha(im.getchannel("A"))
    return out


class Fly(Overlay):
    """A copy of a number lifts off where it is and lands where it gets used."""
    dur = 1.1

    def __init__(self, t0, img, src, dst, color=RED):
        super().__init__(t0)
        self.img = tint(img, color)
        self.glow = rounded((img.width + 28, img.height + 18), 14, HLY + (170,))
        self.src, self.dst = src, dst

    def live(self, t):
        return self.t0 <= t <= self.t0 + self.dur + 0.35

    def key(self, t):
        return int((t - self.t0) * FPS) if self.live(t) else None

    def draw(self, im, t):
        if not self.live(t):
            return
        u = min(1.0, (t - self.t0) / self.dur)
        u = u * u * (3 - 2 * u)
        x = self.src[0] + (self.dst[0] - self.src[0]) * u
        y = self.src[1] + (self.dst[1] - self.src[1]) * u - 80 * math.sin(math.pi * u)
        a = 1.0 if t <= self.t0 + self.dur else max(0.0, 1 - (t - self.t0 - self.dur) / 0.35)
        for lay, ox, oy in ((self.glow, -14, -9), (self.img, 0, 0)):
            px, py = int(x + ox), int(y + oy)
            lay = with_alpha(lay, a)
            cx0, cy0 = max(0, -px), max(0, -py)
            cx1, cy1 = min(lay.width, W - px), min(lay.height, H - py)
            if cx1 > cx0 and cy1 > cy0:
                im.alpha_composite(lay.crop((cx0, cy0, cx1, cy1)), (px + cx0, py + cy0))


class Think(Overlay):
    """'Think…' pill with a draining ring during a narration pause."""

    def __init__(self, t0, t1):
        super().__init__(t0)
        self.t1 = t1
        self.base = rounded((250, 74), 37, TEAL + (255,))
        mk = Image.new("L", self.base.size, 0)
        draw_text(ImageDraw.Draw(mk), 86, 49, "Think…", F_BOLD, 34, 255)
        txt = Image.new("RGBA", self.base.size, WHITE + (0,))
        txt.putalpha(mk)
        self.base.alpha_composite(txt)

    def key(self, t):
        if t < self.t0 or t > self.t1 + 0.3:
            return None
        return int((t - self.t0) * 12)

    def draw(self, im, t):
        if t < self.t0 or t > self.t1 + 0.3:
            return
        a = min(1.0, (t - self.t0) / 0.25, max(0.0, (self.t1 + 0.3 - t) / 0.3))
        lay = self.base.copy()
        frac = min(1.0, (t - self.t0) / max(0.1, self.t1 - self.t0))
        ss = 3
        ring = Image.new("RGBA", (56 * ss, 56 * ss), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ring)
        rd.ellipse((4 * ss, 4 * ss, 52 * ss, 52 * ss), outline=(255, 255, 255, 90), width=6 * ss)
        rd.arc((4 * ss, 4 * ss, 52 * ss, 52 * ss), -90 + 360 * frac, 270, fill=(255, 255, 255, 255), width=6 * ss)
        lay.alpha_composite(ring.resize((56, 56), Image.LANCZOS), (14, 9))
        im.alpha_composite(with_alpha(lay, a), (W - 250 - 90, 150))


class AnimBlock:
    def __init__(self, spec, rect, resolve, markers):
        self.fn = getattr(anims, spec["fn"])
        self.kw = spec["kw"]
        self.ev = {}
        for k, v in spec["ev"].items():
            self.ev[k] = None if v is None else resolve(v)
        self.cont = None if spec["cont"] is None else resolve(spec["cont"])
        self.t_on = resolve(spec["at"]) if spec.get("at") is not None else 0.0
        self.rect = rect
        x0, y0, x1, y1 = rect
        self.w, self.h = int(x1 - x0), int(y1 - y0)
        self.fig = plt.figure(figsize=(self.w / 100, self.h / 100), dpi=100)
        self.fig.patch.set_facecolor("white")
        self.fig.patch.set_alpha(1.0)
        self.t = 0.0
        self._key, self._img = None, None

    def evt(self, name):
        m = re.match(r"^([A-Za-z_]\w*)\s*([+-]\s*[\d.]+)?$", name)
        base, off = m.group(1), float(m.group(2).replace(" ", "")) if m.group(2) else 0.0
        if base not in self.ev:          # an event the scene never cues never happens
            return 1e9
        te = self.ev[base]
        if te is None:                   # cued as None: on from the start
            return -1e9
        return te + off

    def P(self, name, dur=0.6):
        if name is None:
            return 1.0
        te = self.evt(name)
        return 0.0 if self.t < te else ease((self.t - te) / dur)

    def S(self, name):
        return self.t - self.evt(name)

    def key(self, t, fi):
        k = []
        for te in self.ev.values():
            if te is None:
                continue
            k.append(int(min(max((t - te) * FPS, -1), 3.5 * FPS)))
        if self.cont is not None and t >= self.cont:
            k.append(fi)
        a = 0.0 if t < self.t_on else round(ease((t - self.t_on) / FADE), 2)
        return (tuple(k), a)

    def draw(self, im, t, fi):
        if t < self.t_on:
            return
        k = self.key(t, fi)
        if k[0] != (self._key[0] if self._key else None) or self._img is None:
            self.t = t
            self.fig.clf()
            self.fn(self.fig, t, self.P, self.S, **self.kw)
            self.fig.canvas.draw()
            arr = np.asarray(self.fig.canvas.buffer_rgba())
            self._img = Image.fromarray(arr.copy(), "RGBA")
        self._key = k
        im.alpha_composite(with_alpha(self._img, k[1]), (int(self.rect[0]), int(self.rect[1])))


# ------------------------------------------------------------------ scene
class Scene:
    def __init__(self, spec, timing, ctx):
        self.sp, self.tm, self.ctx = spec, timing, ctx
        self.mk = timing["markers"]
        self.D = timing["dur"]
        self.elems, self.unders, self.overs, self.anims = [], [], [], []
        self.by_id = {}
        kind = spec["kind"]
        dark = kind in ("title", "section")
        bgc = INK if dark else (CHECKBG if kind == "check" else WHITE)
        self.bg = Image.new("RGBA", (W, H), bgc + (255,))
        self.dark = dark
        if kind == "title":
            self.build_title()
        elif kind == "section":
            self.build_section()
        else:
            self.build_content()
        for iv in timing.get("pauses", []):
            self.overs.append(Think(iv[0], iv[1]))
        self.draw_progress_base()
        self._last_sig, self._last_bytes = None, None

    # -- timing
    def resolve(self, at, default=0.0):
        if at is None:
            return default
        if isinstance(at, (int, float)):
            return float(at)
        m = re.match(r"^([A-Za-z_]\w*)\s*([+-]\s*[\d.]+)?$", at)
        if not m:
            raise ValueError("bad marker expression %r" % at)
        name = m.group(1)
        off = float(m.group(2).replace(" ", "")) if m.group(2) else 0.0
        if name not in self.mk:
            raise KeyError("scene %r: marker %r missing" % (self.sp.get("title"), name))
        return self.mk[name] + off

    # -- chrome
    def text_img(self, text, px, color, spec=F_BODY):
        f = font(spec, px)
        w = int(text_width(text, spec, px)) + 4
        a, d = f.getmetrics()
        mk = Image.new("L", (w, a + d + 4), 0)
        draw_text(ImageDraw.Draw(mk), 0, a + 2, text, spec, px, 255)
        im = Image.new("RGBA", mk.size, color + (0,))
        im.putalpha(mk)
        return im

    def pill(self, text, x_right, y, fill=AMBER, color=INK, px=26, x_left=None):
        t = self.text_img(text, px, color, F_BOLD)
        w, h = t.width + 36, t.height + 14
        p = rounded((w, h), h // 2, fill + (255,))
        p.alpha_composite(t, (18, 7))
        self.bg.alpha_composite(p, (int(x_left if x_left is not None else x_right - w), int(y)))

    def header(self):
        sp = self.sp
        if sp["kind"] == "check":
            badge_fill, badge_txt, badge_col = TEAL, "?", WHITE
        else:
            badge_fill, badge_txt, badge_col = AMBER, sp.get("badge") or str(sp["mod"]), INK
        d = 92
        self.bg.alpha_composite(dot_img(d // 2, badge_fill), (64, 40))
        t = self.text_img(badge_txt, {1: 46, 2: 38}.get(len(badge_txt), 30), badge_col, F_HEAD)
        self.bg.alpha_composite(t, (int(64 + d / 2 - t.width / 2 + 2), int(40 + d / 2 - t.height / 2 + 2)))
        size = 54
        maxw = 1420 if sp.get("tag") else 1640
        while text_width(sp["title"], F_HEAD, size) > maxw and size > 36:
            size -= 2
        tt = self.text_img(sp["title"], size, INK, F_HEAD)
        self.bg.alpha_composite(tt, (182, int(86 - tt.height / 2)))
        if sp.get("tag"):
            self.pill(sp["tag"], W - 70, 58)

    def footer(self, dark=False):
        label = self.ctx.get("label", "")
        t = self.text_img(label, 24, SOFT if dark else MUTED)
        self.bg.alpha_composite(t, (64, 1022))

    def draw_progress_base(self):
        d = ImageDraw.Draw(self.bg)
        d.rectangle((0, H - 8, W, H), fill=(NAVY2 if self.dark else SOFT) + (255,))
        tot = self.ctx["gtotal"]
        for c in self.ctx.get("chapters", []):
            x = int(W * c / tot)
            d.rectangle((x - 1, H - 8, x + 1, H), fill=(INK if not self.dark else SOFT) + (255,))

    def draw_progress(self, im, t):
        x = int(W * (self.ctx["gstart"] + t) / self.ctx["gtotal"])
        ImageDraw.Draw(im).rectangle((0, H - 8, x, H), fill=AMBER + (255,))
        return x

    # -- builders
    def add_elem(self, eid, pieces, boxes=None):
        el = Element(eid, pieces, boxes)
        self.elems.append(el)
        self.by_id[eid] = el
        return el

    def build_title(self):
        sp = self.sp
        d = ImageDraw.Draw(self.bg)
        self.bg.alpha_composite(dot_img(300, NAVY2), (1260, -330))
        self.bg.alpha_composite(dot_img(150, AMBER), (1460, -60))
        t0 = 0.2
        size = 84
        while text_width(sp["title"], F_HEAD, size) > 1500:
            size -= 4
        ti = self.text_img(sp["title"], size, WHITE, F_HEAD)
        self.add_elem("title", [Piece(ti, 140, 430, t0)])
        st = self.text_img(sp["subtitle"], 42, AMBER)
        self.add_elem("sub", [Piece(st, 144, 430 + ti.height + 24, t0 + 0.5)])
        if sp.get("small"):
            sm = self.text_img(sp["small"], 30, SOFT)
            self.add_elem("small", [Piece(sm, 144, 430 + ti.height + 24 + st.height + 40, t0 + 1.0)])

    def build_section(self):
        sp = self.sp
        self.bg.alpha_composite(dot_img(170, AMBER), (120, 330))
        badge = sp.get("badge") or str(sp["mod"])
        num = self.text_img(badge, {1: 170, 2: 140}.get(len(badge), 110), INK, F_HEAD)
        self.bg.alpha_composite(num, (int(120 + 170 - num.width / 2 + 4), int(330 + 170 - num.height / 2 + 6)))
        k = self.text_img(sp.get("kicker") or ("MODULE %d" % sp["mod"]), 32, AMBER, F_BOLD)
        self.bg.alpha_composite(k, (600, 250))
        size = 70
        while text_width(sp["title"], F_HEAD, size) > 1240:
            size -= 2
        tt = self.text_img(sp["title"], size, WHITE, F_HEAD)
        self.bg.alpha_composite(tt, (596, 296))
        y = 296 + tt.height + 30
        if sp.get("tag"):
            self.pill(sp["tag"], 0, y, x_left=600)
            y += 70
        lab = self.text_img("By the end you can:", 32, SOFT)
        self.bg.alpha_composite(lab, (600, y + 10))
        y += 70
        for i, g in enumerate(sp["goals"]):
            img, boxes = bullet_img(g, 42, 1200, color=WHITE, mark="dot", mark_color=AMBER)
            ton = self.resolve("g%d" % (i + 1)) if ("g%d" % (i + 1)) in self.mk else 0.4 + 0.5 * i
            self.add_elem("g%d" % (i + 1), [Piece(img, 600, y, ton)], boxes)
            y += img.height + 22
        self.footer(dark=True)

    def build_content(self):
        sp = self.sp
        self.header()
        tip = sp.get("tip")
        y0, y1 = 178, (884 if tip else 990)
        X0, X1, GAP = 70, 1850, 64
        cols = [c for c in (sp["L"], sp["R"])]
        if cols[0] and cols[1]:
            lw = (X1 - X0 - GAP) * sp.get("split", 0.5)
            rects = [(X0, X0 + lw), (X0 + lw + GAP, X1)]
        else:
            rects = [(X0, X1), (X0, X1)]
        counters = {"b": 0, "e": 0, "a": 0}
        for col, (cx0, cx1) in zip(cols, rects):
            if col:
                self.layout_column(col, cx0, cx1, y0, y1, counters)
        if tip:
            self.build_tip(tip, X0, X1)
        self.footer()
        for act in sp.get("acts", []):
            self.add_act(act)

    def group_blocks(self, col):
        blocks = []
        for it in col:
            if it["t"] == "B":
                if blocks and blocks[-1]["t"] == "bullets":
                    blocks[-1]["items"].append(it)
                else:
                    blocks.append({"t": "bullets", "items": [it]})
            else:
                blocks.append(it)
        return blocks

    def measure_column(self, blocks, width, bpx, epx, gap, avail):
        fixed, flex = 0, 0
        prepared = []
        for b in blocks:
            if b["t"] == "bullets":
                imgs = [bullet_img(it["text"], bpx, width, mark=None if self.sp.get("plain") else "dot")
                        for it in b["items"]]
                h = sum(im.height for im, _ in imgs) + 22 * (len(imgs) - 1)
                prepared.append(("bullets", b, imgs, h))
                fixed += h
            elif b["t"] == "C":
                rendered = []
                pad = 26
                for e in b["items"]:
                    px = int((e.get("px") or epx))
                    parts, w, h = eq_render(e["parts"], px)
                    if w > width - 2 * pad:
                        px = int(px * (width - 2 * pad) / w)
                        parts, w, h = eq_render(e["parts"], px)
                    rendered.append((e, parts, w, h))
                h = sum(r[3] for r in rendered) + 26 * (len(rendered) - 1) + 2 * pad
                prepared.append(("card", b, rendered, h))
                fixed += h
            else:
                prepared.append((b["t"], b, None, 0))
                flex += 1
        room = avail - fixed - gap * (len(blocks) - 1)
        return prepared, flex, room

    def layout_column(self, col, x0, x1, y0, y1, counters):
        blocks = self.group_blocks(col)
        width = x1 - x0
        gap = 34
        bpx, epx = 38, 48
        avail = y1 - y0
        for attempt in range(8):
            prepared, flex, room = self.measure_column(blocks, width, bpx, epx, gap, avail)
            if room >= 300 * flex or (flex == 0 and room >= 0):
                break
            bpx = max(30, bpx - 2)
            epx = max(30, int(epx * 0.92))
        # spare room and nothing to stretch: grow the equations (easier to read on video)
        if flex == 0 and any(b["t"] == "C" for b in blocks):
            while epx < 60:
                trial = self.measure_column(blocks, width, bpx, epx + 4, gap, avail)
                if trial[2] < 40:
                    break
                epx += 4
                prepared, flex, room = trial
        flex_h = (room / flex) if flex else 0
        y = y0
        for kind, b, data, h in prepared:
            if kind == "bullets":
                for (img, boxes), it in zip(data, b["items"]):
                    counters["b"] += 1
                    eid = "b%d" % counters["b"]
                    ton = self.resolve(it["at"], 0.25 + 0.3 * (counters["b"] - 1))
                    el = self.add_elem(eid, [Piece(img, x0, y, ton)], boxes)
                    el.origin = (x0, y)
                    y += img.height + 22
                y += gap - 22
            elif kind == "card":
                card = rounded((int(width), int(h)), 22, CARD + (255,))
                self.bg.alpha_composite(card, (int(x0), int(y)))
                yy = y + 26
                for e, parts, w, eh in data:
                    counters["e"] += 1
                    eid = "e%d" % counters["e"]
                    base_t = self.resolve(e["at"], 0.0) if e["at"] is not None else None
                    pieces = []
                    for im, px_, py_, pt in parts:
                        tp = self.resolve(pt) if pt is not None else None
                        ton = max(v for v in (base_t, tp, 0.0) if v is not None)
                        pieces.append(Piece(im, x0 + 26 + px_, yy + py_, ton))
                    self.add_elem(eid, pieces)
                    yy += eh + 26
                y += h + gap
            elif kind == "A":
                hh = flex_h
                rect = (x0, y, x0 + width, y + hh)
                counters["a"] += 1
                aid = "anim" if counters["a"] == 1 else "anim%d" % counters["a"]
                blk = AnimBlock(b, rect, self.resolve, self.mk)
                self.anims.append(blk)
                self.by_id[aid] = blk
                y += hh + gap
            elif kind == "F":
                hh = flex_h
                img = Image.open(self.ctx["assets"] / ("fig_%s.png" % b["name"])).convert("RGBA")
                sc = min(width / img.width, hh / img.height)
                img = img.resize((int(img.width * sc), int(img.height * sc)), Image.LANCZOS)
                ton = self.resolve(b["at"], 0.3)
                self.add_elem("fig", [Piece(img, x0 + (width - img.width) / 2, y + (hh - img.height) / 2, ton)])
                y += hh + gap

    def build_tip(self, tip, x0, x1):
        w = int(x1 - x0)
        txt = "**%s:** %s" % (tip["label"], tip["text"])
        img, boxes, base = render_rich(txt, 34, w - 60, color=INK, bold_color=DKORANGE)
        h = max(84, img.height + 28)
        bar = rounded((w, h), 18, TIPBG + (255,))
        bar.alpha_composite(img, (30, int((h - img.height) / 2)))
        self.add_elem("tip", [Piece(bar, x0, 906 if h <= 90 else 990 - h, self.resolve(tip["at"], 0.5))])

    # -- acts
    def target_rects(self, target):
        if ":" in target:
            eid, phrase = target.split(":", 1)
            el = self.by_id[eid]
            words = [norm_word(w) for w in phrase.split()]
            words = [w for w in words if w]
            bx = el.boxes
            ox, oy = el.pieces[0].x, el.pieces[0].y
            for i in range(len(bx) - len(words) + 1):
                if all(bx[i + k][0] == words[k] for k in range(len(words))):
                    sel = bx[i:i + len(words)]
                    rects = []
                    for _, a, b, c, d in sel:
                        r = (ox + a, oy + b, ox + c, oy + d)
                        if rects and abs(rects[-1][1] - r[1]) < 2:
                            rects[-1] = (rects[-1][0], rects[-1][1], r[2], max(rects[-1][3], r[3]))
                        else:
                            rects.append(r)
                    return rects
            raise KeyError("phrase %r not found in %s (%s)" % (phrase, eid, [b[0] for b in bx]))
        if "." in target:
            eid, k = target.split(".")
            return [self.by_id[eid].pieces[int(k) - 1].rect]
        el = self.by_id[target]
        return [el.rect]

    def piece_of(self, target):
        """(image, rect, single piece or None) for 'eid.k', 'eid:phrase' or 'eid'."""
        if ":" in target:
            rects = self.target_rects(target)
            r = (min(a[0] for a in rects), min(a[1] for a in rects), max(a[2] for a in rects),
                 max(a[3] for a in rects))
            p = self.by_id[target.split(":")[0]].pieces[0]
            img = p.img.crop((int(r[0] - p.x), int(r[1] - p.y), int(r[2] - p.x), int(r[3] - p.y)))
            return img, r, None
        if "." in target:
            eid, k = target.split(".")
            p = self.by_id[eid].pieces[int(k) - 1]
            return p.img, p.rect, p
        el = self.by_id[target]
        return el.pieces[0].img, el.rect, (el.pieces[0] if len(el.pieces) == 1 else None)

    def add_fly(self, act, t0):
        src = act["src"]
        if isinstance(src, (tuple, list)):        # (anim id, fx, fy, tex): a label drawn inside an animation
            x0, y0, x1, y1 = self.by_id[src[0]].rect
            img = math_img(src[3], act.get("px") or 44, INK, "stix")[0]
            cx, cy = x0 + src[1] * (x1 - x0), y0 + src[2] * (y1 - y0)
        else:
            img, r, _ = self.piece_of(src)
            cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        _, rd, dp = self.piece_of(act["dst"])
        dx, dy = (rd[0] + rd[2]) / 2, (rd[1] + rd[3]) / 2
        color = {"teal": TEAL, "amber": DKORANGE, "red": RED}.get(act.get("color"), RED)
        fl = Fly(t0, img, (cx - img.width / 2, cy - img.height / 2), (dx - img.width / 2, dy - img.height / 2),
                 color)
        self.overs.append(fl)
        if dp is not None:                       # the destination appears as the copy lands
            dp.t_on = t0 + 0.8 * fl.dur
            dp.rise = 0

    def add_act(self, act):
        t0 = self.resolve(act["at"])
        k = act["k"]
        if k == "fly":
            self.add_fly(act, t0)
            return
        rects = self.target_rects(act["target"])
        if k == "hl":
            self.unders.append(Highlight(t0, rects))
        elif k == "ul":
            self.overs.append(Underline(t0, rects))
        elif k == "box":
            r = (min(a[0] for a in rects), min(a[1] for a in rects), max(a[2] for a in rects), max(a[3] for a in rects))
            self.overs.append(Box(t0, r))
        elif k == "strike":
            for r in rects:
                self.overs.append(Strike(t0, r))
            self.dim_target(act["target"], t0, 0.45)
        elif k == "dim":
            self.dim_target(act["target"], t0, 0.3)

    def dim_target(self, target, t0, f):
        if "." in target and ":" not in target:
            eid, k = target.split(".")
            self.by_id[eid].pieces[int(k) - 1].dims.append((t0, f))
        else:
            for p in self.by_id[target.split(":")[0]].pieces:
                p.dims.append((t0, f))

    # -- frames
    def signature(self, t, fi):
        sig = [el.key(t) for el in self.elems]
        sig += [o.key(t) for o in self.unders] + [o.key(t) for o in self.overs]
        sig += [a.key(t, fi) for a in self.anims]
        sig.append(int(W * (self.ctx["gstart"] + t) / self.ctx["gtotal"]))
        return tuple(sig)

    def compose(self, t, fi):
        im = self.bg.copy()
        for o in self.unders:
            o.draw(im, t)
        for el in self.elems:
            el.draw(im, t)
        for a in self.anims:
            a.draw(im, t, fi)
        for o in self.overs:
            o.draw(im, t)
        self.draw_progress(im, t)
        return im

    def frame_bytes(self, t, fi):
        sig = self.signature(t, fi)
        if sig != self._last_sig:
            self._last_bytes = self.compose(t, fi).convert("RGB").tobytes()
            self._last_sig = sig
        return self._last_bytes

    def close(self):
        for a in self.anims:
            plt.close(a.fig)


def render_segment(spec, timing, ctx, out_path, ffmpeg):
    sc = Scene(spec, timing, ctx)
    n = timing["frames"]
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-tune", "animation", "-crf", "20",
           "-pix_fmt", "yuv420p", "-g", "48", "-threads", "2", "-an", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(n):
        p.stdin.write(sc.frame_bytes(fi / FPS, fi))
    p.stdin.close()
    rc = p.wait()
    sc.close()
    if rc != 0:
        raise RuntimeError("ffmpeg failed for %s" % out_path)
    return n
