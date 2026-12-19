"""Physical scale of an image: from the file, from a burned-in scale bar, or typed by the user."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FONTS = Path(__file__).resolve().parent / "fonts"
# label as printed -> (unit shown, factor)
UNITS = {"1/nm": ("1/nm", 1), "nm-1": ("1/nm", 1), "1/Å": ("1/nm", 10), "1/µm": ("1/nm", 1e-3), "1/um": ("1/nm", 1e-3),
         "mrad": ("mrad", 1), "nm": ("nm", 1), "µm": ("nm", 1e3), "um": ("nm", 1e3), "Å": ("nm", 0.1), "pm": ("nm", 1e-3)}
MIN_SCORE, MIN_LEAD = 0.70, 0.03          # set on 1000 artificial labels, so that wrong readings are rare


@dataclass
class Scale:
    per_px: float               # units per original pixel
    unit: str                   # "1/nm", "mrad" or "nm"
    source: str                 # "file", "scale bar", "by hand"
    detail: str = ""
    bar: tuple[int, int, int, int] | None = None       # x, y, width, height in the image


def get_scale(pat) -> Scale | None:
    """Calibration stored in the file wins; otherwise the scale bar is read."""
    k = pat.calibration.inv_nm_per_px
    if k:
        return Scale(k, "1/nm", "file", "stored in the file")
    size, unit = pat.metadata.get("pixel_size"), str(pat.metadata.get("pixel_units", "")).strip()
    f = {"nm": 1, "µm": 1e3, "um": 1e3, "m": 1e9, "Å": 0.1, "pm": 1e-3}.get(unit)
    if size and f:
        return Scale(float(size) * f, "nm", "file", "stored in the file")
    return read_scale_bar(pat.data, pat.annotation_rows)


# ------------------------------------------------------------------ scale bar
def read_scale_bar(data: np.ndarray, footer: int = 0, seen: dict | None = None) -> Scale | None:
    """Find a horizontal bar with a label like '20.0 1/nm'. Returns None unless BOTH are clear.

    `seen["length"]` receives the bar length if a bar was found but its label could not be read.
    """
    a = np.asarray(data, np.float32)
    h, w = a.shape
    hi, lo = float(np.nanmax(a)), float(np.nanmin(a))
    if hi <= lo:
        return None
    top = h - footer if footer else int(0.6 * h)
    # in a footer the ink is white on black; inside a picture it may be white or black
    looks = [(a[top:] > lo + 0.5 * (hi - lo))] if footer else [a[top:] >= hi - 0.03 * (hi - lo), a[top:] <= lo + 0.03 * (hi - lo)]
    best = None
    for ink in looks:
        ink = ink.astype(np.uint8)
        if ink.mean() > 0.5:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        if n > 3000:
            continue
        for i in np.argsort(-st[1:, 2])[:6] + 1:
            found = _bar(lab[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]] == i, w)
            if found is None:
                continue
            length, box = found, tuple(int(v) for v in st[i, :4])
            for text in _labels(st, i, ink, lab):
                if seen is not None and footer:
                    seen.setdefault("length", length)
                r = _read(text)
                if r and (best is None or r[0] > best[0]):
                    best = (*r, length, box)
    if best is None:
        return None
    score, value, printed, text, length, (x, y, bw, bh) = best
    unit, f = UNITS[printed]
    return Scale(value * f / length, unit, "scale bar", f"{text} = {length:g} px", (int(x), int(y + top), int(bw), int(bh)))


def _bar(m: np.ndarray, width: int) -> float | None:
    """Length in px if the shape is a horizontal bar, with or without end ticks."""
    h, w = m.shape
    if not (0.03 * width < w < 0.8 * width) or w < 4 * h or w < 15:
        return None
    full = m.mean(axis=1) > 0.97
    t = int(full.sum())
    if t == 0 or np.any(np.diff(np.nonzero(full)[0]) != 1):
        return None
    if t >= h - 1:                                    # plain bar
        return float(w)
    tall = m.sum(axis=0) > 0.8 * h
    left = int(np.argmin(tall)) if tall[0] else 0
    right = int(np.argmin(tall[::-1])) if tall[-1] else 0
    if not left or not right or left > 0.15 * w or right > 0.15 * w or tall[left:w - right].any():
        return None
    # With end ticks, TIA draws the bar 2 px longer than its nominal length (checked against the
    # calibration stored in the FluCam and HAADF .emi files).
    return float(w - min(left, right, 2))


def _labels(st, bar: int, ink: np.ndarray, lab: np.ndarray):
    """Possible label pictures: a row of characters beside, above or below the bar."""
    x, y, w, h, _ = st[bar]
    n = len(st)
    ok = [i for i in range(1, n) if i != bar and st[i, 4] >= 1 and st[i, 2] < 1.2 * w and st[i, 3] <= max(6 * h, 60)]
    reach = max(3 * h, 0.12 * ink.shape[1], 30)
    areas = {"beside": lambda q: q[1] < y + h + 0.6 * h and q[1] + q[3] > y - 0.6 * h and (q[0] >= x + w or q[0] + q[2] <= x)
             and -reach * 4 < q[0] - (x + w) < reach * 4,
             "above": lambda q: q[1] + q[3] <= y + 1 and y - (q[1] + q[3]) < reach and x - w < q[0] + q[2] / 2 < x + 2 * w,
             "below": lambda q: q[1] >= y + h - 1 and q[1] - (y + h) < reach and x - w < q[0] + q[2] / 2 < x + 2 * w}
    for name, test in areas.items():
        parts = [st[i] for i in ok if test(st[i])]
        if not parts:
            continue
        tall = max(q[3] for q in parts)
        if tall < 6:
            continue
        ref = max(parts, key=lambda q: q[3])
        parts = sorted((q for q in parts if q[1] < ref[1] + tall and q[1] + q[3] > ref[1]), key=lambda q: q[0])
        groups = [[parts[0]]]
        for q in parts[1:]:
            end = max(p[0] + p[2] for p in groups[-1])
            (groups[-1].append(q) if q[0] - end < 1.3 * tall else groups.append([q]))
        for g in groups:
            if len(g) < 2:
                continue
            x0, y0 = min(q[0] for q in g), min(q[1] for q in g)
            x1, y1 = max(q[0] + q[2] for q in g), max(q[1] + q[3] for q in g)
            cut = ink[y0:y1, x0:x1].copy()
            cut[lab[y0:y1, x0:x1] == bar] = 0
            yield cut


NUMBERS = sorted({round(m * 10.0 ** e, 4) for e in range(-2, 4) for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)})
FONT_FILES = ("LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf")      # same shapes as Arial
H = 32


def _number_texts():
    out = []
    for v in NUMBERS:
        texts = {f"{v:g}"}
        for d in (1, 2):
            if abs(v * 10 ** d - round(v * 10 ** d)) < 1e-9 and v < 1000:
                texts.add(f"{v:.{d}f}")
        out += [(t, v) for t in texts]
    return out


@lru_cache(maxsize=4)
def _font(name: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(FONTS / name), size)


@lru_cache(maxsize=1)
def _words():
    """Pictures of all numbers and units: kind -> list of (text, value, picture with row position).

    Every word is drawn on one common line of text, from the top of the digits to the baseline,
    so that 'nm' keeps its lower height next to '500'.
    """
    from PIL import Image, ImageDraw
    res = {"number": [], "unit": []}
    for name in FONT_FILES:
        f = _font(name, 64)
        _, top, _, base = f.getbbox("0")
        for kind, items in (("number", _number_texts()), ("unit", [(u, u) for u in UNITS])):
            for text, v in items:
                im = Image.new("L", (int(f.getlength(text)) + 40, base - top))
                ImageDraw.Draw(im).text((20, -top), text, fill=255, font=f)
                pic = np.asarray(im, np.float32)
                x = np.nonzero(pic.max(axis=0) > 100)[0]          # no empty margin: the match is sensitive to it
                res[kind].append((text, v, pic[:, x[0]:x[-1] + 1]))
    return res


def _norm(a, soft=1.3):
    a = cv2.GaussianBlur(a, (0, 0), soft)
    return (a - a.mean()) / (a.std() + 1e-6)


def _match(ink: np.ndarray, kind: str) -> list[tuple[float, str, object]]:
    """All words of one kind with their similarity, best first, one entry per meaning."""
    h, w = ink.shape
    W = max(4, round(w * H / h))
    soft = 1.3 if h < 18 else 0.7                    # large print is sharp enough for a stricter comparison
    seen = _norm(cv2.resize(ink.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_LINEAR), soft)
    pad = cv2.copyMakeBorder(seen, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=float(seen.min()))
    best: dict = {}
    for text, v, pic in _words()[kind]:
        stretch = abs(math.log((pic.shape[1] / pic.shape[0]) / (w / h)))
        if stretch > 0.3:
            continue
        t = _norm(cv2.resize(pic, (W, H), interpolation=cv2.INTER_AREA), soft)
        s = float(cv2.matchTemplate(pad, t, cv2.TM_CCOEFF_NORMED).max()) - 0.5 * max(0.0, stretch - 0.05)
        key = v if kind == "number" else UNITS[v]
        if key not in best or s > best[key][0]:
            best[key] = (s, text, v, t)
    return sorted(best.values(), key=lambda q: -q[0])


def _clear(a, b) -> bool:
    """Is word `a` clearly better than `b`? '500' and '600' share most of their ink, so the
    difference is judged relative to how much the two words differ at all."""
    lead = a[0] - b[0]
    differ = 1 - float((a[3] * b[3]).mean())
    return lead >= MIN_LEAD or (lead >= 0.012 and lead >= 0.4 * differ)


def _read(ink: np.ndarray) -> tuple[float, float, str, str] | None:
    """(score, value, printed unit, text) of a label picture, or None if it is not clear."""
    h, w = ink.shape
    if h < 7 or w < 1.5 * h:
        return None
    cols = np.nonzero(ink.any(axis=0))[0]
    gaps = [(b - a - 1, a, b) for a, b in zip(cols[:-1], cols[1:]) if b - a - 1 >= max(2, 0.12 * h)]
    best = None
    for _, a, b in sorted(gaps, reverse=True)[:3]:               # the widest gaps may be the space
        num, unit = ink[:, :a + 1], ink[:, b:]
        # both words share the line of the digits; the unit may reach below it
        rows = np.nonzero(num.any(axis=1))[0]
        num, unit = num[rows[0]:rows[-1] + 1], unit[rows[0]:rows[-1] + 1]
        n, u = _match(num, "number"), _match(unit, "unit")
        if not n or not u:
            continue
        # At small print 'nm' and 'µm' look alike. In a diffraction pattern 1/µm would need a
        # camera length of hundreds of metres, so it does not compete with a better-matching 1/nm.
        rivals = [q for q in u[1:] if not (u[0][2] in ("1/nm", "nm-1") and q[2] in ("1/µm", "1/um"))]
        clear = (len(n) < 2 or _clear(n[0], n[1])) and (not rivals or _clear(u[0], rivals[0]))
        s = min(n[0][0], u[0][0])
        if s >= MIN_SCORE and clear and (best is None or s > best[0]):
            best = (s, n[0][2], u[0][2], f"{n[0][1]} {u[0][1]}")
    return best
