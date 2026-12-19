"""The "eyes" of the agent: they only get the screenshot (numpy H x W x 3) and return texts and areas."""
from __future__ import annotations
import difflib, re
from dataclasses import dataclass
import cv2
import numpy as np

_OCR = None


def _engine():
    global _OCR
    if _OCR is None:
        import logging
        logging.disable(logging.INFO)
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0

    @property
    def cx(self): return (self.x0 + self.x1) / 2
    @property
    def cy(self): return (self.y0 + self.y1) / 2
    @property
    def box(self): return (self.x0, self.y0, self.x1, self.y1)


def key(t):
    """Text made uniform to compare it: no spaces, capitals or loose punctuation."""
    t = str(t).lower().replace("×", "x").replace("μ", "µ")
    return re.sub(r"[^a-z0-9µ%°/+.-]+", "", t).strip(".")


def sim(a, b):
    a, b = key(a), key(b)
    if not a or not b:
        return 0.0
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


def read(img, region=None, scale=2.0):
    """OCR of an area (x0, y0, x1, y1) of the screenshot; screen coordinates."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in (region or (0, 0, W, H))]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    a = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR)
    # margin: the detector misses text next to the border and very thin strips
    pad = 12
    a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _engine()(a, use_cls=False)
    out = []
    for b, t, c in res or []:
        b = np.asarray(b, float) / scale - pad
        out.append(Word(str(t).strip(), x0 + b[:, 0].min(), y0 + b[:, 1].min(), x0 + b[:, 0].max(), y0 + b[:, 1].max(), float(c)))
    return out


def sub(word, piece):
    """Part of an OCR box that joins several words ('Window Help' -> box of 'Help'), in proportion to the letters."""
    i = word.text.lower().find(piece.lower())
    if i < 0:
        return word
    w = (word.x1 - word.x0) / max(1, len(word.text))
    return Word(piece, word.x0 + i * w, word.y0, word.x0 + (i + len(piece)) * w, word.y1, word.conf)


def find(words, names, min_sim=0.8):
    """The word that is most similar to one of the names."""
    best, bs = None, min_sim
    for w in words:
        s = max(sim(w.text, n) for n in names)
        if s > bs or (best is None and s >= bs):
            best, bs = w, s
    return best


# ------------------------------------------------------------------ the window
def _bar_mask(img):
    """Rows, and where the title bar starts (28 px, light grey gradient from e8 to c8), for each sampled column."""
    a = img.astype(int)
    gray = (a.max(2) - a.min(2)) <= 3
    v = a.mean(2)
    H = img.shape[0]
    top, bot = slice(0, H - 27), slice(27, H)
    ok = gray[top] & gray[bot] & (abs(v[top] - 232) <= 3) & (abs(v[bot] - 200) <= 3) & (abs(v[14:H - 13] - 216) <= 6)
    return ok


def title_bar(img):
    """(x0, y0, x1) of the window's title bar on the screen, or None."""
    ok = _bar_mask(img)
    rows = ok.sum(1)
    y = int(rows.argmax())
    if rows[y] < 60:
        return None
    xs = np.flatnonzero(ok[y])
    return int(xs.min()), y, int(xs.max()) + 1


def is_maximised(img):
    t = title_bar(img)
    if not t or t[1] > 1 or t[0] > 2 or t[2] < img.shape[1] - 2:
        return False
    W = img.shape[1]
    dots = [img[14, x].astype(int) for x in (W - 52, W - 34, W - 16)]       # the three round buttons, at the far right
    return all(abs(d - 153).max() < 12 for d in dots)


def flash_box(img, old=()):
    """The orange frame that the GUI draws for a moment around the panel just requested.
    'old': frames that were there before the request (the thumbnail of the last photo has one like it)."""
    new = [b for b in flash_boxes(img) if not any(max(abs(p - q) for p, q in zip(b, o)) <= 6 for o in old)]
    return new[0] if new else None


def flash_boxes(img):
    """All the orange frames of the size of a panel, largest first."""
    a = img.astype(int)
    m = ((a[..., 0] - a[..., 2]) > 70) & ((a[..., 0] - a[..., 1]) > 15) & ((a[..., 1] - a[..., 2]) > 25)
    m = m.astype(np.uint8)
    hor = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 120), np.uint8))
    ver = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((40, 1), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(hor | ver, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    out = [tuple(int(v) for v in s[:4]) for s in st[1:] if 200 <= s[2] <= 330 and s[3] >= 40]
    return [(x, y, x + w, y + h) for x, y, w, h in sorted(out, key=lambda b: -b[2] * b[3])]

def window_below(img, x, y):
    """Box (without the title bar) of a 290 px floating window that starts near (x, y): its left border, a grey line one pixel
    wide, is followed until it ends."""
    H, W = img.shape[:2]
    best = (0, x, min(H, y + 700))
    for c in range(max(0, x - 5), min(W, x + 6)):
        a = img[y + 8:H, c].astype(int)
        ref = np.median(a[:40], axis=0)
        if ref.max() - ref.min() > 6 or not (78 <= ref[0] <= 92 or 146 <= ref[0] <= 162):
            continue
        bad = np.flatnonzero(abs(a - ref).max(1) > 6)
        n = int(bad[0]) if len(bad) else len(a)
        if n > best[0]:
            best = (n, c, y + 8 + n)
    return int(best[1]), int(y + 25), int(min(W, best[1] + 292)), int(best[2])
