"""The agent's eyes: turn a screenshot into text lines and rectangular controls. Pixels only, no page access."""
import hashlib
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

logging.disable(logging.INFO)
_ocr = None


def _engine():
    global _ocr
    if _ocr is None:
        from rapidocr import RapidOCR
        n = int(os.environ.get("AGENT_THREADS", "3"))   # 3 was fastest here; fewer when several run at once
        _ocr = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": n, "EngineConfig.onnxruntime.inter_op_num_threads": 1 if n > 0 else -1})
    return _ocr


@dataclass
class Item:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self): return (self.x0 + self.x1) / 2
    @property
    def cy(self): return (self.y0 + self.y1) / 2
    @property
    def w(self): return self.x1 - self.x0
    @property
    def h(self): return self.y1 - self.y0
    @property
    def key(self): return norm(self.text)
    @property
    def bbox(self): return [self.x0, self.y0, self.x1, self.y1]


def norm(t):
    """Lower case without spaces; the look-alikes that text recognition mixes up become one character."""
    t = t.lower().replace("−", "-").replace("–", "-").replace("—", "-").replace("×", "x").replace("μ", "u").replace("µ", "u")
    return re.sub(r"\s+", "", t)


_seen = OrderedDict()


def _lines(crop, scale):
    """Text boxes of one tile. A tile whose pixels have not changed is not read again."""
    key = (crop.shape, scale, hashlib.blake2b(crop.tobytes(), digest_size=16).digest())
    if key not in _seen:
        r = _engine()(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), use_cls=False)
        _seen[key] = [] if r.txts is None else list(zip(r.boxes, r.txts))
        if len(_seen) > 200:
            _seen.popitem(last=False)
    _seen.move_to_end(key)
    return _seen[key]


def read_text(img, region=None, scale=2.0):
    """Text lines of a region (x0, y0, x1, y1), in screen coordinates."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (0, 0, W, H) if region is None else [int(v) for v in region]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return []
    out = []
    for ty in range(y0, y1, 500):                        # tiles keep the small interface text large for the detector
        for tx in range(x0, x1, 800):
            ex, ey = min(x1, tx + 840), min(y1, ty + 530)
            crop = cv2.cvtColor(img[ty:ey, tx:ex], cv2.COLOR_RGB2BGR)
            for box, t in _lines(crop, scale):
                b = np.asarray(box) / scale
                out.append(Item(t.strip(), b[:, 0].min() + tx, b[:, 1].min() + ty, b[:, 0].max() + tx, b[:, 1].max() + ty))
    keep = []                                            # the tiles overlap: keep the longer reading of a line seen twice
    for it in sorted(out, key=lambda i: -len(i.text)):
        if not any(_inter(it.bbox, k.bbox) > 0.5 * it.w * it.h for k in keep):
            keep.append(it)
    return sorted(keep, key=lambda i: (round(i.cy / 8), i.x0))


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = _inter(a, b)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def boxes(img, region=None, min_w=16, max_w=300, min_h=13, max_h=50):
    """Closed rectangles of button / field size, from edges at two sensitivities."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (0, 0, W, H) if region is None else [int(max(0, v)) for v in region]
    crop = img[y0:y1, x0:x1]
    S = 2
    big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
    found = []
    for lo, hi in ((15, 40), (50, 120)):
        e = np.max([cv2.Canny(big[:, :, c], lo, hi) for c in range(3)], axis=0)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if x0 == 0:                                      # a control cut by the edge of the screen still closes there
            e[:, :2] = 255
        if x1 == W:
            e[:, -2:] = 255
        if y1 == H:
            e[-2:] = 255
        cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            x, y, w, h = cv2.boundingRect(c)
            if not (min_w * S <= w <= max_w * S and min_h * S <= h <= max_h * S):
                continue
            if cv2.contourArea(c) < 0.82 * w * h:
                continue
            found.append([x / S + x0, y / S + y0, (x + w) / S + x0, (y + h) / S + y0])
    found.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in found:
        if not any(iou(b, k) > 0.6 for k in keep):
            keep.append(b)
    inner = []                                           # drop frames that only enclose several smaller controls
    for b in keep:
        kids = [k for k in keep if k is not b and _inter(k, b) > 0.9 * (k[2] - k[0]) * (k[3] - k[1])]
        if len(kids) < 2:
            inner.append(b)
    return inner
