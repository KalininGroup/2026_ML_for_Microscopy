"""Reader of the GUI: finds the controls on the screen (box, type and label) from the screenshot alone."""
import re

import cv2
import numpy as np

import eyes


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def dedupe(boxes, thr):
    out = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if all(iou(b, o) < thr for o in out):
            out.append(tuple(int(v) for v in b))
    return out


def candidates(img, thresholds=(7, 14, 28), rounds=None):
    """[(x0, y0, x1, y1)] of flat areas closed by a border: buttons, fields, readouts, panel headers, panels.
    Round buttons are put aside in the list 'rounds'."""
    a = np.ascontiguousarray(img).astype(np.int16)
    H, W = a.shape[:2]
    dx = np.zeros((H, W), np.int16)
    dy = np.zeros((H, W), np.int16)
    dx[:, 1:] = abs(a[:, 1:] - a[:, :-1]).max(2)
    dy[1:] = abs(a[1:] - a[:-1]).max(2)
    out = []
    for t in thresholds:
        flat = ((dx < t) & (dy < t)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            cut_x, cut_y = x <= 1 or x + w >= W, y + h >= H     # cut by the edge of the screen
            if not ((4 if cut_x else 9) <= w <= 460 and (5 if cut_y else 8) <= h <= 900) or area < 0.25 * w * h:
                continue
            c = lab[y:y + h, x:x + w] == i
            k = min(4, w // 5, h // 4)                           # leaving out the corners (they can be rounded)
            ring = np.concatenate([c[0, k:w - k], c[-1, k:w - k], c[k:h - k, 0], c[k:h - k, -1]])
            if ring.mean() < 0.8:
                if rounds is not None and 22 <= w <= 34 and 20 <= h <= 30 and area > 0.5 * w * h and not c[0, 0] and not c[-1, -1] \
                        and c[0, w // 2 - 2:w // 2 + 3].mean() > 0.5 and c[-1, w // 2 - 2:w // 2 + 3].mean() > 0.5:
                    rounds.append((x - 1, y - 1, x + w + 1, y + h + 1))
                continue
            out.append((max(0, x - 1), max(0, y - 1), min(W, x + w + 1), min(H, y + h + 1)))
    return dedupe(out, 0.8)


def tight(img, words):
    """Small buttons whose text touches both sides, so that only the flat strip above the text is whole: that strip and the word give the box."""
    a = np.ascontiguousarray(img).astype(np.int16)
    flat = np.zeros(a.shape[:2], np.uint8)
    flat[1:, 1:] = (abs(a[1:, 1:] - a[1:, :-1]).max(2) < 14) & (abs(a[1:, 1:] - a[:-1, 1:]).max(2) < 14)
    out = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(flat, connectivity=4)[2][1:]:
        if 24 <= w <= 90 and 2 <= h <= 14 and area > 0.5 * w * h:
            for t in words:
                if abs(t.cx - x - w / 2) <= 4 and abs(t.x1 - t.x0 - w) <= 10 and 7 <= t.cy - y <= 12:
                    out.append((x - 1, y - 1, x + w + 1, int(round(2 * t.cy - y)) + 1))
    return out


def grain(img):
    """Mask of the areas with photo grain: light, and with almost no pixel equal to its neighbours (panels are flat)."""
    gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
    k3 = np.ones((1, 7), np.uint8)                            # horizontally only: buttons and titles have a vertical gradient
    flat = ((cv2.dilate(gray, k3) - cv2.erode(gray, k3)) <= 1).astype(np.float32)
    m = ((cv2.blur(gray, (15, 15)) > 30) & (cv2.blur(flat, (15, 15)) < 0.35)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))


def _stretches(on, least):
    """Runs of 'on' (gaps of 2 are skipped) of at least 'least': [(first, last + 1)]."""
    k = np.flatnonzero(on)
    parts = np.split(k, np.flatnonzero(np.diff(k) > 3) + 1) if len(k) else []
    return [(int(p[0]), int(p[-1]) + 1) for p in parts if p[-1] + 1 - p[0] >= least]


def images(img):
    """Areas with the texture of a photo (live image and thumbnails)."""
    a = np.ascontiguousarray(img).astype(np.int16)
    H, W = a.shape[:2]
    act = np.zeros((H, W), bool)
    act[:, 1:] = abs(a[:, 1:] - a[:, :-1]).max(2) >= 1
    act &= cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY) > 22          # the almost black border of the viewer is not a photo
    st = cv2.connectedComponentsWithStats(grain(img))[2]
    out = []
    for x, y, w, h, area in st[1:]:
        if w < 40 or h < 40 or area < 0.3 * w * h:            # less than 0.3 full: frames and text; in between: thumbnails joined to their panel
            continue
        x0, y0, x1, y1 = [int(v) for v in (max(0, x - 12), max(0, y - 12), min(W, x + w + 12), min(H, y + h + 12))]
        # thumbnails in a row can come out as a single blob (the caption between them is not flat either)
        for r in _stretches(act[y0:y1, x + 5:x + w - 5].mean(1) > 0.45, 8):
            if r[1] - r[0] < 50 and y0 + r[1] < H:
                continue
            k = min(5, (r[1] - r[0]) // 4)
            for c in _stretches(act[y0 + r[0] + k:y0 + r[1] - k, x0:x1].mean(0) > 0.45, 50):
                b = (x0 + c[0], y0 + r[0], x0 + c[1], y0 + r[1])
                out.append((0,) + b[1:] if b[0] <= 1 else b)
    return out


def frame(img):
    """Coloured frame (green: ready; amber: computing; blue: precomputed; grey: preparing) of the TEM screen: (x0, y0, x1, y1) or None."""
    a = np.ascontiguousarray(img).astype(np.int16)
    for c in ((63, 209, 122), (224, 176, 64), (74, 168, 255), (138, 143, 152)):
        m = (abs(a - np.array(c, np.int16)).max(2) < 14).astype(np.uint8)
        xs = np.flatnonzero(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((250, 1), np.uint8)).any(0))
        ys = np.flatnonzero(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, 250), np.uint8)).any(1))
        if not len(xs) or not len(ys):
            continue
        y1 = ys[-1] + 1 if ys[-1] - ys[0] > 250 else img.shape[0]
        x1 = xs[-1] + 1
        x0 = xs[0]
        if xs[-1] - xs[0] < 250:                              # only one side is seen: the other one is off the screen or under a column
            top = np.flatnonzero(m[ys[0]:ys[0] + 3].any(0))
            if top[-1] - xs[-1] > 250:
                x1 = top[-1] + 1
            elif xs[0] - top[0] > 250:
                x0 = top[0]
            else:
                continue
        return int(x0), int(ys[0]), int(x1), int(y1)
    return None


# Gradients of the bars of the floating windows (24 px high), top to bottom; the last one goes from left to right.
BARS = [((74, 111, 165), (45, 79, 128)), ((58, 58, 58), (26, 26, 26)), ((125, 156, 199), (79, 111, 159)), ((216, 216, 216), (180, 180, 180)),
        ((92, 96, 104), (59, 62, 68)), ((228, 228, 228), (208, 208, 208)), ((58, 63, 70), (35, 39, 45))]
BAR_ACROSS = ((10, 36, 106), (166, 202, 240))


def float_bars(img):
    """Title bars of the floating windows (level 2): [(x0, y0, x1, y1)], with 0 or W if the screen cuts them."""
    a = np.ascontiguousarray(img).astype(np.float32)
    H, W = a.shape[:2]
    rows = (1, 6, 12, 17, 21)
    masks = []
    for c0, c1 in BARS:
        ok = np.ones((H - 24, W), bool)
        for r in rows:
            e = np.array(c0, np.float32) + (np.array(c1, np.float32) - c0) * (r + 0.5) / 24
            ok &= abs(a[r:r + H - 24] - e).max(2) <= 2.2
        masks.append(ok)
    c0, c1 = [np.array(c, np.float32) for c in BAR_ACROSS]
    f = (a[..., 0] - c0[0]) / (c1[0] - c0[0])
    on = (f > -0.02) & (f < 1.02) & (abs(a - (c0 + f[..., None] * (c1 - c0))).max(2) < 5)
    ok = on[:H - 24].copy()
    for r in range(1, 24):
        ok &= on[r:r + H - 24] & (abs(a[r:r + H - 24, :, 0] - a[:H - 24, :, 0]) < 3)
    masks.append(ok)
    out = []
    for i, ok in enumerate(masks):
        for _ in range(12):
            n = ok.sum(1)
            y = int(n.argmax())
            if i == len(BARS):                                # no change from top to bottom: the bar starts at its first row
                y0 = max(0, y - 23)
                y = y0 + int(np.flatnonzero(n[y0:y + 1] >= 0.6 * n[y])[0])
            if n[y] < 12:
                break
            band = a[y + 2:y + 22]
            g = band.mean(0)                                  # the borders of the windows: a flat grey column
            edge = (np.ptp(band, 0).max(1) < 4) & (np.ptp(g, 1) < 3) & ((abs(g[:, 0] - 85) < 5) | (abs(g[:, 0] - 154) < 5))
            xs = np.flatnonzero(ok[y])
            start = prev = int(xs[0])
            groups = []
            for x in map(int, xs[1:]):
                if x - prev > 170 or x - start > 292 or x - prev > 1 and edge[prev + 1:x].any():
                    groups.append((start, prev + 1))
                    start = x
                prev = x
            groups.append((start, prev + 1))
            for x0, x1 in groups:
                if x1 - x0 >= 150 or (x0 <= 1 or x1 >= W - 1) and x1 - x0 >= 12:
                    out.append((0 if x0 <= 1 else x0, y, W if x1 >= W - 1 else x1, y + 24))
            ok[max(0, y - 20):y + 21] = False
    return dedupe(out, 0.3)


def _line(img, b, scale=3):
    """Reads a small piece as a single line (for texts of 1 or 2 letters that the detector misses)."""
    c = img[b[1] + 2:b[3] - 2, b[0] + 2:b[2] - 2]
    if c.shape[0] < 6 or c.shape[1] < 6:
        return ""
    c = cv2.resize(cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    r, _ = eyes._engine()(c, use_det=False, use_cls=False)
    return r[0][0].strip() if r and float(r[0][1]) > 0.5 else ""


def near(c, ref, tol=9):
    return all(abs(int(a) - b) <= tol for a, b in zip(c, ref))


FIELD_FILLS = [(0, 0, 0), (45, 48, 54), (40, 49, 60)]           # dark backgrounds of the text fields
HEADER_FILLS = [(45, 48, 54), (78, 111, 152), (88, 119, 173), (55, 84, 146)]
READOUT_FILLS = [(0, 0, 0), (207, 227, 251), (255, 255, 255)]   # readout boxes: they only show a value


def parse(img, words=None, floats=False):
    """Every control in the screenshot; with floats, also the bars of the floating windows (level 2)."""
    H, W = img.shape[:2]
    words = eyes.read(img, None, 2.0) if words is None else words
    out = []

    def add(typ, b, label=""):
        out.append(dict(type=typ, bbox=[float(v) for v in b], label=label))

    tb = eyes.title_bar(img)
    top = 0
    if tb:
        x0, y0, x1 = tb
        add("title_bar", (x0, y0, x1, y0 + 28), " ".join(w.text for w in words if y0 <= w.cy <= y0 + 28))
        top = y0 + 28
        bar = img[y0 + 14, x0:x1].astype(int)                    # round buttons of the window
        on = np.flatnonzero((abs(bar - 153).max(1) <= 8))
        runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else []
        for name, r in zip(("minimise", "maximise / restore", "close"), [r for r in runs if 8 <= len(r) <= 14]):
            c = x0 + (r[0] + r[-1] + 1) / 2
            add("button", (c - 6, y0 + 8, c + 6, y0 + 20), name)
        # menu bar: right below; each entry reaches half of the gap to the next one
        ms = sorted([w for w in words if top <= w.cy <= top + 26 and w.x1 < W], key=lambda w: w.x0)
        parts = []
        for w in ms:
            toks = w.text.split()
            parts += [eyes.sub(w, t) for t in toks] if len(toks) > 1 and toks[0] not in ("UI",) else [w]
        chain = []
        for w in parts:
            if chain and w.x0 - chain[-1].x1 > 45:
                break
            chain.append(w)
        for i, w in enumerate(chain):
            l = (chain[i - 1].x1 + w.x0) / 2 if i else max(x0, w.x0 - 11)
            r = (w.x1 + chain[i + 1].x0) / 2 if i + 1 < len(chain) else w.x1 + 11
            add("menu_item", (l, top, r, top + 25), w.text)
        top += 26
    f = frame(img)
    pics = [b for b in images(img) if not f or iou(b, f) < 0.2 and not (f[0] <= b[0] and b[2] <= f[2])] + ([f] if f else [])
    for b in pics:
        add("image", b)
    rounds = []
    cand = [b for b in candidates(img, rounds=rounds) if b[1] >= top - 1]
    inside = lambda b, p: p[0] - 2 <= b[0] and p[1] - 2 <= b[1] and b[2] <= p[2] + 2 and b[3] <= p[3] + 2
    cand += [b for b in tight(img, words) if b[1] >= top and all(iou(b, c) < 0.3 for c in cand)]
    cand = [b for b in cand if not any(inside(b, p) for p in pics)]
    rounds = [b for b in dedupe(rounds, 0.5) if not any(inside(b, p) for p in pics) and b[1] >= top]
    for b in rounds:
        add("button", b)
    boxes = []
    for b in cand:
        w, h = b[2] - b[0], b[3] - b[1]
        if h > 46 and not (h <= 60 and 35 <= w <= 110) or w > 270:                                     # panel or wide header
            if 230 <= w <= 300:
                boxes.append(b)
            continue
        if any(iou(b, r) > 0.4 for r in rounds):
            continue
        ws = sorted([t for t in words if b[0] <= t.cx <= b[2] and b[1] <= t.cy <= b[3]], key=lambda t: (round(t.cy / 9), t.x0))
        text = " ".join(t.text for t in ws)
        in3 = img[b[1] + 3:b[3] - 3, b[0] + 3:b[2] - 3].reshape(-1, 3)
        fill = np.median(in3, 0) if len(in3) else np.zeros(3)
        ml = min((t.x0 for t in ws), default=b[0]) - b[0]
        mr = b[2] - max((t.x1 for t in ws), default=b[2])
        cut = b[2] >= W or b[0] <= 0
        if near(fill, (40, 49, 60), 4) and w >= 100 and 26 <= h <= 34:
            add("dropdown", b, text)
            continue
        # panel title: text on the left and no equal control right above or below (those are buttons in a column)
        twin = w < 230 and not cut and any(abs(c[0] - b[0]) < 2 and abs(c[2] - b[2]) < 3 and abs(c[3] - c[1] - h) < 2 and h <= abs(c[1] - b[1]) < h + 8
                                           for c in cand)
        if w >= 100 and h <= 32 and ws and mr > 55 and ml < 24 and mr > 2.2 * ml + 20 and not twin:
            if w >= 230:
                boxes.append(b)
            continue
        if b[2] >= W and w >= 85 and h <= 32 and ws and ml < 24 and any(near(fill, f, 12) for f in HEADER_FILLS):
            continue
        if re.match(r"acq_\d|.*\.(png|tif)$", text) or any(abs(p[0] - b[0]) < 6 and abs(p[3] - b[1]) < 5 for p in pics):   # photo caption
            continue
        if any(near(fill, f, 5) for f in FIELD_FILLS) and 23 <= h <= 31 and (w <= 80 or cut) and (not ws or ml < 12):
            add("text_field", b, text or _line(img, b))
            continue
        ro = next((f for f in READOUT_FILLS if near(fill, f, 2)), None)
        if ro is not None and (h <= 21 or ws and not cut and mr < 6 and ml > 12 or ro == (0, 0, 0)):
            continue
        add("button", b, text or _line(img, b))
    heads = [b for b in boxes if b[3] - b[1] <= 34]               # the small arrow that undocks the panel, top right
    tops = heads + [b for b in boxes if b[3] - b[1] > 34 and not any(abs(b[1] - k[3]) < 8 and abs(b[0] - k[0]) < 8 for k in heads)]
    for b in dedupe(tops, 0.6):
        if b[2] >= W or b[2] - b[0] < 270:
            continue
        f = (b[2] - 20, b[1] + 3, b[2] - 4, b[1] + 15)
        c = img[f[1]:f[3], f[0]:f[2]].astype(int)
        if abs(c - np.median(c.reshape(-1, 3), 0)).max() > 60 and not any(iou(f, o["bbox"]) > 0.05 for o in out if o["type"] == "button"):
            add("button", f, "")
    for b in float_bars(img) if floats else []:
        ws = sorted([t for t in words if b[0] <= t.cx <= b[2] - 24 and b[1] <= t.cy <= b[3]], key=lambda t: t.x0)
        out = [o for o in out if o["type"] in ("image", "title_bar") or iou(o["bbox"], b) < 0.3 and not (
            b[0] - 4 <= o["bbox"][0] and o["bbox"][2] <= b[2] + 4 and b[1] - 4 <= o["bbox"][1] and o["bbox"][3] <= b[3] + 4)]
        add("title_bar", b, " ".join(t.text for t in ws))
        if b[2] < W:
            add("button", (max(0, b[2] - 24), b[1] + 3, b[2] - 4, b[1] + 21), "×")
    for o in out:
        t = o["label"].replace("。", "°").replace("μ", "µ").strip()
        if o["type"] == "button":
            t = re.sub(r"^[xX](?=\d)", "×", t)
            t = re.sub(r"^\+(?=2$)", "÷", t)                      # the pair of buttons ×2 and ÷2
            t = re.sub(r"(?<![a-z]{3})-", " −", t)
        if o["type"] == "text_field" and not t:
            t = "°"                                               # the grey label that the OCR cannot see is usually this one
        o["label"] = t
    return out
