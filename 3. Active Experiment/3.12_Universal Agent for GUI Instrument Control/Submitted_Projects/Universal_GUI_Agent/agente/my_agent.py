"""Agent for challenge 3.12: operates a microscope GUI with screenshots, mouse and keyboard only.

It only uses the public methods of Screen (screenshot, click, double_click, drag, scroll, type, key, wait).
It never touches screen._page, the DOM or the simulators' APIs.

Every action follows the same loop: look -> decide -> act -> look again; if nothing changed, try another way.
"""
from __future__ import annotations
import os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import eyes
import rects
import tem
from eyes import key, sim
from hands import GUI, NotFound, number, same_row

ACQUIRE = ["Acquire", "Photo", "PHOTO", "Capture", "Grab"]
ACQUIRE_MENU = ACQUIRE + ["Save Image (PHOTO)", "Save Image", "Save image..."]
SET = ["Set", "SET", "OK"]


# ---------------------------------------------------------------------------------------------- challenge functions
def parse_gui(screen, info):
    """List of the visible controls: box, type and label (see rects.py).
    If the window goes beyond the screen, the labels of the controls at the edge are cut: the window is dragged inwards to read
    them whole, then put back, and only what can be seen from its original place is returned."""
    floats = info.get("level", 1) >= 2
    img = screen.screenshot()
    W, t = img.shape[1], eyes.title_bar(img)
    if not t or eyes.is_maximised(img):
        return rects.parse(img, floats=floats)
    D, y, mid = 300, t[1] + 14, (t[0] + t[2]) // 2            # D: how far the window is moved

    def still():                                              # screenshot once the window has stopped moving (slow when the computer is busy)
        old = screen.screenshot()
        for _ in range(12):
            screen.wait(0.3)
            new = screen.screenshot()
            if np.array_equal(old[:100], new[:100]):
                break
            old = new
        return new

    def moved(d):                                             # what is read with the window moved by d pixels
        screen.drag(mid - d // 2, y, mid + d - d // 2, y)
        shot = still()
        screen.drag(mid + d - d // 2, y, mid - d // 2, y)
        t2 = eyes.title_bar(shot)
        return rects.parse(shot, floats=floats) if t2 and abs(t2[1] - t[1]) <= 1 else None

    left = moved(D) if t[0] <= 20 else None
    right = moved(-D) if t[2] >= W - 2 else None
    here = rects.parse(still(), floats=floats)
    out, bar = [], None
    if left is not None:                                      # window moved right: everything that is seen whole
        bar = max((e for e in left if e["type"] == "title_bar"), key=_width, default=None)
        for e in left:
            b = e["bbox"]
            if e is not bar and b[2] < W - 2 and b[2] - D >= 3:
                out.append(dict(e, bbox=[max(0.0, b[0] - D), b[1], b[2] - D, b[3]]))
    for e in right or []:                                     # window moved left: what the right edge cuts
        b = e["bbox"]
        if b[0] > 2 and _width(e) < W / 2 and b[0] + D <= W - 3 and b[2] + D > W - 3:
            out.append(dict(e, bbox=[b[0] + D, b[1], float(W), b[3]]))
    main = max((e for e in here if e["type"] == "title_bar"), key=_width, default=None)
    for e in here:                                            # and the rest, from the screenshot in its place
        b = e["bbox"]
        if e is main:
            out.append(dict(e, label=bar["label"], bbox=[0.0] + b[1:]) if bar else e)
            continue
        cut = left is not None and b[0] <= 3 or right is not None and b[2] >= W - 3
        if (not cut or e["type"] == "image") and all(rects.iou(b, o["bbox"]) < 0.4 for o in out):
            out.append(e)
    return out


def _width(e):
    return e["bbox"][2] - e["bbox"][0]


def open_gun_valve(screen, info):
    g = GUI(screen, info, "open_gun_valve")
    if g.kind == "TEM":
        return tem.retry(g, tem.open_valves)
    g.maximise()
    for attempt in range(3):
        box, words = g.open_panel("gun")
        if _valve_state(words) == "open":
            g.note("checked: the valve is open")
            return True
        btn = [w for w in words if re.fullmatch(r"(gun)?(valve)?open", key(w.text))]
        if not btn:
            continue
        b = max(btn, key=lambda w: w.cy)                      # the button is below the reading
        g.click(b.cx, b.cy, "button '%s'" % b.text)
        g.look(1.5)
        if _valve_state(g.read(box)) == "open":
            g.note("checked: the valve is open")
            return True
    return False


def _valve_state(words):
    """Reads the 'Gun valve ... Open/Closed' row of the panel."""
    for w in words:
        if "valve" in key(w.text) and not re.search(r"open$|close$", key(w.text)):
            for o in same_row(words, w):
                if sim(o.text, "Closed") > 0.8:
                    return "closed"
                if sim(o.text, "Open") > 0.8:
                    return "open"
        if re.search(r"valve\W*=?\W*closed$", w.text, re.I):
            return "closed"
    return None


def _last_shot(g):
    """Crop of the newest gallery thumbnail (the top one), or None if there is none in sight."""
    ws = [w for w in g.read(scale=1.5) if re.match(r"acq\W*_?\s*\d", w.text.lower())]
    if not ws:
        return None
    w = min(ws, key=lambda w: (w.cy, w.x0))
    return (int(w.x0), max(0, int(w.y0) - 130), min(g.img.shape[1], int(w.x0) + 190), int(w.y0) - 8)


def _freezing(g):
    """Orange notice 'freezing at end of frame' at the foot of the image: the acquisition is still running."""
    r = live_rect(g.img)
    if r is None:
        return False
    strip = (r[0], max(0, r[3] - 110), r[2], min(g.img.shape[0], r[3] + 25))
    return any("freezin" in key(w.text) for w in g.read(strip))


def acquire_image(screen, info):
    g = GUI(screen, info, "acquire_image")
    if g.kind == "TEM":
        return tem.retry(g, tem.acquire)
    g.maximise()
    g.look()
    for attempt in range(3):
        before, box = g.look(), _last_shot(g)
        g.look()                                              # reading the gallery takes time: look again where the button is
        btn = _acquire_button(g)
        if btn is not None:
            g.click(btn.cx, btn.cy, "button '%s'" % btn.text)
        else:
            items = g.open_menu("File")
            it = eyes.find(items, ACQUIRE_MENU, 0.75)
            if it is None:
                raise NotFound("acquire: %s" % [w.text for w in items])
            g.click(it.cx, it.cy, "menu File > '%s'" % it.text)
        t0, seen = time.time(), False                         # a frame takes seconds: wait until it has really finished
        while time.time() - t0 < 60:
            g.look(0.7)
            if box is not None:                               # gallery in sight: a new thumbnail appears
                cut = lambda im: im[box[1]:box[3], box[0]:box[2]].astype(np.int16)
                new = abs(cut(g.img) - cut(before)).mean() > 2
            else:                                             # no gallery: the notice at the foot of the image appears and goes away
                busy = _freezing(g)
                new, seen = seen and not busy, seen or busy
                if not seen and time.time() - t0 > 12:        # the button moves a little after each frame: the click may have missed it
                    break
            if new:
                g.look(1.0)
                g.note("image acquired")
                return True
        g.note("no new image came out: try again")
    return False


def _acquire_button(g):
    """The main (amber) 'Acquire' button below the image."""
    a = g.img.astype(int)
    m = ((a[..., 0] - a[..., 2] > 110) & (a[..., 0] > 190) & (a[..., 1] > 130)).astype(np.uint8)
    m[:56] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    for x, y, w, h, area in st[1:]:
        if 40 <= w <= 160 and 18 <= h <= 50 and area > 0.6 * w * h:
            hit = eyes.find(g.read((x - 4, y - 4, x + w + 4, y + h + 4)), ["Acquire"], 0.8)
            if hit:
                return hit
    return None


# ------------------------------------------------------------------ readings
def _num(t):
    return float(t.replace(",", "").rstrip("."))


def status(g):
    """What the status line below the image says: {mag, wd (mm), kv, x, y (mm)}; only what is read properly."""
    H, W = g.img.shape[:2]
    ws = [w for w in g.read((0, H - 130, W, H), 1.5)]
    rows = {}
    for w in ws:
        rows.setdefault(next((k for k in rows if abs(k - w.cy) < 9), w.cy), []).append(w)
    out = {}
    for k in sorted(rows):
        t = " ".join(w.text for w in sorted(rows[k], key=lambda w: w.x0))
        for name, pat in (("mag", r"mag\W*(\d{1,3}(?:[,.]\d{3})+|\d{2,})"), ("wd", r"WD\W*(\d+\.\d+)\s*mm"),
                          ("kv", r"EHT\W*(\d+\.?\d*)\s*kV"), ("xy", r"stage\W*(-?\d+\.\d{3})\s*[,.]?\s*(-?\d+\.\d{3})\s*mm")):
            m = re.search(pat, t, re.I)
            if m and name not in out:
                if name == "xy":
                    out["x"], out["y"], out["xy"] = float(m.group(1)), float(m.group(2)), True
                elif name == "mag":
                    out["mag"] = float(re.sub(r"[,.]", "", m.group(1)))
                else:
                    out[name] = float(m.group(1))
    return out


def _read_mag(words):
    for w in words:
        t = w.text.replace("×", "x").replace("X", "x").replace(" ", "")
        m = re.search(r"(?<![/\d.])(\d[\d,.]*)x$", t)
        if m:
            v = number(m.group(1).replace(".", ","))             # the thousands separator can be read as a dot
            if v and v >= 10:
                return v
    return None


def _read_wd(words):
    for w in words:
        m = re.search(r"(\d+\.\d{3,4})\s*mm$", w.text)
        if m:
            return float(m.group(1))
    return None


def _read_xy(words):
    for w in words:
        m = re.search(r"(-?\d+\.\d{3})\s*[,.]?\s*(-?\d+\.\d{3})\s*mm$", w.text)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None


# ------------------------------------------------------------------ typing values in the fields
def _fill(g, x, y, text, what):
    g.click(x, y, what)
    g.s.key("ControlOrMeta+a")
    g.s.type(text)


def _locate(g, group):
    """First field with a Set/OK button in a panel: (panel box, x of the field, button)."""
    box, words = g.open_panel(group)
    sets = [w for w in words if (sim(w.text, "Set") > 0.9 or key(w.text) == "ok") and w.x0 > (box[0] + box[2]) / 2]
    if not sets:
        raise NotFound("Set button in %s: %s" % (group, [w.text for w in words]))
    b = min(sets, key=lambda w: w.cy)                         # the first row with Set; the second one is another quantity (angle)
    left = [w for w in same_row(words, b) if w.cx > box[0] + 90 and w.x1 < b.x0]
    return box, (left[-1].cx if left else b.cx - 110), b


def _set_in_panel(g, group, text, good, current):
    """Types a value in the panel's field and checks the reading. good(value) -> bool."""
    for attempt in range(3):
        box, x, b = _locate(g, group)
        _fill(g, x, b.cy, text, "field in '%s'" % group)
        g.look(0.1)
        g.click(b.cx, b.cy, "type %s and press '%s'" % (text, b.text))
        for _ in range(4):
            g.look(0.6)
            v = current(g, box)
            if v is not None and good(v):
                g.note("checked: %s" % (v,))
                return True
    return False


def set_mag(g, target):
    return _set_in_panel(g, "mag", "%d" % round(target), lambda v: abs(v / target - 1) < 0.03,
                         lambda g, box: _read_mag(g.read(box)) or status(g).get("mag"))


def set_wd(g, mm):
    return _set_in_panel(g, "focus", "%.5f" % mm, lambda v: abs(v - mm) < 0.0015,
                         lambda g, box: _read_wd(g.read(box)) or status(g).get("wd"))


def go_to(g, x, y):
    """Moves the stage to (x, y) in mm by typing the coordinates and pressing Go."""
    for attempt in range(3):
        box, words = g.open_panel("stage")
        lab = next((w for w in words if re.fullmatch(r"[x×]/?[yv]/?[z2]", key(w.text)) and w.x0 < box[0] + 60), None)
        zf = next((w for w in words if re.fullmatch(r"z[mnr]+", key(w.text))), None)
        row = sorted([w for w in same_row(words, lab or zf) if w.x0 > box[0] + 90], key=lambda w: w.x0) if lab or zf else []
        if not row:
            raise NotFound("X / Y fields: %s" % [w.text for w in words])
        # the three fields X, Y, Z are in a row, 66 px apart; they may show 'X mm' or a number typed before
        fx = row[0] if row[0].x0 < box[0] + 140 else eyes.Word("", row[0].x0 - 66, row[0].y0, row[0].x0 - 30, row[0].y1)
        xs = [w for w in row if 40 < w.x0 - fx.x0 < 95]
        fy = xs[0].cx if xs else fx.cx + 66
        btn = [w for w in words if key(w.text) in ("go", "goto", "move") and 10 < w.cy - fx.cy < 60 and w.x0 > fx.x0]
        if not btn:
            raise NotFound("Go button: %s" % [w.text for w in words])
        _fill(g, fx.cx, fx.cy, "%.4f" % x, "stage field X")
        _fill(g, fy, fx.cy, "%.4f" % y, "stage field Y")
        g.look(0.1)
        g.click(btn[0].cx, btn[0].cy, "go to %.4f, %.4f mm" % (x, y))
        for _ in range(12):
            g.look(0.6)
            v = _read_xy(g.read((box[0], box[1], box[2], min(box[3], box[1] + 60)), 2.5))
            if v is None:
                st = status(g)
                v = (st["x"], st["y"]) if "xy" in st else None
            if v and abs(v[0] - x) < 0.0011 and abs(v[1] - y) < 0.0011:
                g.look(0.6)
                g.note("checked: stage at %.3f, %.3f mm" % v)
                return True
    return False


def change_magnification(screen, info, factor):
    g = GUI(screen, info, "change_magnification")
    if g.kind == "TEM":
        return tem.retry(g, tem.change_magnification, factor)
    g.maximise()
    cur = status(g).get("mag")
    if cur is None:
        cur = _read_mag(g.open_panel("mag")[1])
    if cur is None:
        raise NotFound("current magnification")
    return set_mag(g, cur * factor)


def change_beam_diameter(screen, info, factor):
    """Only the TEM has it."""
    return tem.retry(GUI(screen, info, "change_beam_diameter"), tem.change_beam_diameter, factor)


# ------------------------------------------------------------------ the live image
def live_rect(img):
    """Rectangle (the visible part) of the microscope image: the large, light, grainy area of the screen.
    Light panels do not count even if they touch it: their background is flat (each pixel equals its neighbours), the image is not."""
    gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
    k3 = np.ones((3, 3), np.uint8)
    flat = ((cv2.dilate(gray, k3) - cv2.erode(gray, k3)) <= 1).astype(np.float32)
    m = ((cv2.blur(gray, (15, 15)) > 30) & (cv2.blur(flat, (15, 15)) < 0.35)).astype(np.uint8)
    m[:56] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    c = [s for s in st[1:] if s[2] > 350 and s[3] > 300 and s[4] > 0.7 * s[2] * s[3]]
    if not c:
        return None
    x, y, w, h, _ = max(c, key=lambda s: s[4])
    return int(x) + 5, int(y) + 5, int(x + w) - 5, int(y + h) - 5


def middle(rect):
    """Centre of the whole image (it is 4:3), even if a panel or the edge of the screen hides its right side."""
    x0, y0, x1, y1 = rect
    full = (y1 - y0) * 4 / 3
    return x0 + max(x1 - x0, full if x1 - x0 < 0.93 * full else 0) / 2, (y0 + y1) / 2


def unfinished(g, rect):
    """True while the screen says 'preview' or 'computing' under the live image: the final one is still to come."""
    x0, _, _, y1 = rect
    return any(eyes.key(w.text).startswith(("preview", "comput")) and not eyes.key(w.text).startswith("computed")
               for w in g.read((x0 - 8, y1 - 22, x0 + 190, y1 + 24), 3.0))


def finish(g, rect, timeout=30.0):
    """Waits for the final live image. On a slow computer, the previews still show the previous place or focus."""
    t0 = time.time()
    while unfinished(g, rect) and time.time() - t0 < timeout:
        g.look(0.5)


def settle(g, rect, before, timeout=9.0, still=1.3):
    """Waits until the live image differs from 'before' and then stops changing (each frame takes seconds)."""
    x0, y0, x1, y1 = rect
    cut = lambda im: im[y0 + 60:y1 - 60, x0:x1]
    same = lambda a, b: bool(np.array_equal(a, b)) or abs(a.astype(np.int16) - b).mean() < 0.05
    t0, last, t_last, changed = time.time(), cut(g.img), time.time(), not same(cut(g.img), cut(before))
    while time.time() - t0 < timeout:
        now = cut(g.look(0.3))
        if not same(now, last):
            last, t_last, changed = now, time.time(), True
        elif changed and time.time() - t_last > still:
            break
    finish(g, rect)
    return changed


def particles(img, rect):
    """Bright particles on the background: [(x, y, radius)] on screen, largest first."""
    x0, y0, x1, y1 = rect
    a = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(a, (0, 0), 2.5).astype(float)
    med = np.median(b)
    mad = np.median(abs(b - med)) * 1.48 + 1
    m = (b > med + max(18, 3 * mad)).astype(np.uint8)
    m[:50] = 0                                                # labels at the top and scale bar
    m[-50:, :170] = 0
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r > 5 and cv2.contourArea(cv2.convexHull(c)) > 0.7 * np.pi * r * r:
            out.append((x0 + cx, y0 + cy, r))
    return sorted(out, key=lambda p: -p[2])


def sharpness(img, rect):
    x0, y0, x1, y1 = rect
    a = cv2.cvtColor(np.ascontiguousarray(img[y0 + 50:y1 - 50, x0:x1]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    s1, s2 = cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(a, (0, 0), 4)
    return float((s1 - s2).var() / (a.mean() + 1) ** 2)


def find_feature(screen, info):
    """Centres the largest particle in view and zooms in until it fills a good part of the image."""
    g = GUI(screen, info, "find_feature")
    if g.kind == "TEM":
        return tem.retry(g, tem.find_feature)
    g.maximise()
    g.look(0.3)
    rect = live_rect(g.img)
    if rect is None:                                          # no live image: the valve must be closed
        open_gun_valve(screen, info)
        g.look(2.0)
        rect = live_rect(g.img)
        if rect is None:
            raise NotFound("live image")
    finish(g, rect)
    x0, y0, x1, y1 = rect
    (mx, my), vx, w = middle(rect), (x0 + x1) / 2, x1 - x0     # centre of the image and centre of its visible part
    ok = False
    for attempt in range(6):
        ps = [p for p in particles(g.img, rect) if abs(p[0] - vx) < 0.42 * w and abs(p[1] - my) < 0.40 * (y1 - y0)]
        if not ps:                                            # nothing here: move on by almost one field of view and look again
            before = g.img
            g.s.double_click(x1 - 25, my)
            g.look(0.3)
            settle(g, rect, before)
            continue
        p = ps[0]
        if abs(p[0] - mx) < 0.03 * w and abs(p[1] - my) < 0.03 * w:
            ok = True
            break
        near = min(ps[:4], key=lambda q: abs(q[0] - mx) + abs(q[1] - my)) if attempt else p
        g.note("centre this particle (double-click)", near[0], near[1])
        before = g.img
        g.s.double_click(near[0], near[1])
        g.look(0.3)
        settle(g, rect, before)
        now = [q for q in particles(g.img, rect) if abs(q[0] - mx) < 0.05 * w and abs(q[1] - my) < 0.05 * w]
        if now:
            p, ok = now[0], True
            break
    if not ok:
        return False
    cur = status(g).get("mag") or _read_mag(g.open_panel("mag")[1])
    if cur:
        zoom = float(np.clip(0.09 * w / p[2], 1.0, 8.0))       # final diameter: about 18 % of the image width
        if zoom > 1.2:
            before = g.img
            set_mag(g, round(cur * zoom, -2))
            settle(g, rect, before)
    g.note("particle centred")
    return True


FOCUS_MAG = 60000                                              # at low magnification, 40 um of defocus can hardly be seen


def maximize_focus(screen, info):
    """Focuses as by hand: raise the magnification, try working distances, keep the sharpest one and go back."""
    g = GUI(screen, info, "maximize_focus")
    if g.kind == "TEM":
        return tem.retry(g, tem.maximize_focus)
    g.maximise()
    g.look(0.5)
    rect = live_rect(g.img)
    st = status(g)
    mag, wd = st.get("mag"), st.get("wd")
    if wd is None:
        wd = _read_wd(g.open_panel("focus")[1])
    if rect is None or wd is None:
        raise NotFound("live image or working distance")
    zoomed = bool(mag) and not 0.6 * FOCUS_MAG < mag < 1.6 * FOCUS_MAG
    if zoomed:
        before = g.img
        set_mag(g, FOCUS_MAG)
        settle(g, rect, before)
    box, xf, b = _locate(g, "focus")
    seen, extra = {}, 0.0

    def measure(um):
        """Sharpness at the initial working distance + um micrometres."""
        um = round(um, 1)
        if um not in seen:
            before = g.look()
            _fill(g, xf, b.cy, "%.5f" % (wd + um * 1e-3), "focus field")
            g.s.click(b.cx, b.cy)
            g.look(0.2)
            settle(g, rect, before)
            if extra:
                g.look(extra)
            seen[um] = sharpness(g.img, rect)
            g.note("focus %+.1f um: sharpness %.2f" % (um, 1e3 * seen[um]))
        return seen[um]

    for extra in (0.0, 2.5, 6.0):                             # on a slow computer the image arrives late: repeat and wait longer
        seen.clear()
        step = 20.0
        for um in (0, -step, step):
            measure(um)
        for _ in range(12):                                       # keep going the way it improves until the maximum is behind
            top = max(seen, key=seen.get)
            if top == min(seen):
                measure(top - step)
            elif top == max(seen):
                measure(top + step)
            else:
                break
        for step in (7.0, 2.5):                                   # refine around the best point
            top = max(seen, key=seen.get)
            measure(top - step), measure(top + step)
        top = max(seen, key=seen.get)
        ok = set_wd(g, wd + top * 1e-3)
        before = g.img
        settle(g, rect, before, 4.0)
        g.look(2.0 + extra)
        now = sharpness(g.img, rect)
        g.note("focus check: sharpness %.2f, the best was %.2f" % (1e3 * now, 1e3 * seen[top]))
        if now > 0.82 * seen[top]:
            break
        box, xf, b = _locate(g, "focus")
    if zoomed:
        set_mag(g, mag)
    return ok


def store_image(screen, info, folder):
    """Saves the live image with the voltage and the exact position in the file name."""
    g = GUI(screen, info, "store_image")
    if g.kind == "TEM":
        return tem.retry(g, tem.store_image, folder)
    g.maximise()
    g.look(0.3)
    st = status(g)
    if "xy" not in st:
        xy = _read_xy(g.open_panel("stage")[1])
        if xy is None:
            raise NotFound("stage position")
        st["x"], st["y"] = xy
    # the screen only shows whole micrometres: typing that value again leaves the stage at an exactly known point
    if not go_to(g, st["x"], st["y"]):
        return None
    g.look(1.5)
    kv = st.get("kv")
    if kv is None:
        m = [re.search(r"(\d+\.\d+)\s*kV", w.text) for w in g.read()]
        kv = next(float(x.group(1)) for x in m if x)
    r = live_rect(g.img) or (0, 0, g.img.shape[1], g.img.shape[0])
    path = Path(folder) / ("image_HT%gkV_X%.3fum_Y%.3fum.png" % (kv, st["x"] * 1e3, st["y"] * 1e3))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(g.img[r[1]:r[3], r[0]:r[2]]), cv2.COLOR_RGB2BGR))
    g.note("saved %s" % path.name)
    return str(path)


def run_api_sequence(screen, info, calls):
    """Translates calls of the vendor's API into actions on the screen."""
    g = GUI(screen, info, "run_api_sequence")
    if g.kind == "TEM":
        return tem.run_calls(g, calls)
    g.maximise()
    done = []
    for c in calls:
        m = re.match(r'\s*sem\.(\w+)\((.*)\)\s*$', c)
        args = [a.strip().strip("\"'") for a in m.group(2).split(",")] if m else []
        name = m.group(1) if m else ""
        if name == "Set" and args[0] == "DP_COLUMN_CHAMBER_VALVE":
            done.append(open_gun_valve(screen, info))
        elif name == "Set" and args[0] == "AP_MAG":
            done.append(set_mag(g, float(args[1])))
        elif name == "Set" and args[0] == "AP_WD":
            done.append(set_wd(g, float(args[1]) * 1e3))
        elif name == "MoveStage":
            done.append(go_to(g, float(args[0]) * 1e3, float(args[1]) * 1e3))
        elif name == "Grab":
            done.append(acquire_image(screen, info))
        else:
            raise NotFound("unknown call: %s" % c)
    return done
