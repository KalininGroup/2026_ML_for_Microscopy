"""TEM tasks (the two transmission microscopes), with screenshots, mouse and keyboard only.

The TEMs have hardly any field to type in: the work is done with "less" and "more" buttons. The method is always the same:
read the value, press, read again to learn how much each press moves it, and go on until it arrives.
"""
from __future__ import annotations
import math, re, time
from pathlib import Path

import cv2
import numpy as np

import eyes
import rects
from eyes import key, sim
from hands import NotFound, same_row

UNIT_NM = {"nm": 1.0, "um": 1e3, "µm": 1e3, "mm": 1e6}


def _norm(t):
    t = t.replace("μ", "µ").replace("×", "x").replace("X", "x").replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"(?<=\d)\s*[uµyp]m", " um", t)


def rows_of(words, tol=8):
    """Groups the words in lines, top to bottom; each line, left to right."""
    out = []
    for w in sorted(words, key=lambda w: w.cy):
        if out and abs(out[-1][-1].cy - w.cy) < tol:
            out[-1].append(w)
        else:
            out.append([w])
    return [sorted(r, key=lambda w: w.x0) for r in out]


def line(row):
    return _norm(" ".join(w.text for w in row))


# ------------------------------------------------------------------ readings
def steady(g, n=9):
    """Removes the noise of the live camera: the minimum of several screenshots. The noise changes; the label does not."""
    m = g.look()
    for _ in range(n - 1):
        g.s.wait(0.12)
        m = np.minimum(m, g.s.screenshot())
    return m


def status(g, need=()):
    """Labels above the image: magnification, voltage, beam diameter (nm), screen current (nA).
    'need': what is required; if the noise hides it, look again with several screenshots."""
    out = _status(g.img)
    for k in range(2):
        if all(n in out for n in need):
            break
        for a, v in _status(steady(g, 9 + 4 * k), 2.0 if k else 2.5).items():
            out[a] = v
    return out


def _status(img, scale=2.5):
    out = {}
    for r in rows_of(eyes.read(img, (0, 100, img.shape[1], 200), scale)):
        t = line(r)
        m = re.search(r"(?:\bLM|Mi|SA|Mh|5A)\W*(\d[\d,.]*)\s*([kKM]?)\s*[x*]", t)
        if m and "mag" not in out:
            out["mag"] = float(_dec(m.group(1), m.group(2))) * {"k": 1e3, "K": 1e3, "M": 1e6}.get(m.group(2), 1)
        m = re.search(r"(?<!\d)(80|[12]\d0|300)\s*[kx]V", t, re.I)
        if m:
            out.setdefault("kv", float(m.group(1)))
        m = re.search(r"(\d+\.?\d*)\s*(nm|um|mm)\W*bea", t)
        if m:
            out.setdefault("beam", _three(m.group(1)) * UNIT_NM[m.group(2)])
        m = re.search(r"(?:^|\s)(\d+\.\d+)$", t)
        if m:
            out.setdefault("current", float(m.group(1)))
    return out


def _three(t):
    """The diameter has 3 digits at most: if there are more, the first one is the 'spot' number stuck to it ('3 . 1.58' -> '31.58')."""
    while len(re.sub(r"\D", "", t)) > 3 and "." in t[2:] or re.fullmatch(r"\d{4,}", t):
        t = t[1:]
    return float(t)


def _dec(t, unit):
    """'9,500' -> 9500; '1.05' -> 1.05 (with k or M the dot is a decimal point; without them it separates thousands)."""
    t = t.rstrip(".,")
    return t.replace(",", ".") if unit else re.sub(r"[,.]", "", t)


def begin(g):
    """Window maximised, and a moment for the screen to show the state of the microscope."""
    g.maximise()
    g.s.scroll(800, 500, 0, -3000)                            # the page scrolled to the top: the labels of the image are there
    for _ in range(40):                                       # 'Preparing the specimen... ready when this message disappears'
        g.look(1.2)
        if not any("preparing" in key(w.text) for w in g.read((300, 400, g.img.shape[1], 650), 1.5)):
            break
        g.note("wait: the microscope is still preparing the specimen")


def retry(g, fn, *a):
    """If something is not found (a menu half open, a notice on top), close whatever is in the way and try again."""
    for k in range(3):
        try:
            return fn(g, *a)
        except NotFound as e:
            g.look()
            g.note("not found, try again: %s" % e)
            g.s.key("Escape")
            g.s.move(700, 600)
            g.s.wait(1.0)
            if k == 2:
                return False


def screen_rect(g):
    """The square of the live image (green or amber frame)."""
    f = rects.frame(g.img)
    return (f[0] + 4, f[1] + 4, f[2] - 4, f[3] - 4) if f else None


def beam_on_screen(g):
    """Does the beam reach the screen? The central area lights up (without a coloured frame, the 'Column valves closed' notice decides)."""
    r = screen_rect(g)
    if r is None:
        words = g.read((250, 350, g.img.shape[1], 750), 1.5)
        return not any("closed" in key(w.text) for w in words)
    w = r[3] - r[1]
    cx, cy = r[0] + w / 2, (r[1] + r[3]) / 2
    c = g.img[int(cy - 0.3 * w):int(cy + 0.3 * w), int(cx - 0.3 * w):min(int(cx + 0.3 * w), r[2])]
    return float((c.max(2) > 70).mean()) > 0.10


# ------------------------------------------------------------------ less and more buttons
def _boxes(g, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    return [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in rects.candidates(g.img[y0:y1, x0:x1])
            if 14 <= c - a <= 170 and 12 <= d - b <= 46]


def _is_minus(g, b):
    c = g.img[b[1] + 4:b[3] - 4, b[0] + 4:b[2] - 4].astype(int)
    ink = abs(c - np.median(c.reshape(-1, 3), axis=0)).max(2) > 60
    ys = np.flatnonzero(ink.any(1))
    return len(ys) > 0 and ys[-1] - ys[0] <= 4


def buttons_for(g, box, value):
    """Buttons (less, more) that go with a reading, for the arrangement of each vendor."""
    bs = _boxes(g, box)
    row = [b for b in bs if abs((b[1] + b[3]) / 2 - value.cy) < 9 and not (b[0] <= value.cx <= b[2])]
    left = [b for b in row if b[2] <= value.x0 + 4]
    right = sorted([b for b in row if b[0] >= value.x1 - 4], key=lambda b: b[0])
    if left and right:                                        # [<] value [>]
        return max(left, key=lambda b: b[2]), right[0]
    if len(right) >= 2:                                       # value [more][less]  or  value [-][+]
        return (right[0], right[1]) if _is_minus(g, right[0]) else (right[1], right[0])
    below = [b for b in bs if 12 < (b[1] + b[3]) / 2 - value.cy < 46]
    if below:                                                 # value, and below it [- X][+ X]
        y = min((b[1] + b[3]) / 2 for b in below)
        pair = sorted([b for b in below if abs((b[1] + b[3]) / 2 - y) < 6], key=lambda b: b[0])
        if len(pair) >= 2:
            return pair[0], pair[1]
    raise NotFound("more and less buttons next to '%s'" % value.text)


def mid(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def press(g, b, n=1, what="", gap=0.08):
    x, y = mid(b)
    if what:
        g.note("%s (%d %s)" % (what, n, "time" if n == 1 else "times"), x, y)
    for _ in range(n):
        g.s.click(x, y)
        g.s.wait(gap)


def _value(words, pat):
    """Word of the panel that matches the pattern; first it joins the pieces into which the OCR splits a number ('22.' '5 kx')."""
    part = lambda w: re.search(r"\d", w.text) or re.fullmatch(r"[kKMnuµ]?[x*m]", _norm(w.text).strip())
    for r in rows_of(words):
        g = []
        for w in r:
            if g and part(w) and part(g[-1]) and w.x0 - g[-1].x1 < 14:
                a = g[-1]
                tight = re.search(r"[\d.]$", a.text) and re.match(r"[\d.]", w.text) and w.x0 - a.x1 < 9
                g[-1] = eyes.Word(a.text + ("" if tight else " ") + w.text, a.x0, min(a.y0, w.y0), w.x1, max(a.y1, w.y1))
            else:
                g.append(w)
        for w in g:
            if re.search(pat, _norm(w.text)):
                return w
        m = [w for w in g if part(w)]
        if m and re.search(pat, line(m)):
            return eyes.Word(line(m), m[0].x0, m[0].y0, m[-1].x1, m[0].y1)
    return None


MAG_PAT = r"(?<![\d.])(\d[\d,.]*)\s*([kKM]?)\s*[x*]$"


def mag_value(words):
    """(word, magnification) read in the magnification panel."""
    v = _value(words, MAG_PAT)
    if v is None:
        return None, None
    m = re.search(MAG_PAT, _norm(v.text))
    return v, float(_dec(m.group(1), m.group(2))) * {"k": 1e3, "K": 1e3, "M": 1e6}.get(m.group(2), 1)


def read_mag(g, box):
    for s in (2.0, 3.0):
        f = mag_value(g.read(box, s))[1]
        if f is not None:
            return f
    return None


def settled_mag(g, box, prev, most=12):
    """Magnification once it has stopped changing: two readings in a row that agree. A slow computer (a server without a
    graphics card) can take seconds to show the presses, and shows the steps in between on the way."""
    last = None
    for k in range(most):
        g.look(0.5)
        r = read_mag(g, box)
        if r is not None and r == last and (r != prev or k >= 5):
            return r
        if r is not None:
            last = r
    return last if last is not None else prev


def set_mag(g, target, tol, factor=None):
    """Presses less / more until the magnification is the step closest to 'target' (each step is 27 %).
    With 'factor', the target is that many times the current magnification."""
    box, words = g.open_panel("mag")
    v, cur = mag_value(words)
    if v is None:
        raise NotFound("magnification in the panel: %s" % [w.text for w in words])
    dn, up = buttons_for(g, box, v)
    if factor:
        target = cur * factor
    best, stuck, prev = None, 0, cur
    for _ in range(12):
        err = math.log(target / cur)
        if best is None or abs(err) < best:
            best = abs(err)
        if abs(err) < tol:
            g.note("checked: magnification %g" % cur)
            return True
        n = max(1, int(round(abs(err) / math.log(1.28))))
        press(g, up if err > 0 else dn, n, "magnification %g -> %g" % (cur, target))
        prev = cur
        cur = settled_mag(g, box, prev)
        if cur != prev and (cur > prev) != (err > 0):
            g.note("magnification went %g -> %g: the buttons are the other way round" % (prev, cur))
            dn, up = up, dn
        if cur == prev:
            stuck += 1
            if stuck >= 2:
                break
            g.note("magnification still %g: press again" % cur)   # the presses were lost, or the screen is very slow
            continue
        stuck = 0
        if (target - prev) * (target - cur) < 0 and abs(math.log(cur / prev)) < 0.35:
            break                                             # the target is between two consecutive steps
    ok = abs(math.log(target / cur)) < max(tol, 0.24)
    if not ok and cur != prev:                                # far away: one more step towards the target
        press(g, up if target > cur else dn, 1)
        cur = settled_mag(g, box, cur)
    elif ok and abs(math.log(target / prev)) < abs(math.log(target / cur)):
        press(g, up if prev > cur else dn, 1)                 # the step before was closer: go back to it
        cur = settled_mag(g, box, cur)
    g.note("magnification %g (asked %g)" % (cur, target))
    return abs(math.log(target / cur)) < max(tol, 0.24)


def change_magnification(g, factor):
    begin(g)
    return set_mag(g, None, 0.1, factor)


def _beam(g, prev=None, n=0.0):
    """Beam diameter (nm). If the change does not match the presses (n, in logarithm), read again with more screenshots."""
    cur = status(g, ("beam",)).get("beam")
    if prev is None or cur is None or abs(math.log(cur / prev)) < abs(n) + 0.8:
        return cur
    again = _status(steady(g, 13)).get("beam")
    return again if again is not None else cur


def _line(pairs):
    """Line diameter = a * brightness + b that most readings agree with (3 %): a misread number is left out. Returns a, b and how many."""
    best = (0.0, 0.0, 0)
    for i, (x0, y0) in enumerate(pairs):
        for x1, y1 in pairs[i + 1:]:
            if abs(x1 - x0) < 1e-3:
                continue
            a = (y1 - y0) / (x1 - x0)
            b = y0 - a * x0
            good = [(x, y) for x, y in pairs if abs(a * x + b - y) < 0.03 * y]
            if len(good) > best[2]:
                a, b = np.polyfit(*zip(*good), 1) if len(good) > 2 else (a, b)
                best = (float(a), float(b), len(good))
    return best


def _tail_number(r):
    """(value, word) of a line that ends in a number with 2 or more decimals. With other fonts (Linux) the OCR also reads the
    '-' and '+' buttons at the end of the line as text ('45.714 - +', or '45.714+' in one piece): they are left out."""
    r = list(r)
    while len(r) > 1 and not re.search(r"\d", r[-1].text) and len(re.sub(r"\W", "", r[-1].text)) <= 2:
        r.pop()                                               # '+', '-', '−', '<', '>', '十'... (no digits, at most 2 letters)
    w = r[-1]
    m = re.search(r"(\d+\.\d{2,})[\s+\-−–—<>|^*]*$", w.text)
    if not m:
        return None
    return float(m.group(1)), (w if m.group(1) == w.text.strip() else eyes.sub(w, m.group(1)))


def _illum(g):
    """Brightness value in its panel (sharp text) and its less and more buttons."""
    box, words = g.open_panel("illum")                        # every time: the column can move when a text changes
    rows = rows_of(words)
    lab = [r for r in rows if re.search(r"\d+\.\d{2,}$", line(r))]
    if lab:
        return float(re.search(r"\d+\.\d{2,}$", line(lab[0])).group()), buttons_for(g, box, lab[0][-1])
    for r in rows:
        t = _tail_number(r)
        if t:
            g.note("brightness %g (buttons read as text: '%s')" % (t[0], line(r)))
            return t[0], buttons_for(g, box, t[1])
    raise NotFound("beam brightness: %s" % [w.text for w in words])


def change_beam_diameter(g, factor):
    """Widens or narrows the beam with the brightness control until its diameter changes as requested.
    The diameter is read over the noisy image and is sometimes wrong (1.07 -> 4.07). It is a straight line of the brightness, so
    the two readings are compared at several points, and a diameter counts only where at least three of them agree."""
    begin(g)
    x, (dn, up) = _illum(g)
    x0, pairs, step, more = x, [], 0.13, 0                    # more: +1 if the 'up' button raises the brightness, -1 if it lowers it
    err, was = None, None
    for k in range(14):
        d = _beam(g)
        if d:
            pairs.append((x, d))
        a, b, n = _line(pairs)
        sure = n >= 3 and a * x0 + b > 0 and a * x + b > 0
        if sure:
            cur, goal = a * x + b, (a * x0 + b) * factor
            err = math.log(goal / cur)
            if was and abs(math.log(cur / (a * was[0] + b))) > 0.02:
                step = max(0.05, abs(math.log(cur / (a * was[0] + b))) / was[1])
            if abs(err) < 0.16:
                g.note("checked: beam x%.2f (asked x%.2f)" % (factor * cur / goal, factor))
                return True
            m = min(8, max(1, int(round(abs(err) / step))))
            plus = (err > 0) == (a * (more or -1) > 0)
            g.note("beam %.0f nm -> %.0f nm" % (cur, goal))
        else:
            m, plus = 2, factor > 1                           # still fewer than three readings that agree: a short step and another reading
        press(g, up if plus else dn, m, "brightness %s" % ("+" if plus else "-"))
        old = x
        for _ in range(4):
            g.look(0.6)
            x, (dn, up) = _illum(g)
            if x != old:
                break
        if x != old:
            more = 1 if (x > old) == plus else -1
            was = (old, m)
    return err is not None and abs(err) < 0.35


def _valve_button(words):
    c = [w for w in words if re.search(r"open/?close|valve", key(w.text))]
    both = [w for w in c if re.search(r"open/?close", key(w.text))]
    return both[0] if both else (max(c, key=lambda w: w.x0) if c else None)


def open_valves(g):
    """The valve button is a switch: press it only if no beam arrives, then check that it does."""
    begin(g)
    for attempt in range(3):
        g.look(0.6)
        if beam_on_screen(g):
            g.note("checked: the beam reaches the screen")
            return True
        _, words = g.open_panel("beam")
        b = _valve_button(words)
        if b is None:
            raise NotFound("valves: %s" % [w.text for w in words])
        g.click(b.cx, b.cy, "button '%s'" % b.text)
        for _ in range(14):
            g.look(0.6)
            if beam_on_screen(g):
                g.note("checked: the beam reaches the screen")
                return True
    return False


ACQ = ["Acquire", "Save", "Grab"]


def acquire(g):
    begin(g)
    box, words = g.open_panel("camera")
    b = eyes.find([w for w in words if w.cy < box[1] + 80], ACQ, 0.85)
    if b is None:
        raise NotFound("acquire button: %s" % [w.text for w in words])
    before = g.img
    g.click(b.cx, b.cy, "button '%s'" % b.text)
    # 1 s of exposure plus the computation; if the GUI opens a viewer over the image, it has finished (Escape closes it)
    for k in range(14):
        g.look(0.5)
        if k >= 4 and screen_rect(g) is None and not any("closed" in key(w.text) for w in g.read((250, 350, g.img.shape[1], 750), 1.5)):
            break
    g.look(0.6)
    g.note("image acquired")
    g.s.key("Escape")
    g.look(0.5)
    return True


def focus_value(words):
    words = [eyes.Word(re.sub(r"^[OoQ](?=\s*nm$)", "0", w.text), w.x0, w.y0, w.x1, w.y1) for w in words]   # '0 nm' read as 'O nm'
    v = _value(words, r"-?\d[\d.,]*\s*(nm|um|mm)$")
    if v is None:
        return None, None
    m = re.search(r"(-?)\s*(\d[\d.,]*)\s*(nm|um|mm)$", _norm(v.text))
    return v, (-1 if m.group(1) else 1) * float(m.group(2).replace(",", "")) * UNIT_NM[m.group(3)]


def focus_word(g, words):
    """Like focus_value, but if the OCR skips a lone '0', the piece to the left of 'nm' is read again."""
    v, f = focus_value(words)
    if v is None:
        for w in words:
            if key(w.text) in ("nm", "um"):
                for pad in (16, 26, 44):
                    b = (int(w.x0) - pad, int(w.y0) - 5, int(w.x1) + 5, int(w.y1) + 5)
                    v, f = focus_value([eyes.Word(rects._line(g.img, b), w.x0 - 14, w.y0, w.x1, w.y1)])
                    if v is not None:
                        return v, f
    return v, f


def read_focus(g, box):
    for s in (2.0, 3.0):
        f = focus_word(g, g.read(box, s))[1]
        if f is not None:
            return f
    return None


def focus_by(g, delta_nm, tol=45.0):
    """Changes the defocus by 'delta_nm' with the buttons, learning how much each press moves it."""
    box, words = g.open_panel("focus")
    v, start = focus_word(g, words)
    if v is None:
        raise NotFound("defocus: %s" % [w.text for w in words])
    fine = next((w for w in words if key(w.text) == "fine"), None)
    if fine:
        press(g, (fine.x0, fine.y0, fine.x1, fine.y1), 1, "fine steps")
        g.look(0.3)
    dn, up = buttons_for(g, box, v)
    cur, step, target = start, None, start + delta_nm
    for _ in range(14):
        err = target - cur
        if abs(err) < tol or (step and abs(err) <= step / 2 + 1):
            g.note("checked: defocus %.0f nm" % cur)
            return True
        n = 1 if step is None else max(1, int(round(abs(err) / step)))
        press(g, up if err > 0 else dn, n, "defocus %.0f -> %.0f nm" % (cur, target))
        prev = cur
        for _ in range(5):
            g.look(0.4)
            cur = read_focus(g, box)
            cur = prev if cur is None else cur
            if cur != prev:
                break
        if cur == prev:
            continue
        if (cur > prev) != (err > 0):
            dn, up = up, dn
        step = abs(cur - prev) / n
    return False


def maximize_focus(g):
    """Standard focus: the button that sets the objective lens to its reference current; then it is checked in the image."""
    begin(g)
    box, words = g.open_panel("focus")
    b = next((w for w in words if key(w.text) in ("stdfocus", "std", "reset", "eucentricfocus", "eucentric")), None)
    if b is None:
        raise NotFound("standard focus: %s" % [w.text for w in words])
    g.click(b.cx, b.cy, "button '%s'" % b.text)
    for _ in range(6):
        g.look(0.5)
        f = read_focus(g, box)
        if f is not None and abs(f) < 60:
            g.note("checked: defocus %.0f nm" % f)
            return True
    return False


# ------------------------------------------------------------------ stage
XY_PAT = re.compile(r"x\s*(-?[\d.]+)\s*(nm|um|mm)\s*y\s*(-?[\d.]+)\s*(nm|um|mm)")


def read_xy(g, box):
    """Stage position in micrometres."""
    for s in (2.0, 3.0):
        ws = g.read(box, s)
        for r in rows_of(ws):
            m = XY_PAT.search(line(r))
            if m:
                return tuple(float(m.group(i)) * UNIT_NM[m.group(i + 1)] / 1e3 for i in (1, 3))
    return None


def stage_to(g, x, y, tol=0.05):
    """Moves the stage to (x, y) micrometres: with the X / Y fields if there are any; if not, with the arrows."""
    for attempt in range(3):
        box, words = g.open_panel("stage")
        lab = next((r for r in rows_of(words) if re.search(r"x\s*/\s*y", line(r).lower())), None)
        if lab is None:
            return _by_arrows(g, box, x, y, 0.12)
        cy = lab[0].cy
        go = [w for w in words if key(w.text) in ("go", "start") and -10 < w.cy - cy < 46]
        fs = sorted([b for b in _boxes(g, box) if abs(mid(b)[1] - cy) < 8 and b[0] > lab[0].x0 + 60 and 36 <= b[2] - b[0] <= 110
                     and not (go and b[0] - 2 <= go[0].cx <= b[2] + 2)], key=lambda b: b[0])
        if len(fs) < 2 or not go:
            raise NotFound("X / Y fields: %s" % [w.text for w in words])
        for b, v, n in ((fs[0], x, "X"), (fs[1], y, "Y")):
            g.click(*mid(b), "stage field %s" % n)
            g.s.key("ControlOrMeta+a")
            g.s.type("%.3f" % v)
        g.look(0.1)
        g.click(go[0].cx, go[0].cy, "go to %.3f, %.3f um" % (x, y))
        for _ in range(8):
            g.look(0.5)
            p = read_xy(g, box)
            if p and abs(p[0] - x) < tol and abs(p[1] - y) < tol:
                g.note("checked: stage at %.3f, %.3f um" % p)
                return True
    return False


def _by_arrows(g, box, x, y, tol):
    """The step of the arrows is a fraction of the field of view: at high magnification it would take hundreds of clicks.
    So the magnification is lowered, the stage is moved, and the magnification is set back."""
    home = g.__dict__.pop("home_mag", None)                   # an earlier attempt stopped with the magnification lowered
    far = _stage_arrows(g, box, x, y, tol, 60)
    if far is True or far is False:
        return (set_mag(g, home, 0.05) if home else True) and far
    clicks, size = far
    cur = mag_value(g.open_panel("mag")[1])[1]
    if cur is None:
        raise NotFound("magnification, to move the stage")
    cur = g.home_mag = home or cur
    low = cur * max(25.0 / clicks, size / 0.05)
    g.note("stage far away (%d clicks): lower the magnification to move it" % clicks)
    set_mag(g, low, 0.14)
    ok = _stage_arrows(g, g.open_panel("stage")[0], x, y, tol)
    ok = set_mag(g, cur, 0.05) and ok
    g.__dict__.pop("home_mag", None)
    return ok


def _stage_arrows(g, box, x, y, tol, most=None):
    """No fields: each arrow moves in a rotated direction; the effect of two of them is measured and combined."""
    bs = [b for b in _boxes(g, box) if 22 <= b[2] - b[0] <= 40]
    pad = None
    for c in bs:                                              # the central button is the one with another on each side
        cx, cy = mid(c)
        near = lambda dx, dy: next((b for b in bs if abs(mid(b)[0] - cx - dx) < 7 and abs(mid(b)[1] - cy - dy) < 7), None)
        q = [near(32, 0), near(-32, 0), near(0, -28), near(0, 28)]
        if all(q):
            pad = q
            break
    if pad is None:
        raise NotFound("stage arrows")
    right, left, up, down = pad

    def pos(prev=None):
        for _ in range(6):
            g.look(0.35)
            p = read_xy(g, box)
            if p and p != prev:
                return np.array(p)
        return np.array(prev) if prev is not None else None

    p = pos()
    vec = []
    for b in (right, up):
        press(g, b, 4, "test this stage arrow")
        q = pos(tuple(p))
        vec.append((q - p) / 4)
        p = q
    M = np.array(vec).T
    n = abs(np.linalg.solve(M, np.array([x, y]) - p)).max()
    if most and n > most:
        return n, float(np.linalg.norm(vec[0]))
    for _ in range(6):
        d = np.array([x, y]) - p
        if abs(d).max() < tol:
            g.note("checked: stage at %.3f, %.3f um" % tuple(p))
            return True
        n = np.linalg.solve(M, d)
        for k, pos_b, neg_b in ((n[0], right, left), (n[1], up, down)):
            if int(round(abs(k))):
                press(g, pos_b if k > 0 else neg_b, min(80, int(round(abs(k)))), "move the stage")
        p = pos(tuple(p))
    return abs(np.array([x, y]) - p).max() < tol


def store_image(g, folder):
    begin(g)
    box, _ = g.open_panel("stage")
    g.look(0.5)
    p, kv = read_xy(g, box), status(g, ("kv",)).get("kv")
    if p is None or kv is None:
        raise NotFound("stage position or voltage")
    r = screen_rect(g) or (0, 0, g.img.shape[1], g.img.shape[0])
    path = Path(folder) / ("image_HT%gkV_X%.3fum_Y%.3fum.png" % (kv, p[0], p[1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(g.img[r[1]:r[3], r[0]:r[2]]), cv2.COLOR_RGB2BGR))
    g.note("saved %s" % path.name)
    return str(path)


def run_calls(g, calls):
    """The calls in order. The magnification asked is checked again before the image and at the end: on a slow computer
    the microscope can go back to another magnification a few minutes later (seen at 830 kx: it went to 59 kx), and a
    stage move that lowers the magnification then puts back the wrong one."""
    done, mag = [], None
    for c in calls:
        if "acquire" in c and mag:
            retry(g, set_mag, mag, 0.05)
        done.append(retry(g, run_call, c))
        m = re.search(r"magnification\.value\s*=\s*([\d.e+]+)", c)
        if m:
            mag = float(m.group(1))
    if mag:
        retry(g, set_mag, mag, 0.05)
    return done


def run_call(g, c):
    """One call of the vendor's API (AutoScript), done with the mouse."""
    begin(g)
    if "column_valves.open" in c:
        return open_valves(g)
    m = re.search(r"magnification\.value\s*=\s*([\d.e+]+)", c)
    if m:                                                     # the goal is a value, so trying again from where it is is safe
        return set_mag(g, float(m.group(1)), 0.05) or set_mag(g, float(m.group(1)), 0.05)
    m = re.search(r"defocus\s*([+-]?=)\s*(-?[\d.e+-]+)", c)
    if m:
        d = float(m.group(2)) * 1e9
        if m.group(1) == "=":
            d -= focus_word(g, g.open_panel("focus")[1])[1]
        return focus_by(g, -d if m.group(1) == "-=" else d)
    if "relative_move" in c or "absolute_move" in c:
        a = {k: float(v) * 1e6 for k, v in re.findall(r"\b([xy])\s*=\s*(-?[\d.]+(?:e[+-]?\d+)?)", c)}
        goal = g.__dict__.setdefault("goals", {})             # if it has to be repeated, the destination is still the first one
        if c not in goal:
            box, _ = g.open_panel("stage")
            p = read_xy(g, box)
            if p is None:
                raise NotFound("stage position")
            rel = "relative_move" in c
            goal[c] = (a.get("x", 0 if rel else p[0]) + (p[0] if rel else 0), a.get("y", 0 if rel else p[1]) + (p[1] if rel else 0))
        return stage_to(g, *goal[c])
    if "acquire" in c:
        return acquire(g)
    raise NotFound("unknown call: %s" % c)


# ------------------------------------------------------------------ looking for a particle
def spots(g, n=8):
    """Dark round spots (gold particles) in the live image, averaging several screenshots to remove noise."""
    r = screen_rect(g)
    if r is None:
        return []
    m = np.zeros(g.img.shape[:2], np.float32)
    last, k, t0 = None, 0, time.time()
    while k < n and (time.time() - t0 < 12 or k == 0):       # only different screenshots count: on a slow computer they repeat
        a = cv2.cvtColor(np.ascontiguousarray(g.look(0.12)), cv2.COLOR_RGB2GRAY)
        if last is None or not np.array_equal(a[r[1]:r[3], r[0]:r[2]], last):
            last, k = a[r[1]:r[3], r[0]:r[2]], k + 1
            m += a
    a = cv2.GaussianBlur(m[r[1]:r[3], r[0]:r[2]] / k, (0, 0), 1.0 if k > 4 else 3.5)
    back = cv2.medianBlur(np.clip(a, 0, 255).astype(np.uint8), 41).astype(np.float32)
    lit = cv2.erode((back > 60).astype(np.uint8), np.ones((31, 31), np.uint8))
    h, w = a.shape
    lit[:105], lit[h - 110:] = 0, 0                           # labels at the top and scale bar at the bottom
    lit[h // 2 - 16:h // 2 + 17, h // 2 - 16:h // 2 + 17] = 0   # cross in the centre (the picture is square even if it is cut)
    if lit.sum() < 2000:
        return []
    d = back - a
    noise = float(np.median(abs(d[lit > 0]))) * 1.48
    _, _, st, cen = cv2.connectedComponentsWithStats(((d > np.maximum(6 * noise, 0.10 * back)) & (lit > 0)).astype(np.uint8))
    out = [(r[0] + c[0], r[1] + c[1], s[4]) for s, c in zip(st[1:], cen[1:])
           if 8 <= s[4] <= 3000 and 0.5 < s[2] / s[3] < 2 and s[4] > 0.45 * s[2] * s[3]]
    return sorted(out, key=lambda o: -o[2])


def find_feature(g):
    """At about 92,000x the gold particles look like black dots; if there is none, move the stage and look again."""
    begin(g)
    if not beam_on_screen(g):
        open_valves(g)
    cur = mag_value(g.open_panel("mag")[1])[1]
    if cur and not 6e4 < cur < 1.6e5:
        set_mag(g, 92000, 0.13)
    for attempt in range(5):
        g.look(1.0)
        ps = spots(g)
        if ps:
            g.note("checked: %d particles in view (the largest is marked)" % len(ps), ps[0][0], ps[0][1])
            return True
        box, _ = g.open_panel("stage")
        p = read_xy(g, box)
        if p is None:
            raise NotFound("stage position")
        stage_to(g, p[0] + 0.4, p[1] + 0.2, 0.15)
    return False
