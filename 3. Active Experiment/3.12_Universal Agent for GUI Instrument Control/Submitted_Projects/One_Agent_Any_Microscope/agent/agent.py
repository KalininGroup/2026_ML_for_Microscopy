"""One Agent, Any Microscope: operates microscope software from screenshots, mouse and keyboard only.

Every action is closed loop: look, act, look again. No page access, no instrument API.
Entry points have the names the MLM3 challenge 3.12 bench expects.
"""
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eyes import Item, boxes, iou, norm, read_text, _inter  # noqa: E402

# What the makers call the same panel (menu entries and panel titles)
PANELS = {
    "TEM": {"mag": ["MAG / CAM L", "Magnification"], "focus": ["OBJ FOCUS", "Focus"],
            "illum": ["BRIGHTNESS / SPOT SIZE", "Brightness / Spot", "Illumination", "Intensity / Spot size", "Probe"],
            "beam": ["Specimen / Beam", "Beam / Column valve", "Gun / Beam", "Beam Settings", "Column"],
            "stage": ["Stage", "Stage operation", "Goniometer", "Stage2"], "camera": ["Camera View", "Camera", "Camera Control"]},
    "SEM": {"mag": ["MAG", "Magnification", "Scanning: Mag", "View Field"],
            "focus": ["FOCUS / STIG", "Focus / Stigma", "Focus / Stigmation", "WD & Focus", "Focus / Stigmator"],
            "stage": ["Stage Navigator", "Stage", "Stage Control"], "gun": ["HT / Gun", "HV / Emission", "Gun", "Electron Beam", "Column"],
            "scan": ["SCAN", "Scan", "Scanning"], "auto": ["Auto", "Auto Functions"]},
}


class View:
    """One look at the screen."""

    def __init__(self, screen, region=None):
        self.img = screen.screenshot()
        self.region = region
        self.text = read_text(self.img, region)
        self._boxes = None

    @property
    def boxes(self):
        if self._boxes is None:
            self._boxes = boxes(self.img, self.region)
        return self._boxes

    def find(self, *names, region=None):
        keys = [norm(n) for n in names]
        return [i for i in self.text if i.key in keys and (region is None or inside(i, region))]

    def match(self, rx, region=None):
        return [(i, m) for i in self.text if (region is None or inside(i, region)) for m in [re.search(rx, i.text)] if m]

    def row(self, y, x0, x1, tol=9):
        """Controls on one line, left to right."""
        return sorted([b for b in self.boxes if abs((b[1] + b[3]) / 2 - y) < tol and b[0] >= x0 - 2 and b[2] <= x1 + 2], key=lambda b: b[0])

    def text_in(self, b):
        return " ".join(i.text for i in self.text if b[0] - 2 <= i.cx <= b[2] + 2 and b[1] - 2 <= i.cy <= b[3] + 2)


def inside(i, r):
    return r[0] <= i.cx <= r[2] and r[1] <= i.cy <= r[3]


def title_bar(img):
    """The window's title bar: a light grey band about 28 px high across most of the screen, with or without its text
    in sight. Returns [x0, y0, x1, y1] of its visible part, or None."""
    a = img.astype(int)
    grey = (np.ptp(a, axis=2) < 5) & (a[:, :, 0] > 192) & (a[:, :, 0] < 240)
    cand = np.nonzero((grey[:-28].mean(axis=1) > 0.6) & (grey[26:-2].mean(axis=1) > 0.6))[0]
    for y in cand:                                       # shaded from light at the top to darker at the bottom
        xs = np.nonzero(grey[y + 2])[0]
        prof = np.median(a[y:y + 28, xs, 0], axis=1)
        if 20 <= prof[1] - prof[26] <= 45 and np.all(np.diff(prof[:27]) <= 1) and np.ptp(np.diff(prof[:27])) <= 3:
            if y and prof[0] - np.median(a[y - 1, xs, 0]) < 8:
                continue                                 # one line too low
            return [float(xs.min()), float(y), float(xs.max() + 1), float(y + 28)]
    return None


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


class Hands:
    def __init__(self, screen, info):
        self.s, self.info, self.tem = screen, info, info["instrument"] == "TEM"
        self.log = []

    def look(self, region=None):
        return View(self.s, region)

    def click(self, b, wait=0.4):
        x, y = (b.cx, b.cy) if isinstance(b, Item) else centre(b)
        self.s.click(x, y)
        self.s.wait(wait)

    # ------------------------------------------------------------------ window and panels
    def maximise(self):
        """The window is larger than the screen: maximise it by a double click on its title bar, unless it is."""
        for _ in range(4):
            b = title_bar(self.s.screenshot())
            if b is None:
                self.s.wait(1.0); continue
            if b[1] < 2 and b[0] < 2 and b[2] >= 1599 and self.maxed():
                self.s.scroll(800, 986, dy=-4000)        # the page itself back to its top (not over the image: that zooms)
                self.s.wait(0.2)
                return self.look((0, 0, 1600, 140))
            self.s.double_click((b[0] + b[2]) / 2, b[1] + 12)
            self.s.wait(1.2)
        return self.look()

    def maxed(self):
        """Maximised, the bar's three round buttons are at the right edge of the screen."""
        d = dots(self.s.screenshot(), [0, 0, 1600, 28])
        return len(d) == 3 and d[-1][2] > 1575

    def menu(self, name):
        """An entry of the menu bar; small coloured text is read again larger if it was not recognised."""
        for scale in (2.0, 3.0, 4.0, 2.5):
            img = self.s.screenshot()
            for im in (img, 255 - img):
                for i in read_text(im, (0, 28, 800, 56), scale):
                    if i.key == norm(name):
                        return i
                    k = i.key.find(norm(name))           # neighbours read as one word: take its share of the width
                    if k >= 0:
                        w = i.w / len(i.key)
                        return Item(name, i.x0 + k * w, i.y0, i.x0 + (k + len(name)) * w, i.y1)
        return None

    def window_menu(self, word):
        """A command of the Window menu (close / arrange the floating panels). False if this maker has none."""
        self.s.key("Escape")
        b = self.menu("Window")
        if not b:
            return False
        self.click(b, 0.5)
        m = [i for i in self.look((0, 50, 1100, 900)).text if word in i.key and "float" in i.key and abs(i.x0 - b.x0) < 60]
        if m:
            self.click(m[0], 0.6)
        else:
            self.click(b, 0.3)                           # the menu closed again
        return bool(m)

    def close_floating(self):
        return self.window_menu("close")

    def fetch_floating(self, group):
        """Floating panels can cover each other, or lie off the edge after the window was maximised: close them all,
        open the one that is needed and have the window arrange it at the side."""
        self.close_floating()
        v = self.open_panel(group)
        if self.window_menu("arrange"):
            v = self.look()
        return v

    def open_panel(self, group):
        """View menu > the panel, by any maker's name for it. Docked panels scroll into sight, others float."""
        self.s.key("Escape")
        v = self.maximise()
        view = self.menu("View")
        if not view:
            raise RuntimeError("no View menu")
        self.click(view, 0.5)
        m = self.look((0, 50, 700, 700))
        names = [norm(n) for n in PANELS[self.info["instrument"]][group]]
        hit = [i for i in m.text if i.key in names or i.key in [n + "panel" for n in names]]
        x = view.x0
        hit = [i for i in hit if abs(i.x0 - x) < 60]
        if not hit:
            self.s.key("Escape"); self.click(view, 0.3)
            raise RuntimeError("no menu entry for %s: %s" % (group, [i.text for i in m.text if abs(i.x0 - x) < 60]))
        self.click(hit[0], 1.2)
        return self.look()

    def column(self, v):
        """The side the docked panels are on: the one with more controls."""
        left = sum(b[2] < 302 and b[1] > 54 for b in v.boxes)
        right = sum(b[0] > 1300 and b[1] > 54 for b in v.boxes)
        return (8, 292) if left > right else (1308, 1592)

    def pop_out(self, v, group):
        """The small arrow at the right of a panel's title makes it a floating window."""
        x0, x1 = self.column(v)
        names = [norm(n) for n in PANELS[self.info["instrument"]][group]]
        t = [i for i in v.text if i.key in names and x0 <= i.x0 < x0 + 60 and i.cy > 58]
        if not t:
            return False
        self.s.click(x1 - 12, t[-1].cy - 2)
        self.s.wait(0.8)
        return True

    def find_control(self, group, finder):
        """Use the control if it is in sight, otherwise open its panel; scroll or pop the panel out if it is covered."""
        self.maximise()
        v = self.look()
        c = finder(v)
        if c:
            return v, c
        if self.info.get("level", 1) >= 2:
            v = self.fetch_floating(group)
            c = finder(v)
            if c:
                return v, c
        v = self.open_panel(group)
        c = finder(v)
        if not c:
            x = sum(self.column(v)) / 2
            for dy in (240, -480):
                self.s.scroll(x, 600, dy=dy)
                self.s.wait(0.4)
                self.s.scroll(800, 986, dy=-4000)
                self.s.wait(0.2)
                v = self.look()
                c = finder(v)
                if c:
                    return v, c
            v = self.open_panel(group)
            if self.pop_out(v, group):
                v = self.look()
                c = finder(v)
        if not c:
            raise RuntimeError("no control for " + group)
        return v, c

    # ------------------------------------------------------------------ read-outs
    def overlay(self, scale=2.0):
        """The lines on the live image and the status lines: magnification, high tension, beam size, working distance."""
        img = self.s.screenshot()
        t = " ".join(i.text for i in read_text(img, (0, 100, 1600, 200), scale))
        N = r"(?<![\d.])(\d+(?:[.,]\d+)*)"               # a number, not the tail of a misread one
        out = {}
        num = lambda q: float(q) if re.fullmatch(r"\d+(\.\d+)?", q) else None
        if self.tem:
            m = re.search(r"(?:SA|LM|Mi|M[hH])\W*?" + N + r"\s*([kM]?)\s*[×xX]", t)
            if m and num(m[1]):
                out["mag"] = num(m[1]) * {"": 1, "k": 1e3, "M": 1e6}[m[2]]
            m = re.search(N + r"\s*(nm|um|µm|μm|mm)\s*beam", t)
            if m and num(m[1]):
                out["beam"] = num(m[1]) * {"nm": 1, "mm": 1e6}.get(m[2], 1e3)
        else:                                            # shown in several places: believe what most of them say
            t = " ".join(i.text for i in read_text(img, None, scale)) + " " + t
            got = [float(re.sub(r"[.,]", "", q)) for q in re.findall(r"Mag\s*=?\s*(\d[\d.,]*)\s*[×xX]", t)]
            if got:
                out["mag"] = max(got, key=lambda q: (got.count(q), -got.index(q)))
            wds = [num(q) for q in re.findall(r"WD\s*=?\s*" + N + r"\s*mm", t)]
            wds = [q for q in wds if q and 0.5 < q < 60]
            if wds:
                out["wd"] = max(wds, key=lambda q: sum(abs(q - z) < 0.002 for z in wds))
        kv = [num(q) for q in re.findall(N + r"\s*kV", t)]
        kv = [q for q in kv if q and 0.1 <= q <= 400]
        if kv:
            out["kv"] = max(kv, key=kv.count)
        return out

    def read(self, key):
        """One read-out; read again at another size if it was not clear."""
        for scale in (2.0, 3.0, 2.5, 4.0):
            q = self.overlay(scale).get(key)
            if q is not None:
                return q
            self.s.wait(0.3)
        return None

    def read_twice(self, key):
        """A read-out that a whole step depends on: believed once two readings at different sizes agree."""
        got = []
        for scale in (2.0, 3.0, 2.5, 4.0):
            q = self.overlay(scale).get(key)
            if q is None:
                continue
            if any(abs(q - z) <= 0.01 * abs(z) for z in got):
                return q
            got.append(q)
        return got[0] if got else None

    # ------------------------------------------------------------------ text fields
    def fill(self, b, value):
        self.click(b, 0.1)
        self.s.double_click(*centre(b))
        self.s.key("ControlOrMeta+a")
        self.s.type(value)
        self.s.wait(0.1)


# ---------------------------------------------------------------------------------------------- finders
def step_pair(v, x0, x1, y, names=()):
    """The two step buttons of a setting: captioned (- Mag / + Mag) or plain arrows on the line at height y."""
    if names:
        caps = [i for i in v.text if any(n in i.key for n in names) and re.search(r"^[-+]|[<>+-]$", i.key) and abs(i.cy - y) < 40 and x0 <= i.cx <= x1]
        if len(caps) >= 2:
            return [i.bbox for i in sorted(caps, key=lambda i: i.x0)[:2]]
    r = [b for b in v.row(y, x0, x1) if b[2] - b[0] < 140 and not re.search(r"\d|[a-z]{2}", norm(v.text_in(b)))]
    return [r[0], r[-1]] if len(r) == 2 else ([r[-2], r[-1]] if len(r) > 2 else None)


def column(x):
    """A panel is about 290 px wide; the part of the screen that belongs to the panel a label sits in."""
    return x - 290, x + 290


def tem_mag(v):
    for mi in v.find("Mi"):
        mh = [i for i in v.find("SA") if abs(i.cy - mi.cy) < 30 and abs(i.cx - mi.cx) < 160]
        if not mh:
            continue
        x0, x1 = mi.cx - 190, mi.cx + 210
        for dy in range(14, 75, 4):
            p = step_pair(v, x0, x1, mi.cy - dy, ("mag",))
            if p:
                return p
    return None


def tem_focus(v):
    for f in v.find("Fine"):
        c = [i for i in v.find("Coarse") if abs(i.cy - f.cy) < 8 and 0 < i.cx - f.cx < 200]
        std = [i for i in v.text if i.key in ("std", "stdfocus", "reset", "eucentricfocus", "eucentric") and abs(i.cy - f.cy) < 40 and abs(i.cx - f.cx) < 230]
        if not c or not std:
            continue
        x0, x1 = min(f.x0, std[0].x0) - 130, c[0].x1 + 120
        for dy in range(14, 80, 4):
            p = step_pair(v, x0, x1, f.cy - dy, ("focus",))
            if p and not any(b[0] <= std[0].cx <= b[2] and b[1] <= std[0].cy <= b[3] for b in p):
                return dict(pair=p, std=std[0], coarse=c[0], fine=f, span=(x0, x1))
    return None


def tem_std(v):
    """The button for the standard (eucentric) focus."""
    for i in v.text:
        if i.key in ("stdfocus", "eucentricfocus", "eucentric", "std"):
            if i.cy < 958:                               # not the key in the bottom bar: the panel shows the value too
                return i
        if i.key == "reset" and [j for j in v.text if "focus" in j.key and abs(j.cy - i.cy) < 12 and j is not i]:
            return i
    return None


def tem_beam(v):
    for i in v.text:
        if i.key.rstrip("=") not in ("brightness", "illumination", "intensity", "c2(beamsize)"):
            continue
        if not [j for j in v.text if j.key.startswith("spot") and abs(j.cy - i.cy) < 60 and abs(j.x0 - i.x0) < 60]:
            continue                                     # the detectors have a Brightness too; the beam's is next to Spot
        x0, x1 = i.x0 - 12, i.x0 + 290
        p = step_pair(v, i.x1, x1, i.cy) or step_pair(v, x0, x1, i.cy + 20, ("illum", "int"))
        if p:
            return p
    return None


def tem_valve(v):
    for i in v.text:
        if re.fullmatch(r"beamvalve|open/close|columnvalves?|col\.?valves?(closed|open)", i.key) and any(
                b[0] <= i.cx <= b[2] and b[1] <= i.cy <= b[3] for b in v.boxes):
            return i
    return None


def tem_acquire(v):
    for i in v.find("Acquire", "Save", "Photo"):
        mates = [j for j in v.text if abs(j.cy - i.cy) < 8 and 0 < abs(j.cx - i.cx) < 260]
        near = [j for j in v.text if abs(j.cy - i.cy) < 34 and abs(j.cx - i.cx) < 260 and j is not i]
        if any("fft" in j.key for j in near) and mates:
            return i
    return None


def field(v, hints, label):
    """A text field with its Set / OK button, by its hint text or, once it is filled in, by the label of its line."""
    for go in v.find("Set", "OK"):
        r = [b for b in v.row(go.cy, go.cx - 190, go.x0) if 50 <= b[2] - b[0] <= 110]
        if not r:
            continue
        b = r[-1]
        if v.text_in(b) and norm(v.text_in(b)) in [norm(q) for q in hints]:
            return b, go
        lab = [i for i in v.text if abs(i.cy - go.cy) < 10 and i.x1 < b[0] + 4 and b[0] - i.x0 < 140]
        if lab and re.search(label, lab[0].key) and re.fullmatch(r"[\d.,]*", norm(v.text_in(b))):
            if lab[0].key != "set" or [i for i in v.text if i.key == "mag" and 0 < go.cy - i.cy < 100 and abs(i.x0 - lab[0].x0) < 30]:
                return b, go
    return None


SEM_MAG = (("Mag",), r"^(set)?mag$|^set$")
SEM_WD = (("mm", "WD mm"), r"^wd")


def stage_fields(v):
    """The X and Y fields of the stage and the button that sends it there."""
    for lab in v.text:
        if not re.match(r"x[/il|1]?y", lab.key):
            continue
        r = [b for b in v.row(lab.cy, lab.x1 - 6, lab.x0 + 300) if 40 <= b[2] - b[0] <= 110]
        if len(r) < 2:
            continue
        bx, by = r[0], r[1]
        go = [j for j in v.find("Go", "Go To", "Start", "Move", "To") if -12 < j.cy - lab.cy < 60 and -20 < j.cx - lab.x0 < 310]
        return dict(x=bx, y=by, go=go[0] if go else None)
    return None


def stage_pad(v):
    """Four arrows around a centre button, below the stage position read-out."""
    for i, m in v.match(r"x\s*-?[\d.]+\s*(nm|[uµμ]m)\s*y"):
        for c in v.boxes:
            cx, cy = centre(c)
            if not (0 < cy - i.cy < 150 and abs(cx - i.cx) < 180):
                continue
            def at(dx, dy):
                q = [b for b in v.boxes if abs(centre(b)[0] - cx - dx) < 8 and abs(centre(b)[1] - cy - dy) < 8 and b[2] - b[0] < 44]
                return q[0] if q else None
            p = dict(l=at(-32, 0), r=at(32, 0), u=at(0, -28), d=at(0, 28))
            if all(p.values()):
                return p
    return None


# ---------------------------------------------------------------------------------------------- closed loops
def settled(h, read):
    """A read-out that says the same twice in a row (the screen follows the instrument with a delay)."""
    last = read()
    for _ in range(6):
        h.s.wait(0.5)
        cur = read()
        if cur is not None and cur == last:
            return cur
        last = cur
    if last is None:
        raise RuntimeError("cannot read the value")
    return last


def drive(h, pair, read, target, tol, limit=40, log=True):
    """Press a step button, see what the read-out did, and go on until it rests at the target. Learns which of the two
    buttons goes up and how far one press goes; keeps the nearest value it can reach."""
    f = math.log if log else (lambda q: q)
    cur = settled(h, read)
    up, step = None, None
    for n in range(limit):
        d = f(target) - f(cur)
        if abs(d) <= tol or (step and abs(d) < step / 2):
            return cur
        if up is None:
            for i in (1, 0, 1, 0):
                h.click(pair[i], 0.3)
                new = settled(h, read)
                if f(new) != f(cur):
                    up, step = (i if f(new) > f(cur) else 1 - i), abs(f(new) - f(cur))
                    break
            else:
                raise RuntimeError("the buttons do not change the value")
            cur = new
            continue
        k = max(1, min(25, int(abs(d) / step + 0.3)))
        for _ in range(k):
            h.click(pair[up] if d > 0 else pair[1 - up], 0.15)
        new = settled(h, read)
        if abs(f(new) - f(cur)) > 0:
            step = abs(f(new) - f(cur)) / k
        cur = new
    return cur


def stage_read(h, v=None):
    v = v or h.look()
    if h.tem:
        for i, m in v.match(r"x\s*(-?[\d.]+)\s*(nm|[uµμ]m)\s*y\s*(-?[\d.]+)\s*(nm|[uµμ]m)"):
            k = lambda u: 1e-3 if u == "nm" else 1.0
            return float(m[1]) * k(m[2]), float(m[3]) * k(m[4])
    else:
        for i, m in v.match(r"(-?\d+\.\d{3})\s*,\s*(-?\d+\.\d{3})\s*mm"):
            return float(m[1]) * 1e3, float(m[2]) * 1e3
    return None


# ---------------------------------------------------------------------------------------------- the challenge's functions
def open_gun_valve(screen, info):
    h = Hands(screen, info)
    screen.key("Escape")
    if h.tem:
        for _ in range(3):
            screen.wait(1.5)
            v, b = h.find_control("beam", tem_valve)
            closed = [i for i in v.text if i.key.endswith("closed") and not inside(i, (b.x0 - 5, b.y0 - 5, b.x1 + 5, b.y1 + 5))]
            if not closed:
                return
            h.click(b, 1.0)
        return

    def finder(v):
        for i in v.find("Valve Open", "Gun Valve Open"):
            return i
        for i in v.find("Open"):
            if [j for j in v.find("Close") if abs(j.cy - i.cy) < 8 and 0 < j.cx - i.cx < 200]:
                return i
    v, b = h.find_control("gun", finder)
    h.click(b, 1.5)


def acquire_image(screen, info):
    h = Hands(screen, info)
    screen.key("Escape")
    if h.tem:
        v, b = h.find_control("camera", tem_acquire)
    else:
        v, b = h.find_control("scan", lambda v: next(iter(v.find("Photo", "Capture", "Grab", "Acquire", "Store")), None))
    h.click(b, 8.0)
    screen.key("Escape")


def change_magnification(screen, info, factor):
    h = Hands(screen, info)
    screen.key("Escape")
    h.maximise()
    m0 = h.read_twice("mag")
    _mag_to(h, m0 * factor, 0.12)


def _mag_to(h, target, tol):
    if h.tem:
        v, p = h.find_control("mag", tem_mag)
        return drive(h, p, lambda: h.read("mag"), target, tol)
    v, (b, go) = h.find_control("mag", lambda v: field(v, *SEM_MAG))
    h.fill(b, "%d" % round(target))
    h.click(go, 1.0)


def change_beam_diameter(screen, info, factor):
    h = Hands(screen, info)
    screen.key("Escape")
    v, p = h.find_control("illum", tem_beam)
    b0 = h.read("beam")
    drive(h, p, lambda: h.read("beam"), b0 * factor, 0.14)


def maximize_focus(screen, info):
    h = Hands(screen, info)
    screen.key("Escape")
    if h.tem:
        v, b = h.find_control("focus", tem_std)
        h.click(b, 1.5)
        return
    _sem_focus(h)


def sharpness(img, area):
    x0, y0, x1, y1 = [int(q) for q in area]
    g = cv2.cvtColor(img[y0 + 60:y1 - 70, x0 + 20:x1 - 20], cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    return float(np.mean(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2))


def _sem_focus(h, zoom=60000, span=0.12, n=9):
    """As an operator does it: zoom in, step the working distance through focus, return to the sharpest value."""
    h.maximise()
    if h.info["level"] == 1:
        h.close_floating()
    m0, wd0 = h.read("mag"), h.read("wd")
    area = live_image(h.look())
    _mag_to(h, zoom, 0.05)
    h.s.wait(2)
    v, (b, go) = h.find_control("focus", lambda v: field(v, *SEM_WD))
    centre_wd, best, trace = wd0, wd0, []
    for width in (span, span / 2.5):
        wds = np.linspace(centre_wd - width, centre_wd + width, n)
        q = []
        for wd in wds:
            h.fill(b, "%.4f" % wd)
            h.click(go, 3.2)
            q.append(np.mean([sharpness(h.s.screenshot(), area) for _ in range(1)]))
        q = np.array(q); trace += list(zip(wds, q))
        k = int(np.clip(np.argmax(q), 1, n - 2))
        lo, hi = max(0, k - 2), min(n, k + 3)
        a2, a1, _ = np.polyfit(wds[lo:hi] - wds[k], q[lo:hi], 2)
        best = wds[k] + (float(np.clip(-a1 / (2 * a2), -width / 4, width / 4)) if a2 < 0 else 0.0)
        centre_wd = best
    h.log.append(trace)
    h.fill(b, "%.4f" % best)
    h.click(go, 1.0)
    _mag_to(h, m0, 0.05)
    return trace


def live_image(v):
    """The SEM's live image: the large textured area beside the panels."""
    g = cv2.cvtColor(v.img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tex = cv2.blur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (25, 25)) > 12
    left = sum(b[2] < 302 and b[1] > 54 for b in v.boxes)
    right = sum(b[0] > 1300 and b[1] > 54 for b in v.boxes)
    if title_bar(v.img) and title_bar(v.img)[1] < 2:     # maximised: leave out the column of panels
        if right > left:
            tex[:, 1300:] = False
        else:
            tex[:, :302] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(tex.astype(np.uint8))
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, hh = st[k][:4]
    return (x, y, x + w, y + hh) if w > 300 and hh > 200 else None


def balls(v, area):
    """Solid bright discs, largest first: (x, y, radius) in screen pixels. The radius is that of the largest circle that
    fits inside the bright region, so touching particles count one by one and specks on the background do not add up."""
    x0, y0, x1, y1 = [int(q) for q in area]
    g = cv2.GaussianBlur(cv2.cvtColor(v.img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY), (0, 0), 2.5).astype(np.float32)
    bg = np.percentile(g, 30)
    m = (g > bg + 0.28 * (np.percentile(g, 99.5) - bg)).astype(np.uint8)
    m[:70] = 0; m[-60:] = 0                              # the text and the scale bar on the image
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:                                         # zoomed in, only the rim of a particle is bright: fill round outlines
        (_, _), rr = cv2.minEnclosingCircle(c)
        if rr > 20 and cv2.contourArea(c) > 0.6 * math.pi * rr * rr:
            cv2.drawContours(m, [c], -1, 1, -1)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    out = []
    for _ in range(12):
        _, r, _, (x, y) = cv2.minMaxLoc(d)
        if r < 7:
            break
        if r + 4 < x < x1 - x0 - r - 4:
            out.append((x + x0, y + y0, r))
        cv2.circle(d, (x, y), int(1.6 * r) + 2, 0, -1)
    return out


def find_feature(screen, info):
    """SEM: centre the largest particle in sight and zoom in on it. TEM: search until the beam sits on a particle."""
    h = Hands(screen, info)
    screen.key("Escape")
    h.maximise()
    if h.tem:
        for k in range(8):
            v = h.look((0, 900, 1600, 960))
            t = " ".join(i.key for i in v.text)
            if "undercentreparticle" in t:
                return
            if k == 0 and "nospecimen" in t:
                open_gun_valve(screen, info)
                continue
            x, y = stage_read(h, h.open_panel("stage"))
            _stage_to(h, x + (0.2 + 0.1 * k) * (-1) ** k, y + (0.1 * k) * (-1) ** (k // 2))
            screen.wait(1.5)
        return
    if info["level"] == 1:
        h.close_floating()                               # nothing over the image
    for _ in range(3):
        screen.wait(1.5)
        v = h.look()
        a = live_image(v)
        b = balls(v, a) if a else []
        if b:
            break
        _mag_to(h, (h.read("mag") or 5000) / 2, 0.1)
    else:
        raise RuntimeError("no particle in sight")
    W = a[2] - a[0]
    for k in range(6):                                   # in stages: centre the best one, zoom up to 2.5 x, look again
        mid = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
        good = [q for q in b if q[2] > 0.08 * W]
        if good:
            break
        if not b:
            _mag_to(h, h.read("mag") / 2, 0.1)           # lost it: step back out
        else:                                            # large, but not far from the middle once zoomed in
            x, y, r = max(b[:6], key=lambda q: q[2] * (1 if k == 0 else math.exp(-math.hypot(q[0] - mid[0], q[1] - mid[1]) / (0.4 * W))))
            screen.double_click(x, y)                    # the page: double-click centres the point
            screen.wait(2.5)
            _mag_to(h, h.read("mag") * float(np.clip(0.13 * W / r, 1.1, 2.5)), 0.1)
        if info["level"] == 1:
            h.close_floating()
        screen.wait(2.5)
        v = h.look()
        a = live_image(v) or a
        b = balls(v, a)
    _stage_to(h, *settled(h, lambda: stage_read(h)))     # rest at a position the display can show exactly
    if info["level"] == 1:
        h.close_floating()
    if not [q for q in b if q[2] > 0.06 * W]:
        raise RuntimeError("no particle confirmed")


def store_image(screen, info, folder):
    h = Hands(screen, info)
    screen.key("Escape")
    h.maximise()
    kv = h.read("kv")
    v = h.look()
    xy = stage_read(h, v)
    if xy is None:
        xy = stage_read(h, h.open_panel("stage"))
    x, y = xy
    p = Path(folder) / ("image_HT%gkV_X%.3fum_Y%.3fum.png" % (kv, x, y))
    Image.fromarray(screen.screenshot()).save(p)
    return str(p)


def _stage_to(h, x, y):
    v, f = h.find_control("stage", lambda v: stage_fields(v) or (h.tem and stage_pad(v)))
    if "go" not in f:
        return _stage_by_arrows(h, f, x, y)
    k = 1.0 if h.tem else 1e-3
    h.fill(f["x"], "%.5f" % (x * k))
    h.fill(f["y"], "%.5f" % (y * k))
    if f["go"]:
        h.click(f["go"], 2.0)
    else:
        h.s.key("Enter"); h.s.wait(2.0)


def _stage_by_arrows(h, f, x, y, tol=0.06):
    """Arrows only. Which way an arrow moves the stage depends on the instrument, and how far on the magnification: press
    two of them once, see where the stage went, and work out the presses from that. Far away: zoom out, move, zoom back."""
    rd = lambda: settled(h, lambda: stage_read(h))
    m0 = h.read("mag")

    def learn():
        p = rd()
        h.click(f["r"], 0.6); q = rd()
        h.click(f["u"], 0.6); w = rd()
        return np.array([[q[0] - p[0], w[0] - q[0]], [q[1] - p[1], w[1] - q[1]]]), w
    M, p = learn()
    far = lambda: np.abs(np.linalg.solve(M, [x - p[0], y - p[1]])).max() if abs(np.linalg.det(M)) > 1e-12 else 1e9
    moved = False
    for _ in range(3):
        if far() <= 60:
            break
        _mag_to(h, h.read("mag") / min(12.0, max(2.0, far() / 40)), 0.3)
        moved = True
        v, f = h.find_control("stage", stage_pad)
        M, p = learn()
    for _ in range(6):
        if max(abs(x - p[0]), abs(y - p[1])) <= tol or abs(np.linalg.det(M)) < 1e-12:
            break
        n = np.linalg.solve(M, [x - p[0], y - p[1]])
        for k, plus, minus in ((n[0], "r", "l"), (n[1], "u", "d")):
            for _ in range(min(80, int(round(abs(k))))):
                h.click(f[plus if k > 0 else minus], 0.08)
        q = rd()
        if q == p:
            break
        p = q
    if moved:
        _mag_to(h, m0, 0.04)


def _tem_focus_by(h, delta_nm):
    v, f = h.find_control("focus", tem_focus)
    x0, x1 = f["span"]
    top = f["fine"].cy - 85

    def read():
        w = h.look((x0, top, x1, f["fine"].cy + 30))
        for i, m in w.match(r"(-?\+?[\d.,]+)\s*(nm|[uµμ]m)"):
            return float(m[1].replace(",", "").replace("+", "")) * (1 if m[2] == "nm" else 1e3)
    h.click(f["fine"], 0.4)
    drive(h, f["pair"], read, read() + delta_nm, 20, log=False, limit=40)


def run_api_sequence(screen, info, calls):
    h = Hands(screen, info)
    screen.key("Escape")
    for c in calls:
        if "column_valves.open" in c or "CHAMBER_VALVE" in c:
            open_gun_valve(screen, info)
        elif "magnification.value" in c:
            _mag_to(h, float(c.split("=")[1]), 0.04)
        elif "AP_MAG" in c:
            _mag_to(h, float(re.findall(r'"([\d.]+)"', c)[0]), 0.02)
        elif "defocus +=" in c:
            _tem_focus_by(h, float(c.split("+=")[1]) * 1e9)
        elif "AP_WD" in c:
            v, (b, go) = h.find_control("focus", lambda v: field(v, *SEM_WD))
            h.fill(b, "%.4f" % (float(c.split(",")[1].strip(" )")) * 1e3)); h.click(go, 1.0)
        elif "relative_move" in c:
            dx, dy = (float(q) * 1e6 for q in re.findall(r"=(-?[\d.]+(?:e-?\d+)?)", c))
            h.open_panel("stage")
            x, y = stage_read(h)
            _stage_to(h, x + dx, y + dy)
        elif "MoveStage" in c:
            x, y = [float(q) * 1e6 for q in re.findall(r"-?\d+\.\d+", c)[:2]]
            _stage_to(h, x, y)
        elif "acquire_camera_image" in c or "Grab" in c:
            acquire_image(screen, info)


def parse_gui(screen, info):
    """Every control in sight: rectangles from edges, names from text recognition."""
    v = View(screen)
    W, H = screen.size
    out = []
    bar = title_bar(v.img)
    top = 0
    if bar:
        x0, y0, x1, _ = bar
        name = [i.text for i in v.text if abs(i.cy - y0 - 14) < 9 and i.x0 < x0 + 300]
        out.append(dict(bbox=bar, type="title_bar", label=name[0] if name else info["instrument"] + " twin"))
        out += [dict(bbox=d, type="button", label="") for d in dots(v.img, bar)]
        top = y0 + 28
        menu = sorted([i for i in v.text if abs(i.cy - (top + 13)) < 7 and i.x0 < x0 + 800], key=lambda i: i.x0)
        edges = [max(x0, menu[0].x0 - 10)] + [(p.x1 + q.x0) / 2 for p, q in zip(menu, menu[1:])] + [menu[-1].x1 + 9] if menu else []
        for i, a, c in zip(menu, edges, edges[1:]):
            out.append(dict(bbox=[a, top, c, top + 25], type="menu_item", label=i.text))
    flaps = []
    cut = [b for b in v.boxes if b[1] > top + 24 and b[2] - b[0] > 60]
    left = max([b[2] for b in cut if b[0] <= 1], default=0)
    left = left if sum(b[0] <= 1 and b[2] > left - 3 for b in cut) >= 2 else 0
    right = min([b[0] for b in cut if b[2] >= W - 1.5], default=0)
    right = right if sum(b[2] >= W - 1.5 and b[0] < right + 3 for b in cut) >= 2 else 0
    for b in v.boxes:
        if b[1] < top + 24:
            continue
        t = v.text_in(b)
        k = norm(t)
        w = b[2] - b[0]
        if w > 275:                                      # a panel's title line: its only control is the pop-out arrow
            if b[3] - b[1] < 26 and k:
                flaps.append([b[2] - 21, centre(b)[1] - 7, b[2] - 3, centre(b)[1] + 6])
            continue
        if k and 12 < b[3] - b[1] < 28 and w > 60:       # a title line cut by the edge of the screen: it reaches the panel's far side
            if b[0] <= 1 and left and b[2] > left - 3:
                flaps.append([b[2] - 21, centre(b)[1] - 7, b[2] - 3, centre(b)[1] + 6]); continue
            if b[2] >= W - 1.5 and right and b[0] < right + 3:
                continue
        if k in ("mag", "mm", "wdmm", "xmm", "ymm", "zmm", "kv", "pa", "um", "x", "y", "°", "o", "t°", "r°") and 40 < w < 110:
            out.append(dict(bbox=b, type="text_field", label=t)); continue
        if re.search(r"\d", k) and w > 60 and not re.search(r"^(c2|c1|c12|c21|df|zm|/|x\d|÷)|mag", k) and re.search(
                r"(nm|um|kv|mm|pa|°|%|/ch|s|x|\d)$", k):
            continue                                     # a read-out, not a control
        if re.search(r"\.(png|tif|jpg)$", k):
            continue
        if k == "live" and np.mean(v.img[int(b[1]) + 4, int(b[0]) + 4:int(b[2]) - 4]) > 250:
            continue
        out.append(dict(bbox=b, type="button", label=t or glyph(v.img, b)))
    small = [e for e in out if e["type"] == "button"]
    for c in list(small):                                # the round knob in the middle of four arrows
        cx, cy = centre(c["bbox"])
        near = lambda dx, dy: any(abs(centre(e["bbox"])[0] - cx - dx) < 6 and abs(centre(e["bbox"])[1] - cy - dy) < 6 for e in small)
        if near(32, 28) and near(-32, 28) and near(0, 56) and not near(0, 28):
            out.append(dict(bbox=[cx - 15, cy + 15, cx + 15, cy + 41], type="button", label="✥"))
    out += [dict(bbox=f, type="button", label="►") for f in flaps]
    if info["instrument"] == "SEM":
        a = live_image(v)
        if a:
            out.append(dict(bbox=[float(q) for q in a], type="image", label=""))
    else:                                                # the viewing screen: from its corner caption and the cross at its centre
        cap = v.find("IMAGING")
        a = v.img.astype(int)
        m = (a[:, :, 0] - a[:, :, 2] > 40) & (a[:, :, 0] > 90) & (a[:, :, 0] >= a[:, :, 1])
        if cap:
            X0, Y0 = cap[0].x0 - 14, cap[0].cy - 21
            m[:, :int(X0) + 60] = False; m[:int(Y0) + 60] = False; m[:, 1300:] = False
            n, _, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            c = [q for q, z in zip(ce[1:], st[1:]) if 14 <= z[2] <= 34 and 14 <= z[3] <= 34]
            if c:
                hw, hh = c[0][0] - X0, c[0][1] - Y0
                out.append(dict(bbox=[X0, Y0, min(W, X0 + 2 * hw), min(H, Y0 + 2 * hh)], type="image", label=""))
    return out


def dots(img, bar):
    """The round window buttons on the title bar."""
    x0, y0, x1, y1 = [int(q) for q in bar]
    g = img[y0 + 4:y1 - 4, x0:x1].astype(int)
    m = ((np.ptp(g, axis=2) < 6) & (abs(g[:, :, 0] - 153) < 14)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return sorted([[float(x + x0), float(y + y0 + 4), float(x + w + x0), float(y + h + y0 + 4)]
                   for x, y, w, h, k in st[1:] if 9 <= w <= 14 and 9 <= h <= 14 and k > 0.6 * w * h])


def glyph(img, b):
    """Name an arrow, plus or minus drawn on a button, from the shape of its ink."""
    x0, y0, x1, y1 = [int(round(q)) for q in b]
    g = cv2.cvtColor(img[y0 + 4:y1 - 3, x0 + 4:x1 - 3], cv2.COLOR_RGB2GRAY).astype(float)
    if g.size < 30:
        return ""
    d = np.abs(g - np.median(g))
    m = d > max(40, 0.5 * d.max())
    if m.sum() < 5:
        return ""
    ys, xs = np.nonzero(m)
    w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if h <= 3 and w >= 5:
        return "−"
    if m.mean() < 0.45 and w > 5 and h > 5 and m[h // 2].mean() > 0.8 and m[:, w // 2].mean() > 0.8:
        return "+"
    if m.mean() < 0.35 or w < 5 or h < 5:
        return ""
    l, r, u, dn = m[:, :w // 3].mean(), m[:, -(w // 3):].mean(), m[:h // 3].mean(), m[-(h // 3):].mean()
    return max((abs(l - r), "▶" if l > r else "◀"), (abs(u - dn), "▼" if u > dn else "▲"))[1]
