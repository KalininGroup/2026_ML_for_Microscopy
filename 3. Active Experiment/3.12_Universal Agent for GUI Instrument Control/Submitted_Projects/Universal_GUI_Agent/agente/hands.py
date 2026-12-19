"""The "hands" of the agent: open menus and panels, click, and check with another screenshot (shared by SEM and TEM)."""
from __future__ import annotations
import os, re, time
from pathlib import Path

import cv2
import numpy as np

import eyes
from eyes import key, sim

# ---------------------------------------------------------------------------------------------- vocabulary
# The names each vendor gives to the same panel (manuals and GUI menus). Only text that is visible on screen.
PANELS = {
    "SEM": {
        "info": ["Observation", "Data display", "SEM Status", "Info Panel", "Status"],
        "vacuum": ["Specimen Chamber", "Vacuum"],
        "gun": ["HT / Gun", "HV / Emission", "Gun", "Electron Beam", "Column"],
        "beam": ["Probe Current", "Probe Current / Aperture", "Beam", "Beam Intensity", "Beam Current"],
        "align": ["Alignment", "Apertures", "Alignments", "Lens Alignment"],
        "focus": ["FOCUS / STIG", "Focus / Stigma", "Focus / Stigmation", "WD & Focus", "Focus / Stigmator"],
        "mag": ["MAG", "Magnification", "Scanning: Mag", "View Field"],
        "scan": ["SCAN", "Scanning"],
        "det": ["Signal", "Signal / Brightness", "Detectors", "SEM Detectors & Mixer"],
        "stage": ["Stage Navigator", "Stage", "Stage Control"],
        "auto": ["Auto", "Auto Functions"],
    },
    "TEM": {
        "info": ["Main", "Information", "Vac", "Vacuum", "Info", "Status"],
        "gun": ["High Voltage Control", "HV/Filament operation", "Gun", "FEG Control", "High tension / Gun"],
        "beam": ["Specimen / Beam", "Beam / Column valve", "Gun / Beam", "Beam Settings", "Column", "Beam"],
        "mode": ["Lens Mode", "Column mode control", "EM Mode", "Mode", "Optics Mode"],
        "mag": ["MAG / CAM L", "Magnification"],
        "focus": ["OBJ FOCUS", "Focus"],
        "illum": ["BRIGHTNESS / SPOT SIZE", "Brightness / Spot", "Illumination", "Intensity / Spot size", "Probe"],
        "align": ["Alignment Panel for Maintenance", "Alignment", "Adjust", "Direct Alignments"],
        "ap": ["Aperture", "Movable aperture", "Apertures"],
        "stage": ["Stage", "Stage operation", "Goniometer", "Stage2"],
        "camera": ["Camera View", "Camera", "Camera Control"],
        "scan": ["STEM SCAN", "STEM", "STEM Imaging", "Scan Control"],
        "det": ["DETECTOR", "Signal", "STEM Detectors", "STEM Detector", "Scan Channels"],
        "eds": ["EDS", "EDX"],
    },
}
TRACE = os.environ.get("GUI_AGENT_TRACE")          # folder where each step is saved with a mark (to debug and to show)
LOG = os.environ.get("GUI_AGENT_LOG", time.strftime("gui_agent_runs/notes_%Y%m%d_%H%M%S.txt"))   # the same steps as text,
                                                                                                # one file per run (empty: none)


class NotFound(Exception):
    pass


class GUI:
    """The "hands": actions on the screen, always based on what the screenshot shows."""
    n = 0

    def __init__(self, screen, info, task=""):
        self.s, self.kind, self.task = screen, info.get("instrument", "SEM"), task
        self.img = None
        self.floats = info.get("level", 1) >= 2             # level 2: the panels are floating windows
        self.win = None                                     # the one that is open: (group, box, how its title looks)
        self.tidy = False
        if task:
            self._log("--- start (%s, level %d)" % (self.kind, info.get("level", 1)))

    def _log(self, text):
        if not LOG:
            return
        try:
            Path(LOG).parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write("%s %s: %s\n" % (time.strftime("%H:%M:%S"), self.task, text))
        except OSError:
            pass

    # ------------------------------------------------------------------ look
    def look(self, wait=0.0):
        if wait:
            self.s.wait(wait)
        for k in range(3):                                  # on a very busy computer a screenshot can take too long
            try:
                self.img = self.s.screenshot()
                return self.img
            except Exception:
                if k == 2:
                    raise

    def read(self, region=None, scale=2.0):
        return eyes.read(self.img, region, scale)

    def note(self, what, x=None, y=None):
        self._log(what if x is None else "%s  at (%d, %d)" % (what, x, y))
        if not TRACE or self.img is None:
            return
        GUI.n += 1
        a = cv2.cvtColor(np.ascontiguousarray(self.img), cv2.COLOR_RGB2BGR)
        if x is not None:
            cv2.circle(a, (int(x), int(y)), 20, (0, 0, 255), 3)
            cv2.circle(a, (int(x), int(y)), 3, (0, 0, 255), -1)
        t = "%s: %s" % (self.task, what[:110])
        cv2.rectangle(a, (0, 958), (24 + 13 * len(t), 1000), (0, 0, 0), -1)
        cv2.putText(a, t, (12, 986), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 220, 255), 2, cv2.LINE_AA)
        Path(TRACE).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(TRACE) / ("%03d_%s.png" % (GUI.n, self.task))), a)

    # ------------------------------------------------------------------ act
    def click(self, x, y, what=""):
        self.note(what or "click", x, y)
        self.s.click(x, y)

    def maximise(self):
        """Window as large as the screen, so that the menu and the column of panels are always in sight."""
        for _ in range(3):
            img = self.look()
            if eyes.is_maximised(img):
                if self.floats:
                    self.clear()
                return True
            t = eyes.title_bar(img)
            if not t:
                self.s.wait(0.5)
                continue
            x = (max(t[0], 0) + min(t[2], img.shape[1])) / 2
            self.note("maximise (double-click the title bar)", x, t[1] + 14)
            self.s.double_click(x, t[1] + 14)
            self.s.wait(0.8)
        return eyes.is_maximised(self.look())

    def menu_bar(self):
        return self.read((0, 28, self.img.shape[1], 55))

    def open_menu(self, name):
        """Opens a menu of the menu bar; returns its entries (text and position)."""
        for attempt in range(3):
            self.look()
            hit = None
            for w in self.menu_bar():
                if re.search(r"\b%s\b" % re.escape(name), w.text, re.I) or key(name) in key(w.text) and len(w.text) < 40:
                    hit = eyes.sub(w, name)
                    break
            if hit is None:
                raise NotFound("menu %s" % name)
            before = self.img
            self.click(hit.cx, hit.cy, "open the menu %s" % name)
            self.look(0.25)
            items = self._dropdown(before, hit)
            if items:
                return items
        raise NotFound("menu %s does not open" % name)

    def _dropdown(self, before, hit):
        """Entries of the menu just opened: left-aligned texts right below it, in an area that has changed."""
        x0, x1 = int(max(0, hit.x0 - 10)), int(hit.x0 + 222)
        d = abs(self.img[56:78, x0:x1].astype(int) - before[56:78, x0:x1]).max(2) > 12
        if d.mean() < 0.08:
            return []
        ws = sorted(self.read((x0, 55, x1, 56 + 560)), key=lambda w: w.cy)
        first = next((w for w in ws if w.cy < 92 and w.x0 < hit.x0 + 30), None)
        out = []
        for w in ws:
            if first and abs(w.x0 - first.x0) < 9 and w.cy - (out[-1].cy if out else first.cy) < 36:
                out.append(w)
        return out

    # ------------------------------------------------------------------ level 2: floating windows
    def clear(self):
        """Clears the floating windows away: at the start, all of them (Window menu); later, only the one the agent opened."""
        if self.tidy:
            return self.close_window()
        it = eyes.find(self.open_menu("Window"), ["Close floating panels"], 0.8)
        if it is None:
            self.s.key("Escape")
            raise NotFound("close the floating panels")
        self.click(it.cx, it.cy, "close the floating panels")
        self.tidy, self.win = True, None
        self.look(0.3)

    def close_window(self):
        if self.win:
            x1, y0 = self.win[1][2], self.win[1][1] - 24
            self.click(x1 - 15, y0 + 13, "close the panel's window")
            self.win = None
            self.look(0.2)

    def _title(self, box):
        return self.img[box[1] - 22:box[1] - 2, box[0] + 4:box[0] + 200].copy()

    def _float(self, group):
        """Opens a panel as a floating window and parks it at the top right, where it hides neither the image nor its labels."""
        self.look()
        if self.win and self.win[0] == group and np.array_equal(self._title(self.win[1]), self.win[2]):
            return self.win[1], self.read(self.win[1])
        self.close_window()
        before = self.img
        best = self._view_item(group)
        self.click(best.cx, best.cy, "panel '%s'" % best.text)
        names = [best.text] + PANELS[self.kind][group]
        W, t = self.img.shape[1], None
        for wait in (0.3, 0.5, 1.0):
            self.look(wait)
            # the new window is where the screen has changed (blurred, so that the noise of the live image does not count)
            d = abs(cv2.blur(self.img, (15, 15)).astype(int) - cv2.blur(before, (15, 15))).max(2) > 14
            d[:56] = False
            ys, xs = np.flatnonzero(d.sum(1) > 20), np.flatnonzero(d.sum(0) > 20)
            if len(ys) and len(xs):
                ws = self.read((xs[0] - 200, max(56, ys[0] - 40), xs[-1] + 200, ys[-1] + 40))
                hits = [w for w in ws if max(sim(w.text, n) for n in names) > 0.8]
                if hits:
                    t = min(hits, key=lambda w: w.cy)       # the name appears twice: the top one is the window's bar
                    break
        if t is None:
            raise NotFound("window of the panel %s" % group)
        self.note("park the window on the right", t.cx, t.cy)
        gx, gy = t.x0 + 30, t.cy
        self.s.drag(gx, gy, gx + W - 292 - (t.x0 - 9), gy + 58 - (t.cy - 13))
        self.look(0.3)
        box = eyes.window_below(self.img, W - 292, 58)
        self.win = (group, box, self._title(box))
        return box, self.read(box)

    def _view_item(self, group):
        """The entry of the View menu that matches this group of controls."""
        items = self.open_menu("View")
        names = PANELS[self.kind]

        def score(w):                                       # similar to this group, only if no other group is more similar
            s = {g: max(sim(w.text, n) for n in v) for g, v in names.items()}
            return s[group] if s[group] >= max(s.values()) else 0.0
        best = max(items, key=score, default=None)
        if best is None or score(best) < 0.7:
            self.s.key("Escape")
            raise NotFound("panel %s in View: %s" % (group, [w.text for w in items]))
        return best

    def open_panel(self, group):
        """Opens a panel from the View menu and returns (area, texts read in it)."""
        if self.floats:
            return self._float(group)
        self.look()
        old = eyes.flash_boxes(self.img)                    # frames that were already there: a photo's thumbnail, or a panel opened a moment ago
        best = self._view_item(group)
        self.click(best.cx, best.cy, "panel '%s'" % best.text)
        self.look(0.05)
        box = eyes.flash_box(self.img, old)
        for _ in range(8):                                  # the column scrolls to the panel: wait until it stops
            self.look(0.12)
            b = eyes.flash_box(self.img, old)
            if b is None or box and max(abs(p - q) for p, q in zip(b, box)) <= 2:
                break
            box = b
        H = self.img.shape[0]
        if self.kind != "SEM" and box is not None and box[3] > H - 75 and box[1] > 300:
            # it is at the very bottom, half hidden: scroll the column with the mouse wheel
            x = (box[0] + box[2]) / 2
            self.note("scroll the column to see the whole panel", x, box[1])
            self.s.scroll(x, 500, 0, box[1] - 200)
            self.s.scroll(box[2] + 30 if x < 800 else box[0] - 30, 500, 0, -3000)   # if the column could not scroll any further, the page moved: scroll it back up
            self.look(0.5)
            t = eyes.find([w for w in self.read((box[0] - 10, 56, box[2] + 10, H))], PANELS[self.kind][group], 0.8)
            if t is not None:
                box = (box[0], max(56, t.y0 - 8), box[2], min(H, t.y0 + 460))
        if box is None:                                     # no frame: everything except the live image
            box = self._panel_by_title(group)
        self.look(0.2)
        return box, self.read(box)

    def _panel_by_title(self, group):
        self.look(0.3)
        words = self.read()
        t = eyes.find([w for w in words if w.y0 > 56], PANELS[self.kind][group], 0.85)
        if t is None:
            return (0, 56, self.img.shape[1], self.img.shape[0])
        return (max(0, t.x0 - 30), t.y0 - 8, min(self.img.shape[1], t.x0 + 290), min(self.img.shape[0], t.y0 + 460))


def same_row(words, w, tol=9):
    return [o for o in words if o is not w and abs(o.cy - w.cy) < tol]


def number(text):
    m = re.search(r"-?\d[\d,]*\.?\d*", text.replace(" ", ""))
    return float(m.group(0).replace(",", "")) if m else None
