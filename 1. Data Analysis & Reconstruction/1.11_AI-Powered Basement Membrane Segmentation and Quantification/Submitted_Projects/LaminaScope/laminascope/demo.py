"""A scripted walk through the window, for recording a demo video.

Each control is outlined just before it is used, and the time of every press is written to `demo_log.json`
so that click sounds can be laid under a screen recording afterwards (see `tools/make_demo_video.py`).
The canvas flashes white once at the start; that flash is time zero in the log and lines the log up with the video.
"""
from __future__ import annotations

import json
import os
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

OUTLINE = "#ffcc00"


class Outline:
    """Four thin always-on-top windows drawn as a rectangle around a screen box."""

    def __init__(self, root, width=4, pad=4):
        self.width, self.pad, self.bars = width, pad, []
        for _ in range(4):
            w = tk.Toplevel(root)
            w.wm_overrideredirect(True)
            w.wm_attributes("-topmost", True)
            w.configure(bg=OUTLINE)
            w.withdraw()
            self.bars.append(w)

    def show(self, box):
        x0, y0, x1, y1 = box
        b, p = self.width, self.pad
        x0, y0, x1, y1 = x0 - p, y0 - p, x1 + p, y1 + p
        for w, (x, y, ww, hh) in zip(self.bars, ((x0 - b, y0 - b, x1 - x0 + 2 * b, b), (x0 - b, y1, x1 - x0 + 2 * b, b),
                                                 (x0 - b, y0, b, y1 - y0), (x1, y0, b, y1 - y0))):
            w.wm_geometry(f"{max(int(ww), 1)}x{max(int(hh), 1)}+{int(x)}+{int(y)}")
            w.deiconify()
            w.lift()

    def hide(self):
        for w in self.bars:
            w.withdraw()


def _box(*widgets):
    xs0, ys0, xs1, ys1 = [], [], [], []
    for w in widgets:
        x, y = w.winfo_rootx(), w.winfo_rooty()
        xs0.append(x), ys0.append(y), xs1.append(x + w.winfo_width()), ys1.append(y + w.winfo_height())
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _all(w):
    yield w
    for c in w.winfo_children():
        yield from _all(c)


class Demo:
    def __init__(self, app, image_path: str, out: str):
        self.app, self.root, self.image_path, self.out = app, app.root, image_path, out
        os.makedirs(out, exist_ok=True)
        self.outline = Outline(self.root)
        self.events: list[dict] = []
        self.t0 = None
        self._wait = None
        self._gen = None

    # ------------------------------------------------------------------ plumbing
    def start(self):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{sw}x{sh - 100}+0+0")
        self.root.update()
        self._gen = self.script()
        self.root.after(2500, self._tick)

    def _tick(self):
        try:
            if self._wait is None or self._wait():
                step = next(self._gen)
                if callable(step):
                    self.log("wait_start")
                    self._wait = self._until(step)
                else:
                    end = time.time() + float(step)
                    self._wait = lambda: time.time() >= end
        except StopIteration:
            self._save()
            return self.root.after(400, self.root.destroy)
        except Exception:
            import traceback
            traceback.print_exc()
            self._save()
            return self.root.destroy()
        self.root.after(15, self._tick)

    def _until(self, cond):
        def check():
            if cond():
                self.log("wait_end")
                return True
            return False
        return check

    def log(self, kind, **kw):
        if self.t0 is not None:
            self.events.append(dict(kind=kind, t=round(time.time() - self.t0, 3), **kw))

    def _save(self):
        r, c = self.root, self.app.canvas
        info = {"window": [r.winfo_rootx(), r.winfo_rooty(), r.winfo_width(), r.winfo_height()],
                "canvas": [c.winfo_rootx(), c.winfo_rooty(), c.winfo_width(), c.winfo_height()],
                "screen": [r.winfo_screenwidth(), r.winfo_screenheight()],
                "pdf": getattr(self, "pdf_path", None), "events": self.events}
        with open(os.path.join(self.out, "demo_log.json"), "w") as f:
            json.dump(info, f, indent=1)

    def find(self, text, kind=None):
        for w in _all(self.root):
            if kind is not None and not isinstance(w, kind):
                continue
            try:
                if str(w.cget("text")) == text:
                    return w
            except tk.TclError:
                continue
        raise LookupError(text)

    def find_var(self, var, kind):
        return next(w for w in _all(self.root) if isinstance(w, kind) and str(w.cget("textvariable")) == str(var))

    def tab_box(self, index):
        nb = self.app.tabs
        hits = []
        for y in range(0, 44, 2):
            for x in range(0, nb.winfo_width(), 2):
                try:
                    if nb.index(f"@{x},{y}") == index:
                        hits.append((x, y))
                except tk.TclError:
                    pass
        xs, ys = [h[0] for h in hits], [h[1] for h in hits]
        rx, ry = nb.winfo_rootx(), nb.winfo_rooty()
        return rx + min(xs), ry + min(ys), rx + max(xs), ry + max(ys)

    def point(self, box, hold):
        """Outline something without pressing it."""
        self.outline.show(box)
        yield hold
        self.outline.hide()
        yield 0.12

    def press(self, box, action=None, hold=0.6, lead=0.35):
        """Outline, click sound, act, hold."""
        self.outline.show(box)
        yield lead
        self.log("click")
        if action is not None:
            action()
        yield hold
        self.outline.hide()
        yield 0.12

    def canvas_xy(self, ix, iy):
        v = self.app.view
        return (ix - v[0]) * v[2], (iy - v[1]) * v[2]

    # ------------------------------------------------------------------ the walk-through
    def script(self):
        app, root = self.app, self.root
        idle = lambda: not app.busy
        c = app.canvas

        c.configure(bg="white")
        root.update()
        self.t0 = time.time()
        self.log("flash")
        yield 0.5
        c.configure(bg="#18181c")
        yield 1.0

        # toolbar overview
        yield from self.point(_box(self.find("Image…"), self.find("Stack folder…"), self.find("Saved work…")), 1.2)
        organ = self.find_var(app.organ, ttk.Combobox)
        yield from self.press(_box(organ), lambda: root.tk.call("ttk::combobox::Post", str(organ)), hold=1.6)
        root.tk.call("ttk::combobox::Unpost", str(organ))
        yield 0.3
        yield from self.point(_box(self.find_var(app.px_var, ttk.Entry)), 0.8)
        yield from self.point(_box(self.find("Annotation from file"), app.btn_detect), 1.0)
        yield from self.point(_box(self.find("Paint lamina"), self.find("Erase"), self.find("Undo")), 1.1)
        yield from self.point(_box(app.btn_measure, self.find_var(app.ref_var, ttk.Entry)), 1.0)
        yield from self.point(_box(self.find("PDF report…"), self.find("Save work…")), 1.0)

        # open an image, mark by hand, measure
        yield from self.press(_box(self.find("Image…")), lambda: app.open_path(self.image_path), hold=0.2)
        yield idle
        yield 1.2
        yield from self.press(_box(self.find("Paint lamina")), lambda: app.tool.set("paint"), hold=0.3)
        W, H = c.winfo_width(), c.winfo_height()
        ev = lambda x, y: type("E", (), {"x": x, "y": y})()
        pts = [(W * (0.30 + 0.012 * k), H * (0.70 - 0.006 * k + 0.01 * np.sin(k / 2))) for k in range(16)]
        app._press(ev(*pts[0]))
        for p in pts[1:]:
            app._motion(ev(*p))
            yield 0.05
        app._release(ev(*pts[-1]))
        yield 0.5
        yield from self.press(_box(self.find("Undo")), app.undo, hold=0.4)
        yield from self.press(_box(self.find("Move / select")), lambda: app.tool.set("pan"), hold=0.2)
        yield from self.press(_box(app.btn_measure), app.measure, hold=0.1)
        yield idle
        yield 1.5

        # the tabs
        res = app.result
        yield from self.press(self.tab_box(0), lambda: app.tabs.select(0), hold=0.6)
        tree = app.summary_tree
        for label, hold in (("Median", 2.2), ("Thickening", 2.0)):
            k = next(i for i, row in enumerate(app._metric_rows) if row[1] == label)
            tree.see(str(k))
            root.update()
            x, y, w, h = tree.bbox(str(k), "how")
            rx, ry = tree.winfo_rootx(), tree.winfo_rooty()
            self.outline.show((rx + x, ry + y, rx + x + w, ry + y + h))
            yield 0.3
            app._metric_tip.show(app._metric_rows[k][3], rx + x + w + 10, ry + y + h + 4)
            yield hold
            app._metric_tip.hide()
            self.outline.hide()
            yield 0.15

        yield from self.press(self.tab_box(1), lambda: app.tabs.select(1), hold=0.5)
        flag = next((f for f in res.flags if f.kind == "thickening"), None) or \
            next(f for f in res.flags if f.kind != "uncertain_gap")
        ft = app.flag_tree
        ft.see(str(flag.id))
        root.update()
        x, y, w, h = ft.bbox(str(flag.id))
        rx, ry = ft.winfo_rootx(), ft.winfo_rooty()
        yield from self.press((rx + x, ry + y, rx + x + w, ry + y + h), lambda: app._select_flag(flag.id, centre=True), hold=2.0)
        yield from self.press(_box(self.find("Accept")), lambda: app._review("accepted"), hold=1.0)

        rb = res.ribbon(flag.path_id)
        ok = np.nonzero(rb.resolved)[0]
        i = int(ok[np.argmin(np.abs(ok - (app.site[1] if app.site else ok[len(ok) // 2]) - 25))])
        y_, x_ = rb.path.yx[i]
        cx, cy = self.canvas_xy(x_, y_)
        bx, by = c.winfo_rootx() + cx, c.winfo_rooty() + cy
        yield from self.press((bx - 10, by - 10, bx + 10, by + 10), lambda: app._select_site(rb.path.id, i), hold=3.0)

        yield from self.press(self.tab_box(3), lambda: app.tabs.select(3), hold=0.4)
        yield from self.press(_box(self.find("Find patterns in this image")), app.find_patterns, hold=0.1)
        yield idle
        yield 2.4
        yield from self.press(self.tab_box(4), lambda: app.tabs.select(4), hold=1.1)
        yield from self.press(self.tab_box(5), lambda: app.tabs.select(5), hold=1.1)

        # from the finding to the literature, then the report
        yield from self.press(self.tab_box(1), lambda: (app.tabs.select(1), app._select_flag(flag.id, centre=True)), hold=0.8)
        chat = app.chat
        yield from self.press(_box(self.find("Find literature")), app._flag_literature, hold=0.3)
        yield 0.3
        yield lambda: not chat.busy
        t = chat.text
        first = t.search("1. ", "1.0")
        if first:
            t.yview(first)
        root.update()
        yield 2.8
        idx = t.search("save for report", first or "1.0")
        if idx and chat.papers:
            t.see(idx)
            root.update()
            bb = t.bbox(idx)
            end = t.bbox(f"{idx}+14c") or bb
            rx, ry = t.winfo_rootx(), t.winfo_rooty()
            paper = next(iter(chat.papers.values()))
            yield from self.press((rx + bb[0], ry + bb[1], rx + end[0] + end[2], ry + bb[1] + bb[3]),
                                  lambda: chat.save(paper), hold=1.4)
        self.pdf_path = os.path.abspath(os.path.join(self.out, f"{res.name}_report.pdf"))
        yield from self.press(_box(self.find("PDF report…")), lambda: app.pdf_report(self.pdf_path), hold=0.1)
        yield idle
        yield 0.8
        self.log("pdf")
        yield 0.2
        self.log("end")
