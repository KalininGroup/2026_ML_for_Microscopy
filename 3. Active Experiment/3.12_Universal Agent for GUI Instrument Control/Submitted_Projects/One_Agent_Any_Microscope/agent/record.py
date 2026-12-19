"""Record the agent at work: the real screen at real time, with its pointer, clicks and typing logged for the video.
Usage: record.py <gui> <layout seed> <placement 0-2> <task,task,...> <output folder>"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "MLM3_Challenges"), str(ROOT / "agent")]
from mlm3 import gui_agent as g  # noqa: E402
import agent as A  # noqa: E402


class Logged:
    """The bench's screen, with a note of every action and when it happened."""

    def __init__(self, screen):
        self._s, self.size, self.log, self.t0 = screen, screen.size, [], None

    def note(self, kind, *a):
        self.log.append([round(time.time() - self.t0, 3), kind, *a])

    def screenshot(self): return self._s.screenshot()
    def wait(self, s): self._s.wait(s)
    def click(self, x, y, button="left"): self.note("click", float(x), float(y)); self._s.click(x, y, button)
    def double_click(self, x, y): self.note("double", float(x), float(y)); self._s.double_click(x, y)
    def scroll(self, x, y, dx=0, dy=0): self.note("scroll", float(x), float(y)); self._s.scroll(x, y, dx, dy)
    def type(self, text): self.note("type", str(text)); self._s.type(text)
    def key(self, name): self._s.key(name)
    def drag(self, *a, **k): self.note("click", float(a[0]), float(a[1])); self._s.drag(*a, **k)


gui, seed, place, tasks, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
from playwright.sync_api import Browser  # noqa: E402
_new = Browser.new_page
Browser.new_page = lambda self, **k: _new(self, record_video_dir=str(out), record_video_size={"width": 1600, "height": 1000}, **k)
start = time.time()
b = g.Bench(gui, g.PLACEMENTS[place], True, "random", seed, 1)
c = g.Checker(b); g.prepare(c)
page = b.page
s = Logged(b.screen); s.t0 = start
info = {"instrument": b.kind, "level": 1}; rng = np.random.default_rng(3); marks = []
for t in tasks:
    before = c.setup(t)
    arg = {"change_magnification": 2.0, "change_beam_diameter": 2.0}.get(t)
    if t == "run_api_sequence":
        arg, before["sequence"] = c.sequence(rng)
    page.wait_for_timeout(2000); t0 = time.time() - start
    try:
        f = getattr(A, t); r = f(s, info, arg) if arg else f(s, info, str(out)) if t == "store_image" else f(s, info)
    except Exception as ex:
        r = None; print(t, repr(ex)[:200])
    page.wait_for_timeout(1500); t1 = time.time() - start
    ok, note = c.check(t, before, arg, r); print(t, ok, note)
    marks.append(dict(task=t, arg=arg, start=round(t0, 2), end=round(t1, 2), ok=bool(ok), note=note))
v = page.video.path(); page.context.close()
Path(v).rename(out / "raw.webm")
(out / "log.json").write_text(json.dumps(dict(gui=gui, seed=seed, marks=marks, actions=s.log), indent=1))
b.close()
