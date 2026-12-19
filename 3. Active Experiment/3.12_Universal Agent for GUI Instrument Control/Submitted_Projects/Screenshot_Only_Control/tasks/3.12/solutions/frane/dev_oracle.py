"""DEVELOPMENT ONLY, never part of a scored run: stands in for the detector by reading the DOM, so the control logic could be written
before the detector was trained. The agent loads it only with GUI312_DEV=1; result.json of scored runs is made without it."""
import sys, types; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import collect
from mlm3 import gui_agent as ga
class Oracle:
    meta = {"type": {}, "vocab": {}}
    def __call__(self, im, screen, conf=0):
        b = types.SimpleNamespace(page=screen._page, frame=lambda: screen._page.frames[1], screen=screen); out = []; ids = collect.ids(b)
        for e in ids: out.append(dict(cls=e["id"] + (":on" if e["on"] else ""), conf=.9, box=e["bbox"]))
        for e in ga.gui_elements(b):
            if not any(sum(abs(p - q) for p, q in zip(e["bbox"], i["bbox"])) < 8 for i in ids): out.append(dict(cls="type:" + e["type"], conf=.9, box=e["bbox"]))
        return out
