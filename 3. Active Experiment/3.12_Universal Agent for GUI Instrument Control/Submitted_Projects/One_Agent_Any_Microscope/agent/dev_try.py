"""Development helper: run chosen tasks in one layout and keep a screenshot after each."""
import sys, json, traceback
from pathlib import Path
from PIL import Image
import numpy as np
sys.path.insert(0, "MLM3_Challenges"); sys.path.insert(0, "agent")
from mlm3 import gui_agent as g
import agent as A
gui, seed, level, tasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
out = Path("runs/try"); out.mkdir(parents=True, exist_ok=True)
b = g.Bench(gui, g.PLACEMENTS[seed % 10], True, "random", seed, level); c = g.Checker(b); g.prepare(c)
info = {"instrument": b.kind, "level": level}; rng = np.random.default_rng(1)
for t in tasks:
    arg = {"change_magnification": 2.0, "change_beam_diameter": 2.0}.get(t)
    before = c.setup(t)
    if t == "run_api_sequence": arg, before["sequence"] = c.sequence(rng); print(arg)
    try:
        f = getattr(A, t); r = f(b.screen, info, arg) if arg else f(b.screen, info, str(out)) if t == "store_image" else f(b.screen, info)
    except Exception: r = None; print(traceback.format_exc()[-700:])
    print(t, c.check(t, before, arg, r)); Image.fromarray(b.screen.screenshot()).save(out / f"{gui}_{seed}_{level}_{t}.png")
b.close()
