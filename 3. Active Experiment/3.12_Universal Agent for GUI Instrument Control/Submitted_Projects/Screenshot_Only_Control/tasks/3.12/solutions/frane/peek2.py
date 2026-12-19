"""Development: reproduce read-out and stage failures. python peek2.py gui layout_seed level placement"""
import sys; sys.path.insert(0, "."); import numpy as np; from PIL import Image; from mlm3 import gui_agent as ga; import agent as A
g, seed, lev, pl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); b = ga.Bench(g, ga.PLACEMENTS[pl], True, "random", seed, lev); c = ga.Checker(b); ga.prepare(c); b.screen.wait(2); info = dict(instrument=b.kind, level=lev); u = A.UI(b.screen, info).ready()
T = f"/tmp/pk_{g}_{seed}"
if b.kind == "SEM":
    for k in ("mag", "wd", "kv", "eht", "ktarget", "stage"):
        d = u.get("val:" + k) or u.need("val:" + k)[0]; print(k, d and d["box"], [u.ocr.line(u.im, d["box"], p) for p in (0, 2, 5)] if d else None)
        if d: x0, y0, x1, y1 = map(int, d["box"]); Image.fromarray(u.im[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4]).save(f"{T}_{k}.png")
    print([t for t in u.overlay() if any(q in t for q in ("kV", "WD", "Mag", "mm"))])
else:
    r = u.need("in:x", "in:y", "act:stageGo"); print(r); ok = u.fill([("x", "0.900"), ("y", "1.200")], "stageGo"); u.look(2); print("filled", ok, u.read("stage"), c.stage_um())
    print(b.frame().evaluate("()=>[...document.querySelectorAll('[data-in]')].filter(e=>e.offsetParent).map(e=>[e.dataset.in,e.value,e.type])"), b.frame().evaluate("()=>document.activeElement.outerHTML.slice(0,200)"))
Image.fromarray(u.im).resize((1200, 750)).save(T + ".jpg", quality=75); b.close()
