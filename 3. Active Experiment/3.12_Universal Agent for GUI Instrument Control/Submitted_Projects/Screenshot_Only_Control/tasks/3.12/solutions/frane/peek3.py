"""Development: what does the real detector see when a control is not found? python peek3.py gui layout_seed level placement control..."""
import sys; sys.path.insert(0, "."); import numpy as np; from PIL import Image; from mlm3 import gui_agent as ga; import agent as A
g, seed, lev, pl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); b = ga.Bench(g, ga.PLACEMENTS[pl], True, "random", seed, lev); c = ga.Checker(b); ga.prepare(c); b.screen.wait(2)
T = f"/tmp/p3_{g}_{seed}"; u = A.UI(b.screen, dict(instrument=b.kind, level=lev)); u.look(); Image.fromarray(u.im).save(T + "_0.jpg", quality=80); u.ready(); Image.fromarray(u.im).save(T + "_1.jpg", quality=80)
for k, n in enumerate(sys.argv[5:]):
    r = u.need(n)[0]; print(n, r, "in page:", b.frame().evaluate("k=>[...document.querySelectorAll('[data-act=\"'+k+'\"],[data-val=\"'+k+'\"]')].map(e=>{const r=e.getBoundingClientRect();return [e.offsetParent!==null,Math.round(r.x),Math.round(r.y),Math.round(r.width)]})", n.split(":")[1])); Image.fromarray(u.im).save(f"{T}_{k + 2}.jpg", quality=80)
    print(sorted({(d["cls"], round(d["conf"], 2)) for d in u.d if d["conf"] > .3}, key=lambda q: -q[1])[:60])
b.close()
