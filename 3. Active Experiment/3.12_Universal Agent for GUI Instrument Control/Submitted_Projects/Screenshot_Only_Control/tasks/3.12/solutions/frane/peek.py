"""Development: open a SEM bench as the test does, press autofocus, and save screenshots."""
import os, sys, time; sys.path.insert(0, "."); import numpy as np; from PIL import Image; from mlm3 import gui_agent as ga; import agent as A
g, seed, lev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); b = ga.Bench(g, ga.PLACEMENTS[0], True, "random", seed, lev); c = ga.Checker(b); ga.prepare(c); b.screen.wait(2); info = dict(instrument=b.kind, level=lev)
save = lambda n: Image.fromarray(b.screen.screenshot()).convert("RGB").resize((1200, 750)).save(f"/tmp/peek_{n}.jpg", quality=70)
A.open_gun_valve(b.screen, info); u = A.UI(b.screen, info).ready(); save("0"); print("feature", c.feature_in_view(), "mag", c.mag())
def sweep():
    for d in (0, 40e-6):
        w = float(c.s.Get("AP_WD", 0)[1]); print("defocus nm", c.defocus_nm(), "sharp", A._sharp(A._view(u)))
if b.kind == "SEM":
    c.s.Set("AP_WD", float(c.s.Get("AP_WD", 0)[1]) + 40e-6); b.screen.wait(3); save("1"); u.look()
    for name in ("act:auto:focus_only", "act:auto:focus", "act:auto:focus_coarse"):
        d, = u.need(name); print(name, d)
        if d:
            u.click(d, 1)
            for k in range(8): u.look(3); print("  ", round(c.defocus_nm()), u.read("auto"), u.read("autores")[:80] if k == 7 else "", flush=True)
    save("2")
b.close()
