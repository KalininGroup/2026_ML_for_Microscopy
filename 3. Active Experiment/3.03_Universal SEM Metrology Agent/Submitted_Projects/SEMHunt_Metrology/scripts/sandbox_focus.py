"""Through-focus and through-stigmator series on one known specimen: server sandbox against the local page.

    SEMTWIN_API_KEY=... python scripts/sandbox_focus.py <seed> <out dir>
Each view is a fresh field (no beam history). Prints a sharpness figure (mean squared gradient / variance) per view.
"""
import json, math, os, sys
import numpy as np
from scipy import ndimage as ndi
from plab import PAGE
from semhunt import client as cl
from semhunt.pagesim.page import PageSim

seed, out = int(sys.argv[1]), sys.argv[2]
os.makedirs(out, exist_ok=True)
BASE = dict(mag=31005.859375, detector="inlens", dwell=1e-5, hv=1000.0, spot=1.0, wd=0.020, contrast=0.0, brightness=-20.0, res="1024x768",
            tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0)
FT = 0.2 + (math.log10(10) + 1) * 1.1


def sharp(img):
    a = img.astype(float)
    gx, gy = np.diff(a, axis=1)[:-1], np.diff(a, axis=0)[:, :-1]
    return float((gx * gx + gy * gy).mean() / a.var()), float(a.std())


def plan(pt, hid):
    x, y, z = pt
    f0 = BASE["wd"] - (82e-6 + 0.3e-6)
    views, k = [], 0
    def add(name, dfoc=0.0, ds=(0.0, 0.0)):
        nonlocal k
        gx, gz = (k % 6 - 2.5) * 6.0, (k // 6 - 1.5) * 5.0
        k += 1
        views.append((name, dict(BASE, focus=f0 + dfoc, stageX=-(x + gx) * 1e-6, stageY=-(z + gz) * 1e-6,
                                 stigX=-hid["A0"][0] + ds[0], stigY=-hid["A0"][1] + ds[1], apX=-hid["P0"][0], apY=-hid["P0"][1],
                                 scX=-hid["SC0"][0], scY=-hid["SC0"][1])))
    for d in (-40, -20, -10, -5, -2, 0, 2, 5, 10, 20, 40):
        add(f"focus {d:+d} um", dfoc=d * 1e-6)
    for d in (-0.06, -0.03, 0.03, 0.06):
        add(f"stigX {d:+.2f}", ds=(d, 0.0))
    for d in (-0.06, -0.03, 0.03, 0.06):
        add(f"stigY {d:+.2f}", ds=(0.0, d))
    return views


def run(set_, wait, image, views, who):
    rows = {}
    for name, ctl in views:
        set_(ctl)
        wait(FT * 1.06 + 0.05)
        img = np.asarray(image())
        np.save(f"{out}/{who}_{name.replace(' ', '_')}.npy", img)
        rows[name] = sharp(img)
    return rows


with PageSim(PAGE) as sim:
    sim.configure({"specimen": "metalens", "seed32": seed, "dust": 1,
                   "defects": [{"id": "target", "anchor": "test_lattice", "at": [0, 0, 0], "size": 1, "skip": [], "prims": []}]})
    snap = sim.js("() => semApi.snapshot()")
    pt, hid = snap["api"]["chal"]["defects"][0]["at"], snap["hidden"]
    V = plan(pt, hid)
    L = run(lambda c: sim.set(**c), sim.wait, sim.image, V, "local")
c = cl.connect()
s = c.sandbox("metalens", seed)
try:
    S = run(lambda c_: s.set(**c_), s.wait, s.image, V, "server")
finally:
    try:
        s.close()
    except Exception as e:
        print("close:", e)
json.dump({"local": L, "server": S}, open(f"{out}/sharp.json", "w"), indent=1)
print("%-14s %22s %22s %8s" % ("view", "local sharp / sd", "server sharp / sd", "ratio"))
for name, _ in V:
    print("%-14s %12.5f %9.0f %12.5f %9.0f %8.3f" % (name, *L[name], *S[name], S[name][0] / L[name][0]))
