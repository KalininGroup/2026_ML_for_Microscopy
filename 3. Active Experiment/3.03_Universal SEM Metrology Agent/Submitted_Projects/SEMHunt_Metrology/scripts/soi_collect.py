"""soimems: save overview frames (and truth) for offline detector development.
Usage: soi_collect.py seed_lo seed_hi tag '{opts}' A0  -> OUT/tag_s<seed>_*.npy + truth json"""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on
from lab import preview

OUT = "scratch/soi/col"; os.makedirs(OUT, exist_ok=True)
lo, hi, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
opts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
A0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
VIEWS = json.loads(sys.argv[6]) if len(sys.argv) > 6 else [
    ["ov150", 0, 0, 150, "bse", 0.010, 3, 8.0],
    ["pads140", -520, 0, 140, "bse", 0.010, 3, 8.0],
    ["padsA300", -520, -150, 300, "bse", 0.010, 3, 8.0],
    ["padsB300", -520, 150, 300, "bse", 0.010, 3, 8.0]]

def explore(sc, ch):
    tp = ch["truth"]["params"]
    info = {"params": tp, "points": ch["points"], "seed": ch["seed"]}
    first = True
    for name, x, z, mag, det, wd, spot, y in VIEWS:
        if first:
            sc.prepare(x, z, mag, y=y, detector=det, spot=spot, dwell=3e-6, wd=wd, hv=sc.quiet_hv(mag, spot, 3e-6)); first = False
        else:
            sc.goto(x, z, mag=mag, y=y, detector=det, wd=wd, spot=spot, hv=sc.quiet_hv(mag, spot, 3e-6))
        f = sc.grab(name)
        np.save(f"{OUT}/{tag}_s{ch['seed']}_{name}.npy", f.img)
        info[name] = {"sx": f.sx, "sy": f.sy, "pix": f.pix, "mag": f.mag}
        preview(f.img, f"{OUT}/{tag}_s{ch['seed']}_{name}.png")
    json.dump(info, open(f"{OUT}/{tag}_s{ch['seed']}.json", "w"))
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in range(lo, hi + 1):
        ch = setup_both(sim, "gap-particle", seed, astig=(A0 * 0.3, A0), opts=opts, dust=1.0, flaws=["particle"])
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
        print("seed", seed, "done", flush=True)
