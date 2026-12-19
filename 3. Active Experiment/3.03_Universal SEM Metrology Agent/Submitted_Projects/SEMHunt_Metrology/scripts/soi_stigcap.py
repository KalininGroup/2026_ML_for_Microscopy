"""Capture stigmation frame triples (backbone gold and pad gold, slender beam) with the true A0, for offline fits."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on
from semhunt import physics as ph

OUT = "scratch/soi/stigcap"; os.makedirs(OUT, exist_ok=True)
lo, hi = int(sys.argv[1]), int(sys.argv[2])

def explore(sc, ch):
    sim = sc.t.inst
    m = ch["points"]; tp = ch["truth"]["params"]
    cxx, cy, czz = m["other"]; cx, tD, cz = m["sensor"]
    bbx = cx - tp["mass_x"] * 1e6 / 2 - 18 - tp["finger_length"] * 1e6
    sc.prepare(bbx, cz, 4000, y=8, detector="bse", spot=1, dwell=3e-6, wd=0.030, hv=sc.quiet_hv(4000, 1, 3e-6))
    A0 = ch["hidden"]["A0"]
    for name, at, mag in (("bb", (bbx, cz), 4000.0), ("pad", (cxx, czz), 4130.0)):
        sc.goto(at[0], at[1], mag=mag, stigX=0.0, stigY=0.0, hv=sc.quiet_hv(mag, 1, 3e-6))
        h = 0.3
        imgs = []
        for st in ((0, 0), (h, 0), (0, h)):
            sc.t.set(why="probe", stigX=st[0], stigY=st[1])
            imgs.append(sc.grab("probe").img)
        c = sc.t.controls
        alpha = ph.alpha_rad(float(c["spot"]), float(c["wd"]))
        f = sc.grab("x")
        c_px = 150.0 * alpha / f.pix
        spot_px = 0.5 * ph.probe_m(float(c["spot"]), float(c["wd"]), float(c["hv"])) * 1e6 / f.pix
        np.savez_compressed(f"{OUT}/s{ch['seed']}_{name}.npz", imgs=np.stack(imgs), stigs=np.array([(0, 0), (h, 0), (0, h)]), c_px=c_px, spot_px=spot_px, A0=np.array(A0))
    print("seed", ch["seed"], "A0", A0, flush=True)
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in range(lo, hi + 1):
        ch = setup_both(sim, "gap-particle", seed, astig=(0.0, 0.75), dust=1.0)
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
