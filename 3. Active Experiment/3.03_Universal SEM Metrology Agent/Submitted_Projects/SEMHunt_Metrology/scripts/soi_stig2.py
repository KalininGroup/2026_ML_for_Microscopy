"""soimems: stigmation on gold (bond pad, backbone strip) with the slender beam and an unknown device thickness."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on

seeds = range(int(sys.argv[1]), int(sys.argv[2]) + 1)
opts = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None

def explore(sc, ch):
    sim = sc.t.inst
    m = ch["points"]; tp = ch["truth"]["params"]
    gx, gy, gz = m["target"]; cxx, cy, czz = m["other"]; cx, tD, cz = m["sensor"]
    bbx = cx - tp["mass_x"] * 1e6 / 2 - 18 - tp["finger_length"] * 1e6
    sc.prepare(gx, gz, 1000, y=8, detector="bse", spot=1, dwell=3e-6, wd=0.030, hv=sc.quiet_hv(1000, 1, 3e-6))
    out = {"A0": round(sim.metrics()["residual"]["astig"], 3), "tD": tD}
    tests = [("pad m3000 y8", dict(mag=3000), (-520 + 7, czz + 5)),
             ("pad m5000 y8", dict(mag=5000), (-520 + 7, czz + 5)),
             ("bb m4000 y8", dict(mag=4000), (bbx, cz + 3)),
             ("bb m6000 y8", dict(mag=6000), (bbx, cz + 3)),
             ("bb m6000 y8 dw10", dict(mag=6000, dwell=1e-5), (bbx, cz + 3)),
             ]
    for name, kw, at in tests:
        kw.setdefault("dwell", 3e-6)
        sc.goto(at[0], at[1], stigX=0.0, stigY=0.0, y=8, hv=sc.quiet_hv(kw["mag"], 1, kw["dwell"]), **kw)
        r = sc.stigmate(apply=True)
        res = sim.metrics()["residual"]["astig"]
        out[name] = (round(res, 3), r.get("modes"))
    print(json.dumps(out), flush=True)
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in seeds:
        ch = setup_both(sim, "gap-particle", seed, astig=(0.2, 0.7), opts=opts)
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
