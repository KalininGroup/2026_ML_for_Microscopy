"""soimems: how well does sc.stigmate() work on the scenes available? Prints residual |A0 + stig| after each try."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on

seeds = range(int(sys.argv[1]), int(sys.argv[2]) + 1)
rows = []

def explore(sc, ch):
    sim = sc.t.inst
    m = ch["points"]; tp = ch["truth"]["params"]
    gx, gy, gz = m["target"]; cxx, cy, czz = m["other"]; tD = tp["device_t"] * 1e6
    sc.prepare(gx, gz, 1000, y=0.3, detector="bse", spot=3, dwell=3e-6, wd=0.010, hv=sc.quiet_hv(1000, 3, 3e-6))
    a_start = sim.metrics()["residual"]["astig"]
    out = {"A0": a_start, "tD": tD}
    tests = [("m1000 wd10 spot3 bse y0.3", dict(mag=1000, wd=0.010, spot=3, detector="bse", y=0.3)),
             ("m1000 wd10 spot3 inlens y0.3", dict(mag=1000, wd=0.010, spot=3, detector="inlens", y=0.3)),
             ("m3000 wd30 spot1 inlens y0.3", dict(mag=3000, wd=0.030, spot=1, detector="inlens", y=0.3)),
             ("m6000 wd30 spot1 inlens y0.3", dict(mag=6000, wd=0.030, spot=1, detector="inlens", y=0.3)),
             ("pad m3000 wd30 spot1 bse ytop", dict(mag=3000, wd=0.030, spot=1, detector="bse", y=tD + 1, at=(cxx + 3, czz + 2))),
             ("pad m3000 wd10 spot3 bse y0", dict(mag=3000, wd=0.010, spot=3, detector="bse", y=0, at=(cxx + 3, czz + 2))),
             ]
    for name, kw in tests:
        at = kw.pop("at", (gx + 2, gz + 1))
        sc.goto(at[0], at[1], stigX=0.0, stigY=0.0, hv=sc.quiet_hv(kw["mag"], kw["spot"]), **kw)
        r = sc.stigmate(apply=True)
        res = sim.metrics()["residual"]["astig"]
        out[name] = (round(res, 3), r.get("ok"), r.get("modes"))
    rows.append(out)
    print(json.dumps(out), flush=True)
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in seeds:
        ch = setup_both(sim, "gap-particle", seed, astig=(0.2, 0.7))
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
