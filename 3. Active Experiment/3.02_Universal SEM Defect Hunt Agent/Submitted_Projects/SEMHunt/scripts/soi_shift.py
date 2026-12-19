"""soimems: image shift of the gap particle with the stigmators (shift = stig * stigmator-center residual * 3 um)."""
import sys, json
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on
from semhunt.solvers import gap_particle as gp, _soimems as so

def explore(sc, ch):
    sim = sc.t.inst
    gx, gy, gz = ch["points"]["target"]
    mag = so.mag_for_pix(0.019)
    sc.prepare(gx, gz, mag, y=0.3, detector="inlens", spot=1, dwell=3e-6, wd=0.030, hv=sc.quiet_hv(mag, 1, 3e-6))
    res = sim.metrics()["residual"]
    out = {"res": {k: round(v, 4) for k, v in res.items()}}
    for st in ((0, 0), (0.7, 0), (0, 0.7), (-0.7, -0.7)):
        sc.t.set(why="stig", stigX=st[0], stigY=st[1])
        f = sc.grab("p")
        p = gp.locate_in_final(f, gx, gz)
        q = gp.particle_center(f, p["u"], p["v"]) if p else None
        out[str(st)] = (round(q["x"] - gx, 4), round(q["z"] - gz, 4)) if q else None
    print(json.dumps(out), flush=True)
    return {"ok": False}

with PageSim(PAGE) as sim:
    for seed in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        ch = setup_both(sim, "gap-particle", seed, astig=(0.0, 0.0), opts={"gap_particle_d": 0.5})
        r = run_on(sim, ch, "gap-particle", solve=explore)
        if r.get("traceback"): print(r["traceback"])
