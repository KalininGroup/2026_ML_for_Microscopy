"""soimems worst cases: crack_w 0.5, particle 0.3 um; frames at several mags/detectors; A0 given on the command line."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE
from soi_common import setup_both
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on

OUT = "scratch/soi/look3"
os.makedirs(OUT, exist_ok=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
a0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
opts = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"crack_w": 0.5, "gap_particle_d": 0.3}

def explore(sc, ch):
    tp = ch["truth"]["params"]; d = ch["truth"]["defects"]
    print(json.dumps(tp)); print(d)
    m = ch["points"]; print("points", m)
    gx, gy, gz = m["target"]; cxx, cy, czz = m["other"]
    sc.prepare(gx, gz, 1000, y=0.3, detector="bse", spot=1, dwell=3e-6, wd=0.03, hv=sc.quiet_hv(1000, 1, 3e-6))
    for mag in (1000, 1500, 2500):
        for det in ("bse", "inlens", "etd"):
            sc.goto(gx + 3, gz + 2, mag=mag, y=0.3, hv=sc.quiet_hv(mag), detector=det)
            f = sc.grab(f"gp m{mag} {det}")
            u, v = f.uv(gx, gz)
            print("gap", mag, det, "hv", sc.t.controls["hv"], "pix", round(f.pix, 4), "target px", round(float(u), 1), round(float(v), 1))
            preview(f.img, f"{OUT}/s{seed}_gp_m{mag}_{det}.png"); np.save(f"{OUT}/s{seed}_gp_m{mag}_{det}.npy", f.img)
    for mag in (160, 330, 1000):
        for det in ("bse", "inlens", "etd"):
            sc.goto(cxx + 5, czz + 3, mag=mag, y=0, hv=sc.quiet_hv(mag), detector=det)
            f = sc.grab(f"pc m{mag} {det}")
            u, v = f.uv(cxx, czz)
            print("crack", mag, det, "hv", sc.t.controls["hv"], "pix", round(f.pix, 4), "target px", round(float(u), 1), round(float(v), 1))
            preview(f.img, f"{OUT}/s{seed}_pc_m{mag}_{det}.png"); np.save(f"{OUT}/s{seed}_pc_m{mag}_{det}.npy", f.img)
    return {"ok": False}

with PageSim(PAGE) as sim:
    ch = setup_both(sim, "gap-particle", seed, astig=(a0, a0), opts=opts)
    r = run_on(sim, ch, "gap-particle", solve=explore); print(r.get("traceback"))
