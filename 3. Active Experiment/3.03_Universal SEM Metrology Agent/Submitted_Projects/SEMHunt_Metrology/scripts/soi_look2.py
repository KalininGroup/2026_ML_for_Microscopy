"""soimems: frames of the gap particle and the pad crack at several magnifications and detectors."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE, setup
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on

OUT = "scratch/soi/look2"
os.makedirs(OUT, exist_ok=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1

def explore(sc, ch):
    tp = ch["truth"]["params"]; d = ch["truth"]["defects"][0]
    print(json.dumps(tp))
    gx, gy, gz = d["at"]
    sc.prepare(gx, gz, 1000, y=0.3, detector="bse", spot=3, dwell=3e-6, hv=sc.quiet_hv(1000, 3, 3e-6))
    for mag in (300, 1000, 3000, 6000):
        for det in ("bse", "etd", "inlens"):
            if mag == 300 and det != "bse": continue
            sc.goto(gx + 2.0 * (mag >= 3000), gz, mag=mag, y=0.3, hv=sc.quiet_hv(mag), detector=det, wd=0.03, spot=1)
            f = sc.grab(f"m{mag} {det}")
            u, v = f.uv(gx, gz)
            print(mag, det, "hv", sc.t.controls["hv"], "pix", round(f.pix, 4), "target px", round(float(u), 1), round(float(v), 1),
                  "p1/50/99", np.percentile(f.img, [1, 50, 99]).round(0))
            preview(f.img, f"{OUT}/s{seed}_m{mag}_{det}.png")
            np.save(f"{OUT}/s{seed}_m{mag}_{det}.npy", f.img)
    return {"ok": False}

with PageSim(PAGE) as sim:
    ch = setup(sim, "gap-particle", seed, flaws=["pad_crack"], astig=(0, 0))
    run_on(sim, ch, "gap-particle", solve=explore)
