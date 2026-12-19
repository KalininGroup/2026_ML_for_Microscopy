"""soimems: look at the specimen (both flaws on), print the truth, save overview frames."""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np
from plab import PAGE, setup
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.harness import run_on

OUT = "scratch/soi/look"
os.makedirs(OUT, exist_ok=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1

def explore(sc, ch):
    tp = ch["truth"]["params"]; d = ch["truth"]["defects"]
    print(json.dumps(tp)); print(json.dumps(d))
    sc.prepare(-300, 0, 100, y=5, detector="bse", spot=3, dwell=3e-6, hv=sc.quiet_hv(100, 3, 3e-6))
    f = sc.grab("overview"); preview(f.img, f"{OUT}/s{seed}_m100_bse.png")
    print("m100 pix", f.pix, "center", f.center)
    return {"ok": False}

with PageSim(PAGE) as sim:
    ch = setup(sim, "gap-particle", seed, flaws=["pad_crack"], astig=(0, 0))
    m = sim.metrics()
    print({k: v for k, v in m.items() if k not in ("truth", "defects")}.keys())
    run_on(sim, ch, "gap-particle", solve=explore)
