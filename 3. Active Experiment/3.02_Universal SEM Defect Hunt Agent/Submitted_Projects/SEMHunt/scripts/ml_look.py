"""Metalens: first look. Overview of the lens and the test lattice; lattice at several magnifications."""
import sys, json, os
import numpy as np
sys.path.insert(0, "scripts")
from plab import PAGE, setup
from lab import preview
from semhunt.pagesim.page import PageSim
from semhunt.instrument import Limits, Tracked
from semhunt.trace import Trace
from semhunt.scope import Scope
from semhunt import physics as ph
out = "scratch/ml/look"
os.makedirs(out, exist_ok=True)
key = sys.argv[1] if len(sys.argv) > 1 else "patch-unetched"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
with PageSim(PAGE) as sim:
    ch = setup(sim, key, seed, **cfg)
    m = sim.metrics()
    print(json.dumps(m["truth"]))
    print(json.dumps(m.get("points", {}))[:500])
    print([ (d["id"], d["at"]) for d in m["defects"]])
    np.save(f"{out}/metrics_{key}_{seed}.npy", m, allow_pickle=True)
    t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
    sc = Scope(t, 1.0)
    for det in ("etd", "bse", "inlens"):
        sc.prepare(0, 0, 100, y=0.0, detector=det, spot=5, dwell=3e-6, hv=sc.quiet_hv(100, 5, 3e-6), contrast=25, brightness=0)
        f = sc.grab("overview")
        np.save(f"{out}/{key}_{seed}_{det}_m100.npy", f.img)
        preview(f.img, f"{out}/{key}_{seed}_{det}_m100.png")
        print(det, "pix", f.pix, "pct", np.percentile(f.img, [1, 50, 99]).round(0), f.meta)
