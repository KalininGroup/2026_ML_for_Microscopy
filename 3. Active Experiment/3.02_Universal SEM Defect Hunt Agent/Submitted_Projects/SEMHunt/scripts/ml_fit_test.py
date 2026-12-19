"""Fit saved sweep frames against a cone bank; print cone/radius errors."""
import sys, glob, json, math, time
import numpy as np
sys.path.insert(0, "src")
from semhunt.solvers import _metalens as ml
D = "scratch/ml/sweep/"
bankp = sys.argv[2] if len(sys.argv) > 2 else "src/semhunt/solvers/data/cone_bank.npz"
blur = len(sys.argv) > 3 and sys.argv[3] == "blur"
B = ml.ConeBank(bankp)
errs = []
for fn in sorted(glob.glob(D + sys.argv[1] + ".npz")):
    d = np.load(fn); tp = json.loads(str(d["truth"])); job = json.loads(str(d["job"]))
    t0 = time.time()
    pr = ml.pillar_profile(list(d["imgs"]), float(d["metas"][0][2]))
    fit = B.fit(pr["r"], pr["p"], pr["n"], pr["pitch_um"], blur=blur)
    dt = time.time() - t0
    c_true = math.degrees(tp["cone_angle"]); rad_true = tp["pillar_diameter"] * 1e6 / 2
    e = fit["cone"] / c_true - 1
    errs.append(e)
    print(f"{fn.split('/')[-1][:-4]:38s} cone {fit['cone']:6.3f}/{c_true:5.2f} ({e:+.4f}) rad {fit['rad']*1000:6.1f}/{rad_true*1000:6.1f} gain {fit['gain']:.3f} off {fit['offset']:8.1f} blur {fit['blur']:.2f} cost {fit['cost']:.3g} t {dt:.2f}s")
e = np.abs(errs)
print(f"n {len(e)} |rel err| median {np.median(e):.4f} p90 {np.percentile(e, 90):.4f} max {e.max():.4f}")
