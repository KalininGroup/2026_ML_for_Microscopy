"""Which acquisitions respond to which parameter? Relative L2 change of each noise-free dataset for one-at-a-time perturbations."""
import numpy as np, sys
sys.path.insert(0, "c1_twin")
import synth
b = synth.base_profile(); b0 = synth.render(b)
pert = {"CsUnc": 1.6, "Cc": 2.0, "dE": 1.0, "convTEM": 0.12, "magCal": 1.03, "camLCal": 1.03, "ellip": 0.02, "ellipAng": 30,
        "sourceSize": 1.0, "scanAspect": 1.02, "scanShear": 1.5}
for k, v in pert.items():
    p = dict(b); p[k] = v
    if k == "ellipAng": p["ellip"] = 0.02
    r = synth.render(p)
    print(k, v, {m: round(float(np.linalg.norm(r[m] - b0[m]) / np.linalg.norm(b0[m] - b0[m].mean())), 4) for m in r})
