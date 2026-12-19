"""Radial profiles of saved sweep frames -> npz of curves + plot."""
import sys, glob, json, subprocess
import numpy as np
sys.path.insert(0, "src")
from semhunt.solvers import _metalens as ml
D = "scratch/ml/sweep/" + sys.argv[1]
pat = sys.argv[2] if len(sys.argv) > 2 else "*"
out = D + "_" + (sys.argv[3] if len(sys.argv) > 3 else "prof")
curves = {}
for fn in sorted(glob.glob(f"{D}/{pat}.npz")):
    d = np.load(fn); tp = json.loads(str(d["truth"]))
    pr = ml.pillar_profile(list(d["imgs"]), float(d["metas"][0][2]))
    name = fn.split("/")[-1][:-4]
    curves[name] = np.c_[pr["r"], pr["p"]]
    print(name, "pitch", round(pr["pitch_um"], 5), "truth", tp["lattice_period"] * 1e6)
np.savez(out + ".npz", **curves)
subprocess.run(["uv", "run", "-q", "--no-project", "--with", "matplotlib", "--with", "numpy", "python", "scripts/ml_plot.py", out + ".npz", out + ".png"] + sys.argv[4:5])
