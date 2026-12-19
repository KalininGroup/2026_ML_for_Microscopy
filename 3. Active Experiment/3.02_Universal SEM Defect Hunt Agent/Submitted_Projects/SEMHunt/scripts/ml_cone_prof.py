"""Fold lattice frames into one cell and print/plot the radial profiles."""
import sys, glob, math, re
import numpy as np
sys.path.insert(0, "src")
from semhunt.solvers import _metalens as ml
D = "scratch/ml/cone"
pat = sys.argv[1]; outpng = sys.argv[2]
curves = {}
for fn in sorted(glob.glob(f"{D}/{pat}.npy")):
    img = np.load(fn).astype(np.float64)
    tag = fn.split("/")[-1][:-4]
    pix = float(re.search(r"x(\d+)nm", tag).group(1)) * 1e-3
    pitch = float(re.search(r"_p([0-9.]+)_", tag).group(1))
    Pu, ou, _ = ml.lattice_axis(img.mean(0), 0.7 * pitch / pix, 1.3 * pitch / pix)
    Pv, ov, _ = ml.lattice_axis(img.mean(1), 0.7 * pitch / pix, 1.3 * pitch / pix)
    cell, cnt = ml.fold_cell(img, (Pu, Pv), (ou, ov))
    # pillar center = intensity-weighted? use symmetry: cell center is the fitted max of the fundamental
    h, w = cell.shape
    r, m, c = ml.radial_profile(cell, (w - 1) / 2, (h - 1) / 2, min(w, h) / 2, step=1.0)
    r_nm = r * 0.25 * pix * 1000
    curves[tag] = np.c_[r_nm, m]
    print(tag, "periods", round(Pu, 3), round(Pv, 3), "expected", round(pitch / pix, 3), "offsets", round(ou, 2), round(ov, 2))
np.savez(outpng.replace(".png", ".npz"), **curves)
import subprocess
subprocess.run(["uv", "run", "-q", "--no-project", "--with", "matplotlib", "--with", "numpy", "python", "scripts/ml_plot.py", outpng.replace(".png", ".npz"), outpng])
