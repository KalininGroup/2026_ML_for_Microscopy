"""Challenge 3.9, evidence through the kit only. python audit.py  -> printed tables and phase.png
1. The phase that off-axis holography measures on the SAME gold particle, at several magnifications.   3. The "new" specimen is always the same one."""
import json, subprocess, sys
import numpy as np
K = "../../ext/TEM-view-hackathon-2026"; TV = "../../ext/TEM-view"; sys.path.insert(0, K + "/kit")
import temview_kit as tk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
A = np.array(json.loads(subprocess.run(["node", "gold_column.mjs", str(Path(TV).resolve())], capture_output=True, text=True, check=True).stdout)); t = tk.connect()
SIG, V0 = 7.288e-4, 47.878 * 4 * 10.58 / 4.078 ** 3        # rad/(V A) at 200 kV; mean inner potential of gold from tabulated scattering factors (reference.py), V
near = np.hypot(A[:, 0], A[:, 1]) < 30; print("gold thickness within 3 nm of the centre: %s A" % (np.quantile(A[near, 2], [0, .5, 1]).round(1) if near.any() else "none"))
print("mean inner potential of gold from tabulated factors %.1f V -> %.3f rad per nm" % (V0, SIG * V0 * 10))
def grid(m, px): n = m.shape[0]; c = (np.arange(n) + .5 - n / 2) * px; return np.meshgrid(c, c)
from scipy.spatial import cKDTree
T = cKDTree(A[:, :2]); rows, P = [], {}
for f in (10, 15, 20, 30, 40, 60, 80):
    t.set(mode="oah", specimen="au", kV=200, fov_nm=f); t.set(defocus_nm=0); a = t.acquire(); p, px = a.arrays["phase"].astype(float), a.calibration["pixel_A"]; X, Y = grid(p, px); q = np.c_[X.ravel(), Y.ravel()]; d, i = T.query(q); L = A[i, 2].reshape(p.shape)
    z = (np.abs(X) < 45) & (np.abs(Y) < 45); gold = z & (d.reshape(p.shape) < 1.5) & (np.hypot(X, Y) < 45); off = z & (d.reshape(p.shape) > 8); P[f] = (p, px)
    rows.append((f, px, a.calibration["resolution_A"], p[gold].mean() if gold.any() else np.nan, p[off].mean() if off.any() else np.nan, L[gold].mean() if gold.any() else np.nan)); print("field %3d nm  pixel %.2f A  resolution %.1f A | mean phase on gold %+.3f rad, beside it %+.3f, difference %+.3f | gold there %.0f A thick: expected about %+.2f" % (*rows[-1][:5], rows[-1][3] - rows[-1][4], rows[-1][5], SIG * V0 * rows[-1][5]), flush=True)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
for x, f in zip(ax, (10, 20, 40, 80)): p, px = P[f]; h = p.shape[0] * px / 20; im = x.imshow(p - np.median(p), extent=(-h, h, h, -h), cmap="viridis"); x.set_xlim(-5, 5); x.set_ylim(5, -5); x.set_title(f"field of view {f} nm"); x.set_xlabel("nm"); plt.colorbar(im, ax=x, shrink=.8)
fig.suptitle("The same gold particle on carbon, window of 10 nm: phase (rad) reported by off-axis holography at four magnifications"); plt.tight_layout(); plt.savefig("phase.png", dpi=110)
def film(): t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20); t.set(defocus_nm=-100); return t.acquire()["image"].astype(float)
a = film(); t.fresh_specimen(); b = film(); t = tk.connect(); c = film(); print("\nnoise-free image before and after fresh_specimen(): largest difference %.2g; in a newly started microscope: %.2g (image s.d. %.3f)" % (abs(a - b).max(), abs(a - c).max(), a.std()))
