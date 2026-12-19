"""Refine Si positions on the raw image (Gaussian fit to the bright blob), then histogram frame-to-frame Si displacement
after local registration (median shift of C atoms 2.2-8 Å around). Real lattice jumps should show peaks near 1.4-1.6 / 2.5 Å."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from si_refine_lib import fit_blob, local_shift
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]
SI = []  # per frame: refined registered Si positions, CN
for t in range(len(F)):
    img = gaussian_filter(S[t], 0.7); si = np.where(cls[t] == 1)[0]; pos = []
    for i in si:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        x = np.r_[res[0] * PX, 1] @ to0[t]
        cn = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1; ctx = len(trees[t].query_ball_point(R[t][i], 3.2))
        pos.append((*x, cn, ctx))
    SI.append(np.array(pos))
def local(t, p, r=8.0): return local_shift(R, cls, trees, t, p, r)
D = {"3f": [], "edge": [], "4f+": []}
for t in range(len(F) - 1):
    if len(SI[t + 1]) == 0: continue
    tb = cKDTree(SI[t + 1][:, :2])
    for x, y, cn, ctx in SI[t]:
        sh = local(t, np.array([x, y]))
        if sh is None or len(trees[t + 1].query_ball_point(np.array([x, y]) + sh, 3.2)) < 6: continue
        k = "edge" if cn <= 2 else ("3f" if cn == 3 else "4f+")
        if k == "3f" and ctx < 10: continue  # embedded only
        D[k].append((t, tb.query(np.array([x, y]) + sh)[0]))
import pickle; pickle.dump(D, open("si_disp.pkl", "wb"))
bins = np.arange(0, 4.01, 0.1); fig, ax = plt.subplots(figsize=(6, 3.5))
for k, v in D.items():
    v = np.array(v)[:, 1]; ax.hist(np.clip(v, 0, 4), bins, histtype="step", label=f"{k} (n={len(v)})")
    print(k, len(v), "frac <0.5: %.2f, 0.5-1.1: %.2f, 1.1-1.9: %.2f, 1.9-2.9: %.2f, >2.9: %.2f" % tuple(np.histogram(v, [0, .5, 1.1, 1.9, 2.9, 99])[0] / len(v)))
for x in [1.42, 1.6, 2.46]: ax.axvline(x, c="gray", ls=":")
ax.set(xlabel="Si displacement to nearest Si in next frame (Å)", ylabel="count"); ax.legend(); plt.tight_layout(); plt.savefig("si_disp.png", dpi=110)
