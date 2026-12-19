# exp40 map over the parallax-corrected image: does the low-defocus region follow a foil?
# usage: python align/fig_height.py <NonFiltered .prz>
import sys; sys.path.insert(0, "align")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import exp37_wz_parallax as X, xcorr

B = X.binned()
m = np.asarray(B[80:120:4, 80:120:4]).sum((0, 1))
y, x = np.indices(m.shape); wd = m > 0.5 * m.max()
cen = ((x[wd].mean() + 0.5) * X.BIN - 0.5, (y[wd].mean() + 0.5) * X.BIN - 0.5); rad = np.sqrt(wd.sum() / np.pi) * X.BIN
V, th = X.virtual(B, cen, rad, slice(0, X.S), slice(0, X.S))
sh = np.load("align/results/exp37_shifts.npz")["sh_full"]
img = sum(xcorr.shift_image(v, s) for v, s in zip(V, sh))
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
for a, tag, name in ((ax[0], "", "unfiltered"), (ax[1], "_zlp", "energy-filtered")):
    C = np.load(f"align/results/exp40_height4{tag}.npz")["C1"]
    a.imshow(img, cmap="gray")
    a.imshow(np.kron(C, np.ones((50, 50))), cmap="coolwarm_r", alpha=0.35, vmin=45, vmax=70)
    for i in range(4):
        for j in range(4):
            a.text(j * 50 + 25, i * 50 + 25, f"{C[i, j]:.1f}", ha="center", va="center", fontsize=11, color="k",
                   bbox=dict(fc="w", alpha=0.6, lw=0))
    a.set_title(f"local defocus C1 (nm), {name} scan"); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig("align/results/fig_wz_height.png", dpi=120); print("saved")
