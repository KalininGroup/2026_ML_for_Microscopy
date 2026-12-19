import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"
d = np.load(D + "data5.npz")
keys = ["s121_e0.0_a1.00_n512_t0.20_m", "s121_e0.0_a1.00_n512_t0.20_p", "s121_e10.0_a1.00_n512_t0.20_m", "s121_e-30.0_a0.15_n512_t0.20_m"]
fig, ax = plt.subplots(2, 2, figsize=(10, 10))
for a, k in zip(ax.ravel(), keys):
    im = d[k].astype(float)
    print(k, im.mean(), im.std(), np.percentile(im, [1, 99]))
    lo, hi = np.percentile(im, [1, 99])
    a.imshow(im, cmap="gray", vmin=lo, vmax=hi); a.set_title(k, fontsize=8)
fig.savefig(D + "view5.png", dpi=60)
