"""Figure for confidence.py."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("conf.npz")
r, y, m, s0, h = [d[k] for k in ("r", "y", "m", "s0", "h")]
ci = d["ci"][:, 0]
E = [0, 246 * 10 / 256] * 2
e = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001])
k = np.digitize(r, e) - 1
pm = [r[k == i].mean() for i in range(6)]
ob = np.array([y[k == i].mean() for i in range(6)])
o = np.argsort(r)
rk = np.empty(len(r))
from_ = __import__("scipy.stats", fromlist=["rankdata"]).rankdata(r)
n1 = y.sum()
auc = (from_[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
print("AUC %.2f" % auc)
plt.rcParams.update({"font.size": 12})
f, a = plt.subplots(1, 3, figsize=(17, 5.6), constrained_layout=True, width_ratios=[1, 1, 0.95])
lo, hi = np.percentile(h, [2, 98])
bg = dict(cmap="gray", origin="lower", extent=E, vmin=lo - 0.3 * (hi - lo), vmax=hi + 0.8 * (hi - lo))
R = np.full(m.shape, np.nan)
R[m] = r
O = np.full(m.shape, np.nan)
O[m] = y
for x, Z, t in ((a[0], R, "Model: chance of switching by frame 38"), (a[1], O, "What happened (yellow: switched)")):
    x.imshow(h, **bg)
    im = x.imshow(Z, cmap="viridis", origin="lower", extent=E, vmin=0, vmax=1)
    x.set(title=t, xlabel="µm", xlim=(0, 8.6), ylim=(1, 9.6))
f.colorbar(im, ax=a[:2], shrink=0.8, label="probability")
x = a[2]
x.plot([0, 1], [0, 1], "--", c="#888")
x.errorbar(pm, ob, yerr=[np.maximum(ob - ci[0], 0), np.maximum(ci[1] - ob, 0)], fmt="o-", c="#2a78d6", capsize=4)
x.text(0.36, 0.42, "perfect", color="#666", rotation=40)
x.set(
    xlabel="probability given by the model",
    ylabel="share that really switched",
    title="The model is somewhat overconfident",
    xlim=(0, 1),
    ylim=(0, 1),
    aspect="equal",
)
x.spines[["top", "right"]].set_visible(False)
f.savefig("HH_confidence.png", dpi=100)
print(np.round(pm, 2), ob.round(2), ci.round(2).tolist())
