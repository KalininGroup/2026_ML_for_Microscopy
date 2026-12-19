"""Figure for the summary: angle dependence, HH forecast and measurement."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A, d = np.load("angles.npz"), np.load("conf.npz")
r, y, m, h = d["r"], d["y"], d["m"], d["h"]
size = 246 * 10 / 256
lo, hi = np.percentile(h, [2, 98])
plt.rcParams.update({"font.size": 17})
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.2), constrained_layout=True, width_ratios=[1.25, 1, 1])
for k, c, n in (
    ("HH", "#eda100", "HH, positive bias"),
    ("CC", "#2a78d6", "CC, positive bias"),
    ("DD", "#d1495b", "DD, negative bias"),
):
    p, low, high = A[k]
    ax[0].errorbar(A["mid"], p, yerr=[p - low, high - p], fmt="o-", c=c, capsize=4, lw=2, label=n)
ax[0].set(
    xlabel="angle to the lamellae (degrees)", ylabel="advance probability", ylim=(0, 0.72), title="CC and DD: same area"
)
ax[0].legend(frameon=False, fontsize=15, loc="upper right", labelspacing=0.2)
ax[0].spines[["top", "right"]].set_visible(False)
for a, q, title in ((ax[1], r, "HH forecast, frame 38"), (ax[2], y, "HH measured, frame 38")):
    a.imshow(
        h, cmap="gray", origin="lower", extent=[0, size, 0, size], vmin=lo - 0.25 * (hi - lo), vmax=hi + 0.6 * (hi - lo)
    )
    Z = np.full(m.shape, np.nan)
    Z[m] = q
    im = a.imshow(Z, cmap="viridis", origin="lower", extent=[0, size, 0, size], vmin=0, vmax=1)
    a.set(title=title, xlabel="µm", xlim=(0, 8.6), ylim=(3.4, 9.4))
fig.colorbar(im, ax=ax[2], shrink=0.85, label="switching probability")
fig.savefig("HH_summary.png", dpi=110)
