"""Correct the DD phase offset and compare the starter-notebook curve before and after."""

import sys
import numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter as gf
from load_ibw import load, signed

D, M = load(sys.argv[1])
po = M.PhaseOffset.astype(float).values
V = M.TipVoltage.astype(float).values
t = (M.Seconds.astype(float) - float(M.Seconds[0])).values / 60
P = D["Pr"]
lo, hi = np.percentile(P, [5, 95])
thr = (lo + hi) / 2
naive = (P > thr).mean((1, 2))
X, _, ax = signed(D["Ar"], P)
sg = np.where(po == po[0], 1, -1)
Pc = (P + np.where(sg < 0, 180, 0)[:, None, None] + 90) % 360 - 90
fix = (Pc > thr).mean((1, 2))
print("thr", thr.round(1))
[print(i, V[i], "naive %.2f corrected %.2f" % (naive[i], fix[i])) for i in (50, 55, 56, 57, 58, 60, 65, 70, 75, 79)]
print(
    "max frame jump 56->57: naive %.2f corrected %.2f" % (naive[57] - naive[56], fix[57] - fix[56]),
    "frames affected",
    (sg < 0).sum(),
)
Xc = X * sg[:, None, None]
s = lambda z: gf(z, 1)[4:-4, 4:-4].ravel()
print(
    "corr 56-57 before %.2f after %.2f"
    % (np.corrcoef(s(X[56]), s(X[57]))[0, 1], np.corrcoef(s(Xc[56]), s(Xc[57]))[0, 1])
)
np.savez("DD_fixed.npz", X=Xc.astype(np.float32), V=V, t=t)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
f = plt.figure(figsize=(14, 5.1), constrained_layout=True)
g = f.add_gridspec(2, 3, height_ratios=[1.35, 1])
m = np.percentile(abs(X[56]), 99) * 1e12
for k, (Z, n) in enumerate(
    (
        (X[56], "Frame 56, phase offset +90°"),
        (X[57], "Frame 57, phase offset −90° (as recorded)"),
        (Xc[57], "Frame 57, corrected"),
    )
):
    a = f.add_subplot(g[0, k])
    im = a.imshow(Z * 1e12, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m, extent=[0, 4, 0, 4])
    a.set_title(n)
    a.set_xlabel("µm")
f.colorbar(im, ax=f.axes, label="signed response (pm)", shrink=0.8)
a = f.add_subplot(g[1, :])
a.plot(t, naive, "o-", ms=4, c="#d1495b", label="notebook method, as recorded")
a.plot(t, fix, "o-", ms=4, c="#2a78d6", label="same method, phase offset corrected")
a.axvline((t[56] + t[57]) / 2, c="#555", ls="--")
a.text((t[56] + t[57]) / 2 - 0.6, 0.5, "phase offset\n+90° to −90°", ha="right", va="center")
a.set(
    xlabel="time (min)", ylabel='"switched fraction"', title="DD: a recorded setting change reverses the last 23 frames"
)
a.legend(frameon=False, loc="upper left")
f.savefig("DD_summary.png", dpi=100)
