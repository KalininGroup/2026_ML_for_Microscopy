"""Front speeds in HH, and the same lamella test in the corrected DD series (it does not repeat)."""

import numpy as np

from lamella_lib import analyse, period

z = np.load("HH_cor.npz")
px = 10000 / 256
S = analyse(z["X"], z["H"].mean(0), z["t"], px, "HH")
o = period(z["H"].mean(0), px)
print(
    "HH lamella spacing nm quartiles",
    np.percentile(o[:, 0], [25, 50, 75]).round(0),
    "blocks",
    len(o),
    "search limits",
    (3 * px, 24 * px),
)
d = np.load("DD_fixed.npz")
r = np.load("DD_raw.npz")
s = slice(50, 76)
X = d["X"][s]
H = r["H"][s].mean(0) * 1e9
print("DD frames 50-75 V", d["V"][50], d["V"][60], d["V"][75])
analyse(X, H, d["t"][s], 4000 / 256, "DD corrected, 50-75")
o = period(H, 4000 / 256)
print("DD spacing nm", np.percentile(o[:, 0], [25, 50, 75]).round(0), len(o), "search limits", (3 * 15.6, 24 * 15.6))
