"""Repeat the lamella test in CC.

Window rule: the only run of at least 15 consecutive changes in CC that PFM Guard leaves unflagged.
The test is repeated with other choices of the zero level, because CC has a bias-dependent background.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter as gf

from lamella_lib import analyse

report = pd.read_csv("CC_report.csv")
clean = (~report.background & ~report.inversion).values
edges = np.flatnonzero(np.diff(np.r_[0, clean.astype(int), 0]))
runs = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 15]
print("unflagged runs of at least 15 changes:", runs)
d = np.load("CC_raw.npz")
px = 4000 / 256
for a, b in runs:
    X, H, t = d["X"][a : b + 1], d["H"][a : b + 1].mean(0) * 1e9, d["t"][a : b + 1] / 60
    typical = np.median(abs(X))
    for shift in (0, -0.2, 0.2):
        analyse(X - shift * typical, H, t, px, f"CC frames {a}-{b}, zero level moved by {shift} of typical signal")
    smooth = np.stack([gf(x, 1) for x in X])
    up, down = (smooth > 0).all(0), (smooth < 0).all(0)
    level = np.array([(x[up].mean() + x[down].mean()) / 2 for x in X])
    analyse(X - level[:, None, None], H, t, px, f"CC frames {a}-{b}, levelled with pixels that never change sign")
