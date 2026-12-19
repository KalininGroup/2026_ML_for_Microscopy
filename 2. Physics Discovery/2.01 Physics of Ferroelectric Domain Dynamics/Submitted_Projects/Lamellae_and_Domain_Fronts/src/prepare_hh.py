"""Average HH from 512 to 256 pixels, crop the border and save the input of the front model."""

import numpy as np
from scipy.ndimage import median_filter as mf

d = np.load("HH_raw.npz")


def prepare(Z, scale):
    Z = Z.reshape(len(Z), 256, 2, 256, 2).mean((2, 4))
    return np.stack([z.T for z in Z])[:, 5:-5, 5:-5] * scale


X, Xt, H = prepare(d["X"], 1e12), prepare(d["Xt"], 1e12), prepare(d["H"], 1e9)
med = lambda Z: np.stack([mf(z, 3) for z in Z])
np.savez("HH_cor.npz", X=med(X), Xt=med(Xt), cor=X > 0, V=d["V"], t=d["t"] / 60, H=H)
print("trace/retrace disagreement, % of pixels:", (100 * ((X > 0) != (Xt > 0)).mean((1, 2))).round(1)[[0, 10, 20, 38]])
