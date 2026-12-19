"""Relative waiting time of the front at each point (not an energy map)."""

from hybrid_model import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

S, _ = steps(C)
dt = np.diff(t)
R = np.zeros(S[0].shape)
for i in range(N - 1):
    f = S[i] & B & (edt(S[i]) <= 1.5)
    R[f] += dt[i] * np.exp(-9.6 / V[i + 1])
h = H.mean(0)
w = 246 * 10 / 256
e = [0, w, 0, w]
M = np.where(R > 0, np.log10(np.where(R > 0, R, 1)), np.nan)
plt.rcParams["font.size"] = 12
f, a = plt.subplots(figsize=(8, 6.8), constrained_layout=True)
a.imshow(h, cmap="gray", origin="lower", extent=e, vmin=np.percentile(h, 2), vmax=np.percentile(h, 98))
im = a.imshow(M, cmap="inferno", origin="lower", extent=e)
f.colorbar(im, ax=a, label="log10 effective waiting time (relative)", shrink=0.85)
a.set(title="HH: where the domain front gets stuck", xlabel="µm", ylabel="µm")
f.savefig("HH_resistance_map.png", dpi=110)
