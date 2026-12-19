"""Path of the front from smoothed arrival times (illustrative)."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from front_model import *
from scipy.ndimage import map_coordinates as mc, label

S, T = steps(C)
h = H.mean(0)
sw = S[0] & ~S[-1] & B
L, n = label(sw)
sz = np.bincount(L.ravel())
sw &= sz[L] >= 150
tm = np.where(sw, t[np.clip(T, 0, N - 1)], 0.0)
w = gf(sw.astype(float), 2.5)
A = gf(tm, 2.5) / np.maximum(w, 1e-6)  # arrival time, smoothed inside the switched area only
gy, gx = np.gradient(A)
g = np.hypot(gx, gy) + 1e-9
ux, uy = gx / g, gy / g
rng = np.random.default_rng(1)
yy, xx = np.where(sw)
used = np.zeros(sw.shape, bool)
lines = []
for k in rng.permutation(len(yy)):
    y0, x0 = yy[k], xx[k]
    if used[max(y0 - 2, 0) : y0 + 3, max(x0 - 2, 0) : x0 + 3].any():
        continue
    parts = []
    for sgn in (-1, 1):
        p = [(y0, x0)]
        y, x = float(y0), float(x0)
        for _ in range(300):
            v = mc(uy, [[y], [x]], order=1)[0], mc(ux, [[y], [x]], order=1)[0]
            y += sgn * 0.5 * v[0]
            x += sgn * 0.5 * v[1]
            i, j = int(round(y)), int(round(x))
            if not (0 <= i < 246 and 0 <= j < 246) or not sw[i, j] or (len(p) > 6 and used[i, j]):
                break
            p.append((y, x))
        parts.append(p)
    q = np.array(parts[0][::-1] + parts[1][1:])
    if len(q) < 14:
        continue
    lines.append(q)
    used[q[:, 0].round().astype(int), q[:, 1].round().astype(int)] = 1
px = 10 / 256
seg = []
tt = []
for q in lines:
    a = mc(A, q.T, order=1)
    s = np.stack([q[:-1, ::-1], q[1:, ::-1]], 1) * px
    seg.append(s)
    tt.append(a[1:])
seg = np.concatenate(seg)
tt = np.concatenate(tt)
print("streamlines", len(lines), "segments", len(seg))
E_ = [0, 246 * px] * 2
lo, hi = np.percentile(h, [2, 98])
plt.rcParams["font.size"] = 12


def base():
    f, a = plt.subplots(figsize=(8, 6.9), constrained_layout=True)
    a.imshow(h, cmap="gray", origin="lower", extent=E_, vmin=lo - 0.25 * (hi - lo), vmax=hi + 0.6 * (hi - lo))
    a.set(xlabel="µm", ylabel="µm", xlim=E_[:2], ylim=E_[:2])
    a.contour((S[-1] & B).astype(float), levels=[0.5], colors="w", linewidths=1.3, extent=E_)
    c = LineCollection(seg, cmap="plasma", linewidths=1.5)
    c.set_array(tt)
    c.set_clim(0, 224)
    a.add_collection(c)
    f.colorbar(c, ax=a, label="time the front arrived (min)", shrink=0.85)
    return f, a, c


f, a, c = base()
a.set_title("HH: path of the domain front")
f.savefig("HH_front_flow.png", dpi=120)
plt.close(f)
f, a, c = base()
ti = a.set_title("")
o = np.argsort(tt)
ss, st = seg[o], tt[o]


def up(k):
    m = min(k * 4, 224)
    n = np.searchsorted(st, m, "right")
    c.set_segments(ss[:n])
    c.set_array(st[:n])
    age = m - st[:n]
    c.set_linewidths(np.where(age < 12, 3.2, 1.2))
    ti.set_text(f"HH: path of the domain front   {m} min, {V[np.searchsorted(t,m).clip(0,N-1)]:+.1f} V")
    return (c,)


FuncAnimation(f, up, frames=66).save("HH_front_flow.gif", writer=PillowWriter(fps=12), dpi=75)
