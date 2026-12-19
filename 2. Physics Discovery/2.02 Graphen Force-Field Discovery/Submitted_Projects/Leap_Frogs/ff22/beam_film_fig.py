"""Figure for the summary: the movie region (frames 1 and 25) next to frame 25 of the beam-driven MD started from it
(edge run, repeat 3), as a STEM-like image and as ball-and-stick. Same image model and drawing as beam_md_viz.py.
-> beam_film_paper.png"""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from ase.io import read
from ase.neighborlist import neighbor_list
from common import load, PX

SRC, TF = "beam_film/beam_md_v2_film_edge_s3.extxyz", 25
fr = read(SRC, ":"); a = fr[TF]; L = a.cell.diagonal()[:2]; nx, ny = int(L[0] / PX), int(L[1] / PX); rng = np.random.default_rng(0)
ORANGE, RED = "#f2a600", "#e03131"; sym = np.array(a.get_chemical_symbols()); q = a.positions[:, :2] % L
S, F = load(); mp = np.load("film_start_map.npz"); to0 = np.load("track.npz", allow_pickle=True)["to0"]
g0 = np.stack([mp["row_A"], mp["col_A"]], -1); gt = cKDTree(g0.reshape(-1, 2))
def film(t):
    M = to0[t]; g = (g0 - M[2]) @ np.linalg.inv(M[:2]); img = map_coordinates(S[t].astype(float), [g[..., 0] / PX, g[..., 1] / PX], order=1, cval=np.nan)
    si = F[t][F[t][:, 2] == 1][:, :2] * PX; dd, k = gt.query(np.c_[si, np.ones(len(si))] @ M); k = k[dd < 0.3]
    return img, np.c_[(k % g0.shape[1] + 0.5) * PX, (k // g0.shape[1] + 0.5) * PX]
def stem(a):
    xs, ys = (np.arange(nx) + 0.5) * PX, (np.arange(ny) + 0.5) * PX; img = np.zeros((ny, nx)); Z = {"C": 6 ** 1.7, "Si": 14 ** 1.7}
    for (x, y), s in zip(a.positions[:, :2] % L, a.get_chemical_symbols()):
        for dx in (-L[0], 0, L[0]):
            for dy in (-L[1], 0, L[1]):
                X, Y = x + dx, y + dy
                if -3 < X < L[0] + 3 and -3 < Y < L[1] + 3: img += Z[s] * np.outer(np.exp(-0.5 * ((ys - Y) / 0.45) ** 2), np.exp(-0.5 * ((xs - X) / 0.45) ** 2))
    return rng.poisson(img / Z["C"] * 6.0 + 4.0).astype(float)
def balls(ax, xy, r, col, light, z):
    for off, rr, fc, al, ec in ((0, 1.0, col, 1, "#16181c"), (0.22, 0.62, light, 0.6, "none"), (0.36, 0.22, "white", 0.85, "none")):
        ax.add_collection(PatchCollection([Circle((x - off * r, y + off * r), rr * r) for x, y in xy], facecolor=fc, edgecolor=ec, linewidth=0.3, alpha=al, zorder=z + off))

fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.98), dpi=400); fig.subplots_adjust(0.003, 0.005, 0.997, 0.905, 0.02)
f0, s0 = film(0); f1, s1 = film(TF - 1); lo, hi = np.nanpercentile(f0, [1, 99.7]); im = stem(a); slo, shi = np.percentile(im, [1, 99.7])
for ax, img, si in ((axs[0], f0, s0), (axs[1], f1, s1)):
    ax.imshow(np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0, 1), cmap="gray", origin="lower", extent=(0, L[0], 0, L[1]), interpolation="nearest")
    ax.scatter(si[:, 0], si[:, 1], s=38, facecolors="none", edgecolors=ORANGE, linewidths=0.8)
axs[2].imshow(np.clip((im - slo) / (shi - slo), 0, 1), cmap="gray", origin="lower", extent=(0, L[0], 0, L[1]), interpolation="nearest")
axs[2].scatter(q[sym == "Si", 0], q[sym == "Si", 1], s=38, facecolors="none", edgecolors=ORANGE, linewidths=0.8)
ax = axs[3]; ax.set_facecolor("#f4f5f7"); i, j, D = neighbor_list("ijD", a, 2.3); d = np.linalg.norm(D, axis=1)
ok = d < np.where((sym[i] == "Si") | (sym[j] == "Si"), 2.3, 1.85); i, j, D = i[ok], j[ok], D[ok]; nb = np.bincount(i, minlength=len(a))
seg = np.stack([q[i], q[i] + D[:, :2]], axis=1); bb = ax.get_window_extent(); pt = min(bb.width / L[0], bb.height / L[1]) * 72 / fig.dpi
ax.add_collection(LineCollection(seg, colors="#16181c", linewidths=0.30 * pt, zorder=1)); ax.add_collection(LineCollection(seg, colors="#b9bec6", linewidths=0.15 * pt, zorder=1.1))
c = sym == "C"; balls(ax, q[c & (nb >= 3)], 0.36, "#565c66", "#8d949f", 3); balls(ax, q[c & (nb < 3)], 0.36, RED, "#ff8787", 4); balls(ax, q[~c], 0.6, ORANGE, "#ffd66b", 5)
for ax, t in zip(axs, ("(a) movie, frame 1 (start)", f"(b) movie, frame {TF}", f"(c) simulation, frame {TF}", "(d) the same, ball-and-stick")):
    ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7, pad=2)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.savefig("beam_film_paper.png"); print("wrote beam_film_paper.png")
