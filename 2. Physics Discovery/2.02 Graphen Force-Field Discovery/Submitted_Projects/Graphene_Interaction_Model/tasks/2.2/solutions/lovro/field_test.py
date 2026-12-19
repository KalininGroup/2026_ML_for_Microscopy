"""2.2 diagnostic: are frame-to-frame displacements a smooth field (scan distortion / drift) or atom-by-atom motion,
and are they bounded (vibration about a site) or growing (diffusion)? Uses motion_test.links (0.7 A mutual NN).
Run: python field_test.py -> field.json"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from motion_test import links, S, D
HERE = Path(__file__).resolve().parent
C = np.load(D / "3DStack13-1-coord.npy", allow_pickle=True).item(); F = [np.asarray(C[f], float) for f in sorted(C)]
bins = np.array([0, 2, 4, 8, 16, 32, 64]) * 1.0                       # A
cor = np.zeros(len(bins) - 1); cnt = np.zeros(len(bins) - 1); smooth_share = []
for t in range(len(F) - 1):
    ia, jb = links(F[t], F[t + 1]); p = F[t][ia, :2] * S; d = (F[t + 1][jb, :2] - F[t][ia, :2]) * S; d = d - np.median(d, 0)
    pr = cKDTree(p).query_pairs(bins[-1], output_type="ndarray"); r = np.linalg.norm(p[pr[:, 0]] - p[pr[:, 1]], axis=1)
    dot = (d[pr[:, 0]] * d[pr[:, 1]]).sum(1) / (d ** 2).sum(1).mean()
    k = np.digitize(r, bins) - 1; np.add.at(cor, k, dot); np.add.at(cnt, k, 1)
    # share of displacement variance explained by a smooth field: average of neighbours within 8 A (excluding self)
    nb = cKDTree(p).query_ball_point(p, 8.0)
    sm = np.array([d[[j for j in n if j != i]].mean(0) if len(n) > 1 else [0, 0] for i, n in enumerate(nb)])
    smooth_share.append(1 - ((d - sm) ** 2).sum() / (d ** 2).sum())
cor /= np.maximum(cnt, 1)
# chain links into tracks and measure mean squared displacement vs lag (global drift removed per pair)
tracks = {i: [(0, F[0][i, :2])] for i in range(len(F[0]))}; cur = {i: i for i in range(len(F[0]))}
off = np.zeros(2)
for t in range(len(F) - 1):
    ia, jb = links(F[t], F[t + 1]); m = dict(zip(ia, jb)); off = off + np.median(F[t + 1][jb, :2] - F[t][ia, :2], 0)
    new = {}
    for tid, i in cur.items():
        if i in m: new[tid] = m[i]; tracks[tid].append((t + 1, F[t + 1][m[i], :2] - off))
    cur = new
msd = {}
for lag in (1, 2, 3, 5, 10, 20):
    v = [np.sum((np.array(tr[n + lag][1]) - np.array(tr[n][1])) ** 2) for tr in tracks.values() for n in range(len(tr) - lag)
         if tr[n + lag][0] - tr[n][0] == lag]
    msd[lag] = (float(np.mean(v)) * S * S, len(v))
lens = [len(tr) for tr in tracks.values()]
print("displacement correlation vs pair distance (A):", ", ".join("%g-%g: %.3f" % (bins[i], bins[i + 1], cor[i]) for i in range(len(cor))))
print("variance share explained by an 8 A neighbour-average field: median %.2f (range %.2f-%.2f)" % (np.median(smooth_share), min(smooth_share), max(smooth_share)))
print("tracks from frame 0: %d; still linked at frame 10: %d, 49: %d" % (len(lens), sum(l > 10 for l in lens), sum(l == 50 for l in lens)))
print("MSD (A^2) vs lag:", ", ".join("%d: %.3f (n %d)" % (k, v[0], v[1]) for k, v in msd.items()))
json.dump(dict(corr_bins_A=bins.tolist(), corr=cor.tolist(), smooth_share=smooth_share, msd={str(k): v for k, v in msd.items()}), open(HERE / "field.json", "w"), indent=1)
