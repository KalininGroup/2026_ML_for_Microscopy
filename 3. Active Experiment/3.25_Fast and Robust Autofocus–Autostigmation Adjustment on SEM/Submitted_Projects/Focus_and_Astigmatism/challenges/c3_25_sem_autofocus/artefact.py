"""Is the centre image sharper than a smooth surface through its neighbours predicts (= acquired differently)?"""
import csv
import numpy as np
from spectra import COUNT, NR, NA
rows = []
for k in range(1, 41):
    v = f"vol_{k:02d}"; z = np.load(f"../../outputs/3.25/tables/{v}.npz"); P, real, half = z["P"], z["real"], z["half"]
    c = COUNT.reshape(NR, NA)[9:13]; F = np.log((P.reshape(*P.shape[:3], NR, NA)[..., 9:13, :] * c).sum((-1, -2)) / c.sum())
    m = half + 2; box = tuple(slice(a - 2, a + 3) for a in m); f = F[box].copy()
    g = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
    quad = lambda g: np.column_stack([np.ones(len(g)), g, g ** 2, g[:, [0]] * g[:, 1:], g[:, 1] * g[:, 2], g[:, [0]] * g[:, [1]] ** 2, g[:, [0]] * g[:, [2]] ** 2, g[:, [1]] * g[:, [2]] ** 2, (g ** 4), g[:, [0]]**2 * g[:, 1:]**2])
    keep = (g != 0).any(1); y = f.ravel(); A = quad(g); w, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    res = y - A @ w; sd = res[keep].std() * np.sqrt(keep.sum() / (keep.sum() - A.shape[1]))
    nb = [f[tuple(np.array([2, 2, 2]) + s * np.eye(3, dtype=int)[a])] for a in range(3) for s in (-1, 1)]
    r = list(csv.DictReader(open(f"../../data/3.25/x/{v}/dataset_labels.csv"))); o = [i for i, q in enumerate(r) if q["iz"] == q["ix"] == q["iy"] == "0"][0]
    second = np.sort(F[real.astype(bool)])[-2]
    rows.append((res[~keep][0] / sd, res[~keep][0], sd, f[2, 2, 2] - max(nb), o / len(r)))
    print(v, "centre excess %.1f sd (%.3f, sd %.3f) | drop to neighbours z-+ x-+ y-+ %s | margin over 2nd best %.3f | acquired at row %d/%d first %s" % (*rows[-1][:3], np.round(f[2, 2, 2] - np.array(nb), 2), f[2, 2, 2] - second, o, len(r), [r[0][q] for q in ("iz", "ix", "iy")]))
a = np.array(rows); print("median excess sd", np.median(a[:, 0]), "share>2sd", (a[:, 0] > 2).mean(), "median excess", np.median(a[:, 1]), "median sd", np.median(a[:, 2]))
