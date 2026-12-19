"""Skipped lines, two questions on the 126 practice holes of this kind (truth known). python lines.py      (no GPU needed; a few minutes)
1. Plain linear and cubic interpolation from line to line, column by column: what a microscopist would try first. Error as share of the range of the image, as in evaluate.py.
2. Can the too small std be corrected? One factor for each hole type and image set, the smallest that brings the mean coverage of the other four groups of images to 90 %, tested on the
   group left out. Needs practice.npz (learn.py prepare). Nothing here changes the fills that we sent."""
import numpy as np
from scipy.interpolate import CubicSpline
from common import KINDS, SETS, crps, load
from evaluate import best_factor
from learn import FOLDS, Practice
from scipy.stats import norm


def lines(z, miss, kind):
    """Missing pixels from the known ones of the same column."""
    out = z.copy(); y = np.arange(len(z))
    for j in range(z.shape[1]):
        k = ~miss[:, j]
        if k.all() or k.sum() < 4: continue
        v = np.interp(y, y[k], z[k, j])
        if kind == "cubic": v = np.where((y >= y[k][0]) & (y <= y[k][-1]), CubicSpline(y[k], z[k, j])(y), v)
        out[miss[:, j], j] = v[miss[:, j]]
    return out


if __name__ == "__main__":
    p = Practice(load()); use = np.flatnonzero(np.isin(p.host, ["lakes", "blobs", "random_lines"])); Q = norm.ppf(.95); rms = lambda e: np.sqrt(np.mean(e ** 2)); E, S, err = {}, {}, {}
    for i in use:
        t = (p.x[i] - p.c[i]) / p.s[i]; s = p.score[i]; E[i] = np.abs(t - p.gm[i])[s] / p.range[i]; S[i] = p.gs[i][s].astype(float) / p.range[i]
        if p.kind[i] == "scan_lines": err[i] = [rms((t - lines(p.z[i].astype(float), p.miss[i], k))[s]) / p.range[i] for k in ("linear", "cubic")] + [rms(E[i])]
    print(len(err), "practice holes of skipped lines, RMS error as share of the range"); print(f"{'':15s}{'holes':>6s}{'linear':>9s}{'cubic':>9s}{'ours':>9s}  ours against linear;  holes where ours is better")
    M = []
    for d in SETS:
        v = np.array([err[i] for i in err if p.set[i] == d]); m = v.mean(0); M.append(m); print(f"{d:15s}{len(v):6d}" + "".join(f"{a:9.4f}" for a in m) + f"  {m[2] / m[0] - 1:+.1%}  {np.mean(v[:, 2] < v[:, 0]):.0%}")
    m = np.mean(M, 0); print(f"{'mean of sets':21s}" + "".join(f"{a:9.4f}" for a in m) + f"  {m[2] / m[0] - 1:+.1%}")

    cover = lambda i, g: np.mean(E[i] <= Q * g * S[i]); G = np.geomspace(.5, 4, 60); C = {i: np.array([cover(i, g) for g in G]) for i in use}; now, new = {}, {}
    for k in KINDS:
        for f in range(FOLDS):
            J = [i for i in use if p.kind[i] == k and p.fold[i] != f]; g0 = best_factor([(E[i], S[i]) for i in J])
            for i in use:
                if p.kind[i] != k or p.fold[i] != f: continue
                c = np.mean([C[j] for j in J if p.set[j] == p.set[i]], 0); g = G[min(np.searchsorted(c, .9), len(G) - 1)]; now[i], new[i] = ((cover(i, a), crps(E[i], a * S[i]).mean()) for a in (g0, g))
    cell = lambda R, k, q: np.mean([np.mean([R[i][q] for i in use if p.kind[i] == k and p.set[i] == d]) for d in SETS])
    print("\nstd correction on practice holes, now -> corrected. Coverage of the 90 % interval; holes with less than 80 % inside; CRPS")
    for k in KINDS: low = [np.mean([R[i][0] < .8 for i in use if p.kind[i] == k]) for R in (now, new)]; print(f"{k:15s} coverage {cell(now, k, 0):.1%} -> {cell(new, k, 0):.1%}   low {low[0]:.0%} -> {low[1]:.0%}   CRPS {cell(now, k, 1):.4f} -> {cell(new, k, 1):.4f}")
    print(f"all types       low {np.mean([now[i][0] < .8 for i in use]):.0%} -> {np.mean([new[i][0] < .8 for i in use]):.0%}   CRPS {np.mean([cell(now, k, 1) for k in KINDS]):.4f} -> {np.mean([cell(new, k, 1) for k in KINDS]):.4f}")
    for d in SETS: print(f"skipped lines, {d:14s} coverage", " -> ".join(f"{np.mean([R[i][0] for i in use if p.kind[i] == 'scan_lines' and p.set[i] == d]):.1%}" for R in (now, new)))
