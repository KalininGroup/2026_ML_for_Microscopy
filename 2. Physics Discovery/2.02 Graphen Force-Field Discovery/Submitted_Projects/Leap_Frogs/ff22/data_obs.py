"""Fit targets from the STEM data: projected Si-C/C-C ratio for 3-fold Si and C-C strain vs distance from Si,
strain relative to the far field (8-12 Å). Errors: block bootstrap over frames (blocks of 5, frames are correlated)."""
import numpy as np, json
from scipy.spatial import cKDTree
from common import load, PX

BINS = np.array([0, 3.5, 5.0, 6.5, 8.0, 12.0])  # after the topological first shell (C1-C2 bonds)
RB = 1.9
S, F = load()

def per_frame(t):
    xy = F[t][:, :2] * PX; cl = F[t][:, 2].astype(int); tr = cKDTree(xy)
    pairs = np.array(sorted(tr.query_pairs(RB)))
    cc = pairs[(cl[pairs[:, 0]] == 0) & (cl[pairs[:, 1]] == 0)]
    L = np.linalg.norm(xy[cc[:, 0]] - xy[cc[:, 1]], axis=1); mid = 0.5 * (xy[cc[:, 0]] + xy[cc[:, 1]])
    si = np.where(cl == 1)[0]; dother = cKDTree(xy[si]).query(mid)[0] if len(si) else None
    sic = []; sums = np.zeros((len(BINS), 2))
    for k in si:
        nb = [n for n in tr.query_ball_point(xy[k], RB) if n != k and cl[n] == 0]
        if len(nb) != 3: continue
        sic += list(np.linalg.norm(xy[nb] - xy[k], axis=1))
        dm = np.linalg.norm(mid - xy[k], axis=1); use = dm <= dother + 1e-9
        shell1 = np.isin(cc[:, 0], nb) | np.isin(cc[:, 1], nb)
        sel = L[use & shell1]; sums[0] += (sel.sum(), len(sel))
        b = np.digitize(dm[use & ~shell1], BINS) - 1
        for q in range(len(BINS) - 1):
            sel = L[use & ~shell1][b == q]; sums[q + 1] += (sel.sum(), len(sel))
    return np.median(L), np.array(sic), sums, L

def observables(frames):
    cc, sic, sums = [], [], np.zeros((len(BINS), 2))
    for t in frames:
        c, s, m, L = per_frame(t); cc.append(L); sic.append(s); sums += m
    cc0 = np.median(np.concatenate(cc)); mean = sums[:, 0] / sums[:, 1]
    return np.r_[np.median(np.concatenate(sic)) / cc0, (mean[:-1] / mean[-1] - 1) * 100]

def with_errors(frames, nboot=300, block=5, seed=0):
    frames = np.array(list(frames)); rng = np.random.default_rng(seed)
    blocks = [frames[i:i + block] for i in range(0, len(frames), block)]
    val = observables(frames)
    boot = [observables(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])) for _ in range(nboot)]
    return val, np.std(boot, 0)

if __name__ == "__main__":
    names = ["ratio_SiC_CC", "strain_C1-C2"] + [f"strain_{BINS[i]:g}-{BINS[i+1]:g}" for i in range(len(BINS) - 2)]
    out = {}
    for tag, fr in [("train", range(40)), ("test", range(40, 50))]:
        v, e = with_errors(fr, nboot=200 if tag == "train" else 100)
        out[tag] = {"names": names, "value": v.tolist(), "err": e.tolist()}
        print(tag); [print(f"  {n:14s} {a:+.3f} ± {b:.3f}") for n, a, b in zip(names, v, e)]
    json.dump(out, open("data_obs.json", "w"), indent=1)
