"""Separate real Si jumps from single-frame artefacts with the time lag. A real jump persists, so the fraction of Si
no longer at their site grows with the number of frames skipped; a distorted frame, a missed Si or a bad local
registration adds the same spurious fraction at every lag.
For every 3-fold embedded Si in frame t and lag k = 1..KMAX: local shift t -> t+k directly (median shift of the C atoms
within 8 A, one refinement), displaced = no Si within 1.1 A of the shifted site in frame t+k.
Model: P_k = eps + (1 - eps) * (1 - sum_n Poisson(n; k*lam) * r_n), with r_n the return probability of an n-step walk
on the honeycomb lattice (1, 0, 1/3, 0, 5/27, 0, 31/243), lam = -ln(1 - p), p = true jump probability per frame,
eps = spurious displaced fraction (lag-independent). Errors: bootstrap over blocks of 4 start frames.
Also: P_1 split by the global quality of the frame pair (matched fraction of all atoms), which does not select on
the surroundings of the individual Si. MH3_DATA / cwd as for the other scripts. -> si_lag_check.json"""
import json, sys, numpy as np
from math import factorial
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from si_refine_lib import fit_blob
from common import load, PX
KMAX = 4; RN = [1, 0, 1 / 3, 0, 5 / 27, 0, 31 / 243]
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; NT = len(F)
def lshift(t, k, p, r=8.0):
    a = R[t]; idx = [i for i in trees[t].query_ball_point(p, r) if cls[t][i] == 0 and np.hypot(*(a[i] - p)) > 2.2]
    if len(idx) < 8: return None, np.nan
    dd, j = trees[t + k].query(a[idx]); ok = dd < 1.0
    if ok.sum() < 8: return None, np.nan
    sh = np.median(R[t + k][j[ok]] - a[idx][ok], 0)
    dd, j = trees[t + k].query(a[idx] + sh); ok = dd < 0.5
    if ok.sum() >= 8: sh = sh + np.median(R[t + k][j[ok]] - (a[idx][ok] + sh), 0)
    return sh, float((trees[t + k].query(a[idx] + sh)[0] < 0.4).mean())
SI = []
for t in range(NT):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        emb = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1 == 3 and len(trees[t].query_ball_point(R[t][i], 3.2)) >= 10
        pos.append(((np.r_[res[0] * PX, 1] @ to0[t])[:2], emb))
    SI.append(pos)
sit = [cKDTree(np.array([p[0] for p in s])) if s else None for s in SI]
Q = []  # global quality of frame pair t -> t+1: fraction of all atoms with a partner within 0.4 A (after the median shift)
for t in range(NT - 1):
    dd, j = trees[t + 1].query(R[t]); sh = np.median((R[t + 1][j] - R[t])[dd < 1.0], 0); Q.append(float((trees[t + 1].query(R[t] + sh)[0] < 0.4).mean()))
rows = []  # t, k, displaced (0/1), distance, local match
for t in range(NT - 1):
    for xy, emb in SI[t]:
        if not emb: continue
        for k in range(1, KMAX + 1):
            if t + k >= NT or sit[t + k] is None: continue
            sh, m = lshift(t, k, xy)
            if sh is None or len(trees[t + k].query_ball_point(xy + sh, 3.2)) < 6: continue
            dd = sit[t + k].query(xy + sh)[0]; rows.append((t, k, float(dd > 1.1), dd, m))
A = np.array(rows)
def stay(k, lam): return sum(np.exp(-k * lam) * (k * lam) ** n / factorial(n) * r for n, r in enumerate(RN))
def fit(A, free_eps=True):
    Pk = np.array([A[A[:, 1] == k, 2].mean() for k in range(1, KMAX + 1)]); nk = np.array([(A[:, 1] == k).sum() for k in range(1, KMAX + 1)])
    best = (1e9, 0, 0)
    for eps in (np.arange(0, 0.3001, 0.005) if free_eps else [0.0]):
        for p in np.arange(0.005, 0.4001, 0.0025):
            lam = -np.log(1 - p); mod = np.array([eps + (1 - eps) * (1 - stay(k, lam)) for k in range(1, KMAX + 1)])
            c = (((Pk - mod) ** 2) * nk / np.clip(mod * (1 - mod), 1e-3, None)).sum()
            if c < best[0]: best = (c, p, eps)
    return Pk, nk, best
Pk, nk, (chi, p, eps) = fit(A); _, _, (chi0, p0, _) = fit(A, False)
rng = np.random.default_rng(0); bl = np.arange(0, NT, 4); bs = []
for _ in range(300):
    pick = rng.choice(bl, len(bl)); B = np.vstack([A[(A[:, 0] >= b) & (A[:, 0] < b + 4)] for b in pick])
    if all((B[:, 1] == k).sum() > 20 for k in range(1, KMAX + 1)): bs.append(fit(B)[2][1:])
bs = np.array(bs); ci = lambda x: np.percentile(x, [16, 84]).round(3).tolist()
print("lag k:           ", list(range(1, KMAX + 1))); print("n:               ", nk.tolist()); print("displaced P_k:   ", Pk.round(3).tolist())
print("median local match per lag:", [round(float(np.nanmedian(A[A[:, 1] == k, 4])), 2) for k in range(1, KMAX + 1)])
print(f"fit with spurious offset: p = {p:.3f} {ci(bs[:, 0])}, eps = {eps:.3f} {ci(bs[:, 1])}, chi2 = {chi:.2f}")
print(f"fit without offset:       p = {p0:.3f}, chi2 = {chi0:.2f}")
lam = -np.log(1 - p); print("model P_k:       ", [round(eps + (1 - eps) * (1 - stay(k, lam)), 3) for k in range(1, KMAX + 1)])
a1 = A[A[:, 1] == 1]; q = np.array([Q[int(t)] for t in a1[:, 0]]); cut = np.percentile(Q, [33.3, 66.7]); qs = {}
for lab, s in (("worst third of frame pairs", q < cut[0]), ("middle third", (q >= cut[0]) & (q < cut[1])), ("best third", q >= cut[1])):
    qs[lab] = dict(n=int(s.sum()), p=float(a1[s, 2].mean())); print(f"P_1, {lab}: n = {s.sum()}, p = {a1[s, 2].mean():.3f}")
print("global match per frame pair: min %.2f median %.2f max %.2f" % (min(Q), np.median(Q), max(Q)))
json.dump(dict(k=list(range(1, KMAX + 1)), n=nk.tolist(), P=Pk.tolist(), p=p, p68=ci(bs[:, 0]), eps=eps, eps68=ci(bs[:, 1]), chi2=chi,
               p_no_offset=p0, chi2_no_offset=chi0, P1_by_frame_quality=qs, Q=Q), open("si_lag_check.json", "w"), indent=1)
