"""Morphometry of a basement-membrane mask: thickness from the grey-value profile, gaps, irregularity. All in nm.
1. Skeleton -> branches (skan), dead-end twigs < 250 nm cut, centre line smoothed (Gaussian, 40 nm).
2. The image is straightened along each centre line (+-250 nm normals). On each side the edge is the path of strongest outward
   change towards dark (lamina -> plasma membrane), found by dynamic programming (smooth offset, weak prior at the mask edge).
   thickness = left + right offset. A point is 'measured' if its edge contrast exceeds the noise on both sides, else NaN.
3. Gaps: pairs of branch ends that face each other (< 2 um apart, both tangents within 45 deg of the joining line).
   A gap is a CANDIDATE interruption: it can also be a missed detection, so mean model probability inside it is reported.
4. Irregularity: thickness CV, centre-line tortuosity over 1 um windows, number of thin (<60% of median) / thick (>160%) stretches.
Self-test on synthetic bands of known thickness: .venv/bin/python bm111/morph.py --selftest"""
import argparse, json, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skan import Skeleton
STEP = 4.0  # nm along the normal and along the path
def branches(mask, px, spur=250.):
    """Smooth the mask (20 nm), skeletonise, then repeatedly cut dead-end twigs < spur. Short pieces BETWEEN junctions are kept:
    dropping them used to lose most of the length on ragged predicted masks."""
    m = ndi.gaussian_filter(mask.astype(np.float32), 20 / px) > 0.5; lab, n = ndi.label(~m); holes = np.bincount(lab.ravel()) < (150 / px) ** 2; holes[0] = False
    sk = skeletonize(m | holes[lab])
    for _ in range(6):
        if sk.sum() < 5: return []
        S = Skeleton(sk); deg, PL = S.degrees, S.path_lengths(); cut = False; new = sk.copy()
        for k in range(S.n_paths):
            ix = S.path(k); e = (deg[ix[0]], deg[ix[-1]])
            if 1 not in e or PL[k] * px >= spur: continue
            c = S.path_coordinates(k).astype(int); keep = [c[j] for j, d in ((0, e[0]), (-1, e[1])) if d > 2]; new[tuple(c.T)] = False; cut = True
            for q in keep: new[tuple(q)] = True
        if not cut: break
        sk = skeletonize(new)
    if sk.sum() < 5: return []
    S = Skeleton(sk); deg = S.degrees; out = []
    for k in range(S.n_paths):
        c = S.path_coordinates(k).astype(float); ix = S.path(k); s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))] * px
        if s[-1] < (spur if 1 in (deg[ix[0]], deg[ix[-1]]) else 100.): continue
        u = np.arange(0, s[-1], STEP); c = np.stack([np.interp(u, s, c[:, j]) for j in (0, 1)], 1); c = ndi.gaussian_filter1d(c, 40 / STEP, axis=0, mode="nearest")
        out.append(dict(c=c, free=(deg[ix[0]] == 1, deg[ix[-1]] == 1)))
    return out
def dp(score, smooth):
    n, m = score.shape; C = np.full((n, m), -np.inf); B = np.zeros((n, m), int); C[0] = score[0]; R = 2
    for t in range(1, n):
        best, arg = np.full(m, -np.inf), np.zeros(m, int)
        for d in range(-R, R + 1):
            v = np.full(m, -np.inf); lo, hi = max(0, d), min(m, m + d); v[lo:hi] = C[t - 1, lo - d:hi - d] - smooth * d * d; w = v > best; best[w] = v[w]; arg[w] = np.arange(m)[w] - d
        C[t], B[t] = best + score[t], arg
    p = np.zeros(n, int); p[-1] = C[-1].argmax()
    for t in range(n - 1, 0, -1): p[t - 1] = B[t, p[t]]
    return p
def thickness(img, mask, c, px, reach=248.):
    t = np.gradient(c, axis=0); t = ndi.gaussian_filter1d(t, 10, axis=0, mode="nearest"); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    o = np.arange(-reach, reach + STEP, STEP); q = c[:, None] + nrm[:, None] * (o[None, :, None] / px)
    g = ndi.map_coordinates(ndi.gaussian_filter(img.astype(np.float32), 3 / px), q.transpose(2, 0, 1), order=1, mode="nearest"); g = ndi.gaussian_filter1d(g, 7, axis=0)
    mm = ndi.map_coordinates(mask.astype(np.float32), q.transpose(2, 0, 1), order=1) > 0.5; d = ndi.gaussian_filter1d(g, 1.2, axis=1, order=1); z = len(o) // 2; off = []
    sd = np.median(np.abs(d)) * 1.48 + 1e-6; ok = np.ones(len(c), bool); W = []
    for side in (1, -1):
        dd = (-d if side > 0 else d)[:, z::side][:, : z + 1]; m1 = mm[:, z::side][:, : z + 1]; w = np.argmin(m1, 1); w[m1.all(1)] = z; W.append(w * STEP)
        r = np.arange(dd.shape[1]); sc = dd / sd - ((r[None] - w[:, None]) * STEP / 45.) ** 2 / 2; sc[:, :2] = -50
        p = dp(sc, 0.3); v = dd[np.arange(len(p)), p]; ok &= ndi.uniform_filter1d(v, 18) > 1.0 * sd
        a, b, e = [dd[np.arange(len(p)), np.clip(p + k, 0, z)] for k in (-1, 0, 1)]; den = a - 2 * b + e; sub = np.where(den < -1e-6, 0.5 * (a - e) / np.where(den < -1e-6, den, 1), 0); off.append((p + np.clip(sub, -0.5, 0.5)) * STEP)
    th = off[0] + off[1]; e = 12; ok[:e] = ok[-e:] = False
    return np.where(ok, th, np.nan), W[0] + W[1], off, nrm
def gaps(br, px, prob=None, maxd=2000.):
    E = []
    for k, b in enumerate(br):
        c = b["c"]; n = min(50, len(c) - 1)
        for e, (p, q) in enumerate(((c[0], c[n]), (c[-1], c[-1 - n]))):
            if b["free"][e]: E.append((k, p, (p - q) / (np.linalg.norm(p - q) + 1e-9)))
    C = []
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            v = E[j][1] - E[i][1]; d = np.linalg.norm(v) * px
            if d > maxd or d < 1: continue
            v = v / np.linalg.norm(v)
            if E[i][2] @ v > 0.7 and -(E[j][2] @ v) > 0.7: C.append((d, i, j))
    used, G = set(), []
    for d, i, j in sorted(C):
        if i in used or j in used: continue
        used |= {i, j}; a, b = E[i][1], E[j][1]; g = dict(gap_nm=round(float(d)), a=a.tolist(), b=b.tolist())
        if prob is not None: L = np.linspace(a, b, 50); g["mean_prob"] = round(float(ndi.map_coordinates(prob.astype(np.float32), L.T, order=1).mean()), 3)
        G.append(g)
    return G
def runs(x): return int((np.diff(np.r_[0, x.astype(int)]) == 1).sum())
def measure(img, mask, px, prob=None):
    br = branches(mask, px); T, M, tor, L = [], [], [], 0.
    for b in br:
        b["t"], b["w"], b["off"], b["n"] = thickness(img, mask, b["c"], px); T.append(b["t"]); M.append(b["w"]); L += len(b["c"]) * STEP; n = int(1000 / STEP)
        if len(b["c"]) > n: tor.append(n * STEP / (np.linalg.norm(b["c"][n:] - b["c"][:-n], axis=1) * px + 1e-6))
    if not br: return dict(length_um=0.), br, []
    t, w = np.concatenate(T), np.concatenate(M); G = gaps(br, px, prob); v = t[~np.isnan(t)]; md = np.median(v) if len(v) else np.nan
    f = lambda x: None if not np.isfinite(x) else round(float(x), 3); gl = sum(g["gap_nm"] for g in G) / 1000
    s = dict(length_um=f(L / 1000), branches=len(br), measured_frac=f(np.mean(~np.isnan(t))), thick_median_nm=f(md), thick_p10_nm=f(np.percentile(v, 10)) if len(v) else None, thick_p90_nm=f(np.percentile(v, 90)) if len(v) else None,
             thick_cv=f(v.std() / v.mean()) if len(v) else None, mask_width_median_nm=f(np.median(w)), gaps=len(G), gap_total_um=f(gl), continuity=f(L / 1000 / (L / 1000 + gl)), gaps_per_10um=f(len(G) / (L / 1e4)),
             tortuosity=f(np.median(np.concatenate(tor))) if tor else None, thin_stretches=sum(runs(np.nan_to_num(b["t"], nan=md) < 0.6 * md) for b in br), thick_stretches=sum(runs(np.nan_to_num(b["t"], nan=md) > 1.6 * md) for b in br))
    return s, br, G
def synth(th, px, noise, rng, n=900, brush=1.0):
    """Wavy grey band of thickness th nm between two 12 nm dark lines, textured tissue outside; mask width = brush x th."""
    y, x = np.mgrid[:n, :n] * px; A, lam = rng.uniform(50, 250), rng.uniform(2000, 5000); ph = rng.uniform(0, 6.28); yc = n * px / 2 + A * np.sin(2 * np.pi * x / lam + ph)
    d = np.abs(y - yc) * np.cos(np.arctan(A * 2 * np.pi / lam * np.cos(2 * np.pi * x / lam + ph))); tex = ndi.gaussian_filter(rng.normal(size=(n, n)), 40 / px); tex = 22 * tex / tex.std()
    im = np.where(d < th / 2, 150, 160 + tex); im[(d >= th / 2) & (d < th / 2 + 14)] = 85; im = ndi.gaussian_filter(im, 4 / px) + rng.normal(0, noise, (n, n)); return np.clip(im, 0, 255), d < brush * th / 2
if __name__ == "__main__" and "--selftest" in sys.argv:
    rng = np.random.default_rng(0); R = []
    for px in (3.377, 5.51, 15.61):
        for noise in (8, 20):
            for brush in (0.7, 1.0, 1.4):
                E, W, K = [], [], []
                for th in (60, 80, 110, 150, 200):
                    im, m = synth(th, px, noise, rng, brush=brush, n=min(900, int(5000 / px))); s, _, _ = measure(im, m, px); K.append(s.get("measured_frac") or 0)
                    if s.get("thick_median_nm"): E.append(s["thick_median_nm"] - th); W.append(s["mask_width_median_nm"] - th)
                r = dict(px=px, noise=noise, brush=brush, bias_nm=round(float(np.mean(E)), 1), mae_nm=round(float(np.mean(np.abs(E))), 1), mask_width_mae_nm=round(float(np.mean(np.abs(W))), 1), measured=round(float(np.mean(K)), 2)); R.append(r); print(r, flush=True)
    from common import B; json.dump(R, open(B / "out/morph_selftest.json", "w"), indent=1)
