"""Detector v3: 12 named features per pixel + small transparent model + continuity post-processing.

Usage (from 1.11-membrane/):
  python detector_v3.py features   # dense feature maps for TRAIN + synthetic (cached)
  python detector_v3.py phase1     # leave-one-image-out CV on TRAIN, freeze to detector_frozen.json
  python detector_v3.py phase2     # frozen detector on the 2-D synthetic image
  python detector_v3.py phase3     # ONCE: TEST images (refuses if phase 2 false share > 50%)

Detection scale: every image resampled to 5.51 nm (anti-aliased). SEPARATION
for reporting is always measured at native pixel size by separation.py, never here.

Deviations from the spec, decided before any result:
  - scikit-learn is not installed; logistic regression (L2, balanced weights) and a
    depth-4 Gini tree are implemented below in numpy (~60 lines), not imported.
  - feature 12 (line width) is the half-depth width of each dark line on the
    1-px-smoothed profile at the best direction, not a Gaussian fit (a fit per
    pixel on ~4 million pixels is too slow).
  - feature 5 (local background median, +/-150 nm) is computed on a 4x-binned image.
  - "separation varies by less than 40 nm along a piece" = interquartile range < 40 nm.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.morphology import skeletonize, disk
from skimage.transform import rescale
from scipy.spatial import cKDTree

from detector import HALF_NM, LEFT, RIGHT, CENTRE, SEP_RANGE, N_DIR, score_points, dice
from separation import noise_px
from profile_all import CASES, load
from profile_check import OUT

# ---------------------------------------------------------------- fixed before any result
TRAIN = ["TEM 11", "TEM 17", "TEM 26", "TEM 28", "TEM 38"]
TEST = ["TEM 39", "TEM 44", "TEM 46"]
EXCLUDED = {"TEM 05": "15.61 nm pixels: the two-line signature is not visible (22% readable)",
            "SEM 0031": "SBF-SEM: 0 of 200 profiles readable, noise ~5x TEM"}
DET_PX = 5.51
POS_NM, NEG_NM, MIN_SPACING_NM, N_NEG = 20, 300, 50, 20000
FOUND_NM, FALSE_NM = 40, 100
MIN_LEN_NM, SEP_OK, SEP_IQR_MAX = 500, (60, 200), 40
THRESHOLDS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
FALSE_MAX, FOUND_MIN = 0.30, 0.50          # rule A for choosing the threshold on TRAIN CV
PASS_DICE_FRAC, PASS_FALSE = 0.5, 0.30     # pre-registered pass rule on TEST
FEATURES = ["score_best", "sep_nm", "asym_abs_log", "centre_minus_bg_sigma", "bg_median",
            "texture_sd_100nm", "dir_turn_deg_200nm", "run_length_nm", "sep_sd_run_nm",
            "curvature_per_nm", "score_cross45", "line_width_nm"]
CACHE = OUT / "detector_v3_cache"
CACHE.mkdir(exist_ok=True)
RNG = np.random.default_rng(3)
SEP_IMG = None  # per-image mask-measured SEPARATION (ceiling only), filled in main


# ---------------------------------------------------------------- scale
def to_det(img, mask, px):
    f = px / DET_PX
    if abs(f - 1) < 1e-3:
        return img.astype(np.float32), (mask if mask is None else mask.astype(bool)), px
    im = rescale(img, f, order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)
    mk = None if mask is None else rescale(mask.astype(float), f, order=1, anti_aliasing=False) > 0.5
    return im, mk, px * img.shape[0] / im.shape[0]


# ---------------------------------------------------------------- dense features
def score_all_dirs(img, px, sig, r, c):
    """Same profile logic as detector.score_points, but keeps every direction and the depths."""
    n = int(round(HALF_NM / px))
    t = np.arange(-n, n + 1, dtype=float)
    tn = t * px
    iL = np.flatnonzero((tn >= LEFT[0]) & (tn <= LEFT[1]))
    iR = np.flatnonzero((tn >= RIGHT[0]) & (tn <= RIGHT[1]))
    iC = np.flatnonzero(np.abs(tn) <= CENTRE)
    N = len(r)
    S = np.zeros((N_DIR, N), np.float32)
    best = dict(sep=np.zeros(N, np.float32), dL=np.zeros(N, np.float32), dR=np.zeros(N, np.float32),
                cen=np.zeros(N, np.float32), wid=np.zeros(N, np.float32))
    bdir = np.zeros(N, np.int8)
    bs = np.full(N, -1.0, np.float32)
    CH = 40000
    for k, a in enumerate(np.arange(N_DIR) * np.pi / N_DIR):
        nr, nc = np.sin(a), np.cos(a)
        for s0 in range(0, N, CH):
            sl = slice(s0, s0 + CH)
            rr = r[sl, None] + t[None, :] * nr
            cc = c[sl, None] + t[None, :] * nc
            P = ndi.map_coordinates(img, [rr.ravel(), cc.ravel()], order=1,
                                    mode="nearest").reshape(rr.shape)
            P = ndi.gaussian_filter1d(P, 1.0, axis=1)
            ar = np.arange(len(P))
            jL = np.argmin(P[:, iL], 1); jR = np.argmin(P[:, iR], 1)
            vL, vR = P[ar, iL[jL]], P[ar, iR[jR]]
            cen = P[:, iC].max(1)
            sep = tn[iR[jR]] - tn[iL[jL]]
            dL, dR = cen - vL, cen - vR
            sc = np.minimum(dL, dR) / sig
            ok = ((jL > 0) & (jL < len(iL) - 1) & (jR > 0) & (jR < len(iR) - 1)
                  & (sep >= SEP_RANGE[0]) & (sep <= SEP_RANGE[1]))
            sc = np.where(ok, sc, 0)
            S[k, sl] = sc
            upd = sc > bs[sl]
            if upd.any():
                # half-depth width of each dark line on this smoothed profile
                wid = np.zeros(len(P), np.float32)
                for jj, v, d in ((iL[jL], vL, dL), (iR[jR], vR, dR)):
                    lev = v + d / 2
                    w = np.ones(len(P))
                    for side in (-1, 1):
                        alive = np.ones(len(P), bool)
                        for st in range(1, 25):
                            q = np.clip(jj + side * st, 0, P.shape[1] - 1)
                            alive &= P[ar, q] <= lev
                            w += alive
                    wid += 0.5 * w * px
                idx = np.flatnonzero(upd) + s0
                u = upd
                bs[idx] = sc[u]; bdir[idx] = k
                best["sep"][idx] = sep[u]; best["dL"][idx] = dL[u]; best["dR"][idx] = dR[u]
                best["cen"][idx] = cen[u]; best["wid"][idx] = wid[u]
    return S, bs, bdir, best


def dense_features(img, px):
    t0 = time.time()
    H, W = img.shape
    sig = noise_px(img)
    m = int(np.ceil(HALF_NM / px)) + 1
    valid = np.zeros((H, W), bool); valid[m:H - m, m:W - m] = True
    rr, cc = np.nonzero(valid)
    S, bs, bdir, best = score_all_dirs(img, px, sig, rr.astype(float), cc.astype(float))
    # check against detector.score_points on a random subset
    sub = RNG.choice(len(rr), 2000, replace=False)
    ref, _, _ = score_points(img, px, sig, rr[sub].astype(float), cc[sub].astype(float))
    assert np.allclose(ref, bs[sub], atol=1e-4), "score differs from detector.score_points"
    # score at a direction >= 45 deg from the best (circular index distance >= 3 of 12)
    kk = np.arange(N_DIR)[:, None]
    dk = np.abs(kk - bdir[None, :].astype(int)) % N_DIR
    dk = np.minimum(dk, N_DIR - dk)
    cross45 = np.where(dk >= 3, S, 0).max(0)
    del S

    def full(v, fill=0.0):
        A = np.full((H, W), fill, np.float32); A[rr, cc] = v; return A
    score = full(bs); sep = full(best["sep"]); dirm = full(bdir.astype(np.float32), -1)
    dL = np.clip(full(best["dL"]), 0.1, None); dR = np.clip(full(best["dR"]), 0.1, None)
    # 5: background median +/-150 nm (on 4x binned image)
    b = 4
    sm = img[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).mean((1, 3))
    bgs = ndi.median_filter(sm, size=int(round(300 / (px * b))) | 1)
    bg = ndi.zoom(bgs, (H / bgs.shape[0], W / bgs.shape[1]), order=1)[:H, :W]
    bg = np.pad(bg, ((0, H - bg.shape[0]), (0, W - bg.shape[1])), mode="edge")
    # 6: texture SD in a 100 nm disk
    k = disk(int(round(50 / px))).astype(np.float32); k /= k.sum()
    mu = fftconvolve(img, k, mode="same"); mu2 = fftconvolve(img * img, k, mode="same")
    tex = np.sqrt(np.clip(mu2 - mu * mu, 0, None))
    # ridges: score >= 2 and a local max across the line (along the best profile direction)
    ang = dirm * np.pi / N_DIR
    nr, nc = np.sin(ang), np.cos(ang)
    R0, C0 = np.mgrid[0:H, 0:W].astype(np.float32)
    s_p = ndi.map_coordinates(score, [R0 + nr, C0 + nc], order=1, mode="nearest")
    s_m = ndi.map_coordinates(score, [R0 - nr, C0 - nc], order=1, mode="nearest")
    ridge = (score >= 2) & (score >= s_p) & (score >= s_m) & valid
    del s_p, s_m, R0, C0
    lab, nlab = ndi.label(ridge, structure=np.ones((3, 3)))
    idxs = np.arange(1, nlab + 1)
    run_len = np.r_[0, ndi.sum(ridge, lab, idxs) * px]
    sep_sd = np.r_[0, ndi.standard_deviation(sep, lab, idxs)]
    # 7: turning of the best direction over 200 nm along the ridge (circular SD, deg)
    win = int(round(200 / px)) | 1
    w = ridge.astype(np.float32)
    ws = ndi.uniform_filter(w, win)
    cx = ndi.uniform_filter(w * np.cos(2 * ang), win); sx = ndi.uniform_filter(w * np.sin(2 * ang), win)
    Rr = np.clip(np.hypot(cx, sx) / np.maximum(ws, 1e-6), 1e-6, 1)
    turn = np.degrees(np.sqrt(-2 * np.log(Rr)) / 2)
    # 10: curvature of the ridge from its own geometry (structure tensor, 50 nm), 1/nm
    gs = 50 / px
    gy, gx = np.gradient(ndi.gaussian_filter(w, 1.0))
    Jxx = ndi.gaussian_filter(gx * gx, gs); Jyy = ndi.gaussian_filter(gy * gy, gs)
    Jxy = ndi.gaussian_filter(gx * gy, gs)
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2       # tangent angle
    u, v = np.cos(2 * th), np.sin(2 * th)
    uy, ux = np.gradient(u); vy, vx = np.gradient(v)
    tx, ty = np.cos(th), np.sin(th)
    curv = 0.5 * np.hypot(tx * ux + ty * uy, tx * vx + ty * vy) / px
    # ridge-based features at every pixel = value at the nearest ridge pixel
    if ridge.any():
        _, (ir, ic) = ndi.distance_transform_edt(~ridge, return_indices=True)
    else:
        ir, ic = np.zeros((H, W), int), np.zeros((H, W), int)
    L = lab[ir, ic]
    F = np.stack([score, sep, np.abs(np.log(dL / dR)), (full(best["cen"]) - bg) / sig, bg, tex,
                  turn[ir, ic], run_len[L], sep_sd[L], curv[ir, ic], full(cross45),
                  full(best["wid"])]).astype(np.float32)
    F[:, ~valid] = np.nan
    return F, sig, time.time() - t0


def get_features(name, img, px):
    fn = CACHE / f"{name.replace(' ', '_')}.npz"
    if fn.exists():
        z = np.load(fn)
        return z["F"].astype(np.float32), float(z["sig"]), float(z["t"])
    F, sig, t = dense_features(img, px)
    np.savez(fn, F=F.astype(np.float16), sig=sig, t=t)
    return F, sig, t


# ---------------------------------------------------------------- data
def load_case(name):
    case = [c for c in CASES if c[0] == name][0]
    mask, img, _, px = load(case[1], case[2])
    img5, mask5, px5 = to_det(img, mask, px)
    return img5, mask5, px5, px


def load_synth(px_native):
    img = np.load(OUT / f"synth_image_{px_native}.npy").astype(np.float32)
    img5, _, px5 = to_det(img, None, px_native)
    return img5, px5


def sample_points(mask5, valid, px):
    """Positives within 20 nm of the mask skeleton, negatives > 300 nm from the mask;
    both on a 50 nm grid with a random offset, so no two points are closer than 50 nm."""
    sk = skeletonize(mask5)
    d_sk = ndi.distance_transform_edt(~sk) * px
    d_mk = ndi.distance_transform_edt(~mask5) * px
    g = int(round(MIN_SPACING_NM / px))
    o = RNG.integers(0, g, 2)
    grid = np.zeros_like(mask5)
    grid[o[0]::g, o[1]::g] = True
    pos = np.argwhere(grid & valid & (d_sk <= POS_NM))
    neg = np.argwhere(grid & valid & (d_mk > NEG_NM))
    if len(neg) > N_NEG:
        neg = neg[RNG.choice(len(neg), N_NEG, replace=False)]
    # positives on a 50 nm grid lie only where the grid crosses the 40 nm wide strip;
    # add all strip pixels thinned to >= 50 nm along the skeleton instead
    sk_pts = np.argwhere(sk & valid)
    keep, tree_pts = [], []
    if len(sk_pts):
        order = RNG.permutation(len(sk_pts))
        occ = {}
        for i in order:
            key = tuple(sk_pts[i] // g)
            ok = True
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = occ.get((key[0] + dy, key[1] + dx))
                    if q is not None and np.hypot(*(sk_pts[i] - q)) * px < MIN_SPACING_NM:
                        ok = False
            if ok:
                occ[key] = sk_pts[i]; keep.append(sk_pts[i])
    pos = np.array(keep) if keep else pos
    return pos, neg


# ---------------------------------------------------------------- models (numpy)
class Logistic:
    def fit(self, X, y, lam=1.0):
        from scipy.optimize import minimize
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

        def f(b):
            z = Z @ b
            p = 1 / (1 + np.exp(-z))
            l = np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * lam * np.sum(b[1:] ** 2)
            g = Z.T @ (w * (p - y)); g[1:] += lam * b[1:]
            return l, g
        self.b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def proba(self, X):
        z = self.b[0] + ((X - self.mu) / self.sd) @ self.b[1:]
        return 1 / (1 + np.exp(-np.clip(z, -50, 50)))

    def text(self):
        o = np.argsort(-np.abs(self.b[1:]))
        return [f"{FEATURES[i]:24s} {self.b[1 + i]:+.3f}" for i in o] + [f"{'intercept':24s} {self.b[0]:+.3f}"]


class Tree:
    def fit(self, X, y, depth=4, min_leaf=50):
        w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        self.root = self._grow(X, y, w, depth, min_leaf)
        return self

    def _grow(self, X, y, w, depth, min_leaf):
        p = np.sum(w * y) / np.sum(w)
        node = dict(p=p, n=len(y))
        if depth == 0 or len(y) < 2 * min_leaf or p in (0, 1):
            return node
        best = None
        for j in range(X.shape[1]):
            qs = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, 49)))
            for q in qs:
                L = X[:, j] <= q
                if L.sum() < min_leaf or (~L).sum() < min_leaf:
                    continue
                g = 0
                for M in (L, ~L):
                    wm = w[M].sum(); pm = np.sum(w[M] * y[M]) / wm
                    g += wm * 2 * pm * (1 - pm)
                if best is None or g < best[0]:
                    best = (g, j, q, L)
        if best is None:
            return node
        _, j, q, L = best
        node.update(j=j, q=q, l=self._grow(X[L], y[L], w[L], depth - 1, min_leaf),
                    r=self._grow(X[~L], y[~L], w[~L], depth - 1, min_leaf))
        return node

    def proba(self, X):
        out = np.empty(len(X))
        stack = [(self.root, np.arange(len(X)))]
        while stack:
            nd, ix = stack.pop()
            if "j" not in nd:
                out[ix] = nd["p"]; continue
            L = X[ix, nd["j"]] <= nd["q"]
            stack += [(nd["l"], ix[L]), (nd["r"], ix[~L])]
        return out

    def text(self, nd=None, ind=0):
        nd = self.root if nd is None else nd
        if "j" not in nd:
            return [" " * ind + f"leaf: P(membrane)={nd['p']:.3f}  n={nd['n']}"]
        return ([" " * ind + f"if {FEATURES[nd['j']]} <= {nd['q']:.4g}:"] + self.text(nd["l"], ind + 4)
                + [" " * ind + "else:"] + self.text(nd["r"], ind + 4))

    def to_json(self, nd=None):
        nd = self.root if nd is None else nd
        if "j" not in nd:
            return {"p": nd["p"]}
        return {"j": int(nd["j"]), "q": float(nd["q"]), "l": self.to_json(nd["l"]), "r": self.to_json(nd["r"])}


def prob_map(model, F):
    H, W = F.shape[1:]
    X = F.reshape(len(FEATURES), -1).T
    ok = np.all(np.isfinite(X), 1)
    p = np.zeros(H * W)
    p[ok] = model.proba(X[ok])
    return p.reshape(H, W)


# ---------------------------------------------------------------- post-processing (constraint b)
def postprocess(p, sepm, thr, px):
    det = ndi.binary_closing(p >= thr, structure=disk(2))
    skel = skeletonize(det)
    lab, n = ndi.label(skel, structure=np.ones((3, 3)))
    if n == 0:
        return skel, np.zeros_like(skel)
    sep_s = ndi.maximum_filter(np.where(p >= thr, sepm, 0), size=5)
    keep = np.zeros(n + 1, bool)
    idx = ndi.value_indices(lab)
    for i, ix in idx.items():
        if i == 0 or len(ix[0]) * px < MIN_LEN_NM:
            continue
        s = sep_s[ix]; s = s[s > 0]
        if len(s) < 3:
            continue
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        keep[i] = SEP_OK[0] <= med <= SEP_OK[1] and (q3 - q1) < SEP_IQR_MAX
    sk = keep[lab]
    band = np.zeros_like(sk)
    rad = np.clip(np.round(sep_s / 2 / px), 1, None).astype(int)
    for rv in np.unique(rad[sk]):
        band |= ndi.binary_dilation(sk & (rad == rv), structure=disk(int(rv)))
    return sk, band


def band_from_skeleton(sk, sep_nm, px):
    return ndi.binary_dilation(sk, structure=disk(max(1, int(round(sep_nm / 2 / px)))))


def metrics_real(sk, band, mask5, px, ceiling):
    msk = skeletonize(mask5)
    d_det = ndi.distance_transform_edt(~sk) * px if sk.any() else np.full(sk.shape, np.inf)
    found = float(np.mean(d_det[msk] <= FOUND_NM)) if msk.any() else np.nan
    d_mask = ndi.distance_transform_edt(~mask5) * px
    tot = sk.sum() * px
    fl = (sk & (d_mask > FALSE_NM)).sum() * px
    dc = dice(band, mask5)
    return dict(found=found, false_share=fl / tot if tot else np.nan, false_um=fl / 1000,
                total_um=tot / 1000, dice=dc, ceiling=ceiling, dice_frac=dc / ceiling)


def ceiling_for(name, mask5, px):
    return dice(band_from_skeleton(skeletonize(mask5), SEP_IMG[name], px), mask5)


# ---------------------------------------------------------------- phases
def cmd_features():
    for name in TRAIN:
        img5, mask5, px5, _ = load_case(name)
        _, _, t = get_features(name, img5, px5)
        print(f"{name}: {img5.shape}, px {px5:.3f}, features {t:.0f} s")
    for pxn in (3.38, 5.51):
        img5, px5 = load_synth(pxn)
        _, _, t = get_features(f"synth_{pxn}", img5, px5)
        print(f"synth {pxn}: {img5.shape}, px {px5:.3f}, features {t:.0f} s")


def train_rows():
    rows = []
    for name in TRAIN:
        img5, mask5, px5, _ = load_case(name)
        F, _, _ = get_features(name, img5, px5)
        valid = np.all(np.isfinite(F), 0)
        pos, neg = sample_points(mask5, valid, px5)
        for lab_, pts in ((1, pos), (0, neg)):
            X = F[:, pts[:, 0], pts[:, 1]].T
            d = pd.DataFrame(X, columns=FEATURES)
            d.insert(0, "label", lab_); d.insert(0, "row", pts[:, 0]); d.insert(1, "col", pts[:, 1])
            d.insert(0, "image", name)
            rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D.to_csv(OUT / "detector_features_train.csv", index=False)
    return D


def cmd_phase1():
    t0 = time.time()
    fn = OUT / "detector_features_train.csv"
    D = pd.read_csv(fn) if fn.exists() else train_rows()
    print(f"training points: {int((D.label == 1).sum())} positive, {int((D.label == 0).sum())} negative")
    trade = []
    for held in TRAIN:
        tr = D[D.image != held]
        X, y = tr[FEATURES].values, tr.label.values
        img5, mask5, px5, _ = load_case(held)
        F, _, _ = get_features(held, img5, px5)
        ceil = ceiling_for(held, mask5, px5)
        for mname, M in (("logistic", Logistic().fit(X, y)), ("tree", Tree().fit(X, y))):
            p = prob_map(M, F)
            for thr in THRESHOLDS:
                sk, band = postprocess(p, F[1], thr, px5)
                m = metrics_real(sk, band, mask5, px5, ceil)
                trade.append(dict(stage="train_cv", model=mname, image=held, threshold=thr, **m))
    T = pd.DataFrame(trade)
    # pooled over held-out images: found = mean, false = summed lengths, dice_frac = mean
    G = T.groupby(["model", "threshold"]).agg(found=("found", "mean"), false_um=("false_um", "sum"),
                                               total_um=("total_um", "sum"), dice=("dice", "mean"),
                                               dice_frac=("dice_frac", "mean")).reset_index()
    G["false_share"] = G.false_um / G.total_um.replace(0, np.nan)
    G["image"] = "pooled"; G["stage"] = "train_cv"
    out = pd.concat([T, G], ignore_index=True)
    out.to_csv(OUT / "detector_v3_tradeoff.csv", index=False)
    # rule A
    ok = G[(G.false_share <= FALSE_MAX) & G.total_um.gt(0)]
    if len(ok):
        ch = ok.sort_values("dice_frac", ascending=False).iloc[0]; how = "best Dice/ceiling with false <= 30%"
    else:
        ok2 = G[G.found >= FOUND_MIN]
        ch = (ok2 if len(ok2) else G).sort_values("false_share").iloc[0]
        how = "no threshold reached false <= 30%; lowest false share with found >= 50%"
    mname, thr = ch.model, float(ch.threshold)
    X, y = D[FEATURES].values, D.label.values
    LR, TR = Logistic().fit(X, y), Tree().fit(X, y)
    ceils = {}
    for name in TRAIN:
        img5, mask5, px5, _ = load_case(name)
        ceils[name] = ceiling_for(name, mask5, px5)
    frozen = dict(train=TRAIN, test=TEST, excluded=EXCLUDED, det_px=DET_PX, features=FEATURES,
                  model=mname, threshold=thr, threshold_rule=how,
                  cv=dict(found=float(ch.found), false_share=float(ch.false_share),
                          dice=float(ch.dice), dice_frac=float(ch.dice_frac)),
                  postprocess=dict(min_len_nm=MIN_LEN_NM, sep_ok=SEP_OK, sep_iqr_max=SEP_IQR_MAX,
                                   closing="disk(2)", band="disk radius sep/2 from the detector's own feature 2"),
                  pass_rule=dict(dice_frac_min=PASS_DICE_FRAC, false_max=PASS_FALSE),
                  logistic=dict(mu=LR.mu.tolist(), sd=LR.sd.tolist(), b=LR.b.tolist()),
                  tree=TR.to_json(), ceiling_train=ceils,
                  frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(frozen, open(OUT / "detector_frozen.json", "w"), indent=1)
    (OUT / "detector_v3_models.txt").write_text(
        "LOGISTIC (standardised features), ordered by |coef|\n" + "\n".join(LR.text())
        + "\n\nTREE depth 4\n" + "\n".join(TR.text()) + "\n")
    best_l = G[G.model == "logistic"].sort_values("dice_frac").iloc[-1]
    best_t = G[G.model == "tree"].sort_values("dice_frac").iloc[-1]
    print(f"CV best Dice/ceiling: logistic {best_l.dice_frac:.2f} (thr {best_l.threshold}), "
          f"tree {best_t.dice_frac:.2f} (thr {best_t.threshold})")
    print(f"chosen: {mname}, threshold {thr} ({how})")
    print(f"CV found {100*ch.found:.1f}%, CV false {100*ch.false_share:.1f}%, CV Dice/ceiling {ch.dice_frac:.2f}")
    print("ceiling per TRAIN image: " + ", ".join(f"{k[4:]} {v:.2f}" for k, v in ceils.items()))
    print("top 4 logistic coefficients: " + "; ".join(s.split()[0] + " " + s.split()[1] for s in LR.text()[:4]))
    print(f"phase 1 run time {time.time()-t0:.0f} s")


def frozen_model():
    fz = json.load(open(OUT / "detector_frozen.json"))
    if fz["model"] == "logistic":
        M = Logistic(); M.mu, M.sd, M.b = (np.array(fz["logistic"][k]) for k in ("mu", "sd", "b"))
    else:
        M = Tree()
        def conv(n):
            return {"p": n["p"]} if "j" not in n else dict(j=n["j"], q=n["q"], l=conv(n["l"]), r=conv(n["r"]))
        M.root = conv(fz["tree"])
    return fz, M


def cmd_phase2():
    fz, M = frozen_model()
    tr = np.load(OUT / "synth_image_truth.npz")
    C, s, S, gaps = tr["centre_xy_nm"], tr["s_nm"], tr["separation_nm"], tr["gaps_s_nm"]
    FIELD = 6000.0
    res = []
    for pxn in (3.38, 5.51):
        t0 = time.time()
        img5, px5 = load_synth(pxn)
        F, _, tf = get_features(f"synth_{pxn}", img5, px5)
        p = prob_map(M, F)
        sk, band = postprocess(p, F[1], fz["threshold"], px5)
        rr, cc = np.nonzero(sk)
        D = np.c_[(cc + 0.5) * px5, (rr + 0.5) * px5]
        inside = (C[:, 0] > 150) & (C[:, 0] < FIELD - 150) & (C[:, 1] > 150) & (C[:, 1] < FIELD - 150)
        in_gap = np.zeros(len(s), bool)
        for a, b in gaps:
            in_gap |= (s >= a) & (s <= b)
        dist_true = cKDTree(D).query(C)[0] if len(D) else np.full(len(C), np.inf)
        found = np.mean(dist_true[inside & ~in_gap] <= FOUND_NM)
        dist_det = cKDTree(C).query(D)[0] if len(D) else np.zeros(0)
        tot = len(D) * px5; fl = np.sum(dist_det > FALSE_NM) * px5
        n = img5.shape[0]
        jj, ii = np.meshgrid(np.arange(n), np.arange(n))
        P = np.c_[(jj.ravel() + 0.5) * px5, (ii.ravel() + 0.5) * px5]
        _, k = cKDTree(C).query(P)
        Tg = np.gradient(C, axis=0); Tg /= np.hypot(*Tg.T)[:, None]
        Nn = np.c_[-Tg[:, 1], Tg[:, 0]]
        dd = np.einsum("ij,ij->i", P - C[k], Nn[k])
        gp = np.zeros(len(P), bool)
        for a, b in gaps:
            gp |= (s[k] >= a) & (s[k] <= b)
        band_true = ((np.abs(dd) <= S[k] / 2) & ~gp).reshape(n, n)
        cov = [f"{100*np.mean(dist_true[(s >= a) & (s <= b) & inside] <= FOUND_NM):.0f}" for a, b in gaps]
        r = dict(stage="synthetic", model=fz["model"], image=f"synth {pxn}" + (" (resampled to 5.51)" if pxn != 5.51 else " (native)"),
                 threshold=fz["threshold"], found=found, false_share=fl / tot if tot else np.nan,
                 false_um=fl / 1000, total_um=tot / 1000, dice=dice(band, band_true),
                 gap_cover="/".join(cov), time_s=time.time() - t0 + tf)
        res.append(r)
        np.savez_compressed(CACHE / f"synth_{pxn}_det.npz", sk=sk, band=band, p=p.astype(np.float16))
        print(f"{r['image']}: found {100*found:.1f}%, false {100*r['false_share']:.1f}% "
              f"({r['false_um']:.1f} of {r['total_um']:.1f} um), Dice {r['dice']:.3f}, gaps {r['gap_cover']}, {r['time_s']:.0f} s")
    T = pd.read_csv(OUT / "detector_v3_tradeoff.csv")
    T = pd.concat([T[T.stage != "synthetic"], pd.DataFrame(res)], ignore_index=True)
    T.to_csv(OUT / "detector_v3_tradeoff.csv", index=False)
    worst = max(r["false_share"] for r in res)
    print("PHASE 2: " + ("STOP (false > 50% on synthetic). TEST not opened." if worst > 0.5
                         else "passed the 50% gate; phase 3 allowed"))


def cmd_phase3():
    T = pd.read_csv(OUT / "detector_v3_tradeoff.csv")
    syn = T[T.stage == "synthetic"]
    if len(syn) < 2 or syn.false_share.max() > 0.5:
        sys.exit("phase 2 gate not passed: TEST images stay closed")
    if (T.stage == "test").any():
        sys.exit("TEST already run once; not running again")
    fz, M = frozen_model()
    res = []
    for name in TEST:
        t0 = time.time()
        img5, mask5, px5, _ = load_case(name)
        F, _, _ = dense_features(img5, px5)
        p = prob_map(M, F)
        sk, band = postprocess(p, F[1], fz["threshold"], px5)
        ceil = ceiling_for(name, mask5, px5)
        m = metrics_real(sk, band, mask5, px5, ceil)
        res.append(dict(stage="test", model=fz["model"], image=name, threshold=fz["threshold"],
                        time_s=time.time() - t0, **m))
        np.savez_compressed(CACHE / f"{name.replace(' ', '_')}_det.npz", sk=sk, band=band,
                            p=p.astype(np.float16), sep=F[1].astype(np.float16))
        r = res[-1]
        print(f"{name}: found {100*r['found']:.1f}%, false {100*r['false_share']:.1f}%, Dice {r['dice']:.3f}, "
              f"ceiling {r['ceiling']:.3f}, Dice/ceiling {r['dice_frac']:.2f}, {r['time_s']:.0f} s")
    R = pd.DataFrame(res)
    fl = R.false_um.sum() / R.total_um.sum() if R.total_um.sum() else np.nan
    pooled = dict(stage="test", model=fz["model"], image="pooled", threshold=fz["threshold"],
                  found=R.found.mean(), false_share=fl, false_um=R.false_um.sum(), total_um=R.total_um.sum(),
                  dice=R.dice.mean(), ceiling=R.ceiling.mean(), dice_frac=R.dice_frac.mean(), time_s=R.time_s.sum())
    R = pd.concat([R, pd.DataFrame([pooled])], ignore_index=True)
    pd.concat([T, R], ignore_index=True).to_csv(OUT / "detector_v3_tradeoff.csv", index=False)
    ok = pooled["dice_frac"] >= PASS_DICE_FRAC and fl <= PASS_FALSE
    print(f"pooled: found {100*pooled['found']:.1f}%, false {100*fl:.1f}%, Dice/ceiling {pooled['dice_frac']:.2f}")
    print("PASS RULE: " + ("PASS" if ok else "FAIL"))


def init_sep():
    global SEP_IMG
    d = pd.read_csv(OUT / "separation_ruleb.csv")
    SEP_IMG = d[d.readable].groupby("image").sep.median().to_dict()


if __name__ == "__main__":
    init_sep()
    dict(features=cmd_features, phase1=cmd_phase1, phase2=cmd_phase2, phase3=cmd_phase3)[sys.argv[1]]()
