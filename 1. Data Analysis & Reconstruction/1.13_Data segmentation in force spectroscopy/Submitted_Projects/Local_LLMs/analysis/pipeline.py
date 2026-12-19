"""Shared WaveMode-NMA pipeline: calibration, force curves, per-pixel features, row leveling.

Identical to the code in PS_LDPE_WaveMode_segmentation.ipynb (sections 3, 4, 4b) and writes/reads the
same feature cache (analysis/cache/<file>_<segment>.npz).
"""
import os
import numpy as np
from nhf_reader import open_nhf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
NS = 612
PK0, PK1 = 200, 320          # contact-peak search window (closest approach at sample ~306)
FEATS = ["F_peak", "F_adh", "t_snap", "k_eff", "E_diss", "ring"]
CLUST = ["F_adh", "t_snap", "k_eff", "E_diss", "ring"]
SEGS = {"forward": "subgroup_0000", "backward": "subgroup_0001"}


def load_cal(path, seg="subgroup_0000"):
    f = open_nhf(path); g = f["group_0000"]; a = g.attrs; s = g[seg]
    fw = g["dataset_0000"][:].astype(np.float32)
    c2nN = 5 / 32767 * float(a["spm_probe_calibration_deflection_sensitivity"]) * float(a["spm_probe_calibration_spring_constant"]) * 1e9
    lo, hi = float(a["wavemode_baseline_window_begin"]), float(a["wavemode_baseline_window_end"])
    return dict(f=f, s=s, fw=fw, c2nN=c2nN, bidx=np.r_[int(lo * NS):NS, 0:int(hi * NS)],
                zeta=(-fw / np.abs(fw).max()).astype(np.float32),
                topo=s["dataset_0022"][:].reshape(512, 512), scan_um=a["rect_axis_range"][0] * 1e6)


def force_block(cal, r0, r1):
    """Force curves (nN) for image rows r0:r1 -> (rows, 512, NS)."""
    raw = cal["s"]["dataset_0018"][r0 * 512 * NS: r1 * 512 * NS].reshape(r1 - r0, 512, NS).astype(np.float32)
    F = raw - cal["fw"]
    F -= np.median(F[..., cal["bidx"]], axis=-1, keepdims=True)
    return F * cal["c2nN"]


def features(path, seg="subgroup_0000", block=32, use_cache=True):
    key = os.path.join(CACHE, os.path.basename(path).replace(".nhf", f"_{seg}.npz"))
    if use_cache and os.path.exists(key):
        z = np.load(key); return {k: z[k] for k in z.files}
    cal = load_cal(path, seg)
    zeta = cal["zeta"]; dz = np.gradient(zeta).astype(np.float32)
    out = {k: np.zeros((512, 512), np.float32) for k in FEATS}
    W = 25
    for r0 in range(0, 512, block):
        F = force_block(cal, r0, r0 + block).reshape(-1, NS)
        p = F[:, PK0:PK1].argmax(1) + PK0
        Fpk = F[np.arange(len(F)), p]
        idx = np.clip(p[:, None] + np.arange(0, 200), 0, NS - 1)
        post = np.take_along_axis(F, idx, 1); amin = post.argmin(1)
        Fadh = -post[np.arange(len(F)), amin]
        ia = np.clip(p[:, None] + np.arange(-W, 1), 0, NS - 1)
        y = np.take_along_axis(F, ia, 1); x = zeta[ia]
        xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        keff = ((x - xm) * (y - ym)).sum(1) / (((x - xm) ** 2).sum(1) + 1e-12)
        Ediss = -(F * dz).sum(1)
        ring = F[:, -60:].std(1)
        sl = slice(r0, r0 + block)
        for k, v in zip(FEATS, [Fpk, Fadh, amin.astype(np.float32), keff, Ediss, ring]):
            out[k][sl] = v.reshape(-1, 512)
    topo = cal["topo"]; out["topo"] = (topo - np.median(topo, 1, keepdims=True)).astype(np.float32) * 1e9
    np.savez_compressed(key, **out)
    return out


def level_rows_median(img):
    """Original median-of-differences line alignment (v1). Fails on slow drift: features are quantized
    (adhesion in ~0.0066 nN steps), so the median row-to-row difference is usually exactly 0."""
    d = np.median(np.diff(img, axis=0), axis=1)
    off = np.concatenate([[0.0], np.cumsum(d)]); off -= np.median(off)
    return (img - off[:, None]).astype(np.float32)


def level_rows(img):
    """Line alignment with the inter-quartile mean of row-to-row differences (v2): robust to domain
    boundaries like the median, but not stuck at 0 on quantized data, so slow drift is removed too."""
    d = np.diff(img, axis=0).astype(np.float64)
    lo, hi = np.percentile(d, [25, 75], axis=1, keepdims=True)
    dd = np.nanmean(np.where((d >= lo) & (d <= hi), d, np.nan), axis=1)
    off = np.concatenate([[0.0], np.cumsum(np.nan_to_num(dd))]); off -= np.median(off)
    return (img - off[:, None]).astype(np.float32)


def level(ft, keys=CLUST, fn=level_rows):
    out = dict(ft)
    for k in keys: out[k] = fn(ft[k])
    return out


# ---------------------------------------------------------------- class-aware gradient removal
_yy, _xx = np.mgrid[0:512, 0:512] / 511.0 - 0.5
POLY = np.stack([_xx, _yy, _xx * _yy, _xx ** 2, _yy ** 2], -1).reshape(-1, 5)   # 2nd-order surface, no constant


def detrend_by_class(ft, labels, keys=CLUST):
    """Fit feature = class_mean[label] + poly2(x, y) and subtract the polynomial.
    Removes smooth instrumental gradients (tip wear, drift) without removing the material contrast."""
    out = dict(ft); lab = labels.ravel()
    D = np.stack([(lab == c).astype(np.float64) for c in np.unique(lab)], 1)
    A = np.hstack([D, POLY]); s = slice(None, None, 7)
    for k in keys:
        coef, *_ = np.linalg.lstsq(A[s], ft[k].ravel()[s].astype(np.float64), rcond=None)
        out[k] = (ft[k].ravel() - POLY @ coef[D.shape[1]:]).reshape(ft[k].shape).astype(np.float32)
    return out


def standardize(ft, keys=CLUST, median=3):
    from scipy import ndimage as ndi
    from sklearn.preprocessing import StandardScaler
    X = np.stack([(ndi.median_filter(ft[k], median) if median else ft[k]).ravel() for k in keys], 1)
    lo, hi = np.percentile(X, [0.5, 99.5], axis=0)
    return StandardScaler().fit_transform(np.clip(X, lo, hi))


def segment_phases(ft, k=2, n_iter=2, seed=0, nsub=30000):
    """Cleaned two-phase segmentation: v2 row leveling -> GMM -> (class-aware detrend -> GMM) x n_iter.
    Returns labels (mode-filtered, class 0 = lower adhesion), posteriors and the cleaned features."""
    from scipy import ndimage as ndi
    from sklearn.mixture import GaussianMixture
    base = level(ft); cur = base
    for it in range(n_iter + 1):
        Xs = standardize(cur)
        sub = np.random.default_rng(seed).choice(len(Xs), nsub, replace=False)
        gm = GaussianMixture(k, covariance_type="full", n_init=2, random_state=seed).fit(Xs[sub])
        post = gm.predict_proba(Xs); lab = post.argmax(1).reshape(512, 512)
        lab = np.stack([ndi.uniform_filter((lab == c).astype(np.float32), 5) for c in range(k)]).argmax(0)
        if it < n_iter: cur = detrend_by_class(base, lab)
    order = np.argsort([np.median(cur["F_adh"][lab == c]) for c in range(k)])
    remap = np.argsort(order)
    return dict(labels=remap[lab], post=post[:, order], ft=cur, Xs=Xs)


# ---------------------------------------------------------------- fibres (curvilinear ridges)
def ridge_filter(img, sigmas=(1, 1.5, 2, 3)):
    """Multi-scale Hessian ridge detector for bright, line-like structures.
    Response = s^2 * max(0, -l1) * (1 - |l2|/|l1|): same units as the image (nm for topography),
    and blob-like objects (both eigenvalues negative, |l2| ~ |l1|) are suppressed.
    Returns response and ridge direction (radians, 0 = horizontal = fast-scan axis)."""
    from scipy import ndimage as ndi
    img = img.astype(np.float32); R = np.zeros(img.shape, np.float32); TH = np.zeros(img.shape, np.float32)
    for s in sigmas:
        hxx = ndi.gaussian_filter(img, s, order=(0, 2)); hyy = ndi.gaussian_filter(img, s, order=(2, 0)); hxy = ndi.gaussian_filter(img, s, order=(1, 1))
        tr = hxx + hyy; det = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2); l1 = tr / 2 - det; l2 = tr / 2 + det
        r = s ** 2 * np.maximum(0, -l1) * np.clip(1 - np.abs(l2) / (np.abs(l1) + 1e-12), 0, 1)
        ang = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
        upd = r > R; R = np.where(upd, r, R); TH = np.where(upd, ang, TH)
    return R, TH


def pixel_nm(path):
    a = open_nhf(path)["group_0000"].attrs
    return float(a["rect_axis_range"][0]) / 512 * 1e9


def fibre_mask(ft, phase_labels, pix_nm, hi_nm=2.0, lo_nm=1.0, min_px=15, edge_px=4, drop_px=6,
               drop_frac=0.02, bg_sigma=15, max_pixel_nm=15.0):
    """Fibres = topography ridges above an absolute height threshold (hysteresis hi/lo, in nm),
    away from phase boundaries, outside droplets (+ margin), not tiny, and not horizontal scan-line streaks.
    Only attempted when pixels are small enough to resolve 20-40 nm wide fibres (pix_nm <= max_pixel_nm)."""
    from scipy import ndimage as ndi
    topo = level_rows(ft["topo"]); topo = topo - ndi.gaussian_filter(topo, bg_sigma)
    R, TH = ridge_filter(topo)
    if pix_nm > max_pixel_nm:
        return dict(mask=np.zeros(topo.shape, bool), ridge=R, angle=TH, topo_hp=topo, resolved=False, excluded=np.zeros(topo.shape, bool))
    boundary = ndi.morphological_gradient(phase_labels, size=2) > 0
    excl = ndi.binary_dilation(boundary, iterations=edge_px)
    # droplets: small connected components of any phase -> excluded whole, plus a margin (rim halo)
    drops = np.zeros(topo.shape, bool)
    for c in np.unique(phase_labels):
        cl, n = ndi.label(phase_labels == c)
        sz = np.bincount(cl.ravel(), minlength=n + 1); small = sz < drop_frac * phase_labels.size; small[0] = False
        drops |= small[cl]
    excl |= ndi.binary_dilation(drops, iterations=drop_px)
    lab, n = ndi.label((R > lo_nm) & ~excl)
    keep = np.zeros(n + 1, bool); keep[np.unique(lab[(R > hi_nm) & ~excl])] = True; keep[0] = False
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    mean_ang = ndi.mean(np.abs(np.sin(TH)), lab, index=np.arange(n + 1))       # 0 = horizontal
    for j, o in enumerate(ndi.find_objects(lab), 1):
        if o is None or not keep[j]: continue
        h, w = o[0].stop - o[0].start, o[1].stop - o[1].start
        if sizes[j] < min_px or (mean_ang[j] < 0.2 and w >= 4 * max(h, 1)):    # tiny, or horizontal streak
            keep[j] = False
    return dict(mask=keep[lab], ridge=R, angle=TH, topo_hp=topo, resolved=True, excluded=excl)


# ---------------------------------------------------------------- fibres, unsupervised (segment-level GMM)
def _exclusion(phase_labels, edge_px=4, drop_px=6, drop_frac=0.02):
    """Phase boundaries (+edge_px) and droplets (small components of any phase, + drop_px margin)."""
    from scipy import ndimage as ndi
    excl = ndi.binary_dilation(ndi.morphological_gradient(phase_labels, size=2) > 0, iterations=edge_px)
    drops = np.zeros(phase_labels.shape, bool)
    for c in np.unique(phase_labels):
        cl, n = ndi.label(phase_labels == c)
        sz = np.bincount(cl.ravel(), minlength=n + 1); small = sz < drop_frac * phase_labels.size; small[0] = False
        drops |= small[cl]
    return excl | ndi.binary_dilation(drops, iterations=drop_px)


def ridge_segments(ft, phase_labels, pix_nm, scales_nm=(10, 15, 20, 30), bg_nm=150, min_len_nm=80):
    """Threshold-free ridge candidates: Hessian ridge response at scales given in nm, centre-lines by
    non-maximum suppression across the ridge, linked into 8-connected segments >= min_len_nm.
    Each segment is described by [log10 median ridge height (nm), log10 length (nm), |sin(orientation)|]
    (orientation 0 = horizontal = fast-scan axis, where scan-line streaks lie)."""
    from scipy import ndimage as ndi
    topo = level_rows(ft["topo"]); topo = topo - ndi.gaussian_filter(topo, bg_nm / pix_nm)
    R, TH = ridge_filter(topo, sigmas=tuple(np.asarray(scales_nm) / pix_nm))
    nx = np.rint(-np.sin(TH)).astype(int); ny = np.rint(np.cos(TH)).astype(int)
    yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]; n0, n1 = R.shape
    a = R[np.clip(yy + ny, 0, n0 - 1), np.clip(xx + nx, 0, n1 - 1)]; b = R[np.clip(yy - ny, 0, n0 - 1), np.clip(xx - nx, 0, n1 - 1)]
    excl = _exclusion(phase_labels)
    cl = (R > 0) & (R >= a) & (R >= b) & ~excl
    lab, n = ndi.label(cl, structure=np.ones((3, 3)))
    ids = np.arange(1, n + 1); sz = ndi.sum(cl, lab, ids)
    h = ndi.median(R, lab, ids); c2 = ndi.mean(np.cos(2 * TH), lab, ids); s2 = ndi.mean(np.sin(2 * TH), lab, ids)
    keep = sz * pix_nm >= min_len_nm
    F = np.stack([np.log10(h + 1e-3), np.log10(sz * pix_nm), np.abs(np.sin(0.5 * np.arctan2(s2, c2)))], 1)[keep]
    return dict(F=F, ids=ids[keep], lab=lab, ridge=R, angle=TH, topo_hp=topo, excluded=excl, pix_nm=pix_nm)


def fit_fibre_gmm(seg_list, Ks=range(4, 11), seed=0):
    """Pooled GMMs over the ridge segments of several scans, one per K. In each model the 'fibre' components are
    those above the largest gap in component mean height (no height threshold). Averaging over K removes the
    choice of K (BIC keeps decreasing on these non-Gaussian data)."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    P = np.concatenate([s["F"] for s in seg_list]); sc = StandardScaler().fit(P); Ps = sc.transform(P)
    models = []
    for K in Ks:
        g = GaussianMixture(K, covariance_type="full", n_init=5, random_state=seed).fit(Ps)
        mh = sc.inverse_transform(g.means_)[:, 0]; o = np.argsort(-mh)
        cut = int(np.argmax(mh[o][:-1] - mh[o][1:])) + 1          # largest gap in log height
        fib = np.zeros(K, bool); fib[o[:cut]] = True
        models.append(dict(K=K, gmm=g, fibre=fib, means=sc.inverse_transform(g.means_), bic=g.bic(Ps)))
    return dict(scaler=sc, models=models, n_segments=len(P))


def fibre_prob(seg, fm):
    """Per-pixel fibre map from a fitted fibre GMM: segment probability (mean over K) painted on its centre-line,
    widened to the ridge's full width at half maximum (pixels within 3 px whose ridge response >= half the segment height)."""
    from scipy import ndimage as ndi
    X = fm["scaler"].transform(seg["F"])
    p = np.mean([m["gmm"].predict_proba(X)[:, m["fibre"]].sum(1) for m in fm["models"]], 0)
    lut_p = np.zeros(seg["lab"].max() + 1); lut_p[seg["ids"]] = p
    lut_h = np.zeros(seg["lab"].max() + 1); lut_h[seg["ids"]] = 10 ** seg["F"][:, 0]
    centre = lut_p[seg["lab"]] > 0.5
    dist, (iy, ix) = ndi.distance_transform_edt(~centre, return_indices=True)
    hs = lut_h[seg["lab"][iy, ix]]
    mask = centre | ((dist <= 3) & (seg["ridge"] >= 0.5 * hs) & (hs > 0))
    mask &= ~seg["excluded"]
    prob = lut_p[seg["lab"][iy, ix]] * (dist <= 3) * (seg["ridge"] >= 0.5 * hs)
    return dict(mask=mask, prob=np.maximum(prob, lut_p[seg["lab"]]), seg_prob=p, centre=centre)
