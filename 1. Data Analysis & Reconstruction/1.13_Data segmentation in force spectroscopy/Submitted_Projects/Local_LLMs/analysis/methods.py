"""All segmentation methods of the project, for one scan of any size (used by compare_methods.py).

Every method works on the features from analyze_scan.features(..., extra=True), which reads pixel count, samples per curve,
tapping frequency and probe settings from the file. Lengths that were tuned in pixels on the 5 µm PS-LDPE scans (9.77 nm/px)
are converted to nm and back, so they keep their physical size on other scans.

Phase methods (label maps, class 0 = lowest median adhesion):
   1 Otsu - adhesion          threshold(s) on the cleaned adhesion map (multi-Otsu if k > 2)
   2 Otsu - snap time         the same on the snap-time map
   3 K-means                  on the 5 standardized, cleaned features
   4 GMM                      full-covariance Gaussian mixture, per pixel
   5 GMM + mode filter        4, then a 5 x 5 majority vote (the main method; analyze_scan.segment)
   6 GMM + MRF                4, then a Potts Markov random field (ICM, 8 neighbours, beta = 1)
   7 Ward hierarchical        on 6 000 pixels, then nearest cluster centre
   8 HDBSCAN                  density-based on 3 principal components; chooses its own number of classes
   9 Curve-PCA + GMM          PCA of the whole force curves (every 2nd pixel), then GMM
  10 Slope k-means            k-means on the unloading slope / k (from wavemode_lamella_package)
  11 Physical-feature GMM+MRF robust z-scores, within-cluster line/column correction, GMM, Potts MRF (4 neighbours)
Fibre methods (boolean maps):
   A Threshold ridge          Hessian ridges in the topography above 2.0 nm (hysteresis to 1.0 nm), rule-based clean-up
   B Segment-GMM              threshold-free ridge segments, clustered by height/length/orientation (unsupervised)
   C FFT + Sato confidence    oriented FFT + Sato filter on the slope map, calibrated on hand labels (wavemode_lamella_package)
   D Sato top 15 %            Sato ridge filter on the topography, strongest 15 % in the matrix, skeletonised
"""
import os
import sys
import time
import types

import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import analyze_scan as AS  # noqa: E402

REF_NM = 9.765625           # pixel size the pixel-based settings were tuned at (5 µm / 512)
PHASE_METHODS = ["Otsu - adhesion", "Otsu - snap time", "K-means", "GMM", "GMM + mode filter", "GMM + MRF",
                 "Ward hierarchical", "HDBSCAN", "Curve-PCA + GMM", "Slope k-means", "Physical-feature GMM + MRF"]
FIBRE_METHODS = ["A: threshold ridge", "B: segment-GMM", "C: FFT + Sato confidence", "D: Sato top 15 %"]


def px(nm, pix_nm):
    """A length tuned in pixels at REF_NM, converted to pixels at pix_nm (at least 1)."""
    return max(1, int(round(nm / pix_nm)))


# ================================================================================================ helpers
def otsu_multi(v, k):
    from skimage.filters import threshold_multiotsu
    th = threshold_multiotsu(v[np.isfinite(v)], classes=k)
    return np.digitize(v, th)


def mode_filter(lab, k, size=5):
    return np.stack([ndi.uniform_filter((lab == c).astype(np.float32), size) for c in range(k)]).argmax(0)


def mrf_icm(post, shape, beta=1.0, iters=10, pmin=1e-3):
    """Potts MRF on GMM posteriors by iterated conditional modes (8 neighbours). Posteriors clipped at pmin (GMMs are over-confident)."""
    k = post.shape[-1]; U = -np.log(np.clip(post, pmin, 1)).reshape(*shape, k).transpose(2, 0, 1)
    ker = np.ones((3, 3)); ker[1, 1] = 0; lab = U.argmin(0)
    for _ in range(iters):
        nb = np.stack([ndi.convolve((lab == c).astype(np.float32), ker, mode="nearest") for c in range(k)])
        new = (U - beta * nb).argmin(0)
        if (new == lab).all():
            break
        lab = new
    return lab


def order_by(lab, ref):
    """Renumber classes so class 0 has the lowest median of ref (adhesion)."""
    lab = np.asarray(lab).astype(int); ks = np.unique(lab)
    order = np.argsort([np.median(ref[lab == c]) for c in ks])
    remap = np.zeros(lab.max() + 1, int); remap[ks[order]] = np.arange(len(ks))
    return remap[lab]


def poly_detrend(img, lab):
    n0, n1 = img.shape; yy, xx = np.mgrid[0:n0, 0:n1]; xx = xx / max(n1 - 1, 1) - .5; yy = yy / max(n0 - 1, 1) - .5
    P = np.stack([xx, yy, xx * yy, xx ** 2, yy ** 2], -1).reshape(-1, 5)
    D = np.stack([(lab.ravel() == c).astype(float) for c in np.unique(lab)], 1)
    coef, *_ = np.linalg.lstsq(np.hstack([D, P]), img.ravel(), rcond=None)
    return (img.ravel() - P @ coef[D.shape[1]:]).reshape(img.shape)


# ================================================================================================ phase methods 1-9
def own_methods(ft, k, seg, rng):
    """Methods 1-9 on the features of one scan direction. seg = analyze_scan.segment(ft, k) (cleaned features, GMM)."""
    from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import KNeighborsClassifier
    shape = ft["F_adh"].shape; ftl, Xs = seg["ft"], seg["Xs"]
    sub = rng.choice(len(Xs), min(30000, len(Xs)), replace=False)
    R, T = {}, {}

    def timed(name, fn):
        t0 = time.time(); R[name] = np.asarray(fn()).reshape(shape).astype(int); T[name] = time.time() - t0

    adh = ndi.median_filter(ftl["F_adh"], 3); ts = ndi.median_filter(ftl["t_snap"], 3)
    timed("Otsu - adhesion", lambda: otsu_multi(adh, k))
    timed("Otsu - snap time", lambda: otsu_multi(ts, k))
    timed("K-means", lambda: KMeans(k, n_init=5, random_state=0).fit(Xs[sub]).predict(Xs))
    R["GMM"] = seg["post"].argmax(1).reshape(shape); T["GMM"] = seg["seconds"]
    R["GMM + mode filter"] = seg["labels"]; T["GMM + mode filter"] = seg["seconds"]
    timed("GMM + MRF", lambda: mrf_icm(seg["post"], shape)); T["GMM + MRF"] += seg["seconds"]

    def ward():
        s = sub[:6000]; lw = AgglomerativeClustering(k, linkage="ward").fit_predict(Xs[s])
        cen = np.stack([Xs[s][lw == c].mean(0) for c in range(k)])
        return ((Xs[:, None, :] - cen[None]) ** 2).sum(-1).argmin(1)
    timed("Ward hierarchical", ward)

    def hdb():
        Z = PCA(3, random_state=0).fit(Xs[sub]).transform(Xs); s = sub[:15000]
        lh = HDBSCAN(min_cluster_size=max(20, len(s) // 50), min_samples=20).fit_predict(Z[s]); ok = lh >= 0
        if ok.sum() < 50 or lh.max() < 0:
            return np.zeros(len(Xs), int)
        return KNeighborsClassifier(15).fit(Z[s][ok], lh[ok]).predict(Z)
    timed("HDBSCAN", hdb)

    def curve_pca():
        C = ft["_curves_half"]; h0, h1 = (shape[0] + 1) // 2, (shape[1] + 1) // 2
        P = PCA(6, random_state=0).fit(C[rng.choice(len(C), min(20000, len(C)), replace=False)]); Z = P.transform(C)
        lab0 = seg["labels"][::2, ::2]
        Z = np.stack([poly_detrend(AS.level_rows(Z[:, i].reshape(h0, h1))[0], lab0).ravel() for i in range(Z.shape[1])], 1)
        lab = GaussianMixture(k, covariance_type="full", random_state=0).fit(Z[rng.choice(len(Z), min(20000, len(Z)), replace=False)]).predict(Z)
        return np.repeat(np.repeat(lab.reshape(h0, h1), 2, 0), 2, 1)[:shape[0], :shape[1]]
    timed("Curve-PCA + GMM", curve_pca)
    return R, T


# ================================================================================================ method 10: slope k-means
def slope_kmeans(ft, k=2):
    """As wavemode_lamella_package.segment_wavemode (cluster, segment_materials), with sample sizes that fit small scans.
    Returns labels (by slope: the highest-slope class is the stiff domains), stiff mask and the drift-corrected slope map u."""
    from scipy.ndimage import gaussian_filter
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score  # noqa: F401
    m = ft["slope_unload"].astype(np.float64)
    x = gaussian_filter(m, 1).ravel(); x = ((x - x.mean()) / (x.std() + 1e-30))[:, None]
    s = np.random.default_rng(0).choice(x.size, min(40000, x.size), replace=False)
    model = KMeans(k, n_init=4, random_state=0).fit(x[s])
    lab = np.argsort(np.argsort(model.cluster_centers_[:, 0]))[model.predict(x)].reshape(m.shape)
    stiff = lab == k - 1
    u = gaussian_filter(m, 0.7)
    mat = ~stiff; row = np.nanmedian(np.where(mat, u, np.nan), axis=1)
    ok = (mat.sum(1) > min(60, m.shape[1] // 4)) & np.isfinite(row)
    drift = np.interp(np.arange(len(u)), np.flatnonzero(ok), row[ok])[:, None] if ok.any() else np.median(u[mat])
    u = u - drift + np.median(u[mat])
    return lab, stiff, u


# ================================================================================================ method 11: physical-feature GMM + MRF
# copied from the physical-feature notebook (helpers), settings unchanged; features come from analyze_scan
PHYS = ["F_adh", "k_eff", "E_diss", "release_time", "suddenness"]


def _robust_z(V, mask=None):
    ref = V if mask is None else V[mask]
    med = np.median(ref, 0); mad = np.median(np.abs(ref - med), 0) * 1.4826
    return (V - med) / np.where(mad > 0, mad, 1)


def _fit_gmm(Z, k, mask=None, seed=0, n_fit=40000):
    from sklearn.mixture import GaussianMixture
    pool = np.flatnonzero(mask) if mask is not None else np.arange(len(Z))
    idx = np.random.default_rng(seed).choice(pool, min(n_fit, len(pool)), replace=False)
    return GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(Z[idx])


def _line_column_correction(V, labels, shape, good):
    ny, nx = shape; K = labels.max() + 1; lab2 = labels.reshape(ny, nx); g2 = good.reshape(ny, nx); V = V.copy()
    for j in range(V.shape[1]):
        f = V[:, j].reshape(ny, nx)
        mu = np.array([np.median(f[(lab2 == c) & g2]) if ((lab2 == c) & g2).any() else 0 for c in range(K)])
        r = np.where(g2, f - mu[lab2], np.nan)
        row = np.nan_to_num(np.nanmedian(r, axis=1)); r = r - row[:, None]
        col = np.nan_to_num(np.nanmedian(r, axis=0))
        V[:, j] = (f - row[:, None] - col[None, :]).ravel()
    return V


def _mrf4(logp, shape, beta=1.0, n_iter=10):
    ny, nx = shape; K = logp.shape[1]; L = logp.reshape(ny, nx, K); lab = L.argmax(2)
    for _ in range(n_iter):
        oh = np.eye(K, dtype=np.float32)[lab]; nb = np.zeros_like(oh)
        nb[1:] += oh[:-1]; nb[:-1] += oh[1:]; nb[:, 1:] += oh[:, :-1]; nb[:, :-1] += oh[:, 1:]
        new = (L + beta * nb).argmax(2)
        if (new == lab).all():
            break
        lab = new
    return lab


def physical_gmm_mrf(ft, k=2, bad_line_mad=6):
    import warnings
    shape = ft["F_adh"].shape; ny, nx = shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows/columns in the line correction
        V = _robust_z(np.column_stack([ft[f].ravel() for f in PHYS]).astype(np.float64))
        good = np.ones(len(V), bool)
        for _ in range(3):
            V = _robust_z(_line_column_correction(V, _fit_gmm(V, 2, good).predict(V), shape, good), good)
        d = np.median(np.abs(V).reshape(ny, nx, -1).sum(2), axis=1)
        bad = d > np.median(d) + bad_line_mad * 1.4826 * np.median(np.abs(d - np.median(d)))
        good = np.repeat(~bad, nx); V = _robust_z(V, good)
    g = _fit_gmm(V, k, good); P = g.predict_proba(V)
    order = np.argsort(-np.bincount(P.argmax(1)[good], minlength=k))
    logp = np.log(np.maximum(P[:, order], 1e-12)); logp[~good] = 0
    lab = _mrf4(logp, shape)
    if bad.any() and not bad.all():                         # excluded lines take the label of the nearest kept line
        ok = np.flatnonzero(~bad); lab = lab[ok[np.abs(np.arange(ny)[:, None] - ok[None, :]).argmin(1)]]
    return lab, bad


def all_phase_methods(ft, k):
    """All 11 phase methods on one scan direction. Returns labels, seconds, the cleaned segmentation, slope k-means extras."""
    rng = np.random.default_rng(0)
    t0 = time.time(); seg = AS.segment(ft, k); seg["seconds"] = time.time() - t0
    R, T = own_methods(ft, k, seg, rng)
    t0 = time.time(); lab10, stiff, u = slope_kmeans(ft, k); R["Slope k-means"] = lab10; T["Slope k-means"] = time.time() - t0
    t0 = time.time(); lab11, bad = physical_gmm_mrf(ft, k); R["Physical-feature GMM + MRF"] = lab11
    T["Physical-feature GMM + MRF"] = time.time() - t0
    adh = seg["ft"]["F_adh"]
    R = {m: order_by(R[m], adh) for m in PHASE_METHODS}
    return dict(labels=R, seconds=T, seg=seg, stiff=stiff, slope_clean=u, phys_bad_lines=bad)


# ================================================================================================ fibre methods
def _exclusion(phase_labels, edge_px, drop_px, drop_frac=0.02):
    excl = ndi.binary_dilation(ndi.morphological_gradient(phase_labels, size=2) > 0, iterations=edge_px)
    drops = np.zeros(phase_labels.shape, bool)
    for c in np.unique(phase_labels):
        cl, n = ndi.label(phase_labels == c)
        sz = np.bincount(cl.ravel(), minlength=n + 1); small = sz < drop_frac * phase_labels.size; small[0] = False
        drops |= small[cl]
    return excl | ndi.binary_dilation(drops, iterations=drop_px)


def ridge_filter(img, sigmas):
    """Multi-scale Hessian ridge detector; response in the image's units (nm), blobs suppressed. Angle 0 = fast-scan axis."""
    img = img.astype(np.float32); R = np.zeros(img.shape, np.float32); TH = np.zeros(img.shape, np.float32)
    for s in sigmas:
        hxx = ndi.gaussian_filter(img, s, order=(0, 2)); hyy = ndi.gaussian_filter(img, s, order=(2, 0)); hxy = ndi.gaussian_filter(img, s, order=(1, 1))
        tr = hxx + hyy; det = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2); l1 = tr / 2 - det; l2 = tr / 2 + det
        r = s ** 2 * np.maximum(0, -l1) * np.clip(1 - np.abs(l2) / (np.abs(l1) + 1e-12), 0, 1)
        ang = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
        upd = r > R; R = np.where(upd, r, R); TH = np.where(upd, ang, TH)
    return R, TH


def _topo_hp(topo, bg_nm, pix_nm):
    t = AS.level_rows(topo)[0]
    return t - ndi.gaussian_filter(t, bg_nm / pix_nm)


def fibre_threshold(topo, phase_labels, pix_nm, hi_nm=2.0, lo_nm=1.0, max_pixel_nm=15.0):
    """Method A (pipeline.fibre_mask): sizes tuned in pixels at 9.77 nm/px, here converted through nm."""
    q = REF_NM / pix_nm
    excl = _exclusion(phase_labels, px(4 * REF_NM, pix_nm), px(6 * REF_NM, pix_nm))
    if pix_nm > max_pixel_nm:
        return None, excl
    R, TH = ridge_filter(_topo_hp(topo, 15 * REF_NM, pix_nm), sigmas=tuple(np.array([1, 1.5, 2, 3]) * q))
    lab, n = ndi.label((R > lo_nm) & ~excl)
    keep = np.zeros(n + 1, bool); keep[np.unique(lab[(R > hi_nm) & ~excl])] = True; keep[0] = False
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    mean_ang = ndi.mean(np.abs(np.sin(TH)), lab, index=np.arange(n + 1))
    min_px = 15 * q ** 2
    for j, o in enumerate(ndi.find_objects(lab), 1):
        if o is None or not keep[j]:
            continue
        h, w = o[0].stop - o[0].start, o[1].stop - o[1].start
        if sizes[j] < min_px or (mean_ang[j] < 0.2 and w >= 4 * max(h, 1)):
            keep[j] = False
    return keep[lab], excl


def fibre_segment_gmm(topo, phase_labels, pix_nm, scales_nm=(10, 15, 20, 30), bg_nm=150, min_len_nm=80, max_pixel_nm=15.0):
    """Method B (pipeline.ridge_segments + fit_fibre_gmm + fibre_prob), fitted on this scan's segments alone
    (the notebook pools the five 5 µm scans). Returns mask, probability, number of segments (None if not resolvable)."""
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    excl = _exclusion(phase_labels, px(4 * REF_NM, pix_nm), px(6 * REF_NM, pix_nm))
    if pix_nm > max_pixel_nm:
        return None, None, 0, excl
    R, TH = ridge_filter(_topo_hp(topo, bg_nm, pix_nm), sigmas=tuple(np.asarray(scales_nm) / pix_nm))
    nx_ = np.rint(-np.sin(TH)).astype(int); ny_ = np.rint(np.cos(TH)).astype(int)
    yy, xx = np.mgrid[0:R.shape[0], 0:R.shape[1]]; n0, n1 = R.shape
    a = R[np.clip(yy + ny_, 0, n0 - 1), np.clip(xx + nx_, 0, n1 - 1)]; b = R[np.clip(yy - ny_, 0, n0 - 1), np.clip(xx - nx_, 0, n1 - 1)]
    cl = (R > 0) & (R >= a) & (R >= b) & ~excl
    lab, n = ndi.label(cl, structure=np.ones((3, 3)))
    ids = np.arange(1, n + 1); sz = ndi.sum(cl, lab, ids)
    h = ndi.median(R, lab, ids); c2 = ndi.mean(np.cos(2 * TH), lab, ids); s2 = ndi.mean(np.sin(2 * TH), lab, ids)
    keep = sz * pix_nm >= min_len_nm
    F = np.stack([np.log10(h + 1e-3), np.log10(sz * pix_nm), np.abs(np.sin(0.5 * np.arctan2(s2, c2)))], 1)[keep]; ids = ids[keep]
    Ks = [K for K in range(4, 11) if len(F) >= 30 * K]
    if not Ks:
        return np.zeros(R.shape, bool), np.zeros(R.shape, np.float32), len(F), excl
    sc = StandardScaler().fit(F); Fs = sc.transform(F); probs = []
    for K in Ks:
        g = GaussianMixture(K, covariance_type="full", n_init=5, random_state=0).fit(Fs)
        mh = sc.inverse_transform(g.means_)[:, 0]; o = np.argsort(-mh)
        cut = int(np.argmax(mh[o][:-1] - mh[o][1:])) + 1
        fib = np.zeros(K, bool); fib[o[:cut]] = True
        probs.append(g.predict_proba(Fs)[:, fib].sum(1))
    p = np.mean(probs, 0)
    lut_p = np.zeros(lab.max() + 1); lut_p[ids] = p
    lut_h = np.zeros(lab.max() + 1); lut_h[ids] = 10 ** F[:, 0]
    centre = lut_p[lab] > 0.5
    dist, (iy, ix) = ndi.distance_transform_edt(~centre, return_indices=True)
    hs = lut_h[lab[iy, ix]]; w3 = px(3 * REF_NM, pix_nm)
    mask = (centre | ((dist <= w3) & (R >= 0.5 * hs) & (hs > 0))) & ~excl
    prob = np.maximum(lut_p[lab[iy, ix]] * (dist <= w3) * (R >= 0.5 * hs), lut_p[lab])
    return mask, prob.astype(np.float32), len(F), excl


def _lamella_pkg():
    """Import wavemode_lamella_package.segment_wavemode; h5py stands in through pyfive if its DLLs are blocked."""
    pkg = os.path.join(ROOT, "wavemode_lamella_package")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    try:
        import h5py  # noqa: F401
    except ImportError:
        import pyfive

        class _Node:
            def __init__(self, o):
                self._o = o; self.attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in o.attrs.items()}

            def __getattr__(self, name):
                return getattr(self._o, name)

        class _Group(_Node):
            def __getitem__(self, k):
                o = self._o[k]; return _Group(o) if isinstance(o, pyfive.Group) else _Dataset(o)

            def keys(self):
                return self._o.keys()

            def values(self):
                return [self[k] for k in self._o.keys()]

        class _Dataset(_Node):
            def __getitem__(self, idx):
                return self._o[idx]

        class _File(_Group):
            def __init__(self, path, mode="r"):
                super().__init__(pyfive.File(path))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        h5 = types.ModuleType("h5py"); h5.File, h5.Group, h5.Dataset = _File, _Group, _Dataset
        sys.modules["h5py"] = h5
    import matplotlib
    backend = matplotlib.get_backend()
    import segment_wavemode                   # its nhf_to_images switches matplotlib to Agg on import
    matplotlib.use(backend)
    return segment_wavemode


def fibre_fft_sato(stiff, u, scan_um, shape):
    """Method C: the package's segment_maps steps 2-3 with this scan's pixel size. None if pixels are too coarse."""
    sw = _lamella_pkg()
    dx, dy = scan_um[0] / shape[1], scan_um[1] / shape[0]; pixel = float(np.sqrt(dx * dy))
    mask = sw.excluded(stiff, u, pixel)
    if 1000 * pixel > sw.MAX_PIXEL_NM:
        return None, None, mask, None
    s = sw.pick_calibration(pixel)
    fft, rid = sw.responses(sw.inpaint(u, mask), dx, dy, s)
    conf = np.where(mask, 0, sw.confidence_from(fft, rid, s))
    return sw.clean_map(conf, sw.LIKELY, mask, pixel), conf.astype(np.float32), mask, 1000 * s["pixel_um"]


def fibre_sato_top15(topo_nm, phase_labels, release_time, scan_um):
    """Method D (needle detector of the physical-feature notebook): matrix = class with the longer release time, eroded 4 px."""
    from skimage.filters import sato
    from skimage.measure import regionprops
    from skimage.morphology import remove_small_objects, skeletonize
    mat_c = int(np.argmax([np.median(release_time[phase_labels == c]) for c in np.unique(phase_labels)]))
    matrix = ndi.binary_erosion(phase_labels == np.unique(phase_labels)[mat_c], iterations=4)
    t = topo_nm - np.median(topo_nm, axis=1, keepdims=True)
    px_nm = scan_um[0] * 1000 / t.shape[1]
    hp = t - ndi.gaussian_filter(t, 300 / px_nm)
    rid = sato(hp, sigmas=[max(0.7, s / px_nm) for s in (40, 60, 80)], black_ridges=False)
    mad = np.median(np.abs(hp - np.median(hp))); L, _ = ndi.label(hp > 6 * mad); part = np.zeros_like(matrix)
    for r in regionprops(L):
        if r.area >= 12 and r.eccentricity < 0.85:
            part[L == r.label] = True
    valid = matrix & ~ndi.binary_dilation(part, iterations=4)
    if valid.sum() < 100:
        return np.zeros(matrix.shape, bool), matrix
    ridges = remove_small_objects((rid > np.percentile(rid[valid], 85)) & valid, max_size=9)
    sk = remove_small_objects(skeletonize(ridges) & valid, max_size=5, connectivity=2)
    Ls, _ = ndi.label(sk, structure=np.ones((3, 3)))
    for r in regionprops(Ls):
        if abs(r.orientation) > np.deg2rad(70):
            sk[Ls == r.label] = False
    return ndi.binary_dilation(sk), matrix


def all_fibre_methods(ft, ph, meta):
    """The four fibre methods. ph = all_phase_methods(...) of the same scan direction.
    Each entry: mask (None = not attempted at this pixel size), search region (the method's own matrix), note."""
    pix = meta["pixel_nm"]; lab5 = ph["labels"]["GMM + mode filter"]; out = {}
    t0 = time.time(); m, ex = fibre_threshold(ft["topo"], lab5, pix)
    out["A: threshold ridge"] = dict(mask=m, region=~ex, seconds=time.time() - t0,
                                     note=None if m is not None else f"not attempted: {pix:.0f} nm/px > 15 nm/px")
    t0 = time.time(); m, p, nseg, ex = fibre_segment_gmm(ft["topo"], lab5, pix)
    note = None if m is not None else f"not attempted: {pix:.0f} nm/px > 15 nm/px"
    if m is not None and nseg < 120:
        note = f"too few ridge segments ({nseg}) to fit"
    out["B: segment-GMM"] = dict(mask=m, prob=p, region=~ex, seconds=time.time() - t0, note=note, n_segments=nseg)
    t0 = time.time()
    try:
        m, conf, ex, cal_nm = fibre_fft_sato(ph["stiff"], ph["slope_clean"], meta["scan_um"], lab5.shape)
        note = None if m is not None else "not attempted: pixels coarser than 60 nm"
        if cal_nm is not None and abs(np.log(cal_nm / pix)) > np.log(1.5):
            note = f"calibration made at {cal_nm:.1f} nm/px, this scan {pix:.1f} nm/px: confidence extrapolated"
        out["C: FFT + Sato confidence"] = dict(mask=m, prob=conf, region=~ex, seconds=time.time() - t0, note=note)
    except Exception as e:                                   # package missing or failing on this scan
        out["C: FFT + Sato confidence"] = dict(mask=None, region=None, seconds=time.time() - t0, note=f"failed: {e}")
    t0 = time.time(); m, mat = fibre_sato_top15(ft["topo"], ph["labels"]["Physical-feature GMM + MRF"], ft["release_time"], meta["scan_um"])
    out["D: Sato top 15 %"] = dict(mask=m, region=mat, seconds=time.time() - t0,
                                   note="relative cut-off: always marks 15 % of the ridge response, even without fibres")
    return out


# ================================================================================================ comparison metrics
def ari(a, b, step=3):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(np.asarray(a).ravel()[::step], np.asarray(b).ravel()[::step]))


def align(lab, ref):
    """Renumber lab's classes to best match ref (Hungarian matching on the overlap table)."""
    from scipy.optimize import linear_sum_assignment
    ka, kb = lab.max() + 1, ref.max() + 1; n = max(ka, kb)
    C = np.zeros((n, n)); np.add.at(C, (lab.ravel(), ref.ravel()), 1)
    r, c = linear_sum_assignment(-C); lut = np.arange(n); lut[r] = c
    return lut[lab]


def consensus(labels, names, ref="GMM + MRF"):
    """Pixel-wise majority vote of the named maps after aligning them to ref; also the number of maps disagreeing."""
    A = np.stack([align(labels[m], labels[ref]) for m in names])
    k = int(A.max()) + 1
    votes = np.stack([(A == c).sum(0) for c in range(k)])
    vote = votes.argmax(0)
    return vote, (A != vote[None]).sum(0), A


def fragmentation(lab):
    return float(100 * ((lab[1:, :] != lab[:-1, :]).sum() + (lab[:, 1:] != lab[:, :-1]).sum()) / lab.size)


def dice_tol(a, b, tol=2):
    if a.sum() + b.sum() == 0:
        return float("nan")
    return float(((a & ndi.binary_dilation(b, iterations=tol)).sum() + (b & ndi.binary_dilation(a, iterations=tol)).sum()) / (a.sum() + b.sum()))
