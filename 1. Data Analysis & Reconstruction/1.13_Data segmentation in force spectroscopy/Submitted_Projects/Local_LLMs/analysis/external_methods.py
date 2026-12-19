"""Two segmentation pipelines written elsewhere in this project, wrapped so the comparison notebook can run them.

1. Slope k-means + FFT/Sato lamella confidence
   Source: wavemode_lamella_package/ in this repository (segment_wavemode.py, nhf_to_images.py, calibration.json).
   Imported as is; nothing is re-implemented. Phases: k-means (k = 2) on the unloading slope.
   Fibres ("lamellae"): oriented FFT band-pass + Sato ridge filter on the slope map, converted to a
   probability with a logistic calibration fitted on six hand-labelled patches; mapped at >= 40 %.

2. Physical-feature GMM + Potts MRF, with a topography needle detector
   Source: a separate team notebook (phase_separation_local.ipynb, not in this repository). The functions below
   are copied from its "Helpers" cell with its default settings; only the plotting was left out.
   Phases: five physical features (adhesion, loading stiffness, dissipation, release time, suddenness),
   robust z-scores, within-cluster line/column correction, full-covariance GMM (k = 2), Potts MRF (ICM).
   Fibres ("needles"): Sato ridge filter on high-pass topography, top 15 % of the response in the matrix,
   skeletonised, near-vertical pieces removed; drawn one pixel wider, as in the source notebook.

Both results are cached in analysis/cache/external (the force-curve step takes minutes per scan direction).
"""
import os
import sys
from pathlib import Path

try:
    import h5py
except ImportError:
    # h5py's DLLs can be blocked by Windows Application Control. Both pipelines only read groups, datasets and attributes,
    # so the pure-Python reader used by the rest of this project (pyfive, via nhf_reader) stands in for it.
    # pyfive returns text attributes as bytes, so they are decoded to str as h5py does.
    import types
    import nhf_reader  # noqa: F401  (installs the numcodecs stub pyfive needs)
    import pyfive

    def _dec(v):
        return v.decode() if isinstance(v, bytes) else v

    def _wrap(o):
        return _Group(o) if isinstance(o, pyfive.Group) else _Dataset(o) if isinstance(o, pyfive.Dataset) else o

    class _Node:
        def __init__(self, o):
            self._o = o
            self.attrs = {k: _dec(v) for k, v in o.attrs.items()}

        def __getattr__(self, name):
            return getattr(self._o, name)

    class _Group(_Node):
        def __getitem__(self, k):
            return _wrap(self._o[k])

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
            try:
                self._o.close()
            except Exception:
                pass

    h5py = types.ModuleType("h5py")
    h5py.File, h5py.Group, h5py.Dataset = _File, _Group, _Dataset
    sys.modules["h5py"] = h5py
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, label
from skimage.filters import sato
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects, skeletonize
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SLOPE_PKG = ROOT / "wavemode_lamella_package"
CACHE = HERE / "cache" / "external"
SEG_NAME = {"forward": "Forward", "backward": "Backward"}


# ======================================================================================================
# 1. Slope k-means + FFT/Sato lamella confidence (imported from the package)
# ======================================================================================================
def _slope_pkg():
    if not SLOPE_PKG.exists():
        raise FileNotFoundError(f"slope k-means package not found at {SLOPE_PKG}")
    if str(SLOPE_PKG) not in sys.path:
        sys.path.insert(0, str(SLOPE_PKG))
    import matplotlib
    backend = matplotlib.get_backend()
    import segment_wavemode          # its nhf_to_images.py switches matplotlib to "Agg" on import ...
    matplotlib.use(backend)          # ... which would stop a notebook from showing figures, so switch back
    return segment_wavemode


def slope_kmeans(path, direction="forward"):
    """Runs the package's steps 1-3 on one scan direction.

    Returns phases (1 = stiff domains), lamella (bool, confidence >= 40 %), possible (20-40 %), confidence,
    mask (pixels the package leaves out of the lamella search: stiff domains, particles, rims), pixel_nm.
    """
    sw = _slope_pkg()
    CACHE.mkdir(parents=True, exist_ok=True)
    R = sw.load_maps(path, SEG_NAME[direction], cache=CACHE)
    r = sw.segment_maps(R)
    none = r["lamella"] is None
    z = np.zeros(r["stiff"].shape, bool)
    return dict(phases=r["stiff"].astype(int), lamella=z if none else r["lamella"], possible=z if none else r["possible"],
                confidence=None if none else r["confidence"], mask=r["mask"], pixel_nm=r["pixel_nm"], slope=r["slope_clean"])


# ======================================================================================================
# 2. Physical-feature GMM + Potts MRF, and the topography needle detector (copied from the notebook)
# ======================================================================================================
WF = "Fast In Deflection (16bit)"
FEATURES = ["adhesion", "stiffness", "dissipation", "release_time", "suddenness"]
K_CORR = 2
BAD_LINE_MAD = 6
BETA = 1.0
N_FIT = 40_000
SEED = 0


def _phys(ds, raw):
    a = ds.attrs
    rmin, rmax = a["signal_minmax"]
    pmin, pmax = a["signal_calibration_min"], a["signal_calibration_max"]
    return (pmin + (raw.astype(np.float32) - rmin) * np.float32((pmax - pmin) / (rmax - rmin))).astype(np.float32)


def load_waveforms(path, segment="Forward"):
    with h5py.File(path, "r") as f:
        g = f["group_0000"]
        meta = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in g.attrs.items()}
        sens = np.float32(meta["spm_probe_calibration_deflection_sensitivity"])
        free = next(_phys(d, d[()]) for d in g.values()
                    if isinstance(d, h5py.Dataset) and d.attrs.get("signal_name") == "WaveMode Free Wave")
        sg = next(s for s in g.values() if isinstance(s, h5py.Group) and s.attrs["segment_name"] == segment)
        ny, nx = (int(v) for v in sg.attrs["rect_axis_size"])
        for d in sg.values():
            name = d.attrs.get("signal_name")
            if name == WF:
                waves = _phys(d, d[()]).reshape(ny, nx, -1) * sens
            elif name == "Topography":
                topo = d[()].reshape(ny, nx)
    return waves, free, topo, meta


def baseline_mask(n, meta):
    ph = np.arange(n) / n
    lo, hi = meta["wavemode_baseline_window_begin"], meta["wavemode_baseline_window_end"]
    return (ph >= lo) | (ph < hi) if lo > hi else (ph >= lo) & (ph < hi)


def interaction_nm(waves, free, meta):
    m = baseline_mask(waves.shape[2], meta)
    X = waves - waves[:, :, m].mean(2, keepdims=True) - (free - free[m].mean())[None, None]
    return (X.reshape(-1, waves.shape[2]) * 1e9).astype(np.float32)


def split_lp_hp(X, fs, cutoff):
    f = np.fft.rfftfreq(X.shape[1], 1 / fs)
    w = np.clip((1.25 * cutoff - f) / (0.5 * cutoff), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    lp = np.fft.irfft(np.fft.rfft(X, axis=1) * w, n=X.shape[1], axis=1).astype(np.float32)
    return lp, (X - lp).astype(np.float32)


def _gather(A, start, length):
    idx = np.clip(start[:, None] + np.arange(length)[None, :], 0, A.shape[1] - 1)
    return A[np.arange(A.shape[0])[:, None], idx]


def extract_features(X, free, meta, cutoff=40e3, chunk=16384):
    n = X.shape[1]; fs = meta["wavemode_frequency"] * n; dt = 1 / fs
    k = meta["spm_probe_calibration_spring_constant"]; f0 = meta["spm_probe_calibration_resonance_frequency"]
    t_us = np.arange(n) * dt * 1e6
    m = baseline_mask(n, meta)
    z = (free - free[m].mean()) * 1e9
    dz = np.roll(z, -1) - z
    per = int(round(fs / f0)); ker = np.ones(per) / per; t2 = np.arange(2 * n) * dt
    i4 = int(round(4e-6 / dt)); w0, w1 = i4, int(round(40e-6 / dt))
    tw = np.arange(w0, w1) * dt; tc = tw - tw.mean()
    push = (t_us > 80) & (t_us < 125); pull = (t_us > 110) & (t_us < 200)
    L = int(round(14e-6 / dt)); back = int(round(18e-6 / dt))
    names = ["adhesion", "peak_force", "stiffness", "dissipation", "release_time", "suddenness"]
    out = {f: np.empty(len(X), np.float32) for f in names}
    for s in range(0, len(X), chunk):
        lp, hp = split_lp_hp(X[s:s + chunk], fs, cutoff)
        F = lp * k; rows = np.arange(len(F))
        ipk = np.argmax(np.where(push, F, -np.inf), axis=1)
        imin = np.argmin(np.where(pull, F, np.inf), axis=1); fmin = F[rows, imin]
        after = (np.arange(n)[None, :] > imin[:, None]) & (F > fmin[:, None] / 2)
        irel = np.where(after.any(1), np.argmax(after, axis=1), imin)
        st = ipk - back
        Fw = _gather(F, st, L); Zw = z[np.clip(st[:, None] + np.arange(L)[None, :], 0, n - 1)]
        Zc = Zw - Zw.mean(1, keepdims=True)
        slope = ((Fw - Fw.mean(1, keepdims=True)) * Zc).sum(1) / (Zc ** 2).sum(1)
        zz = np.concatenate([hp, hp], 1) * np.exp(-2j * np.pi * f0 * t2)[None, :]
        zr = np.apply_along_axis(lambda r: np.convolve(r, ker, "same"), 1, zz.real)
        zi = np.apply_along_axis(lambda r: np.convolve(r, ker, "same"), 1, zz.imag)
        E = np.log(np.maximum(_gather(2 * np.hypot(zr, zi), irel + w0, w1 - w0), 1e-6))
        sE = ((E - E.mean(1, keepdims=True)) * tc).sum(1) / (tc ** 2).sum()
        amp = np.exp(E.mean(1) + sE * (i4 * dt - tw.mean())) * k
        out["adhesion"][s:s + chunk] = -fmin
        out["peak_force"][s:s + chunk] = F[rows, ipk]
        out["stiffness"][s:s + chunk] = -slope
        out["dissipation"][s:s + chunk] = -(F * dz[None, :]).sum(1)
        out["release_time"][s:s + chunk] = t_us[irel]
        out["suddenness"][s:s + chunk] = amp / np.maximum(-fmin, 0.5)
    return out


def robust_z(V, mask=None):
    ref = V if mask is None else V[mask]
    med = np.median(ref, 0); mad = np.median(np.abs(ref - med), 0) * 1.4826
    return (V - med) / np.where(mad > 0, mad, 1)


def fit_gmm(Z, k, seed=SEED, mask=None):
    pool = np.flatnonzero(mask) if mask is not None else np.arange(len(Z))
    idx = np.random.default_rng(seed).choice(pool, min(N_FIT, len(pool)), replace=False)
    g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(Z[idx])
    return g, g.bic(Z[idx])


def line_column_correction(V, labels, shape, good):
    ny, nx = shape; K = labels.max() + 1; lab2 = labels.reshape(ny, nx); g2 = good.reshape(ny, nx); V = V.copy()
    for j in range(V.shape[1]):
        f = V[:, j].reshape(ny, nx)
        mu = np.array([np.median(f[(lab2 == c) & g2]) for c in range(K)])
        r = np.where(g2, f - mu[lab2], np.nan)
        row = np.nan_to_num(np.nanmedian(r, axis=1)); r = r - row[:, None]
        col = np.nan_to_num(np.nanmedian(r, axis=0))
        V[:, j] = (f - row[:, None] - col[None, :]).ravel()
    return V


def prepare(feats, shape):
    ny, nx = shape
    V = robust_z(np.column_stack([feats[f] for f in FEATURES]).astype(np.float64))
    good = np.ones(len(V), bool)
    for _ in range(3):
        g, _ = fit_gmm(V, K_CORR, mask=good)
        V = robust_z(line_column_correction(V, g.predict(V), shape, good), good)
    if BAD_LINE_MAD:
        d = np.median(np.abs(V).reshape(ny, nx, -1).sum(2), axis=1)
        bad = d > np.median(d) + BAD_LINE_MAD * 1.4826 * np.median(np.abs(d - np.median(d)))
        good = np.repeat(~bad, nx)
        V = robust_z(V, good)
    return V, good


def mrf_smooth(logp, shape, beta=BETA, n_iter=10):
    ny, nx = shape; K = logp.shape[1]; L = logp.reshape(ny, nx, K); lab = L.argmax(2)
    if beta <= 0:
        return lab
    for _ in range(n_iter):
        oh = np.eye(K, dtype=np.float32)[lab]; nb = np.zeros_like(oh)
        nb[1:] += oh[:-1]; nb[:-1] += oh[1:]; nb[:, 1:] += oh[:, :-1]; nb[:, :-1] += oh[:, 1:]
        new = (L + beta * nb).argmax(2)
        if (new == lab).all():
            break
        lab = new
    return lab


def cluster_k(V, good, shape, k=2):
    g, _ = fit_gmm(V, k, mask=good)
    P = g.predict_proba(V)
    order = np.argsort(-np.bincount(P.argmax(1)[good], minlength=k))      # 0 = largest cluster
    logp = np.log(np.maximum(P[:, order], 1e-12))
    logp[~good] = 0
    sm = mrf_smooth(logp, shape)
    sm[~good.reshape(shape)] = -1
    return sm


def needle_mask(topo_m, matrix, size_um):
    t = topo_m * 1e9; t = t - np.median(t, axis=1, keepdims=True)
    px_nm = size_um * 1000 / t.shape[1]
    hp = t - gaussian_filter(t, 300 / px_nm)
    rid = sato(hp, sigmas=[max(0.7, s / px_nm) for s in (40, 60, 80)], black_ridges=False)
    mad = np.median(np.abs(hp - np.median(hp))); L, _ = label(hp > 6 * mad); part = np.zeros_like(matrix)
    for r in regionprops(L):
        if r.area >= 12 and r.eccentricity < 0.85:
            part[L == r.label] = True
    valid = matrix & ~binary_dilation(part, iterations=4)
    ridges = remove_small_objects((rid > np.percentile(rid[valid], 85)) & valid, max_size=9)
    sk = remove_small_objects(skeletonize(ridges) & valid, max_size=5, connectivity=2)
    Ls, _ = label(sk, structure=np.ones((3, 3)))
    for r in regionprops(Ls):
        if abs(r.orientation) > np.deg2rad(70):
            sk[Ls == r.label] = False
    return sk


def _fill_lines(lab):
    """Lines the method excludes (label -1) take the label of the nearest kept line, so every pixel has a class."""
    bad = (lab < 0).all(1)
    if not bad.any() or bad.all():
        return np.maximum(lab, 0)
    ok = np.flatnonzero(~bad)
    near = ok[np.abs(np.arange(len(lab))[:, None] - ok[None, :]).argmin(1)]
    return lab[near]


def physical_gmm_mrf(path, direction="forward"):
    """k = 2 phase map (all pixels labelled), needle mask, excluded lines and the five features."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{Path(path).stem}_{direction}_physfeat.npz"
    if f.exists():
        z = np.load(f); feats = {k: z[k] for k in z.files if k not in ("topo", "size_um")}; topo, size_um = z["topo"], float(z["size_um"])
    else:
        waves, free, topo, meta = load_waveforms(path, SEG_NAME[direction])
        X = interaction_nm(waves, free, meta); del waves
        feats = extract_features(X, free, meta); del X
        size_um = float(meta["rect_axis_range"][0] * 1e6)
        np.savez_compressed(f, topo=topo, size_um=size_um, **feats)
    shape = topo.shape
    V, good = prepare(feats, shape)
    sm = cluster_k(V, good, shape, 2)
    excluded_lines = (sm < 0).all(1)
    base = _fill_lines(sm)
    # needles, exactly as the source notebook: matrix = cluster with the longer release time, eroded by 4 px
    rt = feats["release_time"].reshape(shape)
    mat_c = int(np.argmax([np.median(rt[base == c]) for c in range(2)]))
    matrix = binary_erosion(base == mat_c, iterations=4)
    nd = needle_mask(topo, matrix, size_um)
    return dict(phases=base, needles=binary_dilation(nd), needle_skeleton=nd, matrix=matrix,
                excluded_lines=excluded_lines, feats={k: v.reshape(shape) for k, v in feats.items()})
