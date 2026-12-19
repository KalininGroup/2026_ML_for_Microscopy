"""Shared code: reading, masks, metrics, reconstructors, uncertainty.

Data: SICM height maps exported from Gwyddion as 16-bit PNG, 200x300,
each frame independently stretched to 0..65535. We divide by 65535 and work
in [0, 1] of the per-frame range. No absolute height is claimed anywhere.
Rows are scan lines (verified: mean |d/drow| = 0.00426 > mean |d/dcol| =
0.00264 over 10 frames).
"""
import os
import re
import json
import glob
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.restoration import inpaint_biharmonic

DEV_SESSIONS = ["2020-06-04", "2020-06-05", "2020-06-09", "2020-06-10", "2020-06-11"]
HELD_SESSIONS = ["2020-06-16", "2020-06-17"]
CADENCE = 500  # seconds between consecutive scans


# ---------------------------------------------------------------- reading
def load_frame(path):
    """Production reader. Returns float32 in [0, 1] of the per-frame range.

    Pillow hands a 16-bit PNG back as uint16 on some versions and as int32
    (mode "I") on others, so the scale is taken from the integer width rather
    than from the dtype name. A control caught this: on a machine where the
    array came back int32, the unscaled frames put every error in raw counts.
    """
    a = np.asarray(Image.open(path))
    if np.issubdtype(a.dtype, np.integer):
        denom = 255.0 if a.dtype.itemsize == 1 else 65535.0
        return a.astype(np.float32) / denom
    return a.astype(np.float32)


def index_sequences(image_dir):
    """Group timestamped PNG frames into per-session, time-ordered sequences."""
    pat = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})__(\d{4})")
    seqs = {}
    for f in sorted(glob.glob(os.path.join(image_dir, "*.png"))):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        day = m.group(1)
        t = int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        seqs.setdefault(day, []).append((t, f))
    for d in seqs:
        seqs[d].sort()
    return seqs


def triplets(seqs, sessions, cadence=CADENCE, tol=5):
    """(prev2, prev, cur) file triplets at exactly the nominal cadence.

    Frames across a recording gap are excluded, so every pair is 500 s apart.
    """
    out = []
    for d in sessions:
        v = seqs.get(d, [])
        for i in range(2, len(v)):
            if abs(v[i][0] - v[i - 1][0] - cadence) <= tol and \
               abs(v[i - 1][0] - v[i - 2][0] - cadence) <= tol:
                out.append((d, v[i - 2][1], v[i - 1][1], v[i][1]))
    return out


# ---------------------------------------------------------------- masks
# Convention: `miss` is a boolean array, True where the pixel was NOT measured.
MASK_TYPES = ["lines_regular", "lines_random", "pixels", "holes", "region", "earlystop"]
# "pixel_runs" is evaluated separately by src/run_pixelruns.py, with the method
# and the uncertainty model already frozen, so it is not in MASK_TYPES.


def make_mask(shape, kind, frac, rng):
    h, w = shape
    miss = np.zeros(shape, dtype=bool)
    if kind == "lines_regular":
        # a strictly periodic skip pattern, with the period taken from whichever
        # side of 1/2 the requested fraction falls on, so 25 / 50 / 75 % missing
        # become "drop every 4th line", "every 2nd line", "keep every 4th line".
        if frac <= 0.5:
            k = max(2, int(round(1.0 / max(frac, 1e-6))))
            miss[::k] = True
        else:
            k = max(2, int(round(1.0 / max(1.0 - frac, 1e-6))))
            keep = np.zeros(h, dtype=bool)
            keep[::k] = True
            miss[~keep] = True
    elif kind == "lines_random":
        nmiss = int(round(h * frac))
        rows = rng.choice(h, nmiss, replace=False)
        miss[rows] = True
    elif kind == "pixels":
        miss = rng.random(shape) < frac
    elif kind == "holes":
        side = 12
        target = int(round(h * w * frac))
        placed = 0
        guard = 0
        while placed < target and guard < 10000:
            guard += 1
            r = rng.integers(0, h - side)
            c = rng.integers(0, w - side)
            blk = miss[r:r + side, c:c + side]
            placed += int((~blk).sum())
            blk[:] = True
        miss = miss
    elif kind == "region":
        # one rectangle of the requested area, centred at a random place
        area = h * w * frac
        rh = int(round(np.sqrt(area * h / w)))
        rw = int(round(area / max(rh, 1)))
        rh, rw = min(rh, h), min(rw, w)
        r = rng.integers(0, h - rh + 1)
        c = rng.integers(0, w - rw + 1)
        miss[r:r + rh, c:c + rw] = True
    elif kind == "pixel_runs":
        # runs of consecutive missing pixels along the scan direction, the
        # damage a scan gets when the tip loses contact for part of a line
        run = 20
        target = int(round(h * w * frac))
        placed = 0
        guard = 0
        while placed < target and guard < 20000:
            guard += 1
            r = int(rng.integers(0, h))
            c = int(rng.integers(0, max(1, w - run)))
            seg = miss[r, c:c + run]
            placed += int((~seg).sum())
            seg[:] = True
    elif kind == "earlystop":
        nmiss = int(round(h * frac))
        miss[h - nmiss:] = True
    else:
        raise ValueError(kind)
    return miss


# ---------------------------------------------------------------- metrics
def _ssim_masked(a, b, miss, data_range=1.0):
    """SSIM restricted to missing pixels: local 7x7 SSIM map, averaged over the
    missing pixels only.

    Conventions follow the hackathon's own evaluate.py, which calls
    scikit-image with its defaults: uniform 7x7 windows, no Gaussian weighting,
    and sample covariances (the N/(N-1) factor)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    k = 7
    npix = k * k
    cov_norm = npix / (npix - 1.0)
    f = lambda x: ndimage.uniform_filter(x, k, mode="nearest")
    mu_a, mu_b = f(a), f(b)
    saa = cov_norm * (f(a * a) - mu_a ** 2)
    sbb = cov_norm * (f(b * b) - mu_b ** 2)
    sab = cov_norm * (f(a * b) - mu_a * mu_b)
    num = (2 * mu_a * mu_b + C1) * (2 * sab + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2)
    smap = num / den
    return float(smap[miss].mean())


def metrics(truth, recon, miss, data_range=None):
    """Metrics on the missing pixels, in the hackathon evaluate.py conventions.

    MSE, PSNR, SSIM, Pearson r, MAE, max error and NRMSE as RMSE divided by the
    data range, plus the two plausibility measures that script reports:
    the Pearson correlation of gradient magnitude and the Wasserstein distance
    between the true and reconstructed value distributions inside the gaps,
    as a fraction of the range. `data_range` defaults to max - min of the truth,
    as it does there; for these frames that is exactly 1.
    """
    if data_range is None:
        data_range = float(truth.max() - truth.min()) or 1.0
    n = int(miss.sum())
    if n == 0:
        return dict(n=0, mse=None, psnr=None, ssim=None, r=None, rmse=None,
                    mae=None, max_error=None, nrmse_range=None,
                    grad_r=None, dist_dist=None)
    t = truth[miss].astype(np.float64)
    p = recon[miss].astype(np.float64)
    mse = float(np.mean((t - p) ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))
    if t.std() < 1e-12 or p.std() < 1e-12:
        r = float("nan")
    else:
        r = float(np.corrcoef(t, p)[0, 1])
    ssim = _ssim_masked(truth, recon, miss, data_range)
    gg = np.hypot(*np.gradient(truth.astype(np.float64)))
    gr = np.hypot(*np.gradient(recon.astype(np.float64)))
    ga, gb = gg[miss], gr[miss]
    grad_r = float(np.corrcoef(ga, gb)[0, 1]) if (ga.std() > 1e-12 and
                                                  gb.std() > 1e-12) else float("nan")
    from scipy.stats import wasserstein_distance
    dd = float(wasserstein_distance(t, p) / data_range)
    return dict(n=n, mse=mse, rmse=float(np.sqrt(mse)), psnr=psnr, ssim=ssim,
                r=r, mae=float(np.mean(np.abs(t - p))),
                max_error=float(np.max(np.abs(t - p))),
                nrmse_range=float(np.sqrt(mse) / data_range),
                grad_r=grad_r, dist_dist=dd)


# ---------------------------------------------------------------- helpers
def fit_affine(prev, cur, obs):
    """Least-squares a, b with cur ~= a*prev + b, fitted on observed pixels only."""
    x = prev[obs].astype(np.float64)
    y = cur[obs].astype(np.float64)
    if x.size < 10 or x.std() < 1e-9:
        return 1.0, float(y.mean() - x.mean()) if x.size else 0.0
    a = float(np.cov(x, y, bias=True)[0, 1] / max(np.var(x), 1e-12))
    b = float(y.mean() - a * x.mean())
    return a, b


def normalised_convolution(values, weights, sigma):
    """Gaussian normalised convolution: smooth values where weights > 0 and
    spread them into the zero-weight gaps."""
    num = ndimage.gaussian_filter(values * weights, sigma, mode="nearest")
    den = ndimage.gaussian_filter(weights, sigma, mode="nearest")
    return num / np.maximum(den, 1e-8)


def multiscale_fill(values, obs, sigmas=(1.5, 4, 10, 25, 60)):
    """Coarse-to-fine normalised convolution: observed pixels are kept, gaps
    get the finest scale that has support nearby."""
    w = obs.astype(np.float32)
    out = np.zeros_like(values)
    filled = np.zeros(values.shape, dtype=bool)
    out[obs] = values[obs]
    filled |= obs
    for s in sigmas:
        den = ndimage.gaussian_filter(w, s, mode="nearest")
        ok = den > 0.02
        new = ok & (~filled)
        if new.any():
            est = normalised_convolution(values, w, s)
            out[new] = est[new]
            filled |= new
    if not filled.all():
        out[~filled] = values[obs].mean() if obs.any() else 0.0
    return out


# ---------------------------------------------------------------- methods
def recon_rowinterp(cur, miss):
    """Column-wise linear interpolation over rows. The natural baseline for
    skipped scan lines; for other masks it still works column by column."""
    out = cur.copy()
    out[miss] = np.nan
    h = out.shape[0]
    rows = np.arange(h, dtype=np.float64)
    for c in range(out.shape[1]):
        col = out[:, c]
        good = ~np.isnan(col)
        if good.sum() == 0:
            col[:] = np.nanmean(cur[~miss]) if (~miss).any() else 0.0
        elif good.sum() < h:
            col[~good] = np.interp(rows[~good], rows[good], col[good])
    return out


def recon_biharmonic(cur, miss):
    work = cur.copy()
    work[miss] = 0.0
    return inpaint_biharmonic(work, miss).astype(np.float32)


def recon_prev_affine(cur, miss, prev):
    """Affine-matched previous-frame copy: measured pixels kept, gaps taken
    from a*prev + b with a, b fitted on the measured pixels."""
    obs = ~miss
    a, b = fit_affine(prev, cur, obs)
    out = cur.copy()
    out[miss] = (a * prev + b)[miss]
    return out, (a, b)


_GP_PARAMS = None


def gp_params():
    """Kernel parameters for the GP baseline, tuned on development data by
    src/tune_gp.py. Falls back to a stated guess if the file is absent."""
    global _GP_PARAMS
    if _GP_PARAMS is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "results", "gp_params.json")
        try:
            with open(path) as fh:
                d = json.load(fh)
            _GP_PARAMS = (float(d["length"]), float(d["noise"]), True)
        except (OSError, ValueError, KeyError):
            _GP_PARAMS = (3.0, 1e-3, False)
    return _GP_PARAMS


def recon_gp_lines(cur, miss, length=None, noise=None):
    """Exact 1-D GP over the 200 rows, one shared kernel for all 300 columns,
    conditioned on the measured rows. Only valid when whole rows are missing."""
    if length is None or noise is None:
        L, N, _ = gp_params()
        length = L if length is None else length
        noise = N if noise is None else noise
    h = cur.shape[0]
    row_missing = miss.all(axis=1)
    row_obs = ~miss.any(axis=1)
    if not (row_missing | row_obs).all() or not row_obs.any() or not row_missing.any():
        return None, None
    idx = np.arange(h, dtype=np.float64)
    d = idx[:, None] - idx[None, :]
    K = np.exp(-0.5 * (d / length) ** 2)
    io = np.flatnonzero(row_obs)
    im = np.flatnonzero(row_missing)
    Koo = K[np.ix_(io, io)] + noise * np.eye(len(io))
    Kmo = K[np.ix_(im, io)]
    L = np.linalg.cholesky(Koo)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, cur[io] - cur[io].mean(0)))
    mean = Kmo @ alpha + cur[io].mean(0)
    v = np.linalg.solve(L, Kmo.T)
    var = np.clip(np.diag(K[np.ix_(im, im)]) - (v ** 2).sum(0), 0, None)
    out = cur.copy()
    out[im] = mean
    sd = np.zeros_like(cur)
    sd[im] = np.sqrt(var)[:, None] * cur[io].std()
    return out, sd


def recon_kalman(cur, miss, prev, inno_sigmas=(1.5, 4, 10, 25, 60)):
    """Predict-then-update.

    prior      = a*prev + b, a, b fitted on the measured pixels of cur
    innovation = cur - prior, known only on the measured pixels
    posterior  = prior + (innovation filled into the gaps)

    The filling is multiscale normalised convolution, so a gap takes the
    finest innovation scale that has measured support nearby. Measured pixels
    are returned untouched, so the reconstruction is exactly faithful to the
    data that was actually scanned.
    """
    obs = ~miss
    a, b = fit_affine(prev, cur, obs)
    prior = a * prev + b
    inno = np.zeros_like(cur)
    inno[obs] = cur[obs] - prior[obs]
    inno_filled = multiscale_fill(inno, obs, inno_sigmas)
    out = prior + inno_filled
    out[obs] = cur[obs]
    return out, prior, inno_filled, (a, b)


def gate_weight(prev2, prev, miss, spatial=None):
    """How much to trust the temporal prior, measured one step behind.

    Replay the *same* mask on the previous frame pair: reconstruct `prev` from
    `prev2` through both routes, and score them on the pixels the mask hides,
    whose true values are known because `prev` was already scanned. The
    surrogate has the same sparsity, the same mask geometry and the same
    cadence as the real problem, and it uses nothing from the current frame.

    An inner hold-out of measured pixels was tried first and rejected: hiding
    measured rows makes the surrogate sparser than the real problem, which
    favours the temporal route whatever the data says (plant: it chose
    w = 0.90 on a smooth surface where the temporal route was 6.5 % worse).

    Returns w in [0, 1] from the closed-form least-squares blend.
    """
    if spatial is None:
        spatial = recon_spatial_only
    k, _, _, _ = recon_kalman(prev, miss, prev2)
    s = spatial(prev, miss)
    y = prev[miss].astype(np.float64)
    pk = k[miss].astype(np.float64)
    ps = s[miss].astype(np.float64)
    d = pk - ps
    den = float((d * d).sum())
    if den < 1e-18:
        return 0.5
    return float(np.clip(((y - ps) * d).sum() / den, 0.0, 1.0))


SIMPLEX = None


def _simplex_grid(step=0.05):
    global SIMPLEX
    if SIMPLEX is None:
        g = []
        n = int(round(1.0 / step))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                g.append((i / n, j / n, 1.0 - i / n - j / n))
        SIMPLEX = np.array(g, dtype=np.float64)
    return SIMPLEX


def gate_weights3(prev2, prev, miss, spatial=None):
    """Trust in three routes, measured one step behind.

    The routes are the full filter (prior plus filled innovation), the prior
    alone (affine-matched previous frame, no innovation), and the spatial
    reconstruction that ignores time. Replay the same mask on the previous
    frame pair, score all three on the pixels the mask hides, and pick the
    convex combination that minimises squared error on them. Nothing from the
    current frame is used.

    The prior-alone route exists because the innovation filler does not decay
    with distance: far inside a large gap it keeps adding an average
    innovation that the data no longer supports. On development data the plain
    previous frame beat the two-route filter on scans that stopped early
    (0.2097 against 0.2174), which is what this third route repairs.
    """
    if spatial is None:
        spatial = recon_spatial_only
    k, prior, _, _ = recon_kalman(prev, miss, prev2)
    s = spatial(prev, miss)
    y = prev[miss].astype(np.float64)
    P = np.stack([k[miss], prior[miss], s[miss]]).astype(np.float64)
    W = _simplex_grid()
    resid = W @ P - y[None, :]
    best = int(np.argmin((resid * resid).sum(axis=1)))
    return tuple(float(x) for x in W[best])


def recon_kalman_gated3(cur, miss, prev, prev2=None, w3=None, spatial=None,
                        s_full=None, k_full=None):
    """Production method: the three-route gated filter."""
    obs = ~miss
    if spatial is None:
        spatial = recon_spatial_only
    kk, prior, _, ab = recon_kalman(cur, miss, prev)
    if k_full is None:
        k_full = kk
    if s_full is None:
        s_full = spatial(cur, miss)
    if w3 is None:
        w3 = (1.0, 0.0, 0.0) if prev2 is None else \
            gate_weights3(prev2, prev, miss, spatial)
    w_k, w_p, w_s = w3
    out = w_k * k_full + w_p * prior + w_s * s_full
    out[obs] = cur[obs]
    return out, dict(w_kalman=w_k, w_prior=w_p, w_spatial=w_s,
                     a=ab[0], b=ab[1])


def recon_kalman_gated(cur, miss, prev, prev2=None, w=None, spatial=None,
                       s_full=None, k_full=None):
    """Production method. Kalman update with the trust in the temporal prior
    set per frame by `gate_weight` on the previous frame pair.

        out = w * kalman + (1 - w) * spatial_only,  w in [0, 1]

    The plant showed the temporal prior can hurt when the surface is smooth
    relative to the measured line spacing, so the weight has to be measured,
    not assumed. Measured pixels are returned untouched.
    """
    obs = ~miss
    if spatial is None:
        spatial = recon_spatial_only
    if k_full is None:
        k_full = recon_kalman(cur, miss, prev)[0]
    _, prior, inno, ab = recon_kalman(cur, miss, prev)
    if s_full is None:
        s_full = spatial(cur, miss)
    if w is None:
        w = 0.5 if prev2 is None else gate_weight(prev2, prev, miss, spatial)
    out = w * k_full + (1.0 - w) * s_full
    out[obs] = cur[obs]
    return out, dict(w=float(w), a=ab[0], b=ab[1])


def recon_spatial_only(cur, miss):
    """Our filling machinery without the temporal prior; isolates how much of
    the gain comes from the previous frame and how much from the smoother."""
    obs = ~miss
    base = np.zeros_like(cur)
    base[obs] = cur[obs]
    out = multiscale_fill(base, obs)
    out[obs] = cur[obs]
    return out


# ------------------------------------------------------- uncertainty features
def dist_to_measured(miss):
    """Euclidean distance from each pixel to the nearest measured pixel."""
    return ndimage.distance_transform_edt(miss).astype(np.float32)


def motion_proxy(prev, prev2, smooth=4.0):
    """How much the sample moved last step, per pixel, from frames the method
    is allowed to see: |prev - (a*prev2 + b)|, smoothed."""
    a, b = fit_affine(prev2, prev, np.ones(prev.shape, bool))
    m = np.abs(prev - (a * prev2 + b))
    return ndimage.gaussian_filter(m, smooth, mode="nearest").astype(np.float32)


def local_roughness(cur, obs, smooth=4.0):
    """Local texture scale from the measured pixels only."""
    w = obs.astype(np.float32)
    mu = normalised_convolution(cur * w, w, smooth)
    var = normalised_convolution((cur ** 2) * w, w, smooth) - mu ** 2
    return np.sqrt(np.clip(var, 0, None)).astype(np.float32)


def sigma_features(miss, prev, prev2, cur):
    """Design matrix for the per-pixel sigma model. Every feature is computable
    at prediction time: it uses the mask, the measured pixels and past frames."""
    obs = ~miss
    d = dist_to_measured(miss)
    mo = motion_proxy(prev, prev2)
    ro = local_roughness(cur, obs)
    X = np.stack([
        np.ones(d.shape, np.float32),
        np.log1p(d),
        np.log1p(1e4 * mo),
        np.log1p(1e4 * ro),
    ], axis=-1)
    return X


def sigma_predict(X, coef):
    return np.exp(X @ np.asarray(coef, np.float64)).astype(np.float32)


def coverage(err, sigma, q, levels=(0.50, 0.80, 0.90, 0.95)):
    """Empirical coverage of the conformal intervals +- q[level]*sigma."""
    out = {}
    for lv in levels:
        out[f"cov{int(lv * 100)}"] = float(np.mean(np.abs(err) <= q[lv] * sigma))
    return out
