"""Shared code: data access, split, benchmark masks (official scar.py), classical baselines, official metrics."""
import sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter_kit"))
import scar                                      # official masking tool (unmodified)
from evaluate import compute_metrics             # official metrics (unmodified)

# ---------------------------------------------------------------- data
_cache = {}
def frames():
    if "f" not in _cache: _cache["f"] = pd.read_csv(ROOT / "data/split.csv")
    return _cache["f"]
def images():
    if "i" not in _cache:
        z = np.load(ROOT / "data/images.npz"); _cache["i"] = {k: z[k] for k in z.files}
    return _cache["i"]

def eval_subset(split, n_per_seq=None):
    """Evenly spaced frames per sequence (neighbouring frames are near-duplicates)."""
    f = frames(); f = f[(f.split == split) & f.use]
    if n_per_seq is None: return f
    return pd.concat([g.iloc[np.unique(np.linspace(0, len(g) - 1, min(n_per_seq, len(g))).astype(int))] for _, g in f.groupby("seq")])

# ---------------------------------------------------------------- benchmark masks
def pattern_specs(pattern, f):
    """Official-tool specs for a pattern at (approximately) missing fraction f."""
    if pattern == "random_rows": return [("random_rows", {"fraction": f})]
    if pattern == "random_cols": return [("random_cols", {"fraction": f})]
    if pattern in ("regular_rows", "regular_cols"):
        return [(pattern, {"interval": round(1 / f)} if f <= .5 else {"interval": round(1 / (1 - f)), "keep_every": True, "offset": 0})]
    if pattern == "pixel_runs":                  # every line has runs of 8-16 px; gap sets the fraction
        g = 12 * (1 - f) / f
        return [("pixel_runs", {"fraction_lines": 1.0, "length_range": (8, 16), "gap_range": (max(1, int(round(g * .5))), max(1, int(round(g * 1.5))))})]
    if pattern == "cut": return [("cut", {"frac": 1 - f, "side": "below"})]
    return scar.RECIPES[pattern] if pattern in scar.RECIPES else [(pattern, {})]

# phase-1 benchmark: (pattern, nominal missing fraction or None for tool defaults)
BENCH = [(p, f) for p in ("random_rows", "regular_rows", "pixel_runs") for f in (.25, .5, .75)] + \
        [("random_cols", .25), ("cut", .25), ("lakes", None), ("blobs", None), ("lines", None),
         ("fibonacci", None), ("geometric", None), ("stem_mixed", None)]

def bench_mask(key, shape, pattern, f, seed=1000):
    s = zlib.crc32(f"{key}|{pattern}|{f}|{seed}".encode())      # reproducible, different for every image
    m = scar.make_mask(shape, pattern_specs(pattern, f), seed=s)
    if m.all(): raise ValueError("everything masked")
    return m

# ---------------------------------------------------------------- classical baselines: fn(img_with_nan, mask) -> filled
def _fill1d(x, m, kind):
    """Interpolate each column (slow-scan axis) of x over rows; NaN if a column has no data."""
    from scipy.interpolate import PchipInterpolator, CubicSpline
    out = np.where(m, np.nan, x).astype(float); H = len(x); r = np.arange(H)
    groups = {}
    for c in range(x.shape[1]): groups.setdefault(m[:, c].tobytes(), []).append(c)
    for cols in groups.values():
        k = ~m[:, cols[0]]; n = k.sum(); rk = r[k]
        if n == 0 or n == H: continue
        Y = x[k][:, cols]; lo, hi = rk[0], rk[-1]; q = np.clip(r, lo, hi)       # nearest extrapolation
        if n == 1: v = np.repeat(Y, H, 0)
        elif kind == "linear" or n < 4:
            i = np.clip(np.searchsorted(rk, q, "right") - 1, 0, n - 2); t = ((q - rk[i]) / (rk[i + 1] - rk[i]))[:, None]
            v = Y[i] * (1 - t) + Y[i + 1] * t
        else: v = CubicSpline(rk, Y, axis=0)(q)
        out[np.ix_(~k, cols)] = v[~k]
    return out

def interp_lines(x, m, kind="linear"):
    """Line-wise interpolation along the slow-scan axis; columns with no data fall back to along-row."""
    a = _fill1d(x, m, kind)
    if np.isnan(a).any():
        b = np.isnan(a); a = _fill1d(np.where(b, 0, a).T, b.T, kind).T
    return np.where(np.isnan(a), x[~m].mean(), a)

def biharmonic(x, m):
    from skimage.restoration import inpaint_biharmonic
    lo, s = x[~m].min(), np.ptp(x[~m]) or 1
    return inpaint_biharmonic(np.where(m, 0, (x - lo) / s), m) * s + lo

def cv_inpaint(x, m, flag):
    import cv2
    lo, s = x[~m].min(), np.ptp(x[~m]) or 1
    u = np.where(m, 0, (x - lo) / s * 65535).astype(np.uint16)
    return cv2.inpaint(u, m.astype(np.uint8), 3, flag).astype(float) / 65535 * s + lo

def fourier_pocs(x, m, n_iter=150, floor=2):
    """Periodic baseline (STEM): iterative FFT soft-thresholding with a decreasing threshold and exact
    re-insertion of measured pixels. Only strong spatial frequencies (lattice peaks) survive early on.
    The image is extended by reflection to limit wrap-around; `floor` = final threshold / median |FFT|."""
    mu = x[~m].mean(); y = np.where(m, 0, x - mu); p = 16
    M = np.pad(m, p, mode="reflect"); Y = np.pad(y, p, mode="reflect"); z = Y.copy()
    F = np.abs(np.fft.fft2(Y)); tmax = np.sort(F.ravel())[-2]; noise = np.median(F)
    for t in np.geomspace(tmax, max(noise * floor, tmax * 1e-3), n_iter):
        G = np.fft.fft2(z); A = np.abs(G); z = np.real(np.fft.ifft2(G * np.maximum(1 - t / np.maximum(A, 1e-12), 0)))
        last = z; z = np.where(M, z, Y)
    return last[p:-p, p:-p] + mu

def lattice_part(x, m, b, n_iter=40, n_peaks=6):
    """Periodic part of a graphene STEM image, estimated from MEASURED pixels only (b = biharmonic pre-fill of the same x, m).
    Flatten background and contrast, then alternate: keep the strongest peaks of the first (period 11-16 px) and second (x sqrt(3))
    graphene rings / put the measured pixels back. Returned in raw image units, zero mean."""
    from scipy.ndimage import gaussian_filter
    w = (~m).astype(float); f = np.where(m, b, x); lo = gaussian_filter(f, 8); d = f - lo
    n = gaussian_filter(w, 14) + 1e-3; sc = np.sqrt(gaussian_filter(d * d * w, 14) / n) + 1e-6 * (np.ptp(x[~m]) + 1e-12)
    y = np.where(m, 0, np.clip(d / sc, -4, 4)); p = 16; Y = np.pad(y, p, mode="reflect"); M = np.pad(m, p, mode="reflect"); H, W = Y.shape
    fr = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]); r1 = (fr > 1 / 16) & (fr < 1 / 11); r2 = (fr > 3**.5 / 16) & (fr < 3**.5 / 11)
    iy, ix = np.indices((H, W)); z = Y.copy()
    for t in range(n_iter):
        G = np.fft.fft2(z)
        if t % 10 == 0:                                                # (re)locate the peaks: n_peaks per ring, +-2 bins
            keep = np.zeros((H, W), bool); A = np.abs(G)
            for r in (r1, r2):
                B = np.where(r, A, 0)
                for _ in range(n_peaks):
                    i, j = np.unravel_index(B.argmax(), B.shape)
                    near = (np.minimum((iy - i) % H, (i - iy) % H) <= 2) & (np.minimum((ix - j) % W, (j - ix) % W) <= 2)
                    near |= np.roll(near[::-1, ::-1], (1, 1), (0, 1)); keep |= near & r; B[near] = 0      # with its mirror, so the result is real
        last = np.real(np.fft.ifft2(G * keep)); z = np.where(M, last, Y)
    return last[p:-p, p:-p] * sc

def lattice_of(r, n_peaks=6):
    """Lattice part of a filled STEM image (18 Dec): the image kept only at its lattice peaks, 6 in each of the first two
    graphene rings, +-2 bins with their mirror, found on the image itself."""
    p = 16; Y = np.pad(r-r.mean(), p, mode="reflect"); H, W = Y.shape; G = np.fft.fft2(Y); A = np.abs(G)
    fr = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]); iy, ix = np.indices((H, W)); keep = np.zeros((H, W), bool)
    for ring in ((fr > 1/16) & (fr < 1/11), (fr > 3**.5/16) & (fr < 3**.5/11)):
        B = np.where(ring, A, 0)
        for _ in range(n_peaks):
            i, j = np.unravel_index(B.argmax(), B.shape)
            near = (np.minimum((iy-i) % H, (i-iy) % H) <= 2) & (np.minimum((ix-j) % W, (j-ix) % W) <= 2)
            near |= np.roll(near[::-1, ::-1], (1, 1), (0, 1)); keep |= near & ring; B[near] = 0
    return np.real(np.fft.ifft2(G*keep))[p:-p, p:-p]

BASELINES = {
    "linear": lambda x, m: interp_lines(x, m, "linear"),
    "cubic": lambda x, m: interp_lines(x, m, "cubic"),
    "biharmonic": biharmonic,
    "telea": lambda x, m: cv_inpaint(x, m, 0x1),
    "navier_stokes": lambda x, m: cv_inpaint(x, m, 0x0),
    "fourier_pocs": fourier_pocs,
}

def run_fill(fn, gt, m):
    """Hide the truth (NaN) before calling the method, then copy measured pixels back exactly."""
    x = np.where(m, 0, gt).astype(float)           # zeros, so no method can peek at the truth
    r = fn(x, m); assert np.isfinite(r).all()
    return np.where(m, r, gt)

# ---------------------------------------------------------------- simulated contamination (training/validation augmentation only)
def contaminate(g, rng):
    """SIMULATED bright amorphous clusters on a STEM lattice image: smooth random envelope x granular texture + signal-dependent noise.
    Added after the first STEM test run failed on a real Si cluster (see REPORT, 'post-hoc fix'). Never applied to test data."""
    from scipy.ndimage import gaussian_filter
    H, W = g.shape; n = gaussian_filter(rng.standard_normal((H, W)), rng.uniform(12, 40), mode="wrap"); n = (n-n.mean())/n.std()
    env = 1/(1+np.exp(-(n-rng.uniform(.6, 1.8))/rng.uniform(.03, .25))); t = gaussian_filter(rng.standard_normal((H, W)), rng.uniform(1, 3)); t = 1+rng.uniform(.1, .5)*t/t.std()
    add = env*np.clip(t, 0, None)*rng.uniform(2, 9)*g.mean(); return np.clip(g+add+rng.standard_normal((H, W))*np.sqrt(add*g.mean())*rng.uniform(.2, .8), 0, None)
