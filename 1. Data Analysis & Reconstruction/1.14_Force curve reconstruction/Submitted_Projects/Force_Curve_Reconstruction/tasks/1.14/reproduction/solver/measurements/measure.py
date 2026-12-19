"""Curve-derived measurements for WaveMode NMA curves, vectorised over curves.
Vendor definitions (nanosurf/apps/wavemode_nma_analysis/wavemode_nma_analysis.py, default settings):
  tilt: line F(d) fitted to samples 0-36, subtracted from the whole curve, then mean of 0-36 removed
  max_force: max over samples 75-148;  adhesion: -min over samples 75-148
  slope: straight line F(d) over samples 82-89 ("Linear" model, fit_start .55, fit_end .6), N/m
Not in the vendor script (defined here, before any reconstruction was scored):
  drive_slope: |dF/d(free wave)|, N/m, same samples 82-89; free wave is the noise-free drive, so it is well conditioned
  adh_work: area of F<0 between the zero crossing after the peak and the return to zero after the minimum, over d, in aJ (nN nm)
  dmt: DMT modulus, GPa, from a line through (F+adhesion)^(2/3) vs d over samples from the peak to the zero crossing; R=10 nm, nu=.5
"""
import sys, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import h5py, nsdata
N, K = 150, 7000                       # DEV = rows 0-69 -> first 7000 curves
X = np.arange(N)
_f = h5py.File(nsdata.NHF, "r"); _m = _f["measurement_0"]
SENS = float(_m.attrs["spm_probe_calibration_deflection_sensitivity"]) * 1e9   # nm/V
KS = float(_m.attrs["spm_probe_calibration_spring_constant"])                  # nN/nm = N/m
LSB = 5 / 32768                                                                # V per count
C2N = LSB * SENS * KS                                                          # nN per int16 count
FREE = _m["dataset_0"][:].astype(float) * LSB * SENS                           # nm, one per map

def dev(seg):
    """DEV interaction curves as int16 counts (locked rows are never read)."""
    s = {"Forward": "segment_0", "Backward": "segment_1"}[seg]
    return _m[s]["dataset_5"][:K * N].reshape(K, N)

def line(x, y):
    xm, ym = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    b = ((x - xm) * (y - ym)).sum(1) / ((x - xm) ** 2).sum(1)
    return b, ym[:, 0] - b * xm[:, 0]

def correct(F, nb=37):
    d = FREE + F / KS                  # exact: stored deflection = free wave + interaction + per-curve offset
    b, a = line(d[:, :nb], F[:, :nb])
    G = F - (b[:, None] * d + a[:, None])
    return G - G[:, :nb].mean(1, keepdims=True), d

def measure(F):
    G, d = correct(F); n = len(G); r = np.arange(n)
    H = G[:, 75:149]
    peak = H.max(1); ip = 75 + H.argmax(1); adh = -H.min(1); ia = 75 + H.argmin(1)
    w = slice(82, 90)
    slope = -line(d[:, w], G[:, w])[0]
    ds = -line(np.repeat(FREE[None, w], n, 0), G[:, w])[0]
    # zero crossings with linear interpolation kept simple: sample index masks
    after = X[None] >= ip[:, None]
    neg = G < 0
    i0 = np.where((neg & after).any(1), (neg & after).argmax(1), 149)
    back = (~neg) & (X[None] > ia[:, None]); i1 = np.where(back.any(1), back.argmax(1), 149)
    P = np.clip(-G, 0, None) * ((X[None] >= i0[:, None]) & (X[None] <= i1[:, None]))
    work = ((P[:, 1:] + P[:, :-1]) / 2 * np.diff(d, axis=1)).sum(1)
    m = (X[None] >= ip[:, None]) & (X[None] <= i0[:, None])
    y = np.clip(G + adh[:, None], 0, None) ** (2 / 3); c = m.sum(1)
    dm = (d * m).sum(1) / c; ym = (y * m).sum(1) / c
    with np.errstate(all="ignore"):
        s = (((d - dm[:, None]) * (y - ym[:, None])) * m).sum(1) / (((d - dm[:, None]) ** 2) * m).sum(1)
    a0 = 4 / 3 / (1 - .25) * np.sqrt(10.)
    dmt = np.where(s < 0, (-s) ** 1.5, np.nan) / a0
    return dict(peak=peak, adhesion=adh, work=work, slope=slope, drive_slope=ds, dmt=dmt)
NAMES = dict(peak="peak force, nN", adhesion="adhesion force, nN", work="adhesion work, aJ", slope="vendor slope, N/m",
             drive_slope="slope vs drive, N/m", dmt="DMT modulus, GPa")
