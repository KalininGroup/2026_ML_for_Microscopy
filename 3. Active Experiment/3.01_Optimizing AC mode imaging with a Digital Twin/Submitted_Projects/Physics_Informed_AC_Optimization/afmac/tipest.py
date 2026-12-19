"""Challenge 5: sample-independent tip estimation.

Primary estimator - adhesion seen by the tip (MinForce):
  At a gentle, fixed operating point (free amplitude 4 nm, setpoint ratio 0.5) the most
  attractive instant of each oscillation is set by the tip's meniscus and van der Waals
  attraction, which scale with the tip radius, and *not* by the sample's modulus or
  topography.  Measured: the median MinForce agrees across flat 70 GPa, the stiff/soft
  polymer grating and 50 nm, 1 GPa rough steps (``tip_tables/<probe>.json`` stores the
  spread).  A short image of whatever sample is mounted gives the median; the probe's
  calibration curve (the twin used as forward model, ``scripts/calibrate_tip_table.py``)
  turns it into a radius.  The tip's true radius is never read.

Secondary estimator - geometry (blind tip reconstruction, Villarrubia 1997):
  from a small high-resolution Height image, the bluntest tip consistent with it. This is
  an upper bound on the true tip (exact where the sample has features sharper than the
  tip), so it is reported as a bound and a cross-check, and gives the half-angle when the
  sample has walls steeper than the tip's flanks.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import core

NM = 1e-9
TABLES = Path(__file__).resolve().parent / "tip_tables"
SCAN = {"points": 64, "scan_size": 1e-7, "scan_rate": 1.0, "aspect": "1:1", "scan_angle": 0.0}


def operating_point(inst: core.Instrument) -> dict:
    return {"A0": 4 * NM, "r": 0.5, "gain": 10.0}


def line_minforce(d: dict) -> float:
    """Median MinForce of one line, without the first 10 % of the trace (settling)."""
    x = d["data"]["MinForce"]
    tr = x["Trace"]
    n0 = max(1, tr.size // 10)
    return float(np.nanmedian(np.concatenate([tr[n0:], x["Retrace"]])))


def meniscus_value(per_line) -> float:
    """The tip's adhesion from per-line median MinForce values.

    Large tips are bistable at the operating point: from line to line the oscillation
    either forms a water meniscus each cycle (MinForce scales with the radius) or does not
    (about -2 nN, nearly radius-independent). The meniscus state is always the more
    attractive one, so take the median of the lines within 20 % of the most attractive
    level (its 90th percentile, robust to one odd line)."""
    v = -np.asarray(per_line, float)
    v = v[np.isfinite(v)]
    top = np.percentile(v, 90) if v.size >= 5 else v.max()
    return -float(np.median(v[v >= 0.8 * top]))


def load_table(probe: str) -> dict:
    f = TABLES / f"{probe}.json"
    if not f.exists():
        raise FileNotFoundError(f"no tip calibration for probe {probe!r}: run scripts/calibrate_tip_table.py {probe}")
    return json.loads(f.read_text())


def invert(table: dict, fmin: float) -> tuple[float, tuple[float, float]]:
    """Radius from MinForce by monotone interpolation in log(radius). Returns the estimate
    and the range allowed by the table's sample-to-sample spread."""
    R = np.array(table["radius"])
    F = -np.array(table["minforce"])                       # positive, rising with R
    s = np.array(table["spread"])
    order = np.argsort(F)
    # enforce monotonic (take the running max) so interpolation is single-valued
    Fm = np.maximum.accumulate(F)
    f = -fmin

    def rad(v):
        return float(np.exp(np.interp(v, Fm, np.log(R))))
    half = 0.5 * np.interp(f, Fm, s)
    return rad(f), (rad(f - half), rad(f + half))


def measure_minforce(twin, inst: core.Instrument, lines: int = 10, log=print) -> dict:
    """A short held image at the operating point; per-line median MinForce."""
    op = operating_point(inst)
    scan = {**SCAN, "lines": lines, **inst.scan_for(op["A0"], op["r"]), "gain": op["gain"]}
    res = core.run_held(twin, scan, core.Fixed(), channels=["Height", "MinForce", "MaxForce", "Phase", "Amplitude"],
                        log=log)
    per_line = [line_minforce(d) for d in res["lines"][1:]]   # first line: engagement
    return dict(run=res["run"], per_line=per_line, median=meniscus_value(per_line),
                mad=float(np.median(np.abs(np.array(per_line) - np.median(per_line)))), result=res)


# ======================================================= blind reconstruction
def local_maxima(img: np.ndarray, m: int) -> np.ndarray:
    """Pixels that are the maximum of their (2m+1)^2 neighbourhood (indices)."""
    from scipy.ndimage import maximum_filter
    mx = maximum_filter(img, size=2 * m + 1, mode="nearest")
    ys, xs = np.nonzero((img >= mx) & np.isfinite(img))
    keep = (ys >= m) & (ys < img.shape[0] - m) & (xs >= m) & (xs < img.shape[1] - m)
    return np.stack([ys[keep], xs[keep]], 1)


def erode(img: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Surface reconstruction S_r(y) = min_d [I(y + d) - P(d)] (an upper bound on S)."""
    from numpy.lib.stride_tricks import sliding_window_view
    m = (P.shape[0] - 1) // 2
    W = sliding_window_view(np.pad(img, m, mode="constant", constant_values=np.inf), P.shape)
    return (W - P[None, None]).min(axis=(2, 3))


def blind_tip(img: np.ndarray, m: int, thresh: float, iters: int = 6, max_points: int = 4000) -> np.ndarray:
    """Villarrubia's blind tip estimate.

    P[a, b] (a, b = 0..2m) is the reflected tip: P(d) <= 0 with the apex P(0) = 0, so that
    I(x) = max_d [S(x - d) + P(d)].  Start from the bluntest tip (P = 0). For an image point
    x0 the tip can touch the surface only at offsets d where the eroded surface reaches it,
    S_r(x0 - d) >= I(x0) - P(d) - thresh; for each such d the surface point is below the
    tip everywhere, which bounds
        P(e) <= max_{d in D(x0)} [I(x0 - d + e) - I(x0) + P(d)] + thresh.
    Contact candidates are local maxima of the image. The estimate bounds the true tip from
    outside (blunter or equal), and is exact where the sample has features sharper than it."""
    from numpy.lib.stride_tricks import sliding_window_view
    k = 2 * m + 1
    pts = local_maxima(img, 1)
    H, W = img.shape
    inner = (pts[:, 0] >= m) & (pts[:, 0] < H - m) & (pts[:, 1] >= m) & (pts[:, 1] < W - m)
    pts = pts[inner]
    if pts.shape[0] > max_points:
        pts = pts[np.argsort(-img[pts[:, 0], pts[:, 1]])[:max_points]]
    # first estimate: at an image local maximum the image gradient is zero, so the tip
    # touches with its apex and P(e) <= I(x0 + e) - I(x0) (+ noise threshold)
    P = np.zeros((k, k))
    for (y0, x0) in pts:
        P = np.minimum(P, img[y0 - m: y0 + m + 1, x0 - m: x0 + m + 1] - img[y0, x0] + thresh)
    P = np.minimum(P, 0.0)
    P[m, m] = 0.0
    padmax = np.pad(img, 2 * m, mode="constant", constant_values=-np.inf)
    for _ in range(iters):
        Sr = np.pad(erode(img, P), m, mode="constant", constant_values=np.inf)
        Pf = P[::-1, ::-1]
        changed = False
        for (y0, x0) in pts:
            I0 = img[y0, x0]
            Srw = Sr[y0: y0 + k, x0: x0 + k]                 # S_r(x0 - m + p)  = S_r(x0 - d), d = m - p
            D = Srw >= I0 - Pf - thresh                       # possible contact offsets (flipped index)
            if not D.any():
                continue
            W2 = padmax[y0: y0 + 4 * m + 1, x0: x0 + 4 * m + 1]
            S = sliding_window_view(W2, (k, k))               # S[i,j,p,q] = I(x0 + e - d)
            vals = np.where(D[None, None], S + Pf[None, None], -np.inf)
            bound = vals.max(axis=(2, 3)) - I0 + thresh
            bound[~np.isfinite(bound)] = np.inf             # off the image: no information
            newP = np.minimum(P, bound)
            newP[m, m] = 0.0
            if np.any(newP < P - 1e-15):
                changed = True
                P = newP
                Pf = P[::-1, ::-1]
        if not changed:
            break
    return P


def fit_radius(P: np.ndarray, pixel: float, depth: float) -> dict:
    """Paraboloid apex fit t = u^2 / (2R) to the reconstructed tip down to ``depth``."""
    k = P.shape[0]
    m = (k - 1) // 2
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * pixel
    u2 = (xx ** 2 + yy ** 2).ravel()
    t = -P.ravel()
    sel = (t <= depth) & (u2 > 0)
    if sel.sum() < 4:
        return dict(R=float("nan"), n=int(sel.sum()))
    c = float(np.sum(u2[sel] * t[sel]) / np.sum(u2[sel] ** 2))   # t = c u^2
    return dict(R=float(1 / (2 * c)) if c > 0 else float("inf"), n=int(sel.sum()))


# ===================================================================== driver
def estimate_tip(twin, lines: int = 64, geometry: bool = True, log=print) -> dict:
    """Challenge 5. Never reads the tip's parameters: only the probe's name (the lever that
    is mounted) to pick its calibration curve."""
    t0 = time.time()
    inst = core.prepare_ac(twin, log=log)
    table = load_table(inst.probe or "AC240")
    meas = measure_minforce(twin, inst, lines=lines, log=log)
    R, (lo, hi) = invert(table, meas["median"])
    # measurement scatter -> radius range too
    R_lo = invert(table, meas["median"] + 2 * meas["mad"])[0]
    R_hi = invert(table, meas["median"] - 2 * meas["mad"])[0]
    out = dict(challenge="tip_estimation", radius=R, radius_range=(min(lo, R_lo), max(hi, R_hi)),
               minforce=meas["median"], minforce_mad=meas["mad"], probe=inst.probe,
               adhesion_run=meas["run"], seconds=0.0)
    if geometry:
        img = np.array([d["data"]["Height"]["Trace"] for d in meas["result"]["lines"][1:]])
        pixel = SCAN["scan_size"] / SCAN["points"]
        img = img - np.nanmedian(img, axis=1, keepdims=True)    # line levelling
        # noise from trace-retrace differences away from features (robust MAD)
        tr = np.array([d["data"]["Height"]["Retrace"] for d in meas["result"]["lines"][1:]])
        tr = tr - np.nanmedian(tr, axis=1, keepdims=True)
        diff = (img - tr)[np.isfinite(img - tr)]
        noise = 1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2) if diff.size else 0.05 * NM
        try:
            P = blind_tip(np.nan_to_num(img), m=10, thresh=max(4 * noise, 0.05 * NM))
            out["geometry"] = dict(fit_radius(P, pixel, depth=1.0 * NM), pixel=pixel, noise=noise,
                                   note="blind reconstruction: an upper bound on the radius")
        except Exception as e:  # noqa: BLE001
            out["geometry"] = {"error": str(e)}
    out["seconds"] = time.time() - t0
    log(f"C5: MinForce {meas['median']*1e9:.3f} nN -> tip radius {R*1e9:.1f} nm "
        f"(range {out['radius_range'][0]*1e9:.1f}-{out['radius_range'][1]*1e9:.1f} nm)")
    return out
