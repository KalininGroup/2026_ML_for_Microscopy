"""Task 1 on real maps: cascade signatures that survive a dip at E_F, tip gating and remote-band backgrounds.

The ridge criterion of cascade_hunters.features (energy of the column maximum, "pinned" if |E| < 4 meV) reads the
IPT/QMC cascades well (one sharp peak stuck at E_F), but not the STM maps: Wong 2020 and Oh 2021 show peaks that
disperse with nu, a suppression at E_F on part of the filling range and remote bands that win the maximum. Three
observables do not need a single peak (per column of a map D(E, nu), |E| <= emax, background removed):

  * W(nu)   weight within +-delta of E_F over the mean weight of the window. A pinned window is a plateau of high W,
            whether the pinned state is one peak or two peaks around a shallow dip; an emptied band moves away.
  * E_c(nu) centroid of the flat-band weight. Its sawtooth gives the resets (jumps) and the branch energies
            (E_c just before and just after each jump), with no peak finding.
  * dip(nu) 1 - D(E_F) / min(highest D left of E_F, highest D right of E_F) within +-15 meV: > 0 is a dip at E_F
            between two peaks, < 0 a peak at E_F. The symmetric-phase theory (IPT, QMC) has dip <~ 0.05 inside the
            pinned windows.

`extract` applies them to any map; `compare_models` applies them, with the same code and the same nu axis, to a
real map and to the model maps of its fit (explore.analyse -> models.npz): theory passed through the fitted
instrument, so that a difference left is not the instrument's (data-space comparison).
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

DELTA = 4.0         # meV, half-width of the E_F window of W
JUMP = 3.0          # meV, minimum jump of E_c over STEP in nu for a reset
STEP = 0.1          # nu, baseline of the E_c jump
DNU = 0.02          # nu, common grid


def _prep(E, nu, D, emax, bg_pct):
    E, nu, D = np.asarray(E, float), np.asarray(nu, float), np.asarray(D, float)
    o = np.argsort(nu)
    nu, D = nu[o], D[:, o]
    k = np.abs(E) <= emax
    E, D = E[k], np.clip(np.nan_to_num(D[k]), 0, None)
    D = np.clip(D - np.percentile(D, bg_pct, axis=0, keepdims=True), 0, None)      # flat background per column
    return E, nu, D


def extract(E, nu, D, emax=40.0, delta=DELTA, bg_pct=10.0, jump=JUMP, step=STEP, smooth_E=1.0):
    """Signatures of a map D (n_E, n_nu). Returns curves on a uniform nu grid and a per-interval summary."""
    E, nu, D = _prep(E, nu, D, emax, bg_pct)
    dE = np.median(np.diff(E))
    if smooth_E:
        D = gaussian_filter1d(D, smooth_E / dE, axis=0)
    mean = np.maximum(D.mean(0), 1e-30)
    W = D[np.abs(E) <= delta].mean(0) / mean
    Ec = (E[:, None] * D).sum(0) / np.maximum(D.sum(0), 1e-30)
    m15 = np.abs(E) <= 15.0
    c = np.abs(E) <= max(1.5, dE)
    left = np.where((E[:, None] < 0) & m15[:, None], D, -np.inf).max(0)
    right = np.where((E[:, None] > 0) & m15[:, None], D, -np.inf).max(0)
    dip = 1.0 - D[c].mean(0) / np.maximum(np.minimum(left, right), 1e-30)
    g = np.arange(np.ceil(nu.min() / DNU) * DNU, nu.max() + 1e-9, DNU)
    Wg, Eg, dg = (np.interp(g, nu, v) for v in (W, Ec, dip))
    h = max(1, int(round(step / 2 / DNU)))
    dEc = np.full_like(Eg, np.nan)
    dEc[h:-h] = Eg[2 * h:] - Eg[:-2 * h]
    pk, _ = find_peaks(np.nan_to_num(np.abs(dEc)), height=jump, distance=max(1, int(0.15 / DNU)))
    resets = [dict(nu=float(g[i]), jump_meV=float(dEc[i]), E_before=float(Eg[max(i - 2 * h, 0)]),
                   E_after=float(Eg[min(i + 2 * h, len(g) - 1)])) for i in pk]
    Ws = gaussian_filter1d(Wg, 2)
    mins, _ = find_peaks(-Ws, prominence=0.1 * (Ws.max() - Ws.min()))
    pinned = Wg >= 0.5 * Wg.max()
    intervals = []
    for k0 in range(int(np.floor(g.min())), int(np.ceil(g.max()))):
        s = (g >= k0) & (g < k0 + 1)
        if s.sum() < 5:
            continue
        span = float(s.sum() * DNU)
        intervals.append(dict(interval=[k0, k0 + 1], coverage=span, pinned=float(pinned[s].sum() * DNU),
                              pinned_frac=float(pinned[s].mean()), W_mean=float(Wg[s].mean()),
                              dip_median=float(np.median(dg[s])),
                              resets=[r for r in resets if k0 <= r["nu"] < k0 + 1]))
    return dict(nu=g, W=Wg, Ec=Eg, dip=dg, resets=resets, W_minima=[float(g[i]) for i in mins],
                pinned_total=float(pinned.sum() * DNU), intervals=intervals, emax=emax, delta=delta)


def curve_distance(a, b):
    """RMS differences of W, E_c and dip between two extractions on their common nu range."""
    lo, hi = max(a["nu"][0], b["nu"][0]), min(a["nu"][-1], b["nu"][-1])
    g = np.arange(lo, hi + 1e-9, DNU)
    out = {}
    for k in ("W", "Ec", "dip"):
        out[k] = float(np.sqrt(np.mean((np.interp(g, a["nu"], a[k]) - np.interp(g, b["nu"], b[k])) ** 2)))
    return out


def compare_models(models_npz, emax=40.0):
    """Data vs every model map of a fit (models.npz from explore.analyse), same extractor, same nu axis (the
    model's fitted gate map). Returns per model the curve distances and the data/model per-interval tables."""
    z = np.load(models_npz, allow_pickle=False)
    bias, y = z["bias"], z["data"]
    emax = min(emax, float(np.abs(bias).max()))
    out = []
    for i, name in enumerate(z["names"]):
        nu = z[f"nu_{i}"]
        sd, sm = extract(bias, nu, y, emax), extract(bias, nu, z[f"model_{i}"], emax)
        out.append(dict(model=str(name), distance=curve_distance(sd, sm), data=_summary(sd), model_sig=_summary(sm)))
    return out


def _summary(s):
    return dict(pinned_total=s["pinned_total"], W_minima=s["W_minima"], resets=s["resets"], intervals=s["intervals"])


def fmt(s):
    """One line per interval: pinned fraction, median dip, resets (nu: jump)."""
    return "\n".join(
        f"  [{iv['interval'][0]:+d},{iv['interval'][1]:+d}) pinned {iv['pinned_frac']:.2f} (W {iv['W_mean']:.2f})  "
        f"dip {iv['dip_median']:+.2f}  resets " + (", ".join(f"{r['nu']:+.2f}({r['jump_meV']:+.0f})"
                                                           for r in iv["resets"]) or "-")
        for iv in s["intervals"])


def save(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=conv))
