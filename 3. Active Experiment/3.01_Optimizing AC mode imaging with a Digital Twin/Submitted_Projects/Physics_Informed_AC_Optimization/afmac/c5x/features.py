"""Physics-informed features of one tip-characterisation line and of a whole measurement.

Inputs are raw per-pixel channels in nm / nN / deg (as saved by c5x_calibrate.py and
estimate.py). Nothing here reads a label.
"""
from __future__ import annotations

import numpy as np

SETTLE_FRAC = 0.10            # first 10 % of the trace: settling after the line start (as A)


def _arr(d, ch, k):
    x = d.get(ch, {}).get(k)
    return np.asarray(x, float) if x is not None else None


def _mad(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def height_roughness(h, hr=None):
    """Local roughness of one line after removing the large-scale form.

    rough_d1: robust (MAD) pixel-to-pixel height difference / sqrt(2) - insensitive to a
              few step edges; includes measurement noise.
    rough_hp: robust rms of the line minus its 9-pixel running median (high-pass).
    noise:    robust rms of (trace - retrace) / sqrt(2) when both exist.
    The measured roughness is the tip-dilated surface plus noise, not the hidden roughness."""
    from scipy.ndimage import median_filter
    h = np.asarray(h, float)
    ok = np.isfinite(h)
    if ok.sum() < 8:
        return dict(rough_d1=np.nan, rough_hp=np.nan, noise=np.nan, slope_p95=np.nan)
    h = np.where(ok, h, np.nanmedian(h))
    d1 = np.diff(h)
    hp = h - median_filter(h, size=9, mode="nearest")
    out = dict(rough_d1=_mad(d1) / np.sqrt(2), rough_hp=_mad(hp), slope_p95=float(np.percentile(np.abs(d1), 95)))
    if hr is not None:
        hr = np.asarray(hr, float)
        dd = h - np.where(np.isfinite(hr), hr, np.nan)
        out["noise"] = _mad(dd - np.nanmedian(dd)) / np.sqrt(2)
    else:
        out["noise"] = np.nan
    return out


def line_features(data: dict) -> dict:
    """data[channel][Trace|Retrace] per-pixel arrays (nN for forces, nm for heights)."""
    f = {}
    tr, rt = _arr(data, "MinForce", "Trace"), _arr(data, "MinForce", "Retrace")
    if tr is not None:
        n0 = max(1, tr.size // int(1 / SETTLE_FRAC))
        mf = np.concatenate([tr[n0:], rt if rt is not None else []])
        mf = mf[np.isfinite(mf)]
        if mf.size:
            q = np.percentile(mf, [5, 25, 50, 75, 95])
            f.update(mf_med=float(q[2]), mf_mean=float(mf.mean()), mf_p05=float(q[0]), mf_p25=float(q[1]),
                     mf_p75=float(q[3]), mf_p95=float(q[4]), mf_iqr=float(q[3] - q[1]), mf_mad=_mad(mf),
                     mf_min=float(mf.min()), mf_trim=float(np.mean(np.sort(mf)[mf.size // 10: mf.size - mf.size // 10])))
            if rt is not None and tr.size == rt.size:
                f["mf_tr_rt"] = float(np.nanmedian(tr[n0:]) - np.nanmedian(rt))
    mx = [x for x in (_arr(data, "MaxForce", "Trace"), _arr(data, "MaxForce", "Retrace")) if x is not None]
    if mx:
        mx = np.concatenate(mx)
        mx = mx[np.isfinite(mx)]
        if mx.size:
            f.update(mx_med=float(np.median(mx)), mx_p95=float(np.percentile(mx, 95)),
                     touch_frac=float(np.mean(mx > 0.05)))
    ph = [x for x in (_arr(data, "Phase", "Trace"), _arr(data, "Phase", "Retrace")) if x is not None]
    if ph:
        ph = np.concatenate(ph)
        ph = ph[np.isfinite(ph)]
        if ph.size:
            f.update(phase_med=float(np.median(ph)), phase_std=_mad(ph), att_frac=float(np.mean(ph > 90)))
    am = [x for x in (_arr(data, "Amplitude", "Trace"), _arr(data, "Amplitude", "Retrace")) if x is not None]
    if am:
        am = np.concatenate(am)
        f["amp_mad"] = _mad(am)
    h, hr = _arr(data, "Height", "Trace"), _arr(data, "Height", "Retrace")
    if h is not None:
        f.update(height_roughness(h, hr))
    return f


def split_states(v, min_gap=0.25, rel_gap=0.12):
    """Two interaction states in per-line values? Returns (low_group, high_group) of indices
    sorted by attraction (more negative = more attractive) or None if one state.

    A split is accepted at the largest gap between sorted values when the gap is larger than
    both ``min_gap`` (nN) and ``rel_gap`` x the most attractive magnitude, and larger than
    6 x the within-group robust spread."""
    v = np.asarray(v, float)
    idx = np.argsort(v)
    s = v[idx]
    if s.size < 2:
        return None
    g = np.diff(s)
    k = int(np.argmax(g))
    gap = g[k]
    a, b = s[: k + 1], s[k + 1:]
    within = max(_mad(a) if a.size > 1 else 0, _mad(b) if b.size > 1 else 0, 0.01)
    if gap > max(min_gap, rel_gap * abs(s[0])) and gap > 6 * within:
        return idx[: k + 1], idx[k + 1:]
    return None


AGG_KEYS = ("mf_med", "mf_mean", "mf_p05", "mf_p25", "mf_p75", "mf_p95", "mf_iqr", "mf_mad", "mf_trim", "mx_med",
            "mx_p95", "touch_frac", "phase_med", "phase_std", "att_frac", "amp_mad", "rough_d1", "rough_hp",
            "noise", "slope_p95")


def aggregate(lines: list[dict]) -> dict:
    """One measurement (settled lines of one tip on one sample at one operating point).

    Returns the robust medians of the line features, between-line variation, the state
    analysis of per-line median MinForce (two adhesion states?) and the A-style meniscus
    envelope value for comparison."""
    out = {"n_lines": len(lines)}
    for k in AGG_KEYS:
        v = np.array([L.get(k, np.nan) for L in lines], float)
        v = v[np.isfinite(v)]
        out[k] = float(np.median(v)) if v.size else float("nan")
    med = np.array([L.get("mf_med", np.nan) for L in lines], float)
    med = med[np.isfinite(med)]
    out["line_meds"] = med.tolist()
    p05 = np.array([L.get("mf_p05", np.nan) for L in lines], float)
    p05 = p05[np.isfinite(p05)]
    out["line_p05"] = p05.tolist()
    out["p05_mad"] = _mad(p05) if p05.size > 1 else 0.0
    if med.size:
        out["between_mad"] = _mad(med) if med.size > 1 else 0.0
        v = -med
        top = np.percentile(v, 90) if v.size >= 5 else v.max()
        out["envelope"] = -float(np.median(v[v >= 0.8 * top]))
        sp = split_states(med)
        if sp is None:
            out.update(n_states=1, strong=float(np.median(med)), weak=float("nan"), strong_n=int(med.size), weak_n=0)
        else:
            strong, weak = med[sp[0]], med[sp[1]]
            out.update(n_states=2, strong=float(np.median(strong)), weak=float(np.median(weak)),
                       strong_n=int(strong.size), weak_n=int(weak.size))
    return out
