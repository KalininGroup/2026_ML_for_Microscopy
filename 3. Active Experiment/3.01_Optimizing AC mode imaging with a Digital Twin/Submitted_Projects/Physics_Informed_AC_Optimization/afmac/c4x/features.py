"""Physics-informed feedback features from one scanned line (instrument channels only:
Height, Amplitude, Phase, MaxForce, MinForce; trace and retrace).

Conventions (verified on the twin in C1-C3): a line has trace + retrace of ``points`` pixels;
its scan time is 1/scan_rate, so the pixel dwell is 1/(2 points rate).  The amplitude
response time of the lever is tau = Q/(pi f0) (0.63 ms on AC240), short against the dwell
at 1 Hz (3.9 ms), so line-averaged statistics say nothing about the lever's own transfer
function; they describe the closed z loop as sampled once per pixel.

The key measured regularity (saved A runs, 8 samples): in the stable region the RMS
amplitude error times the integral gain is constant within 1-3 % (err = a/K).  ``a`` is the
"tracking demand" of the surface at this operating point; departures of err*K from ``a``
are the most sensitive gain-related signal we have.
"""
from __future__ import annotations

import math

import numpy as np

NM, NN = 1e-9, 1e-9
DIRS = ("Trace", "Retrace")
EPS = 1e-15


def _a(d, ch, k):
    x = (d.get("data") or {}).get(ch, {}).get(k)
    return None if x is None else np.asarray(x, float)


def physics(inst, A0, r, rate, points=128):
    dwell = 1.0 / (2 * points * rate)
    tau = inst.q / (math.pi * inst.f0)
    return dict(A_sp=A0 * r, reserve=A0 * (1 - r), energy=0.5 * inst.k * A0 ** 2, tau=tau, dwell=dwell,
                tau_over_dwell=tau / dwell, cycles_per_pixel=inst.f0 * dwell)


def _lag(e, k):
    e = e[np.isfinite(e)]
    if e.size <= k + 8:
        return None
    e = e - e.mean()
    v = float(np.dot(e, e))
    return float(np.dot(e[:-k], e[k:]) / v) if v > 0 else None


def _hf_frac(e):
    """Fraction of error power in the upper half of the line's spatial band."""
    e = e[np.isfinite(e)]
    if e.size < 16:
        return None
    e = e - e.mean()
    p = np.abs(np.fft.rfft(e)) ** 2
    tot = p[1:].sum()
    return float(p[len(p) // 2:].sum() / tot) if tot > 0 else None


def _edge_shift(tr, rt, max_lag=8):
    """Pixel lag that best aligns trace and retrace heights (positive: retrace lags)."""
    a, b = tr - np.nanmean(tr), rt - np.nanmean(rt)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or np.std(a) == 0 or np.std(b) == 0:
        return 0, None
    best, bl = -2.0, 0
    for L in range(-max_lag, max_lag + 1):
        x, y = (a[L:], b[:len(b) - L]) if L >= 0 else (a[:L], b[-L:])
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best:
            best, bl = c, L
    return bl, best


def line_features(d: dict, A0: float | None, A_sp: float | None, gain: float | None = None) -> dict:
    """All per-line numbers.  Missing or non-finite data give None/NaN-safe values, never errors."""
    f = {"number": d.get("number")}
    amps = [_a(d, "Amplitude", k) for k in DIRS]
    if A_sp and all(x is not None for x in amps):
        es = [x - A_sp for x in amps]
        e = np.concatenate(es)
        e = e[np.isfinite(e)]
        n = e.size
        f["n"] = int(n)
        if n:
            rms = float(np.sqrt(np.mean(e ** 2)))
            lags = [[_lag(x, k) for x in es] for k in (1, 2, 3)]
            lag = [float(np.mean([v for v in L if v is not None])) if any(v is not None for v in L) else None
                   for L in lags]
            d2 = np.concatenate([np.diff(x[np.isfinite(x)], 2) for x in es])
            d1 = np.concatenate([np.diff(x[np.isfinite(x)]) for x in es])
            sign = np.concatenate([np.diff(np.sign(x[np.isfinite(x)] - np.mean(x[np.isfinite(x)]))) != 0 for x in es])
            hf = [_hf_frac(x) for x in es]
            f.update(
                amp_err=rms, amp_err_rel=rms / max(A_sp, EPS), amp_err_mae=float(np.mean(np.abs(e))),
                amp_err_med=float(np.median(e)), amp_err_bias=float(np.mean(e)), amp_err_var=float(np.var(e)),
                amp_err_p95=float(np.percentile(np.abs(e), 95)), amp_err_p99=float(np.percentile(np.abs(e), 99)),
                amp_err_max=float(np.max(np.abs(e))), amp_err_p2p=float(np.ptp(e)),
                lag1=lag[0], lag2=lag[1], lag3=lag[2], sign_change=float(np.mean(sign)) if sign.size else None,
                d2_rms=float(np.sqrt(np.mean(d2 ** 2))) if d2.size else None,
                ring=float(np.sqrt(np.mean(d2 ** 2)) / max(rms, EPS)) if d2.size else None,
                hf_frac=float(np.mean([h for h in hf if h is not None])) if any(h is not None for h in hf) else None,
                # white-noise estimate of the error floor: rms of first differences / sqrt(2)
                noise_est=float(np.sqrt(np.mean(d1 ** 2)) / math.sqrt(2)) if d1.size else None)
            if gain:
                f["a_demand"] = rms * gain
            if A0:
                f["tracking_loss_frac"] = float(np.mean(e > 0.5 * (A0 - A_sp)))
                f["saturation_frac"] = float(np.mean(e + A_sp > 0.95 * A0))
    tr, rt = _a(d, "Height", "Trace"), _a(d, "Height", "Retrace")
    if tr is not None and rt is not None:
        h = np.concatenate([tr, rt])
        h = h[np.isfinite(h)]
        if h.size:
            dd = (tr - np.nanmean(tr)) - (rt - np.nanmean(rt))
            shift, corr = _edge_shift(tr, rt)
            dx = np.diff(tr[np.isfinite(tr)])
            f.update(tr_rt=float(np.sqrt(np.nanmean(dd ** 2))), tr_corr=corr, edge_shift_px=int(shift),
                     relief=float(np.percentile(h, 99) - np.percentile(h, 1)), h_rms=float(np.std(h)),
                     slope_p95=float(np.percentile(np.abs(dx), 95)) if dx.size else 0.0,
                     slope_asym=float((np.percentile(dx, 95) + np.percentile(dx, 5)) /
                                      max(np.percentile(np.abs(dx), 95), EPS)) if dx.size else 0.0)
    mf = [_a(d, "MaxForce", k) for k in DIRS]
    if all(x is not None for x in mf):
        m = np.concatenate(mf)
        m = m[np.isfinite(m)]
        if m.size:
            f.update(fmax=float(m.max()), f99=float(np.percentile(m, 99)), f95=float(np.percentile(m, 95)),
                     fmed=float(np.median(m)), touch_frac=float(np.mean(m > 0.05 * NN)),
                     n_spike5=int(np.sum(m > 5 * NN)), n_spike15=int(np.sum(m > 15 * NN)))
    mn = [_a(d, "MinForce", k) for k in DIRS]
    if all(x is not None for x in mn):
        m = np.concatenate(mn)
        m = m[np.isfinite(m)]
        if m.size:
            f["fmin"] = float(m.min())
    ph = [_a(d, "Phase", k) for k in DIRS]
    if all(x is not None for x in ph):
        p = np.concatenate(ph)
        p = p[np.isfinite(p)]
        if p.size:
            f.update(phase_med=float(np.median(p)), phase_std=float(np.std(p)), att_frac=float(np.mean(p > 90)))
    return f


def image_features(lines: list, A0: float | None = None, A_sp_of=None) -> dict:
    """Frame-level numbers from the final image's instrument channels.  ``A_sp_of(line)``
    gives the setpoint in metres for a line (from its applied settings) if A0 is known."""
    out = {"lines": len(lines)}
    amp, tr, fm, ph, ae = [], [], [], [], []
    for d in lines:
        for k in DIRS:
            x = _a(d, "MaxForce", k)
            if x is not None:
                fm.append(x)
            x = _a(d, "Phase", k)
            if x is not None:
                ph.append(x)
        a, b = _a(d, "Height", "Trace"), _a(d, "Height", "Retrace")
        if a is not None and b is not None:
            tr.append((a - np.nanmean(a)) - (b - np.nanmean(b)))
        sp = d.get("setpoint") or (A_sp_of(d) if A_sp_of else None)
        if sp:
            for k in DIRS:
                x = _a(d, "Amplitude", k)
                if x is not None:
                    ae.append(x - sp)
                    amp.append(sp)
    if fm:
        m = np.concatenate(fm)
        out.update(fmax_nN=float(np.nanmax(m)) / NN, f99_nN=float(np.nanpercentile(m, 99)) / NN,
                   fmed_nN=float(np.nanmedian(m)) / NN, n_over5=int(np.nansum(m > 5 * NN)),
                   n_over15=int(np.nansum(m > 15 * NN)))
    if ph:
        p = np.concatenate(ph)
        out["att_frac"] = float(np.nanmean(p > 90))
    if tr:
        t = np.concatenate(tr)
        out["tr_rt_nm"] = float(np.sqrt(np.nanmean(t ** 2))) / NM
    if ae:
        e = np.concatenate(ae)
        out.update(amp_err_pm=float(np.sqrt(np.nanmean(e ** 2))) * 1e12,
                   amp_err_rel=float(np.sqrt(np.nanmean(e ** 2)) / np.mean(amp)))
    return out
