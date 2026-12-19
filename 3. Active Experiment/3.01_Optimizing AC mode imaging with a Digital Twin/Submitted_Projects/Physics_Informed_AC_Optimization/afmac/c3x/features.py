"""Challenge-3 measurements: attractive-mode coverage, force, tracking and image-fidelity
features of one scan line (trace + retrace) and of a whole image, from instrument signals
only (Height, Amplitude, Phase, MaxForce, MinForce and the settings).

Conventions (verified on the twin):
* after ``core.prepare_ac`` the free phase is centred at 90 deg; phase > 90 = attractive.
  A reading of exactly 90 deg counts as NOT attractive;
* ``scan_rate`` is the line rate: one line = trace + retrace in 1/rate s (the twin reports
  scan_time = lines / scan_rate, 32 s for 32 lines at 1 Hz). Per direction a pixel lasts
  1 / (2 * points * rate) s and the tip moves at 2 * scan_size * rate (turnarounds ignored).

Every reading is counted; nothing is dropped.  Truth / NormMean are never read here.
"""
from __future__ import annotations

import math

import numpy as np

from afmac import core

NM, NN = 1e-9, 1e-9
PHASE_T = 90.0
F_TOUCH = 0.5e-9        # MaxForce above this = the tip pressed on the sample (repulsive touch)
SPIKE_2, SPIKE_6 = 2e-9, 6e-9   # A's engineering thresholds (not organizer requirements)
EDGE_PX = 2
OSC_LAG = -0.15
OSC_ERR = 0.015         # growth rule from C2 (B2): lag-1 alone misfires on flat samples
DIRS = core.DIRS


def _a(d, ch, k):
    return np.asarray(d["data"][ch][k], float)


def physics(inst, A0, r, rate, scan_size, points, lines=32, relief=None):
    """Derived quantities for one operating point (physically motivated approximations)."""
    tau = inst.q / (math.pi * inst.f0)                    # amplitude response time 2Q/omega0
    dwell = 1.0 / (2 * points * rate)
    v = 2 * scan_size * rate
    out = dict(A_sp=A0 * r, reserve=A0 * (1 - r), energy=0.5 * inst.k * A0 ** 2, tau=tau, dwell=dwell,
               velocity=v, cycles_per_pixel=inst.f0 * dwell, tau_over_dwell=tau / dwell,
               frame_seconds=lines / rate)
    if relief is not None and relief > 0:
        out["reserve_over_relief"] = A0 * (1 - r) / relief
    return out


def _lag1(e):
    e = e - np.nanmean(e)
    den = np.nansum(e * e)
    return float(np.nansum(e[1:] * e[:-1]) / den) if den > 0 else None


def line_features(d, A0, A_sp, prev=None):
    """Per-line features.  ``d``: a line dict as returned by the twin (lists or arrays)."""
    ph = np.concatenate([_a(d, "Phase", k) for k in DIRS])
    n = ph.size
    att = ph > PHASE_T
    out = dict(n=n, nonatt=int((~att).sum()), att_frac=float(att.mean()), phase_min=float(np.nanmin(ph)),
               phase_p01=float(np.nanpercentile(ph, 0.1)), phase_p1=float(np.nanpercentile(ph, 1)),
               phase_med=float(np.nanmedian(ph)))
    out["margin"] = out["phase_min"] - PHASE_T
    inner = np.concatenate([_a(d, "Phase", k)[EDGE_PX:-EDGE_PX] for k in DIRS])
    out["margin_inner"] = float(np.nanmin(inner)) - PHASE_T
    run = best = 0
    for k in DIRS:
        run = 0
        for v in _a(d, "Phase", k) <= PHASE_T:
            run = run + 1 if v else 0
            best = max(best, run)
    out["max_consec"] = best
    if "MaxForce" in d["data"]:
        F = np.concatenate([_a(d, "MaxForce", k) for k in DIRS])
        out.update(fmax=float(np.nanmax(F)), f99=float(np.nanpercentile(F, 99)), f95=float(np.nanpercentile(F, 95)),
                   fmed=float(np.nanmedian(F)), touch_frac=float(np.mean(F > F_TOUCH)),
                   n_spike2=int((F > SPIKE_2).sum()), n_spike6=int((F > SPIKE_6).sum()))
        out["att_and_low_force"] = float(np.mean(att & (F <= F_TOUCH)))
    if "MinForce" in d["data"]:
        out["fmin"] = float(np.nanmin(np.concatenate([_a(d, "MinForce", k) for k in DIRS])))
    if "Amplitude" in d["data"] and A_sp:
        amp = [_a(d, "Amplitude", k) for k in DIRS]
        err = np.concatenate(amp) - A_sp
        out["amp_err"] = float(np.sqrt(np.nanmean(err ** 2)) / A_sp)
        out["amp_err_p99"] = float(np.nanpercentile(np.abs(err), 99) / A_sp)
        lags = [x for x in (_lag1(a - A_sp) for a in amp) if x is not None]
        out["lag1"] = float(np.mean(lags)) if lags else None
        if A0:
            out["tracking_loss_frac"] = float(np.mean(err > 0.5 * (A0 - A_sp)))   # amplitude half-way back to free
    h = [_a(d, "Height", k) for k in DIRS]
    tr, rt = h[0] - np.nanmedian(h[0]), h[1] - np.nanmedian(h[1])
    out["tr_rt"] = float(np.sqrt(np.nanmean((tr - rt) ** 2)))
    lo, hi = np.nanpercentile(tr, [1, 99])
    out["p2p"] = float(hi - lo)
    out["rms"] = float(np.nanstd(tr))
    g = np.abs(np.diff(tr))
    out["slope_p95"] = float(np.nanpercentile(g, 95)) if g.size else 0.0
    out["slope_max"] = float(np.nanmax(g)) if g.size else 0.0
    return out


def oscillating(f, ref=None):
    """C2-B2 rule: lag-1 < OSC_LAG and the error or the force also grew."""
    lag = f.get("lag1")
    if lag is None or lag >= OSC_LAG:
        return False
    if (f.get("amp_err") or 0.0) > OSC_ERR:
        return True
    return bool(ref and ref.get("fmed") is not None and f.get("fmed", 0.0) > max(3 * ref["fmed"], 0.3e-9))


CLASSES = ("first_pixel", "turnaround", "tracking_loss", "repulsive_touch", "near_reference", "switching")


def classify_nonattractive(d, A0, A_sp, changed=False, run_start=False):
    """A cause for every non-attractive reading (first match):
    first_pixel      first 2 pixels of a trace after a run start or a setting change
    turnaround       2 pixels at either end of a pass
    tracking_loss    amplitude more than halfway back to free (tip lost the surface): the
                     phase falls toward the free value 90 because the tip barely interacts
    repulsive_touch  MaxForce above F_TOUCH at that pixel (the tip pressed on the sample)
    near_reference   within 3 deg of 90 with no touch (weak interaction, phase noise)
    switching        the rest: the tip sits on the repulsive branch without a force spike
    """
    counts = dict.fromkeys(CLASSES, 0)
    where = []
    for j, k in enumerate(DIRS):
        ph = _a(d, "Phase", k)
        F = _a(d, "MaxForce", k) if "MaxForce" in d["data"] else np.zeros_like(ph)
        amp = _a(d, "Amplitude", k) if "Amplitude" in d["data"] else None
        n = ph.size
        for i in np.where(ph <= PHASE_T)[0]:
            if j == 0 and i < EDGE_PX and (changed or run_start):
                c = "first_pixel"
            elif i < EDGE_PX or i >= n - EDGE_PX:
                c = "turnaround"
            elif amp is not None and A0 and A_sp and amp[i] - A_sp > 0.5 * (A0 - A_sp):
                c = "tracking_loss"
            elif F[i] > F_TOUCH:
                c = "repulsive_touch"
            elif ph[i] > PHASE_T - 3:
                c = "near_reference"
            else:
                c = "switching"
            counts[c] += 1
            where.append((k, int(i), c))
    return counts, where


def image_features(lines, A0, A_sp):
    """Whole-image coverage and force: every reading of every line counted."""
    ph = np.concatenate([np.concatenate([_a(d, "Phase", k) for k in DIRS]) for d in lines])
    att = ph > PHASE_T
    nonatt_lines = sum(1 for d in lines if np.any(np.concatenate([_a(d, "Phase", k) for k in DIRS]) <= PHASE_T))
    out = dict(readings=int(ph.size), nonatt=int((~att).sum()), att_frac=float(att.mean()), lines_affected=nonatt_lines,
               pass_100=bool(att.all()), pass_999=bool(att.mean() >= 0.999), pass_99=bool(att.mean() >= 0.99),
               phase_min=float(ph.min()), margin=float(ph.min() - PHASE_T), phase_med=float(np.median(ph)),
               phase_p1=float(np.percentile(ph, 1)))
    cls = dict.fromkeys(CLASSES, 0)
    for i, d in enumerate(lines):
        c, _ = classify_nonattractive(d, A0, A_sp, run_start=(i == 0))
        for k in c:
            cls[k] += c[k]
    out["classes"] = cls
    if "MaxForce" in lines[0]["data"]:
        F = np.concatenate([np.concatenate([_a(d, "MaxForce", k) for k in DIRS]) for d in lines])
        out.update(fmax_nN=float(F.max() / NN), f99_nN=float(np.percentile(F, 99) / NN),
                   f95_nN=float(np.percentile(F, 95) / NN), fmed_nN=float(np.median(F) / NN),
                   touch_frac=float(np.mean(F > F_TOUCH)), n_spike2=int((F > SPIKE_2).sum()),
                   n_spike6=int((F > SPIKE_6).sum()), att_low_force_frac=float(np.mean(att & (F <= F_TOUCH))),
                   force_only_frac=float(np.mean(F <= F_TOUCH)))
    if "MinForce" in lines[0]["data"]:
        out["fmin_nN"] = float(min(np.nanmin(np.concatenate([_a(d, "MinForce", k) for k in DIRS])) for d in lines) / NN)
    H = np.array([_a(d, "Height", "Trace") for d in lines])
    R = np.array([_a(d, "Height", "Retrace") for d in lines])
    Ht = H - np.median(H, axis=1, keepdims=True)
    Rt = R - np.median(R, axis=1, keepdims=True)
    out["tr_rt_nm"] = float(np.sqrt(np.mean((Ht - Rt) ** 2)) / NM)
    lo, hi = np.percentile(Ht, [1, 99], axis=1)
    out["p2p_nm"] = float(np.median(hi - lo) / NM)
    if "Amplitude" in lines[0]["data"] and A_sp:
        A = np.concatenate([np.concatenate([_a(d, "Amplitude", k) for k in DIRS]) for d in lines])
        out["amp_err_rel"] = float(np.sqrt(np.mean((A - A_sp) ** 2)) / A_sp)
        out["tracking_loss_frac"] = float(np.mean(A - A_sp > 0.5 * (A0 - A_sp))) if A0 else None
    return out


def profile_fidelity(h_fast, h_ref, pixel):
    """Observable fidelity of a fast line against a conservative reference line over the
    same lateral positions (offsets removed): relief retention, correlation, lateral
    shift (by cross-correlation, in metres) and RMS difference.  Used where the surface is
    translation-invariant along the slow axis (stripes) or on the same line repeated."""
    a = np.asarray(h_fast, float) - np.median(h_fast)
    b = np.asarray(h_ref, float) - np.median(h_ref)
    lo_a, hi_a = np.percentile(a, [1, 99])
    lo_b, hi_b = np.percentile(b, [1, 99])
    relief_ref = hi_b - lo_b
    out = dict(relief_ref=float(relief_ref), relief=float(hi_a - lo_a))
    out["retention"] = float((hi_a - lo_a) / relief_ref) if relief_ref > 0 else None
    sa, sb = a.std(), b.std()
    if sa > 0 and sb > 0:
        cc = np.correlate((a - a.mean()) / sa, (b - b.mean()) / sb, mode="full") / a.size
        k = int(np.argmax(cc))
        out["corr"] = float(np.corrcoef(a, b)[0, 1])
        out["corr_peak"] = float(cc[k])
        out["shift_m"] = float((k - (a.size - 1)) * pixel)
    out["rms_diff"] = float(np.sqrt(np.mean((a - b) ** 2)))
    return out
