"""Repulsive-stability features, violation classes and coverage, from instrument channels.

Convention (twin schema, after ``core.prepare_ac`` centres the free phase at 90 deg):
phase < 90 deg is the net-repulsive regime, phase > 90 deg net attractive.  A reading of
exactly 90 deg is counted as NOT repulsive (strict).  Every pixel stays in every count:
the classes below explain violations, they never remove them.

Signals used: Phase, Amplitude, Height, MaxForce, MinForce (MaxForce/MinForce are the
organizer-provided force channels).  Truth and NormMean are never read here.
"""
from __future__ import annotations

import numpy as np

from afmac import core

PHASE_T = 90.0          # deg: the transition after phase centring
F_TOUCH = 0.05e-9       # N: MaxForce above this = the tip pressed on the sample at that pixel
EDGE_PX = 2             # pixels at each end of a pass counted as the turnaround zone
OSC_LAG = -0.15         # lag-1 correlation of the amplitude error below this = loop oscillating
OSC_ERR = 0.015         # "growth" rule: the amplitude error must also be large.  Live: the three lines past
                        # the repulsive-mode gain cliff (42.8) had lag-1 -0.32..-0.42 with amp_err 0.023-0.031
                        # and median force 320-575 nN; flat samples at gain <= 12 have lag-1 about -0.31 from
                        # pure noise (no topography to track) with amp_err about 0.003.
CLASSES = ("engagement", "change_transient", "turnaround", "oscillation", "tracking_loss",
           "boundary_noise", "marginal", "switching")


def _a(d, ch, k):
    return np.asarray(d["data"][ch][k], float)


def _max_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def phase_noise(d) -> float:
    """Robust pixel-to-pixel phase noise (deg) on repulsive pixels: 1.4826 MAD of the first
    difference / sqrt(2).  Edges of features inflate it slightly; it is an upper estimate."""
    diffs = []
    for k in core.DIRS:
        ph = _a(d, "Phase", k)
        ok = ph < PHASE_T
        dd = np.diff(ph)[ok[1:] & ok[:-1]]
        if dd.size:
            diffs.append(dd)
    if not diffs:
        return float("nan")
    dd = np.concatenate(diffs)
    return float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2))


def as_arrays(d: dict) -> dict:
    """Saved lines hold lists, live lines numpy arrays: return a copy with arrays."""
    data = {ch: {k: np.asarray(v, float) for k, v in dirs.items()} for ch, dirs in d["data"].items()}
    return {**d, "data": data}


def line_features(d: dict, A0: float | None = None, A_sp: float | None = None) -> dict:
    """Everything the controllers and the evaluation use from one line (trace + retrace)."""
    d = as_arrays(d)
    A_sp = A_sp or d.get("setpoint")
    out = core.line_stats(d, A_sp=A_sp, A0=A0)
    ph = {k: _a(d, "Phase", k) for k in core.DIRS}
    mf = {k: _a(d, "MaxForce", k) for k in core.DIRS}
    allp = np.concatenate(list(ph.values()))
    allf = np.concatenate(list(mf.values()))
    inner = np.concatenate([v[EDGE_PX:-EDGE_PX] for v in ph.values()])
    nonrep = allp >= PHASE_T
    out.update(
        n=int(allp.size), nonrep=int(nonrep.sum()), rep_frac=float(np.mean(~nonrep)),
        phase_max=float(np.nanmax(allp)), phase_med=float(np.nanmedian(allp)),
        phase_p99=float(np.nanpercentile(allp, 99)), phase_p999=float(np.nanpercentile(allp, 99.9)),
        margin=float(PHASE_T - np.nanmax(allp)), margin_inner=float(PHASE_T - np.nanmax(inner)),
        margin_p99=float(PHASE_T - np.nanpercentile(allp, 99)),
        max_consec=int(max(_max_run(v >= PHASE_T) for v in ph.values())),
        fmax=float(np.nanmax(allf)), fmed=float(np.nanmedian(allf)),
        f95=float(np.nanpercentile(allf, 95)), f99=float(np.nanpercentile(allf, 99)),
        touch=float(np.mean(allf > F_TOUCH)),
        rep_contact=float(np.mean((allp < PHASE_T) & (allf > F_TOUCH))),
        phase_noise=phase_noise(d),
    )
    if "MinForce" in d["data"]:
        out["fmin"] = float(np.nanmin(np.concatenate([_a(d, "MinForce", k) for k in core.DIRS])))
    return out


def oscillating(f, rule: str = "lag1", ref: dict | None = None) -> bool:
    """Loop-oscillation signature of one line.  rule "lag1" (algorithms B and C as benchmarked):
    lag-1 < OSC_LAG.  rule "growth" (B2): lag-1 < OSC_LAG and the error or force also blew up
    (amp_err > OSC_ERR, or median force > 3x the reference lines' median force)."""
    lag = f.get("lag1")
    if lag is None or lag >= OSC_LAG:
        return False
    if rule == "lag1":
        return True
    if (f.get("amp_err") or 0.0) > OSC_ERR:
        return True
    return bool(ref and ref.get("fmed") and f.get("fmed", 0.0) > 3 * ref["fmed"])


def classify_pixels(d: dict, feats: dict, changed: bool, run_start: bool, A0=None, A_sp=None,
                    osc_rule: str = "lag1") -> dict:
    """Assign each non-repulsive pixel of a line to one class (first match in this order):

    engagement        first pixels of the first pass of a run (the tip lands on the surface)
    change_transient  first 8 pixels of the first pass after the settings changed
    oscillation       the whole line shows the loop-oscillation signature (lag-1 < -0.15)
    tracking_loss     amplitude more than half-way back to free oscillation (tip left the surface)
    turnaround        within EDGE_PX of either end of a pass, settings unchanged
    boundary_noise    phase within 3 noise sigmas (at least 0.5 deg) above 90, an isolated pixel,
                      and the line's 99th-percentile phase at least that band below 90 (a lone
                      outlier, not a line sitting at the boundary)
    marginal          phase below 92 deg (near the boundary but not explained as noise)
    switching         the rest: the tip is on the attractive branch
    """
    d = as_arrays(d)
    counts = dict.fromkeys(CLASSES, 0)
    sig = feats.get("phase_noise")
    sig = 0.0 if sig is None or not np.isfinite(sig) else sig
    band = max(0.5, 3 * sig)
    osc = oscillating(feats, osc_rule)
    A_sp = A_sp or d.get("setpoint")
    for j, k in enumerate(core.DIRS):
        ph = _a(d, "Phase", k)
        amp = _a(d, "Amplitude", k) if "Amplitude" in d["data"] else None
        bad = np.where(ph >= PHASE_T)[0]
        n = ph.size
        for i in bad:
            if run_start and j == 0 and i < EDGE_PX:
                c = "engagement"
            elif changed and j == 0 and i < 8:
                c = "change_transient"
            elif osc:
                c = "oscillation"
            elif amp is not None and A0 and A_sp and amp[i] - A_sp > 0.5 * (A0 - A_sp):
                c = "tracking_loss"
            elif i < EDGE_PX or i >= n - EDGE_PX:
                c = "turnaround"
            elif ph[i] < PHASE_T + band and feats["margin_p99"] >= band and \
                    not (ph[max(i - 1, 0)] >= PHASE_T or ph[min(i + 1, n - 1)] >= PHASE_T):
                c = "boundary_noise"
            elif ph[i] < PHASE_T + 2:
                c = "marginal"
            else:
                c = "switching"
            counts[c] += 1
    return counts


def _settings_key(ap: dict) -> tuple:
    return tuple(round(float(ap.get(k) or 0), 6) for k in ("setpoint_ac", "drive_amp", "gain", "scan_rate"))


def coverage(lines: list, inst=None) -> dict:
    """Image-level repulsive coverage, with every pixel counted.

    pass_100 / pass_999 / pass_99: fraction of repulsive readings reaches 100 %, 99.9 %, 99 %.
    combined: repulsive by phase AND in contact by force (MaxForce > F_TOUCH) at the same pixel.
    columns_repeat: pixel columns with violations on 3 or more lines (localized, material- or
    geometry-bound) as opposed to scattered ones."""
    ph, mf, mn = [], [], []
    affected, classes, consec, margins, cols = 0, dict.fromkeys(CLASSES, 0), 0, [], {}
    prev = None
    for i, d in enumerate(lines):
        d = as_arrays(d)
        ap = d.get("applied") or {}
        A0 = (ap.get("drive_amp") or 0) * inst.m_per_drive_volt if inst is not None else None
        A_sp = d.get("setpoint")
        f = line_features(d, A0=A0, A_sp=A_sp)
        changed = prev is not None and _settings_key(ap) != prev
        prev = _settings_key(ap)
        cl = classify_pixels(d, f, changed=changed, run_start=(i == 0), A0=A0, A_sp=A_sp)
        for k, v in cl.items():
            classes[k] += v
        affected += f["nonrep"] > 0
        consec = max(consec, f["max_consec"])
        margins.append(f["margin"])
        for k in core.DIRS:
            p = _a(d, "Phase", k)
            ph.append(p)
            mf.append(_a(d, "MaxForce", k))
            if "MinForce" in d["data"]:
                mn.append(_a(d, "MinForce", k))
            for c in np.where(p >= PHASE_T)[0]:
                cols.setdefault(int(c), set()).add(i)
    ph, mf = np.concatenate(ph), np.concatenate(mf)
    rep = ph < PHASE_T
    frac = float(rep.mean())
    return dict(readings=int(ph.size), nonrep=int((~rep).sum()), rep_frac=frac,
                pass_100=bool(frac == 1.0), pass_999=bool(frac >= 0.999), pass_99=bool(frac >= 0.99),
                lines_affected=int(affected), max_consec=int(consec),
                min_margin=float(min(margins)), median_line_margin=float(np.median(margins)),
                phase_max=float(ph.max()), phase_p999=float(np.percentile(ph, 99.9)),
                phase_med=float(np.median(ph)),
                contact_frac=float(np.mean(mf > F_TOUCH)),
                combined_frac=float(np.mean(rep & (mf > F_TOUCH))),
                fmax_nN=float(mf.max() / 1e-9), f99_nN=float(np.percentile(mf, 99) / 1e-9),
                f95_nN=float(np.percentile(mf, 95) / 1e-9), fmed_nN=float(np.median(mf) / 1e-9),
                fmin_nN=float(np.concatenate(mn).min() / 1e-9) if mn else None,
                classes=classes, columns_repeat=int(sum(len(v) >= 3 for v in cols.values())))
