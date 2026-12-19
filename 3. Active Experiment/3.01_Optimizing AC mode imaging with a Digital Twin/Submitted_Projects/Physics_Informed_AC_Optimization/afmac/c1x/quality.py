"""Observable image-quality signals and the frozen quality loss used by algorithms B and C.

Only instrument channels are used: Height, Amplitude, Phase (and MaxForce for the force
statistics, kept separate). Units are metres throughout; the loss is in metres too, because
in amplitude modulation a change of the tip-surface gap shows up one-for-one as a change of
amplitude (dA/dz ~ 1 on the tapping branch), so an amplitude error is a height error.

The loss and its weights were chosen on development data (scripts/c1x_offline.py, which is
the only place ground truth is read) and then frozen: see ``FROZEN``.
"""
from __future__ import annotations

import numpy as np

DIRS = ("Trace", "Retrace")


def line_observables(d: dict, A0: float, A_sp: float) -> dict:
    """Observable numbers for one scanned line (trace + retrace)."""
    x = d["data"]
    out = {}
    if "Amplitude" in x:
        es = [np.asarray(x["Amplitude"][k], float) - A_sp for k in DIRS if k in x["Amplitude"]]
        e = np.concatenate(es)
        out["amp_rms"] = float(np.sqrt(np.nanmean(e ** 2)))
        # contact lost: amplitude within 20 % of the way back to free oscillation
        out["parachute"] = float(np.nanmean(e > 0.8 * (A0 - A_sp))) if A0 > A_sp else 0.0
        lag, hf = [], []
        for ee in es:
            ee = ee[np.isfinite(ee)]
            if ee.size > 8 and np.std(ee) > 0:
                ee = ee - ee.mean()
                lag.append(np.corrcoef(ee[:-1], ee[1:])[0, 1])
                p = np.abs(np.fft.rfft(ee)) ** 2
                hf.append(p[len(p) // 2:].sum() / max(p[1:].sum(), 1e-300))
        out["lag1"] = float(np.mean(lag)) if lag else float("nan")
        out["hf_frac"] = float(np.mean(hf)) if hf else float("nan")
    if "Height" in x:
        tr = np.asarray(x["Height"]["Trace"], float)
        rt = np.asarray(x["Height"]["Retrace"], float)
        dd = (tr - np.nanmedian(tr)) - (rt - np.nanmedian(rt))
        out["tr_rt"] = float(np.sqrt(np.nanmean(dd ** 2)))
        h = np.concatenate([tr, rt])
        out["relief"] = float(np.nanpercentile(h, 99) - np.nanpercentile(h, 1))
    if "MaxForce" in x:
        mf = np.concatenate([np.asarray(x["MaxForce"][k], float) for k in DIRS])
        out["fmax"] = float(np.nanmax(mf))
        out["f99"] = float(np.nanpercentile(mf, 99))
    return out


# The proxy variants compared in the ablation (scripts/c1x_offline.py). Each maps the
# observables of a block of lines, plus the largest relief seen so far on this sample
# (relief_ref, also observable), to a loss in metres.
def _tracking(o):
    return np.sqrt(o["amp_rms"] ** 2 + 0.5 * o["tr_rt"] ** 2)


VARIANTS = {
    "trace_retrace": lambda o, ref: o["tr_rt"] / np.sqrt(2),
    "amplitude": lambda o, ref: o["amp_rms"],
    "tracking": lambda o, ref: _tracking(o),
    # while the amplitude is saturated near A0 the height is not following the surface: the
    # missing depth is of the order of the relief, which trace/retrace cannot show if both
    # directions float the same way
    "trace_retrace+contact": lambda o, ref: o["tr_rt"] / np.sqrt(2) + o["parachute"] * ref,
    "tracking+contact": lambda o, ref: _tracking(o) + o["parachute"] * ref,
    # penalise relief lost against the largest relief seen on this sample. Rejected: on the
    # development data a larger relief means *worse* images (edge overshoot, indentation)
    "tracking+contact+relief": lambda o, ref: _tracking(o) + o["parachute"] * ref
    + max(0.0, ref - o["relief"]) * 0.5,
}

# Frozen 2026-12-15 from the development data (scripts/c1x_offline.py, proxy_ablation.json):
# trace/retrace generalises best across held-out samples; every fitted combination
# overfitted. The contact term is a guard against the flattening failure, which the
# development data barely contain, so it cannot be validated there; it costs nothing on them.
FROZEN = "trace_retrace+contact"

# Feasibility, kept apart from the loss: a setting whose relief falls below this fraction of
# the median relief of everything measured on the sample is treated as flattened.
RELIEF_FLOOR = 0.5


def block_observables(lines_obs: list[dict]) -> dict:
    """Aggregate per-line observables over the lines of one setting (RMS for errors,
    mean for fractions, median for relief, max for the force)."""
    def rms(k):
        return float(np.sqrt(np.nanmean([o[k] ** 2 for o in lines_obs])))

    def mean(k):
        return float(np.nanmean([o[k] for o in lines_obs]))
    out = dict(amp_rms=rms("amp_rms"), tr_rt=rms("tr_rt"), parachute=mean("parachute"),
               lag1=mean("lag1"), hf_frac=mean("hf_frac"),
               relief=float(np.nanmedian([o["relief"] for o in lines_obs])))
    if all("fmax" in o for o in lines_obs):
        out["fmax"] = float(max(o["fmax"] for o in lines_obs))
        out["f99"] = float(np.median([o["f99"] for o in lines_obs]))
    return out


def loss(obs: dict, relief_ref: float, variant: str = FROZEN) -> float:
    return float(VARIANTS[variant](obs, relief_ref))
