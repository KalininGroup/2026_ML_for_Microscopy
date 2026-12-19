"""Acquisition decisions from the noise budget: accept, acquire more, or stop.

Every function here sees only observed holograms (never truth). The policy is
replayed on prefixes of a recorded stack: the decision after n pairs uses
pairs 1..n only.

Decision logic (frozen after validation, see ``FROZEN``):

1. No reliable fringes: if the sideband is buried in the detector noise floor
   (median sideband SNR below ``snr_min``) or bootstrap replicas show phase
   wrapping, averaging converges to the wrong answer -> ``invalid``.
2. Precision: inverse-variance weighted mean of per-pair measurements, with
   each pair's own noise budget as its variance (bad frames are down-weighted
   automatically).
3. Does the scatter match the noise budget? Excess scatter is measured with
   the Birge ratio R = sqrt(chi2 / (n-1)). If excess scatter has a *direction*
   (a trend or a step between early and late pairs) the specimen or set-up is
   changing and more frames will not recover the intended measurement ->
   ``invalid`` (nonstationary). Otherwise the interval is widened by R
   (zero-mean excess scatter, e.g. reference jitter, still averages down).
4. Forecast: frames needed to reach the tolerance, n * (halfwidth / tol)^2.
   If the forecast exceeds the budget, stop now (``invalid``, budget
   unreachable) instead of spending the rest of the budget.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import chi2, norm, t as student_t

from holo_challenge.core import reconstruct, measurement
from .noise import pair_budget

LOOKS = (2, 4, 8, 16)
FROZEN = {
    "tolerance": 0.03,
    "alpha": 0.05,
    # Stopping depends only on the noise budget and on scatter, never on the
    # estimate itself, so no optional-stopping (Bonferroni) penalty is applied
    # by default; set True to reproduce a look-corrected variant.
    "bonferroni_looks": False,
    "snr_min": 2.0,
    "wrap_max": 0.05,
    "p_nonstationary": 0.01,
    "min_pairs_to_accept": 4,
    "looks": LOOKS,
}


@dataclass
class PairRecord:
    value: float
    sigma: float
    snr: float
    wrap: float
    visibility: float
    phase: np.ndarray
    phase_sd: np.ndarray
    grad_sd: np.ndarray
    error: str | None = None


def _invalid_record(shape, error):
    nan = np.full(shape, np.nan)
    return PairRecord(np.nan, np.nan, 0.0, 1.0, 0.0, nan, nan, nan, error=error)


def analyse_pair(obj, ref, *, carrier=(0, 28), radius=8, n_boot=16, seed=0):
    """Reconstruction + noise budget for one pair. Malformed or noise-free
    input yields a record flagged with ``error`` instead of raising, so the
    policy can report ``invalid_input`` rather than a non-finite result."""
    try:
        rec = reconstruct(obj, ref, carrier=carrier, radius=radius)
        b = pair_budget(obj, ref, carrier=carrier, radius=radius, n_boot=n_boot, seed=seed)
    except ValueError as exc:
        shape = np.shape(obj) if np.ndim(obj) == 2 else (1, 1)
        return _invalid_record(shape, str(exc))
    return PairRecord(
        value=measurement(rec.phase),
        sigma=b.sigma_measurement,
        snr=b.sideband_snr,
        wrap=b.wrap_fraction,
        visibility=rec.visibility,
        phase=rec.phase,
        phase_sd=b.phase_sd_map,
        grad_sd=b.grad_sd_map,
    )


def _wmean(v, w):
    return float(np.sum(w * v) / np.sum(w))


def nonstationarity(values, sigmas):
    """Truth-free tests of whether repeats agree with the noise budget.

    Returns Birge ratio, its chi-square p-value, and p-values for a linear
    trend and for the best single step (Bonferroni over split points).
    """
    v, s = np.asarray(values, float), np.asarray(sigmas, float)
    n = len(v)
    w = 1 / s**2
    m = _wmean(v, w)
    q = float(np.sum(w * (v - m) ** 2))
    birge = float(np.sqrt(q / (n - 1)))
    p_disp = float(chi2.sf(q, n - 1))
    # Weighted linear trend against acquisition order, slope z-test using the
    # larger of the budget or the observed residual scatter.
    i = np.arange(n, dtype=float)
    ib = _wmean(i, w)
    sxx = np.sum(w * (i - ib) ** 2)
    slope = np.sum(w * (i - ib) * (v - m)) / sxx
    resid = v - (m + slope * (i - ib))
    scale = max(1.0, float(np.sum(w * resid**2) / max(n - 2, 1)))
    z_trend = slope / np.sqrt(scale / sxx)
    p_trend = float(2 * student_t.sf(abs(z_trend), max(n - 2, 1)))
    # Best single step between early and late frames.
    p_step = 1.0
    dof = max(n - 2, 1)
    splits = range(2, n - 1)
    for k in splits:
        a, b = slice(0, k), slice(k, n)
        ma, mb = _wmean(v[a], w[a]), _wmean(v[b], w[b])
        d = ma - mb
        # Scale by the scatter left *within* the two segments, so zero-mean
        # excess noise (e.g. reference jitter) is not mistaken for a step.
        within = np.sum(w[a] * (v[a] - ma) ** 2) + np.sum(w[b] * (v[b] - mb) ** 2)
        r2 = max(1.0, float(within / max(n - 2, 1)))
        se = np.sqrt(r2 * (1 / w[a].sum() + 1 / w[b].sum()))
        p = 2 * student_t.sf(abs(d) / se, dof) * len(splits)
        p_step = min(p_step, float(p))
    return {"birge": birge, "p_dispersion": p_disp, "p_trend": p_trend, "p_step": min(1.0, p_step)}


def decide(records, *, budget_pairs=16, params=FROZEN):
    """Decision after observing ``records`` (pairs 1..n)."""
    n = len(records)
    tol = params["tolerance"]
    bad = [r for r in records if r.error or not (np.isfinite(r.value) and np.isfinite(r.sigma) and r.sigma > 0)]
    if bad:
        # Never weight, accept or forecast from missing noise evidence.
        return {
            "estimate_rad": None, "sigma_budget_rad": None, "sideband_snr": None,
            "wrap_fraction": None, "birge": None, "p_dispersion": None, "p_trend": None,
            "p_step": None, "pairs": n, "half_width_rad": None, "lower_rad": None,
            "upper_rad": None, "forecast_pairs": None, "decision": "invalid",
            "reason": "invalid_input", "detail": bad[0].error or "non-finite or zero noise budget",
        }
    looks = len(params["looks"]) if params.get("bonferroni_looks") else 1
    z = norm.ppf(1 - params["alpha"] / (2 * looks))
    v = np.array([r.value for r in records])
    s = np.array([r.sigma for r in records])
    snr = float(np.median([r.snr for r in records]))
    wrap = float(np.mean([r.wrap for r in records]))
    w = 1 / s**2
    est = _wmean(v, w)
    sigma_stat = float(1 / np.sqrt(w.sum()))
    out = {
        "estimate_rad": est,
        "sigma_budget_rad": sigma_stat,
        "sideband_snr": snr,
        "wrap_fraction": wrap,
        "birge": np.nan,
        "p_dispersion": np.nan,
        "p_trend": np.nan,
        "p_step": np.nan,
        "pairs": n,
    }
    inflate = 1.0
    nonstat = False
    if n >= 4:
        ns = nonstationarity(v, s)
        out.update(ns)
        inflate = max(1.0, ns["birge"])
        nonstat = min(ns["p_trend"], ns["p_step"]) < params["p_nonstationary"]
    half = float(z * sigma_stat * inflate)
    out.update(half_width_rad=half, lower_rad=est - half, upper_rad=est + half)
    need = int(np.ceil(n * (half / tol) ** 2))
    out["forecast_pairs"] = need
    if snr < params["snr_min"] or wrap > params["wrap_max"]:
        out.update(decision="invalid", reason="no_reliable_fringes")
    elif nonstat:
        out.update(decision="invalid", reason="nonstationary_more_frames_wont_help")
    elif half <= tol and n >= params["min_pairs_to_accept"]:
        out.update(decision="accept", reason="noise_budget_met")
    elif need > budget_pairs and params.get("forecast_stop", True):
        out.update(decision="invalid", reason="budget_unreachable")
    else:
        out.update(decision="acquire_more", reason="forecast_within_budget")
    return out


def replay(records, *, params=FROZEN, budget_pairs=16):
    """Sequential replay over scheduled looks. Returns final result + history."""
    history = []
    for n in params["looks"]:
        d = decide(records[:n], budget_pairs=budget_pairs, params=params)
        history.append(d)
        if d["decision"] != "acquire_more":
            break
    final = dict(history[-1])
    if final["decision"] == "acquire_more":
        final.update(decision="invalid", reason="precision_budget_exhausted")
    return final, history


def combined_maps(records):
    """Inverse-variance weighted phase map with per-pixel and gradient sd."""
    w = np.array([1 / r.sigma**2 for r in records])
    w = w / w.sum()
    phase = np.tensordot(w, np.array([r.phase for r in records]), axes=1)
    phase_sd = np.sqrt(np.tensordot(w**2, np.array([r.phase_sd**2 for r in records]), axes=1))
    grad_sd = np.sqrt(np.tensordot(w**2, np.array([r.grad_sd**2 for r in records]), axes=1))
    return phase, phase_sd, grad_sd
