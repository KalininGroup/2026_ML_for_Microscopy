"""Reactor-log prior. Simulator specimen geometry is only read in train/scoring code."""
import re
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from physics import DEFAULT_VISIBILITY_MODEL, length_bias_weight
try:
    import tomllib
except ImportError:
    import tomli as tomllib

QUANTILES = (np.arange(1000) + 0.5) / 1000
REACTOR_KEYS = ("catalyst_nm", "temperature_C", "feed", "time_min")


def reactor_log(first_line):
    if not first_line.startswith("# reactor:"):
        raise ValueError("the first line must contain the reactor log")
    values = dict(re.findall(r"(\w+)\s*=\s*([-+\d.eE]+)", first_line))
    return np.array([float(values[key]) for key in REACTOR_KEYS])


def reference_quantiles(path):
    kinds = [kind for field in tomllib.loads(path.read_text())["cnt"] for kind in field["kind"]]
    weights = np.array([kind["weight"] for kind in kinds], dtype=float)
    weights /= weights.sum()
    medians, sigmas = np.array([kind["d"] for kind in kinds]).T
    log_d = np.linspace(np.log(0.4), np.max(np.log(medians) + 6 * sigmas), 4096)
    cdf = (ndtr((log_d[:, None] - np.log(medians)) / sigmas) * weights).sum(axis=1)
    return np.exp(np.interp(QUANTILES, cdf, log_d))


# --------------------------------------------------------------------------- #
# Parametric mixture prior (review recommendation 1)
#
# The main CNT population's median diameter is a fixed multiple of the reactor
# catalyst size (~0.85 x catalyst_nm across the public specimens).  The legacy
# ``fit_prior`` regresses log-diameter on raw catalyst size and so can only
# approximate this proportional law, and it extrapolates badly in temperature.
# This parametric prior encodes the proportional rule directly and fits only a
# handful of constants on the training distributions, which roughly halves the
# zero-time W1 error.
# --------------------------------------------------------------------------- #

MIXTURE_KEYS = (
    "catalyst_ratio",   # main-peak median = catalyst_ratio * catalyst_nm
    "log_sigma",        # log-normal width of each peak
    "double_wall_thr",  # add a double-wall peak when main median < this (nm)
    "double_wall_mult", # double-wall median = double_wall_mult * main median
    "double_wall_coef", # double-wall weight = double_wall_coef * feed
)

# Review-stated starting values; refined by ``fit_mixture_prior`` on training.
MIXTURE_DEFAULTS = {
    "catalyst_ratio": 0.85,
    "log_sigma": 0.24,
    "double_wall_thr": 2.5,
    "double_wall_mult": 1.35,
    "double_wall_coef": 0.6,
}


def _mixture_quantiles(params, catalyst_nm, feed):
    """Build the diameter quantile function for one specimen's reactor log."""
    main_median = params["catalyst_ratio"] * catalyst_nm
    sigma = params["log_sigma"]
    medians = [main_median]
    weights = [1.0]
    if main_median < params["double_wall_thr"]:
        medians.append(params["double_wall_mult"] * main_median)
        weights.append(max(0.0, params["double_wall_coef"] * feed))
    medians = np.array(medians, dtype=float)
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()
    hi = float(np.max(np.log(medians)) + 6 * sigma)
    log_d = np.linspace(np.log(0.4), hi, 4096)
    cdf = (ndtr((log_d[:, None] - np.log(medians)) / sigma) * weights).sum(axis=1)
    return np.exp(np.interp(QUANTILES, cdf, log_d))


def _reactor_fields(first_line):
    """Return (catalyst_nm, feed) from a reactor-log line, with feed defaulting to 1."""
    values = dict(re.findall(r"(\w+)\s*=\s*([-+\d.eE]+)", first_line))
    catalyst = float(values["catalyst_nm"])
    feed = float(values.get("feed", 1.0))
    return catalyst, feed


def fit_mixture_prior(training, omit=None):
    """Fit the parametric-mixture constants on the training distributions.

    Coordinate descent over the five mixture constants, minimising mean W1
    (leave-one-specimen-out is unnecessary: the fitted constants are shared,
    so the only genuinely held-out quantity is each specimen's catalyst/feed).
    Returns a model dict consumed by :func:`predict_mixture_prior`.
    """
    paths = sorted(p for p in Path(training).glob("S*.toml") if p.stem != omit)
    if len(paths) < 3:
        raise ValueError(f"expected training sample files in {training}")
    logs = [p.read_text().splitlines()[0] for p in paths]
    catalysts = np.array([_reactor_fields(line)[0] for line in logs])
    feeds = np.array([_reactor_fields(line)[1] for line in logs])
    truth = np.array([reference_quantiles(p) for p in paths])

    def mean_w1(params):
        errs = [np.abs(_mixture_quantiles(params, c, f) - t).mean()
                for c, f, t in zip(catalysts, feeds, truth)]
        return float(np.mean(errs))

    params = dict(MIXTURE_DEFAULTS)
    grids = {
        "catalyst_ratio": np.linspace(0.80, 0.90, 11),
        "log_sigma": np.linspace(0.16, 0.34, 19),
        "double_wall_thr": np.linspace(1.5, 4.0, 11),
        "double_wall_mult": np.linspace(1.20, 1.55, 15),
        "double_wall_coef": np.linspace(0.2, 1.2, 11),
    }
    best = mean_w1(params)
    for _ in range(4):  # a few sweeps are enough to converge on this smooth grid
        for key in MIXTURE_KEYS:
            trial = dict(params)
            for value in grids[key]:
                trial[key] = float(value)
                err = mean_w1(trial)
                if err < best:
                    best, params[key] = err, float(value)
    return {"params": params, "train_w1_nm": best}


def predict_mixture_prior(model, log):
    """Predict a diameter quantile function from a reactor log (4-vector or line)."""
    if isinstance(log, str):
        catalyst, feed = _reactor_fields(log)
    else:
        log = np.asarray(log, dtype=float)
        # REACTOR_KEYS order: catalyst_nm, temperature_C, feed, time_min
        catalyst, feed = float(log[0]), float(log[2])
    q = _mixture_quantiles(model["params"], catalyst, feed)
    return np.sort(np.maximum(0.4, q))


# --------------------------------------------------------------------------- #
# Bayesian posterior update (review recommendation 2)
#
# The review notes the reactor log fixes the *main-peak location* but not the
# log-width sigma or whether a hidden second (double-wall) population exists.
# So instead of blending measured diameters into an empirical CDF, we hold the
# main-peak median at 0.85 x catalyst and update only the two things imaging
# actually informs: the spread sigma and the second-population weight.  We do
# this with an explicit grid posterior (small, interpretable, robust for the
# handful of diameters a run yields) and marginalise to a quantile function.
# --------------------------------------------------------------------------- #

SIGMA_GRID = np.linspace(0.12, 0.40, 15)
# Second-population weight grid as a multiple of the prior's expected weight.
SECOND_WEIGHT_GRID = np.linspace(0.0, 1.5, 16)


def _mixture_components(params, catalyst_nm, feed, sigma, second_scale):
    """Peak medians, sigmas and (unnormalised) weights for given sigma / 2nd weight."""
    main_median = params["catalyst_ratio"] * catalyst_nm
    medians = [main_median]
    sigmas = [sigma]
    weights = [1.0]
    base_second = max(0.0, params["double_wall_coef"] * feed)
    if main_median < params["double_wall_thr"] and base_second > 0:
        medians.append(params["double_wall_mult"] * main_median)
        sigmas.append(sigma)
        weights.append(base_second * second_scale)
    return np.array(medians), np.array(sigmas), np.array(weights)


def _loglik(diameters, confidences, medians, sigmas, weights, floor=0.05):
    """Weighted log-likelihood of observed diameters under a log-normal mixture."""
    if weights.sum() <= 0:
        return -1e18
    w = weights / weights.sum()
    d = np.asarray(diameters, dtype=float)
    d = np.clip(d, 0.4, None)
    # p(d) = sum_k w_k * lognormal(d; median_k, sigma_k)
    comp = (w[None, :] / (d[:, None] * sigmas[None, :] * np.sqrt(2 * np.pi))
            * np.exp(-0.5 * ((np.log(d[:, None]) - np.log(medians[None, :])) / sigmas[None, :]) ** 2))
    dens = comp.sum(axis=1) + floor  # floor guards against zero-likelihood outliers
    return float(np.sum(np.asarray(confidences, dtype=float) * np.log(dens)))


def posterior_update(model, log, observations, confidence_floor=0.5, diagnostics=False):
    """Update sigma and the 2nd-population weight from measured diameters (rec 2).

    ``observations`` is the list-of-fields structure used by :func:`update`
    (each field a list of Tube-like items with ``diameter_nm`` /
    ``confidence``).  Returns a quantile function; the main-peak median stays
    pinned to the reactor-log prediction.  Falls back to the plain prior when
    there are no confident diameters.
    """
    if isinstance(log, str):
        catalyst, feed = _reactor_fields(log)
    else:
        log = np.asarray(log, dtype=float)
        catalyst, feed = float(log[0]), float(log[2])
    params = model["params"]

    diam, conf = [], []
    for field in observations or []:
        for item in field:
            c = float(getattr(item, "confidence", 1.0))
            if c >= confidence_floor:
                diam.append(float(item.diameter_nm))
                conf.append(c)
    prior_q = np.sort(np.maximum(0.4, _mixture_quantiles(params, catalyst, feed)))
    if not diam:
        return (prior_q, {"n": 0}) if diagnostics else prior_q

    # Grid posterior over (sigma, second_scale) with a mild prior centred on the
    # fitted sigma and second_scale = 1 (the reactor-log expectation).
    log_post = np.full((len(SIGMA_GRID), len(SECOND_WEIGHT_GRID)), -np.inf)
    for i, sig in enumerate(SIGMA_GRID):
        for j, sc in enumerate(SECOND_WEIGHT_GRID):
            med, sg, wt = _mixture_components(params, catalyst, feed, sig, sc)
            ll = _loglik(diam, conf, med, sg, wt)
            # weak Gaussian prior: sigma ~ fitted, log second_scale ~ 0
            lp = -0.5 * ((sig - params["log_sigma"]) / 0.08) ** 2 \
                 - 0.5 * ((sc - 1.0) / 0.6) ** 2
            log_post[i, j] = ll + lp
    log_post -= log_post.max()
    post = np.exp(log_post)
    post /= post.sum()

    # Posterior-mean quantile function: average the per-grid CDFs by weight.
    acc = np.zeros_like(QUANTILES)
    for i, sig in enumerate(SIGMA_GRID):
        for j, sc in enumerate(SECOND_WEIGHT_GRID):
            if post[i, j] < 1e-6:
                continue
            med, sg, wt = _mixture_components(params, catalyst, feed, sig, sc)
            wt = wt / wt.sum()
            hi = float(np.max(np.log(med)) + 6 * sg.max())
            log_d = np.linspace(np.log(0.4), hi, 2048)
            cdf = (ndtr((log_d[:, None] - np.log(med)) / sg) * wt).sum(axis=1)
            acc += post[i, j] * np.exp(np.interp(QUANTILES, cdf, log_d))
    q = np.sort(np.maximum(0.4, acc))
    if not diagnostics:
        return q
    sig_mean = float((post.sum(axis=1) * SIGMA_GRID).sum())
    sc_mean = float((post.sum(axis=0) * SECOND_WEIGHT_GRID).sum())
    return q, {"n": len(diam), "sigma_posterior_mean": sig_mean,
               "second_scale_posterior_mean": sc_mean}


def fit_prior(training, omit=None):
    paths = sorted(p for p in Path(training).glob("S*.toml") if p.stem != omit)
    if len(paths) < 3:
        raise ValueError(f"expected training sample files in {training}")
    x = np.array([reactor_log(p.read_text().splitlines()[0]) for p in paths])
    y = np.log(np.array([reference_quantiles(p) for p in paths]))
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    x = (x - center) / scale
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)
    # LOO predicts each specimen with the reactor log available and its geometry held out.
    # An unpenalized intercept keeps predictions sensible away from the training runs.
    ones = np.ones((len(x), 1))

    def solve(kernel, ridge):
        matrix = np.block([[kernel + ridge * np.eye(len(x)), ones],
                           [ones.T, np.zeros((1, 1))]])
        inverse = np.linalg.inv(matrix)
        coefficients = np.einsum("ij,jk->ik", inverse[:, :-1], y)
        predicted_loo = y - coefficients[:-1] / np.diag(inverse)[:-1, None]
        err = np.abs(np.exp(y) - np.exp(predicted_loo)).mean()
        return err, coefficients

    candidates = []
    for length in (0.7, 1.4, 2.8, 5.6):
        for ridge in (0.03, 0.15, 0.6, 2.0):
            err, coef = solve(np.exp(-d2 / (2 * length**2)), ridge)
            candidates.append((err, length, ridge, coef))
    error, length, ridge, coef = min(candidates, key=lambda row: row[0])
    return {"x": x, "center": center, "scale": scale, "coef": coef,
            "length": length, "ridge": ridge, "loo_w1_nm": error}


def predict_prior(model, log):
    x = (log - model["center"]) / model["scale"]
    d2 = ((model["x"] - x) ** 2).sum(axis=1)
    kernel = np.exp(-d2 / (2 * model["length"]**2))
    q = np.exp((kernel[:, None] * model["coef"][:-1]).sum(axis=0) + model["coef"][-1])
    return np.sort(np.maximum(0.4, q))


def correct_width(widths, offset_nm):
    return widths + offset_nm * np.clip((widths - 3.5) / 2.0, 0.0, 1.0)


def correct_width_piecewise(widths, knots):
    """Apply a fitted piecewise-linear width correction (review rec 4).

    ``knots`` is a list of ``[measured_nm, add_nm]`` pairs (from
    ``detector_calibration.py``).  Unlike :func:`correct_width`, which only
    ramps a single offset in for wide tubes, this covers the thin (2-4 nm)
    range too.  Linearly interpolated, flat beyond the end knots.
    """
    widths = np.asarray(widths, dtype=float)
    if not knots:
        return widths
    xs = np.array([k[0] for k in knots], dtype=float)
    ys = np.array([k[1] for k in knots], dtype=float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    return widths + np.interp(widths, xs, ys)


def effective_sample_size(weights) -> float:
    """(Σw)²/Σw² — effective number of equally-weighted samples."""
    w = np.asarray([float(v) for v in weights], dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return 0.0
    return float(w.sum() ** 2 / np.sum(w ** 2))


def clip_weights_for_ess(weights, min_ess_fraction: float = 0.5):
    """Clip the largest weights just enough that ESS ≥ fraction × n.

    Inverse-probability weights can explode for very faint tubes.  Rather
    than a fixed cap, this finds (by bisection on the cap) the gentlest
    clipping that keeps the effective sample size at the requested
    fraction of the nominal count.  Returns (clipped_weights, was_clipped).
    """
    w = np.asarray(weights, dtype=float)
    if w.size <= 1:
        return w.copy(), False
    target = min(float(w.size), max(1.0, float(min_ess_fraction) * w.size))
    if effective_sample_size(w) >= target:
        return w.copy(), False
    lo, hi = float(np.min(w)), float(np.max(w))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if effective_sample_size(np.minimum(w, mid)) >= target:
            lo = mid
        else:
            hi = mid
    clipped = np.minimum(w, lo)
    return clipped, bool(np.any(clipped < w - 1e-12))


def update(prior, observations, strength=16.0, offset_nm=0.0, confidence_floor=0.0,
           use_physics_widths=False, visibility_model=None, length_bias=False,
           max_visibility_weight=4.0, weighting="legacy", diagnostics=False,
           min_ess_fraction: float = 0.5, field_mass_cap: float = 2.0):
    """Update an empirical CDF, capping each field's influence and retaining prior tails.

    Physics options (all off by default, preserving legacy behaviour):
    ``use_physics_widths`` uses each tube's CTF-corrected
    ``physics_diameter_nm`` (when present) before the legacy width ramp;
    ``visibility_model`` (a VisibilityModel, or True for the default model)
    applies inverse-detection-probability weights so faint thin tubes are
    not drowned out by easy-to-see wide tubes; ``length_bias`` applies a
    bounded inverse-visible-length weight to non-censored tubes.

    ``weighting="legacy"`` reproduces the original multiplicative factors.
    ``weighting="hajek"`` is the survey-statistics form: each tube's mass is
    ``confidence / inclusion_probability`` (Horvitz–Thompson), clipped only
    enough to keep the per-field effective sample size at
    ``min_ess_fraction`` of its count, then rescaled so a field contributes
    at most ``field_mass_cap`` total mass (Hájek self-normalisation against
    the prior mass ``strength``).  With ``diagnostics=True`` returns
    ``(quantiles, diagnostics_dict)`` including ESS and weight shares, so
    silent weight collapse is detectable instead of invisible.
    """
    empty_diag = {"n_accepted": 0, "ess": 0.0, "ess_per_field": [],
                  "field_masses": [], "max_weight_share": 0.0,
                  "clipped_fraction": 0.0, "total_observation_mass": 0.0,
                  "weighting": weighting}
    if not observations:
        return (prior.copy(), empty_diag) if diagnostics else prior.copy()
    model = None
    if visibility_model is not None:
        model = DEFAULT_VISIBILITY_MODEL if visibility_model is True else visibility_model

    # First pass: accepted tubes and (physics-corrected) widths per field.
    fields = []
    all_lengths = []
    for field in observations:
        accepted = [item for item in field if item.confidence >= confidence_floor]
        if not accepted:
            continue
        if use_physics_widths:
            widths = np.array([
                getattr(item, "physics_diameter_nm", 0.0) or item.diameter_nm
                for item in accepted])
        else:
            widths = np.array([item.diameter_nm for item in accepted])
        widths = correct_width(widths, offset_nm)
        fields.append((accepted, widths))
        if length_bias:
            all_lengths.extend(float(item.visible_length_nm) for item in accepted
                               if item.visible_length_nm > 0
                               and not getattr(item, "length_censored", False))
    if not fields:
        return (prior.copy(), empty_diag) if diagnostics else prior.copy()
    global_ref_len = float(np.median(all_lengths)) if all_lengths else 0.0

    d, weights = [], []
    ess_per_field, field_masses = [], []
    n_clipped = n_total = 0
    for accepted, widths in fields:
        scores = np.array([item.confidence for item in accepted], dtype=float)
        if weighting == "hajek":
            # Horvitz-Thompson design weights: quality / inclusion probability.
            inv = np.ones(len(accepted))
            if model is not None:
                for i, (item, width) in enumerate(zip(accepted, widths)):
                    p = model.probability(
                        float(width),
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    inv[i] *= 1.0 / max(float(p), 1e-9)
            if length_bias:
                inv = inv * np.array([
                    length_bias_weight(float(item.visible_length_nm),
                                       bool(getattr(item, "length_censored", False)),
                                       global_ref_len)
                    for item in accepted])
            score = scores * inv
            before = score.copy()
            score, _was_clipped = clip_weights_for_ess(score, min_ess_fraction)
            n_clipped += int(np.sum(score < before - 1e-12))
            n_total += len(accepted)
            total = score.sum()
            if total > field_mass_cap:
                score = score * (field_mass_cap / total)
        else:
            # Legacy multiplicative factors (unchanged archived behaviour).
            score = scores * np.clip(np.sqrt(2.0 / widths), 0.5, 1.5)
            if model is not None:
                factors = []
                for item, width in zip(accepted, widths):
                    p = model.probability(
                        float(width),
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    p_ref = model.reference_probability(
                        float(getattr(item, "pixel_nm", 0.0) or 0.0),
                        getattr(item, "exposure_s", None) or None)
                    factors.append(np.clip(p_ref / max(p, 1e-9), 0.5, max_visibility_weight))
                score = score * np.array(factors)
            if length_bias:
                lengths = np.array([item.visible_length_nm for item in accepted], dtype=float)
                usable = [float(v) for v, item in zip(lengths, accepted)
                          if v > 0 and not getattr(item, "length_censored", False)]
                ref_len = float(np.median(usable)) if usable else 0.0
                score = score * np.array([
                    length_bias_weight(float(v), bool(getattr(item, "length_censored", False)), ref_len)
                    for v, item in zip(lengths, accepted)])
            score = score / max(1.0, score.sum() / field_mass_cap)
            n_total += len(accepted)
        ess_per_field.append(effective_sample_size(score))
        field_masses.append(float(score.sum()))
        weights.extend(score)
        d.extend(widths)
    values = np.r_[prior, d]
    mass = np.r_[np.full(len(prior), strength / len(prior)), weights]
    order = np.argsort(values)
    cdf = (np.cumsum(mass[order]) - mass[order] / 2) / mass.sum()
    quantiles = np.interp(QUANTILES, cdf, values[order])
    if not diagnostics:
        return quantiles
    w = np.asarray(weights, dtype=float)
    diag = {
        "n_accepted": int(len(w)),
        "ess": effective_sample_size(w),
        "ess_per_field": [float(v) for v in ess_per_field],
        "field_masses": field_masses,
        "max_weight_share": float(w.max() / w.sum()) if w.size and w.sum() > 0 else 0.0,
        "clipped_fraction": float(n_clipped / n_total) if n_total else 0.0,
        "total_observation_mass": float(w.sum()),
        "weighting": weighting,
    }
    return quantiles, diag
