"""Model choice for test movies: the maximum multivalency N and the condition class (07 § 8; WP6).

**N by evidence.** Each movie is fitted twice with ``fit.fit_movie`` (δ free, everything else
as in v2), once with N = 6 and once with N = 18. Both models have the same free parameters
(kon, kloss, D_anchor, δ) and the same nuisance values (σ², p_gap), so they are compared by
their maximised marginal log-likelihood

    ℓ_N = Σ_tracks log ∫ L_i(θ̂_N, x) p(x) dx,

the per-track mobility scale x = log s integrated out (lognormal prior, τ_D) by adaptive
Gauss–Hermite around each track's x̂ (``marginal_loglik``). The decision statistic is the margin
Λ = ℓ_18 − ℓ_6 (natural log units); with equal prior odds P(N = 18) = 1/(1 + e^−Λ). Physics of
the separation: an N = 18 particle forced into N = 6 cannot explain mobilities below
D(6) = D_anchor/(6 + δ); the free δ absorbs part of it by going negative (seen in v2), so the
margin is a conservative test. Where the particles rarely hold more than two bonds (1/6 LPS,
kon ≪ kloss: class C15) N is not identifiable from motion: at low k the binding rate depends
only on kon·N, so both fits explain the data equally (Λ ≈ 0). The prior odds are therefore
not equal but P(class ∈ {C01, C03}) from a class model on N-free features of the N = 6 fit
(``PRIOR_FEATURES``), clipped to [0.02, 0.98]: clear evidence decides, the class decides only
where the motion is silent. The rule is validated on every movie with a known N, with the
class prior of a data/ movie taken leave-one-out.

**Class.** Features available without truth (``class_features``), standardised on `data/`,
a Gaussian class model with a pooled diagonal covariance (``fit_class_model``), and a soft
balanced assignment (each class five movies in `test/`, as in `data/`) by Sinkhorn scaling of
the probabilities, tempered so that a confident movie is not moved (``balance``). Classes are
priors, never answers (CLAUDE.md rule 7): C04, C09 and C12 share every known setting and are
not told apart by design.

Units: rates 1/s, D µm²/s, σ² µm², log-likelihoods in natural log units.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .fit import MovieFit, _log_prior, _Movie
from .prep import MovieSteps

N_CANDIDATES = (6, 18)


def marginal_loglik(steps: MovieSteps, fit: MovieFit, nodes: int = 7) -> float:
    """Σ_i log ∫ L_i(θ̂, x) p(x) dx (natural log) at the fitted parameters of ``fit``, by
    adaptive Gauss–Hermite around each track's x̂ with its Laplace sd. ``steps`` must be the
    steps the fit used (thinned or not)."""
    m = _Movie(steps, fit.n_sites, fit.delta, fit.sigma2_um2, fit.p_gap)
    theta = np.log([fit.kon_per_s, fit.kloss_per_s, fit.D_anchor_um2_s])
    v = float(np.log1p(fit.tau_D**2))
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    lw = np.log(w / w.sum()) + 0.5 * z**2
    vals = []
    for j in range(nodes):
        xj = fit.x_hat + fit.x_sd * z[j]
        # importance weight: prior and likelihood at the node over the N(x̂, sd²) proposal
        vals.append(lw[j] + m.ll(theta, xj) + _log_prior(xj, v) + np.log(fit.x_sd)
                    + 0.5 * np.log(2 * np.pi))
    return float(logsumexp(np.stack(vals), axis=0).sum())


def choose_n(loglik_by_n: dict[int, float], prior_p18: float = 0.5) -> dict:
    """Decision from the marginal log-likelihoods {6: ℓ_6, 18: ℓ_18} (natural log).

    Returns N (the more probable), margin Λ = ℓ_18 − ℓ_6 and P(N = 18) under ``prior_p18``."""
    lam = float(loglik_by_n[18] - loglik_by_n[6])
    lo = lam + np.log(prior_p18 / (1.0 - prior_p18))
    p18 = float(1.0 / (1.0 + np.exp(-np.clip(lo, -700, 700))))
    return {"n_sites": 18 if p18 > 0.5 else 6, "margin_ll": lam, "p_n18": p18}


# ---------------------------------------------------------------------------------- classes

CLASS_FEATURES = ("log_dt", "n18", "log_land_rate", "log_kon", "log_kloss", "log_D_anchor",
                  "delta", "log_sigma2", "censored_share")


# for the prior on N: features of the N = 6 fit of every movie, none of which encodes N itself
# (δ at N = 6 is left out: its N signal is already in the margin Λ)
PRIOR_FEATURES = ("log_dt", "log_land_rate", "log_kon", "log_kloss", "log_D_anchor",
                  "log_sigma2", "censored_share")
N18_CLASSES = ("C01", "C03")   # the conditions of data/ with N = 18
PRIOR_CLIP = (0.02, 0.98)      # the class prior never vetoes clear evidence (|Λ| > 4)


def class_features(movies: pd.DataFrame, columns=CLASS_FEATURES) -> pd.DataFrame:
    """Per-movie features with no truth in them. Needs columns dt_s, n_sites, n_tracks,
    label_fraction, n_frames, kon_per_s, kloss_per_s, D_anchor_um2_s, delta, sigma2_um2,
    censored_share. log_land_rate = log(n_tracks / label_fraction / (n_frames·dt_s)): all landings per
    second, ∝ rel_particle_conc · rel_lps_conc."""
    f = pd.DataFrame(index=movies.index)
    f["log_dt"] = np.log(movies["dt_s"])
    if "n_sites" in movies:
        f["n18"] = (movies["n_sites"] == 18).astype(float)
    f["log_land_rate"] = np.log(movies["n_tracks"] / movies["label_fraction"]
                              / (movies["n_frames"] * movies["dt_s"]))
    f["log_kon"] = np.log(movies["kon_per_s"])
    f["log_kloss"] = np.log(movies["kloss_per_s"])
    f["log_D_anchor"] = np.log(movies["D_anchor_um2_s"])
    f["delta"] = movies["delta"]
    f["log_sigma2"] = np.log(np.maximum(movies["sigma2_um2"], 1e-5))
    f["censored_share"] = movies["censored_share"]
    return f[list(columns)]


def fit_class_model(feat: pd.DataFrame, labels: pd.Series, var_floor: float = 0.05) -> dict:
    """Class means and a pooled diagonal within-class variance on standardised features
    (variance floored at ``var_floor`` in standard units, so that discrete features such as
    dt or N do not give infinite confidence)."""
    mu0, sd0 = feat.mean(), feat.std(ddof=0).replace(0, 1.0)
    z = (feat - mu0) / sd0
    means = z.groupby(labels).mean()
    resid = z - means.loc[labels].to_numpy()
    var = np.maximum((resid**2).mean(), var_floor)
    return {"mu0": mu0, "sd0": sd0, "means": means, "var": var}


def class_logpost(model: dict, feat: pd.DataFrame) -> pd.DataFrame:
    """Log posterior class probabilities (equal class priors) for each row of ``feat``."""
    z = ((feat - model["mu0"]) / model["sd0"]).to_numpy()
    mu = model["means"].to_numpy()
    var = model["var"].to_numpy()
    ll = -0.5 * (((z[:, None, :] - mu[None, :, :]) ** 2) / var).sum(-1)
    ll -= logsumexp(ll, axis=1, keepdims=True)
    return pd.DataFrame(ll, index=feat.index, columns=model["means"].index)


def balance(logp: pd.DataFrame, per_class: float, n_iter: int = 200) -> pd.DataFrame:
    """Soft balanced assignment: Sinkhorn scaling of the class probabilities so that every
    class holds ``per_class`` movies in expectation and every movie sums to one. A class
    weight is a single factor shared by all movies, so a movie whose likelihood excludes a
    class keeps excluding it; only ambiguous movies move."""
    lp = logp.to_numpy().copy()
    lw = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        q = lp + lw
        q -= logsumexp(q, axis=1, keepdims=True)
        lw += np.log(per_class) - logsumexp(q, axis=0)
    q = lp + lw
    q -= logsumexp(q, axis=1, keepdims=True)
    return pd.DataFrame(np.exp(q), index=logp.index, columns=logp.columns)
