"""Reference feature vectors mu_p for all 86 IPT cascades (public theory only).

Every cascade is rendered without distortions (nuisance_off, noise off) on the nominal Wong-low bias grid and a
nominal 1 V gate grid (V_cnp = 0, 9.5 V per filling), i.e. the same sampling density as a measurement. The gate grid
is rendered at four fixed sub-column phases (0, 0.25, 0.5, 0.75 V) and features are averaged over phases, so the
reference is the expected feature under random column alignment. The identical extract() is applied with REF_CFG
(landmark support |g| <= 34 V, nu <= 3.58, inside every cascade's theory range; summaries still on |g| <= 28 V).
"""
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off

from extract import ALL_FEATURES, REF_CFG, extract

PHASES = (0.0, 0.25, 0.5, 0.75)
MIN_PHASES = 3


def grid_points():
    """Index rows sorted ascending by (theta, eps, w0w1): the deterministic tie order."""
    return sorted(ch.theory_index(), key=lambda r: (r["theta"], r["eps"], r["w0w1"], r["name"]))


def render(name, phase):
    bias = Grid.like("wong2020-low").bias
    gate = np.arange(-36.0, 36.0001, 1.0) + phase
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid(bias, gate), max_nu_gap=0.151, noise=False)
    return pe["bias"], pe["gate"], pe["didv"]


def reference_table(phases=PHASES, features=ALL_FEATURES):
    """Returns (rows, mu, per_phase) with mu shape (n_templates, n_features); NaN where < MIN_PHASES available."""
    rows = grid_points()
    per = np.full((len(rows), len(phases), len(features)), np.nan)
    for i, r in enumerate(rows):
        for k, ph in enumerate(phases):
            f = extract(*render(r["name"], ph), cfg=REF_CFG)
            per[i, k] = [f[name] for name in features]
    ok = np.isfinite(per)
    n_ok = ok.sum(axis=1)
    mean = np.where(ok, per, 0.0).sum(axis=1) / np.maximum(n_ok, 1)
    mu = np.where(n_ok >= min(MIN_PHASES, len(phases)), mean, np.nan)
    return rows, mu, per
