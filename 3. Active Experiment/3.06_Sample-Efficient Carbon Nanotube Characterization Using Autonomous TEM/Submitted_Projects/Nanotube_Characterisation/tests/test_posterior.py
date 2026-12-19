"""Tests for the Bayesian posterior update (review recommendation 2)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

from prior import posterior_update, MIXTURE_DEFAULTS, QUANTILES


def _model():
    return {"params": dict(MIXTURE_DEFAULTS)}


def _field(diameters, conf=0.9):
    return [SimpleNamespace(diameter_nm=float(d), confidence=conf) for d in diameters]


def test_no_observations_returns_prior():
    m = _model()
    log = "# reactor: catalyst_nm=4.0 feed=0.8"
    q = posterior_update(m, log, [])
    assert q.shape == QUANTILES.shape
    assert np.all(np.diff(q) >= 0) and q.min() >= 0.4


def test_low_confidence_ignored():
    m = _model()
    log = "# reactor: catalyst_nm=4.0 feed=0.8"
    prior = posterior_update(m, log, [])
    faint = posterior_update(m, log, [_field([3.0, 3.1], conf=0.2)], confidence_floor=0.5)
    assert np.allclose(prior, faint)


def test_narrow_observations_shrink_sigma():
    m = _model()
    log = "# reactor: catalyst_nm=4.0 feed=0.8"  # main median 3.4 nm
    # Tightly clustered measurements at the main peak -> posterior sigma below prior.
    tight = [_field([3.4, 3.4, 3.4, 3.4, 3.4, 3.4])]
    _, diag = posterior_update(m, log, tight, diagnostics=True)
    assert diag["n"] == 6
    assert diag["sigma_posterior_mean"] < MIXTURE_DEFAULTS["log_sigma"]


def test_second_population_evidence_raises_weight():
    m = _model()
    log = "# reactor: catalyst_nm=2.0 feed=1.0"  # main 1.7 nm, 2nd at ~2.6 nm
    # Lots of large-diameter tubes -> second-population weight above the prior (1.0).
    bimodal = [_field([1.7, 1.7, 2.6, 2.6, 2.6, 2.6, 2.6])]
    _, diag = posterior_update(m, log, bimodal, diagnostics=True)
    assert diag["second_scale_posterior_mean"] > 1.0


def test_output_is_valid_quantile_function():
    m = _model()
    log = "# reactor: catalyst_nm=3.0 feed=0.5"
    q = posterior_update(m, log, [_field([2.4, 2.5, 2.6])])
    assert q.shape == QUANTILES.shape
    assert np.all(np.diff(q) >= 0) and q.min() >= 0.4
