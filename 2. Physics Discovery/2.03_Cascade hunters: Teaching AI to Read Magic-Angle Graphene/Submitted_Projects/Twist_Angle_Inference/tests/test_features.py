"""Fast smoke tests for B's features module (log B-24)."""
import numpy as np
import pytest
from ch_team.features import (feature_names, features, find_resets, from_pseudo,
                              prepare_curvature, prepare_real)
from ch_team.simulate import draw


def _saw(nu, bias, resets=(-2.5, 0.0, 2.4), top=30.0, rate=20.0, sigma=1.5):
    """Clean sawtooth: band slides down from `top` at `rate` mV/nu, pins at 0, resets at `resets`."""
    edges = np.r_[nu[0] - 1e-9, resets, nu[-1] + 1e-9]
    e = np.empty_like(nu)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (nu > a) & (nu <= b)
        e[m] = np.maximum(top - rate * (nu[m] - a), 0.0)
    return np.exp(-0.5 * ((bias[:, None] - e[None, :]) / sigma) ** 2)


@pytest.fixture
def grid():
    return np.linspace(-60, 60, 241), np.linspace(-3.8, 3.8, 153)


def test_features_vector_shape_and_names(grid):
    bias, nu = grid
    f = features(_saw(nu, bias), bias, nu)
    assert f.vector.shape == (46,) and len(f.names) == 46 == len(feature_names())
    assert f.vector[-2] == len(f.parts["resets"])


def test_known_sawtooth_resets_found(grid):
    bias, nu = grid
    got = sorted(r["nu"] for r in find_resets(_saw(nu, bias), bias, nu))
    assert len(got) == 3
    assert np.allclose(got, [-2.5, 0.0, 2.4], atol=0.15)


def test_from_pseudo_runs_on_synthetic_item():
    item = draw(1, level="easy", profile="noisy-tip", seed=7300)[0]
    f = from_pseudo(item.pe, item.axes)
    assert f.vector.shape == (46,)
    assert np.isfinite(f.vector[-2:]).all()


@pytest.mark.parametrize("prep", [prepare_real, prepare_curvature])
def test_prepare_handles_descending_bias(grid, prep):
    bias, nu = grid
    d = _saw(nu, bias)
    up, b_up, n_up = prep(d, bias, nu)
    dn, b_dn, n_dn = prep(d[::-1], bias[::-1], nu)
    assert (up >= 0).all() and np.isfinite(up).all()
    assert np.allclose(dn[::-1], up) and np.allclose(b_dn[::-1], b_up)
