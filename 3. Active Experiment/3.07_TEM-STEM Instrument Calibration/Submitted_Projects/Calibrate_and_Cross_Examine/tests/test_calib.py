"""Tests that need no simulator: the focal spread and the choice of Cc and dE on its curve."""
import math

from calib37 import estimate as E

ALLOWED = {"Cc": [1.0, 3.0], "dE": [0.3, 1.2]}


def test_focal_spread_matches_temview_formula():
    # js/profile.js: Cc * 1e7 * rel * sqrt((dE / 2.355 / E)^2 + dVV^2 + 4 dII^2), defaults dVV 1e-6, dII 5e-7
    E0 = 200e3
    rel = (1 + E0 / 510998.95) / (1 + E0 / (2 * 510998.95))
    want = 1.2 * 1e7 * rel * math.sqrt((0.7 / 2.355 / E0) ** 2 + 1e-12 + 4 * 2.5e-13)
    assert abs(E.focal_spread(1.2, 0.7) - want) < 1e-9


def test_same_focal_spread_is_a_curve():
    D = E.focal_spread(2.0, 0.6)
    for dE in (0.3, 0.8, 1.2):
        Cc = D / E.focal_spread(1.0, dE)
        assert abs(E.focal_spread(Cc, dE) - D) < 1e-9


def test_split_stays_on_the_curve_and_in_range():
    D = E.focal_spread(1.8, 0.55)
    s = E.split_focal_spread(D, 0.2, ALLOWED, n=40000)
    assert ALLOWED["Cc"][0] <= s["Cc"] <= ALLOWED["Cc"][1] and ALLOWED["dE"][0] <= s["dE"] <= ALLOWED["dE"][1]
    assert abs(E.focal_spread(s["Cc"], s["dE"]) - D) / D < 0.01


def test_a_new_magnification_gets_a_fresh_twin(monkeypatch):
    # TEM-view's potential cache rounds the pixel size, so every change of magCal must start a fresh process (twin.py)
    import pytest
    T = pytest.importorskip("calib37.twin")  # needs sh scripts/get_twin.sh
    calls = []
    monkeypatch.setattr(T, "fresh", lambda: (calls.append(1), T._mag.clear()))
    T._mag.clear()
    T._same_magnification("tem", {"magCal": 1.0})
    T._same_magnification("tem", {"magCal": 1.0})
    assert calls == []
    T._same_magnification("tem", {"magCal": 1.00001})
    assert calls == [1]
    with T.cached():
        T._same_magnification("tem", {"magCal": 1.2})
    assert calls == [1, 1]  # leaving the cached block always ends with a fresh process
