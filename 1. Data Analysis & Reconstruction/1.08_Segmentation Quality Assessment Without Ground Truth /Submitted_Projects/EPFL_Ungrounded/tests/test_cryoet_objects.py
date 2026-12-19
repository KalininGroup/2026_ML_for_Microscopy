"""Checks of hack.features.cryoet_objects on synthetic rings. Run: uv run --with pytest pytest tests/test_cryoet_objects.py"""

import numpy as np
import pandas as pd
import pytest

from hack.features.cryoet_objects import WIDE, missed_rings, object_features, object_table
from hack.features.cryoet_wall import MIN_STRENGTH

SHAPE = (9, 128, 160)


def ring(mask, cy, cx, r, z=range(2, 7), thick=3):
    yy, xx = np.ogrid[:SHAPE[1], :SHAPE[2]]
    d = np.hypot(yy - cy, xx - cx)
    for k in z:
        mask[k] |= np.abs(d - r) <= thick / 2
    return mask


def test_one_ring_fits_and_is_two_radii_wide():
    mask = ring(np.zeros(SHAPE, bool), 64, 60, 12)
    _, objs, slices = object_table(mask)
    assert len(objs) == 1 and slices["fits"].all()
    assert objs["width"].iloc[0] == pytest.approx(24, abs=1.5)
    f = object_features(mask, pd.DataFrame(columns=["z", "y", "x", "radius", "strength"]))
    assert f["oversized_share"] == 0 and f["fit_fail_share"] == 0


def test_two_rings_drawn_as_one_are_oversized_and_do_not_fit():
    mask = ring(ring(np.zeros(SHAPE, bool), 64, 50, 12), 64, 80, 12)  # touching: one object
    mask[2:7, 62:67, 50:80] = True  # and a bridge, as damage._merge_objects draws it
    _, objs, slices = object_table(mask)
    assert len(objs) == 1 and objs["width"].iloc[0] > WIDE
    f = object_features(mask, pd.DataFrame(columns=["z", "y", "x", "radius", "strength"]))
    assert f["oversized_share"] == pytest.approx(-1) and f["fit_fail_share"] == pytest.approx(-1)


def test_missed_ring():
    mask = ring(np.zeros(SHAPE, bool), 64, 40, 12)
    cands = pd.DataFrame({"z": [4, 4], "y": [64, 64], "x": [40, 110], "radius": [12.0, 12.0], "strength": [1.6, 1.5]})
    f = missed_rings(mask, cands)
    assert f["missed_ring_strength"] == pytest.approx(-1.5)
    assert f["missed_ring_mass"] == pytest.approx(-0.3)
    f = missed_rings(ring(mask, 64, 110, 12), cands)  # both labelled now
    assert f == {"missed_ring_strength": -MIN_STRENGTH, "missed_ring_mass": 0.0}


def test_empty_mask_gives_nan():
    f = object_features(np.zeros(SHAPE, bool), pd.DataFrame(columns=["z", "y", "x", "radius", "strength"]))
    assert np.isnan(f["oversized_share"]) and np.isnan(f["fit_fail_share"])
