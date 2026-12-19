import numpy as np
import pytest

from registration_helpers import distance_to_saved_landmark_um
from find_it_measure_it.ingestion import load
from find_it_measure_it.registration import registration_state
from find_it_measure_it.shadow import SINGLE_ESTIMATE_MARGIN_UM, shadow_ring_um, register_eds_by_shadow


def test_shadow_ring():
    r0, r1 = shadow_ring_um(1.0)
    assert r0 == pytest.approx(1.0) and r1 == pytest.approx(2.1445, abs=1e-4)


@pytest.mark.slow
def test_brass_eds_by_shadow(data):
    t = register_eds_by_shadow(load("brass", data), np.random.default_rng(0))
    assert 2.0 <= distance_to_saved_landmark_um(t, data) <= 6.0
    # As of 16/12, the hypothesis failed in the state, with agreement of 9 in 16 blocks ("undecidable").
    # The "if fails" branch applies: the state is the measured one, without being imposed,
    # and the distribution stays wide, with the translation above the single estimate margin.
    # The conclusions inherit the width through the draws.
    assert registration_state(t) == "undecidable" and t.diag["block_agreement"] == pytest.approx(9 / 16)
    assert t.diag["width_um"] > 0 and min(t.cov[2, 2], t.cov[5, 5]) >= SINGLE_ESTIMATE_MARGIN_UM**2
    assert t.diag["ring_um"][0] <= t.diag["radius_um"] <= t.diag["ring_um"][1]
