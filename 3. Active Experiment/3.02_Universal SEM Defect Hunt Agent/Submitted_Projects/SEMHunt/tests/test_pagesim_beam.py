"""Source alignment on a local copy of the organizers' public simulator page (optional; skipped without it)."""
import os

import pytest

pytestmark = pytest.mark.pagesim


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("playwright")
    if not os.environ.get("SEMHUNT_PAGE"):
        pytest.skip("SEMHUNT_PAGE is not set: no local copy of the public simulator page")
    from semhunt.pagesim.page import PageSim
    with PageSim() as s:
        yield s


@pytest.mark.parametrize("key,seed", [("particle-find", 3), ("gap-particle", 11)])
def test_model_solve_restores_the_beam_in_five_writes(sim, key, seed):
    from semhunt.instrument import Limits, Tracked
    from semhunt.pagesim import tasks as pt
    from semhunt.stages import beam
    from semhunt.trace import Trace
    ch = pt.make(sim, key, seed)
    t = Tracked(sim, Limits.from_challenge(ch), Trace(None), timing="simulated")
    st = t.state()
    assert st["readouts"]["gunTransmission"] < 0.1
    out = beam.align_source(t, first_extra={"tilt": 0.0, "rot": 0.0, "srot": 0.0, "bsX": 0.0, "bsY": 0.0})
    assert out["writes"] == 5 and out["method"] == "model" and out["T_end"] > 0.999
    assert sim.metrics()["residual"]["gunT"] > 0.999
