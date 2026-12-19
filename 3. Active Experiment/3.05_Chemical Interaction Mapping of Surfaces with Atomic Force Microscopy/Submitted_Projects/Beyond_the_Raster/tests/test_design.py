from types import SimpleNamespace

import numpy as np

from afm.evaluate import score
from afm.experiment import protocol, scan
from afm.policy import Policy
from afm.reconstruct import LEVELS, equilibrium, reconstruct, split, transition
from afm.reference import grid, truth
from afm.setup import Instrument

P = Instrument(2080, 28520, 0.4)


def test_transient_inverts_a_constant_drive_input():
    m, _ = transition(0.035, P.f0)
    prev = np.array([0.04, -3.6])
    target = np.array([0., -1.])
    now = m @ (prev-target) + target
    log = [SimpleNamespace(phase=p, drive=d, z=1, dwell=0.035) for p, d in (prev, now)]
    assert abs(equilibrium(log, P)[1] + 1) < 1e-12


def test_flat_predictions_do_not_count_as_success():
    p = protocol()
    t = truth(p)
    mean = {k: np.broadcast_to(v.mean(1, keepdims=True), v.shape) for k, v in t.items()}
    assert not score(t, mean, p)["hit"]
    assert score(t, t, p)["hit"]


class ToyMeter:
    def __init__(self):
        self.history = []
        self.seconds = 0

    def measure(self, x, y, z, dt):
        self.seconds += dt
        value = -3*np.exp(-z/4) + np.cos(x)*np.exp(-z)
        self.history.append(SimpleNamespace(x=x, y=y, z=z, drive=value, phase=0,
                                            dwell=dt, index=len(self.history)+1,
                                            seconds=self.seconds))


def test_adaptive_allocation_and_stop(monkeypatch):
    p = protocol()
    meter = ToyMeter()
    design = Policy("adaptive", P, p)
    decision = design.packet(meter, 0)
    assert not decision["stop"] and design.counts.sum() == 100
    assert set(r.z for r in meter.history) == set(LEVELS)
    xy = grid(p)
    estimate = reconstruct(meter.history, xy, p["heights_A"], P)
    parts = split(estimate["total"], xy)
    np.testing.assert_allclose(parts["apex"] + parts["bulk"], estimate["total"])
    assert np.all(estimate["sd"] > 0)
    original = Policy.packet

    def forced(self, meter, index):
        original(self, meter, index)
        return {"stop": index == 1}

    monkeypatch.setattr(Policy, "packet", forced)
    stopped = ToyMeter()
    scan(stopped, "adaptive", P, p)
    assert len(stopped.history) == 200 and abs(stopped.seconds - 10) < 1e-8
